"""One-command local voice model installer (`mysky setup-voice`) with safe archive extraction."""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import pathlib
import shutil
import stat
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from typing import Any, Literal, cast
from urllib.parse import urljoin, urlsplit

import httpx

from ..config import DEFAULT_LOCAL_ASR_MODEL, LOCAL_ASR_MODELS, LocalAsrModel
from .asr import (
    _MISSING_QWEN3_TORCH_MSG,
    _NON_APPLE_SILICON_QWEN3_MSG,
    QWEN3_ASR_06B_ONNX_DIR_NAME,
    QWEN3_ASR_METADATA_FILES,
    Qwen3AsrEngine,
    _default_model_cache_root,
    _has_complete_firered_files,
    _has_complete_qwen3_asr_dir,
    _has_complete_qwen3_onnx_files,
    _inspect_qwen3_asr_dir,
    _is_safe_shard_filename,
    _model_files_in_dir,
    _qwen3_onnx_files_in_dir,
    qwen3_asr_dir_name,
    qwen3_asr_repo_id,
    qwen3_asr_torch_dir_name,
    qwen3_asr_torch_repo_id,
    resolve_qwen3_asr_engine,
)
from .enhancer import _MIN_DENOISER_MODEL_BYTES, _MIN_VAD_MODEL_BYTES, _valid_model_file

DownloadSource = Literal["huggingface", "modelscope"]
DEFAULT_HF_BASE_URL = "https://huggingface.co"
MODELSCOPE_BASE_URL = "https://modelscope.cn"
QWEN3_ASR_INDEX_FILENAME = "model.safetensors.index.json"

FIRERED_ASR2_DIR_NAME = "sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25"
FIRERED_ASR2_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2"
)
QWEN3_ASR_06B_ONNX_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-qwen3-asr-0.6B-int8-2026-03-25.tar.bz2"
)
SILERO_VAD_FILENAME = "silero_vad.onnx"
SILERO_VAD_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/silero_vad.onnx"
)
GTCRN_DENOISER_FILENAME = "gtcrn_simple.onnx"
GTCRN_DENOISER_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speech-enhancement-models/"
    "gtcrn_simple.onnx"
)

DownloadFn = Callable[[str, pathlib.Path], None]
VoiceModelProgressPhase = Literal["downloading", "extracting", "verifying"]


class VoiceModelDownloadCancelled(RuntimeError):
    """Raised when an in-progress local voice model download/extraction is cancelled."""


@dataclass(frozen=True)
class VoiceModelProgressEvent:
    """Structured real-byte progress event emitted during voice model setup."""

    asr_model: LocalAsrModel
    phase: VoiceModelProgressPhase
    downloaded_bytes: int
    total_bytes: int | None
    percent: float | None
    indeterminate: bool
    file_index: int
    file_count: int
    current_file: str
    message: str = ""


ProgressCallback = Callable[[VoiceModelProgressEvent], None]

_MAX_ARCHIVE_EXTRACT_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety cap against tar bombs
_MAX_DOWNLOAD_REDIRECTS = 10
_INSTALL_LOCK_TIMEOUT_S = 2.5
_PROGRESS_THROTTLE_S = 0.1
_PROGRESS_THROTTLE_BYTES = 256 * 1024
_DOWNLOAD_CHUNK_BYTES = 64 * 1024
_ORIG_HTTPX_CLIENT = httpx.Client
_SYMLINK_MODELS_DIR_HINT = (
    "模型缓存目录为符号链接，已禁用界面下载与删除；请改用普通目录或通过命令行手动管理。"
)
_NON_DIR_MODELS_ROOT_HINT = (
    "模型缓存路径不是有效目录，已禁用界面下载与删除；请检查 MYSKY_LOCAL_ASR_MODEL_DIR 配置。"
)
_WEIGHT_QWEN_META = 2.0
_WEIGHT_QWEN_SHARDS = 90.0
_WEIGHT_TAR_DOWNLOAD = 78.0
_WEIGHT_TAR_EXTRACT = 14.0
_WEIGHT_VERIFY = 2.0
_WEIGHT_SHARED_COMPONENT = 3.0
_MAX_IN_PROGRESS_PERCENT = 99.9
_INPROC_INSTALL_LOCKS_GUARD = threading.Lock()
_INPROC_INSTALL_LOCKS: dict[str, threading.Lock] = {}


def _check_cancelled(cancel_event: threading.Event | None) -> None:
    if cancel_event is not None and cancel_event.is_set():
        raise VoiceModelDownloadCancelled("模型下载已取消")


class _ProgressTracker:
    """Throttled, monotonic weighted-stage progress aggregator with per-file real bytes."""

    def __init__(
        self,
        *,
        asr_model: LocalAsrModel,
        progress_cb: ProgressCallback | None,
        total_files: int = 1,
        total_weight: float = 100.0,
        throttle_s: float | None = None,
        throttle_bytes: int | None = None,
    ) -> None:
        self._asr_model: LocalAsrModel = asr_model
        self._progress_cb = progress_cb
        eff_throttle_s = _PROGRESS_THROTTLE_S if throttle_s is None else throttle_s
        eff_throttle_bytes = _PROGRESS_THROTTLE_BYTES if throttle_bytes is None else throttle_bytes
        self._throttle_s = max(0.0, float(eff_throttle_s))
        self._throttle_bytes = max(1, int(eff_throttle_bytes))
        self._file_index = 0
        self._file_count = max(1, int(total_files))
        self._current_file = ""
        self._current_file_bytes = 0
        self._current_file_total: int | None = None
        self._total_weight = max(1e-6, float(total_weight))
        self._completed_weight = 0.0
        self._active_base_weight = 0.0
        self._active_stage_weight = 0.0
        self._last_emit_ts = 0.0
        self._last_emit_bytes = -1
        self._last_phase = ""
        self._last_file_index = -1
        self._max_percent = 0.0

    def set_file_count(self, count: int) -> None:
        self._file_count = max(1, int(count), self._file_index)

    def _compute_weighted_percent(self, fraction: float) -> float:
        clamped_frac = min(1.0, max(0.0, float(fraction)))
        eff_weight = self._active_base_weight + (self._active_stage_weight * clamped_frac)
        raw_pct = (eff_weight / self._total_weight) * _MAX_IN_PROGRESS_PERCENT
        pct = round(min(_MAX_IN_PROGRESS_PERCENT, max(self._max_percent, raw_pct)), 1)
        self._max_percent = pct
        return pct

    def next_file(self, filename: str, *, weight: float = 1.0) -> None:
        self._file_index += 1
        if self._file_index > self._file_count:
            self._file_count = self._file_index
        self._current_file = filename
        self._current_file_bytes = 0
        self._current_file_total = None
        self._active_base_weight = self._completed_weight
        self._active_stage_weight = max(0.0, float(weight))
        self._last_emit_bytes = -1

    def begin_stage(self, *, weight: float) -> None:
        self._active_base_weight = self._completed_weight
        self._active_stage_weight = max(0.0, float(weight))
        self._last_emit_bytes = -1

    def finish_stage(self) -> None:
        self._completed_weight = min(
            self._total_weight, self._active_base_weight + self._active_stage_weight
        )
        self._active_base_weight = self._completed_weight
        self._active_stage_weight = 0.0

    def _should_emit(self, phase: str, cur_bytes: int, *, force: bool) -> bool:
        if self._progress_cb is None:
            return False
        if force or phase != self._last_phase or self._file_index != self._last_file_index:
            return True
        now = time.monotonic()
        if (now - self._last_emit_ts) >= self._throttle_s:
            return True
        return (cur_bytes - self._last_emit_bytes) >= self._throttle_bytes

    def _emit(self, event: VoiceModelProgressEvent, cur_bytes: int) -> None:
        if self._progress_cb is None:
            return
        self._last_emit_ts = time.monotonic()
        self._last_emit_bytes = cur_bytes
        self._last_phase = event.phase
        self._last_file_index = event.file_index
        self._progress_cb(event)

    def on_download_chunk(
        self,
        file_downloaded: int,
        file_total: int | None,
        *,
        force: bool = False,
    ) -> None:
        clean_dl = max(0, int(file_downloaded))
        clean_total = int(file_total) if (file_total is not None and int(file_total) > 0) else None
        self._current_file_bytes = clean_dl
        self._current_file_total = clean_total
        is_complete = clean_total is not None and clean_dl >= clean_total
        if not self._should_emit("downloading", clean_dl, force=force or is_complete):
            return
        if clean_total is None:
            indeterminate = True
            total_bytes: int | None = None
            percent: float | None = None
        else:
            indeterminate = False
            total_bytes = max(clean_dl, clean_total)
            percent = self._compute_weighted_percent(clean_dl / total_bytes)
        self._emit(
            VoiceModelProgressEvent(
                asr_model=self._asr_model,
                phase="downloading",
                downloaded_bytes=clean_dl,
                total_bytes=total_bytes,
                percent=percent,
                indeterminate=indeterminate,
                file_index=self._file_index,
                file_count=self._file_count,
                current_file=self._current_file,
                message=f"正在下载 {self._current_file}" if self._current_file else "正在下载模型…",
            ),
            clean_dl,
        )

    def finish_file(self, actual_bytes: int) -> None:
        clean_actual = max(0, int(actual_bytes))
        if self._progress_cb is not None and (
            self._last_file_index != self._file_index
            or self._last_phase != "downloading"
            or clean_actual > self._last_emit_bytes
        ):
            self.on_download_chunk(
                clean_actual,
                self._current_file_total,
                force=True,
            )
        self.finish_stage()
        self._current_file_bytes = 0
        self._current_file_total = None

    def on_extract(
        self,
        extracted_bytes: int,
        total_extract_bytes: int | None,
        member_name: str,
        *,
        force: bool = False,
    ) -> None:
        clean_ext = max(0, int(extracted_bytes))
        clean_total = (
            int(total_extract_bytes)
            if (total_extract_bytes is not None and int(total_extract_bytes) > 0)
            else None
        )
        is_complete = clean_total is not None and clean_ext >= clean_total
        if not self._should_emit("extracting", clean_ext, force=force or is_complete):
            return
        if clean_total is None:
            indeterminate = True
            total_bytes: int | None = None
            percent: float | None = None
        else:
            indeterminate = False
            total_bytes = max(clean_ext, clean_total)
            percent = self._compute_weighted_percent(clean_ext / total_bytes)
        clean_member = (
            pathlib.PurePosixPath(member_name.replace("\\", "/")).name or self._current_file
        )
        self._emit(
            VoiceModelProgressEvent(
                asr_model=self._asr_model,
                phase="extracting",
                downloaded_bytes=clean_ext,
                total_bytes=total_bytes,
                percent=percent,
                indeterminate=indeterminate,
                file_index=self._file_index,
                file_count=self._file_count,
                current_file=clean_member,
                message=f"正在解压 {clean_member}" if clean_member else "正在解压模型归档…",
            ),
            clean_ext,
        )

    def on_verify(
        self,
        current_file: str,
        *,
        weight: float = _WEIGHT_VERIFY,
        message: str = "正在校验模型完整性…",
    ) -> None:
        self.begin_stage(weight=weight)
        if self._progress_cb is not None:
            percent = self._compute_weighted_percent(1.0)
            self._emit(
                VoiceModelProgressEvent(
                    asr_model=self._asr_model,
                    phase="verifying",
                    downloaded_bytes=0,
                    total_bytes=None,
                    percent=percent,
                    indeterminate=False,
                    file_index=self._file_index,
                    file_count=self._file_count,
                    current_file=current_file,
                    message=message,
                ),
                0,
            )
        self.finish_stage()


def _remove_path(path: pathlib.Path) -> None:
    """Remove a file, symlink (without following it), or directory tree cleanly."""
    try:
        if path.is_symlink() or not path.is_dir():
            path.unlink(missing_ok=True)
        else:
            shutil.rmtree(path, ignore_errors=True)
    except OSError:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def _install_lock_key_and_path(target_dir: pathlib.Path) -> tuple[str, pathlib.Path | None]:
    try:
        slot = str(target_dir.parent.resolve() / target_dir.name)
    except OSError:
        slot = str(target_dir)
    digest = hashlib.sha256(slot.encode("utf-8", errors="surrogateescape")).hexdigest()[:24]
    uid = os.getuid() if hasattr(os, "getuid") else 0
    lock_dir = pathlib.Path(tempfile.gettempdir()) / f"mysky-model-locks-{uid}"
    try:
        lock_dir.mkdir(mode=0o700, exist_ok=True)
        st = lock_dir.lstat()
        if not stat.S_ISDIR(st.st_mode):
            return digest, None
        if hasattr(os, "getuid") and st.st_uid != uid:
            return digest, None
    except OSError:
        return digest, None
    return digest, lock_dir / f"{digest}.lock"


@contextlib.contextmanager
def _target_install_lock(
    target_dir: pathlib.Path,
    *,
    timeout_s: float = _INSTALL_LOCK_TIMEOUT_S,
) -> Iterator[None]:
    """Serialize atomic publish, rollback, and cleanup for the same model target directory."""
    key, lock_path = _install_lock_key_and_path(target_dir)
    with _INPROC_INSTALL_LOCKS_GUARD:
        inproc_lock = _INPROC_INSTALL_LOCKS.setdefault(key, threading.Lock())
    deadline = time.monotonic() + max(0.1, float(timeout_s))
    if not inproc_lock.acquire(timeout=max(0.05, deadline - time.monotonic())):
        raise BlockingIOError(f"Another MySky installer is updating {target_dir.name}")
    lock_fd: int | None = None
    file_locked = False
    try:
        if lock_path is not None:
            open_flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
            with contextlib.suppress(OSError):
                lock_fd = os.open(str(lock_path), open_flags, 0o600)
        if lock_fd is not None:
            if sys.platform == "win32":
                import msvcrt

                while True:
                    try:
                        os.lseek(lock_fd, 0, os.SEEK_SET)
                        msvcrt.locking(lock_fd, msvcrt.LK_NBLCK, 1)
                        file_locked = True
                        break
                    except OSError as exc:
                        if time.monotonic() >= deadline:
                            raise BlockingIOError(
                                f"Another MySky installer is updating {target_dir.name}"
                            ) from exc
                        time.sleep(0.01)
            else:
                import fcntl

                while True:
                    try:
                        fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        file_locked = True
                        break
                    except BlockingIOError as exc:
                        if time.monotonic() >= deadline:
                            raise BlockingIOError(
                                f"Another MySky installer is updating {target_dir.name}"
                            ) from exc
                        time.sleep(0.01)
        yield
    finally:
        if lock_fd is not None:
            if file_locked:
                if sys.platform == "win32":
                    import msvcrt

                    with contextlib.suppress(OSError):
                        os.lseek(lock_fd, 0, os.SEEK_SET)
                        msvcrt.locking(lock_fd, msvcrt.LK_UNLCK, 1)
                else:
                    import fcntl

                    with contextlib.suppress(OSError):
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
            with contextlib.suppress(OSError):
                os.close(lock_fd)
        inproc_lock.release()


def _validate_https_download_url(url: str, *, label: str = "model URL") -> str:
    parsed = urlsplit(url)
    if parsed.scheme.lower() != "https" or not parsed.hostname:
        raise ValueError(f"Refusing non-HTTPS {label}: {url!r}")
    return url


def _parse_content_length(headers: Any) -> int | None:
    raw_len = headers.get("content-length") if headers is not None else None
    if raw_len is None:
        return None
    with contextlib.suppress(ValueError, TypeError):
        parsed_len = int(str(raw_len).strip())
        if parsed_len > 0:
            return parsed_len
    return None


async def _default_download_async(
    url: str,
    dest_tmp: pathlib.Path,
    *,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int | None], None] | None = None,
) -> None:
    _check_cancelled(cancel_event)
    initial_url = _validate_https_download_url(url, label="model URL")
    timeout = httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0)

    async def _do_stream() -> None:
        current_url = initial_url
        async with httpx.AsyncClient(follow_redirects=False, timeout=timeout) as client:
            for _hop in range(_MAX_DOWNLOAD_REDIRECTS + 1):
                _check_cancelled(cancel_event)
                async with client.stream("GET", current_url) as resp:
                    status_code = getattr(resp, "status_code", 200)
                    headers = getattr(resp, "headers", None)
                    if status_code in {301, 302, 303, 307, 308}:
                        location = str(
                            headers.get("location", "") if headers is not None else ""
                        ).strip()
                        if not location:
                            raise ValueError(
                                f"Redirect response ({status_code}) missing Location header"
                            )
                        base_url = str(getattr(resp, "url", "") or current_url)
                        next_url = urljoin(base_url, location)
                        current_url = _validate_https_download_url(
                            next_url, label="redirect target"
                        )
                        continue
                    resp.raise_for_status()
                    final_scheme = str(getattr(resp.url, "scheme", "") or "").lower()
                    if final_scheme != "https":
                        raise ValueError(f"Refusing non-HTTPS redirect target: {final_scheme!r}")
                    total_bytes = _parse_content_length(headers)
                    _check_cancelled(cancel_event)
                    if on_progress is not None:
                        on_progress(0, total_bytes)
                    written = 0
                    with dest_tmp.open("wb") as fh:
                        async for chunk in resp.aiter_bytes(chunk_size=_DOWNLOAD_CHUNK_BYTES):
                            _check_cancelled(cancel_event)
                            if chunk:
                                fh.write(chunk)
                                written += len(chunk)
                                if on_progress is not None:
                                    on_progress(written, total_bytes)
                        _check_cancelled(cancel_event)
                        fh.flush()
                        os.fsync(fh.fileno())
                    if on_progress is not None:
                        on_progress(written, total_bytes)
                    return
            raise ValueError(f"Too many redirects (> {_MAX_DOWNLOAD_REDIRECTS}) downloading model")

    dl_task = asyncio.create_task(_do_stream())
    watcher: asyncio.Task[None] | None = None
    if cancel_event is not None:

        async def _watch_cancel() -> None:
            while not cancel_event.is_set():
                await asyncio.sleep(0.05)
            dl_task.cancel()

        watcher = asyncio.create_task(_watch_cancel())
    try:
        await dl_task
    except asyncio.CancelledError:
        if cancel_event is not None and cancel_event.is_set():
            raise VoiceModelDownloadCancelled("模型下载已取消") from None
        raise
    finally:
        if watcher is not None:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)


def _default_download_sync(
    url: str,
    dest_tmp: pathlib.Path,
    *,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int | None], None] | None = None,
) -> None:
    _check_cancelled(cancel_event)
    current_url = _validate_https_download_url(url, label="model URL")
    timeout = httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0)
    active_handles: list[Any] = []
    handles_lock = threading.Lock()
    done_event = threading.Event()
    watcher: threading.Thread | None = None

    def _close_active_handles() -> None:
        with handles_lock:
            to_close = list(reversed(active_handles))
        for handle in to_close:
            close_fn = getattr(handle, "close", None)
            if callable(close_fn):
                with contextlib.suppress(Exception):
                    close_fn()

    if cancel_event is not None:

        def _watch_sync_cancel() -> None:
            while not done_event.is_set():
                if cancel_event.is_set():
                    _close_active_handles()
                    return
                done_event.wait(0.05)

        watcher = threading.Thread(target=_watch_sync_cancel, daemon=True)
        watcher.start()

    try:
        with httpx.Client(follow_redirects=False, timeout=timeout) as client:
            with handles_lock:
                active_handles.append(client)
            for _hop in range(_MAX_DOWNLOAD_REDIRECTS + 1):
                _check_cancelled(cancel_event)
                with client.stream("GET", current_url) as resp:
                    with handles_lock:
                        active_handles.append(resp)
                    try:
                        status_code = getattr(resp, "status_code", 200)
                        headers = getattr(resp, "headers", None)
                        if status_code in {301, 302, 303, 307, 308}:
                            location = str(
                                headers.get("location", "") if headers is not None else ""
                            ).strip()
                            if not location:
                                raise ValueError(
                                    f"Redirect response ({status_code}) missing Location header"
                                )
                            base_url = str(getattr(resp, "url", "") or current_url)
                            next_url = urljoin(base_url, location)
                            current_url = _validate_https_download_url(
                                next_url, label="redirect target"
                            )
                            continue
                        resp.raise_for_status()
                        final_scheme = str(getattr(resp.url, "scheme", "") or "").lower()
                        if final_scheme != "https":
                            raise ValueError(
                                f"Refusing non-HTTPS redirect target: {final_scheme!r}"
                            )
                        total_bytes = _parse_content_length(headers)
                        _check_cancelled(cancel_event)
                        if on_progress is not None:
                            on_progress(0, total_bytes)
                        written = 0
                        with dest_tmp.open("wb") as fh:
                            for chunk in resp.iter_bytes(chunk_size=_DOWNLOAD_CHUNK_BYTES):
                                _check_cancelled(cancel_event)
                                if chunk:
                                    fh.write(chunk)
                                    written += len(chunk)
                                    if on_progress is not None:
                                        on_progress(written, total_bytes)
                            _check_cancelled(cancel_event)
                            fh.flush()
                            os.fsync(fh.fileno())
                        if on_progress is not None:
                            on_progress(written, total_bytes)
                        return
                    finally:
                        with handles_lock, contextlib.suppress(ValueError):
                            active_handles.remove(resp)
            raise ValueError(f"Too many redirects (> {_MAX_DOWNLOAD_REDIRECTS}) downloading model")
    except Exception:
        if cancel_event is not None and cancel_event.is_set():
            _close_active_handles()
            raise VoiceModelDownloadCancelled("模型下载已取消") from None
        raise
    finally:
        done_event.set()
        if watcher is not None:
            watcher.join(timeout=0.5)


def _default_download(
    url: str,
    dest_tmp: pathlib.Path,
    *,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int | None], None] | None = None,
) -> None:
    _check_cancelled(cancel_event)
    if httpx.Client is _ORIG_HTTPX_CLIENT:
        has_running_loop = False
        with contextlib.suppress(RuntimeError):
            asyncio.get_running_loop()
            has_running_loop = True
        if not has_running_loop:
            asyncio.run(
                _default_download_async(
                    url,
                    dest_tmp,
                    cancel_event=cancel_event,
                    on_progress=on_progress,
                )
            )
            return
    _default_download_sync(
        url,
        dest_tmp,
        cancel_event=cancel_event,
        on_progress=on_progress,
    )


def _download_with_tracking(
    url: str,
    dest_tmp: pathlib.Path,
    *,
    filename: str,
    download_fn: DownloadFn | None,
    cancel_event: threading.Event | None,
    tracker: _ProgressTracker | None,
    weight: float = 1.0,
) -> None:
    _check_cancelled(cancel_event)
    if tracker is not None:
        tracker.next_file(filename, weight=weight)
    if download_fn is None:
        _default_download(
            url,
            dest_tmp,
            cancel_event=cancel_event,
            on_progress=tracker.on_download_chunk if tracker is not None else None,
        )
    else:
        download_fn(url, dest_tmp)
        _check_cancelled(cancel_event)
        if tracker is not None:
            size_now = dest_tmp.stat().st_size if dest_tmp.exists() else 0
            tracker.on_download_chunk(size_now, size_now if size_now > 0 else None, force=True)
    _check_cancelled(cancel_event)
    if tracker is not None:
        actual_size = dest_tmp.stat().st_size if dest_tmp.exists() else 0
        tracker.finish_file(actual_size)


class _CancellableFileReader:
    """Bounded binary file reader that checks cancellation and tracks compressed bytes read."""

    def __init__(self, raw_fh: Any, cancel_event: threading.Event | None) -> None:
        self._raw = raw_fh
        self._cancel_event = cancel_event
        self.bytes_read = 0

    def read(self, size: int = -1) -> bytes:
        _check_cancelled(self._cancel_event)
        chunk_cap = _DOWNLOAD_CHUNK_BYTES
        req_size = chunk_cap if (size is None or size < 0 or size > chunk_cap) else size
        data = self._raw.read(req_size)
        if data:
            self.bytes_read += len(data)
        _check_cancelled(self._cancel_event)
        return bytes(data)


def _safe_extract_tar_bz2(
    archive_path: pathlib.Path,
    stage_dir: pathlib.Path,
    *,
    max_extract_bytes: int = _MAX_ARCHIVE_EXTRACT_BYTES,
    cancel_event: threading.Event | None = None,
    on_extract_progress: Callable[[int, int | None, str], None] | None = None,
    display_name: str = "",
) -> None:
    """Safely stream-extract `.tar.bz2` rejecting traversal, symlinks, special files, and tar bombs.

    Uses single-pass streaming (`r|bz2`) with a bounded cancellable reader so cancellation aborts
    immediately even on large archives instead of blocking inside a full upfront `getmembers()` scan.
    """
    _check_cancelled(cancel_event)
    stage_root = stage_dir.resolve()
    byte_limit = max(1, int(max_extract_bytes))
    safe_archive_label = display_name.strip() or archive_path.name
    archive_size = 0
    with contextlib.suppress(OSError):
        archive_size = max(0, int(archive_path.stat().st_size))
    total_for_cb = archive_size if archive_size > 0 else None
    if on_extract_progress is not None:
        on_extract_progress(0, total_for_cb, safe_archive_label)

    declared_total = 0
    extracted_total = 0
    with archive_path.open("rb") as raw_fh:
        reader = _CancellableFileReader(raw_fh, cancel_event)
        with tarfile.open(fileobj=cast(Any, reader), mode="r|bz2") as tf:
            for member in tf:
                _check_cancelled(cancel_event)
                raw_name = member.name
                if not raw_name or raw_name.startswith(("/", "\\")):
                    raise ValueError(f"Unsafe absolute archive member: {raw_name!r}")
                parts = pathlib.PurePosixPath(raw_name.replace("\\", "/")).parts
                if any(part in {"..", ""} for part in parts):
                    raise ValueError(f"Unsafe path-traversal archive member: {raw_name!r}")
                if member.issym() or member.islnk() or member.isdev() or member.isfifo():
                    raise ValueError(f"Unsupported special archive member: {raw_name!r}")
                if not (member.isdir() or member.isreg()):
                    raise ValueError(f"Unsupported archive member type: {raw_name!r}")
                target = (stage_root / pathlib.Path(*parts)).resolve()
                if not target.is_relative_to(stage_root):
                    raise ValueError(f"Archive member escapes target directory: {raw_name!r}")
                if member.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                elif member.isreg():
                    declared_total += max(0, int(member.size))
                    if declared_total > byte_limit:
                        raise ValueError(
                            f"Archive exceeds maximum allowed extracted size ({byte_limit} bytes)"
                        )
                    target.parent.mkdir(parents=True, exist_ok=True)
                    src = tf.extractfile(member)
                    if src is None:
                        raise ValueError(f"Could not read regular archive member: {member.name!r}")
                    with src, target.open("wb") as dst:
                        while True:
                            _check_cancelled(cancel_event)
                            buf = src.read(_DOWNLOAD_CHUNK_BYTES)
                            if not buf:
                                break
                            extracted_total += len(buf)
                            if extracted_total > byte_limit:
                                raise ValueError(
                                    f"Archive exceeds maximum allowed extracted size ({byte_limit} bytes)"
                                )
                            dst.write(buf)
                            if on_extract_progress is not None:
                                prog_bytes = (
                                    min(reader.bytes_read, archive_size)
                                    if archive_size > 0
                                    else extracted_total
                                )
                                on_extract_progress(prog_bytes, total_for_cb, member.name)
                if on_extract_progress is not None:
                    prog_bytes = (
                        min(reader.bytes_read, archive_size)
                        if archive_size > 0
                        else extracted_total
                    )
                    on_extract_progress(prog_bytes, total_for_cb, member.name)
        _check_cancelled(cancel_event)
        if on_extract_progress is not None:
            final_bytes = (
                archive_size if archive_size > 0 else max(reader.bytes_read, extracted_total)
            )
            on_extract_progress(final_bytes, total_for_cb, safe_archive_label)


def _download_atomic_file(
    url: str,
    dest: pathlib.Path,
    *,
    min_bytes: int,
    force: bool,
    download_fn: DownloadFn | None,
    cancel_event: threading.Event | None = None,
    tracker: _ProgressTracker | None = None,
    weight: float = _WEIGHT_SHARED_COMPONENT,
) -> dict[str, Any]:
    _check_cancelled(cancel_event)
    if not force and _valid_model_file(dest, min_bytes):
        return {
            "status": "skipped",
            "path": str(dest),
            "bytes": dest.stat().st_size,
        }
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
    os.close(fd)
    tmp_path = pathlib.Path(tmp_name)
    try:
        _download_with_tracking(
            url,
            tmp_path,
            filename=dest.name,
            download_fn=download_fn,
            cancel_event=cancel_event,
            tracker=tracker,
            weight=weight,
        )
        _check_cancelled(cancel_event)
        if not _valid_model_file(tmp_path, min_bytes):
            size = tmp_path.stat().st_size if tmp_path.exists() else 0
            raise ValueError(
                f"Downloaded {dest.name} is too small ({size} bytes < {min_bytes} bytes)"
            )
        _check_cancelled(cancel_event)
        os.replace(tmp_path, dest)
        return {
            "status": "downloaded",
            "path": str(dest),
            "bytes": dest.stat().st_size,
        }
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def _install_tar_archive(
    models_dir: pathlib.Path,
    *,
    dir_name: str,
    url: str,
    tag: str,
    find_files: Callable[[pathlib.Path], Any | None],
    is_complete: Callable[[Any], bool],
    measure_bytes: Callable[[pathlib.Path, Any], int],
    missing_msg: str,
    incomplete_msg: str,
    force: bool,
    download_fn: DownloadFn | None,
    extra: dict[str, Any] | None = None,
    cancel_event: threading.Event | None = None,
    tracker: _ProgressTracker | None = None,
) -> dict[str, Any]:
    _check_cancelled(cancel_event)
    target_dir = models_dir / dir_name
    meta = dict(extra or {})

    def _result(status: str, files_obj: Any) -> dict[str, Any]:
        return {
            "status": status,
            "path": str(target_dir),
            "model_bytes": measure_bytes(target_dir, files_obj),
            **meta,
        }

    existing = find_files(target_dir)
    if not force and existing is not None and is_complete(existing):
        return _result("skipped", existing)

    models_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_archive_name = tempfile.mkstemp(
        prefix=f".{tag}.", suffix=".tar.bz2.tmp", dir=str(models_dir)
    )
    os.close(fd)
    tmp_archive = pathlib.Path(tmp_archive_name)
    stage_dir = pathlib.Path(tempfile.mkdtemp(prefix=f".{tag}-stage.", dir=str(models_dir)))
    backup_dir: pathlib.Path | None = None
    archive_filename = pathlib.PurePosixPath(urlsplit(url).path).name or f"{dir_name}.tar.bz2"
    try:
        _download_with_tracking(
            url,
            tmp_archive,
            filename=archive_filename,
            download_fn=download_fn,
            cancel_event=cancel_event,
            tracker=tracker,
            weight=_WEIGHT_TAR_DOWNLOAD,
        )
        _check_cancelled(cancel_event)
        if tracker is not None:
            tracker.begin_stage(weight=_WEIGHT_TAR_EXTRACT)
        _safe_extract_tar_bz2(
            tmp_archive,
            stage_dir,
            cancel_event=cancel_event,
            on_extract_progress=tracker.on_extract if tracker is not None else None,
            display_name=archive_filename,
        )
        if tracker is not None:
            tracker.finish_stage()
        _check_cancelled(cancel_event)
        if tracker is not None:
            tracker.on_verify(dir_name, weight=_WEIGHT_VERIFY)

        extracted_dir = stage_dir / dir_name
        if not extracted_dir.is_dir():
            if find_files(stage_dir) is not None:
                extracted_dir = stage_dir
            else:
                found_sub = next(
                    (p for p in stage_dir.iterdir() if p.is_dir() and find_files(p) is not None),
                    None,
                )
                if found_sub is None:
                    raise ValueError(missing_msg)
                extracted_dir = found_sub

        files = find_files(extracted_dir)
        if files is None or not is_complete(files):
            raise ValueError(incomplete_msg)

        _check_cancelled(cancel_event)
        with _target_install_lock(target_dir):
            _check_cancelled(cancel_event)
            existing_now = find_files(target_dir)
            if not force and existing_now is not None and is_complete(existing_now):
                return _result("skipped", existing_now)
            if target_dir.is_symlink() or target_dir.exists():
                backup_dir = pathlib.Path(
                    tempfile.mkdtemp(prefix=f".{tag}-backup.", dir=str(models_dir))
                )
                shutil.rmtree(backup_dir)
                os.replace(target_dir, backup_dir)
            try:
                os.replace(extracted_dir, target_dir)
            except BaseException:
                if backup_dir is not None and (backup_dir.is_symlink() or backup_dir.exists()):
                    if not target_dir.is_symlink() and not target_dir.exists():
                        with contextlib.suppress(OSError):
                            os.replace(backup_dir, target_dir)
                    if target_dir.is_symlink() or target_dir.exists():
                        _remove_path(backup_dir)
                raise
            if backup_dir is not None and (backup_dir.is_symlink() or backup_dir.exists()):
                _remove_path(backup_dir)
            installed = find_files(target_dir)
            assert installed is not None
            return _result("downloaded", installed)
    finally:
        with contextlib.suppress(OSError):
            tmp_archive.unlink(missing_ok=True)
        if stage_dir.is_symlink() or stage_dir.exists():
            _remove_path(stage_dir)


def _install_firered_archive(
    models_dir: pathlib.Path,
    *,
    force: bool,
    download_fn: DownloadFn | None,
    cancel_event: threading.Event | None = None,
    tracker: _ProgressTracker | None = None,
) -> dict[str, Any]:
    return _install_tar_archive(
        models_dir,
        dir_name=FIRERED_ASR2_DIR_NAME,
        url=FIRERED_ASR2_URL,
        tag="firered",
        find_files=_model_files_in_dir,
        is_complete=lambda f: _has_complete_firered_files(*f),
        measure_bytes=lambda _d, f: f[0].stat().st_size,
        missing_msg="Extracted FireRedASR2 archive missing model.onnx/tokens.txt",
        incomplete_msg="Extracted FireRedASR2 model or tokens.txt failed completeness check",
        force=force,
        download_fn=download_fn,
        cancel_event=cancel_event,
        tracker=tracker,
    )


def _qwen3_onnx_weights_bytes(target_dir: pathlib.Path) -> int:
    files = _qwen3_onnx_files_in_dir(target_dir)
    if files is None:
        return 0
    total = 0
    for p in files[:3]:
        with contextlib.suppress(OSError):
            total += p.stat().st_size
    return total


def _install_qwen3_onnx_archive(
    models_dir: pathlib.Path,
    *,
    force: bool,
    download_fn: DownloadFn | None,
    cancel_event: threading.Event | None = None,
    tracker: _ProgressTracker | None = None,
) -> dict[str, Any]:
    return _install_tar_archive(
        models_dir,
        dir_name=QWEN3_ASR_06B_ONNX_DIR_NAME,
        url=QWEN3_ASR_06B_ONNX_URL,
        tag="qwen3-onnx",
        find_files=_qwen3_onnx_files_in_dir,
        is_complete=lambda f: _has_complete_qwen3_onnx_files(*f),
        measure_bytes=lambda d, _f: _qwen3_onnx_weights_bytes(d),
        missing_msg="Extracted Qwen3-ASR ONNX archive missing conv_frontend/encoder/decoder/tokenizer",
        incomplete_msg="Extracted Qwen3-ASR ONNX files failed completeness check",
        force=force,
        download_fn=download_fn,
        extra={"engine": "sherpa_onnx"},
        cancel_event=cancel_event,
        tracker=tracker,
    )


def qwen3_asr_file_url(
    model: LocalAsrModel,
    filename: str,
    *,
    source: DownloadSource = "huggingface",
    repo_id: str = "",
) -> str:
    """Build a strict-HTTPS download URL for a Qwen3-ASR (MLX or PyTorch) artifact file."""
    resolved_repo = repo_id.strip() or qwen3_asr_repo_id(model)
    clean_name = filename.strip()
    if not clean_name or "/" in clean_name or "\\" in clean_name or ".." in clean_name:
        raise ValueError(f"Invalid Qwen3-ASR artifact filename: {filename!r}")
    if source == "modelscope":
        url = f"{MODELSCOPE_BASE_URL}/models/{resolved_repo}/resolve/master/{clean_name}"
    elif source == "huggingface":
        hf_base = (os.environ.get("HF_ENDPOINT", "").strip() or DEFAULT_HF_BASE_URL).rstrip("/")
        url = f"{hf_base}/{resolved_repo}/resolve/main/{clean_name}"
    else:
        raise ValueError(f"Unsupported download source: {source!r}")
    return _validate_https_download_url(url, label="Qwen3-ASR model URL")


def _qwen3_weights_bytes(target_dir: pathlib.Path) -> int:
    total = 0
    try:
        entries = list(target_dir.iterdir())
    except OSError:
        return 0
    for shard in entries:
        if shard.name.startswith(".") or not shard.name.endswith(".safetensors"):
            continue
        with contextlib.suppress(OSError):
            if not shard.is_symlink() and shard.is_file():
                total += shard.stat().st_size
    return total


def _install_qwen3_asr_model(
    models_dir: pathlib.Path,
    *,
    model: LocalAsrModel,
    source: DownloadSource,
    force: bool,
    download_fn: DownloadFn | None,
    engine: Literal["mlx", "torch"] = "mlx",
    cancel_event: threading.Event | None = None,
    tracker: _ProgressTracker | None = None,
    extra_files_after: int = 0,
) -> dict[str, Any]:
    _check_cancelled(cancel_event)
    if engine == "torch":
        repo_id = qwen3_asr_torch_repo_id(model)
        dir_name = qwen3_asr_torch_dir_name(model)
        has_index = model == "qwen3_asr_17b"
    else:
        repo_id = qwen3_asr_repo_id(model)
        dir_name = qwen3_asr_dir_name(model)
        has_index = True

    target_dir = models_dir / dir_name
    if not force and _has_complete_qwen3_asr_dir(target_dir, model=model):
        return {
            "status": "skipped",
            "path": str(target_dir),
            "model_bytes": _qwen3_weights_bytes(target_dir),
            "engine": engine,
        }

    models_dir.mkdir(parents=True, exist_ok=True)
    stage_dir = pathlib.Path(tempfile.mkdtemp(prefix=f".{model}-stage.", dir=str(models_dir)))
    backup_dir: pathlib.Path | None = None
    try:
        meta_files = (
            (*QWEN3_ASR_METADATA_FILES, QWEN3_ASR_INDEX_FILENAME)
            if has_index
            else QWEN3_ASR_METADATA_FILES
        )
        meta_unit_weight = _WEIGHT_QWEN_META / max(1, len(meta_files))
        if tracker is not None:
            tracker.set_file_count(len(meta_files) + 1 + max(0, int(extra_files_after)))
        for fname in meta_files:
            _check_cancelled(cancel_event)
            dst = stage_dir / fname
            _download_with_tracking(
                qwen3_asr_file_url(model, fname, source=source, repo_id=repo_id),
                dst,
                filename=fname,
                download_fn=download_fn,
                cancel_event=cancel_event,
                tracker=tracker,
                weight=meta_unit_weight,
            )
            if not dst.is_file() or dst.stat().st_size <= 0:
                raise ValueError(f"Downloaded {fname} is empty or missing")

        shard_names: list[str] = []
        if has_index:
            idx_obj = json.loads((stage_dir / QWEN3_ASR_INDEX_FILENAME).read_text(encoding="utf-8"))
            weight_map = idx_obj.get("weight_map") if isinstance(idx_obj, dict) else None
            if not isinstance(weight_map, dict) or not weight_map:
                raise ValueError("Qwen3-ASR model.safetensors.index.json missing weight_map")
            seen_shards: set[str] = set()
            for raw_shard in weight_map.values():
                if not isinstance(raw_shard, str) or not _is_safe_shard_filename(raw_shard):
                    raise ValueError(f"Unsafe Qwen3-ASR shard filename: {raw_shard!r}")
                if raw_shard not in seen_shards:
                    seen_shards.add(raw_shard)
                    shard_names.append(raw_shard)
        else:
            shard_names = ["model.safetensors"]

        shard_unit_weight = _WEIGHT_QWEN_SHARDS / max(1, len(shard_names))
        if tracker is not None:
            tracker.set_file_count(
                len(meta_files) + len(shard_names) + max(0, int(extra_files_after))
            )

        for shard_name in shard_names:
            _check_cancelled(cancel_event)
            shard_dst = stage_dir / shard_name
            _download_with_tracking(
                qwen3_asr_file_url(model, shard_name, source=source, repo_id=repo_id),
                shard_dst,
                filename=shard_name,
                download_fn=download_fn,
                cancel_event=cancel_event,
                tracker=tracker,
                weight=shard_unit_weight,
            )

        _check_cancelled(cancel_event)
        if tracker is not None:
            tracker.on_verify(dir_name, weight=_WEIGHT_VERIFY)
        ok_dir, detail = _inspect_qwen3_asr_dir(stage_dir, model=model)
        if not ok_dir:
            raise ValueError(f"Downloaded Qwen3-ASR files failed completeness check: {detail}")

        _check_cancelled(cancel_event)
        with _target_install_lock(target_dir):
            _check_cancelled(cancel_event)
            if not force and _has_complete_qwen3_asr_dir(target_dir, model=model):
                return {
                    "status": "skipped",
                    "path": str(target_dir),
                    "model_bytes": _qwen3_weights_bytes(target_dir),
                    "engine": engine,
                }
            if target_dir.is_symlink() or target_dir.exists():
                backup_dir = pathlib.Path(
                    tempfile.mkdtemp(prefix=f".{model}-backup.", dir=str(models_dir))
                )
                shutil.rmtree(backup_dir)
                os.replace(target_dir, backup_dir)
            try:
                os.replace(stage_dir, target_dir)
            except BaseException:
                if backup_dir is not None and (backup_dir.is_symlink() or backup_dir.exists()):
                    if not target_dir.is_symlink() and not target_dir.exists():
                        with contextlib.suppress(OSError):
                            os.replace(backup_dir, target_dir)
                    if target_dir.is_symlink() or target_dir.exists():
                        _remove_path(backup_dir)
                raise
            if backup_dir is not None and (backup_dir.is_symlink() or backup_dir.exists()):
                _remove_path(backup_dir)
            return {
                "status": "downloaded",
                "path": str(target_dir),
                "model_bytes": _qwen3_weights_bytes(target_dir),
                "engine": engine,
            }
    finally:
        if stage_dir.is_symlink() or stage_dir.exists():
            _remove_path(stage_dir)


def _resolve_models_root(models_dir: str | pathlib.Path = "") -> pathlib.Path:
    return (
        pathlib.Path(models_dir).expanduser()
        if str(models_dir).strip()
        else _default_model_cache_root()
    )


def _known_model_dir_names(asr_model: LocalAsrModel) -> tuple[str, ...]:
    if asr_model == "firered_asr2":
        return (FIRERED_ASR2_DIR_NAME,)
    if asr_model == "qwen3_asr_17b":
        return (
            qwen3_asr_dir_name("qwen3_asr_17b"),
            qwen3_asr_torch_dir_name("qwen3_asr_17b"),
        )
    return (
        qwen3_asr_dir_name("qwen3_asr_06b"),
        QWEN3_ASR_06B_ONNX_DIR_NAME,
        qwen3_asr_torch_dir_name("qwen3_asr_06b"),
    )


def _dir_bytes_no_symlink(path: pathlib.Path) -> int:
    """Measure regular-file bytes under `path` without ever following symlinks."""
    try:
        st = path.lstat()
    except OSError:
        return 0
    if stat.S_ISLNK(st.st_mode):
        return 0
    if stat.S_ISREG(st.st_mode):
        return max(0, int(st.st_size))
    if not stat.S_ISDIR(st.st_mode):
        return 0
    total = 0
    stack: list[pathlib.Path] = [path]
    while stack:
        cur = stack.pop()
        try:
            with os.scandir(cur) as entries:
                for entry in entries:
                    try:
                        if entry.is_symlink():
                            continue
                        if entry.is_dir(follow_symlinks=False):
                            stack.append(pathlib.Path(entry.path))
                        elif entry.is_file(follow_symlinks=False):
                            total += max(0, int(entry.stat(follow_symlinks=False).st_size))
                    except OSError:
                        continue
        except OSError:
            continue
    return total


def _is_model_installed(
    target_root: pathlib.Path,
    *,
    asr_model: LocalAsrModel,
    engine: Qwen3AsrEngine,
) -> bool:
    if asr_model == "firered_asr2":
        files = _model_files_in_dir(target_root / FIRERED_ASR2_DIR_NAME)
        return bool(files is not None and _has_complete_firered_files(*files))
    if engine == "mlx":
        return _has_complete_qwen3_asr_dir(
            target_root / qwen3_asr_dir_name(asr_model), model=asr_model
        )
    if engine == "sherpa_onnx":
        if asr_model != "qwen3_asr_06b":
            return False
        onnx_files = _qwen3_onnx_files_in_dir(target_root / QWEN3_ASR_06B_ONNX_DIR_NAME)
        return bool(onnx_files is not None and _has_complete_qwen3_onnx_files(*onnx_files))
    if engine == "torch":
        return _has_complete_qwen3_asr_dir(
            target_root / qwen3_asr_torch_dir_name(asr_model), model=asr_model
        )
    return False


def inspect_local_voice_models(
    models_dir: str | pathlib.Path = "",
) -> dict[str, Any]:
    """Read-only inventory of all whitelisted local ASR models and shared VAD/GTCRN artifacts."""
    target_root = _resolve_models_root(models_dir)
    is_symlink_root = False
    is_non_dir_root = False
    root_exists = False
    with contextlib.suppress(OSError):
        is_symlink_root = target_root.is_symlink()
    if not is_symlink_root:
        with contextlib.suppress(OSError):
            if target_root.exists():
                if target_root.is_dir():
                    root_exists = True
                else:
                    is_non_dir_root = True

    if is_symlink_root or is_non_dir_root:
        blocked_hint = _SYMLINK_MODELS_DIR_HINT if is_symlink_root else _NON_DIR_MODELS_ROOT_HINT
        blocked_models: list[dict[str, Any]] = []
        for model_id in LOCAL_ASR_MODELS:
            blocked_engine: Qwen3AsrEngine = (
                "sherpa_onnx"
                if model_id == "firered_asr2"
                else resolve_qwen3_asr_engine(model_id, model_dir="", for_install=True)
            )
            blocked_models.append(
                {
                    "id": model_id,
                    "engine": blocked_engine,
                    "installed": False,
                    "installable": False,
                    "install_hint": blocked_hint,
                    "bytes_on_disk": 0,
                    "supports_source_select": False,
                }
            )
        return {
            "models": blocked_models,
            "silero_vad_ready": False,
            "gtcrn_denoiser_ready": False,
        }

    models_out: list[dict[str, Any]] = []
    for model_id in LOCAL_ASR_MODELS:
        engine: Qwen3AsrEngine
        installable: bool
        install_hint = ""
        installed = False
        if model_id == "firered_asr2":
            engine = "sherpa_onnx"
            installable = True
            supports_source_select = False
            if root_exists:
                installed = _is_model_installed(target_root, asr_model=model_id, engine=engine)
        else:
            runtime_matched = False
            if root_exists:
                runtime_engine = resolve_qwen3_asr_engine(
                    model_id,
                    model_dir=str(target_root),
                    for_install=False,
                )
                if runtime_engine != "unsupported" and _is_model_installed(
                    target_root, asr_model=model_id, engine=runtime_engine
                ):
                    engine = runtime_engine
                    installed = True
                    runtime_matched = True
            if not runtime_matched:
                engine = resolve_qwen3_asr_engine(
                    model_id,
                    model_dir=str(target_root) if root_exists else "",
                    for_install=True,
                )
                if root_exists:
                    installed = _is_model_installed(target_root, asr_model=model_id, engine=engine)
            installable = engine != "unsupported"
            if not installable:
                install_hint = (
                    _MISSING_QWEN3_TORCH_MSG
                    if model_id == "qwen3_asr_17b"
                    else _NON_APPLE_SILICON_QWEN3_MSG
                )
            supports_source_select = engine in ("mlx", "torch")

        bytes_on_disk = 0
        if root_exists:
            for dir_name in _known_model_dir_names(model_id):
                bytes_on_disk += _dir_bytes_no_symlink(target_root / dir_name)

        models_out.append(
            {
                "id": model_id,
                "engine": engine,
                "installed": installed,
                "installable": installable,
                "install_hint": install_hint,
                "bytes_on_disk": bytes_on_disk,
                "supports_source_select": supports_source_select,
            }
        )

    silero_vad_ready = (
        _valid_model_file(target_root / SILERO_VAD_FILENAME, _MIN_VAD_MODEL_BYTES)
        if root_exists
        else False
    )
    gtcrn_denoiser_ready = (
        _valid_model_file(target_root / GTCRN_DENOISER_FILENAME, _MIN_DENOISER_MODEL_BYTES)
        if root_exists
        else False
    )
    return {
        "models": models_out,
        "silero_vad_ready": silero_vad_ready,
        "gtcrn_denoiser_ready": gtcrn_denoiser_ready,
    }


def delete_local_voice_model(
    asr_model: str,
    models_dir: str | pathlib.Path = "",
) -> dict[str, Any]:
    """Safely delete a whitelisted local ASR model's directory while keeping shared VAD/GTCRN."""
    if asr_model not in LOCAL_ASR_MODELS:
        raise ValueError(
            f"Unsupported asr_model={asr_model!r}; expected one of {', '.join(LOCAL_ASR_MODELS)}"
        )
    typed_model: LocalAsrModel = asr_model
    target_root = _resolve_models_root(models_dir)
    if target_root.is_symlink():
        raise ValueError("Refusing to delete models inside a symlinked models directory")

    deleted = False
    freed_bytes = 0

    if target_root.exists():
        if not target_root.is_dir():
            raise ValueError("models_dir is not a directory")
        resolved_root = target_root.resolve()
        for dir_name in _known_model_dir_names(typed_model):
            if not dir_name or "/" in dir_name or "\\" in dir_name or dir_name in {".", ".."}:
                raise ValueError(f"Unsafe model directory name: {dir_name!r}")
            candidate = target_root / dir_name
            if not candidate.is_symlink() and not candidate.exists():
                continue
            with _target_install_lock(candidate):
                if candidate.is_symlink():
                    if candidate.parent.resolve() != resolved_root:
                        raise ValueError(
                            f"Refusing to unlink path outside models directory: {dir_name!r}"
                        )
                    candidate.unlink(missing_ok=True)
                    deleted = True
                    continue
                if not candidate.exists():
                    continue
                resolved_candidate = candidate.resolve()
                if (
                    not resolved_candidate.is_relative_to(resolved_root)
                    or resolved_candidate == resolved_root
                    or resolved_candidate.parent != resolved_root
                ):
                    raise ValueError(
                        f"Refusing to delete path outside models directory: {dir_name!r}"
                    )
                size = _dir_bytes_no_symlink(candidate)
                if candidate.is_dir():
                    shutil.rmtree(candidate)
                else:
                    candidate.unlink()
                deleted = True
                freed_bytes += size

    inventory = inspect_local_voice_models(target_root)
    remaining_installed = [m["id"] for m in inventory["models"] if m["installed"]]
    return {
        "ok": True,
        "asr_model": typed_model,
        "deleted": deleted,
        "freed_bytes": freed_bytes,
        "remaining_installed": remaining_installed,
    }


def setup_local_voice_models(
    *,
    models_dir: str | pathlib.Path = "",
    asr_model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL,
    source: DownloadSource = "huggingface",
    skip_vad: bool = False,
    skip_denoiser: bool = False,
    force: bool = False,
    download_fn: DownloadFn | None = None,
    qwen3_engine: Qwen3AsrEngine | None = None,
    cancel_event: threading.Event | None = None,
    progress_cb: ProgressCallback | None = None,
    reject_symlink_root: bool = False,
) -> dict[str, Any]:
    """Download and verify MySky's selected on-device voice bundle.

    Defaults to `qwen3_asr_06b` (Apple Silicon MLX 8bit, or cross-platform sherpa-onnx INT8
    on Windows/Linux) + Silero VAD + GTCRN denoiser. Optional `qwen3_asr_17b` uses MLX 4bit
    on Apple Silicon or official PyTorch/CUDA (`Qwen/Qwen3-ASR-1.7B`) when `qwen-asr` + `torch`
    are installed. Optional `firered_asr2` is NEVER downloaded unless explicitly selected.
    """
    _check_cancelled(cancel_event)
    if asr_model not in LOCAL_ASR_MODELS:
        raise ValueError(
            f"Unsupported asr_model={asr_model!r}; expected one of {', '.join(LOCAL_ASR_MODELS)}"
        )
    if source not in ("huggingface", "modelscope"):
        raise ValueError(f"Unsupported source={source!r}; expected 'huggingface' or 'modelscope'")

    target_root = _resolve_models_root(models_dir)
    if reject_symlink_root:
        if target_root.is_symlink():
            raise ValueError(_SYMLINK_MODELS_DIR_HINT)
        if target_root.exists() and not target_root.is_dir():
            raise ValueError(_NON_DIR_MODELS_ROOT_HINT)

    selected_engine: Qwen3AsrEngine | None = None
    if asr_model != "firered_asr2":
        if qwen3_engine is not None:
            selected_engine = qwen3_engine
        else:
            if not force and not target_root.is_symlink() and target_root.is_dir():
                runtime_engine = resolve_qwen3_asr_engine(
                    asr_model,
                    model_dir=str(target_root),
                    for_install=False,
                )
                if runtime_engine != "unsupported" and _is_model_installed(
                    target_root, asr_model=asr_model, engine=runtime_engine
                ):
                    selected_engine = runtime_engine
            if selected_engine is None:
                selected_engine = resolve_qwen3_asr_engine(asr_model, for_install=True)
        if selected_engine == "unsupported":
            if asr_model == "qwen3_asr_17b":
                raise RuntimeError(_MISSING_QWEN3_TORCH_MSG)
            raise RuntimeError(_NON_APPLE_SILICON_QWEN3_MSG)

    target_root.mkdir(parents=True, exist_ok=True)

    need_vad = (not skip_vad) and (
        force or not _valid_model_file(target_root / SILERO_VAD_FILENAME, _MIN_VAD_MODEL_BYTES)
    )
    need_denoiser = (not skip_denoiser) and (
        force
        or not _valid_model_file(target_root / GTCRN_DENOISER_FILENAME, _MIN_DENOISER_MODEL_BYTES)
    )
    extra_files = (1 if need_vad else 0) + (1 if need_denoiser else 0)

    asr_needs_download = force or not _is_model_installed(
        target_root,
        asr_model=asr_model,
        engine=selected_engine if selected_engine is not None else "sherpa_onnx",
    )
    if asr_needs_download:
        if asr_model == "firered_asr2" or selected_engine == "sherpa_onnx":
            asr_weight = _WEIGHT_TAR_DOWNLOAD + _WEIGHT_TAR_EXTRACT + _WEIGHT_VERIFY
        else:
            asr_weight = _WEIGHT_QWEN_META + _WEIGHT_QWEN_SHARDS + _WEIGHT_VERIFY
        shared_unit_weight = _WEIGHT_SHARED_COMPONENT
        total_weight = asr_weight + (extra_files * shared_unit_weight)
    else:
        shared_unit_weight = 1.0
        total_weight = float(max(1, extra_files))

    initial_total_files = max(1, (1 if asr_needs_download else 0) + extra_files)
    tracker = (
        _ProgressTracker(
            asr_model=asr_model,
            progress_cb=progress_cb,
            total_files=initial_total_files,
            total_weight=total_weight,
        )
        if progress_cb is not None
        else None
    )

    artifacts: dict[str, Any] = {}
    if asr_model == "firered_asr2":
        artifacts["firered_asr2"] = _install_firered_archive(
            target_root,
            force=force,
            download_fn=download_fn,
            cancel_event=cancel_event,
            tracker=tracker,
        )
    elif selected_engine == "sherpa_onnx":
        artifacts[asr_model] = _install_qwen3_onnx_archive(
            target_root,
            force=force,
            download_fn=download_fn,
            cancel_event=cancel_event,
            tracker=tracker,
        )
    else:
        assert selected_engine in ("mlx", "torch")
        artifacts[asr_model] = _install_qwen3_asr_model(
            target_root,
            model=asr_model,
            source=source,
            force=force,
            download_fn=download_fn,
            engine=selected_engine,
            cancel_event=cancel_event,
            tracker=tracker,
            extra_files_after=extra_files,
        )
    _check_cancelled(cancel_event)
    if skip_vad:
        artifacts["silero_vad"] = {"status": "disabled"}
    else:
        artifacts["silero_vad"] = _download_atomic_file(
            SILERO_VAD_URL,
            target_root / SILERO_VAD_FILENAME,
            min_bytes=_MIN_VAD_MODEL_BYTES,
            force=force,
            download_fn=download_fn,
            cancel_event=cancel_event,
            tracker=tracker,
            weight=shared_unit_weight,
        )
    _check_cancelled(cancel_event)
    if skip_denoiser:
        artifacts["gtcrn_denoiser"] = {"status": "disabled"}
    else:
        artifacts["gtcrn_denoiser"] = _download_atomic_file(
            GTCRN_DENOISER_URL,
            target_root / GTCRN_DENOISER_FILENAME,
            min_bytes=_MIN_DENOISER_MODEL_BYTES,
            force=force,
            download_fn=download_fn,
            cancel_event=cancel_event,
            tracker=tracker,
            weight=shared_unit_weight,
        )
    return {
        "ok": True,
        "asr_model": asr_model,
        "models_dir": str(target_root),
        "artifacts": artifacts,
    }
