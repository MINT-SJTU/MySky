"""One-command local voice model installer (`mysky setup-voice`) with unified cancellable download."""

from __future__ import annotations

import asyncio
import concurrent.futures
import contextlib
import hashlib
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
    QWEN3_ASR_06B_ONNX_DIR_NAME,
    QWEN3_ASR_METADATA_FILES,
    Qwen3AsrEngine,
    _default_model_cache_root,
    _inspect_qwen3_asr_dir,
    _inspect_qwen3_onnx_files,
    _list_visible_safetensors,
    _qwen3_meta,
    _qwen3_onnx_files_in_dir,
    _resolve_qwen3_index_shards,
    _unsupported_msg,
    resolve_qwen3_asr_engine,
)
from .enhancer import _MIN_DENOISER_MODEL_BYTES, _MIN_VAD_MODEL_BYTES, _valid_model_file

DownloadSource = Literal["huggingface", "modelscope"]
DownloadFn = Callable[[str, pathlib.Path], None]
VoiceModelProgressPhase = Literal["downloading", "extracting", "verifying"]

DEFAULT_HF_BASE_URL, MODELSCOPE_BASE_URL = "https://huggingface.co", "https://modelscope.cn"
QWEN3_ASR_INDEX_FILENAME = "model.safetensors.index.json"
_SHERPA_BASE = "https://github.com/k2-fsa/sherpa-onnx/releases/download"
QWEN3_ASR_06B_ONNX_URL = f"{_SHERPA_BASE}/asr-models/{QWEN3_ASR_06B_ONNX_DIR_NAME}.tar.bz2"
SILERO_VAD_FILENAME = "silero_vad.onnx"
SILERO_VAD_URL = f"{_SHERPA_BASE}/asr-models/{SILERO_VAD_FILENAME}"
GTCRN_DENOISER_FILENAME = "gtcrn_simple.onnx"
GTCRN_DENOISER_URL = f"{_SHERPA_BASE}/speech-enhancement-models/{GTCRN_DENOISER_FILENAME}"
_TRUSTED_REDIRECT_SUFFIXES = (
    "huggingface.co",
    "hf.co",
    "hf-mirror.com",
    "modelscope.cn",
    "github.com",
)
_TRUSTED_REDIRECT_EXACT_HOSTS = frozenset(
    {
        "objects.githubusercontent.com",
        "release-assets.githubusercontent.com",
        "github-releases.githubusercontent.com",
    }
)


class VoiceModelDownloadCancelled(RuntimeError):
    """Raised when an in-progress local voice model download/extraction is cancelled."""


@dataclass(frozen=True)
class VoiceModelProgressEvent:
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

_MAX_ARCHIVE_EXTRACT_BYTES = 2 * 1024 * 1024 * 1024
_MAX_DOWNLOAD_BYTES = 4 * 1024 * 1024 * 1024
_MAX_DOWNLOAD_REDIRECTS, _INSTALL_LOCK_TIMEOUT_S = 10, 2.5
_PROGRESS_THROTTLE_S, _PROGRESS_THROTTLE_BYTES, _DOWNLOAD_CHUNK_BYTES = 0.1, 256 * 1024, 64 * 1024
_SYMLINK_HINT = "模型缓存目录为符号链接，已禁用界面下载与删除；请改用普通目录或通过命令行手动管理。"
_NON_DIR_HINT = (
    "模型缓存路径不是有效目录，已禁用界面下载与删除；请检查 MYSKY_LOCAL_ASR_MODEL_DIR 配置。"
)
_W_META, _W_SHARDS, _W_TAR_DL, _W_TAR_EXT, _W_VERIFY, _W_SHARED = 2.0, 90.0, 78.0, 14.0, 2.0, 3.0
_MAX_PCT = 99.9
_INPROC_LOCKS_GUARD = threading.Lock()
_INPROC_LOCKS: dict[str, threading.Lock] = {}


def _check_cancelled(ev: threading.Event | None) -> None:
    if ev is not None and ev.is_set():
        raise VoiceModelDownloadCancelled("模型下载已取消")


def _exists(p: pathlib.Path) -> bool:
    return p.is_symlink() or p.exists()


def _rm(p: pathlib.Path) -> None:
    with contextlib.suppress(OSError):
        p.unlink(missing_ok=True) if (p.is_symlink() or not p.is_dir()) else shutil.rmtree(
            p, ignore_errors=True
        )


def _models_root(models_dir: str | pathlib.Path) -> pathlib.Path:
    s = str(models_dir).strip()
    return pathlib.Path(s).expanduser() if s else _default_model_cache_root()


def _require_known_model(asr_model: str) -> LocalAsrModel:
    if asr_model not in LOCAL_ASR_MODELS:
        raise ValueError(
            f"Unsupported asr_model={asr_model!r}; expected one of {', '.join(LOCAL_ASR_MODELS)}"
        )
    return asr_model


def _install_engine(
    mid: LocalAsrModel, *, model_dir: str = "", explicit: Qwen3AsrEngine | None = None
) -> Qwen3AsrEngine:
    return (
        explicit
        if explicit is not None
        else resolve_qwen3_asr_engine(mid, model_dir=model_dir, for_install=True)
    )


class _ProgressTracker:
    """Throttled, monotonic weighted-stage progress aggregator with per-file real bytes."""

    def __init__(
        self, model: LocalAsrModel, cb: ProgressCallback, n_files: int, tot_w: float
    ) -> None:
        self._model, self._cb = model, cb
        self._thr_s = max(0.0, float(_PROGRESS_THROTTLE_S))
        self._thr_b = max(1, int(_PROGRESS_THROTTLE_BYTES))
        self._fidx, self._fcount = 0, max(1, int(n_files))
        self._cur_file, self._cur_tot = "", cast(int | None, None)
        self._tot_w = max(1e-6, float(tot_w))
        self._done_w = self._stage_w = self._max_pct = self._last_ts = 0.0
        self._last_b, self._last_phase, self._last_fidx = -1, "", -1

    def set_file_count(self, n: int) -> None:
        self._fcount = max(1, int(n), self._fidx)

    def _pct(self, frac: float) -> float:
        eff = self._done_w + self._stage_w * min(1.0, max(0.0, frac))
        self._max_pct = round(min(_MAX_PCT, max(self._max_pct, (eff / self._tot_w) * _MAX_PCT)), 1)
        return self._max_pct

    def stage(self, w: float | None) -> None:
        if w is None:
            self._done_w, self._stage_w = min(self._tot_w, self._done_w + self._stage_w), 0.0
        else:
            self._stage_w, self._last_b = max(0.0, float(w)), -1

    def next_file(self, filename: str, w: float) -> None:
        self._fidx += 1
        self._fcount = max(self._fcount, self._fidx)
        self._cur_file, self._cur_tot = filename, None
        self.stage(w)

    def _emit(
        self,
        phase: VoiceModelProgressPhase,
        cur: int,
        tot: int | None,
        name: str,
        msg: str,
        *,
        force: bool = False,
        fixed_pct: float | None = None,
    ) -> None:
        c, t, now = max(0, int(cur)), (int(tot) if tot and int(tot) > 0 else None), time.monotonic()
        due = (
            force
            or (t is not None and c >= t)
            or phase != self._last_phase
            or self._fidx != self._last_fidx
        )
        if not (due or (now - self._last_ts) >= self._thr_s or (c - self._last_b) >= self._thr_b):
            return
        if fixed_pct is not None:
            indet, out_t, pct = False, None, fixed_pct
        elif t is None:
            indet, out_t, pct = True, None, None
        else:
            out_t = max(c, t)
            indet, pct = False, self._pct(c / out_t)
        self._last_ts, self._last_b, self._last_phase, self._last_fidx = now, c, phase, self._fidx
        self._cb(
            VoiceModelProgressEvent(
                self._model, phase, c, out_t, pct, indet, self._fidx, self._fcount, name, msg
            )
        )

    def on_dl(self, cur: int, tot: int | None, *, force: bool = False) -> None:
        self._cur_tot = int(tot) if tot and int(tot) > 0 else None
        msg = f"正在下载 {self._cur_file}" if self._cur_file else "正在下载模型…"
        self._emit("downloading", cur, tot, self._cur_file, msg, force=force)

    def finish_file(self, actual: int) -> None:
        c = max(0, int(actual))
        if self._last_fidx != self._fidx or self._last_phase != "downloading" or c > self._last_b:
            self.on_dl(c, self._cur_tot, force=True)
        self.stage(None)
        self._cur_tot = None

    def on_extract(self, ext: int, tot: int | None, member: str) -> None:
        name = pathlib.PurePosixPath(member.replace("\\", "/")).name or self._cur_file
        self._emit(
            "extracting", ext, tot, name, f"正在解压 {name}" if name else "正在解压模型归档…"
        )

    def on_verify(self, name: str) -> None:
        self.stage(_W_VERIFY)
        self._emit(
            "verifying", 0, None, name, "正在校验模型完整性…", force=True, fixed_pct=self._pct(1.0)
        )
        self.stage(None)


@contextlib.contextmanager
def _target_install_lock(
    target_dir: pathlib.Path, *, timeout_s: float = _INSTALL_LOCK_TIMEOUT_S
) -> Iterator[None]:
    """Serialize atomic publish, rollback, and cleanup across threads and processes without TMPDIR drift."""

    def _flock(fd: int, *, unlock: bool) -> None:
        if sys.platform == "win32":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK if unlock else msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN if unlock else (fcntl.LOCK_EX | fcntl.LOCK_NB))

    try:
        parent_res = target_dir.parent.resolve()
        slot = str(parent_res / target_dir.name)
    except OSError:
        parent_res = target_dir.parent
        slot = str(target_dir)
    key = hashlib.sha256(slot.encode("utf-8", errors="surrogateescape")).hexdigest()[:24]
    with _INPROC_LOCKS_GUARD:
        lock = _INPROC_LOCKS.setdefault(key, threading.Lock())
    deadline = time.monotonic() + max(0.1, float(timeout_s))
    busy = f"Another MySky installer is updating {target_dir.name}"
    if not lock.acquire(timeout=max(0.05, deadline - time.monotonic())):
        raise BlockingIOError(busy)

    flags = os.O_CREAT | os.O_RDWR | getattr(os, "O_NOFOLLOW", 0)
    lock_path: pathlib.Path | None = None
    unlink_on_exit = False
    if not target_dir.parent.is_symlink() and parent_res.is_dir():
        lock_path = parent_res / f".mysky_model_{key}.lock"
        unlink_on_exit = True
    fd, locked = cast(int | None, None), False
    try:
        if lock_path is not None:
            try:
                fd = os.open(str(lock_path), flags, 0o600)
            except OSError:
                lock_path, unlink_on_exit = None, False
        if fd is None:
            uid = os.getuid() if hasattr(os, "getuid") else 0
            ldir = pathlib.Path(tempfile.gettempdir()) / f"mysky-model-locks-{uid}"
            with contextlib.suppress(OSError):
                ldir.mkdir(mode=0o700, exist_ok=True)
                st = ldir.lstat()
                if stat.S_ISDIR(st.st_mode) and (not hasattr(os, "getuid") or st.st_uid == uid):
                    lock_path = ldir / f"{key}.lock"
                    fd = os.open(str(lock_path), flags, 0o600)
        while lock_path is not None and not locked:
            try:
                if fd is None:
                    fd = os.open(str(lock_path), flags, 0o600)
                _flock(fd, unlock=False)
                if unlink_on_exit and sys.platform != "win32":
                    try:
                        fst, lst = os.fstat(fd), os.lstat(lock_path)
                        same_inode = fst.st_ino == lst.st_ino and fst.st_dev == lst.st_dev
                    except OSError:
                        same_inode = False
                    if not same_inode:
                        with contextlib.suppress(OSError):
                            _flock(fd, unlock=True)
                        with contextlib.suppress(OSError):
                            os.close(fd)
                        fd = None
                        if time.monotonic() >= deadline:
                            raise BlockingIOError(busy)
                        time.sleep(0.01)
                        continue
                locked = True
            except OSError as exc:
                if time.monotonic() >= deadline:
                    raise BlockingIOError(busy) from exc
                time.sleep(0.01)
        yield
    finally:
        if fd is not None:
            if locked and unlink_on_exit and lock_path is not None and sys.platform != "win32":
                with contextlib.suppress(OSError):
                    lock_path.unlink(missing_ok=True)
            if locked:
                with contextlib.suppress(OSError):
                    _flock(fd, unlock=True)
            with contextlib.suppress(OSError):
                os.close(fd)
            if locked and unlink_on_exit and lock_path is not None and sys.platform == "win32":
                with contextlib.suppress(OSError):
                    lock_path.unlink(missing_ok=True)
        lock.release()


def _validate_https_url(url: str, *, label: str = "model URL") -> str:
    p = urlsplit(url)
    if p.scheme.lower() != "https" or not p.hostname:
        raise ValueError(f"Refusing non-HTTPS {label}: {url!r}")
    return url


def _is_trusted_redirect_host(target_host: str, origin_host: str) -> bool:
    h, o = target_host.lower(), origin_host.lower()
    if h == o or h in _TRUSTED_REDIRECT_EXACT_HOSTS:
        return True
    if any(h == s or h.endswith(f".{s}") for s in _TRUSTED_REDIRECT_SUFFIXES):
        return True
    if hf_ep := os.environ.get("HF_ENDPOINT", "").strip():
        ep = urlsplit(hf_ep)
        if ep.scheme.lower() == "https" and ep.hostname and h == ep.hostname.lower():
            return True
    return False


async def _default_download_async(
    url: str,
    dest_tmp: pathlib.Path,
    *,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int | None], None] | None = None,
    max_bytes: int = _MAX_DOWNLOAD_BYTES,
) -> None:
    _check_cancelled(cancel_event)
    cur_url, cap = _validate_https_url(url), max(1, int(max_bytes))
    orig_host = (urlsplit(cur_url).hostname or "").lower()
    timeout = httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0)
    cap_msg = f"Download exceeds maximum allowed size ({cap} bytes)"

    async def _stream() -> None:
        nonlocal cur_url
        async with httpx.AsyncClient(follow_redirects=False, timeout=timeout) as client:
            for _ in range(_MAX_DOWNLOAD_REDIRECTS + 1):
                _check_cancelled(cancel_event)
                async with client.stream("GET", cur_url) as resp:
                    st, hdrs = getattr(resp, "status_code", 200), getattr(resp, "headers", None)
                    if st in {301, 302, 303, 307, 308}:
                        if not (loc := str(hdrs.get("location", "") if hdrs else "").strip()):
                            raise ValueError(f"Redirect response ({st}) missing Location header")
                        nxt = urljoin(str(getattr(resp, "url", "") or cur_url), loc)
                        cur_url = _validate_https_url(nxt, label="redirect target")
                        nxt_host = (urlsplit(cur_url).hostname or "").lower()
                        if not _is_trusted_redirect_host(nxt_host, orig_host):
                            raise ValueError(
                                f"Refusing cross-host redirect to untrusted host: {nxt_host!r}"
                            )
                        continue
                    resp.raise_for_status()
                    if (sch := str(getattr(resp.url, "scheme", "") or "").lower()) != "https":
                        raise ValueError(f"Refusing non-HTTPS redirect target: {sch!r}")
                    if (
                        resp_host := str(getattr(resp.url, "host", "") or "").lower()
                    ) and not _is_trusted_redirect_host(resp_host, orig_host):
                        raise ValueError(
                            f"Refusing cross-host redirect to untrusted host: {resp_host!r}"
                        )
                    total: int | None = None
                    if hdrs and (raw := hdrs.get("content-length")) is not None:
                        with contextlib.suppress(ValueError, TypeError):
                            total = n if (n := int(str(raw).strip())) > 0 else None
                    if total is not None and total > cap:
                        raise ValueError(cap_msg)
                    _check_cancelled(cancel_event)
                    if on_progress:
                        on_progress(0, total)
                    written = 0
                    with dest_tmp.open("wb") as fh:
                        async for chunk in resp.aiter_bytes(chunk_size=_DOWNLOAD_CHUNK_BYTES):
                            _check_cancelled(cancel_event)
                            if chunk:
                                written += len(chunk)
                                if written > cap:
                                    raise ValueError(cap_msg)
                                fh.write(chunk)
                                if on_progress:
                                    on_progress(written, total)
                        _check_cancelled(cancel_event)
                        fh.flush()
                        os.fsync(fh.fileno())
                    if on_progress:
                        on_progress(written, total)
                    return
            raise ValueError(f"Too many redirects (> {_MAX_DOWNLOAD_REDIRECTS}) downloading model")

    task = asyncio.create_task(_stream())
    watcher: asyncio.Task[None] | None = None
    if cancel_event is not None:

        async def _watch() -> None:
            while not cancel_event.is_set():
                await asyncio.sleep(0.05)
            task.cancel()

        watcher = asyncio.create_task(_watch())
    try:
        await task
    except asyncio.CancelledError:
        if cancel_event is not None and cancel_event.is_set():
            raise VoiceModelDownloadCancelled("模型下载已取消") from None
        raise
    finally:
        if watcher is not None:
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)


def _default_download(
    url: str,
    dest_tmp: pathlib.Path,
    *,
    cancel_event: threading.Event | None = None,
    on_progress: Callable[[int, int | None], None] | None = None,
    max_bytes: int = _MAX_DOWNLOAD_BYTES,
) -> None:
    """Single unified cancellable HTTPS streaming downloader backed by `httpx.AsyncClient`."""
    _check_cancelled(cancel_event)
    coro = _default_download_async(
        url, dest_tmp, cancel_event=cancel_event, on_progress=on_progress, max_bytes=max_bytes
    )
    try:
        asyncio.get_running_loop()
    except RuntimeError:
        asyncio.run(coro)
        return
    with concurrent.futures.ThreadPoolExecutor(max_workers=1) as pool:
        pool.submit(asyncio.run, coro).result()


class _CancellableFileReader:
    def __init__(self, raw_fh: Any, ev: threading.Event | None) -> None:
        self._raw, self._ev, self.bytes_read = raw_fh, ev, 0

    def read(self, size: int = -1) -> bytes:
        _check_cancelled(self._ev)
        lim = _DOWNLOAD_CHUNK_BYTES
        if data := self._raw.read(lim if (size is None or size < 0 or size > lim) else size):
            self.bytes_read += len(data)
        _check_cancelled(self._ev)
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
    """Stream-extract `.tar.bz2` rejecting traversal, symlinks, special files, and tar bombs."""
    _check_cancelled(cancel_event)
    root, cap = stage_dir.resolve(), max(1, int(max_extract_bytes))
    cap_msg = f"Archive exceeds maximum allowed extracted size ({cap} bytes)"
    label, arc_sz = display_name.strip() or archive_path.name, 0
    with contextlib.suppress(OSError):
        arc_sz = max(0, int(archive_path.stat().st_size))
    tot_cb = arc_sz or None

    def _prog(cur: int, name: str) -> None:
        if on_extract_progress:
            on_extract_progress(cur, tot_cb, name)

    _prog(0, label)
    declared = extracted = 0
    with archive_path.open("rb") as raw_fh:
        rdr = _CancellableFileReader(raw_fh, cancel_event)
        with tarfile.open(fileobj=cast(Any, rdr), mode="r|bz2") as tf:
            for m in tf:
                _check_cancelled(cancel_event)
                raw = m.name
                if not raw or raw.startswith(("/", "\\")):
                    raise ValueError(f"Unsafe absolute archive member: {raw!r}")
                parts = pathlib.PurePosixPath(raw.replace("\\", "/")).parts
                if any(p in {"..", ""} for p in parts):
                    raise ValueError(f"Unsafe path-traversal archive member: {raw!r}")
                if m.issym() or m.islnk() or m.isdev() or m.isfifo():
                    raise ValueError(f"Unsupported special archive member: {raw!r}")
                if not (m.isdir() or m.isreg()):
                    raise ValueError(f"Unsupported archive member type: {raw!r}")
                target = (root / pathlib.Path(*parts)).resolve()
                if not target.is_relative_to(root):
                    raise ValueError(f"Archive member escapes target directory: {raw!r}")
                if m.isdir():
                    target.mkdir(parents=True, exist_ok=True)
                else:
                    declared += max(0, int(m.size))
                    if declared > cap:
                        raise ValueError(cap_msg)
                    target.parent.mkdir(parents=True, exist_ok=True)
                    if (src := tf.extractfile(m)) is None:
                        raise ValueError(f"Could not read regular archive member: {raw!r}")
                    with src, target.open("wb") as dst:
                        while buf := src.read(_DOWNLOAD_CHUNK_BYTES):
                            _check_cancelled(cancel_event)
                            extracted += len(buf)
                            if extracted > cap:
                                raise ValueError(cap_msg)
                            dst.write(buf)
                            _prog(min(rdr.bytes_read, arc_sz) if arc_sz else extracted, raw)
                _prog(min(rdr.bytes_read, arc_sz) if arc_sz else extracted, raw)
        _check_cancelled(cancel_event)
        _prog(arc_sz or max(rdr.bytes_read, extracted), label)


def qwen3_asr_file_url(
    model: LocalAsrModel,
    filename: str,
    *,
    source: DownloadSource = "huggingface",
    repo_id: str = "",
) -> str:
    """Build a strict-HTTPS download URL for a Qwen3-ASR MLX artifact file."""
    repo, clean = repo_id.strip() or _qwen3_meta(model)[2], filename.strip()
    if not clean or any(tok in clean for tok in ("/", "\\", "..")):
        raise ValueError(f"Invalid Qwen3-ASR artifact filename: {filename!r}")
    if source == "modelscope":
        url = f"{MODELSCOPE_BASE_URL}/models/{repo}/resolve/master/{clean}"
    elif source == "huggingface":
        base = (os.environ.get("HF_ENDPOINT", "").strip() or DEFAULT_HF_BASE_URL).rstrip("/")
        url = f"{base}/{repo}/resolve/main/{clean}"
    else:
        raise ValueError(f"Unsupported download source: {source!r}")
    return _validate_https_url(url, label="Qwen3-ASR model URL")


@dataclass
class _Installer:
    root: pathlib.Path
    force: bool
    download_fn: DownloadFn | None
    cancel_event: threading.Event | None
    tracker: _ProgressTracker | None

    def fetch(self, url: str, dest: pathlib.Path, filename: str, w: float) -> None:
        _check_cancelled(self.cancel_event)
        if self.tracker:
            self.tracker.next_file(filename, w)
        if self.download_fn is None:
            cb = self.tracker.on_dl if self.tracker else None
            _default_download(url, dest, cancel_event=self.cancel_event, on_progress=cb)
        else:
            self.download_fn(url, dest)
            _check_cancelled(self.cancel_event)
            if self.tracker:
                sz = dest.stat().st_size if dest.exists() else 0
                self.tracker.on_dl(sz, sz or None, force=True)
        _check_cancelled(self.cancel_event)
        if self.tracker:
            self.tracker.finish_file(dest.stat().st_size if dest.exists() else 0)

    def atomic_file(self, url: str, dest: pathlib.Path, min_b: int, w: float) -> dict[str, Any]:
        _check_cancelled(self.cancel_event)
        if not self.force and _valid_model_file(dest, min_b):
            return {"status": "skipped", "path": str(dest), "bytes": dest.stat().st_size}
        dest.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".tmp", dir=str(dest.parent))
        os.close(fd)
        tmp_p = pathlib.Path(tmp)
        try:
            self.fetch(url, tmp_p, dest.name, w)
            if not _valid_model_file(tmp_p, min_b):
                sz = tmp_p.stat().st_size if tmp_p.exists() else 0
                raise ValueError(
                    f"Downloaded {dest.name} is too small ({sz} bytes < {min_b} bytes)"
                )
            _check_cancelled(self.cancel_event)
            os.replace(tmp_p, dest)
            return {"status": "downloaded", "path": str(dest), "bytes": dest.stat().st_size}
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_p.unlink(missing_ok=True)
            raise

    def staged_dir(
        self,
        target: pathlib.Path,
        tag: str,
        probe_bytes: Callable[[pathlib.Path], int | None],
        populate: Callable[[pathlib.Path], pathlib.Path],
        extra: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        def _res(st: str, nbytes: int | None = None) -> dict[str, Any]:
            mb = probe_bytes(target) if nbytes is None else nbytes
            return {"status": st, "path": str(target), "model_bytes": mb or 0, **(extra or {})}

        _check_cancelled(self.cancel_event)
        if not self.force and (ready_b := probe_bytes(target)) is not None:
            return _res("skipped", ready_b)
        self.root.mkdir(parents=True, exist_ok=True)
        stage = pathlib.Path(tempfile.mkdtemp(prefix=f".{tag}-stage.", dir=str(self.root)))
        try:
            src = populate(stage)
            _check_cancelled(self.cancel_event)
            with _target_install_lock(target):
                _check_cancelled(self.cancel_event)
                if not self.force and (ready_b := probe_bytes(target)) is not None:
                    return _res("skipped", ready_b)
                backup: pathlib.Path | None = None
                if _exists(target):
                    backup = pathlib.Path(
                        tempfile.mkdtemp(prefix=f".{tag}-backup.", dir=str(self.root))
                    )
                    shutil.rmtree(backup)
                    os.replace(target, backup)
                try:
                    os.replace(src, target)
                except BaseException:
                    if backup and _exists(backup):
                        if not _exists(target):
                            with contextlib.suppress(OSError):
                                os.replace(backup, target)
                        if _exists(target):
                            _rm(backup)
                    raise
                if backup and _exists(backup):
                    _rm(backup)
                return _res("downloaded")
        finally:
            if _exists(stage):
                _rm(stage)

    def install_qwen3_onnx(self) -> dict[str, Any]:
        dname, url, tag = QWEN3_ASR_06B_ONNX_DIR_NAME, QWEN3_ASR_06B_ONNX_URL, "qwen3-onnx"
        arc_name = pathlib.PurePosixPath(urlsplit(url).path).name or f"{dname}.tar.bz2"

        def _probe(d: pathlib.Path) -> int | None:
            ox = _qwen3_onnx_files_in_dir(d)
            if ox is None or not _inspect_qwen3_onnx_files(*ox)[0]:
                return None
            return sum(p.stat().st_size for p in ox[:3])

        def _populate(stage: pathlib.Path) -> pathlib.Path:
            fd, tmp = tempfile.mkstemp(prefix=f".{tag}.", suffix=".tar.bz2.tmp", dir=str(self.root))
            os.close(fd)
            tmp_arc = pathlib.Path(tmp)
            try:
                self.fetch(url, tmp_arc, arc_name, _W_TAR_DL)
                if self.tracker:
                    self.tracker.stage(_W_TAR_EXT)
                cb = self.tracker.on_extract if self.tracker else None
                _safe_extract_tar_bz2(
                    tmp_arc,
                    stage,
                    cancel_event=self.cancel_event,
                    on_extract_progress=cb,
                    display_name=arc_name,
                )
                if self.tracker:
                    self.tracker.stage(None)
                    self.tracker.on_verify(dname)
            finally:
                with contextlib.suppress(OSError):
                    tmp_arc.unlink(missing_ok=True)
            ext = stage / dname
            if not ext.is_dir():
                cand = (
                    stage
                    if _qwen3_onnx_files_in_dir(stage)
                    else next(
                        (p for p in stage.iterdir() if p.is_dir() and _qwen3_onnx_files_in_dir(p)),
                        None,
                    )
                )
                if cand is None:
                    raise ValueError(
                        "Extracted Qwen3-ASR ONNX archive missing conv_frontend/encoder/decoder/tokenizer"
                    )
                ext = cand
            if _probe(ext) is None:
                raise ValueError("Extracted Qwen3-ASR ONNX files failed completeness check")
            return ext

        return self.staged_dir(self.root / dname, tag, _probe, _populate, {"engine": "sherpa_onnx"})

    def install_qwen3_mlx(
        self, model: LocalAsrModel, source: DownloadSource, extra: int
    ) -> dict[str, Any]:
        _, dname, repo_id = _qwen3_meta(model)

        def _url(fname: str) -> str:
            return qwen3_asr_file_url(model, fname, source=source, repo_id=repo_id)

        def _probe(d: pathlib.Path) -> int | None:
            if not _inspect_qwen3_asr_dir(d, model=model)[0]:
                return None
            tot = 0
            for s in _list_visible_safetensors(d) or ():
                with contextlib.suppress(OSError):
                    if not s.is_symlink() and s.is_file():
                        tot += s.stat().st_size
            return tot

        def _populate(stage: pathlib.Path) -> pathlib.Path:
            metas = (*QWEN3_ASR_METADATA_FILES, QWEN3_ASR_INDEX_FILENAME)
            if self.tracker:
                self.tracker.set_file_count(len(metas) + 1 + max(0, int(extra)))
            for fname in metas:
                dst = stage / fname
                self.fetch(_url(fname), dst, fname, _W_META / len(metas))
                if not dst.is_file() or dst.stat().st_size <= 0:
                    raise ValueError(f"Downloaded {fname} is empty or missing")
            if not (shards := _resolve_qwen3_index_shards(stage, base=stage.resolve())):
                raise ValueError("Qwen3-ASR model.safetensors.index.json missing valid weight_map")
            if self.tracker:
                self.tracker.set_file_count(len(metas) + len(shards) + max(0, int(extra)))
            for sh in shards:
                self.fetch(_url(sh), stage / sh, sh, _W_SHARDS / len(shards))
            if self.tracker:
                self.tracker.on_verify(dname)
            ok, detail = _inspect_qwen3_asr_dir(stage, model=model)
            if not ok:
                raise ValueError(f"Downloaded Qwen3-ASR files failed completeness check: {detail}")
            return stage

        return self.staged_dir(self.root / dname, model, _probe, _populate, {"engine": "mlx"})


def _dir_bytes_no_symlink(path: pathlib.Path) -> int:
    try:
        st = path.lstat()
    except OSError:
        return 0
    if stat.S_ISLNK(st.st_mode) or not (stat.S_ISREG(st.st_mode) or stat.S_ISDIR(st.st_mode)):
        return 0
    if stat.S_ISREG(st.st_mode):
        return max(0, int(st.st_size))
    total = 0
    for cur, _, files in os.walk(path, followlinks=False):
        for fn in files:
            with contextlib.suppress(OSError):
                fst = os.lstat(os.path.join(cur, fn))
                if stat.S_ISREG(fst.st_mode):
                    total += max(0, int(fst.st_size))
    return total


def _known_dirs(asr_model: LocalAsrModel) -> tuple[str, ...]:
    if asr_model == "qwen3_asr_17b":
        return (_qwen3_meta("qwen3_asr_17b")[1],)
    return (_qwen3_meta("qwen3_asr_06b")[1], QWEN3_ASR_06B_ONNX_DIR_NAME)


def _is_installed(root: pathlib.Path, *, asr_model: LocalAsrModel, engine: Qwen3AsrEngine) -> bool:
    if engine == "mlx":
        return _inspect_qwen3_asr_dir(root / _qwen3_meta(asr_model)[1], model=asr_model)[0]
    if engine == "sherpa_onnx" and asr_model == "qwen3_asr_06b":
        ox = _qwen3_onnx_files_in_dir(root / QWEN3_ASR_06B_ONNX_DIR_NAME)
        return bool(ox is not None and _inspect_qwen3_onnx_files(*ox)[0])
    return False


def inspect_local_voice_models(models_dir: str | pathlib.Path = "") -> dict[str, Any]:
    """Read-only inventory of all whitelisted local ASR models and shared VAD/GTCRN artifacts."""
    root = _models_root(models_dir)
    is_sym = root_ok = non_dir = False
    with contextlib.suppress(OSError):
        is_sym = root.is_symlink()
    if not is_sym:
        with contextlib.suppress(OSError):
            if root.exists():
                root_ok, non_dir = (True, False) if root.is_dir() else (False, True)
    blocked = _SYMLINK_HINT if is_sym else (_NON_DIR_HINT if non_dir else "")
    models_out: list[dict[str, Any]] = []
    for mid in LOCAL_ASR_MODELS:
        eng = _install_engine(mid, model_dir=str(root) if root_ok else "")
        if blocked:
            inst, able, hint, nbytes, sel = False, False, blocked, 0, False
        else:
            able = eng != "unsupported"
            hint = "" if able else _unsupported_msg(mid)
            sel = eng == "mlx"
            inst = _is_installed(root, asr_model=mid, engine=eng) if root_ok else False
            nbytes = (
                sum(_dir_bytes_no_symlink(root / d) for d in _known_dirs(mid)) if root_ok else 0
            )
        models_out.append(
            {
                "id": mid,
                "engine": eng,
                "installed": inst,
                "installable": able,
                "install_hint": hint,
                "bytes_on_disk": nbytes,
                "supports_source_select": sel,
            }
        )
    vad_ok = root_ok and _valid_model_file(root / SILERO_VAD_FILENAME, _MIN_VAD_MODEL_BYTES)
    dn_ok = root_ok and _valid_model_file(root / GTCRN_DENOISER_FILENAME, _MIN_DENOISER_MODEL_BYTES)
    return {
        "models": models_out,
        "silero_vad_ready": bool(vad_ok),
        "gtcrn_denoiser_ready": bool(dn_ok),
    }


def delete_local_voice_model(asr_model: str, models_dir: str | pathlib.Path = "") -> dict[str, Any]:
    """Safely delete a whitelisted local ASR model's directory while keeping shared VAD/GTCRN."""
    typed = _require_known_model(asr_model)
    root = _models_root(models_dir)
    if root.is_symlink():
        raise ValueError("Refusing to delete models inside a symlinked models directory")
    deleted, freed = False, 0
    if root.exists():
        if not root.is_dir():
            raise ValueError("models_dir is not a directory")
        rroot = root.resolve()
        for dname in _known_dirs(typed):
            if not dname or "/" in dname or "\\" in dname or dname in {".", ".."}:
                raise ValueError(f"Unsafe model directory name: {dname!r}")
            cand = root / dname
            if not _exists(cand):
                continue
            with _target_install_lock(cand):
                if cand.is_symlink():
                    if cand.parent.resolve() != rroot:
                        raise ValueError(
                            f"Refusing to unlink path outside models directory: {dname!r}"
                        )
                    cand.unlink(missing_ok=True)
                    deleted = True
                elif cand.exists():
                    rc = cand.resolve()
                    if not rc.is_relative_to(rroot) or rc == rroot or rc.parent != rroot:
                        raise ValueError(
                            f"Refusing to delete path outside models directory: {dname!r}"
                        )
                    freed += _dir_bytes_no_symlink(cand)
                    shutil.rmtree(cand) if cand.is_dir() else cand.unlink()
                    deleted = True
    inv = inspect_local_voice_models(root)
    return {
        "ok": True,
        "asr_model": typed,
        "deleted": deleted,
        "freed_bytes": freed,
        "remaining_installed": [m["id"] for m in inv["models"] if m["installed"]],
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
    allow_symlink_root: bool = False,
    reject_symlink_root: bool | None = None,
) -> dict[str, Any]:
    """Download and verify MySky's active on-device voice bundle (Qwen3-ASR + Silero VAD + GTCRN)."""
    _check_cancelled(cancel_event)
    typed = _require_known_model(asr_model)
    if source not in ("huggingface", "modelscope"):
        raise ValueError(f"Unsupported source={source!r}; expected 'huggingface' or 'modelscope'")
    root = _models_root(models_dir)
    reject_sym = (
        (not allow_symlink_root) if reject_symlink_root is None else bool(reject_symlink_root)
    )
    if reject_sym:
        if root.is_symlink():
            raise ValueError(_SYMLINK_HINT)
        if root.exists() and not root.is_dir():
            raise ValueError(_NON_DIR_HINT)
    eng = _install_engine(typed, explicit=qwen3_engine)
    if eng == "unsupported":
        raise RuntimeError(_unsupported_msg(typed))
    root.mkdir(parents=True, exist_ok=True)
    shared = (
        ("silero_vad", skip_vad, SILERO_VAD_URL, root / SILERO_VAD_FILENAME, _MIN_VAD_MODEL_BYTES),
        (
            "gtcrn_denoiser",
            skip_denoiser,
            GTCRN_DENOISER_URL,
            root / GTCRN_DENOISER_FILENAME,
            _MIN_DENOISER_MODEL_BYTES,
        ),
    )
    extra = sum(
        1 for _, sk, _, dst, mb in shared if not sk and (force or not _valid_model_file(dst, mb))
    )
    is_tar = eng == "sherpa_onnx"
    asr_dl = force or not _is_installed(root, asr_model=typed, engine=eng)
    asr_w = (_W_TAR_DL + _W_TAR_EXT + _W_VERIFY) if is_tar else (_W_META + _W_SHARDS + _W_VERIFY)
    sh_w, tot_w = (_W_SHARED, asr_w + extra * _W_SHARED) if asr_dl else (1.0, float(max(1, extra)))
    trk = (
        _ProgressTracker(typed, progress_cb, max(1, int(asr_dl) + extra), tot_w)
        if progress_cb
        else None
    )
    inst = _Installer(root, force, download_fn, cancel_event, trk)
    asr_res = inst.install_qwen3_onnx() if is_tar else inst.install_qwen3_mlx(typed, source, extra)
    artifacts: dict[str, Any] = {typed: asr_res}
    for key, skip, url, dest, min_b in shared:
        _check_cancelled(cancel_event)
        artifacts[key] = (
            {"status": "disabled"} if skip else inst.atomic_file(url, dest, min_b, sh_w)
        )
    return {"ok": True, "asr_model": typed, "models_dir": str(root), "artifacts": artifacts}
