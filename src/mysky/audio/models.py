"""One-command local voice model installer (`mysky setup-voice`) with safe archive extraction."""

from __future__ import annotations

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
from typing import Any, Literal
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
_MAX_ARCHIVE_EXTRACT_BYTES = 2 * 1024 * 1024 * 1024  # 2 GiB safety cap against tar bombs
_MAX_DOWNLOAD_REDIRECTS = 10
_INSTALL_LOCK_TIMEOUT_S = 2.5
_INPROC_INSTALL_LOCKS_GUARD = threading.Lock()
_INPROC_INSTALL_LOCKS: dict[str, threading.Lock] = {}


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


def _default_download(url: str, dest_tmp: pathlib.Path) -> None:
    current_url = _validate_https_download_url(url, label="model URL")
    timeout = httpx.Timeout(connect=15.0, read=120.0, write=30.0, pool=15.0)
    with httpx.Client(follow_redirects=False, timeout=timeout) as client:
        for _hop in range(_MAX_DOWNLOAD_REDIRECTS + 1):
            with client.stream("GET", current_url) as resp:
                status_code = getattr(resp, "status_code", 200)
                if status_code in {301, 302, 303, 307, 308}:
                    headers = getattr(resp, "headers", None)
                    location = str(
                        headers.get("location", "") if headers is not None else ""
                    ).strip()
                    if not location:
                        raise ValueError(
                            f"Redirect response ({status_code}) missing Location header"
                        )
                    base_url = str(getattr(resp, "url", "") or current_url)
                    next_url = urljoin(base_url, location)
                    current_url = _validate_https_download_url(next_url, label="redirect target")
                    continue
                resp.raise_for_status()
                final_scheme = str(getattr(resp.url, "scheme", "") or "").lower()
                if final_scheme != "https":
                    raise ValueError(f"Refusing non-HTTPS redirect target: {final_scheme!r}")
                with dest_tmp.open("wb") as fh:
                    for chunk in resp.iter_bytes(chunk_size=1024 * 256):
                        if chunk:
                            fh.write(chunk)
                    fh.flush()
                    os.fsync(fh.fileno())
                return
        raise ValueError(f"Too many redirects (> {_MAX_DOWNLOAD_REDIRECTS}) downloading model")


def _safe_extract_tar_bz2(
    archive_path: pathlib.Path,
    stage_dir: pathlib.Path,
    *,
    max_extract_bytes: int = _MAX_ARCHIVE_EXTRACT_BYTES,
) -> None:
    """Safely extract `.tar.bz2` rejecting traversal, symlinks, special files, and tar bombs."""
    stage_root = stage_dir.resolve()
    byte_limit = max(1, int(max_extract_bytes))
    with tarfile.open(archive_path, mode="r:bz2") as tf:
        members = tf.getmembers()
        declared_total = 0
        for member in members:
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
            if member.isreg():
                declared_total += max(0, int(member.size))
                if declared_total > byte_limit:
                    raise ValueError(
                        f"Archive exceeds maximum allowed extracted size ({byte_limit} bytes)"
                    )

        extracted_total = 0
        for member in members:
            parts = pathlib.PurePosixPath(member.name.replace("\\", "/")).parts
            target = stage_root / pathlib.Path(*parts)
            if member.isdir():
                target.mkdir(parents=True, exist_ok=True)
            elif member.isreg():
                target.parent.mkdir(parents=True, exist_ok=True)
                src = tf.extractfile(member)
                if src is None:
                    raise ValueError(f"Could not read regular archive member: {member.name!r}")
                with src, target.open("wb") as dst:
                    while True:
                        buf = src.read(1024 * 256)
                        if not buf:
                            break
                        extracted_total += len(buf)
                        if extracted_total > byte_limit:
                            raise ValueError(
                                f"Archive exceeds maximum allowed extracted size ({byte_limit} bytes)"
                            )
                        dst.write(buf)


def _download_atomic_file(
    url: str,
    dest: pathlib.Path,
    *,
    min_bytes: int,
    force: bool,
    download_fn: DownloadFn,
) -> dict[str, Any]:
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
        download_fn(url, tmp_path)
        if not _valid_model_file(tmp_path, min_bytes):
            size = tmp_path.stat().st_size if tmp_path.exists() else 0
            raise ValueError(
                f"Downloaded {dest.name} is too small ({size} bytes < {min_bytes} bytes)"
            )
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


def _install_firered_archive(
    models_dir: pathlib.Path,
    *,
    force: bool,
    download_fn: DownloadFn,
) -> dict[str, Any]:
    target_dir = models_dir / FIRERED_ASR2_DIR_NAME
    existing = _model_files_in_dir(target_dir)
    if not force and existing is not None and _has_complete_firered_files(*existing):
        return {
            "status": "skipped",
            "path": str(target_dir),
            "model_bytes": existing[0].stat().st_size,
        }

    models_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_archive_name = tempfile.mkstemp(
        prefix=".firered-asr2.", suffix=".tar.bz2.tmp", dir=str(models_dir)
    )
    os.close(fd)
    tmp_archive = pathlib.Path(tmp_archive_name)
    stage_dir = pathlib.Path(tempfile.mkdtemp(prefix=".firered-stage.", dir=str(models_dir)))
    backup_dir: pathlib.Path | None = None
    try:
        download_fn(FIRERED_ASR2_URL, tmp_archive)
        _safe_extract_tar_bz2(tmp_archive, stage_dir)

        extracted_dir = stage_dir / FIRERED_ASR2_DIR_NAME
        if not extracted_dir.is_dir():
            # Allow archive whose root directory has a slightly different FireRed name or flat files.
            direct = _model_files_in_dir(stage_dir)
            if direct is not None:
                extracted_dir = stage_dir
            else:
                subdirs = [p for p in stage_dir.iterdir() if p.is_dir()]
                found_sub = next((p for p in subdirs if _model_files_in_dir(p) is not None), None)
                if found_sub is None:
                    raise ValueError("Extracted FireRedASR2 archive missing model.onnx/tokens.txt")
                extracted_dir = found_sub

        files = _model_files_in_dir(extracted_dir)
        if files is None or not _has_complete_firered_files(*files):
            raise ValueError("Extracted FireRedASR2 model or tokens.txt failed completeness check")

        with _target_install_lock(target_dir):
            existing_now = _model_files_in_dir(target_dir)
            if (
                not force
                and existing_now is not None
                and _has_complete_firered_files(*existing_now)
            ):
                return {
                    "status": "skipped",
                    "path": str(target_dir),
                    "model_bytes": existing_now[0].stat().st_size,
                }
            if target_dir.is_symlink() or target_dir.exists():
                backup_dir = pathlib.Path(
                    tempfile.mkdtemp(prefix=".firered-backup.", dir=str(models_dir))
                )
                shutil.rmtree(backup_dir)
                os.replace(target_dir, backup_dir)
            try:
                if extracted_dir == stage_dir:
                    os.replace(stage_dir, target_dir)
                else:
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
            installed = _model_files_in_dir(target_dir)
            assert installed is not None
            return {
                "status": "downloaded",
                "path": str(target_dir),
                "model_bytes": installed[0].stat().st_size,
            }
    finally:
        with contextlib.suppress(OSError):
            tmp_archive.unlink(missing_ok=True)
        if stage_dir.is_symlink() or stage_dir.exists():
            _remove_path(stage_dir)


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
    download_fn: DownloadFn,
) -> dict[str, Any]:
    target_dir = models_dir / QWEN3_ASR_06B_ONNX_DIR_NAME
    existing = _qwen3_onnx_files_in_dir(target_dir)
    if not force and existing is not None and _has_complete_qwen3_onnx_files(*existing):
        return {
            "status": "skipped",
            "path": str(target_dir),
            "model_bytes": _qwen3_onnx_weights_bytes(target_dir),
            "engine": "sherpa_onnx",
        }

    models_dir.mkdir(parents=True, exist_ok=True)
    fd, tmp_archive_name = tempfile.mkstemp(
        prefix=".qwen3-asr-06b-onnx.", suffix=".tar.bz2.tmp", dir=str(models_dir)
    )
    os.close(fd)
    tmp_archive = pathlib.Path(tmp_archive_name)
    stage_dir = pathlib.Path(tempfile.mkdtemp(prefix=".qwen3-onnx-stage.", dir=str(models_dir)))
    backup_dir: pathlib.Path | None = None
    try:
        download_fn(QWEN3_ASR_06B_ONNX_URL, tmp_archive)
        _safe_extract_tar_bz2(tmp_archive, stage_dir)

        extracted_dir = stage_dir / QWEN3_ASR_06B_ONNX_DIR_NAME
        if not extracted_dir.is_dir():
            direct = _qwen3_onnx_files_in_dir(stage_dir)
            if direct is not None:
                extracted_dir = stage_dir
            else:
                subdirs = [p for p in stage_dir.iterdir() if p.is_dir()]
                found_sub = next(
                    (p for p in subdirs if _qwen3_onnx_files_in_dir(p) is not None), None
                )
                if found_sub is None:
                    raise ValueError(
                        "Extracted Qwen3-ASR ONNX archive missing conv_frontend/encoder/decoder/tokenizer"
                    )
                extracted_dir = found_sub

        files = _qwen3_onnx_files_in_dir(extracted_dir)
        if files is None or not _has_complete_qwen3_onnx_files(*files):
            raise ValueError("Extracted Qwen3-ASR ONNX files failed completeness check")

        with _target_install_lock(target_dir):
            existing_now = _qwen3_onnx_files_in_dir(target_dir)
            if (
                not force
                and existing_now is not None
                and _has_complete_qwen3_onnx_files(*existing_now)
            ):
                return {
                    "status": "skipped",
                    "path": str(target_dir),
                    "model_bytes": _qwen3_onnx_weights_bytes(target_dir),
                    "engine": "sherpa_onnx",
                }
            if target_dir.is_symlink() or target_dir.exists():
                backup_dir = pathlib.Path(
                    tempfile.mkdtemp(prefix=".qwen3-onnx-backup.", dir=str(models_dir))
                )
                shutil.rmtree(backup_dir)
                os.replace(target_dir, backup_dir)
            try:
                if extracted_dir == stage_dir:
                    os.replace(stage_dir, target_dir)
                else:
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
            return {
                "status": "downloaded",
                "path": str(target_dir),
                "model_bytes": _qwen3_onnx_weights_bytes(target_dir),
                "engine": "sherpa_onnx",
            }
    finally:
        with contextlib.suppress(OSError):
            tmp_archive.unlink(missing_ok=True)
        if stage_dir.is_symlink() or stage_dir.exists():
            _remove_path(stage_dir)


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
    download_fn: DownloadFn,
    engine: Literal["mlx", "torch"] = "mlx",
) -> dict[str, Any]:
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
        for fname in meta_files:
            dst = stage_dir / fname
            download_fn(qwen3_asr_file_url(model, fname, source=source, repo_id=repo_id), dst)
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

        for shard_name in shard_names:
            shard_dst = stage_dir / shard_name
            download_fn(
                qwen3_asr_file_url(model, shard_name, source=source, repo_id=repo_id), shard_dst
            )

        ok_dir, detail = _inspect_qwen3_asr_dir(stage_dir, model=model)
        if not ok_dir:
            raise ValueError(f"Downloaded Qwen3-ASR files failed completeness check: {detail}")

        with _target_install_lock(target_dir):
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
) -> dict[str, Any]:
    """Download and verify MySky's selected on-device voice bundle.

    Defaults to `qwen3_asr_06b` (Apple Silicon MLX 8bit, or cross-platform sherpa-onnx INT8
    on Windows/Linux) + Silero VAD + GTCRN denoiser. Optional `qwen3_asr_17b` uses MLX 4bit
    on Apple Silicon or official PyTorch/CUDA (`Qwen/Qwen3-ASR-1.7B`) when `qwen-asr` + `torch`
    are installed. Optional `firered_asr2` is NEVER downloaded unless explicitly selected.
    """
    if asr_model not in LOCAL_ASR_MODELS:
        raise ValueError(
            f"Unsupported asr_model={asr_model!r}; expected one of {', '.join(LOCAL_ASR_MODELS)}"
        )
    if source not in ("huggingface", "modelscope"):
        raise ValueError(f"Unsupported source={source!r}; expected 'huggingface' or 'modelscope'")

    selected_engine: Qwen3AsrEngine | None = None
    if asr_model != "firered_asr2":
        selected_engine = (
            qwen3_engine
            if qwen3_engine is not None
            else resolve_qwen3_asr_engine(asr_model, for_install=True)
        )
        if selected_engine == "unsupported":
            if asr_model == "qwen3_asr_17b":
                raise RuntimeError(_MISSING_QWEN3_TORCH_MSG)
            raise RuntimeError(_NON_APPLE_SILICON_QWEN3_MSG)

    target_root = (
        pathlib.Path(models_dir).expanduser()
        if str(models_dir).strip()
        else _default_model_cache_root()
    )
    target_root.mkdir(parents=True, exist_ok=True)
    downloader = download_fn if download_fn is not None else _default_download

    artifacts: dict[str, Any] = {}
    if asr_model == "firered_asr2":
        artifacts["firered_asr2"] = _install_firered_archive(
            target_root,
            force=force,
            download_fn=downloader,
        )
    elif selected_engine == "sherpa_onnx":
        artifacts[asr_model] = _install_qwen3_onnx_archive(
            target_root,
            force=force,
            download_fn=downloader,
        )
    else:
        assert selected_engine in ("mlx", "torch")
        artifacts[asr_model] = _install_qwen3_asr_model(
            target_root,
            model=asr_model,
            source=source,
            force=force,
            download_fn=downloader,
            engine=selected_engine,
        )
    if skip_vad:
        artifacts["silero_vad"] = {"status": "disabled"}
    else:
        artifacts["silero_vad"] = _download_atomic_file(
            SILERO_VAD_URL,
            target_root / SILERO_VAD_FILENAME,
            min_bytes=_MIN_VAD_MODEL_BYTES,
            force=force,
            download_fn=downloader,
        )
    if skip_denoiser:
        artifacts["gtcrn_denoiser"] = {"status": "disabled"}
    else:
        artifacts["gtcrn_denoiser"] = _download_atomic_file(
            GTCRN_DENOISER_URL,
            target_root / GTCRN_DENOISER_FILENAME,
            min_bytes=_MIN_DENOISER_MODEL_BYTES,
            force=force,
            download_fn=downloader,
        )
    return {
        "ok": True,
        "asr_model": asr_model,
        "models_dir": str(target_root),
        "artifacts": artifacts,
    }
