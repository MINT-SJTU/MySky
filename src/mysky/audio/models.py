"""One-command local voice model installer (`mysky setup-voice`) with safe archive extraction."""

from __future__ import annotations

import contextlib
import os
import pathlib
import shutil
import tarfile
import tempfile
from collections.abc import Callable
from typing import Any
from urllib.parse import urljoin, urlsplit

import httpx

from .asr import (
    _default_model_cache_root,
    _has_complete_firered_files,
    _model_files_in_dir,
)
from .enhancer import _MIN_DENOISER_MODEL_BYTES, _MIN_VAD_MODEL_BYTES, _valid_model_file

FIRERED_ASR2_DIR_NAME = "sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25"
FIRERED_ASR2_URL = (
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/asr-models/"
    "sherpa-onnx-fire-red-asr2-ctc-zh_en-int8-2026-02-25.tar.bz2"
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

        if target_dir.exists():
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
            if backup_dir is not None and backup_dir.exists() and not target_dir.exists():
                with contextlib.suppress(OSError):
                    os.replace(backup_dir, target_dir)
            raise
        if backup_dir is not None and backup_dir.exists():
            shutil.rmtree(backup_dir, ignore_errors=True)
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
        if stage_dir.exists():
            shutil.rmtree(stage_dir, ignore_errors=True)


def setup_local_voice_models(
    *,
    models_dir: str | pathlib.Path = "",
    skip_vad: bool = False,
    skip_denoiser: bool = False,
    force: bool = False,
    download_fn: DownloadFn | None = None,
) -> dict[str, Any]:
    """Download and verify MySky's default local voice bundle (FireRedASR2-CTC + Silero VAD + GTCRN)."""
    target_root = (
        pathlib.Path(models_dir).expanduser()
        if str(models_dir).strip()
        else _default_model_cache_root()
    )
    target_root.mkdir(parents=True, exist_ok=True)
    downloader = download_fn if download_fn is not None else _default_download

    artifacts: dict[str, Any] = {}
    artifacts["firered_asr2"] = _install_firered_archive(
        target_root,
        force=force,
        download_fn=downloader,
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
        "models_dir": str(target_root),
        "artifacts": artifacts,
    }
