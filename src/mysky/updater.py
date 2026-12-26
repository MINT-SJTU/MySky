"""Build metadata resolution, GitHub release/main update checking, and manual fast-forward updater.

Design & safety invariants:
- Background checks are strictly notify-only: the periodic scheduler queries GitHub Releases or
  `main` and updates status snapshots to `update_available`, never mutating the local checkout or
  rebuilding `desktop/dist` without explicit user action (`POST /api/update/apply` or `mysky update`).
- The `release` channel tracks official manually published GitHub Releases only and never falls back
  to untracked `main` commits when no Release exists yet (HTTP 404).
- Version metadata resolves deterministically from live git history (`0.1.<rev-count>`, 8-char SHA,
  UTC commit timestamp), with `build_info.json` / `.mysky_build_info.json` and `mysky.__version__`
  fallback for non-git packaged environments.
- Outbound HTTP requests only target validated HTTPS or loopback HTTP test URLs, forbid embedded
  credentials, reject cross-host redirects and TLS downgrades, enforce `User-Agent: MySky/<ver>`,
  and bound both total request duration (including redirect chains and streamed chunks) and maximum
  response payload bytes.
- Updates NEVER run destructive `npm ci` inside the live Electron workspace and NEVER run
  unconditional `git reset --hard` against user work:
  * Dirty working trees, non-`main` branches, detached `HEAD`, untracked/ignored path collisions,
    mismatched target commits, and mismatched GitHub origin slugs are all rejected before mutating
    `HEAD`.
  * Desktop frontend rebuilds happen in an isolated temporary staging directory BEFORE moving
    `HEAD`; `desktop/dist` is swapped atomically only after `git merge --ff-only` succeeds, leaving
    live `desktop/node_modules` (including running Electron binaries) untouched.
  * A cross-process exclusive repository lock serializes concurrent update processes targeting the
    same checkout, and bidirectional busy checks prevent task runs and updates from overlapping.
- Snapshot persistence writes atomically with `0o700` dir / `0o600` file permissions and never leaks
  raw local filesystem paths or credentials in user-facing messages/errors.
"""

from __future__ import annotations

import asyncio
import contextlib
import ctypes
import errno
import io
import json
import logging
import os
import pathlib
import re
import shutil
import stat
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any, ClassVar, Literal, cast
from urllib.parse import urljoin, urlsplit

import httpx

from . import __version__
from .config import (
    ALLOWED_AUTO_UPDATE_INTERVAL_HOURS,
    DEFAULT_UPDATE_API_URL,
    DEFAULT_UPDATE_REPO,
    UpdateChannel,
    UpdateSettings,
    validate_update_api_url,
    validate_update_repo,
)

_fcntl: Any
try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    _fcntl = None

_msvcrt: Any
try:
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - non-Windows fallback
    _msvcrt = None

_winapi_mod: Any
try:
    import _winapi as _winapi_mod
except ImportError:  # pragma: no cover - non-Windows fallback
    _winapi_mod = None


class _Win32Overlapped(ctypes.Structure):
    _fields_: ClassVar[Any] = [
        ("Internal", ctypes.c_size_t),
        ("InternalHigh", ctypes.c_size_t),
        ("Offset", ctypes.c_ulong),
        ("OffsetHigh", ctypes.c_ulong),
        ("hEvent", ctypes.c_void_p),
    ]


_WIN32_LOCKFILE_FAIL_IMMEDIATELY = 0x00000001
_WIN32_LOCKFILE_EXCLUSIVE_LOCK = 0x00000002
_WIN32_ERROR_LOCK_VIOLATION = 33
_WIN32_KERNEL32: Any = None


def _get_win32_kernel32() -> Any:
    global _WIN32_KERNEL32
    if _WIN32_KERNEL32 is not None:
        return _WIN32_KERNEL32
    windll_cls = getattr(ctypes, "WinDLL", None)
    if windll_cls is None:
        return None
    k32 = windll_cls("kernel32", use_last_error=True)
    k32.LockFileEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.POINTER(_Win32Overlapped),
    ]
    k32.LockFileEx.restype = ctypes.c_int
    k32.UnlockFileEx.argtypes = [
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.c_ulong,
        ctypes.POINTER(_Win32Overlapped),
    ]
    k32.UnlockFileEx.restype = ctypes.c_int
    _WIN32_KERNEL32 = k32
    return k32


def _has_cross_process_fd_lock() -> bool:
    if _fcntl is not None:
        return True
    return sys.platform == "win32" and _msvcrt is not None and _get_win32_kernel32() is not None


def _acquire_fd_lock(fd: int, *, exclusive: bool, nonblocking: bool) -> None:
    if _fcntl is not None:
        flags = _fcntl.LOCK_EX if exclusive else _fcntl.LOCK_SH
        if nonblocking:
            flags |= _fcntl.LOCK_NB
        _fcntl.flock(fd, flags)
        return
    if sys.platform == "win32" and _msvcrt is not None:
        k32 = _get_win32_kernel32()
        if k32 is None:
            return
        handle = _msvcrt.get_osfhandle(fd)
        flags = 0
        if exclusive:
            flags |= _WIN32_LOCKFILE_EXCLUSIVE_LOCK
        if nonblocking:
            flags |= _WIN32_LOCKFILE_FAIL_IMMEDIATELY
        ov = _Win32Overlapped()
        ok = k32.LockFileEx(ctypes.c_void_p(handle), flags, 0, 1, 0, ctypes.byref(ov))
        if not ok:
            err = int(ctypes.get_last_error())
            if err == _WIN32_ERROR_LOCK_VIOLATION:
                raise BlockingIOError(errno.EAGAIN, "Repository lock is held by another process")
            raise OSError(err, f"Win32 LockFileEx failed (err={err})")


def _release_fd_lock(fd: int) -> None:
    if _fcntl is not None:
        _fcntl.flock(fd, _fcntl.LOCK_UN)
        return
    if sys.platform == "win32" and _msvcrt is not None:
        k32 = _get_win32_kernel32()
        if k32 is None:
            return
        handle = _msvcrt.get_osfhandle(fd)
        ov = _Win32Overlapped()
        k32.UnlockFileEx(ctypes.c_void_p(handle), 0, 1, 0, ctypes.byref(ov))


def _is_win32_junction(path: pathlib.Path) -> bool:
    is_junc = getattr(os.path, "isjunction", None)
    if callable(is_junc):
        try:
            return bool(is_junc(path))
        except OSError:
            return False
    if sys.platform == "win32":
        try:
            st = os.lstat(path)
        except OSError:
            return False
        mount_tag = int(getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003))
        return bool(getattr(st, "st_reparse_tag", 0) == mount_tag)
    return False


def _unlink_staged_node_modules(staged_nm: pathlib.Path) -> None:
    """Remove a staged `node_modules` symlink or Windows junction without following into live files."""
    if _is_win32_junction(staged_nm):
        with contextlib.suppress(OSError):
            os.rmdir(staged_nm)
        return
    if staged_nm.is_symlink() or staged_nm.is_file():
        with contextlib.suppress(OSError):
            staged_nm.unlink(missing_ok=True)


def _link_staged_node_modules(live_nm: pathlib.Path, staged_nm: pathlib.Path) -> None:
    """Expose `live_nm` inside the isolated build stage using a symlink (POSIX) or NTFS junction (Windows)."""
    if sys.platform == "win32":
        create_junction = getattr(_winapi_mod, "CreateJunction", None)
        if callable(create_junction):
            create_junction(str(live_nm.resolve()), str(staged_nm))
            return
        os.symlink(live_nm, staged_nm, target_is_directory=True)
        return
    os.symlink(live_nm, staged_nm)


logger = logging.getLogger(__name__)

UpdateState = Literal[
    "idle",
    "checking",
    "up_to_date",
    "update_available",
    "updating",
    "restart_required",
    "error",
]
BuildSource = Literal["git", "build_info", "package"]

DEFAULT_BUILD_INFO_FILENAME = ".mysky_build_info.json"
PACKAGE_BUILD_INFO_FILENAME = "build_info.json"
UPDATE_STATE_FILENAME = "update_state.json"

_VALID_STATES: frozenset[str] = frozenset(
    {
        "idle",
        "checking",
        "up_to_date",
        "update_available",
        "updating",
        "restart_required",
        "error",
    }
)
_VERSION_RE = re.compile(r"^[vV]?(\d+(?:\.\d+)*)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$")
_HEX_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_SAFE_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_SAFE_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$")
_GITHUB_SSH_REMOTE_RE = re.compile(
    r"^(?:ssh://)?git@github\.com[:/]([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$",
    re.IGNORECASE,
)
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_MAX_RELEASE_NOTES_CHARS = 4000
_MAX_SAME_ORIGIN_REDIRECTS = 2
_MAX_HTTP_RESPONSE_BYTES = 512 * 1024

_COMMON_SUBPROCESS_ENV_KEYS: frozenset[str] = frozenset(
    {
        "PATH",
        "HOME",
        "USER",
        "LOGNAME",
        "LANG",
        "LC_ALL",
        "LC_CTYPE",
        "TERM",
        "TMPDIR",
        "TEMP",
        "TMP",
        "XDG_CACHE_HOME",
        "XDG_CONFIG_HOME",
        "HTTP_PROXY",
        "HTTPS_PROXY",
        "NO_PROXY",
        "http_proxy",
        "https_proxy",
        "no_proxy",
        "SSL_CERT_FILE",
        "SSL_CERT_DIR",
        "REQUESTS_CA_BUNDLE",
        "NODE_EXTRA_CA_CERTS",
        "SYSTEMROOT",
        "COMSPEC",
        "APPDATA",
        "LOCALAPPDATA",
        "USERPROFILE",
        "PATHEXT",
        "PROGRAMFILES",
        "PROGRAMFILES(X86)",
        "WINDIR",
        "OS",
        "HOMEDRIVE",
        "HOMEPATH",
    }
)
_GIT_SUBPROCESS_ENV_KEYS: frozenset[str] = _COMMON_SUBPROCESS_ENV_KEYS | frozenset(
    {
        "SSH_AUTH_SOCK",
        "SSH_AGENT_PID",
        "GIT_SSH",
        "GIT_SSH_COMMAND",
        "GIT_ALLOW_PROTOCOL",
        "GIT_CONFIG_GLOBAL",
        "GIT_CONFIG_NOSYSTEM",
        "GIT_AUTHOR_NAME",
        "GIT_AUTHOR_EMAIL",
        "GIT_COMMITTER_NAME",
        "GIT_COMMITTER_EMAIL",
        "GIT_ASKPASS",
    }
)
_NPM_SUBPROCESS_ENV_KEYS: frozenset[str] = _COMMON_SUBPROCESS_ENV_KEYS | frozenset(
    {
        "NODE_OPTIONS",
        "NODE_PATH",
        "NVM_DIR",
        "VOLTA_HOME",
        "FNM_DIR",
    }
)


class _ProcessRepoRWLock:
    """In-process non-blocking shared (task) / exclusive (update) lock per repository."""

    def __init__(self) -> None:
        self._guard = threading.Lock()
        self._readers = 0
        self._writer = False

    def try_acquire_shared(self) -> bool:
        with self._guard:
            if self._writer:
                return False
            self._readers += 1
            return True

    def release_shared(self) -> None:
        with self._guard:
            if self._readers > 0:
                self._readers -= 1

    def try_acquire_exclusive(self) -> bool:
        with self._guard:
            if self._writer or self._readers > 0:
                return False
            self._writer = True
            return True

    def release_exclusive(self) -> None:
        with self._guard:
            self._writer = False


_PROCESS_REPO_LOCKS_GUARD = threading.Lock()
_PROCESS_REPO_LOCKS: dict[pathlib.Path, _ProcessRepoRWLock] = {}

_MSG_BUSY = "当前有任务正在运行，请停止后再更新。"
_MSG_DIRTY = "检测到本地有未提交改动，已跳过更新，请先提交或手动同步"
_MSG_LOCAL_COLLISION = "远端更新包含与本地私有文件同名的路径，已中止更新以保护本地文件。"
_MSG_NOT_GIT = "当前运行目录不是 Git 仓库，无法应用更新，请从 GitHub Release 手动下载最新版。"
_MSG_DETACHED_HEAD = "当前处于游离提交（detached HEAD），已跳过更新，请先切回 main 分支。"
_MSG_FETCH_FAILED = "拉取远端更新失败，请检查网络连接或仓库访问权限。"
_MSG_TARGET_MISMATCH = "远端分支或标签指向的提交与检查结果不一致，已中止更新，请核对仓库来源。"
_MSG_ORIGIN_MISMATCH = "本地 origin 仓库与更新配置仓库不一致，已中止更新。"
_MSG_FF_FAILED = "无法快进合并（本地分支与远端已分叉），请手动同步。"
_MSG_BUILD_FAILED_ABORTED = "桌面前端在隔离目录构建失败，已中止更新并保留更新前版本。"
_MSG_ROLLBACK_FAILED = (
    "更新切换失败且自动回滚未完成，已保留现场与备份，请手动检查 git status 与 desktop 目录。"
)
_MSG_MANUAL_DESKTOP_DEPS = (
    "本次更新包含桌面端依赖变更（package-lock.json），请退出 MySky 后在 desktop 目录手动执行 "
    "npm ci && npm run build:web。"
)
_MSG_DESKTOP_DEPS_MISSING = (
    "检测到 desktop/node_modules 缺失，无法自动重建桌面前端，请先执行 "
    "cd desktop && npm ci && npm run build:web。"
)
_MSG_UPDATE_IN_PROGRESS = "另一更新进程或桌面任务正在执行，请稍后再试。"
_MSG_UP_TO_DATE = "当前已是最新版本"
_MSG_NO_RELEASE = "暂无正式发版，当前版本无需更新。"


def _chmod_best_effort(path: pathlib.Path, mode: int) -> None:
    with contextlib.suppress(OSError):
        os.chmod(path, mode)


def _get_process_repo_lock(lock_path: pathlib.Path) -> _ProcessRepoRWLock:
    key = lock_path.resolve()
    with _PROCESS_REPO_LOCKS_GUARD:
        lock = _PROCESS_REPO_LOCKS.get(key)
        if lock is None:
            lock = _ProcessRepoRWLock()
            _PROCESS_REPO_LOCKS[key] = lock
        return lock


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


def parse_iso_utc(raw: str | None) -> datetime | None:
    """Parse an ISO-8601 timestamp (including trailing `Z` on Python 3.10) into UTC."""
    if not isinstance(raw, str):
        return None
    text = raw.strip()
    if not text:
        return None
    if text.endswith(("Z", "z")):
        text = f"{text[:-1]}+00:00"
    try:
        dt = datetime.fromisoformat(text)
    except ValueError:
        return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def format_iso_utc(dt: datetime | None) -> str | None:
    if dt is None:
        return None
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def utc_now_iso() -> str:
    return utc_now().strftime("%Y-%m-%dT%H:%M:%SZ")


def normalize_version(raw: str | None) -> str:
    if not isinstance(raw, str):
        return ""
    cleaned = raw.strip()
    if cleaned.startswith(("v", "V")) and len(cleaned) > 1 and cleaned[1].isdigit():
        return cleaned[1:]
    return cleaned


def parse_version_tuple(raw: str | None) -> tuple[int, ...] | None:
    """Extract the numeric integer tuple from strings like `v0.1.109` or `0.1.108`."""
    if not isinstance(raw, str):
        return None
    m = _VERSION_RE.fullmatch(raw.strip())
    if not m:
        return None
    return tuple(int(part) for part in m.group(1).split("."))


def _parse_version_parts(raw: str | None) -> tuple[tuple[int, ...], str | None] | None:
    if not isinstance(raw, str):
        return None
    m = _VERSION_RE.fullmatch(raw.strip())
    if not m:
        return None
    core = tuple(int(part) for part in m.group(1).split("."))
    prerelease = m.group(2)
    return core, prerelease


def _compare_prerelease(pre_a: str | None, pre_b: str | None) -> int:
    if pre_a == pre_b:
        return 0
    if pre_a is None:
        return 1
    if pre_b is None:
        return -1
    parts_a = pre_a.split(".")
    parts_b = pre_b.split(".")
    for seg_a, seg_b in zip(parts_a, parts_b, strict=False):
        if seg_a == seg_b:
            continue
        is_num_a = seg_a.isdigit()
        is_num_b = seg_b.isdigit()
        if is_num_a and is_num_b:
            return -1 if int(seg_a) < int(seg_b) else 1
        if is_num_a != is_num_b:
            return -1 if is_num_a else 1
        return -1 if seg_a < seg_b else 1
    if len(parts_a) != len(parts_b):
        return -1 if len(parts_a) < len(parts_b) else 1
    return 0


def compare_versions(version_a: str | None, version_b: str | None) -> int | None:
    """Compare two version strings: returns `-1`, `0`, `1`, or `None` if either is unparseable."""
    parsed_a = _parse_version_parts(version_a)
    parsed_b = _parse_version_parts(version_b)
    if parsed_a is None or parsed_b is None:
        return None
    core_a, pre_a = parsed_a
    core_b, pre_b = parsed_b
    max_len = max(len(core_a), len(core_b))
    padded_a = core_a + (0,) * (max_len - len(core_a))
    padded_b = core_b + (0,) * (max_len - len(core_b))
    if padded_a != padded_b:
        return -1 if padded_a < padded_b else 1
    return _compare_prerelease(pre_a, pre_b)


def is_newer_version(latest: str | None, current: str | None) -> bool:
    return compare_versions(latest, current) == 1


def _is_safe_tag(tag: str | None) -> bool:
    return bool(
        isinstance(tag, str)
        and _SAFE_TAG_RE.fullmatch(tag)
        and ".." not in tag
        and not tag.startswith("-")
    )


def _is_safe_ref(ref: str | None) -> bool:
    return bool(
        isinstance(ref, str)
        and _SAFE_REF_RE.fullmatch(ref)
        and ".." not in ref
        and "//" not in ref
        and not ref.startswith("-")
        and not ref.endswith("/")
    )


def _sanitize_release_url(raw: Any) -> str | None:
    if not isinstance(raw, str):
        return None
    cleaned = raw.strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        return None
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return None
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    if parsed.username is not None or parsed.password is not None or not host:
        return None
    if scheme == "https":
        return cleaned
    if scheme == "http" and host in _LOOPBACK_HOSTS:
        return cleaned
    return None


def _url_origin_key(raw_url: str) -> tuple[str, str, int]:
    parsed = urlsplit(raw_url)
    scheme = (parsed.scheme or "").lower()
    host = (parsed.hostname or "").lower()
    port = parsed.port if parsed.port is not None else (443 if scheme == "https" else 80)
    return (scheme, host, port)


def _extract_github_repo_slug(remote_url: str) -> str | None:
    """Extract `owner/repo` from GitHub HTTPS/SSH remote URLs; return `None` for local paths."""
    cleaned = remote_url.strip()
    if not cleaned:
        return None
    ssh_match = _GITHUB_SSH_REMOTE_RE.fullmatch(cleaned)
    if ssh_match:
        return ssh_match.group(1)
    try:
        parsed = urlsplit(cleaned)
    except ValueError:
        return None
    if (parsed.scheme or "").lower() in {"http", "https"} and (
        parsed.hostname or ""
    ).lower() == "github.com":
        path_part = parsed.path.strip("/")
        if path_part.endswith(".git"):
            path_part = path_part[:-4]
        parts = [p for p in path_part.split("/") if p]
        if len(parts) == 2:
            return f"{parts[0]}/{parts[1]}"
    return None


def _git_env() -> dict[str, str]:
    env = {k: v for k, v in os.environ.items() if k in _GIT_SUBPROCESS_ENV_KEYS}
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _npm_env() -> dict[str, str]:
    env = {
        k: v
        for k, v in os.environ.items()
        if k in _NPM_SUBPROCESS_ENV_KEYS
        or k.startswith("npm_config_")
        or k.startswith("NPM_CONFIG_")
    }
    env["ELECTRON_SKIP_BINARY_DOWNLOAD"] = "1"
    return env


def _run_git(
    repo_root: pathlib.Path,
    args: list[str],
    *,
    timeout_s: float = 15.0,
) -> subprocess.CompletedProcess[str] | None:
    try:
        return subprocess.run(
            ["git", "-C", str(repo_root), *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout_s,
            env=_git_env(),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _run_git_bytes(
    repo_root: pathlib.Path,
    args: list[str],
    *,
    timeout_s: float = 30.0,
) -> subprocess.CompletedProcess[bytes] | None:
    try:
        return subprocess.run(
            ["git", "-C", str(repo_root), *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            timeout=timeout_s,
            env=_git_env(),
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return None


def _safe_extract_tar_bytes(raw_tar: bytes, dest_dir: pathlib.Path) -> None:
    dest_resolved = dest_dir.resolve()
    with tarfile.open(fileobj=io.BytesIO(raw_tar), mode="r:") as tf:
        members = tf.getmembers()
        for member in members:
            name = member.name
            if not name or name.startswith("/") or "\\" in name:
                raise _DesktopBuildError("desktop_stage_invalid_archive")
            target = (dest_resolved / name).resolve()
            if target != dest_resolved and dest_resolved not in target.parents:
                raise _DesktopBuildError("desktop_stage_invalid_archive")
            if member.isdev() or member.isfifo():
                raise _DesktopBuildError("desktop_stage_invalid_archive")
            if member.issym() or member.islnk():
                link_target = (target.parent / member.linkname).resolve()
                if link_target != dest_resolved and dest_resolved not in link_target.parents:
                    raise _DesktopBuildError("desktop_stage_invalid_archive")
        if hasattr(tarfile, "data_filter"):
            tf.extractall(path=dest_resolved, members=members, filter="data")
        else:
            tf.extractall(path=dest_resolved, members=members)


def _list_tracked_paths(repo_root: pathlib.Path, commit_sha: str) -> set[str] | None:
    proc = _run_git(
        repo_root,
        ["-c", "core.quotepath=false", "ls-tree", "-r", "--name-only", commit_sha],
        timeout_s=15.0,
    )
    if proc is None or proc.returncode != 0:
        return None
    return {line.strip() for line in proc.stdout.splitlines() if line.strip()}


def _has_local_path_collision(
    repo_root: pathlib.Path,
    prev_head: str,
    fetched_head: str,
) -> bool:
    """Return True if incoming newly-tracked paths collide with existing untracked/ignored files."""
    current_tracked = _list_tracked_paths(repo_root, prev_head)
    incoming_tracked = _list_tracked_paths(repo_root, fetched_head)
    if current_tracked is None or incoming_tracked is None:
        return False
    new_paths = incoming_tracked - current_tracked
    for rel in new_paths:
        target = repo_root / rel
        if target.exists() or target.is_symlink():
            return True
        parent = target.parent
        while parent != repo_root and repo_root in parent.parents:
            if (parent.exists() or parent.is_symlink()) and not parent.is_dir():
                return True
            parent = parent.parent
    return False


@dataclass(frozen=True)
class BuildInfo:
    """Resolved runtime build version, short commit SHA, and UTC release timestamp."""

    version: str
    commit: str = ""
    released_at: str | None = None
    source: BuildSource = "package"

    def format_cli_version(self) -> str:
        details: list[str] = []
        if self.commit:
            details.append(self.commit)
        if self.released_at:
            details.append(self.released_at)
        if details:
            return f"mysky {self.version} ({', '.join(details)})"
        return f"mysky {self.version}"


def default_repo_root() -> pathlib.Path:
    """Return the repository root when running from a source checkout."""
    return pathlib.Path(__file__).resolve().parents[2]


def _read_build_info_file(path: pathlib.Path) -> BuildInfo | None:
    if not path.is_file():
        return None
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(raw, dict):
        return None
    version = normalize_version(raw.get("version"))
    if not version:
        return None
    raw_commit = raw.get("commit")
    commit = raw_commit.strip()[:8].lower() if isinstance(raw_commit, str) else ""
    released_at = format_iso_utc(parse_iso_utc(raw.get("released_at")))
    return BuildInfo(
        version=version,
        commit=commit,
        released_at=released_at,
        source="build_info",
    )


def _resolve_git_build_info(repo_root: pathlib.Path) -> tuple[BuildInfo, bool] | None:
    """Resolve `(BuildInfo, is_shallow)` from a local git repository."""
    if not (repo_root / ".git").exists():
        return None
    count_proc = _run_git(repo_root, ["rev-list", "--count", "HEAD"], timeout_s=5.0)
    sha_proc = _run_git(repo_root, ["rev-parse", "HEAD"], timeout_s=5.0)
    if (
        count_proc is None
        or sha_proc is None
        or count_proc.returncode != 0
        or sha_proc.returncode != 0
    ):
        return None
    raw_count = count_proc.stdout.strip()
    full_sha = sha_proc.stdout.strip()
    if not raw_count.isdigit() or not _HEX_SHA_RE.fullmatch(full_sha):
        return None
    date_proc = _run_git(repo_root, ["show", "-s", "--format=%cI", "HEAD"], timeout_s=5.0)
    released_at = (
        format_iso_utc(parse_iso_utc(date_proc.stdout.strip()))
        if date_proc is not None and date_proc.returncode == 0
        else None
    )
    shallow_proc = _run_git(repo_root, ["rev-parse", "--is-shallow-repository"], timeout_s=5.0)
    is_shallow = (
        shallow_proc is not None
        and shallow_proc.returncode == 0
        and shallow_proc.stdout.strip().lower() == "true"
    )
    info = BuildInfo(
        version=f"0.1.{int(raw_count)}",
        commit=full_sha[:8].lower(),
        released_at=released_at,
        source="git",
    )
    return info, is_shallow


def resolve_build_info(
    repo_root: pathlib.Path | None = None,
    *,
    build_info_path: pathlib.Path | None = None,
) -> BuildInfo:
    """Resolve current version/commit/timestamp from git, build_info.json, or package fallback."""
    if build_info_path is not None:
        explicit = _read_build_info_file(build_info_path)
        if explicit is not None:
            return explicit

    root = repo_root if repo_root is not None else default_repo_root()
    candidates = [root / DEFAULT_BUILD_INFO_FILENAME]
    if repo_root is None:
        candidates.append(pathlib.Path(__file__).resolve().parent / PACKAGE_BUILD_INFO_FILENAME)

    file_info: BuildInfo | None = None
    for candidate in candidates:
        file_info = _read_build_info_file(candidate)
        if file_info is not None:
            break

    git_resolved = _resolve_git_build_info(root)
    if git_resolved is not None:
        git_info, is_shallow = git_resolved
        if (
            is_shallow
            and file_info is not None
            and (not file_info.commit or file_info.commit == git_info.commit)
        ):
            return replace(
                file_info,
                commit=git_info.commit,
                released_at=file_info.released_at or git_info.released_at,
            )
        return git_info

    if file_info is not None:
        return file_info

    return BuildInfo(version=__version__, commit="", released_at=None, source="package")


def format_version_string(repo_root: pathlib.Path | None = None) -> str:
    """Format human-readable CLI `--version` output including commit and UTC release time."""
    return resolve_build_info(repo_root).format_cli_version()


@dataclass(frozen=True)
class UpdateStatusSnapshot:
    """JSON-serializable update status contract shared across UI routes and `/api/health`."""

    state: UpdateState = "idle"
    repo: str = DEFAULT_UPDATE_REPO
    channel: UpdateChannel = "release"
    auto_update_enabled: bool = True
    auto_update_interval_hours: int = 24
    current_version: str = __version__
    current_commit: str = ""
    current_released_at: str | None = None
    latest_version: str | None = None
    latest_tag: str | None = None
    latest_commit: str | None = None
    latest_released_at: str | None = None
    release_notes: str = ""
    release_url: str | None = None
    update_available: bool = False
    restart_required: bool = False
    can_auto_apply: bool = False
    dirty_working_tree: bool = False
    busy_deferred: bool = False
    last_checked_at: str | None = None
    next_check_at: str | None = None
    last_updated_at: str | None = None
    message: str = ""
    error: str = ""

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class UpdateBusyError(RuntimeError):
    """Raised when an update apply is attempted while a desktop task is active."""

    def __init__(self, snapshot: UpdateStatusSnapshot) -> None:
        super().__init__(_MSG_BUSY)
        self.snapshot = snapshot


class _UpdateSecurityError(RuntimeError):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.user_message = message


class _UpdateHttpError(RuntimeError):
    def __init__(self, status_code: int) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code


class _DesktopBuildError(RuntimeError):
    def __init__(self, code: str) -> None:
        super().__init__(code)
        self.code = code


class _DesktopSwapError(_DesktopBuildError):
    def __init__(self, code: str, *, restored_ok: bool) -> None:
        super().__init__(code)
        self.restored_ok = restored_ok


@dataclass(frozen=True)
class _CheckedTarget:
    repo: str
    channel: UpdateChannel
    channel_gen: int
    target_ref: str
    expected_commit: str | None


@dataclass(frozen=True)
class _GitApplyOutcome:
    kind: Literal[
        "updated",
        "already_up_to_date",
        "cancelled_stale",
        "not_git",
        "dirty",
        "local_collision",
        "unsupported_branch",
        "origin_mismatch",
        "fetch_failed",
        "target_mismatch",
        "ff_failed",
        "build_failed_aborted",
        "rollback_failed",
        "manual_desktop_deps",
        "desktop_deps_missing",
        "busy_other_process",
        "busy_task",
    ]
    new_info: BuildInfo | None = None
    detail_code: str = ""
    detail_message: str = ""


_ERROR_OUTCOME_SPECS: dict[str, tuple[bool, bool, str, str]] = {
    "not_git": (False, False, _MSG_NOT_GIT, "not_a_git_repository"),
    "unsupported_branch": (False, False, _MSG_DETACHED_HEAD, "unsupported_branch"),
    "dirty": (True, True, _MSG_DIRTY, "dirty_working_tree"),
    "local_collision": (True, True, _MSG_LOCAL_COLLISION, "local_file_collision"),
    "origin_mismatch": (False, False, _MSG_ORIGIN_MISMATCH, "origin_repo_mismatch"),
    "target_mismatch": (True, False, _MSG_TARGET_MISMATCH, "target_commit_mismatch"),
    "fetch_failed": (True, False, _MSG_FETCH_FAILED, "git_fetch_failed"),
    "ff_failed": (True, False, _MSG_FF_FAILED, "fast_forward_failed"),
    "manual_desktop_deps": (False, False, _MSG_MANUAL_DESKTOP_DEPS, "manual_desktop_deps_required"),
    "desktop_deps_missing": (
        False,
        False,
        _MSG_DESKTOP_DEPS_MISSING,
        "desktop_node_modules_missing",
    ),
    "build_failed_aborted": (True, False, _MSG_BUILD_FAILED_ABORTED, "desktop_build_failed"),
    "rollback_failed": (False, False, _MSG_ROLLBACK_FAILED, "rollback_failed"),
}


class UpdateManager:
    """Manages periodic notify-only update checks, manual git fast-forward updates, and state."""

    def __init__(
        self,
        update_settings: UpdateSettings | None = None,
        *,
        state_dir: pathlib.Path | None = None,
        repo_root: pathlib.Path | None = None,
        is_busy: Callable[[], bool] | None = None,
        build_info: BuildInfo | None = None,
        now_fn: Callable[[], datetime] | None = None,
        npm_executable: str = "npm",
    ) -> None:
        cfg = update_settings or UpdateSettings()
        self._repo = validate_update_repo(cfg.repo)
        self._api_base_url = validate_update_api_url(cfg.api_base_url)
        self._enabled = bool(cfg.enabled)
        self._interval_hours = int(cfg.interval_hours)
        self._channel: UpdateChannel = cfg.channel
        self._startup_delay_s = float(cfg.startup_delay_s)
        self._timeout_s = float(cfg.request_timeout_s)
        self._state_dir = state_dir
        self._state_path = (state_dir / UPDATE_STATE_FILENAME) if state_dir is not None else None
        self._state_lock_path = (
            (state_dir / ".update_state.lock") if state_dir is not None else None
        )
        self._repo_root = (
            repo_root.resolve() if repo_root is not None else default_repo_root().resolve()
        )
        self._is_busy_cb = is_busy or (lambda: False)
        self._now_fn = now_fn or utc_now
        self._npm_executable = npm_executable
        self._build_info = (
            build_info if build_info is not None else resolve_build_info(self._repo_root)
        )
        self._state_lock = threading.Lock()
        self._op_lock = asyncio.Lock()
        self._channel_gen = 0
        self._checked_target: _CheckedTarget | None = None
        self._applying = False
        self._last_state_stat: tuple[int, int, int] | None = None
        self._cached_apply_lock_path: pathlib.Path | None = None
        self._task_lock_guard = threading.Lock()
        self._task_lock_fd: int | None = None
        self._task_lock_rw: _ProcessRepoRWLock | None = None
        self._in_flight_checks: dict[
            tuple[str, UpdateChannel, int], asyncio.Task[UpdateStatusSnapshot]
        ] = {}
        self._bg_task: asyncio.Task[None] | None = None
        self._schedule_wake: asyncio.Event | None = None
        self._closed = False

        can_apply = self._detect_git_checkout_fast()
        self._snapshot = UpdateStatusSnapshot(
            state="idle",
            repo=self._repo,
            channel=self._channel,
            auto_update_enabled=self._enabled,
            auto_update_interval_hours=self._interval_hours,
            current_version=self._build_info.version,
            current_commit=self._build_info.commit,
            current_released_at=self._build_info.released_at,
            can_auto_apply=can_apply,
        )
        self._load_persisted_state()

    @property
    def build_info(self) -> BuildInfo:
        return self._build_info

    @property
    def state_path(self) -> pathlib.Path | None:
        return self._state_path

    def is_updating(self) -> bool:
        """Return True while an update apply is actively in progress."""
        with self._state_lock:
            return self._applying or self._snapshot.state == "updating"

    def _sync_external_state_if_newer(self) -> None:
        if self._state_path is None:
            return
        with self._state_lock:
            if self._applying or self._snapshot.state in {"checking", "updating"}:
                return
            last_stat = self._last_state_stat
        try:
            st = self._state_path.stat()
        except OSError:
            return
        cur_stat = (st.st_mtime_ns, st.st_size, st.st_ino)
        if cur_stat == last_stat:
            return
        self._load_persisted_state()

    def snapshot(self) -> UpdateStatusSnapshot:
        self._sync_external_state_if_newer()
        with self._state_lock:
            return self._snapshot

    def status_dict(self) -> dict[str, Any]:
        return self.snapshot().to_dict()

    def _detect_git_checkout_fast(self) -> bool:
        return (self._repo_root / ".git").exists()

    def _inspect_local_repo_detailed(self) -> tuple[bool, bool, str | None]:
        """Return `(is_git_repo, dirty_working_tree, branch_name)` for `self._repo_root`."""
        if not (self._repo_root / ".git").exists():
            return False, False, None
        inside = _run_git(self._repo_root, ["rev-parse", "--is-inside-work-tree"], timeout_s=5.0)
        if inside is None or inside.returncode != 0 or inside.stdout.strip().lower() != "true":
            return False, False, None
        status = _run_git(
            self._repo_root,
            ["status", "--porcelain", "--untracked-files=normal"],
            timeout_s=10.0,
        )
        if status is None or status.returncode != 0:
            return False, False, None
        dirty = bool(status.stdout.strip())
        branch_proc = _run_git(
            self._repo_root, ["symbolic-ref", "--short", "-q", "HEAD"], timeout_s=5.0
        )
        branch: str | None = None
        if branch_proc is not None and branch_proc.returncode == 0:
            raw_branch = branch_proc.stdout.strip()
            branch = raw_branch or None
        return True, dirty, branch

    def _inspect_local_repo(self) -> tuple[bool, bool]:
        """Return `(can_auto_apply, dirty_working_tree)` for `self._repo_root`."""
        is_git, dirty, branch = self._inspect_local_repo_detailed()
        return (is_git and branch == "main"), dirty

    def _is_commit_ancestor_of_head(self, commit_sha: str) -> bool:
        if not _HEX_SHA_RE.fullmatch(commit_sha) or not self._detect_git_checkout_fast():
            return False
        proc = _run_git(
            self._repo_root,
            ["merge-base", "--is-ancestor", commit_sha, "HEAD"],
            timeout_s=5.0,
        )
        return proc is not None and proc.returncode == 0

    def _is_tag_at_or_ancestor_of_head(self, tag: str) -> tuple[bool, str | None]:
        """Check whether `tag` already points at or before `HEAD` (even in shallow clones)."""
        if not _is_safe_tag(tag) or not self._detect_git_checkout_fast():
            return False, None
        pts = _run_git(
            self._repo_root,
            ["tag", "--points-at", "HEAD", "--list", tag],
            timeout_s=5.0,
        )
        if pts is not None and pts.returncode == 0:
            tags = {line.strip() for line in pts.stdout.splitlines() if line.strip()}
            if tag in tags:
                head_proc = _run_git(self._repo_root, ["rev-parse", "HEAD"], timeout_s=5.0)
                head_sha = (
                    head_proc.stdout.strip().lower()
                    if head_proc is not None and head_proc.returncode == 0
                    else None
                )
                return True, head_sha
        local_tag_proc = _run_git(
            self._repo_root,
            ["rev-parse", "--verify", "--quiet", f"refs/tags/{tag}^{{commit}}"],
            timeout_s=5.0,
        )
        if local_tag_proc is not None and local_tag_proc.returncode == 0:
            tag_sha = local_tag_proc.stdout.strip().lower()
            if _HEX_SHA_RE.fullmatch(tag_sha):
                cur_commit = self._build_info.commit.lower()
                if (cur_commit and tag_sha.startswith(cur_commit)) or (
                    self._is_commit_ancestor_of_head(tag_sha)
                ):
                    return True, tag_sha
                return False, tag_sha
        # Fallback for shallow `--no-tags` clones where tag is only on origin.
        remote_proc = _run_git(
            self._repo_root,
            ["ls-remote", "--tags", "origin", f"refs/tags/{tag}", f"refs/tags/{tag}^{{}}"],
            timeout_s=8.0,
        )
        if remote_proc is not None and remote_proc.returncode == 0 and remote_proc.stdout.strip():
            peeled: str | None = None
            direct: str | None = None
            for line in remote_proc.stdout.splitlines():
                parts = line.split()
                if len(parts) < 2 or not _HEX_SHA_RE.fullmatch(parts[0]):
                    continue
                if parts[1] == f"refs/tags/{tag}^{{}}":
                    peeled = parts[0].lower()
                elif parts[1] == f"refs/tags/{tag}":
                    direct = parts[0].lower()
            resolved_sha = peeled or direct
            if resolved_sha:
                cur_commit = self._build_info.commit.lower()
                if (cur_commit and resolved_sha.startswith(cur_commit)) or (
                    self._is_commit_ancestor_of_head(resolved_sha)
                ):
                    return True, resolved_sha
                return False, resolved_sha
        return False, None

    def _compute_next_check_at(self, ref_time: datetime | None) -> str | None:
        if not self._enabled or self._interval_hours <= 0:
            return None
        if ref_time is None:
            return None
        return format_iso_utc(ref_time + timedelta(hours=self._interval_hours))

    def _set_snapshot(
        self, snap: UpdateStatusSnapshot, *, persist: bool = False
    ) -> UpdateStatusSnapshot:
        with self._state_lock:
            self._snapshot = snap
        if persist:
            self._persist_snapshot_best_effort(snap)
        return snap

    @contextlib.contextmanager
    def _file_lock(self) -> Iterator[None]:
        if self._state_dir is None or self._state_lock_path is None:
            yield
            return
        self._state_dir.mkdir(parents=True, exist_ok=True)
        _chmod_best_effort(self._state_dir, 0o700)
        if not _has_cross_process_fd_lock():
            yield
            return
        fd = os.open(str(self._state_lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        _chmod_best_effort(self._state_lock_path, 0o600)
        try:
            _acquire_fd_lock(fd, exclusive=True, nonblocking=False)
            try:
                yield
            finally:
                with contextlib.suppress(OSError):
                    _release_fd_lock(fd)
        finally:
            os.close(fd)

    def _resolve_apply_lock_path(self) -> pathlib.Path | None:
        if self._cached_apply_lock_path is not None:
            return self._cached_apply_lock_path
        dot_git = self._repo_root / ".git"
        if dot_git.is_dir():
            self._cached_apply_lock_path = dot_git / "mysky-update-apply.lock"
            return self._cached_apply_lock_path
        if dot_git.exists():
            common_proc = _run_git(
                self._repo_root, ["rev-parse", "--git-common-dir"], timeout_s=5.0
            )
            if common_proc is not None and common_proc.returncode == 0:
                raw = common_proc.stdout.strip()
                if raw:
                    common_dir = pathlib.Path(raw)
                    if not common_dir.is_absolute():
                        common_dir = (self._repo_root / common_dir).resolve()
                    if common_dir.is_dir():
                        self._cached_apply_lock_path = common_dir / "mysky-update-apply.lock"
                        return self._cached_apply_lock_path
        if self._state_dir is not None:
            self._state_dir.mkdir(parents=True, exist_ok=True)
            _chmod_best_effort(self._state_dir, 0o700)
            self._cached_apply_lock_path = self._state_dir / ".update_apply.lock"
            return self._cached_apply_lock_path
        return None

    def acquire_task_lock(self) -> bool:
        """Acquire a non-blocking shared lock while a desktop task is running (cross-process)."""
        if self.is_updating():
            return False
        with self._task_lock_guard:
            if self._task_lock_fd is not None or self._task_lock_rw is not None:
                return True
            lock_path = self._resolve_apply_lock_path()
            if lock_path is None:
                return True
            rw = _get_process_repo_lock(lock_path)
            if not rw.try_acquire_shared():
                return False
            fd: int | None = None
            try:
                lock_path.parent.mkdir(parents=True, exist_ok=True)
                if _has_cross_process_fd_lock():
                    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
                    _chmod_best_effort(lock_path, 0o600)
                    try:
                        _acquire_fd_lock(fd, exclusive=False, nonblocking=True)
                    except OSError as exc:
                        if exc.errno in (errno.EACCES, errno.EAGAIN):
                            with contextlib.suppress(OSError):
                                os.close(fd)
                            rw.release_shared()
                            return False
                        raise
            except OSError:
                if fd is not None:
                    with contextlib.suppress(OSError):
                        os.close(fd)
                rw.release_shared()
                return True
            self._task_lock_fd = fd
            self._task_lock_rw = rw
            return True

    def release_task_lock(self) -> None:
        """Release the shared task lock once the desktop task transitions back to idle."""
        with self._task_lock_guard:
            fd = self._task_lock_fd
            rw = self._task_lock_rw
            self._task_lock_fd = None
            self._task_lock_rw = None
        if fd is not None:
            with contextlib.suppress(OSError):
                _release_fd_lock(fd)
            with contextlib.suppress(OSError):
                os.close(fd)
        if rw is not None:
            rw.release_shared()

    @contextlib.contextmanager
    def _apply_repo_lock(self) -> Iterator[bool]:
        """Acquire a non-blocking cross-process exclusive lock for this repository checkout."""
        lock_path = self._resolve_apply_lock_path()
        if lock_path is None:
            yield True
            return
        rw = _get_process_repo_lock(lock_path)
        if not rw.try_acquire_exclusive():
            yield False
            return
        fd: int | None = None
        try:
            lock_path.parent.mkdir(parents=True, exist_ok=True)
            if _has_cross_process_fd_lock():
                fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
                _chmod_best_effort(lock_path, 0o600)
                try:
                    _acquire_fd_lock(fd, exclusive=True, nonblocking=True)
                except OSError as exc:
                    if exc.errno in (errno.EACCES, errno.EAGAIN):
                        yield False
                        return
                    raise
            try:
                yield True
            finally:
                if fd is not None:
                    with contextlib.suppress(OSError):
                        _release_fd_lock(fd)
        finally:
            if fd is not None:
                with contextlib.suppress(OSError):
                    os.close(fd)
            rw.release_exclusive()

    def _persist_snapshot_best_effort(self, snap: UpdateStatusSnapshot) -> None:
        if self._state_dir is None or self._state_path is None:
            return
        try:
            payload = json.dumps(snap.to_dict(), indent=2, ensure_ascii=False).encode("utf-8")
            with self._file_lock():
                self._state_dir.mkdir(parents=True, exist_ok=True)
                _chmod_best_effort(self._state_dir, 0o700)
                fd, tmp_name = tempfile.mkstemp(
                    prefix=".update_state.",
                    suffix=".tmp",
                    dir=str(self._state_dir),
                )
                tmp_path = pathlib.Path(tmp_name)
                try:
                    fchmod_fn = getattr(os, "fchmod", None)
                    if callable(fchmod_fn):
                        with contextlib.suppress(OSError):
                            fchmod_fn(fd, 0o600)
                    with os.fdopen(fd, "wb") as fh:
                        fh.write(payload)
                        fh.flush()
                        os.fsync(fh.fileno())
                    _chmod_best_effort(tmp_path, 0o600)
                    os.replace(tmp_path, self._state_path)
                    _chmod_best_effort(self._state_path, 0o600)
                    with contextlib.suppress(OSError):
                        st = self._state_path.stat()
                        with self._state_lock:
                            self._last_state_stat = (st.st_mtime_ns, st.st_size, st.st_ino)
                except BaseException:
                    with contextlib.suppress(OSError):
                        tmp_path.unlink(missing_ok=True)
                    raise
        except OSError:
            logger.debug("Skipping update_state.json write due to filesystem error")

    def _has_restarted_into_target(
        self,
        *,
        latest_version: str | None,
        latest_commit: str | None,
    ) -> bool:
        cur_commit = self._build_info.commit.lower()
        if cur_commit and latest_commit and cur_commit == latest_commit.lower()[:8]:
            return True
        if latest_version:
            cmp = compare_versions(self._build_info.version, latest_version)
            if (
                cmp is not None
                and cmp >= 0
                and (not (cur_commit and latest_commit) or cur_commit == latest_commit.lower()[:8])
            ):
                return True
        return False

    def _load_persisted_state(self) -> None:
        if self._state_path is None or not self._state_path.is_file():
            return
        try:
            st = self._state_path.stat()
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return
        if not isinstance(raw, dict):
            return
        stat_key = (st.st_mtime_ns, st.st_size, st.st_ino)

        persisted_repo = raw.get("repo")
        persisted_channel = raw.get("channel")
        same_target = persisted_repo == self._repo and persisted_channel == self._channel

        last_checked_at = format_iso_utc(parse_iso_utc(raw.get("last_checked_at")))
        last_updated_at = format_iso_utc(parse_iso_utc(raw.get("last_updated_at")))
        latest_version = (
            normalize_version(raw.get("latest_version"))
            if isinstance(raw.get("latest_version"), str) and raw.get("latest_version")
            else None
        )
        latest_tag = (
            str(raw["latest_tag"]).strip()
            if isinstance(raw.get("latest_tag"), str) and _is_safe_tag(raw.get("latest_tag"))
            else None
        )
        latest_commit = (
            str(raw["latest_commit"]).strip()[:8].lower()
            if isinstance(raw.get("latest_commit"), str) and raw["latest_commit"].strip()
            else None
        )
        latest_released_at = format_iso_utc(parse_iso_utc(raw.get("latest_released_at")))
        release_notes = (
            str(raw.get("release_notes") or "")[:_MAX_RELEASE_NOTES_CHARS]
            if isinstance(raw.get("release_notes"), str)
            else ""
        )
        release_url = _sanitize_release_url(raw.get("release_url"))

        raw_state = raw.get("state")
        state: UpdateState = (
            cast(UpdateState, raw_state)
            if isinstance(raw_state, str) and raw_state in _VALID_STATES
            else "idle"
        )
        restart_required = bool(raw.get("restart_required", False))
        update_available = bool(raw.get("update_available", False))
        dirty = bool(raw.get("dirty_working_tree", False))
        busy_deferred = False
        message = str(raw.get("message") or "")[:500] if isinstance(raw.get("message"), str) else ""
        error = str(raw.get("error") or "")[:200] if isinstance(raw.get("error"), str) else ""

        if restart_required and self._has_restarted_into_target(
            latest_version=latest_version, latest_commit=latest_commit
        ):
            restart_required = False
            update_available = False
            busy_deferred = False
            state = "up_to_date"
            message = ""
            error = ""
        elif restart_required:
            state = "restart_required"
            update_available = False
            busy_deferred = False
        elif not same_target:
            latest_version = None
            latest_tag = None
            latest_commit = None
            latest_released_at = None
            release_notes = ""
            release_url = None
            update_available = False
            busy_deferred = False
            state = "idle"
            message = ""
            error = ""
        elif state in {"checking", "updating"}:
            state = "update_available" if update_available else "idle"

        next_check_at = self._compute_next_check_at(parse_iso_utc(last_checked_at))
        with self._state_lock:
            self._last_state_stat = stat_key
            self._checked_target = None
            self._snapshot = replace(
                self._snapshot,
                state=state,
                latest_version=latest_version,
                latest_tag=latest_tag,
                latest_commit=latest_commit,
                latest_released_at=latest_released_at,
                release_notes=release_notes,
                release_url=release_url,
                update_available=update_available,
                restart_required=restart_required,
                dirty_working_tree=dirty,
                busy_deferred=busy_deferred,
                last_checked_at=last_checked_at,
                next_check_at=next_check_at,
                last_updated_at=last_updated_at,
                message=message,
                error=error,
            )

    def configure(
        self,
        *,
        enabled: bool,
        interval_hours: int,
        channel: UpdateChannel,
    ) -> UpdateStatusSnapshot:
        """Apply live settings updates from `UiSettings` without blocking."""
        if (
            isinstance(interval_hours, bool)
            or interval_hours not in ALLOWED_AUTO_UPDATE_INTERVAL_HOURS
        ):
            raise ValueError("auto_update_interval_hours must be one of 0, 6, 12, 24")
        if channel not in ("release", "main"):
            raise ValueError("auto_update_channel must be 'release' or 'main'")
        should_persist = False
        with self._state_lock:
            new_enabled = bool(enabled)
            new_interval = int(interval_hours)
            channel_changed = channel != self._channel
            if channel_changed:
                self._channel_gen += 1
            self._enabled = new_enabled
            self._interval_hours = new_interval
            self._channel = channel

            if channel_changed:
                self._checked_target = None

            cur = self._snapshot
            next_check = self._compute_next_check_at(parse_iso_utc(cur.last_checked_at))
            updated = replace(
                cur,
                channel=self._channel,
                auto_update_enabled=self._enabled,
                auto_update_interval_hours=self._interval_hours,
                next_check_at=next_check,
            )
            if channel_changed and not cur.restart_required and not self._applying:
                updated = replace(
                    updated,
                    state="idle",
                    latest_version=None,
                    latest_tag=None,
                    latest_commit=None,
                    latest_released_at=None,
                    release_notes="",
                    release_url=None,
                    update_available=False,
                    busy_deferred=False,
                    message="",
                    error="",
                )
                should_persist = True
            elif updated.busy_deferred:
                updated = replace(updated, busy_deferred=False)
                should_persist = True
            self._snapshot = updated
        if should_persist:
            self._persist_snapshot_best_effort(updated)
        if self._schedule_wake is not None:
            self._schedule_wake.set()
        return updated

    async def _http_get_json(self, path: str) -> tuple[int, Any]:
        """GET a GitHub API JSON endpoint with total deadline, payload cap, and redirect guards."""
        target_url = f"{self._api_base_url}{path}"
        base_origin = _url_origin_key(self._api_base_url)
        headers = {
            "User-Agent": f"MySky/{self._build_info.version}",
            "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28",
        }
        deadline = time.monotonic() + self._timeout_s

        def _remaining() -> float:
            rem = deadline - time.monotonic()
            if rem <= 0.0:
                raise httpx.ReadTimeout("Update request total deadline exceeded")
            return rem

        async def _execute() -> tuple[int, Any]:
            async with httpx.AsyncClient(
                timeout=self._timeout_s,
                follow_redirects=False,
            ) as client:
                current_url = target_url
                for _ in range(_MAX_SAME_ORIGIN_REDIRECTS + 1):
                    _remaining()
                    async with client.stream("GET", current_url, headers=headers) as resp:
                        if resp.status_code in {301, 302, 303, 307, 308}:
                            location = (resp.headers.get("location") or "").strip()
                            if not location:
                                raise _UpdateSecurityError(
                                    "invalid_redirect", "更新检查收到无效重定向响应。"
                                )
                            next_url = urljoin(current_url, location)
                            parsed_next = urlsplit(next_url)
                            if parsed_next.username is not None or parsed_next.password is not None:
                                raise _UpdateSecurityError(
                                    "cross_host_redirect_blocked",
                                    "已拦截包含凭据的更新重定向响应。",
                                )
                            if _url_origin_key(next_url) != base_origin:
                                raise _UpdateSecurityError(
                                    "cross_host_redirect_blocked",
                                    "已拦截跨主机或协议降级的更新重定向响应。",
                                )
                            current_url = next_url
                            continue
                        if resp.status_code == 404:
                            return 404, None
                        if resp.status_code != 200:
                            raise _UpdateHttpError(resp.status_code)

                        raw_len = (resp.headers.get("content-length") or "").strip()
                        if raw_len.isdigit() and int(raw_len) > _MAX_HTTP_RESPONSE_BYTES:
                            raise _UpdateSecurityError(
                                "response_too_large", "更新接口返回数据过大，已中止读取。"
                            )

                        buf = bytearray()
                        async for chunk in resp.aiter_bytes():
                            _remaining()
                            buf.extend(chunk)
                            if len(buf) > _MAX_HTTP_RESPONSE_BYTES:
                                raise _UpdateSecurityError(
                                    "response_too_large", "更新接口返回数据过大，已中止读取。"
                                )
                        try:
                            return 200, json.loads(buf.decode("utf-8"))
                        except (UnicodeDecodeError, ValueError) as exc:
                            raise _UpdateSecurityError(
                                "invalid_json_payload", "更新接口返回了无效 JSON 数据。"
                            ) from exc
                raise _UpdateSecurityError("too_many_redirects", "更新检查重定向次数过多。")

        try:
            return await asyncio.wait_for(_execute(), timeout=_remaining())
        except (asyncio.TimeoutError, TimeoutError) as exc:
            raise httpx.ReadTimeout("Update request total deadline exceeded") from exc

    def _compare_main_commit(
        self,
        *,
        latest_commit_short: str,
        latest_commit_full: str,
        latest_released_at: str | None,
    ) -> bool:
        cur_commit = self._build_info.commit.lower()
        if cur_commit and cur_commit == latest_commit_short.lower():
            return False
        latest_dt = parse_iso_utc(latest_released_at)
        current_dt = parse_iso_utc(self._build_info.released_at)
        if latest_dt is not None and current_dt is not None:
            if latest_dt > current_dt:
                return True
            if latest_dt < current_dt:
                return False
            return not self._is_commit_ancestor_of_head(latest_commit_full)
        if cur_commit:
            return not self._is_commit_ancestor_of_head(latest_commit_full)
        return True

    async def _fetch_main_commit_info(self, *, repo: str) -> dict[str, Any]:
        # Prefer the lightweight `/branches/main` endpoint (~3-4 KiB, omitting
        # `files[].patch` diffs that can exceed `_MAX_RESPONSE_BYTES` on large
        # refactors), falling back to `/commits/main` only on HTTP 404.
        status_code, payload = await self._http_get_json(f"/repos/{repo}/branches/main")
        if status_code == 404:
            status_code, payload = await self._http_get_json(f"/repos/{repo}/commits/main")
        if status_code != 200 or not isinstance(payload, dict):
            raise _UpdateHttpError(status_code)
        raw_outer_commit = payload.get("commit")
        if (
            not isinstance(payload.get("sha"), str)
            and isinstance(raw_outer_commit, dict)
            and isinstance(raw_outer_commit.get("sha"), str)
        ):
            commit_envelope: dict[str, Any] = raw_outer_commit
        else:
            commit_envelope = payload
        raw_sha = str(commit_envelope.get("sha") or "").strip()
        if not _HEX_SHA_RE.fullmatch(raw_sha):
            raise _UpdateSecurityError("invalid_commit_payload", "更新接口返回的提交哈希无效。")
        full_sha = raw_sha.lower()
        short_sha = full_sha[:8]
        raw_commit_obj = commit_envelope.get("commit")
        commit_obj: dict[str, Any] = raw_commit_obj if isinstance(raw_commit_obj, dict) else {}
        raw_committer = commit_obj.get("committer")
        committer: dict[str, Any] = raw_committer if isinstance(raw_committer, dict) else {}
        raw_author = commit_obj.get("author")
        author: dict[str, Any] = raw_author if isinstance(raw_author, dict) else {}
        raw_date = committer.get("date") or author.get("date")
        released_at = format_iso_utc(parse_iso_utc(raw_date if isinstance(raw_date, str) else None))
        commit_msg = (
            str(commit_obj.get("message") or "").strip()[:_MAX_RELEASE_NOTES_CHARS]
            if isinstance(commit_obj.get("message"), str)
            else ""
        )
        raw_url = (
            commit_envelope.get("html_url")
            if "html_url" in commit_envelope
            else payload.get("html_url")
        )
        release_url = _sanitize_release_url(raw_url)
        update_available = await asyncio.to_thread(
            self._compare_main_commit,
            latest_commit_short=short_sha,
            latest_commit_full=full_sha,
            latest_released_at=released_at,
        )
        msg = (
            f"发现 main 分支新提交（{short_sha}）"
            if update_available
            else "当前已是 main 分支最新提交"
        )
        return {
            "latest_version": None,
            "latest_tag": None,
            "latest_commit": short_sha,
            "latest_released_at": released_at,
            "release_notes": commit_msg,
            "release_url": release_url,
            "update_available": update_available,
            "message": msg,
            "target_ref": "refs/heads/main",
            "expected_commit": full_sha,
        }

    async def _fetch_remote_release_info(
        self, *, repo: str, channel: UpdateChannel
    ) -> dict[str, Any]:
        if channel == "main":
            return await self._fetch_main_commit_info(repo=repo)

        status_code, payload = await self._http_get_json(f"/repos/{repo}/releases/latest")
        if status_code == 404:
            return {
                "latest_version": None,
                "latest_tag": None,
                "latest_commit": None,
                "latest_released_at": None,
                "release_notes": "",
                "release_url": None,
                "update_available": False,
                "message": _MSG_NO_RELEASE,
                "target_ref": None,
                "expected_commit": None,
            }
        if status_code != 200 or not isinstance(payload, dict):
            raise _UpdateHttpError(status_code)

        raw_tag = str(payload.get("tag_name") or "").strip()
        if not _is_safe_tag(raw_tag):
            raise _UpdateSecurityError("invalid_release_tag", "Release 标签格式无效。")
        latest_version = normalize_version(raw_tag)
        target_commitish = str(payload.get("target_commitish") or "").strip()
        expected_commit = (
            target_commitish.lower() if _HEX_SHA_RE.fullmatch(target_commitish) else None
        )
        latest_commit = expected_commit[:8] if expected_commit else None
        raw_date = payload.get("published_at") or payload.get("created_at")
        released_at = format_iso_utc(parse_iso_utc(raw_date if isinstance(raw_date, str) else None))
        notes = (
            str(payload.get("body") or "").strip()[:_MAX_RELEASE_NOTES_CHARS]
            if isinstance(payload.get("body"), str)
            else ""
        )
        release_url = _sanitize_release_url(payload.get("html_url"))

        # Check commit/tag identity FIRST so shallow clones (`rev-list --count HEAD == 1`) that
        # are already sitting on the latest release never loop on `update_available`.
        cur_commit = self._build_info.commit.lower()
        tag_resolved_commit: str | None = None
        tag_already_here = False
        if expected_commit is None:
            tag_already_here, tag_resolved_commit = await asyncio.to_thread(
                self._is_tag_at_or_ancestor_of_head, raw_tag
            )
            if tag_resolved_commit:
                expected_commit = tag_resolved_commit
                latest_commit = tag_resolved_commit[:8]

        if (
            tag_already_here
            or (latest_commit and cur_commit and latest_commit == cur_commit)
            or (
                expected_commit
                and await asyncio.to_thread(self._is_commit_ancestor_of_head, expected_commit)
            )
        ):
            update_available = False
        else:
            cmp = compare_versions(latest_version, self._build_info.version)
            if cmp is not None:
                update_available = cmp > 0
            elif latest_commit and expected_commit and cur_commit:
                update_available = await asyncio.to_thread(
                    self._compare_main_commit,
                    latest_commit_short=latest_commit,
                    latest_commit_full=expected_commit,
                    latest_released_at=released_at,
                )
            else:
                latest_dt = parse_iso_utc(released_at)
                current_dt = parse_iso_utc(self._build_info.released_at)
                update_available = bool(
                    latest_dt is not None and (current_dt is None or latest_dt > current_dt)
                )

        msg = (
            f"发现新版本 v{latest_version}"
            if update_available
            else f"当前已是最新版本（v{self._build_info.version}）"
        )
        return {
            "latest_version": latest_version,
            "latest_tag": raw_tag,
            "latest_commit": latest_commit,
            "latest_released_at": released_at,
            "release_notes": notes,
            "release_url": release_url,
            "update_available": update_available,
            "message": msg,
            "target_ref": f"refs/tags/{raw_tag}",
            "expected_commit": expected_commit,
        }

    @staticmethod
    def _classify_check_error(exc: Exception) -> tuple[str, str]:
        if isinstance(exc, _UpdateSecurityError):
            return exc.code, exc.user_message
        if isinstance(exc, _UpdateHttpError):
            if exc.status_code == 403:
                return "http_403", "检查更新失败：GitHub API 返回 HTTP 403（可能触发速率限制）。"
            return f"http_{exc.status_code}", f"检查更新失败：远端接口返回 HTTP {exc.status_code}。"
        if isinstance(exc, httpx.TimeoutException | asyncio.TimeoutError | TimeoutError):
            return "timeout", "检查更新超时，请稍后重试。"
        if isinstance(exc, httpx.ConnectError):
            return "network_unreachable", "无法连接更新服务器，请检查网络状态。"
        if isinstance(exc, httpx.HTTPError):
            return "http_error", f"检查更新请求失败（{type(exc).__name__}）。"
        return "check_failed", f"检查更新失败（{type(exc).__name__}）。"

    def _record_checked_result(
        self,
        *,
        repo: str,
        channel: UpdateChannel,
        remote: dict[str, Any],
        can_apply: bool,
        dirty: bool,
    ) -> UpdateStatusSnapshot:
        now = self._now_fn()
        update_avail = bool(remote["update_available"])
        new_state: UpdateState = "update_available" if update_avail else "up_to_date"
        with self._state_lock:
            if self._channel != channel or self._repo != repo:
                return self._snapshot
            cur = self._snapshot
            raw_target_ref = remote.get("target_ref")
            self._checked_target = (
                _CheckedTarget(
                    repo=repo,
                    channel=channel,
                    channel_gen=self._channel_gen,
                    target_ref=raw_target_ref,
                    expected_commit=cast(str | None, remote.get("expected_commit")),
                )
                if isinstance(raw_target_ref, str) and raw_target_ref
                else None
            )
            updated = replace(
                cur,
                state=new_state,
                repo=repo,
                channel=channel,
                auto_update_enabled=self._enabled,
                auto_update_interval_hours=self._interval_hours,
                latest_version=remote["latest_version"],
                latest_tag=remote["latest_tag"],
                latest_commit=remote["latest_commit"],
                latest_released_at=remote["latest_released_at"],
                release_notes=remote["release_notes"],
                release_url=remote["release_url"],
                update_available=update_avail,
                restart_required=False,
                can_auto_apply=can_apply,
                dirty_working_tree=dirty,
                busy_deferred=False,
                last_checked_at=format_iso_utc(now),
                next_check_at=self._compute_next_check_at(now),
                message=remote["message"],
                error="",
            )
            self._snapshot = updated
        self._persist_snapshot_best_effort(updated)
        return updated

    def _check_key_matches(self, repo: str, channel: UpdateChannel, start_gen: int) -> bool:
        return self._channel == channel and self._repo == repo and self._channel_gen == start_gen

    async def _run_check_locked(self, key: tuple[str, UpdateChannel, int]) -> UpdateStatusSnapshot:
        repo, channel, start_gen = key
        async with self._op_lock:
            with self._state_lock:
                if not self._check_key_matches(repo, channel, start_gen):
                    return self._snapshot
                cur = self._snapshot
            if cur.restart_required:
                now = self._now_fn()
                return self._set_snapshot(
                    replace(
                        cur,
                        last_checked_at=format_iso_utc(now),
                        next_check_at=self._compute_next_check_at(now),
                    ),
                    persist=True,
                )

            can_apply, dirty = await asyncio.to_thread(self._inspect_local_repo)
            with self._state_lock:
                if not self._check_key_matches(repo, channel, start_gen):
                    return self._snapshot
                checking_snap = replace(
                    self._snapshot,
                    state="checking",
                    repo=repo,
                    channel=channel,
                    auto_update_enabled=self._enabled,
                    auto_update_interval_hours=self._interval_hours,
                    can_auto_apply=can_apply,
                    dirty_working_tree=dirty,
                    error="",
                )
                self._snapshot = checking_snap
            try:
                remote = await self._fetch_remote_release_info(repo=repo, channel=channel)
            except asyncio.CancelledError:
                with self._state_lock:
                    if (
                        self._check_key_matches(repo, channel, start_gen)
                        and self._snapshot.state == "checking"
                    ):
                        self._snapshot = replace(
                            cur,
                            channel=self._channel,
                            auto_update_enabled=self._enabled,
                            auto_update_interval_hours=self._interval_hours,
                            can_auto_apply=can_apply,
                            dirty_working_tree=dirty,
                        )
                raise
            except Exception as exc:
                err_code, err_msg = self._classify_check_error(exc)
                now = self._now_fn()
                with self._state_lock:
                    if not self._check_key_matches(repo, channel, start_gen):
                        return self._snapshot
                    err_snap = replace(
                        self._snapshot,
                        state="error",
                        auto_update_enabled=self._enabled,
                        auto_update_interval_hours=self._interval_hours,
                        can_auto_apply=can_apply,
                        dirty_working_tree=dirty,
                        busy_deferred=False,
                        last_checked_at=format_iso_utc(now),
                        next_check_at=self._compute_next_check_at(now),
                        message=err_msg,
                        error=err_code,
                    )
                    self._snapshot = err_snap
                self._persist_snapshot_best_effort(err_snap)
                return err_snap

            # Discard obsolete cross-channel results without clobbering the active channel state.
            with self._state_lock:
                if not self._check_key_matches(repo, channel, start_gen):
                    return self._snapshot
            return self._record_checked_result(
                repo=repo,
                channel=channel,
                remote=remote,
                can_apply=can_apply,
                dirty=dirty,
            )

    async def check_for_updates(self, *, auto_apply: bool = False) -> UpdateStatusSnapshot:
        """Query GitHub Releases / main commit to refresh update status (notify-only)."""
        _ = auto_apply  # Updates are strictly user-initiated; checks never auto-apply.
        with self._state_lock:
            key = (self._repo, self._channel, self._channel_gen)
        existing = self._in_flight_checks.get(key)
        if existing is not None and not existing.done():
            return await asyncio.shield(existing)
        task = asyncio.create_task(self._run_check_locked(key))
        self._in_flight_checks[key] = task
        try:
            return await asyncio.shield(task)
        finally:
            if self._in_flight_checks.get(key) is task:
                self._in_flight_checks.pop(key, None)

    def _resolve_npm_command(self, env: dict[str, str]) -> tuple[str, dict[str, str]]:
        """Resolve `npm` reliably even under minimal macOS GUI/launchd or Windows PATH environments."""
        configured = self._npm_executable
        resolved = shutil.which(configured, path=env.get("PATH"))
        if resolved is None and configured == "npm":
            if sys.platform == "win32":
                candidates: list[pathlib.Path] = [
                    pathlib.Path.home() / ".local" / "bin" / "npm.cmd",
                ]
                for env_key, rel in (
                    ("PROGRAMFILES", ("nodejs", "npm.cmd")),
                    ("PROGRAMFILES(X86)", ("nodejs", "npm.cmd")),
                    ("LOCALAPPDATA", ("Programs", "nodejs", "npm.cmd")),
                    ("APPDATA", ("npm", "npm.cmd")),
                ):
                    base = os.environ.get(env_key, "").strip()
                    if base:
                        candidates.append(pathlib.Path(base, *rel))
            else:
                candidates = [
                    pathlib.Path.home() / ".local" / "bin" / "npm",
                    pathlib.Path("/opt/homebrew/bin/npm"),
                    pathlib.Path("/usr/local/bin/npm"),
                ]
            for candidate in candidates:
                if candidate.is_file() and (
                    sys.platform == "win32" or os.access(candidate, os.X_OK)
                ):
                    resolved = str(candidate)
                    break
        npm_cmd = resolved or configured
        has_dir_sep = os.path.sep in npm_cmd or bool(os.path.altsep and os.path.altsep in npm_cmd)
        cmd_dir = str(pathlib.Path(npm_cmd).parent) if has_dir_sep else ""
        if cmd_dir:
            current_path = env.get("PATH", "")
            parts = [p for p in current_path.split(os.pathsep) if p]
            if cmd_dir not in parts:
                env["PATH"] = f"{cmd_dir}{os.pathsep}{current_path}" if current_path else cmd_dir
        return npm_cmd, env

    def _run_desktop_rebuild_sync(self, desktop_dir: pathlib.Path) -> None:
        env = _npm_env()
        npm_cmd, env = self._resolve_npm_command(env)
        build_proc = subprocess.run(
            [npm_cmd, "run", "build:web"],
            cwd=str(desktop_dir),
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=180.0,
            env=env,
            check=False,
        )
        if build_proc.returncode != 0:
            raise _DesktopBuildError("npm_build_failed")

    def _stage_and_build_desktop_sync(
        self,
        *,
        target_commit: str,
        stage_root: pathlib.Path,
        had_live_dist: bool,
        had_live_hud: bool,
    ) -> pathlib.Path | None:
        """Extract target `desktop/` into an isolated temp directory, build, and validate output."""
        archive_proc = _run_git_bytes(
            self._repo_root,
            ["archive", "--format=tar", target_commit, "--", "desktop"],
            timeout_s=30.0,
        )
        if archive_proc is None or archive_proc.returncode != 0 or not archive_proc.stdout:
            raise _DesktopBuildError("desktop_stage_archive_failed")
        _safe_extract_tar_bytes(archive_proc.stdout, stage_root)
        staged_desktop = stage_root / "desktop"
        if not staged_desktop.is_dir():
            raise _DesktopBuildError("desktop_stage_missing_dir")
        live_nm = self._repo_root / "desktop" / "node_modules"
        staged_nm = staged_desktop / "node_modules"
        if _is_win32_junction(staged_nm) or staged_nm.is_symlink() or staged_nm.is_file():
            _unlink_staged_node_modules(staged_nm)
        elif staged_nm.exists():
            shutil.rmtree(staged_nm)
        _link_staged_node_modules(live_nm, staged_nm)
        try:
            self._run_desktop_rebuild_sync(staged_desktop)
        finally:
            _unlink_staged_node_modules(staged_nm)

        staged_dist = staged_desktop / "dist"
        expected_entries = [
            name
            for name in ("hud.html", "settings.html", "trace.html", "overlay.html")
            if (staged_desktop / name).is_file()
        ]
        if expected_entries:
            if not staged_dist.is_dir() or not all(
                (staged_dist / entry).is_file() and (staged_dist / entry).stat().st_size > 0
                for entry in expected_entries
            ):
                raise _DesktopBuildError("desktop_build_output_missing")
            return staged_dist
        if had_live_dist:
            if not staged_dist.is_dir() or (
                had_live_hud and not (staged_dist / "hud.html").is_file()
            ):
                raise _DesktopBuildError("desktop_build_output_missing")
            return staged_dist
        return staged_dist if staged_dist.is_dir() else None

    def _swap_desktop_dist_sync(self, staged_dist: pathlib.Path) -> None:
        """Atomically swap `staged_dist` into `desktop/dist`, explicitly verifying any restore."""
        desktop_dir = self._repo_root / "desktop"
        live_dist = desktop_dir / "dist"
        suffix = f"{os.getpid()}_{int(time.time() * 1000)}"
        incoming_dist = desktop_dir / f".dist_incoming_{suffix}"
        backup_dist = desktop_dir / f".dist_backup_{suffix}"
        moved_live = False
        try:
            shutil.copytree(staged_dist, incoming_dist, symlinks=True)
            if live_dist.exists():
                os.replace(live_dist, backup_dist)
                moved_live = True
            os.replace(incoming_dist, live_dist)
        except Exception as exc:
            shutil.rmtree(incoming_dist, ignore_errors=True)
            if not moved_live:
                restored_ok = True
            elif live_dist.exists():
                # Another writer recreated `desktop/dist`; preserve backup without clobbering it.
                restored_ok = False
            else:
                try:
                    os.replace(backup_dist, live_dist)
                    restored_ok = live_dist.is_dir() and not backup_dist.exists()
                except OSError:
                    restored_ok = False
            raise _DesktopSwapError("desktop_dist_swap_failed", restored_ok=restored_ok) from exc
        else:
            if backup_dist.exists():
                shutil.rmtree(backup_dist, ignore_errors=True)

    def _verify_clean_rollback_sync(self, prev_head: str, expected_current_head: str) -> bool:
        """Roll back Git ONLY if branch/HEAD still belong exclusively to this update and are clean."""
        is_git, dirty, branch = self._inspect_local_repo_detailed()
        if not is_git or dirty or branch != "main":
            return False
        cur_proc = _run_git(self._repo_root, ["rev-parse", "HEAD"], timeout_s=5.0)
        if (
            cur_proc is None
            or cur_proc.returncode != 0
            or cur_proc.stdout.strip() != expected_current_head
        ):
            return False
        reset_proc = _run_git(self._repo_root, ["reset", "--hard", prev_head], timeout_s=15.0)
        if reset_proc is None or reset_proc.returncode != 0:
            return False
        head_proc = _run_git(self._repo_root, ["rev-parse", "HEAD"], timeout_s=5.0)
        return (
            head_proc is not None
            and head_proc.returncode == 0
            and head_proc.stdout.strip() == prev_head
        )

    def _origin_github_slug(self) -> str | None:
        origin_proc = _run_git(self._repo_root, ["remote", "get-url", "origin"], timeout_s=5.0)
        if origin_proc is None or origin_proc.returncode != 0:
            return None
        return _extract_github_repo_slug(origin_proc.stdout.strip())

    def _check_origin_matches_repo(self) -> bool:
        slug = self._origin_github_slug()
        if slug is None:
            return True
        return slug.lower() == self._repo.lower()

    def _execute_git_apply_sync(
        self,
        fetch_ref: str,
        *,
        expected_commit: str | None = None,
        still_valid: Callable[[], bool] | None = None,
    ) -> _GitApplyOutcome:
        with self._apply_repo_lock() as acquired:
            if not acquired:
                return _GitApplyOutcome(
                    kind="busy_other_process",
                    detail_code="update_in_progress",
                )

            if still_valid is not None and not still_valid():
                return _GitApplyOutcome(kind="cancelled_stale")

            is_git, dirty, branch = self._inspect_local_repo_detailed()
            if not is_git:
                return _GitApplyOutcome(kind="not_git", detail_code="not_a_git_repository")
            if branch is None:
                return _GitApplyOutcome(
                    kind="unsupported_branch",
                    detail_code="detached_head",
                    detail_message=_MSG_DETACHED_HEAD,
                )
            if branch != "main":
                return _GitApplyOutcome(
                    kind="unsupported_branch",
                    detail_code="non_main_branch",
                    detail_message=f"当前位于分支 {branch}（非 main），已跳过更新，请切回 main 分支后再更新。",
                )
            if dirty:
                return _GitApplyOutcome(kind="dirty", detail_code="dirty_working_tree")

            if not self._check_origin_matches_repo():
                return _GitApplyOutcome(
                    kind="origin_mismatch",
                    detail_code="origin_repo_mismatch",
                )

            head_proc = _run_git(self._repo_root, ["rev-parse", "HEAD"], timeout_s=5.0)
            if head_proc is None or head_proc.returncode != 0:
                return _GitApplyOutcome(kind="not_git", detail_code="git_head_unreadable")
            prev_head = head_proc.stdout.strip()
            if not _HEX_SHA_RE.fullmatch(prev_head):
                return _GitApplyOutcome(kind="not_git", detail_code="git_head_invalid")

            fetch_proc = _run_git(
                self._repo_root,
                ["fetch", "--no-tags", "origin", fetch_ref],
                timeout_s=60.0,
            )
            if fetch_proc is None or fetch_proc.returncode != 0:
                return _GitApplyOutcome(kind="fetch_failed", detail_code="git_fetch_failed")

            fetched_proc = _run_git(
                self._repo_root,
                ["rev-parse", "FETCH_HEAD^{commit}"],
                timeout_s=5.0,
            )
            if fetched_proc is None or fetched_proc.returncode != 0:
                return _GitApplyOutcome(kind="fetch_failed", detail_code="git_fetch_head_missing")
            fetched_head = fetched_proc.stdout.strip()
            if not _HEX_SHA_RE.fullmatch(fetched_head):
                return _GitApplyOutcome(kind="fetch_failed", detail_code="git_fetch_head_invalid")

            target_commit = fetched_head
            if expected_commit:
                if fetched_head.lower().startswith(expected_commit.lower()):
                    target_commit = fetched_head
                elif fetch_ref == "refs/heads/main":
                    # Main branch advanced normally after check: pin to exact checked ancestor commit
                    # if it is still a legitimate ancestor of fetched `origin/main`.
                    exp_proc = _run_git(
                        self._repo_root,
                        ["rev-parse", "--verify", "--quiet", f"{expected_commit}^{{commit}}"],
                        timeout_s=5.0,
                    )
                    resolved_expected = (
                        exp_proc.stdout.strip()
                        if exp_proc is not None and exp_proc.returncode == 0
                        else ""
                    )
                    anc_ok = False
                    if _HEX_SHA_RE.fullmatch(resolved_expected):
                        anc_proc = _run_git(
                            self._repo_root,
                            ["merge-base", "--is-ancestor", resolved_expected, fetched_head],
                            timeout_s=10.0,
                        )
                        anc_ok = anc_proc is not None and anc_proc.returncode == 0
                    if anc_ok:
                        target_commit = resolved_expected
                    else:
                        return _GitApplyOutcome(
                            kind="target_mismatch",
                            detail_code="target_commit_mismatch",
                        )
                else:
                    return _GitApplyOutcome(
                        kind="target_mismatch",
                        detail_code="target_commit_mismatch",
                    )

            if target_commit == prev_head:
                return _GitApplyOutcome(kind="already_up_to_date")

            ancestor_proc = _run_git(
                self._repo_root,
                ["merge-base", "--is-ancestor", prev_head, target_commit],
                timeout_s=10.0,
            )
            if ancestor_proc is None or ancestor_proc.returncode != 0:
                return _GitApplyOutcome(kind="ff_failed", detail_code="fast_forward_failed")

            if _has_local_path_collision(self._repo_root, prev_head, target_commit):
                return _GitApplyOutcome(
                    kind="local_collision",
                    detail_code="local_file_collision",
                )

            diff_proc = _run_git(
                self._repo_root,
                [
                    "-c",
                    "core.quotepath=false",
                    "diff",
                    "--name-only",
                    f"{prev_head}..{target_commit}",
                ],
                timeout_s=15.0,
            )
            changed_files = (
                [line.strip() for line in diff_proc.stdout.splitlines() if line.strip()]
                if diff_proc is not None and diff_proc.returncode == 0
                else []
            )
            desktop_changed = any(
                path == "desktop" or path.startswith("desktop/") for path in changed_files
            )
            desktop_node_modules = self._repo_root / "desktop" / "node_modules"
            desktop_dist = self._repo_root / "desktop" / "dist"
            had_live_dist = desktop_dist.is_dir()
            had_live_hud = (desktop_dist / "hud.html").is_file()
            electron_path_txt = desktop_node_modules / "electron" / "path.txt"
            had_electron_path_txt = electron_path_txt.is_file()

            with tempfile.TemporaryDirectory(prefix="mysky-desktop-stage-") as stage_tmp:
                staged_dist: pathlib.Path | None = None
                if desktop_changed:
                    if not desktop_node_modules.is_dir():
                        if desktop_dist.exists():
                            return _GitApplyOutcome(
                                kind="desktop_deps_missing",
                                detail_code="desktop_node_modules_missing",
                            )
                    else:
                        if "desktop/package-lock.json" in changed_files:
                            return _GitApplyOutcome(
                                kind="manual_desktop_deps",
                                detail_code="manual_desktop_deps_required",
                            )
                        try:
                            staged_dist = self._stage_and_build_desktop_sync(
                                target_commit=target_commit,
                                stage_root=pathlib.Path(stage_tmp),
                                had_live_dist=had_live_dist,
                                had_live_hud=had_live_hud,
                            )
                        except (_DesktopBuildError, OSError, subprocess.TimeoutExpired) as exc:
                            code = (
                                exc.code
                                if isinstance(exc, _DesktopBuildError)
                                else "desktop_build_failed"
                            )
                            return _GitApplyOutcome(
                                kind="build_failed_aborted",
                                detail_code=code,
                            )

                # Re-verify every safety precondition right before mutating HEAD / dist.
                if still_valid is not None and not still_valid():
                    return _GitApplyOutcome(kind="cancelled_stale")
                if self._is_busy_cb():
                    return _GitApplyOutcome(kind="busy_task", detail_code="task_active")
                re_git, re_dirty, re_branch = self._inspect_local_repo_detailed()
                if not re_git:
                    return _GitApplyOutcome(kind="not_git", detail_code="not_a_git_repository")
                if re_branch is None:
                    return _GitApplyOutcome(
                        kind="unsupported_branch",
                        detail_code="detached_head",
                        detail_message=_MSG_DETACHED_HEAD,
                    )
                if re_branch != "main":
                    return _GitApplyOutcome(
                        kind="unsupported_branch",
                        detail_code="non_main_branch",
                        detail_message=f"当前位于分支 {re_branch}（非 main），已跳过更新，请切回 main 分支后再更新。",
                    )
                if re_dirty:
                    return _GitApplyOutcome(kind="dirty", detail_code="dirty_working_tree")
                re_head_proc = _run_git(self._repo_root, ["rev-parse", "HEAD"], timeout_s=5.0)
                if (
                    re_head_proc is None
                    or re_head_proc.returncode != 0
                    or re_head_proc.stdout.strip() != prev_head
                ):
                    return _GitApplyOutcome(
                        kind="ff_failed", detail_code="head_changed_concurrently"
                    )
                if _has_local_path_collision(self._repo_root, prev_head, target_commit):
                    return _GitApplyOutcome(
                        kind="local_collision",
                        detail_code="local_file_collision",
                    )

                if still_valid is not None and not still_valid():
                    return _GitApplyOutcome(kind="cancelled_stale")

                merge_proc = _run_git(
                    self._repo_root,
                    ["merge", "--ff-only", target_commit],
                    timeout_s=15.0,
                )
                if merge_proc is None or merge_proc.returncode != 0:
                    return _GitApplyOutcome(kind="ff_failed", detail_code="fast_forward_failed")

                new_head_proc = _run_git(self._repo_root, ["rev-parse", "HEAD"], timeout_s=5.0)
                if new_head_proc is None or new_head_proc.returncode != 0:
                    return _GitApplyOutcome(kind="ff_failed", detail_code="git_head_unreadable")
                new_head = new_head_proc.stdout.strip()
                if new_head == prev_head:
                    return _GitApplyOutcome(kind="already_up_to_date")
                if new_head != target_commit:
                    return _GitApplyOutcome(
                        kind="target_mismatch",
                        detail_code="target_commit_mismatch",
                    )

                if staged_dist is not None:
                    try:
                        self._swap_desktop_dist_sync(staged_dist)
                    except _DesktopSwapError as exc:
                        if not exc.restored_ok:
                            return _GitApplyOutcome(
                                kind="rollback_failed",
                                detail_code="dist_swap_rollback_failed",
                            )
                        rolled_back = self._verify_clean_rollback_sync(prev_head, target_commit)
                        if rolled_back:
                            return _GitApplyOutcome(
                                kind="build_failed_aborted",
                                detail_code=exc.code,
                            )
                        return _GitApplyOutcome(
                            kind="rollback_failed",
                            detail_code="dist_swap_rollback_failed",
                        )

                if had_electron_path_txt and not electron_path_txt.is_file():
                    return _GitApplyOutcome(
                        kind="manual_desktop_deps",
                        detail_code="electron_launcher_missing",
                    )

            new_info = resolve_build_info(self._repo_root)
            return _GitApplyOutcome(kind="updated", new_info=new_info)

    async def _apply_update_locked(
        self,
        *,
        target_ref: str | None = None,
    ) -> UpdateStatusSnapshot:
        cur = self.snapshot()
        if cur.restart_required:
            return cur
        with self._state_lock:
            start_repo = self._repo
            start_channel = self._channel
            start_channel_gen = self._channel_gen

        def _apply_still_valid() -> bool:
            with self._state_lock:
                return (
                    not self._closed
                    and self._repo == start_repo
                    and self._channel == start_channel
                    and self._channel_gen == start_channel_gen
                )

        is_git, dirty, branch = await asyncio.to_thread(self._inspect_local_repo_detailed)
        if not _apply_still_valid():
            return self.snapshot()
        if not is_git:
            return self._set_snapshot(
                replace(
                    cur,
                    state="error",
                    can_auto_apply=False,
                    dirty_working_tree=False,
                    busy_deferred=False,
                    message=_MSG_NOT_GIT,
                    error="not_a_git_repository",
                ),
                persist=True,
            )
        if branch is None:
            return self._set_snapshot(
                replace(
                    cur,
                    state="error",
                    can_auto_apply=False,
                    dirty_working_tree=dirty,
                    busy_deferred=False,
                    message=_MSG_DETACHED_HEAD,
                    error="detached_head",
                ),
                persist=True,
            )
        if branch != "main":
            return self._set_snapshot(
                replace(
                    cur,
                    state="error",
                    can_auto_apply=False,
                    dirty_working_tree=dirty,
                    busy_deferred=False,
                    message=f"当前位于分支 {branch}（非 main），已跳过更新，请切回 main 分支后再更新。",
                    error="non_main_branch",
                ),
                persist=True,
            )
        if dirty:
            return self._set_snapshot(
                replace(
                    cur,
                    state="error",
                    can_auto_apply=True,
                    dirty_working_tree=True,
                    busy_deferred=False,
                    message=_MSG_DIRTY,
                    error="dirty_working_tree",
                ),
                persist=True,
            )
        origin_matches = await asyncio.to_thread(self._check_origin_matches_repo)
        if not _apply_still_valid():
            return self.snapshot()
        if not origin_matches:
            return self._set_snapshot(
                replace(
                    cur,
                    state="error",
                    can_auto_apply=False,
                    dirty_working_tree=False,
                    busy_deferred=False,
                    message=_MSG_ORIGIN_MISMATCH,
                    error="origin_repo_mismatch",
                ),
                persist=True,
            )

        expected_commit: str | None = None
        if target_ref is not None:
            cleaned = target_ref.strip()
            if not _is_safe_ref(cleaned):
                return self._set_snapshot(
                    replace(
                        cur,
                        state="error",
                        busy_deferred=False,
                        message="无效的更新目标引用。",
                        error="invalid_target_ref",
                    ),
                    persist=True,
                )
            fetch_ref = cleaned
        else:
            with self._state_lock:
                channel = self._channel
                repo = self._repo
                cur_ch_gen = self._channel_gen
                checked = self._checked_target
                snap_commit = self._snapshot.latest_commit
                snap_tag = self._snapshot.latest_tag
                displayed_commit = (
                    snap_commit if self._snapshot.state == "update_available" else None
                )
                displayed_tag = snap_tag if self._snapshot.state == "update_available" else None

                has_valid_checked = (
                    checked is not None
                    and checked.repo == repo
                    and checked.channel == channel
                    and checked.channel_gen == cur_ch_gen
                )
                if has_valid_checked and checked is not None:
                    expected_short = (
                        checked.expected_commit[:8].lower() if checked.expected_commit else None
                    )
                    if (snap_commit.lower() if snap_commit else None) != expected_short:
                        has_valid_checked = False
                    if channel == "release" and (
                        not snap_tag or checked.target_ref != f"refs/tags/{snap_tag}"
                    ):
                        has_valid_checked = False
                    if not has_valid_checked:
                        self._checked_target = None

            if has_valid_checked and checked is not None:
                fetch_ref = checked.target_ref
                expected_commit = checked.expected_commit
            else:
                need_remote_check = channel == "release" or (
                    self._api_base_url != DEFAULT_UPDATE_API_URL
                    or await asyncio.to_thread(self._origin_github_slug) is not None
                )
                if need_remote_check:
                    try:
                        remote = await self._fetch_remote_release_info(repo=repo, channel=channel)
                    except Exception as exc:
                        err_code, err_msg = self._classify_check_error(exc)
                        now = self._now_fn()
                        return self._set_snapshot(
                            replace(
                                self.snapshot(),
                                state="error",
                                can_auto_apply=True,
                                dirty_working_tree=False,
                                busy_deferred=False,
                                last_checked_at=format_iso_utc(now),
                                next_check_at=self._compute_next_check_at(now),
                                message=err_msg,
                                error=err_code,
                            ),
                            persist=True,
                        )
                    cur = self._record_checked_result(
                        repo=repo,
                        channel=channel,
                        remote=remote,
                        can_apply=True,
                        dirty=False,
                    )
                    if not cur.update_available:
                        return cur
                    if (
                        displayed_commit
                        and cur.latest_commit
                        and cur.latest_commit != displayed_commit
                    ) or (displayed_tag and cur.latest_tag != displayed_tag):
                        # Remote target changed since the previously displayed version; refresh
                        # snapshot and let the user confirm before installing the newer target.
                        return cur
                    with self._state_lock:
                        checked = self._checked_target
                    if checked is None or checked.channel != channel or checked.repo != repo:
                        return self.snapshot()
                    fetch_ref = checked.target_ref
                    expected_commit = checked.expected_commit
                else:
                    fetch_ref = "refs/heads/main"
                    expected_commit = displayed_commit

        if not _apply_still_valid():
            return self.snapshot()

        if self._is_busy_cb():
            cur = self.snapshot()
            if cur.busy_deferred:
                cur = self._set_snapshot(replace(cur, busy_deferred=False), persist=True)
            raise UpdateBusyError(cur)

        with self._state_lock:
            self._applying = True
            cur = self._snapshot
            updating_snap = replace(
                cur,
                state="updating",
                can_auto_apply=True,
                dirty_working_tree=False,
                busy_deferred=False,
                message="正在拉取并应用更新...",
                error="",
            )
            self._snapshot = updating_snap

        try:
            outcome = await asyncio.to_thread(
                self._execute_git_apply_sync,
                fetch_ref,
                expected_commit=expected_commit,
                still_valid=_apply_still_valid,
            )
        except asyncio.CancelledError:
            with self._state_lock:
                self._applying = False
                next_check = self._compute_next_check_at(parse_iso_utc(cur.last_checked_at))
                if self._channel != cur.channel:
                    self._snapshot = replace(
                        cur,
                        channel=self._channel,
                        auto_update_enabled=self._enabled,
                        auto_update_interval_hours=self._interval_hours,
                        next_check_at=next_check,
                        state="idle",
                        latest_version=None,
                        latest_tag=None,
                        latest_commit=None,
                        latest_released_at=None,
                        release_notes="",
                        release_url=None,
                        update_available=False,
                        busy_deferred=False,
                        can_auto_apply=True,
                        dirty_working_tree=False,
                        message="",
                        error="",
                    )
                else:
                    self._snapshot = replace(
                        cur,
                        channel=self._channel,
                        auto_update_enabled=self._enabled,
                        auto_update_interval_hours=self._interval_hours,
                        next_check_at=next_check,
                        can_auto_apply=True,
                        dirty_working_tree=False,
                    )
            raise
        finally:
            with self._state_lock:
                self._applying = False

        if outcome.kind == "cancelled_stale":
            should_persist_cancelled = False
            with self._state_lock:
                if self._snapshot.state == "updating":
                    next_check = self._compute_next_check_at(parse_iso_utc(cur.last_checked_at))
                    if self._channel != cur.channel:
                        restored = replace(
                            cur,
                            channel=self._channel,
                            auto_update_enabled=self._enabled,
                            auto_update_interval_hours=self._interval_hours,
                            next_check_at=next_check,
                            state="idle",
                            latest_version=None,
                            latest_tag=None,
                            latest_commit=None,
                            latest_released_at=None,
                            release_notes="",
                            release_url=None,
                            update_available=False,
                            busy_deferred=False,
                            message="",
                            error="",
                        )
                    else:
                        restored = replace(
                            cur,
                            channel=self._channel,
                            auto_update_enabled=self._enabled,
                            auto_update_interval_hours=self._interval_hours,
                            next_check_at=next_check,
                            busy_deferred=False,
                        )
                    self._snapshot = restored
                    should_persist_cancelled = True
                else:
                    restored = self._snapshot
            if should_persist_cancelled:
                self._persist_snapshot_best_effort(restored)
            return restored

        if outcome.kind == "busy_other_process":
            # Restore in-memory snapshot immediately so this process is never stuck in `updating`,
            # while avoiding any write to `update_state.json` owned by the active lock holder.
            self._set_snapshot(cur, persist=False)
            return replace(
                cur,
                state="error",
                busy_deferred=False,
                message=_MSG_UPDATE_IN_PROGRESS,
                error=outcome.detail_code or "update_in_progress",
            )

        if outcome.kind == "busy_task":
            busy_snap = self._set_snapshot(
                replace(
                    cur,
                    state="update_available" if cur.update_available else "idle",
                    busy_deferred=False,
                    message=_MSG_BUSY,
                    error="",
                ),
                persist=True,
            )
            raise UpdateBusyError(busy_snap)

        base_snap = self.snapshot()
        if outcome.kind == "target_mismatch":
            with self._state_lock:
                self._checked_target = None

        err_spec = _ERROR_OUTCOME_SPECS.get(outcome.kind)
        if err_spec is not None:
            can_apply_flag, dirty_flag, default_msg, default_err = err_spec
            return self._set_snapshot(
                replace(
                    base_snap,
                    state="error",
                    can_auto_apply=can_apply_flag,
                    dirty_working_tree=dirty_flag,
                    restart_required=False,
                    busy_deferred=False,
                    message=outcome.detail_message or default_msg,
                    error=outcome.detail_code or default_err,
                ),
                persist=True,
            )

        if outcome.kind == "already_up_to_date":
            return self._set_snapshot(
                replace(
                    base_snap,
                    state="up_to_date",
                    update_available=False,
                    restart_required=False,
                    can_auto_apply=True,
                    dirty_working_tree=False,
                    busy_deferred=False,
                    message=_MSG_UP_TO_DATE,
                    error="",
                ),
                persist=True,
            )

        new_info = outcome.new_info or resolve_build_info(self._repo_root)
        applied_tag: str | None = None
        if fetch_ref.startswith("refs/tags/"):
            candidate_tag = fetch_ref.removeprefix("refs/tags/")
            if _is_safe_tag(candidate_tag):
                applied_tag = candidate_tag
        applied_commit = new_info.commit or (
            expected_commit[:8].lower() if expected_commit else None
        )
        same_displayed_target = base_snap.latest_tag == applied_tag and (
            not base_snap.latest_commit
            or not applied_commit
            or base_snap.latest_commit.lower() == applied_commit.lower()
        )
        target_ver = (
            normalize_version(new_info.version)
            or (normalize_version(applied_tag) if applied_tag else None)
            or (base_snap.latest_version if same_displayed_target else None)
            or (applied_commit or "")
        )
        now = self._now_fn()
        return self._set_snapshot(
            replace(
                base_snap,
                state="restart_required",
                latest_version=new_info.version,
                latest_tag=applied_tag,
                latest_commit=applied_commit,
                latest_released_at=(
                    new_info.released_at
                    or (base_snap.latest_released_at if same_displayed_target else None)
                ),
                release_notes=base_snap.release_notes if same_displayed_target else "",
                release_url=base_snap.release_url if same_displayed_target else None,
                update_available=False,
                restart_required=True,
                can_auto_apply=True,
                dirty_working_tree=False,
                busy_deferred=False,
                last_updated_at=format_iso_utc(now),
                message=f"已更新至 v{target_ver}，请重启 MySky 生效",
                error="",
            ),
            persist=True,
        )

    async def apply_update(self, *, target_ref: str | None = None) -> UpdateStatusSnapshot:
        """Apply an update via git fast-forward; raises `UpdateBusyError` if a task is active."""
        if self._is_busy_cb():
            cur = self.snapshot()
            if cur.busy_deferred:
                cur = self._set_snapshot(replace(cur, busy_deferred=False), persist=True)
            raise UpdateBusyError(cur)

        async with self._op_lock:
            if self._is_busy_cb():
                cur = self.snapshot()
                if cur.busy_deferred:
                    cur = self._set_snapshot(replace(cur, busy_deferred=False), persist=True)
                raise UpdateBusyError(cur)
            return await self._apply_update_locked(target_ref=target_ref)

    def start_background(self) -> None:
        """Start the periodic notify-only update check scheduler on the event loop (idempotent)."""
        if self._closed or (self._bg_task is not None and not self._bg_task.done()):
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        self._schedule_wake = asyncio.Event()
        self._bg_task = loop.create_task(self._background_loop())

    def notify_hub_idle(self) -> None:
        """No-op hook retained for hub lifecycle compatibility; updates apply only on user action."""
        return

    async def _background_loop(self) -> None:
        wake = self._schedule_wake
        if wake is None:
            wake = asyncio.Event()
            self._schedule_wake = wake
        first_cycle = True
        while not self._closed:
            snap = self.snapshot()
            if not self._enabled or self._interval_hours <= 0 or snap.restart_required:
                if snap.next_check_at is not None and (
                    not self._enabled or self._interval_hours <= 0
                ):
                    self._set_snapshot(replace(snap, next_check_at=None), persist=False)
                wake.clear()
                await wake.wait()
                continue

            now = self._now_fn()
            interval_s = float(self._interval_hours) * 3600.0
            last_dt = parse_iso_utc(snap.last_checked_at)
            if first_cycle:
                if last_dt is not None:
                    elapsed = max(0.0, (now - last_dt).total_seconds())
                    remaining = max(0.0, interval_s - elapsed)
                    delay_s = max(self._startup_delay_s, remaining)
                else:
                    delay_s = self._startup_delay_s
                first_cycle = False
            else:
                delay_s = interval_s

            scheduled_at = format_iso_utc(now + timedelta(seconds=delay_s))
            self._set_snapshot(replace(self.snapshot(), next_check_at=scheduled_at), persist=False)

            wake.clear()
            try:
                await asyncio.wait_for(wake.wait(), timeout=delay_s)
                # Woken by live settings reconfiguration; recompute schedule.
                first_cycle = True
                continue
            except (asyncio.TimeoutError, TimeoutError):
                pass

            if self._closed or not self._enabled or self._interval_hours <= 0:
                continue
            try:
                await self.check_for_updates(auto_apply=False)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                logger.debug("Background update check failed: %s", type(exc).__name__)

    async def stop_background(self) -> None:
        """Gracefully cancel and await the background update check task."""
        self._closed = True
        if self._schedule_wake is not None:
            self._schedule_wake.set()
        task = self._bg_task
        self._bg_task = None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task


__all__ = [
    "DEFAULT_BUILD_INFO_FILENAME",
    "PACKAGE_BUILD_INFO_FILENAME",
    "UPDATE_STATE_FILENAME",
    "BuildInfo",
    "BuildSource",
    "UpdateBusyError",
    "UpdateManager",
    "UpdateState",
    "UpdateStatusSnapshot",
    "compare_versions",
    "default_repo_root",
    "format_iso_utc",
    "format_version_string",
    "is_newer_version",
    "normalize_version",
    "parse_iso_utc",
    "parse_version_tuple",
    "resolve_build_info",
    "utc_now",
    "utc_now_iso",
]
