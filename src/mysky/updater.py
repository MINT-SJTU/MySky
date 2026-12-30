"""Build metadata resolution, GitHub release/main checking, and manual git ff-only updater."""

from __future__ import annotations

import asyncio
import contextlib
import errno
import hashlib
import io
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, NoReturn, cast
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

UpdateState = Literal[
    "idle", "checking", "up_to_date", "update_available", "updating", "restart_required", "error"
]
BuildSource = Literal["git", "build_info", "package"]
DEFAULT_BUILD_INFO_FILENAME = ".mysky_build_info.json"
PACKAGE_BUILD_INFO_FILENAME = "build_info.json"
UPDATE_STATE_FILENAME = "update_state.json"

_STATES = frozenset(
    {"idle", "checking", "up_to_date", "update_available", "updating", "restart_required", "error"}
)
_VER_RE = re.compile(r"^[vV]?(\d+(?:\.\d+)*)(?:-([0-9A-Za-z.-]+))?(?:\+[0-9A-Za-z.-]+)?$")
_SHA_RE = re.compile(r"^[0-9a-fA-F]{7,40}$")
_TAG_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_REF_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._/-]{0,199}$")
_GH_SSH_RE = re.compile(
    r"^(?:ssh://)?git@github\.com[:/]([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+?)(?:\.git)?/?$", re.I
)
_LOOPBACK = frozenset({"127.0.0.1", "localhost", "::1"})
_GIT_STRIP_ENV = frozenset(
    {
        "GIT_DIR",
        "GIT_WORK_TREE",
        "GIT_INDEX_FILE",
        "GIT_COMMON_DIR",
        "GIT_OBJECT_DIRECTORY",
        "GIT_ALTERNATE_OBJECT_DIRECTORIES",
    }
)
_MAX_NOTES, _MAX_HTTP_BYTES = 4000, 512 * 1024
_MSG_BUSY = "当前有任务正在运行，请停止后再更新。"
_MSG_PENDING_DIST = "前端构建产物待修复，请点击「立即更新」重试完成。"
_NONE_KEYS = ("latest_version", "latest_tag", "latest_commit", "latest_released_at", "release_url")


def _as_dict(v: Any) -> dict[str, Any]:
    return v if isinstance(v, dict) else {}


def _clean_env() -> dict[str, str]:
    skip = _GIT_STRIP_ENV
    env = {k: v for k, v in os.environ.items() if not k.startswith("MYSKY_") and k not in skip}
    env["GIT_TERMINAL_PROMPT"] = "0"
    return env


def _os_flock(fd: int, *, exclusive: bool = False, unlock: bool = False) -> None:
    if sys.platform == "win32":
        import msvcrt

        if not unlock and os.fstat(fd).st_size == 0:
            os.write(fd, b"\0")
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK if unlock else msvcrt.LK_NBLCK, 1)
    else:
        import fcntl

        flag = fcntl.LOCK_EX if exclusive else fcntl.LOCK_SH
        fcntl.flock(fd, fcntl.LOCK_UN if unlock else (flag | fcntl.LOCK_NB))


def _resolve_git_dir(repo_root: pathlib.Path) -> pathlib.Path | None:
    dot_git = repo_root / ".git"
    if dot_git.is_dir():
        return dot_git.resolve()
    if dot_git.is_file():
        with contextlib.suppress(OSError):
            lines = dot_git.read_text(encoding="utf-8", errors="replace").splitlines()
            if lines and lines[0].strip().lower().startswith("gitdir:"):
                raw = lines[0].split(":", 1)[1].strip()
                if raw:
                    gd = pathlib.Path(raw)
                    gd = gd.resolve() if gd.is_absolute() else (repo_root / gd).resolve()
                    if gd.is_dir():
                        return gd
    return None


_BUSY_ERRNOS = frozenset(
    e
    for name in ("EACCES", "EAGAIN", "EWOULDBLOCK", "EDEADLK")
    if (e := getattr(errno, name, None)) is not None
)


def _try_open_lock(path: pathlib.Path, *, exclusive: bool) -> tuple[str, int | None]:
    try:
        if sys.platform != "win32" and path.is_dir():
            fd = os.open(str(path), os.O_RDONLY)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(str(path), os.O_CREAT | os.O_RDWR, 0o600)
    except OSError:
        return "unwritable", None
    try:
        _os_flock(fd, exclusive=exclusive)
        return "ok", fd
    except OSError as exc:
        with contextlib.suppress(OSError):
            os.close(fd)
        if isinstance(exc, BlockingIOError) or exc.errno in _BUSY_ERRNOS:
            return "busy", None
        return "unwritable", None


def _close_lock_fds(fds: list[int]) -> None:
    for fd in fds:
        with contextlib.suppress(OSError):
            _os_flock(fd, unlock=True)
        with contextlib.suppress(OSError):
            os.close(fd)


def _probe_dir_writable(path: pathlib.Path) -> None:
    probe = path / f".mysky_write_probe.{os.getpid()}.{threading.get_ident()}"
    try:
        probe.mkdir()
        probe.rmdir()
    except OSError as exc:
        with contextlib.suppress(OSError):
            probe.rmdir()
        raise _UpdateError("desktop_build_failed", "前端目录不可写，未修改本地代码。") from exc


class _RepoLock:
    """In-process + cross-process shared/exclusive repo lock without ctypes."""

    def __init__(self) -> None:
        self._mu, self._readers, self._writer = threading.Lock(), 0, False
        self._fds: list[int] = []

    def acquire(self, paths: tuple[pathlib.Path, ...], *, exclusive: bool) -> bool:
        with self._mu:
            if self._writer or (exclusive and self._readers > 0):
                return False
            if exclusive or self._readers == 0:
                acquired: list[int] = []
                for path in paths:
                    status, fd = _try_open_lock(path, exclusive=exclusive)
                    if status == "ok" and fd is not None:
                        acquired.append(fd)
                        if not exclusive:
                            break
                    elif status == "busy":
                        _close_lock_fds(acquired)
                        return False
                if not acquired and exclusive:
                    return False
                self._fds = acquired
            self._writer = exclusive or self._writer
            self._readers += 0 if exclusive else 1
            return True

    def release(self, *, exclusive: bool) -> None:
        with self._mu:
            if exclusive and not self._writer:
                return
            if not exclusive and self._readers <= 0:
                return
            self._writer = False if exclusive else self._writer
            self._readers -= 0 if exclusive else 1
            if (exclusive or self._readers == 0) and self._fds:
                _close_lock_fds(self._fds)
                self._fds = []


_REPO_LOCKS_MU = threading.Lock()
_REPO_LOCKS: dict[str, _RepoLock] = {}


def _is_desktop_web_source(path: str) -> bool:
    p = path.strip().replace("\\", "/")
    if not p.startswith("desktop/"):
        return False
    s = p[8:]
    return (
        s.startswith(("src/", "vite.config.", "tsconfig"))
        or ("/" not in s and s.endswith(".html"))
        or s in {"package.json", "package-lock.json"}
    )


def _remote(msg: str = "", avail: bool = False, **kw: Any) -> dict[str, Any]:
    d: dict[str, Any] = {**dict.fromkeys(_NONE_KEYS), "state": "idle", "release_notes": ""}
    d.update(update_available=avail, busy_deferred=False, message=msg, error="")
    d.update(kw)
    return d


def parse_iso_utc(raw: Any) -> datetime | None:
    if not isinstance(raw, str) or not (s := raw.strip()):
        return None
    with contextlib.suppress(ValueError):
        dt = datetime.fromisoformat(f"{s[:-1]}+00:00" if s.endswith(("Z", "z")) else s)
        return (dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)).astimezone(timezone.utc)
    return None


def format_iso_utc(dt: datetime | None) -> str | None:
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ") if dt is not None else None


def normalize_version(raw: Any) -> str:
    s = raw.strip() if isinstance(raw, str) else ""
    return s[1:] if len(s) > 1 and s[0] in "vV" and s[1].isdigit() else s


def parse_version_tuple(raw: Any) -> tuple[int, ...] | None:
    m = _VER_RE.fullmatch(raw.strip()) if isinstance(raw, str) else None
    return tuple(int(p) for p in m.group(1).split(".")) if m else None


def compare_versions(a: str | None, b: str | None) -> int | None:
    ma = _VER_RE.fullmatch(a.strip()) if isinstance(a, str) else None
    mb = _VER_RE.fullmatch(b.strip()) if isinstance(b, str) else None
    if not ma or not mb:
        return None
    ca, cb = [int(p) for p in ma.group(1).split(".")], [int(p) for p in mb.group(1).split(".")]
    w = max(len(ca), len(cb))
    pa, pb = ca + [0] * (w - len(ca)), cb + [0] * (w - len(cb))
    if pa != pb:
        return -1 if pa < pb else 1
    ra, rb = ma.group(2), mb.group(2)
    if ra == rb:
        return 0
    if ra is None or rb is None:
        return 1 if ra is None else -1
    ka = [(0, int(x), "") if x.isdigit() else (1, 0, x) for x in ra.split(".")]
    kb = [(0, int(x), "") if x.isdigit() else (1, 0, x) for x in rb.split(".")]
    return -1 if ka < kb else (1 if ka > kb else 0)


def is_newer_version(latest: str | None, current: str | None) -> bool:
    return compare_versions(latest, current) == 1


def _sanitize_url(raw: Any) -> str | None:
    if not isinstance(raw, str) or not (s := raw.strip()) or any(ord(c) <= 32 for c in s):
        return None
    with contextlib.suppress(ValueError):
        p = urlsplit(s)
        sc, host = p.scheme.lower(), (p.hostname or "").lower()
        if not (p.username or p.password) and host:
            return s if sc == "https" or (sc == "http" and host in _LOOPBACK) else None
    return None


def _origin(url: str) -> tuple[str, str, int]:
    p = urlsplit(url)
    sc = p.scheme.lower()
    return (sc, (p.hostname or "").lower(), p.port or (443 if sc == "https" else 80))


def _github_slug(url: str) -> str | None:
    if m := _GH_SSH_RE.fullmatch(s := url.strip()):
        return m.group(1)
    with contextlib.suppress(ValueError):
        p = urlsplit(s)
        if p.scheme.lower() in {"http", "https"} and (p.hostname or "").lower() == "github.com":
            parts = [seg for seg in p.path.strip("/").removesuffix(".git").split("/") if seg]
            return f"{parts[0]}/{parts[1]}" if len(parts) == 2 else None
    return None


def _run_cmd(
    cmd: list[str], *, cwd: pathlib.Path | None = None, timeout: float = 10.0
) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        cmd,
        cwd=str(cwd) if cwd is not None else None,
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=_clean_env(),
        check=False,
    )


def _git(root: pathlib.Path, *args: str, timeout: float = 10.0) -> tuple[int, str] | None:
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        p = _run_cmd(["git", "-C", str(root), *args], timeout=timeout)
        return p.returncode, p.stdout.strip()
    return None


def _git_out(root: pathlib.Path, *args: str, timeout: float = 5.0) -> str | None:
    res = _git(root, *args, timeout=timeout)
    return res[1] if res is not None and res[0] == 0 else None


def _read_git_head(root: pathlib.Path) -> str | None:
    if (gd := _resolve_git_dir(root)) is not None:
        with contextlib.suppress(OSError):
            txt = (gd / "HEAD").read_text(encoding="utf-8").strip()
            if _SHA_RE.fullmatch(txt):
                return txt.lower()
            if txt.startswith("ref: ") and (ref := gd / txt[5:].strip()).is_file():
                sha = ref.read_text(encoding="utf-8").strip()
                if _SHA_RE.fullmatch(sha):
                    return sha.lower()
    return _git_out(root, "rev-parse", "HEAD")


@dataclass(frozen=True)
class BuildInfo:
    version: str
    commit: str = ""
    released_at: str | None = None
    source: BuildSource = "package"

    def format_cli_version(self) -> str:
        d = [x for x in (self.commit, self.released_at) if x]
        return f"mysky {self.version} ({', '.join(d)})" if d else f"mysky {self.version}"


def _read_build_info(path: pathlib.Path) -> BuildInfo | None:
    if not path.is_file():
        return None
    with contextlib.suppress(OSError, ValueError):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(raw, dict) and (ver := normalize_version(raw.get("version"))):
            c = raw["commit"].strip()[:8].lower() if isinstance(raw.get("commit"), str) else ""
            rel = format_iso_utc(parse_iso_utc(raw.get("released_at")))
            return BuildInfo(ver, c, rel, "build_info")
    return None


def resolve_build_info(
    repo_root: pathlib.Path | None = None, *, build_info_path: pathlib.Path | None = None
) -> BuildInfo:
    if build_info_path is not None and (explicit := _read_build_info(build_info_path)):
        return explicit
    root = repo_root if repo_root is not None else pathlib.Path(__file__).resolve().parents[2]
    if (root / ".git").exists():
        cnt = _git_out(root, "rev-list", "--count", "HEAD")
        sha = _git_out(root, "rev-parse", "HEAD")
        if cnt and cnt.isdigit() and sha and _SHA_RE.fullmatch(sha):
            rel = format_iso_utc(parse_iso_utc(_git_out(root, "show", "-s", "--format=%cI")))
            return BuildInfo(f"0.1.{int(cnt)}", sha[:8].lower(), rel, "git")
    cands = [root / DEFAULT_BUILD_INFO_FILENAME]
    if repo_root is None:
        cands.append(pathlib.Path(__file__).resolve().parent / PACKAGE_BUILD_INFO_FILENAME)
    return next((i for p in cands if (i := _read_build_info(p))), None) or BuildInfo(__version__)


def format_version_string(repo_root: pathlib.Path | None = None) -> str:
    return resolve_build_info(repo_root).format_cli_version()


@dataclass(frozen=True)
class UpdateStatusSnapshot:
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
    def __init__(self, snapshot: UpdateStatusSnapshot) -> None:
        super().__init__(_MSG_BUSY)
        self.snapshot = snapshot


class _UpdateError(RuntimeError):
    def __init__(self, code: str, msg: str, *, can_apply: bool = True, dirty: bool = False) -> None:
        super().__init__(msg)
        self.code, self.user_message, self.can_apply, self.dirty = code, msg, can_apply, dirty


class _ChannelSwitchedError(RuntimeError):
    pass


def _write_json_atomic(path: pathlib.Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with contextlib.suppress(OSError):
        os.chmod(path.parent, 0o700)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{threading.get_ident()}.tmp")
    try:
        tmp.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
        with contextlib.suppress(OSError):
            os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def _check_err(exc: Exception) -> tuple[str, str]:
    if isinstance(exc, _UpdateError):
        return exc.code, exc.user_message
    if isinstance(exc, httpx.TimeoutException | asyncio.TimeoutError | TimeoutError):
        return "timeout", "检查更新超时，请稍后重试。"
    if isinstance(exc, httpx.ConnectError):
        return "network_unreachable", "无法连接更新服务器。"
    return "check_failed", f"检查更新失败（{type(exc).__name__}）。"


class UpdateManager:
    """Notify-only update checker and fail-closed manual git fast-forward updater."""

    def __init__(
        self,
        update_settings: UpdateSettings | None = None,
        *,
        state_dir: pathlib.Path | None = None,
        repo_root: pathlib.Path | None = None,
        is_busy: Callable[[], bool] | None = None,
        build_info: BuildInfo | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ) -> None:
        cfg = update_settings or UpdateSettings()
        self._repo = validate_update_repo(cfg.repo)
        self._api_url = validate_update_api_url(cfg.api_base_url)
        self._startup_delay_s = float(cfg.startup_delay_s)
        self._timeout_s = float(cfg.request_timeout_s)
        self._state_path = (state_dir / UPDATE_STATE_FILENAME) if state_dir else None
        self._repo_root = (repo_root or pathlib.Path(__file__).resolve().parents[2]).resolve()
        with _REPO_LOCKS_MU:
            self._repo_lock = _REPO_LOCKS.setdefault(str(self._repo_root), _RepoLock())
        repo_h = hashlib.sha256(str(self._repo_root).encode("utf-8")).hexdigest()[:16]
        fallback_lock = (
            (state_dir.resolve() / f".repo_{repo_h}.lock")
            if state_dir is not None
            else (pathlib.Path(tempfile.gettempdir()).resolve() / f"mysky_repo_{repo_h}.lock")
        )
        git_dir = _resolve_git_dir(self._repo_root)
        primary = (
            (git_dir if sys.platform != "win32" else (git_dir / "mysky.updater.lock"))
            if git_dir is not None
            else None
        )
        self._repo_lock_paths: tuple[pathlib.Path, ...] = (
            (primary, fallback_lock)
            if primary is not None and primary != fallback_lock
            else (fallback_lock,)
        )
        self._is_busy_cb = is_busy or (lambda: False)
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._build_info = build_info or resolve_build_info(self._repo_root)
        self._lock, self._op_lock = threading.Lock(), asyncio.Lock()
        self._target: tuple[UpdateChannel, str, str | None] | None = None
        self._apply_ctx: tuple[int, UpdateChannel] | None = None
        self._pending_dist_commit: str | None = None
        self._config_gen = 0
        self._task_locked = self._applying = self._closed = False
        self._bg_task: asyncio.Task[None] | None = None
        self._wake: asyncio.Event | None = None
        bi = self._build_info
        self._snapshot = UpdateStatusSnapshot(
            repo=self._repo,
            channel=cfg.channel,
            auto_update_enabled=bool(cfg.enabled),
            auto_update_interval_hours=int(cfg.interval_hours),
            current_version=bi.version,
            current_commit=bi.commit,
            current_released_at=bi.released_at,
            can_auto_apply=(self._repo_root / ".git").exists(),
        )
        self._load_state()

    @property
    def build_info(self) -> BuildInfo:
        return self._build_info

    @property
    def state_path(self) -> pathlib.Path | None:
        return self._state_path

    def is_updating(self) -> bool:
        with self._lock:
            return self._applying or self._snapshot.state == "updating"

    def snapshot(self) -> UpdateStatusSnapshot:
        with self._lock:
            return self._snapshot

    def status_dict(self) -> dict[str, Any]:
        return self.snapshot().to_dict()

    def acquire_task_lock(self) -> bool:
        with self._lock:
            if self._applying or self._snapshot.state == "updating":
                return False
            if self._task_locked:
                return True
            if not self._repo_lock.acquire(self._repo_lock_paths, exclusive=False):
                return False
            self._task_locked = True
            return True

    def release_task_lock(self) -> None:
        with self._lock:
            if not self._task_locked:
                return
            self._task_locked = False
            self._repo_lock.release(exclusive=False)

    def notify_hub_idle(self) -> None:
        """No-op compatibility hook; updates apply only on explicit user action."""

    def _is_busy(self) -> bool:
        with self._lock:
            if self._task_locked:
                return True
        return bool(self._is_busy_cb())

    def _next_check(self, ref_time: datetime | None, en: bool, iv: int) -> str | None:
        if en and iv > 0 and ref_time:
            return format_iso_utc(ref_time + timedelta(hours=iv))
        return None

    def _patch(self, *, persist: bool = False, **kw: Any) -> UpdateStatusSnapshot:
        with self._lock:
            snap = replace(self._snapshot, **kw)
            self._snapshot = snap
            pending = self._pending_dist_commit
        if persist and self._state_path is not None:
            payload = snap.to_dict()
            if pending:
                payload["pending_dist_commit"] = pending
            with contextlib.suppress(OSError):
                _write_json_atomic(self._state_path, payload)
        return snap

    def _set_pending_dist(self, commit: str | None) -> None:
        with self._lock:
            self._pending_dist_commit = commit
            snap = self._snapshot
        if self._state_path is not None:
            payload = snap.to_dict()
            if commit:
                payload["pending_dist_commit"] = commit
            with contextlib.suppress(OSError):
                _write_json_atomic(self._state_path, payload)

    def _active_pending_dist(self) -> str | None:
        with self._lock:
            pending = self._pending_dist_commit
        if not pending:
            return None
        if (self._repo_root / "desktop" / "dist").is_dir() and (
            _read_git_head(self._repo_root) == pending
        ):
            return pending
        self._set_pending_dist(None)
        return None

    def _fail(self, code: str, msg: str, **kw: Any) -> UpdateStatusSnapshot:
        kw.update(state="error", restart_required=False, busy_deferred=False, message=msg)
        return self._patch(persist=True, error=code, **kw)

    def _fail_exc(self, exc: _UpdateError) -> UpdateStatusSnapshot:
        with self._lock:
            has_pending = bool(self._pending_dist_commit)
        kw: dict[str, Any] = {"update_available": True} if has_pending else {}
        return self._fail(
            exc.code,
            exc.user_message,
            can_auto_apply=exc.can_apply,
            dirty_working_tree=exc.dirty,
            **kw,
        )

    def _channel_aborted(self) -> UpdateStatusSnapshot:
        kw = _remote(
            "更新通道已切换，已中止本次更新。",
            state="error",
            error="channel_changed",
            restart_required=False,
        )
        return self._patch(persist=True, **kw)

    def _load_state(self) -> None:
        if not self._state_path or not self._state_path.is_file():
            return
        with contextlib.suppress(OSError, ValueError):
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            cur = self._snapshot
            ok = isinstance(raw, dict) and raw.get("repo") == self._repo
            if not ok or raw.get("channel") != cur.channel:
                return
            ver = normalize_version(raw.get("latest_version")) or None
            rc, rt, rs = raw.get("latest_commit"), raw.get("latest_tag"), raw.get("state")
            commit = rc.strip()[:8].lower() if isinstance(rc, str) and rc.strip() else None
            st = cast(UpdateState, rs) if isinstance(rs, str) and rs in _STATES else "idle"
            req, avail = bool(raw.get("restart_required")), bool(raw.get("update_available"))
            cur_c = self._build_info.commit.lower()
            raw_pend = raw.get("pending_dist_commit")
            pend = (
                raw_pend.strip().lower()
                if isinstance(raw_pend, str) and _SHA_RE.fullmatch(raw_pend.strip())
                else None
            )
            has_dist = (self._repo_root / "desktop" / "dist").is_dir()
            if pend and (not has_dist or _read_git_head(self._repo_root) != pend):
                pend = None
            self._pending_dist_commit = pend
            err, msg = "", ""
            cmp = compare_versions(self._build_info.version, ver) if ver else None
            done = bool(cur_c and commit == cur_c) or bool(
                cmp is not None and cmp >= 0 and not (cur_c and commit)
            )
            if pend and not req:
                avail = True
                if st in {"idle", "up_to_date", "checking", "updating"}:
                    st = "update_available"
                if st == "error":
                    raw_err, raw_msg = raw.get("error"), raw.get("message")
                    err = (
                        raw_err if isinstance(raw_err, str) and raw_err else "desktop_build_failed"
                    )
                    msg = raw_msg if isinstance(raw_msg, str) and raw_msg else _MSG_PENDING_DIST
                else:
                    msg = _MSG_PENDING_DIST
            elif req and done and not pend:
                st, req, avail = "up_to_date", False, False
            elif req:
                st, avail = "restart_required", False
            elif st in {"checking", "updating"}:
                st = "update_available" if avail else "idle"
            chk = parse_iso_utc(raw.get("last_checked_at"))
            nxt = self._next_check(chk, cur.auto_update_enabled, cur.auto_update_interval_hours)
            tag = rt.strip() if isinstance(rt, str) and _TAG_RE.fullmatch(rt) else None
            self._patch(
                state=st,
                latest_version=ver,
                latest_commit=commit,
                update_available=avail,
                latest_tag=tag,
                release_url=_sanitize_url(raw.get("release_url")),
                restart_required=req,
                last_checked_at=format_iso_utc(chk),
                next_check_at=nxt,
                last_updated_at=format_iso_utc(parse_iso_utc(raw.get("last_updated_at"))),
                error=err,
                message=msg,
            )

    def configure(
        self, *, enabled: bool, interval_hours: int, channel: UpdateChannel
    ) -> UpdateStatusSnapshot:
        bad_iv = isinstance(interval_hours, bool) or (
            interval_hours not in ALLOWED_AUTO_UPDATE_INTERVAL_HOURS
        )
        if bad_iv:
            raise ValueError("auto_update_interval_hours must be one of 0, 6, 12, 24")
        if channel not in ("release", "main"):
            raise ValueError("auto_update_channel must be 'release' or 'main'")
        with self._lock:
            cur = self._snapshot
            changed = channel != cur.channel
            if changed:
                self._target = None
                self._config_gen += 1
            persist = changed and not cur.restart_required and not self._applying
            reset_remote = persist and not self._pending_dist_commit
            en, iv = bool(enabled), int(interval_hours)
            kw: dict[str, Any] = _remote() if reset_remote else {"busy_deferred": False}
            nxt = self._next_check(parse_iso_utc(cur.last_checked_at), en, iv)
            kw.update(
                channel=channel,
                auto_update_enabled=en,
                auto_update_interval_hours=iv,
                next_check_at=nxt,
            )
        snap = self._patch(persist=persist, **kw)
        if self._wake is not None:
            self._wake.set()
        return snap

    def _inspect_repo(self) -> tuple[bool, bool, str | None]:
        if not (self._repo_root / ".git").exists():
            return False, False, None
        inside = (_git_out(self._repo_root, "rev-parse", "--is-inside-work-tree") or "").lower()
        if inside != "true":
            return False, False, None
        st = _git(self._repo_root, "status", "--porcelain", "--untracked-files=normal")
        if st is None or st[0] != 0:
            return False, False, None
        branch = _git_out(self._repo_root, "symbolic-ref", "--short", "-q", "HEAD") or None
        return True, bool(st[1]), branch

    def _is_ancestor(self, sha: str) -> bool:
        if not _SHA_RE.fullmatch(sha) or not (self._repo_root / ".git").exists():
            return False
        res = _git(self._repo_root, "merge-base", "--is-ancestor", sha, "HEAD", timeout=5.0)
        return res is not None and res[0] == 0

    async def _http_get_dict(self, path: str) -> dict[str, Any] | None:
        origin = _origin(self._api_url)
        hdrs = {
            "User-Agent": f"MySky/{self._build_info.version}",
            "Accept": "application/vnd.github+json",
        }
        async with httpx.AsyncClient(timeout=self._timeout_s, follow_redirects=False) as client:
            url = f"{self._api_url}{path}"
            for _ in range(3):
                async with client.stream("GET", url, headers=hdrs) as resp:
                    if resp.status_code in {301, 302, 303, 307, 308}:
                        loc = (resp.headers.get("location") or "").strip()
                        nxt = urljoin(url, loc) if loc else ""
                        p = urlsplit(nxt)
                        if not loc or p.username or p.password or _origin(nxt) != origin:
                            raise _UpdateError(
                                "cross_host_redirect_blocked", "已拦截跨主机重定向。"
                            )
                        url = nxt
                        continue
                    if resp.status_code == 404:
                        return None
                    if resp.status_code != 200:
                        code = resp.status_code
                        raise _UpdateError(f"http_{code}", f"检查更新失败：HTTP {code}。")
                    buf = bytearray()
                    async for chunk in resp.aiter_bytes():
                        buf.extend(chunk)
                        if len(buf) > _MAX_HTTP_BYTES:
                            raise _UpdateError("response_too_large", "更新接口返回数据过大。")
                    try:
                        parsed = json.loads(buf.decode("utf-8"))
                    except (UnicodeDecodeError, ValueError) as exc:
                        raise _UpdateError("invalid_json_payload", "返回无效 JSON。") from exc
                    if not isinstance(parsed, dict):
                        raise _UpdateError("invalid_json_payload", "返回非对象 JSON。")
                    return parsed
        raise _UpdateError("too_many_redirects", "重定向次数过多。")

    async def _is_remote_newer(self, ver: str | None, sha: str | None, rel: str | None) -> bool:
        cur_c = self._build_info.commit.lower()
        if sha and (
            (cur_c and cur_c == sha[:8]) or await asyncio.to_thread(self._is_ancestor, sha)
        ):
            return False
        if ver is not None and (cmp := compare_versions(ver, self._build_info.version)) is not None:
            return cmp > 0
        ldt, cdt = parse_iso_utc(rel), parse_iso_utc(self._build_info.released_at)
        if ldt and cdt and ldt != cdt:
            return ldt > cdt
        return bool(ldt is not None and cdt is None) or (ver is None and not cur_c)

    async def _fetch_remote(
        self, repo: str, ch: UpdateChannel
    ) -> tuple[dict[str, Any], str | None, str | None]:
        if ch == "main":
            data = await self._http_get_dict(f"/repos/{repo}/branches/main")
            if data is None:
                data = await self._http_get_dict(f"/repos/{repo}/commits/main")
            if data is None:
                raise _UpdateError("http_404", "检查更新失败：HTTP 404。")
            outer = _as_dict(data.get("commit"))
            env = outer if (not isinstance(data.get("sha"), str) and outer) else data
            sha = str(env.get("sha") or "").strip().lower()
            if not _SHA_RE.fullmatch(sha):
                raise _UpdateError("invalid_commit_payload", "提交哈希无效。")
            cobj = _as_dict(env.get("commit"))
            dt_raw = _as_dict(cobj.get("committer")).get("date") or _as_dict(
                cobj.get("author")
            ).get("date")
            rel = format_iso_utc(parse_iso_utc(dt_raw))
            avail = await self._is_remote_newer(None, sha, rel)
            raw_m = cobj.get("message")
            notes = raw_m.strip()[:_MAX_NOTES] if isinstance(raw_m, str) else ""
            msg = f"发现 main 分支新提交（{sha[:8]}）" if avail else "当前已是 main 分支最新提交"
            url = _sanitize_url(env.get("html_url") or data.get("html_url"))
            f = _remote(
                msg,
                avail,
                latest_commit=sha[:8],
                latest_released_at=rel,
                release_notes=notes,
                release_url=url,
            )
            return f, "refs/heads/main", sha

        data = await self._http_get_dict(f"/repos/{repo}/releases/latest")
        if data is None:
            return _remote("暂无正式发版，当前版本无需更新。"), None, None
        tag = str(data.get("tag_name") or "").strip()
        if not (_TAG_RE.fullmatch(tag) and ".." not in tag):
            raise _UpdateError("invalid_release_tag", "Release 标签格式无效。")
        ver = normalize_version(tag)
        cish = str(data.get("target_commitish") or "").strip().lower()
        exp = cish if _SHA_RE.fullmatch(cish) else None
        rel = format_iso_utc(parse_iso_utc(data.get("published_at") or data.get("created_at")))
        avail = await self._is_remote_newer(ver, exp, rel)
        raw_b = data.get("body")
        notes = raw_b.strip()[:_MAX_NOTES] if isinstance(raw_b, str) else ""
        msg = f"发现新版本 v{ver}" if avail else f"当前已是最新版本（v{self._build_info.version}）"
        f = _remote(
            msg,
            avail,
            latest_version=ver,
            latest_tag=tag,
            latest_commit=exp[:8] if exp else None,
            latest_released_at=rel,
            release_notes=notes,
            release_url=_sanitize_url(data.get("html_url")),
        )
        return f, f"refs/tags/{tag}", exp

    async def _check_once(self) -> UpdateStatusSnapshot:
        cur = self.snapshot()
        ch = cur.channel
        if cur.restart_required:
            now = self._now_fn()
            nxt = self._next_check(now, cur.auto_update_enabled, cur.auto_update_interval_hours)
            return self._patch(persist=True, last_checked_at=format_iso_utc(now), next_check_at=nxt)
        is_git, dirty, branch = await asyncio.to_thread(self._inspect_repo)
        can_apply = is_git and branch == "main"
        if await asyncio.to_thread(self._active_pending_dist) is not None:
            now = self._now_fn()
            nxt = self._next_check(now, cur.auto_update_enabled, cur.auto_update_interval_hours)
            return self._patch(
                persist=True,
                state="error",
                error="desktop_build_failed",
                update_available=True,
                restart_required=False,
                can_auto_apply=can_apply,
                dirty_working_tree=dirty,
                busy_deferred=False,
                last_checked_at=format_iso_utc(now),
                next_check_at=nxt,
                message=_MSG_PENDING_DIST,
            )
        self._patch(state="checking", can_auto_apply=can_apply, dirty_working_tree=dirty, error="")
        try:
            fields, target_ref, exp = await asyncio.wait_for(
                self._fetch_remote(self._repo, ch), timeout=self._timeout_s
            )
        except asyncio.CancelledError:
            self._patch(state=cur.state, can_auto_apply=can_apply, dirty_working_tree=dirty)
            raise
        except Exception as exc:
            now, s = self._now_fn(), self.snapshot()
            nxt = self._next_check(now, s.auto_update_enabled, s.auto_update_interval_hours)
            return self._fail(
                *_check_err(exc),
                can_auto_apply=can_apply,
                dirty_working_tree=dirty,
                last_checked_at=format_iso_utc(now),
                next_check_at=nxt,
            )
        now = self._now_fn()
        with self._lock:
            s = self._snapshot
            if s.channel != ch:
                return s
            self._target = (ch, target_ref, exp) if target_ref else None
        nxt = self._next_check(now, s.auto_update_enabled, s.auto_update_interval_hours)
        st = "update_available" if fields["update_available"] else "up_to_date"
        fields.update(
            state=st,
            restart_required=False,
            can_auto_apply=can_apply,
            dirty_working_tree=dirty,
            last_checked_at=format_iso_utc(now),
            next_check_at=nxt,
        )
        return self._patch(persist=True, **fields)

    async def check_for_updates(self, *, auto_apply: bool = False) -> UpdateStatusSnapshot:
        """Query GitHub Releases / main commit to refresh update status (notify-only)."""
        _ = auto_apply
        async with self._op_lock:
            return await self._check_once()

    def _validate_clean_main_repo(self) -> str:
        is_git, dirty, branch = self._inspect_repo()
        if not is_git:
            raise _UpdateError("not_a_git_repository", "非 Git 仓库。", can_apply=False)
        if branch is None:
            raise _UpdateError(
                "detached_head", "处于 detached HEAD。", can_apply=False, dirty=dirty
            )
        if branch != "main":
            raise _UpdateError(
                "non_main_branch", f"分支 {branch} 非 main。", can_apply=False, dirty=dirty
            )
        if dirty:
            raise _UpdateError("dirty_working_tree", "本地有未提交改动，已跳过。", dirty=True)
        remote_url = (_git_out(self._repo_root, "remote", "get-url", "origin") or "").strip()
        slug = _github_slug(remote_url)
        is_net = remote_url.lower().startswith(("http://", "https://", "ssh://", "git@", "git://"))
        if (slug is not None and slug.lower() != self._repo.lower()) or (is_net and slug is None):
            raise _UpdateError("origin_repo_mismatch", "origin 仓库不匹配。", can_apply=False)
        if not (prev_head := _git_out(self._repo_root, "rev-parse", "HEAD")):
            raise _UpdateError("git_head_unreadable", "无法读取 HEAD。", can_apply=False)
        return prev_head

    def _stage_desktop_dist(self, fetched: str) -> tuple[pathlib.Path, pathlib.Path]:
        try:
            stage_root = pathlib.Path(
                tempfile.mkdtemp(prefix=".mysky_dist_", dir=str(self._repo_root.parent))
            )
        except OSError:
            stage_root = pathlib.Path(tempfile.mkdtemp(prefix="mysky_dist_"))
        try:
            arc_cmd = [
                "git",
                "-C",
                str(self._repo_root),
                "archive",
                "--format=tar",
                fetched,
                "--",
                "desktop",
            ]
            arc = subprocess.run(
                arc_cmd,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                timeout=60.0,
                env=_clean_env(),
                check=False,
            )
            if arc.returncode != 0 or not arc.stdout:
                raise RuntimeError(f"git archive failed ({arc.returncode})")
            base = stage_root.resolve()
            with tarfile.open(fileobj=io.BytesIO(arc.stdout), mode="r:") as tf:
                for m in tf.getmembers():
                    parts = pathlib.PurePosixPath(m.name).parts
                    bad = (
                        not parts
                        or m.name.startswith("/")
                        or ".." in parts
                        or ":" in parts[0]
                        or m.issym()
                        or m.islnk()
                        or m.isdev()
                    )
                    if bad:
                        raise RuntimeError(f"unsafe archive entry: {m.name}")
                    dst = (stage_root / pathlib.Path(*parts)).resolve()
                    if not dst.is_relative_to(base):
                        raise RuntimeError(f"archive escape: {m.name}")
                    if m.isdir():
                        dst.mkdir(parents=True, exist_ok=True)
                    elif m.isfile():
                        dst.parent.mkdir(parents=True, exist_ok=True)
                        if (src := tf.extractfile(m)) is not None:
                            dst.write_bytes(src.read())
            stage_desktop = stage_root / "desktop"
            if not stage_desktop.is_dir():
                raise RuntimeError("desktop directory missing from archive")
            src_nm = self._repo_root / "desktop" / "node_modules"
            dst_nm = stage_desktop / "node_modules"
            if src_nm.exists() and not dst_nm.exists():
                try:
                    dst_nm.symlink_to(src_nm.resolve(), target_is_directory=True)
                except OSError:
                    shutil.copytree(src_nm, dst_nm)
            stage_dist = stage_desktop / ".dist.out"
            npm = shutil.which("npm") or ("npm.cmd" if sys.platform == "win32" else "npm")
            proc = _run_cmd(
                [npm, "run", "build:web", "--", "--outDir", stage_dist.name],
                cwd=stage_desktop,
                timeout=180.0,
            )
            if proc.returncode != 0 or not (stage_dist / "settings.html").is_file():
                raise RuntimeError(f"npm build failed ({proc.returncode})")
            return stage_root, stage_dist
        except BaseException as exc:
            shutil.rmtree(stage_root, ignore_errors=True)
            raise _UpdateError("desktop_build_failed", "前端构建失败，未修改本地代码。") from exc

    def _install_staged_dist(self, stage_dist: pathlib.Path) -> None:
        desktop = self._repo_root / "desktop"
        dist = desktop / "dist"
        suf = f"{os.getpid()}.{threading.get_ident()}"
        bak, tmp_in = desktop / f".dist.bak.{suf}", desktop / f".dist.in.{suf}"
        for d in (bak, tmp_in):
            shutil.rmtree(d, ignore_errors=True)
        try:
            dist.rename(bak)
            try:
                stage_dist.rename(dist)
            except OSError:
                shutil.copytree(stage_dist, tmp_in)
                tmp_in.rename(dist)
            shutil.rmtree(bak, ignore_errors=True)
        except BaseException as exc:
            shutil.rmtree(tmp_in, ignore_errors=True)
            if not dist.exists() and bak.exists():
                with contextlib.suppress(OSError):
                    bak.rename(dist)
            shutil.rmtree(bak, ignore_errors=True)
            raise _UpdateError("desktop_build_failed", "前端产物切换失败。") from exc

    def _check_channel_unmodified(self) -> None:
        with self._lock:
            ctx = self._apply_ctx
            if ctx is not None and (self._config_gen != ctx[0] or self._snapshot.channel != ctx[1]):
                raise _ChannelSwitchedError()

    def _heal_pending_dist(self, head: str) -> BuildInfo:
        if self._validate_clean_main_repo() != head:
            raise _UpdateError("fast_forward_failed", "更新期间本地提交已变化，已取消修复。")
        if self._is_busy():
            raise UpdateBusyError(self.snapshot())
        self._check_channel_unmodified()
        _probe_dir_writable(self._repo_root / "desktop")
        stage_root, stage_dist = self._stage_desktop_dist(head)
        try:
            if self._is_busy():
                raise UpdateBusyError(self.snapshot())
            if self._validate_clean_main_repo() != head:
                raise _UpdateError("fast_forward_failed", "更新期间本地提交已变化，已取消修复。")
            self._check_channel_unmodified()
            self._install_staged_dist(stage_dist)
            self._set_pending_dist(None)
        finally:
            shutil.rmtree(stage_root, ignore_errors=True)
        return resolve_build_info(self._repo_root)

    def _execute_git_ff_sync(self, fetch_ref: str, expected_commit: str | None) -> BuildInfo | None:
        prev_head = self._validate_clean_main_repo()
        fetch = _git(self._repo_root, "fetch", "--no-tags", "origin", fetch_ref, timeout=60.0)
        fetched = (
            _git_out(self._repo_root, "rev-parse", "FETCH_HEAD^{commit}")
            if fetch and fetch[0] == 0
            else None
        )
        if not fetched or not _SHA_RE.fullmatch(fetched):
            raise _UpdateError("git_fetch_failed", "拉取远端更新失败。")
        if expected_commit and not fetched.lower().startswith(expected_commit.lower()):
            raise _UpdateError("target_commit_mismatch", "远端提交与检查结果不一致。")
        self._check_channel_unmodified()
        has_dist = (self._repo_root / "desktop" / "dist").is_dir()
        with self._lock:
            pending = self._pending_dist_commit
        if fetched == prev_head or self._is_ancestor(fetched):
            if pending and has_dist:
                return self._heal_pending_dist(prev_head)
            return None
        fwd = _git(self._repo_root, "merge-base", "--is-ancestor", prev_head, fetched, timeout=5.0)
        if fwd is None or fwd[0] != 0:
            raise _UpdateError("fast_forward_failed", "无法快进合并，请手动同步。")
        diff_out = ""
        if has_dist:
            span = f"{prev_head}..{fetched}"
            diff_out = (
                _git_out(self._repo_root, "diff", "--name-only", span, "--", "desktop/") or ""
            )
        needs_dist = has_dist and (
            bool(pending) or any(_is_desktop_web_source(p) for p in diff_out.splitlines())
        )
        cnt = _git_out(self._repo_root, "rev-list", "--count", fetched)
        raw_dt = _git_out(self._repo_root, "show", "-s", "--format=%cI", fetched)
        rel = format_iso_utc(parse_iso_utc(raw_dt))
        stage_root: pathlib.Path | None = None
        stage_dist: pathlib.Path | None = None
        try:
            if needs_dist:
                _probe_dir_writable(self._repo_root / "desktop")
                stage_root, stage_dist = self._stage_desktop_dist(fetched)
            if self._is_busy():
                raise UpdateBusyError(self.snapshot())
            if self._validate_clean_main_repo() != prev_head:
                raise _UpdateError("fast_forward_failed", "更新期间本地提交已变化，已取消合并。")
            self._check_channel_unmodified()
            if stage_dist is not None:
                _probe_dir_writable(self._repo_root / "desktop")
                self._set_pending_dist(fetched)
            merge = _git(self._repo_root, "merge", "--ff-only", fetched, timeout=15.0)
            if merge is None or merge[0] != 0:
                if stage_dist is not None and not pending:
                    self._set_pending_dist(None)
                raise _UpdateError("fast_forward_failed", "无法快进合并，请手动同步。")
            new_head = _read_git_head(self._repo_root)
            if not new_head or new_head == prev_head:
                if stage_dist is not None and not pending:
                    self._set_pending_dist(None)
                if pending and has_dist:
                    return self._heal_pending_dist(prev_head)
                return None
            if stage_dist is not None:
                self._install_staged_dist(stage_dist)
                self._set_pending_dist(None)
        finally:
            if stage_root is not None:
                shutil.rmtree(stage_root, ignore_errors=True)
        if cnt and cnt.isdigit():
            return BuildInfo(f"0.1.{int(cnt)}", new_head[:8].lower(), rel, "git")
        return resolve_build_info(self._repo_root)

    async def _resolve_target(self, target_ref: str | None) -> tuple[str | None, str | None]:
        if target_ref is not None:
            ref = target_ref.strip()
            ok = _REF_RE.fullmatch(ref) and ".." not in ref and "//" not in ref
            if not (ok and not ref.endswith("/")):
                raise _UpdateError("invalid_target_ref", "无效的更新目标引用。")
            return ref, None
        with self._lock:
            checked, cur = self._target, self._snapshot
        if checked and checked[0] == cur.channel:
            return checked[1], checked[2]
        old_t = (cur.latest_tag, cur.latest_version, cur.latest_commit)
        shown = old_t if cur.state == "update_available" and any(old_t) else None
        if cur.channel == "release" or self._api_url != DEFAULT_UPDATE_API_URL or shown is not None:
            fresh = await self._check_once()
            with self._lock:
                checked = self._target
            if not fresh.update_available or checked is None:
                return None, None
            new_t = (fresh.latest_tag, fresh.latest_version, fresh.latest_commit)
            if shown is not None and new_t != shown:
                lbl = fresh.latest_tag or fresh.latest_version or fresh.latest_commit or "新版本"
                self._patch(persist=True, message=f"远端版本已更新为 {lbl}，请确认后再次点击更新。")
                return None, None
            return checked[1], checked[2]
        return "refs/heads/main", None

    def _finish_applied(
        self, info: BuildInfo, fetch_ref: str, exp: str | None
    ) -> UpdateStatusSnapshot:
        tag = fetch_ref.removeprefix("refs/tags/") if fetch_ref.startswith("refs/tags/") else None
        valid_tag = tag if tag and _TAG_RE.fullmatch(tag) and ".." not in tag else None
        ver = normalize_version(info.version) or info.commit
        return self._patch(
            persist=True,
            state="restart_required",
            latest_version=info.version,
            latest_tag=valid_tag,
            latest_commit=info.commit or (exp[:8] if exp else None),
            latest_released_at=info.released_at or self.snapshot().latest_released_at,
            update_available=False,
            restart_required=True,
            busy_deferred=False,
            last_updated_at=format_iso_utc(self._now_fn()),
            message=f"已更新至 v{ver}，请重启 MySky 生效",
            error="",
        )

    def _raise_busy(self, fallback_state: UpdateState | None = None) -> NoReturn:
        st = fallback_state if fallback_state is not None else self.snapshot().state
        snap = self._patch(persist=True, state=st, busy_deferred=True, message=_MSG_BUSY, error="")
        raise UpdateBusyError(snap)

    def _run_apply_worker(
        self,
        cur: UpdateStatusSnapshot,
        fetch_ref: str,
        exp: str | None,
        worker_state: list[bool] | None = None,
        heal_commit: str | None = None,
    ) -> tuple[str, UpdateStatusSnapshot]:
        if worker_state is not None:
            with self._lock:
                if worker_state[1]:
                    return "snap", self._snapshot
                worker_state[0] = True
        prev_head = _read_git_head(self._repo_root)
        try:
            new_info = (
                self._heal_pending_dist(heal_commit)
                if heal_commit is not None
                else self._execute_git_ff_sync(fetch_ref, exp)
            )
            if new_info is None:
                kw: dict[str, Any] = {
                    "state": "up_to_date",
                    "update_available": False,
                    "restart_required": False,
                    "busy_deferred": False,
                    "message": "当前已是最新版本",
                    "error": "",
                }
                return "snap", self._patch(persist=True, **kw)
            return "snap", self._finish_applied(new_info, fetch_ref, exp)
        except _ChannelSwitchedError:
            return "snap", self._channel_aborted()
        except UpdateBusyError:
            snap = self._patch(
                persist=True, state=cur.state, busy_deferred=True, message=_MSG_BUSY, error=""
            )
            return "busy", snap
        except _UpdateError as exc:
            if exc.code == "target_commit_mismatch":
                with self._lock:
                    self._target = None
            return "snap", self._fail_exc(exc)
        except Exception as exc:
            cur_head = _read_git_head(self._repo_root)
            with self._lock:
                has_pending = bool(self._pending_dist_commit)
            if not has_pending and prev_head and cur_head and cur_head != prev_head:
                info = resolve_build_info(self._repo_root)
                return "snap", self._finish_applied(info, fetch_ref, exp)
            err_kw: dict[str, Any] = {"update_available": True} if has_pending else {}
            return "snap", self._fail(
                "apply_failed", f"应用更新失败（{type(exc).__name__}）。", **err_kw
            )
        finally:
            with self._lock:
                self._applying, self._apply_ctx = False, None
                self._repo_lock.release(exclusive=True)

    def _preflight_apply(self, *, check_pending: bool) -> str | None:
        self._validate_clean_main_repo()
        return self._active_pending_dist() if check_pending else None

    async def apply_update(self, *, target_ref: str | None = None) -> UpdateStatusSnapshot:
        """Apply a manual git fast-forward update; raises `UpdateBusyError` if a task is active."""
        busy_kw: dict[str, Any] = {
            "state": "error",
            "restart_required": False,
            "message": "更新正在执行中。",
            "error": "update_in_progress",
        }
        with self._lock:
            if self._applying:
                return replace(self._snapshot, **busy_kw)
        if self._is_busy():
            self._raise_busy()
        async with self._op_lock:
            with self._lock:
                if self._applying:
                    return replace(self._snapshot, **busy_kw)
                cur, start_gen, start_ch = self._snapshot, self._config_gen, self._snapshot.channel
            if self._is_busy():
                self._raise_busy(cur.state)
            if cur.restart_required:
                return cur
            try:
                heal_commit = await asyncio.to_thread(
                    self._preflight_apply, check_pending=target_ref is None
                )
                fetch_ref: str | None
                exp: str | None
                if heal_commit is not None:
                    fetch_ref, exp = (
                        (f"refs/tags/{cur.latest_tag}" if cur.latest_tag else ""),
                        None,
                    )
                else:
                    fetch_ref, exp = await self._resolve_target(target_ref)
                if fetch_ref is None:
                    return self.snapshot()
            except _UpdateError as exc:
                return self._fail_exc(exc)
            except Exception as exc:
                return self._fail("apply_failed", f"应用更新失败（{type(exc).__name__}）。")
            if self._is_busy_cb():
                self._raise_busy()
            reject = ""
            with self._lock:
                if self._config_gen != start_gen or self._snapshot.channel != start_ch:
                    reject = "channel"
                elif self._task_locked:
                    reject = "busy"
                elif not self._repo_lock.acquire(self._repo_lock_paths, exclusive=True):
                    reject = "lock"
                else:
                    self._applying, self._apply_ctx = True, (start_gen, start_ch)
                    cur = self._snapshot
                    upd_kw: dict[str, Any] = {
                        "state": "updating",
                        "can_auto_apply": True,
                        "dirty_working_tree": False,
                        "busy_deferred": False,
                        "message": "正在拉取并应用更新...",
                        "error": "",
                    }
                    self._snapshot = replace(cur, **upd_kw)
            if reject == "channel":
                return self._channel_aborted()
            if reject == "busy":
                self._raise_busy()
            if reject == "lock":
                return self._fail(
                    "update_in_progress", "另一任务或进程正在使用当前仓库，请稍后再试。"
                )
            # Worker thread owns lock release once started; if cancelled while still queued
            # before worker starts, release locks & restore snapshot atomically here.
            worker_state = [False, False]
            try:
                kind, snap = await asyncio.to_thread(
                    self._run_apply_worker, cur, fetch_ref, exp, worker_state, heal_commit
                )
            except BaseException:
                with self._lock:
                    worker_state[1] = True
                    if not worker_state[0]:
                        self._applying, self._apply_ctx = False, None
                        self._repo_lock.release(exclusive=True)
                        if self._snapshot.state == "updating":
                            self._snapshot = replace(
                                self._snapshot,
                                state=cur.state,
                                message=cur.message,
                                error=cur.error,
                            )
                raise
            if kind == "busy":
                raise UpdateBusyError(snap)
            return snap

    def start_background(self) -> None:
        if self._closed or (self._bg_task is not None and not self._bg_task.done()):
            return
        with contextlib.suppress(RuntimeError):
            self._wake = asyncio.Event()
            self._bg_task = asyncio.get_running_loop().create_task(self._background_loop())

    async def _background_loop(self) -> None:
        wake = self._wake or asyncio.Event()
        self._wake, first = wake, True
        while not self._closed:
            snap = self.snapshot()
            disabled = not snap.auto_update_enabled or snap.auto_update_interval_hours <= 0
            if disabled or snap.restart_required:
                if snap.next_check_at is not None and disabled:
                    self._patch(next_check_at=None)
                wake.clear()
                await wake.wait()
                continue
            now, iv_s = self._now_fn(), float(snap.auto_update_interval_hours) * 3600.0
            last_dt = parse_iso_utc(snap.last_checked_at)
            rem = max(0.0, iv_s - max(0.0, (now - last_dt).total_seconds())) if last_dt else 0.0
            delay_s, first = (max(self._startup_delay_s, rem) if first else iv_s), False
            self._patch(next_check_at=format_iso_utc(now + timedelta(seconds=delay_s)))
            wake.clear()
            try:
                await asyncio.wait_for(wake.wait(), timeout=delay_s)
                first = True
                continue
            except (asyncio.TimeoutError, TimeoutError):
                pass
            cur = self.snapshot()
            if not self._closed and cur.auto_update_enabled and cur.auto_update_interval_hours > 0:
                with contextlib.suppress(Exception):
                    await self.check_for_updates(auto_apply=False)

    async def stop_background(self) -> None:
        self._closed = True
        if self._wake is not None:
            self._wake.set()
        task, self._bg_task = self._bg_task, None
        if task is not None and not task.done():
            task.cancel()
            with contextlib.suppress(BaseException):
                await task
