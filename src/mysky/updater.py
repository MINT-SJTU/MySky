"""Build metadata resolution, GitHub release/main checking, and manual git ff-only updater."""

from __future__ import annotations

import asyncio
import contextlib
import json
import os
import pathlib
import re
import subprocess
import threading
from collections.abc import Callable
from dataclasses import asdict, dataclass, replace
from datetime import datetime, timedelta, timezone
from typing import Any, Literal, cast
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
_MAX_NOTES, _MAX_HTTP_BYTES = 4000, 512 * 1024
_MSG_BUSY = "当前有任务正在运行，请停止后再更新。"
_NONE_KEYS = ("latest_version", "latest_tag", "latest_commit", "latest_released_at", "release_url")


def _remote(msg: str = "", avail: bool = False, **kw: Any) -> dict[str, Any]:
    d: dict[str, Any] = {**dict.fromkeys(_NONE_KEYS), "state": "idle", "release_notes": ""}
    d.update(update_available=avail, busy_deferred=False, message=msg, error="", **kw)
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


def _git(root: pathlib.Path, *args: str, timeout: float = 10.0) -> tuple[int, str] | None:
    env = {k: v for k, v in os.environ.items() if not k.startswith("MYSKY_")}
    env["GIT_TERMINAL_PROMPT"] = "0"
    with contextlib.suppress(OSError, subprocess.TimeoutExpired):
        p = subprocess.run(
            ["git", "-C", str(root), *args],
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=timeout,
            env=env,
            check=False,
        )
        return p.returncode, p.stdout.strip()
    return None


def _git_out(root: pathlib.Path, *args: str, timeout: float = 5.0) -> str | None:
    res = _git(root, *args, timeout=timeout)
    return res[1] if res is not None and res[0] == 0 else None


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
        cnt, sha = (
            _git_out(root, "rev-list", "--count", "HEAD"),
            _git_out(root, "rev-parse", "HEAD"),
        )
        if cnt and cnt.isdigit() and sha and _SHA_RE.fullmatch(sha):
            rel = format_iso_utc(
                parse_iso_utc(_git_out(root, "show", "-s", "--format=%cI", "HEAD"))
            )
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
        self._is_busy_cb = is_busy or (lambda: False)
        self._now_fn = now_fn or (lambda: datetime.now(timezone.utc))
        self._build_info = build_info or resolve_build_info(self._repo_root)
        self._lock, self._op_lock = threading.Lock(), asyncio.Lock()
        self._target: tuple[UpdateChannel, str, str | None] | None = None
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
            self._task_locked = True
            return True

    def release_task_lock(self) -> None:
        with self._lock:
            self._task_locked = False

    def notify_hub_idle(self) -> None:
        """No-op compatibility hook; updates apply only on explicit user action."""

    def _is_busy(self) -> bool:
        with self._lock:
            if self._task_locked:
                return True
        return bool(self._is_busy_cb())

    def _next_check(self, ref_time: datetime | None, en: bool, iv: int) -> str | None:
        return (
            format_iso_utc(ref_time + timedelta(hours=iv)) if en and iv > 0 and ref_time else None
        )

    def _patch(self, *, persist: bool = False, **kw: Any) -> UpdateStatusSnapshot:
        with self._lock:
            snap = replace(self._snapshot, **kw)
            self._snapshot = snap
        if persist and self._state_path is not None:
            with contextlib.suppress(OSError):
                _write_json_atomic(self._state_path, snap.to_dict())
        return snap

    def _fail(self, code: str, msg: str, **kw: Any) -> UpdateStatusSnapshot:
        kw.update(state="error", restart_required=False, busy_deferred=False, message=msg)
        return self._patch(persist=True, error=code, **kw)

    def _load_state(self) -> None:
        if not self._state_path or not self._state_path.is_file():
            return
        with contextlib.suppress(OSError, ValueError):
            raw = json.loads(self._state_path.read_text(encoding="utf-8"))
            cur = self._snapshot
            if (
                not isinstance(raw, dict)
                or raw.get("repo") != self._repo
                or raw.get("channel") != cur.channel
            ):
                return
            ver = normalize_version(raw.get("latest_version")) or None
            rc, rt, rs = raw.get("latest_commit"), raw.get("latest_tag"), raw.get("state")
            commit = rc.strip()[:8].lower() if isinstance(rc, str) and rc.strip() else None
            st: UpdateState = (
                cast(UpdateState, rs) if isinstance(rs, str) and rs in _STATES else "idle"
            )
            req, avail = bool(raw.get("restart_required")), bool(raw.get("update_available"))
            cur_c = self._build_info.commit.lower()
            cmp = compare_versions(self._build_info.version, ver) if ver else None
            done = bool(cur_c and commit == cur_c) or bool(
                cmp is not None and cmp >= 0 and not (cur_c and commit)
            )
            if req and done:
                st, req, avail = "up_to_date", False, False
            elif req:
                st, avail = "restart_required", False
            elif st in {"checking", "updating"}:
                st = "update_available" if avail else "idle"
            chk = parse_iso_utc(raw.get("last_checked_at"))
            self._patch(
                state=st,
                latest_version=ver,
                latest_commit=commit,
                update_available=avail,
                latest_tag=rt.strip() if isinstance(rt, str) and _TAG_RE.fullmatch(rt) else None,
                release_url=_sanitize_url(raw.get("release_url")),
                restart_required=req,
                last_checked_at=format_iso_utc(chk),
                next_check_at=self._next_check(
                    chk, cur.auto_update_enabled, cur.auto_update_interval_hours
                ),
                last_updated_at=format_iso_utc(parse_iso_utc(raw.get("last_updated_at"))),
            )

    def configure(
        self, *, enabled: bool, interval_hours: int, channel: UpdateChannel
    ) -> UpdateStatusSnapshot:
        if (
            isinstance(interval_hours, bool)
            or interval_hours not in ALLOWED_AUTO_UPDATE_INTERVAL_HOURS
        ):
            raise ValueError("auto_update_interval_hours must be one of 0, 6, 12, 24")
        if channel not in ("release", "main"):
            raise ValueError("auto_update_channel must be 'release' or 'main'")
        with self._lock:
            cur = self._snapshot
            changed = channel != cur.channel
            if changed:
                self._target = None
            persist = changed and not cur.restart_required and not self._applying
            en, iv = bool(enabled), int(interval_hours)
            kw: dict[str, Any] = _remote() if persist else {"busy_deferred": False}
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
        st = (
            _git(self._repo_root, "status", "--porcelain", "--untracked-files=normal")
            if inside == "true"
            else None
        )
        if st is None or st[0] != 0:
            return False, False, None
        return (
            True,
            bool(st[1]),
            _git_out(self._repo_root, "symbolic-ref", "--short", "-q", "HEAD") or None,
        )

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
                        raise _UpdateError(
                            f"http_{resp.status_code}", f"检查更新失败：HTTP {resp.status_code}。"
                        )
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
            data = await self._http_get_dict(
                f"/repos/{repo}/branches/main"
            ) or await self._http_get_dict(f"/repos/{repo}/commits/main")
            if data is None:
                raise _UpdateError("http_404", "检查更新失败：HTTP 404。")
            outer = data.get("commit")
            env: dict[str, Any] = (
                outer if not isinstance(data.get("sha"), str) and isinstance(outer, dict) else data
            )
            sha = str(env.get("sha") or "").strip().lower()
            if not _SHA_RE.fullmatch(sha):
                raise _UpdateError("invalid_commit_payload", "提交哈希无效。")
            raw_c = env.get("commit")
            cobj: dict[str, Any] = raw_c if isinstance(raw_c, dict) else {}
            cm_raw, au_raw = cobj.get("committer"), cobj.get("author")
            cm: dict[str, Any] = cm_raw if isinstance(cm_raw, dict) else {}
            au: dict[str, Any] = au_raw if isinstance(au_raw, dict) else {}
            rel = format_iso_utc(parse_iso_utc(cm.get("date") or au.get("date")))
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
            state=st, restart_required=False, can_auto_apply=can_apply, dirty_working_tree=dirty
        )
        fields.update(last_checked_at=format_iso_utc(now), next_check_at=nxt)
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
        slug = _github_slug(_git_out(self._repo_root, "remote", "get-url", "origin") or "")
        if slug is not None and slug.lower() != self._repo.lower():
            raise _UpdateError("origin_repo_mismatch", "origin 仓库不匹配。", can_apply=False)
        prev_head = _git_out(self._repo_root, "rev-parse", "HEAD")
        if not prev_head:
            raise _UpdateError("git_head_unreadable", "无法读取 HEAD。", can_apply=False)
        return prev_head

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
        if fetched == prev_head:
            return None
        if self._is_busy():
            raise UpdateBusyError(self.snapshot())
        self._validate_clean_main_repo()
        merge = _git(self._repo_root, "merge", "--ff-only", fetched, timeout=15.0)
        if merge is None or merge[0] != 0:
            raise _UpdateError("fast_forward_failed", "无法快进合并，请手动同步。")
        return resolve_build_info(self._repo_root)

    async def _resolve_target(self, target_ref: str | None) -> tuple[str | None, str | None]:
        if target_ref is not None:
            ref = target_ref.strip()
            if not (
                _REF_RE.fullmatch(ref)
                and ".." not in ref
                and "//" not in ref
                and not ref.endswith("/")
            ):
                raise _UpdateError("invalid_target_ref", "无效的更新目标引用。")
            return ref, None
        with self._lock:
            checked, channel = self._target, self._snapshot.channel
        if checked and checked[0] == channel:
            return checked[1], checked[2]
        if channel == "release" or self._api_url != DEFAULT_UPDATE_API_URL:
            cur = await self._check_once()
            with self._lock:
                checked = self._target
            return (checked[1], checked[2]) if cur.update_available and checked else (None, None)
        return "refs/heads/main", None

    async def apply_update(self, *, target_ref: str | None = None) -> UpdateStatusSnapshot:
        """Apply a manual git fast-forward update; raises `UpdateBusyError` if a task is active."""
        if self._is_busy():
            raise UpdateBusyError(self.snapshot())
        with self._lock:
            if self._applying:
                return replace(
                    self._snapshot,
                    state="error",
                    message="更新正在执行中。",
                    error="update_in_progress",
                )
        async with self._op_lock:
            cur = self.snapshot()
            if self._is_busy():
                raise UpdateBusyError(cur)
            if cur.restart_required:
                return cur
            try:
                await asyncio.to_thread(self._validate_clean_main_repo)
                fetch_ref, exp = await self._resolve_target(target_ref)
                if fetch_ref is None:
                    return self.snapshot()
                if self._is_busy_cb():
                    raise UpdateBusyError(self.snapshot())
                with self._lock:
                    if self._task_locked:
                        raise UpdateBusyError(self._snapshot)
                    self._applying, cur = True, self._snapshot
                    self._snapshot = replace(
                        cur,
                        state="updating",
                        can_auto_apply=True,
                        dirty_working_tree=False,
                        busy_deferred=False,
                        message="正在拉取并应用更新...",
                        error="",
                    )
                try:
                    new_info = await asyncio.to_thread(self._execute_git_ff_sync, fetch_ref, exp)
                finally:
                    with self._lock:
                        self._applying = False
            except UpdateBusyError:
                st = "update_available" if cur.update_available else "idle"
                raise UpdateBusyError(
                    self._patch(persist=True, state=st, message=_MSG_BUSY, error="")
                ) from None
            except _UpdateError as exc:
                if exc.code == "target_commit_mismatch":
                    with self._lock:
                        self._target = None
                return self._fail(
                    exc.code,
                    exc.user_message,
                    can_auto_apply=exc.can_apply,
                    dirty_working_tree=exc.dirty,
                )
            except asyncio.CancelledError:
                self._patch(state=cur.state, message=cur.message, error=cur.error)
                raise

            if new_info is None:
                return self._patch(
                    persist=True,
                    state="up_to_date",
                    update_available=False,
                    restart_required=False,
                    message="当前已是最新版本",
                    error="",
                )
            tag = (
                fetch_ref.removeprefix("refs/tags/") if fetch_ref.startswith("refs/tags/") else None
            )
            valid_tag = tag if tag and _TAG_RE.fullmatch(tag) and ".." not in tag else None
            ver = normalize_version(new_info.version) or new_info.commit
            rel_at = new_info.released_at or self.snapshot().latest_released_at
            commit = new_info.commit or (exp[:8] if exp else None)
            return self._patch(
                persist=True,
                state="restart_required",
                latest_version=new_info.version,
                latest_tag=valid_tag,
                latest_commit=commit,
                latest_released_at=rel_at,
                update_available=False,
                restart_required=True,
                last_updated_at=format_iso_utc(self._now_fn()),
                message=f"已更新至 v{ver}，请重启 MySky 生效",
                error="",
            )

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
