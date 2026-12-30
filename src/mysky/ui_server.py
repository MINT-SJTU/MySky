"""Local loopback-only UI daemon for the MySky desktop capsule and Preferences window."""

from __future__ import annotations

import asyncio
import collections
import contextlib
import hmac
import json
import logging
import math
import os
import pathlib
import secrets
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Coroutine, Iterable, Iterator
from dataclasses import dataclass, field, replace
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit, urlunsplit

import httpx
from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, BeforeValidator, ConfigDict, Field, field_validator

from . import audio as _audio
from .audio import (
    ASRBackend,
    AudioGatePipeline,
    AudioPipelineMeta,
    AudioStreamSession,
    DownloadFn,
    DownloadSource,
    VoiceModelDownloadCancelled,
    VoiceModelProgressEvent,
    build_audio_gate_pipeline,
    build_local_asr_backend,
)
from .audio import pipeline as _ap
from .client.controller import MySkyController
from .config import (
    ALLOWED_AUTO_UPDATE_INTERVAL_HOURS,
    DEFAULT_LOCAL_ASR_MODEL,
    LOCAL_ASR_MODELS,
    AppSettings,
    AudioSettings,
    DenoiseMode,
    LocalAsrModel,
    SafetySettings,
    UpdateChannel,
    VoiceSensitivity,
    gateway_origin_key,
    parse_gateway_url,
)
from .duplex.v32_stream import v32_control
from .protocol import ActionKind, DesktopAction, ExecutionReceipt, ProtocolError
from .runtime import (
    DesktopRuntime,
    LocalDesktopRuntime,
    MacOSModifierHotkeyMonitor,
    VirtualDesktopRuntime,
    register_macos_main_loop,
)
from .runtime.base import PointerStuck
from .skydive_dsl import SkydiveVerb, parse_skydive_line
from .updater import BuildInfo, UpdateBusyError, UpdateManager

_STDLIB_OS_KILL = os.kill
_fcntl: Any
_msvcrt: Any
try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover
    _fcntl = None
try:
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover
    _msvcrt = None

WorkMode = Literal["continuous", "step"]
VoiceChannel = Literal["local", "off"]
SafetyMode = Literal["supervised", "guide", "autonomous"]
AuthTokenSource = Literal["none", "env", "user", "cleared"]
WsScope = Literal["hud", "audio"]

UI_TOKEN_HEADER = "x-mysky-ui-token"
WS_SUBPROTOCOL = "mysky.ui.v1"
WS_TICKET_PREFIX = "mysky-ticket."
DEFAULT_UI_PORT = 8765
DEFAULT_VOICE_HOTKEY_MAC = "RightOption"
DEFAULT_VOICE_HOTKEY_OTHER = "F5"
_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_DEFAULT_PROTECTED_TITLES: tuple[str, ...] = SafetySettings.protected_titles
_EDITABLE_SETTING_FIELDS = (
    "work_mode",
    "voice_channel",
    "local_asr_model",
    "voice_hotkey_enabled",
    "voice_hotkey",
    "voice_denoise_mode",
    "voice_sensitivity",
    "voice_auto_send",
    "act_while_speaking",
    "voice_tts",
    "safety_mode",
    "protect_sensitive_windows",
    "protect_system_settings",
    "takeover_guard",
    "use_ax_tree",
    "record_session",
    "max_fps",
    "max_steps",
    "protected_titles",
    "auto_update_enabled",
    "auto_update_interval_hours",
    "auto_update_channel",
)
_CSP_POLICY = (
    "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' data:; "
    "connect-src 'self' ws://127.0.0.1:* ws://localhost:*; object-src 'none'; base-uri 'none'; "
    "frame-ancestors 'none'"
)
_LOCAL_ASR_SAFE_PREFIXES = ("未安装", "未找到", "本机", "检测到不兼容", "Qwen3-ASR", "语音设置")
_PROGRESS_FIELDS = (
    "phase",
    "percent",
    "indeterminate",
    "downloaded_bytes",
    "total_bytes",
    "file_index",
    "file_count",
    "current_file",
)
_SETTINGS_CONFLICT_DETAILS: dict[str, str] = {
    "gateway_origin_mismatch": "Gateway origin changed; re-enter token for the new gateway.",
    "gateway_origin_required": "Submitting gateway_auth_token requires gateway_url or expected_gateway_url.",
    "stale_revision": "Settings were updated elsewhere; please review and retry.",
}
_UNBUILT_FRONTEND_HTML = (
    "<!doctype html><html><body><h3>MySky Desktop Frontend Not Built</h3>"
    "<p>Run <code>cd desktop &amp;&amp; npm install &amp;&amp; npm run build:web</code> "
    "to compile the Liquid Glass HUD and Preferences UI.</p></body></html>"
)
_SAFE_ACTION_KEYS = frozenset(
    {
        "action",
        "x",
        "y",
        "end_x",
        "end_y",
        "delta_x",
        "delta_y",
        "keys",
        "duration_ms",
        "replace",
        "risk",
        "enter",
    }
)
_SAFE_TRACE_REASONS = frozenset(
    {
        "skydive_stop",
        "skydive_hangup",
        "skydive_inspect",
        "skydive_confirm_cancel",
        "skydive_pending_speech",
        "duplex_silent_gate",
        "incomplete_speech",
        "unsafe_action",
        "safety_held",
        "confirm_required",
        "confirm_expired",
        "duplicate_frame_digest",
        "unchanged_frame_limit",
        "continuation_limit",
        "window_unverified",
        "planner_error",
    }
)
_SAFE_TRACE_KEYS = frozenset(
    {
        "kind",
        "run_id",
        "step",
        "action_id",
        "model",
        "model_latency_ms",
        "work_mode",
        "window_app",
        "ok",
        "blocked",
        "denied",
        "exec_latency_ms",
        "completed",
        "steps",
        "elapsed_ms",
        "speculative",
        "utterance_id",
    }
)
_END_REASON_EXACT = {
    "cancelled": "cancelled",
    "skydive_hangup": "cancelled",
    "streaming_utterance_discarded": "discarded",
    "max_steps_reached": "max_steps",
    "duplex_silent_no_progress": "no_progress",
    "noop_without_progress": "no_progress",
    "wait_without_progress": "no_progress",
}
_END_REASON_SUBSTR = (
    ("takeover", "takeover"),
    ("protected", "protected_window"),
    ("denied", "denied"),
    ("blocked", "blocked"),
    ("loop guard", "loop_guard"),
)
_CANCELLING_MSG = "正在取消下载并清理临时文件…"
_IDLE_DL_STATE: dict[str, Any] = {
    "state": "idle",
    "asr_model": "",
    "source": "huggingface",
    "phase": "",
    "percent": 0.0,
    "indeterminate": False,
    "downloaded_bytes": 0,
    "total_bytes": 0,
    "file_index": 0,
    "file_count": 0,
    "current_file": "",
    "speed_bps": 0.0,
    "message": "",
    "error": "",
}


def _env_flag(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in {"1", "true", "yes", "on"}


def _clean_id(raw: Any, limit: int = 64) -> str:
    return (
        str(raw).strip()[:limit] if isinstance(raw, str | int) and not isinstance(raw, bool) else ""
    )


def _non_neg_int(raw: Any) -> int | None:
    return raw if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0 else None


def _is_pointer_stuck(rt: Any) -> bool:
    return rt is not None and (
        bool(getattr(rt, "pointer_stuck", False)) or getattr(rt, "held_pointer", None) is not None
    )


def _sync_controller_aws(ctrl: Any, cfg: UiSettings) -> None:
    if hasattr(ctrl, "set_act_while_speaking_enabled"):
        ctrl.set_act_while_speaking_enabled(bool(cfg.act_while_speaking and cfg.voice_auto_send))


def _post_to_loop(loop: asyncio.AbstractEventLoop, coro: Coroutine[Any, Any, Any]) -> None:
    if loop.is_closed():
        coro.close()
        return
    try:
        asyncio.run_coroutine_threadsafe(coro, loop)
    except RuntimeError:
        coro.close()


async def _drain_tasks(tasks: Iterable[asyncio.Task[Any]], *, timeout: float | None = None) -> None:
    pending = [asyncio.shield(t) for t in tasks if not t.done()]
    if not pending:
        return
    coro = asyncio.gather(*pending, return_exceptions=True)
    with contextlib.suppress(BaseException):
        await (coro if timeout is None else asyncio.wait_for(coro, timeout=timeout))


def _chmod(path: pathlib.Path, mode: int) -> None:
    with contextlib.suppress(OSError):
        os.chmod(path, mode)


@contextlib.contextmanager
def _file_lock(lock_path: pathlib.Path, *, open_always: bool = False) -> Iterator[int | None]:
    lock_path.parent.mkdir(parents=True, exist_ok=True)
    _chmod(lock_path.parent, 0o700)
    if not open_always and _fcntl is None and _msvcrt is None:
        yield None
        return
    fd = os.open(str(lock_path), os.O_CREAT | os.O_RDWR, 0o600)
    _chmod(lock_path, 0o600)
    try:
        if _fcntl is not None:
            _fcntl.flock(fd, _fcntl.LOCK_EX)
        elif _msvcrt is not None:
            os.lseek(fd, 0, os.SEEK_SET)
            _msvcrt.locking(fd, _msvcrt.LK_LOCK, 1)
        try:
            yield fd
        finally:
            if _fcntl is not None:
                _fcntl.flock(fd, _fcntl.LOCK_UN)
            elif _msvcrt is not None:
                os.lseek(fd, 0, os.SEEK_SET)
                with contextlib.suppress(OSError):
                    _msvcrt.locking(fd, _msvcrt.LK_UNLCK, 1)
    finally:
        os.close(fd)


def _atomic_write_bytes(target: pathlib.Path, payload: bytes, *, tmp_prefix: str) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    _chmod(target.parent, 0o700)
    fd, tmp_name = tempfile.mkstemp(prefix=tmp_prefix, suffix=".tmp", dir=str(target.parent))
    tmp_path = pathlib.Path(tmp_name)
    try:
        if callable(fchmod_fn := getattr(os, "fchmod", None)):
            with contextlib.suppress(OSError):
                fchmod_fn(fd, 0o600)
        with os.fdopen(fd, "wb") as fh:
            fh.write(payload)
            fh.flush()
            os.fsync(fh.fileno())
        _chmod(tmp_path, 0o600)
        os.replace(tmp_path, target)
        _chmod(target, 0o600)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp_path.unlink(missing_ok=True)
        raise


def default_voice_hotkey(platform: str | None = None) -> str:
    plat = (sys.platform if platform is None else platform).strip().lower()
    return (
        DEFAULT_VOICE_HOTKEY_MAC
        if plat.startswith("darwin") or "mac" in plat
        else DEFAULT_VOICE_HOTKEY_OTHER
    )


DEFAULT_VOICE_HOTKEY = default_voice_hotkey()

_SINGLE_MOD_ALIASES: dict[str, str] = {
    a: c
    for c, al in (
        ("RightOption", ("rightoption", "altright", "optionright", "rightalt")),
        ("LeftOption", ("leftoption", "altleft", "optionleft", "leftalt")),
        ("RightCommand", ("rightcommand", "metaright", "commandright", "cmdright", "rightcmd")),
        ("LeftCommand", ("leftcommand", "metaleft", "commandleft", "cmdleft", "leftcmd")),
        ("RightControl", ("rightcontrol", "controlright", "ctrlright", "rightctrl")),
        ("LeftControl", ("leftcontrol", "controlleft", "ctrlleft", "leftctrl")),
        ("RightShift", ("rightshift", "shiftright")),
        ("LeftShift", ("leftshift", "shiftleft")),
        ("CapsLock", ("capslock",)),
        ("Fn", ("fn", "globe")),
    )
    for a in al
}
_AMBIGUOUS_MODS = frozenset(
    {
        "commandorcontrol",
        "cmdorctrl",
        "command",
        "cmd",
        "control",
        "ctrl",
        "alt",
        "option",
        "opt",
        "super",
        "meta",
        "shift",
        "altgr",
        "altgraph",
        "os",
        "numlock",
        "scrolllock",
    }
)
_NAMED_KEYS: dict[str, str] = {
    **{f"num{d}": f"num{d}" for d in range(10)},
    **{
        k.lower(): k
        for k in (
            "Space",
            "Tab",
            "Return",
            "Backspace",
            "Delete",
            "Insert",
            "Home",
            "End",
            "PageUp",
            "PageDown",
            "Up",
            "Down",
            "Left",
            "Right",
            "PrintScreen",
            "Plus",
            "numdec",
            "numadd",
            "numsub",
            "nummult",
            "numdiv",
            "VolumeUp",
            "VolumeDown",
            "VolumeMute",
            "MediaNextTrack",
            "MediaPreviousTrack",
            "MediaStop",
            "MediaPlayPause",
        )
    },
    "enter": "Return",
}
_HOTKEY_PUNCT = frozenset("`-=[]\\;',./")


def normalize_voice_hotkey(raw: str) -> str:
    if not isinstance(raw, str):
        raise ValueError("voice_hotkey must be a string")
    cleaned = raw.strip()
    if not cleaned:
        return ""
    if len(cleaned) > 64:
        raise ValueError("voice_hotkey is too long")
    if "+" in cleaned:
        raise ValueError(
            "voice_hotkey only supports a single key (combos with '+' are not allowed; use 'Plus' for literal plus)"
        )
    low = cleaned.lower()
    if low in {"escape", "esc"}:
        raise ValueError("Escape is reserved for cancel and emergency stop")
    if low in _AMBIGUOUS_MODS:
        raise ValueError(
            f"Ambiguous modifier key '{cleaned}'; specify a concrete single key such as RightOption or F5"
        )
    if (single_mod := _SINGLE_MOD_ALIASES.get(low)) is not None:
        return single_mod
    if len(cleaned) == 1:
        if "a" <= cleaned <= "z" or "A" <= cleaned <= "Z":
            return cleaned.upper()
        if "0" <= cleaned <= "9" or cleaned in _HOTKEY_PUNCT:
            return cleaned
    if (
        low.startswith("f")
        and (sfx := low[1:]).isascii()
        and sfx.isdigit()
        and not sfx.startswith("0")
        and 1 <= (num := int(sfx)) <= 24
    ):
        return f"F{num}"
    if (named := _NAMED_KEYS.get(low)) is not None:
        return named
    raise ValueError(f"Unsupported key in voice_hotkey: {cleaned}")


def _default_state_dir() -> pathlib.Path:
    env_home = os.environ.get("MYSKY_HOME", "").strip()
    return pathlib.Path(env_home).expanduser() if env_home else pathlib.Path.cwd() / ".mysky"


def _default_dist_dir() -> pathlib.Path:
    env_dist = os.environ.get("MYSKY_UI_DIST", "").strip()
    return (
        pathlib.Path(env_dist).expanduser()
        if env_dist
        else pathlib.Path(__file__).resolve().parents[2] / "desktop" / "dist"
    )


def derive_gateway_http_health(gateway_url: str) -> str:
    is_tls, _, _, normalized = parse_gateway_url(gateway_url)
    parsed = urlsplit(normalized)
    base = parsed.path or ""
    for suffix in ("/ws/session", "/healthz"):
        if base.endswith(suffix):
            base = base[: -len(suffix)]
            break
    return urlunsplit(
        ("https" if is_tls else "http", parsed.netloc, f"{base.rstrip('/')}/healthz", "", "")
    )


def _is_trusted_request(
    *,
    req_scheme: str,
    host_header: str | None,
    origin_header: str | None,
    sec_fetch_site: str | None,
    client_host: str | None,
) -> tuple[bool, str]:
    raw_host = (host_header or "").strip()
    if not raw_host or any(ch.isspace() or ch in "/@\\?" for ch in raw_host):
        return False, "Invalid Host header"
    hp = urlsplit(f"http://{raw_host}")
    try:
        req_host, req_port = (hp.hostname or "").lower(), hp.port
    except ValueError:
        return False, "Invalid Host header"
    if not req_host or hp.username is not None or hp.password is not None:
        return False, "Invalid Host header"
    allowed = _LOOPBACK_HOSTS | ({"testserver"} if client_host == "testclient" else set())
    if req_host not in allowed:
        return False, "Non-loopback Host header rejected"
    if sec_fetch_site and sec_fetch_site.strip().lower() not in {"same-origin", "none"}:
        return False, "Cross-site request rejected"
    exp_scheme = "https" if req_scheme.lower() in {"https", "wss"} else "http"
    if origin_header is not None and (raw_origin := origin_header.strip()):
        if raw_origin.lower() == "null":
            return False, "Null Origin rejected"
        op = urlsplit(raw_origin)
        if (
            op.scheme != exp_scheme
            or not op.hostname
            or op.username is not None
            or op.password is not None
            or op.path not in {"", "/"}
            or op.query
            or op.fragment
        ):
            return False, "Origin scheme or format rejected"
        try:
            origin_port = op.port
        except ValueError:
            return False, "Malformed Origin port rejected"
        origin_host = op.hostname.lower()
        if origin_host not in allowed:
            return False, "Untrusted Origin rejected"
        def_port = 443 if exp_scheme == "https" else 80
        if origin_host != req_host or (origin_port or def_port) != (req_port or def_port):
            return False, "Cross-origin request rejected"
    return True, "ok"


def _token_matches(expected: str, supplied: str | None) -> bool:
    return bool(expected and supplied) and hmac.compare_digest(supplied or "", expected)


def _clamp_video_stream_fps(raw: Any) -> float:
    if isinstance(raw, bool) or raw is None:
        return 0.0
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.0
    return min(4.0, val) if math.isfinite(val) and val > 0.0 else 0.0


def _is_safe_chinese_err(raw: str, extra: tuple[str, ...] = ()) -> bool:
    return bool(
        raw
        and raw.startswith(_LOCAL_ASR_SAFE_PREFIXES + extra)
        and "/" not in raw.replace("~/.cache/mysky/models/", "")
        and "\\" not in raw
        and "<" not in raw
        and ">" not in raw
    )


def _sanitize_local_asr_error(exc: Exception) -> str:
    raw = str(exc).strip()
    return raw if _is_safe_chinese_err(raw) else f"本机语音识别未就绪（{type(exc).__name__}）"


def _sanitize_error_detail(exc: Exception) -> str:
    if isinstance(exc, httpx.TimeoutException):
        return "gateway probe timed out"
    if isinstance(exc, httpx.ConnectError):
        return "gateway connection refused or unreachable"
    if isinstance(exc, httpx.HTTPError):
        return f"gateway HTTP error ({type(exc).__name__})"
    return f"probe failed ({type(exc).__name__})"


class _WsTicketStore:
    def __init__(self, ttl_s: float = 15.0, max_active: int = 64) -> None:
        self._ttl_s, self._max_active, self._lock = ttl_s, max_active, threading.Lock()
        self._tickets: dict[str, tuple[WsScope, float]] = {}

    def _prune_locked(self, now: float) -> None:
        for tok in [t for t, (_, exp) in self._tickets.items() if exp <= now]:
            self._tickets.pop(tok, None)

    def issue(self, scope: WsScope) -> tuple[str, int]:
        now, ticket = time.monotonic(), secrets.token_urlsafe(24)
        with self._lock:
            self._prune_locked(now)
            while len(self._tickets) >= self._max_active:
                self._tickets.pop(next(iter(self._tickets)), None)
            self._tickets[ticket] = (scope, now + self._ttl_s)
        return ticket, int(self._ttl_s)

    def consume(self, ticket: str | None, scope: WsScope) -> bool:
        if not ticket:
            return False
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            rec = self._tickets.pop(ticket, None)
        return rec is not None and rec[0] == scope and rec[1] > now


def _val_strict_bool(v: Any) -> bool:
    if not isinstance(v, bool):
        raise ValueError("value must be a boolean")
    return v


def _val_update_interval(v: Any) -> int:
    if isinstance(v, bool) or not isinstance(v, int) or v not in ALLOWED_AUTO_UPDATE_INTERVAL_HOURS:
        raise ValueError("auto_update_interval_hours must be one of 0, 6, 12, 24")
    return v


def _opt_validator(fn: Callable[[Any], Any]) -> Callable[[Any], Any]:
    return lambda v: None if v is None else fn(v)


def _val_window_ids(v: Any) -> list[int]:
    if v is None:
        return []
    if not isinstance(v, list):
        raise ValueError("window_ids must be a list of integers")
    out: list[int] = []
    for item in v:
        if isinstance(item, bool) or not isinstance(item, int) or not (1 <= item <= 0xFFFFFFFF):
            raise ValueError("window_ids must contain positive 32-bit integers")
        if item not in out:
            out.append(item)
    return out


def _val_owner_pid(v: Any) -> int | None:
    if v is not None and (
        isinstance(v, bool) or not isinstance(v, int) or not (1 <= v <= 0x7FFFFFFF)
    ):
        raise ValueError("owner_pid must be a positive 32-bit integer")
    return v


_StrictBool = Annotated[bool, BeforeValidator(_val_strict_bool)]
_OptStrictBool = Annotated[bool | None, BeforeValidator(_opt_validator(_val_strict_bool))]
_VoiceHotkey = Annotated[str, BeforeValidator(normalize_voice_hotkey)]
_OptVoiceHotkey = Annotated[str | None, BeforeValidator(_opt_validator(normalize_voice_hotkey))]
_UpdateInterval = Annotated[int, BeforeValidator(_val_update_interval)]
_OptUpdateInterval = Annotated[int | None, BeforeValidator(_opt_validator(_val_update_interval))]


class UiSettings(BaseModel):
    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    work_mode: WorkMode = "continuous"
    voice_channel: VoiceChannel = "local"
    local_asr_model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL
    voice_hotkey_enabled: _StrictBool = True
    voice_hotkey: _VoiceHotkey = Field(default_factory=default_voice_hotkey)
    voice_denoise_mode: DenoiseMode = "balanced"
    voice_sensitivity: VoiceSensitivity = "balanced"
    voice_auto_send: bool = True
    act_while_speaking: bool = True
    voice_tts: bool = False
    safety_mode: SafetyMode = "supervised"
    protect_sensitive_windows: bool = True
    protect_system_settings: bool = True
    takeover_guard: bool = False
    use_ax_tree: bool = False
    record_session: bool = False
    gateway_url: str = "ws://127.0.0.1:8000/ws/session"
    gateway_auth_token: str = ""
    auth_token_source: AuthTokenSource = "none"
    max_fps: float = Field(default=4.0, ge=0.5, le=15.0)
    max_steps: int = Field(default=SafetySettings.max_steps, ge=1, le=100)
    protected_titles: list[str] = Field(default_factory=lambda: list(_DEFAULT_PROTECTED_TITLES))
    auto_update_enabled: bool = True
    auto_update_interval_hours: _UpdateInterval = 24
    auto_update_channel: UpdateChannel = "release"
    revision: int = Field(default=1, ge=1)

    @field_validator("gateway_url")
    @classmethod
    def _validate_gateway_url(cls, value: str) -> str:
        return parse_gateway_url(value)[3]

    @field_validator("protected_titles")
    @classmethod
    def _normalize_protected_titles(cls, value: list[str]) -> list[str]:
        return [s for item in value if (s := str(item).strip().lower())] or list(
            _DEFAULT_PROTECTED_TITLES
        )

    @classmethod
    def from_app_settings(cls, cfg: AppSettings) -> UiSettings:
        a, s, g, u = cfg.audio, cfg.safety, cfg.gateway, cfg.update
        token = g.auth_token.strip()
        ch: VoiceChannel = (
            "off" if os.environ.get("MYSKY_VOICE_CHANNEL", "").strip().lower() == "off" else "local"
        )
        return cls(
            voice_channel=ch,
            local_asr_model=_audio.coerce_local_asr_model(
                a.local_asr_model, DEFAULT_LOCAL_ASR_MODEL
            ),
            voice_denoise_mode=a.denoise_mode,
            voice_sensitivity=a.voice_sensitivity,
            act_while_speaking=a.act_while_speaking,
            safety_mode=s.mode,
            protect_sensitive_windows=s.protect_sensitive_windows,
            protect_system_settings=s.protect_system_settings,
            takeover_guard=s.takeover_mouse_threshold_px > 0,
            use_ax_tree=cfg.ax_tree.enabled,
            gateway_url=cfg.gateway_url,
            gateway_auth_token=token,
            auth_token_source="env" if token else "none",
            max_fps=min(15.0, max(0.5, g.max_fps)),
            max_steps=min(100, max(1, s.max_steps)),
            protected_titles=list(s.protected_titles),
            auto_update_enabled=u.enabled,
            auto_update_interval_hours=u.interval_hours,
            auto_update_channel=u.channel,
        )

    def public_dict(self) -> dict[str, Any]:
        return {
            **self.model_dump(exclude={"gateway_auth_token", "auth_token_source"}),
            "has_auth_token": bool(self.gateway_auth_token),
        }

    def disk_dict(self) -> dict[str, Any]:
        data = self.model_dump(exclude={"gateway_auth_token", "auth_token_source"})
        data["auth_token_cleared"] = self.auth_token_source == "cleared"
        if self.auth_token_source == "user" and self.gateway_auth_token:
            data["gateway_auth_token"] = self.gateway_auth_token
        return data

    def to_app_settings(self, base: AppSettings) -> AppSettings:
        px = (base.safety.takeover_mouse_threshold_px or 40) if self.takeover_guard else 0
        return replace(
            base,
            gateway=replace(base.gateway, auth_token=self.gateway_auth_token, max_fps=self.max_fps),
            audio=replace(
                base.audio,
                local_asr_model=self.local_asr_model,
                denoise_mode=self.voice_denoise_mode,
                voice_sensitivity=self.voice_sensitivity,
            ),
            safety=replace(
                base.safety,
                mode=self.safety_mode,
                protect_sensitive_windows=self.protect_sensitive_windows,
                protect_system_settings=self.protect_system_settings,
                protected_titles=tuple(self.protected_titles),
                takeover_mouse_threshold_px=px,
                max_steps=self.max_steps,
            ),
            ax_tree=replace(base.ax_tree, enabled=self.use_ax_tree),
            gateway_url=self.gateway_url,
            update=replace(
                base.update,
                enabled=self.auto_update_enabled,
                interval_hours=self.auto_update_interval_hours,
                channel=self.auto_update_channel,
            ),
        )


class UiSettingsPatch(BaseModel):
    expected_revision: int | None = None
    expected_gateway_url: str | None = None
    work_mode: WorkMode | None = None
    voice_channel: VoiceChannel | None = None
    local_asr_model: LocalAsrModel | None = None
    voice_hotkey_enabled: _OptStrictBool = None
    voice_hotkey: _OptVoiceHotkey = None
    voice_denoise_mode: DenoiseMode | None = None
    voice_sensitivity: VoiceSensitivity | None = None
    voice_auto_send: bool | None = None
    act_while_speaking: bool | None = None
    voice_tts: bool | None = None
    safety_mode: SafetyMode | None = None
    protect_sensitive_windows: bool | None = None
    protect_system_settings: bool | None = None
    takeover_guard: bool | None = None
    use_ax_tree: bool | None = None
    record_session: bool | None = None
    gateway_url: str | None = None
    gateway_auth_token: str | None = None
    clear_auth_token: bool = False
    max_fps: float | None = Field(default=None, ge=0.5, le=15.0)
    max_steps: int | None = Field(default=None, ge=1, le=100)
    protected_titles: list[str] | None = None
    auto_update_enabled: bool | None = None
    auto_update_interval_hours: _OptUpdateInterval = None
    auto_update_channel: UpdateChannel | None = None


class _StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class UpdateCheckRequest(_StrictModel):
    auto_apply: bool = False


class GatewayProbeRequest(BaseModel):
    gateway_url: str | None = None
    gateway_auth_token: str | None = None


class WsTicketRequest(BaseModel):
    scope: WsScope


class CaptureExclusionsRequest(_StrictModel):
    window_ids: Annotated[list[int], BeforeValidator(_val_window_ids)] = Field(
        default_factory=list, max_length=32
    )
    owner_pid: Annotated[int | None, BeforeValidator(_val_owner_pid)] = None


class VoiceHotkeyCaptureRequest(_StrictModel):
    suspended: _StrictBool


class VoiceModelDownloadRequest(_StrictModel):
    asr_model: str
    source: str = "huggingface"


class VoiceModelBusyError(RuntimeError):
    pass


class VoiceModelInUseError(RuntimeError):
    pass


def _sanitize_voice_model_download_error(exc: Exception) -> str:
    if isinstance(exc, httpx.TimeoutException):
        return "下载超时，请检查网络连接或切换国内镜像源后重试。"
    if isinstance(exc, httpx.ConnectError):
        return "无法连接到下载源，请检查网络或切换 Hugging Face / ModelScope 源。"
    if isinstance(exc, httpx.HTTPStatusError):
        return f"下载源返回 HTTP {exc.response.status_code}，请稍后重试或切换下载源。"
    if isinstance(exc, httpx.HTTPError):
        return f"模型下载网络异常（{type(exc).__name__}），请稍后重试。"
    if isinstance(exc, BlockingIOError):
        return "另一个安装或清理操作正在占用模型目录，请稍后再试。"
    if isinstance(exc, PermissionError):
        return "本地模型目录无写入权限，请检查目录权限后重试。"
    if isinstance(exc, FileNotFoundError):
        return "本地模型文件缺失或已被移除，请重试下载。"
    return f"模型下载失败（{type(exc).__name__}），请稍后重试。"


class VoiceModelDownloadManager:
    def __init__(
        self,
        *,
        models_dir_getter: Callable[[], str],
        download_fn: DownloadFn | None = None,
        on_completed: Callable[[LocalAsrModel], None] | None = None,
        on_active_changed: Callable[[], None] | None = None,
    ) -> None:
        self._models_dir_getter, self._download_fn = models_dir_getter, download_fn
        self._on_completed, self._on_active_changed = on_completed, on_active_changed
        self._lock, self._state, self._closed = threading.Lock(), dict(_IDLE_DL_STATE), False
        self._thread: threading.Thread | None = None
        self._cancel_event: threading.Event | None = None
        self._active_model: LocalAsrModel | None = None
        self._speed_samples: collections.deque[tuple[float, int]] = collections.deque(maxlen=24)
        self._speed_key: tuple[int, str] | None = None
        self._last_speed_bytes = 0

    def _alive_locked(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def _notify_active(self) -> None:
        if self._on_active_changed is not None:
            with contextlib.suppress(Exception):
                self._on_active_changed()

    def is_active(self) -> bool:
        with self._lock:
            return self._alive_locked()

    def active_model(self) -> LocalAsrModel | None:
        with self._lock:
            return self._active_model if self._alive_locked() else None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def _reset_speed_locked(self) -> None:
        self._speed_samples.clear()
        self._speed_key, self._last_speed_bytes = None, 0

    def _compute_speed_locked(self, now: float, dl: int, key: tuple[int, str]) -> float:
        if key != self._speed_key or dl < self._last_speed_bytes:
            self._speed_samples.clear()
            self._speed_samples.append((now, dl))
            self._speed_key, self._last_speed_bytes = key, dl
            return 0.0
        self._last_speed_bytes = dl
        self._speed_samples.append((now, dl))
        while len(self._speed_samples) > 2 and (now - self._speed_samples[0][0]) > 2.5:
            self._speed_samples.popleft()
        dt, db = now - self._speed_samples[0][0], dl - self._speed_samples[0][1]
        return round(db / dt, 1) if dt >= 0.05 and db > 0 else 0.0

    def _finish_locked(self, cancel_event: threading.Event, **updates: Any) -> None:
        if self._cancel_event is not cancel_event:
            return
        self._reset_speed_locked()
        self._state.update({"phase": "", "speed_bps": 0.0, **updates})
        self._active_model = self._cancel_event = self._thread = None

    def start(self, asr_model: str, source: str = "huggingface") -> dict[str, Any]:
        if asr_model not in LOCAL_ASR_MODELS:
            raise ValueError(f"不支持的语音模型：{asr_model}")
        if source not in ("huggingface", "modelscope"):
            raise ValueError(f"不支持的下载源：{source}")
        typed_model: LocalAsrModel = asr_model
        typed_source: DownloadSource = "huggingface" if source == "huggingface" else "modelscope"
        models_dir = self._models_dir_getter()
        models = _audio.inspect_local_voice_models(models_dir)["models"]
        info = next((m for m in models if m["id"] == typed_model), None)
        if info is None or not info.get("installable", False):
            hint = (info or {}).get("install_hint") or "当前平台不支持安装该语音模型"
            raise ValueError(str(hint))
        with self._lock:
            if self._closed:
                raise RuntimeError("服务正在关闭，无法启动模型下载")
            if self._alive_locked():
                raise VoiceModelBusyError("已有语音模型正在下载中，请等待完成或先取消当前下载。")
            ev = threading.Event()
            self._cancel_event, self._active_model = ev, typed_model
            self._reset_speed_locked()
            self._state = {
                **_IDLE_DL_STATE,
                "state": "downloading",
                "asr_model": typed_model,
                "source": typed_source,
                "phase": "downloading",
                "indeterminate": True,
                "message": "正在准备下载模型…",
            }
            self._thread = threading.Thread(
                target=self._run_download,
                args=(typed_model, typed_source, ev, models_dir),
                name=f"mysky-voice-dl-{typed_model}",
                daemon=True,
            )
            snap = dict(self._state)
            self._thread.start()
        self._notify_active()
        return snap

    def _run_download(
        self,
        asr_model: LocalAsrModel,
        source: DownloadSource,
        cancel_event: threading.Event,
        models_dir: str,
    ) -> None:
        def _on_progress(ev: VoiceModelProgressEvent) -> None:
            now = time.monotonic()
            with self._lock:
                if self._cancel_event is not cancel_event:
                    return
                cancelling = cancel_event.is_set()
                if ev.phase == "downloading" and not cancelling:
                    speed = self._compute_speed_locked(
                        now, ev.downloaded_bytes, (ev.file_index, ev.current_file)
                    )
                else:
                    self._reset_speed_locked()
                    speed = 0.0
                self._state.update(
                    {f: getattr(ev, f) for f in _PROGRESS_FIELDS},
                    state="cancelling" if cancelling else ev.phase,
                    speed_bps=speed,
                    message=_CANCELLING_MSG if cancelling else ev.message,
                    error="",
                )

        completed_ok = False
        try:
            _audio.setup_local_voice_models(
                models_dir=models_dir,
                asr_model=asr_model,
                source=source,
                download_fn=self._download_fn,
                cancel_event=cancel_event,
                progress_cb=_on_progress,
                reject_symlink_root=True,
            )
            completed_ok = True
            done_kw: dict[str, Any] = {
                "state": "completed",
                "percent": 100.0,
                "indeterminate": False,
                "message": "模型下载并校验完成",
                "error": "",
            }
        except VoiceModelDownloadCancelled:
            done_kw = {"state": "cancelled", "message": "已取消下载并清理临时文件", "error": ""}
        except Exception as exc:
            err = _sanitize_voice_model_download_error(exc)
            done_kw = {"state": "error", "message": err, "error": err}
        with self._lock:
            self._finish_locked(cancel_event, **done_kw)
        self._notify_active()
        if completed_ok and self._on_completed is not None:
            with contextlib.suppress(Exception):
                self._on_completed(asr_model)

    def cancel(self) -> tuple[bool, dict[str, Any]]:
        with self._lock:
            if not self._alive_locked() or self._cancel_event is None:
                return False, dict(self._state)
            self._cancel_event.set()
            if self._state["state"] in {"downloading", "extracting", "verifying"}:
                self._state.update(state="cancelling", speed_bps=0.0, message=_CANCELLING_MSG)
            return True, dict(self._state)

    def reset_if_terminal_for(self, asr_model: LocalAsrModel) -> None:
        with self._lock:
            if not self._alive_locked() and self._state.get("asr_model") == asr_model:
                self._state = dict(_IDLE_DL_STATE)

    def shutdown(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            self._closed = True
            ev, thread = self._cancel_event, self._thread
        if ev is not None:
            ev.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.1, float(timeout_s)))


class UiSettingsStore:
    def __init__(self, state_dir: pathlib.Path, defaults: UiSettings) -> None:
        self.state_dir = state_dir
        self.file_path = state_dir / "ui_settings.json"
        self._lock_path = state_dir / ".ui_settings.lock"
        self._defaults = defaults
        self._lock = threading.Lock()
        self._disk_stamp: tuple[int, int, int] | None = None
        self._settings = self._load_from_disk()

    def _stat_stamp(self) -> tuple[int, int, int] | None:
        try:
            st = self.file_path.stat()
            return (st.st_mtime_ns, st.st_size, st.st_ino)
        except OSError:
            return None

    def _persist_locked(self, candidate: UiSettings) -> None:
        blob = json.dumps(candidate.disk_dict(), indent=2, ensure_ascii=False).encode("utf-8")
        _atomic_write_bytes(self.file_path, blob, tmp_prefix=".ui_settings.")

    def _decode_payload(self, raw: dict[str, Any]) -> UiSettings:
        merged, url_ok, url_failed = self._defaults.model_dump(), False, False
        for key in (*_EDITABLE_SETTING_FIELDS, "gateway_url", "revision"):
            if key not in raw:
                continue
            val = raw[key]
            if key == "voice_channel" and isinstance(val, str) and val.strip().lower() == "gateway":
                val = "local"
            try:
                merged[key] = getattr(UiSettings.model_validate({**merged, key: val}), key)
                if key == "gateway_url":
                    url_ok = True
            except Exception:
                if key == "gateway_url":
                    url_failed = True
        disk_tok = raw_t.strip() if isinstance(raw_t := raw.get("gateway_auth_token"), str) else ""
        cleared = bool(raw.get("auth_token_cleared", False))
        same_origin = gateway_origin_key(str(merged["gateway_url"])) == gateway_origin_key(
            self._defaults.gateway_url
        )
        if url_ok and disk_tok:
            tok_val, src_val = disk_tok, "user"
        elif url_failed or cleared or not same_origin or (disk_tok and not url_ok):
            tok_val, src_val = "", "cleared" if cleared else "none"
        else:
            tok_val, src_val = self._defaults.gateway_auth_token, self._defaults.auth_token_source
        merged["gateway_auth_token"], merged["auth_token_source"] = tok_val, src_val
        return UiSettings.model_validate(merged)

    def _load_from_disk(self) -> UiSettings:
        self._disk_stamp = self._stat_stamp()
        if self._disk_stamp is not None:
            with contextlib.suppress(Exception):
                if isinstance(raw := json.loads(self.file_path.read_text(encoding="utf-8")), dict):
                    return self._decode_payload(raw)
        return self._defaults.model_copy(deep=True)

    def get(self) -> UiSettings:
        with self._lock:
            if (stamp := self._stat_stamp()) != self._disk_stamp:
                if stamp is None:
                    self._settings, self._disk_stamp = self._defaults.model_copy(deep=True), None
                else:
                    with _file_lock(self._lock_path):
                        self._settings = self._load_from_disk()
            return self._settings.model_copy(deep=True)

    def update(self, patch: UiSettingsPatch) -> UiSettings:
        with self._lock, _file_lock(self._lock_path):
            self._settings = self._load_from_disk()
            cur = self._settings
            if patch.expected_revision is not None and patch.expected_revision != cur.revision:
                raise ValueError("stale_revision")
            data, pd, origin_changed = cur.model_dump(), patch.model_dump(exclude_none=True), False
            if (new_url := pd.get("gateway_url")) is not None:
                norm_url = parse_gateway_url(new_url)[3]
                origin_changed = gateway_origin_key(norm_url) != gateway_origin_key(cur.gateway_url)
                data["gateway_url"] = norm_url
            tok = (
                patch.gateway_auth_token.strip()
                if isinstance(patch.gateway_auth_token, str)
                else ""
            )
            if tok:
                if not (origin_ref := patch.expected_gateway_url or new_url):
                    raise ValueError("gateway_origin_required")
                if gateway_origin_key(origin_ref) != gateway_origin_key(str(data["gateway_url"])):
                    raise ValueError("gateway_origin_mismatch")
            for name in _EDITABLE_SETTING_FIELDS:
                if name in pd:
                    data[name] = pd[name]
            if patch.clear_auth_token or (origin_changed and not tok):
                data["gateway_auth_token"], data["auth_token_source"] = "", "cleared"
            elif tok:
                data["gateway_auth_token"], data["auth_token_source"] = tok, "user"
            data["revision"] = cur.revision + 1
            candidate = UiSettings.model_validate(data)
            self._persist_locked(candidate)
            self._settings, self._disk_stamp = candidate, self._stat_stamp()
            return self._settings.model_copy(deep=True)


def _describe_action_concrete(action: DesktopAction) -> str:
    if action.kind is ActionKind.HOTKEY and action.keys:
        return f"hotkey {'+'.join(action.keys)}"
    if action.kind is ActionKind.TYPE_TEXT:
        preview = action.text[:48] + ("..." if len(action.text) > 48 else "")
        return f"type_text ({'replace ' if action.replace else ''}{len(action.text)} chars): {preview!r}"
    if action.kind is ActionKind.OPEN_APP:
        return f"open_app {action.text[:80]!r}"
    if action.kind is ActionKind.DRAG and action.target and action.end_target:
        t0, t1 = action.target, action.end_target
        return f"drag ({t0.x}, {t0.y}) -> ({t1.x}, {t1.y})"
    if action.target is not None:
        base = f"{action.kind.value} ({action.target.x}, {action.target.y})"
        return f"{base} — {action.label}" if action.label else base
    return action.reason or action.kind.value


@dataclass
class _PendingConfirm:
    request_id: str
    run_id: int
    describe: str
    reason: str
    event: threading.Event = field(default_factory=threading.Event)
    approved: bool = False
    resolved: bool = False
    broadcasted_resolved: bool = False


def _classify_end_reason_code(*, completed: bool, has_ask: bool, raw_reason: str) -> str:
    if completed:
        return "completed"
    low = (raw_reason or "").strip().lower()
    if low in {"cancelled", "skydive_hangup"}:
        return "cancelled"
    if has_ask:
        return "ask"
    if low in _END_REASON_EXACT:
        return _END_REASON_EXACT[low]
    for needle, code in _END_REASON_SUBSTR:
        if needle in low:
            return code
    return "gateway_error" if low.startswith("gateway_error") else "stopped"


class _SessionRecorder:
    def __init__(self, state_dir: pathlib.Path, run_id: int, goal_len: int) -> None:
        sessions_dir = state_dir / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        _chmod(state_dir, 0o700)
        _chmod(sessions_dir, 0o700)
        ts = int(time.time() * 1000)
        self.path = sessions_dir / f"run-{ts}-{run_id}.jsonl"
        os.close(os.open(str(self.path), os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600))
        _chmod(self.path, 0o600)
        self.ended = False
        self.write_event("run.start", run_id, ts_ms=ts, goal_len=goal_len)

    def write(self, entry: dict[str, Any]) -> None:
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry, ensure_ascii=False) + "\n")

    def write_event(self, event: str, run_id: int, **extra: Any) -> None:
        self.write({"event": event, "ts_ms": int(time.time() * 1000), "run_id": run_id, **extra})

    def end(self, *, run_id: int, completed: bool, steps: int, reason_code: str) -> None:
        if not self.ended:
            self.ended = True
            self.write_event(
                "run.end", run_id, completed=completed, steps=steps, reason_code=reason_code[:80]
            )


def _close_recorder(
    rec: _SessionRecorder | None, run_id: int, completed: bool, steps: int, code: str
) -> None:
    if rec is not None:
        with contextlib.suppress(OSError):
            rec.end(run_id=run_id, completed=completed, steps=steps, reason_code=code)


def _sanitize_trace_action(raw: Any, *, verbose: bool) -> dict[str, Any] | None:
    if not isinstance(raw, dict):
        return None
    if verbose:
        return dict(raw)
    clean = {k: raw[k] for k in _SAFE_ACTION_KEYS if raw.get(k) is not None}
    if isinstance(t := raw.get("text"), str) and t:
        clean["text_len"] = len(t)
    if isinstance(r := raw.get("reason"), str) and r in _SAFE_TRACE_REASONS:
        clean["reason"] = r
    return clean


def _sanitize_trace_atomic(raw: Any, *, verbose: bool) -> str | None:
    if not isinstance(raw, str):
        return None
    text = raw.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text or verbose:
        return text or None
    out: list[str] = []
    for line in text.split("\n"):
        if not (s := line.strip()):
            continue
        if (low := s.lower()) in {"<|silent|>", "silent"}:
            out.append("silent")
        elif low == "text":
            out.append("text")
        else:
            try:
                cmd = parse_skydive_line(s)
            except ProtocolError:
                continue
            if cmd.verb is SkydiveVerb.TEXT:
                out.append(f"text <{len(cmd.text)} chars>" if cmd.text else "text")
            elif cmd.verb is SkydiveVerb.CONFIRM:
                out.append(f"confirm {cmd.duration_ms} {cmd.x},{cmd.y}")
            else:
                out.append(cmd.to_line())
    return "\n".join(out) or None


def _sanitize_trace_event(event: dict[str, Any], *, verbose: bool) -> dict[str, Any]:
    clean = (
        {k: v for k, v in event.items() if k != "reason_code"}
        if verbose
        else {k: event[k] for k in _SAFE_TRACE_KEYS if event.get(k) is not None}
    )
    for key, fn in (("action", _sanitize_trace_action), ("atomic_action", _sanitize_trace_atomic)):
        if key in event:
            if (val := fn(event[key], verbose=verbose)) is not None:
                clean[key] = val
            else:
                clean.pop(key, None)
    if not verbose:
        if isinstance(detail := event.get("detail"), str) and detail:
            if event.get("kind") == "step.error":
                clean["detail"] = "gateway_error"
            elif event.get("denied"):
                clean["detail"] = "denied"
            elif event.get("blocked"):
                clean["detail"] = "blocked"
            elif event.get("ok") is False:
                clean["detail"] = "error"
            else:
                clean["detail"] = detail if detail in _SAFE_TRACE_REASONS else "ok"
        if isinstance(rc := event.get("reason_code"), str) and rc:
            clean["reason"] = rc
        elif isinstance(r := event.get("reason"), str) and r in _SAFE_TRACE_REASONS:
            clean["reason"] = r
    return clean


@dataclass
class _AudioUtteranceRecord:
    origin_run_id: int | None
    stop_epoch: int
    is_open: bool = True
    stop_preview: _ap.StopPreviewState | None = None
    chunk_parts: list[str] = field(default_factory=list)
    stop_triggered: bool = False
    final_pending: bool = True


class UiControlHub:
    def __init__(
        self,
        base_settings: AppSettings,
        store: UiSettingsStore,
        *,
        virtual_runtime: bool = False,
        runtime_factory: Callable[[], DesktopRuntime] | None = None,
        trace_verbose: bool | None = None,
        local_asr: ASRBackend | None = None,
        update_manager: UpdateManager | None = None,
        auto_update_background: bool | None = None,
        voice_model_download_fn: DownloadFn | None = None,
    ) -> None:
        self._base_settings, self._store = base_settings, store
        self._virtual_runtime, self._runtime_factory = virtual_runtime, runtime_factory
        self._local_asr_override = local_asr
        self._local_asr: ASRBackend | None = None
        self._local_asr_model_loaded: LocalAsrModel | None = None
        self._local_asr_refs: dict[int, int] = {}
        self._active_audio_sessions: dict[str, LocalAsrModel] = {}
        self._audio_utterances: dict[tuple[str, str], _AudioUtteranceRecord] = {}
        self._deferred_audio_parts: dict[str, list[str]] = {}
        self._retired_local_asrs: dict[int, ASRBackend] = {}
        self._closing_local_asr_tasks: dict[int, asyncio.Task[None]] = {}
        self._local_asr_load_lock, self._stuck_release_lock = asyncio.Lock(), asyncio.Lock()
        self._local_asr_gen, self._pending_local_asr_prewarm, self._closed = 0, False, False
        self._local_asr_load_error: tuple[tuple[Any, ...], str] | None = None
        self._prewarm_task: asyncio.Task[None] | None = None
        self._prewarm_model: LocalAsrModel | None = None
        self._all_prewarm_tasks: set[asyncio.Task[None]] = set()
        init_ui = store.get()
        self._local_asr_desired_channel: VoiceChannel = init_ui.voice_channel
        self._local_asr_desired_model = self._selected_model(init_ui.local_asr_model)
        self._voice_models = VoiceModelDownloadManager(
            models_dir_getter=lambda: self.audio_settings.local_asr_model_dir,
            download_fn=voice_model_download_fn,
            on_completed=self._on_voice_model_download_completed,
            on_active_changed=self._on_voice_model_active_changed,
        )
        self._event_loop: asyncio.AbstractEventLoop | None = None
        self._hotkey_tasks: set[asyncio.Task[None]] = set()
        self._hotkey_monitor = MacOSModifierHotkeyMonitor(
            on_trigger=self._schedule_hotkey_toggle_voice,
            enable_os_tap=(not virtual_runtime and runtime_factory is None),
        )
        self._trace_verbose = (
            _env_flag("MYSKY_TRACE_VERBOSE") if trace_verbose is None else bool(trace_verbose)
        )
        self._clients: set[Any] = set()
        self._observers: set[Any] = set()
        self._task: asyncio.Task[None] | None = None
        self._draining_tasks: set[asyncio.Task[None]] = set()
        self._ready_event: asyncio.Event | None = None
        self._controller: MySkyController | None = None
        self._stuck_pointer_runtime: DesktopRuntime | None = None
        self._active_recorder: tuple[int, _SessionRecorder] | None = None
        self._state: Literal["idle", "running", "waiting_user"] = "idle"
        self._barge_in, self._goal = False, ""
        self._step = self._run_id = self._stop_epoch = self._status_seq = 0
        self._last_completed_run_id: int | None = None
        self._active_client_req_id: str | None = None
        self._cancelled_req_ids: collections.deque[str] = collections.deque(maxlen=64)
        self._invalidated_partial_keys: collections.deque[tuple[int, str]] = collections.deque(
            maxlen=128
        )
        self._invalidated_legacy_uids: collections.deque[str] = collections.deque(maxlen=128)
        self._active_partial_keys: set[tuple[int, str, str]] = set()
        self._confirm_lock = threading.Lock()
        self._trace_lock = threading.Lock()
        self._capture_exclusions_lock = threading.Lock()
        self._pending_confirm: _PendingConfirm | None = None
        self._cached_gw_caps: tuple[str, str, float, bool] = ("", "json", 0.0, False)
        self._traces: collections.deque[dict[str, Any]] = collections.deque(maxlen=250)
        self._trace_seq = self._latest_trace_run_id = 0
        self._latest_trace_owner = ""
        self._latest_trace_lines: list[str] = []
        self._latest_trace_path = store.state_dir / "latest_trace.jsonl"
        self._latest_trace_lock_path = store.state_dir / ".latest_trace.lock"
        self._excluded_capture_window_ids: frozenset[int] = frozenset()
        raw_pid = os.environ.get("MYSKY_CAPTURE_EXCLUDE_PID", "").strip()
        pid = int(raw_pid) if raw_pid.isascii() and raw_pid.isdigit() else 0
        self._excluded_capture_owner_pid: int | None = pid if 1 <= pid <= 0x7FFFFFFF else None
        self._auto_update_background = (
            bool(auto_update_background)
            if auto_update_background is not None
            else (not _env_flag("MYSKY_DISABLE_BACKGROUND_UPDATER") and not virtual_runtime)
        )
        upd_kw: dict[str, Any] = {
            "enabled": init_ui.auto_update_enabled,
            "interval_hours": init_ui.auto_update_interval_hours,
            "channel": init_ui.auto_update_channel,
        }
        self._updater = update_manager or UpdateManager(
            replace(base_settings.update, **upd_kw),
            state_dir=store.state_dir,
            is_busy=lambda: self.is_active() or self._voice_models.is_active(),
        )
        if update_manager is not None:
            self._updater.configure(**upd_kw)

    @property
    def updater(self) -> UpdateManager:
        return self._updater

    @property
    def build_info(self) -> BuildInfo:
        return self._updater.build_info

    @property
    def stop_epoch(self) -> int:
        return self._stop_epoch

    @property
    def audio_settings(self) -> AudioSettings:
        cfg = self._store.get()
        return replace(
            self._base_settings.audio,
            local_asr_model=cfg.local_asr_model,
            denoise_mode=cfg.voice_denoise_mode,
            voice_sensitivity=cfg.voice_sensitivity,
        )

    def voice_model_download_snapshot(self) -> dict[str, Any]:
        return self._voice_models.snapshot()

    def is_active(self) -> bool:
        return self._state in {"running", "waiting_user"}

    def active_run_id(self) -> int | None:
        return self._run_id if self._state != "idle" else None

    def last_completed_run_id(self) -> int | None:
        return self._last_completed_run_id if self._state == "idle" else None

    def _schedule_on_loop(self, fn: Callable[[], None]) -> bool:
        loop = self._event_loop
        if self._closed or loop is None or loop.is_closed():
            return False
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(fn)
            return True
        return False

    def _spawn_tracked(self, coro: Coroutine[Any, Any, Any]) -> None:
        try:
            task = asyncio.get_running_loop().create_task(coro)
        except RuntimeError:
            coro.close()
            return
        self._hotkey_tasks.add(task)
        task.add_done_callback(self._hotkey_tasks.discard)

    def _schedule_hotkey_toggle_voice(self) -> None:
        self._schedule_on_loop(
            lambda: (
                self._spawn_tracked(self.broadcast({"type": "hotkey.toggle_voice"}))
                if not self._closed and self._clients
                else None
            )
        )

    def start_native_hotkey_monitor(self) -> dict[str, Any]:
        with contextlib.suppress(RuntimeError):
            self._event_loop = asyncio.get_running_loop()
        return self.sync_native_hotkey()

    def sync_native_hotkey(self, settings: UiSettings | None = None) -> dict[str, Any]:
        cfg = settings if settings is not None else self._store.get()
        return self._hotkey_monitor.configure(
            enabled=bool(cfg.voice_hotkey_enabled), key=cfg.voice_hotkey
        )

    @staticmethod
    def _partial_scope_key(uid: str, audio_session_id: str | None) -> str:
        u, s = _clean_id(uid), _clean_id(audio_session_id)
        return f"{s}:{u}" if s else u

    def _invalidate_partial_key(self, epoch: int, scoped_key: str, *, legacy_uid: str = "") -> None:
        if (k := _clean_id(scoped_key, 130)) and (
            e := (epoch, k)
        ) not in self._invalidated_partial_keys:
            self._invalidated_partial_keys.append(e)
        if (u := _clean_id(legacy_uid)) and u not in self._invalidated_legacy_uids:
            self._invalidated_legacy_uids.append(u)

    def _invalidate_active_partials(
        self,
        *,
        epoch: int,
        utterance_id: str | None = None,
        audio_session_id: str | None = None,
        include_legacy_uid: bool = False,
    ) -> None:
        active = set(self._active_partial_keys)
        self._active_partial_keys.clear()
        for key_epoch, skey, raw_uid in active:
            self._invalidate_partial_key(
                key_epoch, skey, legacy_uid=raw_uid if include_legacy_uid or skey == raw_uid else ""
            )
            if include_legacy_uid and skey != raw_uid:
                self._invalidate_partial_key(epoch, raw_uid)
        ctrl = self._controller
        if (
            ctrl is not None
            and hasattr(ctrl, "active_partial_utterance_id")
            and (cuid := ctrl.active_partial_utterance_id())
            and (include_legacy_uid or not any(cuid in (s, r) for _, s, r in active))
        ):
            self._invalidate_partial_key(epoch, cuid, legacy_uid=cuid)
        if clean_uid := _clean_id(utterance_id):
            clean_sid = _clean_id(audio_session_id)
            self._invalidate_partial_key(
                epoch,
                self._partial_scope_key(clean_uid, clean_sid),
                legacy_uid=clean_uid if include_legacy_uid or not clean_sid else "",
            )

    def _is_partial_invalidated(
        self, uid: str, *, stop_epoch: int | None, audio_session_id: str | None
    ) -> bool:
        sid = _clean_id(audio_session_id)
        skey = self._partial_scope_key(uid, sid)
        if stop_epoch is None and not sid:
            return (
                uid in self._invalidated_legacy_uids
                or (self._stop_epoch, uid) in self._invalidated_partial_keys
            )
        return (self._stop_epoch, skey) in self._invalidated_partial_keys or (
            stop_epoch is None
            and bool(sid)
            and any(k == skey for _, k in self._invalidated_partial_keys)
        )

    @staticmethod
    def _rw_lock_owner(fd: int | None, new_owner: str | None = None) -> str:
        if fd is None:
            return ""
        os.lseek(fd, 0, os.SEEK_SET)
        if new_owner is not None:
            os.ftruncate(fd, 0)
            if new_owner:
                os.write(fd, new_owner.encode("ascii"))
            os.fsync(fd)
            return new_owner
        chunks: list[bytes] = []
        while buf := os.read(fd, 128):
            chunks.append(buf)
        return b"".join(chunks).decode("ascii", errors="ignore").strip()

    def _persist_trace_locked(self, entry: dict[str, Any]) -> None:
        if not self._trace_verbose:
            return
        run_id, line, claim = (
            int(entry.get("run_id") or 0),
            json.dumps(entry, ensure_ascii=False) + "\n",
            entry.get("kind") == "run.start",
        )
        if claim:
            self._latest_trace_run_id, self._latest_trace_owner, self._latest_trace_lines = (
                run_id,
                secrets.token_hex(12),
                [line],
            )
        elif run_id and run_id == self._latest_trace_run_id and self._latest_trace_owner:
            self._latest_trace_lines.append(line)
        else:
            return
        owner = self._latest_trace_owner
        with (
            contextlib.suppress(OSError),
            _file_lock(self._latest_trace_lock_path, open_always=True) as fd,
        ):
            if not claim and (
                not owner
                or self._rw_lock_owner(fd) != owner
                or not self._latest_trace_path.exists()
            ):
                self._latest_trace_run_id, self._latest_trace_owner = 0, ""
                self._latest_trace_lines.clear()
                return
            _atomic_write_bytes(
                self._latest_trace_path,
                "".join(self._latest_trace_lines).encode("utf-8"),
                tmp_prefix=f".latest_trace.{os.getpid()}.",
            )
            if claim:
                self._rw_lock_owner(fd, owner)

    def traces_list(self) -> list[dict[str, Any]]:
        with self._trace_lock:
            return list(self._traces)

    def _append_trace(self, event: dict[str, Any]) -> dict[str, Any]:
        sanitized = _sanitize_trace_event(event, verbose=self._trace_verbose)
        with self._trace_lock:
            self._trace_seq += 1
            entry = {"id": self._trace_seq, "ts_ms": int(time.time() * 1000), **sanitized}
            self._traces.append(entry)
            self._persist_trace_locked(entry)
            return entry

    def record_trace_sync(
        self, event: dict[str, Any], *, loop: asyncio.AbstractEventLoop | None = None
    ) -> dict[str, Any]:
        entry = self._append_trace(event)
        payload = {"type": "trace.event", "event": entry}
        if loop is not None:
            _post_to_loop(loop, self.broadcast(payload))
        else:
            self._spawn_tracked(self.broadcast(payload))
        return entry

    async def record_trace_async(self, event: dict[str, Any]) -> dict[str, Any]:
        entry = self._append_trace(event)
        await self.broadcast({"type": "trace.event", "event": entry})
        return entry

    async def clear_traces(self) -> None:
        with self._trace_lock:
            if self._latest_trace_path.exists() or self._latest_trace_lock_path.exists():
                with _file_lock(self._latest_trace_lock_path, open_always=True) as fd:
                    self._latest_trace_path.unlink(missing_ok=True)
                    self._rw_lock_owner(fd, "")
            self._traces.clear()
            self._latest_trace_run_id, self._latest_trace_owner = 0, ""
            self._latest_trace_lines.clear()
        await self.broadcast({"type": "trace.cleared"})

    def _selected_model(self, model: Any = None) -> LocalAsrModel:
        return _audio.coerce_local_asr_model(
            self.audio_settings.local_asr_model if model is None else model, DEFAULT_LOCAL_ASR_MODEL
        )

    def _asr_busy(self) -> bool:
        return bool(
            self._retired_local_asrs
            or self._closing_local_asr_tasks
            or self._local_asr_load_lock.locked()
        )

    def _ref_asr(self, backend: ASRBackend) -> ASRBackend:
        key = id(backend)
        self._local_asr_refs[key] = self._local_asr_refs.get(key, 0) + 1
        return backend

    def _assert_asr_open(
        self, selected: LocalAsrModel, *, prewarm: bool = False, gen: int | None = None
    ) -> None:
        if self._closed:
            raise RuntimeError("UI hub is closed")
        live = self._store.get()
        if (
            (gen is not None and (self._local_asr_gen != gen or live.voice_channel == "off"))
            or self._selected_model(live.local_asr_model) != selected
            or (not prewarm and live.voice_channel == "off")
        ):
            raise RuntimeError("语音设置已更新，请重新开启麦克风。")

    def local_asr_load_error(self, model: LocalAsrModel | None = None) -> str | None:
        selected = self._selected_model(model)
        if (
            self._local_asr_override is not None
            or (self._local_asr is not None and self._local_asr_model_loaded == selected)
            or self._local_asr_load_error is None
        ):
            return None
        saved_fp, detail = self._local_asr_load_error
        if (
            _audio.local_asr_model_fingerprint(
                self._base_settings.audio.local_asr_model_dir, model=selected
            )
            != saved_fp
        ):
            self._local_asr_load_error = None
            return None
        return detail

    def _retire_active_local_asr_sync(self) -> ASRBackend | None:
        if (old := self._local_asr) is None:
            return None
        self._local_asr = self._local_asr_model_loaded = self._local_asr_load_error = None
        if self._local_asr_refs.get(id(old), 0) > 0:
            self._retired_local_asrs[id(old)] = old
            return None
        return old

    def _maybe_trigger_pending_prewarm(self) -> None:
        if (
            self._pending_local_asr_prewarm
            and not self._asr_busy()
            and not self._closed
            and self._store.get().voice_channel == "local"
        ):
            self._pending_local_asr_prewarm = False
            self.prewarm_local_asr_background()

    def _schedule_local_asr_close(self, backend: ASRBackend) -> asyncio.Task[None]:
        key = id(backend)
        if (existing := self._closing_local_asr_tasks.get(key)) and not existing.done():
            return existing
        holder: list[asyncio.Task[None]] = []

        async def _run_close() -> None:
            try:
                with contextlib.suppress(Exception):
                    await backend.close()
            finally:
                if holder and self._closing_local_asr_tasks.get(key) is holder[0]:
                    self._closing_local_asr_tasks.pop(key, None)
                self._maybe_trigger_pending_prewarm()

        task = asyncio.create_task(_run_close())
        holder.append(task)
        self._closing_local_asr_tasks[key] = task
        return task

    async def _await_draining_closes(self) -> None:
        while self._closing_local_asr_tasks:
            await _drain_tasks(list(self._closing_local_asr_tasks.values()))

    def _cancel_prewarm(self) -> None:
        if self._prewarm_task and not self._prewarm_task.done():
            self._prewarm_task.cancel()
        self._prewarm_task = self._prewarm_model = None

    def prewarm_local_asr_background(self) -> None:
        selected = self.audio_settings.local_asr_model
        if (
            self._closed
            or self._local_asr_override is not None
            or (self._local_asr is not None and self._local_asr_model_loaded == selected)
            or (
                self._prewarm_task
                and not self._prewarm_task.done()
                and self._prewarm_model == selected
            )
        ):
            return
        if self._asr_busy():
            self._pending_local_asr_prewarm = True
            return
        self._pending_local_asr_prewarm = False
        self._cancel_prewarm()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _prewarm() -> None:
            try:
                backend, _ = await self.acquire_local_asr(model=selected, _for_prewarm=True)
                await self.release_local_asr(backend)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if "语音设置已更新" not in str(exc):
                    logging.getLogger(__name__).warning(
                        "Local ASR prewarm skipped: %s", _sanitize_local_asr_error(exc)
                    )

        task = loop.create_task(_prewarm())
        self._all_prewarm_tasks.add(task)
        self._prewarm_task, self._prewarm_model = task, selected

        def _done(t: asyncio.Task[None]) -> None:
            self._all_prewarm_tasks.discard(t)
            if self._prewarm_task is t:
                self._prewarm_task = self._prewarm_model = None
            self._maybe_trigger_pending_prewarm()

        task.add_done_callback(_done)

    async def reconcile_local_asr(self, settings: UiSettings) -> None:
        if self._closed or self._local_asr_override is not None:
            return
        target = self._selected_model(settings.local_asr_model)
        ch = settings.voice_channel
        changed = ch != self._local_asr_desired_channel or target != self._local_asr_desired_model
        self._local_asr_desired_channel, self._local_asr_desired_model = ch, target
        retire = (
            ch == "off"
            or (self._local_asr_model_loaded is not None and self._local_asr_model_loaded != target)
            or (self._prewarm_model is not None and self._prewarm_model != target)
        )
        if changed or retire:
            self._local_asr_gen += 1
            self._cancel_prewarm()
            self._local_asr_load_error = None
        if (
            self._local_asr is not None
            and (ch == "off" or self._local_asr_model_loaded != target)
            and (old := self._retire_active_local_asr_sync()) is not None
        ):
            self._schedule_local_asr_close(old)
            await asyncio.sleep(0)
        if ch == "off":
            self._pending_local_asr_prewarm = False
            self._local_asr_load_error = None
        else:
            self.prewarm_local_asr_background()

    async def acquire_local_asr(
        self, model: LocalAsrModel | None = None, *, _for_prewarm: bool = False
    ) -> tuple[ASRBackend, LocalAsrModel]:
        selected = self._selected_model(model)
        if self._closed:
            raise RuntimeError("UI hub is closed")
        if self._local_asr_override is not None:
            return self._local_asr_override, selected
        self._assert_asr_open(selected, prewarm=_for_prewarm)
        if self._local_asr is not None and self._local_asr_model_loaded == selected:
            return self._ref_asr(self._local_asr), selected
        try:
            async with self._local_asr_load_lock:
                await self._await_draining_closes()
                self._assert_asr_open(selected, prewarm=_for_prewarm)
                if _for_prewarm and (self._retired_local_asrs or self._closing_local_asr_tasks):
                    self._pending_local_asr_prewarm = True
                    raise RuntimeError("语音设置已更新，请重新开启麦克风。")
                if self._local_asr is not None and self._local_asr_model_loaded == selected:
                    return self._ref_asr(self._local_asr), selected
                if self._local_asr is not None and (old := self._retire_active_local_asr_sync()):
                    await asyncio.shield(self._schedule_local_asr_close(old))
                gen_before = self._local_asr_gen
                self._assert_asr_open(selected, prewarm=_for_prewarm)
                backend = build_local_asr_backend(
                    replace(self.audio_settings, local_asr_model=selected)
                )
                try:
                    await backend.ensure_ready()
                    self._assert_asr_open(selected, gen=gen_before)
                except BaseException as exc:
                    live = self._store.get()
                    if (
                        isinstance(exc, Exception)
                        and not self._closed
                        and self._local_asr_gen == gen_before
                        and live.voice_channel != "off"
                        and self._selected_model(live.local_asr_model) == selected
                        and (
                            fp := _audio.local_asr_model_fingerprint(
                                self._base_settings.audio.local_asr_model_dir, model=selected
                            )
                        )
                        is not None
                    ):
                        self._local_asr_load_error = (fp, _sanitize_local_asr_error(exc))
                    await asyncio.shield(self._schedule_local_asr_close(backend))
                    raise
                self._local_asr_load_error = None
                self._local_asr, self._local_asr_model_loaded = backend, selected
                return self._ref_asr(backend), selected
        finally:
            self._maybe_trigger_pending_prewarm()

    async def release_local_asr(self, backend: ASRBackend) -> None:
        if backend is self._local_asr_override:
            return
        key = id(backend)
        if (rem := max(0, self._local_asr_refs.get(key, 0) - 1)) > 0:
            self._local_asr_refs[key] = rem
            return
        self._local_asr_refs.pop(key, None)
        if (retired := self._retired_local_asrs.pop(key, None)) is not None:
            await asyncio.shield(self._schedule_local_asr_close(retired))

    async def get_local_asr(self, model: LocalAsrModel | None = None) -> ASRBackend:
        backend, _ = await self.acquire_local_asr(model=model)
        try:
            return backend
        finally:
            await self.release_local_asr(backend)

    def register_active_audio_session(self, session_id: str, model: LocalAsrModel) -> None:
        if session_id:
            self._active_audio_sessions[session_id] = model

    def unregister_active_audio_session(self, session_id: str) -> None:
        if session_id:
            self._active_audio_sessions.pop(session_id, None)
            self.clear_audio_utterances(session_id)

    def clear_audio_utterances(self, session_id: str) -> None:
        if sid := _clean_id(session_id):
            for key in [k for k in self._audio_utterances if k[0] == sid]:
                self._audio_utterances.pop(key, None)
            self._deferred_audio_parts.pop(sid, None)

    def record_audio_utterance_event(
        self,
        session_id: str,
        utt_id: Any,
        *,
        is_open: bool,
        final_pending: bool | None = None,
    ) -> _AudioUtteranceRecord | None:
        sid, uid = _clean_id(session_id), _clean_id(utt_id)
        if not sid or not uid:
            return None
        key = (sid, uid)
        if (rec := self._audio_utterances.get(key)) is None:
            rec = _AudioUtteranceRecord(
                self.active_run_id(),
                self._stop_epoch,
                is_open,
                final_pending=True if final_pending is None else final_pending,
            )
            self._audio_utterances[key] = rec
            while len(self._audio_utterances) > 256:
                self._audio_utterances.pop(next(iter(self._audio_utterances)))
        else:
            if not is_open:
                rec.is_open = False
            elif not self._is_utterance_record_stale(rec):
                rec.is_open = True
            if final_pending is not None:
                rec.final_pending = final_pending
        return rec

    def lookup_audio_utterance(
        self, utt_id: Any, *, audio_session_id: str | None = None
    ) -> tuple[tuple[str, str], _AudioUtteranceRecord] | None:
        if not (uid := _clean_id(utt_id)):
            return None
        if sid := _clean_id(audio_session_id):
            return (
                ((sid, uid), rec)
                if (rec := self._audio_utterances.get((sid, uid))) is not None
                else None
            )
        for key in reversed(self._audio_utterances):
            if key[1] == uid:
                return key, self._audio_utterances[key]
        return None

    def _is_origin_run_stale(self, origin_run_id: int | None) -> bool:
        if origin_run_id is None or (active_rid := self.active_run_id()) == origin_run_id:
            return False
        return not (
            active_rid is None
            and self._last_completed_run_id is not None
            and origin_run_id == self._last_completed_run_id
        )

    def _is_utterance_record_stale(self, rec: _AudioUtteranceRecord) -> bool:
        return rec.stop_epoch != self._stop_epoch or self._is_origin_run_stale(rec.origin_run_id)

    def _is_voice_command_stale(
        self,
        expected_stop_epoch: int | None = None,
        utterance_id: str | None = None,
        audio_session_id: str | None = None,
        origin_run_id: int | None = None,
    ) -> bool:
        if expected_stop_epoch is not None and expected_stop_epoch != self._stop_epoch:
            return True
        if found := self.lookup_audio_utterance(utterance_id, audio_session_id=audio_session_id):
            return self._is_utterance_record_stale(found[1])
        return self._is_origin_run_stale(origin_run_id)

    def has_open_audio_utterance(
        self,
        *,
        run_id: int | None = None,
        stop_epoch: int | None = None,
        exclude_utterance: tuple[str, str] | None = None,
    ) -> bool:
        target_run = self.active_run_id() if run_id is None else run_id
        target_epoch = self._stop_epoch if stop_epoch is None else stop_epoch
        return target_run is not None and any(
            rec.is_open
            and not rec.stop_triggered
            and rec.stop_epoch == target_epoch
            and rec.origin_run_id == target_run
            for key, rec in self._audio_utterances.items()
            if exclude_utterance is None or key != exclude_utterance
        )

    def _has_newer_open_in_session(
        self, session_id: str, exclude_uid: str | None, stop_epoch: int | None
    ) -> bool:
        if not (sid := _clean_id(session_id)):
            return False
        ex = _clean_id(exclude_uid) or None
        target_epoch = self._stop_epoch if stop_epoch is None else stop_epoch
        return any(
            k_sid == sid
            and (ex is None or k_uid != ex)
            and rec.final_pending
            and not rec.stop_triggered
            and rec.stop_epoch == target_epoch
            and not self._is_utterance_record_stale(rec)
            for (k_sid, k_uid), rec in self._audio_utterances.items()
        )

    @staticmethod
    def _reset_utt_final(rec: _AudioUtteranceRecord | None, truncated: bool) -> None:
        if rec is not None and not truncated:
            rec.stop_preview = None
            rec.chunk_parts.clear()

    def attach_audio_utterance_meta(
        self, payload: dict[str, Any], *, session_id: str, drop_if_stale: bool = False
    ) -> bool:
        found = self.lookup_audio_utterance(
            payload.get("utterance_id"), audio_session_id=session_id
        )
        rec = found[1] if found is not None else None
        if rec is not None:
            if drop_if_stale and (rec.stop_triggered or self._is_utterance_record_stale(rec)):
                return False
            payload["stop_epoch"], payload["origin_run_id"] = rec.stop_epoch, rec.origin_run_id
        if payload.get("type") == "transcript.partial":
            text, vo = str(payload.get("text") or ""), _ap.clean_voiced_ms(payload.get("voiced_ms"))
            if rec is not None and not payload.get("audio_incomplete"):
                rec.stop_preview = _ap.update_stop_preview(rec.stop_preview, text, voiced_ms=vo)
            sp = rec.stop_preview if rec is not None else None
            cls = _ap.classify_voice_utterance(
                text, partial=True, active=self.is_active(), saw_stop_preview=sp is not None
            )
            is_stop = bool(payload.get("is_stop") or cls.is_stop)
            preview_on = sp is not None and not sp.saw_non_stop_continuation
            is_ambig = not is_stop and (cls.is_ambiguous_stop_preview or preview_on)
            route: _ap.VoiceRouteKind = (
                "stop" if is_stop else ("ambiguous_stop_preview" if is_ambig else cls.voice_route)
            )
            payload.update(
                cls.to_wire(is_stop=is_stop, is_ambiguous_stop_preview=is_ambig, voice_route=route)
            )
        return True

    def apply_audio_final_guard(self, payload: dict[str, Any], *, session_id: str) -> None:
        found = self.lookup_audio_utterance(
            payload.get("utterance_id"), audio_session_id=session_id
        )
        rec = found[1] if found is not None else None
        text, truncated = str(payload.get("text") or ""), bool(payload.get("chunk_truncated"))
        suppressed, has_error = bool(payload.get("suppressed")), bool(payload.get("error"))
        cidx = payload.get("chunk_index")
        has_idx = isinstance(cidx, int) and cidx > 0
        if rec is not None and truncated:
            if text and not suppressed and len(rec.chunk_parts) < 8:
                rec.chunk_parts.append(text)
            multi, eff_text = len(rec.chunk_parts) > 1 or has_idx, text
        else:
            prev = list(rec.chunk_parts) if rec is not None else []
            parts = prev + ([text] if text and not suppressed else [])
            multi = len(parts) > 1 or has_idx
            eff_text = _ap.join_utterance_parts(parts) if prev else text

        sid = _clean_id(session_id)
        uid_str = _clean_id(payload.get("utterance_id")) or None
        audio_inc = bool(payload.get("audio_incomplete"))
        empty_sup = suppressed and not eff_text
        sp = rec.stop_preview if rec is not None else None
        cls = _ap.classify_voice_utterance(
            "" if (empty_sup or has_error or audio_inc) else eff_text,
            partial=truncated,
            active=self.is_active(),
            saw_stop_preview=sp is not None,
        )
        is_stop = bool(
            payload.get("is_stop")
            or (not has_error and not empty_sup and not audio_inc and cls.is_stop)
        )
        if rec is not None:
            if not truncated:
                rec.is_open = False
                rec.final_pending = False
            payload["stop_epoch"], payload["origin_run_id"] = rec.stop_epoch, rec.origin_run_id
            if rec.stop_triggered or (not is_stop and self._is_utterance_record_stale(rec)):
                if sid and not rec.stop_triggered:
                    self._deferred_audio_parts.pop(sid, None)
                payload.update(
                    text="",
                    suppressed=True,
                    stale_after_stop=True,
                    stale_from_ended_run=True,
                    **cls.to_wire(
                        is_stop=False,
                        is_ambiguous_stop_preview=False,
                        no_draft=True,
                        empty_suppressed=True,
                        voice_route="filler",
                        stop_preview_conflict=False,
                    ),
                )
                self._reset_utt_final(rec, truncated)
                return

        vo = _ap.clean_voiced_ms(payload.get("voiced_ms"))
        drift = sp is not None and (
            suppressed
            or cls.is_filler
            or _ap.is_conflicting_stop_preview_final(sp, eff_text, multi_chunk=False, voiced_ms=vo)
        )
        conflict = not (truncated or is_stop or multi or has_error or audio_inc) and (
            cls.is_ambiguous_stop_draft or drift
        )
        no_draft = multi or truncated or empty_sup or has_error or audio_inc
        if is_stop:
            route: _ap.VoiceRouteKind = "stop"
        elif no_draft:
            route = (
                "filler"
                if (empty_sup or audio_inc or has_error)
                else ("command" if cls.voice_route == "draft" else cls.voice_route)
            )
        elif conflict and eff_text and not cls.is_filler:
            route = "draft"
        else:
            route = cls.voice_route
        payload.update(
            cls.to_wire(
                is_stop=is_stop,
                is_ambiguous_stop_preview=False,
                no_draft=no_draft,
                empty_suppressed=empty_sup,
                voice_route=route,
                stop_preview_conflict=conflict,
            )
        )
        if sid:
            if is_stop or has_error or audio_inc or conflict:
                self._deferred_audio_parts.pop(sid, None)
            elif not truncated:
                has_newer = self._has_newer_open_in_session(
                    sid, uid_str, rec.stop_epoch if rec is not None else self._stop_epoch
                )
                if empty_sup or cls.is_filler or not eff_text:
                    if not has_newer:
                        self._deferred_audio_parts.pop(sid, None)
                else:
                    prev_parts = self._deferred_audio_parts.get(sid, [])
                    if prev_parts:
                        combined = " ".join([*prev_parts, eff_text])
                        mcls = _ap.classify_voice_utterance(
                            combined,
                            partial=False,
                            active=self.is_active(),
                            saw_stop_preview=False,
                        )
                        payload["merged_voice_route"] = mcls.voice_route
                        payload["merged_is_short_active_draft"] = mcls.is_short_active_draft
                        payload["merged_is_ambiguous_stop_draft"] = mcls.is_ambiguous_stop_draft
                    if has_newer:
                        self._deferred_audio_parts[sid] = ([*prev_parts, eff_text])[-8:]
                    else:
                        self._deferred_audio_parts.pop(sid, None)
        self._reset_utt_final(rec, truncated)

    def _on_voice_model_active_changed(self) -> None:
        def _bc() -> None:
            if not self._closed and self._clients:
                self._bump_status_seq()
                self._spawn_tracked(self._broadcast_status())

        self._schedule_on_loop(_bc)

    def _on_voice_model_download_completed(self, asr_model: LocalAsrModel) -> None:
        def _done() -> None:
            if not self._closed:
                self._local_asr_load_error = None
                live = self._store.get()
                if (
                    live.voice_channel == "local"
                    and self._selected_model(live.local_asr_model) == asr_model
                ):
                    self.prewarm_local_asr_background()

        if not self._schedule_on_loop(_done) and not self._closed:
            self._local_asr_load_error = None

    def _guard_voice_model_deletable(self, model: LocalAsrModel) -> None:
        if self._voice_models.active_model() == model:
            raise VoiceModelBusyError("该语音模型正在下载中，请先取消下载后再删除。")
        if model in self._active_audio_sessions.values():
            raise VoiceModelInUseError("当前语音识别正在使用该模型，请先关闭语音后再删除。")

    async def delete_voice_model(self, asr_model: str) -> dict[str, Any]:
        if asr_model not in LOCAL_ASR_MODELS:
            raise ValueError(f"不支持的语音模型：{asr_model}")
        typed_model: LocalAsrModel = asr_model
        self._guard_voice_model_deletable(typed_model)
        if (
            self._prewarm_model == typed_model
            and self._prewarm_task
            and not self._prewarm_task.done()
        ):
            self._local_asr_gen += 1
            self._prewarm_task.cancel()
            await _drain_tasks([self._prewarm_task])
        async with self._local_asr_load_lock:
            self._guard_voice_model_deletable(typed_model)
            if self._local_asr is not None and self._local_asr_model_loaded == typed_model:
                if self._local_asr_refs.get(id(self._local_asr), 0) > 0:
                    raise VoiceModelInUseError("当前语音识别正在使用该模型，请先关闭语音后再删除。")
                self._local_asr_gen += 1
                if (old := self._retire_active_local_asr_sync()) is not None:
                    await asyncio.shield(self._schedule_local_asr_close(old))
            await self._await_draining_closes()
            if typed_model == self._selected_model():
                self._local_asr_load_error = None
            result = await asyncio.to_thread(
                _audio.delete_local_voice_model,
                typed_model,
                self.audio_settings.local_asr_model_dir,
            )
            self._voice_models.reset_if_terminal_for(typed_model)
            return result

    def update_gateway_capabilities(
        self,
        gateway_url: str,
        *,
        action_format: Any = None,
        video_stream_fps: Any = None,
        act_while_speaking: Any = None,
    ) -> bool:
        try:
            norm_url = parse_gateway_url(gateway_url)[3]
        except ValueError:
            norm_url = (gateway_url or "").strip()
        fmt = action_format.strip() if isinstance(action_format, str) else ""
        new = (
            norm_url,
            fmt or "json",
            _clamp_video_stream_fps(video_stream_fps),
            act_while_speaking is True,
        )
        changed = new != self._cached_gw_caps
        self._cached_gw_caps = new
        return changed

    def _bump_status_seq(self) -> int:
        self._status_seq += 1
        return self._status_seq

    def set_capture_exclusions(
        self, *, window_ids: Iterable[int] = (), owner_pid: int | None = None
    ) -> tuple[list[int], int | None]:
        wids = frozenset(
            int(w) for w in window_ids if not isinstance(w, bool) and 1 <= int(w) <= 0xFFFFFFFF
        )
        pid = (
            int(owner_pid)
            if owner_pid is not None
            and not isinstance(owner_pid, bool)
            and 1 <= int(owner_pid) <= 0x7FFFFFFF
            else None
        )
        with self._capture_exclusions_lock:
            self._excluded_capture_window_ids, self._excluded_capture_owner_pid = wids, pid
            return sorted(wids), pid

    def capture_exclusions(self) -> tuple[frozenset[int], frozenset[int]]:
        with self._capture_exclusions_lock:
            wids, pid = self._excluded_capture_window_ids, self._excluded_capture_owner_pid
        if pid is not None:
            dead = False
            if sys.platform == "win32" and os.kill is _STDLIB_OS_KILL:
                from .runtime.win32_backend import win32_pid_is_alive

                dead = not win32_pid_is_alive(pid)
            else:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    dead = True
                except PermissionError:
                    pass
                except OSError:
                    return frozenset(), frozenset()
            if dead:
                with self._capture_exclusions_lock:
                    if self._excluded_capture_owner_pid == pid:
                        self._excluded_capture_owner_pid, self._excluded_capture_window_ids = (
                            None,
                            frozenset(),
                        )
                return frozenset(), frozenset()
        return wids, (frozenset({pid}) if pid is not None else frozenset())

    def status_dict(self) -> dict[str, Any]:
        ui_cfg = self._store.get()
        with self._confirm_lock:
            p = self._pending_confirm
            confirm = (
                {"request_id": p.request_id, "describe": p.describe, "reason": p.reason}
                if p is not None and not p.resolved
                else None
            )
        if (ctrl := self._controller) is not None and ctrl.has_active_session:
            fmt, fps, aws = (
                ctrl.action_format,
                ctrl.video_stream_fps,
                ctrl.supports_act_while_speaking,
            )
        elif self._cached_gw_caps[0] and self._cached_gw_caps[0] == ui_cfg.gateway_url:
            _, fmt, fps, aws = self._cached_gw_caps
        else:
            fmt, fps, aws = "json", 0.0, False
        return {
            "state": self._state,
            "active": self.is_active(),
            "barge_in": self._barge_in,
            "streaming_init": bool(self._state != "idle" and self._barge_in and not self._goal),
            "stop_epoch": self._stop_epoch,
            "goal": self._goal,
            "step": self._step,
            "runtime": "virtual" if self._virtual_runtime else "desktop",
            "gateway_url": ui_cfg.gateway_url,
            "work_mode": ui_cfg.work_mode,
            "action_format": fmt,
            "video_stream_fps": fps,
            "act_while_speaking": aws,
            "confirmation": confirm,
            "run_id": self._run_id,
            "last_completed_run_id": self.last_completed_run_id(),
            "status_seq": self._status_seq,
            "client_req_id": self._active_client_req_id,
            "voice_model_downloading": self._voice_models.is_active(),
        }

    def observer_status_dict(self) -> dict[str, Any]:
        return {"active": self._state != "idle"}

    async def register(self, ws: Any, *, observer: bool = False) -> None:
        if self._event_loop is None:
            with contextlib.suppress(RuntimeError):
                self._event_loop = asyncio.get_running_loop()
        (self._observers if observer else self._clients).add(ws)
        snap = (
            {"type": "snapshot", "status": self.observer_status_dict(), "settings": {}}
            if observer
            else {
                "type": "snapshot",
                "status": self.status_dict(),
                "settings": self._store.get().public_dict(),
            }
        )
        await self._send_safe(ws, snap)

    def unregister(self, ws: Any) -> None:
        was_ctrl = ws in self._clients
        self._clients.discard(ws)
        self._observers.discard(ws)
        if was_ctrl and not self._clients and (self._task is not None or self._state != "idle"):
            self._invalidate_active_sync()

    async def _send_safe(self, ws: Any, payload: dict[str, Any]) -> bool:
        try:
            await asyncio.wait_for(ws.send_json(payload), timeout=5.0)
            return True
        except Exception:
            return False

    async def broadcast(self, payload: dict[str, Any]) -> None:
        dead = [ws for ws in list(self._clients) if not await self._send_safe(ws, payload)]
        mtype = payload.get("type")
        obs: dict[str, Any] | None = (
            payload
            if mtype in {"trace.event", "trace.cleared"}
            else (
                {"type": "status", "status": self.observer_status_dict()}
                if mtype == "status"
                else (
                    {"type": "settings.updated", "settings": {}}
                    if mtype == "settings.updated"
                    else None
                )
            )
        )
        if obs is not None:
            dead.extend([ws for ws in list(self._observers) if not await self._send_safe(ws, obs)])
        for ws in dead:
            self.unregister(ws)

    async def _broadcast_notice(
        self, kind: str | None, text: str, *, ok: bool, step: int | None = None, **extra: Any
    ) -> None:
        payload: dict[str, Any] = {"type": "notice", "text": text, "ok": ok, **extra}
        if kind is not None:
            payload["kind"] = kind
        if step is not None:
            payload["step"] = step
        await self.broadcast(payload)

    async def _broadcast_status(self) -> None:
        await self.broadcast({"type": "status", "status": self.status_dict()})

    async def _sync_status(self, denied_req: str | None = None, *, bump: bool = True) -> None:
        if bump:
            self._bump_status_seq()
        if denied_req:
            await self.broadcast(
                {
                    "type": "confirm.resolved",
                    "request_id": denied_req,
                    "approved": False,
                    "status": self.status_dict(),
                }
            )
        await self._broadcast_status()

    def apply_live_settings(self, settings: UiSettings) -> None:
        if (ctrl := self._controller) is not None:
            ctrl.set_ax_tree_enabled(settings.use_ax_tree)
            ctrl.set_window_protection(
                protect_sensitive_windows=settings.protect_sensitive_windows,
                protect_system_settings=settings.protect_system_settings,
                protected_titles=tuple(settings.protected_titles),
            )
            _sync_controller_aws(ctrl, settings)
        self.sync_native_hotkey(settings)
        self._updater.configure(
            enabled=settings.auto_update_enabled,
            interval_hours=settings.auto_update_interval_hours,
            channel=settings.auto_update_channel,
        )

    async def broadcast_settings(self) -> None:
        await self.broadcast(
            {"type": "settings.updated", "settings": self._store.get().public_dict()}
        )

    def _deny_pending_confirm_sync(self) -> str | None:
        with self._confirm_lock:
            p, self._pending_confirm = self._pending_confirm, None
            if p is None or p.resolved:
                return None
            p.resolved, p.approved, p.broadcasted_resolved = True, False, True
            p.event.set()
            return p.request_id

    def _reset_run_fields(self, *, clear_goal: bool = False) -> None:
        self._controller = self._task = self._ready_event = None
        self._state, self._barge_in, self._active_client_req_id = "idle", False, None
        self._active_partial_keys.clear()
        if clear_goal:
            self._goal, self._step, self._active_recorder = "", 0, None

    def _invalidate_active_sync(
        self, *, release_task_lock: bool = True
    ) -> tuple[asyncio.Task[None] | None, bool, str | None]:
        had_active = (self._task is not None and not self._task.done()) or self._state != "idle"
        self._run_id += 1
        self._last_completed_run_id, denied_req = None, self._deny_pending_confirm_sync()
        ctrl, task, ready = self._controller, self._task, self._ready_event
        active_rec, prev_step = self._active_recorder, self._step
        self._reset_run_fields(clear_goal=True)
        self._bump_status_seq()
        if active_rec is not None and (task is None or task.done()):
            _close_recorder(active_rec[1], active_rec[0], False, prev_step, "cancelled")
        if ctrl is not None:
            ctrl.cancel()
        if ready is not None:
            ready.set()
        if task is not None and not task.done():
            self._draining_tasks.add(task)
            task.add_done_callback(self._draining_tasks.discard)
            task.cancel()
        if release_task_lock:
            self._updater.release_task_lock()
        return task, had_active, denied_req

    def resolve_confirm(self, request_id: Any, approved: Any) -> bool:
        if (
            not isinstance(request_id, str)
            or not request_id.strip()
            or not isinstance(approved, bool)
        ):
            return False
        with self._confirm_lock:
            p = self._pending_confirm
            if p is None or p.resolved or p.request_id != request_id or p.run_id != self._run_id:
                return False
            p.resolved, p.approved, self._pending_confirm = True, approved, None
            p.event.set()
            return True

    def _make_confirm_callback(
        self, loop: asyncio.AbstractEventLoop, run_id: int
    ) -> Callable[[DesktopAction, str], bool]:
        async def _enter(p: _PendingConfirm) -> None:
            if run_id != self._run_id or p.resolved:
                return
            self._state = "waiting_user"
            self._bump_status_seq()
            await self.broadcast(
                {
                    "type": "confirm.request",
                    "request_id": p.request_id,
                    "describe": p.describe,
                    "reason": p.reason,
                    "status": self.status_dict(),
                }
            )

        async def _leave(p: _PendingConfirm, approved: bool) -> None:
            if run_id == self._run_id and self._state == "waiting_user":
                self._state = "running"
            with self._confirm_lock:
                if p.broadcasted_resolved:
                    return
                p.broadcasted_resolved = True
            self._bump_status_seq()
            await self.broadcast(
                {
                    "type": "confirm.resolved",
                    "request_id": p.request_id,
                    "approved": approved,
                    "status": self.status_dict(),
                }
            )

        def _confirm(action: DesktopAction, reason: str) -> bool:
            if run_id != self._run_id:
                return False
            p = _PendingConfirm(
                f"cfm-{secrets.token_hex(6)}", run_id, _describe_action_concrete(action), reason
            )
            with self._confirm_lock:
                if run_id != self._run_id:
                    return False
                self._pending_confirm = p
            _post_to_loop(loop, _enter(p))
            signaled = p.event.wait(timeout=60.0)
            with self._confirm_lock:
                if not p.resolved:
                    p.resolved, p.approved = True, False
                if self._pending_confirm is p:
                    self._pending_confirm = None
                approved = bool(signaled and p.approved and run_id == self._run_id)
            _post_to_loop(loop, _leave(p, approved))
            return approved

        return _confirm

    def _build_step_callback(
        self,
        loop: asyncio.AbstractEventLoop,
        run_id: int,
        last_ask: list[str],
        recorder: _SessionRecorder | None,
        executed_steps: list[int],
        speculative_ids: set[str],
    ) -> Callable[[int, DesktopAction, ExecutionReceipt], None]:
        def _on_step(step: int, action: DesktopAction, receipt: ExecutionReceipt) -> None:
            executed_steps[0] = max(executed_steps[0], int(step))
            is_spec = receipt.action_id in speculative_ids
            if recorder is not None:
                with contextlib.suppress(OSError):
                    recorder.write_event(
                        "step",
                        run_id,
                        step=step,
                        action_kind=action.kind.value,
                        target=[action.target.x, action.target.y] if action.target else None,
                        keys=list(action.keys) if action.keys else None,
                        ok=receipt.ok,
                        blocked=receipt.blocked,
                        denied=receipt.denied,
                        latency_ms=round(receipt.latency_ms, 2),
                        **({"speculative": True} if is_spec else {}),
                    )
            if run_id != self._run_id:
                return
            self._step = step
            if v32_control(action) == "confirm":
                detail = (action.reason or "").strip()
                _post_to_loop(
                    loop,
                    self._broadcast_notice(
                        "ask",
                        f"等待确认：{detail}" if detail else "等待确认：下一步高风险操作",
                        ok=True,
                        step=step,
                    ),
                )
                return
            if action.kind is ActionKind.ASK:
                last_ask.append(action.reason or "需要你补充信息或确认下一步")
            if action.kind in {ActionKind.DONE, ActionKind.ASK, ActionKind.NOOP}:
                return
            desc = _describe_action_concrete(action)
            _post_to_loop(
                loop,
                self._broadcast_notice(
                    "action",
                    f"边说边动 · {desc}" if is_spec else desc,
                    ok=receipt.ok,
                    step=step,
                    **({"speculative": True} if is_spec else {}),
                ),
            )

        return _on_step

    async def _broadcast_pointer_release_failed(
        self, detail: str = "pointer_release_failed"
    ) -> None:
        msg = (
            detail
            if detail.startswith("pointer_release_failed")
            else f"pointer_release_failed:{detail}"
        )
        await self._broadcast_notice("error", msg, ok=False)

    async def _clear_stuck_pointer_runtime(self) -> bool:
        async with self._stuck_release_lock:
            if (stuck_rt := self._stuck_pointer_runtime) is None:
                return True
            failed = False
            try:
                await asyncio.to_thread(stuck_rt.release_held_pointer)
            except PointerStuck:
                failed = True
            if failed or _is_pointer_stuck(stuck_rt):
                await self._broadcast_pointer_release_failed()
                return False
            self._stuck_pointer_runtime = None
            return True

    def _make_runtime(self) -> DesktopRuntime:
        if self._runtime_factory is not None:
            return self._runtime_factory()
        if self._virtual_runtime:
            return VirtualDesktopRuntime()
        return LocalDesktopRuntime(capture_exclusions_provider=self.capture_exclusions)

    @staticmethod
    def _run_end_payload(
        run_id: int, completed: bool, steps: int, detail: str, code: str, started_at: float
    ) -> dict[str, Any]:
        return {
            "kind": "run.end",
            "run_id": run_id,
            "completed": completed,
            "steps": steps,
            "reason": detail,
            "reason_code": code,
            "elapsed_ms": round((time.perf_counter() - started_at) * 1000.0, 1),
        }

    async def start_goal(
        self,
        goal: str,
        *,
        client_req_id: str | None = None,
        start_in_barge_in: bool = False,
        expected_stop_epoch: int | None = None,
        utterance_id: str | None = None,
        audio_session_id: str | None = None,
        origin_run_id: int | None = None,
    ) -> bool:
        meta_kw: dict[str, Any] = dict(
            expected_stop_epoch=expected_stop_epoch,
            utterance_id=utterance_id,
            audio_session_id=audio_session_id,
            origin_run_id=origin_run_id,
        )
        if self._is_voice_command_stale(**meta_kw):
            return False
        if not self._updater.acquire_task_lock():
            await self._broadcast_notice(
                None, "MySky 正在应用更新，请等待更新完成后再启动任务。", ok=False
            )
            return False
        started_task = False
        try:
            clean_goal = (goal or "").strip()
            req_id = (
                _clean_id(client_req_id, 80) if isinstance(client_req_id, str) else ""
            ) or None
            if (not clean_goal and not start_in_barge_in) or (req_id in self._cancelled_req_ids):
                return False
            entry_epoch = self._stop_epoch
            if self._closed or not await self._clear_stuck_pointer_runtime():
                return False
            if (
                self._stop_epoch != entry_epoch
                or self._closed
                or (req_id in self._cancelled_req_ids)
                or self._is_voice_command_stale(**meta_kw)
            ):
                return False
            if (
                not start_in_barge_in
                and clean_goal
                and self._state != "idle"
                and self._barge_in
                and not self._goal
                and self._controller is not None
            ):
                if req_id is not None:
                    self._active_client_req_id = req_id
                if await self.steer_goal(clean_goal, **meta_kw):
                    return True

            prev_task, _, denied_req = self._invalidate_active_sync(release_task_lock=False)
            self._deferred_audio_parts.clear()
            prev_tasks = tuple(
                t for t in ({prev_task} | self._draining_tasks) if t is not None and not t.done()
            )
            run_id, self._active_client_req_id = self._run_id, req_id
            loop, ui_cfg = asyncio.get_running_loop(), self._store.get()
            last_ask: list[str] = []
            executed_steps, run_end_emitted = [0], [False]
            speculative_ids: set[str] = set()
            t_start = time.perf_counter()
            recorder: _SessionRecorder | None = None
            if ui_cfg.record_session:
                with contextlib.suppress(OSError):
                    recorder = _SessionRecorder(self._store.state_dir, run_id, len(clean_goal))

            async def _sync_barge(active: bool) -> None:
                if run_id == self._run_id and self._barge_in != active:
                    self._barge_in = active
                    await self._sync_status()

            async def _sync_caps(caps: dict[str, Any]) -> None:
                if run_id == self._run_id:
                    self.update_gateway_capabilities(
                        ui_cfg.gateway_url,
                        action_format=caps.get("action_format"),
                        video_stream_fps=caps.get("video_stream_fps"),
                        act_while_speaking=caps.get("act_while_speaking"),
                    )
                    await self._sync_status()

            def _on_trace(ev: dict[str, Any]) -> None:
                if (
                    ev.get("speculative") is True
                    and isinstance(aid := ev.get("action_id"), str)
                    and aid
                ):
                    speculative_ids.add(aid)
                self.record_trace_sync({"run_id": run_id, **ev}, loop=loop)

            self.record_trace_sync(
                {
                    "kind": "run.start",
                    "run_id": run_id,
                    "goal": clean_goal,
                    "work_mode": ui_cfg.work_mode,
                    "gateway_url": ui_cfg.gateway_url,
                },
                loop=loop,
            )
            controller = MySkyController(
                self._make_runtime(),
                ui_cfg.to_app_settings(self._base_settings),
                confirm_callback=self._make_confirm_callback(loop, run_id),
                on_step=self._build_step_callback(
                    loop, run_id, last_ask, recorder, executed_steps, speculative_ids
                ),
                on_barge_in_change=lambda a: _post_to_loop(loop, _sync_barge(a)),
                on_capabilities_change=lambda c: _post_to_loop(loop, _sync_caps(c)),
                on_trace=_on_trace,
            )
            _sync_controller_aws(controller, ui_cfg)
            if start_in_barge_in:
                controller.arm_streaming_start()
            ready_event = asyncio.Event()
            task = asyncio.create_task(
                self._run_worker(
                    run_id,
                    controller,
                    clean_goal,
                    ui_cfg,
                    ready_event,
                    prev_tasks,
                    last_ask,
                    recorder,
                    executed_steps,
                    run_end_emitted,
                    t_start,
                    start_in_barge_in=start_in_barge_in,
                )
            )
            self._controller, self._task, self._ready_event = controller, task, ready_event
            self._active_recorder = (run_id, recorder) if recorder is not None else None
            started_task = True
        finally:
            if not started_task and not self.is_active():
                self._updater.release_task_lock()

        def _ensure_closed(_t: asyncio.Task[None]) -> None:
            _close_recorder(recorder, run_id, False, executed_steps[0], "cancelled")
            if not run_end_emitted[0]:
                run_end_emitted[0] = True
                with contextlib.suppress(Exception):
                    self.record_trace_sync(
                        self._run_end_payload(
                            run_id, False, executed_steps[0], "cancelled", "cancelled", t_start
                        ),
                        loop=loop,
                    )

        task.add_done_callback(_ensure_closed)
        self._state, self._barge_in, self._goal, self._step = (
            "running",
            bool(start_in_barge_in),
            clean_goal,
            0,
        )
        if (
            start_in_barge_in
            and utterance_id is not None
            and (
                found := self.lookup_audio_utterance(
                    utterance_id, audio_session_id=audio_session_id
                )
            )
        ):
            found[1].origin_run_id = run_id
        await self._sync_status(denied_req)
        still_current = self._run_id == run_id and self._ready_event is ready_event
        ready_event.set()
        return still_current

    async def stop_goal(
        self, reason: str = "stopped_by_user", *, cancel_req_id: str | None = None
    ) -> bool:
        if isinstance(cancel_req_id, str) and (clean_cancel := cancel_req_id.strip()[:80]):
            if clean_cancel not in self._cancelled_req_ids:
                self._cancelled_req_ids.append(clean_cancel)
            if self._active_client_req_id != clean_cancel:
                return False
        old_epoch = self._stop_epoch
        self._stop_epoch += 1
        self._deferred_audio_parts.clear()
        self._invalidate_active_partials(epoch=old_epoch, include_legacy_uid=True)
        task, had_active, denied_req = self._invalidate_active_sync()
        await _drain_tasks([task] if task else list(self._draining_tasks), timeout=0.20)
        cleared_stuck = False
        if (
            not had_active
            and self._stuck_pointer_runtime is not None
            and (cleared_stuck := await self._clear_stuck_pointer_runtime())
        ):
            await self._broadcast_notice("info", f"已释放残留按键（{reason}）", ok=True)
        if had_active and self._stuck_pointer_runtime is None:
            await self._broadcast_notice("info", f"已停止当前操作（{reason}）", ok=False)
        await self._sync_status(denied_req, bump=False)
        if had_active:
            self._updater.notify_hub_idle()
        return had_active or cleared_stuck

    async def barge_in(
        self,
        *,
        expected_stop_epoch: int | None = None,
        utterance_id: str | None = None,
        audio_session_id: str | None = None,
        origin_run_id: int | None = None,
    ) -> bool:
        ctrl = self._controller
        if (
            ctrl is None
            or self._state == "idle"
            or self._is_voice_command_stale(
                expected_stop_epoch, utterance_id, audio_session_id, origin_run_id
            )
            or not ctrl.barge_in()
        ):
            return False
        self._barge_in, denied = True, self._deny_pending_confirm_sync()
        if self._state == "waiting_user":
            self._state = "running"
        await self._sync_status(denied)
        return True

    async def hold_barge_in(
        self,
        *,
        run_id: int | None = None,
        reason: str = "error",
        require_run_id: bool = False,
        expected_stop_epoch: int | None = None,
        utterance_id: str | None = None,
        audio_session_id: str | None = None,
        origin_run_id: int | None = None,
    ) -> bool:
        ctrl = self._controller
        if (
            ctrl is None
            or self._state == "idle"
            or not self._barge_in
            or (require_run_id and run_id is None)
            or (run_id is not None and run_id != self._run_id)
            or self._is_voice_command_stale(
                expected_stop_epoch, utterance_id, audio_session_id, origin_run_id
            )
        ):
            return False
        invalidate = ((reason or "error").strip().lower() or "error") != "speech"
        if invalidate:
            self._invalidate_active_partials(
                epoch=self._stop_epoch, utterance_id=utterance_id, audio_session_id=audio_session_id
            )
        if not self._goal:
            await self.resume_after_barge_in()
            return False
        if invalidate:
            try:
                return bool(ctrl.hold_barge_in(invalidate_partials=True))
            except TypeError:
                return bool(ctrl.hold_barge_in())
        return bool(ctrl.hold_barge_in())

    async def resume_after_barge_in(self) -> bool:
        if (ctrl := self._controller) is None or not self._barge_in:
            return False
        resumed = ctrl.resume_after_barge_in()
        self._barge_in = False
        await self._sync_status()
        return resumed

    async def partial_steer(
        self,
        text: str,
        *,
        utterance_id: str,
        stop_epoch: int | None = None,
        audio_session_id: str | None = None,
    ) -> bool:
        clean, uid, sid = (text or "").strip(), _clean_id(utterance_id), _clean_id(audio_session_id)
        if (
            not clean
            or not uid
            or self._is_voice_command_stale(
                expected_stop_epoch=stop_epoch, utterance_id=uid, audio_session_id=sid or None
            )
            or self._is_partial_invalidated(uid, stop_epoch=stop_epoch, audio_session_id=sid)
        ):
            return False
        ui_cfg = self._store.get()
        if not ui_cfg.act_while_speaking or not ui_cfg.voice_auto_send:
            return False
        found = self.lookup_audio_utterance(uid, audio_session_id=sid or None)
        rec, skey = (found[1] if found is not None else None), self._partial_scope_key(uid, sid)
        if (ctrl := self._controller) is not None and self._state != "idle":
            if not self._barge_in:
                return False
            if accepted := ctrl.partial_steer(clean, utterance_id=skey):
                self._active_partial_keys.add((self._stop_epoch, skey, uid))
                if (
                    rec is not None
                    and rec.origin_run_id is None
                    and not self._goal
                    and self._run_id > 0
                ):
                    rec.origin_run_id = self._run_id
            return accepted
        epoch_before = self._stop_epoch
        started = await self.start_goal(
            "",
            start_in_barge_in=True,
            expected_stop_epoch=rec.stop_epoch if rec is not None else stop_epoch,
            utterance_id=uid,
            audio_session_id=sid or None,
        )
        if (
            not started
            or self._controller is None
            or self._stop_epoch != epoch_before
            or self._is_partial_invalidated(uid, stop_epoch=stop_epoch, audio_session_id=sid)
        ):
            return False
        live_cfg = self._store.get()
        if not live_cfg.act_while_speaking or not live_cfg.voice_auto_send:
            await self.resume_after_barge_in()
            return False
        if accepted := self._controller.partial_steer(clean, utterance_id=skey):
            self._active_partial_keys.add((self._stop_epoch, skey, uid))
        return accepted

    async def steer_goal(
        self,
        text: str,
        *,
        expected_stop_epoch: int | None = None,
        utterance_id: str | None = None,
        audio_session_id: str | None = None,
        origin_run_id: int | None = None,
    ) -> bool:
        clean = (text or "").strip()
        meta_kw: dict[str, Any] = {
            "expected_stop_epoch": expected_stop_epoch,
            "utterance_id": utterance_id,
            "audio_session_id": audio_session_id,
            "origin_run_id": origin_run_id,
        }
        if not clean or self._is_voice_command_stale(**meta_kw):
            return False
        ctrl = self._controller
        if ctrl is None or self._state == "idle" or not ctrl.steer_goal(clean):
            return await self.start_goal(clean, **meta_kw)
        was_init, uid, sid = not self._goal, _clean_id(utterance_id), _clean_id(audio_session_id)
        self._barge_in = bool(
            self.has_open_audio_utterance(
                run_id=self._run_id,
                stop_epoch=self._stop_epoch,
                exclude_utterance=(sid, uid) if sid and uid else None,
            )
            and ctrl.barge_in()
        )
        denied = self._deny_pending_confirm_sync()
        if self._state == "waiting_user":
            self._state = "running"
        self._goal = clean
        if was_init and self._trace_verbose:
            self.record_trace_sync(
                {"kind": "run.goal", "run_id": self._run_id, "goal": clean},
                loop=asyncio.get_running_loop(),
            )
        if self._active_recorder is not None and self._active_recorder[0] == self._run_id:
            with contextlib.suppress(OSError):
                self._active_recorder[1].write_event(
                    "goal.steer", self._run_id, steer_len=len(clean)
                )
        await self._sync_status(denied)
        if not was_init:
            await self._broadcast_notice(
                "action", f"已按新指令调整：{clean}", ok=True, step=self._step
            )
        return True

    async def _broadcast_run_outcome(self, summary: Any, last_ask: list[str]) -> None:
        reason = summary.reason or ""
        if reason.startswith("pointer_release_failed"):
            kind, text, ok = "error", reason, False
        elif summary.completed:
            kind, text, ok = "done", reason or "已完成", True
        elif reason.strip().lower() == "skydive_hangup":
            kind, text, ok = "info", "已取消当前操作（skydive_hangup）", False
        elif last_ask:
            kind, text, ok = "ask", last_ask[-1], True
        elif reason not in {"cancelled", "streaming_utterance_discarded"}:
            kind, text, ok = "error", reason, False
        else:
            return
        await self.broadcast({"type": "notice", "kind": kind, "text": text, "ok": ok})

    async def _finalize_worker_run(self, run_id: int, *, completed: bool = False) -> None:
        if run_id != self._run_id:
            return
        denied = self._deny_pending_confirm_sync()
        self._last_completed_run_id = run_id if completed else None
        self._reset_run_fields()
        if self._active_recorder is not None and self._active_recorder[0] == run_id:
            self._active_recorder = None
        self._updater.release_task_lock()
        await self._sync_status(denied)
        self._updater.notify_hub_idle()

    async def _run_worker(
        self,
        run_id: int,
        controller: MySkyController,
        goal: str,
        ui_cfg: UiSettings,
        ready_event: asyncio.Event,
        prev_task: asyncio.Task[None] | tuple[asyncio.Task[None], ...] | None,
        last_ask: list[str],
        recorder: _SessionRecorder | None,
        executed_steps: list[int] | None = None,
        run_end_emitted: list[bool] | None = None,
        t_run_start: float | None = None,
        start_in_barge_in: bool = False,
    ) -> None:
        steps_box = executed_steps if executed_steps is not None else [0]
        run_end_box = run_end_emitted if run_end_emitted is not None else [False]
        end_completed, end_steps, end_reason, end_detail = False, 0, "cancelled", "cancelled"
        outcome_locked = stuck_sent = False
        entry_epoch, started_at = (
            self._stop_epoch,
            t_run_start if t_run_start is not None else time.perf_counter(),
        )
        prev_tasks = (
            ()
            if prev_task is None
            else ((prev_task,) if isinstance(prev_task, asyncio.Task) else tuple(prev_task))
        )
        try:
            for prev in prev_tasks:
                if prev.done():
                    continue
                try:
                    await asyncio.shield(prev)
                except asyncio.CancelledError:
                    if (
                        run_id != self._run_id
                        or self._controller is not controller
                        or not prev.done()
                    ):
                        raise
                except Exception:
                    pass
            await ready_event.wait()
            if run_id != self._run_id or self._controller is not controller:
                return
            entry_epoch = self._stop_epoch
            if self._closed or not await self._clear_stuck_pointer_runtime():
                end_reason = end_detail = "pointer_release_failed"
                outcome_locked = stuck_sent = True
                return
            if (
                self._stop_epoch != entry_epoch
                or self._closed
                or run_id != self._run_id
                or self._controller is not controller
            ):
                return
            _sync_controller_aws(controller, self._store.get())
            run_kw: dict[str, Any] = {
                "gateway_url": ui_cfg.gateway_url,
                **({"start_in_barge_in": True} if start_in_barge_in else {}),
            }
            summary = await controller.run_goal(goal, **run_kw)
            end_completed, end_steps = summary.completed, max(int(summary.steps), steps_box[0])
            end_detail = summary.reason or ("done" if summary.completed else "failed")
            end_reason = _classify_end_reason_code(
                completed=summary.completed, has_ask=bool(last_ask), raw_reason=summary.reason
            )
            outcome_locked = True
            _close_recorder(recorder, run_id, end_completed, end_steps, end_reason)
            if run_id == self._run_id:
                stuck_sent = (summary.reason or "").startswith("pointer_release_failed")
                await self._broadcast_run_outcome(summary, last_ask)
        except asyncio.CancelledError:
            if not outcome_locked:
                controller.cancel()
                end_steps = steps_box[0]
            raise
        except Exception as exc:
            if not outcome_locked:
                end_steps = steps_box[0]
                is_stuck = isinstance(exc, PointerStuck) or _is_pointer_stuck(
                    getattr(controller, "runtime", None)
                )
                if is_stuck:
                    raw = str(exc)
                    msg = (
                        raw
                        if raw.startswith("pointer_release_failed")
                        else f"pointer_release_failed:{type(exc).__name__}"
                    )
                    end_reason, end_detail = "pointer_release_failed", msg
                    if run_id == self._run_id:
                        stuck_sent = True
                        await self._broadcast_pointer_release_failed(msg)
                else:
                    end_reason = f"error:{type(exc).__name__}"
                    end_detail = f"执行连接异常：{type(exc).__name__}: {exc}"
                    if run_id == self._run_id:
                        await self._broadcast_notice(
                            "error", f"执行连接异常：{type(exc).__name__}", ok=False
                        )
        finally:
            if not outcome_locked:
                with contextlib.suppress(BaseException):
                    await controller.await_pending_dispatch_reconcile(timeout=5.0)
                end_steps = max(end_steps, steps_box[0])
            ctrl_rt = getattr(controller, "runtime", None)
            if _is_pointer_stuck(ctrl_rt):
                self._stuck_pointer_runtime = ctrl_rt
                if not stuck_sent:
                    end_completed, end_reason, end_detail = (
                        False,
                        "pointer_release_failed",
                        "pointer_release_failed",
                    )
                    with contextlib.suppress(BaseException):
                        await self._broadcast_pointer_release_failed()
            _close_recorder(recorder, run_id, end_completed, end_steps, end_reason)
            if not run_end_box[0]:
                run_end_box[0] = True
                with contextlib.suppress(Exception):
                    await self.record_trace_async(
                        self._run_end_payload(
                            run_id, end_completed, end_steps, end_detail, end_reason, started_at
                        )
                    )
            await self._finalize_worker_run(
                run_id, completed=bool(end_completed and self._stop_epoch == entry_epoch)
            )

    async def close(self) -> None:
        self._closed = True
        self._hotkey_monitor.stop()
        await asyncio.to_thread(self._voice_models.shutdown, 5.0)
        for task in list(self._hotkey_tasks):
            if not task.done():
                task.cancel()
        self._hotkey_tasks.clear()
        await self._updater.stop_background()
        self._local_asr_gen += 1
        self._pending_local_asr_prewarm = False
        self._prewarm_task = self._prewarm_model = None
        if prewarms := [t for t in list(self._all_prewarm_tasks) if not t.done()]:
            for t in prewarms:
                t.cancel()
            await asyncio.gather(*prewarms, return_exceptions=True)
        await self.stop_goal("shutdown")
        self._deferred_audio_parts.clear()
        self._updater.release_task_lock()
        await _drain_tasks(list(self._draining_tasks), timeout=2.0)
        asrs = ([self._local_asr] if self._local_asr is not None else []) + list(
            self._retired_local_asrs.values()
        )
        self._local_asr = self._local_asr_model_loaded = None
        self._retired_local_asrs.clear()
        self._local_asr_refs.clear()
        for asr_obj in asrs:
            self._schedule_local_asr_close(asr_obj)
        await self._await_draining_closes()


@dataclass(frozen=True)
class _UiAppContext:
    store: UiSettingsStore
    hub: UiControlHub
    tickets: _WsTicketStore
    ui_token: str
    instance_id: str
    virtual_runtime: bool
    dist_dir: pathlib.Path


def _conflict_json(detail: str, **extra: Any) -> JSONResponse:
    return JSONResponse(status_code=409, content={"detail": detail, **extra})


def _verify_ws_caller(
    ws: WebSocket, scope: WsScope, ctx: _UiAppContext
) -> tuple[bool, int, str | None]:
    hdrs, ws_url = getattr(ws, "headers", {}), getattr(ws, "url", None)
    trusted, _ = _is_trusted_request(
        req_scheme=getattr(ws_url, "scheme", "ws") if ws_url is not None else "ws",
        host_header=hdrs.get("host"),
        origin_header=hdrs.get("origin"),
        sec_fetch_site=hdrs.get("sec-fetch-site"),
        client_host=ws.client.host if ws.client else None,
    )
    if not trusted:
        return False, 4403, None
    offered = [
        p.strip() for p in str(hdrs.get("sec-websocket-protocol") or "").split(",") if p.strip()
    ]
    chosen = WS_SUBPROTOCOL if WS_SUBPROTOCOL in offered else None
    if _token_matches(ctx.ui_token, hdrs.get(UI_TOKEN_HEADER)):
        return True, 1000, chosen
    for proto in offered:
        if proto.startswith(WS_TICKET_PREFIX) and ctx.tickets.consume(
            proto[len(WS_TICKET_PREFIX) :], scope
        ):
            return True, 1000, chosen
    return False, 4401, None


async def _probe_gateway_impl(store: UiSettingsStore, req: GatewayProbeRequest) -> dict[str, Any]:
    cur = store.get()
    if (
        req.gateway_auth_token is not None
        and req.gateway_auth_token.strip()
        and not (req.gateway_url or "").strip()
    ):
        raise HTTPException(
            status_code=400, detail="gateway_url is required when supplying gateway_auth_token"
        )
    target_ws = (req.gateway_url or cur.gateway_url).strip()
    try:
        target_origin, health_url = (
            gateway_origin_key(target_ws),
            derive_gateway_http_health(target_ws),
        )
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    token = (
        req.gateway_auth_token.strip()
        if req.gateway_auth_token is not None
        else (
            cur.gateway_auth_token if target_origin == gateway_origin_key(cur.gateway_url) else ""
        )
    )
    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=4.0, follow_redirects=False) as client:
            resp = await client.get(
                health_url, headers={"Authorization": f"Bearer {token}"} if token else {}
            )
        ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if resp.status_code != 200:
            return {"ok": False, "latency_ms": ms, "error": f"HTTP {resp.status_code}"}
        if not isinstance(data := resp.json(), dict):
            return {"ok": False, "latency_ms": ms, "error": "invalid_health_payload"}
        res: dict[str, Any] = {
            "ok": bool(data.get("ok", True)),
            "latency_ms": ms,
            **{
                k: str(data.get(k, "")) for k in ("protocol", "provider", "model", "duplex_profile")
            },
            **{
                k: data[k]
                for k in ("duplex_streaming", "live_steering", "act_while_speaking")
                if isinstance(data.get(k), bool)
            },
        }
        if isinstance(fmt := data.get("action_format"), str) and fmt.strip():
            res["action_format"] = fmt.strip()
        if not isinstance(fps := data.get("video_stream_fps"), bool) and isinstance(
            fps, int | float
        ):
            res["video_stream_fps"] = _clamp_video_stream_fps(fps)
        return res
    except Exception as exc:
        return {
            "ok": False,
            "latency_ms": round((time.perf_counter() - t0) * 1000.0, 1),
            "error": _sanitize_error_detail(exc),
        }


def _health_audio_caps(ctx: _UiAppContext) -> dict[str, Any]:
    caps = _audio.public_local_audio_capabilities(ctx.hub.audio_settings)
    if caps.get("local_asr_ready") and (
        err := ctx.hub.local_asr_load_error(caps.get("local_asr_model"))
    ):
        return {**caps, "local_asr_ready": False, "local_asr_hint": err}
    return caps


def _audio_models_overview(ctx: _UiAppContext) -> dict[str, Any]:
    cfg = ctx.hub.audio_settings
    dl = ctx.hub.voice_model_download_snapshot()
    inv = _audio.inspect_local_voice_models(cfg.local_asr_model_dir)
    return {
        "ok": True,
        "selected_model": cfg.local_asr_model,
        "models": inv["models"],
        "silero_vad_ready": inv["silero_vad_ready"],
        "gtcrn_denoiser_ready": inv["gtcrn_denoiser_ready"],
        "download": dl,
        "audio_capabilities": _health_audio_caps(ctx),
    }


def _register_api_routes(app: FastAPI, ctx: _UiAppContext) -> None:
    hub, store, upd = ctx.hub, ctx.store, ctx.hub.updater

    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        caps, b = _health_audio_caps(ctx), hub.build_info
        cap_keys = (
            "local_asr_ready",
            "silero_vad_ready",
            "neural_vad_ready",
            "gtcrn_denoiser_ready",
        )
        return {
            "ok": True,
            "service": "mysky-ui",
            "instance_id": ctx.instance_id,
            "version": b.version,
            "commit": b.commit,
            "released_at": b.released_at,
            "runtime": "virtual" if ctx.virtual_runtime else "desktop",
            "audio_capabilities": caps,
            **{k: caps[k] for k in cap_keys},
            "update": upd.status_dict(),
        }

    @app.get("/api/audio/models")
    async def api_get_audio_models() -> dict[str, Any]:
        return await asyncio.to_thread(_audio_models_overview, ctx)

    @app.post("/api/audio/models/download")
    async def api_start_audio_model_download(req: VoiceModelDownloadRequest) -> Response:
        try:
            snap = await asyncio.to_thread(hub._voice_models.start, req.asr_model, req.source)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except VoiceModelBusyError as exc:
            return _conflict_json(str(exc), download=hub.voice_model_download_snapshot())
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return JSONResponse({"ok": True, "download": snap})

    @app.post("/api/audio/models/cancel")
    async def api_cancel_audio_model_download() -> dict[str, Any]:
        cancelling, snap = hub._voice_models.cancel()
        return {"ok": True, "cancelling": cancelling, "download": snap}

    @app.delete("/api/audio/models/{asr_model}")
    async def api_delete_audio_model(asr_model: str) -> Response:
        try:
            res = await hub.delete_voice_model(asr_model)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (VoiceModelBusyError, VoiceModelInUseError) as exc:
            return _conflict_json(str(exc), download=hub.voice_model_download_snapshot())
        except BlockingIOError:
            return _conflict_json(
                "该模型正在被另一个安装或清理操作占用，请稍后再试。",
                download=hub.voice_model_download_snapshot(),
            )
        except OSError as exc:
            detail = f"删除本地模型失败（{type(exc).__name__}），请确认文件未被占用后重试。"
            raise HTTPException(status_code=500, detail=detail) from exc
        ov = await asyncio.to_thread(_audio_models_overview, ctx)
        keys = ("asr_model", "deleted", "freed_bytes", "remaining_installed")
        return JSONResponse({**ov, **{k: res[k] for k in keys}})

    @app.get("/api/update/status")
    async def api_update_status() -> dict[str, Any]:
        return upd.status_dict()

    @app.post("/api/update/check")
    async def api_update_check(
        req: Annotated[UpdateCheckRequest | None, Body()] = None,
    ) -> dict[str, Any]:
        _ = req
        return (await upd.check_for_updates(auto_apply=False)).to_dict()

    @app.post("/api/update/apply")
    async def api_update_apply() -> Response:
        if hub._voice_models.is_active():
            return _conflict_json(
                "语音模型正在下载中，请等待完成或取消下载后再更新。", status=upd.status_dict()
            )
        try:
            snap = await upd.apply_update()
        except UpdateBusyError as exc:
            return _conflict_json(str(exc), status=exc.snapshot.to_dict())
        if snap.state == "error" and snap.error == "update_in_progress":
            return _conflict_json(
                snap.message or "另一更新进程正在执行，请稍后再试。", status=snap.to_dict()
            )
        return JSONResponse(snap.to_dict())

    @app.post("/api/ws-ticket")
    async def api_issue_ws_ticket(req: WsTicketRequest) -> dict[str, Any]:
        ticket, ttl_s = ctx.tickets.issue(req.scope)
        return {"ticket": ticket, "scope": req.scope, "expires_in": ttl_s}

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        return hub.status_dict()

    @app.get("/api/traces")
    async def api_get_traces() -> dict[str, Any]:
        return {"events": hub.traces_list(), "status": hub.observer_status_dict()}

    @app.delete("/api/traces")
    async def api_clear_traces() -> Response:
        try:
            await hub.clear_traces()
        except OSError:
            return JSONResponse(
                {"ok": False, "error": "failed_to_clear_trace_file"}, status_code=500
            )
        return JSONResponse({"ok": True})

    @app.post("/api/stop")
    async def api_stop() -> dict[str, Any]:
        return {
            "ok": True,
            "stopped": await hub.stop_goal("emergency_stop"),
            "status": hub.status_dict(),
        }

    @app.post("/api/capture-exclusions")
    async def api_set_capture_exclusions(req: CaptureExclusionsRequest) -> dict[str, Any]:
        wids, pid = hub.set_capture_exclusions(window_ids=req.window_ids, owner_pid=req.owner_pid)
        return {"ok": True, "window_ids": wids, "owner_pid": pid}

    @app.get("/api/settings")
    async def api_get_settings() -> dict[str, Any]:
        return store.get().public_dict()

    @app.put("/api/settings")
    async def api_put_settings(patch: UiSettingsPatch) -> Response:
        if patch.expected_revision is None:
            return _conflict_json(
                "expected_revision is required for settings updates",
                current=store.get().public_dict(),
            )
        try:
            updated = store.update(patch)
        except ValueError as exc:
            if (code := str(exc)) in _SETTINGS_CONFLICT_DETAILS:
                return _conflict_json(
                    _SETTINGS_CONFLICT_DETAILS[code], code=code, current=store.get().public_dict()
                )
            raise HTTPException(status_code=400, detail=code) from exc
        hub.apply_live_settings(updated)
        await hub.broadcast_settings()
        await hub.reconcile_local_asr(updated)
        return JSONResponse(updated.public_dict())

    @app.get("/api/voice-hotkey/status")
    async def api_voice_hotkey_status() -> dict[str, Any]:
        return hub._hotkey_monitor.status()

    @app.post("/api/voice-hotkey/capture")
    async def api_voice_hotkey_capture(req: VoiceHotkeyCaptureRequest) -> dict[str, Any]:
        return hub._hotkey_monitor.set_suspended(req.suspended)

    @app.post("/api/gateway/probe")
    async def api_probe_gateway(req: GatewayProbeRequest) -> dict[str, Any]:
        result = await _probe_gateway_impl(store, req)
        if result.get("ok") is True:
            cur_url = store.get().gateway_url
            try:
                norm = parse_gateway_url((req.gateway_url or cur_url).strip())[3]
            except ValueError:
                norm = ""
            if norm == cur_url and hub.update_gateway_capabilities(
                norm,
                action_format=result.get("action_format"),
                video_stream_fps=result.get("video_stream_fps"),
                act_while_speaking=result.get("act_while_speaking"),
            ):
                await hub._sync_status()
        return result


def _parse_hud_voice_meta(msg: dict[str, Any]) -> dict[str, Any]:
    raw_ori = msg.get("origin_run_id")
    return {
        "expected_stop_epoch": _non_neg_int(msg.get("stop_epoch")),
        "utterance_id": _clean_id(msg.get("utterance_id")) or None,
        "audio_session_id": s.strip()[:64]
        if isinstance(s := msg.get("audio_session_id"), str) and s.strip()
        else None,
        "origin_run_id": raw_ori
        if isinstance(raw_ori, int) and not isinstance(raw_ori, bool)
        else None,
    }


async def _handle_hud_ws_message(ws: WebSocket, ctx: _UiAppContext, msg: dict[str, Any]) -> None:
    mtype = str(msg.get("type") or "")
    if mtype == "ping":
        await ws.send_json({"type": "pong", "ts_ms": int(time.time() * 1000)})
    elif mtype == "task.start":
        if goal := str(msg.get("goal") or "").strip():
            req_id = msg.get("client_req_id")
            await ctx.hub.start_goal(
                goal,
                client_req_id=req_id if isinstance(req_id, str) else None,
                **_parse_hud_voice_meta(msg),
            )
    elif mtype == "task.stop":
        cid = msg.get("cancel_req_id")
        await ctx.hub.stop_goal(
            str(msg.get("reason") or "stopped_by_user")[:80],
            cancel_req_id=cid if isinstance(cid, str) else None,
        )
    elif mtype == "task.barge_in":
        await ctx.hub.barge_in(**_parse_hud_voice_meta(msg))
    elif mtype == "task.barge_in_hold":
        raw_rid = msg.get("run_id")
        if isinstance(raw_rid, int) and not isinstance(raw_rid, bool):
            raw_r = msg.get("reason")
            await ctx.hub.hold_barge_in(
                run_id=raw_rid,
                reason=(raw_r.strip()[:40] if isinstance(raw_r, str) else "") or "error",
                require_run_id=True,
                **_parse_hud_voice_meta(msg),
            )
    elif mtype == "task.resume":
        await ctx.hub.resume_after_barge_in()
    elif mtype == "task.steer":
        if isinstance(raw_t := msg.get("text"), str) and (text := raw_t.strip()):
            await ctx.hub.steer_goal(text, **_parse_hud_voice_meta(msg))
    elif mtype == "task.partial_steer":
        raw_ep, meta = msg.get("stop_epoch"), _parse_hud_voice_meta(msg)
        ep = raw_ep if isinstance(raw_ep, int) and not isinstance(raw_ep, bool) else None
        if (
            isinstance(raw_t := msg.get("text"), str)
            and (text := raw_t.strip())
            and meta["utterance_id"]
        ):
            await ctx.hub.partial_steer(
                text,
                utterance_id=meta["utterance_id"],
                stop_epoch=ep,
                audio_session_id=meta["audio_session_id"],
            )
    elif mtype == "confirm.reply":
        ctx.hub.resolve_confirm(msg.get("request_id"), msg.get("approved"))
    elif mtype == "recording.set" and isinstance(en := msg.get("enabled"), bool):
        with contextlib.suppress(ValueError):
            ctx.store.update(
                UiSettingsPatch(expected_revision=ctx.store.get().revision, record_session=en)
            )
            await ctx.hub.broadcast_settings()


async def _run_ws_hud(ws: WebSocket, ctx: _UiAppContext) -> None:
    ok, code, subprotocol = _verify_ws_caller(ws, "hud", ctx)
    if not ok:
        await ws.close(code=code)
        return
    is_obs = ws.query_params.get("role", "").strip().lower() == "observer"
    await ws.accept(subprotocol=subprotocol)
    await ctx.hub.register(ws, observer=is_obs)
    try:
        while True:
            try:
                msg = json.loads(await ws.receive_text())
            except ValueError:
                continue
            if not isinstance(msg, dict):
                continue
            if is_obs:
                if msg.get("type") == "ping":
                    await ctx.hub._send_safe(ws, {"type": "pong"})
                continue
            await _handle_hud_ws_message(ws, ctx, msg)
    except WebSocketDisconnect:
        pass
    finally:
        ctx.hub.unregister(ws)


def _build_ui_audio_gate(
    ctx: _UiAppContext, **overrides: Any
) -> tuple[AudioGatePipeline, AudioPipelineMeta]:
    cfg = ctx.store.get()
    kw: dict[str, Any] = {
        "denoise_mode": cfg.voice_denoise_mode,
        "sensitivity": cfg.voice_sensitivity,
        "defer_utterance_enhance": True,
        "pipeline_cls": AudioGatePipeline,
        **overrides,
    }
    return build_audio_gate_pipeline(ctx.hub.audio_settings, **kw)


async def _run_local_asr_loop(
    ws: WebSocket, send_lock: asyncio.Lock, ctx: _UiAppContext, *, audio_session_id: str = ""
) -> None:
    hub, audio_cfg = ctx.hub, ctx.hub.audio_settings
    sid = audio_session_id or f"as-{secrets.token_hex(4)}"

    async def _send(payload: dict[str, Any]) -> None:
        async with send_lock:
            await ws.send_json(payload)

    try:
        local_asr, active_model = await hub.acquire_local_asr(audio_cfg.local_asr_model)
    except Exception as exc:
        await _send({"type": "audio.error", "detail": _sanitize_local_asr_error(exc)})
        return

    runner: AudioStreamSession | None = None
    hub.register_active_audio_session(sid, active_model)
    try:
        gate, meta = _build_ui_audio_gate(ctx)

        async def _consume_voice_stop(
            uid: str | None, payload: dict[str, Any], *, is_open: bool
        ) -> bool:
            found = hub.lookup_audio_utterance(uid or "", audio_session_id=sid)
            rec = (
                found[1]
                if found is not None
                else (hub.record_audio_utterance_event(sid, uid, is_open=is_open) if uid else None)
            )
            if rec is not None and rec.stop_triggered:
                return False
            if rec is not None:
                rec.stop_triggered = True
                rec.is_open = False
                rec.final_pending = False
            hub._deferred_audio_parts.pop(sid, None)
            if hub.is_active():
                await hub.stop_goal("voice_stop")
                payload["stop_handled"] = True
            return True

        async def _send_locked(payload: dict[str, Any]) -> None:
            mtype = payload.get("type")
            uid = _clean_id(payload.get("utterance_id")) or None
            if mtype in {"speech_start", "barge_in", "transcript.partial"}:
                if not hub.attach_audio_utterance_meta(
                    payload, session_id=sid, drop_if_stale=(mtype == "transcript.partial")
                ):
                    return
                if mtype == "transcript.partial":
                    ep, ori = payload.get("stop_epoch"), payload.get("origin_run_id")
                    if payload.get("is_stop"):
                        if not await _consume_voice_stop(uid, payload, is_open=True):
                            return
                    elif (
                        hub.is_active()
                        and payload.get("is_ambiguous_stop_preview")
                        and await hub.barge_in(
                            expected_stop_epoch=ep,
                            utterance_id=uid,
                            audio_session_id=sid,
                            origin_run_id=ori,
                        )
                        and hub._goal
                    ):
                        await hub.hold_barge_in(
                            run_id=hub.active_run_id(),
                            reason="speech",
                            expected_stop_epoch=ep,
                            utterance_id=uid,
                            audio_session_id=sid,
                            origin_run_id=ori,
                        )
            elif mtype == "transcript.error":
                found = hub.lookup_audio_utterance(uid or "", audio_session_id=sid)
                stale = found is not None and hub._is_utterance_record_stale(found[1])
                if uid:
                    hub.record_audio_utterance_event(sid, uid, is_open=False, final_pending=False)
                hub._deferred_audio_parts.pop(sid, None)
                if not stale:
                    await hub.hold_barge_in(reason="error", utterance_id=uid, audio_session_id=sid)
            elif mtype == "transcript.final":
                hub.apply_audio_final_guard(payload, session_id=sid)
                if not payload.get("stale_after_stop"):
                    ep, ori = payload.get("stop_epoch"), payload.get("origin_run_id")
                    if payload.get("is_stop"):
                        if not await _consume_voice_stop(uid, payload, is_open=False):
                            return
                    elif (
                        hub.is_active()
                        and not payload.get("chunk_truncated")
                        and not payload.get("audio_incomplete")
                        and not payload.get("error")
                        and not hub._has_newer_open_in_session(sid, uid, ep)
                        and (
                            payload.get("stop_preview_conflict")
                            or (payload.get("merged_voice_route") or payload.get("voice_route"))
                            == "draft"
                        )
                    ):
                        if not hub._barge_in:
                            await hub.barge_in(
                                expected_stop_epoch=ep,
                                utterance_id=uid,
                                audio_session_id=sid,
                                origin_run_id=ori,
                            )
                        if hub._goal:
                            await hub.hold_barge_in(
                                run_id=hub.active_run_id(),
                                reason="draft",
                                expected_stop_epoch=ep,
                                utterance_id=uid,
                                audio_session_id=sid,
                                origin_run_id=ori,
                            )
            await _send(payload)

        runner = AudioStreamSession(
            send_json=_send_locked,
            asr=local_asr,
            sample_rate=audio_cfg.sample_rate,
            prompt_hints=audio_cfg.asr_suppress_prompts,
            utterance_enhancer=_audio.extract_utterance_enhancer(gate),
        )
        await _send(
            {
                "type": "audio.ready",
                "sample_rate": audio_cfg.sample_rate,
                "asr_mode": "local",
                "asr_backend": active_model,
                "flush_ack": True,
                "audio_session_id": sid,
                "denoise_mode": meta.requested_denoise_mode,
                "effective_denoise_mode": meta.effective_denoise_mode,
                "vad_backend": meta.vad_backend,
                "voice_sensitivity": meta.voice_sensitivity,
            }
        )
        while True:
            pkt = await ws.receive()
            if pkt.get("type") == "websocket.disconnect":
                return
            events: list[Any] = []
            flush_ack = False
            if pkt.get("text") is not None:
                try:
                    ctrl = json.loads(pkt["text"])
                except ValueError:
                    ctrl = {}
                if isinstance(ctrl, dict):
                    ctype = ctrl.get("type")
                    if ctype == "config":
                        nm = _audio.coerce_denoise_mode(
                            ctrl.get("denoise_mode"), meta.requested_denoise_mode
                        )
                        ns = _audio.coerce_voice_sensitivity(
                            ctrl.get("voice_sensitivity"), meta.voice_sensitivity
                        )
                        if nm != meta.requested_denoise_mode or ns != meta.voice_sensitivity:
                            gate, meta = _build_ui_audio_gate(
                                ctx,
                                denoise_mode=nm,
                                sensitivity=ns,
                                active=gate.active,
                                tts_active=gate.tts_active,
                                partial_interval_ms=gate.partial_interval_ms,
                                initial_utterance_id=gate.utterance_id,
                            )
                            runner.on_reset()
                            runner.set_utterance_enhancer(_audio.extract_utterance_enhancer(gate))
                            hub.clear_audio_utterances(sid)
                    elif ctype == "state":
                        gate.active = bool(ctrl.get("active", False))
                        gate.tts_active = (
                            bool(ctrl["tts_active"])
                            if "tts_active" in ctrl
                            else (gate.tts_active if gate.active else False)
                        )
                        if isinstance(
                            rp := ctrl.get("partial_interval_ms"), int
                        ) and not isinstance(rp, bool):
                            gate.partial_interval_ms = (
                                0 if rp <= 0 else max(_ap.MIN_PARTIAL_INTERVAL_MS, rp)
                            )
                    elif ctype == "flush":
                        flush_ack, events = ctrl.get("ack") is True, gate.flush()
                    elif ctype == "reset":
                        runner.on_reset()
                        hub.clear_audio_utterances(sid)
                        gate.reset(
                            mark_tail_damaged=True,
                            force_damaged=bool(ctrl.get("speech_dropped", False)),
                        )
            elif pkt.get("bytes") is not None:
                events = gate.push_pcm16(pkt["bytes"])
            for ev in events:
                if ev.kind in {"speech_start", "barge_in", "utterance_partial", "utterance_end"}:
                    hub.record_audio_utterance_event(
                        sid,
                        ev.utterance_id,
                        is_open=ev.kind != "utterance_end" or bool(ev.truncated),
                    )
                await runner.emit(ev, active=gate.active)
            if flush_ack:
                await runner.emit_flushed()
    except WebSocketDisconnect:
        return
    finally:
        try:
            if runner is not None:
                await runner.close()
        finally:
            hub.unregister_active_audio_session(sid)
            await hub.release_local_asr(local_asr)


async def _run_ws_hud_audio(ws: WebSocket, ctx: _UiAppContext) -> None:
    ok, code, subprotocol = _verify_ws_caller(ws, "audio", ctx)
    if not ok:
        await ws.close(code=code)
        return
    await ws.accept(subprotocol=subprotocol)
    ui_cfg = ctx.store.get()
    if ui_cfg.voice_channel == "off":
        await ws.send_json({"type": "audio.error", "detail": "voice_channel is disabled"})
        await ws.close(code=1008)
        return
    exp_ch = (ws.query_params.get("expected_voice_channel") or "").strip()
    exp_model = (ws.query_params.get("expected_local_asr_model") or "").strip()
    if (exp_ch and exp_ch != ui_cfg.voice_channel) or (
        exp_model and exp_model != ui_cfg.local_asr_model
    ):
        await ws.send_json(
            {
                "type": "audio.error",
                "code": "settings_mismatch",
                "detail": "语音设置已更新，请重新开启麦克风。",
            }
        )
        await ws.close(code=4409)
        return
    send_lock = asyncio.Lock()
    try:
        await _run_local_asr_loop(ws, send_lock, ctx, audio_session_id=f"as-{secrets.token_hex(4)}")
    except WebSocketDisconnect:
        return
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        with contextlib.suppress(Exception):
            async with send_lock:
                await ws.send_json(
                    {"type": "audio.error", "detail": f"语音通道连接失败：{type(exc).__name__}"}
                )
    finally:
        with contextlib.suppress(Exception):
            await ws.close(code=1000)


def _safe_dist_file(dist_dir: pathlib.Path, rel_path: str) -> pathlib.Path | None:
    if not dist_dir.is_dir():
        return None
    candidate = (dist_dir / rel_path.lstrip("/")).resolve()
    try:
        return candidate if candidate.is_relative_to(dist_dir) and candidate.is_file() else None
    except ValueError:
        return None


def create_ui_app(
    settings: AppSettings | None = None,
    *,
    virtual_runtime: bool = False,
    runtime_factory: Callable[[], DesktopRuntime] | None = None,
    state_dir: pathlib.Path | None = None,
    dist_dir: pathlib.Path | None = None,
    ui_token: str | None = None,
    trace_verbose: bool | None = None,
    local_asr: ASRBackend | None = None,
    update_manager: UpdateManager | None = None,
    auto_update_background: bool | None = None,
    voice_model_download_fn: DownloadFn | None = None,
) -> FastAPI:
    base_cfg, resolved_dist = (
        settings or AppSettings.from_env(),
        (dist_dir or _default_dist_dir()).resolve(),
    )
    if ui_token is not None:
        resolved_token = ui_token.strip()
        if not resolved_token:
            raise ValueError("ui_token must be non-empty when explicitly supplied")
    else:
        resolved_token = os.environ.get("MYSKY_UI_TOKEN", "").strip() or secrets.token_urlsafe(32)

    store = UiSettingsStore(
        state_dir or _default_state_dir(), UiSettings.from_app_settings(base_cfg)
    )
    hub = UiControlHub(
        base_cfg,
        store,
        virtual_runtime=virtual_runtime,
        runtime_factory=runtime_factory,
        trace_verbose=trace_verbose,
        local_asr=local_asr,
        update_manager=update_manager,
        auto_update_background=auto_update_background,
        voice_model_download_fn=voice_model_download_fn,
    )
    ctx = _UiAppContext(
        store,
        hub,
        _WsTicketStore(),
        resolved_token,
        secrets.token_hex(8),
        virtual_runtime,
        resolved_dist,
    )

    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI) -> Any:
        register_macos_main_loop()
        if store.get().voice_channel == "local":
            hub.prewarm_local_asr_background()
        if hub._auto_update_background and not hub._closed:
            hub._updater.start_background()
        hub.start_native_hotkey_monitor()
        try:
            yield
        finally:
            await hub.close()

    app = FastAPI(title="MySky Local UI Daemon", version=hub.build_info.version, lifespan=_lifespan)
    app.state.mysky_ui_store, app.state.mysky_ui_hub = store, hub
    app.state.mysky_ui_token, app.state.mysky_ui_instance_id = resolved_token, ctx.instance_id

    @app.middleware("http")
    async def _security_middleware(request: Request, call_next: Any) -> Response:
        trusted, reason = _is_trusted_request(
            req_scheme=request.url.scheme,
            host_header=request.headers.get("host"),
            origin_header=request.headers.get("origin"),
            sec_fetch_site=request.headers.get("sec-fetch-site"),
            client_host=request.client.host if request.client else None,
        )
        if not trusted:
            return JSONResponse({"detail": reason}, status_code=403)
        if request.url.path.startswith("/api/") and not _token_matches(
            resolved_token, request.headers.get(UI_TOKEN_HEADER)
        ):
            return JSONResponse({"detail": "Unauthorized"}, status_code=401)
        resp: Response = await call_next(request)
        resp.headers.update(
            {
                "X-Content-Type-Options": "nosniff",
                "Referrer-Policy": "no-referrer",
                "X-Frame-Options": "DENY",
            }
        )
        if "text/html" in resp.headers.get("content-type", ""):
            resp.headers["Content-Security-Policy"] = _CSP_POLICY
        return resp

    _register_api_routes(app, ctx)

    @app.websocket("/ws/hud")
    async def ws_hud(ws: WebSocket) -> None:
        await _run_ws_hud(ws, ctx)

    @app.websocket("/ws/hud-audio")
    async def ws_hud_audio(ws: WebSocket) -> None:
        await _run_ws_hud_audio(ws, ctx)

    def _serve_page(page_name: str) -> Callable[[], Coroutine[Any, Any, Response]]:
        async def _handler() -> Response:
            p = _safe_dist_file(resolved_dist, page_name)
            return (
                FileResponse(p, media_type="text/html; charset=utf-8")
                if p is not None
                else HTMLResponse(_UNBUILT_FRONTEND_HTML)
            )

        return _handler

    for route, page in (
        ("/", "hud.html"),
        *((f"/{p}", p) for p in ("hud.html", "settings.html", "trace.html", "overlay.html")),
    ):
        app.add_api_route(
            route,
            _serve_page(page),
            methods=["GET"],
            name=f"ui_{route.strip('/').replace('.', '_') or 'root'}",
            response_class=HTMLResponse,
        )

    @app.get("/assets/{asset_path:path}")
    async def ui_assets(asset_path: str) -> Response:
        if (target := _safe_dist_file(resolved_dist, f"assets/{asset_path}")) is None:
            raise HTTPException(status_code=404, detail="Asset not found")
        return FileResponse(target)

    return app
