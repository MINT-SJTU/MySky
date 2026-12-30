"""Local loopback-only UI daemon for the MySky desktop capsule and Preferences window.

Security & lifecycle invariants:
- Strictly loopback-only with non-empty per-process `ui_token`, `Host` validation, exact
  same-origin `(scheme, host, port)` `Origin` checks, `Sec-Fetch-Site` enforcement, strict CSP,
  and zero CORS `*`.
- WebSocket authentication NEVER uses URL query parameters (preventing log leakage): clients
  authenticate via `X-MySky-UI-Token` header or a single-use, scope-bound, 15s-TTL ticket
  minted by `POST /api/ws-ticket` and transmitted in `Sec-WebSocket-Protocol`.
- Gateway URLs reject embedded userinfo and credential query parameters; bearer tokens bind
  strictly to normalized `(is_tls, host, port)` origins, clear on origin change/downgrade,
  reject cross-origin `expected_gateway_url` updates (409), and forbid HTTP/WS redirects.
- Settings persistence uses cross-process `flock` with stat-checked reads, unique `0o600` temp
  files in a `0o700` directory, never writes env-default tokens, persists explicit clears,
  drops orphaned disk tokens if `gateway_url` is corrupt, and persists before mutating memory.
- Task start/stop/supersede/disconnect mutate state strictly on the event loop; worker threads
  never write `_state` directly; confirmations require strict boolean replies, exact non-empty
  `request_id`, and single-shot atomic consumption.
"""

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
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, cast
from urllib.parse import urlsplit, urlunsplit

import httpx
from fastapi import Body, FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, Response
from pydantic import BaseModel, ConfigDict, Field, field_validator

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
    coerce_denoise_mode,
    coerce_local_asr_model,
    coerce_voice_sensitivity,
    delete_local_voice_model,
    extract_utterance_enhancer,
    inspect_local_voice_models,
    local_asr_model_fingerprint,
    public_local_audio_capabilities,
    setup_local_voice_models,
)
from .audio.pipeline import MIN_PARTIAL_INTERVAL_MS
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
try:
    import fcntl as _fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    _fcntl = None

_msvcrt: Any
try:
    import msvcrt as _msvcrt
except ImportError:  # pragma: no cover - non-Windows fallback
    _msvcrt = None


def _acquire_fd_lock(fd: int) -> None:
    if _fcntl is not None:
        _fcntl.flock(fd, _fcntl.LOCK_EX)
    elif _msvcrt is not None:
        os.lseek(fd, 0, os.SEEK_SET)
        _msvcrt.locking(fd, _msvcrt.LK_LOCK, 1)


def _release_fd_lock(fd: int) -> None:
    if _fcntl is not None:
        _fcntl.flock(fd, _fcntl.LOCK_UN)
    elif _msvcrt is not None:
        os.lseek(fd, 0, os.SEEK_SET)
        with contextlib.suppress(OSError):
            _msvcrt.locking(fd, _msvcrt.LK_UNLCK, 1)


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
_EDITABLE_SETTING_FIELDS: tuple[str, ...] = (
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


def default_voice_hotkey(platform: str | None = None) -> str:
    """Return the platform default single-key voice toggle binding."""
    plat = (sys.platform if platform is None else platform).strip().lower()
    if plat.startswith("darwin") or "mac" in plat:
        return DEFAULT_VOICE_HOTKEY_MAC
    return DEFAULT_VOICE_HOTKEY_OTHER


DEFAULT_VOICE_HOTKEY = default_voice_hotkey()

_VOICE_HOTKEY_SINGLE_MODIFIER_ALIASES: dict[str, str] = {
    "rightoption": "RightOption",
    "altright": "RightOption",
    "optionright": "RightOption",
    "rightalt": "RightOption",
    "leftoption": "LeftOption",
    "altleft": "LeftOption",
    "optionleft": "LeftOption",
    "leftalt": "LeftOption",
    "rightcommand": "RightCommand",
    "metaright": "RightCommand",
    "commandright": "RightCommand",
    "cmdright": "RightCommand",
    "rightcmd": "RightCommand",
    "leftcommand": "LeftCommand",
    "metaleft": "LeftCommand",
    "commandleft": "LeftCommand",
    "cmdleft": "LeftCommand",
    "leftcmd": "LeftCommand",
    "rightcontrol": "RightControl",
    "controlright": "RightControl",
    "ctrlright": "RightControl",
    "rightctrl": "RightControl",
    "leftcontrol": "LeftControl",
    "controlleft": "LeftControl",
    "ctrlleft": "LeftControl",
    "leftctrl": "LeftControl",
    "rightshift": "RightShift",
    "shiftright": "RightShift",
    "leftshift": "LeftShift",
    "shiftleft": "LeftShift",
    "capslock": "CapsLock",
    "fn": "Fn",
    "globe": "Fn",
}
_VOICE_HOTKEY_AMBIGUOUS_MODIFIERS: frozenset[str] = frozenset(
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
_VOICE_HOTKEY_NAMED_KEYS: dict[str, str] = {
    "space": "Space",
    "tab": "Tab",
    "return": "Return",
    "enter": "Return",
    "backspace": "Backspace",
    "delete": "Delete",
    "insert": "Insert",
    "home": "Home",
    "end": "End",
    "pageup": "PageUp",
    "pagedown": "PageDown",
    "up": "Up",
    "down": "Down",
    "left": "Left",
    "right": "Right",
    "printscreen": "PrintScreen",
    "plus": "Plus",
    "num0": "num0",
    "num1": "num1",
    "num2": "num2",
    "num3": "num3",
    "num4": "num4",
    "num5": "num5",
    "num6": "num6",
    "num7": "num7",
    "num8": "num8",
    "num9": "num9",
    "numdec": "numdec",
    "numadd": "numadd",
    "numsub": "numsub",
    "nummult": "nummult",
    "numdiv": "numdiv",
    "volumeup": "VolumeUp",
    "volumedown": "VolumeDown",
    "volumemute": "VolumeMute",
    "medianexttrack": "MediaNextTrack",
    "mediaprevioustrack": "MediaPreviousTrack",
    "mediastop": "MediaStop",
    "mediaplaypause": "MediaPlayPause",
}
_VOICE_HOTKEY_PUNCTUATION: frozenset[str] = frozenset(
    {"`", "-", "=", "[", "]", "\\", ";", "'", ",", ".", "/"}
)


def normalize_voice_hotkey(raw: str) -> str:
    """Validate and canonicalize a single-key voice toggle binding (no multi-key combos)."""
    if not isinstance(raw, str):
        raise ValueError("voice_hotkey must be a string")
    cleaned = raw.strip()
    if not cleaned:
        return ""
    if len(cleaned) > 64:
        raise ValueError("voice_hotkey is too long")
    if "+" in cleaned:
        raise ValueError(
            "voice_hotkey only supports a single key (combos with '+' are not allowed; "
            "use 'Plus' for literal plus)"
        )

    low = cleaned.lower()
    if low in {"escape", "esc"}:
        raise ValueError("Escape is reserved for cancel and emergency stop")
    if low in _VOICE_HOTKEY_AMBIGUOUS_MODIFIERS:
        raise ValueError(
            f"Ambiguous modifier key '{cleaned}'; specify a concrete single key such as RightOption or F5"
        )

    single_mod = _VOICE_HOTKEY_SINGLE_MODIFIER_ALIASES.get(low)
    if single_mod is not None:
        return single_mod

    if len(cleaned) == 1:
        if ("a" <= cleaned <= "z") or ("A" <= cleaned <= "Z"):
            return cleaned.upper()
        if "0" <= cleaned <= "9":
            return cleaned
        if cleaned in _VOICE_HOTKEY_PUNCTUATION:
            return cleaned

    if low.startswith("f"):
        suffix = low[1:]
        if suffix and suffix.isascii() and suffix.isdigit() and not suffix.startswith("0"):
            num = int(suffix)
            if 1 <= num <= 24:
                return f"F{num}"

    named = _VOICE_HOTKEY_NAMED_KEYS.get(low)
    if named is not None:
        return named

    raise ValueError(f"Unsupported key in voice_hotkey: {cleaned}")


_CSP_POLICY = (
    "default-src 'self'; "
    "script-src 'self'; "
    "style-src 'self' 'unsafe-inline'; "
    "img-src 'self' data:; "
    "connect-src 'self' ws://127.0.0.1:* ws://localhost:*; "
    "object-src 'none'; "
    "base-uri 'none'; "
    "frame-ancestors 'none'"
)

_DEFAULT_PROTECTED_TITLES: tuple[str, ...] = SafetySettings.protected_titles


def _default_state_dir() -> pathlib.Path:
    env_home = os.environ.get("MYSKY_HOME", "").strip()
    if env_home:
        return pathlib.Path(env_home).expanduser()
    return pathlib.Path.cwd() / ".mysky"


def _default_dist_dir() -> pathlib.Path:
    env_dist = os.environ.get("MYSKY_UI_DIST", "").strip()
    if env_dist:
        return pathlib.Path(env_dist).expanduser()
    return pathlib.Path(__file__).resolve().parents[2] / "desktop" / "dist"


def _chmod_best_effort(path: pathlib.Path, mode: int) -> None:
    with contextlib.suppress(OSError):
        os.chmod(path, mode)


def derive_gateway_http_health(gateway_url: str) -> str:
    """Derive the gateway HTTP `/healthz` URL from a canonical MySky gateway URL."""
    is_tls, _, _, normalized = parse_gateway_url(gateway_url)
    parsed = urlsplit(normalized)
    base_path = parsed.path or ""
    if base_path.endswith("/ws/session"):
        base_path = base_path[: -len("/ws/session")]
    elif base_path.endswith("/healthz"):
        base_path = base_path[: -len("/healthz")]
    base_path = base_path.rstrip("/")

    http_scheme = "https" if is_tls else "http"
    return urlunsplit((http_scheme, parsed.netloc, f"{base_path}/healthz", "", ""))


def _normalize_host_header(host_header: str | None) -> tuple[str, int | None] | None:
    raw = (host_header or "").strip()
    if not raw or any(ch.isspace() or ch in "/@\\?" for ch in raw):
        return None
    parsed = urlsplit(f"http://{raw}")
    if parsed.username is not None or parsed.password is not None or not parsed.hostname:
        return None
    try:
        port = parsed.port
    except ValueError:
        return None
    return parsed.hostname.lower(), port


def _is_trusted_request(
    *,
    req_scheme: str,
    host_header: str | None,
    origin_header: str | None,
    sec_fetch_site: str | None,
    client_host: str | None,
) -> tuple[bool, str]:
    """Enforce loopback-only `Host`, exact same-origin `(scheme, host, port)`, and `Sec-Fetch-Site`."""
    is_testclient = client_host == "testclient"
    parsed_host = _normalize_host_header(host_header)
    if parsed_host is None:
        return False, "Invalid Host header"
    req_host, req_port = parsed_host
    allowed_hosts = _LOOPBACK_HOSTS | ({"testserver"} if is_testclient else set())
    if req_host not in allowed_hosts:
        return False, "Non-loopback Host header rejected"

    if sec_fetch_site:
        sfs = sec_fetch_site.strip().lower()
        if sfs not in {"same-origin", "none"}:
            return False, "Cross-site request rejected"

    expected_scheme = "https" if req_scheme.lower() in {"https", "wss"} else "http"
    if origin_header is not None and origin_header.strip() != "":
        raw_origin = origin_header.strip()
        if raw_origin.lower() == "null":
            return False, "Null Origin rejected"
        parsed_origin = urlsplit(raw_origin)
        if (
            parsed_origin.scheme != expected_scheme
            or not parsed_origin.hostname
            or parsed_origin.username is not None
            or parsed_origin.password is not None
            or parsed_origin.path not in {"", "/"}
            or parsed_origin.query
            or parsed_origin.fragment
        ):
            return False, "Origin scheme or format rejected"
        try:
            origin_port = parsed_origin.port
        except ValueError:
            return False, "Malformed Origin port rejected"
        origin_host = parsed_origin.hostname.lower()
        if origin_host not in allowed_hosts:
            return False, "Untrusted Origin rejected"
        default_port = 443 if expected_scheme == "https" else 80
        eff_req_port = req_port if req_port is not None else default_port
        eff_origin_port = origin_port if origin_port is not None else default_port
        if origin_host != req_host or eff_origin_port != eff_req_port:
            return False, "Cross-origin request rejected"

    return True, "ok"


def _token_matches(expected: str, supplied: str | None) -> bool:
    if not expected or not supplied:
        return False
    return hmac.compare_digest(supplied, expected)


def _clamp_video_stream_fps(raw: Any) -> float:
    if isinstance(raw, bool) or raw is None:
        return 0.0
    try:
        val = float(raw)
    except (TypeError, ValueError):
        return 0.0
    if not math.isfinite(val) or val <= 0.0:
        return 0.0
    return min(4.0, val)


def _normalize_action_format(raw: Any) -> str:
    if isinstance(raw, str) and raw.strip():
        return raw.strip()
    return "json"


_LOCAL_ASR_SAFE_PREFIXES: tuple[str, ...] = (
    "未安装",
    "未找到",
    "本机",
    "检测到不兼容",
    "Qwen3-ASR",
    "语音设置",
)


async def _close_local_asr_no_throw(backend: ASRBackend) -> None:
    with contextlib.suppress(Exception):
        await backend.close()


def _sanitize_local_asr_error(exc: Exception) -> str:
    """Preserve explicit Chinese local-ASR guidance while redacting unexpected internal paths."""
    raw = str(exc).strip()
    if (
        raw
        and raw.startswith(_LOCAL_ASR_SAFE_PREFIXES)
        and "/" not in raw.replace("~/.cache/mysky/models/", "")
        and "\\" not in raw
    ):
        return raw
    return f"本机语音识别未就绪（{type(exc).__name__}）"


def _sanitize_error_detail(exc: Exception) -> str:
    """Return a concise error summary without leaking URLs or credential substrings."""
    if isinstance(exc, httpx.TimeoutException):
        return "gateway probe timed out"
    if isinstance(exc, httpx.ConnectError):
        return "gateway connection refused or unreachable"
    if isinstance(exc, httpx.HTTPError):
        return f"gateway HTTP error ({type(exc).__name__})"
    return f"probe failed ({type(exc).__name__})"


class _WsTicketStore:
    """Single-use, scope-bound, short-TTL WebSocket ticket issuer (avoids URL query tokens)."""

    def __init__(self, ttl_s: float = 15.0, max_active: int = 64) -> None:
        self._ttl_s = ttl_s
        self._max_active = max_active
        self._lock = threading.Lock()
        self._tickets: dict[str, tuple[WsScope, float]] = {}

    def _prune_locked(self, now: float) -> None:
        expired = [tok for tok, (_, exp) in self._tickets.items() if exp <= now]
        for tok in expired:
            self._tickets.pop(tok, None)

    def issue(self, scope: WsScope) -> tuple[str, int]:
        now = time.monotonic()
        ticket = secrets.token_urlsafe(24)
        with self._lock:
            self._prune_locked(now)
            while len(self._tickets) >= self._max_active:
                oldest = next(iter(self._tickets))
                self._tickets.pop(oldest, None)
            self._tickets[ticket] = (scope, now + self._ttl_s)
        return ticket, int(self._ttl_s)

    def consume(self, ticket: str | None, scope: WsScope) -> bool:
        if not ticket:
            return False
        now = time.monotonic()
        with self._lock:
            self._prune_locked(now)
            rec = self._tickets.pop(ticket, None)
        if rec is None:
            return False
        rec_scope, exp = rec
        return rec_scope == scope and exp > now


def _env_voice_channel(default: VoiceChannel = "local") -> VoiceChannel:
    raw = os.environ.get("MYSKY_VOICE_CHANNEL", "").strip().lower()
    if raw == "off":
        return "off"
    if raw in {"local", "gateway"}:
        return "local"
    return default


class UiSettings(BaseModel):
    """Unified, validated user-configurable preferences for the MySky desktop UI."""

    model_config = ConfigDict(extra="ignore", validate_assignment=True)

    work_mode: WorkMode = "continuous"
    voice_channel: VoiceChannel = "local"
    local_asr_model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL
    voice_hotkey_enabled: bool = True
    voice_hotkey: str = Field(default_factory=default_voice_hotkey)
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
    auto_update_interval_hours: int = 24
    auto_update_channel: UpdateChannel = "release"
    revision: int = Field(default=1, ge=1)

    @field_validator("voice_hotkey_enabled", mode="before")
    @classmethod
    def _validate_voice_hotkey_enabled(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("voice_hotkey_enabled must be a boolean")
        return value

    @field_validator("voice_hotkey", mode="before")
    @classmethod
    def _validate_voice_hotkey(cls, value: Any) -> str:
        return normalize_voice_hotkey(value)

    @field_validator("auto_update_interval_hours", mode="before")
    @classmethod
    def _validate_auto_update_interval_hours(cls, value: Any) -> int:
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in ALLOWED_AUTO_UPDATE_INTERVAL_HOURS
        ):
            raise ValueError("auto_update_interval_hours must be one of 0, 6, 12, 24")
        return value

    @field_validator("gateway_url")
    @classmethod
    def _validate_gateway_url(cls, value: str) -> str:
        _, _, _, normalized = parse_gateway_url(value)
        return normalized

    @field_validator("protected_titles")
    @classmethod
    def _normalize_protected_titles(cls, value: list[str]) -> list[str]:
        cleaned = [str(item).strip().lower() for item in value if str(item).strip()]
        return cleaned or list(_DEFAULT_PROTECTED_TITLES)

    @classmethod
    def from_app_settings(cls, cfg: AppSettings) -> UiSettings:
        token = cfg.gateway.auth_token.strip()
        return cls(
            voice_channel=_env_voice_channel("local"),
            local_asr_model=coerce_local_asr_model(
                cfg.audio.local_asr_model, DEFAULT_LOCAL_ASR_MODEL
            ),
            voice_denoise_mode=cfg.audio.denoise_mode,
            voice_sensitivity=cfg.audio.voice_sensitivity,
            act_while_speaking=cfg.audio.act_while_speaking,
            safety_mode=cfg.safety.mode,
            protect_sensitive_windows=cfg.safety.protect_sensitive_windows,
            protect_system_settings=cfg.safety.protect_system_settings,
            takeover_guard=cfg.safety.takeover_mouse_threshold_px > 0,
            use_ax_tree=cfg.ax_tree.enabled,
            gateway_url=cfg.gateway_url,
            gateway_auth_token=token,
            auth_token_source="env" if token else "none",
            max_fps=min(15.0, max(0.5, cfg.gateway.max_fps)),
            max_steps=min(100, max(1, cfg.safety.max_steps)),
            protected_titles=list(cfg.safety.protected_titles),
            auto_update_enabled=cfg.update.enabled,
            auto_update_interval_hours=cfg.update.interval_hours,
            auto_update_channel=cfg.update.channel,
        )

    def public_dict(self) -> dict[str, Any]:
        """Serialize safe settings without exposing secret token values."""
        data = self.model_dump(exclude={"gateway_auth_token", "auth_token_source"})
        data["has_auth_token"] = bool(self.gateway_auth_token)
        return data

    def disk_dict(self) -> dict[str, Any]:
        """Serialize settings for disk persistence without accidentally writing env-default tokens."""
        data = self.model_dump(exclude={"gateway_auth_token", "auth_token_source"})
        if self.auth_token_source == "user" and self.gateway_auth_token:
            data["gateway_auth_token"] = self.gateway_auth_token
            data["auth_token_cleared"] = False
        elif self.auth_token_source == "cleared":
            data["auth_token_cleared"] = True
        else:
            data["auth_token_cleared"] = False
        return data

    def to_app_settings(self, base: AppSettings) -> AppSettings:
        """Merge user preferences into a typed `AppSettings` for controller runs."""
        from dataclasses import replace

        takeover_px = (
            (
                base.safety.takeover_mouse_threshold_px
                if base.safety.takeover_mouse_threshold_px > 0
                else 40
            )
            if self.takeover_guard
            else 0
        )
        return replace(
            base,
            gateway=replace(
                base.gateway,
                auth_token=self.gateway_auth_token,
                max_fps=self.max_fps,
            ),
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
                takeover_mouse_threshold_px=takeover_px,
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
    """Partial settings patch supporting optimistic concurrency and origin-bound token updates."""

    model_config = ConfigDict(extra="ignore")

    expected_revision: int | None = None
    expected_gateway_url: str | None = None
    work_mode: WorkMode | None = None
    voice_channel: VoiceChannel | None = None
    local_asr_model: LocalAsrModel | None = None
    voice_hotkey_enabled: bool | None = None
    voice_hotkey: str | None = None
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
    auto_update_interval_hours: int | None = None
    auto_update_channel: UpdateChannel | None = None

    @field_validator("voice_hotkey_enabled", mode="before")
    @classmethod
    def _validate_voice_hotkey_enabled(cls, value: Any) -> bool | None:
        if value is None:
            return None
        if not isinstance(value, bool):
            raise ValueError("voice_hotkey_enabled must be a boolean")
        return value

    @field_validator("voice_hotkey", mode="before")
    @classmethod
    def _validate_voice_hotkey(cls, value: Any) -> str | None:
        if value is None:
            return None
        return normalize_voice_hotkey(value)

    @field_validator("auto_update_interval_hours", mode="before")
    @classmethod
    def _validate_auto_update_interval_hours(cls, value: Any) -> int | None:
        if value is None:
            return None
        if (
            isinstance(value, bool)
            or not isinstance(value, int)
            or value not in ALLOWED_AUTO_UPDATE_INTERVAL_HOURS
        ):
            raise ValueError("auto_update_interval_hours must be one of 0, 6, 12, 24")
        return value


class UpdateCheckRequest(BaseModel):
    """Optional payload for `POST /api/update/check` (notify-only; never auto-applies)."""

    model_config = ConfigDict(extra="forbid")

    auto_apply: bool = False


class GatewayProbeRequest(BaseModel):
    gateway_url: str | None = None
    gateway_auth_token: str | None = None


class WsTicketRequest(BaseModel):
    scope: WsScope


class CaptureExclusionsRequest(BaseModel):
    """Register local overlay windows to exclude from macOS model captures during screen recording."""

    model_config = ConfigDict(extra="forbid")

    window_ids: list[int] = Field(default_factory=list, max_length=32)
    owner_pid: int | None = None

    @field_validator("window_ids", mode="before")
    @classmethod
    def _validate_window_ids(cls, value: Any) -> list[int]:
        if value is None:
            return []
        if not isinstance(value, list):
            raise ValueError("window_ids must be a list of positive integers")
        if len(value) > 32:
            raise ValueError("window_ids may contain at most 32 entries")
        out: list[int] = []
        for item in value:
            if isinstance(item, bool) or not isinstance(item, int) or not (1 <= item <= 0xFFFFFFFF):
                raise ValueError("window_ids entries must be positive 32-bit integers")
            out.append(item)
        return out

    @field_validator("owner_pid", mode="before")
    @classmethod
    def _validate_owner_pid(cls, value: Any) -> int | None:
        if value is None:
            return None
        if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 0x7FFFFFFF):
            raise ValueError("owner_pid must be a positive 32-bit integer")
        return value


class VoiceHotkeyCaptureRequest(BaseModel):
    """Pause or resume the native single-modifier voice hotkey monitor during key recording."""

    model_config = ConfigDict(extra="forbid")

    suspended: bool

    @field_validator("suspended", mode="before")
    @classmethod
    def _validate_suspended(cls, value: Any) -> bool:
        if not isinstance(value, bool):
            raise ValueError("suspended must be a boolean")
        return value


class VoiceModelDownloadRequest(BaseModel):
    """Request payload for starting a local voice model download."""

    model_config = ConfigDict(extra="forbid")

    asr_model: str
    source: str = "huggingface"


VoiceModelDownloadState = Literal[
    "idle",
    "downloading",
    "extracting",
    "verifying",
    "cancelling",
    "completed",
    "cancelled",
    "error",
]


class VoiceModelBusyError(RuntimeError):
    """Raised when a voice model operation conflicts with an active download."""


class VoiceModelInUseError(RuntimeError):
    """Raised when deleting a voice model currently used by an active audio session."""


def _sanitize_voice_model_download_error(exc: Exception) -> str:
    """Return a clean user-facing download error without leaking raw paths or URLs."""
    if isinstance(exc, httpx.TimeoutException):
        return "下载超时，请检查网络或切换下载源后重试。"
    if isinstance(exc, httpx.ConnectError):
        return "无法连接模型服务器，请检查网络或切换国内镜像源后重试。"
    if isinstance(exc, httpx.HTTPStatusError):
        code = getattr(exc.response, "status_code", 0)
        return f"模型服务器返回错误（HTTP {code}），请稍后重试或切换下载源。"
    if isinstance(exc, httpx.HTTPError):
        return f"下载连接异常（{type(exc).__name__}），请稍后重试。"
    if isinstance(exc, BlockingIOError):
        return "另一进程正在更新该模型目录，请稍后重试。"
    raw = str(exc).strip()
    if (
        raw
        and (
            raw.startswith(_LOCAL_ASR_SAFE_PREFIXES)
            or raw.startswith(("模型缓存目录为符号链接", "模型缓存路径不是有效目录"))
        )
        and "/" not in raw.replace("~/.cache/mysky/models/", "")
        and "\\" not in raw
    ):
        return raw
    return f"模型下载失败（{type(exc).__name__}）"


def _idle_voice_download_state() -> dict[str, Any]:
    return {
        "state": "idle",
        "asr_model": None,
        "source": None,
        "phase": "",
        "percent": None,
        "indeterminate": False,
        "downloaded_bytes": 0,
        "total_bytes": None,
        "file_index": 0,
        "file_count": 0,
        "current_file": "",
        "speed_bps": 0.0,
        "message": "",
        "error": "",
    }


class VoiceModelDownloadManager:
    """Thread-safe single-flight manager for local voice model downloads and cancellation."""

    def __init__(
        self,
        *,
        models_dir_getter: Callable[[], str],
        download_fn: DownloadFn | None = None,
        on_completed: Callable[[LocalAsrModel], None] | None = None,
        on_active_changed: Callable[[], None] | None = None,
    ) -> None:
        self._models_dir_getter = models_dir_getter
        self._download_fn = download_fn
        self._on_completed = on_completed
        self._on_active_changed = on_active_changed
        self._lock = threading.Lock()
        self._state: dict[str, Any] = _idle_voice_download_state()
        self._thread: threading.Thread | None = None
        self._cancel_event: threading.Event | None = None
        self._active_model: LocalAsrModel | None = None
        self._closed = False
        self._speed_samples: collections.deque[tuple[float, int]] = collections.deque(maxlen=24)
        self._speed_key: tuple[int, str] | None = None
        self._last_speed_bytes: int = 0

    def _notify_active_changed(self) -> None:
        if self._on_active_changed is not None:
            with contextlib.suppress(Exception):
                self._on_active_changed()

    def _is_active_locked(self) -> bool:
        return self._thread is not None and self._thread.is_alive()

    def is_active(self) -> bool:
        with self._lock:
            return self._is_active_locked()

    def active_model(self) -> LocalAsrModel | None:
        with self._lock:
            return self._active_model if self._is_active_locked() else None

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            return dict(self._state)

    def start(self, asr_model: str, source: str = "huggingface") -> dict[str, Any]:
        if asr_model not in LOCAL_ASR_MODELS:
            raise ValueError(f"不支持的语音模型：{asr_model}")
        if source not in ("huggingface", "modelscope"):
            raise ValueError(f"不支持的下载源：{source}")
        typed_model: LocalAsrModel = asr_model
        typed_source = cast(DownloadSource, source)
        models_dir = self._models_dir_getter()
        inventory = inspect_local_voice_models(models_dir)
        model_info = next((m for m in inventory["models"] if m["id"] == typed_model), None)
        if model_info is None or not model_info.get("installable", False):
            hint = str((model_info or {}).get("install_hint") or "当前平台不支持安装该语音模型")
            raise ValueError(hint)

        with self._lock:
            if self._closed:
                raise RuntimeError("服务正在关闭，无法启动模型下载")
            if self._is_active_locked():
                raise VoiceModelBusyError("已有语音模型正在下载中，请等待完成或先取消当前下载。")
            cancel_event = threading.Event()
            self._cancel_event = cancel_event
            self._active_model = typed_model
            self._speed_samples.clear()
            self._speed_key = None
            self._last_speed_bytes = 0
            self._state = {
                "state": "downloading",
                "asr_model": typed_model,
                "source": typed_source,
                "phase": "downloading",
                "percent": None,
                "indeterminate": True,
                "downloaded_bytes": 0,
                "total_bytes": None,
                "file_index": 0,
                "file_count": 0,
                "current_file": "",
                "speed_bps": 0.0,
                "message": "正在准备下载模型…",
                "error": "",
            }
            thread = threading.Thread(
                target=self._run_download,
                args=(typed_model, typed_source, cancel_event, models_dir),
                name=f"mysky-voice-dl-{typed_model}",
                daemon=True,
            )
            self._thread = thread
            snap = dict(self._state)
            thread.start()
        self._notify_active_changed()
        return snap

    def _reset_speed_locked(self) -> None:
        self._speed_samples.clear()
        self._speed_key = None
        self._last_speed_bytes = 0

    def _compute_speed_locked(
        self,
        now: float,
        downloaded_bytes: int,
        *,
        file_key: tuple[int, str],
    ) -> float:
        if file_key != self._speed_key or downloaded_bytes < self._last_speed_bytes:
            self._speed_samples.clear()
            self._speed_samples.append((now, downloaded_bytes))
            self._speed_key = file_key
            self._last_speed_bytes = downloaded_bytes
            return 0.0
        self._last_speed_bytes = downloaded_bytes
        self._speed_samples.append((now, downloaded_bytes))
        while len(self._speed_samples) > 2 and (now - self._speed_samples[0][0]) > 2.5:
            self._speed_samples.popleft()
        t0, b0 = self._speed_samples[0]
        dt = now - t0
        db = downloaded_bytes - b0
        if dt >= 0.05 and db > 0:
            return round(db / dt, 1)
        return 0.0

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
                if ev.phase == "downloading" and not cancel_event.is_set():
                    speed_bps = self._compute_speed_locked(
                        now,
                        ev.downloaded_bytes,
                        file_key=(ev.file_index, ev.current_file),
                    )
                else:
                    self._reset_speed_locked()
                    speed_bps = 0.0
                next_state: VoiceModelDownloadState = (
                    "cancelling" if cancel_event.is_set() else ev.phase
                )
                self._state.update(
                    {
                        "state": next_state,
                        "phase": ev.phase,
                        "percent": ev.percent,
                        "indeterminate": ev.indeterminate,
                        "downloaded_bytes": ev.downloaded_bytes,
                        "total_bytes": ev.total_bytes,
                        "file_index": ev.file_index,
                        "file_count": ev.file_count,
                        "current_file": ev.current_file,
                        "speed_bps": speed_bps,
                        "message": (
                            "正在取消下载并清理临时文件…" if cancel_event.is_set() else ev.message
                        ),
                        "error": "",
                    }
                )

        completed_ok = False
        try:
            setup_local_voice_models(
                models_dir=models_dir,
                asr_model=asr_model,
                source=source,
                download_fn=self._download_fn,
                cancel_event=cancel_event,
                progress_cb=_on_progress,
                reject_symlink_root=True,
            )
            completed_ok = True
            with self._lock:
                if self._cancel_event is cancel_event:
                    self._reset_speed_locked()
                    self._state.update(
                        {
                            "state": "completed",
                            "phase": "",
                            "percent": 100.0,
                            "indeterminate": False,
                            "speed_bps": 0.0,
                            "message": "模型下载并校验完成",
                            "error": "",
                        }
                    )
                    self._active_model = None
                    self._cancel_event = None
                    self._thread = None
        except VoiceModelDownloadCancelled:
            with self._lock:
                if self._cancel_event is cancel_event:
                    self._reset_speed_locked()
                    self._state.update(
                        {
                            "state": "cancelled",
                            "phase": "",
                            "speed_bps": 0.0,
                            "message": "已取消下载并清理临时文件",
                            "error": "",
                        }
                    )
                    self._active_model = None
                    self._cancel_event = None
                    self._thread = None
        except Exception as exc:
            err_msg = _sanitize_voice_model_download_error(exc)
            with self._lock:
                if self._cancel_event is cancel_event:
                    self._reset_speed_locked()
                    self._state.update(
                        {
                            "state": "error",
                            "phase": "",
                            "speed_bps": 0.0,
                            "message": err_msg,
                            "error": err_msg,
                        }
                    )
                    self._active_model = None
                    self._cancel_event = None
                    self._thread = None
        finally:
            self._notify_active_changed()
        if completed_ok and self._on_completed is not None:
            with contextlib.suppress(Exception):
                self._on_completed(asr_model)

    def cancel(self) -> tuple[bool, dict[str, Any]]:
        with self._lock:
            if not self._is_active_locked() or self._cancel_event is None:
                return False, dict(self._state)
            self._cancel_event.set()
            if self._state["state"] in {"downloading", "extracting", "verifying"}:
                self._state["state"] = "cancelling"
                self._state["speed_bps"] = 0.0
                self._state["message"] = "正在取消下载并清理临时文件…"
            return True, dict(self._state)

    def reset_if_terminal_for(self, asr_model: LocalAsrModel) -> None:
        with self._lock:
            if not self._is_active_locked() and self._state.get("asr_model") == asr_model:
                self._state = _idle_voice_download_state()

    def shutdown(self, timeout_s: float = 5.0) -> None:
        with self._lock:
            self._closed = True
            ev = self._cancel_event
            thread = self._thread
        if ev is not None:
            ev.set()
        if thread is not None and thread.is_alive():
            thread.join(timeout=max(0.1, float(timeout_s)))


class UiSettingsStore:
    """Thread-safe, cross-process locked JSON persistence with fresh disk-stat reads."""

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

    @contextlib.contextmanager
    def _file_lock(self) -> Iterator[None]:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        _chmod_best_effort(self.state_dir, 0o700)
        if _fcntl is None and _msvcrt is None:
            yield
            return
        fd = os.open(str(self._lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        _chmod_best_effort(self._lock_path, 0o600)
        try:
            _acquire_fd_lock(fd)
            try:
                yield
            finally:
                _release_fd_lock(fd)
        finally:
            os.close(fd)

    def _decode_payload(self, raw: dict[str, Any]) -> UiSettings:
        """Recover safely field-by-field; require an explicit valid disk `gateway_url` to retain a disk token."""
        merged = self._defaults.model_dump()
        url_explicit_valid = False
        url_failed = False
        for key in (*_EDITABLE_SETTING_FIELDS, "gateway_url", "revision"):
            if key not in raw:
                continue
            trial = dict(merged)
            raw_val = raw[key]
            if (
                key == "voice_channel"
                and isinstance(raw_val, str)
                and raw_val.strip().lower() == "gateway"
            ):
                raw_val = "local"
            trial[key] = raw_val
            try:
                validated = UiSettings.model_validate(trial)
                merged[key] = getattr(validated, key)
                if key == "gateway_url":
                    url_explicit_valid = True
            except Exception:
                if key == "gateway_url":
                    url_failed = True
                continue

        env_origin = gateway_origin_key(self._defaults.gateway_url)
        loaded_origin = gateway_origin_key(str(merged["gateway_url"]))
        disk_token = raw.get("gateway_auth_token")
        cleared_flag = bool(raw.get("auth_token_cleared", False))

        if url_explicit_valid and isinstance(disk_token, str) and disk_token.strip():
            merged["gateway_auth_token"] = disk_token.strip()
            merged["auth_token_source"] = "user"
        elif (
            url_failed
            or cleared_flag
            or loaded_origin != env_origin
            or (isinstance(disk_token, str) and disk_token.strip() and not url_explicit_valid)
        ):
            merged["gateway_auth_token"] = ""
            merged["auth_token_source"] = "cleared" if cleared_flag else "none"
        else:
            merged["gateway_auth_token"] = self._defaults.gateway_auth_token
            merged["auth_token_source"] = self._defaults.auth_token_source

        return UiSettings.model_validate(merged)

    def _load_from_disk(self) -> UiSettings:
        self._disk_stamp = self._stat_stamp()
        if self._disk_stamp is None:
            return self._defaults.model_copy(deep=True)
        try:
            raw = json.loads(self.file_path.read_text(encoding="utf-8"))
        except Exception:
            return self._defaults.model_copy(deep=True)
        if not isinstance(raw, dict):
            return self._defaults.model_copy(deep=True)
        try:
            return self._decode_payload(raw)
        except Exception:
            return self._defaults.model_copy(deep=True)

    def _persist_locked(self, settings: UiSettings) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        _chmod_best_effort(self.state_dir, 0o700)
        payload = json.dumps(settings.disk_dict(), indent=2, ensure_ascii=False).encode("utf-8")
        fd, tmp_name = tempfile.mkstemp(
            prefix=".ui_settings.", suffix=".tmp", dir=str(self.state_dir)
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
            os.replace(tmp_path, self.file_path)
            _chmod_best_effort(self.file_path, 0o600)
        except BaseException:
            with contextlib.suppress(OSError):
                tmp_path.unlink(missing_ok=True)
            raise

    def get(self) -> UiSettings:
        with self._lock:
            current_stamp = self._stat_stamp()
            if current_stamp != self._disk_stamp:
                if current_stamp is None:
                    self._settings = self._defaults.model_copy(deep=True)
                    self._disk_stamp = None
                else:
                    with self._file_lock():
                        self._settings = self._load_from_disk()
            return self._settings.model_copy(deep=True)

    def update(self, patch: UiSettingsPatch) -> UiSettings:
        with self._lock, self._file_lock():
            # Always reload from disk (including when externally deleted) so stale clients cannot
            # bypass revision checks or resurrect a deleted gateway_auth_token.
            self._settings = self._load_from_disk()
            cur = self._settings
            if patch.expected_revision is not None and patch.expected_revision != cur.revision:
                raise ValueError("stale_revision")

            data = cur.model_dump()
            patch_dict = patch.model_dump(exclude_none=True)

            old_origin = gateway_origin_key(cur.gateway_url)
            new_url = patch_dict.get("gateway_url")
            origin_changed = False
            if new_url is not None:
                _, _, _, normalized_url = parse_gateway_url(new_url)
                origin_changed = gateway_origin_key(normalized_url) != old_origin
                data["gateway_url"] = normalized_url

            supplied_token = (
                patch.gateway_auth_token.strip()
                if isinstance(patch.gateway_auth_token, str)
                else None
            )
            if supplied_token:
                origin_ref = patch.expected_gateway_url or new_url
                if not origin_ref:
                    raise ValueError("gateway_origin_required")
                expected_origin = gateway_origin_key(origin_ref)
                target_origin = gateway_origin_key(str(data["gateway_url"]))
                if expected_origin != target_origin:
                    raise ValueError("gateway_origin_mismatch")

            for field_name in _EDITABLE_SETTING_FIELDS:
                if field_name in patch_dict:
                    data[field_name] = patch_dict[field_name]

            if patch.clear_auth_token:
                data["gateway_auth_token"] = ""
                data["auth_token_source"] = "cleared"
            elif supplied_token:
                data["gateway_auth_token"] = supplied_token
                data["auth_token_source"] = "user"
            elif origin_changed:
                data["gateway_auth_token"] = ""
                data["auth_token_source"] = "cleared"

            data["revision"] = cur.revision + 1
            candidate = UiSettings.model_validate(data)
            self._persist_locked(candidate)
            self._settings = candidate
            self._disk_stamp = self._stat_stamp()
            return self._settings.model_copy(deep=True)


def _describe_action_concrete(action: DesktopAction) -> str:
    """Always expose the concrete action kind and parameters so labels cannot mask intent."""
    if action.kind is ActionKind.HOTKEY and action.keys:
        return f"hotkey {'+'.join(action.keys)}"
    if action.kind is ActionKind.TYPE_TEXT:
        preview = action.text[:48] + ("..." if len(action.text) > 48 else "")
        mode = "replace " if action.replace else ""
        return f"type_text ({mode}{len(action.text)} chars): {preview!r}"
    if action.kind is ActionKind.OPEN_APP:
        return f"open_app {action.text[:80]!r}"
    if (
        action.kind is ActionKind.DRAG
        and action.target is not None
        and action.end_target is not None
    ):
        return (
            f"drag ({action.target.x}, {action.target.y}) -> "
            f"({action.end_target.x}, {action.end_target.y})"
        )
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
    """Map run outcomes onto a closed enum so session traces never store free-form model text."""
    if completed:
        return "completed"
    low = (raw_reason or "").strip().lower()
    if low in {"cancelled", "skydive_hangup"}:
        return "cancelled"
    if has_ask:
        return "ask"
    if low == "streaming_utterance_discarded":
        return "discarded"
    if low == "max_steps_reached":
        return "max_steps"
    if "takeover" in low:
        return "takeover"
    if "protected" in low:
        return "protected_window"
    if "denied" in low:
        return "denied"
    if "blocked" in low:
        return "blocked"
    if "loop guard" in low:
        return "loop_guard"
    if low in {"duplex_silent_no_progress", "noop_without_progress", "wait_without_progress"}:
        return "no_progress"
    if low.startswith("gateway_error"):
        return "gateway_error"
    return "stopped"


class _SessionRecorder:
    """Minimal structured JSONL session trace writer (0o700 dir, 0o600 file, no raw secrets)."""

    def __init__(self, state_dir: pathlib.Path, run_id: int, goal_len: int) -> None:
        sessions_dir = state_dir / "sessions"
        sessions_dir.mkdir(parents=True, exist_ok=True)
        _chmod_best_effort(state_dir, 0o700)
        _chmod_best_effort(sessions_dir, 0o700)
        ts = int(time.time() * 1000)
        self.path = sessions_dir / f"run-{ts}-{run_id}.jsonl"
        fd = os.open(str(self.path), os.O_CREAT | os.O_WRONLY | os.O_APPEND, 0o600)
        os.close(fd)
        _chmod_best_effort(self.path, 0o600)
        self.ended = False
        self.write({"event": "run.start", "ts_ms": ts, "run_id": run_id, "goal_len": goal_len})

    def write(self, entry: dict[str, Any]) -> None:
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(line)

    def end(self, *, run_id: int, completed: bool, steps: int, reason_code: str) -> None:
        if self.ended:
            return
        self.ended = True
        self.write(
            {
                "event": "run.end",
                "ts_ms": int(time.time() * 1000),
                "run_id": run_id,
                "completed": completed,
                "steps": steps,
                "reason_code": reason_code[:80],
            }
        )


_SAFE_TRACE_ACTION_KEYS: frozenset[str] = frozenset(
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
_SAFE_TRACE_REASONS: frozenset[str] = frozenset(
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
_SAFE_TRACE_KEYS_BASE: frozenset[str] = frozenset(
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


def _trace_verbose_enabled() -> bool:
    return os.environ.get("MYSKY_TRACE_VERBOSE", "").strip().lower() in {"1", "true", "yes", "on"}


def _sanitize_trace_action(raw_action: Any, *, verbose: bool) -> dict[str, Any] | None:
    if not isinstance(raw_action, dict):
        return None
    if verbose:
        return dict(raw_action)
    clean: dict[str, Any] = {
        k: raw_action[k]
        for k in _SAFE_TRACE_ACTION_KEYS
        if k in raw_action and raw_action[k] is not None
    }
    raw_text = raw_action.get("text")
    if isinstance(raw_text, str) and raw_text:
        clean["text_len"] = len(raw_text)
    raw_reason = raw_action.get("reason")
    if isinstance(raw_reason, str) and raw_reason in _SAFE_TRACE_REASONS:
        clean["reason"] = raw_reason
    return clean


def _sanitize_trace_detail(event: dict[str, Any]) -> str | None:
    detail = event.get("detail")
    if not isinstance(detail, str) or not detail:
        return None
    if event.get("kind") == "step.error":
        return "gateway_error"
    if event.get("denied"):
        return "denied"
    if event.get("blocked"):
        return "blocked"
    if event.get("ok") is False:
        return "error"
    if detail in _SAFE_TRACE_REASONS:
        return detail
    return "ok"


def _sanitize_trace_atomic_action(raw_atomic: Any, *, verbose: bool) -> str | None:
    if not isinstance(raw_atomic, str):
        return None
    text = raw_atomic.replace("\r\n", "\n").replace("\r", "\n").strip()
    if not text:
        return None
    if verbose:
        return text
    out_lines: list[str] = []
    for line in text.split("\n"):
        stripped = line.strip()
        if not stripped:
            continue
        lower = stripped.lower()
        if lower in {"<|silent|>", "silent"}:
            out_lines.append("silent")
            continue
        if lower == "text":
            out_lines.append("text")
            continue
        try:
            cmd = parse_skydive_line(stripped)
        except ProtocolError:
            continue
        if cmd.verb is SkydiveVerb.TEXT:
            out_lines.append(f"text <{len(cmd.text)} chars>" if cmd.text else "text")
        elif cmd.verb is SkydiveVerb.CONFIRM:
            out_lines.append(f"confirm {cmd.duration_ms} {cmd.x},{cmd.y}")
        else:
            out_lines.append(cmd.to_line())
    return "\n".join(out_lines) if out_lines else None


def _sanitize_trace_event(event: dict[str, Any], *, verbose: bool) -> dict[str, Any]:
    if verbose:
        clean = {k: v for k, v in event.items() if k != "reason_code"}
        if "action" in clean:
            sanitized_act = _sanitize_trace_action(clean["action"], verbose=True)
            if sanitized_act is not None:
                clean["action"] = sanitized_act
            else:
                clean.pop("action", None)
        if "atomic_action" in clean:
            sanitized_atomic = _sanitize_trace_atomic_action(clean["atomic_action"], verbose=True)
            if sanitized_atomic is not None:
                clean["atomic_action"] = sanitized_atomic
            else:
                clean.pop("atomic_action", None)
        return clean

    clean = {k: event[k] for k in _SAFE_TRACE_KEYS_BASE if k in event and event[k] is not None}
    if "action" in event:
        sanitized_act = _sanitize_trace_action(event["action"], verbose=False)
        if sanitized_act is not None:
            clean["action"] = sanitized_act
    if "atomic_action" in event:
        sanitized_atomic = _sanitize_trace_atomic_action(event["atomic_action"], verbose=False)
        if sanitized_atomic is not None:
            clean["atomic_action"] = sanitized_atomic
    safe_detail = _sanitize_trace_detail(event)
    if safe_detail is not None:
        clean["detail"] = safe_detail
    reason_code = event.get("reason_code")
    if isinstance(reason_code, str) and reason_code:
        clean["reason"] = reason_code
    elif isinstance(event.get("reason"), str) and event["reason"] in _SAFE_TRACE_REASONS:
        clean["reason"] = event["reason"]
    return clean


_MAX_AUDIO_UTTERANCES_TRACKED = 256


@dataclass
class _AudioUtteranceRecord:
    """Single authoritative backend record for one audio utterance."""

    origin_run_id: int | None
    stop_epoch: int
    is_open: bool = True


class UiControlHub:
    """Coordinates active controller execution, HUD WebSocket clients, and confirmations."""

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
        self._base_settings = base_settings
        self._store = store
        self._virtual_runtime = virtual_runtime
        self._runtime_factory = runtime_factory
        self._local_asr_override = local_asr
        self._local_asr: ASRBackend | None = None
        self._local_asr_model_loaded: LocalAsrModel | None = None
        self._local_asr_refs: dict[int, int] = {}
        self._active_audio_sessions: dict[str, LocalAsrModel] = {}
        self._audio_utterances: dict[tuple[str, str], _AudioUtteranceRecord] = {}
        self._retired_local_asrs: dict[int, ASRBackend] = {}
        self._voice_models = VoiceModelDownloadManager(
            models_dir_getter=lambda: self.audio_settings.local_asr_model_dir,
            download_fn=voice_model_download_fn,
            on_completed=self._on_voice_model_download_completed,
            on_active_changed=self._on_voice_model_active_changed,
        )
        self._local_asr_load_lock = asyncio.Lock()
        self._local_asr_gen: int = 0
        self._pending_local_asr_prewarm: bool = False
        self._closing_retired_local_asrs: int = 0
        self._draining_close_tasks: set[asyncio.Task[None]] = set()
        self._closing_local_asr_tasks: dict[int, asyncio.Task[None]] = {}
        init_ui_settings = store.get()
        self._local_asr_desired_channel: VoiceChannel = init_ui_settings.voice_channel
        self._local_asr_desired_model: LocalAsrModel = coerce_local_asr_model(
            init_ui_settings.local_asr_model, DEFAULT_LOCAL_ASR_MODEL
        )
        self._local_asr_load_error: tuple[tuple[Any, ...], str] | None = None
        self._closed: bool = False
        self._prewarm_task: asyncio.Task[None] | None = None
        self._prewarm_model: LocalAsrModel | None = None
        self._all_prewarm_tasks: set[asyncio.Task[None]] = set()
        self._event_loop: asyncio.AbstractEventLoop | None = None
        self._hotkey_tasks: set[asyncio.Task[None]] = set()
        self._hotkey_monitor = MacOSModifierHotkeyMonitor(
            on_trigger=self._schedule_hotkey_toggle_voice,
            enable_os_tap=(not virtual_runtime and runtime_factory is None),
        )
        self._trace_verbose = (
            _trace_verbose_enabled() if trace_verbose is None else bool(trace_verbose)
        )
        self._clients: set[Any] = set()
        self._observers: set[Any] = set()
        self._task: asyncio.Task[None] | None = None
        self._draining_tasks: set[asyncio.Task[None]] = set()
        self._ready_event: asyncio.Event | None = None
        self._controller: MySkyController | None = None
        self._stuck_pointer_runtime: DesktopRuntime | None = None
        self._stuck_release_lock = asyncio.Lock()
        self._active_recorder: tuple[int, _SessionRecorder] | None = None
        self._state: Literal["idle", "running", "waiting_user"] = "idle"
        self._barge_in: bool = False
        self._goal: str = ""
        self._step: int = 0
        self._run_id: int = 0
        self._last_completed_run_id: int | None = None
        self._stop_epoch: int = 0
        self._status_seq: int = 0
        self._active_client_req_id: str | None = None
        self._cancelled_req_ids: collections.deque[str] = collections.deque(maxlen=64)
        self._invalidated_partial_keys: collections.deque[tuple[int, str]] = collections.deque(
            maxlen=128
        )
        self._invalidated_legacy_uids: collections.deque[str] = collections.deque(maxlen=128)
        self._active_partial_keys: set[tuple[int, str, str]] = set()
        self._confirm_lock = threading.Lock()
        self._pending_confirm: _PendingConfirm | None = None
        self._cached_gw_url: str = ""
        self._cached_action_format: str = "json"
        self._cached_video_stream_fps: float = 0.0
        self._cached_act_while_speaking: bool = False
        self._traces: collections.deque[dict[str, Any]] = collections.deque(maxlen=250)
        self._trace_lock = threading.Lock()
        self._trace_seq: int = 0
        self._latest_trace_run_id: int = 0
        self._latest_trace_owner: str = ""
        self._latest_trace_lines: list[str] = []
        self._latest_trace_path = self._store.state_dir / "latest_trace.jsonl"
        self._latest_trace_lock_path = self._store.state_dir / ".latest_trace.lock"
        self._capture_exclusions_lock = threading.Lock()
        self._excluded_capture_window_ids: frozenset[int] = frozenset()
        raw_env_pid = os.environ.get("MYSKY_CAPTURE_EXCLUDE_PID", "").strip()
        parsed_env_pid = (
            int(raw_env_pid)
            if raw_env_pid and raw_env_pid.isascii() and raw_env_pid.isdigit()
            else 0
        )
        self._excluded_capture_owner_pid: int | None = (
            parsed_env_pid if 1 <= parsed_env_pid <= 0x7FFFFFFF else None
        )
        self._auto_update_background = _background_updater_allowed(
            virtual_runtime=virtual_runtime,
            explicit=auto_update_background,
        )
        initial_ui = self._store.get()
        if update_manager is not None:
            self._updater = update_manager
            self._updater.configure(
                enabled=initial_ui.auto_update_enabled,
                interval_hours=initial_ui.auto_update_interval_hours,
                channel=initial_ui.auto_update_channel,
            )
        else:
            from dataclasses import replace

            merged_upd = replace(
                base_settings.update,
                enabled=initial_ui.auto_update_enabled,
                interval_hours=initial_ui.auto_update_interval_hours,
                channel=initial_ui.auto_update_channel,
            )
            self._updater = UpdateManager(
                merged_upd,
                state_dir=self._store.state_dir,
                is_busy=lambda: self.is_active() or self._voice_models.is_active(),
            )

    @property
    def updater(self) -> UpdateManager:
        return self._updater

    @property
    def build_info(self) -> BuildInfo:
        return self._updater.build_info

    def is_active(self) -> bool:
        """Return True whenever a desktop automation task is running or waiting on confirmation."""
        return self._state in {"running", "waiting_user"}

    def update_status_dict(self) -> dict[str, Any]:
        return self._updater.status_dict()

    def start_background_updater(self) -> None:
        if self._auto_update_background and not self._closed:
            self._updater.start_background()

    def _schedule_hotkey_toggle_voice(self) -> None:
        if self._closed:
            return
        loop = self._event_loop
        if loop is None or loop.is_closed():
            return
        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(self._dispatch_hotkey_toggle_voice_on_loop)

    def _dispatch_hotkey_toggle_voice_on_loop(self) -> None:
        if self._closed or not self._clients:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(self.broadcast({"type": "hotkey.toggle_voice"}))
        self._hotkey_tasks.add(task)
        task.add_done_callback(self._hotkey_tasks.discard)

    def start_native_hotkey_monitor(self) -> dict[str, Any]:
        with contextlib.suppress(RuntimeError):
            self._event_loop = asyncio.get_running_loop()
        return self.sync_native_hotkey()

    def sync_native_hotkey(self, settings: UiSettings | None = None) -> dict[str, Any]:
        cfg = settings if settings is not None else self._store.get()
        return self._hotkey_monitor.configure(
            enabled=bool(cfg.voice_hotkey_enabled),
            key=cfg.voice_hotkey,
        )

    def native_hotkey_status(self) -> dict[str, Any]:
        return self._hotkey_monitor.status()

    def set_native_hotkey_suspended(self, suspended: bool) -> dict[str, Any]:
        return self._hotkey_monitor.set_suspended(suspended)

    @property
    def latest_trace_path(self) -> pathlib.Path:
        return self._latest_trace_path

    @property
    def stop_epoch(self) -> int:
        return self._stop_epoch

    @staticmethod
    def _partial_scope_key(uid: str, audio_session_id: str | None) -> str:
        clean_uid = (uid or "").strip()[:64]
        clean_sid = (audio_session_id or "").strip()[:64]
        return f"{clean_sid}:{clean_uid}" if clean_sid else clean_uid

    def _invalidate_partial_key(self, epoch: int, scoped_key: str, *, legacy_uid: str = "") -> None:
        clean_key = (scoped_key or "").strip()[:130]
        if clean_key:
            entry = (epoch, clean_key)
            if entry not in self._invalidated_partial_keys:
                self._invalidated_partial_keys.append(entry)
        clean_legacy = (legacy_uid or "").strip()[:64]
        if clean_legacy and clean_legacy not in self._invalidated_legacy_uids:
            self._invalidated_legacy_uids.append(clean_legacy)

    def _invalidate_active_partials(
        self,
        *,
        epoch: int,
        utterance_id: str | None = None,
        audio_session_id: str | None = None,
        include_legacy_uid: bool = False,
    ) -> None:
        active_keys = set(self._active_partial_keys)
        self._active_partial_keys.clear()
        for key_epoch, skey, raw_uid in active_keys:
            self._invalidate_partial_key(
                key_epoch,
                skey,
                legacy_uid=raw_uid if include_legacy_uid or skey == raw_uid else "",
            )
            if include_legacy_uid and skey != raw_uid:
                self._invalidate_partial_key(epoch, raw_uid)
        ctrl = self._controller
        if ctrl is not None and hasattr(ctrl, "active_partial_utterance_id"):
            ctrl_uid = ctrl.active_partial_utterance_id()
            if ctrl_uid:
                already_scoped = any(
                    existing_skey == ctrl_uid or raw_uid == ctrl_uid
                    for _, existing_skey, raw_uid in active_keys
                )
                if include_legacy_uid or not already_scoped:
                    self._invalidate_partial_key(epoch, ctrl_uid, legacy_uid=ctrl_uid)
        clean_uid = (utterance_id or "").strip()[:64]
        if clean_uid:
            clean_sid = (audio_session_id or "").strip()[:64]
            skey = self._partial_scope_key(clean_uid, clean_sid)
            self._invalidate_partial_key(
                epoch,
                skey,
                legacy_uid=clean_uid if include_legacy_uid or not clean_sid else "",
            )

    def _is_partial_invalidated(
        self,
        uid: str,
        *,
        stop_epoch: int | None,
        audio_session_id: str | None,
    ) -> bool:
        clean_sid = (audio_session_id or "").strip()[:64]
        skey = self._partial_scope_key(uid, clean_sid)
        if stop_epoch is None and not clean_sid:
            return (
                uid in self._invalidated_legacy_uids
                or (self._stop_epoch, uid) in self._invalidated_partial_keys
            )
        if (self._stop_epoch, skey) in self._invalidated_partial_keys:
            return True
        if stop_epoch is None and clean_sid:
            return any(k == skey for _, k in self._invalidated_partial_keys)
        return False

    @contextlib.contextmanager
    def _trace_file_lock(self) -> Iterator[int | None]:
        self._latest_trace_path.parent.mkdir(parents=True, exist_ok=True)
        _chmod_best_effort(self._latest_trace_path.parent, 0o700)
        fd = os.open(str(self._latest_trace_lock_path), os.O_CREAT | os.O_RDWR, 0o600)
        _chmod_best_effort(self._latest_trace_lock_path, 0o600)
        try:
            _acquire_fd_lock(fd)
            try:
                yield fd
            finally:
                _release_fd_lock(fd)
        finally:
            os.close(fd)

    @staticmethod
    def _read_lock_owner(fd: int | None) -> str:
        if fd is None:
            return ""
        os.lseek(fd, 0, os.SEEK_SET)
        chunks: list[bytes] = []
        while True:
            buf = os.read(fd, 128)
            if not buf:
                break
            chunks.append(buf)
        return b"".join(chunks).decode("ascii", errors="ignore").strip()

    @staticmethod
    def _write_lock_owner(fd: int | None, owner: str) -> None:
        if fd is None:
            return
        os.lseek(fd, 0, os.SEEK_SET)
        os.ftruncate(fd, 0)
        if owner:
            os.write(fd, owner.encode("ascii"))
        os.fsync(fd)

    def _write_latest_trace_atomic(
        self, lines: list[str], *, owner: str, claim_ownership: bool
    ) -> bool:
        payload = "".join(lines)
        tmp_path = self._latest_trace_path.parent / (
            f".latest_trace.{os.getpid()}.{secrets.token_hex(6)}.tmp"
        )
        with self._trace_file_lock() as lock_fd:
            if not claim_ownership and (
                not owner
                or self._read_lock_owner(lock_fd) != owner
                or not self._latest_trace_path.exists()
            ):
                return False
            fd = os.open(str(tmp_path), os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
            try:
                _chmod_best_effort(tmp_path, 0o600)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write(payload)
                    fh.flush()
                    os.fsync(fh.fileno())
                os.replace(tmp_path, self._latest_trace_path)
                _chmod_best_effort(self._latest_trace_path, 0o600)
                if claim_ownership:
                    self._write_lock_owner(lock_fd, owner)
            except BaseException:
                with contextlib.suppress(OSError):
                    tmp_path.unlink(missing_ok=True)
                raise
        return True

    def _persist_trace_locked(self, entry: dict[str, Any]) -> None:
        if not self._trace_verbose:
            return
        kind = entry.get("kind")
        run_id = int(entry.get("run_id") or 0)
        line = json.dumps(entry, ensure_ascii=False) + "\n"
        claim = kind == "run.start"
        if claim:
            self._latest_trace_run_id = run_id
            self._latest_trace_owner = secrets.token_hex(12)
            self._latest_trace_lines = [line]
        elif run_id and run_id == self._latest_trace_run_id and self._latest_trace_owner:
            self._latest_trace_lines.append(line)
        else:
            return
        with contextlib.suppress(OSError):
            wrote = self._write_latest_trace_atomic(
                self._latest_trace_lines,
                owner=self._latest_trace_owner,
                claim_ownership=claim,
            )
            if not wrote:
                self._latest_trace_run_id = 0
                self._latest_trace_owner = ""
                self._latest_trace_lines.clear()

    def traces_list(self) -> list[dict[str, Any]]:
        with self._trace_lock:
            return list(self._traces)

    def _append_trace(self, event: dict[str, Any]) -> dict[str, Any]:
        sanitized = _sanitize_trace_event(event, verbose=self._trace_verbose)
        with self._trace_lock:
            self._trace_seq += 1
            entry: dict[str, Any] = {
                "id": self._trace_seq,
                "ts_ms": int(time.time() * 1000),
                **sanitized,
            }
            self._traces.append(entry)
            self._persist_trace_locked(entry)
            return entry

    def record_trace_sync(
        self,
        event: dict[str, Any],
        *,
        loop: asyncio.AbstractEventLoop | None = None,
    ) -> dict[str, Any]:
        entry = self._append_trace(event)
        payload = {"type": "trace.event", "event": entry}
        if loop is not None and not loop.is_closed():
            with contextlib.suppress(RuntimeError):
                asyncio.run_coroutine_threadsafe(self.broadcast(payload), loop)
        else:
            with contextlib.suppress(RuntimeError):
                asyncio.get_running_loop().create_task(self.broadcast(payload))
        return entry

    async def record_trace_async(self, event: dict[str, Any]) -> dict[str, Any]:
        entry = self._append_trace(event)
        await self.broadcast({"type": "trace.event", "event": entry})
        return entry

    async def clear_traces(self) -> None:
        with self._trace_lock:
            if self._latest_trace_path.exists() or self._latest_trace_lock_path.exists():
                with self._trace_file_lock() as lock_fd:
                    self._latest_trace_path.unlink(missing_ok=True)
                    self._write_lock_owner(lock_fd, "")
            self._traces.clear()
            self._latest_trace_run_id = 0
            self._latest_trace_owner = ""
            self._latest_trace_lines.clear()
        await self.broadcast({"type": "trace.cleared"})

    @property
    def audio_settings(self) -> AudioSettings:
        from dataclasses import replace

        ui_cfg = self._store.get()
        return replace(
            self._base_settings.audio,
            local_asr_model=ui_cfg.local_asr_model,
            denoise_mode=ui_cfg.voice_denoise_mode,
            voice_sensitivity=ui_cfg.voice_sensitivity,
        )

    def _local_asr_files_fingerprint(
        self, model: LocalAsrModel | None = None
    ) -> tuple[Any, ...] | None:
        selected = (
            coerce_local_asr_model(model, DEFAULT_LOCAL_ASR_MODEL)
            if model is not None
            else self.audio_settings.local_asr_model
        )
        return local_asr_model_fingerprint(
            self._base_settings.audio.local_asr_model_dir,
            model=selected,
        )

    def local_asr_load_error(self, model: LocalAsrModel | None = None) -> str | None:
        """Return sanitized runtime/prewarm load error if on-disk files match the failed attempt."""
        selected = (
            coerce_local_asr_model(model, DEFAULT_LOCAL_ASR_MODEL)
            if model is not None
            else self.audio_settings.local_asr_model
        )
        if self._local_asr_override is not None:
            return None
        if self._local_asr is not None and self._local_asr_model_loaded == selected:
            return None
        err_entry = self._local_asr_load_error
        if err_entry is None:
            return None
        saved_fp, detail = err_entry
        if self._local_asr_files_fingerprint(selected) != saved_fp:
            self._local_asr_load_error = None
            return None
        return detail

    def _retire_active_local_asr_sync(self) -> ASRBackend | None:
        """Synchronously detach the cached local ASR backend, returning it if idle to close."""
        old = self._local_asr
        if old is None:
            return None
        self._local_asr = None
        self._local_asr_model_loaded = None
        self._local_asr_load_error = None
        key = id(old)
        if self._local_asr_refs.get(key, 0) > 0:
            self._retired_local_asrs[key] = old
            return None
        return old

    def _has_draining_local_asr(self) -> bool:
        return (
            bool(self._retired_local_asrs)
            or self._closing_retired_local_asrs > 0
            or bool(self._draining_close_tasks)
        )

    def _maybe_trigger_pending_prewarm(self) -> None:
        if (
            self._pending_local_asr_prewarm
            and not self._has_draining_local_asr()
            and not self._local_asr_load_lock.locked()
            and not self._closed
            and self._store.get().voice_channel == "local"
        ):
            self._pending_local_asr_prewarm = False
            self.prewarm_local_asr_background()

    def _schedule_local_asr_close(self, backend: ASRBackend) -> asyncio.Task[None]:
        """Schedule a tracked close task so callers and new loads wait until worker threads exit."""
        key = id(backend)
        existing = self._closing_local_asr_tasks.get(key)
        if existing is not None and not existing.done():
            return existing
        self._closing_retired_local_asrs += 1
        task_holder: list[asyncio.Task[None]] = []

        async def _run_close() -> None:
            try:
                await _close_local_asr_no_throw(backend)
            finally:
                self._closing_retired_local_asrs = max(0, self._closing_retired_local_asrs - 1)
                done_task = task_holder[0] if task_holder else None
                if done_task is not None:
                    if self._closing_local_asr_tasks.get(key) is done_task:
                        self._closing_local_asr_tasks.pop(key, None)
                    self._draining_close_tasks.discard(done_task)
                self._maybe_trigger_pending_prewarm()

        task = asyncio.create_task(_run_close())
        task_holder.append(task)
        self._closing_local_asr_tasks[key] = task
        self._draining_close_tasks.add(task)
        return task

    def prewarm_local_asr_background(self) -> None:
        """Warm up the selected on-device ASR model in the background without blocking startup."""
        selected = self.audio_settings.local_asr_model
        if (
            self._closed
            or self._local_asr_override is not None
            or (self._local_asr is not None and self._local_asr_model_loaded == selected)
            or (
                self._prewarm_task is not None
                and not self._prewarm_task.done()
                and self._prewarm_model == selected
            )
        ):
            return
        if self._has_draining_local_asr() or self._local_asr_load_lock.locked():
            self._pending_local_asr_prewarm = True
            return
        self._pending_local_asr_prewarm = False
        if self._prewarm_task is not None and not self._prewarm_task.done():
            self._prewarm_task.cancel()
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return

        async def _prewarm() -> None:
            try:
                backend, _ = await self.acquire_local_asr(model=selected, _for_prewarm=True)
                try:
                    return
                finally:
                    await self.release_local_asr(backend)
            except asyncio.CancelledError:
                raise
            except Exception as exc:
                if "语音设置已更新" in str(exc):
                    return
                logging.getLogger(__name__).warning(
                    "Local ASR prewarm skipped: %s", _sanitize_local_asr_error(exc)
                )

        task = loop.create_task(_prewarm())
        self._all_prewarm_tasks.add(task)
        self._prewarm_task = task
        self._prewarm_model = selected

        def _clear_task(done_task: asyncio.Task[None]) -> None:
            self._all_prewarm_tasks.discard(done_task)
            if self._prewarm_task is done_task:
                self._prewarm_task = None
                self._prewarm_model = None
            self._maybe_trigger_pending_prewarm()

        task.add_done_callback(_clear_task)

    async def reconcile_local_asr(self, settings: UiSettings) -> None:
        """Retire a stale cached local ASR backend when settings switch models or disable voice."""
        if self._closed or self._local_asr_override is not None:
            return
        target_model = coerce_local_asr_model(settings.local_asr_model, DEFAULT_LOCAL_ASR_MODEL)
        settings_changed = (
            settings.voice_channel != self._local_asr_desired_channel
            or target_model != self._local_asr_desired_model
        )
        self._local_asr_desired_channel = settings.voice_channel
        self._local_asr_desired_model = target_model
        should_retire = (
            settings.voice_channel == "off"
            or (
                self._local_asr_model_loaded is not None
                and self._local_asr_model_loaded != target_model
            )
            or (self._prewarm_model is not None and self._prewarm_model != target_model)
        )
        if settings_changed or should_retire:
            self._local_asr_gen += 1
            if self._prewarm_task is not None and not self._prewarm_task.done():
                self._prewarm_task.cancel()
            self._prewarm_task = None
            self._prewarm_model = None
        old_to_close: ASRBackend | None = None
        if self._local_asr is not None and (
            settings.voice_channel == "off" or self._local_asr_model_loaded != target_model
        ):
            old_to_close = self._retire_active_local_asr_sync()
        if settings.voice_channel == "off":
            self._pending_local_asr_prewarm = False
            self._local_asr_load_error = None
        elif settings_changed or should_retire:
            self._local_asr_load_error = None
        if old_to_close is not None:
            self._schedule_local_asr_close(old_to_close)
            # Yield one loop tick so fast in-memory backends close immediately while real
            # worker-thread backends drain asynchronously without blocking PUT /api/settings.
            await asyncio.sleep(0)
        if settings.voice_channel == "local" and not self._closed:
            if self._has_draining_local_asr() or self._local_asr_load_lock.locked():
                self._pending_local_asr_prewarm = True
            else:
                self._pending_local_asr_prewarm = False
                self.prewarm_local_asr_background()

    async def acquire_local_asr(
        self,
        model: LocalAsrModel | None = None,
        *,
        _for_prewarm: bool = False,
    ) -> tuple[ASRBackend, LocalAsrModel]:
        """Acquire a ref-counted handle to the selected on-device ASR backend."""
        if self._closed:
            raise RuntimeError("UI hub is closed")
        from dataclasses import replace

        cfg = self.audio_settings
        selected = (
            coerce_local_asr_model(model, DEFAULT_LOCAL_ASR_MODEL)
            if model is not None
            else cfg.local_asr_model
        )
        if self._local_asr_override is not None:
            return self._local_asr_override, selected

        live_now = self._store.get()
        live_model_now = coerce_local_asr_model(live_now.local_asr_model, DEFAULT_LOCAL_ASR_MODEL)
        if live_model_now != selected or (not _for_prewarm and live_now.voice_channel == "off"):
            raise RuntimeError("语音设置已更新，请重新开启麦克风。")
        if self._local_asr is not None and self._local_asr_model_loaded == selected:
            key = id(self._local_asr)
            self._local_asr_refs[key] = self._local_asr_refs.get(key, 0) + 1
            return self._local_asr, selected

        try:
            async with self._local_asr_load_lock:
                while self._draining_close_tasks:
                    pending = list(self._draining_close_tasks)
                    await asyncio.gather(
                        *(asyncio.shield(t) for t in pending),
                        return_exceptions=True,
                    )
                if self._closed:
                    raise RuntimeError("UI hub is closed")
                live = self._store.get()
                live_model = coerce_local_asr_model(live.local_asr_model, DEFAULT_LOCAL_ASR_MODEL)
                if live_model != selected or (not _for_prewarm and live.voice_channel == "off"):
                    raise RuntimeError("语音设置已更新，请重新开启麦克风。")
                if _for_prewarm and self._has_draining_local_asr():
                    self._pending_local_asr_prewarm = True
                    raise RuntimeError("语音设置已更新，请重新开启麦克风。")
                if self._local_asr is not None and self._local_asr_model_loaded == selected:
                    key = id(self._local_asr)
                    self._local_asr_refs[key] = self._local_asr_refs.get(key, 0) + 1
                    return self._local_asr, selected

                if self._local_asr is not None and self._local_asr_model_loaded != selected:
                    old_to_close = self._retire_active_local_asr_sync()
                    if old_to_close is not None:
                        close_task = self._schedule_local_asr_close(old_to_close)
                        await asyncio.shield(close_task)

                if self._closed:
                    raise RuntimeError("UI hub is closed")
                gen_before = self._local_asr_gen
                live_before = self._store.get()
                live_model_before = coerce_local_asr_model(
                    live_before.local_asr_model, DEFAULT_LOCAL_ASR_MODEL
                )
                if live_model_before != selected or (
                    not _for_prewarm and live_before.voice_channel == "off"
                ):
                    raise RuntimeError("语音设置已更新，请重新开启麦克风。")

                backend = build_local_asr_backend(
                    replace(self.audio_settings, local_asr_model=selected)
                )
                try:
                    await backend.ensure_ready()
                except BaseException as exc:
                    if isinstance(exc, Exception):
                        live_err = self._store.get()
                        live_err_model = coerce_local_asr_model(
                            live_err.local_asr_model, DEFAULT_LOCAL_ASR_MODEL
                        )
                        if (
                            not self._closed
                            and self._local_asr_gen == gen_before
                            and live_err.voice_channel != "off"
                            and live_err_model == selected
                        ):
                            fp = self._local_asr_files_fingerprint(selected)
                            if fp is not None:
                                self._local_asr_load_error = (fp, _sanitize_local_asr_error(exc))
                    close_task = self._schedule_local_asr_close(backend)
                    await asyncio.shield(close_task)
                    raise

                if self._closed:
                    close_task = self._schedule_local_asr_close(backend)
                    await asyncio.shield(close_task)
                    raise RuntimeError("UI hub is closed")

                live_after = self._store.get()
                live_model_after = coerce_local_asr_model(
                    live_after.local_asr_model, DEFAULT_LOCAL_ASR_MODEL
                )
                if (
                    self._local_asr_gen != gen_before
                    or live_after.voice_channel == "off"
                    or live_model_after != selected
                ):
                    close_task = self._schedule_local_asr_close(backend)
                    await asyncio.shield(close_task)
                    raise RuntimeError("语音设置已更新，请重新开启麦克风。")

                self._local_asr_load_error = None
                self._local_asr = backend
                self._local_asr_model_loaded = selected
                key = id(backend)
                self._local_asr_refs[key] = self._local_asr_refs.get(key, 0) + 1
                return backend, selected
        finally:
            self._maybe_trigger_pending_prewarm()

    async def release_local_asr(self, backend: ASRBackend) -> None:
        """Release a session handle and close retired ASR backends once idle."""
        if backend is self._local_asr_override:
            return
        # Mutate refcount and retired registry synchronously before any await so
        # CancelledError can never skip decrementing refs or leak a retired backend.
        key = id(backend)
        to_close: ASRBackend | None = None
        remaining = max(0, self._local_asr_refs.get(key, 0) - 1)
        if remaining > 0:
            self._local_asr_refs[key] = remaining
            return
        self._local_asr_refs.pop(key, None)
        retired = self._retired_local_asrs.pop(key, None)
        if retired is not None:
            to_close = retired
        if to_close is None:
            return
        close_task = self._schedule_local_asr_close(to_close)
        await asyncio.shield(close_task)

    def register_active_audio_session(self, session_id: str, model: LocalAsrModel) -> None:
        if session_id:
            self._active_audio_sessions[session_id] = model

    def unregister_active_audio_session(self, session_id: str) -> None:
        if session_id:
            self._active_audio_sessions.pop(session_id, None)
            self.clear_audio_utterances(session_id)

    def clear_audio_utterances(self, session_id: str) -> None:
        sid = (session_id or "").strip()[:64]
        if not sid:
            return
        for key in [k for k in self._audio_utterances if k[0] == sid]:
            self._audio_utterances.pop(key, None)

    def record_audio_utterance_event(
        self,
        session_id: str,
        utt_id: Any,
        *,
        is_open: bool,
    ) -> _AudioUtteranceRecord | None:
        sid = (session_id or "").strip()[:64]
        if not sid or utt_id is None:
            return None
        uid = str(utt_id).strip()[:64]
        if not uid:
            return None
        key = (sid, uid)
        rec = self._audio_utterances.get(key)
        if rec is None:
            rec = _AudioUtteranceRecord(
                origin_run_id=self.active_run_id(),
                stop_epoch=self._stop_epoch,
                is_open=is_open,
            )
            self._audio_utterances[key] = rec
            while len(self._audio_utterances) > _MAX_AUDIO_UTTERANCES_TRACKED:
                self._audio_utterances.pop(next(iter(self._audio_utterances)))
        elif not is_open:
            rec.is_open = False
        elif not self._is_utterance_record_stale(rec):
            rec.is_open = True
        return rec

    def lookup_audio_utterance(
        self,
        utt_id: Any,
        *,
        audio_session_id: str | None = None,
    ) -> tuple[tuple[str, str], _AudioUtteranceRecord] | None:
        if utt_id is None:
            return None
        uid = str(utt_id).strip()[:64]
        if not uid:
            return None
        sid = (audio_session_id or "").strip()[:64]
        if sid:
            rec = self._audio_utterances.get((sid, uid))
            return ((sid, uid), rec) if rec is not None else None
        for key in reversed(list(self._audio_utterances.keys())):
            if key[1] == uid:
                return key, self._audio_utterances[key]
        return None

    def _is_utterance_record_stale(self, rec: _AudioUtteranceRecord) -> bool:
        """Single source of truth for whether an utterance record is stale against hub state."""
        if rec.stop_epoch != self._stop_epoch:
            return True
        active_rid = self.active_run_id()
        if rec.origin_run_id is None:
            return False
        if active_rid == rec.origin_run_id:
            return False
        return not (
            active_rid is None
            and self._last_completed_run_id is not None
            and rec.origin_run_id == self._last_completed_run_id
        )

    def is_audio_utterance_stale(
        self,
        utt_id: Any,
        *,
        audio_session_id: str | None = None,
    ) -> bool:
        found = self.lookup_audio_utterance(utt_id, audio_session_id=audio_session_id)
        if found is None:
            return False
        return self._is_utterance_record_stale(found[1])

    def _is_voice_command_stale(
        self,
        *,
        expected_stop_epoch: int | None = None,
        utterance_id: str | None = None,
        audio_session_id: str | None = None,
        origin_run_id: int | None = None,
    ) -> bool:
        """Validate voice-originated start/steer/partial commands against authoritative hub state."""
        if expected_stop_epoch is not None and expected_stop_epoch != self._stop_epoch:
            return True
        uid = (utterance_id or "").strip()[:64]
        sid = (audio_session_id or "").strip()[:64]
        if uid:
            found = self.lookup_audio_utterance(uid, audio_session_id=sid or None)
            if found is not None:
                return self._is_utterance_record_stale(found[1])
        if origin_run_id is not None:
            active_rid = self.active_run_id()
            if active_rid == origin_run_id:
                return False
            return not (
                active_rid is None
                and self._last_completed_run_id is not None
                and origin_run_id == self._last_completed_run_id
            )
        return False

    def has_open_audio_utterance(
        self,
        *,
        run_id: int | None = None,
        stop_epoch: int | None = None,
        exclude_utterance: tuple[str, str] | None = None,
    ) -> bool:
        target_run = self.active_run_id() if run_id is None else run_id
        target_epoch = self._stop_epoch if stop_epoch is None else stop_epoch
        if target_run is None:
            return False
        for key, rec in self._audio_utterances.items():
            if exclude_utterance is not None and key == exclude_utterance:
                continue
            if rec.is_open and rec.stop_epoch == target_epoch and rec.origin_run_id == target_run:
                return True
        return False

    def apply_audio_final_guard(self, payload: dict[str, Any], *, session_id: str) -> None:
        """Attach authoritative origin/epoch and suppress stale finals from ended/stopped runs."""
        found = self.lookup_audio_utterance(
            payload.get("utterance_id"), audio_session_id=session_id
        )
        if found is None:
            return
        _, rec = found
        if not bool(payload.get("chunk_truncated")):
            rec.is_open = False
        payload["stop_epoch"] = rec.stop_epoch
        payload["origin_run_id"] = rec.origin_run_id
        stale = self._is_utterance_record_stale(rec)
        if not payload.get("is_stop") and stale:
            payload["text"] = ""
            payload["suppressed"] = True
            payload["stale_after_stop"] = True
            payload["stale_from_ended_run"] = True

    def is_audio_session_using_model(self, model: LocalAsrModel) -> bool:
        return model in self._active_audio_sessions.values()

    def voice_model_download_snapshot(self) -> dict[str, Any]:
        return self._voice_models.snapshot()

    def start_voice_model_download(
        self,
        asr_model: str,
        source: str = "huggingface",
    ) -> dict[str, Any]:
        return self._voice_models.start(asr_model, source)

    def cancel_voice_model_download(self) -> tuple[bool, dict[str, Any]]:
        return self._voice_models.cancel()

    def _on_voice_model_active_changed(self) -> None:
        if self._closed:
            return
        loop = self._event_loop
        if loop is None or loop.is_closed():
            return

        def _broadcast_on_loop() -> None:
            if self._closed or not self._clients:
                return
            self._bump_status_seq()
            try:
                running_loop = asyncio.get_running_loop()
            except RuntimeError:
                return
            task = running_loop.create_task(self._broadcast_status())
            self._hotkey_tasks.add(task)
            task.add_done_callback(self._hotkey_tasks.discard)

        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(_broadcast_on_loop)

    def _on_voice_model_download_completed(self, asr_model: LocalAsrModel) -> None:
        if self._closed:
            return
        loop = self._event_loop
        if loop is None or loop.is_closed():
            self._local_asr_load_error = None
            return

        def _after_complete_on_loop() -> None:
            if self._closed:
                return
            self._local_asr_load_error = None
            live = self._store.get()
            if (
                live.voice_channel == "local"
                and coerce_local_asr_model(live.local_asr_model, DEFAULT_LOCAL_ASR_MODEL)
                == asr_model
            ):
                self.prewarm_local_asr_background()

        with contextlib.suppress(RuntimeError):
            loop.call_soon_threadsafe(_after_complete_on_loop)

    async def delete_voice_model(self, asr_model: str) -> dict[str, Any]:
        """Safely unload cached ASR backend handles (if idle) and delete the model directory."""
        if asr_model not in LOCAL_ASR_MODELS:
            raise ValueError(f"不支持的语音模型：{asr_model}")
        typed_model: LocalAsrModel = asr_model
        if self._voice_models.active_model() == typed_model:
            raise VoiceModelBusyError("该语音模型正在下载中，请先取消下载后再删除。")
        if self.is_audio_session_using_model(typed_model):
            raise VoiceModelInUseError("当前语音识别正在使用该模型，请先关闭语音后再删除。")

        if (
            self._prewarm_model == typed_model
            and self._prewarm_task is not None
            and not self._prewarm_task.done()
        ):
            self._local_asr_gen += 1
            self._prewarm_task.cancel()
            with contextlib.suppress(BaseException):
                await asyncio.shield(self._prewarm_task)

        async with self._local_asr_load_lock:
            if self._voice_models.active_model() == typed_model:
                raise VoiceModelBusyError("该语音模型正在下载中，请先取消下载后再删除。")
            if self.is_audio_session_using_model(typed_model):
                raise VoiceModelInUseError("当前语音识别正在使用该模型，请先关闭语音后再删除。")
            if self._local_asr is not None and self._local_asr_model_loaded == typed_model:
                if self._local_asr_refs.get(id(self._local_asr), 0) > 0:
                    raise VoiceModelInUseError("当前语音识别正在使用该模型，请先关闭语音后再删除。")
                self._local_asr_gen += 1
                old_to_close = self._retire_active_local_asr_sync()
                if old_to_close is not None:
                    close_task = self._schedule_local_asr_close(old_to_close)
                    await asyncio.shield(close_task)
            while self._draining_close_tasks:
                pending = list(self._draining_close_tasks)
                await asyncio.gather(*(asyncio.shield(t) for t in pending), return_exceptions=True)
            selected_now = coerce_local_asr_model(
                self._store.get().local_asr_model, DEFAULT_LOCAL_ASR_MODEL
            )
            if typed_model == selected_now:
                self._local_asr_load_error = None
            models_dir = self.audio_settings.local_asr_model_dir
            result = await asyncio.to_thread(delete_local_voice_model, typed_model, models_dir)
            self._voice_models.reset_if_terminal_for(typed_model)
            return result

    async def get_local_asr(self, model: LocalAsrModel | None = None) -> ASRBackend:
        """Return the cached on-device ASR backend, loading the selected model on first use."""
        backend, _ = await self.acquire_local_asr(model=model)
        try:
            return backend
        finally:
            await self.release_local_asr(backend)

    def active_run_id(self) -> int | None:
        """Return the active run generation when a task is in progress, else `None`."""
        return self._run_id if self._state != "idle" else None

    def last_completed_run_id(self) -> int | None:
        """Return the most recently completed run ID while idle (cleared on stop/error/new run)."""
        return self._last_completed_run_id if self._state == "idle" else None

    def update_gateway_capabilities(
        self,
        gateway_url: str,
        *,
        action_format: Any = None,
        video_stream_fps: Any = None,
        act_while_speaking: Any = None,
    ) -> bool:
        try:
            _, _, _, normalized_url = parse_gateway_url(gateway_url)
        except ValueError:
            normalized_url = (gateway_url or "").strip()
        new_fmt = _normalize_action_format(action_format)
        new_fps = _clamp_video_stream_fps(video_stream_fps)
        new_aws = act_while_speaking is True
        changed = (
            self._cached_gw_url != normalized_url
            or self._cached_action_format != new_fmt
            or self._cached_video_stream_fps != new_fps
            or self._cached_act_while_speaking != new_aws
        )
        self._cached_gw_url = normalized_url
        self._cached_action_format = new_fmt
        self._cached_video_stream_fps = new_fps
        self._cached_act_while_speaking = new_aws
        return changed

    def _bump_status_seq(self) -> int:
        self._status_seq += 1
        return self._status_seq

    def set_capture_exclusions(
        self,
        *,
        window_ids: Iterable[int] = (),
        owner_pid: int | None = None,
    ) -> tuple[list[int], int | None]:
        clean_wids = frozenset(
            int(wid)
            for wid in window_ids
            if not isinstance(wid, bool) and 1 <= int(wid) <= 0xFFFFFFFF
        )
        clean_pid = (
            int(owner_pid)
            if owner_pid is not None
            and not isinstance(owner_pid, bool)
            and 1 <= int(owner_pid) <= 0x7FFFFFFF
            else None
        )
        with self._capture_exclusions_lock:
            self._excluded_capture_window_ids = clean_wids
            self._excluded_capture_owner_pid = clean_pid
            return sorted(clean_wids), clean_pid

    def capture_exclusions(self) -> tuple[frozenset[int], frozenset[int]]:
        with self._capture_exclusions_lock:
            wids = self._excluded_capture_window_ids
            pid = self._excluded_capture_owner_pid
        if pid is not None:
            if sys.platform == "win32" and os.kill is _STDLIB_OS_KILL:
                from .runtime.win32_backend import win32_pid_is_alive

                if not win32_pid_is_alive(pid):
                    with self._capture_exclusions_lock:
                        if self._excluded_capture_owner_pid == pid:
                            self._excluded_capture_owner_pid = None
                            self._excluded_capture_window_ids = frozenset()
                    return frozenset(), frozenset()
            else:
                try:
                    os.kill(pid, 0)
                except ProcessLookupError:
                    with self._capture_exclusions_lock:
                        if self._excluded_capture_owner_pid == pid:
                            self._excluded_capture_owner_pid = None
                            self._excluded_capture_window_ids = frozenset()
                    return frozenset(), frozenset()
                except PermissionError:
                    pass
                except OSError:
                    return frozenset(), frozenset()
        return wids, (frozenset({pid}) if pid is not None else frozenset())

    def _make_runtime(self) -> DesktopRuntime:
        if self._runtime_factory is not None:
            return self._runtime_factory()
        return (
            VirtualDesktopRuntime()
            if self._virtual_runtime
            else LocalDesktopRuntime(capture_exclusions_provider=self.capture_exclusions)
        )

    def status_dict(self) -> dict[str, Any]:
        ui_cfg = self._store.get()
        with self._confirm_lock:
            pending = self._pending_confirm
            confirm_payload = (
                {
                    "request_id": pending.request_id,
                    "describe": pending.describe,
                    "reason": pending.reason,
                }
                if pending is not None and not pending.resolved
                else None
            )
        ctrl = self._controller
        if ctrl is not None and ctrl.has_active_session:
            action_format = ctrl.action_format
            video_stream_fps = ctrl.video_stream_fps
            act_while_speaking = ctrl.supports_act_while_speaking
        elif self._cached_gw_url and self._cached_gw_url == ui_cfg.gateway_url:
            action_format = self._cached_action_format
            video_stream_fps = self._cached_video_stream_fps
            act_while_speaking = self._cached_act_while_speaking
        else:
            action_format = "json"
            video_stream_fps = 0.0
            act_while_speaking = False
        return {
            "state": self._state,
            "active": self._state in {"running", "waiting_user"},
            "barge_in": self._barge_in,
            "streaming_init": bool(self._state != "idle" and self._barge_in and not self._goal),
            "stop_epoch": self._stop_epoch,
            "goal": self._goal,
            "step": self._step,
            "runtime": "virtual" if self._virtual_runtime else "desktop",
            "gateway_url": ui_cfg.gateway_url,
            "work_mode": ui_cfg.work_mode,
            "action_format": action_format,
            "video_stream_fps": video_stream_fps,
            "act_while_speaking": act_while_speaking,
            "confirmation": confirm_payload,
            "run_id": self._run_id,
            "last_completed_run_id": self.last_completed_run_id(),
            "status_seq": self._status_seq,
            "client_req_id": self._active_client_req_id,
            "voice_model_downloading": self._voice_models.is_active(),
        }

    def observer_status_dict(self) -> dict[str, Any]:
        """Minimal redacted status for read-only trace observers (no goal or gateway URL)."""
        return {
            "active": self._state != "idle",
        }

    def observer_settings_dict(self) -> dict[str, Any]:
        """Minimal redacted settings for read-only trace observers."""
        return {}

    def _observer_payload(self, payload: dict[str, Any]) -> dict[str, Any] | None:
        mtype = payload.get("type")
        if mtype in {"trace.event", "trace.cleared"}:
            return payload
        if mtype == "status":
            return {"type": "status", "status": self.observer_status_dict()}
        if mtype == "settings.updated":
            return {"type": "settings.updated", "settings": self.observer_settings_dict()}
        return None

    async def register(self, ws: Any, *, observer: bool = False) -> None:
        if self._event_loop is None:
            with contextlib.suppress(RuntimeError):
                self._event_loop = asyncio.get_running_loop()
        if observer:
            self._observers.add(ws)
            await self._send_safe(
                ws,
                {
                    "type": "snapshot",
                    "status": self.observer_status_dict(),
                    "settings": self.observer_settings_dict(),
                },
            )
            return
        self._clients.add(ws)
        await self._send_safe(
            ws,
            {
                "type": "snapshot",
                "status": self.status_dict(),
                "settings": self._store.get().public_dict(),
            },
        )

    def unregister(self, ws: Any) -> None:
        was_control = ws in self._clients
        self._clients.discard(ws)
        self._observers.discard(ws)
        if was_control and not self._clients and (self._task is not None or self._state != "idle"):
            self._invalidate_active_sync()

    async def _send_safe(self, ws: Any, payload: dict[str, Any]) -> bool:
        try:
            await asyncio.wait_for(ws.send_json(payload), timeout=5.0)
            return True
        except Exception:
            return False

    async def broadcast(self, payload: dict[str, Any]) -> None:
        dead: list[Any] = []
        for ws in list(self._clients):
            if not await self._send_safe(ws, payload):
                dead.append(ws)
        obs_payload = self._observer_payload(payload)
        if obs_payload is not None:
            for ws in list(self._observers):
                if not await self._send_safe(ws, obs_payload):
                    dead.append(ws)
        for ws in dead:
            self.unregister(ws)

    def sync_act_while_speaking_policy(self, settings: UiSettings | None = None) -> None:
        """Synchronize live partial-execution authorization onto any active controller."""
        cfg = settings if settings is not None else self._store.get()
        ctrl = self._controller
        if ctrl is not None and hasattr(ctrl, "set_act_while_speaking_enabled"):
            ctrl.set_act_while_speaking_enabled(
                bool(cfg.act_while_speaking and cfg.voice_auto_send)
            )

    def apply_live_settings(self, settings: UiSettings) -> None:
        """Apply hot-switchable settings immediately to any active controller."""
        ctrl = self._controller
        if ctrl is not None:
            ctrl.set_ax_tree_enabled(settings.use_ax_tree)
            ctrl.set_window_protection(
                protect_sensitive_windows=settings.protect_sensitive_windows,
                protect_system_settings=settings.protect_system_settings,
                protected_titles=tuple(settings.protected_titles),
            )
        self.sync_act_while_speaking_policy(settings)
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

    def _deny_pending_confirm_sync(self) -> tuple[str, _PendingConfirm] | None:
        with self._confirm_lock:
            pending = self._pending_confirm
            if pending is None or pending.resolved:
                self._pending_confirm = None
                return None
            pending.resolved = True
            pending.approved = False
            pending.broadcasted_resolved = True
            self._pending_confirm = None
            pending.event.set()
            return pending.request_id, pending

    def _invalidate_active_sync(
        self,
        *,
        release_task_lock: bool = True,
    ) -> tuple[asyncio.Task[None] | None, bool, str | None]:
        """Synchronously cancel active controller/task and bump generation on the event loop."""
        had_active = (self._task is not None and not self._task.done()) or self._state != "idle"
        self._run_id += 1
        self._last_completed_run_id = None
        denied = self._deny_pending_confirm_sync()
        ctrl = self._controller
        task = self._task
        ready = self._ready_event
        active_rec = self._active_recorder
        prev_step = self._step
        self._controller = None
        self._task = None
        self._ready_event = None
        self._active_recorder = None
        self._state = "idle"
        self._barge_in = False
        self._goal = ""
        self._step = 0
        self._active_client_req_id = None
        self._active_partial_keys.clear()
        self._bump_status_seq()
        if active_rec is not None and (task is None or task.done()):
            rec_run_id, rec = active_rec
            with contextlib.suppress(OSError):
                rec.end(
                    run_id=rec_run_id, completed=False, steps=prev_step, reason_code="cancelled"
                )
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
        return task, had_active, (denied[0] if denied else None)

    def resolve_confirm(self, request_id: Any, approved: Any) -> bool:
        """Atomically resolve a pending confirmation with strict type & exact-ID validation."""
        if not isinstance(request_id, str) or not request_id.strip():
            return False
        if not isinstance(approved, bool):
            return False
        with self._confirm_lock:
            pending = self._pending_confirm
            if pending is None or pending.resolved:
                return False
            if pending.request_id != request_id or pending.run_id != self._run_id:
                return False
            pending.resolved = True
            pending.approved = approved
            self._pending_confirm = None
            pending.event.set()
            return True

    async def _enter_waiting_confirm(self, run_id: int, pending: _PendingConfirm) -> None:
        """Event-loop-only state transition avoiding worker-thread TOCTOU races."""
        if run_id != self._run_id or pending.resolved:
            return
        self._state = "waiting_user"
        self._bump_status_seq()
        await self.broadcast(
            {
                "type": "confirm.request",
                "request_id": pending.request_id,
                "describe": pending.describe,
                "reason": pending.reason,
                "status": self.status_dict(),
            }
        )

    async def _broadcast_status(self) -> None:
        await self.broadcast({"type": "status", "status": self.status_dict()})

    async def _broadcast_confirm_resolved(self, request_id: str, approved: bool) -> None:
        await self.broadcast(
            {
                "type": "confirm.resolved",
                "request_id": request_id,
                "approved": approved,
                "status": self.status_dict(),
            }
        )

    @staticmethod
    def _normalize_req_id(raw: str | None) -> str | None:
        if isinstance(raw, str) and raw.strip():
            return raw.strip()[:80]
        return None

    async def _leave_waiting_confirm(
        self, run_id: int, pending: _PendingConfirm, approved: bool
    ) -> None:
        if run_id == self._run_id and self._state == "waiting_user":
            self._state = "running"
        with self._confirm_lock:
            if pending.broadcasted_resolved:
                return
            pending.broadcasted_resolved = True
        self._bump_status_seq()
        await self._broadcast_confirm_resolved(pending.request_id, approved)

    def _make_confirm_callback(
        self, loop: asyncio.AbstractEventLoop, run_id: int
    ) -> Callable[[DesktopAction, str], bool]:
        def _confirm(action: DesktopAction, reason: str) -> bool:
            if run_id != self._run_id:
                return False
            req_id = f"cfm-{secrets.token_hex(6)}"
            describe = _describe_action_concrete(action)
            pending = _PendingConfirm(
                request_id=req_id, run_id=run_id, describe=describe, reason=reason
            )
            with self._confirm_lock:
                if run_id != self._run_id:
                    return False
                self._pending_confirm = pending
            asyncio.run_coroutine_threadsafe(self._enter_waiting_confirm(run_id, pending), loop)
            signaled = pending.event.wait(timeout=60.0)
            with self._confirm_lock:
                if not pending.resolved:
                    pending.resolved = True
                    pending.approved = False
                if self._pending_confirm is pending:
                    self._pending_confirm = None
                approved = bool(signaled and pending.approved and run_id == self._run_id)
            asyncio.run_coroutine_threadsafe(
                self._leave_waiting_confirm(run_id, pending, approved), loop
            )
            return approved

        return _confirm

    def _make_session_recorder(
        self, ui_cfg: UiSettings, run_id: int, goal_len: int
    ) -> _SessionRecorder | None:
        if not ui_cfg.record_session:
            return None
        with contextlib.suppress(OSError):
            return _SessionRecorder(self._store.state_dir, run_id, goal_len)
        return None

    def _build_step_callback(
        self,
        loop: asyncio.AbstractEventLoop,
        run_id: int,
        last_ask: list[str],
        recorder: _SessionRecorder | None,
        executed_steps: list[int] | None = None,
        speculative_action_ids: set[str] | None = None,
    ) -> Callable[[int, DesktopAction, ExecutionReceipt], None]:
        def _on_step(step: int, action: DesktopAction, receipt: ExecutionReceipt) -> None:
            if executed_steps is not None:
                executed_steps[0] = max(executed_steps[0], int(step))
            is_speculative = bool(
                speculative_action_ids is not None and receipt.action_id in speculative_action_ids
            )
            if recorder is not None:
                rec_entry: dict[str, Any] = {
                    "event": "step",
                    "ts_ms": int(time.time() * 1000),
                    "run_id": run_id,
                    "step": step,
                    "action_kind": action.kind.value,
                    "target": [action.target.x, action.target.y]
                    if action.target is not None
                    else None,
                    "keys": list(action.keys) if action.keys else None,
                    "ok": receipt.ok,
                    "blocked": receipt.blocked,
                    "denied": receipt.denied,
                    "latency_ms": round(receipt.latency_ms, 2),
                }
                if is_speculative:
                    rec_entry["speculative"] = True
                with contextlib.suppress(OSError):
                    recorder.write(rec_entry)
            if run_id != self._run_id:
                return
            self._step = step
            if v32_control(action) == "confirm":
                detail = (action.reason or "").strip()
                confirm_text = f"等待确认：{detail}" if detail else "等待确认：下一步高风险操作"
                asyncio.run_coroutine_threadsafe(
                    self.broadcast(
                        {
                            "type": "notice",
                            "kind": "ask",
                            "step": step,
                            "text": confirm_text,
                            "ok": True,
                        }
                    ),
                    loop,
                )
                return
            if action.kind is ActionKind.ASK:
                last_ask.append(action.reason or "需要你补充信息或确认下一步")
            if action.kind in {ActionKind.DONE, ActionKind.ASK, ActionKind.NOOP}:
                return
            desc = _describe_action_concrete(action)
            notice_payload: dict[str, Any] = {
                "type": "notice",
                "kind": "action",
                "step": step,
                "text": f"边说边动 · {desc}" if is_speculative else desc,
                "ok": receipt.ok,
            }
            if is_speculative:
                notice_payload["speculative"] = True
            asyncio.run_coroutine_threadsafe(self.broadcast(notice_payload), loop)

        return _on_step

    async def _broadcast_pointer_stuck_notice(self, text: str = "pointer_release_failed") -> None:
        await self.broadcast({"type": "notice", "kind": "error", "text": text, "ok": False})

    async def _clear_stuck_pointer_runtime(self) -> bool:
        """Release any held/stuck pointer retained from a prior run before starting new work."""
        async with self._stuck_release_lock:
            stuck_rt = self._stuck_pointer_runtime
            if stuck_rt is None:
                return True
            failed = False
            try:
                await asyncio.to_thread(stuck_rt.release_held_pointer)
            except PointerStuck:
                failed = True
            if failed or stuck_rt.pointer_stuck or stuck_rt.held_pointer is not None:
                await self._broadcast_pointer_stuck_notice()
                return False
            self._stuck_pointer_runtime = None
            return True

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
        if self._is_voice_command_stale(
            expected_stop_epoch=expected_stop_epoch,
            utterance_id=utterance_id,
            audio_session_id=audio_session_id,
            origin_run_id=origin_run_id,
        ):
            return False
        if not self._updater.acquire_task_lock():
            await self.broadcast(
                {
                    "type": "notice",
                    "text": "MySky 正在应用更新，请等待更新完成后再启动任务。",
                    "ok": False,
                }
            )
            return False
        started_task = False
        try:
            clean_goal = (goal or "").strip()
            if not clean_goal and not start_in_barge_in:
                if not self.is_active():
                    self._updater.release_task_lock()
                return False
            clean_req_id = self._normalize_req_id(client_req_id)
            if clean_req_id is not None and clean_req_id in self._cancelled_req_ids:
                if not self.is_active():
                    self._updater.release_task_lock()
                return False

            entry_stop_epoch = self._stop_epoch
            if self._closed or not await self._clear_stuck_pointer_runtime():
                if not self.is_active():
                    self._updater.release_task_lock()
                return False
            if (
                self._stop_epoch != entry_stop_epoch
                or self._closed
                or (clean_req_id is not None and clean_req_id in self._cancelled_req_ids)
                or self._is_voice_command_stale(
                    expected_stop_epoch=expected_stop_epoch,
                    utterance_id=utterance_id,
                    audio_session_id=audio_session_id,
                    origin_run_id=origin_run_id,
                )
            ):
                if not self.is_active():
                    self._updater.release_task_lock()
                return False

            if (
                not start_in_barge_in
                and clean_goal
                and self._state != "idle"
                and self._barge_in
                and not self._goal
                and self._controller is not None
            ):
                # Seamless handoff from an idle-started `streaming_init` run when the final
                # transcript arrives via `task.start` before `status(active=True)` reaches HUD.
                if clean_req_id is not None:
                    self._active_client_req_id = clean_req_id
                if await self.steer_goal(
                    clean_goal,
                    expected_stop_epoch=expected_stop_epoch,
                    utterance_id=utterance_id,
                    audio_session_id=audio_session_id,
                    origin_run_id=origin_run_id,
                ):
                    return True

            prev_task, _, denied_req = self._invalidate_active_sync(release_task_lock=False)
            prev_tasks = tuple(
                t for t in ({prev_task} | self._draining_tasks) if t is not None and not t.done()
            )
            run_id = self._run_id
            self._active_client_req_id = clean_req_id
            loop = asyncio.get_running_loop()
            ui_cfg = self._store.get()
            app_cfg = ui_cfg.to_app_settings(self._base_settings)
            last_ask: list[str] = []
            executed_steps: list[int] = [0]
            run_end_emitted: list[bool] = [False]
            speculative_action_ids: set[str] = set()
            t_run_start = time.perf_counter()
            recorder = self._make_session_recorder(ui_cfg, run_id, len(clean_goal))

            def _on_barge_in_change(active: bool) -> None:
                async def _sync() -> None:
                    if run_id != self._run_id or self._barge_in == active:
                        return
                    self._barge_in = active
                    self._bump_status_seq()
                    await self._broadcast_status()

                asyncio.run_coroutine_threadsafe(_sync(), loop)

            def _on_capabilities_change(caps: dict[str, Any]) -> None:
                async def _sync_caps() -> None:
                    if run_id != self._run_id:
                        return
                    self.update_gateway_capabilities(
                        ui_cfg.gateway_url,
                        action_format=caps.get("action_format"),
                        video_stream_fps=caps.get("video_stream_fps"),
                        act_while_speaking=caps.get("act_while_speaking"),
                    )
                    self._bump_status_seq()
                    await self._broadcast_status()

                asyncio.run_coroutine_threadsafe(_sync_caps(), loop)

            def _on_trace(ev: dict[str, Any]) -> None:
                if ev.get("speculative") is True:
                    aid = ev.get("action_id")
                    if isinstance(aid, str) and aid:
                        speculative_action_ids.add(aid)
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
                app_cfg,
                confirm_callback=self._make_confirm_callback(loop, run_id),
                on_step=self._build_step_callback(
                    loop, run_id, last_ask, recorder, executed_steps, speculative_action_ids
                ),
                on_barge_in_change=_on_barge_in_change,
                on_capabilities_change=_on_capabilities_change,
                on_trace=_on_trace,
            )
            if hasattr(controller, "set_act_while_speaking_enabled"):
                controller.set_act_while_speaking_enabled(
                    bool(ui_cfg.act_while_speaking and ui_cfg.voice_auto_send)
                )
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
                    t_run_start,
                    start_in_barge_in=start_in_barge_in,
                )
            )
            self._controller = controller
            self._task = task
            self._ready_event = ready_event
            self._active_recorder = (run_id, recorder) if recorder is not None else None
            started_task = True
        except BaseException:
            if not started_task and not self.is_active():
                self._updater.release_task_lock()
            raise

        def _ensure_run_closed(
            _t: asyncio.Task[None],
            rec: _SessionRecorder | None = recorder,
            rid: int = run_id,
            steps_ref: list[int] = executed_steps,
            emitted_ref: list[bool] = run_end_emitted,
            started_at: float = t_run_start,
        ) -> None:
            if rec is not None:
                with contextlib.suppress(OSError):
                    rec.end(
                        run_id=rid,
                        completed=False,
                        steps=steps_ref[0],
                        reason_code="cancelled",
                    )
            if not emitted_ref[0]:
                emitted_ref[0] = True
                with contextlib.suppress(Exception):
                    self.record_trace_sync(
                        {
                            "kind": "run.end",
                            "run_id": rid,
                            "completed": False,
                            "steps": steps_ref[0],
                            "reason": "cancelled",
                            "reason_code": "cancelled",
                            "elapsed_ms": round((time.perf_counter() - started_at) * 1000.0, 1),
                        },
                        loop=loop,
                    )

        task.add_done_callback(_ensure_run_closed)
        self._state = "running"
        self._barge_in = bool(start_in_barge_in)
        self._goal = clean_goal
        self._step = 0
        if start_in_barge_in and utterance_id is not None:
            found_utt = self.lookup_audio_utterance(utterance_id, audio_session_id=audio_session_id)
            if found_utt is not None:
                found_utt[1].origin_run_id = run_id
        self._bump_status_seq()

        if denied_req:
            await self._broadcast_confirm_resolved(denied_req, False)
        await self._broadcast_status()
        still_current = self._run_id == run_id and self._ready_event is ready_event
        ready_event.set()
        return still_current

    async def stop_goal(
        self, reason: str = "stopped_by_user", *, cancel_req_id: str | None = None
    ) -> bool:
        clean_cancel_id = self._normalize_req_id(cancel_req_id)
        if clean_cancel_id is not None:
            if clean_cancel_id not in self._cancelled_req_ids:
                self._cancelled_req_ids.append(clean_cancel_id)
            if self._active_client_req_id != clean_cancel_id:
                return False
        old_epoch = self._stop_epoch
        self._stop_epoch += 1
        self._invalidate_active_partials(epoch=old_epoch, include_legacy_uid=True)
        task, had_active, denied_req = self._invalidate_active_sync()
        if task is not None:
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(asyncio.shield(task), timeout=0.20)
        elif self._draining_tasks:
            draining = [t for t in list(self._draining_tasks) if not t.done()]
            if draining:
                with contextlib.suppress(BaseException):
                    await asyncio.wait_for(
                        asyncio.gather(
                            *(asyncio.shield(t) for t in draining),
                            return_exceptions=True,
                        ),
                        timeout=0.20,
                    )
        cleared_stuck = False
        if not had_active and self._stuck_pointer_runtime is not None:
            cleared_stuck = await self._clear_stuck_pointer_runtime()
            if cleared_stuck:
                await self.broadcast(
                    {
                        "type": "notice",
                        "kind": "info",
                        "text": f"已释放残留按键（{reason}）",
                        "ok": True,
                    }
                )
        if denied_req:
            await self._broadcast_confirm_resolved(denied_req, False)
        if had_active and self._stuck_pointer_runtime is None:
            await self.broadcast(
                {
                    "type": "notice",
                    "kind": "info",
                    "text": f"已停止当前操作（{reason}）",
                    "ok": False,
                }
            )
        await self._broadcast_status()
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
        """Pause the active task for live voice interruption without killing the run."""
        ctrl = self._controller
        if ctrl is None or self._state == "idle":
            return False
        if self._is_voice_command_stale(
            expected_stop_epoch=expected_stop_epoch,
            utterance_id=utterance_id,
            audio_session_id=audio_session_id,
            origin_run_id=origin_run_id,
        ):
            return False
        if not ctrl.barge_in():
            return False
        self._barge_in = True
        denied = self._deny_pending_confirm_sync()
        if self._state == "waiting_user":
            self._state = "running"
        self._bump_status_seq()
        if denied is not None:
            await self._broadcast_confirm_resolved(denied[0], False)
        await self._broadcast_status()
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
        """Pin an active barge-in pause (disabling auto-resume) for the matching run."""
        ctrl = self._controller
        if ctrl is None or self._state == "idle" or not self._barge_in:
            return False
        if require_run_id and run_id is None:
            return False
        if run_id is not None and run_id != self._run_id:
            return False
        if self._is_voice_command_stale(
            expected_stop_epoch=expected_stop_epoch,
            utterance_id=utterance_id,
            audio_session_id=audio_session_id,
            origin_run_id=origin_run_id,
        ):
            return False
        clean_reason = (reason or "error").strip().lower() or "error"
        invalidate_partials = clean_reason != "speech"
        if invalidate_partials:
            self._invalidate_active_partials(
                epoch=self._stop_epoch,
                utterance_id=utterance_id,
                audio_session_id=audio_session_id,
            )
        if not self._goal:
            # Never wedge an unpromoted empty `streaming_init` run in held barge-in.
            await self.resume_after_barge_in()
            return False
        if invalidate_partials:
            try:
                return bool(ctrl.hold_barge_in(invalidate_partials=True))
            except TypeError:
                return bool(ctrl.hold_barge_in())
        return bool(ctrl.hold_barge_in())

    async def resume_after_barge_in(self) -> bool:
        """Resume an active task paused by `barge_in()`."""
        ctrl = self._controller
        if ctrl is None or not self._barge_in:
            return False
        resumed = ctrl.resume_after_barge_in()
        self._barge_in = False
        self._bump_status_seq()
        await self._broadcast_status()
        return resumed

    async def partial_steer(
        self,
        text: str,
        *,
        utterance_id: str,
        stop_epoch: int | None = None,
        audio_session_id: str | None = None,
    ) -> bool:
        """Forward a live streaming partial utterance for speculative execution (active or idle)."""
        clean = (text or "").strip()
        uid = (utterance_id or "").strip()[:64]
        clean_sid = (audio_session_id or "").strip()[:64]
        if not clean or not uid:
            return False
        if self._is_voice_command_stale(
            expected_stop_epoch=stop_epoch,
            utterance_id=uid,
            audio_session_id=clean_sid or None,
        ):
            return False
        if self._is_partial_invalidated(uid, stop_epoch=stop_epoch, audio_session_id=clean_sid):
            return False
        ui_cfg = self._store.get()
        if not ui_cfg.act_while_speaking or not ui_cfg.voice_auto_send:
            return False
        found = self.lookup_audio_utterance(uid, audio_session_id=clean_sid or None)
        rec = found[1] if found is not None else None
        effective_epoch = rec.stop_epoch if rec is not None else stop_epoch
        skey = self._partial_scope_key(uid, clean_sid)
        ctrl = self._controller
        if ctrl is not None and self._state != "idle":
            if not self._barge_in:
                return False
            accepted = ctrl.partial_steer(clean, utterance_id=skey)
            if accepted:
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
            expected_stop_epoch=effective_epoch,
            utterance_id=uid,
            audio_session_id=clean_sid or None,
        )
        if (
            not started
            or self._controller is None
            or self._stop_epoch != epoch_before
            or self._is_partial_invalidated(uid, stop_epoch=stop_epoch, audio_session_id=clean_sid)
        ):
            return False
        live_cfg = self._store.get()
        if not live_cfg.act_while_speaking or not live_cfg.voice_auto_send:
            await self.resume_after_barge_in()
            return False
        accepted = self._controller.partial_steer(clean, utterance_id=skey)
        if accepted:
            self._active_partial_keys.add((self._stop_epoch, skey, uid))
            # Atomically bind ONLY this utterance to the newly spawned streaming_init run.
            if rec is not None and self._run_id > 0:
                rec.origin_run_id = self._run_id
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
        """Live-steer the active task in-place, seamlessly falling back to `start_goal()` if idle."""
        clean = (text or "").strip()
        if not clean:
            return False
        if self._is_voice_command_stale(
            expected_stop_epoch=expected_stop_epoch,
            utterance_id=utterance_id,
            audio_session_id=audio_session_id,
            origin_run_id=origin_run_id,
        ):
            return False
        ctrl = self._controller
        if ctrl is None or self._state == "idle" or not ctrl.steer_goal(clean):
            return await self.start_goal(
                clean,
                expected_stop_epoch=expected_stop_epoch,
                utterance_id=utterance_id,
                audio_session_id=audio_session_id,
                origin_run_id=origin_run_id,
            )
        was_streaming_init = not self._goal
        clean_uid = (utterance_id or "").strip()[:64]
        clean_sid = (audio_session_id or "").strip()[:64]
        exclude_key = (clean_sid, clean_uid) if clean_sid and clean_uid else None
        self._barge_in = bool(
            self.has_open_audio_utterance(
                run_id=self._run_id,
                stop_epoch=self._stop_epoch,
                exclude_utterance=exclude_key,
            )
            and ctrl.barge_in()
        )
        denied = self._deny_pending_confirm_sync()
        if self._state == "waiting_user":
            self._state = "running"
        self._goal = clean
        if was_streaming_init and self._trace_verbose:
            self.record_trace_sync(
                {"kind": "run.goal", "run_id": self._run_id, "goal": clean},
                loop=asyncio.get_running_loop(),
            )
        if self._active_recorder is not None:
            rec_run_id, rec = self._active_recorder
            if rec_run_id == self._run_id:
                with contextlib.suppress(OSError):
                    rec.write(
                        {
                            "event": "goal.steer",
                            "ts_ms": int(time.time() * 1000),
                            "run_id": rec_run_id,
                            "steer_len": len(clean),
                        }
                    )
        self._bump_status_seq()
        if denied is not None:
            await self._broadcast_confirm_resolved(denied[0], False)
        await self._broadcast_status()
        if not was_streaming_init:
            await self.broadcast(
                {
                    "type": "notice",
                    "kind": "action",
                    "step": self._step,
                    "text": f"已按新指令调整：{clean}",
                    "ok": True,
                }
            )
        return True

    async def _broadcast_run_outcome(self, summary: Any, last_ask: list[str]) -> None:
        if (summary.reason or "").startswith("pointer_release_failed"):
            await self._broadcast_pointer_stuck_notice(summary.reason)
        elif summary.completed:
            await self.broadcast(
                {
                    "type": "notice",
                    "kind": "done",
                    "text": summary.reason or "已完成",
                    "ok": True,
                }
            )
        elif (summary.reason or "").strip().lower() == "skydive_hangup":
            await self.broadcast(
                {
                    "type": "notice",
                    "kind": "info",
                    "text": "已取消当前操作（skydive_hangup）",
                    "ok": False,
                }
            )
        elif last_ask:
            await self.broadcast(
                {"type": "notice", "kind": "ask", "text": last_ask[-1], "ok": True}
            )
        elif summary.reason not in {"cancelled", "streaming_utterance_discarded"}:
            await self.broadcast(
                {"type": "notice", "kind": "error", "text": summary.reason, "ok": False}
            )

    async def _finalize_worker_run(self, run_id: int, *, completed: bool = False) -> None:
        if run_id != self._run_id:
            return
        denied = self._deny_pending_confirm_sync()
        self._last_completed_run_id = run_id if completed else None
        self._state = "idle"
        self._barge_in = False
        self._active_client_req_id = None
        self._active_partial_keys.clear()
        self._controller = None
        self._task = None
        self._ready_event = None
        if self._active_recorder is not None and self._active_recorder[0] == run_id:
            self._active_recorder = None
        self._updater.release_task_lock()
        self._bump_status_seq()
        if denied is not None:
            await self._broadcast_confirm_resolved(denied[0], False)
        await self._broadcast_status()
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
        end_completed = False
        end_steps = 0
        end_reason = "cancelled"
        end_reason_detail = "cancelled"
        outcome_locked = False
        stuck_notice_sent = False
        entry_stop_epoch = self._stop_epoch
        started_at = t_run_start if t_run_start is not None else time.perf_counter()
        prev_tasks: tuple[asyncio.Task[None], ...] = (
            ()
            if prev_task is None
            else (prev_task,)
            if isinstance(prev_task, asyncio.Task)
            else tuple(prev_task)
        )
        try:
            for prev in prev_tasks:
                if prev.done():
                    continue
                try:
                    await asyncio.shield(prev)
                except asyncio.CancelledError:
                    if run_id != self._run_id or self._controller is not controller:
                        raise
                    if not prev.done():
                        raise
                except Exception:
                    pass
            await ready_event.wait()
            if run_id != self._run_id or self._controller is not controller:
                return
            entry_stop_epoch = self._stop_epoch
            if self._closed or not await self._clear_stuck_pointer_runtime():
                end_completed = False
                end_reason = "pointer_release_failed"
                end_reason_detail = "pointer_release_failed"
                outcome_locked = True
                stuck_notice_sent = True
                return
            if (
                self._stop_epoch != entry_stop_epoch
                or self._closed
                or run_id != self._run_id
                or self._controller is not controller
            ):
                return
            live_cfg = self._store.get()
            if hasattr(controller, "set_act_while_speaking_enabled"):
                controller.set_act_while_speaking_enabled(
                    bool(live_cfg.act_while_speaking and live_cfg.voice_auto_send)
                )
            if start_in_barge_in:
                summary = await controller.run_goal(
                    goal,
                    gateway_url=ui_cfg.gateway_url,
                    start_in_barge_in=True,
                )
            else:
                summary = await controller.run_goal(goal, gateway_url=ui_cfg.gateway_url)
            end_completed = summary.completed
            end_steps = max(int(summary.steps), steps_box[0])
            end_reason_detail = summary.reason or ("done" if summary.completed else "failed")
            end_reason = _classify_end_reason_code(
                completed=summary.completed, has_ask=bool(last_ask), raw_reason=summary.reason
            )
            outcome_locked = True
            if recorder is not None:
                with contextlib.suppress(OSError):
                    recorder.end(
                        run_id=run_id,
                        completed=end_completed,
                        steps=end_steps,
                        reason_code=end_reason,
                    )
            if run_id == self._run_id:
                if (summary.reason or "").startswith("pointer_release_failed"):
                    stuck_notice_sent = True
                await self._broadcast_run_outcome(summary, last_ask)
        except asyncio.CancelledError:
            if not outcome_locked:
                controller.cancel()
                end_completed = False
                end_steps = steps_box[0]
                end_reason = "cancelled"
                end_reason_detail = "cancelled"
            raise
        except Exception as exc:
            if not outcome_locked:
                end_completed = False
                end_steps = steps_box[0]
                ctrl_rt = getattr(controller, "runtime", None)
                is_stuck_exc = isinstance(exc, PointerStuck) or bool(
                    ctrl_rt is not None and getattr(ctrl_rt, "pointer_stuck", False)
                )
                if is_stuck_exc:
                    raw = str(exc)
                    stuck_msg = (
                        raw
                        if raw.startswith("pointer_release_failed")
                        else f"pointer_release_failed:{type(exc).__name__}"
                    )
                    end_reason = "pointer_release_failed"
                    end_reason_detail = stuck_msg
                    notice_text = stuck_msg
                else:
                    end_reason = f"error:{type(exc).__name__}"
                    end_reason_detail = f"执行连接异常：{type(exc).__name__}: {exc}"
                    notice_text = f"执行连接异常：{type(exc).__name__}"
                if run_id == self._run_id:
                    if is_stuck_exc:
                        stuck_notice_sent = True
                    await self.broadcast(
                        {
                            "type": "notice",
                            "kind": "error",
                            "text": notice_text,
                            "ok": False,
                        }
                    )
        finally:
            if not outcome_locked:
                with contextlib.suppress(BaseException):
                    await controller.await_pending_dispatch_reconcile(timeout=5.0)
                end_steps = max(end_steps, steps_box[0])
            ctrl_rt = getattr(controller, "runtime", None)
            if ctrl_rt is not None and (
                getattr(ctrl_rt, "pointer_stuck", False)
                or getattr(ctrl_rt, "held_pointer", None) is not None
            ):
                self._stuck_pointer_runtime = ctrl_rt
                if not stuck_notice_sent:
                    end_completed = False
                    end_reason = "pointer_release_failed"
                    end_reason_detail = "pointer_release_failed"
                    stuck_notice_sent = True
                    with contextlib.suppress(BaseException):
                        await self._broadcast_pointer_stuck_notice()
            if recorder is not None:
                with contextlib.suppress(OSError):
                    recorder.end(
                        run_id=run_id,
                        completed=end_completed,
                        steps=end_steps,
                        reason_code=end_reason,
                    )
            if not run_end_box[0]:
                run_end_box[0] = True
                with contextlib.suppress(Exception):
                    await self.record_trace_async(
                        {
                            "kind": "run.end",
                            "run_id": run_id,
                            "completed": end_completed,
                            "steps": end_steps,
                            "reason": end_reason_detail,
                            "reason_code": end_reason,
                            "elapsed_ms": round((time.perf_counter() - started_at) * 1000.0, 1),
                        }
                    )
            await self._finalize_worker_run(
                run_id,
                completed=bool(end_completed and self._stop_epoch == entry_stop_epoch),
            )

    async def close(self) -> None:
        self._closed = True
        self._hotkey_monitor.stop()
        await asyncio.to_thread(self._voice_models.shutdown, 5.0)
        for htask in list(self._hotkey_tasks):
            if not htask.done():
                htask.cancel()
        self._hotkey_tasks.clear()
        await self._updater.stop_background()
        self._local_asr_gen += 1
        self._pending_local_asr_prewarm = False
        self._prewarm_task = None
        self._prewarm_model = None
        prewarms = [t for t in list(self._all_prewarm_tasks) if not t.done()]
        for prewarm in prewarms:
            prewarm.cancel()
        if prewarms:
            await asyncio.gather(*prewarms, return_exceptions=True)
        await self.stop_goal("shutdown")
        self._updater.release_task_lock()
        draining = [t for t in self._draining_tasks if not t.done()]
        if draining:
            with contextlib.suppress(BaseException):
                await asyncio.wait_for(
                    asyncio.gather(*(asyncio.shield(t) for t in draining), return_exceptions=True),
                    timeout=2.0,
                )
        asrs_to_close: list[ASRBackend] = []
        if self._local_asr is not None:
            asrs_to_close.append(self._local_asr)
            self._local_asr = None
            self._local_asr_model_loaded = None
        if self._retired_local_asrs:
            asrs_to_close.extend(self._retired_local_asrs.values())
            self._retired_local_asrs.clear()
        self._local_asr_refs.clear()
        for asr_obj in asrs_to_close:
            self._schedule_local_asr_close(asr_obj)
        while self._draining_close_tasks:
            pending = list(self._draining_close_tasks)
            await asyncio.gather(*pending, return_exceptions=True)


_SETTINGS_CONFLICT_DETAILS: dict[str, str] = {
    "gateway_origin_mismatch": "Gateway origin changed; re-enter token for the new gateway.",
    "gateway_origin_required": (
        "Submitting gateway_auth_token requires gateway_url or expected_gateway_url."
    ),
    "stale_revision": "Settings were updated elsewhere; please review and retry.",
}

_UNBUILT_FRONTEND_HTML = (
    "<!doctype html><html><body><h3>MySky Desktop Frontend Not Built</h3>"
    "<p>Run <code>cd desktop &amp;&amp; npm install &amp;&amp; npm run build:web</code> "
    "to compile the Liquid Glass HUD and Preferences UI.</p></body></html>"
)


@dataclass(frozen=True)
class _UiAppContext:
    store: UiSettingsStore
    hub: UiControlHub
    tickets: _WsTicketStore
    ui_token: str
    instance_id: str
    virtual_runtime: bool
    dist_dir: pathlib.Path


def _verify_ws_caller(
    ws: WebSocket, scope: WsScope, ctx: _UiAppContext
) -> tuple[bool, int, str | None]:
    client_host = ws.client.host if ws.client else None
    ws_headers = getattr(ws, "headers", {})
    ws_url = getattr(ws, "url", None)
    req_scheme = getattr(ws_url, "scheme", "ws") if ws_url is not None else "ws"
    trusted, _ = _is_trusted_request(
        req_scheme=req_scheme,
        host_header=ws_headers.get("host"),
        origin_header=ws_headers.get("origin"),
        sec_fetch_site=ws_headers.get("sec-fetch-site"),
        client_host=client_host,
    )
    if not trusted:
        return False, 4403, None

    # Never accept URL query tokens; authenticate strictly via header or single-use WS ticket subprotocol.
    raw_proto = str(ws_headers.get("sec-websocket-protocol") or "")
    offered = [p.strip() for p in raw_proto.split(",") if p.strip()]
    chosen_subprotocol = WS_SUBPROTOCOL if WS_SUBPROTOCOL in offered else None

    if _token_matches(ctx.ui_token, ws_headers.get(UI_TOKEN_HEADER)):
        return True, 1000, chosen_subprotocol

    for proto in offered:
        if proto.startswith(WS_TICKET_PREFIX):
            ticket_val = proto[len(WS_TICKET_PREFIX) :]
            if ctx.tickets.consume(ticket_val, scope):
                return True, 1000, chosen_subprotocol

    return False, 4401, None


def _register_security_middleware(app: FastAPI, ui_token: str) -> None:
    @app.middleware("http")
    async def _security_middleware(request: Request, call_next: Any) -> Response:
        client_host = request.client.host if request.client else None
        trusted, reason = _is_trusted_request(
            req_scheme=request.url.scheme,
            host_header=request.headers.get("host"),
            origin_header=request.headers.get("origin"),
            sec_fetch_site=request.headers.get("sec-fetch-site"),
            client_host=client_host,
        )
        if not trusted:
            return JSONResponse({"detail": reason}, status_code=403)

        if request.url.path.startswith("/api/"):
            supplied = request.headers.get(UI_TOKEN_HEADER)
            if not _token_matches(ui_token, supplied):
                return JSONResponse({"detail": "Unauthorized"}, status_code=401)

        response: Response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["X-Frame-Options"] = "DENY"
        content_type = response.headers.get("content-type", "")
        if "text/html" in content_type:
            response.headers["Content-Security-Policy"] = _CSP_POLICY
        return response


async def _update_settings_response(ctx: _UiAppContext, patch: UiSettingsPatch) -> Response:
    if patch.expected_revision is None:
        return JSONResponse(
            status_code=409,
            content={
                "detail": "expected_revision is required for settings updates",
                "current": ctx.store.get().public_dict(),
            },
        )
    try:
        updated = ctx.store.update(patch)
    except ValueError as exc:
        code = str(exc)
        if code in _SETTINGS_CONFLICT_DETAILS:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": _SETTINGS_CONFLICT_DETAILS[code],
                    "code": code,
                    "current": ctx.store.get().public_dict(),
                },
            )
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    ctx.hub.apply_live_settings(updated)
    await ctx.hub.broadcast_settings()
    await ctx.hub.reconcile_local_asr(updated)
    return JSONResponse(updated.public_dict())


async def _probe_gateway_impl(store: UiSettingsStore, req: GatewayProbeRequest) -> dict[str, Any]:
    current = store.get()
    if (
        req.gateway_auth_token is not None
        and req.gateway_auth_token.strip()
        and not (req.gateway_url or "").strip()
    ):
        raise HTTPException(
            status_code=400,
            detail="gateway_url is required when supplying gateway_auth_token",
        )
    target_ws = (req.gateway_url or current.gateway_url).strip()
    try:
        target_origin = gateway_origin_key(target_ws)
        health_url = derive_gateway_http_health(target_ws)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc

    headers: dict[str, str] = {}
    if req.gateway_auth_token is not None:
        token_to_send = req.gateway_auth_token.strip()
    elif target_origin == gateway_origin_key(current.gateway_url):
        token_to_send = current.gateway_auth_token
    else:
        token_to_send = ""
    if token_to_send:
        headers["Authorization"] = f"Bearer {token_to_send}"

    t0 = time.perf_counter()
    try:
        async with httpx.AsyncClient(timeout=4.0, follow_redirects=False) as client:
            resp = await client.get(health_url, headers=headers)
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        if resp.status_code != 200:
            return {"ok": False, "latency_ms": latency_ms, "error": f"HTTP {resp.status_code}"}
        data = resp.json()
        if not isinstance(data, dict):
            return {"ok": False, "latency_ms": latency_ms, "error": "invalid_health_payload"}
        result: dict[str, Any] = {
            "ok": bool(data.get("ok", True)),
            "latency_ms": latency_ms,
            "protocol": str(data.get("protocol", "")),
            "provider": str(data.get("provider", "")),
            "model": str(data.get("model", "")),
            "duplex_profile": str(data.get("duplex_profile", "")),
        }
        if isinstance(data.get("duplex_streaming"), bool):
            result["duplex_streaming"] = data["duplex_streaming"]
        if isinstance(data.get("live_steering"), bool):
            result["live_steering"] = data["live_steering"]
        if isinstance(data.get("act_while_speaking"), bool):
            result["act_while_speaking"] = data["act_while_speaking"]
        raw_action_fmt = data.get("action_format")
        if isinstance(raw_action_fmt, str) and raw_action_fmt.strip():
            result["action_format"] = raw_action_fmt.strip()
        raw_video_fps = data.get("video_stream_fps")
        if not isinstance(raw_video_fps, bool) and isinstance(raw_video_fps, int | float):
            result["video_stream_fps"] = _clamp_video_stream_fps(raw_video_fps)
        return result
    except Exception as exc:
        latency_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        return {"ok": False, "latency_ms": latency_ms, "error": _sanitize_error_detail(exc)}


def _build_health_audio_capabilities(ctx: _UiAppContext) -> dict[str, Any]:
    audio_caps = public_local_audio_capabilities(ctx.hub.audio_settings)
    if audio_caps.get("local_asr_ready"):
        load_err = ctx.hub.local_asr_load_error(audio_caps.get("local_asr_model"))
        if load_err:
            audio_caps = {
                **audio_caps,
                "local_asr_ready": False,
                "local_asr_hint": load_err,
            }
    return audio_caps


def _build_audio_models_overview(ctx: _UiAppContext) -> dict[str, Any]:
    audio_cfg = ctx.hub.audio_settings
    inventory = inspect_local_voice_models(audio_cfg.local_asr_model_dir)
    audio_caps = _build_health_audio_capabilities(ctx)
    return {
        "ok": True,
        "selected_model": audio_cfg.local_asr_model,
        "models": inventory["models"],
        "silero_vad_ready": inventory["silero_vad_ready"],
        "gtcrn_denoiser_ready": inventory["gtcrn_denoiser_ready"],
        "download": ctx.hub.voice_model_download_snapshot(),
        "audio_capabilities": audio_caps,
    }


def _register_api_routes(app: FastAPI, ctx: _UiAppContext) -> None:
    @app.get("/api/health")
    async def api_health() -> dict[str, Any]:
        audio_caps = _build_health_audio_capabilities(ctx)
        build = ctx.hub.build_info
        return {
            "ok": True,
            "service": "mysky-ui",
            "instance_id": ctx.instance_id,
            "version": build.version,
            "commit": build.commit,
            "released_at": build.released_at,
            "runtime": "virtual" if ctx.virtual_runtime else "desktop",
            "audio_capabilities": audio_caps,
            "local_asr_ready": audio_caps["local_asr_ready"],
            "silero_vad_ready": audio_caps["silero_vad_ready"],
            "neural_vad_ready": audio_caps["neural_vad_ready"],
            "gtcrn_denoiser_ready": audio_caps["gtcrn_denoiser_ready"],
            "update": ctx.hub.update_status_dict(),
        }

    @app.get("/api/audio/models")
    async def api_get_audio_models() -> dict[str, Any]:
        return await asyncio.to_thread(_build_audio_models_overview, ctx)

    @app.post("/api/audio/models/download")
    async def api_start_audio_model_download(req: VoiceModelDownloadRequest) -> Response:
        try:
            snap = await asyncio.to_thread(
                ctx.hub.start_voice_model_download, req.asr_model, req.source
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except VoiceModelBusyError as exc:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": str(exc),
                    "download": ctx.hub.voice_model_download_snapshot(),
                },
            )
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc
        return JSONResponse({"ok": True, "download": snap})

    @app.post("/api/audio/models/cancel")
    async def api_cancel_audio_model_download() -> dict[str, Any]:
        cancelling, snap = ctx.hub.cancel_voice_model_download()
        return {"ok": True, "cancelling": cancelling, "download": snap}

    @app.delete("/api/audio/models/{asr_model}")
    async def api_delete_audio_model(asr_model: str) -> Response:
        try:
            res = await ctx.hub.delete_voice_model(asr_model)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except (VoiceModelBusyError, VoiceModelInUseError) as exc:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": str(exc),
                    "download": ctx.hub.voice_model_download_snapshot(),
                },
            )
        except BlockingIOError:
            return JSONResponse(
                status_code=409,
                content={
                    "detail": "该模型正在被另一个安装或清理操作占用，请稍后再试。",
                    "download": ctx.hub.voice_model_download_snapshot(),
                },
            )
        except OSError as exc:
            raise HTTPException(
                status_code=500,
                detail=f"删除本地模型失败（{type(exc).__name__}），请确认文件未被占用后重试。",
            ) from exc
        overview = await asyncio.to_thread(_build_audio_models_overview, ctx)
        return JSONResponse(
            {
                **overview,
                "asr_model": res["asr_model"],
                "deleted": res["deleted"],
                "freed_bytes": res["freed_bytes"],
                "remaining_installed": res["remaining_installed"],
            }
        )

    @app.get("/api/update/status")
    async def api_update_status() -> dict[str, Any]:
        return ctx.hub.update_status_dict()

    @app.post("/api/update/check")
    async def api_update_check(
        req: Annotated[UpdateCheckRequest | None, Body()] = None,
    ) -> dict[str, Any]:
        _ = req  # Check endpoint is strictly notify-only; installation requires POST /api/update/apply.
        snap = await ctx.hub.updater.check_for_updates(auto_apply=False)
        return snap.to_dict()

    @app.post("/api/update/apply")
    async def api_update_apply() -> Response:
        if ctx.hub._voice_models.is_active():
            return JSONResponse(
                status_code=409,
                content={
                    "detail": "语音模型正在下载中，请等待完成或取消下载后再更新。",
                    "status": ctx.hub.update_status_dict(),
                },
            )
        try:
            snap = await ctx.hub.updater.apply_update()
        except UpdateBusyError as exc:
            return JSONResponse(
                status_code=409,
                content={"detail": str(exc), "status": exc.snapshot.to_dict()},
            )
        if snap.state == "error" and snap.error == "update_in_progress":
            return JSONResponse(
                status_code=409,
                content={
                    "detail": snap.message or "另一更新进程正在执行，请稍后再试。",
                    "status": snap.to_dict(),
                },
            )
        return JSONResponse(snap.to_dict())

    @app.post("/api/ws-ticket")
    async def api_issue_ws_ticket(req: WsTicketRequest) -> dict[str, Any]:
        ticket, ttl_s = ctx.tickets.issue(req.scope)
        return {"ticket": ticket, "scope": req.scope, "expires_in": ttl_s}

    @app.get("/api/status")
    async def api_status() -> dict[str, Any]:
        return ctx.hub.status_dict()

    @app.get("/api/traces")
    async def api_get_traces() -> dict[str, Any]:
        return {"events": ctx.hub.traces_list(), "status": ctx.hub.observer_status_dict()}

    @app.delete("/api/traces")
    async def api_clear_traces() -> Response:
        try:
            await ctx.hub.clear_traces()
        except OSError:
            return JSONResponse(
                {"ok": False, "error": "failed_to_clear_trace_file"}, status_code=500
            )
        return JSONResponse({"ok": True})

    @app.post("/api/stop")
    async def api_stop() -> dict[str, Any]:
        stopped = await ctx.hub.stop_goal("emergency_stop")
        return {"ok": True, "stopped": stopped, "status": ctx.hub.status_dict()}

    @app.post("/api/capture-exclusions")
    async def api_set_capture_exclusions(req: CaptureExclusionsRequest) -> dict[str, Any]:
        wids, pid = ctx.hub.set_capture_exclusions(
            window_ids=req.window_ids,
            owner_pid=req.owner_pid,
        )
        return {"ok": True, "window_ids": wids, "owner_pid": pid}

    @app.get("/api/settings")
    async def api_get_settings() -> dict[str, Any]:
        return ctx.store.get().public_dict()

    @app.put("/api/settings")
    async def api_put_settings(patch: UiSettingsPatch) -> Response:
        return await _update_settings_response(ctx, patch)

    @app.get("/api/voice-hotkey/status")
    async def api_voice_hotkey_status() -> dict[str, Any]:
        return ctx.hub.native_hotkey_status()

    @app.post("/api/voice-hotkey/capture")
    async def api_voice_hotkey_capture(req: VoiceHotkeyCaptureRequest) -> dict[str, Any]:
        return ctx.hub.set_native_hotkey_suspended(req.suspended)

    @app.post("/api/gateway/probe")
    async def api_probe_gateway(req: GatewayProbeRequest) -> dict[str, Any]:
        result = await _probe_gateway_impl(ctx.store, req)
        if result.get("ok") is True:
            current_url = ctx.store.get().gateway_url
            target_ws = (req.gateway_url or current_url).strip()
            try:
                _, _, _, normalized_target = parse_gateway_url(target_ws)
            except ValueError:
                normalized_target = ""
            if normalized_target and normalized_target == current_url:
                changed = ctx.hub.update_gateway_capabilities(
                    normalized_target,
                    action_format=result.get("action_format"),
                    video_stream_fps=result.get("video_stream_fps"),
                    act_while_speaking=result.get("act_while_speaking"),
                )
                if changed:
                    ctx.hub._bump_status_seq()
                    await ctx.hub._broadcast_status()
        return result


def _parse_hud_voice_meta(
    msg: dict[str, Any],
) -> tuple[int | None, str | None, str | None, int | None]:
    raw_epoch = msg.get("stop_epoch")
    stop_epoch = (
        raw_epoch
        if isinstance(raw_epoch, int) and not isinstance(raw_epoch, bool) and raw_epoch >= 0
        else None
    )
    raw_uid = msg.get("utterance_id")
    uid = (
        str(raw_uid).strip()[:64]
        if isinstance(raw_uid, str | int) and not isinstance(raw_uid, bool)
        else ""
    ) or None
    raw_sid = msg.get("audio_session_id")
    sid = raw_sid.strip()[:64] if isinstance(raw_sid, str) and raw_sid.strip() else None
    raw_origin = msg.get("origin_run_id")
    origin_run_id = (
        raw_origin if isinstance(raw_origin, int) and not isinstance(raw_origin, bool) else None
    )
    return stop_epoch, uid, sid, origin_run_id


async def _handle_hud_ws_message(ws: WebSocket, ctx: _UiAppContext, msg: dict[str, Any]) -> None:
    mtype = str(msg.get("type") or "")
    if mtype == "ping":
        await ws.send_json({"type": "pong", "ts_ms": int(time.time() * 1000)})
    elif mtype == "task.start":
        goal = str(msg.get("goal") or "").strip()
        raw_req_id = msg.get("client_req_id")
        client_req_id = raw_req_id if isinstance(raw_req_id, str) else None
        stop_epoch, uid, sid, origin_run_id = _parse_hud_voice_meta(msg)
        if goal:
            await ctx.hub.start_goal(
                goal,
                client_req_id=client_req_id,
                expected_stop_epoch=stop_epoch,
                utterance_id=uid,
                audio_session_id=sid,
                origin_run_id=origin_run_id,
            )
    elif mtype == "task.stop":
        reason = str(msg.get("reason") or "stopped_by_user")[:80]
        raw_cancel_id = msg.get("cancel_req_id")
        cancel_req_id = raw_cancel_id if isinstance(raw_cancel_id, str) else None
        await ctx.hub.stop_goal(reason, cancel_req_id=cancel_req_id)
    elif mtype == "task.barge_in":
        stop_epoch, uid, sid, origin_run_id = _parse_hud_voice_meta(msg)
        await ctx.hub.barge_in(
            expected_stop_epoch=stop_epoch,
            utterance_id=uid,
            audio_session_id=sid,
            origin_run_id=origin_run_id,
        )
    elif mtype == "task.barge_in_hold":
        raw_run_id = msg.get("run_id")
        if isinstance(raw_run_id, int) and not isinstance(raw_run_id, bool):
            raw_reason = msg.get("reason")
            reason = raw_reason.strip()[:40] if isinstance(raw_reason, str) else "error"
            stop_epoch, uid, sid, origin_run_id = _parse_hud_voice_meta(msg)
            await ctx.hub.hold_barge_in(
                run_id=raw_run_id,
                reason=reason or "error",
                require_run_id=True,
                expected_stop_epoch=stop_epoch,
                utterance_id=uid,
                audio_session_id=sid,
                origin_run_id=origin_run_id,
            )
    elif mtype == "task.resume":
        await ctx.hub.resume_after_barge_in()
    elif mtype == "task.steer":
        raw_text = msg.get("text")
        text = raw_text.strip() if isinstance(raw_text, str) else ""
        stop_epoch, uid, sid, origin_run_id = _parse_hud_voice_meta(msg)
        if text:
            await ctx.hub.steer_goal(
                text,
                expected_stop_epoch=stop_epoch,
                utterance_id=uid,
                audio_session_id=sid,
                origin_run_id=origin_run_id,
            )
    elif mtype == "task.partial_steer":
        raw_text = msg.get("text")
        text = raw_text.strip() if isinstance(raw_text, str) else ""
        raw_uid = msg.get("utterance_id")
        uid = (
            str(raw_uid).strip()[:64]
            if isinstance(raw_uid, str | int) and not isinstance(raw_uid, bool)
            else ""
        )
        raw_stop_epoch = msg.get("stop_epoch")
        stop_epoch = (
            raw_stop_epoch
            if isinstance(raw_stop_epoch, int) and not isinstance(raw_stop_epoch, bool)
            else None
        )
        raw_sid = msg.get("audio_session_id")
        audio_session_id = raw_sid.strip()[:64] if isinstance(raw_sid, str) else None
        if text and uid:
            await ctx.hub.partial_steer(
                text,
                utterance_id=uid,
                stop_epoch=stop_epoch,
                audio_session_id=audio_session_id or None,
            )
    elif mtype == "confirm.reply":
        ctx.hub.resolve_confirm(msg.get("request_id"), msg.get("approved"))
    elif mtype == "recording.set":
        raw_enabled = msg.get("enabled")
        if isinstance(raw_enabled, bool):
            cur = ctx.store.get()
            with contextlib.suppress(ValueError):
                ctx.store.update(
                    UiSettingsPatch(expected_revision=cur.revision, record_session=raw_enabled)
                )
                await ctx.hub.broadcast_settings()


async def _run_ws_hud(ws: WebSocket, ctx: _UiAppContext) -> None:
    ok, code, subprotocol = _verify_ws_caller(ws, "hud", ctx)
    if not ok:
        await ws.close(code=code)
        return
    is_observer = ws.query_params.get("role", "").strip().lower() == "observer"
    await ws.accept(subprotocol=subprotocol)
    await ctx.hub.register(ws, observer=is_observer)
    try:
        while True:
            raw = await ws.receive_text()
            try:
                msg = json.loads(raw)
            except ValueError:
                continue
            if not isinstance(msg, dict):
                continue
            if is_observer:
                if msg.get("type") == "ping":
                    await ctx.hub._send_safe(ws, {"type": "pong"})
                continue
            await _handle_hud_ws_message(ws, ctx, msg)
    except WebSocketDisconnect:
        pass
    finally:
        ctx.hub.unregister(ws)


async def _send_audio_json(ws: WebSocket, send_lock: asyncio.Lock, payload: dict[str, Any]) -> None:
    async with send_lock:
        await ws.send_json(payload)


def _build_ui_audio_gate(
    ctx: _UiAppContext,
    *,
    denoise_mode: DenoiseMode | None = None,
    voice_sensitivity: VoiceSensitivity | None = None,
    active: bool = False,
    tts_active: bool = False,
    partial_interval_ms: int | None = None,
    initial_utterance_id: int = 0,
    defer_utterance_enhance: bool = False,
) -> tuple[AudioGatePipeline, AudioPipelineMeta]:
    ui_cfg = ctx.store.get()
    return build_audio_gate_pipeline(
        ctx.hub.audio_settings,
        denoise_mode=denoise_mode if denoise_mode is not None else ui_cfg.voice_denoise_mode,
        sensitivity=(
            voice_sensitivity if voice_sensitivity is not None else ui_cfg.voice_sensitivity
        ),
        active=active,
        tts_active=tts_active,
        partial_interval_ms=partial_interval_ms,
        initial_utterance_id=initial_utterance_id,
        defer_utterance_enhance=defer_utterance_enhance,
        pipeline_cls=AudioGatePipeline,
    )


def _maybe_reconfigure_ui_gate(
    ctx: _UiAppContext,
    gate: AudioGatePipeline,
    meta: AudioPipelineMeta,
    ctrl: dict[str, Any],
    *,
    defer_utterance_enhance: bool | None = None,
) -> tuple[AudioGatePipeline, AudioPipelineMeta, bool]:
    if ctrl.get("type") != "config":
        return gate, meta, False
    next_mode = coerce_denoise_mode(ctrl.get("denoise_mode"), meta.requested_denoise_mode)
    next_sens = coerce_voice_sensitivity(ctrl.get("voice_sensitivity"), meta.voice_sensitivity)
    if next_mode == meta.requested_denoise_mode and next_sens == meta.voice_sensitivity:
        return gate, meta, False
    effective_defer = (
        gate.defer_utterance_enhance
        if defer_utterance_enhance is None
        else bool(defer_utterance_enhance)
    )
    new_gate, new_meta = _build_ui_audio_gate(
        ctx,
        denoise_mode=next_mode,
        voice_sensitivity=next_sens,
        active=gate.active,
        tts_active=gate.tts_active,
        partial_interval_ms=gate.partial_interval_ms,
        initial_utterance_id=gate.utterance_id,
        defer_utterance_enhance=effective_defer,
    )
    return new_gate, new_meta, True


def _apply_local_audio_control(gate: AudioGatePipeline, ctrl: dict[str, Any]) -> list[Any]:
    ctype = ctrl.get("type")
    if ctype == "state":
        gate.active = bool(ctrl.get("active", False))
        if "tts_active" in ctrl:
            gate.tts_active = bool(ctrl.get("tts_active"))
        elif not gate.active:
            gate.tts_active = False
        raw_partial = ctrl.get("partial_interval_ms")
        if isinstance(raw_partial, int) and not isinstance(raw_partial, bool):
            gate.partial_interval_ms = (
                0 if raw_partial <= 0 else max(MIN_PARTIAL_INTERVAL_MS, raw_partial)
            )
        return []
    if ctype == "flush":
        return gate.flush()
    if ctype == "reset":
        gate.reset(
            mark_tail_damaged=True,
            force_damaged=bool(ctrl.get("speech_dropped", False)),
        )
    return []


async def _run_local_asr_loop(
    ws: WebSocket,
    send_lock: asyncio.Lock,
    ctx: _UiAppContext,
    *,
    audio_session_id: str = "",
) -> None:
    """Run streaming VAD + selected on-device ASR completely locally with zero network hop."""
    audio_cfg = ctx.hub.audio_settings
    sample_rate = audio_cfg.sample_rate
    session_tag = audio_session_id or f"as-{secrets.token_hex(4)}"
    try:
        local_asr, active_asr_model = await ctx.hub.acquire_local_asr(audio_cfg.local_asr_model)
    except Exception as exc:
        detail = _sanitize_local_asr_error(exc)
        await _send_audio_json(ws, send_lock, {"type": "audio.error", "detail": detail})
        return

    runner: AudioStreamSession | None = None
    ctx.hub.register_active_audio_session(session_tag, active_asr_model)
    try:
        gate, gate_meta = _build_ui_audio_gate(ctx, defer_utterance_enhance=True)

        async def _send_locked(payload: dict[str, Any]) -> None:
            mtype = payload.get("type")
            raw_uid = payload.get("utterance_id")
            if mtype in {"speech_start", "barge_in"}:
                found = ctx.hub.lookup_audio_utterance(raw_uid, audio_session_id=session_tag)
                if found is not None:
                    _, rec = found
                    payload["origin_run_id"] = rec.origin_run_id
                    payload["stop_epoch"] = rec.stop_epoch
            elif mtype == "transcript.error":
                uid_clean = str(raw_uid).strip() if raw_uid is not None else ""
                stale_err = ctx.hub.is_audio_utterance_stale(raw_uid, audio_session_id=session_tag)
                if uid_clean:
                    ctx.hub.record_audio_utterance_event(session_tag, uid_clean, is_open=False)
                if not stale_err:
                    await ctx.hub.hold_barge_in(
                        reason="error",
                        utterance_id=uid_clean or None,
                        audio_session_id=session_tag,
                    )
            elif mtype == "transcript.partial":
                found = ctx.hub.lookup_audio_utterance(raw_uid, audio_session_id=session_tag)
                if found is not None:
                    _, rec = found
                    if ctx.hub._is_utterance_record_stale(rec):
                        return
                    payload["origin_run_id"] = rec.origin_run_id
                    payload["stop_epoch"] = rec.stop_epoch
            elif mtype == "transcript.final":
                ctx.hub.apply_audio_final_guard(payload, session_id=session_tag)
            await _send_audio_json(ws, send_lock, payload)

        runner = AudioStreamSession(
            send_json=_send_locked,
            asr=local_asr,
            sample_rate=sample_rate,
            prompt_hints=audio_cfg.asr_suppress_prompts,
            utterance_enhancer=extract_utterance_enhancer(gate),
        )
        await _send_audio_json(
            ws,
            send_lock,
            {
                "type": "audio.ready",
                "sample_rate": sample_rate,
                "asr_mode": "local",
                "asr_backend": active_asr_model,
                "flush_ack": True,
                "audio_session_id": session_tag,
                "denoise_mode": gate_meta.requested_denoise_mode,
                "effective_denoise_mode": gate_meta.effective_denoise_mode,
                "vad_backend": gate_meta.vad_backend,
                "voice_sensitivity": gate_meta.voice_sensitivity,
            },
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
                    if ctrl.get("type") == "config":
                        gate, gate_meta, changed = _maybe_reconfigure_ui_gate(
                            ctx,
                            gate,
                            gate_meta,
                            ctrl,
                            defer_utterance_enhance=True,
                        )
                        if changed:
                            runner.on_reset()
                            runner.set_utterance_enhancer(extract_utterance_enhancer(gate))
                            ctx.hub.clear_audio_utterances(session_tag)
                    elif ctrl.get("type") == "reset":
                        runner.on_reset()
                        ctx.hub.clear_audio_utterances(session_tag)
                    flush_ack = ctrl.get("type") == "flush" and ctrl.get("ack") is True
                    events = _apply_local_audio_control(gate, ctrl)
            elif pkt.get("bytes") is not None:
                events = gate.push_pcm16(pkt["bytes"])
            for ev in events:
                if ev.kind in {"speech_start", "barge_in", "utterance_partial", "utterance_end"}:
                    ctx.hub.record_audio_utterance_event(
                        session_tag,
                        ev.utterance_id,
                        is_open=(ev.kind != "utterance_end" or bool(ev.truncated)),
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
            ctx.hub.unregister_active_audio_session(session_tag)
            await ctx.hub.release_local_asr(local_asr)


async def _run_ws_hud_audio(ws: WebSocket, ctx: _UiAppContext) -> None:
    """Authenticated local on-device voice channel between HUD microphone PCM and local ASR."""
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

    expected_channel = (ws.query_params.get("expected_voice_channel") or "").strip()
    expected_asr_model = (ws.query_params.get("expected_local_asr_model") or "").strip()
    if (expected_channel and expected_channel != ui_cfg.voice_channel) or (
        expected_asr_model and expected_asr_model != ui_cfg.local_asr_model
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
    audio_session_id = f"as-{secrets.token_hex(4)}"
    try:
        await _run_local_asr_loop(ws, send_lock, ctx, audio_session_id=audio_session_id)
    except WebSocketDisconnect:
        return
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        with contextlib.suppress(Exception):
            await _send_audio_json(
                ws,
                send_lock,
                {"type": "audio.error", "detail": f"语音通道连接失败：{type(exc).__name__}"},
            )
    finally:
        with contextlib.suppress(Exception):
            await ws.close(code=1000)


def _register_ws_routes(app: FastAPI, ctx: _UiAppContext) -> None:
    @app.websocket("/ws/hud")
    async def ws_hud(ws: WebSocket) -> None:
        await _run_ws_hud(ws, ctx)

    @app.websocket("/ws/hud-audio")
    async def ws_hud_audio(ws: WebSocket) -> None:
        await _run_ws_hud_audio(ws, ctx)


def _safe_dist_file(dist_dir: pathlib.Path, rel_path: str) -> pathlib.Path | None:
    if not dist_dir.is_dir():
        return None
    candidate = (dist_dir / rel_path.lstrip("/")).resolve()
    try:
        if not candidate.is_relative_to(dist_dir):
            return None
    except ValueError:
        return None
    if not candidate.is_file():
        return None
    return candidate


def _serve_page(dist_dir: pathlib.Path, page_name: str) -> Response:
    page = _safe_dist_file(dist_dir, page_name)
    if page is not None:
        return FileResponse(page, media_type="text/html; charset=utf-8")
    return HTMLResponse(_UNBUILT_FRONTEND_HTML, status_code=200)


def _register_static_routes(app: FastAPI, dist_dir: pathlib.Path) -> None:
    @app.get("/", response_class=HTMLResponse)
    async def ui_root() -> Response:
        return _serve_page(dist_dir, "hud.html")

    @app.get("/hud.html", response_class=HTMLResponse)
    async def ui_hud_page() -> Response:
        return _serve_page(dist_dir, "hud.html")

    @app.get("/settings.html", response_class=HTMLResponse)
    async def ui_settings_page() -> Response:
        return _serve_page(dist_dir, "settings.html")

    @app.get("/trace.html", response_class=HTMLResponse)
    async def ui_trace_page() -> Response:
        return _serve_page(dist_dir, "trace.html")

    @app.get("/overlay.html", response_class=HTMLResponse)
    async def ui_overlay_page() -> Response:
        return _serve_page(dist_dir, "overlay.html")

    @app.get("/assets/{asset_path:path}")
    async def ui_assets(asset_path: str) -> Response:
        target = _safe_dist_file(dist_dir, f"assets/{asset_path}")
        if target is None:
            raise HTTPException(status_code=404, detail="Asset not found")
        return FileResponse(target)


def _background_updater_allowed(*, virtual_runtime: bool, explicit: bool | None) -> bool:
    if explicit is not None:
        return bool(explicit)
    if os.environ.get("MYSKY_DISABLE_BACKGROUND_UPDATER", "").strip().lower() in {
        "1",
        "true",
        "yes",
        "on",
    }:
        return False
    return not virtual_runtime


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
    """Create the local FastAPI + WebSocket UI daemon app for the MySky desktop shell."""
    base_cfg = settings or AppSettings.from_env()
    resolved_state_dir = state_dir or _default_state_dir()
    resolved_dist_dir = (dist_dir or _default_dist_dir()).resolve()
    if ui_token is not None:
        resolved_token = ui_token.strip()
        if not resolved_token:
            raise ValueError("ui_token must be non-empty when explicitly supplied")
    else:
        resolved_token = os.environ.get("MYSKY_UI_TOKEN", "").strip() or secrets.token_urlsafe(32)

    store = UiSettingsStore(resolved_state_dir, UiSettings.from_app_settings(base_cfg))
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
        store=store,
        hub=hub,
        tickets=_WsTicketStore(),
        ui_token=resolved_token,
        instance_id=secrets.token_hex(8),
        virtual_runtime=virtual_runtime,
        dist_dir=resolved_dist_dir,
    )

    @contextlib.asynccontextmanager
    async def _lifespan(_app: FastAPI) -> Any:
        register_macos_main_loop()
        if store.get().voice_channel == "local":
            hub.prewarm_local_asr_background()
        hub.start_background_updater()
        hub.start_native_hotkey_monitor()
        try:
            yield
        finally:
            await hub.close()

    app = FastAPI(title="MySky Local UI Daemon", version=hub.build_info.version, lifespan=_lifespan)
    app.state.mysky_ui_store = store
    app.state.mysky_ui_hub = hub
    app.state.mysky_ui_token = resolved_token
    app.state.mysky_ui_instance_id = ctx.instance_id

    _register_security_middleware(app, resolved_token)
    _register_api_routes(app, ctx)
    _register_ws_routes(app, ctx)
    _register_static_routes(app, resolved_dist_dir)
    return app
