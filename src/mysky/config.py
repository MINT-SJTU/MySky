"""Typed environment-driven settings for MySky (zero hardcoded infrastructure)."""

from __future__ import annotations

import json
import math
import os
import re
from dataclasses import dataclass, field
from typing import Annotated, Any, Literal, cast
from urllib.parse import parse_qsl, urlsplit, urlunsplit

from pydantic import BeforeValidator

from .protocol import DEFAULT_AX_MAX_DEPTH, MAX_AX_MAX_DEPTH

SafetyMode = Literal["supervised", "guide", "autonomous"]
ProviderKind = Literal["openai_compat", "mock", "duplex"]
DuplexProfile = Literal["vllm_mysky"]
PromptProtocol = Literal["skydive_17", "v32_stream"]
ActionFormat = Literal["skydive_17", "json"]
DenoiseMode = Literal["off", "balanced", "neural"]
VoiceSensitivity = Literal["high", "balanced", "strict"]
UpdateChannel = Literal["release", "main"]

_RETIRED_LOCAL_ASR_MODELS = frozenset(
    {"firered_asr2", "firered_asr2_ctc", "sensevoice", "qwen3_asr_0_6b_pt"}
)


def _migrate_local_asr_model(value: object) -> object:
    if isinstance(value, str) and value.strip().lower() in _RETIRED_LOCAL_ASR_MODELS:
        return "qwen3_asr_06b"
    return value


LocalAsrModel = Annotated[
    Literal["qwen3_asr_06b", "qwen3_asr_17b"],
    BeforeValidator(_migrate_local_asr_model),
]

DEFAULT_LOCAL_ASR_MODEL: LocalAsrModel = "qwen3_asr_06b"
LOCAL_ASR_MODELS: tuple[LocalAsrModel, ...] = (
    "qwen3_asr_06b",
    "qwen3_asr_17b",
)
ALLOWED_AUTO_UPDATE_INTERVAL_HOURS: tuple[int, ...] = (0, 6, 12, 24)
DEFAULT_UPDATE_REPO = "MINT-SJTU/MySky"
DEFAULT_UPDATE_API_URL = "https://api.github.com"
_UPDATE_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")
_UPDATE_LOOPBACK_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})

_SENSITIVE_QUERY_KEYS = frozenset(
    {
        "token",
        "accesstoken",
        "refreshtoken",
        "authtoken",
        "sessiontoken",
        "auth",
        "authorization",
        "apikey",
        "key",
        "secret",
        "password",
        "passwd",
        "pwd",
        "bearer",
        "sig",
        "signature",
        "credential",
        "credentials",
    }
)
_QUERY_KEY_SEP_RE = re.compile(r"[\s_\-.]+")


def parse_gateway_url(raw_url: str) -> tuple[bool, str, int, str]:
    """Validate and normalize a gateway URL, rejecting userinfo, credential queries, and bad schemes.

    Returns `(is_tls, hostname_lower, effective_port, normalized_url)`.
    """
    cleaned = (raw_url or "").strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError("Gateway URL must be a non-empty URL without whitespace or control chars")
    try:
        parsed = urlsplit(cleaned)
    except ValueError as exc:
        raise ValueError("Gateway URL is malformed") from exc
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"ws", "wss", "http", "https"}:
        raise ValueError(f"Unsupported gateway URL scheme: {scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Gateway URL must not contain embedded credentials")
    if parsed.query:
        for key, _ in parse_qsl(parsed.query, keep_blank_values=True):
            norm = _QUERY_KEY_SEP_RE.sub("", key.strip().lower())
            if norm in _SENSITIVE_QUERY_KEYS or any(
                part in norm for part in ("token", "secret", "password", "apikey", "credential")
            ):
                raise ValueError("Gateway URL query must not contain credential parameters")
    if not parsed.hostname:
        raise ValueError("Gateway URL must include a hostname")
    try:
        explicit_port = parsed.port
    except ValueError as exc:
        raise ValueError("Gateway URL contains an invalid port") from exc
    is_tls = scheme in {"wss", "https"}
    port = explicit_port if explicit_port is not None else (443 if is_tls else 80)
    if not (1 <= port <= 65535):
        raise ValueError("Gateway URL port out of range")
    host = parsed.hostname.lower()
    netloc_host = f"[{host}]" if ":" in host else host
    netloc = f"{netloc_host}:{explicit_port}" if explicit_port is not None else netloc_host
    normalized = urlunsplit((scheme, netloc, parsed.path or "", parsed.query or "", ""))
    return is_tls, host, port, normalized


def gateway_origin_key(raw_url: str) -> tuple[bool, str, int]:
    """Return normalized `(is_tls, host, port)` used to bind gateway bearer tokens."""
    is_tls, host, port, _ = parse_gateway_url(raw_url)
    return (is_tls, host, port)


def same_gateway_origin(url_a: str, url_b: str) -> bool:
    """Return True iff both URLs are valid and resolve to the exact same `(is_tls, host, port)`."""
    try:
        return gateway_origin_key(url_a) == gateway_origin_key(url_b)
    except ValueError:
        return False


DEFAULT_DUPLEX_WS_URL = "ws://your-realtime-backend:8000/v1/realtime?duplex=1"
DEFAULT_DUPLEX_BASE_URL = "http://127.0.0.1:8000/v1"
DEFAULT_DUPLEX_MODEL = "syding9/MySky-9B-v2"
DEFAULT_DUPLEX_SILENT_TOKEN_ID = 248070
DEFAULT_DUPLEX_IM_END_TOKEN_ID = 248046
DEFAULT_DUPLEX_MAX_IMAGE_ROUNDS = 6
DEFAULT_DUPLEX_EVICT_IMAGE_ROUNDS = 3


def _validate_api_key(api_key: str, *, label: str = "duplex api_key") -> None:
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in api_key):
        raise ValueError(f"Invalid {label}: must not contain control characters")


def validate_http_base_url(raw_url: str, *, label: str = "Duplex base URL") -> str:
    """Validate and normalize an HTTP(S) base URL using `parse_gateway_url` security rules."""
    cleaned = (raw_url or "").strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in cleaned):
        raise ValueError(f"{label} must be a non-empty URL without whitespace or control chars")
    _, _, _, normalized = parse_gateway_url(cleaned)
    parsed = urlsplit(normalized)
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"http", "https"}:
        raise ValueError(f"Unsupported {label} scheme: {scheme!r}; expected http or https")
    path = (parsed.path or "").rstrip("/")
    return urlunsplit((scheme, parsed.netloc, path, parsed.query or "", ""))


def validate_update_repo(raw_repo: str) -> str:
    """Validate an `owner/repo` GitHub repository slug for update checks."""
    cleaned = (raw_repo or "").strip()
    if not cleaned or not _UPDATE_REPO_RE.fullmatch(cleaned) or ".." in cleaned:
        raise ValueError(f"Invalid update repository {raw_repo!r}; expected 'owner/repo'")
    owner, name = cleaned.split("/", 1)
    if owner in {".", ".."} or name in {".", ".."}:
        raise ValueError(f"Invalid update repository {raw_repo!r}; expected 'owner/repo'")
    return cleaned


def validate_update_api_url(raw_url: str) -> str:
    """Validate update API base URL: HTTPS only (or loopback HTTP for tests), zero credentials."""
    cleaned = (raw_url or "").strip()
    if not cleaned or any(ch.isspace() or ord(ch) < 32 for ch in cleaned):
        raise ValueError("Update API URL must be non-empty without whitespace or control chars")
    try:
        parsed = urlsplit(cleaned)
    except ValueError as exc:
        raise ValueError("Update API URL is malformed") from exc
    scheme = (parsed.scheme or "").lower()
    if scheme not in {"https", "http"}:
        raise ValueError(f"Unsupported update API URL scheme: {scheme!r}")
    if parsed.username is not None or parsed.password is not None:
        raise ValueError("Update API URL must not contain embedded credentials")
    if parsed.query or parsed.fragment:
        raise ValueError("Update API URL must not contain query parameters or fragments")
    if not parsed.hostname:
        raise ValueError("Update API URL must include a hostname")
    try:
        explicit_port = parsed.port
    except ValueError as exc:
        raise ValueError("Update API URL contains an invalid port") from exc
    host = parsed.hostname.lower()
    if scheme == "http" and host not in _UPDATE_LOOPBACK_HOSTS:
        raise ValueError("Plain HTTP update API URL is allowed only for loopback hosts")
    port = explicit_port if explicit_port is not None else (443 if scheme == "https" else 80)
    if not (1 <= port <= 65535):
        raise ValueError("Update API URL port out of range")
    netloc_host = f"[{host}]" if ":" in host else host
    netloc = f"{netloc_host}:{explicit_port}" if explicit_port is not None else netloc_host
    path = (parsed.path or "").rstrip("/")
    return urlunsplit((scheme, netloc, path, "", ""))


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    low = raw.strip().lower()
    if low in {"1", "true", "yes", "on"}:
        return True
    if low in {"0", "false", "no", "off"}:
        return False
    return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return int(raw.strip())


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return float(raw.strip())


def _env_str(name: str, default: str = "") -> str:
    raw = os.environ.get(name)
    return default if raw is None else raw.strip()


def _env_choice(name: str, choices: tuple[str, ...], default: str) -> str:
    raw = _env_str(name, "").lower()
    if not raw:
        return default
    if raw not in choices:
        raise ValueError(f"Invalid {name}={raw!r}; expected one of {', '.join(choices)}")
    return raw


def _env_json_object(name: str) -> dict[str, Any]:
    raw = _env_str(name, "")
    if not raw:
        return {}
    try:
        parsed = json.loads(raw)
    except json.JSONDecodeError as exc:
        raise ValueError(f"Invalid JSON in {name}: {exc}") from exc
    if not isinstance(parsed, dict):
        raise ValueError(f"{name} must decode to a JSON object")
    return parsed


@dataclass(frozen=True)
class GatewaySettings:
    host: str = "127.0.0.1"
    port: int = 8000
    auth_token: str = ""
    max_frame_width: int = 1280
    jpeg_quality: int = 85
    max_fps: float = 4.0

    @classmethod
    def from_env(cls) -> GatewaySettings:
        return cls(
            host=_env_str("MYSKY_GATEWAY_HOST", "127.0.0.1"),
            port=_env_int("MYSKY_GATEWAY_PORT", 8000),
            auth_token=_env_str("MYSKY_GATEWAY_AUTH_TOKEN", ""),
            max_frame_width=max(320, _env_int("MYSKY_MAX_FRAME_WIDTH", 1280)),
            jpeg_quality=min(95, max(30, _env_int("MYSKY_JPEG_QUALITY", 85))),
            max_fps=min(15.0, max(0.5, _env_float("MYSKY_MAX_FPS", 4.0))),
        )


@dataclass(frozen=True)
class ModelSettings:
    provider: ProviderKind = "duplex"
    base_url: str = "http://127.0.0.1:8000/v1"
    model: str = "your-vision-model"
    api_key: str = ""
    temperature: float = 0.0
    max_tokens: int = 256
    timeout_s: float = 30.0
    max_parse_retries: int = 1
    # Optional backend-specific request fields (e.g. `{"chat_template_kwargs":{"enable_thinking":false}}`).
    extra_body: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_env(cls) -> ModelSettings:
        provider = cast(
            ProviderKind,
            _env_choice("MYSKY_MODEL_PROVIDER", ("duplex", "openai_compat", "mock"), "duplex"),
        )
        return cls(
            provider=provider,
            base_url=_env_str("MYSKY_MODEL_BASE_URL", "http://127.0.0.1:8000/v1"),
            model=_env_str("MYSKY_MODEL_NAME", "your-vision-model"),
            api_key=_env_str("MYSKY_MODEL_API_KEY", ""),
            temperature=_env_float("MYSKY_MODEL_TEMPERATURE", 0.0),
            max_tokens=max(32, _env_int("MYSKY_MODEL_MAX_TOKENS", 256)),
            timeout_s=max(2.0, _env_float("MYSKY_MODEL_TIMEOUT_S", 30.0)),
            max_parse_retries=min(3, max(0, _env_int("MYSKY_MODEL_MAX_PARSE_RETRIES", 1))),
            extra_body=_env_json_object("MYSKY_MODEL_EXTRA_BODY"),
        )


@dataclass(frozen=True)
class AudioSettings:
    sample_rate: int = 16000
    frame_ms: int = 32
    highpass_hz: float = 80.0
    vad_threshold: float = 0.58
    min_speech_rms: float = 0.012
    active_rms_multiplier: float = 1.35
    min_snr_ratio: float = 2.6
    noise_floor_cap: float = 0.010
    pre_roll_frames: int = 12
    onset_frames_idle: int = 3
    onset_frames_active: int = 4
    silence_release_frames: int = 32
    max_utterance_ms: int = 15000
    partial_interval_ms: int = 0
    asr_suppress_prompts: tuple[str, ...] = ()
    local_asr_model_dir: str = ""
    local_asr_threads: int = 0
    act_while_speaking: bool = True
    local_asr_model: LocalAsrModel = field(default=DEFAULT_LOCAL_ASR_MODEL, kw_only=True)
    local_asr_hotwords: tuple[str, ...] = field(default=(), kw_only=True)
    denoise_mode: DenoiseMode = field(default="balanced", kw_only=True)
    voice_sensitivity: VoiceSensitivity = field(default="balanced", kw_only=True)
    vad_model_path: str = field(default="", kw_only=True)
    denoiser_model_path: str = field(default="", kw_only=True)
    partial_window_seconds: float = field(default=12.0, kw_only=True)

    @property
    def frame_samples(self) -> int:
        return int(self.sample_rate * self.frame_ms / 1000)

    @classmethod
    def from_env(cls) -> AudioSettings:
        raw_partial_window_s = _env_float("MYSKY_AUDIO_PARTIAL_WINDOW_SECONDS", 12.0)
        if not math.isfinite(raw_partial_window_s):
            raise ValueError(
                f"Invalid MYSKY_AUDIO_PARTIAL_WINDOW_SECONDS={raw_partial_window_s!r}; "
                "must be finite"
            )
        partial_window_seconds = min(30.0, max(4.0, raw_partial_window_s))
        raw_local_asr = _env_str("MYSKY_LOCAL_ASR_MODEL", "").lower()
        if raw_local_asr in _RETIRED_LOCAL_ASR_MODELS:
            local_asr_model: LocalAsrModel = DEFAULT_LOCAL_ASR_MODEL
        else:
            local_asr_model = cast(
                LocalAsrModel,
                _env_choice("MYSKY_LOCAL_ASR_MODEL", LOCAL_ASR_MODELS, DEFAULT_LOCAL_ASR_MODEL),
            )
        return cls(
            sample_rate=max(8000, _env_int("MYSKY_AUDIO_SAMPLE_RATE", 16000)),
            frame_ms=max(10, _env_int("MYSKY_AUDIO_FRAME_MS", 32)),
            highpass_hz=_env_float("MYSKY_HIGHPASS_HZ", 80.0),
            vad_threshold=_env_float("MYSKY_VAD_THRESHOLD", 0.58),
            min_speech_rms=_env_float("MYSKY_MIN_SPEECH_RMS", 0.012),
            active_rms_multiplier=_env_float("MYSKY_ACTIVE_RMS_MULTIPLIER", 1.35),
            min_snr_ratio=_env_float("MYSKY_MIN_SNR_RATIO", 2.6),
            noise_floor_cap=_env_float("MYSKY_NOISE_FLOOR_CAP", 0.010),
            pre_roll_frames=max(0, _env_int("MYSKY_PRE_ROLL_FRAMES", 12)),
            onset_frames_idle=max(1, _env_int("MYSKY_ONSET_FRAMES_IDLE", 3)),
            onset_frames_active=max(1, _env_int("MYSKY_ONSET_FRAMES_ACTIVE", 4)),
            silence_release_frames=max(2, _env_int("MYSKY_SILENCE_RELEASE_FRAMES", 32)),
            max_utterance_ms=max(1000, _env_int("MYSKY_MAX_UTTERANCE_MS", 15000)),
            partial_interval_ms=max(0, _env_int("MYSKY_AUDIO_PARTIAL_INTERVAL_MS", 0)),
            asr_suppress_prompts=tuple(
                part.strip()
                for part in re.split(r"[\r\n]+", _env_str("MYSKY_ASR_SUPPRESS_PROMPTS", ""))
                if part.strip()
            ),
            local_asr_model_dir=_env_str("MYSKY_LOCAL_ASR_MODEL_DIR", ""),
            local_asr_threads=max(0, min(8, _env_int("MYSKY_LOCAL_ASR_THREADS", 0))),
            act_while_speaking=_env_bool("MYSKY_ACT_WHILE_SPEAKING", True),
            local_asr_model=local_asr_model,
            local_asr_hotwords=tuple(
                part.strip()
                for part in re.split(r"[,，\r\n]+", _env_str("MYSKY_LOCAL_ASR_HOTWORDS", ""))
                if part.strip()
            ),
            denoise_mode=cast(
                DenoiseMode,
                _env_choice("MYSKY_AUDIO_DENOISE_MODE", ("off", "balanced", "neural"), "balanced"),
            ),
            voice_sensitivity=cast(
                VoiceSensitivity,
                _env_choice("MYSKY_VOICE_SENSITIVITY", ("high", "balanced", "strict"), "balanced"),
            ),
            vad_model_path=_env_str("MYSKY_VAD_MODEL_PATH", ""),
            denoiser_model_path=_env_str("MYSKY_DENOISER_MODEL_PATH", ""),
            partial_window_seconds=partial_window_seconds,
        )


DEFAULT_CREDENTIAL_PROTECTED_TITLES: tuple[str, ...] = (
    "1password",
    "bitwarden",
    "keychain",
    "password",
    "钥匙串",
    "密码",
)
DEFAULT_SYSTEM_SETTINGS_PROTECTED_TITLES: tuple[str, ...] = (
    "system settings",
    "system preferences",
    "系统设置",
    "系统偏好设置",
)
DEFAULT_CREDENTIAL_PROTECTED_BUNDLE_IDS: tuple[str, ...] = (
    "com.apple.passwords",
    "com.apple.keychainaccess",
    "com.1password.",
    "com.agilebits.onepassword",
    "com.agilebits.onepassword7",
    "com.bitwarden.",
    "1password.exe",
    "bitwarden.exe",
    "keepass.exe",
    "keepassxc.exe",
    "credentialuibroker.exe",
    "consent.exe",
)
DEFAULT_SYSTEM_SETTINGS_PROTECTED_BUNDLE_IDS: tuple[str, ...] = (
    "com.apple.systempreferences",
    "systemsettings.exe",
)


@dataclass(frozen=True)
class SafetySettings:
    mode: SafetyMode = "supervised"
    protected_titles: tuple[str, ...] = (
        *DEFAULT_CREDENTIAL_PROTECTED_TITLES,
        *DEFAULT_SYSTEM_SETTINGS_PROTECTED_TITLES,
    )
    protected_bundle_ids: tuple[str, ...] = (
        *DEFAULT_CREDENTIAL_PROTECTED_BUNDLE_IDS,
        *DEFAULT_SYSTEM_SETTINGS_PROTECTED_BUNDLE_IDS,
    )
    loop_repeat_limit: int = 3
    takeover_mouse_threshold_px: int = 0
    max_steps: int = 40
    noop_settle_limit: int = 2
    protect_sensitive_windows: bool = field(default=True, kw_only=True)
    protect_system_settings: bool = field(default=True, kw_only=True)

    @classmethod
    def from_env(cls) -> SafetySettings:
        mode = cast(
            SafetyMode,
            _env_choice("MYSKY_SAFETY_MODE", ("supervised", "guide", "autonomous"), "supervised"),
        )
        extra = _env_str("MYSKY_PROTECTED_TITLES", "")
        titles = cls.protected_titles
        if extra:
            parsed = tuple(t.strip().lower() for t in extra.split(",") if t.strip())
            if parsed:
                titles = parsed
        extra_bids = _env_str("MYSKY_PROTECTED_BUNDLE_IDS", "")
        bundle_ids = cls.protected_bundle_ids
        if extra_bids:
            parsed_bids = tuple(b.strip().lower() for b in extra_bids.split(",") if b.strip())
            if parsed_bids:
                bundle_ids = parsed_bids
        raw_takeover_px = _env_int("MYSKY_TAKEOVER_PX", 0)
        takeover_px = 0 if raw_takeover_px <= 0 else max(10, raw_takeover_px)
        return cls(
            mode=mode,
            protect_sensitive_windows=_env_bool("MYSKY_PROTECT_SENSITIVE_WINDOWS", True),
            protect_system_settings=_env_bool("MYSKY_PROTECT_SYSTEM_SETTINGS", True),
            protected_titles=titles,
            protected_bundle_ids=bundle_ids,
            loop_repeat_limit=max(2, _env_int("MYSKY_LOOP_REPEAT_LIMIT", 3)),
            takeover_mouse_threshold_px=takeover_px,
            max_steps=max(1, _env_int("MYSKY_MAX_STEPS", cls.max_steps)),
            noop_settle_limit=max(1, _env_int("MYSKY_NOOP_SETTLE_LIMIT", 2)),
        )


@dataclass(frozen=True)
class AxTreeSettings:
    enabled: bool = False
    gateway_accept: bool = True
    max_nodes: int = 120
    max_depth: int = DEFAULT_AX_MAX_DEPTH
    timeout_ms: int = 80
    max_chars: int = 3200

    @classmethod
    def from_env(cls) -> AxTreeSettings:
        return cls(
            enabled=_env_bool("MYSKY_AX_TREE_ENABLED", False),
            gateway_accept=_env_bool("MYSKY_GATEWAY_ACCEPT_AX_TREE", True),
            max_nodes=min(500, max(1, _env_int("MYSKY_AX_TREE_MAX_NODES", 120))),
            max_depth=min(
                MAX_AX_MAX_DEPTH,
                max(1, _env_int("MYSKY_AX_TREE_MAX_DEPTH", DEFAULT_AX_MAX_DEPTH)),
            ),
            timeout_ms=min(2000, max(10, _env_int("MYSKY_AX_TREE_TIMEOUT_MS", 80))),
            max_chars=min(16_000, max(256, _env_int("MYSKY_AX_TREE_MAX_CHARS", 3200))),
        )


@dataclass(frozen=True)
class DuplexSettings:
    """Environment-driven settings for full-duplex vision-action backends.

    Targets any stock OpenAI-compatible `vllm serve` endpoint over HTTP SSE
    (`/v1/chat/completions`) with zero custom server patches (`profile="vllm_mysky"`).
    """

    ws_url: str = DEFAULT_DUPLEX_WS_URL
    model: str = DEFAULT_DUPLEX_MODEL
    profile: DuplexProfile = "vllm_mysky"
    api_key: str = ""
    temperature: float = 0.0
    max_tokens: int = 160
    force_respond: bool = True
    connect_timeout_s: float = 10.0
    turn_timeout_s: float = 15.0
    max_parse_retries: int = 0
    persistent_session: bool = True
    # vLLM bounds retained turns (including images) and rebases only when the
    # window cannot accommodate the visual history.
    max_session_turns: int = 12
    evict_text_turns: int = field(default=4, kw_only=True)
    prompt_protocol: PromptProtocol = field(default="skydive_17", kw_only=True)
    action_format: ActionFormat = "skydive_17"
    video_stream_fps: float = 0.0
    base_url: str = DEFAULT_DUPLEX_BASE_URL
    max_image_rounds: int = field(default=DEFAULT_DUPLEX_MAX_IMAGE_ROUNDS, kw_only=True)
    evict_image_rounds: int = field(default=DEFAULT_DUPLEX_EVICT_IMAGE_ROUNDS, kw_only=True)
    silent_token_id: int = field(default=DEFAULT_DUPLEX_SILENT_TOKEN_ID, kw_only=True)
    im_end_token_id: int = field(default=DEFAULT_DUPLEX_IM_END_TOKEN_ID, kw_only=True)
    enable_thinking: bool = field(default=False, kw_only=True)
    image_uuid_cache: bool = field(default=False, kw_only=True)
    memo_tokenizer_path: str = field(default="", kw_only=True)

    def __post_init__(self) -> None:
        _validate_api_key(self.api_key)
        if any(ord(ch) < 32 or ord(ch) == 127 for ch in self.memo_tokenizer_path):
            raise ValueError("Invalid memo_tokenizer_path: must not contain control characters")
        if type(self.evict_text_turns) is not int or self.evict_text_turns < 1:
            raise ValueError("evict_text_turns must be a positive integer")
        if isinstance(self.silent_token_id, bool) or self.silent_token_id < 0:
            raise ValueError(f"Invalid silent_token_id={self.silent_token_id!r}; must be >= 0")
        if isinstance(self.im_end_token_id, bool) or self.im_end_token_id < 0:
            raise ValueError(f"Invalid im_end_token_id={self.im_end_token_id!r}; must be >= 0")

    @classmethod
    def from_env(cls) -> DuplexSettings:
        profile = cast(
            DuplexProfile,
            _env_choice("MYSKY_DUPLEX_PROFILE", ("vllm_mysky",), "vllm_mysky"),
        )
        action_format = cast(
            ActionFormat,
            _env_choice("MYSKY_DUPLEX_ACTION_FORMAT", ("skydive_17", "json"), "skydive_17"),
        )
        raw_video_fps = _env_float("MYSKY_VIDEO_STREAM_FPS", 0.0)
        if not math.isfinite(raw_video_fps):
            raise ValueError(f"Invalid MYSKY_VIDEO_STREAM_FPS={raw_video_fps!r}; must be finite")
        video_stream_fps = max(0.0, min(4.0, raw_video_fps))
        raw_ws_url = _env_str("MYSKY_DUPLEX_WS_URL", DEFAULT_DUPLEX_WS_URL)
        raw_base_url = _env_str("MYSKY_DUPLEX_BASE_URL", "")
        if raw_base_url:
            base_url = validate_http_base_url(raw_base_url)
        elif raw_ws_url.lower().startswith(("http://", "https://")):
            base_url = validate_http_base_url(raw_ws_url)
        else:
            base_url = DEFAULT_DUPLEX_BASE_URL
        max_image_rounds = max(
            1, min(16, _env_int("MYSKY_DUPLEX_MAX_IMAGE_ROUNDS", DEFAULT_DUPLEX_MAX_IMAGE_ROUNDS))
        )
        evict_image_rounds = max(
            1,
            min(
                max_image_rounds,
                _env_int("MYSKY_DUPLEX_EVICT_IMAGE_ROUNDS", DEFAULT_DUPLEX_EVICT_IMAGE_ROUNDS),
            ),
        )
        silent_token_id = _env_int("MYSKY_DUPLEX_SILENT_TOKEN_ID", DEFAULT_DUPLEX_SILENT_TOKEN_ID)
        im_end_token_id = _env_int("MYSKY_DUPLEX_IM_END_TOKEN_ID", DEFAULT_DUPLEX_IM_END_TOKEN_ID)
        return cls(
            ws_url=raw_ws_url,
            base_url=base_url,
            model=_env_str("MYSKY_DUPLEX_MODEL", DEFAULT_DUPLEX_MODEL),
            profile=profile,
            api_key=_env_str("MYSKY_DUPLEX_API_KEY", ""),
            temperature=_env_float("MYSKY_DUPLEX_TEMPERATURE", 0.0),
            max_tokens=max(32, _env_int("MYSKY_DUPLEX_MAX_TOKENS", 160)),
            force_respond=_env_bool("MYSKY_DUPLEX_FORCE_RESPOND", True),
            connect_timeout_s=max(2.0, _env_float("MYSKY_DUPLEX_CONNECT_TIMEOUT_S", 10.0)),
            turn_timeout_s=max(2.0, _env_float("MYSKY_DUPLEX_TURN_TIMEOUT_S", 15.0)),
            max_parse_retries=max(0, min(3, _env_int("MYSKY_DUPLEX_MAX_PARSE_RETRIES", 0))),
            persistent_session=_env_bool("MYSKY_DUPLEX_PERSISTENT_SESSION", True),
            max_session_turns=max(
                1, _env_int("MYSKY_DUPLEX_MAX_SESSION_TURNS", cls.max_session_turns)
            ),
            evict_text_turns=_env_int("MYSKY_DUPLEX_EVICT_TEXT_TURNS", cls.evict_text_turns),
            prompt_protocol=cast(
                PromptProtocol,
                _env_choice(
                    "MYSKY_DUPLEX_PROMPT_PROTOCOL", ("skydive_17", "v32_stream"), "skydive_17"
                ),
            ),
            action_format=action_format,
            video_stream_fps=video_stream_fps,
            max_image_rounds=max_image_rounds,
            evict_image_rounds=evict_image_rounds,
            silent_token_id=silent_token_id,
            im_end_token_id=im_end_token_id,
            enable_thinking=_env_bool("MYSKY_DUPLEX_ENABLE_THINKING", False),
            image_uuid_cache=_env_bool("MYSKY_DUPLEX_IMAGE_UUID_CACHE", False),
            memo_tokenizer_path=_env_str("MYSKY_DUPLEX_MEMO_TOKENIZER_PATH", ""),
        )


@dataclass(frozen=True)
class UpdateSettings:
    """Environment-driven settings for periodic notify-only update checks and manual updates."""

    enabled: bool = True
    interval_hours: int = 24
    channel: UpdateChannel = "release"
    repo: str = DEFAULT_UPDATE_REPO
    api_base_url: str = DEFAULT_UPDATE_API_URL
    startup_delay_s: float = 30.0
    request_timeout_s: float = 10.0

    def __post_init__(self) -> None:
        if (
            isinstance(self.interval_hours, bool)
            or self.interval_hours not in ALLOWED_AUTO_UPDATE_INTERVAL_HOURS
        ):
            raise ValueError(
                f"Invalid auto_update_interval_hours={self.interval_hours!r}; "
                "expected one of 0, 6, 12, 24"
            )
        if self.channel not in ("release", "main"):
            raise ValueError(
                f"Invalid auto_update_channel={self.channel!r}; expected 'release' or 'main'"
            )
        validate_update_repo(self.repo)
        validate_update_api_url(self.api_base_url)
        if not math.isfinite(self.startup_delay_s) or self.startup_delay_s < 0.0:
            raise ValueError("startup_delay_s must be a non-negative finite number")
        if not math.isfinite(self.request_timeout_s) or self.request_timeout_s <= 0.0:
            raise ValueError("request_timeout_s must be a positive finite number")

    @classmethod
    def from_env(cls) -> UpdateSettings:
        interval = _env_int("MYSKY_AUTO_UPDATE_INTERVAL_HOURS", 24)
        channel = cast(
            UpdateChannel,
            _env_choice("MYSKY_AUTO_UPDATE_CHANNEL", ("release", "main"), "release"),
        )
        repo = validate_update_repo(
            _env_str("MYSKY_UPDATE_REPO", DEFAULT_UPDATE_REPO) or DEFAULT_UPDATE_REPO
        )
        api_base_url = validate_update_api_url(
            _env_str("MYSKY_UPDATE_API_URL", DEFAULT_UPDATE_API_URL) or DEFAULT_UPDATE_API_URL
        )
        startup_delay = _env_float("MYSKY_AUTO_UPDATE_STARTUP_DELAY_S", 30.0)
        if not math.isfinite(startup_delay) or startup_delay < 0.0:
            raise ValueError(
                "MYSKY_AUTO_UPDATE_STARTUP_DELAY_S must be a non-negative finite number"
            )
        timeout_s = _env_float("MYSKY_UPDATE_TIMEOUT_S", 10.0)
        if not math.isfinite(timeout_s) or timeout_s <= 0.0:
            raise ValueError("MYSKY_UPDATE_TIMEOUT_S must be a positive finite number")
        return cls(
            enabled=_env_bool("MYSKY_AUTO_UPDATE_ENABLED", True),
            interval_hours=interval,
            channel=channel,
            repo=repo,
            api_base_url=api_base_url,
            startup_delay_s=startup_delay,
            request_timeout_s=min(60.0, max(1.0, timeout_s)),
        )


@dataclass(frozen=True)
class AppSettings:
    gateway: GatewaySettings = field(default_factory=GatewaySettings)
    model: ModelSettings = field(default_factory=ModelSettings)
    audio: AudioSettings = field(default_factory=AudioSettings)
    safety: SafetySettings = field(default_factory=SafetySettings)
    ax_tree: AxTreeSettings = field(default_factory=AxTreeSettings)
    duplex: DuplexSettings = field(default_factory=DuplexSettings)
    gateway_url: str = "ws://127.0.0.1:8000/ws/session"
    update: UpdateSettings = field(default_factory=UpdateSettings)

    @classmethod
    def from_env(cls) -> AppSettings:
        gw = GatewaySettings.from_env()
        default_url = f"ws://{gw.host}:{gw.port}/ws/session"
        return cls(
            gateway=gw,
            model=ModelSettings.from_env(),
            audio=AudioSettings.from_env(),
            safety=SafetySettings.from_env(),
            ax_tree=AxTreeSettings.from_env(),
            duplex=DuplexSettings.from_env(),
            gateway_url=_env_str("MYSKY_GATEWAY_URL", default_url),
            update=UpdateSettings.from_env(),
        )
