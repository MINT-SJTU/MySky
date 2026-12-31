"""Cross-platform local desktop runtime for macOS, Linux X11, and Windows Win32."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import math
import os
import platform
import plistlib
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Sequence
from subprocess import (
    CalledProcessError as _SubprocessCalledProcessError,
)
from subprocess import (
    TimeoutExpired as _SubprocessTimeoutError,
)
from typing import Any, NamedTuple, TypeVar

from PIL import Image

from ..audio import (
    coerce_local_asr_model,
    is_apple_silicon,
    probe_local_asr_status,
    public_local_audio_capabilities,
    resolve_qwen3_asr_engine,
)
from ..config import DEFAULT_LOCAL_ASR_MODEL, SafetySettings
from ..protocol import (
    ActionKind,
    DesktopAction,
    ExecutionReceipt,
    FrameRecord,
    HeldPointer,
    MouseButton,
    NormCoord,
    clamp_scroll,
    normalize_key_name,
    now_ms,
    parse_canonical_hotkey,
)
from ..safety import SafetyGuard
from .base import (
    DesktopRuntime,
    DispatchAborted,
    PointerLease,
    PointerStuck,
    WindowInfo,
    compute_frame_digest,
    encode_frame_jpeg,
)
from .macos_ax import (
    _K_AX_ERROR_ACTION_UNSUPPORTED,
    _K_AX_ERROR_API_DISABLED,
    activate_macos_ax_at_point,
    macos_ax_is_trusted,
    parse_macos_window_identity,
    warm_macos_ax_for_pid,
)
from .win32_backend import (
    ensure_win32_dpi_awareness,
    normalize_windows_hotkey,
    parse_win32_window_identity,
    resolve_windows_open_target,
    win32_foreground_window,
    win32_grab_screen,
    win32_is_available,
    win32_monitor_bounds,
    win32_mouse_button,
    win32_mouse_click,
    win32_mouse_scroll,
    win32_move_cursor,
    win32_open_target,
    win32_pid_is_alive,
    win32_pointer_position,
    win32_scroll_window_at_point,
    win32_select_all,
    win32_send_hotkey,
    win32_tap_backspace,
    win32_type_text,
    win32_validate_text_input_target,
    win32_window_bounds,
)
from .win32_dxgi import (
    DxgiDesktopDuplicator,
    close_shared_dxgi_duplicator,
    dxgi_is_supported,
    get_shared_dxgi_duplicator,
)
from .win32_uia import (
    activate_win32_uia_at_point,
    check_win32_focused_text_target,
    win32_uia_is_available,
)

_K = TypeVar("_K")
_V = TypeVar("_V")
_ORIG_WIN32_TYPE_TEXT = win32_type_text
_ORIG_WIN32_VALIDATE_TEXT_INPUT_TARGET = win32_validate_text_input_target
_ORIG_CHECK_WIN32_FOCUSED_TEXT_TARGET = check_win32_focused_text_target
_STDLIB_SUBPROCESS = subprocess
_STDLIB_SUBPROCESS_RUN = subprocess.run

# Main-thread asyncio event loop ref so macOS worker threads (`asyncio.to_thread`) can drain
# the main thread's CFRunLoop and query `NSWorkspace.frontmostApplication()` without freezing.
_MAIN_THREAD_LOOP_LOCK = threading.Lock()
_MAIN_THREAD_LOOP_REF: weakref.ReferenceType[asyncio.AbstractEventLoop] | None = None
_LOGGER = logging.getLogger(__name__)
_MAX_RUNLOOP_DRAIN_ITERATIONS = 16
_LSAPPINFO_PATH = "/usr/bin/lsappinfo"
_LSAPPINFO_INFO_CMD: tuple[str, ...] = (
    _LSAPPINFO_PATH,
    "info",
    "-only",
    "pid",
    "-only",
    "name",
    "-only",
    "bundleid",
)
_SCREENCAPTURE_PATH = "/usr/sbin/screencapture"
_MACOS_MODERN_MAJOR_VERSION = 15
_MACOS_MSS_SLOW_FALLBACK_S = 2.0
_MACOS_SCREENCAPTURE_TIMEOUT_S = 5
_MACOS_FLOATING_OVERLAY_MIN_LAYER = 1000
_MACOS_DOCK_WINDOW_LEVEL = 20
_MACOS_DOCK_BUNDLE_ID = "com.apple.dock"
_MACOS_SAFE_MODAL_BUNDLE_IDS: frozenset[str] = frozenset({"com.apple.coreservices.uiagent"})
_MACOS_FULLSCREEN_PASS_THROUGH_BIDS: frozenset[str] = frozenset(
    {"com.apple.screencaptureui", "com.apple.notificationcenterui"}
)
_MACOS_CURSOR_WINDOW_MIN_LAYER = 2147483630
_CG_BITMAP_BYTE_ORDER_MASK = 0x7000
_CG_BITMAP_BYTE_ORDER_DEFAULT = 0x0000
_CG_BITMAP_BYTE_ORDER_32_LITTLE = 0x2000
_CG_BITMAP_BYTE_ORDER_32_BIG = 0x4000
_CG_BITMAP_FLOAT_COMPONENTS = 0x0100
_CG_BITMAP_ALPHA_INFO_MASK = 0x1F
_CG_ALPHA_FIRST_MODES = frozenset({2, 4, 6})
_CG_ALPHA_LAST_MODES = frozenset({1, 3, 5})
_LSAPPINFO_PID_RE = re.compile(r'(?:"pid"|\bpid)\s*=\s*(\d+)')
_LSAPPINFO_NAME_RE = re.compile(
    r'(?:"(?:LSDisplayName|CFBundleName|name)"|\b(?:LSDisplayName|CFBundleName|name))\s*=\s*"((?:[^"\\]|\\.)*)"'
)
_LSAPPINFO_HEADER_NAME_RE = re.compile(r'^\s*"((?:[^"\\]|\\.)*)"\s+ASN:', re.MULTILINE)
_LSAPPINFO_BUNDLE_ID_RE = re.compile(
    r'(?:"(?:CFBundleIdentifier|bundleid|bundleID)"|\b(?:CFBundleIdentifier|bundleid|bundleID))\s*=\s*"((?:[^"\\]|\\.)*)"'
)
_STRINGS_BUNDLE_NAME_RE = re.compile(r'"?CFBundle(?:Display)?Name"?\s*=\s*"((?:[^"\\]|\\.)*)"\s*;')
_APP_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")
_MACOS_APP_SEARCH_DIRS: tuple[str, ...] = (
    "/Applications",
    "/System/Applications",
    "/System/Applications/Utilities",
)
_MACOS_LOCALIZED_LPROJS: tuple[str, ...] = (
    "zh-Hans",
    "zh_CN",
    "zh-Hant",
    "zh_TW",
    "Base",
    "en",
)
_APP_NOT_FOUND_DETAIL = "app_not_found:try_canonical_name_or_https_url"
_QUARTZ_UNICODE_UNAVAILABLE = "blocked: macOS Quartz Unicode input unavailable"

_POINTER_ACTIONS = frozenset(
    {
        ActionKind.CLICK,
        ActionKind.DOUBLE_CLICK,
        ActionKind.RIGHT_CLICK,
        ActionKind.MOVE,
    }
)
_INDEPENDENT_POINTER_ACTIONS = frozenset(
    {
        ActionKind.CLICK,
        ActionKind.DOUBLE_CLICK,
        ActionKind.RIGHT_CLICK,
        ActionKind.MOVE,
        ActionKind.DRAG,
        ActionKind.DRAG_START,
        ActionKind.DRAG_MOVE,
    }
)
_WINDOWS_INDEPENDENT_POINTER_ACTIONS = _INDEPENDENT_POINTER_ACTIONS | frozenset({ActionKind.SCROLL})
_PLATFORM_TAGS: dict[str, str] = {"linux": "x11", "darwin": "macos", "windows": "win32"}
_X11_MOUSE_BUTTONS: dict[MouseButton, str] = {"left": "1", "middle": "2", "right": "3"}
_DRAG_INTERP_STEPS = 4
_DRAG_INTERP_SLEEP_S = 0.004
_MACOS_DRAG_HOVER_SETTLE_S = 0.015
_MACOS_DRAG_DOWN_SETTLE_S = 0.03
_MACOS_OPEN_APP_FOCUS_TIMEOUT_S = 0.5
_MACOS_OPEN_APP_FOCUS_POLL_S = 0.025
_MACOS_DOCK_CLICK_FOCUS_TIMEOUT_S = 0.25
_MACOS_DOCK_CLICK_FOCUS_POLL_S = 0.025
_ENV_PROTECTION_LOCK = threading.Lock()
_ENV_PROTECTION_CACHE_KEY: tuple[str, str, str, str] | None = None
_ENV_PROTECTION_GUARD: SafetyGuard | None = None


def _env_protection_guard() -> SafetyGuard:
    """Return a `SafetyGuard` reflecting current protection env vars (cached by env tuple)."""
    global _ENV_PROTECTION_CACHE_KEY, _ENV_PROTECTION_GUARD
    key = (
        os.environ.get("MYSKY_PROTECT_SENSITIVE_WINDOWS", ""),
        os.environ.get("MYSKY_PROTECT_SYSTEM_SETTINGS", ""),
        os.environ.get("MYSKY_PROTECTED_TITLES", ""),
        os.environ.get("MYSKY_PROTECTED_BUNDLE_IDS", ""),
    )
    with _ENV_PROTECTION_LOCK:
        if _ENV_PROTECTION_GUARD is not None and key == _ENV_PROTECTION_CACHE_KEY:
            return _ENV_PROTECTION_GUARD
        try:
            settings = SafetySettings.from_env()
        except Exception:
            defaults = SafetySettings()
            raw_titles = key[2].strip()
            parsed_titles = tuple(t.strip().lower() for t in raw_titles.split(",") if t.strip())
            titles = parsed_titles or defaults.protected_titles
            raw_bids = key[3].strip()
            parsed_bids = tuple(b.strip().lower() for b in raw_bids.split(",") if b.strip())
            bids = parsed_bids or defaults.protected_bundle_ids
            prot_sens = key[0].strip().lower() not in {"0", "false", "no", "off"}
            prot_sys = key[1].strip().lower() not in {"0", "false", "no", "off"}
            settings = SafetySettings(
                protected_titles=titles,
                protected_bundle_ids=bids,
                protect_sensitive_windows=prot_sens,
                protect_system_settings=prot_sys,
            )
        guard = SafetyGuard(settings)
        _ENV_PROTECTION_CACHE_KEY = key
        _ENV_PROTECTION_GUARD = guard
        return guard


class _OpenAppNotFoundError(RuntimeError):
    """Raised when a macOS application target cannot be resolved or launched."""


class _MacFrontmostApp(NamedTuple):
    pid: int | None
    app_name: str
    used_runloop: bool
    bundle_id: str


def register_macos_main_loop(loop: asyncio.AbstractEventLoop | None = None) -> None:
    """Register the main thread's running asyncio loop for macOS RunLoop pumping."""
    global _MAIN_THREAD_LOOP_REF
    if threading.current_thread() is not threading.main_thread():
        return
    if loop is None:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
    with _MAIN_THREAD_LOOP_LOCK:
        _MAIN_THREAD_LOOP_REF = weakref.ref(loop)


def _has_corefoundation_runloop() -> bool:
    try:
        import CoreFoundation
    except Exception:
        return False
    return callable(getattr(CoreFoundation, "CFRunLoopRunInMode", None)) and (
        getattr(CoreFoundation, "kCFRunLoopDefaultMode", None) is not None
    )


def _drain_macos_main_runloop(timeout_s: float = 0.0) -> bool:
    """Drain pending main-thread CoreFoundation RunLoop sources so NSWorkspace stays live.

    Must only execute on the main thread; returns True iff `CFRunLoopRunInMode` was pumped.
    """
    if threading.current_thread() is not threading.main_thread():
        return False
    try:
        import CoreFoundation
    except Exception:
        return False
    cf_run = getattr(CoreFoundation, "CFRunLoopRunInMode", None)
    default_mode = getattr(CoreFoundation, "kCFRunLoopDefaultMode", None)
    if not callable(cf_run) or default_mode is None:
        return False
    k_handled = int(getattr(CoreFoundation, "kCFRunLoopRunHandledSource", 4))
    for _ in range(_MAX_RUNLOOP_DRAIN_ITERATIONS):
        if cf_run(default_mode, 0.0, True) != k_handled:
            break
    if timeout_s > 0.0 and cf_run(default_mode, float(timeout_s), True) == k_handled:
        for _ in range(_MAX_RUNLOOP_DRAIN_ITERATIONS - 1):
            if cf_run(default_mode, 0.0, True) != k_handled:
                break
    return True


def _objc_autorelease_pool() -> Any:
    try:
        import objc

        pool = getattr(objc, "autorelease_pool", None)
        if callable(pool):
            return pool()
    except Exception:
        pass
    return contextlib.nullcontext()


def _unescape_quoted_string(raw_val: str) -> str:
    """Decode a double-quoted string value from `lsappinfo` or `.strings` output."""
    try:
        decoded = json.loads(f'"{raw_val}"')
        return decoded.strip() if isinstance(decoded, str) else ""
    except Exception:
        return raw_val.replace('\\"', '"').replace("\\\\", "\\").strip()


def _macos_major_version() -> int | None:
    """Parse the macOS major version from `platform.mac_ver()[0]`, or None outside macOS."""
    if sys.platform != "darwin" and platform.system().lower() != "darwin":
        return None
    try:
        raw_ver = platform.mac_ver()[0]
    except Exception:
        return None
    if not isinstance(raw_ver, str):
        return None
    head = raw_ver.strip().split(".", 1)[0]
    if head.isascii() and head.isdigit():
        major = int(head)
        return major if major > 0 else None
    return None


def _screencapture_path() -> str | None:
    """Locate macOS `screencapture` CLI, preferring `/usr/sbin/screencapture`."""
    if os.path.isfile(_SCREENCAPTURE_PATH) and os.access(_SCREENCAPTURE_PATH, os.X_OK):
        return _SCREENCAPTURE_PATH
    return shutil.which("screencapture")


def _macos_capture_backend_choice(*, prefer_screencapture: bool = False) -> str:
    """Resolve active macOS screen-capture backend (`screencapture` or `mss`)."""
    raw = os.environ.get("MYSKY_MACOS_CAPTURE_BACKEND", "auto").strip().lower()
    if raw == "screencapture":
        return "screencapture"
    if raw == "mss":
        return "mss"
    if prefer_screencapture:
        return "screencapture"
    major = _macos_major_version()
    if major is not None and major >= _MACOS_MODERN_MAJOR_VERSION and _screencapture_path():
        return "screencapture"
    return "mss"


def _parse_positive_int_env(name: str) -> int | None:
    raw = os.environ.get(name, "").strip()
    if not raw or not raw.isascii() or not raw.isdigit():
        return None
    val = int(raw)
    return val if 1 <= val <= 0x7FFFFFFF else None


_STDLIB_OS_KILL = os.kill


def _pid_is_alive(pid: int) -> bool:
    if pid <= 0:
        return False
    if sys.platform == "win32" and os.kill is _STDLIB_OS_KILL:
        return win32_pid_is_alive(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _macos_cgimage_raw_rgb_mode(bitmap_info: int, bpc: int, bpp: int) -> str | None:
    """Map CoreGraphics 32bpp/8bpc `bitmapInfo` to a Pillow raw RGB unpack mode."""
    if bpc != 8 or bpp != 32 or (bitmap_info & _CG_BITMAP_FLOAT_COMPONENTS):
        return None
    byte_order = bitmap_info & _CG_BITMAP_BYTE_ORDER_MASK
    alpha = bitmap_info & _CG_BITMAP_ALPHA_INFO_MASK
    if byte_order == _CG_BITMAP_BYTE_ORDER_32_LITTLE:
        if alpha in _CG_ALPHA_FIRST_MODES:
            return "BGRX"
        if alpha in _CG_ALPHA_LAST_MODES:
            return "XBGR"
        return None
    if byte_order in (_CG_BITMAP_BYTE_ORDER_DEFAULT, _CG_BITMAP_BYTE_ORDER_32_BIG):
        if alpha in _CG_ALPHA_FIRST_MODES:
            return "XRGB"
        if alpha in _CG_ALPHA_LAST_MODES:
            return "RGBX"
    return None


def _macos_cursor_window_level(quartz_mod: Any) -> int:
    """Return macOS Window Server cursor layer (`kCGCursorWindowLevelKey`, fallback `2147483630`)."""
    level_fn = getattr(quartz_mod, "CGWindowLevelForKey", None)
    cursor_key = getattr(quartz_mod, "kCGCursorWindowLevelKey", None)
    if callable(level_fn) and cursor_key is not None and not isinstance(cursor_key, bool):
        try:
            level = level_fn(cursor_key)
        except Exception:
            return _MACOS_CURSOR_WINDOW_MIN_LAYER
        if (
            not isinstance(level, bool)
            and isinstance(level, int)
            and level > _MACOS_FLOATING_OVERLAY_MIN_LAYER
        ):
            return level
    return _MACOS_CURSOR_WINDOW_MIN_LAYER


def _macos_dock_window_level(quartz_mod: Any) -> int:
    """Return macOS Dock window layer (`kCGDockWindowLevelKey`, fallback `20`)."""
    level_fn = getattr(quartz_mod, "CGWindowLevelForKey", None)
    dock_key = getattr(quartz_mod, "kCGDockWindowLevelKey", None)
    if callable(level_fn) and dock_key is not None and not isinstance(dock_key, bool):
        try:
            level = level_fn(dock_key)
        except Exception:
            return _MACOS_DOCK_WINDOW_LEVEL
        if not isinstance(level, bool) and isinstance(level, int) and level > 0:
            return level
    return _MACOS_DOCK_WINDOW_LEVEL


def _should_avoid_macos_appkit() -> bool:
    """Avoid `AppKit.NSWorkspace` on macOS 15+ unless explicitly opted in via env var."""
    if sys.platform != "darwin":
        return False
    mode = os.environ.get("MYSKY_MACOS_FRONTMOST_BACKEND", "auto").strip().lower()
    if mode == "nsworkspace":
        return False
    if mode == "lsappinfo":
        return True
    major = _macos_major_version()
    return major is not None and major >= _MACOS_MODERN_MAJOR_VERSION


def _use_macos_lsappinfo_frontmost() -> bool:
    return _should_avoid_macos_appkit() and _lsappinfo_available()


def _lsappinfo_available() -> bool:
    return os.path.isfile(_LSAPPINFO_PATH) and os.access(_LSAPPINFO_PATH, os.X_OK)


def _parse_lsappinfo_name(output: str) -> str:
    for pat in (_LSAPPINFO_NAME_RE, _LSAPPINFO_HEADER_NAME_RE):
        match = pat.search(output)
        if match:
            name = _unescape_quoted_string(match.group(1))
            if name:
                return name
    return ""


def _extract_lsappinfo_asn(output: str) -> str | None:
    asn = (output or "").strip()
    return asn if asn.startswith("ASN:") and len(asn.split()) == 1 else None


def _parse_lsappinfo_record(output: str) -> tuple[int, str, str] | None:
    m_pid = _LSAPPINFO_PID_RE.search(output)
    pid = _parse_positive_int(m_pid.group(1)) if m_pid else None
    if pid is None:
        return None
    m_bid = _LSAPPINFO_BUNDLE_ID_RE.search(output)
    bundle_id = _unescape_quoted_string(m_bid.group(1)) if m_bid else ""
    return (pid, _parse_lsappinfo_name(output), bundle_id)


_MACOS_LSAPPINFO_CACHE_TTL_S = 20.0
_MACOS_LSAPPINFO_CACHE_MAX = 256
_MACOS_LSAPPINFO_CACHE_LOCK = threading.Lock()
_MACOS_PID_INFO_CACHE: dict[int | tuple[int, int], tuple[float, tuple[str, str]]] = {}
_MACOS_ASN_INFO_CACHE: dict[str, tuple[float, tuple[int, str, str]]] = {}
_MACOS_BUNDLE_INFO_CACHE_MAX = 512
_MACOS_BUNDLE_INFO_LOCK = threading.Lock()
_MACOS_BUNDLE_INFO_CACHE: dict[str, tuple[tuple[Any, ...], tuple[str, frozenset[str]]]] = {}


def _macos_pid_cache_enabled() -> bool:
    """Enable process-level lsappinfo caches only on live macOS with unpatched `subprocess.run`."""
    return (
        sys.platform == "darwin"
        and subprocess is _STDLIB_SUBPROCESS
        and subprocess.run is _STDLIB_SUBPROCESS_RUN
    )


def _clear_macos_lsappinfo_caches() -> None:
    with _MACOS_LSAPPINFO_CACHE_LOCK:
        _MACOS_PID_INFO_CACHE.clear()
        _MACOS_ASN_INFO_CACHE.clear()


def _ttl_cache_get(cache: dict[_K, tuple[float, _V]], key: _K) -> _V | None:
    now = time.monotonic()
    with _MACOS_LSAPPINFO_CACHE_LOCK:
        entry = cache.get(key)
        if entry is None:
            return None
        if now < entry[0]:
            return entry[1]
        cache.pop(key, None)
        return None


def _ttl_cache_put_locked(cache: dict[_K, tuple[float, _V]], key: _K, val: _V, exp: float) -> None:
    if len(cache) >= _MACOS_LSAPPINFO_CACHE_MAX:
        now = time.monotonic()
        for k in [k for k, v in cache.items() if v[0] <= now]:
            cache.pop(k, None)
        if len(cache) >= _MACOS_LSAPPINFO_CACHE_MAX:
            cache.pop(next(iter(cache)), None)
    cache[key] = (exp, val)


_MACOS_LSAPPINFO_TIMEOUT_S = 0.8
_MACOS_SUBPROCESS_CANCEL_POLL_S = 0.015
_MACOS_LOOKUP_ABORT_TLS = threading.local()


@contextlib.contextmanager
def _macos_lookup_abort_scope(
    abort_check: Callable[[], bool] | None,
    *,
    deadline_mono: float | None = None,
) -> Iterator[None]:
    """Bind an abort predicate and optional wall-clock deadline for macOS helper lookups."""
    prev_fn = getattr(_MACOS_LOOKUP_ABORT_TLS, "fn", None)
    prev_deadline = getattr(_MACOS_LOOKUP_ABORT_TLS, "deadline", None)
    _MACOS_LOOKUP_ABORT_TLS.fn = abort_check
    _MACOS_LOOKUP_ABORT_TLS.deadline = deadline_mono
    try:
        yield
    finally:
        _MACOS_LOOKUP_ABORT_TLS.fn = prev_fn
        _MACOS_LOOKUP_ABORT_TLS.deadline = prev_deadline


def _run_macos_subprocess(
    args: Sequence[str],
    *,
    timeout_s: float,
    abort_check: Callable[[], bool] | None = None,
) -> subprocess.CompletedProcess[str]:
    """Run a short macOS helper CLI with strict wall-clock budget and cancel polling."""
    eff_abort: Callable[[], bool] | None = (
        abort_check if abort_check is not None else getattr(_MACOS_LOOKUP_ABORT_TLS, "fn", None)
    )
    if eff_abort is not None and eff_abort():
        raise DispatchAborted("cancelled", "cancelled")
    tls_deadline: float | None = getattr(_MACOS_LOOKUP_ABORT_TLS, "deadline", None)
    eff_timeout = max(0.0, float(timeout_s))
    if tls_deadline is not None:
        rem = tls_deadline - time.monotonic()
        if rem <= 0.0:
            raise _SubprocessTimeoutError(args, eff_timeout)
        eff_timeout = min(eff_timeout, rem)
    if eff_timeout <= 0.0:
        raise _SubprocessTimeoutError(args, eff_timeout)

    if subprocess is not _STDLIB_SUBPROCESS or subprocess.run is not _STDLIB_SUBPROCESS_RUN:
        proc_res = subprocess.run(
            list(args),
            stdout=subprocess.PIPE,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=eff_timeout,
        )
        if eff_abort is not None and eff_abort():
            raise DispatchAborted("cancelled", "cancelled")
        return proc_res

    deadline = time.monotonic() + eff_timeout
    proc = subprocess.Popen(
        list(args),
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
    )

    def _kill_and_reap() -> None:
        proc.kill()
        try:
            proc.communicate(timeout=0.2)
        except Exception:
            with contextlib.suppress(Exception):
                proc.wait(timeout=0.2)

    try:
        while True:
            if eff_abort is not None and eff_abort():
                _kill_and_reap()
                raise DispatchAborted("cancelled", "cancelled")
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                _kill_and_reap()
                raise _SubprocessTimeoutError(args, eff_timeout)
            slice_s = min(_MACOS_SUBPROCESS_CANCEL_POLL_S, remaining)
            try:
                stdout, _ = proc.communicate(timeout=slice_s)
                if eff_abort is not None and eff_abort():
                    raise DispatchAborted("cancelled", "cancelled")
                rc = 0 if proc.returncode is None else proc.returncode
                return subprocess.CompletedProcess(list(args), rc, stdout, "")
            except _SubprocessTimeoutError:
                continue
    except BaseException:
        if proc.poll() is None:
            with contextlib.suppress(Exception):
                proc.kill()
            with contextlib.suppress(Exception):
                proc.wait(timeout=0.2)
        if proc.stdout is not None:
            with contextlib.suppress(Exception):
                proc.stdout.close()
        raise


def _macos_frontmost_info_via_lsappinfo() -> tuple[int, str, str] | None:
    """Query live LaunchServices frontmost `(pid, app_name, bundle_id)` without AppKit."""
    deadline = time.monotonic() + 2.0
    try:
        proc_front = _run_macos_subprocess([_LSAPPINFO_PATH, "front"], timeout_s=2.0)
        asn = (
            _extract_lsappinfo_asn(proc_front.stdout or "") if proc_front.returncode == 0 else None
        )
        if asn is None:
            return None
        cache_on = _macos_pid_cache_enabled()
        if cache_on and (cached := _ttl_cache_get(_MACOS_ASN_INFO_CACHE, asn)) is not None:
            return cached
        rem = deadline - time.monotonic()
        if rem <= 0.0:
            return None
        proc_info = _run_macos_subprocess([*_LSAPPINFO_INFO_CMD, asn], timeout_s=rem)
        rec = _parse_lsappinfo_record(proc_info.stdout or "") if proc_info.returncode == 0 else None
        if rec is None or not rec[1]:
            return None
        if cache_on and rec[2]:
            exp = time.monotonic() + _MACOS_LSAPPINFO_CACHE_TTL_S
            pid_info = (rec[1], rec[2])
            with _MACOS_LSAPPINFO_CACHE_LOCK:
                _ttl_cache_put_locked(_MACOS_ASN_INFO_CACHE, asn, rec, exp)
                for k in [
                    k
                    for k, v in _MACOS_PID_INFO_CACHE.items()
                    if isinstance(k, tuple) and k[0] == rec[0] and v[1] != pid_info
                ]:
                    _MACOS_PID_INFO_CACHE.pop(k, None)
                _ttl_cache_put_locked(_MACOS_PID_INFO_CACHE, rec[0], pid_info, exp)
        return rec
    except DispatchAborted:
        raise
    except Exception:
        return None


class _MacOSBoundTarget(NamedTuple):
    window_id: int
    owner_pid: int
    layer: int
    owner_name: str
    title: str
    bundle_id: str = ""
    is_fullscreen: bool = False


def _macos_app_info_via_lsappinfo(
    pid: int, *, abort_check: Callable[[], bool] | None = None
) -> tuple[str, str] | None:
    """Query LaunchServices `(app_name, bundle_id)` for a macOS PID without AppKit."""
    if abort_check is not None and abort_check():
        raise DispatchAborted("cancelled", "cancelled")
    if pid <= 0 or not _lsappinfo_available():
        return None

    def _parse(output: str) -> tuple[str, str] | None:
        rec = _parse_lsappinfo_record(output)
        if rec is None or rec[0] != pid or not rec[2]:
            return None
        return (rec[1], rec[2])

    def _run_lsappinfo(args: list[str]) -> subprocess.CompletedProcess[str]:
        return _run_macos_subprocess(
            args, timeout_s=_MACOS_LSAPPINFO_TIMEOUT_S, abort_check=abort_check
        )

    try:
        proc = _run_lsappinfo([*_LSAPPINFO_INFO_CMD, str(pid)])
        if proc.returncode == 0 and (parsed := _parse(proc.stdout or "")) is not None:
            return parsed
        proc_find = _run_lsappinfo([_LSAPPINFO_PATH, "find", f"pid={pid}"])
        asn = _extract_lsappinfo_asn(proc_find.stdout or "") if proc_find.returncode == 0 else None
        if asn is None:
            return None
        proc_info = _run_lsappinfo([*_LSAPPINFO_INFO_CMD, asn])
        return _parse(proc_info.stdout or "") if proc_info.returncode == 0 else None
    except DispatchAborted:
        raise
    except Exception:
        return None


def _macos_app_info_for_pid(
    pid: int,
    *,
    abort_check: Callable[[], bool] | None = None,
    cache_token: int | None = None,
) -> tuple[str, str] | None:
    """Resolve `(app_name, bundle_id)` for a macOS PID; returns None if unverifiable."""
    eff_abort: Callable[[], bool] | None = (
        abort_check if abort_check is not None else getattr(_MACOS_LOOKUP_ABORT_TLS, "fn", None)
    )
    if eff_abort is not None and eff_abort():
        raise DispatchAborted("cancelled", "cancelled")
    if pid <= 0:
        return None
    eff_token: int | None = (
        cache_token if cache_token is not None else getattr(_MACOS_LOOKUP_ABORT_TLS, "wid", None)
    )
    cache_key: int | tuple[int, int] = (pid, eff_token) if eff_token is not None else pid
    cache_on = _macos_pid_cache_enabled()
    if cache_on and (cached := _ttl_cache_get(_MACOS_PID_INFO_CACHE, cache_key)) is not None:
        return cached
    result: tuple[str, str] | None = None
    if not _should_avoid_macos_appkit():
        try:
            with _objc_autorelease_pool():
                import AppKit

                ra_cls = getattr(AppKit, "NSRunningApplication", None)
                lookup = (
                    getattr(ra_cls, "runningApplicationWithProcessIdentifier_", None)
                    if ra_cls is not None
                    else None
                )
                if callable(lookup):
                    app = lookup(int(pid))
                    if eff_abort is not None and eff_abort():
                        raise DispatchAborted("cancelled", "cancelled")
                    if app is not None:
                        bid_fn = getattr(app, "bundleIdentifier", None)
                        name_fn = getattr(app, "localizedName", None)
                        bundle_id = str(bid_fn() or "").strip() if callable(bid_fn) else ""
                        app_name = str(name_fn() or "").strip() if callable(name_fn) else ""
                        if bundle_id:
                            result = (app_name, bundle_id)
        except DispatchAborted:
            raise
        except Exception:
            pass
    if result is None:
        result = _macos_app_info_via_lsappinfo(pid, abort_check=eff_abort)
    if cache_on and result is not None and result[0] and result[1]:
        exp = time.monotonic() + _MACOS_LSAPPINFO_CACHE_TTL_S
        with _MACOS_LSAPPINFO_CACHE_LOCK:
            _ttl_cache_put_locked(_MACOS_PID_INFO_CACHE, cache_key, result, exp)
    return result


def _is_macos_finder_app(app_name: str, bundle_id: str = "") -> bool:
    if bundle_id:
        return bundle_id.strip().lower() == "com.apple.finder"
    return app_name.strip().lower() in {"finder", "访达"}


def _parse_cg_window_bounds(raw_bounds: Any) -> tuple[int, int, int, int] | None:
    """Parse a Quartz `kCGWindowBounds` dict into `(x, y, width, height)` integers, or None."""
    if raw_bounds is None or not (isinstance(raw_bounds, dict) or hasattr(raw_bounds, "get")):
        return None
    vals: list[int] = []
    for key in ("X", "Y", "Width", "Height"):
        raw = raw_bounds.get(key)
        if isinstance(raw, bool) or not isinstance(raw, int | float):
            return None
        fval = float(raw)
        if not math.isfinite(fval):
            return None
        vals.append(round(fval))
    return (vals[0], vals[1], vals[2], vals[3])


def _is_fullscreen_bounds(
    win_bounds: tuple[int, int, int, int], screen_bounds: tuple[int, int, int, int]
) -> bool:
    wx, wy, ww, wh = win_bounds
    ox, oy, sw, sh = screen_bounds
    return wx <= ox + 2 and wy <= oy + 2 and wx + ww >= ox + sw - 2 and wy + wh >= oy + sh - 2


def _is_same_pid_transient_child(
    child_title: str,
    child_bounds: tuple[int, int, int, int],
    main_bounds: tuple[int, int, int, int],
    main_title: str = "",
) -> bool:
    """Return True when a smaller same-PID Layer-0 window is a transient child bubble/helper.

    Only three narrow overlay classes qualify to anchor onto an underlying same-PID main window:
    1. Ultra-thin untitled status/preview strips (e.g. bottom URL preview bar, `ch <= 40`,
       `<= 15%` area).
    2. Untitled in-window dropdown/completion popups below the title bar of a titled main window
       (e.g. Chrome Omnibox autocomplete or IME candidate panel: `bool(main_title.strip())`,
       strictly smaller than main, `<= 65%` area, contained within main bounds plus `<= 8px`
       shadow slack, and `cy >= my + 20`).
    3. Small transient bubbles with a distinct non-empty title (`cw <= 440`, `ch <= 280`,
       `< 15%` area), such as translate or save-password popups.

    Independent same-title, full-size untitled, untitled-parent, or normal-sized secondary windows
    never qualify and keep their own `window_id`, `title`, and `bounds`.
    """
    cx, cy, cw, ch = child_bounds
    mx, my, mw, mh = main_bounds
    if cw <= 0 or ch <= 0 or mw < 500 or mh < 350:
        return False
    child_area = cw * ch
    main_area = mw * mh
    if main_area <= 0 or child_area >= main_area:
        return False
    ov_w = max(0, min(cx + cw, mx + mw) - max(cx, mx))
    ov_h = max(0, min(cy + ch, my + mh) - max(cy, my))
    if (ov_w * ov_h) * 2 < child_area:
        return False
    norm_child = child_title.strip()
    norm_main = main_title.strip()
    if not norm_child:
        if ch <= 40 and child_area * 100 <= main_area * 15:
            return True
        return (
            bool(norm_main)
            and cw < mw
            and ch < mh
            and child_area * 100 <= main_area * 65
            and cx >= mx - 8
            and cy >= my + 20
            and cx + cw <= mx + mw + 8
            and cy + ch <= my + mh + 8
        )
    if norm_child == norm_main:
        return False
    return cw <= 440 and ch <= 280 and child_area * 100 < main_area * 15


def _read_strings_bundle_names(path: str) -> set[str] | None:
    names: set[str] = set()
    try:
        with open(path, "rb") as fh:
            raw = fh.read(256 * 1024)
    except OSError:
        return None
    if not raw:
        return names
    try:
        parsed = plistlib.loads(raw)
        if isinstance(parsed, dict):
            for key in ("CFBundleDisplayName", "CFBundleName"):
                val = parsed.get(key)
                if isinstance(val, str) and val.strip():
                    names.add(val.strip())
            return names
    except Exception:
        pass
    text = ""
    if raw.startswith((b"\xff\xfe", b"\xfe\xff")) or b"\x00" in raw[:64]:
        with contextlib.suppress(UnicodeDecodeError):
            text = raw.decode("utf-16")
    if not text:
        with contextlib.suppress(UnicodeDecodeError):
            text = raw.decode("utf-8")
    for m in _STRINGS_BUNDLE_NAME_RE.finditer(text):
        cleaned = _unescape_quoted_string(m.group(1))
        if cleaned:
            names.add(cleaned)
    return names


def _path_stat_sig(path: str) -> tuple[int, int, int, int] | None:
    try:
        st = os.stat(path)
        return (st.st_ino, st.st_mtime_ns, st.st_ctime_ns, st.st_size)
    except OSError:
        return None


def _read_macos_bundle_info(app_path: str) -> tuple[str, frozenset[str]]:
    """Read `(CFBundleIdentifier, bundle_names)` for a `.app` bundle once, cached by stat sig."""
    info_plist = os.path.join(app_path, "Contents", "Info.plist")
    res_dir = os.path.join(app_path, "Contents", "Resources")
    info_sig = _path_stat_sig(info_plist)
    res_sig = _path_stat_sig(res_dir)
    strings_paths: list[str] = []
    strings_sigs: list[tuple[int, int, int, int] | None] = []
    if res_sig is not None:
        for loc in _MACOS_LOCALIZED_LPROJS:
            sp = os.path.join(res_dir, f"{loc}.lproj", "InfoPlist.strings")
            sig = _path_stat_sig(sp)
            strings_sigs.append(sig)
            if sig is not None:
                strings_paths.append(sp)
    cache_sig: tuple[Any, ...] = (info_sig, res_sig, tuple(strings_sigs))
    with _MACOS_BUNDLE_INFO_LOCK:
        cached = _MACOS_BUNDLE_INFO_CACHE.get(app_path)
        if cached is not None and cached[0] == cache_sig:
            return cached[1]

    names: set[str] = set()
    base = os.path.basename(app_path.rstrip("/"))
    if base.lower().endswith(".app"):
        stem = base[:-4].strip()
        if stem:
            names.add(stem)
    bundle_id = ""
    read_ok = True
    if info_sig is not None:
        try:
            with open(info_plist, "rb") as fh:
                plist = plistlib.loads(fh.read(256 * 1024))
            if isinstance(plist, dict):
                raw_bid = plist.get("CFBundleIdentifier")
                if isinstance(raw_bid, str) and raw_bid.strip():
                    bundle_id = raw_bid.strip()
                for key in ("CFBundleDisplayName", "CFBundleName"):
                    val = plist.get(key)
                    if isinstance(val, str) and val.strip():
                        names.add(val.strip())
        except OSError:
            read_ok = False
        except Exception:
            pass
    for sp in strings_paths:
        sp_names = _read_strings_bundle_names(sp)
        if sp_names is None:
            read_ok = False
        else:
            names.update(sp_names)
    result = (bundle_id, frozenset(names))
    if read_ok:
        with _MACOS_BUNDLE_INFO_LOCK:
            if len(_MACOS_BUNDLE_INFO_CACHE) >= _MACOS_BUNDLE_INFO_CACHE_MAX:
                _MACOS_BUNDLE_INFO_CACHE.pop(next(iter(_MACOS_BUNDLE_INFO_CACHE)), None)
            _MACOS_BUNDLE_INFO_CACHE[app_path] = (cache_sig, result)
    return result


def _read_macos_bundle_names(app_path: str, file_manager: Any | None = None) -> set[str]:
    _, cached_names = _read_macos_bundle_info(app_path)
    names = set(cached_names)
    if file_manager is not None:
        try:
            disp = str(file_manager.displayNameAtPath_(app_path) or "").strip()
            if disp.lower().endswith(".app"):
                disp = disp[:-4].strip()
            if disp:
                names.add(disp)
        except Exception:
            pass
    return names


def _iter_macos_app_bundles(search_dirs: tuple[str, ...]) -> list[str]:
    bundles: list[str] = []
    seen: set[str] = set()
    for root in search_dirs:
        if not root or not os.path.isdir(root):
            continue
        try:
            entries = sorted(os.scandir(root), key=lambda e: e.name.lower())
        except OSError:
            continue
        for entry in entries:
            if entry.name.startswith("."):
                continue
            if entry.name.lower().endswith(".app") and entry.is_dir():
                if entry.path not in seen:
                    seen.add(entry.path)
                    bundles.append(entry.path)
                continue
            if entry.is_dir(follow_symlinks=False):
                try:
                    sub_entries = sorted(os.scandir(entry.path), key=lambda e: e.name.lower())
                except OSError:
                    continue
                for sub in sub_entries:
                    if sub.name.lower().endswith(".app") and sub.is_dir() and sub.path not in seen:
                        seen.add(sub.path)
                        bundles.append(sub.path)
    return bundles


def _extract_nsworkspace_frontmost(ws_cls: Any, *, used_runloop: bool) -> _MacFrontmostApp:
    ws = ws_cls.sharedWorkspace()
    app = ws.frontmostApplication()
    if app is None:
        return _MacFrontmostApp(None, "", used_runloop, "")
    pid = _parse_positive_int(app.processIdentifier())
    app_name = str(app.localizedName() or "").strip()
    bid_fn = getattr(app, "bundleIdentifier", None)
    bundle_id = str(bid_fn() or "").strip() if callable(bid_fn) else ""
    return _MacFrontmostApp(pid, app_name, used_runloop, bundle_id)


def _read_nsworkspace_on_main(ws_cls: Any, pump_timeout_s: float) -> _MacFrontmostApp:
    used_runloop = _drain_macos_main_runloop(timeout_s=pump_timeout_s)
    with _objc_autorelease_pool():
        return _extract_nsworkspace_frontmost(ws_cls, used_runloop=used_runloop)


def _read_macos_frontmost_app(
    ws_cls: Any,
    *,
    pump_timeout_s: float = 0.0,
) -> _MacFrontmostApp:
    """Read live macOS frontmost `(pid, app_name, bundle_id)` across main and worker threads.

    When running on a worker thread (such as `asyncio.to_thread` inside `mysky ui`), trampolines
    RunLoop draining and `NSWorkspace` reading onto the registered main-thread asyncio loop. When
    no responsive main-thread loop exists, falls back to live `/usr/bin/lsappinfo` (or fails closed
    if CoreFoundation is present and un-pumpable) rather than returning a frozen `NSWorkspace` cache.
    """
    if threading.current_thread() is threading.main_thread():
        return _read_nsworkspace_on_main(ws_cls, pump_timeout_s)

    with _MAIN_THREAD_LOOP_LOCK:
        main_loop = _MAIN_THREAD_LOOP_REF() if _MAIN_THREAD_LOOP_REF is not None else None
    if main_loop is not None and main_loop.is_running() and not main_loop.is_closed():
        done = threading.Event()
        state_lock = threading.Lock()
        abandoned = False
        result_box: list[_MacFrontmostApp] = []
        exc_box: list[Exception] = []

        def _run_on_main() -> None:
            with state_lock:
                if abandoned:
                    return
            try:
                result_box.append(_read_nsworkspace_on_main(ws_cls, pump_timeout_s))
            except Exception as exc:
                exc_box.append(exc)
            finally:
                done.set()

        try:
            main_loop.call_soon_threadsafe(_run_on_main)
        except RuntimeError:
            pass
        else:
            wait_s = max(0.25, pump_timeout_s + 0.25)
            if done.wait(timeout=wait_s):
                if exc_box:
                    raise exc_box[0]
                if result_box:
                    return result_box[0]
            with state_lock:
                abandoned = True
            if done.is_set():
                if exc_box:
                    raise exc_box[0]
                if result_box:
                    return result_box[0]

    if _lsappinfo_available():
        live = _macos_frontmost_info_via_lsappinfo()
        if live is None:
            return _MacFrontmostApp(None, "", False, "")
        return _MacFrontmostApp(live[0], live[1], False, live[2])

    if _has_corefoundation_runloop():
        return _MacFrontmostApp(None, "", False, "")

    return _extract_nsworkspace_frontmost(ws_cls, used_runloop=False)


# Standard macOS ANSI virtual key codes (`HIToolbox/Events.h`) shared by Quartz & AppleScript.
_MACOS_KEY_CODES: dict[str, int] = {
    "enter": 36,
    "tab": 48,
    "space": 49,
    "backspace": 51,
    "esc": 53,
    "delete": 117,
    "left": 123,
    "right": 124,
    "down": 125,
    "up": 126,
    "f1": 122,
    "f2": 120,
    "f3": 99,
    "f4": 118,
    "f5": 96,
    "f6": 97,
    "f7": 98,
    "f8": 100,
    "f9": 101,
    "f10": 109,
    "f11": 103,
    "f12": 111,
}
_MACOS_QUARTZ_KEYCODES: dict[str, int] = {
    **_MACOS_KEY_CODES,
    "a": 0,
    "s": 1,
    "d": 2,
    "f": 3,
    "h": 4,
    "g": 5,
    "z": 6,
    "x": 7,
    "c": 8,
    "v": 9,
    "b": 11,
    "q": 12,
    "w": 13,
    "e": 14,
    "r": 15,
    "y": 16,
    "t": 17,
    "1": 18,
    "2": 19,
    "3": 20,
    "4": 21,
    "6": 22,
    "5": 23,
    "=": 24,
    "9": 25,
    "7": 26,
    "-": 27,
    "minus": 27,
    "8": 28,
    "0": 29,
    "]": 30,
    "o": 31,
    "u": 32,
    "[": 33,
    "i": 34,
    "p": 35,
    "l": 37,
    "j": 38,
    "'": 39,
    "k": 40,
    ";": 41,
    "\\": 42,
    ",": 43,
    "/": 44,
    "n": 45,
    "m": 46,
    ".": 47,
    "`": 50,
    "cmd": 55,
    "shift": 56,
    "capslock": 57,
    "caps_lock": 57,
    "alt": 58,
    "ctrl": 59,
    "f17": 64,
    "f18": 79,
    "f19": 80,
    "f20": 90,
    "f13": 105,
    "f16": 106,
    "f14": 107,
    "f15": 113,
    "help": 114,
    "insert": 114,
    "home": 115,
    "pageup": 116,
    "page_up": 116,
    "pgup": 116,
    "end": 119,
    "pagedown": 121,
    "page_down": 121,
    "pgdn": 121,
}
_MACOS_QUARTZ_SHIFTED_KEYCODES: dict[str, int] = {
    "!": 18,
    "@": 19,
    "#": 20,
    "$": 21,
    "%": 23,
    "^": 22,
    "&": 26,
    "*": 28,
    "(": 25,
    ")": 29,
    "_": 27,
    "plus": 24,
    "{": 33,
    "}": 30,
    "|": 42,
    ":": 41,
    '"': 39,
    "<": 43,
    ">": 47,
    "?": 44,
    "~": 50,
}
_MACOS_QUARTZ_MOD_FLAG_ATTRS: dict[str, str] = {
    "cmd": "kCGEventFlagMaskCommand",
    "ctrl": "kCGEventFlagMaskControl",
    "alt": "kCGEventFlagMaskAlternate",
    "shift": "kCGEventFlagMaskShift",
}


def doctor_checks() -> dict[str, Any]:
    """Report OS display/input readiness and safety warnings without mutating system state."""
    system = platform.system().lower()
    warnings: list[str] = []
    apple_silicon = is_apple_silicon()
    mlx_audio_installed = _has_module("mlx_audio")
    sherpa_installed = _has_module("sherpa_onnx")
    local_asr_model = coerce_local_asr_model(
        os.environ.get("MYSKY_LOCAL_ASR_MODEL", ""), DEFAULT_LOCAL_ASR_MODEL
    )
    local_asr_dir = os.environ.get("MYSKY_LOCAL_ASR_MODEL_DIR", "").strip()
    local_asr_ready, local_asr_detail = probe_local_asr_status(local_asr_dir, model=local_asr_model)
    audio_caps = public_local_audio_capabilities()
    local_asr_engine = resolve_qwen3_asr_engine(local_asr_model, model_dir=local_asr_dir)
    if not sherpa_installed:
        audio_caps["silero_vad_ready"] = False
        audio_caps["neural_vad_ready"] = False
        audio_caps["gtcrn_denoiser_ready"] = False
        audio_caps["vad_backend"] = "energy"
        if local_asr_engine == "sherpa_onnx" and local_asr_ready:
            local_asr_ready = False
            local_asr_detail = "未安装 sherpa-onnx（运行 pip install 'mysky[local-asr]'）"
    if local_asr_engine == "mlx" and not mlx_audio_installed and local_asr_ready:
        local_asr_ready = False
        local_asr_detail = "未安装 mlx-audio（运行 pip install 'mysky[local-asr]'）"
    checks: dict[str, Any] = {
        "platform": system,
        "python": sys.version.split()[0],
        "mss_installed": _has_module("mss"),
        "apple_silicon": apple_silicon,
        "mlx_audio_installed": mlx_audio_installed,
        "sherpa_onnx_installed": sherpa_installed,
        "local_asr_model": local_asr_model,
        "local_asr_engine": local_asr_engine,
        "local_asr_ready": bool(local_asr_ready),
        "local_asr_files_present": bool(local_asr_ready),
        "local_asr_verified": False,
        "local_asr_detail": str(local_asr_detail),
        "silero_vad_ready": bool(audio_caps["silero_vad_ready"]),
        "neural_vad_ready": bool(audio_caps["neural_vad_ready"]),
        "gtcrn_denoiser_ready": bool(audio_caps["gtcrn_denoiser_ready"]),
        "vad_backend": str(audio_caps["vad_backend"]),
    }
    if not checks["mss_installed"]:
        warnings.append(
            "mss is not installed; screen capture requires `pip install 'mysky[desktop]'`"
        )
    raw_voice_ch = os.environ.get("MYSKY_VOICE_CHANNEL", "").strip().lower()
    voice_channel = "off" if raw_voice_ch == "off" else "local"
    if voice_channel == "local" and not local_asr_ready:
        warnings.append(f"local ASR not ready (MYSKY_VOICE_CHANNEL=local): {local_asr_detail}")
    if system == "linux":
        checks["display"] = os.environ.get("DISPLAY", "")
        checks["xdotool"] = bool(shutil.which("xdotool"))
        checks["xdg_open"] = bool(shutil.which("xdg-open"))
        if not checks["display"]:
            warnings.append(
                "DISPLAY is unset; X11 screen capture and input dispatch require an X display"
            )
        if not checks["xdotool"]:
            warnings.append("xdotool missing; foreground window protection and X11 input will fail")
    elif system == "darwin":
        checks["quartz_installed"] = _has_module("Quartz")
        checks["appkit_installed"] = _has_module("AppKit")
        checks["open_cli"] = bool(shutil.which("open"))
        checks["ax_trusted"] = macos_ax_is_trusted()
        checks["screencapture_cli"] = bool(_screencapture_path())
        checks["macos_capture_backend"] = _macos_capture_backend_choice()
        if not checks["quartz_installed"]:
            warnings.append(
                "Quartz (pyobjc-framework-Quartz) missing; macOS window/pointer/Unicode text "
                "input unavailable; install via `pip install 'mysky[desktop]'`"
            )
        if not checks["appkit_installed"]:
            warnings.append(
                "AppKit (pyobjc-framework-Cocoa) missing; macOS foreground window verification "
                "requires `pip install 'mysky[desktop]'`"
            )
        if not checks["ax_trusted"]:
            warnings.append(
                "macOS Accessibility permission (AXIsProcessTrusted) not granted; independent "
                "green-cursor clicking will pause and UI accessibility tree extraction will "
                "degrade to screenshot-only mode"
            )
        if checks["macos_capture_backend"] == "screencapture" and not checks["screencapture_cli"]:
            warnings.append(
                "screencapture CLI missing; macOS screen capture backend 'screencapture' will fail"
            )
    elif system == "windows":
        checks["win32_available"] = win32_is_available()
        checks["dxgi_available"] = dxgi_is_supported()
        checks["uia_available"] = win32_uia_is_available()
        checks["dpi_aware"] = ensure_win32_dpi_awareness()
        win_mode = os.environ.get("MYSKY_WINDOWS_CAPTURE_BACKEND", "auto").strip().lower()
        if win_mode == "gdi":
            checks["windows_capture_backend"] = "win32_gdi"
        elif win_mode == "mss":
            checks["windows_capture_backend"] = "mss" if checks["mss_installed"] else "win32_gdi"
        elif checks["dxgi_available"]:
            checks["windows_capture_backend"] = "dxgi"
        else:
            checks["windows_capture_backend"] = "mss" if checks["mss_installed"] else "win32_gdi"
        if not checks["win32_available"]:
            warnings.append("Win32 user32/kernel32 ctypes bindings unavailable")
        if checks["win32_available"] and not checks["uia_available"]:
            warnings.append(
                "Windows UI Automation COM unavailable; independent green-cursor clicking will pause"
            )
    checks["warnings"] = warnings
    return checks


def _has_module(name: str) -> bool:
    try:
        __import__(name)
        return True
    except Exception:
        return False


def _parse_positive_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    if isinstance(value, str):
        raw = value.strip()
        if raw.isascii() and raw.isdigit():
            parsed = int(raw)
            return parsed if parsed > 0 else None
    return None


def _xdotool_query(*args: str) -> str | None:
    proc = subprocess.run(
        ["xdotool", *args],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        timeout=2,
    )
    return proc.stdout if proc.returncode == 0 else None


def _parse_xdotool_shell_kv(stdout: str, keys: tuple[str, ...]) -> dict[str, int]:
    wanted = set(keys)
    vals: dict[str, int] = {}
    for line in stdout.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            if k in wanted and v.lstrip("-").isdigit():
                vals[k] = int(v)
    return vals


class LocalDesktopRuntime(DesktopRuntime):
    """Real OS desktop runtime with clean platform dispatch for macOS and Linux X11."""

    _MACOS_REPLACE_SELECT_SETTLE_S = 0.045
    _MACOS_REPLACE_DELETE_SETTLE_S = 0.025
    _MACOS_VK_ANSI_A = 0
    _MACOS_VK_DELETE = 51

    def __init__(
        self,
        monitor_index: int = 1,
        *,
        capture_exclusions_provider: (
            Callable[[], tuple[frozenset[int], frozenset[int]]] | None
        ) = None,
        independent_cursor: bool | None = None,
    ) -> None:
        self.monitor_index = max(1, monitor_index)
        self.system = platform.system().lower()
        self._macos_prefer_screencapture = False
        self._macos_quartz_exclude_disabled = False
        self._macos_quartz_exclude_fallback_reason: str | None = None
        self._macos_quartz_exclude_warned = False
        self._capture_exclusions_provider = capture_exclusions_provider
        self._env_exclude_pid = _parse_positive_int_env("MYSKY_CAPTURE_EXCLUDE_PID")
        self._env_shell_pid = _parse_positive_int_env("MYSKY_SHELL_PID")
        self._independent_cursor_override = independent_cursor
        self._green_cursor_px: tuple[int, int] | None = None
        self._green_cursor_norm: NormCoord | None = None
        self._last_macos_foreground_win: WindowInfo | None = None
        self._configured_protected_title: Callable[[str], bool] | None = None
        self._configured_protected_bundle_id: Callable[[str], bool] | None = None
        self._win32_dxgi: DxgiDesktopDuplicator | None = None
        self._win32_dxgi_disabled = False
        self._win32_dxgi_lock = threading.Lock()
        self._pointer_lease = PointerLease(os_up=self._lease_os_up)
        register_macos_main_loop()

    @property
    def held_pointer(self) -> HeldPointer | None:
        return self._pointer_lease.held

    @property
    def pointer_stuck(self) -> bool:
        return self._pointer_lease.stuck

    def set_max_hold_s(self, seconds: float) -> None:
        self._pointer_lease.max_hold_s = float(seconds)

    def set_on_pointer_stuck(self, cb: Callable[[], None] | None) -> None:
        self._pointer_lease.set_on_stuck(cb)

    def _lease_os_up(self, button: MouseButton, pt: tuple[int, int]) -> None:
        self._os_mouse_button(button, pt, down=False, check=True)

    def release_held_pointer(self) -> bool:
        """Idempotently release any active cross-turn held OS mouse button via the lease."""
        return self._pointer_lease.release_all()

    def _to_drag_screen(
        self, coord: NormCoord, bounds: tuple[int, int, int, int]
    ) -> tuple[int, int]:
        return (
            self._update_green_cursor(coord, bounds)
            if self.system in {"darwin", "windows"}
            else self._to_screen(coord, bounds)
        )

    def _reject_if_independent_drag(
        self, action: DesktopAction, bounds: tuple[int, int, int, int]
    ) -> None:
        if not self.uses_independent_cursor(action):
            return
        if action.target is not None:
            self._update_green_cursor(action.target, bounds)
        os_label = "macOS" if self.system == "darwin" else "Windows"
        raise DispatchAborted(
            "blocked",
            f"blocked: {os_label} independent activation unavailable "
            f"({action.kind.value} requires moving the {os_label} pointer)",
        )

    def _interp_drag_steps(
        self,
        start_px: tuple[int, int],
        end_px: tuple[int, int],
        emit: Callable[[int, int], None],
    ) -> None:
        sx, sy = start_px
        ex, ey = end_px
        steps = 1 if (sx, sy) == (ex, ey) else _DRAG_INTERP_STEPS
        for idx in range(1, steps + 1):
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            t = idx / steps
            mx, my = round(sx + (ex - sx) * t), round(sy + (ey - sy) * t)
            emit(mx, my)
            self._pointer_lease.record_step((mx, my))
            if idx < steps:
                time.sleep(_DRAG_INTERP_SLEEP_S)

    def _os_move_for_drag_start(self, pt: tuple[int, int]) -> None:
        if self.system == "linux":
            if self.pointer_position() != pt:
                subprocess.run(
                    ["xdotool", "mousemove", "--sync", str(pt[0]), str(pt[1])],
                    check=True,
                    timeout=5,
                )
        elif self.system == "windows":
            win32_move_cursor(pt[0], pt[1])
        elif self.system == "darwin":
            import Quartz

            self._macos_move_cursor(Quartz, (float(pt[0]), float(pt[1])))

    def _os_mouse_button(
        self,
        button: MouseButton,
        pt: tuple[int, int],
        *,
        down: bool,
        check: bool = True,
    ) -> None:
        if self.system == "linux":
            cmd = ["xdotool", "mousedown" if down else "mouseup", _X11_MOUSE_BUTTONS[button]]
            proc = subprocess.run(cmd, check=check, timeout=5)
            if proc.returncode != 0:
                raise _SubprocessCalledProcessError(proc.returncode, cmd)
        elif self.system == "windows":
            win32_mouse_button(button, down=down)
        elif self.system == "darwin":
            import Quartz

            down_ev, _, up_ev, cg_btn = self._macos_drag_event_spec(Quartz, button)
            ev = Quartz.CGEventCreateMouseEvent(
                None, down_ev if down else up_ev, (float(pt[0]), float(pt[1])), cg_btn
            )
            if ev is None:
                raise RuntimeError("CGEventCreateMouseEvent returned None")
            Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

    def _os_drag_move(
        self, button: MouseButton, start_px: tuple[int, int], end_px: tuple[int, int]
    ) -> None:
        if self.system == "linux":
            subprocess.run(
                ["xdotool", "mousemove", "--sync", str(end_px[0]), str(end_px[1])],
                check=True,
                timeout=8,
            )
            self._pointer_lease.record_step(end_px)
        elif self.system == "windows":
            self._interp_drag_steps(start_px, end_px, win32_move_cursor)
        elif self.system == "darwin":
            import Quartz

            _, drag_ev, _, cg_btn = self._macos_drag_event_spec(Quartz, button)

            def _post_drag(mx: int, my: int) -> None:
                ev = Quartz.CGEventCreateMouseEvent(None, drag_ev, (float(mx), float(my)), cg_btn)
                if ev is None:
                    raise RuntimeError("CGEventCreateMouseEvent returned None")
                Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)

            self._interp_drag_steps(start_px, end_px, _post_drag)
            self._macos_warp_cursor(
                Quartz, (float(end_px[0]), float(end_px[1])), label="macOS drag cursor"
            )

    @contextlib.contextmanager
    def _release_pointer_on_error(self) -> Iterator[None]:
        """Release the held mouse button if an OS drag/move step raises."""
        try:
            yield
        except Exception:
            self._pointer_lease.release_all(suppress_stuck=False)
            raise
        except BaseException:
            self._pointer_lease.release_all(suppress_stuck=True)
            raise

    def _dispatch_drag_start(self, action: DesktopAction, *, release_after: bool = False) -> str:
        assert action.target is not None
        bounds = self._effective_screen_bounds()
        self._reject_if_independent_drag(action, bounds)
        btn: MouseButton = action.button or "left"
        sx, sy = self._to_screen(action.target, bounds)
        end_px = (
            self._to_screen(action.end_target, bounds) if action.end_target is not None else None
        )
        bound_targets: list[tuple[int, int, _MacOSBoundTarget]] = []
        ignored_backdrops: frozenset[tuple[int, int, int]] = frozenset()
        if self.system == "darwin":
            pts = [(sx, sy)] if end_px is None or end_px == (sx, sy) else [(sx, sy), end_px]
            bound_targets, ignored_backdrops = self._macos_gate_drag_targets(pts, bounds=bounds)
        self._os_move_for_drag_start((sx, sy))
        if self.system == "darwin" and not self._sleep_dispatch_settle(_MACOS_DRAG_HOVER_SETTLE_S):
            raise DispatchAborted("cancelled", "cancelled")
        self._recheck_before_input((sx, sy))
        if self.system == "darwin":
            self._macos_assert_bound_targets_unchanged(
                bound_targets, bounds=bounds, ignored_backdrops=ignored_backdrops
            )
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
        cur_gen = self._pointer_lease.press(
            btn,
            action.target,
            (sx, sy),
            lambda b, pt: self._os_mouse_button(b, pt, down=True, check=True),
            abort_check=self._is_dispatch_cancelled,
        )
        tag = _PLATFORM_TAGS[self.system]
        if action.end_target is not None:
            with self._release_pointer_on_error():
                ex, ey = self._to_drag_screen(action.end_target, bounds)
                if (ex, ey) != (sx, sy):
                    if self.system == "darwin":
                        if not self._sleep_dispatch_settle(_MACOS_DRAG_DOWN_SETTLE_S):
                            raise DispatchAborted("cancelled", "cancelled")
                        self._recheck_before_input(None)
                        self._macos_assert_bound_targets_unchanged(
                            bound_targets, bounds=bounds, ignored_backdrops=ignored_backdrops
                        )
                        if self._is_dispatch_cancelled():
                            raise DispatchAborted("cancelled", "cancelled")
                    self._os_drag_move(btn, (sx, sy), (ex, ey))
                self._pointer_lease.touch(cur_gen, action.end_target, (ex, ey))
            if release_after:
                self._pointer_lease.release_all(target_px=(ex, ey), suppress_stuck=False)
                return f"{tag} drag ({sx},{sy})->({ex},{ey})"
            return f"{tag} drag_start {btn} ({sx},{sy})->({ex},{ey})"
        self._to_drag_screen(action.target, bounds)
        return f"{tag} drag_start {btn} ({sx},{sy})"

    def _dispatch_drag_move(self, action: DesktopAction) -> str:
        assert action.target is not None
        bounds = self._effective_screen_bounds()
        self._reject_if_independent_drag(action, bounds)
        held, cur_px, cur_gen = self._pointer_lease.snapshot()
        if held is None:
            raise RuntimeError("no_held_pointer")
        with self._release_pointer_on_error():
            if self.system == "darwin":
                self._macos_gate_drag_targets(
                    [self._to_screen(action.target, bounds)], bounds=bounds
                )
            ex, ey = self._to_drag_screen(action.target, bounds)
            self._os_drag_move(held.button, cur_px or (ex, ey), (ex, ey))
            self._pointer_lease.touch(cur_gen, action.target, (ex, ey))
        return f"{_PLATFORM_TAGS[self.system]} drag_move {held.button} ({ex},{ey})"

    def _dispatch_release(self, action: DesktopAction) -> str:
        tag = _PLATFORM_TAGS[self.system]
        held, cur_px, _ = self._pointer_lease.snapshot(allow_stuck=True)
        if held is None:
            return f"{tag} release noop"
        tx, ty = cur_px if cur_px is not None else self._to_screen(held.coord)
        with self._release_pointer_on_error():
            if action.target is not None and not self._pointer_lease.stuck:
                bounds = self._effective_screen_bounds()
                if self.system == "darwin":
                    self._macos_gate_drag_targets(
                        [self._to_screen(action.target, bounds)], bounds=bounds
                    )
                ex, ey = self._to_drag_screen(action.target, bounds)
                if (ex, ey) != (tx, ty):
                    self._os_drag_move(held.button, (tx, ty), (ex, ey))
                tx, ty = ex, ey
        self._pointer_lease.release_all(target_px=(tx, ty), suppress_stuck=False)
        return f"{tag} release {held.button} ({tx},{ty})"

    def _active_win32_dxgi(self) -> DxgiDesktopDuplicator | None:
        if self.system != "windows" or self._win32_dxgi_disabled:
            return None
        mode = os.environ.get("MYSKY_WINDOWS_CAPTURE_BACKEND", "auto").strip().lower()
        if mode in {"mss", "gdi"} or not dxgi_is_supported():
            return None
        with self._win32_dxgi_lock:
            if self._win32_dxgi is None:
                self._win32_dxgi = get_shared_dxgi_duplicator(self.monitor_index)
            return self._win32_dxgi

    def _disable_win32_dxgi(self, exc: Exception) -> None:
        dupl: DxgiDesktopDuplicator | None = None
        with self._win32_dxgi_lock:
            if not self._win32_dxgi_disabled:
                self._win32_dxgi_disabled = True
                _LOGGER.warning(
                    "Windows DXGI capture unavailable (%s); falling back to mss/GDI",
                    type(exc).__name__,
                )
            dupl = self._win32_dxgi
            self._win32_dxgi = None
        if dupl is not None:
            close_shared_dxgi_duplicator(self.monitor_index, target=dupl)

    def requires_stable_window_id(self) -> bool:
        """Require verifiable OS window IDs when using the real platform foreground query."""
        return type(self).foreground_window is LocalDesktopRuntime.foreground_window

    def _independent_cursor_enabled(self) -> bool:
        if self.system not in {"darwin", "windows"}:
            return False
        if self._independent_cursor_override is not None:
            return self._independent_cursor_override
        raw = (
            os.environ.get("MYSKY_MACOS_INDEPENDENT_CURSOR", "")
            if self.system == "darwin"
            else (
                os.environ.get("MYSKY_WINDOWS_INDEPENDENT_CURSOR")
                or os.environ.get("MYSKY_INDEPENDENT_CURSOR")
                or ""
            )
        )
        return raw.strip().lower() not in {"0", "false", "no", "off"}

    def _macos_strict_independent_cursor(self) -> bool:
        """Opt-in strict mode forbidding physical pointer fallback for macOS cross-window clicks/drags."""
        return self.system == "darwin" and os.environ.get(
            "MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", ""
        ).strip().lower() in {"1", "true", "yes", "on"}

    def uses_independent_cursor(self, action: DesktopAction | None = None) -> bool:
        if not self._independent_cursor_enabled():
            return False
        if action is None:
            return True
        if self.system == "windows":
            return action.kind in _WINDOWS_INDEPENDENT_POINTER_ACTIONS
        if self._macos_strict_independent_cursor():
            return action.kind in _INDEPENDENT_POINTER_ACTIONS
        return action.kind in _POINTER_ACTIONS

    def green_cursor_position(self) -> tuple[int, int] | None:
        """Return the independent green cursor's logical screen `(x, y)` position, if set."""
        return self._green_cursor_px

    def green_cursor_norm(self) -> NormCoord | None:
        """Return the independent green cursor's normalized `[0, 1000]` position, if set."""
        return self._green_cursor_norm

    def _update_green_cursor(
        self, target: NormCoord, bounds: tuple[int, int, int, int] | None = None
    ) -> tuple[int, int]:
        px, py = self._to_screen(target, bounds)
        self._green_cursor_norm = target
        self._green_cursor_px = (px, py)
        return (px, py)

    def expected_pointer_after(self, action: DesktopAction) -> tuple[int, int] | None:
        if self.uses_independent_cursor(action):
            return None
        return super().expected_pointer_after(action)

    def _has_custom_foreground_window(self) -> bool:
        return (
            type(self).foreground_window is not LocalDesktopRuntime.foreground_window
            or "foreground_window" in self.__dict__
        )

    def configure_protection_predicates(
        self,
        *,
        is_protected_title: Callable[[str], bool] | None = None,
        is_protected_bundle_id: Callable[[str], bool] | None = None,
    ) -> None:
        self._configured_protected_title = is_protected_title
        self._configured_protected_bundle_id = is_protected_bundle_id

    @staticmethod
    def _is_window_protected(
        win: WindowInfo,
        is_protected_title: Callable[[str], bool] | None,
        is_protected_bundle_id: Callable[[str], bool] | None,
    ) -> bool:
        return bool(
            (is_protected_bundle_id and win.bundle_id and is_protected_bundle_id(win.bundle_id))
            or (
                is_protected_title
                and any(
                    cand and is_protected_title(cand)
                    for cand in (win.app_name, win.owner_name, win.title)
                )
            )
        )

    def _resolve_protection_predicates(
        self,
        *,
        is_protected_title: Callable[[str], bool] | None = None,
        is_protected_bundle_id: Callable[[str], bool] | None = None,
    ) -> tuple[Callable[[str], bool], Callable[[str], bool]]:
        prep = self._get_pinned_prep() or {}
        raw_title = prep.get("_is_protected_title")
        raw_bid = prep.get("_is_protected_bundle_id")
        prot_title: Callable[[str], bool] | None = is_protected_title or (
            raw_title if callable(raw_title) else self._configured_protected_title
        )
        prot_bid: Callable[[str], bool] | None = is_protected_bundle_id or (
            raw_bid if callable(raw_bid) else self._configured_protected_bundle_id
        )
        if prot_title is None or prot_bid is None:
            env_guard = _env_protection_guard()
            prot_title = prot_title or env_guard.is_protected_window
            prot_bid = prot_bid or env_guard.is_protected_bundle_id
        return prot_title, prot_bid

    def _maybe_warm_macos_ax_window(
        self,
        win: WindowInfo | None,
        *,
        is_protected_title: Callable[[str], bool] | None = None,
        is_protected_bundle_id: Callable[[str], bool] | None = None,
    ) -> None:
        """Best-effort lightweight AX warm-up for non-protected macOS apps."""
        if self.system != "darwin" or not self._independent_cursor_enabled():
            return
        if win is None or not win.readable or not win.window_id:
            return
        prot_title, prot_bid = self._resolve_protection_predicates(
            is_protected_title=is_protected_title,
            is_protected_bundle_id=is_protected_bundle_id,
        )
        if self._is_window_protected(win, prot_title, prot_bid):
            return
        ident = parse_macos_window_identity(win.window_id)
        if ident is None:
            return
        pid, _ = ident
        with contextlib.suppress(Exception):
            warm_macos_ax_for_pid(pid)

    @staticmethod
    def _validate_type_text(text: str) -> bytes:
        if "\x00" in text:
            raise ValueError("text must not contain NUL bytes")
        return text.encode("utf-8")

    @staticmethod
    def _supports_quartz_unicode(quartz: Any, *, require_command_flag: bool = False) -> bool:
        ok = (
            callable(getattr(quartz, "CGEventCreateKeyboardEvent", None))
            and callable(getattr(quartz, "CGEventSetFlags", None))
            and callable(getattr(quartz, "CGEventKeyboardSetUnicodeString", None))
            and callable(getattr(quartz, "CGEventPost", None))
            and isinstance(getattr(quartz, "kCGHIDEventTap", None), int)
        )
        if not ok:
            return False
        if require_command_flag:
            return isinstance(getattr(quartz, "kCGEventFlagMaskCommand", None), int)
        return True

    def _sleep_dispatch_settle(self, duration_s: float, *, poll_s: float = 0.01) -> bool:
        """Sleep up to `duration_s` in cancel-aware slices; returns False immediately if cancelled."""
        deadline = time.monotonic() + max(0.0, duration_s)
        while time.monotonic() < deadline:
            if self._is_dispatch_cancelled():
                return False
            time.sleep(min(poll_s, max(0.0, deadline - time.monotonic())))
        return not self._is_dispatch_cancelled()

    @staticmethod
    def _compute_fallback_scroll_target(
        screen_bounds: tuple[int, int, int, int],
        window_bounds: tuple[int, int, int, int] | None,
    ) -> tuple[int, int] | None:
        ox, oy, sw, sh = screen_bounds
        if window_bounds is None:
            return (ox + sw // 2, oy + sh // 2)
        wx, wy, ww, wh = window_bounds
        ix0 = max(ox, wx)
        iy0 = max(oy, wy)
        ix1 = min(ox + sw, wx + ww)
        iy1 = min(oy + sh, wy + wh)
        if ix1 > ix0 and iy1 > iy0:
            return (ix0 + (ix1 - ix0) // 2, iy0 + (iy1 - iy0) // 2)
        return None

    @staticmethod
    def _linux_window_bounds(window_id: str) -> tuple[int, int, int, int] | None:
        if not window_id.startswith("x11:") or not shutil.which("xdotool"):
            return None
        wid = window_id[4:].strip()
        if not wid.isdigit():
            return None
        try:
            stdout = _xdotool_query("getwindowgeometry", "--shell", wid)
            if stdout is None:
                return None
            vals = _parse_xdotool_shell_kv(stdout, ("X", "Y", "WIDTH", "HEIGHT"))
            if (
                all(k in vals for k in ("X", "Y", "WIDTH", "HEIGHT"))
                and vals["WIDTH"] > 0
                and vals["HEIGHT"] > 0
            ):
                return (vals["X"], vals["Y"], vals["WIDTH"], vals["HEIGHT"])
        except Exception:
            return None
        return None

    def _prepare_targetless_scroll(self) -> dict[str, Any]:
        pinned = self._get_pinned_prep() or {}
        exp_win = pinned.get("_expected_window")
        win_bounds = exp_win.bounds if isinstance(exp_win, WindowInfo) else None
        if win_bounds is None and self.system == "linux" and isinstance(exp_win, WindowInfo):
            win_bounds = self._linux_window_bounds(exp_win.window_id)
        elif win_bounds is None and self.system == "windows" and isinstance(exp_win, WindowInfo):
            win_bounds = win32_window_bounds(exp_win.window_id)
        scroll_pt = self._compute_fallback_scroll_target(
            self._effective_screen_bounds(), win_bounds
        )
        if scroll_pt is None:
            raise DispatchAborted(
                "blocked",
                "blocked: foreground window outside target display",
            )
        return {"scroll_target_px": scroll_pt}

    def prepare_action(self, action: DesktopAction) -> dict[str, Any] | None:
        """Stage pre-dispatch metadata (scroll anchor, Quartz typing check, OS app lookup)
        BEFORE final live safety checks so no blocking lookup runs after verification.
        """
        if action.kind is ActionKind.SCROLL and action.target is None:
            if self.system in {"darwin", "linux", "windows"}:
                return self._prepare_targetless_scroll()
            return None
        if action.kind is ActionKind.TYPE_TEXT:
            self._validate_type_text(action.text)
            if self.system == "darwin":
                try:
                    import Quartz

                    if self._supports_quartz_unicode(Quartz, require_command_flag=action.replace):
                        return {"direct_quartz_type": True}
                except Exception:
                    pass
                raise DispatchAborted("blocked", _QUARTZ_UNICODE_UNAVAILABLE)
            return None
        if action.kind is ActionKind.OPEN_APP and self.system == "darwin":
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            cmd = self._resolve_macos_open_cmd(action.text)
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            if cmd is None:
                return {"macos_open_not_found": True}
            return {"macos_open_cmd": cmd}
        if action.kind is ActionKind.OPEN_APP and self.system == "windows":
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            target = resolve_windows_open_target(action.text)
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            if target is None:
                return {"windows_open_not_found": True}
            return {"windows_open_target": target}
        return None

    def _select_mss_monitor(self, sct: Any) -> dict[str, int]:
        idx = min(self.monitor_index, len(sct.monitors) - 1)
        return sct.monitors[idx]

    def _grab_mss(self) -> Image.Image:
        import mss

        mss_cls = getattr(mss, "MSS", mss.mss)
        # Open a fresh mss context per call so worker-thread captures stay X11/GDI thread-safe.
        with mss_cls() as sct:
            mon = self._select_mss_monitor(sct)
            shot = sct.grab(mon)
            return Image.frombuffer("RGB", shot.size, shot.bgra, "raw", "BGRX", 0, 1).copy()

    def _grab_macos_screencapture(self) -> Image.Image:
        sc_bin = _screencapture_path()
        if not sc_bin:
            raise RuntimeError("macOS screencapture binary not found")
        display_idx = max(1, int(self.monitor_index))
        fd, tmp_path = tempfile.mkstemp(prefix="mysky-cap-", suffix=".bmp")
        try:
            os.close(fd)
            cmd = [sc_bin, "-x", "-D", str(display_idx), "-t", "bmp", tmp_path]
            try:
                proc = subprocess.run(
                    cmd,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.PIPE,
                    timeout=_MACOS_SCREENCAPTURE_TIMEOUT_S,
                    check=False,
                )
            except _SubprocessTimeoutError as exc:
                raise RuntimeError(
                    f"macOS screencapture timed out after {_MACOS_SCREENCAPTURE_TIMEOUT_S}s "
                    f"(display={display_idx})"
                ) from exc
            except OSError as exc:
                raise RuntimeError(f"macOS screencapture failed to execute: {exc}") from exc

            if proc.returncode != 0:
                raw_err = proc.stderr
                if isinstance(raw_err, bytes):
                    err_msg = raw_err.decode("utf-8", errors="replace").strip()
                else:
                    err_msg = str(raw_err or "").strip()
                detail = f": {err_msg}" if err_msg else ""
                raise RuntimeError(
                    f"macOS screencapture failed (rc={proc.returncode}, display={display_idx})"
                    f"{detail}"
                )

            try:
                file_size = os.path.getsize(tmp_path)
            except OSError as exc:
                raise RuntimeError(
                    f"macOS screencapture produced no readable output (display={display_idx})"
                ) from exc
            if file_size <= 0:
                raise RuntimeError(
                    f"macOS screencapture produced an empty capture (display={display_idx}; "
                    "check macOS Screen Recording permission)"
                )

            try:
                with Image.open(tmp_path) as im:
                    rgb = im.convert("RGB")
                    rgb.load()
                    return rgb
            except Exception as exc:
                raise RuntimeError(
                    f"macOS screencapture output could not be decoded as an image: {exc}"
                ) from exc
        finally:
            with contextlib.suppress(OSError):
                os.unlink(tmp_path)

    def screen_bounds(self) -> tuple[int, int, int, int]:
        """Return `(origin_x, origin_y, width, height)` for the target monitor."""
        if self.system == "darwin" and _has_module("Quartz"):
            import Quartz

            display_id = self._select_macos_display(Quartz)
            bounds = Quartz.CGDisplayBounds(display_id)
            return (
                round(bounds.origin.x),
                round(bounds.origin.y),
                round(bounds.size.width),
                round(bounds.size.height),
            )
        if self.system == "windows":
            ensure_win32_dpi_awareness()
            win_bounds = win32_monitor_bounds(self.monitor_index)
            if win_bounds is not None:
                return win_bounds
        if _has_module("mss"):
            import mss

            mss_cls = getattr(mss, "MSS", mss.mss)
            with mss_cls() as sct:
                mon = self._select_mss_monitor(sct)
                return (
                    int(mon.get("left", 0)),
                    int(mon.get("top", 0)),
                    int(mon["width"]),
                    int(mon["height"]),
                )
        img = self.capture_image()
        return (0, 0, img.width, img.height)

    def _to_screen(
        self, target: NormCoord, bounds: tuple[int, int, int, int] | None = None
    ) -> tuple[int, int]:
        ox, oy, width, height = bounds if bounds is not None else self._effective_screen_bounds()
        rx, ry = target.to_device_px(width, height)
        return ox + rx, oy + ry

    def _select_macos_display(self, quartz: Any) -> Any:
        try:
            err, displays, count = quartz.CGGetActiveDisplayList(16, None, None)
            if err == 0 and count and displays:
                idx = min(self.monitor_index - 1, len(displays) - 1)
                return displays[idx]
        except Exception:
            pass
        return quartz.CGMainDisplayID()

    def screen_size(self) -> tuple[int, int]:
        _, _, width, height = self.screen_bounds()
        return (width, height)

    def _active_macos_capture_exclusions(self) -> tuple[frozenset[int], frozenset[int]]:
        if self._capture_exclusions_provider is not None:
            raw_wids, raw_pids = self._capture_exclusions_provider()
            return frozenset(raw_wids), frozenset(raw_pids)
        pid = self._env_exclude_pid
        if pid is not None:
            if not _pid_is_alive(pid):
                self._env_exclude_pid = None
                return frozenset(), frozenset()
            return frozenset(), frozenset({pid})
        return frozenset(), frozenset()

    def _grab_macos_quartz_excluding_windows(
        self,
        excluded_wids: frozenset[int],
        excluded_pids: frozenset[int],
    ) -> tuple[Image.Image | None, str]:
        """Composite the target macOS display while omitting MySky's own visible overlays.

        Returns `(image, status)` where `status` distinguishes `"ok"`, `"no_overlay"`
        (no registered overlay window is currently on screen), and `"unavailable"`
        (Quartz composite failed or returned an unusable image).
        """
        if not excluded_wids and not excluded_pids:
            return None, "no_overlay"
        with _objc_autorelease_pool():
            import Quartz

            req_callables = (
                "CGWindowListCopyWindowInfo",
                "CGWindowListCreateImageFromArray",
                "CGDisplayBounds",
                "CGImageGetWidth",
                "CGImageGetHeight",
                "CGImageGetBytesPerRow",
                "CGImageGetBitsPerPixel",
                "CGImageGetBitsPerComponent",
                "CGImageGetBitmapInfo",
                "CGImageGetDataProvider",
                "CGDataProviderCopyData",
            )
            if not all(callable(getattr(Quartz, name, None)) for name in req_callables):
                return None, "unavailable"
            opt_on_screen = getattr(Quartz, "kCGWindowListOptionOnScreenOnly", None)
            null_wid = getattr(Quartz, "kCGNullWindowID", None)
            img_default = getattr(Quartz, "kCGWindowImageDefault", None)
            if opt_on_screen is None or null_wid is None or img_default is None:
                return None, "unavailable"

            raw_windows = Quartz.CGWindowListCopyWindowInfo(opt_on_screen, null_wid)
            if not raw_windows:
                return None, "unavailable"

            cursor_level = _macos_cursor_window_level(Quartz)
            keep_wids: list[int] = []
            excluded_count = 0
            for entry in raw_windows:
                if not hasattr(entry, "get"):
                    continue
                wid = entry.get("kCGWindowNumber")
                if isinstance(wid, bool) or not isinstance(wid, int) or wid <= 0:
                    continue
                pid = entry.get("kCGWindowOwnerPID")
                pid_int = pid if (not isinstance(pid, bool) and isinstance(pid, int)) else None
                layer = entry.get("kCGWindowLayer", 0)
                layer_int = layer if (not isinstance(layer, bool) and isinstance(layer, int)) else 0
                if wid in excluded_wids or (
                    pid_int is not None
                    and pid_int in excluded_pids
                    and layer_int >= _MACOS_FLOATING_OVERLAY_MIN_LAYER
                ):
                    excluded_count += 1
                    continue
                # Omit macOS Window Server cursor sprites so model frames match cursor-free
                # `screencapture -x` captures without counting them as MySky overlays.
                if layer_int >= cursor_level:
                    continue
                keep_wids.append(wid)

            if excluded_count == 0:
                return None, "no_overlay"
            if not keep_wids:
                return None, "unavailable"

            display_id = self._select_macos_display(Quartz)
            display_bounds = Quartz.CGDisplayBounds(display_id)
            cg_img = Quartz.CGWindowListCreateImageFromArray(display_bounds, keep_wids, img_default)
            if cg_img is None:
                return None, "unavailable"

            width = int(Quartz.CGImageGetWidth(cg_img))
            height = int(Quartz.CGImageGetHeight(cg_img))
            bpc = int(Quartz.CGImageGetBitsPerComponent(cg_img))
            bpp = int(Quartz.CGImageGetBitsPerPixel(cg_img))
            bpr = int(Quartz.CGImageGetBytesPerRow(cg_img))
            bitmap_info = int(Quartz.CGImageGetBitmapInfo(cg_img))
            raw_mode = _macos_cgimage_raw_rgb_mode(bitmap_info, bpc, bpp)
            if raw_mode is None or width <= 0 or height <= 0 or bpr < width * 4:
                return None, "unavailable"

            provider = Quartz.CGImageGetDataProvider(cg_img)
            if provider is None:
                return None, "unavailable"
            raw_data = Quartz.CGDataProviderCopyData(provider)
            if raw_data is None:
                return None, "unavailable"
            try:
                buf: Any = memoryview(raw_data)
            except TypeError:
                buf = bytes(raw_data)
            if len(buf) < bpr * height:
                return None, "unavailable"
            img = Image.frombuffer("RGB", (width, height), buf, "raw", raw_mode, bpr, 1)
            owned = img.convert("RGB") if img.mode != "RGB" else img.copy()
            return owned, "ok"

    def capture_image(self) -> Image.Image:
        if self.system == "windows":
            ensure_win32_dpi_awareness()
            dxgi = self._active_win32_dxgi()
            if dxgi is not None:
                try:
                    return dxgi.grab()
                except Exception as exc:
                    self._disable_win32_dxgi(exc)
            mode = os.environ.get("MYSKY_WINDOWS_CAPTURE_BACKEND", "auto").strip().lower()
            if mode != "gdi" and _has_module("mss"):
                try:
                    return self._grab_mss()
                except Exception:
                    pass
            win_bounds = win32_monitor_bounds(self.monitor_index)
            if win_bounds is not None:
                return win32_grab_screen(win_bounds)
            return self._grab_mss()
        if self.system != "darwin":
            return self._grab_mss()
        if self._last_macos_foreground_win is not None:
            self._maybe_warm_macos_ax_window(self._last_macos_foreground_win)
        elif self._has_custom_foreground_window():
            with contextlib.suppress(Exception):
                self._maybe_warm_macos_ax_window(self.foreground_window())
        raw_mode = os.environ.get("MYSKY_MACOS_CAPTURE_BACKEND", "auto").strip().lower()
        if raw_mode not in {"screencapture", "mss"} and not self._macos_quartz_exclude_disabled:
            excluded_wids, excluded_pids = self._active_macos_capture_exclusions()
            if excluded_wids or excluded_pids:
                t0 = time.monotonic()
                excluded_img: Image.Image | None = None
                exclude_status = "unavailable"
                try:
                    excluded_img, exclude_status = self._grab_macos_quartz_excluding_windows(
                        excluded_wids, excluded_pids
                    )
                except Exception as exc:
                    excluded_img = None
                    exclude_status = f"error:{type(exc).__name__}"
                elapsed_s = time.monotonic() - t0
                if elapsed_s > _MACOS_MSS_SLOW_FALLBACK_S:
                    self._macos_quartz_exclude_disabled = True
                    self._macos_quartz_exclude_fallback_reason = "slow_capture"
                    if not self._macos_quartz_exclude_warned:
                        self._macos_quartz_exclude_warned = True
                        _LOGGER.warning(
                            "macOS Quartz overlay exclusion exceeded %.1fs (%.2fs); "
                            "falling back to standard capture for subsequent frames",
                            _MACOS_MSS_SLOW_FALLBACK_S,
                            elapsed_s,
                        )
                elif excluded_img is None and exclude_status != "no_overlay":
                    self._macos_quartz_exclude_fallback_reason = exclude_status
                    if not self._macos_quartz_exclude_warned:
                        self._macos_quartz_exclude_warned = True
                        _LOGGER.warning(
                            "macOS Quartz overlay exclusion unavailable (%s); "
                            "falling back to standard capture",
                            exclude_status,
                        )
                if excluded_img is not None:
                    return excluded_img
        backend = _macos_capture_backend_choice(
            prefer_screencapture=self._macos_prefer_screencapture
        )
        if backend == "screencapture":
            return self._grab_macos_screencapture()
        if raw_mode == "mss":
            return self._grab_mss()
        t0 = time.monotonic()
        try:
            img = self._grab_mss()
        except Exception:
            if _screencapture_path():
                self._macos_prefer_screencapture = True
                return self._grab_macos_screencapture()
            raise
        if time.monotonic() - t0 > _MACOS_MSS_SLOW_FALLBACK_S and _screencapture_path():
            self._macos_prefer_screencapture = True
        return img

    def _can_use_win32_dxgi_fast_frame(self) -> bool:
        return (
            self.system == "windows"
            and "capture_image" not in self.__dict__
            and type(self).capture_image is LocalDesktopRuntime.capture_image
            and self._active_win32_dxgi() is not None
        )

    def _capture_win32_dxgi_frame(
        self,
        dxgi: DxgiDesktopDuplicator,
        frame_seq: int,
        *,
        max_width: int,
        quality: int,
        last_digest: str | None = None,
        force: bool = True,
        pre_capture_allow: Callable[[WindowInfo], bool] | None = None,
    ) -> tuple[bool, FrameRecord | None]:
        """Fast-path DXGI capture; returns `(handled, frame_or_none)`."""
        win_before = self.foreground_window()
        if pre_capture_allow is not None and not pre_capture_allow(win_before):
            return True, None
        try:
            img, (nat_w, nat_h), epoch = dxgi.grab_for_encode(max_width=max_width)
            digest = dxgi.get_cached_digest(epoch)
            if digest is None:
                digest = compute_frame_digest(img)
                dxgi.set_cached_digest(epoch, digest)
            if last_digest is not None and not force and digest == last_digest:
                return True, None
            win_after = self.foreground_window()
            jpeg_bytes = dxgi.get_cached_jpeg(epoch, max_width, quality)
            if jpeg_bytes is None:
                jpeg_bytes, _ = encode_frame_jpeg(
                    img, max_width=max_width, quality=quality, digest=digest
                )
                dxgi.set_cached_jpeg(epoch, max_width, quality, jpeg_bytes)
            return True, FrameRecord(
                frame_seq=frame_seq,
                captured_ms=now_ms(),
                width=nat_w,
                height=nat_h,
                jpeg_bytes=jpeg_bytes,
                digest=digest,
                window_title=win_after.title,
                window_app=win_after.app_name,
                window_owner=win_after.owner_name,
                window_id=win_after.window_id,
                window_readable=bool(win_before.readable and win_after.readable),
                window_stable=bool(win_before == win_after),
                pre_window_title=win_before.title,
                pre_window_app=win_before.app_name,
                pre_window_owner=win_before.owner_name,
                pre_window_id=win_before.window_id,
                pre_handoff_target_id=win_before.handoff_target_id,
                handoff_target_id=win_after.handoff_target_id,
                pre_window_bundle_id=win_before.bundle_id,
                window_bundle_id=win_after.bundle_id,
            )
        except Exception as exc:
            self._disable_win32_dxgi(exc)
            return False, None

    def capture_frame(
        self,
        frame_seq: int,
        *,
        max_width: int = 1280,
        quality: int = 85,
    ) -> FrameRecord:
        if (
            self._can_use_win32_dxgi_fast_frame()
            and (dxgi := self._active_win32_dxgi()) is not None
        ):
            handled, frame = self._capture_win32_dxgi_frame(
                dxgi, frame_seq, max_width=max_width, quality=quality
            )
            if handled and frame is not None:
                return frame
        return super().capture_frame(frame_seq, max_width=max_width, quality=quality)

    def capture_if_changed(
        self,
        frame_seq: int,
        *,
        last_digest: str,
        force: bool = False,
        max_width: int = 1280,
        quality: int = 85,
        pre_capture_allow: Callable[[WindowInfo], bool] | None = None,
    ) -> FrameRecord | None:
        if (
            self._can_use_win32_dxgi_fast_frame()
            and (dxgi := self._active_win32_dxgi()) is not None
        ):
            handled, frame = self._capture_win32_dxgi_frame(
                dxgi,
                frame_seq,
                max_width=max_width,
                quality=quality,
                last_digest=last_digest,
                force=force,
                pre_capture_allow=pre_capture_allow,
            )
            if handled:
                return frame
        return super().capture_if_changed(
            frame_seq,
            last_digest=last_digest,
            force=force,
            max_width=max_width,
            quality=quality,
            pre_capture_allow=pre_capture_allow,
        )

    @staticmethod
    def _visible_layer0_windows(windows: Any) -> list[dict[str, Any]]:
        visible: list[dict[str, Any]] = []
        for win in windows:
            layer = win.get("kCGWindowLayer", 0)
            if isinstance(layer, bool) or layer != 0:
                continue
            alpha = win.get("kCGWindowAlpha", 1.0)
            if isinstance(alpha, int | float) and alpha <= 0:
                continue
            raw_bounds = win.get("kCGWindowBounds")
            if raw_bounds is not None:
                parsed = _parse_cg_window_bounds(raw_bounds)
                if parsed is not None and (parsed[2] <= 1 or parsed[3] <= 1):
                    continue
            visible.append(win)
        return visible

    @staticmethod
    def _select_macos_primary_window(
        visible_l0: list[dict[str, Any]], pid: int
    ) -> tuple[dict[str, Any], str, tuple[int, int, int, int] | None]:
        """Anchor transient same-PID child bubbles to their underlying main Layer-0 window.

        Scans ONLY the contiguous leading block of Layer-0 windows owned by `pid` (stopping at
        the first window of any other PID) so another app covering `pid` is never bypassed. Any
        non-empty titles of skipped same-PID overlays (e.g. 'Translate this page?' or 'Save
        password?') are preserved in the returned title so protected-window checks always apply.
        """
        same_pid_run: list[dict[str, Any]] = []
        for win in visible_l0:
            if _parse_positive_int(win.get("kCGWindowOwnerPID")) != pid:
                break
            same_pid_run.append(win)
        top = same_pid_run[0]
        top_bounds = _parse_cg_window_bounds(top.get("kCGWindowBounds"))
        if top_bounds is not None and (top_bounds[2] <= 0 or top_bounds[3] <= 0):
            top_bounds = None

        primary = top
        primary_bounds = top_bounds
        skipped_overlays: list[dict[str, Any]] = []
        if top_bounds is not None and len(same_pid_run) > 1:
            for idx in range(1, len(same_pid_run)):
                cand = same_pid_run[idx]
                if _parse_positive_int(cand.get("kCGWindowNumber")) is None:
                    continue
                cand_bounds = _parse_cg_window_bounds(cand.get("kCGWindowBounds"))
                if cand_bounds is None or cand_bounds[2] <= 0 or cand_bounds[3] <= 0:
                    continue
                cand_title = str(cand.get("kCGWindowName") or "").strip()
                overlays = same_pid_run[:idx]
                if all(
                    (ov_bounds := _parse_cg_window_bounds(ov.get("kCGWindowBounds"))) is not None
                    and _is_same_pid_transient_child(
                        str(ov.get("kCGWindowName") or "").strip(),
                        ov_bounds,
                        cand_bounds,
                        cand_title,
                    )
                    for ov in overlays
                ):
                    primary = cand
                    primary_bounds = cand_bounds
                    skipped_overlays = overlays
                    break

        title_parts: list[str] = []
        primary_title = str(primary.get("kCGWindowName") or "").strip()
        if primary_title:
            title_parts.append(primary_title)
        for ov in skipped_overlays:
            ov_title = str(ov.get("kCGWindowName") or "").strip()
            if ov_title and ov_title not in title_parts:
                title_parts.append(ov_title)
        return primary, " | ".join(title_parts), primary_bounds

    @classmethod
    def _macos_resolve_foreground_windows(
        cls, visible_l0: list[dict[str, Any]], front: _MacFrontmostApp
    ) -> WindowInfo:
        pid = front.pid
        assert pid is not None
        app_name = front.app_name
        bundle_id = front.bundle_id
        top = visible_l0[0] if visible_l0 else None
        if top is None:
            if _is_macos_finder_app(app_name, bundle_id):
                return WindowInfo(
                    title="Desktop",
                    app_name=app_name,
                    owner_name=app_name,
                    window_id=f"cgdesktop:{pid}",
                    readable=True,
                    bundle_id=bundle_id,
                )
            return WindowInfo(
                title="",
                app_name=app_name,
                window_id="",
                readable=False,
                bundle_id=bundle_id,
            )

        owner_pid = _parse_positive_int(top.get("kCGWindowOwnerPID"))
        if owner_pid != pid:
            win_num = _parse_positive_int(top.get("kCGWindowNumber"))
            owner_name = str(top.get("kCGWindowOwnerName") or "").strip()
            title = str(top.get("kCGWindowName") or "").strip()
            has_own_l0 = any(
                _parse_positive_int(w.get("kCGWindowOwnerPID")) == pid for w in visible_l0
            )
            if _is_macos_finder_app(app_name, bundle_id) and not has_own_l0:
                return WindowInfo(
                    title=f"Desktop | {title}" if title else "Desktop",
                    app_name=app_name,
                    owner_name=owner_name or app_name,
                    window_id=f"cgdesktop:{pid}",
                    readable=True,
                    bundle_id=bundle_id,
                )
            handoff_wid = (
                f"cgwin:{owner_pid}:{win_num}"
                if owner_pid is not None
                and win_num is not None
                and owner_name
                and owner_name != app_name
                else ""
            )
            return WindowInfo(
                title=title,
                app_name=app_name,
                owner_name=owner_name,
                window_id="",
                readable=False,
                handoff_target_id=handoff_wid,
                bundle_id=bundle_id,
            )

        primary, combined_title, primary_bounds = cls._select_macos_primary_window(visible_l0, pid)
        primary_wid = _parse_positive_int(primary.get("kCGWindowNumber"))
        primary_owner = str(primary.get("kCGWindowOwnerName") or "").strip()
        if primary_wid is None:
            return WindowInfo(
                title=combined_title,
                app_name=app_name,
                owner_name=primary_owner,
                window_id="",
                readable=False,
                bundle_id=bundle_id,
            )
        return WindowInfo(
            title=combined_title,
            app_name=app_name,
            owner_name=primary_owner,
            window_id=f"cgwin:{pid}:{primary_wid}",
            readable=True,
            bounds=primary_bounds,
            bundle_id=bundle_id,
        )

    @classmethod
    def _macos_foreground_inprocess(cls) -> WindowInfo | None:
        try:
            import Quartz
        except Exception:
            return None
        copy_fn = getattr(Quartz, "CGWindowListCopyWindowInfo", None)
        if not callable(copy_fn):
            return None

        use_lsappinfo = _use_macos_lsappinfo_frontmost()
        ws_cls: Any | None = None
        if not use_lsappinfo:
            try:
                import AppKit
            except Exception:
                return None
            ws_cls = getattr(AppKit, "NSWorkspace", None)
            if ws_cls is None:
                return None

        def _read_front(pump_timeout_s: float = 0.0) -> _MacFrontmostApp:
            if use_lsappinfo:
                live = _macos_frontmost_info_via_lsappinfo()
                if live is None:
                    return _MacFrontmostApp(None, "", False, "")
                return _MacFrontmostApp(live[0], live[1], False, live[2])
            return _read_macos_frontmost_app(ws_cls, pump_timeout_s=pump_timeout_s)

        opts = int(getattr(Quartz, "kCGWindowListOptionOnScreenOnly", 1)) | int(
            getattr(Quartz, "kCGWindowListExcludeDesktopElements", 16)
        )
        null_wid = int(getattr(Quartz, "kCGNullWindowID", 0))
        try:
            front = _read_front(0.0)
            if front.pid is None or not front.app_name:
                return WindowInfo(readable=False, bundle_id=front.bundle_id)
            used_runloop = front.used_runloop
            for attempt in range(2):
                windows = copy_fn(opts, null_wid) or []
                after = _read_front(0.0)
                if after.pid is None or not after.app_name:
                    return WindowInfo(
                        title="",
                        app_name=front.app_name,
                        window_id="",
                        readable=False,
                        bundle_id=after.bundle_id or front.bundle_id,
                    )
                if (
                    after.pid != front.pid
                    or after.app_name != front.app_name
                    or (front.bundle_id and after.bundle_id and after.bundle_id != front.bundle_id)
                ):
                    return WindowInfo(
                        title="",
                        app_name=after.app_name or front.app_name,
                        owner_name=front.app_name,
                        window_id="",
                        readable=False,
                        bundle_id=after.bundle_id or front.bundle_id,
                    )
                if after.bundle_id and not front.bundle_id:
                    front = _MacFrontmostApp(
                        front.pid, front.app_name, used_runloop, after.bundle_id
                    )
                visible_l0 = cls._visible_layer0_windows(windows)
                top = visible_l0[0] if visible_l0 else None
                owner_pid = _parse_positive_int(top.get("kCGWindowOwnerPID")) if top else None
                if (
                    attempt == 0
                    and used_runloop
                    and owner_pid is not None
                    and owner_pid != front.pid
                ):
                    refreshed = _read_front(0.01)
                    if refreshed.pid is None or not refreshed.app_name:
                        return WindowInfo(
                            title="",
                            app_name=front.app_name,
                            window_id="",
                            readable=False,
                            bundle_id=refreshed.bundle_id or front.bundle_id,
                        )
                    if refreshed.pid != front.pid or refreshed.app_name != front.app_name:
                        front = refreshed
                        continue
                return cls._macos_resolve_foreground_windows(visible_l0, front)
            return WindowInfo(
                title="",
                app_name=front.app_name,
                window_id="",
                readable=False,
                bundle_id=front.bundle_id,
            )
        except Exception:
            return None

    @staticmethod
    def _linux_foreground_window() -> WindowInfo:
        if not shutil.which("xdotool"):
            return WindowInfo(readable=False)
        try:
            wid_int = _parse_positive_int(_xdotool_query("getactivewindow"))
            if wid_int is None:
                return WindowInfo(readable=False)
            wid = str(wid_int)
            raw_title = _xdotool_query("getwindowname", wid)
            raw_cls = _xdotool_query("getwindowclassname", wid)
            if raw_title is None or raw_cls is None:
                return WindowInfo(readable=False)
            app_name = raw_cls.strip()
            if not app_name:
                return WindowInfo(readable=False)
            if _parse_positive_int(_xdotool_query("getactivewindow")) != wid_int:
                return WindowInfo(readable=False)
            return WindowInfo(
                title=raw_title.strip(),
                app_name=app_name,
                window_id=f"x11:{wid}",
                readable=True,
            )
        except Exception:
            return WindowInfo(readable=False)

    @staticmethod
    def _macos_foreground_applescript() -> WindowInfo:
        script = (
            'tell application "System Events"\n'
            "set p to first application process whose frontmost is true\n"
            "set appName to name of p\n"
            "set appPid to unix id of p\n"
            'set bundleId to ""\n'
            "try\n"
            "set rawBid to bundle identifier of p\n"
            "if rawBid is not missing value then\n"
            "set bundleId to rawBid as text\n"
            "end if\n"
            "end try\n"
            'set winTitle to ""\n'
            'set winId to ""\n'
            "try\n"
            "set w to front window of p\n"
            "try\n"
            "set winTitle to title of w\n"
            "end try\n"
            "try\n"
            'set winId to (value of attribute "AXWindowNumber" of w) as text\n'
            "on error\n"
            "try\n"
            "set winId to (id of w) as text\n"
            "end try\n"
            "end try\n"
            "end try\n"
            "return appName & tab & (appPid as text) & tab & winId "
            "& tab & winTitle & tab & bundleId\n"
            "end tell"
        )
        try:
            proc = subprocess.run(
                ["osascript", "-e", script],
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                text=True,
                timeout=2,
            )
            raw = (proc.stdout or "").rstrip("\r\n") if proc.returncode == 0 else ""
            if not raw.strip():
                return WindowInfo(readable=False)
            if "\t" in raw:
                parts = raw.split("\t", 3)
                app_name = parts[0].strip()
                pid_int = _parse_positive_int(parts[1]) if len(parts) > 1 else None
                wid_raw = parts[2].strip() if len(parts) > 2 else ""
                wid_int = _parse_positive_int(wid_raw) if wid_raw else None
                rest = parts[3] if len(parts) > 3 else ""
                if "\t" in rest:
                    title_raw, bid_raw = rest.rsplit("\t", 1)
                else:
                    title_raw, bid_raw = rest, ""
                title = title_raw.strip()
                bundle_id = bid_raw.strip()
                if bundle_id.lower() == "missing value":
                    bundle_id = ""
                if not app_name or pid_int is None or (wid_raw and wid_int is None):
                    return WindowInfo(
                        title=title,
                        app_name=app_name,
                        owner_name=app_name,
                        window_id="",
                        bundle_id=bundle_id,
                        readable=False,
                    )
                if not bundle_id and _lsappinfo_available():
                    live = _macos_frontmost_info_via_lsappinfo()
                    if live is not None:
                        live_pid, live_app, live_bid = live
                        if live_pid != pid_int:
                            return WindowInfo(
                                title="",
                                app_name=live_app or app_name,
                                owner_name=app_name,
                                window_id="",
                                bundle_id=live_bid or bundle_id,
                                readable=False,
                            )
                        bundle_id = live_bid.strip()
                        if bundle_id.lower() == "missing value":
                            bundle_id = ""
                if not bundle_id:
                    return WindowInfo(
                        title=title,
                        app_name=app_name,
                        owner_name=app_name,
                        window_id="",
                        bundle_id="",
                        readable=False,
                    )
                window_id = f"macos:{pid_int}:{wid_int}" if wid_int is not None else ""
                return WindowInfo(
                    title=title,
                    app_name=app_name,
                    owner_name=app_name,
                    window_id=window_id,
                    bundle_id=bundle_id,
                    readable=True,
                )
            parts = [p.strip() for p in raw.split(",", 1)]
            if not parts[0]:
                return WindowInfo(readable=False)
            return WindowInfo(
                app_name=parts[0],
                owner_name=parts[0],
                title=parts[1] if len(parts) > 1 else "",
                window_id="",
                bundle_id="",
                readable=False,
            )
        except Exception:
            return WindowInfo(readable=False)

    def foreground_window(self) -> WindowInfo:
        if self.system == "linux":
            return self._linux_foreground_window()
        if self.system == "darwin":
            fast_win = self._macos_foreground_inprocess()
            win = fast_win if fast_win is not None else self._macos_foreground_applescript()
            self._last_macos_foreground_win = win
            self._maybe_warm_macos_ax_window(win)
            return win
        if self.system == "windows":
            return win32_foreground_window()
        return WindowInfo(readable=False)

    def pointer_position(self) -> tuple[int, int] | None:
        if self.system == "linux" and shutil.which("xdotool"):
            stdout = _xdotool_query("getmouselocation", "--shell")
            if stdout is not None:
                vals = _parse_xdotool_shell_kv(stdout, ("X", "Y"))
                if "X" in vals and "Y" in vals:
                    return (vals["X"], vals["Y"])
        elif self.system == "darwin" and _has_module("Quartz"):
            import Quartz

            loc = Quartz.CGEventGetLocation(Quartz.CGEventCreate(None))
            return (round(loc.x), round(loc.y))
        elif self.system == "windows":
            return win32_pointer_position()
        return None

    def _classify_dispatch_failure(self, action: DesktopAction, exc: Exception) -> tuple[str, bool]:
        """Classify a `dispatch()` failure into `(detail, blocked)`, re-raising pinned aborts."""
        if isinstance(exc, PointerStuck) or self._pointer_lease.stuck:
            return "pointer_release_failed", False
        if isinstance(exc, DispatchAborted):
            if self._get_pinned_prep() is not None:
                raise exc
            return exc.reason or "aborted before input", (exc.kind == "blocked")
        if isinstance(exc, _OpenAppNotFoundError) or (
            isinstance(exc, _SubprocessCalledProcessError)
            and action.kind is ActionKind.OPEN_APP
            and self.system == "darwin"
        ):
            return _APP_NOT_FOUND_DETAIL, False
        if isinstance(exc, _SubprocessTimeoutError):
            return f"dispatch_timeout:{action.kind.value}", False
        if isinstance(exc, _SubprocessCalledProcessError):
            return f"dispatch_exit_error:{action.kind.value}:rc={exc.returncode}", False
        return f"dispatch_error:{action.kind.value}:{type(exc).__name__}", False

    def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
        t0 = time.perf_counter()
        ok, blocked = True, False
        try:
            action = self._pointer_lease.prepare_action(action)
            if action.kind is ActionKind.RELEASE and self._pointer_lease.held is None:
                detail = "release noop"
            elif action.kind is ActionKind.WAIT:
                time.sleep(action.duration_ms / 1000.0)
                detail = f"waited {action.duration_ms}ms"
            elif action.kind in {
                ActionKind.DONE,
                ActionKind.ASK,
                ActionKind.NOOP,
                ActionKind.ANNOTATE,
            }:
                detail = action.reason or action.kind.value
            elif self.system not in {"linux", "darwin", "windows"}:
                raise RuntimeError(f"Unsupported desktop platform: {self.system}")
            elif action.kind is ActionKind.DRAG:
                assert action.end_target is not None
                detail = self._dispatch_drag_start(action, release_after=True)
            elif action.kind is ActionKind.DRAG_START:
                detail = self._dispatch_drag_start(action)
            elif action.kind is ActionKind.DRAG_MOVE:
                detail = self._dispatch_drag_move(action)
            elif action.kind is ActionKind.RELEASE:
                detail = self._dispatch_release(action)
            elif self.system == "linux":
                detail = self._dispatch_linux(action)
            elif self.system == "darwin":
                detail = self._dispatch_macos(action)
            else:
                detail = self._dispatch_windows(action)
        except Exception as exc:
            detail, blocked = self._classify_dispatch_failure(action, exc)
            ok = False
        return ExecutionReceipt(
            action_id=action_id,
            ok=ok,
            detail=detail,
            blocked=blocked,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
        )

    def _linux_dispatch_pointer(self, action: DesktopAction) -> str:
        assert action.target is not None
        px, py = self._to_screen(action.target)
        if self.pointer_position() != (px, py):
            subprocess.run(
                ["xdotool", "mousemove", "--sync", str(px), str(py)], check=True, timeout=5
            )
        if action.kind is not ActionKind.MOVE:
            self._recheck_before_input((px, py))
        if action.kind is ActionKind.CLICK:
            subprocess.run(["xdotool", "click", "1"], check=True, timeout=5)
        elif action.kind is ActionKind.DOUBLE_CLICK:
            subprocess.run(["xdotool", "click", "--repeat", "2", "1"], check=True, timeout=5)
        elif action.kind is ActionKind.RIGHT_CLICK:
            subprocess.run(["xdotool", "click", "3"], check=True, timeout=5)
        return f"x11 {action.kind.value} ({px}, {py})"

    def _linux_dispatch_scroll(self, action: DesktopAction) -> str:
        scroll_pt = (
            self._to_screen(action.target)
            if action.target is not None
            else self._pinned_scroll_target()
        )
        if scroll_pt is not None:
            px, py = scroll_pt
            if self.pointer_position() != (px, py):
                subprocess.run(
                    ["xdotool", "mousemove", "--sync", str(px), str(py)],
                    check=True,
                    timeout=5,
                )
            self._recheck_before_input((px, py))
        dx = clamp_scroll(action.delta_x)
        dy = clamp_scroll(action.delta_y)
        if dy != 0:
            v_btn = "4" if dy > 0 else "5"
            subprocess.run(
                ["xdotool", "click", "--repeat", str(abs(dy)), v_btn], check=True, timeout=5
            )
        if dx != 0:
            if dy != 0:
                self._recheck_before_input(None)
            h_btn = "6" if dx < 0 else "7"
            subprocess.run(
                ["xdotool", "click", "--repeat", str(abs(dx)), h_btn], check=True, timeout=5
            )
        return f"x11 scroll dx={dx} dy={dy}"

    def _linux_dispatch_type_text(self, action: DesktopAction) -> str:
        self._validate_type_text(action.text)
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        cmd = ["xdotool"]
        if action.replace:
            cmd.extend(["key", "--clearmodifiers", "ctrl+a"])
        cmd.extend(["type", "--clearmodifiers", "--delay", "0", "--", action.text])
        subprocess.run(cmd, check=True, timeout=5)
        verb = "replace" if action.replace else "type"
        return f"x11 {verb} {len(action.text)} chars"

    def _dispatch_linux(self, action: DesktopAction) -> str:
        if action.kind in _POINTER_ACTIONS:
            return self._linux_dispatch_pointer(action)
        if action.kind is ActionKind.SCROLL:
            return self._linux_dispatch_scroll(action)
        if action.kind is ActionKind.TYPE_TEXT:
            return self._linux_dispatch_type_text(action)
        if action.kind is ActionKind.HOTKEY:
            canonical = parse_canonical_hotkey(action.keys)
            combo = "+".join(self._x11_key(k) for k in canonical)
            subprocess.run(["xdotool", "key", combo], check=True, timeout=5)
            return f"x11 hotkey {combo}"
        if action.kind is ActionKind.OPEN_APP:
            subprocess.Popen(
                ["xdg-open", action.text], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL
            )
            return f"x11 open {action.text}"
        raise RuntimeError(f"Unhandled Linux action: {action.kind.value}")

    def _resolve_independent_click_target(
        self,
        action: DesktopAction,
        os_label: str,
        parse_identity: Callable[[str], tuple[int, int | None] | None],
    ) -> tuple[WindowInfo, int, int | None, Callable[[str], bool], Callable[[str], bool]]:
        if action.kind in {ActionKind.DOUBLE_CLICK, ActionKind.RIGHT_CLICK}:
            raise DispatchAborted(
                "blocked",
                f"blocked: {os_label} independent activation unavailable "
                f"({action.kind.value} requires moving the {os_label} pointer)",
            )
        raw_win = (self._get_pinned_prep() or {}).get("_expected_window")
        is_protected_title, is_protected_bundle_id = self._resolve_protection_predicates()
        expected_win = raw_win if isinstance(raw_win, WindowInfo) else self.foreground_window()
        if self._is_window_protected(expected_win, is_protected_title, is_protected_bundle_id):
            raise DispatchAborted("blocked", "blocked: protected foreground window")
        if not expected_win.readable:
            raise DispatchAborted(
                "blocked",
                f"blocked: {os_label} independent activation unavailable "
                "(foreground window unreadable)",
            )
        ident = parse_identity(expected_win.window_id)
        if ident is None:
            raise DispatchAborted(
                "blocked",
                f"blocked: {os_label} independent activation unavailable "
                "(foreground window identity unavailable)",
            )
        return expected_win, ident[0], ident[1], is_protected_title, is_protected_bundle_id

    def _windows_dispatch_independent_pointer(self, action: DesktopAction) -> str:
        """Move or activate via Windows UI Automation without moving the Windows physical pointer."""
        assert action.target is not None
        bounds = self._effective_screen_bounds()
        px, py = self._update_green_cursor(action.target, bounds)
        if action.kind is ActionKind.MOVE:
            return f"win32 move ({px}, {py})"
        expected_win, pid, expected_hwnd, is_protected_title, _ = (
            self._resolve_independent_click_target(action, "Windows", parse_win32_window_identity)
        )
        assert expected_hwnd is not None
        _, excl_pids = self._active_macos_capture_exclusions()
        own_pids = {os.getpid()}
        if self._env_shell_pid is not None:
            own_pids.add(self._env_shell_pid)
        excluded_pids = frozenset(excl_pids) | frozenset(own_pids)
        res = activate_win32_uia_at_point(
            pid=pid,
            x_px=px,
            y_px=py,
            screen_bounds=bounds,
            expected_hwnd=expected_hwnd,
            expected_window_title=expected_win.title,
            excluded_pids=excluded_pids,
            is_protected_title=is_protected_title,
            is_cancelled=self._is_dispatch_cancelled,
            before_press=lambda: self._recheck_before_input(None),
        )
        if res.ok:
            return f"win32 click ({px}, {py})"
        if res.reason_code == "cancelled":
            raise DispatchAborted("cancelled", "cancelled")
        raise DispatchAborted(
            "blocked",
            res.detail or "blocked: Windows independent activation unavailable",
        )

    def _windows_dispatch_pointer(self, action: DesktopAction) -> str:
        if self.uses_independent_cursor(action):
            return self._windows_dispatch_independent_pointer(action)

        assert action.target is not None
        px, py = self._update_green_cursor(action.target)
        win32_move_cursor(px, py)
        if action.kind is not ActionKind.MOVE:
            self._recheck_before_input((px, py))
        if action.kind is ActionKind.CLICK:
            win32_mouse_click("left")
        elif action.kind is ActionKind.DOUBLE_CLICK:
            win32_mouse_click("left")
            self._recheck_before_input((px, py))
            win32_mouse_click("left")
        elif action.kind is ActionKind.RIGHT_CLICK:
            win32_mouse_click("right")
        return f"win32 {action.kind.value} ({px}, {py})"

    def _windows_dispatch_scroll(self, action: DesktopAction) -> str:
        scroll_pt = (
            self._to_screen(action.target)
            if action.target is not None
            else self._pinned_scroll_target()
        )
        dx = clamp_scroll(action.delta_x)
        dy = clamp_scroll(action.delta_y)
        if self.uses_independent_cursor(action):
            prep = self._get_pinned_prep() or {}
            raw_win = prep.get("_expected_window")
            expected_win = raw_win if isinstance(raw_win, WindowInfo) else self.foreground_window()
            ident = (
                parse_win32_window_identity(expected_win.window_id)
                if expected_win.readable
                else None
            )
            if ident is None:
                raise DispatchAborted(
                    "blocked",
                    (
                        "blocked: Windows independent activation unavailable "
                        "(foreground window identity unavailable)"
                    ),
                )
            _, expected_hwnd = ident
            screen_bounds = self._effective_screen_bounds()
            if scroll_pt is None:
                bounds = expected_win.bounds or screen_bounds
                scroll_pt = (bounds[0] + bounds[2] // 2, bounds[1] + bounds[3] // 2)
            px, py = scroll_pt
            if action.target is not None:
                self._update_green_cursor(action.target, screen_bounds)
            else:
                self._green_cursor_px = (px, py)
                ox, oy, sw, sh = screen_bounds
                if sw > 1 and sh > 1:
                    nx = max(0, min(1000, round(((px - ox) * 1000) / (sw - 1))))
                    ny = max(0, min(1000, round(((py - oy) * 1000) / (sh - 1))))
                    self._green_cursor_norm = NormCoord(nx, ny)
            self._recheck_before_input(None)
            if not win32_scroll_window_at_point(expected_hwnd, px, py, dx, dy):
                raise DispatchAborted(
                    "blocked",
                    (
                        "blocked: Windows independent activation unavailable "
                        "(window scroll dispatch failed)"
                    ),
                )
            return f"win32 scroll dx={dx} dy={dy}"
        if scroll_pt is not None:
            px, py = scroll_pt
            win32_move_cursor(px, py)
            self._recheck_before_input((px, py))
        win32_mouse_scroll(dx, dy)
        return f"win32 scroll dx={dx} dy={dy}"

    def _windows_dispatch_type_text(self, action: DesktopAction) -> str:
        self._validate_type_text(action.text)
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        prep = self._get_pinned_prep() or {}
        raw_win = prep.get("_expected_window")
        expected_hwnd: int | None = None
        if isinstance(raw_win, WindowInfo) and raw_win.readable:
            ident = parse_win32_window_identity(raw_win.window_id)
            if ident is not None:
                _, expected_hwnd = ident

        pinned_focus_hwnd: int | None = None
        use_native_pin = (
            win32_type_text is _ORIG_WIN32_TYPE_TEXT
            and win32_validate_text_input_target is _ORIG_WIN32_VALIDATE_TEXT_INPUT_TARGET
        )

        from . import win32_uia as _win32_uia

        use_uia_guard = (
            use_native_pin
            and _win32_uia.check_win32_focused_text_target is _ORIG_CHECK_WIN32_FOCUSED_TEXT_TARGET
        )

        def _check_not_interrupted() -> None:
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            self._recheck_before_input(None)
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")

        def _verify_text_target(
            uia_guard: _win32_uia.Win32FocusedTextGuard | None, *, initial: bool
        ) -> None:
            nonlocal expected_hwnd, pinned_focus_hwnd
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            if (
                win32_type_text is not _ORIG_WIN32_TYPE_TEXT
                and win32_validate_text_input_target is _ORIG_WIN32_VALIDATE_TEXT_INPUT_TARGET
            ):
                return
            try:
                if win32_validate_text_input_target is _ORIG_WIN32_VALIDATE_TEXT_INPUT_TARGET:
                    res = win32_validate_text_input_target(
                        expected_hwnd=expected_hwnd,
                        expected_focus_hwnd=pinned_focus_hwnd,
                        skip_uia=uia_guard is not None,
                    )
                else:
                    res = win32_validate_text_input_target(expected_hwnd=expected_hwnd)
            except RuntimeError as exc:
                raise DispatchAborted("blocked", f"blocked: {exc}") from exc
            if res is not None:
                fg_hwnd, _, focus_hwnd = res
                if expected_hwnd is None:
                    expected_hwnd = fg_hwnd
                if pinned_focus_hwnd is None:
                    pinned_focus_hwnd = focus_hwnd
                elif focus_hwnd != pinned_focus_hwnd:
                    raise DispatchAborted(
                        "blocked",
                        "blocked: Focused Win32 control changed before Win32 text input",
                    )
            if uia_guard is not None:
                uia_ok, uia_reason = uia_guard.acquire() if initial else uia_guard.verify_same()
                if not uia_ok:
                    raise DispatchAborted("blocked", f"blocked: {uia_reason}")
            _check_not_interrupted()

        def _dispatch_with_guard(uia_guard: _win32_uia.Win32FocusedTextGuard | None) -> str:
            _verify_text_target(uia_guard, initial=True)
            if action.replace:
                if self._is_dispatch_cancelled():
                    raise DispatchAborted("cancelled", "cancelled")
                win32_select_all()
                if not self._sleep_dispatch_settle(self._MACOS_REPLACE_SELECT_SETTLE_S):
                    raise DispatchAborted("cancelled", "cancelled")
                self._recheck_before_input(None)
                _verify_text_target(uia_guard, initial=False)
                if self._is_dispatch_cancelled():
                    raise DispatchAborted("cancelled", "cancelled")
                win32_tap_backspace()
                if not self._sleep_dispatch_settle(self._MACOS_REPLACE_DELETE_SETTLE_S):
                    raise DispatchAborted("cancelled", "cancelled")
                self._recheck_before_input(None)
                _verify_text_target(uia_guard, initial=False)
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")

            def _mid_type_recheck() -> None:
                _check_not_interrupted()
                if uia_guard is not None:
                    uia_ok, uia_reason = uia_guard.verify_same()
                    if not uia_ok:
                        raise RuntimeError(uia_reason)
                _check_not_interrupted()

            def _on_tab_reacquire() -> None:
                _check_not_interrupted()
                if uia_guard is not None:
                    uia_ok, uia_reason = uia_guard.acquire()
                    if not uia_ok:
                        raise RuntimeError(uia_reason)
                _check_not_interrupted()

            try:
                if win32_type_text is _ORIG_WIN32_TYPE_TEXT:
                    win32_type_text(
                        action.text,
                        expected_hwnd=expected_hwnd,
                        expected_focus_hwnd=pinned_focus_hwnd,
                        recheck=_mid_type_recheck,
                        on_tab_focus_change=_on_tab_reacquire if uia_guard is not None else None,
                        skip_initial_uia=uia_guard is not None,
                    )
                else:
                    win32_type_text(action.text)
            except DispatchAborted:
                raise
            except RuntimeError as exc:
                raise DispatchAborted("blocked", f"blocked: {exc}") from exc
            verb = "replace" if action.replace else "type"
            return f"win32 {verb} {len(action.text)} chars"

        if use_uia_guard and expected_hwnd is not None and expected_hwnd > 0:
            try:
                with _win32_uia.Win32FocusedTextGuard(expected_hwnd=expected_hwnd) as uia_guard:
                    return _dispatch_with_guard(uia_guard)
            except DispatchAborted:
                raise
            except RuntimeError as exc:
                raise DispatchAborted("blocked", f"blocked: {exc}") from exc
        return _dispatch_with_guard(None)

    def _windows_dispatch_open_app(self, action: DesktopAction) -> str:
        prep = self._get_pinned_prep() or {}
        if prep.get("windows_open_not_found"):
            raise _OpenAppNotFoundError("invalid or empty Windows open_app target")
        prepared_target = prep.get("windows_open_target")
        if isinstance(prepared_target, str) and prepared_target.strip():
            target: str | None = prepared_target.strip()
        else:
            target = resolve_windows_open_target(action.text)
        if target is None:
            raise _OpenAppNotFoundError("invalid or empty Windows open_app target")
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        win32_open_target(target)
        return f"win32 open {action.text}"

    def _dispatch_windows(self, action: DesktopAction) -> str:
        if action.kind in _POINTER_ACTIONS:
            return self._windows_dispatch_pointer(action)
        if action.kind is ActionKind.SCROLL:
            return self._windows_dispatch_scroll(action)
        if action.kind is ActionKind.TYPE_TEXT:
            return self._windows_dispatch_type_text(action)
        if action.kind is ActionKind.HOTKEY:
            canonical = normalize_windows_hotkey(
                parse_canonical_hotkey(action.keys), label=action.label
            )
            combo = win32_send_hotkey(canonical)
            return f"win32 hotkey {combo}"
        if action.kind is ActionKind.OPEN_APP:
            return self._windows_dispatch_open_app(action)
        raise RuntimeError(f"Unhandled Windows action: {action.kind.value}")

    @staticmethod
    def _macos_warp_cursor(
        quartz: Any, pt: tuple[float, float], *, label: str = "macOS cursor"
    ) -> None:
        warp = getattr(quartz, "CGWarpMouseCursorPosition", None)
        if callable(warp):
            rc = warp(pt)
            if isinstance(rc, int) and not isinstance(rc, bool) and rc != 0:
                raise DispatchAborted("blocked", f"blocked: {label} warp failed (CGError={rc})")
            assoc = getattr(quartz, "CGAssociateMouseAndMouseCursorPosition", None)
            if callable(assoc):
                arc = assoc(True)
                if isinstance(arc, int) and not isinstance(arc, bool) and arc != 0:
                    raise DispatchAborted(
                        "blocked", f"blocked: {label} associate failed (CGError={arc})"
                    )

    @classmethod
    def _macos_move_cursor(cls, quartz: Any, pt: tuple[float, float]) -> None:
        """Warp macOS WindowServer cursor to `pt` first, then emit MouseMoved for Cocoa tracking."""
        cls._macos_warp_cursor(quartz, pt, label="macOS cursor")
        move_ev_type = getattr(quartz, "kCGEventMouseMoved", None)
        if move_ev_type is not None:
            mv = quartz.CGEventCreateMouseEvent(
                None,
                move_ev_type,
                pt,
                quartz.kCGMouseButtonLeft,
            )
            quartz.CGEventPost(quartz.kCGHIDEventTap, mv)

    @staticmethod
    def _macos_post_key(
        quartz: Any,
        keycode: int,
        *,
        flags: int = 0,
        text: str | None = None,
    ) -> None:
        u16_len = len(text.encode("utf-16-le")) // 2 if text is not None else 0
        for is_down in (True, False):
            ev = quartz.CGEventCreateKeyboardEvent(None, keycode, is_down)
            quartz.CGEventSetFlags(ev, flags)
            if text is not None:
                quartz.CGEventKeyboardSetUnicodeString(ev, u16_len, text)
            quartz.CGEventPost(quartz.kCGHIDEventTap, ev)

    def _macos_query_window_snapshot(
        self,
    ) -> tuple[list[Any], int, int, frozenset[int], set[int]] | None:
        """Read one live Quartz on-screen window list and active MySky exclusion sets."""
        try:
            with _objc_autorelease_pool():
                import Quartz

                copy_fn = getattr(Quartz, "CGWindowListCopyWindowInfo", None)
                if not callable(copy_fn):
                    return None
                opt_on_screen = getattr(Quartz, "kCGWindowListOptionOnScreenOnly", None)
                null_wid = getattr(Quartz, "kCGNullWindowID", None)
                if opt_on_screen is None or null_wid is None:
                    return None
                raw_windows = list(copy_fn(int(opt_on_screen), int(null_wid)) or [])
                cursor_level = _macos_cursor_window_level(Quartz)
                dock_level = _macos_dock_window_level(Quartz)
        except Exception:
            return None
        if not raw_windows:
            return None
        excluded_wids, excluded_pids = self._active_macos_capture_exclusions()
        own_pids: set[int] = {os.getpid(), *excluded_pids}
        if self._env_shell_pid is not None:
            own_pids.add(self._env_shell_pid)
        return (raw_windows, cursor_level, dock_level, excluded_wids, own_pids)

    @staticmethod
    def _macos_hit_test_in_snapshot(
        snapshot: tuple[list[Any], int, int, frozenset[int], set[int]],
        px: int,
        py: int,
        *,
        bounds: tuple[int, int, int, int],
        allow_dock: bool = False,
        expected_dock_wid: int | None = None,
        resolve_pid: Callable[[int, int], tuple[str, str] | None] | None = None,
        ignored_backdrops: frozenset[tuple[int, int, int]] = frozenset(),
        ignored_out: set[tuple[int, int, int]] | None = None,
    ) -> tuple[str, None] | tuple[None, _MacOSBoundTarget]:
        """Hit-test `(px, py)` in a Quartz window snapshot, looking through verified fullscreen backdrops."""
        raw_windows, cursor_level, dock_level, excluded_wids, own_pids = snapshot
        dock_fallback: _MacOSBoundTarget | None = None
        for entry in raw_windows:
            if not hasattr(entry, "get"):
                continue
            wid = _parse_positive_int(entry.get("kCGWindowNumber"))
            if wid is None:
                continue
            layer = entry.get("kCGWindowLayer", 0)
            if (
                isinstance(layer, bool)
                or not isinstance(layer, int)
                or not (0 <= layer < cursor_level)
            ):
                continue
            alpha = entry.get("kCGWindowAlpha", 1.0)
            if isinstance(alpha, int | float) and not isinstance(alpha, bool) and alpha <= 0:
                continue
            win_bounds = _parse_cg_window_bounds(entry.get("kCGWindowBounds"))
            if win_bounds is None or win_bounds[2] <= 1 or win_bounds[3] <= 1:
                continue
            wx, wy, ww, wh = win_bounds
            if not (wx <= px < wx + ww and wy <= py < wy + wh):
                continue

            owner_pid = _parse_positive_int(entry.get("kCGWindowOwnerPID"))
            if wid in excluded_wids or (owner_pid is not None and owner_pid in own_pids):
                if layer >= _MACOS_FLOATING_OVERLAY_MIN_LAYER and _is_fullscreen_bounds(
                    win_bounds, bounds
                ):
                    continue
                return (
                    "blocked: macOS independent activation unavailable "
                    "(target is excluded MySky window)",
                    None,
                )

            if owner_pid is None:
                return ("", None)
            owner_name = str(entry.get("kCGWindowOwnerName") or "").strip()
            title = str(entry.get("kCGWindowName") or "").strip()
            is_fullscreen = _is_fullscreen_bounds(win_bounds, bounds)
            target = _MacOSBoundTarget(wid, owner_pid, layer, owner_name, title, "", is_fullscreen)

            if layer > 0 and is_fullscreen:
                backdrop_key = (wid, owner_pid, layer)
                if resolve_pid is not None:
                    app_info = resolve_pid(owner_pid, wid)
                    bid = app_info[1].lower() if app_info and app_info[1] else ""
                    if bid in _MACOS_FULLSCREEN_PASS_THROUGH_BIDS:
                        if ignored_out is not None:
                            ignored_out.add(backdrop_key)
                        continue
                    if bid == _MACOS_DOCK_BUNDLE_ID and layer == dock_level:
                        if ignored_out is not None:
                            ignored_out.add(backdrop_key)
                        if dock_fallback is None:
                            dock_fallback = target
                        continue
                elif backdrop_key in ignored_backdrops:
                    if (
                        allow_dock
                        and layer == dock_level
                        and dock_fallback is None
                        and (expected_dock_wid is None or wid == expected_dock_wid)
                    ):
                        dock_fallback = target
                    continue

            return (None, target)
        if allow_dock and dock_fallback is not None:
            return (None, dock_fallback)
        return ("", None)

    def _macos_bind_safe_targets(
        self,
        points: Sequence[tuple[int, int]],
        *,
        bounds: tuple[int, int, int, int],
        allow_foreground: bool = False,
        require_expected_foreground: bool = False,
        allow_dock: bool = False,
        allow_safe_modal: bool = False,
        expected_pid: int | None = None,
        expected_cg_wid: int | None = None,
        is_protected_title: Callable[[str], bool] | None = None,
        is_protected_bundle_id: Callable[[str], bool] | None = None,
        initial_snapshot: tuple[list[Any], int, int, frozenset[int], set[int]] | None = None,
        verify_final: bool = True,
    ) -> tuple[
        str | None,
        list[tuple[int, int, _MacOSBoundTarget]] | None,
        frozenset[tuple[int, int, int]],
    ]:
        """Atomically bind and verify all `(px, py)` points against one initial Quartz snapshot.

        Deduplicates PID lookups across backdrops and endpoints, then optionally re-checks every
        bound point with zero subprocesses via `_macos_assert_bound_targets_unchanged`.
        """
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        if not points:
            return ("", None, frozenset())

        prot_title, prot_bid = self._resolve_protection_predicates(
            is_protected_title=is_protected_title,
            is_protected_bundle_id=is_protected_bundle_id,
        )
        snapshot = (
            initial_snapshot
            if initial_snapshot is not None
            else self._macos_query_window_snapshot()
        )
        if snapshot is None:
            return ("", None, frozenset())
        dock_level = snapshot[2]
        allowed_layers = {0, dock_level} if allow_dock else {0}
        pid_cache: dict[tuple[int, int], tuple[str, str] | None] = {}
        ignored_backdrops: set[tuple[int, int, int]] = set()
        bound_targets: list[tuple[int, int, _MacOSBoundTarget]] = []

        def _resolve_pid(pid: int, wid: int) -> tuple[str, str] | None:
            cache_key = (pid, wid)
            if cache_key in pid_cache:
                return pid_cache[cache_key]
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            prev_wid = getattr(_MACOS_LOOKUP_ABORT_TLS, "wid", None)
            _MACOS_LOOKUP_ABORT_TLS.wid = wid
            try:
                info = _macos_app_info_for_pid(pid)
            finally:
                _MACOS_LOOKUP_ABORT_TLS.wid = prev_wid
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            pid_cache[cache_key] = info
            return info

        def _info_protected(info: tuple[str, str] | None) -> bool:
            return info is not None and (
                bool(info[1] and prot_bid(info[1])) or bool(info[0] and prot_title(info[0]))
            )

        with _macos_lookup_abort_scope(self._is_dispatch_cancelled):
            for px, py in points:
                hit_err, hit = self._macos_hit_test_in_snapshot(
                    snapshot,
                    px,
                    py,
                    bounds=bounds,
                    allow_dock=allow_dock,
                    resolve_pid=_resolve_pid,
                    ignored_out=ignored_backdrops,
                )
                if hit_err is not None:
                    return (hit_err, None, frozenset())
                assert hit is not None
                if any(cand and prot_title(cand) for cand in (hit.owner_name, hit.title)):
                    return ("blocked: protected target window", None, frozenset())
                if _info_protected(pid_cache.get((hit.owner_pid, hit.window_id))):
                    return ("blocked: protected target window", None, frozenset())
                if require_expected_foreground:
                    if not (
                        hit.layer == 0
                        and expected_pid is not None
                        and hit.owner_pid == expected_pid
                        and (expected_cg_wid is None or hit.window_id == expected_cg_wid)
                    ):
                        return ("", None, frozenset())
                elif not allow_foreground and (
                    (expected_cg_wid is not None and hit.window_id == expected_cg_wid)
                    or (
                        expected_cg_wid is None
                        and expected_pid is not None
                        and hit.owner_pid == expected_pid
                        and hit.layer == 0
                    )
                ):
                    return ("", None, frozenset())
                if hit.layer not in allowed_layers and not (allow_safe_modal and hit.layer > 0):
                    return ("", None, frozenset())
                bound_targets.append((px, py, hit))

            for idx, (px, py, hit) in enumerate(bound_targets):
                app_info = _resolve_pid(hit.owner_pid, hit.window_id)
                if _info_protected(app_info):
                    return ("blocked: protected target window", None, frozenset())
                if app_info is None or not app_info[1]:
                    return ("", None, frozenset())
                bid = app_info[1].lower()
                if bid in _MACOS_SAFE_MODAL_BUNDLE_IDS and (
                    not allow_safe_modal or hit.is_fullscreen
                ):
                    return ("", None, frozenset())
                if hit.layer > 0:
                    is_dock_ok = (
                        allow_dock and hit.layer == dock_level and bid == _MACOS_DOCK_BUNDLE_ID
                    )
                    is_modal_ok = (
                        allow_safe_modal
                        and not hit.is_fullscreen
                        and bid in _MACOS_SAFE_MODAL_BUNDLE_IDS
                    )
                    if not (is_dock_ok or is_modal_ok):
                        return ("", None, frozenset())
                bound_targets[idx] = (px, py, hit._replace(bundle_id=bid))

        ignored_frozen = frozenset(ignored_backdrops)
        if verify_final:
            self._macos_assert_bound_targets_unchanged(
                bound_targets,
                bounds=bounds,
                ignored_backdrops=ignored_frozen,
                is_protected_title=prot_title,
            )
        return (None, bound_targets, ignored_frozen)

    def _macos_assert_bound_targets_unchanged(
        self,
        targets: Sequence[tuple[int, int, _MacOSBoundTarget]],
        *,
        bounds: tuple[int, int, int, int],
        ignored_backdrops: frozenset[tuple[int, int, int]] = frozenset(),
        is_protected_title: Callable[[str], bool] | None = None,
    ) -> None:
        """Fast-path zero-subprocess check that every bound `(px, py)` hits the same window."""
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        if not targets:
            return
        snapshot = self._macos_query_window_snapshot()
        if snapshot is None:
            raise DispatchAborted("blocked", "blocked: macOS target window changed before input")
        dock_level = snapshot[2]
        prot_title, _ = self._resolve_protection_predicates(is_protected_title=is_protected_title)
        for px, py, expected in targets:
            is_dock = expected.layer == dock_level and expected.bundle_id in {
                "",
                _MACOS_DOCK_BUNDLE_ID,
            }
            hit_err, hit = self._macos_hit_test_in_snapshot(
                snapshot,
                px,
                py,
                bounds=bounds,
                allow_dock=is_dock,
                expected_dock_wid=expected.window_id if is_dock else None,
                ignored_backdrops=ignored_backdrops,
            )
            if hit_err is not None:
                raise DispatchAborted(
                    "blocked",
                    hit_err or "blocked: macOS target window changed before input",
                )
            if hit is None or hit._replace(bundle_id=expected.bundle_id) != expected:
                if hit is not None and any(
                    cand and prot_title(cand) for cand in (hit.owner_name, hit.title)
                ):
                    raise DispatchAborted("blocked", "blocked: protected target window")
                raise DispatchAborted(
                    "blocked", "blocked: macOS target window changed before input"
                )

    def _macos_gate_drag_targets(
        self, points: Sequence[tuple[int, int]], *, bounds: tuple[int, int, int, int]
    ) -> tuple[list[tuple[int, int, _MacOSBoundTarget]], frozenset[tuple[int, int, int]]]:
        """Bind macOS drag endpoints, run pre-input recheck, and verify zero z-order drift."""
        block, bound, ignored = self._macos_bind_safe_targets(
            points,
            bounds=bounds,
            allow_foreground=True,
            allow_dock=False,
            verify_final=False,
        )
        if block is not None or not bound:
            raise DispatchAborted(
                "blocked", block or "blocked: unable to verify macOS drag target window"
            )
        self._recheck_before_input(None)
        self._macos_assert_bound_targets_unchanged(bound, bounds=bounds, ignored_backdrops=ignored)
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        return bound, ignored

    def _macos_physical_click_at(
        self,
        px: int,
        py: int,
        *,
        clicks: int = 1,
        right: bool = False,
        verify_target: Callable[[], None] | None = None,
    ) -> None:
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        # Check old-anchor human pointer takeover BEFORE moving the physical cursor, then
        # verify the bound target is unchanged via fast in-memory Quartz snapshot.
        self._recheck_before_input(None)
        if verify_target is not None:
            verify_target()
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        import Quartz

        pt = (float(px), float(py))
        self._macos_move_cursor(Quartz, pt)

        def _recheck_and_verify() -> None:
            self._recheck_before_input((px, py))
            if verify_target is not None:
                verify_target()
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")

        if right:
            self._cg_click(
                Quartz,
                pt,
                Quartz.kCGEventRightMouseDown,
                Quartz.kCGEventRightMouseUp,
                Quartz.kCGMouseButtonRight,
                1,
                recheck=_recheck_and_verify,
            )
            return
        self._cg_click(
            Quartz,
            pt,
            Quartz.kCGEventLeftMouseDown,
            Quartz.kCGEventLeftMouseUp,
            Quartz.kCGMouseButtonLeft,
            clicks,
            recheck=_recheck_and_verify,
        )

    def _macos_wait_after_dock_click(self) -> None:
        """Bounded wait after a Dock click so a woken hidden app exposes a readable layer-0 window."""
        deadline = time.monotonic() + _MACOS_DOCK_CLICK_FOCUS_TIMEOUT_S
        with _macos_lookup_abort_scope(self._is_dispatch_cancelled, deadline_mono=deadline):
            while True:
                if self._is_dispatch_cancelled() or time.monotonic() >= deadline:
                    return
                try:
                    fg = self._macos_foreground_inprocess()
                except Exception:
                    return
                if fg is None or self._is_dispatch_cancelled():
                    return
                fg_bid = fg.bundle_id.strip().lower()
                is_dock_fg = (
                    fg_bid == _MACOS_DOCK_BUNDLE_ID
                    if fg_bid
                    else fg.app_name.strip().lower() in {"dock", "程序坞"}
                )
                if fg.readable and not is_dock_fg:
                    return
                remaining = deadline - time.monotonic()
                if remaining <= 0.0:
                    return
                if not self._sleep_dispatch_settle(min(_MACOS_DOCK_CLICK_FOCUS_POLL_S, remaining)):
                    return

    def _macos_dispatch_independent_pointer(self, action: DesktopAction) -> str:
        """Move or activate via macOS Accessibility without moving the macOS system pointer."""
        assert action.target is not None
        bounds = self._effective_screen_bounds()
        px, py = self._update_green_cursor(action.target, bounds)
        if action.kind is ActionKind.MOVE:
            raw_win = (self._get_pinned_prep() or {}).get("_expected_window")
            is_protected_title, is_protected_bundle_id = self._resolve_protection_predicates()
            move_win = (
                raw_win if isinstance(raw_win, WindowInfo) else self._last_macos_foreground_win
            )
            if move_win is None and self._has_custom_foreground_window():
                try:
                    move_win = self.foreground_window()
                except Exception:
                    move_win = None
            self._maybe_warm_macos_ax_window(
                move_win,
                is_protected_title=is_protected_title,
                is_protected_bundle_id=is_protected_bundle_id,
            )
            return f"macos move ({px}, {py})"
        expected_win, pid, expected_cg_wid, is_protected_title, is_protected_bundle_id = (
            self._resolve_independent_click_target(action, "macOS", parse_macos_window_identity)
        )
        strict_cursor = self._macos_strict_independent_cursor()
        pre_snapshot = None if strict_cursor else self._macos_query_window_snapshot()
        res = activate_macos_ax_at_point(
            pid=pid,
            x_pt=float(px),
            y_pt=float(py),
            screen_bounds=bounds,
            expected_window_id=expected_cg_wid,
            expected_window_title=expected_win.title,
            is_protected_title=is_protected_title,
            is_cancelled=self._is_dispatch_cancelled,
            before_press=lambda: self._recheck_before_input(None),
        )
        if res.ok:
            return f"macos click ({px}, {py})"
        if res.reason_code == "cancelled":
            raise DispatchAborted("cancelled", "cancelled")
        is_cross_window_fallback = res.reason_code == "window_unverified" or (
            res.reason_code == "no_pressable_target"
            and res.ax_error not in {0, _K_AX_ERROR_API_DISABLED}
        )
        is_safe_foreground_fallback = res.ancestors_verified_safe and (
            res.reason_code == "target_disabled"
            or (res.reason_code == "no_pressable_target" and res.ax_error == 0)
            or (
                res.reason_code == "ax_press_failed"
                and res.ax_error == _K_AX_ERROR_ACTION_UNSUPPORTED
            )
        )
        if (
            not strict_cursor
            and pre_snapshot is not None
            and (is_cross_window_fallback or is_safe_foreground_fallback)
        ):
            fallback_block, bound_targets, ignored_backdrops = self._macos_bind_safe_targets(
                [(px, py)],
                bounds=bounds,
                allow_foreground=is_safe_foreground_fallback,
                require_expected_foreground=is_safe_foreground_fallback,
                allow_dock=is_cross_window_fallback,
                allow_safe_modal=is_cross_window_fallback,
                expected_pid=pid,
                expected_cg_wid=expected_cg_wid,
                is_protected_title=is_protected_title,
                is_protected_bundle_id=is_protected_bundle_id,
                initial_snapshot=pre_snapshot,
                verify_final=True,
            )
            if fallback_block is None and bound_targets:
                target = bound_targets[0][2]
                if (
                    is_cross_window_fallback
                    and not is_safe_foreground_fallback
                    and target.owner_pid == pid
                ):
                    if target.layer == 0:
                        if not (
                            res.reason_code == "window_unverified"
                            and res.ancestors_verified_safe
                            and res.hit_window_id is not None
                            and target.window_id == res.hit_window_id
                        ):
                            raise DispatchAborted(
                                "blocked",
                                (
                                    "blocked: macOS target window changed before input"
                                    if res.hit_window_id is not None
                                    and target.window_id != res.hit_window_id
                                    else (
                                        res.detail
                                        or "blocked: macOS independent activation unavailable"
                                    )
                                ),
                            )
                    elif res.hit_window_id is not None and target.window_id != res.hit_window_id:
                        raise DispatchAborted(
                            "blocked",
                            "blocked: macOS target window changed before input",
                        )
                self._macos_physical_click_at(
                    px,
                    py,
                    clicks=1,
                    verify_target=lambda: self._macos_assert_bound_targets_unchanged(
                        bound_targets,
                        bounds=bounds,
                        ignored_backdrops=ignored_backdrops,
                        is_protected_title=is_protected_title,
                    ),
                )
                if target.layer > 0 and target.bundle_id == _MACOS_DOCK_BUNDLE_ID:
                    self._macos_wait_after_dock_click()
                return f"macos click ({px}, {py})"
            if fallback_block:
                raise DispatchAborted("blocked", fallback_block)
        raise DispatchAborted(
            "blocked",
            res.detail or "blocked: macOS independent activation unavailable",
        )

    def _macos_dispatch_pointer(self, action: DesktopAction) -> str:
        if self.uses_independent_cursor(action):
            return self._macos_dispatch_independent_pointer(action)

        assert action.target is not None
        px, py = self._update_green_cursor(action.target)
        if action.kind is ActionKind.MOVE:
            import Quartz

            self._macos_move_cursor(Quartz, (float(px), float(py)))
        elif action.kind is ActionKind.RIGHT_CLICK:
            self._macos_physical_click_at(px, py, right=True)
        elif action.kind in {ActionKind.CLICK, ActionKind.DOUBLE_CLICK}:
            self._macos_physical_click_at(
                px, py, clicks=2 if action.kind is ActionKind.DOUBLE_CLICK else 1
            )
        return f"macos {action.kind.value} ({px}, {py})"

    @staticmethod
    def _macos_drag_event_spec(quartz: Any, button: MouseButton) -> tuple[Any, Any, Any, Any]:
        prefix, btn = {
            "right": ("Right", quartz.kCGMouseButtonRight),
            "middle": ("Other", getattr(quartz, "kCGMouseButtonCenter", 2)),
        }.get(button, ("Left", quartz.kCGMouseButtonLeft))
        return (
            getattr(quartz, f"kCGEvent{prefix}MouseDown"),
            getattr(quartz, f"kCGEvent{prefix}MouseDragged"),
            getattr(quartz, f"kCGEvent{prefix}MouseUp"),
            btn,
        )

    def _macos_dispatch_scroll(self, action: DesktopAction) -> str:
        import Quartz

        scroll_pt = (
            self._to_screen(action.target)
            if action.target is not None
            else self._pinned_scroll_target()
        )
        if scroll_pt is not None:
            px, py = scroll_pt
            self._macos_move_cursor(Quartz, (float(px), float(py)))
            self._recheck_before_input((px, py))
        dx = clamp_scroll(action.delta_x)
        dy = clamp_scroll(action.delta_y)
        # Synthetic CoreGraphics wheel events bypass physical HID Natural Scrolling inversion:
        # negative wheel1 always scrolls DOWN and positive wheel1 always scrolls UP.
        ev = Quartz.CGEventCreateScrollWheelEvent(None, Quartz.kCGScrollEventUnitLine, 2, dy, dx)
        Quartz.CGEventPost(Quartz.kCGHIDEventTap, ev)
        return f"macos scroll dx={dx} dy={dy}"

    def _macos_dispatch_type_text(self, action: DesktopAction) -> str:
        self._validate_type_text(action.text)
        try:
            import Quartz
        except Exception as exc:
            raise DispatchAborted("blocked", _QUARTZ_UNICODE_UNAVAILABLE) from exc
        if not self._supports_quartz_unicode(Quartz, require_command_flag=action.replace):
            raise DispatchAborted("blocked", _QUARTZ_UNICODE_UNAVAILABLE)
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        if action.replace:
            self._macos_post_key(
                Quartz, self._MACOS_VK_ANSI_A, flags=Quartz.kCGEventFlagMaskCommand
            )
            if not self._sleep_dispatch_settle(self._MACOS_REPLACE_SELECT_SETTLE_S):
                raise DispatchAborted("cancelled", "cancelled")
            self._recheck_before_input(None)
            self._macos_post_key(Quartz, self._MACOS_VK_DELETE, flags=0)
            if not self._sleep_dispatch_settle(self._MACOS_REPLACE_DELETE_SETTLE_S):
                raise DispatchAborted("cancelled", "cancelled")
            self._recheck_before_input(None)
        for idx, ch in enumerate(action.text):
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            if idx > 0:
                self._recheck_before_input(None)
            self._macos_post_key(Quartz, 0, flags=0, text=ch)
        verb = "replace" if action.replace else "type"
        return f"macos {verb} {len(action.text)} chars"

    @staticmethod
    def _macos_open_target_identity(
        raw_target: str, cmd: Sequence[str]
    ) -> tuple[str, frozenset[str]]:
        cleaned = (raw_target or "").strip()
        if not cleaned or "://" in cleaned:
            return ("", frozenset())
        names: set[str] = {cleaned[:-4].strip() if cleaned.lower().endswith(".app") else cleaned}
        bundle_id = ""
        if len(cmd) >= 2 and (app_arg := cmd[1].rstrip("/")).lower().endswith(".app"):
            names.add(os.path.basename(app_arg)[:-4].strip())
            if os.path.isdir(app_arg):
                raw_bid, bundle_names = _read_macos_bundle_info(app_arg)
                bundle_id = raw_bid.casefold()
                names.update(bundle_names)
        elif len(cmd) >= 3 and cmd[1] == "-a":
            q = cmd[2].strip()
            names.add(q[:-4].strip() if q.lower().endswith(".app") else q)
        return (bundle_id, frozenset(n.casefold() for n in names if n))

    @classmethod
    def _macos_window_matches_open_target(
        cls,
        fg: WindowInfo,
        raw_target: str,
        cmd: Sequence[str],
        *,
        target_identity: tuple[str, frozenset[str]] | None = None,
    ) -> bool:
        target_bid, exact_cands = (
            target_identity
            if target_identity is not None
            else cls._macos_open_target_identity(raw_target, cmd)
        )
        if not target_bid and not exact_cands:
            return False
        fg_bid = fg.bundle_id.strip().casefold()
        if target_bid and fg_bid:
            return fg_bid == target_bid
        names_src = (
            (fg.app_name, fg.bundle_id)
            if fg.window_id.startswith("cgdesktop:")
            else (fg.app_name, fg.owner_name, fg.bundle_id)
        )
        win_cf = {v.strip().casefold() for v in names_src if v.strip()}
        return bool(win_cf and exact_cands.intersection(win_cf))

    def _macos_wait_open_app_focus(
        self, raw_target: str, cmd: Sequence[str], pre_fg: WindowInfo | None
    ) -> None:
        if not self._has_custom_foreground_window():
            if sys.platform != "darwin":
                return
            try:
                import Quartz
            except Exception:
                return
            if not callable(getattr(Quartz, "CGWindowListCopyWindowInfo", None)):
                return
        is_url = "://" in (raw_target or "").strip()
        pre_wid = pre_fg.window_id if is_url and pre_fg is not None and pre_fg.readable else ""
        target_identity = (
            ("", frozenset()) if is_url else self._macos_open_target_identity(raw_target, cmd)
        )
        deadline = time.monotonic() + _MACOS_OPEN_APP_FOCUS_TIMEOUT_S
        while True:
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            try:
                fg = self.foreground_window()
            except Exception:
                fg = WindowInfo(readable=False)
            if self._is_dispatch_cancelled():
                raise DispatchAborted("cancelled", "cancelled")
            if (
                fg.readable
                and fg.window_id
                and (
                    (not pre_wid or fg.window_id != pre_wid)
                    if is_url
                    else self._macos_window_matches_open_target(
                        fg, raw_target, cmd, target_identity=target_identity
                    )
                )
            ):
                return
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                return
            if not self._sleep_dispatch_settle(min(_MACOS_OPEN_APP_FOCUS_POLL_S, remaining)):
                raise DispatchAborted("cancelled", "cancelled")

    def _macos_dispatch_open_app(self, action: DesktopAction) -> str:
        prep = self._get_pinned_prep() or {}
        if prep.get("macos_open_not_found"):
            raise _OpenAppNotFoundError("invalid or empty macOS open_app target")
        prepared_cmd = prep.get("macos_open_cmd")
        if (
            isinstance(prepared_cmd, list)
            and prepared_cmd
            and all(isinstance(part, str) for part in prepared_cmd)
        ):
            cmd: list[str] | None = prepared_cmd
        else:
            cmd = self._resolve_macos_open_cmd(action.text)
        if cmd is None:
            raise _OpenAppNotFoundError("invalid or empty macOS open_app target")
        raw_win = prep.get("_expected_window")
        pre_fg = raw_win if isinstance(raw_win, WindowInfo) else self._last_macos_foreground_win
        if self._is_dispatch_cancelled():
            raise DispatchAborted("cancelled", "cancelled")
        subprocess.run(cmd, check=True, timeout=5)
        self._macos_wait_open_app_focus(action.text, cmd, pre_fg)
        return f"macos open {action.text}"

    @staticmethod
    def _macos_quartz_hotkey_spec(
        quartz: Any, canonical: tuple[str, ...]
    ) -> tuple[int, int] | None:
        """Resolve canonical hotkey tuple into `(keycode, cg_flags)` for native Quartz posting."""
        if not (
            callable(getattr(quartz, "CGEventCreateKeyboardEvent", None))
            and callable(getattr(quartz, "CGEventSetFlags", None))
            and callable(getattr(quartz, "CGEventPost", None))
            and isinstance(getattr(quartz, "kCGHIDEventTap", None), int)
        ):
            return None
        main_key = canonical[-1]
        needs_shift = False
        keycode = _MACOS_QUARTZ_KEYCODES.get(main_key)
        if keycode is None:
            keycode = _MACOS_QUARTZ_SHIFTED_KEYCODES.get(main_key)
            if keycode is None:
                return None
            needs_shift = True
        mods = set(canonical[:-1])
        if needs_shift:
            mods.add("shift")
        flags = 0
        for mod in mods:
            attr = _MACOS_QUARTZ_MOD_FLAG_ATTRS.get(mod)
            mask = getattr(quartz, attr, None) if attr else None
            if not isinstance(mask, int):
                return None
            flags |= mask
        return (keycode, flags)

    def _macos_dispatch_hotkey(self, canonical: tuple[str, ...]) -> str:
        try:
            import Quartz
        except Exception:
            Quartz = None
        if Quartz is not None and (spec := self._macos_quartz_hotkey_spec(Quartz, canonical)):
            keycode, flags = spec
            self._macos_post_key(Quartz, keycode, flags=flags)
            return f"macos hotkey {'+'.join(canonical)}"
        script = self._macos_hotkey_script(canonical)
        subprocess.run(["osascript", "-e", script], check=True, timeout=5)
        return f"macos hotkey {'+'.join(canonical)}"

    def _dispatch_macos(self, action: DesktopAction) -> str:
        if action.kind in _POINTER_ACTIONS:
            return self._macos_dispatch_pointer(action)
        if action.kind is ActionKind.SCROLL:
            return self._macos_dispatch_scroll(action)
        if action.kind is ActionKind.TYPE_TEXT:
            return self._macos_dispatch_type_text(action)
        if action.kind is ActionKind.OPEN_APP:
            return self._macos_dispatch_open_app(action)
        if action.kind is ActionKind.HOTKEY:
            return self._macos_dispatch_hotkey(parse_canonical_hotkey(action.keys))
        raise RuntimeError(f"Unhandled macOS action: {action.kind.value}")

    @classmethod
    def _macos_app_search_dirs(cls) -> tuple[str, ...]:
        user_apps = os.path.expanduser("~/Applications")
        return (*_MACOS_APP_SEARCH_DIRS, user_apps)

    @classmethod
    def _resolve_macos_open_cmd(cls, raw_target: str) -> list[str] | None:
        cleaned = (raw_target or "").strip()
        if not cleaned or cleaned.startswith("-"):
            return None
        if "://" in cleaned:
            return ["open", cleaned]
        query = cleaned[:-4].strip() if cleaned.lower().endswith(".app") else cleaned
        if not query:
            return None

        file_manager: Any | None = None
        if not _should_avoid_macos_appkit():
            try:
                import AppKit

                ws_cls = getattr(AppKit, "NSWorkspace", None)
                if ws_cls is not None:
                    ws = ws_cls.sharedWorkspace()
                    full_path_fn = getattr(ws, "fullPathForApplication_", None)
                    if callable(full_path_fn):
                        direct_path = full_path_fn(query)
                        if isinstance(direct_path, str) and direct_path.strip():
                            return ["open", direct_path.strip()]
                fm_cls = getattr(AppKit, "NSFileManager", None)
                if fm_cls is not None:
                    file_manager = fm_cls.defaultManager()
            except Exception:
                pass

        query_cf = query.casefold()
        query_tokens = [tok.casefold() for tok in _APP_TOKEN_RE.findall(query)]
        token_matches: list[str] = []
        for app_path in _iter_macos_app_bundles(cls._macos_app_search_dirs()):
            names = _read_macos_bundle_names(app_path, file_manager=file_manager)
            if query_cf in {n.casefold() for n in names}:
                return ["open", app_path]
            if query_tokens and cls._bundle_names_match_tokens(names, query_tokens):
                token_matches.append(app_path)
        if len(token_matches) == 1:
            return ["open", token_matches[0]]
        return ["open", "-a", query]

    @staticmethod
    def _bundle_names_match_tokens(names: set[str], query_tokens: list[str]) -> bool:
        n_q = len(query_tokens)
        for name in names:
            name_tokens = [tok.casefold() for tok in _APP_TOKEN_RE.findall(name)]
            if n_q == 1 and query_tokens[0] in name_tokens:
                return True
            if (
                n_q > 1
                and n_q <= len(name_tokens)
                and any(
                    name_tokens[i : i + n_q] == query_tokens
                    for i in range(len(name_tokens) - n_q + 1)
                )
            ):
                return True
        return False

    @staticmethod
    def _cg_click(
        quartz: Any,
        pt: tuple[float, float],
        down_ev: Any,
        up_ev: Any,
        button: Any,
        clicks: int,
        *,
        recheck: Any | None = None,
    ) -> None:
        for idx in range(1, clicks + 1):
            ev_down = quartz.CGEventCreateMouseEvent(None, down_ev, pt, button)
            ev_up = quartz.CGEventCreateMouseEvent(None, up_ev, pt, button)
            quartz.CGEventSetIntegerValueField(ev_down, quartz.kCGMouseEventClickState, idx)
            quartz.CGEventSetIntegerValueField(ev_up, quartz.kCGMouseEventClickState, idx)
            if callable(recheck):
                recheck()
            quartz.CGEventPost(quartz.kCGHIDEventTap, ev_down)
            quartz.CGEventPost(quartz.kCGHIDEventTap, ev_up)

    @staticmethod
    def _x11_key(key: str) -> str:
        norm = normalize_key_name(key)
        mapping = {
            "cmd": "super",
            "enter": "Return",
            "esc": "Escape",
            "backspace": "BackSpace",
            "delete": "Delete",
            "tab": "Tab",
            "space": "space",
            "up": "Up",
            "down": "Down",
            "left": "Left",
            "right": "Right",
        }
        return mapping.get(norm, norm)

    @staticmethod
    def _macos_hotkey_script(keys: tuple[str, ...]) -> str:
        mod_map = {
            "cmd": "command down",
            "ctrl": "control down",
            "alt": "option down",
            "shift": "shift down",
        }
        canonical = parse_canonical_hotkey(keys)
        mods = [mod_map[k] for k in canonical[:-1]]
        main_key = canonical[-1]
        using_clause = f" using {{{', '.join(mods)}}}" if mods else ""
        if main_key in _MACOS_KEY_CODES:
            return (
                f'tell application "System Events" to key code '
                f"{_MACOS_KEY_CODES[main_key]}{using_clause}"
            )
        key_char = "+" if main_key == "plus" else main_key
        escaped = key_char.replace("\\", "\\\\").replace('"', '\\"')
        return f'tell application "System Events" to keystroke "{escaped}"{using_clause}'
