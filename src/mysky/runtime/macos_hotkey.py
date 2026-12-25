"""Passive macOS single-modifier tap detection and CGEventTap monitor for voice toggle.

Uses a read-only `Quartz.kCGEventTapOptionListenOnly` session tap so no keystrokes or
pointer events are ever blocked or delayed. Pure tap detection (`SingleModifierTapDetector`)
is platform-independent and directly unit-testable on Linux and macOS.
"""

from __future__ import annotations

import contextlib
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

# Mapping: canonical single-modifier key name -> (macOS virtual keycode, CGEvent flag mask, is_toggle)
SINGLE_MODIFIER_SPECS: dict[str, tuple[int, int, bool]] = {
    "RightOption": (61, 0x80000, False),
    "LeftOption": (58, 0x80000, False),
    "RightCommand": (54, 0x100000, False),
    "LeftCommand": (55, 0x100000, False),
    "RightControl": (62, 0x40000, False),
    "LeftControl": (59, 0x40000, False),
    "RightShift": (60, 0x20000, False),
    "LeftShift": (56, 0x20000, False),
    "Fn": (63, 0x800000, False),
    "CapsLock": (57, 0x10000, True),
}

SINGLE_MODIFIER_KEYS: frozenset[str] = frozenset(SINGLE_MODIFIER_SPECS)

# Excludes CapsLock (0x10000) so an active CapsLock state never blocks RightOption / etc.
PRIMARY_MODIFIER_MASKS: int = 0x100000 | 0x80000 | 0x40000 | 0x20000 | 0x800000

_UNSUPPORTED_PLATFORM_ERROR = "当前系统暂不支持单修饰键，请改绑 F5 等其他单键"
_MACOS_PERMISSION_ERROR = "需要 macOS 辅助功能或输入监控权限，请在系统设置授权或改绑 F5 等其他单键"


class SingleModifierTapDetector:
    """Detect clean solo taps of a single modifier key without colliding with combos or clicks."""

    def __init__(
        self,
        key: str,
        *,
        max_tap_s: float = 0.65,
        debounce_s: float = 0.22,
    ) -> None:
        spec = SINGLE_MODIFIER_SPECS.get(key)
        if spec is None:
            raise ValueError(f"Unsupported single-modifier key: {key}")
        self._key = key
        self._keycode, self._mask, self._is_toggle = spec
        self._max_tap_s = max_tap_s
        self._debounce_s = debounce_s
        self._armed = False
        self._dirty = False
        self._down_at = 0.0
        self._last_trigger = float("-inf")

    @property
    def key(self) -> str:
        return self._key

    def handle_flags_changed(self, keycode: int, flags: int, now: float) -> bool:
        """Process a macOS `kCGEventFlagsChanged` event; return True on a clean solo tap."""
        if self._is_toggle:
            if (
                keycode == self._keycode
                and (flags & PRIMARY_MODIFIER_MASKS) == 0
                and (now - self._last_trigger) >= self._debounce_s
            ):
                self._last_trigger = now
                return True
            return False

        other_masks = PRIMARY_MODIFIER_MASKS & ~self._mask
        if keycode == self._keycode:
            if (flags & self._mask) != 0:
                if (flags & other_masks) == 0:
                    self._armed = True
                    self._dirty = False
                    self._down_at = now
                else:
                    self._armed = False
                    self._dirty = True
                return False

            elapsed = now - self._down_at
            triggered = (
                self._armed
                and not self._dirty
                and 0.0 <= elapsed <= self._max_tap_s
                and (now - self._last_trigger) >= self._debounce_s
            )
            self._armed = False
            self._dirty = False
            if triggered:
                self._last_trigger = now
                return True
            return False

        if self._armed:
            self._armed = False
            self._dirty = True
        return False

    def handle_other_input(self) -> None:
        """Cancel any armed tap when a regular keydown or mouse click occurs while held."""
        self._armed = False
        self._dirty = True

    def reset(self) -> None:
        """Clear transient tap state (e.g. when entering/leaving hotkey capture)."""
        self._armed = False
        self._dirty = False


class MacOSModifierHotkeyMonitor:
    """Lifecycle manager for the passive macOS single-modifier voice hotkey listener."""

    def __init__(
        self,
        on_trigger: Callable[[], None],
        *,
        enable_os_tap: bool = True,
    ) -> None:
        self._on_trigger = on_trigger
        self._enable_os_tap = bool(enable_os_tap)
        self._lock = threading.Lock()
        self._enabled = False
        self._key = ""
        self._suspended = False
        self._detector: SingleModifierTapDetector | None = None
        self._active = False
        self._ok = True
        self._error = ""
        self._thread: threading.Thread | None = None
        self._run_loop: Any = None
        self._tap_port: Any = None
        self._run_loop_source: Any = None
        self._tap_callback_ref: Any = None

    def configure(self, *, enabled: bool, key: str) -> dict[str, Any]:
        """Enable, switch, or disable single-modifier monitoring based on current settings."""
        clean_key = key.strip() if isinstance(key, str) else ""
        if not enabled or clean_key not in SINGLE_MODIFIER_SPECS:
            self._stop_tap()
            with self._lock:
                self._enabled = False
                self._key = ""
                self._detector = None
                self._active = False
                self._ok = True
                self._error = ""
            return self.status()

        if not self._enable_os_tap:
            with self._lock:
                if self._detector is None or self._key != clean_key:
                    self._detector = SingleModifierTapDetector(clean_key)
                self._enabled = True
                self._key = clean_key
                self._ok = True
                self._error = ""
                self._active = not self._suspended
            return self.status()

        if sys.platform != "darwin":
            self._stop_tap()
            with self._lock:
                self._enabled = True
                self._key = clean_key
                self._detector = None
                self._ok = False
                self._active = False
                self._error = _UNSUPPORTED_PLATFORM_ERROR
            return self.status()

        with self._lock:
            already_running = (
                self._thread is not None and self._thread.is_alive() and self._tap_port is not None
            )
            if already_running:
                if self._detector is None or self._key != clean_key:
                    self._detector = SingleModifierTapDetector(clean_key)
                self._enabled = True
                self._key = clean_key
                self._ok = True
                self._error = ""
                self._active = not self._suspended
                return self._status_locked()

        self._stop_tap()
        self._start_macos_tap(clean_key)
        return self.status()

    def set_suspended(self, suspended: bool) -> dict[str, Any]:
        """Pause/resume tap detection during Preferences key capture without tearing down the tap."""
        with self._lock:
            self._suspended = bool(suspended)
            if self._detector is not None:
                self._detector.reset()
            self._active = bool(self._enabled and self._ok and not self._suspended)
            return self._status_locked()

    def status(self) -> dict[str, Any]:
        with self._lock:
            return self._status_locked()

    def _status_locked(self) -> dict[str, Any]:
        backend = "native_modifier" if self._enabled and self._key else "none"
        return {
            "backend": backend,
            "ok": self._ok,
            "enabled": self._enabled,
            "active": self._active,
            "suspended": self._suspended,
            "accelerator": self._key,
            "error": self._error,
        }

    def stop(self) -> None:
        """Cleanly stop the background CFRunLoop and invalidate any Quartz event tap."""
        self._stop_tap()
        with self._lock:
            self._enabled = False
            self._key = ""
            self._detector = None
            self._active = False
            self._ok = True
            self._error = ""

    def _start_macos_tap(self, key: str) -> None:
        ready = threading.Event()
        with self._lock:
            self._enabled = True
            self._key = key
            self._detector = SingleModifierTapDetector(key)
            self._ok = False
            self._active = False
            self._error = ""

        thread = threading.Thread(
            target=self._run_macos_tap_thread,
            args=(ready,),
            name="mysky-macos-hotkey",
            daemon=True,
        )
        with self._lock:
            self._thread = thread
        thread.start()
        if not ready.wait(timeout=2.0):
            self._stop_tap()
            with self._lock:
                self._ok = False
                self._active = False
                self._error = _MACOS_PERMISSION_ERROR

    def _run_macos_tap_thread(self, ready: threading.Event) -> None:
        if not (self._enable_os_tap and sys.platform == "darwin"):
            ready.set()
            return
        try:
            import Quartz
        except Exception:
            with self._lock:
                self._ok = False
                self._active = False
                self._error = _MACOS_PERMISSION_ERROR
            ready.set()
            return

        event_mask = (
            (1 << Quartz.kCGEventFlagsChanged)
            | (1 << Quartz.kCGEventKeyDown)
            | (1 << Quartz.kCGEventLeftMouseDown)
            | (1 << Quartz.kCGEventRightMouseDown)
        )

        def _tap_callback(_proxy: Any, event_type: int, event: Any, _refcon: Any) -> Any:
            if event_type in (
                Quartz.kCGEventTapDisabledByTimeout,
                Quartz.kCGEventTapDisabledByUserInput,
            ):
                with self._lock:
                    port = self._tap_port
                if port is not None:
                    with contextlib.suppress(Exception):
                        Quartz.CGEventTapEnable(port, True)
                return event

            fire = False
            with self._lock:
                det = self._detector
                if det is None:
                    return event
                if self._suspended or not self._enabled:
                    det.reset()
                    return event
                if event_type == Quartz.kCGEventFlagsChanged:
                    keycode = int(
                        Quartz.CGEventGetIntegerValueField(event, Quartz.kCGKeyboardEventKeycode)
                    )
                    flags = int(Quartz.CGEventGetFlags(event))
                    fire = det.handle_flags_changed(keycode, flags, time.monotonic())
                elif event_type in (
                    Quartz.kCGEventKeyDown,
                    Quartz.kCGEventLeftMouseDown,
                    Quartz.kCGEventRightMouseDown,
                ):
                    det.handle_other_input()

            if fire:
                with contextlib.suppress(Exception):
                    self._on_trigger()
            return event

        tap_port = None
        source = None
        run_loop = None
        try:
            tap_port = Quartz.CGEventTapCreate(
                Quartz.kCGSessionEventTap,
                Quartz.kCGHeadInsertEventTap,
                Quartz.kCGEventTapOptionListenOnly,
                event_mask,
                _tap_callback,
                None,
            )
            if tap_port is None:
                with self._lock:
                    self._ok = False
                    self._active = False
                    self._error = _MACOS_PERMISSION_ERROR
                ready.set()
                return

            source = Quartz.CFMachPortCreateRunLoopSource(None, tap_port, 0)
            run_loop = Quartz.CFRunLoopGetCurrent()
            Quartz.CFRunLoopAddSource(run_loop, source, Quartz.kCFRunLoopCommonModes)
            Quartz.CGEventTapEnable(tap_port, True)
            with self._lock:
                if not self._enabled:
                    ready.set()
                    return
                self._tap_callback_ref = _tap_callback
                self._tap_port = tap_port
                self._run_loop_source = source
                self._run_loop = run_loop
                self._ok = True
                self._error = ""
                self._active = not self._suspended
            ready.set()
            Quartz.CFRunLoopRun()
        except Exception:
            with self._lock:
                self._ok = False
                self._active = False
                self._error = _MACOS_PERMISSION_ERROR
            ready.set()
        finally:
            if tap_port is not None:
                with contextlib.suppress(Exception):
                    Quartz.CGEventTapEnable(tap_port, False)
                with contextlib.suppress(Exception):
                    Quartz.CFMachPortInvalidate(tap_port)
            if source is not None:
                with contextlib.suppress(Exception):
                    Quartz.CFRunLoopSourceInvalidate(source)
            with self._lock:
                if self._tap_port is tap_port:
                    self._tap_port = None
                if self._run_loop_source is source:
                    self._run_loop_source = None
                if self._run_loop is run_loop:
                    self._run_loop = None
                if self._tap_callback_ref is _tap_callback:
                    self._tap_callback_ref = None
                if self._thread is threading.current_thread():
                    self._thread = None

    def _stop_tap(self) -> None:
        with self._lock:
            thread = self._thread
            run_loop = self._run_loop
            tap_port = self._tap_port
            source = self._run_loop_source
            self._run_loop = None
            self._tap_port = None
            self._run_loop_source = None
            self._tap_callback_ref = None

        if sys.platform == "darwin" and (
            run_loop is not None or tap_port is not None or source is not None
        ):
            with contextlib.suppress(Exception):
                import Quartz

                if tap_port is not None:
                    with contextlib.suppress(Exception):
                        Quartz.CGEventTapEnable(tap_port, False)
                    with contextlib.suppress(Exception):
                        Quartz.CFMachPortInvalidate(tap_port)
                if source is not None:
                    with contextlib.suppress(Exception):
                        Quartz.CFRunLoopSourceInvalidate(source)
                if run_loop is not None:
                    with contextlib.suppress(Exception):
                        Quartz.CFRunLoopStop(run_loop)

        if thread is not None and thread.is_alive() and thread is not threading.current_thread():
            thread.join(timeout=1.0)
        with self._lock:
            if self._thread is thread:
                self._thread = None
