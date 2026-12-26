"""Passive macOS & Windows single-modifier tap detection and native hotkey monitor.

Uses a read-only `Quartz.kCGEventTapOptionListenOnly` session tap on macOS and passive
`WH_KEYBOARD_LL` / `WH_MOUSE_LL` hooks on Windows so no keystrokes or pointer events are
ever blocked or delayed. Pure tap detection (`SingleModifierTapDetector` and
`Win32SingleModifierAdapter`) is platform-independent and directly unit-testable on all OSes.
"""

from __future__ import annotations

import contextlib
import ctypes
import sys
import threading
import time
from collections.abc import Callable
from typing import Any

_CTYPES_ANY: Any = ctypes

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
_WIN32_FN_UNSUPPORTED_ERROR = "Windows 键盘无法监听 Fn 键，请改绑右 Alt、右 Ctrl 或 F5 等其他单键"
_WIN32_HOOK_ERROR = "Windows 底层键盘监听初始化失败，请改绑 F5 等其他单键"

# Win32 virtual key -> (canonical key name, macOS-equivalent keycode, flag mask, is_toggle)
WIN32_MODIFIER_VK_SPECS: dict[int, tuple[str, int, int, bool]] = {
    0xA5: ("RightOption", 61, 0x80000, False),  # VK_RMENU (Right Alt)
    0xA4: ("LeftOption", 58, 0x80000, False),  # VK_LMENU (Left Alt)
    0x5C: ("RightCommand", 54, 0x100000, False),  # VK_RWIN
    0x5B: ("LeftCommand", 55, 0x100000, False),  # VK_LWIN
    0xA3: ("RightControl", 62, 0x40000, False),  # VK_RCONTROL
    0xA2: ("LeftControl", 59, 0x40000, False),  # VK_LCONTROL
    0xA1: ("RightShift", 60, 0x20000, False),  # VK_RSHIFT
    0xA0: ("LeftShift", 56, 0x20000, False),  # VK_LSHIFT
    0x14: ("CapsLock", 57, 0x10000, True),  # VK_CAPITAL
}
WIN32_SINGLE_MODIFIER_KEYS: frozenset[str] = frozenset(
    name for name, _, _, _ in WIN32_MODIFIER_VK_SPECS.values()
)

_WH_KEYBOARD_LL = 13
_WH_MOUSE_LL = 14
_WM_QUIT = 0x0012
_WM_KEYDOWN = 0x0100
_WM_KEYUP = 0x0101
_WM_SYSKEYDOWN = 0x0104
_WM_SYSKEYUP = 0x0105
_WM_LBUTTONDOWN = 0x0201
_WM_RBUTTONDOWN = 0x0204
_WM_MBUTTONDOWN = 0x0207
_LLKHF_INJECTED = 0x00000010
_LLMHF_INJECTED = 0x00000001
_PM_NOREMOVE = 0x0000


class _Win32Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _Win32Msg(ctypes.Structure):
    _fields_ = [
        ("hwnd", ctypes.c_void_p),
        ("message", ctypes.c_uint),
        ("wParam", ctypes.c_size_t),
        ("lParam", ctypes.c_ssize_t),
        ("time", ctypes.c_ulong),
        ("pt", _Win32Point),
    ]


class _KbdLlHookStruct(ctypes.Structure):
    _fields_ = [
        ("vkCode", ctypes.c_ulong),
        ("scanCode", ctypes.c_ulong),
        ("flags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _MsLlHookStruct(ctypes.Structure):
    _fields_ = [
        ("pt", _Win32Point),
        ("mouseData", ctypes.c_ulong),
        ("flags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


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


class Win32SingleModifierAdapter:
    """Translate passive Win32 LL keyboard/mouse hook events into `SingleModifierTapDetector`."""

    def __init__(self, detector: SingleModifierTapDetector) -> None:
        self._detector = detector
        self._held_vks: set[int] = set()
        self._caps_down = False

    @property
    def detector(self) -> SingleModifierTapDetector:
        return self._detector

    def _current_primary_flags(self) -> int:
        flags = 0
        for vk in self._held_vks:
            spec = WIN32_MODIFIER_VK_SPECS.get(vk)
            if spec is not None and not spec[3]:
                flags |= spec[2]
        return flags

    def handle_key_event(
        self,
        vk_code: int,
        *,
        is_down: bool,
        is_injected: bool,
        now: float,
    ) -> bool:
        """Process a `WH_KEYBOARD_LL` event; ignore injected automation keys."""
        if is_injected:
            return False
        spec = WIN32_MODIFIER_VK_SPECS.get(vk_code)
        if spec is None:
            if is_down:
                self._detector.handle_other_input()
            return False

        _, mac_keycode, _, is_toggle = spec
        if is_toggle:
            if is_down:
                if self._caps_down:
                    return False
                self._caps_down = True
                return self._detector.handle_flags_changed(
                    mac_keycode, self._current_primary_flags(), now
                )
            self._caps_down = False
            return False

        if is_down:
            if vk_code in self._held_vks:
                return False
            self._held_vks.add(vk_code)
        else:
            self._held_vks.discard(vk_code)
        return self._detector.handle_flags_changed(mac_keycode, self._current_primary_flags(), now)

    def handle_mouse_button_down(self, *, is_injected: bool = False) -> None:
        if is_injected:
            return
        self._detector.handle_other_input()

    def reset(self) -> None:
        self._held_vks.clear()
        self._caps_down = False
        self._detector.reset()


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
        self._win32_adapter: Win32SingleModifierAdapter | None = None
        self._active = False
        self._ok = True
        self._error = ""
        self._thread: threading.Thread | None = None
        self._run_loop: Any = None
        self._tap_port: Any = None
        self._run_loop_source: Any = None
        self._tap_callback_ref: Any = None
        self._win32_thread_id: int | None = None
        self._win32_kb_hook: int | None = None
        self._win32_mouse_hook: int | None = None
        self._win32_callback_refs: tuple[Any, ...] = ()

    def configure(self, *, enabled: bool, key: str) -> dict[str, Any]:
        """Enable, switch, or disable single-modifier monitoring based on current settings."""
        clean_key = key.strip() if isinstance(key, str) else ""
        if not enabled or clean_key not in SINGLE_MODIFIER_SPECS:
            self._stop_tap()
            with self._lock:
                self._enabled = False
                self._key = ""
                self._detector = None
                self._win32_adapter = None
                self._active = False
                self._ok = True
                self._error = ""
            return self.status()

        if not self._enable_os_tap:
            with self._lock:
                if self._detector is None or self._key != clean_key:
                    self._detector = SingleModifierTapDetector(clean_key)
                    self._win32_adapter = Win32SingleModifierAdapter(self._detector)
                self._enabled = True
                self._key = clean_key
                self._ok = True
                self._error = ""
                self._active = not self._suspended
            return self.status()

        if sys.platform == "win32":
            if clean_key not in WIN32_SINGLE_MODIFIER_KEYS:
                self._stop_tap()
                with self._lock:
                    self._enabled = True
                    self._key = clean_key
                    self._detector = None
                    self._win32_adapter = None
                    self._ok = False
                    self._active = False
                    self._error = _WIN32_FN_UNSUPPORTED_ERROR
                return self.status()

            with self._lock:
                win_running = (
                    self._thread is not None
                    and self._thread.is_alive()
                    and self._win32_kb_hook is not None
                )
                if win_running:
                    if self._detector is None or self._key != clean_key:
                        self._detector = SingleModifierTapDetector(clean_key)
                        self._win32_adapter = Win32SingleModifierAdapter(self._detector)
                    self._enabled = True
                    self._key = clean_key
                    self._ok = True
                    self._error = ""
                    self._active = not self._suspended
                    return self._status_locked()

            self._stop_tap()
            self._start_win32_hooks(clean_key)
            return self.status()

        if sys.platform != "darwin":
            self._stop_tap()
            with self._lock:
                self._enabled = True
                self._key = clean_key
                self._detector = None
                self._win32_adapter = None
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
            if self._win32_adapter is not None:
                self._win32_adapter.reset()
            elif self._detector is not None:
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
        """Cleanly stop the background event loop / hooks and invalidate native listeners."""
        self._stop_tap()
        with self._lock:
            self._enabled = False
            self._key = ""
            self._detector = None
            self._win32_adapter = None
            self._active = False
            self._ok = True
            self._error = ""

    def _start_win32_hooks(self, key: str) -> None:
        ready = threading.Event()
        with self._lock:
            self._enabled = True
            self._key = key
            self._detector = SingleModifierTapDetector(key)
            self._win32_adapter = Win32SingleModifierAdapter(self._detector)
            self._ok = False
            self._active = False
            self._error = ""

        thread = threading.Thread(
            target=self._run_win32_hook_thread,
            args=(ready,),
            name="mysky-win32-hotkey",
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
                self._error = _WIN32_HOOK_ERROR

    def _run_win32_hook_thread(self, ready: threading.Event) -> None:
        if not (self._enable_os_tap and sys.platform == "win32"):
            ready.set()
            return
        windll = getattr(ctypes, "windll", None)
        if windll is None:
            with self._lock:
                self._ok = False
                self._active = False
                self._error = _WIN32_HOOK_ERROR
            ready.set()
            return

        user32 = windll.user32
        kernel32 = windll.kernel32
        user32.SetWindowsHookExW.argtypes = [
            ctypes.c_int,
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.c_ulong,
        ]
        user32.SetWindowsHookExW.restype = ctypes.c_void_p
        user32.UnhookWindowsHookEx.argtypes = [ctypes.c_void_p]
        user32.UnhookWindowsHookEx.restype = ctypes.c_int
        user32.CallNextHookEx.argtypes = [
            ctypes.c_void_p,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_ssize_t,
        ]
        user32.CallNextHookEx.restype = ctypes.c_ssize_t
        user32.PeekMessageW.argtypes = [
            ctypes.POINTER(_Win32Msg),
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
            ctypes.c_uint,
        ]
        user32.PeekMessageW.restype = ctypes.c_int
        user32.GetMessageW.argtypes = [
            ctypes.POINTER(_Win32Msg),
            ctypes.c_void_p,
            ctypes.c_uint,
            ctypes.c_uint,
        ]
        user32.GetMessageW.restype = ctypes.c_int
        user32.TranslateMessage.argtypes = [ctypes.POINTER(_Win32Msg)]
        user32.DispatchMessageW.argtypes = [ctypes.POINTER(_Win32Msg)]
        kernel32.GetCurrentThreadId.argtypes = []
        kernel32.GetCurrentThreadId.restype = ctypes.c_ulong

        hook_proc_t = _CTYPES_ANY.WINFUNCTYPE(
            ctypes.c_ssize_t,
            ctypes.c_int,
            ctypes.c_size_t,
            ctypes.c_ssize_t,
        )

        def _kb_proc(n_code: int, w_param: int, l_param: int) -> int:
            if n_code >= 0 and l_param:
                is_down = w_param in (_WM_KEYDOWN, _WM_SYSKEYDOWN)
                is_up = w_param in (_WM_KEYUP, _WM_SYSKEYUP)
                if is_down or is_up:
                    info = ctypes.cast(l_param, ctypes.POINTER(_KbdLlHookStruct)).contents
                    vk = int(info.vkCode)
                    injected = bool(int(info.flags) & _LLKHF_INJECTED)
                    fire = False
                    with self._lock:
                        adapter = self._win32_adapter
                        if adapter is not None:
                            if self._suspended or not self._enabled:
                                adapter.reset()
                            else:
                                fire = adapter.handle_key_event(
                                    vk,
                                    is_down=is_down,
                                    is_injected=injected,
                                    now=time.monotonic(),
                                )
                    if fire:
                        with contextlib.suppress(Exception):
                            self._on_trigger()
            return int(user32.CallNextHookEx(None, n_code, w_param, l_param))

        def _mouse_proc(n_code: int, w_param: int, l_param: int) -> int:
            if n_code >= 0 and w_param in (_WM_LBUTTONDOWN, _WM_RBUTTONDOWN, _WM_MBUTTONDOWN):
                injected = False
                if l_param:
                    info = ctypes.cast(l_param, ctypes.POINTER(_MsLlHookStruct)).contents
                    injected = bool(int(info.flags) & _LLMHF_INJECTED)
                with self._lock:
                    adapter = self._win32_adapter
                    if adapter is not None and not self._suspended and self._enabled:
                        adapter.handle_mouse_button_down(is_injected=injected)
            return int(user32.CallNextHookEx(None, n_code, w_param, l_param))

        kb_cb = hook_proc_t(_kb_proc)
        mouse_cb = hook_proc_t(_mouse_proc)
        kb_hook: int | None = None
        mouse_hook: int | None = None
        tid = int(kernel32.GetCurrentThreadId())
        try:
            # Force Win32 thread message queue creation before signaling `ready` so PostThreadMessageW works immediately.
            init_msg = _Win32Msg()
            user32.PeekMessageW(ctypes.byref(init_msg), None, 0, 0, _PM_NOREMOVE)

            kb_raw = user32.SetWindowsHookExW(_WH_KEYBOARD_LL, kb_cb, None, 0)
            if not kb_raw:
                with self._lock:
                    self._ok = False
                    self._active = False
                    self._error = _WIN32_HOOK_ERROR
                ready.set()
                return
            kb_hook = int(kb_raw)

            mouse_raw = user32.SetWindowsHookExW(_WH_MOUSE_LL, mouse_cb, None, 0)
            mouse_hook = int(mouse_raw) if mouse_raw else None

            with self._lock:
                if not self._enabled:
                    ready.set()
                    return
                self._win32_thread_id = tid
                self._win32_kb_hook = kb_hook
                self._win32_mouse_hook = mouse_hook
                self._win32_callback_refs = (kb_cb, mouse_cb)
                self._ok = True
                self._error = ""
                self._active = not self._suspended
            ready.set()

            msg = _Win32Msg()
            while True:
                rc = int(user32.GetMessageW(ctypes.byref(msg), None, 0, 0))
                if rc <= 0:
                    break
                user32.TranslateMessage(ctypes.byref(msg))
                user32.DispatchMessageW(ctypes.byref(msg))
        except Exception:
            with self._lock:
                self._ok = False
                self._active = False
                self._error = _WIN32_HOOK_ERROR
            ready.set()
        finally:
            if mouse_hook:
                with contextlib.suppress(Exception):
                    user32.UnhookWindowsHookEx(ctypes.c_void_p(mouse_hook))
            if kb_hook:
                with contextlib.suppress(Exception):
                    user32.UnhookWindowsHookEx(ctypes.c_void_p(kb_hook))
            with self._lock:
                if self._win32_thread_id == tid:
                    self._win32_thread_id = None
                if self._win32_kb_hook == kb_hook:
                    self._win32_kb_hook = None
                if self._win32_mouse_hook == mouse_hook:
                    self._win32_mouse_hook = None
                if self._win32_callback_refs == (kb_cb, mouse_cb):
                    self._win32_callback_refs = ()
                if self._thread is threading.current_thread():
                    self._thread = None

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
            win_tid = self._win32_thread_id
            self._run_loop = None
            self._tap_port = None
            self._run_loop_source = None
            self._tap_callback_ref = None
            self._win32_thread_id = None

        if sys.platform == "win32" and win_tid:
            windll = getattr(ctypes, "windll", None)
            if windll is not None:
                with contextlib.suppress(Exception):
                    user32 = windll.user32
                    user32.PostThreadMessageW.argtypes = [
                        ctypes.c_ulong,
                        ctypes.c_uint,
                        ctypes.c_size_t,
                        ctypes.c_ssize_t,
                    ]
                    user32.PostThreadMessageW.restype = ctypes.c_int
                    user32.PostThreadMessageW(ctypes.c_ulong(win_tid), _WM_QUIT, 0, 0)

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
