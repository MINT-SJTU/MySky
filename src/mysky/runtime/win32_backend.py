"""Native Win32 desktop backend (DPI-aware capture, foreground verification, and SendInput)."""

from __future__ import annotations

import contextlib
import ctypes
import os
import re
import shutil
import sys
import time
from collections.abc import Callable
from typing import Any, ClassVar, Literal

from PIL import Image

from ..protocol import normalize_key_name
from .base import WindowInfo

_CTYPES_ANY: Any = ctypes
_DPI_INITIALIZED = False

_PROCESS_QUERY_LIMITED_INFORMATION = 0x1000
_STILL_ACTIVE = 259
_MONITORINFOF_PRIMARY = 0x00000001
_SRCCOPY = 0x00CC0020
_DIB_RGB_COLORS = 0
_BI_RGB = 0

_SM_CXSCREEN = 0
_SM_CYSCREEN = 1
_SM_XVIRTUALSCREEN = 76
_SM_YVIRTUALSCREEN = 77
_SM_CXVIRTUALSCREEN = 78
_SM_CYVIRTUALSCREEN = 79

_INPUT_MOUSE = 0
_INPUT_KEYBOARD = 1

_MOUSEEVENTF_MOVE = 0x0001
_MOUSEEVENTF_LEFTDOWN = 0x0002
_MOUSEEVENTF_LEFTUP = 0x0004
_MOUSEEVENTF_RIGHTDOWN = 0x0008
_MOUSEEVENTF_RIGHTUP = 0x0010
_MOUSEEVENTF_MIDDLEDOWN = 0x0020
_MOUSEEVENTF_MIDDLEUP = 0x0040
_MOUSEEVENTF_WHEEL = 0x0800
_MOUSEEVENTF_HWHEEL = 0x01000
_MOUSEEVENTF_VIRTUALDESK = 0x4000
_MOUSEEVENTF_ABSOLUTE = 0x8000
_WM_KEYDOWN = 0x0100
_WM_KEYUP = 0x0101
_WM_CHAR = 0x0102
_WM_MOUSEWHEEL = 0x020A
_WM_MOUSEHWHEEL = 0x020E
_CWP_SKIPINVISIBLE = 0x0001
_CWP_SKIPDISABLED = 0x0002
_CWP_SKIPTRANSPARENT = 0x0004
_GA_ROOT = 2
_GWL_STYLE = -16
_ES_PASSWORD = 0x0020
_ES_READONLY = 0x0800
_WHEEL_DELTA = 120

_KEYEVENTF_EXTENDEDKEY = 0x0001
_KEYEVENTF_KEYUP = 0x0002
_KEYEVENTF_UNICODE = 0x0004

_VK_BACK = 0x08
_VK_TAB = 0x09
_VK_RETURN = 0x0D
_VK_SHIFT = 0x10
_VK_CONTROL = 0x11
_VK_MENU = 0x12
_VK_PAUSE = 0x13
_VK_CAPITAL = 0x14
_VK_ESCAPE = 0x1B
_VK_SPACE = 0x20
_VK_PRIOR = 0x21
_VK_NEXT = 0x22
_VK_END = 0x23
_VK_HOME = 0x24
_VK_LEFT = 0x25
_VK_UP = 0x26
_VK_RIGHT = 0x27
_VK_DOWN = 0x28
_VK_SNAPSHOT = 0x2C
_VK_INSERT = 0x2D
_VK_DELETE = 0x2E
_VK_LWIN = 0x5B
_VK_RWIN = 0x5C
_VK_APPS = 0x5D

_EXTENDED_VKS: frozenset[int] = frozenset(
    {
        _VK_PRIOR,
        _VK_NEXT,
        _VK_END,
        _VK_HOME,
        _VK_LEFT,
        _VK_UP,
        _VK_RIGHT,
        _VK_DOWN,
        _VK_SNAPSHOT,
        _VK_INSERT,
        _VK_DELETE,
        _VK_LWIN,
        _VK_RWIN,
        _VK_APPS,
    }
)

_VK_MAP: dict[str, int] = {
    "cmd": _VK_LWIN,
    "win": _VK_LWIN,
    "super": _VK_LWIN,
    "meta": _VK_LWIN,
    "ctrl": _VK_CONTROL,
    "control": _VK_CONTROL,
    "alt": _VK_MENU,
    "option": _VK_MENU,
    "shift": _VK_SHIFT,
    "enter": _VK_RETURN,
    "return": _VK_RETURN,
    "esc": _VK_ESCAPE,
    "escape": _VK_ESCAPE,
    "backspace": _VK_BACK,
    "delete": _VK_DELETE,
    "tab": _VK_TAB,
    "space": _VK_SPACE,
    "up": _VK_UP,
    "down": _VK_DOWN,
    "left": _VK_LEFT,
    "right": _VK_RIGHT,
    "home": _VK_HOME,
    "end": _VK_END,
    "pageup": _VK_PRIOR,
    "page_up": _VK_PRIOR,
    "pgup": _VK_PRIOR,
    "pagedown": _VK_NEXT,
    "page_down": _VK_NEXT,
    "pgdn": _VK_NEXT,
    "insert": _VK_INSERT,
    "printscreen": _VK_SNAPSHOT,
    "print_screen": _VK_SNAPSHOT,
    "prtsc": _VK_SNAPSHOT,
    "capslock": _VK_CAPITAL,
    "caps_lock": _VK_CAPITAL,
    "pause": _VK_PAUSE,
    "plus": 0xBB,  # VK_OEM_PLUS
    "=": 0xBB,
    "minus": 0xBD,  # VK_OEM_MINUS
    "-": 0xBD,
    ",": 0xBC,  # VK_OEM_COMMA
    ".": 0xBE,  # VK_OEM_PERIOD
    "/": 0xBF,  # VK_OEM_2
    ";": 0xBA,  # VK_OEM_1
    "'": 0xDE,  # VK_OEM_7
    "[": 0xDB,  # VK_OEM_4
    "]": 0xDD,  # VK_OEM_6
    "\\": 0xDC,  # VK_OEM_5
    "`": 0xC0,  # VK_OEM_3
}
for _fn_idx in range(1, 25):
    _VK_MAP[f"f{_fn_idx}"] = 0x70 + (_fn_idx - 1)

_APP_TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u4e00-\u9fff]+")

_WINDOWS_APP_ALIAS_GROUPS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("calculator", "calc", "计算器"), ("calc.exe",)),
    (("notepad", "textedit", "notes", "记事本", "文本编辑", "备忘录"), ("notepad.exe",)),
    (("explorer", "file explorer", "finder", "文件资源管理器", "资源管理器"), ("explorer.exe",)),
    (("terminal", "windows terminal", "终端"), ("wt.exe", "powershell.exe", "cmd.exe")),
    (("powershell",), ("powershell.exe",)),
    (("cmd", "command prompt", "命令提示符"), ("cmd.exe",)),
    (("paint", "画图"), ("mspaint.exe",)),
    (("settings", "system settings", "system preferences", "设置", "系统设置"), ("ms-settings:",)),
    (("edge", "microsoft edge"), ("msedge.exe",)),
    (("safari", "browser", "浏览器"), ("__default_browser__", "chrome.exe", "msedge.exe")),
    (("chrome", "google chrome", "谷歌浏览器"), ("chrome.exe",)),
    (("firefox", "火狐", "火狐浏览器"), ("firefox.exe",)),
    (("wechat", "微信"), ("WeChat.exe", "Weixin.exe")),
    (("feishu", "飞书"), ("Feishu.exe",)),
    (("lark",), ("Lark.exe",)),
    (("qq",), ("QQ.exe",)),
    (("douyin", "抖音"), ("douyin.exe",)),
    (("dingtalk", "钉钉"), ("DingTalk.exe",)),
    (("vscode", "vs code", "visual studio code"), ("Code.exe",)),
    (("task manager", "任务管理器"), ("taskmgr.exe",)),
    (("snipping tool", "截图工具"), ("SnippingTool.exe",)),
    (("word", "microsoft word"), ("WINWORD.EXE",)),
    (("excel", "microsoft excel"), ("EXCEL.EXE",)),
    (("powerpoint", "microsoft powerpoint"), ("POWERPNT.EXE",)),
)
_WINDOWS_APP_ALIASES: dict[str, tuple[str, ...]] = {
    alias: cands for aliases, cands in _WINDOWS_APP_ALIAS_GROUPS for alias in aliases
}

# Bilingual Start Menu shortcut names for apps whose `.lnk` uses localized Chinese/English stems.
_WINDOWS_SHORTCUT_ALIAS_GROUPS: tuple[tuple[tuple[str, ...], tuple[str, ...]], ...] = (
    (("wechat", "weixin", "微信"), ("微信", "wechat", "weixin")),
    (("feishu", "飞书"), ("飞书", "feishu", "lark")),
    (("lark",), ("飞书", "lark", "feishu")),
    (("douyin", "抖音"), ("抖音", "douyin")),
    (("dingtalk", "钉钉"), ("钉钉", "dingtalk")),
    (("netease music", "cloudmusic", "网易云音乐"), ("网易云音乐", "cloudmusic")),
    (("vscode", "vs code"), ("visual studio code",)),
)
_WINDOWS_SHORTCUT_ALIASES: dict[str, tuple[str, ...]] = {
    alias: stems for aliases, stems in _WINDOWS_SHORTCUT_ALIAS_GROUPS for alias in aliases
}

_WINDOWS_SYMBOLIC_LABEL_PAIRS: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    "spotlight": (("cmd", "s"), ("cmd", "space")),
    "spotlight_window": (("cmd", "e"), ("cmd", "alt", "space")),
    "space_left": (("cmd", "ctrl", "left"), ("ctrl", "left")),
    "space_right": (("cmd", "ctrl", "right"), ("ctrl", "right")),
    "mission_control": (("cmd", "tab"), ("ctrl", "up")),
    "show_desktop": (("cmd", "d"), ("f11",)),
    "application_windows": (("alt", "tab"), ("ctrl", "down")),
    "next_input_source": (("cmd", "space"), ("ctrl", "space")),
    "previous_input_source": (("cmd", "shift", "space"), ("ctrl", "alt", "space")),
    "screenshot": (("printscreen",), ("cmd", "shift", "3")),
    "screenshot_to_clipboard": (("printscreen",), ("cmd", "ctrl", "shift", "3")),
    "screenshot_region": (("cmd", "shift", "s"), ("cmd", "shift", "4")),
    "screenshot_region_to_clipboard": (("cmd", "shift", "s"), ("cmd", "ctrl", "shift", "4")),
    "focus_menu_bar": (("f10",), ("ctrl", "f2")),
    "focus_next_window": (("alt", "tab"), ("cmd", "`")),
    "character_viewer": (("cmd", "."), ("ctrl", "cmd", "space")),
    "zoom_in": (("ctrl", "plus"), ("cmd", "plus")),
    "zoom_out": (("ctrl", "minus"), ("cmd", "minus")),
    "launchpad": (("cmd",), ("f4",)),
}
_WINDOWS_SYMBOLIC_LABEL_MAP: dict[str, tuple[tuple[frozenset[str], ...], tuple[str, ...]]] = {
    lbl: ((frozenset(win_k), frozenset(mac_k)), win_k)
    for lbl, (win_k, mac_k) in _WINDOWS_SYMBOLIC_LABEL_PAIRS.items()
}

_WINDOWS_UNSUPPORTED_SYMBOLIC_LABELS: frozenset[str] = frozenset(
    {
        "focus_dock",
        "focus_toolbar",
        "focus_next_control",
        "focus_status_menus",
        "focus_floating_windows",
        "focus_drawer",
        "toggle_dock_autohide",
        "look_up_word",
        "toggle_zoom",
        "toggle_zoom_smoothing",
        "invert_screen",
        "toggle_voice_over",
        "show_accessibility_controls",
        "toggle_contrast_increase",
        "toggle_contrast_decrease",
    }
)

_WINDOWS_PRESERVED_WIN_COMBOS: frozenset[frozenset[str]] = frozenset(
    {
        frozenset({"cmd"}),
        frozenset({"cmd", "e"}),
        frozenset({"cmd", "d"}),
        frozenset({"cmd", "shift", "s"}),
        frozenset({"cmd", "."}),
        frozenset({"cmd", "ctrl", "left"}),
        frozenset({"cmd", "ctrl", "right"}),
    }
)

_MACOS_APP_CTRL_KEYS: frozenset[str] = frozenset("tlacvxzfwnposkbh=0123456789[]") | frozenset(
    {"y", "plus", "minus"}
)


class _POINT(ctypes.Structure):
    _fields_: ClassVar[Any] = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _RECT(ctypes.Structure):
    _fields_: ClassVar[Any] = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


class _GUITHREADINFO(ctypes.Structure):
    _fields_: ClassVar[Any] = [
        ("cbSize", ctypes.c_ulong),
        ("flags", ctypes.c_ulong),
        ("hwndActive", ctypes.c_void_p),
        ("hwndFocus", ctypes.c_void_p),
        ("hwndCapture", ctypes.c_void_p),
        ("hwndMenuOwner", ctypes.c_void_p),
        ("hwndMoveSize", ctypes.c_void_p),
        ("hwndCaret", ctypes.c_void_p),
        ("rcCaret", _RECT),
    ]


class _MONITORINFO(ctypes.Structure):
    _fields_: ClassVar[Any] = [
        ("cbSize", ctypes.c_ulong),
        ("rcMonitor", _RECT),
        ("rcWork", _RECT),
        ("dwFlags", ctypes.c_ulong),
    ]


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_: ClassVar[Any] = [
        ("biSize", ctypes.c_ulong),
        ("biWidth", ctypes.c_long),
        ("biHeight", ctypes.c_long),
        ("biPlanes", ctypes.c_ushort),
        ("biBitCount", ctypes.c_ushort),
        ("biCompression", ctypes.c_ulong),
        ("biSizeImage", ctypes.c_ulong),
        ("biXPelsPerMeter", ctypes.c_long),
        ("biYPelsPerMeter", ctypes.c_long),
        ("biClrUsed", ctypes.c_ulong),
        ("biClrImportant", ctypes.c_ulong),
    ]


class _MOUSEINPUT(ctypes.Structure):
    _fields_: ClassVar[Any] = [
        ("dx", ctypes.c_long),
        ("dy", ctypes.c_long),
        ("mouseData", ctypes.c_ulong),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _KEYBDINPUT(ctypes.Structure):
    _fields_: ClassVar[Any] = [
        ("wVk", ctypes.c_ushort),
        ("wScan", ctypes.c_ushort),
        ("dwFlags", ctypes.c_ulong),
        ("time", ctypes.c_ulong),
        ("dwExtraInfo", ctypes.c_size_t),
    ]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_: ClassVar[Any] = [
        ("uMsg", ctypes.c_ulong),
        ("wParamL", ctypes.c_ushort),
        ("wParamH", ctypes.c_ushort),
    ]


class _INPUT_UNION(ctypes.Union):
    _fields_: ClassVar[Any] = [
        ("mi", _MOUSEINPUT),
        ("ki", _KEYBDINPUT),
        ("hi", _HARDWAREINPUT),
    ]


class _INPUT(ctypes.Structure):
    _fields_: ClassVar[Any] = [
        ("type", ctypes.c_ulong),
        ("union", _INPUT_UNION),
    ]


def win32_is_available() -> bool:
    if sys.platform != "win32":
        return False
    windll = getattr(ctypes, "windll", None)
    return windll is not None and hasattr(windll, "user32") and hasattr(windll, "kernel32")


def _windll() -> Any:
    return _CTYPES_ANY.windll


_WIN32_KERNEL32_ERR: Any = None
_WIN32_USER32_ERR: Any = None


def _is_real_windll(windll: Any) -> bool:
    real = getattr(ctypes, "windll", None)
    return real is not None and windll is real


def _get_win32_kernel32() -> tuple[Any, bool]:
    """Return `(kernel32, uses_last_error)` preferring `WinDLL(..., use_last_error=True)` on live Win32."""
    global _WIN32_KERNEL32_ERR
    windll = _windll()
    if not _is_real_windll(windll):
        return windll.kernel32, False
    if _WIN32_KERNEL32_ERR is None:
        windll_cls = getattr(ctypes, "WinDLL", None)
        if windll_cls is None:
            return windll.kernel32, False
        k32 = windll_cls("kernel32", use_last_error=True)
        vp, ci, cu = ctypes.c_void_p, ctypes.c_int, ctypes.c_ulong
        with contextlib.suppress(Exception):
            _set_sigs(
                k32,
                (
                    ("OpenProcess", [cu, ci, cu], vp),
                    ("GetExitCodeProcess", [vp, ctypes.POINTER(cu)], ci),
                    ("CloseHandle", [vp], ci),
                ),
            )
        _WIN32_KERNEL32_ERR = k32
    return _WIN32_KERNEL32_ERR, True


def _get_win32_user32() -> tuple[Any, bool]:
    """Return `(user32, uses_last_error)` preferring `WinDLL(..., use_last_error=True)` on live Win32."""
    global _WIN32_USER32_ERR
    windll = _windll()
    if not _is_real_windll(windll):
        return windll.user32, False
    if _WIN32_USER32_ERR is None:
        windll_cls = getattr(ctypes, "WinDLL", None)
        if windll_cls is None:
            return windll.user32, False
        u32 = windll_cls("user32", use_last_error=True)
        with contextlib.suppress(Exception):
            _set_sigs(
                u32,
                (
                    (
                        "SendInput",
                        [ctypes.c_uint, ctypes.POINTER(_INPUT), ctypes.c_int],
                        ctypes.c_uint,
                    ),
                ),
            )
        _WIN32_USER32_ERR = u32
    return _WIN32_USER32_ERR, True


_SIGNATURES_CONFIGURED = False


def _set_sigs(lib: Any, specs: tuple[tuple[str, list[Any], Any], ...]) -> None:
    for name, argtypes, restype in specs:
        fn = getattr(lib, name)
        fn.argtypes = argtypes
        fn.restype = restype


def _configure_win32_window_signatures() -> None:
    """Declare 64-bit-safe argtypes/restype on frequently called Win32 APIs."""
    global _SIGNATURES_CONFIGURED
    if _SIGNATURES_CONFIGURED or not win32_is_available():
        return
    windll = _windll()
    vp, ci, cu, cl, cs, css = (
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_ulong,
        ctypes.c_long,
        ctypes.c_size_t,
        ctypes.c_ssize_t,
    )
    with contextlib.suppress(Exception):
        _set_sigs(
            windll.user32,
            (
                ("GetForegroundWindow", [], vp),
                ("IsWindowVisible", [vp], ci),
                ("IsIconic", [vp], ci),
                ("ShowWindow", [vp, ci], ci),
                ("GetWindowThreadProcessId", [vp, ctypes.POINTER(cu)], cu),
                ("GetWindowTextLengthW", [vp], ci),
                ("GetWindowTextW", [vp, ctypes.c_wchar_p, ci], ci),
                ("GetClassNameW", [vp, ctypes.c_wchar_p, ci], ci),
                ("GetWindowRect", [vp, ctypes.POINTER(_RECT)], ci),
                ("AttachThreadInput", [cu, cu, ci], ci),
                ("BringWindowToTop", [vp], ci),
                ("SetForegroundWindow", [vp], ci),
                ("EnumWindows", [vp, css], ci),
                ("EnumChildWindows", [vp, vp, css], ci),
                ("GetGUIThreadInfo", [cu, ctypes.POINTER(_GUITHREADINFO)], ci),
                ("GetAncestor", [vp, ctypes.c_uint], vp),
                ("GetWindowLongW", [vp, ci], cl),
                ("ScreenToClient", [vp, ctypes.POINTER(_POINT)], ci),
                ("ChildWindowFromPointEx", [vp, _POINT, ctypes.c_uint32], vp),
                ("PostMessageW", [vp, ctypes.c_uint32, cs, css], ci),
                ("GetDC", [vp], vp),
                ("ReleaseDC", [vp, vp], ci),
            ),
        )
        _set_sigs(
            windll.kernel32,
            (
                ("OpenProcess", [cu, ci, cu], vp),
                ("QueryFullProcessImageNameW", [vp, cu, ctypes.c_wchar_p, ctypes.POINTER(cu)], ci),
                ("GetExitCodeProcess", [vp, ctypes.POINTER(cu)], ci),
                ("CloseHandle", [vp], ci),
                ("GetCurrentThreadId", [], cu),
            ),
        )
        _set_sigs(
            windll.gdi32,
            (
                ("CreateCompatibleDC", [vp], vp),
                ("CreateCompatibleBitmap", [vp, ci, ci], vp),
                ("SelectObject", [vp, vp], vp),
                ("BitBlt", [vp, ci, ci, ci, ci, vp, ci, ci, cu], ci),
                ("GetDIBits", [vp, vp, ctypes.c_uint, ctypes.c_uint, vp, vp, ctypes.c_uint], ci),
                ("DeleteObject", [vp], ci),
                ("DeleteDC", [vp], ci),
            ),
        )
    _SIGNATURES_CONFIGURED = True


def _hwnd_tid_pid(user32: Any, hwnd: int) -> tuple[int, int]:
    pid = ctypes.c_ulong(0)
    tid = int(user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(pid)))
    return tid, int(pid.value)


def _hwnd_class(user32: Any, hwnd: int, size: int = 256) -> str:
    buf = ctypes.create_unicode_buffer(size)
    return (
        buf.value.strip() if int(user32.GetClassNameW(ctypes.c_void_p(hwnd), buf, size)) > 0 else ""
    )


def _hwnd_title(user32: Any, hwnd: int) -> str:
    length = int(user32.GetWindowTextLengthW(ctypes.c_void_p(hwnd)))
    if length <= 0:
        return ""
    buf = ctypes.create_unicode_buffer(length + 2)
    return (
        buf.value.strip()
        if int(user32.GetWindowTextW(ctypes.c_void_p(hwnd), buf, length + 2)) > 0
        else ""
    )


def ensure_win32_dpi_awareness() -> bool:
    """Promote the process to Per-Monitor DPI Aware v2 so GDI/mss/SendInput coordinates align."""
    global _DPI_INITIALIZED
    if not win32_is_available():
        return False
    if _DPI_INITIALIZED:
        return True
    windll = _windll()
    user32 = windll.user32
    shcore = getattr(windll, "shcore", None)
    succeeded = False
    for call in (
        lambda: bool(
            getattr(user32, "SetProcessDpiAwarenessContext", lambda _c: 0)(ctypes.c_void_p(-4))
        ),
        lambda: (
            shcore is not None
            and getattr(shcore, "SetProcessDpiAwareness", lambda _v: -1)(2)
            in (0, -2147024891, 0x80070005)
        ),
        lambda: bool(getattr(user32, "SetProcessDPIAware", lambda: 0)()),
    ):
        with contextlib.suppress(Exception):
            if call():
                succeeded = True
                break
    if succeeded:
        _DPI_INITIALIZED = True
        return True
    return False


def win32_pid_is_alive(pid: int) -> bool:
    if pid <= 0 or not win32_is_available():
        return False
    _configure_win32_window_signatures()
    kernel32, use_last_err = _get_win32_kernel32()
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
    if not handle:
        # ERROR_ACCESS_DENIED (5) means the process exists at a higher integrity level.
        err = int(_CTYPES_ANY.get_last_error()) if use_last_err else int(kernel32.GetLastError())
        return err == 5
    try:
        exit_code = ctypes.c_ulong(0)
        ok = kernel32.GetExitCodeProcess(ctypes.c_void_p(handle), ctypes.byref(exit_code))
        return bool(ok and exit_code.value == _STILL_ACTIVE)
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))


def win32_monitor_bounds(monitor_index: int = 1) -> tuple[int, int, int, int] | None:
    """Return `(origin_x, origin_y, width, height)` for the 1-indexed monitor (primary first)."""
    if not win32_is_available():
        return None
    ensure_win32_dpi_awareness()
    user32 = _windll().user32
    monitors: list[tuple[bool, int, int, int, int]] = []

    callback_type = _CTYPES_ANY.WINFUNCTYPE(
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.POINTER(_RECT),
        ctypes.c_ssize_t,
    )

    def _enum_cb(hmonitor: int, _hdc: int, _lprect: Any, _lparam: int) -> int:
        info = _MONITORINFO()
        info.cbSize = ctypes.sizeof(_MONITORINFO)
        if user32.GetMonitorInfoW(ctypes.c_void_p(hmonitor), ctypes.byref(info)):
            rc = info.rcMonitor
            w = int(rc.right - rc.left)
            h = int(rc.bottom - rc.top)
            if w > 0 and h > 0:
                is_primary = bool(info.dwFlags & _MONITORINFOF_PRIMARY)
                monitors.append((is_primary, int(rc.left), int(rc.top), w, h))
        return 1

    try:
        cb = callback_type(_enum_cb)
        user32.EnumDisplayMonitors(None, None, cb, 0)
    except Exception:
        monitors.clear()

    if monitors:
        monitors.sort(key=lambda item: (0 if item[0] else 1, item[1], item[2]))
        idx = min(max(1, int(monitor_index)) - 1, len(monitors) - 1)
        _, ox, oy, w, h = monitors[idx]
        return (ox, oy, w, h)

    sw = int(user32.GetSystemMetrics(_SM_CXSCREEN))
    sh = int(user32.GetSystemMetrics(_SM_CYSCREEN))
    if sw > 0 and sh > 0:
        return (0, 0, sw, sh)
    return None


def win32_grab_screen(bounds: tuple[int, int, int, int]) -> Image.Image:
    """Capture `bounds` via Win32 GDI BitBlt (automatically respects WDA_EXCLUDEFROMCAPTURE)."""
    if not win32_is_available():
        raise RuntimeError("Win32 GDI screen capture is only available on Windows")
    ensure_win32_dpi_awareness()
    _configure_win32_window_signatures()
    ox, oy, width, height = bounds
    if width <= 0 or height <= 0:
        raise ValueError(f"Invalid Win32 screen capture bounds: {bounds}")

    windll = _windll()
    user32 = windll.user32
    gdi32 = windll.gdi32

    hdc_screen = user32.GetDC(None)
    if not hdc_screen:
        raise RuntimeError("Win32 GetDC(NULL) failed")
    hdc_mem = None
    hbmp = None
    old_obj = None
    try:
        hdc_mem = gdi32.CreateCompatibleDC(hdc_screen)
        if not hdc_mem:
            raise RuntimeError("Win32 CreateCompatibleDC failed")
        hbmp = gdi32.CreateCompatibleBitmap(hdc_screen, width, height)
        if not hbmp:
            raise RuntimeError("Win32 CreateCompatibleBitmap failed")
        old_obj = gdi32.SelectObject(hdc_mem, hbmp)
        ok = gdi32.BitBlt(
            hdc_mem,
            0,
            0,
            width,
            height,
            hdc_screen,
            ox,
            oy,
            _SRCCOPY,
        )
        if not ok:
            raise RuntimeError("Win32 BitBlt failed")

        bmi = _BITMAPINFOHEADER()
        bmi.biSize = ctypes.sizeof(_BITMAPINFOHEADER)
        bmi.biWidth = width
        bmi.biHeight = -height  # top-down DIB
        bmi.biPlanes = 1
        bmi.biBitCount = 32
        bmi.biCompression = _BI_RGB

        buf_len = width * height * 4
        buf = ctypes.create_string_buffer(buf_len)
        lines = gdi32.GetDIBits(
            hdc_mem,
            hbmp,
            0,
            height,
            buf,
            ctypes.byref(bmi),
            _DIB_RGB_COLORS,
        )
        if lines != height:
            raise RuntimeError(f"Win32 GetDIBits returned {lines} scanlines (expected {height})")
        return Image.frombytes("RGB", (width, height), buf.raw, "raw", "BGRX")
    finally:
        if hdc_mem and old_obj:
            gdi32.SelectObject(hdc_mem, old_obj)
        if hbmp:
            gdi32.DeleteObject(hbmp)
        if hdc_mem:
            gdi32.DeleteDC(hdc_mem)
        user32.ReleaseDC(None, hdc_screen)


def _query_process_exe_name(pid: int) -> str:
    if pid <= 0 or not win32_is_available():
        return ""
    _configure_win32_window_signatures()
    kernel32 = _windll().kernel32
    handle = kernel32.OpenProcess(_PROCESS_QUERY_LIMITED_INFORMATION, 0, int(pid))
    if not handle:
        return ""
    try:
        buf_size = ctypes.c_ulong(1024)
        buf = ctypes.create_unicode_buffer(1024)
        ok = kernel32.QueryFullProcessImageNameW(
            ctypes.c_void_p(handle), 0, buf, ctypes.byref(buf_size)
        )
        if not ok:
            return ""
        full_path = buf.value.strip()
        return os.path.basename(full_path) if full_path else ""
    finally:
        kernel32.CloseHandle(ctypes.c_void_p(handle))


_UWP_HOST_EXES: frozenset[str] = frozenset({"applicationframehost.exe"})


def _resolve_uwp_hosted_process(hwnd: int, host_pid: int) -> tuple[int, str] | None:
    """Resolve the unique hosted UWP app `(pid, exe_name)` inside an `ApplicationFrameHost`.

    Inspects every child HWND by class name (caching process-name queries by PID rather than
    deduplicating HWNDs by PID) so enumeration order never hides a `Windows.UI.Core.CoreWindow`
    behind a non-core child window. Fails closed (`None`) whenever a `CoreWindow`'s process
    cannot be identified or multiple ambiguous candidate processes exist.
    """
    if not hwnd or host_pid <= 0 or not win32_is_available():
        return None
    _configure_win32_window_signatures()
    user32 = _windll().user32
    host_pid_int = int(host_pid)
    exe_cache: dict[int, str] = {}
    core_procs: dict[tuple[int, str], tuple[int, str]] = {}
    other_procs: dict[tuple[int, str], tuple[int, str]] = {}
    unverified_core = False
    unverified_other = False
    enum_failed = False
    enum_cb_t = _CTYPES_ANY.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_ssize_t)

    def _child_cb(child_hwnd: Any, _lp: int) -> int:
        nonlocal unverified_core, unverified_other, enum_failed
        try:
            if not child_hwnd:
                return 1
            child_int = int(child_hwnd)
            _, cpid_int = _hwnd_tid_pid(user32, child_int)
            if cpid_int == host_pid_int:
                return 1
            cls = _hwnd_class(user32, child_int, 128)
            if cpid_int <= 0:
                if cls == "Windows.UI.Core.CoreWindow":
                    unverified_core = True
                else:
                    unverified_other = True
                return 1
            child_exe = exe_cache.get(cpid_int)
            if child_exe is None:
                child_exe = _query_process_exe_name(cpid_int)
                exe_cache[cpid_int] = child_exe
            exe_low = child_exe.lower() if child_exe else ""
            if cls == "Windows.UI.Core.CoreWindow":
                if not child_exe or exe_low in _UWP_HOST_EXES:
                    unverified_core = True
                else:
                    core_procs[(cpid_int, exe_low)] = (cpid_int, child_exe)
            else:
                if not child_exe:
                    unverified_other = True
                elif exe_low not in _UWP_HOST_EXES:
                    other_procs[(cpid_int, exe_low)] = (cpid_int, child_exe)
        except Exception:
            enum_failed = True
        return 1

    try:
        user32.EnumChildWindows(ctypes.c_void_p(hwnd), enum_cb_t(_child_cb), 0)
    except Exception:
        return None
    if enum_failed or unverified_core:
        return None
    if core_procs:
        if len(core_procs) == 1:
            return next(iter(core_procs.values()))
        return None
    if unverified_other:
        return None
    if len(other_procs) == 1:
        return next(iter(other_procs.values()))
    return None


def parse_win32_window_identity(window_id: str) -> tuple[int, int] | None:
    if not window_id.startswith("win32:"):
        return None
    parts = window_id.split(":")
    if len(parts) != 3:
        return None
    if not (parts[1].isdigit() and parts[2].isdigit()):
        return None
    pid = int(parts[1])
    hwnd = int(parts[2])
    if pid <= 0 or hwnd <= 0:
        return None
    return (pid, hwnd)


def win32_window_bounds(window_id: str) -> tuple[int, int, int, int] | None:
    if not win32_is_available():
        return None
    ident = parse_win32_window_identity(window_id)
    if ident is None:
        return None
    _, hwnd = ident
    ensure_win32_dpi_awareness()
    _configure_win32_window_signatures()
    user32 = _windll().user32
    rect = _RECT()
    if not user32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(rect)):
        return None
    w = int(rect.right - rect.left)
    h = int(rect.bottom - rect.top)
    if w <= 0 or h <= 0:
        return None
    return (int(rect.left), int(rect.top), w, h)


def win32_foreground_window() -> WindowInfo:
    """Query the active Win32 foreground window with atomic pre/post handle verification."""
    if not win32_is_available():
        return WindowInfo(readable=False)
    ensure_win32_dpi_awareness()
    _configure_win32_window_signatures()
    user32 = _windll().user32

    try:
        hwnd = user32.GetForegroundWindow()
        if not hwnd or not user32.IsWindowVisible(ctypes.c_void_p(hwnd)):
            return WindowInfo(readable=False)
        hwnd_int = int(hwnd)
        _, pid_int = _hwnd_tid_pid(user32, hwnd_int)
        if pid_int <= 0:
            return WindowInfo(readable=False)

        title = _hwnd_title(user32, hwnd_int)

        exe_name = _query_process_exe_name(pid_int)
        if not exe_name:
            return WindowInfo(readable=False)
        effective_pid = pid_int
        if exe_name.lower() in _UWP_HOST_EXES:
            hosted = _resolve_uwp_hosted_process(hwnd_int, pid_int)
            if hosted is None:
                return WindowInfo(readable=False)
            effective_pid, exe_name = hosted
        exe_stem = os.path.splitext(exe_name)[0].strip()
        if not exe_stem:
            return WindowInfo(readable=False)
        app_name = exe_stem

        bounds: tuple[int, int, int, int] | None = None
        rect = _RECT()
        if user32.GetWindowRect(ctypes.c_void_p(hwnd), ctypes.byref(rect)):
            rw = int(rect.right - rect.left)
            rh = int(rect.bottom - rect.top)
            if rw > 0 and rh > 0:
                bounds = (int(rect.left), int(rect.top), rw, rh)

        # Fail closed if foreground focus changed while inspecting metadata.
        if user32.GetForegroundWindow() != hwnd:
            return WindowInfo(readable=False)

        return WindowInfo(
            title=title,
            app_name=app_name,
            owner_name=app_name,
            window_id=f"win32:{effective_pid}:{hwnd_int}",
            bounds=bounds,
            bundle_id=exe_name.lower(),
            readable=True,
        )
    except Exception:
        return WindowInfo(readable=False)


def win32_pointer_position() -> tuple[int, int] | None:
    if not win32_is_available():
        return None
    ensure_win32_dpi_awareness()
    pt = _POINT()
    if not _windll().user32.GetCursorPos(ctypes.byref(pt)):
        return None
    return (int(pt.x), int(pt.y))


def _send_inputs(inputs: list[_INPUT]) -> None:
    if not inputs:
        return
    user32, use_last_err = _get_win32_user32()
    arr_type = _INPUT * len(inputs)
    arr = arr_type(*inputs)
    sent = int(user32.SendInput(len(inputs), arr, ctypes.sizeof(_INPUT)))
    if sent != len(inputs):
        err = (
            int(_CTYPES_ANY.get_last_error())
            if use_last_err
            else int(_windll().kernel32.GetLastError())
        )
        raise RuntimeError(f"Win32 SendInput dispatched {sent}/{len(inputs)} events (err={err})")


def _normalize_virtual_desktop_xy(px: int, py: int) -> tuple[int, int]:
    user32 = _windll().user32
    vx = int(user32.GetSystemMetrics(_SM_XVIRTUALSCREEN))
    vy = int(user32.GetSystemMetrics(_SM_YVIRTUALSCREEN))
    vw = int(user32.GetSystemMetrics(_SM_CXVIRTUALSCREEN))
    vh = int(user32.GetSystemMetrics(_SM_CYVIRTUALSCREEN))
    if vw <= 1 or vh <= 1:
        vw = max(2, int(user32.GetSystemMetrics(_SM_CXSCREEN)))
        vh = max(2, int(user32.GetSystemMetrics(_SM_CYSCREEN)))
        vx = 0
        vy = 0
    nx = round(((px - vx) * 65535) / (vw - 1))
    ny = round(((py - vy) * 65535) / (vh - 1))
    return (max(0, min(65535, nx)), max(0, min(65535, ny)))


_MOUSE_BTN_FLAGS: dict[str, tuple[int, int]] = {
    "left": (_MOUSEEVENTF_LEFTDOWN, _MOUSEEVENTF_LEFTUP),
    "right": (_MOUSEEVENTF_RIGHTDOWN, _MOUSEEVENTF_RIGHTUP),
    "middle": (_MOUSEEVENTF_MIDDLEDOWN, _MOUSEEVENTF_MIDDLEUP),
}


def _mouse_event(flags: int, *, dx: int = 0, dy: int = 0, data: int = 0) -> _INPUT:
    inp = _INPUT(type=_INPUT_MOUSE)
    inp.union.mi = _MOUSEINPUT(dx=dx, dy=dy, mouseData=data, dwFlags=flags, time=0, dwExtraInfo=0)
    return inp


def win32_move_cursor(px: int, py: int) -> None:
    """Move cursor via SetCursorPos + absolute SendInput so hover tracking and position match."""
    ensure_win32_dpi_awareness()
    _windll().user32.SetCursorPos(int(px), int(py))
    nx, ny = _normalize_virtual_desktop_xy(int(px), int(py))
    _send_inputs(
        [
            _mouse_event(
                _MOUSEEVENTF_MOVE | _MOUSEEVENTF_ABSOLUTE | _MOUSEEVENTF_VIRTUALDESK, dx=nx, dy=ny
            )
        ]
    )
    _windll().user32.SetCursorPos(int(px), int(py))


def win32_mouse_button(button: Literal["left", "right", "middle"], *, down: bool) -> None:
    ensure_win32_dpi_awareness()
    down_flag, up_flag = _MOUSE_BTN_FLAGS.get(button, _MOUSE_BTN_FLAGS["left"])
    _send_inputs([_mouse_event(down_flag if down else up_flag)])


def win32_mouse_click(button: Literal["left", "right", "middle"] = "left") -> None:
    ensure_win32_dpi_awareness()
    down_flag, up_flag = _MOUSE_BTN_FLAGS.get(button, _MOUSE_BTN_FLAGS["left"])
    _send_inputs([_mouse_event(down_flag), _mouse_event(up_flag)])


def _signed_dword(val: int) -> int:
    return ctypes.c_ulong(ctypes.c_long(val).value).value


def win32_mouse_scroll(dx: int, dy: int) -> None:
    """Emit Win32 vertical (+dy = UP, -dy = DOWN) and horizontal (+dx = RIGHT) wheel events."""
    ensure_win32_dpi_awareness()
    events: list[_INPUT] = []
    if dy != 0:
        events.append(_mouse_event(_MOUSEEVENTF_WHEEL, data=_signed_dword(int(dy) * _WHEEL_DELTA)))
    if dx != 0:
        events.append(_mouse_event(_MOUSEEVENTF_HWHEEL, data=_signed_dword(int(dx) * _WHEEL_DELTA)))
    _send_inputs(events)


def _resolve_child_hwnd_at_screen_point(root_hwnd: int, px: int, py: int) -> int:
    """Walk visible child HWNDs inside `root_hwnd` containing screen point `(px, py)`."""
    if not root_hwnd or not win32_is_available():
        return root_hwnd
    user32 = _windll().user32
    flags = _CWP_SKIPINVISIBLE | _CWP_SKIPDISABLED | _CWP_SKIPTRANSPARENT
    cur = int(root_hwnd)
    for _ in range(16):
        pt = _POINT(int(px), int(py))
        if not user32.ScreenToClient(ctypes.c_void_p(cur), ctypes.byref(pt)):
            break
        child = int(user32.ChildWindowFromPointEx(ctypes.c_void_p(cur), pt, flags) or 0)
        if not child or child == cur:
            break
        cur = child
    return cur


def win32_scroll_window_at_point(hwnd: int, px: int, py: int, dx: int, dy: int) -> bool:
    """Post `WM_MOUSEWHEEL`/`WM_MOUSEHWHEEL` directly to `hwnd` at `(px, py)` without moving cursor."""
    if not hwnd or not win32_is_available():
        return False
    if not (-32768 <= int(px) <= 32767 and -32768 <= int(py) <= 32767):
        return False
    ensure_win32_dpi_awareness()
    _configure_win32_window_signatures()
    user32 = _windll().user32
    if not user32.IsWindowVisible(ctypes.c_void_p(hwnd)):
        return False
    target_hwnd = _resolve_child_hwnd_at_screen_point(int(hwnd), int(px), int(py))
    root_pid, tgt_pid = ctypes.c_ulong(0), ctypes.c_ulong(0)
    user32.GetWindowThreadProcessId(ctypes.c_void_p(hwnd), ctypes.byref(root_pid))
    user32.GetWindowThreadProcessId(ctypes.c_void_p(target_hwnd), ctypes.byref(tgt_pid))
    if root_pid.value == 0:
        return False
    if tgt_pid.value != root_pid.value:
        root_exe = _query_process_exe_name(int(root_pid.value)).lower()
        hosted = (
            _resolve_uwp_hosted_process(int(hwnd), int(root_pid.value))
            if root_exe in _UWP_HOST_EXES
            else None
        )
        if hosted is None or int(tgt_pid.value) != hosted[0]:
            return False
    lparam = ((int(py) & 0xFFFF) << 16) | (int(px) & 0xFFFF)
    ok = True
    if dy != 0:
        wparam_v = ((int(dy) * _WHEEL_DELTA) & 0xFFFF) << 16
        ok = ok and bool(
            user32.PostMessageW(ctypes.c_void_p(target_hwnd), _WM_MOUSEWHEEL, wparam_v, lparam)
        )
    if dx != 0:
        wparam_h = ((int(dx) * _WHEEL_DELTA) & 0xFFFF) << 16
        ok = ok and bool(
            user32.PostMessageW(ctypes.c_void_p(target_hwnd), _WM_MOUSEHWHEEL, wparam_h, lparam)
        )
    return ok


def _make_vk_input(vk: int, *, down: bool) -> _INPUT:
    scan = int(_windll().user32.MapVirtualKeyW(int(vk), 0)) & 0xFFFF
    flags = (0 if down else _KEYEVENTF_KEYUP) | (
        _KEYEVENTF_EXTENDEDKEY if vk in _EXTENDED_VKS else 0
    )
    inp = _INPUT(type=_INPUT_KEYBOARD)
    inp.union.ki = _KEYBDINPUT(
        wVk=int(vk) & 0xFFFF, wScan=scan, dwFlags=flags, time=0, dwExtraInfo=0
    )
    return inp


def win32_select_all() -> None:
    vk_a = ord("A")
    _send_inputs(
        [
            _make_vk_input(_VK_CONTROL, down=True),
            _make_vk_input(vk_a, down=True),
            _make_vk_input(vk_a, down=False),
            _make_vk_input(_VK_CONTROL, down=False),
        ]
    )


def win32_tap_backspace() -> None:
    _send_inputs([_make_vk_input(_VK_BACK, down=True), _make_vk_input(_VK_BACK, down=False)])


def _win32_focused_hwnd_for_foreground(
    *,
    expected_hwnd: int | None = None,
    expected_focus_hwnd: int | None = None,
    skip_uia: bool = False,
) -> tuple[int, int, int]:
    """Return `(fg_hwnd, fg_tid, focus_hwnd)` for the verified, writable, non-password focus."""
    ensure_win32_dpi_awareness()
    _configure_win32_window_signatures()
    user32 = _windll().user32

    fg_hwnd = int(user32.GetForegroundWindow() or 0)
    if not fg_hwnd or not user32.IsWindowVisible(ctypes.c_void_p(fg_hwnd)):
        raise RuntimeError("No visible foreground window for Win32 text input")
    if expected_hwnd is not None and expected_hwnd > 0 and fg_hwnd != int(expected_hwnd):
        raise RuntimeError("Foreground window does not match expected target for Win32 text input")
    fg_tid, fg_pid = _hwnd_tid_pid(user32, fg_hwnd)
    if not fg_tid or fg_pid == 0:
        raise RuntimeError("Unable to resolve foreground thread for Win32 text input")

    gui = _GUITHREADINFO(cbSize=ctypes.sizeof(_GUITHREADINFO))
    if not user32.GetGUIThreadInfo(fg_tid, ctypes.byref(gui)):
        raise RuntimeError("GetGUIThreadInfo failed for foreground window")
    focus_hwnd = int(gui.hwndFocus or 0)
    if not focus_hwnd:
        raise RuntimeError("No focused Win32 control for text input")
    if (
        expected_focus_hwnd is not None
        and expected_focus_hwnd > 0
        and focus_hwnd != int(expected_focus_hwnd)
    ):
        raise RuntimeError("Focused Win32 control changed before Win32 text input")

    _, focus_pid = _hwnd_tid_pid(user32, focus_hwnd)
    root_hwnd = int(user32.GetAncestor(ctypes.c_void_p(focus_hwnd), _GA_ROOT) or 0)
    if root_hwnd != fg_hwnd:
        raise RuntimeError("Focused Win32 control does not belong to foreground window")
    if focus_pid != fg_pid:
        fg_exe = _query_process_exe_name(fg_pid).lower()
        hosted = _resolve_uwp_hosted_process(fg_hwnd, fg_pid) if fg_exe in _UWP_HOST_EXES else None
        if hosted is None or focus_pid != hosted[0]:
            raise RuntimeError("Focused Win32 control process does not match foreground window")

    if _hwnd_class(user32, focus_hwnd, 64).lower() == "edit":
        edit_style = int(user32.GetWindowLongW(ctypes.c_void_p(focus_hwnd), _GWL_STYLE))
        if edit_style & _ES_PASSWORD:
            raise RuntimeError("Refused Win32 text input on password edit control")
        if edit_style & _ES_READONLY:
            raise RuntimeError("Refused Win32 text input on read-only edit control")

    if not skip_uia:
        from .win32_uia import check_win32_focused_text_target

        uia_ok, uia_reason = check_win32_focused_text_target(expected_hwnd=fg_hwnd)
        if not uia_ok:
            raise RuntimeError(uia_reason)
    return fg_hwnd, fg_tid, focus_hwnd


def win32_validate_text_input_target(
    *,
    expected_hwnd: int | None = None,
    expected_focus_hwnd: int | None = None,
    skip_uia: bool = False,
) -> tuple[int, int, int] | None:
    """Validate active Win32 keyboard focus before any destructive replace or typing."""
    if not win32_is_available():
        return None
    return _win32_focused_hwnd_for_foreground(
        expected_hwnd=expected_hwnd,
        expected_focus_hwnd=expected_focus_hwnd,
        skip_uia=skip_uia,
    )


def _win32_post_targeted_vk(focus_hwnd: int, vk: int) -> None:
    user32 = _windll().user32
    scan = int(user32.MapVirtualKeyW(int(vk), 0)) & 0xFF
    lp_down = 1 | (scan << 16)
    lp_up = lp_down | (1 << 30) | (1 << 31)
    if not user32.PostMessageW(ctypes.c_void_p(focus_hwnd), _WM_KEYDOWN, int(vk), lp_down):
        raise RuntimeError("PostMessageW(WM_KEYDOWN) failed for focused Win32 control")
    if not user32.PostMessageW(ctypes.c_void_p(focus_hwnd), _WM_KEYUP, int(vk), lp_up):
        raise RuntimeError("PostMessageW(WM_KEYUP) failed for focused Win32 control")


def _win32_post_text_wm_char(
    fg_hwnd: int,
    fg_tid: int,
    focus_hwnd: int,
    text: str,
    *,
    recheck: Callable[[], None] | None = None,
    on_tab_focus_change: Callable[[], None] | None = None,
) -> None:
    """Deliver UTF-8 text via targeted `WM_CHAR`/key messages with per-char focus checks."""
    user32 = _windll().user32

    def _assert_focus() -> None:
        if int(user32.GetForegroundWindow() or 0) != fg_hwnd:
            raise RuntimeError("Foreground window changed during Win32 text input")
        gui = _GUITHREADINFO(cbSize=ctypes.sizeof(_GUITHREADINFO))
        if (
            not user32.GetGUIThreadInfo(fg_tid, ctypes.byref(gui))
            or int(gui.hwndFocus or 0) != focus_hwnd
        ):
            raise RuntimeError("Focused Win32 control changed during Win32 text input")
        if recheck is not None:
            recheck()

    for idx, ch in enumerate(text):
        _assert_focus()
        if ch == "\r":
            continue
        if ch in ("\n", "\t"):
            time.sleep(0.025)
            _assert_focus()
            _win32_post_targeted_vk(focus_hwnd, _VK_RETURN if ch == "\n" else _VK_TAB)
            time.sleep(0.025 if ch == "\n" else 0.05)
            if ch == "\t" and idx + 1 < len(text):
                fg_hwnd, fg_tid, focus_hwnd = _win32_focused_hwnd_for_foreground(
                    expected_hwnd=fg_hwnd,
                    skip_uia=on_tab_focus_change is not None,
                )
                if on_tab_focus_change is not None:
                    on_tab_focus_change()
            continue
        raw = ch.encode("utf-16-le")
        for offset in range(0, len(raw), 2):
            if offset > 0:
                _assert_focus()
            unit = int.from_bytes(raw[offset : offset + 2], "little")
            if not user32.PostMessageW(ctypes.c_void_p(focus_hwnd), _WM_CHAR, unit, 1):
                raise RuntimeError("PostMessageW(WM_CHAR) failed for focused Win32 control")


def win32_type_text(
    text: str,
    *,
    expected_hwnd: int | None = None,
    expected_focus_hwnd: int | None = None,
    recheck: Callable[[], None] | None = None,
    on_tab_focus_change: Callable[[], None] | None = None,
    skip_initial_uia: bool = False,
) -> None:
    """Inject a UTF-8 string cleanly (targeted `WM_CHAR` on Win32 to bypass Chinese IME mangling)."""
    if not text:
        return
    if not win32_is_available():
        raise RuntimeError("Win32 text input unavailable on this platform")
    if expected_focus_hwnd is not None or skip_initial_uia:
        fg_hwnd, fg_tid, focus_hwnd = _win32_focused_hwnd_for_foreground(
            expected_hwnd=expected_hwnd,
            expected_focus_hwnd=expected_focus_hwnd,
            skip_uia=skip_initial_uia,
        )
    else:
        fg_hwnd, fg_tid, focus_hwnd = _win32_focused_hwnd_for_foreground(
            expected_hwnd=expected_hwnd
        )
    if on_tab_focus_change is not None:
        _win32_post_text_wm_char(
            fg_hwnd,
            fg_tid,
            focus_hwnd,
            text,
            recheck=recheck,
            on_tab_focus_change=on_tab_focus_change,
        )
    else:
        _win32_post_text_wm_char(fg_hwnd, fg_tid, focus_hwnd, text, recheck=recheck)


def resolve_win32_vk(key: str) -> int:
    raw = key.strip().lower()
    if raw in _VK_MAP:
        return _VK_MAP[raw]
    norm = normalize_key_name(raw)
    if norm in _VK_MAP:
        return _VK_MAP[norm]
    if len(norm) == 1 and norm.isascii():
        upper = norm.upper()
        if ("A" <= upper <= "Z") or ("0" <= upper <= "9"):
            return ord(upper)
        if win32_is_available():
            vk_scan = int(_windll().user32.VkKeyScanW(ord(norm)))
            if vk_scan != -1 and (vk_scan & 0xFF) != 0xFF:
                return vk_scan & 0xFF
    raise ValueError(f"Unsupported Windows hotkey token: {key!r}")


def normalize_windows_hotkey(
    canonical_keys: tuple[str, ...], *, label: str = ""
) -> tuple[str, ...]:
    """Safely normalize Windows hotkeys (paired symbolic labels + macOS-biased app shortcuts).

    - Rejects unsupported macOS-only symbols (e.g. `look_up_word` / `ctrl+cmd+d` which creates a
      new Windows virtual desktop), mismatched `(label, keys)` pairs, ambiguous unlabelled
      `cmd+r`, and any final `Win+L` (`cmd+l`) lock-screen shortcut.
    - Translates both old-gateway macOS symbolic bindings (`spotlight`+`cmd+space`,
      `screenshot_region`+`cmd+shift+4`, `show_desktop`+`f11`) and PR #9 Windows bindings.
    - Preserves native Windows combos (`Win+E`, `Win+D`, `Win+Shift+S`, `Win+.`) while remapping
      whitelisted macOS app shortcuts (`cmd+t/l/a/c/v/x/z/y/f/w/n/p/o/s/k/...`) to `ctrl+*`.
    """
    if not canonical_keys:
        return canonical_keys
    key_set = frozenset(canonical_keys)
    clean_label = (label or "").strip().lower()

    if clean_label in _WINDOWS_UNSUPPORTED_SYMBOLIC_LABELS:
        raise ValueError(f"Unsupported Windows symbolic hotkey: {clean_label!r}")
    if clean_label in {"lock", "lock_screen"}:
        raise ValueError("Refused Win+L lock-screen shortcut")
    if clean_label in _WINDOWS_SYMBOLIC_LABEL_MAP:
        accepted_sets, resolved = _WINDOWS_SYMBOLIC_LABEL_MAP[clean_label]
        if key_set not in accepted_sets:
            raise ValueError(
                f"Mismatched Windows symbolic hotkey {clean_label!r}: {canonical_keys!r}"
            )
        return resolved

    if key_set == frozenset({"ctrl", "cmd", "d"}):
        raise ValueError("Refused Ctrl+Win+D (creates new Windows virtual desktop)")

    if "cmd" not in key_set:
        return canonical_keys

    if key_set in _WINDOWS_PRESERVED_WIN_COMBOS:
        return canonical_keys
    if key_set == frozenset({"cmd", "space"}):
        return ("cmd", "s")
    if key_set == frozenset({"cmd", "tab"}):
        return ("alt", "tab")
    if key_set == frozenset({"cmd", "shift", "tab"}):
        return ("alt", "shift", "tab")
    if key_set == frozenset({"cmd", "r"}):
        raise ValueError("Ambiguous unlabelled Windows shortcut cmd+r (use ctrl+r or f5)")

    if "ctrl" not in key_set:
        non_mods = [k for k in canonical_keys if k not in {"cmd", "shift", "alt"}]
        if len(non_mods) == 1 and non_mods[0] in _MACOS_APP_CTRL_KEYS:
            return tuple("ctrl" if k == "cmd" else k for k in canonical_keys)

    return canonical_keys


def win32_send_hotkey(canonical_keys: tuple[str, ...]) -> str:
    vks = [resolve_win32_vk(k) for k in canonical_keys]
    if not vks:
        raise ValueError("Empty hotkey sequence")
    mods = vks[:-1]
    primary = vks[-1]
    pressed_mods: list[int] = []
    try:
        for mod_vk in mods:
            _send_inputs([_make_vk_input(mod_vk, down=True)])
            pressed_mods.append(mod_vk)
        _send_inputs([_make_vk_input(primary, down=True), _make_vk_input(primary, down=False)])
    finally:
        for mod_vk in reversed(pressed_mods):
            with contextlib.suppress(Exception):
                _send_inputs([_make_vk_input(mod_vk, down=False)])
    return "+".join(canonical_keys)


def _lookup_app_paths_registry(exe_name: str) -> str | None:
    if sys.platform != "win32":
        return None
    try:
        import winreg
    except Exception:
        return None
    subkey = f"Software\\Microsoft\\Windows\\CurrentVersion\\App Paths\\{exe_name}"
    for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
        try:
            with winreg.OpenKey(hive, subkey) as key:
                val, _ = winreg.QueryValueEx(key, "")
                if isinstance(val, str):
                    cleaned = val.strip().strip('"')
                    if cleaned and os.path.isfile(cleaned):
                        return cleaned
        except OSError:
            continue
    return None


def _iter_start_menu_shortcuts() -> list[tuple[str, str]]:
    roots: list[str] = []
    for env_key in ("APPDATA", "ProgramData"):
        base = os.environ.get(env_key, "").strip()
        if base:
            candidate = os.path.join(base, "Microsoft", "Windows", "Start Menu", "Programs")
            if os.path.isdir(candidate):
                roots.append(candidate)
    shortcuts: list[tuple[str, str]] = []
    for root in roots:
        for dirpath, _dirnames, filenames in os.walk(root):
            for fname in filenames:
                if fname.lower().endswith(".lnk"):
                    stem = fname[:-4].strip()
                    if stem:
                        shortcuts.append((stem, os.path.join(dirpath, fname)))
    return shortcuts


def _resolve_windows_default_browser_exe() -> str | None:
    """Look up the user's configured default HTTPS browser executable from HKCU UserChoice."""
    if sys.platform != "win32":
        return None
    try:
        import winreg
    except Exception:
        return None
    prog_id = ""
    try:
        key_path = r"Software\Microsoft\Windows\Shell\Associations\UrlAssociations\https\UserChoice"
        with winreg.OpenKey(winreg.HKEY_CURRENT_USER, key_path) as key:
            val, _ = winreg.QueryValueEx(key, "ProgId")
            if isinstance(val, str):
                prog_id = val.strip()
    except OSError:
        return None
    if not prog_id:
        return None
    low = prog_id.lower()
    for needle, exe in (
        ("chrome", "chrome.exe"),
        ("edge", "msedge.exe"),
        ("firefox", "firefox.exe"),
        ("brave", "brave.exe"),
    ):
        if needle in low:
            return _resolve_candidate_executable(exe)
    return None


def _resolve_candidate_executable(candidate: str) -> str | None:
    if candidate == "__default_browser__":
        return _resolve_windows_default_browser_exe()
    if candidate.endswith(":"):
        return candidate
    found = shutil.which(candidate)
    if found:
        return found
    exe_name = candidate if candidate.lower().endswith(".exe") else f"{candidate}.exe"
    found_exe = shutil.which(exe_name)
    if found_exe:
        return found_exe
    reg_hit = _lookup_app_paths_registry(exe_name)
    if reg_hit:
        return reg_hit
    sys_root = os.environ.get("SYSTEMROOT", r"C:\Windows")
    for sub in ("System32", ""):
        p = os.path.join(sys_root, sub, exe_name) if sub else os.path.join(sys_root, exe_name)
        if os.path.isfile(p):
            return p
    return None


def resolve_windows_open_target(raw_target: str) -> str | None:
    """Resolve an `open_app` target (URL, executable, alias, or Start Menu shortcut) on Windows."""
    cleaned = (raw_target or "").strip()
    if not cleaned or cleaned.startswith("-"):
        return None
    low = cleaned.lower()
    if low.startswith(("http://", "https://")) or low == "ms-settings:":
        return cleaned

    query = cleaned[:-4].strip() if low.endswith((".app", ".exe")) else cleaned
    if not query:
        return None
    q_low = query.casefold()

    if os.path.isfile(cleaned):
        return cleaned

    alias_candidates = _WINDOWS_APP_ALIASES.get(q_low)
    if alias_candidates:
        for cand in alias_candidates:
            resolved = _resolve_candidate_executable(cand)
            if resolved:
                return resolved

    direct = _resolve_candidate_executable(query)
    if direct:
        return direct

    shortcuts = _iter_start_menu_shortcuts()
    alias_stems = _WINDOWS_SHORTCUT_ALIASES.get(q_low, (q_low,))
    for want in alias_stems:
        w_low = want.casefold()
        for stem, full_lnk in shortcuts:
            if stem.casefold() == w_low:
                return full_lnk

    query_tokens = [tok.casefold() for tok in _APP_TOKEN_RE.findall(query)]
    if query_tokens:
        token_matches: list[str] = []
        n_q = len(query_tokens)
        for stem, full_lnk in shortcuts:
            stem_tokens = [tok.casefold() for tok in _APP_TOKEN_RE.findall(stem)]
            if (n_q == 1 and query_tokens[0] in stem_tokens) or (
                n_q > 1
                and n_q <= len(stem_tokens)
                and any(
                    stem_tokens[i : i + n_q] == query_tokens
                    for i in range(len(stem_tokens) - n_q + 1)
                )
            ):
                token_matches.append(full_lnk)
        if len(token_matches) == 1:
            return token_matches[0]
    return None


_SHELL_IGNORE_CLASSES: frozenset[str] = frozenset(
    {"progman", "workerw", "shell_traywnd", "shell_secondarytraywnd"}
)
_SHELL_IGNORE_TITLES: frozenset[str] = frozenset(
    {
        "program manager",
        "windows input experience",
        "windows 输入体验",
        "microsoft text input application",
        "mysky hud",
        "mysky visual overlay",
        "mysky trace",
        "nvidia geforce overlay",
    }
)
_SHELL_IGNORE_EXES: frozenset[str] = frozenset(
    {
        "textinputhost.exe",
        "metasequoiaimeserver.exe",
        "nvidia overlay.exe",
    }
)


def _list_visible_titled_windows() -> dict[int, tuple[str, str]]:
    """Return {hwnd: (title_lower, exe_name_lower)} for visible top-level non-shell windows."""
    if not win32_is_available():
        return {}
    _configure_win32_window_signatures()
    user32 = _windll().user32
    out: dict[int, tuple[str, str]] = {}
    enum_proc_t = _CTYPES_ANY.WINFUNCTYPE(ctypes.c_int, ctypes.c_void_p, ctypes.c_ssize_t)

    def _cb(hwnd: Any, _lp: int) -> int:
        try:
            if not hwnd or not user32.IsWindowVisible(ctypes.c_void_p(hwnd)):
                return 1
            hwnd_int = int(hwnd)
            if _hwnd_class(user32, hwnd_int, 128).lower() in _SHELL_IGNORE_CLASSES:
                return 1
            title_low = _hwnd_title(user32, hwnd_int).lower()
            if not title_low or title_low in _SHELL_IGNORE_TITLES:
                return 1
            _, pid_int = _hwnd_tid_pid(user32, hwnd_int)
            exe_name = _query_process_exe_name(pid_int) if pid_int > 0 else ""
            if exe_name.lower() in _SHELL_IGNORE_EXES:
                return 1
            if exe_name.lower() in _UWP_HOST_EXES:
                hosted = _resolve_uwp_hosted_process(hwnd_int, pid_int)
                if hosted is not None:
                    exe_name = hosted[1]
            out[hwnd_int] = (title_low, exe_name.lower())
        except Exception:
            pass
        return 1

    with contextlib.suppress(Exception):
        user32.EnumWindows(enum_proc_t(_cb), 0)
    return out


def _force_foreground_hwnd(hwnd: int) -> bool:
    """Activate `hwnd` reliably across Windows foreground lock timeouts."""
    if not win32_is_available() or not hwnd:
        return False
    _configure_win32_window_signatures()
    user32 = _windll().user32
    kernel32 = _windll().kernel32
    try:
        h = ctypes.c_void_p(hwnd)
        if user32.IsIconic(h):
            user32.ShowWindow(h, 9)  # SW_RESTORE
        fg = user32.GetForegroundWindow()
        if fg and int(fg) == int(hwnd):
            return True
        fg_tid = int(user32.GetWindowThreadProcessId(ctypes.c_void_p(fg), None)) if fg else 0
        tgt_tid = int(user32.GetWindowThreadProcessId(h, None))
        cur_tid = int(kernel32.GetCurrentThreadId())
        attached_fg = bool(
            fg_tid and fg_tid != cur_tid and user32.AttachThreadInput(cur_tid, fg_tid, 1)
        )
        attached_tgt = bool(
            tgt_tid and tgt_tid != cur_tid and user32.AttachThreadInput(cur_tid, tgt_tid, 1)
        )
        try:
            user32.BringWindowToTop(h)
            user32.SetForegroundWindow(h)
        finally:
            if attached_tgt:
                user32.AttachThreadInput(cur_tid, tgt_tid, 0)
            if attached_fg:
                user32.AttachThreadInput(cur_tid, fg_tid, 0)
        return int(user32.GetForegroundWindow() or 0) == int(hwnd)
    except Exception:
        return False


_STEM_KEYWORDS: dict[str, tuple[str, ...]] = {
    "calc": ("calc", "calculator", "calculatorapp", "计算器"),
    "notepad": ("notepad", "记事本"),
    "explorer": ("explorer", "文件资源管理器", "file explorer"),
    "msedge": ("msedge", "edge"),
    "wt": ("windowsterminal", "terminal", "powershell", "cmd"),
    "code": ("code", "visual studio code"),
    "wechat": ("wechat", "weixin", "微信"),
    "weixin": ("wechat", "weixin", "微信"),
    "feishu": ("feishu", "飞书"),
}


def _target_stem_keywords(target: str) -> tuple[str, ...]:
    stem = os.path.splitext(os.path.basename(target))[0].strip().lower()
    return _STEM_KEYWORDS.get(stem, (stem,) if stem else ())


def win32_open_target(target: str, *, wait_focus_s: float = 1.8) -> None:
    startfile = getattr(os, "startfile", None)
    if not callable(startfile):
        raise RuntimeError("os.startfile is unavailable on this platform")
    low_t = target.strip().lower()
    is_uri = low_t.startswith(("http://", "https://")) or low_t == "ms-settings:"
    can_focus = (not is_uri) and win32_is_available() and wait_focus_s > 0.0
    before = _list_visible_titled_windows() if can_focus else {}
    startfile(target)
    if not can_focus:
        return
    keywords = _target_stem_keywords(target)
    deadline = time.monotonic() + wait_focus_s
    fallback_after = time.monotonic() + min(0.65, wait_focus_s * 0.5)
    while time.monotonic() < deadline:
        time.sleep(0.06)
        after = _list_visible_titled_windows()
        for hwnd, (title_low, exe_low) in after.items():
            if (
                hwnd not in before
                and (not keywords or any(k in title_low or k in exe_low for k in keywords))
                and _force_foreground_hwnd(hwnd)
            ):
                return
        # Single-instance apps may reuse an existing window without spawning a new hwnd
        if keywords and time.monotonic() >= fallback_after:
            for hwnd, (title_low, exe_low) in after.items():
                if any(k in title_low or k in exe_low for k in keywords) and _force_foreground_hwnd(
                    hwnd
                ):
                    return
