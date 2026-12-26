"""Zero-dependency Windows UI Automation direct control activation (independent green cursor).

Uses Windows native `ole32.dll` / `oleaut32.dll` / `UIAutomationCore.dll` COM bindings via
`ctypes` (zero extra third-party packages) to resolve and activate verified foreground UI
controls at physical screen coordinates `(x_px, y_px)` without ever calling `SetCursorPos`
or moving the Windows physical pointer.

Security and stability invariants (aligned with `macos_ax.py`):
- Never moves, warps, or injects events into the physical Windows mouse cursor.
- Strict foreground window binding: verifies that the resolved UIA element belongs to the
  verified foreground window (`expected_hwnd`, or a same-PID popup/dropdown owned by
  `expected_hwnd`); fails closed when occluded by another application or mismatched window.
  Only falls back to `ElementFromHandle(expected_hwnd)` hit-testing when `ElementFromPoint`
  hits one of MySky's own excluded overlay PIDs.
- Zero credential leakage: never reads `ValuePattern.CurrentValue`; checks `IsPassword` on
  the target element and every ancestor (failing closed as `secure_field` on `IsPassword=True`
  or COM read errors on editable text inputs).
- Protected window / dialog enforcement: checks every enclosing `Window`/`Pane`/`Menu`
  container's `CurrentName` against `is_protected_title` and fails closed on errors, cycles,
  or missing root boundaries.
- Bounded COM IPC timeouts via `IUIAutomation2` (`ConnectionTimeout` & `TransactionTimeout`)
  and deterministic COM `Release()` cleanup for every acquired interface pointer.
"""

from __future__ import annotations

import contextlib
import ctypes
import math
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, Protocol

from .base import DispatchAborted
from .win32_backend import ensure_win32_dpi_awareness, win32_is_available

_CTYPES_ANY: Any = ctypes

_COINIT_MULTITHREADED = 0x0
_CLSCTX_INPROC_SERVER = 0x1
_S_OK = 0
_S_FALSE = 1
_RPC_E_CHANGED_MODE = -2147417850  # 0x80010106

_GA_ROOT = 2
_GW_OWNER = 4

# Official Microsoft UIAutomationClient.h pattern IDs
_UIA_INVOKE_PATTERN_ID = 10000
_UIA_EXPAND_COLLAPSE_PATTERN_ID = 10005
_UIA_SELECTION_ITEM_PATTERN_ID = 10010
_UIA_TOGGLE_PATTERN_ID = 10015
_UIA_LEGACY_IACCESSIBLE_PATTERN_ID = 10018

# ExpandCollapseState enum values
_EXPAND_STATE_COLLAPSED = 0
_EXPAND_STATE_EXPANDED = 1
_EXPAND_STATE_PARTIALLY_EXPANDED = 2
_EXPAND_STATE_LEAF_NODE = 3

# Official Microsoft UIAutomationClient.h ControlType IDs
UIA_BUTTON = 50000
UIA_CHECKBOX = 50002
UIA_COMBOBOX = 50003
UIA_EDIT = 50004
UIA_HYPERLINK = 50005
UIA_IMAGE = 50006
UIA_LIST_ITEM = 50007
UIA_MENU = 50009
UIA_MENU_BAR = 50010
UIA_MENU_ITEM = 50011
UIA_RADIO_BUTTON = 50013
UIA_SCROLL_BAR = 50014
UIA_STATUS_BAR = 50017
UIA_TAB_ITEM = 50019
UIA_TEXT = 50020
UIA_TOOL_BAR = 50021
UIA_TREE_ITEM = 50024
UIA_CUSTOM = 50025
UIA_GROUP = 50026
UIA_DATA_ITEM = 50029
UIA_DOCUMENT = 50030
UIA_SPLIT_BUTTON = 50031
UIA_WINDOW = 50032
UIA_PANE = 50033
UIA_HEADER_ITEM = 50035
UIA_TITLE_BAR = 50037
UIA_SEPARATOR = 50038

_CONTROL_TYPE_NAMES: dict[int, str] = {
    UIA_BUTTON: "Button",
    UIA_CHECKBOX: "CheckBox",
    UIA_COMBOBOX: "ComboBox",
    UIA_EDIT: "Edit",
    UIA_HYPERLINK: "Hyperlink",
    UIA_IMAGE: "Image",
    UIA_LIST_ITEM: "ListItem",
    UIA_MENU: "Menu",
    UIA_MENU_BAR: "MenuBar",
    UIA_MENU_ITEM: "MenuItem",
    UIA_RADIO_BUTTON: "RadioButton",
    UIA_SCROLL_BAR: "ScrollBar",
    UIA_STATUS_BAR: "StatusBar",
    UIA_TAB_ITEM: "TabItem",
    UIA_TEXT: "Text",
    UIA_TOOL_BAR: "ToolBar",
    UIA_TREE_ITEM: "TreeItem",
    UIA_CUSTOM: "Custom",
    UIA_GROUP: "Group",
    UIA_DATA_ITEM: "DataItem",
    UIA_DOCUMENT: "Document",
    UIA_SPLIT_BUTTON: "SplitButton",
    UIA_WINDOW: "Window",
    UIA_PANE: "Pane",
    UIA_HEADER_ITEM: "HeaderItem",
    UIA_TITLE_BAR: "TitleBar",
    UIA_SEPARATOR: "Separator",
}

_DIRECT_ACTIVATABLE_TYPES: frozenset[int] = frozenset(
    {
        UIA_BUTTON,
        UIA_CHECKBOX,
        UIA_COMBOBOX,
        UIA_EDIT,
        UIA_HYPERLINK,
        UIA_LIST_ITEM,
        UIA_MENU_ITEM,
        UIA_RADIO_BUTTON,
        UIA_TAB_ITEM,
        UIA_TREE_ITEM,
        UIA_DATA_ITEM,
        UIA_SPLIT_BUTTON,
        UIA_HEADER_ITEM,
    }
)

_TEXT_INPUT_TYPES: frozenset[int] = frozenset({UIA_EDIT, UIA_COMBOBOX, UIA_DOCUMENT})
_FOCUS_ONLY_INPUT_TYPES: frozenset[int] = frozenset({UIA_EDIT, UIA_COMBOBOX})
_EDITOR_DOCUMENT_CLASSES: frozenset[str] = frozenset(
    {"richeditd2dpt", "edit", "richedit20w", "richedit50w", "scintilla"}
)
_WINDOW_CONTAINER_TYPES: frozenset[int] = frozenset({UIA_WINDOW, UIA_PANE, UIA_MENU})
_FORBIDDEN_ACTIVATE_TYPES: frozenset[int] = frozenset(
    {
        UIA_WINDOW,
        UIA_PANE,
        UIA_SCROLL_BAR,
        UIA_TOOL_BAR,
        UIA_MENU_BAR,
        UIA_STATUS_BAR,
        UIA_TITLE_BAR,
        UIA_SEPARATOR,
    }
)
_TOGGLE_PREFERRED_TYPES: frozenset[int] = frozenset({UIA_CHECKBOX})
_SELECT_PREFERRED_TYPES: frozenset[int] = frozenset(
    {UIA_TAB_ITEM, UIA_RADIO_BUTTON, UIA_LIST_ITEM, UIA_TREE_ITEM, UIA_DATA_ITEM}
)
_EXPAND_PREFERRED_TYPES: frozenset[int] = frozenset({UIA_COMBOBOX})
_IGNORED_DEFAULT_ACTIONS: frozenset[str] = frozenset({"", "none", "null"})

_MAX_ACTIVATE_ANCESTOR_DEPTH = 6
_MAX_WINDOW_WALK_DEPTH = 48
_MAX_SUBTREE_HIT_DEPTH = 14
_MAX_SUBTREE_HIT_VISITED = 256
_MIN_VISIBLE_EXTENT_PX = 4.0
_HIT_POINT_SLACK_PX = 4.0
_MAX_FALLBACK_AREA_RATIO = 0.65
_MAX_SEMANTIC_AREA_RATIO = 0.90
_UIA_INIT_BUDGET_S = 0.45
_UIA_INIT_POLL_S = 0.05
_HYDRATED_PID_TTL_S = 300.0
_HYDRATED_PIDS_LOCK = threading.Lock()
_HYDRATED_PIDS: dict[int, float] = {}


def _control_type_label(control_type: int) -> str:
    return _CONTROL_TYPE_NAMES.get(control_type, f"ControlType({control_type})")


def _is_pid_hydrated(pid: int, now: float) -> bool:
    if pid <= 0:
        return False
    with _HYDRATED_PIDS_LOCK:
        ts = _HYDRATED_PIDS.get(pid)
        if ts is None:
            return False
        if now - ts > _HYDRATED_PID_TTL_S:
            _HYDRATED_PIDS.pop(pid, None)
            return False
        return True


def _mark_pid_hydrated(pid: int, now: float) -> None:
    if pid <= 0:
        return
    with _HYDRATED_PIDS_LOCK:
        if len(_HYDRATED_PIDS) > 128:
            cutoff = now - _HYDRATED_PID_TTL_S
            stale = [k for k, v in _HYDRATED_PIDS.items() if v < cutoff]
            for k in stale:
                _HYDRATED_PIDS.pop(k, None)
        _HYDRATED_PIDS[pid] = now


def _clear_uia_hydration_cache() -> None:
    with _HYDRATED_PIDS_LOCK:
        _HYDRATED_PIDS.clear()


@dataclass(frozen=True)
class UIABoolStatus:
    value: bool | None = None
    failed: bool = False


@dataclass(frozen=True)
class UIAStrStatus:
    value: str = ""
    failed: bool = False


@dataclass(frozen=True)
class UIAElementAttrStatus:
    value: Any | None = None
    failed: bool = False


@dataclass(frozen=True)
class Win32UIAActivationResult:
    """Structured outcome of a single Windows UIA independent activation attempt."""

    ok: bool
    reason_code: str = "ok"
    detail: str = "ok"
    control_type: str = ""
    pattern_used: str = ""
    hresult: int = 0


class Win32UIAProvider(Protocol):
    """Minimal UIA COM abstraction enabling deterministic cross-platform unit testing."""

    def is_available(self) -> bool: ...

    def element_from_point(self, x_px: int, y_px: int) -> tuple[int, Any | None]: ...

    def element_from_handle(self, hwnd: int) -> tuple[int, Any | None]: ...

    def parent_status(self, element: Any) -> UIAElementAttrStatus: ...

    def first_child(self, element: Any) -> Any | None: ...

    def next_sibling(self, element: Any) -> Any | None: ...

    def is_same(self, a: Any, b: Any) -> bool: ...

    def control_type(self, element: Any) -> int | None: ...

    def process_id(self, element: Any) -> int | None: ...

    def native_window_handle(self, element: Any) -> int: ...

    def root_window_handle(self, hwnd: int) -> int: ...

    def owner_window_handle(self, hwnd: int) -> int: ...

    def name_status(self, element: Any) -> UIAStrStatus: ...

    def class_name(self, element: Any) -> str: ...

    def aria_role(self, element: Any) -> str: ...

    def is_enabled_status(self, element: Any) -> UIABoolStatus: ...

    def is_password_status(self, element: Any) -> UIABoolStatus: ...

    def is_keyboard_focusable(self, element: Any) -> bool: ...

    def is_offscreen(self, element: Any) -> bool: ...

    def bounding_rect(self, element: Any) -> tuple[float, float, float, float] | None: ...

    def available_patterns(self, element: Any) -> tuple[str, ...]: ...

    def invoke_pattern(self, element: Any, pattern: str) -> int: ...

    def release(self, element: Any) -> None: ...


class _GUID(ctypes.Structure):
    _fields_ = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


class _POINT(ctypes.Structure):
    _fields_ = [("x", ctypes.c_long), ("y", ctypes.c_long)]


class _RECT(ctypes.Structure):
    _fields_ = [
        ("left", ctypes.c_long),
        ("top", ctypes.c_long),
        ("right", ctypes.c_long),
        ("bottom", ctypes.c_long),
    ]


def _parse_guid(raw: str) -> _GUID:
    parts = raw.strip("{}").split("-")
    d4 = bytes.fromhex(parts[3] + parts[4])
    return _GUID(
        int(parts[0], 16),
        int(parts[1], 16),
        int(parts[2], 16),
        (ctypes.c_ubyte * 8)(*d4),
    )


_CLSID_CUI_AUTOMATION8 = _parse_guid("{E22AD333-B25F-460C-83D0-0581107395C9}")
_CLSID_CUI_AUTOMATION = _parse_guid("{FF48DBA4-60EF-4201-AA87-54103EEF594E}")
_IID_IUI_AUTOMATION2 = _parse_guid("{34723AFF-0C9D-49D0-9896-7AB52DF8CD8A}")
_IID_IUI_AUTOMATION = _parse_guid("{30CBE57D-D9D0-452A-AB13-7AC5AC4825EE}")
_IID_INVOKE_PATTERN = _parse_guid("{FB377FBE-8EA6-46D5-9C73-6499642D3059}")
_IID_EXPAND_COLLAPSE_PATTERN = _parse_guid("{619BE086-1F4E-4EE4-BAFA-210128738730}")
_IID_SELECTION_ITEM_PATTERN = _parse_guid("{A8EFA66A-0FDA-421A-9194-38021F3578EA}")
_IID_TOGGLE_PATTERN = _parse_guid("{94CF8058-9B8D-4AB9-8BFD-4CD0A33C8C70}")
_IID_LEGACY_IACCESSIBLE_PATTERN = _parse_guid("{828055AD-355B-4435-86D5-3B51C14A9B1B}")


def _com_method(ptr: int, slot: int, restype: Any, *argtypes: Any) -> Any:
    winfunct = getattr(_CTYPES_ANY, "WINFUNCTYPE", None)
    if winfunct is None:
        raise RuntimeError("Windows COM WINFUNCTYPE unavailable")
    vtbl = ctypes.cast(ctypes.c_void_p(ptr), ctypes.POINTER(ctypes.c_void_p))[0]
    fn_addr = ctypes.cast(ctypes.c_void_p(vtbl), ctypes.POINTER(ctypes.c_void_p))[slot]
    return winfunct(restype, ctypes.c_void_p, *argtypes)(fn_addr)


def _com_release(ptr: int | None) -> None:
    if not ptr:
        return
    with contextlib.suppress(Exception):
        _com_method(ptr, 2, ctypes.c_ulong)(ctypes.c_void_p(ptr))


class _Win32CTypesUIAProvider:
    """Thread-scoped zero-dependency `ctypes` COM provider for Windows UI Automation."""

    def __init__(self, *, connection_timeout_ms: int = 250, transaction_timeout_ms: int = 400):
        self._conn_timeout_ms = max(50, min(2000, int(connection_timeout_ms)))
        self._tx_timeout_ms = max(50, min(2000, int(transaction_timeout_ms)))
        self._ole32: Any | None = None
        self._oleaut32: Any | None = None
        self._user32: Any | None = None
        self._co_initialized = False
        self._uia_ptr: int = 0
        self._walker_ptr: int = 0
        self._init_com()

    def _init_com(self) -> None:
        if sys.platform != "win32" or not win32_is_available():
            return
        windll = getattr(_CTYPES_ANY, "windll", None)
        if windll is None:
            return
        ensure_win32_dpi_awareness()
        try:
            ole32 = windll.ole32
            oleaut32 = windll.oleaut32
            user32 = windll.user32
        except Exception:
            return
        ole32.CoInitializeEx.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        ole32.CoInitializeEx.restype = ctypes.c_long
        ole32.CoUninitialize.argtypes = []
        ole32.CoUninitialize.restype = None
        ole32.CoCreateInstance.argtypes = [
            ctypes.POINTER(_GUID),
            ctypes.c_void_p,
            ctypes.c_uint32,
            ctypes.POINTER(_GUID),
            ctypes.POINTER(ctypes.c_void_p),
        ]
        ole32.CoCreateInstance.restype = ctypes.c_long
        oleaut32.SysFreeString.argtypes = [ctypes.c_void_p]
        oleaut32.SysFreeString.restype = None
        user32.GetAncestor.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        user32.GetAncestor.restype = ctypes.c_void_p
        user32.GetWindow.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        user32.GetWindow.restype = ctypes.c_void_p

        hr_init = int(ole32.CoInitializeEx(None, _COINIT_MULTITHREADED))
        if hr_init in (_S_OK, _S_FALSE):
            self._co_initialized = True
        elif hr_init != _RPC_E_CHANGED_MODE:
            return

        self._ole32 = ole32
        self._oleaut32 = oleaut32
        self._user32 = user32

        uia_out = ctypes.c_void_p()
        hr = int(
            ole32.CoCreateInstance(
                ctypes.byref(_CLSID_CUI_AUTOMATION8),
                None,
                _CLSCTX_INPROC_SERVER,
                ctypes.byref(_IID_IUI_AUTOMATION2),
                ctypes.byref(uia_out),
            )
        )
        is_uia2 = hr >= 0 and bool(uia_out.value)
        if not is_uia2:
            uia_out = ctypes.c_void_p()
            hr = int(
                ole32.CoCreateInstance(
                    ctypes.byref(_CLSID_CUI_AUTOMATION),
                    None,
                    _CLSCTX_INPROC_SERVER,
                    ctypes.byref(_IID_IUI_AUTOMATION),
                    ctypes.byref(uia_out),
                )
            )
            if hr < 0 or not uia_out.value:
                self.close()
                return
        self._uia_ptr = int(uia_out.value or 0)
        if is_uia2 and self._uia_ptr:
            with contextlib.suppress(Exception):
                # Disable AutoSetFocus so UIA invokes immediately (< 1ms) instead of stalling
                # ~2000ms trying SetForegroundWindow on cross-process targets.
                _com_method(self._uia_ptr, 59, ctypes.c_long, ctypes.c_int)(
                    ctypes.c_void_p(self._uia_ptr), 0
                )
                _com_method(self._uia_ptr, 61, ctypes.c_long, ctypes.c_uint32)(
                    ctypes.c_void_p(self._uia_ptr), self._conn_timeout_ms
                )
                _com_method(self._uia_ptr, 63, ctypes.c_long, ctypes.c_uint32)(
                    ctypes.c_void_p(self._uia_ptr), self._tx_timeout_ms
                )
        walker_out = ctypes.c_void_p()
        hr_w = int(
            _com_method(self._uia_ptr, 14, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
                ctypes.c_void_p(self._uia_ptr), ctypes.byref(walker_out)
            )
        )
        if hr_w >= 0 and walker_out.value:
            self._walker_ptr = int(walker_out.value)

    def close(self) -> None:
        if self._walker_ptr:
            _com_release(self._walker_ptr)
            self._walker_ptr = 0
        if self._uia_ptr:
            _com_release(self._uia_ptr)
            self._uia_ptr = 0
        if self._co_initialized and self._ole32 is not None:
            with contextlib.suppress(Exception):
                self._ole32.CoUninitialize()
            self._co_initialized = False

    def __enter__(self) -> _Win32CTypesUIAProvider:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def is_available(self) -> bool:
        return bool(self._uia_ptr and self._walker_ptr)

    def _consume_bstr(self, bstr_ptr: ctypes.c_void_p) -> str:
        val = int(bstr_ptr.value or 0)
        if not val:
            return ""
        try:
            return ctypes.wstring_at(val)
        finally:
            if self._oleaut32 is not None:
                with contextlib.suppress(Exception):
                    self._oleaut32.SysFreeString(ctypes.c_void_p(val))

    def element_from_point(self, x_px: int, y_px: int) -> tuple[int, Any | None]:
        if not self._uia_ptr:
            return (-1, None)
        out = ctypes.c_void_p()
        hr = int(
            _com_method(self._uia_ptr, 7, ctypes.c_long, _POINT, ctypes.POINTER(ctypes.c_void_p))(
                ctypes.c_void_p(self._uia_ptr), _POINT(int(x_px), int(y_px)), ctypes.byref(out)
            )
        )
        if hr < 0 or not out.value:
            return (hr, None)
        return (hr, int(out.value))

    def element_from_handle(self, hwnd: int) -> tuple[int, Any | None]:
        if not self._uia_ptr or hwnd <= 0:
            return (-1, None)
        out = ctypes.c_void_p()
        hr = int(
            _com_method(
                self._uia_ptr, 6, ctypes.c_long, ctypes.c_void_p, ctypes.POINTER(ctypes.c_void_p)
            )(ctypes.c_void_p(self._uia_ptr), ctypes.c_void_p(int(hwnd)), ctypes.byref(out))
        )
        if hr < 0 or not out.value:
            return (hr, None)
        return (hr, int(out.value))

    def focused_element(self) -> tuple[int, Any | None]:
        if not self._uia_ptr:
            return (-1, None)
        out = ctypes.c_void_p()
        hr = int(
            _com_method(self._uia_ptr, 8, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
                ctypes.c_void_p(self._uia_ptr), ctypes.byref(out)
            )
        )
        if hr < 0 or not out.value:
            return (hr, None)
        return (hr, int(out.value))

    def parent_status(self, element: Any) -> UIAElementAttrStatus:
        if not self._walker_ptr or not element:
            return UIAElementAttrStatus(value=None, failed=True)
        out = ctypes.c_void_p()
        hr = int(
            _com_method(
                self._walker_ptr,
                3,
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )(ctypes.c_void_p(self._walker_ptr), ctypes.c_void_p(int(element)), ctypes.byref(out))
        )
        if hr < 0:
            return UIAElementAttrStatus(value=None, failed=True)
        return UIAElementAttrStatus(value=int(out.value) if out.value else None, failed=False)

    def first_child(self, element: Any) -> Any | None:
        if not self._walker_ptr or not element:
            return None
        out = ctypes.c_void_p()
        hr = int(
            _com_method(
                self._walker_ptr,
                4,
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )(ctypes.c_void_p(self._walker_ptr), ctypes.c_void_p(int(element)), ctypes.byref(out))
        )
        return int(out.value) if (hr >= 0 and out.value) else None

    def next_sibling(self, element: Any) -> Any | None:
        if not self._walker_ptr or not element:
            return None
        out = ctypes.c_void_p()
        hr = int(
            _com_method(
                self._walker_ptr,
                6,
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            )(ctypes.c_void_p(self._walker_ptr), ctypes.c_void_p(int(element)), ctypes.byref(out))
        )
        return int(out.value) if (hr >= 0 and out.value) else None

    def is_same(self, a: Any, b: Any) -> bool:
        if a == b:
            return True
        if not self._uia_ptr or not a or not b:
            return False
        same = ctypes.c_int(0)
        hr = int(
            _com_method(
                self._uia_ptr,
                3,
                ctypes.c_long,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_int),
            )(
                ctypes.c_void_p(self._uia_ptr),
                ctypes.c_void_p(int(a)),
                ctypes.c_void_p(int(b)),
                ctypes.byref(same),
            )
        )
        return hr >= 0 and bool(same.value)

    def control_type(self, element: Any) -> int | None:
        if not element:
            return None
        val = ctypes.c_int(0)
        hr = int(
            _com_method(int(element), 21, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(
                ctypes.c_void_p(int(element)), ctypes.byref(val)
            )
        )
        return int(val.value) if hr >= 0 else None

    def process_id(self, element: Any) -> int | None:
        if not element:
            return None
        val = ctypes.c_int(0)
        hr = int(
            _com_method(int(element), 20, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(
                ctypes.c_void_p(int(element)), ctypes.byref(val)
            )
        )
        return int(val.value) if hr >= 0 else None

    def native_window_handle(self, element: Any) -> int:
        if not element:
            return 0
        val = ctypes.c_void_p(0)
        hr = int(
            _com_method(int(element), 36, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
                ctypes.c_void_p(int(element)), ctypes.byref(val)
            )
        )
        return int(val.value or 0) if hr >= 0 else 0

    def root_window_handle(self, hwnd: int) -> int:
        if not hwnd or self._user32 is None:
            return 0
        root = self._user32.GetAncestor(ctypes.c_void_p(int(hwnd)), _GA_ROOT)
        return int(root or hwnd)

    def owner_window_handle(self, hwnd: int) -> int:
        if not hwnd or self._user32 is None:
            return 0
        owner = self._user32.GetWindow(ctypes.c_void_p(int(hwnd)), _GW_OWNER)
        return int(owner or 0)

    def name_status(self, element: Any) -> UIAStrStatus:
        if not element:
            return UIAStrStatus(failed=True)
        out = ctypes.c_void_p(0)
        hr = int(
            _com_method(int(element), 23, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
                ctypes.c_void_p(int(element)), ctypes.byref(out)
            )
        )
        if hr < 0:
            return UIAStrStatus(failed=True)
        return UIAStrStatus(value=self._consume_bstr(out), failed=False)

    def class_name(self, element: Any) -> str:
        if not element:
            return ""
        out = ctypes.c_void_p(0)
        hr = int(
            _com_method(int(element), 30, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
                ctypes.c_void_p(int(element)), ctypes.byref(out)
            )
        )
        return self._consume_bstr(out) if hr >= 0 else ""

    def aria_role(self, element: Any) -> str:
        if not element:
            return ""
        out = ctypes.c_void_p(0)
        hr = int(
            _com_method(int(element), 45, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
                ctypes.c_void_p(int(element)), ctypes.byref(out)
            )
        )
        return self._consume_bstr(out) if hr >= 0 else ""

    def _bool_prop(self, element: Any, slot: int) -> UIABoolStatus:
        if not element:
            return UIABoolStatus(failed=True)
        val = ctypes.c_int(0)
        hr = int(
            _com_method(int(element), slot, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(
                ctypes.c_void_p(int(element)), ctypes.byref(val)
            )
        )
        if hr < 0:
            return UIABoolStatus(failed=True)
        return UIABoolStatus(value=bool(val.value), failed=False)

    def is_enabled_status(self, element: Any) -> UIABoolStatus:
        return self._bool_prop(element, 28)

    def is_password_status(self, element: Any) -> UIABoolStatus:
        return self._bool_prop(element, 35)

    def is_keyboard_focusable(self, element: Any) -> bool:
        st = self._bool_prop(element, 27)
        return bool(st.value) if not st.failed else False

    def is_offscreen(self, element: Any) -> bool:
        st = self._bool_prop(element, 38)
        return bool(st.value) if not st.failed else False

    def bounding_rect(self, element: Any) -> tuple[float, float, float, float] | None:
        if not element:
            return None
        rect = _RECT()
        hr = int(
            _com_method(int(element), 43, ctypes.c_long, ctypes.POINTER(_RECT))(
                ctypes.c_void_p(int(element)), ctypes.byref(rect)
            )
        )
        if hr < 0:
            return None
        w = float(rect.right - rect.left)
        h = float(rect.bottom - rect.top)
        return (float(rect.left), float(rect.top), w, h)

    def _get_pattern(self, element: Any, pattern_id: int, iid: _GUID) -> int:
        if not element:
            return 0
        out = ctypes.c_void_p(0)
        hr = int(
            _com_method(
                int(element),
                14,
                ctypes.c_long,
                ctypes.c_int,
                ctypes.POINTER(_GUID),
                ctypes.POINTER(ctypes.c_void_p),
            )(
                ctypes.c_void_p(int(element)),
                int(pattern_id),
                ctypes.byref(iid),
                ctypes.byref(out),
            )
        )
        return int(out.value or 0) if hr >= 0 else 0

    def available_patterns(self, element: Any) -> tuple[str, ...]:
        if not element:
            return ()
        found: list[str] = []
        checks = (
            ("invoke", _UIA_INVOKE_PATTERN_ID, _IID_INVOKE_PATTERN),
            ("toggle", _UIA_TOGGLE_PATTERN_ID, _IID_TOGGLE_PATTERN),
            ("selection_item", _UIA_SELECTION_ITEM_PATTERN_ID, _IID_SELECTION_ITEM_PATTERN),
            ("expand_collapse", _UIA_EXPAND_COLLAPSE_PATTERN_ID, _IID_EXPAND_COLLAPSE_PATTERN),
        )
        for name, pid_const, iid in checks:
            pat = self._get_pattern(element, pid_const, iid)
            if pat:
                try:
                    if name == "expand_collapse":
                        st = ctypes.c_int(_EXPAND_STATE_LEAF_NODE)
                        hr = int(
                            _com_method(pat, 5, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(
                                ctypes.c_void_p(pat), ctypes.byref(st)
                            )
                        )
                        if hr >= 0 and st.value != _EXPAND_STATE_LEAF_NODE:
                            found.append(name)
                    else:
                        found.append(name)
                finally:
                    _com_release(pat)
        legacy = self._get_pattern(
            element, _UIA_LEGACY_IACCESSIBLE_PATTERN_ID, _IID_LEGACY_IACCESSIBLE_PATTERN
        )
        if legacy:
            try:
                out_act = ctypes.c_void_p(0)
                hr = int(
                    _com_method(legacy, 15, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
                        ctypes.c_void_p(legacy), ctypes.byref(out_act)
                    )
                )
                if hr >= 0:
                    action_str = self._consume_bstr(out_act).strip().lower()
                    if action_str not in _IGNORED_DEFAULT_ACTIONS:
                        found.append("legacy_default")
            finally:
                _com_release(legacy)
        return tuple(found)

    def invoke_pattern(self, element: Any, pattern: str) -> int:
        if not element:
            return -1
        if pattern == "set_focus":
            return int(_com_method(int(element), 3, ctypes.c_long)(ctypes.c_void_p(int(element))))
        if pattern == "invoke":
            pat = self._get_pattern(element, _UIA_INVOKE_PATTERN_ID, _IID_INVOKE_PATTERN)
            if not pat:
                return -1
            try:
                return int(_com_method(pat, 3, ctypes.c_long)(ctypes.c_void_p(pat)))
            finally:
                _com_release(pat)
        if pattern == "toggle":
            pat = self._get_pattern(element, _UIA_TOGGLE_PATTERN_ID, _IID_TOGGLE_PATTERN)
            if not pat:
                return -1
            try:
                return int(_com_method(pat, 3, ctypes.c_long)(ctypes.c_void_p(pat)))
            finally:
                _com_release(pat)
        if pattern == "selection_item":
            pat = self._get_pattern(
                element, _UIA_SELECTION_ITEM_PATTERN_ID, _IID_SELECTION_ITEM_PATTERN
            )
            if not pat:
                return -1
            try:
                return int(_com_method(pat, 3, ctypes.c_long)(ctypes.c_void_p(pat)))
            finally:
                _com_release(pat)
        if pattern == "expand_collapse":
            pat = self._get_pattern(
                element, _UIA_EXPAND_COLLAPSE_PATTERN_ID, _IID_EXPAND_COLLAPSE_PATTERN
            )
            if not pat:
                return -1
            try:
                st = ctypes.c_int(_EXPAND_STATE_COLLAPSED)
                hr_st = int(
                    _com_method(pat, 5, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(
                        ctypes.c_void_p(pat), ctypes.byref(st)
                    )
                )
                if hr_st >= 0 and st.value == _EXPAND_STATE_EXPANDED:
                    return int(_com_method(pat, 4, ctypes.c_long)(ctypes.c_void_p(pat)))
                return int(_com_method(pat, 3, ctypes.c_long)(ctypes.c_void_p(pat)))
            finally:
                _com_release(pat)
        if pattern == "legacy_default":
            pat = self._get_pattern(
                element, _UIA_LEGACY_IACCESSIBLE_PATTERN_ID, _IID_LEGACY_IACCESSIBLE_PATTERN
            )
            if not pat:
                return -1
            try:
                return int(_com_method(pat, 4, ctypes.c_long)(ctypes.c_void_p(pat)))
            finally:
                _com_release(pat)
        return -1

    def release(self, element: Any) -> None:
        if isinstance(element, int) and element > 0:
            _com_release(element)


class _Win32UIAPointActivator:
    """Resolve and activate a verified foreground UIA control without moving the OS pointer."""

    def __init__(
        self,
        provider: Win32UIAProvider,
        *,
        pid: int,
        x_px: int,
        y_px: int,
        screen_bounds: tuple[int, int, int, int],
        expected_hwnd: int,
        expected_window_title: str = "",
        excluded_pids: frozenset[int] = frozenset(),
        max_ancestors: int = _MAX_ACTIVATE_ANCESTOR_DEPTH,
        init_budget_s: float | None = None,
        init_poll_s: float | None = None,
        is_protected_title: Callable[[str], bool] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        before_press: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._provider = provider
        self._pid = pid
        self._x_px = int(x_px)
        self._y_px = int(y_px)
        self._screen_bounds = screen_bounds
        self._expected_hwnd = int(expected_hwnd)
        self._expected_window_title = expected_window_title.strip()
        self._excluded_pids = excluded_pids
        self._max_ancestors = max(0, min(16, int(max_ancestors)))
        self._init_budget_s = (
            _UIA_INIT_BUDGET_S if init_budget_s is None else max(0.0, float(init_budget_s))
        )
        self._init_poll_s = (
            _UIA_INIT_POLL_S if init_poll_s is None else max(0.005, float(init_poll_s))
        )
        self._is_protected_title = is_protected_title
        self._is_cancelled_cb = is_cancelled
        self._before_press = before_press
        self._clock = clock
        self._sleep = sleep

    def _is_cancelled(self) -> bool:
        if self._is_cancelled_cb is None:
            return False
        try:
            return bool(self._is_cancelled_cb())
        except Exception:
            return False

    def _is_protected(self, text: str) -> bool:
        if not text or self._is_protected_title is None:
            return False
        try:
            return bool(self._is_protected_title(text))
        except Exception:
            return True

    def _point_in_rect(
        self, rect: tuple[float, float, float, float] | None, *, slack: float = _HIT_POINT_SLACK_PX
    ) -> bool:
        if rect is None:
            return False
        rx, ry, rw, rh = rect
        if not all(math.isfinite(v) for v in (rx, ry, rw, rh)):
            return False
        if rw < _MIN_VISIBLE_EXTENT_PX or rh < _MIN_VISIBLE_EXTENT_PX:
            return False
        return (rx - slack) <= self._x_px <= (rx + rw + slack) and (ry - slack) <= self._y_px <= (
            ry + rh + slack
        )

    def _geometry_is_valid(
        self,
        rect: tuple[float, float, float, float] | None,
        *,
        is_semantic: bool,
        ref_w: float,
        ref_h: float,
    ) -> bool:
        if not self._point_in_rect(rect):
            return False
        assert rect is not None
        _, _, rw, rh = rect
        ref_area = max(1.0, ref_w * ref_h)
        area_ratio = (rw * rh) / ref_area
        limit = _MAX_SEMANTIC_AREA_RATIO if is_semantic else _MAX_FALLBACK_AREA_RATIO
        return area_ratio <= limit

    def _choose_pattern(self, element: Any, ctype: int) -> str | None:
        patterns = set(self._provider.available_patterns(element))
        if ctype in _TOGGLE_PREFERRED_TYPES:
            for pat in ("toggle", "invoke", "legacy_default"):
                if pat in patterns:
                    return pat
        elif ctype in _SELECT_PREFERRED_TYPES:
            for pat in ("selection_item", "invoke", "toggle", "expand_collapse", "legacy_default"):
                if pat in patterns:
                    return pat
        elif ctype in _EXPAND_PREFERRED_TYPES:
            for pat in ("expand_collapse", "invoke", "legacy_default"):
                if pat in patterns:
                    return pat
        else:
            for pat in ("invoke", "toggle", "selection_item", "expand_collapse", "legacy_default"):
                if pat in patterns:
                    return pat

        if ctype in _FOCUS_ONLY_INPUT_TYPES and self._provider.is_keyboard_focusable(element):
            return "set_focus"
        if ctype == UIA_DOCUMENT and self._provider.is_keyboard_focusable(element):
            cls_low = self._provider.class_name(element).strip().lower()
            aria_low = self._provider.aria_role(element).strip().lower()
            if cls_low in _EDITOR_DOCUMENT_CLASSES or aria_low in {"textbox", "searchbox"}:
                return "set_focus"
        return None

    def _check_secure_field(self, element: Any, ctype: int) -> Win32UIAActivationResult | None:
        pw_st = self._provider.is_password_status(element)
        if pw_st.value is True or (pw_st.failed and ctype in _TEXT_INPUT_TYPES):
            return Win32UIAActivationResult(
                ok=False,
                reason_code="secure_field",
                detail="blocked: Windows independent activation refused on secure text field",
                control_type=_control_type_label(ctype),
            )
        if pw_st.failed:
            return Win32UIAActivationResult(
                ok=False,
                reason_code="protected_window",
                detail="blocked: protected foreground window",
                control_type=_control_type_label(ctype),
            )
        return None

    def _check_container_safe(self, element: Any) -> bool:
        name_st = self._provider.name_status(element)
        if name_st.failed:
            return False
        return not (name_st.value and self._is_protected(name_st.value))

    def _hwnd_matches_expected(self, elem_hwnd: int, elem_pid: int | None) -> bool:
        if elem_hwnd <= 0:
            return False
        root = self._provider.root_window_handle(elem_hwnd) or elem_hwnd
        if root == self._expected_hwnd or elem_hwnd == self._expected_hwnd:
            return True
        if self._pid > 0 and elem_pid == self._pid:
            owner = self._provider.owner_window_handle(root)
            if owner == self._expected_hwnd:
                return True
        return False

    def _resolve_root_window_and_dims(
        self, start_elem: Any, owned: list[Any]
    ) -> tuple[tuple[float, float] | None, Win32UIAActivationResult | None]:
        cur = start_elem
        visited: list[Any] = [start_elem]
        matched_hwnd = False
        ref_rect: tuple[float, float, float, float] | None = None

        for _ in range(_MAX_WINDOW_WALK_DEPTH):
            if self._is_cancelled():
                return None, Win32UIAActivationResult(
                    ok=False, reason_code="cancelled", detail="cancelled"
                )
            ctype = self._provider.control_type(cur)
            if ctype is None:
                return None, Win32UIAActivationResult(
                    ok=False,
                    reason_code="protected_window",
                    detail="blocked: protected foreground window",
                )
            sec_err = self._check_secure_field(cur, ctype)
            if sec_err is not None:
                return None, sec_err
            en_st = self._provider.is_enabled_status(cur)
            if en_st.value is False:
                return None, Win32UIAActivationResult(
                    ok=False,
                    reason_code="target_disabled",
                    detail=(
                        "blocked: Windows independent activation unavailable "
                        "(target control is disabled)"
                    ),
                    control_type=_control_type_label(ctype),
                )
            hwnd = self._provider.native_window_handle(cur)
            pid = self._provider.process_id(cur)
            if (
                ctype in _WINDOW_CONTAINER_TYPES
                and (ctype == UIA_WINDOW or hwnd > 0)
                and not self._check_container_safe(cur)
            ):
                return None, Win32UIAActivationResult(
                    ok=False,
                    reason_code="protected_window",
                    detail="blocked: protected foreground window",
                    control_type=_control_type_label(ctype),
                )
            if hwnd > 0 and self._hwnd_matches_expected(hwnd, pid):
                matched_hwnd = True
                cand_rect = self._provider.bounding_rect(cur)
                if cand_rect is not None and cand_rect[2] > 0 and cand_rect[3] > 0:
                    ref_rect = cand_rect
                if ctype == UIA_WINDOW:
                    break
            elif hwnd > 0 and ctype == UIA_WINDOW:
                return None, Win32UIAActivationResult(
                    ok=False,
                    reason_code="window_unverified",
                    detail=(
                        "blocked: Windows independent activation unavailable "
                        "(target outside verified foreground window)"
                    ),
                    control_type=_control_type_label(ctype),
                )
            parent_st = self._provider.parent_status(cur)
            if parent_st.failed:
                return None, Win32UIAActivationResult(
                    ok=False,
                    reason_code="protected_window",
                    detail="blocked: protected foreground window",
                )
            nxt = parent_st.value
            if nxt is None:
                break
            owned.append(nxt)
            if any(self._provider.is_same(nxt, seen) for seen in visited):
                return None, Win32UIAActivationResult(
                    ok=False,
                    reason_code="protected_window",
                    detail="blocked: protected foreground window",
                )
            visited.append(nxt)
            cur = nxt

        if not matched_hwnd:
            return None, Win32UIAActivationResult(
                ok=False,
                reason_code="window_unverified",
                detail=(
                    "blocked: Windows independent activation unavailable "
                    "(target outside verified foreground window)"
                ),
            )
        if ref_rect is not None:
            return (ref_rect[2], ref_rect[3]), None
        return (float(self._screen_bounds[2]), float(self._screen_bounds[3])), None

    def _hit_test_within_expected_hwnd(self, owned: list[Any]) -> Any | None:
        """Bounded geometry hit-test inside `expected_hwnd` when own transparent overlay occluded."""
        hr, win_elem = self._provider.element_from_handle(self._expected_hwnd)
        if hr < 0 or win_elem is None:
            return None
        owned.append(win_elem)
        if not self._point_in_rect(self._provider.bounding_rect(win_elem)):
            return None
        best = win_elem
        cur = win_elem
        visited = 0
        for _ in range(_MAX_SUBTREE_HIT_DEPTH):
            if self._is_cancelled() or visited >= _MAX_SUBTREE_HIT_VISITED:
                break
            child = self._provider.first_child(cur)
            matched_child: Any | None = None
            while child is not None:
                owned.append(child)
                if visited >= _MAX_SUBTREE_HIT_VISITED or self._is_cancelled():
                    break
                visited += 1
                if not self._provider.is_offscreen(child) and self._point_in_rect(
                    self._provider.bounding_rect(child), slack=2.0
                ):
                    matched_child = child
                    break
                child = self._provider.next_sibling(child)
            if matched_child is None:
                break
            best = matched_child
            cur = matched_child
        return best

    def _resolve_target_once(
        self,
    ) -> tuple[Any | None, list[Any], int, str, Win32UIAActivationResult | None]:
        owned: list[Any] = []
        try:
            if self._is_cancelled():
                return (
                    None,
                    owned,
                    0,
                    "",
                    Win32UIAActivationResult(ok=False, reason_code="cancelled", detail="cancelled"),
                )
            hr, hit_elem = self._provider.element_from_point(self._x_px, self._y_px)
            if hit_elem is not None:
                owned.append(hit_elem)
            if self._is_cancelled():
                return (
                    None,
                    owned,
                    0,
                    "",
                    Win32UIAActivationResult(ok=False, reason_code="cancelled", detail="cancelled"),
                )
            if hit_elem is not None and self._excluded_pids:
                hit_pid = self._provider.process_id(hit_elem)
                if hit_pid is not None and hit_pid in self._excluded_pids and hit_pid != self._pid:
                    hit_elem = self._hit_test_within_expected_hwnd(owned)
            if hit_elem is None:
                return (
                    None,
                    owned,
                    0,
                    "",
                    Win32UIAActivationResult(
                        ok=False,
                        reason_code="no_pressable_target",
                        detail=(
                            "blocked: Windows independent activation unavailable "
                            "(no accessibility element at target)"
                        ),
                        hresult=hr,
                    ),
                )

            ref_dims, win_err = self._resolve_root_window_and_dims(hit_elem, owned)
            if win_err is not None or ref_dims is None:
                return None, owned, 0, "", win_err
            ref_w, ref_h = ref_dims

            cur: Any = hit_elem
            seen_nodes: list[Any] = [hit_elem]
            fallback_node: Any | None = None
            fallback_ctype = 0
            fallback_pattern = ""

            for depth in range(self._max_ancestors + 1):
                if self._is_cancelled():
                    return (
                        None,
                        owned,
                        0,
                        "",
                        Win32UIAActivationResult(
                            ok=False, reason_code="cancelled", detail="cancelled"
                        ),
                    )
                ctype = self._provider.control_type(cur)
                if ctype is None:
                    return (
                        None,
                        owned,
                        0,
                        "",
                        Win32UIAActivationResult(
                            ok=False,
                            reason_code="protected_window",
                            detail="blocked: protected foreground window",
                        ),
                    )
                sec_err = self._check_secure_field(cur, ctype)
                if sec_err is not None:
                    return None, owned, ctype, "", sec_err

                hwnd = self._provider.native_window_handle(cur)
                if ctype in _WINDOW_CONTAINER_TYPES and (ctype == UIA_WINDOW or hwnd > 0):
                    if not self._check_container_safe(cur):
                        return (
                            None,
                            owned,
                            ctype,
                            "",
                            Win32UIAActivationResult(
                                ok=False,
                                reason_code="protected_window",
                                detail="blocked: protected foreground window",
                                control_type=_control_type_label(ctype),
                            ),
                        )
                    if ctype == UIA_WINDOW:
                        break
                if ctype in _FORBIDDEN_ACTIVATE_TYPES:
                    break

                en_st = self._provider.is_enabled_status(cur)
                if en_st.value is False:
                    return (
                        None,
                        owned,
                        ctype,
                        "",
                        Win32UIAActivationResult(
                            ok=False,
                            reason_code="target_disabled",
                            detail=(
                                "blocked: Windows independent activation unavailable "
                                "(target control is disabled)"
                            ),
                            control_type=_control_type_label(ctype),
                        ),
                    )

                cls_low = self._provider.class_name(cur).strip().lower()
                is_explorer_cell_edit = ctype == UIA_EDIT and cls_low == "uiproperty"
                is_semantic = (
                    ctype in _DIRECT_ACTIVATABLE_TYPES and not is_explorer_cell_edit
                ) or (ctype == UIA_DOCUMENT and cls_low in _EDITOR_DOCUMENT_CLASSES)
                pattern = self._choose_pattern(cur, ctype)
                if pattern is not None:
                    rect = self._provider.bounding_rect(cur)
                    if self._geometry_is_valid(
                        rect, is_semantic=is_semantic, ref_w=ref_w, ref_h=ref_h
                    ):
                        if is_semantic:
                            return cur, owned, ctype, pattern, None
                        if fallback_node is None and pattern != "set_focus":
                            fallback_node = cur
                            fallback_ctype = ctype
                            fallback_pattern = pattern

                if depth >= self._max_ancestors:
                    break
                parent_st = self._provider.parent_status(cur)
                if parent_st.failed:
                    return (
                        None,
                        owned,
                        0,
                        "",
                        Win32UIAActivationResult(
                            ok=False,
                            reason_code="protected_window",
                            detail="blocked: protected foreground window",
                        ),
                    )
                nxt = parent_st.value
                if nxt is None:
                    break
                owned.append(nxt)
                if any(self._provider.is_same(nxt, seen) for seen in seen_nodes):
                    return (
                        None,
                        owned,
                        0,
                        "",
                        Win32UIAActivationResult(
                            ok=False,
                            reason_code="protected_window",
                            detail="blocked: protected foreground window",
                        ),
                    )
                seen_nodes.append(nxt)
                cur = nxt

            if fallback_node is not None:
                return fallback_node, owned, fallback_ctype, fallback_pattern, None
            return (
                None,
                owned,
                0,
                "",
                Win32UIAActivationResult(
                    ok=False,
                    reason_code="no_pressable_target",
                    detail=(
                        "blocked: Windows independent activation unavailable "
                        "(no clickable accessibility control at target)"
                    ),
                ),
            )
        except BaseException:
            for handle in owned:
                self._provider.release(handle)
            raise

    def activate(self) -> Win32UIAActivationResult:
        if self._is_cancelled():
            return Win32UIAActivationResult(ok=False, reason_code="cancelled", detail="cancelled")
        if self._expected_hwnd <= 0 or self._screen_bounds[2] <= 0 or self._screen_bounds[3] <= 0:
            return Win32UIAActivationResult(
                ok=False,
                reason_code="window_unverified",
                detail=(
                    "blocked: Windows independent activation unavailable "
                    "(target outside verified foreground window)"
                ),
            )
        if self._expected_window_title and self._is_protected(self._expected_window_title):
            return Win32UIAActivationResult(
                ok=False,
                reason_code="protected_window",
                detail="blocked: protected foreground window",
            )
        if not self._provider.is_available():
            return Win32UIAActivationResult(
                ok=False,
                reason_code="unsupported_platform",
                detail=(
                    "blocked: Windows independent activation unavailable "
                    "(Accessibility API unavailable)"
                ),
            )

        owned: list[Any] = []
        try:
            target_node, owned, target_ctype, pattern, err_res = self._resolve_target_once()

            if (
                target_node is None
                and err_res is not None
                and err_res.reason_code == "no_pressable_target"
                and self._init_budget_s > 0.0
                and not _is_pid_hydrated(self._pid, self._clock())
            ):
                # Trigger lazy Chromium/Electron UIA hydration once via ElementFromHandle.
                _, warm_elem = self._provider.element_from_handle(self._expected_hwnd)
                if warm_elem is not None:
                    self._provider.release(warm_elem)
                deadline = self._clock() + self._init_budget_s
                while self._clock() < deadline:
                    if self._is_cancelled():
                        return Win32UIAActivationResult(
                            ok=False, reason_code="cancelled", detail="cancelled"
                        )
                    remaining = deadline - self._clock()
                    if remaining <= 0.0:
                        break
                    self._sleep(min(self._init_poll_s, remaining))
                    if self._is_cancelled():
                        return Win32UIAActivationResult(
                            ok=False, reason_code="cancelled", detail="cancelled"
                        )
                    if self._before_press is not None:
                        self._before_press()
                    for handle in owned:
                        self._provider.release(handle)
                    owned = []
                    target_node, owned, target_ctype, pattern, err_res = self._resolve_target_once()
                    if target_node is not None or (
                        err_res is not None and err_res.reason_code != "no_pressable_target"
                    ):
                        break
                if target_node is None and (
                    err_res is None or err_res.reason_code == "no_pressable_target"
                ):
                    _mark_pid_hydrated(self._pid, self._clock())

            if target_node is None:
                if err_res is not None and err_res.reason_code in {
                    "target_disabled",
                    "secure_field",
                }:
                    _mark_pid_hydrated(self._pid, self._clock())
                return err_res or Win32UIAActivationResult(
                    ok=False,
                    reason_code="no_pressable_target",
                    detail=(
                        "blocked: Windows independent activation unavailable "
                        "(no clickable accessibility control at target)"
                    ),
                )

            _mark_pid_hydrated(self._pid, self._clock())
            if self._is_cancelled():
                return Win32UIAActivationResult(
                    ok=False, reason_code="cancelled", detail="cancelled"
                )
            _, enc_err = self._resolve_root_window_and_dims(target_node, owned)
            if enc_err is not None:
                return enc_err
            if self._before_press is not None:
                self._before_press()
            if self._is_cancelled():
                return Win32UIAActivationResult(
                    ok=False, reason_code="cancelled", detail="cancelled"
                )
            hr = self._provider.invoke_pattern(target_node, pattern)
            if hr < 0:
                return Win32UIAActivationResult(
                    ok=False,
                    reason_code="uia_invoke_failed",
                    detail=(
                        "blocked: Windows independent activation unavailable "
                        f"(UIA activation failed, HRESULT=0x{hr & 0xFFFFFFFF:08X})"
                    ),
                    control_type=_control_type_label(target_ctype),
                    pattern_used=pattern,
                    hresult=hr,
                )
            return Win32UIAActivationResult(
                ok=True,
                reason_code="ok",
                detail="ok",
                control_type=_control_type_label(target_ctype),
                pattern_used=pattern,
                hresult=hr,
            )
        finally:
            for handle in owned:
                self._provider.release(handle)


def activate_win32_uia_at_point_from_provider(
    provider: Win32UIAProvider,
    *,
    pid: int,
    x_px: int,
    y_px: int,
    screen_bounds: tuple[int, int, int, int],
    expected_hwnd: int,
    expected_window_title: str = "",
    excluded_pids: frozenset[int] = frozenset(),
    max_ancestors: int = _MAX_ACTIVATE_ANCESTOR_DEPTH,
    init_budget_s: float | None = None,
    init_poll_s: float | None = None,
    is_protected_title: Callable[[str], bool] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    before_press: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> Win32UIAActivationResult:
    """Resolve and invoke a verified UIA activation at `(x_px, y_px)` using `provider`."""
    return _Win32UIAPointActivator(
        provider,
        pid=pid,
        x_px=x_px,
        y_px=y_px,
        screen_bounds=screen_bounds,
        expected_hwnd=expected_hwnd,
        expected_window_title=expected_window_title,
        excluded_pids=excluded_pids,
        max_ancestors=max_ancestors,
        init_budget_s=init_budget_s,
        init_poll_s=init_poll_s,
        is_protected_title=is_protected_title,
        is_cancelled=is_cancelled,
        before_press=before_press,
        clock=clock,
        sleep=sleep,
    ).activate()


def win32_uia_is_available() -> bool:
    """Return True iff native Windows UI Automation COM is available on this host."""
    if sys.platform != "win32" or not win32_is_available():
        return False
    try:
        with _Win32CTypesUIAProvider(connection_timeout_ms=150, transaction_timeout_ms=200) as prov:
            return prov.is_available()
    except Exception:
        return False


def activate_win32_uia_at_point(
    *,
    pid: int,
    x_px: int,
    y_px: int,
    screen_bounds: tuple[int, int, int, int],
    expected_hwnd: int,
    expected_window_title: str = "",
    excluded_pids: frozenset[int] = frozenset(),
    timeout_ms: int = 250,
    max_ancestors: int = _MAX_ACTIVATE_ANCESTOR_DEPTH,
    init_budget_s: float | None = None,
    init_poll_s: float | None = None,
    is_protected_title: Callable[[str], bool] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    before_press: Callable[[], None] | None = None,
) -> Win32UIAActivationResult:
    """Activate a visible foreground target at `(x_px, y_px)` via Windows UI Automation.

    Never moves or warps the Windows physical pointer. Propagates `DispatchAborted` from
    `before_press` so mid-dispatch takeover or cancellation stops immediately.
    """
    if sys.platform != "win32" or not win32_is_available():
        return Win32UIAActivationResult(
            ok=False,
            reason_code="unsupported_platform",
            detail=(
                "blocked: Windows independent activation unavailable "
                "(Accessibility API unavailable)"
            ),
        )
    try:
        with _Win32CTypesUIAProvider(
            connection_timeout_ms=timeout_ms,
            transaction_timeout_ms=max(timeout_ms, 400),
        ) as provider:
            return activate_win32_uia_at_point_from_provider(
                provider,
                pid=pid,
                x_px=x_px,
                y_px=y_px,
                screen_bounds=screen_bounds,
                expected_hwnd=expected_hwnd,
                expected_window_title=expected_window_title,
                excluded_pids=excluded_pids,
                max_ancestors=max_ancestors,
                init_budget_s=init_budget_s,
                init_poll_s=init_poll_s,
                is_protected_title=is_protected_title,
                is_cancelled=is_cancelled,
                before_press=before_press,
            )
    except DispatchAborted:
        raise
    except Exception as exc:
        return Win32UIAActivationResult(
            ok=False,
            reason_code="uia_error",
            detail=(f"blocked: Windows independent activation unavailable ({type(exc).__name__})"),
        )


def check_win32_focused_text_target(
    *,
    expected_hwnd: int,
    timeout_ms: int = 250,
    wake_budget_s: float = 0.14,
) -> tuple[bool, str]:
    """Verify via UIA `GetFocusedElement` that the focused control is writable and not a password."""
    if sys.platform != "win32" or not win32_is_available() or expected_hwnd <= 0:
        return (True, "uia_skipped")
    try:
        with _Win32CTypesUIAProvider(
            connection_timeout_ms=timeout_ms,
            transaction_timeout_ms=max(timeout_ms, 400),
        ) as provider:
            if not provider.is_available():
                return (True, "uia_unavailable")
            _, elem = provider.focused_element()
            try:
                ctype = provider.control_type(elem) if elem is not None else None
                cls_low = provider.class_name(elem).strip().lower() if elem is not None else ""
                # Wake lazy Chromium/Electron UIA trees so <input type="password"> is visible on cold focus.
                if (
                    elem is None
                    or (ctype in (UIA_PANE, UIA_WINDOW) and cls_low.startswith("chrome_widgetwin"))
                ) and wake_budget_s > 0.0:
                    _, wake_el = provider.element_from_handle(expected_hwnd)
                    if wake_el is not None:
                        provider.release(wake_el)
                    deadline = time.monotonic() + wake_budget_s
                    while time.monotonic() < deadline:
                        time.sleep(0.02)
                        _, next_el = provider.focused_element()
                        if next_el is None:
                            continue
                        next_ct = provider.control_type(next_el)
                        next_cls = provider.class_name(next_el).strip().lower()
                        if elem is not None:
                            provider.release(elem)
                        elem = next_el
                        ctype = next_ct
                        cls_low = next_cls
                        if not (
                            ctype in (UIA_PANE, UIA_WINDOW)
                            and cls_low.startswith("chrome_widgetwin")
                        ):
                            break
                if elem is None:
                    return (True, "uia_no_focused_element")
                pw_st = provider.is_password_status(elem)
                if pw_st.value is True or (pw_st.failed and ctype in _TEXT_INPUT_TYPES):
                    return (False, "Refused Win32 text input on secure password field")
                en_st = provider.is_enabled_status(elem)
                if en_st.value is False:
                    return (False, "Refused Win32 text input on disabled control")
                elem_hwnd = provider.native_window_handle(elem)
                if elem_hwnd > 0:
                    elem_root = provider.root_window_handle(elem_hwnd) or elem_hwnd
                    if elem_root != expected_hwnd:
                        return (False, "Focused UIA element does not belong to foreground window")
                return (True, "ok")
            finally:
                if elem is not None:
                    provider.release(elem)
    except Exception:
        return (True, "uia_error")
