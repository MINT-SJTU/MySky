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
import uuid
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, ClassVar, Protocol

from .base import DispatchAborted
from .win32_backend import _POINT, _RECT, ensure_win32_dpi_awareness, win32_is_available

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


_UNAVAIL = "blocked: Windows independent activation unavailable"


def _fail(
    code: str,
    detail: str,
    *,
    ctype: int = 0,
    pattern: str = "",
    hresult: int = 0,
) -> Win32UIAActivationResult:
    return Win32UIAActivationResult(
        ok=False,
        reason_code=code,
        detail=detail,
        control_type=_control_type_label(ctype) if ctype else "",
        pattern_used=pattern,
        hresult=hresult,
    )


class _GUID(ctypes.Structure):
    _fields_: ClassVar[Any] = [
        ("Data1", ctypes.c_uint32),
        ("Data2", ctypes.c_uint16),
        ("Data3", ctypes.c_uint16),
        ("Data4", ctypes.c_ubyte * 8),
    ]


def _parse_guid(raw: str) -> _GUID:
    return _GUID.from_buffer_copy(uuid.UUID(raw).bytes_le)


_CLSID_CUI_AUTOMATION8 = _parse_guid("{E22AD333-B25F-460C-83D0-0581107395C9}")
_CLSID_CUI_AUTOMATION = _parse_guid("{FF48DBA4-60EF-4201-AA87-54103EEF594E}")
_IID_IUI_AUTOMATION2 = _parse_guid("{34723AFF-0C9D-49D0-9896-7AB52DF8CD8A}")
_IID_IUI_AUTOMATION = _parse_guid("{30CBE57D-D9D0-452A-AB13-7AC5AC4825EE}")
_IID_INVOKE_PATTERN = _parse_guid("{FB377FBE-8EA6-46D5-9C73-6499642D3059}")
_IID_EXPAND_COLLAPSE_PATTERN = _parse_guid("{619BE086-1F4E-4EE4-BAFA-210128738730}")
_IID_SELECTION_ITEM_PATTERN = _parse_guid("{A8EFA66A-0FDA-421A-9194-38021F3578EA}")
_IID_TOGGLE_PATTERN = _parse_guid("{94CF8058-9B8D-4AB9-8BFD-4CD0A33C8C70}")
_IID_LEGACY_IACCESSIBLE_PATTERN = _parse_guid("{828055AD-355B-4435-86D5-3B51C14A9B1B}")


_SIMPLE_INVOKE_SPECS: dict[str, tuple[int, _GUID, int]] = {
    "invoke": (_UIA_INVOKE_PATTERN_ID, _IID_INVOKE_PATTERN, 3),
    "toggle": (_UIA_TOGGLE_PATTERN_ID, _IID_TOGGLE_PATTERN, 3),
    "selection_item": (_UIA_SELECTION_ITEM_PATTERN_ID, _IID_SELECTION_ITEM_PATTERN, 3),
    "legacy_default": (_UIA_LEGACY_IACCESSIBLE_PATTERN_ID, _IID_LEGACY_IACCESSIBLE_PATTERN, 4),
}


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
        vp, u32, cl = ctypes.c_void_p, ctypes.c_uint32, ctypes.c_long
        ole32.CoInitializeEx.argtypes, ole32.CoInitializeEx.restype = [vp, u32], cl
        ole32.CoUninitialize.argtypes, ole32.CoUninitialize.restype = [], None
        ole32.CoCreateInstance.argtypes = [
            ctypes.POINTER(_GUID),
            vp,
            u32,
            ctypes.POINTER(_GUID),
            ctypes.POINTER(vp),
        ]
        ole32.CoCreateInstance.restype = cl
        oleaut32.SysFreeString.argtypes, oleaut32.SysFreeString.restype = [vp], None
        user32.GetAncestor.argtypes, user32.GetAncestor.restype = [vp, u32], vp
        user32.GetWindow.argtypes, user32.GetWindow.restype = [vp, u32], vp

        hr_init = int(ole32.CoInitializeEx(None, _COINIT_MULTITHREADED))
        if hr_init in (_S_OK, _S_FALSE):
            self._co_initialized = True
        elif hr_init != _RPC_E_CHANGED_MODE:
            return

        self._ole32, self._oleaut32, self._user32 = ole32, oleaut32, user32

        is_uia2 = False
        for clsid, iid, v2 in (
            (_CLSID_CUI_AUTOMATION8, _IID_IUI_AUTOMATION2, True),
            (_CLSID_CUI_AUTOMATION, _IID_IUI_AUTOMATION, False),
        ):
            uia_out = ctypes.c_void_p()
            hr = int(
                ole32.CoCreateInstance(
                    ctypes.byref(clsid),
                    None,
                    _CLSCTX_INPROC_SERVER,
                    ctypes.byref(iid),
                    ctypes.byref(uia_out),
                )
            )
            if hr >= 0 and uia_out.value:
                self._uia_ptr = int(uia_out.value)
                is_uia2 = v2
                break
        if not self._uia_ptr:
            self.close()
            return
        if is_uia2:
            with contextlib.suppress(Exception):
                # Disable AutoSetFocus so UIA invokes immediately (< 1ms) instead of stalling ~2s.
                for slot, ctype_arg, val in (
                    (59, ctypes.c_int, 0),
                    (61, ctypes.c_uint32, self._conn_timeout_ms),
                    (63, ctypes.c_uint32, self._tx_timeout_ms),
                ):
                    _com_method(self._uia_ptr, slot, ctypes.c_long, ctype_arg)(
                        ctypes.c_void_p(self._uia_ptr), val
                    )
        hr_w, walker_ptr = self._out_ptr(self._uia_ptr, 14)
        if hr_w >= 0 and walker_ptr:
            self._walker_ptr = walker_ptr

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

    def _out_ptr(self, obj: int, slot: int, *extra: tuple[Any, Any]) -> tuple[int, int]:
        if not obj:
            return (-1, 0)
        out = ctypes.c_void_p(0)
        argtypes = [t for t, _ in extra] + [ctypes.POINTER(ctypes.c_void_p)]
        args = [v for _, v in extra] + [ctypes.byref(out)]
        hr = int(_com_method(obj, slot, ctypes.c_long, *argtypes)(ctypes.c_void_p(obj), *args))
        return (hr, int(out.value or 0) if hr >= 0 else 0)

    def _out_int(self, obj: int, slot: int) -> tuple[int, int]:
        if not obj:
            return (-1, 0)
        val = ctypes.c_int(0)
        hr = int(
            _com_method(obj, slot, ctypes.c_long, ctypes.POINTER(ctypes.c_int))(
                ctypes.c_void_p(obj), ctypes.byref(val)
            )
        )
        return (hr, int(val.value))

    def _out_bstr(self, element: Any, slot: int) -> tuple[int, str]:
        if not element:
            return (-1, "")
        out = ctypes.c_void_p(0)
        hr = int(
            _com_method(int(element), slot, ctypes.c_long, ctypes.POINTER(ctypes.c_void_p))(
                ctypes.c_void_p(int(element)), ctypes.byref(out)
            )
        )
        return (hr, self._consume_bstr(out) if hr >= 0 else "")

    def element_from_point(self, x_px: int, y_px: int) -> tuple[int, Any | None]:
        hr, ptr = self._out_ptr(self._uia_ptr, 7, (_POINT, _POINT(int(x_px), int(y_px))))
        return (hr, ptr or None)

    def element_from_handle(self, hwnd: int) -> tuple[int, Any | None]:
        if hwnd <= 0:
            return (-1, None)
        hr, ptr = self._out_ptr(self._uia_ptr, 6, (ctypes.c_void_p, ctypes.c_void_p(int(hwnd))))
        return (hr, ptr or None)

    def focused_element(self) -> tuple[int, Any | None]:
        hr, ptr = self._out_ptr(self._uia_ptr, 8)
        return (hr, ptr or None)

    def parent_status(self, element: Any) -> UIAElementAttrStatus:
        if not element:
            return UIAElementAttrStatus(value=None, failed=True)
        hr, ptr = self._out_ptr(
            self._walker_ptr, 3, (ctypes.c_void_p, ctypes.c_void_p(int(element)))
        )
        return UIAElementAttrStatus(value=ptr or None, failed=hr < 0)

    def first_child(self, element: Any) -> Any | None:
        if not element:
            return None
        _, ptr = self._out_ptr(
            self._walker_ptr, 4, (ctypes.c_void_p, ctypes.c_void_p(int(element)))
        )
        return ptr or None

    def next_sibling(self, element: Any) -> Any | None:
        if not element:
            return None
        _, ptr = self._out_ptr(
            self._walker_ptr, 6, (ctypes.c_void_p, ctypes.c_void_p(int(element)))
        )
        return ptr or None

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
        hr, val = self._out_int(int(element) if element else 0, 21)
        return val if hr >= 0 else None

    def process_id(self, element: Any) -> int | None:
        hr, val = self._out_int(int(element) if element else 0, 20)
        return val if hr >= 0 else None

    def native_window_handle(self, element: Any) -> int:
        _, ptr = self._out_ptr(int(element) if element else 0, 36)
        return ptr

    def root_window_handle(self, hwnd: int) -> int:
        if not hwnd or self._user32 is None:
            return 0
        return int(self._user32.GetAncestor(ctypes.c_void_p(int(hwnd)), _GA_ROOT) or hwnd)

    def owner_window_handle(self, hwnd: int) -> int:
        if not hwnd or self._user32 is None:
            return 0
        return int(self._user32.GetWindow(ctypes.c_void_p(int(hwnd)), _GW_OWNER) or 0)

    def name_status(self, element: Any) -> UIAStrStatus:
        hr, text = self._out_bstr(element, 23)
        return UIAStrStatus(value=text, failed=hr < 0)

    def class_name(self, element: Any) -> str:
        return self._out_bstr(element, 30)[1]

    def aria_role(self, element: Any) -> str:
        return self._out_bstr(element, 45)[1]

    def _bool_prop(self, element: Any, slot: int) -> UIABoolStatus:
        hr, val = self._out_int(int(element) if element else 0, slot)
        return UIABoolStatus(value=bool(val) if hr >= 0 else None, failed=hr < 0)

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
        return (
            float(rect.left),
            float(rect.top),
            float(rect.right - rect.left),
            float(rect.bottom - rect.top),
        )

    def _get_pattern(self, element: Any, pattern_id: int, iid: _GUID) -> int:
        if not element:
            return 0
        _, ptr = self._out_ptr(
            int(element),
            14,
            (ctypes.c_int, int(pattern_id)),
            (ctypes.POINTER(_GUID), ctypes.byref(iid)),
        )
        return ptr

    def available_patterns(self, element: Any) -> tuple[str, ...]:
        if not element:
            return ()
        found: list[str] = []
        for name, pid_const, iid in (
            ("invoke", _UIA_INVOKE_PATTERN_ID, _IID_INVOKE_PATTERN),
            ("toggle", _UIA_TOGGLE_PATTERN_ID, _IID_TOGGLE_PATTERN),
            ("selection_item", _UIA_SELECTION_ITEM_PATTERN_ID, _IID_SELECTION_ITEM_PATTERN),
            ("expand_collapse", _UIA_EXPAND_COLLAPSE_PATTERN_ID, _IID_EXPAND_COLLAPSE_PATTERN),
        ):
            pat = self._get_pattern(element, pid_const, iid)
            if pat:
                try:
                    if name == "expand_collapse":
                        hr, st_val = self._out_int(pat, 5)
                        if hr >= 0 and st_val != _EXPAND_STATE_LEAF_NODE:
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
                hr, act_str = self._out_bstr(legacy, 15)
                if hr >= 0 and act_str.strip().lower() not in _IGNORED_DEFAULT_ACTIONS:
                    found.append("legacy_default")
            finally:
                _com_release(legacy)
        return tuple(found)

    def invoke_pattern(self, element: Any, pattern: str) -> int:
        if not element:
            return -1
        if pattern == "set_focus":
            return int(_com_method(int(element), 3, ctypes.c_long)(ctypes.c_void_p(int(element))))
        if pattern in _SIMPLE_INVOKE_SPECS:
            pid_const, iid, slot = _SIMPLE_INVOKE_SPECS[pattern]
            pat = self._get_pattern(element, pid_const, iid)
            if not pat:
                return -1
            try:
                return int(_com_method(pat, slot, ctypes.c_long)(ctypes.c_void_p(pat)))
            finally:
                _com_release(pat)
        if pattern == "expand_collapse":
            pat = self._get_pattern(
                element, _UIA_EXPAND_COLLAPSE_PATTERN_ID, _IID_EXPAND_COLLAPSE_PATTERN
            )
            if not pat:
                return -1
            try:
                hr_st, st_val = self._out_int(pat, 5)
                slot = 4 if (hr_st >= 0 and st_val == _EXPAND_STATE_EXPANDED) else 3
                return int(_com_method(pat, slot, ctypes.c_long)(ctypes.c_void_p(pat)))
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
            order: tuple[str, ...] = ("toggle", "invoke", "legacy_default")
        elif ctype in _SELECT_PREFERRED_TYPES:
            order = ("selection_item", "invoke", "toggle", "expand_collapse", "legacy_default")
        elif ctype in _EXPAND_PREFERRED_TYPES:
            order = ("expand_collapse", "invoke", "legacy_default")
        else:
            order = ("invoke", "toggle", "selection_item", "expand_collapse", "legacy_default")
        if (hit := next((p for p in order if p in patterns), None)) is not None:
            return hit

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
            return _fail(
                "secure_field",
                "blocked: Windows independent activation refused on secure text field",
                ctype=ctype,
            )
        if pw_st.failed:
            return _fail("protected_window", "blocked: protected foreground window", ctype=ctype)
        return None

    def _check_container_safe(self, element: Any) -> bool:
        name_st = self._provider.name_status(element)
        return not name_st.failed and not (name_st.value and self._is_protected(name_st.value))

    def _hwnd_matches_expected(self, elem_hwnd: int, elem_pid: int | None) -> bool:
        if elem_hwnd <= 0:
            return False
        root = self._provider.root_window_handle(elem_hwnd) or elem_hwnd
        if root == self._expected_hwnd or elem_hwnd == self._expected_hwnd:
            return True
        return (
            self._pid > 0
            and elem_pid == self._pid
            and self._provider.owner_window_handle(root) == self._expected_hwnd
        )

    def _step_parent(
        self, cur: Any, visited: list[Any], owned: list[Any]
    ) -> tuple[Any | None, Win32UIAActivationResult | None]:
        parent_st = self._provider.parent_status(cur)
        if parent_st.failed:
            return None, _fail("protected_window", "blocked: protected foreground window")
        nxt = parent_st.value
        if nxt is None:
            return None, None
        owned.append(nxt)
        if any(self._provider.is_same(nxt, seen) for seen in visited):
            return None, _fail("protected_window", "blocked: protected foreground window")
        visited.append(nxt)
        return nxt, None

    def _resolve_root_window_and_dims(
        self, start_elem: Any, owned: list[Any]
    ) -> tuple[tuple[float, float] | None, Win32UIAActivationResult | None]:
        cur = start_elem
        visited: list[Any] = [start_elem]
        matched_hwnd = False
        ref_rect: tuple[float, float, float, float] | None = None

        for _ in range(_MAX_WINDOW_WALK_DEPTH):
            if self._is_cancelled():
                return None, _fail("cancelled", "cancelled")
            ctype = self._provider.control_type(cur)
            if ctype is None:
                return None, _fail("protected_window", "blocked: protected foreground window")
            if (sec_err := self._check_secure_field(cur, ctype)) is not None:
                return None, sec_err
            if self._provider.is_enabled_status(cur).value is False:
                return None, _fail(
                    "target_disabled", f"{_UNAVAIL} (target control is disabled)", ctype=ctype
                )
            hwnd = self._provider.native_window_handle(cur)
            pid = self._provider.process_id(cur)
            if (
                ctype in _WINDOW_CONTAINER_TYPES
                and (ctype == UIA_WINDOW or hwnd > 0)
                and not self._check_container_safe(cur)
            ):
                return None, _fail(
                    "protected_window", "blocked: protected foreground window", ctype=ctype
                )
            if hwnd > 0 and self._hwnd_matches_expected(hwnd, pid):
                matched_hwnd = True
                cand_rect = self._provider.bounding_rect(cur)
                if cand_rect is not None and cand_rect[2] > 0 and cand_rect[3] > 0:
                    ref_rect = cand_rect
                if ctype == UIA_WINDOW:
                    break
            elif hwnd > 0 and ctype == UIA_WINDOW:
                return None, _fail(
                    "window_unverified",
                    f"{_UNAVAIL} (target outside verified foreground window)",
                    ctype=ctype,
                )
            nxt, step_err = self._step_parent(cur, visited, owned)
            if step_err is not None:
                return None, step_err
            if nxt is None:
                break
            cur = nxt

        if not matched_hwnd:
            return None, _fail(
                "window_unverified", f"{_UNAVAIL} (target outside verified foreground window)"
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

        def _err(
            res: Win32UIAActivationResult, ctype: int = 0
        ) -> tuple[Any | None, list[Any], int, str, Win32UIAActivationResult | None]:
            return (None, owned, ctype, "", res)

        try:
            if self._is_cancelled():
                return _err(_fail("cancelled", "cancelled"))
            hr, hit_elem = self._provider.element_from_point(self._x_px, self._y_px)
            if hit_elem is not None:
                owned.append(hit_elem)
            if self._is_cancelled():
                return _err(_fail("cancelled", "cancelled"))
            if hit_elem is not None and self._excluded_pids:
                hit_pid = self._provider.process_id(hit_elem)
                if hit_pid is not None and hit_pid in self._excluded_pids and hit_pid != self._pid:
                    hit_elem = self._hit_test_within_expected_hwnd(owned)
            if hit_elem is None:
                return _err(
                    _fail(
                        "no_pressable_target",
                        f"{_UNAVAIL} (no accessibility element at target)",
                        hresult=hr,
                    )
                )

            ref_dims, win_err = self._resolve_root_window_and_dims(hit_elem, owned)
            if win_err is not None or ref_dims is None:
                return (None, owned, 0, "", win_err)
            ref_w, ref_h = ref_dims

            cur: Any = hit_elem
            seen_nodes: list[Any] = [hit_elem]
            fallback: tuple[Any, int, str] | None = None

            for depth in range(self._max_ancestors + 1):
                if self._is_cancelled():
                    return _err(_fail("cancelled", "cancelled"))
                ctype = self._provider.control_type(cur)
                if ctype is None:
                    return _err(_fail("protected_window", "blocked: protected foreground window"))
                if (sec_err := self._check_secure_field(cur, ctype)) is not None:
                    return _err(sec_err, ctype)

                hwnd = self._provider.native_window_handle(cur)
                if ctype in _WINDOW_CONTAINER_TYPES and (ctype == UIA_WINDOW or hwnd > 0):
                    if not self._check_container_safe(cur):
                        return _err(
                            _fail(
                                "protected_window",
                                "blocked: protected foreground window",
                                ctype=ctype,
                            ),
                            ctype,
                        )
                    if ctype == UIA_WINDOW:
                        break
                if ctype in _FORBIDDEN_ACTIVATE_TYPES:
                    break
                if self._provider.is_enabled_status(cur).value is False:
                    return _err(
                        _fail(
                            "target_disabled",
                            f"{_UNAVAIL} (target control is disabled)",
                            ctype=ctype,
                        ),
                        ctype,
                    )

                cls_low = self._provider.class_name(cur).strip().lower()
                is_semantic = (
                    ctype in _DIRECT_ACTIVATABLE_TYPES
                    and not (ctype == UIA_EDIT and cls_low == "uiproperty")
                ) or (ctype == UIA_DOCUMENT and cls_low in _EDITOR_DOCUMENT_CLASSES)
                pattern = self._choose_pattern(cur, ctype)
                if pattern is not None and self._geometry_is_valid(
                    self._provider.bounding_rect(cur),
                    is_semantic=is_semantic,
                    ref_w=ref_w,
                    ref_h=ref_h,
                ):
                    if is_semantic:
                        return cur, owned, ctype, pattern, None
                    if fallback is None and pattern != "set_focus":
                        fallback = (cur, ctype, pattern)

                if depth >= self._max_ancestors:
                    break
                nxt, step_err = self._step_parent(cur, seen_nodes, owned)
                if step_err is not None:
                    return _err(step_err)
                if nxt is None:
                    break
                cur = nxt

            if fallback is not None:
                return fallback[0], owned, fallback[1], fallback[2], None
            return _err(
                _fail(
                    "no_pressable_target",
                    f"{_UNAVAIL} (no clickable accessibility control at target)",
                )
            )
        except BaseException:
            for handle in owned:
                self._provider.release(handle)
            raise

    def activate(self) -> Win32UIAActivationResult:
        if self._is_cancelled():
            return _fail("cancelled", "cancelled")
        if self._expected_hwnd <= 0 or self._screen_bounds[2] <= 0 or self._screen_bounds[3] <= 0:
            return _fail(
                "window_unverified", f"{_UNAVAIL} (target outside verified foreground window)"
            )
        if self._expected_window_title and self._is_protected(self._expected_window_title):
            return _fail("protected_window", "blocked: protected foreground window")
        if not self._provider.is_available():
            return _fail("unsupported_platform", f"{_UNAVAIL} (Accessibility API unavailable)")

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
                while (remaining := deadline - self._clock()) > 0.0:
                    if self._is_cancelled():
                        return _fail("cancelled", "cancelled")
                    self._sleep(min(self._init_poll_s, remaining))
                    if self._is_cancelled():
                        return _fail("cancelled", "cancelled")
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
                return err_res or _fail(
                    "no_pressable_target",
                    f"{_UNAVAIL} (no clickable accessibility control at target)",
                )

            _mark_pid_hydrated(self._pid, self._clock())
            if self._is_cancelled():
                return _fail("cancelled", "cancelled")
            _, enc_err = self._resolve_root_window_and_dims(target_node, owned)
            if enc_err is not None:
                return enc_err
            if self._before_press is not None:
                self._before_press()
            if self._is_cancelled():
                return _fail("cancelled", "cancelled")
            hr = self._provider.invoke_pattern(target_node, pattern)
            if hr < 0:
                return _fail(
                    "uia_invoke_failed",
                    f"{_UNAVAIL} (UIA activation failed, HRESULT=0x{hr & 0xFFFFFFFF:08X})",
                    ctype=target_ctype,
                    pattern=pattern,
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
        return _fail("unsupported_platform", f"{_UNAVAIL} (Accessibility API unavailable)")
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
        return _fail("uia_error", f"{_UNAVAIL} ({type(exc).__name__})")


def _is_win32_chrome_host(ct: int | None, cls_low: str) -> bool:
    return ct in (UIA_PANE, UIA_WINDOW) and cls_low.startswith("chrome_widgetwin")


def _validate_uia_text_element(
    provider: Any,
    elem: Any,
    *,
    expected_hwnd: int,
    ctype: int | None = None,
    cls_low: str | None = None,
) -> tuple[bool, str]:
    """Validate that a UIA element is an enabled, non-password text control in `expected_hwnd`."""
    if elem is None:
        return (False, "Refused Win32 text input: focused UIA control unavailable")
    if ctype is None:
        ctype = provider.control_type(elem)
    if cls_low is None:
        cls_low = provider.class_name(elem).strip().lower()
    if _is_win32_chrome_host(ctype, cls_low):
        return (
            False,
            "Refused Win32 text input: browser focused control not exposed via UIA",
        )
    if ctype is None or ctype not in _TEXT_INPUT_TYPES:
        return (False, "Refused Win32 text input on non-text control")
    pw_st = provider.is_password_status(elem)
    if pw_st.value is True or pw_st.failed:
        return (False, "Refused Win32 text input on secure password field")
    en_st = provider.is_enabled_status(elem)
    if en_st.failed or en_st.value is not True:
        return (False, "Refused Win32 text input on disabled control")
    elem_hwnd = provider.native_window_handle(elem)
    if elem_hwnd > 0 and (provider.root_window_handle(elem_hwnd) or elem_hwnd) != expected_hwnd:
        return (False, "Focused UIA element does not belong to foreground window")
    return (True, "ok")


def _acquire_uia_focused_element(
    provider: Any,
    *,
    expected_hwnd: int,
    wake_budget_s: float,
) -> tuple[Any | None, int | None, str]:
    """Fetch the focused UIA element, waking lazy Chromium/Electron trees when needed."""
    elem: Any | None = None
    try:
        _, elem = provider.focused_element()
        ctype = provider.control_type(elem) if elem is not None else None
        cls_low = provider.class_name(elem).strip().lower() if elem is not None else ""
        if (elem is None or _is_win32_chrome_host(ctype, cls_low)) and wake_budget_s > 0.0:
            _, wake_el = provider.element_from_handle(expected_hwnd)
            if wake_el is not None:
                provider.release(wake_el)
            deadline = time.monotonic() + wake_budget_s
            while time.monotonic() < deadline:
                time.sleep(0.02)
                _, next_el = provider.focused_element()
                if next_el is None:
                    continue
                if elem is not None:
                    provider.release(elem)
                elem = next_el
                ctype = provider.control_type(elem)
                cls_low = provider.class_name(elem).strip().lower()
                if not _is_win32_chrome_host(ctype, cls_low):
                    break
        return elem, ctype, cls_low
    except Exception:
        if elem is not None:
            with contextlib.suppress(Exception):
                provider.release(elem)
        raise


class Win32FocusedTextGuard:
    """Pins a verified UIA text control across replace/type steps (including shared-HWND DOM)."""

    def __init__(
        self,
        *,
        expected_hwnd: int,
        timeout_ms: int = 250,
        wake_budget_s: float = 0.14,
    ) -> None:
        self._expected_hwnd = int(expected_hwnd)
        self._timeout_ms = int(timeout_ms)
        self._wake_budget_s = float(wake_budget_s)
        self._provider: Any | None = None
        self._pinned_elem: Any | None = None

    def __enter__(self) -> Win32FocusedTextGuard:
        if sys.platform != "win32" or not win32_is_available() or self._expected_hwnd <= 0:
            return self
        try:
            prov = _Win32CTypesUIAProvider(
                connection_timeout_ms=self._timeout_ms,
                transaction_timeout_ms=max(self._timeout_ms, 400),
            )
            prov.__enter__()
            self._provider = prov
        except Exception as exc:
            self._provider = None
            raise RuntimeError(
                "Refused Win32 text input: UI Automation focus check failed"
            ) from exc
        return self

    def __exit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        self._release_pinned()
        prov = self._provider
        self._provider = None
        if prov is not None:
            with contextlib.suppress(Exception):
                prov.__exit__(exc_type, exc, tb)

    def _release_pinned(self) -> None:
        elem = self._pinned_elem
        self._pinned_elem = None
        if elem is not None and self._provider is not None:
            with contextlib.suppress(Exception):
                self._provider.release(elem)

    def acquire(self) -> tuple[bool, str]:
        if sys.platform != "win32" or not win32_is_available() or self._expected_hwnd <= 0:
            return (True, "uia_skipped")
        prov = self._provider
        if prov is None:
            return (False, "Refused Win32 text input: UI Automation focus check failed")
        self._release_pinned()
        elem: Any | None = None
        try:
            if not prov.is_available():
                return (False, "Refused Win32 text input: UI Automation unavailable")
            elem, ctype, cls_low = _acquire_uia_focused_element(
                prov,
                expected_hwnd=self._expected_hwnd,
                wake_budget_s=self._wake_budget_s,
            )
            ok, reason = _validate_uia_text_element(
                prov,
                elem,
                expected_hwnd=self._expected_hwnd,
                ctype=ctype,
                cls_low=cls_low,
            )
            if not ok:
                if elem is not None:
                    prov.release(elem)
                return (False, reason)
            self._pinned_elem = elem
            elem = None
            return (True, "ok")
        except Exception:
            if elem is not None:
                with contextlib.suppress(Exception):
                    prov.release(elem)
            self._release_pinned()
            return (False, "Refused Win32 text input: UI Automation focus check failed")

    def verify_same(self) -> tuple[bool, str]:
        if sys.platform != "win32" or not win32_is_available() or self._expected_hwnd <= 0:
            return (True, "uia_skipped")
        prov = self._provider
        if prov is None or self._pinned_elem is None:
            return (False, "Refused Win32 text input: UI Automation focus check failed")
        cur_elem: Any | None = None
        try:
            if not prov.is_available():
                return (False, "Refused Win32 text input: UI Automation unavailable")
            _, cur_elem = prov.focused_element()
            ok, reason = _validate_uia_text_element(
                prov,
                cur_elem,
                expected_hwnd=self._expected_hwnd,
            )
            if not ok:
                return (False, reason)
            is_same_fn = getattr(prov, "is_same", None)
            same = (
                bool(is_same_fn(self._pinned_elem, cur_elem))
                if callable(is_same_fn)
                else cur_elem == self._pinned_elem
            )
            if not same:
                return (False, "Focused UIA text control changed during Win32 text input")
            return (True, "ok")
        except Exception:
            return (False, "Refused Win32 text input: UI Automation focus check failed")
        finally:
            if cur_elem is not None:
                with contextlib.suppress(Exception):
                    prov.release(cur_elem)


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
        with Win32FocusedTextGuard(
            expected_hwnd=expected_hwnd,
            timeout_ms=timeout_ms,
            wake_budget_s=wake_budget_s,
        ) as guard:
            return guard.acquire()
    except Exception:
        return (False, "Refused Win32 text input: UI Automation focus check failed")
