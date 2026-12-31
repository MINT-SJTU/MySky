"""Zero-dependency macOS `AXUIElement` direct point activation (`AXPress`) via `ctypes`.

Uses macOS native `ApplicationServices` and `CoreFoundation` frameworks via `ctypes`
(zero extra third-party packages) to warm browser lazy accessibility trees on demand
and activate verified foreground targets directly via `AXPress` without moving or
warping the macOS system pointer.

Security and stability invariants:
- `activate_macos_ax_at_point` only sets browser lazy-AX flags
  (`AXEnhancedUserInterface` / `AXManualAccessibility`) on demand and invokes a single
  `AXPress` after target, window, security, and cancellation checks pass.
- Strict window binding: verifies `CGWindowID` (via optional `_AXUIElementGetWindow`) and
  `expected_window_title` before pressing (exact match when `CGWindowID` is absent;
  verified `CGWindowID` also permits browser/app title suffixes and primary transient-overlay
  segments); fails closed on mismatch or title-query IPC errors.
- Zero credential leakage: refuses `AXSecureTextField` (by role or subrole), editable text
  inputs whose `AXSubrole` query fails, and any protected/unreadable enclosing container.
- Per-handle Mach IPC timeout: applies `AXUIElementSetMessagingTimeout` to every
  `AXUIElementRef` handle returned across IPC.
"""

from __future__ import annotations

import ctypes
import math
import re
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any, Protocol

from .base import DispatchAborted

_K_CF_STRING_ENCODING_UTF8 = 0x08000100
_K_CF_NUMBER_SINT64_TYPE = 4

_K_AX_ERROR_SUCCESS = 0
_K_AX_ERROR_FAILURE = -25200
_K_AX_ERROR_CANNOT_COMPLETE = -25204
_K_AX_ERROR_ATTR_UNSUPPORTED = -25205
_K_AX_ERROR_ACTION_UNSUPPORTED = -25206
_K_AX_ERROR_NOT_IMPLEMENTED = -25208
_K_AX_ERROR_API_DISABLED = -25211
_K_AX_ERROR_NO_VALUE = -25212
_K_AX_ERROR_PARAM_ATTR_UNSUPPORTED = -25213
_K_AX_PRESS_ACTION = "AXPress"
_MISSING_AX_ERRORS: frozenset[int] = frozenset(
    {
        _K_AX_ERROR_ATTR_UNSUPPORTED,
        _K_AX_ERROR_NOT_IMPLEMENTED,
        _K_AX_ERROR_NO_VALUE,
        _K_AX_ERROR_PARAM_ATTR_UNSUPPORTED,
    }
)

_K_AX_VALUE_CGPOINT = 1
_K_AX_VALUE_CGSIZE = 2
_K_AX_VALUE_CGRECT = 3

_MAX_CFSTRING_FAST_UNITS = 2048
_MAX_CFSTRING_SLICE_UNITS = 256

_MACOS_WINDOW_ID_RE = re.compile(
    r"^(?:(?:cgwin|macos):([1-9]\d*):([1-9]\d*)|cgdesktop:([1-9]\d*))$"
)
_TITLE_APP_SEPARATORS: tuple[str, ...] = (" - ", " \u2014 ", " \u2013 ")

# Roles whose text/value/children must NEVER be read or activated under any circumstance.
_SECURE_ROLES: frozenset[str] = frozenset({"AXSecureTextField"})
_SECURE_SUBROLES: frozenset[str] = frozenset({"AXSecureTextField"})

_TEXT_INPUT_ROLES: frozenset[str] = frozenset(
    {"AXTextField", "AXTextArea", "AXComboBox", "AXSearchField"}
)

# Window/overlay container roles and subroles independently checked on BOTH title and description.
_WINDOW_CONTAINER_ROLES: frozenset[str] = frozenset(
    {"AXWindow", "AXSheet", "AXDialog", "AXPopover"}
)
_WINDOW_CONTAINER_SUBROLES: frozenset[str] = frozenset(
    {"AXDialog", "AXSystemDialog", "AXSheet", "AXPopover", "AXFloatingWindow"}
)

# Independent zero-pointer-movement AXPress activation bounds and role guards.
_MAX_PRESS_ANCESTOR_DEPTH = 8
_MAX_WINDOW_WALK_DEPTH = 64
_POINT_CONTAINMENT_TOLERANCE_PT = 4.0
_MAX_SEMANTIC_TARGET_AREA_RATIO = 0.65
_MAX_GENERIC_TARGET_AREA_RATIO = 0.35
_MAX_GENERIC_TARGET_WIDE_RATIO = 0.85
_MAX_GENERIC_TARGET_TALL_RATIO = 0.45
_CHROME_AX_INIT_BUDGET_S = 4.5
_CHROME_AX_INIT_POLL_S = 0.05
_MAX_ENHANCED_UI_PIDS = 128

_FORBIDDEN_PRESS_ROLES: frozenset[str] = frozenset(
    {
        "AXApplication",
        "AXWindow",
        "AXWebArea",
        "AXScrollArea",
        "AXSplitGroup",
        "AXSheet",
        "AXDialog",
        "AXPopover",
        "AXMenuBar",
        "AXToolbar",
    }
)

_DIRECT_PRESS_ROLES: frozenset[str] = frozenset(
    {
        "AXButton",
        "AXDisclosureTriangle",
        "AXLink",
        "AXCheckBox",
        "AXRadioButton",
        "AXTab",
        "AXPopUpButton",
        "AXMenuButton",
        "AXMenuItem",
        "AXMenuBarItem",
        "AXRow",
        "AXOutlineRow",
        "AXCell",
        "AXTextField",
        "AXSearchField",
        "AXTextArea",
        "AXComboBox",
        "AXSegmentedControl",
        "AXIncrementor",
        "AXSlider",
        "AXColorWell",
    }
)

_DIRECT_PRESS_SUBROLES: frozenset[str] = frozenset(
    {"AXSummary", "AXSwitch", "AXToggle", "AXTabButton"}
)

_ENHANCED_UI_LOCK = threading.Lock()
_ENHANCED_UI_ENABLED_AT: dict[int, float] = {}
_ENHANCED_UI_HYDRATED_PIDS: set[int] = set()
# Alias preserved for callers/tests inspecting cached enhanced-UI PIDs.
_ENHANCED_UI_PIDS = _ENHANCED_UI_ENABLED_AT


def _clear_enhanced_ui_cache() -> None:
    """Clear cached per-PID AXEnhancedUserInterface state (primarily for deterministic tests)."""
    with _ENHANCED_UI_LOCK:
        _ENHANCED_UI_ENABLED_AT.clear()
        _ENHANCED_UI_HYDRATED_PIDS.clear()


def _record_enhanced_ui_locked(pid: int, enabled_at: float, *, hydrated: bool = False) -> None:
    if len(_ENHANCED_UI_ENABLED_AT) >= _MAX_ENHANCED_UI_PIDS and pid not in _ENHANCED_UI_ENABLED_AT:
        _ENHANCED_UI_ENABLED_AT.clear()
        _ENHANCED_UI_HYDRATED_PIDS.clear()
    _ENHANCED_UI_ENABLED_AT[pid] = enabled_at
    if hydrated:
        _ENHANCED_UI_HYDRATED_PIDS.add(pid)


def _mark_pid_hydrated(pid: int, now: float) -> None:
    with _ENHANCED_UI_LOCK:
        if (
            len(_ENHANCED_UI_ENABLED_AT) >= _MAX_ENHANCED_UI_PIDS
            and pid not in _ENHANCED_UI_ENABLED_AT
        ):
            _ENHANCED_UI_ENABLED_AT.clear()
            _ENHANCED_UI_HYDRATED_PIDS.clear()
        _ENHANCED_UI_ENABLED_AT.setdefault(pid, now)
        _ENHANCED_UI_HYDRATED_PIDS.add(pid)


def _enable_enhanced_ui_on_app(
    provider: AXActionProvider,
    app_node: Any,
    pid: int,
    *,
    clock: Callable[[], float] = time.monotonic,
) -> tuple[bool, float | None]:
    """Enable Chrome/Chromium/Electron lazy AX tree once per PID and track hydration state.

    Returns `(hydration_pending, enabled_at)`. Real Google Chrome on macOS commonly flips
    `AXEnhancedUserInterface` from `False` to `True` while returning `-25208`
    (`kAXErrorNotImplemented`), so we post-read both attributes to confirm activation.
    """
    with _ENHANCED_UI_LOCK:
        if pid in _ENHANCED_UI_HYDRATED_PIDS:
            return (False, None)
        prior_enabled_at = _ENHANCED_UI_ENABLED_AT.get(pid)
    if prior_enabled_at is not None:
        return (True, prior_enabled_at)

    cur_enh = provider.bool_attr(app_node, "AXEnhancedUserInterface")
    cur_man = provider.bool_attr(app_node, "AXManualAccessibility")
    now = clock()
    if cur_enh is True or cur_man is True:
        with _ENHANCED_UI_LOCK:
            _record_enhanced_ui_locked(pid, now, hydrated=True)
        return (False, None)

    err_enh = provider.set_bool_attr(app_node, "AXEnhancedUserInterface", True)
    err_man = provider.set_bool_attr(app_node, "AXManualAccessibility", True)
    post_enh = provider.bool_attr(app_node, "AXEnhancedUserInterface")
    post_man = provider.bool_attr(app_node, "AXManualAccessibility")
    now = clock()
    enabled = (
        err_enh == _K_AX_ERROR_SUCCESS
        or err_man == _K_AX_ERROR_SUCCESS
        or post_enh is True
        or post_man is True
    )
    with _ENHANCED_UI_LOCK:
        _record_enhanced_ui_locked(pid, now, hydrated=not enabled)
    if enabled:
        return (True, now)
    return (False, None)


def warm_ax_for_pid_from_provider(
    provider: AXActionProvider,
    pid: int,
    *,
    timeout_ms: int = 40,
    clock: Callable[[], float] = time.monotonic,
) -> bool:
    """Best-effort one-shot lazy AX warm-up for `pid` using `provider`."""
    if pid <= 0:
        return False
    with _ENHANCED_UI_LOCK:
        if pid in _ENHANCED_UI_HYDRATED_PIDS or pid in _ENHANCED_UI_ENABLED_AT:
            return False
    if not provider.is_trusted():
        return False
    ipc_timeout_s = max(0.01, min(timeout_ms / 1000.0, 0.1))
    app_node = provider.app_element(pid, ipc_timeout_s=ipc_timeout_s)
    if app_node is None:
        return False
    try:
        pending, _ = _enable_enhanced_ui_on_app(provider, app_node, pid, clock=clock)
        return pending
    finally:
        provider.release(app_node)


class _CGPoint(ctypes.Structure):
    _fields_ = (("x", ctypes.c_double), ("y", ctypes.c_double))


class _CGSize(ctypes.Structure):
    _fields_ = (("width", ctypes.c_double), ("height", ctypes.c_double))


class _CGRect(ctypes.Structure):
    _fields_ = (("origin", _CGPoint), ("size", _CGSize))


class _CFRange(ctypes.Structure):
    _fields_ = (("location", ctypes.c_ssize_t), ("length", ctypes.c_ssize_t))


@dataclass(frozen=True)
class AttrResult:
    """Status-aware AX string attribute result distinguishing missing from IPC/API errors."""

    value: str = ""
    ok: bool = True
    missing: bool = False
    error_code: int = field(default=0, compare=False)

    @property
    def failed(self) -> bool:
        return not self.ok and not self.missing


@dataclass(frozen=True)
class ElementAttrResult:
    """Status-aware AX element attribute result distinguishing missing from IPC/type errors."""

    value: Any | None = None
    ok: bool = True
    missing: bool = False
    error_code: int = field(default=0, compare=False)

    @property
    def failed(self) -> bool:
        return not self.ok and not self.missing


@dataclass(frozen=True)
class AXActivationResult:
    """Result of direct zero-pointer-movement macOS Accessibility `AXPress` activation."""

    ok: bool
    reason_code: str = "ok"
    detail: str = ""
    role: str = ""
    subrole: str = ""
    ax_error: int = 0
    ancestors_verified_safe: bool = False
    hit_window_id: int | None = None


class AXActionProvider(Protocol):
    """Accessibility provider contract supporting hit-testing and `AXPress` activation."""

    def is_trusted(self) -> bool: ...

    def supports_window_id(self) -> bool: ...

    def window_id(self, node: Any) -> int | None: ...

    def app_element(self, pid: int, *, ipc_timeout_s: float) -> Any | None: ...

    def focused_window(self, app_node: Any) -> Any | None: ...

    def role(self, node: Any) -> str: ...

    def subrole_status(self, node: Any) -> AttrResult: ...

    def title_status(self, node: Any) -> AttrResult: ...

    def description_status(self, node: Any) -> AttrResult: ...

    def is_enabled(self, node: Any) -> bool | None: ...

    def frame(self, node: Any) -> tuple[float, float, float, float] | None: ...

    def is_same(self, a: Any, b: Any) -> bool: ...

    def release(self, node: Any) -> None: ...

    def supports_point_activation(self) -> bool: ...

    def element_at_position(self, app_node: Any, x: float, y: float) -> tuple[int, Any | None]: ...

    def parent(self, node: Any) -> Any | None: ...

    def parent_status(self, node: Any) -> ElementAttrResult: ...

    def window_of(self, node: Any) -> Any | None: ...

    def action_names(self, node: Any) -> tuple[str, ...]: ...

    def perform_action(self, node: Any, action_name: str) -> int: ...

    def bool_attr(self, node: Any, attr_name: str) -> bool | None: ...

    def set_bool_attr(self, node: Any, attr_name: str, value: bool) -> int: ...


def parse_macos_window_identity(window_id: str) -> tuple[int, int | None] | None:
    """Extract `(pid, cg_window_id_or_none)` from a MySky macOS `window_id`."""
    match = _MACOS_WINDOW_ID_RE.fullmatch((window_id or "").strip())
    if not match:
        return None
    if match.group(1) is not None and match.group(2) is not None:
        return (int(match.group(1)), int(match.group(2)))
    if match.group(3) is not None:
        return (int(match.group(3)), None)
    return None


def _title_matches_expected(
    ax_title: str,
    expected_title: str,
    *,
    allow_app_suffix: bool = False,
) -> bool:
    """Match an AX window title against `expected_title`.

    Requires strict exact equality unless `allow_app_suffix=True` (only after `CGWindowID`
    is verified), in which case browser/app suffixes (`" - "`, `" \u2014 "`, `" \u2013 "`) and the
    primary segment of `desktop.py`'s same-PID transient-overlay join (`"Main | Overlay"`)
    are also accepted.
    """
    actual = ax_title.strip()
    expected = expected_title.strip()
    if not expected or not actual:
        return False
    if actual == expected:
        return True
    if not allow_app_suffix:
        return False
    if any(actual.startswith(f"{expected}{sep}") for sep in _TITLE_APP_SEPARATORS):
        return True
    if " | " in expected:
        primary = expected.split(" | ", 1)[0].strip()
        if primary and (
            actual == primary
            or any(actual.startswith(f"{primary}{sep}") for sep in _TITLE_APP_SEPARATORS)
        ):
            return True
    return False


def _frame_contains_point(
    rect: tuple[float, float, float, float],
    x_pt: float,
    y_pt: float,
    *,
    tolerance: float = _POINT_CONTAINMENT_TOLERANCE_PT,
) -> bool:
    ex, ey, ew, eh = rect
    if not all(math.isfinite(v) for v in (ex, ey, ew, eh)):
        return False
    if ew <= 0.0 or eh <= 0.0:
        return False
    return (ex - tolerance) <= x_pt <= (ex + ew + tolerance) and (ey - tolerance) <= y_pt <= (
        ey + eh + tolerance
    )


def _is_oversized_press_target(
    rect: tuple[float, float, float, float],
    *,
    is_semantic: bool,
    ref_w: float,
    ref_h: float,
) -> bool:
    _, _, ew, eh = rect
    if not all(math.isfinite(v) for v in (ew, eh, ref_w, ref_h)):
        return True
    if ew <= 0.0 or eh <= 0.0 or ref_w <= 0.0 or ref_h <= 0.0:
        return True
    elem_area = ew * eh
    ref_area = ref_w * ref_h
    if is_semantic:
        return elem_area > (ref_area * _MAX_SEMANTIC_TARGET_AREA_RATIO)
    if elem_area > (ref_area * _MAX_GENERIC_TARGET_AREA_RATIO):
        return True
    return ew >= (ref_w * _MAX_GENERIC_TARGET_WIDE_RATIO) and eh >= (
        ref_h * _MAX_GENERIC_TARGET_TALL_RATIO
    )


class _AXPointActivator:
    """Resolve and activate a visible macOS UI control at `(x_pt, y_pt)` via single `AXPress`."""

    def __init__(
        self,
        provider: AXActionProvider,
        *,
        pid: int,
        x_pt: float,
        y_pt: float,
        screen_bounds: tuple[int, int, int, int],
        expected_window_id: int | None = None,
        expected_window_title: str = "",
        timeout_ms: int = 120,
        max_ancestors: int = _MAX_PRESS_ANCESTOR_DEPTH,
        ax_init_budget_s: float | None = None,
        ax_init_poll_s: float | None = None,
        is_protected_title: Callable[[str], bool] | None = None,
        is_cancelled: Callable[[], bool] | None = None,
        before_press: Callable[[], None] | None = None,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._provider = provider
        self._pid = pid
        self._x_pt = float(x_pt)
        self._y_pt = float(y_pt)
        self._screen_bounds = screen_bounds
        self._expected_window_id = expected_window_id
        self._expected_window_title = (expected_window_title or "").strip()
        self._timeout_ms = timeout_ms
        self._max_ancestors = max(0, min(16, int(max_ancestors)))
        raw_budget = _CHROME_AX_INIT_BUDGET_S if ax_init_budget_s is None else ax_init_budget_s
        raw_poll = _CHROME_AX_INIT_POLL_S if ax_init_poll_s is None else ax_init_poll_s
        self._ax_init_budget_s = max(0.0, float(raw_budget))
        self._ax_init_poll_s = max(0.005, float(raw_poll))
        self._is_protected_title = is_protected_title
        self._is_cancelled_cb = is_cancelled
        self._before_press = before_press
        self._clock = clock
        self._sleep = sleep

    def _is_cancelled(self) -> bool:
        return bool(self._is_cancelled_cb is not None and self._is_cancelled_cb())

    def _is_protected(self, text: str) -> bool:
        return bool(
            text and self._is_protected_title is not None and self._is_protected_title(text)
        )

    def _check_container_safe(self, node: Any) -> tuple[bool, AttrResult]:
        """Independently check BOTH `AXTitle` and `AXDescription` (fail-closed on IPC error)."""
        title_res = self._provider.title_status(node)
        desc_res = self._provider.description_status(node)
        if title_res.failed or desc_res.failed:
            return (False, title_res)
        if self._is_protected(title_res.value) or self._is_protected(desc_res.value):
            return (False, title_res)
        return (True, title_res)

    def _geometry_is_valid(
        self,
        rect: tuple[float, float, float, float] | None,
        *,
        is_semantic: bool,
        ref_w: float,
        ref_h: float,
    ) -> bool:
        if rect is None:
            return is_semantic
        if not _frame_contains_point(rect, self._x_pt, self._y_pt):
            return False
        return not _is_oversized_press_target(
            rect, is_semantic=is_semantic, ref_w=ref_w, ref_h=ref_h
        )

    def _parent_status(self, node: Any) -> ElementAttrResult:
        fn = getattr(self._provider, "parent_status", None)
        if callable(fn):
            res = fn(node)
            if isinstance(res, ElementAttrResult):
                return res
        nxt = self._provider.parent(node)
        if nxt is None:
            return ElementAttrResult(value=None, ok=False, missing=True)
        return ElementAttrResult(value=nxt, ok=True, missing=False)

    def _node_is_enabled(self, node: Any) -> bool | None:
        if isinstance(self._provider, _MacOSCTypesAXProvider):
            return self._provider.is_enabled(node)
        val = self._provider.is_enabled(node)
        if val is False:
            return False
        bval = self._provider.bool_attr(node, "AXEnabled")
        if bval is False:
            return False
        return val if val is not None else bval

    def _find_owning_window(
        self,
        app_node: Any,
        hit_elem: Any,
        hit_wid: int | None,
        owned: list[Any],
    ) -> Any | None:
        win = self._provider.window_of(hit_elem)
        if win is not None:
            owned.append(win)
            return win
        if self._provider.role(hit_elem) == "AXWindow":
            return hit_elem
        cur = hit_elem
        visited: list[Any] = [hit_elem]
        for _ in range(_MAX_WINDOW_WALK_DEPTH):
            if self._is_cancelled():
                return None
            parent_res = self._parent_status(cur)
            if parent_res.failed or parent_res.value is None:
                break
            nxt = parent_res.value
            owned.append(nxt)
            if any(self._provider.is_same(nxt, seen) for seen in visited):
                break
            visited.append(nxt)
            if self._provider.role(nxt) == "AXWindow":
                return nxt
            cur = nxt
        if self._expected_window_id is not None and hit_wid == self._expected_window_id:
            focused = self._provider.focused_window(app_node)
            if focused is not None:
                owned.append(focused)
                if self._provider.window_id(focused) == self._expected_window_id:
                    return focused
        return None

    def _window_unverified_after_security_check(
        self,
        hit_elem: Any,
        owned: list[Any],
        *,
        hit_wid: int | None,
        win_wid: int | None,
    ) -> AXActivationResult:
        observed_wids: list[int] = [wid for wid in (hit_wid, win_wid) if wid is not None]
        sec_err = self._verify_enclosing_containers_safe(
            hit_elem,
            owned,
            check_disabled=False,
            include_self=True,
            require_expected_window_id=False,
            observed_window_ids=observed_wids,
        )
        if sec_err is not None:
            return sec_err
        unique_wids = set(observed_wids)
        verified_wid = next(iter(unique_wids)) if len(unique_wids) == 1 else None
        return AXActivationResult(
            ok=False,
            reason_code="window_unverified",
            detail=(
                "blocked: macOS independent activation unavailable "
                "(target outside verified foreground window)"
            ),
            ancestors_verified_safe=verified_wid is not None,
            hit_window_id=verified_wid,
        )

    def _verify_hit_window(
        self,
        app_node: Any,
        hit_elem: Any,
        owned: list[Any],
    ) -> tuple[tuple[float, float] | None, AXActivationResult | None]:
        hit_wid = self._provider.window_id(hit_elem)
        hit_win = self._find_owning_window(app_node, hit_elem, hit_wid, owned)
        if self._is_cancelled():
            return None, AXActivationResult(ok=False, reason_code="cancelled", detail="cancelled")

        win_title_res = AttrResult(value="", ok=False, missing=True)
        if hit_win is not None:
            win_safe, win_title_res = self._check_container_safe(hit_win)
            if not win_safe:
                return None, AXActivationResult(
                    ok=False,
                    reason_code="protected_window",
                    detail="blocked: protected foreground window",
                )

        win_wid = self._provider.window_id(hit_win) if hit_win is not None else None
        wid_matched = False
        if self._expected_window_id is not None:
            if (
                (hit_wid is not None and hit_wid != self._expected_window_id)
                or (win_wid is not None and win_wid != self._expected_window_id)
                or (hit_wid is None and win_wid is None)
            ):
                return None, self._window_unverified_after_security_check(
                    hit_elem, owned, hit_wid=hit_wid, win_wid=win_wid
                )
            wid_matched = True

        if self._expected_window_title and (
            hit_win is None
            or not (
                win_title_res.ok
                and _title_matches_expected(
                    win_title_res.value,
                    self._expected_window_title,
                    allow_app_suffix=wid_matched,
                )
            )
        ):
            return None, self._window_unverified_after_security_check(
                hit_elem, owned, hit_wid=hit_wid, win_wid=win_wid
            )

        ref_w = float(self._screen_bounds[2])
        ref_h = float(self._screen_bounds[3])
        if hit_win is not None:
            win_frame = self._provider.frame(hit_win)
            if win_frame is not None and win_frame[2] > 0.0 and win_frame[3] > 0.0:
                ref_w, ref_h = win_frame[2], win_frame[3]
        return (ref_w, ref_h), None

    def _resolve_target_once(
        self, app_node: Any
    ) -> tuple[Any | None, list[Any], str, str, AXActivationResult | None]:
        owned: list[Any] = []
        try:
            if self._is_cancelled():
                return (
                    None,
                    owned,
                    "",
                    "",
                    AXActivationResult(ok=False, reason_code="cancelled", detail="cancelled"),
                )
            err, hit_elem = self._provider.element_at_position(app_node, self._x_pt, self._y_pt)
            if hit_elem is not None:
                owned.append(hit_elem)
            if self._is_cancelled():
                return (
                    None,
                    owned,
                    "",
                    "",
                    AXActivationResult(ok=False, reason_code="cancelled", detail="cancelled"),
                )
            if err == _K_AX_ERROR_API_DISABLED:
                return (
                    None,
                    owned,
                    "",
                    "",
                    AXActivationResult(
                        ok=False,
                        reason_code="permission_denied",
                        detail=(
                            "blocked: macOS independent activation unavailable "
                            f"(Accessibility API disabled, AXError={err})"
                        ),
                        ax_error=err,
                    ),
                )
            if err != _K_AX_ERROR_SUCCESS or hit_elem is None:
                return (
                    None,
                    owned,
                    "",
                    "",
                    AXActivationResult(
                        ok=False,
                        reason_code="no_pressable_target",
                        detail=(
                            "blocked: macOS independent activation unavailable "
                            "(no accessibility element at target)"
                        ),
                        ax_error=err,
                    ),
                )

            ref_dims, win_err = self._verify_hit_window(app_node, hit_elem, owned)
            if win_err is not None or ref_dims is None:
                return (None, owned, "", "", win_err)
            ref_w, ref_h = ref_dims

            current: Any = hit_elem
            seen_nodes: list[Any] = [hit_elem]
            fallback_node: Any | None = None
            fallback_role = ""
            fallback_subrole = ""

            for depth in range(self._max_ancestors + 1):
                if self._is_cancelled():
                    return (
                        None,
                        owned,
                        "",
                        "",
                        AXActivationResult(ok=False, reason_code="cancelled", detail="cancelled"),
                    )
                ax_role = self._provider.role(current)
                if not ax_role:
                    return (
                        None,
                        owned,
                        "",
                        "",
                        AXActivationResult(
                            ok=False,
                            reason_code="protected_window",
                            detail="blocked: protected foreground window",
                        ),
                    )
                sub_res = self._provider.subrole_status(current)
                if (
                    ax_role in _SECURE_ROLES
                    or sub_res.value in _SECURE_SUBROLES
                    or (ax_role in _TEXT_INPUT_ROLES and sub_res.failed)
                ):
                    return (
                        None,
                        owned,
                        ax_role,
                        sub_res.value,
                        AXActivationResult(
                            ok=False,
                            reason_code="secure_field",
                            detail=(
                                "blocked: macOS independent activation refused on secure text field"
                            ),
                            role=ax_role,
                            subrole=sub_res.value,
                        ),
                    )
                if sub_res.failed:
                    return (
                        None,
                        owned,
                        ax_role,
                        "",
                        AXActivationResult(
                            ok=False,
                            reason_code="protected_window",
                            detail="blocked: protected foreground window",
                            role=ax_role,
                        ),
                    )
                if (
                    ax_role in _WINDOW_CONTAINER_ROLES
                    or sub_res.value in _WINDOW_CONTAINER_SUBROLES
                ):
                    safe, _ = self._check_container_safe(current)
                    if not safe:
                        return (
                            None,
                            owned,
                            ax_role,
                            sub_res.value,
                            AXActivationResult(
                                ok=False,
                                reason_code="protected_window",
                                detail="blocked: protected foreground window",
                                role=ax_role,
                                subrole=sub_res.value,
                            ),
                        )
                    break
                if ax_role in _FORBIDDEN_PRESS_ROLES:
                    break

                if self._node_is_enabled(current) is False:
                    enclosing_err = self._verify_enclosing_containers_safe(
                        hit_elem, owned, check_disabled=False
                    )
                    if enclosing_err is not None:
                        return (None, owned, ax_role, sub_res.value, enclosing_err)
                    return (
                        None,
                        owned,
                        ax_role,
                        sub_res.value,
                        AXActivationResult(
                            ok=False,
                            reason_code="target_disabled",
                            detail=(
                                "blocked: macOS independent activation unavailable "
                                "(target control is disabled)"
                            ),
                            role=ax_role,
                            subrole=sub_res.value,
                            ancestors_verified_safe=True,
                        ),
                    )

                is_semantic = (
                    ax_role in _DIRECT_PRESS_ROLES or sub_res.value in _DIRECT_PRESS_SUBROLES
                )
                actions = self._provider.action_names(current)
                has_press = _K_AX_PRESS_ACTION in actions
                if has_press:
                    rect = self._provider.frame(current)
                    if self._geometry_is_valid(
                        rect, is_semantic=is_semantic, ref_w=ref_w, ref_h=ref_h
                    ):
                        if is_semantic:
                            return (current, owned, ax_role, sub_res.value, None)
                        if fallback_node is None:
                            fallback_node = current
                            fallback_role = ax_role
                            fallback_subrole = sub_res.value

                if depth >= self._max_ancestors:
                    break
                parent_res = self._parent_status(current)
                if parent_res.failed:
                    return (
                        None,
                        owned,
                        "",
                        "",
                        AXActivationResult(
                            ok=False,
                            reason_code="protected_window",
                            detail="blocked: protected foreground window",
                        ),
                    )
                nxt = parent_res.value
                if nxt is None:
                    break
                owned.append(nxt)
                if any(self._provider.is_same(nxt, seen) for seen in seen_nodes):
                    return (
                        None,
                        owned,
                        "",
                        "",
                        AXActivationResult(
                            ok=False,
                            reason_code="protected_window",
                            detail="blocked: protected foreground window",
                        ),
                    )
                seen_nodes.append(nxt)
                current = nxt

            if fallback_node is not None:
                return (fallback_node, owned, fallback_role, fallback_subrole, None)
            enclosing_err = self._verify_enclosing_containers_safe(
                hit_elem, owned, check_disabled=False
            )
            if enclosing_err is not None:
                return (None, owned, "", "", enclosing_err)
            return (
                None,
                owned,
                "",
                "",
                AXActivationResult(
                    ok=False,
                    reason_code="no_pressable_target",
                    detail=(
                        "blocked: macOS independent activation unavailable "
                        "(no clickable accessibility control at target)"
                    ),
                    ancestors_verified_safe=True,
                ),
            )
        except BaseException:
            for handle in owned:
                self._provider.release(handle)
            raise

    def _verify_enclosing_containers_safe(
        self,
        target_node: Any,
        owned: list[Any],
        *,
        check_disabled: bool = True,
        include_self: bool = False,
        require_expected_window_id: bool = True,
        observed_window_ids: list[int] | None = None,
    ) -> AXActivationResult | None:
        """Walk `target_node` (optional) and ancestors to a verified `AXWindow`/`AXApplication`.

        Fails closed on parent IPC/type errors, cycles, truncated chains, missing root boundary,
        secure fields, and protected containers. When `check_disabled=True`, records the first
        disabled ancestor but still finishes walking to the root so any higher secure field or
        protected container always takes precedence over `target_disabled`.
        """
        if self._is_cancelled():
            return AXActivationResult(ok=False, reason_code="cancelled", detail="cancelled")

        disabled_err: AXActivationResult | None = None

        def _check_node(node: Any, *, is_self: bool) -> tuple[bool, AXActivationResult | None]:
            nonlocal disabled_err
            ax_role = self._provider.role(node)
            if not ax_role:
                return (
                    False,
                    AXActivationResult(
                        ok=False,
                        reason_code="protected_window",
                        detail="blocked: protected foreground window",
                    ),
                )
            sub_res = self._provider.subrole_status(node)
            if (
                ax_role in _SECURE_ROLES
                or sub_res.value in _SECURE_SUBROLES
                or (ax_role in _TEXT_INPUT_ROLES and sub_res.failed)
            ):
                return (
                    False,
                    AXActivationResult(
                        ok=False,
                        reason_code="secure_field",
                        detail="blocked: macOS independent activation refused on secure text field",
                        role=ax_role,
                        subrole=sub_res.value,
                    ),
                )
            if sub_res.failed:
                return (
                    False,
                    AXActivationResult(
                        ok=False,
                        reason_code="protected_window",
                        detail="blocked: protected foreground window",
                        role=ax_role,
                    ),
                )
            if ax_role in _WINDOW_CONTAINER_ROLES or sub_res.value in _WINDOW_CONTAINER_SUBROLES:
                safe, _ = self._check_container_safe(node)
                if not safe:
                    return (
                        False,
                        AXActivationResult(
                            ok=False,
                            reason_code="protected_window",
                            detail="blocked: protected foreground window",
                            role=ax_role,
                            subrole=sub_res.value,
                        ),
                    )
                if ax_role == "AXWindow":
                    node_wid: int | None = None
                    if observed_window_ids is not None or (
                        require_expected_window_id and self._expected_window_id is not None
                    ):
                        node_wid = self._provider.window_id(node)
                    if observed_window_ids is not None and node_wid is not None:
                        observed_window_ids.append(node_wid)
                    if (
                        require_expected_window_id
                        and self._expected_window_id is not None
                        and node_wid is not None
                        and node_wid != self._expected_window_id
                    ):
                        return (
                            False,
                            AXActivationResult(
                                ok=False,
                                reason_code="protected_window",
                                detail="blocked: protected foreground window",
                                role=ax_role,
                                subrole=sub_res.value,
                            ),
                        )
            if ax_role == "AXApplication":
                safe, _ = self._check_container_safe(node)
                if not safe:
                    return (
                        False,
                        AXActivationResult(
                            ok=False,
                            reason_code="protected_window",
                            detail="blocked: protected foreground window",
                            role=ax_role,
                            subrole=sub_res.value,
                        ),
                    )
                return (True, None)
            if (
                not is_self
                and check_disabled
                and disabled_err is None
                and self._node_is_enabled(node) is False
            ):
                disabled_err = AXActivationResult(
                    ok=False,
                    reason_code="target_disabled",
                    detail=(
                        "blocked: macOS independent activation unavailable "
                        "(target control is disabled)"
                    ),
                    role=ax_role,
                    subrole=sub_res.value,
                    ancestors_verified_safe=True,
                )
            return (ax_role == "AXWindow", None)

        target_role = ""
        if include_self:
            self_root, self_err = _check_node(target_node, is_self=True)
            if self_err is not None:
                return self_err
            if self_root:
                return None
        else:
            target_role = self._provider.role(target_node)
            if target_role == "AXApplication":
                return None

        cur = target_node
        visited: list[Any] = [target_node]
        reached_root = False
        for _ in range(_MAX_WINDOW_WALK_DEPTH):
            if self._is_cancelled():
                return AXActivationResult(ok=False, reason_code="cancelled", detail="cancelled")
            parent_res = self._parent_status(cur)
            if parent_res.failed:
                return AXActivationResult(
                    ok=False,
                    reason_code="protected_window",
                    detail="blocked: protected foreground window",
                )
            nxt = parent_res.value
            if nxt is None:
                if target_role == "AXWindow" and cur is target_node:
                    reached_root = True
                break
            owned.append(nxt)
            if any(self._provider.is_same(nxt, seen) for seen in visited):
                return AXActivationResult(
                    ok=False,
                    reason_code="protected_window",
                    detail="blocked: protected foreground window",
                )
            visited.append(nxt)
            is_root, node_err = _check_node(nxt, is_self=False)
            if node_err is not None:
                return node_err
            if is_root:
                reached_root = True
                break
            cur = nxt
        if not reached_root:
            return AXActivationResult(
                ok=False,
                reason_code="protected_window",
                detail="blocked: protected foreground window",
            )
        return disabled_err

    def _maybe_enable_enhanced_ui(self, app_node: Any) -> tuple[bool, float | None]:
        """Enable Chrome/Chromium/Electron lazy AX tree once per PID and track hydration state."""
        return _enable_enhanced_ui_on_app(self._provider, app_node, self._pid, clock=self._clock)

    def activate(self) -> AXActivationResult:
        if self._is_cancelled():
            return AXActivationResult(ok=False, reason_code="cancelled", detail="cancelled")
        if (
            self._pid <= 0
            or not (math.isfinite(self._x_pt) and math.isfinite(self._y_pt))
            or self._screen_bounds[2] <= 0
            or self._screen_bounds[3] <= 0
        ):
            return AXActivationResult(
                ok=False,
                reason_code="window_unverified",
                detail=(
                    "blocked: macOS independent activation unavailable "
                    "(target outside verified foreground window)"
                ),
            )
        if self._expected_window_title and self._is_protected(self._expected_window_title):
            return AXActivationResult(
                ok=False,
                reason_code="protected_window",
                detail="blocked: protected foreground window",
            )
        if not self._provider.is_trusted():
            return AXActivationResult(
                ok=False,
                reason_code="ax_not_trusted",
                detail=(
                    "blocked: macOS independent activation unavailable "
                    "(Accessibility permission not granted)"
                ),
            )
        if not self._provider.supports_point_activation():
            return AXActivationResult(
                ok=False,
                reason_code="unsupported_platform",
                detail=(
                    "blocked: macOS independent activation unavailable "
                    "(Accessibility API unavailable)"
                ),
            )
        if self._expected_window_id is not None and not self._provider.supports_window_id():
            return AXActivationResult(
                ok=False,
                reason_code="window_unverified",
                detail=(
                    "blocked: macOS independent activation unavailable "
                    "(target outside verified foreground window)"
                ),
            )

        ipc_timeout_s = max(0.02, min(self._timeout_ms / 1000.0, 0.25))
        app_node = self._provider.app_element(self._pid, ipc_timeout_s=ipc_timeout_s)
        if app_node is None:
            return AXActivationResult(
                ok=False,
                reason_code="window_unverified",
                detail=(
                    "blocked: macOS independent activation unavailable "
                    "(target outside verified foreground window)"
                ),
            )

        owned: list[Any] = []
        try:
            app_safe, _ = self._check_container_safe(app_node)
            if not app_safe:
                return AXActivationResult(
                    ok=False,
                    reason_code="protected_window",
                    detail="blocked: protected foreground window",
                )

            (
                target_node,
                owned,
                target_role,
                target_subrole,
                err_res,
            ) = self._resolve_target_once(app_node)

            if (
                target_node is None
                and err_res is not None
                and err_res.reason_code == "no_pressable_target"
                and self._ax_init_budget_s > 0.0
            ):
                pending, enabled_at = self._maybe_enable_enhanced_ui(app_node)
                if pending and enabled_at is not None:
                    now = self._clock()
                    eff_enabled_at = min(enabled_at, now)
                    deadline = eff_enabled_at + self._ax_init_budget_s
                    if now >= deadline:
                        _mark_pid_hydrated(self._pid, now)
                    else:
                        while self._clock() < deadline:
                            if self._is_cancelled():
                                return AXActivationResult(
                                    ok=False, reason_code="cancelled", detail="cancelled"
                                )
                            remaining = deadline - self._clock()
                            if remaining <= 0.0:
                                break
                            self._sleep(min(self._ax_init_poll_s, remaining))
                            if self._is_cancelled():
                                return AXActivationResult(
                                    ok=False, reason_code="cancelled", detail="cancelled"
                                )
                            if self._before_press is not None:
                                self._before_press()
                            for handle in owned:
                                self._provider.release(handle)
                            owned = []
                            (
                                target_node,
                                owned,
                                target_role,
                                target_subrole,
                                err_res,
                            ) = self._resolve_target_once(app_node)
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
                return err_res or AXActivationResult(
                    ok=False,
                    reason_code="no_pressable_target",
                    detail=(
                        "blocked: macOS independent activation unavailable "
                        "(no clickable accessibility control at target)"
                    ),
                )
            _mark_pid_hydrated(self._pid, self._clock())
            if self._is_cancelled():
                return AXActivationResult(ok=False, reason_code="cancelled", detail="cancelled")
            enclosing_err = self._verify_enclosing_containers_safe(target_node, owned)
            if enclosing_err is not None:
                return enclosing_err
            if self._before_press is not None:
                self._before_press()
            if self._is_cancelled():
                return AXActivationResult(ok=False, reason_code="cancelled", detail="cancelled")
            press_err = self._provider.perform_action(target_node, _K_AX_PRESS_ACTION)
            if press_err == _K_AX_ERROR_API_DISABLED:
                return AXActivationResult(
                    ok=False,
                    reason_code="permission_denied",
                    detail=(
                        "blocked: macOS independent activation unavailable "
                        f"(Accessibility API disabled, AXError={press_err})"
                    ),
                    role=target_role,
                    subrole=target_subrole,
                    ax_error=press_err,
                )
            if press_err != _K_AX_ERROR_SUCCESS:
                return AXActivationResult(
                    ok=False,
                    reason_code="ax_press_failed",
                    detail=(
                        "blocked: macOS independent activation unavailable "
                        f"(AXPress failed, AXError={press_err})"
                    ),
                    role=target_role,
                    subrole=target_subrole,
                    ax_error=press_err,
                    ancestors_verified_safe=(press_err == _K_AX_ERROR_ACTION_UNSUPPORTED),
                )
            return AXActivationResult(
                ok=True,
                reason_code="ok",
                detail="ok",
                role=target_role,
                subrole=target_subrole,
            )
        finally:
            for handle in owned:
                self._provider.release(handle)
            self._provider.release(app_node)


def activate_ax_at_point_from_provider(
    provider: AXActionProvider,
    *,
    pid: int,
    x_pt: float,
    y_pt: float,
    screen_bounds: tuple[int, int, int, int],
    expected_window_id: int | None = None,
    expected_window_title: str = "",
    timeout_ms: int = 120,
    max_ancestors: int = _MAX_PRESS_ANCESTOR_DEPTH,
    ax_init_budget_s: float | None = None,
    ax_init_poll_s: float | None = None,
    is_protected_title: Callable[[str], bool] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    before_press: Callable[[], None] | None = None,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> AXActivationResult:
    """Resolve and invoke a single `AXPress` on the verified target at `(x_pt, y_pt)`."""
    return _AXPointActivator(
        provider,
        pid=pid,
        x_pt=x_pt,
        y_pt=y_pt,
        screen_bounds=screen_bounds,
        expected_window_id=expected_window_id,
        expected_window_title=expected_window_title,
        timeout_ms=timeout_ms,
        max_ancestors=max_ancestors,
        ax_init_budget_s=ax_init_budget_s,
        ax_init_poll_s=ax_init_poll_s,
        is_protected_title=is_protected_title,
        is_cancelled=is_cancelled,
        before_press=before_press,
        clock=clock,
        sleep=sleep,
    ).activate()


class _MacOSCTypesAXProvider:
    """Zero-dependency `ctypes` binding to macOS `ApplicationServices` and `CoreFoundation`."""

    _CF_PATH = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
    _AS_PATH = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"

    def __init__(self, *, cf_lib: Any | None = None, as_lib: Any | None = None) -> None:
        self._cf = cf_lib if cf_lib is not None else ctypes.CDLL(self._CF_PATH)
        self._as = as_lib if as_lib is not None else ctypes.CDLL(self._AS_PATH)
        self._has_get_window = False
        self._has_element_at_pos = False
        self._has_action_names = False
        self._has_perform_action = False
        self._has_set_attr = False
        self._bind_signatures()
        self._cf_string_type_id = int(self._cf.CFStringGetTypeID())
        self._cf_array_type_id = int(self._cf.CFArrayGetTypeID())
        self._cf_bool_type_id = int(self._cf.CFBooleanGetTypeID())
        self._cf_number_type_id = int(self._cf.CFNumberGetTypeID())
        self._cf_null_type_id: int | None = (
            int(self._cf.CFNullGetTypeID()) if hasattr(self._cf, "CFNullGetTypeID") else None
        )
        self._cf_bool_true = self._resolve_cf_bool_const("kCFBooleanTrue")
        self._cf_bool_false = self._resolve_cf_bool_const("kCFBooleanFalse")
        self._ax_element_type_id = int(self._as.AXUIElementGetTypeID())
        self._ax_value_type_id = int(self._as.AXValueGetTypeID())
        self._attr_lock = threading.Lock()
        self._attr_cache: dict[str, int] = {}
        self._tls = threading.local()

    def _resolve_cf_bool_const(self, symbol: str) -> int | None:
        if isinstance(self._cf, ctypes.CDLL):
            try:
                ptr = ctypes.c_void_p.in_dll(self._cf, symbol).value
                return int(ptr) if ptr else None
            except (ValueError, OSError):
                return None
        val = getattr(self._cf, symbol, None)
        if isinstance(val, int) and not isinstance(val, bool) and val > 0:
            return val
        return None

    def _bind_signatures(self) -> None:
        cf = self._cf
        cf.CFRetain.argtypes = [ctypes.c_void_p]
        cf.CFRetain.restype = ctypes.c_void_p
        cf.CFRelease.argtypes = [ctypes.c_void_p]
        cf.CFRelease.restype = None
        cf.CFGetTypeID.argtypes = [ctypes.c_void_p]
        cf.CFGetTypeID.restype = ctypes.c_size_t
        cf.CFEqual.argtypes = [ctypes.c_void_p, ctypes.c_void_p]
        cf.CFEqual.restype = ctypes.c_ubyte

        cf.CFStringGetTypeID.argtypes = []
        cf.CFStringGetTypeID.restype = ctypes.c_size_t
        cf.CFArrayGetTypeID.argtypes = []
        cf.CFArrayGetTypeID.restype = ctypes.c_size_t
        cf.CFBooleanGetTypeID.argtypes = []
        cf.CFBooleanGetTypeID.restype = ctypes.c_size_t
        cf.CFNumberGetTypeID.argtypes = []
        cf.CFNumberGetTypeID.restype = ctypes.c_size_t
        if hasattr(cf, "CFNullGetTypeID"):
            cf.CFNullGetTypeID.argtypes = []
            cf.CFNullGetTypeID.restype = ctypes.c_size_t

        cf.CFStringCreateWithCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_uint32,
        ]
        cf.CFStringCreateWithCString.restype = ctypes.c_void_p
        cf.CFStringGetLength.argtypes = [ctypes.c_void_p]
        cf.CFStringGetLength.restype = ctypes.c_ssize_t
        cf.CFStringGetMaximumSizeForEncoding.argtypes = [ctypes.c_ssize_t, ctypes.c_uint32]
        cf.CFStringGetMaximumSizeForEncoding.restype = ctypes.c_ssize_t
        cf.CFStringGetCString.argtypes = [
            ctypes.c_void_p,
            ctypes.c_char_p,
            ctypes.c_ssize_t,
            ctypes.c_uint32,
        ]
        cf.CFStringGetCString.restype = ctypes.c_ubyte
        if hasattr(cf, "CFStringGetBytes"):
            cf.CFStringGetBytes.argtypes = [
                ctypes.c_void_p,
                _CFRange,
                ctypes.c_uint32,
                ctypes.c_uint8,
                ctypes.c_ubyte,
                ctypes.c_char_p,
                ctypes.c_ssize_t,
                ctypes.POINTER(ctypes.c_ssize_t),
            ]
            cf.CFStringGetBytes.restype = ctypes.c_ssize_t

        cf.CFArrayGetCount.argtypes = [ctypes.c_void_p]
        cf.CFArrayGetCount.restype = ctypes.c_ssize_t
        cf.CFArrayGetValueAtIndex.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t]
        cf.CFArrayGetValueAtIndex.restype = ctypes.c_void_p

        cf.CFBooleanGetValue.argtypes = [ctypes.c_void_p]
        cf.CFBooleanGetValue.restype = ctypes.c_ubyte
        cf.CFNumberGetValue.argtypes = [ctypes.c_void_p, ctypes.c_ssize_t, ctypes.c_void_p]
        cf.CFNumberGetValue.restype = ctypes.c_ubyte

        ax = self._as
        ax.AXIsProcessTrusted.argtypes = []
        ax.AXIsProcessTrusted.restype = ctypes.c_ubyte
        ax.AXUIElementGetTypeID.argtypes = []
        ax.AXUIElementGetTypeID.restype = ctypes.c_size_t
        ax.AXValueGetTypeID.argtypes = []
        ax.AXValueGetTypeID.restype = ctypes.c_size_t
        ax.AXUIElementCreateApplication.argtypes = [ctypes.c_int32]
        ax.AXUIElementCreateApplication.restype = ctypes.c_void_p
        ax.AXUIElementSetMessagingTimeout.argtypes = [ctypes.c_void_p, ctypes.c_float]
        ax.AXUIElementSetMessagingTimeout.restype = ctypes.c_int32
        ax.AXUIElementCopyAttributeValue.argtypes = [
            ctypes.c_void_p,
            ctypes.c_void_p,
            ctypes.POINTER(ctypes.c_void_p),
        ]
        ax.AXUIElementCopyAttributeValue.restype = ctypes.c_int32
        ax.AXValueGetType.argtypes = [ctypes.c_void_p]
        ax.AXValueGetType.restype = ctypes.c_uint32
        ax.AXValueGetValue.argtypes = [ctypes.c_void_p, ctypes.c_uint32, ctypes.c_void_p]
        ax.AXValueGetValue.restype = ctypes.c_ubyte
        if hasattr(ax, "_AXUIElementGetWindow"):
            ax._AXUIElementGetWindow.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_uint32),
            ]
            ax._AXUIElementGetWindow.restype = ctypes.c_int32
            self._has_get_window = True
        if hasattr(ax, "AXUIElementCopyElementAtPosition"):
            ax.AXUIElementCopyElementAtPosition.argtypes = [
                ctypes.c_void_p,
                ctypes.c_float,
                ctypes.c_float,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            ax.AXUIElementCopyElementAtPosition.restype = ctypes.c_int32
            self._has_element_at_pos = True
        if hasattr(ax, "AXUIElementCopyActionNames"):
            ax.AXUIElementCopyActionNames.argtypes = [
                ctypes.c_void_p,
                ctypes.POINTER(ctypes.c_void_p),
            ]
            ax.AXUIElementCopyActionNames.restype = ctypes.c_int32
            self._has_action_names = True
        if hasattr(ax, "AXUIElementPerformAction"):
            ax.AXUIElementPerformAction.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            ax.AXUIElementPerformAction.restype = ctypes.c_int32
            self._has_perform_action = True
        if hasattr(ax, "AXUIElementSetAttributeValue"):
            ax.AXUIElementSetAttributeValue.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
            ]
            ax.AXUIElementSetAttributeValue.restype = ctypes.c_int32
            self._has_set_attr = True

    def _apply_timeout(self, elem_ptr: int) -> None:
        """Apply per-handle Mach IPC timeout (macOS does NOT inherit timeout to child handles)."""
        timeout_s = float(getattr(self._tls, "ipc_timeout_s", 0.08))
        self._as.AXUIElementSetMessagingTimeout(elem_ptr, ctypes.c_float(timeout_s))

    def _attr_ref(self, name: str) -> int | None:
        with self._attr_lock:
            cached = self._attr_cache.get(name)
            if cached is not None:
                return cached
            ref = self._cf.CFStringCreateWithCString(
                None, name.encode("utf-8"), _K_CF_STRING_ENCODING_UTF8
            )
            if not ref:
                return None
            ptr = int(ref)
            self._attr_cache[name] = ptr
            return ptr

    def release(self, node: Any) -> None:
        if node:
            self._cf.CFRelease(node)

    def _copy_attr_raw(self, node: Any, attr_name: str) -> tuple[int, int | None]:
        attr_ref = self._attr_ref(attr_name)
        if not attr_ref:
            return (-1, None)
        out = ctypes.c_void_p(None)
        err = int(self._as.AXUIElementCopyAttributeValue(node, attr_ref, ctypes.byref(out)))
        if err != _K_AX_ERROR_SUCCESS or not out.value:
            return (err, None)
        return (err, int(out.value))

    def _copy_attr(self, node: Any, attr_name: str) -> int | None:
        err, ref = self._copy_attr_raw(node, attr_name)
        return ref if err == _K_AX_ERROR_SUCCESS else None

    def _cf_to_str(self, ref: int) -> tuple[bool, str]:
        if int(self._cf.CFGetTypeID(ref)) != self._cf_string_type_id:
            return (False, "")
        length = int(self._cf.CFStringGetLength(ref))
        if length <= 0:
            return (True, "")
        if length <= _MAX_CFSTRING_FAST_UNITS:
            max_bytes = int(
                self._cf.CFStringGetMaximumSizeForEncoding(length, _K_CF_STRING_ENCODING_UTF8)
            )
            if max_bytes <= 0:
                return (False, "")
            buf = ctypes.create_string_buffer(max_bytes + 1)
            ok = self._cf.CFStringGetCString(ref, buf, max_bytes + 1, _K_CF_STRING_ENCODING_UTF8)
            return (bool(ok), buf.value.decode("utf-8", errors="ignore") if ok else "")
        if hasattr(self._cf, "CFStringGetBytes"):
            slice_units = min(length, _MAX_CFSTRING_SLICE_UNITS)
            buf = ctypes.create_string_buffer(slice_units * 4 + 1)
            used = ctypes.c_ssize_t(0)
            converted = int(
                self._cf.CFStringGetBytes(
                    ref,
                    _CFRange(0, slice_units),
                    _K_CF_STRING_ENCODING_UTF8,
                    0,
                    0,
                    buf,
                    len(buf),
                    ctypes.byref(used),
                )
            )
            if converted > 0 and used.value > 0:
                return (True, buf.raw[: used.value].decode("utf-8", errors="ignore"))
        return (False, "")

    def _copy_str_status(self, node: Any, attr_name: str) -> AttrResult:
        err, ref = self._copy_attr_raw(node, attr_name)
        if err in _MISSING_AX_ERRORS:
            return AttrResult(value="", ok=False, missing=True)
        if err != _K_AX_ERROR_SUCCESS:
            return AttrResult(value="", ok=False, missing=False, error_code=err)
        if ref is None:
            return AttrResult(value="", ok=False, missing=True)
        try:
            if (
                self._cf_null_type_id is not None
                and int(self._cf.CFGetTypeID(ref)) == self._cf_null_type_id
            ):
                return AttrResult(value="", ok=False, missing=True)
            ok, text = self._cf_to_str(ref)
            return AttrResult(value=text, ok=ok, missing=False)
        finally:
            self.release(ref)

    def _copy_bool_attr(self, node: Any, attr_name: str) -> bool | None:
        ref = self._copy_attr(node, attr_name)
        if ref is None:
            return None
        try:
            tid = int(self._cf.CFGetTypeID(ref))
            if tid == self._cf_bool_type_id:
                return bool(self._cf.CFBooleanGetValue(ref))
            if tid == self._cf_number_type_id:
                val = ctypes.c_int64(0)
                if self._cf.CFNumberGetValue(ref, _K_CF_NUMBER_SINT64_TYPE, ctypes.byref(val)):
                    return bool(val.value != 0)
            return None
        finally:
            self.release(ref)

    def _copy_element_attr_status(self, node: Any, attr_name: str) -> ElementAttrResult:
        err, ref = self._copy_attr_raw(node, attr_name)
        if err in _MISSING_AX_ERRORS:
            return ElementAttrResult(value=None, ok=False, missing=True, error_code=err)
        if err != _K_AX_ERROR_SUCCESS:
            return ElementAttrResult(value=None, ok=False, missing=False, error_code=err)
        if ref is None:
            return ElementAttrResult(value=None, ok=False, missing=True)
        if (
            self._cf_null_type_id is not None
            and int(self._cf.CFGetTypeID(ref)) == self._cf_null_type_id
        ):
            self.release(ref)
            return ElementAttrResult(value=None, ok=False, missing=True)
        if int(self._cf.CFGetTypeID(ref)) != self._ax_element_type_id:
            self.release(ref)
            return ElementAttrResult(
                value=None, ok=False, missing=False, error_code=_K_AX_ERROR_FAILURE
            )
        self._apply_timeout(ref)
        return ElementAttrResult(value=ref, ok=True, missing=False)

    def _copy_element_attr(self, node: Any, attr_name: str) -> int | None:
        res = self._copy_element_attr_status(node, attr_name)
        return int(res.value) if res.ok and res.value is not None else None

    def is_trusted(self) -> bool:
        return bool(self._as.AXIsProcessTrusted())

    def supports_window_id(self) -> bool:
        return self._has_get_window

    def window_id(self, node: Any) -> int | None:
        if not self._has_get_window or not node:
            return None
        wid = ctypes.c_uint32(0)
        err = int(self._as._AXUIElementGetWindow(node, ctypes.byref(wid)))
        if err != _K_AX_ERROR_SUCCESS or wid.value == 0:
            return None
        return int(wid.value)

    def app_element(self, pid: int, *, ipc_timeout_s: float) -> Any | None:
        self._tls.ipc_timeout_s = max(0.01, min(float(ipc_timeout_s), 0.2))
        ref = self._as.AXUIElementCreateApplication(int(pid))
        if not ref:
            return None
        ptr = int(ref)
        self._apply_timeout(ptr)
        return ptr

    def focused_window(self, app_node: Any) -> Any | None:
        return self._copy_element_attr(app_node, "AXFocusedWindow")

    def role(self, node: Any) -> str:
        return self._copy_str_status(node, "AXRole").value

    def subrole_status(self, node: Any) -> AttrResult:
        return self._copy_str_status(node, "AXSubrole")

    def title_status(self, node: Any) -> AttrResult:
        return self._copy_str_status(node, "AXTitle")

    def description_status(self, node: Any) -> AttrResult:
        return self._copy_str_status(node, "AXDescription")

    def is_enabled(self, node: Any) -> bool | None:
        return self._copy_bool_attr(node, "AXEnabled")

    def frame(self, node: Any) -> tuple[float, float, float, float] | None:
        frame_ref = self._copy_attr(node, "AXFrame")
        if frame_ref is not None:
            try:
                if (
                    int(self._cf.CFGetTypeID(frame_ref)) == self._ax_value_type_id
                    and int(self._as.AXValueGetType(frame_ref)) == _K_AX_VALUE_CGRECT
                ):
                    rect = _CGRect()
                    if self._as.AXValueGetValue(frame_ref, _K_AX_VALUE_CGRECT, ctypes.byref(rect)):
                        return (
                            float(rect.origin.x),
                            float(rect.origin.y),
                            float(rect.size.width),
                            float(rect.size.height),
                        )
            finally:
                self.release(frame_ref)

        pos_ref = self._copy_attr(node, "AXPosition")
        if pos_ref is None:
            return None
        try:
            if (
                int(self._cf.CFGetTypeID(pos_ref)) != self._ax_value_type_id
                or int(self._as.AXValueGetType(pos_ref)) != _K_AX_VALUE_CGPOINT
            ):
                return None
            pt = _CGPoint()
            if not self._as.AXValueGetValue(pos_ref, _K_AX_VALUE_CGPOINT, ctypes.byref(pt)):
                return None
        finally:
            self.release(pos_ref)

        size_ref = self._copy_attr(node, "AXSize")
        if size_ref is None:
            return None
        try:
            if (
                int(self._cf.CFGetTypeID(size_ref)) != self._ax_value_type_id
                or int(self._as.AXValueGetType(size_ref)) != _K_AX_VALUE_CGSIZE
            ):
                return None
            sz = _CGSize()
            if not self._as.AXValueGetValue(size_ref, _K_AX_VALUE_CGSIZE, ctypes.byref(sz)):
                return None
            return (float(pt.x), float(pt.y), float(sz.width), float(sz.height))
        finally:
            self.release(size_ref)

    def is_same(self, a: Any, b: Any) -> bool:
        if not a or not b:
            return False
        if a == b:
            return True
        return bool(self._cf.CFEqual(a, b))

    def supports_point_activation(self) -> bool:
        return self._has_element_at_pos and self._has_action_names and self._has_perform_action

    def element_at_position(self, app_node: Any, x: float, y: float) -> tuple[int, Any | None]:
        if not self._has_element_at_pos or not app_node:
            return (_K_AX_ERROR_NOT_IMPLEMENTED, None)
        if not (math.isfinite(x) and math.isfinite(y)):
            return (_K_AX_ERROR_FAILURE, None)
        out = ctypes.c_void_p(None)
        err = int(
            self._as.AXUIElementCopyElementAtPosition(
                app_node,
                ctypes.c_float(x),
                ctypes.c_float(y),
                ctypes.byref(out),
            )
        )
        if err != _K_AX_ERROR_SUCCESS or not out.value:
            return (err, None)
        ptr = int(out.value)
        if int(self._cf.CFGetTypeID(ptr)) != self._ax_element_type_id:
            self.release(ptr)
            return (_K_AX_ERROR_FAILURE, None)
        self._apply_timeout(ptr)
        return (_K_AX_ERROR_SUCCESS, ptr)

    def parent_status(self, node: Any) -> ElementAttrResult:
        return self._copy_element_attr_status(node, "AXParent")

    def parent(self, node: Any) -> Any | None:
        res = self.parent_status(node)
        return res.value if res.ok else None

    def window_of(self, node: Any) -> Any | None:
        return self._copy_element_attr(node, "AXWindow")

    def action_names(self, node: Any) -> tuple[str, ...]:
        if not self._has_action_names or not node:
            return ()
        out = ctypes.c_void_p(None)
        err = int(self._as.AXUIElementCopyActionNames(node, ctypes.byref(out)))
        if err != _K_AX_ERROR_SUCCESS or not out.value:
            return ()
        arr_ref = int(out.value)
        names: list[str] = []
        try:
            if int(self._cf.CFGetTypeID(arr_ref)) != self._cf_array_type_id:
                return ()
            count = int(self._cf.CFArrayGetCount(arr_ref))
            for idx in range(min(count, 64)):
                item = self._cf.CFArrayGetValueAtIndex(arr_ref, idx)
                if item:
                    ok, text = self._cf_to_str(int(item))
                    if ok and text:
                        names.append(text)
            return tuple(names)
        finally:
            self.release(arr_ref)

    def perform_action(self, node: Any, action_name: str) -> int:
        if not self._has_perform_action or not node:
            return _K_AX_ERROR_NOT_IMPLEMENTED
        action_ref = self._attr_ref(action_name)
        if not action_ref:
            return _K_AX_ERROR_FAILURE
        return int(self._as.AXUIElementPerformAction(node, action_ref))

    def bool_attr(self, node: Any, attr_name: str) -> bool | None:
        return self._copy_bool_attr(node, attr_name)

    def set_bool_attr(self, node: Any, attr_name: str, value: bool) -> int:
        if not self._has_set_attr or not node:
            return _K_AX_ERROR_NOT_IMPLEMENTED
        bool_ref = self._cf_bool_true if value else self._cf_bool_false
        if not bool_ref:
            return _K_AX_ERROR_NOT_IMPLEMENTED
        attr_ref = self._attr_ref(attr_name)
        if not attr_ref:
            return _K_AX_ERROR_FAILURE
        return int(self._as.AXUIElementSetAttributeValue(node, attr_ref, bool_ref))


_PROVIDER_LOCK = threading.Lock()
_CACHED_PROVIDER: _MacOSCTypesAXProvider | None = None
_PROVIDER_INIT_FAILED = False


def _get_native_provider() -> _MacOSCTypesAXProvider | None:
    global _CACHED_PROVIDER, _PROVIDER_INIT_FAILED
    if sys.platform != "darwin":
        return None
    with _PROVIDER_LOCK:
        if _CACHED_PROVIDER is not None:
            return _CACHED_PROVIDER
        if _PROVIDER_INIT_FAILED:
            return None
        try:
            _CACHED_PROVIDER = _MacOSCTypesAXProvider()
            return _CACHED_PROVIDER
        except Exception:
            _PROVIDER_INIT_FAILED = True
            return None


def macos_ax_is_trusted() -> bool:
    """Return True iff running on macOS with Accessibility permission granted (`AXIsProcessTrusted`)."""
    provider = _get_native_provider()
    if provider is None:
        return False
    try:
        return provider.is_trusted()
    except Exception:
        return False


def warm_macos_ax_for_pid(pid: int, *, timeout_ms: int = 40) -> bool:
    """Best-effort lightweight warm-up of macOS lazy AX trees for `pid` (cached per PID)."""
    if pid <= 0:
        return False
    with _ENHANCED_UI_LOCK:
        if pid in _ENHANCED_UI_HYDRATED_PIDS or pid in _ENHANCED_UI_ENABLED_AT:
            return False
    provider = _get_native_provider()
    if provider is None:
        return False
    try:
        return warm_ax_for_pid_from_provider(provider, pid, timeout_ms=timeout_ms)
    except Exception:
        return False


def activate_macos_ax_at_point(
    *,
    pid: int,
    x_pt: float,
    y_pt: float,
    screen_bounds: tuple[int, int, int, int],
    expected_window_id: int | None = None,
    expected_window_title: str = "",
    timeout_ms: int = 120,
    max_ancestors: int = _MAX_PRESS_ANCESTOR_DEPTH,
    ax_init_budget_s: float | None = None,
    is_protected_title: Callable[[str], bool] | None = None,
    is_cancelled: Callable[[], bool] | None = None,
    before_press: Callable[[], None] | None = None,
) -> AXActivationResult:
    """Activate a visible target at logical screen point `(x_pt, y_pt)` via macOS `AXPress`.

    Never moves or warps the macOS system pointer. Propagates `DispatchAborted` from
    `before_press` so controller cancellation, focus, and takeover checks stay authoritative.
    """
    provider = _get_native_provider()
    if provider is None:
        return AXActivationResult(
            ok=False,
            reason_code="unsupported_platform",
            detail=(
                "blocked: macOS independent activation unavailable (Accessibility API unavailable)"
            ),
        )
    try:
        return activate_ax_at_point_from_provider(
            provider,
            pid=pid,
            x_pt=x_pt,
            y_pt=y_pt,
            screen_bounds=screen_bounds,
            expected_window_id=expected_window_id,
            expected_window_title=expected_window_title,
            timeout_ms=timeout_ms,
            max_ancestors=max_ancestors,
            ax_init_budget_s=ax_init_budget_s,
            is_protected_title=is_protected_title,
            is_cancelled=is_cancelled,
            before_press=before_press,
        )
    except DispatchAborted:
        raise
    except Exception as exc:
        return AXActivationResult(
            ok=False,
            reason_code="ax_error",
            detail=f"blocked: macOS independent activation unavailable ({type(exc).__name__})",
        )
