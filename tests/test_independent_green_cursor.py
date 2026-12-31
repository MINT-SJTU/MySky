"""Tests for Issue #11: macOS independent green-cursor clicking via Accessibility AXPress."""

from __future__ import annotations

import asyncio
import ctypes
import plistlib
import socket
import sys
from collections.abc import Callable
from dataclasses import dataclass
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest
import uvicorn

from mysky.client.controller import MySkyController, _DispatchOutcome, _RunToken
from mysky.config import AppSettings, GatewaySettings, SafetySettings
from mysky.gateway import create_gateway_app
from mysky.gateway import server as gateway_server_mod
from mysky.protocol import (
    WIRE_REJECTION_CODES,
    ActionKind,
    DesktopAction,
    NormCoord,
)
from mysky.providers.mock import ScriptedPlanner
from mysky.runtime import (
    AttrResult,
    AXActivationResult,
    ElementAttrResult,
    LocalDesktopRuntime,
    VirtualDesktopRuntime,
    WindowInfo,
    doctor_checks,
    warm_macos_ax_for_pid,
)
from mysky.runtime import desktop as desktop_mod
from mysky.runtime import macos_ax as ax_mod
from mysky.runtime.base import DispatchAborted
from mysky.runtime.macos_ax import (
    _CHROME_AX_INIT_BUDGET_S,
    _CHROME_AX_INIT_POLL_S,
    _K_AX_ERROR_ACTION_UNSUPPORTED,
    _K_AX_ERROR_API_DISABLED,
    _K_AX_ERROR_ATTR_UNSUPPORTED,
    _K_AX_ERROR_CANNOT_COMPLETE,
    _K_AX_ERROR_FAILURE,
    _K_AX_ERROR_NO_VALUE,
    _K_AX_ERROR_NOT_IMPLEMENTED,
    _K_AX_ERROR_SUCCESS,
    _K_AX_VALUE_CGRECT,
    _MAX_WINDOW_WALK_DEPTH,
    _CGRect,
    _clear_enhanced_ui_cache,
    _MacOSCTypesAXProvider,
    activate_ax_at_point_from_provider,
    warm_ax_for_pid_from_provider,
)
from mysky.safety import SafetyGuard


@dataclass
class _ActionNode:
    role: str
    subrole: str = ""
    subrole_error: bool = False
    title: str = ""
    title_error: bool = False
    title_missing: bool = False
    description: str = ""
    description_error: bool = False
    enabled: bool | None = True
    window_id: int | None = None
    frame: tuple[float, float, float, float] | None = None
    actions: tuple[str, ...] = ()
    parent: _ActionNode | None = None
    parent_error: int | None = None
    window: _ActionNode | None = None
    press_error: int = _K_AX_ERROR_SUCCESS
    pressed_count: int = 0


class _FakeAXActionProvider:
    """In-memory `AXActionProvider` tracking retain/release counts, reads, and `AXPress` calls."""

    def __init__(
        self,
        *,
        hit_resolver: Callable[[float, float], tuple[int, _ActionNode | None]],
        app_title: str = "Google Chrome",
        app_desc: str = "",
        focused_win: _ActionNode | None = None,
        trusted: bool = True,
        supports_wid: bool = True,
        supports_point: bool = True,
        enhanced_ui_initial: bool | None = False,
        manual_ax_initial: bool | None = None,
        accept_enhanced_ui: bool = True,
        accept_manual_ax: bool = False,
        enhanced_ui_set_error: int = _K_AX_ERROR_SUCCESS,
        manual_ax_set_error: int = _K_AX_ERROR_SUCCESS,
        manual_ax_write_only: bool = False,
        on_set_enhanced: Callable[[str, bool], None] | None = None,
    ) -> None:
        self._hit_resolver = hit_resolver
        self._app_node = _ActionNode(role="AXApplication", title=app_title, description=app_desc)
        self._focused_win = focused_win
        self._trusted = trusted
        self._supports_wid = supports_wid
        self._supports_point = supports_point
        self._bool_attrs: dict[str, bool | None] = {
            "AXEnhancedUserInterface": enhanced_ui_initial,
            "AXManualAccessibility": manual_ax_initial,
        }
        self._accept_enhanced_ui = accept_enhanced_ui
        self._accept_manual_ax = accept_manual_ax
        self._enhanced_ui_set_error = enhanced_ui_set_error
        self._manual_ax_set_error = manual_ax_set_error
        self._manual_ax_write_only = manual_ax_write_only
        self._on_set_enhanced = on_set_enhanced
        self.live_handles: dict[int, int] = {}
        self.attr_reads: list[tuple[int, str]] = []
        self.hit_calls: list[tuple[float, float]] = []
        self.press_calls: list[_ActionNode] = []
        self.set_attr_calls: list[tuple[str, bool]] = []

    def _retain(self, node: _ActionNode) -> _ActionNode:
        self.live_handles[id(node)] = self.live_handles.get(id(node), 0) + 1
        return node

    def is_trusted(self) -> bool:
        return self._trusted

    def supports_window_id(self) -> bool:
        return self._supports_wid

    def supports_point_activation(self) -> bool:
        return self._supports_point

    def window_id(self, node: _ActionNode) -> int | None:
        return node.window_id

    def app_element(self, pid: int, *, ipc_timeout_s: float) -> Any | None:
        _ = (pid, ipc_timeout_s)
        return self._retain(self._app_node)

    def focused_element(self, app_node: Any) -> Any | None:
        _ = app_node
        return None

    def focused_window(self, app_node: Any) -> Any | None:
        _ = app_node
        return self._retain(self._focused_win) if self._focused_win is not None else None

    def main_window(self, app_node: Any) -> Any | None:
        _ = app_node
        return None

    def windows(self, app_node: Any, *, limit: int = 16) -> list[Any]:
        _ = (app_node, limit)
        return []

    def role(self, node: _ActionNode) -> str:
        self.attr_reads.append((id(node), "AXRole"))
        return node.role

    def subrole_status(self, node: _ActionNode) -> AttrResult:
        self.attr_reads.append((id(node), "AXSubrole"))
        if node.subrole_error:
            return AttrResult(value="", ok=False, missing=False, error_code=_K_AX_ERROR_FAILURE)
        if not node.subrole:
            return AttrResult(value="", ok=False, missing=True)
        return AttrResult(value=node.subrole, ok=True, missing=False)

    def title_status(self, node: _ActionNode) -> AttrResult:
        self.attr_reads.append((id(node), "AXTitle"))
        if node.title_error:
            return AttrResult(value="", ok=False, missing=False, error_code=_K_AX_ERROR_FAILURE)
        if node.title_missing:
            return AttrResult(value="", ok=False, missing=True)
        return AttrResult(value=node.title, ok=True, missing=False)

    def description_status(self, node: _ActionNode) -> AttrResult:
        self.attr_reads.append((id(node), "AXDescription"))
        if node.description_error:
            return AttrResult(value="", ok=False, missing=False, error_code=_K_AX_ERROR_FAILURE)
        if not node.description:
            return AttrResult(value="", ok=False, missing=True)
        return AttrResult(value=node.description, ok=True, missing=False)

    def placeholder_status(self, node: _ActionNode) -> AttrResult:
        self.attr_reads.append((id(node), "AXPlaceholderValue"))
        return AttrResult(value="", ok=False, missing=True)

    def static_value_text(self, node: _ActionNode) -> str:
        self.attr_reads.append((id(node), "AXValue"))
        return ""

    def checked_state(self, node: _ActionNode) -> bool | None:
        _ = node
        return None

    def is_enabled(self, node: _ActionNode) -> bool | None:
        return node.enabled

    def is_focused(self, node: _ActionNode) -> bool:
        _ = node
        return False

    def is_selected(self, node: _ActionNode) -> bool:
        _ = node
        return False

    def frame(self, node: _ActionNode) -> tuple[float, float, float, float] | None:
        return node.frame

    def children(self, node: Any, *, prefer_visible: bool = False, limit: int = 48) -> list[Any]:
        _ = (node, prefer_visible, limit)
        return []

    def element_at_position(self, app_node: Any, x: float, y: float) -> tuple[int, Any | None]:
        _ = app_node
        self.hit_calls.append((x, y))
        err, node = self._hit_resolver(x, y)
        if err != _K_AX_ERROR_SUCCESS or node is None:
            return (err, None)
        return (_K_AX_ERROR_SUCCESS, self._retain(node))

    def parent_status(self, node: _ActionNode) -> ElementAttrResult:
        if node.parent_error is not None:
            return ElementAttrResult(
                value=None, ok=False, missing=False, error_code=node.parent_error
            )
        if node.parent is None:
            return ElementAttrResult(value=None, ok=False, missing=True)
        return ElementAttrResult(value=self._retain(node.parent), ok=True, missing=False)

    def parent(self, node: _ActionNode) -> Any | None:
        res = self.parent_status(node)
        return res.value if res.ok else None

    def window_of(self, node: _ActionNode) -> Any | None:
        return self._retain(node.window) if node.window is not None else None

    def action_names(self, node: _ActionNode) -> tuple[str, ...]:
        self.attr_reads.append((id(node), "AXActionNames"))
        return node.actions

    def perform_action(self, node: _ActionNode, action_name: str) -> int:
        if action_name == "AXPress":
            self.press_calls.append(node)
            if node.press_error == _K_AX_ERROR_SUCCESS:
                node.pressed_count += 1
            return node.press_error
        return _K_AX_ERROR_ACTION_UNSUPPORTED

    def bool_attr(self, node: Any, attr_name: str) -> bool | None:
        if attr_name == "AXEnabled" and isinstance(node, _ActionNode):
            return node.enabled
        return self._bool_attrs.get(attr_name)

    def set_bool_attr(self, node: Any, attr_name: str, value: bool) -> int:
        _ = node
        self.set_attr_calls.append((attr_name, value))
        if attr_name == "AXEnhancedUserInterface" and self._accept_enhanced_ui:
            self._bool_attrs[attr_name] = value
            if self._on_set_enhanced is not None:
                self._on_set_enhanced(attr_name, value)
            return self._enhanced_ui_set_error
        if attr_name == "AXManualAccessibility" and self._accept_manual_ax:
            if not self._manual_ax_write_only:
                self._bool_attrs[attr_name] = value
            if self._on_set_enhanced is not None:
                self._on_set_enhanced(attr_name, value)
            return self._manual_ax_set_error
        return _K_AX_ERROR_ATTR_UNSUPPORTED

    def is_same(self, a: Any, b: Any) -> bool:
        return a is b

    def release(self, node: Any) -> None:
        key = id(node)
        assert self.live_handles.get(key, 0) > 0, f"Over-released handle {node!r}"
        self.live_handles[key] -= 1
        if self.live_handles[key] == 0:
            del self.live_handles[key]


def _make_chrome_window(wid: int = 7001, title: str = "Docs - Google Chrome") -> _ActionNode:
    return _ActionNode(
        role="AXWindow",
        title=title,
        window_id=wid,
        frame=(0.0, 25.0, 1440.0, 875.0),
    )


def test_ax_point_activation_ancestor_resolution_and_container_guards() -> None:
    """Resolve `<summary>`/`<button>`/`<div onclick>` ancestors once while blocking giant wrappers."""
    _clear_enhanced_ui_cache()
    guard = SafetyGuard(SafetySettings())

    # 1. Hitting AXStaticText inside `<summary>` (`AXDisclosureTriangle`) activates triangle ONCE.
    win = _make_chrome_window()
    web = _ActionNode(
        role="AXWebArea",
        window=win,
        parent=win,
        window_id=7001,
        frame=(0.0, 100.0, 1440.0, 800.0),
        actions=("AXPress",),
    )
    summary = _ActionNode(
        role="AXDisclosureTriangle",
        window=win,
        parent=web,
        window_id=7001,
        frame=(900.0, 400.0, 320.0, 44.0),
        actions=("AXPress", "AXShowMenu"),
    )
    # Even when the leaf AXStaticText also inherits AXPress in Chromium, prefer AXDisclosureTriangle.
    label_text = _ActionNode(
        role="AXStaticText",
        window=win,
        parent=summary,
        window_id=7001,
        frame=(920.0, 410.0, 220.0, 24.0),
        actions=("AXPress",),
    )
    prov = _FakeAXActionProvider(hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, label_text))
    res = activate_ax_at_point_from_provider(
        prov,
        pid=301,
        x_pt=1010.0,
        y_pt=420.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        is_protected_title=guard.is_protected_window,
    )
    assert res.ok is True
    assert res.role == "AXDisclosureTriangle"
    assert summary.pressed_count == 1
    assert label_text.pressed_count == 0
    assert prov.press_calls == [summary]
    assert prov.live_handles == {}

    # 2. Custom `<div onclick>` accordion header (small AXGroup, no ARIA role) succeeds ONCE.
    accordion_hdr = _ActionNode(
        role="AXGroup",
        window=win,
        parent=web,
        window_id=7001,
        frame=(880.0, 400.0, 440.0, 48.0),
        actions=("AXPress",),
    )
    hdr_span = _ActionNode(
        role="AXStaticText",
        window=win,
        parent=accordion_hdr,
        window_id=7001,
        frame=(900.0, 412.0, 180.0, 22.0),
        actions=(),
    )
    prov_div = _FakeAXActionProvider(hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, hdr_span))
    res_div = activate_ax_at_point_from_provider(
        prov_div,
        pid=302,
        x_pt=960.0,
        y_pt=420.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        is_protected_title=guard.is_protected_window,
    )
    assert res_div.ok is True
    assert res_div.role == "AXGroup"
    assert accordion_hdr.pressed_count == 1
    assert prov_div.live_handles == {}

    # 3. Giant `<div id="app" onclick>` covering >35% of window & AXWebArea MUST be rejected!
    giant_app = _ActionNode(
        role="AXGroup",
        window=win,
        parent=web,
        window_id=7001,
        frame=(20.0, 110.0, 1380.0, 760.0),
        actions=("AXPress",),
    )
    plain_p = _ActionNode(
        role="AXStaticText",
        window=win,
        parent=giant_app,
        window_id=7001,
        frame=(900.0, 400.0, 200.0, 24.0),
        actions=(),
    )
    prov_giant = _FakeAXActionProvider(
        hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, plain_p),
        enhanced_ui_initial=True,
    )
    res_giant = activate_ax_at_point_from_provider(
        prov_giant,
        pid=303,
        x_pt=960.0,
        y_pt=410.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        is_protected_title=guard.is_protected_window,
    )
    assert res_giant.ok is False
    assert res_giant.reason_code == "no_pressable_target"
    assert giant_app.pressed_count == 0
    assert web.pressed_count == 0
    assert prov_giant.press_calls == []
    assert prov_giant.live_handles == {}

    # 4. Ancestor depth limit (`max_ancestors=8`): a button 10 levels up is NOT blindly pressed.
    deep_btn = _ActionNode(
        role="AXButton",
        window=win,
        parent=web,
        window_id=7001,
        frame=(900.0, 400.0, 200.0, 40.0),
        actions=("AXPress",),
    )
    cur = deep_btn
    for _ in range(10):
        cur = _ActionNode(
            role="AXGroup",
            window=win,
            parent=cur,
            window_id=7001,
            frame=(900.0, 400.0, 200.0, 40.0),
        )
    prov_deep = _FakeAXActionProvider(
        hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, cur),
        enhanced_ui_initial=True,
    )
    res_deep = activate_ax_at_point_from_provider(
        prov_deep,
        pid=304,
        x_pt=960.0,
        y_pt=420.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        max_ancestors=8,
        is_protected_title=guard.is_protected_window,
    )
    assert res_deep.ok is False
    assert res_deep.reason_code == "no_pressable_target"
    assert deep_btn.pressed_count == 0
    assert prov_deep.live_handles == {}

    # 5. Candidate frame that does NOT contain target point B (beyond 4pt slack) is rejected.
    far_btn = _ActionNode(
        role="AXButton",
        window=win,
        parent=web,
        window_id=7001,
        frame=(200.0, 200.0, 100.0, 36.0),
        actions=("AXPress",),
    )
    prov_far = _FakeAXActionProvider(
        hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, far_btn),
        enhanced_ui_initial=True,
    )
    res_far = activate_ax_at_point_from_provider(
        prov_far,
        pid=305,
        x_pt=960.0,
        y_pt=420.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        is_protected_title=guard.is_protected_window,
    )
    assert res_far.ok is False
    assert res_far.reason_code == "no_pressable_target"
    assert far_btn.pressed_count == 0
    assert prov_far.live_handles == {}


def test_ax_point_activation_chrome_enhanced_ui_retry_and_cancel() -> None:
    """First Chrome hit enables AXEnhancedUserInterface and retries cleanly within budget."""
    _clear_enhanced_ui_cache()
    win = _make_chrome_window()
    web = _ActionNode(
        role="AXWebArea",
        window=win,
        parent=win,
        window_id=7001,
        frame=(0.0, 100.0, 1440.0, 800.0),
    )
    summary = _ActionNode(
        role="AXDisclosureTriangle",
        window=win,
        parent=web,
        window_id=7001,
        frame=(900.0, 400.0, 280.0, 42.0),
        actions=("AXPress",),
    )
    now = [0.0]
    sleeps: list[float] = []
    enabled_at_step = [0]
    hits_seen = [0]

    def _clock() -> float:
        return now[0]

    def _sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    def _hit(_x: float, _y: float) -> tuple[int, _ActionNode | None]:
        hits_seen[0] += 1
        # First hit (before AXEnhancedUserInterface) and second hit still see AXWebArea;
        # third hit sees the newly populated Chrome DOM disclosure triangle.
        if enabled_at_step[0] > 0 and hits_seen[0] >= 3:
            return (_K_AX_ERROR_SUCCESS, summary)
        return (_K_AX_ERROR_SUCCESS, web)

    prov = _FakeAXActionProvider(
        hit_resolver=_hit,
        enhanced_ui_initial=False,
        accept_enhanced_ui=True,
        on_set_enhanced=lambda _a, _v: enabled_at_step.__setitem__(0, hits_seen[0]),
    )
    res = activate_ax_at_point_from_provider(
        prov,
        pid=410,
        x_pt=960.0,
        y_pt=420.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        ax_init_budget_s=0.20,
        ax_init_poll_s=0.025,
        clock=_clock,
        sleep=_sleep,
    )
    assert res.ok is True
    assert summary.pressed_count == 1
    assert ("AXEnhancedUserInterface", True) in prov.set_attr_calls
    assert len(sleeps) == 2 and sum(sleeps) <= 0.20
    assert prov.live_handles == {}

    # Subsequent empty-area click on the already-enabled Chrome PID fails fast with ZERO sleep.
    sleeps.clear()
    prov_empty = _FakeAXActionProvider(
        hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, web),
        enhanced_ui_initial=True,
    )
    res_empty = activate_ax_at_point_from_provider(
        prov_empty,
        pid=410,
        x_pt=120.0,
        y_pt=420.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        clock=_clock,
        sleep=_sleep,
    )
    assert res_empty.ok is False
    assert res_empty.reason_code == "no_pressable_target"
    assert sleeps == []
    assert prov_empty.set_attr_calls == []
    assert prov_empty.live_handles == {}

    # Cancellation during retry loop aborts immediately with ZERO AXPress.
    _clear_enhanced_ui_cache()
    cancelled = [False]

    def _cancel_on_sleep(dt: float) -> None:
        now[0] += dt
        cancelled[0] = True

    prov_cancel = _FakeAXActionProvider(
        hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, web),
        enhanced_ui_initial=False,
        accept_enhanced_ui=True,
    )
    res_can = activate_ax_at_point_from_provider(
        prov_cancel,
        pid=411,
        x_pt=960.0,
        y_pt=420.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        is_cancelled=lambda: cancelled[0],
        clock=_clock,
        sleep=_cancel_on_sleep,
    )
    assert res_can.ok is False
    assert res_can.reason_code == "cancelled"
    assert prov_cancel.press_calls == []
    assert prov_cancel.live_handles == {}


def test_ax_point_activation_security_redlines_and_failure_reasons() -> None:
    """Enforce trust, secure-field, protected-window/sheet, window-binding, disabled, and AXError."""
    _clear_enhanced_ui_cache()
    guard = SafetyGuard(SafetySettings())
    win = _make_chrome_window()
    web = _ActionNode(
        role="AXWebArea",
        window=win,
        parent=win,
        window_id=7001,
        frame=(0.0, 100.0, 1440.0, 800.0),
    )

    # 1. Missing Accessibility permission (`AXIsProcessTrusted() == False`).
    btn = _ActionNode(
        role="AXButton",
        window=win,
        parent=web,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )
    prov_untrusted = _FakeAXActionProvider(
        hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, btn),
        trusted=False,
    )
    res_untrusted = activate_ax_at_point_from_provider(
        prov_untrusted,
        pid=501,
        x_pt=960.0,
        y_pt=418.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
    )
    assert res_untrusted.ok is False
    assert res_untrusted.reason_code == "ax_not_trusted"
    assert "Accessibility permission" in res_untrusted.detail
    assert btn.pressed_count == 0
    assert prov_untrusted.live_handles == {}

    # 2. Secure text fields (role, subrole, or failed subrole on AXTextField) refused with zero reads.
    secure_cases = [
        _ActionNode(
            role="AXSecureTextField",
            window=win,
            parent=web,
            window_id=7001,
            frame=(900.0, 400.0, 200.0, 36.0),
            actions=("AXPress",),
        ),
        _ActionNode(
            role="AXTextField",
            subrole="AXSecureTextField",
            window=win,
            parent=web,
            window_id=7001,
            frame=(900.0, 400.0, 200.0, 36.0),
            actions=("AXPress",),
        ),
        _ActionNode(
            role="AXTextField",
            subrole_error=True,
            window=win,
            parent=web,
            window_id=7001,
            frame=(900.0, 400.0, 200.0, 36.0),
            actions=("AXPress",),
        ),
    ]
    for idx, sec in enumerate(secure_cases):
        prov_sec = _FakeAXActionProvider(
            hit_resolver=lambda _x, _y, n=sec: (_K_AX_ERROR_SUCCESS, n)
        )
        res_sec = activate_ax_at_point_from_provider(
            prov_sec,
            pid=510 + idx,
            x_pt=960.0,
            y_pt=418.0,
            screen_bounds=(0, 0, 1440, 900),
            expected_window_id=7001,
            expected_window_title="Docs",
            is_protected_title=guard.is_protected_window,
        )
        assert res_sec.ok is False and res_sec.reason_code == "secure_field"
        assert sec.pressed_count == 0
        sec_reads = {attr for nid, attr in prov_sec.attr_reads if nid == id(sec)}
        assert sec_reads.isdisjoint({"AXValue", "AXTitle", "AXDescription", "AXPlaceholderValue"})
        assert prov_sec.live_handles == {}

    # 3. Protected enclosing AXSheet ("Save password?") blocks even a depth-0 AXButton!
    save_sheet = _ActionNode(
        role="AXSheet",
        title="Save password?",
        window=win,
        parent=win,
        window_id=7001,
        frame=(880.0, 300.0, 320.0, 180.0),
    )
    sheet_btn = _ActionNode(
        role="AXButton",
        window=win,
        parent=save_sheet,
        window_id=7001,
        frame=(920.0, 400.0, 100.0, 32.0),
        actions=("AXPress",),
    )
    prov_sheet = _FakeAXActionProvider(hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, sheet_btn))
    res_sheet = activate_ax_at_point_from_provider(
        prov_sheet,
        pid=520,
        x_pt=960.0,
        y_pt=416.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        is_protected_title=guard.is_protected_window,
    )
    assert res_sheet.ok is False
    assert res_sheet.reason_code == "protected_window"
    assert sheet_btn.pressed_count == 0
    assert prov_sheet.live_handles == {}

    # 4. Wrong CGWindowID (background window #7002) rejected cleanly.
    other_win = _make_chrome_window(wid=7002, title="Other - Google Chrome")
    other_btn = _ActionNode(
        role="AXButton",
        window=other_win,
        parent=other_win,
        window_id=7002,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )
    prov_wrong_win = _FakeAXActionProvider(
        hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, other_btn)
    )
    res_wrong = activate_ax_at_point_from_provider(
        prov_wrong_win,
        pid=521,
        x_pt=960.0,
        y_pt=418.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
    )
    assert res_wrong.ok is False
    assert res_wrong.reason_code == "window_unverified"
    assert other_btn.pressed_count == 0
    assert prov_wrong_win.live_handles == {}

    # 5. Disabled button is paused with `target_disabled` and NEVER clicks a clickable parent!
    clickable_parent = _ActionNode(
        role="AXGroup",
        window=win,
        parent=web,
        window_id=7001,
        frame=(880.0, 390.0, 220.0, 56.0),
        actions=("AXPress",),
    )
    disabled_btn = _ActionNode(
        role="AXButton",
        enabled=False,
        window=win,
        parent=clickable_parent,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )
    disabled_text = _ActionNode(
        role="AXStaticText",
        window=win,
        parent=disabled_btn,
        window_id=7001,
        frame=(910.0, 408.0, 100.0, 20.0),
    )
    prov_dis = _FakeAXActionProvider(
        hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, disabled_text)
    )
    res_dis = activate_ax_at_point_from_provider(
        prov_dis,
        pid=522,
        x_pt=960.0,
        y_pt=418.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
    )
    assert res_dis.ok is False
    assert res_dis.reason_code == "target_disabled"
    assert disabled_btn.pressed_count == 0
    assert clickable_parent.pressed_count == 0
    assert prov_dis.live_handles == {}

    # 6. Non-zero AXError from AXPress returns `ax_press_failed` without retry.
    failing_btn = _ActionNode(
        role="AXButton",
        window=win,
        parent=web,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
        press_error=_K_AX_ERROR_FAILURE,
    )
    prov_fail = _FakeAXActionProvider(
        hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, failing_btn)
    )
    res_fail = activate_ax_at_point_from_provider(
        prov_fail,
        pid=523,
        x_pt=960.0,
        y_pt=418.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
    )
    assert res_fail.ok is False
    assert res_fail.reason_code == "ax_press_failed"
    assert res_fail.ax_error == _K_AX_ERROR_FAILURE
    assert len(prov_fail.press_calls) == 1
    assert prov_fail.live_handles == {}


def test_ctypes_ax_provider_float_abi_and_zero_cf_leaks() -> None:
    """Verify exact c_float ABI for CopyElementAtPosition and zero CF leaks across all paths."""
    _clear_enhanced_ui_cache()
    guard = SafetyGuard(SafetySettings())

    class _Fn:
        def __init__(self, impl: Callable[..., Any]) -> None:
            self.impl = impl
            self.argtypes: list[Any] = []
            self.restype: Any = None

        def __call__(self, *args: Any) -> Any:
            return self.impl(*args)

    type_ids = {"str": 1, "arr": 2, "bool": 3, "num": 4, "elem": 5, "val": 6}
    next_ptr = [100]
    objects: dict[int, tuple[str, Any]] = {}
    refcounts: dict[int, int] = {}

    def alloc(kind: str, val: Any) -> int:
        ptr = next_ptr[0]
        next_ptr[0] += 1
        objects[ptr] = (kind, val)
        refcounts[ptr] = 1
        return ptr

    def cf_retain(ptr: int) -> int:
        assert refcounts.get(ptr, 0) > 0
        refcounts[ptr] += 1
        return ptr

    def cf_release(ptr: int) -> None:
        assert refcounts.get(ptr, 0) > 0, f"Over-release of {ptr} ({objects.get(ptr)})"
        refcounts[ptr] -= 1

    bool_true = alloc("bool", True)
    bool_false = alloc("bool", False)
    app_elem = alloc("elem", "app")
    win_elem = alloc("elem", "win")
    web_elem = alloc("elem", "web")
    summary_elem = alloc("elem", "summary")
    text_elem = alloc("elem", "text")
    sec_elem = alloc("elem", "secure")
    initial_live = dict(refcounts)

    attrs: dict[tuple[int, str], tuple[str, Any]] = {
        (app_elem, "AXRole"): ("str", "AXApplication"),
        (app_elem, "AXTitle"): ("str", "Google Chrome"),
        (app_elem, "AXDescription"): ("err", _K_AX_ERROR_NO_VALUE),
        (app_elem, "AXEnhancedUserInterface"): ("bool", False),
        (win_elem, "AXRole"): ("str", "AXWindow"),
        (win_elem, "AXTitle"): ("str", "Guide - Google Chrome"),
        (win_elem, "AXDescription"): ("err", _K_AX_ERROR_NO_VALUE),
        (win_elem, "AXFrame"): ("rect", (0.0, 25.0, 1440.0, 875.0)),
        (web_elem, "AXRole"): ("str", "AXWebArea"),
        (web_elem, "AXParent"): ("elem_ref", win_elem),
        (web_elem, "AXWindow"): ("elem_ref", win_elem),
        (web_elem, "AXFrame"): ("rect", (0.0, 100.0, 1440.0, 800.0)),
        (summary_elem, "AXRole"): ("str", "AXDisclosureTriangle"),
        (summary_elem, "AXParent"): ("elem_ref", web_elem),
        (summary_elem, "AXWindow"): ("elem_ref", win_elem),
        (summary_elem, "AXEnabled"): ("bool", True),
        (summary_elem, "AXFrame"): ("rect", (900.0, 400.0, 300.0, 44.0)),
        (text_elem, "AXRole"): ("str", "AXStaticText"),
        (text_elem, "AXParent"): ("elem_ref", summary_elem),
        (text_elem, "AXWindow"): ("elem_ref", win_elem),
        (text_elem, "AXFrame"): ("rect", (920.0, 410.0, 200.0, 22.0)),
        (sec_elem, "AXRole"): ("str", "AXSecureTextField"),
        (sec_elem, "AXParent"): ("elem_ref", web_elem),
        (sec_elem, "AXWindow"): ("elem_ref", win_elem),
        (sec_elem, "AXFrame"): ("rect", (900.0, 400.0, 200.0, 32.0)),
    }
    actions_map: dict[int, list[str]] = {
        summary_elem: ["AXPress", "AXShowMenu"],
        text_elem: [],
        web_elem: [],
    }
    win_ids = {
        win_elem: 7001,
        web_elem: 7001,
        summary_elem: 7001,
        text_elem: 7001,
        sec_elem: 7001,
    }
    hit_target = [web_elem]
    pressed: list[tuple[int, str]] = []
    press_rc = [_K_AX_ERROR_SUCCESS]
    hit_coords: list[tuple[float, float]] = []

    def cf_str_create(_alloc: Any, raw: bytes, _enc: int) -> int:
        return alloc("str", raw.decode("utf-8"))

    def cf_str_get_cstring(ptr: int, buf: Any, max_len: int, _enc: int) -> int:
        encoded = objects[ptr][1].encode("utf-8") + b"\x00"
        if len(encoded) > max_len:
            return 0
        ctypes.memmove(buf, encoded, len(encoded))
        return 1

    def ax_copy_attr(elem: int, attr_ptr: int, out_ref: Any) -> int:
        attr_name = objects[attr_ptr][1]
        entry = attrs.get((elem, attr_name))
        if entry is None:
            return _K_AX_ERROR_NO_VALUE
        kind, val = entry
        if kind == "err":
            return int(val)
        if kind == "elem_ref":
            out_ref._obj.value = cf_retain(val)
            return _K_AX_ERROR_SUCCESS
        if kind == "rect":
            out_ref._obj.value = alloc("val", ("rect", val))
            return _K_AX_ERROR_SUCCESS
        out_ref._obj.value = alloc(kind, val)
        return _K_AX_ERROR_SUCCESS

    def ax_set_attr(elem: int, attr_ptr: int, val_ptr: int) -> int:
        attr_name = objects[attr_ptr][1]
        if elem == app_elem and attr_name == "AXEnhancedUserInterface" and val_ptr == bool_true:
            # Mirror real Chrome 159: flips AXEnhancedUserInterface to True while returning -25208.
            attrs[(app_elem, "AXEnhancedUserInterface")] = ("bool", True)
            hit_target[0] = text_elem
            return _K_AX_ERROR_NOT_IMPLEMENTED
        return _K_AX_ERROR_ATTR_UNSUPPORTED

    def ax_elem_at_pos(_app: int, x: ctypes.c_float, y: ctypes.c_float, out_ref: Any) -> int:
        assert isinstance(x, ctypes.c_float) and isinstance(y, ctypes.c_float)
        hit_coords.append((float(x.value), float(y.value)))
        out_ref._obj.value = cf_retain(hit_target[0])
        return _K_AX_ERROR_SUCCESS

    def ax_copy_actions(elem: int, out_ref: Any) -> int:
        names = actions_map.get(elem, [])
        str_ptrs = [alloc("str", name) for name in names]
        arr_ptr = alloc("arr", str_ptrs)
        out_ref._obj.value = arr_ptr
        return _K_AX_ERROR_SUCCESS

    def cf_release_with_arr(ptr: int) -> None:
        cf_release(ptr)
        if refcounts[ptr] == 0 and objects[ptr][0] == "arr":
            for child_ptr in objects[ptr][1]:
                cf_release(child_ptr)

    def ax_perform_action(elem: int, act_ptr: int) -> int:
        pressed.append((elem, objects[act_ptr][1]))
        return press_rc[0]

    def ax_val_get(ptr: int, vtype: int, out_ptr: Any) -> int:
        vkind, data = objects[ptr][1]
        if vtype == _K_AX_VALUE_CGRECT and vkind == "rect":
            target = out_ptr._obj
            assert isinstance(target, _CGRect)
            target.origin.x, target.origin.y, target.size.width, target.size.height = data
            return 1
        return 0

    def ax_get_window(elem: int, out_wid: Any) -> int:
        wid = win_ids.get(elem)
        if wid is None:
            return _K_AX_ERROR_FAILURE
        out_wid._obj.value = wid
        return _K_AX_ERROR_SUCCESS

    cf_lib = SimpleNamespace(
        CFRetain=_Fn(cf_retain),
        CFRelease=_Fn(cf_release_with_arr),
        CFGetTypeID=_Fn(lambda ptr: type_ids[objects[ptr][0]]),
        CFEqual=_Fn(lambda a, b: 1 if a == b else 0),
        CFStringGetTypeID=_Fn(lambda: type_ids["str"]),
        CFArrayGetTypeID=_Fn(lambda: type_ids["arr"]),
        CFBooleanGetTypeID=_Fn(lambda: type_ids["bool"]),
        CFNumberGetTypeID=_Fn(lambda: type_ids["num"]),
        CFStringCreateWithCString=_Fn(cf_str_create),
        CFStringGetLength=_Fn(lambda ptr: len(objects[ptr][1])),
        CFStringGetMaximumSizeForEncoding=_Fn(lambda n, _enc: n * 4),
        CFStringGetCString=_Fn(cf_str_get_cstring),
        CFArrayGetCount=_Fn(lambda ptr: len(objects[ptr][1])),
        CFArrayGetValueAtIndex=_Fn(lambda ptr, idx: objects[ptr][1][idx]),
        CFBooleanGetValue=_Fn(lambda ptr: 1 if objects[ptr][1] else 0),
        CFNumberGetValue=_Fn(lambda _p, _t, _o: 0),
        kCFBooleanTrue=bool_true,
        kCFBooleanFalse=bool_false,
    )
    as_lib = SimpleNamespace(
        AXIsProcessTrusted=_Fn(lambda: 1),
        AXUIElementGetTypeID=_Fn(lambda: type_ids["elem"]),
        AXValueGetTypeID=_Fn(lambda: type_ids["val"]),
        AXUIElementCreateApplication=_Fn(lambda _pid: cf_retain(app_elem)),
        AXUIElementSetMessagingTimeout=_Fn(lambda _p, _s: _K_AX_ERROR_SUCCESS),
        AXUIElementCopyAttributeValue=_Fn(ax_copy_attr),
        AXUIElementSetAttributeValue=_Fn(ax_set_attr),
        AXUIElementCopyElementAtPosition=_Fn(ax_elem_at_pos),
        AXUIElementCopyActionNames=_Fn(ax_copy_actions),
        AXUIElementPerformAction=_Fn(ax_perform_action),
        AXValueGetType=_Fn(lambda _p: _K_AX_VALUE_CGRECT),
        AXValueGetValue=_Fn(ax_val_get),
        _AXUIElementGetWindow=_Fn(ax_get_window),
    )

    provider = _MacOSCTypesAXProvider(cf_lib=cf_lib, as_lib=as_lib)
    assert provider.supports_point_activation() is True
    assert as_lib.AXUIElementCopyElementAtPosition.argtypes == [
        ctypes.c_void_p,
        ctypes.c_float,
        ctypes.c_float,
        ctypes.POINTER(ctypes.c_void_p),
    ]

    t_now = [0.0]

    def _step_sleep(dt: float) -> None:
        t_now[0] += dt

    # 1. Chrome lazy AXEnhancedUserInterface enable + retry + AXPress ONCE.
    res_ok = activate_ax_at_point_from_provider(
        provider,
        pid=601,
        x_pt=980.0,
        y_pt=420.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Guide",
        is_protected_title=guard.is_protected_window,
        clock=lambda: t_now[0],
        sleep=_step_sleep,
    )
    assert res_ok.ok is True
    assert pressed == [(summary_elem, "AXPress")]
    assert hit_coords[-1] == (980.0, 420.0)

    # 2. `before_press` raising DispatchAborted("cancelled", ...) still releases 100% of handles!
    def _abort_cancel() -> None:
        raise DispatchAborted("cancelled", "cancelled")

    with pytest.raises(DispatchAborted, match="cancelled"):
        activate_ax_at_point_from_provider(
            provider,
            pid=601,
            x_pt=980.0,
            y_pt=420.0,
            screen_bounds=(0, 0, 1440, 900),
            expected_window_id=7001,
            expected_window_title="Guide",
            is_protected_title=guard.is_protected_window,
            before_press=_abort_cancel,
        )
    assert len(pressed) == 1

    # 3. Secure field refusal & AXPress error paths also release 100% of handles.
    hit_target[0] = sec_elem
    res_sec = activate_ax_at_point_from_provider(
        provider,
        pid=601,
        x_pt=980.0,
        y_pt=420.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Guide",
        is_protected_title=guard.is_protected_window,
    )
    assert res_sec.reason_code == "secure_field"

    hit_target[0] = text_elem
    press_rc[0] = _K_AX_ERROR_FAILURE
    res_err = activate_ax_at_point_from_provider(
        provider,
        pid=601,
        x_pt=980.0,
        y_pt=420.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Guide",
        is_protected_title=guard.is_protected_window,
    )
    assert res_err.reason_code == "ax_press_failed"

    cached_ptrs = set(provider._attr_cache.values())
    for ptr, rc in refcounts.items():
        if ptr in cached_ptrs:
            assert rc == 1
        elif ptr in initial_live:
            assert rc == initial_live[ptr], f"CF leak on seeded {ptr} ({objects[ptr]}): {rc}"
        else:
            assert rc == 0, f"CF leak on transient {ptr} ({objects[ptr]}): {rc}"


async def _start_test_gateway(app: Any) -> tuple[uvicorn.Server, asyncio.Task[None], int]:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        port = int(sock.getsockname()[1])
    uv_cfg = uvicorn.Config(app, host="127.0.0.1", port=port, log_level="error")
    srv = uvicorn.Server(uv_cfg)
    task = asyncio.create_task(srv.serve())
    deadline = asyncio.get_running_loop().time() + 5.0
    while not srv.started:
        if task.done():
            exc = None if task.cancelled() else task.exception()
            raise RuntimeError(f"test gateway failed to start: {exc!r}") from exc
        if asyncio.get_running_loop().time() >= deadline:
            srv.should_exit = True
            task.cancel()
            raise RuntimeError("timed out starting test gateway")
        await asyncio.sleep(0.02)
    return srv, task, port


@pytest.mark.asyncio
async def test_e2e_macos_green_cursor_moves_and_clicks_without_moving_system_pointer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Issue #11 acceptance simulation: pointer stays at A while green cursor clicks B once."""
    from PIL import Image

    system_pointer = (80, 400)  # Point A: user parked over left margin
    quartz_calls: list[str] = []
    ax_calls: list[dict[str, Any]] = []
    wait_for_ptr_calls: list[Any] = []
    section_expanded_count = [0]

    class _ForbidQuartzMove:
        @staticmethod
        def CGEventPost(*args: Any) -> None:
            quartz_calls.append(f"CGEventPost:{args}")
            raise AssertionError("Independent green cursor MUST NOT call CGEventPost")

        @staticmethod
        def CGWarpMouseCursorPosition(*args: Any) -> int:
            quartz_calls.append(f"CGWarpMouseCursorPosition:{args}")
            raise AssertionError("Independent green cursor MUST NOT call CGWarpMouseCursorPosition")

        @staticmethod
        def CGAssociateMouseAndMouseCursorPosition(*args: Any) -> int:
            quartz_calls.append(f"CGAssociateMouseAndMouseCursorPosition:{args}")
            raise AssertionError("Independent green cursor MUST NOT call CGAssociateMouse")

    class _FakeMacChromeRuntime(LocalDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.system = "darwin"
            self._frame_idx = 0

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1440, 900)

        def capture_image(self) -> Image.Image:
            self._frame_idx += 1
            # Vary pixel after expansion so ScreenMonitor observes the expanded page cleanly.
            color = (20, 40, 80) if section_expanded_count[0] == 0 else (20, 120, 80)
            return Image.new("RGB", (128, 80), color)

        def foreground_window(self) -> WindowInfo:
            return WindowInfo(
                title="Release Notes - Google Chrome",
                app_name="Google Chrome",
                owner_name="Google Chrome",
                window_id="cgwin:300:7001",
                readable=True,
                bounds=(0, 25, 1440, 875),
                bundle_id="com.google.Chrome",
            )

        def pointer_position(self) -> tuple[int, int] | None:
            return system_pointer

    def _fake_activate(**kwargs: Any) -> AXActivationResult:
        ax_calls.append(dict(kwargs))
        # Verify system pointer is STILL at A before calling before_press and during activation.
        assert rt.pointer_position() == system_pointer
        before_press = kwargs.get("before_press")
        if callable(before_press):
            before_press()
        section_expanded_count[0] += 1
        return AXActivationResult(
            ok=True, reason_code="ok", detail="ok", role="AXDisclosureTriangle"
        )

    monkeypatch.setattr(desktop_mod, "activate_macos_ax_at_point", _fake_activate)

    rt = _FakeMacChromeRuntime()
    cfg = AppSettings(
        safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40),
        gateway=GatewaySettings(max_fps=15),
    )
    target_b = NormCoord(780, 467)
    actions = [
        DesktopAction(kind=ActionKind.MOVE, target=target_b),
        DesktopAction(kind=ActionKind.CLICK, target=target_b),
        DesktopAction(kind=ActionKind.DONE, reason="expanded section"),
    ]
    srv, task, port = await _start_test_gateway(
        create_gateway_app(cfg, planner=ScriptedPlanner(actions))
    )
    try:
        ctrl = MySkyController(rt, cfg)
        orig_wait = ctrl._wait_for_dispatched_pointer_sync

        def _spy_wait(*args: Any, **kwargs: Any) -> tuple[int, int] | None:
            wait_for_ptr_calls.append((args, kwargs))
            return orig_wait(*args, **kwargs)

        ctrl._wait_for_dispatched_pointer_sync = _spy_wait  # type: ignore[method-assign]
        with patch.dict(sys.modules, {"Quartz": _ForbidQuartzMove}):
            summary = await asyncio.wait_for(
                ctrl.run_goal(
                    "Expand the collapsed section on the right",
                    gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                ),
                timeout=8.0,
            )
    finally:
        srv.should_exit = True
        await task

    assert summary.completed is True, summary
    assert section_expanded_count[0] == 1
    assert len(ax_calls) == 1
    expected_bx, expected_by = target_b.to_device_px(1440, 900)
    assert ax_calls[0]["pid"] == 300
    assert ax_calls[0]["expected_window_id"] == 7001
    assert ax_calls[0]["x_pt"] == float(expected_bx)
    assert ax_calls[0]["y_pt"] == float(expected_by)
    assert rt.green_cursor_position() == (expected_bx, expected_by)
    assert rt.green_cursor_norm() == target_b
    assert rt.pointer_position() == system_pointer
    assert quartz_calls == []
    assert wait_for_ptr_calls == []


@pytest.mark.asyncio
async def test_independent_click_cancel_window_switch_and_takeover_detection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Cancel, foreground switch, and physical pointer drift from A all stop AXPress safely."""

    async def _run_scenario(mode: str) -> tuple[_DispatchOutcome, str, int]:
        ptr = [(80, 400)]
        fg = [
            WindowInfo(
                title="Page - Google Chrome",
                app_name="Google Chrome",
                owner_name="Google Chrome",
                window_id="cgwin:300:7001",
                readable=True,
                bounds=(0, 25, 1440, 875),
                bundle_id="com.google.Chrome",
            )
        ]
        pressed = [0]
        ctrl_box: list[MySkyController] = []

        class _Rt(LocalDesktopRuntime):
            def __init__(self) -> None:
                super().__init__()
                self.system = "darwin"

            def screen_bounds(self) -> tuple[int, int, int, int]:
                return (1920, 80, 1440, 900)

            def foreground_window(self) -> WindowInfo:
                return fg[0]

            def pointer_position(self) -> tuple[int, int] | None:
                return ptr[0]

        def _fake_activate(**kwargs: Any) -> AXActivationResult:
            # Verify multi-monitor non-zero display origin is included in logical point coords.
            assert kwargs["x_pt"] == float(1920 + NormCoord(750, 500).to_device_px(1440, 900)[0])
            assert kwargs["y_pt"] == float(80 + NormCoord(750, 500).to_device_px(1440, 900)[1])
            if mode == "cancel_before_press":
                ctrl_box[0].cancel()
            elif mode == "switch_to_protected_before_press":
                fg[0] = WindowInfo(
                    title="1Password",
                    app_name="1Password",
                    owner_name="1Password",
                    window_id="cgwin:999:9001",
                    readable=True,
                    bundle_id="com.1password.1password",
                )
            elif mode == "human_move_before_press":
                ptr[0] = (180, 400)  # 100px away from baseline A (80, 400)

            before_press = kwargs.get("before_press")
            if callable(before_press):
                before_press()

            pressed[0] += 1
            if mode == "human_move_during_press":
                ptr[0] = (180, 400)
            return AXActivationResult(ok=True, reason_code="ok", detail="ok", role="AXButton")

        monkeypatch.setattr(desktop_mod, "activate_macos_ax_at_point", _fake_activate)
        rt = _Rt()
        cfg = AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40))
        ctrl = MySkyController(rt, cfg)
        ctrl_box.append(ctrl)
        tok = _RunToken(1, asyncio.get_running_loop(), guard=ctrl.guard)
        ctrl._active_token = tok
        ctrl.guard.record_dispatched_pointer((80, 400))

        act = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(750, 500))
        outcome, _rec, detail = await asyncio.to_thread(
            ctrl._safe_dispatch_sync,
            act,
            f"act-{mode}",
            "Page - Google Chrome",
            tok,
            expected_window=fg[0],
        )
        return outcome, detail, pressed[0]

    out_can, _det_can, p_can = await _run_scenario("cancel_before_press")
    assert out_can is _DispatchOutcome.CANCELLED and p_can == 0

    out_prot, det_prot, p_prot = await _run_scenario("switch_to_protected_before_press")
    assert out_prot is _DispatchOutcome.BLOCKED and "protected" in det_prot.lower() and p_prot == 0

    out_pre_mv, det_pre_mv, p_pre_mv = await _run_scenario("human_move_before_press")
    assert (
        out_pre_mv is _DispatchOutcome.BLOCKED
        and "takeover" in det_pre_mv.lower()
        and p_pre_mv == 0
    )

    out_post_mv, det_post_mv, p_post_mv = await _run_scenario("human_move_during_press")
    assert (
        out_post_mv is _DispatchOutcome.DISPATCHED
        and "takeover" in det_post_mv.lower()
        and p_post_mv == 1
    )


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("action", "ax_result", "expected_sub", "strict_env"),
    [
        (
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(780, 460)),
            AXActivationResult(
                ok=False,
                reason_code="ax_not_trusted",
                detail=(
                    "blocked: macOS independent activation unavailable "
                    "(Accessibility permission not granted)"
                ),
            ),
            "accessibility permission",
            False,
        ),
        (
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(780, 460)),
            AXActivationResult(
                ok=False,
                reason_code="protected_window",
                detail="blocked: protected target window",
            ),
            "protected",
            False,
        ),
        (
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(780, 460)),
            AXActivationResult(
                ok=False,
                reason_code="secure_field",
                detail=(
                    "blocked: macOS independent activation unavailable "
                    "(secure password field cannot be clicked automatically)"
                ),
            ),
            "secure password field",
            False,
        ),
        (
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(780, 460)),
            AXActivationResult(
                ok=False,
                reason_code="no_pressable_target",
                detail=(
                    "blocked: macOS independent activation unavailable "
                    "(no clickable accessibility control at target)"
                ),
            ),
            "no clickable accessibility control",
            False,
        ),
        (
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(780, 460)),
            AXActivationResult(
                ok=False,
                reason_code="no_pressable_target",
                detail=(
                    "blocked: macOS independent activation unavailable "
                    "(no clickable accessibility control at target)"
                ),
            ),
            "no clickable accessibility control",
            True,
        ),
        (
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(780, 460)),
            AXActivationResult(
                ok=False,
                reason_code="target_disabled",
                detail=(
                    "blocked: macOS independent activation unavailable (target control is disabled)"
                ),
            ),
            "disabled",
            False,
        ),
        (
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(780, 460)),
            AXActivationResult(
                ok=False,
                reason_code="target_disabled",
                detail=(
                    "blocked: macOS independent activation unavailable (target control is disabled)"
                ),
            ),
            "disabled",
            True,
        ),
        (
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(780, 460)),
            AXActivationResult(
                ok=False,
                reason_code="ax_press_failed",
                detail=(
                    "blocked: macOS independent activation unavailable "
                    "(AXPress failed, AXError=-25200)"
                ),
                ax_error=-25200,
            ),
            "axpress failed",
            False,
        ),
        (
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(780, 460)),
            AXActivationResult(
                ok=False,
                reason_code="ax_press_failed",
                detail=(
                    "blocked: macOS independent activation unavailable "
                    "(AXPress failed, AXError=-25200)"
                ),
                ax_error=-25200,
            ),
            "axpress failed",
            True,
        ),
        (
            DesktopAction(kind=ActionKind.DOUBLE_CLICK, target=NormCoord(780, 460)),
            None,
            "double_click requires moving the macos pointer",
            False,
        ),
        (
            DesktopAction(kind=ActionKind.RIGHT_CLICK, target=NormCoord(780, 460)),
            None,
            "right_click requires moving the macos pointer",
            False,
        ),
        (
            DesktopAction(
                kind=ActionKind.DRAG,
                target=NormCoord(700, 400),
                end_target=NormCoord(850, 500),
            ),
            None,
            "drag requires moving the macos pointer",
            True,
        ),
    ],
)
async def test_unavailable_independent_activation_pauses_and_never_moves_system_pointer(
    monkeypatch: pytest.MonkeyPatch,
    action: DesktopAction,
    ax_result: AXActivationResult | None,
    expected_sub: str,
    strict_env: bool,
) -> None:
    """When independent activation is unavailable, pause with clear reason and ZERO Quartz moves."""
    from PIL import Image

    if strict_env:
        monkeypatch.setenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", "1")
    else:
        monkeypatch.delenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", raising=False)

    quartz_touched: list[str] = []

    class _ForbidQuartz:
        @staticmethod
        def CGEventPost(*_a: Any) -> None:
            quartz_touched.append("CGEventPost")

        @staticmethod
        def CGWarpMouseCursorPosition(*_a: Any) -> int:
            quartz_touched.append("CGWarpMouseCursorPosition")
            return 0

        @staticmethod
        def CGAssociateMouseAndMouseCursorPosition(*_a: Any) -> int:
            quartz_touched.append("CGAssociateMouseAndMouseCursorPosition")
            return 0

    class _Rt(LocalDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.system = "darwin"

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1440, 900)

        def capture_image(self) -> Image.Image:
            return Image.new("RGB", (64, 48), (15, 25, 45))

        def foreground_window(self) -> WindowInfo:
            return WindowInfo(
                title="Canvas App - Google Chrome",
                app_name="Google Chrome",
                owner_name="Google Chrome",
                window_id="cgwin:300:7001",
                readable=True,
                bounds=(0, 25, 1440, 875),
                bundle_id="com.google.Chrome",
            )

        def pointer_position(self) -> tuple[int, int] | None:
            return (80, 400)

    if ax_result is not None:
        monkeypatch.setattr(desktop_mod, "activate_macos_ax_at_point", lambda **_kw: ax_result)

    rt = _Rt()
    cfg = AppSettings(
        safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40),
        gateway=GatewaySettings(max_fps=15),
    )
    srv, task, port = await _start_test_gateway(
        create_gateway_app(
            cfg, planner=ScriptedPlanner([action, DesktopAction(kind=ActionKind.DONE)])
        )
    )
    try:
        ctrl = MySkyController(rt, cfg)
        with patch.dict(sys.modules, {"Quartz": _ForbidQuartz}):
            summary = await asyncio.wait_for(
                ctrl.run_goal("pause-check", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
                timeout=8.0,
            )
    finally:
        srv.should_exit = True
        await task

    assert summary.completed is False
    assert expected_sub in summary.reason.lower()
    assert quartz_touched == []
    assert rt.pointer_position() == (80, 400)
    wire_code = MySkyController._wire_rejection_code(summary.reason, blocked=True, denied=False)
    expected_wire = (
        "blocked:protected_foreground"
        if ax_result is not None and ax_result.reason_code == "protected_window"
        else "blocked:independent_activation_unavailable"
    )
    assert wire_code == expected_wire
    assert wire_code in WIRE_REJECTION_CODES
    assert (
        gateway_server_mod._sanitize_receipt_detail(wire_code, ok=False, blocked=True) == wire_code
    )


def test_independent_cursor_platform_boundaries_and_doctor_warning(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Linux, VirtualDesktopRuntime, and explicit env override preserve expected contracts."""
    rt_linux = LocalDesktopRuntime()
    rt_linux.system = "linux"
    click_act = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500))
    scroll_act = DesktopAction(kind=ActionKind.SCROLL, target=NormCoord(500, 500), delta_y=-3)
    assert rt_linux.uses_independent_cursor() is False
    assert rt_linux.uses_independent_cursor(click_act) is False
    with patch.object(rt_linux, "screen_bounds", return_value=(0, 0, 1000, 1000)):
        assert rt_linux.expected_pointer_after(click_act) == (500, 500)

    v_rt = VirtualDesktopRuntime()
    assert v_rt.uses_independent_cursor() is False
    assert v_rt.uses_independent_cursor(click_act) is False

    rt_mac = LocalDesktopRuntime()
    rt_mac.system = "darwin"
    assert rt_mac.uses_independent_cursor(click_act) is True
    assert rt_mac.uses_independent_cursor(scroll_act) is False
    assert rt_mac.expected_pointer_after(click_act) is None
    with patch.object(rt_mac, "screen_bounds", return_value=(0, 0, 1000, 1000)):
        assert rt_mac.expected_pointer_after(scroll_act) == (500, 500)

    monkeypatch.setenv("MYSKY_MACOS_INDEPENDENT_CURSOR", "0")
    assert rt_mac.uses_independent_cursor(click_act) is False
    monkeypatch.delenv("MYSKY_MACOS_INDEPENDENT_CURSOR", raising=False)
    assert rt_mac.uses_independent_cursor(click_act) is True

    monkeypatch.setattr(desktop_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(desktop_mod, "macos_ax_is_trusted", lambda: False)
    report = doctor_checks()
    assert any(
        "AXIsProcessTrusted" in w and "independent green-cursor clicking" in w
        for w in report["warnings"]
    )
    assert ax_mod._ENHANCED_UI_PIDS is not None
    assert callable(warm_macos_ax_for_pid)


def test_chrome159_not_implemented_post_read_and_4_5s_hydration_window() -> None:
    """Chrome returning -25208 while flipping AXEnhancedUserInterface=True hydrates within 4.5s."""
    _clear_enhanced_ui_cache()
    assert _CHROME_AX_INIT_BUDGET_S == 4.5
    assert _CHROME_AX_INIT_POLL_S == 0.05

    win = _make_chrome_window()
    scroll_area = _ActionNode(
        role="AXScrollArea",
        window=win,
        parent=win,
        window_id=7001,
        frame=(0.0, 100.0, 1440.0, 800.0),
    )
    summary = _ActionNode(
        role="AXDisclosureTriangle",
        window=win,
        parent=scroll_area,
        window_id=7001,
        frame=(900.0, 400.0, 280.0, 42.0),
        actions=("AXPress",),
    )

    now = [0.0]
    sleeps: list[float] = []
    enabled_at: list[float | None] = [None]

    def _clock() -> float:
        return now[0]

    def _sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    def _hit(_x: float, _y: float) -> tuple[int, _ActionNode | None]:
        # Real Apple Silicon Chrome 159 cold hydration takes ~2.2-3.9s before leaving AXScrollArea.
        if enabled_at[0] is not None and (now[0] - enabled_at[0]) >= 3.2:
            return (_K_AX_ERROR_SUCCESS, summary)
        return (_K_AX_ERROR_SUCCESS, scroll_area)

    prov = _FakeAXActionProvider(
        hit_resolver=_hit,
        enhanced_ui_initial=False,
        accept_enhanced_ui=True,
        enhanced_ui_set_error=_K_AX_ERROR_NOT_IMPLEMENTED,
        accept_manual_ax=False,
        on_set_enhanced=lambda _a, _v: enabled_at.__setitem__(0, now[0]),
    )
    res = activate_ax_at_point_from_provider(
        prov,
        pid=1590,
        x_pt=960.0,
        y_pt=420.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        clock=_clock,
        sleep=_sleep,
    )
    assert res.ok is True
    assert summary.pressed_count == 1
    assert ("AXEnhancedUserInterface", True) in prov.set_attr_calls
    assert 3.2 <= sum(sleeps) <= 3.3
    assert 1590 in ax_mod._ENHANCED_UI_HYDRATED_PIDS
    assert prov.live_handles == {}

    # Subsequent blank-area click on the hydrated PID fast-fails with ZERO sleep and ZERO set_attr.
    sleeps.clear()
    prov_blank = _FakeAXActionProvider(
        hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, scroll_area),
        enhanced_ui_initial=True,
    )
    res_blank = activate_ax_at_point_from_provider(
        prov_blank,
        pid=1590,
        x_pt=120.0,
        y_pt=420.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        clock=_clock,
        sleep=_sleep,
    )
    assert res_blank.ok is False
    assert res_blank.reason_code == "no_pressable_target"
    assert sleeps == []
    assert prov_blank.set_attr_calls == []
    assert prov_blank.live_handles == {}

    # Mid-hydration human takeover / window switch via `before_press` aborts on the 1st poll step
    # without marking the PID hydrated and with zero handle leaks.
    _clear_enhanced_ui_cache()
    sleeps.clear()
    now[0] = 0.0
    prov_abort = _FakeAXActionProvider(
        hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, scroll_area),
        enhanced_ui_initial=False,
        accept_enhanced_ui=True,
        enhanced_ui_set_error=_K_AX_ERROR_NOT_IMPLEMENTED,
    )

    def _takeover_mid_wait() -> None:
        raise DispatchAborted("blocked", "Human pointer takeover detected; yielding control")

    with pytest.raises(DispatchAborted, match="takeover"):
        activate_ax_at_point_from_provider(
            prov_abort,
            pid=1591,
            x_pt=960.0,
            y_pt=420.0,
            screen_bounds=(0, 0, 1440, 900),
            expected_window_id=7001,
            expected_window_title="Docs",
            before_press=_takeover_mid_wait,
            clock=_clock,
            sleep=_sleep,
        )
    assert len(sleeps) == 1
    assert 1591 not in ax_mod._ENHANCED_UI_HYDRATED_PIDS
    assert prov_abort.press_calls == []
    assert prov_abort.live_handles == {}


def test_two_layer_warmup_shared_deadline_protected_skip_and_manual_ax_only(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Warm-up shares the 4.5s deadline, skips protected apps, and never loops on manual-AX apps."""
    from PIL import Image

    _clear_enhanced_ui_cache()
    win = _make_chrome_window()
    scroll_area = _ActionNode(
        role="AXScrollArea",
        window=win,
        parent=win,
        window_id=7001,
        frame=(0.0, 100.0, 1440.0, 800.0),
    )
    summary = _ActionNode(
        role="AXDisclosureTriangle",
        window=win,
        parent=scroll_area,
        window_id=7001,
        frame=(900.0, 400.0, 280.0, 42.0),
        actions=("AXPress",),
    )

    now = [0.0]
    sleeps: list[float] = []

    def _clock() -> float:
        return now[0]

    def _sleep(dt: float) -> None:
        sleeps.append(dt)
        now[0] += dt

    # 1. Pre-warm at t=0.0 (Chrome returns -25208 but flips AXEnhancedUserInterface=True).
    def _hit_warm(_x: float, _y: float) -> tuple[int, _ActionNode | None]:
        return (_K_AX_ERROR_SUCCESS, summary if now[0] >= 3.2 else scroll_area)

    prov = _FakeAXActionProvider(
        hit_resolver=_hit_warm,
        enhanced_ui_initial=False,
        accept_enhanced_ui=True,
        enhanced_ui_set_error=_K_AX_ERROR_NOT_IMPLEMENTED,
    )
    assert warm_ax_for_pid_from_provider(prov, 1601, clock=_clock) is True
    assert prov.set_attr_calls == [
        ("AXEnhancedUserInterface", True),
        ("AXManualAccessibility", True),
    ]
    assert prov.live_handles == {}
    # Second warm-up on the same PID is an instant cached no-op (zero extra IPC).
    prov.set_attr_calls.clear()
    assert warm_ax_for_pid_from_provider(prov, 1601, clock=_clock) is False
    assert prov.set_attr_calls == []

    # Click arrives at t=2.0s (during model inference/move); shares t=0.0 + 4.5s deadline and
    # only waits the remaining ~1.2s until hydration completes at t=3.2s.
    now[0] = 2.0
    res = activate_ax_at_point_from_provider(
        prov,
        pid=1601,
        x_pt=960.0,
        y_pt=420.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        clock=_clock,
        sleep=_sleep,
    )
    assert res.ok is True
    assert summary.pressed_count == 1
    assert prov.set_attr_calls == []
    assert 1.15 <= sum(sleeps) <= 1.30
    assert 1601 in ax_mod._ENHANCED_UI_HYDRATED_PIDS
    assert prov.live_handles == {}

    # 2. Pre-warmed PID whose 4.5s window already elapsed fast-fails on blank click with 0 sleep.
    now[0] = 10.0
    sleeps.clear()
    prov_late = _FakeAXActionProvider(
        hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, scroll_area),
        enhanced_ui_initial=False,
        accept_enhanced_ui=True,
        enhanced_ui_set_error=_K_AX_ERROR_NOT_IMPLEMENTED,
    )
    assert warm_ax_for_pid_from_provider(prov_late, 1602, clock=_clock) is True
    now[0] = 15.0  # > 10.0 + 4.5s
    res_late = activate_ax_at_point_from_provider(
        prov_late,
        pid=1602,
        x_pt=120.0,
        y_pt=420.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        clock=_clock,
        sleep=_sleep,
    )
    assert res_late.ok is False
    assert res_late.reason_code == "no_pressable_target"
    assert sleeps == []
    assert 1602 in ax_mod._ENHANCED_UI_HYDRATED_PIDS

    # 3. Neon P2-2: Electron app supporting ONLY write-only AXManualAccessibility while
    # AXEnhancedUserInterface stays False must NOT re-trigger 4.5s wait on subsequent blank clicks.
    now[0] = 20.0
    sleeps.clear()
    prov_electron = _FakeAXActionProvider(
        hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, scroll_area),
        enhanced_ui_initial=False,
        manual_ax_initial=None,
        accept_enhanced_ui=False,
        accept_manual_ax=True,
        manual_ax_write_only=True,
    )
    res_el1 = activate_ax_at_point_from_provider(
        prov_electron,
        pid=1603,
        x_pt=120.0,
        y_pt=420.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        clock=_clock,
        sleep=_sleep,
    )
    assert res_el1.ok is False
    assert res_el1.reason_code == "no_pressable_target"
    assert 4.45 <= sum(sleeps) <= 4.55
    assert 1603 in ax_mod._ENHANCED_UI_HYDRATED_PIDS

    sleeps.clear()
    prov_electron.set_attr_calls.clear()
    res_el2 = activate_ax_at_point_from_provider(
        prov_electron,
        pid=1603,
        x_pt=120.0,
        y_pt=420.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        clock=_clock,
        sleep=_sleep,
    )
    assert res_el2.ok is False
    assert res_el2.reason_code == "no_pressable_target"
    assert sleeps == []
    assert prov_electron.set_attr_calls == []
    assert prov_electron.live_handles == {}

    # 4. LocalDesktopRuntime Layer-1 hooks warm non-protected apps on foreground_window,
    # capture_image, and MOVE, while skipping protected apps and swallowing errors.
    warmed_pids: list[int] = []
    monkeypatch.setattr(
        desktop_mod, "warm_macos_ax_for_pid", lambda pid: (warmed_pids.append(pid), True)[1]
    )

    chrome_win = WindowInfo(
        title="Docs - Google Chrome",
        app_name="Google Chrome",
        owner_name="Google Chrome",
        window_id="cgwin:2101:7001",
        readable=True,
        bundle_id="com.google.Chrome",
    )
    onepass_win = WindowInfo(
        title="1Password",
        app_name="1Password",
        owner_name="1Password",
        window_id="cgwin:2102:7002",
        readable=True,
        bundle_id="com.1password.1password",
    )
    settings_win = WindowInfo(
        title="System Settings",
        app_name="System Settings",
        owner_name="System Settings",
        window_id="cgwin:2103:7003",
        readable=True,
        bundle_id="com.apple.systempreferences",
    )

    rt = LocalDesktopRuntime()
    rt.system = "darwin"
    monkeypatch.setattr(rt, "_macos_foreground_inprocess", lambda: chrome_win)
    assert rt.foreground_window() == chrome_win
    assert warmed_pids == [2101]

    # Protected windows must NEVER be warmed.
    warmed_pids.clear()
    monkeypatch.setattr(rt, "_macos_foreground_inprocess", lambda: onepass_win)
    rt.foreground_window()
    monkeypatch.setattr(rt, "_macos_foreground_inprocess", lambda: settings_win)
    rt.foreground_window()
    assert warmed_pids == []

    # capture_image and MOVE also trigger warm-up for custom foreground_window overrides.
    class _SubRt(LocalDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.system = "darwin"

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1440, 900)

        def foreground_window(self) -> WindowInfo:
            return chrome_win

        def _grab_mss(self) -> Image.Image:
            return Image.new("RGB", (16, 16), (0, 0, 0))

    sub_rt = _SubRt()
    monkeypatch.setenv("MYSKY_MACOS_CAPTURE_BACKEND", "mss")
    sub_rt.capture_image()
    assert warmed_pids == [2101]
    warmed_pids.clear()
    rec_move = sub_rt.dispatch(
        DesktopAction(kind=ActionKind.MOVE, target=NormCoord(500, 500)), "m-warm"
    )
    assert rec_move.ok is True
    assert warmed_pids == [2101]

    # Warm-up failures are swallowed cleanly without blocking MOVE or foreground_window.
    def _boom(_pid: int) -> bool:
        raise RuntimeError("transient AX error")

    monkeypatch.setattr(desktop_mod, "warm_macos_ax_for_pid", _boom)
    rec_move2 = sub_rt.dispatch(
        DesktopAction(kind=ActionKind.MOVE, target=NormCoord(520, 500)), "m-warm2"
    )
    assert rec_move2.ok is True


def test_neon_p1_1_semantic_control_inside_secure_text_field_blocked_unconditionally() -> None:
    """Semantic AXButton inside AXSecureTextField is blocked as `secure_field` even without title guard."""
    _clear_enhanced_ui_cache()
    guard = SafetyGuard(SafetySettings())
    win = _make_chrome_window()
    web = _ActionNode(
        role="AXWebArea",
        window=win,
        parent=win,
        window_id=7001,
        frame=(0.0, 100.0, 1440.0, 800.0),
    )

    # Case 1: "Show password" eye button directly inside AXSecureTextField.
    sec_field = _ActionNode(
        role="AXSecureTextField",
        window=win,
        parent=web,
        window_id=7001,
        frame=(860.0, 396.0, 260.0, 44.0),
    )
    eye_btn = _ActionNode(
        role="AXButton",
        window=win,
        parent=sec_field,
        window_id=7001,
        frame=(1080.0, 404.0, 28.0, 28.0),
        actions=("AXPress",),
    )

    # Case 2: Nested via intermediate AXGroup inside AXTextField(subrole="AXSecureTextField").
    sec_subrole_field = _ActionNode(
        role="AXTextField",
        subrole="AXSecureTextField",
        window=win,
        parent=web,
        window_id=7001,
        frame=(860.0, 396.0, 260.0, 44.0),
    )
    inner_group = _ActionNode(
        role="AXGroup",
        window=win,
        parent=sec_subrole_field,
        window_id=7001,
        frame=(1070.0, 400.0, 44.0, 36.0),
    )
    nested_eye = _ActionNode(
        role="AXButton",
        window=win,
        parent=inner_group,
        window_id=7001,
        frame=(1080.0, 404.0, 28.0, 28.0),
        actions=("AXPress",),
    )

    # Case 3: AXButton inside AXTextField whose AXSubrole IPC query fails (fail-closed -> secure_field).
    err_text_field = _ActionNode(
        role="AXTextField",
        subrole_error=True,
        window=win,
        parent=web,
        window_id=7001,
        frame=(860.0, 396.0, 260.0, 44.0),
    )
    autofill_btn = _ActionNode(
        role="AXButton",
        window=win,
        parent=err_text_field,
        window_id=7001,
        frame=(1080.0, 404.0, 28.0, 28.0),
        actions=("AXPress",),
    )

    cases = [
        (eye_btn, sec_field, None),
        (eye_btn, sec_field, guard.is_protected_window),
        (nested_eye, sec_subrole_field, None),
        (autofill_btn, err_text_field, None),
    ]
    for idx, (btn_node, sec_ancestor, prot_cb) in enumerate(cases):
        prov = _FakeAXActionProvider(
            hit_resolver=lambda _x, _y, n=btn_node: (_K_AX_ERROR_SUCCESS, n)
        )
        res = activate_ax_at_point_from_provider(
            prov,
            pid=1700 + idx,
            x_pt=1092.0,
            y_pt=418.0,
            screen_bounds=(0, 0, 1440, 900),
            expected_window_id=7001,
            expected_window_title="Docs",
            is_protected_title=prot_cb,
        )
        assert res.ok is False
        assert res.reason_code == "secure_field"
        assert btn_node.pressed_count == 0
        assert prov.press_calls == []
        sec_reads = {attr for nid, attr in prov.attr_reads if nid == id(sec_ancestor)}
        assert sec_reads.isdisjoint({"AXValue", "AXTitle", "AXDescription", "AXPlaceholderValue"})
        assert prov.live_handles == {}


def test_neon_p1_2_empty_role_and_failed_subrole_fail_closed_while_missing_subrole_passes() -> None:
    """Empty AXRole or non-missing AXSubrole IPC error fails closed; normal missing subrole passes."""
    _clear_enhanced_ui_cache()
    win = _make_chrome_window()
    web = _ActionNode(
        role="AXWebArea",
        window=win,
        parent=win,
        window_id=7001,
        frame=(0.0, 100.0, 1440.0, 800.0),
    )

    # 1. Hit node with empty AXRole fails closed.
    empty_role_hit = _ActionNode(
        role="",
        window=win,
        parent=web,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )
    # 2. Hit node with non-missing AXSubrole IPC failure fails closed.
    subrole_err_hit = _ActionNode(
        role="AXButton",
        subrole_error=True,
        window=win,
        parent=web,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )
    # 3. Enclosing ancestor with empty AXRole fails closed even with is_protected_title=None.
    empty_role_anc = _ActionNode(
        role="",
        window=win,
        parent=web,
        window_id=7001,
        frame=(880.0, 390.0, 220.0, 60.0),
    )
    btn_in_empty_anc = _ActionNode(
        role="AXButton",
        window=win,
        parent=empty_role_anc,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )
    # 4. Enclosing ancestor with non-missing AXSubrole IPC error fails closed even without title guard.
    subrole_err_anc = _ActionNode(
        role="AXGroup",
        subrole_error=True,
        window=win,
        parent=web,
        window_id=7001,
        frame=(880.0, 390.0, 220.0, 60.0),
    )
    btn_in_err_anc = _ActionNode(
        role="AXButton",
        window=win,
        parent=subrole_err_anc,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )

    fail_nodes = [empty_role_hit, subrole_err_hit, btn_in_empty_anc, btn_in_err_anc]
    for idx, node in enumerate(fail_nodes):
        prov = _FakeAXActionProvider(hit_resolver=lambda _x, _y, n=node: (_K_AX_ERROR_SUCCESS, n))
        res = activate_ax_at_point_from_provider(
            prov,
            pid=1800 + idx,
            x_pt=960.0,
            y_pt=418.0,
            screen_bounds=(0, 0, 1440, 900),
            expected_window_id=7001,
            expected_window_title="Docs",
            is_protected_title=None,
        )
        assert res.ok is False
        assert res.reason_code == "protected_window"
        assert node.pressed_count == 0
        assert prov.press_calls == []
        assert prov.live_handles == {}

    # 5. Control: normal AXButton & AXGroup with missing AXSubrole (missing=True, failed=False) PASS.
    normal_group = _ActionNode(
        role="AXGroup",
        subrole="",
        window=win,
        parent=web,
        window_id=7001,
        frame=(880.0, 390.0, 220.0, 60.0),
    )
    normal_btn = _ActionNode(
        role="AXButton",
        subrole="",
        window=win,
        parent=normal_group,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )
    prov_ok = _FakeAXActionProvider(hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, normal_btn))
    res_ok = activate_ax_at_point_from_provider(
        prov_ok,
        pid=1810,
        x_pt=960.0,
        y_pt=418.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        is_protected_title=None,
    )
    assert res_ok.ok is True
    assert normal_btn.pressed_count == 1
    assert prov_ok.live_handles == {}


def test_neon_p2_1_disabled_generic_ancestor_blocks_clickable_child_text() -> None:
    """Clickable generic AXStaticText inside a disabled clickable AXGroup returns target_disabled."""
    _clear_enhanced_ui_cache()
    win = _make_chrome_window()
    web = _ActionNode(
        role="AXWebArea",
        window=win,
        parent=win,
        window_id=7001,
        frame=(0.0, 100.0, 1440.0, 800.0),
    )
    disabled_group = _ActionNode(
        role="AXGroup",
        enabled=False,
        window=win,
        parent=web,
        window_id=7001,
        frame=(880.0, 395.0, 240.0, 44.0),
        actions=("AXPress",),
    )
    child_text = _ActionNode(
        role="AXStaticText",
        enabled=True,
        window=win,
        parent=disabled_group,
        window_id=7001,
        frame=(900.0, 406.0, 180.0, 22.0),
        actions=("AXPress",),
    )
    prov = _FakeAXActionProvider(hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, child_text))
    res = activate_ax_at_point_from_provider(
        prov,
        pid=1901,
        x_pt=960.0,
        y_pt=418.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
    )
    assert res.ok is False
    assert res.reason_code == "target_disabled"
    assert child_text.pressed_count == 0
    assert disabled_group.pressed_count == 0
    assert prov.press_calls == []
    assert prov.live_handles == {}


def test_astra_p1_1_parent_ipc_error_wrong_cftype_missing_root_cycle_and_depth_truncation() -> None:
    """Fail closed when AXParent errors, returns wrong CFType, loops, truncates, or lacks root."""
    _clear_enhanced_ui_cache()
    guard = SafetyGuard(SafetySettings())
    win = _make_chrome_window()
    web = _ActionNode(
        role="AXWebArea",
        window=win,
        parent=win,
        window_id=7001,
        frame=(0.0, 100.0, 1440.0, 800.0),
    )

    # 1. Child AXButton under password field or protected sheet whose AXParent returns -25204.
    btn_parent_err = _ActionNode(
        role="AXButton",
        window=win,
        parent=None,
        parent_error=_K_AX_ERROR_CANNOT_COMPLETE,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )
    # 2. Orphan AXButton (AXParent missing before reaching AXWindow / AXApplication).
    btn_orphan = _ActionNode(
        role="AXButton",
        window=win,
        parent=None,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )
    # 3. Intermediate AXGroup with missing AXParent (detached subtree).
    detached_group = _ActionNode(
        role="AXGroup",
        window=win,
        parent=None,
        window_id=7001,
        frame=(880.0, 390.0, 220.0, 60.0),
    )
    btn_detached = _ActionNode(
        role="AXButton",
        window=win,
        parent=detached_group,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )
    # 4. Self-loop and 2-node parent cycle.
    btn_self_loop = _ActionNode(
        role="AXButton",
        window=win,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )
    btn_self_loop.parent = btn_self_loop

    cyc_a = _ActionNode(
        role="AXGroup",
        window=win,
        window_id=7001,
        frame=(880.0, 390.0, 220.0, 60.0),
    )
    cyc_b = _ActionNode(
        role="AXGroup",
        window=win,
        parent=cyc_a,
        window_id=7001,
        frame=(880.0, 390.0, 220.0, 60.0),
    )
    cyc_a.parent = cyc_b
    btn_two_cycle = _ActionNode(
        role="AXButton",
        window=win,
        parent=cyc_a,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )

    # 5. Depth > _MAX_WINDOW_WALK_DEPTH (65 nested AXGroups below AXWindow) fails closed.
    deep_parent: _ActionNode = web
    for _ in range(_MAX_WINDOW_WALK_DEPTH + 1):
        deep_parent = _ActionNode(
            role="AXGroup",
            window=win,
            parent=deep_parent,
            window_id=7001,
            frame=(880.0, 390.0, 220.0, 60.0),
        )
    btn_too_deep = _ActionNode(
        role="AXButton",
        window=win,
        parent=deep_parent,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )

    # 6. AXParent -25204 during _resolve_target_once upward walk also fails closed (no fallback).
    broken_group = _ActionNode(
        role="AXGroup",
        window=win,
        parent_error=_K_AX_ERROR_CANNOT_COMPLETE,
        window_id=7001,
        frame=(880.0, 390.0, 220.0, 60.0),
    )
    text_in_broken = _ActionNode(
        role="AXStaticText",
        window=win,
        parent=broken_group,
        window_id=7001,
        frame=(900.0, 406.0, 160.0, 22.0),
        actions=("AXPress",),
    )

    fail_nodes = [
        btn_parent_err,
        btn_orphan,
        btn_detached,
        btn_self_loop,
        btn_two_cycle,
        btn_too_deep,
        text_in_broken,
    ]
    for idx, node in enumerate(fail_nodes):
        prov = _FakeAXActionProvider(hit_resolver=lambda _x, _y, n=node: (_K_AX_ERROR_SUCCESS, n))
        res = activate_ax_at_point_from_provider(
            prov,
            pid=2000 + idx,
            x_pt=960.0,
            y_pt=418.0,
            screen_bounds=(0, 0, 1440, 900),
            expected_window_id=7001,
            expected_window_title="Docs",
            is_protected_title=guard.is_protected_window,
        )
        assert res.ok is False
        assert res.reason_code == "protected_window"
        assert node.pressed_count == 0
        assert prov.press_calls == []
        assert prov.live_handles == {}

    # 7. External minimal provider stub without `parent_status()` still fails closed via fallback.
    class _MinimalNoStatusProvider(_FakeAXActionProvider):
        parent_status = None  # type: ignore[assignment]

        def parent(self, node: _ActionNode) -> Any | None:
            if node.parent_error is not None or node.parent is None:
                return None
            return self._retain(node.parent)

    prov_min = _MinimalNoStatusProvider(
        hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, btn_orphan)
    )
    res_min = activate_ax_at_point_from_provider(
        prov_min,
        pid=2010,
        x_pt=960.0,
        y_pt=418.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
        is_protected_title=guard.is_protected_window,
    )
    assert res_min.ok is False
    assert res_min.reason_code == "protected_window"
    assert prov_min.press_calls == []
    assert prov_min.live_handles == {}

    # 8. Real ctypes `_MacOSCTypesAXProvider`: AXParent = -25204, wrong CFType (CFString), and
    # CFNull all fail closed with ZERO AXPress and ZERO CF reference leaks!
    class _Fn:
        def __init__(self, impl: Callable[..., Any]) -> None:
            self.impl = impl
            self.argtypes: list[Any] = []
            self.restype: Any = None

        def __call__(self, *args: Any) -> Any:
            return self.impl(*args)

    type_ids = {"str": 1, "arr": 2, "bool": 3, "num": 4, "elem": 5, "val": 6, "null": 7}
    next_ptr = [500]
    objects: dict[int, tuple[str, Any]] = {}
    refcounts: dict[int, int] = {}

    def alloc(kind: str, val: Any) -> int:
        ptr = next_ptr[0]
        next_ptr[0] += 1
        objects[ptr] = (kind, val)
        refcounts[ptr] = 1
        return ptr

    def cf_retain(ptr: int) -> int:
        assert refcounts.get(ptr, 0) > 0
        refcounts[ptr] += 1
        return ptr

    def cf_release(ptr: int) -> None:
        assert refcounts.get(ptr, 0) > 0, f"Over-release of {ptr} ({objects.get(ptr)})"
        refcounts[ptr] -= 1
        if refcounts[ptr] == 0 and objects[ptr][0] == "arr":
            for child_ptr in objects[ptr][1]:
                cf_release(child_ptr)

    bool_true = alloc("bool", True)
    bool_false = alloc("bool", False)
    app_elem = alloc("elem", "app")
    win_elem = alloc("elem", "win")
    btn_elem = alloc("elem", "btn")
    initial_live = dict(refcounts)

    parent_mode = ["cannot_complete"]
    pressed_ctypes: list[int] = []
    attrs: dict[tuple[int, str], tuple[str, Any]] = {
        (app_elem, "AXRole"): ("str", "AXApplication"),
        (app_elem, "AXTitle"): ("str", "Google Chrome"),
        (app_elem, "AXDescription"): ("err", _K_AX_ERROR_NO_VALUE),
        (win_elem, "AXRole"): ("str", "AXWindow"),
        (win_elem, "AXTitle"): ("str", "Docs - Google Chrome"),
        (win_elem, "AXDescription"): ("err", _K_AX_ERROR_NO_VALUE),
        (win_elem, "AXFrame"): ("rect", (0.0, 25.0, 1440.0, 875.0)),
        (btn_elem, "AXRole"): ("str", "AXButton"),
        (btn_elem, "AXWindow"): ("elem_ref", win_elem),
        (btn_elem, "AXEnabled"): ("bool", True),
        (btn_elem, "AXFrame"): ("rect", (900.0, 400.0, 140.0, 36.0)),
    }

    def cf_str_create(_alloc: Any, raw: bytes, _enc: int) -> int:
        return alloc("str", raw.decode("utf-8"))

    def cf_str_get_cstring(ptr: int, buf: Any, max_len: int, _enc: int) -> int:
        encoded = objects[ptr][1].encode("utf-8") + b"\x00"
        if len(encoded) > max_len:
            return 0
        ctypes.memmove(buf, encoded, len(encoded))
        return 1

    def ax_copy_attr(elem: int, attr_ptr: int, out_ref: Any) -> int:
        attr_name = objects[attr_ptr][1]
        if elem == btn_elem and attr_name == "AXParent":
            mode = parent_mode[0]
            if mode == "cannot_complete":
                return _K_AX_ERROR_CANNOT_COMPLETE
            if mode == "wrong_cftype":
                out_ref._obj.value = alloc("str", "not-an-ax-element")
                return _K_AX_ERROR_SUCCESS
            if mode == "cfnull":
                out_ref._obj.value = alloc("null", None)
                return _K_AX_ERROR_SUCCESS
        entry = attrs.get((elem, attr_name))
        if entry is None:
            return _K_AX_ERROR_NO_VALUE
        kind, val = entry
        if kind == "err":
            return int(val)
        if kind == "elem_ref":
            out_ref._obj.value = cf_retain(val)
            return _K_AX_ERROR_SUCCESS
        if kind == "rect":
            out_ref._obj.value = alloc("val", ("rect", val))
            return _K_AX_ERROR_SUCCESS
        out_ref._obj.value = alloc(kind, val)
        return _K_AX_ERROR_SUCCESS

    def ax_elem_at_pos(_app: int, _x: ctypes.c_float, _y: ctypes.c_float, out_ref: Any) -> int:
        out_ref._obj.value = cf_retain(btn_elem)
        return _K_AX_ERROR_SUCCESS

    def ax_copy_actions(elem: int, out_ref: Any) -> int:
        names = ["AXPress"] if elem == btn_elem else []
        out_ref._obj.value = alloc("arr", [alloc("str", n) for n in names])
        return _K_AX_ERROR_SUCCESS

    def ax_val_get(ptr: int, vtype: int, out_ptr: Any) -> int:
        vkind, data = objects[ptr][1]
        if vtype == _K_AX_VALUE_CGRECT and vkind == "rect":
            target = out_ptr._obj
            target.origin.x, target.origin.y, target.size.width, target.size.height = data
            return 1
        return 0

    def ax_get_window(_elem: int, out_wid: Any) -> int:
        out_wid._obj.value = 7001
        return _K_AX_ERROR_SUCCESS

    cf_lib = SimpleNamespace(
        CFRetain=_Fn(cf_retain),
        CFRelease=_Fn(cf_release),
        CFGetTypeID=_Fn(lambda ptr: type_ids[objects[ptr][0]]),
        CFEqual=_Fn(lambda a, b: 1 if a == b else 0),
        CFStringGetTypeID=_Fn(lambda: type_ids["str"]),
        CFArrayGetTypeID=_Fn(lambda: type_ids["arr"]),
        CFBooleanGetTypeID=_Fn(lambda: type_ids["bool"]),
        CFNumberGetTypeID=_Fn(lambda: type_ids["num"]),
        CFNullGetTypeID=_Fn(lambda: type_ids["null"]),
        CFStringCreateWithCString=_Fn(cf_str_create),
        CFStringGetLength=_Fn(lambda ptr: len(objects[ptr][1])),
        CFStringGetMaximumSizeForEncoding=_Fn(lambda n, _enc: n * 4),
        CFStringGetCString=_Fn(cf_str_get_cstring),
        CFArrayGetCount=_Fn(lambda ptr: len(objects[ptr][1])),
        CFArrayGetValueAtIndex=_Fn(lambda ptr, idx: objects[ptr][1][idx]),
        CFBooleanGetValue=_Fn(lambda ptr: 1 if objects[ptr][1] else 0),
        CFNumberGetValue=_Fn(lambda _p, _t, _o: 0),
        kCFBooleanTrue=bool_true,
        kCFBooleanFalse=bool_false,
    )
    as_lib = SimpleNamespace(
        AXIsProcessTrusted=_Fn(lambda: 1),
        AXUIElementGetTypeID=_Fn(lambda: type_ids["elem"]),
        AXValueGetTypeID=_Fn(lambda: type_ids["val"]),
        AXUIElementCreateApplication=_Fn(lambda _pid: cf_retain(app_elem)),
        AXUIElementSetMessagingTimeout=_Fn(lambda _p, _s: _K_AX_ERROR_SUCCESS),
        AXUIElementCopyAttributeValue=_Fn(ax_copy_attr),
        AXUIElementCopyElementAtPosition=_Fn(ax_elem_at_pos),
        AXUIElementCopyActionNames=_Fn(ax_copy_actions),
        AXUIElementPerformAction=_Fn(lambda elem, _act: (pressed_ctypes.append(elem), 0)[1]),
        AXValueGetType=_Fn(lambda _p: _K_AX_VALUE_CGRECT),
        AXValueGetValue=_Fn(ax_val_get),
        _AXUIElementGetWindow=_Fn(ax_get_window),
    )
    c_prov = _MacOSCTypesAXProvider(cf_lib=cf_lib, as_lib=as_lib)
    for mode in ("cannot_complete", "wrong_cftype", "cfnull"):
        parent_mode[0] = mode
        p_res = c_prov.parent_status(btn_elem)
        if mode == "cfnull":
            assert p_res.missing is True and p_res.failed is False
        else:
            assert p_res.failed is True and p_res.value is None
        res_ct = activate_ax_at_point_from_provider(
            c_prov,
            pid=2020,
            x_pt=960.0,
            y_pt=418.0,
            screen_bounds=(0, 0, 1440, 900),
            expected_window_id=7001,
            expected_window_title="Docs",
            is_protected_title=guard.is_protected_window,
        )
        assert res_ct.ok is False
        assert res_ct.reason_code == "protected_window"
    assert pressed_ctypes == []
    cached_ptrs = set(c_prov._attr_cache.values())
    for ptr, rc in refcounts.items():
        if ptr in cached_ptrs:
            assert rc == 1
        elif ptr in initial_live:
            assert rc == initial_live[ptr], f"CF leak on seeded {ptr} ({objects[ptr]}): {rc}"
        else:
            assert rc == 0, f"CF leak on transient {ptr} ({objects[ptr]}): {rc}"


def test_astra_p1_2_disabled_ancestor_blocks_all_three_child_combinations() -> None:
    """Disabled ancestor AXGroup (with or without AXPress) blocks nested AXStaticText & AXButton."""
    _clear_enhanced_ui_cache()
    win = _make_chrome_window()
    web = _ActionNode(
        role="AXWebArea",
        window=win,
        parent=win,
        window_id=7001,
        frame=(0.0, 100.0, 1440.0, 800.0),
    )

    # 1. Disabled AXGroup WITHOUT AXPress + clickable child AXStaticText.
    dis_group_no_press = _ActionNode(
        role="AXGroup",
        enabled=False,
        window=win,
        parent=web,
        window_id=7001,
        frame=(880.0, 395.0, 240.0, 44.0),
        actions=(),
    )
    text_in_dis_no_press = _ActionNode(
        role="AXStaticText",
        enabled=True,
        window=win,
        parent=dis_group_no_press,
        window_id=7001,
        frame=(900.0, 406.0, 180.0, 22.0),
        actions=("AXPress",),
    )

    # 2. Disabled AXGroup WITH AXPress + semantic child AXButton (enabled=True).
    dis_group_with_press = _ActionNode(
        role="AXGroup",
        enabled=False,
        window=win,
        parent=web,
        window_id=7001,
        frame=(880.0, 395.0, 240.0, 44.0),
        actions=("AXPress",),
    )
    btn_in_dis_with_press = _ActionNode(
        role="AXButton",
        enabled=True,
        window=win,
        parent=dis_group_with_press,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )

    # 3. Disabled AXGroup WITHOUT AXPress + semantic child AXButton (enabled=True).
    btn_in_dis_no_press = _ActionNode(
        role="AXButton",
        enabled=True,
        window=win,
        parent=dis_group_no_press,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )

    dis_children = [text_in_dis_no_press, btn_in_dis_with_press, btn_in_dis_no_press]
    for idx, child in enumerate(dis_children):
        prov = _FakeAXActionProvider(hit_resolver=lambda _x, _y, n=child: (_K_AX_ERROR_SUCCESS, n))
        res = activate_ax_at_point_from_provider(
            prov,
            pid=2100 + idx,
            x_pt=960.0,
            y_pt=418.0,
            screen_bounds=(0, 0, 1440, 900),
            expected_window_id=7001,
            expected_window_title="Docs",
        )
        assert res.ok is False
        assert res.reason_code == "target_disabled"
        assert child.pressed_count == 0
        assert prov.press_calls == []
        assert prov.live_handles == {}

    # 4. Priority check: disabled AXSecureTextField still reports `secure_field`, not `target_disabled`.
    dis_sec = _ActionNode(
        role="AXSecureTextField",
        enabled=False,
        window=win,
        parent=web,
        window_id=7001,
        frame=(860.0, 396.0, 260.0, 44.0),
    )
    btn_in_dis_sec = _ActionNode(
        role="AXButton",
        enabled=True,
        window=win,
        parent=dis_sec,
        window_id=7001,
        frame=(1080.0, 404.0, 28.0, 28.0),
        actions=("AXPress",),
    )
    prov_sec = _FakeAXActionProvider(
        hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, btn_in_dis_sec)
    )
    res_sec = activate_ax_at_point_from_provider(
        prov_sec,
        pid=2110,
        x_pt=1092.0,
        y_pt=418.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
    )
    assert res_sec.ok is False
    assert res_sec.reason_code == "secure_field"
    assert prov_sec.press_calls == []
    assert prov_sec.live_handles == {}

    # 5. Control: container with missing AXEnabled (None) still passes with 1x AXPress.
    none_enabled_group = _ActionNode(
        role="AXGroup",
        enabled=None,
        window=win,
        parent=web,
        window_id=7001,
        frame=(880.0, 395.0, 240.0, 44.0),
    )
    ok_btn = _ActionNode(
        role="AXButton",
        enabled=True,
        window=win,
        parent=none_enabled_group,
        window_id=7001,
        frame=(900.0, 400.0, 140.0, 36.0),
        actions=("AXPress",),
    )
    prov_ok = _FakeAXActionProvider(hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, ok_btn))
    res_ok = activate_ax_at_point_from_provider(
        prov_ok,
        pid=2111,
        x_pt=960.0,
        y_pt=418.0,
        screen_bounds=(0, 0, 1440, 900),
        expected_window_id=7001,
        expected_window_title="Docs",
    )
    assert res_ok.ok is True
    assert ok_btn.pressed_count == 1
    assert prov_ok.live_handles == {}


@pytest.mark.asyncio
async def test_astra_neon_p2_1_custom_protection_blocks_warmup_across_env_and_controller(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Custom protected titles & bundle IDs (env + SafetySettings/Controller) do 0 AX warm writes."""
    from PIL import Image

    warmed_pids: list[int] = []
    ax_press_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        desktop_mod, "warm_macos_ax_for_pid", lambda pid: (warmed_pids.append(pid), True)[1]
    )
    monkeypatch.setattr(
        desktop_mod,
        "activate_macos_ax_at_point",
        lambda **kw: (ax_press_calls.append(kw), AXActivationResult(ok=True))[1],
    )

    custom_title_win = WindowInfo(
        title="Acme Secret Vault - Dashboard",
        app_name="Google Chrome",
        owner_name="Google Chrome",
        window_id="cgwin:2201:8001",
        readable=True,
        bounds=(0, 25, 1440, 875),
        bundle_id="com.google.Chrome",
    )
    custom_bid_win = WindowInfo(
        title="Overview",
        app_name="CorpTool",
        owner_name="CorpTool",
        window_id="cgwin:2202:8002",
        readable=True,
        bounds=(0, 25, 1440, 875),
        bundle_id="com.acme.internalvault",
    )
    normal_win = WindowInfo(
        title="Public Docs - Google Chrome",
        app_name="Google Chrome",
        owner_name="Google Chrome",
        window_id="cgwin:2203:8003",
        readable=True,
        bounds=(0, 25, 1440, 875),
        bundle_id="com.google.Chrome",
    )

    # 1. Standalone LocalDesktopRuntime dynamically reflects MYSKY_PROTECTED_TITLES / BUNDLE_IDS.
    monkeypatch.setenv("MYSKY_PROTECTED_TITLES", "acme secret vault")
    monkeypatch.setenv("MYSKY_PROTECTED_BUNDLE_IDS", "com.acme.internalvault")
    monkeypatch.setenv("MYSKY_MACOS_CAPTURE_BACKEND", "mss")

    active_win = [custom_title_win]

    class _StandaloneRt(LocalDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.system = "darwin"

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1440, 900)

        def _grab_mss(self) -> Image.Image:
            return Image.new("RGB", (64, 48), (15, 25, 45))

        def pointer_position(self) -> tuple[int, int] | None:
            return (80, 400)

    rt_env = _StandaloneRt()
    monkeypatch.setattr(rt_env, "_macos_foreground_inprocess", lambda: active_win[0])

    for win_obj in (custom_title_win, custom_bid_win):
        active_win[0] = win_obj
        rt_env.foreground_window()
        rt_env.capture_image()
        rec_m = rt_env.dispatch(
            DesktopAction(kind=ActionKind.MOVE, target=NormCoord(600, 400)), "m-env"
        )
        assert rec_m.ok is True
    assert warmed_pids == []

    # Normal window IS warmed as expected.
    active_win[0] = normal_win
    rt_env.foreground_window()
    assert warmed_pids == [2203]

    # 2. Custom SafetySettings injected by MySkyController blocks warm-up on frame 0 + run_goal().
    monkeypatch.delenv("MYSKY_PROTECTED_TITLES", raising=False)
    monkeypatch.delenv("MYSKY_PROTECTED_BUNDLE_IDS", raising=False)
    warmed_pids.clear()
    ax_press_calls.clear()

    payroll_win = WindowInfo(
        title="Corp Payroll Portal",
        app_name="Google Chrome",
        owner_name="Google Chrome",
        window_id="cgwin:2204:8004",
        readable=True,
        bounds=(0, 25, 1440, 875),
        bundle_id="com.google.Chrome",
    )
    active_ctrl_win = [payroll_win]
    rt_ctrl = _StandaloneRt()
    monkeypatch.setattr(rt_ctrl, "_macos_foreground_inprocess", lambda: active_ctrl_win[0])

    cfg = AppSettings(
        safety=SafetySettings(
            mode="autonomous",
            protected_titles=("corp payroll",),
            protected_bundle_ids=("com.acme.internalvault",),
            takeover_mouse_threshold_px=40,
        ),
        gateway=GatewaySettings(max_fps=15),
    )
    srv, task, port = await _start_test_gateway(
        create_gateway_app(
            cfg,
            planner=ScriptedPlanner(
                [
                    DesktopAction(kind=ActionKind.MOVE, target=NormCoord(700, 420)),
                    DesktopAction(kind=ActionKind.CLICK, target=NormCoord(700, 420)),
                ]
            ),
        )
    )
    try:
        ctrl = MySkyController(rt_ctrl, cfg)
        # Direct calls on custom-protected title and bundle_id perform 0 warm writes.
        rt_ctrl.foreground_window()
        rt_ctrl.capture_image()
        active_ctrl_win[0] = custom_bid_win
        rt_ctrl.foreground_window()
        rt_ctrl.capture_image()
        assert warmed_pids == []

        # Full run_goal() on custom-protected window performs 0 AX warm writes and 0 AXPress.
        active_ctrl_win[0] = payroll_win
        summary = await asyncio.wait_for(
            ctrl.run_goal(
                "custom-protected-check", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
            ),
            timeout=8.0,
        )
        assert summary.completed is False
        assert warmed_pids == []
        assert ax_press_calls == []

        # Dynamic hot-update via controller.set_window_protection() also blocks warm-up live.
        hot_win = WindowInfo(
            title="Live Treasury Console",
            app_name="Google Chrome",
            owner_name="Google Chrome",
            window_id="cgwin:2205:8005",
            readable=True,
            bounds=(0, 25, 1440, 875),
            bundle_id="com.google.Chrome",
        )
        ctrl.set_window_protection(
            protect_sensitive_windows=True,
            protect_system_settings=True,
            protected_titles=("live treasury",),
        )
        active_ctrl_win[0] = hot_win
        rt_ctrl.foreground_window()
        rt_ctrl.capture_image()
        assert warmed_pids == []
    finally:
        srv.should_exit = True
        await task


@pytest.mark.asyncio
async def test_macos_cross_window_click_safety_gate_dock_and_default_drag(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """macOS default independent_cursor allows verified background/Dock clicks & drag while blocking protected/HUD targets."""
    monkeypatch.delenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", raising=False)
    monkeypatch.setenv("MYSKY_SHELL_PID", "777")

    cursor_px = [(80, 400)]
    posted: list[tuple[str, tuple[float, float], int]] = []
    warps: list[tuple[float, float]] = []

    windows_ref: list[dict[str, Any]] = [
        # WindowServer cursor sprite (must be skipped)
        {
            "kCGWindowNumber": 6,
            "kCGWindowOwnerPID": 1,
            "kCGWindowOwnerName": "Window Server",
            "kCGWindowLayer": 2147483630,
            "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 1440.0, "Height": 900.0},
        },
        # MySky full-screen click-through overlay (must be looked through)
        {
            "kCGWindowNumber": 9002,
            "kCGWindowOwnerPID": 777,
            "kCGWindowOwnerName": "MySky",
            "kCGWindowName": "",
            "kCGWindowLayer": 1000,
            "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 1440.0, "Height": 900.0},
        },
        # MySky HUD capsule at bottom-right (must be HARD BLOCKED)
        {
            "kCGWindowNumber": 9001,
            "kCGWindowOwnerPID": 777,
            "kCGWindowOwnerName": "MySky",
            "kCGWindowName": "MySky HUD",
            "kCGWindowLayer": 1001,
            "kCGWindowBounds": {"X": 1040.0, "Y": 520.0, "Width": 380.0, "Height": 320.0},
        },
        # macOS Dock bar at bottom (layer 20, com.apple.dock -> ALLOWED)
        {
            "kCGWindowNumber": 88,
            "kCGWindowOwnerPID": 150,
            "kCGWindowOwnerName": "Dock",
            "kCGWindowName": "Dock",
            "kCGWindowLayer": 20,
            "kCGWindowBounds": {"X": 200.0, "Y": 840.0, "Width": 1040.0, "Height": 60.0},
        },
        # Unknown floating modal above Chrome (layer 8 -> MUST fail closed)
        {
            "kCGWindowNumber": 5555,
            "kCGWindowOwnerPID": 555,
            "kCGWindowOwnerName": "HelperModal",
            "kCGWindowName": "Prompt",
            "kCGWindowLayer": 8,
            "kCGWindowBounds": {"X": 40.0, "Y": 600.0, "Width": 160.0, "Height": 120.0},
        },
        # Foreground TextEdit window (top-left)
        {
            "kCGWindowNumber": 1001,
            "kCGWindowOwnerPID": 200,
            "kCGWindowOwnerName": "TextEdit",
            "kCGWindowName": "Untitled",
            "kCGWindowLayer": 0,
            "kCGWindowBounds": {"X": 100.0, "Y": 60.0, "Width": 480.0, "Height": 360.0},
        },
        # Visible background Google Chrome window (bottom-left -> ALLOWED)
        {
            "kCGWindowNumber": 7002,
            "kCGWindowOwnerPID": 500,
            "kCGWindowOwnerName": "Google Chrome",
            "kCGWindowName": "GitHub",
            "kCGWindowLayer": 0,
            "kCGWindowBounds": {"X": 200.0, "Y": 460.0, "Width": 520.0, "Height": 360.0},
        },
        # Protected background 1Password window (top-right -> HARD BLOCKED)
        {
            "kCGWindowNumber": 8001,
            "kCGWindowOwnerPID": 900,
            "kCGWindowOwnerName": "1Password",
            "kCGWindowName": "Personal Vault",
            "kCGWindowLayer": 0,
            "kCGWindowBounds": {"X": 800.0, "Y": 60.0, "Width": 420.0, "Height": 300.0},
        },
        # Localized System Settings with empty title (blocked by bundle_id!)
        {
            "kCGWindowNumber": 8002,
            "kCGWindowOwnerPID": 901,
            "kCGWindowOwnerName": "SettingsHost",
            "kCGWindowName": "",
            "kCGWindowLayer": 0,
            "kCGWindowBounds": {"X": 740.0, "Y": 400.0, "Width": 260.0, "Height": 200.0},
        },
        # Unverifiable background process (lsappinfo returns None -> MUST fail closed)
        {
            "kCGWindowNumber": 8003,
            "kCGWindowOwnerPID": 902,
            "kCGWindowOwnerName": "MysteryBin",
            "kCGWindowName": "Window",
            "kCGWindowLayer": 0,
            "kCGWindowBounds": {"X": 20.0, "Y": 460.0, "Width": 150.0, "Height": 120.0},
        },
    ]

    pid_apps: dict[int, tuple[str, str] | None] = {
        150: ("Dock", "com.apple.dock"),
        200: ("TextEdit", "com.apple.TextEdit"),
        500: ("Google Chrome", "com.google.Chrome"),
        555: ("HelperModal", "com.example.modal"),
        900: ("1Password", "com.1password.1password"),
        901: ("系统设置", "com.apple.systempreferences"),
        902: None,
    }
    monkeypatch.setattr(desktop_mod, "_macos_app_info_for_pid", lambda pid: pid_apps.get(pid))

    def _warp(pt: tuple[float, float]) -> int:
        warps.append(pt)
        cursor_px[0] = (round(pt[0]), round(pt[1]))
        return 0

    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGNullWindowID=0,
        kCGCursorWindowLevelKey=19,
        kCGDockWindowLevelKey=7,
        CGWindowLevelForKey=lambda k: 2147483630 if k == 19 else (20 if k == 7 else 0),
        CGWindowListCopyWindowInfo=lambda _o, _n: list(windows_ref),
        kCGMouseButtonLeft=0,
        kCGMouseButtonRight=1,
        kCGMouseButtonCenter=2,
        kCGHIDEventTap=0,
        kCGEventMouseMoved="mouse_moved",
        kCGEventLeftMouseDown="left_down",
        kCGEventLeftMouseDragged="left_drag",
        kCGEventLeftMouseUp="left_up",
        kCGMouseEventClickState=1,
        CGEventCreateMouseEvent=lambda _s, typ, pt, b: (typ, pt, b),
        CGEventSetIntegerValueField=lambda _e, _f, _v: None,
        CGEventPost=lambda _tap, ev: posted.append(ev),
        CGWarpMouseCursorPosition=_warp,
        CGAssociateMouseAndMouseCursorPosition=lambda _yes: 0,
    )

    fg_win = WindowInfo(
        title="Untitled",
        app_name="TextEdit",
        owner_name="TextEdit",
        window_id="cgwin:200:1001",
        readable=True,
        bounds=(100, 60, 480, 360),
        bundle_id="com.apple.TextEdit",
    )

    class _MacCrossRt(LocalDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.system = "darwin"

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1440, 900)

        def foreground_window(self) -> WindowInfo:
            return fg_win

        def pointer_position(self) -> tuple[int, int] | None:
            return cursor_px[0]

    ax_err_box = [
        AXActivationResult(
            ok=False,
            reason_code="window_unverified",
            detail=(
                "blocked: macOS independent activation unavailable "
                "(target outside verified foreground window)"
            ),
        )
    ]
    monkeypatch.setattr(desktop_mod, "activate_macos_ax_at_point", lambda **_kw: ax_err_box[0])

    rt = _MacCrossRt()
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40))
    ctrl = MySkyController(rt, cfg)
    tok = _RunToken(1, asyncio.get_running_loop(), guard=ctrl.guard)
    ctrl._active_token = tok
    ctrl.guard.record_dispatched_pointer((80, 400))

    async def _run_act(act: DesktopAction, aid: str) -> tuple[_DispatchOutcome, Any, str]:
        return await asyncio.to_thread(
            ctrl._safe_dispatch_sync, act, aid, "Untitled", tok, expected_window=fg_win
        )

    with patch.dict(sys.modules, {"Quartz": fake_quartz}):
        # 1. Background Chrome click (px=360, py=600 -> NormCoord(250, 667)) succeeds cleanly w/o false takeover.
        out_ch, rec_ch, det_ch = await _run_act(
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(250, 667)), "c-chrome"
        )
        assert out_ch is _DispatchOutcome.DISPATCHED and rec_ch is not None and rec_ch.ok
        assert det_ch == ""
        assert any(ev[0] == "left_down" for ev in posted) and any(
            ev[0] == "left_up" for ev in posted
        )

        # 2. Dock click (px=620, py=870 -> NormCoord(431, 968)) succeeds via both window_unverified & nonzero ax_error!
        posted.clear()
        ax_err_box[0] = AXActivationResult(
            ok=False,
            reason_code="no_pressable_target",
            detail="blocked: macOS independent activation unavailable (no accessibility element at target)",
            ax_error=-25212,
        )
        out_dock, rec_dock, det_dock = await _run_act(
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(431, 968)), "c-dock"
        )
        assert out_dock is _DispatchOutcome.DISPATCHED and rec_dock is not None and rec_dock.ok
        assert det_dock == ""
        assert any(ev[0] == "left_down" for ev in posted)

        # Reset ax_err_box to window_unverified for all hard-block checks.
        ax_err_box[0] = AXActivationResult(
            ok=False,
            reason_code="window_unverified",
            detail=(
                "blocked: macOS independent activation unavailable "
                "(target outside verified foreground window)"
            ),
        )

        # 3. Protected 1Password background window -> HARD BLOCK, zero Quartz moves.
        posted.clear()
        warps.clear()
        out_1p, _r, det_1p = await _run_act(
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(650, 200)), "c-1p"
        )
        assert out_1p is _DispatchOutcome.BLOCKED and "protected" in det_1p.lower()
        assert (
            MySkyController._wire_rejection_code(det_1p, blocked=True, denied=False)
            == "blocked:protected_foreground"
        )
        assert posted == [] and warps == []

        # 4. Protected System Settings (matched via bundle_id despite empty title) -> HARD BLOCK.
        out_sys, _r, det_sys = await _run_act(
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(580, 520)), "c-sys"
        )
        assert out_sys is _DispatchOutcome.BLOCKED and "protected" in det_sys.lower()
        assert posted == [] and warps == []

        # 5. MySky HUD capsule (own shell PID, non-fullscreen) -> HARD BLOCK.
        out_hud, _r, det_hud = await _run_act(
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(820, 720)), "c-hud"
        )
        assert out_hud is _DispatchOutcome.BLOCKED and "excluded mysky window" in det_hud.lower()
        assert posted == [] and warps == []

        # 6. Unknown floating layer (layer 8 modal) -> fail closed.
        out_mod, _r, _det_mod = await _run_act(
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(70, 720)), "c-modal"
        )
        assert out_mod is _DispatchOutcome.BLOCKED and posted == [] and warps == []

        # 7. Unverifiable bundle_id -> fail closed.
        out_unk, _r, _det_unk = await _run_act(
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(50, 560)), "c-unk"
        )
        assert out_unk is _DispatchOutcome.BLOCKED and posted == [] and warps == []

        # 8. Click still hitting current foreground TextEdit (wid 1001) -> fail closed (no AX bypass).
        out_fg, _r, _det_fg = await _run_act(
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(200, 200)), "c-fg"
        )
        assert out_fg is _DispatchOutcome.BLOCKED and posted == [] and warps == []

        # 9. Default independent_cursor=True allows physical DRAG and computes expected_pointer_after!
        drag_act = DesktopAction(
            kind=ActionKind.DRAG, target=NormCoord(200, 200), end_target=NormCoord(350, 300)
        )
        assert rt.uses_independent_cursor(drag_act) is False
        assert rt.expected_pointer_after(drag_act) is not None
        out_drag, rec_drag, det_drag = await _run_act(drag_act, "c-drag")
        assert out_drag is _DispatchOutcome.DISPATCHED and rec_drag is not None and rec_drag.ok
        assert det_drag == ""
        assert any(ev[0] == "left_drag" for ev in posted)

        # 10. Opt-in strict env var blocks BOTH cross-window click and drag with zero Quartz moves.
        posted.clear()
        warps.clear()
        monkeypatch.setenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", "1")
        assert rt.uses_independent_cursor(drag_act) is True
        out_sc, _r, det_sc = await _run_act(
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(250, 667)), "c-strict-click"
        )
        assert out_sc is _DispatchOutcome.BLOCKED and "outside verified" in det_sc.lower()
        out_sd, _r, det_sd = await _run_act(drag_act, "c-strict-drag")
        assert out_sd is _DispatchOutcome.BLOCKED and "drag requires moving" in det_sd.lower()
        assert posted == [] and warps == []

    # 11. Unit test _macos_app_info_via_lsappinfo direct PID lookup, find fallback, PID mismatch,
    #     tight 0.8s timeout, and abort_check cancellation.
    monkeypatch.setattr(desktop_mod, "_lsappinfo_available", lambda: True)
    ls_calls: list[list[str]] = []
    ls_timeouts: list[Any] = []

    def _fake_ls_direct(cmd: list[str], **kw: Any) -> Any:
        ls_calls.append(list(cmd))
        ls_timeouts.append(kw.get("timeout"))
        if cmd[1] == "info" and cmd[-1] == "500":
            return SimpleNamespace(
                returncode=0,
                stdout='"Google Chrome" ASN:0x0-0x2:\n    "pid"=500\n    "CFBundleIdentifier"="com.google.Chrome"\n',
            )
        if cmd[1] == "info" and cmd[-1] == "150":
            return SimpleNamespace(returncode=1, stdout="")
        if cmd[1] == "find" and cmd[-1] == "pid=150":
            return SimpleNamespace(returncode=0, stdout="ASN:0x0-0x99:\n")
        if cmd[1] == "info" and cmd[-1] == "ASN:0x0-0x99:":
            return SimpleNamespace(
                returncode=0,
                stdout='"Dock" ASN:0x0-0x99:\n    "pid"=150\n    "CFBundleIdentifier"="com.apple.dock"\n',
            )
        if cmd[1] == "info" and cmd[-1] == "600":
            return SimpleNamespace(
                returncode=0,
                stdout='"Wrong" ASN:0x0-0x3:\n    "pid"=999\n    "CFBundleIdentifier"="com.other.app"\n',
            )
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(desktop_mod.subprocess, "run", _fake_ls_direct)
    assert desktop_mod._macos_app_info_via_lsappinfo(500) == ("Google Chrome", "com.google.Chrome")
    assert desktop_mod._macos_app_info_via_lsappinfo(150) == ("Dock", "com.apple.dock")
    assert desktop_mod._macos_app_info_via_lsappinfo(600) is None
    assert all(isinstance(t, float) and t <= 0.8 for t in ls_timeouts)
    pre_abort_calls = len(ls_calls)
    with pytest.raises(desktop_mod.DispatchAborted):
        desktop_mod._macos_app_info_via_lsappinfo(500, abort_check=lambda: True)
    assert len(ls_calls) == pre_abort_calls

    # 12. Atomic snapshot TOCTOU hardening: swaps during lookup (to protected OR unrelated Mail),
    #     swaps after move, and user pointer movement during lookup are all caught with zero
    #     duplicate PID lookups and zero clicks onto the replacement window.
    monkeypatch.delenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", raising=False)
    for swap_mode in ("duringLookup", "safeSwapMail", "afterMove", "afterMoveMail", "user"):
        posted.clear()
        warps.clear()
        lookup_pids: list[int] = []
        cursor_px[0] = (80, 400)
        ctrl.guard.record_dispatched_pointer((80, 400))
        toctou_wins = [
            {
                "kCGWindowNumber": 7002,
                "kCGWindowOwnerPID": 500,
                "kCGWindowOwnerName": "Google Chrome",
                "kCGWindowName": "Docs",
                "kCGWindowLayer": 0,
                "kCGWindowBounds": {"X": 200, "Y": 500, "Width": 500, "Height": 300},
            }
        ]
        replacement_win = (
            {
                "kCGWindowNumber": 8003,
                "kCGWindowOwnerPID": 903,
                "kCGWindowOwnerName": "Mail",
                "kCGWindowName": "Inbox",
                "kCGWindowLayer": 0,
                "kCGWindowBounds": {"X": 200, "Y": 500, "Width": 500, "Height": 300},
            }
            if "Mail" in swap_mode
            else {
                "kCGWindowNumber": 8002,
                "kCGWindowOwnerPID": 901,
                "kCGWindowOwnerName": "SettingsHost",
                "kCGWindowName": "",
                "kCGWindowLayer": 0,
                "kCGWindowBounds": {"X": 200, "Y": 500, "Width": 500, "Height": 300},
            }
        )
        local_pid_apps = {**pid_apps, 903: ("Mail", "com.apple.mail")}

        def _swap_apps(
            pid: int,
            _mode: str = swap_mode,
            _wins: Any = toctou_wins,
            _rw: Any = replacement_win,
            _seen: list[int] = lookup_pids,
            _map: Any = local_pid_apps,
        ) -> Any:
            _seen.append(pid)
            if _mode in {"duringLookup", "safeSwapMail"} and pid == 500:
                _wins[0] = _rw
            if _mode == "user" and pid == 500:
                cursor_px[0] = (700, 700)
            return _map.get(pid)

        def _swap_warp(
            pt: tuple[float, float],
            _mode: str = swap_mode,
            _wins: Any = toctou_wins,
            _rw: Any = replacement_win,
        ) -> int:
            warps.append(pt)
            cursor_px[0] = (round(pt[0]), round(pt[1]))
            if _mode in {"afterMove", "afterMoveMail"}:
                _wins[0] = _rw
            return 0

        toctou_quartz = SimpleNamespace(
            **{
                **fake_quartz.__dict__,
                "CGWindowListCopyWindowInfo": lambda _o, _n, _w=toctou_wins: list(_w),
                "CGWarpMouseCursorPosition": _swap_warp,
            }
        )
        with (
            patch.dict(sys.modules, {"Quartz": toctou_quartz}),
            patch.object(desktop_mod, "_macos_app_info_for_pid", _swap_apps),
        ):
            out_t, _rec_t, det_t = await _run_act(
                DesktopAction(kind=ActionKind.CLICK, target=NormCoord(250, 667)),
                f"c-toctou-{swap_mode}",
            )
        assert out_t is _DispatchOutcome.BLOCKED, (swap_mode, out_t, det_t)
        assert lookup_pids == [500], (swap_mode, lookup_pids)
        assert all(ev[0] not in {"left_down", "left_up"} for ev in posted), (swap_mode, posted)
        if swap_mode in {"duringLookup", "safeSwapMail", "user"}:
            assert warps == [] and posted == [], (swap_mode, warps, posted)
        if swap_mode == "user":
            assert "takeover" in det_t.lower()
        else:
            assert "target window changed" in det_t.lower()

    # 13. Multi-endpoint drag source-swap & fg-wait swap during DRAG_MOVE/RELEASE:
    #     caught atomically via in-memory snapshot with zero events entering 1Password.
    posted.clear()
    warps.clear()
    cursor_px[0] = (80, 400)
    ctrl.guard.record_dispatched_pointer((80, 400))
    drag_wins = [
        {
            "kCGWindowNumber": 7002,
            "kCGWindowOwnerPID": 500,
            "kCGWindowOwnerName": "Google Chrome",
            "kCGWindowName": "Docs",
            "kCGWindowLayer": 0,
            "kCGWindowBounds": {"X": 200, "Y": 500, "Width": 500, "Height": 300},
        },
        {
            "kCGWindowNumber": 1001,
            "kCGWindowOwnerPID": 200,
            "kCGWindowOwnerName": "TextEdit",
            "kCGWindowName": "Untitled",
            "kCGWindowLayer": 0,
            "kCGWindowBounds": {"X": 100, "Y": 60, "Width": 480, "Height": 360},
        },
    ]
    vault_overlay = {
        "kCGWindowNumber": 8001,
        "kCGWindowOwnerPID": 900,
        "kCGWindowOwnerName": "1Password",
        "kCGWindowName": "Vault",
        "kCGWindowLayer": 0,
        "kCGWindowBounds": {"X": 200, "Y": 500, "Width": 500, "Height": 300},
    }
    drag_lookups: list[int] = []

    def _drag_src_swap_apps(pid: int) -> Any:
        drag_lookups.append(pid)
        if pid == 200:
            drag_wins.insert(0, vault_overlay)
        return pid_apps.get(pid)

    drag_quartz = SimpleNamespace(
        **{
            **fake_quartz.__dict__,
            "CGWindowListCopyWindowInfo": lambda _o, _n: list(drag_wins),
        }
    )
    with (
        patch.dict(sys.modules, {"Quartz": drag_quartz}),
        patch.object(desktop_mod, "_macos_app_info_for_pid", _drag_src_swap_apps),
    ):
        out_ds, _rec_ds, det_ds = await _run_act(
            DesktopAction(
                kind=ActionKind.DRAG,
                target=NormCoord(250, 667),
                end_target=NormCoord(200, 200),
            ),
            "c-drag-src-swap",
        )
    assert out_ds is _DispatchOutcome.BLOCKED and "protected target window" in det_ds.lower()
    assert drag_lookups == [500, 200]
    assert warps == [] and posted == [] and rt.held_pointer is None

    # DRAG_MOVE & RELEASE(target) where 1Password appears during foreground_window() recheck:
    for act_kind in (ActionKind.DRAG_MOVE, ActionKind.RELEASE):
        posted.clear()
        warps.clear()
        drag_wins[:] = [w for w in drag_wins if w["kCGWindowNumber"] != 8001]
        swap_on_fg = [False]
        orig_fg = rt.foreground_window

        def _fg_with_swap(_orig: Any = orig_fg, _flag: list[bool] = swap_on_fg) -> WindowInfo:
            if _flag[0]:
                _flag[0] = False
                drag_wins.insert(0, vault_overlay)
            return _orig()

        def _arm_fg_swap(pid: int, _flag: list[bool] = swap_on_fg) -> Any:
            if pid == 500:
                _flag[0] = True
            return pid_apps.get(pid)

        rt.foreground_window = _fg_with_swap  # type: ignore[method-assign]
        try:
            with (
                patch.dict(sys.modules, {"Quartz": drag_quartz}),
                patch.object(desktop_mod, "_macos_app_info_for_pid", _arm_fg_swap),
            ):
                cursor_px[0] = (80, 400)
                ctrl.guard.record_dispatched_pointer((80, 400))
                out_s, rec_s, _ = await _run_act(
                    DesktopAction(kind=ActionKind.DRAG_START, target=NormCoord(200, 200)),
                    f"c-fgwait-start-{act_kind.value}",
                )
                assert out_s is _DispatchOutcome.DISPATCHED and rec_s and rec_s.ok
                posted.clear()
                out_m, _rec_m, det_m = await _run_act(
                    DesktopAction(kind=act_kind, target=NormCoord(250, 667)),
                    f"c-fgwait-{act_kind.value}",
                )
        finally:
            rt.foreground_window = orig_fg  # type: ignore[method-assign]
        assert out_m is _DispatchOutcome.BLOCKED and "protected target window" in det_m.lower()
        assert rt.held_pointer is None
        assert posted == [("left_up", (288.0, 180.0), 0)], (act_kind, posted)


@pytest.mark.asyncio
async def test_macos26_fullscreen_system_backdrops_hit_test_drag_and_reverse_toctou(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Real macOS 26 Quartz snapshot with localized fullscreen system backdrops passes Chrome/Dock & blocks SecurityAgent/Settings/reverse-TOCTOU."""
    monkeypatch.delenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", raising=False)
    monkeypatch.setenv("MYSKY_SHELL_PID", "777")

    cursor_px = [(1600, 300)]
    posted: list[tuple[str, tuple[float, float], int]] = []
    warps: list[tuple[float, float]] = []

    def _base_macos26_windows() -> list[dict[str, Any]]:
        return [
            {
                "kCGWindowNumber": 24897,
                "kCGWindowOwnerPID": 409,
                "kCGWindowLayer": 24,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "Window Server",
                "kCGWindowName": "Menubar",
                "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 2560.0, "Height": 30.0},
            },
            {
                "kCGWindowNumber": 22313,
                "kCGWindowOwnerPID": 73123,
                "kCGWindowLayer": 24,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "截屏",
                "kCGWindowName": "",
                "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 2560.0, "Height": 1440.0},
            },
            {
                "kCGWindowNumber": 25,
                "kCGWindowOwnerPID": 736,
                "kCGWindowLayer": 21,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "通知中心",
                "kCGWindowName": "Notification Center",
                "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 2560.0, "Height": 1440.0},
            },
            {
                "kCGWindowNumber": 9,
                "kCGWindowOwnerPID": 665,
                "kCGWindowLayer": 20,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "程序坞",
                "kCGWindowName": "Dock",
                "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 2560.0, "Height": 1440.0},
            },
            {
                "kCGWindowNumber": 29231,
                "kCGWindowOwnerPID": 73970,
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "系统设置",
                "kCGWindowName": "登录项与扩展",
                "kCGWindowBounds": {"X": 278.0, "Y": 463.0, "Width": 723.0, "Height": 625.0},
            },
            {
                "kCGWindowNumber": 31830,
                "kCGWindowOwnerPID": 64070,
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "Google Chrome",
                "kCGWindowName": "新标签页",
                "kCGWindowBounds": {"X": 88.0, "Y": 52.0, "Width": 1200.0, "Height": 1276.0},
            },
            {
                "kCGWindowNumber": 40001,
                "kCGWindowOwnerPID": 55000,
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "TextEdit",
                "kCGWindowName": "Notes.txt",
                "kCGWindowBounds": {"X": 1400.0, "Y": 100.0, "Width": 800.0, "Height": 600.0},
            },
        ]

    windows_ref = _base_macos26_windows()
    pid_apps: dict[int, tuple[str, str] | None] = {
        73123: ("截屏", "com.apple.screencaptureui"),
        736: ("通知中心", "com.apple.notificationcenterui"),
        665: ("程序坞", "com.apple.dock"),
        73970: ("系统设置", "com.apple.systempreferences"),
        64070: ("Google Chrome", "com.google.Chrome"),
        55000: ("TextEdit", "com.apple.TextEdit"),
        9100: ("SecurityAgent", "com.apple.SecurityAgent"),
        88888: ("Mail", "com.apple.mail"),
        99000: ("1Password", "com.1password.1password"),
    }
    lookup_pids: list[int] = []
    lookup_hook: list[Callable[[int], None] | None] = [None]

    def _lookup_app(pid: int) -> tuple[str, str] | None:
        lookup_pids.append(pid)
        if lookup_hook[0] is not None:
            lookup_hook[0](pid)
        return pid_apps.get(pid)

    monkeypatch.setattr(desktop_mod, "_macos_app_info_for_pid", _lookup_app)

    def _warp(pt: tuple[float, float]) -> int:
        warps.append(pt)
        cursor_px[0] = (round(pt[0]), round(pt[1]))
        return 0

    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGNullWindowID=0,
        kCGCursorWindowLevelKey=19,
        kCGDockWindowLevelKey=7,
        CGWindowLevelForKey=lambda k: 2147483630 if k == 19 else (20 if k == 7 else 0),
        CGWindowListCopyWindowInfo=lambda _o, _n: list(windows_ref),
        kCGMouseButtonLeft=0,
        kCGMouseButtonRight=1,
        kCGMouseButtonCenter=2,
        kCGHIDEventTap=0,
        kCGEventMouseMoved="mouse_moved",
        kCGEventLeftMouseDown="left_down",
        kCGEventLeftMouseDragged="left_drag",
        kCGEventLeftMouseUp="left_up",
        kCGMouseEventClickState=1,
        CGEventCreateMouseEvent=lambda _s, typ, pt, b: (typ, pt, b),
        CGEventSetIntegerValueField=lambda _e, _f, _v: None,
        CGEventPost=lambda _tap, ev: posted.append(ev),
        CGWarpMouseCursorPosition=_warp,
        CGAssociateMouseAndMouseCursorPosition=lambda _yes: 0,
    )

    fg_win = WindowInfo(
        title="Notes.txt",
        app_name="TextEdit",
        owner_name="TextEdit",
        window_id="cgwin:55000:40001",
        readable=True,
        bounds=(1400, 100, 800, 600),
        bundle_id="com.apple.TextEdit",
    )

    class _Mac26Rt(LocalDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.system = "darwin"

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 2560, 1440)

        def foreground_window(self) -> WindowInfo:
            return fg_win

        def pointer_position(self) -> tuple[int, int] | None:
            return cursor_px[0]

    monkeypatch.setattr(
        desktop_mod,
        "activate_macos_ax_at_point",
        lambda **_kw: AXActivationResult(
            ok=False,
            reason_code="window_unverified",
            detail=(
                "blocked: macOS independent activation unavailable "
                "(target outside verified foreground window)"
            ),
        ),
    )

    rt = _Mac26Rt()
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40))
    ctrl = MySkyController(rt, cfg)
    tok = _RunToken(1, asyncio.get_running_loop(), guard=ctrl.guard)
    ctrl._active_token = tok

    def _reset_run(wins: list[dict[str, Any]] | None = None) -> None:
        if wins is not None:
            windows_ref[:] = wins
        posted.clear()
        warps.clear()
        lookup_pids.clear()
        lookup_hook[0] = None
        cursor_px[0] = (1600, 300)
        ctrl.guard.record_dispatched_pointer((1600, 300))

    async def _run(act: DesktopAction, aid: str) -> tuple[_DispatchOutcome, Any, str]:
        return await asyncio.to_thread(
            ctrl._safe_dispatch_sync, act, aid, "Notes.txt", tok, expected_window=fg_win
        )

    chrome_pt = NormCoord(450, 200)  # ~(1152, 288): inside Chrome, outside Settings/Menubar
    chrome_start = NormCoord(420, 200)  # ~(1075, 288)
    chrome_end = NormCoord(480, 200)  # ~(1228, 288)
    dock_pt = NormCoord(500, 965)  # ~(1280, 1389): below Chrome/Settings/TextEdit, on Dock
    settings_pt = NormCoord(250, 500)  # ~(640, 720): inside 系统设置 above Chrome
    textedit_pt = NormCoord(600, 200)  # ~(1535, 288): inside TextEdit
    menubar_pt = NormCoord(200, 5)  # ~(512, 7): inside Menubar

    with patch.dict(sys.modules, {"Quartz": fake_quartz}):
        # 1. Cross-window click on Google Chrome underneath 3 fullscreen backdrops -> PASS.
        _reset_run(_base_macos26_windows())
        out, rec, det = await _run(DesktopAction(kind=ActionKind.CLICK, target=chrome_pt), "m26-1")
        assert out is _DispatchOutcome.DISPATCHED and rec is not None and rec.ok and det == ""
        assert any(ev[0] == "left_down" for ev in posted) and any(
            ev[0] == "left_up" for ev in posted
        )
        assert lookup_pids == [73123, 736, 665, 64070]

        # 2. Cross-window click on bottom Dock area (outside all layer=0 windows) -> PASS,
        #    reusing Dock PID from backdrop lookup; TOCTOU 1Password popup during Dock lookup blocks.
        _reset_run(_base_macos26_windows())
        out, rec, det = await _run(DesktopAction(kind=ActionKind.CLICK, target=dock_pt), "m26-2")
        assert out is _DispatchOutcome.DISPATCHED and rec is not None and rec.ok and det == ""
        assert any(ev[0] == "left_down" for ev in posted)
        assert lookup_pids == [73123, 736, 665]

        _reset_run(_base_macos26_windows())
        dock_vault = {
            "kCGWindowNumber": 99001,
            "kCGWindowOwnerPID": 99000,
            "kCGWindowLayer": 0,
            "kCGWindowAlpha": 1.0,
            "kCGWindowOwnerName": "1Password",
            "kCGWindowName": "Vault",
            "kCGWindowBounds": {"X": 1000.0, "Y": 1200.0, "Width": 500.0, "Height": 240.0},
        }
        lookup_hook[0] = lambda pid: windows_ref.append(dock_vault) if pid == 665 else None
        out, _rec, det = await _run(DesktopAction(kind=ActionKind.CLICK, target=dock_pt), "m26-2b")
        assert out is _DispatchOutcome.BLOCKED and "protected target window" in det.lower()
        assert warps == [] and posted == []

        # 3. Cross-window click on 系统设置 underneath 3 fullscreen backdrops -> protected target window
        #    (both localized owner/title and opaque owner matched purely by bundle_id).
        for idx, opaque in enumerate((False, True)):
            wins = _base_macos26_windows()
            if opaque:
                wins[4]["kCGWindowOwnerName"] = "SettingsHost"
                wins[4]["kCGWindowName"] = ""
            _reset_run(wins)
            out, _rec, det = await _run(
                DesktopAction(kind=ActionKind.CLICK, target=settings_pt), f"m26-3-{idx}"
            )
            assert out is _DispatchOutcome.BLOCKED and "protected target window" in det.lower()
            assert (
                MySkyController._wire_rejection_code(det, blocked=True, denied=False)
                == "blocked:protected_foreground"
            )
            assert warps == [] and posted == []

        # 4. Fullscreen SecurityAgent (layer=24), non-fullscreen Notification Center banner, and
        #    Menubar all fail closed on both click and drag.
        sec_agent = {
            "kCGWindowNumber": 99100,
            "kCGWindowOwnerPID": 9100,
            "kCGWindowLayer": 24,
            "kCGWindowAlpha": 1.0,
            "kCGWindowOwnerName": "SecurityAgent",
            "kCGWindowName": "",
            "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 2560.0, "Height": 1440.0},
        }
        _reset_run([sec_agent, *_base_macos26_windows()])
        out_sc, _r, _d = await _run(
            DesktopAction(kind=ActionKind.CLICK, target=chrome_pt), "m26-4-click"
        )
        assert out_sc is _DispatchOutcome.BLOCKED and warps == [] and posted == []
        out_sd, _r, _d = await _run(
            DesktopAction(kind=ActionKind.DRAG, target=chrome_start, end_target=chrome_end),
            "m26-4-drag",
        )
        assert out_sd is _DispatchOutcome.BLOCKED and warps == [] and posted == []

        banner = {
            "kCGWindowNumber": 99101,
            "kCGWindowOwnerPID": 736,
            "kCGWindowLayer": 21,
            "kCGWindowAlpha": 1.0,
            "kCGWindowOwnerName": "通知中心",
            "kCGWindowName": "Banner",
            "kCGWindowBounds": {"X": 1000.0, "Y": 200.0, "Width": 400.0, "Height": 160.0},
        }
        _reset_run([banner, *_base_macos26_windows()])
        out_bn, _r, _d = await _run(
            DesktopAction(kind=ActionKind.CLICK, target=chrome_pt), "m26-4-banner"
        )
        assert out_bn is _DispatchOutcome.BLOCKED and warps == [] and posted == []

        _reset_run(_base_macos26_windows())
        out_mb, _r, _d = await _run(
            DesktopAction(kind=ActionKind.CLICK, target=menubar_pt), "m26-4-menubar"
        )
        assert out_mb is _DispatchOutcome.BLOCKED and lookup_pids == [409] and warps == []
        assert posted == []
        _reset_run(_base_macos26_windows())
        out_mb_drag, _r, _d = await _run(
            DesktopAction(kind=ActionKind.DRAG, target=menubar_pt, end_target=chrome_end),
            "m26-4-menubar-drag",
        )
        assert out_mb_drag is _DispatchOutcome.BLOCKED and lookup_pids == [] and warps == []

        # 5. Default drag inside Chrome over 3 fullscreen backdrops: single-turn DRAG and
        #    cross-turn DRAG_START -> DRAG_MOVE -> RELEASE both PASS with minimal lsappinfo calls.
        _reset_run(_base_macos26_windows())
        out, rec, det = await _run(
            DesktopAction(kind=ActionKind.DRAG, target=chrome_start, end_target=chrome_end),
            "m26-5-drag",
        )
        assert out is _DispatchOutcome.DISPATCHED and rec is not None and rec.ok and det == ""
        assert any(ev[0] == "left_down" for ev in posted)
        assert any(ev[0] == "left_drag" for ev in posted)
        assert any(ev[0] == "left_up" for ev in posted)
        assert rt.held_pointer is None
        assert lookup_pids == [73123, 736, 665, 64070]

        _reset_run(_base_macos26_windows())
        out_s, rec_s, _ = await _run(
            DesktopAction(kind=ActionKind.DRAG_START, target=chrome_start), "m26-5-ds"
        )
        assert out_s is _DispatchOutcome.DISPATCHED and rec_s and rec_s.ok
        assert rt.held_pointer is not None and lookup_pids == [73123, 736, 665, 64070]

        lookup_pids.clear()
        out_m, rec_m, _ = await _run(
            DesktopAction(kind=ActionKind.DRAG_MOVE, target=chrome_pt), "m26-5-dm"
        )
        assert out_m is _DispatchOutcome.DISPATCHED and rec_m and rec_m.ok
        assert rt.held_pointer is not None and lookup_pids == [73123, 736, 665, 64070]

        lookup_pids.clear()
        out_r, rec_r, _ = await _run(
            DesktopAction(kind=ActionKind.RELEASE, target=chrome_end), "m26-5-rel"
        )
        assert out_r is _DispatchOutcome.DISPATCHED and rec_r and rec_r.ok
        assert rt.held_pointer is None and lookup_pids == [73123, 736, 665, 64070]

        # Two-endpoint DRAG_START inside Chrome also deduplicates to 4 unique PID lookups.
        _reset_run(_base_macos26_windows())
        out_s2, rec_s2, _ = await _run(
            DesktopAction(kind=ActionKind.DRAG_START, target=chrome_start, end_target=chrome_end),
            "m26-5-ds2",
        )
        assert out_s2 is _DispatchOutcome.DISPATCHED and rec_s2 and rec_s2.ok
        assert lookup_pids == [73123, 736, 665, 64070]
        assert rt.release_held_pointer() is True

        # 6. Default drag landing in 系统设置 or Dock -> BLOCKED, zero events.
        _reset_run(_base_macos26_windows())
        out_ds, _r, det_ds = await _run(
            DesktopAction(kind=ActionKind.DRAG, target=chrome_start, end_target=settings_pt),
            "m26-6-settings",
        )
        assert out_ds is _DispatchOutcome.BLOCKED and "protected target window" in det_ds.lower()
        assert warps == [] and posted == [] and rt.held_pointer is None

        _reset_run(_base_macos26_windows())
        out_dd, _r, det_dd = await _run(
            DesktopAction(kind=ActionKind.DRAG, target=chrome_start, end_target=dock_pt),
            "m26-6-dock",
        )
        assert out_dd is _DispatchOutcome.BLOCKED and "unable to verify" in det_dd.lower()
        assert warps == [] and posted == [] and rt.held_pointer is None

        # 7. Reverse TOCTOU: during START PID lookup, END switches from Chrome to Mail -> BLOCKED.
        mail_over_chrome = {
            "kCGWindowNumber": 99200,
            "kCGWindowOwnerPID": 88888,
            "kCGWindowLayer": 0,
            "kCGWindowAlpha": 1.0,
            "kCGWindowOwnerName": "Mail",
            "kCGWindowName": "Inbox",
            "kCGWindowBounds": {"X": 1180.0, "Y": 52.0, "Width": 300.0, "Height": 600.0},
        }
        # 7a. Same-window Chrome drag: Mail pops over chrome_end during Chrome PID lookup.
        _reset_run(_base_macos26_windows())
        lookup_hook[0] = lambda pid: (
            windows_ref.insert(4, mail_over_chrome) if pid == 64070 else None
        )
        out_r1, _r, det_r1 = await _run(
            DesktopAction(kind=ActionKind.DRAG, target=chrome_start, end_target=chrome_end),
            "m26-7-same",
        )
        assert out_r1 is _DispatchOutcome.BLOCKED and "target window changed" in det_r1.lower()
        assert lookup_pids == [73123, 736, 665, 64070]
        assert warps == [] and posted == [] and rt.held_pointer is None

        # 7b. Cross-window DRAG & DRAG_START(TextEdit -> Chrome): Mail replaces Chrome during
        #     TextEdit start PID lookup; single initial snapshot catches drift without looking up Mail.
        for kind in (ActionKind.DRAG, ActionKind.DRAG_START):
            _reset_run(_base_macos26_windows())
            mail_full = {
                **mail_over_chrome,
                "kCGWindowBounds": {"X": 88.0, "Y": 52.0, "Width": 1200.0, "Height": 1276.0},
            }
            lookup_hook[0] = lambda pid, _m=mail_full: (
                windows_ref.insert(4, _m) if pid == 55000 else None
            )
            out_r2, _r, det_r2 = await _run(
                DesktopAction(kind=kind, target=textedit_pt, end_target=chrome_pt),
                f"m26-7-cross-{kind.value}",
            )
            assert out_r2 is _DispatchOutcome.BLOCKED and "target window changed" in det_r2.lower()
            assert lookup_pids == [73123, 736, 665, 55000, 64070]
            assert 88888 not in lookup_pids
            assert warps == [] and posted == [] and rt.held_pointer is None


def test_bare_runtime_independent_click_blocks_protected_foreground_with_zero_ax_uia(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bare LocalDesktopRuntime().dispatch(CLICK) falls back to env protection guard before AX/UIA."""
    ax_calls: list[dict[str, Any]] = []
    uia_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        desktop_mod,
        "activate_macos_ax_at_point",
        lambda **kw: (ax_calls.append(kw), AXActivationResult(ok=True))[1],
    )
    monkeypatch.setattr(
        desktop_mod,
        "activate_win32_uia_at_point",
        lambda **kw: (uia_calls.append(kw), AXActivationResult(ok=True))[1],
    )

    mac_rt = LocalDesktopRuntime(independent_cursor=True)
    mac_rt.system = "darwin"
    mac_rt.screen_bounds = lambda: (0, 0, 1440, 900)  # type: ignore[method-assign]
    mac_rt.foreground_window = lambda: WindowInfo(  # type: ignore[method-assign]
        title="Appearance",
        app_name="System Settings",
        owner_name="System Settings",
        window_id="cgwin:901:8010",
        readable=True,
        bounds=(100, 80, 900, 600),
        bundle_id="com.apple.systempreferences",
    )
    mac_rec = mac_rt.dispatch(
        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)), "bare-mac-prot"
    )
    assert mac_rec.ok is False and "protected foreground window" in mac_rec.detail.lower()
    assert ax_calls == []

    win_rt = LocalDesktopRuntime(independent_cursor=True)
    win_rt.system = "windows"
    win_rt.screen_bounds = lambda: (0, 0, 1920, 1080)  # type: ignore[method-assign]
    win_rt.foreground_window = lambda: WindowInfo(  # type: ignore[method-assign]
        title="1Password",
        app_name="1Password.exe",
        owner_name="1Password.exe",
        window_id="win32:900:1234",
        readable=True,
        bounds=(100, 80, 900, 600),
    )
    win_rec = win_rt.dispatch(
        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)), "bare-win-prot"
    )
    assert win_rec.ok is False and "protected foreground window" in win_rec.detail.lower()
    assert uia_calls == []


def test_macos_drag_post_press_settle_and_cancel_immediate_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """macOS DRAG / two-endpoint DRAG_START settle after MouseDown and release immediately on cancel."""
    monkeypatch.delenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", raising=False)
    timeline: list[Any] = []
    chrome_win = {
        "kCGWindowNumber": 7002,
        "kCGWindowOwnerPID": 500,
        "kCGWindowLayer": 0,
        "kCGWindowAlpha": 1.0,
        "kCGWindowOwnerName": "Google Chrome",
        "kCGWindowName": "Slider",
        "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 1440.0, "Height": 900.0},
    }
    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGNullWindowID=0,
        kCGCursorWindowLevelKey=19,
        kCGDockWindowLevelKey=7,
        CGWindowLevelForKey=lambda k: 2147483630 if k == 19 else (20 if k == 7 else 0),
        CGWindowListCopyWindowInfo=lambda _o, _n: [chrome_win],
        kCGMouseButtonLeft=0,
        kCGMouseButtonRight=1,
        kCGMouseButtonCenter=2,
        kCGHIDEventTap=0,
        kCGEventMouseMoved="mouse_moved",
        kCGEventLeftMouseDown="left_down",
        kCGEventLeftMouseDragged="left_drag",
        kCGEventLeftMouseUp="left_up",
        CGEventCreateMouseEvent=lambda _s, typ, pt, b: (typ, pt, b),
        CGEventPost=lambda _tap, ev: timeline.append(ev[0]),
        CGWarpMouseCursorPosition=lambda _pt: (timeline.append("warp"), 0)[1],
        CGAssociateMouseAndMouseCursorPosition=lambda _yes: 0,
    )
    monkeypatch.setattr(
        desktop_mod,
        "_macos_app_info_for_pid",
        lambda pid: ("Google Chrome", "com.google.Chrome") if pid == 500 else None,
    )

    class _DragRt(LocalDesktopRuntime):
        def __init__(self) -> None:
            super().__init__(independent_cursor=True)
            self.system = "darwin"

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1440, 900)

        def foreground_window(self) -> WindowInfo:
            return WindowInfo(
                title="Slider",
                app_name="Google Chrome",
                owner_name="Google Chrome",
                window_id="cgwin:500:7002",
                readable=True,
                bounds=(0, 0, 1440, 900),
                bundle_id="com.google.Chrome",
            )

    rt = _DragRt()
    cancel_on_duration: list[float | None] = [None]

    def _fake_settle(duration_s: float, *, poll_s: float = 0.01) -> bool:
        _ = poll_s
        timeline.append(("settle", duration_s))
        return cancel_on_duration[0] != duration_s

    monkeypatch.setattr(rt, "_sleep_dispatch_settle", _fake_settle)

    with patch.dict(sys.modules, {"Quartz": fake_quartz}):
        # 1. Normal single-turn DRAG warps before MouseMoved, settles hover & down, then releases immediately.
        rec_ok = rt.dispatch(
            DesktopAction(
                kind=ActionKind.DRAG,
                target=NormCoord(200, 300),
                end_target=NormCoord(600, 300),
            ),
            "drag-settle-ok",
        )
        assert rec_ok.ok is True and rt.held_pointer is None
        warp_idx = timeline.index("warp")
        move_idx = timeline.index("mouse_moved")
        hover_idx = timeline.index(("settle", desktop_mod._MACOS_DRAG_HOVER_SETTLE_S))
        down_idx = timeline.index("left_down")
        settle_idx = timeline.index(("settle", desktop_mod._MACOS_DRAG_DOWN_SETTLE_S))
        first_drag_idx = timeline.index("left_drag")
        last_drag_idx = len(timeline) - 1 - timeline[::-1].index("left_drag")
        up_idx = timeline.index("left_up")
        assert (
            warp_idx
            < move_idx
            < hover_idx
            < down_idx
            < settle_idx
            < first_drag_idx
            <= last_drag_idx
            < up_idx
        )
        # Zero post-drag up-settle between final drag and mouse-up.
        assert not any(
            isinstance(ev, tuple) and ev[0] == "settle" for ev in timeline[last_drag_idx:]
        )

        # 2. Cancellation during pre-down hover settle aborts BEFORE pressing the mouse button.
        cancel_on_duration[0] = desktop_mod._MACOS_DRAG_HOVER_SETTLE_S
        for kind in (ActionKind.DRAG, ActionKind.DRAG_START):
            timeline.clear()
            rec_hover_cancel = rt.dispatch(
                DesktopAction(
                    kind=kind,
                    target=NormCoord(200, 300),
                    end_target=NormCoord(600, 300),
                ),
                f"drag-hover-cancel-{kind.value}",
            )
            assert rec_hover_cancel.ok is False and "cancelled" in rec_hover_cancel.detail.lower()
            assert "left_down" not in timeline and "left_drag" not in timeline
            assert "left_up" not in timeline and rt.held_pointer is None

        # 3. Cancellation during post-press settle aborts before any drag and immediately releases!
        cancel_on_duration[0] = desktop_mod._MACOS_DRAG_DOWN_SETTLE_S
        for kind in (ActionKind.DRAG, ActionKind.DRAG_START):
            timeline.clear()
            rec_cancel = rt.dispatch(
                DesktopAction(
                    kind=kind,
                    target=NormCoord(200, 300),
                    end_target=NormCoord(600, 300),
                ),
                f"drag-settle-cancel-{kind.value}",
            )
            assert rec_cancel.ok is False and "cancelled" in rec_cancel.detail.lower()
            assert "left_drag" not in timeline
            assert timeline.index("left_down") < timeline.index("left_up")
            assert rt.held_pointer is None


@pytest.mark.asyncio
async def test_macos26_backdrop_tuple_wid_reuse_blocks_and_dedups_quartz_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Backdrop fast recheck enforces (wid, owner_pid, layer) tuple and avoids duplicate Quartz reads."""
    monkeypatch.delenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", raising=False)
    monkeypatch.setenv("MYSKY_SHELL_PID", "777")

    cursor_px = [(1600, 300)]
    posted: list[Any] = []
    warps: list[Any] = []
    snapshot_calls = [0]

    def _base_wins() -> list[dict[str, Any]]:
        return [
            {
                "kCGWindowNumber": 22313,
                "kCGWindowOwnerPID": 731,
                "kCGWindowLayer": 24,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "截屏",
                "kCGWindowName": "",
                "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 2560.0, "Height": 1440.0},
            },
            {
                "kCGWindowNumber": 25,
                "kCGWindowOwnerPID": 736,
                "kCGWindowLayer": 21,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "通知中心",
                "kCGWindowName": "Notification Center",
                "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 2560.0, "Height": 1440.0},
            },
            {
                "kCGWindowNumber": 9,
                "kCGWindowOwnerPID": 665,
                "kCGWindowLayer": 20,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "程序坞",
                "kCGWindowName": "Dock",
                "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 2560.0, "Height": 1440.0},
            },
            {
                "kCGWindowNumber": 7002,
                "kCGWindowOwnerPID": 500,
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "Google Chrome",
                "kCGWindowName": "Tab",
                "kCGWindowBounds": {"X": 1300.0, "Y": 55.0, "Width": 1150.0, "Height": 1120.0},
            },
        ]

    windows_ref = _base_wins()
    pid_apps = {
        731: ("截屏", "com.apple.screencaptureui"),
        736: ("通知中心", "com.apple.notificationcenterui"),
        665: ("程序坞", "com.apple.dock"),
        500: ("Google Chrome", "com.google.Chrome"),
        905: ("SecurityAgent", "com.apple.SecurityAgent"),
    }
    lookup_hook: list[Callable[[int], None] | None] = [None]

    def _lookup(pid: int) -> tuple[str, str] | None:
        if lookup_hook[0] is not None:
            lookup_hook[0](pid)
        return pid_apps.get(pid)

    monkeypatch.setattr(desktop_mod, "_macos_app_info_for_pid", _lookup)
    monkeypatch.setattr(
        desktop_mod,
        "activate_macos_ax_at_point",
        lambda **_kw: AXActivationResult(
            ok=False, reason_code="window_unverified", detail="outside verified foreground window"
        ),
    )

    def _copy_wins(_o: Any, _n: Any) -> list[dict[str, Any]]:
        snapshot_calls[0] += 1
        return list(windows_ref)

    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGNullWindowID=0,
        kCGCursorWindowLevelKey=19,
        kCGDockWindowLevelKey=7,
        CGWindowLevelForKey=lambda k: 2147483630 if k == 19 else (20 if k == 7 else 0),
        CGWindowListCopyWindowInfo=_copy_wins,
        kCGMouseButtonLeft=0,
        kCGMouseButtonRight=1,
        kCGMouseButtonCenter=2,
        kCGHIDEventTap=0,
        kCGEventMouseMoved="mouse_moved",
        kCGEventLeftMouseDown="left_down",
        kCGEventLeftMouseDragged="left_drag",
        kCGEventLeftMouseUp="left_up",
        kCGMouseEventClickState=1,
        CGEventCreateMouseEvent=lambda _s, typ, pt, b: (typ, pt, b),
        CGEventSetIntegerValueField=lambda _e, _f, _v: None,
        CGEventPost=lambda _tap, ev: posted.append(ev),
        CGWarpMouseCursorPosition=lambda pt: (
            warps.append(pt),
            cursor_px.__setitem__(0, (round(pt[0]), round(pt[1]))),
            0,
        )[2],
        CGAssociateMouseAndMouseCursorPosition=lambda _yes: 0,
    )
    fg = WindowInfo(
        title="Untitled",
        app_name="TextEdit",
        owner_name="TextEdit",
        window_id="cgwin:200:1001",
        readable=True,
        bounds=(100, 80, 950, 650),
        bundle_id="com.apple.TextEdit",
    )

    class _Rt(LocalDesktopRuntime):
        def __init__(self) -> None:
            super().__init__(independent_cursor=True)
            self.system = "darwin"

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 2560, 1440)

        def foreground_window(self) -> WindowInfo:
            return fg

        def pointer_position(self) -> tuple[int, int] | None:
            return cursor_px[0]

    rt = _Rt()
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40))
    ctrl = MySkyController(rt, cfg)
    tok = _RunToken(1, asyncio.get_running_loop(), guard=ctrl.guard)
    ctrl._active_token = tok

    async def _run(act: DesktopAction, aid: str) -> tuple[_DispatchOutcome, Any, str]:
        return await asyncio.to_thread(
            ctrl._safe_dispatch_sync, act, aid, "Untitled", tok, expected_window=fg
        )

    def _mutate_wid_owner(pid: int) -> None:
        if pid == 500:
            windows_ref[0] = {
                **windows_ref[0],
                "kCGWindowOwnerPID": 905,
                "kCGWindowOwnerName": "SecurityAgent",
            }

    def _mutate_dock_layer(pid: int) -> None:
        if pid == 500:
            windows_ref[2] = {**windows_ref[2], "kCGWindowLayer": 19}

    def _mutate_dock_partial(pid: int) -> None:
        if pid == 500:
            windows_ref[2] = {
                **windows_ref[2],
                "kCGWindowBounds": {"X": 1450.0, "Y": 180.0, "Width": 480.0, "Height": 360.0},
            }

    with patch.dict(sys.modules, {"Quartz": fake_quartz}):
        # 1. wid reuse with changed owner_pid, changed Dock layer, or resized Dock all fail closed.
        for label, hook in (
            ("switch_id", _mutate_wid_owner),
            ("dock_layer_change", _mutate_dock_layer),
            ("dock_partial", _mutate_dock_partial),
        ):
            for kind, action in (
                ("click", DesktopAction(kind=ActionKind.CLICK, target=NormCoord(650, 230))),
                (
                    "drag",
                    DesktopAction(
                        kind=ActionKind.DRAG,
                        target=NormCoord(600, 230),
                        end_target=NormCoord(650, 230),
                    ),
                ),
            ):
                windows_ref[:] = _base_wins()
                posted.clear()
                warps.clear()
                cursor_px[0] = (1600, 300)
                ctrl.guard.record_dispatched_pointer((1600, 300))
                lookup_hook[0] = hook
                out, _rec, _det = await _run(action, f"tuple-{label}-{kind}")
                assert out is _DispatchOutcome.BLOCKED, (label, kind, out, _det)
                assert warps == [] and posted == [] and rt.held_pointer is None

        # 2. _macos_gate_drag_targets skips redundant bind-time final snapshot (2 Quartz reads total),
        #    while direct _macos_bind_safe_targets(..., verify_final=True) default keeps internal verify.
        windows_ref[:] = _base_wins()
        lookup_hook[0] = None
        snapshot_calls[0] = 0
        bound, ignored = rt._macos_gate_drag_targets([(1663, 331)], bounds=(0, 0, 2560, 1440))
        assert bound and ignored == frozenset({(22313, 731, 24), (25, 736, 21), (9, 665, 20)})
        assert snapshot_calls[0] == 2

        snapshot_calls[0] = 0
        err, bound2, ignored2 = rt._macos_bind_safe_targets(
            [(1663, 331)], bounds=(0, 0, 2560, 1440), allow_foreground=True
        )
        assert err is None and bound2 and ignored2 == ignored
        assert snapshot_calls[0] == 2


@pytest.mark.asyncio
async def test_macos_drag_post_press_settle_rechecks_targets_focus_and_pointer_takeover(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Mid-settle overlay, focus change, or human pointer drift aborts drag before any drag event."""
    monkeypatch.delenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", raising=False)
    monkeypatch.setenv("MYSKY_SHELL_PID", "777")

    cursor_px = [(110, 115)]
    posted: list[tuple[str, tuple[float, float], int]] = []
    fg_base = WindowInfo(
        title="Untitled",
        app_name="TextEdit",
        owner_name="TextEdit",
        window_id="cgwin:200:1001",
        readable=True,
        bounds=(100, 80, 950, 650),
        bundle_id="com.apple.TextEdit",
    )
    fg_ref = [fg_base]

    def _base_wins() -> list[dict[str, Any]]:
        return [
            {
                "kCGWindowNumber": 1001,
                "kCGWindowOwnerPID": 200,
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "TextEdit",
                "kCGWindowName": "Untitled",
                "kCGWindowBounds": {"X": 100.0, "Y": 80.0, "Width": 950.0, "Height": 650.0},
            },
            {
                "kCGWindowNumber": 7002,
                "kCGWindowOwnerPID": 500,
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "Google Chrome",
                "kCGWindowName": "Tab",
                "kCGWindowBounds": {"X": 1300.0, "Y": 55.0, "Width": 1150.0, "Height": 1120.0},
            },
        ]

    windows_ref = _base_wins()
    pid_apps = {
        200: ("TextEdit", "com.apple.TextEdit"),
        500: ("Google Chrome", "com.google.Chrome"),
    }
    monkeypatch.setattr(desktop_mod, "_macos_app_info_for_pid", lambda pid: pid_apps.get(pid))

    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGNullWindowID=0,
        kCGCursorWindowLevelKey=19,
        kCGDockWindowLevelKey=7,
        CGWindowLevelForKey=lambda k: 2147483630 if k == 19 else (20 if k == 7 else 0),
        CGWindowListCopyWindowInfo=lambda _o, _n: list(windows_ref),
        kCGMouseButtonLeft=0,
        kCGMouseButtonRight=1,
        kCGMouseButtonCenter=2,
        kCGHIDEventTap=0,
        kCGEventMouseMoved="mouse_moved",
        kCGEventLeftMouseDown="left_down",
        kCGEventLeftMouseDragged="left_drag",
        kCGEventLeftMouseUp="left_up",
        CGEventCreateMouseEvent=lambda _s, typ, pt, b: (typ, pt, b),
        CGEventPost=lambda _tap, ev: posted.append(ev),
        CGWarpMouseCursorPosition=lambda pt: (
            cursor_px.__setitem__(0, (round(pt[0]), round(pt[1]))),
            0,
        )[1],
        CGAssociateMouseAndMouseCursorPosition=lambda _yes: 0,
    )

    class _Rt(LocalDesktopRuntime):
        def __init__(self) -> None:
            super().__init__(independent_cursor=True)
            self.system = "darwin"

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 2560, 1440)

        def foreground_window(self) -> WindowInfo:
            return fg_ref[0]

        def pointer_position(self) -> tuple[int, int] | None:
            return cursor_px[0]

    rt = _Rt()
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40))
    ctrl = MySkyController(rt, cfg)
    tok = _RunToken(1, asyncio.get_running_loop(), guard=ctrl.guard)
    ctrl._active_token = tok

    settle_hook: list[Callable[[], None] | None] = [None]
    settle_target_s: list[float] = [desktop_mod._MACOS_DRAG_DOWN_SETTLE_S]

    def _settle_with_hook(duration_s: float, *, poll_s: float = 0.01) -> bool:
        _ = poll_s
        if settle_hook[0] is not None and duration_s == settle_target_s[0]:
            settle_hook[0]()
        return not rt._is_dispatch_cancelled()

    monkeypatch.setattr(rt, "_sleep_dispatch_settle", _settle_with_hook)

    vault_win = {
        "kCGWindowNumber": 8001,
        "kCGWindowOwnerPID": 900,
        "kCGWindowLayer": 0,
        "kCGWindowAlpha": 1.0,
        "kCGWindowOwnerName": "1Password",
        "kCGWindowName": "Vault",
        "kCGWindowBounds": {"X": 1300.0, "Y": 55.0, "Width": 1150.0, "Height": 1120.0},
    }
    mail_win = {
        "kCGWindowNumber": 8003,
        "kCGWindowOwnerPID": 903,
        "kCGWindowLayer": 0,
        "kCGWindowAlpha": 1.0,
        "kCGWindowOwnerName": "Mail",
        "kCGWindowName": "Inbox",
        "kCGWindowBounds": {"X": 1300.0, "Y": 55.0, "Width": 1150.0, "Height": 1120.0},
    }
    vault_fg = WindowInfo(
        title="Vault",
        app_name="1Password",
        owner_name="1Password",
        window_id="cgwin:900:8001",
        readable=True,
        bounds=(1300, 55, 1150, 1120),
        bundle_id="com.1password.1password",
    )

    def _mut_vault() -> None:
        windows_ref.insert(0, vault_win)

    def _mut_mail() -> None:
        windows_ref.insert(0, mail_win)

    def _mut_focus() -> None:
        windows_ref.insert(0, vault_win)
        fg_ref[0] = vault_fg

    def _mut_pointer_72px() -> None:
        cursor_px[0] = (cursor_px[0][0] + 72, cursor_px[0][1])

    start_c = NormCoord(150, 230)
    end_c = NormCoord(650, 230)

    with patch.dict(sys.modules, {"Quartz": fake_quartz}):
        for label, hook, expected_substr in (
            ("vault", _mut_vault, "protected target window"),
            ("mail", _mut_mail, "target window changed"),
            ("focus", _mut_focus, "protected"),
            ("takeover_72px", _mut_pointer_72px, "takeover"),
        ):
            for kind in (ActionKind.DRAG, ActionKind.DRAG_START):
                windows_ref[:] = _base_wins()
                fg_ref[0] = fg_base
                posted.clear()
                cursor_px[0] = (110, 115)
                ctrl.guard.record_dispatched_pointer((110, 115))
                settle_hook[0] = hook
                out, _rec, det = await asyncio.to_thread(
                    ctrl._safe_dispatch_sync,
                    DesktopAction(kind=kind, target=start_c, end_target=end_c),
                    f"settle-{label}-{kind.value}",
                    "Untitled",
                    tok,
                    expected_window=fg_base,
                )
                assert out is _DispatchOutcome.BLOCKED, (label, kind, out, det)
                assert expected_substr in det.lower(), (label, kind, det)
                assert not any(ev[0] == "left_drag" for ev in posted), (label, kind, posted)
                downs = [ev for ev in posted if ev[0] == "left_down"]
                ups = [ev for ev in posted if ev[0] == "left_up"]
                assert len(downs) == 1 and len(ups) == 1 and ups[0][1] == downs[0][1]
                assert rt.held_pointer is None and rt.pointer_stuck is False

        # Hover-settle mutation (before MouseDown) blocks with ZERO left_down/left_drag/left_up.
        settle_target_s[0] = desktop_mod._MACOS_DRAG_HOVER_SETTLE_S
        for label, hook, expected_substr in (
            ("hover_vault", _mut_vault, "protected target window"),
            ("hover_takeover", _mut_pointer_72px, "takeover"),
        ):
            windows_ref[:] = _base_wins()
            fg_ref[0] = fg_base
            posted.clear()
            cursor_px[0] = (110, 115)
            ctrl.guard.record_dispatched_pointer((110, 115))
            settle_hook[0] = hook
            out_h, _rec_h, det_h = await asyncio.to_thread(
                ctrl._safe_dispatch_sync,
                DesktopAction(kind=ActionKind.DRAG, target=start_c, end_target=end_c),
                f"settle-{label}",
                "Untitled",
                tok,
                expected_window=fg_base,
            )
            assert out_h is _DispatchOutcome.BLOCKED, (label, out_h, det_h)
            assert expected_substr in det_h.lower(), (label, det_h)
            assert not any(ev[0] in {"left_down", "left_drag", "left_up"} for ev in posted), posted
            assert rt.held_pointer is None and rt.pointer_stuck is False

        # Stable control passes cleanly with drag events landing at end target.
        settle_target_s[0] = desktop_mod._MACOS_DRAG_DOWN_SETTLE_S
        windows_ref[:] = _base_wins()
        fg_ref[0] = fg_base
        posted.clear()
        cursor_px[0] = (110, 115)
        ctrl.guard.record_dispatched_pointer((110, 115))
        settle_hook[0] = None
        out_ok, rec_ok, det_ok = await asyncio.to_thread(
            ctrl._safe_dispatch_sync,
            DesktopAction(kind=ActionKind.DRAG, target=start_c, end_target=end_c),
            "settle-control-ok",
            "Untitled",
            tok,
            expected_window=fg_base,
        )
        assert out_ok is _DispatchOutcome.DISPATCHED and rec_ok is not None and rec_ok.ok
        assert det_ok == "" and any(ev[0] == "left_drag" for ev in posted)
        assert rt.held_pointer is None and rt.pointer_stuck is False


def test_macos_move_cursor_warps_before_mouse_moved() -> None:
    """_macos_move_cursor warps WindowServer cursor first, then posts MouseMoved (none on warp error)."""
    calls: list[tuple[str, Any]] = []
    warp_rc = [0]

    fake_quartz = SimpleNamespace(
        kCGMouseButtonLeft=0,
        kCGHIDEventTap=0,
        kCGEventMouseMoved="mouse_moved",
        CGWarpMouseCursorPosition=lambda pt: (calls.append(("warp", pt)), warp_rc[0])[1],
        CGAssociateMouseAndMouseCursorPosition=lambda yes: (calls.append(("assoc", yes)), 0)[1],
        CGEventCreateMouseEvent=lambda _s, typ, pt, b: (typ, pt, b),
        CGEventPost=lambda _tap, ev: calls.append(("post", ev)),
    )

    LocalDesktopRuntime._macos_move_cursor(fake_quartz, (320.0, 240.0))
    assert calls == [
        ("warp", (320.0, 240.0)),
        ("assoc", True),
        ("post", ("mouse_moved", (320.0, 240.0), 0)),
    ]

    calls.clear()
    warp_rc[0] = 1000
    with pytest.raises(DispatchAborted, match="CGError=1000"):
        LocalDesktopRuntime._macos_move_cursor(fake_quartz, (320.0, 240.0))
    assert calls == [("warp", (320.0, 240.0))]


def test_macos_open_app_waits_for_readable_focus_window(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """_macos_dispatch_open_app waits through unreadable handoff, fast-returns if active, cancels, and caps."""
    notes_win = WindowInfo(
        title="Note",
        app_name="Notes",
        owner_name="Notes",
        window_id="cgwin:100:1",
        readable=True,
        bundle_id="com.apple.Notes",
    )
    half_calc = WindowInfo(
        title="",
        app_name="Calculator",
        owner_name="",
        window_id="",
        readable=False,
        bundle_id="com.apple.calculator",
    )
    ready_calc = WindowInfo(
        title="Calculator",
        app_name="Calculator",
        owner_name="Calculator",
        window_id="cgwin:400:77",
        readable=True,
        bundle_id="com.apple.calculator",
    )

    fg_seq: list[WindowInfo] = []
    fg_calls = [0]
    sleeps: list[float] = []
    cancelled = [False]
    cancel_on_sleep = [False]

    class _OpenFocusRt(LocalDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.system = "darwin"

        def foreground_window(self) -> WindowInfo:
            idx = fg_calls[0]
            fg_calls[0] += 1
            return fg_seq[min(idx, len(fg_seq) - 1)]

    rt = _OpenFocusRt()
    monkeypatch.setattr(
        desktop_mod.subprocess,
        "run",
        lambda *_a, **_kw: SimpleNamespace(returncode=0, stdout=""),
    )
    cal_app = tmp_path / "Calendar.app"
    (cal_app / "Contents").mkdir(parents=True)
    (cal_app / "Contents" / "Info.plist").write_bytes(
        plistlib.dumps({"CFBundleName": "Calendar", "CFBundleIdentifier": "com.apple.iCal"})
    )
    open_cmd_map: dict[str, list[str]] = {
        "Calculator": ["open", "/System/Applications/Calculator.app"],
        "计算器": ["open", "/System/Applications/Calculator.app"],
        "Chrome": ["open", "/Applications/Google Chrome.app"],
        "Calendar": ["open", str(cal_app)],
        "CalendarNoPlist": ["open", "/System/Applications/Calendar.app"],
    }
    monkeypatch.setattr(
        rt,
        "_resolve_macos_open_cmd",
        lambda text: open_cmd_map.get(text, ["open", "-a", text]),
    )

    def _fake_sleep(duration_s: float, *, poll_s: float = 0.01) -> bool:
        _ = poll_s
        sleeps.append(duration_s)
        if cancel_on_sleep[0]:
            cancelled[0] = True
            return False
        return not cancelled[0]

    monkeypatch.setattr(rt, "_sleep_dispatch_settle", _fake_sleep)

    # 1. Cold start: still on old Notes once, then 2x readable=False/window_id="", then ready -> returns!
    fg_seq[:] = [notes_win, half_calc, half_calc, ready_calc]
    fg_calls[0] = 0
    sleeps.clear()
    with rt.pin_action_prep({"_expected_window": notes_win, "_is_cancelled": lambda: cancelled[0]}):
        rec = rt.dispatch(DesktopAction(kind=ActionKind.OPEN_APP, text="Calculator"), "oa-cold")
    assert rec.ok is True and fg_calls[0] == 4 and len(sleeps) == 3

    # 1b. Bare cold start (no cached pre_fg) with old Notes + transient Mail + unreadable waits for Calculator!
    mail_win = WindowInfo(
        title="Inbox",
        app_name="Mail",
        owner_name="Mail",
        window_id="cgwin:300:5",
        readable=True,
        bundle_id="com.apple.mail",
    )
    fg_seq[:] = [notes_win, mail_win, half_calc, ready_calc]
    fg_calls[0] = 0
    sleeps.clear()
    rec_bare = rt.dispatch(
        DesktopAction(kind=ActionKind.OPEN_APP, text="Calculator"), "oa-cold-bare"
    )
    assert rec_bare.ok is True and fg_calls[0] == 4 and len(sleeps) == 3

    # 1c. URL open still completes as soon as foreground changes to any new readable window.
    ready_chrome = WindowInfo(
        title="Home",
        app_name="Google Chrome",
        owner_name="Google Chrome",
        window_id="cgwin:500:7002",
        readable=True,
        bundle_id="com.google.Chrome",
    )
    fg_seq[:] = [notes_win, ready_chrome]
    fg_calls[0] = 0
    sleeps.clear()
    with rt.pin_action_prep({"_expected_window": notes_win, "_is_cancelled": lambda: cancelled[0]}):
        rec_url = rt.dispatch(
            DesktopAction(kind=ActionKind.OPEN_APP, text="https://example.com"), "oa-url"
        )
    assert rec_url.ok is True and fg_calls[0] == 2 and len(sleeps) == 1

    # 2. Target already in foreground (English or localized query -> Calculator.app): 0ms wait (0 sleeps).
    for target_name in ("Calculator", "计算器"):
        fg_seq[:] = [ready_calc]
        fg_calls[0] = 0
        sleeps.clear()
        with rt.pin_action_prep(
            {"_expected_window": ready_calc, "_is_cancelled": lambda: cancelled[0]}
        ):
            rec_fg = rt.dispatch(
                DesktopAction(kind=ActionKind.OPEN_APP, text=target_name), f"oa-fg-{target_name}"
            )
        assert rec_fg.ok is True and fg_calls[0] == 1 and sleeps == []

    # 2b. Finder Desktop with background Chrome in owner_name does NOT falsely match OPEN_APP("Chrome").
    finder_bg_chrome = WindowInfo(
        title="",
        app_name="访达",
        owner_name="Google Chrome",
        window_id="cgdesktop:659",
        readable=True,
        bundle_id="com.apple.finder",
    )
    fg_seq[:] = [finder_bg_chrome, ready_chrome]
    fg_calls[0] = 0
    sleeps.clear()
    with rt.pin_action_prep(
        {"_expected_window": finder_bg_chrome, "_is_cancelled": lambda: cancelled[0]}
    ):
        rec_bg = rt.dispatch(DesktopAction(kind=ActionKind.OPEN_APP, text="Chrome"), "oa-bg-chrome")
    assert rec_bg.ok is True and fg_calls[0] == 2 and len(sleeps) == 1

    # 2c. Strict identity: Notion Calendar must NOT satisfy Calendar.app (with or without Info.plist),
    #     Proton Mail must NOT satisfy Mail, and localized 日历 with com.apple.iCal matches immediately.
    notion_cal = WindowInfo(
        title="Notion Calendar",
        app_name="Notion Calendar",
        owner_name="Notion Calendar",
        window_id="cgwin:301:5",
        readable=True,
        bundle_id="com.cron.electron",
    )
    apple_cal = WindowInfo(
        title="Calendar",
        app_name="Calendar",
        owner_name="Calendar",
        window_id="cgwin:401:77",
        readable=True,
        bundle_id="com.apple.iCal",
    )
    apple_cal_zh = WindowInfo(
        title="日历",
        app_name="日历",
        owner_name="日历",
        window_id="cgwin:401:78",
        readable=True,
        bundle_id="com.apple.iCal",
    )
    apple_cal_nobid = WindowInfo(
        title="Calendar",
        app_name="Calendar",
        owner_name="Calendar",
        window_id="cgwin:401:79",
        readable=True,
        bundle_id="",
    )
    proton_mail = WindowInfo(
        title="Proton Mail",
        app_name="Proton Mail",
        owner_name="Proton Mail",
        window_id="cgwin:600:9",
        readable=True,
        bundle_id="ch.protonmail.desktop",
    )
    for target_q, seq, exp_calls, exp_sleeps in (
        ("Calendar", [notion_cal, apple_cal], 2, 1),
        ("Calendar", [apple_cal_zh], 1, 0),
        ("Calendar", [notion_cal, apple_cal_nobid], 2, 1),
        ("CalendarNoPlist", [notion_cal, apple_cal], 2, 1),
        ("Mail", [proton_mail, mail_win], 2, 1),
    ):
        fg_seq[:] = seq
        fg_calls[0] = 0
        sleeps.clear()
        rec_strict = rt.dispatch(
            DesktopAction(kind=ActionKind.OPEN_APP, text=target_q), f"oa-strict-{target_q}"
        )
        assert rec_strict.ok is True and fg_calls[0] == exp_calls and len(sleeps) == exp_sleeps

    # 3. Cancelled while waiting -> immediately raises DispatchAborted("cancelled", "cancelled").
    fg_seq[:] = [half_calc]
    fg_calls[0] = 0
    sleeps.clear()
    cancelled[0] = False
    cancel_on_sleep[0] = True
    with (
        rt.pin_action_prep({"_expected_window": notes_win, "_is_cancelled": lambda: cancelled[0]}),
        pytest.raises(DispatchAborted) as exc_info,
    ):
        rt.dispatch(DesktopAction(kind=ActionKind.OPEN_APP, text="Calculator"), "oa-cancel")
    assert exc_info.value.kind == "cancelled" and exc_info.value.reason == "cancelled"
    assert len(sleeps) == 1

    # 4. Target window never becomes ready -> exits cleanly at timeout cap without hanging.
    cancelled[0] = False
    cancel_on_sleep[0] = False
    fg_seq[:] = [half_calc]
    fg_calls[0] = 0
    sleeps.clear()
    monkeypatch.setattr(desktop_mod, "_MACOS_OPEN_APP_FOCUS_TIMEOUT_S", 0.05)
    monkeypatch.setattr(desktop_mod, "_MACOS_OPEN_APP_FOCUS_POLL_S", 0.015)
    monkeypatch.setattr(
        rt,
        "_sleep_dispatch_settle",
        LocalDesktopRuntime._sleep_dispatch_settle.__get__(rt, _OpenFocusRt),
    )
    rec_cap = rt.dispatch(DesktopAction(kind=ActionKind.OPEN_APP, text="Calculator"), "oa-cap")
    assert rec_cap.ok is True and fg_calls[0] >= 2


@pytest.mark.asyncio
async def test_macos_gate1_foreground_fallback_strict_and_protection_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Non-strict macOS clicks safely fall back on target_disabled/no_pressable_target/ax_press_failed while preserving strict/protection/TOCTOU/takeover walls."""
    monkeypatch.delenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", raising=False)
    monkeypatch.setenv("MYSKY_SHELL_PID", "777")

    cursor_px = [(80, 400)]
    posted: list[tuple[str, tuple[float, float], int]] = []
    warps: list[tuple[float, float]] = []
    snapshot_calls = [0]
    ax_calls = [0]

    finder_fg = WindowInfo(
        title="Applications",
        app_name="Finder",
        owner_name="Finder",
        window_id="cgwin:310:7101",
        readable=True,
        bounds=(0, 25, 1440, 875),
        bundle_id="com.apple.finder",
    )
    fg_ref = [finder_fg]

    def _finder_windows() -> list[dict[str, Any]]:
        return [
            {
                "kCGWindowNumber": 7101,
                "kCGWindowOwnerPID": 310,
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "Finder",
                "kCGWindowName": "Applications",
                "kCGWindowBounds": {"X": 0.0, "Y": 25.0, "Width": 1440.0, "Height": 875.0},
            }
        ]

    windows_ref = _finder_windows()
    pid_apps: dict[int, tuple[str, str] | None] = {
        310: ("Finder", "com.apple.finder"),
        900: ("1Password", "com.1password.1password"),
        901: ("系统设置", "com.apple.systempreferences"),
        903: ("Mail", "com.apple.mail"),
    }
    lookup_hook: list[Callable[[int], None] | None] = [None]
    warp_hook: list[Callable[[tuple[float, float]], None] | None] = [None]

    def _lookup_app(pid: int) -> tuple[str, str] | None:
        if lookup_hook[0] is not None:
            lookup_hook[0](pid)
        return pid_apps.get(pid)

    def _copy_wins(_o: Any, _n: Any) -> list[dict[str, Any]]:
        snapshot_calls[0] += 1
        return list(windows_ref)

    def _warp(pt: tuple[float, float]) -> int:
        warps.append(pt)
        cursor_px[0] = (round(pt[0]), round(pt[1]))
        if warp_hook[0] is not None:
            warp_hook[0](pt)
        return 0

    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGNullWindowID=0,
        kCGCursorWindowLevelKey=19,
        kCGDockWindowLevelKey=7,
        CGWindowLevelForKey=lambda k: 2147483630 if k == 19 else (20 if k == 7 else 0),
        CGWindowListCopyWindowInfo=_copy_wins,
        kCGMouseButtonLeft=0,
        kCGMouseButtonRight=1,
        kCGMouseButtonCenter=2,
        kCGHIDEventTap=0,
        kCGEventMouseMoved="mouse_moved",
        kCGEventLeftMouseDown="left_down",
        kCGEventLeftMouseUp="left_up",
        kCGMouseEventClickState=1,
        CGEventCreateMouseEvent=lambda _s, typ, pt, b: (typ, pt, b),
        CGEventSetIntegerValueField=lambda _e, _f, _v: None,
        CGEventPost=lambda _tap, ev: posted.append(ev),
        CGWarpMouseCursorPosition=_warp,
        CGAssociateMouseAndMouseCursorPosition=lambda _yes: 0,
    )

    class _FinderRt(LocalDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.system = "darwin"

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1440, 900)

        def foreground_window(self) -> WindowInfo:
            return fg_ref[0]

        def pointer_position(self) -> tuple[int, int] | None:
            return cursor_px[0]

    ax_res_box = [
        AXActivationResult(
            ok=False,
            reason_code="target_disabled",
            detail="blocked: macOS independent activation unavailable (target control is disabled)",
        )
    ]

    def _fake_ax(**_kw: Any) -> AXActivationResult:
        ax_calls[0] += 1
        return ax_res_box[0]

    monkeypatch.setattr(desktop_mod, "_macos_app_info_for_pid", _lookup_app)
    monkeypatch.setattr(desktop_mod, "activate_macos_ax_at_point", _fake_ax)

    rt = _FinderRt()
    cfg = AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40))
    ctrl = MySkyController(rt, cfg)
    tok = _RunToken(1, asyncio.get_running_loop(), guard=ctrl.guard)
    ctrl._active_token = tok

    # NormCoord(285, 650) on 1440x900 maps to (410, 584) — Finder /Applications Chrome icon.
    chrome_icon_coord = NormCoord(285, 650)
    assert chrome_icon_coord.to_device_px(1440, 900) == (410, 584)

    def _reset(wins: list[dict[str, Any]] | None = None, fg: WindowInfo | None = None) -> None:
        windows_ref[:] = _finder_windows() if wins is None else wins
        fg_ref[0] = finder_fg if fg is None else fg
        posted.clear()
        warps.clear()
        snapshot_calls[0] = 0
        ax_calls[0] = 0
        lookup_hook[0] = None
        warp_hook[0] = None
        cursor_px[0] = (80, 400)
        ctrl.guard.record_dispatched_pointer((80, 400))

    async def _click(aid: str) -> tuple[_DispatchOutcome, Any, str]:
        return await asyncio.to_thread(
            ctrl._safe_dispatch_sync,
            DesktopAction(kind=ActionKind.CLICK, target=chrome_icon_coord),
            aid,
            fg_ref[0].title,
            tok,
            expected_window=fg_ref[0],
        )

    with patch.dict(sys.modules, {"Quartz": fake_quartz}):
        # 1. Non-strict foreground fallback succeeds for verified target_disabled, no_pressable_target (ax_error=0), and ax_press_failed (-25206).
        for reason_code, ax_err in (
            ("target_disabled", 0),
            ("no_pressable_target", 0),
            ("ax_press_failed", _K_AX_ERROR_ACTION_UNSUPPORTED),
        ):
            _reset()
            ax_res_box[0] = AXActivationResult(
                ok=False,
                reason_code=reason_code,
                detail=f"blocked: macOS independent activation unavailable ({reason_code})",
                ax_error=ax_err,
                ancestors_verified_safe=True,
            )
            out, rec, det = await _click(f"g1-ok-{reason_code}")
            assert out is _DispatchOutcome.DISPATCHED and rec is not None and rec.ok and det == ""
            assert warps == [(410.0, 584.0)]
            assert any(ev[0] == "left_down" and ev[1] == (410.0, 584.0) for ev in posted)
            assert any(ev[0] == "left_up" and ev[1] == (410.0, 584.0) for ev in posted)
            assert snapshot_calls[0] >= 3

        # 1b. Unverified ancestors_verified_safe=False (default) and ambiguous AXPress errors (-25204/-25200) fail closed.
        for reason_code, ax_err, verified in (
            ("target_disabled", 0, False),
            ("no_pressable_target", 0, False),
            ("ax_press_failed", _K_AX_ERROR_ACTION_UNSUPPORTED, False),
            ("ax_press_failed", _K_AX_ERROR_CANNOT_COMPLETE, True),
            ("ax_press_failed", _K_AX_ERROR_FAILURE, True),
        ):
            _reset()
            ax_res_box[0] = AXActivationResult(
                ok=False,
                reason_code=reason_code,
                detail=f"blocked: {reason_code}",
                ax_error=ax_err,
                ancestors_verified_safe=verified,
            )
            out_u, _r, _d = await _click(f"g1-unverified-{reason_code}-{ax_err}-{int(verified)}")
            assert out_u is _DispatchOutcome.BLOCKED and warps == [] and posted == []

        # 2. Strict mode blocks ALL fallback reason codes with ZERO Quartz snapshots/warps/posts.
        monkeypatch.setenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", "1")
        for reason_code, ax_err in (
            ("target_disabled", 0),
            ("no_pressable_target", 0),
            ("ax_press_failed", _K_AX_ERROR_ACTION_UNSUPPORTED),
            ("window_unverified", 0),
        ):
            _reset()
            ax_res_box[0] = AXActivationResult(
                ok=False,
                reason_code=reason_code,
                detail=f"blocked: macOS independent activation unavailable ({reason_code})",
                ax_error=ax_err,
                ancestors_verified_safe=True,
            )
            out, _rec, det = await _click(f"g1-strict-{reason_code}")
            assert out is _DispatchOutcome.BLOCKED and reason_code in det
            assert warps == [] and posted == [] and snapshot_calls[0] == 0
        monkeypatch.delenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", raising=False)

        # 3. Hard never-fallback reason codes NEVER move pointer, post events, or take post-AX snapshots.
        for reason_code in (
            "protected_window",
            "secure_field",
            "permission_denied",
            "ax_not_trusted",
            "unsupported_platform",
            "cancelled",
        ):
            _reset()
            ax_res_box[0] = AXActivationResult(
                ok=False,
                reason_code=reason_code,
                detail="cancelled" if reason_code == "cancelled" else f"blocked: {reason_code}",
                ancestors_verified_safe=True,
            )
            out, _rec, _det = await _click(f"g1-never-{reason_code}")
            expected_out = (
                _DispatchOutcome.CANCELLED
                if reason_code == "cancelled"
                else _DispatchOutcome.BLOCKED
            )
            assert out is expected_out, (reason_code, out, _det)
            assert warps == [] and posted == [] and snapshot_calls[0] == 1

        # 4. Protected foreground windows (System Settings & 1Password) block with ZERO AX & ZERO Quartz calls.
        for prot_fg in (
            WindowInfo(
                title="系统设置",
                app_name="System Settings",
                owner_name="System Settings",
                window_id="cgwin:901:8002",
                readable=True,
                bundle_id="com.apple.systempreferences",
            ),
            WindowInfo(
                title="Personal Vault",
                app_name="1Password",
                owner_name="1Password",
                window_id="cgwin:900:8001",
                readable=True,
                bundle_id="com.1password.1password",
            ),
        ):
            _reset(fg=prot_fg)
            ax_res_box[0] = AXActivationResult(
                ok=False, reason_code="target_disabled", detail="disabled"
            )
            out, _rec, det = await _click(f"g1-prot-fg-{prot_fg.bundle_id}")
            assert out is _DispatchOutcome.BLOCKED and "protected" in det.lower()
            assert ax_calls[0] == 0 and warps == [] and posted == [] and snapshot_calls[0] == 0

        # 5. Protected overlapping target window (opaque System Settings or 1Password) blocks fallback with 0 Quartz moves.
        for prot_win in (
            {
                "kCGWindowNumber": 8002,
                "kCGWindowOwnerPID": 901,
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "SettingsHost",
                "kCGWindowName": "",
                "kCGWindowBounds": {"X": 200.0, "Y": 400.0, "Width": 500.0, "Height": 400.0},
            },
            {
                "kCGWindowNumber": 8001,
                "kCGWindowOwnerPID": 900,
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "1Password",
                "kCGWindowName": "Vault",
                "kCGWindowBounds": {"X": 200.0, "Y": 400.0, "Width": 500.0, "Height": 400.0},
            },
        ):
            for reason_code, ax_err in (
                ("target_disabled", 0),
                ("no_pressable_target", 0),
                ("ax_press_failed", _K_AX_ERROR_ACTION_UNSUPPORTED),
            ):
                _reset(wins=[prot_win, *_finder_windows()])
                ax_res_box[0] = AXActivationResult(
                    ok=False,
                    reason_code=reason_code,
                    detail=f"blocked: {reason_code}",
                    ax_error=ax_err,
                    ancestors_verified_safe=True,
                )
                out, _rec, det = await _click(
                    f"g1-prot-ov-{prot_win['kCGWindowNumber']}-{reason_code}"
                )
                assert out is _DispatchOutcome.BLOCKED and warps == [] and posted == []
                if prot_win["kCGWindowOwnerName"] == "1Password":
                    assert "protected" in det.lower()

        # 6. Mid-fallback TOCTOU swap & human pointer takeover still abort cleanly before clicking.
        mail_overlay = {
            "kCGWindowNumber": 8003,
            "kCGWindowOwnerPID": 903,
            "kCGWindowLayer": 0,
            "kCGWindowAlpha": 1.0,
            "kCGWindowOwnerName": "Mail",
            "kCGWindowName": "Inbox",
            "kCGWindowBounds": {"X": 0.0, "Y": 25.0, "Width": 1440.0, "Height": 875.0},
        }
        ax_res_box[0] = AXActivationResult(
            ok=False,
            reason_code="target_disabled",
            detail="blocked: disabled",
            ancestors_verified_safe=True,
        )
        _reset()
        lookup_hook[0] = lambda pid: windows_ref.insert(0, mail_overlay) if pid == 310 else None
        out_swap, _r, det_swap = await _click("g1-toctou-lookup")
        assert out_swap is _DispatchOutcome.BLOCKED and "target window changed" in det_swap.lower()
        assert warps == [] and posted == []

        _reset()
        warp_hook[0] = lambda _pt: windows_ref.insert(0, mail_overlay)
        out_wswap, _r, det_wswap = await _click("g1-toctou-warp")
        assert (
            out_wswap is _DispatchOutcome.BLOCKED and "target window changed" in det_wswap.lower()
        )
        assert not any(ev[0] in {"left_down", "left_up"} for ev in posted)

        _reset()
        lookup_hook[0] = lambda pid: cursor_px.__setitem__(0, (900, 700)) if pid == 310 else None
        out_tk, _r, det_tk = await _click("g1-takeover")
        assert out_tk is _DispatchOutcome.BLOCKED and "takeover" in det_tk.lower()
        assert warps == [] and posted == []


@pytest.mark.asyncio
async def test_macos_gate1_safe_modal_whitelist_dock_wait_and_dead_stubs(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """CoreServicesUIAgent safe-modal whitelist (layer=8 & dock_level), Dock readiness wait, and Wave 3A dead stub cleanup."""
    from mysky.audio.enhancer import (
        probe_local_audio_capabilities,
        public_local_audio_capabilities,
    )

    monkeypatch.delenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", raising=False)
    monkeypatch.setenv("MYSKY_SHELL_PID", "777")

    cursor_px = [(80, 400)]
    posted: list[tuple[str, tuple[float, float], int]] = []
    warps: list[tuple[float, float]] = []
    snapshot_calls = [0]

    chrome_fg = WindowInfo(
        title="New Tab - Google Chrome",
        app_name="Google Chrome",
        owner_name="Google Chrome",
        window_id="cgwin:500:7001",
        readable=True,
        bounds=(100, 60, 1200, 760),
        bundle_id="com.google.Chrome",
    )

    def _base_backdrops_and_chrome() -> list[dict[str, Any]]:
        return [
            {
                "kCGWindowNumber": 22313,
                "kCGWindowOwnerPID": 731,
                "kCGWindowLayer": 24,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "截屏",
                "kCGWindowName": "",
                "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 1440.0, "Height": 900.0},
            },
            {
                "kCGWindowNumber": 25,
                "kCGWindowOwnerPID": 736,
                "kCGWindowLayer": 21,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "通知中心",
                "kCGWindowName": "Notification Center",
                "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 1440.0, "Height": 900.0},
            },
            {
                "kCGWindowNumber": 9,
                "kCGWindowOwnerPID": 665,
                "kCGWindowLayer": 20,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "程序坞",
                "kCGWindowName": "Dock",
                "kCGWindowBounds": {"X": 0.0, "Y": 0.0, "Width": 1440.0, "Height": 900.0},
            },
            {
                "kCGWindowNumber": 7001,
                "kCGWindowOwnerPID": 500,
                "kCGWindowLayer": 0,
                "kCGWindowAlpha": 1.0,
                "kCGWindowOwnerName": "Google Chrome",
                "kCGWindowName": "New Tab - Google Chrome",
                "kCGWindowBounds": {"X": 100.0, "Y": 60.0, "Width": 1200.0, "Height": 760.0},
            },
        ]

    windows_ref = _base_backdrops_and_chrome()
    pid_apps: dict[int, tuple[str, str] | None] = {
        731: ("截屏", "com.apple.screencaptureui"),
        736: ("通知中心", "com.apple.notificationcenterui"),
        665: ("程序坞", "com.apple.dock"),
        500: ("Google Chrome", "com.google.Chrome"),
        600: ("CoreServicesUIAgent", "com.apple.coreservices.uiagent"),
        900: ("1Password", "com.1password.1password"),
        905: ("SecurityAgent", "com.apple.SecurityAgent"),
        555: ("UnknownModal", "com.example.modal"),
    }
    lookup_hook: list[Callable[[int], None] | None] = [None]

    def _lookup(pid: int) -> tuple[str, str] | None:
        if lookup_hook[0] is not None:
            lookup_hook[0](pid)
        return pid_apps.get(pid)

    def _copy_wins(_o: Any, _n: Any) -> list[dict[str, Any]]:
        snapshot_calls[0] += 1
        return list(windows_ref)

    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGNullWindowID=0,
        kCGCursorWindowLevelKey=19,
        kCGDockWindowLevelKey=7,
        CGWindowLevelForKey=lambda k: 2147483630 if k == 19 else (20 if k == 7 else 0),
        CGWindowListCopyWindowInfo=_copy_wins,
        kCGMouseButtonLeft=0,
        kCGMouseButtonRight=1,
        kCGMouseButtonCenter=2,
        kCGHIDEventTap=0,
        kCGEventMouseMoved="mouse_moved",
        kCGEventLeftMouseDown="left_down",
        kCGEventLeftMouseDragged="left_drag",
        kCGEventLeftMouseUp="left_up",
        kCGMouseEventClickState=1,
        CGEventCreateMouseEvent=lambda _s, typ, pt, b: (typ, pt, b),
        CGEventSetIntegerValueField=lambda _e, _f, _v: None,
        CGEventPost=lambda _tap, ev: posted.append(ev),
        CGWarpMouseCursorPosition=lambda pt: (
            warps.append(pt),
            cursor_px.__setitem__(0, (round(pt[0]), round(pt[1]))),
            0,
        )[2],
        CGAssociateMouseAndMouseCursorPosition=lambda _yes: 0,
    )

    inproc_seq: list[WindowInfo | None] = [None]
    inproc_calls = [0]
    sleeps: list[float] = []

    class _ModalDockRt(LocalDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.system = "darwin"

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1440, 900)

        def foreground_window(self) -> WindowInfo:
            return chrome_fg

        def pointer_position(self) -> tuple[int, int] | None:
            return cursor_px[0]

    rt = _ModalDockRt()
    assert not hasattr(rt, "_last_macos_foreground_mono")

    def _fake_inproc() -> WindowInfo | None:
        idx = inproc_calls[0]
        inproc_calls[0] += 1
        return inproc_seq[min(idx, len(inproc_seq) - 1)]

    monkeypatch.setattr(rt, "_macos_foreground_inprocess", _fake_inproc)
    monkeypatch.setattr(desktop_mod, "_macos_app_info_for_pid", _lookup)
    ax_res_box = [
        AXActivationResult(
            ok=False,
            reason_code="window_unverified",
            detail="blocked: macOS independent activation unavailable (target outside verified foreground window)",
        )
    ]
    monkeypatch.setattr(desktop_mod, "activate_macos_ax_at_point", lambda **_kw: ax_res_box[0])

    def _make_ctrl(safety: SafetySettings | None = None) -> tuple[MySkyController, _RunToken]:
        c = MySkyController(
            rt,
            AppSettings(
                safety=safety or SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40)
            ),
        )
        t = _RunToken(1, asyncio.get_running_loop(), guard=c.guard)
        c._active_token = t
        return c, t

    ctrl, tok = _make_ctrl()

    def _fake_sleep(duration_s: float, *, poll_s: float = 0.01) -> bool:
        _ = poll_s
        sleeps.append(duration_s)
        return not rt._is_dispatch_cancelled()

    monkeypatch.setattr(rt, "_sleep_dispatch_settle", _fake_sleep)

    modal_pt = NormCoord(500, 400)  # (720, 360)
    modal_end = NormCoord(560, 400)  # (806, 360)
    dock_pt = NormCoord(
        500, 965
    )  # (720, 868) — below Chrome (60..820), on fullscreen Dock backdrop
    chrome_pt = NormCoord(200, 200)  # (288, 180) — inside Chrome, outside modal (520..920)

    def _reset(
        wins: list[dict[str, Any]],
        *,
        c: MySkyController | None = None,
        fg_seq: list[WindowInfo | None] | None = None,
    ) -> None:
        windows_ref[:] = wins
        posted.clear()
        warps.clear()
        snapshot_calls[0] = 0
        lookup_hook[0] = None
        inproc_calls[0] = 0
        sleeps.clear()
        if fg_seq is not None:
            inproc_seq[:] = fg_seq
        cursor_px[0] = (80, 400)
        (c or ctrl).guard.record_dispatched_pointer((80, 400))

    async def _run(
        act: DesktopAction,
        aid: str,
        *,
        c: MySkyController | None = None,
        t: _RunToken | None = None,
    ) -> tuple[_DispatchOutcome, Any, str]:
        use_c, use_t = (c or ctrl), (t or tok)
        return await asyncio.to_thread(
            use_c._safe_dispatch_sync, act, aid, chrome_fg.title, use_t, expected_window=chrome_fg
        )

    def _modal_entry(wid: int, pid: int, layer: int, owner: str, title: str = "") -> dict[str, Any]:
        return {
            "kCGWindowNumber": wid,
            "kCGWindowOwnerPID": pid,
            "kCGWindowLayer": layer,
            "kCGWindowAlpha": 1.0,
            "kCGWindowOwnerName": owner,
            "kCGWindowName": title,
            "kCGWindowBounds": {"X": 520.0, "Y": 260.0, "Width": 400.0, "Height": 200.0},
        }

    with patch.dict(sys.modules, {"Quartz": fake_quartz}):
        # 1. CoreServicesUIAgent passes at both layer=8 and boundary layer==dock_level (20),
        #    NEVER triggers Dock readiness wait (0 _macos_foreground_inprocess calls, 0 sleeps),
        #    and catches TOCTOU modal dismissal (never clicking fullscreen Dock underneath!).
        for layer in (8, 20):
            modal = _modal_entry(6000 + layer, 600, layer, "CoreServicesUIAgent", "默认网页浏览器")
            wins = [*_base_backdrops_and_chrome()[:3], modal, _base_backdrops_and_chrome()[3]]
            for reason, ax_err in (
                ("window_unverified", 0),
                ("no_pressable_target", _K_AX_ERROR_NO_VALUE),
            ):
                ax_res_box[0] = AXActivationResult(
                    ok=False, reason_code=reason, detail=f"blocked: {reason}", ax_error=ax_err
                )
                _reset(wins, fg_seq=[WindowInfo(readable=False)])
                out, rec, det = await _run(
                    DesktopAction(kind=ActionKind.CLICK, target=modal_pt),
                    f"csua-ok-l{layer}-{reason}",
                )
                assert out is _DispatchOutcome.DISPATCHED and rec and rec.ok and det == ""
                assert any(ev[0] == "left_down" for ev in posted)
                assert inproc_calls[0] == 0 and sleeps == []

            # TOCTOU: modal disappears right after PID lookup -> blocked (never clicks Dock or Chrome!).
            ax_res_box[0] = AXActivationResult(
                ok=False, reason_code="window_unverified", detail="blocked: window_unverified"
            )
            for keep_chrome in (True, False):
                toctou_wins = wins if keep_chrome else [*_base_backdrops_and_chrome()[:3], modal]
                _reset(toctou_wins)
                lookup_hook[0] = lambda pid, _m=modal: (
                    windows_ref.remove(_m) if pid == 600 and _m in windows_ref else None
                )
                out_gone, _r, det_gone = await _run(
                    DesktopAction(kind=ActionKind.CLICK, target=modal_pt),
                    f"csua-gone-l{layer}-{int(keep_chrome)}",
                )
                assert out_gone is _DispatchOutcome.BLOCKED
                assert "target window changed" in det_gone.lower()
                assert warps == [] and posted == []

            # User manual protection (by title OR by bundle_id) still 100% blocks CoreServicesUIAgent!
            for label, prot_safety in (
                (
                    "title",
                    SafetySettings(
                        mode="autonomous",
                        takeover_mouse_threshold_px=40,
                        protected_titles=("coreservicesuiagent",),
                    ),
                ),
                (
                    "bundle",
                    SafetySettings(
                        mode="autonomous",
                        takeover_mouse_threshold_px=40,
                        protected_bundle_ids=("com.apple.coreservices.uiagent",),
                    ),
                ),
            ):
                p_ctrl, p_tok = _make_ctrl(prot_safety)
                _reset(wins, c=p_ctrl)
                out_p, _r, det_p = await _run(
                    DesktopAction(kind=ActionKind.CLICK, target=modal_pt),
                    f"csua-prot-{label}-l{layer}",
                    c=p_ctrl,
                    t=p_tok,
                )
                assert out_p is _DispatchOutcome.BLOCKED and "protected" in det_p.lower()
                assert warps == [] and posted == []

            # DRAG onto CoreServicesUIAgent stays blocked (allow_safe_modal=False)!
            _reset(wins)
            out_d, _r, _det_d = await _run(
                DesktopAction(kind=ActionKind.DRAG, target=modal_pt, end_target=modal_end),
                f"csua-drag-l{layer}",
            )
            assert out_d is _DispatchOutcome.BLOCKED and warps == [] and posted == []

        # Strict mode blocks CoreServicesUIAgent with 0 Quartz calls.
        monkeypatch.setenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", "1")
        modal_l8 = _modal_entry(6008, 600, 8, "CoreServicesUIAgent", "")
        _reset([*_base_backdrops_and_chrome()[:3], modal_l8, _base_backdrops_and_chrome()[3]])
        out_sc, _r, _d = await _run(
            DesktopAction(kind=ActionKind.CLICK, target=modal_pt), "csua-strict"
        )
        assert out_sc is _DispatchOutcome.BLOCKED and warps == [] and posted == []
        assert snapshot_calls[0] == 0
        monkeypatch.delenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", raising=False)

        # 2. Disallowed floating overlays (1Password layer=3, SecurityAgent layer=1000, unknown layer=8) -> 100% blocked, 0 Quartz moves.
        for label, bad_win, expect_prot in (
            ("1password-titled", _modal_entry(8101, 900, 3, "1Password", "Quick Access"), True),
            ("1password-opaque", _modal_entry(8102, 900, 3, "QuickHost", ""), True),
            ("securityagent", _modal_entry(8103, 905, 1000, "SecurityAgent", ""), False),
            ("unknown-l8", _modal_entry(8104, 555, 8, "UnknownModal", "Dialog"), False),
        ):
            wins = [*_base_backdrops_and_chrome()[:3], bad_win, _base_backdrops_and_chrome()[3]]
            _reset(wins)
            out_b, _r, det_b = await _run(
                DesktopAction(kind=ActionKind.CLICK, target=modal_pt), f"bad-modal-{label}"
            )
            assert out_b is _DispatchOutcome.BLOCKED and warps == [] and posted == []
            if expect_prot:
                assert "protected" in det_b.lower()

        # 3. Dock post-click hidden-app wake readiness wait:
        #    (a) already readable non-Dock -> 0 sleeps, 1 poll;
        #    (b) transient readable=False -> Dock -> woken app readable=True -> polls until ready;
        #    (c) cancel mid-wait -> exits immediately (<=1 sleep);
        #    (d) timeout cap when never readable -> exits cleanly without hanging;
        #    (e) non-Dock layer=0 click -> 0 polls, 0 sleeps.
        ready_notes = WindowInfo(
            title="Notes",
            app_name="Notes",
            owner_name="Notes",
            window_id="cgwin:410:77",
            readable=True,
            bundle_id="com.apple.Notes",
        )
        dock_fg = WindowInfo(
            title="Dock",
            app_name="Dock",
            owner_name="Dock",
            window_id="cgwin:665:9",
            readable=True,
            bundle_id="com.apple.dock",
        )
        unready_notes = WindowInfo(
            title="",
            app_name="Notes",
            owner_name="",
            window_id="",
            readable=False,
            bundle_id="com.apple.Notes",
        )

        # (a) Already readable -> 0 sleeps!
        _reset(_base_backdrops_and_chrome(), fg_seq=[ready_notes])
        out_da, rec_da, det_da = await _run(
            DesktopAction(kind=ActionKind.CLICK, target=dock_pt), "dock-ready-0ms"
        )
        assert out_da is _DispatchOutcome.DISPATCHED and rec_da and rec_da.ok and det_da == ""
        assert inproc_calls[0] == 1 and sleeps == []

        # (b) Transient unreadable + Dock -> waits until woken app readable=True.
        _reset(_base_backdrops_and_chrome(), fg_seq=[unready_notes, dock_fg, ready_notes])
        out_db, rec_db, det_db = await _run(
            DesktopAction(kind=ActionKind.CLICK, target=dock_pt), "dock-transient"
        )
        assert out_db is _DispatchOutcome.DISPATCHED and rec_db and rec_db.ok and det_db == ""
        assert inproc_calls[0] == 3 and len(sleeps) == 2

        # (c) Cancel mid-wait exits immediately without sleeping full budget.
        ctrl_c, tok_c = _make_ctrl()

        def _cancel_sleep(duration_s: float, *, poll_s: float = 0.01) -> bool:
            _ = poll_s
            sleeps.append(duration_s)
            tok_c.cancel()
            return False

        monkeypatch.setattr(rt, "_sleep_dispatch_settle", _cancel_sleep)
        _reset(_base_backdrops_and_chrome(), c=ctrl_c, fg_seq=[unready_notes])
        out_dc, rec_dc, _det_dc = await _run(
            DesktopAction(kind=ActionKind.CLICK, target=dock_pt),
            "dock-cancel",
            c=ctrl_c,
            t=tok_c,
        )
        assert out_dc is _DispatchOutcome.DISPATCHED and rec_dc and rec_dc.ok
        assert inproc_calls[0] == 1 and len(sleeps) == 1

        # (d) Never becomes readable -> bounded by _MACOS_DOCK_CLICK_FOCUS_TIMEOUT_S.
        monkeypatch.setattr(desktop_mod, "_MACOS_DOCK_CLICK_FOCUS_TIMEOUT_S", 0.05)
        monkeypatch.setattr(desktop_mod, "_MACOS_DOCK_CLICK_FOCUS_POLL_S", 0.015)
        monkeypatch.setattr(
            rt,
            "_sleep_dispatch_settle",
            LocalDesktopRuntime._sleep_dispatch_settle.__get__(rt, _ModalDockRt),
        )
        _reset(_base_backdrops_and_chrome(), fg_seq=[unready_notes])
        out_dd, rec_dd, det_dd = await _run(
            DesktopAction(kind=ActionKind.CLICK, target=dock_pt), "dock-cap"
        )
        assert out_dd is _DispatchOutcome.DISPATCHED and rec_dd and rec_dd.ok and det_dd == ""
        assert inproc_calls[0] >= 2

        # (e) Non-Dock layer=0 foreground click -> 0 Dock-wait polls, 0 sleeps.
        ax_res_box[0] = AXActivationResult(
            ok=False,
            reason_code="target_disabled",
            detail="blocked: disabled",
            ancestors_verified_safe=True,
        )
        monkeypatch.setattr(rt, "_sleep_dispatch_settle", _fake_sleep)
        _reset(_base_backdrops_and_chrome(), fg_seq=[unready_notes])
        out_nd, rec_nd, det_nd = await _run(
            DesktopAction(kind=ActionKind.CLICK, target=chrome_pt), "non-dock-zero-wait"
        )
        assert out_nd is _DispatchOutcome.DISPATCHED and rec_nd and rec_nd.ok and det_nd == ""
        assert inproc_calls[0] == 0 and sleeps == []

    # 4. Wave 3A dead stub cleanup: retired qwen3_torch_installed & cuda_available absent everywhere.
    raw_caps = probe_local_audio_capabilities()
    pub_caps = public_local_audio_capabilities()
    doc_rep = doctor_checks()
    for d in (raw_caps, pub_caps, doc_rep):
        assert "qwen3_torch_installed" not in d
        assert "cuda_available" not in d


@pytest.mark.asyncio
async def test_macos_rev2_security_ancestor_chain_pre_snapshot_api_disabled_and_modal_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rev 2 P0/P1-1/P1-2/P2-2/P2-3: full ancestor safety, AX-gap freeze, -25211/acklost blocks, pre-built click recheck, and modal drag/fullscreen walls."""
    monkeypatch.delenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", raising=False)
    monkeypatch.setenv("MYSKY_SHELL_PID", "777")

    cursor_px = [(80, 400)]
    posted: list[tuple[str, tuple[float, float], int]] = []
    warps: list[tuple[float, float]] = []
    target_pt = NormCoord(285, 650)  # (410, 584) on 1440x900
    drag_end = NormCoord(300, 670)

    apps: dict[str, tuple[int, int, int, str, str, str]] = {
        "safari": (7101, 310, 0, "Safari", "Example", "com.apple.Safari"),
        "other": (7102, 311, 0, "Mail", "Inbox", "com.apple.mail"),
        "sibling": (7103, 310, 0, "Safari", "Other", "com.apple.Safari"),
        "retitle": (7101, 310, 0, "Safari", "Other", "com.apple.Safari"),
        "reskin": (7101, 311, 0, "Mail", "Inbox", "com.apple.mail"),
        "back": (7112, 319, 20, "Dock", "Dock", "com.apple.dock"),
        "modal": (
            7113,
            320,
            20,
            "CoreServicesUIAgent",
            "Open dialog",
            "com.apple.coreservices.uiagent",
        ),
        "modal0": (
            7115,
            320,
            0,
            "CoreServicesUIAgent",
            "Open dialog",
            "com.apple.coreservices.uiagent",
        ),
        "modal_fs": (
            7116,
            320,
            1000,
            "CoreServicesUIAgent",
            "Open dialog",
            "com.apple.coreservices.uiagent",
        ),
    }

    def _win(key: str) -> dict[str, Any]:
        wid, pid, lay, owner, title, _bid = apps[key]
        bounds_xy = (
            (0.0, 0.0, 1440.0, 900.0)
            if key in {"back", "modal_fs"}
            else (0.0, 25.0, 1440.0, 875.0)
            if lay == 0
            else (300.0, 490.0, 260.0, 170.0)
        )
        return {
            "kCGWindowNumber": wid,
            "kCGWindowOwnerPID": pid,
            "kCGWindowLayer": lay,
            "kCGWindowAlpha": 1.0,
            "kCGWindowOwnerName": owner,
            "kCGWindowName": title,
            "kCGWindowBounds": {
                "X": bounds_xy[0],
                "Y": bounds_xy[1],
                "Width": bounds_xy[2],
                "Height": bounds_xy[3],
            },
        }

    safari_fg = WindowInfo(
        title="Example",
        app_name="Safari",
        owner_name="Safari",
        window_id="cgwin:310:7101",
        readable=True,
        bounds=(0, 25, 1440, 875),
        bundle_id="com.apple.Safari",
    )
    windows_ref: list[dict[str, Any]] = [_win("safari")]
    create_down_hook: list[Callable[[], None] | None] = [None]

    def _create_ev(_s: Any, typ: Any, pt: Any, btn: Any) -> tuple[Any, Any, Any]:
        if typ == "left_down" and create_down_hook[0] is not None:
            create_down_hook[0]()
        return (typ, pt, btn)

    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGNullWindowID=0,
        kCGCursorWindowLevelKey=19,
        kCGDockWindowLevelKey=7,
        CGWindowLevelForKey=lambda k: 2147483630 if k == 19 else (20 if k == 7 else 0),
        CGWindowListCopyWindowInfo=lambda _o, _n: list(windows_ref),
        kCGMouseButtonLeft=0,
        kCGMouseButtonRight=1,
        kCGMouseButtonCenter=2,
        kCGHIDEventTap=0,
        kCGEventMouseMoved="mouse_moved",
        kCGEventLeftMouseDown="left_down",
        kCGEventLeftMouseDragged="left_drag",
        kCGEventLeftMouseUp="left_up",
        kCGMouseEventClickState=1,
        CGEventCreateMouseEvent=_create_ev,
        CGEventSetIntegerValueField=lambda _e, _f, _v: None,
        CGEventPost=lambda _tap, ev: posted.append(ev),
        CGWarpMouseCursorPosition=lambda pt: (
            warps.append(pt),
            cursor_px.__setitem__(0, (round(pt[0]), round(pt[1]))),
            0,
        )[2],
        CGAssociateMouseAndMouseCursorPosition=lambda _yes: 0,
    )

    class _Rev2Rt(LocalDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.system = "darwin"

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1440, 900)

        def foreground_window(self) -> WindowInfo:
            return safari_fg

        def pointer_position(self) -> tuple[int, int] | None:
            return cursor_px[0]

    def _lookup(pid: int) -> tuple[str, str] | None:
        return next(((v[3], v[5]) for v in apps.values() if v[1] == pid and v[5]), None)

    provider_box: list[_FakeAXActionProvider] = []
    ax_return_hook: list[Callable[[], None] | None] = [None]
    ax_stub_box: list[AXActivationResult | None] = [None]

    def _run_ax(**kw: Any) -> AXActivationResult:
        if ax_stub_box[0] is not None:
            res = ax_stub_box[0]
        else:
            res = activate_ax_at_point_from_provider(provider_box[0], **kw)
        if ax_return_hook[0] is not None:
            ax_return_hook[0]()
        return res

    monkeypatch.setattr(desktop_mod, "_macos_app_info_for_pid", _lookup)
    monkeypatch.setattr(desktop_mod, "activate_macos_ax_at_point", _run_ax)

    rt = _Rev2Rt()
    base_safety = SafetySettings()
    safety = SafetySettings(
        mode="autonomous",
        takeover_mouse_threshold_px=40,
        protected_titles=(*base_safety.protected_titles, "privatenote"),
    )
    ctrl = MySkyController(rt, AppSettings(safety=safety))
    tok = _RunToken(1, asyncio.get_running_loop(), guard=ctrl.guard)
    ctrl._active_token = tok

    def _build_tree(case: str) -> _FakeAXActionProvider:
        _clear_enhanced_ui_cache()
        win = _make_chrome_window(7101, "Example")

        def _node(role: str, parent: _ActionNode | None, **kw: Any) -> _ActionNode:
            rect = kw.pop("rect", (365.0, 548.0, 90.0, 70.0))
            return _ActionNode(
                role=role, parent=parent, window=win, window_id=7101, frame=rect, **kw
            )

        web = _node("AXWebArea", win, rect=(0.0, 100.0, 1440.0, 800.0))
        hit_err = _K_AX_ERROR_SUCCESS
        hit_node: _ActionNode | None
        if case == "neon_popover_webarea":
            pop = _node("AXPopover", win, title="1Password")
            pop_web = _node("AXWebArea", pop)
            hit_node = _node("AXStaticText", pop_web, rect=(400.0, 572.0, 26.0, 24.0))
        elif case == "neon_secure_disabled_child":
            sec = _node("AXSecureTextField", web)
            hit_node = _node("AXButton", sec, enabled=False, actions=("AXPress",))
        elif case == "astra_secure_subrole_disabled":
            sec = _node("AXTextField", web, subrole="AXSecureTextField")
            hit_node = _node("AXButton", sec, enabled=False, actions=("AXPress",))
        elif case == "neon_secure_deep_child":
            cur = _node("AXSecureTextField", web)
            for _ in range(9):
                cur = _node("AXGroup", cur)
            hit_node = _node("AXStaticText", cur, rect=(400.0, 572.0, 26.0, 24.0))
        elif case == "neon_keychain_dialog_disabled_group":
            dlg = _node("AXDialog", win, title="Keychain Access")
            grp = _node("AXGroup", dlg, enabled=False)
            hit_node = _node("AXButton", grp, enabled=True, actions=("AXPress",))
        elif case == "astra_secure_disabled_group":
            sec = _node("AXTextField", web, subrole="AXSecureTextField")
            grp = _node("AXGroup", sec, enabled=False)
            hit_node = _node("AXButton", grp, enabled=True, actions=("AXPress",))
        elif case == "astra_sheet_disabled":
            sheet = _node("AXSheet", web, title="PrivateNote")
            hit_node = _node("AXButton", sheet, enabled=False, actions=("AXPress",))
        elif case == "plain_disabled":
            hit_node = _node("AXButton", web, enabled=False, actions=("AXPress",))
        elif case == "plain_no_pressable":
            hit_node = _node("AXStaticText", web, rect=(400.0, 572.0, 26.0, 24.0))
        elif case == "plain_press_unsupported":
            hit_node = _node(
                "AXButton",
                web,
                enabled=True,
                actions=("AXPress",),
                press_error=_K_AX_ERROR_ACTION_UNSUPPORTED,
            )
        elif case == "plain_ack_lost":
            hit_node = _node(
                "AXButton",
                web,
                enabled=True,
                actions=("AXPress",),
                press_error=_K_AX_ERROR_CANNOT_COMPLETE,
            )
        elif case == "api_disabled_query":
            hit_err = _K_AX_ERROR_API_DISABLED
            hit_node = None
        elif case == "api_disabled_press":
            hit_node = _node(
                "AXButton",
                web,
                enabled=True,
                actions=("AXPress",),
                press_error=_K_AX_ERROR_API_DISABLED,
            )
        else:
            raise AssertionError(case)

        return _FakeAXActionProvider(
            hit_resolver=lambda _x, _y: (hit_err, hit_node),
            app_title="Safari",
            focused_win=win,
            accept_enhanced_ui=False,
        )

    def _reset(wins: list[dict[str, Any]] | None = None) -> None:
        windows_ref[:] = [_win("safari")] if wins is None else wins
        posted.clear()
        warps.clear()
        ax_return_hook[0] = None
        ax_stub_box[0] = None
        create_down_hook[0] = None
        cursor_px[0] = (80, 400)
        ctrl.guard.record_dispatched_pointer((80, 400))

    async def _dispatch(act: DesktopAction, aid: str) -> tuple[_DispatchOutcome, Any, str]:
        return await asyncio.to_thread(
            ctrl._safe_dispatch_sync, act, aid, safari_fg.title, tok, expected_window=safari_fg
        )

    click_act = DesktopAction(kind=ActionKind.CLICK, target=target_pt)
    drag_act = DesktopAction(kind=ActionKind.DRAG, target=target_pt, end_target=drag_end)

    with patch.dict(sys.modules, {"Quartz": fake_quartz}):
        # 1. P0: All 4 Neon bypass trees + 3 Astra bypass trees -> 0 physical clicks, 0 warps!
        for case, expected_reason in (
            ("neon_popover_webarea", "protected_window"),
            ("neon_secure_disabled_child", "secure_field"),
            ("astra_secure_subrole_disabled", "secure_field"),
            ("neon_secure_deep_child", "secure_field"),
            ("neon_keychain_dialog_disabled_group", "protected_window"),
            ("astra_secure_disabled_group", "secure_field"),
            ("astra_sheet_disabled", "protected_window"),
        ):
            _reset()
            provider_box[:] = [_build_tree(case)]
            direct = activate_ax_at_point_from_provider(
                provider_box[0],
                pid=310,
                x_pt=410.0,
                y_pt=584.0,
                screen_bounds=(0, 0, 1440, 900),
                expected_window_id=7101,
                expected_window_title="Example",
                is_protected_title=ctrl.guard.is_protected_window,
            )
            assert direct.reason_code == expected_reason and direct.ancestors_verified_safe is False
            assert provider_box[0].live_handles == {}

            out, _rec, _det = await _dispatch(click_act, f"p0-{case}")
            assert out is _DispatchOutcome.BLOCKED and warps == [] and posted == []

        # 2. Positive controls: verified safe foreground trees pass 3/3 via physical fallback.
        for case in ("plain_disabled", "plain_no_pressable", "plain_press_unsupported"):
            _reset()
            provider_box[:] = [_build_tree(case)]
            out, rec, det = await _dispatch(click_act, f"pos-{case}")
            assert out is _DispatchOutcome.DISPATCHED and rec and rec.ok and det == ""
            assert any(ev[0] == "left_down" for ev in posted)

        # 3. P1-2: -25211 (query & press) -> permission_denied (0 clicks); -25204 ack-lost -> 0 PhysicalDown!
        for case in ("api_disabled_query", "api_disabled_press", "plain_ack_lost"):
            _reset()
            provider_box[:] = [_build_tree(case)]
            out, _rec, _det = await _dispatch(click_act, f"p12-{case}")
            assert out is _DispatchOutcome.BLOCKED and warps == [] and posted == []

        # 4. P1-1: AX-return window swap (other/sibling/retitle/reskin/modal) & mixed-gap (modal -> Dock) -> 0 warps, 0 down!
        for swap_key in ("other", "sibling", "retitle", "reskin", "modal"):
            _reset()
            provider_box[:] = [_build_tree("plain_disabled")]
            ax_return_hook[0] = lambda k=swap_key: windows_ref.__setitem__(
                slice(None), [_win(k)] + ([] if k in {"retitle", "reskin"} else [_win("safari")])
            )
            out, _rec, det = await _dispatch(click_act, f"p11-axret-{swap_key}")
            assert out is _DispatchOutcome.BLOCKED and "target window changed" in det.lower()
            assert warps == [] and posted == []

        _reset(wins=[_win("back"), _win("modal"), _win("safari")])
        ax_stub_box[0] = AXActivationResult(
            ok=False, reason_code="window_unverified", detail="blocked: outside"
        )
        ax_return_hook[0] = lambda: windows_ref.__setitem__(slice(None), [_win("back")])
        out_mix, _rec, det_mix = await _dispatch(click_act, "p11-mixed-gap")
        assert out_mix is _DispatchOutcome.BLOCKED and "target window changed" in det_mix.lower()
        assert warps == [] and posted == []

        # 5. P2-2: Window swap injected during CGEventCreateMouseEvent(down) -> caught BEFORE CGEventPost(down)!
        _reset()
        provider_box[:] = [_build_tree("plain_disabled")]
        create_down_hook[0] = lambda: windows_ref.insert(0, _win("other"))
        out_cd, _rec, det_cd = await _dispatch(click_act, "p22-create-down-swap")
        assert out_cd is _DispatchOutcome.BLOCKED and "target window changed" in det_cd.lower()
        assert not any(ev[0] == "left_down" for ev in posted)

        # 6. P2-3: CoreServicesUIAgent layer=0 DRAG blocked & fullscreen CoreServicesUIAgent CLICK blocked!
        _reset(wins=[_win("modal0"), _win("safari")])
        out_dm0, _rec, _det = await _dispatch(drag_act, "p23-drag-modal0")
        assert out_dm0 is _DispatchOutcome.BLOCKED and warps == [] and posted == []

        _reset(wins=[_win("modal_fs"), _win("safari")])
        ax_stub_box[0] = AXActivationResult(
            ok=False, reason_code="window_unverified", detail="blocked: outside"
        )
        out_fs, _rec, _det = await _dispatch(click_act, "p23-click-modal-fullscreen")
        assert out_fs is _DispatchOutcome.BLOCKED and warps == [] and posted == []


def test_macos_rev2_p2_dock_wait_real_subprocess_budget_and_cancel(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Any,
) -> None:
    """Rev 2 P2-1: real subprocess Popen honors remaining Dock wait budget (<=250ms) and kills on cancel (<100ms)."""
    if sys.platform == "win32":
        pytest.skip("POSIX executable shebang script required")
    import threading
    import time

    slow_cli = tmp_path / "slow_lsappinfo.py"
    slow_cli.write_text(f"#!{sys.executable}\nimport time\ntime.sleep(2.0)\n", encoding="utf-8")
    slow_cli.chmod(0o755)

    fake_quartz = SimpleNamespace(CGWindowListCopyWindowInfo=lambda *_a: [])
    rt = LocalDesktopRuntime()
    rt.system = "darwin"

    with (
        patch.dict(sys.modules, {"Quartz": fake_quartz}),
        patch.object(desktop_mod, "_LSAPPINFO_PATH", str(slow_cli)),
        patch.object(desktop_mod, "_use_macos_lsappinfo_frontmost", lambda: True),
        patch.object(desktop_mod, "_lsappinfo_available", lambda: True),
    ):
        # 1. Slow lsappinfo without cancel is strictly bounded by the 250ms Dock budget (never 2000ms).
        t0 = time.monotonic()
        with rt.pin_action_prep({"_is_cancelled": lambda: False}):
            rt._macos_wait_after_dock_click()
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert 200.0 <= elapsed_ms <= 450.0, elapsed_ms

        # 2. Cancel at 40ms kills the slow child subprocess via Popen poll and exits rapidly.
        stop = threading.Event()
        fired_at: list[float] = []

        def _fire() -> None:
            fired_at.append(time.monotonic())
            stop.set()

        tm = threading.Timer(0.04, _fire)
        t1 = time.monotonic()
        tm.start()
        try:
            with rt.pin_action_prep({"_is_cancelled": stop.is_set}):
                rt._macos_wait_after_dock_click()
        finally:
            end = time.monotonic()
            tm.cancel()
            tm.join()
        assert fired_at, "cancel timer did not fire"
        after_cancel_ms = (end - fired_at[0]) * 1000.0
        total_ms = (end - t1) * 1000.0
        assert after_cancel_ms < 120.0, (total_ms, after_cancel_ms)
        assert total_ms < 180.0, (total_ms, after_cancel_ms)


@pytest.mark.asyncio
async def test_macos_rev3_same_pid_second_window_security_and_hit_window_id_lock(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rev 3 P0 & P2: same-PID second-window secure/sheet blocks, hit_window_id lock, safe second-window parity, and Dock single-channel deadline cleanup."""
    import inspect

    monkeypatch.delenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", raising=False)
    monkeypatch.setenv("MYSKY_SHELL_PID", "777")

    # P2: _macos_foreground_inprocess and _macos_frontmost_info_via_lsappinfo drop timeout_s.
    assert (
        "timeout_s"
        not in inspect.signature(LocalDesktopRuntime._macos_foreground_inprocess).parameters
    )
    assert (
        "timeout_s"
        not in inspect.signature(desktop_mod._macos_frontmost_info_via_lsappinfo).parameters
    )

    cursor_px = [(80, 400)]
    posted: list[tuple[str, tuple[float, float], int]] = []
    warps: list[tuple[float, float]] = []
    target_pt = NormCoord(285, 650)  # (410, 584) -> falls inside left-side second window (0..730)

    def _cg_win(
        wid: int, pid: int, owner: str, title: str, bounds_xy: tuple[float, float, float, float]
    ) -> dict[str, Any]:
        return {
            "kCGWindowNumber": wid,
            "kCGWindowOwnerPID": pid,
            "kCGWindowLayer": 0,
            "kCGWindowAlpha": 1.0,
            "kCGWindowOwnerName": owner,
            "kCGWindowName": title,
            "kCGWindowBounds": {
                "X": bounds_xy[0],
                "Y": bounds_xy[1],
                "Width": bounds_xy[2],
                "Height": bounds_xy[3],
            },
        }

    front_cg = _cg_win(7101, 310, "Safari", "Front", (740.0, 25.0, 700.0, 875.0))
    second_cg = _cg_win(7103, 310, "Safari", "Other", (0.0, 25.0, 730.0, 875.0))
    mail_cg = _cg_win(7102, 311, "Mail", "Inbox", (0.0, 25.0, 730.0, 875.0))
    windows_ref: list[dict[str, Any]] = [second_cg, front_cg]

    safari_fg = WindowInfo(
        title="Front",
        app_name="Safari",
        owner_name="Safari",
        window_id="cgwin:310:7101",
        readable=True,
        bounds=(740, 25, 700, 875),
        bundle_id="com.apple.Safari",
    )

    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGNullWindowID=0,
        kCGCursorWindowLevelKey=19,
        kCGDockWindowLevelKey=7,
        CGWindowLevelForKey=lambda k: 2147483630 if k == 19 else (20 if k == 7 else 0),
        CGWindowListCopyWindowInfo=lambda _o, _n: list(windows_ref),
        kCGMouseButtonLeft=0,
        kCGMouseButtonRight=1,
        kCGMouseButtonCenter=2,
        kCGHIDEventTap=0,
        kCGEventMouseMoved="mouse_moved",
        kCGEventLeftMouseDown="left_down",
        kCGEventLeftMouseUp="left_up",
        kCGMouseEventClickState=1,
        CGEventCreateMouseEvent=lambda _s, typ, pt, btn: (typ, pt, btn),
        CGEventSetIntegerValueField=lambda _e, _f, _v: None,
        CGEventPost=lambda _tap, ev: posted.append(ev),
        CGWarpMouseCursorPosition=lambda pt: (
            warps.append(pt),
            cursor_px.__setitem__(0, (round(pt[0]), round(pt[1]))),
            0,
        )[2],
        CGAssociateMouseAndMouseCursorPosition=lambda _yes: 0,
    )

    class _Rev3Rt(LocalDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.system = "darwin"

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1440, 900)

        def foreground_window(self) -> WindowInfo:
            return safari_fg

        def pointer_position(self) -> tuple[int, int] | None:
            return cursor_px[0]

    pid_map = {310: ("Safari", "com.apple.Safari"), 311: ("Mail", "com.apple.mail")}
    provider_box: list[_FakeAXActionProvider] = []
    ax_stub_box: list[AXActivationResult | None] = [None]

    def _run_ax(**kw: Any) -> AXActivationResult:
        if ax_stub_box[0] is not None:
            return ax_stub_box[0]
        return activate_ax_at_point_from_provider(provider_box[0], **kw)

    monkeypatch.setattr(desktop_mod, "_macos_app_info_for_pid", lambda pid: pid_map.get(pid))
    monkeypatch.setattr(desktop_mod, "activate_macos_ax_at_point", _run_ax)

    rt = _Rev3Rt()
    base_safety = SafetySettings()
    safety = SafetySettings(
        mode="supervised",
        takeover_mouse_threshold_px=40,
        protected_titles=(*base_safety.protected_titles, "PrivateNote"),
    )
    ctrl = MySkyController(rt, AppSettings(safety=safety))
    tok = _RunToken(1, asyncio.get_running_loop(), guard=ctrl.guard)
    ctrl._active_token = tok

    def _build_second_tree(
        case: str, *, second_wid: int = 7103
    ) -> tuple[_FakeAXActionProvider, _ActionNode]:
        _clear_enhanced_ui_cache()
        front = _make_chrome_window(7101, "Front")
        front.frame = (740.0, 25.0, 700.0, 875.0)
        sec_win = _make_chrome_window(second_wid, "Other")
        sec_win.frame = (0.0, 25.0, 730.0, 875.0)

        def _elem(role: str, parent: _ActionNode | None, **kw: Any) -> _ActionNode:
            return _ActionNode(
                role=role,
                window=sec_win,
                window_id=second_wid,
                parent=parent,
                frame=(390.0, 560.0, 45.0, 46.0),
                **kw,
            )

        web = _elem("AXWebArea", sec_win)
        sec_sub = _elem("AXTextField", web, subrole="AXSecureTextField")
        sec_role = _elem("AXSecureTextField", web)
        sheet = _elem("AXSheet", web, title="PrivateNote")
        popover = _elem("AXPopover", web, title="1Password")

        if case == "second_secure_subrole":
            hit = sec_sub
        elif case == "second_secure_role":
            hit = sec_role
        elif case == "second_secure_descendant":
            hit = _elem("AXButton", sec_sub, enabled=False, actions=("AXPress",))
        elif case == "second_sheet":
            hit = _elem("AXButton", sheet, enabled=False)
        elif case == "second_popover":
            hit = _elem("AXButton", popover, enabled=False)
        elif case == "second_cycle":
            hit = _elem("AXButton", web, enabled=False)
            web.parent = hit
        elif case == "second_truncated":
            hit = _elem("AXButton", None, enabled=False)
        elif case == "second_parent_timeout":
            hit = _elem("AXButton", web, enabled=False, parent_error=_K_AX_ERROR_CANNOT_COMPLETE)
        elif case == "second_missing_role":
            hit = _elem("AXButton", _elem("", web), enabled=False)
        elif case == "second_ordinary":
            hit = _elem("AXButton", web, enabled=False)
        elif case == "second_window":
            hit = sec_win
        elif case == "second_web":
            hit = web
        else:
            raise AssertionError(case)

        prov = _FakeAXActionProvider(
            hit_resolver=lambda _x, _y: (_K_AX_ERROR_SUCCESS, hit),
            app_title="Safari",
            focused_win=front,
            accept_enhanced_ui=False,
        )
        return prov, hit

    def _reset(wins: list[dict[str, Any]] | None = None) -> None:
        windows_ref[:] = [second_cg, front_cg] if wins is None else wins
        posted.clear()
        warps.clear()
        ax_stub_box[0] = None
        cursor_px[0] = (80, 400)
        ctrl.guard.record_dispatched_pointer((80, 400))

    async def _dispatch(aid: str) -> tuple[_DispatchOutcome, Any, str]:
        return await asyncio.to_thread(
            ctrl._safe_dispatch_sync,
            DesktopAction(kind=ActionKind.CLICK, target=target_pt),
            aid,
            safari_fg.title,
            tok,
            expected_window=safari_fg,
        )

    with patch.dict(sys.modules, {"Quartz": fake_quartz}):
        # 1. Protected/secure/malformed targets in same-PID second window: 0 warps, 0 clicks, 0 leaks!
        for case, expected_reason in (
            ("second_secure_subrole", "secure_field"),
            ("second_secure_role", "secure_field"),
            ("second_secure_descendant", "secure_field"),
            ("second_sheet", "protected_window"),
            ("second_popover", "protected_window"),
            ("second_cycle", "protected_window"),
            ("second_truncated", "protected_window"),
            ("second_parent_timeout", "protected_window"),
            ("second_missing_role", "protected_window"),
        ):
            _reset()
            prov, hit = _build_second_tree(case)
            direct = activate_ax_at_point_from_provider(
                prov,
                pid=310,
                x_pt=410.0,
                y_pt=584.0,
                screen_bounds=(0, 0, 1440, 900),
                expected_window_id=7101,
                expected_window_title="Front",
                is_protected_title=ctrl.guard.is_protected_window,
            )
            assert direct.ok is False and direct.reason_code == expected_reason
            assert prov.live_handles == {}
            assert any(nid == id(hit) and attr == "AXRole" for nid, attr in prov.attr_reads)

            prov2, _hit2 = _build_second_tree(case)
            provider_box[:] = [prov2]
            out, _rec, _det = await _dispatch(f"rev3-block-{case}")
            assert out is _DispatchOutcome.BLOCKED and warps == [] and posted == []
            assert prov2.live_handles == {}

        # 2. Safe same-PID second windows succeed in non-strict and block in strict mode.
        for case in ("second_ordinary", "second_window", "second_web"):
            _reset()
            prov, hit = _build_second_tree(case)
            direct = activate_ax_at_point_from_provider(
                prov,
                pid=310,
                x_pt=410.0,
                y_pt=584.0,
                screen_bounds=(0, 0, 1440, 900),
                expected_window_id=7101,
                expected_window_title="Front",
                is_protected_title=ctrl.guard.is_protected_window,
            )
            assert direct.ok is False and direct.reason_code == "window_unverified"
            assert direct.hit_window_id == 7103
            assert prov.live_handles == {}
            assert any(nid == id(hit) and attr == "AXRole" for nid, attr in prov.attr_reads)

            prov_ns, _ = _build_second_tree(case)
            provider_box[:] = [prov_ns]
            out_ns, rec_ns, det_ns = await _dispatch(f"rev3-ok-{case}")
            assert out_ns is _DispatchOutcome.DISPATCHED and rec_ns and rec_ns.ok and det_ns == ""
            assert any(ev[0] == "left_down" for ev in posted) and prov_ns.live_handles == {}

            _reset()
            prov_st, _ = _build_second_tree(case)
            provider_box[:] = [prov_st]
            monkeypatch.setenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", "1")
            out_st, _rec_st, _det_st = await _dispatch(f"rev3-strict-{case}")
            monkeypatch.delenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", raising=False)
            assert out_st is _DispatchOutcome.BLOCKED and warps == [] and posted == []
            assert prov_st.live_handles == {}

        # 3. Same-PID hit_window_id != bound target.window_id -> blocked (0 warps/clicks).
        _reset(wins=[second_cg, front_cg])  # Quartz binds WID 7103 (pid=310)
        prov_aba, _ = _build_second_tree("second_ordinary", second_wid=7104)  # AX saw WID 7104
        provider_box[:] = [prov_aba]
        out_aba, _rec_aba, det_aba = await _dispatch("rev3-aba-wid-mismatch")
        assert out_aba is _DispatchOutcome.BLOCKED and "target window changed" in det_aba.lower()
        assert warps == [] and posted == [] and prov_aba.live_handles == {}

        # 4. Different-PID cross-window (Mail pid=311 WID 7102) stays unaffected when AX sees Safari WID 7103.
        _reset(wins=[mail_cg, front_cg])
        prov_other, _ = _build_second_tree("second_ordinary", second_wid=7103)
        provider_box[:] = [prov_other]
        out_other, rec_other, det_other = await _dispatch("rev3-other-pid-ok")
        assert (
            out_other is _DispatchOutcome.DISPATCHED
            and rec_other
            and rec_other.ok
            and det_other == ""
        )
        assert any(ev[0] == "left_down" for ev in posted) and prov_other.live_handles == {}


@pytest.mark.asyncio
async def test_macos_rev4_same_pid_second_window_fail_closed_whitelist_and_wid_conflicts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Rev 4 P0/P2: same-PID layer-0 whitelist blocks 7 unverified AX paths & 4 WID conflicts."""
    monkeypatch.delenv("MYSKY_MACOS_STRICT_INDEPENDENT_CURSOR", raising=False)
    monkeypatch.setenv("MYSKY_SHELL_PID", "777")

    cursor_px = [(80, 400)]
    posted: list[tuple[str, tuple[float, float], int]] = []
    warps: list[tuple[float, float]] = []
    target_pt = NormCoord(285, 650)  # (410, 584)

    def _cg_win(
        wid: int,
        pid: int,
        layer: int,
        owner: str,
        title: str,
        bounds_xy: tuple[float, float, float, float],
    ) -> dict[str, Any]:
        return {
            "kCGWindowNumber": wid,
            "kCGWindowOwnerPID": pid,
            "kCGWindowLayer": layer,
            "kCGWindowAlpha": 1.0,
            "kCGWindowOwnerName": owner,
            "kCGWindowName": title,
            "kCGWindowBounds": {
                "X": bounds_xy[0],
                "Y": bounds_xy[1],
                "Width": bounds_xy[2],
                "Height": bounds_xy[3],
            },
        }

    front_cg = _cg_win(7101, 310, 0, "Safari", "Front", (740.0, 25.0, 700.0, 875.0))
    second_cg = _cg_win(7103, 310, 0, "Safari", "Other", (0.0, 25.0, 730.0, 875.0))
    mail_cg = _cg_win(7102, 311, 0, "Mail", "Inbox", (0.0, 25.0, 730.0, 875.0))
    dock_cg = _cg_win(7111, 319, 20, "Dock", "Dock", (300.0, 490.0, 260.0, 170.0))
    windows_ref: list[dict[str, Any]] = [second_cg, front_cg]

    safari_fg = WindowInfo(
        title="Front",
        app_name="Safari",
        owner_name="Safari",
        window_id="cgwin:310:7101",
        readable=True,
        bounds=(740, 25, 700, 875),
        bundle_id="com.apple.Safari",
    )

    fake_quartz = SimpleNamespace(
        kCGWindowListOptionOnScreenOnly=1,
        kCGNullWindowID=0,
        kCGCursorWindowLevelKey=19,
        kCGDockWindowLevelKey=7,
        CGWindowLevelForKey=lambda k: 2147483630 if k == 19 else (20 if k == 7 else 0),
        CGWindowListCopyWindowInfo=lambda _o, _n: list(windows_ref),
        kCGMouseButtonLeft=0,
        kCGMouseButtonRight=1,
        kCGMouseButtonCenter=2,
        kCGHIDEventTap=0,
        kCGEventMouseMoved="mouse_moved",
        kCGEventLeftMouseDown="left_down",
        kCGEventLeftMouseUp="left_up",
        kCGMouseEventClickState=1,
        CGEventCreateMouseEvent=lambda _s, typ, pt, btn: (typ, pt, btn),
        CGEventSetIntegerValueField=lambda _e, _f, _v: None,
        CGEventPost=lambda _tap, ev: posted.append(ev),
        CGWarpMouseCursorPosition=lambda pt: (
            warps.append(pt),
            cursor_px.__setitem__(0, (round(pt[0]), round(pt[1]))),
            0,
        )[2],
        CGAssociateMouseAndMouseCursorPosition=lambda _yes: 0,
    )

    class _Rev4Rt(LocalDesktopRuntime):
        def __init__(self) -> None:
            super().__init__()
            self.system = "darwin"

        def screen_bounds(self) -> tuple[int, int, int, int]:
            return (0, 0, 1440, 900)

        def foreground_window(self) -> WindowInfo:
            return safari_fg

        def pointer_position(self) -> tuple[int, int] | None:
            return cursor_px[0]

        def _macos_foreground_inprocess(self) -> WindowInfo | None:
            return safari_fg

    pid_map = {
        310: ("Safari", "com.apple.Safari"),
        311: ("Mail", "com.apple.mail"),
        319: ("Dock", "com.apple.dock"),
    }
    provider_box: list[_FakeAXActionProvider] = []
    monkeypatch.setattr(desktop_mod, "_macos_app_info_for_pid", lambda pid: pid_map.get(pid))
    monkeypatch.setattr(
        desktop_mod,
        "activate_macos_ax_at_point",
        lambda **kw: activate_ax_at_point_from_provider(provider_box[0], **kw),
    )

    rt = _Rev4Rt()
    ctrl = MySkyController(
        rt,
        AppSettings(safety=SafetySettings(mode="autonomous", takeover_mouse_threshold_px=40)),
    )
    tok = _RunToken(1, asyncio.get_running_loop(), guard=ctrl.guard)
    ctrl._active_token = tok

    def _make_prov(case: str) -> _FakeAXActionProvider:
        _clear_enhanced_ui_cache()
        front = _make_chrome_window(7101, "Front")
        front.frame = (740.0, 25.0, 700.0, 875.0)
        other = _make_chrome_window(7103, "Other")
        other.frame = (0.0, 25.0, 730.0, 875.0)

        def _elem(role: str, parent: _ActionNode | None, **kw: Any) -> _ActionNode:
            return _ActionNode(
                role=role,
                window=other,
                window_id=7103,
                parent=parent,
                frame=(390.0, 560.0, 45.0, 46.0),
                **kw,
            )

        web = _elem("AXWebArea", other)
        hit: _ActionNode | None = _elem("AXButton", web, enabled=False)
        hit_err = _K_AX_ERROR_SUCCESS
        supports_wid = True
        app_none = False

        if case == "err_timeout":
            hit_err, hit = _K_AX_ERROR_CANNOT_COMPLETE, None
        elif case == "err_no_value":
            hit_err, hit = _K_AX_ERROR_NO_VALUE, None
        elif case == "err_failure":
            hit_err, hit = _K_AX_ERROR_FAILURE, None
        elif case == "no_wid_api":
            supports_wid = False
        elif case == "app_unavailable":
            app_none = True
        elif case == "no_ids_root":
            hit = _ActionNode(role="AXApplication", title="Safari")
        elif case == "no_ids":
            assert hit is not None
            hit.window_id = web.window_id = other.window_id = None
        elif case == "hit_conflict":
            assert hit is not None
            hit.window_id = 7104
        elif case == "owner_conflict":
            other.window_id = 7104
        elif case == "front_id":
            assert hit is not None
            hit.window_id = 7101
        elif case == "root_conflict":
            web.parent = _make_chrome_window(7104, "Third")
        elif case == "normal":
            pass
        elif case == "parent_only":
            assert hit is not None
            hit.window_id = None
            hit.window = None
        elif case == "owner_only":
            assert hit is not None
            hit.window_id = None
        elif case == "hit_only":
            other.window_id = None
        elif case == "window":
            hit = other
        elif case == "web":
            hit = web
        elif case == "application":
            assert hit is not None
            hit.parent = _ActionNode(role="AXApplication", title="Safari")
        elif case == "depth64":
            assert hit is not None
            parent: _ActionNode = other
            for _ in range(63):
                parent = _elem("AXGroup", parent)
            hit.parent = parent
        else:
            raise AssertionError(case)

        prov = _FakeAXActionProvider(
            hit_resolver=lambda _x, _y: (hit_err, hit),
            app_title="Safari",
            focused_win=front,
            accept_enhanced_ui=False,
            supports_wid=supports_wid,
        )
        if app_none:
            monkeypatch.setattr(prov, "app_element", lambda *_a, **_kw: None)
        return prov

    def _reset(wins: list[dict[str, Any]]) -> None:
        windows_ref[:] = wins
        posted.clear()
        warps.clear()
        cursor_px[0] = (80, 400)
        ctrl.guard.record_dispatched_pointer((80, 400))

    async def _dispatch(aid: str) -> tuple[_DispatchOutcome, Any, str]:
        return await asyncio.to_thread(
            ctrl._safe_dispatch_sync,
            DesktopAction(kind=ActionKind.CLICK, target=target_pt),
            aid,
            safari_fg.title,
            tok,
            expected_window=safari_fg,
        )

    with patch.dict(sys.modules, {"Quartz": fake_quartz}):
        # 1. All 7 unverified AX paths + 4 WID conflicts on same-PID second window: 0 warp/click!
        for case in (
            "err_timeout",
            "err_no_value",
            "err_failure",
            "no_wid_api",
            "app_unavailable",
            "no_ids_root",
            "no_ids",
            "hit_conflict",
            "owner_conflict",
            "front_id",
            "root_conflict",
        ):
            _reset([second_cg, front_cg])
            prov = _make_prov(case)
            direct = activate_ax_at_point_from_provider(
                prov,
                pid=310,
                x_pt=410.0,
                y_pt=584.0,
                screen_bounds=(0, 0, 1440, 900),
                expected_window_id=7101,
                expected_window_title="Front",
                is_protected_title=ctrl.guard.is_protected_window,
            )
            assert direct.ok is False and direct.ancestors_verified_safe is False
            assert direct.hit_window_id is None and prov.live_handles == {}

            prov2 = _make_prov(case)
            provider_box[:] = [prov2]
            out, _rec, _det = await _dispatch(f"rev4-block-{case}")
            assert out is _DispatchOutcome.BLOCKED and warps == [] and posted == []
            assert prov2.live_handles == {}

        # 2. All 8 safe same-PID second-window shapes pass with verified_wid=7103!
        for case in (
            "normal",
            "parent_only",
            "owner_only",
            "hit_only",
            "window",
            "web",
            "application",
            "depth64",
        ):
            _reset([second_cg, front_cg])
            prov = _make_prov(case)
            direct = activate_ax_at_point_from_provider(
                prov,
                pid=310,
                x_pt=410.0,
                y_pt=584.0,
                screen_bounds=(0, 0, 1440, 900),
                expected_window_id=7101,
                expected_window_title="Front",
                is_protected_title=ctrl.guard.is_protected_window,
            )
            assert direct.ok is False and direct.reason_code == "window_unverified"
            assert direct.ancestors_verified_safe is True and direct.hit_window_id == 7103
            assert prov.live_handles == {}

            prov2 = _make_prov(case)
            provider_box[:] = [prov2]
            out, rec, det = await _dispatch(f"rev4-ok-{case}")
            assert out is _DispatchOutcome.DISPATCHED and rec and rec.ok and det == ""
            assert any(ev[0] == "left_down" for ev in posted) and prov2.live_handles == {}

        # 3. Different-PID (Mail) & Dock still succeed even when foreground AX returns -25204!
        for label, wins in (("mail", [mail_cg, front_cg]), ("dock", [dock_cg, front_cg])):
            _reset(wins)
            prov = _make_prov("err_timeout")
            provider_box[:] = [prov]
            out, rec, det = await _dispatch(f"rev4-cross-{label}")
            assert out is _DispatchOutcome.DISPATCHED and rec and rec.ok and det == ""
            assert any(ev[0] == "left_down" for ev in posted) and prov.live_handles == {}
