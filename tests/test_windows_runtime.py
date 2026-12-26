"""Unit and live-OS integration tests for the Windows Win32 desktop runtime adaptation."""

from __future__ import annotations

import ctypes
import os
import sys
from dataclasses import dataclass
from typing import Any, Literal
from unittest.mock import patch

import pytest

from mysky.config import SafetySettings
from mysky.protocol import (
    ActionKind,
    DesktopAction,
    NormCoord,
    format_target_os_line,
)
from mysky.runtime import (
    LocalDesktopRuntime,
    MacOSModifierHotkeyMonitor,
    SingleModifierTapDetector,
    Win32SingleModifierAdapter,
)
from mysky.runtime.base import DispatchAborted, WindowInfo
from mysky.runtime.desktop import doctor_checks
from mysky.runtime.win32_backend import (
    _target_stem_keywords,
    parse_win32_window_identity,
    resolve_win32_vk,
    resolve_windows_open_target,
    win32_foreground_window,
    win32_grab_screen,
    win32_monitor_bounds,
    win32_pid_is_alive,
)
from mysky.safety import SafetyGuard
from mysky.skydive_dsl import (
    UNCHANGED_ACTION_WARNING,
    WINDOWS_UNCHANGED_ACTION_WARNING,
    build_skydive_user_prompt,
    format_unchanged_action_warning,
    parse_skydive_to_desktop_action,
)


def test_windows_symbolic_hotkeys_and_open_app_dsl() -> None:
    assert parse_skydive_to_desktop_action(
        "hotkey spotlight", platform_os="windows"
    ) == DesktopAction(
        kind=ActionKind.HOTKEY,
        keys=("cmd", "s"),
        label="spotlight",
    )
    assert parse_skydive_to_desktop_action(
        "hotkey show_desktop", platform_os="win32"
    ) == DesktopAction(
        kind=ActionKind.HOTKEY,
        keys=("cmd", "d"),
        label="show_desktop",
    )
    assert parse_skydive_to_desktop_action(
        "hotkey screenshot_region", platform_os="Windows"
    ) == DesktopAction(
        kind=ActionKind.HOTKEY,
        keys=("cmd", "shift", "s"),
        label="screenshot_region",
    )
    assert parse_skydive_to_desktop_action(
        "hotkey zoom_in", platform_os="windows"
    ) == DesktopAction(
        kind=ActionKind.HOTKEY,
        keys=("ctrl", "plus"),
        label="zoom_in",
    )
    open_calc = parse_skydive_to_desktop_action(
        "hotkey spotlight\nsleep 300\ntext 计算器\npress enter",
        platform_os="windows",
    )
    assert open_calc == DesktopAction(kind=ActionKind.OPEN_APP, text="计算器")


def test_windows_prompt_injection_and_receipt_sanitization() -> None:
    from mysky.config import DuplexSettings, ModelSettings
    from mysky.duplex import RealtimeDuplexPlanner
    from mysky.gateway.server import _sanitize_receipt_detail
    from mysky.providers.base import TurnContext
    from mysky.providers.openai_compat import OpenAICompatPlanner
    from mysky.runtime.virtual import VirtualDesktopRuntime

    # 1. Shared Target OS prompt helper gives explicit OS guidance for Windows, macOS, and Linux.
    win_line = format_target_os_line("windows")
    assert win_line == format_target_os_line("win32") == format_target_os_line("Windows")
    assert "Target OS: Windows" in win_line
    assert "use `ctrl`, never `cmd`" in win_line
    assert "never send `cmd+l`" in win_line
    assert "taskbar is at the bottom" in win_line
    assert "{" not in win_line and "}" not in win_line
    assert (
        format_target_os_line("darwin")
        == "Target OS: macOS (use `cmd`, never `ctrl`, for shortcuts)"
    )
    assert (
        format_target_os_line("linux")
        == "Target OS: Linux (use `ctrl`, never `cmd`, for shortcuts)"
    )
    assert format_target_os_line("") == ""

    # 2. Skydive-17 user prompts (Step-1, streaming partial, unchanged warning) inject Windows info.
    u_win_step1 = build_skydive_user_prompt(
        goal="用Chrome打开GitHub",
        step=1,
        window_title="新标签页 - Google Chrome",
        platform_os="windows",
        has_progress=False,
    )
    assert win_line in u_win_step1
    assert "Notepad/Calculator/Explorer" in u_win_step1
    assert "use `ctrl+l` or `ctrl+t` — NEVER `cmd`" in u_win_step1
    assert "{" not in u_win_step1 and "}" not in u_win_step1

    u_win_partial = build_skydive_user_prompt(
        goal="帮我打开记事本",
        step=1,
        window_title="Desktop",
        platform_os="win32",
        streaming_partial=True,
    )
    assert win_line in u_win_partial
    assert "{" not in u_win_partial and "}" not in u_win_partial

    unchanged_hist = (
        {"action": {"kind": "click", "x": 100, "y": 100}, "ok": True, "screen_changed": False},
    )
    u_win_unchanged = build_skydive_user_prompt(
        goal="打开记事本",
        step=2,
        window_title="Desktop",
        platform_os="windows",
        history=unchanged_hist,
    )
    assert WINDOWS_UNCHANGED_ACTION_WARNING in u_win_unchanged
    assert format_unchanged_action_warning("windows") == WINDOWS_UNCHANGED_ACTION_WARNING
    assert format_unchanged_action_warning("darwin") == UNCHANGED_ACTION_WARNING

    # 3. Duplex full + delta turns (both skydive_17 and JSON) avoid macOS-only phrasing on Windows.
    frame = VirtualDesktopRuntime().capture_frame(1)
    skydive_planner = RealtimeDuplexPlanner(
        DuplexSettings(profile="aura_silent", action_format="skydive_17")
    )
    delta_win = skydive_planner._format_delta_turn(
        TurnContext(
            session_id="s-win-delta",
            revision=1,
            step=2,
            goal="打开记事本",
            frame=frame,
            platform_os="windows",
            history=unchanged_hist,
        ),
        "打开记事本",
    )
    assert win_line in delta_win
    assert WINDOWS_UNCHANGED_ACTION_WARNING in delta_win
    assert "{" not in delta_win and "}" not in delta_win

    json_planner = RealtimeDuplexPlanner(
        DuplexSettings(profile="aura_silent", action_format="json")
    )
    json_win_turn = json_planner._format_user_turn(
        TurnContext(
            session_id="s-win-json",
            revision=1,
            step=1,
            goal="打开记事本",
            frame=frame,
            platform_os="windows",
        ),
        "打开记事本",
    )
    assert win_line in json_win_turn
    assert "canonical macOS app name" not in json_win_turn
    assert "Windows app name" in json_win_turn

    # 4. OpenAICompatPlanner injects the rich Windows Target OS line on Windows.
    oai = OpenAICompatPlanner(
        ModelSettings(provider="openai_compat", base_url="http://127.0.0.1:8000/v1")
    )
    oai_body = oai.build_request_body(
        TurnContext(
            session_id="s-win-oai",
            revision=1,
            step=1,
            goal="Open Notepad",
            frame=frame,
            platform_os="windows",
        )
    )
    oai_user = oai_body["messages"][1]["content"][0]["text"]
    assert win_line in oai_user

    # 5. Gateway receipt sanitizer preserves win32 receipt details (not degraded to bare 'ok').
    for detail, kind in (
        ("win32 click (960, 540)", "click"),
        ("win32 double_click (100, 200)", "double_click"),
        ("win32 right_click (100, 200)", "right_click"),
        ("win32 move (320, 180)", "move"),
        ("win32 drag (10,20)->(30,40)", "drag"),
        ("win32 scroll dx=0 dy=-5", "scroll"),
        ("win32 type 12 chars", "type_text"),
        ("win32 replace 5 chars", "type_text"),
        ("win32 hotkey ctrl+l", "hotkey"),
    ):
        assert (
            _sanitize_receipt_detail(detail, ok=True, blocked=False, action_kind=kind) == detail
        ), detail


def test_windows_protected_executables_blocklist() -> None:
    guard = SafetyGuard(SafetySettings())
    for exe in (
        "systemsettings.exe",
        "SYSTEMSETTINGS.EXE",
        "1password.exe",
        "bitwarden.exe",
        "keepass.exe",
        "keepassxc.exe",
        "credentialuibroker.exe",
        "consent.exe",
    ):
        assert guard.is_protected_bundle_id(exe) is True, exe
    for safe_exe in ("notepad.exe", "msedge.exe", "chrome.exe", "explorer.exe"):
        assert guard.is_protected_bundle_id(safe_exe) is False, safe_exe


def test_windows_vk_and_window_id_helpers() -> None:
    assert parse_win32_window_identity("win32:1234:567890") == (1234, 567890)
    assert parse_win32_window_identity("macos:1234:56") is None
    assert parse_win32_window_identity("win32:0:10") is None

    assert resolve_win32_vk("cmd") == 0x5B
    assert resolve_win32_vk("ctrl") == 0x11
    assert resolve_win32_vk("alt") == 0x12
    assert resolve_win32_vk("shift") == 0x10
    assert resolve_win32_vk("enter") == 0x0D
    assert resolve_win32_vk("f5") == 0x74
    assert resolve_win32_vk("a") == ord("A")
    assert resolve_win32_vk("plus") == 0xBB


def test_windows_dispatch_pointer_drag_scroll_type_hotkey_and_open_app(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    events: list[tuple[str, Any]] = []
    rt = LocalDesktopRuntime(independent_cursor=False)
    rt.system = "windows"
    rt.screen_bounds = lambda: (0, 0, 1920, 1080)  # type: ignore[method-assign]

    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_move_cursor",
        lambda x, y: events.append(("move", (x, y))),
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_mouse_click",
        lambda btn: events.append(("click", btn)),
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_mouse_button",
        lambda btn, *, down: events.append(("btn", (btn, down))),
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_mouse_scroll",
        lambda dx, dy: events.append(("scroll", (dx, dy))),
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_select_all",
        lambda: events.append(("select_all", None)),
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_tap_backspace",
        lambda: events.append(("backspace", None)),
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_type_text",
        lambda txt: events.append(("text", txt)),
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_send_hotkey",
        lambda keys: (events.append(("hotkey", keys)), "+".join(keys))[1],
    )
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_open_target",
        lambda target: events.append(("open", target)),
    )

    # 1. Click & double click
    r_click = rt.dispatch(DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)), "w1")
    assert r_click.ok and r_click.detail == "win32 click (960, 540)"
    assert ("move", (960, 540)) in events and ("click", "left") in events

    events.clear()
    r_dbl = rt.dispatch(
        DesktopAction(kind=ActionKind.DOUBLE_CLICK, target=NormCoord(250, 250)), "w2"
    )
    assert r_dbl.ok
    assert [e for e in events if e[0] == "click"] == [("click", "left"), ("click", "left")]

    # 2. Interpolated drag
    events.clear()
    r_drag = rt.dispatch(
        DesktopAction(
            kind=ActionKind.DRAG,
            target=NormCoord(100, 100),
            end_target=NormCoord(500, 500),
        ),
        "w3",
    )
    assert r_drag.ok and "win32 drag" in r_drag.detail
    assert events[1] == ("btn", ("left", True))
    assert events[-1] == ("btn", ("left", False))
    assert len([e for e in events if e[0] == "move"]) == 9  # start + 8 interpolation steps

    # 3. Targetless scroll with pinned foreground window bounds
    events.clear()
    act_scroll = DesktopAction(kind=ActionKind.SCROLL, delta_x=0, delta_y=-5)
    win = WindowInfo(
        title="Edge",
        app_name="msedge",
        window_id="win32:100:200",
        bounds=(100, 100, 800, 600),
    )
    with rt.pin_action_prep({"_expected_window": win}):
        prep = rt.prepare_action(act_scroll)
    assert prep == {"scroll_target_px": (500, 400)}
    with rt.pin_action_prep(prep):
        r_scroll = rt.dispatch(act_scroll, "w4")
    assert r_scroll.ok and r_scroll.detail == "win32 scroll dx=0 dy=-5"
    assert events == [("move", (500, 400)), ("scroll", (0, -5))]

    # 4. Unicode replace type_text (CJK + ASCII)
    events.clear()
    r_type = rt.dispatch(
        DesktopAction(kind=ActionKind.TYPE_TEXT, text="你好Win", replace=True),
        "w5",
    )
    assert r_type.ok and r_type.detail == "win32 replace 5 chars"
    assert events == [("select_all", None), ("backspace", None), ("text", "你好Win")]

    # 5. Hotkey
    events.clear()
    r_hk = rt.dispatch(DesktopAction(kind=ActionKind.HOTKEY, keys=("ctrl", "l")), "w6")
    assert r_hk.ok and r_hk.detail == "win32 hotkey ctrl+l"
    assert events == [("hotkey", ("ctrl", "l"))]

    # 6. Open app (valid URL vs non-existent target)
    events.clear()
    act_open = DesktopAction(kind=ActionKind.OPEN_APP, text="https://example.com")
    prep_open = rt.prepare_action(act_open)
    assert prep_open == {"windows_open_target": "https://example.com"}
    with rt.pin_action_prep(prep_open):
        r_open = rt.dispatch(act_open, "w7")
    assert r_open.ok and "win32 open" in r_open.detail
    assert events == [("open", "https://example.com")]

    act_bad = DesktopAction(kind=ActionKind.OPEN_APP, text="__nonexistent_mysky_app_xyz__")
    prep_bad = rt.prepare_action(act_bad)
    assert prep_bad == {"windows_open_not_found": True}
    with rt.pin_action_prep(prep_bad):
        r_bad = rt.dispatch(act_bad, "w8")
    assert not r_bad.ok and "app_not_found" in r_bad.detail


def test_windows_uwp_application_frame_host_resolves_system_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mysky.runtime.win32_backend as wb

    class _FakeUser32:
        def GetForegroundWindow(self) -> int:
            return 0x1234

        def IsWindowVisible(self, _hwnd: Any) -> int:
            return 1

        def GetWindowThreadProcessId(self, _hwnd: Any, pid_ptr: Any) -> int:
            pid_ptr._obj.value = 4100
            return 100

        def GetWindowTextLengthW(self, _hwnd: Any) -> int:
            return len("设置")

        def GetWindowTextW(self, _hwnd: Any, buf: Any, _size: int) -> int:
            buf.value = "设置"
            return len("设置")

        def GetClassNameW(self, _hwnd: Any, buf: Any, _size: int) -> int:
            buf.value = "ApplicationFrameWindow"
            return len("ApplicationFrameWindow")

        def GetWindowRect(self, _hwnd: Any, rect_ptr: Any) -> int:
            r = rect_ptr._obj
            r.left, r.top, r.right, r.bottom = 100, 100, 1100, 800
            return 1

    class _FakeWindll:
        user32 = _FakeUser32()

    monkeypatch.setattr(wb, "win32_is_available", lambda: True)
    monkeypatch.setattr(wb, "ensure_win32_dpi_awareness", lambda: True)
    monkeypatch.setattr(wb, "_configure_win32_window_signatures", lambda: None)
    monkeypatch.setattr(wb, "_windll", lambda: _FakeWindll())
    monkeypatch.setattr(wb, "_query_process_exe_name", lambda pid: "ApplicationFrameHost.exe")
    monkeypatch.setattr(
        wb,
        "_resolve_uwp_hosted_process",
        lambda hwnd, host_pid: (
            (8200, "SystemSettings.exe") if hwnd == 0x1234 and host_pid == 4100 else None
        ),
    )

    win = win32_foreground_window()
    assert win.readable is True
    assert win.app_name == "SystemSettings"
    assert win.bundle_id == "systemsettings.exe"
    assert win.window_id == "win32:8200:4660"
    guard = SafetyGuard(SafetySettings())
    assert guard.is_protected_bundle_id(win.bundle_id) is True


def test_windows_replace_type_text_rechecks_between_steps_and_aliases(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mysky.runtime.desktop as desk_mod

    rt = LocalDesktopRuntime()
    rt.system = "windows"
    calls: list[str] = []

    monkeypatch.setattr(desk_mod, "win32_select_all", lambda: calls.append("select_all"))
    monkeypatch.setattr(desk_mod, "win32_tap_backspace", lambda: calls.append("backspace"))
    monkeypatch.setattr(desk_mod, "win32_type_text", lambda text: calls.append(f"type:{text}"))
    monkeypatch.setattr(rt, "_sleep_dispatch_settle", lambda _s: True)

    recheck_count = 0

    def _recheck_and_block(_pt: Any) -> None:
        nonlocal recheck_count
        recheck_count += 1
        calls.append(f"recheck:{recheck_count}")
        if recheck_count == 1:
            raise DispatchAborted("blocked", "protected window appeared")

    monkeypatch.setattr(rt, "_recheck_before_input", _recheck_and_block)
    res = rt.dispatch(DesktopAction(kind=ActionKind.TYPE_TEXT, text="hello", replace=True), "t-rep")
    assert res.ok is False and res.blocked is True
    assert calls == ["select_all", "recheck:1"]

    assert "calculatorapp" in _target_stem_keywords("calc.exe")
    assert "微信" in _target_stem_keywords("WeChat.exe")
    assert "飞书" in _target_stem_keywords("Feishu.exe")
    assert "visual studio code" in _target_stem_keywords("Code.exe")


def test_win32_single_modifier_adapter_and_monitor_fn_rejection() -> None:
    det = SingleModifierTapDetector("RightOption", max_tap_s=0.65, debounce_s=0.22)
    adapter = Win32SingleModifierAdapter(det)

    # Clean solo RightAlt (VK_RMENU = 0xA5) tap triggers on release.
    assert adapter.handle_key_event(0xA5, is_down=True, is_injected=False, now=1.0) is False
    # Key auto-repeat while held does not reset press timestamp.
    assert adapter.handle_key_event(0xA5, is_down=True, is_injected=False, now=1.05) is False
    assert adapter.handle_key_event(0xA5, is_down=False, is_injected=False, now=1.15) is True

    # Injected SendInput modifier events must never trigger the voice hotkey.
    assert adapter.handle_key_event(0xA5, is_down=True, is_injected=True, now=2.0) is False
    assert adapter.handle_key_event(0xA5, is_down=False, is_injected=True, now=2.05) is False

    # Combo RightAlt + C cancels armed tap.
    assert adapter.handle_key_event(0xA5, is_down=True, is_injected=False, now=3.0) is False
    assert adapter.handle_key_event(ord("C"), is_down=True, is_injected=False, now=3.05) is False
    assert adapter.handle_key_event(0xA5, is_down=False, is_injected=False, now=3.10) is False

    # RightAlt + mouse click cancels armed tap.
    assert adapter.handle_key_event(0xA5, is_down=True, is_injected=False, now=4.0) is False
    adapter.handle_mouse_button_down(is_injected=False)
    assert adapter.handle_key_event(0xA5, is_down=False, is_injected=False, now=4.10) is False

    # Long hold (> max_tap_s) even with key repeats does not trigger.
    assert adapter.handle_key_event(0xA5, is_down=True, is_injected=False, now=5.0) is False
    assert adapter.handle_key_event(0xA5, is_down=True, is_injected=False, now=5.6) is False
    assert adapter.handle_key_event(0xA5, is_down=False, is_injected=False, now=5.8) is False

    # CapsLock toggle fires once on press, ignores repeats and Ctrl+CapsLock.
    caps_adapter = Win32SingleModifierAdapter(SingleModifierTapDetector("CapsLock"))
    assert caps_adapter.handle_key_event(0x14, is_down=True, is_injected=False, now=1.0) is True
    assert caps_adapter.handle_key_event(0x14, is_down=True, is_injected=False, now=1.05) is False
    assert caps_adapter.handle_key_event(0x14, is_down=False, is_injected=False, now=1.10) is False
    assert caps_adapter.handle_key_event(0xA2, is_down=True, is_injected=False, now=2.0) is False
    assert caps_adapter.handle_key_event(0x14, is_down=True, is_injected=False, now=2.05) is False
    assert caps_adapter.handle_key_event(0x14, is_down=False, is_injected=False, now=2.10) is False
    assert caps_adapter.handle_key_event(0xA2, is_down=False, is_injected=False, now=2.15) is False

    # Fn has no Win32 virtual key and reports a clear error on win32.
    with patch("mysky.runtime.macos_hotkey.sys.platform", "win32"):
        mon = MacOSModifierHotkeyMonitor(on_trigger=lambda: None, enable_os_tap=True)
        st = mon.configure(enabled=True, key="Fn")
        assert st["ok"] is False and st["active"] is False and "Fn" in st["error"]
        mon.stop()


@dataclass
class _FakeUIANode:
    ctype: int
    name: str = ""
    cls: str = ""
    name_failed: bool = False
    pid: int = 1234
    hwnd: int = 0
    enabled: bool | None = True
    is_password: bool = False
    password_failed: bool = False
    focusable: bool = False
    offscreen: bool = False
    rect: tuple[float, float, float, float] | None = (100.0, 100.0, 120.0, 40.0)
    patterns: tuple[str, ...] = ()
    parent: _FakeUIANode | None = None
    children: tuple[_FakeUIANode, ...] = ()
    invoke_hr: int = 0
    invoked: list[str] | None = None


class _FakeUIAProvider:
    def __init__(
        self,
        *,
        hit_fn: Any,
        hwnd_map: dict[int, _FakeUIANode] | None = None,
        root_map: dict[int, int] | None = None,
        owner_map: dict[int, int] | None = None,
        available: bool = True,
    ) -> None:
        self._hit_fn = hit_fn
        self._hwnd_map = hwnd_map or {}
        self._root_map = root_map or {}
        self._owner_map = owner_map or {}
        self._available = available
        self.acquired = 0
        self.released = 0

    def _acq(self, node: _FakeUIANode | None) -> _FakeUIANode | None:
        if node is not None:
            self.acquired += 1
        return node

    def is_available(self) -> bool:
        return self._available

    def element_from_point(self, x_px: int, y_px: int) -> tuple[int, Any | None]:
        hr, node = self._hit_fn(x_px, y_px)
        return hr, self._acq(node)

    def element_from_handle(self, hwnd: int) -> tuple[int, Any | None]:
        node = self._hwnd_map.get(hwnd)
        return (0, self._acq(node)) if node is not None else (-1, None)

    def parent_status(self, el: Any) -> Any:
        from mysky.runtime.win32_uia import UIAElementAttrStatus

        return UIAElementAttrStatus(value=self._acq(el.parent), failed=False)

    def first_child(self, el: Any) -> Any | None:
        return self._acq(el.children[0]) if el.children else None

    def next_sibling(self, el: Any) -> Any | None:
        if el.parent is None:
            return None
        for idx, child in enumerate(el.parent.children):
            if child is el and idx + 1 < len(el.parent.children):
                return self._acq(el.parent.children[idx + 1])
        return None

    def is_same(self, a: Any, b: Any) -> bool:
        return a is b

    def control_type(self, el: Any) -> int | None:
        return int(el.ctype)

    def process_id(self, el: Any) -> int | None:
        return int(el.pid)

    def native_window_handle(self, el: Any) -> int:
        return int(el.hwnd)

    def root_window_handle(self, hwnd: int) -> int:
        return self._root_map.get(hwnd, hwnd)

    def owner_window_handle(self, hwnd: int) -> int:
        return self._owner_map.get(hwnd, 0)

    def name_status(self, el: Any) -> Any:
        from mysky.runtime.win32_uia import UIAStrStatus

        return UIAStrStatus(value=el.name, failed=el.name_failed)

    def class_name(self, el: Any) -> str:
        return el.cls

    def aria_role(self, _el: Any) -> str:
        return ""

    def is_enabled_status(self, el: Any) -> Any:
        from mysky.runtime.win32_uia import UIABoolStatus

        return UIABoolStatus(value=el.enabled, failed=False)

    def is_password_status(self, el: Any) -> Any:
        from mysky.runtime.win32_uia import UIABoolStatus

        return UIABoolStatus(value=el.is_password, failed=el.password_failed)

    def is_keyboard_focusable(self, el: Any) -> bool:
        return bool(el.focusable)

    def is_offscreen(self, el: Any) -> bool:
        return bool(el.offscreen)

    def bounding_rect(self, el: Any) -> tuple[float, float, float, float] | None:
        return el.rect

    def available_patterns(self, el: Any) -> tuple[str, ...]:
        return el.patterns

    def invoke_pattern(self, el: Any, pattern: str) -> int:
        if el.invoked is not None:
            el.invoked.append(pattern)
        return int(el.invoke_hr)

    def release(self, _el: Any) -> None:
        self.released += 1


def test_windows_uia_independent_green_cursor_patterns_security_and_runtime(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mysky.runtime.desktop as desk_mod
    from mysky.runtime.win32_uia import (
        UIA_BUTTON,
        UIA_CHECKBOX,
        UIA_COMBOBOX,
        UIA_CUSTOM,
        UIA_EDIT,
        UIA_TAB_ITEM,
        UIA_TEXT,
        UIA_WINDOW,
        Win32UIAActivationResult,
        _clear_uia_hydration_cache,
        activate_win32_uia_at_point_from_provider,
    )

    _FakeNode = _FakeUIANode
    _clear_uia_hydration_cache()
    win_root = _FakeNode(
        ctype=UIA_WINDOW,
        name="Google Chrome",
        pid=1234,
        hwnd=5000,
        rect=(0.0, 0.0, 1280.0, 800.0),
    )

    # 1. Ancestor walk: inner Text inside Button resolves Button and runs InvokePattern cleanly.
    invoked: list[str] = []
    btn = _FakeNode(
        ctype=UIA_BUTTON,
        name="Search",
        pid=1234,
        patterns=("invoke", "legacy_default"),
        parent=win_root,
        rect=(100.0, 100.0, 120.0, 40.0),
        invoked=invoked,
    )
    lbl = _FakeNode(
        ctype=UIA_TEXT,
        name="Search",
        pid=1234,
        parent=btn,
        rect=(110.0, 108.0, 80.0, 20.0),
    )
    before_calls: list[str] = []
    prov = _FakeUIAProvider(hit_fn=lambda _x, _y: (0, lbl))
    res = activate_win32_uia_at_point_from_provider(
        prov,
        pid=1234,
        x_px=140,
        y_px=120,
        screen_bounds=(0, 0, 1920, 1080),
        expected_hwnd=5000,
        expected_window_title="Google Chrome",
        init_budget_s=0.0,
        before_press=lambda: before_calls.append("recheck"),
    )
    assert res.ok is True and res.pattern_used == "invoke" and res.control_type == "Button"
    assert invoked == ["invoke"] and before_calls == ["recheck"]
    assert prov.acquired == prov.released

    # 2. CheckBox -> toggle, TabItem -> selection_item, ComboBox -> expand_collapse, Edit -> set_focus, Custom -> legacy_default.
    for ctype, pats, focusable, expected_pat in (
        (UIA_CHECKBOX, ("invoke", "toggle"), False, "toggle"),
        (UIA_TAB_ITEM, ("invoke", "selection_item"), False, "selection_item"),
        (UIA_COMBOBOX, ("expand_collapse",), True, "expand_collapse"),
        (UIA_EDIT, (), True, "set_focus"),
        (UIA_CUSTOM, ("legacy_default",), False, "legacy_default"),
    ):
        calls_i: list[str] = []
        node = _FakeNode(
            ctype=ctype,
            pid=1234,
            patterns=pats,
            focusable=focusable,
            parent=win_root,
            rect=(200.0, 200.0, 120.0, 36.0),
            invoked=calls_i,
        )
        p_i = _FakeUIAProvider(hit_fn=lambda _x, _y, n=node: (0, n))
        r_i = activate_win32_uia_at_point_from_provider(
            p_i,
            pid=1234,
            x_px=250,
            y_px=215,
            screen_bounds=(0, 0, 1920, 1080),
            expected_hwnd=5000,
            init_budget_s=0.0,
        )
        assert r_i.ok is True and r_i.pattern_used == expected_pat
        assert calls_i == [expected_pat]
        assert p_i.acquired == p_i.released

    # 3. Security fail-closed: password field, disabled control, protected window, foreign HWND.
    pw_node = _FakeNode(ctype=UIA_EDIT, pid=1234, is_password=True, focusable=True, parent=win_root)
    p_pw = _FakeUIAProvider(hit_fn=lambda _x, _y: (0, pw_node))
    r_pw = activate_win32_uia_at_point_from_provider(
        p_pw,
        pid=1234,
        x_px=150,
        y_px=120,
        screen_bounds=(0, 0, 1920, 1080),
        expected_hwnd=5000,
        init_budget_s=0.0,
    )
    assert r_pw.ok is False and r_pw.reason_code == "secure_field"
    assert "refused on secure text field" in r_pw.detail
    assert p_pw.acquired == p_pw.released

    dis_node = _FakeNode(
        ctype=UIA_BUTTON, pid=1234, enabled=False, patterns=("invoke",), parent=win_root
    )
    p_dis = _FakeUIAProvider(hit_fn=lambda _x, _y: (0, dis_node))
    r_dis = activate_win32_uia_at_point_from_provider(
        p_dis,
        pid=1234,
        x_px=150,
        y_px=120,
        screen_bounds=(0, 0, 1920, 1080),
        expected_hwnd=5000,
        init_budget_s=0.0,
    )
    assert r_dis.ok is False and r_dis.reason_code == "target_disabled"
    assert p_dis.acquired == p_dis.released

    prot_root = _FakeNode(ctype=UIA_WINDOW, name="1Password", pid=1234, hwnd=5000)
    prot_btn = _FakeNode(ctype=UIA_BUTTON, pid=1234, patterns=("invoke",), parent=prot_root)
    p_prot = _FakeUIAProvider(hit_fn=lambda _x, _y: (0, prot_btn))
    r_prot = activate_win32_uia_at_point_from_provider(
        p_prot,
        pid=1234,
        x_px=150,
        y_px=120,
        screen_bounds=(0, 0, 1920, 1080),
        expected_hwnd=5000,
        is_protected_title=lambda t: "1password" in t.lower(),
        init_budget_s=0.0,
    )
    assert r_prot.ok is False and r_prot.reason_code == "protected_window"
    assert p_prot.acquired == p_prot.released

    other_root = _FakeNode(ctype=UIA_WINDOW, name="Other", pid=9999, hwnd=9000)
    other_btn = _FakeNode(ctype=UIA_BUTTON, pid=9999, patterns=("invoke",), parent=other_root)
    p_other = _FakeUIAProvider(hit_fn=lambda _x, _y: (0, other_btn))
    r_other = activate_win32_uia_at_point_from_provider(
        p_other,
        pid=1234,
        x_px=150,
        y_px=120,
        screen_bounds=(0, 0, 1920, 1080),
        expected_hwnd=5000,
        init_budget_s=0.0,
    )
    assert r_other.ok is False and r_other.reason_code == "window_unverified"
    assert p_other.acquired == p_other.released

    # 4. Own transparent overlay PID falls through cleanly to ElementFromHandle(expected_hwnd).
    overlay_node = _FakeNode(ctype=UIA_WINDOW, name="MySky Overlay", pid=7777, hwnd=7777)
    real_calls: list[str] = []
    real_btn = _FakeNode(
        ctype=UIA_BUTTON,
        name="Play",
        pid=1234,
        patterns=("invoke",),
        rect=(100.0, 100.0, 120.0, 40.0),
        invoked=real_calls,
    )
    win_with_child = _FakeNode(
        ctype=UIA_WINDOW,
        name="Chrome",
        pid=1234,
        hwnd=5000,
        rect=(0.0, 0.0, 1280.0, 800.0),
        children=(real_btn,),
    )
    real_btn.parent = win_with_child
    p_ov = _FakeUIAProvider(
        hit_fn=lambda _x, _y: (0, overlay_node),
        hwnd_map={5000: win_with_child},
    )
    r_ov = activate_win32_uia_at_point_from_provider(
        p_ov,
        pid=1234,
        x_px=150,
        y_px=120,
        screen_bounds=(0, 0, 1920, 1080),
        expected_hwnd=5000,
        excluded_pids=frozenset({7777}),
        init_budget_s=0.0,
    )
    assert r_ov.ok is True and real_calls == ["invoke"]
    assert p_ov.acquired == p_ov.released

    # 5. LocalDesktopRuntime defaults to independent green cursor on Windows (never moves OS mouse).
    moved_calls: list[tuple[int, int]] = []
    click_calls: list[str] = []
    uia_calls: list[tuple[int, int, int, int]] = []

    monkeypatch.setattr(desk_mod, "win32_move_cursor", lambda x, y: moved_calls.append((x, y)))
    monkeypatch.setattr(desk_mod, "win32_mouse_click", lambda b: click_calls.append(b))
    monkeypatch.setattr(
        desk_mod,
        "activate_win32_uia_at_point",
        lambda **kw: (
            uia_calls.append((kw["pid"], kw["expected_hwnd"], kw["x_px"], kw["y_px"])),
            Win32UIAActivationResult(ok=True, control_type="Button", pattern_used="invoke"),
        )[1],
    )

    rt = LocalDesktopRuntime()
    rt.system = "windows"
    rt.screen_bounds = lambda: (0, 0, 1920, 1080)  # type: ignore[method-assign]
    assert rt.uses_independent_cursor() is True
    click_act = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500))
    assert rt.expected_pointer_after(click_act) is None

    r_move = rt.dispatch(DesktopAction(kind=ActionKind.MOVE, target=NormCoord(250, 500)), "m1")
    assert r_move.ok is True and r_move.detail == "win32 move (480, 540)"
    assert rt.green_cursor_position() == (480, 540)
    assert moved_calls == [] and click_calls == []

    fg_win = WindowInfo(
        title="Chrome", app_name="chrome", bundle_id="chrome.exe", window_id="win32:1234:5000"
    )
    with rt.pin_action_prep({"_expected_window": fg_win}):
        r_click = rt.dispatch(click_act, "c1")
    assert r_click.ok is True and r_click.detail == "win32 click (960, 540)"
    assert uia_calls == [(1234, 5000, 960, 540)]
    assert moved_calls == [] and click_calls == []

    # Double-click, right-click, and drag fail closed without moving physical pointer.
    for act, verb in (
        (DesktopAction(kind=ActionKind.DOUBLE_CLICK, target=NormCoord(500, 500)), "double_click"),
        (DesktopAction(kind=ActionKind.RIGHT_CLICK, target=NormCoord(500, 500)), "right_click"),
        (
            DesktopAction(
                kind=ActionKind.DRAG, target=NormCoord(100, 100), end_target=NormCoord(400, 400)
            ),
            "drag",
        ),
    ):
        r_unsup = rt.dispatch(act, f"u-{verb}")
        assert r_unsup.ok is False and r_unsup.blocked is True
        assert f"Windows independent activation unavailable ({verb}" in r_unsup.detail
    assert moved_calls == [] and click_calls == []

    # Env opt-out switches cleanly back to OS pointer mode.
    monkeypatch.setenv("MYSKY_WINDOWS_INDEPENDENT_CURSOR", "0")
    assert rt.uses_independent_cursor() is False
    assert rt.expected_pointer_after(click_act) == (960, 540)
    monkeypatch.delenv("MYSKY_WINDOWS_INDEPENDENT_CURSOR", raising=False)


def test_windows_hotkey_normalization_scroll_uia_explorer_and_dxgi_reset(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mysky.runtime.desktop as desk_mod
    import mysky.runtime.win32_uia as uia_mod
    from mysky.runtime.win32_backend import normalize_windows_hotkey
    from mysky.runtime.win32_dxgi import DxgiDesktopDuplicator
    from mysky.runtime.win32_uia import (
        UIA_EDIT,
        UIA_LIST_ITEM,
        UIA_WINDOW,
        activate_win32_uia_at_point_from_provider,
    )
    from mysky.skydive_dsl import _map_symbolic_hotkey

    # 1. Hotkey normalization: macOS shortcuts -> ctrl+*, native Win+* preserved, hazards rejected.
    assert normalize_windows_hotkey(("cmd", "t")) == ("ctrl", "t")
    assert normalize_windows_hotkey(("cmd", "l")) == ("ctrl", "l")
    assert normalize_windows_hotkey(("cmd", "c")) == ("ctrl", "c")
    assert normalize_windows_hotkey(("cmd", "tab")) == ("alt", "tab")
    assert normalize_windows_hotkey(("shift", "cmd", "tab")) == ("alt", "shift", "tab")
    assert normalize_windows_hotkey(("cmd", "space")) == ("cmd", "s")
    assert normalize_windows_hotkey(("cmd", "e")) == ("cmd", "e")
    assert normalize_windows_hotkey(("cmd", "d")) == ("cmd", "d")
    assert normalize_windows_hotkey(("cmd", "shift", "s")) == ("cmd", "shift", "s")
    assert normalize_windows_hotkey(("cmd",)) == ("cmd",)
    assert normalize_windows_hotkey(("enter",), label="Send") == ("enter",)
    # Old-gateway macOS symbolic labels translate cleanly to Windows equivalents.
    assert normalize_windows_hotkey(("cmd", "space"), label="spotlight") == ("cmd", "s")
    assert normalize_windows_hotkey(("cmd", "shift", "4"), label="screenshot_region") == (
        "cmd",
        "shift",
        "s",
    )
    assert normalize_windows_hotkey(("f11",), label="show_desktop") == ("cmd", "d")
    assert _map_symbolic_hotkey("look_up_word", "windows") is None
    assert _map_symbolic_hotkey("focus_menu_bar", "windows") == ("f10",)
    for bad_keys, bad_lbl in (
        (("cmd", "l"), "spotlight"),
        (("ctrl", "cmd", "d"), ""),
        (("ctrl", "cmd", "d"), "look_up_word"),
        (("cmd", "r"), ""),
    ):
        with pytest.raises(ValueError):
            normalize_windows_hotkey(bad_keys, label=bad_lbl)

    # 2. Independent Windows SCROLL never moves physical pointer and updates green cursor norm.
    moved: list[tuple[int, int]] = []
    scrolled: list[tuple[int, int, int, int, int]] = []
    monkeypatch.setattr(desk_mod, "win32_move_cursor", lambda x, y: moved.append((x, y)))
    monkeypatch.setattr(
        desk_mod,
        "win32_scroll_window_at_point",
        lambda hwnd, px, py, dx, dy: (scrolled.append((hwnd, px, py, dx, dy)), True)[1],
    )
    rt = LocalDesktopRuntime()
    rt.system = "windows"
    rt.screen_bounds = lambda: (0, 0, 1920, 1080)  # type: ignore[method-assign]
    fg_win = WindowInfo(
        title="Chrome",
        app_name="chrome",
        bundle_id="chrome.exe",
        window_id="win32:1234:5000",
        bounds=(0, 0, 1920, 1080),
    )
    scroll_act = DesktopAction(kind=ActionKind.SCROLL, delta_x=0, delta_y=-3)
    assert rt.uses_independent_cursor(scroll_act) is True
    assert rt.expected_pointer_after(scroll_act) is None
    with rt.pin_action_prep({"_expected_window": fg_win}):
        r_scr = rt.dispatch(scroll_act, "s1")
    assert r_scr.ok is True
    assert moved == []
    assert scrolled == [(5000, 960, 540, 0, -3)]
    assert rt.green_cursor_position() == (960, 540)
    assert rt.green_cursor_norm() == NormCoord(500, 500)

    # 3. Explorer UIProperty child Edit ascends to parent ListItem (selection_item) cleanly.
    row_invoked: list[str] = []
    exp_win = _FakeUIANode(
        ctype=UIA_WINDOW,
        name="Files",
        cls="CabinetWClass",
        pid=42,
        hwnd=700,
        rect=(0.0, 0.0, 1000.0, 800.0),
    )
    exp_row = _FakeUIANode(
        ctype=UIA_LIST_ITEM,
        name="report.pdf",
        cls="UIItem",
        pid=42,
        hwnd=700,
        rect=(20.0, 100.0, 400.0, 28.0),
        patterns=("selection_item",),
        parent=exp_win,
        invoked=row_invoked,
    )
    exp_cell = _FakeUIANode(
        ctype=UIA_EDIT,
        name="Name",
        cls="UIProperty",
        pid=42,
        hwnd=700,
        rect=(24.0, 102.0, 200.0, 24.0),
        focusable=True,
        parent=exp_row,
    )
    fake_uia = _FakeUIAProvider(hit_fn=lambda _x, _y: (0, exp_cell))
    res_exp = activate_win32_uia_at_point_from_provider(
        fake_uia,
        pid=42,
        x_px=100,
        y_px=112,
        screen_bounds=(0, 0, 1000, 800),
        expected_hwnd=700,
        expected_window_title="Files",
    )
    assert res_exp.ok is True and res_exp.pattern_used == "selection_item"
    assert row_invoked == ["selection_item"]
    assert fake_uia.acquired == fake_uia.released

    # 4. _hit_test_within_expected_hwnd releases every acquired child even when hitting visited cap.
    monkeypatch.setattr(uia_mod, "_MAX_SUBTREE_HIT_VISITED", 3)
    cap_children = tuple(
        _FakeUIANode(
            ctype=UIA_EDIT, pid=42, hwnd=700, rect=(900.0, 900.0, 10.0, 10.0), parent=exp_win
        )
        for _ in range(6)
    )
    exp_win.children = cap_children
    fake_cap = _FakeUIAProvider(hit_fn=lambda _x, _y: (0, exp_cell), hwnd_map={700: exp_win})
    act_cap = uia_mod._Win32UIAPointActivator(
        fake_cap,
        pid=42,
        x_px=100,
        y_px=112,
        screen_bounds=(0, 0, 1000, 800),
        expected_hwnd=700,
    )
    owned_cap: list[Any] = []
    act_cap._hit_test_within_expected_hwnd(owned_cap)
    for h in owned_cap:
        fake_cap.release(h)
    assert fake_cap.acquired == fake_cap.released

    # 5. DXGI _close_locked clears cached frame and digest/JPEG epochs.
    dup = DxgiDesktopDuplicator(monitor_index=1)
    dup._last_full_image = object()  # type: ignore[assignment]
    dup._last_encode_image = object()  # type: ignore[assignment]
    dup._cached_digest_epoch = 7
    dup._cached_digest = "abc"
    dup._cached_jpeg_epoch = 7
    dup._cached_jpeg = b"jpeg"
    dup._close_locked()
    assert dup._last_full_image is None
    assert dup._last_encode_image is None
    assert dup._cached_digest_epoch == -1 and dup._cached_digest == ""
    assert dup._cached_jpeg_epoch == -1 and dup._cached_jpeg == b""

    # 6. win32_type_text routes through targeted WM_CHAR on Win32 (immune to Chinese IME).
    import mysky.runtime.win32_backend as wb_mod

    posted_wm_char: list[tuple[int, int, int, str]] = []
    monkeypatch.setattr(wb_mod, "win32_is_available", lambda: True)
    monkeypatch.setattr(
        wb_mod,
        "_win32_focused_hwnd_for_foreground",
        lambda *, expected_hwnd=None: (expected_hwnd or 5000, 77, 5001),
    )
    monkeypatch.setattr(
        wb_mod,
        "_win32_post_text_wm_char",
        lambda fg, tid, foc, txt, *, recheck=None: posted_wm_char.append((fg, tid, foc, txt)),
    )
    wb_mod.win32_type_text("https://www.xiaohongshu.com 中文🙂", expected_hwnd=5000)
    assert posted_wm_char == [(5000, 77, 5001, "https://www.xiaohongshu.com 中文🙂")]


def test_windows_text_input_ownership_password_replace_and_mid_focus_guards(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import mysky.runtime.desktop as desk_mod
    import mysky.runtime.win32_backend as wb_mod
    import mysky.runtime.win32_uia as uia_mod

    # 1. _win32_focused_hwnd_for_foreground: strict root HWND + UWP-aware PID + UIA password guard.
    state: dict[str, Any] = {
        "fg": 1000,
        "fg_pid": 400,
        "fg_tid": 401,
        "focus": 1001,
        "focus_pid": 400,
        "root": 1000,
        "cls": "Chrome_WidgetWin_1",
        "style": 0,
        "fg_exe": "chrome.exe",
        "uwp_hosted": None,
        "uia_ok": (True, "ok"),
        "posted": [],
        "send_inputs": [],
    }

    class _FakeFn:
        def __init__(self, fn: Any) -> None:
            self._fn = fn
            self.argtypes: Any = None
            self.restype: Any = None

        def __call__(self, *args: Any) -> Any:
            return self._fn(*args)

    def _ptr_val(arg: Any) -> int:
        if isinstance(arg, int):
            return arg
        return int(getattr(arg, "value", 0) or 0)

    def _get_wtpi(hwnd_arg: Any, pid_ptr: Any) -> int:
        h = _ptr_val(hwnd_arg)
        pid_val = state["fg_pid"] if h == state["fg"] else state["focus_pid"]
        if pid_ptr is not None:
            ctypes.cast(pid_ptr, ctypes.POINTER(ctypes.c_ulong)).contents.value = pid_val
        return int(state["fg_tid"])

    def _get_gui(_tid: int, gui_ptr: Any) -> int:
        ctypes.cast(gui_ptr, ctypes.POINTER(wb_mod._GUITHREADINFO)).contents.hwndFocus = state[
            "focus"
        ]
        return 1

    def _get_cls(_hwnd: Any, buf: Any, _n: int) -> int:
        buf.value = state["cls"]
        return len(state["cls"])

    def _post_msg(hwnd_arg: Any, msg: int, wp: int, lp: int) -> int:
        state["posted"].append((_ptr_val(hwnd_arg), msg, wp, lp))
        return 1

    fake_user32 = SimpleNamespace(
        GetForegroundWindow=_FakeFn(lambda: state["fg"]),
        IsWindowVisible=_FakeFn(lambda _h: 1),
        GetWindowThreadProcessId=_FakeFn(_get_wtpi),
        GetGUIThreadInfo=_FakeFn(_get_gui),
        GetAncestor=_FakeFn(lambda _h, _f: state["root"]),
        GetClassNameW=_FakeFn(_get_cls),
        GetWindowLongW=_FakeFn(lambda _h, _idx: state["style"]),
        MapVirtualKeyW=_FakeFn(lambda vk, _m: 0x1C if vk == 0x0D else 0x0F),
        PostMessageW=_FakeFn(_post_msg),
    )
    monkeypatch.setattr(wb_mod, "ensure_win32_dpi_awareness", lambda: None)
    monkeypatch.setattr(wb_mod, "_configure_win32_window_signatures", lambda: None)
    monkeypatch.setattr(wb_mod, "_windll", lambda: SimpleNamespace(user32=fake_user32))
    monkeypatch.setattr(wb_mod, "win32_is_available", lambda: True)
    monkeypatch.setattr(wb_mod, "_query_process_exe_name", lambda _pid: state["fg_exe"])
    monkeypatch.setattr(wb_mod, "_resolve_uwp_hosted_process", lambda _h, _p: state["uwp_hosted"])
    monkeypatch.setattr(
        uia_mod, "check_win32_focused_text_target", lambda *, expected_hwnd: state["uia_ok"]
    )
    monkeypatch.setattr(wb_mod, "_send_inputs", lambda evs: state["send_inputs"].append(evs))
    monkeypatch.setattr(wb_mod.time, "sleep", lambda _s: None)

    # 1a. Normal Chrome window passes.
    assert wb_mod._win32_focused_hwnd_for_foreground(expected_hwnd=1000) == (1000, 401, 1001)

    # 1b. Expected HWND mismatch is rejected.
    with pytest.raises(RuntimeError, match="expected target"):
        wb_mod._win32_focused_hwnd_for_foreground(expected_hwnd=9999)

    # 1c. Same PID but different root HWND (another window of same process!) MUST be rejected.
    state["root"] = 2000
    with pytest.raises(RuntimeError, match="does not belong"):
        wb_mod._win32_focused_hwnd_for_foreground(expected_hwnd=1000)
    state["root"] = 1000

    # 1d. Different PID in non-UWP window MUST be rejected.
    state["focus_pid"] = 500
    with pytest.raises(RuntimeError, match="process does not match"):
        wb_mod._win32_focused_hwnd_for_foreground(expected_hwnd=1000)

    # 1e. UWP hosted process (ApplicationFrameHost.exe -> CalculatorApp.exe) with same root passes.
    state["fg_exe"] = "ApplicationFrameHost.exe"
    state["uwp_hosted"] = (500, "CalculatorApp.exe")
    assert wb_mod._win32_focused_hwnd_for_foreground(expected_hwnd=1000) == (1000, 401, 1001)
    state["fg_exe"] = "chrome.exe"
    state["focus_pid"] = 400
    state["uwp_hosted"] = None

    # 1f. Chrome UIA password field is rejected even when Win32 class is not native Edit.
    state["uia_ok"] = (False, "Refused Win32 text input on secure password field")
    with pytest.raises(RuntimeError, match="secure password field"):
        wb_mod._win32_focused_hwnd_for_foreground(expected_hwnd=1000)

    # 2. desktop.py replace=True MUST validate BEFORE select_all/backspace (never delete-then-reject).
    rt = LocalDesktopRuntime()
    rt.system = "windows"
    rep_calls: list[str] = []
    monkeypatch.setattr(desk_mod, "win32_select_all", lambda: rep_calls.append("select_all"))
    monkeypatch.setattr(desk_mod, "win32_tap_backspace", lambda: rep_calls.append("backspace"))
    monkeypatch.setattr(rt, "_sleep_dispatch_settle", lambda _s: True)
    fg_win = WindowInfo(
        title="Login - Chrome",
        app_name="chrome",
        bundle_id="chrome.exe",
        window_id="win32:400:1000",
        bounds=(0, 0, 1920, 1080),
    )
    with (
        rt.pin_action_prep({"_expected_window": fg_win}),
        pytest.raises(DispatchAborted, match="secure password field"),
    ):
        rt.dispatch(DesktopAction(kind=ActionKind.TYPE_TEXT, text="secret", replace=True), "pw-rep")
    assert rep_calls == []  # ZERO select_all or backspace executed!

    # 3. Targeted PostMessageW for \n and \t (ZERO SendInput!) + post-Tab password re-check stops typing.
    state["uia_ok"] = (True, "ok")
    state["posted"].clear()
    state["send_inputs"].clear()
    wb_mod.win32_type_text("A\nB", expected_hwnd=1000)
    assert state["send_inputs"] == []
    msgs = [(m, wp) for _h, m, wp, _lp in state["posted"]]
    assert msgs == [
        (wb_mod._WM_CHAR, ord("A")),
        (wb_mod._WM_KEYDOWN, wb_mod._VK_RETURN),
        (wb_mod._WM_KEYUP, wb_mod._VK_RETURN),
        (wb_mod._WM_CHAR, ord("B")),
    ]

    # Tab shifts focus into password field -> next char MUST be blocked!
    state["posted"].clear()
    tab_checks = {"n": 0}

    def _uia_password_after_tab(*, expected_hwnd: int) -> tuple[bool, str]:
        tab_checks["n"] += 1
        if tab_checks["n"] >= 2:
            return (False, "Refused Win32 text input on secure password field")
        return (True, "ok")

    monkeypatch.setattr(uia_mod, "check_win32_focused_text_target", _uia_password_after_tab)
    with pytest.raises(RuntimeError, match="secure password field"):
        wb_mod.win32_type_text("u\tp", expected_hwnd=1000)
    assert state["send_inputs"] == []
    assert [wp for _h, m, wp, _lp in state["posted"] if m == wb_mod._WM_CHAR] == [ord("u")]

    # 4. Mid-text focus drift stops immediately on the very next character (not after 32 chars).
    state["posted"].clear()
    monkeypatch.setattr(
        uia_mod, "check_win32_focused_text_target", lambda *, expected_hwnd: (True, "ok")
    )

    def _drift_after_first_char(hwnd_arg: Any, msg: int, wp: int, lp: int) -> int:
        state["posted"].append((_ptr_val(hwnd_arg), msg, wp, lp))
        state["focus"] = 9999  # focus changes immediately after char 0
        return 1

    fake_user32.PostMessageW = _FakeFn(_drift_after_first_char)
    with pytest.raises(RuntimeError, match="Focused Win32 control changed"):
        wb_mod.win32_type_text("abcd", expected_hwnd=1000)
    assert len(state["posted"]) == 1

    # 5. win32_open_target retries if _force_foreground_hwnd returns False on first attempt.
    fg_attempts: list[int] = []
    snapshots = iter(
        [
            {100: ("old", "old.exe")},
            {100: ("old", "old.exe"), 200: ("notepad", "notepad.exe")},
            {100: ("old", "old.exe"), 200: ("notepad", "notepad.exe")},
        ]
    )
    monkeypatch.setattr(wb_mod, "_list_visible_titled_windows", lambda: next(snapshots))
    monkeypatch.setattr(
        wb_mod,
        "_force_foreground_hwnd",
        lambda h: (fg_attempts.append(h), len(fg_attempts) >= 2)[1],
    )
    monkeypatch.setattr(os, "startfile", lambda _t: None, raising=False)
    wb_mod.win32_open_target("notepad.exe", wait_focus_s=1.0)
    assert fg_attempts == [200, 200]


def test_windows_os_branched_system_prompts_and_ax_tree_suppression() -> None:
    import asyncio
    import base64
    import hashlib
    from dataclasses import replace

    from mysky.config import AppSettings, AxTreeSettings, DuplexSettings, ModelSettings
    from mysky.duplex import RealtimeDuplexPlanner, VllmDuplexPlanner
    from mysky.duplex.realtime_adapter import _PersistentDuplexSession
    from mysky.duplex.vllm_duplex import _VllmSession
    from mysky.gateway.server import (
        GatewayAppState,
        SessionState,
        StatelessPlanRequest,
        _handle_frame_push,
        _handle_stateless_plan,
        _start_partial_plan_task,
        _start_plan_task,
    )
    from mysky.protocol import DEFAULT_AX_TREE_HEADER
    from mysky.providers.base import PlannerResult, TurnContext, VisionPlanner
    from mysky.providers.openai_compat import (
        AX_TREE_SYSTEM_ADDENDUM,
        SYSTEM_PROMPT,
        WINDOWS_SYSTEM_PROMPT,
        OpenAICompatPlanner,
        openai_compat_system_prompt,
    )
    from mysky.runtime.virtual import VirtualDesktopRuntime
    from mysky.skydive_dsl import (
        SKYDIVE_17_SYSTEM_PROMPT,
        SKYDIVE_17_WINDOWS_SYSTEM_PROMPT,
        SKYDIVE_AX_TREE_HEADER,
        skydive_system_prompt,
    )

    # 1. Byte-lock check on macOS/default SKYDIVE_17_SYSTEM_PROMPT and SYSTEM_PROMPT selection.
    assert (
        hashlib.sha256(SKYDIVE_17_SYSTEM_PROMPT.encode("utf-8")).hexdigest()
        == "5cb831af891f958d93f93a2361650c17a0df5cb36349d640f0488e7b026dee37"
    )
    assert len(SKYDIVE_17_SYSTEM_PROMPT) == 3577
    assert len(SKYDIVE_17_SYSTEM_PROMPT.encode("utf-8")) == 3627
    for default_os in ("", "darwin", "macOS", "linux"):
        assert skydive_system_prompt(default_os) == SKYDIVE_17_SYSTEM_PROMPT
        assert openai_compat_system_prompt(default_os) == SYSTEM_PROMPT
    for win_os in ("windows", "win32", "Windows"):
        assert skydive_system_prompt(win_os) == SKYDIVE_17_WINDOWS_SYSTEM_PROMPT
        assert openai_compat_system_prompt(win_os) == WINDOWS_SYSTEM_PROMPT

    # 2. Windows system prompts have zero macOS leakage and parseable Skydive-17 examples.
    forbidden = (
        "TextEdit",
        "Safari",
        "Finder",
        "Spotlight",
        "hold cmd",
        '["cmd","l"]',
        "macOS",
        "darwin",
        "Notes",
    )
    for prompt_text in (SKYDIVE_17_WINDOWS_SYSTEM_PROMPT, WINDOWS_SYSTEM_PROMPT):
        for bad in forbidden:
            assert bad not in prompt_text, f"Found forbidden token {bad!r} in Windows system prompt"
    assert (
        "{" not in SKYDIVE_17_WINDOWS_SYSTEM_PROMPT and "}" not in SKYDIVE_17_WINDOWS_SYSTEM_PROMPT
    )
    assert "hold ctrl\npress t\nrelease" in SKYDIVE_17_WINDOWS_SYSTEM_PROMPT
    assert '["ctrl","l"]' in WINDOWS_SYSTEM_PROMPT
    examples_section = SKYDIVE_17_WINDOWS_SYSTEM_PROMPT.split("Examples:\n", maxsplit=1)[1]
    for block in examples_section.split("\n---\n"):
        parsed_ex = parse_skydive_to_desktop_action(block, platform_os="windows")
        assert parsed_ex is not None

    # 3. OpenAICompatPlanner uses WINDOWS_SYSTEM_PROMPT and suppresses AX tree + addendum on Windows.
    base_frame = VirtualDesktopRuntime().capture_frame(1)
    ax_sample = "[Button 'Save' (500,500)]"
    frame_with_ax = replace(base_frame, ax_tree=ax_sample)
    oai = OpenAICompatPlanner(
        ModelSettings(provider="openai_compat", base_url="http://127.0.0.1:8000/v1")
    )
    for win_os in ("windows", "win32"):
        body_win = oai.build_request_body(
            TurnContext("s-oai", 1, 1, "Open Notepad", frame_with_ax, platform_os=win_os)
        )
        assert body_win["messages"][0]["content"] == WINDOWS_SYSTEM_PROMPT
        assert AX_TREE_SYSTEM_ADDENDUM not in body_win["messages"][0]["content"]
        user_txt = body_win["messages"][1]["content"][0]["text"]
        assert DEFAULT_AX_TREE_HEADER not in user_txt
        assert ax_sample not in user_txt
    body_mac = oai.build_request_body(
        TurnContext("s-oai", 1, 1, "Open Notes", frame_with_ax, platform_os="darwin")
    )
    assert body_mac["messages"][0]["content"] == SYSTEM_PROMPT + AX_TREE_SYSTEM_ADDENDUM
    assert ax_sample in body_mac["messages"][1]["content"][0]["text"]

    # 4. VllmDuplexPlanner (skydive_17 & json): Windows prompt + AX suppression + OS session reset.
    fmt_cases: tuple[tuple[Literal["skydive_17", "json"], str], ...] = (
        ("skydive_17", SKYDIVE_17_WINDOWS_SYSTEM_PROMPT),
        ("json", WINDOWS_SYSTEM_PROMPT),
    )
    for fmt, expected_sys in fmt_cases:
        vllm = VllmDuplexPlanner(
            DuplexSettings(
                profile="vllm_mysky",
                base_url="http://127.0.0.1:8001/v1",
                action_format=fmt,
            )
        )
        for win_os in ("windows", "win32"):
            ctx_w = TurnContext("s-vllm", 1, 1, "Open Chrome", frame_with_ax, platform_os=win_os)
            u_txt, _, ax_allowed, ax_key, _ = vllm._prepare_turn_prompt(
                ctx_w, sess=None, evict_indices=set()
            )
            assert ax_allowed is False and ax_key == ""
            assert ax_sample not in u_txt
            assert SKYDIVE_AX_TREE_HEADER not in u_txt and DEFAULT_AX_TREE_HEADER not in u_txt
            msgs = vllm._build_messages(
                [],
                evict_indices=set(),
                current_user_text=u_txt,
                current_image_b64="AAAA",
                platform_os=win_os,
            )
            assert msgs[0]["content"] == expected_sys
        sess = _VllmSession(revision=1, platform_os_label="macOS")
        assert vllm._can_reuse_session(sess, revision=1, max_turns=8, platform_os_label="macOS")
        assert not vllm._can_reuse_session(
            sess, revision=1, max_turns=8, platform_os_label="Windows"
        )
        asyncio.run(vllm.close())

    # 5. RealtimeDuplexPlanner (aura_silent & minicpm_tdm, skydive_17 & json): Windows prompts + AX + OS reset.
    rt_profiles: tuple[Literal["aura_silent", "minicpm_tdm"], ...] = (
        "aura_silent",
        "minicpm_tdm",
    )
    for prof in rt_profiles:
        for fmt, expected_sys in fmt_cases:
            rt_plan = RealtimeDuplexPlanner(DuplexSettings(profile=prof, action_format=fmt))
            for win_os in ("windows", "win32"):
                upd = rt_plan._build_session_update(user_text="hi", platform_os=win_os)
                assert upd["session"]["instructions"] == expected_sys
                if prof == "aura_silent":
                    assert upd["session"]["extra_body"]["aura_system_prompt"] == expected_sys
                ctx_w = TurnContext("s-rt", 1, 1, "Open Edge", frame_with_ax, platform_os=win_os)
                u_full = rt_plan._format_user_turn(ctx_w, "Open Edge")
                u_delta = rt_plan._format_delta_turn(ctx_w, "Open Edge")
                assert ax_sample not in u_full and ax_sample not in u_delta
                assert SKYDIVE_AX_TREE_HEADER not in u_full and DEFAULT_AX_TREE_HEADER not in u_full
            psess = _PersistentDuplexSession(ws=None, revision=1, platform_os_label="macOS")
            assert rt_plan._can_reuse_session(
                psess, revision=1, max_turns=8, platform_os_label="macOS"
            )
            assert not rt_plan._can_reuse_session(
                psess, revision=1, max_turns=8, platform_os_label="Windows"
            )

    # 6. Gateway HTTP /v1/plan and WS frame.push / TurnContext suppress AX tree on Windows.
    seen_contexts: list[TurnContext] = []

    class _CapturePlanner(VisionPlanner):
        async def plan(self, ctx: TurnContext) -> PlannerResult:
            seen_contexts.append(ctx)
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.WAIT, duration_ms=100),
                latency_ms=1.0,
                model="capture",
                raw_text="sleep 100",
            )

    gw_settings = replace(AppSettings(), ax_tree=AxTreeSettings(enabled=True, gateway_accept=True))
    gw_state = GatewayAppState(settings=gw_settings, planner=_CapturePlanner())
    img_b64 = base64.b64encode(base_frame.jpeg_bytes).decode("ascii")

    async def _exercise_gateway() -> None:
        await _handle_stateless_plan(
            gw_state,
            StatelessPlanRequest(
                goal="Open Notepad",
                image_b64=img_b64,
                platform_os="windows",
                ax_tree=ax_sample,
            ),
            authorization=None,
        )
        await _handle_stateless_plan(
            gw_state,
            StatelessPlanRequest(
                goal="Open Notes",
                image_b64=img_b64,
                platform_os="darwin",
                ax_tree=ax_sample,
            ),
            authorization=None,
        )

        class _DummyWS:
            def __init__(self) -> None:
                self.sent: list[dict[str, Any]] = []

            async def send_json(self, payload: dict[str, Any]) -> None:
                self.sent.append(payload)

        ws = _DummyWS()
        sess = SessionState(session_id="ws-win-ax")
        await _handle_frame_push(
            ws,  # type: ignore[arg-type]
            sess,
            gw_state,
            {
                "type": "frame.push",
                "image_b64": img_b64,
                "platform_os": "win32",
                "ax_tree": ax_sample,
                "window_title": "Chrome",
            },
        )
        assert sess.latest_frame is not None and sess.latest_frame.ax_tree == ""

        # Even if a frame arrived before platform_os was set to Windows, TurnContext strips ax_tree.
        sess.latest_frame = frame_with_ax
        sess.goal = "Open Edge"
        sess.platform_os = "windows"
        _start_plan_task(ws, sess, gw_state, passive_frame=False)  # type: ignore[arg-type]
        assert sess.active_plan_task is not None
        await sess.active_plan_task
        _start_partial_plan_task(
            ws,  # type: ignore[arg-type]
            sess,
            gw_state,
            client_seq=1,
            utterance_id="u1",
            partial_text="Open Edge",
        )
        assert sess.active_partial_task is not None
        await sess.active_partial_task

    asyncio.run(_exercise_gateway())
    assert len(seen_contexts) == 4
    assert seen_contexts[0].platform_os == "windows" and seen_contexts[0].frame.ax_tree == ""
    assert seen_contexts[1].platform_os == "darwin" and seen_contexts[1].frame.ax_tree == ax_sample
    assert seen_contexts[2].platform_os == "windows" and seen_contexts[2].frame.ax_tree == ""
    assert seen_contexts[3].platform_os == "windows" and seen_contexts[3].frame.ax_tree == ""


def test_windows_uia_focus_check_fails_closed_on_all_unverified_states(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import mysky.runtime.desktop as desk_mod
    import mysky.runtime.win32_backend as wb_mod
    import mysky.runtime.win32_uia as uia_mod

    monkeypatch.setattr(uia_mod.sys, "platform", "win32")
    monkeypatch.setattr(uia_mod, "win32_is_available", lambda: True)
    monkeypatch.setattr(uia_mod.time, "sleep", lambda _s: None)

    mode: dict[str, Any] = {"kind": "ok"}

    class _MockFocusedUIAProvider:
        def __init__(self, **_kwargs: Any) -> None:
            self.released = 0

        def __enter__(self) -> _MockFocusedUIAProvider:
            return self

        def __exit__(self, *_args: Any) -> None:
            return None

        def is_available(self) -> bool:
            return mode["kind"] != "unavailable"

        def focused_element(self) -> tuple[int, Any | None]:
            k = mode["kind"]
            if k == "timeout":
                raise TimeoutError("UIA GetFocusedElement timed out")
            if k == "missing":
                return (0, None)
            if k == "chrome_host":
                return (
                    0,
                    _FakeUIANode(ctype=uia_mod.UIA_PANE, cls="Chrome_WidgetWin_1", hwnd=1000),
                )
            if k == "pw_failed":
                return (
                    0,
                    _FakeUIANode(
                        ctype=uia_mod.UIA_CUSTOM, cls="CustomHost", hwnd=1000, password_failed=True
                    ),
                )
            if k == "disabled":
                return (
                    0,
                    _FakeUIANode(ctype=uia_mod.UIA_EDIT, cls="Edit", hwnd=1000, enabled=False),
                )
            if k == "foreign_hwnd":
                return (0, _FakeUIANode(ctype=uia_mod.UIA_EDIT, cls="Edit", hwnd=9999))
            return (0, _FakeUIANode(ctype=uia_mod.UIA_EDIT, cls="Edit", hwnd=1000))

        def element_from_handle(self, _hwnd: int) -> tuple[int, Any | None]:
            return (0, None)

        def control_type(self, el: Any) -> int | None:
            return int(el.ctype)

        def class_name(self, el: Any) -> str:
            return str(el.cls)

        def is_password_status(self, el: Any) -> Any:
            return uia_mod.UIABoolStatus(value=el.is_password, failed=el.password_failed)

        def is_enabled_status(self, el: Any) -> Any:
            return uia_mod.UIABoolStatus(value=el.enabled, failed=False)

        def native_window_handle(self, el: Any) -> int:
            return int(el.hwnd)

        def root_window_handle(self, hwnd: int) -> int:
            return hwnd

        def release(self, _el: Any) -> None:
            self.released += 1

    monkeypatch.setattr(uia_mod, "_Win32CTypesUIAProvider", _MockFocusedUIAProvider)

    # Normal writable non-password control succeeds.
    assert uia_mod.check_win32_focused_text_target(expected_hwnd=1000, wake_budget_s=0.0) == (
        True,
        "ok",
    )

    # Every unverified / unavailable / hostile UIA state fails closed.
    for bad_kind in (
        "unavailable",
        "timeout",
        "missing",
        "chrome_host",
        "pw_failed",
        "disabled",
        "foreign_hwnd",
    ):
        mode["kind"] = bad_kind
        ok, reason = uia_mod.check_win32_focused_text_target(expected_hwnd=1000, wake_budget_s=0.01)
        assert ok is False, f"Expected fail-closed for {bad_kind}, got ({ok}, {reason!r})"
        assert reason

    # End-to-end through LocalDesktopRuntime replace=True: ZERO select_all/backspace/WM_CHAR!
    events: list[str] = []

    def _get_wtpi(_h: Any, pid_ptr: Any) -> int:
        if pid_ptr is not None:
            ctypes.cast(pid_ptr, ctypes.POINTER(ctypes.c_ulong)).contents.value = 400
        return 401

    def _get_gui(_tid: int, gui_ptr: Any) -> int:
        ctypes.cast(gui_ptr, ctypes.POINTER(wb_mod._GUITHREADINFO)).contents.hwndFocus = 1001
        return 1

    def _get_cls(_h: Any, buf: Any, _n: int) -> int:
        buf.value = "Chrome_WidgetWin_1"
        return len(buf.value)

    fake_user32 = SimpleNamespace(
        GetForegroundWindow=lambda: 1000,
        IsWindowVisible=lambda _h: 1,
        GetWindowThreadProcessId=_get_wtpi,
        GetGUIThreadInfo=_get_gui,
        GetAncestor=lambda _h, _f: 1000,
        GetClassNameW=_get_cls,
        GetWindowLongW=lambda _h, _idx: 0,
        PostMessageW=lambda *_args: (events.append("wm_char"), 1)[1],
    )
    monkeypatch.setattr(wb_mod, "win32_is_available", lambda: True)
    monkeypatch.setattr(wb_mod, "ensure_win32_dpi_awareness", lambda: True)
    monkeypatch.setattr(wb_mod, "_configure_win32_window_signatures", lambda: None)
    monkeypatch.setattr(wb_mod, "_windll", lambda: SimpleNamespace(user32=fake_user32))
    monkeypatch.setattr(desk_mod, "win32_select_all", lambda: events.append("select_all"))
    monkeypatch.setattr(desk_mod, "win32_tap_backspace", lambda: events.append("backspace"))

    rt = LocalDesktopRuntime()
    rt.system = "windows"
    fg_win = WindowInfo(
        title="Chrome",
        app_name="chrome",
        bundle_id="chrome.exe",
        window_id="win32:400:1000",
        bounds=(0, 0, 1920, 1080),
    )
    for bad_kind in ("unavailable", "timeout", "missing", "chrome_host"):
        mode["kind"] = bad_kind
        events.clear()
        with (
            rt.pin_action_prep({"_expected_window": fg_win}),
            pytest.raises(DispatchAborted),
        ):
            rt.dispatch(DesktopAction(kind=ActionKind.TYPE_TEXT, text="secret", replace=True), "t")
        assert events == [], f"Unexpected input events for {bad_kind}: {events}"


def test_windows_foreground_window_fails_closed_on_unverified_exe_and_uwp_child(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mysky.runtime.win32_backend as wb

    class _FakeUser32:
        def GetForegroundWindow(self) -> int:
            return 0x1234

        def IsWindowVisible(self, _hwnd: Any) -> int:
            return 1

        def GetWindowThreadProcessId(self, _hwnd: Any, pid_ptr: Any) -> int:
            pid_ptr._obj.value = 4100
            return 100

        def GetWindowTextLengthW(self, _hwnd: Any) -> int:
            return len("App")

        def GetWindowTextW(self, _hwnd: Any, buf: Any, _size: int) -> int:
            buf.value = "App"
            return len("App")

        def GetClassNameW(self, _hwnd: Any, buf: Any, _size: int) -> int:
            buf.value = "ApplicationFrameWindow"
            return len("ApplicationFrameWindow")

        def GetWindowRect(self, _hwnd: Any, rect_ptr: Any) -> int:
            r = rect_ptr._obj
            r.left, r.top, r.right, r.bottom = 0, 0, 800, 600
            return 1

        def EnumChildWindows(self, _hwnd: Any, _cb: Any, _lp: int) -> int:
            return 1

    class _FakeWindll:
        user32 = _FakeUser32()

    monkeypatch.setattr(wb, "win32_is_available", lambda: True)
    monkeypatch.setattr(wb, "ensure_win32_dpi_awareness", lambda: True)
    monkeypatch.setattr(wb, "_configure_win32_window_signatures", lambda: None)
    monkeypatch.setattr(wb, "_windll", lambda: _FakeWindll())

    guard = SafetyGuard(SafetySettings())

    # 1. UWP SystemSettings.exe -> readable and blocked as protected.
    monkeypatch.setattr(wb, "_query_process_exe_name", lambda _pid: "ApplicationFrameHost.exe")
    monkeypatch.setattr(
        wb, "_resolve_uwp_hosted_process", lambda _h, _p: (8200, "SystemSettings.exe")
    )
    win_sys = win32_foreground_window()
    assert win_sys.readable is True and win_sys.bundle_id == "systemsettings.exe"
    assert guard.is_protected_bundle_id(win_sys.bundle_id) is True

    # 2. UWP CalculatorApp.exe -> readable and not protected.
    monkeypatch.setattr(
        wb, "_resolve_uwp_hosted_process", lambda _h, _p: (8201, "CalculatorApp.exe")
    )
    win_calc = win32_foreground_window()
    assert win_calc.readable is True and win_calc.app_name == "CalculatorApp"
    assert win_calc.bundle_id == "calculatorapp.exe"
    assert guard.is_protected_bundle_id(win_calc.bundle_id) is False

    # 3. UWP child exe unreadable -> fail closed (readable=False).
    monkeypatch.setattr(wb, "_resolve_uwp_hosted_process", lambda _h, _p: None)
    assert win32_foreground_window().readable is False

    # 4. UWP with no child windows (real _resolve_uwp_hosted_process) -> fail closed.
    monkeypatch.undo()
    monkeypatch.setattr(wb, "win32_is_available", lambda: True)
    monkeypatch.setattr(wb, "ensure_win32_dpi_awareness", lambda: True)
    monkeypatch.setattr(wb, "_configure_win32_window_signatures", lambda: None)
    monkeypatch.setattr(wb, "_windll", lambda: _FakeWindll())
    monkeypatch.setattr(wb, "_query_process_exe_name", lambda _pid: "ApplicationFrameHost.exe")

    def _identity_cb(fn: Any) -> Any:
        return fn

    monkeypatch.setattr(wb._CTYPES_ANY, "WINFUNCTYPE", lambda *_a: _identity_cb, raising=False)
    assert win32_foreground_window().readable is False

    # 5. Host exe unreadable (e.g. elevated/protected process) -> fail closed (no class_name fallback!).
    monkeypatch.setattr(wb, "_query_process_exe_name", lambda _pid: "")
    assert win32_foreground_window().readable is False


def test_windows_scroll_window_at_point_uwp_allowlist_and_foreign_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import mysky.runtime.win32_backend as wb

    posted: list[tuple[int, int, int, int]] = []
    state: dict[str, Any] = {
        "root_pid": 4100,
        "child_hwnd": 1001,
        "child_pid": 8201,
        "root_exe": "ApplicationFrameHost.exe",
        "uwp_hosted": (8201, "CalculatorApp.exe"),
    }

    def _ptr_val(arg: Any) -> int:
        return arg if isinstance(arg, int) else int(getattr(arg, "value", 0) or 0)

    def _get_wtpi(hwnd_arg: Any, pid_ptr: Any) -> int:
        h = _ptr_val(hwnd_arg)
        pid = state["root_pid"] if h == 1000 else state["child_pid"]
        ctypes.cast(pid_ptr, ctypes.POINTER(ctypes.c_ulong)).contents.value = pid
        return 1

    fake_user32 = SimpleNamespace(
        IsWindowVisible=lambda _h: 1,
        GetWindowThreadProcessId=_get_wtpi,
        PostMessageW=lambda h, m, wp, lp: (posted.append((_ptr_val(h), m, wp, lp)), 1)[1],
    )
    monkeypatch.setattr(wb, "win32_is_available", lambda: True)
    monkeypatch.setattr(wb, "ensure_win32_dpi_awareness", lambda: True)
    monkeypatch.setattr(wb, "_configure_win32_window_signatures", lambda: None)
    monkeypatch.setattr(wb, "_windll", lambda: SimpleNamespace(user32=fake_user32))
    monkeypatch.setattr(
        wb, "_resolve_child_hwnd_at_screen_point", lambda _h, _x, _y: state["child_hwnd"]
    )
    monkeypatch.setattr(wb, "_query_process_exe_name", lambda _pid: state["root_exe"])
    monkeypatch.setattr(wb, "_resolve_uwp_hosted_process", lambda _h, _p: state["uwp_hosted"])

    # UWP ApplicationFrameHost + CoreWindow child owned by CalculatorApp.exe succeeds.
    assert wb.win32_scroll_window_at_point(1000, 300, 400, 0, -3) is True
    assert len(posted) == 1 and posted[0][0] == 1001 and posted[0][1] == wb._WM_MOUSEWHEEL

    # Foreign PID inside ApplicationFrameHost is rejected.
    posted.clear()
    state["child_pid"] = 9999
    assert wb.win32_scroll_window_at_point(1000, 300, 400, 0, -3) is False
    assert posted == []

    # Foreign PID inside non-UWP app is rejected.
    state["root_exe"] = "chrome.exe"
    state["uwp_hosted"] = None
    assert wb.win32_scroll_window_at_point(1000, 300, 400, 0, -3) is False
    assert posted == []


def test_windows_dxgi_com_double_free_leak_and_shared_close(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import mysky.runtime.win32_dxgi as dxgi_mod

    # 1. _ensure_full_staging_locked clears pointer BEFORE CreateTexture2D (zero double-free UAF).
    released: list[int] = []
    monkeypatch.setattr(dxgi_mod, "_com_release", lambda ptr: released.append(ptr) if ptr else None)
    dup = dxgi_mod.DxgiDesktopDuplicator(monitor_index=1)
    dup._staging_full = 0x1111
    dup._staging_full_spec = (640, 480, 87)
    monkeypatch.setattr(
        dup,
        "_create_tex2d_locked",
        lambda _desc: (_ for _ in ()).throw(RuntimeError("CreateTexture2D OOM")),
    )
    with pytest.raises(RuntimeError, match="OOM"):
        dup._ensure_full_staging_locked(1920, 1080, 87)
    assert dup._staging_full is None
    assert dup._staging_full_spec == (0, 0, 0)
    dup._close_locked()
    assert released.count(0x1111) == 1

    # 2. _init_session_locked releases dev_ptr & ctx_ptr if QueryInterface fails.
    released.clear()

    class _FakeFactoryFn:
        argtypes: Any = None
        restype: Any = None

        def __call__(self, _iid: Any, out_ptr: Any) -> int:
            out_ptr._obj.value = 0x5000
            return 0

    class _FakeCreateDevFn:
        argtypes: Any = None
        restype: Any = None

        def __call__(self, *_args: Any) -> int:
            _args[7]._obj.value = 0x2222  # dev
            _args[9]._obj.value = 0x3333  # ctx
            return 0

    def _fake_vtable(obj_ptr: int, slot: int, *_args: Any) -> Any:
        if obj_ptr == 0x5000 and slot == 12:  # EnumAdapters1

            def _enum_adapters(_fac: Any, idx: Any, out_p: Any) -> int:
                if int(idx.value) == 0:
                    out_p._obj.value = 0x6000
                    return 0
                return dxgi_mod._DXGI_ERROR_NOT_FOUND

            return _enum_adapters
        if obj_ptr == 0x6000 and slot == 7:  # EnumOutputs

            def _enum_outputs(_adp: Any, idx: int, out_p: Any) -> int:
                if idx == 0:
                    out_p._obj.value = 0x7000
                    return 0
                return dxgi_mod._DXGI_ERROR_NOT_FOUND

            return _enum_outputs
        if obj_ptr == 0x6000 and slot == 1:  # AddRef
            return lambda _p: 2
        if obj_ptr == 0x7000 and slot == 7:  # GetDesc

            def _get_desc(_out: Any, desc_ptr: Any) -> int:
                d = desc_ptr._obj
                d.AttachedToDesktop = 1
                d.Rotation = dxgi_mod._DXGI_MODE_ROTATION_IDENTITY
                d.DesktopCoordinates.left = 0
                d.DesktopCoordinates.top = 0
                d.DesktopCoordinates.right = 1920
                d.DesktopCoordinates.bottom = 1080
                return 0

            return _get_desc
        raise AssertionError(f"Unexpected vtable call: obj=0x{obj_ptr:X} slot={slot}")

    fake_windll = SimpleNamespace(
        dxgi=SimpleNamespace(CreateDXGIFactory1=_FakeFactoryFn()),
        d3d11=SimpleNamespace(D3D11CreateDevice=_FakeCreateDevFn()),
    )
    monkeypatch.setattr(dxgi_mod, "dxgi_is_supported", lambda: True)
    monkeypatch.setattr(dxgi_mod, "ensure_win32_dpi_awareness", lambda: True)
    monkeypatch.setattr(dxgi_mod, "_CTYPES_ANY", SimpleNamespace(windll=fake_windll))
    monkeypatch.setattr(dxgi_mod, "_vtable_fn", _fake_vtable)
    monkeypatch.setattr(
        dxgi_mod,
        "_com_query_interface",
        lambda _p, _iid: (_ for _ in ()).throw(RuntimeError("QI failed")),
    )

    dup2 = dxgi_mod.DxgiDesktopDuplicator(monitor_index=1)
    with pytest.raises(RuntimeError, match="QI failed"):
        dup2._init_session_locked()
    assert released.count(0x3333) == 1
    assert released.count(0x2222) == 1
    assert released.count(0x7000) == 1
    assert released.count(0x6000) == 2
    assert released.count(0x5000) == 1

    # 3. _disable_win32_dxgi evicts and closes the shared DXGI duplicator immediately.
    shared_dupl = dxgi_mod.get_shared_dxgi_duplicator(99)
    closed_calls: list[str] = []
    orig_close = shared_dupl.close
    monkeypatch.setattr(
        shared_dupl,
        "close",
        lambda: (closed_calls.append("closed"), orig_close())[1],
    )
    rt = LocalDesktopRuntime(monitor_index=99)
    rt.system = "windows"
    rt._win32_dxgi = shared_dupl
    rt._disable_win32_dxgi(RuntimeError("Unsupported DXGI desktop format: 10"))
    assert rt._win32_dxgi is None
    assert rt._win32_dxgi_disabled is True
    assert closed_calls == ["closed"]
    assert 99 not in dxgi_mod._SHARED_DUPLICATORS


def test_windows_dpi_awareness_all_fail_hotkey_lock_and_modifier_release(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from types import SimpleNamespace

    import mysky.runtime.win32_backend as wb

    # 1. ensure_win32_dpi_awareness returns False without caching when all 3 setters fail.
    monkeypatch.setattr(wb, "_DPI_INITIALIZED", False)
    monkeypatch.setattr(wb, "win32_is_available", lambda: True)
    dpi_succeed = {"ok": False}
    fake_user32 = SimpleNamespace(
        SetProcessDpiAwarenessContext=lambda _c: 1 if dpi_succeed["ok"] else 0,
        SetProcessDPIAware=lambda: 0,
    )
    fake_shcore = SimpleNamespace(SetProcessDpiAwareness=lambda _v: -1)
    monkeypatch.setattr(
        wb, "_windll", lambda: SimpleNamespace(user32=fake_user32, shcore=fake_shcore)
    )
    assert wb.ensure_win32_dpi_awareness() is False
    assert wb._DPI_INITIALIZED is False

    dpi_succeed["ok"] = True
    assert wb.ensure_win32_dpi_awareness() is True
    assert wb._DPI_INITIALIZED is True

    # 2. normalize_windows_hotkey rejects explicit lock labels while mapping unlabelled cmd+l.
    assert wb.normalize_windows_hotkey(("cmd", "l")) == ("ctrl", "l")
    for lock_label in ("lock", "lock_screen"):
        with pytest.raises(ValueError, match="lock-screen"):
            wb.normalize_windows_hotkey(("cmd", "l"), label=lock_label)

    # 3. win32_send_hotkey releases all remaining held modifiers even if one key-up fails.
    dispatched: list[tuple[int, bool]] = []
    fail_first_keyup = {"armed": True}

    monkeypatch.setattr(
        wb,
        "_make_vk_input",
        lambda vk, *, down: (vk, down),
    )

    def _spy_send(events: list[Any]) -> None:
        for vk, down in events:
            dispatched.append((vk, down))
            if not down and vk == wb._VK_SHIFT and fail_first_keyup["armed"]:
                fail_first_keyup["armed"] = False
                raise RuntimeError("injected SendInput failure on shift release")

    monkeypatch.setattr(wb, "_send_inputs", _spy_send)
    assert wb.win32_send_hotkey(("ctrl", "shift", "a")) == "ctrl+shift+a"
    assert (wb._VK_SHIFT, False) in dispatched
    assert (wb._VK_CONTROL, False) in dispatched


def _is_interactive_windows_desktop() -> bool:
    if sys.platform != "win32":
        return False
    windll = getattr(ctypes, "windll", None)
    if windll is None:
        return False
    u32 = windll.user32
    k32 = windll.kernel32
    u32.OpenInputDesktop.argtypes = [ctypes.c_ulong, ctypes.c_int, ctypes.c_ulong]
    u32.OpenInputDesktop.restype = ctypes.c_void_p
    u32.CloseDesktop.argtypes = [ctypes.c_void_p]
    u32.GetThreadDesktop.argtypes = [ctypes.c_ulong]
    u32.GetThreadDesktop.restype = ctypes.c_void_p
    u32.GetUserObjectInformationW.argtypes = [
        ctypes.c_void_p,
        ctypes.c_int,
        ctypes.c_void_p,
        ctypes.c_ulong,
        ctypes.POINTER(ctypes.c_ulong),
    ]
    u32.GetUserObjectInformationW.restype = ctypes.c_int

    def _desk_name(handle: int) -> str:
        buf = ctypes.create_unicode_buffer(256)
        needed = ctypes.c_ulong(0)
        ok = u32.GetUserObjectInformationW(
            ctypes.c_void_p(handle), 2, buf, ctypes.sizeof(buf), ctypes.byref(needed)
        )
        return buf.value.strip() if ok else ""

    h_in = u32.OpenInputDesktop(0, 0, 0x0001)
    if not h_in:
        return False
    try:
        in_name = _desk_name(int(h_in))
    finally:
        u32.CloseDesktop(ctypes.c_void_p(h_in))
    h_cur = u32.GetThreadDesktop(int(k32.GetCurrentThreadId()))
    cur_name = _desk_name(int(h_cur)) if h_cur else ""
    return bool(in_name and cur_name and in_name.lower() == cur_name.lower())


@pytest.mark.skipif(sys.platform != "win32", reason="Live Win32 API checks require Windows")
def test_live_win32_screen_capture_foreground_and_app_aliases() -> None:
    rep = doctor_checks()
    assert rep["platform"] == "windows"
    assert rep["win32_available"] is True
    assert rep["dxgi_available"] is True
    assert rep["uia_available"] is True
    assert rep["windows_capture_backend"] == "dxgi"
    assert rep["dpi_aware"] is True
    assert win32_pid_is_alive(os.getpid()) is True

    bounds = win32_monitor_bounds(1)
    assert bounds is not None
    ox, oy, w, h = bounds
    assert w >= 640 and h >= 480

    for alias in ("Calculator", "计算器", "Notepad", "记事本", "Explorer", "Settings"):
        assert resolve_windows_open_target(alias) is not None, alias

    # Live Win32 single-modifier hook starts, suspends, switches keys, and stops cleanly.
    mon = MacOSModifierHotkeyMonitor(on_trigger=lambda: None, enable_os_tap=True)
    try:
        st_alt = mon.configure(enabled=True, key="RightOption")
        assert st_alt["ok"] is True and st_alt["active"] is True
        st_ctrl = mon.configure(enabled=True, key="RightControl")
        assert st_ctrl["ok"] is True and st_ctrl["accelerator"] == "RightControl"
        st_susp = mon.set_suspended(True)
        assert st_susp["suspended"] is True and st_susp["active"] is False
    finally:
        mon.stop()

    if not _is_interactive_windows_desktop():
        pytest.skip("Non-interactive or locked Windows desktop cannot capture screen via GDI/DXGI")

    # Direct Win32 GDI BitBlt fallback matches physical monitor dimensions.
    gdi_img = win32_grab_screen((ox, oy, min(320, w), min(240, h)))
    assert gdi_img.size == (min(320, w), min(240, h))
    assert gdi_img.mode == "RGB"

    rt = LocalDesktopRuntime()
    assert rt.screen_size() == (w, h)
    pt = rt.pointer_position()
    assert pt is not None and isinstance(pt[0], int) and isinstance(pt[1], int)

    frame = rt.capture_frame(1)
    assert frame.width == w and frame.height == h
    assert len(frame.jpeg_bytes) > 20_000

    # Multiple LocalDesktopRuntime instances share the process-wide DXGI output session cleanly.
    rt2 = LocalDesktopRuntime()
    frame2 = rt2.capture_frame(2)
    assert frame2.width == w and frame2.height == h
    assert len(frame2.jpeg_bytes) > 20_000


def test_windows_replace_pins_focus_hwnd_and_uia_element_across_transitions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #9 Rev 3: pin writable/enabled UIA + HWND focus across select-all, delete, and WM_CHAR."""
    import ctypes
    from types import SimpleNamespace

    import mysky.runtime.win32_backend as wb
    import mysky.runtime.win32_uia as uia_mod
    from mysky.protocol import ActionKind, DesktopAction
    from mysky.runtime.base import DispatchAborted, WindowInfo
    from mysky.runtime.desktop import LocalDesktopRuntime

    rt = LocalDesktopRuntime()
    rt.system = "windows"
    win = WindowInfo(
        title="Editor",
        app_name="Editor",
        bundle_id="editor.exe",
        window_id="win32:400:1000",
        bounds=(0, 0, 1920, 1080),
    )

    state: dict[str, Any] = {"case": "normal", "keys": [], "chars": []}

    def _cur_hwnd() -> int:
        c = state["case"]
        if (
            (c == "sibling" and state["keys"])
            or (c == "post_delete" and len(state["keys"]) >= 2)
            or (c == "after_first" and state["chars"])
        ):
            return 1002
        return 1001

    def _cur_uia_elem() -> int | None:
        c = state["case"]
        if c == "chrome_dom_sibling" and state["keys"]:
            return 2002
        if c == "chrome_dom_after_first" and state["chars"]:
            return 2002
        return _cur_hwnd()

    def _fake_gui(_tid: int, ptr: Any) -> int:
        ctypes.cast(ptr, ctypes.POINTER(wb._GUITHREADINFO)).contents.hwndFocus = _cur_hwnd()
        return 1

    def _fake_post(h: Any, msg: int, val: int, _lp: int) -> int:
        state["chars"].append((int(h.value), msg, val))
        return 1

    fake_user32 = SimpleNamespace(
        GetForegroundWindow=lambda: 1000,
        IsWindowVisible=lambda _h: 1,
        GetGUIThreadInfo=_fake_gui,
        GetAncestor=lambda *_a: 1000,
        GetWindowLongW=lambda *_a: 0,
        PostMessageW=_fake_post,
        MapVirtualKeyW=lambda *_a: 1,
    )
    monkeypatch.setattr(wb, "_windll", lambda: SimpleNamespace(user32=fake_user32))
    monkeypatch.setattr(wb, "_configure_win32_window_signatures", lambda: None)
    monkeypatch.setattr(wb, "ensure_win32_dpi_awareness", lambda: True)
    monkeypatch.setattr(wb, "_hwnd_tid_pid", lambda *_a: (401, 400))
    monkeypatch.setattr(
        wb,
        "_hwnd_class",
        lambda *_a: {"button": "Button", "list": "SysListView32"}.get(state["case"], "Edit"),
    )
    monkeypatch.setattr(wb, "win32_is_available", lambda: True)
    monkeypatch.setattr(uia_mod, "win32_is_available", lambda: True)
    monkeypatch.setattr(uia_mod.sys, "platform", "win32")
    monkeypatch.setattr(
        wb,
        "_send_inputs",
        lambda evs: state["keys"].append((_cur_hwnd(), len(evs))),
    )

    class _Provider:
        def __init__(self, **_kw: Any) -> None:
            pass

        def __enter__(self) -> _Provider:
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

        def is_available(self) -> bool:
            return True

        def focused_element(self) -> tuple[int, Any | None]:
            return (0, _cur_uia_elem())

        def element_from_handle(self, _h: int) -> tuple[int, Any | None]:
            return (0, None)

        def class_name(self, _e: Any) -> str:
            return {"button": "Button", "list": "ListViewItem", "ctype_fail": ""}.get(
                state["case"], "Edit"
            )

        def control_type(self, _e: Any) -> int | None:
            return {
                "button": uia_mod.UIA_BUTTON,
                "list": uia_mod.UIA_LIST_ITEM,
                "ctype_fail": None,
            }.get(state["case"], uia_mod.UIA_EDIT)

        def is_password_status(self, _e: Any) -> uia_mod.UIABoolStatus:
            return uia_mod.UIABoolStatus(value=False, failed=False)

        def is_enabled_status(self, _e: Any) -> uia_mod.UIABoolStatus:
            if state["case"] == "enabled_hr_failed":
                return uia_mod.UIABoolStatus(value=None, failed=True)
            return uia_mod.UIABoolStatus(value=True, failed=False)

        def native_window_handle(self, _e: Any) -> int:
            return 1000

        def root_window_handle(self, h: int) -> int:
            return 1000 if h in (1000, 1001, 1002) else h

        def is_same(self, a: Any, b: Any) -> bool:
            return bool(a == b)

        def release(self, _e: Any) -> None:
            pass

    monkeypatch.setattr(uia_mod, "_Win32CTypesUIAProvider", _Provider)

    action = DesktopAction(kind=ActionKind.TYPE_TEXT, text="测A", replace=True)

    # Normal writable Edit completes cleanly on pinned HWND 1001.
    state.update(case="normal", keys=[], chars=[])
    with rt.pin_action_prep({"_expected_window": win}):
        res = rt.dispatch(action, "normal")
    assert res.ok is True and len(state["chars"]) == 2
    assert all(h == 1001 for h, _, _ in state["chars"])

    # Non-text / unknown control type / IsEnabled COM error all block with zero key/char output.
    for bad in ("button", "list", "ctype_fail", "enabled_hr_failed"):
        state.update(case=bad, keys=[], chars=[])
        with (
            rt.pin_action_prep({"_expected_window": win}),
            pytest.raises(DispatchAborted) as exc_info,
        ):
            rt.dispatch(action, bad)
        assert exc_info.value.kind == "blocked"
        assert exc_info.value.reason.startswith("blocked: ")
        assert not exc_info.value.reason.startswith("blocked: blocked:")
        assert state["keys"] == [] and state["chars"] == []

    # Focus jump to sibling HWND or shared-HWND DOM element after Ctrl+A or Backspace blocks before touching target 2.
    for jump in ("sibling", "post_delete", "chrome_dom_sibling"):
        state.update(case=jump, keys=[], chars=[])
        with (
            rt.pin_action_prep({"_expected_window": win}),
            pytest.raises(DispatchAborted) as exc_info,
        ):
            rt.dispatch(action, jump)
        assert exc_info.value.kind == "blocked"
        assert exc_info.value.reason.startswith("blocked: ")
        assert state["chars"] == []
        assert all(h == 1001 for h, _ in state["keys"])

    # Mid-typing jump after first char stops before second char (both HWND and shared-HWND DOM).
    for mid in ("after_first", "chrome_dom_after_first"):
        state.update(case=mid, keys=[], chars=[])
        with (
            rt.pin_action_prep({"_expected_window": win}),
            pytest.raises(DispatchAborted) as exc_info,
        ):
            rt.dispatch(action, mid)
        assert exc_info.value.kind == "blocked"
        assert exc_info.value.reason.startswith("blocked: ")
        assert len(state["chars"]) == 1 and state["chars"][0][0] == 1001


def test_windows_uwp_corewindow_order_invariant_and_unverified_core_fail_closed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #9 Rev 3: UWP CoreWindow resolution is enumeration-order invariant and fails closed on ambiguity."""
    import itertools
    from types import SimpleNamespace

    import mysky.runtime.win32_backend as wb
    from mysky.client.controller import MySkyController
    from mysky.config import SafetySettings
    from mysky.safety import SafetyGuard

    guard = SafetyGuard(SafetySettings())
    pids = {1000: 100, 1001: 101, 1002: 102, 1003: 101}
    classes = {
        1000: "ApplicationFrameWindow",
        1001: "Windows.UI.Core.CoreWindow",
        1002: "AuxiliaryPane",
        1003: "ContentPane",
    }

    def _identity_cb(fn: Any) -> Any:
        return fn

    monkeypatch.setattr(wb._CTYPES_ANY, "WINFUNCTYPE", lambda *_a: _identity_cb, raising=False)
    monkeypatch.setattr(wb, "win32_is_available", lambda: True)
    monkeypatch.setattr(wb, "_configure_win32_window_signatures", lambda: None)
    monkeypatch.setattr(wb, "ensure_win32_dpi_awareness", lambda: True)
    monkeypatch.setattr(wb, "_hwnd_title", lambda *_a: "设置")
    monkeypatch.setattr(wb, "_hwnd_class", lambda _u, h, *_a: classes[int(h)])
    monkeypatch.setattr(wb, "_hwnd_tid_pid", lambda _u, h: (81, pids[int(h)]))

    def _pidof(handle: Any, out_ptr: Any) -> int:
        out_ptr._obj.value = pids[int(handle.value)]
        return 81

    # 1. All 6 enumeration orders of [CoreWindow(101), AuxiliaryPane(102), ContentPane(101)].
    for core_exe in ("SystemSettings.exe", "CalculatorApp.exe"):
        exes = {100: "ApplicationFrameHost.exe", 101: core_exe, 102: "Helper.exe"}
        monkeypatch.setattr(wb, "_query_process_exe_name", lambda pid, _e=exes: _e.get(pid, ""))
        for order in itertools.permutations([1001, 1002, 1003]):
            posted: list[int] = []

            def _enum(_parent: Any, cb: Any, _lp: int, _ord: tuple[int, ...] = order) -> int:
                for h in _ord:
                    if not cb(h, 0):
                        return 0
                return 1

            fake_user32 = SimpleNamespace(
                GetForegroundWindow=lambda: 1000,
                IsWindowVisible=lambda _h: 1,
                GetWindowRect=lambda *_a: 0,
                EnumChildWindows=_enum,
                GetWindowThreadProcessId=_pidof,
                PostMessageW=lambda h, *_r, _p=posted: _p.append(int(h.value)) or 1,
            )
            monkeypatch.setattr(wb, "_windll", lambda _u=fake_user32: SimpleNamespace(user32=_u))

            fg = win32_foreground_window()
            reason = MySkyController._validate_live_window(guard, fg, require_window_id=True)
            if core_exe == "SystemSettings.exe":
                assert fg.readable is True and fg.bundle_id == "systemsettings.exe"
                assert reason == MySkyController._PROTECTED_FOREGROUND
            else:
                assert fg.readable is True and fg.bundle_id == "calculatorapp.exe"
                assert reason is None
                for target in (1001, 1002, 1003):
                    monkeypatch.setattr(
                        wb, "_resolve_child_hwnd_at_screen_point", lambda *_a, _t=target: _t
                    )
                    wb.win32_scroll_window_at_point(1000, 500, 400, 0, 1)
                assert posted == [1001, 1003]

    # 2. Unreadable CoreWindow identity with readable Helper.exe MUST fail closed (readable=False).
    exes_unreadable = {100: "ApplicationFrameHost.exe", 101: "", 102: "Helper.exe"}
    monkeypatch.setattr(wb, "_query_process_exe_name", lambda pid: exes_unreadable.get(pid, ""))

    def _enum_mixed(_parent: Any, cb: Any, _lp: int) -> int:
        if not cb(1002, 0):
            return 0
        return int(cb(1001, 0))

    fake_user32_mixed = SimpleNamespace(
        GetForegroundWindow=lambda: 1000,
        IsWindowVisible=lambda _h: 1,
        GetWindowRect=lambda *_a: 0,
        EnumChildWindows=_enum_mixed,
        GetWindowThreadProcessId=_pidof,
        PostMessageW=lambda *_a: 1,
    )
    monkeypatch.setattr(wb, "_windll", lambda: SimpleNamespace(user32=fake_user32_mixed))
    assert win32_foreground_window().readable is False
    monkeypatch.setattr(wb, "_resolve_child_hwnd_at_screen_point", lambda *_a: 1002)
    assert wb.win32_scroll_window_at_point(1000, 500, 400, 0, 1) is False

    # 3. Child CoreWindow whose PID reads as 0 alongside readable Helper.exe MUST fail closed.
    pids_zero = {1000: 100, 1001: 0, 1002: 102}
    monkeypatch.setattr(wb, "_hwnd_tid_pid", lambda _u, h: (81, pids_zero[int(h)]))
    assert win32_foreground_window().readable is False


def test_windows_replace_stops_after_uia_ipc_cancel_preserves_abort_and_releases_com(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """PR #9 Rev 4: stop/barge-in during UIA IPC halts Backspace/WM_CHAR; ES_READONLY & COM leaks."""
    import ctypes
    from types import SimpleNamespace

    import mysky.runtime.win32_backend as wb
    import mysky.runtime.win32_uia as uia_mod
    from mysky.protocol import ActionKind, DesktopAction
    from mysky.runtime.base import DispatchAborted, WindowInfo
    from mysky.runtime.desktop import LocalDesktopRuntime

    rt = LocalDesktopRuntime()
    rt.system = "windows"
    win = WindowInfo(
        title="Editor",
        app_name="Editor",
        bundle_id="editor.exe",
        window_id="win32:400:1000",
        bounds=(0, 0, 1920, 1080),
    )
    state: dict[str, Any] = {
        "cancelled": False,
        "readonly": False,
        "cancel_on_verify": False,
        "cancel_on_mid": False,
        "raise_on_validate": False,
        "keys": [],
        "chars": [],
        "acquired": 0,
        "released": 0,
    }

    def _fake_gui(_tid: int, ptr: Any) -> int:
        ctypes.cast(ptr, ctypes.POINTER(wb._GUITHREADINFO)).contents.hwndFocus = 1001
        return 1

    def _fake_post(h: Any, msg: int, val: int, _lp: int) -> int:
        state["chars"].append((int(h.value), msg, val))
        return 1

    fake_user32 = SimpleNamespace(
        GetForegroundWindow=lambda: 1000,
        IsWindowVisible=lambda _h: 1,
        GetGUIThreadInfo=_fake_gui,
        GetAncestor=lambda *_a: 1000,
        GetWindowLongW=lambda *_a: wb._ES_READONLY if state["readonly"] else 0,
        PostMessageW=_fake_post,
        MapVirtualKeyW=lambda *_a: 1,
    )
    monkeypatch.setattr(wb, "_windll", lambda: SimpleNamespace(user32=fake_user32))
    monkeypatch.setattr(wb, "_configure_win32_window_signatures", lambda: None)
    monkeypatch.setattr(wb, "ensure_win32_dpi_awareness", lambda: True)
    monkeypatch.setattr(wb, "_hwnd_tid_pid", lambda *_a: (401, 400))
    monkeypatch.setattr(wb, "_hwnd_class", lambda *_a: "Edit")
    monkeypatch.setattr(wb, "win32_is_available", lambda: True)
    monkeypatch.setattr(uia_mod, "win32_is_available", lambda: True)
    monkeypatch.setattr(uia_mod.sys, "platform", "win32")
    monkeypatch.setattr(wb, "_send_inputs", lambda evs: state["keys"].append(len(evs)))

    class _Provider:
        def __init__(self, **_kw: Any) -> None:
            pass

        def __enter__(self) -> _Provider:
            return self

        def __exit__(self, *_a: Any) -> None:
            pass

        def is_available(self) -> bool:
            return True

        def focused_element(self) -> tuple[int, Any | None]:
            state["acquired"] += 1
            if state["cancel_on_mid"] and state["chars"]:
                state["cancelled"] = True
            return (0, 5000 + state["acquired"])

        def element_from_handle(self, _h: int) -> tuple[int, Any | None]:
            return (0, None)

        def class_name(self, _e: Any) -> str:
            return "Edit"

        def control_type(self, _e: Any) -> int | None:
            if state["raise_on_validate"]:
                raise OSError("synthetic COM SEH")
            return uia_mod.UIA_EDIT

        def is_password_status(self, _e: Any) -> uia_mod.UIABoolStatus:
            return uia_mod.UIABoolStatus(value=False, failed=False)

        def is_enabled_status(self, _e: Any) -> uia_mod.UIABoolStatus:
            return uia_mod.UIABoolStatus(value=True, failed=False)

        def native_window_handle(self, _e: Any) -> int:
            return 1001

        def root_window_handle(self, h: int) -> int:
            return 1000 if h in (1000, 1001) else h

        def is_same(self, _a: Any, _b: Any) -> bool:
            if state["cancel_on_verify"] and len(state["keys"]) == 1:
                state["cancelled"] = True
            return True

        def release(self, _e: Any) -> None:
            state["released"] += 1

    monkeypatch.setattr(uia_mod, "_Win32CTypesUIAProvider", _Provider)
    action = DesktopAction(kind=ActionKind.TYPE_TEXT, text="测A", replace=True)

    # 1. Cancel arriving while CompareElements runs after Ctrl+A halts before Backspace.
    state.update(cancelled=False, cancel_on_verify=True, keys=[], chars=[], acquired=0, released=0)
    with (
        rt.pin_action_prep(
            {"_expected_window": win, "_is_cancelled": lambda: bool(state["cancelled"])}
        ),
        pytest.raises(DispatchAborted) as exc_info,
    ):
        rt.dispatch(action, "cancel-verify")
    assert exc_info.value.kind == "cancelled"
    assert state["keys"] == [4] and state["chars"] == []
    assert state["acquired"] == state["released"]

    # 2. Cancel arriving during mid-type UIA lookup preserves kind="cancelled" and halts next char.
    state.update(
        cancelled=False,
        cancel_on_verify=False,
        cancel_on_mid=True,
        keys=[],
        chars=[],
        acquired=0,
        released=0,
    )
    with (
        rt.pin_action_prep(
            {"_expected_window": win, "_is_cancelled": lambda: bool(state["cancelled"])}
        ),
        pytest.raises(DispatchAborted) as exc_info,
    ):
        rt.dispatch(action, "cancel-mid")
    assert exc_info.value.kind == "cancelled"
    assert len(state["chars"]) == 1
    assert state["acquired"] == state["released"]

    # 3. Native ES_READONLY Edit is blocked with zero keys/chars.
    state.update(
        cancelled=False,
        cancel_on_mid=False,
        readonly=True,
        keys=[],
        chars=[],
        acquired=0,
        released=0,
    )
    with (
        rt.pin_action_prep({"_expected_window": win}),
        pytest.raises(DispatchAborted) as exc_info,
    ):
        rt.dispatch(action, "readonly")
    assert exc_info.value.kind == "blocked"
    assert state["keys"] == [] and state["chars"] == []

    # 4. COM exception inside acquire() still releases the acquired UIA element (zero leak).
    state.update(readonly=False, raise_on_validate=True, acquired=0, released=0)
    ok_exc, _ = uia_mod.check_win32_focused_text_target(expected_hwnd=1000, wake_budget_s=0.0)
    assert ok_exc is False
    assert state["acquired"] == state["released"] == 1
