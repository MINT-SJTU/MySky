"""Unit and live-OS integration tests for the Windows Win32 desktop runtime adaptation."""

from __future__ import annotations

import ctypes
import os
import sys
from typing import Any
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
    rt = LocalDesktopRuntime()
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
