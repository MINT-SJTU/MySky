"""Targeted unit tests for Wave 1+2 Batch 1A runtime & hot-path optimizations."""

from __future__ import annotations

import asyncio
import os
import plistlib
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import patch

import pytest

from mysky.client.controller import MySkyController, _DispatchOutcome, _RunToken
from mysky.config import AppSettings, SafetySettings
from mysky.protocol import ActionKind, DesktopAction, NormCoord
from mysky.runtime import desktop as desktop_mod
from mysky.runtime.base import DispatchAborted, WindowInfo
from mysky.runtime.desktop import LocalDesktopRuntime


def test_macos_pid_and_asn_ttl_caches_and_fail_closed_invalidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    desktop_mod._clear_macos_lsappinfo_caches()
    now_clock = [100.0]
    calls: list[list[str]] = []

    def _fake_run(args: list[str], **_kwargs: Any) -> SimpleNamespace:
        calls.append(list(args))
        if args[-1] == "front":
            return SimpleNamespace(returncode=0, stdout="ASN:0x0-0x2a02a:\n")
        if args[-1] == "ASN:0x0-0x2a02a:":
            return SimpleNamespace(
                returncode=0,
                stdout='"pid"=4242\n"LSDisplayName"="Google Chrome"\n"CFBundleIdentifier"="com.google.Chrome"\n',
            )
        if args[-1] == "5555":
            return SimpleNamespace(
                returncode=0,
                stdout='"pid"=5555\n"LSDisplayName"="Notes"\n"CFBundleIdentifier"="com.apple.Notes"\n',
            )
        return SimpleNamespace(returncode=1, stdout="")

    monkeypatch.setattr(desktop_mod.subprocess, "run", _fake_run)
    monkeypatch.setattr(desktop_mod, "_lsappinfo_available", lambda: True)
    monkeypatch.setattr(desktop_mod, "_should_avoid_macos_appkit", lambda: True)
    monkeypatch.setattr(desktop_mod, "_macos_pid_cache_enabled", lambda: True)
    monkeypatch.setattr(desktop_mod.time, "monotonic", lambda: now_clock[0])

    try:
        # 1) Cold frontmost query runs front + info (2 subprocesses) and warms ASN + PID caches.
        assert desktop_mod._macos_frontmost_info_via_lsappinfo() == (
            4242,
            "Google Chrome",
            "com.google.Chrome",
        )
        assert len(calls) == 2

        # 2) Warm frontmost query runs ONLY `lsappinfo front` (1 subprocess, 50% reduction).
        assert desktop_mod._macos_frontmost_info_via_lsappinfo() == (
            4242,
            "Google Chrome",
            "com.google.Chrome",
        )
        assert len(calls) == 3

        # 3) PID lookup hits cache primed by frontmost query (0 subprocesses!).
        assert desktop_mod._macos_app_info_for_pid(4242) == ("Google Chrome", "com.google.Chrome")
        assert len(calls) == 3

        # 4) Abort check is still honored before serving cached PID.
        with pytest.raises(DispatchAborted):
            desktop_mod._macos_app_info_for_pid(4242, abort_check=lambda: True)

        # 5) Failures are NEVER cached.
        assert desktop_mod._macos_app_info_for_pid(9999) is None
        before_retry = len(calls)
        assert desktop_mod._macos_app_info_for_pid(9999) is None
        assert len(calls) > before_retry

        # 6) Direct PID miss populates cache, and TTL expiry forces refresh.
        calls.clear()
        assert desktop_mod._macos_app_info_for_pid(5555) == ("Notes", "com.apple.Notes")
        assert len(calls) == 1
        assert desktop_mod._macos_app_info_for_pid(5555) == ("Notes", "com.apple.Notes")
        assert len(calls) == 1
        now_clock[0] += desktop_mod._MACOS_LSAPPINFO_CACHE_TTL_S + 1.0
        assert desktop_mod._macos_app_info_for_pid(5555) == ("Notes", "com.apple.Notes")
        assert len(calls) == 2
    finally:
        desktop_mod._clear_macos_lsappinfo_caches()


def test_macos_bundle_info_single_read_cache_and_invalidation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    app_dir = tmp_path / "DemoApp.app"
    contents = app_dir / "Contents"
    lproj = contents / "Resources" / "zh-Hans.lproj"
    lproj.mkdir(parents=True)
    plist_path = contents / "Info.plist"
    plist_path.write_bytes(
        plistlib.dumps(
            {
                "CFBundleIdentifier": "com.example.DemoApp",
                "CFBundleDisplayName": "Demo App",
            }
        )
    )
    (lproj / "InfoPlist.strings").write_text(
        '"CFBundleDisplayName" = "演示应用";\n', encoding="utf-8"
    )

    plist_loads_count = [0]
    orig_loads = plistlib.loads

    def _counting_loads(data: bytes) -> Any:
        plist_loads_count[0] += 1
        return orig_loads(data)

    monkeypatch.setattr(desktop_mod.plistlib, "loads", _counting_loads)

    bid, names = LocalDesktopRuntime._macos_open_target_identity("DemoApp", ["open", str(app_dir)])
    assert bid == "com.example.demoapp"
    assert "演示应用" in names and "demo app" in names
    first_loads = plist_loads_count[0]
    assert first_loads >= 1

    # Second identity query AND _read_macos_bundle_names hit cache with 0 additional plist parses.
    bid2, names2 = LocalDesktopRuntime._macos_open_target_identity(
        "DemoApp", ["open", str(app_dir)]
    )
    assert bid2 == bid and names2 == names
    assert "演示应用" in desktop_mod._read_macos_bundle_names(str(app_dir))
    assert plist_loads_count[0] == first_loads

    # Modifying Info.plist invalidates cache via stat signature.
    new_bytes = plistlib.dumps(
        {
            "CFBundleIdentifier": "com.example.DemoAppV2",
            "CFBundleDisplayName": "Demo App V2",
        }
    )
    plist_path.write_bytes(new_bytes)
    st = os.stat(plist_path)
    os.utime(plist_path, ns=(st.st_atime_ns, st.st_mtime_ns + 10_000_000))
    bid3, names3 = LocalDesktopRuntime._macos_open_target_identity(
        "DemoApp", ["open", str(app_dir)]
    )
    assert bid3 == "com.example.demoappv2"
    assert "demo app v2" in names3
    assert plist_loads_count[0] > first_loads


def test_macos_hotkey_uses_native_quartz_and_falls_back_for_unmapped(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    posted: list[dict[str, Any]] = []
    osascript_calls: list[list[str]] = []

    fake_quartz = SimpleNamespace(
        kCGHIDEventTap=0,
        kCGEventFlagMaskCommand=0x100000,
        kCGEventFlagMaskControl=0x040000,
        kCGEventFlagMaskAlternate=0x080000,
        kCGEventFlagMaskShift=0x020000,
        CGEventCreateKeyboardEvent=lambda _s, kc, down: {"kc": kc, "down": down, "flags": 0},
        CGEventSetFlags=lambda ev, flags: ev.__setitem__("flags", flags),
        CGEventPost=lambda _tap, ev: posted.append(dict(ev)),
    )
    monkeypatch.setattr(
        desktop_mod.subprocess,
        "run",
        lambda cmd, **_kw: (osascript_calls.append(list(cmd)), SimpleNamespace(returncode=0))[1],
    )

    rt = LocalDesktopRuntime()
    rt.system = "darwin"
    with patch.dict(sys.modules, {"Quartz": fake_quartz}):
        # Standard shortcuts use native Quartz (0 osascript subprocesses).
        r1 = rt.dispatch(DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "c")), "hk1")
        assert r1.ok and r1.detail == "macos hotkey cmd+c"
        assert posted == [
            {"kc": 8, "down": True, "flags": 0x100000},
            {"kc": 8, "down": False, "flags": 0x100000},
        ]
        assert osascript_calls == []

        # Shifted symbol `cmd+plus` sets Shift + Command on keycode 24.
        posted.clear()
        r2 = rt.dispatch(DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "plus")), "hk2")
        assert r2.ok and r2.detail == "macos hotkey cmd+plus"
        assert posted[0] == {"kc": 24, "down": True, "flags": 0x120000}
        assert osascript_calls == []

        # Named key `alt+f4` uses keycode 118 + Option.
        posted.clear()
        r3 = rt.dispatch(DesktopAction(kind=ActionKind.HOTKEY, keys=("alt", "f4")), "hk3")
        assert r3.ok
        assert posted[0] == {"kc": 118, "down": True, "flags": 0x080000}
        assert osascript_calls == []

        # Unmapped key (`pause`) falls back cleanly to osascript.
        posted.clear()
        r4 = rt.dispatch(DesktopAction(kind=ActionKind.HOTKEY, keys=("pause",)), "hk4")
        assert r4.ok
        assert posted == []
        assert len(osascript_calls) == 1 and osascript_calls[0][0] == "osascript"


@pytest.mark.asyncio
async def test_macos_type_text_blocks_floating_security_agent_zero_leak(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Layer=1000 SecurityAgent stealing focus mid-typing must abort immediately with 0 leaked chars."""
    desktop_mod._clear_macos_lsappinfo_caches()
    monkeypatch.delenv("MYSKY_MACOS_FRONTMOST_BACKEND", raising=False)
    monkeypatch.setattr(desktop_mod.sys, "platform", "darwin")
    monkeypatch.setattr(desktop_mod.platform, "system", lambda: "Darwin")
    monkeypatch.setattr(desktop_mod.platform, "mac_ver", lambda: ("26.6", ("", "", ""), "arm64"))
    monkeypatch.setattr(desktop_mod, "_lsappinfo_available", lambda: True)
    monkeypatch.setattr(desktop_mod, "_macos_pid_cache_enabled", lambda: True)

    chrome_win = {
        "kCGWindowLayer": 0,
        "kCGWindowAlpha": 1.0,
        "kCGWindowOwnerPID": 300,
        "kCGWindowOwnerName": "Google Chrome",
        "kCGWindowName": "Search Page",
        "kCGWindowNumber": 7001,
        "kCGWindowBounds": {"X": 0.0, "Y": 25.0, "Width": 1440.0, "Height": 875.0},
    }
    sec_panel = {
        "kCGWindowLayer": 1000,
        "kCGWindowAlpha": 1.0,
        "kCGWindowOwnerPID": 905,
        "kCGWindowOwnerName": "SecurityAgent",
        "kCGWindowName": "SecurityAgent",
        "kCGWindowNumber": 9905,
        "kCGWindowBounds": {"X": 400.0, "Y": 200.0, "Width": 480.0, "Height": 260.0},
    }

    posted: list[str] = []
    ls_cmds: list[list[str]] = []

    def _fake_run(args: list[str], **_kw: Any) -> SimpleNamespace:
        ls_cmds.append(list(args))
        stolen = bool(posted)
        if args[-1] == "front":
            return SimpleNamespace(
                returncode=0,
                stdout="ASN:0x0-0x905:\n" if stolen else "ASN:0x0-0x300:\n",
            )
        if args[-1] == "ASN:0x0-0x905:":
            return SimpleNamespace(
                returncode=0,
                stdout=(
                    '"pid"=905\n"LSDisplayName"="SecurityAgent"\n'
                    '"CFBundleIdentifier"="com.apple.SecurityAgent"\n'
                ),
            )
        return SimpleNamespace(
            returncode=0,
            stdout=(
                '"pid"=300\n"LSDisplayName"="Google Chrome"\n'
                '"CFBundleIdentifier"="com.google.Chrome"\n'
            ),
        )

    monkeypatch.setattr(desktop_mod.subprocess, "run", _fake_run)

    fake_quartz = SimpleNamespace(
        kCGHIDEventTap=0,
        kCGEventFlagMaskCommand=0x100000,
        kCGWindowListOptionOnScreenOnly=1,
        kCGWindowListExcludeDesktopElements=16,
        kCGNullWindowID=0,
        CGWindowListCopyWindowInfo=lambda _o, _n: (
            [sec_panel, chrome_win] if posted else [chrome_win]
        ),
        CGEventCreate=lambda _s: object(),
        CGEventGetLocation=lambda _e: SimpleNamespace(x=200.0, y=200.0),
        CGEventCreateKeyboardEvent=lambda _s, kc, down: {"kc": kc, "down": down, "flags": 0},
        CGEventSetFlags=lambda ev, flags: ev.__setitem__("flags", flags),
        CGEventKeyboardSetUnicodeString=lambda ev, n, s: ev.update({"text": s, "u16_len": n}),
        CGEventPost=lambda _tap, ev: (
            posted.append(ev["text"]) if ev.get("down") and "text" in ev else None
        ),
    )

    rt = LocalDesktopRuntime()
    rt.system = "darwin"
    ctrl = MySkyController(rt, AppSettings(safety=SafetySettings(mode="autonomous")))
    tok = _RunToken(1, asyncio.get_running_loop(), guard=ctrl.guard)
    ctrl._active_token = tok
    ctrl.guard.record_dispatched_pointer((200, 200))
    expected_win = WindowInfo(
        title="Search Page",
        app_name="Google Chrome",
        owner_name="Google Chrome",
        window_id="cgwin:300:7001",
        readable=True,
        bundle_id="com.google.Chrome",
    )
    try:
        with patch.dict(sys.modules, {"Quartz": fake_quartz, "AppKit": None}):
            outcome, _rec, detail = await asyncio.to_thread(
                ctrl._safe_dispatch_sync,
                DesktopAction(kind=ActionKind.TYPE_TEXT, text="ABCDEFGHIJKLMNOPQRSTUVWXYZ"),
                "act-sec-panel",
                "Search Page",
                tok,
                expected_window=expected_win,
            )
        assert outcome is _DispatchOutcome.BLOCKED
        assert detail in {
            "blocked: protected foreground window",
            "blocked: unable to verify foreground window",
        }
        assert "".join(posted) == "A"
        # ASN cache avoids repeating `lsappinfo info` for the same ASN.
        assert sum(1 for c in ls_cmds if "ASN:0x0-0x300:" in c) == 1
    finally:
        desktop_mod._clear_macos_lsappinfo_caches()


def test_macos_pid_cache_window_generation_and_bundle_transient_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """PID reuse with a new CGWindowNumber invalidates cache; bundle OSError is never cached."""
    desktop_mod._clear_macos_lsappinfo_caches()
    reused = [False]
    protected_bid = "com.apple.systempreferences"

    def _fake_lookup(pid: int, abort_check: Any = None) -> tuple[str, str] | None:
        _ = abort_check
        if pid == 4242:
            return ("Work", protected_bid if reused[0] else "org.fixture.work")
        return None

    monkeypatch.setattr(desktop_mod, "_should_avoid_macos_appkit", lambda: True)
    monkeypatch.setattr(desktop_mod, "_macos_pid_cache_enabled", lambda: True)
    monkeypatch.setattr(desktop_mod, "_macos_app_info_via_lsappinfo", _fake_lookup)

    rt = LocalDesktopRuntime()
    target = {
        "kCGWindowNumber": 22,
        "kCGWindowLayer": 0,
        "kCGWindowOwnerPID": 4242,
        "kCGWindowOwnerName": "Work",
        "kCGWindowName": "Project",
        "kCGWindowBounds": {"X": 10, "Y": 20, "Width": 400, "Height": 400},
    }
    monkeypatch.setattr(
        rt, "_macos_query_window_snapshot", lambda: ([target], 1000, 20, frozenset(), set())
    )

    try:
        err1, bound1, _ = rt._macos_bind_safe_targets(
            [(60, 80)],
            bounds=(0, 0, 1280, 720),
            allow_foreground=True,
            is_protected_title=lambda _t: False,
            is_protected_bundle_id=lambda b: b == protected_bid,
        )
        assert err1 is None and bound1 is not None

        # PID 4242 reused by protected app with new kCGWindowNumber=23 before TTL/ASN refresh.
        reused[0] = True
        target["kCGWindowNumber"] = 23
        err2, bound2, _ = rt._macos_bind_safe_targets(
            [(60, 80)],
            bounds=(0, 0, 1280, 720),
            allow_foreground=True,
            is_protected_title=lambda _t: False,
            is_protected_bundle_id=lambda b: b == protected_bid,
        )
        assert err2 is not None and "protected" in err2.lower()
        assert bound2 is None
    finally:
        desktop_mod._clear_macos_lsappinfo_caches()

    # Transient PermissionError reading Info.plist must NOT poison _MACOS_BUNDLE_INFO_CACHE.
    app_dir = tmp_path / "Transient.app"
    plist_path = app_dir / "Contents" / "Info.plist"
    plist_path.parent.mkdir(parents=True)
    plist_path.write_bytes(
        plistlib.dumps(
            {
                "CFBundleIdentifier": "org.fixture.transient",
                "CFBundleDisplayName": "TransientApp",
            }
        )
    )
    with patch("builtins.open", side_effect=PermissionError("temporary")):
        bid_err, _names_err = desktop_mod._read_macos_bundle_info(str(app_dir))
    assert bid_err == ""
    bid_ok, names_ok = desktop_mod._read_macos_bundle_info(str(app_dir))
    assert bid_ok == "org.fixture.transient"
    assert "TransientApp" in names_ok


def test_linux_and_windows_drag_unified_into_pointer_lease_releases_on_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # 1) Linux drag uses PointerLease and releases mouseup if drag move fails.
    linux_cmds: list[list[str]] = []

    def _linux_run(cmd: list[str], **_kw: Any) -> SimpleNamespace:
        linux_cmds.append(list(cmd))
        if cmd[:2] == ["xdotool", "mousemove"] and cmd[-2:] == ["640", "360"]:
            raise RuntimeError("injected xdotool move error")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(desktop_mod.subprocess, "run", _linux_run)
    rt_lin = LocalDesktopRuntime()
    rt_lin.system = "linux"
    rt_lin.screen_bounds = lambda: (0, 0, 1280, 720)  # type: ignore[method-assign]
    rt_lin.pointer_position = lambda: (128, 72)  # type: ignore[method-assign]
    rec_lin = rt_lin.dispatch(
        DesktopAction(
            kind=ActionKind.DRAG,
            target=NormCoord(100, 100),
            end_target=NormCoord(500, 500),
        ),
        "lin-drag-err",
    )
    assert rec_lin.ok is False
    assert rt_lin.held_pointer is None
    assert ["xdotool", "mousedown", "1"] in linux_cmds
    assert ["xdotool", "mouseup", "1"] in linux_cmds

    # 2) Windows drag uses PointerLease and releases button if move fails mid-drag.
    win_events: list[tuple[str, Any]] = []
    move_count = [0]

    def _win_move(x: int, y: int) -> None:
        move_count[0] += 1
        win_events.append(("move", (x, y)))
        if move_count[0] == 3:
            raise RuntimeError("injected win32 move error")

    monkeypatch.setattr("mysky.runtime.desktop.win32_move_cursor", _win_move)
    monkeypatch.setattr(
        "mysky.runtime.desktop.win32_mouse_button",
        lambda btn, *, down: win_events.append(("btn", (btn, down))),
    )
    rt_win = LocalDesktopRuntime(independent_cursor=False)
    rt_win.system = "windows"
    rt_win.screen_bounds = lambda: (0, 0, 1920, 1080)  # type: ignore[method-assign]
    rec_win = rt_win.dispatch(
        DesktopAction(
            kind=ActionKind.DRAG,
            target=NormCoord(100, 100),
            end_target=NormCoord(500, 500),
        ),
        "win-drag-err",
    )
    assert rec_win.ok is False
    assert rt_win.held_pointer is None
    assert ("btn", ("left", True)) in win_events
    assert win_events[-1] == ("btn", ("left", False))
