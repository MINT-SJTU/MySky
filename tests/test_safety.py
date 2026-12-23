"""Unit tests for `mysky.safety` guardrails: protected windows, Guide mode, loop & takeover."""

from __future__ import annotations

import pathlib
from typing import Any

import pytest

from mysky.config import SafetySettings
from mysky.protocol import ActionKind, DesktopAction, NormCoord
from mysky.safety import SafetyGuard


def test_protected_window_blocks_action() -> None:
    guard = SafetyGuard(SafetySettings(mode="autonomous"))
    verdict = guard.check_action(
        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
        window_title="1Password - Personal Vault",
        frame_digest="abc",
    )
    assert not verdict.allowed
    assert verdict.blocked


def test_guide_mode_permits_only_read_only_actions() -> None:
    guard = SafetyGuard(SafetySettings(mode="guide"))
    click_v = guard.check_action(
        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(100, 100)),
        window_title="Browser",
        frame_digest="f1",
    )
    assert not click_v.allowed and click_v.blocked

    ann_v = guard.check_action(
        DesktopAction(kind=ActionKind.ANNOTATE, target=NormCoord(100, 100), label="Here"),
        window_title="Browser",
        frame_digest="f1",
    )
    assert ann_v.allowed


def test_loop_guard_blocks_repeated_identical_clicks_on_static_screen() -> None:
    guard = SafetyGuard(SafetySettings(mode="autonomous", loop_repeat_limit=3))
    act = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(300, 400))
    assert guard.check_action(act, window_title="App", frame_digest="same").allowed
    assert guard.check_action(act, window_title="App", frame_digest="same").allowed
    third = guard.check_action(act, window_title="App", frame_digest="same")
    assert not third.allowed and third.blocked

    # Screen digest changes -> counter resets.
    assert guard.check_action(act, window_title="App", frame_digest="new-frame").allowed


def test_human_takeover_and_destructive_confirmation() -> None:
    guard = SafetyGuard(SafetySettings(mode="supervised", takeover_mouse_threshold_px=30))
    guard.record_dispatched_pointer((100, 100))
    v = guard.check_action(
        DesktopAction(kind=ActionKind.CLICK, target=NormCoord(200, 200)),
        window_title="Browser",
        frame_digest="f2",
        current_pointer_px=(180, 100),
    )
    assert not v.allowed and v.blocked

    guard.reset_task_state()
    risky = DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "q"))
    denied = guard.check_action(risky, window_title="Browser", frame_digest="f3")
    assert not denied.allowed and denied.requires_confirmation

    approved_guard = SafetyGuard(
        SafetySettings(mode="supervised"), confirm_callback=lambda a, r: True
    )
    assert approved_guard.check_action(risky, window_title="Browser", frame_digest="f3").allowed


def test_model_flagged_destructive_risk_and_os_tab_close_hotkeys() -> None:
    # 1) Model-flagged risk='destructive' gates ANY mutating action (including modal '确定' or
    #    unlabeled red trash-can icons) in supervised mode, while harmless safe clicks proceed.
    seen_confirm: list[tuple[ActionKind, str]] = []

    def _deny(action: DesktopAction, reason: str) -> bool:
        seen_confirm.append((action.kind, reason))
        return False

    guard = SafetyGuard(SafetySettings(mode="supervised"), confirm_callback=_deny)

    safe_confirm_click = DesktopAction(
        kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
    )
    assert guard.check_action(safe_confirm_click, window_title="App", frame_digest="f0").allowed
    assert seen_confirm == []

    for idx, risky_action in enumerate(
        [
            DesktopAction(
                kind=ActionKind.CLICK,
                target=NormCoord(500, 620),
                label="确定",
                risk="destructive",
            ),
            DesktopAction(
                kind=ActionKind.CLICK,
                target=NormCoord(820, 140),
                label="",
                risk="destructive",
            ),
            DesktopAction(
                kind=ActionKind.DOUBLE_CLICK,
                target=NormCoord(300, 400),
                label="删除全部记录",
                risk="destructive",
            ),
            DesktopAction(
                kind=ActionKind.DRAG,
                target=NormCoord(100, 100),
                end_target=NormCoord(900, 900),
                risk="destructive",
            ),
        ]
    ):
        verdict = guard.check_action(risky_action, window_title="App", frame_digest=f"fd-{idx}")
        assert not verdict.allowed
        assert verdict.requires_confirmation
        assert "model-flagged destructive" in verdict.reason
    assert len(seen_confirm) == 4

    # Read-only annotations never require destructive confirmation even if marked destructive.
    ro = DesktopAction(
        kind=ActionKind.ANNOTATE, target=NormCoord(100, 100), label="Trash", risk="destructive"
    )
    assert guard.check_action(ro, window_title="App", frame_digest="f-ro").allowed

    # Autonomous mode bypasses confirmation; supervised with approval executes.
    auto_guard = SafetyGuard(SafetySettings(mode="autonomous"))
    modal_delete = DesktopAction(
        kind=ActionKind.CLICK, target=NormCoord(500, 620), label="确定", risk="destructive"
    )
    assert auto_guard.check_action(modal_delete, window_title="App", frame_digest="fa").allowed
    ok_guard = SafetyGuard(SafetySettings(mode="supervised"), confirm_callback=lambda a, r: True)
    assert ok_guard.check_action(modal_delete, window_title="App", frame_digest="fb").allowed

    # 2) Deterministic OS shortcuts (macOS + Linux/Windows parity) always require confirmation
    #    in supervised mode.
    no_cb_guard = SafetyGuard(SafetySettings(mode="supervised"))
    assert not no_cb_guard.check_action(
        modal_delete, window_title="App", frame_digest="f-sup-force"
    ).allowed
    for keys in (
        ("cmd", "w"),
        ("ctrl", "w"),
        ("ctrl", "q"),
        ("ctrl", "shift", "w"),
        ("cmd", "shift", "backspace"),
        ("shift", "delete"),
    ):
        v = no_cb_guard.check_action(
            DesktopAction(kind=ActionKind.HOTKEY, keys=keys),
            window_title="Browser",
            frame_digest=f"hk-{keys}",
        )
        assert not v.allowed
        assert v.requires_confirmation
        assert "risky hotkey" in v.reason


def test_loop_guard_blocks_repeated_type_text_and_static_scroll() -> None:
    """Issue #15: block consecutive identical type_text (even as frame changes) & static scrolls."""
    from mysky.providers.openai_compat import SYSTEM_PROMPT

    guard = SafetyGuard(SafetySettings(mode="autonomous", loop_repeat_limit=3))

    # 1) Identical consecutive type_text blocks on the 2nd attempt even when frame_digest changes.
    t_act = DesktopAction(kind=ActionKind.TYPE_TEXT, text="今天下午三点开会", replace=False)
    assert guard.check_action(t_act, window_title="TextEdit", frame_digest="f1").allowed
    second = guard.check_action(t_act, window_title="TextEdit", frame_digest="f2")
    assert not second.allowed and second.blocked
    assert "repeated type_text" in second.reason
    assert "今天下午三点开会" not in second.reason  # never echo user text into loop reason

    # An intervening click/hotkey resets the consecutive type_text guard cleanly.
    assert guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("enter",)),
        window_title="TextEdit",
        frame_digest="f3",
    ).allowed
    assert guard.check_action(t_act, window_title="TextEdit", frame_digest="f4").allowed

    # Replace=True loops are also blocked even when caret blink changes frame_digest.
    rep_act = DesktopAction(kind=ActionKind.TYPE_TEXT, text="明天上午十点开会", replace=True)
    assert guard.check_action(rep_act, window_title="TextEdit", frame_digest="r1").allowed
    rep_second = guard.check_action(rep_act, window_title="TextEdit", frame_digest="r2")
    assert not rep_second.allowed and rep_second.blocked

    # 2) Repeated scroll on an unchanged screen blocks at loop_repeat_limit, while real page
    #    scrolling (changing frame_digest) continues unobstructed.
    scroll_down = DesktopAction(kind=ActionKind.SCROLL, delta_y=-3)
    for idx in range(5):
        assert guard.check_action(
            scroll_down, window_title="Browser", frame_digest=f"page-{idx}"
        ).allowed
    assert guard.check_action(scroll_down, window_title="Browser", frame_digest="bottom").allowed
    assert guard.check_action(scroll_down, window_title="Browser", frame_digest="bottom").allowed
    stuck = guard.check_action(scroll_down, window_title="Browser", frame_digest="bottom")
    assert not stuck.allowed and stuck.blocked
    assert "repeated scroll" in stuck.reason

    # 3) SYSTEM_PROMPT explicitly shows both scroll directions, open_app guidance, and done reminder.
    assert '"delta_y":-3' in SYSTEM_PROMPT and '"delta_y":3' in SYSTEM_PROMPT
    assert "Recent actions & receipts" in SYSTEM_PROMPT
    assert "Google Chrome" in SYSTEM_PROMPT


def test_failed_type_text_rollback_allows_retry_without_weakening_repeat_guard() -> None:
    """Issue #8: failed type_text dispatch rolls back loop state so a retry is not falsely blocked."""
    guard = SafetyGuard(SafetySettings(mode="autonomous", loop_repeat_limit=3))
    t_act = DesktopAction(kind=ActionKind.TYPE_TEXT, text="retry payload", replace=False)

    # First attempt fails -> rollback restores loop state -> immediate retry is allowed.
    snap1 = guard.snapshot_loop_state()
    assert guard.check_action(t_act, window_title="Notes", frame_digest="f1").allowed
    guard.rollback_failed_dispatch(t_act, snap1)

    # Retry succeeds (no rollback) -> the next identical type_text is still blocked on attempt 2.
    assert guard.check_action(t_act, window_title="Notes", frame_digest="f2").allowed
    repeat = guard.check_action(t_act, window_title="Notes", frame_digest="f3")
    assert not repeat.allowed and repeat.blocked
    assert "repeated type_text" in repeat.reason

    # Click/scroll on an unchanged screen still trip loop_repeat_limit even if dispatch fails.
    guard.reset_task_state()
    click_act = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(200, 200))
    for _ in range(2):
        snap_c = guard.snapshot_loop_state()
        assert guard.check_action(click_act, window_title="App", frame_digest="same").allowed
        guard.rollback_failed_dispatch(click_act, snap_c)
    stuck_click = guard.check_action(click_act, window_title="App", frame_digest="same")
    assert not stuck_click.allowed and stuck_click.blocked
    assert "repeated click" in stuck_click.reason


def test_loop_guard_blocks_oscillating_scroll_digests_without_false_positive_on_real_scroll() -> (
    None
):
    """R3-P2-1: catch A/B and period-3/4 ping-pong scrolls while allowing continuous real scrolls."""
    scroll_up = DesktopAction(kind=ActionKind.SCROLL, delta_y=4)
    scroll_down = DesktopAction(kind=ActionKind.SCROLL, delta_y=-4)

    # 1) A <-> B ping-pong with screen_changed=None trips loop_guard at step 4 (limit=3).
    guard = SafetyGuard(SafetySettings(mode="autonomous", loop_repeat_limit=3))
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="A").allowed
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="B").allowed
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="A").allowed
    blocked_ab = guard.check_action(scroll_up, window_title="Browser", frame_digest="B")
    assert not blocked_ab.allowed and blocked_ab.blocked
    assert "repeated scroll" in blocked_ab.reason

    # 2) Same A <-> B ping-pong when controller computes adjacent screen_changed=True (A != B).
    guard.reset_loop_state()
    assert guard.check_action(
        scroll_up, window_title="Browser", frame_digest="A", screen_changed=None
    ).allowed
    assert guard.check_action(
        scroll_up, window_title="Browser", frame_digest="B", screen_changed=True
    ).allowed
    assert guard.check_action(
        scroll_up, window_title="Browser", frame_digest="A", screen_changed=True
    ).allowed
    blocked_ab_ctrl = guard.check_action(
        scroll_up, window_title="Browser", frame_digest="B", screen_changed=True
    )
    assert not blocked_ab_ctrl.allowed and blocked_ab_ctrl.blocked
    assert "repeated scroll" in blocked_ab_ctrl.reason

    # 3) Period-4 oscillation (A -> B -> C -> D -> A -> B) also triggers loop_guard cleanly.
    guard.reset_loop_state()
    for d in ("A", "B", "C", "D", "A"):
        assert guard.check_action(scroll_up, window_title="Browser", frame_digest=d).allowed
    blocked_p4 = guard.check_action(scroll_up, window_title="Browser", frame_digest="B")
    assert not blocked_p4.allowed and blocked_p4.blocked

    # 4) Continuous real scrolling (every frame has a distinct digest) never false-triggers.
    guard.reset_loop_state()
    for idx in range(15):
        assert guard.check_action(
            scroll_down,
            window_title="Browser",
            frame_digest=f"scroll-pos-{idx}",
            screen_changed=(None if idx == 0 else True),
        ).allowed

    # 5) Direction change, non-scroll action, and snapshot/restore isolate the digest window.
    guard.reset_loop_state()
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="A").allowed
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="B").allowed
    snap = guard.snapshot_loop_state()
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="A").allowed
    # Restoring snapshot rolls back both count and recent digest window cleanly.
    guard.restore_loop_state(snap)
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="A").allowed
    # Switching direction clears the window -> returning to "A" is allowed fresh.
    assert guard.check_action(scroll_down, window_title="Browser", frame_digest="A").allowed
    # Switching to non-scroll action clears the window cleanly.
    assert guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("tab",)),
        window_title="Browser",
        frame_digest="A",
    ).allowed
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="A").allowed
    assert guard.check_action(scroll_up, window_title="Browser", frame_digest="B").allowed


def test_protected_titles_chinese_and_bundle_id_blocklist(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """R4-P1-1: Chinese protected titles + language-independent macOS bundle_id blocklist."""
    from PIL import Image

    from mysky import ui_server
    from mysky.client.controller import MySkyController
    from mysky.runtime.base import DesktopRuntime, WindowInfo

    # 1) Single source of truth between SafetySettings and ui_server.
    defaults = SafetySettings()
    assert defaults.protected_titles == ui_server._DEFAULT_PROTECTED_TITLES
    for expected_title in (
        "1password",
        "bitwarden",
        "keychain",
        "password",
        "system settings",
        "system preferences",
        "系统设置",
        "系统偏好设置",
        "钥匙串",
        "密码",
    ):
        assert expected_title in defaults.protected_titles

    # 2) MYSKY_PROTECTED_BUNDLE_IDS env override + whitespace-only fallback.
    monkeypatch.setenv("MYSKY_PROTECTED_BUNDLE_IDS", " , , ")
    assert SafetySettings.from_env().protected_bundle_ids == SafetySettings.protected_bundle_ids
    monkeypatch.setenv("MYSKY_PROTECTED_BUNDLE_IDS", "Com.Example.Vault, com.custom.secret.")
    custom_cfg = SafetySettings.from_env()
    assert custom_cfg.protected_bundle_ids == ("com.example.vault", "com.custom.secret.")
    monkeypatch.delenv("MYSKY_PROTECTED_BUNDLE_IDS", raising=False)

    # 3) SafetyGuard title & bundle_id matching (including dot-boundary precision).
    guard = SafetyGuard(SafetySettings(mode="autonomous"))
    for title in ("系统设置", "系统偏好设置", "钥匙串访问", "密码", "System Preferences"):
        assert guard.is_protected_window(title) is True
    for title in ("Google Chrome", "微信", "备忘录", ""):
        assert guard.is_protected_window(title) is False

    for bid in (
        "com.apple.systempreferences",
        "com.apple.systempreferences.Extension",
        "COM.APPLE.SYSTEMPREFERENCES",
        "com.apple.Passwords",
        "com.apple.passwords.helper",
        "com.apple.keychainaccess",
        "com.1password.1password",
        "com.1password.browser-helper",
        "com.agilebits.onepassword",
        "com.agilebits.onepassword.helper",
        "com.agilebits.onepassword7",
        "com.agilebits.onepassword7.helper",
        "com.bitwarden.desktop",
    ):
        assert guard.is_protected_bundle_id(bid) is True, bid
    for bid in (
        "",
        "   ",
        "com.google.Chrome",
        "com.apple.finder",
        "com.apple.systempreferences2",
        "com.1password",
        "com.bitwarden",
    ):
        assert guard.is_protected_bundle_id(bid) is False, bid

    # 4) Controller _window_is_protected, _frame_window_violation, and capture_frame propagation.
    for fg in (
        WindowInfo(title="", app_name="系统设置", owner_name="系统设置", window_id="cgwin:1:1"),
        WindowInfo(title="钥匙串访问", app_name="Keychain", window_id="cgwin:1:2"),
        WindowInfo(title="", app_name="密码", window_id="cgwin:1:3"),
        WindowInfo(
            title="",
            app_name="Systemeinstellungen",
            owner_name="Systemeinstellungen",
            window_id="cgwin:1:4",
            bundle_id="com.apple.systempreferences",
        ),
        WindowInfo(
            title="",
            app_name="Mots de passe",
            owner_name="Mots de passe",
            window_id="cgwin:1:5",
            bundle_id="com.apple.Passwords",
        ),
        WindowInfo(
            title="",
            app_name="VaultApp",
            owner_name="VaultApp",
            window_id="cgwin:1:6",
            bundle_id="com.1password.1password",
        ),
    ):
        assert MySkyController._window_is_protected(guard, fg) is not None, fg

    safe_win = WindowInfo(
        title="New Tab",
        app_name="Google Chrome",
        owner_name="Google Chrome",
        window_id="cgwin:300:1",
        bundle_id="com.google.Chrome",
    )
    assert MySkyController._window_is_protected(guard, safe_win) is None

    class _SeqRuntime(DesktopRuntime):
        def __init__(self, seq: list[WindowInfo]) -> None:
            self._seq = list(seq)

        def screen_size(self) -> tuple[int, int]:
            return (64, 48)

        def capture_image(self) -> Image.Image:
            return Image.new("RGB", (64, 48), (120, 140, 160))

        def foreground_window(self) -> WindowInfo:
            return self._seq.pop(0) if len(self._seq) > 1 else self._seq[0]

        def pointer_position(self) -> tuple[int, int] | None:
            return (10, 10)

        def dispatch(self, action: DesktopAction, action_id: str) -> Any:
            raise AssertionError("not used")

    # 4a) Protected pre-capture bundle_id or post-capture bundle_id blocks frame.
    prot_sys_de = WindowInfo(
        title="",
        app_name="Systemeinstellungen",
        owner_name="Systemeinstellungen",
        window_id="cgwin:800:1",
        bundle_id="com.apple.systempreferences",
    )
    prot_pw_fr = WindowInfo(
        title="",
        app_name="Mots de passe",
        owner_name="Mots de passe",
        window_id="cgwin:801:1",
        bundle_id="com.apple.Passwords",
    )
    prot_zh = WindowInfo(
        title="",
        app_name="系统设置",
        owner_name="系统设置",
        window_id="cgwin:802:1",
        bundle_id="",
    )
    for pre_w, post_w in (
        (prot_sys_de, safe_win),
        (safe_win, prot_pw_fr),
        (prot_zh, prot_zh),
    ):
        rt = _SeqRuntime([pre_w, post_w])
        frame = rt.capture_frame(1)
        assert frame.pre_window_bundle_id == pre_w.bundle_id
        assert frame.window_bundle_id == post_w.bundle_id
        assert (
            MySkyController._frame_window_violation(guard, frame)
            == MySkyController._PROTECTED_FOREGROUND
        )

        rt2 = _SeqRuntime([pre_w, post_w])
        frame2 = rt2.capture_if_changed(2, last_digest="", force=True)
        assert frame2 is not None
        assert frame2.pre_window_bundle_id == pre_w.bundle_id
        assert frame2.window_bundle_id == post_w.bundle_id
        assert (
            MySkyController._frame_window_violation(guard, frame2)
            == MySkyController._PROTECTED_FOREGROUND
        )

    # 4b) Non-protected window captures cleanly with bundle_id populated.
    ok_frame = _SeqRuntime([safe_win, safe_win]).capture_frame(3)
    assert ok_frame.pre_window_bundle_id == "com.google.Chrome"
    assert ok_frame.window_bundle_id == "com.google.Chrome"
    assert MySkyController._frame_window_violation(guard, ok_frame) is None


def test_issue23_loop_guard_blocks_repeated_hotkey_on_unchanged_screen_only() -> None:
    """Issue #23: block repeated identical hotkeys on static screen; allow when screen changes."""
    guard = SafetyGuard(SafetySettings(mode="autonomous", loop_repeat_limit=3))

    # 1) Repeating `esc` on an unchanged screen trips loop_repeat_limit on the 3rd attempt.
    esc = DesktopAction(kind=ActionKind.HOTKEY, keys=("esc",))
    assert guard.check_action(esc, window_title="Browser", frame_digest="static-1").allowed
    assert guard.check_action(esc, window_title="Browser", frame_digest="static-1").allowed
    blocked = guard.check_action(esc, window_title="Browser", frame_digest="static-1")
    assert not blocked.allowed and blocked.blocked
    assert blocked.reason == "Loop guard triggered: repeated hotkey esc on unchanged screen"

    # 2) Alias drift (`escape` vs `esc` vs `ESC`) shares canonical loop signature and still trips.
    guard.reset_loop_state()
    assert guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("escape",)),
        window_title="Browser",
        frame_digest="static-2",
    ).allowed
    assert guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("ESC",)),
        window_title="Browser",
        frame_digest="static-2",
    ).allowed
    alias_blocked = guard.check_action(esc, window_title="Browser", frame_digest="static-2")
    assert not alias_blocked.allowed and alias_blocked.blocked
    assert "repeated hotkey esc" in alias_blocked.reason

    # 3) Multi-key combos with permuted modifier order share canonical loop signature.
    guard.reset_loop_state()
    assert guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "shift", "t")),
        window_title="Browser",
        frame_digest="static-3",
    ).allowed
    assert guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("shift", "command", "t")),
        window_title="Browser",
        frame_digest="static-3",
    ).allowed
    combo_blocked = guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "shift", "t")),
        window_title="Browser",
        frame_digest="static-3",
    )
    assert not combo_blocked.allowed and combo_blocked.blocked
    assert combo_blocked.reason == (
        "Loop guard triggered: repeated hotkey cmd+shift+t on unchanged screen"
    )

    # 4) Legitimate repeated hotkeys where screen digest changes every step stay ALLOWED.
    guard.reset_loop_state()
    down = DesktopAction(kind=ActionKind.HOTKEY, keys=("down",))
    for idx in range(6):
        assert guard.check_action(down, window_title="Editor", frame_digest=f"line-{idx}").allowed

    # 5) Different hotkeys on the same unchanged screen reset the counter cleanly.
    guard.reset_loop_state()
    assert guard.check_action(esc, window_title="Editor", frame_digest="same").allowed
    assert guard.check_action(esc, window_title="Editor", frame_digest="same").allowed
    assert guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("tab",)),
        window_title="Editor",
        frame_digest="same",
    ).allowed
    assert guard.check_action(esc, window_title="Editor", frame_digest="same").allowed

    # 6) Failed hotkey dispatch does NOT roll back loop state; snapshot/restore DOES;
    #    invalid hotkey fails fast without perturbing existing hotkey loop count.
    guard.reset_loop_state()
    snap = guard.snapshot_loop_state()
    assert guard.check_action(esc, window_title="Editor", frame_digest="fail-1").allowed
    guard.rollback_failed_dispatch(esc, snap)
    bad = guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "shift")),
        window_title="Editor",
        frame_digest="fail-1",
    )
    assert not bad.allowed and bad.blocked
    assert "Invalid hotkey specification" in bad.reason
    assert guard.check_action(esc, window_title="Editor", frame_digest="fail-1").allowed
    snap_before_3rd = guard.snapshot_loop_state()
    third_blocked = guard.check_action(esc, window_title="Editor", frame_digest="fail-1")
    assert not third_blocked.allowed and third_blocked.blocked
    guard.restore_loop_state(snap_before_3rd)
    assert guard.check_action(esc, window_title="Editor", frame_digest="changed").allowed


def test_two_tier_window_protection_toggles_and_env_parsing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two-tier sensitive-window toggles preserve defaults and isolate System Settings."""
    from mysky.config import (
        DEFAULT_CREDENTIAL_PROTECTED_BUNDLE_IDS,
        DEFAULT_CREDENTIAL_PROTECTED_TITLES,
        DEFAULT_SYSTEM_SETTINGS_PROTECTED_BUNDLE_IDS,
        DEFAULT_SYSTEM_SETTINGS_PROTECTED_TITLES,
        AppSettings,
    )

    monkeypatch.delenv("MYSKY_PROTECT_SENSITIVE_WINDOWS", raising=False)
    monkeypatch.delenv("MYSKY_PROTECT_SYSTEM_SETTINGS", raising=False)
    monkeypatch.delenv("MYSKY_PROTECTED_TITLES", raising=False)
    monkeypatch.delenv("MYSKY_PROTECTED_BUNDLE_IDS", raising=False)

    # 1) Single-source-of-truth partitions compose the exact backward-compatible defaults.
    default_app = AppSettings()
    assert default_app.safety.protect_sensitive_windows is True
    assert default_app.safety.protect_system_settings is True
    assert default_app.safety.protected_titles == (
        *DEFAULT_CREDENTIAL_PROTECTED_TITLES,
        *DEFAULT_SYSTEM_SETTINGS_PROTECTED_TITLES,
    )
    assert default_app.safety.protected_bundle_ids == (
        *DEFAULT_CREDENTIAL_PROTECTED_BUNDLE_IDS,
        *DEFAULT_SYSTEM_SETTINGS_PROTECTED_BUNDLE_IDS,
    )

    default_guard = SafetyGuard(default_app.safety)
    for title in (
        "System Settings",
        "System Preferences",
        "系统设置",
        "系统偏好设置",
        "1Password - Vault",
        "Keychain Access",
        "钥匙串访问",
        "密码",
    ):
        assert default_guard.is_protected_window(title) is True, title
    for bid in (
        "com.apple.systempreferences",
        "com.apple.systempreferences.Extension",
        "com.apple.passwords",
        "com.apple.keychainaccess",
        "com.1password.1password",
        "com.bitwarden.desktop",
    ):
        assert default_guard.is_protected_bundle_id(bid) is True, bid

    # 2) Tier 2: protect_system_settings=False unlocks System Settings while keeping
    #    credentials and custom user titles protected.
    sys_open_guard = SafetyGuard(
        SafetySettings(
            mode="autonomous",
            protect_sensitive_windows=True,
            protect_system_settings=False,
            protected_titles=(*SafetySettings.protected_titles, "bank"),
        )
    )
    for allowed_title in (
        "System Settings",
        "System Preferences",
        "系统设置",
        "系统偏好设置",
        "System Settings - General",
    ):
        assert sys_open_guard.is_protected_window(allowed_title) is False, allowed_title
    for allowed_bid in (
        "com.apple.systempreferences",
        "com.apple.systempreferences.Extension",
        "COM.APPLE.SYSTEMPREFERENCES",
    ):
        assert sys_open_guard.is_protected_bundle_id(allowed_bid) is False, allowed_bid

    for blocked_title in (
        "1Password - Personal",
        "Bitwarden",
        "Keychain Access",
        "Passwords",
        "钥匙串访问",
        "密码",
        "My Bank Portal",
    ):
        assert sys_open_guard.is_protected_window(blocked_title) is True, blocked_title
    for blocked_bid in (
        "com.apple.passwords",
        "com.apple.passwords.helper",
        "com.apple.keychainaccess",
        "com.1password.1password",
        "com.agilebits.onepassword",
        "com.agilebits.onepassword7",
        "com.bitwarden.desktop",
    ):
        assert sys_open_guard.is_protected_bundle_id(blocked_bid) is True, blocked_bid

    click = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500))
    assert sys_open_guard.check_action(click, window_title="系统设置", frame_digest="s1").allowed
    assert sys_open_guard.check_action(
        click, window_title="System Settings", frame_digest="s2"
    ).allowed
    pw_verdict = sys_open_guard.check_action(
        click, window_title="1Password - Personal", frame_digest="s3"
    )
    assert not pw_verdict.allowed and pw_verdict.blocked

    # 3) Tier 1: protect_sensitive_windows=False disables ALL title & bundle-id blocking
    #    even when protect_system_settings=True and custom patterns are configured.
    for sys_flag in (True, False):
        all_off_guard = SafetyGuard(
            SafetySettings(
                mode="supervised",
                protect_sensitive_windows=False,
                protect_system_settings=sys_flag,
                protected_titles=(*SafetySettings.protected_titles, "bank"),
                protected_bundle_ids=(*SafetySettings.protected_bundle_ids, "com.example.vault"),
            )
        )
        for title in (
            "1Password - Personal",
            "Keychain Access",
            "密码",
            "System Settings",
            "系统设置",
            "My Bank Portal",
        ):
            assert all_off_guard.is_protected_window(title) is False, title
        for bid in (
            "com.apple.systempreferences",
            "com.apple.passwords",
            "com.apple.keychainaccess",
            "com.1password.1password",
            "com.bitwarden.desktop",
            "com.example.vault",
        ):
            assert all_off_guard.is_protected_bundle_id(bid) is False, bid

        assert all_off_guard.check_action(
            click, window_title="1Password - Personal", frame_digest="a1"
        ).allowed
        # Non-window safety invariants (e.g. supervised destructive confirmation) stay active.
        risky_v = all_off_guard.check_action(
            DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "q")),
            window_title="1Password - Personal",
            frame_digest="a2",
        )
        assert not risky_v.allowed and risky_v.requires_confirmation

    # 4) Environment variable parsing for both booleans.
    assert SafetySettings.from_env().protect_sensitive_windows is True
    assert SafetySettings.from_env().protect_system_settings is True

    for raw_false in ("false", "0", "no", "off", "FALSE"):
        monkeypatch.setenv("MYSKY_PROTECT_SENSITIVE_WINDOWS", raw_false)
        monkeypatch.setenv("MYSKY_PROTECT_SYSTEM_SETTINGS", raw_false)
        env_cfg = AppSettings.from_env()
        assert env_cfg.safety.protect_sensitive_windows is False
        assert env_cfg.safety.protect_system_settings is False

    for raw_true in ("true", "1", "yes", "on", "TRUE"):
        monkeypatch.setenv("MYSKY_PROTECT_SENSITIVE_WINDOWS", raw_true)
        monkeypatch.setenv("MYSKY_PROTECT_SYSTEM_SETTINGS", raw_true)
        env_cfg = AppSettings.from_env()
        assert env_cfg.safety.protect_sensitive_windows is True
        assert env_cfg.safety.protect_system_settings is True

    monkeypatch.setenv("MYSKY_PROTECT_SENSITIVE_WINDOWS", "1")
    monkeypatch.setenv("MYSKY_PROTECT_SYSTEM_SETTINGS", "0")
    mixed = SafetySettings.from_env()
    assert mixed.protect_sensitive_windows is True
    assert mixed.protect_system_settings is False

    # 5) Atomic hot-update via update_window_protection preserves loop state.
    hot_guard = SafetyGuard(SafetySettings(mode="autonomous", loop_repeat_limit=3))
    assert hot_guard.check_action(click, window_title="Browser", frame_digest="same").allowed
    assert hot_guard.is_protected_window("系统设置") is True
    hot_guard.update_window_protection(protect_system_settings=False)
    assert hot_guard.is_protected_window("系统设置") is False
    assert hot_guard.is_protected_window("1Password") is True
    assert hot_guard.check_action(click, window_title="Browser", frame_digest="same").allowed
    # 3rd identical click on unchanged screen still trips loop guard after hot-update.
    third = hot_guard.check_action(click, window_title="Browser", frame_digest="same")
    assert not third.allowed and third.blocked


def test_controller_respects_two_tier_window_protection_and_live_hot_sync() -> None:
    """Controller window/frame/AX checks honor both protection toggles and live hot-updates."""
    from mysky.client.controller import MySkyController
    from mysky.config import AppSettings
    from mysky.runtime.base import WindowInfo
    from mysky.runtime.virtual import VirtualDesktopRuntime

    sys_zh = WindowInfo(
        title="通用",
        app_name="系统设置",
        owner_name="系统设置",
        window_id="cgwin:10:1",
        bundle_id="com.apple.systempreferences",
    )
    sys_de = WindowInfo(
        title="Allgemein",
        app_name="Systemeinstellungen",
        owner_name="Systemeinstellungen",
        window_id="cgwin:11:1",
        bundle_id="com.apple.systempreferences",
    )
    one_pw = WindowInfo(
        title="Vault",
        app_name="1Password",
        owner_name="1Password",
        window_id="cgwin:12:1",
        bundle_id="com.1password.1password",
    )

    class _FixedWindowRuntime(VirtualDesktopRuntime):
        def __init__(self, fg: WindowInfo) -> None:
            super().__init__(window_title=fg.title or fg.app_name, window_id=fg.window_id)
            self._fg = fg

        def foreground_window(self) -> WindowInfo:
            return self._fg

    rt = _FixedWindowRuntime(sys_zh)
    ctrl = MySkyController(rt, AppSettings(safety=SafetySettings(mode="autonomous")))

    # Default: both System Settings and 1Password are protected.
    sys_frame = rt.capture_frame(1)
    assert MySkyController._window_is_protected(ctrl.guard, sys_zh) is not None
    assert MySkyController._window_is_protected(ctrl.guard, sys_de) is not None
    assert MySkyController._window_is_protected(ctrl.guard, one_pw) is not None
    assert (
        MySkyController._frame_window_violation(ctrl.guard, sys_frame)
        == MySkyController._PROTECTED_FOREGROUND
    )
    assert (
        rt.capture_ax_tree(
            sys_frame,
            is_protected_title=ctrl.guard.is_protected_window,
            is_protected_bundle_id=ctrl.guard.is_protected_bundle_id,
        )
        == ""
    )

    # Live hot-update: disable only System Settings protection -> System Settings allowed,
    # 1Password still blocked, and AX tree extraction works on System Settings.
    ctrl.set_window_protection(protect_sensitive_windows=True, protect_system_settings=False)
    assert ctrl.settings.safety.protect_system_settings is False
    assert MySkyController._window_is_protected(ctrl.guard, sys_zh) is None
    assert MySkyController._window_is_protected(ctrl.guard, sys_de) is None
    assert MySkyController._frame_window_violation(ctrl.guard, sys_frame) is None
    assert MySkyController._validate_live_window(ctrl.guard, sys_zh) is None
    assert MySkyController._window_is_protected(ctrl.guard, one_pw) is not None
    ax_out = rt.capture_ax_tree(
        sys_frame,
        is_protected_title=ctrl.guard.is_protected_window,
        is_protected_bundle_id=ctrl.guard.is_protected_bundle_id,
    )
    assert "CONFIRM" in ax_out

    # Live hot-update: disable master switch -> 1Password is also unblocked.
    ctrl.set_window_protection(protect_sensitive_windows=False, protect_system_settings=True)
    assert MySkyController._window_is_protected(ctrl.guard, one_pw) is None
    assert MySkyController._window_is_protected(ctrl.guard, sys_zh) is None

    # Live hot-update: re-enable both -> protection resumes immediately.
    ctrl.set_window_protection(protect_sensitive_windows=True, protect_system_settings=True)
    assert MySkyController._window_is_protected(ctrl.guard, sys_zh) is not None
    assert MySkyController._window_is_protected(ctrl.guard, one_pw) is not None


@pytest.mark.asyncio
async def test_legacy_positional_safety_settings_constructor_blocks_through_controller() -> None:
    """P1-2 regression: legacy positional SafetySettings(...) preserves field semantics end-to-end."""
    import asyncio
    import inspect
    from dataclasses import replace

    import uvicorn

    from mysky.client.controller import MySkyController
    from mysky.config import AppSettings
    from mysky.gateway import create_gateway_app
    from mysky.providers import ScriptedPlanner
    from mysky.runtime.base import WindowInfo
    from mysky.runtime.virtual import VirtualDesktopRuntime

    sig = inspect.signature(SafetySettings)
    params = list(sig.parameters.values())
    assert [p.name for p in params[:7]] == [
        "mode",
        "protected_titles",
        "protected_bundle_ids",
        "loop_repeat_limit",
        "takeover_mouse_threshold_px",
        "max_steps",
        "noop_settle_limit",
    ]
    assert sig.parameters["protect_sensitive_windows"].kind is inspect.Parameter.KEYWORD_ONLY
    assert sig.parameters["protect_system_settings"].kind is inspect.Parameter.KEYWORD_ONLY

    cases: list[tuple[SafetySettings, str, str]] = [
        (SafetySettings("supervised", ()), "General", "com.apple.passwords"),
        (SafetySettings("supervised", ("payroll",)), "Payroll", ""),
        (SafetySettings("supervised", (), ("com.example.vault",)), "General", "com.example.vault"),
    ]
    for policy, title, bid in cases:
        assert policy.protect_sensitive_windows is True
        assert policy.protect_system_settings is True

        class _PosRuntime(VirtualDesktopRuntime):
            def __init__(self, win_title: str, bundle_id: str) -> None:
                super().__init__(window_title=win_title)
                self._bundle_id = bundle_id

            def foreground_window(self) -> WindowInfo:
                return replace(super().foreground_window(), bundle_id=self._bundle_id)

        rt = _PosRuntime(title, bid)
        planner = ScriptedPlanner()
        gw_app = create_gateway_app(AppSettings(), planner=planner)
        gw_server = uvicorn.Server(
            uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error")
        )
        gw_task = asyncio.create_task(gw_server.serve())
        while not gw_server.started:
            await asyncio.sleep(0.01)
        try:
            gw_port = gw_server.servers[0].sockets[0].getsockname()[1]
            ctrl = MySkyController(
                rt,
                AppSettings(safety=policy, gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session"),
            )
            res = await ctrl.run_goal("Click confirm")
            assert not res.completed
            assert "protected" in res.reason.lower()
            assert len(planner.seen_turns) == 0
            assert rt.buttons[0].clicked_count == 0
        finally:
            gw_server.should_exit = True
            await gw_task


@pytest.mark.asyncio
async def test_reenabling_window_protection_during_ax_capture_blocks_frame_push_and_turn_request(
    tmp_path: pathlib.Path,
) -> None:
    """P1-1 regression: re-enabling protection mid-AX capture leaks 0 frame.push, 0 turn.request, 0 clicks."""
    import asyncio
    import json
    import threading
    import time
    from dataclasses import replace

    import httpx
    import uvicorn

    from mysky.audio import MockASRBackend
    from mysky.config import AppSettings
    from mysky.gateway import create_gateway_app
    from mysky.providers import ScriptedPlanner
    from mysky.runtime.base import WindowInfo
    from mysky.runtime.virtual import VirtualDesktopRuntime
    from mysky.ui_server import UI_TOKEN_HEADER, create_ui_app

    async def _run_ax_race(
        *,
        case_name: str,
        initial_patch: dict[str, Any],
        tighten_patch: dict[str, Any],
        title: str,
        bundle_id: str,
        mode: str,
    ) -> None:
        arrived = threading.Event()
        release = threading.Event()
        seen_pushes: list[dict[str, Any]] = []
        seen_turns: list[dict[str, Any]] = []

        class _RaceRuntime(VirtualDesktopRuntime):
            def foreground_window(self) -> WindowInfo:
                return replace(super().foreground_window(), bundle_id=bundle_id)

            def capture_ax_tree(self, *args: Any, **kwargs: Any) -> str:
                if mode == "ax_early":
                    arrived.set()
                    release.wait(3.0)
                val = super().capture_ax_tree(*args, **kwargs)
                if mode == "ax_late":
                    arrived.set()
                    release.wait(3.0)
                elif mode == "ax_delay_50ms":
                    arrived.set()
                    time.sleep(0.050)
                    return val or "AXButton DemoMarker"
                return val

        rt = _RaceRuntime(window_title=title)
        gw_app = create_gateway_app(AppSettings(), planner=ScriptedPlanner())

        async def _observe_gateway(scope: Any, receive: Any, send: Any) -> None:
            async def _wrapped_recv() -> Any:
                msg = await receive()
                if msg.get("text"):
                    parsed = json.loads(msg["text"])
                    if parsed.get("type") == "frame.push":
                        seen_pushes.append(parsed)
                    elif parsed.get("type") == "turn.request":
                        seen_turns.append(parsed)
                return msg

            await gw_app(scope, _wrapped_recv, send)

        gw_server = uvicorn.Server(
            uvicorn.Config(_observe_gateway, host="127.0.0.1", port=0, log_level="error")
        )
        gw_task = asyncio.create_task(gw_server.serve())
        while not gw_server.started:
            await asyncio.sleep(0.01)
        try:
            gw_port = gw_server.servers[0].sockets[0].getsockname()[1]
            ui_cfg = replace(
                AppSettings(),
                gateway=replace(AppSettings().gateway, max_fps=15.0),
                gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
                safety=replace(AppSettings().safety, mode="autonomous", max_steps=4),
            )
            ui_app = create_ui_app(
                ui_cfg,
                virtual_runtime=True,
                runtime_factory=lambda: rt,
                state_dir=tmp_path / case_name,
                ui_token="tok-ax-race",
                local_asr=MockASRBackend(["ok"]),
            )
            hub = ui_app.state.mysky_ui_hub
            store = ui_app.state.mysky_ui_store
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=ui_app),
                base_url="http://127.0.0.1:8000",
                headers={UI_TOKEN_HEADER: "tok-ax-race"},
                trust_env=False,
            ) as client:
                r0 = await client.put(
                    "/api/settings",
                    json={
                        "expected_revision": store.get().revision,
                        "use_ax_tree": True,
                        **initial_patch,
                    },
                )
                assert r0.status_code == 200
                assert await hub.start_goal("Click confirm") is True
                assert await asyncio.to_thread(arrived.wait, 3.0) is True
                if mode == "ax_delay_50ms":
                    await asyncio.sleep(0.005)
                try:
                    r1 = await client.put(
                        "/api/settings",
                        json={"expected_revision": store.get().revision, **tighten_patch},
                    )
                    assert r1.status_code == 200
                    active_ctrl = hub._controller
                    assert active_ctrl is not None
                    g = active_ctrl.guard
                    assert g.is_protected_window(title) or g.is_protected_bundle_id(bundle_id)
                finally:
                    release.set()
                assert hub._task is not None
                await asyncio.wait_for(hub._task, timeout=5.0)
                assert seen_pushes == [], f"{case_name}: leaked frame.push: {len(seen_pushes)}"
                assert seen_turns == [], f"{case_name}: leaked turn.request: {len(seen_turns)}"
                assert rt.buttons[0].clicked_count == 0
                assert any(
                    ev.get("kind") == "run.end" and "protected" in str(ev.get("reason", "")).lower()
                    for ev in hub.traces_list()
                )
            await hub.close()
        finally:
            gw_server.should_exit = True
            await gw_task

    await _run_ax_race(
        case_name="master_ax_early",
        initial_patch={"protect_sensitive_windows": False},
        tighten_patch={"protect_sensitive_windows": True},
        title="General",
        bundle_id="com.apple.passwords",
        mode="ax_early",
    )
    await _run_ax_race(
        case_name="master_ax_late",
        initial_patch={"protect_sensitive_windows": False},
        tighten_patch={"protect_sensitive_windows": True},
        title="General",
        bundle_id="com.apple.passwords",
        mode="ax_late",
    )
    await _run_ax_race(
        case_name="sys_ax_late",
        initial_patch={"protect_system_settings": False},
        tighten_patch={"protect_system_settings": True},
        title="General",
        bundle_id="com.apple.systempreferences",
        mode="ax_late",
    )
    await _run_ax_race(
        case_name="titles_ax_late",
        initial_patch={"protected_titles": ["other"]},
        tighten_patch={"protected_titles": ["payroll"]},
        title="Payroll",
        bundle_id="",
        mode="ax_late",
    )
    await _run_ax_race(
        case_name="sys_ax_delay_50ms",
        initial_patch={"protect_system_settings": False},
        tighten_patch={"protect_system_settings": True},
        title="General",
        bundle_id="com.apple.systempreferences",
        mode="ax_delay_50ms",
    )

    # Direct atomic check on _ws_send_frame_push under ws_send_lock.
    from mysky.client.controller import MySkyController, _GoalLoopState, _RunToken

    class _DummyWs:
        def __init__(self) -> None:
            self.sent: list[str] = []

        async def send(self, data: str) -> None:
            self.sent.append(data)

    class _ProtBundleRt(VirtualDesktopRuntime):
        def foreground_window(self) -> WindowInfo:
            return replace(super().foreground_window(), bundle_id="com.apple.passwords")

    rt_direct = _ProtBundleRt(window_title="General")
    ctrl_direct = MySkyController(
        rt_direct,
        AppSettings(safety=SafetySettings(mode="autonomous", protect_sensitive_windows=False)),
    )
    frame_direct = rt_direct.capture_frame(1)
    frame_direct.ax_tree = "[e1] button CONFIRM"
    ctrl_direct.set_window_protection(protect_sensitive_windows=True, protect_system_settings=True)
    tok = _RunToken(1, asyncio.get_running_loop(), guard=ctrl_direct.guard)
    st = _GoalLoopState(goal="g", token=tok, guard=ctrl_direct.guard, platform_os="darwin")
    ws_direct = _DummyWs()
    err = await ctrl_direct._ws_send_frame_push(ws_direct, st, frame_direct, trigger="active")
    assert err == MySkyController._PROTECTED_FOREGROUND
    assert ws_direct.sent == []
    assert st.last_pushed_digest == ""
    assert st.wait_screen_changed is False
    assert frame_direct.ax_tree == ""

    # Passive WAIT frame push blocked under ws_send_lock must leave BOTH last_pushed_digest
    # and wait_screen_changed untouched.
    frame_passive = rt_direct.capture_frame(2)
    err_passive = await ctrl_direct._ws_send_frame_push(
        ws_direct, st, frame_passive, trigger="passive", mark_wait_changed=True
    )
    assert err_passive == MySkyController._PROTECTED_FOREGROUND
    assert ws_direct.sent == []
    assert st.last_pushed_digest == ""
    assert st.wait_screen_changed is False

    # Contended ws_send_lock race on turn.request: protection is re-enabled while another
    # coroutine holds ws_send_lock; once acquired, _ws_send_turn_request must abort with 0 sends.
    ctrl_direct.set_window_protection(protect_sensitive_windows=False, protect_system_settings=True)
    frame_turn = rt_direct.capture_frame(3)
    frame_turn.ax_tree = "[e1] AX_SECRET_TOKEN"
    tok2 = _RunToken(2, asyncio.get_running_loop(), guard=ctrl_direct.guard)
    st2 = _GoalLoopState(goal="g", token=tok2, guard=ctrl_direct.guard, platform_os="darwin")
    ws_turn = _DummyWs()

    await st2.ws_send_lock.acquire()
    turn_task = asyncio.create_task(
        ctrl_direct._ws_send_turn_request(
            ws_turn,
            st2,
            frame_turn,
            {
                "type": "turn.request",
                "revision": st2.revision,
                "frame_seq": 3,
                "platform_os": "darwin",
            },
        )
    )
    await asyncio.sleep(0)
    assert not turn_task.done()
    ctrl_direct.set_window_protection(protect_sensitive_windows=True, protect_system_settings=True)
    st2.ws_send_lock.release()
    turn_err = await turn_task
    assert turn_err == MySkyController._PROTECTED_FOREGROUND
    assert ws_turn.sent == []
    assert frame_turn.ax_tree == ""


@pytest.mark.asyncio
async def test_window_protection_tightening_evicts_duplex_kv_via_revision_reset() -> None:
    """Option B: tightening protection evicts duplex KV/frames seamlessly via `goal.set(rev+1)`."""
    import asyncio
    from dataclasses import replace

    import uvicorn

    from mysky.client.controller import MySkyController
    from mysky.config import AppSettings, AxTreeSettings, DuplexSettings, GatewaySettings
    from mysky.duplex.realtime_adapter import RealtimeDuplexPlanner
    from mysky.gateway.server import create_gateway_app
    from mysky.protocol import ExecutionReceipt
    from mysky.providers.base import PlannerResult, TurnContext, VisionPlanner
    from mysky.runtime.base import WindowInfo
    from mysky.runtime.virtual import VirtualDesktopRuntime

    # 1) _is_window_protection_tightened detects every tightening and ignores relaxations.
    base_s = SafetySettings(
        protect_sensitive_windows=True,
        protect_system_settings=True,
        protected_titles=("1password", "system settings"),
    )
    off_s = replace(base_s, protect_sensitive_windows=False, protect_system_settings=False)
    nosys_s = replace(base_s, protect_system_settings=False)
    assert MySkyController._is_window_protection_tightened(base_s, nosys_s) is False
    assert MySkyController._is_window_protection_tightened(base_s, off_s) is False
    assert MySkyController._is_window_protection_tightened(off_s, nosys_s) is True
    assert MySkyController._is_window_protection_tightened(nosys_s, base_s) is True
    assert (
        MySkyController._is_window_protection_tightened(
            nosys_s, replace(nosys_s, protected_titles=("1PASSWORD", "system settings", "Payroll"))
        )
        is True
    )
    assert (
        MySkyController._is_window_protection_tightened(
            nosys_s, replace(nosys_s, protected_titles=("1password",))
        )
        is False
    )

    # 2) RealtimeDuplexPlanner.on_revision_reset evicts pending video rings, utterance cache,
    #    AND the persistent upstream session (model KV cache).
    duplex_planner = RealtimeDuplexPlanner(DuplexSettings())
    evicted_ws: list[str] = []

    class _FakeWs:
        async def close(self, code: int = 1000) -> None:
            evicted_ws.append(f"closed:{code}")

    class _FakePersistentSession:
        def __init__(self) -> None:
            self.closed = False
            self.in_flight = True
            self.ws: Any = _FakeWs()

    editor_rt = VirtualDesktopRuntime(window_title="Notes")
    f_secret = editor_rt.capture_frame(1)
    assert await duplex_planner.push_video_frame("sess-kv", f_secret) is True
    fake_sess = _FakePersistentSession()
    duplex_planner._sessions["sess-kv"] = fake_sess  # type: ignore[assignment]
    duplex_planner.on_revision_reset("sess-kv", 2)
    await asyncio.sleep(0.01)
    assert "sess-kv" not in duplex_planner._pending_video_rings
    assert "sess-kv" not in duplex_planner._sessions
    assert fake_sess.closed is True
    assert fake_sess.ws is None
    assert evicted_ws == ["closed:1000"]

    # 3) Live gateway + controller: Password frame pushed while protection is OFF -> switch to
    #    Editor + re-enable protection -> seamless `goal.set(rev+1)` resets gateway + calls
    #    `on_revision_reset`, never leaks Password on rev+1, and completes task on Editor!
    rev1_plan_entered = asyncio.Event()
    rev1_plan_release = asyncio.Event()

    class _SwitchableRuntime(VirtualDesktopRuntime):
        def __init__(self) -> None:
            super().__init__(window_title="Vault", window_id="cgwin:80:1")
            self.fg = WindowInfo(
                title="Vault",
                app_name="1Password",
                owner_name="1Password",
                window_id="cgwin:80:1",
                bundle_id="com.1password.1password",
                readable=True,
            )
            self.password_clicks = 0
            self.editor_clicks = 0

        def foreground_window(self) -> WindowInfo:
            return self.fg

        def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
            if action.kind is ActionKind.CLICK:
                if self.fg.bundle_id == "com.1password.1password":
                    self.password_clicks += 1
                else:
                    self.editor_clicks += 1
            return super().dispatch(action, action_id)

    class _KvTrackingPlanner(VisionPlanner):
        model_name = "kv-tracking-planner"

        def __init__(self) -> None:
            self.resets: list[tuple[str, int]] = []
            self.seen_plans: list[tuple[int, str]] = []
            self.pushed_stream_titles: list[str] = []

        def supports_persistent_stream(self) -> bool:
            return True

        def on_revision_reset(self, session_id: str, revision: int) -> None:
            self.resets.append((session_id, revision))

        async def push_video_frame(self, session_id: str, frame: Any) -> bool:
            _ = session_id
            self.pushed_stream_titles.append(frame.window_title)
            return True

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            self.seen_plans.append((ctx.revision, ctx.frame.window_title))
            if ctx.revision == 1:
                rev1_plan_entered.set()
                await asyncio.wait_for(rev1_plan_release.wait(), timeout=5.0)
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.WAIT, duration_ms=100),
                    latency_ms=1.0,
                    model=self.model_name,
                )
            if ctx.step == 1:
                return PlannerResult(
                    action=DesktopAction(
                        kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                    ),
                    latency_ms=1.0,
                    model=self.model_name,
                )
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.DONE, reason="editor_done"),
                latency_ms=1.0,
                model=self.model_name,
            )

    planner = _KvTrackingPlanner()
    gw_cfg = AppSettings(
        gateway=GatewaySettings(host="127.0.0.1", port=0, max_fps=15.0),
        duplex=DuplexSettings(persistent_session=True, video_stream_fps=0.0),
        safety=SafetySettings(mode="autonomous", max_steps=6),
    )
    gw_app = create_gateway_app(gw_cfg, planner=planner)
    gw_server = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_server.serve())
    while not gw_server.started:
        await asyncio.sleep(0.01)
    gw_port = gw_server.servers[0].sockets[0].getsockname()[1]

    try:
        rt = _SwitchableRuntime()
        ctrl = MySkyController(
            rt,
            AppSettings(
                gateway=GatewaySettings(max_fps=15.0),
                safety=SafetySettings(
                    mode="autonomous",
                    max_steps=6,
                    protect_sensitive_windows=False,
                    protect_system_settings=False,
                ),
                ax_tree=AxTreeSettings(enabled=False),
            ),
        )
        run_task = asyncio.create_task(
            ctrl.run_goal("Finish editor task", gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session")
        )
        await asyncio.wait_for(rev1_plan_entered.wait(), timeout=3.0)
        # Switch to safe Editor and re-enable protection while rev=1 plan is in flight!
        rt.fg = WindowInfo(
            title="Notes",
            app_name="Notes",
            owner_name="Notes",
            window_id="cgwin:81:1",
            bundle_id="com.apple.Notes",
            readable=True,
        )
        ctrl.set_window_protection(protect_sensitive_windows=True, protect_system_settings=True)
        rev1_plan_release.set()

        summary = await asyncio.wait_for(run_task, timeout=5.0)
        assert summary.completed is True
        assert summary.revision >= 2
        assert rt.password_clicks == 0
        assert rt.editor_clicks == 1
        assert any(rev >= 2 for _, rev in planner.resets)
        post_reset_titles = [title for rev, title in planner.seen_plans if rev >= 2]
        assert post_reset_titles and all(title == "Notes" for title in post_reset_titles)

        # 4) Tightening while STILL on Password fails closed with 0 clicks.
        rev1_plan_entered.clear()
        rev1_plan_release.clear()
        planner2 = _KvTrackingPlanner()
        gw_app2 = create_gateway_app(gw_cfg, planner=planner2)
        gw_srv2 = uvicorn.Server(
            uvicorn.Config(gw_app2, host="127.0.0.1", port=0, log_level="error")
        )
        gw_task2 = asyncio.create_task(gw_srv2.serve())
        while not gw_srv2.started:
            await asyncio.sleep(0.01)
        gw_port2 = gw_srv2.servers[0].sockets[0].getsockname()[1]
        try:
            rt_stay = _SwitchableRuntime()
            ctrl_stay = MySkyController(
                rt_stay,
                AppSettings(
                    gateway=GatewaySettings(max_fps=15.0),
                    safety=SafetySettings(
                        mode="autonomous",
                        max_steps=6,
                        protect_sensitive_windows=False,
                        protect_system_settings=False,
                    ),
                ),
            )
            stay_task = asyncio.create_task(
                ctrl_stay.run_goal(
                    "Stay on password", gateway_url=f"ws://127.0.0.1:{gw_port2}/ws/session"
                )
            )
            await asyncio.wait_for(rev1_plan_entered.wait(), timeout=3.0)
            ctrl_stay.set_window_protection(
                protect_sensitive_windows=True, protect_system_settings=True
            )
            rev1_plan_release.set()
            stay_summary = await asyncio.wait_for(stay_task, timeout=5.0)
            assert stay_summary.completed is False
            assert stay_summary.reason == MySkyController._PROTECTED_FOREGROUND
            assert rt_stay.password_clicks == 0
            assert any(rev >= 2 for _, rev in planner2.resets)
        finally:
            gw_srv2.should_exit = True
            await gw_task2
    finally:
        gw_server.should_exit = True
        await gw_task


@pytest.mark.asyncio
async def test_window_protection_tightening_native_audio_and_barge_in_revision_reset() -> None:
    """Option B: native audio & barge-in pause evict KV/frames via `goal.set(rev+1)` cleanly."""
    import asyncio
    import json as _json
    import threading

    import uvicorn

    from mysky.client.controller import MySkyController, _GoalLoopState, _RunToken
    from mysky.config import AppSettings, DuplexSettings, GatewaySettings
    from mysky.gateway.server import (
        GatewayAppState,
        SessionState,
        _handle_audio_chunk,
        _handle_audio_commit,
        _handle_frame_push,
        _handle_goal_barge_in,
        _handle_goal_set,
        create_gateway_app,
    )
    from mysky.providers.base import PlannerResult, TurnContext, VisionPlanner
    from mysky.runtime.base import WindowInfo
    from mysky.runtime.virtual import VirtualDesktopRuntime

    class _AudioKvPlanner(VisionPlanner):
        model_name = "audio-kv-planner"

        def __init__(self, reply_text: str = "停止") -> None:
            self.reply_text = reply_text
            self.resets: list[tuple[str, int]] = []
            self.audio_turns: list[tuple[int, str, str, bytes]] = []

        def supports_persistent_stream(self) -> bool:
            return True

        def supports_native_audio_stream(self) -> bool:
            return True

        def on_revision_reset(self, session_id: str, revision: int) -> None:
            self.resets.append((session_id, revision))

        async def stream_audio_turn(
            self, ctx: TurnContext, *, pcm16: bytes, sample_rate_hz: int = 16000
        ) -> tuple[str, PlannerResult | None]:
            _ = sample_rate_hz
            self.audio_turns.append((ctx.revision, ctx.frame.window_title, ctx.utterance_id, pcm16))
            return self.reply_text, None

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.DONE, reason="done"),
                latency_ms=1.0,
                model=self.model_name,
            )

    class _BridgeWs:
        def __init__(self, sess: SessionState, app_state: GatewayAppState) -> None:
            self.sess = sess
            self.app_state = app_state
            self.sent_wire: list[dict[str, Any]] = []
            self.gw_replies: list[dict[str, Any]] = []

        async def send_json(self, data: dict[str, Any]) -> None:
            self.gw_replies.append(data)

        async def send(self, raw: str) -> None:
            msg = _json.loads(raw)
            self.sent_wire.append(msg)
            mtype = msg.get("type")
            if mtype == "goal.set":
                await _handle_goal_set(self, self.sess, self.app_state, msg)  # type: ignore[arg-type]
            elif mtype == "goal.barge_in":
                await _handle_goal_barge_in(self, self.sess, self.app_state, msg)  # type: ignore[arg-type]
            elif mtype == "frame.push":
                await _handle_frame_push(self, self.sess, self.app_state, msg)  # type: ignore[arg-type]
            elif mtype == "audio.chunk":
                await _handle_audio_chunk(self, self.sess, self.app_state, msg)  # type: ignore[arg-type]
            elif mtype == "audio.commit":
                await _handle_audio_commit(self, self.sess, self.app_state, msg)  # type: ignore[arg-type]

    class _SwitchRt(VirtualDesktopRuntime):
        def __init__(self) -> None:
            super().__init__(window_title="Vault", window_id="cgwin:90:1")
            self.fg = WindowInfo(
                title="Vault",
                app_name="1Password",
                owner_name="1Password",
                window_id="cgwin:90:1",
                bundle_id="com.1password.1password",
                readable=True,
            )
            self.capture_block: tuple[threading.Event, threading.Event] | None = None

        def foreground_window(self) -> WindowInfo:
            return self.fg

        def capture_image(self) -> Any:
            blk = self.capture_block
            if blk is not None:
                arrived, release = blk
                self.capture_block = None
                arrived.set()
                release.wait(timeout=3.0)
            return super().capture_image()

    # Case 1: Password frame pushed while OFF -> switch to Editor -> re-enable protection ->
    # submit_native_audio sends goal.set(rev=2), pushes verified Editor frame, and commits audio
    # cleanly on rev=2 (0 video.clear, Password KV evicted, audio sees Editor frame).
    rt = _SwitchRt()
    ctrl = MySkyController(
        rt,
        AppSettings(
            safety=SafetySettings(
                mode="autonomous",
                protect_sensitive_windows=False,
                protect_system_settings=False,
            )
        ),
    )
    tok = _RunToken(1, asyncio.get_running_loop(), guard=ctrl.guard)
    ctrl.revision = 1
    st = _GoalLoopState(
        goal="native-audio-test",
        token=tok,
        guard=ctrl.guard,
        platform_os="darwin",
        supports_live_steering=True,
        supports_duplex_streaming=True,
        supports_native_audio_stream=True,
    )
    planner = _AudioKvPlanner(reply_text="停止")
    gw_state = GatewayAppState(settings=AppSettings(), planner=planner)
    sess = SessionState(session_id="sess-audio-optb", goal="native-audio-test", revision=1)
    bws = _BridgeWs(sess, gw_state)
    with ctrl._lock:
        ctrl._active_ws = bws
        ctrl._active_state = st
        ctrl._active_token = tok

    f_pwd = ctrl.monitor.capture_now()
    assert await ctrl._ws_send_frame_push(bws, st, f_pwd, trigger="active", revision=1) is None
    assert sess.latest_frame is not None and sess.latest_frame.window_title == "Vault"

    # Switch to Editor and re-enable protection.
    rt.fg = WindowInfo(
        title="Notes",
        app_name="Notes",
        owner_name="Notes",
        window_id="cgwin:91:1",
        bundle_id="com.apple.Notes",
        readable=True,
    )
    ctrl.set_window_protection(protect_sensitive_windows=True, protect_system_settings=True)

    pcm_stop = b"\x11\x22" * 400
    assert await ctrl.submit_native_audio(pcm_stop, utterance_id="u-stop") is True
    if sess.active_plan_task is not None:
        await asyncio.wait_for(sess.active_plan_task, timeout=2.0)

    assert not any(m.get("type") == "video.clear" for m in bws.sent_wire)
    assert any(m.get("type") == "goal.set" and m.get("revision") == 2 for m in bws.sent_wire)
    assert ("sess-audio-optb", 2) in planner.resets
    assert planner.audio_turns == [(2, "Notes", "u-stop", pcm_stop)]

    # Case 2: Re-enable protection while STILL on Password -> submit_native_audio evicts gateway
    # Password frame/KV via goal.set(rev=3), sends 0 frames and 0 audio, and returns False.
    ctrl.set_window_protection(protect_sensitive_windows=False, protect_system_settings=False)
    rt.fg = WindowInfo(
        title="Vault",
        app_name="1Password",
        owner_name="1Password",
        window_id="cgwin:90:1",
        bundle_id="com.1password.1password",
        readable=True,
    )
    f_pwd2 = ctrl.monitor.capture_now()
    assert await ctrl._ws_send_frame_push(bws, st, f_pwd2, trigger="active", revision=2) is None
    ctrl.set_window_protection(protect_sensitive_windows=True, protect_system_settings=True)
    wire_before = len(bws.sent_wire)
    assert await ctrl.submit_native_audio(b"\x33\x44" * 400, utterance_id="u-blocked") is False
    new_msgs = bws.sent_wire[wire_before:]
    assert any(m.get("type") == "goal.set" and m.get("revision") == 3 for m in new_msgs)
    assert not any(m.get("type") in {"frame.push", "audio.chunk", "audio.commit"} for m in new_msgs)
    assert sess.latest_frame is None and sess.latest_stream_frame is None
    assert ("sess-audio-optb", 3) in planner.resets

    # Case 3: Slow frame.push during post-reset refresh where protection tightens BEFORE ws.send
    # completes -> must trigger another goal.set reset to evict the frame and NEVER send audio.commit.
    ctrl.set_window_protection(protect_sensitive_windows=True, protect_system_settings=False)
    rt.fg = WindowInfo(
        title="General",
        app_name="System Settings",
        owner_name="System Settings",
        window_id="cgwin:92:1",
        bundle_id="com.apple.systempreferences",
        readable=True,
    )
    orig_send = bws.send
    tightened_mid_push = False

    async def _slow_push_send(raw: str) -> None:
        nonlocal tightened_mid_push
        msg = _json.loads(raw)
        await orig_send(raw)
        if msg.get("type") == "frame.push" and not tightened_mid_push:
            tightened_mid_push = True
            ctrl.set_window_protection(protect_sensitive_windows=True, protect_system_settings=True)

    bws.send = _slow_push_send  # type: ignore[method-assign]
    wire_before3 = len(bws.sent_wire)
    assert await ctrl.submit_native_audio(b"\x55\x66" * 400, utterance_id="u-slow") is False
    new_msgs3 = bws.sent_wire[wire_before3:]
    assert tightened_mid_push is True
    assert not any(m.get("type") == "audio.commit" for m in new_msgs3)
    assert any(m.get("type") == "goal.set" and m.get("revision") == 4 for m in new_msgs3)
    assert sess.latest_frame is None and sess.latest_stream_frame is None
    bws.send = orig_send  # type: ignore[method-assign]

    # Case 4: Concurrent superseded submit_native_audio (slow u1 vs fast u2) never interferes with u2.
    rt.fg = WindowInfo(
        title="Notes",
        app_name="Notes",
        owner_name="Notes",
        window_id="cgwin:91:1",
        bundle_id="com.apple.Notes",
        readable=True,
    )
    arrived = threading.Event()
    release = threading.Event()
    rt.capture_block = (arrived, release)
    pcm_u1 = b"\x01\x02" * 400
    pcm_u2 = b"\x07\x08" * 400
    t_u1 = asyncio.create_task(ctrl.submit_native_audio(pcm_u1, utterance_id="u-slow-1"))
    assert await asyncio.to_thread(arrived.wait, 2.0)
    assert await ctrl.submit_native_audio(pcm_u2, utterance_id="u-fast-2") is True
    release.set()
    assert await asyncio.wait_for(t_u1, timeout=2.0) is False
    if sess.active_plan_task is not None:
        await asyncio.wait_for(sess.active_plan_task, timeout=2.0)
    assert planner.audio_turns[-1] == (4, "Notes", "u-fast-2", pcm_u2)

    # Case 5: Tightening while paused in barge-in immediately evicts gateway KV via goal.set(rev+1)
    # and resumes cleanly on rev+1.
    pause_entered = asyncio.Event()

    class _BargePausePlanner(VisionPlanner):
        model_name = "barge-pause-planner"

        def __init__(self) -> None:
            self.resets: list[tuple[str, int]] = []
            self.revs_planned: list[int] = []

        def supports_persistent_stream(self) -> bool:
            return True

        def on_revision_reset(self, session_id: str, revision: int) -> None:
            self.resets.append((session_id, revision))

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            self.revs_planned.append(ctx.revision)
            if ctx.revision == 1:
                pause_entered.set()
                return PlannerResult(
                    action=DesktopAction(kind=ActionKind.WAIT, duration_ms=1500),
                    latency_ms=1.0,
                    model=self.model_name,
                )
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.DONE, reason="resumed_clean"),
                latency_ms=1.0,
                model=self.model_name,
            )

    bp_planner = _BargePausePlanner()
    bp_cfg = AppSettings(
        gateway=GatewaySettings(host="127.0.0.1", port=0, max_fps=15.0),
        duplex=DuplexSettings(persistent_session=True, video_stream_fps=0.0),
        safety=SafetySettings(mode="autonomous", max_steps=6),
    )
    bp_srv = uvicorn.Server(
        uvicorn.Config(
            create_gateway_app(bp_cfg, planner=bp_planner),
            host="127.0.0.1",
            port=0,
            log_level="error",
        )
    )
    bp_task = asyncio.create_task(bp_srv.serve())
    while not bp_srv.started:
        await asyncio.sleep(0.01)
    bp_port = bp_srv.servers[0].sockets[0].getsockname()[1]
    try:
        rt_bp = VirtualDesktopRuntime(window_title="Notes")
        ctrl_bp = MySkyController(
            rt_bp,
            AppSettings(
                gateway=GatewaySettings(max_fps=15.0),
                safety=SafetySettings(
                    mode="autonomous",
                    max_steps=6,
                    protect_sensitive_windows=False,
                    protect_system_settings=False,
                ),
            ),
        )
        run_bp = asyncio.create_task(
            ctrl_bp.run_goal(
                "Barge pause reset", gateway_url=f"ws://127.0.0.1:{bp_port}/ws/session"
            )
        )
        await asyncio.wait_for(pause_entered.wait(), timeout=3.0)
        ctrl_bp.barge_in()
        await asyncio.sleep(0.05)
        ctrl_bp.set_window_protection(protect_sensitive_windows=True, protect_system_settings=True)
        await asyncio.sleep(0.05)
        assert any(rev >= 2 for _, rev in bp_planner.resets)
        ctrl_bp.resume_after_barge_in()
        bp_summary = await asyncio.wait_for(run_bp, timeout=5.0)
        assert bp_summary.completed is True
        assert bp_summary.revision >= 2
        assert any(rev >= 2 for rev in bp_planner.revs_planned)
    finally:
        bp_srv.should_exit = True
        await bp_task
