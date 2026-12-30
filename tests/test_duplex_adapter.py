"""Unit tests for duplex gating, configuration, CLI flags, and gateway metadata."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from mysky.config import AppSettings, ModelSettings
from mysky.duplex import (
    DuplexSettings,
    VllmDuplexPlanner,
    is_silent_output,
    strip_duplex_control_tags,
)
from mysky.gateway import create_gateway_app
from mysky.providers import OpenAICompatPlanner, ScriptedPlanner, TurnContext
from mysky.runtime import VirtualDesktopRuntime


def test_silent_token_detection_and_control_tag_stripping() -> None:
    assert is_silent_output("") is True
    assert is_silent_output("<|silent|>") is True
    assert is_silent_output("<|respond|><|silent|>") is True
    assert is_silent_output("<|respond|>") is True
    assert is_silent_output("  <|LISTEN|> ") is True
    assert is_silent_output('{"action":"click","x":1,"y":1}') is False
    assert strip_duplex_control_tags('<|respond|>{"action":"click","x":1,"y":1}') == (
        '{"action":"click","x":1,"y":1}'
    )
    assert strip_duplex_control_tags('{"action":"click","x":1,"y":1}<|silent|>') == (
        '{"action":"click","x":1,"y":1}<|silent|>'
    )

    for silent_tag in (
        "<0 seconds>",
        "<1 second>",
        "<2.5 seconds>",
        "< 0.125  SECONDS >",
        "<|respond|><0 seconds></|respond|>",
        "<0 seconds><|respond|><1 second></|respond|>",
    ):
        assert strip_duplex_control_tags(silent_tag) == ""
        assert is_silent_output(silent_tag) is True

    assert strip_duplex_control_tags("<0 seconds>\nmove 500,500\nclick") == "move 500,500\nclick"
    assert is_silent_output("<0 seconds>\nmove 500,500\nclick") is False
    assert (
        strip_duplex_control_tags("<|respond|><0 seconds>\nmove 500,500\nclick</|respond|>")
        == "move 500,500\nclick"
    )
    assert strip_duplex_control_tags("move 500,500\nclick\n<0 seconds>") == "move 500,500\nclick"
    assert (
        strip_duplex_control_tags("move 500,500\n<0 seconds>\nclick")
        == "move 500,500\n<0 seconds>\nclick"
    )

    for bad_tag in (
        "<-1 seconds>",
        "<abc seconds>",
        "<foo seconds>",
        "<script>",
        "<1e309 seconds>",
        "<1000000 seconds>",
        "<1.2345 seconds>",
    ):
        assert strip_duplex_control_tags(bad_tag) == bad_tag
        assert is_silent_output(bad_tag) is False


def test_duplex_settings_reject_invalid_profile_and_confirm_main_defaults(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MYSKY_MODEL_PROVIDER", raising=False)
    monkeypatch.delenv("MYSKY_DUPLEX_PROFILE", raising=False)
    monkeypatch.delenv("MYSKY_DUPLEX_ACTION_FORMAT", raising=False)
    monkeypatch.delenv("MYSKY_DUPLEX_MAX_PARSE_RETRIES", raising=False)
    monkeypatch.delenv("MYSKY_MODEL_MAX_PARSE_RETRIES", raising=False)

    default_cfg = AppSettings()
    assert default_cfg.model.provider == "duplex"
    assert default_cfg.model.max_parse_retries == 1
    assert default_cfg.duplex.profile == "vllm_mysky"
    assert default_cfg.duplex.action_format == "skydive_17"
    assert default_cfg.duplex.max_parse_retries == 0
    assert default_cfg.duplex.video_stream_fps == 0.0
    assert ModelSettings.from_env().provider == "duplex"
    assert ModelSettings.from_env().max_parse_retries == 1
    assert DuplexSettings.from_env().max_parse_retries == 0
    assert isinstance(create_gateway_app(default_cfg).state.mysky.planner, VllmDuplexPlanner)

    monkeypatch.setenv("MYSKY_DUPLEX_MAX_PARSE_RETRIES", "1")
    assert DuplexSettings.from_env().max_parse_retries == 1
    monkeypatch.delenv("MYSKY_DUPLEX_MAX_PARSE_RETRIES")

    monkeypatch.setenv("MYSKY_MODEL_PROVIDER", "openai_compat")
    oai_cfg = AppSettings.from_env()
    assert oai_cfg.model.provider == "openai_compat"
    assert isinstance(create_gateway_app(oai_cfg).state.mysky.planner, OpenAICompatPlanner)

    monkeypatch.setenv("MYSKY_MODEL_PROVIDER", "mock")
    mock_cfg = AppSettings.from_env()
    assert mock_cfg.model.provider == "mock"
    assert isinstance(create_gateway_app(mock_cfg).state.mysky.planner, ScriptedPlanner)
    monkeypatch.delenv("MYSKY_MODEL_PROVIDER")

    for bad_prof in ("bad_profile", "aura_silent", "minicpm_tdm"):
        monkeypatch.setenv("MYSKY_DUPLEX_PROFILE", bad_prof)
        with pytest.raises(ValueError, match="MYSKY_DUPLEX_PROFILE"):
            DuplexSettings.from_env()


def test_gateway_healthz_reports_duplex_metadata() -> None:
    cfg_default = AppSettings(
        duplex=DuplexSettings(profile="vllm_mysky", model="duplex-omni"),
    )
    with TestClient(create_gateway_app(cfg_default)) as client:
        data = client.get("/healthz").json()
        assert data["ok"] is True
        assert data["provider"] == "duplex"
        assert data["model"] == "duplex-omni"
        assert data["duplex_profile"] == "vllm_mysky"
        assert data["action_format"] == "skydive_17"
        assert data["video_stream_fps"] == 0.0
        assert "duplex_mode" not in data
        assert "duplex_modes" not in data
        assert "grounding_model" not in data

    cfg_oai = AppSettings(model=ModelSettings(provider="openai_compat", model="vision-vlm"))
    with TestClient(create_gateway_app(cfg_oai)) as client:
        data = client.get("/healthz").json()
        assert data["provider"] == "openai_compat"
        assert data["model"] == "vision-vlm"
        assert data["action_format"] == "json"
        assert "duplex_profile" not in data
        assert "duplex_mode" not in data
        assert "duplex_modes" not in data
        assert "grounding_model" not in data


def test_duplex_persistent_config_env_cli_and_sync_hooks_without_loop(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mysky.cli import build_parser, main
    from mysky.duplex.vllm_duplex import _VllmSession

    monkeypatch.delenv("MYSKY_DUPLEX_PERSISTENT_SESSION", raising=False)
    monkeypatch.delenv("MYSKY_DUPLEX_MAX_SESSION_TURNS", raising=False)
    defaults = DuplexSettings.from_env()
    assert defaults.persistent_session is True
    assert defaults.max_session_turns == 20

    monkeypatch.setenv("MYSKY_DUPLEX_PERSISTENT_SESSION", "false")
    monkeypatch.setenv("MYSKY_DUPLEX_MAX_SESSION_TURNS", "0")
    clamped = DuplexSettings.from_env()
    assert clamped.persistent_session is False
    assert clamped.max_session_turns == 1

    monkeypatch.setenv("MYSKY_DUPLEX_PERSISTENT_SESSION", "1")
    monkeypatch.setenv("MYSKY_DUPLEX_MAX_SESSION_TURNS", "12")
    custom = DuplexSettings.from_env()
    assert custom.persistent_session is True
    assert custom.max_session_turns == 12

    parser = build_parser()
    args_off = parser.parse_args(
        ["gateway", "--no-duplex-persistent-session", "--duplex-max-session-turns", "7"]
    )
    assert args_off.duplex_persistent_session is False
    assert args_off.duplex_max_session_turns == 7

    args_on = parser.parse_args(["gateway", "--duplex-persistent-session"])
    assert args_on.duplex_persistent_session is True
    assert args_on.duplex_max_session_turns is None
    assert main(["gateway", "--duplex-max-session-turns", "0"]) == 2

    assert ScriptedPlanner().supports_persistent_stream() is False
    assert (
        VllmDuplexPlanner(
            DuplexSettings(profile="vllm_mysky", persistent_session=True)
        ).supports_persistent_stream()
        is True
    )
    assert (
        VllmDuplexPlanner(
            DuplexSettings(profile="vllm_mysky", persistent_session=False)
        ).supports_persistent_stream()
        is False
    )

    planner = VllmDuplexPlanner(DuplexSettings(profile="vllm_mysky"))
    planner._sessions["no-loop-1"] = _VllmSession(revision=1)
    planner._sessions["no-loop-2"] = _VllmSession(revision=1)
    planner.on_revision_reset("no-loop-1", 2)
    planner.on_session_close("no-loop-2")
    assert planner._sessions == {}


def test_openai_compat_build_request_body_renders_steering_text() -> None:
    frame = VirtualDesktopRuntime().capture_frame(1)
    planner = OpenAICompatPlanner(ModelSettings(provider="openai_compat", model="vision-test"))

    body_with_steer = planner.build_request_body(
        TurnContext(
            session_id="s-oai",
            revision=1,
            step=2,
            goal="Submit form",
            frame=frame,
            steering_text="  Click Cancel instead  ",
        )
    )
    prompt_with_steer = body_with_steer["messages"][1]["content"][0]["text"]
    assert "Live user steering: Click Cancel instead" in prompt_with_steer

    body_no_steer = planner.build_request_body(
        TurnContext(session_id="s-oai", revision=1, step=2, goal="Submit form", frame=frame)
    )
    prompt_no_steer = body_no_steer["messages"][1]["content"][0]["text"]
    assert "Live user steering:" not in prompt_no_steer


def test_duplex_action_format_and_video_fps_config_and_cli(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mysky.cli import build_parser, main

    for key in ("MYSKY_DUPLEX_ACTION_FORMAT", "MYSKY_VIDEO_STREAM_FPS"):
        monkeypatch.delenv(key, raising=False)

    defaults = DuplexSettings.from_env()
    assert defaults.action_format == "skydive_17"
    assert defaults.video_stream_fps == 0.0

    monkeypatch.setenv("MYSKY_DUPLEX_ACTION_FORMAT", "json")
    monkeypatch.setenv("MYSKY_VIDEO_STREAM_FPS", "9.5")
    custom = DuplexSettings.from_env()
    assert custom.action_format == "json"
    assert custom.video_stream_fps == 4.0

    monkeypatch.setenv("MYSKY_VIDEO_STREAM_FPS", "-2.0")
    assert DuplexSettings.from_env().video_stream_fps == 0.0

    monkeypatch.setenv("MYSKY_VIDEO_STREAM_FPS", "nan")
    with pytest.raises(ValueError, match="MYSKY_VIDEO_STREAM_FPS"):
        DuplexSettings.from_env()
    monkeypatch.delenv("MYSKY_VIDEO_STREAM_FPS")

    monkeypatch.setenv("MYSKY_DUPLEX_ACTION_FORMAT", "xml")
    with pytest.raises(ValueError, match="MYSKY_DUPLEX_ACTION_FORMAT"):
        DuplexSettings.from_env()
    monkeypatch.delenv("MYSKY_DUPLEX_ACTION_FORMAT")

    parser = build_parser()
    gw_args = parser.parse_args(
        [
            "gateway",
            "--duplex-action-format",
            "json",
            "--duplex-video-stream-fps",
            "2.5",
        ]
    )
    assert gw_args.duplex_action_format == "json"
    assert gw_args.duplex_video_stream_fps == 2.5

    with pytest.raises(SystemExit):
        parser.parse_args(["gateway", "--duplex-mode", "dual"])
    with pytest.raises(SystemExit):
        parser.parse_args(["duplex-bench"])

    assert main(["gateway", "--duplex-video-stream-fps", "5.0"]) == 2
