"""Regression tests for opt-in v32-stream/1 on the stock vLLM planner."""

from __future__ import annotations

import hashlib
import io
import json
from dataclasses import replace
from typing import Any

import httpx
import pytest
from fastapi.testclient import TestClient
from PIL import Image

from mysky.cli import main
from mysky.config import AppSettings, DuplexSettings
from mysky.duplex import VllmDuplexPlanner
from mysky.duplex.v32_stream import (
    ObservationView,
    PendingConfirmView,
    ReconciledReceipt,
    compute_canonical_action_arg,
    history_entry_to_v32_receipt,
    observation_from_context,
    parse_v32_stream_output,
    render_v32_observation,
    v32_decision_to_desktop_action,
    v32_stream_system_prompt,
)
from mysky.gateway.server import (
    SessionState,
    _reconcile_action_effect,
    _record_action_receipt,
    _remember_proposal_frame,
    create_gateway_app,
)
from mysky.protocol import ActionKind, FrameRecord, NormCoord, ProtocolError
from mysky.providers import PlannerError, TurnContext
from mysky.skydive_dsl import skydive_system_prompt

_SETTINGS = DuplexSettings(prompt_protocol="v32_stream")
_FRAME = FrameRecord(1, 0, 128, 72, b"frame", "a", window_title="编辑器", ax_tree="AX-only")
_CTX = TurnContext("s", 1, 50, "open | write", _FRAME, platform_os="macOS")


def test_environment_and_cli_precedence(monkeypatch: pytest.MonkeyPatch) -> None:
    key = "MYSKY_DUPLEX_PROMPT_PROTOCOL"
    monkeypatch.delenv(key, raising=False)
    assert DuplexSettings.from_env().prompt_protocol == "skydive_17"
    monkeypatch.setenv(key, "invalid")
    with pytest.raises(ValueError, match=key):
        DuplexSettings.from_env()
    monkeypatch.setenv(key, "v32_stream")
    settings = []
    monkeypatch.setattr("mysky.cli.create_gateway_app", settings.append)
    monkeypatch.setattr("mysky.cli.uvicorn.run", lambda *args, **kw: None)
    assert main(["gateway"]) == 0
    assert main(["gateway", "--duplex-prompt-protocol", "skydive_17"]) == 0
    assert [s.duplex.prompt_protocol for s in settings] == ["v32_stream", "skydive_17"]


@pytest.mark.parametrize(
    ("os_name", "digest"),
    [
        ("macOS", "0d9ac18e1bcfa67c49b807df0809054acfd4c994ab22d45bdc2b23698dceaa64"),
        ("ubuntu", "0eadcb0aa9ce33e71f4981df05d37b7a7fe78a22c959d835e7f043f82db3c80e"),
        ("win32", "fbbb9ed6ff05f43ee3caeb46146218ec132daa72ac8a7d4d33ed369a86c9fdab"),
    ],
)
def test_frozen_prompt(os_name: str, digest: str) -> None:
    assert hashlib.sha256(v32_stream_system_prompt(os_name).encode()).hexdigest() == digest
    assert v32_stream_system_prompt("") == v32_stream_system_prompt("darwin")


def test_canonical_rendering() -> None:
    obs = ObservationView(
        "live",
        3,
        " 窗口\r\n ",
        "win32",
        goal_chain=("a<|silent|>", " ", "b"),
        constraints=" <think> ",
        pending_speech=("再",),
        pending_live_speech=("等",),
        live_speech="a|b",
        pending_confirmation=PendingConfirmView("id", "w", "save", "ok?", target=(2, 3)),
        recent_command=ReconciledReceipt(3, "click", "ok", "unchanged", "2,3"),
    )
    expected = (
        'Mode: live\nGoal: ["a\\u003c\\u007csilent\\u007c\\u003e","b"]\nStep: 3\n'
        'Foreground window: "窗口"\nTarget OS: "windows"\nConstraints: "\\u003cthink\\u003e"\n'
        'Pending speech: ["再"]\nPending live speech: ["等"]\n'
        '[Live speech stream (speaking...)]: "a\\u007cb"\n'
        'Pending confirmation: {"action_summary":"save","reason":"ok?","target":[2,3],"window":"w"}\n'
        'Recent command: {"action":"click","arg":"2,3","effect":"unchanged","status":"ok","step":3}'
    )
    assert render_v32_observation(obs) == "<image>\n" + expected
    assert render_v32_observation(obs, include_image_placeholder=False) == expected
    with pytest.raises(ProtocolError):
        render_v32_observation(obs, reserved_tokens=("save",))


@pytest.mark.parametrize(
    "obs",
    [
        ObservationView("active", -1, "", ""),
        ObservationView("passive", 0, "", "linux", pending_live_speech=(" ",)),
        ObservationView("active", 0, "", "linux", final_speech="bad"),
        ObservationView("live", 0, "", "linux", live_speech=" "),
        ObservationView("final", 0, "", "linux", live_speech="bad", final_speech="done"),
        ObservationView("final", 0, "", "linux"),
        ObservationView("other", 0, "", "linux"),
    ],
)
def test_invalid_observations(obs: ObservationView) -> None:
    with pytest.raises(ProtocolError):
        render_v32_observation(obs)


@pytest.mark.parametrize(
    ("ctx", "mode", "speech"),
    [
        (_CTX, "active", ""),
        (replace(_CTX, passive_frame=True), "passive", ""),
        (replace(_CTX, passive_frame=True, steering_text=" now "), "final", '[User speech]: "now"'),
        (
            replace(_CTX, streaming_partial=True, steering_text=" ear "),
            "live",
            '[Live speech stream (speaking...)]: "ear"',
        ),
        (
            replace(_CTX, streaming_partial=True),
            "live",
            '[Live speech stream (speaking...)]: "open \\u007c write"',
        ),
    ],
)
def test_modes(ctx: TurnContext, mode: str, speech: str) -> None:
    rendered = render_v32_observation(
        observation_from_context(ctx), include_image_placeholder=False
    )
    assert rendered == (
        f'Mode: {mode}\nGoal: ["open","write"]\nStep: 0\n'
        'Foreground window: "编辑器"\nTarget OS: "darwin"' + ("\n" + speech if speech else "")
    )


def test_gateway_visual_reconciliation() -> None:
    def frame(level: int) -> FrameRecord:
        buf = io.BytesIO()
        Image.new("L", (128, 72), level).save(buf, format="JPEG")
        return replace(_FRAME, jpeg_bytes=buf.getvalue(), digest=str(level))

    session = SessionState("s")
    _remember_proposal_frame(session, "a", frame(0))
    _record_action_receipt(
        session, {"action_id": "a", "ok": True, "action": {"kind": "click", "x": 1, "y": 2}}
    )
    for level, effect in [(None, "unknown"), (1, "unchanged"), (240, "changed")]:
        if level is not None:
            _reconcile_action_effect(session, frame(level), is_stream=False)
        obs = observation_from_context(replace(_CTX, history=tuple(session.history)))
        assert obs.step == 1
        assert obs.recent_command == ReconciledReceipt(1, "click", "ok", effect, "1,2")


@pytest.mark.parametrize(
    ("summary", "expected"),
    [
        ({"kind": "open_app", "app": "Finder"}, "Finder"),
        ({"kind": "type_text", "text_len": 42}, ""),
        ({"kind": "hotkey", "keys": ["cmd", "s"]}, "cmd+s"),
        ({"kind": "scroll", "delta_y": -2}, "-2,0"),
        ({"kind": "scroll", "delta_y": -2, "x": 42, "y": 0}, "42,0"),
        ({"kind": "wait", "duration_ms": 720, "wait_ms": 1}, "720"),
        ({"kind": "wait"}, "600"),
    ],
)
def test_gateway_summary(summary: dict[str, Any], expected: str) -> None:
    entry = {
        "action": summary,
        "ok": True,
        "blocked": True,
        "screen_changed": False,
        "detail": "waited 600ms",
    }
    receipt = history_entry_to_v32_receipt(entry, step=9, platform_os="darwin")
    assert receipt == ReconciledReceipt(9, summary["kind"], "failed", "unchanged", expected)
    assert history_entry_to_v32_receipt({}, step=1, platform_os="").status == "unknown"
    assert history_entry_to_v32_receipt({"ok": False}, step=1, platform_os="").status == "failed"


@pytest.mark.parametrize(
    ("raw", "mode", "decision", "kind", "reason"),
    [
        ("<|silent|>", "active", "silent", ActionKind.NOOP, "duplex_silent_gate"),
        ("<|respond|>move 1,2\nclick", "active", "action", ActionKind.CLICK, ""),
        ("<|respond|>stop", "final", "stop", ActionKind.DONE, "skydive_stop"),
        ("<|respond|>hangup", "live", "hangup", ActionKind.DONE, "skydive_hangup"),
        (
            "<|respond|>sleep 200\nconfirm 1250 1,2 : Send?",
            "active",
            "confirm",
            ActionKind.ASK,
            "Send?",
        ),
        (
            "<|respond|>confirm cancel",
            "passive",
            "confirm_cancel",
            ActionKind.NOOP,
            "skydive_confirm_cancel",
        ),
        ("<|respond|>inspect", "final", "inspect", ActionKind.NOOP, "skydive_inspect"),
    ],
)
def test_decisions(raw: str, mode: str, decision: str, kind: ActionKind, reason: str) -> None:
    parsed = parse_v32_stream_output(raw, mode=mode, platform_os="mac")
    assert parsed.decision_kind == decision
    action = v32_decision_to_desktop_action(parsed)
    assert (action.kind, action.reason) == (kind, reason)
    if decision == "confirm":
        assert action.duration_ms == parsed.confirm_timeout_ms == 1250
        assert action.target == NormCoord(1, 2)


@pytest.mark.parametrize("memo", ["memo [READ] 文件=abc | n=1", "memo [UPDATE] n=2 (replaces 1)"])
def test_memo_tokenizer_and_fallback(memo: str) -> None:
    class Tokenizer:
        all_special_tokens = ("<extra>",)
        count = 32

        def encode(self, line: str, *, add_special_tokens: bool) -> list[int]:
            assert line == memo and not add_special_tokens
            return [1] * self.count

    tok = Tokenizer()
    raw = f"<|respond|>{memo}\nsleep 750"
    parsed = parse_v32_stream_output(raw, mode="active", platform_os="")
    assert parsed.memo_line == memo and parsed.memo_tokens == len(memo.split())
    assert compute_canonical_action_arg(parsed) == "750"
    assert (
        parse_v32_stream_output(raw, mode="active", platform_os="", tokenizer=tok).memo_tokens == 32
    )
    tok.count = 33
    with pytest.raises(ProtocolError, match="32 tokens"):
        parse_v32_stream_output(raw, mode="active", platform_os="", tokenizer=tok)
    with pytest.raises(ProtocolError, match="Reserved"):
        parse_v32_stream_output(
            "<|respond|>text <extra>", mode="active", platform_os="", tokenizer=tok
        )


@pytest.mark.parametrize(
    "memo",
    [
        "memo [READ] broken",
        "memo [UPDATE] n=2",
        "memo [BAD] k=v",
        "Memo [READ] k=v",
        "memo [READ] k=[bad)",
        "memo [READ] n=1234567890123456789012345",
        "memo [READ] k=abc,",
        "memo [READ] k=oracle",
        "memo [READ] k=next step",
        "memo [READ] screen=1920x1080",
        "memo [READ] k=already deleted",
        "memo [READ] x=a | ",
        "memo [READ] k=v\nmemo [READ] k=v",
        "memo [READ] k=" + "x" * 90 + " | b=" + "y" * 45,
        "memo [READ] k=" + "x " * 31 + "z",
    ],
)
def test_invalid_memo(memo: str) -> None:
    with pytest.raises(ProtocolError):
        parse_v32_stream_output(f"<|respond|>{memo}\nmove 1,2", mode="active", platform_os="darwin")


@pytest.mark.parametrize(
    ("mode", "body"),
    [
        ("live", "stop"),
        ("passive", "stop"),
        ("active", "inspect"),
        ("active", "move 10,10\nstop"),
        ("live", "memo [READ] a=b\nmove 1,2"),
        ("active", "text <|image_pad|>"),
        ("active", "hold ctrl\npress s\nrelease"),
        ("active", "text hi\npress enter"),
        *(
            ("final", "memo [READ] k=v\n" + c)
            for c in ("confirm 500 1,2", "confirm cancel", "inspect", "hangup")
        ),
    ],
)
def test_invalid_decisions(mode: str, body: str) -> None:
    with pytest.raises(ProtocolError):
        parse_v32_stream_output("<|respond|>" + body, mode=mode, platform_os="darwin")


def _client(outputs: list[tuple[str, int]], bodies: list[dict[str, Any]]) -> httpx.AsyncClient:
    def respond(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        content, stop = outputs.pop(0)
        choice = {
            "index": 0,
            "delta": {"content": content},
            "finish_reason": "stop",
            "stop_reason": stop,
        }
        data = json.dumps({"id": "request", "choices": [choice]})
        return httpx.Response(200, content=f"data: {data}\n\ndata: [DONE]\n\n".encode())

    return httpx.AsyncClient(transport=httpx.MockTransport(respond))


async def test_history_windows_and_reasoning_isolation() -> None:
    bodies: list[dict[str, Any]] = []
    outputs = [
        (f"<think>private {i}</think>\n<|respond|>memo [READ] n={i}\nmove {i},2<|im_end|>", 248046)
        for i in range(26)
    ]
    async with _client(outputs, bodies) as client:
        planner = VllmDuplexPlanner(_SETTINGS, client=client)
        for i in range(26):
            receipt = {
                "ok": True,
                "effect": "changed",
                "action": {"kind": "move", "x": i - 1, "y": 2},
            }
            result = await planner.plan(replace(_CTX, history=(receipt,) * i))
            assert result.action.target == NormCoord(i, 2)
            assert "private" not in result.raw_text
        turns = planner._sessions["s"].turns
        assert turns[-1].assistant_content == "<|respond|>memo [READ] n=25\nmove 25,2"
        await planner.close()

    assert bodies[0]["messages"][0] == {
        "role": "system",
        "content": v32_stream_system_prompt("darwin"),
    }
    for i, body in enumerate(bodies):
        messages = body["messages"]
        assert all(s not in json.dumps(messages) for s in ("private", "AX-only", "<image>"))
        # Six frames including the current one, evicting three at once. Text
        # trims by six at the image boundaries before the 20-turn cap.
        first = 0 if i < 18 else 6 if i < 24 else 12
        assert len(messages) == 2 + 2 * (i - first)
        users = messages[1::2]
        assert sum(isinstance(m["content"], list) for m in users) == (i + 1 if i < 6 else 4 + i % 3)
        assert f"\nStep: {i}\n" in users[-1]["content"][1]["text"]
        for j, assistant in enumerate(messages[2::2], start=first):
            assert assistant == {
                "role": "assistant",
                "content": f"<think>\n\n</think>\n\n<|respond|>memo [READ] n={j}\nmove {j},2",
                "reasoning_content": "",
            }


async def test_speculative_and_silent_turns_do_not_write_history() -> None:
    bodies: list[dict[str, Any]] = []
    outputs = [
        ("<|respond|>move 1,2", 248046),
        ("<|respond|>hangup", 248046),
        ("", 248070),
        ("<|silent|>", 248046),
        ("<|respond|>inspect", 248046),
    ]
    async with _client(outputs, bodies) as client:
        planner = VllmDuplexPlanner(_SETTINGS, client=client)
        await planner.plan(_CTX)
        live = replace(_CTX, streaming_partial=True, steering_text="transient")
        assert (await planner.plan(live)).action.reason == "skydive_hangup"
        final = replace(_CTX, steering_text="final")
        for ctx in (replace(_CTX, passive_frame=True), final):
            assert (await planner.plan(ctx)).action.reason == "duplex_silent_gate"
        assert (await planner.plan(final)).action.reason == "skydive_inspect"
        await planner.close()
    for body in bodies[1:]:
        assert "logit_bias" not in body
        assert len(body["messages"]) == 4
    assert "transient" in json.dumps(bodies[1])
    assert "transient" not in json.dumps(bodies[2:])


@pytest.mark.parametrize(
    ("raw", "stop"),
    [
        ("stop", 248046),
        ("<|respond|>stop", 248070),
        ("<|silent|>\t", 248070),
        ("", 248046),
        ("<|respond|><|respond|>move 1,2", 248046),
        ("<think>unfinished", 248046),
        ("<|respond|>move 1,2<think>bad</think>", 248046),
        ("<|respond|>stop", 248046),
        ("<|respond|>memo [READ] n=1\nmove 1,2", 248046),
    ],
)
async def test_malformed_and_live_forbidden_outputs_never_commit(raw: str, stop: int) -> None:
    async with _client([(raw, stop)], []) as client:
        planner = VllmDuplexPlanner(_SETTINGS, client=client)
        with pytest.raises(PlannerError, match=r"invalid Skydive|think tag|think block"):
            await planner.plan(replace(_CTX, streaming_partial=True))
        assert not planner._sessions["s"].turns
        await planner.close()


async def test_default_protocol_keeps_original_wire_format() -> None:
    bodies: list[dict[str, Any]] = []
    async with _client(
        [("<think>private</think>move 1,2", 248046), ("stop", 248046)], bodies
    ) as client:
        planner = VllmDuplexPlanner(DuplexSettings(), client=client)
        await planner.plan(_CTX)
        await planner.plan(_CTX)
        await planner.close()
    messages = bodies[1]["messages"]
    assert messages[0] == {"role": "system", "content": skydive_system_prompt(_CTX.platform_os)}
    assert "AX-only" in messages[1]["content"][1]["text"]
    assert messages[2] == {"role": "assistant", "content": "<|respond|>move 1,2"}
    assert bodies[1]["logit_bias"] == {"248070": -100}


async def test_gateway_preserves_goal_and_counts_past_eight_receipts() -> None:
    bodies: list[dict[str, Any]] = []
    async with _client([("<|silent|>", 248070), ("<|respond|>stop", 248046)], bodies) as client:
        planner = VllmDuplexPlanner(_SETTINGS, client=client)
        app = create_gateway_app(AppSettings(duplex=_SETTINGS), planner=planner)
        with TestClient(app) as gateway, gateway.websocket_connect("/ws/session") as ws:
            assert ws.receive_json()["type"] == "welcome"
            ws.send_json({"type": "goal.set", "goal": "open | write", "revision": 1})
            assert ws.receive_json()["type"] == "goal.ack"
            ws.send_json({"type": "frame.push", "frame_seq": 1, "image_b64": "ZnJhbWU="})
            assert ws.receive_json()["type"] == "frame.ack"
            for _ in range(10):
                ws.send_json(
                    {
                        "type": "action.receipt",
                        "action": {"kind": "wait", "duration_ms": 750},
                        "ok": True,
                        "detail": "waited 640ms",
                    }
                )
            ws.send_json(
                {
                    "type": "goal.partial_steer",
                    "revision": 1,
                    "seq": 1,
                    "utterance_id": "u",
                    "text": "pending",
                }
            )
            assert ws.receive_json()["type"] == "partial.hold"
            ws.send_json({"type": "turn.request", "revision": 1})
            assert ws.receive_json()["type"] == "action.proposal"
    live, active = (b["messages"][-1]["content"][1]["text"] for b in bodies)
    assert live.startswith('Mode: live\nGoal: ["open","write"]\nStep: 10\n')
    assert '[Live speech stream (speaking...)]: "pending"' in live
    assert active.startswith('Mode: active\nGoal: ["open","write"]\nStep: 10\n')
    assert "pending" not in active
    for text in (live, active):
        assert json.loads(text.split("Recent command: ")[1]) == {
            "action": "wait",
            "arg": "750",
            "effect": "unknown",
            "status": "ok",
            "step": 10,
        }
