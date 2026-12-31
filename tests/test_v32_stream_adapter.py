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
    V32TurnContext,
    compute_canonical_action_arg,
    history_entry_to_v32_receipt,
    observation_from_context,
    parse_v32_stream_output,
    render_v32_observation,
    v32_control,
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
from mysky.protocol import ActionKind, FrameRecord, HeldPointer, NormCoord, ProtocolError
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
    with pytest.raises(ProtocolError, match="platform_os"):
        v32_stream_system_prompt("")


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
        ({"kind": "type_text", "text_len": 42}, "[42 chars]"),
        ({"kind": "type_text", "text_len": 0}, ""),
        ({"kind": "hotkey", "keys": ["cmd", "s"]}, "cmd+s"),
        ({"kind": "scroll", "delta_y": -2}, "-2,0"),
        ({"kind": "scroll", "delta_y": -2, "x": 42, "y": 0}, "42,0"),
        ({"kind": "wait", "duration_ms": 720, "wait_ms": 1}, ""),
        ({"kind": "wait"}, ""),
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
            "<|respond|>confirm 1250 1,2 : Send?",
            "active",
            "confirm",
            ActionKind.ASK,
            "Send?",
        ),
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
        expected_timeout = 3000 if "sleep 200" in raw else 1250
        assert action.duration_ms == parsed.confirm_timeout_ms == expected_timeout
        assert action.label == "v32_confirm"
        assert action.target == NormCoord(1, 2)


@pytest.mark.parametrize("memo", ["memo [READ] 文件=abc | n=1", "memo [UPDATE] n=2 (replaces 1)"])
def test_memo_tokenizer_fail_closed_and_exact_limit(memo: str) -> None:
    class Tokenizer:
        all_special_tokens = ("<extra>",)
        count = 32

        def encode(self, line: str, *, add_special_tokens: bool) -> list[int]:
            assert line == memo and not add_special_tokens
            return [1] * self.count

    tok = Tokenizer()
    raw = f"<|respond|>{memo}\nsleep 750"
    with pytest.raises(ProtocolError, match="tokenizer"):
        parse_v32_stream_output(raw, mode="active", platform_os="darwin")
    parsed = parse_v32_stream_output(raw, mode="active", platform_os="darwin", tokenizer=tok)
    assert parsed.memo_line == memo and parsed.memo_tokens == 32
    assert compute_canonical_action_arg(parsed) == ""
    tok.count = 33
    with pytest.raises(ProtocolError, match="32 tokens"):
        parse_v32_stream_output(raw, mode="active", platform_os="darwin", tokenizer=tok)
    with pytest.raises(ProtocolError, match="Reserved"):
        parse_v32_stream_output(
            "<|respond|>text <extra>", mode="active", platform_os="darwin", tokenizer=tok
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
    class _WordTok:
        def encode(self, line: str, *, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return list(range(len(line.split())))

    with pytest.raises(ProtocolError):
        parse_v32_stream_output(
            f"<|respond|>{memo}\nmove 1,2",
            mode="active",
            platform_os="darwin",
            tokenizer=_WordTok(),
        )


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
    class _Tok:
        def encode(self, line: str, *, add_special_tokens: bool = False) -> list[int]:
            _ = add_special_tokens
            return list(range(len(line.split())))

    bodies: list[dict[str, Any]] = []
    outputs = [
        (f"<think>private {i}</think>\n<|respond|>memo [READ] n={i}\nmove {i},2<|im_end|>", 248046)
        for i in range(26)
    ]
    async with _client(outputs, bodies) as client:
        planner = VllmDuplexPlanner(_SETTINGS, client=client, memo_tokenizer=_Tok())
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
        # trims by four at image boundaries whenever the 12-turn cap would be crossed.
        first = 0 if i < 12 else 4 if i < 15 else 8 if i < 18 else 12 if i < 24 else 16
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
            "arg": "",
            "effect": "unknown",
            "status": "ok",
            "step": 10,
        }


def test_v32_turn_context_wires_confirm_and_pending_speech_and_skips_control_receipts() -> None:
    card = PendingConfirmView(
        "c1", "Mail", "confirm 60000 500,500 : Delete?", "Delete?", target=(500, 500)
    )
    history = (
        {"action": {"kind": "click", "x": 100, "y": 200}, "ok": True, "effect": "unchanged"},
        {"action": {"kind": "noop"}, "ok": True, "effect": "unknown"},
        {"action": {"kind": "ask"}, "ok": True, "effect": "unknown"},
    )
    ctx = V32TurnContext(
        "s",
        1,
        3,
        "clean inbox",
        _FRAME,
        history=history,
        platform_os="macOS",
        steering_text="later",
        streaming_partial=True,
        pending_confirmation=card,
        pending_speech=("put it",),
        pending_live_speech=("earlier live",),
    )
    obs = observation_from_context(ctx)
    assert obs.step == 1
    assert obs.recent_command == ReconciledReceipt(1, "click", "ok", "unchanged", "100,200")
    assert obs.pending_confirmation == card
    assert obs.pending_speech == ("put it",)
    assert obs.pending_live_speech == ("earlier live",)


def test_confirm_60000_wire_roundtrip_preserves_timeout() -> None:
    parsed = parse_v32_stream_output(
        "<|respond|>confirm 60000 1,2 : OK?", mode="active", platform_os="linux"
    )
    action = v32_decision_to_desktop_action(parsed)
    wire = action.to_dict()
    from mysky.protocol import DesktopAction

    assert DesktopAction.from_dict(wire).to_dict() == wire
    assert wire["duration_ms"] == 60_000


async def test_v32_sse_rejects_mixed_id_bad_index_and_post_done_and_handles_newlines() -> None:
    def _line(text: str, *, sid: Any = "A", idx: Any = 0, term: bool = True) -> str:
        choice: dict[str, Any] = {"delta": {"content": text}}
        if idx is not None:
            choice["index"] = idx
        if term:
            choice.update(finish_reason="stop", stop_reason=248046)
        payload: dict[str, Any] = {"choices": [choice]}
        if sid is not None:
            payload["id"] = sid
        return "data: " + json.dumps(payload)

    bad_streams = [
        [
            _line("<|respond|>move 1,2\n", sid="A", term=False),
            _line("click", sid="B"),
            "data: [DONE]",
        ],
        [_line("<|respond|>stop", sid=None), "data: [DONE]"],
        [_line("<|respond|>stop", idx=None), "data: [DONE]"],
        [_line("<|respond|>stop", idx=False), "data: [DONE]"],
        [_line("<|respond|>stop", idx=0.0), "data: [DONE]"],
        [_line("<|respond|>stop", idx=1), "data: [DONE]"],
        [_line("<|respond|>stop"), "data: [DONE]", _line("stop")],
        [_line("<|respond|>stop")],
    ]
    for lines in bad_streams:
        body = ("\n\n".join(lines) + "\n\n").encode("utf-8")
        async with httpx.AsyncClient(
            transport=httpx.MockTransport(lambda _req, b=body: httpx.Response(200, content=b))
        ) as client:
            planner = VllmDuplexPlanner(_SETTINGS, client=client)
            with pytest.raises(PlannerError):
                await planner.plan(_CTX)
            await planner.close()

    for good in (
        "\n<|respond|>move 10,20\nclick<|im_end|>",
        "<|respond|>move 10,20\nclick<|im_end|>\n",
    ):
        async with _client([(good, 248046)], []) as client:
            planner = VllmDuplexPlanner(_SETTINGS, client=client)
            res = await planner.plan(_CTX)
            assert res.action.kind is ActionKind.CLICK
            await planner.close()


async def test_v32_gateway_deferred_goal_pending_speech_confirm_and_stale_stream_frame() -> None:
    bodies: list[dict[str, Any]] = []
    outputs = [
        ("<|respond|>inspect", 248046),
        ("<|silent|>", 248070),
        ("<|respond|>confirm 2000 12,34 : Delete?", 248046),
        ("<|respond|>confirm cancel", 248046),
        ("<|respond|>hangup", 248046),
    ]
    async with _client(outputs, bodies) as client:
        planner = VllmDuplexPlanner(_SETTINGS, client=client)
        app = create_gateway_app(AppSettings(duplex=_SETTINGS), planner=planner)
        with TestClient(app) as tc, tc.websocket_connect("/ws/session") as ws:
            welcome = ws.receive_json()
            assert welcome["type"] == "welcome" and welcome["prompt_protocol"] == "v32_stream"
            ws.send_json({"type": "goal.set", "goal": "打开文档", "revision": 1})
            assert ws.receive_json()["type"] == "goal.ack"
            ws.send_json(
                {
                    "type": "frame.push",
                    "frame_seq": 1,
                    "captured_ms": 1000,
                    "action_seq": 0,
                    "image_b64": "ZnJhbWU=",
                    "digest": "A",
                }
            )
            assert ws.receive_json()["type"] == "frame.ack"

            # 1. Final chatter -> inspect must NOT pollute Goal.
            ws.send_json(
                {"type": "goal.steer", "revision": 1, "text": "背景聊天", "auto_plan": True}
            )
            assert ws.receive_json()["type"] == "goal.steered"
            prop1 = ws.receive_json()
            assert (
                prop1["type"] == "action.proposal"
                and prop1["action"]["reason"] == "skydive_inspect"
            )
            assert prop1["goal"] == "打开文档"

            # 2. Final incomplete clause -> silent moves to Pending speech without polluting Goal.
            ws.send_json(
                {"type": "goal.steer", "revision": 1, "text": "放入那个", "auto_plan": True}
            )
            assert ws.receive_json()["type"] == "goal.steered"
            prop2 = ws.receive_json()
            assert prop2["action"]["reason"] == "skydive_pending_speech"
            assert prop2["goal"] == "打开文档"

            # 3. Confirm card created (non-terminal) -> rendered on next turn.
            ws.send_json({"type": "turn.request", "revision": 1})
            prop3 = ws.receive_json()
            assert prop3["action"]["action"] == "ask" and prop3["action"]["label"] == "v32_confirm"

            # 4. Confirm cancel withdraws pending confirm card.
            ws.send_json({"type": "turn.request", "revision": 1})
            prop4 = ws.receive_json()
            assert prop4["action"]["reason"] == "skydive_confirm_cancel"

            # 5. Live hangup is NOT swallowed as partial.hold.
            ws.send_json(
                {
                    "type": "goal.partial_steer",
                    "revision": 1,
                    "seq": 1,
                    "utterance_id": "u-hangup",
                    "text": "算了取消",
                }
            )
            prop5 = ws.receive_json()
            assert (
                prop5["type"] == "action.proposal" and prop5["action"]["reason"] == "skydive_hangup"
            )

    t0, _t1, t2, t3, t4 = (b["messages"][-1]["content"][1]["text"] for b in bodies)
    assert 'Goal: ["打开文档"]' in t0 and "背景聊天" not in t0.splitlines()[1]
    assert 'Goal: ["打开文档"]' in t2 and 'Pending speech: ["放入那个"]' in t2
    assert "Pending confirmation:" in t3 and '"reason":"Delete?"' in t3
    assert "Pending confirmation:" not in t4

    # Late pre-action stream frame (action_seq=0 < receipt action_seq=1) must not mark effect changed.
    def _img_frame(level: int, *, seq: int, action_seq: int) -> FrameRecord:
        buf = io.BytesIO()
        Image.new("L", (128, 72), level).save(buf, format="JPEG")
        return replace(
            _FRAME,
            frame_seq=seq,
            captured_ms=seq * 100,
            jpeg_bytes=buf.getvalue(),
            digest=str(level),
            action_seq=action_seq,
        )

    session = SessionState("s")
    _remember_proposal_frame(session, "a1", _img_frame(0, seq=1, action_seq=0))
    _record_action_receipt(
        session,
        {
            "action_id": "a1",
            "ok": True,
            "action_seq": 1,
            "action": {"kind": "click", "x": 1, "y": 2},
        },
    )
    _reconcile_action_effect(session, _img_frame(240, seq=2, action_seq=0), is_stream=True)
    assert session.history[0]["effect"] == "unknown"
    _reconcile_action_effect(session, _img_frame(0, seq=3, action_seq=1), is_stream=False)
    assert session.history[0]["effect"] == "unchanged"


async def test_v32_controller_confirm_guard_and_cancel_lifecycle() -> None:
    import asyncio

    import uvicorn

    from mysky.client.controller import MySkyController
    from mysky.config import SafetySettings
    from mysky.runtime.virtual import VirtualDesktopRuntime

    async def _run_seq(
        replies: list[tuple[str, int]],
        *,
        confirm_callback: Any = None,
    ) -> tuple[Any, VirtualDesktopRuntime, list[dict[str, Any]]]:
        bodies: list[dict[str, Any]] = []
        dev = VirtualDesktopRuntime()
        cfg = AppSettings(duplex=_SETTINGS, safety=SafetySettings(mode="autonomous"))
        async with _client(list(replies), bodies) as hc:
            app = create_gateway_app(cfg, planner=VllmDuplexPlanner(_SETTINGS, client=hc))
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
            )
            task = asyncio.create_task(server.serve())
            try:
                while not server.started:
                    await asyncio.sleep(0.01)
                port = server.servers[0].sockets[0].getsockname()[1]
                ctl = MySkyController(dev, cfg, confirm_callback=confirm_callback)
                summary = await asyncio.wait_for(
                    ctl.run_goal("Clean up", gateway_url=f"ws://127.0.0.1:{port}/ws/session"),
                    10.0,
                )
                return summary, dev, bodies
            finally:
                server.should_exit = True
                await task

    # 1. Confirm card followed by unapproved click must fail closed without clicking.
    res_block, dev_block, _ = await _run_seq(
        [
            ("<|respond|>confirm 5000 500,500 : Delete file?", 248046),
            ("<|respond|>move 500,500\nclick", 248046),
        ]
    )
    assert res_block.completed is False
    assert dev_block.buttons[0].clicked_count == 0

    # 2. Confirm card followed by confirm cancel withdraws card without incrementing Step, then click succeeds.
    res_ok, dev_ok, bodies_ok = await _run_seq(
        [
            ("<|respond|>confirm 5000 500,500 : Delete file?", 248046),
            ("<|respond|>confirm cancel", 248046),
            ("<|respond|>move 500,500\nclick", 248046),
            ("<|respond|>stop", 248046),
        ]
    )
    assert res_ok.completed is True and res_ok.reason == "skydive_stop"
    assert dev_ok.buttons[0].clicked_count == 1
    p1 = bodies_ok[1]["messages"][-1]["content"][1]["text"]
    p2 = bodies_ok[2]["messages"][-1]["content"][1]["text"]
    assert "Pending confirmation:" in p1 and "\nStep: 0\n" in p1
    assert "Pending confirmation:" not in p2 and "\nStep: 0\n" in p2


async def test_v32_single_source_confirm_live_expiry_overlap_and_pending_timeout(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import asyncio

    import uvicorn

    from mysky.client.controller import MySkyController
    from mysky.config import SafetySettings
    from mysky.gateway import server as gw_server
    from mysky.protocol import DesktopAction
    from mysky.runtime.virtual import VirtualDesktopRuntime

    # 1. Single-source v32_control classification
    assert v32_control(DesktopAction(ActionKind.ASK, label="v32_confirm")) == "confirm"
    assert v32_control(DesktopAction(ActionKind.DONE, reason="skydive_hangup")) == "hangup"
    assert (
        v32_control(DesktopAction(ActionKind.NOOP, reason="skydive_confirm_cancel"))
        == "confirm_cancel"
    )
    assert v32_control(DesktopAction(ActionKind.NOOP, reason="skydive_inspect")) == "inspect"
    assert (
        v32_control(DesktopAction(ActionKind.NOOP, reason="skydive_pending_speech"))
        == "pending_speech"
    )
    assert v32_control(DesktopAction(ActionKind.CLICK, target=NormCoord(1, 2))) is None

    async def _run_app(
        transport_fn: Any,
        *,
        goal: str = "Clean up",
        start_in_barge_in: bool = False,
        **ctl_kwargs: Any,
    ) -> tuple[Any, VirtualDesktopRuntime]:
        dev = VirtualDesktopRuntime()
        cfg = AppSettings(duplex=_SETTINGS, safety=SafetySettings(mode="autonomous", max_steps=10))
        async with httpx.AsyncClient(transport=httpx.MockTransport(transport_fn)) as hc:
            app = create_gateway_app(cfg, planner=VllmDuplexPlanner(_SETTINGS, client=hc))
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
            )
            task = asyncio.create_task(server.serve())
            try:
                while not server.started:
                    await asyncio.sleep(0.01)
                port = server.servers[0].sockets[0].getsockname()[1]
                ctl = MySkyController(dev, cfg, **ctl_kwargs)
                summary = await asyncio.wait_for(
                    ctl.run_goal(
                        goal,
                        gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                        start_in_barge_in=start_in_barge_in,
                    ),
                    10.0,
                )
                return summary, dev
            finally:
                server.should_exit = True
                await task

    def _sse(content: str, stop: int = 248046, rid: str = "r") -> httpx.Response:
        ch = {
            "index": 0,
            "delta": {"content": content},
            "finish_reason": "stop",
            "stop_reason": stop,
        }
        body = f"data: {json.dumps({'id': rid, 'choices': [ch]})}\n\ndata: [DONE]\n\n"
        return httpx.Response(200, content=body.encode())

    # 2. Approved confirm card clears on gateway; expired confirm card does not block later click.
    bodies_approve: list[dict[str, Any]] = []
    q_approve = iter(
        [
            _sse("<|respond|>confirm 60000 500,500 : Delete?"),
            _sse("<|respond|>move 500,500\nclick"),
            _sse("<|respond|>stop"),
        ]
    )
    sum_app, dev_app = await _run_app(
        lambda r: (bodies_approve.append(json.loads(r.content)), next(q_approve))[1],
        confirm_callback=lambda _a, _r: True,
    )
    assert sum_app.completed is True and dev_app.buttons[0].clicked_count == 1
    assert "Pending confirmation:" in bodies_approve[1]["messages"][-1]["content"][1]["text"]
    assert "Pending confirmation:" not in bodies_approve[2]["messages"][-1]["content"][1]["text"]

    q_exp = iter(
        [
            _sse("<|respond|>confirm 100 440,440 : Brief?"),
            _sse("<|respond|>sleep 250"),
            _sse("<|respond|>move 500,500\nclick"),
            _sse("<|respond|>stop"),
        ]
    )
    sum_exp, dev_exp = await _run_app(lambda _r: next(q_exp), confirm_callback=None)
    assert sum_exp.completed is True and dev_exp.buttons[0].clicked_count == 1

    # 3. Live partial speech cannot click past an active gateway confirm card.
    holds: list[str] = []
    ctl_ref: list[MySkyController] = []
    q_live = iter(
        [
            _sse("<|respond|>confirm 60000 500,500 : Save?"),
            _sse("<|respond|>move 500,500\nclick"),
        ]
    )

    def _on_live_step(n: int, _a: Any, _r: Any) -> None:
        if n == 1:
            ctl = ctl_ref[0]
            ctl.barge_in()
            ctl.hold_barge_in()
            ctl.partial_steer("帮我点一下", utterance_id="u-live-card")

    def _on_live_trace(ev: dict[str, Any]) -> None:
        if ev.get("kind") == "step.partial_hold":
            holds.append(str(ev.get("reason") or ""))
            ctl_ref[0].cancel()

    dev_live = VirtualDesktopRuntime()
    cfg_live = AppSettings(duplex=_SETTINGS, safety=SafetySettings(mode="autonomous", max_steps=10))
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _r: next(q_live))) as hc:
        app = create_gateway_app(cfg_live, planner=VllmDuplexPlanner(_SETTINGS, client=hc))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            ctl = MySkyController(
                dev_live,
                cfg_live,
                on_step=_on_live_step,
                on_trace=_on_live_trace,
                confirm_callback=lambda _a, _r: False,
            )
            ctl_ref.append(ctl)
            await asyncio.wait_for(
                ctl.run_goal("Save", gateway_url=f"ws://127.0.0.1:{port}/ws/session"), 5.0
            )
        finally:
            server.should_exit = True
            await srv_task
    assert dev_live.buttons[0].clicked_count == 0
    assert holds == ["confirm_required"]

    # 4. Overlapping final steer preserves the preempted clause in gateway queue.
    overlap_bodies: list[dict[str, Any]] = []
    overlap_ctl: list[MySkyController] = []

    async def _overlap_handler(req: httpx.Request) -> httpx.Response:
        overlap_bodies.append(json.loads(req.content))
        idx = len(overlap_bodies)
        if idx == 1:
            return _sse("<|respond|>move 20,30")
        if idx == 2:
            await asyncio.sleep(0.08)
            overlap_ctl[0].steer_goal("项目组")
            await asyncio.sleep(1.0)
        if idx == 3:
            return _sse("<|respond|>move 40,50")
        return _sse("<|respond|>stop")

    dev_ov = VirtualDesktopRuntime()
    cfg_ov = AppSettings(duplex=_SETTINGS, safety=SafetySettings(mode="autonomous", max_steps=10))
    async with httpx.AsyncClient(transport=httpx.MockTransport(_overlap_handler)) as hc:
        app = create_gateway_app(cfg_ov, planner=VllmDuplexPlanner(_SETTINGS, client=hc))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            ctl = MySkyController(
                dev_ov,
                cfg_ov,
                on_step=lambda n, _a, _r: ctl.steer_goal("把报告发给") if n == 1 else None,
            )
            overlap_ctl.append(ctl)
            sum_ov = await asyncio.wait_for(
                ctl.run_goal("打开文档", gateway_url=f"ws://127.0.0.1:{port}/ws/session"), 8.0
            )
        finally:
            server.should_exit = True
            await srv_task
    assert sum_ov.completed is True
    assert sum_ov.goal == "打开文档 | 把报告发给 | 项目组"
    assert (
        'Pending speech: ["把报告发给"]' in overlap_bodies[2]["messages"][-1]["content"][1]["text"]
    )

    # 5. Gateway-owned pending-speech timeout ends empty-goal session cleanly.
    monkeypatch.setattr(gw_server, "_V32_PENDING_SPEECH_TIMEOUT_S", 0.2)
    monkeypatch.setattr(MySkyController, "_STREAMING_INIT_IDLE_TIMEOUT_S", 0.25)
    dev_to = VirtualDesktopRuntime()
    cfg_to = AppSettings(duplex=_SETTINGS, safety=SafetySettings(mode="autonomous", max_steps=10))
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _r: _sse("<|silent|>", stop=248070))
    ) as hc:
        app = create_gateway_app(cfg_to, planner=VllmDuplexPlanner(_SETTINGS, client=hc))
        server = uvicorn.Server(uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error"))
        srv_task = asyncio.create_task(server.serve())
        try:
            while not server.started:
                await asyncio.sleep(0.01)
            port = server.servers[0].sockets[0].getsockname()[1]
            ctl_to = MySkyController(dev_to, cfg_to)

            async def _send_half() -> None:
                await asyncio.sleep(0.05)
                ctl_to.steer_goal("帮我打开")

            feeder = asyncio.create_task(_send_half())
            sum_to = await asyncio.wait_for(
                ctl_to.run_goal(
                    "", gateway_url=f"ws://127.0.0.1:{port}/ws/session", start_in_barge_in=True
                ),
                5.0,
            )
            await feeder
        finally:
            server.should_exit = True
            await srv_task
    assert sum_to.completed is False and sum_to.reason == "streaming_utterance_discarded"


async def test_v32_inflight_confirm_expiry_inspect_preservation_and_open_live_uids() -> None:
    import asyncio

    import uvicorn

    from mysky.client.controller import MySkyController
    from mysky.config import SafetySettings
    from mysky.runtime.virtual import VirtualDesktopRuntime

    def _sse(content: str, stop: int = 248046, rid: str = "r4") -> httpx.Response:
        ch = {
            "index": 0,
            "delta": {"content": content},
            "finish_reason": "stop",
            "stop_reason": stop,
        }
        body = f"data: {json.dumps({'id': rid, 'choices': [ch]})}\n\ndata: [DONE]\n\n"
        return httpx.Response(200, content=body.encode())

    # 1. Confirm card expiring mid-inference drops stale click on both normal and live paths.
    async def _run_inflight(*, live: bool) -> tuple[int, list[str]]:
        dev = VirtualDesktopRuntime()
        cfg = AppSettings(duplex=_SETTINGS, safety=SafetySettings(mode="autonomous", max_steps=10))
        bodies: list[dict[str, Any]] = []
        holds: list[str] = []
        ctl_box: list[MySkyController] = []

        async def _handler(req: httpx.Request) -> httpx.Response:
            bodies.append(json.loads(req.content))
            n = len(bodies)
            if n == 1:
                return _sse("<|respond|>confirm 1350 500,500 : Save?")
            if n == 2:
                await asyncio.sleep(1.45 if live else 0.55)
                return _sse("<|respond|>move 500,500\nclick")
            return _sse("<|respond|>stop")

        def _on_step(n: int, _a: Any, _r: Any) -> None:
            if n == 1 and live:
                c = ctl_box[0]
                c.barge_in()
                c.hold_barge_in()
                c.partial_steer("帮我点", utterance_id="u-exp")

        def _on_trace(ev: dict[str, Any]) -> None:
            if ev.get("kind") == "step.partial_hold":
                holds.append(str(ev.get("reason") or ""))
                ctl_box[0].cancel()

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as hc:
            app = create_gateway_app(cfg, planner=VllmDuplexPlanner(_SETTINGS, client=hc))
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
            )
            task = asyncio.create_task(server.serve())
            try:
                while not server.started:
                    await asyncio.sleep(0.01)
                port = server.servers[0].sockets[0].getsockname()[1]
                ctl = MySkyController(
                    dev,
                    cfg,
                    on_step=_on_step,
                    on_trace=_on_trace,
                    confirm_callback=lambda _a, _r: False,
                )
                ctl_box.append(ctl)
                await asyncio.wait_for(
                    ctl.run_goal("Save", gateway_url=f"ws://127.0.0.1:{port}/ws/session"), 6.0
                )
            finally:
                server.should_exit = True
                await task
        assert "Pending confirmation:" in bodies[1]["messages"][-1]["content"][1]["text"]
        return dev.buttons[0].clicked_count, holds

    assert (await _run_inflight(live=False))[0] == 0
    live_clicks, live_holds = await _run_inflight(live=True)
    assert live_clicks == 0 and live_holds == ["confirm_expired"]

    # 2. inspect drops only new chatter, preserves prior silent clause (including empty-goal wait),
    # and multi-UID partial_steer preserves earlier open UID text in Pending live speech.
    bodies_ws: list[dict[str, Any]] = []
    q_ws = [
        ("<|silent|>", 248070),
        ("<|silent|>", 248070),
        ("<|silent|>", 248070),
        ("<|silent|>", 248070),
        ("<|respond|>inspect", 248046),
        ("<|respond|>move 10,20", 248046),
    ]
    async with _client(q_ws, bodies_ws) as hc:
        app = create_gateway_app(
            AppSettings(duplex=_SETTINGS), planner=VllmDuplexPlanner(_SETTINGS, client=hc)
        )
        with TestClient(app) as tc, tc.websocket_connect("/ws/session") as ws:
            assert ws.receive_json()["type"] == "welcome"
            ws.send_json({"type": "goal.set", "goal": "", "revision": 1, "streaming_start": True})
            assert ws.receive_json()["type"] == "goal.ack"
            ws.send_json({"type": "frame.push", "frame_seq": 1, "image_b64": "ZnJhbWU="})
            assert ws.receive_json()["type"] == "frame.ack"
            for seq_i, (uid, txt) in enumerate(
                [("a", "把报告"), ("a", "把报告发给"), ("b", "项目组")], start=1
            ):
                ws.send_json(
                    {
                        "type": "goal.partial_steer",
                        "revision": 1,
                        "seq": seq_i,
                        "utterance_id": uid,
                        "text": txt,
                    }
                )
                assert ws.receive_json()["type"] == "partial.hold"
            ws.send_json(
                {"type": "goal.steer", "revision": 1, "text": "把报告发给", "auto_plan": True}
            )
            assert ws.receive_json()["type"] == "goal.steered"
            assert ws.receive_json()["action"]["reason"] == "skydive_pending_speech"
            ws.send_json(
                {"type": "goal.steer", "revision": 1, "text": "今天天气真好", "auto_plan": True}
            )
            assert ws.receive_json()["type"] == "goal.steered"
            assert ws.receive_json()["action"]["reason"] == "skydive_pending_speech"
            ws.send_json({"type": "goal.steer", "revision": 1, "text": "项目组", "auto_plan": True})
            assert ws.receive_json()["type"] == "goal.steered"
            p_final = ws.receive_json()
            assert p_final["goal"] == "把报告发给 | 项目组"
    p_u2 = bodies_ws[2]["messages"][-1]["content"][1]["text"]
    p_cls2 = bodies_ws[5]["messages"][-1]["content"][1]["text"]
    assert 'Pending live speech: ["把报告发给"]' in p_u2
    assert 'Pending speech: ["把报告发给"]' in p_cls2
    assert "今天天气真好" not in p_cls2


async def test_v32_single_commit_clock_snapshot(monkeypatch: pytest.MonkeyPatch) -> None:
    from mysky.gateway import server as gw_server
    from mysky.protocol import DesktopAction
    from mysky.providers import PlannerResult

    class _Sink:
        def __init__(self) -> None:
            self.payload: dict[str, Any] | None = None

        async def send_json(self, payload: dict[str, Any]) -> None:
            self.payload = payload

    class _FixedPlanner:
        async def plan(self, _ctx: TurnContext) -> PlannerResult:
            return PlannerResult(
                DesktopAction(ActionKind.CLICK, target=NormCoord(500, 500)),
                1.0,
                "fixed",
                "<|respond|>move 500,500\nclick",
            )

    state = gw_server.GatewayAppState(AppSettings(duplex=_SETTINGS), _FixedPlanner())  # type: ignore[arg-type]
    ws = _Sink()
    for live in (False, True):
        for phase in ("boundary", "expired"):
            reads: list[int] = []
            armed = [False]
            base = 10_000

            def _fake_now(
                _reads: list[int] = reads,
                _armed: list[bool] = armed,
                _phase: str = phase,
                _base: int = base,
            ) -> int:
                if not _armed[0]:
                    return _base
                off = 3000 if (_phase == "expired" or len(_reads) >= 1) else 2999
                _reads.append(off)
                return _base + off

            monkeypatch.setattr(gw_server, "now_ms", _fake_now)
            sess = SessionState(
                "s-snap", goal="Save", revision=1, latest_frame=_FRAME, platform_os="linux"
            )
            sess.v32_pending_confirm = PendingConfirmView(
                card_id="card-0001",
                window="editor",
                action_summary="confirm 3000 500,500 : Save?",
                reason="Save?",
                target=(500, 500),
                created_ts_ms=base,
                expires_at_ms=base + 3000,
            )
            ctx = gw_server._build_turn_context(
                sess, v32=True, frame=_FRAME, step=1, streaming_partial=live
            )
            assert isinstance(ctx, V32TurnContext) and ctx.pending_confirmation is not None
            armed[0] = True
            ws.payload = None
            if live:
                await gw_server._run_plan_task(
                    ws,  # type: ignore[arg-type]
                    sess,
                    state,
                    plan_seq=sess.partial_plan_seq,
                    partial=True,
                    client_seq=1,
                    utterance_id="u1",
                    ctx=ctx,
                )
            else:
                await gw_server._run_plan_task(
                    ws,  # type: ignore[arg-type]
                    sess,
                    state,
                    plan_seq=sess.plan_seq,
                    ctx=ctx,
                )
            assert ws.payload is not None
            assert len(reads) == 1
            if phase == "boundary":
                assert ws.payload["type"] == "action.proposal"
                assert ws.payload["action"]["action"] == "click"
                assert ws.payload["confirm"] is not None
                assert ws.payload["confirm"]["card_id"] == "card-0001"
            elif live:
                assert ws.payload["type"] == "partial.hold"
                assert ws.payload["reason"] == "confirm_expired"
            else:
                assert ws.payload["type"] == "action.proposal"
                assert ws.payload["action"]["action"] == "noop"
                assert ws.payload["action"]["reason"] == "skydive_confirm_expired"
                assert ws.payload["confirm"] is None


async def test_v32_preempted_inspect_preserves_and_rejudges_prefix() -> None:
    import asyncio

    import uvicorn

    from mysky.client.controller import MySkyController
    from mysky.config import SafetySettings
    from mysky.runtime.virtual import VirtualDesktopRuntime

    def _sse(content: str, stop: int = 248046, rid: str = "r5") -> httpx.Response:
        ch = {
            "index": 0,
            "delta": {"content": content},
            "finish_reason": "stop",
            "stop_reason": stop,
        }
        body = f"data: {json.dumps({'id': rid, 'choices': [ch]})}\n\ndata: [DONE]\n\n"
        return httpx.Response(200, content=body.encode())

    async def _run_case(
        *,
        empty: bool,
        overlap: bool,
        first_clause: str,
        second_clause: str | None,
    ) -> tuple[bool, str, str, list[str]]:
        dev = VirtualDesktopRuntime()
        cfg = AppSettings(duplex=_SETTINGS, safety=SafetySettings(mode="autonomous", max_steps=12))
        bodies: list[dict[str, Any]] = []
        hand = asyncio.Event()
        first_seen = asyncio.Event()
        pending_seen = asyncio.Event()
        bg_seen = asyncio.Event()
        first_calls = 0

        def _on_step(n: int, a: Any, _r: Any) -> None:
            if n == 1 and not empty:
                hand.set()
            if a.reason == "skydive_pending_speech":
                if not pending_seen.is_set() and not overlap:
                    pending_seen.set()
                else:
                    bg_seen.set()
            if a.reason == "skydive_inspect":
                bg_seen.set()

        def _on_trace(ev: dict[str, Any]) -> None:
            if ev.get("kind") == "step.partial_hold":
                hand.set()

        async def _handler(req: httpx.Request) -> httpx.Response:
            nonlocal first_calls
            b = json.loads(req.content)
            bodies.append(b)
            p = b["messages"][-1]["content"][-1]["text"]
            if "Mode: live" in p:
                return _sse("<|silent|>", stop=248070, rid=f"r-{len(bodies)}")
            if f'[User speech]: "{first_clause}"' in p:
                first_calls += 1
                first_seen.set()
                if overlap and first_calls == 1:
                    await asyncio.sleep(1.6)
                if second_clause is None:
                    return _sse("<|respond|>move 35,40", rid=f"r-{len(bodies)}")
                return _sse("<|silent|>", stop=248070, rid=f"r-{len(bodies)}")
            if '[User speech]: "今天天气真好"' in p:
                return _sse("<|respond|>inspect", rid=f"r-{len(bodies)}")
            if second_clause is not None and f'[User speech]: "{second_clause}"' in p:
                return _sse("<|respond|>move 35,40", rid=f"r-{len(bodies)}")
            if len(bodies) == 1:
                return _sse("<|respond|>move 25,30", rid=f"r-{len(bodies)}")
            return _sse("<|respond|>stop", rid=f"r-{len(bodies)}")

        async with httpx.AsyncClient(transport=httpx.MockTransport(_handler)) as hc:
            app = create_gateway_app(cfg, planner=VllmDuplexPlanner(_SETTINGS, client=hc))
            server = uvicorn.Server(
                uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
            )
            srv_task = asyncio.create_task(server.serve())
            try:
                while not server.started:
                    await asyncio.sleep(0.01)
                port = server.servers[0].sockets[0].getsockname()[1]
                ctl = MySkyController(dev, cfg, on_step=_on_step, on_trace=_on_trace)
                if empty:
                    ctl.arm_streaming_start()
                    assert ctl.partial_steer(first_clause, utterance_id="u1")
                run_task = asyncio.create_task(
                    ctl.run_goal(
                        "" if empty else "打开文档",
                        gateway_url=f"ws://127.0.0.1:{port}/ws/session",
                        start_in_barge_in=empty,
                    )
                )
                await asyncio.wait_for(hand.wait(), 3.0)
                assert ctl.steer_goal(first_clause)
                await asyncio.wait_for(first_seen.wait(), 3.0)
                if overlap:
                    await asyncio.sleep(0.08)
                else:
                    await asyncio.wait_for(pending_seen.wait(), 3.0)
                assert ctl.steer_goal("今天天气真好")
                await asyncio.wait_for(bg_seen.wait(), 3.0)
                if second_clause is not None:
                    await asyncio.sleep(0.15)
                    assert ctl.steer_goal(second_clause)
                summary = await asyncio.wait_for(run_task, 5.0)
            finally:
                if not run_task.done():
                    ctl.cancel()
                    await run_task
                server.should_exit = True
                await srv_task
        final_prompts = [
            b["messages"][-1]["content"][-1]["text"]
            for b in bodies
            if "Mode: final" in b["messages"][-1]["content"][-1]["text"]
        ]
        return summary.completed, summary.goal, summary.reason, final_prompts

    # 1. Existing goal + preempted inspect + continuation preserves first clause.
    ok, goal, _, prompts = await _run_case(
        empty=False, overlap=True, first_clause="把报告发给", second_clause="项目组"
    )
    assert ok is True and goal == "打开文档 | 把报告发给 | 项目组"
    assert 'Pending speech: ["把报告发给"]' in prompts[-1]
    assert "今天天气真好" not in prompts[-1]

    # 2. Empty goal + preempted inspect + continuation preserves first clause.
    ok, goal, _, prompts = await _run_case(
        empty=True, overlap=True, first_clause="把报告发给", second_clause="项目组"
    )
    assert ok is True and goal == "把报告发给 | 项目组"
    assert 'Pending speech: ["把报告发给"]' in prompts[-1]
    assert "今天天气真好" not in prompts[-1]

    # 3. Empty goal + complete clause preempted by inspect rejudges without further speech.
    ok, goal, _, prompts = await _run_case(
        empty=True, overlap=True, first_clause="打开设置", second_clause=None
    )
    assert ok is True and goal == "打开设置"
    assert '[User speech]: "打开设置"' in prompts[-1]

    # 4. Empty goal + already-judged silent followed by inspect keeps waiting for continuation.
    ok, goal, _, prompts = await _run_case(
        empty=True, overlap=False, first_clause="把报告发给", second_clause="项目组"
    )
    assert ok is True and goal == "把报告发给 | 项目组"
    assert 'Pending speech: ["把报告发给"]' in prompts[-1]
    assert "今天天气真好" not in prompts[-1]


def test_v32_held_pointer_observation_and_drag_receipt_contract() -> None:
    card = PendingConfirmView("c1", "Browser", "confirm 3000 200,300 : Drop?", "Drop?")
    ctx_base = V32TurnContext(
        "s",
        1,
        2,
        "drag video left",
        _FRAME,
        platform_os="macOS",
        steering_text="再往左一点",
        pending_confirmation=card,
        history=(
            {
                "action": {"kind": "drag_start", "x": 500, "y": 320, "end_x": 450, "end_y": 320},
                "ok": True,
                "effect": "changed",
            },
        ),
    )
    obs_unheld = observation_from_context(ctx_base)
    text_unheld = render_v32_observation(obs_unheld, include_image_placeholder=False)
    assert "Held pointer:" not in text_unheld
    assert obs_unheld.recent_command == ReconciledReceipt(
        1, "drag_start", "ok", "changed", "450,320"
    )

    ctx_held = replace(ctx_base, held_pointer=HeldPointer(button="left", x=450, y=320))
    obs_held = observation_from_context(ctx_held)
    text_held = render_v32_observation(obs_held, include_image_placeholder=False)
    lines = text_held.splitlines()
    assert lines.index('[User speech]: "再往左一点"') + 1 == lines.index(
        'Held pointer: {"button":"left","x":450,"y":320}'
    )
    assert lines.index('Held pointer: {"button":"left","x":450,"y":320}') + 1 == next(
        i for i, ln in enumerate(lines) if ln.startswith("Pending confirmation: ")
    )

    for summary, exp_action, exp_arg in (
        ({"kind": "drag_start", "x": 500, "y": 320}, "drag_start", "500,320"),
        (
            {"kind": "drag_start", "x": 500, "y": 320, "end_x": 450, "end_y": 320},
            "drag_start",
            "450,320",
        ),
        ({"kind": "drag_move", "x": 300, "y": 320}, "drag_move", "300,320"),
        ({"kind": "release"}, "release", ""),
        ({"kind": "release", "x": 200, "y": 320}, "release", "200,320"),
        ({"kind": "drag", "x": 100, "y": 100, "end_x": 200, "end_y": 200}, "drag", "100,100"),
    ):
        rec = history_entry_to_v32_receipt(
            {"action": summary, "ok": True, "effect": "changed"}, step=3, platform_os="darwin"
        )
        assert rec == ReconciledReceipt(3, exp_action, "ok", "changed", exp_arg)

    assert (
        parse_v32_stream_output(
            "<|respond|>move 500,320\ndrag", mode="active", platform_os="darwin"
        ).desktop_action
        == parse_v32_stream_output(
            "<|respond|>move 500,320\ndrag left", mode="active", platform_os="darwin"
        ).desktop_action
    )
    assert (
        parse_v32_stream_output(
            "<|respond|>release", mode="active", platform_os="darwin"
        ).desktop_action
        == parse_v32_stream_output(
            "<|respond|>sleep 50\nrelease", mode="active", platform_os="darwin"
        ).desktop_action
    )
