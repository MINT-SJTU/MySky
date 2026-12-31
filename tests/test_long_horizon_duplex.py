"""Long-running stock vLLM sessions and reasoning-free action history."""

from __future__ import annotations

import base64
import json
from dataclasses import replace

import httpx
import pytest

from mysky.cli import main
from mysky.config import AppSettings, DuplexSettings, SafetySettings
from mysky.duplex import VllmDuplexPlanner, strip_duplex_control_tags
from mysky.protocol import ActionKind, FrameRecord
from mysky.providers import PlannerError, TurnContext
from mysky.ui_server import UiSettings


def _turn(step: int) -> TurnContext:
    frame = FrameRecord(
        frame_seq=step,
        captured_ms=step * 100,
        width=1280,
        height=720,
        jpeg_bytes=f"frame-{step}".encode(),
        digest=str(step),
        window_title="Editor",
        ax_tree=f"[1] AXButton 'Save-{(step + 1) // 6}' center=(100,200)",
    )
    return TurnContext("editor", 1, step, "Save the file", frame)


def _response(text: str) -> httpx.Response:
    choice = {"delta": {"content": text}, "finish_reason": "stop"}
    data = json.dumps({"choices": [choice]})
    return httpx.Response(200, content=f"data: {data}\n\ndata: [DONE]\n\n".encode())


async def test_fifty_turns_preserve_prefix_images_actions_and_ax() -> None:
    requests: list[bytes] = []
    reply = ""

    def handle(request: httpx.Request) -> httpx.Response:
        requests.append(request.content)
        return _response(reply)

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        planner = VllmDuplexPlanner(AppSettings().duplex, client=client)
        session = None
        previous = b""
        first = first_image = ax_step = 1
        for step in range(1, 51):
            ctx = _turn(step)
            if step == 13:
                # Both batches are due. Silence and malformed output must leave them pending.
                assert session is not None
                before = [replace(turn) for turn in session.turns]
                reply = "<think>checking</think><|silent|>"
                await planner.plan(replace(ctx, passive_frame=True))
                reply = "<think>stop"
                with pytest.raises(PlannerError):
                    await planner.plan(ctx)
                assert session.turns == before
                assert session.last_ax_turn_idx == 10
                assert sum(t.image_b64 is not None for t in session.turns) == 6

            reply = f"move {step},200\nclick"
            result = await planner.plan(ctx)
            assert result.action.kind is ActionKind.CLICK
            if session is None:
                session = planner._sessions["editor"]
            assert planner._sessions["editor"] is session
            if step >= 7 and step % 3 == 1:
                first_image += 3
                if step - first + 3 > 12:
                    first += 4
            else:
                assert requests[-1].startswith(previous)
            # Compare the actual HTTP bytes through the final user message.
            # httpx versions differ in the whitespace between JSON fields.
            previous = requests[-1].partition(b'"temperature"')[0].rsplit(b"]", 1)[0]
            assert previous.endswith(b"}")
            msgs = json.loads(requests[-1])["messages"]
            assert len(session.turns) == step - first + 1 <= 12
            assert len(msgs) == 2 * len(session.turns)
            actions = [f"<|respond|>move {i},200\nclick" for i in range(first, step + 1)]
            assert [t.assistant_content for t in session.turns] == actions
            assert [m["content"] for m in msgs[2::2]] == actions[:-1]
            images = [
                base64.b64encode(_turn(i).frame.jpeg_bytes).decode()
                for i in range(first_image, step + 1)
            ]
            assert [t.image_b64 for t in session.turns if t.image_b64] == images
            assert [
                m["content"][0]["image_url"]["url"]
                for m in msgs[1::2]
                if isinstance(m["content"], list)
            ] == ["data:image/jpeg;base64," + image for image in images]
            if ax_step < first_image or step % 6 == 5:
                ax_step = step
            assert session.last_ax_turn_idx == ax_step - first
            assert ctx.frame.ax_tree in session.turns[ax_step - first].user_text
            assert json.dumps(msgs).count(ctx.frame.ax_tree) == 1
        await planner.close()


async def test_passive_action_clears_evicted_ax_until_next_active_turn() -> None:
    cfg = DuplexSettings(max_image_rounds=2, evict_image_rounds=1, max_session_turns=2)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: _response("stop"))
    ) as client:
        planner = VllmDuplexPlanner(cfg, client=client)
        await planner.plan(_turn(1))
        await planner.plan(_turn(2))
        session = planner._sessions["editor"]
        assert session.last_ax_turn_idx == 0
        await planner.plan(replace(_turn(3), passive_frame=True))
        assert session.last_ax_turn_idx is None
        await planner.plan(_turn(4))
        assert session.last_ax_turn_idx == 1
        assert _turn(4).frame.ax_tree in session.turns[1].user_text
        await planner.close()


async def test_compact_history_has_its_own_text_eviction_schedule() -> None:
    cfg = DuplexSettings(max_image_rounds=1, max_session_turns=5, evict_text_turns=3)
    async with httpx.AsyncClient(
        transport=httpx.MockTransport(lambda _: _response("stop"))
    ) as client:
        planner = VllmDuplexPlanner(cfg, client=client)
        for step, length in enumerate([1, 2, 3, 4, 5, 3, 4, 5, 3], 1):
            await planner.plan(_turn(step))
            session = planner._sessions["editor"]
            assert len(session.turns) == length
            assert session.last_ax_turn_idx is None
            assert all(t.image_b64 is None for t in session.turns)
        await planner.close()


def test_defaults_and_window_overrides(monkeypatch: pytest.MonkeyPatch) -> None:
    from mysky.config import GatewaySettings

    monkeypatch.delenv("MYSKY_MAX_STEPS", raising=False)
    monkeypatch.delenv("MYSKY_JPEG_QUALITY", raising=False)
    monkeypatch.delenv("MYSKY_DUPLEX_MAX_SESSION_TURNS", raising=False)
    monkeypatch.delenv("MYSKY_DUPLEX_EVICT_TEXT_TURNS", raising=False)
    assert (
        SafetySettings.from_env().max_steps
        == AppSettings().safety.max_steps
        == UiSettings().max_steps
        == 40
    )
    assert GatewaySettings().jpeg_quality == GatewaySettings.from_env().jpeg_quality == 85
    assert DuplexSettings.from_env().max_session_turns == 12
    assert DuplexSettings.from_env().evict_text_turns == 4
    monkeypatch.setenv("MYSKY_MAX_STEPS", "17")
    monkeypatch.setenv("MYSKY_DUPLEX_EVICT_TEXT_TURNS", "3")
    assert UiSettings.from_app_settings(AppSettings.from_env()).max_steps == 17
    assert DuplexSettings.from_env().evict_text_turns == 3
    assert main(["gateway", "--duplex-evict-text-turns", "0"]) == 2
    monkeypatch.setenv("MYSKY_DUPLEX_EVICT_TEXT_TURNS", "0")
    with pytest.raises(ValueError, match="evict_text_turns"):
        DuplexSettings.from_env()


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("<think>\n\n</think>\n\nstop", "stop"),
        (" <ThInK>one\ntwo</THINK>\nmove 100,200; click ", "move 100,200; click"),
        ("<|respond|><think>check</think><think>again</think>stop<|im_end|>", "stop"),
        ("<think>check</think>", ""),
        ("<think>check</think> <|silent|>", "<|silent|>"),
    ],
)
def test_reasoning_prefixes(raw: str, expected: str) -> None:
    assert strip_duplex_control_tags(raw) == expected


@pytest.mark.parametrize("action", ["move 100,200\nclick", '{"action":"click","x":100,"y":200}'])
async def test_reasoning_is_observable_but_never_committed(action: str) -> None:
    raw = f"<think>hidden\nverification</think>\n<|respond|>{action}<|im_end|>"
    responses = iter([raw, "<think>hidden</think><|silent|>", "<think>hidden</think>", raw, raw])
    bodies = []

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _response(next(responses))

    cfg = DuplexSettings(
        enable_thinking=True,
        force_respond=False,
        action_format="json" if action.startswith("{") else "skydive_17",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        planner = VllmDuplexPlanner(cfg, client=client)
        result = await planner.plan(_turn(1))
        assert result.raw_text == raw and result.action.kind is ActionKind.CLICK
        passive = replace(_turn(2), passive_frame=True, steering_text=" ")
        assert (await planner.plan(passive)).action.kind is ActionKind.NOOP
        assert (await planner.plan(_turn(2))).action.kind is ActionKind.NOOP
        await planner.plan(replace(passive, steering_text="click", streaming_partial=True))
        await planner.plan(replace(passive, steering_text="click"))
        assert [b["chat_template_kwargs"]["enable_thinking"] for b in bodies] == [
            True,
            False,
            True,
            False,
            True,
        ]
        assert ["logit_bias" in b for b in bodies] == [False, False, False, False, True]
        assert "hidden" not in json.dumps(bodies)
        assert [t.assistant_content for t in planner._sessions["editor"].turns] == [
            f"<|respond|>{action}",
            f"<|respond|>{action}",
        ]
        await planner.close()


@pytest.mark.parametrize(
    "raw",
    [
        "<think>\nmove 1,2\nclick",
        "<THINK><|silent|>",
        "stop<think>",
        "st<think>x</think>op",
        "<think><think></think>stop",
        "</think>stop",
    ],
)
async def test_malformed_reasoning_is_neither_silence_nor_an_action(raw: str) -> None:
    async with httpx.AsyncClient(transport=httpx.MockTransport(lambda _: _response(raw))) as client:
        planner = VllmDuplexPlanner(DuplexSettings(), client=client)
        for passive in (True, False):
            with pytest.raises(PlannerError, match="think"):
                await planner.plan(replace(_turn(1), passive_frame=passive))
            assert not planner._sessions["editor"].turns
        await planner.close()


async def test_single_turn_window_passive_turn2_preserves_goal_prompt() -> None:
    bodies: list[dict[str, object]] = []
    cfg = DuplexSettings(max_image_rounds=1, max_session_turns=1, evict_text_turns=6)

    def handle(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return _response("<|respond|>move 10,20\nclick")

    async with httpx.AsyncClient(transport=httpx.MockTransport(handle)) as client:
        planner = VllmDuplexPlanner(cfg, client=client)
        await planner.plan(_turn(1))
        await planner.plan(replace(_turn(2), passive_frame=True))
        await planner.close()

    turn2_msgs = bodies[1]["messages"]
    assert isinstance(turn2_msgs, list) and len(turn2_msgs) == 2
    content = turn2_msgs[-1]["content"]
    assert isinstance(content, list)
    text = "".join(
        p.get("text", "") for p in content if isinstance(p, dict) and p.get("type") == "text"
    )
    assert "Goal: Save the file" in text
