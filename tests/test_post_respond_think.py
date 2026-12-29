"""Unit tests for opt-in post-`<|respond|>` `<think>...</think>` stripping in `v32_stream`."""

from __future__ import annotations

import json
from typing import Any

import httpx
import pytest

from mysky.config import DuplexSettings
from mysky.duplex import VllmDuplexPlanner, strip_duplex_control_tags
from mysky.protocol import ActionKind, FrameRecord, NormCoord
from mysky.providers import PlannerError, TurnContext


class _WordTokenizer:
    all_special_tokens = ("<custom_tok>",)

    def encode(self, line: str, *, add_special_tokens: bool = False) -> list[int]:
        _ = add_special_tokens
        return list(range(len(line.split())))


def _v32_client(
    replies: list[tuple[str, int]],
    captured: list[dict[str, Any]],
) -> httpx.AsyncClient:
    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        content, stop_reason = replies.pop(0)
        chunk = {
            "id": "req-think",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": content},
                    "finish_reason": "stop",
                    "stop_reason": stop_reason,
                }
            ],
        }
        raw = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
        return httpx.Response(200, content=raw, headers={"content-type": "text/event-stream"})

    return httpx.AsyncClient(transport=httpx.MockTransport(_handler))


def _ctx(step: int) -> TurnContext:
    frame = FrameRecord(step, step * 1000, 1280, 720, f"jpg-{step}".encode(), f"d-{step}", "Editor")
    return TurnContext("s-think", 1, step, "Click target", frame, platform_os="macOS")


def test_allow_post_respond_think_config_default_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MYSKY_DUPLEX_ALLOW_POST_RESPOND_THINK", raising=False)
    assert DuplexSettings().allow_post_respond_think is False
    assert DuplexSettings.from_env().allow_post_respond_think is False

    monkeypatch.setenv("MYSKY_DUPLEX_ALLOW_POST_RESPOND_THINK", "true")
    assert DuplexSettings.from_env().allow_post_respond_think is True

    monkeypatch.setenv("MYSKY_DUPLEX_ALLOW_POST_RESPOND_THINK", "0")
    assert DuplexSettings.from_env().allow_post_respond_think is False

    # Mutual exclusion with enable_thinking=True (direct and via env)
    assert DuplexSettings(allow_post_respond_think=True).allow_post_respond_think is True
    assert DuplexSettings(enable_thinking=True).enable_thinking is True
    with pytest.raises(
        ValueError,
        match="allow_post_respond_think cannot be combined with enable_thinking=True",
    ):
        DuplexSettings(allow_post_respond_think=True, enable_thinking=True)

    monkeypatch.setenv("MYSKY_DUPLEX_ALLOW_POST_RESPOND_THINK", "true")
    monkeypatch.setenv("MYSKY_DUPLEX_ENABLE_THINKING", "true")
    with pytest.raises(
        ValueError,
        match="allow_post_respond_think cannot be combined with enable_thinking=True",
    ):
        DuplexSettings.from_env()


def test_default_disabled_rejects_post_respond_think() -> None:
    raw = "<|respond|><think>brief self check</think>\nmove 10,20\nclick"
    with pytest.raises(PlannerError, match="Unexpected opening think tag"):
        strip_duplex_control_tags(raw, preserve_framing=True)
    with pytest.raises(PlannerError, match="Unexpected opening think tag"):
        strip_duplex_control_tags(raw, preserve_framing=True, allow_post_respond_think=False)


@pytest.mark.asyncio
async def test_v32_planner_default_disabled_rejects_post_respond_think() -> None:
    captured: list[dict[str, Any]] = []
    client = _v32_client(
        [("<|respond|><think>self check</think>\nmove 10,20\nclick<|im_end|>", 248046)],
        captured,
    )
    planner = VllmDuplexPlanner(
        DuplexSettings(prompt_protocol="v32_stream"),
        client=client,
    )
    try:
        with pytest.raises(PlannerError, match="Unexpected opening think tag"):
            await planner.plan(_ctx(1))
        assert len(planner._sessions["s-think"].turns) == 0
    finally:
        await planner.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_v32_planner_enabled_strips_post_respond_think_without_history_leak() -> None:
    captured: list[dict[str, Any]] = []
    secret_a = "PRIVATE_POST_RESPOND_CHECK_A"
    secret_b = "PRIVATE_POST_RESPOND_CHECK_B"
    client = _v32_client(
        [
            (
                f"<|respond|><think>{secret_a}</think>\nmove 10,20\nclick<|im_end|>",
                248046,
            ),
            (
                f"<think>\n\n</think>\n\n<|respond|>\n<think>{secret_b}</think>\n"
                "memo [READ] k=abc\nmove 30,40\nclick<|im_end|>",
                248046,
            ),
            ("<|respond|>stop<|im_end|>", 248046),
        ],
        captured,
    )
    planner = VllmDuplexPlanner(
        DuplexSettings(prompt_protocol="v32_stream", allow_post_respond_think=True),
        client=client,
        memo_tokenizer=_WordTokenizer(),
    )
    try:
        r1 = await planner.plan(_ctx(1))
        assert r1.action.kind is ActionKind.CLICK
        assert r1.action.target == NormCoord(10, 20)
        assert secret_a not in r1.raw_text

        r2 = await planner.plan(_ctx(2))
        assert r2.action.kind is ActionKind.CLICK
        assert r2.action.target == NormCoord(30, 40)
        assert secret_b not in r2.raw_text

        r3 = await planner.plan(_ctx(3))
        assert r3.action.kind is ActionKind.DONE

        turns = planner._sessions["s-think"].turns
        assert [t.assistant_content for t in turns] == [
            "<|respond|>move 10,20\nclick",
            "<|respond|>memo [READ] k=abc\nmove 30,40\nclick",
            "<|respond|>stop",
        ]
        # Subsequent turn messages contain ONLY empty template <think>\n\n</think> shell, zero leak
        serialized = json.dumps(captured[2]["messages"])
        assert secret_a not in serialized
        assert secret_b not in serialized
        assert captured[2]["messages"][2] == {
            "role": "assistant",
            "content": "<think>\n\n</think>\n\n<|respond|>move 10,20\nclick",
            "reasoning_content": "",
        }
        assert captured[2]["messages"][4] == {
            "role": "assistant",
            "content": "<think>\n\n</think>\n\n<|respond|>memo [READ] k=abc\nmove 30,40\nclick",
            "reasoning_content": "",
        }
    finally:
        await planner.close()
        await client.aclose()


@pytest.mark.parametrize(
    ("raw", "match"),
    [
        # 1. <think> after <|silent|>
        ("<|silent|><think>should not think</think>", "Unexpected opening think tag"),
        # 2. Multiple post-respond <think> blocks
        (
            "<|respond|><think>one</think><think>two</think>\nmove 10,20\nclick",
            "Unexpected opening think tag",
        ),
        # 3. Nested <think>
        (
            "<|respond|><think>outer <think>inner</think></think>\nmove 10,20\nclick",
            "Unexpected opening think tag",
        ),
        # 4. Unclosed <think>
        ("<|respond|><think>unclosed\nmove 10,20\nclick", "Unclosed think block"),
        # 5. <think> after action or after memo
        (
            "<|respond|>move 10,20\n<think>late thought</think>\nclick",
            "Unexpected opening think tag",
        ),
        (
            "<|respond|>memo [READ] k=v\n<think>after memo</think>\nmove 10,20\nclick",
            "Unexpected opening think tag",
        ),
        # 6. Stray closing </think>
        ("<|respond|><think>ok</think></think>\nmove 10,20\nclick", "Unexpected closing think tag"),
        # 7. Empty payload after stripping post-respond <think>
        ("<|respond|><think>only thought</think>", "Empty payload"),
        ("<|respond|><think>only thought</think>\n   ", "Empty payload"),
        ("<|respond|><think>only thought</think>\t", "Empty payload"),
        ("<|respond|><think>only thought</think>\r\n", "Empty payload"),
        ("<|respond|><think>only thought</think>\u00a0", "Empty payload"),
        ("<|respond|><think>only thought</think><|im_end|>", "Empty payload"),
        # 8. Reserved token or control character smuggled inside post-respond <think>
        (
            "<|respond|><think>smuggle <|im_end|></think>\nmove 10,20\nclick",
            "Forbidden token",
        ),
        (
            "<|respond|><think>smuggle <|silent|></think>\nmove 10,20\nclick",
            "Forbidden token",
        ),
        (
            "<|respond|><think>bad\x00ctrl</think>\nmove 10,20\nclick",
            "Forbidden token",
        ),
        (
            "<|respond|><think>bad\x7fdel</think>\nmove 10,20\nclick",
            "Forbidden token",
        ),
        (
            "<|respond|><think>bad\x85c1</think>\nmove 10,20\nclick",
            "Forbidden token",
        ),
        (
            "<|respond|><think>bad\x9bcsi</think>\nmove 10,20\nclick",
            "Forbidden token",
        ),
        # 9. Non-space whitespace (\t / \r) inside think tags must not be recognized
        (
            "<|respond|><think\t>bad</think>\nmove 10,20\nclick",
            "Unexpected closing think tag",
        ),
        (
            "<|respond|><think>bad</think\r>\nmove 10,20\nclick",
            "Unclosed think block",
        ),
    ],
)
def test_invalid_post_respond_think_variants_fail_closed(raw: str, match: str) -> None:
    with pytest.raises(PlannerError, match=match):
        strip_duplex_control_tags(raw, preserve_framing=True, allow_post_respond_think=True)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "raw_reply",
    [
        "<|respond|><think\t>tabbed</think\t>\nmove 10,20\nclick<|im_end|>",
        "<|respond|><think\r>cr</think\r>\nmove 10,20\nclick<|im_end|>",
    ],
)
async def test_v32_planner_rejects_tab_or_cr_inside_both_think_tags(raw_reply: str) -> None:
    captured: list[dict[str, Any]] = []
    client = _v32_client([(raw_reply, 248046)], captured)
    planner = VllmDuplexPlanner(
        DuplexSettings(prompt_protocol="v32_stream", allow_post_respond_think=True),
        client=client,
    )
    try:
        with pytest.raises(PlannerError):
            await planner.plan(_ctx(1))
        assert len(planner._sessions["s-think"].turns) == 0
    finally:
        await planner.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_custom_tokenizer_reserved_token_inside_post_respond_think_rejected() -> None:
    captured: list[dict[str, Any]] = []
    client = _v32_client(
        [("<|respond|><think>leak <custom_tok></think>\nmove 10,20\nclick<|im_end|>", 248046)],
        captured,
    )
    planner = VllmDuplexPlanner(
        DuplexSettings(prompt_protocol="v32_stream", allow_post_respond_think=True),
        client=client,
        memo_tokenizer=_WordTokenizer(),
    )
    try:
        with pytest.raises(PlannerError, match="Forbidden token"):
            await planner.plan(_ctx(1))
        assert len(planner._sessions["s-think"].turns) == 0
    finally:
        await planner.close()
        await client.aclose()
