"""Unit tests for opt-in vLLM 0.35.0 native multimodal UUID history cache."""

from __future__ import annotations

import asyncio
import base64
import json
from collections.abc import AsyncIterator
from typing import Any

import httpx
import pytest

from mysky.config import DuplexSettings, PromptProtocol
from mysky.duplex import VllmDuplexPlanner
from mysky.protocol import ActionKind, FrameRecord
from mysky.providers import PlannerError, TurnContext


def _sse_response(
    content: str,
    *,
    stop_reason: Any = 248046,
    req_id: str = "req-1",
) -> httpx.Response:
    chunk = {
        "id": req_id,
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


class _TrackedErrorStream(httpx.AsyncByteStream):
    """Streaming error body that records `aclose()` so tests assert proper cleanup before retry."""

    def __init__(self, payload: bytes, closed_flags: list[bool]) -> None:
        self._payload = payload
        self._closed_flags = closed_flags
        self._idx = len(closed_flags)
        self._closed_flags.append(False)

    async def __aiter__(self) -> AsyncIterator[bytes]:
        if self._payload:
            yield self._payload

    async def aclose(self) -> None:
        self._closed_flags[self._idx] = True


def _mk_frame(seq: int, *, payload: bytes | None = None) -> FrameRecord:
    data = payload if payload is not None else f"jpeg-uuid-frame-{seq}".encode()
    return FrameRecord(
        frame_seq=seq,
        captured_ms=seq * 1000,
        width=1280,
        height=720,
        jpeg_bytes=data,
        digest=f"du-{seq}",
        window_title=f"App-{seq}",
    )


def _mk_ctx(
    session_id: str,
    step: int,
    *,
    revision: int = 1,
    frame: FrameRecord | None = None,
    passive_frame: bool = False,
    streaming_partial: bool = False,
    steering_text: str = "",
) -> TurnContext:
    return TurnContext(
        session_id=session_id,
        revision=revision,
        step=step,
        goal="Click target",
        frame=frame or _mk_frame(step),
        passive_frame=passive_frame,
        streaming_partial=streaming_partial,
        steering_text=steering_text,
        platform_os="macOS",
    )


def _user_messages(body: dict[str, Any]) -> list[dict[str, Any]]:
    return [m for m in body["messages"] if m["role"] == "user"]


def _image_part(user_msg: dict[str, Any]) -> dict[str, Any]:
    content = user_msg["content"]
    assert isinstance(content, list)
    img_parts = [part for part in content if part.get("type") == "image_url"]
    assert len(img_parts) == 1
    return img_parts[0]


def test_image_uuid_cache_config_defaults_and_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("MYSKY_DUPLEX_IMAGE_UUID_CACHE", raising=False)
    assert DuplexSettings().image_uuid_cache is False
    assert DuplexSettings.from_env().image_uuid_cache is False

    monkeypatch.setenv("MYSKY_DUPLEX_IMAGE_UUID_CACHE", "true")
    assert DuplexSettings.from_env().image_uuid_cache is True

    monkeypatch.setenv("MYSKY_DUPLEX_IMAGE_UUID_CACHE", "0")
    assert DuplexSettings.from_env().image_uuid_cache is False

    assert DuplexSettings(image_uuid_cache=True).image_uuid_cache is True


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["skydive_17", "v32_stream"])
async def test_default_disabled_is_byte_identical_and_never_retries(
    protocol: PromptProtocol,
) -> None:
    raw_payloads: list[bytes] = []
    call_no = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_no
        call_no += 1
        raw_payloads.append(bytes(request.content))
        if call_no == 3:
            return httpx.Response(
                400,
                json={
                    "error": {
                        "message": "Cache miss for image at index 0 but data is not provided."
                    }
                },
            )
        return _sse_response(f"<|respond|>move {100 + call_no},200\nclick<|im_end|>")

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    planner = VllmDuplexPlanner(
        DuplexSettings(profile="vllm_mysky", prompt_protocol=protocol),
        client=client,
    )
    try:
        r1 = await planner.plan(_mk_ctx("s-off", 1))
        r2 = await planner.plan(_mk_ctx("s-off", 2))
        assert r1.action.kind is ActionKind.CLICK
        assert r2.action.kind is ActionKind.CLICK
        # Turn 3 HTTP 400 fails closed with zero retry when image_uuid_cache=False
        with pytest.raises(PlannerError, match="HTTP 400"):
            await planner.plan(_mk_ctx("s-off", 3))
        assert call_no == 3
        for raw in raw_payloads:
            assert b'"uuid"' not in raw
            body = json.loads(raw.decode("utf-8"))
            for umsg in _user_messages(body):
                part = _image_part(umsg)
                assert list(part.keys()) == ["type", "image_url"]
                assert isinstance(part["image_url"], dict)
                assert part["image_url"]["url"].startswith("data:image/jpeg;base64,")
        assert all(t.image_uuid is None for t in planner._sessions["s-off"].turns)
    finally:
        await planner.close()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["skydive_17", "v32_stream"])
async def test_uuid_cache_happy_path_eviction_and_passive_isolation(
    protocol: PromptProtocol,
) -> None:
    captured: list[dict[str, Any]] = []
    action_idx = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal action_idx
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        # Respond silent on passive turn (step 6 check) or streaming_partial
        last_content = _user_messages(body)[-1]["content"]
        last_text = (
            last_content[1]["text"]
            if isinstance(last_content, list) and len(last_content) > 1
            else ""
        )
        if (protocol == "v32_stream" and "Mode: passive\n" in last_text) or (
            protocol == "skydive_17" and "logit_bias" not in body
        ):
            return _sse_response("<|silent|>", stop_reason=248070)
        if protocol == "v32_stream" and "Mode: live\n" in last_text:
            return _sse_response("<|respond|>hangup<|im_end|>")
        action_idx += 1
        return _sse_response(f"<|respond|>move {100 + action_idx * 10},200\nclick<|im_end|>")

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    planner = VllmDuplexPlanner(
        DuplexSettings(
            profile="vllm_mysky",
            prompt_protocol=protocol,
            image_uuid_cache=True,
            max_image_rounds=6,
            evict_image_rounds=3,
        ),
        client=client,
    )
    try:
        uuids_by_step: list[str] = []
        for step in range(1, 7):
            res = await planner.plan(_mk_ctx("s-ok", step))
            assert res.action.kind is ActionKind.CLICK
            umsgs = _user_messages(captured[-1])
            assert len(umsgs) == step
            # All prior committed turns sent as vLLM 0.35.0 uuid-only (image_url=None)
            for idx in range(step - 1):
                part = _image_part(umsgs[idx])
                assert part == {
                    "type": "image_url",
                    "image_url": None,
                    "uuid": uuids_by_step[idx],
                }
            # Current turn sent as full data URL + fresh unique uuid
            cur_part = _image_part(umsgs[-1])
            expected_b64 = base64.b64encode(_mk_frame(step).jpeg_bytes).decode("ascii")
            assert cur_part["type"] == "image_url"
            assert cur_part["image_url"] == {"url": f"data:image/jpeg;base64,{expected_b64}"}
            cur_uuid = cur_part["uuid"]
            assert isinstance(cur_uuid, str) and len(cur_uuid) == 32
            assert cur_uuid not in uuids_by_step
            uuids_by_step.append(cur_uuid)

        # Passive silent frame reads kept history via uuid-only and never mutates turns/uuids
        p_res = await planner.plan(_mk_ctx("s-ok", 6, frame=_mk_frame(99), passive_frame=True))
        assert p_res.action.kind is ActionKind.NOOP
        p_umsgs = _user_messages(captured[-1])
        assert len(p_umsgs) == 7
        for evicted_idx in (0, 1, 2):
            assert isinstance(p_umsgs[evicted_idx]["content"], str)
        for kept_idx in (3, 4, 5):
            assert _image_part(p_umsgs[kept_idx]) == {
                "type": "image_url",
                "image_url": None,
                "uuid": uuids_by_step[kept_idx],
            }
        sess = planner._sessions["s-ok"]
        assert len(sess.turns) == 6
        assert [t.image_uuid for t in sess.turns] == uuids_by_step

        # v32_stream speculative live partial reuses uuid-only history without committing or tagging current
        if protocol == "v32_stream":
            live_res = await planner.plan(
                _mk_ctx(
                    "s-ok",
                    6,
                    frame=_mk_frame(100),
                    streaming_partial=True,
                    steering_text="wait",
                )
            )
            assert live_res.action.kind is ActionKind.DONE
            live_umsgs = _user_messages(captured[-1])
            for kept_idx in (3, 4, 5):
                assert _image_part(live_umsgs[kept_idx]) == {
                    "type": "image_url",
                    "image_url": None,
                    "uuid": uuids_by_step[kept_idx],
                }
            assert "uuid" not in _image_part(live_umsgs[-1])
            assert len(sess.turns) == 6

        # Turn 7 triggers batch eviction of turns 0..2: clears BOTH image_b64 AND image_uuid!
        r7 = await planner.plan(_mk_ctx("s-ok", 7))
        assert r7.action.kind is ActionKind.CLICK
        umsgs7 = _user_messages(captured[-1])
        for evicted_idx in (0, 1, 2):
            assert isinstance(umsgs7[evicted_idx]["content"], str)
            assert sess.turns[evicted_idx].image_b64 is None
            assert sess.turns[evicted_idx].image_uuid is None
        for kept_idx in (3, 4, 5):
            assert _image_part(umsgs7[kept_idx]) == {
                "type": "image_url",
                "image_url": None,
                "uuid": uuids_by_step[kept_idx],
            }
            assert sess.turns[kept_idx].image_uuid == uuids_by_step[kept_idx]
        u7 = _image_part(umsgs7[6])["uuid"]
        assert sess.turns[6].image_uuid == u7
        assert sess.image_uuid_disabled is False
    finally:
        await planner.close()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["skydive_17", "v32_stream"])
@pytest.mark.parametrize(
    ("status_code", "error_msg"),
    [
        (400, "Cache miss for image at index 0, 1 but data is not provided."),
        (500, "Multi-modal processor cache miss."),
    ],
)
async def test_single_cache_miss_auto_retries_full_image_with_uuid_and_rewarms(
    protocol: PromptProtocol,
    status_code: int,
    error_msg: str,
) -> None:
    captured: list[dict[str, Any]] = []
    error_closed_flags: list[bool] = []
    miss_injected = False
    retry_saw_closed_prev = False

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal miss_injected, retry_saw_closed_prev
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        umsgs = _user_messages(body)
        # On Turn 3 attempt 1 (when history has 2 uuid-only refs), simulate vLLM LRU/restart miss
        if len(umsgs) == 3 and not miss_injected:
            miss_injected = True
            err_bytes = json.dumps({"error": {"message": error_msg}}).encode("utf-8")
            return httpx.Response(
                status_code,
                stream=_TrackedErrorStream(err_bytes, error_closed_flags),
                headers={"content-type": "application/json"},
            )
        if miss_injected and len(umsgs) == 3:
            retry_saw_closed_prev = bool(error_closed_flags) and all(error_closed_flags)
        return _sse_response(f"<|respond|>move {200 + len(umsgs) * 10},300\nclick<|im_end|>")

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    planner = VllmDuplexPlanner(
        DuplexSettings(
            profile="vllm_mysky",
            prompt_protocol=protocol,
            image_uuid_cache=True,
        ),
        client=client,
    )
    try:
        await planner.plan(_mk_ctx("s-miss", 1))
        await planner.plan(_mk_ctx("s-miss", 2))
        u1 = planner._sessions["s-miss"].turns[0].image_uuid
        u2 = planner._sessions["s-miss"].turns[1].image_uuid
        assert u1 is not None and u2 is not None

        # Turn 3: attempt 1 hits cache miss, closes error response, retries full base64 WITH uuid!
        r3 = await planner.plan(_mk_ctx("s-miss", 3))
        assert r3.action.kind is ActionKind.CLICK
        assert retry_saw_closed_prev is True
        assert len(captured) == 4  # T1, T2, T3(miss), T3(retry)

        miss_attempt = _user_messages(captured[2])
        retry_attempt = _user_messages(captured[3])
        assert _image_part(miss_attempt[0]) == {"type": "image_url", "image_url": None, "uuid": u1}
        assert _image_part(miss_attempt[1]) == {"type": "image_url", "image_url": None, "uuid": u2}

        # Retry re-sends full base64 AND keeps uuid so vLLM re-warms cache!
        for idx, expected_uuid in enumerate((u1, u2), start=1):
            expected_b64 = base64.b64encode(_mk_frame(idx).jpeg_bytes).decode("ascii")
            assert _image_part(retry_attempt[idx - 1]) == {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{expected_b64}"},
                "uuid": expected_uuid,
            }
        u3 = _image_part(retry_attempt[2])["uuid"]
        assert u3 == _image_part(miss_attempt[2])["uuid"]
        assert planner._sessions["s-miss"].image_uuid_disabled is False
        assert len(planner._sessions["s-miss"].turns) == 3

        # Turn 4 resumes uuid-only cache hits immediately (1 HTTP request!)
        r4 = await planner.plan(_mk_ctx("s-miss", 4))
        assert r4.action.kind is ActionKind.CLICK
        assert len(captured) == 5
        t4_umsgs = _user_messages(captured[4])
        assert [_image_part(t4_umsgs[i]) for i in range(3)] == [
            {"type": "image_url", "image_url": None, "uuid": u1},
            {"type": "image_url", "image_url": None, "uuid": u2},
            {"type": "image_url", "image_url": None, "uuid": u3},
        ]
    finally:
        await planner.close()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["skydive_17", "v32_stream"])
@pytest.mark.parametrize("reject_status", [400, 422])
async def test_incompatible_server_on_uuid_ref_downgrades_session(
    protocol: PromptProtocol,
    reject_status: int,
) -> None:
    """Server ignoring uuid on Turn 1 but rejecting image_url=None on Turn 2 downgrades cleanly."""
    captured: list[dict[str, Any]] = []
    closed_flags: list[bool] = []
    retry_saw_closed = False

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal retry_saw_closed
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        # Reject any part with image_url=None (legacy OpenAI server)
        for umsg in _user_messages(body):
            part = _image_part(umsg)
            if part.get("image_url") is None:
                return httpx.Response(
                    reject_status,
                    stream=_TrackedErrorStream(
                        b'{"detail": "image_url must be an object with url"}',
                        closed_flags,
                    ),
                )
        if closed_flags:
            retry_saw_closed = all(closed_flags)
        return _sse_response("<|respond|>move 300,400\nclick<|im_end|>")

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    planner = VllmDuplexPlanner(
        DuplexSettings(
            profile="vllm_mysky",
            prompt_protocol=protocol,
            image_uuid_cache=True,
        ),
        client=client,
    )
    try:
        await planner.plan(_mk_ctx("s-legacy", 1))
        await planner.plan(_mk_ctx("s-legacy", 2))
        await planner.plan(_mk_ctx("s-legacy", 3))

        # Requests: T1 (200), T2 attempt 1 (reject), T2 retry (200), T3 direct standard (200)
        assert len(captured) == 4
        assert retry_saw_closed is True
        # T2 retry and T3 contain ZERO "uuid" keys and full data URLs
        for idx in (2, 3):
            for umsg in _user_messages(captured[idx]):
                part = _image_part(umsg)
                assert "uuid" not in part
                assert part["image_url"]["url"].startswith("data:image/jpeg;base64,")
        sess = planner._sessions["s-legacy"]
        assert sess.image_uuid_disabled is True
        assert len(sess.turns) == 3
        assert all(t.image_uuid is None for t in sess.turns)
    finally:
        await planner.close()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["skydive_17", "v32_stream"])
@pytest.mark.parametrize("reject_status", [400, 422])
async def test_strict_server_rejecting_uuid_on_turn_one_downgrades_session(
    protocol: PromptProtocol,
    reject_status: int,
) -> None:
    """Strict OpenAI server rejecting unknown 'uuid' field on Turn 1 recovers & disables uuid."""
    captured: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        for umsg in _user_messages(body):
            if "uuid" in _image_part(umsg):
                return httpx.Response(
                    reject_status,
                    json={"error": {"message": "Extra inputs are not permitted: uuid"}},
                )
        return _sse_response("<|respond|>move 400,400\nclick<|im_end|>")

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    planner = VllmDuplexPlanner(
        DuplexSettings(
            profile="vllm_mysky",
            prompt_protocol=protocol,
            image_uuid_cache=True,
        ),
        client=client,
    )
    try:
        r1 = await planner.plan(_mk_ctx("s-strict", 1))
        r2 = await planner.plan(_mk_ctx("s-strict", 2))
        assert r1.action.kind is ActionKind.CLICK
        assert r2.action.kind is ActionKind.CLICK
        # T1 attempt 1 (rejected), T1 retry (200), T2 direct standard (200)
        assert len(captured) == 3
        assert "uuid" in _image_part(_user_messages(captured[0])[0])
        assert "uuid" not in _image_part(_user_messages(captured[1])[0])
        assert all("uuid" not in _image_part(u) for u in _user_messages(captured[2]))
        assert planner._sessions["s-strict"].image_uuid_disabled is True
    finally:
        await planner.close()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["skydive_17", "v32_stream"])
async def test_transient_http_500_retries_once_without_permanently_disabling_uuid_cache(
    protocol: PromptProtocol,
) -> None:
    """Unrelated transient HTTP 500 falls back for that request only and resumes UUID refs next turn."""
    captured: list[dict[str, Any]] = []
    injected_500 = False

    def _part_kind(user_msg: dict[str, Any]) -> str:
        part = _image_part(user_msg)
        if part.get("image_url") is None and "uuid" in part:
            return "R"
        if isinstance(part.get("image_url"), dict) and "uuid" in part:
            return "U"
        return "F"

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal injected_500
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        umsgs = _user_messages(body)
        # Turn 3 (passive check with 2 committed history frames): inject transient non-cache-miss 500
        if len(umsgs) == 3 and not injected_500:
            injected_500 = True
            return httpx.Response(500, json={"error": {"message": "temporary upstream overload"}})
        last_content = umsgs[-1]["content"]
        last_text = (
            last_content[1]["text"]
            if isinstance(last_content, list) and len(last_content) > 1
            else ""
        )
        if (protocol == "v32_stream" and "Mode: passive\n" in last_text) or (
            protocol == "skydive_17" and "logit_bias" not in body
        ):
            return _sse_response("<|silent|>", stop_reason=248070)
        return _sse_response("<|respond|>move 300,400\nclick<|im_end|>")

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    planner = VllmDuplexPlanner(
        DuplexSettings(
            profile="vllm_mysky",
            prompt_protocol=protocol,
            image_uuid_cache=True,
        ),
        client=client,
    )
    try:
        await planner.plan(_mk_ctx("s-500", 1))
        await planner.plan(_mk_ctx("s-500", 2))
        sess = planner._sessions["s-500"]
        u1, u2 = sess.turns[0].image_uuid, sess.turns[1].image_uuid
        assert u1 is not None and u2 is not None

        # Passive turn hits transient 500 (RRU -> FFF) without disabling UUID cache or clearing u1/u2
        p_res = await planner.plan(_mk_ctx("s-500", 2, frame=_mk_frame(99), passive_frame=True))
        assert p_res.action.kind is ActionKind.NOOP
        assert sess.image_uuid_disabled is False
        assert [t.image_uuid for t in sess.turns] == [u1, u2]

        # Next active turn resumes RRU immediately!
        r3 = await planner.plan(_mk_ctx("s-500", 3))
        assert r3.action.kind is ActionKind.CLICK
        assert len(captured) == 5  # T1, T2, passive(500), passive(FFF retry), T3(RRU)
        patterns = ["".join(_part_kind(u) for u in _user_messages(b)) for b in captured[2:]]
        assert patterns == ["RRU", "FFF", "RRU"]
        assert sess.image_uuid_disabled is False
        assert sess.turns[0].image_uuid == u1 and sess.turns[1].image_uuid == u2
        assert sess.turns[2].image_uuid is not None
    finally:
        await planner.close()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("protocol", ["skydive_17", "v32_stream"])
async def test_downgrade_parse_failure_does_not_wipe_existing_image_uuids(
    protocol: PromptProtocol,
) -> None:
    """If a 400/422 fallback retry returns an unparseable action, prior image_uuids stay untouched."""
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        umsgs = _user_messages(body)
        if len(umsgs) == 1:
            return _sse_response("<|respond|>move 10,20\nclick<|im_end|>")
        if any(_image_part(u).get("image_url") is None for u in umsgs):
            return httpx.Response(422, json={"detail": "image_url must be object"})
        return _sse_response("<|respond|>totally_invalid_action_garbage<|im_end|>")

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    planner = VllmDuplexPlanner(
        DuplexSettings(
            profile="vllm_mysky",
            prompt_protocol=protocol,
            image_uuid_cache=True,
            max_parse_retries=0,
        ),
        client=client,
    )
    try:
        await planner.plan(_mk_ctx("s-parse-fail", 1))
        sess = planner._sessions["s-parse-fail"]
        u1 = sess.turns[0].image_uuid
        assert u1 is not None

        with pytest.raises(PlannerError, match="invalid Skydive-17"):
            await planner.plan(_mk_ctx("s-parse-fail", 2))
        assert calls == 3  # T1(200), T2(422), T2(retry 200 bad action)
        assert len(sess.turns) == 1
        assert sess.image_uuid_disabled is False
        assert sess.turns[0].image_uuid == u1
    finally:
        await planner.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_downgrade_persists_even_on_passive_silent_turn() -> None:
    """If an incompatible server is discovered on a passive silent turn, disable uuid for future turns."""
    captured: list[dict[str, Any]] = []

    def _handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        captured.append(body)
        for umsg in _user_messages(body):
            if _image_part(umsg).get("image_url") is None:
                return httpx.Response(422, json={"detail": "image_url cannot be null"})
        if "logit_bias" not in body:
            return _sse_response("<|silent|>", stop_reason=248070)
        return _sse_response("<|respond|>move 100,100\nclick<|im_end|>")

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    planner = VllmDuplexPlanner(
        DuplexSettings(profile="vllm_mysky", image_uuid_cache=True),
        client=client,
    )
    try:
        await planner.plan(_mk_ctx("s-passive-dg", 1))
        res_p = await planner.plan(
            _mk_ctx("s-passive-dg", 1, frame=_mk_frame(2), passive_frame=True)
        )
        assert res_p.action.kind is ActionKind.NOOP
        assert len(planner._sessions["s-passive-dg"].turns) == 1
        assert planner._sessions["s-passive-dg"].image_uuid_disabled is True

        # Turn 2 immediately sends standard image_url without hitting 422 again
        await planner.plan(_mk_ctx("s-passive-dg", 2, frame=_mk_frame(3)))
        assert len(captured) == 4  # T1, passive(422), passive(retry), T2(direct)
        assert all("uuid" not in _image_part(u) for u in _user_messages(captured[3]))
    finally:
        await planner.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_failed_retry_does_not_mutate_history_eviction_or_leak_secrets() -> None:
    """When both attempt 1 and retry fail, eviction/history stay untouched and error body never leaks."""
    canary = "SECRET-CANARY-UUID-400-LEAK"
    calls = 0

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        if len(_user_messages(body)) <= 2:
            return _sse_response("<|respond|>move 10,20\nclick<|im_end|>")
        return httpx.Response(
            400,
            content=(
                f"Cache miss for image at index 0 but data is not provided. Bearer {canary}"
            ).encode(),
        )

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    planner = VllmDuplexPlanner(
        DuplexSettings(
            profile="vllm_mysky",
            image_uuid_cache=True,
            max_image_rounds=2,
            evict_image_rounds=1,
        ),
        client=client,
    )
    try:
        await planner.plan(_mk_ctx("s-fail", 1))
        await planner.plan(_mk_ctx("s-fail", 2))
        sess = planner._sessions["s-fail"]
        snap_imgs = [t.image_b64 for t in sess.turns]
        snap_uuids = [t.image_uuid for t in sess.turns]
        assert all(x is not None for x in snap_imgs)
        assert all(x is not None for x in snap_uuids)

        # Turn 3 plans eviction of turn 0, fails attempt 1 + 1 retry -> fails closed, zero mutation
        with pytest.raises(PlannerError, match="HTTP 400") as exc_info:
            await planner.plan(_mk_ctx("s-fail", 3))
        assert canary not in str(exc_info.value)
        assert calls == 4  # T1, T2, T3(miss), T3(retry fail)
        assert len(sess.turns) == 2
        assert [t.image_b64 for t in sess.turns] == snap_imgs
        assert [t.image_uuid for t in sess.turns] == snap_uuids
        assert sess.image_uuid_disabled is False
    finally:
        await planner.close()
        await client.aclose()


@pytest.mark.asyncio
@pytest.mark.parametrize("cancel_mode", ["external", "cancel_inflight"])
async def test_barge_in_and_task_cancel_never_trigger_uuid_retry(cancel_mode: str) -> None:
    """External CancelledError and cancel_inflight() abort cleanly without issuing a fallback retry."""
    calls = 0
    started = asyncio.Event()

    class _SlowErrorStream(httpx.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            started.set()
            await asyncio.sleep(5.0)
            yield b"Cache miss for image at index 0 but data is not provided."

        async def aclose(self) -> None:
            return

    def _handler(request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        body = json.loads(request.content.decode("utf-8"))
        if len(_user_messages(body)) == 1:
            return _sse_response("<|respond|>move 50,50\nclick<|im_end|>")
        return httpx.Response(400, stream=_SlowErrorStream())

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    planner = VllmDuplexPlanner(
        DuplexSettings(profile="vllm_mysky", image_uuid_cache=True),
        client=client,
    )
    try:
        await planner.plan(_mk_ctx("s-cancel", 1))
        task = asyncio.create_task(planner.plan(_mk_ctx("s-cancel", 2)))
        await asyncio.wait_for(started.wait(), timeout=2.0)
        if cancel_mode == "external":
            task.cancel()
            with pytest.raises(asyncio.CancelledError):
                await asyncio.wait_for(task, timeout=2.0)
        else:
            await planner.cancel_inflight("s-cancel")
            with pytest.raises(PlannerError, match="cancelled"):
                await asyncio.wait_for(task, timeout=2.0)
        # Strictly 1 request for Turn 2 (no retry after cancellation!)
        assert calls == 2
        assert len(planner._sessions["s-cancel"].turns) == 1
    finally:
        await planner.close()
        await client.aclose()


@pytest.mark.asyncio
async def test_reset_cross_session_compact1f_and_parse_retry_uuid_hygiene() -> None:
    """Verify unique UUIDs across resets/sessions, Compact1f no-op, and parse-retry consistency."""
    captured: list[dict[str, Any]] = []
    replies = [
        "<|respond|>move 10,10\nclick<|im_end|>",  # s-a rev 1
        "<|respond|>move 10,10\nclick<|im_end|>",  # s-a rev 2 (after reset, same frame!)
        "<|respond|>move 10,10\nclick<|im_end|>",  # s-b rev 1 (different session, same frame!)
        "<|respond|>click<|im_end|>",  # s-b step 2 parse fail attempt 1
        "<|respond|>move 20,20\nclick<|im_end|>",  # s-b step 2 parse retry attempt 2
    ]

    def _handler(request: httpx.Request) -> httpx.Response:
        captured.append(json.loads(request.content.decode("utf-8")))
        return _sse_response(replies.pop(0))

    client = httpx.AsyncClient(transport=httpx.MockTransport(_handler))
    planner = VllmDuplexPlanner(
        DuplexSettings(
            profile="vllm_mysky",
            image_uuid_cache=True,
            max_parse_retries=1,
        ),
        client=client,
    )
    same_frame = _mk_frame(1, payload=b"identical-jpeg-bytes")
    try:
        await planner.plan(_mk_ctx("s-a", 1, revision=1, frame=same_frame))
        u_a1 = _image_part(_user_messages(captured[0])[0])["uuid"]
        planner.on_revision_reset("s-a", 2)
        await planner.plan(_mk_ctx("s-a", 1, revision=2, frame=same_frame))
        u_a2 = _image_part(_user_messages(captured[1])[0])["uuid"]
        await planner.plan(_mk_ctx("s-b", 1, revision=1, frame=same_frame))
        u_b1 = _image_part(_user_messages(captured[2])[0])["uuid"]
        # Cross-reset and cross-session UUIDs never collide even for identical JPEG bytes
        assert len({u_a1, u_a2, u_b1}) == 3

        # Parse retry reuses the same current_image_uuid & uuid-only history and commits once
        r2 = await planner.plan(_mk_ctx("s-b", 2, revision=1, frame=_mk_frame(2)))
        assert r2.action.kind is ActionKind.CLICK
        assert _image_part(_user_messages(captured[3])[0]) == {
            "type": "image_url",
            "image_url": None,
            "uuid": u_b1,
        }
        assert _image_part(_user_messages(captured[4])[0]) == {
            "type": "image_url",
            "image_url": None,
            "uuid": u_b1,
        }
        u_b2_first = _image_part(_user_messages(captured[3])[1])["uuid"]
        u_b2_retry = _image_part(_user_messages(captured[4])[1])["uuid"]
        assert u_b2_first == u_b2_retry
        assert len(planner._sessions["s-b"].turns) == 2
        assert planner._sessions["s-b"].turns[1].image_uuid == u_b2_first
    finally:
        await planner.close()
        await client.aclose()

    # Compact1f (max_image_rounds=1) never retains history images or emits orphan UUIDs
    c1f_bodies: list[dict[str, Any]] = []

    def _c1f_handler(request: httpx.Request) -> httpx.Response:
        c1f_bodies.append(json.loads(request.content.decode("utf-8")))
        return _sse_response("<|respond|>move 10,10\nclick<|im_end|>")

    c1f_client = httpx.AsyncClient(transport=httpx.MockTransport(_c1f_handler))
    c1f_planner = VllmDuplexPlanner(
        DuplexSettings(
            profile="vllm_mysky",
            image_uuid_cache=True,
            max_image_rounds=1,
            evict_image_rounds=1,
        ),
        client=c1f_client,
    )
    try:
        await c1f_planner.plan(_mk_ctx("s-c1f", 1))
        await c1f_planner.plan(_mk_ctx("s-c1f", 2))
        assert all(
            t.image_b64 is None and t.image_uuid is None
            for t in c1f_planner._sessions["s-c1f"].turns
        )
        assert all("uuid" not in _image_part(_user_messages(b)[-1]) for b in c1f_bodies)
    finally:
        await c1f_planner.close()
        await c1f_client.aclose()
