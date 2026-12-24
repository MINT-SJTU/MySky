"""Native stock-vLLM HTTP/SSE full-duplex vision-action planner (`profile="vllm_native"`).

Targets any unmodified OpenAI-compatible `vllm serve` endpoint (`/v1/chat/completions`)
using standard `image_url` payloads, `chat_template_kwargs={"enable_thinking": false}`,
`stop_token_ids=[silent_token_id, im_end_token_id]`, selective `logit_bias` for active vs
passive turns, batch image/AX eviction for high KV prefix cache hit rates, and immediate
HTTP stream abort (`aclose()`) for barge-in cancellation.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import re
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from ..config import DEFAULT_DUPLEX_BASE_URL, DuplexSettings, validate_http_base_url
from ..protocol import (
    ActionKind,
    DesktopAction,
    FrameRecord,
    ProtocolError,
    sanitize_ax_tree_for_prompt,
)
from ..providers.base import PlannerError, PlannerResult, TurnContext, VisionPlanner
from ._prompts import (
    _ax_tree_state_key,
    build_retry_ctx,
    duplex_parse_retry_note,
    duplex_system_prompt,
    format_duplex_delta_turn,
    format_duplex_user_turn,
    frame_digest_and_b64,
    parse_duplex_action,
)
from .gating import SILENT_TOKENS, is_silent_output, strip_duplex_control_tags

_MAX_SESSIONS = 64
_MAX_STREAM_CHARS = 65_536
_MAX_ERROR_BODY_BYTES = 2048
_MAX_ERROR_SNIPPET_CHARS = 300
_WHITESPACE_CTRL_RE = re.compile(r"[\x00-\x1f\x7f\s]+")
_ABORTED_FINISH_REASONS: frozenset[str] = frozenset({"error", "abort", "cancelled"})
_SSE_CONTROL_PREFIXES: tuple[str, ...] = ("event:", "id:", "retry:")
_SSE_BARE_FIELDS: frozenset[str] = frozenset({"data", "event", "id", "retry"})


class _TurnCancelledByClient(Exception):
    """Internal signal raised when an in-flight SSE stream is aborted by barge-in/reset."""


@dataclass
class _VllmHistoryTurn:
    user_text: str
    user_text_no_ax: str
    image_b64: str | None
    assistant_content: str


@dataclass
class _VllmSession:
    revision: int
    turns: list[_VllmHistoryTurn] = field(default_factory=list)
    turns_used: int = 0
    last_goal: str = ""
    last_ax_key: str = ""
    last_window_title: str = ""
    closed: bool = False
    in_flight: bool = False
    cancel_requested: bool = False
    active_response: httpx.Response | None = None
    active_task: asyncio.Task[Any] | None = None
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass(frozen=True)
class _StreamOutcome:
    raw_text: str
    cleaned_text: str
    is_silent: bool


def _resolve_completions_endpoint(settings: DuplexSettings) -> str:
    """Resolve and validate the `/chat/completions` HTTP(S) endpoint fail-closed."""
    raw_base = (settings.base_url or "").strip()
    raw_ws = (settings.ws_url or "").strip()
    if raw_base == DEFAULT_DUPLEX_BASE_URL and raw_ws.lower().startswith(("http://", "https://")):
        candidate = raw_ws
    else:
        candidate = raw_base
    normalized = validate_http_base_url(candidate, label="Duplex base URL")
    parsed = urlsplit(normalized)
    path = (parsed.path or "").rstrip("/")
    if not path.endswith("/chat/completions"):
        path = f"{path}/chat/completions"
    return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ""))


def _sanitize_error_snippet(raw_bytes: bytes) -> str:
    text = raw_bytes.decode("utf-8", errors="replace")
    collapsed = _WHITESPACE_CTRL_RE.sub(" ", text).strip()
    return collapsed[:_MAX_ERROR_SNIPPET_CHARS]


async def _close_response(resp: httpx.Response, *, timeout: float = 1.0) -> None:
    with contextlib.suppress(Exception):
        await asyncio.wait_for(resp.aclose(), timeout=timeout)


def _plan_eviction_indices(
    turns: list[_VllmHistoryTurn],
    *,
    max_image_rounds: int,
    evict_image_rounds: int,
) -> set[int]:
    """Select oldest image-bearing turn indices to batch-evict when adding 1 new image overflows."""
    image_indices = [idx for idx, turn in enumerate(turns) if turn.image_b64 is not None]
    if len(image_indices) + 1 <= max_image_rounds:
        return set()
    overflow = len(image_indices) + 1 - max_image_rounds
    evict_count = min(len(image_indices), max(evict_image_rounds, overflow))
    return set(image_indices[:evict_count])


def _build_user_message(*, user_text: str, image_b64: str | None) -> dict[str, Any]:
    if image_b64 is not None:
        content: list[dict[str, Any]] = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/jpeg;base64,{image_b64}"},
            }
        ]
        if user_text:
            content.append({"type": "text", "text": user_text})
        return {"role": "user", "content": content}
    return {"role": "user", "content": user_text or "(visual frame)"}


class VllmDuplexPlanner(VisionPlanner):
    """Full-duplex vision-action planner backed by stock `vllm serve` HTTP/SSE streaming."""

    def __init__(
        self,
        settings: DuplexSettings,
        *,
        client: httpx.AsyncClient | None = None,
    ) -> None:
        if settings.profile != "vllm_native":
            raise ValueError(
                f"VllmDuplexPlanner requires profile='vllm_native', got {settings.profile!r}"
            )
        self._endpoint = _resolve_completions_endpoint(settings)
        self.settings = settings
        self.model_name = settings.model
        self._max_image_rounds = max(1, min(16, int(settings.max_image_rounds)))
        self._evict_image_rounds = max(
            1, min(self._max_image_rounds, int(settings.evict_image_rounds))
        )
        stop_ids: list[int] = [int(settings.silent_token_id)]
        im_end_id = int(settings.im_end_token_id)
        if im_end_id not in stop_ids:
            stop_ids.append(im_end_id)
        self._stop_token_ids: tuple[int, ...] = tuple(stop_ids)

        self._owns_client = client is None
        timeout = httpx.Timeout(
            connect=max(1.0, float(settings.connect_timeout_s)),
            read=max(2.0, float(settings.turn_timeout_s)),
            write=max(2.0, float(settings.turn_timeout_s)),
            pool=max(1.0, float(settings.connect_timeout_s)),
        )
        self._client = client or httpx.AsyncClient(timeout=timeout, follow_redirects=False)
        self._sessions: OrderedDict[str, _VllmSession] = OrderedDict()
        self._last_stream_digests: OrderedDict[str, str] = OrderedDict()
        self._bg_close_tasks: set[asyncio.Task[None]] = set()

    @property
    def endpoint(self) -> str:
        """Return the resolved, validated `/chat/completions` URL."""
        return self._endpoint

    def supports_persistent_stream(self) -> bool:
        return bool(self.settings.persistent_session)

    def _uses_skydive_17(self) -> bool:
        return self.settings.action_format == "skydive_17"

    def _is_persistent_eligible(self, ctx: TurnContext) -> bool:
        if ctx.streaming_partial:
            return False
        sid = (ctx.session_id or "").strip()
        return bool(self.settings.persistent_session and sid and sid != "stateless")

    async def push_video_frame(self, session_id: str, frame: FrameRecord) -> bool:
        """Lightweight digest deduplication without storing frames or bloating image budget."""
        sid = (session_id or "").strip()
        if not sid or sid == "stateless" or not frame.jpeg_bytes:
            return False
        digest = frame.digest.strip() or hashlib.sha256(frame.jpeg_bytes).hexdigest()[:16]
        if self._last_stream_digests.get(sid) == digest:
            self._last_stream_digests.move_to_end(sid)
            return False
        self._last_stream_digests[sid] = digest
        self._last_stream_digests.move_to_end(sid)
        while len(self._last_stream_digests) > _MAX_SESSIONS:
            self._last_stream_digests.popitem(last=False)
        return True

    def _schedule_close_response(self, resp: httpx.Response | None) -> None:
        if resp is None:
            return
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return
        task = loop.create_task(_close_response(resp))
        self._bg_close_tasks.add(task)
        task.add_done_callback(self._bg_close_tasks.discard)

    def _terminate_session_sync(self, sess: _VllmSession) -> None:
        sess.closed = True
        sess.in_flight = False
        sess.cancel_requested = True
        resp = sess.active_response
        sess.active_response = None
        task = sess.active_task
        sess.active_task = None
        if task is not None and not task.done():
            task.cancel()
        self._schedule_close_response(resp)

    def _evict_session_sync(self, session_id: str) -> None:
        sess = self._sessions.pop(session_id, None)
        if sess is not None:
            self._terminate_session_sync(sess)

    def on_revision_reset(self, session_id: str, revision: int) -> None:
        _ = revision
        self._last_stream_digests.pop(session_id, None)
        self._evict_session_sync(session_id)

    def on_session_close(self, session_id: str) -> None:
        self._last_stream_digests.pop(session_id, None)
        self._evict_session_sync(session_id)

    async def cancel_inflight(self, session_id: str) -> None:
        sess = self._sessions.get(session_id)
        if sess is None or sess.closed or not sess.in_flight:
            return
        sess.cancel_requested = True
        resp = sess.active_response
        sess.active_response = None
        task = sess.active_task
        if resp is not None:
            await _close_response(resp)
        if task is not None and not task.done():
            task.cancel()

    async def close(self) -> None:
        sessions = list(self._sessions.values())
        self._sessions.clear()
        self._last_stream_digests.clear()
        close_coros: list[Any] = []
        for sess in sessions:
            sess.closed = True
            sess.in_flight = False
            sess.cancel_requested = True
            task = sess.active_task
            sess.active_task = None
            if task is not None and not task.done():
                task.cancel()
            resp = sess.active_response
            sess.active_response = None
            if resp is not None:
                close_coros.append(_close_response(resp))
        if close_coros:
            await asyncio.gather(*close_coros, return_exceptions=True)
        pending = list(self._bg_close_tasks)
        if pending:
            await asyncio.gather(*pending, return_exceptions=True)
        if self._owns_client:
            await self._client.aclose()

    @staticmethod
    def _can_reuse_session(
        sess: _VllmSession,
        *,
        revision: int,
        max_turns: int,
    ) -> bool:
        return not sess.closed and sess.revision == revision and sess.turns_used < max_turns

    def _get_or_create_session(self, session_id: str, revision: int) -> _VllmSession:
        existing = self._sessions.get(session_id)
        max_turns = max(1, self.settings.max_session_turns)
        if existing is not None and self._can_reuse_session(
            existing, revision=revision, max_turns=max_turns
        ):
            self._sessions.move_to_end(session_id)
            return existing
        if existing is not None:
            self._sessions.pop(session_id, None)
            self._terminate_session_sync(existing)
        sess = _VllmSession(revision=revision)
        self._sessions[session_id] = sess
        self._sessions.move_to_end(session_id)
        while len(self._sessions) > _MAX_SESSIONS:
            _, oldest = self._sessions.popitem(last=False)
            self._terminate_session_sync(oldest)
        return sess

    def _effective_force_respond(self, ctx: TurnContext) -> bool:
        steering = ctx.steering_text.strip()
        if ctx.streaming_partial:
            return False
        if ctx.passive_frame and not steering:
            return False
        if steering:
            return True
        return bool(self.settings.force_respond)

    def _prepare_turn_prompt(
        self,
        ctx: TurnContext,
        *,
        sess: _VllmSession | None,
    ) -> tuple[str, str, bool, str, str]:
        """Return `(user_text, user_text_no_ax, ax_allowed, ax_key, window_title)`."""
        skydive_17 = self._uses_skydive_17()
        effective_goal = ctx.goal
        has_steering = bool(ctx.steering_text.strip())
        ax_allowed = (not ctx.passive_frame) or has_steering
        cleaned_ax = sanitize_ax_tree_for_prompt(ctx.frame.ax_tree) if ax_allowed else ""
        window_title = ctx.frame.window_title or ""
        ax_key = _ax_tree_state_key(window_title, cleaned_ax)
        reusing = sess is not None and len(sess.turns) > 0
        omit_ax = bool(reusing and sess is not None and ax_key and ax_key == sess.last_ax_key)

        if reusing and sess is not None:
            user_text = format_duplex_delta_turn(
                ctx,
                effective_goal,
                skydive_17=skydive_17,
                last_goal=sess.last_goal,
                omit_ax_tree=omit_ax,
            )
            if cleaned_ax and not omit_ax:
                user_text_no_ax = format_duplex_delta_turn(
                    ctx,
                    effective_goal,
                    skydive_17=skydive_17,
                    last_goal=sess.last_goal,
                    omit_ax_tree=True,
                )
            else:
                user_text_no_ax = user_text
        else:
            user_text = format_duplex_user_turn(
                ctx,
                effective_goal,
                skydive_17=skydive_17,
                omit_ax_tree=False,
            )
            if cleaned_ax:
                user_text_no_ax = format_duplex_user_turn(
                    ctx,
                    effective_goal,
                    skydive_17=skydive_17,
                    omit_ax_tree=True,
                )
            else:
                user_text_no_ax = user_text

        return user_text, user_text_no_ax, ax_allowed, ax_key, window_title

    def _build_messages(
        self,
        turns: list[_VllmHistoryTurn],
        *,
        evict_indices: set[int],
        current_user_text: str,
        current_image_b64: str,
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": duplex_system_prompt(skydive_17=self._uses_skydive_17()),
            }
        ]
        for idx, turn in enumerate(turns):
            if idx in evict_indices:
                messages.append(_build_user_message(user_text=turn.user_text_no_ax, image_b64=None))
            else:
                messages.append(
                    _build_user_message(user_text=turn.user_text, image_b64=turn.image_b64)
                )
            messages.append({"role": "assistant", "content": turn.assistant_content})
        messages.append(
            _build_user_message(user_text=current_user_text, image_b64=current_image_b64)
        )
        return messages

    def _build_request_body(
        self,
        messages: list[dict[str, Any]],
        *,
        force_respond: bool,
    ) -> dict[str, Any]:
        body: dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": float(self.settings.temperature),
            "max_tokens": int(self.settings.max_tokens),
            "stream": True,
            "stop_token_ids": list(self._stop_token_ids),
            "skip_special_tokens": False,
            "include_stop_str_in_output": True,
            "chat_template_kwargs": {"enable_thinking": bool(self.settings.enable_thinking)},
        }
        if force_respond:
            body["logit_bias"] = {str(self.settings.silent_token_id): -100}
        return body

    def _request_headers(self) -> dict[str, str]:
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        return headers

    async def _read_bounded_error(self, resp: httpx.Response) -> str:
        collected = bytearray()
        async for chunk in resp.aiter_bytes():
            remaining = _MAX_ERROR_BODY_BYTES - len(collected)
            if remaining <= 0:
                break
            collected.extend(chunk[:remaining])
            if len(collected) >= _MAX_ERROR_BODY_BYTES:
                break
        return _sanitize_error_snippet(bytes(collected))

    async def _consume_sse_response(
        self,
        resp: httpx.Response,
        *,
        sess: _VllmSession | None,
    ) -> _StreamOutcome:
        if resp.status_code != 200:
            snippet = await self._read_bounded_error(resp)
            detail = f": {snippet}" if snippet else ""
            raise PlannerError(f"vLLM duplex backend returned HTTP {resp.status_code}{detail}")

        chunks: list[str] = []
        total_chars = 0
        saw_done = False
        finish_reason: str | None = None
        stop_reason: Any = None

        async for raw_line in resp.aiter_lines():
            if sess is not None and (sess.cancel_requested or sess.closed):
                raise _TurnCancelledByClient()
            line = raw_line.strip()
            if not line or line.startswith(":"):
                continue
            if line in _SSE_BARE_FIELDS or line.startswith(_SSE_CONTROL_PREFIXES):
                continue
            if not line.startswith("data:"):
                raise PlannerError("vLLM duplex stream emitted unexpected non-SSE line")
            data_str = line[5:].strip()
            if not data_str:
                continue
            if data_str == "[DONE]":
                saw_done = True
                break
            try:
                chunk = json.loads(data_str)
            except Exception as exc:
                raise PlannerError(
                    f"vLLM duplex stream emitted malformed JSON chunk: {exc}"
                ) from exc
            if not isinstance(chunk, dict):
                raise PlannerError("vLLM duplex stream emitted non-object JSON chunk")
            if chunk.get("error") is not None:
                err_snippet = _WHITESPACE_CTRL_RE.sub(" ", str(chunk["error"])).strip()[
                    :_MAX_ERROR_SNIPPET_CHARS
                ]
                raise PlannerError(f"vLLM duplex stream returned error: {err_snippet}")

            choices = chunk.get("choices")
            if choices is None:
                continue
            if not isinstance(choices, list):
                raise PlannerError("vLLM duplex stream chunk 'choices' must be a list")
            if not choices:
                continue
            c0 = choices[0]
            if not isinstance(c0, dict):
                raise PlannerError("vLLM duplex stream choice entry must be an object")
            delta = c0.get("delta")
            if delta is not None:
                if not isinstance(delta, dict):
                    raise PlannerError("vLLM duplex stream choice 'delta' must be an object")
                if "content" in delta and delta["content"] is not None:
                    piece = delta["content"]
                    if not isinstance(piece, str):
                        raise PlannerError("vLLM duplex stream delta 'content' must be a string")
                    total_chars += len(piece)
                    if total_chars > _MAX_STREAM_CHARS:
                        raise PlannerError(
                            f"vLLM duplex stream exceeded maximum length ({_MAX_STREAM_CHARS} chars)"
                        )
                    chunks.append(piece)
            fr = c0.get("finish_reason")
            if fr is not None:
                if not isinstance(fr, str):
                    raise PlannerError("vLLM duplex stream 'finish_reason' must be a string")
                finish_reason = fr
            sr = c0.get("stop_reason")
            if sr is not None:
                stop_reason = sr

        if sess is not None and (sess.cancel_requested or sess.closed):
            raise _TurnCancelledByClient()
        if not saw_done and finish_reason is None:
            raise PlannerError("vLLM duplex stream ended prematurely before completion")
        if finish_reason is not None and finish_reason.strip().lower() in _ABORTED_FINISH_REASONS:
            raise PlannerError(f"vLLM duplex stream aborted with finish_reason={finish_reason!r}")

        raw_text = "".join(chunks)
        cleaned_text = strip_duplex_control_tags(raw_text)
        stopped_on_silent = (
            not isinstance(stop_reason, bool) and stop_reason == self.settings.silent_token_id
        ) or (isinstance(stop_reason, str) and stop_reason.strip().lower() in SILENT_TOKENS)
        if stopped_on_silent:
            if not is_silent_output(cleaned_text):
                raise PlannerError(
                    "vLLM duplex stream stopped on silent token after partial output"
                )
            return _StreamOutcome(raw_text=raw_text, cleaned_text=cleaned_text, is_silent=True)
        if is_silent_output(cleaned_text):
            return _StreamOutcome(raw_text=raw_text, cleaned_text=cleaned_text, is_silent=True)
        return _StreamOutcome(raw_text=raw_text, cleaned_text=cleaned_text, is_silent=False)

    async def _stream_sse_request(
        self,
        body: dict[str, Any],
        *,
        sess: _VllmSession | None,
    ) -> _StreamOutcome:
        async with self._client.stream(
            "POST",
            self._endpoint,
            headers=self._request_headers(),
            json=body,
        ) as resp:
            if sess is not None:
                sess.active_response = resp
                if sess.cancel_requested or sess.closed:
                    await _close_response(resp)
                    raise _TurnCancelledByClient()
            try:
                return await self._consume_sse_response(resp, sess=sess)
            finally:
                if sess is not None and sess.active_response is resp:
                    sess.active_response = None

    async def _execute_stream_with_deadline(
        self,
        body: dict[str, Any],
        *,
        deadline: float,
        sess: _VllmSession | None,
    ) -> _StreamOutcome:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise PlannerError("vLLM duplex turn timed out")

        stream_task: asyncio.Task[_StreamOutcome] = asyncio.create_task(
            self._stream_sse_request(body, sess=sess)
        )
        if sess is not None:
            sess.in_flight = True
            sess.cancel_requested = False
            sess.active_task = stream_task

        loop = asyncio.get_running_loop()
        timed_out = False

        def _on_timeout() -> None:
            nonlocal timed_out
            if not stream_task.done():
                timed_out = True
                stream_task.cancel()

        timer = loop.call_later(max(0.05, remaining), _on_timeout)
        try:
            return await stream_task
        except asyncio.CancelledError:
            cur = asyncio.current_task()
            outer_cancelled = cur is not None and getattr(cur, "cancelling", lambda: 0)() > 0
            await self._cleanup_cancelled_stream(sess, stream_task)
            if timed_out and not outer_cancelled:
                raise PlannerError("vLLM duplex turn timed out") from None
            if sess is not None and (sess.cancel_requested or sess.closed) and not outer_cancelled:
                raise PlannerError("Duplex turn cancelled") from None
            raise
        except _TurnCancelledByClient as exc:
            raise PlannerError("Duplex turn cancelled") from exc
        except PlannerError:
            if sess is not None and (sess.cancel_requested or sess.closed):
                raise PlannerError("Duplex turn cancelled") from None
            raise
        except httpx.TimeoutException as exc:
            raise PlannerError("vLLM duplex turn timed out") from exc
        except Exception as exc:
            if sess is not None and (sess.cancel_requested or sess.closed):
                raise PlannerError("Duplex turn cancelled") from exc
            raise PlannerError(f"vLLM duplex HTTP request failed: {exc}") from exc
        finally:
            timer.cancel()
            if sess is not None:
                if sess.active_task is stream_task:
                    sess.active_task = None
                sess.in_flight = False
                if not sess.closed:
                    sess.cancel_requested = False

    async def _cleanup_cancelled_stream(
        self,
        sess: _VllmSession | None,
        stream_task: asyncio.Task[_StreamOutcome],
    ) -> None:
        if sess is not None:
            resp = sess.active_response
            sess.active_response = None
            if resp is not None:
                try:
                    await _close_response(resp)
                except asyncio.CancelledError:
                    self._schedule_close_response(resp)
        if not stream_task.done():
            stream_task.cancel()
        with contextlib.suppress(BaseException):
            await stream_task

    def _make_result(
        self,
        action: DesktopAction,
        *,
        t0: float,
        raw_text: str,
    ) -> PlannerResult:
        return PlannerResult(
            action=action,
            latency_ms=(time.perf_counter() - t0) * 1000.0,
            model=self.settings.model,
            raw_text=raw_text,
        )

    def _commit_turn(
        self,
        sess: _VllmSession,
        *,
        evict_indices: set[int],
        user_text: str,
        user_text_no_ax: str,
        image_b64: str,
        cleaned_text: str,
        effective_goal: str,
        ax_allowed: bool,
        ax_key: str,
        window_title: str,
    ) -> None:
        for idx in sorted(evict_indices):
            turn = sess.turns[idx]
            turn.image_b64 = None
            turn.user_text = turn.user_text_no_ax
        sess.turns.append(
            _VllmHistoryTurn(
                user_text=user_text,
                user_text_no_ax=user_text_no_ax,
                image_b64=image_b64,
                assistant_content=f"<|respond|>{cleaned_text}",
            )
        )
        sess.turns_used += 1
        prev_title = sess.last_window_title
        sess.last_window_title = window_title
        if ax_allowed:
            sess.last_ax_key = ax_key
        elif window_title != prev_title:
            sess.last_ax_key = ""
        if effective_goal.strip():
            sess.last_goal = effective_goal.strip()

    async def _plan_with_retries(
        self,
        ctx: TurnContext,
        *,
        t0: float,
        deadline: float,
        image_b64: str,
        sess: _VllmSession | None,
    ) -> PlannerResult:
        max_parse_retries = 0 if ctx.streaming_partial else max(0, self.settings.max_parse_retries)
        skydive_17 = self._uses_skydive_17()
        force_respond = self._effective_force_respond(ctx)
        turn_ctx = ctx
        parse_attempts = 0
        last_exc: ProtocolError | None = None

        while True:
            user_text, user_text_no_ax, ax_allowed, ax_key, window_title = (
                self._prepare_turn_prompt(turn_ctx, sess=sess)
            )
            turns = sess.turns if sess is not None else []
            evict_indices = _plan_eviction_indices(
                turns,
                max_image_rounds=self._max_image_rounds,
                evict_image_rounds=self._evict_image_rounds,
            )
            messages = self._build_messages(
                turns,
                evict_indices=evict_indices,
                current_user_text=user_text,
                current_image_b64=image_b64,
            )
            body = self._build_request_body(messages, force_respond=force_respond)
            outcome = await self._execute_stream_with_deadline(body, deadline=deadline, sess=sess)
            if outcome.is_silent:
                # Never commit <|silent|> turns into persistent session history.
                return self._make_result(
                    DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                    t0=t0,
                    raw_text=outcome.raw_text,
                )
            try:
                action = parse_duplex_action(
                    outcome.cleaned_text,
                    skydive_17=skydive_17,
                    platform_os=ctx.platform_os,
                    initial_pos=ctx.last_pointer_coord,
                )
            except ProtocolError as exc:
                last_exc = exc
                if parse_attempts >= max_parse_retries:
                    break
                parse_attempts += 1
                retry_note = duplex_parse_retry_note(exc, skydive_17=skydive_17)
                turn_ctx = build_retry_ctx(ctx, retry_note=retry_note)
                continue

            if sess is not None and not sess.closed and self._sessions.get(ctx.session_id) is sess:
                self._commit_turn(
                    sess,
                    evict_indices=evict_indices,
                    user_text=user_text,
                    user_text_no_ax=user_text_no_ax,
                    image_b64=image_b64,
                    cleaned_text=outcome.cleaned_text,
                    effective_goal=ctx.goal,
                    ax_allowed=ax_allowed,
                    ax_key=ax_key,
                    window_title=window_title,
                )
            return self._make_result(action, t0=t0, raw_text=outcome.raw_text)

        if skydive_17:
            raise PlannerError(
                f"Duplex model emitted invalid Skydive-17 action: {last_exc}"
            ) from last_exc
        raise PlannerError(f"Duplex model emitted invalid action JSON: {last_exc}") from last_exc

    async def plan(self, ctx: TurnContext) -> PlannerResult:
        t0 = time.perf_counter()
        if not ctx.frame.jpeg_bytes:
            raise PlannerError("Cannot run duplex vision turn without a valid image frame")
        _, image_b64 = frame_digest_and_b64(ctx.frame)
        deadline = time.monotonic() + float(self.settings.turn_timeout_s)

        if not self._is_persistent_eligible(ctx):
            return await self._plan_with_retries(
                ctx, t0=t0, deadline=deadline, image_b64=image_b64, sess=None
            )

        max_turns = max(1, self.settings.max_session_turns)
        while True:
            sess = self._get_or_create_session(ctx.session_id, ctx.revision)
            async with sess.lock:
                if sess.closed or self._sessions.get(ctx.session_id) is not sess:
                    continue
                if not self._can_reuse_session(sess, revision=ctx.revision, max_turns=max_turns):
                    self._evict_session_sync(ctx.session_id)
                    continue
                return await self._plan_with_retries(
                    ctx, t0=t0, deadline=deadline, image_b64=image_b64, sess=sess
                )
