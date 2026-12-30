"""Native stock-vLLM HTTP/SSE full-duplex vision-action planner (`profile="vllm_mysky"`).

Targets any unmodified OpenAI-compatible `vllm serve` endpoint (`/v1/chat/completions`)
using standard `image_url` payloads, `chat_template_kwargs={"enable_thinking": false}`,
`stop_token_ids=[silent_token_id, im_end_token_id]`, selective `logit_bias` for active vs
passive turns, configurable KV prefix-cache history (default batch image/AX eviction
`K=6, evict=3`, or `Compact1f` text-only history with `max_image_rounds=1`), and immediate
HTTP stream abort (`aclose()`) for barge-in cancellation.
"""

from __future__ import annotations

import asyncio
import codecs
import contextlib
import hashlib
import importlib
import json
import pathlib
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any
from urllib.parse import urlsplit, urlunsplit

import httpx

from ..config import DuplexSettings, validate_http_base_url
from ..protocol import (
    ActionKind,
    DesktopAction,
    FrameRecord,
    ProtocolError,
    format_platform_os_label,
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
from .gating import SILENT_TOKENS, strip_duplex_control_tags
from .v32_stream import (
    derive_reserved_tokens,
    observation_from_context,
    parse_v32_stream_output,
    render_v32_observation,
    v32_decision_to_desktop_action,
    v32_stream_system_prompt,
)

_MAX_SESSIONS = 64
_MAX_STREAM_CHARS = 65_536
_MAX_STREAM_BYTES = 512 * 1024
_MAX_SSE_LINE_BYTES = 128 * 1024
_MAX_ERROR_SNIPPET_BYTES = 4096
_ALLOWED_FINISH_REASONS: frozenset[str] = frozenset({"stop"})
_SSE_CONTROL_PREFIXES: tuple[str, ...] = ("event:", "id:", "retry:")
_SSE_BARE_FIELDS: frozenset[str] = frozenset({"data", "event", "id", "retry"})


class _TurnCancelledByClient(Exception):
    """Internal signal raised when an in-flight SSE stream is aborted by barge-in/reset."""


class _TurnTimedOut(Exception):
    """Internal signal raised when an in-flight SSE stream exceeds `turn_timeout_s`."""


class _RetryableHttpStatusError(Exception):
    """Internal signal raised on non-200 HTTP status eligible for UUID cache fallback."""

    def __init__(self, status_code: int, body_snippet: str) -> None:
        super().__init__(f"HTTP {status_code}")
        self.status_code = status_code
        self.body_snippet = body_snippet


@dataclass
class _VllmHistoryTurn:
    user_text: str
    user_text_no_ax: str
    image_b64: str | None
    assistant_content: str
    image_uuid: str | None = None


@dataclass
class _VllmSession:
    revision: int
    platform_os_label: str = ""
    turns: list[_VllmHistoryTurn] = field(default_factory=list)
    last_goal: str = ""
    last_ax_key: str = ""
    last_ax_turn_idx: int | None = None
    last_window_title: str = ""
    image_uuid_disabled: bool = False
    closed: bool = False
    in_flight: bool = False
    cancel_requested: bool = False
    active_response: httpx.Response | None = None
    active_task: asyncio.Task[Any] | None = None
    active_task_cancelled: bool = False
    lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class _SseStreamState:
    chunks: list[str] = field(default_factory=list)
    total_chars: int = 0
    saw_done: bool = False
    finish_reason: str | None = None
    stop_reason: Any = None
    stream_id: str | None = None


@dataclass(frozen=True)
class _StreamOutcome:
    raw_text: str
    cleaned_text: str
    is_silent: bool
    stopped_on_silent: bool = False


def _validate_header_token(api_key: str) -> None:
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in api_key):
        raise ValueError("Invalid duplex api_key: must not contain control characters")


def _resolve_completions_endpoint(settings: DuplexSettings) -> str:
    """Resolve and validate the `/chat/completions` HTTP(S) endpoint strictly from `base_url`."""
    normalized = validate_http_base_url(settings.base_url, label="Duplex base URL")
    parsed = urlsplit(normalized)
    path = (parsed.path or "").rstrip("/")
    if not path.endswith("/chat/completions"):
        path = f"{path}/chat/completions"
    return urlunsplit((parsed.scheme, parsed.netloc, path, parsed.query, ""))


async def _close_response(resp: httpx.Response, *, timeout: float = 1.0) -> None:
    with contextlib.suppress(Exception):
        await asyncio.wait_for(resp.aclose(), timeout=timeout)


def _is_mm_cache_miss_error(status_code: int, body_snippet: str) -> bool:
    """Return True if an HTTP 400/500 error body matches vLLM multimodal cache-miss wording."""
    if status_code not in (400, 500):
        return False
    low = body_snippet.lower()
    return "cache miss" in low or "cache_miss" in low or "data is not provided" in low


class _TokenizersAdapter:
    """Minimal HF-compatible adapter over lightweight `tokenizers.Tokenizer`."""

    def __init__(self, tokenizer: Any, all_special_tokens: tuple[str, ...]) -> None:
        self._tokenizer = tokenizer
        self.all_special_tokens = all_special_tokens

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(self._tokenizer.encode(text, add_special_tokens=add_special_tokens).ids)


class _HfTokenizerAdapter:
    """Minimal wrapper forcing `truncation=False` on HF `AutoTokenizer.encode`."""

    def __init__(self, tokenizer: Any) -> None:
        self._tokenizer = tokenizer
        self.all_special_tokens = getattr(tokenizer, "all_special_tokens", ())
        self.additional_special_tokens = getattr(tokenizer, "additional_special_tokens", ())
        self.added_tokens_decoder = getattr(tokenizer, "added_tokens_decoder", {})

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return list(
            self._tokenizer.encode(text, add_special_tokens=add_special_tokens, truncation=False)
        )


def _load_local_memo_tokenizer(raw_path: str) -> Any:
    """Load an exact local tokenizer strictly offline (fail-closed on any error)."""
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in raw_path):
        raise ValueError("Invalid memo_tokenizer_path: must not contain control characters")
    path = pathlib.Path(raw_path.strip()).expanduser()
    if not path.exists():
        raise ValueError(f"memo_tokenizer_path does not exist: {path}")

    json_path: pathlib.Path | None = None
    if path.is_file():
        if path.suffix.lower() != ".json":
            raise ValueError(f"memo_tokenizer_path file must be a .json file: {path}")
        json_path = path
    elif path.is_dir():
        cand = path / "tokenizer.json"
        if cand.is_file():
            json_path = cand
    else:
        raise ValueError(f"Unsupported memo_tokenizer_path: {path}")

    if json_path is not None:
        try:
            tokenizers_mod: Any | None = importlib.import_module("tokenizers")
        except ModuleNotFoundError:
            tokenizers_mod = None
        if tokenizers_mod is not None:
            try:
                raw_data = json.loads(json_path.read_text(encoding="utf-8"))
                if not isinstance(raw_data, dict):
                    raise ValueError("tokenizer.json must contain a JSON object")
                added = raw_data.get("added_tokens")
                specials = tuple(
                    tok["content"]
                    for tok in (added if isinstance(added, list) else ())
                    if isinstance(tok, dict)
                    and tok.get("special") is True
                    and isinstance(tok.get("content"), str)
                )
                tok_obj = tokenizers_mod.Tokenizer.from_file(str(json_path))
                tok_obj.no_truncation()
                tok_obj.no_padding()
            except Exception as exc:
                raise ValueError(
                    f"Failed to load local memo tokenizer from {json_path}: {exc}"
                ) from exc
            return _TokenizersAdapter(tok_obj, specials)

    model_dir = path if path.is_dir() else (path.parent if path.name == "tokenizer.json" else None)
    if model_dir is None:
        raise RuntimeError(
            "Loading a standalone tokenizer JSON file requires the `tokenizers` package"
        )
    try:
        transformers_mod = importlib.import_module("transformers")
    except ModuleNotFoundError as exc:
        raise RuntimeError(
            "memo_tokenizer_path requires `tokenizers` or `transformers` to be installed"
        ) from exc
    try:
        return _HfTokenizerAdapter(
            transformers_mod.AutoTokenizer.from_pretrained(str(model_dir), local_files_only=True)
        )
    except Exception as exc:
        raise ValueError(f"Failed to load local memo tokenizer from {model_dir}: {exc}") from exc


def _build_user_message(
    *,
    user_text: str,
    image_b64: str | None,
    image_uuid: str | None = None,
    uuid_only: bool = False,
) -> dict[str, Any]:
    if image_b64 is not None or (uuid_only and image_uuid is not None):
        image_part: dict[str, Any] = {
            "type": "image_url",
            "image_url": (
                None
                if uuid_only and image_uuid is not None
                else {"url": f"data:image/jpeg;base64,{image_b64}"}
            ),
        }
        if image_uuid is not None:
            image_part["uuid"] = image_uuid
        content: list[dict[str, Any]] = [image_part]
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
        memo_tokenizer: Any | None = None,
    ) -> None:
        if settings.profile != "vllm_mysky":
            raise ValueError(
                f"VllmDuplexPlanner requires profile='vllm_mysky', got {settings.profile!r}"
            )
        _validate_header_token(settings.api_key)
        self._endpoint = _resolve_completions_endpoint(settings)
        self.settings = settings
        self._v32 = settings.prompt_protocol == "v32_stream"
        self._memo_tokenizer = (
            memo_tokenizer
            if memo_tokenizer is not None
            else (
                _load_local_memo_tokenizer(settings.memo_tokenizer_path)
                if settings.memo_tokenizer_path.strip()
                else None
            )
        )
        self._reserved_tokens = derive_reserved_tokens(self._memo_tokenizer)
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
        self._closed = False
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
        return self._v32 or self.settings.action_format == "skydive_17"

    def _is_persistent_eligible(self, ctx: TurnContext) -> bool:
        if ctx.streaming_partial and not self._v32:
            return False
        sid = (ctx.session_id or "").strip()
        return bool(self.settings.persistent_session and sid and sid != "stateless")

    async def push_video_frame(self, session_id: str, frame: FrameRecord) -> bool:
        """Lightweight digest deduplication without storing frames or bloating image budget."""
        sid = (session_id or "").strip()
        if self._closed or not sid or sid == "stateless" or not frame.jpeg_bytes:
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
        if task is not None and not sess.active_task_cancelled and not task.done():
            sess.active_task_cancelled = True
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
        if task is not None and not sess.active_task_cancelled and not task.done():
            sess.active_task_cancelled = True
            task.cancel()

    async def close(self) -> None:
        self._closed = True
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
            if task is not None and not sess.active_task_cancelled and not task.done():
                sess.active_task_cancelled = True
                task.cancel()
            resp = sess.active_response
            sess.active_response = None
            if resp is not None:
                close_coros.append(_close_response(resp))
        if close_coros:
            await asyncio.gather(*close_coros, return_exceptions=True)
        while self._bg_close_tasks:
            pending = list(self._bg_close_tasks)
            await asyncio.gather(*pending, return_exceptions=True)
        if self._owns_client:
            await self._client.aclose()

    def _can_reuse_session(
        self,
        sess: _VllmSession,
        *,
        revision: int,
        max_turns: int,
        platform_os_label: str = "",
    ) -> bool:
        return (
            not sess.closed
            and sess.revision == revision
            and (max_turns >= self._max_image_rounds or len(sess.turns) < max_turns)
            and sess.platform_os_label == platform_os_label
        )

    def _get_or_create_session(
        self, session_id: str, revision: int, *, platform_os_label: str = ""
    ) -> _VllmSession:
        existing = self._sessions.get(session_id)
        max_turns = max(1, self.settings.max_session_turns)
        if existing is not None and self._can_reuse_session(
            existing,
            revision=revision,
            max_turns=max_turns,
            platform_os_label=platform_os_label,
        ):
            self._sessions.move_to_end(session_id)
            return existing
        if existing is not None:
            self._sessions.pop(session_id, None)
            self._terminate_session_sync(existing)
        sess = _VllmSession(revision=revision, platform_os_label=platform_os_label)
        self._sessions[session_id] = sess
        self._sessions.move_to_end(session_id)
        while len(self._sessions) > _MAX_SESSIONS:
            _, oldest = self._sessions.popitem(last=False)
            self._terminate_session_sync(oldest)
        return sess

    def _plan_eviction(self, turns: list[_VllmHistoryTurn]) -> tuple[set[int], int]:
        """Plan against original indices. Only a successful action commits either eviction."""
        images = [i for i, turn in enumerate(turns) if turn.image_b64 is not None]
        evict = (
            set(images[: self._evict_image_rounds])
            if len(images) >= self._max_image_rounds
            else set()
        )
        # If the text limit would be crossed before the next image batch, trim
        # now to avoid a second prefix change. Compact1f has no stored images.
        until_next = len(evict) or 1
        if len(turns) + until_next <= self.settings.max_session_turns:
            return evict, 0
        first_live = images[len(evict)] if len(evict) < len(images) else len(turns)
        # Keep the most recent action even for an oversized batch (unless capped at one).
        return evict, min(first_live, self.settings.evict_text_turns, max(1, len(turns) - 1))

    def _prepare_turn_prompt(
        self,
        ctx: TurnContext,
        *,
        sess: _VllmSession | None,
        evict_indices: set[int],
        drop_turns: int = 0,
    ) -> tuple[str, str, bool, str, str]:
        """Return `(user_text, user_text_no_ax, ax_allowed, ax_key, window_title)`."""
        skydive_17 = self._uses_skydive_17()
        effective_goal = ctx.goal
        has_steering = bool(ctx.steering_text.strip())
        ax_allowed = ((not ctx.passive_frame) or has_steering) and format_platform_os_label(
            ctx.platform_os
        ) != "Windows"
        cleaned_ax = sanitize_ax_tree_for_prompt(ctx.frame.ax_tree) if ax_allowed else ""
        window_title = ctx.frame.window_title or ""
        ax_key = _ax_tree_state_key(window_title, cleaned_ax)
        reusing = sess is not None and len(sess.turns) > drop_turns
        ax_carried_in_live_prefix = (
            sess is not None
            and sess.last_ax_turn_idx is not None
            and drop_turns <= sess.last_ax_turn_idx < len(sess.turns)
            and sess.last_ax_turn_idx not in evict_indices
            and sess.turns[sess.last_ax_turn_idx].user_text
            != sess.turns[sess.last_ax_turn_idx].user_text_no_ax
        )
        omit_ax = bool(
            reusing
            and sess is not None
            and ax_key
            and ax_key == sess.last_ax_key
            and ax_carried_in_live_prefix
        )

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
        drop_turns: int = 0,
        current_user_text: str,
        current_image_b64: str,
        current_image_uuid: str | None = None,
        history_uuid_only: bool = False,
        include_history_uuid: bool = False,
        platform_os: str = "",
    ) -> list[dict[str, Any]]:
        messages: list[dict[str, Any]] = [
            {
                "role": "system",
                "content": v32_stream_system_prompt(platform_os)
                if self._v32
                else duplex_system_prompt(
                    skydive_17=self._uses_skydive_17(), platform_os=platform_os
                ),
            }
        ]
        for idx, turn in enumerate(turns):
            if idx < drop_turns:
                continue
            if idx in evict_indices:
                messages.append(_build_user_message(user_text=turn.user_text_no_ax, image_b64=None))
            else:
                turn_uuid = (
                    turn.image_uuid if include_history_uuid and turn.image_b64 is not None else None
                )
                messages.append(
                    _build_user_message(
                        user_text=turn.user_text,
                        image_b64=turn.image_b64,
                        image_uuid=turn_uuid,
                        uuid_only=bool(history_uuid_only and turn_uuid is not None),
                    )
                )
            if self._v32:
                messages.append(
                    {
                        "role": "assistant",
                        "content": f"<think>\n\n</think>\n\n{turn.assistant_content}",
                        "reasoning_content": "",
                    }
                )
            else:
                messages.append({"role": "assistant", "content": turn.assistant_content})
        messages.append(
            _build_user_message(
                user_text=current_user_text,
                image_b64=current_image_b64,
                image_uuid=current_image_uuid,
            )
        )
        return messages

    def _build_request_body(
        self,
        messages: list[dict[str, Any]],
        *,
        ctx: TurnContext,
    ) -> dict[str, Any]:
        steering = ctx.steering_text.strip()
        fast_path = ctx.streaming_partial or (ctx.passive_frame and not steering)
        body: dict[str, Any] = {
            "model": self.settings.model,
            "messages": messages,
            "temperature": float(self.settings.temperature),
            "max_tokens": int(self.settings.max_tokens),
            "stream": True,
            "stop_token_ids": list(self._stop_token_ids),
            "skip_special_tokens": False,
            "include_stop_str_in_output": True,
            "chat_template_kwargs": {
                "enable_thinking": self.settings.enable_thinking and not fast_path
            },
        }
        # Final speech can still be an unfinished clause under v32.
        if (
            not fast_path
            and not (self._v32 and steering)
            and (steering or self.settings.force_respond)
        ):
            body["logit_bias"] = {str(self.settings.silent_token_id): -100}
        return body

    def _request_headers(self) -> dict[str, str]:
        _validate_header_token(self.settings.api_key)
        headers = {
            "Content-Type": "application/json",
            "Accept": "text/event-stream",
        }
        if self.settings.api_key:
            headers["Authorization"] = f"Bearer {self.settings.api_key}"
        return headers

    def _is_turn_aborted(self, sess: _VllmSession | None, session_id: str) -> bool:
        if self._closed:
            return True
        if sess is None:
            return False
        if sess.cancel_requested or sess.closed:
            return True
        return bool(session_id and self._sessions.get(session_id) is not sess)

    def _process_sse_line(self, raw_line: str, state: _SseStreamState) -> None:
        """Parse one decoded SSE line into `state` with strict v32 framing and ID invariants."""
        line = raw_line.strip()
        if not line or line.startswith(":"):
            return
        if state.saw_done:
            if self._v32:
                raise PlannerError("Unexpected SSE data after [DONE] marker")
            return
        if line in _SSE_BARE_FIELDS or line.startswith(_SSE_CONTROL_PREFIXES):
            if self._v32:
                raise PlannerError("Unexpected non-data SSE line in v32 stream")
            return
        if not line.startswith("data:"):
            raise PlannerError("vLLM duplex stream emitted unexpected non-SSE line")
        data_str = line[5:].strip()
        if not data_str:
            if self._v32:
                raise PlannerError("Empty SSE data payload in v32 stream")
            return
        if data_str == "[DONE]":
            state.saw_done = True
            return
        try:
            chunk = json.loads(data_str)
        except Exception:
            raise PlannerError("vLLM duplex stream emitted malformed JSON chunk") from None
        if not isinstance(chunk, dict):
            raise PlannerError("vLLM duplex stream emitted non-object JSON chunk")
        if chunk.get("error") is not None:
            raise PlannerError("vLLM duplex stream returned an upstream error")

        raw_id = chunk.get("id")
        if self._v32:
            if not isinstance(raw_id, str) or not raw_id.strip():
                raise PlannerError("Missing or invalid mandatory SSE id field")
            if state.stream_id is None:
                state.stream_id = raw_id
            elif raw_id != state.stream_id:
                raise PlannerError("Mixed SSE request id")
        elif isinstance(raw_id, str) and raw_id.strip():
            if state.stream_id is None:
                state.stream_id = raw_id
            elif raw_id != state.stream_id:
                raise PlannerError("Mixed SSE request id")

        choices = chunk.get("choices")
        if self._v32 and (not isinstance(choices, list) or len(choices) != 1):
            raise PlannerError("Expected exactly one v32 stream choice")
        if choices is None:
            return
        if not isinstance(choices, list):
            raise PlannerError("vLLM duplex stream chunk 'choices' must be a list")
        if not choices:
            return
        c0 = choices[0]
        if not isinstance(c0, dict):
            raise PlannerError("vLLM duplex stream choice entry must be an object")
        if self._v32:
            raw_idx = c0.get("index")
            if (
                "index" not in c0
                or isinstance(raw_idx, bool)
                or not isinstance(raw_idx, int)
                or raw_idx != 0
            ):
                raise PlannerError("Missing or invalid mandatory SSE choice index")
            if state.finish_reason is not None:
                raise PlannerError("Unexpected v32 stream choice after terminal finish_reason")
            if c0.get("finish_reason") is None and c0.get("stop_reason") is not None:
                raise PlannerError("Premature v32 stop reason")
        delta = c0.get("delta")
        if delta is not None:
            if not isinstance(delta, dict):
                raise PlannerError("vLLM duplex stream choice 'delta' must be an object")
            if "content" in delta and delta["content"] is not None:
                piece = delta["content"]
                if not isinstance(piece, str):
                    raise PlannerError("vLLM duplex stream delta 'content' must be a string")
                state.total_chars += len(piece)
                if state.total_chars > _MAX_STREAM_CHARS:
                    raise PlannerError(
                        f"vLLM duplex stream exceeded maximum length ({_MAX_STREAM_CHARS} chars)"
                    )
                state.chunks.append(piece)
        fr = c0.get("finish_reason")
        if fr is not None:
            if not isinstance(fr, str):
                raise PlannerError("vLLM duplex stream 'finish_reason' must be a string")
            state.finish_reason = fr
        sr = c0.get("stop_reason")
        if sr is not None:
            state.stop_reason = sr

    async def _consume_sse_response(
        self,
        resp: httpx.Response,
        *,
        sess: _VllmSession | None,
        session_id: str,
    ) -> _StreamOutcome:
        if resp.status_code != 200:
            raise PlannerError(f"vLLM duplex backend returned HTTP {resp.status_code}")

        sse = _SseStreamState()
        total_bytes = 0
        raw_line_bytes = 0
        decoder = codecs.getincrementaldecoder("utf-8")(errors="strict")
        text_buf = ""

        async for raw_chunk in resp.aiter_bytes():
            if self._is_turn_aborted(sess, session_id):
                raise _TurnCancelledByClient()
            if not raw_chunk:
                continue
            total_bytes += len(raw_chunk)
            if total_bytes > _MAX_STREAM_BYTES:
                raise PlannerError(
                    f"vLLM duplex stream exceeded maximum byte size ({_MAX_STREAM_BYTES} bytes)"
                )

            pos = 0
            chunk_len = len(raw_chunk)
            while pos < chunk_len:
                nl = raw_chunk.find(b"\n", pos)
                if nl == -1:
                    raw_line_bytes += chunk_len - pos
                    if raw_line_bytes > _MAX_SSE_LINE_BYTES:
                        raise PlannerError(
                            "vLLM duplex stream line exceeded maximum byte length "
                            f"({_MAX_SSE_LINE_BYTES} bytes)"
                        )
                    break
                raw_line_bytes += nl - pos
                if raw_line_bytes > _MAX_SSE_LINE_BYTES:
                    raise PlannerError(
                        "vLLM duplex stream line exceeded maximum byte length "
                        f"({_MAX_SSE_LINE_BYTES} bytes)"
                    )
                raw_line_bytes = 0
                pos = nl + 1

            try:
                decoded = decoder.decode(raw_chunk, final=False)
            except UnicodeDecodeError:
                raise PlannerError("vLLM duplex stream emitted invalid UTF-8") from None
            text_buf += decoded

            while "\n" in text_buf:
                raw_line, text_buf = text_buf.split("\n", 1)
                self._process_sse_line(raw_line.rstrip("\r"), sse)
                if sse.saw_done and not self._v32:
                    break
            if sse.saw_done and not self._v32:
                break

        if not sse.saw_done or self._v32:
            try:
                tail = decoder.decode(b"", final=True)
            except UnicodeDecodeError:
                raise PlannerError("vLLM duplex stream emitted invalid UTF-8") from None
            text_buf += tail
            if text_buf:
                self._process_sse_line(text_buf.rstrip("\r"), sse)

        if self._is_turn_aborted(sess, session_id):
            raise _TurnCancelledByClient()
        if (
            sse.finish_reason is None
            or sse.finish_reason.strip().lower() not in _ALLOWED_FINISH_REASONS
        ):
            raise PlannerError("vLLM duplex stream did not terminate cleanly with stop")

        raw_text = "".join(sse.chunks)
        if self._v32:
            if (
                not sse.saw_done
                or isinstance(sse.stop_reason, bool | float)
                or sse.stop_reason
                not in (
                    None,
                    "",
                    "<|im_end|>",
                    "<|silent|>",
                    *self._stop_token_ids,
                )
            ):
                raise PlannerError("Incomplete v32 stream or invalid stop reason")
            framed = strip_duplex_control_tags(
                raw_text,
                preserve_framing=True,
                allow_post_respond_think=self.settings.allow_post_respond_think,
                reserved_tokens=(
                    self._reserved_tokens if self.settings.allow_post_respond_think else None
                ),
            )
            if not any(ord(ch) < 32 and ch != "\n" for ch in framed) and framed.lstrip().startswith(
                "<|respond|>"
            ):
                stripped = framed.strip()
                if stripped.endswith("<|im_end|>"):
                    framed = stripped.removesuffix("<|im_end|>")
            return _StreamOutcome(
                raw_text=framed,
                cleaned_text=framed,
                is_silent=False,
                stopped_on_silent=sse.stop_reason in (self.settings.silent_token_id, "<|silent|>"),
            )
        cleaned_text = strip_duplex_control_tags(raw_text)
        stopped_on_silent = (
            not isinstance(sse.stop_reason, bool)
            and sse.stop_reason == self.settings.silent_token_id
        ) or (isinstance(sse.stop_reason, str) and sse.stop_reason.strip().lower() in SILENT_TOKENS)
        is_silent = not cleaned_text or cleaned_text.lower() in SILENT_TOKENS
        if stopped_on_silent and not is_silent:
            raise PlannerError("vLLM duplex stream stopped on silent token after partial output")
        return _StreamOutcome(raw_text=raw_text, cleaned_text=cleaned_text, is_silent=is_silent)

    async def _read_error_snippet(
        self,
        resp: httpx.Response,
        *,
        sess: _VllmSession | None,
        session_id: str,
    ) -> str:
        """Read a bounded error body strictly for internal fallback classification (never logged)."""
        buf = bytearray()
        async for chunk in resp.aiter_bytes():
            if self._is_turn_aborted(sess, session_id):
                raise _TurnCancelledByClient()
            if chunk:
                buf.extend(chunk[: _MAX_ERROR_SNIPPET_BYTES - len(buf)])
                if len(buf) >= _MAX_ERROR_SNIPPET_BYTES:
                    break
        return buf.decode("utf-8", errors="ignore")

    async def _stream_sse_request(
        self,
        body: dict[str, Any],
        *,
        sess: _VllmSession | None,
        session_id: str,
        capture_error_status: tuple[int, ...] = (),
    ) -> _StreamOutcome:
        async with self._client.stream(
            "POST",
            self._endpoint,
            headers=self._request_headers(),
            json=body,
        ) as resp:
            if sess is not None:
                sess.active_response = resp
                if self._is_turn_aborted(sess, session_id):
                    await _close_response(resp)
                    raise _TurnCancelledByClient()
            try:
                if resp.status_code != 200 and resp.status_code in capture_error_status:
                    snippet = await self._read_error_snippet(resp, sess=sess, session_id=session_id)
                    raise _RetryableHttpStatusError(resp.status_code, snippet)
                return await self._consume_sse_response(resp, sess=sess, session_id=session_id)
            finally:
                if sess is not None and sess.active_response is resp:
                    sess.active_response = None

    async def _execute_stream_with_deadline(
        self,
        body: dict[str, Any],
        *,
        deadline: float,
        sess: _VllmSession | None,
        session_id: str,
        capture_error_status: tuple[int, ...] = (),
    ) -> _StreamOutcome:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            raise PlannerError("vLLM duplex turn timed out")

        timed_out = False

        async def _run_stream() -> _StreamOutcome:
            try:
                return await self._stream_sse_request(
                    body,
                    sess=sess,
                    session_id=session_id,
                    capture_error_status=capture_error_status,
                )
            except asyncio.CancelledError:
                if timed_out:
                    raise _TurnTimedOut() from None
                if self._is_turn_aborted(sess, session_id):
                    raise _TurnCancelledByClient() from None
                raise

        stream_task: asyncio.Task[_StreamOutcome] = asyncio.create_task(_run_stream())
        if sess is not None:
            sess.in_flight = True
            sess.cancel_requested = False
            sess.active_task = stream_task
            sess.active_task_cancelled = False

        local_cancelled = False

        def _cancel_stream_once() -> None:
            nonlocal local_cancelled
            if local_cancelled or stream_task.done():
                return
            if sess is not None:
                if sess.active_task_cancelled:
                    local_cancelled = True
                    return
                sess.active_task_cancelled = True
            local_cancelled = True
            stream_task.cancel()

        loop = asyncio.get_running_loop()

        def _on_timeout() -> None:
            nonlocal timed_out
            if not stream_task.done():
                timed_out = True
                _cancel_stream_once()

        timer = loop.call_later(max(0.05, remaining), _on_timeout)
        try:
            # Shield keeps external parent-task cancellation (`t.cancel()`) orthogonal from
            # internal stream cancellation (`cancel_inflight`, reset, close, timeout) on Py3.10+.
            outcome = await asyncio.shield(stream_task)
            if self._is_turn_aborted(sess, session_id):
                raise PlannerError("Duplex turn cancelled")
            return outcome
        except asyncio.CancelledError:
            await self._cleanup_cancelled_stream(sess, stream_task, _cancel_stream_once)
            raise
        except _TurnTimedOut:
            await self._cleanup_cancelled_stream(sess, stream_task, _cancel_stream_once)
            raise PlannerError("vLLM duplex turn timed out") from None
        except _TurnCancelledByClient:
            await self._cleanup_cancelled_stream(sess, stream_task, _cancel_stream_once)
            raise PlannerError("Duplex turn cancelled") from None
        except _RetryableHttpStatusError:
            if self._is_turn_aborted(sess, session_id):
                raise PlannerError("Duplex turn cancelled") from None
            raise
        except PlannerError:
            if self._is_turn_aborted(sess, session_id):
                raise PlannerError("Duplex turn cancelled") from None
            raise
        except httpx.TimeoutException:
            raise PlannerError("vLLM duplex turn timed out") from None
        except Exception as exc:
            if self._is_turn_aborted(sess, session_id):
                raise PlannerError("Duplex turn cancelled") from None
            raise PlannerError(f"vLLM duplex HTTP request failed ({type(exc).__name__})") from None
        finally:
            timer.cancel()
            if sess is not None:
                if sess.active_task is stream_task:
                    sess.active_task = None
                    sess.active_task_cancelled = False
                sess.in_flight = False
                if not sess.closed:
                    sess.cancel_requested = False

    async def _cleanup_cancelled_stream(
        self,
        sess: _VllmSession | None,
        stream_task: asyncio.Task[_StreamOutcome],
        cancel_stream_once: Callable[[], None],
    ) -> None:
        if sess is not None:
            resp = sess.active_response
            sess.active_response = None
            if resp is not None:
                try:
                    await _close_response(resp)
                except asyncio.CancelledError:
                    self._schedule_close_response(resp)
        cancel_stream_once()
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
        drop_turns: int,
        user_text: str,
        user_text_no_ax: str,
        image_b64: str,
        image_uuid: str | None = None,
        cleaned_text: str,
        effective_goal: str,
        ax_allowed: bool,
        ax_key: str,
        window_title: str,
    ) -> None:
        for idx in sorted(evict_indices):
            turn = sess.turns[idx]
            turn.image_b64 = None
            turn.image_uuid = None
            turn.user_text = turn.user_text_no_ax
        del sess.turns[:drop_turns]
        ax_idx = sess.last_ax_turn_idx
        if ax_idx is not None:
            sess.last_ax_turn_idx = (
                None if ax_idx in evict_indices or ax_idx < drop_turns else ax_idx - drop_turns
            )
        keep_committed_image = self._max_image_rounds > 1
        sess.turns.append(
            _VllmHistoryTurn(
                user_text=user_text if keep_committed_image else user_text_no_ax,
                user_text_no_ax=user_text_no_ax,
                image_b64=image_b64 if keep_committed_image else None,
                image_uuid=image_uuid if keep_committed_image else None,
                assistant_content=f"<|respond|>{cleaned_text}",
            )
        )
        new_turn_idx = len(sess.turns) - 1
        prev_title = sess.last_window_title
        sess.last_window_title = window_title
        if ax_allowed:
            sess.last_ax_key = ax_key
            if keep_committed_image and user_text != user_text_no_ax:
                sess.last_ax_turn_idx = new_turn_idx
            elif not keep_committed_image or not ax_key:
                sess.last_ax_turn_idx = None
        elif window_title != prev_title:
            sess.last_ax_key = ""
            sess.last_ax_turn_idx = None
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
        turn_ctx = ctx
        parse_attempts = 0
        last_parse_exc: ProtocolError | None = None
        last_raw_text: str | None = None
        session_id = ctx.session_id if sess is not None else ""

        turns = sess.turns if sess is not None else []
        evict_indices, drop_turns = self._plan_eviction(turns)
        current_image_uuid = (
            uuid.uuid4().hex
            if (
                self.settings.image_uuid_cache
                and sess is not None
                and not sess.image_uuid_disabled
                and not ctx.streaming_partial
                and self._max_image_rounds > 1
            )
            else None
        )

        def _make_body(
            req_user_text: str,
            req_ctx: TurnContext,
            cur_uuid: str | None,
            *,
            history_uuid_only: bool,
            include_history_uuid: bool,
        ) -> dict[str, Any]:
            msgs = self._build_messages(
                turns,
                evict_indices=evict_indices,
                drop_turns=drop_turns,
                current_user_text=req_user_text,
                current_image_b64=image_b64,
                current_image_uuid=cur_uuid,
                history_uuid_only=history_uuid_only,
                include_history_uuid=include_history_uuid,
                platform_os=req_ctx.platform_os,
            )
            return self._build_request_body(msgs, ctx=req_ctx)

        disable_uuid_on_success = False

        def _disable_session_uuid() -> None:
            if sess is not None and disable_uuid_on_success:
                sess.image_uuid_disabled = True
                for prev_turn in sess.turns:
                    prev_turn.image_uuid = None

        while True:
            observation = None
            if self._v32:
                try:
                    observation = observation_from_context(turn_ctx)
                    user_text = render_v32_observation(observation, include_image_placeholder=False)
                except ProtocolError as exc:
                    raise PlannerError("Invalid v32 observation") from exc
                user_text_no_ax, ax_allowed, ax_key = user_text, False, ""
                window_title = turn_ctx.frame.window_title
            else:
                user_text, user_text_no_ax, ax_allowed, ax_key, window_title = (
                    self._prepare_turn_prompt(
                        turn_ctx,
                        sess=sess,
                        evict_indices=evict_indices,
                        drop_turns=drop_turns,
                    )
                )
            allow_uuid = bool(
                self.settings.image_uuid_cache
                and sess is not None
                and not sess.image_uuid_disabled
                and not disable_uuid_on_success
            )
            req_image_uuid = current_image_uuid if allow_uuid else None
            used_uuid_refs = allow_uuid and any(
                idx >= drop_turns
                and idx not in evict_indices
                and turn.image_b64 is not None
                and turn.image_uuid is not None
                for idx, turn in enumerate(turns)
            )
            body = _make_body(
                user_text,
                turn_ctx,
                req_image_uuid,
                history_uuid_only=used_uuid_refs,
                include_history_uuid=allow_uuid,
            )
            fallback_statuses: tuple[int, ...] = (
                (400, 422, 500)
                if used_uuid_refs
                else ((400, 422) if req_image_uuid is not None else ())
            )
            try:
                outcome = await self._execute_stream_with_deadline(
                    body,
                    deadline=deadline,
                    sess=sess,
                    session_id=session_id,
                    capture_error_status=fallback_statuses,
                )
            except _RetryableHttpStatusError as err:
                if self._is_turn_aborted(sess, session_id):
                    raise PlannerError("Duplex turn cancelled") from None
                retry_include_uuid = used_uuid_refs and _is_mm_cache_miss_error(
                    err.status_code, err.body_snippet
                )
                retry_body = _make_body(
                    user_text,
                    turn_ctx,
                    req_image_uuid if retry_include_uuid else None,
                    history_uuid_only=False,
                    include_history_uuid=retry_include_uuid,
                )
                outcome = await self._execute_stream_with_deadline(
                    retry_body,
                    deadline=deadline,
                    sess=sess,
                    session_id=session_id,
                )
                if not retry_include_uuid:
                    req_image_uuid = None
                    if err.status_code in (400, 422):
                        disable_uuid_on_success = True
            if self._is_turn_aborted(sess, session_id):
                raise PlannerError("Duplex turn cancelled")
            cleaned_text = outcome.cleaned_text
            try:
                if observation is not None:
                    decision = parse_v32_stream_output(
                        cleaned_text,
                        mode=observation.mode,
                        platform_os=ctx.platform_os,
                        initial_pos=ctx.last_pointer_coord,
                        stopped_on_silent=outcome.stopped_on_silent,
                        tokenizer=self._memo_tokenizer,
                        reserved_tokens=self._reserved_tokens,
                    )
                    action = v32_decision_to_desktop_action(decision)
                    if decision.decision_kind == "silent":
                        if self._is_turn_aborted(sess, session_id):
                            raise PlannerError("Duplex turn cancelled")
                        _disable_session_uuid()
                        return self._make_result(action, t0=t0, raw_text=outcome.raw_text)
                    memo = f"{decision.memo_line}\n" if decision.memo_line else ""
                    cleaned_text = memo + decision.action_body
                elif outcome.is_silent:
                    if self._is_turn_aborted(sess, session_id):
                        raise PlannerError("Duplex turn cancelled")
                    _disable_session_uuid()
                    return self._make_result(
                        DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
                        t0=t0,
                        raw_text=outcome.raw_text,
                    )
                else:
                    action = parse_duplex_action(
                        cleaned_text,
                        skydive_17=skydive_17,
                        platform_os=ctx.platform_os,
                        initial_pos=ctx.last_pointer_coord,
                    )
            except ProtocolError as exc:
                last_parse_exc = exc
                last_raw_text = outcome.raw_text
                if parse_attempts >= max_parse_retries:
                    break
                parse_attempts += 1
                retry_note = (
                    "Previous response was invalid. Follow v32-stream/1 for this mode."
                    if self._v32
                    else duplex_parse_retry_note(exc, skydive_17=skydive_17)
                )
                turn_ctx = build_retry_ctx(ctx, retry_note=retry_note)
                continue

            if self._is_turn_aborted(sess, session_id):
                raise PlannerError("Duplex turn cancelled")
            _disable_session_uuid()
            # Live speech may read the prefix, but speculative turns must never write it.
            if sess is not None and not ctx.streaming_partial:
                self._commit_turn(
                    sess,
                    evict_indices=evict_indices,
                    drop_turns=drop_turns,
                    user_text=user_text,
                    user_text_no_ax=user_text_no_ax,
                    image_b64=image_b64,
                    image_uuid=req_image_uuid,
                    cleaned_text=cleaned_text,
                    effective_goal=ctx.goal,
                    ax_allowed=ax_allowed,
                    ax_key=ax_key,
                    window_title=window_title,
                )
            return self._make_result(action, t0=t0, raw_text=outcome.raw_text)

        err_msg = (
            "Duplex model emitted invalid Skydive-17 action"
            if skydive_17
            else "Duplex model emitted invalid action JSON"
        )
        raise PlannerError(
            err_msg,
            parse_detail=str(last_parse_exc) if last_parse_exc is not None else None,
            raw_text_snippet=last_raw_text[:120] if last_raw_text is not None else None,
        ) from None

    async def plan(self, ctx: TurnContext) -> PlannerResult:
        t0 = time.perf_counter()
        if self._closed:
            raise PlannerError("Duplex planner is closed")
        if not ctx.frame.jpeg_bytes:
            raise PlannerError("Cannot run duplex vision turn without a valid image frame")
        _, image_b64 = frame_digest_and_b64(ctx.frame)
        deadline = time.monotonic() + float(self.settings.turn_timeout_s)

        if not self._is_persistent_eligible(ctx):
            return await self._plan_with_retries(
                ctx, t0=t0, deadline=deadline, image_b64=image_b64, sess=None
            )

        max_turns = max(1, self.settings.max_session_turns)
        os_label = format_platform_os_label(ctx.platform_os)
        while True:
            if self._closed:
                raise PlannerError("Duplex planner is closed")
            sess = self._get_or_create_session(
                ctx.session_id, ctx.revision, platform_os_label=os_label
            )
            async with sess.lock:
                if self._closed:
                    raise PlannerError("Duplex planner is closed")
                if sess.closed or self._sessions.get(ctx.session_id) is not sess:
                    raise PlannerError("Duplex turn cancelled")
                if not self._can_reuse_session(
                    sess,
                    revision=ctx.revision,
                    max_turns=max_turns,
                    platform_os_label=os_label,
                ):
                    self._evict_session_sync(ctx.session_id)
                    continue
                return await self._plan_with_retries(
                    ctx, t0=t0, deadline=deadline, image_b64=image_b64, sess=sess
                )
