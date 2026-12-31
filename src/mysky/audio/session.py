"""Non-blocking streaming audio transcription coordinator for WebSocket sessions."""

from __future__ import annotations

import asyncio
import contextlib
from collections import deque
from collections.abc import Awaitable, Callable
from time import monotonic as _monotonic
from typing import Any, Literal

from fastapi import WebSocketDisconnect

from .asr import ROLLING_CONTEXT_MAX_CHARS, ASRBackend, sanitize_rolling_context
from .pipeline import (
    AudioEvent,
    is_asr_hallucination,
    is_immediate_stop_phrase,
    is_stop_phrase,
    should_suppress_transcript,
)

SendJsonFn = Callable[[dict[str, Any]], Awaitable[None]]
UtteranceEnhancerFn = Callable[[bytes, int], bytes]
_FinalQueueItem = tuple[AudioEvent, bool, int] | tuple[Literal["flush_ack"], int] | None
_ROLLING_CONTEXT_MAX_UTTS, _ROLLING_CONTEXT_TTL_S = 2, 60.0


class AudioStreamSession:
    """Coordinates non-blocking latest-only partial and FIFO final ASR emissions for one WebSocket."""

    def __init__(
        self,
        *,
        send_json: SendJsonFn,
        asr: ASRBackend | None,
        sample_rate: int,
        prompt_hints: tuple[str, ...] = (),
        utterance_enhancer: UtteranceEnhancerFn | None = None,
    ) -> None:
        self._send_json, self._asr = send_json, asr
        self._sample_rate = max(8000, int(sample_rate))
        self._prompt_hints: tuple[str, ...] = tuple(prompt_hints)
        self._utterance_enhancer: UtteranceEnhancerFn | None = utterance_enhancer
        self._generation = self._max_completed_utterance_id = self._pending_finals = 0
        self._closed = False
        self._partial_task: asyncio.Task[None] | None = None
        self._active_partial_key: tuple[int, int] | None = None
        self._pending_partial: tuple[AudioEvent, int] | None = None
        self._finalized_chunks: set[tuple[int, int]] = set()
        self._final_queue: asyncio.Queue[_FinalQueueItem] = asyncio.Queue()
        self._final_worker: asyncio.Task[None] | None = None
        self._retired_tasks: set[asyncio.Task[None]] = set()
        self._rolling_context_chunks: deque[str] = deque(maxlen=_ROLLING_CONTEXT_MAX_UTTS)
        self._rolling_context_updated_at = 0.0

    def _stale(self, gen: int) -> bool:
        return self._closed or gen != self._generation

    def _has_ctx(self) -> bool:
        return bool(getattr(self._asr, "supports_rolling_context", False))

    def _clear_ctx(self) -> None:
        self._rolling_context_chunks.clear()
        self._rolling_context_updated_at = 0.0

    async def _safe_send(self, payload: dict[str, Any]) -> bool:
        try:
            await self._send_json(payload)
            return True
        except (WebSocketDisconnect, RuntimeError):
            self._closed = True
            return False

    @staticmethod
    async def _yield_briefly(done_pred: Callable[[], bool]) -> None:
        for _ in range(3):
            if done_pred():
                break
            await asyncio.sleep(0)

    def _active_rolling_context(self) -> str:
        if not self._has_ctx() or not self._rolling_context_chunks:
            return ""
        if (_monotonic() - self._rolling_context_updated_at) > _ROLLING_CONTEXT_TTL_S:
            self._clear_ctx()
            return ""
        joined = " ".join(self._rolling_context_chunks)
        if len(joined) > ROLLING_CONTEXT_MAX_CHARS:
            tail, lead = joined[-ROLLING_CONTEXT_MAX_CHARS:], joined[-ROLLING_CONTEXT_MAX_CHARS - 1]
            if lead.isascii() and lead.isalnum() and 0 < (sep := tail.find(" ")) < len(tail) - 1:
                tail = tail[sep + 1 :]
            joined = tail.lstrip()
        return joined

    def _record_rolling_context(self, text: str) -> None:
        if not self._has_ctx():
            return
        if not (clean := sanitize_rolling_context(text)) or is_stop_phrase(clean):
            return
        now = _monotonic()
        if (
            self._rolling_context_chunks
            and (now - self._rolling_context_updated_at) > _ROLLING_CONTEXT_TTL_S
        ):
            self._rolling_context_chunks.clear()
        if not self._rolling_context_chunks or self._rolling_context_chunks[-1] != clean:
            self._rolling_context_chunks.append(clean)
        self._rolling_context_updated_at = now

    def _filter_transcript(
        self,
        text: str,
        *,
        rolling_ctx: str,
        voiced_ms: int,
        check_suppress: bool = False,
        active: bool = False,
    ) -> tuple[str, bool]:
        if not self._has_ctx():
            self._clear_ctx()
            rolling_ctx = ""
        if not text:
            return "", False
        hints = self._prompt_hints
        sup = is_asr_hallucination(
            text, prompt_hints=hints, rolling_context=rolling_ctx, voiced_ms=voiced_ms
        )
        if not sup and check_suppress:
            sup = should_suppress_transcript(
                text,
                active=active,
                prompt_hints=hints,
                rolling_context=rolling_ctx,
                voiced_ms=voiced_ms,
            )
        return ("", True) if sup else (text, False)

    async def _transcribe(self, pcm16: bytes, *, context: str = "") -> str:
        asr = self._asr
        assert asr is not None
        if context and self._has_ctx():
            asr_any: Any = asr
            return str(
                await asr_any.transcribe(pcm16, sample_rate=self._sample_rate, context=context)
            )
        return await asr.transcribe(pcm16, sample_rate=self._sample_rate)

    def _is_finalized(self, uid: int, idx: int) -> bool:
        return (uid, idx) in self._finalized_chunks or 0 < uid <= self._max_completed_utterance_id

    def _maybe_start_pending_partial(self) -> None:
        busy = self._partial_task is not None and not self._partial_task.done()
        if self._closed or self._asr is None or self._pending_finals > 0 or busy:
            return
        pending, self._pending_partial = self._pending_partial, None
        if pending is not None:
            ev, gen = pending
            key = (ev.utterance_id, ev.chunk_index)
            if gen == self._generation and ev.pcm16 and not self._is_finalized(*key):
                self._active_partial_key = key
                self._partial_task = asyncio.create_task(self._run_partial(ev, gen))

    def _retire_partial_task(self) -> None:
        task, self._partial_task, self._active_partial_key = self._partial_task, None, None
        if task is not None and not task.done():
            self._retired_tasks.add(task)
            task.add_done_callback(self._retired_tasks.discard)
            task.cancel()

    def set_utterance_enhancer(self, enhancer: UtteranceEnhancerFn | None) -> None:
        self._utterance_enhancer = enhancer

    def on_reset(self) -> None:
        """Invalidate in-flight and queued partials and finals when the audio pipeline resets."""
        self._generation += 1
        self._pending_partial = None
        self._clear_ctx()
        self._retire_partial_task()
        while True:
            try:
                dropped = self._final_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
            if dropped is not None and len(dropped) == 3:
                self._pending_finals = max(0, self._pending_finals - 1)

    async def emit_flushed(self) -> None:
        """Emit `audio.flushed` strictly after all previously queued finals complete."""
        if self._closed:
            return
        idle = self._final_worker is None or self._final_worker.done()
        if self._pending_finals == 0 and self._final_queue.empty() and idle:
            await self._safe_send({"type": "audio.flushed"})
            return
        if idle:
            self._final_worker = asyncio.create_task(self._final_worker_loop())
        self._final_queue.put_nowait(("flush_ack", self._generation))
        await self._yield_briefly(self._final_queue.empty)

    async def emit(self, ev: AudioEvent, *, active: bool) -> None:
        if self._closed:
            return
        if ev.kind in {"speech_start", "barge_in"}:
            payload = {
                "type": ev.kind,
                "rms": round(ev.rms, 5),
                "vad_prob": round(ev.vad_prob, 3),
                "snr_ratio": round(ev.snr_ratio, 2),
                "utterance_id": ev.utterance_id,
            }
            await self._send_json(payload)
            return
        key = (ev.utterance_id, ev.chunk_index)
        if ev.kind == "utterance_partial":
            if self._asr is None or not ev.pcm16 or self._is_finalized(*key):
                return
            if self._pending_finals > 0 or (self._partial_task and not self._partial_task.done()):
                self._pending_partial = (ev, self._generation)
                return
            self._active_partial_key = key
            self._partial_task = asyncio.create_task(self._run_partial(ev, self._generation))
            await self._yield_briefly(
                lambda: self._partial_task is None or self._partial_task.done()
            )
            return
        if ev.kind == "utterance_end":
            self._finalized_chunks.add(key)
            if not ev.truncated:
                self._max_completed_utterance_id = max(
                    self._max_completed_utterance_id, ev.utterance_id
                )
            if len(self._finalized_chunks) > 256:
                cutoff = ev.utterance_id - 128
                self._finalized_chunks = {k for k in self._finalized_chunks if k[0] >= cutoff}
            if self._pending_partial is not None:
                pk = (self._pending_partial[0].utterance_id, self._pending_partial[0].chunk_index)
                if pk <= key or self._is_finalized(*pk):
                    self._pending_partial = None
            ak = self._active_partial_key
            if ak is not None and (ak <= key or self._is_finalized(*ak)):
                self._retire_partial_task()
            self._pending_finals += 1
            if self._final_worker is None or self._final_worker.done():
                self._final_worker = asyncio.create_task(self._final_worker_loop())
            self._final_queue.put_nowait((ev, active, self._generation))
            await self._yield_briefly(self._final_queue.empty)

    async def _run_partial(self, ev: AudioEvent, gen: int) -> None:
        cur_ev: AudioEvent | None = ev
        cur_gen = gen
        try:
            while cur_ev is not None and not self._closed:
                key = (cur_ev.utterance_id, cur_ev.chunk_index)
                self._active_partial_key = key
                try:
                    if self._asr and not self._stale(cur_gen) and not self._is_finalized(*key):
                        ctx = self._active_rolling_context()
                        try:
                            raw = await self._transcribe(cur_ev.pcm16, context=ctx)
                        except Exception:
                            raw = ""
                        txt, _ = self._filter_transcript(
                            raw, rolling_ctx=ctx, voiced_ms=cur_ev.voiced_ms
                        )
                        if txt and not self._stale(cur_gen) and not self._is_finalized(*key):
                            payload = {
                                "type": "transcript.partial",
                                "text": txt,
                                "is_stop": is_immediate_stop_phrase(txt),
                                "bytes": len(cur_ev.pcm16),
                                "voiced_ms": cur_ev.voiced_ms,
                                "chunk_index": cur_ev.chunk_index,
                                "utterance_id": cur_ev.utterance_id,
                                "audio_incomplete": bool(getattr(cur_ev, "damaged", False)),
                            }
                            if not await self._safe_send(payload):
                                return
                finally:
                    if self._active_partial_key == key:
                        self._active_partial_key = None
                if self._pending_finals > 0 or self._closed:
                    return
                pending, self._pending_partial = self._pending_partial, None
                if (
                    pending is None
                    or pending[1] != self._generation
                    or self._is_finalized(pending[0].utterance_id, pending[0].chunk_index)
                ):
                    return
                cur_ev, cur_gen = pending
        finally:
            if self._partial_task is asyncio.current_task():
                self._partial_task = None

    async def _final_worker_loop(self) -> None:
        while not self._closed:
            item = await self._final_queue.get()
            if item is None:
                return
            if len(item) == 2:
                if not self._stale(item[1]) and not await self._safe_send(
                    {"type": "audio.flushed"}
                ):
                    return
                continue
            ev, active, gen = item
            try:
                await self._emit_utterance_end(ev, active, gen)
            except (WebSocketDisconnect, RuntimeError):
                self._closed = True
                return
            finally:
                self._pending_finals = max(0, self._pending_finals - 1)
                if self._pending_finals == 0 and not self._closed:
                    self._maybe_start_pending_partial()

    async def _emit_utterance_end(self, ev: AudioEvent, active: bool, gen: int) -> None:
        if self._stale(gen):
            return
        transcript, pcm = "", ev.pcm16
        if self._utterance_enhancer is not None and pcm:
            try:
                pcm = await asyncio.to_thread(self._utterance_enhancer, pcm, self._sample_rate)
            except Exception:
                pcm = ev.pcm16
            if self._stale(gen):
                return
        ctx = ""
        if self._asr is not None and pcm:
            ctx = self._active_rolling_context()
            try:
                transcript = await self._transcribe(pcm, context=ctx)
            except WebSocketDisconnect:
                self._closed = True
                raise
            except Exception as exc:
                if not self._stale(gen):
                    err = {
                        "type": "transcript.error",
                        "detail": f"ASR backend failed ({type(exc).__name__})",
                        "bytes": len(ev.pcm16),
                        "utterance_id": ev.utterance_id,
                    }
                    await self._safe_send(err)
                return
        if self._stale(gen):
            return
        txt, sup = self._filter_transcript(
            transcript,
            rolling_ctx=ctx,
            voiced_ms=ev.voiced_ms,
            check_suppress=(ev.chunk_index == 0 and not ev.truncated),
            active=active,
        )
        if txt:
            self._record_rolling_context(txt)
        stop = (
            False
            if sup
            else (is_immediate_stop_phrase(txt) if ev.truncated else is_stop_phrase(txt))
        )
        final_msg = {
            "type": "transcript.final",
            "text": txt,
            "is_stop": stop,
            "suppressed": sup,
            "bytes": len(ev.pcm16),
            "voiced_ms": ev.voiced_ms,
            "reason": ev.reason or "silence",
            "chunk_index": ev.chunk_index,
            "chunk_truncated": bool(ev.truncated),
            "utterance_id": ev.utterance_id,
            "audio_incomplete": bool(getattr(ev, "damaged", False)),
        }
        await self._safe_send(final_msg)

    async def close(self) -> None:
        """Cancel and await all background transcription tasks cleanly on socket teardown."""
        self._closed = True
        self._pending_partial, self._pending_finals = None, 0
        self._clear_ctx()
        while not self._final_queue.empty():
            with contextlib.suppress(asyncio.QueueEmpty):
                self._final_queue.get_nowait()
        all_t = (self._partial_task, self._final_worker, *list(self._retired_tasks))
        tasks = [t for t in all_t if t is not None and not t.done()]
        self._partial_task = self._active_partial_key = self._final_worker = None
        for task in tasks:
            task.cancel()
        if tasks:
            with contextlib.suppress(BaseException):
                await asyncio.gather(*tasks, return_exceptions=True)
        self._retired_tasks.clear()
