"""Non-blocking streaming audio transcription coordinator for WebSocket sessions.

Decouples incoming PCM/control ingestion from ASR inference latency:
- `speech_start` and `barge_in` events are emitted immediately without waiting for ASR.
- `utterance_partial` events run asynchronously in latest-only coalesced mode so slow
  or backlogged partial transcriptions never stall audio reception, and stale partials
  for already-finalized or reset utterances are discarded.
- `utterance_end` events run in strict FIFO order on a background worker so finalized
  chunks preserve ordering while keeping WebSocket ingestion responsive.
"""

from __future__ import annotations

import asyncio
import contextlib
import re
from collections import deque
from collections.abc import Awaitable, Callable
from time import monotonic as _monotonic
from typing import Any, Literal

from fastapi import WebSocketDisconnect

from .asr import ASRBackend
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
_ROLLING_CONTEXT_MAX_UTTS = 2
_ROLLING_CONTEXT_MAX_CHARS = 120
_ROLLING_CONTEXT_TTL_S = 60.0
_ROLLING_CONTEXT_WS_RE = re.compile(r"[\x00-\x1f\x7f\s]+")


def _clean_rolling_context_text(text: str) -> str:
    return _ROLLING_CONTEXT_WS_RE.sub(" ", text or "").strip()


class AudioStreamSession:
    """Coordinates non-blocking partial and FIFO final ASR emissions for one audio WebSocket."""

    def __init__(
        self,
        *,
        send_json: SendJsonFn,
        asr: ASRBackend | None,
        sample_rate: int,
        prompt_hints: tuple[str, ...] = (),
        utterance_enhancer: UtteranceEnhancerFn | None = None,
    ) -> None:
        self._send_json = send_json
        self._asr = asr
        self._sample_rate = max(8000, int(sample_rate))
        self._prompt_hints: tuple[str, ...] = tuple(prompt_hints)
        self._utterance_enhancer: UtteranceEnhancerFn | None = utterance_enhancer
        self._generation: int = 0
        self._closed: bool = False
        self._partial_task: asyncio.Task[None] | None = None
        self._active_partial_key: tuple[int, int] | None = None
        self._pending_partial: tuple[AudioEvent, int] | None = None
        self._finalized_chunks: set[tuple[int, int]] = set()
        self._max_completed_utterance_id: int = 0
        self._final_queue: asyncio.Queue[_FinalQueueItem] = asyncio.Queue()
        self._pending_finals: int = 0
        self._final_worker: asyncio.Task[None] | None = None
        self._retired_tasks: set[asyncio.Task[None]] = set()
        self._rolling_context_chunks: deque[str] = deque(maxlen=_ROLLING_CONTEXT_MAX_UTTS)
        self._rolling_context_updated_at: float = 0.0

    def _clear_rolling_context(self) -> None:
        self._rolling_context_chunks.clear()
        self._rolling_context_updated_at = 0.0

    def _active_rolling_context(self) -> str:
        if not getattr(self._asr, "supports_rolling_context", False):
            return ""
        if not self._rolling_context_chunks:
            return ""
        if (_monotonic() - self._rolling_context_updated_at) > _ROLLING_CONTEXT_TTL_S:
            self._clear_rolling_context()
            return ""
        joined = " ".join(self._rolling_context_chunks)
        if len(joined) > _ROLLING_CONTEXT_MAX_CHARS:
            tail = joined[-_ROLLING_CONTEXT_MAX_CHARS:]
            lead_char = joined[-_ROLLING_CONTEXT_MAX_CHARS - 1]
            if lead_char.isascii() and lead_char.isalnum():
                sep = tail.find(" ")
                if 0 < sep < len(tail) - 1:
                    tail = tail[sep + 1 :]
            joined = tail.lstrip()
        return joined

    def _record_rolling_context(self, text: str) -> None:
        if not getattr(self._asr, "supports_rolling_context", False):
            return
        clean = _clean_rolling_context_text(text)
        if not clean or is_stop_phrase(clean):
            return
        now = _monotonic()
        if (
            self._rolling_context_chunks
            and (now - self._rolling_context_updated_at) > _ROLLING_CONTEXT_TTL_S
        ):
            self._rolling_context_chunks.clear()
        if len(clean) > _ROLLING_CONTEXT_MAX_CHARS:
            clean = clean[-_ROLLING_CONTEXT_MAX_CHARS:].lstrip()
        if self._rolling_context_chunks and self._rolling_context_chunks[-1] == clean:
            self._rolling_context_updated_at = now
            return
        self._rolling_context_chunks.append(clean)
        self._rolling_context_updated_at = now

    async def _transcribe(self, pcm16: bytes, *, context: str = "") -> str:
        asr = self._asr
        assert asr is not None
        if context and getattr(asr, "supports_rolling_context", False):
            asr_any: Any = asr
            return str(
                await asr_any.transcribe(pcm16, sample_rate=self._sample_rate, context=context)
            )
        return await asr.transcribe(pcm16, sample_rate=self._sample_rate)

    def _is_finalized(self, utterance_id: int, chunk_index: int) -> bool:
        return (utterance_id, chunk_index) in self._finalized_chunks or (
            self._max_completed_utterance_id > 0
            and utterance_id <= self._max_completed_utterance_id
        )

    def _start_partial_task(self, ev: AudioEvent, gen: int) -> None:
        self._active_partial_key = (ev.utterance_id, ev.chunk_index)
        self._partial_task = asyncio.create_task(self._run_partial(ev, gen))

    def _maybe_start_pending_partial(self) -> None:
        if (
            self._closed
            or self._asr is None
            or self._pending_finals > 0
            or (self._partial_task is not None and not self._partial_task.done())
        ):
            return
        pending = self._pending_partial
        self._pending_partial = None
        if pending is None:
            return
        next_ev, next_gen = pending
        if (
            next_gen != self._generation
            or not next_ev.pcm16
            or self._is_finalized(next_ev.utterance_id, next_ev.chunk_index)
        ):
            return
        self._start_partial_task(next_ev, next_gen)

    def _retire_partial_task(self) -> None:
        task = self._partial_task
        self._partial_task = None
        self._active_partial_key = None
        if task is None or task.done():
            return
        self._retired_tasks.add(task)
        task.add_done_callback(self._retired_tasks.discard)
        task.cancel()

    def _ensure_final_worker(self) -> None:
        if self._final_worker is None or self._final_worker.done():
            self._final_worker = asyncio.create_task(self._final_worker_loop())

    def set_utterance_enhancer(self, enhancer: UtteranceEnhancerFn | None) -> None:
        """Update the optional off-loop utterance enhancer (e.g. offline GTCRN) on config changes."""
        self._utterance_enhancer = enhancer

    def on_reset(self) -> None:
        """Invalidate in-flight and queued partials and finals when the audio pipeline resets."""
        self._generation += 1
        self._pending_partial = None
        self._clear_rolling_context()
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
        if (
            self._pending_finals == 0
            and self._final_queue.empty()
            and (self._final_worker is None or self._final_worker.done())
        ):
            try:
                await self._send_json({"type": "audio.flushed"})
            except (WebSocketDisconnect, RuntimeError):
                self._closed = True
            return
        self._ensure_final_worker()
        self._final_queue.put_nowait(("flush_ack", self._generation))
        for _ in range(3):
            if self._final_queue.empty():
                break
            await asyncio.sleep(0)

    async def emit(self, ev: AudioEvent, *, active: bool) -> None:
        if self._closed:
            return
        if ev.kind in {"speech_start", "barge_in"}:
            await self._send_json(
                {
                    "type": ev.kind,
                    "rms": round(ev.rms, 5),
                    "vad_prob": round(ev.vad_prob, 3),
                    "snr_ratio": round(ev.snr_ratio, 2),
                    "utterance_id": ev.utterance_id,
                }
            )
            return

        if ev.kind == "utterance_partial":
            if (
                self._asr is None
                or not ev.pcm16
                or self._is_finalized(ev.utterance_id, ev.chunk_index)
            ):
                return
            gen = self._generation
            if self._pending_finals > 0 or (
                self._partial_task is not None and not self._partial_task.done()
            ):
                # Final priority + latest-only coalescing: hold only the newest pending window.
                self._pending_partial = (ev, gen)
                return
            self._start_partial_task(ev, gen)
            # Brief event-loop ticks let zero-latency in-memory mocks resolve deterministically
            # in synthetic bursts while returning immediately for real HTTP or threaded ONNX I/O.
            for _ in range(3):
                if self._partial_task is None or self._partial_task.done():
                    break
                await asyncio.sleep(0)
            return

        if ev.kind == "utterance_end":
            key = (ev.utterance_id, ev.chunk_index)
            self._finalized_chunks.add(key)
            if not ev.truncated:
                self._max_completed_utterance_id = max(
                    self._max_completed_utterance_id, ev.utterance_id
                )
            if len(self._finalized_chunks) > 256:
                cutoff = ev.utterance_id - 128
                self._finalized_chunks = {k for k in self._finalized_chunks if k[0] >= cutoff}
            if self._pending_partial is not None:
                pend_ev, _ = self._pending_partial
                pend_key = (pend_ev.utterance_id, pend_ev.chunk_index)
                if pend_key <= key or self._is_finalized(*pend_key):
                    self._pending_partial = None
            active_key = self._active_partial_key
            if active_key is not None and (active_key <= key or self._is_finalized(*active_key)):
                self._retire_partial_task()
            self._pending_finals += 1
            self._ensure_final_worker()
            self._final_queue.put_nowait((ev, active, self._generation))
            for _ in range(3):
                if self._final_queue.empty():
                    break
                await asyncio.sleep(0)

    async def _run_partial(self, ev: AudioEvent, gen: int) -> None:
        current_ev: AudioEvent | None = ev
        current_gen = gen
        try:
            while current_ev is not None and not self._closed:
                key = (current_ev.utterance_id, current_ev.chunk_index)
                self._active_partial_key = key
                try:
                    if (
                        self._asr is not None
                        and current_gen == self._generation
                        and not self._is_finalized(*key)
                    ):
                        rolling_ctx = self._active_rolling_context()
                        try:
                            partial_text = await self._transcribe(
                                current_ev.pcm16, context=rolling_ctx
                            )
                        except Exception:
                            # Interim partial errors degrade silently without disrupting finals
                            # or blocking subsequent pending partials from draining.
                            partial_text = ""
                        if not getattr(self._asr, "supports_rolling_context", False):
                            self._clear_rolling_context()
                            rolling_ctx = ""
                        if partial_text and is_asr_hallucination(
                            partial_text,
                            prompt_hints=self._prompt_hints,
                            rolling_context=rolling_ctx,
                            voiced_ms=current_ev.voiced_ms,
                        ):
                            partial_text = ""
                        if (
                            partial_text
                            and not self._closed
                            and current_gen == self._generation
                            and not self._is_finalized(*key)
                        ):
                            payload = {
                                "type": "transcript.partial",
                                "text": partial_text,
                                "is_stop": is_immediate_stop_phrase(partial_text),
                                "bytes": len(current_ev.pcm16),
                                "voiced_ms": current_ev.voiced_ms,
                                "chunk_index": current_ev.chunk_index,
                                "utterance_id": current_ev.utterance_id,
                                "audio_incomplete": bool(getattr(current_ev, "damaged", False)),
                            }
                            try:
                                await self._send_json(payload)
                            except (WebSocketDisconnect, RuntimeError):
                                self._closed = True
                                return
                finally:
                    if self._active_partial_key == key:
                        self._active_partial_key = None

                if self._pending_finals > 0 or self._closed:
                    return
                pending = self._pending_partial
                self._pending_partial = None
                if pending is None:
                    return
                next_ev, next_gen = pending
                next_key = (next_ev.utterance_id, next_ev.chunk_index)
                if next_gen != self._generation or self._is_finalized(*next_key):
                    return
                current_ev = next_ev
                current_gen = next_gen
        finally:
            if self._partial_task is asyncio.current_task():
                self._partial_task = None

    async def _final_worker_loop(self) -> None:
        while not self._closed:
            item = await self._final_queue.get()
            if item is None:
                return
            if len(item) == 2:
                _, ack_gen = item
                if not self._closed and ack_gen == self._generation:
                    try:
                        await self._send_json({"type": "audio.flushed"})
                    except (WebSocketDisconnect, RuntimeError):
                        self._closed = True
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
        if self._closed or gen != self._generation:
            return
        transcript = ""
        pcm_for_asr = ev.pcm16
        enhancer = self._utterance_enhancer
        if enhancer is not None and pcm_for_asr:
            try:
                pcm_for_asr = await asyncio.to_thread(enhancer, pcm_for_asr, self._sample_rate)
            except Exception:
                pcm_for_asr = ev.pcm16
            if self._closed or gen != self._generation:
                return
        rolling_ctx = ""
        if self._asr is not None and pcm_for_asr:
            rolling_ctx = self._active_rolling_context()
            try:
                transcript = await self._transcribe(pcm_for_asr, context=rolling_ctx)
            except WebSocketDisconnect:
                self._closed = True
                raise
            except Exception as exc:
                if self._closed or gen != self._generation:
                    return
                try:
                    await self._send_json(
                        {
                            "type": "transcript.error",
                            "detail": f"ASR backend failed ({type(exc).__name__})",
                            "bytes": len(ev.pcm16),
                            "utterance_id": ev.utterance_id,
                        }
                    )
                except (WebSocketDisconnect, RuntimeError):
                    self._closed = True
                return
        if self._closed or gen != self._generation:
            return
        if not getattr(self._asr, "supports_rolling_context", False):
            self._clear_rolling_context()
            rolling_ctx = ""
        hallucinated = bool(
            transcript
            and is_asr_hallucination(
                transcript,
                prompt_hints=self._prompt_hints,
                rolling_context=rolling_ctx,
                voiced_ms=ev.voiced_ms,
            )
        )
        suppressed = bool(
            hallucinated
            or (
                transcript
                and ev.chunk_index == 0
                and not ev.truncated
                and should_suppress_transcript(
                    transcript,
                    active=active,
                    prompt_hints=self._prompt_hints,
                    rolling_context=rolling_ctx,
                    voiced_ms=ev.voiced_ms,
                )
            )
        )
        if suppressed:
            transcript = ""
        elif transcript:
            self._record_rolling_context(transcript)
        try:
            await self._send_json(
                {
                    "type": "transcript.final",
                    "text": transcript,
                    "is_stop": (
                        False
                        if suppressed
                        else (
                            is_immediate_stop_phrase(transcript)
                            if ev.truncated
                            else is_stop_phrase(transcript)
                        )
                    ),
                    "suppressed": suppressed,
                    "bytes": len(ev.pcm16),
                    "voiced_ms": ev.voiced_ms,
                    "reason": ev.reason or "silence",
                    "chunk_index": ev.chunk_index,
                    "chunk_truncated": bool(ev.truncated),
                    "utterance_id": ev.utterance_id,
                    "audio_incomplete": bool(getattr(ev, "damaged", False)),
                }
            )
        except (WebSocketDisconnect, RuntimeError):
            self._closed = True

    async def close(self) -> None:
        """Cancel and await all background transcription tasks cleanly on socket teardown."""
        self._closed = True
        self._pending_partial = None
        self._pending_finals = 0
        self._clear_rolling_context()
        while True:
            try:
                self._final_queue.get_nowait()
            except asyncio.QueueEmpty:
                break
        tasks: list[asyncio.Task[None]] = []
        if self._partial_task is not None and not self._partial_task.done():
            tasks.append(self._partial_task)
        self._partial_task = None
        self._active_partial_key = None
        if self._final_worker is not None and not self._final_worker.done():
            tasks.append(self._final_worker)
        self._final_worker = None
        tasks.extend(t for t in list(self._retired_tasks) if not t.done())
        for task in tasks:
            task.cancel()
        if tasks:
            with contextlib.suppress(BaseException):
                await asyncio.gather(*tasks, return_exceptions=True)
        self._retired_tasks.clear()
