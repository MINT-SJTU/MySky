"""Abstract vision-action planner contract."""

from __future__ import annotations

import weakref
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Any

from ..protocol import DesktopAction, FrameRecord, NormCoord

_PLANNER_ERROR_DIAGNOSTICS: weakref.WeakKeyDictionary[
    PlannerError, tuple[str | None, str | None]
] = weakref.WeakKeyDictionary()


class PlannerError(RuntimeError):
    """Raised when the backing model fails or returns an invalid action.

    `str(err)` remains wire-safe and redacted (forwarded to HTTP/WebSocket clients and HUD).
    Optional `parse_detail` and `raw_text_snippet` properties are strictly in-process
    diagnostics stored off-instance so `vars(err)`, `jsonable_encoder(err)`, and
    `pickle.dumps(err)` never serialize raw model output or `<think>` text.
    """

    def __init__(
        self,
        *args: object,
        parse_detail: str | None = None,
        raw_text_snippet: str | None = None,
    ) -> None:
        super().__init__(*args)
        if parse_detail is not None or raw_text_snippet is not None:
            _PLANNER_ERROR_DIAGNOSTICS[self] = (
                parse_detail,
                raw_text_snippet[:120] if raw_text_snippet is not None else None,
            )

    @property
    def parse_detail(self) -> str | None:
        entry = _PLANNER_ERROR_DIAGNOSTICS.get(self)
        return entry[0] if entry is not None else None

    @property
    def raw_text_snippet(self) -> str | None:
        entry = _PLANNER_ERROR_DIAGNOSTICS.get(self)
        return entry[1] if entry is not None else None


@dataclass(frozen=True)
class TurnContext:
    session_id: str
    revision: int
    step: int
    goal: str
    frame: FrameRecord
    history: tuple[dict[str, Any], ...] = ()
    extra_instructions: str = ""
    utterance_id: str = ""
    platform_os: str = ""
    steering_text: str = ""
    passive_frame: bool = False
    last_pointer_coord: NormCoord | None = None
    suppress_unchanged_warning: bool = False
    streaming_partial: bool = False


@dataclass(frozen=True)
class PlannerResult:
    action: DesktopAction
    latency_ms: float
    model: str
    raw_text: str = ""


class VisionPlanner(ABC):
    """Extension point for plugging any vision-action or multimodal model into MySky.

    Subclasses only need to implement `plan()`. Stateful planners (e.g. session caches
    or persistent connections) may also override `on_revision_reset()`, `on_session_close()`,
    and `close()`.
    """

    model_name: str = "unknown"

    @abstractmethod
    async def plan(self, ctx: TurnContext) -> PlannerResult:
        """Propose a single canonical `DesktopAction` for the given screen turn."""
        raise NotImplementedError

    def supports_persistent_stream(self) -> bool:
        """Return True when this planner maintains persistent per-session streams."""
        return False

    async def push_video_frame(self, session_id: str, frame: FrameRecord) -> bool:
        """Feed a live desktop frame into a persistent multimodal session ring buffer."""
        return False

    async def cancel_inflight(self, session_id: str) -> None:
        """Best-effort cancellation of any in-flight generation for `session_id`."""
        return None

    def on_revision_reset(self, session_id: str, revision: int) -> None:
        """Hook invoked when a session starts a new goal or cancels an active one."""
        return None

    def on_session_close(self, session_id: str) -> None:
        """Hook invoked when a gateway WebSocket session disconnects."""
        return None

    async def close(self) -> None:
        """Release HTTP clients or background resources during gateway shutdown."""
        return None
