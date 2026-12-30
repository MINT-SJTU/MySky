"""FastAPI + WebSocket gateway (`mysky.v1`) decoupled from desktop execution."""

from __future__ import annotations

import asyncio
import base64
import contextlib
import hmac
import json
import logging
import math
import re
import secrets
import time
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from typing import Any

from fastapi import FastAPI, Header, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel, Field, field_validator

from .. import __version__
from ..config import AppSettings
from ..duplex import RealtimeDuplexPlanner, VllmDuplexPlanner
from ..duplex.v32_stream import PendingConfirmView, V32TurnContext, v32_control
from ..protocol import (
    MOUSE_BUTTONS,
    PROTOCOL_VERSION,
    READ_ONLY_ACTIONS,
    SPECULATIVE_PARTIAL_ALLOWED_KINDS,
    WIRE_REJECTION_CODES,
    ActionKind,
    ActionProposal,
    DesktopAction,
    FrameRecord,
    HeldPointer,
    NormCoord,
    ProtocolError,
    format_platform_os_label,
    now_ms,
    parse_strict_int,
    parse_wire_ax_tree,
)
from ..providers import (
    OpenAICompatPlanner,
    PlannerError,
    PlannerResult,
    ScriptedPlanner,
    TurnContext,
    VisionPlanner,
)
from ..safety import destructive_action_reason
from ..skydive_dsl import last_mutating_action_unchanged
from ..visual import FrameVisual


class StatelessPlanRequest(BaseModel):
    goal: str = Field(min_length=1, max_length=2000)
    image_b64: str = Field(min_length=8)
    width: int = Field(default=1280, ge=1)
    height: int = Field(default=720, ge=1)
    window_title: str = ""
    platform_os: str = ""
    ax_tree: str = Field(default="", max_length=65536)
    step: int = Field(default=1, ge=1)
    history: list[dict[str, Any]] = Field(default_factory=list)

    @field_validator("ax_tree")
    @classmethod
    def _validate_ax_tree_utf8(cls, value: str) -> str:
        if "\x00" in value:
            raise ValueError("ax_tree must not contain NUL bytes")
        try:
            value.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError("ax_tree contains invalid UTF-8 surrogate") from exc
        return value


_LOGGER = logging.getLogger(__name__)
_MAX_SESSION_GOAL_CHARS = 2000
_ORIGINAL_GOAL_HEAD_CHARS = 240
_VALID_FRAME_TRIGGERS: frozenset[str] = frozenset({"active", "passive", "stream"})
_NON_MUTATING_RECEIPT_KINDS: frozenset[str] = frozenset({"wait", "annotate", "noop", "done", "ask"})
_MAX_PROPOSAL_FRAMES = 32
_MAX_V32_PENDING_SPEECH = 16
_V32_PENDING_SPEECH_TIMEOUT_S = 20.0


def _sanitize_json_utf8(obj: Any) -> Any:
    """Ensure validation error payloads never crash JSONResponse with lone surrogates or non-finite floats."""
    if isinstance(obj, str):
        return obj.encode("utf-8", errors="replace").decode("utf-8")
    if isinstance(obj, dict):
        return {str(_sanitize_json_utf8(k)): _sanitize_json_utf8(v) for k, v in obj.items()}
    if isinstance(obj, list | tuple):
        return [_sanitize_json_utf8(item) for item in obj]
    if isinstance(obj, bytes):
        return obj.decode("utf-8", errors="replace")
    if isinstance(obj, float):
        return obj if math.isfinite(obj) else str(obj)
    if isinstance(obj, int | bool) or obj is None:
        return obj
    return _sanitize_json_utf8(str(obj))


@dataclass(frozen=True)
class _ProposalFrameRef:
    visual: FrameVisual
    frame_seq: int = 0
    captured_ms: int = 0


@dataclass(frozen=True)
class _EffectCheck:
    history_idx: int
    before: FrameVisual
    proposal_frame_seq: int = 0
    proposal_captured_ms: int = 0
    action_seq: int | None = None


@dataclass
class SessionState:
    session_id: str
    goal: str = ""
    revision: int = 0
    step: int = 0
    latest_frame: FrameRecord | None = None
    latest_stream_frame: FrameRecord | None = None
    frame_rx_seq: int = 0
    latest_frame_rx_seq: int = 0
    latest_stream_frame_rx_seq: int = 0
    latest_action_seq: int = 0
    history: list[dict[str, Any]] = field(default_factory=list)
    steer_history_floor: int = 0
    pending_effect_check: _EffectCheck | None = None
    last_unchanged_effect: _EffectCheck | None = None
    proposal_frames: dict[str, _ProposalFrameRef] = field(default_factory=dict)
    streaming_enabled: bool = False
    streaming_init: bool = False
    platform_os: str = ""
    barge_in_paused: bool = False
    pending_steering: str = ""
    v32_pending_confirm: PendingConfirmView | None = None
    v32_confirm_seq: int = 0
    v32_pending_speech: list[str] = field(default_factory=list)
    v32_judged_speech: int = 0
    v32_pending_speech_since: float = 0.0
    v32_open_live_utterances: dict[str, str] = field(default_factory=dict)
    active_plan_task: asyncio.Task[None] | None = None
    active_plan_is_passive: bool = False
    plan_seq: int = 0
    partial_utterance_id: str = ""
    partial_utterance_history: list[dict[str, Any]] = field(default_factory=list)
    active_partial_task: asyncio.Task[None] | None = None
    partial_plan_seq: int = 0
    speculative_proposal_utts: dict[str, str] = field(default_factory=dict)
    dirty_passive_frame: bool = False
    last_stream_frame_mono: float = 0.0
    last_pointer_coord: NormCoord | None = None
    held_pointer: HeldPointer | None = None
    ws_send_lock: asyncio.Lock = field(default_factory=asyncio.Lock)


@dataclass
class GatewayAppState:
    settings: AppSettings
    planner: VisionPlanner


def _build_default_planner(settings: AppSettings) -> VisionPlanner:
    if settings.model.provider == "mock":
        return ScriptedPlanner()
    if settings.model.provider == "duplex":
        if settings.duplex.profile == "vllm_mysky":
            return VllmDuplexPlanner(settings.duplex)
        return RealtimeDuplexPlanner(settings.duplex)
    return OpenAICompatPlanner(settings.model)


def _check_bearer(expected_token: str, auth_header: str | None) -> bool:
    if not expected_token:
        return True
    if not auth_header or not auth_header.startswith("Bearer "):
        return False
    supplied = auth_header[len("Bearer ") :].strip()
    return hmac.compare_digest(supplied, expected_token)


def _opt_strict_int(
    msg: dict[str, Any], key: str, default: int, *, min_value: int | None = None
) -> int:
    val = parse_strict_int(msg[key], key) if key in msg else default
    if min_value is not None and val < min_value:
        raise ProtocolError(f"Wire field '{key}' must be >= {min_value}, got {val}")
    return val


_VALID_ACTION_KINDS: frozenset[str] = frozenset(kind.value for kind in ActionKind)
_DISPATCH_EXIT_RC_RE = re.compile(r"^-?\d{1,6}$")
_DISPATCH_EXC_NAME_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]{0,63}$")

_SAFE_RECEIPT_DETAIL_RE = re.compile(
    r"^(?:"
    r"(?:x11|macos|win32) (?:click|double_click|right_click|move) \(-?\d+, -?\d+\)"
    r"|(?:x11|macos|win32) drag \(-?\d+,-?\d+\)->\(-?\d+,-?\d+\)"
    r"|(?:x11|macos|win32) drag_start (?:left|right|middle) \(-?\d+,-?\d+\)(?:->\(-?\d+,-?\d+\))?"
    r"|(?:x11|macos|win32) drag_move (?:left|right|middle) \(-?\d+,-?\d+\)"
    r"|(?:x11|macos|win32) release (?:(?:left|right|middle) \(-?\d+,-?\d+\)|noop)"
    r"|(?:x11|macos|win32) scroll dx=-?\d+ dy=-?\d+"
    r"|(?:x11|macos|win32) (?:type|paste|replace) \d+ chars"
    r"|(?:x11|macos|win32) hotkey [A-Za-z0-9_+.-]{1,48}"
    r"|moved to \(-?\d+, -?\d+\)"
    r"|(?:click|double_click|right_click) (?:hit '[A-Za-z0-9 _-]{1,32}' )?"
    r"at \(-?\d+, -?\d+\)(?: \(no button hit\))?"
    r"|dragged \(-?\d+, -?\d+\) -> \(-?\d+, -?\d+\)"
    r"|drag_start (?:left|right|middle) \(-?\d+, -?\d+\)(?: -> \(-?\d+, -?\d+\))?"
    r"|drag_move (?:left|right|middle) \(-?\d+, -?\d+\)"
    r"|released (?:left|right|middle) at \(-?\d+, -?\d+\)"
    r"|release noop"
    r"|scrolled dx=-?\d+ dy=-?\d+"
    r"|(?:typed|replaced with) \d+ chars"
    r"|hotkey [A-Za-z0-9_+.-]{1,48}"
    r"|waited \d+ms"
    r"|aborted before input"
    r"|app_not_found:try_canonical_name_or_https_url"
    r"|done|ask|noop|annotate|ok|blocked|failed"
    r")$"
)


_SAFE_TYPE_TEXT_DETAIL_RE = re.compile(
    r"^(?:"
    r"(?:x11|macos|win32) (?:type|paste|replace) \d+ chars"
    r"|(?:typed|replaced with) \d+ chars"
    r"|aborted before input"
    r"|ok|blocked|failed"
    r")$"
)


def _is_valid_dispatch_error_detail(detail: str) -> bool:
    if detail.startswith("dispatch_timeout:"):
        return detail[len("dispatch_timeout:") :] in _VALID_ACTION_KINDS
    if detail.startswith("dispatch_exit_error:"):
        parts = detail.split(":")
        if len(parts) != 3 or not parts[2].startswith("rc="):
            return False
        return parts[1] in _VALID_ACTION_KINDS and bool(
            _DISPATCH_EXIT_RC_RE.fullmatch(parts[2][3:])
        )
    if detail.startswith("dispatch_error:"):
        parts = detail.split(":")
        if len(parts) != 3:
            return False
        return parts[1] in _VALID_ACTION_KINDS and bool(_DISPATCH_EXC_NAME_RE.fullmatch(parts[2]))
    return False


def _sanitize_receipt_detail(raw: Any, *, ok: bool, blocked: bool, action_kind: str = "") -> str:
    """Keep only bounded, allowlisted receipt details in session history (never raw argv/stderr)."""
    detail = str(raw or "").strip()[:160]
    pattern = _SAFE_TYPE_TEXT_DETAIL_RE if action_kind == "type_text" else _SAFE_RECEIPT_DETAIL_RE
    if detail and (
        detail in WIRE_REJECTION_CODES
        or _is_valid_dispatch_error_detail(detail)
        or pattern.fullmatch(detail)
    ):
        return detail
    if ok:
        return "ok"
    return "blocked" if blocked else "failed"


def _reset_session(
    session: SessionState,
    *,
    revision: int,
    goal: str,
    planner: VisionPlanner,
) -> None:
    session.revision = revision
    session.goal = goal
    session.step = 0
    session.latest_frame = None
    session.latest_stream_frame = None
    session.frame_rx_seq = 0
    session.latest_frame_rx_seq = 0
    session.latest_stream_frame_rx_seq = 0
    session.latest_action_seq = 0
    session.history.clear()
    session.steer_history_floor = 0
    session.pending_effect_check = None
    session.last_unchanged_effect = None
    session.proposal_frames.clear()
    session.streaming_enabled = False
    session.streaming_init = False
    session.barge_in_paused = False
    session.pending_steering = ""
    session.v32_pending_confirm = None
    session.v32_confirm_seq = 0
    session.v32_pending_speech.clear()
    session.v32_judged_speech = 0
    session.v32_pending_speech_since = 0.0
    session.v32_open_live_utterances.clear()
    session.partial_utterance_id = ""
    session.partial_utterance_history.clear()
    session.speculative_proposal_utts.clear()
    session.dirty_passive_frame = False
    session.last_stream_frame_mono = 0.0
    session.last_pointer_coord = None
    session.held_pointer = None
    planner.on_revision_reset(session.session_id, session.revision)


def _merge_steered_goal(
    current_goal: str, steer_text: str, *, max_chars: int = _MAX_SESSION_GOAL_CHARS
) -> str:
    """Merge live steering into `session.goal` while guaranteeing the latest steer stays intact."""
    base = current_goal.strip()
    steer = steer_text.strip()
    if not base:
        return steer[-max_chars:]
    sep = " | "
    merged = f"{base}{sep}{steer}"
    if len(merged) <= max_chars:
        return merged
    if len(steer) >= max_chars:
        return steer[-max_chars:]
    ellipsis = " | ... | "
    parts = [p.strip() for p in base.split(sep) if p.strip() and p.strip() != "..."]
    raw_head = parts[0] if parts else base
    max_head = max_chars - len(ellipsis) - len(steer)
    if max_head <= 0:
        return steer
    head_cap = min(
        len(raw_head), max_head, _ORIGINAL_GOAL_HEAD_CHARS if len(parts) > 1 else max_head
    )
    head = raw_head[:head_cap].rstrip()
    tail: list[str] = [steer]
    used = len(head) + len(ellipsis) + len(steer)
    for item in reversed(parts[1:]):
        needed = len(sep) + len(item)
        if used + needed > max_chars:
            break
        tail.append(item)
        used += needed
    tail.reverse()
    return f"{head}{ellipsis}{sep.join(tail)}"


def _record_platform_os(session: SessionState, msg: dict[str, Any]) -> None:
    raw = msg.get("platform_os")
    if isinstance(raw, str):
        cleaned = raw.strip()[:32]
        if cleaned:
            session.platform_os = cleaned


async def _send_ws_json(ws: WebSocket, session: SessionState, payload: dict[str, Any]) -> None:
    async with session.ws_send_lock:
        await ws.send_json(payload)


def _is_plan_current(session: SessionState, *, plan_seq: int, revision: int) -> bool:
    return (
        session.plan_seq == plan_seq
        and session.revision == revision
        and not session.barge_in_paused
    )


def _remember_proposal_frame(session: SessionState, action_id: str, frame: FrameRecord) -> None:
    if not action_id:
        return
    session.proposal_frames.pop(action_id, None)
    session.proposal_frames[action_id] = _ProposalFrameRef(
        visual=FrameVisual.from_frame(frame),
        frame_seq=frame.frame_seq,
        captured_ms=frame.captured_ms,
    )
    while len(session.proposal_frames) > _MAX_PROPOSAL_FRAMES:
        session.proposal_frames.pop(next(iter(session.proposal_frames)))


def _remember_speculative_proposal_utt(
    session: SessionState, action_id: str, utterance_id: str
) -> None:
    if not action_id or not utterance_id:
        return
    session.speculative_proposal_utts.pop(action_id, None)
    session.speculative_proposal_utts[action_id] = utterance_id
    while len(session.speculative_proposal_utts) > _MAX_PROPOSAL_FRAMES:
        session.speculative_proposal_utts.pop(next(iter(session.speculative_proposal_utts)))


def _clear_partial_utterance_state(session: SessionState, *, finalized_uid: str = "") -> None:
    session.partial_utterance_id = ""
    session.partial_utterance_history.clear()
    session.speculative_proposal_utts.clear()
    if finalized_uid:
        session.v32_open_live_utterances.pop(finalized_uid, None)
    else:
        session.v32_open_live_utterances.clear()


def _should_suppress_unchanged_warning(session: SessionState) -> bool:
    start = max(session.steer_history_floor, max(0, len(session.history) - 8))
    return not last_mutating_action_unchanged(session.history[start:])


async def _cancel_active_plan(session: SessionState, planner: VisionPlanner) -> None:
    session.plan_seq += 1
    task = session.active_plan_task
    session.active_plan_task = None
    session.active_plan_is_passive = False
    session.dirty_passive_frame = False
    if task is None:
        return
    if not task.done():
        with contextlib.suppress(Exception):
            await planner.cancel_inflight(session.session_id)
    if not task.done():
        task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


async def _cancel_active_partial(session: SessionState) -> None:
    session.partial_plan_seq += 1
    task = session.active_partial_task
    session.active_partial_task = None
    if task is None:
        return
    if not task.done():
        task.cancel()
    with contextlib.suppress(asyncio.CancelledError):
        await task


def _is_silent_gate_result(res: PlannerResult) -> bool:
    return (
        res.action.kind is ActionKind.NOOP
        and (res.action.reason or "").strip().lower() == "duplex_silent_gate"
    )


def _expire_v32_pending_confirm(session: SessionState, *, ts_ms: int | None = None) -> None:
    card = session.v32_pending_confirm
    if card is not None and card.expires_at_ms > 0:
        now = now_ms() if ts_ms is None else ts_ms
        if now >= card.expires_at_ms:
            session.v32_pending_confirm = None


def _is_v32_confirm_stale(
    session: SessionState, action: DesktopAction, ctx: TurnContext, *, ts_ms: int | None = None
) -> bool:
    planned = ctx.pending_confirmation if isinstance(ctx, V32TurnContext) else None
    if (
        planned is None
        or v32_control(action) is not None
        or action.kind in READ_ONLY_ACTIONS
        or (action.kind is ActionKind.MOVE and session.held_pointer is None)
    ):
        return False
    _expire_v32_pending_confirm(session, ts_ms=ts_ms)
    cur = session.v32_pending_confirm
    return cur is None or cur.card_id != planned.card_id


def _drop_v32_speech(
    session: SessionState, count: int | None = None, *, start: int = 0
) -> list[str]:
    if count is None:
        dropped = list(session.v32_pending_speech)
        session.v32_pending_speech.clear()
        session.v32_judged_speech = 0
        session.v32_pending_speech_since = 0.0
        return dropped
    if count <= 0:
        return []
    end = start + count
    dropped = session.v32_pending_speech[start:end]
    del session.v32_pending_speech[start:end]
    if start < session.v32_judged_speech:
        session.v32_judged_speech -= max(0, min(end, session.v32_judged_speech) - start)
    if not session.v32_pending_speech:
        session.v32_pending_speech_since = 0.0
    elif session.v32_pending_speech_since == 0.0:
        session.v32_pending_speech_since = time.monotonic()
    return dropped


def _expire_v32_pending_speech(session: SessionState) -> None:
    if (
        session.v32_pending_speech
        and session.v32_pending_speech_since > 0.0
        and (time.monotonic() - session.v32_pending_speech_since) >= _V32_PENDING_SPEECH_TIMEOUT_S
    ):
        _drop_v32_speech(session)


def _create_v32_confirm_view(
    session: SessionState,
    frame: FrameRecord,
    action: DesktopAction,
    raw_text: str,
    *,
    ts_ms: int | None = None,
) -> PendingConfirmView:
    session.v32_confirm_seq += 1
    created_ms = now_ms() if ts_ms is None else ts_ms
    timeout_ms = action.duration_ms if action.duration_ms > 0 else 3000
    target = (action.target.x, action.target.y) if action.target is not None else None
    summary = raw_text.strip().removeprefix("<|respond|>").strip()
    if not summary:
        coords = f"{target[0]},{target[1]}" if target is not None else "0,0"
        summary = f"confirm {timeout_ms} {coords}" + (
            f" : {action.reason}" if action.reason else ""
        )
    return PendingConfirmView(
        card_id=f"card-{session.v32_confirm_seq:04d}",
        window=(frame.window_title or "unknown").strip() or "unknown",
        action_summary=summary,
        reason=action.reason,
        target=target,
        display_rev=session.v32_confirm_seq,
        created_ts_ms=created_ms,
        expires_at_ms=created_ms + timeout_ms,
    )


def _apply_v32_plan_decision(
    session: SessionState,
    ctx: TurnContext,
    res: PlannerResult,
    *,
    speech_n: int = 0,
    ts_ms: int | None = None,
) -> PlannerResult:
    """Commit v32-stream/1 goal, pending speech, and confirmation card state atomically."""
    action = res.action
    ctrl = v32_control(action)
    if ctrl == "hangup":
        session.v32_pending_confirm = None
        session.v32_open_live_utterances.clear()
        _drop_v32_speech(session)
        return res
    if ctrl == "confirm_cancel":
        session.v32_pending_confirm = None
        if speech_n > 0:
            _drop_v32_speech(session, 1, start=speech_n - 1)
        return res
    if speech_n > 0:
        if ctrl == "inspect":
            _drop_v32_speech(session, 1, start=speech_n - 1)
            if (
                not session.goal
                and session.v32_pending_speech
                and len(session.v32_pending_speech) <= session.v32_judged_speech
            ):
                return replace(
                    res, action=DesktopAction(ActionKind.NOOP, reason="skydive_pending_speech")
                )
            return res
        if _is_silent_gate_result(res):
            session.v32_judged_speech = max(session.v32_judged_speech, speech_n)
            if session.v32_pending_speech_since == 0.0:
                session.v32_pending_speech_since = time.monotonic()
            return replace(
                res, action=DesktopAction(ActionKind.NOOP, reason="skydive_pending_speech")
            )
        for clause in _drop_v32_speech(session, speech_n):
            session.goal = _merge_steered_goal(session.goal, clause)
        session.streaming_init = False
    elif (
        _is_silent_gate_result(res)
        and not ctx.passive_frame
        and not ctx.streaming_partial
        and session.v32_pending_speech
    ):
        return replace(res, action=DesktopAction(ActionKind.NOOP, reason="skydive_pending_speech"))
    if _is_v32_confirm_stale(session, action, ctx, ts_ms=ts_ms):
        return replace(res, action=DesktopAction(ActionKind.NOOP, reason="skydive_confirm_expired"))
    if ctrl == "confirm":
        session.v32_pending_confirm = _create_v32_confirm_view(
            session, ctx.frame, action, res.raw_text, ts_ms=ts_ms
        )
        session.held_pointer = None
    elif action.kind is ActionKind.DONE:
        session.v32_pending_confirm = None
        session.v32_open_live_utterances.clear()
    return res


_CONSOLE_HTML = """<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <title>MySky Gateway Console</title>
  <style>
    body { font-family: system-ui, sans-serif; background: #0f172a; color: #e2e8f0; margin: 2rem; }
    .card { background: #1e293b; border-radius: 10px; padding: 1.25rem; max-width: 720px; }
    code { background: #0f172a; padding: 0.15rem 0.4rem; border-radius: 4px; }
  </style>
</head>
<body>
  <div class="card">
    <h1>MySky Gateway</h1>
    <p>Protocol: <code>mysky.v1</code> · Endpoints: <code>GET /healthz</code>, <code>POST /v1/plan</code>, <code>WS /ws/session</code>.</p>
    <pre id="status">Loading /healthz ...</pre>
  </div>
  <script>
    fetch('/healthz').then(r => r.json()).then(d => {
      document.getElementById('status').textContent = JSON.stringify(d, null, 2);
    }).catch(e => {
      document.getElementById('status').textContent = 'Error: ' + e;
    });
  </script>
</body>
</html>
"""


def _uses_v32_stream(state: GatewayAppState) -> bool:
    cfg = state.settings
    return (
        cfg.model.provider == "duplex"
        and cfg.duplex.profile == "vllm_mysky"
        and cfg.duplex.prompt_protocol == "v32_stream"
    )


def _action_format(cfg: AppSettings) -> str:
    if cfg.model.provider != "duplex":
        return "json"
    raw = getattr(cfg.duplex, "action_format", "json")
    return str(raw) if isinstance(raw, str) and raw else "json"


def _video_stream_fps(state: GatewayAppState) -> float:
    if not state.planner.supports_persistent_stream():
        return 0.0
    return float(getattr(state.settings.duplex, "video_stream_fps", 1.5))


def _build_healthz_payload(state: GatewayAppState) -> dict[str, Any]:
    cfg = state.settings
    info: dict[str, Any] = {
        "ok": True,
        "version": __version__,
        "protocol": PROTOCOL_VERSION,
        "provider": cfg.model.provider,
        "model": state.planner.model_name,
        "max_fps": cfg.gateway.max_fps,
        "max_frame_width": cfg.gateway.max_frame_width,
        "live_steering": True,
        "act_while_speaking": True,
        "duplex_streaming": bool(state.planner.supports_persistent_stream()),
        "action_format": _action_format(cfg),
        "video_stream_fps": _video_stream_fps(state),
    }
    if cfg.model.provider == "duplex":
        info["duplex_profile"] = cfg.duplex.profile
    return info


async def _handle_stateless_plan(
    state: GatewayAppState,
    req: StatelessPlanRequest,
    authorization: str | None,
) -> dict[str, Any]:
    if not _check_bearer(state.settings.gateway.auth_token, authorization):
        raise HTTPException(status_code=401, detail="Unauthorized")
    try:
        jpeg_bytes = base64.b64decode(req.image_b64, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail=f"Invalid base64 image: {exc}") from exc

    try:
        ax_tree = parse_wire_ax_tree(req.ax_tree, max_chars=state.settings.ax_tree.max_chars)
    except ProtocolError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    if (
        not state.settings.ax_tree.gateway_accept
        or format_platform_os_label(req.platform_os) == "Windows"
    ):
        ax_tree = ""

    frame = FrameRecord(
        frame_seq=req.step,
        captured_ms=now_ms(),
        width=req.width,
        height=req.height,
        jpeg_bytes=jpeg_bytes,
        digest=f"http-{req.step}",
        window_title=req.window_title,
        ax_tree=ax_tree,
    )
    v32 = _uses_v32_stream(state)
    ctx = TurnContext(
        session_id="stateless",
        revision=1,
        step=req.step,
        goal=req.goal,
        frame=frame,
        history=tuple(req.history if v32 else req.history[-8:]),
        platform_os=req.platform_os[:32] or ("darwin" if v32 else ""),
    )
    try:
        result = await state.planner.plan(ctx)
    except PlannerError as exc:
        raise HTTPException(status_code=502, detail=str(exc)) from exc

    proposal = ActionProposal(
        session_id="stateless",
        revision=1,
        frame_seq=frame.frame_seq,
        action_id=f"act-{secrets.token_hex(6)}",
        action=result.action,
        latency_ms=result.latency_ms,
        model=result.model,
        raw_text=result.raw_text,
    )
    return proposal.to_wire()


def _proposal_wire(
    session: SessionState,
    revision: int,
    frame_seq: int,
    action: DesktopAction,
    *,
    latency_ms: float = 0.0,
    model: str = "",
    raw_text: str = "",
    v32: bool = False,
    ts_ms: int | None = None,
) -> dict[str, Any]:
    wire = ActionProposal(
        session_id=session.session_id,
        revision=revision,
        frame_seq=frame_seq,
        action_id=f"act-{secrets.token_hex(6)}",
        action=action,
        latency_ms=latency_ms,
        model=model,
        raw_text=raw_text,
    ).to_wire()
    if v32:
        _expire_v32_pending_confirm(session, ts_ms=ts_ms)
        card = session.v32_pending_confirm
        wire["goal"] = session.goal
        wire["pending_speech"] = bool(session.v32_pending_speech)
        wire["confirm"] = (
            {"card_id": card.card_id, "reason": card.reason, "expires_at_ms": card.expires_at_ms}
            if card is not None
            else None
        )
    return wire


def _build_plan_payload(
    session: SessionState,
    ctx: TurnContext,
    res: PlannerResult,
    *,
    v32: bool = False,
    ts_ms: int | None = None,
) -> tuple[dict[str, Any], bool]:
    """Return `(wire_payload, should_increment_step)` for a completed plan result."""
    if ctx.passive_frame and _is_silent_gate_result(res):
        return (
            {
                "type": "turn.silent",
                "session_id": session.session_id,
                "revision": ctx.revision,
                "frame_seq": ctx.frame.frame_seq,
                "latency_ms": round(res.latency_ms, 2),
                "model": res.model,
            },
            False,
        )
    wire = _proposal_wire(
        session,
        ctx.revision,
        ctx.frame.frame_seq,
        res.action,
        latency_ms=res.latency_ms,
        model=res.model,
        raw_text=res.raw_text,
        v32=v32,
        ts_ms=ts_ms,
    )
    return wire, ctx.passive_frame


def _build_turn_context(
    session: SessionState,
    *,
    v32: bool,
    frame: FrameRecord,
    step: int,
    passive_frame: bool = False,
    streaming_partial: bool = False,
    steering_text: str = "",
    extra_instructions: str = "",
    utterance_id: str = "",
    pending_speech: tuple[str, ...] = (),
    pending_live_speech: tuple[str, ...] = (),
) -> TurnContext:
    if frame.ax_tree and format_platform_os_label(session.platform_os) == "Windows":
        frame = replace(frame, ax_tree="")
    hist = (
        session.history
        if v32
        else (session.partial_utterance_history[-4:] if streaming_partial else session.history[-8:])
    )
    common: dict[str, Any] = {
        "session_id": session.session_id,
        "revision": session.revision,
        "step": step,
        "goal": session.goal if (v32 or not streaming_partial) else steering_text,
        "frame": frame,
        # The v32 step is the desktop receipt count, independent of the prompt window.
        "history": tuple(hist),
        "extra_instructions": extra_instructions,
        "utterance_id": utterance_id,
        "platform_os": (session.platform_os or "darwin") if v32 else session.platform_os,
        "steering_text": steering_text if (v32 or not streaming_partial) else "",
        "passive_frame": passive_frame,
        "last_pointer_coord": session.last_pointer_coord,
        "suppress_unchanged_warning": (
            True if streaming_partial else _should_suppress_unchanged_warning(session)
        ),
        "streaming_partial": streaming_partial,
    }
    if not v32:
        return TurnContext(**common)
    _expire_v32_pending_confirm(session)
    return V32TurnContext(
        **common,
        pending_confirmation=session.v32_pending_confirm,
        pending_speech=pending_speech,
        pending_live_speech=pending_live_speech,
        held_pointer=session.held_pointer,
    )


async def _run_plan_task(
    ws: WebSocket,
    session: SessionState,
    state: GatewayAppState,
    *,
    plan_seq: int,
    ctx: TurnContext,
    speech_n: int = 0,
) -> None:
    current_task = asyncio.current_task()
    req_rev = ctx.revision
    v32 = _uses_v32_stream(state)
    delivered = False
    try:
        try:
            res = await state.planner.plan(ctx)
        except PlannerError as exc:
            async with session.ws_send_lock:
                if _is_plan_current(session, plan_seq=plan_seq, revision=req_rev):
                    with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                        await ws.send_json({"type": "error", "detail": str(exc)})
            return
        async with session.ws_send_lock:
            if _is_plan_current(session, plan_seq=plan_seq, revision=req_rev):
                commit_ms = now_ms() if v32 else None
                effective_res = (
                    _apply_v32_plan_decision(session, ctx, res, speech_n=speech_n, ts_ms=commit_ms)
                    if v32
                    else res
                )
                payload, inc_step = _build_plan_payload(
                    session, ctx, effective_res, v32=v32, ts_ms=commit_ms
                )
                if inc_step:
                    session.step += 1
                if payload.get("type") == "action.proposal":
                    _remember_proposal_frame(
                        session, str(payload.get("action_id") or ""), ctx.frame
                    )
                with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                    await ws.send_json(payload)
                    delivered = True
    finally:
        if session.active_plan_task is current_task:
            session.active_plan_task = None
            session.active_plan_is_passive = False
    if not delivered:
        if _is_plan_current(session, plan_seq=plan_seq, revision=req_rev):
            session.dirty_passive_frame = False
        return
    if (
        session.dirty_passive_frame
        and _is_plan_current(session, plan_seq=plan_seq, revision=req_rev)
        and session.streaming_enabled
        and session.goal
        and session.latest_frame is not None
    ):
        session.dirty_passive_frame = False
        _start_plan_task(ws, session, state, passive_frame=True)


def _start_plan_task(
    ws: WebSocket,
    session: SessionState,
    state: GatewayAppState,
    *,
    passive_frame: bool,
    steering_text: str = "",
    extra_instructions: str = "",
    utterance_id: str = "",
) -> None:
    frame = session.latest_frame
    if frame is None:
        return
    if not passive_frame:
        session.step += 1
    session.plan_seq += 1
    plan_seq = session.plan_seq
    v32 = _uses_v32_stream(state)
    speech_n = 0
    pending_speech: tuple[str, ...] = ()
    if v32:
        if not passive_frame and len(session.v32_pending_speech) > session.v32_judged_speech:
            speech_n = len(session.v32_pending_speech)
            pending_speech = tuple(session.v32_pending_speech[:-1])
            steering_text = session.v32_pending_speech[-1]
        else:
            pending_speech = tuple(session.v32_pending_speech)
    ctx = _build_turn_context(
        session,
        v32=v32,
        frame=frame,
        step=session.step,
        passive_frame=passive_frame,
        steering_text=steering_text,
        extra_instructions=extra_instructions,
        utterance_id=utterance_id,
        pending_speech=pending_speech,
    )
    session.active_plan_is_passive = passive_frame
    session.active_plan_task = asyncio.create_task(
        _run_plan_task(ws, session, state, plan_seq=plan_seq, ctx=ctx, speech_n=speech_n)
    )


_PARTIAL_HOLD_KINDS: frozenset[ActionKind] = frozenset(
    {ActionKind.WAIT, ActionKind.NOOP, ActionKind.DONE, ActionKind.ASK, ActionKind.ANNOTATE}
)


async def _run_partial_plan_task(
    ws: WebSocket,
    session: SessionState,
    state: GatewayAppState,
    *,
    partial_seq: int,
    client_seq: int,
    utterance_id: str,
    ctx: TurnContext,
) -> None:
    current_task = asyncio.current_task()
    req_rev, frame = ctx.revision, ctx.frame

    def _hold(reason: str, res: PlannerResult | None = None) -> dict[str, Any]:
        out: dict[str, Any] = {
            "type": "partial.hold",
            "session_id": session.session_id,
            "revision": req_rev,
            "seq": client_seq,
            "utterance_id": utterance_id,
            "frame_seq": frame.frame_seq,
            "reason": reason,
        }
        if res is not None:
            out["latency_ms"] = round(res.latency_ms, 2)
            out["model"] = res.model
        return out

    try:
        try:
            res = await state.planner.plan(ctx)
        except PlannerError:
            async with session.ws_send_lock:
                if session.partial_plan_seq == partial_seq and session.revision == req_rev:
                    with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                        await ws.send_json(_hold("planner_error"))
            return

        v32 = _uses_v32_stream(state)
        async with session.ws_send_lock:
            if session.partial_plan_seq != partial_seq or session.revision != req_rev:
                return
            commit_ms = now_ms() if v32 else None
            ctrl = v32_control(res.action)
            is_ctrl = ctrl == "hangup" or (v32 and ctrl in {"confirm", "confirm_cancel"})
            if not is_ctrl and res.action.kind in _PARTIAL_HOLD_KINDS:
                payload = _hold("incomplete_speech", res)
            elif not is_ctrl and (
                res.action.kind not in SPECULATIVE_PARTIAL_ALLOWED_KINDS
                or destructive_action_reason(res.action) is not None
            ):
                payload = _hold("unsafe_action", res)
            elif v32 and _is_v32_confirm_stale(session, res.action, ctx, ts_ms=commit_ms):
                payload = _hold("confirm_expired", res)
            else:
                effective_res = (
                    _apply_v32_plan_decision(session, ctx, res, ts_ms=commit_ms) if v32 else res
                )
                payload, _ = _build_plan_payload(
                    session, ctx, effective_res, v32=v32, ts_ms=commit_ms
                )
                payload.update(speculative=True, partial_seq=client_seq, utterance_id=utterance_id)
                if not is_ctrl:
                    session.step += 1
                    action_id = str(payload.get("action_id") or "")
                    _remember_proposal_frame(session, action_id, frame)
                    _remember_speculative_proposal_utt(session, action_id, utterance_id)
            with contextlib.suppress(WebSocketDisconnect, RuntimeError):
                await ws.send_json(payload)
    finally:
        if session.active_partial_task is current_task:
            session.active_partial_task = None


def _start_partial_plan_task(
    ws: WebSocket,
    session: SessionState,
    state: GatewayAppState,
    *,
    client_seq: int,
    utterance_id: str,
    partial_text: str,
) -> None:
    frame = session.latest_frame
    if frame is None:
        return
    session.partial_plan_seq += 1
    partial_seq = session.partial_plan_seq
    v32 = _uses_v32_stream(state)
    pending_live = (
        tuple(txt for k, txt in session.v32_open_live_utterances.items() if k != utterance_id)
        if v32
        else ()
    )
    ctx = _build_turn_context(
        session,
        v32=v32,
        frame=frame,
        step=session.step + 1,
        streaming_partial=True,
        steering_text=partial_text,
        utterance_id=utterance_id,
        pending_speech=tuple(session.v32_pending_speech) if v32 else (),
        pending_live_speech=pending_live,
    )
    session.active_partial_task = asyncio.create_task(
        _run_partial_plan_task(
            ws,
            session,
            state,
            partial_seq=partial_seq,
            client_seq=client_seq,
            utterance_id=utterance_id,
            ctx=ctx,
        )
    )


def _parse_frame_trigger(raw: Any) -> str:
    if raw is None or raw == "":
        return "active"
    if not isinstance(raw, str):
        raise ProtocolError(f"Wire field 'trigger' must be a string, got {raw!r}")
    cleaned = raw.strip().lower()
    if cleaned not in _VALID_FRAME_TRIGGERS:
        raise ProtocolError(
            f"Wire field 'trigger' must be one of 'active', 'passive', 'stream', got {raw!r}"
        )
    return cleaned


async def _reject_if_stale(
    ws: WebSocket,
    session: SessionState,
    msg: dict[str, Any],
    *,
    ignored_type: str,
) -> bool:
    """Validate optional `revision` against `session.revision`; emit `*.ignored` when stale."""
    req_rev = _opt_strict_int(msg, "revision", session.revision)
    if req_rev != session.revision:
        await _send_ws_json(
            ws,
            session,
            {
                "type": ignored_type,
                "reason": "stale_revision",
                "revision": req_rev,
                "current_revision": session.revision,
            },
        )
        return True
    return False


async def _handle_frame_push(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    raw_b64 = msg.get("image_b64", "")
    if not isinstance(raw_b64, str) or not raw_b64:
        await _send_ws_json(
            ws, session, {"type": "error", "detail": "frame.push missing image_b64"}
        )
        return
    frame_seq = _opt_strict_int(msg, "frame_seq", 0, min_value=0)
    captured_ms = _opt_strict_int(msg, "captured_ms", now_ms(), min_value=0)
    width = _opt_strict_int(msg, "width", 1280, min_value=1)
    height = _opt_strict_int(msg, "height", 720, min_value=1)
    action_seq: int | None = None
    if "action_seq" in msg and msg["action_seq"] is not None:
        action_seq = parse_strict_int(msg["action_seq"], "action_seq")
        if action_seq < 0:
            raise ProtocolError(f"Wire field 'action_seq' must be >= 0, got {action_seq}")
    trigger = _parse_frame_trigger(msg.get("trigger"))
    ax_tree = parse_wire_ax_tree(msg.get("ax_tree"), max_chars=state.settings.ax_tree.max_chars)
    if not state.settings.ax_tree.gateway_accept:
        ax_tree = ""
    try:
        jpeg_bytes = base64.b64decode(raw_b64, validate=True)
    except Exception as exc:
        await _send_ws_json(
            ws, session, {"type": "error", "detail": f"Invalid base64 frame: {exc}"}
        )
        return
    digest = str(msg.get("digest") or "")
    if await _reject_if_stale(ws, session, msg, ignored_type="turn.ignored"):
        return
    if trigger == "stream":
        now_mono = time.monotonic()
        min_interval_s = 1.0 / max(0.5, float(state.settings.gateway.max_fps))
        if (
            session.last_stream_frame_mono > 0.0
            and (now_mono - session.last_stream_frame_mono) < min_interval_s
        ):
            await _send_ws_json(
                ws,
                session,
                {
                    "type": "frame.ack",
                    "frame_seq": frame_seq,
                    "digest": digest,
                    "trigger": "stream",
                    "dropped": True,
                },
            )
            return
        session.last_stream_frame_mono = now_mono
        _record_platform_os(session, msg)
        frame = FrameRecord(
            frame_seq=frame_seq,
            captured_ms=captured_ms,
            width=width,
            height=height,
            jpeg_bytes=jpeg_bytes,
            digest=digest,
            window_title=str(msg.get("window_title") or ""),
            action_seq=action_seq,
        )
        is_stale_action_stream = (
            frame.action_seq is not None and frame.action_seq < session.latest_action_seq
        )
        if not is_stale_action_stream:
            session.latest_stream_frame = frame
            if frame.jpeg_bytes:
                session.frame_rx_seq += 1
                session.latest_stream_frame_rx_seq = session.frame_rx_seq
        _reconcile_action_effect(session, frame, is_stream=True)
        push_fn = getattr(state.planner, "push_video_frame", None)
        if callable(push_fn):
            try:
                await push_fn(session.session_id, frame)
            except Exception as exc:
                _LOGGER.warning(
                    "push_video_frame failed session=%s frame_seq=%d err=%s",
                    session.session_id,
                    frame.frame_seq,
                    type(exc).__name__,
                )
        await _send_ws_json(
            ws,
            session,
            {
                "type": "frame.ack",
                "frame_seq": frame.frame_seq,
                "digest": frame.digest,
                "trigger": "stream",
            },
        )
        return
    if trigger == "active" and (session.active_plan_is_passive or session.dirty_passive_frame):
        await _cancel_active_plan(session, state.planner)
    _sync_session_held_pointer(session, msg)
    _record_platform_os(session, msg)
    if format_platform_os_label(session.platform_os) == "Windows":
        ax_tree = ""
    session.latest_frame = FrameRecord(
        frame_seq=frame_seq,
        captured_ms=captured_ms,
        width=width,
        height=height,
        jpeg_bytes=jpeg_bytes,
        digest=digest,
        window_title=str(msg.get("window_title") or ""),
        ax_tree=ax_tree,
        action_seq=action_seq,
    )
    _reconcile_action_effect(session, session.latest_frame, is_stream=False)
    if session.latest_frame.jpeg_bytes:
        session.frame_rx_seq += 1
        session.latest_frame_rx_seq = session.frame_rx_seq
    await _send_ws_json(
        ws,
        session,
        {
            "type": "frame.ack",
            "frame_seq": session.latest_frame.frame_seq,
            "digest": session.latest_frame.digest,
        },
    )
    if (
        trigger == "passive"
        and session.streaming_enabled
        and session.goal
        and not session.barge_in_paused
    ):
        if session.active_plan_task is not None and not session.active_plan_task.done():
            session.dirty_passive_frame = True
        else:
            session.dirty_passive_frame = False
            _start_plan_task(ws, session, state, passive_frame=True)


async def _handle_goal_set(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    req_rev = _opt_strict_int(msg, "revision", session.revision + 1)
    if req_rev <= session.revision:
        await _send_ws_json(
            ws,
            session,
            {
                "type": "error",
                "detail": "revision must strictly increase",
                "current_revision": session.revision,
            },
        )
        return
    goal_text = str(msg.get("goal") or "").strip()
    stream_frames = msg.get("stream_frames") is True
    streaming_start = msg.get("streaming_start") is True
    await _cancel_active_plan(session, state.planner)
    await _cancel_active_partial(session)
    _reset_session(
        session,
        revision=req_rev,
        goal=goal_text,
        planner=state.planner,
    )
    session.streaming_enabled = stream_frames
    if streaming_start and not goal_text:
        session.streaming_init = True
        session.barge_in_paused = True
    _record_platform_os(session, msg)
    ack_payload: dict[str, Any] = {
        "type": "goal.ack",
        "session_id": session.session_id,
        "revision": session.revision,
        "goal": session.goal,
    }
    await _send_ws_json(ws, session, ack_payload)


async def _handle_goal_cancel(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    req_rev = _opt_strict_int(msg, "revision", session.revision + 1)
    if req_rev < session.revision:
        await _send_ws_json(
            ws,
            session,
            {
                "type": "error",
                "detail": "cancel revision cannot move backward",
                "current_revision": session.revision,
            },
        )
        return
    await _cancel_active_plan(session, state.planner)
    await _cancel_active_partial(session)
    next_rev = max(req_rev, session.revision + 1)
    _reset_session(session, revision=next_rev, goal="", planner=state.planner)
    await _send_ws_json(
        ws,
        session,
        {
            "type": "goal.cancelled",
            "session_id": session.session_id,
            "revision": session.revision,
        },
    )


async def _handle_goal_barge_in(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    if await _reject_if_stale(ws, session, msg, ignored_type="barge_in.ignored"):
        return
    session.barge_in_paused = True
    await _cancel_active_plan(session, state.planner)
    await _cancel_active_partial(session)
    await _send_ws_json(
        ws,
        session,
        {
            "type": "goal.barge_in.ack",
            "session_id": session.session_id,
            "revision": session.revision,
        },
    )


async def _handle_goal_resume(ws: WebSocket, session: SessionState, msg: dict[str, Any]) -> None:
    if await _reject_if_stale(ws, session, msg, ignored_type="resume.ignored"):
        return
    await _cancel_active_partial(session)
    _clear_partial_utterance_state(session)
    _sync_session_held_pointer(session, msg)
    session.barge_in_paused = False
    await _send_ws_json(
        ws,
        session,
        {
            "type": "goal.resumed",
            "session_id": session.session_id,
            "revision": session.revision,
        },
    )


async def _handle_goal_partial_steer(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    if await _reject_if_stale(ws, session, msg, ignored_type="partial.ignored"):
        return
    if not session.goal and not session.streaming_init:
        await _send_ws_json(ws, session, {"type": "error", "detail": "No active goal set"})
        return
    seq = parse_strict_int(msg.get("seq"), "seq")
    if seq < 1:
        raise ProtocolError(f"Wire field 'seq' must be >= 1, got {seq}")
    raw_uid = msg.get("utterance_id")
    if not isinstance(raw_uid, str) or not raw_uid.strip():
        raise ProtocolError("Wire field 'utterance_id' must be a non-empty string")
    utterance_id = raw_uid.strip()
    if len(utterance_id) > 130:
        raise ProtocolError("Wire field 'utterance_id' exceeds maximum length (130)")
    raw_text = msg.get("text")
    if not isinstance(raw_text, str) or not raw_text.strip():
        raise ProtocolError("Wire field 'text' must be a non-empty string")
    partial_text = raw_text.strip()
    if len(partial_text) > _MAX_SESSION_GOAL_CHARS:
        raise ProtocolError(f"Wire field 'text' exceeds maximum length ({_MAX_SESSION_GOAL_CHARS})")
    if "\x00" in partial_text:
        raise ProtocolError("Wire field 'text' must not contain NUL bytes")
    if session.latest_frame is None:
        await _send_ws_json(ws, session, {"type": "error", "detail": "No frame received yet"})
        return
    if "frame_seq" in msg:
        req_seq = _opt_strict_int(msg, "frame_seq", session.latest_frame.frame_seq, min_value=0)
        if req_seq != session.latest_frame.frame_seq:
            await _send_ws_json(
                ws,
                session,
                {
                    "type": "error",
                    "detail": f"frame_seq mismatch ({req_seq} != {session.latest_frame.frame_seq})",
                },
            )
            return
    _sync_session_held_pointer(session, msg)
    _record_platform_os(session, msg)
    if utterance_id != session.partial_utterance_id:
        session.partial_utterance_id = utterance_id
        session.partial_utterance_history.clear()
    if _uses_v32_stream(state):
        session.v32_open_live_utterances[utterance_id] = partial_text
        while len(session.v32_open_live_utterances) > _MAX_V32_PENDING_SPEECH:
            session.v32_open_live_utterances.pop(next(iter(session.v32_open_live_utterances)))
    await _cancel_active_partial(session)
    _start_partial_plan_task(
        ws,
        session,
        state,
        client_seq=seq,
        utterance_id=utterance_id,
        partial_text=partial_text,
    )


async def _handle_goal_steer(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    if await _reject_if_stale(ws, session, msg, ignored_type="steer.ignored"):
        return
    if not session.goal and not session.streaming_init:
        await _send_ws_json(ws, session, {"type": "error", "detail": "No active goal set"})
        return
    steer_text = str(msg.get("text") or "").strip()
    if not steer_text:
        await _send_ws_json(
            ws, session, {"type": "error", "detail": "Steering text must be non-empty"}
        )
        return
    await _cancel_active_plan(session, state.planner)
    await _cancel_active_partial(session)
    raw_uid = msg.get("utterance_id")
    _clear_partial_utterance_state(
        session, finalized_uid=raw_uid.strip() if isinstance(raw_uid, str) else ""
    )
    _sync_session_held_pointer(session, msg)
    _record_platform_os(session, msg)
    session.barge_in_paused = False
    session.steer_history_floor = len(session.history)
    session.pending_effect_check = None
    session.last_unchanged_effect = None
    session.proposal_frames.clear()
    v32 = _uses_v32_stream(state)
    if v32:
        _expire_v32_pending_speech(session)
        session.v32_pending_speech.append(steer_text)
        _drop_v32_speech(session, len(session.v32_pending_speech) - _MAX_V32_PENDING_SPEECH)
        session.v32_pending_speech_since = time.monotonic()
    elif session.streaming_init and not session.goal:
        session.goal = steer_text[-_MAX_SESSION_GOAL_CHARS:]
        session.streaming_init = False
        session.pending_steering = ""
    else:
        session.goal = _merge_steered_goal(session.goal, steer_text)
        session.pending_steering = (
            f"{session.pending_steering}\n{steer_text}" if session.pending_steering else steer_text
        )
    await _send_ws_json(
        ws,
        session,
        {
            "type": "goal.steered",
            "session_id": session.session_id,
            "revision": session.revision,
            "text": steer_text,
        },
    )
    if msg.get("auto_plan") is True and session.latest_frame is not None:
        steering_payload = "" if v32 else session.pending_steering
        if not v32:
            session.pending_steering = ""
        _start_plan_task(
            ws,
            session,
            state,
            passive_frame=False,
            steering_text=steering_payload,
        )


_POINTER_COORD_TARGET_KINDS: frozenset[str] = frozenset(
    {"move", "click", "double_click", "right_click", "drag_move", "release"}
)


def _sync_session_held_pointer(session: SessionState, msg: dict[str, Any]) -> None:
    """Passively mirror client-reported `held_pointer` truth without inventing gateway state."""
    if "held_pointer" not in msg:
        return
    held = HeldPointer.from_dict(msg["held_pointer"])
    session.held_pointer = held
    if held is not None:
        session.last_pointer_coord = held.coord


def _parse_receipt_coord(rx: Any, ry: Any) -> NormCoord | None:
    if (
        isinstance(rx, bool)
        or isinstance(ry, bool)
        or not isinstance(rx, int)
        or not isinstance(ry, int)
    ):
        return None
    try:
        return NormCoord(rx, ry)
    except ProtocolError:
        return None


def _update_session_pointer_coord(
    session: SessionState, act_summary: dict[str, Any] | None
) -> None:
    """Update or clear `session.last_pointer_coord` from a succeeded receipt action summary."""
    if act_summary is None:
        return
    kind = str(act_summary.get("kind") or "").strip().lower()
    if kind in _POINTER_COORD_TARGET_KINDS:
        coord = _parse_receipt_coord(act_summary.get("x"), act_summary.get("y"))
        if coord is not None:
            session.last_pointer_coord = coord
    elif kind == "drag":
        coord = _parse_receipt_coord(act_summary.get("end_x"), act_summary.get("end_y"))
        if coord is not None:
            session.last_pointer_coord = coord
    elif kind == "drag_start":
        coord = _parse_receipt_coord(
            act_summary.get("end_x"), act_summary.get("end_y")
        ) or _parse_receipt_coord(act_summary.get("x"), act_summary.get("y"))
        if coord is not None:
            session.last_pointer_coord = coord
    elif kind == "scroll":
        session.last_pointer_coord = _parse_receipt_coord(
            act_summary.get("x"), act_summary.get("y")
        )
    elif kind == "open_app":
        session.last_pointer_coord = None


def _reconcile_action_effect(session: SessionState, frame: FrameRecord, *, is_stream: bool) -> None:
    """Confirm a stall on an observation, but allow delayed progress only on post-action frames."""
    check = session.pending_effect_check or session.last_unchanged_effect
    if check is None:
        return
    if check.action_seq is not None:
        if frame.action_seq is None:
            if is_stream:
                return
        elif frame.action_seq < check.action_seq:
            return
    elif (
        frame.frame_seq > 0
        and check.proposal_frame_seq > 0
        and frame.frame_seq < check.proposal_frame_seq
    ) or (
        frame.captured_ms > 0
        and check.proposal_captured_ms > 0
        and frame.captured_ms < check.proposal_captured_ms
    ):
        return
    idx = check.history_idx
    before = check.before
    changed = before.changed(frame)
    if changed is None or (not changed and (is_stream or session.pending_effect_check is None)):
        return

    session.pending_effect_check = None
    session.last_unchanged_effect = None if changed else check
    previous = session.history[idx]
    # Replace rather than mutate receipts already handed to an in-flight planner.
    entry = {**previous, "effect": "changed" if changed else "unchanged"}
    if changed:
        entry.pop("screen_changed", None)
    else:
        entry["screen_changed"] = False
    session.history[idx] = entry
    for position, item in enumerate(session.partial_utterance_history):
        if item is previous:
            session.partial_utterance_history[position] = entry


def _record_action_receipt(
    session: SessionState, msg: dict[str, Any], *, v32: bool = False
) -> None:
    _sync_session_held_pointer(session, msg)
    ok_val = bool(msg.get("ok"))
    blocked_val = bool(msg.get("blocked", False))
    denied_val = bool(msg.get("denied", False))
    receipt_action_seq: int | None = None
    if "action_seq" in msg and msg["action_seq"] is not None:
        receipt_action_seq = parse_strict_int(msg["action_seq"], "action_seq")
        if receipt_action_seq < 0:
            raise ProtocolError(f"Wire field 'action_seq' must be >= 0, got {receipt_action_seq}")
        if receipt_action_seq > session.latest_action_seq:
            session.latest_action_seq = receipt_action_seq
    raw_act = msg.get("action")
    act_summary = _sanitize_action_summary(raw_act) if isinstance(raw_act, dict) else None
    act_kind = str(act_summary.get("kind") or "") if act_summary is not None else ""
    if v32 and act_kind == "wait" and act_summary is not None and isinstance(raw_act, dict):
        duration = raw_act.get("duration_ms")
        if type(duration) is int and 0 < duration <= 10_000:
            act_summary["duration_ms"] = duration
    entry: dict[str, Any] = {
        "action_id": str(msg.get("action_id") or "")[:64],
        "ok": ok_val,
        "detail": _sanitize_receipt_detail(
            msg.get("detail"), ok=ok_val, blocked=blocked_val, action_kind=act_kind
        ),
        "blocked": blocked_val,
        "effect": "unknown",
    }
    if act_summary is not None:
        entry["action"] = act_summary
    session.history.append(entry)
    aid = entry["action_id"]
    spec_utt = session.speculative_proposal_utts.pop(aid, None) if aid else None
    if spec_utt is None and msg.get("speculative") is True:
        raw_utt = msg.get("utterance_id")
        if isinstance(raw_utt, str) and raw_utt.strip():
            spec_utt = raw_utt.strip()[:130]
    if spec_utt and spec_utt == session.partial_utterance_id:
        session.partial_utterance_history.append(entry)
        if len(session.partial_utterance_history) > 8:
            del session.partial_utterance_history[:-8]
    bound_ref = session.proposal_frames.pop(aid, None) if aid else None
    is_mutating = bool(act_kind and act_kind not in _NON_MUTATING_RECEIPT_KINDS)
    if v32:
        _expire_v32_pending_confirm(session)
        card = session.v32_pending_confirm
        raw_cid = msg.get("card_id")
        if (
            card is not None
            and isinstance(raw_cid, str)
            and raw_cid == card.card_id
            and (
                denied_val
                or (
                    msg.get("approved") is True
                    and not blocked_val
                    and (ok_val or entry["detail"] == "hold_released_for_confirm")
                )
            )
        ):
            session.v32_pending_confirm = None
    if msg.get("ok") is True and not blocked_val and not denied_val:
        if not (act_kind == "release" and entry["detail"].endswith("release noop")):
            _update_session_pointer_coord(session, act_summary)
        if is_mutating:
            session.last_unchanged_effect = None
            # Only legacy receipts without IDs can fall back to the latest observation.
            # An unmatched ID may refer to a proposal from before a steer or reset.
            if not aid and session.latest_frame is not None:
                bound_ref = _ProposalFrameRef(
                    visual=FrameVisual.from_frame(session.latest_frame),
                    frame_seq=session.latest_frame.frame_seq,
                    captured_ms=session.latest_frame.captured_ms,
                )
            session.pending_effect_check = (
                _EffectCheck(
                    history_idx=len(session.history) - 1,
                    before=bound_ref.visual,
                    proposal_frame_seq=bound_ref.frame_seq,
                    proposal_captured_ms=bound_ref.captured_ms,
                    action_seq=receipt_action_seq,
                )
                if bound_ref is not None and bound_ref.visual.digest
                else None
            )
        elif not (v32 and act_kind in {"noop", "ask"}):
            session.pending_effect_check = None
    elif is_mutating:
        session.pending_effect_check = None
        session.last_unchanged_effect = None


async def _handle_turn_request(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    if await _reject_if_stale(ws, session, msg, ignored_type="turn.ignored"):
        return
    v32 = _uses_v32_stream(state)
    if v32:
        _expire_v32_pending_speech(session)
    if not session.goal and not (v32 and (session.v32_pending_speech or session.streaming_init)):
        await _send_ws_json(ws, session, {"type": "error", "detail": "No active goal set"})
        return
    if session.latest_frame is None:
        await _send_ws_json(ws, session, {"type": "error", "detail": "No frame received yet"})
        return
    if "frame_seq" in msg:
        req_seq = _opt_strict_int(msg, "frame_seq", session.latest_frame.frame_seq, min_value=0)
        if req_seq != session.latest_frame.frame_seq:
            await _send_ws_json(
                ws,
                session,
                {
                    "type": "error",
                    "detail": f"frame_seq mismatch ({req_seq} != {session.latest_frame.frame_seq})",
                },
            )
            return
    await _cancel_active_plan(session, state.planner)
    await _cancel_active_partial(session)
    session.barge_in_paused = False
    _sync_session_held_pointer(session, msg)
    _record_platform_os(session, msg)
    if v32 and not session.goal and len(session.v32_pending_speech) <= session.v32_judged_speech:
        if not session.v32_pending_speech:
            session.streaming_init = False
            syn = DesktopAction(ActionKind.DONE, reason="streaming_utterance_discarded")
        else:
            syn = DesktopAction(ActionKind.NOOP, reason="skydive_pending_speech")
        wire = _proposal_wire(
            session, session.revision, session.latest_frame.frame_seq, syn, v32=True
        )
        await _send_ws_json(ws, session, wire)
        return
    steering_text = "" if v32 else session.pending_steering
    if not v32:
        session.pending_steering = ""
    _start_plan_task(
        ws,
        session,
        state,
        passive_frame=False,
        steering_text=steering_text,
        extra_instructions=str(msg.get("extra_instructions") or ""),
        utterance_id=str(msg.get("utterance_id") or ""),
    )


async def _handle_session_message(
    ws: WebSocket, session: SessionState, state: GatewayAppState, msg: dict[str, Any]
) -> None:
    mtype = msg.get("type")
    if not isinstance(mtype, str) or not mtype:
        await _send_ws_json(
            ws, session, {"type": "error", "detail": "Missing or non-string message type"}
        )
        return
    if mtype == "ping":
        await _send_ws_json(ws, session, {"type": "pong", "ts_ms": now_ms()})
    elif mtype == "frame.push":
        await _handle_frame_push(ws, session, state, msg)
    elif mtype == "goal.set":
        await _handle_goal_set(ws, session, state, msg)
    elif mtype == "goal.cancel":
        await _handle_goal_cancel(ws, session, state, msg)
    elif mtype == "goal.barge_in":
        await _handle_goal_barge_in(ws, session, state, msg)
    elif mtype == "goal.resume":
        await _handle_goal_resume(ws, session, msg)
    elif mtype == "goal.partial_steer":
        await _handle_goal_partial_steer(ws, session, state, msg)
    elif mtype == "goal.steer":
        await _handle_goal_steer(ws, session, state, msg)
    elif mtype == "action.receipt":
        _record_action_receipt(session, msg, v32=_uses_v32_stream(state))
    elif mtype == "turn.request":
        await _handle_turn_request(ws, session, state, msg)
    else:
        await _send_ws_json(
            ws, session, {"type": "error", "detail": f"Unknown message type: {mtype!r}"}
        )


def _build_welcome_payload(session: SessionState, state: GatewayAppState) -> dict[str, Any]:
    cfg = state.settings
    payload: dict[str, Any] = {
        "type": "welcome",
        "v": PROTOCOL_VERSION,
        "session_id": session.session_id,
        "model": state.planner.model_name,
        "limits": {
            "max_fps": cfg.gateway.max_fps,
            "max_frame_width": cfg.gateway.max_frame_width,
        },
        "live_steering": True,
        "act_while_speaking": True,
        "duplex_streaming": bool(state.planner.supports_persistent_stream()),
        "action_format": _action_format(cfg),
        "video_stream_fps": _video_stream_fps(state),
    }
    if _uses_v32_stream(state):
        payload["prompt_protocol"] = "v32_stream"
    return payload


async def _run_ws_session(ws: WebSocket, state: GatewayAppState) -> None:
    """Non-blocking session WebSocket state machine (`mysky.v1`)."""
    if not _check_bearer(state.settings.gateway.auth_token, ws.headers.get("authorization")):
        await ws.close(code=4401)
        return

    await ws.accept()
    session = SessionState(session_id=f"sess-{secrets.token_hex(6)}")
    await _send_ws_json(ws, session, _build_welcome_payload(session, state))

    try:
        while True:
            pkt = await ws.receive()
            if pkt.get("type") == "websocket.disconnect":
                break
            raw_text = pkt.get("text")
            if raw_text is None:
                await _send_ws_json(
                    ws,
                    session,
                    {"type": "error", "detail": "Binary frames are not supported on /ws/session"},
                )
                continue
            try:
                msg = json.loads(raw_text)
            except ValueError as exc:
                await _send_ws_json(
                    ws, session, {"type": "error", "detail": f"Invalid JSON payload: {exc}"}
                )
                continue
            if not isinstance(msg, dict):
                await _send_ws_json(
                    ws, session, {"type": "error", "detail": "Wire message must be a JSON object"}
                )
                continue
            try:
                await _handle_session_message(ws, session, state, msg)
            except ProtocolError as exc:
                await _send_ws_json(ws, session, {"type": "error", "detail": str(exc)})
    except WebSocketDisconnect:
        return
    finally:
        session.held_pointer = None
        try:
            await _cancel_active_partial(session)
            await _cancel_active_plan(session, state.planner)
        finally:
            state.planner.on_session_close(session.session_id)


def create_gateway_app(
    settings: AppSettings | None = None,
    *,
    planner: VisionPlanner | None = None,
) -> FastAPI:
    cfg = settings or AppSettings.from_env()
    active_planner = planner or _build_default_planner(cfg)
    state = GatewayAppState(settings=cfg, planner=active_planner)

    @asynccontextmanager
    async def _lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            yield
        finally:
            await state.planner.close()

    app = FastAPI(title="MySky Gateway", version=__version__, lifespan=_lifespan)
    app.state.mysky = state

    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        return JSONResponse(
            status_code=422,
            content={"detail": _sanitize_json_utf8(exc.errors())},
        )

    @app.get("/", response_class=HTMLResponse)
    async def index() -> str:
        return _CONSOLE_HTML

    @app.get("/healthz")
    async def healthz() -> dict[str, Any]:
        return _build_healthz_payload(state)

    @app.post("/v1/plan")
    async def plan_once(
        req: StatelessPlanRequest,
        authorization: str | None = Header(default=None),
    ) -> dict[str, Any]:
        return await _handle_stateless_plan(state, req, authorization)

    @app.websocket("/ws/session")
    async def ws_session(ws: WebSocket) -> None:
        await _run_ws_session(ws, state)

    return app


def _sanitize_action_summary(raw: dict[str, Any]) -> dict[str, Any]:
    """Retain only safe, bounded structural action fields in session history."""
    allowed_scalar = (
        "kind",
        "x",
        "y",
        "end_x",
        "end_y",
        "delta_x",
        "delta_y",
        "text_len",
        "replace",
    )
    out: dict[str, Any] = {}
    for key in allowed_scalar:
        val = raw.get(key)
        if val is not None and isinstance(val, str | int | bool):
            out[key] = val[:40] if isinstance(val, str) else val
    risk_val = raw.get("risk")
    if isinstance(risk_val, str) and risk_val in {"safe", "destructive"}:
        out["risk"] = risk_val
    btn_val = raw.get("button")
    if isinstance(btn_val, str) and btn_val in MOUSE_BUTTONS and btn_val != "left":
        out["button"] = btn_val
    keys = raw.get("keys")
    if isinstance(keys, list):
        out["keys"] = [str(k)[:24] for k in keys[:6]]
    kind = out.get("kind")
    if kind != "type_text":
        sval = raw.get("label")
        if isinstance(sval, str) and sval.strip():
            out["label"] = sval.strip()[:80]
    if kind == "open_app":
        aval = raw.get("app")
        if isinstance(aval, str) and aval.strip():
            out["app"] = aval.strip()[:80]
    return out
