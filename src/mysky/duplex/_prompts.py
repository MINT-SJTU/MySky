"""Shared non-transport prompt formatting and action-parsing helpers for full-duplex planners."""

from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import replace
from typing import Any

from ..protocol import (
    DEFAULT_AX_TREE_HEADER,
    DesktopAction,
    FrameRecord,
    NormCoord,
    ProtocolError,
    format_platform_os_label,
    format_target_os_line,
    parse_action_payload,
    sanitize_ax_tree_for_prompt,
)
from ..providers.base import TurnContext
from ..providers.openai_compat import openai_compat_system_prompt
from ..skydive_dsl import (
    SKYDIVE_AX_TREE_HEADER,
    build_skydive_user_prompt,
    format_history_entry_skydive,
    format_unchanged_action_warning,
    last_mutating_action_unchanged,
    parse_skydive_to_desktop_action,
    receipt_unchanged,
    skydive_system_prompt,
)

_NON_MUTATING_RECEIPT_KINDS: frozenset[str] = frozenset({"wait", "annotate", "noop", "done", "ask"})


def _ax_tree_state_key(window_title: str, cleaned_ax: str) -> str:
    if not cleaned_ax:
        return ""
    payload = f"{window_title}\x00{cleaned_ax}".encode("utf-8", errors="replace")
    return hashlib.sha256(payload).hexdigest()


def _format_duplex_ax_tree(ax_tree: str, *, skydive_17: bool) -> str:
    cleaned = sanitize_ax_tree_for_prompt(ax_tree)
    if not cleaned:
        return ""
    header = SKYDIVE_AX_TREE_HEADER if skydive_17 else DEFAULT_AX_TREE_HEADER
    return f"{header}\n{cleaned}"


def _format_target_os_line(platform_os: str) -> str:
    return format_target_os_line(platform_os)


def _has_succeeded_mutating_history(history: tuple[dict[str, Any], ...]) -> bool:
    """Return True when `history` already records at least one effective mutating action."""
    for item in history:
        if not isinstance(item, dict) or item.get("ok") is not True:
            continue
        if receipt_unchanged(item):
            continue
        action = item.get("action")
        if isinstance(action, dict):
            kind = str(action.get("kind") or "").strip().lower()
        elif isinstance(action, str):
            kind = action.strip().split(" ", 1)[0].lower()
        else:
            continue
        if kind and kind not in _NON_MUTATING_RECEIPT_KINDS:
            return True
    return False


def duplex_system_prompt(*, skydive_17: bool, platform_os: str = "") -> str:
    """Return the exact OS-appropriate system prompt for the active duplex action format."""
    if skydive_17:
        return skydive_system_prompt(platform_os)
    return openai_compat_system_prompt(platform_os)


def format_duplex_user_turn(
    ctx: TurnContext,
    effective_goal: str,
    *,
    skydive_17: bool,
    omit_ax_tree: bool = False,
) -> str:
    """Format the full Turn-1 (or ephemeral) user prompt for a full-duplex planner."""
    suppress_ax = omit_ax_tree or format_platform_os_label(ctx.platform_os) == "Windows"
    ax_source = "" if suppress_ax else ctx.frame.ax_tree
    if skydive_17:
        return build_skydive_user_prompt(
            goal=effective_goal,
            step=ctx.step,
            window_title=ctx.frame.window_title or "unknown",
            platform_os=ctx.platform_os,
            steering_text=ctx.steering_text,
            extra_instructions=ctx.extra_instructions,
            ax_tree=ax_source,
            history=ctx.history,
            passive_frame=ctx.passive_frame,
            has_progress=_has_succeeded_mutating_history(ctx.history),
            suppress_unchanged_warning=ctx.suppress_unchanged_warning,
            streaming_partial=ctx.streaming_partial,
        )
    if ctx.streaming_partial:
        lines = [
            f"Goal: {effective_goal}",
            f"Step: {ctx.step}",
            f"Foreground window: {ctx.frame.window_title or 'unknown'}",
        ]
        os_line = _format_target_os_line(ctx.platform_os)
        if os_line:
            lines.append(os_line)
        if ctx.extra_instructions:
            lines.append(f"Constraints: {ctx.extra_instructions}")
        if not suppress_ax:
            ax_block = _format_duplex_ax_tree(ax_source, skydive_17=False)
            if ax_block:
                lines.append(ax_block)
        if ctx.history:
            lines.append(
                f"Recent receipts: {json.dumps(list(ctx.history[-4:]), ensure_ascii=False)}"
            )
        lines.append(f"[Live streaming speech — user is STILL speaking]: {effective_goal}")
        lines.append(
            "The user has NOT finished speaking yet. If the spoken fragment is still "
            "incomplete, ambiguous, or only a pause/negation without a concrete target, "
            'emit {"action":"wait","duration_ms":500,"reason":"incomplete_speech"} to wait '
            "and keep listening. ONLY if a clear, unambiguous, non-destructive target action "
            "is already named in the partial speech, emit that single JSON action object now."
        )
        return "\n".join(lines)
    steering = ctx.steering_text.strip()
    is_passive_only = ctx.passive_frame and not steering
    lines = [
        f"Goal: {effective_goal}",
        f"Step: {ctx.step}",
        f"Foreground window: {ctx.frame.window_title or 'unknown'}",
    ]
    os_line = _format_target_os_line(ctx.platform_os)
    if os_line:
        lines.append(os_line)
    if steering:
        lines.append(f"[Live user steering]: {steering}")
    if ctx.extra_instructions:
        lines.append(f"Constraints: {ctx.extra_instructions}")
    if not is_passive_only and not suppress_ax:
        ax_block = _format_duplex_ax_tree(ax_source, skydive_17=False)
        if ax_block:
            lines.append(ax_block)
    if ctx.history:
        lines.append(f"Recent receipts: {json.dumps(list(ctx.history[-4:]), ensure_ascii=False)}")
    unchanged_last = not ctx.suppress_unchanged_warning and last_mutating_action_unchanged(
        ctx.history
    )
    if not is_passive_only and (steering or (ctx.step >= 1 and effective_goal.strip())):
        if steering:
            lines.append(
                "Action required: follow the [Live user steering] instruction immediately. "
                "Do NOT output <|silent|>."
            )
        elif unchanged_last:
            lines.append(
                "Warning: the last action produced NO screen or foreground window change. "
                "Check Foreground window and focus/activate the target app (click its visible "
                "window or use open_app) instead of repeating wait."
            )
        elif not _has_succeeded_mutating_history(ctx.history):
            os_label = format_platform_os_label(ctx.platform_os)
            if os_label == "Windows":
                app_hint = (
                    "Windows app name such as Notepad/Calculator/Chrome/Edge/Explorer "
                    "or https://... URL"
                )
            elif os_label == "Linux":
                app_hint = "desktop app name or https://... URL"
            else:
                app_hint = "canonical macOS app name or https://... URL"
            lines.append(
                "Action required: no mutating action has succeeded yet for this explicit user "
                "goal. Do NOT output <|silent|>. Verify Foreground window before sending "
                f"shortcuts (visible != focused); use open_app ({app_hint}) or click the "
                "visible target window to launch/focus it first."
            )
        else:
            lines.append(
                "Verify Recent receipts against the full Goal: if the goal is already visibly "
                'complete on screen, emit {"action":"done"} immediately instead of repeating '
                "wait; otherwise execute the next step now."
            )
    return "\n".join(lines)


def format_duplex_delta_turn(
    ctx: TurnContext,
    effective_goal: str,
    *,
    skydive_17: bool,
    last_goal: str = "",
    omit_ax_tree: bool = False,
) -> str:
    """Format an incremental Turn-2+ delta user prompt for a persistent full-duplex session."""
    # `last_goal` is retained in signature for caller compatibility; always anchor `Goal:`.
    _ = last_goal
    steering = ctx.steering_text.strip()
    if ctx.passive_frame and not steering:
        return ""
    lines: list[str] = []
    cleaned_goal = effective_goal.strip()
    if cleaned_goal:
        lines.append(f"Goal: {effective_goal}")
    lines.append(f"Step: {ctx.step}")
    lines.append(f"Foreground window: {ctx.frame.window_title or 'unknown'}")
    os_line = _format_target_os_line(ctx.platform_os)
    if os_line:
        lines.append(os_line)
    if steering:
        lines.append(f"[Live user steering]: {steering}")
        lines.append(
            "Action required: follow the [Live user steering] instruction immediately. "
            "Do NOT output <|silent|>."
        )
    if ctx.extra_instructions:
        lines.append(f"Constraints: {ctx.extra_instructions}")
    suppress_ax = omit_ax_tree or format_platform_os_label(ctx.platform_os) == "Windows"
    if not suppress_ax:
        ax_block = _format_duplex_ax_tree(ctx.frame.ax_tree, skydive_17=skydive_17)
        if ax_block:
            lines.append(ax_block)
    if ctx.history:
        if skydive_17:
            lines.append(
                "Recent command: "
                f"{format_history_entry_skydive(ctx.history[-1], platform_os=ctx.platform_os)}"
            )
        else:
            lines.append(f"Recent receipt: {json.dumps(ctx.history[-1], ensure_ascii=False)}")
    unchanged_last = not ctx.suppress_unchanged_warning and last_mutating_action_unchanged(
        ctx.history
    )
    if not steering and unchanged_last:
        if skydive_17:
            lines.append(format_unchanged_action_warning(ctx.platform_os))
        else:
            lines.append(
                "Warning: the last action produced NO screen or foreground window change. "
                "Check Foreground window and focus/activate the target app (click its visible "
                "window or use open_app) instead of repeating wait."
            )
    elif not steering and (ctx.history or ctx.step >= 2):
        if skydive_17:
            lines.append(
                "If the goal is already visibly complete on screen, emit `stop` immediately "
                "(do NOT repeat `sleep`/`wait`)."
            )
        else:
            lines.append(
                "If the goal is already visibly complete on screen, emit "
                '{"action":"done"} immediately instead of repeating wait.'
            )
    return "\n".join(lines)


def parse_duplex_action(
    cleaned_text: str,
    *,
    skydive_17: bool,
    platform_os: str,
    initial_pos: NormCoord | None = None,
) -> DesktopAction:
    if skydive_17:
        return parse_skydive_to_desktop_action(
            cleaned_text,
            platform_os=platform_os,
            initial_pos=initial_pos,
        )
    return parse_action_payload(cleaned_text)


def duplex_parse_retry_note(exc: ProtocolError, *, skydive_17: bool) -> str:
    if skydive_17:
        return (
            f"Previous output failed Skydive-17 validation ({exc}). "
            "Output ONLY valid Skydive-17 command line(s) (or `stop` if done)."
        )
    return (
        f"Previous output failed schema validation ({exc}). "
        "Output ONLY one valid mysky.v1 JSON action object."
    )


def build_retry_ctx(ctx: TurnContext, *, retry_note: str) -> TurnContext:
    extra = f"{ctx.extra_instructions}\n{retry_note}".strip()
    return replace(ctx, extra_instructions=extra)


def frame_digest_and_b64(frame: FrameRecord) -> tuple[str, str]:
    digest = frame.digest.strip() or hashlib.sha256(frame.jpeg_bytes).hexdigest()[:16]
    return digest, base64.b64encode(frame.jpeg_bytes).decode("ascii")
