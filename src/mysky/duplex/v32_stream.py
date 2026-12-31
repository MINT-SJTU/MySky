"""Wire rendering and decision parsing for the optional v32-stream/1 protocol."""

from __future__ import annotations

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ..protocol import ActionKind, DesktopAction, HeldPointer, NormCoord, ProtocolError
from ..providers.base import TurnContext
from ..skydive_dsl import (
    SkydiveProgram,
    SkydiveVerb,
    parse_skydive_program,
    parse_skydive_to_desktop_action,
)

ALLOWED_MODES: frozenset[str] = frozenset({"active", "passive", "live", "final"})
ALLOWED_V32_MEMO_TAGS: frozenset[str] = frozenset({"READ", "UPDATE"})
V32_MEMO_MAX_TOKENS: int = 32
V32_MEMO_MAX_CHARS: int = 145


BASE_RESERVED_TOKENS: tuple[str, ...] = (
    "<|silent|>",
    "<|respond|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
    "<|image_pad|>",
    "<|video_pad|>",
    "<|vision_start|>",
    "<|vision_end|>",
    "<|object_ref_start|>",
    "<|object_ref_end|>",
    "<|box_start|>",
    "<|box_end|>",
    "<|quad_start|>",
    "<|quad_end|>",
    "<|fim_prefix|>",
    "<|fim_middle|>",
    "<|fim_suffix|>",
    "<|audio_pad|>",
    "<|audio_start|>",
    "<|audio_end|>",
    "<think>",
    "</think>",
)


def derive_reserved_tokens(tokenizer: Any | None = None) -> tuple[str, ...]:
    """Derive complete reserved/special token set from frozen tokenizer + base VL/ChatML markers."""
    found: set[str] = set(BASE_RESERVED_TOKENS)
    if tokenizer is not None:
        for attr in ("all_special_tokens", "additional_special_tokens"):
            vals = getattr(tokenizer, attr, None)
            if isinstance(vals, list | tuple | set):
                for tok in vals:
                    if isinstance(tok, str) and len(tok) >= 3:
                        found.add(tok)
        added = getattr(tokenizer, "added_tokens_decoder", None)
        if isinstance(added, dict):
            for tok_obj in added.values():
                content = getattr(tok_obj, "content", None)
                is_special = getattr(tok_obj, "special", False)
                if is_special and isinstance(content, str) and len(content) >= 3:
                    found.add(content)
    return tuple(sorted(found, key=lambda s: (-len(s), s)))


def normalize_os_enum(platform_os: str) -> str:
    low = (platform_os or "").strip().lower()
    if low in {"darwin", "macos", "mac", "osx"}:
        return "darwin"
    if low in {"windows", "win", "win32", "win64"}:
        return "windows"
    if low in {"linux", "ubuntu", "debian", "fedora"}:
        return "linux"
    raise ProtocolError(f"Invalid platform_os enum {platform_os!r}; expected darwin|linux|windows")


def _compact_safe_json(value: Any) -> str:
    """Compact sorted-key UTF-8 JSON with `<`, `>`, `|` escaped as \\u003c/\\u003e/\\u007c (losslessly reversible via json.loads)."""
    s = json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"))
    return s.replace("<", "\\u003c").replace(">", "\\u003e").replace("|", "\\u007c")


_V32_STREAM_RULES = """You are MySky (v32-stream/1), a real-time full-duplex desktop control agent.
Output ONLY raw Skydive-17 command line(s) prefixed by `<|respond|>` (optionally preceded by at most ONE single-line structured memory note `memo [READ] k=v | ...` or `memo [UPDATE] k=v (replaces old)`), OR standalone `<|silent|>` — with zero prose and zero code fences.

Modes & Control Semantics (STRICT — NO KEYWORD SHORTCUTS, DECIDE FROM SEMANTICS + SCREEN):
- `Mode: passive`: Monitoring screen without active user speech. Emit `<|silent|>` unless a visible foreground condition explicitly requires action for the active `Goal`.
- `Mode: live`: User is STILL speaking (`[Live speech stream (speaking...)]: ...`, optionally preceded by `Pending live speech: [...]` holding earlier still-open unfinalized partial segments in capture order).
  * Emit `<|respond|><safe atomic action>` if the arrived speech + screen already specify an unambiguous, authorized next step.
  * Emit `<|silent|>` if the spoken fragment is incomplete/ambiguous OR if previously spoken steps are already finished while the user is still speaking.
  * Emit `<|respond|>hangup` immediately if the user semantically cancels/aborts the task.
  * NEVER emit `stop` (task completion) in `Mode: live`.
  * NEVER promote unfinalized spoken fragments (`Pending live speech:` or `[Live speech stream (speaking...)]:`) into `Pending speech:`, `Goal`, committed history, or persistent `memo`.
- `Mode: final`: A speech segment just finalized (`[User speech]: ...`).
  * Act on valid new/continued/redirected goals; emit `memo [UPDATE] k=v (replaces old)` when superseding a memorized fact.
  * Emit `<|respond|>hangup` on semantic task cancellation.
  * Emit `<|respond|>inspect` to ignore non-instruction background chatter without altering `Goal`.
  * Emit `<|silent|>` ONLY if the finalized segment is clearly unfinished and needs the next spoken clause (`Pending speech:` will retain it).
  * Emit `<|respond|>stop` ONLY when the entire `Goal` is visibly completed on screen with no pending confirmation or unresolved failure.
- `Mode: active`: Executing reconciled `Goal` steps. Act toward completion, emit `stop` once visibly complete, or `hangup` if cancelled.
- Confirmation cards (non-terminal): Before any destructive or irreversible action, emit standalone `confirm MS X,Y : <short reason>`. To withdraw a `Pending confirmation:` card when user declines/changes mind, emit standalone `confirm cancel`. NEVER combine `memo` with `confirm` or `confirm cancel`.

Memory (optional, sparse — v32-stream/1):
- At most ONE single line before your atomic action: `memo [READ] k=v | ...` (only durable visible facts NOT in `Goal` needed after frame eviction) or `memo [UPDATE] k=v (replaces old)` (MUST include `(replaces old)`).
- Every `|`-separated segment must use `key=value`; hard limit <= 32 tokens and <= 145 chars; never record unexecuted actions as completed.

OS Shortcuts: On `darwin`, use `cmd` (NEVER `ctrl`) for app/browser shortcuts; on `linux`/`windows`, use `ctrl`.
Commands (17 primitives + <|silent|>):
move X,Y [SPEED] | move +DX,-DY [SPEED] | click [left|right] | drag | scroll DY[,DX] | angle DEGREES | press <KEY|CHAR> | hold <KEY> | release | text <RAW_SINGLE_LINE_UTF8> | hotkey <SYMBOLIC_NAME> | sleep [MS] | wait TIMESTAMP | confirm MS X,Y [: TEXT] | confirm cancel | inspect | stop | hangup | <|silent|>"""


def v32_stream_system_prompt(platform_os: str) -> str:
    os_enum = normalize_os_enum(platform_os)
    return f"{_V32_STREAM_RULES}\nTarget platform: {os_enum}"


@dataclass(frozen=True)
class ReconciledReceipt:
    """The previous reconciled desktop attempt."""

    step: int
    action: str
    status: str  # "ok" | "failed" | "unknown"
    effect: str  # "changed" | "unchanged" | "unknown"
    arg: str = ""

    def to_canonical_dict(self) -> dict[str, Any]:
        if self.status not in {"ok", "failed", "unknown"}:
            raise ProtocolError(
                f"Invalid receipt status: {self.status!r} (expected ok|failed|unknown)"
            )
        if self.effect not in {"changed", "unchanged", "unknown"}:
            raise ProtocolError(
                f"Invalid receipt effect: {self.effect!r} (expected changed|unchanged|unknown)"
            )
        return {
            "action": self.action,
            "arg": self.arg,
            "effect": self.effect,
            "status": self.status,
            "step": int(self.step),
        }


@dataclass(frozen=True)
class PendingConfirmView:
    card_id: str
    window: str
    action_summary: str
    reason: str
    bound_action_digest: str = ""
    target: tuple[int, int] | None = None
    display_rev: int = 0
    created_ts_ms: int = 0
    expires_at_ms: int = 0

    def to_canonical_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "action_summary": self.action_summary,
            "reason": self.reason,
            "window": self.window,
        }
        if self.target is not None:
            d["target"] = [int(self.target[0]), int(self.target[1])]
        return d


@dataclass(frozen=True)
class ObservationView:
    mode: str  # "active" | "passive" | "live" | "final"
    step: int  # 0-based count of reconciled desktop attempts
    foreground_window: str
    platform_os: str
    has_image: bool = True
    goal_chain: tuple[str, ...] = ()
    constraints: str = ""
    pending_speech: tuple[str, ...] = ()
    live_speech: str | None = None
    final_speech: str | None = None
    pending_confirmation: PendingConfirmView | None = None
    recent_command: ReconciledReceipt | None = None
    pending_live_speech: tuple[str, ...] = ()
    held_pointer: HeldPointer | None = None


@dataclass(frozen=True)
class V32TurnContext(TurnContext):
    """`TurnContext` extended with v32-stream/1 pending confirmation and speech buffers."""

    pending_confirmation: PendingConfirmView | None = None
    pending_speech: tuple[str, ...] = ()
    pending_live_speech: tuple[str, ...] = ()
    held_pointer: HeldPointer | None = None


def render_v32_observation(
    observation: ObservationView,
    *,
    reserved_tokens: Sequence[str] = BASE_RESERVED_TOKENS,
    include_image_placeholder: bool = True,
) -> str:
    """Render one complete v32 observation.

    Invariants:
      - UTF-8, LF only, no BOM, no trailing newline.
      - Fixed field order; dynamic values serialized as compact sorted-key JSON with `< > |` escaped.
      - `<image>` placeholder emitted ONLY by this structured renderer when `has_image and include_image_placeholder`.
      - Zero reserved tokens anywhere in dynamic text lines.
    """

    if observation.mode not in ALLOWED_MODES:
        raise ProtocolError(
            f"Invalid Mode {observation.mode!r}; expected one of {sorted(ALLOWED_MODES)}"
        )
    if observation.step < 0:
        raise ProtocolError(f"Step must be >= 0, got {observation.step}")
    os_enum = normalize_os_enum(observation.platform_os)

    if not isinstance(observation.pending_live_speech, tuple):
        raise ProtocolError(
            f"`pending_live_speech` must be tuple[str, ...], got {type(observation.pending_live_speech).__name__}"
        )
    if not all(isinstance(item, str) for item in observation.pending_live_speech):
        raise ProtocolError("Every element of `pending_live_speech` must be str")
    if observation.mode != "live" and len(observation.pending_live_speech) > 0:
        raise ProtocolError(f"Mode {observation.mode!r} forbids non-empty `pending_live_speech`")

    if observation.mode == "live":
        if not isinstance(observation.live_speech, str) or not observation.live_speech.strip():
            raise ProtocolError("Mode 'live' requires non-empty `live_speech`")
        if observation.final_speech is not None:
            raise ProtocolError("Mode 'live' forbids `final_speech`")
    elif observation.mode == "final":
        if not isinstance(observation.final_speech, str) or not observation.final_speech.strip():
            raise ProtocolError("Mode 'final' requires non-empty `final_speech`")
        if observation.live_speech is not None:
            raise ProtocolError("Mode 'final' forbids `live_speech`")
    elif observation.live_speech is not None or observation.final_speech is not None:
        raise ProtocolError(f"Mode {observation.mode!r} forbids live/final speech lines")

    if observation.held_pointer is not None and not isinstance(
        observation.held_pointer, HeldPointer
    ):
        raise ProtocolError(
            f"`held_pointer` must be HeldPointer or None, got {type(observation.held_pointer).__name__}"
        )

    lines: list[str] = []
    if observation.has_image and include_image_placeholder:
        lines.append("<image>")
    lines.append(f"Mode: {observation.mode}")
    clean_goals = [g for g in observation.goal_chain if isinstance(g, str) and g.strip()]
    if clean_goals:
        lines.append(f"Goal: {_compact_safe_json(clean_goals)}")
    lines.append(f"Step: {int(observation.step)}")
    win = (observation.foreground_window or "unknown").strip() or "unknown"
    lines.append(f"Foreground window: {_compact_safe_json(win)}")
    lines.append(f"Target OS: {_compact_safe_json(os_enum)}")
    if observation.constraints.strip():
        lines.append(f"Constraints: {_compact_safe_json(observation.constraints.strip())}")
    clean_pending = [p for p in observation.pending_speech if isinstance(p, str) and p.strip()]
    if clean_pending:
        lines.append(f"Pending speech: {_compact_safe_json(clean_pending)}")
    if observation.mode == "live":
        clean_pending_live = [p for p in observation.pending_live_speech if p.strip()]
        if clean_pending_live:
            lines.append(f"Pending live speech: {_compact_safe_json(clean_pending_live)}")
        assert observation.live_speech is not None
        lines.append(
            f"[Live speech stream (speaking...)]: {_compact_safe_json(observation.live_speech)}"
        )
    elif observation.mode == "final":
        assert observation.final_speech is not None
        lines.append(f"[User speech]: {_compact_safe_json(observation.final_speech)}")
    if observation.held_pointer is not None:
        lines.append(f"Held pointer: {_compact_safe_json(observation.held_pointer.to_dict())}")
    if observation.pending_confirmation is not None:
        lines.append(
            f"Pending confirmation: {_compact_safe_json(observation.pending_confirmation.to_canonical_dict())}"
        )
    if observation.recent_command is not None:
        lines.append(
            f"Recent command: {_compact_safe_json(observation.recent_command.to_canonical_dict())}"
        )

    rendered = "\n".join(lines)
    body_check = rendered.removeprefix("<image>\n")
    for tok in reserved_tokens:
        if tok in body_check:
            raise ProtocolError(f"Reserved token {tok!r} leaked into rendered prompt body")
    if "\r" in rendered or rendered.endswith("\n"):
        raise ProtocolError("Rendered prompt violated LF-only / no-trailing-newline invariant")
    return rendered


_MEMO_LINE_RE = re.compile(r"^memo \[(?P<tag>[A-Z]+)\] (?P<body>.+)$")
_ANY_MEMO_PREFIX_RE = re.compile(r"^memo(?:\s|$)", re.IGNORECASE)
_KV_CLAUSE_RE = re.compile(r"^[A-Za-z0-9_.\-\u4e00-\u9fff/ ]{1,32}=\S.{0,110}$")
_UPDATE_REPLACES_RE = re.compile(r"\(replaces\s+[^()\s][^()]*\)", re.IGNORECASE)
_LONG_DIGIT_RUN_RE = re.compile(r"\d{25,}")
_BOILERPLATE_IN_MEMO = (
    "let me ",
    "i need to ",
    "i should ",
    "i will ",
    "next step",
    "looking at the screen",
    "now let's",
    "the user wants",
    "based on the screenshot",
)
_PRIVILEGED_IN_MEMO = ("bad_student", "teacher_recovery", "oracle", "grader", "benchmark")
_PRE_ACTION_DONE_RE = re.compile(
    r"\b(already\s+saved|file\s+saved|saved\s+successfully|exported\s+successfully|"
    r"wrote\s+file|already\s+written|already\s+deleted|submitted\s+successfully)\b",
    re.IGNORECASE,
)
_DANGLING_TAIL_RE = re.compile(r"(=|,|;|：|，|；|:|\.|->|\||/|\\|\(|\{|\[|\+|-|—|_)$")
_UNSAFE_RAW_SCREEN_RES_RE = re.compile(
    r"\b(screen|display|monitor|resolution)\s*[:=]?\s*\d{3,4}\s*[x×]\s*\d{3,4}\b",
    re.IGNORECASE,
)
_CTRL_APP_KEYS = frozenset({"t", "l", "a", "c", "v", "w", "s", "z", "f", "n", "r"})


@dataclass(frozen=True)
class ParsedV32Decision:
    decision_kind: str
    memo_tag: str | None
    memo_body: str | None
    memo_line: str | None
    memo_tokens: int
    action_body: str
    desktop_action: DesktopAction | None
    confirm_reason: str = ""
    confirm_target: tuple[int, int] | None = None
    confirm_timeout_ms: int = 3000


def _check_balanced_delimiters(text: str) -> bool:
    pairs = {"(": ")", "[": "]", "{": "}"}
    closing = {")": "(", "]": "[", "}": "{"}
    stack: list[str] = []
    for ch in text:
        if ch in pairs:
            stack.append(ch)
        elif ch in closing:
            if not stack or stack[-1] != closing[ch]:
                return False
            stack.pop()
    return (not stack) and (text.count('"') % 2 == 0)


def _validate_memo_line(
    raw_line: str,
    *,
    tokenizer: Any | None,
    reserved_tokens: Sequence[str],
    action_is_stop: bool = False,
) -> tuple[str, str, int]:
    if any(ord(ch) < 32 for ch in raw_line):
        raise ProtocolError(f"Control character forbidden in memo: {raw_line!r}")
    if raw_line != raw_line.rstrip(" "):
        raise ProtocolError(f"Trailing whitespace forbidden in memo: {raw_line!r}")
    if not raw_line.startswith("memo "):
        raise ProtocolError(f"Memo must start with exact lowercase 'memo ': {raw_line!r}")
    m = _MEMO_LINE_RE.match(raw_line)
    if not m:
        raise ProtocolError(f"Malformed memo header: {raw_line!r}")
    tag, body = m.group("tag"), m.group("body").strip()
    if tag not in ALLOWED_V32_MEMO_TAGS:
        raise ProtocolError(f"Disallowed memo tag [{tag}]")
    if not body:
        raise ProtocolError("Empty memo body")
    if _LONG_DIGIT_RUN_RE.search(body):
        raise ProtocolError("Abnormally long digit run forbidden in memo")
    if tag == "UPDATE" and not _UPDATE_REPLACES_RE.search(body):
        raise ProtocolError("memo [UPDATE] must include `(replaces <old>)`")
    segments = [seg.strip() for seg in body.split("|")]
    if any(not seg for seg in segments):
        raise ProtocolError("Empty `|` segment in memo")
    for seg in segments:
        if not _KV_CLAUSE_RE.match(seg):
            raise ProtocolError(f"Memo segment must match key=value, got {seg!r}")
        if _DANGLING_TAIL_RE.search(seg):
            raise ProtocolError(f"Dangling tail token in memo segment: {seg!r}")
        if not _check_balanced_delimiters(seg):
            raise ProtocolError(f"Unbalanced delimiters in memo segment: {seg!r}")
    low = raw_line.lower()
    for tok in reserved_tokens:
        if tok in raw_line or tok.lower() in low:
            raise ProtocolError(f"Reserved token {tok!r} forbidden inside memo")
    for priv in _PRIVILEGED_IN_MEMO:
        if priv in low:
            raise ProtocolError(f"Privileged marker {priv!r} forbidden inside memo")
    for bp in _BOILERPLATE_IN_MEMO:
        if bp in low:
            raise ProtocolError(f"Boilerplate phrase {bp!r} forbidden inside memo")
    if _UNSAFE_RAW_SCREEN_RES_RE.search(raw_line):
        raise ProtocolError("Raw screen resolution forbidden inside memo")
    if len(raw_line) > V32_MEMO_MAX_CHARS:
        raise ProtocolError(f"Memo exceeds {V32_MEMO_MAX_CHARS} chars ({len(raw_line)})")
    if not action_is_stop and _PRE_ACTION_DONE_RE.search(body):
        raise ProtocolError("Pre-action memo claims completion before action executed")
    if tokenizer is None:
        raise ProtocolError(
            "Exact matching tokenizer required for memo validation (fail-closed when None)"
        )
    tok_count = len(tokenizer.encode(raw_line, add_special_tokens=False))
    if tok_count > V32_MEMO_MAX_TOKENS:
        raise ProtocolError(f"Memo exceeds {V32_MEMO_MAX_TOKENS} tokens (got {tok_count})")
    return tag, body, tok_count


def _check_os_shortcuts(prog: SkydiveProgram, os_enum: str) -> None:
    held: set[str] = set()
    for cmd in prog.commands:
        if cmd.verb is SkydiveVerb.HOLD:
            k = (cmd.key or "").lower()
            held.add(k)
            if os_enum in {"windows", "linux"} and k == "cmd":
                raise ProtocolError(f"{os_enum} action must not use `hold cmd`")
        elif cmd.verb is SkydiveVerb.PRESS:
            k = (cmd.key or "").lower()
            if os_enum == "darwin" and "ctrl" in held and k in _CTRL_APP_KEYS:
                raise ProtocolError(f"darwin app shortcut must use `cmd+{k}`, not `ctrl+{k}`")
        elif cmd.verb is SkydiveVerb.RELEASE:
            held.clear()


_CONTROL_KINDS = {
    SkydiveVerb.STOP: "stop",
    SkydiveVerb.HANGUP: "hangup",
    SkydiveVerb.CONFIRM: "confirm",
    SkydiveVerb.CONFIRM_CANCEL: "confirm_cancel",
    SkydiveVerb.INSPECT: "inspect",
}


def parse_v32_stream_output(
    raw_text: str,
    *,
    mode: str,
    platform_os: str,
    stopped_on_silent: bool = False,
    tokenizer: Any | None = None,
    reserved_tokens: Sequence[str] | None = None,
    initial_pos: NormCoord | None = None,
    require_duplex_token: bool = True,
) -> ParsedV32Decision:
    """Validate framing before parsing the optional memo and one atomic decision."""
    if mode not in ALLOWED_MODES:
        raise ProtocolError(f"Invalid mode {mode!r}")
    os_enum = normalize_os_enum(platform_os)
    if not isinstance(raw_text, str) or any(ord(ch) < 32 and ch != "\n" for ch in raw_text):
        raise ProtocolError("Expected output text without control characters")
    if raw_text in {"<|silent|>", "<|silent|><|im_end|>"} or (stopped_on_silent and not raw_text):
        return ParsedV32Decision("silent", None, None, None, 0, "", None)
    if stopped_on_silent:
        raise ProtocolError("Non-silent payload with silent stop reason")

    payload = raw_text.strip()
    if require_duplex_token:
        if not payload.startswith("<|respond|>"):
            raise ProtocolError("Expected <|respond|> before command")
        payload = payload.removeprefix("<|respond|>")
    if reserved_tokens is None:
        reserved_tokens = derive_reserved_tokens(tokenizer)
    if any(token in payload for token in reserved_tokens):
        raise ProtocolError("Reserved token in payload")

    lines = [line for line in payload.splitlines() if line.strip()]
    memo = lines.pop(0) if lines and _ANY_MEMO_PREFIX_RE.match(lines[0]) else None
    if not lines or any(_ANY_MEMO_PREFIX_RE.match(line.strip()) for line in lines):
        raise ProtocolError("Expected one action with at most one leading memo")
    body = "\n".join(line.strip() for line in lines)
    program = parse_skydive_program(body, allow_open_drag=True)
    non_sleep = [c for c in program.commands if c.verb is not SkydiveVerb.SLEEP]
    control = next((c for c in non_sleep if c.verb in _CONTROL_KINDS), None)
    kind = "action"
    if control is not None:
        if len(non_sleep) != 1:
            raise ProtocolError("Control must be the sole non-sleep command")
        kind = _CONTROL_KINDS[control.verb]
        if kind == "stop" and mode not in {"active", "final"}:
            raise ProtocolError("stop requires active or final mode")
        if kind == "inspect" and mode != "final":
            raise ProtocolError("inspect requires final mode")

    tag = memo_body = None
    tokens = 0
    if memo is not None:
        if mode == "live" or kind not in {"action", "stop"}:
            raise ProtocolError(f"Memo forbidden for {kind} in {mode} mode")
        tag, memo_body, tokens = _validate_memo_line(
            memo,
            tokenizer=tokenizer,
            reserved_tokens=reserved_tokens,
            action_is_stop=kind == "stop",
        )

    if control is not None:
        if control.verb is SkydiveVerb.CONFIRM:
            assert control.x is not None and control.y is not None
            m_ms = re.match(r"^confirm\s+(\d+)\b", body.strip(), re.IGNORECASE)
            timeout_ms = int(m_ms.group(1)) if m_ms else 3000
            if timeout_ms <= 0:
                raise ProtocolError(f"Confirm timeout_ms must be > 0, got {timeout_ms}")
            return ParsedV32Decision(
                kind,
                None,
                None,
                None,
                0,
                body,
                None,
                confirm_reason=control.text.strip(),
                confirm_target=(control.x, control.y),
                confirm_timeout_ms=timeout_ms,
            )
        return ParsedV32Decision(kind, tag, memo_body, memo, tokens, body, None)

    action = parse_skydive_to_desktop_action(body, platform_os=os_enum, initial_pos=initial_pos)
    if action.kind is ActionKind.NOOP and action.reason == "skydive_release":
        action = DesktopAction(kind=ActionKind.RELEASE, risk=action.risk, label=action.label)
    if any(c.verb is SkydiveVerb.TEXT for c in non_sleep) and action.kind not in {
        ActionKind.TYPE_TEXT,
        ActionKind.OPEN_APP,
    }:
        raise ProtocolError("Compound text would be truncated")
    if (
        action.kind is ActionKind.TYPE_TEXT
        and non_sleep
        and non_sleep[-1].verb is SkydiveVerb.PRESS
        and non_sleep[-1].key.lower() in {"enter", "return"}
    ):
        raise ProtocolError("Trailing enter would be swallowed by type_text")
    _check_os_shortcuts(program, os_enum)
    return ParsedV32Decision(kind, tag, memo_body, memo, tokens, body, action)


def v32_decision_to_desktop_action(decision: ParsedV32Decision) -> DesktopAction:
    kind = decision.decision_kind
    if kind == "action" and decision.desktop_action is not None:
        return decision.desktop_action
    if kind == "silent":
        return DesktopAction(ActionKind.NOOP, reason="duplex_silent_gate")
    if kind in {"stop", "hangup"}:
        return DesktopAction(ActionKind.DONE, reason=f"skydive_{kind}")
    if kind in {"inspect", "confirm_cancel"}:
        return DesktopAction(ActionKind.NOOP, reason=f"skydive_{kind}")
    if kind == "confirm":
        return DesktopAction(
            ActionKind.ASK,
            target=NormCoord(*decision.confirm_target) if decision.confirm_target else None,
            reason=decision.confirm_reason or "Confirmation required",
            duration_ms=decision.confirm_timeout_ms,
            label="v32_confirm",
        )
    raise ProtocolError("Missing or invalid v32 decision")


def v32_control(action: DesktopAction) -> str | None:
    """Return the v32 control kind for `action`, or `None` for normal desktop actions."""
    if action.kind is ActionKind.ASK and action.label == "v32_confirm":
        return "confirm"
    reason = (action.reason or "").strip().lower()
    if action.kind is ActionKind.DONE and reason == "skydive_hangup":
        return "hangup"
    if action.kind is ActionKind.NOOP:
        if reason == "skydive_confirm_cancel":
            return "confirm_cancel"
        if reason == "skydive_inspect":
            return "inspect"
        if reason == "skydive_pending_speech":
            return "pending_speech"
    return None


def compute_canonical_action_arg(decision: ParsedV32Decision) -> str:
    return _action_arg(decision.desktop_action) if decision.desktop_action else ""


def _action_arg(action: DesktopAction) -> str:
    if action.kind in {ActionKind.TYPE_TEXT, ActionKind.OPEN_APP}:
        return action.text
    if action.kind is ActionKind.HOTKEY:
        return "+".join(action.keys)
    if action.kind is ActionKind.DRAG_START and action.end_target is not None:
        return f"{action.end_target.x},{action.end_target.y}"
    if action.target is not None:
        return f"{action.target.x},{action.target.y}"
    if action.kind is ActionKind.SCROLL:
        return f"{action.delta_y},{action.delta_x}"
    return ""


_ACTION_NAMES = frozenset(k.value for k in ActionKind)
_V32_NON_DESKTOP_RECEIPT_KINDS: frozenset[str] = frozenset({"noop", "ask", "done"})


def _is_v32_desktop_receipt(entry: dict[str, Any]) -> bool:
    """Return True when a gateway history entry represents a desktop attempt (not control NOOP/ASK/DONE)."""
    if not isinstance(entry, dict):
        return False
    raw = entry.get("action")
    summary = raw if isinstance(raw, dict) else entry
    kind = str(summary.get("kind") or summary.get("action") or "").strip().lower()
    return kind not in _V32_NON_DESKTOP_RECEIPT_KINDS


def history_entry_to_v32_receipt(
    entry: dict[str, Any], *, step: int, platform_os: str
) -> ReconciledReceipt:
    """Read a gateway summary without reconstructing redacted text or echoing diagnostics."""
    _ = platform_os
    status = "unknown"
    if entry.get("blocked") is True or entry.get("ok") is False:
        status = "failed"
    elif entry.get("ok") is True:
        status = "ok"
    effect = entry.get("effect")
    if effect not in ("changed", "unchanged", "unknown"):
        effect = "unchanged" if entry.get("screen_changed") is False else "unknown"

    raw = entry.get("action")
    summary = raw if isinstance(raw, dict) else entry
    kind = str(summary.get("kind") or summary.get("action") or "unknown").strip().lower()
    if kind == "wait":
        arg = ""
    elif kind == "type_text":
        raw_len = summary.get("text_len")
        arg = (
            f"[{raw_len} chars]"
            if isinstance(raw_len, int) and not isinstance(raw_len, bool) and raw_len > 0
            else ""
        )
    else:
        try:
            # The gateway has already resolved platform shortcuts and timestamps.
            # Do not replay a DSL program (especially an absolute wait) at receipt time.
            action = DesktopAction.from_dict(summary)
        except ProtocolError:
            arg = ""
            if kind not in _ACTION_NAMES:
                kind = "unknown"
        else:
            kind, arg = action.kind.value, _action_arg(action)
    return ReconciledReceipt(step, kind, status, effect, arg)


def observation_from_context(ctx: TurnContext) -> ObservationView:
    steering = ctx.steering_text.strip()
    live = final = None
    if ctx.streaming_partial:
        mode = "live"
        live = steering or ctx.goal.strip()
    elif steering:
        mode = "final"
        final = steering
    elif ctx.passive_frame:
        mode = "passive"
    else:
        mode = "active"
    desktop_history = [entry for entry in ctx.history if _is_v32_desktop_receipt(entry)]
    step = len(desktop_history)
    raw_confirm = getattr(ctx, "pending_confirmation", None)
    pending_confirmation = raw_confirm if isinstance(raw_confirm, PendingConfirmView) else None
    raw_pending = getattr(ctx, "pending_speech", ())
    pending_speech = (
        tuple(item for item in raw_pending if isinstance(item, str) and item.strip())
        if isinstance(raw_pending, tuple | list)
        else ()
    )
    raw_pending_live = getattr(ctx, "pending_live_speech", ())
    pending_live_speech = (
        tuple(item for item in raw_pending_live if isinstance(item, str) and item.strip())
        if mode == "live" and isinstance(raw_pending_live, tuple | list)
        else ()
    )
    raw_held = getattr(ctx, "held_pointer", None)
    held_pointer = raw_held if isinstance(raw_held, HeldPointer) else None
    return ObservationView(
        mode=mode,
        step=step,
        foreground_window=ctx.frame.window_title,
        platform_os=ctx.platform_os,
        goal_chain=tuple(p.strip() for p in ctx.goal.split(" | ") if p.strip()),
        constraints=ctx.extra_instructions,
        pending_speech=pending_speech,
        pending_live_speech=pending_live_speech,
        live_speech=live,
        final_speech=final,
        pending_confirmation=pending_confirmation,
        recent_command=history_entry_to_v32_receipt(
            desktop_history[-1], step=step, platform_os=ctx.platform_os
        )
        if desktop_history
        else None,
        held_pointer=held_pointer,
    )
