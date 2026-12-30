"""5-layer streaming audio gate: 80Hz HPF, optional denoiser, VAD, near-field SNR, multi-frame onset."""

from __future__ import annotations

import math
import re
import unicodedata
from collections import deque
from dataclasses import dataclass
from typing import Any, Literal, Protocol

import numpy as np

from ..config import AudioSettings

# Unconditional immediate hard-stop phrases safe to trigger even on mid-speech partials
# or truncated chunks (1-to-1 aligned with Desktop ZH_IMMEDIATE_STOP_UNITS / EN_IMMEDIATE_STOP_SET).
IMMEDIATE_STOP_PHRASES: frozenset[str] = frozenset(
    {
        "stopnow",
        "stopit",
        "pleasestop",
        "halt",
        "abort",
        "停下来",
        "停止执行",
        "停止操作",
        "停止任务",
        "全部停止",
        "停手",
        "停停",
        "停停停",
        "别动",
        "不要动",
        "别点",
        "别点了",
        "不要点",
        "不要点了",
        "别操作",
        "别操作了",
        "不要操作",
        "不要操作了",
    }
)
# Ambiguous / steering / correction openers: only treated as stop commands when finalized standalone,
# never as immediate mid-speech partial or truncated-chunk stops (1-to-1 aligned with Desktop final stops).
FINAL_ONLY_STOP_PHRASES: frozenset[str] = frozenset(
    {
        "stop",
        "cancel",
        "cancelit",
        "cancelthat",
        "pause",
        "wait",
        "停",
        "停下",
        "停一下",
        "停住",
        "停止",
        "停止运行",
        "暂停",
        "暂停一下",
        "暂停执行",
        "暂停操作",
        "暂停任务",
        "暂停运行",
        "取消",
        "取消执行",
        "取消操作",
        "取消任务",
        "算了",
        "不对",
        "哦不对",
        "等等",
    }
)
STOP_PHRASES: frozenset[str] = IMMEDIATE_STOP_PHRASES | FINAL_ONLY_STOP_PHRASES
FILLER_NOISE_PHRASES: frozenset[str] = frozenset(
    {
        "啊",
        "嗯",
        "呃",
        "哦",
        "唉",
        "哎",
        "呀",
        "哇",
        "哈",
        "哼",
        "呵",
        "唔",
        "uh",
        "um",
        "ah",
        "eh",
        "oh",
        "hm",
        "hmm",
        "mm",
        "mhm",
        "erm",
        "er",
        "ん",
        "うん",
        "うーん",
        "えー",
        "あー",
        "응",
        "음",
        "으음",
        "เอ็น",
        "เอ่อ",
        "อืม",
        "อือ",
        "อ่า",
        "эм",
        "мм",
        "хм",
        "إم",
        "هم",
        "हम्म",
    }
)
_STRIP_UNICODE_CATEGORIES: frozenset[str] = frozenset({"P", "S", "Z", "C"})
_KEEP_SYMBOL_CHARS: frozenset[str] = frozenset("&@#+/%$¥€£")
_REPEAT_CHAR_RE = re.compile(r"(.)\1+")
_TRIPLE_REPEAT_CHAR_RE = re.compile(r"(.)\1{2,}")
_ENUM_SPLIT_RE = re.compile(r"[,，、;；]+")
_OUTER_PUNCT_RE = re.compile(
    r"^[\s.。!！?？:：\"'“”‘’()（）\[\]【】]+|[\s.。!！?？:：\"'“”‘’()（）\[\]【】]+$"
)
_HOTWORD_BROWSERS: frozenset[str] = frozenset(
    {
        "浏览器",
        "chrome",
        "safari",
        "firefox",
        "edge",
    }
)
_HOTWORD_SITES_APPS: frozenset[str] = frozenset(
    {
        "哔哩哔哩",
        "b站",
        "小红书",
        "知乎",
        "微博",
        "抖音",
        "淘宝",
        "京东",
        "微信",
        "飞书",
        "钉钉",
        "github",
        "youtube",
        "google",
    }
)
_HOTWORD_UI_ACTIONS: frozenset[str] = frozenset(
    {
        "tab",
        "标签页",
        "关闭",
        "停止",
        "停下",
        "打开",
        "点击",
        "搜索",
        "桌面",
        "窗口",
        "滚动",
        "输入",
    }
)
_ASR_HOTWORD_LEXICON: frozenset[str] = _HOTWORD_BROWSERS | _HOTWORD_SITES_APPS | _HOTWORD_UI_ACTIONS
_EMERGENCY_STOP_GUARD_PHRASES: frozenset[str] = STOP_PHRASES
_EN_CLAUSE_LEAD_WORDS: frozenset[str] = frozenset(
    {
        "open",
        "click",
        "search",
        "close",
        "type",
        "enter",
        "press",
        "select",
        "switch",
        "find",
        "check",
        "don't",
        "dont",
        "do",
        "not",
        "no",
        "please",
        "stop",
        "wait",
        "cancel",
        "delete",
        "remove",
        "copy",
        "paste",
        "send",
        "go",
        "navigate",
        "scroll",
    }
)
_CLAUSE_PREFIXES: tuple[str, ...] = (
    "不要",
    "别",
    "请",
    "帮",
    "给",
    "把",
    "先",
    "再",
    "然后",
    "改",
    "换",
    "千万",
    "马上",
    "立刻",
)
_VERB_OBJECT_PREFIXES: tuple[str, ...] = (
    "打开",
    "点击",
    "搜索",
    "关闭",
    "关掉",
    "退出",
    "输入",
    "查找",
    "对比",
    "查看",
    "进入",
    "切换",
    "取消",
    "暂停",
)
_STANDALONE_COMMAND_LEAD_VERBS: frozenset[str] = frozenset(
    {
        *_VERB_OBJECT_PREFIXES,
        *_EN_CLAUSE_LEAD_WORDS,
        "停止",
        "停下",
        "block",
        "quit",
        "exit",
        "mute",
        "pin",
    }
)
MIN_PARTIAL_INTERVAL_MS = 250


def normalize_phrase(text: str) -> str:
    return "".join(
        ch
        for ch in unicodedata.normalize("NFKC", text or "").lower()
        if ch in _KEEP_SYMBOL_CHARS or unicodedata.category(ch)[0] not in _STRIP_UNICODE_CATEGORIES
    )


def _split_enum_items(text: str) -> list[str]:
    cleaned = _OUTER_PUNCT_RE.sub("", unicodedata.normalize("NFKC", text or "").strip())
    if not cleaned:
        return []
    out: list[str] = []
    for part in _ENUM_SPLIT_RE.split(cleaned):
        item = _OUTER_PUNCT_RE.sub("", part.strip())
        if item:
            out.append(item)
    return out


def _is_pure_hotword_item(item: str) -> bool:
    """Return True only for isolated short dictionary headwords, never natural command clauses."""
    words = item.split()
    if not item or len(item) > 12 or len(words) > 2:
        return False
    if len(words) >= 2 and words[0].lower() in _EN_CLAUSE_LEAD_WORDS:
        return False
    cjk_count = sum(1 for ch in item if "\u4e00" <= ch <= "\u9fff")
    if cjk_count > 4:
        return False
    if any(item.startswith(prefix) for prefix in _CLAUSE_PREFIXES):
        return False
    return not (len(item) > 2 and any(item.startswith(verb) for verb in _VERB_OBJECT_PREFIXES))


def is_asr_hallucination(
    text: str,
    *,
    prompt_hints: tuple[str, ...] = (),
    rolling_context: str = "",
    voiced_ms: int | None = None,
) -> bool:
    """Detect Whisper `initial_prompt` echoes, rolling `system_prompt` echoes, and hotword-list hallucinations."""
    raw_norm = normalize_phrase(text)
    if not raw_norm or raw_norm in _EMERGENCY_STOP_GUARD_PHRASES:
        return False

    # 0. Exact/repeated verbatim echo of a non-trivial rolling `system_prompt` (never substring
    #    match, so legitimate follow-ups reusing earlier terms like "然后提这个 issue" pass).
    #    On sub-500ms onset frames it is physically impossible to repeat a full prior sentence,
    #    so lower the verbatim-echo floor from 12 to 4 normalized chars while keeping normal
    #    duration and synthetic voiced_ms=0/None behavior unchanged.
    if rolling_context:
        ctx_norm = normalize_phrase(rolling_context)
        min_ctx_len = 4 if voiced_ms is not None and 0 < voiced_ms < 500 else 12
        if len(ctx_norm) >= min_ctx_len and (
            raw_norm == ctx_norm or raw_norm.replace(ctx_norm, "") == ""
        ):
            return True

    # 1. Explicit match or high token overlap against operator-configured ASR prompt hints.
    text_items = _split_enum_items(text)
    text_tokens = [tok for item in text_items if (tok := normalize_phrase(item))]
    all_pure_items = bool(text_items) and all(_is_pure_hotword_item(item) for item in text_items)
    starts_with_command_verb = (
        bool(text_tokens) and text_tokens[0] in _STANDALONE_COMMAND_LEAD_VERBS
    )
    for hint in prompt_hints:
        hint_norm = normalize_phrase(hint)
        if not hint_norm:
            continue
        if raw_norm == hint_norm:
            return True
        if (
            len(hint_norm) >= 12
            and len(raw_norm) >= 12
            and (raw_norm in hint_norm or raw_norm.replace(hint_norm, "") == "")
        ):
            return True
        if all_pure_items and not starts_with_command_verb:
            hint_tokens = {
                tok for item in _split_enum_items(hint) if (tok := normalize_phrase(item))
            }
            if (
                len(hint_tokens) >= 4
                and len(text_tokens) >= 4
                and len(set(text_tokens)) >= 4
                and all(tok in hint_tokens for tok in text_tokens)
            ):
                return True

    # 2. Zero-config detector for pure Whisper hotword-dictionary lists (100% known headwords).
    if len(text_items) < 6 or not all_pure_items or starts_with_command_verb:
        return False
    if not all(tok in _ASR_HOTWORD_LEXICON for tok in text_tokens):
        return False
    token_set = set(text_tokens)
    categories_hit = sum(
        1
        for cat in (_HOTWORD_BROWSERS, _HOTWORD_SITES_APPS, _HOTWORD_UI_ACTIONS)
        if token_set & cat
    )
    return categories_hit >= 2 and len(token_set) >= 5


def is_immediate_stop_phrase(text: str) -> bool:
    """Return True only for unconditional immediate hard-stop phrases (never steering openers)."""
    norm = normalize_phrase(text)
    if not norm:
        return False
    return norm in IMMEDIATE_STOP_PHRASES


def is_stop_phrase(text: str, *, partial: bool = False) -> bool:
    """Return True for standalone stop phrases; with `partial=True`, only immediate hard stops."""
    norm = normalize_phrase(text)
    if not norm:
        return False
    return norm in (IMMEDIATE_STOP_PHRASES if partial else STOP_PHRASES)


def should_suppress_transcript(
    text: str,
    *,
    active: bool,
    prompt_hints: tuple[str, ...] = (),
    rolling_context: str = "",
    voiced_ms: int | None = None,
) -> bool:
    """Suppress empty, prompt-echo/hotword hallucinations, or active filler-noise transcripts."""
    norm = normalize_phrase(text)
    if not norm:
        return True
    if is_stop_phrase(norm):
        return False
    if is_asr_hallucination(
        text,
        prompt_hints=prompt_hints,
        rolling_context=rolling_context,
        voiced_ms=voiced_ms,
    ):
        return True
    if not active:
        return False
    return (
        norm in FILLER_NOISE_PHRASES
        or _REPEAT_CHAR_RE.sub(r"\1", norm) in FILLER_NOISE_PHRASES
        or _TRIPLE_REPEAT_CHAR_RE.sub(r"\1\1", norm) in FILLER_NOISE_PHRASES
    )


MIN_STOP_PREVIEW_CONTINUATION_VOICED_MS = 160
VoiceRouteKind = Literal[
    "stop", "ambiguous_stop_preview", "draft", "filler", "idle_noise", "command"
]
_HAS_CJK_RE = re.compile(r"[\u3040-\u30ff\u3400-\u9fff\uac00-\ud7af]")
_VOICE_OUTER_PUNCT_RE = re.compile(r"^[，,。.！!？?、；;\s]+|[，,。.！!？?、；;\s]+$")
_VOICE_CLAUSE_SPLIT_RE = re.compile(r"[，,。.！!？?、；;\s]+")
_VOICE_EN_CLAUSE_SPLIT_RE = re.compile(r"[，,。.！!？?、；;]+")
_VOICE_INNER_PUNCT_RE = re.compile(r"[，,。.！!？?、；;：:\s\"'“”‘’()（）\[\]【】]+")
_VOICE_EN_TOKEN_SPLIT_RE = re.compile(r"[，,。.！!？?、；;：:\s\"“”()（）\[\]【】/\\_-]+")
_ZH_POLITE_LEAD_RE = re.compile(r"^(?:请|先|快|赶紧|马上|立刻|帮我|给我)+")
_ZH_TRAIL_PARTICLE_RE = re.compile(r"[吧呀啊啦呢咯哦]+$")
_ZH_DRAFT_TRAIL_PARTICLE_RE = re.compile(r"[了吧呀啊啦呢咯哦]+$")
_ZH_MID_PARTICLE_RE = re.compile(r"^[了吧呀啊啦呢咯哦]+")
_ZH_ANY_PARTICLE_RE = re.compile(r"[了吧呀啊啦呢咯哦]+")
_ZH_SHORT_ASPECT_RE = re.compile(r"(?:一下|一点儿|一点|一会儿|一会)+")
_ZH_WHOLE_REPEAT_RE = re.compile(r"^(.{2,6})\1+$")
_TRIPLE_FULL_REPEAT_RE = re.compile(r"^(.)\1{2,}$")
_SINGLE_CHAR_DIRECTIONS = frozenset({"上", "下", "左", "右"})
_ZH_FINAL_STOP_UNITS = tuple(
    sorted((p for p in STOP_PHRASES if _HAS_CJK_RE.search(p)), key=len, reverse=True)
)
_ZH_EMBEDDED_STOP_UNITS = tuple(
    u
    for u in _ZH_FINAL_STOP_UNITS
    if len(u) >= 2 and u not in {"取消", "不对", "哦不对", "等等", "别点", "不要点"}
)
_ZH_REMAINDER_STRIP_UNITS = tuple(
    u
    for u in _ZH_FINAL_STOP_UNITS
    if len(u) >= 2 and u not in {"别点", "不要点", "停止运行", "暂停运行"}
)
_EN_IMMEDIATE_STOP_PHRASES = frozenset({"stop now", "stop it", "abort", "halt", "please stop"})
_EN_FINAL_STOP_PHRASES = _EN_IMMEDIATE_STOP_PHRASES | frozenset(
    {"stop", "cancel", "cancel it", "cancel that", "pause"}
)
_EN_FINAL_STOP_TOKEN_UNITS = tuple(
    sorted((tuple(p.split()) for p in _EN_FINAL_STOP_PHRASES), key=len, reverse=True)
)
_EN_STOP_POLITE_WORDS = frozenset({"please", "now"})


@dataclass(frozen=True)
class StopPreviewState:
    stop_text_len: int
    stop_voiced_ms: int | None = None
    saw_non_stop_continuation: bool = False


@dataclass(frozen=True)
class VoiceUtteranceClassification:
    is_stop: bool = False
    is_ambiguous_stop_preview: bool = False
    is_ambiguous_stop_draft: bool = False
    is_short_active_draft: bool = False
    is_filler: bool = False
    is_idle_noise: bool = False
    voice_route: VoiceRouteKind = "command"

    def to_wire(
        self,
        *,
        is_stop: bool | None = None,
        is_ambiguous_stop_preview: bool | None = None,
        no_draft: bool = False,
        empty_suppressed: bool = False,
        stop_preview_conflict: bool | None = None,
        voice_route: VoiceRouteKind | None = None,
    ) -> dict[str, Any]:
        out: dict[str, Any] = {
            "is_stop": self.is_stop if is_stop is None else is_stop,
            "is_ambiguous_stop_preview": self.is_ambiguous_stop_preview
            if is_ambiguous_stop_preview is None
            else is_ambiguous_stop_preview,
            "is_ambiguous_stop_draft": False if no_draft else self.is_ambiguous_stop_draft,
            "is_short_active_draft": False if no_draft else self.is_short_active_draft,
            "is_filler": empty_suppressed or self.is_filler,
            "is_idle_noise": empty_suppressed or self.is_idle_noise,
            "voice_route": self.voice_route if voice_route is None else voice_route,
        }
        if stop_preview_conflict is not None:
            out["stop_preview_conflict"] = stop_preview_conflict
        return out


def clean_voiced_ms(raw: Any) -> int | None:
    return raw if isinstance(raw, int) and not isinstance(raw, bool) and raw >= 0 else None


def join_utterance_parts(parts: list[str]) -> str:
    out = ""
    for raw in parts:
        if not (piece := raw.strip()):
            continue
        sep = (
            " "
            if out
            and out[-1].isascii()
            and out[-1].isalnum()
            and piece[0].isascii()
            and piece[0].isalnum()
            else ""
        )
        out = f"{out}{sep}{piece}" if out else piece
    return out


def _strip_outer_voice_punct(raw: str) -> str:
    return _VOICE_OUTER_PUNCT_RE.sub("", (raw or "").strip().lower())


def _split_en_tokens(cleaned: str) -> list[str]:
    return [tok for part in _VOICE_EN_TOKEN_SPLIT_RE.split(cleaned) if (tok := part.strip("'‘’"))]


def is_pure_voice_filler(raw: str) -> bool:
    cleaned = _strip_outer_voice_punct(raw)
    return (
        not cleaned
        or cleaned in FILLER_NOISE_PHRASES
        or _REPEAT_CHAR_RE.sub(r"\1", cleaned) in FILLER_NOISE_PHRASES
        or _TRIPLE_REPEAT_CHAR_RE.sub(r"\1\1", cleaned) in FILLER_NOISE_PHRASES
        or not _VOICE_INNER_PUNCT_RE.sub("", cleaned)
    )


def is_idle_voice_noise(raw: str) -> bool:
    cleaned = _strip_outer_voice_punct(raw)
    if cleaned in _SINGLE_CHAR_DIRECTIONS:
        return False
    return (
        not cleaned
        or is_pure_voice_filler(cleaned)
        or len(_VOICE_INNER_PUNCT_RE.sub("", cleaned)) <= 1
        or bool(_TRIPLE_FULL_REPEAT_RE.fullmatch(cleaned))
    )


def _decompose_zh_stop_clause(clause: str) -> list[str] | None:
    rest, units = _ZH_TRAIL_PARTICLE_RE.sub("", _ZH_POLITE_LEAD_RE.sub("", clause)), []
    while rest:
        rest = _ZH_POLITE_LEAD_RE.sub("", rest)
        if (hit := next((u for u in _ZH_FINAL_STOP_UNITS if rest.startswith(u)), None)) is None:
            return None
        units.append(hit)
        rest = _ZH_MID_PARTICLE_RE.sub("", rest[len(hit) :])
    return units or None


def _match_en_unit(tokens: list[str], idx: int) -> tuple[str, ...] | None:
    return next(
        (u for u in _EN_FINAL_STOP_TOKEN_UNITS if tuple(tokens[idx : idx + len(u)]) == u), None
    )


def _decompose_en_stop_clause(clause: str) -> list[str] | None:
    tokens, units, idx, saw_stop = clause.split(), [], 0, False
    while idx < len(tokens):
        if (matched := _match_en_unit(tokens, idx)) is not None:
            units.append(" ".join(matched))
            saw_stop, idx = True, idx + len(matched)
        elif tokens[idx] in _EN_STOP_POLITE_WORDS:
            units.append(tokens[idx])
            idx += 1
        else:
            return None
    return units if saw_stop else None


def _match_stop_utterance(raw: str) -> tuple[bool, bool]:
    cleaned = _strip_outer_voice_punct(raw)
    if not cleaned:
        return False, False
    zh_units: list[str] = []
    for clause in (c for c in _VOICE_CLAUSE_SPLIT_RE.split(cleaned) if c):
        if clause in FILLER_NOISE_PHRASES:
            continue
        if not (units := _decompose_zh_stop_clause(clause)):
            zh_units = []
            break
        zh_units.extend(units)
    if zh_units:
        return True, any(u in IMMEDIATE_STOP_PHRASES for u in zh_units)
    en_clauses = [
        " ".join(c.split()) for c in _VOICE_EN_CLAUSE_SPLIT_RE.split(cleaned) if c.strip()
    ]
    if en_clauses == ["wait"]:
        return True, False
    en_units: list[str] = []
    saw_stop = False
    for clause in en_clauses:
        if units := _decompose_en_stop_clause(clause):
            en_units.extend(units)
            saw_stop = True
        elif (words := clause.split()) and all(w in _EN_STOP_POLITE_WORDS for w in words):
            en_units.extend(words)
        else:
            return False, False
    if saw_stop and en_units:
        has_imm = (
            any(u in _EN_IMMEDIATE_STOP_PHRASES for u in en_units)
            or en_units.count("stop") >= 2
            or ("stop" in en_units and any(u in _EN_STOP_POLITE_WORDS for u in en_units))
        )
        return True, has_imm
    return False, False


def _strip_stop_units_for_length(cleaned: str) -> str:
    if not _HAS_CJK_RE.search(cleaned):
        tokens, kept, idx = _split_en_tokens(cleaned), [], 0
        while idx < len(tokens):
            if (matched := _match_en_unit(tokens, idx)) is not None:
                idx += len(matched)
            else:
                if (
                    tokens[idx] not in FILLER_NOISE_PHRASES
                    and tokens[idx] not in _EN_STOP_POLITE_WORDS
                ):
                    kept.append(tokens[idx])
                idx += 1
        return " ".join(kept)
    rest = _VOICE_INNER_PUNCT_RE.sub("", cleaned)
    for unit in _ZH_REMAINDER_STRIP_UNITS:
        rest = rest.replace(unit, "")
    return _ZH_ANY_PARTICLE_RE.sub(
        "", _ZH_POLITE_LEAD_RE.sub("", rest.replace("停", "").replace("一下", ""))
    ).strip()


def _is_ambiguous_stop_draft(cleaned: str, *, saw_stop_preview: bool = False) -> bool:
    trimmed = _ZH_DRAFT_TRAIL_PARTICLE_RE.sub(
        "", _ZH_POLITE_LEAD_RE.sub("", _VOICE_INNER_PUNCT_RE.sub("", cleaned))
    )
    has_en_stop = False
    if not _HAS_CJK_RE.search(cleaned):
        toks = _split_en_tokens(cleaned)
        lo, hi = 0, len(toks)
        while lo < hi and toks[lo] in _EN_STOP_POLITE_WORDS:
            lo += 1
        while hi > lo and toks[hi - 1] in _EN_STOP_POLITE_WORDS:
            hi -= 1
        sl = tuple(toks[lo:hi])
        has_en_stop = bool(sl) and any(
            len(u) <= len(sl) and (sl[: len(u)] == u or sl[-len(u) :] == u)
            for u in _EN_FINAL_STOP_TOKEN_UNITS
        )
    if not (
        saw_stop_preview
        or has_en_stop
        or any(trimmed.startswith(u) or trimmed.endswith(u) for u in _ZH_EMBEDDED_STOP_UNITS)
        or trimmed.endswith("停")
        or (trimmed.startswith("停") and len(trimmed) <= 3)
    ):
        return False
    rem = _strip_stop_units_for_length(cleaned)
    if not rem or is_pure_voice_filler(rem):
        return True
    return len(rem.split()) < 3 if not _HAS_CJK_RE.search(rem) else len(rem) < 6


def _is_short_active_voice_draft(cleaned: str) -> bool:
    if not _HAS_CJK_RE.search(cleaned):
        content = {
            w.replace("‘", "'").replace("’", "'")
            for w in _split_en_tokens(cleaned)
            if w not in _EN_STOP_POLITE_WORDS and w not in FILLER_NOISE_PHRASES
        }
        return len(content) <= 1
    core = _VOICE_INNER_PUNCT_RE.sub("", cleaned)
    stripped = _ZH_DRAFT_TRAIL_PARTICLE_RE.sub(
        "", _ZH_SHORT_ASPECT_RE.sub("", _ZH_POLITE_LEAD_RE.sub("", core))
    )
    return len(_ZH_WHOLE_REPEAT_RE.sub(r"\1", stripped)) <= 4


def update_stop_preview(
    prev: StopPreviewState | None, partial_text: str, *, voiced_ms: int | None = None
) -> StopPreviewState | None:
    if not (cleaned := _VOICE_INNER_PUNCT_RE.sub("", (partial_text or "").strip())):
        return prev
    cv = clean_voiced_ms(voiced_ms)
    if _match_stop_utterance(partial_text)[0]:
        prev_v = prev.stop_voiced_ms if prev is not None else None
        nv = max(prev_v or 0, cv) if cv is not None else prev_v
        return StopPreviewState(max(prev.stop_text_len if prev else 0, len(cleaned)), nv)
    if prev is None:
        return None
    has_v = (
        prev.stop_voiced_ms is None
        or cv is None
        or cv - prev.stop_voiced_ms >= MIN_STOP_PREVIEW_CONTINUATION_VOICED_MS
    )
    return (
        StopPreviewState(prev.stop_text_len, prev.stop_voiced_ms, True)
        if has_v and len(cleaned) >= prev.stop_text_len + 2
        else prev
    )


def is_conflicting_stop_preview_final(
    preview: StopPreviewState | None,
    final_text: str,
    *,
    multi_chunk: bool = False,
    voiced_ms: int | None = None,
) -> bool:
    if preview is None or multi_chunk or preview.saw_non_stop_continuation:
        return False
    trimmed = (final_text or "").strip()
    if not trimmed:
        return True
    if _match_stop_utterance(trimmed)[0]:
        return False
    cv = clean_voiced_ms(voiced_ms)
    if (
        preview.stop_voiced_ms is not None
        and cv is not None
        and cv - preview.stop_voiced_ms < MIN_STOP_PREVIEW_CONTINUATION_VOICED_MS
    ):
        return True
    clauses = [c.strip() for c in _VOICE_CLAUSE_SPLIT_RE.split(trimmed) if c.strip()]
    if len(clauses) >= 2 and _match_stop_utterance(clauses[0])[0]:
        rem = "".join(clauses[1:])
        if len(_VOICE_INNER_PUNCT_RE.sub("", rem)) >= 2 and not _match_stop_utterance(rem)[0]:
            return False
    return len(_VOICE_INNER_PUNCT_RE.sub("", trimmed)) < preview.stop_text_len + 3


def classify_voice_utterance(
    text: str, *, partial: bool = False, active: bool = False, saw_stop_preview: bool = False
) -> VoiceUtteranceClassification:
    """Single-source backend classifier for voice stops, ambiguous openers, drafts, and fillers."""
    cleaned = _strip_outer_voice_punct(text)
    if not cleaned:
        return VoiceUtteranceClassification(
            is_filler=True, is_idle_noise=True, voice_route="filler"
        )
    is_final_stop, is_imm = _match_stop_utterance(cleaned)
    is_stop = is_imm if partial else is_final_stop
    is_ambig = bool(partial and is_final_stop and not is_imm)
    if is_stop or is_ambig:
        return VoiceUtteranceClassification(
            is_stop=is_stop,
            is_ambiguous_stop_preview=is_ambig,
            voice_route="stop" if is_stop else "ambiguous_stop_preview",
        )
    if is_pure_voice_filler(cleaned):
        return VoiceUtteranceClassification(
            is_filler=True, is_idle_noise=True, voice_route="filler"
        )
    ambig_d = _is_ambiguous_stop_draft(cleaned, saw_stop_preview=saw_stop_preview)
    short_d = _is_short_active_voice_draft(cleaned)
    idle_n = is_idle_voice_noise(cleaned)
    route: VoiceRouteKind = (
        "draft"
        if (ambig_d or (active and short_d))
        else ("idle_noise" if not active and idle_n else "command")
    )
    return VoiceUtteranceClassification(
        is_ambiguous_stop_draft=ambig_d,
        is_short_active_draft=short_d,
        is_idle_noise=idle_n,
        voice_route=route,
    )


class DenoiserHook(Protocol):
    def enhance(self, frame_f32: np.ndarray) -> np.ndarray: ...


class VadHook(Protocol):
    def probability(self, frame_f32: np.ndarray) -> float: ...


class HighPassFilter:
    """First-order recursive high-pass filter (default 80 Hz) to attenuate fan/HVAC rumble."""

    def __init__(self, cutoff_hz: float = 80.0, sample_rate: int = 16000) -> None:
        rc = 1.0 / (2.0 * math.pi * max(1.0, cutoff_hz))
        dt = 1.0 / max(1, sample_rate)
        self._alpha = rc / (rc + dt)
        self._prev_x = 0.0
        self._prev_y = 0.0

    def reset(self) -> None:
        self._prev_x = 0.0
        self._prev_y = 0.0

    def process(self, samples: np.ndarray) -> np.ndarray:
        """Apply single-pole IIR recurrence y[n] = alpha * (y[n-1] + x[n] - x[n-1])."""
        if samples.size == 0:
            return samples
        # Native float iteration avoids per-element NumPy scalar boxing overhead.
        alpha = self._alpha
        px = self._prev_x
        py = self._prev_y
        out_list: list[float] = []
        append = out_list.append
        for x in samples.tolist():
            y = alpha * (py + x - px)
            append(y)
            px = x
            py = y
        self._prev_x = px
        self._prev_y = py
        return np.asarray(out_list, dtype=np.float32)


class EnergySpectralVad:
    """Deterministic zero-dependency fallback VAD combining speech-band energy and spectral ratio."""

    def __init__(self, sample_rate: int = 16000) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self._mask_cache: dict[int, np.ndarray] = {}

    def _voice_mask(self, frame_size: int) -> np.ndarray:
        mask = self._mask_cache.get(frame_size)
        if mask is None:
            freqs = np.fft.rfftfreq(frame_size, d=1.0 / float(self.sample_rate))
            mask = (freqs >= 120.0) & (freqs <= 3400.0)
            self._mask_cache[frame_size] = mask
        return mask

    def probability(self, frame_f32: np.ndarray) -> float:
        if frame_f32.size < 16:
            return 0.0
        rms = float(np.sqrt(np.mean(frame_f32 * frame_f32)))
        if rms < 1e-4:
            return 0.0
        power = np.abs(np.fft.rfft(frame_f32)) ** 2
        voice_band = self._voice_mask(frame_f32.size)
        total_energy = float(np.sum(power)) + 1e-12
        voice_ratio = float(np.sum(power[voice_band])) / total_energy
        # Impulsive keyboard clicks have broadband/high-frequency energy; tonal speech concentrates in 120-3400 Hz.
        energy_score = min(1.0, rms / 0.019)
        return max(0.0, min(1.0, energy_score * (0.15 + 1.05 * voice_ratio)))


@dataclass(frozen=True)
class AudioEvent:
    kind: str  # "speech_start" | "barge_in" | "utterance_partial" | "utterance_end"
    pcm16: bytes = b""
    rms: float = 0.0
    vad_prob: float = 0.0
    snr_ratio: float = 0.0
    frame_index: int = 0
    reason: str = "silence"  # "silence" | "max_utterance" | "flush" | "partial"
    chunk_index: int = 0
    truncated: bool = False
    utterance_id: int = 0
    damaged: bool = False
    voiced_ms: int = 0


@dataclass
class AudioGatePipeline:
    """Dual-track 5-layer anti-noise speech detector with optional denoised ASR feed."""

    settings: AudioSettings
    denoiser: DenoiserHook | None = None
    vad: VadHook | None = None
    active: bool = False
    tts_active: bool = False
    partial_interval_ms: int | None = None
    denoise_asr: bool = False
    initial_utterance_id: int = 0
    defer_utterance_enhance: bool = False

    def __post_init__(self) -> None:
        if self.vad is None:
            self.vad = EnergySpectralVad(sample_rate=self.settings.sample_rate)
        if self.partial_interval_ms is None:
            self.partial_interval_ms = max(0, int(self.settings.partial_interval_ms))
        self._hpf = HighPassFilter(self.settings.highpass_hz, self.settings.sample_rate)
        self._noise_floor: float = 0.004
        self._speech_streak: int = 0
        self._silence_streak: int = 0
        self._in_speech: bool = False
        self._frame_index: int = 0
        self._utterance_id: int = max(0, int(self.initial_utterance_id))
        self._chunk_index: int = 0
        self._bytes_since_partial: int = 0
        self._utterance_voiced_frames: int = 0
        self._tail_damaged: bool = False
        self._post_reset_silence: int = 0
        self._utterance_damaged: bool = False
        self._pending_pcm = bytearray()
        self._pre_roll: deque[bytes] = deque(maxlen=max(0, self.settings.pre_roll_frames))
        self._onset_frames: list[bytes] = []
        self._raw_buffer = bytearray()
        # Sample-aligned hard byte ceiling enforced across pre-roll, streaming frames, and flush.
        raw_cap = (
            int(self.settings.sample_rate * max(1000, self.settings.max_utterance_ms) / 1000) * 2
        )
        self._max_utterance_bytes = max(2, raw_cap - (raw_cap % 2))

    def _reset_hooks(self) -> None:
        if self.denoiser is not None:
            reset_denoiser = getattr(self.denoiser, "reset", None)
            if callable(reset_denoiser):
                reset_denoiser()
        if self.vad is not None:
            reset_vad = getattr(self.vad, "reset", None)
            if callable(reset_vad):
                reset_vad()

    def _enhance_utterance_pcm(self, pcm16: bytes) -> bytes:
        if (
            not pcm16
            or not self.denoise_asr
            or self.defer_utterance_enhance
            or self.denoiser is None
        ):
            return pcm16
        enhance_utt = getattr(self.denoiser, "enhance_utterance", None)
        if callable(enhance_utt):
            return bytes(enhance_utt(pcm16, self.settings.sample_rate))
        return pcm16

    @property
    def utterance_id(self) -> int:
        """Current monotonic utterance counter (preserved across gate reconfigurations)."""
        return self._utterance_id

    def reset(self, *, mark_tail_damaged: bool = False, force_damaged: bool = False) -> None:
        was_speaking = self._in_speech or self._speech_streak > 0 or bool(self._raw_buffer)
        self._hpf.reset()
        self._reset_hooks()
        self._speech_streak = 0
        self._silence_streak = 0
        self._in_speech = False
        self._chunk_index = 0
        self._bytes_since_partial = 0
        self._utterance_voiced_frames = 0
        self._utterance_damaged = False
        self._tail_damaged = (
            bool(self._tail_damaged or force_damaged or was_speaking)
            if mark_tail_damaged
            else bool(force_damaged)
        )
        self._post_reset_silence = 0
        self._pending_pcm.clear()
        self._pre_roll.clear()
        self._onset_frames.clear()
        self._raw_buffer.clear()

    @property
    def has_active_speech(self) -> bool:
        """Return True while an utterance is open or voiced onset frames are accumulating."""
        return self._in_speech or self._speech_streak > 0 or bool(self._onset_frames)

    def drain_pre_onset_pcm(self) -> bytes:
        """Extract buffered pre-onset speech or sub-frame PCM before a mode handover and reset."""
        if self._in_speech:
            return b""
        chunks: list[bytes] = []
        if self._onset_frames:
            chunks.extend(self._pre_roll)
            chunks.extend(self._onset_frames)
        if self._pending_pcm:
            chunks.append(bytes(self._pending_pcm))
        if not chunks:
            return b""
        self.reset()
        return b"".join(chunks)

    def push_pcm16(self, pcm16: bytes) -> list[AudioEvent]:
        """Accumulate 16-bit mono LE PCM bytes and process exact fixed-size frames in O(N)."""
        if not pcm16:
            return []
        self._pending_pcm.extend(pcm16)
        frame_bytes = self.settings.frame_samples * 2
        if frame_bytes <= 0:
            return []
        n_frames = len(self._pending_pcm) // frame_bytes
        if n_frames <= 0:
            return []
        consume = n_frames * frame_bytes
        batch = bytes(self._pending_pcm[:consume])
        del self._pending_pcm[:consume]
        view = memoryview(batch)
        events: list[AudioEvent] = []
        for off in range(0, consume, frame_bytes):
            chunk = (
                np.frombuffer(view[off : off + frame_bytes], dtype=np.int16).astype(np.float32)
                / 32768.0
            )
            events.extend(self._process_frame(chunk))
        return events

    def _current_voiced_ms(self) -> int:
        if self._utterance_voiced_frames <= 0 or self.settings.sample_rate <= 0:
            return 0
        return round(
            self._utterance_voiced_frames
            * self.settings.frame_samples
            * 1000
            / self.settings.sample_rate
        )

    def _utterance_end_event(
        self,
        pcm16: bytes,
        *,
        rms: float = 0.0,
        vad_prob: float = 0.0,
        snr_ratio: float = 0.0,
        reason: str = "silence",
        chunk_index: int = 0,
        truncated: bool = False,
    ) -> AudioEvent:
        return AudioEvent(
            kind="utterance_end",
            pcm16=self._enhance_utterance_pcm(pcm16),
            rms=rms,
            vad_prob=vad_prob,
            snr_ratio=snr_ratio,
            frame_index=self._frame_index,
            reason=reason,
            chunk_index=chunk_index,
            truncated=truncated,
            utterance_id=self._utterance_id,
            damaged=self._utterance_damaged,
            voiced_ms=self._current_voiced_ms(),
        )

    def _partial_interval_bytes(self) -> int:
        ms = self.partial_interval_ms or 0
        if ms <= 0:
            return 0
        effective_ms = max(MIN_PARTIAL_INTERVAL_MS, ms)
        raw = int(self.settings.sample_rate * effective_ms / 1000) * 2
        return max(2, raw - (raw % 2))

    def _append_bounded_pcm(
        self,
        pcm_bytes: bytes,
        *,
        rms: float = 0.0,
        vad_prob: float = 0.0,
        snr_ratio: float = 0.0,
        emit_partials: bool = True,
    ) -> list[AudioEvent]:
        """Append PCM16 bytes while strictly capping every emitted chunk to `_max_utterance_bytes`.

        Preserves exact 2-byte sample alignment, retains `_silence_streak` so silence spanning
        a chunk boundary still closes the utterance, and carries any remainder into `_raw_buffer`
        so continuous voiced segments never lose samples or re-trigger spurious `barge_in`.
        """
        events: list[AudioEvent] = []
        limit = self._max_utterance_bytes
        partial_bytes = self._partial_interval_bytes() if emit_partials else 0
        view = memoryview(pcm_bytes)
        offset = 0
        while offset < len(view):
            space = limit - len(self._raw_buffer)
            take = min(space, len(view) - offset)
            self._raw_buffer.extend(view[offset : offset + take])
            self._bytes_since_partial += take
            offset += take
            if len(self._raw_buffer) >= limit:
                payload = bytes(self._raw_buffer)
                self._raw_buffer.clear()
                self._bytes_since_partial = 0
                events.append(
                    self._utterance_end_event(
                        payload,
                        rms=rms,
                        vad_prob=vad_prob,
                        snr_ratio=snr_ratio,
                        reason="max_utterance",
                        chunk_index=self._chunk_index,
                        truncated=True,
                    )
                )
                self._chunk_index += 1
        if partial_bytes > 0 and self._raw_buffer and self._bytes_since_partial >= partial_bytes:
            self._bytes_since_partial = 0
            # Bound partial ASR upload to the latest configured window so interim traffic stays O(1).
            raw_win_s = self.settings.partial_window_seconds
            win_s = min(30.0, max(4.0, raw_win_s)) if math.isfinite(raw_win_s) else 12.0
            partial_window = max(2, int(self.settings.sample_rate * win_s) * 2)
            partial_pcm = (
                bytes(self._raw_buffer[-partial_window:])
                if len(self._raw_buffer) > partial_window
                else bytes(self._raw_buffer)
            )
            events.append(
                AudioEvent(
                    kind="utterance_partial",
                    pcm16=partial_pcm,
                    rms=rms,
                    vad_prob=vad_prob,
                    snr_ratio=snr_ratio,
                    frame_index=self._frame_index,
                    reason="partial",
                    chunk_index=self._chunk_index,
                    truncated=False,
                    utterance_id=self._utterance_id,
                    damaged=self._utterance_damaged,
                    voiced_ms=self._current_voiced_ms(),
                )
            )
        return events

    def flush(self) -> list[AudioEvent]:
        """Emit buffered speech (including complete PCM16 tail samples) respecting byte cap."""
        events: list[AudioEvent] = []
        if self._in_speech and len(self._pending_pcm) >= 2:
            tail_bytes = len(self._pending_pcm) - (len(self._pending_pcm) % 2)
            tail_samples = (
                np.frombuffer(bytes(self._pending_pcm[:tail_bytes]), dtype=np.int16).astype(
                    np.float32
                )
                / 32768.0
            )
            hpf_tail = self._hpf.process(tail_samples)
            utterance_only_asr = bool(getattr(self.denoiser, "utterance_only_asr", False))
            if self.denoiser is not None and self.denoise_asr and not utterance_only_asr:
                flush_tail_fn = getattr(self.denoiser, "flush_tail", None)
                asr_tail = (
                    flush_tail_fn(hpf_tail)
                    if callable(flush_tail_fn)
                    else self.denoiser.enhance(hpf_tail)
                )
            else:
                asr_tail = hpf_tail
            tail_pcm = np.clip(asr_tail * 32767.0, -32768, 32767).astype(np.int16).tobytes()
            events.extend(self._append_bounded_pcm(tail_pcm, emit_partials=False))
        if self._in_speech and (self._raw_buffer or self._chunk_index > 0):
            events.append(
                self._utterance_end_event(
                    bytes(self._raw_buffer),
                    reason="flush",
                    chunk_index=self._chunk_index,
                    truncated=False,
                )
            )
        self._reset_hooks()
        self._in_speech = False
        self._speech_streak = 0
        self._silence_streak = 0
        self._chunk_index = 0
        self._bytes_since_partial = 0
        self._utterance_voiced_frames = 0
        self._utterance_damaged = False
        self._tail_damaged = False
        self._post_reset_silence = 0
        self._pending_pcm.clear()
        self._pre_roll.clear()
        self._onset_frames.clear()
        self._raw_buffer.clear()
        return events

    def _release_utterance(
        self, *, rms: float, vad_prob: float, snr_ratio: float
    ) -> list[AudioEvent]:
        payload = bytes(self._raw_buffer)
        chunk_idx = self._chunk_index
        self._in_speech = False
        self._speech_streak = 0
        self._silence_streak = 0
        self._chunk_index = 0
        self._bytes_since_partial = 0
        self._pre_roll.clear()
        self._onset_frames.clear()
        self._raw_buffer.clear()
        if not payload and chunk_idx == 0:
            self._utterance_voiced_frames = 0
            self._utterance_damaged = False
            return []
        ev = self._utterance_end_event(
            payload,
            rms=rms,
            vad_prob=vad_prob,
            snr_ratio=snr_ratio,
            reason="silence",
            chunk_index=chunk_idx,
            truncated=False,
        )
        self._utterance_voiced_frames = 0
        self._utterance_damaged = False
        return [ev]

    def _process_frame(self, chunk: np.ndarray) -> list[AudioEvent]:
        self._frame_index += 1
        # Layer 1: 80 Hz high-pass filter (Track B preserves undistorted HPF audio for ASR).
        hpf_frame = self._hpf.process(chunk)

        # Layer 2: Optional programmatic / neural denoiser on Track A (and Track B when denoise_asr=True).
        gate_frame = self.denoiser.enhance(hpf_frame) if self.denoiser is not None else hpf_frame

        # Layer 3: VAD probability.
        assert self.vad is not None
        vad_prob = float(self.vad.probability(gate_frame))
        rms = float(np.sqrt(np.mean(gate_frame * gate_frame))) if gate_frame.size else 0.0

        # Layer 4: Near-field RMS & SNR threshold (echo multiplier applies only during TTS playback).
        rms_floor = self.settings.min_speech_rms * (
            self.settings.active_rms_multiplier if self.tts_active else 1.0
        )
        snr_ratio = rms / max(self._noise_floor, 1e-4)
        is_neural_vad = bool(getattr(self.vad, "is_neural", False))
        effective_rms_floor = rms_floor
        if is_neural_vad:
            if self._in_speech and not self.tts_active:
                # Preserve quiet word tails already confirmed by neural VAD without relaxing onset or TTS echo guard.
                effective_rms_floor = min(rms_floor, max(0.004, rms_floor * 0.5))
                effective_min_snr = min(self.settings.min_snr_ratio, 1.05)
            else:
                effective_min_snr = min(self.settings.min_snr_ratio, 1.35)
            noise_excess_ok = True
        else:
            base_floor = 0.004
            cap = max(base_floor + 1e-4, self.settings.noise_floor_cap)
            if self._noise_floor <= base_floor:
                effective_min_snr = self.settings.min_snr_ratio
                noise_excess_ok = True
            else:
                elev = min(1.0, (self._noise_floor - base_floor) / (cap - base_floor))
                tapered_floor_snr = min(
                    self.settings.min_snr_ratio,
                    max(1.5, self.settings.min_snr_ratio * 0.62),
                )
                effective_min_snr = self.settings.min_snr_ratio - elev * (
                    self.settings.min_snr_ratio - tapered_floor_snr
                )
                min_excess = max(0.005, rms_floor * 0.45)
                noise_excess_ok = rms >= (self._noise_floor + min_excess)
        is_voiced = (
            vad_prob >= self.settings.vad_threshold
            and rms >= effective_rms_floor
            and snr_ratio >= effective_min_snr
            and noise_excess_ok
        )

        # Update noise floor strictly on low-energy quiet frames (bounded below noise_floor_cap).
        if not self._in_speech and not is_voiced and rms <= self.settings.noise_floor_cap * 1.5:
            self._noise_floor = min(
                self.settings.noise_floor_cap,
                0.92 * self._noise_floor + 0.08 * rms,
            )

        # Layer 5: Pre-onset lookback ring buffer, multi-frame onset gate, and natural pause release.
        events: list[AudioEvent] = []
        utterance_only_asr = bool(getattr(self.denoiser, "utterance_only_asr", False))
        asr_frame = (
            gate_frame
            if (self.denoiser is not None and self.denoise_asr and not utterance_only_asr)
            else hpf_frame
        )
        asr_pcm = np.clip(asr_frame * 32767.0, -32768, 32767).astype(np.int16).tobytes()
        required_onset = (
            self.settings.onset_frames_active if self.active else self.settings.onset_frames_idle
        )

        if is_voiced:
            self._silence_streak = 0
            self._post_reset_silence = 0
            self._speech_streak += 1
            if not self._in_speech:
                self._onset_frames.append(asr_pcm)
                if self._speech_streak >= required_onset:
                    self._in_speech = True
                    self._utterance_id += 1
                    self._chunk_index = 0
                    self._bytes_since_partial = 0
                    self._utterance_voiced_frames = len(self._onset_frames)
                    self._utterance_damaged = self._tail_damaged
                    self._tail_damaged = False
                    events.append(
                        AudioEvent(
                            kind="barge_in" if self.active else "speech_start",
                            rms=rms,
                            vad_prob=vad_prob,
                            snr_ratio=snr_ratio,
                            frame_index=self._frame_index,
                            utterance_id=self._utterance_id,
                            damaged=self._utterance_damaged,
                            voiced_ms=self._current_voiced_ms(),
                        )
                    )
                    preroll = b"".join(self._pre_roll) + b"".join(self._onset_frames)
                    self._pre_roll.clear()
                    self._onset_frames.clear()
                    events.extend(
                        self._append_bounded_pcm(
                            preroll, rms=rms, vad_prob=vad_prob, snr_ratio=snr_ratio
                        )
                    )
            else:
                self._utterance_voiced_frames += 1
                events.extend(
                    self._append_bounded_pcm(
                        asr_pcm, rms=rms, vad_prob=vad_prob, snr_ratio=snr_ratio
                    )
                )
        else:
            if not self._in_speech:
                if self._tail_damaged:
                    # Never carry sub-onset damaged fragments into the clean pre-roll buffer.
                    self._onset_frames.clear()
                    self._speech_streak = 0
                    self._post_reset_silence += 1
                    if self._post_reset_silence >= max(3, self.settings.onset_frames_idle):
                        self._tail_damaged = False
                        self._post_reset_silence = 0
                        self._pre_roll.clear()
                else:
                    for prev in self._onset_frames:
                        self._pre_roll.append(prev)
                    self._onset_frames.clear()
                    self._speech_streak = 0
                    self._pre_roll.append(asr_pcm)
            else:
                self._speech_streak = 0
                self._onset_frames.clear()
                events.extend(
                    self._append_bounded_pcm(
                        asr_pcm, rms=rms, vad_prob=vad_prob, snr_ratio=snr_ratio
                    )
                )
                self._silence_streak += 1
                if self._silence_streak >= self.settings.silence_release_frames:
                    events.extend(
                        self._release_utterance(rms=rms, vad_prob=vad_prob, snr_ratio=snr_ratio)
                    )
        return events
