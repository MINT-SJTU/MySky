"""Silent-token cognitive gating and control tag stripping for full-duplex Omni backends."""

from __future__ import annotations

import re

from ..providers.base import PlannerError

SILENT_TOKENS: frozenset[str] = frozenset(
    {
        "<|silent|>",
        "<|listen|>",
        "<|noop|>",
        "[silent]",
        "[listen]",
    }
)

_LEADING_CONTROL_TAGS: tuple[str, ...] = (
    "<|respond|>",
    "</|respond|>",
    "<|im_start|>",
    "<|im_end|>",
    "<|endoftext|>",
)
_TRAILING_CONTROL_TAGS: tuple[str, ...] = (
    "<|respond|>",
    "</|respond|>",
    "<|im_end|>",
    "<|endoftext|>",
)
_DUPLEX_DURATION_TAG_PATTERN = r"<\s*\d{1,6}(?:\.\d{1,3})?\s*seconds?\s*>"
_LEADING_DUPLEX_DURATION_RE = re.compile(rf"\A{_DUPLEX_DURATION_TAG_PATTERN}", re.IGNORECASE)
_TRAILING_DUPLEX_DURATION_RE = re.compile(rf"{_DUPLEX_DURATION_TAG_PATTERN}\Z", re.IGNORECASE)
_THINK_TAG_RE = re.compile(r"<(/?)think\s*>", re.IGNORECASE)


def strip_duplex_control_tags(text: str, *, preserve_framing: bool = False) -> str:
    """Remove leading reasoning blocks without splicing together parts of an action."""
    text = text or ""
    start = 0
    thinking = False
    for tag in _THINK_TAG_RE.finditer(text):
        if tag[1]:
            if not thinking:
                raise PlannerError("Unexpected closing think tag")
            start = tag.end()
            thinking = False
        else:
            before = text[start : tag.start()]
            if thinking or (before.strip() if preserve_framing else _strip_boundaries(before)):
                raise PlannerError("Unexpected opening think tag")
            thinking = True
    if thinking:
        raise PlannerError("Unclosed think block")
    if preserve_framing:
        # Leave response markers and trailing whitespace for strict protocol validation.
        return text[start:].lstrip(" \n") if start else text
    return _strip_boundaries(text[start:])


def _strip_boundaries(text: str) -> str:
    """Strip outer response boundary, EOS and timestamp tags without altering the body."""
    cleaned = text.strip()
    changed = True
    while changed and cleaned:
        changed = False
        low = cleaned.lower()
        for tag in _LEADING_CONTROL_TAGS:
            if low.startswith(tag):
                cleaned = cleaned[len(tag) :].strip()
                low = cleaned.lower()
                changed = True
        for tag in _TRAILING_CONTROL_TAGS:
            if low.endswith(tag):
                cleaned = cleaned[: -len(tag)].strip()
                low = cleaned.lower()
                changed = True
        lead_match = _LEADING_DUPLEX_DURATION_RE.match(cleaned)
        if lead_match:
            cleaned = cleaned[lead_match.end() :].strip()
            changed = True
        if cleaned:
            trail_match = _TRAILING_DUPLEX_DURATION_RE.search(cleaned)
            if trail_match:
                cleaned = cleaned[: trail_match.start()].strip()
                changed = True
    return cleaned


def is_silent_output(text: str) -> bool:
    """Return True when a duplex model intentionally suppresses output (cognitive gate)."""
    normalized = strip_duplex_control_tags(text).lower()
    return not normalized or normalized in SILENT_TOKENS
