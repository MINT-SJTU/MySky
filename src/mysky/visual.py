"""Compact screen comparisons for action feedback, independent of exact frame deduplication."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from PIL import Image, ImageChops

if TYPE_CHECKING:
    from .protocol import FrameRecord

# 320x180 aligns with libjpeg's 1/4 IDCT draft at 720p and 1/8 draft at 1440p
# (4x4 desktop pixels per sample at 720p), avoiding cross-cell resampling blur.
_SIZE = (320, 180)
_BYTES = _SIZE[0] * _SIZE[1]
_BAR_MARGIN = 9
_NOISE_FLOOR = 10
_MASK_LUT = [0] * _NOISE_FLOOR + [1] * (256 - _NOISE_FLOOR)


def visual_fingerprint(image: Image.Image) -> bytes:
    """Average roughly 4x4 desktop pixels per grayscale sample at 720p."""
    gray = image if image.mode == "L" else image.convert("L")
    if gray.size == _SIZE:
        return gray.tobytes()
    return gray.resize(_SIZE, Image.Resampling.BOX).tobytes()


def jpeg_fingerprint(data: bytes) -> bytes | None:
    """Decode only a scaled luminance plane, with limits independent of wire metadata."""
    if not data or len(data) > 8 * 1024 * 1024:
        return None
    try:
        with Image.open(io.BytesIO(data), formats=("JPEG",)) as image:
            if max(image.size) > 8192 or image.width * image.height > 16_777_216:
                return None
            image.draft("L", _SIZE)
            return visual_fingerprint(image)
    except Exception:
        # Malformed JPEG metadata can raise errors outside Pillow's OSError hierarchy.
        return None


def _extract_components(
    before: bytes, after: bytes, diff: Image.Image
) -> tuple[dict[tuple[int, int], int], list[tuple[int, int, int, int, int, int]]]:
    """Return interior changed pixels and 8-connected clusters (x0, y0, x1, y1, pos_mass, neg_mass)."""
    width, height = _SIZE
    mask = diff.crop((0, _BAR_MARGIN, width, height - _BAR_MARGIN)).point(_MASK_LUT).tobytes()
    changed: dict[tuple[int, int], int] = {}
    pos = mask.find(b"\x01")
    while pos != -1:
        row = pos // width + _BAR_MARGIN
        col = pos % width
        idx = row * width + col
        changed[(col, row)] = after[idx] - before[idx]
        pos = mask.find(b"\x01", pos + 1)
    if not changed:
        return changed, []

    visited: set[tuple[int, int]] = set()
    components: list[tuple[int, int, int, int, int, int]] = []
    for start in changed:
        if start in visited:
            continue
        stack = [start]
        visited.add(start)
        x0 = x1 = start[0]
        y0 = y1 = start[1]
        pos_mass = 0
        neg_mass = 0
        while stack:
            cx, cy = stack.pop()
            delta = changed[(cx, cy)]
            if delta > 0:
                pos_mass += delta
            else:
                neg_mass -= delta
            if cx < x0:
                x0 = cx
            if cx > x1:
                x1 = cx
            if cy < y0:
                y0 = cy
            if cy > y1:
                y1 = cy
            for dx in (-1, 0, 1):
                for dy in (-1, 0, 1):
                    neighbor = (cx + dx, cy + dy)
                    if neighbor in changed and neighbor not in visited:
                        visited.add(neighbor)
                        stack.append(neighbor)
        components.append((x0, y0, x1, y1, pos_mass, neg_mass))
    return changed, components


def _is_pointer_change(
    changed: dict[tuple[int, int], int],
    components: list[tuple[int, int, int, int, int, int]],
) -> bool:
    """Detect a rigid cursor moving between two spots or a single arrow cursor entering the frame."""
    if len(components) == 2:
        (ax0, ay0, ax1, ay1, a_pos, a_neg), (bx0, by0, bx1, by1, b_pos, b_neg) = components
        aw, ah = ax1 - ax0 + 1, ay1 - ay0 + 1
        bw, bh = bx1 - bx0 + 1, by1 - by0 + 1
        if aw > 5 or ah > 6 or bw > 5 or bh > 6:
            return False
        # Require >= 4.5 cells (~18px at 720p) center separation so split strokes of one glyph do not match.
        center_dx2 = abs((ax0 + ax1) - (bx0 + bx1))
        center_dy2 = abs((ay0 + ay1) - (by0 + by1))
        if max(center_dx2, center_dy2) < 9:
            return False
        a_mass = a_pos + a_neg
        b_mass = b_pos + b_neg
        # A rigid cursor moving onto a toggled control gains both footprint area and mass at that end.
        heavy_area, light_area = (aw * ah, bw * bh) if a_mass >= b_mass else (bw * bh, aw * ah)
        if heavy_area * 2 > light_area * 3 and max(a_mass, b_mass) * 4 > min(a_mass, b_mass) * 5:
            return False
        return (
            min(a_pos, a_neg) * 4 < max(a_pos, a_neg) or min(b_pos, b_neg) * 4 < max(b_pos, b_neg)
        ) and min(a_mass, b_mass) * 9 >= max(a_mass, b_mass) * 4
    if len(components) == 1:
        x0, y0, x1, y1, pos_mass, neg_mass = components[0]
        width = x1 - x0 + 1
        height = y1 - y0 + 1
        # Upper-left arrow cursor silhouette: tall compact monopolar wedge with empty right corners.
        return (
            3 <= width <= 5
            and 4 <= height <= 6
            and height >= width
            and min(pos_mass, neg_mass) * 4 < max(pos_mass, neg_mass)
            and abs(changed.get((x1, y0), 0)) == 0
            and abs(changed.get((x1, y1), 0)) <= 15
        )
    return False


def _merge_nearby(
    components: list[tuple[int, int, int, int, int, int]],
) -> list[tuple[int, int, int, int]]:
    """Merge clusters within 2 cells so split strokes of one glyph or short word are judged together."""
    merged: list[tuple[int, int, int, int]] = []
    used = [False] * len(components)
    for i, comp in enumerate(components):
        if used[i]:
            continue
        used[i] = True
        x0, y0, x1, y1, pos_mass, neg_mass = comp
        grew = True
        while grew:
            grew = False
            for j, other in enumerate(components):
                if used[j]:
                    continue
                ox0, oy0, ox1, oy1, o_pos, o_neg = other
                if ox0 <= x1 + 2 and ox1 >= x0 - 2 and oy0 <= y1 + 2 and oy1 >= y0 - 2:
                    used[j] = True
                    x0 = min(x0, ox0)
                    y0 = min(y0, oy0)
                    x1 = max(x1, ox1)
                    y1 = max(y1, oy1)
                    pos_mass += o_pos
                    neg_mass += o_neg
                    grew = True
        merged.append((x1 - x0 + 1, y1 - y0 + 1, pos_mass, neg_mass))
    return merged


def _pixels_changed(before: bytes, after: bytes) -> bool:
    a = Image.frombytes("L", _SIZE, before)
    b = Image.frombytes("L", _SIZE, after)
    diff = ImageChops.difference(a, b)
    hist = diff.histogram()
    # Scrolls, dialogs, menus, buttons, highlights and faint overlays trigger immediately,
    # which also caps the sparse component scan below at < 300 changed cells.
    total_above_floor = sum(hist[_NOISE_FLOOR:])
    if not total_above_floor:
        return False
    if sum(hist[16:]) >= 120 or total_above_floor >= 300:
        return True
    # Ignore top/bottom OS status/clock bar micro-updates and rigid pointer moves/entries.
    changed, components = _extract_components(before, after, diff)
    if not components or _is_pointer_change(changed, components):
        return False
    for width, height, pos_mass, neg_mass in _merge_nearby(components):
        # Co-located opposite-polarity change: counter digit updates or typing over a placeholder.
        if min(pos_mass, neg_mass) >= 16:
            return True
        # Ignore a lone thin vertical blinking text caret (monopolar, <= 8px wide at 720p).
        if width <= 2 and height >= 3:
            continue
        # Real monopolar UI controls (16px+ tick/filled checkboxes) and short horizontal text runs.
        mass = pos_mass + neg_mass
        if mass >= 440 or (width >= 5 and mass >= 180):
            return True
    return False


@dataclass(frozen=True)
class FrameVisual:
    """Retain only the comparison data, never the full screenshot or accessibility tree."""

    digest: str = ""
    window_title: str | None = None
    fingerprint: bytes | None = field(default=None, repr=False)

    @classmethod
    def from_frame(cls, frame: FrameRecord) -> FrameVisual:
        if not frame.digest:
            return cls()
        return cls(frame.digest, frame.window_title, frame.fingerprint)

    def changed(self, frame: FrameRecord | FrameVisual) -> bool | None:
        if (
            self.window_title is not None
            and frame.window_title is not None
            and self.window_title != frame.window_title
        ):
            return True
        if not self.digest or not frame.digest:
            return None
        if self.digest == frame.digest:
            return False
        if (
            self.fingerprint is None
            or frame.fingerprint is None
            or len(self.fingerprint) != _BYTES
            or len(frame.fingerprint) != _BYTES
        ):
            return None
        return _pixels_changed(self.fingerprint, frame.fingerprint)


def has_loading_animation(first: FrameVisual, previous: FrameVisual, current: FrameVisual) -> bool:
    """Give a tiny advancing progress counter another WAIT, even below the action threshold."""
    digests = {first.digest, previous.digest, current.digest}
    if "" in digests or len(digests) < 3:
        return False
    if (
        first.fingerprint is None
        or previous.fingerprint is None
        or current.fingerprint is None
        or len(first.fingerprint) != _BYTES
        or len(previous.fingerprint) != _BYTES
        or len(current.fingerprint) != _BYTES
    ):
        return False
    a = Image.frombytes("L", _SIZE, first.fingerprint)
    b = Image.frombytes("L", _SIZE, previous.fingerprint)
    c = Image.frombytes("L", _SIZE, current.fingerprint)
    # Require consecutive changes at the same site, away from the clock bars.
    # Exclude diffuse JPEG noise, moving pointers and two-state blinking carets.
    ab = ImageChops.difference(a, b)
    bc = ImageChops.difference(b, c)
    bounds = ImageChops.lighter(ab, bc).getbbox()
    if bounds is None or not ImageChops.darker(ab, bc).getbbox():
        return False
    left, top, right, bottom = bounds
    peak = max(ImageChops.difference(a, c).tobytes())
    return (
        top >= _BAR_MARGIN
        and bottom <= _SIZE[1] - _BAR_MARGIN
        and right - left <= 8
        and bottom - top <= 8
        and peak >= 4
    )
