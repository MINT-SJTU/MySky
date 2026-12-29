"""Compact screen comparisons for action feedback, independent of exact frame deduplication."""

from __future__ import annotations

import io
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from PIL import Image, ImageChops, ImageFilter

if TYPE_CHECKING:
    from .protocol import FrameRecord

_SIZE = (128, 72)
_CLIPPED = [min(value, 10) for value in range(256)]


def visual_fingerprint(image: Image.Image) -> bytes:
    """Average roughly 10x10 desktop pixels per grayscale sample at 720p."""
    # At 720p, first average 8x8 blocks just like the JPEG decoder's 1/8 draft.
    gray = image.convert("L")
    return gray.resize(_SIZE, Image.Resampling.BILINEAR, reducing_gap=1.25).tobytes()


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


def _pixels_changed(before: bytes, after: bytes) -> bool:
    a = Image.frombytes("L", _SIZE, before)
    b = Image.frombytes("L", _SIZE, after)
    # Scrolls and menus typically change at least 0.35% of samples by 16 gray levels.
    significant = sum(ImageChops.difference(a, b).histogram()[16:])
    if significant >= 32:
        return True
    if not significant:
        return False
    # A moving pointer lightens one spot and darkens another. Count the two
    # directions separately so nearby impressions do not add up to a button.
    return _local_change(a, b) or _local_change(b, a)


def _local_change(a: Image.Image, b: Image.Image) -> bool:
    delta = ImageChops.subtract(a, b, offset=-8)
    # A filled 16px checkbox peaks at 28+ after the noise floor, a small pointer at
    # 20-23. Use overlapping windows so a control can straddle any sample boundary.
    local = delta.filter(ImageFilter.BoxBlur(1))
    if any(local.crop((1, 1, _SIZE[0] - 1, _SIZE[1] - 1)).histogram()[24:]):
        return True
    # Text and highlights are wide but often faint. Cap each contribution to keep
    # isolated high-contrast pixels from dominating a seven-sample horizontal run.
    row = delta.point(_CLIPPED).filter(ImageFilter.BoxBlur((3, 0)))
    return any(row.crop((3, 0, _SIZE[0] - 3, _SIZE[1])).histogram()[5:])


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
        if self.fingerprint is None or frame.fingerprint is None:
            return True
        return _pixels_changed(self.fingerprint, frame.fingerprint)


def has_loading_animation(first: FrameVisual, previous: FrameVisual, current: FrameVisual) -> bool:
    """Give a tiny advancing progress counter another WAIT, even below the action threshold."""
    digests = {first.digest, previous.digest, current.digest}
    if "" in digests or len(digests) < 3:
        return False
    if first.fingerprint is None or previous.fingerprint is None or current.fingerprint is None:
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
        top >= 4
        and bottom <= _SIZE[1] - 4
        and right - left <= 3
        and bottom - top <= 3
        and 4 <= peak < 16
    )
