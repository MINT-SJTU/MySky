"""Abstract runtime contract for desktop screen capture and input dispatch."""

from __future__ import annotations

import contextlib
import hashlib
import io
import logging
import threading
import time
from abc import ABC, abstractmethod
from collections.abc import Callable, Iterator
from dataclasses import dataclass, field, replace
from typing import Any, Literal

from PIL import Image

from ..protocol import (
    DEFAULT_AX_MAX_DEPTH,
    ActionKind,
    DesktopAction,
    ExecutionReceipt,
    FrameRecord,
    HeldPointer,
    MouseButton,
    NormCoord,
    now_ms,
)

_LOGGER = logging.getLogger(__name__)

# Module-level thread-local stores eliminate lazy per-instance TLS init races across worker threads.
_PINNED_BOUNDS_TLS = threading.local()
_PINNED_PREP_TLS = threading.local()


class DispatchAborted(RuntimeError):
    """Raised mid-dispatch when a post-step safety, cancel, or takeover check aborts."""

    def __init__(self, kind: Literal["cancelled", "blocked"], reason: str) -> None:
        super().__init__(reason)
        self.kind = kind
        self.reason = reason


class PointerStuck(RuntimeError):
    """Raised when OS mouse-up fails after retries and the physical button may remain pressed."""


def _normalize_held_action(action: DesktopAction) -> DesktopAction:
    if action.kind is ActionKind.MOVE:
        return replace(action, kind=ActionKind.DRAG_MOVE)
    if action.kind is ActionKind.NOOP and action.reason == "skydive_release":
        return DesktopAction(kind=ActionKind.RELEASE, risk=action.risk, label=action.label)
    return action


class PointerLease:
    """Single-source cross-turn mouse-hold lease shared across real and virtual runtimes."""

    def __init__(
        self,
        os_up: Callable[[MouseButton, tuple[int, int]], None],
        *,
        max_hold_s: float = 15.0,
        retry_attempts: int = 3,
        retry_delay_s: float = 0.025,
    ) -> None:
        self._os_up = os_up
        self._lock = threading.RLock()
        self._gen = 0
        self._held: HeldPointer | None = None
        self._px: tuple[int, int] | None = None
        self._timer: threading.Timer | None = None
        self._stuck = False
        self._on_stuck: Callable[[], None] | None = None
        self.max_hold_s = max_hold_s
        self._retry_attempts = max(1, retry_attempts)
        self._retry_delay_s = max(0.0, retry_delay_s)

    @property
    def held(self) -> HeldPointer | None:
        with self._lock:
            return self._held

    @property
    def stuck(self) -> bool:
        with self._lock:
            return self._stuck

    def snapshot(
        self, *, allow_stuck: bool = False
    ) -> tuple[HeldPointer | None, tuple[int, int] | None, int]:
        with self._lock:
            if self._stuck and not allow_stuck:
                raise PointerStuck("pointer_release_failed")
            return self._held, self._px, self._gen

    def _arm_watchdog_locked(self, expected_gen: int | None) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if expected_gen is None or float(self.max_hold_s) <= 0.0:
            return
        timer = threading.Timer(float(self.max_hold_s), self._on_timeout, args=(expected_gen,))
        timer.daemon = True
        self._timer = timer
        timer.start()

    def set_on_stuck(self, cb: Callable[[], None] | None) -> None:
        with self._lock:
            self._on_stuck = cb

    def _on_timeout(self, expected_gen: int) -> None:
        cb: Callable[[], None] | None = None
        with self._lock:
            if self._gen == expected_gen and self._held is not None:
                self.release_all(suppress_stuck=True)
                if self._stuck:
                    cb = self._on_stuck
        if cb is not None:
            with contextlib.suppress(Exception):
                cb()

    def _run_os_up(self, button: MouseButton, px: tuple[int, int]) -> None:
        last_exc: Exception | None = None
        for attempt in range(self._retry_attempts):
            try:
                self._os_up(button, px)
                return
            except Exception as exc:
                last_exc = exc
                if attempt + 1 < self._retry_attempts and self._retry_delay_s > 0.0:
                    time.sleep(self._retry_delay_s)
        raise PointerStuck(
            f"pointer_release_failed:{type(last_exc).__name__ if last_exc else 'unknown'}"
        ) from last_exc

    def _rollback_press_locked(
        self, button: MouseButton, coord: NormCoord, px: tuple[int, int]
    ) -> None:
        self._gen += 1
        self._arm_watchdog_locked(None)
        try:
            self._run_os_up(button, px)
        except PointerStuck:
            self._held = HeldPointer(button=button, x=coord.x, y=coord.y)
            self._px = px
            self._stuck = True
            raise

    def press(
        self,
        button: MouseButton,
        coord: NormCoord,
        px: tuple[int, int],
        os_down: Callable[[MouseButton, tuple[int, int]], None],
        *,
        abort_check: Callable[[], bool] | None = None,
    ) -> int:
        with self._lock:
            if self._stuck or self._held is not None:
                self.release_all()
            if abort_check is not None and abort_check():
                raise DispatchAborted("cancelled", "cancelled")
            my_gen = self._gen
        try:
            os_down(button, px)
        except BaseException:
            with self._lock:
                self._rollback_press_locked(button, coord, px)
            raise
        with self._lock:
            if self._gen != my_gen or (abort_check is not None and abort_check()):
                self._rollback_press_locked(button, coord, px)
                raise DispatchAborted("cancelled", "cancelled")
            self._gen += 1
            self._held = HeldPointer(button=button, x=coord.x, y=coord.y)
            self._px = px
            self._stuck = False
            self._arm_watchdog_locked(self._gen)
            return self._gen

    def record_step(self, px: tuple[int, int]) -> None:
        with self._lock:
            if self._held is not None:
                self._px = px

    def touch(self, expected_gen: int, coord: NormCoord, px: tuple[int, int]) -> None:
        with self._lock:
            if self._stuck:
                raise PointerStuck("pointer_release_failed")
            if self._gen != expected_gen or self._held is None:
                raise RuntimeError("no_held_pointer")
            self._gen += 1
            self._held = HeldPointer(button=self._held.button, x=coord.x, y=coord.y)
            self._px = px
            self._arm_watchdog_locked(self._gen)

    def prepare_action(self, action: DesktopAction) -> DesktopAction:
        """Recover stuck state, promote held `MOVE`/`skydive_release`, and release conflicts."""
        with self._lock:
            if self._stuck and action.kind is not ActionKind.RELEASE:
                self.release_all()
            if self._held is not None:
                action = _normalize_held_action(action)
                if action.kind in HELD_POINTER_CONFLICT_ACTIONS or action.kind in {
                    ActionKind.DONE,
                    ActionKind.ASK,
                }:
                    self.release_all()
        return action

    def release_all(
        self,
        *,
        target_px: tuple[int, int] | None = None,
        suppress_stuck: bool = False,
    ) -> bool:
        with self._lock:
            self._gen += 1
            self._arm_watchdog_locked(None)
            held = self._held
            if held is None:
                return False
            try:
                release_px = target_px if target_px is not None else (self._px or (0, 0))
                self._run_os_up(held.button, release_px)
            except PointerStuck:
                self._stuck = True
                if suppress_stuck:
                    _LOGGER.warning("OS mouse-up failed after %d attempts", self._retry_attempts)
                    return False
                raise
            self._held = None
            self._px = None
            self._stuck = False
            return True


_POINTER_TARGET_ACTIONS = frozenset(
    {
        ActionKind.CLICK,
        ActionKind.DOUBLE_CLICK,
        ActionKind.RIGHT_CLICK,
        ActionKind.MOVE,
        ActionKind.DRAG_START,
        ActionKind.DRAG_MOVE,
        ActionKind.SCROLL,
    }
)

HELD_POINTER_CONFLICT_ACTIONS = frozenset(
    {
        ActionKind.CLICK,
        ActionKind.DOUBLE_CLICK,
        ActionKind.RIGHT_CLICK,
        ActionKind.DRAG,
        ActionKind.DRAG_START,
        ActionKind.SCROLL,
        ActionKind.TYPE_TEXT,
        ActionKind.HOTKEY,
        ActionKind.OPEN_APP,
    }
)


def _pointer_coord(action: DesktopAction) -> NormCoord | None:
    if action.kind is ActionKind.DRAG:
        return action.end_target
    if action.kind is ActionKind.DRAG_START:
        return action.end_target or action.target
    if action.kind is ActionKind.RELEASE:
        return action.target
    if action.kind in _POINTER_TARGET_ACTIONS:
        return action.target
    return None


@dataclass(frozen=True)
class WindowInfo:
    title: str = ""
    app_name: str = ""
    window_id: str = ""
    readable: bool = True
    owner_name: str = ""
    handoff_target_id: str = ""
    bounds: tuple[int, int, int, int] | None = field(default=None, compare=False)
    bundle_id: str = ""


def compute_frame_digest(image: Image.Image) -> str:
    """Compute a fast 64-bit grayscale thumbnail digest before any JPEG encoding."""
    reduced = image.reduce(8) if image.width >= 768 and image.height >= 480 else image
    thumb = reduced.convert("L").resize((96, 60), Image.Resampling.BILINEAR).tobytes()
    return hashlib.sha256(thumb).hexdigest()[:16]


def encode_frame_jpeg(
    image: Image.Image,
    *,
    max_width: int = 1280,
    quality: int = 80,
    digest: str | None = None,
) -> tuple[bytes, str]:
    """Resize if wider than `max_width`, encode JPEG, and return `(bytes, sha256_prefix)`."""
    frame_digest = digest or compute_frame_digest(image)
    rgb = image if image.mode == "RGB" else image.convert("RGB")
    if rgb.width > max_width:
        new_h = max(1, round(rgb.height * (max_width / rgb.width)))
        factor = rgb.width // max_width
        if factor >= 2:
            rgb = rgb.reduce(factor)
        if rgb.size != (max_width, new_h):
            rgb = rgb.resize((max_width, new_h), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    rgb.save(buf, format="JPEG", quality=quality)
    return buf.getvalue(), frame_digest


class DesktopRuntime(ABC):
    """Extension point for integrating a real OS display or custom simulator.

    Implement the five abstract methods below; `capture_frame()` and
    `capture_if_changed()` automatically handle thumbnail hashing and JPEG resizing.
    """

    @abstractmethod
    def screen_size(self) -> tuple[int, int]:
        """Return `(width, height)` of the observed display surface."""
        raise NotImplementedError

    def screen_bounds(self) -> tuple[int, int, int, int]:
        """Return `(origin_x, origin_y, width, height)` for the active display surface."""
        width, height = self.screen_size()
        return (0, 0, width, height)

    def _get_pinned_bounds(self) -> tuple[int, int, int, int] | None:
        mapping: dict[int, tuple[int, int, int, int]] | None = getattr(
            _PINNED_BOUNDS_TLS, "by_runtime", None
        )
        return mapping.get(id(self)) if mapping is not None else None

    def _effective_screen_bounds(self) -> tuple[int, int, int, int]:
        """Return thread-pinned display bounds when active, else query `screen_bounds()`."""
        pinned = self._get_pinned_bounds()
        return pinned if pinned is not None else self.screen_bounds()

    @contextlib.contextmanager
    def pin_screen_bounds(self, bounds: tuple[int, int, int, int] | None) -> Iterator[None]:
        """Pin pre-resolved display bounds on the current thread for baseline + dispatch reuse."""
        if bounds is None:
            yield
            return
        mapping: dict[int, tuple[int, int, int, int]] | None = getattr(
            _PINNED_BOUNDS_TLS, "by_runtime", None
        )
        if mapping is None:
            mapping = {}
            _PINNED_BOUNDS_TLS.by_runtime = mapping
        key = id(self)
        had_prev = key in mapping
        prev = mapping.get(key)
        mapping[key] = bounds
        try:
            yield
        finally:
            if had_prev and prev is not None:
                mapping[key] = prev
            else:
                mapping.pop(key, None)

    def resolve_action_bounds(self, action: DesktopAction) -> tuple[int, int, int, int] | None:
        """Query `screen_bounds()` once if `action` uses screen coordinates, else return None."""
        if action.kind is ActionKind.RELEASE and self.held_pointer is None:
            return None
        needs_bounds = _pointer_coord(action) is not None or action.kind in {
            ActionKind.DRAG,
            ActionKind.SCROLL,
        }
        if not needs_bounds:
            return None
        ox, oy, width, height = self.screen_bounds()
        if width <= 0 or height <= 0:
            raise ValueError(f"Invalid display bounds ({ox}, {oy}, {width}, {height})")
        return (ox, oy, width, height)

    def prepare_action(self, action: DesktopAction) -> dict[str, Any] | None:
        """Perform non-input preparation (e.g. scroll anchor or app lookup) BEFORE the final live
        safety & cancellation check so no blocking subprocess runs between verification
        and the first OS input event.
        """
        _ = action
        return None

    def requires_stable_window_id(self) -> bool:
        """Return True when mutating actions require a verifiable OS-level window identifier."""
        return False

    def uses_independent_cursor(self, action: DesktopAction | None = None) -> bool:
        """Return True when `action` uses an independent virtual cursor without moving the OS pointer."""
        _ = action
        return False

    def green_cursor_position(self) -> tuple[int, int] | None:
        """Return the independent green cursor's logical screen `(x, y)` position, if tracked."""
        return None

    def configure_protection_predicates(
        self,
        *,
        is_protected_title: Callable[[str], bool] | None = None,
        is_protected_bundle_id: Callable[[str], bool] | None = None,
    ) -> None:
        """Register live protected-window predicates for non-dispatch runtime hooks (e.g. AX warm-up)."""
        _ = (is_protected_title, is_protected_bundle_id)

    def _get_pinned_prep(self) -> dict[str, Any] | None:
        mapping: dict[int, dict[str, Any]] | None = getattr(_PINNED_PREP_TLS, "by_runtime", None)
        return mapping.get(id(self)) if mapping is not None else None

    def _is_dispatch_cancelled(self) -> bool:
        prep = self._get_pinned_prep()
        check = prep.get("_is_cancelled") if prep is not None else None
        return bool(check()) if callable(check) else False

    def _recheck_before_input(self, expected_pointer: tuple[int, int] | None = None) -> None:
        """Re-run controller cancel/focus/takeover check before a subsequent OS input phase."""
        prep = self._get_pinned_prep()
        recheck = prep.get("_recheck") if prep is not None else None
        if callable(recheck):
            recheck(expected_pointer)

    @contextlib.contextmanager
    def pin_action_prep(self, prep: dict[str, Any] | None) -> Iterator[None]:
        """Pin pre-dispatch preparation results on the current thread across `dispatch()`."""
        if prep is None:
            yield
            return
        mapping: dict[int, dict[str, Any]] | None = getattr(_PINNED_PREP_TLS, "by_runtime", None)
        if mapping is None:
            mapping = {}
            _PINNED_PREP_TLS.by_runtime = mapping
        key = id(self)
        had_prev = key in mapping
        prev = mapping.get(key)
        mapping[key] = prep
        try:
            yield
        finally:
            if had_prev and prev is not None:
                mapping[key] = prev
            else:
                mapping.pop(key, None)

    def _pinned_scroll_target(self) -> tuple[int, int] | None:
        """Return validated `(x, y)` fallback scroll target from pinned prep, if any."""
        prep = self._get_pinned_prep()
        scroll_pt = prep.get("scroll_target_px") if prep is not None else None
        if (
            isinstance(scroll_pt, tuple)
            and len(scroll_pt) == 2
            and isinstance(scroll_pt[0], int)
            and not isinstance(scroll_pt[0], bool)
            and isinstance(scroll_pt[1], int)
            and not isinstance(scroll_pt[1], bool)
        ):
            return scroll_pt
        return None

    def expected_pointer_after(self, action: DesktopAction) -> tuple[int, int] | None:
        """Return the deterministic device pixel `(x, y)` where `action` leaves the pointer, or None."""
        if action.kind is ActionKind.RELEASE and self.held_pointer is None:
            return None
        coord = _pointer_coord(action)
        if coord is None:
            return self._pinned_scroll_target() if action.kind is ActionKind.SCROLL else None
        ox, oy, width, height = self._effective_screen_bounds()
        rx, ry = coord.to_device_px(width, height)
        return (ox + rx, oy + ry)

    @property
    def held_pointer(self) -> HeldPointer | None:
        """Return the active cross-turn held mouse button & normalized coordinate, or None."""
        return None

    @property
    def pointer_stuck(self) -> bool:
        """Return True when OS mouse-up failed after retries and the button may still be down."""
        return False

    def set_max_hold_s(self, seconds: float) -> None:
        """Configure the independent watchdog timeout for cross-turn pointer holds."""
        _ = seconds

    def set_on_pointer_stuck(self, cb: Callable[[], None] | None) -> None:
        """Register a callback invoked if the background watchdog fails to release the pointer."""
        _ = cb

    def resolve_held_action(self, action: DesktopAction) -> DesktopAction:
        """Single-source normalization of held `MOVE` -> `DRAG_MOVE` and `skydive_release`."""
        return _normalize_held_action(action) if self.held_pointer is not None else action

    def release_held_pointer(self) -> bool:
        """Idempotently release any active cross-turn held mouse button. Returns True iff released."""
        return False

    @abstractmethod
    def capture_image(self) -> Image.Image:
        """Capture the current RGB screenshot."""
        raise NotImplementedError

    @abstractmethod
    def foreground_window(self) -> WindowInfo:
        """Inspect the active foreground window title/app for safety gating."""
        raise NotImplementedError

    @abstractmethod
    def pointer_position(self) -> tuple[int, int] | None:
        """Return current cursor `(x, y)` in display coordinates, or `None` if unavailable."""
        raise NotImplementedError

    @abstractmethod
    def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
        """Execute one safety-approved `DesktopAction` and return an `ExecutionReceipt`."""
        raise NotImplementedError

    @staticmethod
    def _is_frame_protected(
        frame: FrameRecord,
        *,
        is_protected_title: Callable[[str], bool] | None = None,
        is_protected_bundle_id: Callable[[str], bool] | None = None,
        extra_titles: tuple[str, ...] = (),
    ) -> bool:
        if is_protected_bundle_id is not None and any(
            bool(bid and is_protected_bundle_id(bid))
            for bid in (frame.pre_window_bundle_id, frame.window_bundle_id)
        ):
            return True
        if is_protected_title is not None:
            for cand in (
                frame.pre_window_app,
                frame.pre_window_owner,
                frame.pre_window_title,
                frame.window_app,
                frame.window_owner,
                frame.window_title,
                *extra_titles,
            ):
                if cand and is_protected_title(cand):
                    return True
        return False

    def capture_ax_tree(
        self,
        frame: FrameRecord,
        *,
        max_nodes: int = 120,
        max_depth: int = DEFAULT_AX_MAX_DEPTH,
        timeout_ms: int = 80,
        max_chars: int = 3200,
        is_protected_title: Callable[[str], bool] | None = None,
        is_protected_bundle_id: Callable[[str], bool] | None = None,
    ) -> str:
        """Extract a compact normalized `[0, 1000]` UI accessibility tree for a verified frame."""
        _ = (
            frame,
            max_nodes,
            max_depth,
            timeout_ms,
            max_chars,
            is_protected_title,
            is_protected_bundle_id,
        )
        return ""

    def capture_frame(
        self,
        frame_seq: int,
        *,
        max_width: int = 1280,
        quality: int = 80,
    ) -> FrameRecord:
        win_before = self.foreground_window()
        img = self.capture_image()
        win_after = self.foreground_window()
        jpeg_bytes, digest = encode_frame_jpeg(img, max_width=max_width, quality=quality)
        return FrameRecord(
            frame_seq=frame_seq,
            captured_ms=now_ms(),
            width=img.width,
            height=img.height,
            jpeg_bytes=jpeg_bytes,
            digest=digest,
            window_title=win_after.title,
            window_app=win_after.app_name,
            window_owner=win_after.owner_name,
            window_id=win_after.window_id,
            window_readable=bool(win_before.readable and win_after.readable),
            window_stable=bool(win_before == win_after),
            pre_window_title=win_before.title,
            pre_window_app=win_before.app_name,
            pre_window_owner=win_before.owner_name,
            pre_window_id=win_before.window_id,
            pre_handoff_target_id=win_before.handoff_target_id,
            handoff_target_id=win_after.handoff_target_id,
            pre_window_bundle_id=win_before.bundle_id,
            window_bundle_id=win_after.bundle_id,
        )

    def capture_if_changed(
        self,
        frame_seq: int,
        *,
        last_digest: str,
        force: bool = False,
        max_width: int = 1280,
        quality: int = 80,
        pre_capture_allow: Callable[[WindowInfo], bool] | None = None,
    ) -> FrameRecord | None:
        """Capture and hash first; skip pixel grab if disallowed or JPEG if screen is unchanged."""
        win_before = self.foreground_window()
        if pre_capture_allow is not None and not pre_capture_allow(win_before):
            return None
        img = self.capture_image()
        digest = compute_frame_digest(img)
        if not force and digest == last_digest:
            return None
        win_after = self.foreground_window()
        jpeg_bytes, _ = encode_frame_jpeg(img, max_width=max_width, quality=quality, digest=digest)
        return FrameRecord(
            frame_seq=frame_seq,
            captured_ms=now_ms(),
            width=img.width,
            height=img.height,
            jpeg_bytes=jpeg_bytes,
            digest=digest,
            window_title=win_after.title,
            window_app=win_after.app_name,
            window_owner=win_after.owner_name,
            window_id=win_after.window_id,
            window_readable=bool(win_before.readable and win_after.readable),
            window_stable=bool(win_before == win_after),
            pre_window_title=win_before.title,
            pre_window_app=win_before.app_name,
            pre_window_owner=win_before.owner_name,
            pre_window_id=win_before.window_id,
            pre_handoff_target_id=win_before.handoff_target_id,
            handoff_target_id=win_after.handoff_target_id,
            pre_window_bundle_id=win_before.bundle_id,
            window_bundle_id=win_after.bundle_id,
        )
