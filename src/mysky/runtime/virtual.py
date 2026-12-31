"""Deterministic headless virtual desktop for repeatable offline & CI E2E testing."""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field

from PIL import Image, ImageDraw

from ..protocol import (
    COORD_MAX,
    COORD_MIN,
    DEFAULT_AX_MAX_DEPTH,
    ActionKind,
    DesktopAction,
    ExecutionReceipt,
    FrameRecord,
    HeldPointer,
    MouseButton,
    truncate_ax_tree,
)
from .base import DesktopRuntime, PointerLease, PointerStuck, WindowInfo


@dataclass
class VirtualButton:
    name: str
    x1: int
    y1: int
    x2: int
    y2: int
    color: tuple[int, int, int] = (46, 125, 233)
    clicked_count: int = 0

    def contains(self, px: int, py: int) -> bool:
        return self.x1 <= px <= self.x2 and self.y1 <= py <= self.y2

    @property
    def center(self) -> tuple[int, int]:
        return ((self.x1 + self.x2) // 2, (self.y1 + self.y2) // 2)


@dataclass
class VirtualDesktopRuntime(DesktopRuntime):
    """Self-contained interactive PIL desktop canvas with verifiable state transitions."""

    width: int = 1280
    height: int = 720
    window_title: str = "MySky Virtual Workspace"
    window_id: str = "virtual-main"
    buttons: list[VirtualButton] = field(default_factory=list)
    typed_text: str = ""
    opened_apps: list[str] = field(default_factory=list)
    hotkeys: list[tuple[str, ...]] = field(default_factory=list)
    annotations: list[tuple[int, int, str]] = field(default_factory=list)
    scroll_total: int = 0
    pointer_px: tuple[int, int] = (640, 360)
    alert_banner: str = ""
    drag_path: list[tuple[str, str, int, int]] = field(default_factory=list)
    _pointer_lease: PointerLease = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._pointer_lease = PointerLease(os_up=self._virtual_mouse_up)
        if not self.buttons:
            self.buttons = [
                VirtualButton("CONFIRM", 540, 310, 740, 410, (37, 99, 235)),
                VirtualButton("CANCEL", 980, 40, 1180, 120, (220, 38, 38)),
                VirtualButton("SEARCH", 340, 150, 940, 210, (55, 65, 81)),
            ]

    def screen_size(self) -> tuple[int, int]:
        return (self.width, self.height)

    def foreground_window(self) -> WindowInfo:
        return WindowInfo(
            title=self.window_title,
            app_name="VirtualDesktop",
            window_id=self.window_id,
            readable=True,
        )

    def pointer_position(self) -> tuple[int, int]:
        return self.pointer_px

    @property
    def held_pointer(self) -> HeldPointer | None:
        return self._pointer_lease.held

    @property
    def pointer_stuck(self) -> bool:
        return self._pointer_lease.stuck

    def set_max_hold_s(self, seconds: float) -> None:
        self._pointer_lease.max_hold_s = float(seconds)

    def set_on_pointer_stuck(self, cb: Callable[[], None] | None) -> None:
        self._pointer_lease.set_on_stuck(cb)

    def _virtual_mouse_down(self, _button: MouseButton, px: tuple[int, int]) -> None:
        self.pointer_px = px

    def _virtual_mouse_up(self, button: MouseButton, px: tuple[int, int]) -> None:
        held = self._pointer_lease.held
        nx, ny = (held.x, held.y) if held is not None else px
        self.drag_path.append(("release", button, nx, ny))

    def release_held_pointer(self) -> bool:
        return self._pointer_lease.release_all()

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
        """Generate a normalized `[0, 1000]` accessibility tree for virtual canvas elements."""
        _ = (max_depth, timeout_ms)
        if not frame.window_stable or not frame.window_readable or max_nodes <= 0 or max_chars <= 0:
            return ""
        if self._is_frame_protected(
            frame,
            is_protected_title=is_protected_title,
            is_protected_bundle_id=is_protected_bundle_id,
            extra_titles=(self.window_title,),
        ):
            return ""

        def _norm(val: float, extent: int) -> int:
            return max(COORD_MIN, min(COORD_MAX, round(val * COORD_MAX / float(extent))))

        lines: list[str] = []

        def _append_elem(role: str, raw_label: str, x1: int, y1: int, x2: int, y2: int) -> None:
            if len(lines) >= max_nodes or self.width <= 0 or self.height <= 0:
                return
            nx1, nx2 = _norm(max(0, x1), self.width), _norm(min(self.width, x2), self.width)
            ny1, ny2 = _norm(max(0, y1), self.height), _norm(min(self.height, y2), self.height)
            if nx2 <= nx1 or ny2 <= ny1:
                return
            cx = _norm((max(0, x1) + min(self.width, x2)) * 0.5, self.width)
            cy = _norm((max(0, y1) + min(self.height, y2)) * 0.5, self.height)
            clean = " ".join(raw_label.split())
            quoted = f' "{clean}"' if clean else ""
            lines.append(
                f"[e{len(lines) + 1}] {role}{quoted} @({cx},{cy}) [{nx1},{ny1},{nx2},{ny2}]"
            )

        if self.alert_banner:
            _append_elem("text", self.alert_banner, 40, 46, self.width - 40, 100)
        for btn in self.buttons:
            label = f"{btn.name} ({btn.clicked_count})" if btn.clicked_count else btn.name
            _append_elem("button", label, btn.x1, btn.y1, btn.x2, btn.y2)
        if self.typed_text:
            _append_elem("text_field", "INPUT", 340, 460, 940, 520)

        return truncate_ax_tree("\n".join(lines), max_chars=max_chars)

    def capture_image(self) -> Image.Image:
        img = Image.new("RGB", (self.width, self.height), (18, 24, 38))
        draw = ImageDraw.Draw(img)
        draw.rectangle([0, 0, self.width, 36], fill=(30, 41, 59))
        draw.text((16, 12), self.window_title, fill=(226, 232, 240))

        if self.alert_banner:
            draw.rectangle([40, 46, self.width - 40, 100], fill=(185, 28, 28))
            draw.text((60, 66), self.alert_banner, fill=(255, 255, 255))

        for btn in self.buttons:
            fill = (22, 163, 74) if btn.clicked_count > 0 else btn.color
            draw.rectangle(
                [btn.x1, btn.y1, btn.x2, btn.y2], fill=fill, outline=(255, 255, 255), width=2
            )
            label = f"{btn.name} ({btn.clicked_count})" if btn.clicked_count else btn.name
            draw.text((btn.x1 + 14, btn.y1 + 16), label, fill=(255, 255, 255))

        if self.typed_text:
            draw.rectangle(
                [340, 460, 940, 520], fill=(15, 23, 42), outline=(148, 163, 184), width=2
            )
            draw.text((356, 482), f"INPUT: {self.typed_text}", fill=(248, 250, 252))

        for ax, ay, alabel in self.annotations[-5:]:
            draw.ellipse([ax - 12, ay - 12, ax + 12, ay + 12], outline=(250, 204, 21), width=3)
            if alabel:
                draw.text((ax + 16, ay - 8), alabel, fill=(250, 204, 21))

        px, py = self.pointer_px
        if self.held_pointer is not None:
            draw.ellipse([px - 8, py - 8, px + 8, py + 8], outline=(249, 115, 22), width=2)
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(249, 115, 22))
        else:
            draw.ellipse([px - 5, py - 5, px + 5, py + 5], fill=(255, 255, 255))
        return img

    def dispatch(self, action: DesktopAction, action_id: str) -> ExecutionReceipt:
        t0 = time.perf_counter()
        changed = False
        try:
            action = self._pointer_lease.prepare_action(action)
            eff_kind = action.kind
            detail = eff_kind.value
            if eff_kind in {
                ActionKind.CLICK,
                ActionKind.DOUBLE_CLICK,
                ActionKind.RIGHT_CLICK,
                ActionKind.MOVE,
            }:
                assert action.target is not None
                px, py = action.target.to_device_px(self.width, self.height)
                self.pointer_px = (px, py)
                if eff_kind is ActionKind.MOVE:
                    detail = f"moved to ({px}, {py})"
                else:
                    hit = next((b for b in self.buttons if b.contains(px, py)), None)
                    if hit is not None:
                        hit.clicked_count += 2 if eff_kind is ActionKind.DOUBLE_CLICK else 1
                        changed = True
                        detail = f"{eff_kind.value} hit '{hit.name}' at ({px}, {py})"
                    else:
                        detail = f"{eff_kind.value} at ({px}, {py}) (no button hit)"
            elif eff_kind is ActionKind.DRAG:
                assert action.target is not None and action.end_target is not None
                sx, sy = action.target.to_device_px(self.width, self.height)
                ex, ey = action.end_target.to_device_px(self.width, self.height)
                self.pointer_px = (ex, ey)
                changed = True
                detail = f"dragged ({sx}, {sy}) -> ({ex}, {ey})"
            elif eff_kind is ActionKind.DRAG_START:
                assert action.target is not None
                btn: MouseButton = action.button or "left"
                sx, sy = action.target.to_device_px(self.width, self.height)
                cur_gen = self._pointer_lease.press(
                    btn, action.target, (sx, sy), self._virtual_mouse_down
                )
                self.drag_path.append(("drag_start", btn, action.target.x, action.target.y))
                if action.end_target is not None:
                    ex, ey = action.end_target.to_device_px(self.width, self.height)
                    self._pointer_lease.touch(cur_gen, action.end_target, (ex, ey))
                    self.pointer_px = (ex, ey)
                    self.drag_path.append(
                        ("drag_move", btn, action.end_target.x, action.end_target.y)
                    )
                    detail = f"drag_start {btn} ({sx}, {sy}) -> ({ex}, {ey})"
                else:
                    detail = f"drag_start {btn} ({sx}, {sy})"
                changed = True
            elif eff_kind is ActionKind.DRAG_MOVE:
                assert action.target is not None
                held, _, cur_gen = self._pointer_lease.snapshot()
                if held is None:
                    raise RuntimeError("no_held_pointer")
                px, py = action.target.to_device_px(self.width, self.height)
                self._pointer_lease.touch(cur_gen, action.target, (px, py))
                self.pointer_px = (px, py)
                self.drag_path.append(("drag_move", held.button, action.target.x, action.target.y))
                changed = True
                detail = f"drag_move {held.button} ({px}, {py})"
            elif eff_kind is ActionKind.RELEASE:
                held, _, cur_gen = self._pointer_lease.snapshot(allow_stuck=True)
                if held is None:
                    detail = "release noop"
                else:
                    if action.target is not None and not self._pointer_lease.stuck:
                        px, py = action.target.to_device_px(self.width, self.height)
                        try:
                            self._pointer_lease.touch(cur_gen, action.target, (px, py))
                        except RuntimeError as exc:
                            if str(exc) != "no_held_pointer":
                                raise
                        else:
                            self.pointer_px = (px, py)
                            self.drag_path.append(
                                ("drag_move", held.button, action.target.x, action.target.y)
                            )
                    px, py = self.pointer_px
                    self._pointer_lease.release_all(target_px=(px, py))
                    changed = True
                    detail = f"released {held.button} at ({px}, {py})"
            elif eff_kind is ActionKind.SCROLL:
                if action.target is not None:
                    self.pointer_px = action.target.to_device_px(self.width, self.height)
                self.scroll_total += action.delta_y
                changed = bool(action.delta_x or action.delta_y)
                detail = f"scrolled dx={action.delta_x} dy={action.delta_y}"
            elif action.kind is ActionKind.TYPE_TEXT:
                if action.replace:
                    self.typed_text = action.text
                    detail = f"replaced with {len(action.text)} chars"
                else:
                    self.typed_text += action.text
                    detail = f"typed {len(action.text)} chars"
                changed = True
            elif action.kind is ActionKind.HOTKEY:
                self.hotkeys.append(action.keys)
                changed = True
                detail = f"hotkey {'+'.join(action.keys)}"
            elif action.kind is ActionKind.OPEN_APP:
                self.opened_apps.append(action.text)
                self.window_title = f"App: {action.text}"
                changed = True
                detail = f"opened '{action.text}'"
            elif action.kind is ActionKind.ANNOTATE:
                assert action.target is not None
                px, py = action.target.to_device_px(self.width, self.height)
                self.annotations.append((px, py, action.label))
                changed = True
                detail = f"annotated ({px}, {py}) {action.label}"
            elif action.kind is ActionKind.WAIT:
                detail = f"waited {action.duration_ms}ms"
            elif action.kind in {ActionKind.DONE, ActionKind.ASK, ActionKind.NOOP}:
                detail = action.reason or action.kind.value
        except PointerStuck:
            return ExecutionReceipt(
                action_id=action_id,
                ok=False,
                detail="pointer_release_failed",
                latency_ms=(time.perf_counter() - t0) * 1000.0,
                screen_changed=False,
            )
        except RuntimeError as exc:
            if str(exc) == "no_held_pointer":
                return ExecutionReceipt(
                    action_id=action_id,
                    ok=False,
                    detail="no_held_pointer",
                    latency_ms=(time.perf_counter() - t0) * 1000.0,
                    screen_changed=False,
                )
            raise

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return ExecutionReceipt(
            action_id=action_id,
            ok=True,
            detail=detail,
            latency_ms=elapsed_ms,
            screen_changed=changed,
        )
