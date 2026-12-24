"use strict";

/**
 * Pure main-process hit-testing and click-through decision helpers for the
 * macOS fixed transparent HUD canvas (`type: "panel"`, `focusable: false`).
 *
 * Kept dependency-free so both `desktop/electron/main.cjs` and Node unit tests
 * can exercise the exact same coordinate, zoom, fallback, and safety logic.
 */

const HUD_HOVER_POLL_MS = 40;
const HUD_POINTER_HIT_PAD_PX = 4;
const DEFAULT_FALLBACK_W = 96;
const DEFAULT_FALLBACK_H = 50;
const MAX_INTERACTIVE_RECTS = 32;

function normalizeZoomFactor(zoomFactor) {
  if (typeof zoomFactor !== "number" || !Number.isFinite(zoomFactor) || zoomFactor <= 0) {
    return 1;
  }
  return zoomFactor;
}

/**
 * Validate and optionally zoom-scale renderer-reported CSS bounding rects into
 * BrowserWindow DIP coordinates. Non-numeric, malformed, NaN, infinite, or
 * non-positive-area rectangles are safely dropped without invoking object coercion.
 */
function sanitizeInteractiveRects(rawRects, zoomFactor = 1) {
  if (!Array.isArray(rawRects)) return [];
  const z = normalizeZoomFactor(zoomFactor);
  const out = [];
  const limit = Math.min(rawRects.length, MAX_INTERACTIVE_RECTS);
  for (let i = 0; i < limit; i += 1) {
    const r = rawRects[i];
    if (!r || typeof r !== "object") continue;
    const { left, top, right, bottom } = r;
    if (
      typeof left !== "number" ||
      typeof top !== "number" ||
      typeof right !== "number" ||
      typeof bottom !== "number" ||
      !Number.isFinite(left) ||
      !Number.isFinite(top) ||
      !Number.isFinite(right) ||
      !Number.isFinite(bottom)
    ) {
      continue;
    }
    if (right <= left || bottom <= top) continue;
    out.push({
      left: left * z,
      top: top * z,
      right: right * z,
      bottom: bottom * z,
    });
  }
  return out;
}

/**
 * Derive a conservative bottom-right interactive rect in window DIP coordinates
 * from the HUD canvas bounds and expected content footprint (`hudContentW x hudContentH`),
 * keeping the collapsed capsule immediately clickable on startup before React reports
 * exact DOM rects while leaving the rest of the transparent canvas click-through.
 */
function buildFallbackHudRect(bounds, contentW = DEFAULT_FALLBACK_W, contentH = DEFAULT_FALLBACK_H) {
  if (!bounds || typeof bounds !== "object") return null;
  const bw = bounds.width;
  const bh = bounds.height;
  if (
    typeof bw !== "number" ||
    typeof bh !== "number" ||
    !Number.isFinite(bw) ||
    !Number.isFinite(bh) ||
    bw <= 0 ||
    bh <= 0
  ) {
    return null;
  }
  const w =
    typeof contentW === "number" && Number.isFinite(contentW) && contentW > 0
      ? Math.min(bw, contentW)
      : Math.min(bw, DEFAULT_FALLBACK_W);
  const h =
    typeof contentH === "number" && Number.isFinite(contentH) && contentH > 0
      ? Math.min(bh, contentH)
      : Math.min(bh, DEFAULT_FALLBACK_H);
  return {
    left: Math.max(0, bw - w),
    top: Math.max(0, bh - h),
    right: bw,
    bottom: bh,
  };
}

/**
 * Convert a global screen cursor point (DIP) into HUD window-local DIP coordinates.
 * Works identically on primary and negative-origin secondary macOS displays.
 */
function cursorToHudLocalPoint(cursor, bounds) {
  if (!cursor || typeof cursor !== "object" || !bounds || typeof bounds !== "object") {
    return null;
  }
  const cx = cursor.x;
  const cy = cursor.y;
  const bx = bounds.x;
  const by = bounds.y;
  const bw = bounds.width;
  const bh = bounds.height;
  if (
    typeof cx !== "number" ||
    typeof cy !== "number" ||
    typeof bx !== "number" ||
    typeof by !== "number" ||
    typeof bw !== "number" ||
    typeof bh !== "number" ||
    !Number.isFinite(cx) ||
    !Number.isFinite(cy) ||
    !Number.isFinite(bx) ||
    !Number.isFinite(by) ||
    !Number.isFinite(bw) ||
    !Number.isFinite(bh) ||
    bw <= 0 ||
    bh <= 0
  ) {
    return null;
  }
  const localX = cx - bx;
  const localY = cy - by;
  const insideBounds = localX >= 0 && localX <= bw && localY >= 0 && localY <= bh;
  return { localX, localY, insideBounds };
}

/**
 * Hit-test HUD window-local DIP coordinates against a union of interactive rects
 * with a small entry halo (`padPx`) so rapid pointer motion engages before click.
 */
function isPointInInteractiveRects(localX, localY, rects, padPx = HUD_POINTER_HIT_PAD_PX) {
  if (
    typeof localX !== "number" ||
    typeof localY !== "number" ||
    !Number.isFinite(localX) ||
    !Number.isFinite(localY) ||
    !Array.isArray(rects)
  ) {
    return false;
  }
  const pad = typeof padPx === "number" && Number.isFinite(padPx) ? Math.max(0, padPx) : 0;
  for (let i = 0; i < rects.length; i += 1) {
    const r = rects[i];
    if (!r || typeof r !== "object") continue;
    if (
      typeof r.left !== "number" ||
      typeof r.top !== "number" ||
      typeof r.right !== "number" ||
      typeof r.bottom !== "number" ||
      !Number.isFinite(r.left) ||
      !Number.isFinite(r.top) ||
      !Number.isFinite(r.right) ||
      !Number.isFinite(r.bottom)
    ) {
      continue;
    }
    if (r.right <= r.left || r.bottom <= r.top) continue;
    if (
      localX >= r.left - pad &&
      localX <= r.right + pad &&
      localY >= r.top - pad &&
      localY <= r.bottom + pad
    ) {
      return true;
    }
  }
  return false;
}

/**
 * Authoritative click-through decision for the macOS fixed HUD canvas.
 * Returns `true` when mouse events should pass through to underlying windows,
 * and `false` when the HUD should receive mouse clicks/hovers.
 */
function decideHudIgnoreMouse(params) {
  const opts = params && typeof params === "object" ? params : {};
  if (opts.hudDestroyed || opts.hudVisible === false || opts.hudMinimized) {
    return true;
  }
  if (opts.pointerActive || opts.menuOpen) {
    return false;
  }
  const local = cursorToHudLocalPoint(opts.cursor, opts.bounds);
  if (!local || !local.insideBounds) {
    return true;
  }
  let rects;
  if (opts.interactiveRects === null || opts.interactiveRects === undefined) {
    const fallback = buildFallbackHudRect(opts.bounds, opts.contentW, opts.contentH);
    rects = fallback ? [fallback] : [];
  } else {
    rects = sanitizeInteractiveRects(opts.interactiveRects, opts.zoomFactor);
  }
  return !isPointInInteractiveRects(local.localX, local.localY, rects, opts.padPx);
}

module.exports = {
  HUD_HOVER_POLL_MS,
  HUD_POINTER_HIT_PAD_PX,
  DEFAULT_FALLBACK_W,
  DEFAULT_FALLBACK_H,
  MAX_INTERACTIVE_RECTS,
  normalizeZoomFactor,
  sanitizeInteractiveRects,
  buildFallbackHudRect,
  cursorToHudLocalPoint,
  isPointInInteractiveRects,
  decideHudIgnoreMouse,
};
