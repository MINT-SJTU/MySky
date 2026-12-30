import test from "node:test";
import assert from "node:assert/strict";

import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import vm from "node:vm";

import { bootMainShell } from "./helpers/mockElectron.mjs";

const requireCjs = createRequire(import.meta.url);
const hudPassthroughMod = requireCjs("../electron/hudPassthrough.cjs");
const voiceHotkeyCjs = requireCjs("../electron/voiceHotkey.cjs");
const {
  HUD_HOVER_POLL_MS,
  HUD_POINTER_HIT_PAD_PX,
  buildFallbackHudRect,
  cursorToHudLocalPoint,
  decideHudIgnoreMouse,
  isPointInInteractiveRects,
  normalizeZoomFactor,
  sanitizeInteractiveRects,
} = hudPassthroughMod;
import { buildMicAudioConstraints } from "../src/shared/audio.ts";
import {
  classifyRecorderKeyDown,
  classifyRecorderKeyUp,
  DEFAULT_VOICE_HOTKEY_MAC as TS_DEFAULT_VOICE_HOTKEY_MAC,
  DEFAULT_VOICE_HOTKEY_OTHER as TS_DEFAULT_VOICE_HOTKEY_OTHER,
  EMERGENCY_STOP_ACCELERATOR as TS_EMERGENCY_STOP_ACCELERATOR,
  formatVoiceHotkeyDisplay,
  formatVoiceHotkeyTokens,
  getDefaultVoiceHotkey as tsGetDefaultVoiceHotkey,
  isSingleModifierVoiceHotkey as tsIsSingleModifierVoiceHotkey,
  normalizeVoiceHotkey as tsNormalizeVoiceHotkey,
} from "../src/shared/voiceHotkey.ts";
import {
  DEFAULT_LOCAL_ASR_MODEL as SHARED_DEFAULT_LOCAL_ASR_MODEL,
  normalizeLocalAsrModel as sharedNormalizeLocalAsrModel,
} from "../src/shared/types.ts";
import {
  buildSparsePatch,
  DEFAULT_LOCAL_ASR_MODEL as SETTINGS_DEFAULT_LOCAL_ASR_MODEL,
  DEFAULT_VOICE_HOTKEY_MAC as SETTINGS_DEFAULT_VOICE_HOTKEY_MAC,
  DEFAULT_VOICE_HOTKEY_OTHER as SETTINGS_DEFAULT_VOICE_HOTKEY_OTHER,
  describeLocalAudioCapabilities,
  describeUpdateState,
  describeVoiceModelCardState,
  describeVoiceModelProgress,
  formatBytes,
  formatShortCommit,
  formatSpeedBps,
  formatUpdateTimestamp,
  formatUpdateVersion,
  getDefaultVoiceHotkey as settingsGetDefaultVoiceHotkey,
  getVoiceModelDisplayName,
  isSafeExternalHttpsUrl,
  isVoiceModelDownloadActive,
  nextDeleteConfirmState,
  normalizeLocalAsrModel as settingsNormalizeLocalAsrModel,
  normalizeUpdateChannel,
  normalizeUpdateIntervalHours,
  normalizeVoiceChannel,
  normalizeVoiceModelSource,
  rebaseDraftOnRemote,
  SAFETY_KEYS,
  shouldApplyRemoteSnapshot,
  toDraft,
} from "../src/settings/settingsHelpers.ts";
import {
  completeApplyUpdateWithAutoRelaunch,
  decidePostUpdateRelaunch,
  DEFAULT_AUTO_RELAUNCH_DELAY_MS,
  findAutoRelaunchBlocker,
  isUpdateRestartRequired,
  schedulePostUpdateAutoRelaunch,
} from "../src/settings/updateAutoRelaunch.ts";
import {
  BARGE_IN_DRAFT_HINT,
  BARGE_IN_VOICE_HINT,
  humanizeNoticeText,
  humanizeProbeError,
  isAmbiguousStopDraft,
  isEmergencyStopUtterance,
  isIdleVoiceNoise,
  isPureVoiceFiller,
  isShortActiveVoiceDraft,
  LIVE_ACT_VOICE_HINT,
  STEER_SENT_TOAST,
} from "../src/shared/copy.ts";
import {
  AudioStreamHandle,
  buildUiAuthHeaders,
  buildWsProtocols,
  DEFAULT_AUDIO_PARTIAL_INTERVAL_MS,
  LOCAL_AUDIO_PARTIAL_INTERVAL_MS,
  MySkyHudClient,
  UI_TOKEN_HEADER,
  WS_SUBPROTOCOL,
  WS_TICKET_PREFIX,
} from "../src/shared/client.ts";
import {
  formatActionAsAtomicDsl,
  formatRunsAsAtomicLog,
  formatStepAtomicOutput,
} from "../src/trace/traceHelpers.ts";
import {
  classifyHudKeyAction,
  computeHudLayout,
  computeLevelBarScales,
  decideSpeechStartAction,
  decideTextSubmitRoute,
  decideVoiceFinalRoute,
  decideVoiceSettingsChangeAction,
  deriveBriefText,
  deriveHudMood,
  deriveHudVisualTone,
  deriveVoiceActivityPhase,
  formatAudioFinalErrorToast,
  formatNativeAvCapability,
  formatVoiceSettingsChangeToast,
  HUD_MOTION_TIMINGS,
  isConflictingStopPreviewFinal,
  isLiveActWhileSpeakingBargeIn,
  isPointInHudRegions,
  isStaleEndedRunUtterance,
  isStatusActWhileSpeaking,
  isUnpromotedStreamingInitStatus,
  joinUtteranceParts,
  mergeUtteranceChunk,
  MIN_PARTIAL_STEER_CHARS,
  MIN_PARTIAL_STEER_DELTA_CHARS,
  normalizeReportedHudRects,
  quantizeAudioLevel,
  rememberBoundedEntry,
  rememberBoundedId,
  resolveBargeInVoiceHint,
  sanitizeHudNoticeText,
  serializeHudInteractiveRects,
  shouldClearLocalBargeInOnStatus,
  shouldDispatchPartialSteer,
  shouldResumeBargeInOnTeardown,
  smoothAudioLevel,
  updateUtteranceStopPreview,
} from "../src/hud/hudHelpers.ts";
import {
  deriveOverlayCaption,
  extractOverlayActionFromTrace,
  formatOverlayActionLabel,
  inferScrollDirection,
  normToViewportPoint,
  overlayCaptionsEqual,
} from "../src/overlay/overlayHelpers.ts";

test("isEmergencyStopUtterance distinguishes standalone stops from normal commands", () => {
  assert.equal(isEmergencyStopUtterance("停下"), true);
  assert.equal(isEmergencyStopUtterance("快停下来！"), true);
  assert.equal(isEmergencyStopUtterance("别操作了，停一下"), true);
  assert.equal(isEmergencyStopUtterance("stop"), true);
  assert.equal(isEmergencyStopUtterance("STOP now!"), true);
  assert.equal(isEmergencyStopUtterance("取消"), true);

  // Mid-speech partial mode must not false-trigger on ambiguous words or Chinese steering openers
  assert.equal(isEmergencyStopUtterance("取消", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("暂停", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("停一下", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("停一下。", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("停下", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("停住", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("先停一下", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("停下来", { partial: true }), true);
  assert.equal(isEmergencyStopUtterance("stop now", { partial: true }), true);

  // Standalone final steering openers still stop cleanly, while full steering sentences steer
  assert.equal(isEmergencyStopUtterance("停一下。"), true);
  assert.equal(isEmergencyStopUtterance("停住！"), true);
  assert.equal(isEmergencyStopUtterance("停一下，别往下滚了，点击打开第一个视频。"), false);
  assert.equal(isEmergencyStopUtterance("停下，帮我换成另一个关键词"), false);

  // Normal desktop commands containing stop words must not be hijacked
  assert.equal(isEmergencyStopUtterance("帮我取消这个订单"), false);
  assert.equal(isEmergencyStopUtterance("暂停一下视频"), false);
  assert.equal(isEmergencyStopUtterance("打开设置"), false);
});

test("isIdleVoiceNoise filters single filler syllables while preserving directions", () => {
  assert.equal(isIdleVoiceNoise(""), true);
  assert.equal(isIdleVoiceNoise("嗯"), true);
  assert.equal(isIdleVoiceNoise("哈哈哈"), true);
  assert.equal(isIdleVoiceNoise("下"), false);
  assert.equal(isIdleVoiceNoise("打开微信"), false);
});

test("humanizeNoticeText converts technical protocol phrases and preserves coordinates", () => {
  assert.equal(
    humanizeNoticeText("Human pointer takeover detected; yielding control"),
    "检测到你移动了鼠标，已自动暂停并交还控制权。",
  );
  assert.equal(humanizeNoticeText("wait_settled"), "画面已稳定，操作完成");
  assert.equal(humanizeNoticeText("wait_without_progress"), "画面持续无变化，已自动停止等待。");
  assert.equal(
    humanizeNoticeText("Foreground window '1Password' is protected"),
    "前台窗口「1Password」受保护，已暂停操作。",
  );
  assert.equal(humanizeNoticeText("click (500, 500) — CONFIRM"), "点击「CONFIRM」(500, 500)");
  assert.equal(humanizeNoticeText("hotkey cmd+q"), "按键 cmd+q");
  assert.equal(humanizeNoticeText("risky hotkey cmd+q"), "检测到高风险快捷键（cmd+q），需要确认后执行。");
  assert.equal(
    humanizeNoticeText("type_text (replace 5 chars): 'hello'"),
    "替换输入（5 字符）：'hello'",
  );
  assert.equal(
    humanizeNoticeText("blocked: unable to verify foreground window"),
    "无法确认当前前台窗口，请先切回目标应用后重试。",
  );
  assert.equal(
    humanizeNoticeText("blocked: protected foreground window"),
    "当前前台窗口受保护，已暂停操作。",
  );
  assert.equal(
    humanizeNoticeText("blocked: foreground window changed during pre-dispatch check"),
    "检测到前台窗口已切换，已暂停本次操作。",
  );
  assert.equal(
    humanizeNoticeText("blocked: foreground window outside target display"),
    "当前前台窗口不在目标屏幕内，已暂停本次操作。",
  );
  assert.equal(
    humanizeNoticeText("blocked: pointer moved 45px during pre-dispatch check"),
    "检测到鼠标移动（45px），已自动暂停并交还控制权。",
  );
  assert.equal(
    humanizeNoticeText("blocked: stale pre-dispatch desktop sample (280ms)"),
    "桌面状态采样超时，已暂停本次操作，请重试。",
  );
  assert.equal(
    humanizeNoticeText("blocked: clipboard changed before paste"),
    "剪贴板在粘贴前发生变化或状态不可确认，已取消本次粘贴以防误输。",
  );
  assert.equal(
    humanizeNoticeText("blocked: clipboard modified by overlapping task"),
    "剪贴板在粘贴前发生变化或状态不可确认，已取消本次粘贴以防误输。",
  );
  assert.equal(
    humanizeNoticeText("blocked: clipboard ownership unverified"),
    "剪贴板在粘贴前发生变化或状态不可确认，已取消本次粘贴以防误输。",
  );
  // Issue #16: zero-progress silent-gate or error notices must never claim completion.
  assert.equal(
    humanizeNoticeText("duplex_silent_no_progress"),
    "模型未返回可执行操作，任务未完成，请重试或换种说法。",
  );
  assert.equal(
    humanizeNoticeText("noop_without_progress"),
    "模型未返回可执行操作，任务未完成，请重试或换种说法。",
  );
  assert.equal(
    humanizeNoticeText("duplex_silent_gate", { ok: false, kind: "error" }),
    "模型未返回可执行操作，任务未完成，请重试或换种说法。",
  );
  assert.equal(
    humanizeNoticeText("duplex_silent_gate", { ok: true, kind: "done" }),
    "画面已稳定，操作完成",
  );
  // Issue #15 & #14 distinct Chinese copy for type_text/scroll loop guards and missing app.
  assert.equal(
    humanizeNoticeText("Loop guard triggered: repeated type_text payload"),
    "检测到连续重复输入相同内容，已自动停止。",
  );
  assert.equal(
    humanizeNoticeText("Loop guard triggered: repeated scroll (dx=0, dy=-3) on unchanged screen"),
    "画面未变化，已自动停止重复滚动。",
  );
  // Repeated scroll no-progress circuit breaker copy (concise Chinese, <= 40 chars).
  const scrollNoProgressCopy = humanizeNoticeText("repeated_scroll_no_progress");
  assert.equal(scrollNoProgressCopy, "页面已滚动到底或顶部，画面无变化。");
  assert.ok(scrollNoProgressCopy.length <= 40);
  assert.equal(
    humanizeNoticeText("Loop guard triggered: repeated_scroll_no_progress"),
    "页面已滚动到底或顶部，画面无变化。",
  );
  assert.equal(
    humanizeNoticeText("Loop guard triggered: repeated annotate without progress"),
    "画面未变化，已自动停止重复标注。",
  );
  assert.equal(
    humanizeNoticeText("Loop guard triggered: repeated hotkey (cmd+t) on unchanged screen"),
    "画面未变化，已自动停止重复快捷键。",
  );
  assert.equal(
    humanizeNoticeText("app_not_found:try_canonical_name_or_https_url"),
    "未找到对应桌面应用，请确认应用已安装或改用网页地址。",
  );
  // macOS Quartz Unicode unavailable copy (distinct from legacy clipboard paste block copy).
  assert.equal(
    humanizeNoticeText("blocked: macOS Quartz Unicode input unavailable"),
    "当前环境不支持 macOS 原生文字输入，已暂停本次操作。",
  );
  assert.equal(
    humanizeNoticeText("blocked: macOS Quartz Unicode input unavailable (CGEvent)"),
    "当前环境不支持 macOS 原生文字输入，已暂停本次操作。",
  );
  // Issue #11: macOS independent green-cursor pause explanations (all concise <= 40 chars).
  const indepPauseCases = [
    [
      "blocked: macOS independent activation unavailable (Accessibility permission not granted)",
      "缺少辅助功能权限，已暂停（未移动系统鼠标）。",
    ],
    [
      "blocked: macOS independent activation unavailable (Accessibility API unavailable)",
      "辅助功能接口不可用，已暂停（未移动系统鼠标）。",
    ],
    [
      "blocked: macOS independent activation unavailable (target control is disabled)",
      "目标控件当前不可用（已禁用），已暂停。",
    ],
    [
      "blocked: macOS independent activation unavailable (no clickable accessibility control at target)",
      "目标处无可独立点击的控件，已暂停（未移动系统鼠标）。",
    ],
    [
      "blocked: macOS independent activation unavailable (no accessibility element at target)",
      "目标处无可独立点击的控件，已暂停（未移动系统鼠标）。",
    ],
    [
      "blocked: macOS independent activation unavailable (target outside verified foreground window)",
      "目标不在当前前台窗口内，已暂停（未移动系统鼠标）。",
    ],
    [
      "blocked: macOS independent activation refused on secure text field",
      "目标是密码输入框，已拒绝独立点击并暂停。",
    ],
    [
      "blocked: macOS independent activation unavailable (AXPress failed, AXError=-25200)",
      "目标控件不支持独立激活（AXPress 失败），已暂停。",
    ],
    [
      "blocked: macOS independent activation unavailable (double_click requires moving the macOS pointer)",
      "双击暂不支持独立绿光标激活，已暂停（未移动系统鼠标）。",
    ],
    [
      "blocked: macOS independent activation unavailable (right_click requires moving the macOS pointer)",
      "右键暂不支持独立绿光标激活，已暂停（未移动系统鼠标）。",
    ],
    [
      "blocked: macOS independent activation unavailable (drag requires moving the macOS pointer)",
      "拖拽暂不支持独立绿光标激活，已暂停（未移动系统鼠标）。",
    ],
    [
      "blocked: Windows independent activation unavailable (Accessibility API unavailable)",
      "辅助功能接口不可用，已暂停（未移动系统鼠标）。",
    ],
    [
      "blocked: Windows independent activation unavailable (target control is disabled)",
      "目标控件当前不可用（已禁用），已暂停。",
    ],
    [
      "blocked: Windows independent activation unavailable (no clickable accessibility control at target)",
      "目标处无可独立点击的控件，已暂停（未移动系统鼠标）。",
    ],
    [
      "blocked: Windows independent activation unavailable (target outside verified foreground window)",
      "目标不在当前前台窗口内，已暂停（未移动系统鼠标）。",
    ],
    [
      "blocked: Windows independent activation refused on secure text field",
      "目标是密码输入框，已拒绝独立点击并暂停。",
    ],
    [
      "blocked: Windows independent activation unavailable (UIA activation failed, HRESULT=0x80040201)",
      "目标控件不支持独立激活（UIA 激活失败），已暂停。",
    ],
    [
      "blocked: Windows independent activation unavailable (double_click requires moving the Windows pointer)",
      "双击暂不支持独立绿光标激活，已暂停（未移动系统鼠标）。",
    ],
    [
      "blocked: Windows independent activation unavailable (drag requires moving the Windows pointer)",
      "拖拽暂不支持独立绿光标激活，已暂停（未移动系统鼠标）。",
    ],
  ];
  for (const [raw, expected] of indepPauseCases) {
    const out = humanizeNoticeText(raw, { ok: false, kind: "error" });
    assert.equal(out, expected);
    assert.ok(out.length <= 40, `Expected <= 40 chars for HUD toast, got ${out.length}: ${out}`);
  }
  // Error notices with raw "done"/"completed" must never be humanized into success copy.
  assert.equal(humanizeNoticeText("done"), "已完成");
  assert.equal(humanizeNoticeText("completed"), "已完成");
  assert.equal(humanizeNoticeText("done", { ok: true, kind: "done" }), "已完成");
  assert.equal(humanizeNoticeText("completed", { ok: true, kind: "done" }), "已完成");
  assert.equal(
    humanizeNoticeText("done", { ok: false }),
    "任务未完成，请调整指令或画面后重试。",
  );
  assert.equal(
    humanizeNoticeText("completed", { ok: false }),
    "任务未完成，请调整指令或画面后重试。",
  );
  assert.equal(
    humanizeNoticeText("done", { kind: "error" }),
    "任务未完成，请调整指令或画面后重试。",
  );
  assert.equal(
    humanizeNoticeText("completed", { ok: false, kind: "error" }),
    "任务未完成，请调整指令或画面后重试。",
  );
});

test("hudHelpers pure helpers handle utterance reassembly, bounded IDs, and key classification", () => {
  assert.equal(joinUtteranceParts(["打开", "Chrome", "browser"]), "打开Chrome browser");

  const ids = new Set();
  for (let i = 0; i < 70; i += 1) {
    rememberBoundedId(ids, `u-${i}`);
  }
  assert.equal(ids.size, 64);
  assert.equal(ids.has("u-0"), false);
  assert.equal(ids.has("u-69"), true);

  const entries = new Map();
  for (let i = 0; i < 70; i += 1) {
    rememberBoundedEntry(entries, `k-${i}`, i);
  }
  assert.equal(entries.size, 64);
  assert.equal(entries.has("k-0"), false);
  assert.equal(entries.get("k-69"), 69);
  rememberBoundedEntry(entries, "k-6", 600);
  rememberBoundedEntry(entries, "k-70", 70);
  assert.equal(entries.size, 64);
  assert.equal(entries.get("k-6"), 600);
  assert.equal(entries.has("k-7"), false);

  const m1 = mergeUtteranceChunk(null, { utteranceId: "u1", chunkIndex: 0, text: "hello" });
  assert.equal(m1.ok, true);
  if (m1.ok) {
    const m2 = mergeUtteranceChunk(
      { key: m1.uttKey, parts: m1.parts, lastIndex: m1.chunkIdx },
      { utteranceId: "u1", chunkIndex: 1, text: "world" },
    );
    assert.equal(m2.ok, true);
    if (m2.ok) assert.equal(m2.joined, "hello world");

    const gap = mergeUtteranceChunk(
      { key: m1.uttKey, parts: m1.parts, lastIndex: m1.chunkIdx },
      { utteranceId: "u1", chunkIndex: 3, text: "skipped" },
    );
    assert.equal(gap.ok, false);
    if (!gap.ok) assert.equal(gap.reason, "missing_chunk");
  }

  const baseEv = {
    repeat: false,
    isComposing: false,
    ctrlKey: false,
    metaKey: false,
    altKey: false,
  };
  assert.equal(
    classifyHudKeyAction(
      { ...baseEv, key: "n", code: "KeyY" },
      { hasConfirm: true, hasActiveTask: true, isExpanded: true, inputFocused: false },
    ),
    "confirm_reject",
  );
  assert.equal(
    classifyHudKeyAction(
      { ...baseEv, key: "y", code: "KeyY" },
      { hasConfirm: true, hasActiveTask: true, isExpanded: true, inputFocused: false },
    ),
    "confirm_approve",
  );
  assert.equal(
    classifyHudKeyAction(
      { ...baseEv, key: "Escape", code: "Escape" },
      { hasConfirm: false, hasActiveTask: false, isExpanded: true, inputFocused: false },
    ),
    "collapse",
  );
});

test("UI auth helpers use headers and Sec-WebSocket-Protocol tickets without query tokens", () => {
  const hdrs = buildUiAuthHeaders("tok-abc", { "Content-Type": "application/json" });
  assert.equal(hdrs[UI_TOKEN_HEADER], "tok-abc");
  assert.equal(hdrs["Content-Type"], "application/json");
  assert.equal(buildUiAuthHeaders("")[UI_TOKEN_HEADER], undefined);

  assert.deepEqual(buildWsProtocols("ticket-123"), [WS_SUBPROTOCOL, `${WS_TICKET_PREFIX}ticket-123`]);
  assert.deepEqual(buildWsProtocols(""), [WS_SUBPROTOCOL]);
  assert.deepEqual(buildWsProtocols(undefined), [WS_SUBPROTOCOL]);
});

test("humanizeProbeError localizes backend probe failure strings into Chinese", () => {
  assert.equal(
    humanizeProbeError("gateway connection refused or unreachable"),
    "无法连接到网关服务，请确认网关已启动且地址正确。",
  );
  assert.equal(
    humanizeProbeError("gateway probe timed out"),
    "网关探测超时，请检查服务状态或网络连接。",
  );
  assert.equal(
    humanizeProbeError("gateway HTTP error (ConnectError)"),
    "网关请求异常（ConnectError），请检查服务配置。",
  );
  assert.equal(
    humanizeProbeError("HTTP 502"),
    "网关返回 HTTP 502，请检查地址与鉴权配置。",
  );
  assert.equal(
    humanizeProbeError("gateway returned HTTP 502"),
    "网关返回 HTTP 502，请检查地址与鉴权配置。",
  );
  assert.equal(
    humanizeProbeError("invalid_health_payload"),
    "网关健康检查响应格式无效，请确认地址指向 MySky 网关。",
  );
  assert.equal(
    humanizeProbeError("Failed to fetch"),
    "无法连接本地控制服务或网关，请检查服务是否已启动。",
  );
  assert.match(humanizeProbeError("Unsupported gateway URL scheme: 'ftp'"), /协议不受支持/);
  assert.match(humanizeProbeError("Gateway URL must include a hostname"), /缺少主机名/);
  assert.match(humanizeProbeError("Gateway URL contains an invalid port"), /端口号无效/);
  assert.match(humanizeProbeError("Gateway URL port out of range"), /端口号无效/);
  assert.match(
    humanizeProbeError("Gateway URL must be a non-empty URL without whitespace or control chars"),
    /不能为空/,
  );
  assert.match(humanizeProbeError("Gateway URL is malformed"), /格式无效/);
  assert.match(humanizeProbeError("Invalid IPv6 URL"), /格式无效/);
  assert.equal(
    humanizeNoticeText("model-flagged destructive click"),
    "模型判定该操作存在破坏性风险，需要确认后执行。",
  );
  assert.equal(
    humanizeNoticeText("drag (100, 120) -> (420, 480)"),
    "拖动 (100, 120) → (420, 480)",
  );
});

test("Electron main shell steals/yields macOS HUD focus and honors MYSKY_ELECTRON_DATA", async () => {
  const { handlers, hudWin, trace, paths, getLastMenuItems, makeIpcEvent } = await bootMainShell({
    supportsClickThrough: false,
    displays: [{ workArea: { width: 1280, height: 720, x: 0, y: 0 } }],
  });
  assert.equal(paths.userData, path.resolve("/tmp/mysky-isolated-data"));
  assert.equal(paths.sessionData, path.resolve("/tmp/mysky-isolated-data"));
  // HUD overlay excludes itself from OS screen captures so its spinner never pollutes frame_digest.
  assert.equal(hudWin.contentProtection, true);
  assert.ok(
    hudWin.ops.some((op) => op[0] === "setContentProtection" && op[1] === true),
    "expected HUD contentProtection enabled",
  );
  trace.length = 0;
  const ev = makeIpcEvent(hudWin);
  handlers["hud:focus"](ev);
  assert.deepEqual(JSON.parse(JSON.stringify(trace.slice(0, 5))), [
    ["hud.setFocusable", true],
    ["app.focus", { steal: true }],
    ["hud.show"],
    ["hud.focus"],
    ["wc.focus"],
  ]);
  trace.length = 0;
  handlers["hud:focus"](ev, { epoch: 2 });
  trace.length = 0;
  // Stale epoch or ifCollapsed while expanded must not clobber active HUD focus.
  handlers["hud:release-focus"](ev, { epoch: 1 });
  handlers["hud:release-focus"](ev, { ifCollapsed: true, epoch: 2 });
  assert.deepEqual(trace, []);
  // Immediate release with current/newer epoch yields macOS app focus cleanly
  // without calling hud.blur() (which triggers macOS AppKit shrink/fade twitch).
  handlers["hud:release-focus"](ev, { epoch: 3 });
  assert.deepEqual(trace, [
    ["hud.setFocusable", false],
    ["app.hide"],
    ["hud.showInactive"],
  ]);
  // HUD menu contains only the core controls (no reasoning-mode switcher items).
  trace.length = 0;
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  assert.deepEqual(
    getLastMenuItems().map((it) => it.label || it.type),
    [
      "✓ 置顶悬浮",
      "✓ 屏幕跟随动效与字幕",
      "开始录制本次会话",
      "separator",
      "模型返回日志…",
      "偏好设置…",
      "separator",
      "退出 MySky",
    ],
  );
});

test("duplex HUD voice & text routing: idle start, active barge-in/steer/stop/resume", () => {
  // 1. Idle state: voice and manual text route to `start`, noise/empty ignored.
  assert.equal(
    decideSpeechStartAction({ statusActive: false, bargeInActive: false }),
    "listen",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "打开设置",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: isEmergencyStopUtterance("打开设置"),
      isNoise: isIdleVoiceNoise("打开设置"),
    }),
    "start",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "嗯",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      isNoise: isIdleVoiceNoise("嗯"),
    }),
    "ignore",
  );
  assert.equal(decideTextSubmitRoute({ text: "打开终端", statusActive: false }), "start");
  assert.equal(decideTextSubmitRoute({ text: "   ", statusActive: false }), "ignore");

  // 2. Active state speech onset: first onset sends `barge_in`, repeated onset stays `listen`.
  assert.equal(
    decideSpeechStartAction({ statusActive: true, bargeInActive: false }),
    "barge_in",
  );
  assert.equal(
    decideSpeechStartAction({ statusActive: true, bargeInActive: true }),
    "listen",
  );

  // 3. Active state non-stop voice final: ALWAYS routes to `steer` (never `start`),
  //    whether it looks like a tweak or a full pivot (no keyword-list guessing).
  for (const utterance of ["点下面那个", "帮我改查明天天气", "不要点这个，点左边", "下"]) {
    assert.equal(
      decideVoiceFinalRoute({
        text: utterance,
        statusActive: true,
        bargeInActive: true,
        voiceAutoSend: true,
        isStop: isEmergencyStopUtterance(utterance),
        isNoise: isIdleVoiceNoise(utterance),
      }),
      "steer",
    );
  }

  // 4. Active state emergency stop: `stop` ALWAYS outranks `steer` and `resume`.
  for (const stopPhrase of ["停下", "停止", "stop", "别操作了"]) {
    assert.equal(
      decideVoiceFinalRoute({
        text: stopPhrase,
        statusActive: true,
        bargeInActive: true,
        voiceAutoSend: true,
        isStop: isEmergencyStopUtterance(stopPhrase),
        isNoise: isIdleVoiceNoise(stopPhrase),
      }),
      "stop",
    );
  }
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: true,
      audioIncomplete: true,
    }),
    "stop",
  );

  // 5. Active state empty / noise / audioIncomplete / discarded after barge-in -> `resume`.
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      isNoise: isIdleVoiceNoise(""),
    }),
    "resume",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "嗯",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      isNoise: isIdleVoiceNoise("嗯"),
    }),
    "resume",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "点下面那个",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      audioIncomplete: true,
    }),
    "resume",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "被丢弃的片段",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      discarded: true,
    }),
    "resume",
  );
  // If a newer speech utterance is already active, an earlier empty final must NOT prematurely resume.
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      hasNewerActiveSpeech: true,
    }),
    "ignore",
  );
  // Without prior barge-in, empty/noise must NOT emit spurious `resume`.
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
    }),
    "ignore",
  );

  // 6. Active state manual confirm mode (`voice_auto_send === false`) drafts to input,
  //    then manual Enter while active routes to `steer`.
  assert.equal(
    decideVoiceFinalRoute({
      text: "改成发给张三",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: false,
      isStop: false,
      isNoise: false,
    }),
    "draft",
  );
  assert.equal(decideTextSubmitRoute({ text: "改成发给张三", statusActive: true }), "steer");
  assert.equal(decideTextSubmitRoute({ text: "   ", statusActive: true }), "ignore");

  // 7. Active state teardown / mic-off / disconnect fallback -> `resume` (unless stopping task).
  assert.equal(
    shouldResumeBargeInOnTeardown({ statusActive: true, bargeInActive: true }),
    true,
  );
  assert.equal(
    shouldResumeBargeInOnTeardown({ statusActive: true, bargeInActive: true, stoppingTask: true }),
    false,
  );
  assert.equal(
    shouldResumeBargeInOnTeardown({ statusActive: false, bargeInActive: true }),
    false,
  );
  assert.equal(
    shouldResumeBargeInOnTeardown({ statusActive: true, bargeInActive: false }),
    false,
  );
});

test("HUD mood and brief text surface barge-in cleanly without regressing existing states", () => {
  const baseStatus = {
    state: "running",
    active: true,
    goal: "测试任务",
    step: 2,
    runtime: "virtual",
    gateway_url: "http://127.0.0.1:8000",
    work_mode: "continuous",
    confirmation: null,
  };

  // Existing moods unchanged when barge_in is absent/false
  assert.equal(
    deriveHudMood({
      connected: true,
      confirmReq: null,
      voiceActive: false,
      engineState: "running",
      status: baseStatus,
      hasPendingStart: false,
    }),
    "running",
  );
  assert.equal(
    deriveHudMood({
      connected: true,
      confirmReq: null,
      voiceActive: true,
      engineState: "running",
      status: baseStatus,
      hasPendingStart: false,
    }),
    "listening",
  );

  // Active barge-in (from backend status or local VAD onset) shifts mood to `waiting`
  assert.equal(
    deriveHudMood({
      connected: true,
      confirmReq: null,
      voiceActive: true,
      engineState: "running",
      status: { ...baseStatus, barge_in: true },
      hasPendingStart: false,
    }),
    "waiting",
  );
  assert.equal(
    deriveHudMood({
      connected: true,
      confirmReq: null,
      voiceActive: true,
      engineState: "running",
      status: baseStatus,
      hasPendingStart: false,
      bargeInActive: true,
    }),
    "waiting",
  );
  // Stale barge_in while idle must never override idle mood
  assert.equal(
    deriveHudMood({
      connected: true,
      confirmReq: null,
      voiceActive: false,
      engineState: "idle",
      status: { ...baseStatus, state: "idle", active: false, barge_in: true },
      hasPendingStart: false,
      bargeInActive: true,
    }),
    "idle",
  );

  // Brief text shows barge-in prompt while active, but live partial & toast still win
  assert.equal(
    deriveBriefText({
      livePartial: "",
      toastText: "",
      lastRecognized: "",
      engineState: "running",
      statusActive: true,
      statusBargeIn: true,
      bargeInText: BARGE_IN_VOICE_HINT,
      noticeText: "点击「按钮」",
      hasPendingStart: false,
      voiceActive: true,
      voiceHint: BARGE_IN_VOICE_HINT,
    }),
    "已暂停，请直接说要改什么…",
  );
  assert.equal(
    deriveBriefText({
      livePartial: "点下面…",
      toastText: "",
      lastRecognized: "",
      engineState: "running",
      statusActive: true,
      statusBargeIn: true,
      bargeInText: BARGE_IN_VOICE_HINT,
      noticeText: "点击「按钮」",
      hasPendingStart: false,
      voiceActive: true,
      voiceHint: BARGE_IN_VOICE_HINT,
    }),
    "点下面…",
  );
  assert.equal(BARGE_IN_DRAFT_HINT, "已暂停，改好后按回车发送");
  assert.equal(STEER_SENT_TOAST, "已发送新指令");
});

test("MySkyHudClient sends exact duplex steer/barge_in/resume wire payloads", () => {
  const sent = [];
  const origWs = globalThis.WebSocket;
  const origWin = globalThis.window;

  class FakeWebSocket {
    static OPEN = 1;
    static CLOSED = 3;
    constructor(url, protocols) {
      this.url = url;
      this.protocols = protocols;
      this.readyState = FakeWebSocket.OPEN;
    }
    send(raw) {
      sent.push(JSON.parse(raw));
    }
    close() {
      this.readyState = FakeWebSocket.CLOSED;
    }
  }

  globalThis.WebSocket = FakeWebSocket;
  globalThis.window = {
    setTimeout,
    clearTimeout,
    setInterval: () => 0,
    clearInterval: () => {},
  };

  try {
    const client = new MySkyHudClient(
      "http://127.0.0.1:8000",
      "ws://127.0.0.1:8000/ws/hud",
      {
        onConnectionChange() {},
        onSnapshot() {},
        onStatus() {},
        onSettings() {},
        onConfirmRequest() {},
        onConfirmResolved() {},
        onNotice() {},
      },
      "",
    );

    // Before connect, all sends fail safely
    assert.equal(client.bargeIn(), false);
    assert.equal(client.steerGoal("纠偏"), false);
    assert.equal(client.resumeAfterBargeIn(), false);
    assert.deepEqual(sent, []);

    client.connect();
    assert.equal(client.bargeIn(), true);
    assert.equal(client.holdBargeIn(7, "speech"), true);
    assert.equal(client.holdBargeIn(7, "error"), true);
    assert.equal(client.holdBargeIn(null, "error"), false);
    assert.equal(client.holdBargeIn(undefined, "draft"), false);
    assert.equal(client.holdBargeIn(1.5, "error"), false);
    assert.equal(client.steerGoal("  点下面那个按钮  "), true);
    assert.equal(client.steerGoal("   "), false);
    assert.equal(client.resumeAfterBargeIn(), true);

    assert.deepEqual(sent, [
      { type: "task.barge_in" },
      { type: "task.barge_in_hold", reason: "speech", run_id: 7 },
      { type: "task.barge_in_hold", reason: "error", run_id: 7 },
      { type: "task.steer", text: "点下面那个按钮" },
      { type: "task.resume" },
    ]);

    client.disconnect();
    assert.equal(client.bargeIn(), false);
    assert.equal(client.steerGoal("断连测试"), false);
    assert.equal(client.resumeAfterBargeIn(), false);
  } finally {
    globalThis.WebSocket = origWs;
    globalThis.window = origWin;
  }
});

test("graceful mic-off drain defers resume, guards run_id cross-talk, and syncs backend barge_in reset", async () => {
  // 1. Graceful mic-off with an open draining stream must NEVER prematurely resume before tail final.
  assert.equal(
    shouldResumeBargeInOnTeardown({
      statusActive: true,
      bargeInActive: true,
      gracefulDrainActive: true,
      bargeInRunId: 5,
      currentRunId: 5,
    }),
    false,
  );
  // Non-graceful disconnect/teardown on the same active run_id DOES resume immediately.
  assert.equal(
    shouldResumeBargeInOnTeardown({
      statusActive: true,
      bargeInActive: true,
      gracefulDrainActive: false,
      bargeInRunId: 5,
      currentRunId: 5,
    }),
    true,
  );
  // Cross-run protection: switched run_id or inactive task must NEVER receive a stale resume.
  assert.equal(
    shouldResumeBargeInOnTeardown({
      statusActive: true,
      bargeInActive: true,
      gracefulDrainActive: false,
      bargeInRunId: 5,
      currentRunId: 6,
    }),
    false,
  );
  assert.equal(
    shouldResumeBargeInOnTeardown({
      statusActive: false,
      bargeInActive: true,
      gracefulDrainActive: false,
      bargeInRunId: 5,
      currentRunId: 5,
    }),
    false,
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      bargeInRunId: 5,
      currentRunId: 6,
    }),
    "ignore",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      bargeInRunId: 5,
      currentRunId: 5,
    }),
    "resume",
  );

  // 2. Backend status sync (`shouldClearLocalBargeInOnStatus`):
  //    - `false -> false` right after local barge-in before backend ack must NOT clear early.
  assert.equal(
    shouldClearLocalBargeInOnStatus({
      bargeInActive: true,
      statusActive: true,
      prevBackendBargeIn: false,
      backendBargeIn: false,
      bargeInRunId: 5,
      currentRunId: 5,
    }),
    false,
  );
  //    - `false -> true` backend ack keeps local bargeInActive true.
  assert.equal(
    shouldClearLocalBargeInOnStatus({
      bargeInActive: true,
      statusActive: true,
      prevBackendBargeIn: false,
      backendBargeIn: true,
      bargeInRunId: 5,
      currentRunId: 5,
    }),
    false,
  );
  //    - `true -> false` backend auto-resume / external resume clears local bargeInActive immediately,
  //      re-arming subsequent speech onset to emit `"barge_in"` again!
  const clearedOnAutoResume = shouldClearLocalBargeInOnStatus({
    bargeInActive: true,
    statusActive: true,
    prevBackendBargeIn: true,
    backendBargeIn: false,
    bargeInRunId: 5,
    currentRunId: 5,
  });
  assert.equal(clearedOnAutoResume, true);
  assert.equal(
    decideSpeechStartAction({ statusActive: true, bargeInActive: !clearedOnAutoResume }),
    "barge_in",
  );
  //    - `run_id` change or `active=false` always clears local bargeInActive.
  assert.equal(
    shouldClearLocalBargeInOnStatus({
      bargeInActive: true,
      statusActive: true,
      prevBackendBargeIn: false,
      backendBargeIn: false,
      bargeInRunId: 5,
      currentRunId: 6,
    }),
    true,
  );
  assert.equal(
    shouldClearLocalBargeInOnStatus({
      bargeInActive: true,
      statusActive: false,
      prevBackendBargeIn: false,
      backendBargeIn: false,
      bargeInRunId: 5,
      currentRunId: 5,
    }),
    true,
  );

  // 3. AudioStreamHandle graceful close: fires onFinal (suppressing onClose) when final arrives
  //    within drain window, and fires onClose when the drain timeout expires with no final.
  const origWs = globalThis.WebSocket;
  const origWin = globalThis.window;
  let lastSocket = null;
  class FakeAudioSocket {
    static OPEN = 1;
    static CLOSED = 3;
    constructor() {
      this.readyState = FakeAudioSocket.OPEN;
      this.sent = [];
      lastSocket = this;
    }
    send(data) {
      this.sent.push(data);
    }
    close() {
      this.readyState = FakeAudioSocket.CLOSED;
      this.onclose?.();
    }
  }
  globalThis.WebSocket = FakeAudioSocket;
  globalThis.window = { setTimeout, clearTimeout };

  try {
    // Case A: drain timeout expires with no final -> onClose fires so draining barge-in resumes.
    let closeCount = 0;
    const hTimeout = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal() {},
      onUnavailable() {},
      onClose() {
        closeCount += 1;
      },
    });
    assert.equal(hTimeout.close({ graceful: true, drainTimeoutMs: 15 }), true);
    assert.equal(closeCount, 0);
    await new Promise((r) => setTimeout(r, 40));
    assert.equal(closeCount, 1);

    // Case B: trailing transcript.final arrives during drain -> onFinal runs, onClose does NOT fire.
    let finalText = "";
    let closeCountB = 0;
    const hFinal = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal(payload) {
        finalText = payload.text;
      },
      onUnavailable() {},
      onClose() {
        closeCountB += 1;
      },
    });
    assert.equal(hFinal.close({ graceful: true, drainTimeoutMs: 50 }), true);
    lastSocket.onmessage?.({
      data: JSON.stringify({ type: "transcript.final", text: "停止", is_stop: true }),
    });
    await new Promise((r) => setTimeout(r, 70));
    assert.equal(finalText, "停止");
    assert.equal(closeCountB, 0);

    // Case C: already-closed socket returns false from graceful close (no drain window entered).
    assert.equal(hFinal.close({ graceful: true, drainTimeoutMs: 50 }), false);
  } finally {
    globalThis.WebSocket = origWs;
    globalThis.window = origWin;
  }
});

test("formatNativeAvCapability returns compact read-only summary for Skydive-17 / video stream", () => {
  assert.equal(formatNativeAvCapability(null), null);
  assert.equal(formatNativeAvCapability(undefined), null);
  assert.equal(
    formatNativeAvCapability({
      action_format: "json",
      video_stream_fps: 0,
    }),
    null,
  );

  const full = formatNativeAvCapability({
    action_format: "skydive_17",
    video_stream_fps: 2,
  });
  assert.deepEqual(full, {
    label: "Skydive-17 · 2fps",
    title: "全双工能力：Skydive-17 原生动作协议 · 视频流 2 FPS",
  });

  const videoOnly = formatNativeAvCapability({
    video_stream_fps: 1.5,
  });
  assert.deepEqual(videoOnly, {
    label: "1.5fps",
    title: "全双工能力：视频流 1.5 FPS",
  });
});

test("audioError never auto-resumes active barge-in, yields to isStop, and suppressed finals resume same-run barge-in", async () => {
  // 1. `audioError: true` ALWAYS returns `ignore` (never `resume`, `steer`, `start`, or `draft`),
  //    even when `statusActive && bargeInActive` or `suppressed: true`.
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      audioError: true,
      suppressed: false,
      bargeInRunId: 4,
      currentRunId: 4,
    }),
    "ignore",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "点左边",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      audioError: true,
      suppressed: true,
      bargeInRunId: 4,
      currentRunId: 4,
    }),
    "ignore",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "打开设置",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      audioError: true,
    }),
    "ignore",
  );
  // 2. `isStop: true` ALWAYS outranks `audioError: true` and `suppressed: true`.
  assert.equal(
    decideVoiceFinalRoute({
      text: "停止",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: true,
      audioError: true,
    }),
    "stop",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "停止",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: true,
      suppressed: true,
    }),
    "stop",
  );

  // 3. `suppressed: true` resumes same-run active barge-in and ignores mismatched runs.
  assert.equal(
    decideVoiceFinalRoute({
      text: "嗯",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      suppressed: true,
      bargeInRunId: 9,
      currentRunId: 9,
    }),
    "resume",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      suppressed: true,
      bargeInRunId: 9,
      currentRunId: 10,
    }),
    "ignore",
  );

  // 4. Error copy distinguishes paused barge-in from generic recognition failures.
  assert.equal(
    formatAudioFinalErrorToast("audio_chunk_rejected", {
      statusActive: true,
      bargeInActive: true,
    }),
    "语音传输异常，任务已保持暂停，请重试或改用文字",
  );
  assert.equal(
    formatAudioFinalErrorToast("local_asr_failed", {
      statusActive: true,
      bargeInActive: false,
    }),
    "语音识别异常，请重试",
  );

  // 5. AudioStreamHandle parses `error` cleanly and keeps active barge-in paused on error finals
  //    (even during graceful mic-off drain).
  const origWs = globalThis.WebSocket;
  const origWin = globalThis.window;
  let lastSocket = null;
  class FakeAudioSocket {
    static OPEN = 1;
    static CLOSED = 3;
    constructor() {
      this.readyState = FakeAudioSocket.OPEN;
      this.sent = [];
      lastSocket = this;
    }
    send(data) {
      this.sent.push(data);
    }
    close() {
      this.readyState = FakeAudioSocket.CLOSED;
      this.onclose?.();
    }
  }
  globalThis.WebSocket = FakeAudioSocket;
  globalThis.window = { setTimeout, clearTimeout };

  try {
    let bargeInActive = true;
    let resumeSent = 0;
    let steerSent = 0;
    let closeCount = 0;
    let receivedErr = null;
    const hErr = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal(payload) {
        receivedErr = payload;
        const route = decideVoiceFinalRoute({
          text: payload.text,
          statusActive: true,
          bargeInActive,
          voiceAutoSend: true,
          isStop: payload.isStop,
          audioError: Boolean(payload.error),
          suppressed: payload.suppressed,
        });
        if (route === "resume") {
          bargeInActive = false;
          resumeSent += 1;
        } else if (route === "steer") {
          steerSent += 1;
        }
      },
      onUnavailable() {},
      onClose() {
        closeCount += 1;
        resumeSent += 1;
      },
    });
    assert.equal(hErr.close({ graceful: true, drainTimeoutMs: 40 }), true);
    lastSocket.onmessage?.({
      data: JSON.stringify({
        type: "transcript.final",
        text: "",
        is_stop: false,
        suppressed: false,
        error: "  audio_chunk_rejected  ",
        utterance_id: "u-err-1",
      }),
    });
    await new Promise((r) => setTimeout(r, 60));
    assert.equal(receivedErr?.error, "audio_chunk_rejected");
    assert.equal(bargeInActive, true);
    assert.equal(resumeSent, 0);
    assert.equal(steerSent, 0);
    assert.equal(closeCount, 0);
  } finally {
    globalThis.WebSocket = origWs;
    globalThis.window = origWin;
  }
});

test("barge-in holdReason blocks teardown/noise resume for draft & error while yielding to stop", () => {
  for (const holdReason of ["draft", "error"]) {
    assert.equal(
      shouldResumeBargeInOnTeardown({
        statusActive: true,
        bargeInActive: true,
        gracefulDrainActive: false,
        holdReason,
        bargeInRunId: 15,
        currentRunId: 15,
      }),
      false,
    );
    // Subsequent ambient noise (`suppressed: true` / `discarded: true` / empty) must NOT trigger `resume`.
    assert.equal(
      decideVoiceFinalRoute({
        text: "",
        statusActive: true,
        bargeInActive: true,
        voiceAutoSend: true,
        isStop: false,
        suppressed: true,
        holdReason,
        bargeInRunId: 15,
        currentRunId: 15,
      }),
      "ignore",
    );
    assert.equal(
      decideVoiceFinalRoute({
        text: "",
        statusActive: true,
        bargeInActive: true,
        voiceAutoSend: true,
        isStop: false,
        discarded: true,
        holdReason,
        bargeInRunId: 15,
        currentRunId: 15,
      }),
      "ignore",
    );
    // Emergency stop ALWAYS outranks any hold reason.
    assert.equal(
      decideVoiceFinalRoute({
        text: "停止",
        statusActive: true,
        bargeInActive: true,
        voiceAutoSend: false,
        isStop: true,
        holdReason,
        bargeInRunId: 15,
        currentRunId: 15,
      }),
      "stop",
    );
  }

  // Once holdReason is cleared (`null`), normal teardown resume works again.
  assert.equal(
    shouldResumeBargeInOnTeardown({
      statusActive: true,
      bargeInActive: true,
      gracefulDrainActive: false,
      holdReason: null,
      bargeInRunId: 15,
      currentRunId: 15,
    }),
    true,
  );
});

test("computeHudLayout pre-accounts for capability badge height and hud:set-layout-async resizes before focusing", async () => {
  assert.deepEqual(
    computeHudLayout({ isOpen: false, isCollapsedActive: false, measuredHeight: 38 }),
    { expanded: false, width: 96, height: 50 },
  );
  assert.deepEqual(
    computeHudLayout({ isOpen: false, isCollapsedActive: true, measuredHeight: 38 }),
    { expanded: false, width: 284, height: 50 },
  );
  assert.deepEqual(
    computeHudLayout({
      isOpen: true,
      isCollapsedActive: false,
      measuredHeight: 44,
      hasCapabilityBadge: true,
    }),
    { expanded: true, width: 392, height: 90 },
  );

  const { handlers, hudWin, trace, makeIpcEvent } = await bootMainShell({
    supportsClickThrough: false,
    displays: [{ workArea: { width: 1280, height: 720, x: 0, y: 0 } }],
  });

  const ev = makeIpcEvent(hudWin);
  trace.length = 0;

  // Expanding resizes bounds FIRST, then steals focus atomically.
  const okExpand = handlers["hud:set-layout-async"](ev, {
    expanded: true,
    width: 392,
    height: 90,
    focus: true,
    epoch: 2,
  });
  assert.equal(okExpand, true);
  const setBoundsIdx = trace.findIndex((t) => t[0] === "hud.setBounds");
  const focusIdx = trace.findIndex((t) => t[0] === "app.focus");
  assert.ok(setBoundsIdx >= 0 && focusIdx > setBoundsIdx);

  // Identical bounds are deduplicated (zero redundant setBounds).
  trace.length = 0;
  handlers["hud:set-layout-async"](ev, {
    expanded: true,
    width: 392,
    height: 90,
    epoch: 2,
  });
  assert.equal(trace.some((t) => t[0] === "hud.setBounds"), false);

  // Stale epoch collapse is ignored.
  trace.length = 0;
  const stale = handlers["hud:set-layout-async"](ev, {
    expanded: false,
    width: 96,
    height: 50,
    releaseFocus: true,
    epoch: 1,
  });
  assert.equal(stale, false);
  assert.deepEqual(trace, []);

  // Current epoch collapse shrinks bounds and yields macOS focus without hud.blur() twitch.
  trace.length = 0;
  const okCollapse = handlers["hud:set-layout-async"](ev, {
    expanded: false,
    width: 96,
    height: 50,
    releaseFocus: true,
    epoch: 3,
  });
  assert.equal(okCollapse, true);
  assert.deepEqual(trace, [
    ["hud.setBounds", 96, 50],
    ["hud.setFocusable", false],
    ["app.hide"],
    ["hud.showInactive"],
  ]);
});

test("deriveHudVisualTone covers all HUD atmosphere states with strict priority and no stale error/done bleed", () => {
  const activeStatus = {
    state: "running",
    active: true,
    goal: "打开浏览器",
    step: 2,
    runtime: "desktop",
    gateway_url: "http://127.0.0.1:8000",
    work_mode: "continuous",
    confirmation: null,
  };
  const idleStatus = { ...activeStatus, state: "idle", active: false };
  const confirmReq = { request_id: "req-1", describe: "click", reason: "risky" };

  assert.equal(
    deriveHudVisualTone({
      connected: false,
      confirmReq,
      voiceActive: true,
      engineState: "running",
      status: activeStatus,
      hasPendingStart: true,
    }),
    "offline",
  );
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq,
      voiceActive: true,
      engineState: "running",
      status: { ...activeStatus, barge_in: true },
      hasPendingStart: false,
    }),
    "confirm",
  );
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: true,
      engineState: "running",
      status: { ...activeStatus, barge_in: true },
      hasPendingStart: false,
    }),
    "barge_in",
  );
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: true,
      engineState: "running",
      status: activeStatus,
      hasPendingStart: false,
    }),
    "listening",
  );
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: false,
      engineState: "waiting_user",
      status: { ...activeStatus, state: "waiting_user" },
      hasPendingStart: false,
    }),
    "waiting",
  );
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: false,
      engineState: "running",
      status: activeStatus,
      hasPendingStart: false,
      noticeKind: "error",
      toastText: "上一次错误",
      toastTone: "error",
    }),
    "running",
  );
  // Idle error cues surface `error`; stale toastTone="error" with empty toastText must NOT stick.
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: false,
      engineState: "idle",
      status: idleStatus,
      hasPendingStart: false,
      dispatchError: "连接已断开",
    }),
    "error",
  );
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: false,
      engineState: "idle",
      status: idleStatus,
      hasPendingStart: false,
      toastText: "",
      toastTone: "error",
    }),
    "idle",
  );
  // Fresh completion with active info toast surfaces `done`, then returns to `idle` once cleared.
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: false,
      engineState: "idle",
      status: idleStatus,
      hasPendingStart: false,
      noticeKind: "done",
      toastText: "已完成",
      toastTone: "info",
    }),
    "done",
  );
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: false,
      engineState: "idle",
      status: idleStatus,
      hasPendingStart: false,
      noticeKind: "done",
      toastText: "",
      toastTone: "info",
    }),
    "idle",
  );
});

test("audio level damping uses fast attack / exponential decay and bounded 5-bar scales", () => {
  // Fast attack vs slower exponential decay over equal magnitude jumps
  const afterAttack = smoothAudioLevel(0, 0.2);
  const afterDecay = smoothAudioLevel(1, 0);
  assert.ok(afterAttack > 0.5, `expected fast attack > 0.5, got ${afterAttack}`);
  assert.ok(afterDecay > 0.7 && afterDecay < 0.85, `expected smooth decay in (0.7,0.85), got ${afterDecay}`);

  // Repeated silence converges cleanly to exact 0 without subnormal drift
  let level = 0.9;
  for (let i = 0; i < 40; i += 1) {
    level = smoothAudioLevel(level, 0);
  }
  assert.equal(level, 0);

  // Non-finite or out-of-range values clamp safely
  assert.equal(smoothAudioLevel(Number.NaN, Number.POSITIVE_INFINITY), 0);
  assert.ok(smoothAudioLevel(0.5, 10) <= 1);

  const liveScales = computeLevelBarScales(0.85, false);
  assert.equal(liveScales.length, 5);
  for (const s of liveScales) {
    assert.ok(Number.isFinite(s) && s >= 0.24 && s <= 1, `scale out of bounds: ${s}`);
  }
  assert.ok(liveScales[2] > liveScales[0] && liveScales[2] > liveScales[4]);

  const connScales = computeLevelBarScales(0, true);
  assert.equal(connScales.length, 5);
  assert.ok(connScales[2] > connScales[0]);
});

test("desktop motion tokens, timing invariants, reduced-motion guards, and wave-bar wiring hold", () => {
  // Collapse transition must finish before Electron window bounds shrink timer fires.
  assert.ok(HUD_MOTION_TIMINGS.collapseMs < HUD_MOTION_TIMINGS.windowShrinkDelayMs);
  assert.ok(HUD_MOTION_TIMINGS.bodyRevealDelayMs < HUD_MOTION_TIMINGS.expandMs);

  const readSrc = (rel) =>
    fs.readFileSync(new URL(rel, import.meta.url), "utf8").replace(/\r\n/g, "\n");
  const motionCss = readSrc("../src/shared/motion.css");
  const hudCss = readSrc("../src/hud/styles.css");
  const overlayCss = readSrc("../src/overlay/styles.css");
  const traceCss = readSrc("../src/trace/styles.css");
  const settingsCss = readSrc("../src/settings/styles.css");
  const glyphsTsx = readSrc("../src/hud/Glyphs.tsx");

  for (const token of [
    "--ms-ease-quart",
    "--ms-ease-out",
    "--ms-ease-glide",
    "--ms-ease-spring",
    "--ms-dur-morph",
    "--ms-dur-collapse",
    "--ms-dur-pulse",
  ]) {
    assert.ok(motionCss.includes(token), `missing shared motion token: ${token}`);
  }

  for (const [name, css] of [
    ["motion.css", motionCss],
    ["hud/styles.css", hudCss],
    ["overlay/styles.css", overlayCss],
    ["trace/styles.css", traceCss],
    ["settings/styles.css", settingsCss],
  ]) {
    assert.ok(
      css.includes("@media (prefers-reduced-motion: reduce)"),
      `${name} must declare prefers-reduced-motion fallback`,
    );
  }

  for (const entry of [
    "../src/hud/main.tsx",
    "../src/overlay/main.tsx",
    "../src/trace/main.tsx",
    "../src/settings/main.tsx",
  ]) {
    assert.ok(readSrc(entry).includes('../shared/motion.css'), `${entry} must import shared/motion.css`);
  }

  // Regression guard: overlay keyframes must remain compositor-only (no layout reflow properties).
  const overlayKeyframes = overlayCss.match(/@keyframes\s+[^{]+\{[\s\S]*?\n\}/g) ?? [];
  assert.ok(overlayKeyframes.length >= 4);
  assert.equal(/height|margin|padding/.test(overlayKeyframes.join("\n")), false);

  // Regression guard: LevelBars must apply `.ms-wave-bar` so CSS styles & connecting waves take effect.
  assert.ok(glyphsTsx.includes('className="ms-wave-bar"'));

  // Regression guard: trace fresh-item keyframes must stay compositor-only (no height/max-height animation).
  const cardKf = traceCss.match(/@keyframes traceCardEnter\s*\{[\s\S]*?\n\}/)?.[0] ?? "";
  const rowKf = traceCss.match(/@keyframes traceRowEnter\s*\{[\s\S]*?\n\}/)?.[0] ?? "";
  assert.ok(cardKf.length > 0 && rowKf.length > 0);
  assert.equal(/height|margin|padding/.test(cardKf + rowKf), false);

  // Regression guard: TraceApp connects as a read-only observer and checks disposed after fetch.
  const traceTsx = readSrc("../src/trace/TraceApp.tsx");
  assert.ok(traceTsx.includes("{ observer: true }"));
  assert.ok(traceTsx.includes("await syncTracesSnapshot(httpBase, uiToken);\n      if (disposed) return;"));

  // Regression guard: createHudWindow resets clientFocusEpoch so recreated HUD accepts epoch 1.
  const mainCjs = readSrc("../electron/main.cjs");
  assert.ok(mainCjs.includes("shell.clientFocusEpoch = 0;"));
});

test("macOS fixed HUD canvas avoids setBounds jitter on expand/collapse and toggles click-through safely", async () => {
  // 1) Pure pointer hit-test helper for interactive HUD regions.
  const regions = [
    { left: 310, top: 256, right: 386, bottom: 294 }, // compact pill
    { left: 10, top: 180, right: 386, bottom: 248 }, // sheet
    { left: 0, top: 0, right: 0, bottom: 0 }, // hidden empty rect
  ];
  assert.equal(isPointInHudRegions(350, 275, regions), true);
  assert.equal(isPointInHudRegions(306, 275, regions), true); // inside 4px entry halo
  assert.equal(isPointInHudRegions(305, 275, regions), false); // transparent canvas
  assert.equal(isPointInHudRegions(120, 40, regions), false);
  assert.equal(isPointInHudRegions(200, 210, regions), true); // inside sheet
  assert.equal(isPointInHudRegions(Number.NaN, 275, regions), false);

  // 2) Electron main.cjs on darwin with setIgnoreMouseEvents keeps fixed 392x300 canvas.
  const {
    handlers,
    hudWin,
    trace,
    getMenuCallback,
    setCursorPoint,
    makeIpcEvent,
  } = await bootMainShell({
    displays: [
      { workArea: { width: 1470, height: 855, x: 0, y: 25 } },
      { workArea: { width: 1920, height: 1055, x: 1470, y: 25 } },
    ],
  });

  // Initial fixed canvas is anchored bottom-right at 392x300 with click-through enabled.
  assert.deepEqual(hudWin.bounds, { x: 1058, y: 560, width: 392, height: 300 });
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);

  // ready-to-show shows inactive and re-asserts click-through.
  trace.length = 0;
  hudWin._winEvents["ready-to-show"]?.();
  assert.deepEqual(trace, [
    ["hud.showInactive"],
    ["hud.setIgnoreMouseEvents", true, true],
  ]);

  const ev = makeIpcEvent(hudWin);
  const badEv = { sender: {}, senderFrame: hudWin.webContents.mainFrame };

  // Unauthorized sender cannot toggle click-through.
  trace.length = 0;
  handlers["hud:set-ignore-mouse"](badEv, false);
  assert.deepEqual(trace, []);

  // Hovering pill disables click-through (deduplicated).
  handlers["hud:set-ignore-mouse"](ev, false);
  handlers["hud:set-ignore-mouse"](ev, false);
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", false, false]]);

  // Expanding makes ZERO setBounds calls while stealing focus cleanly.
  trace.length = 0;
  assert.equal(
    handlers["hud:set-layout-async"](ev, {
      expanded: true,
      width: 392,
      height: 90,
      focus: true,
      epoch: 1,
    }),
    true,
  );
  assert.equal(trace.some((t) => t[0] === "hud.setBounds"), false);
  assert.ok(trace.some((t) => t[0] === "app.focus"));

  // Collapsing back to compact makes ZERO setBounds/blur calls and re-applies click-through after showInactive.
  handlers["hud:set-ignore-mouse"](ev, true);
  trace.length = 0;
  assert.equal(
    handlers["hud:set-layout-async"](ev, {
      expanded: false,
      width: 96,
      height: 50,
      releaseFocus: true,
      epoch: 2,
    }),
    true,
  );
  assert.equal(trace.some((t) => t[0] === "hud.setBounds"), false);
  assert.deepEqual(trace, [
    ["hud.setFocusable", false],
    ["app.hide"],
    ["hud.showInactive"],
    ["hud.setIgnoreMouseEvents", true, true],
  ]);

  // Redundant release while unfocused on darwin also avoids hud.blur() shrink/fade twitch.
  trace.length = 0;
  handlers["hud:release-focus"](ev, { epoch: 2 });
  assert.deepEqual(trace, [["hud.setFocusable", false]]);

  // Native context menu dismissal restores click-through if cursor moved outside HUD bounds
  // AND notifies renderer with live cursor coordinates (covering transparent-area dismissal too).
  handlers["hud:set-ignore-mouse"](ev, false);
  trace.length = 0;
  hudWin.sent.length = 0;
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  setCursorPoint({ x: 100, y: 100 });
  getMenuCallback()?.();
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);
  assert.deepEqual(JSON.parse(JSON.stringify(hudWin.sent)), [
    ["hud:sync-mouse-passthrough", { inside: false, clientX: -958, clientY: -460 }],
  ]);

  // Menu dismissed over transparent area inside HUD bounds forwards local coords to renderer for re-hit-test.
  handlers["hud:set-ignore-mouse"](ev, false);
  trace.length = 0;
  hudWin.sent.length = 0;
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  setCursorPoint({ x: hudWin.bounds.x + 120, y: hudWin.bounds.y + 40 });
  getMenuCallback()?.();
  assert.deepEqual(JSON.parse(JSON.stringify(hudWin.sent)), [
    ["hud:sync-mouse-passthrough", { inside: true, clientX: 120, clientY: 40 }],
  ]);

  // Dragging collapsed pill can reach top-left visible edge (x=8, y=33) instead of canvas-edge (318, 264).
  handlers["hud:move-by"](ev, { dx: -2000, dy: -2000 });
  assert.equal(hudWin.bounds.x + hudWin.bounds.width, 8 + 96);
  assert.equal(hudWin.bounds.y + hudWin.bounds.height, 25 + 8 + 50);

  // Expanding while parked at top-left clamps visible 392x90 panel completely inside workArea.
  handlers["hud:set-layout-async"](ev, {
    expanded: true,
    width: 392,
    height: 90,
    focus: true,
    epoch: 3,
  });
  assert.equal(hudWin.bounds.x, 8);
  assert.equal(hudWin.bounds.y + hudWin.bounds.height, 25 + 8 + 90);

  // Collapsing returns to top-left parking spot cleanly, and dragging right crosses into Display 2.
  handlers["hud:set-layout-async"](ev, {
    expanded: false,
    width: 96,
    height: 50,
    releaseFocus: true,
    epoch: 4,
  });
  assert.equal(hudWin.bounds.x + hudWin.bounds.width, 8 + 96);
  handlers["hud:move-by"](ev, { dx: 1360, dy: 200 }); // near Display 1 right seam (1464)
  handlers["hud:move-by"](ev, { dx: 20, dy: 0 }); // crosses seam into Display 2 smoothly
  assert.ok(
    hudWin.bounds.x + hudWin.bounds.width > 1470,
    `expected anchorRight > 1470, got ${hudWin.bounds.x + hudWin.bounds.width}`,
  );

  // Regression: dragging down into taller Display 2's overhang below Display 1 and back left
  // must stay inside Display 2 (never escape into off-screen dead zone under shorter Display 1).
  const stepDrag = (targetRight, targetBottom) => {
    for (let i = 0; i < 600; i += 1) {
      const curR = hudWin.bounds.x + hudWin.bounds.width;
      const curB = hudWin.bounds.y + hudWin.bounds.height;
      const dx = Math.max(-8, Math.min(8, targetRight - curR));
      const dy = Math.max(-8, Math.min(8, targetBottom - curB));
      if (dx === 0 && dy === 0) break;
      handlers["hud:move-by"](ev, { dx, dy });
    }
  };
  stepDrag(1850, 835);
  stepDrag(3382, 1040);
  stepDrag(1470, 1040);
  const visLeft = hudWin.bounds.x + hudWin.bounds.width - 96;
  const visRight = hudWin.bounds.x + hudWin.bounds.width;
  const visTop = hudWin.bounds.y + hudWin.bounds.height - 50;
  const visBottom = hudWin.bounds.y + hudWin.bounds.height;
  assert.ok(visLeft >= 1470 + 8 && visRight <= 3390 - 8, `expected x inside Display 2, got [${visLeft}..${visRight}]`);
  assert.ok(visTop >= 25 + 8 && visBottom <= 1080 - 8, `expected y inside Display 2, got [${visTop}..${visBottom}]`);
});

test("macOS HUD release with Settings visible focuses Settings on ordinary collapse but yields to external target on task handoff", async () => {
  const { handlers, windows, hudWin, trace, getLastMenuItems, makeIpcEvent } = await bootMainShell({
    displays: [{ workArea: { width: 1470, height: 855, x: 0, y: 25 } }],
  });

  const ev = makeIpcEvent(hudWin);
  // Open Preferences window via HUD menu so settingsVisible === true.
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  const prefItem = getLastMenuItems().find((i) => i.label && i.label.includes("偏好设置"));
  assert.ok(prefItem, "expected Preferences menu item");
  prefItem.click();
  const settingsWin = windows[1];
  assert.ok(settingsWin && settingsWin.isVisible());

  // 1) Ordinary collapse (yieldToExternal omitted/false): keeps Settings open, focuses Settings, no app.hide(), no hud.blur().
  handlers["hud:focus"](ev, { epoch: 1 });
  trace.length = 0;
  handlers["hud:set-layout-async"](ev, {
    expanded: false,
    width: 96,
    height: 50,
    releaseFocus: true,
    epoch: 2,
  });
  assert.deepEqual(trace, [
    ["hud.setFocusable", false],
    ["settings.focus"],
  ]);

  // 2) Task handoff (yieldToExternal: true, e.g. startGoal / steerGoal / confirm approval):
  // MUST NOT focus Settings; MUST hide app and restore external target focus cleanly without hud.blur().
  handlers["hud:focus"](ev, { epoch: 3 });
  trace.length = 0;
  const syncEv = { ...ev, returnValue: undefined };
  handlers["hud:set-layout"](syncEv, {
    expanded: false,
    width: 96,
    height: 50,
    releaseFocus: true,
    yieldToExternal: true,
    epoch: 4,
  });
  assert.equal(syncEv.returnValue, true);
  assert.equal(trace.some((t) => t[0] === "settings.focus"), false);
  assert.equal(trace.some((t) => t[0] === "hud.blur"), false);
  assert.deepEqual(trace, [
    ["hud.setFocusable", false],
    ["app.hide"],
    ["hud.showInactive"],
    ["hud.setIgnoreMouseEvents", true, true],
  ]);
});

test("voice activity phase, quantization, and screen overlay helpers handle coordinates, traces, and captions cleanly", () => {
  assert.equal(quantizeAudioLevel(-0.2), 0);
  assert.equal(quantizeAudioLevel(Number.NaN), 0);
  assert.equal(quantizeAudioLevel(0.126), 0.13);
  assert.equal(quantizeAudioLevel(1.4), 1);

  assert.equal(
    deriveVoiceActivityPhase({
      micOn: false,
      micStarting: false,
      isBargeIn: false,
      userSpeaking: false,
      hasLivePartial: false,
    }),
    "off",
  );
  assert.equal(
    deriveVoiceActivityPhase({
      micOn: false,
      micStarting: true,
      isBargeIn: false,
      userSpeaking: false,
      hasLivePartial: false,
    }),
    "connecting",
  );
  assert.equal(
    deriveVoiceActivityPhase({
      micOn: true,
      micStarting: false,
      isBargeIn: false,
      userSpeaking: false,
      hasLivePartial: false,
    }),
    "listening",
  );
  assert.equal(
    deriveVoiceActivityPhase({
      micOn: true,
      micStarting: false,
      isBargeIn: false,
      userSpeaking: true,
      hasLivePartial: false,
    }),
    "speaking",
  );
  assert.equal(
    deriveVoiceActivityPhase({
      micOn: true,
      micStarting: false,
      isBargeIn: false,
      userSpeaking: false,
      hasLivePartial: true,
    }),
    "speaking",
  );
  assert.equal(
    deriveVoiceActivityPhase({
      micOn: true,
      micStarting: false,
      isBargeIn: true,
      userSpeaking: true,
      hasLivePartial: true,
    }),
    "barge_in",
  );

  // Coordinate projection mirrors NormCoord.to_display_xy.
  assert.deepEqual(normToViewportPoint(0, 0, 1280, 720), { x: 0, y: 0 });
  assert.deepEqual(normToViewportPoint(1000, 1000, 1280, 720), { x: 1279, y: 719 });
  assert.deepEqual(normToViewportPoint(500, 500, 1280, 720), { x: 640, y: 360 });
  assert.deepEqual(normToViewportPoint(-50, 1200, 1000, 500), { x: 0, y: 499 });
  assert.equal(normToViewportPoint(Number.NaN, 500, 1280, 720), null);
  assert.equal(normToViewportPoint(500, 500, 0, 720), null);

  assert.equal(inferScrollDirection(0, 120), "down");
  assert.equal(inferScrollDirection(0, -80), "up");
  assert.equal(inferScrollDirection(50, 10), "right");
  assert.equal(inferScrollDirection(-50, 10), "left");
  assert.equal(inferScrollDirection(0, 0), undefined);
  assert.equal(formatOverlayActionLabel("hotkey", { keys: ["cmd", "l"] }), "快捷键 cmd+l");
  assert.equal(formatOverlayActionLabel("scroll", { scrollDir: "up" }), "向上滚动");

  // TraceEvent -> OverlayEvent translation
  assert.deepEqual(
    extractOverlayActionFromTrace({
      id: 1,
      ts: 1,
      run_id: 1,
      kind: "step.proposal",
      step: 2,
      action: { action: "click", x: 320, y: 480 },
    }),
    {
      type: "pointer.action",
      action: "click",
      label: "点击",
      x: 320,
      y: 480,
      endX: undefined,
      endY: undefined,
      scrollDir: undefined,
      step: 2,
    },
  );
  assert.deepEqual(
    extractOverlayActionFromTrace({
      id: 2,
      ts: 2,
      run_id: 1,
      kind: "step.proposal",
      step: 3,
      action: { action: "drag", x: 100, y: 200, end_x: 600, end_y: 700 },
    }),
    {
      type: "pointer.action",
      action: "drag",
      label: "拖拽",
      x: 100,
      y: 200,
      endX: 600,
      endY: 700,
      scrollDir: undefined,
      step: 3,
    },
  );
  assert.deepEqual(
    extractOverlayActionFromTrace({
      id: 3,
      ts: 3,
      run_id: 1,
      kind: "step.proposal",
      step: 4,
      action: { action: "hotkey", keys: ["cmd", "k"] },
    }),
    {
      type: "pointer.action",
      action: "hotkey",
      label: "快捷键 cmd+k",
      step: 4,
    },
  );
  assert.equal(
    extractOverlayActionFromTrace({
      id: 4,
      ts: 4,
      run_id: 1,
      kind: "step.proposal",
      step: 5,
      action: { action: "wait", duration_ms: 500 },
    }),
    null,
  );
  assert.equal(
    extractOverlayActionFromTrace({
      id: 5,
      ts: 5,
      run_id: 1,
      kind: "step.result",
      step: 2,
      ok: true,
    }),
    null,
  );
  assert.deepEqual(
    extractOverlayActionFromTrace({
      id: 6,
      ts: 6,
      run_id: 1,
      kind: "step.result",
      step: 2,
      ok: false,
      blocked: true,
    }),
    {
      type: "pointer.result",
      ok: false,
      blocked: true,
      denied: false,
      step: 2,
    },
  );
  assert.deepEqual(
    extractOverlayActionFromTrace({
      id: 7,
      ts: 7,
      run_id: 1,
      kind: "run.end",
      completed: true,
    }),
    {
      type: "pointer.hide",
      delayMs: 1100,
    },
  );

  // AudioStreamHandle.setActive sends default streaming partial_interval_ms so live ASR partials work out of the box.
  assert.equal(DEFAULT_AUDIO_PARTIAL_INTERVAL_MS, 450);
  assert.equal(LOCAL_AUDIO_PARTIAL_INTERVAL_MS, 250);
  const OrigWS = globalThis.WebSocket;
  const sentAudioFrames = [];
  class FakeAudioWS {
    static OPEN = 1;
    constructor() {
      this.readyState = 1;
      this.bufferedAmount = 0;
    }
    send(data) {
      sentAudioFrames.push(data);
    }
    close() {}
  }
  globalThis.WebSocket = FakeAudioWS;
  try {
    const stream = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal() {},
      onUnavailable() {},
      onClose() {},
    });
    stream.setActive(false, false);
    stream.setActive(true, false, 0);
    stream.closeImmediate();
  } finally {
    globalThis.WebSocket = OrigWS;
  }
  assert.deepEqual(
    sentAudioFrames.map((raw) => JSON.parse(raw)),
    [
      { type: "state", active: false, tts_active: false, partial_interval_ms: 450 },
      { type: "state", active: true, tts_active: false, partial_interval_ms: 0 },
    ],
  );

  // Caption derivation priorities & equality check
  const idleCaption = deriveOverlayCaption({
    voiceActive: false,
    voicePhase: "off",
    isBargeIn: false,
    audioLevel: 0,
    livePartial: "",
    lastRecognized: "",
    voiceHint: "",
    notice: null,
    noticeText: "",
    confirmOpen: false,
  });
  assert.equal(idleCaption, null);

  const partialCaption = deriveOverlayCaption({
    voiceActive: true,
    voicePhase: "speaking",
    isBargeIn: false,
    audioLevel: 0.42,
    livePartial: "打开日历",
    lastRecognized: "",
    voiceHint: "",
    notice: null,
    noticeText: "",
    confirmOpen: false,
  });
  assert.deepEqual(partialCaption, {
    tone: "speaking",
    tag: "语音输入",
    text: "打开日历",
    showWave: true,
    audioLevel: 0.42,
    connecting: false,
  });
  assert.equal(
    overlayCaptionsEqual(partialCaption, { ...partialCaption, audioLevel: 0.428 }),
    true,
  );
  assert.equal(
    overlayCaptionsEqual(partialCaption, { ...partialCaption, audioLevel: 0.48 }),
    false,
  );

  // Confirm dialog suppresses bottom subtitle platter.
  assert.equal(
    deriveOverlayCaption({
      voiceActive: true,
      voicePhase: "speaking",
      isBargeIn: true,
      audioLevel: 0.5,
      livePartial: "停一下",
      lastRecognized: "",
      voiceHint: "",
      notice: null,
      noticeText: "",
      confirmOpen: true,
    }),
    null,
  );

  const askCaption = deriveOverlayCaption({
    voiceActive: false,
    voicePhase: "off",
    isBargeIn: false,
    audioLevel: 0,
    livePartial: "",
    lastRecognized: "",
    voiceHint: "",
    notice: { id: 1, kind: "ask", text: "请确认收件人邮箱", ok: true },
    noticeText: "请确认收件人邮箱",
    confirmOpen: false,
  });
  assert.equal(askCaption?.tone, "ask");
  assert.equal(askCaption?.tag, "AI 提问");
});

test("Electron main shell lazily creates click-through overlay window, toggles via menu, and binds voice hotkey", async () => {
  const {
    handlers,
    windows,
    shortcuts,
    screenHandlers,
    getLastMenuItems,
    setPrimaryDisplay,
    makeIpcEvent,
  } = await bootMainShell({
    daemonSettings: { voice_hotkey_enabled: true, voice_hotkey: "F5" },
  });

  // Cold boot creates only HUD; overlay stays lazy until needed.
  assert.equal(windows.length, 1);
  const hudWin = windows[0];
  assert.equal(hudWin.loadedUrl, "http://127.0.0.1:8000/hud.html");

  // Voice global shortcut notifies HUD renderer.
  assert.equal(typeof shortcuts["F5"], "function");
  shortcuts["F5"]();
  assert.deepEqual(hudWin.sent, [["hud:toggle-voice", undefined]]);

  const ev = makeIpcEvent(hudWin);
  const badEv = { sender: {}, senderFrame: hudWin.webContents.mainFrame };

  // Unauthorized sender & passive clear events do NOT create overlay.
  handlers["hud:overlay-event"](badEv, { type: "pointer.action", action: "click", label: "点击", x: 500, y: 500 });
  handlers["hud:overlay-event"](ev, { type: "overlay.reset" });
  handlers["hud:overlay-event"](ev, { type: "caption.clear" });
  assert.equal(windows.length, 1);

  // First active overlay event lazily builds the transparent click-through overlay window.
  const clickEv = { type: "pointer.action", action: "click", label: "点击", x: 300, y: 400 };
  handlers["hud:overlay-event"](ev, clickEv);
  assert.equal(windows.length, 2);
  const overlayWin = windows[1];
  assert.equal(overlayWin.loadedUrl, "http://127.0.0.1:8000/overlay.html");
  assert.equal(overlayWin.opts.focusable, false);
  assert.equal(overlayWin.opts.transparent, true);
  assert.ok(overlayWin.ops.some((op) => op[0] === "setIgnoreMouseEvents" && op[1] === true));
  assert.ok(overlayWin.ops.some((op) => op[0] === "setContentProtection" && op[1] === true));

  // Queued until did-finish-load, then flushed in order.
  assert.equal(overlayWin.sent.length, 0);
  overlayWin._winEvents["ready-to-show"]?.();
  overlayWin._wcEvents["did-finish-load"]?.();
  assert.deepEqual(JSON.parse(JSON.stringify(overlayWin.sent)), [["overlay:event", clickEv]]);

  // Display resize re-syncs overlay bounds.
  setPrimaryDisplay({
    bounds: { x: 0, y: 0, width: 1728, height: 1117 },
    workArea: { x: 0, y: 37, width: 1728, height: 1080 },
  });
  screenHandlers["display-metrics-changed"]?.();
  assert.deepEqual(overlayWin.bounds, { x: 0, y: 0, width: 1728, height: 1117 });

  // Menu toggle disables overlay (sends reset + hides) and ignores further events until re-enabled.
  overlayWin.sent.length = 0;
  overlayWin.ops.length = 0;
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  const toggleItem = getLastMenuItems().find((it) => it.label === "✓ 屏幕跟随动效与字幕");
  assert.ok(toggleItem, "expected overlay toggle menu item");
  toggleItem.click();
  assert.deepEqual(JSON.parse(JSON.stringify(overlayWin.sent)), [["overlay:event", { type: "overlay.reset" }]]);
  assert.ok(overlayWin.ops.some((op) => op[0] === "hide"));

  overlayWin.sent.length = 0;
  handlers["hud:overlay-event"](ev, clickEv);
  assert.equal(overlayWin.sent.length, 0);

  // Re-enabling via menu restores overlay and forwards new events.
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  const enableItem = getLastMenuItems().find((it) => it.label === "屏幕跟随动效与字幕");
  assert.ok(enableItem);
  enableItem.click();
  assert.ok(overlayWin.ops.some((op) => op[0] === "showInactive"));
  handlers["hud:overlay-event"](ev, clickEv);
  assert.deepEqual(JSON.parse(JSON.stringify(overlayWin.sent)), [["overlay:event", clickEv]]);
});

test("AudioStreamHandle.setActive sends partial_interval_ms when provided", () => {
  const sent = [];
  const origWs = globalThis.WebSocket;
  globalThis.WebSocket = class FakeWs {
    static OPEN = 1;
    readyState = 1;
    binaryType = "";
    send(data) {
      sent.push(JSON.parse(String(data)));
    }
    close() {}
  };
  try {
    const handle = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal() {},
      onUnavailable() {},
      onClose() {},
    });
    handle.setActive(false, false, DEFAULT_AUDIO_PARTIAL_INTERVAL_MS);
    handle.setActive(true, true, 0);
    handle.closeImmediate();
  } finally {
    globalThis.WebSocket = origWs;
  }
  assert.deepEqual(sent, [
    { type: "state", active: false, tts_active: false, partial_interval_ms: DEFAULT_AUDIO_PARTIAL_INTERVAL_MS },
    { type: "state", active: true, tts_active: true, partial_interval_ms: 0 },
  ]);
});

test("main.cjs toggles Trace click-through while running and yields Settings/Trace focus when collapsed", async () => {
  const { handlers, windows, hudWin, appOps, getLastMenuItems, makeIpcEvent } = await bootMainShell({
    trackFocus: true,
    initialVisible: "fromOpts",
    displays: [
      {
        bounds: { x: 0, y: 0, width: 1470, height: 956 },
        workArea: { x: 0, y: 33, width: 1470, height: 923 },
      },
    ],
  });

  const hudEv = makeIpcEvent(hudWin);

  // Enable Trace click-through BEFORE opening Trace; opening mid-run must use showInactive + click-through.
  handlers["hud:set-trace-passthrough"](hudEv, true);
  handlers["hud:open-trace"](hudEv);
  const traceWin = windows[1];
  assert.equal(traceWin.loadedUrl, "http://127.0.0.1:8000/trace.html");
  assert.ok(traceWin.ops.some((op) => op[0] === "setIgnoreMouseEvents" && op[1] === true));
  traceWin._winEvents["ready-to-show"]?.();
  traceWin._wcEvents["did-finish-load"]?.();
  assert.ok(traceWin.ops.some((op) => op[0] === "showInactive"));
  assert.equal(traceWin.ops.some((op) => op[0] === "focus"), false);
  assert.deepEqual(traceWin.sent.at(-1), ["trace:passthrough", true]);

  // Unauthorized sender (Trace itself) cannot flip Trace passthrough.
  const traceEv = makeIpcEvent(traceWin);
  traceWin.ops.length = 0;
  handlers["hud:set-trace-passthrough"](traceEv, false);
  assert.equal(traceWin.ops.length, 0);

  // Open Settings and focus it; yielding focus from a collapsed HUD must still call app.hide()
  // and re-apply Trace click-through after trace.showInactive().
  handlers["hud:show-menu"](hudEv, { recording: false, active: true });
  const prefItem = getLastMenuItems().find((it) => it.label === "偏好设置…");
  assert.ok(prefItem);
  prefItem.click();
  const settingsWin = windows[2];
  settingsWin._winEvents["ready-to-show"]?.();
  assert.equal(settingsWin.isFocused(), true);

  appOps.length = 0;
  traceWin.ops.length = 0;
  const syncEv = { ...hudEv, returnValue: undefined };
  handlers["hud:set-layout"](syncEv, {
    expanded: false,
    width: 248,
    height: 38,
    releaseFocus: true,
    yieldToExternal: true,
    epoch: 1,
  });
  assert.equal(syncEv.returnValue, true);
  assert.deepEqual(JSON.parse(JSON.stringify(appOps)), [["app.hide"]]);
  assert.deepEqual(traceWin.ops, [
    ["showInactive"],
    ["setIgnoreMouseEvents", true, false],
  ]);

  // Stopping the run immediately restores Trace clickability; HUD close also resets passthrough.
  traceWin.ops.length = 0;
  handlers["hud:set-trace-passthrough"](hudEv, false);
  assert.deepEqual(traceWin.ops, [["setIgnoreMouseEvents", false, false]]);
  assert.deepEqual(traceWin.sent.at(-1), ["trace:passthrough", false]);

  handlers["hud:set-trace-passthrough"](hudEv, true);
  traceWin.ops.length = 0;
  hudWin._winEvents["closed"]?.();
  assert.deepEqual(traceWin.ops, [["setIgnoreMouseEvents", false, false]]);
});

test("deriveBriefText suppresses duplicate voice transcripts when center overlay is active and overlay styles use emerald cursor", () => {
  // When center overlay handles voice transcripts, right-hand HUD capsule must not repeat them.
  assert.equal(
    deriveBriefText({
      livePartial: "打开小红书…",
      toastText: "",
      lastRecognized: "",
      engineState: "idle",
      statusActive: false,
      noticeText: "",
      hasPendingStart: false,
      voiceActive: true,
      voiceHint: "聆听中",
      suppressVoiceTranscript: true,
    }),
    "收音中",
  );
  assert.equal(
    deriveBriefText({
      livePartial: "",
      toastText: "",
      lastRecognized: "打开小红书",
      engineState: "idle",
      statusActive: false,
      noticeText: "",
      hasPendingStart: false,
      voiceActive: false,
      voiceHint: "",
      suppressVoiceTranscript: true,
    }),
    "",
  );
  // Active task status and error toasts still surface on the right-hand HUD capsule.
  assert.equal(
    deriveBriefText({
      livePartial: "点下面…",
      toastText: "",
      lastRecognized: "点下面",
      engineState: "running",
      statusActive: true,
      noticeText: "滚动页面",
      hasPendingStart: false,
      voiceActive: true,
      voiceHint: "聆听中",
      suppressVoiceTranscript: true,
    }),
    "滚动页面",
  );
  // Fallback when overlay is disabled still displays recognized text on the HUD.
  assert.equal(
    deriveBriefText({
      livePartial: "",
      toastText: "",
      lastRecognized: "打开小红书",
      engineState: "idle",
      statusActive: false,
      noticeText: "",
      hasPendingStart: false,
      voiceActive: false,
      voiceHint: "",
      suppressVoiceTranscript: false,
    }),
    "打开小红书",
  );

  // Verify sculpted emerald Skydive cursor SVG and unified emerald overlay palette.
  const overlayTsx = fs.readFileSync(
    path.resolve(import.meta.dirname, "..", "src", "overlay", "OverlayApp.tsx"),
    "utf8",
  );
  const overlayCss = fs.readFileSync(
    path.resolve(import.meta.dirname, "..", "src", "overlay", "styles.css"),
    "utf8",
  );
  assert.ok(overlayTsx.includes("msOvCursorEmerald"), "expected emerald cursor gradient");
  assert.ok(overlayTsx.includes("ms-ov-tip-halo"), "expected subtle tip beacon");
  assert.ok(overlayCss.includes("--ov-emerald: #34d399"), "expected emerald theme token");
  assert.ok(!overlayCss.includes("#0ea5e9"), "should not retain legacy cyan cursor fill");
  assert.ok(!overlayCss.includes("#38bdf8"), "should not retain legacy cyan ripple/caption theme");

  // Compact HUD listening capsule stays compact (84px inside 96px canvas) with emerald recording trigger.
  const hudCss = fs.readFileSync(
    path.resolve(import.meta.dirname, "..", "src", "hud", "styles.css"),
    "utf8",
  );
  assert.ok(hudCss.includes(".ms-pill.collapsed.compact.listening"), "expected compact listening rule");
  assert.ok(hudCss.includes(".ms-mic-trigger.recording"), "expected compact recording mic trigger");

  // Spoken steering notices must not echo transcript text on the right HUD while overlay owns captions.
  assert.equal(sanitizeHudNoticeText("已实时纠偏：向下滚动", true), "已实时纠偏");
  assert.equal(sanitizeHudNoticeText("已实时纠偏:点第一个", true), "已实时纠偏");
  assert.equal(sanitizeHudNoticeText("已实时纠偏：向下滚动", false), "已实时纠偏：向下滚动");
  assert.equal(sanitizeHudNoticeText("点击「提交」", true), "点击「提交」");
  assert.equal(
    deriveBriefText({
      livePartial: "",
      toastText: "",
      lastRecognized: "向下滚动",
      engineState: "running",
      statusActive: true,
      noticeText: "已实时纠偏：向下滚动",
      hasPendingStart: false,
      voiceActive: true,
      voiceHint: "聆听中",
      suppressVoiceTranscript: true,
    }),
    "已实时纠偏",
  );
  assert.equal(
    deriveBriefText({
      livePartial: "",
      toastText: "",
      lastRecognized: "",
      engineState: "running",
      statusActive: true,
      noticeText: "已实时纠偏：向下滚动",
      hasPendingStart: false,
      voiceActive: true,
      voiceHint: "聆听中",
      suppressVoiceTranscript: false,
    }),
    "已实时纠偏：向下滚动",
  );

  // Reduced-motion query must cover `.ms-ov-cursor-body.pressing` specificity.
  const reducedMotionIdx = overlayCss.indexOf("@media (prefers-reduced-motion: reduce)");
  assert.ok(reducedMotionIdx >= 0, "expected reduced-motion media query");
  assert.ok(
    overlayCss.slice(reducedMotionIdx).includes(".ms-ov-cursor-body.pressing"),
    "reduced-motion media query must override .ms-ov-cursor-body.pressing transition duration",
  );

  // Overlay caption effect must invalidate cache on disable and depend on overlayEnabled for replay.
  const hudTsx = fs.readFileSync(
    path.resolve(import.meta.dirname, "..", "src", "hud", "HudApp.tsx"),
    "utf8",
  );
  const captionEffectIdx = hudTsx.indexOf("deriveOverlayCaption({");
  assert.ok(captionEffectIdx >= 0);
  const captionEffectSlice = hudTsx.slice(captionEffectIdx - 220, captionEffectIdx + 900);
  assert.ok(
    captionEffectSlice.includes("if (!overlayEnabled)") &&
      captionEffectSlice.includes("lastOverlayCaptionRef.current = null"),
    "disabling overlay must invalidate cached caption so re-enabling replays unchanged text",
  );
  assert.ok(
    captionEffectSlice.includes("overlayEnabled,"),
    "overlay caption effect must depend on overlayEnabled",
  );
  assert.ok(
    hudTsx.includes("noticeText={hudNoticeText}"),
    "HudSheets must receive sanitized hudNoticeText",
  );
});

test("macOS full-screen Space pinning hides Dock, uses NSPanel windows, and re-pins HUD/overlay/trace", async () => {
  const { handlers, windows, hudWin, appOps, getLastMenuItems, makeIpcEvent } = await bootMainShell({
    recordPinningOps: true,
  });

  // 1) macOS hides Dock icon to run as an accessory agent app before creating panels.
  assert.deepEqual(JSON.parse(JSON.stringify(appOps)), [["dock.hide"]]);
  assert.equal(hudWin.opts.type, "panel");
  assert.ok(
    hudWin.ops.some(
      (op) =>
        op[0] === "setVisibleOnAllWorkspaces" &&
        op[1] === true &&
        op[2]?.visibleOnFullScreen === true &&
        op[2]?.skipTransformProcessType === true,
    ),
  );
  assert.ok(
    hudWin.ops.some((op) => op[0] === "setAlwaysOnTop" && op[1] === true && op[2] === "screen-saver" && op[3] === 1),
  );

  // 2) Overlay window uses NSPanel at screen-saver level 0 (above full-screen apps, below HUD level 1).
  const ev = makeIpcEvent(hudWin);
  handlers["hud:overlay-event"](ev, { type: "pointer.action", action: "click", label: "点击", x: 500, y: 500 });
  const overlayWin = windows[1];
  assert.equal(overlayWin.opts.type, "panel");
  assert.ok(
    overlayWin.ops.some(
      (op) =>
        op[0] === "setVisibleOnAllWorkspaces" &&
        op[1] === true &&
        op[2]?.visibleOnFullScreen === true &&
        op[2]?.skipTransformProcessType === true,
    ),
  );
  assert.ok(
    overlayWin.ops.some(
      (op) => op[0] === "setAlwaysOnTop" && op[1] === true && op[2] === "screen-saver" && op[3] === 0,
    ),
  );
  overlayWin._winEvents["ready-to-show"]?.();

  // 3) Releasing HUD focus after app.hide() re-applies full-screen Space pinning on HUD and overlay.
  hudWin.ops.length = 0;
  overlayWin.ops.length = 0;
  handlers["hud:focus"](ev, { epoch: 1 });
  handlers["hud:release-focus"](ev, { epoch: 2 });
  assert.ok(
    hudWin.ops.some(
      (op) =>
        op[0] === "setVisibleOnAllWorkspaces" &&
        op[1] === true &&
        op[2]?.visibleOnFullScreen === true &&
        op[2]?.skipTransformProcessType === true,
    ),
  );
  assert.ok(
    overlayWin.ops.some(
      (op) =>
        op[0] === "setVisibleOnAllWorkspaces" &&
        op[1] === true &&
        op[2]?.visibleOnFullScreen === true &&
        op[2]?.skipTransformProcessType === true,
    ),
  );

  // 4) Unpinning via HUD menu clears full-screen Space pinning; re-pinning restores it.
  hudWin.ops.length = 0;
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  const unpinItem = getLastMenuItems().find((it) => it.label === "✓ 置顶悬浮");
  assert.ok(unpinItem);
  unpinItem.click();
  assert.ok(
    hudWin.ops.some(
      (op) =>
        op[0] === "setVisibleOnAllWorkspaces" &&
        op[1] === false &&
        op[2]?.visibleOnFullScreen === false &&
        op[2]?.skipTransformProcessType === true,
    ),
  );
  assert.ok(hudWin.ops.some((op) => op[0] === "setAlwaysOnTop" && op[1] === false && op[2] === "normal"));

  // 5) Opening Preferences steals macOS app focus so Settings surfaces even with Dock hidden.
  appOps.length = 0;
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  const prefItem = getLastMenuItems().find((it) => it.label === "偏好设置…");
  assert.ok(prefItem);
  prefItem.click();
  const settingsWin = windows[2];
  assert.equal(settingsWin.opts.type, undefined);
  settingsWin._winEvents["ready-to-show"]?.();
  assert.deepEqual(JSON.parse(JSON.stringify(appOps)), [["app.focus", { steal: true }]]);
});

test("superseding voice final defers until newer utterance resolves, flush_ack drains multi-utterance cleanly, and errors tag source", async () => {
  // 1. Valid non-stop utterance with newer speech already started routes to `defer`,
  //    while `isStop: true` ALWAYS routes to `stop` immediately.
  assert.equal(
    decideVoiceFinalRoute({
      text: "打开设置",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      hasNewerActiveSpeech: true,
    }),
    "defer",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "改点左边",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      hasNewerActiveSpeech: true,
    }),
    "defer",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "改点左边",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: false,
      isStop: false,
      hasNewerActiveSpeech: true,
    }),
    "defer",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "停下",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: true,
      hasNewerActiveSpeech: true,
    }),
    "stop",
  );

  // 2. AudioStreamHandle multi-utterance drain with flush_ack, legacy openUtteranceIds drain,
  //    drain timeout metadata, and transcript.error / audio.error source tagging.
  const origWs = globalThis.WebSocket;
  const origWin = globalThis.window;
  let lastSocket = null;
  class FakeAudioSocket {
    static OPEN = 1;
    static CLOSED = 3;
    constructor() {
      this.readyState = FakeAudioSocket.OPEN;
      this.sent = [];
      this.closed = false;
      lastSocket = this;
    }
    send(data) {
      this.sent.push(data);
    }
    close() {
      this.closed = true;
      this.readyState = FakeAudioSocket.CLOSED;
      this.onclose?.();
    }
  }
  globalThis.WebSocket = FakeAudioSocket;
  globalThis.window = { setTimeout, clearTimeout };

  try {
    // Case A: flush_ack: true waits for audio.flushed across 2 utterances and closes immediately on ack.
    const finalsA = [];
    let flushedInfoA = null;
    let closeCountA = 0;
    const hAck = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal(payload) {
        finalsA.push(payload.text);
      },
      onFlushed(info) {
        flushedInfoA = info;
      },
      onUnavailable() {},
      onClose() {
        closeCountA += 1;
      },
    });
    const sockA = lastSocket;
    sockA.onmessage?.({
      data: JSON.stringify({ type: "audio.ready", asr_mode: "local", flush_ack: true }),
    });
    sockA.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: 1 }) });
    sockA.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: 2 }) });
    assert.equal(hAck.close({ graceful: true, drainTimeoutMs: 120 }), true);
    assert.deepEqual(JSON.parse(sockA.sent[sockA.sent.length - 1]), { type: "flush", ack: true });
    sockA.onmessage?.({
      data: JSON.stringify({ type: "transcript.final", text: "打开设置", utterance_id: 1 }),
    });
    assert.equal(sockA.closed, false);
    assert.equal(hAck.hasPendingDrain(), true);
    sockA.onmessage?.({
      data: JSON.stringify({ type: "transcript.final", text: "停下", is_stop: true, utterance_id: 2 }),
    });
    assert.equal(sockA.closed, false);
    sockA.onmessage?.({ data: JSON.stringify({ type: "audio.flushed" }) });
    assert.equal(sockA.closed, true);
    assert.deepEqual(finalsA, ["打开设置", "停下"]);
    assert.deepEqual(flushedInfoA, { hadUnfinalizedSpeech: false });
    assert.equal(closeCountA, 0);

    // Case B: legacy socket without flush_ack stays open after Utterance 1 until Utterance 2 finalizes.
    const finalsB = [];
    const hLegacy = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal(payload) {
        finalsB.push(payload.text);
      },
      onUnavailable() {},
      onClose() {},
    });
    const sockB = lastSocket;
    sockB.onmessage?.({ data: JSON.stringify({ type: "audio.ready" }) });
    sockB.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: "u1" }) });
    sockB.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: "u2" }) });
    assert.equal(hLegacy.close({ graceful: true, drainTimeoutMs: 120 }), true);
    sockB.onmessage?.({
      data: JSON.stringify({ type: "transcript.final", text: "第一句", utterance_id: "u1" }),
    });
    assert.equal(sockB.closed, false);
    assert.equal(hLegacy.hasPendingDrain(), true);
    sockB.onmessage?.({
      data: JSON.stringify({ type: "transcript.final", text: "第二句", utterance_id: "u2" }),
    });
    assert.equal(sockB.closed, true);
    assert.deepEqual(finalsB, ["第一句", "第二句"]);

    // Case C: drain timeout with unfinalized speech reports `{ timedOut: true, hadUnfinalizedSpeech: true }`.
    let closeInfoC = null;
    const hTimeout = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal() {},
      onUnavailable() {},
      onClose(info) {
        closeInfoC = info;
      },
    });
    const sockC = lastSocket;
    sockC.onmessage?.({
      data: JSON.stringify({ type: "audio.ready", asr_mode: "local", flush_ack: true }),
    });
    sockC.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: 9 }) });
    assert.equal(hTimeout.close({ graceful: true, drainTimeoutMs: 20 }), true);
    await new Promise((r) => setTimeout(r, 50));
    assert.deepEqual(closeInfoC, { timedOut: true, hadUnfinalizedSpeech: true });

    // Case D: transcript.error and audio.error pass explicit source to onUnavailable and close drain.
    const errorsD = [];
    const hErr = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal() {},
      onUnavailable(detail, source) {
        errorsD.push({ detail, source });
      },
      onClose() {},
    });
    const sockD = lastSocket;
    sockD.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: 11 }) });
    assert.equal(hErr.close({ graceful: true, drainTimeoutMs: 120 }), true);
    sockD.onmessage?.({
      data: JSON.stringify({
        type: "transcript.error",
        detail: "ASR backend failed (RuntimeError)",
        utterance_id: 11,
      }),
    });
    assert.equal(sockD.closed, true);
    assert.deepEqual(errorsD, [
      { detail: "ASR backend failed (RuntimeError)", source: "transcript.error" },
    ]);

    // Case E: unexpected ws.onclose (non-timeout) while utterance is open reports hadUnfinalizedSpeech: true.
    let closeInfoE = null;
    const hCloseE = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal() {},
      onUnavailable() {},
      onClose(info) {
        closeInfoE = info;
      },
    });
    const sockE = lastSocket;
    sockE.onmessage?.({ data: JSON.stringify({ type: "barge_in", utterance_id: 21 }) });
    assert.equal(hCloseE.hasUnfinalizedSpeech(), true);
    sockE.onclose?.();
    assert.deepEqual(closeInfoE, { timedOut: false, hadUnfinalizedSpeech: true });
    assert.equal(hCloseE.hasUnfinalizedSpeech(), false);

    // Case F: whenDrained() stays pending until callbacks finish settling across flush_ack,
    // legacy final, drain timeout, and explicit closeImmediate().
    const orderF = [];
    const hDrainF = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal(payload) {
        orderF.push(`final:${payload.text}`);
      },
      onFlushed() {
        orderF.push("flushed");
      },
      onUnavailable() {},
      onClose() {},
    });
    const sockF = lastSocket;
    sockF.onmessage?.({
      data: JSON.stringify({ type: "audio.ready", asr_mode: "local", flush_ack: true }),
    });
    sockF.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: 31 }) });
    assert.equal(hDrainF.close({ graceful: true, drainTimeoutMs: 120 }), true);
    let drainSettledF = false;
    const drainDoneF = hDrainF.whenDrained().then(() => {
      drainSettledF = true;
      orderF.push("drained");
    });
    await Promise.resolve();
    assert.equal(drainSettledF, false);
    sockF.onmessage?.({
      data: JSON.stringify({ type: "transcript.final", text: "不要点击", utterance_id: 31 }),
    });
    await Promise.resolve();
    assert.equal(drainSettledF, false);
    sockF.onmessage?.({ data: JSON.stringify({ type: "audio.flushed" }) });
    await drainDoneF;
    assert.equal(drainSettledF, true);
    assert.deepEqual(orderF, ["final:不要点击", "flushed", "drained"]);

    // Case G: drain timeout invokes onClose BEFORE resolving whenDrained().
    const orderG = [];
    const hDrainG = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal() {},
      onUnavailable() {},
      onClose(info) {
        orderG.push(`close:${info?.timedOut}:${info?.hadUnfinalizedSpeech}`);
      },
    });
    const sockG = lastSocket;
    sockG.onmessage?.({
      data: JSON.stringify({ type: "audio.ready", asr_mode: "local", flush_ack: true }),
    });
    sockG.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: 32 }) });
    assert.equal(hDrainG.close({ graceful: true, drainTimeoutMs: 20 }), true);
    const drainDoneG = hDrainG.whenDrained().then(() => {
      orderG.push("drained");
    });
    await drainDoneG;
    assert.deepEqual(orderG, ["close:true:true", "drained"]);

    // Case H: explicit closeImmediate() resolves whenDrained() without hanging.
    const hDrainH = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal() {},
      onUnavailable() {},
      onClose() {},
    });
    const sockH = lastSocket;
    sockH.onmessage?.({ data: JSON.stringify({ type: "audio.ready", flush_ack: true }) });
    assert.equal(hDrainH.close({ graceful: true, drainTimeoutMs: 500 }), true);
    const drainDoneH = hDrainH.whenDrained();
    hDrainH.closeImmediate();
    await drainDoneH;

    // Case I: throwing onFinal (legacy non-flush_ack) and throwing onUnavailable
    // (transcript.error / audio.error) still close immediately and settle whenDrained() without timeout.
    const hThrowFinal = new AudioStreamHandle(
      "http://127.0.0.1:8000",
      "ws://127.0.0.1:8000/ws/hud-audio",
      {
        onReady() {},
        onSpeechStart() {},
        onPartial() {},
        onFinal() {
          throw new Error("boom in onFinal");
        },
        onUnavailable() {},
        onClose() {},
      },
    );
    const sockThrowFinal = lastSocket;
    sockThrowFinal.onmessage?.({ data: JSON.stringify({ type: "audio.ready" }) });
    sockThrowFinal.onmessage?.({ data: JSON.stringify({ type: "speech_start", utterance_id: "t1" }) });
    assert.equal(hThrowFinal.close({ graceful: true, drainTimeoutMs: 5000 }), true);
    let settledFinal = false;
    const drainFinalPromise = hThrowFinal.whenDrained().then(() => {
      settledFinal = true;
    });
    assert.throws(
      () =>
        sockThrowFinal.onmessage?.({
          data: JSON.stringify({ type: "transcript.final", text: "测试", utterance_id: "t1" }),
        }),
      /boom in onFinal/,
    );
    assert.equal(sockThrowFinal.closed, true);
    await drainFinalPromise;
    assert.equal(settledFinal, true);

    for (const errType of ["transcript.error", "audio.error"]) {
      const hThrowErr = new AudioStreamHandle(
        "http://127.0.0.1:8000",
        "ws://127.0.0.1:8000/ws/hud-audio",
        {
          onReady() {},
          onSpeechStart() {},
          onPartial() {},
          onFinal() {},
          onUnavailable() {
            throw new Error(`boom in ${errType}`);
          },
          onClose() {},
        },
      );
      const sockThrowErr = lastSocket;
      sockThrowErr.onmessage?.({
        data: JSON.stringify({ type: "audio.ready", asr_mode: "local", flush_ack: true }),
      });
      sockThrowErr.onmessage?.({
        data: JSON.stringify({ type: "speech_start", utterance_id: 41 }),
      });
      assert.equal(hThrowErr.close({ graceful: true, drainTimeoutMs: 5000 }), true);
      let settledErr = false;
      const drainErrPromise = hThrowErr.whenDrained().then(() => {
        settledErr = true;
      });
      assert.throws(
        () =>
          sockThrowErr.onmessage?.({
            data: JSON.stringify({ type: errType, detail: "err", utterance_id: 41 }),
          }),
        new RegExp(`boom in ${errType}`),
      );
      assert.equal(sockThrowErr.closed, true);
      await drainErrPromise;
      assert.equal(settledErr, true);
    }
  } finally {
    globalThis.WebSocket = origWs;
    globalThis.window = origWin;
  }
});

test("decideVoiceSettingsChangeAction handles local/off teardown and audio config reconnects cleanly", () => {
  // 1. Mic off -> no-op.
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "off",
      micOn: false,
      micStarting: false,
      drainingReopen: false,
    }),
    "none",
  );

  // 2. Unchanged local channel without audio config change keeps local mic untouched.
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "local",
      audioConfigChanged: false,
      micOn: true,
      micStarting: false,
      drainingReopen: false,
    }),
    "none",
  );

  // 3. Switching to "off" while mic is open tears down gracefully (never abrupt).
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "off",
      micOn: true,
      micStarting: false,
      drainingReopen: false,
    }),
    "teardown_graceful",
  );
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "off",
      micOn: false,
      micStarting: true,
      drainingReopen: false,
    }),
    "teardown_immediate",
  );

  // 4. Active drainingReopen cancels queued reopen when switched off, or reconnects on local config change.
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "off",
      micOn: false,
      micStarting: true,
      drainingReopen: true,
    }),
    "defer_reopen_off",
  );
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "local",
      audioConfigChanged: true,
      micOn: false,
      micStarting: true,
      drainingReopen: true,
    }),
    "defer_reopen_switch",
  );
});

test("Rev 3 P1 A/C: decoupled voice switch cuts old capture immediately and stale post-stop finals never start tasks", async () => {
  // Wiring guard in useHudVoice.ts: no deferred barge-in coupling; immediate graceful teardown/reconnect
  // and origin_run_id stale-final suppression.
  const voiceSrc = fs.readFileSync(new URL("../src/hud/useHudVoice.ts", import.meta.url), "utf8");
  assert.ok(!voiceSrc.includes("pendingVoiceSwitchRef"), "useHudVoice.ts should not defer voice switch across barge-in");
  assert.ok(!voiceSrc.includes("defer_barge_in"), "useHudVoice.ts should not keep defer_barge_in");
  for (const symbol of [
    "activeAudioBindingRef",
    "utteranceOriginRunIdRef",
    "staleFromEndedRun",
    "bargeInActiveRef.current && !bargeInHoldReasonRef.current",
  ]) {
    assert.ok(voiceSrc.includes(symbol), `useHudVoice.ts missing ${symbol}`);
  }

  // P1 C: AudioStreamHandle parses origin_run_id / stale_after_stop and drains cleanly on audio.flushed.
  const origWs = globalThis.WebSocket;
  const origWin = globalThis.window;
  let lastSocket = null;
  class FakeWebSocket {
    static OPEN = 1;
    static CLOSED = 3;
    constructor(url) {
      this.url = url;
      this.readyState = FakeWebSocket.OPEN;
      this.sent = [];
      this.closed = false;
      lastSocket = this;
    }
    send(data) {
      this.sent.push(data);
    }
    close() {
      this.closed = true;
      this.readyState = FakeWebSocket.CLOSED;
    }
  }
  globalThis.WebSocket = FakeWebSocket;
  globalThis.window = {
    setTimeout: globalThis.setTimeout.bind(globalThis),
    clearTimeout: globalThis.clearTimeout.bind(globalThis),
  };

  try {
    const finalsLog = [];
    const flushedLog = [];
    const handle = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart() {},
      onPartial() {},
      onFinal(payload) {
        finalsLog.push(payload);
      },
      onFlushed(info) {
        flushedLog.push(info);
      },
      onUnavailable() {},
      onClose() {},
    });
    const sock = lastSocket;
    sock.onmessage?.({ data: JSON.stringify({ type: "audio.ready", flush_ack: true }) });

    // Utterance arrives with origin_run_id & stale_after_stop fields parsed cleanly.
    sock.onmessage?.({ data: JSON.stringify({ type: "barge_in", utterance_id: 1 }) });
    assert.equal(handle.hasUnfinalizedSpeech(), true);
    sock.onmessage?.({
      data: JSON.stringify({
        type: "transcript.final",
        utterance_id: 1,
        text: "",
        suppressed: true,
        origin_run_id: 7,
        stale_after_stop: true,
      }),
    });
    assert.equal(handle.hasUnfinalizedSpeech(), false);
    assert.equal(finalsLog.length, 1);
    assert.equal(finalsLog[0].originRunId, 7);
    assert.equal(finalsLog[0].staleAfterStop, true);

    // Graceful close + audio.flushed reports hadUnfinalizedSpeech === false.
    assert.equal(handle.close({ graceful: true, drainTimeoutMs: 500 }), true);
    const drainDone = handle.whenDrained();
    sock.onmessage?.({ data: JSON.stringify({ type: "audio.flushed" }) });
    await drainDone;
    assert.deepEqual(flushedLog, [{ hadUnfinalizedSpeech: false }]);
  } finally {
    globalThis.WebSocket = origWs;
    globalThis.window = origWin;
  }

  // P1 C: decideVoiceFinalRoute blocks stale post-stop utterances while allowing fresh idle speech.
  assert.equal(
    decideVoiceFinalRoute({
      text: "请打开黄色文件夹",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      staleAfterStop: true,
      originRunId: 1,
      currentRunId: 2,
    }),
    "ignore",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "请打开黄色文件夹",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      originRunId: 1,
      currentRunId: 2,
    }),
    "ignore",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "请打开黄色文件夹",
      statusActive: true,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      originRunId: 1,
      currentRunId: 2,
    }),
    "ignore",
  );
  // Same active run steers normally.
  assert.equal(
    decideVoiceFinalRoute({
      text: "请打开黄色文件夹",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      originRunId: 1,
      currentRunId: 1,
    }),
    "steer",
  );
  // Fresh utterance spoken while idle (no originRunId) starts a new task normally.
  assert.equal(
    decideVoiceFinalRoute({
      text: "请显示红色文档",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      currentRunId: 2,
    }),
    "start",
  );
  // Emergency stop STILL wins even if staleAfterStop is set.
  assert.equal(
    decideVoiceFinalRoute({
      text: "停止",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: true,
      staleAfterStop: true,
      originRunId: 1,
      currentRunId: 2,
    }),
    "stop",
  );
});

test("Rev 5: trace viewer renders atomic action DSL, useHudVoice preserves multi-chunk suppressed utterances, and MYSKY_ALLOW_SCREEN_CAPTURE toggles contentProtection", () => {
  // 1. Atomic action DSL rendering prefers verbatim `atomicAction` and falls back to Skydive-17 DSL.
  assert.equal(
    formatStepAtomicOutput({
      step: 1,
      atomicAction: "move 540,103\nclick",
      action: { action: "click", x: 540, y: 103 },
    }),
    "move 540,103\nclick",
  );
  assert.equal(formatActionAsAtomicDsl({ action: "click", x: 540, y: 103 }), "move 540,103\nclick");
  assert.equal(
    formatActionAsAtomicDsl({ action: "right_click", x: 540, y: 103 }),
    "move 540,103\nclick right",
  );
  assert.equal(formatActionAsAtomicDsl({ action: "type_text", text: "具身智能" }), "text 具身智能");
  assert.equal(formatActionAsAtomicDsl({ action: "type_text", text_len: 4 }), "text <4 chars>");
  assert.equal(formatActionAsAtomicDsl({ action: "hotkey", keys: ["enter"] }), "press enter");
  assert.equal(formatActionAsAtomicDsl({ action: "scroll", delta_y: -3 }), "scroll -3");
  assert.equal(formatActionAsAtomicDsl({ action: "scroll", delta_y: -3, delta_x: 2 }), "scroll -3,2");
  assert.equal(formatActionAsAtomicDsl({ action: "wait", duration_ms: 500 }), "sleep 500");
  assert.equal(formatActionAsAtomicDsl({ action: "done", reason: "skydive_stop" }), "stop");
  assert.equal(
    formatActionAsAtomicDsl({ action: "ask", x: 400, y: 300, reason: "confirm delete" }),
    "confirm 3000 400,300 : confirm delete",
  );

  const logText = formatRunsAsAtomicLog([
    {
      runId: 1,
      goal: "搜索具身智能",
      state: "done",
      endReason: "skydive_stop",
      steps: [
        { step: 1, model: "AURA_2", modelLatencyMs: 311, atomicAction: "move 540,103\nclick", status: "ok" },
        { step: 2, model: "AURA_2", modelLatencyMs: 290, action: { action: "done" }, status: "ok" },
      ],
    },
  ]);
  assert.match(logText, /move 540,103\nclick/);
  assert.match(logText, /\nstop\b/);
  assert.doesNotMatch(logText, /"action":/);

  // 2. TraceApp.tsx no longer renders JSON.stringify for normal actions or "复制 JSON".
  const traceSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/trace/TraceApp.tsx"),
    "utf8",
  );
  assert.match(traceSrc, /formatStepAtomicOutput/);
  assert.match(traceSrc, /复制日志/);
  assert.doesNotMatch(traceSrc, /复制 JSON/);
  assert.doesNotMatch(traceSrc, /JSON\.stringify\(rawAction/);

  // 3. Multi-chunk reassembly keeps lastIndex intact across suppressed truncated chunks.
  const m0 = mergeUtteranceChunk(null, { utteranceId: "u1", chunkIndex: 0, text: "" });
  assert.equal(m0.ok, true);
  assert.deepEqual(m0.parts, []);
  assert.equal(m0.lastIndex ?? m0.chunkIdx, 0);
  const m1 = mergeUtteranceChunk(
    { key: m0.uttKey, parts: m0.parts, lastIndex: m0.chunkIdx },
    { utteranceId: "u1", chunkIndex: 1, text: "先不要点击" },
  );
  assert.equal(m1.ok, true);
  assert.equal(m1.joined, "先不要点击");
  const m2 = mergeUtteranceChunk(
    { key: m1.uttKey, parts: m1.parts, lastIndex: m1.chunkIdx },
    { utteranceId: "u1", chunkIndex: 2, text: "" },
  );
  assert.equal(m2.ok, true);
  assert.equal(m2.joined, "先不要点击");

  const hookSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/useHudVoice.ts"),
    "utf8",
  );
  assert.match(hookSrc, /isTruncatedSuppressed\s*=\s*Boolean\(\s*payload\.suppressed\s*&&\s*payload\.chunkTruncated/);
  assert.match(hookSrc, /pendingUtteranceRef\.current\.parts\.length\s*>\s*0/);
  assert.match(hookSrc, /suppressed:\s*Boolean\(payload\.suppressed\s*&&\s*!finalText\)/);

  // 4. Opt-in screen capture toggle defaults to contentProtection=true and allows demo capture when set.
  const mainSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../electron/main.cjs"),
    "utf8",
  );
  assert.match(mainSrc, /MYSKY_ALLOW_SCREEN_CAPTURE/);
  assert.match(mainSrc, /win\.setContentProtection\(!ALLOW_SCREEN_CAPTURE\)/);

  // 5. Rev 6: collapsed error alert sizes non-macOS windows cleanly, never leaks voice sheet,
  //    scopes suppressed pending-utterance cleanup, and keeps compact drainingReopen label in sync.
  assert.deepEqual(
    computeHudLayout({
      isOpen: false,
      isCollapsedActive: true,
      hasCollapsedAlert: true,
      measuredHeight: 110,
    }),
    { expanded: false, width: 392, height: 122 },
  );
  assert.deepEqual(
    computeHudLayout({
      isOpen: false,
      isCollapsedActive: false,
      hasCollapsedAlert: true,
      measuredHeight: 60,
    }),
    { expanded: false, width: 392, height: 96 },
  );
  const sheetsSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/HudSheets.tsx"),
    "utf8",
  );
  assert.match(sheetsSrc, /\{isOpen\s*&&\s*!confirmReq\s*&&\s*!dispatchError\s*&&\s*voiceActive\s*&&/);
  assert.match(sheetsSrc, /\{isOpen\s*&&\s*confirmReq\s*&&/);
  assert.match(sheetsSrc, /\{isOpen\s*&&\s*!confirmReq\s*&&\s*dispatchError\s*&&/);

  const hudAppSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/HudApp.tsx"),
    "utf8",
  );
  assert.match(hudAppSrc, /hasCollapsedAlert\s*=\s*Boolean\(/);
  assert.match(hudAppSrc, /if\s*\(isOpen\s*\|\|\s*hasCollapsedAlert\)\s*\{\s*syncLayout\(\);/);

  assert.match(
    hookSrc,
    /if\s*\(!payload\.utteranceId\s*\|\|\s*pendingUtteranceRef\.current\?\.key\s*===\s*uttKey\)\s*\{\s*clearPendingUtterance\(\);/,
  );

  const pillSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/HudPill.tsx"),
    "utf8",
  );
  assert.match(pillSrc, /aria-label=\{drainingReopen\s*\?\s*"取消重开"/);
});

test("macOS releaseHudFocus tracks appActive when Electron is frontmost without a focused window", async () => {
  const { handlers, windows, hudWin, appOps, appEvents, getLastMenuItems, makeIpcEvent } =
    await bootMainShell();

  const ev = makeIpcEvent(hudWin);

  // 1) Opening Preferences steals macOS app focus; closing/hiding it leaves zero focused windows,
  //    yet Electron stays frontmost until releaseHudFocus calls app.hide().
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  getLastMenuItems().find((it) => it.label === "偏好设置…").click();
  const settingsWin = windows[1];
  settingsWin._winEvents["ready-to-show"]?.();
  settingsWin._winEvents["close"]?.({ preventDefault() {} });
  assert.equal(settingsWin.isVisible(), false);

  appOps.length = 0;
  handlers["hud:release-focus"](ev, { yieldToExternal: true, epoch: 1 });
  assert.deepEqual(JSON.parse(JSON.stringify(appOps)), [["app.hide"]]);

  // 2) Immediately releasing again does not double-hide once appActive was cleared.
  appOps.length = 0;
  handlers["hud:release-focus"](ev, { yieldToExternal: true, epoch: 2 });
  assert.deepEqual(JSON.parse(JSON.stringify(appOps)), []);

  // 3) OS activation without any focused BrowserWindow still yields on releaseHudFocus.
  appEvents["did-become-active"]?.();
  appOps.length = 0;
  handlers["hud:release-focus"](ev, { yieldToExternal: true, epoch: 3 });
  assert.deepEqual(JSON.parse(JSON.stringify(appOps)), [["app.hide"]]);

  // 4) When the user switches to an external app (did-resign-active), stale focus flags clear
  //    so subsequent voice starts do not redundantly call app.hide().
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  getLastMenuItems().find((it) => it.label === "偏好设置…").click();
  appEvents["did-resign-active"]?.();
  appOps.length = 0;
  handlers["hud:release-focus"](ev, { yieldToExternal: true, epoch: 4 });
  assert.deepEqual(JSON.parse(JSON.stringify(appOps)), []);
});

test("macOS MYSKY_ALLOW_SCREEN_CAPTURE=1 syncs exact overlay window_ids and clears on quit", async () => {
  const postedExclusions = [];
  const { handlers, windows, hudWin, appEvents, getLastMenuItems, makeIpcEvent } =
    await bootMainShell({
      pid: 24680,
      env: {
        MYSKY_ALLOW_SCREEN_CAPTURE: "1",
        MYSKY_ELECTRON_DATA: "/tmp/mysky-capture-excl-data",
      },
      displays: [
        {
          workArea: { x: 0, y: 0, width: 1440, height: 900 },
          bounds: { x: 0, y: 0, width: 1440, height: 900 },
        },
      ],
      httpRequest(opts, cb) {
        return {
          on() {},
          destroy() {},
          end(body) {
            if (opts.path === "/api/capture-exclusions") {
              assert.equal(opts.headers["x-mysky-ui-token"], "tok");
              postedExclusions.push(JSON.parse(String(body || "{}")));
            }
            cb?.({ statusCode: 200, resume() {} });
          },
        };
      },
    });
  await new Promise((r) => setTimeout(r, 0));

  assert.equal(hudWin.contentProtection, false);
  assert.deepEqual(JSON.parse(JSON.stringify(postedExclusions.at(-1))), {
    window_ids: [4100],
    owner_pid: 24680,
  });

  // Opening Trace and Overlay appends their exact window_ids; Preferences window is NOT excluded.
  const ev = makeIpcEvent(hudWin);
  handlers["hud:open-trace"](ev);
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(windows[1].contentProtection, false);
  assert.deepEqual(JSON.parse(JSON.stringify(postedExclusions.at(-1))), {
    window_ids: [4100, 4101],
    owner_pid: 24680,
  });

  handlers["hud:overlay-event"](ev, { type: "pointer.show", x: 0.5, y: 0.5 });
  await new Promise((r) => setTimeout(r, 0));
  assert.equal(windows[2].contentProtection, false);
  assert.deepEqual(JSON.parse(JSON.stringify(postedExclusions.at(-1))), {
    window_ids: [4100, 4101, 4102],
    owner_pid: 24680,
  });

  handlers["hud:show-menu"](ev, { recording: false, active: false });
  getLastMenuItems().find((it) => it.label === "偏好设置…").click();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(JSON.parse(JSON.stringify(postedExclusions.at(-1))), {
    window_ids: [4100, 4101, 4102],
    owner_pid: 24680,
  });

  // Quitting clears capture exclusions on an attached external daemon.
  appEvents["before-quit"]?.();
  await new Promise((r) => setTimeout(r, 0));
  assert.deepEqual(JSON.parse(JSON.stringify(postedExclusions.at(-1))), {
    window_ids: [],
    owner_pid: null,
  });
});

test("stop-preview guard blocks drifted standalone stop finals while preserving real steering", () => {
  // 1. Standalone "停一下。" drifting on trailing silence to "留一下。" -> conflict!
  let preview = updateUtteranceStopPreview(undefined, "停一下。", isEmergencyStopUtterance);
  assert.deepEqual(preview, { stopTextLen: 3, sawNonStopContinuation: false });
  assert.equal(isConflictingStopPreviewFinal(preview, "留一下。", isEmergencyStopUtterance), true);
  // Idle must NOT start a task; active must NOT steer or auto-resume.
  assert.equal(
    decideVoiceFinalRoute({
      text: "留一下。",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      stopPreviewConflict: true,
    }),
    "ignore",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "留一下。",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      stopPreviewConflict: true,
    }),
    "ignore",
  );

  // 2. Active standalone "停下。" x2 -> "请下。" and "请停一下。" -> "请调一下。" -> conflict!
  let p2 = updateUtteranceStopPreview(undefined, "停下。", isEmergencyStopUtterance);
  p2 = updateUtteranceStopPreview(p2, "停下。", isEmergencyStopUtterance);
  assert.equal(isConflictingStopPreviewFinal(p2, "请下。", isEmergencyStopUtterance), true);

  let p3 = updateUtteranceStopPreview(undefined, "请停一下。", isEmergencyStopUtterance);
  p3 = updateUtteranceStopPreview(p3, "请调一下。", isEmergencyStopUtterance); // same-len jitter
  assert.equal(p3?.sawNonStopContinuation, false);
  assert.equal(isConflictingStopPreviewFinal(p3, "请调一下。", isEmergencyStopUtterance), true);
  assert.equal(isConflictingStopPreviewFinal(p3, "", isEmergencyStopUtterance), true);

  // 3. Accurate standalone final ("停一下。") is NOT a conflict (routed straight to stop).
  assert.equal(isConflictingStopPreviewFinal(preview, "停一下。", isEmergencyStopUtterance), false);

  // 4. Real mid-task steering ("停一下。" -> "停一下，别往。" -> full sentence) marks continuation.
  let pSteer = updateUtteranceStopPreview(undefined, "停一下。", isEmergencyStopUtterance);
  pSteer = updateUtteranceStopPreview(pSteer, "停一下，别往。", isEmergencyStopUtterance);
  assert.equal(pSteer?.sawNonStopContinuation, true);
  assert.equal(
    isConflictingStopPreviewFinal(
      pSteer,
      "停一下，别往下滚了，点击打开第一个视频。",
      isEmergencyStopUtterance,
    ),
    false,
  );
  // Even if the opener word in a long final had typos, continuation evidence preserves steering.
  assert.equal(
    isConflictingStopPreviewFinal(
      pSteer,
      "留一下，别往下滚了，点击打开第一个视频。",
      isEmergencyStopUtterance,
    ),
    false,
  );

  // 5. Fast steering with zero intermediate partials still passes via stop+clause or length growth.
  const pFast = updateUtteranceStopPreview(undefined, "停下。", isEmergencyStopUtterance);
  assert.equal(isConflictingStopPreviewFinal(pFast, "停下，点左边", isEmergencyStopUtterance), false);
  assert.equal(
    isConflictingStopPreviewFinal(preview, "停一下，打开设置", isEmergencyStopUtterance),
    false,
  );

  // 6. Voiced-activity gate blocks trailing-silence pinyin drift even when char length expands:
  //    - just12: "停下。" (512ms voiced) + 256ms silence -> final "平ing夏。" (512ms voiced, 5 chars)
  //    - stay1:  "停住。" (480ms voiced) + 448ms silence -> partial "平ingzhu。" (480ms) -> final "Tingzhu." (480ms)
  let pJust12 = updateUtteranceStopPreview(undefined, "停下。", isEmergencyStopUtterance, {
    voicedMs: 512,
  });
  pJust12 = updateUtteranceStopPreview(pJust12, "停下。", isEmergencyStopUtterance, {
    voicedMs: 512,
  });
  assert.equal(
    isConflictingStopPreviewFinal(pJust12, "平ing夏。", isEmergencyStopUtterance, {
      voicedMs: 512,
    }),
    true,
  );

  let pStay1 = updateUtteranceStopPreview(undefined, "停住。", isEmergencyStopUtterance, {
    voicedMs: 480,
  });
  pStay1 = updateUtteranceStopPreview(pStay1, "平ingzhu。", isEmergencyStopUtterance, {
    voicedMs: 480,
  });
  assert.equal(pStay1?.sawNonStopContinuation, false);
  assert.equal(
    isConflictingStopPreviewFinal(pStay1, "Tingzhu.", isEmergencyStopUtterance, {
      voicedMs: 480,
    }),
    true,
  );

  // Real continued speech adds voiced_ms >= 160ms and passes both partial and final gates.
  let pRealSteer = updateUtteranceStopPreview(undefined, "停一下。", isEmergencyStopUtterance, {
    voicedMs: 320,
  });
  pRealSteer = updateUtteranceStopPreview(pRealSteer, "停一下，别往。", isEmergencyStopUtterance, {
    voicedMs: 768,
  });
  assert.equal(pRealSteer?.sawNonStopContinuation, true);
  assert.equal(
    isConflictingStopPreviewFinal(
      pRealSteer,
      "停一下，别往下滚了，点击打开第一个视频。",
      isEmergencyStopUtterance,
      { voicedMs: 2240 },
    ),
    false,
  );
  const pFastVoiced = updateUtteranceStopPreview(undefined, "停下。", isEmergencyStopUtterance, {
    voicedMs: 320,
  });
  assert.equal(
    isConflictingStopPreviewFinal(pFastVoiced, "停下，点左边", isEmergencyStopUtterance, {
      voicedMs: 704,
    }),
    false,
  );

  // 7. Verify `useHudVoice.ts` tracks per-utterance stop preview with voicedMs and guards both idle and active.
  const hookSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/useHudVoice.ts"),
    "utf8",
  );
  assert.match(hookSrc, /utteranceStopPreviewRef/);
  assert.match(hookSrc, /updateUtteranceStopPreview\(/);
  assert.match(hookSrc, /isConflictingStopPreviewFinal\(/);
  assert.match(hookSrc, /holdOnStopPreviewConflict\(/);
  assert.match(hookSrc, /voicedMs:\s*payload\.voicedMs/);

  // 8. Verify `main.cjs` strips stale `MYSKY_CAPTURE_EXCLUDE_PID` when screen capture is disabled.
  const mainSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../electron/main.cjs"),
    "utf8",
  );
  assert.match(mainSrc, /delete childEnv\.MYSKY_CAPTURE_EXCLUDE_PID/);
});

test("shouldDispatchPartialSteer enforces pure length/delta and safety guards without intent keywords", () => {
  assert.equal(MIN_PARTIAL_STEER_CHARS, 4);
  assert.equal(MIN_PARTIAL_STEER_DELTA_CHARS, 2);

  // Disabled / guarded states always suppress.
  const base = {
    text: "帮我打开设置页面",
    actWhileSpeaking: true,
    voiceAutoSend: true,
    isStopPreview: false,
    isNoise: false,
    audioIncomplete: false,
  };
  assert.equal(shouldDispatchPartialSteer(base), true);
  assert.equal(shouldDispatchPartialSteer({ ...base, actWhileSpeaking: false }), false);
  assert.equal(shouldDispatchPartialSteer({ ...base, voiceAutoSend: false }), false);
  assert.equal(shouldDispatchPartialSteer({ ...base, isStopPreview: true }), false);
  assert.equal(shouldDispatchPartialSteer({ ...base, isNoise: true }), false);
  assert.equal(shouldDispatchPartialSteer({ ...base, audioIncomplete: true }), false);

  // Short fragments (< 4 non-punctuation chars) are suppressed; >= 4 pass.
  assert.equal(shouldDispatchPartialSteer({ ...base, text: "打开设" }), false);
  assert.equal(shouldDispatchPartialSteer({ ...base, text: "打开，设。" }), false);
  assert.equal(shouldDispatchPartialSteer({ ...base, text: "打开设置" }), true);

  // Punctuation-only jitter or 1-char ASR growth/edit is throttled; >= 2 char delta passes.
  assert.equal(
    shouldDispatchPartialSteer({ ...base, text: "打开设置。", prevDispatchedText: "打开设置" }),
    false,
  );
  assert.equal(
    shouldDispatchPartialSteer({ ...base, text: "打开设置页", prevDispatchedText: "打开设置" }),
    false,
  );
  assert.equal(
    shouldDispatchPartialSteer({ ...base, text: "打开设置页面", prevDispatchedText: "打开设置" }),
    true,
  );
  // 1-char mid-text ASR jitter suppressed; 2-char revision passes.
  assert.equal(
    shouldDispatchPartialSteer({ ...base, text: "打开舍置页面", prevDispatchedText: "打开设置页面" }),
    false,
  );
  assert.equal(
    shouldDispatchPartialSteer({ ...base, text: "打开网络页面", prevDispatchedText: "打开设置页面" }),
    true,
  );

  // P1-A: mismatched stop_epoch suppresses stale partial; matching epoch passes.
  assert.equal(
    shouldDispatchPartialSteer({ ...base, utteranceStopEpoch: 0, currentStopEpoch: 1 }),
    false,
  );
  assert.equal(
    shouldDispatchPartialSteer({ ...base, utteranceStopEpoch: 1, currentStopEpoch: 1 }),
    true,
  );

  // P1-D: active non-barge-in task rejects partial steer; barge-in or idle-streaming allows.
  assert.equal(
    shouldDispatchPartialSteer({ ...base, statusActive: true, bargeInActive: false }),
    false,
  );
  assert.equal(
    shouldDispatchPartialSteer({ ...base, statusActive: true, bargeInActive: true }),
    true,
  );
  assert.equal(
    shouldDispatchPartialSteer({
      ...base,
      statusActive: true,
      bargeInActive: false,
      isIdleStreamingRun: true,
    }),
    true,
  );
});

test("isUnpromotedStreamingInitStatus distinguishes empty speculative runs from real tasks", () => {
  assert.equal(
    isUnpromotedStreamingInitStatus({
      active: true,
      barge_in: true,
      goal: "",
      streaming_init: true,
    }),
    true,
  );
  assert.equal(
    isUnpromotedStreamingInitStatus({ active: true, barge_in: true, goal: "" }),
    true,
  );
  assert.equal(
    isUnpromotedStreamingInitStatus({ active: false, barge_in: false, goal: "" }, true),
    true,
  );
  assert.equal(
    isUnpromotedStreamingInitStatus(
      { active: true, barge_in: true, goal: "打开设置", streaming_init: false },
      true,
    ),
    false,
  );
  assert.equal(
    isUnpromotedStreamingInitStatus({ active: true, barge_in: true, goal: "原任务" }),
    false,
  );
  assert.equal(isUnpromotedStreamingInitStatus(null, false), false);
});

test("MySkyHudClient.partialSteer sends exact task.partial_steer wire payload", () => {
  const sent = [];
  const origWs = globalThis.WebSocket;
  const origWin = globalThis.window;

  class FakeWebSocket {
    static OPEN = 1;
    static CLOSED = 3;
    constructor(url, protocols) {
      this.url = url;
      this.protocols = protocols;
      this.readyState = FakeWebSocket.OPEN;
    }
    send(raw) {
      sent.push(JSON.parse(raw));
    }
    close() {
      this.readyState = FakeWebSocket.CLOSED;
    }
  }

  globalThis.WebSocket = FakeWebSocket;
  globalThis.window = {
    setTimeout,
    clearTimeout,
    setInterval: () => 0,
    clearInterval: () => {},
  };

  try {
    const client = new MySkyHudClient(
      "http://127.0.0.1:8000",
      "ws://127.0.0.1:8000/ws/hud",
      {
        onConnectionChange() {},
        onSnapshot() {},
        onStatus() {},
        onSettings() {},
        onConfirmRequest() {},
        onConfirmResolved() {},
        onNotice() {},
      },
      "",
    );
    assert.equal(client.partialSteer("点击搜索框", "utt-1"), false);
    client.connect();
    assert.equal(client.partialSteer("   ", "utt-1"), false);
    assert.equal(client.partialSteer("  点击搜索框  ", "utt-1"), true);
    assert.equal(client.partialSteer("点击确认"), true);
    assert.equal(client.partialSteer("带代次点击", "utt-2", 3), true);
    assert.equal(client.partialSteer("非法代次忽略", "utt-3", -1), true);
    assert.equal(client.partialSteer("带音频会话点击", "1", 2, "as-deadbeef"), true);
    assert.deepEqual(sent, [
      { type: "task.partial_steer", text: "点击搜索框", utterance_id: "utt-1" },
      { type: "task.partial_steer", text: "点击确认" },
      { type: "task.partial_steer", text: "带代次点击", utterance_id: "utt-2", stop_epoch: 3 },
      { type: "task.partial_steer", text: "非法代次忽略", utterance_id: "utt-3" },
      {
        type: "task.partial_steer",
        text: "带音频会话点击",
        utterance_id: "1",
        stop_epoch: 2,
        audio_session_id: "as-deadbeef",
      },
    ]);
    client.disconnect();

    // AudioStreamHandle tracks per-connection audio_session_id from `audio.ready`.
    let latestWs = null;
    globalThis.WebSocket = class CapturingAudioWs extends FakeWebSocket {
      constructor(url, protocols) {
        super(url, protocols);
        latestWs = this;
      }
    };
    let readyCount = 0;
    const stream = new AudioStreamHandle(
      "http://127.0.0.1:8000",
      "ws://127.0.0.1:8000/ws/hud-audio",
      {
        onReady() {
          readyCount += 1;
        },
        onSpeechStart() {},
        onPartial() {},
        onFinal() {},
        onUnavailable() {},
        onClose() {},
      },
      "",
    );
    const initialSid = stream.getSessionId();
    assert.ok(initialSid.startsWith("hud-as-"));
    latestWs.onmessage({
      data: JSON.stringify({
        type: "audio.ready",
        sample_rate: 16000,
        asr_mode: "local",
        audio_session_id: "as-1234abcd",
      }),
    });
    assert.equal(readyCount, 1);
    assert.equal(stream.getSessionId(), "as-1234abcd");
    stream.closeImmediate();
  } finally {
    globalThis.WebSocket = origWs;
    globalThis.window = origWin;
  }
});

test("Settings helpers persist, patch, and rebase act_while_speaking cleanly", () => {
  const saved = {
    work_mode: "continuous",
    voice_channel: "local",
    voice_auto_send: true,
    act_while_speaking: true,
    voice_tts: false,
    safety_mode: "supervised",
    takeover_guard: false,
    use_ax_tree: false,
    record_session: false,
    gateway_url: "ws://127.0.0.1:8000/ws/session",
    gateway_auth_configured: false,
    max_fps: 3,
    max_steps: 25,
    protected_titles: ["1password"],
    revision: 4,
  };

  // Missing `act_while_speaking` defaults to `true`.
  const legacySaved = { ...saved };
  delete legacySaved.act_while_speaking;
  assert.equal(toDraft(legacySaved).act_while_speaking, true);

  const draft = { ...toDraft(saved), act_while_speaking: false };
  const dirty = new Set(["act_while_speaking"]);
  const patch = buildSparsePatch(draft, saved, dirty);
  assert.deepEqual(patch, { expected_revision: 4, act_while_speaking: false });

  // Rebase preserves dirty `act_while_speaking` when remote updates an unrelated field.
  const remoteUpdated = { ...saved, max_steps: 40, revision: 5 };
  const rebased = rebaseDraftOnRemote(draft, toDraft(saved), dirty, remoteUpdated);
  assert.equal(rebased.nextDraft.act_while_speaking, false);
  assert.equal(rebased.nextDraft.max_steps, "40");
  assert.equal(rebased.nextDirty.has("act_while_speaking"), true);
  assert.equal(rebased.otherConflict, false);
});

test("Speculative act-while-speaking badges render in overlay, trace atomic log, notice, and UI sources", () => {
  // Overlay label and speculative flag.
  const overlayAct = extractOverlayActionFromTrace({
    kind: "step.proposal",
    step: 1,
    speculative: true,
    action: { action: "click", x: 500, y: 500 },
  });
  assert.ok(overlayAct);
  assert.equal(overlayAct.speculative, true);
  assert.equal(overlayAct.label, "边说边动 · 点击");

  // Trace atomic log meta includes `边说边动`.
  const logText = formatRunsAsAtomicLog([
    {
      runId: 1,
      goal: "点设置",
      state: "done",
      steps: [
        {
          step: 1,
          speculative: true,
          model: "test-model",
          modelLatencyMs: 180,
          status: "ok",
          atomicAction: "move 500,500\nclick",
        },
      ],
    },
  ]);
  assert.match(logText, /\[Step 1 · 边说边动 · test-model · 180ms · ok\]/);

  // Humanized notice preserves `边说边动 · ` prefix while localizing action text.
  assert.equal(
    humanizeNoticeText("边说边动 · click (500, 500) — CONFIRM"),
    "边说边动 · 点击「CONFIRM」(500, 500)",
  );

  // Source wiring checks for useHudVoice, HudApp, SettingsApp, and TraceApp.
  const hookSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/useHudVoice.ts"),
    "utf8",
  );
  assert.match(hookSrc, /shouldDispatchPartialSteer\(/);
  assert.match(hookSrc, /clientRef\.current\?\.partialSteer\(/);
  assert.match(hookSrc, /partialSteerStartedIdleRunRef/);
  assert.match(hookSrc, /utteranceStopEpochRef/);
  assert.match(hookSrc, /isUnpromotedStreamingInit\(/);
  assert.match(hookSrc, /discardUnpromotedStreamingInit\(/);
  assert.match(hookSrc, /activeAnonPartialUidRef/);
  assert.match(hookSrc, /stopEpochIncreased/);
  assert.match(hookSrc, /getSessionId\(\)/);
  assert.match(hookSrc, /poisonedUnidentifiedRef\.current = false;/);

  const hudAppSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/HudApp.tsx"),
    "utf8",
  );
  assert.match(hudAppSrc, /statusStopEpoch/);

  const settingsSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/settings/SettingsApp.tsx"),
    "utf8",
  );
  assert.match(settingsSrc, /title="边说边干"/);
  assert.match(settingsSrc, /badge="★ 推荐"/);
  assert.match(settingsSrc, /act_while_speaking/);

  // Stale optimistic idle-partial bargeInActive clears when a new non-barge-in run starts.
  assert.equal(
    shouldClearLocalBargeInOnStatus({
      bargeInActive: true,
      prevStatusActive: false,
      statusActive: true,
      prevBackendBargeIn: false,
      backendBargeIn: false,
      bargeInRunId: null,
      currentRunId: 9,
    }),
    true,
  );
  assert.equal(
    shouldClearLocalBargeInOnStatus({
      bargeInActive: true,
      prevStatusActive: false,
      statusActive: true,
      prevBackendBargeIn: false,
      backendBargeIn: true,
      bargeInRunId: null,
      currentRunId: 9,
    }),
    false,
  );

  const traceSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/trace/TraceApp.tsx"),
    "utf8",
  );
  assert.match(traceSrc, /ev\.kind === "run\.goal"/);
  assert.match(traceSrc, /ev\.reason === "discarded"/);
  assert.match(traceSrc, /ev\.reason === "streaming_utterance_discarded"/);
  assert.match(traceSrc, /run\.steps\.length === 0/);
});

test("two-tier sensitive-window protection settings draft, sparse patch, conflict guard, and UI wiring", () => {
  const baseSettings = {
    work_mode: "continuous",
    voice_channel: "local",
    voice_auto_send: true,
    act_while_speaking: true,
    voice_tts: false,
    safety_mode: "supervised",
    protect_sensitive_windows: true,
    protect_system_settings: true,
    takeover_guard: false,
    use_ax_tree: false,
    record_session: false,
    gateway_url: "ws://127.0.0.1:8000/ws/session",
    has_auth_token: false,
    max_fps: 4,
    max_steps: 20,
    protected_titles: ["1password", "system settings"],
    revision: 5,
  };

  // 1. toDraft preserves both protection toggles and defaults gracefully to true on legacy snapshots.
  const draft = toDraft(baseSettings);
  assert.equal(draft.protect_sensitive_windows, true);
  assert.equal(draft.protect_system_settings, true);

  const legacySnapshot = { ...baseSettings };
  delete legacySnapshot.protect_sensitive_windows;
  delete legacySnapshot.protect_system_settings;
  const legacyDraft = toDraft(legacySnapshot);
  assert.equal(legacyDraft.protect_sensitive_windows, true);
  assert.equal(legacyDraft.protect_system_settings, true);

  // 2. buildSparsePatch emits ONLY dirty protection toggles.
  const patchSysOnly = buildSparsePatch(
    { ...draft, protect_system_settings: false },
    baseSettings,
    new Set(["protect_system_settings"]),
  );
  assert.deepEqual(patchSysOnly, {
    expected_revision: 5,
    protect_system_settings: false,
  });

  const patchMasterOnly = buildSparsePatch(
    { ...draft, protect_sensitive_windows: false },
    baseSettings,
    new Set(["protect_sensitive_windows"]),
  );
  assert.deepEqual(patchMasterOnly, {
    expected_revision: 5,
    protect_sensitive_windows: false,
  });

  // 3. SAFETY_KEYS protects both toggles against silent stale-draft reversion during remote rebase.
  assert.equal(SAFETY_KEYS.has("protect_sensitive_windows"), true);
  assert.equal(SAFETY_KEYS.has("protect_system_settings"), true);

  const rebased = rebaseDraftOnRemote(
    { ...draft, protect_system_settings: false },
    draft,
    new Set(["protect_system_settings"]),
    { ...baseSettings, protect_system_settings: false, revision: 6 },
  );
  assert.equal(rebased.safetyConflict, true);
  assert.equal(rebased.nextDirty.has("protect_system_settings"), false);

  const rebasedMaster = rebaseDraftOnRemote(
    { ...draft, protect_sensitive_windows: false, max_steps: "30" },
    draft,
    new Set(["protect_sensitive_windows", "max_steps"]),
    { ...baseSettings, protect_sensitive_windows: false, revision: 7 },
  );
  assert.equal(rebasedMaster.safetyConflict, true);
  assert.equal(rebasedMaster.nextDirty.has("protect_sensitive_windows"), false);
  assert.equal(rebasedMaster.nextDirty.has("max_steps"), true);
  assert.equal(rebasedMaster.nextDraft.max_steps, "30");

  // 4. SettingsApp.tsx and styles.css wire both toggles, amber warning, sub-switch disable,
  //    and dimmed/annotated protected_titles field when master toggle is OFF.
  const settingsTsx = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/settings/SettingsApp.tsx"),
    "utf8",
  );
  const settingsCss = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/settings/styles.css"),
    "utf8",
  );
  assert.ok(settingsTsx.includes('title="敏感窗口强制保护"'));
  assert.ok(settingsTsx.includes('title="保护「系统设置」窗口"'));
  assert.ok(settingsTsx.includes("draft.protect_sensitive_windows"));
  assert.ok(settingsTsx.includes("draft.protect_system_settings"));
  assert.ok(settingsTsx.includes("disabled={!draft.protect_sensitive_windows}"));
  assert.ok(settingsTsx.includes('className="pref-row pref-alert conditional" role="alert"'));
  assert.ok(settingsTsx.includes("已关闭全部敏感窗口保护"));
  assert.ok(settingsTsx.includes("is-dimmed"));
  assert.ok(settingsTsx.includes("field-warn"));
  assert.ok(settingsCss.includes(".pref-row.is-disabled"));
  assert.ok(settingsCss.includes(".pref-row.pref-alert"));
  assert.ok(settingsCss.includes(".field.is-dimmed"));

  // 5. P2 regression: stale older-revision GET snapshots arriving after PUT 200 are ignored.
  assert.equal(shouldApplyRemoteSnapshot(5, 5), true);
  assert.equal(shouldApplyRemoteSnapshot(6, 5), true);
  assert.equal(shouldApplyRemoteSnapshot(4, 5), false);
  assert.equal(shouldApplyRemoteSnapshot(1, 0), true);
  assert.equal(shouldApplyRemoteSnapshot(Number.NaN, 5), false);

  // Verify SettingsApp.tsx invalidates in-flight focus GETs on save(), rejects older revisions,
  // and confirms genuine external disk-reset revision rollbacks via a second no-store GET.
  assert.ok(settingsTsx.includes("latestRevisionRef"));
  assert.ok(settingsTsx.includes("fetchGenRef"));
  assert.ok(settingsTsx.includes("shouldApplyRemoteSnapshot(fresh.revision, latestRevisionRef.current)"));
  assert.ok(settingsTsx.includes("confirmed.revision !== fresh.revision"));
  assert.ok(settingsTsx.includes("scheduleConfirmRetry"));
  assert.ok(settingsTsx.includes("CONFIRM_RETRY_DELAYS_MS"));
  assert.ok(settingsTsx.includes("pendingResetConfirmRef"));
  assert.ok(settingsTsx.includes("confirmRetryExhausted"));
  assert.ok(settingsTsx.includes("重新确认"));
  assert.ok(settingsTsx.includes("检测到本地配置可能已重置"));
  assert.ok(settingsTsx.includes("reqGen !== fetchGenRef.current"));
  assert.ok(settingsTsx.includes("fetchGenRef.current += 1"));
});

test("issue #32: selectable denoise modes, sensitivity controls, FireRedASR2 single local model, and mic noiseSuppression wiring", () => {
  // 1. Browser getUserMedia constraints respect denoiseMode ("off" disables WebRTC noiseSuppression).
  assert.deepEqual(buildMicAudioConstraints("off"), {
    channelCount: 1,
    echoCancellation: true,
    noiseSuppression: false,
    autoGainControl: true,
  });
  assert.deepEqual(buildMicAudioConstraints("balanced"), {
    channelCount: 1,
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true,
  });
  assert.deepEqual(buildMicAudioConstraints("neural"), {
    channelCount: 1,
    echoCancellation: true,
    noiseSuppression: true,
    autoGainControl: true,
  });

  // 2. Settings draft, sparse patch, and remote rebase support voice_denoise_mode & voice_sensitivity.
  const baseSettings = {
    work_mode: "continuous",
    voice_channel: "local",
    voice_denoise_mode: "balanced",
    voice_sensitivity: "balanced",
    voice_auto_send: true,
    voice_tts: false,
    safety_mode: "supervised",
    takeover_guard: false,
    use_ax_tree: false,
    record_session: false,
    gateway_url: "ws://127.0.0.1:8000/ws/session",
    has_auth_token: false,
    max_fps: 4,
    max_steps: 20,
    protected_titles: ["1password"],
    revision: 3,
  };
  const draft0 = toDraft(baseSettings);
  assert.equal(draft0.local_asr_model, "qwen3_asr_06b");
  assert.equal(draft0.voice_denoise_mode, "balanced");
  assert.equal(draft0.voice_sensitivity, "balanced");
  assert.equal(normalizeVoiceChannel("gateway"), "local");
  assert.equal(normalizeVoiceChannel("off"), "off");
  assert.equal(toDraft({ ...baseSettings, voice_channel: "gateway" }).voice_channel, "local");

  const draftEdited = {
    ...draft0,
    local_asr_model: "firered_asr2",
    voice_denoise_mode: "neural",
    voice_sensitivity: "high",
  };
  const dirty = new Set(["local_asr_model", "voice_denoise_mode", "voice_sensitivity"]);
  assert.deepEqual(buildSparsePatch(draftEdited, baseSettings, dirty), {
    expected_revision: 3,
    local_asr_model: "firered_asr2",
    voice_denoise_mode: "neural",
    voice_sensitivity: "high",
  });

  // Remote update to unrelated field preserves local ASR model & denoise/sensitivity edits on rebase.
  const remoteUpdated = { ...baseSettings, voice_tts: true, revision: 4 };
  const rebased = rebaseDraftOnRemote(draftEdited, draft0, dirty, remoteUpdated);
  assert.equal(rebased.nextDraft.local_asr_model, "firered_asr2");
  assert.equal(rebased.nextDraft.voice_denoise_mode, "neural");
  assert.equal(rebased.nextDraft.voice_sensitivity, "high");
  assert.equal(rebased.nextDraft.voice_tts, true);
  assert.equal(rebased.otherConflict, false);

  // 3. Capability status descriptions surface neural VAD vs fallback & GTCRN fallback warning.
  const fallbackStatus = describeLocalAudioCapabilities(
    {
      sherpa_onnx_installed: true,
      local_asr_ready: false,
      silero_vad_ready: false,
      neural_vad_ready: false,
      gtcrn_denoiser_ready: false,
      vad_backend: "energy",
    },
    "neural",
  );
  assert.equal(fallbackStatus.vadReady, false);
  assert.match(fallbackStatus.denoiserWarning, /mysky setup-voice/);
  assert.match(fallbackStatus.asrHint, /mysky setup-voice/);

  const readyStatus = describeLocalAudioCapabilities(
    {
      sherpa_onnx_installed: true,
      local_asr_ready: true,
      silero_vad_ready: true,
      neural_vad_ready: true,
      gtcrn_denoiser_ready: true,
      vad_backend: "silero",
    },
    "neural",
  );
  assert.equal(readyStatus.vadReady, true);
  assert.equal(readyStatus.vadLabel, "Silero 神经 VAD");
  assert.equal(readyStatus.denoiserWarning, "");
  assert.equal(readyStatus.asrHint, "");

  // 4. Changing denoise mode / sensitivity on a live mic triggers graceful reconnect.
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "local",
      audioConfigChanged: true,
      micOn: true,
      micStarting: false,
      drainingReopen: false,
    }),
    "reconnect_graceful",
  );
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "local",
      audioConfigChanged: true,
      micOn: false,
      micStarting: true,
      drainingReopen: false,
    }),
    "reconnect_immediate",
  );
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "local",
      audioConfigChanged: true,
      micOn: false,
      micStarting: false,
      drainingReopen: false,
    }),
    "none",
  );
  assert.equal(
    decideVoiceSettingsChangeAction({
      prevChannel: "local",
      nextChannel: "local",
      audioConfigChanged: true,
      micOn: false,
      micStarting: true,
      drainingReopen: true,
    }),
    "defer_reopen_switch",
  );

  // 5. SettingsApp.tsx & useHudVoice.ts wiring checks: Qwen3-ASR default + optional FireRedASR2 fallback.
  const settingsTsx = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/settings/SettingsApp.tsx"),
    "utf8",
  );
  assert.ok(settingsTsx.includes('aria-label="本地语音模型"'), "expected local ASR model selector");
  assert.ok(settingsTsx.includes("Qwen3-ASR-0.6B（默认"), "expected Qwen3-ASR-0.6B default label");
  assert.ok(settingsTsx.includes("FireRedASR2-CTC（小红书"), "expected optional FireRedASR2 fallback label");
  assert.ok(!settingsTsx.includes("SenseVoice"), "SettingsApp should not reference SenseVoice");
  assert.ok(!settingsTsx.includes("local_asr_language"), "SettingsApp must not expose language selector");
  assert.ok(!settingsTsx.includes("远端网关识别"), "SettingsApp must not expose removed remote gateway voice option");
  assert.ok(settingsTsx.includes('aria-label="降噪模式"'), "expected denoise mode selector");
  assert.ok(settingsTsx.includes('aria-label="收音灵敏度"'), "expected voice sensitivity selector");
  assert.ok(
    settingsTsx.includes("refreshAudioCapabilities(") &&
      settingsTsx.includes("healthCtrlRef") &&
      !settingsTsx.includes("Promise.all(["),
    "SettingsApp must load /api/health non-blockingly with single-flight abort",
  );

  const voiceHookSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/useHudVoice.ts"),
    "utf8",
  );
  assert.ok(voiceHookSrc.includes("buildMicAudioConstraints("), "useHudVoice must wire denoise constraints");
  assert.ok(voiceHookSrc.includes("audioConfigChanged"), "useHudVoice must reconnect on audio config change");
  assert.ok(
    voiceHookSrc.includes("pendingReopenTokenRef") &&
      voiceHookSrc.includes("expectedVoiceChannel") &&
      voiceHookSrc.includes("expectedLocalAsrModel"),
    "useHudVoice must revoke queued reopen and bind expected voice channel + ASR model on open",
  );
  assert.ok(
    voiceHookSrc.includes("isAmbiguousStopDraft(") &&
      voiceHookSrc.includes("isShortActiveVoiceDraft("),
    "useHudVoice must wire Rule A stop-evidence draft guard and Rule B active short-utterance guard",
  );

  // 6. [Rev 8 · Opus Option 1] Zero-verb-whitelist Rule A (stop-evidence -> pause + draft)
  //    & Rule B (scene-based short-utterance guard: active -> pause + draft, idle -> dispatch).
  for (const filler of ["", "。", "嗯", "啊", "哈哈哈", "uh", "hmm"]) {
    assert.equal(isPureVoiceFiller(filler), true, `expected pure filler: ${filler}`);
    assert.equal(isAmbiguousStopDraft(filler), false);
    assert.equal(isShortActiveVoiceDraft(filler), false);
    // True fillers / empty with NO stop preview still auto-resume paused tasks (auto & manual).
    for (const autoSend of [true, false]) {
      assert.equal(
        decideVoiceFinalRoute({
          text: filler,
          statusActive: true,
          bargeInActive: true,
          voiceAutoSend: autoSend,
          isStop: false,
          isNoise: isPureVoiceFiller(filler),
        }),
        "resume",
      );
    }
  }

  // 6a. Rule A: stop-evidence utterances without long natural continuation go to draft (and pause
  //     if active) across BOTH auto-send and manual-draft modes, with zero action-verb whitelists.
  for (const driftedStop of [
    "停向下",
    "停象",
    "停宁下",
    "停一下停零下",
    "停下停留一下",
    "停下象停下",
    "停一下屏重",
    "屏重停一下",
    "提下停下",
    "下停下",
    "停下点左边",
    "停止屏幕共享",
    "暂停一下视频",
  ]) {
    assert.equal(isAmbiguousStopDraft(driftedStop), true, `expected Rule A draft: ${driftedStop}`);
    for (const statusActive of [false, true]) {
      for (const voiceAutoSend of [true, false]) {
        assert.equal(
          decideVoiceFinalRoute({
            text: driftedStop,
            statusActive,
            bargeInActive: statusActive,
            voiceAutoSend,
            isStop: false,
            stopPreviewConflict: true,
            holdAsDraft: true,
          }),
          "draft",
        );
      }
    }
  }
  // With an earlier stop partial (`sawStopPreview: true`), even non-stop-bearing drift like
  // "留一下" / "零一下停灵一下" / "请下得意一下。" is caught by Rule A -> draft (never auto-dispatched).
  for (const previewDrift of ["留一下", "零一下停灵一下", "请下得意一下。", "Tingzhu."]) {
    assert.equal(
      isAmbiguousStopDraft(previewDrift, { sawStopPreview: true }),
      true,
      `expected preview-backed Rule A draft: ${previewDrift}`,
    );
  }
  // Empty / pure-filler final after a stop preview keeps active task paused ("ignore", never resumes).
  assert.equal(
    decideVoiceFinalRoute({
      text: "",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: false,
      isStop: false,
      isNoise: true,
      stopPreviewConflict: true,
      holdAsDraft: false,
    }),
    "ignore",
  );
  // Long natural post-stop steering (>=6 non-stop CJK chars or >=3 ASCII words) still auto-steers!
  for (const longSteer of [
    "停一下别往下滚了点击打开第一个视频",
    "先停一下，别往下滚了，帮我点击上面的 issues 标签",
    "停止运行这个程序",
    "stop and open the settings page",
  ]) {
    assert.equal(
      isAmbiguousStopDraft(longSteer, { sawStopPreview: true }),
      false,
      `long natural post-stop steering must pass: ${longSteer}`,
    );
    assert.equal(isShortActiveVoiceDraft(longSteer), false);
    assert.equal(
      decideVoiceFinalRoute({
        text: longSteer,
        statusActive: true,
        bargeInActive: true,
        voiceAutoSend: true,
        isStop: isEmergencyStopUtterance(longSteer),
        isNoise: false,
        stopPreviewConflict: false,
        holdAsDraft: false,
      }),
      "steer",
    );
  }

  // 6b. Rule B: scene-based short utterances — everyday short commands dispatch cleanly while IDLE,
  //     and pause into editable draft (never auto-resume or blind-steer) while a task is ACTIVE.
  for (const everydayShort of [
    "鼠标点一下",
    "左键点一下",
    "右键点一下",
    "快进一下",
    "点一下",
    "滚一下",
    "下一首",
    "音量调大",
    "截个图",
    "大声点",
    "全屏",
    "按空格",
    "点蓝色",
    "点登录",
    "下一页",
    "打开设置",
    "帮我取消点赞",
    "向下",
    "下",
  ]) {
    assert.equal(isAmbiguousStopDraft(everydayShort), false);
    assert.equal(isIdleVoiceNoise(everydayShort), false);
    assert.equal(
      decideVoiceFinalRoute({
        text: everydayShort,
        statusActive: false,
        bargeInActive: false,
        voiceAutoSend: true,
        isStop: false,
        isNoise: isIdleVoiceNoise(everydayShort),
      }),
      "start",
      `idle everyday short command must start: ${everydayShort}`,
    );
  }
  for (const activeShort of [
    "屏",
    "屏屏屏",
    "好",
    "发",
    "提一下",
    "屏重提一下",
    "提一下提一下",
    "零一下零一下",
    "快给我提一点吧",
    "屏重提一点儿",
    "屏重提一下屏重提一下",
    "鼠标点一下",
    "快进一下",
    "点一下",
    "滚一下",
    "下一首",
    "音量调大",
    "截个图",
    "大声点",
    "Tingzhu.",
    "ST PLEASE",
    "please ST",
    "ST now",
    "uh ST please",
    "ST ST",
    "please",
    "please, now",
    "don't",
    "don't please",
    "don't don’t",
    "don’t don't please",
  ]) {
    assert.equal(
      isShortActiveVoiceDraft(activeShort),
      true,
      `active-run short interruption must hold as draft: ${activeShort}`,
    );
    for (const voiceAutoSend of [true, false]) {
      assert.equal(
        decideVoiceFinalRoute({
          text: activeShort,
          statusActive: true,
          bargeInActive: true,
          voiceAutoSend,
          isStop: false,
          isNoise: false,
          holdAsDraft: true,
        }),
        "draft",
      );
    }
  }
  for (const activeLongEn of [
    "scroll down",
    "open settings",
    "please open settings",
    "don't click that",
  ]) {
    assert.equal(
      isShortActiveVoiceDraft(activeLongEn),
      false,
      `active-run multi-word English command must not be held by Rule B: ${activeLongEn}`,
    );
  }
  // Idle single non-direction char ("屏") is still filtered as idle noise in auto-send,
  // while preserved as editable draft in manual mode (`voice_auto_send = false`).
  assert.equal(isIdleVoiceNoise("屏"), true);
  assert.equal(
    decideVoiceFinalRoute({
      text: "屏",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      isNoise: isIdleVoiceNoise("屏"),
    }),
    "ignore",
  );
  for (const manualSingle of ["屏", "屏屏屏", "好", "发", "下"]) {
    assert.equal(isPureVoiceFiller(manualSingle), false);
    assert.equal(
      decideVoiceFinalRoute({
        text: manualSingle,
        statusActive: false,
        bargeInActive: false,
        voiceAutoSend: false,
        isStop: false,
        isNoise: isPureVoiceFiller(manualSingle),
      }),
      "draft",
    );
  }

  // 6c. [Must-Fix #2 & Rev 9 P1/P2] "停止运行" & "暂停运行" stop on final only (never cut off partial
  //     "停止运行这个程序"), polite English/Chinese stop phrases ("stop please", "给我停") stop cleanly,
  //     and English/Chinese boundary stops without long continuation ("stop that", "红蓝停") go to draft.
  assert.equal(isEmergencyStopUtterance("stop stop"), true);
  assert.equal(isEmergencyStopUtterance("stop stop", { partial: true }), true);
  assert.equal(isEmergencyStopUtterance("stop pause"), true);
  assert.equal(isEmergencyStopUtterance("STOP PLEASE"), true);
  assert.equal(isEmergencyStopUtterance("STOP PLEASE", { partial: true }), true);
  assert.equal(isEmergencyStopUtterance("stop，please"), true);
  assert.equal(isEmergencyStopUtterance("stop，please", { partial: true }), true);
  assert.equal(isEmergencyStopUtterance("please, stop"), true);
  assert.equal(isEmergencyStopUtterance("please, now"), false);
  assert.equal(isEmergencyStopUtterance("please stop now"), true);
  assert.equal(isEmergencyStopUtterance("cancel please"), true);
  assert.equal(isEmergencyStopUtterance("cancel please", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("pause please"), true);
  assert.equal(isEmergencyStopUtterance("pause please", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("给我停"), true);
  assert.equal(isEmergencyStopUtterance("帮我停一下"), true);
  assert.equal(isAmbiguousStopDraft("stop clicking"), true);
  assert.equal(isAmbiguousStopDraft("PLEASE STOP CLICKING"), true);
  assert.equal(isAmbiguousStopDraft("stop clicking please"), true);
  assert.equal(isAmbiguousStopDraft("cancel that clicking"), true);
  assert.equal(isAmbiguousStopDraft("stop，clicking"), true);
  assert.equal(isAmbiguousStopDraft("wait stop"), true);
  assert.equal(isAmbiguousStopDraft("红蓝停"), true);
  assert.equal(isAmbiguousStopDraft("stop and open the settings page"), false);
  assert.equal(isAmbiguousStopDraft("please stop and open the settings page"), false);
  assert.equal(isEmergencyStopUtterance("停止运行"), true);
  assert.equal(isEmergencyStopUtterance("停止运行", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("停止运行这个程序"), false);
  assert.equal(isEmergencyStopUtterance("停止运行这个程序", { partial: true }), false);
  assert.equal(isEmergencyStopUtterance("暂停运行"), true);
  assert.equal(isEmergencyStopUtterance("暂停运行", { partial: true }), false);
  assert.ok(
    voiceHookSrc.includes("isNoise: holdAsDraft ? false : isNoise,") &&
      voiceHookSrc.includes("stoppedUtteranceIdsRef.current.has(") &&
      voiceHookSrc.includes("const holdPartialAsDraft = Boolean(") &&
      voiceHookSrc.includes("!holdPartialAsDraft &&"),
    "useHudVoice must preserve confirmed non-filler drafts, dedup stops per utterance ID, and guard partial_steer with Rule A/B",
  );

  // 7. HudClient.openAudioStream encodes expected_voice_channel without remote-voice query params.
  const origWsOpen = globalThis.WebSocket;
  const openedUrls = [];
  class CaptureUrlWs {
    static OPEN = 1;
    static CLOSED = 3;
    constructor(url) {
      openedUrls.push(String(url));
      this.readyState = CaptureUrlWs.OPEN;
    }
    send() {}
    close() {
      this.readyState = CaptureUrlWs.CLOSED;
    }
  }
  globalThis.WebSocket = CaptureUrlWs;
  try {
    const hudClient = new MySkyHudClient("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud", {
      onConnectionChange() {},
      onSnapshot() {},
      onStatus() {},
      onSettings() {},
      onConfirmRequest() {},
      onConfirmResolved() {},
      onNotice() {},
    });
    const stream = hudClient.openAudioStream(
      {
        onReady() {},
        onSpeechStart() {},
        onPartial() {},
        onFinal() {},
        onUnavailable() {},
        onClose() {},
      },
      {
        expectedVoiceChannel: "local",
        expectedLocalAsrModel: "qwen3_asr_06b",
      },
    );
    stream.closeImmediate();
    assert.equal(openedUrls.length, 1);
    const parsedUrl = new URL(openedUrls[0]);
    assert.equal(parsedUrl.pathname, "/ws/hud-audio");
    assert.equal(parsedUrl.searchParams.get("expected_voice_channel"), "local");
    assert.equal(parsedUrl.searchParams.get("expected_local_asr_model"), "qwen3_asr_06b");
    assert.equal(parsedUrl.searchParams.get("expected_gateway_url"), null);
    assert.equal(parsedUrl.searchParams.get("expected_settings_revision"), null);
    assert.equal(parsedUrl.searchParams.get("expected_endpoint_epoch"), null);
  } finally {
    globalThis.WebSocket = origWsOpen;
  }
});

test("issue #6: auto-update helpers, draft round-trip, sparse patch, rebase, timestamp & state formatting", () => {
  const baseSettings = {
    work_mode: "continuous",
    voice_channel: "local",
    voice_denoise_mode: "balanced",
    voice_sensitivity: "balanced",
    voice_auto_send: true,
    act_while_speaking: true,
    voice_tts: false,
    safety_mode: "supervised",
    protect_sensitive_windows: true,
    protect_system_settings: true,
    takeover_guard: false,
    use_ax_tree: false,
    record_session: false,
    gateway_url: "ws://127.0.0.1:8000/ws/session",
    has_auth_token: false,
    max_fps: 4,
    max_steps: 20,
    protected_titles: ["1password"],
    revision: 8,
  };

  // 1. Legacy snapshots without auto_update_* default to enabled=true, interval=24, channel="release".
  const legacyDraft = toDraft(baseSettings);
  assert.equal(legacyDraft.auto_update_enabled, true);
  assert.equal(legacyDraft.auto_update_interval_hours, 24);
  assert.equal(legacyDraft.auto_update_channel, "release");

  // Explicit falsy values (false / 0 / "main") round-trip accurately without falling back to defaults.
  const explicitSettings = {
    ...baseSettings,
    auto_update_enabled: false,
    auto_update_interval_hours: 0,
    auto_update_channel: "main",
  };
  const explicitDraft = toDraft(explicitSettings);
  assert.equal(explicitDraft.auto_update_enabled, false);
  assert.equal(explicitDraft.auto_update_interval_hours, 0);
  assert.equal(explicitDraft.auto_update_channel, "main");

  assert.equal(normalizeUpdateIntervalHours(0), 0);
  assert.equal(normalizeUpdateIntervalHours(6), 6);
  assert.equal(normalizeUpdateIntervalHours(12), 12);
  assert.equal(normalizeUpdateIntervalHours(24), 24);
  assert.equal(normalizeUpdateIntervalHours(99), 24);
  assert.equal(normalizeUpdateIntervalHours(undefined), 24);
  assert.equal(normalizeUpdateChannel("main"), "main");
  assert.equal(normalizeUpdateChannel("release"), "release");
  assert.equal(normalizeUpdateChannel("nightly"), "release");

  // 2. buildSparsePatch emits ONLY dirty auto-update fields.
  const editedDraft = {
    ...legacyDraft,
    auto_update_enabled: false,
    auto_update_interval_hours: 0,
    auto_update_channel: "main",
  };
  assert.deepEqual(
    buildSparsePatch(
      editedDraft,
      baseSettings,
      new Set(["auto_update_enabled", "auto_update_interval_hours", "auto_update_channel"]),
    ),
    {
      expected_revision: 8,
      auto_update_enabled: false,
      auto_update_interval_hours: 0,
      auto_update_channel: "main",
    },
  );
  assert.deepEqual(
    buildSparsePatch(
      { ...legacyDraft, auto_update_interval_hours: 6 },
      baseSettings,
      new Set(["auto_update_interval_hours"]),
    ),
    {
      expected_revision: 8,
      auto_update_interval_hours: 6,
    },
  );

  // 3. rebaseDraftOnRemote preserves non-conflicting local update edits and flags true conflicts.
  const dirtyUpdateKeys = new Set(["auto_update_interval_hours", "auto_update_channel"]);
  const localDraft = {
    ...legacyDraft,
    auto_update_interval_hours: 12,
    auto_update_channel: "main",
  };
  const unrelatedRemote = {
    ...baseSettings,
    auto_update_enabled: true,
    auto_update_interval_hours: 24,
    auto_update_channel: "release",
    voice_tts: true,
    revision: 9,
  };
  const rebasedClean = rebaseDraftOnRemote(localDraft, legacyDraft, dirtyUpdateKeys, unrelatedRemote);
  assert.equal(rebasedClean.otherConflict, false);
  assert.equal(rebasedClean.safetyConflict, false);
  assert.equal(rebasedClean.nextDraft.auto_update_interval_hours, 12);
  assert.equal(rebasedClean.nextDraft.auto_update_channel, "main");
  assert.equal(rebasedClean.nextDraft.voice_tts, true);

  const conflictingRemote = {
    ...baseSettings,
    auto_update_enabled: true,
    auto_update_interval_hours: 6,
    auto_update_channel: "release",
    revision: 10,
  };
  const rebasedConflict = rebaseDraftOnRemote(
    localDraft,
    legacyDraft,
    dirtyUpdateKeys,
    conflictingRemote,
  );
  assert.equal(rebasedConflict.otherConflict, true);
  assert.equal(rebasedConflict.nextDraft.auto_update_interval_hours, 12);
  assert.equal(rebasedConflict.nextDirty.has("auto_update_interval_hours"), true);

  // 4. formatUpdateTimestamp formats valid ISO strings in local time and falls back to 未知.
  const isoSample = "2026-12-23T08:25:00.000Z";
  const d = new Date(isoSample);
  const pad2 = (n) => String(n).padStart(2, "0");
  const expectedLocal = `${d.getFullYear()}-${pad2(d.getMonth() + 1)}-${pad2(d.getDate())} ${pad2(
    d.getHours(),
  )}:${pad2(d.getMinutes())}`;
  assert.equal(formatUpdateTimestamp(isoSample), expectedLocal);
  assert.equal(formatUpdateTimestamp(null), "未知");
  assert.equal(formatUpdateTimestamp(undefined), "未知");
  assert.equal(formatUpdateTimestamp(""), "未知");
  assert.equal(formatUpdateTimestamp("not-a-timestamp"), "未知");

  // 5. Version, commit, and external HTTPS URL helpers.
  assert.equal(formatUpdateVersion("0.1.108"), "v0.1.108");
  assert.equal(formatUpdateVersion("v0.1.108"), "v0.1.108");
  assert.equal(formatUpdateVersion("V0.1.108"), "v0.1.108");
  assert.equal(formatUpdateVersion(""), "未知版本");
  assert.equal(formatShortCommit("90e4d891deadbeef"), "90e4d891");
  assert.equal(formatShortCommit(""), "");
  assert.equal(
    isSafeExternalHttpsUrl("https://github.com/MINT-SJTU/MySky/releases/tag/v0.1.108"),
    true,
  );
  assert.equal(isSafeExternalHttpsUrl("http://github.com/MINT-SJTU/MySky"), false);
  assert.equal(isSafeExternalHttpsUrl("file:///tmp/release.html"), false);
  assert.equal(isSafeExternalHttpsUrl("javascript:alert(1)"), false);
  assert.equal(isSafeExternalHttpsUrl("smb://example.com/share"), false);
  assert.equal(isSafeExternalHttpsUrl("https://user:pass@github.com/MINT-SJTU/MySky"), false);

  // 6. describeUpdateState covers every UpdateStateKind and restart_required precedence.
  const baseSnapshot = {
    state: "idle",
    repo: "MINT-SJTU/MySky",
    channel: "release",
    auto_update_enabled: true,
    auto_update_interval_hours: 24,
    current_version: "0.1.108",
    current_commit: "90e4d891",
    current_released_at: isoSample,
    latest_version: null,
    latest_tag: null,
    latest_commit: null,
    latest_released_at: null,
    release_notes: "",
    release_url: null,
    update_available: false,
    restart_required: false,
    can_auto_apply: true,
    dirty_working_tree: false,
    busy_deferred: false,
    last_checked_at: null,
    next_check_at: null,
    last_updated_at: null,
    message: "",
    error: "",
  };
  assert.equal(describeUpdateState(null).badgeText, "读取中");
  assert.equal(describeUpdateState({ ...baseSnapshot, state: "idle" }).badgeText, "待检查");
  assert.equal(describeUpdateState({ ...baseSnapshot, state: "checking" }).badgeText, "检查中");
  assert.equal(describeUpdateState({ ...baseSnapshot, state: "up_to_date" }).badgeText, "已是最新");
  assert.equal(
    describeUpdateState({ ...baseSnapshot, state: "update_available", update_available: true })
      .badgeText,
    "发现新版本",
  );
  const busyDesc = describeUpdateState({
    ...baseSnapshot,
    state: "update_available",
    update_available: true,
    busy_deferred: true,
  });
  assert.match(busyDesc.summary, /任务正在执行/);
  assert.match(busyDesc.summary, /点击立即更新/);
  assert.equal(busyDesc.summary.includes("自动更新"), false);
  assert.equal(describeUpdateState({ ...baseSnapshot, state: "updating" }).badgeText, "更新中");
  assert.equal(
    describeUpdateState({ ...baseSnapshot, state: "restart_required", restart_required: true })
      .badgeText,
    "待重启生效",
  );
  assert.equal(
    describeUpdateState({ ...baseSnapshot, state: "up_to_date", restart_required: true }).badgeText,
    "待重启生效",
  );
  const errDesc = describeUpdateState({
    ...baseSnapshot,
    state: "error",
    error: "网络连接超时",
  });
  assert.equal(errDesc.badgeText, "更新异常");
  assert.equal(errDesc.badgeTone, "error");
  assert.equal(errDesc.summary, "网络连接超时");
  // When both localized message and machine error code exist, prefer Chinese message.
  const errDescLocalized = describeUpdateState({
    ...baseSnapshot,
    state: "error",
    message: "已拦截跨主机或协议降级的更新重定向响应。",
    error: "cross_host_redirect_blocked",
  });
  assert.equal(errDescLocalized.summary, "已拦截跨主机或协议降级的更新重定向响应。");
});

test("issue #6: Electron main.cjs enforces app:relaunch, shell:open-external security, and HUD update menu", async () => {
  const source = fs.readFileSync(new URL("../electron/main.cjs", import.meta.url), "utf8");

  async function bootMainHarness() {
    const trace = [];
    const handlers = {};
    const windows = [];
    let lastMenuItems = [];
    let daemonStatus = { active: false, voice_model_downloading: false };
    let daemonStatusBehavior = null;
    let boot;

    const electron = {
      app: {
        setPath() {},
        focus() {},
        hide() {},
        relaunch() {
          trace.push(["app.relaunch"]);
        },
        whenReady() {
          return {
            then(fn) {
              return {
                catch(err) {
                  boot = fn().catch(err);
                },
              };
            },
          };
        },
        on() {},
        quit() {
          trace.push(["app.quit"]);
        },
      },
      shell: {
        async openExternal(targetUrl) {
          trace.push(["shell.openExternal", targetUrl]);
        },
      },
      screen: {
        getPrimaryDisplay: () => ({ workArea: { width: 1280, height: 720, x: 0, y: 0 } }),
      },
      dialog: { showErrorBox() {} },
      globalShortcut: { register: () => true, unregister() {}, isRegistered: () => true },
      Menu: {
        buildFromTemplate(items) {
          lastMenuItems = items;
          trace.push(["menu.build", items.map((it) => it.label || it.type)]);
          return { popup() {} };
        },
      },
      ipcMain: {
        handle(k, fn) {
          handlers[k] = fn;
        },
        on(k, fn) {
          handlers[k] = fn;
        },
      },
      BrowserWindow: class {
        constructor() {
          windows.push(this);
          this.webContents = {
            mainFrame: {},
            send(ch, payload) {
              trace.push(["wc.send", ch, payload]);
            },
            focus() {},
            setWindowOpenHandler() {},
            on() {},
          };
        }
        isDestroyed() {
          return false;
        }
        isMinimized() {
          return false;
        }
        restore() {}
        show() {
          trace.push(["win.show", this.webContents.mainFrame.url]);
        }
        showInactive() {}
        focus() {}
        setAlwaysOnTop() {}
        setVisibleOnAllWorkspaces() {}
        setContentProtection() {}
        loadURL(u) {
          this.webContents.mainFrame.url = u;
          trace.push(["win.loadURL", u]);
        }
        once() {}
        on() {}
      },
    };

    const modules = {
      electron,
      "./hudPassthrough.cjs": hudPassthroughMod,
      "./voiceHotkey.cjs": voiceHotkeyCjs,
      "node:path": path,
      "node:crypto": { randomBytes: () => Buffer.from("0123456789abcdef0123456789abcdef") },
      "node:child_process": { spawn: () => ({ once() {}, kill() {} }) },
      "node:net": {
        createServer: () => ({
          unref() {},
          on() {},
          listen(_p, _h, cb) {
            cb();
          },
          address: () => ({ port: 8000 }),
          close: (cb) => cb?.(),
        }),
      },
      "node:fs": { mkdirSync() {}, existsSync: () => false },
      "node:http": {
        request(opts, cb) {
          trace.push(["http.request", opts.method, opts.path, opts.headers?.["x-mysky-ui-token"]]);
          return {
            on() {},
            end() {
              if (typeof cb === "function") {
                cb({ statusCode: 200, resume() {} });
              }
            },
          };
        },
        get(u, _o, cb) {
          if (String(u).endsWith("/api/status") && typeof daemonStatusBehavior === "function") {
            const reqHandlers = {};
            const reqObj = {
              on(ev, fn) {
                reqHandlers[ev] = fn;
                return reqObj;
              },
              destroy() {
                trace.push(["http.get.destroy"]);
              },
            };
            queueMicrotask(() => daemonStatusBehavior(cb, reqHandlers));
            return reqObj;
          }
          const obj = String(u).endsWith("/api/status")
            ? daemonStatus
            : { ok: true, service: "mysky-ui", runtime: "virtual" };
          cb({
            statusCode: 200,
            on(k, fn) {
              if (k === "data") fn(Buffer.from(JSON.stringify(obj)));
              if (k === "end") fn();
            },
          });
          return { on() {} };
        },
      },
    };

    vm.runInNewContext(source, {
      require: (k) => modules[k],
      process: {
        env: {
          MYSKY_VIRTUAL: "1",
          MYSKY_UI_HTTP: "http://127.0.0.1:8000",
          MYSKY_UI_TOKEN: "tok-update",
          MYSKY_ELECTRON_DATA: "/tmp/mysky-update-test",
        },
        platform: "darwin",
      },
      console: { log() {}, error() {} },
      __dirname: "/fixture/desktop/electron",
      URL,
      Buffer,
      setTimeout,
      setInterval: () => ({ unref() {} }),
      clearInterval() {},
    });
    await boot;
    const hudWin = windows[0];
    const hudEv = { sender: hudWin.webContents, senderFrame: hudWin.webContents.mainFrame };
    return {
      trace,
      handlers,
      windows,
      hudWin,
      hudEv,
      getLastMenuItems: () => lastMenuItems,
      setDaemonStatus: (next) => {
        daemonStatusBehavior = null;
        daemonStatus = next;
      },
      setDaemonStatusBehavior: (fn) => {
        daemonStatusBehavior = fn;
      },
    };
  }

  // 1. shell:open-external rejects unauthorized senders and unsafe URLs, allows clean HTTPS URLs
  //    from both HUD and Settings windows.
  {
    const { trace, handlers, windows, hudEv, getLastMenuItems } = await bootMainHarness();
    const rogueEv = {
      sender: {},
      senderFrame: { url: "https://untrusted.example/index.html" },
    };
    await assert.rejects(
      () => handlers["shell:open-external"](rogueEv, "https://github.com/MINT-SJTU/MySky"),
      /Unauthorized IPC sender/,
    );
    await assert.rejects(() => handlers["app:relaunch"](rogueEv), /Unauthorized IPC sender/);

    trace.length = 0;
    for (const badUrl of [
      "file:///tmp/secret.txt",
      "http://github.com/MINT-SJTU/MySky",
      "javascript:alert(1)",
      "smb://example.com/share",
      "https://user:pass@github.com/MINT-SJTU/MySky",
      "https://token@github.com/MINT-SJTU/MySky",
      "https://github.com/MINT-SJTU/MySky\n--flag",
      "",
      "not-a-url",
    ]) {
      const ok = await handlers["shell:open-external"](hudEv, badUrl);
      assert.equal(ok, false, `expected rejected external URL: ${badUrl}`);
    }
    assert.equal(
      trace.some((entry) => entry[0] === "shell.openExternal"),
      false,
      "unsafe URLs must never reach electron.shell.openExternal",
    );

    // Open Settings window and verify Settings renderer can open release notes HTTPS URLs.
    handlers["hud:show-menu"](hudEv, { recording: false, active: false });
    getLastMenuItems().find((it) => it.label === "偏好设置…").click();
    const settingsWin = windows[1];
    const settingsEv = {
      sender: settingsWin.webContents,
      senderFrame: settingsWin.webContents.mainFrame,
    };
    trace.length = 0;
    const allowedUrl = "https://github.com/MINT-SJTU/MySky/releases/tag/v0.1.108";
    const allowedOk = await handlers["shell:open-external"](settingsEv, allowedUrl);
    assert.equal(allowedOk, true);
    assert.deepEqual(trace, [["shell.openExternal", allowedUrl]]);
  }

  // 2. app:relaunch from Settings refuses while a task is active, otherwise stops daemon
  //    best-effort, calls app.relaunch(), then app.quit(), and deduplicates rapid clicks.
  {
    const { trace, handlers, windows, hudEv, getLastMenuItems, setDaemonStatus } =
      await bootMainHarness();
    handlers["hud:show-menu"](hudEv, { recording: false, active: false });
    getLastMenuItems().find((it) => it.label === "偏好设置…").click();
    const settingsWin = windows[1];
    const settingsEv = {
      sender: settingsWin.webContents,
      senderFrame: settingsWin.webContents.mainFrame,
    };
    setDaemonStatus({ active: true });
    trace.length = 0;
    const blocked = await handlers["app:relaunch"](settingsEv);
    assert.equal(blocked, false);
    assert.deepEqual(trace, []);

    setDaemonStatus({ active: false, voice_model_downloading: true });
    trace.length = 0;
    const blockedByVoiceDl = await handlers["app:relaunch"](settingsEv);
    assert.equal(blockedByVoiceDl, false);
    assert.deepEqual(trace, []);

    setDaemonStatus({ active: false, voice_model_downloading: false });
    trace.length = 0;
    const ok = await handlers["app:relaunch"](settingsEv);
    assert.equal(ok, true);
    assert.deepEqual(trace, [
      ["http.request", "POST", "/api/stop", "tok-update"],
      ["app.relaunch"],
      ["app.quit"],
    ]);
    // Duplicate invocation while relaunch is in flight must not double-spawn Electron.
    const ok2 = await handlers["app:relaunch"](settingsEv);
    assert.equal(ok2, true);
    assert.equal(trace.filter((entry) => entry[0] === "app.relaunch").length, 1);
  }

  // 2b. Auto-relaunch (`{ mode: "auto" }`) is strictly fail-closed on timeout, disconnect,
  //     non-200 HTTP, malformed/non-object JSON, or missing voice_model_downloading flag,
  //     and only proceeds when daemon explicitly reports active=false & voice_model_downloading=false.
  {
    const { trace, handlers, windows, hudEv, getLastMenuItems, setDaemonStatus, setDaemonStatusBehavior } =
      await bootMainHarness();
    handlers["hud:show-menu"](hudEv, { recording: false, active: false });
    getLastMenuItems().find((it) => it.label === "偏好设置…").click();
    const settingsWin = windows[1];
    const settingsEv = {
      sender: settingsWin.webContents,
      senderFrame: settingsWin.webContents.mainFrame,
    };

    // Timeout
    setDaemonStatusBehavior((_cb, reqHandlers) => reqHandlers.timeout?.());
    trace.length = 0;
    assert.equal(await handlers["app:relaunch"](settingsEv, { mode: "auto" }), false);
    assert.deepEqual(trace.filter((e) => e[0] !== "http.get.destroy"), []);

    // Disconnect / socket error
    setDaemonStatusBehavior((_cb, reqHandlers) => reqHandlers.error?.(new Error("ECONNREFUSED")));
    trace.length = 0;
    assert.equal(await handlers["app:relaunch"](settingsEv, { mode: "auto" }), false);
    assert.deepEqual(trace, []);

    // HTTP 503
    setDaemonStatusBehavior((cb) =>
      cb({
        statusCode: 503,
        on(k, fn) {
          if (k === "data") fn(Buffer.from("unavailable"));
          if (k === "end") fn();
        },
      }),
    );
    trace.length = 0;
    assert.equal(await handlers["app:relaunch"](settingsEv, { mode: "auto" }), false);
    assert.deepEqual(trace, []);

    // Malformed JSON
    setDaemonStatusBehavior((cb) =>
      cb({
        statusCode: 200,
        on(k, fn) {
          if (k === "data") fn(Buffer.from("{truncated"));
          if (k === "end") fn();
        },
      }),
    );
    trace.length = 0;
    assert.equal(await handlers["app:relaunch"](settingsEv, { mode: "auto" }), false);
    assert.deepEqual(trace, []);

    // Missing voice_model_downloading boolean (ambiguous payload)
    setDaemonStatus({ active: false });
    trace.length = 0;
    assert.equal(await handlers["app:relaunch"](settingsEv, { mode: "auto" }), false);
    assert.deepEqual(trace, []);

    // Explicit busy (task or voice download)
    setDaemonStatus({ active: false, voice_model_downloading: true });
    trace.length = 0;
    assert.equal(await handlers["app:relaunch"](settingsEv, { mode: "auto" }), false);
    assert.deepEqual(trace, []);

    // Explicit idle + no voice download -> auto-relaunch proceeds once
    setDaemonStatus({ active: false, voice_model_downloading: false });
    trace.length = 0;
    assert.equal(await handlers["app:relaunch"](settingsEv, { mode: "auto" }), true);
    assert.deepEqual(trace, [
      ["http.request", "POST", "/api/stop", "tok-update"],
      ["app.relaunch"],
      ["app.quit"],
    ]);
  }

  // 2c. Dedicated manual relaunch (`{ mode: "manual" }`) still blocks explicit active/downloading,
  //     but allows user-initiated force-recovery when daemon status is unavailable (timeout/503/bad JSON).
  for (const [label, setupBehavior] of [
    ["timeout", (setBehavior) => setBehavior((_cb, reqHandlers) => reqHandlers.timeout?.())],
    [
      "disconnect",
      (setBehavior) => setBehavior((_cb, reqHandlers) => reqHandlers.error?.(new Error("ECONNRESET"))),
    ],
    [
      "http503",
      (setBehavior) =>
        setBehavior((cb) =>
          cb({
            statusCode: 503,
            on(k, fn) {
              if (k === "data") fn(Buffer.from("503"));
              if (k === "end") fn();
            },
          }),
        ),
    ],
    [
      "bad_json",
      (setBehavior) =>
        setBehavior((cb) =>
          cb({
            statusCode: 200,
            on(k, fn) {
              if (k === "data") fn(Buffer.from("not-json"));
              if (k === "end") fn();
            },
          }),
        ),
    ],
  ]) {
    const { trace, handlers, windows, hudEv, getLastMenuItems, setDaemonStatusBehavior } =
      await bootMainHarness();
    handlers["hud:show-menu"](hudEv, { recording: false, active: false });
    getLastMenuItems().find((it) => it.label === "偏好设置…").click();
    const settingsWin = windows[1];
    const settingsEv = {
      sender: settingsWin.webContents,
      senderFrame: settingsWin.webContents.mainFrame,
    };
    setupBehavior(setDaemonStatusBehavior);
    trace.length = 0;
    const ok = await handlers["app:relaunch"](settingsEv, { mode: "manual" });
    assert.equal(ok, true, `manual recovery should succeed on ${label}`);
    assert.deepEqual(
      trace.filter((e) => e[0] !== "http.get.destroy"),
      [
        ["http.request", "POST", "/api/stop", "tok-update"],
        ["app.relaunch"],
        ["app.quit"],
      ],
    );
  }

  // 3. hud:show-menu renders version / update_available / restart_required items and wires actions.
  {
    const { trace, handlers, windows, hudEv, getLastMenuItems } = await bootMainHarness();

    // 3a. Regular version item opens Preferences.
    trace.length = 0;
    handlers["hud:show-menu"](hudEv, {
      recording: false,
      active: false,
      updateState: "up_to_date",
      currentVersion: "0.1.108",
    });
    assert.deepEqual(
      Array.from(getLastMenuItems(), (it) => it.label || it.type),
      [
        "✓ 置顶悬浮",
        "✓ 屏幕跟随动效与字幕",
        "开始录制本次会话",
        "separator",
        "模型返回日志…",
        "偏好设置…",
        "版本 v0.1.108",
        "separator",
        "退出 MySky",
      ],
    );
    trace.length = 0;
    getLastMenuItems().find((it) => it.label === "版本 v0.1.108").click();
    assert.equal(
      trace.some((e) => e[0] === "win.loadURL" && e[1] === "http://127.0.0.1:8000/settings.html"),
      true,
    );

    // 3b. update_available item shows latest version and opens Preferences.
    trace.length = 0;
    handlers["hud:show-menu"](hudEv, {
      recording: false,
      active: false,
      updateState: "update_available",
      currentVersion: "0.1.108",
      latestVersion: "0.1.109",
    });
    assert.deepEqual(
      Array.from(getLastMenuItems(), (it) => it.label || it.type),
      [
        "✓ 置顶悬浮",
        "✓ 屏幕跟随动效与字幕",
        "开始录制本次会话",
        "separator",
        "模型返回日志…",
        "偏好设置…",
        "发现新版本 v0.1.109 · 查看更新…",
        "separator",
        "退出 MySky",
      ],
    );
    trace.length = 0;
    getLastMenuItems().find((it) => it.label === "发现新版本 v0.1.109 · 查看更新…").click();
    assert.equal(
      trace.some((e) => e[0] === "win.show" && e[1] === "http://127.0.0.1:8000/settings.html"),
      true,
    );

    // 3d. When a task is active, HUD menu disables restart item instead of relaunching mid-task.
    trace.length = 0;
    handlers["hud:show-menu"](hudEv, {
      recording: false,
      active: true,
      updateState: "restart_required",
      currentVersion: "0.1.108",
      latestVersion: "0.1.109",
    });
    const disabledRestart = getLastMenuItems().find((it) =>
      it.label?.startsWith("重启生效"),
    );
    assert.ok(disabledRestart);
    assert.equal(disabledRestart.label, "重启生效（请先停止当前任务）");
    assert.equal(disabledRestart.enabled, false);
    assert.equal(disabledRestart.click, undefined);

    // 3d-2. When a voice model download is active, HUD menu disables restart item too.
    trace.length = 0;
    handlers["hud:show-menu"](hudEv, {
      recording: false,
      active: false,
      voiceModelDownloading: true,
      updateState: "restart_required",
      currentVersion: "0.1.108",
      latestVersion: "0.1.109",
    });
    const voiceDlRestart = getLastMenuItems().find((it) =>
      it.label?.startsWith("重启生效"),
    );
    assert.ok(voiceDlRestart);
    assert.equal(voiceDlRestart.label, "重启生效（请先等待或取消语音模型下载）");
    assert.equal(voiceDlRestart.enabled, false);
    assert.equal(voiceDlRestart.click, undefined);

    // 3e. When Settings has unsaved edits, idle HUD menu disables restart and app:relaunch blocks.
    const settingsWin = windows[1];
    const settingsEv = {
      sender: settingsWin.webContents,
      senderFrame: settingsWin.webContents.mainFrame,
    };
    handlers["settings:set-dirty"](settingsEv, true);
    trace.length = 0;
    handlers["hud:show-menu"](hudEv, {
      recording: false,
      active: false,
      updateState: "restart_required",
      currentVersion: "0.1.108",
      latestVersion: "0.1.109",
    });
    const dirtyRestart = getLastMenuItems().find((it) => it.label?.startsWith("重启生效"));
    assert.ok(dirtyRestart);
    assert.equal(dirtyRestart.label, "重启生效（请先保存偏好设置）");
    assert.equal(dirtyRestart.enabled, false);
    trace.length = 0;
    const blockedByDirty = await handlers["app:relaunch"](hudEv);
    assert.equal(blockedByDirty, false);
    assert.equal(
      trace.some((e) => e[0] === "app.relaunch" || e[0] === "app.quit"),
      false,
    );
    handlers["settings:set-dirty"](settingsEv, false);

    // 3c. restart_required item shows fallback label when latestVersion omitted, and triggers relaunch.
    trace.length = 0;
    handlers["hud:show-menu"](hudEv, {
      recording: false,
      active: false,
      updateState: "restart_required",
      currentVersion: "0.1.108",
      latestVersion: null,
    });
    assert.ok(
      getLastMenuItems().some((it) => it.label === "重启生效（已更新至新版本）"),
      "expected fallback restart label when latestVersion is null",
    );

    trace.length = 0;
    handlers["hud:show-menu"](hudEv, {
      recording: false,
      active: false,
      updateState: "restart_required",
      currentVersion: "0.1.108",
      latestVersion: "0.1.109",
    });
    assert.deepEqual(
      Array.from(getLastMenuItems(), (it) => it.label || it.type),
      [
        "✓ 置顶悬浮",
        "✓ 屏幕跟随动效与字幕",
        "开始录制本次会话",
        "separator",
        "模型返回日志…",
        "偏好设置…",
        "重启生效（已更新至 v0.1.109）",
        "separator",
        "退出 MySky",
      ],
    );
    trace.length = 0;
    getLastMenuItems().find((it) => it.label === "重启生效（已更新至 v0.1.109）").click();
    await new Promise((r) => setTimeout(r, 10));
    assert.deepEqual(trace, [
      ["http.request", "POST", "/api/stop", "tok-update"],
      ["app.relaunch"],
      ["app.quit"],
    ]);
  }
});

test("issue #6: preload.cjs, SettingsApp.tsx, and HudApp.tsx auto-update wiring checks", () => {
  const preloadSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../electron/preload.cjs"),
    "utf8",
  );
  assert.ok(
    preloadSrc.includes(
      'relaunchApp: (opts) =>\n    ipcRenderer.invoke("app:relaunch", opts && opts.mode === "auto" ? { mode: "auto" } : undefined)',
    ),
  );
  assert.ok(
    preloadSrc.includes(
      'setSettingsDirty: (dirty) => ipcRenderer.send("settings:set-dirty", Boolean(dirty))',
    ),
  );
  assert.ok(
    preloadSrc.includes(
      'openExternalUrl: (url) => ipcRenderer.invoke("shell:open-external", String(url ?? ""))',
    ),
  );

  const settingsTsx = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/settings/SettingsApp.tsx"),
    "utf8",
  );
  const safetyPos = settingsTsx.indexOf("<h2>安全与保护</h2>");
  const updatePos = settingsTsx.indexOf("<h2>版本与更新</h2>");
  const devPos = settingsTsx.indexOf("<span>开发者与连接配置</span>");
  assert.ok(safetyPos > 0 && updatePos > safetyPos && devPos > updatePos);
  assert.ok(settingsTsx.includes('title="自动检查新版本"'));
  assert.ok(settingsTsx.includes("不会未经确认自动安装更新"));
  assert.ok(settingsTsx.includes('aria-label="检查周期"'));
  assert.ok(settingsTsx.includes('aria-label="更新通道"'));
  assert.ok(settingsTsx.includes("正式发版由维护者手动发布；主干通道可跟踪最新提交"));
  assert.ok(settingsTsx.includes("更新检查配置有未保存的更改"));
  assert.ok(!settingsTsx.includes("版本与自动更新"));
  assert.ok(!settingsTsx.includes("自动检查并更新"));
  assert.ok(!settingsTsx.includes("空闲时自动同步新版本"));
  assert.ok(!settingsTsx.includes("检查与更新周期"));
  assert.ok(settingsTsx.includes("/api/update/status"));
  assert.ok(settingsTsx.includes("/api/update/check"));
  assert.ok(settingsTsx.includes("/api/update/apply"));
  assert.ok(settingsTsx.includes("res.status === 409"));
  assert.ok(settingsTsx.includes("updateCtrlRef"));
  assert.ok(settingsTsx.includes("updatePollTimerRef"));
  assert.ok(settingsTsx.includes("updateConfigDirty"));
  assert.ok(settingsTsx.includes("updateStatus.message || updateStatus.error"));
  assert.ok(
    settingsTsx.includes(
      "Boolean(busy) ||\n                        Boolean(updateBusy) ||\n                        dirty ||\n                        voiceDownloadActive ||\n                        voiceModelActionBusy !== null",
    ),
  );
  assert.ok(settingsTsx.includes("检查更新"));
  assert.ok(settingsTsx.includes("立即更新"));
  assert.ok(settingsTsx.includes("立即重启生效"));
  assert.ok(settingsTsx.includes("查看更新日志"));
  assert.ok(settingsTsx.includes("window.myskyDesktop?.relaunchApp"));
  assert.ok(settingsTsx.includes("window.myskyDesktop?.setSettingsDirty"));
  assert.ok(settingsTsx.includes("window.myskyDesktop?.openExternalUrl"));
  assert.ok(!settingsTsx.includes("Promise.all(["));

  const hudTsx = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/HudApp.tsx"),
    "utf8",
  );
  assert.ok(hudTsx.includes("/api/update/status"));
  assert.ok(hudTsx.includes("voiceModelDownloading: Boolean(status?.voice_model_downloading)"));
  assert.ok(hudTsx.includes("updateState:"));
  assert.ok(hudTsx.includes("currentVersion:"));
  assert.ok(hudTsx.includes("latestVersion:"));
});

test("post-update auto-relaunch decision & orchestration cover happy path, fallbacks, passive-check isolation, and leak-free cancellation", async () => {
  // Deterministic fake timer harness that tracks active handles to prove zero timer leaks.
  function createFakeTimers() {
    let nextId = 1;
    const active = new Map();
    return {
      active,
      setTimer(fn, ms) {
        const id = nextId++;
        active.set(id, { fn, ms });
        return id;
      },
      clearTimer(id) {
        active.delete(id);
      },
      fireAll() {
        const entries = Array.from(active.entries());
        for (const [id, entry] of entries) {
          if (!active.has(id)) continue;
          active.delete(id);
          entry.fn();
        }
      },
    };
  }

  assert.equal(DEFAULT_AUTO_RELAUNCH_DELAY_MS >= 400 && DEFAULT_AUTO_RELAUNCH_DELAY_MS <= 600, true);

  const restartSnap = { state: "restart_required", restart_required: true, message: "已更新至 v0.1.143" };
  const flagOnlySnap = { state: "up_to_date", restart_required: true, message: "" };
  const stateOnlySnap = { state: "restart_required", restart_required: false, message: "" };
  const errorSnap = { state: "error", restart_required: true, message: "更新失败" };
  const upToDateSnap = { state: "up_to_date", restart_required: false, message: "当前已是最新版本。" };

  assert.equal(isUpdateRestartRequired(restartSnap), true);
  assert.equal(isUpdateRestartRequired(flagOnlySnap), true);
  assert.equal(isUpdateRestartRequired(stateOnlySnap), true);
  assert.equal(isUpdateRestartRequired(errorSnap), false);
  assert.equal(isUpdateRestartRequired(upToDateSnap), false);
  assert.equal(isUpdateRestartRequired(null), false);

  // 1. Pure decision matrix: only user_apply + restart_required + desktop bridge + clean/idle + known non-downloading + active may auto-relaunch.
  assert.equal(
    findAutoRelaunchBlocker({
      hasRelaunchBridge: true,
      dirtyCount: 0,
      voiceDownloadActive: false,
      voiceDownloadStatusKnown: true,
      settingsBusy: false,
    }),
    null,
  );
  assert.equal(
    findAutoRelaunchBlocker({
      hasRelaunchBridge: true,
      dirtyCount: 0,
      voiceDownloadActive: true,
      voiceDownloadStatusKnown: false,
    })?.reason,
    "voice_download_active",
  );
  assert.equal(
    findAutoRelaunchBlocker({
      hasRelaunchBridge: true,
      dirtyCount: 0,
      voiceDownloadActive: false,
      voiceDownloadStatusKnown: false,
    })?.reason,
    "voice_download_unknown",
  );

  assert.deepEqual(
    decidePostUpdateRelaunch({
      trigger: "user_apply",
      snapshot: restartSnap,
      hasRelaunchBridge: true,
      dirtyCount: 0,
      voiceDownloadActive: false,
      voiceDownloadStatusKnown: true,
      settingsBusy: false,
      active: true,
    }),
    {
      action: "auto_relaunch",
      feedback: { ok: true, text: "更新已完成，正在自动重启生效…" },
    },
  );
  assert.equal(
    decidePostUpdateRelaunch({
      trigger: "user_apply",
      snapshot: stateOnlySnap,
      hasRelaunchBridge: true,
      dirtyCount: 0,
      voiceDownloadActive: false,
      voiceDownloadStatusKnown: true,
      active: true,
    }).action,
    "auto_relaunch",
  );
  // Passive refresh or manual check seeing historical restart_required must NEVER auto-relaunch.
  for (const trigger of ["status_refresh", "manual_check"]) {
    assert.deepEqual(
      decidePostUpdateRelaunch({
        trigger,
        snapshot: restartSnap,
        hasRelaunchBridge: true,
        dirtyCount: 0,
        active: true,
      }),
      { action: "none", reason: "not_user_apply" },
    );
  }
  assert.deepEqual(
    decidePostUpdateRelaunch({
      trigger: "user_apply",
      snapshot: errorSnap,
      hasRelaunchBridge: true,
      dirtyCount: 0,
      active: true,
    }),
    { action: "none", reason: "not_restart_required" },
  );
  assert.deepEqual(
    decidePostUpdateRelaunch({
      trigger: "user_apply",
      snapshot: restartSnap,
      hasRelaunchBridge: true,
      dirtyCount: 0,
      active: false,
    }),
    { action: "none", reason: "stale_or_unmounted" },
  );

  // 2. Happy path: user-initiated applyUpdate succeeds -> marks relaunch busy immediately, waits delay, then invokes relaunchApp().
  {
    const timers = createFakeTimers();
    let updateBusy = "apply";
    const feedbacks = [];
    let relaunchCalls = 0;

    const handle = completeApplyUpdateWithAutoRelaunch({
      trigger: "user_apply",
      snapshot: restartSnap,
      delayMs: 500,
      isActive: () => true,
      getDirtyCount: () => 0,
      isSettingsBusy: () => false,
      getRelaunchApp: () => async () => {
        relaunchCalls += 1;
        return true;
      },
      setBusyRelaunching: () => {
        updateBusy = "relaunch";
      },
      clearBusyRelaunching: () => {
        updateBusy = null;
      },
      setFeedback: (fb) => feedbacks.push(fb),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });

    assert.ok(handle, "expected armed auto-relaunch handle");
    assert.equal(updateBusy, "relaunch");
    assert.deepEqual(feedbacks, [{ ok: true, text: "更新已完成，正在自动重启生效…" }]);
    assert.equal(relaunchCalls, 0, "must wait visible feedback window before invoking relaunchApp");
    assert.equal(timers.active.size, 1);
    assert.equal(Array.from(timers.active.values())[0].ms, 500);

    timers.fireAll();
    const outcome = await handle.done;
    assert.equal(outcome, "relaunched");
    assert.equal(relaunchCalls, 1);
    assert.equal(updateBusy, "relaunch");
    assert.equal(timers.active.size, 0);
  }

  // 3. Browser mode (no relaunchApp bridge) -> never schedules auto-relaunch, falls back to manual notice.
  {
    const timers = createFakeTimers();
    let updateBusy = "apply";
    const feedbacks = [];
    const handle = completeApplyUpdateWithAutoRelaunch({
      trigger: "user_apply",
      snapshot: restartSnap,
      isActive: () => true,
      getDirtyCount: () => 0,
      getRelaunchApp: () => undefined,
      setBusyRelaunching: () => {
        updateBusy = "relaunch";
      },
      clearBusyRelaunching: () => {
        updateBusy = null;
      },
      setFeedback: (fb) => feedbacks.push(fb),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    assert.equal(handle, null);
    assert.equal(updateBusy, "apply", "apply finally block clears busy back to null without relaunch lock");
    assert.equal(timers.active.size, 0);
    assert.equal(feedbacks.length, 1);
    assert.equal(feedbacks[0].ok, true);
    assert.match(feedbacks[0].text, /浏览器模式/);
  }

  // 4. Dirty settings draft at completion -> never auto-relaunch, prompt user to save/reset.
  {
    const timers = createFakeTimers();
    let updateBusy = "apply";
    let relaunchCalls = 0;
    const feedbacks = [];
    const handle = completeApplyUpdateWithAutoRelaunch({
      trigger: "user_apply",
      snapshot: restartSnap,
      isActive: () => true,
      getDirtyCount: () => 2,
      getRelaunchApp: () => async () => {
        relaunchCalls += 1;
        return true;
      },
      setBusyRelaunching: () => {
        updateBusy = "relaunch";
      },
      clearBusyRelaunching: () => {
        updateBusy = null;
      },
      setFeedback: (fb) => feedbacks.push(fb),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    assert.equal(handle, null);
    assert.equal(updateBusy, "apply");
    assert.equal(relaunchCalls, 0);
    assert.equal(timers.active.size, 0);
    assert.equal(feedbacks.length, 1);
    assert.equal(feedbacks[0].ok, false);
    assert.match(feedbacks[0].text, /未保存的设置更改/);
    assert.match(feedbacks[0].text, /立即重启生效/);
  }

  // 4b. Settings edited DURING the visible delay window -> aborts relaunch, clears busy, shows fallback.
  {
    const timers = createFakeTimers();
    let dirtyCount = 0;
    let updateBusy = "apply";
    let relaunchCalls = 0;
    const feedbacks = [];
    const handle = completeApplyUpdateWithAutoRelaunch({
      trigger: "user_apply",
      snapshot: restartSnap,
      isActive: () => true,
      getDirtyCount: () => dirtyCount,
      getRelaunchApp: () => async () => {
        relaunchCalls += 1;
        return true;
      },
      setBusyRelaunching: () => {
        updateBusy = "relaunch";
      },
      clearBusyRelaunching: () => {
        updateBusy = null;
      },
      setFeedback: (fb) => feedbacks.push(fb),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    assert.ok(handle);
    assert.equal(updateBusy, "relaunch");
    dirtyCount = 1;
    timers.fireAll();
    const outcome = await handle.done;
    assert.equal(outcome, "fallback_dirty_settings");
    assert.equal(relaunchCalls, 0);
    assert.equal(updateBusy, null);
    assert.equal(feedbacks.at(-1).ok, false);
    assert.match(feedbacks.at(-1).text, /未保存的设置更改/);
    assert.equal(timers.active.size, 0);
  }

  // 4c. Active voice model download (at completion OR starting during delay window) blocks auto-relaunch cleanly.
  {
    const timers = createFakeTimers();
    let relaunchCalls = 0;
    const feedbacks = [];
    const handle = completeApplyUpdateWithAutoRelaunch({
      trigger: "user_apply",
      snapshot: restartSnap,
      isActive: () => true,
      getDirtyCount: () => 0,
      isVoiceDownloadActive: () => true,
      isVoiceDownloadStatusKnown: () => true,
      getRelaunchApp: () => async () => {
        relaunchCalls += 1;
        return true;
      },
      setBusyRelaunching: () => {},
      clearBusyRelaunching: () => {},
      setFeedback: (fb) => feedbacks.push(fb),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    assert.equal(handle, null);
    assert.equal(relaunchCalls, 0);
    assert.equal(timers.active.size, 0);
    assert.equal(feedbacks.length, 1);
    assert.equal(feedbacks[0].ok, false);
    assert.match(feedbacks[0].text, /语音模型正在下载或变更中/);
    assert.match(feedbacks[0].text, /立即重启生效/);
  }

  {
    const timers = createFakeTimers();
    let voiceDownloading = false;
    let updateBusy = "apply";
    let relaunchCalls = 0;
    const feedbacks = [];
    const handle = completeApplyUpdateWithAutoRelaunch({
      trigger: "user_apply",
      snapshot: restartSnap,
      isActive: () => true,
      getDirtyCount: () => 0,
      isVoiceDownloadActive: () => voiceDownloading,
      isVoiceDownloadStatusKnown: () => true,
      getRelaunchApp: () => async () => {
        relaunchCalls += 1;
        return true;
      },
      setBusyRelaunching: () => {
        updateBusy = "relaunch";
      },
      clearBusyRelaunching: () => {
        updateBusy = null;
      },
      setFeedback: (fb) => feedbacks.push(fb),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    assert.ok(handle);
    voiceDownloading = true;
    timers.fireAll();
    assert.equal(await handle.done, "fallback_voice_download_active");
    assert.equal(relaunchCalls, 0);
    assert.equal(updateBusy, null);
    assert.equal(feedbacks.at(-1).ok, false);
    assert.match(feedbacks.at(-1).text, /语音模型正在下载或变更中/);
    assert.equal(timers.active.size, 0);
  }

  // 4d. Unknown voice model download status (e.g. initial /api/audio/models returned 503) falls back safely to manual.
  {
    const timers = createFakeTimers();
    let updateBusy = "apply";
    let relaunchCalls = 0;
    const feedbacks = [];
    const handle = completeApplyUpdateWithAutoRelaunch({
      trigger: "user_apply",
      snapshot: restartSnap,
      isActive: () => true,
      getDirtyCount: () => 0,
      isVoiceDownloadActive: () => false,
      isVoiceDownloadStatusKnown: () => false,
      getRelaunchApp: () => async () => {
        relaunchCalls += 1;
        return true;
      },
      setBusyRelaunching: () => {
        updateBusy = "relaunch";
      },
      clearBusyRelaunching: () => {
        updateBusy = null;
      },
      setFeedback: (fb) => feedbacks.push(fb),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    assert.equal(handle, null);
    assert.equal(updateBusy, "apply");
    assert.equal(relaunchCalls, 0);
    assert.equal(timers.active.size, 0);
    assert.equal(feedbacks.length, 1);
    assert.equal(feedbacks[0].ok, false);
    assert.match(feedbacks[0].text, /暂无法确认语音模型下载状态/);
    assert.match(feedbacks[0].text, /立即重启生效/);
  }

  // 5. relaunchApp({ mode: "auto" }) returns false (e.g. task/download active or daemon status unavailable)
  //    -> clears busy, restores manual button & clear prompt.
  {
    const timers = createFakeTimers();
    let updateBusy = "apply";
    const relaunchArgs = [];
    const feedbacks = [];
    const handle = completeApplyUpdateWithAutoRelaunch({
      trigger: "user_apply",
      snapshot: restartSnap,
      isActive: () => true,
      getDirtyCount: () => 0,
      getRelaunchApp: () => async (opts) => {
        relaunchArgs.push(opts);
        return false;
      },
      setBusyRelaunching: () => {
        updateBusy = "relaunch";
      },
      clearBusyRelaunching: () => {
        updateBusy = null;
      },
      setFeedback: (fb) => feedbacks.push(fb),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    assert.ok(handle);
    timers.fireAll();
    const outcome = await handle.done;
    assert.equal(outcome, "fallback_declined");
    assert.deepEqual(relaunchArgs, [{ mode: "auto" }]);
    assert.equal(updateBusy, null);
    assert.equal(feedbacks.at(-1).ok, false);
    assert.match(feedbacks.at(-1).text, /暂无法确认后台状态/);
    assert.match(feedbacks.at(-1).text, /立即重启生效/);
    assert.equal(timers.active.size, 0);
  }

  // 6. relaunchApp() throws -> clears busy, restores manual button & error prompt.
  {
    const timers = createFakeTimers();
    let updateBusy = "apply";
    const feedbacks = [];
    const handle = completeApplyUpdateWithAutoRelaunch({
      trigger: "user_apply",
      snapshot: restartSnap,
      isActive: () => true,
      getDirtyCount: () => 0,
      getRelaunchApp: () => async () => {
        throw new Error("IPC bridge closed");
      },
      setBusyRelaunching: () => {
        updateBusy = "relaunch";
      },
      clearBusyRelaunching: () => {
        updateBusy = null;
      },
      setFeedback: (fb) => feedbacks.push(fb),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    assert.ok(handle);
    timers.fireAll();
    const outcome = await handle.done;
    assert.equal(outcome, "fallback_error");
    assert.equal(updateBusy, null);
    assert.equal(feedbacks.at(-1).ok, false);
    assert.match(feedbacks.at(-1).text, /自动重启失败/);
    assert.match(feedbacks.at(-1).text, /立即重启生效/);
    assert.equal(timers.active.size, 0);
  }

  // 7. Passive refresh / manual check receiving restart_required NEVER triggers auto-relaunch.
  for (const trigger of ["status_refresh", "manual_check"]) {
    const timers = createFakeTimers();
    let relaunchCalls = 0;
    let busyChanged = false;
    const feedbacks = [];
    const handle = completeApplyUpdateWithAutoRelaunch({
      trigger,
      snapshot: restartSnap,
      isActive: () => true,
      getDirtyCount: () => 0,
      getRelaunchApp: () => async () => {
        relaunchCalls += 1;
        return true;
      },
      setBusyRelaunching: () => {
        busyChanged = true;
      },
      clearBusyRelaunching: () => {
        busyChanged = true;
      },
      setFeedback: (fb) => feedbacks.push(fb),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    assert.equal(handle, null);
    assert.equal(timers.active.size, 0);
    assert.equal(relaunchCalls, 0);
    assert.equal(busyChanged, false);
    assert.deepEqual(feedbacks, []);
  }

  // 8. Unmount cancellation clears pending timer with zero leaks and never invokes relaunchApp().
  {
    const timers = createFakeTimers();
    let relaunchCalls = 0;
    let fallbackCalled = false;
    const handle = schedulePostUpdateAutoRelaunch({
      delayMs: 500,
      isActive: () => true,
      getDirtyCount: () => 0,
      getRelaunchApp: () => async () => {
        relaunchCalls += 1;
        return true;
      },
      onFallback: () => {
        fallbackCalled = true;
      },
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    assert.equal(timers.active.size, 1);
    handle.cancel();
    assert.equal(timers.active.size, 0, "cancel must clear pending timer immediately");
    assert.equal(await handle.done, "cancelled");
    timers.fireAll();
    assert.equal(relaunchCalls, 0);
    assert.equal(fallbackCalled, false);
  }

  // 9. Generation supersession before timer fires AND while relaunchApp() is in flight prevents stale actions.
  {
    const timers = createFakeTimers();
    let gen = 1;
    const myGen = 1;
    let relaunchCalls = 0;
    let fallbackCalled = false;
    const handle = schedulePostUpdateAutoRelaunch({
      delayMs: 500,
      isActive: () => gen === myGen,
      getDirtyCount: () => 0,
      getRelaunchApp: () => async () => {
        relaunchCalls += 1;
        return true;
      },
      onFallback: () => {
        fallbackCalled = true;
      },
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    gen = 2; // superseded by newer request generation
    timers.fireAll();
    assert.equal(await handle.done, "cancelled");
    assert.equal(relaunchCalls, 0);
    assert.equal(fallbackCalled, false);
    assert.equal(timers.active.size, 0);
  }

  {
    const timers = createFakeTimers();
    let active = true;
    let resolveRelaunch;
    let fallbackCalled = false;
    const handle = schedulePostUpdateAutoRelaunch({
      delayMs: 500,
      isActive: () => active,
      getDirtyCount: () => 0,
      getRelaunchApp: () => () =>
        new Promise((resolve) => {
          resolveRelaunch = resolve;
        }),
      onFallback: () => {
        fallbackCalled = true;
      },
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    timers.fireAll();
    active = false; // unmounted while relaunch IPC is in flight
    resolveRelaunch(false);
    assert.equal(await handle.done, "cancelled");
    assert.equal(fallbackCalled, false, "unmounted component must not receive late fallback state updates");
  }

  // 10. Non-restart_required user_apply (e.g. already up_to_date) sets message and does NOT auto-relaunch.
  {
    const timers = createFakeTimers();
    let relaunchCalls = 0;
    let busyChanged = false;
    const feedbacks = [];
    const handle = completeApplyUpdateWithAutoRelaunch({
      trigger: "user_apply",
      snapshot: upToDateSnap,
      isActive: () => true,
      getDirtyCount: () => 0,
      getRelaunchApp: () => async () => {
        relaunchCalls += 1;
        return true;
      },
      setBusyRelaunching: () => {
        busyChanged = true;
      },
      clearBusyRelaunching: () => {
        busyChanged = true;
      },
      setFeedback: (fb) => feedbacks.push(fb),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    assert.equal(handle, null);
    assert.equal(timers.active.size, 0);
    assert.equal(relaunchCalls, 0);
    assert.equal(busyChanged, false);
    assert.deepEqual(feedbacks, [{ ok: true, text: "当前已是最新版本。" }]);
  }

  // 11. Settings busy (e.g. save in flight) at completion or during delay window falls back safely.
  {
    const timers = createFakeTimers();
    let settingsBusy = false;
    let updateBusy = "apply";
    let relaunchCalls = 0;
    const feedbacks = [];
    const handle = completeApplyUpdateWithAutoRelaunch({
      trigger: "user_apply",
      snapshot: restartSnap,
      isActive: () => true,
      getDirtyCount: () => 0,
      isSettingsBusy: () => settingsBusy,
      getRelaunchApp: () => async () => {
        relaunchCalls += 1;
        return true;
      },
      setBusyRelaunching: () => {
        updateBusy = "relaunch";
      },
      clearBusyRelaunching: () => {
        updateBusy = null;
      },
      setFeedback: (fb) => feedbacks.push(fb),
      setTimer: timers.setTimer,
      clearTimer: timers.clearTimer,
    });
    assert.ok(handle);
    settingsBusy = true;
    timers.fireAll();
    assert.equal(await handle.done, "fallback_settings_busy");
    assert.equal(relaunchCalls, 0);
    assert.equal(updateBusy, null);
    assert.match(feedbacks.at(-1).text, /立即重启生效/);
    assert.equal(timers.active.size, 0);
  }

  // 12. Static wiring audit of SettingsApp.tsx: auto-relaunch only wired in applyUpdate + cleaned up on unmount.
  {
    const settingsTsx = fs.readFileSync(
      path.resolve(import.meta.dirname, "../src/settings/SettingsApp.tsx"),
      "utf8",
    );
    assert.ok(settingsTsx.includes("completeApplyUpdateWithAutoRelaunch"));
    assert.ok(settingsTsx.includes("const restartRequired = isUpdateRestartRequired(updateStatus);"));
    assert.ok(settingsTsx.includes('trigger: "user_apply"'));
    assert.ok(settingsTsx.includes("autoRelaunchHandleRef"));
    assert.ok(settingsTsx.includes("cancelAutoRelaunch()"));
    assert.ok(settingsTsx.includes("voiceModelsLoadedRef.current = voiceModelsOverview !== null;"));
    assert.ok(
      settingsTsx.includes(
        "voiceDownloadActiveRef.current = isVoiceModelDownloadActive(voiceModelsOverview?.download);",
      ),
    );
    assert.ok(settingsTsx.includes("isVoiceDownloadActive:"));
    assert.ok(settingsTsx.includes("isVoiceDownloadStatusKnown: () => voiceModelsLoadedRef.current"));
    assert.ok(
      settingsTsx.includes("语音模型正在下载或变更中，请等待完成或取消后再重启。"),
    );
    assert.ok(
      settingsTsx.includes("语音模型正在下载或变更中，请等待完成或取消后再更新或重启。"),
    );
    assert.ok(
      settingsTsx.includes(
        "!voiceDownloadActive &&\n      voiceModelActionBusy === null",
      ),
    );
    // Manual relaunch fallback button remains rendered on restartRequired and guarded by voice download / dirty / busy.
    assert.ok(settingsTsx.includes("{restartRequired && ("));
    assert.ok(settingsTsx.includes("onClick={() => void relaunchForUpdate()}"));
    // Verify refreshUpdateStatus and checkUpdates do not invoke completeApplyUpdateWithAutoRelaunch.
    const applyStart = settingsTsx.indexOf("const applyUpdate = async () =>");
    const relaunchStart = settingsTsx.indexOf("const relaunchForUpdate = async () =>");
    const callPos = settingsTsx.indexOf("completeApplyUpdateWithAutoRelaunch(");
    assert.ok(applyStart > 0 && relaunchStart > applyStart);
    assert.ok(
      callPos > applyStart && callPos < relaunchStart,
      "completeApplyUpdateWithAutoRelaunch must only be invoked inside applyUpdate",
    );
    assert.equal(
      settingsTsx.indexOf("completeApplyUpdateWithAutoRelaunch(", callPos + 1),
      -1,
      "completeApplyUpdateWithAutoRelaunch must not be invoked outside applyUpdate",
    );
  }
});

test("issue #1: hudPassthrough pure helpers cover rects, fallback, zoom, negative multi-display coords, and safety gates", () => {
  assert.equal(HUD_HOVER_POLL_MS > 0 && HUD_HOVER_POLL_MS <= 60, true);
  assert.equal(HUD_POINTER_HIT_PAD_PX, 4);

  const bounds = { x: 1058, y: 560, width: 392, height: 300 };
  const pillRect = { left: 310, top: 256, right: 386, bottom: 294 };
  const sheetRect = { left: 10, top: 180, right: 386, bottom: 248 };
  const toastRect = { left: 10, top: 120, right: 386, bottom: 168 };

  // 1) Collapsed pill vs transparent canvas vs outside bounds.
  assert.equal(
    decideHudIgnoreMouse({
      cursor: { x: bounds.x + 350, y: bounds.y + 275 },
      bounds,
      interactiveRects: [pillRect],
    }),
    false,
  );
  // Inside 4px entry halo around pill.
  assert.equal(
    decideHudIgnoreMouse({
      cursor: { x: bounds.x + 306, y: bounds.y + 275 },
      bounds,
      interactiveRects: [pillRect],
    }),
    false,
  );
  // Transparent canvas area inside 392x300 window stays click-through.
  assert.equal(
    decideHudIgnoreMouse({
      cursor: { x: bounds.x + 120, y: bounds.y + 40 },
      bounds,
      interactiveRects: [pillRect],
    }),
    true,
  );
  assert.equal(
    decideHudIgnoreMouse({
      cursor: { x: bounds.x + 305, y: bounds.y + 275 },
      bounds,
      interactiveRects: [pillRect],
    }),
    true,
  );
  // Outside HUD window bounds ALWAYS stays click-through (even within padPx of edge).
  assert.equal(
    decideHudIgnoreMouse({
      cursor: { x: bounds.x + bounds.width + 1, y: bounds.y + 275 },
      bounds,
      interactiveRects: [{ left: 310, top: 256, right: 392, bottom: 300 }],
    }),
    true,
  );
  assert.equal(
    decideHudIgnoreMouse({
      cursor: { x: 100, y: 100 },
      bounds,
      interactiveRects: [pillRect],
    }),
    true,
  );

  // 2) Expanded union of sheet + toast + pill: hits each surface, passes through empty top area & gaps.
  const multiRects = [toastRect, sheetRect, pillRect];
  assert.equal(
    decideHudIgnoreMouse({ cursor: { x: bounds.x + 200, y: bounds.y + 140 }, bounds, interactiveRects: multiRects }),
    false,
  );
  assert.equal(
    decideHudIgnoreMouse({ cursor: { x: bounds.x + 200, y: bounds.y + 210 }, bounds, interactiveRects: multiRects }),
    false,
  );
  assert.equal(
    decideHudIgnoreMouse({ cursor: { x: bounds.x + 350, y: bounds.y + 275 }, bounds, interactiveRects: multiRects }),
    false,
  );
  // Empty canvas above toast remains click-through.
  assert.equal(
    decideHudIgnoreMouse({ cursor: { x: bounds.x + 200, y: bounds.y + 50 }, bounds, interactiveRects: multiRects }),
    true,
  );
  // Gap between toast (bottom 168 + 4 = 172) and sheet (top 180 - 4 = 176) at y=174 stays click-through.
  assert.equal(
    decideHudIgnoreMouse({ cursor: { x: bounds.x + 200, y: bounds.y + 174 }, bounds, interactiveRects: multiRects }),
    true,
  );

  // 3) Startup fallback bottom-right rect before renderer reports rects (`interactiveRects === null`).
  assert.deepEqual(buildFallbackHudRect(bounds, 96, 50), {
    left: 296,
    top: 250,
    right: 392,
    bottom: 300,
  });
  assert.equal(
    decideHudIgnoreMouse({
      cursor: { x: bounds.x + 350, y: bounds.y + 275 },
      bounds,
      interactiveRects: null,
      contentW: 96,
      contentH: 50,
    }),
    false,
  );
  assert.equal(
    decideHudIgnoreMouse({
      cursor: { x: bounds.x + 120, y: bounds.y + 40 },
      bounds,
      interactiveRects: null,
      contentW: 96,
      contentH: 50,
    }),
    true,
  );

  // 4) Negative / secondary display coordinates (macOS display left of or above primary).
  const negBounds = { x: -1920, y: -400, width: 392, height: 300 };
  const negLocal = cursorToHudLocalPoint({ x: -1920 + 350, y: -400 + 275 }, negBounds);
  assert.deepEqual(negLocal, { localX: 350, localY: 275, insideBounds: true });
  assert.equal(
    decideHudIgnoreMouse({
      cursor: { x: -1920 + 350, y: -400 + 275 },
      bounds: negBounds,
      interactiveRects: [pillRect],
    }),
    false,
  );
  assert.equal(
    decideHudIgnoreMouse({
      cursor: { x: -1920 + 60, y: -400 + 40 },
      bounds: negBounds,
      interactiveRects: [pillRect],
    }),
    true,
  );
  assert.equal(
    decideHudIgnoreMouse({
      cursor: { x: -1921, y: -400 + 275 },
      bounds: negBounds,
      interactiveRects: [pillRect],
    }),
    true,
  );

  // 5) Zoom factor scaling and malformed / NaN / negative-size rects safely ignored.
  assert.equal(normalizeZoomFactor(1.25), 1.25);
  assert.equal(normalizeZoomFactor(0), 1);
  assert.equal(normalizeZoomFactor(-2), 1);
  assert.equal(normalizeZoomFactor(Number.NaN), 1);

  const mixedRaw = [
    null,
    "bad",
    { left: Number.NaN, top: 0, right: 100, bottom: 50 },
    { left: 0, top: Number.POSITIVE_INFINITY, right: 100, bottom: 50 },
    { left: 200, top: 200, right: 100, bottom: 250 }, // negative width
    { left: 100, top: 250, right: 200, bottom: 200 }, // negative height
    { left: 100, top: 100, right: 100, bottom: 150 }, // zero width
    { left: 200, top: 200, right: 260, bottom: 230 }, // valid CSS rect
  ];
  const scaled = sanitizeInteractiveRects(mixedRaw, 1.25);
  assert.deepEqual(scaled, [{ left: 250, top: 250, right: 325, bottom: 287.5 }]);
  assert.equal(
    decideHudIgnoreMouse({
      cursor: { x: bounds.x + 280, y: bounds.y + 265 },
      bounds,
      interactiveRects: mixedRaw,
      zoomFactor: 1.25,
    }),
    false,
  );
  // Original unscaled CSS position (210, 210) is NOT hit when zoomed to 1.25x.
  assert.equal(
    decideHudIgnoreMouse({
      cursor: { x: bounds.x + 210, y: bounds.y + 210 },
      bounds,
      interactiveRects: mixedRaw,
      zoomFactor: 1.25,
    }),
    true,
  );
  // All-malformed rects safely stay click-through without throwing.
  assert.equal(
    decideHudIgnoreMouse({
      cursor: { x: bounds.x + 350, y: bounds.y + 275 },
      bounds,
      interactiveRects: mixedRaw.slice(0, 7),
    }),
    true,
  );
  assert.equal(isPointInInteractiveRects(Number.NaN, 275, [pillRect]), false);

  // 6) Hidden, minimized, or destroyed HUD stays click-through even if cursor or pointer lock is active.
  for (const gate of [
    { hudVisible: false },
    { hudMinimized: true },
    { hudDestroyed: true },
  ]) {
    assert.equal(
      decideHudIgnoreMouse({
        ...gate,
        pointerActive: true,
        menuOpen: true,
        cursor: { x: bounds.x + 350, y: bounds.y + 275 },
        bounds,
        interactiveRects: [pillRect],
      }),
      true,
    );
  }

  // 7) Active drag / pointer-down or open context menu keeps HUD interactive even when cursor leaves rect.
  assert.equal(
    decideHudIgnoreMouse({
      pointerActive: true,
      cursor: { x: 10, y: 10 },
      bounds,
      interactiveRects: [pillRect],
    }),
    false,
  );
  assert.equal(
    decideHudIgnoreMouse({
      menuOpen: true,
      cursor: { x: 10, y: 10 },
      bounds,
      interactiveRects: [pillRect],
    }),
    false,
  );

  // 8) Renderer rect normalization + serialization helper deduplicates subpixel jitter cleanly.
  const norm = normalizeReportedHudRects([
    { left: 310.4, top: 256.8, right: 385.2, bottom: 293.1 },
    { left: 0, top: 0, right: 0, bottom: 0 },
    { left: Number.NaN, top: 10, right: 50, bottom: 50 },
  ]);
  assert.deepEqual(norm, [{ left: 310, top: 256, right: 386, bottom: 294 }]);
  assert.equal(serializeHudInteractiveRects(norm), "310,256,386,294");
});

test("issue #1: macOS HUD main-process cursor poller enables capsule clicks without losing transparent click-through or leaking timers", async () => {
  const {
    handlers,
    hudWin,
    trace,
    appEvents,
    getMenuCallback,
    setCursorPoint,
    tickIntervals,
    activeIntervalCount,
    makeIpcEvent,
  } = await bootMainShell({
    displays: [
      { workArea: { x: 0, y: 25, width: 1470, height: 855 } },
      { workArea: { x: -1920, y: -200, width: 1920, height: 1080 } },
    ],
  });

  const ev = makeIpcEvent(hudWin);
  const badEv = { sender: {}, senderFrame: hudWin.webContents.mainFrame };

  // Poller starts on macOS fixed canvas.
  assert.equal(activeIntervalCount(), 1);
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);

  // 1) Before React reports rects, bottom-right fallback rect makes collapsed capsule clickable immediately!
  trace.length = 0;
  setCursorPoint({ x: hudWin.bounds.x + 350, y: hudWin.bounds.y + 275 });
  tickIntervals();
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", false, false]]);

  // Repeated ticks at same cursor position are deduplicated (zero redundant IPC/OS calls).
  trace.length = 0;
  tickIntervals(3);
  assert.deepEqual(trace, []);

  // Moving into transparent upper-left canvas immediately restores click-through.
  setCursorPoint({ x: hudWin.bounds.x + 120, y: hudWin.bounds.y + 40 });
  tickIntervals();
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);

  // 2) Renderer reports exact interactive rects via `hud:set-interactive-rects`.
  // Unauthorized sender and malformed non-array payloads are ignored.
  trace.length = 0;
  handlers["hud:set-interactive-rects"](badEv, [{ left: 0, top: 0, right: 392, bottom: 300 }]);
  handlers["hud:set-interactive-rects"](ev, "not-an-array");
  assert.deepEqual(trace, []);

  // Valid rects trigger immediate re-evaluation (no wait for next timer tick).
  const expandedRects = [
    { left: 10, top: 180, right: 386, bottom: 248 }, // sheet
    { left: 10, top: 250, right: 386, bottom: 294 }, // expanded pill
  ];
  setCursorPoint({ x: hudWin.bounds.x + 120, y: hudWin.bounds.y + 210 });
  handlers["hud:set-interactive-rects"](ev, expandedRects);
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", false, false]]);

  // Transparent area above expanded sheet remains click-through even while expanded/focusable!
  handlers["hud:set-layout-async"](ev, {
    expanded: true,
    width: 392,
    height: 120,
    focus: true,
    epoch: 1,
  });
  trace.length = 0;
  setCursorPoint({ x: hudWin.bounds.x + 120, y: hudWin.bounds.y + 40 });
  tickIntervals();
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);

  // 3) Zoom factor scaling (1.25x): CSS rect [200..260, 200..230] maps to DIP [250..325, 250..287.5].
  hudWin.webContents.setZoomFactor(1.25);
  handlers["hud:set-interactive-rects"](ev, [{ left: 200, top: 200, right: 260, bottom: 230 }]);
  trace.length = 0;
  setCursorPoint({ x: hudWin.bounds.x + 280, y: hudWin.bounds.y + 265 });
  tickIntervals();
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", false, false]]);
  trace.length = 0;
  setCursorPoint({ x: hudWin.bounds.x + 210, y: hudWin.bounds.y + 210 });
  tickIntervals();
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);
  hudWin.webContents.setZoomFactor(1);

  // 4) Pointer-down / drag lock keeps HUD interactive even if cursor races ahead of the pill.
  handlers["hud:set-interactive-rects"](ev, [{ left: 310, top: 256, right: 386, bottom: 294 }]);
  setCursorPoint({ x: hudWin.bounds.x + 350, y: hudWin.bounds.y + 275 });
  tickIntervals();
  trace.length = 0;
  handlers["hud:set-pointer-active"](badEv, true); // unauthorized ignored
  handlers["hud:set-pointer-active"](ev, true);
  setCursorPoint({ x: hudWin.bounds.x + 50, y: hudWin.bounds.y + 50 }); // cursor raced ahead
  tickIntervals(2);
  assert.deepEqual(trace, []); // did NOT drop click-through mid-drag!
  handlers["hud:set-pointer-active"](ev, false);
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);

  // Window blur also clears pointerActive lock defensively.
  handlers["hud:set-pointer-active"](ev, true);
  trace.length = 0;
  hudWin._winEvents.blur?.();
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);

  // 5) Open native context menu keeps HUD interactive during menu hover, then re-evaluates on dismiss.
  setCursorPoint({ x: hudWin.bounds.x + 350, y: hudWin.bounds.y + 275 });
  tickIntervals();
  trace.length = 0;
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  setCursorPoint({ x: 50, y: 50 }); // cursor moved to menu item outside HUD
  tickIntervals(2);
  assert.deepEqual(trace, []); // stays non-passthrough while menu open
  getMenuCallback()?.();
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);

  // 6) Multi-monitor negative display coordinates (both X < 0 and Y < 0) work accurately.
  handlers["hud:set-layout-async"](ev, {
    expanded: false,
    width: 96,
    height: 50,
    releaseFocus: true,
    epoch: 2,
  });
  handlers["hud:move-by"](ev, { dx: -2000, dy: -200 });
  handlers["hud:move-by"](ev, { dx: 0, dy: -800 });
  assert.ok(hudWin.bounds.x < 0, `expected negative display x, got ${hudWin.bounds.x}`);
  assert.ok(hudWin.bounds.y < 0, `expected negative display y, got ${hudWin.bounds.y}`);
  trace.length = 0;
  setCursorPoint({ x: hudWin.bounds.x + 350, y: hudWin.bounds.y + 275 });
  tickIntervals();
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", false, false]]);
  trace.length = 0;
  setCursorPoint({ x: hudWin.bounds.x + 100, y: hudWin.bounds.y + 40 });
  tickIntervals();
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);

  // 7) Hidden / minimized HUD stays click-through without crashing.
  setCursorPoint({ x: hudWin.bounds.x + 350, y: hudWin.bounds.y + 275 });
  tickIntervals();
  trace.length = 0;
  hudWin.minimized = true;
  tickIntervals();
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);
  hudWin.minimized = false;
  tickIntervals();
  trace.length = 0;
  hudWin.visible = false;
  hudWin._winEvents.hide?.();
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);

  // 8) Deterministic timer cleanup on window close AND app before-quit (zero leaked timers).
  hudWin._winEvents.closed?.();
  assert.equal(activeIntervalCount(), 0);
  // Recreate via activate, then verify before-quit also stops the timer cleanly.
  appEvents.activate?.();
  assert.equal(activeIntervalCount(), 1);
  appEvents["before-quit"]?.();
  assert.equal(activeIntervalCount(), 0);
});

test("issue #1: non-macOS shell starts zero HUD hover timers and preload/HudApp avoid renderer fighting", async () => {
  const { activeIntervalCount } = await bootMainShell({
    platform: "linux",
    supportsClickThrough: true,
    displays: [{ workArea: { x: 0, y: 0, width: 1920, height: 1080 } }],
  });
  assert.equal(activeIntervalCount(), 0);

  const preloadSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../electron/preload.cjs"),
    "utf8",
  );
  assert.ok(preloadSrc.includes('setHudInteractiveRects: (rects) => ipcRenderer.send("hud:set-interactive-rects", rects)'));
  assert.ok(preloadSrc.includes('if (typeof active === "boolean") ipcRenderer.send("hud:set-pointer-active", active)'));

  const hudTsx = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/HudApp.tsx"),
    "utf8",
  );
  assert.ok(hudTsx.includes("if (!desktop?.setHudIgnoreMouse || desktop.setHudInteractiveRects) return;"));
  assert.ok(hudTsx.includes("desktop.setHudInteractiveRects(normalized)"));
  assert.ok(hudTsx.includes("desktop.setHudPointerActive(next)"));
  assert.ok(hudTsx.includes("desktop.setHudPointerActive?.(false)"));
  assert.ok(hudTsx.includes("e?.stopPropagation()"));
});

test("issue #1 hardening: renderer crash/reload, menu sequence/throw safety, and strict primitive IPC validation", async () => {
  // 1) Strict primitive validation rejects null/string/object coercion without throwing TypeError.
  const hostileObj = { toString: 0 };
  assert.deepEqual(
    sanitizeInteractiveRects([
      { left: null, top: null, right: "392", bottom: "300" },
      { left: hostileObj, top: 0, right: 100, bottom: 100 },
      { left: 300, top: 250, right: 390, bottom: 298 },
    ]),
    [{ left: 300, top: 250, right: 390, bottom: 298 }],
  );
  assert.equal(cursorToHudLocalPoint({ x: hostileObj, y: 10 }, { x: 0, y: 0, width: 392, height: 300 }), null);
  assert.equal(normalizeZoomFactor("2"), 1);

  const { handlers, hudWin, trace, setCursorPoint, tickIntervals, getMenuCallback, makeIpcEvent } =
    await bootMainShell({
      displays: [{ workArea: { x: 0, y: 25, width: 1470, height: 855 } }],
      initialCursor: { x: 20, y: 40 },
    });
  const ev = makeIpcEvent(hudWin);
  handlers["hud:set-interactive-rects"](ev, [{ left: 300, top: 250, right: 388, bottom: 296 }]);

  // 2) String "false" does not coerce to boolean true, and all-malformed non-empty batch keeps last valid rects.
  trace.length = 0;
  handlers["hud:set-pointer-active"](ev, "false");
  handlers["hud:set-interactive-rects"](ev, [
    { left: null, top: null, right: "392", bottom: "300" },
    { left: hostileObj, top: 0, right: 10, bottom: 10 },
  ]);
  setCursorPoint({ x: hudWin.bounds.x + 20, y: hudWin.bounds.y + 20 });
  tickIntervals();
  assert.deepEqual(trace, []); // transparent blank remains click-through
  setCursorPoint({ x: hudWin.bounds.x + 340, y: hudWin.bounds.y + 275 });
  tickIntervals();
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", false, false]]); // valid capsule rect preserved

  // 3) Renderer crash (`render-process-gone`) and main-frame reload (`did-start-navigation`) clear stuck drag lock.
  handlers["hud:set-pointer-active"](ev, true);
  setCursorPoint({ x: hudWin.bounds.x + 20, y: hudWin.bounds.y + 20 });
  tickIntervals();
  trace.length = 0;
  hudWin._wcEvents["render-process-gone"]?.();
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);

  handlers["hud:set-pointer-active"](ev, true);
  trace.length = 0;
  // Subframe or in-place navigation must NOT clear active drag lock; main-frame reload MUST clear it.
  hudWin._wcEvents["did-start-navigation"]?.({}, "http://127.0.0.1:8000/hud.html#hash", true, true);
  hudWin._wcEvents["did-start-navigation"]?.({}, "http://127.0.0.1:8000/sub", false, false);
  assert.deepEqual(trace, []);
  hudWin._wcEvents["did-start-navigation"]?.({}, "http://127.0.0.1:8000/hud.html", false, true);
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);

  // 4) Stale menu callback from an earlier `hud:show-menu` cannot clear a newer menu's open guard.
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  const firstMenuCb = getMenuCallback();
  handlers["hud:show-menu"](ev, { recording: false, active: false });
  const secondMenuCb = getMenuCallback();
  trace.length = 0;
  firstMenuCb?.(); // stale callback ignored
  tickIntervals();
  assert.deepEqual(trace, []); // still non-passthrough while second menu is open
  secondMenuCb?.(); // current callback restores click-through
  assert.deepEqual(trace, [["hud.setIgnoreMouseEvents", true, true]]);
});

test("voiceHotkey: strict single-key-only CJS & TS grammar, defaults, and single-modifier classification match identically", () => {
  const {
    DEFAULT_VOICE_HOTKEY_MAC,
    DEFAULT_VOICE_HOTKEY_OTHER,
    EMERGENCY_STOP_ACCELERATOR,
    getDefaultVoiceHotkey: cjsGetDefault,
    isSingleModifierVoiceHotkey: cjsIsSingleModifier,
    normalizeVoiceHotkey: cjsNormalize,
  } = voiceHotkeyCjs;

  assert.equal(DEFAULT_VOICE_HOTKEY_MAC, "RightOption");
  assert.equal(DEFAULT_VOICE_HOTKEY_OTHER, "F5");
  assert.equal(TS_DEFAULT_VOICE_HOTKEY_MAC, DEFAULT_VOICE_HOTKEY_MAC);
  assert.equal(TS_DEFAULT_VOICE_HOTKEY_OTHER, DEFAULT_VOICE_HOTKEY_OTHER);
  assert.equal(SETTINGS_DEFAULT_VOICE_HOTKEY_MAC, DEFAULT_VOICE_HOTKEY_MAC);
  assert.equal(SETTINGS_DEFAULT_VOICE_HOTKEY_OTHER, DEFAULT_VOICE_HOTKEY_OTHER);
  assert.equal(EMERGENCY_STOP_ACCELERATOR, "CommandOrControl+Shift+Escape");
  assert.equal(TS_EMERGENCY_STOP_ACCELERATOR, EMERGENCY_STOP_ACCELERATOR);

  for (const [plat, expected] of [
    ["darwin", "RightOption"],
    ["MacIntel", "RightOption"],
    ["linux", "F5"],
    ["win32", "F5"],
    ["", "F5"],
  ]) {
    assert.equal(cjsGetDefault(plat), expected);
    assert.equal(tsGetDefaultVoiceHotkey(plat), expected);
    assert.equal(settingsGetDefaultVoiceHotkey(plat), expected);
  }

  const validCases = [
    ["", ""],
    ["   ", ""],
    ["RightOption", "RightOption"],
    ["altright", "RightOption"],
    ["optionright", "RightOption"],
    ["leftoption", "LeftOption"],
    ["altleft", "LeftOption"],
    ["metaright", "RightCommand"],
    ["cmdleft", "LeftCommand"],
    ["ctrlright", "RightControl"],
    ["controlleft", "LeftControl"],
    ["shiftright", "RightShift"],
    ["shiftleft", "LeftShift"],
    ["capslock", "CapsLock"],
    ["fn", "Fn"],
    ["globe", "Fn"],
    ["f5", "F5"],
    ["F24", "F24"],
    ["`", "`"],
    ["space", "Space"],
    ["k", "K"],
    ["enter", "Return"],
    ["num0", "num0"],
    ["volumeup", "VolumeUp"],
    ["plus", "Plus"],
  ];
  for (const [raw, expected] of validCases) {
    const cjsRes = cjsNormalize(raw);
    const tsRes = tsNormalizeVoiceHotkey(raw);
    assert.equal(cjsRes.ok, true, `CJS expected valid for ${raw}: ${cjsRes.error}`);
    assert.equal(tsRes.ok, true, `TS expected valid for ${raw}: ${tsRes.error}`);
    assert.equal(cjsRes.accelerator, expected);
    assert.equal(tsRes.accelerator, expected);
  }

  // Strictly reject ALL multi-key combos, ambiguous modifiers, Escape, and malformed keys.
  const invalidCases = [
    123,
    null,
    "CommandOrControl+Shift+M",
    "Alt+Space",
    "Alt+M",
    "Ctrl+Space",
    "Shift+F5",
    "RightOption+M",
    "Alt",
    "Option",
    "Command",
    "Control",
    "Shift",
    "Super",
    "Meta",
    "Escape",
    "Esc",
    "CommandOrControl+Shift+Escape",
    "Ctrl++",
    "+",
    "F0",
    "F25",
    "UnknownKey",
  ];
  for (const bad of invalidCases) {
    const cjsRes = cjsNormalize(bad);
    const tsRes = tsNormalizeVoiceHotkey(bad);
    assert.equal(cjsRes.ok, false, `CJS expected invalid for ${String(bad)}`);
    assert.equal(tsRes.ok, false, `TS expected invalid for ${String(bad)}`);
    assert.ok(cjsRes.error.length > 0);
    assert.ok(tsRes.error.length > 0);
  }

  for (const [key, isMod] of [
    ["RightOption", true],
    ["LeftOption", true],
    ["RightCommand", true],
    ["CapsLock", true],
    ["Fn", true],
    ["F5", false],
    ["Space", false],
    ["`", false],
    ["K", false],
    ["", false],
  ]) {
    assert.equal(cjsIsSingleModifier(key), isMod, `CJS single-modifier check for ${key}`);
    assert.equal(tsIsSingleModifierVoiceHotkey(key), isMod, `TS single-modifier check for ${key}`);
  }
});

test("voiceHotkey: single-key recorder classification handles RightOption tap, CapsLock, regular keys, combo rejection, and display formatting", () => {
  const makeEv = (overrides) => ({
    key: "",
    code: "",
    metaKey: false,
    ctrlKey: false,
    altKey: false,
    shiftKey: false,
    ...overrides,
  });

  // 1) RightOption tap: pending on keydown, committed on matching keyup.
  const optDown = classifyRecorderKeyDown(
    makeEv({ code: "AltRight", key: "Alt", altKey: true }),
    "darwin",
  );
  assert.deepEqual(optDown, { kind: "modifier_pending", key: "RightOption", label: "右 ⌥" });
  assert.deepEqual(
    classifyRecorderKeyUp({ code: "AltRight", key: "Alt" }, optDown.key),
    { kind: "key", key: "RightOption" },
  );
  assert.deepEqual(
    classifyRecorderKeyUp({ code: "AltLeft", key: "Alt" }, optDown.key),
    { kind: "ignore" },
  );

  // 2) Combo presses are cleanly rejected with concise Chinese hint.
  const optM = classifyRecorderKeyDown(
    makeEv({ code: "KeyM", key: "µ", altKey: true }),
    "darwin",
  );
  assert.equal(optM.kind, "combo_rejected");
  assert.equal(optM.message, "只需按单个按键，不用组合键");

  const modCombo = classifyRecorderKeyDown(
    makeEv({ code: "ShiftRight", key: "Shift", altKey: true, shiftKey: true }),
    "darwin",
  );
  assert.equal(modCombo.kind, "combo_rejected");

  const cmdShiftM = classifyRecorderKeyDown(
    makeEv({ code: "KeyM", key: "M", metaKey: true, shiftKey: true }),
    "darwin",
  );
  assert.equal(cmdShiftM.kind, "combo_rejected");

  // 3) CapsLock binds on 1 tap on BOTH keydown and macOS keyup-only turn-off.
  assert.deepEqual(
    classifyRecorderKeyDown(makeEv({ code: "CapsLock", key: "CapsLock" }), "darwin"),
    { kind: "key", key: "CapsLock" },
  );
  assert.deepEqual(
    classifyRecorderKeyUp({ code: "CapsLock", key: "CapsLock" }, null),
    { kind: "key", key: "CapsLock" },
  );

  // 4) Single regular / function / punctuation / space keys bind immediately.
  assert.deepEqual(classifyRecorderKeyDown(makeEv({ code: "F5", key: "F5" }), "darwin"), {
    kind: "key",
    key: "F5",
  });
  assert.deepEqual(classifyRecorderKeyDown(makeEv({ code: "Backquote", key: "`" }), "darwin"), {
    kind: "key",
    key: "`",
  });
  assert.deepEqual(classifyRecorderKeyDown(makeEv({ code: "Space", key: " " }), "linux"), {
    kind: "key",
    key: "Space",
  });
  assert.deepEqual(classifyRecorderKeyDown(makeEv({ code: "KeyK", key: "k" }), "linux"), {
    kind: "key",
    key: "K",
  });

  // 5) Escape cancels cleanly; unsupported code reports unsupported.
  assert.deepEqual(classifyRecorderKeyDown(makeEv({ code: "Escape", key: "Escape" }), "darwin"), {
    kind: "cancel",
  });
  assert.equal(
    classifyRecorderKeyDown(makeEv({ code: "IntlBackslash", key: "§" }), "darwin").kind,
    "unsupported",
  );

  // 6) Platform display formatting.
  assert.equal(formatVoiceHotkeyDisplay("RightOption", "darwin"), "右 ⌥");
  assert.deepEqual(formatVoiceHotkeyTokens("RightOption", "darwin"), ["右 ⌥"]);
  assert.equal(formatVoiceHotkeyDisplay("LeftCommand", "darwin"), "左 ⌘");
  assert.equal(formatVoiceHotkeyDisplay("CapsLock", "darwin"), "Caps Lock");
  assert.equal(formatVoiceHotkeyDisplay("F5", "darwin"), "F5");
  assert.equal(formatVoiceHotkeyDisplay("Return", "darwin"), "↩");

  assert.equal(formatVoiceHotkeyDisplay("RightOption", "linux"), "Right Alt");
  assert.equal(formatVoiceHotkeyDisplay("RightCommand", "win32"), "Right Meta");
  assert.equal(formatVoiceHotkeyDisplay("LeftControl", "linux"), "Left Ctrl");
  assert.equal(formatVoiceHotkeyDisplay("F5", "linux"), "F5");
  assert.equal(formatVoiceHotkeyDisplay("", "darwin"), "");
});

test("voiceHotkey: createVoiceHotkeyController delegates single modifiers to native daemon and registers regular single keys safely", () => {
  const {
    EMERGENCY_STOP_ACCELERATOR,
    VOICE_HOTKEY_DEBOUNCE_MS,
    createVoiceHotkeyController,
  } = voiceHotkeyCjs;

  const registered = new Map([[EMERGENCY_STOP_ACCELERATOR, () => {}]]);
  const ops = [];
  let failTarget = null;
  let clock = 1000;
  let triggerCount = 0;

  const mockGs = {
    register(accel, cb) {
      ops.push(["register", accel]);
      if (accel === failTarget) return false;
      registered.set(accel, cb);
      return true;
    },
    unregister(accel) {
      ops.push(["unregister", accel]);
      registered.delete(accel);
    },
    isRegistered(accel) {
      return registered.has(accel);
    },
    unregisterAll() {
      ops.push(["unregisterAll"]);
      registered.clear();
    },
  };

  const ctrl = createVoiceHotkeyController({
    globalShortcut: mockGs,
    defaultAccelerator: "RightOption",
    onTrigger: () => {
      triggerCount += 1;
    },
    now: () => clock,
    debounceMs: VOICE_HOTKEY_DEBOUNCE_MS,
  });

  // 1) RightOption delegates to native monitor without calling Electron globalShortcut.register.
  const sMod = ctrl.sync({ enabled: true, accelerator: "RightOption" });
  assert.deepEqual(sMod, {
    ok: true,
    enabled: true,
    active: false,
    suspended: false,
    delegatedToNative: true,
    accelerator: "RightOption",
    error: "",
  });
  assert.deepEqual(ops, []);

  // 2) Switching to F5 registers via Electron globalShortcut and debounces rapid presses.
  const sF5 = ctrl.sync({ enabled: true, accelerator: "f5" });
  assert.deepEqual(sF5, {
    ok: true,
    enabled: true,
    active: true,
    suspended: false,
    delegatedToNative: false,
    accelerator: "F5",
    error: "",
  });
  assert.deepEqual(ops, [["register", "F5"]]);

  registered.get("F5")();
  assert.equal(triggerCount, 1);
  clock += 100;
  registered.get("F5")();
  assert.equal(triggerCount, 1);
  clock += VOICE_HOTKEY_DEBOUNCE_MS;
  registered.get("F5")();
  assert.equal(triggerCount, 2);

  // 3) Switching back to RightOption unregisters ONLY F5 and never touches emergency stop.
  ops.length = 0;
  const sBack = ctrl.sync({ enabled: true, accelerator: "RightOption" });
  assert.equal(sBack.delegatedToNative, true);
  assert.deepEqual(ops, [["unregister", "F5"]]);
  assert.equal(registered.has(EMERGENCY_STOP_ACCELERATOR), true);

  // 4) Capture suspend / resume with regular key K.
  ctrl.sync({ enabled: true, accelerator: "k" });
  ops.length = 0;
  const susp = ctrl.setCaptureSuspended(true);
  assert.equal(susp.suspended, true);
  assert.equal(susp.active, false);
  assert.deepEqual(ops, [["unregister", "K"]]);
  ops.length = 0;
  const res = ctrl.setCaptureSuspended(false);
  assert.equal(res.suspended, false);
  assert.equal(res.active, true);
  assert.deepEqual(ops, [["register", "K"]]);

  // 5) Combos are rejected cleanly and unregister previous key without touching emergency stop.
  const badCombo = ctrl.sync({ enabled: true, accelerator: "CommandOrControl+Shift+M" });
  assert.equal(badCombo.ok, false);
  assert.equal(badCombo.active, false);
  assert.equal(registered.has("K"), false);
  assert.equal(registered.has(EMERGENCY_STOP_ACCELERATOR), true);

  // 6) OS register conflict returns structured error without throwing.
  failTarget = "F7";
  const conflict = ctrl.sync({ enabled: true, accelerator: "F7" });
  assert.equal(conflict.ok, false);
  assert.match(conflict.error, /占用/);
  failTarget = null;

  // 7) Disable & dispose never call unregisterAll.
  ctrl.sync({ enabled: true, accelerator: "F6" });
  const off = ctrl.sync({ enabled: false, accelerator: "F6" });
  assert.equal(off.enabled, false);
  assert.equal(registered.has("F6"), false);
  ctrl.dispose();
  assert.equal(registered.has(EMERGENCY_STOP_ACCELERATOR), true);
  assert.equal(ops.some((op) => op[0] === "unregisterAll"), false);
});

test("voiceHotkey: settingsHelpers uses platform default (RightOption on darwin, F5 on linux) and handles sparse patch/rebase", () => {
  const baseSettings = {
    work_mode: "continuous",
    voice_channel: "local",
    voice_denoise_mode: "balanced",
    voice_sensitivity: "balanced",
    voice_auto_send: true,
    act_while_speaking: true,
    voice_tts: false,
    safety_mode: "supervised",
    protect_sensitive_windows: true,
    protect_system_settings: true,
    takeover_guard: false,
    use_ax_tree: false,
    record_session: false,
    gateway_url: "ws://127.0.0.1:8000/ws/session",
    has_auth_token: false,
    max_fps: 4,
    max_steps: 20,
    protected_titles: ["1password"],
    auto_update_enabled: true,
    auto_update_interval_hours: 24,
    auto_update_channel: "release",
    revision: 1,
  };

  assert.equal(toDraft(baseSettings, "darwin").voice_hotkey, "RightOption");
  assert.equal(toDraft(baseSettings, "linux").voice_hotkey, "F5");
  assert.equal(toDraft(baseSettings).voice_hotkey_enabled, true);

  const customSettings = {
    ...baseSettings,
    voice_hotkey_enabled: true,
    voice_hotkey: "RightOption",
    revision: 2,
  };
  const customDraft = toDraft(customSettings, "darwin");
  const editedDraft = { ...customDraft, voice_hotkey: "F6" };
  assert.deepEqual(buildSparsePatch(editedDraft, customSettings, new Set(["voice_hotkey"])), {
    expected_revision: 2,
    voice_hotkey: "F6",
  });

  const remoteOther = { ...customSettings, voice_tts: true, revision: 3 };
  const rebased = rebaseDraftOnRemote(
    editedDraft,
    customDraft,
    new Set(["voice_hotkey"]),
    remoteOther,
    "darwin",
  );
  assert.equal(rebased.otherConflict, false);
  assert.equal(rebased.nextDraft.voice_hotkey, "F6");
  assert.equal(rebased.nextDraft.voice_tts, true);
});

test("voiceHotkey: main.cjs delegates RightOption to daemon status/capture, switches cleanly to F5, and protects emergency stop", async () => {
  const { EMERGENCY_STOP_ACCELERATOR } = voiceHotkeyCjs;

  // 1) macOS startup with RightOption delegates to daemon /api/voice-hotkey/status (no Electron shortcut).
  const {
    handlers,
    windows,
    hudWin,
    shortcuts,
    shortcutOps,
    hotkeyCaptureCalls,
    getLastMenuItems,
    makeIpcEvent,
  } = await bootMainShell({
    platform: "darwin",
    daemonSettings: {
      voice_hotkey_enabled: true,
      voice_hotkey: "RightOption",
    },
  });

  assert.equal(typeof shortcuts[EMERGENCY_STOP_ACCELERATOR], "function");
  assert.equal(shortcuts["RightOption"], undefined);
  assert.equal(shortcuts["CommandOrControl+Shift+M"], undefined);

  const hudEv = makeIpcEvent(hudWin);
  const rogueEv = {
    sender: {},
    senderFrame: { url: "https://untrusted.example/index.html" },
  };
  await assert.rejects(
    () => handlers["shell:get-voice-hotkey-state"](rogueEv),
    /Unauthorized IPC sender/,
  );
  await assert.rejects(
    () => handlers["shell:sync-voice-hotkey"](rogueEv, { enabled: true, accelerator: "F5" }),
    /Unauthorized IPC sender/,
  );
  await assert.rejects(
    () => handlers["settings:set-hotkey-capture"](hudEv, true),
    /Unauthorized IPC sender/,
  );

  assert.deepEqual(
    JSON.parse(JSON.stringify(await handlers["shell:get-voice-hotkey-state"](hudEv))),
    {
      ok: true,
      enabled: true,
      active: true,
      suspended: false,
      accelerator: "RightOption",
      error: "",
    },
  );

  // Open Preferences window and test capture suspend/resume against daemon POST /api/voice-hotkey/capture.
  handlers["hud:show-menu"](hudEv, { recording: false, active: false });
  getLastMenuItems().find((it) => it.label === "偏好设置…").click();
  const settingsWin = windows[1];
  const settingsEv = makeIpcEvent(settingsWin);

  const suspNative = await handlers["settings:set-hotkey-capture"](settingsEv, true);
  assert.equal(suspNative.suspended, true);
  assert.equal(suspNative.active, false);
  assert.equal(hotkeyCaptureCalls.at(-1)?.suspended, true);
  assert.equal(hotkeyCaptureCalls.at(-1)?.token, "tok");

  // Auto-resume on Settings blur resumes daemon monitor too.
  settingsWin._winEvents.blur?.();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(hotkeyCaptureCalls.at(-1)?.suspended, false);

  // 2) Switch RightOption -> F5 via shell:sync-voice-hotkey registers F5 in Electron globalShortcut.
  hudWin.sent.length = 0;
  settingsWin.sent.length = 0;
  shortcutOps.length = 0;
  const f5State = await handlers["shell:sync-voice-hotkey"](settingsEv, {
    enabled: true,
    accelerator: "F5",
  });
  assert.deepEqual(JSON.parse(JSON.stringify(f5State)), {
    ok: true,
    enabled: true,
    active: true,
    suspended: false,
    accelerator: "F5",
    error: "",
  });
  assert.equal(typeof shortcuts["F5"], "function");
  assert.deepEqual(shortcutOps, [["register", "F5", true]]);
  hudWin.sent.length = 0;
  shortcuts["F5"]();
  assert.deepEqual(hudWin.sent, [["hud:toggle-voice", undefined]]);

  // Capture suspend/resume for F5 unregisters/re-registers F5 AND posts capture suspend/resume.
  await handlers["settings:set-hotkey-capture"](settingsEv, true);
  assert.equal(shortcuts["F5"], undefined);
  assert.equal(typeof shortcuts[EMERGENCY_STOP_ACCELERATOR], "function");
  settingsWin._winEvents.hide?.();
  await new Promise((r) => setTimeout(r, 10));
  assert.equal(typeof shortcuts["F5"], "function");

  // 3) Switch F5 -> RightOption unregisters ONLY F5 and re-delegates to native monitor.
  shortcutOps.length = 0;
  const backNative = await handlers["shell:sync-voice-hotkey"](settingsEv, {
    enabled: true,
    accelerator: "RightOption",
  });
  assert.equal(backNative.ok, true);
  assert.equal(backNative.active, true);
  assert.equal(backNative.accelerator, "RightOption");
  assert.equal(shortcuts["F5"], undefined);
  assert.deepEqual(shortcutOps, [["unregister", "F5"]]);
  assert.equal(typeof shortcuts[EMERGENCY_STOP_ACCELERATOR], "function");

  // 4) Native permission error surfaces cleanly from /api/voice-hotkey/status.
  const permShell = await bootMainShell({
    platform: "darwin",
    daemonSettings: { voice_hotkey_enabled: true, voice_hotkey: "RightOption" },
    daemonHotkeyStatus: {
      backend: "native_modifier",
      ok: false,
      enabled: true,
      active: false,
      suspended: false,
      accelerator: "RightOption",
      error: "需要 macOS 辅助功能或输入监控权限，请在系统设置授权或改绑 F5 等其他单键",
    },
  });
  const permState = await permShell.handlers["shell:get-voice-hotkey-state"](
    permShell.makeIpcEvent(permShell.hudWin),
  );
  assert.equal(permState.ok, false);
  assert.equal(permState.active, false);
  assert.match(permState.error, /辅助功能/);
  assert.equal(typeof permShell.shortcuts[EMERGENCY_STOP_ACCELERATOR], "function");
});

test("voiceHotkey: MySkyHudClient handles hotkey.toggle_voice and UI wiring stays minimal with zero ⇧⌘M", () => {
  // 1) MySkyHudClient dispatches hotkey.toggle_voice WS frames to onToggleVoice.
  const prevWindow = globalThis.window;
  const prevWebSocket = globalThis.WebSocket;
  let lastWs = null;
  let toggleCount = 0;
  class MockHudWs {
    static OPEN = 1;
    static CLOSED = 3;
    constructor() {
      this.readyState = MockHudWs.OPEN;
      lastWs = this;
    }
    send() {}
    close() {
      this.readyState = MockHudWs.CLOSED;
    }
  }
  globalThis.window = {
    setTimeout,
    clearTimeout,
    setInterval: () => 0,
    clearInterval: () => {},
  };
  globalThis.WebSocket = MockHudWs;
  try {
    const client = new MySkyHudClient("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud", {
      onConnectionChange() {},
      onSnapshot() {},
      onStatus() {},
      onSettings() {},
      onConfirmRequest() {},
      onConfirmResolved() {},
      onNotice() {},
      onToggleVoice() {
        toggleCount += 1;
      },
    });
    client.connect();
    assert.ok(lastWs);
    lastWs.onmessage?.({ data: JSON.stringify({ type: "hotkey.toggle_voice" }) });
    assert.equal(toggleCount, 1);
    client.disconnect();
  } finally {
    globalThis.window = prevWindow;
    globalThis.WebSocket = prevWebSocket;
  }

  // 2) Preload, SettingsApp, HudApp, and HudPill wiring checks.
  const preloadSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../electron/preload.cjs"),
    "utf8",
  );
  assert.ok(
    preloadSrc.includes(
      'getVoiceHotkeyState: () => ipcRenderer.invoke("shell:get-voice-hotkey-state")',
    ),
  );
  assert.ok(
    preloadSrc.includes(
      'syncVoiceHotkey: (payload) => ipcRenderer.invoke("shell:sync-voice-hotkey", payload)',
    ),
  );
  assert.ok(
    preloadSrc.includes(
      'setHotkeyCapture: (active) => ipcRenderer.invoke("settings:set-hotkey-capture", Boolean(active))',
    ),
  );
  assert.ok(
    preloadSrc.includes(
      'onVoiceHotkeyState: (cb) => bindChannel("shell:voice-hotkey-state", cb)',
    ),
  );

  const settingsTsx = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/settings/SettingsApp.tsx"),
    "utf8",
  );
  assert.ok(settingsTsx.includes('title="语音按键"'));
  assert.ok(settingsTsx.includes("绑定按键"));
  assert.ok(settingsTsx.includes("恢复默认"));
  assert.ok(settingsTsx.includes("classifyRecorderKeyDown"));
  assert.ok(settingsTsx.includes("classifyRecorderKeyUp"));
  assert.ok(settingsTsx.includes("setHotkeyCapture"));
  assert.ok(settingsTsx.includes("syncVoiceHotkey"));
  assert.equal(settingsTsx.includes("⇧⌘M"), false, "SettingsApp must not mention ⇧⌘M");
  assert.equal(
    settingsTsx.includes("isSinglePrintableVoiceHotkey"),
    false,
    "SettingsApp must not show printable-key warning clutter",
  );

  const hudAppTsx = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/HudApp.tsx"),
    "utf8",
  );
  assert.ok(hudAppTsx.includes("onToggleVoice:"));
  assert.ok(hudAppTsx.includes("syncVoiceHotkey"));
  assert.ok(hudAppTsx.includes("getDefaultVoiceHotkey"));
  assert.ok(hudAppTsx.includes("voiceHotkeyLabel={voiceHotkeyLabel}"));
  assert.equal(hudAppTsx.includes("⇧⌘M"), false, "HudApp must not hardcode ⇧⌘M");

  const hudPillTsx = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/HudPill.tsx"),
    "utf8",
  );
  assert.ok(hudPillTsx.includes("voiceHotkeyLabel"));
  assert.ok(hudPillTsx.includes("hotkeySuffix"));
  assert.equal(hudPillTsx.includes("⇧⌘M"), false, "HudPill must not hardcode ⇧⌘M");
});

test("local ASR model normalization single source of truth and HUD model-only switch toast copy", () => {
  assert.equal(SHARED_DEFAULT_LOCAL_ASR_MODEL, "qwen3_asr_06b");
  assert.equal(SETTINGS_DEFAULT_LOCAL_ASR_MODEL, SHARED_DEFAULT_LOCAL_ASR_MODEL);
  assert.equal(settingsNormalizeLocalAsrModel, sharedNormalizeLocalAsrModel);
  assert.equal(sharedNormalizeLocalAsrModel("qwen3_asr_17b"), "qwen3_asr_17b");
  assert.equal(sharedNormalizeLocalAsrModel("firered_asr2"), "firered_asr2");
  assert.equal(sharedNormalizeLocalAsrModel("unknown"), "qwen3_asr_06b");
  assert.equal(sharedNormalizeLocalAsrModel(undefined), "qwen3_asr_06b");

  // Model-only switch surfaces distinct model-switch copy (not denoise copy).
  assert.equal(
    formatVoiceSettingsChangeToast({
      action: "reconnect_graceful",
      channelChanged: false,
      asrModelChanged: true,
      audioTuningChanged: false,
    }),
    "已切换本地语音模型",
  );
  assert.equal(
    formatVoiceSettingsChangeToast({
      action: "defer_reopen_switch",
      channelChanged: false,
      asrModelChanged: true,
      audioTuningChanged: false,
    }),
    "已切换本地语音模型，收尾后自动重连",
  );
  // Denoise/sensitivity-only change keeps denoise copy.
  assert.equal(
    formatVoiceSettingsChangeToast({
      action: "reconnect_graceful",
      channelChanged: false,
      asrModelChanged: false,
      audioTuningChanged: true,
    }),
    "已更新降噪与收音设置",
  );
  assert.equal(
    formatVoiceSettingsChangeToast({
      action: "defer_reopen_switch",
      channelChanged: false,
      asrModelChanged: false,
      audioTuningChanged: true,
    }),
    "已更新降噪与收音设置，收尾后自动重连",
  );
  // Combined model + tuning change and channel switch copy.
  assert.equal(
    formatVoiceSettingsChangeToast({
      action: "reconnect_immediate",
      channelChanged: false,
      asrModelChanged: true,
      audioTuningChanged: true,
    }),
    "已更新本地语音模型与收音设置",
  );
  assert.equal(
    formatVoiceSettingsChangeToast({
      action: "reconnect_graceful",
      channelChanged: true,
      asrModelChanged: true,
      audioTuningChanged: false,
    }),
    "已切换为本机极速识别",
  );

  const useHudVoiceSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/useHudVoice.ts"),
    "utf8",
  );
  assert.ok(useHudVoiceSrc.includes("normalizeLocalAsrModel"));
  assert.ok(useHudVoiceSrc.includes("formatVoiceSettingsChangeToast"));
  assert.equal(useHudVoiceSrc.includes("const toAsrModel"), false);
});

test("Windows stopDaemonChild terminates entire process tree via taskkill and cleans up safely", async () => {
  const mainSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../electron/main.cjs"),
    "utf8",
  );
  assert.ok(
    mainSrc.includes('spawnSync("taskkill", ["/PID", String(child.pid), "/T", "/F"'),
    "Windows stopDaemonChild should terminate child process tree via taskkill",
  );
  assert.ok(
    mainSrc.includes("windowsHide: true"),
    "Windows daemon/taskkill spawn calls should hide console windows",
  );

  const makeMockChild = ({ pid = 43210, killed = false, exitCode = null, signalCode = null } = {}) => {
    const listeners = {};
    const child = {
      pid,
      killed,
      exitCode,
      signalCode,
      killCalls: [],
      once(ev, fn) {
        listeners[ev] = listeners[ev] || [];
        listeners[ev].push(fn);
      },
      emit(ev, ...args) {
        const list = listeners[ev] || [];
        delete listeners[ev];
        for (const fn of list) fn(...args);
      },
      kill(sig) {
        child.killCalls.push(sig);
      },
    };
    return child;
  };

  // 1. Live daemon child on win32 invokes taskkill /PID /T /F.
  {
    const taskkillCalls = [];
    const child = makeMockChild({ pid: 43210 });
    const { appEvents } = await bootMainShell({
      platform: "win32",
      env: { MYSKY_UI_HTTP: "" },
      spawn: () => child,
      spawnSync: (cmd, args, opts) => {
        taskkillCalls.push([cmd, args, opts]);
        return { status: 0 };
      },
    });
    appEvents["before-quit"]?.();
    assert.equal(taskkillCalls.length, 1);
    assert.equal(taskkillCalls[0][0], "taskkill");
    assert.deepEqual(Array.from(taskkillCalls[0][1]), ["/PID", "43210", "/T", "/F"]);
    assert.equal(taskkillCalls[0][2].windowsHide, true);
  }

  // 2. Child that emitted "exit" clears shell.daemonChild so taskkill is NEVER invoked.
  {
    const taskkillCalls = [];
    const child = makeMockChild({ pid: 43211 });
    const { appEvents } = await bootMainShell({
      platform: "win32",
      env: { MYSKY_UI_HTTP: "" },
      spawn: () => child,
      spawnSync: (cmd, args) => {
        taskkillCalls.push([cmd, args]);
        return { status: 0 };
      },
    });
    child.emit("exit", 0, null);
    appEvents["before-quit"]?.();
    assert.deepEqual(taskkillCalls, []);
    assert.deepEqual(child.killCalls, []);
  }

  // 3. Child with non-null exitCode or signalCode bails out BEFORE taskkill.
  for (const state of [
    { exitCode: 0, signalCode: null },
    { exitCode: null, signalCode: "SIGTERM" },
  ]) {
    const taskkillCalls = [];
    const child = makeMockChild({ pid: 43212 });
    const { appEvents } = await bootMainShell({
      platform: "win32",
      env: { MYSKY_UI_HTTP: "" },
      spawn: () => child,
      spawnSync: (cmd, args) => {
        taskkillCalls.push([cmd, args]);
        return { status: 0 };
      },
    });
    child.exitCode = state.exitCode;
    child.signalCode = state.signalCode;
    appEvents["before-quit"]?.();
    assert.deepEqual(taskkillCalls, []);
    assert.deepEqual(child.killCalls, []);
  }
});

test("Windows emergency stop shortcut prefers Alt+Shift+Escape and falls back with warning logs", async () => {
  // 1. On win32, Alt+Shift+Escape is registered FIRST (avoiding Task Manager Ctrl+Shift+Esc).
  const win1 = await bootMainShell({
    platform: "win32",
    registerShortcut: () => true,
  });
  const win1Regs = win1.shortcutOps.filter((op) => op[0] === "register").map((op) => op[1]);
  assert.equal(win1Regs[0], "Alt+Shift+Escape");

  // 2. If Alt+Shift+Escape throws on win32, warning is logged and fallback accelerator is tried.
  const errLogs = [];
  const win2 = await bootMainShell({
    platform: "win32",
    consoleError: (...args) => errLogs.push(args.join(" ")),
    registerShortcut: (accel) => {
      if (accel === "Alt+Shift+Escape") {
        throw new Error("shortcut unavailable");
      }
      return true;
    },
  });
  const win2Regs = win2.shortcutOps.filter((op) => op[0] === "register").map((op) => op[1]);
  assert.equal(win2Regs[0], "CommandOrControl+Shift+Escape");
  assert.ok(
    errLogs.some((line) => line.includes("Alt+Shift+Escape") && line.includes("shortcut unavailable")),
    "Expected caught globalShortcut.register exception to be logged",
  );

  // 3. On macOS, CommandOrControl+Shift+Escape remains the primary emergency shortcut.
  const mac = await bootMainShell({
    platform: "darwin",
    registerShortcut: () => true,
  });
  const macRegs = mac.shortcutOps.filter((op) => op[0] === "register").map((op) => op[1]);
  assert.equal(macRegs[0], "CommandOrControl+Shift+Escape");
});

test("voice model manager helpers format sizes, progress states, card states, and inline delete confirm", () => {
  // 1. Byte & speed formatters handle edge values and units accurately.
  assert.equal(formatBytes(0), "0 B");
  assert.equal(formatBytes(-5), "0 B");
  assert.equal(formatBytes(Number.NaN), "0 B");
  assert.equal(formatBytes(512), "512 B");
  assert.equal(formatBytes(15 * 1024), "15.0 KB");
  assert.equal(formatBytes(250 * 1024), "250 KB");
  assert.equal(formatBytes(12.4 * 1024 * 1024), "12.4 MB");
  assert.equal(formatBytes(1.21 * 1024 * 1024 * 1024), "1.21 GB");
  assert.equal(formatSpeedBps(0), "");
  assert.equal(formatSpeedBps(12.4 * 1024 * 1024), "12.4 MB/s");
  assert.equal(normalizeVoiceModelSource("modelscope"), "modelscope");
  assert.equal(normalizeVoiceModelSource("other"), "huggingface");
  assert.equal(getVoiceModelDisplayName("qwen3_asr_06b"), "Qwen3-ASR-0.6B");
  assert.equal(getVoiceModelDisplayName("qwen3_asr_17b"), "Qwen3-ASR-1.7B");
  assert.equal(getVoiceModelDisplayName("firered_asr2"), "FireRedASR2-CTC");

  // 2. Card state covers installed, missing, installed-without-shared-components, and unsupported platform.
  const baseOverview = {
    ok: true,
    selected_model: "qwen3_asr_06b",
    models: [],
    silero_vad_ready: true,
    gtcrn_denoiser_ready: true,
    download: {
      state: "idle",
      asr_model: null,
      source: null,
      phase: "",
      percent: null,
      indeterminate: false,
      downloaded_bytes: 0,
      total_bytes: null,
      file_index: 0,
      file_count: 0,
      current_file: "",
      speed_bps: 0,
      message: "",
      error: "",
    },
  };

  const installedCard = describeVoiceModelCardState(
    {
      id: "qwen3_asr_06b",
      engine: "mlx",
      installed: true,
      installable: true,
      bytes_on_disk: Math.round(1.21 * 1024 * 1024 * 1024),
      supports_source_select: true,
    },
    baseOverview,
  );
  assert.equal(installedCard.statusLabel, "已下载 · 1.21 GB");
  assert.equal(installedCard.statusTone, "ok");
  assert.equal(installedCard.needsDownload, false);
  assert.equal(installedCard.canDelete, true);

  const missingSharedCard = describeVoiceModelCardState(
    {
      id: "qwen3_asr_06b",
      engine: "mlx",
      installed: true,
      installable: true,
      bytes_on_disk: 500 * 1024 * 1024,
      supports_source_select: true,
    },
    { ...baseOverview, silero_vad_ready: false },
  );
  assert.equal(missingSharedCard.needsDownload, true);
  assert.equal(missingSharedCard.downloadButtonLabel, "补全语音组件");
  assert.equal(missingSharedCard.canDelete, true);

  const notDownloadedCard = describeVoiceModelCardState(
    {
      id: "firered_asr2",
      engine: "sherpa_onnx",
      installed: false,
      installable: true,
      bytes_on_disk: 0,
      supports_source_select: false,
    },
    baseOverview,
  );
  assert.equal(notDownloadedCard.statusLabel, "尚未下载到本地");
  assert.equal(notDownloadedCard.statusTone, "warn");
  assert.equal(notDownloadedCard.needsDownload, true);
  assert.equal(notDownloadedCard.canDelete, false);

  const unsupportedCard = describeVoiceModelCardState(
    {
      id: "qwen3_asr_17b",
      engine: "unsupported",
      installed: false,
      installable: false,
      install_hint: "需要安装 local-asr-torch",
      bytes_on_disk: 0,
      supports_source_select: false,
    },
    baseOverview,
  );
  assert.equal(unsupportedCard.statusTone, "error");
  assert.equal(unsupportedCard.needsDownload, false);
  assert.equal(unsupportedCard.installHint, "需要安装 local-asr-torch");

  // 3. Progress bar view model: determinate, indeterminate, extracting, verifying, cancelling, cancelled, error.
  assert.equal(isVoiceModelDownloadActive(baseOverview.download), false);
  assert.equal(describeVoiceModelProgress(baseOverview.download, "qwen3_asr_06b").visible, false);

  const detDl = {
    ...baseOverview.download,
    state: "downloading",
    asr_model: "qwen3_asr_17b",
    phase: "downloading",
    percent: 42.3,
    indeterminate: false,
    downloaded_bytes: 512 * 1024 * 1024,
    total_bytes: 1200 * 1024 * 1024,
    file_index: 2,
    file_count: 4,
    current_file: "model-00001-of-00002.safetensors",
    speed_bps: 12.4 * 1024 * 1024,
  };
  assert.equal(isVoiceModelDownloadActive(detDl), true);
  const detView = describeVoiceModelProgress(detDl, "qwen3_asr_06b");
  assert.equal(detView.visible, true); // Active download remains visible even when viewing another dropdown item.
  assert.equal(detView.indeterminate, false);
  assert.equal(detView.barPercent, 42.3);
  assert.match(detView.summaryLine, /总进度 42%/);
  assert.match(detView.summaryLine, /当前文件 512\.0 MB \/ 1\.17 GB/);
  assert.match(detView.summaryLine, /12\.4 MB\/s/);
  assert.match(detView.summaryLine, /步骤 2\/4/);

  const singleDl = {
    ...baseOverview.download,
    state: "downloading",
    asr_model: "firered_asr2",
    phase: "downloading",
    percent: 78,
    indeterminate: false,
    downloaded_bytes: 390 * 1024 * 1024,
    total_bytes: 500 * 1024 * 1024,
    file_index: 1,
    file_count: 1,
    current_file: "firered.tar.bz2",
    speed_bps: 10 * 1024 * 1024,
  };
  const singleView = describeVoiceModelProgress(singleDl, "firered_asr2");
  assert.match(singleView.summaryLine, /^下载中 · 78% · 390\.0 MB \/ 500\.0 MB · 10\.0 MB\/s$/);

  const indetDl = {
    ...baseOverview.download,
    state: "downloading",
    asr_model: "firered_asr2",
    phase: "downloading",
    percent: null,
    indeterminate: true,
    downloaded_bytes: 80 * 1024 * 1024,
    total_bytes: null,
    file_index: 1,
    file_count: 1,
    current_file: "firered.tar.bz2",
    speed_bps: 5 * 1024 * 1024,
  };
  const indetView = describeVoiceModelProgress(indetDl, "firered_asr2");
  assert.equal(indetView.indeterminate, true);
  assert.equal(indetView.percentText, "");
  assert.match(indetView.summaryLine, /已下载 80\.0 MB/);

  const extView = describeVoiceModelProgress(
    {
      ...indetDl,
      state: "extracting",
      phase: "extracting",
      percent: 85,
      indeterminate: false,
      downloaded_bytes: 420 * 1024 * 1024,
      total_bytes: 840 * 1024 * 1024,
      file_index: 1,
      file_count: 3,
      speed_bps: 0,
    },
    "firered_asr2",
  );
  assert.equal(extView.phaseLabel, "解压中");
  assert.equal(extView.speedText, "");
  assert.match(extView.summaryLine, /解压中 · 85% · 420\.0 MB \/ 840\.0 MB · 步骤 1\/3/);

  const nearCompleteView = describeVoiceModelProgress(
    {
      ...detDl,
      state: "verifying",
      phase: "verifying",
      percent: 99.9,
      indeterminate: false,
      speed_bps: 0,
    },
    "qwen3_asr_17b",
  );
  assert.equal(nearCompleteView.active, true);
  assert.equal(nearCompleteView.percentText, "99%");
  assert.equal(nearCompleteView.ariaPercent, 99);
  assert.ok(!nearCompleteView.summaryLine.includes("100%"));

  const completedView = describeVoiceModelProgress(
    {
      ...detDl,
      state: "completed",
      phase: "",
      percent: 100,
      indeterminate: false,
      speed_bps: 0,
      message: "模型下载并校验完成",
    },
    "qwen3_asr_17b",
  );
  assert.equal(completedView.percentText, "100%");
  assert.equal(completedView.ariaPercent, 100);

  const cancelView = describeVoiceModelProgress(
    { ...indetDl, state: "cancelling", phase: "downloading", speed_bps: 0 },
    "firered_asr2",
  );
  assert.equal(cancelView.active, true);
  assert.equal(cancelView.indeterminate, true);
  assert.equal(cancelView.phaseLabel, "正在取消");

  const cancelledView = describeVoiceModelProgress(
    { ...baseOverview.download, state: "cancelled", asr_model: "firered_asr2", message: "已取消下载并清理临时文件" },
    "firered_asr2",
  );
  assert.equal(cancelledView.visible, true);
  assert.equal(cancelledView.active, false);
  assert.equal(cancelledView.phaseLabel, "已取消");
  assert.equal(
    describeVoiceModelProgress(
      { ...baseOverview.download, state: "cancelled", asr_model: "firered_asr2" },
      "qwen3_asr_06b",
    ).visible,
    false,
  );

  // 4. Inline delete confirmation state machine prevents accidental cross-model deletion.
  let confirmState = nextDeleteConfirmState(null, { type: "arm", model: "qwen3_asr_06b" });
  assert.equal(confirmState, "qwen3_asr_06b");
  confirmState = nextDeleteConfirmState(confirmState, { type: "model_changed", model: "qwen3_asr_17b" });
  assert.equal(confirmState, null);
  confirmState = nextDeleteConfirmState("firered_asr2", { type: "cancel" });
  assert.equal(confirmState, null);
  confirmState = nextDeleteConfirmState("firered_asr2", { type: "done" });
  assert.equal(confirmState, null);
});

test("act_while_speaking HUD keeps live-act copy and non-paused visual states while preserving pause/draft/error holds and emergency stop", () => {
  const activeStatus = {
    state: "running",
    active: true,
    barge_in: true,
    goal: "帮我打开浏览器搜一下 MySky",
    step: 2,
    runtime: "virtual",
    gateway_url: "http://127.0.0.1:8000",
    work_mode: "continuous",
    confirmation: null,
  };

  // 1. Single-source predicate `isLiveActWhileSpeakingBargeIn` distinguishes live act vs true pause.
  assert.equal(
    isLiveActWhileSpeakingBargeIn({
      statusActive: true,
      statusBargeIn: true,
      bargeInActive: true,
      actWhileSpeaking: true,
      voiceAutoSend: true,
      holdReason: null,
      voiceActive: true,
    }),
    true,
  );
  // Idle streaming_init run before backend barge_in catches up still counts as live act.
  assert.equal(
    isLiveActWhileSpeakingBargeIn({
      statusActive: true,
      statusBargeIn: false,
      bargeInActive: true,
      actWhileSpeaking: true,
      voiceAutoSend: true,
      holdReason: null,
      voiceActive: true,
    }),
    true,
  );
  // Disabling act_while_speaking or voice_auto_send, or entering draft/error hold, or closing mic -> NOT live act (true pause).
  for (const pausedCase of [
    { actWhileSpeaking: false, voiceAutoSend: true, holdReason: null, voiceActive: true },
    { actWhileSpeaking: true, voiceAutoSend: false, holdReason: null, voiceActive: true },
    { actWhileSpeaking: true, voiceAutoSend: true, holdReason: "draft", voiceActive: true },
    { actWhileSpeaking: true, voiceAutoSend: true, holdReason: "error", voiceActive: true },
    { actWhileSpeaking: true, voiceAutoSend: true, holdReason: null, voiceActive: false },
  ]) {
    assert.equal(
      isLiveActWhileSpeakingBargeIn({
        statusActive: true,
        statusBargeIn: true,
        bargeInActive: true,
        ...pausedCase,
      }),
      false,
    );
  }

  // 2. Hint copy: live act shows non-paused copy; draft/error/disabled keep paused copy.
  assert.equal(
    resolveBargeInVoiceHint({ actWhileSpeaking: true, voiceAutoSend: true, holdReason: null }),
    LIVE_ACT_VOICE_HINT,
  );
  assert.equal(LIVE_ACT_VOICE_HINT.includes("已暂停"), false);
  assert.equal(
    resolveBargeInVoiceHint({ actWhileSpeaking: false, voiceAutoSend: true, holdReason: null }),
    BARGE_IN_VOICE_HINT,
  );
  assert.equal(
    resolveBargeInVoiceHint({ actWhileSpeaking: true, voiceAutoSend: false, holdReason: null }),
    BARGE_IN_VOICE_HINT,
  );
  assert.equal(
    resolveBargeInVoiceHint({ actWhileSpeaking: true, voiceAutoSend: true, holdReason: "draft" }),
    BARGE_IN_DRAFT_HINT,
  );
  assert.equal(
    resolveBargeInVoiceHint({ actWhileSpeaking: true, voiceAutoSend: true, holdReason: "error" }),
    BARGE_IN_VOICE_HINT,
  );
  assert.equal(
    resolveBargeInVoiceHint({
      actWhileSpeaking: true,
      voiceAutoSend: true,
      holdReason: null,
      voiceActive: false,
    }),
    BARGE_IN_VOICE_HINT,
  );

  // 3. Mood, visual tone, voice phase, brief text, and overlay caption stay active/non-paused during live act.
  assert.equal(
    deriveHudMood({
      connected: true,
      confirmReq: null,
      voiceActive: true,
      engineState: "running",
      status: activeStatus,
      hasPendingStart: false,
      bargeInActive: true,
      liveActWhileSpeaking: true,
    }),
    "listening",
  );
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: true,
      engineState: "running",
      status: activeStatus,
      hasPendingStart: false,
      bargeInActive: true,
      liveActWhileSpeaking: true,
    }),
    "listening",
  );
  assert.equal(
    deriveBriefText({
      livePartial: "然后搜一下 MySky…",
      toastText: "",
      lastRecognized: "",
      engineState: "running",
      statusActive: true,
      statusBargeIn: true,
      bargeInText: LIVE_ACT_VOICE_HINT,
      noticeText: "边说边动 · 打开应用「Google Chrome」",
      hasPendingStart: false,
      voiceActive: true,
      voiceHint: LIVE_ACT_VOICE_HINT,
      suppressVoiceTranscript: true,
    }),
    LIVE_ACT_VOICE_HINT,
  );
  const liveOverlay = deriveOverlayCaption({
    voiceActive: true,
    voicePhase: "speaking",
    isBargeIn: false,
    liveActWhileSpeaking: true,
    audioLevel: 0.35,
    livePartial: "然后搜一下 MySky…",
    lastRecognized: "",
    voiceHint: LIVE_ACT_VOICE_HINT,
    notice: null,
    noticeText: "",
    confirmOpen: false,
  });
  assert.deepEqual(liveOverlay, {
    tone: "speaking",
    tag: "边听边做",
    text: "然后搜一下 MySky…",
    showWave: true,
    audioLevel: 0.35,
    connecting: false,
  });
  const liveOverlayPauseBetweenClauses = deriveOverlayCaption({
    voiceActive: true,
    voicePhase: "listening",
    isBargeIn: false,
    liveActWhileSpeaking: true,
    audioLevel: 0.02,
    livePartial: "",
    lastRecognized: "",
    voiceHint: LIVE_ACT_VOICE_HINT,
    notice: null,
    noticeText: "",
    confirmOpen: false,
  });
  assert.equal(liveOverlayPauseBetweenClauses?.tone, "speaking");
  assert.equal(liveOverlayPauseBetweenClauses?.tag, "边听边做");
  assert.equal(liveOverlayPauseBetweenClauses?.text, LIVE_ACT_VOICE_HINT);

  // Draft / error hold or disabled act_while_speaking keeps amber paused state.
  assert.equal(
    deriveHudVisualTone({
      connected: true,
      confirmReq: null,
      voiceActive: true,
      engineState: "running",
      status: activeStatus,
      hasPendingStart: false,
      bargeInActive: true,
      liveActWhileSpeaking: false,
    }),
    "barge_in",
  );
  const pausedOverlay = deriveOverlayCaption({
    voiceActive: true,
    voicePhase: "barge_in",
    isBargeIn: true,
    liveActWhileSpeaking: false,
    audioLevel: 0.1,
    livePartial: "",
    lastRecognized: "",
    voiceHint: BARGE_IN_DRAFT_HINT,
    notice: null,
    noticeText: "",
    confirmOpen: false,
  });
  assert.equal(pausedOverlay?.tone, "barge_in");
  assert.equal(pausedOverlay?.tag, "打断纠偏");
  assert.equal(pausedOverlay?.text, BARGE_IN_DRAFT_HINT);

  // 4. Emergency stop phrases still stop immediately regardless of live-act mode.
  for (const stopWord of ["停", "别动", "取消", "stop"]) {
    assert.equal(
      decideVoiceFinalRoute({
        text: stopWord,
        statusActive: true,
        bargeInActive: true,
        voiceAutoSend: true,
        isStop: isEmergencyStopUtterance(stopWord),
      }),
      "stop",
    );
  }
  assert.equal(isEmergencyStopUtterance("别动", { partial: true }), true);
  assert.equal(isEmergencyStopUtterance("停下来", { partial: true }), true);

  // 5. Source wiring checks in useHudVoice.ts and HudApp.tsx.
  const voiceHookSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/useHudVoice.ts"),
    "utf8",
  );
  assert.match(voiceHookSrc, /LIVE_ACT_VOICE_HINT/);
  assert.match(voiceHookSrc, /resolveBargeInVoiceHint\(/);
  assert.match(voiceHookSrc, /isLiveActWhileSpeakingBargeIn\(/);
  assert.match(voiceHookSrc, /bargeInHoldReason/);

  const hudAppSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/HudApp.tsx"),
    "utf8",
  );
  assert.match(hudAppSrc, /resolveBargeInVoiceHint\(/);
  assert.match(hudAppSrc, /pausedBargeIn/);
  assert.match(hudAppSrc, /liveActWhileSpeaking/);
  assert.match(hudAppSrc, /statusActWhileSpeaking/);
  assert.match(voiceHookSrc, /stopPreviewFrozenKeysRef/);
  assert.match(voiceHookSrc, /isStopLikePartial/);

  // 6. P0 Rev 2: Non-duplex gateway (`status.act_while_speaking === false` on active non-streaming_init)
  //    and ambiguous stop-preview freeze (`"停"`/`"取消"`/`"stop"`/`"停一下"`) fall back to paused HUD/Overlay.
  assert.equal(
    isLiveActWhileSpeakingBargeIn({
      statusActive: true,
      statusBargeIn: true,
      bargeInActive: true,
      actWhileSpeaking: true,
      statusActWhileSpeaking: false,
      voiceAutoSend: true,
      holdReason: null,
      voiceActive: true,
    }),
    false,
  );
  assert.equal(
    resolveBargeInVoiceHint({
      actWhileSpeaking: true,
      statusActWhileSpeaking: false,
      voiceAutoSend: true,
      holdReason: null,
      voiceActive: true,
    }),
    BARGE_IN_VOICE_HINT,
  );
  assert.equal(
    isLiveActWhileSpeakingBargeIn({
      statusActive: true,
      statusBargeIn: true,
      bargeInActive: true,
      actWhileSpeaking: true,
      statusActWhileSpeaking: true,
      voiceAutoSend: true,
      holdReason: null,
      stopPreviewFrozen: true,
      voiceActive: true,
    }),
    false,
  );
  assert.equal(
    resolveBargeInVoiceHint({
      actWhileSpeaking: true,
      statusActWhileSpeaking: true,
      voiceAutoSend: true,
      holdReason: null,
      stopPreviewFrozen: true,
      voiceActive: true,
    }),
    BARGE_IN_VOICE_HINT,
  );

  // Ambiguous stop opener `"停一下"` freezes first, then `"停一下，我想改成搜索 GitHub"` continues to steer without false stop!
  const pStop = updateUtteranceStopPreview(undefined, "停一下", isEmergencyStopUtterance, {
    voicedMs: 420,
  });
  assert.ok(pStop && !pStop.sawNonStopContinuation);
  assert.equal(isEmergencyStopUtterance("停一下", { partial: true }), false);
  const pCont = updateUtteranceStopPreview(
    pStop,
    "停一下，我想改成搜索 GitHub",
    isEmergencyStopUtterance,
    { voicedMs: 920 },
  );
  assert.ok(pCont && pCont.sawNonStopContinuation);
  assert.equal(
    isAmbiguousStopDraft("停一下，我想改成搜索 GitHub", { sawStopPreview: true }),
    false,
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "停一下，我想改成搜索 GitHub",
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: isEmergencyStopUtterance("停一下，我想改成搜索 GitHub"),
    }),
    "steer",
  );

  // Same-UID stop-preview re-arming (Astra Rev 2 P2): reverting from non-stop continuation back
  // to a standalone exact stop word (`停` / `取消` / `stop`) resets sawNonStopContinuation=false,
  // re-freezes partial dispatch, and requires fresh voiced evidence (>=160ms) to unfreeze again.
  for (const stopWord of ["停", "取消", "stop"]) {
    const pRearmed = updateUtteranceStopPreview(pCont, stopWord, isEmergencyStopUtterance, {
      voicedMs: 1650,
    });
    assert.ok(pRearmed);
    assert.equal(pRearmed.sawNonStopContinuation, false);
    assert.equal(pRearmed.stopVoicedMs, 1650);
    assert.equal(
      shouldDispatchPartialSteer({
        text: stopWord,
        actWhileSpeaking: true,
        voiceAutoSend: true,
        isStopPreview: !pRearmed.sawNonStopContinuation,
        isNoise: false,
        statusActive: true,
        bargeInActive: true,
      }),
      false,
    );
    // Trailing-silence drift (<160ms additional voiced audio) stays frozen and conflicting.
    const pDrift = updateUtteranceStopPreview(pRearmed, "平一下继续试试看", isEmergencyStopUtterance, {
      voicedMs: 1700,
    });
    assert.equal(pDrift?.sawNonStopContinuation, false);
    assert.equal(
      isConflictingStopPreviewFinal(pDrift, "平一下继续试试看", isEmergencyStopUtterance, {
        voicedMs: 1720,
      }),
      true,
    );
    // Genuine subsequent speech (>=160ms fresh voiced audio) unfreezes cleanly again.
    const pResumed = updateUtteranceStopPreview(
      pRearmed,
      "停一下，我想改成搜索 OpenAI",
      isEmergencyStopUtterance,
      { voicedMs: 1900 },
    );
    assert.equal(pResumed?.sawNonStopContinuation, true);
  }
});

test("P0 real-audio boundary fixes: natural completion preserves in-flight follow-up, stop/fail/new-run stays blocked, and overlapping steer keeps barge-in", () => {
  // 1. Single-source stale-run guard: natural completion (idle + matching lastCompletedRunId
  //    + unchanged stop_epoch) allows an already-started follow-up utterance to launch next task.
  assert.equal(
    isStaleEndedRunUtterance({
      statusActive: false,
      currentRunId: 1,
      originRunId: 1,
      lastCompletedRunId: 1,
      staleAfterStop: false,
      staleFromStopEpoch: false,
    }),
    false,
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "然后提这个 issue",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      originRunId: 1,
      currentRunId: 1,
      lastCompletedRunId: 1,
    }),
    "start",
  );

  // 2. Safety controls MUST remain 100% blocked:
  //    - explicit stop (`staleAfterStop` or `staleFromStopEpoch`),
  //    - failed/cancelled run (`lastCompletedRunId` is null/undefined),
  //    - newer active run (`currentRunId !== originRunId`),
  //    - different completed run (`lastCompletedRunId !== originRunId`).
  assert.equal(
    isStaleEndedRunUtterance({
      statusActive: false,
      currentRunId: 1,
      originRunId: 1,
      lastCompletedRunId: 1,
      staleAfterStop: true,
    }),
    true,
  );
  assert.equal(
    isStaleEndedRunUtterance({
      statusActive: false,
      currentRunId: 1,
      originRunId: 1,
      lastCompletedRunId: 1,
      staleFromStopEpoch: true,
    }),
    true,
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "然后提这个 issue",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      originRunId: 1,
      currentRunId: 1,
      lastCompletedRunId: null,
    }),
    "ignore",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "然后提这个 issue",
      statusActive: true,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      originRunId: 1,
      currentRunId: 2,
      lastCompletedRunId: 1,
    }),
    "ignore",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "然后提这个 issue",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: false,
      originRunId: 1,
      currentRunId: 2,
      lastCompletedRunId: 2,
    }),
    "ignore",
  );
  // Emergency stop ALWAYS wins even on a stale/ended run.
  assert.equal(
    decideVoiceFinalRoute({
      text: "停止",
      statusActive: false,
      bargeInActive: false,
      voiceAutoSend: true,
      isStop: true,
      originRunId: 1,
      currentRunId: 2,
      lastCompletedRunId: null,
      staleAfterStop: true,
    }),
    "stop",
  );

  // 3. Single-source wire protocol checks: AudioStreamHandle preserves authoritative
  //    origin_run_id (int | null | omitted) + stop_epoch + audioSessionId, and MySkyHudClient
  //    forwards voice metadata on task.start / task.steer without affecting manual text submits.
  const origWs = globalThis.WebSocket;
  const origWin = globalThis.window;
  let lastSocket = null;
  class MockWs {
    static OPEN = 1;
    static CLOSED = 3;
    constructor(url) {
      this.url = url;
      this.readyState = MockWs.OPEN;
      this.sent = [];
      lastSocket = this;
    }
    send(data) {
      this.sent.push(JSON.parse(data));
    }
    close() {
      this.readyState = MockWs.CLOSED;
    }
  }
  globalThis.WebSocket = MockWs;
  globalThis.window = {
    setTimeout: globalThis.setTimeout.bind(globalThis),
    clearTimeout: globalThis.clearTimeout.bind(globalThis),
    setInterval: () => 1,
    clearInterval: () => {},
  };
  try {
    const speechMetas = [];
    const partialMetas = [];
    const finalPayloads = [];
    const handle = new AudioStreamHandle("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud-audio", {
      onReady() {},
      onSpeechStart(_barge, _uid, meta) {
        speechMetas.push(meta);
      },
      onPartial(_txt, _uid, _inc, _ms, meta) {
        partialMetas.push(meta);
      },
      onFinal(payload) {
        finalPayloads.push(payload);
      },
      onUnavailable() {},
      onClose() {},
    });
    const audioSock = lastSocket;
    audioSock.onmessage?.({
      data: JSON.stringify({ type: "audio.ready", audio_session_id: "as-auth-1", flush_ack: true }),
    });
    audioSock.onmessage?.({
      data: JSON.stringify({ type: "barge_in", utterance_id: 2, origin_run_id: 1, stop_epoch: 0 }),
    });
    audioSock.onmessage?.({
      data: JSON.stringify({
        type: "transcript.partial",
        utterance_id: 2,
        text: "再打开浏览器",
        origin_run_id: 2,
        stop_epoch: 0,
      }),
    });
    audioSock.onmessage?.({
      data: JSON.stringify({
        type: "transcript.final",
        utterance_id: 2,
        text: "再打开浏览器搜索示例",
        origin_run_id: null,
        stop_epoch: 0,
      }),
    });
    assert.deepEqual(speechMetas, [{ originRunId: 1, stopEpoch: 0 }]);
    assert.deepEqual(partialMetas, [{ originRunId: 2, stopEpoch: 0 }]);
    assert.equal(finalPayloads[0].originRunId, null);
    assert.equal(finalPayloads[0].stopEpoch, 0);
    assert.equal(finalPayloads[0].audioSessionId, "as-auth-1");
    handle.closeImmediate();

    const hudClient = new MySkyHudClient("http://127.0.0.1:8000", "ws://127.0.0.1:8000/ws/hud", {
      onConnectionChange() {},
      onSnapshot() {},
      onStatus() {},
      onSettings() {},
      onConfirmRequest() {},
      onConfirmResolved() {},
      onNotice() {},
    });
    hudClient.connect();
    const hudSock = lastSocket;
    assert.equal(hudClient.startGoal("手动任务"), true);
    assert.equal(
      hudClient.startGoal("语音任务", undefined, {
        stopEpoch: 0,
        utteranceId: "2",
        audioSessionId: "as-auth-1",
      }),
      true,
    );
    assert.equal(hudClient.steerGoal("手动改口"), true);
    assert.equal(
      hudClient.steerGoal("语音改口", {
        stopEpoch: 0,
        utteranceId: "2",
        audioSessionId: "as-auth-1",
        originRunId: 2,
      }),
      true,
    );
    assert.equal(hudClient.bargeIn(), true);
    assert.equal(
      hudClient.bargeIn({
        stopEpoch: 0,
        utteranceId: "2",
        audioSessionId: "as-auth-1",
        originRunId: 2,
      }),
      true,
    );
    assert.equal(hudClient.holdBargeIn(2, "error"), true);
    assert.equal(
      hudClient.holdBargeIn(2, "speech", {
        stopEpoch: 0,
        utteranceId: "2",
        audioSessionId: "as-auth-1",
        originRunId: 2,
      }),
      true,
    );
    assert.deepEqual(hudSock.sent, [
      { type: "task.start", goal: "手动任务" },
      {
        type: "task.start",
        goal: "语音任务",
        stop_epoch: 0,
        utterance_id: "2",
        audio_session_id: "as-auth-1",
      },
      { type: "task.steer", text: "手动改口" },
      {
        type: "task.steer",
        text: "语音改口",
        stop_epoch: 0,
        utterance_id: "2",
        audio_session_id: "as-auth-1",
        origin_run_id: 2,
      },
      { type: "task.barge_in" },
      {
        type: "task.barge_in",
        stop_epoch: 0,
        utterance_id: "2",
        audio_session_id: "as-auth-1",
        origin_run_id: 2,
      },
      { type: "task.barge_in_hold", reason: "error", run_id: 2 },
      {
        type: "task.barge_in_hold",
        reason: "speech",
        run_id: 2,
        stop_epoch: 0,
        utterance_id: "2",
        audio_session_id: "as-auth-1",
        origin_run_id: 2,
      },
    ]);
    hudClient.disconnect();
  } finally {
    globalThis.WebSocket = origWs;
    globalThis.window = origWin;
  }

  // 4. Cross-WS lag (Neon P1-1(b)): awaitingStartedRunStatus preserves a self-started streaming_init
  //    final when /ws/hud-audio beats /ws/hud status(run_id=2), while still blocking stop_epoch/staleAfterStop.
  assert.equal(
    decideVoiceFinalRoute({
      text: "再打开浏览器搜索示例",
      statusActive: false,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      originRunId: 2,
      currentRunId: 1,
      lastCompletedRunId: 1,
      awaitingStartedRunStatus: true,
    }),
    "steer",
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: "再打开浏览器搜索示例",
      statusActive: false,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      originRunId: 2,
      currentRunId: 1,
      lastCompletedRunId: 1,
      staleAfterStop: true,
      awaitingStartedRunStatus: true,
    }),
    "ignore",
  );

  // 5. Source wiring verification in useHudVoice.ts & shared/types.ts:
  //    - overlapping `steerGoal` keeps barge-in alive when `openUtteranceIdsRef.current.size > 0`,
  //    - authoritative `syncAuthoritativeUtteranceMeta` + `voiceMeta` propagation wired end-to-end,
  //    - premature origin-run deletion on partial (`trackedPartialOriginRunId === lastCompletedNow`) is GONE.
  const voiceHookSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/useHudVoice.ts"),
    "utf8",
  );
  assert.match(voiceHookSrc, /isStaleEndedRunUtterance\(/);
  assert.match(voiceHookSrc, /syncAuthoritativeUtteranceMeta\(/);
  assert.match(voiceHookSrc, /last_completed_run_id/);
  assert.match(voiceHookSrc, /submitGoal\(clean, voiceMeta\)/);
  assert.match(voiceHookSrc, /steerGoal\(clean, \{ voiceMeta \}\)/);
  assert.equal(voiceHookSrc.includes("trackedPartialOriginRunId === lastCompletedNow"), false);
  assert.match(voiceHookSrc, /clientRef\.current\?\.bargeIn\(speechVoiceMeta\)/);
  assert.match(voiceHookSrc, /clientRef\.current\?\.holdBargeIn\(runId, "speech", speechVoiceMeta\)/);
  assert.match(
    voiceHookSrc,
    /onSpeechStart:[\s\S]{0,650}isStaleEndedRunUtterance\(\{[\s\S]{0,300}awaitingStartedRunStatus:\s*awaitingStartedSpeechStatus/,
  );
  assert.match(
    voiceHookSrc,
    /const awaitingStartedRunStatus = Boolean\(\s*typeof payload\.originRunId === "number" &&\s*\(typeof currentRunId !== "number" \|\| payload\.originRunId > currentRunId\),/,
  );
  assert.match(
    voiceHookSrc,
    /hasMatchingOpenUtterance\(payload\.utteranceId\) && statusRef\.current\?\.active[\s\S]{0,700}if \(!voiceMeta\.audioSessionId\)\s*\{\s*clientRef\.current\?\.bargeIn\(voiceMeta\);/,
  );
  // Pre-PR polish: zero bare `bargeIn()` / `holdBargeIn(..., "draft")` calls, full voiceMeta
  // propagation across draft, stopPreviewConflict, partial stop-preview freeze & error holds,
  // and deduplicated `isStatusActWhileSpeaking` helper across HUD files.
  assert.equal(voiceHookSrc.includes("clientRef.current?.bargeIn()"), false);
  assert.equal(voiceHookSrc.includes('holdBargeIn(effectiveRunId, "draft")'), false);
  assert.match(voiceHookSrc, /ensureBargeInActive\(voiceMeta\)/);
  assert.match(voiceHookSrc, /clientRef\.current\?\.holdBargeIn\(effectiveRunId, "draft", voiceMeta\)/);
  assert.match(voiceHookSrc, /ensureBargeInActive\(currentVoiceMeta\)/);
  assert.match(voiceHookSrc, /preserveBargeInHoldOnError\(false, currentVoiceMeta\)/);
  assert.match(
    voiceHookSrc,
    /clientRef\.current\?\.holdBargeIn\(effectiveRunId, "error", voiceMeta\)/,
  );
  assert.match(
    voiceHookSrc,
    /clientRef\.current\?\.bargeIn\(\{\s*stopEpoch:\s*uttStopEpoch,\s*utteranceId,\s*audioSessionId,\s*originRunId:\s*trackedPartialOriginRunId,\s*\}\)/,
  );
  assert.equal(isStatusActWhileSpeaking(null), true);
  assert.equal(isStatusActWhileSpeaking(undefined), true);
  assert.equal(isStatusActWhileSpeaking({ streaming_init: false, act_while_speaking: false }), false);
  assert.equal(isStatusActWhileSpeaking({ streaming_init: true, act_while_speaking: false }), true);
  assert.equal(isStatusActWhileSpeaking({ streaming_init: false, act_while_speaking: true }), true);
  assert.match(voiceHookSrc, /isStatusActWhileSpeaking\(statusRef\.current\)/);
  const hudAppSrcForCheck = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/HudApp.tsx"),
    "utf8",
  );
  assert.match(hudAppSrcForCheck, /isStatusActWhileSpeaking\(status\)/);
  const sharedTypesSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/shared/types.ts"),
    "utf8",
  );
  assert.match(sharedTypesSrc, /last_completed_run_id\?:\s*number\s*\|\s*null/);
  assert.match(sharedTypesSrc, /stop_epoch\?:\s*number/);
});

test("P1/P0 alignment: correction openers never immediate-stop mid-speech and protected target copy humanizes cleanly", () => {
  // 1. Steering/correction openers ("不对"/"哦不对"/"等等"/"wait") and the 6 ambiguous openers
  //    never trigger immediate partial stop, while standalone finalized utterances still stop.
  for (const opener of [
    "不对",
    "不对。",
    "哦不对。",
    "哦，不对。",
    "等等",
    "等等！",
    "wait",
    "Wait.",
    "停",
    "停下",
    "停止",
    "取消",
    "stop",
    "cancel",
  ]) {
    assert.equal(isEmergencyStopUtterance(opener, { partial: true }), false, opener);
    assert.equal(isEmergencyStopUtterance(opener), true, opener);
  }
  assert.equal(isEmergencyStopUtterance("wait, open calculator"), false);
  assert.equal(isAmbiguousStopDraft("wait open calculator"), false);

  // 2. Real-world correction stream: 74ms partial "不对。" -> full correction steers cleanly,
  //    never stopping or swallowing the second clause.
  const fullCorrection = "不对，先别搜那个，改成打开计算器";
  assert.equal(isEmergencyStopUtterance(fullCorrection, { partial: true }), false);
  assert.equal(isEmergencyStopUtterance(fullCorrection), false);
  assert.equal(isEmergencyStopUtterance("哦不对，改成打开计算器"), false);
  assert.equal(isEmergencyStopUtterance("等等，先别搜那个，改成打开计算器"), false);

  const preview74 = updateUtteranceStopPreview(undefined, "不对。", isEmergencyStopUtterance, {
    voicedMs: 74,
  });
  assert.ok(preview74 && preview74.sawNonStopContinuation === false);
  const previewCont = updateUtteranceStopPreview(
    preview74,
    fullCorrection,
    isEmergencyStopUtterance,
    { voicedMs: 1100 },
  );
  assert.ok(previewCont && previewCont.sawNonStopContinuation === true);
  assert.equal(isAmbiguousStopDraft(fullCorrection, { sawStopPreview: true }), false);
  assert.equal(
    isConflictingStopPreviewFinal(previewCont, fullCorrection, isEmergencyStopUtterance, {
      voicedMs: 1200,
    }),
    false,
  );
  assert.equal(
    decideVoiceFinalRoute({
      text: fullCorrection,
      statusActive: true,
      bargeInActive: true,
      voiceAutoSend: true,
      isStop: false,
      staleAfterStop: false,
    }),
    "steer",
  );

  // 3. Standalone short hard stops ("停" / "别动") remain responsive, and useHudVoice respects
  //    chunkTruncated when checking emergency stops so truncated openers never falsely abort.
  assert.equal(isEmergencyStopUtterance("别动", { partial: true }), true);
  assert.equal(isEmergencyStopUtterance("别动"), true);
  assert.equal(isEmergencyStopUtterance("停"), true);
  const useHudVoiceSrc = fs.readFileSync(
    path.resolve(import.meta.dirname, "../src/hud/useHudVoice.ts"),
    "utf8",
  );
  assert.match(
    useHudVoiceSrc,
    /isEmergencyStopUtterance\(\s*text\s*,\s*\{\s*partial:\s*Boolean\(payload\.chunkTruncated\)\s*\}\s*\)/,
  );

  // 4. Cross-window protected target & drag safety copy humanization.
  assert.equal(
    humanizeNoticeText("blocked: protected target window"),
    "目标窗口受保护，已暂停操作。",
  );
  assert.equal(
    humanizeNoticeText("blocked: unable to verify macOS drag target window"),
    "无法确认拖动目标窗口，已暂停操作。",
  );
  assert.equal(
    humanizeNoticeText("blocked: macOS target window changed before input"),
    "目标窗口在操作前发生变化，已暂停操作。",
  );
  assert.equal(
    humanizeNoticeText(
      "blocked: macOS independent activation unavailable (drag_start requires moving the macOS pointer)",
    ),
    "拖拽暂不支持独立绿光标激活，已暂停（未移动系统鼠标）。",
  );
});
