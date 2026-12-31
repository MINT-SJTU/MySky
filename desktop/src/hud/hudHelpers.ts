import { BARGE_IN_DRAFT_HINT, BARGE_IN_VOICE_HINT, LIVE_ACT_VOICE_HINT } from "../shared/copy.ts";
import type { ConfirmRequest, EngineState, HudLayout, HudStatus, NoticeItem, VoiceChannel } from "../shared/types";

export const MAX_UTTERANCE_CHUNKS = 8;
export const MAX_UTTERANCE_CHARS = 1200;
export const UTTERANCE_CHUNK_TTL_MS = 20_000;
export const MAX_TRACKED_UTTERANCE_IDS = 64;
export const MIN_PARTIAL_STEER_CHARS = 4;
export const MIN_PARTIAL_STEER_DELTA_CHARS = 2;
export const VOICE_SPEECH_RMS_THRESHOLD = 0.014;
export const VOICE_SPEECH_HOLD_MS = 380;
export const LEVEL_BAR_WEIGHTS: readonly number[] = [0.52, 0.88, 1.0, 0.78, 0.46];
export const HUD_MOTION_TIMINGS = Object.freeze({
  expandMs: 255,
  collapseMs: 205,
  windowShrinkDelayMs: 220,
  bodyRevealDelayMs: 52,
});

export interface PendingUtterance {
  key: string;
  parts: string[];
  lastIndex: number;
  timer: number | null;
}

export type HudKeyAction = "confirm_approve" | "confirm_reject" | "emergency_stop" | "collapse" | "none";
export type HudMood = "offline" | "confirm" | "listening" | "waiting" | "running" | "idle";
export type HudVisualTone = HudMood | "barge_in" | "error" | "done";
export type VoiceActivityPhase = "off" | "connecting" | "listening" | "speaking" | "barge_in";
export type SpeechStartAction = "barge_in" | "listen";
export type VoiceFinalRoute = "stop" | "steer" | "start" | "draft" | "resume" | "ignore" | "defer";
export type BargeInHoldReason = "draft" | "error";
export type TextSubmitRoute = "start" | "steer" | "ignore";
export type VoiceSettingsChangeAction =
  | "none"
  | "teardown_graceful"
  | "teardown_immediate"
  | "reconnect_graceful"
  | "reconnect_immediate"
  | "defer_reopen_switch"
  | "defer_reopen_off";

const PARTIAL_STEER_NORM_RE = /[，,。.！!？?、；;：:\s"'“”‘’()（）[\]【】…]+/g;
const STEER_NOTICE_RE = /^已实时纠偏[：:]/;
const normSteer = (raw: string) => (raw || "").trim().replace(PARTIAL_STEER_NORM_RE, "");

export function isUnpromotedStreamingInitStatus(
  status: Pick<HudStatus, "active" | "barge_in" | "goal" | "streaming_init"> | null | undefined,
  startedIdleStreamingRun = false,
): boolean {
  if (status?.streaming_init === true) return true;
  const hasGoal = Boolean((status?.goal || "").trim());
  return Boolean((status?.active && status?.barge_in && !hasGoal) || (startedIdleStreamingRun && !hasGoal));
}

export function shouldDispatchPartialSteer(params: {
  text: string;
  prevDispatchedText?: string;
  actWhileSpeaking: boolean;
  voiceAutoSend: boolean;
  isStopPreview: boolean;
  isNoise: boolean;
  audioIncomplete?: boolean;
  statusActive?: boolean;
  bargeInActive?: boolean;
  isIdleStreamingRun?: boolean;
  utteranceStopEpoch?: number;
  currentStopEpoch?: number;
}): boolean {
  if (!params.actWhileSpeaking || !params.voiceAutoSend || params.isStopPreview || params.isNoise || params.audioIncomplete) {
    return false;
  }
  if (
    typeof params.utteranceStopEpoch === "number" &&
    typeof params.currentStopEpoch === "number" &&
    params.utteranceStopEpoch !== params.currentStopEpoch
  ) {
    return false;
  }
  if (params.statusActive && !params.bargeInActive && !params.isIdleStreamingRun) return false;
  const norm = normSteer(params.text);
  if (norm.length < MIN_PARTIAL_STEER_CHARS) return false;
  if (params.prevDispatchedText !== undefined) {
    const prev = normSteer(params.prevDispatchedText);
    if (norm === prev) return false;
    if (norm.startsWith(prev)) return norm.length - prev.length >= MIN_PARTIAL_STEER_DELTA_CHARS;
    const minLen = Math.min(norm.length, prev.length);
    let p = 0;
    while (p < minLen && norm[p] === prev[p]) p += 1;
    let s = 0;
    while (s < minLen - p && norm[norm.length - 1 - s] === prev[prev.length - 1 - s]) s += 1;
    if (Math.max(norm.length, prev.length) - p - s < MIN_PARTIAL_STEER_DELTA_CHARS) return false;
  }
  return true;
}

export function isStatusActWhileSpeaking(
  status: Pick<HudStatus, "streaming_init" | "act_while_speaking"> | null | undefined,
): boolean {
  return status?.streaming_init === true || status?.act_while_speaking !== false;
}

export interface BargeInHintParams {
  actWhileSpeaking?: boolean;
  statusActWhileSpeaking?: boolean;
  status?: Pick<HudStatus, "streaming_init" | "act_while_speaking"> | null;
  voiceAutoSend?: boolean;
  holdReason?: BargeInHoldReason | null;
  stopPreviewFrozen?: boolean;
  voiceActive?: boolean;
}

export function isLiveActWhileSpeakingBargeIn(
  params: BargeInHintParams & { statusActive: boolean; statusBargeIn?: boolean; bargeInActive?: boolean },
): boolean {
  const statusAllows =
    params.statusActWhileSpeaking !== undefined ? params.statusActWhileSpeaking : isStatusActWhileSpeaking(params.status);
  return Boolean(
    params.statusActive &&
      (params.statusBargeIn || params.bargeInActive) &&
      params.actWhileSpeaking &&
      statusAllows !== false &&
      params.voiceAutoSend &&
      !params.holdReason &&
      !params.stopPreviewFrozen &&
      params.voiceActive !== false,
  );
}

export function resolveBargeInVoiceHint(params: BargeInHintParams): string {
  if (params.holdReason === "draft") return BARGE_IN_DRAFT_HINT;
  return isLiveActWhileSpeakingBargeIn({ ...params, statusActive: true, bargeInActive: true })
    ? LIVE_ACT_VOICE_HINT
    : BARGE_IN_VOICE_HINT;
}

export function decideVoiceSettingsChangeAction(params: {
  prevChannel: VoiceChannel;
  nextChannel: VoiceChannel;
  audioConfigChanged?: boolean;
  micOn: boolean;
  micStarting: boolean;
  drainingReopen: boolean;
}): VoiceSettingsChangeAction {
  const affects = params.prevChannel !== params.nextChannel || (Boolean(params.audioConfigChanged) && params.nextChannel !== "off");
  if (!affects || (!params.micOn && !params.micStarting)) return "none";
  if (params.drainingReopen) return params.nextChannel === "off" ? "defer_reopen_off" : "defer_reopen_switch";
  if (params.nextChannel === "off") return params.micOn ? "teardown_graceful" : "teardown_immediate";
  return params.micOn ? "reconnect_graceful" : "reconnect_immediate";
}

export function formatVoiceSettingsChangeToast(params: {
  action: "defer_reopen_switch" | "reconnect_graceful" | "reconnect_immediate";
  channelChanged: boolean;
  asrModelChanged: boolean;
  audioTuningChanged: boolean;
}): string {
  const suffix = params.action === "defer_reopen_switch" ? "，收尾后自动重连" : "";
  if (params.channelChanged) return `已切换为本机极速识别${suffix}`;
  if (params.asrModelChanged && !params.audioTuningChanged) return `已切换本地语音模型${suffix}`;
  if (params.asrModelChanged && params.audioTuningChanged) return `已更新本地语音模型与收音设置${suffix}`;
  return `已更新降噪与收音设置${suffix}`;
}

export function decideSpeechStartAction(params: { statusActive: boolean; bargeInActive: boolean }): SpeechStartAction {
  return params.statusActive && !params.bargeInActive ? "barge_in" : "listen";
}

const isMatchingRun = (bargeInRunId: number | null | undefined, curRunId: number | null | undefined) =>
  typeof bargeInRunId !== "number" || bargeInRunId === curRunId;

export function isStaleEndedRunUtterance(params: {
  statusActive: boolean;
  currentRunId?: number | null;
  originRunId?: number | null;
  lastCompletedRunId?: number | null;
  staleAfterStop?: boolean;
  staleFromStopEpoch?: boolean;
  awaitingStartedRunStatus?: boolean;
}): boolean {
  if (params.staleAfterStop || params.staleFromStopEpoch) return true;
  if (typeof params.originRunId !== "number" || params.awaitingStartedRunStatus) return false;
  if (!params.statusActive && typeof params.lastCompletedRunId === "number" && params.originRunId === params.lastCompletedRunId) {
    return false;
  }
  return !params.statusActive || params.currentRunId !== params.originRunId;
}

export function decideVoiceFinalRoute(params: {
  text: string;
  statusActive: boolean;
  bargeInActive: boolean;
  voiceAutoSend: boolean;
  isStop: boolean;
  audioError?: boolean;
  suppressed?: boolean;
  isNoise?: boolean;
  audioIncomplete?: boolean;
  discarded?: boolean;
  holdReason?: BargeInHoldReason | null;
  hasNewerActiveSpeech?: boolean;
  bargeInRunId?: number | null;
  currentRunId?: number | null;
  originRunId?: number | null;
  lastCompletedRunId?: number | null;
  staleAfterStop?: boolean;
  awaitingStartedRunStatus?: boolean;
  stopPreviewConflict?: boolean;
  holdAsDraft?: boolean;
}): VoiceFinalRoute {
  if (params.isStop) return "stop";
  if (params.audioError || isStaleEndedRunUtterance(params)) return "ignore";
  if (params.stopPreviewConflict) return params.holdAsDraft && params.text.trim() && !params.isNoise ? "draft" : "ignore";
  const canResume =
    params.statusActive &&
    params.bargeInActive &&
    !params.holdReason &&
    !params.hasNewerActiveSpeech &&
    isMatchingRun(params.bargeInRunId, params.currentRunId);
  if (params.suppressed || params.audioIncomplete || params.discarded || !params.text.trim() || params.isNoise) {
    return canResume ? "resume" : "ignore";
  }
  if (params.hasNewerActiveSpeech) return "defer";
  if (!params.voiceAutoSend || params.holdAsDraft) return "draft";
  return params.statusActive || params.awaitingStartedRunStatus ? "steer" : "start";
}

export function formatAudioFinalErrorToast(
  _error: string,
  opts: { statusActive: boolean; bargeInActive: boolean },
): string {
  return opts.statusActive && opts.bargeInActive
    ? "语音传输异常，任务已保持暂停，请重试或改用文字"
    : "语音识别异常，请重试";
}

export function decideTextSubmitRoute(params: { text: string; statusActive: boolean }): TextSubmitRoute {
  return !params.text.trim() ? "ignore" : params.statusActive ? "steer" : "start";
}

export function shouldResumeBargeInOnTeardown(params: {
  statusActive: boolean;
  bargeInActive: boolean;
  stoppingTask?: boolean;
  gracefulDrainActive?: boolean;
  holdReason?: BargeInHoldReason | null;
  bargeInRunId?: number | null;
  currentRunId?: number | null;
}): boolean {
  return Boolean(
    params.statusActive &&
      params.bargeInActive &&
      !params.stoppingTask &&
      !params.gracefulDrainActive &&
      !params.holdReason &&
      isMatchingRun(params.bargeInRunId, params.currentRunId),
  );
}

export function shouldClearLocalBargeInOnStatus(params: {
  bargeInActive: boolean;
  prevStatusActive?: boolean;
  statusActive: boolean;
  prevBackendBargeIn: boolean;
  backendBargeIn: boolean;
  bargeInRunId?: number | null;
  currentRunId?: number | null;
}): boolean {
  if (!params.bargeInActive) return false;
  if (!params.statusActive || !isMatchingRun(params.bargeInRunId, params.currentRunId)) return true;
  if (params.prevStatusActive === false && !params.backendBargeIn && params.bargeInRunId == null) return true;
  return Boolean(params.prevBackendBargeIn && !params.backendBargeIn);
}

export function rememberBoundedId(set: Set<string>, id: string): void {
  if (!id) return;
  set.delete(id);
  set.add(id);
  while (set.size > MAX_TRACKED_UTTERANCE_IDS) set.delete(set.values().next().value as string);
}

export function rememberBoundedEntry<K, V>(
  map: Map<K, V>,
  key: K,
  value: V,
  maxSize: number = MAX_TRACKED_UTTERANCE_IDS,
): void {
  map.delete(key);
  map.set(key, value);
  while (map.size > maxSize) map.delete(map.keys().next().value as K);
}

export function joinUtteranceParts(parts: string[]): string {
  let out = "";
  for (const raw of parts) {
    const piece = raw.trim();
    if (!piece) continue;
    out = !out
      ? piece
      : /[A-Za-z0-9]$/.test(out) && /^[A-Za-z0-9]/.test(piece)
        ? `${out} ${piece}`
        : `${out}${piece}`;
  }
  return out;
}

export type UtteranceMergeResult =
  | { ok: true; uttKey: string; chunkIdx: number; parts: string[]; joined: string; abandonedPrevKey: string | null }
  | { ok: false; reason: "missing_chunk" | "too_long"; abandonedPrevKey: string | null };

export function mergeUtteranceChunk(
  prev: Pick<PendingUtterance, "key" | "parts" | "lastIndex"> | null,
  params: { utteranceId?: string; chunkIndex?: number; text: string },
): UtteranceMergeResult {
  const uttKey = params.utteranceId ?? "__default__";
  const hasIndex = typeof params.chunkIndex === "number";
  const chunkIdx = hasIndex ? (params.chunkIndex as number) : 0;
  let abandonedPrevKey: string | null = null;
  let parts: string[];
  if (prev && prev.key === uttKey) {
    if (hasIndex && chunkIdx !== prev.lastIndex + 1) return { ok: false, reason: "missing_chunk", abandonedPrevKey: null };
    parts = params.text ? [...prev.parts, params.text] : [...prev.parts];
  } else {
    if (prev) abandonedPrevKey = prev.key;
    if (hasIndex && chunkIdx > 0) return { ok: false, reason: "missing_chunk", abandonedPrevKey };
    parts = params.text ? [params.text] : [];
  }
  const joined = joinUtteranceParts(parts);
  if (parts.length > MAX_UTTERANCE_CHUNKS || joined.length > MAX_UTTERANCE_CHARS) {
    return { ok: false, reason: "too_long", abandonedPrevKey };
  }
  return { ok: true, uttKey, chunkIdx, parts, joined, abandonedPrevKey };
}

export function classifyHudKeyAction(
  ev: Pick<KeyboardEvent, "key" | "code" | "repeat" | "isComposing" | "ctrlKey" | "metaKey" | "altKey">,
  opts: { hasConfirm: boolean; hasActiveTask: boolean; isExpanded: boolean; inputFocused: boolean },
): HudKeyAction {
  if (ev.repeat || ev.isComposing) return "none";
  if (ev.key === "Escape") return opts.hasActiveTask ? "emergency_stop" : opts.isExpanded && !opts.hasConfirm ? "collapse" : "none";
  if (!opts.hasConfirm || opts.inputFocused || ev.ctrlKey || ev.metaKey || ev.altKey) return "none";
  const lower = (ev.key || "").toLowerCase();
  if (lower === "n" || ev.code === "KeyN") return "confirm_reject";
  if (lower === "y") return "confirm_approve";
  if (ev.code === "KeyY" && (!lower || !/^[a-z]$/.test(lower)) && lower !== "process" && lower !== "dead") {
    return "confirm_approve";
  }
  return "none";
}

export interface HudMoodParams {
  connected: boolean;
  confirmReq: ConfirmRequest | null;
  voiceActive: boolean;
  engineState: EngineState;
  status: HudStatus | null;
  hasPendingStart: boolean;
  bargeInActive?: boolean;
  liveActWhileSpeaking?: boolean;
}

export function deriveHudMood(p: HudMoodParams): HudMood {
  if (!p.connected) return "offline";
  if (p.confirmReq) return "confirm";
  if (p.status?.active && (p.status?.barge_in || p.bargeInActive) && !p.liveActWhileSpeaking) return "waiting";
  if (p.voiceActive) return "listening";
  if (p.engineState === "waiting_user") return "waiting";
  return p.status?.active || p.hasPendingStart ? "running" : "idle";
}

export function deriveHudVisualTone(
  p: HudMoodParams & {
    dispatchError?: string;
    noticeKind?: NoticeItem["kind"] | null;
    toastText?: string;
    toastTone?: "info" | "warn" | "error";
  },
): HudVisualTone {
  if (p.connected && !p.confirmReq && p.status?.active && (p.status?.barge_in || p.bargeInActive) && !p.liveActWhileSpeaking) {
    return "barge_in";
  }
  const mood = deriveHudMood(p);
  if (mood !== "idle") return mood;
  if (p.dispatchError || (p.toastText && p.toastTone === "error") || p.noticeKind === "error") return "error";
  if (p.noticeKind === "done" && p.toastText && p.toastTone !== "error") return "done";
  return "idle";
}

export const quantizeAudioLevel = (rawLevel: number): number =>
  !Number.isFinite(rawLevel) || rawLevel <= 0 ? 0 : Math.round(Math.min(1, rawLevel) * 100) / 100;

export function deriveVoiceActivityPhase(p: {
  micOn: boolean;
  micStarting: boolean;
  isBargeIn: boolean;
  userSpeaking: boolean;
  hasLivePartial: boolean;
}): VoiceActivityPhase {
  if (p.isBargeIn) return "barge_in";
  if (p.micStarting && !p.micOn) return "connecting";
  if (!p.micOn) return "off";
  return p.userSpeaking || p.hasLivePartial ? "speaking" : "listening";
}

export function smoothAudioLevel(prev: number, rawLevel: number): number {
  const safePrev = Number.isFinite(prev) ? Math.max(0, Math.min(1, prev)) : 0;
  const norm = Number.isFinite(rawLevel) ? Math.max(0, Math.min(1, rawLevel * 5.2)) : 0;
  const shaped = norm <= 0 ? 0 : Math.pow(norm, 0.72);
  const next = safePrev + (shaped - safePrev) * (shaped >= safePrev ? 0.56 : 0.22);
  return next < 0.005 ? 0 : Math.min(1, next);
}

export function computeLevelBarScales(smoothedLevel: number, connecting: boolean): number[] {
  if (connecting) return [0.34, 0.56, 0.72, 0.52, 0.32];
  const energy = Math.max(0.14, Math.min(1, Number.isFinite(smoothedLevel) ? smoothedLevel : 0));
  return LEVEL_BAR_WEIGHTS.map((w, i) =>
    Number(Math.max(0.24, Math.min(1, 0.24 + energy * w * (1 + (i - 2) * 0.03 * energy) * 0.76)).toFixed(3)),
  );
}

export const sanitizeHudNoticeText = (text: string, suppressVoiceTranscript?: boolean): string =>
  suppressVoiceTranscript && text && STEER_NOTICE_RE.test(text.trim()) ? "已实时纠偏" : text;

export function deriveBriefText(p: {
  livePartial: string;
  toastText: string;
  lastRecognized: string;
  engineState: EngineState;
  statusActive: boolean;
  statusBargeIn?: boolean;
  bargeInText?: string;
  noticeText: string;
  hasPendingStart: boolean;
  voiceActive: boolean;
  voiceHint: string;
  suppressVoiceTranscript?: boolean;
}): string {
  const show = !p.suppressVoiceTranscript;
  if (show && p.livePartial) return p.livePartial;
  if (p.toastText) return p.toastText;
  if (show && p.lastRecognized) return p.lastRecognized;
  if (p.statusActive && p.statusBargeIn) return p.bargeInText || BARGE_IN_VOICE_HINT;
  if (p.engineState === "waiting_user") return "等待回复";
  if (p.statusActive) return sanitizeHudNoticeText(p.noticeText, p.suppressVoiceTranscript) || "处理中…";
  if (p.hasPendingStart) return "发送中…";
  if (p.voiceActive) return !show && p.livePartial ? "收音中" : p.voiceHint || "聆听中";
  return "";
}

export interface NativeAvCapabilitySummary {
  label: string;
  title: string;
}

export function formatNativeAvCapability(
  status: Pick<HudStatus, "action_format" | "video_stream_fps"> | null | undefined,
): NativeAvCapabilitySummary | null {
  if (!status) return null;
  const isSkydive = status.action_format === "skydive_17";
  const fps = status.video_stream_fps;
  const hasFps = typeof fps === "number" && Number.isFinite(fps) && fps > 0;
  if (!isSkydive && !hasFps) return null;
  const fpsStr = hasFps ? (Number.isInteger(fps) ? String(fps) : String(Number(fps.toFixed(1)))) : "";
  const labels = [...(isSkydive ? ["Skydive-17"] : []), ...(hasFps ? [`${fpsStr}fps`] : [])];
  const titles = [...(isSkydive ? ["Skydive-17 原生动作协议"] : []), ...(hasFps ? [`视频流 ${fpsStr} FPS`] : [])];
  return { label: labels.join(" · "), title: `全双工能力：${titles.join(" · ")}` };
}

export function computeHudLayout(p: {
  isOpen: boolean;
  isCollapsedActive: boolean;
  measuredHeight: number;
  hasCapabilityBadge?: boolean;
  hasCollapsedAlert?: boolean;
}): HudLayout {
  if (p.isOpen) {
    return { expanded: true, width: 392, height: Math.min(460, Math.max(p.hasCapabilityBadge ? 90 : 58, p.measuredHeight + 12)) };
  }
  if (p.hasCollapsedAlert) {
    return { expanded: false, width: 392, height: Math.min(180, Math.max(96, p.measuredHeight + 12)) };
  }
  return { expanded: false, width: p.isCollapsedActive ? 284 : 96, height: 50 };
}

export interface HudInteractiveRect {
  left: number;
  top: number;
  right: number;
  bottom: number;
}

export function normalizeReportedHudRects(rects: readonly HudInteractiveRect[]): HudInteractiveRect[] {
  return rects
    .filter(
      (r) =>
        Number.isFinite(r.left) &&
        Number.isFinite(r.top) &&
        Number.isFinite(r.right) &&
        Number.isFinite(r.bottom) &&
        r.right > r.left &&
        r.bottom > r.top,
    )
    .map((r) => ({ left: Math.floor(r.left), top: Math.floor(r.top), right: Math.ceil(r.right), bottom: Math.ceil(r.bottom) }));
}

export const serializeHudInteractiveRects = (rects: readonly HudInteractiveRect[]): string =>
  rects.map((r) => `${r.left},${r.top},${r.right},${r.bottom}`).join("|");
