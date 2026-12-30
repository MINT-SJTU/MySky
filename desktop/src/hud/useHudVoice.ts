import type React from "react";
import { useEffect, useMemo, useRef, useState } from "react";
import { buildMicAudioConstraints, MicStreamCapture } from "../shared/audio";
import {
  LOCAL_AUDIO_PARTIAL_INTERVAL_MS,
  type AudioFinalPayload,
  type AudioStreamHandle,
  type AudioUtteranceMeta,
  type MySkyHudClient,
  type VoiceCommandMeta,
} from "../shared/client";
import { BARGE_IN_DRAFT_HINT, BARGE_IN_VOICE_HINT, LIVE_ACT_VOICE_HINT } from "../shared/copy";
import {
  normalizeLocalAsrModel,
  type HudStatus,
  type LocalAsrModel,
  type NoticeItem,
  type UiSettings,
  type VoiceChannel,
  type VoiceDenoiseMode,
  type VoiceSensitivity,
} from "../shared/types";
import {
  decideSpeechStartAction,
  decideVoiceFinalRoute,
  decideVoiceSettingsChangeAction,
  deriveVoiceActivityPhase,
  formatAudioFinalErrorToast,
  formatVoiceSettingsChangeToast,
  isLiveActWhileSpeakingBargeIn,
  isStaleEndedRunUtterance,
  isUnpromotedStreamingInitStatus,
  mergeUtteranceChunk,
  quantizeAudioLevel,
  rememberBoundedEntry,
  rememberBoundedId,
  resolveBargeInVoiceHint,
  shouldClearLocalBargeInOnStatus,
  shouldDispatchPartialSteer,
  shouldResumeBargeInOnTeardown,
  UTTERANCE_CHUNK_TTL_MS,
  VOICE_SPEECH_HOLD_MS,
  VOICE_SPEECH_RMS_THRESHOLD,
  type BargeInHoldReason,
  type PendingUtterance,
} from "./hudHelpers";

export interface UseHudVoiceOptions {
  clientRef: React.MutableRefObject<MySkyHudClient | null>;
  statusRef: React.MutableRefObject<HudStatus | null>;
  settingsRef: React.MutableRefObject<UiSettings | null>;
  ttsSpeakingRef: React.MutableRefObject<boolean>;
  inputRef: React.MutableRefObject<HTMLInputElement | null>;
  statusActive: boolean;
  statusBargeIn: boolean;
  statusRunId?: number;
  statusStopEpoch?: number;
  actWhileSpeaking?: boolean;
  voiceAutoSend?: boolean;
  isRunning: boolean;
  ttsSpeaking: boolean;
  stopSpeech: () => void;
  stopTaskCore: (reason: string, opts?: { skipSend?: boolean }) => boolean;
  submitGoal: (rawText?: string, voiceMeta?: VoiceCommandMeta) => void;
  steerGoal: (text: string, steerOpts?: { isManualText?: boolean; voiceMeta?: VoiceCommandMeta }) => boolean;
  expandHud: (opts?: { focus?: boolean }) => void;
  scheduleDomFocus: (fn: () => void, delayMs?: number) => void;
  clearToast: () => void;
  showToast: (text: string, ms?: number, opts?: { tone?: "info" | "warn" | "error" }) => void;
  setInput: React.Dispatch<React.SetStateAction<string>>;
  setDispatchError: React.Dispatch<React.SetStateAction<string>>;
  setNotice: React.Dispatch<React.SetStateAction<NoticeItem | null>>;
  onVoiceError?: (text: string) => void;
}

interface UtteranceTrack {
  open?: boolean;
  originRunId?: number;
  stopEpoch?: number;
  stopPreviewFrozen?: boolean;
  lastPartialSteer?: string;
  idleStreaming?: boolean;
}

const INITIAL_UI = {
  micOn: false,
  micStarting: false,
  drainingReopen: false,
  audioLevel: 0,
  voiceHint: "",
  livePartial: "",
  lastRecognized: "",
  bargeInActive: false,
  bargeInHoldReason: null as BargeInHoldReason | null,
  stopPreviewFrozen: false,
  userSpeaking: false,
};
type VoiceUiState = typeof INITIAL_UI;

const createRuntimeState = (o: UseHudVoiceOptions) => ({
  ui: { ...INITIAL_UI } as VoiceUiState,
  pendingReopenToken: 0,
  bargeInRunId: null as number | null,
  prevBackendBargeIn: o.statusBargeIn,
  prevStatusActive: o.statusActive,
  lastStopEpoch: o.statusStopEpoch,
  audio: null as MicStreamCapture | null,
  stream: null as AudioStreamHandle | null,
  drainingStream: null as AudioStreamHandle | null,
  binding: null as { channel: VoiceChannel; localAsrModel: LocalAsrModel; denoiseMode: VoiceDenoiseMode; sensitivity: VoiceSensitivity } | null,
  abort: new AbortController(),
  pendingUtterance: null as PendingUtterance | null,
  utts: new Map<string, UtteranceTrack>(),
  settledIds: new Set<string>(),
  stoppedIds: new Set<string>(),
  deferred: null as { text: string; voiceMeta: VoiceCommandMeta; holdAsDraft: boolean } | null,
  activeSpeechUid: null as string | null,
  droppedAudioInFlight: false,
  timers: {} as { recognized?: number; speechHold?: number },
});
type VoiceRuntimeState = ReturnType<typeof createRuntimeState>;

const mergeEpoch = (a?: number, b?: number) => (typeof a === "number" && (b === undefined || a < b) ? a : b);

export function useHudVoice(opts: UseHudVoiceOptions) {
  const optsRef = useRef(opts);
  optsRef.current = opts;
  const [ui, setUi] = useState<VoiceUiState>(INITIAL_UI);
  const stateRef = useRef<VoiceRuntimeState | null>(null);
  stateRef.current ??= createRuntimeState(opts);
  const s = stateRef.current;

  const patchUi = (patch: Partial<VoiceUiState>) => {
    if (!(Object.keys(patch) as (keyof VoiceUiState)[]).some((k) => s.ui[k] !== patch[k])) return;
    s.ui = { ...s.ui, ...patch };
    setUi(s.ui);
  };
  const notifyError = (msg: string, ms = 3400, tone: "warn" | "error" = "error") => (optsRef.current.showToast(msg, ms, { tone }), optsRef.current.onVoiceError?.(msg));
  const setTimedUi = (key: "recognized" | "speechHold", onP: Partial<VoiceUiState>, offP: Partial<VoiceUiState>, ms?: number) => {
    if (s.timers[key] !== undefined) {
      window.clearTimeout(s.timers[key]);
      delete s.timers[key];
    }
    if (ms === undefined) return patchUi(offP);
    patchUi(onP);
    s.timers[key] = window.setTimeout(() => (delete s.timers[key], patchUi(offP)), ms);
  };
  const clearUserSpeaking = () => setTimedUi("speechHold", {}, { userSpeaking: false });
  const pulseUserSpeaking = (ms = VOICE_SPEECH_HOLD_MS) => setTimedUi("speechHold", { userSpeaking: true }, { userSpeaking: false }, ms);
  const clearRecognized = () => setTimedUi("recognized", {}, { lastRecognized: "" });
  const showRecognized = (text: string, ms = 3000) => setTimedUi("recognized", { lastRecognized: text }, { lastRecognized: "" }, ms);

  const touchUtt = (uid: string): UtteranceTrack => {
    const u = s.utts.get(uid) ?? {};
    rememberBoundedEntry(s.utts, uid, u);
    return u;
  };
  const anyUtt = (pred: (u: UtteranceTrack) => boolean) => {
    for (const u of s.utts.values()) if (pred(u)) return true;
    return false;
  };
  const clearIdleStreaming = (uid?: string) => {
    for (const u of uid ? [s.utts.get(uid)].filter((x): x is UtteranceTrack => Boolean(x)) : s.utts.values()) {
      delete u.idleStreaming;
      delete u.lastPartialSteer;
    }
  };
  const clearPendingUtterance = () => {
    if (s.pendingUtterance?.timer != null) window.clearTimeout(s.pendingUtterance.timer);
    s.pendingUtterance = null;
  };
  const clearUtteranceState = (includeStopPreview = false) => {
    if (includeStopPreview) (s.utts.clear(), patchUi({ stopPreviewFrozen: false }));
    else for (const [k, u] of s.utts) u.stopPreviewFrozen ? s.utts.set(k, { stopPreviewFrozen: true }) : s.utts.delete(k);
    s.activeSpeechUid = null;
  };
  const dropUidTracking = (uid?: string) => {
    if (!uid) return;
    const hadFrozen = Boolean(s.utts.get(uid)?.stopPreviewFrozen);
    s.utts.delete(uid);
    if (hadFrozen) patchUi({ stopPreviewFrozen: anyUtt((u) => Boolean(u.stopPreviewFrozen)) });
    if (s.activeSpeechUid === uid) s.activeSpeechUid = null;
  };
  const abortUtterance = (uid?: string, optsAbort?: { clearDeferred?: boolean; forcePending?: boolean }) => {
    if (optsAbort?.forcePending || !uid || s.pendingUtterance?.key === (uid ?? "__default__")) clearPendingUtterance();
    if (optsAbort?.clearDeferred) s.deferred = null;
    patchUi({ livePartial: "" });
    if (uid) rememberBoundedId(s.settledIds, uid);
  };
  const resetCaptureSessionState = () => {
    s.abort.abort();
    s.abort = new AbortController();
    clearPendingUtterance();
    s.deferred = null;
    s.settledIds.clear();
    s.stoppedIds.clear();
    clearUtteranceState(true);
    s.droppedAudioInFlight = false;
  };

  const getActiveBargeInHint = () =>
    resolveBargeInVoiceHint({
      actWhileSpeaking: optsRef.current.settingsRef.current?.act_while_speaking !== false,
      status: optsRef.current.statusRef.current,
      voiceAutoSend: optsRef.current.settingsRef.current?.voice_auto_send !== false,
      holdReason: s.ui.bargeInHoldReason,
      stopPreviewFrozen: anyUtt((u) => Boolean(u.stopPreviewFrozen)),
    });
  const isSameBargeInRun = (expectedRunId?: number | null) => {
    const curRid = optsRef.current.statusRef.current?.run_id;
    const rid =
      typeof expectedRunId === "number" && (typeof curRid !== "number" || expectedRunId > curRid)
        ? expectedRunId
        : curRid;
    return s.bargeInRunId === null || rid === undefined || s.bargeInRunId === rid;
  };
  const ensureBargeInActive = (voiceMeta?: VoiceCommandMeta): boolean => {
    if (s.ui.bargeInActive) return true;
    if (!optsRef.current.clientRef.current?.bargeIn(voiceMeta)) return false;
    const rid = typeof voiceMeta?.originRunId === "number" ? voiceMeta.originRunId : optsRef.current.statusRef.current?.run_id;
    s.bargeInRunId = typeof rid === "number" ? rid : null;
    patchUi({ bargeInActive: true });
    return true;
  };
  const clearBargeInState = () => {
    s.bargeInRunId = null;
    for (const u of s.utts.values()) delete u.stopPreviewFrozen;
    const h = s.ui.voiceHint;
    patchUi({
      bargeInActive: false,
      bargeInHoldReason: null,
      stopPreviewFrozen: false,
      ...(h === BARGE_IN_VOICE_HINT || h === LIVE_ACT_VOICE_HINT || h === BARGE_IN_DRAFT_HINT ? { voiceHint: s.ui.micOn ? "聆听中" : "" } : {}),
    });
  };
  const resumeBargeInIfNeeded = (ro?: { stoppingTask?: boolean; gracefulDrainActive?: boolean }): boolean => {
    const st = optsRef.current.statusRef.current;
    if (ro?.gracefulDrainActive || (s.ui.bargeInHoldReason && !ro?.stoppingTask && st?.active && isSameBargeInRun())) return false;
    const shouldResume = shouldResumeBargeInOnTeardown({
      statusActive: Boolean(st?.active),
      bargeInActive: s.ui.bargeInActive,
      stoppingTask: ro?.stoppingTask,
      gracefulDrainActive: ro?.gracefulDrainActive,
      holdReason: s.ui.bargeInHoldReason,
      bargeInRunId: s.bargeInRunId,
      currentRunId: st?.run_id,
    });
    if (s.ui.bargeInActive) clearBargeInState();
    return shouldResume ? Boolean(optsRef.current.clientRef.current?.resumeAfterBargeIn()) : false;
  };
  const isUnpromotedStreamingInit = (uid?: string) =>
    isUnpromotedStreamingInitStatus(optsRef.current.statusRef.current, uid ? Boolean(s.utts.get(uid)?.idleStreaming) : anyUtt((u) => Boolean(u.idleStreaming)));
  const discardUnpromotedStreamingInit = (uid?: string) => (clearIdleStreaming(uid), clearBargeInState(), optsRef.current.clientRef.current?.resumeAfterBargeIn());
  const preserveBargeInHoldOnError = (forceIdle = false, voiceMeta?: VoiceCommandMeta): boolean => {
    if (forceIdle || isUnpromotedStreamingInit()) return (discardUnpromotedStreamingInit(), false);
    const o = optsRef.current;
    const hold = Boolean(o.statusRef.current?.active && s.ui.bargeInActive && isSameBargeInRun());
    if (hold) {
      patchUi({ bargeInHoldReason: "error", ...(s.ui.micOn ? { voiceHint: BARGE_IN_VOICE_HINT } : {}) });
      o.clientRef.current?.holdBargeIn(s.bargeInRunId ?? o.statusRef.current?.run_id ?? null, "error", voiceMeta);
    }
    return hold;
  };
  const hasUnsettledSpeech = () =>
    Boolean(s.activeSpeechUid || anyUtt((u) => Boolean(u.open)) || s.deferred || s.pendingUtterance || s.drainingStream?.hasPendingDrain() || s.drainingStream?.hasUnfinalizedSpeech());
  const hasMatchingOpenUtterance = (excludeUid?: string): boolean => {
    const cur = optsRef.current.statusRef.current;
    const curRunId = typeof cur?.run_id === "number" ? cur.run_id : null;
    const curEpoch = typeof cur?.stop_epoch === "number" ? cur.stop_epoch : null;
    for (const [uid, u] of s.utts) {
      if (!u.open || (excludeUid && uid === excludeUid)) continue;
      if (curEpoch !== null && u.stopEpoch !== undefined && u.stopEpoch !== curEpoch) continue;
      if (cur?.active && curRunId !== null && u.originRunId !== undefined && u.originRunId !== curRunId) continue;
      return true;
    }
    return false;
  };
  const isAwaitingStartedRun = (originRunId?: number | null): boolean => {
    const c = optsRef.current.statusRef.current;
    return typeof originRunId === "number" && (typeof c?.run_id !== "number" || originRunId > c.run_id);
  };
  const isStaleEvent = (
    originRunId: number | null | undefined,
    uttStopEpoch: number | undefined,
    extra?: { staleAfterStop?: boolean; isIdleStreamingRun?: boolean; wireOriginRunId?: number | null },
  ): boolean => {
    const cur = optsRef.current.statusRef.current;
    return isStaleEndedRunUtterance({
      statusActive: Boolean(cur?.active),
      currentRunId: cur?.run_id,
      originRunId,
      lastCompletedRunId: cur?.last_completed_run_id,
      staleAfterStop: extra?.staleAfterStop,
      staleFromStopEpoch: typeof uttStopEpoch === "number" && typeof cur?.stop_epoch === "number" && uttStopEpoch !== cur.stop_epoch,
      awaitingStartedRunStatus: Boolean(
        (extra?.isIdleStreamingRun && cur?.active && cur?.streaming_init === true) || isAwaitingStartedRun(extra?.wireOriginRunId),
      ),
    });
  };
  const syncAuthoritativeUtteranceMeta = (uid: string | undefined, meta?: AudioUtteranceMeta): number | undefined => {
    const cur = optsRef.current.statusRef.current;
    const u = uid ? touchUtt(uid) : undefined;
    const ep = typeof meta?.stopEpoch === "number" ? meta.stopEpoch : u?.stopEpoch ?? (typeof cur?.stop_epoch === "number" ? cur.stop_epoch : undefined);
    if (u && ep !== undefined) u.stopEpoch = ep;
    if (!uid || !u) return ep;
    if (meta && Object.prototype.hasOwnProperty.call(meta, "originRunId")) {
      if (typeof meta.originRunId === "number") {
        if (u.originRunId === undefined || !u.idleStreaming || meta.originRunId >= u.originRunId) u.originRunId = meta.originRunId;
      } else if (meta.originRunId === null) delete u.originRunId;
    } else if (!isUnpromotedStreamingInit(uid) && cur?.active && typeof cur.run_id === "number" && u.originRunId === undefined) {
      u.originRunId = cur.run_id;
    }
    return ep;
  };

  const teardownAudio = (to?: { graceful?: boolean; stoppingTask?: boolean }) => {
    const graceful = Boolean(to?.graceful);
    const hadUnresolved = Boolean(!graceful && !to?.stoppingTask && (hasUnsettledSpeech() || s.stream?.hasUnfinalizedSpeech()));
    s.drainingStream?.closeImmediate();
    s.drainingStream = null;
    s.audio?.stop({ flushTail: graceful });
    s.audio = null;
    const stream = s.stream;
    s.stream = s.binding = null;
    let gracefulDrainActive = false;
    if (stream) {
      if (graceful) {
        gracefulDrainActive = stream.close({ graceful: true, drainTimeoutMs: 3000 });
        if (gracefulDrainActive) s.drainingStream = stream;
      } else stream.closeImmediate();
    }
    const hadIdle = anyUtt((u) => Boolean(u.idleStreaming));
    if (!graceful) resetCaptureSessionState();
    let discardedIdle = false;
    if (hadUnresolved && !to?.stoppingTask) {
      const wasHeld = Boolean(s.ui.bargeInHoldReason);
      const preserved = preserveBargeInHoldOnError(hadIdle);
      if (!preserved && hadIdle) discardedIdle = true;
      if (preserved && !wasHeld) notifyError("语音尚未收尾已中断，任务已保持暂停，请重试、改用文字或手动继续");
    }
    const resumed = resumeBargeInIfNeeded({ stoppingTask: to?.stoppingTask, gracefulDrainActive });
    if (!resumed && !discardedIdle && hadIdle && !to?.stoppingTask && !gracefulDrainActive) discardUnpromotedStreamingInit();
    clearUserSpeaking();
    if (!graceful) clearRecognized();
    patchUi({ micOn: false, micStarting: false, drainingReopen: false, audioLevel: 0, voiceHint: "", ...(!graceful ? { livePartial: "" } : {}) });
  };

  const resetForStop = (so?: { keepMic?: boolean }) => {
    clearPendingUtterance();
    s.deferred = null;
    clearBargeInState();
    clearUserSpeaking();
    if (!so?.keepMic) return teardownAudio({ graceful: false, stoppingTask: true });
    patchUi({ livePartial: "", ...(s.ui.micOn ? { voiceHint: "聆听中" } : {}) });
    clearRecognized();
    s.stream?.setActive(false, false, LOCAL_AUDIO_PARTIAL_INTERVAL_MS);
  };

  const triggerVoiceEmergencyStop = (so: { utteranceId?: string; fromPartial?: boolean; alreadyStopped?: boolean }) => {
    const o = optsRef.current;
    abortUtterance(so.utteranceId, { clearDeferred: true, forcePending: true });
    clearBargeInState();
    if (so.utteranceId) (dropUidTracking(so.utteranceId), rememberBoundedId(s.stoppedIds, so.utteranceId));
    if (!so.fromPartial) s.activeSpeechUid = null;
    s.droppedAudioInFlight = false;
    const keepMic = (!so.fromPartial || Boolean(so.utteranceId)) && o.settingsRef.current?.work_mode === "continuous" && s.ui.micOn;
    if (so.alreadyStopped) {
      resetForStop({ keepMic });
      o.stopTaskCore("voice_stop", { skipSend: true });
      o.showToast("已停止", 2000, { tone: "warn" });
      return;
    }
    if (o.statusRef.current?.active) {
      resetForStop({ keepMic });
      const sent = o.stopTaskCore("voice_stop");
      o.showToast(sent ? (so.fromPartial ? "已停止" : "已发送停止指令") : "连接断开，已尝试停止", 2000, { tone: sent ? "warn" : "error" });
    } else {
      if (!keepMic) teardownAudio({ graceful: false, stoppingTask: true });
      o.clientRef.current?.stopGoal("voice_stop");
      o.showToast("当前已停止", 1800, { tone: "info" });
    }
  };

  const routeFinal = (ov: Partial<Parameters<typeof decideVoiceFinalRoute>[0]> & { text: string }) => {
    const cur = optsRef.current.statusRef.current;
    return decideVoiceFinalRoute({
      statusActive: Boolean(cur?.active),
      bargeInActive: s.ui.bargeInActive,
      voiceAutoSend: optsRef.current.settingsRef.current?.voice_auto_send !== false,
      isStop: false,
      holdReason: s.ui.bargeInHoldReason,
      bargeInRunId: s.bargeInRunId,
      currentRunId: cur?.run_id,
      lastCompletedRunId: cur?.last_completed_run_id,
      ...ov,
    });
  };

  const dispatchResolvedVoiceText = (
    combinedText: string,
    payload: AudioFinalPayload,
    d?: { holdAsDraft?: boolean; voiceMeta?: VoiceCommandMeta; awaitingStartedRunStatus?: boolean },
  ) => {
    const clean = combinedText.trim();
    if (!clean) return;
    const o = optsRef.current;
    const cur = o.statusRef.current;
    const effOrigin = d?.voiceMeta && Object.prototype.hasOwnProperty.call(d.voiceMeta, "originRunId") ? d.voiceMeta.originRunId : payload.originRunId;
    const route = routeFinal({
      text: clean,
      isStop: Boolean(payload.isStop),
      holdAsDraft: Boolean(d?.holdAsDraft),
      hasNewerActiveSpeech: false,
      originRunId: effOrigin,
      staleAfterStop: payload.staleAfterStop,
      awaitingStartedRunStatus: d?.awaitingStartedRunStatus,
    });
    if (route === "stop") return triggerVoiceEmergencyStop({ utteranceId: payload.utteranceId, alreadyStopped: Boolean(payload.stopHandled) });
    if (route === "resume") return void resumeBargeInIfNeeded();
    if (route === "ignore") return;

    const voiceMeta: VoiceCommandMeta = d?.voiceMeta ?? {
      stopEpoch: payload.stopEpoch,
      utteranceId: payload.utteranceId,
      audioSessionId: payload.audioSessionId ?? s.stream?.getSessionId(),
      originRunId: effOrigin,
    };
    if (route === "draft") {
      if (isUnpromotedStreamingInit()) discardUnpromotedStreamingInit();
      else if (
        (cur?.active || Boolean(d?.awaitingStartedRunStatus)) &&
        ensureBargeInActive(voiceMeta) &&
        isSameBargeInRun(voiceMeta.originRunId)
      ) {
        patchUi({ bargeInHoldReason: "draft" });
        o.clientRef.current?.holdBargeIn(s.bargeInRunId ?? voiceMeta.originRunId ?? cur?.run_id ?? null, "draft", voiceMeta);
      }
      o.setInput(clean);
      if (s.ui.bargeInActive && s.ui.micOn) patchUi({ voiceHint: BARGE_IN_DRAFT_HINT });
      o.expandHud({ focus: true });
      return o.scheduleDomFocus(() => o.inputRef.current?.focus(), 60);
    }
    if (route === "steer") {
      if (!o.steerGoal(clean, { voiceMeta })) return;
      showRecognized(clean, 3000);
      if (hasMatchingOpenUtterance(payload.utteranceId) && o.statusRef.current?.active) {
        s.bargeInRunId = typeof o.statusRef.current?.run_id === "number" ? o.statusRef.current.run_id : null;
        patchUi({ bargeInActive: true, bargeInHoldReason: null, voiceHint: getActiveBargeInHint() });
        if (!voiceMeta.audioSessionId) o.clientRef.current?.bargeIn(voiceMeta);
      }
      return;
    }
    showRecognized(clean, 3000);
    o.submitGoal(clean, voiceMeta);
  };

  const handleFinalVoiceText = (payload: AudioFinalPayload) => {
    const o = optsRef.current;
    const text = payload.text.trim();
    const uid = payload.utteranceId;
    const track = uid ? s.utts.get(uid) : undefined;
    const originRunId = payload.originRunId !== undefined ? payload.originRunId : track?.originRunId;
    const startedIdle = Boolean(track?.idleStreaming);
    const uttStopEpoch = payload.stopEpoch ?? track?.stopEpoch;
    const unpromotedIdle = startedIdle || isUnpromotedStreamingInit(uid);
    const voiceMeta: VoiceCommandMeta = {
      stopEpoch: uttStopEpoch,
      utteranceId: uid,
      audioSessionId: payload.audioSessionId ?? s.stream?.getSessionId(),
      originRunId,
    };
    if (!payload.chunkTruncated) dropUidTracking(uid);

    const hasNewer = Boolean(hasMatchingOpenUtterance(uid) || (s.activeSpeechUid && s.activeSpeechUid !== uid));
    const flushDeferred = () => {
      if (hasNewer || !s.deferred) return false;
      const p = s.deferred;
      s.deferred = null;
      dispatchResolvedVoiceText(p.text, payload, { voiceMeta: p.voiceMeta, holdAsDraft: p.holdAsDraft });
      return true;
    };
    const settleDiscarded = (d?: { audioIncomplete?: boolean; suppressed?: boolean; rawText?: string }) => {
      if (uid && s.activeSpeechUid === uid) s.activeSpeechUid = null;
      const r = routeFinal({
        text: d?.rawText ?? "",
        audioIncomplete: d?.audioIncomplete,
        suppressed: d?.suppressed,
        discarded: !d?.audioIncomplete && !d?.suppressed,
        hasNewerActiveSpeech: hasNewer,
      });
      if (r === "resume") resumeBargeInIfNeeded();
      else if (startedIdle && !hasNewer) discardUnpromotedStreamingInit(uid);
    };

    if (uid && s.stoppedIds.has(uid)) {
      if (s.pendingUtterance?.key === uid) clearPendingUtterance();
      return patchUi({ livePartial: "" });
    }
    if (payload.isStop) return triggerVoiceEmergencyStop({ utteranceId: uid, alreadyStopped: Boolean(payload.stopHandled) });

    const awaitingStarted = isAwaitingStartedRun(payload.originRunId);
    if (isStaleEvent(originRunId, uttStopEpoch, { staleAfterStop: payload.staleAfterStop, wireOriginRunId: payload.originRunId })) {
      return abortUtterance(uid, { clearDeferred: true });
    }
    if (payload.error) {
      abortUtterance(uid, { clearDeferred: true, forcePending: true });
      const activeNow = Boolean(o.statusRef.current?.active);
      if (unpromotedIdle) discardUnpromotedStreamingInit(uid);
      else preserveBargeInHoldOnError(false, voiceMeta);
      return notifyError(
        formatAudioFinalErrorToast(payload.error, { statusActive: unpromotedIdle ? false : activeNow, bargeInActive: unpromotedIdle ? false : s.ui.bargeInActive }),
        3200,
        "warn",
      );
    }

    const holdOnConflict = () => {
      abortUtterance(uid, { clearDeferred: true });
      if (unpromotedIdle) discardUnpromotedStreamingInit(uid);
      if (unpromotedIdle || !o.statusRef.current?.active) return o.showToast("识别到疑似停止词，已忽略本次启动，请重说", 2800, { tone: "warn" });
      ensureBargeInActive(voiceMeta);
      preserveBargeInHoldOnError(false, voiceMeta);
      o.showToast("识别到疑似停止词，任务已保持暂停，请确认停止或重说指令", 3400, { tone: "warn" });
    };

    if (payload.suppressed && !(payload.chunkTruncated && !payload.staleAfterStop)) {
      const uttKey = uid ?? "__default__";
      const hasBuf = !payload.staleAfterStop && Boolean(s.pendingUtterance?.key === uttKey && s.pendingUtterance.parts.length > 0);
      if (!hasBuf) {
        if (payload.stopPreviewConflict) return holdOnConflict();
        abortUtterance(uid);
        if (!flushDeferred()) settleDiscarded({ suppressed: true, rawText: text });
        return;
      }
    }
    if (payload.audioIncomplete || (uid && s.settledIds.has(uid)) || s.droppedAudioInFlight) {
      const wasInc = Boolean(payload.audioIncomplete);
      s.droppedAudioInFlight = false;
      abortUtterance(uid, { clearDeferred: wasInc || !uid, forcePending: wasInc });
      return !wasInc && flushDeferred() ? undefined : settleDiscarded({ audioIncomplete: wasInc });
    }

    const prev = s.pendingUtterance;
    clearPendingUtterance();
    const merged = mergeUtteranceChunk(prev, { utteranceId: uid, chunkIndex: payload.chunkIndex, text: payload.suppressed ? "" : text });
    if (merged.abandonedPrevKey && merged.abandonedPrevKey !== "__default__") rememberBoundedId(s.settledIds, merged.abandonedPrevKey);
    if (!merged.ok) {
      abortUtterance(uid, { clearDeferred: true });
      const preserved = preserveBargeInHoldOnError(unpromotedIdle, voiceMeta);
      const isGap = merged.reason === "missing_chunk";
      notifyError(
        preserved
          ? isGap
            ? "语音分段丢失，任务已保持暂停，请重新口述、改用文字或手动继续"
            : "语音指令过长，任务已保持暂停，请分段重说、改用文字或手动继续"
          : isGap
            ? "语音分段丢失，请重新口述"
            : "语音指令过长，请分段下达",
        preserved ? 3400 : 3000,
        preserved ? "error" : "warn",
      );
      if (!preserved) settleDiscarded();
      return;
    }
    if (merged.abandonedPrevKey) o.showToast("上一条长语音未完整结束，已忽略", 2400, { tone: "warn" });

    if (payload.chunkTruncated) {
      const timer = window.setTimeout(() => {
        const wasIdle = unpromotedIdle || Boolean(uid && s.utts.get(uid)?.idleStreaming);
        s.pendingUtterance = null;
        dropUidTracking(uid);
        abortUtterance(uid, { clearDeferred: true });
        const preserved = preserveBargeInHoldOnError(wasIdle, voiceMeta);
        notifyError(preserved ? "长语音接收超时，任务已保持暂停，请重试、改用文字或手动继续" : "长语音接收超时，未执行，请重试", 3400, preserved ? "error" : "warn");
        if (!preserved && routeFinal({ text: "", discarded: true, hasNewerActiveSpeech: Boolean(s.activeSpeechUid || anyUtt((u) => Boolean(u.open))) }) === "resume") resumeBargeInIfNeeded();
      }, UTTERANCE_CHUNK_TTL_MS);
      s.pendingUtterance = { key: merged.uttKey, parts: merged.parts, lastIndex: merged.chunkIdx, timer };
      return patchUi({ livePartial: merged.joined ? `${merged.joined}…` : "" });
    }

    const finalText = merged.joined;
    const isMulti = merged.parts.length > 1 || (payload.chunkIndex ?? 0) > 0;
    const active = Boolean(o.statusRef.current?.active);
    const backendActive = active || awaitingStarted;
    const autoSend = o.settingsRef.current?.voice_auto_send !== false;
    const isFiller = Boolean(payload.isFiller ?? !finalText);
    const isNoise = !backendActive && autoSend ? Boolean(payload.isIdleNoise ?? isFiller) : isFiller;
    const conflict = Boolean(!isMulti && payload.stopPreviewConflict);
    const holdAsDraft = Boolean(
      !isMulti &&
        !isFiller &&
        finalText &&
        (conflict ||
          (payload.voiceRoute === "draft" && (backendActive || !payload.isShortActiveDraft)) ||
          payload.isAmbiguousStopDraft ||
          (backendActive && payload.isShortActiveDraft)),
    );
    if (conflict && !holdAsDraft) return holdOnConflict();
    const resolveMergedDraft = (prevDraft: boolean) =>
      payload.mergedVoiceRoute !== undefined ||
      payload.mergedIsShortActiveDraft !== undefined ||
      payload.mergedIsAmbiguousStopDraft !== undefined
        ? Boolean(
            !isMulti &&
              (conflict ||
                (payload.mergedVoiceRoute === "draft" && (backendActive || !payload.mergedIsShortActiveDraft)) ||
                payload.mergedIsAmbiguousStopDraft ||
                (backendActive && payload.mergedIsShortActiveDraft)),
          )
        : Boolean(prevDraft && holdAsDraft);

    const route = routeFinal({
      text: finalText,
      suppressed: Boolean(payload.suppressed && !finalText),
      isNoise: holdAsDraft ? false : isNoise,
      holdAsDraft,
      hasNewerActiveSpeech: hasNewer,
      originRunId,
      staleAfterStop: payload.staleAfterStop,
      awaitingStartedRunStatus: awaitingStarted,
      stopPreviewConflict: conflict,
    });
    if (uid) rememberBoundedId(s.settledIds, uid);
    if (route === "defer") {
      const p = s.deferred;
      const nextText = p ? `${p.text} ${finalText}` : finalText;
      s.deferred = {
        text: nextText,
        voiceMeta: p ? { ...p.voiceMeta, stopEpoch: mergeEpoch(p.voiceMeta.stopEpoch, voiceMeta.stopEpoch) } : voiceMeta,
        holdAsDraft: p ? resolveMergedDraft(p.holdAsDraft) : holdAsDraft,
      };
      return;
    }
    if (route === "resume" || route === "ignore") {
      if (flushDeferred()) return;
      if (route === "resume") resumeBargeInIfNeeded();
      else if (startedIdle && !hasNewer) discardUnpromotedStreamingInit(uid);
      return;
    }
    if (conflict) (s.deferred = null, patchUi({ livePartial: "" }));
    const prevDef = s.deferred;
    s.deferred = null;
    const combinedText = prevDef ? `${prevDef.text} ${finalText}` : finalText;
    dispatchResolvedVoiceText(combinedText, payload, {
      holdAsDraft: prevDef ? resolveMergedDraft(prevDef.holdAsDraft) : holdAsDraft,
      voiceMeta: prevDef ? { ...voiceMeta, stopEpoch: mergeEpoch(prevDef.voiceMeta.stopEpoch, voiceMeta.stopEpoch) } : voiceMeta,
      awaitingStartedRunStatus: awaitingStarted,
    });
  };

  const toggleVoiceImpl = async (toggleOpts?: { autoReopen?: boolean }) => {
    const o = optsRef.current;
    if (s.ui.micStarting && !s.ui.micOn) return teardownAudio({ graceful: false });
    if (s.ui.micOn) return teardownAudio({ graceful: true });
    if (s.stream || s.audio || !o.clientRef.current) return;
    if (o.settingsRef.current?.voice_channel === "off") return (o.setDispatchError("当前仅键盘输入，可在设置中开启语音。"), o.expandHud());

    let waited = false;
    if (s.drainingStream) {
      if (hasUnsettledSpeech() || (s.ui.bargeInActive && !s.ui.bargeInHoldReason)) {
        waited = true;
        const token = ++s.pendingReopenToken;
        const sig = s.abort.signal;
        patchUi({ drainingReopen: true, micStarting: true, voiceHint: "等待语音收尾…" });
        o.setDispatchError("");
        try {
          await s.drainingStream.whenDrained();
        } finally {
          if (s.pendingReopenToken === token && !sig.aborted && !s.stream && !s.audio) patchUi({ drainingReopen: false });
        }
        if (sig.aborted || s.pendingReopenToken !== token || !s.ui.micStarting || s.stream || s.audio || optsRef.current.settingsRef.current?.voice_channel === "off") {
          if (s.pendingReopenToken === token && !sig.aborted && !s.stream && !s.audio) patchUi({ micStarting: false, drainingReopen: false, voiceHint: "" });
          return;
        }
      }
      if (s.drainingStream) {
        const unresolved = hasUnsettledSpeech();
        s.drainingStream.closeImmediate();
        s.drainingStream = null;
        if (unresolved) {
          if (preserveBargeInHoldOnError()) notifyError("上一条语音尚未收尾，任务已保持暂停，请重新口述、改用文字或手动继续");
        } else if (!waited) resumeBargeInIfNeeded();
      }
    }

    resetCaptureSessionState();
    o.stopSpeech();
    if (!waited) o.clearToast();
    o.setDispatchError("");
    o.setNotice((prev) => (prev?.kind === "error" ? null : prev));
    patchUi({ micStarting: true, voiceHint: s.ui.bargeInActive ? getActiveBargeInHint() : "聆听中" });

    const signal = s.abort.signal;
    const bound = o.settingsRef.current;
    const denoiseMode: VoiceDenoiseMode = bound?.voice_denoise_mode ?? "balanced";
    const sensitivity: VoiceSensitivity = bound?.voice_sensitivity ?? "balanced";
    let prePromise: Promise<{ stream?: MediaStream; error?: string }> | null = null;
    if (!waited && !toggleOpts?.autoReopen && navigator.mediaDevices?.getUserMedia) {
      const p = navigator.mediaDevices
        .getUserMedia({ audio: buildMicAudioConstraints(denoiseMode), video: false })
        .then((stream): { stream?: MediaStream; error?: string } => (signal.aborted ? (stream.getTracks().forEach((t) => t.stop()), {}) : { stream }))
        .catch((err): { stream?: MediaStream; error?: string } => ({ error: err instanceof Error ? err.message : String(err) }));
      prePromise = p;
      signal.addEventListener("abort", () => void p.then((r) => r.stream?.getTracks().forEach((t) => t.stop())), { once: true });
    }

    const boundChannel: VoiceChannel = bound?.voice_channel === "off" ? "off" : "local";
    const boundAsrModel: LocalAsrModel = normalizeLocalAsrModel(bound?.local_asr_model);
    s.binding = bound ? { channel: boundChannel, localAsrModel: boundAsrModel, denoiseMode, sensitivity } : null;

    const settleStream = (
      handle: AudioStreamHandle | null,
      p: { mode: "flushed" | "unavailable" | "close"; detail?: string; source?: "audio.error" | "transcript.error"; timedOut?: boolean; hadUnfinalizedSpeech?: boolean },
    ) => {
      if (s.stream !== handle && s.drainingStream !== handle) return;
      const hadIdle = anyUtt((u) => Boolean(u.idleStreaming));
      const unresolved = Boolean(p.hadUnfinalizedSpeech || s.deferred || s.pendingUtterance || s.activeSpeechUid || anyUtt((u) => Boolean(u.open)));
      if (s.drainingStream === handle) s.drainingStream = null;
      s.deferred = null;
      if (s.pendingUtterance) (clearPendingUtterance(), patchUi({ livePartial: "" }));
      clearUtteranceState();
      const closeHandle = () => (s.stream !== handle ? resumeBargeInIfNeeded() : ((s.stream = s.binding = null), teardownAudio({ graceful: false })));
      if (p.mode === "unavailable") {
        const preserved = preserveBargeInHoldOnError(hadIdle);
        closeHandle();
        return notifyError(
          preserved ? "语音识别失败，任务已保持暂停，请重试或改用文字" : p.detail || (p.source === "transcript.error" ? "语音识别失败，请重试" : "语音服务暂不可用"),
          preserved ? 3600 : 3200,
        );
      }
      if (unresolved) {
        const preserved = preserveBargeInHoldOnError(hadIdle);
        const prefix = p.mode === "flushed" ? "语音收尾异常" : p.timedOut ? "语音收尾超时" : preserved ? "语音连接中断" : "语音连接断开";
        notifyError(
          preserved ? `${prefix}，任务已保持暂停，请重试、改用文字或手动继续` : `${prefix}，未执行未确认指令，请重试`,
          p.mode === "flushed" ? 3400 : 3600,
          preserved ? "error" : "warn",
        );
        if (p.mode !== "flushed") closeHandle();
        return;
      }
      if (p.mode === "flushed") {
        if (!resumeBargeInIfNeeded() && hadIdle) discardUnpromotedStreamingInit();
      } else if (s.stream === handle && (s.audio || s.ui.micStarting)) {
        closeHandle();
        notifyError("语音已断开，请重试", 3200);
      } else {
        if (s.stream === handle) s.stream = s.binding = null;
        resumeBargeInIfNeeded();
      }
    };

    let handle: AudioStreamHandle | null = null;
    handle = o.clientRef.current.openAudioStream(
      {
        onReady: async () => {
          if (signal.aborted || s.audio) return handle?.closeImmediate();
          const pre = prePromise ? await prePromise : {};
          prePromise = null;
          if (signal.aborted || s.audio) return (pre.stream?.getTracks().forEach((t) => t.stop()), handle?.closeImmediate());
          if (pre.error) {
            handle?.closeImmediate();
            if (s.stream === handle) s.stream = s.binding = null;
            patchUi({ micStarting: false, voiceHint: "" });
            return (optsRef.current.setDispatchError(`无法启动麦克风：${pre.error}`), optsRef.current.expandHud());
          }
          const capture = new MicStreamCapture({
            noiseSuppression: denoiseMode !== "off",
            onPcmChunk: (chunk) => {
              if (!signal.aborted && !handle?.sendPcm(chunk)) (teardownAudio({ graceful: false }), optsRef.current.showToast("语音连接中断，请重试", 3200, { tone: "error" }));
            },
            onLevel: (lvl) => {
              const q = quantizeAudioLevel(lvl);
              patchUi({ audioLevel: q });
              if (q >= VOICE_SPEECH_RMS_THRESHOLD) pulseUserSpeaking();
            },
            onError: (msg) => {
              if (!signal.aborted) (teardownAudio({ graceful: false }), optsRef.current.setDispatchError(`无法启动麦克风：${msg}`), optsRef.current.expandHud());
            },
          });
          s.audio = capture;
          await capture.start(pre.stream);
          if (signal.aborted || s.audio !== capture) return (capture.stop(), handle?.closeImmediate());
          if (!capture.active) return (patchUi({ micStarting: false }), teardownAudio({ graceful: false }));
          const cur = optsRef.current.statusRef.current;
          patchUi({ micStarting: false, micOn: true, voiceHint: s.ui.bargeInActive ? getActiveBargeInHint() : "聆听中" });
          handle?.setActive(Boolean(cur?.active && cur?.state === "running"), optsRef.current.ttsSpeakingRef.current, LOCAL_AUDIO_PARTIAL_INTERVAL_MS);
        },
        onSpeechStart: (_isBargeIn, utteranceId, meta) => {
          if (signal.aborted || isStaleEvent(meta?.originRunId, meta?.stopEpoch, { wireOriginRunId: meta?.originRunId })) return;
          if (utteranceId) touchUtt(utteranceId).open = true;
          const stopEpoch = syncAuthoritativeUtteranceMeta(utteranceId, meta);
          s.activeSpeechUid = utteranceId ?? null;
          pulseUserSpeaking(900);
          optsRef.current.stopSpeech();
          const cur = optsRef.current.statusRef.current;
          const voiceMeta: VoiceCommandMeta = { stopEpoch, utteranceId, audioSessionId: s.stream?.getSessionId(), originRunId: typeof meta?.originRunId === "number" ? meta.originRunId : undefined };
          if (decideSpeechStartAction({ statusActive: Boolean(cur?.active), bargeInActive: s.ui.bargeInActive }) === "barge_in" && optsRef.current.clientRef.current?.bargeIn(voiceMeta)) {
            const runId = typeof meta?.originRunId === "number" ? meta.originRunId : typeof cur?.run_id === "number" ? cur.run_id : null;
            s.bargeInRunId = runId;
            patchUi({ bargeInActive: true, bargeInHoldReason: null });
            if (runId !== null) optsRef.current.clientRef.current?.holdBargeIn(runId, "speech", voiceMeta);
          }
          patchUi({ voiceHint: s.ui.bargeInActive ? getActiveBargeInHint() : "聆听中…" });
        },
        onBackpressureDrop: () => {
          if (signal.aborted) return;
          s.deferred = null;
          const activeUid = s.activeSpeechUid;
          const hadIdle = Boolean(activeUid && s.utts.get(activeUid)?.idleStreaming);
          if (activeUid) (dropUidTracking(activeUid), rememberBoundedId(s.settledIds, activeUid), (s.droppedAudioInFlight = false));
          else s.droppedAudioInFlight = true;
          clearPendingUtterance();
          patchUi({ livePartial: "" });
          if (!resumeBargeInIfNeeded() && hadIdle) discardUnpromotedStreamingInit();
          optsRef.current.showToast("音频发送拥塞丢帧，本次语音已作废，请重说", 3000, { tone: "warn" });
        },
        onBackpressureRecovered: () => {
          if (!signal.aborted) ((s.droppedAudioInFlight = false), clearUtteranceState());
        },
        onPartial: (text, utteranceId, audioIncomplete, _voicedMs, meta) => {
          if (signal.aborted) return;
          optsRef.current.stopSpeech();
          if (utteranceId && s.stoppedIds.has(utteranceId)) return;
          if (meta?.isStop) return triggerVoiceEmergencyStop({ utteranceId, fromPartial: true, alreadyStopped: Boolean(meta.stopHandled) });
          if (audioIncomplete) return (dropUidTracking(utteranceId), utteranceId ? rememberBoundedId(s.settledIds, utteranceId) : undefined);
          if ((utteranceId && s.settledIds.has(utteranceId)) || s.droppedAudioInFlight) return;
          const uttStopEpoch = syncAuthoritativeUtteranceMeta(utteranceId, meta);
          const track = utteranceId ? touchUtt(utteranceId) : undefined;
          const cur = optsRef.current.statusRef.current;
          const active = Boolean(cur?.active);
          const isIdleStreamingRun = Boolean(track?.idleStreaming || isUnpromotedStreamingInit(utteranceId));
          if (isStaleEvent(track?.originRunId, uttStopEpoch, { isIdleStreamingRun, wireOriginRunId: meta?.originRunId })) return;

          if (utteranceId && track) ((track.open = true), (s.activeSpeechUid = utteranceId));
          pulseUserSpeaking(1100);
          optsRef.current.clearToast();
          clearRecognized();
          patchUi({ livePartial: `${text}…` });

          const isStopPreview = Boolean(meta?.isAmbiguousStopPreview);
          const isAmbigDraft = Boolean(meta?.isAmbiguousStopDraft);
          const isStopLike = isStopPreview || isAmbigDraft;
          const audioSessionId = handle?.getSessionId() ?? s.stream?.getSessionId();
          if (isStopLike && (active || s.ui.bargeInActive || isAwaitingStartedRun(meta?.originRunId))) {
            if (track && !track.stopPreviewFrozen) {
              track.stopPreviewFrozen = true;
              delete track.lastPartialSteer;
              optsRef.current.clientRef.current?.bargeIn({ stopEpoch: uttStopEpoch, utteranceId, audioSessionId, originRunId: track.originRunId });
            }
            patchUi({ stopPreviewFrozen: true, voiceHint: BARGE_IN_VOICE_HINT });
          } else if (!isStopLike && track?.stopPreviewFrozen) {
            delete track.stopPreviewFrozen;
            const stillFrozen = anyUtt((u) => Boolean(u.stopPreviewFrozen));
            patchUi({ stopPreviewFrozen: stillFrozen, ...(!stillFrozen && s.ui.bargeInActive ? { voiceHint: getActiveBargeInHint() } : {}) });
          }

          if (
            utteranceId &&
            track &&
            !(isAmbigDraft || (active && !isIdleStreamingRun && meta?.isShortActiveDraft)) &&
            shouldDispatchPartialSteer({
              text,
              prevDispatchedText: track.lastPartialSteer,
              actWhileSpeaking: optsRef.current.settingsRef.current?.act_while_speaking !== false,
              voiceAutoSend: optsRef.current.settingsRef.current?.voice_auto_send !== false,
              isStopPreview,
              isNoise: Boolean(meta?.isIdleNoise),
              audioIncomplete,
              statusActive: active,
              bargeInActive: s.ui.bargeInActive,
              isIdleStreamingRun,
              utteranceStopEpoch: uttStopEpoch,
              currentStopEpoch: cur?.stop_epoch,
            }) &&
            optsRef.current.clientRef.current?.partialSteer(text, utteranceId, uttStopEpoch, audioSessionId)
          ) {
            track.lastPartialSteer = text;
            if (!active) ((track.idleStreaming = true), (s.bargeInRunId = null), patchUi({ bargeInActive: true, bargeInHoldReason: null, voiceHint: LIVE_ACT_VOICE_HINT }));
          }
        },
        onFinal: (payload) => {
          if (signal.aborted) return;
          if (!payload.chunkTruncated && s.drainingStream === handle && !handle?.hasPendingDrain()) s.drainingStream = null;
          handleFinalVoiceText(payload);
          if (!payload.chunkTruncated && !anyUtt((u) => Boolean(u.open))) (patchUi({ livePartial: "" }), clearUserSpeaking());
          if (!payload.chunkTruncated && s.ui.micOn && !s.ui.bargeInActive) patchUi({ voiceHint: "聆听中" });
        },
        onFlushed: (info) => settleStream(handle, { mode: "flushed", hadUnfinalizedSpeech: info.hadUnfinalizedSpeech }),
        onUnavailable: (detail, source) => settleStream(handle, { mode: "unavailable", detail, source }),
        onClose: (info) => settleStream(handle, { mode: "close", timedOut: info?.timedOut, hadUnfinalizedSpeech: info?.hadUnfinalizedSpeech }),
      },
      bound ? { expectedVoiceChannel: boundChannel, expectedLocalAsrModel: boundAsrModel } : undefined,
    );
    s.stream = handle;
  };

  const handleVoiceSettingsChange = (prev: UiSettings, next: UiSettings) => {
    const o = optsRef.current;
    const b = s.binding;
    const prevChannel: VoiceChannel = b ? b.channel : prev.voice_channel === "off" ? "off" : "local";
    const nextChannel: VoiceChannel = next.voice_channel === "off" ? "off" : "local";
    const asrModelChanged = (b ? b.localAsrModel : normalizeLocalAsrModel(prev.local_asr_model)) !== normalizeLocalAsrModel(next.local_asr_model);
    const audioTuningChanged =
      (b ? b.denoiseMode : (prev.voice_denoise_mode ?? "balanced")) !== (next.voice_denoise_mode ?? "balanced") ||
      (b ? b.sensitivity : (prev.voice_sensitivity ?? "balanced")) !== (next.voice_sensitivity ?? "balanced");
    const action = decideVoiceSettingsChangeAction({
      prevChannel,
      nextChannel,
      audioConfigChanged: asrModelChanged || audioTuningChanged,
      micOn: s.ui.micOn,
      micStarting: s.ui.micStarting,
      drainingReopen: s.ui.drainingReopen,
    });
    if (action === "none") return;
    if (action === "defer_reopen_off") {
      s.pendingReopenToken += 1;
      patchUi({ drainingReopen: false, micStarting: false, voiceHint: "" });
      return o.showToast("语音输入已关闭，当前语音收尾后将不再开麦", 2600, { tone: "info" });
    }
    if (action === "teardown_graceful" || action === "teardown_immediate") {
      teardownAudio({ graceful: action === "teardown_graceful" });
      return o.showToast("语音输入已关闭，已安全关闭麦克风", 2600, { tone: "info" });
    }
    if (action === "reconnect_graceful" || action === "reconnect_immediate") {
      teardownAudio({ graceful: action === "reconnect_graceful" });
      void toggleVoiceImpl({ autoReopen: true });
    }
    o.showToast(
      formatVoiceSettingsChangeToast({ action, channelChanged: prevChannel !== nextChannel, asrModelChanged, audioTuningChanged }),
      action === "defer_reopen_switch" ? 2600 : 2400,
      { tone: "info" },
    );
  };

  const api = {
    teardownAudio,
    toggleVoice: () => toggleVoiceImpl(),
    handleVoiceSettingsChange,
    resetForStop,
    clearBargeInState,
    resumeBargeInIfIdleSpeech: () => (hasUnsettledSpeech() ? false : resumeBargeInIfNeeded()),
    hasLiveCapture: () => Boolean(s.audio || s.ui.micStarting),
    cleanupVoice: () => (clearRecognized(), clearUserSpeaking(), clearPendingUtterance(), teardownAudio({ graceful: false })),
  };
  const apiRef = useRef(api);
  apiRef.current = api;
  const actions = useMemo(
    () => ({
      teardownAudio: (o?: { graceful?: boolean; stoppingTask?: boolean }) => apiRef.current.teardownAudio(o),
      toggleVoice: () => apiRef.current.toggleVoice(),
      handleVoiceSettingsChange: (p: UiSettings, n: UiSettings) => apiRef.current.handleVoiceSettingsChange(p, n),
      resetForStop: (o?: { keepMic?: boolean }) => apiRef.current.resetForStop(o),
      clearBargeInState: () => apiRef.current.clearBargeInState(),
      resumeBargeInIfIdleSpeech: () => apiRef.current.resumeBargeInIfIdleSpeech(),
      hasLiveCapture: () => apiRef.current.hasLiveCapture(),
      cleanupVoice: () => apiRef.current.cleanupVoice(),
    }),
    [],
  );

  useEffect(() => {
    const [prevBackend, prevActive, prevEpoch] = [s.prevBackendBargeIn, s.prevStatusActive, s.lastStopEpoch];
    s.prevBackendBargeIn = opts.statusBargeIn;
    s.prevStatusActive = opts.statusActive;
    s.lastStopEpoch = opts.statusStopEpoch;
    if (typeof opts.statusStopEpoch === "number" && typeof prevEpoch === "number" && opts.statusStopEpoch > prevEpoch) {
      for (const [uid, u] of s.utts) if (u.open || u.lastPartialSteer) rememberBoundedId(s.settledIds, uid);
      if (s.activeSpeechUid) rememberBoundedId(s.settledIds, s.activeSpeechUid);
      clearUtteranceState(true);
      clearPendingUtterance();
      s.deferred = null;
      clearBargeInState();
      return patchUi({ livePartial: "" });
    }
    const cur = optsRef.current.statusRef.current;
    if (prevActive && !opts.statusActive) clearIdleStreaming();
    if (opts.statusActive && cur?.streaming_init === true && typeof opts.statusRunId === "number") {
      for (const u of s.utts.values()) if (u.idleStreaming) u.originRunId = opts.statusRunId;
    }
    if (!opts.statusActive && typeof cur?.last_completed_run_id === "number") {
      for (const u of s.utts.values()) if (u.originRunId === cur.last_completed_run_id && !u.open) delete u.originRunId;
    }
    if (
      shouldClearLocalBargeInOnStatus({
        bargeInActive: s.ui.bargeInActive,
        prevStatusActive: prevActive,
        statusActive: opts.statusActive,
        prevBackendBargeIn: prevBackend,
        backendBargeIn: opts.statusBargeIn,
        bargeInRunId: s.bargeInRunId,
        currentRunId: opts.statusRunId,
      })
    ) {
      if (!prevActive && opts.statusActive && !opts.statusBargeIn && s.bargeInRunId === null) clearIdleStreaming();
      clearBargeInState();
    }
  }, [opts.statusActive, opts.statusBargeIn, opts.statusRunId, opts.statusStopEpoch]);

  useEffect(() => {
    s.stream?.setActive(opts.isRunning, opts.ttsSpeaking, LOCAL_AUDIO_PARTIAL_INTERVAL_MS);
  }, [opts.isRunning, opts.ttsSpeaking]);

  const voiceStateRef = useRef<{ readonly micOn: boolean; readonly micStarting: boolean }>({
    get micOn() { return stateRef.current!.ui.micOn; },
    get micStarting() { return stateRef.current!.ui.micStarting; },
  });

  const voiceActive = ui.micOn || ui.micStarting;
  const liveActWhileSpeaking = isLiveActWhileSpeakingBargeIn({
    statusActive: opts.statusActive,
    statusBargeIn: opts.statusBargeIn,
    bargeInActive: ui.bargeInActive,
    actWhileSpeaking: opts.actWhileSpeaking ?? opts.settingsRef.current?.act_while_speaking !== false,
    status: opts.statusRef.current,
    voiceAutoSend: opts.voiceAutoSend ?? opts.settingsRef.current?.voice_auto_send !== false,
    holdReason: ui.bargeInHoldReason,
    stopPreviewFrozen: ui.stopPreviewFrozen,
    voiceActive,
  });
  const voicePhase = deriveVoiceActivityPhase({
    micOn: ui.micOn,
    micStarting: ui.micStarting,
    isBargeIn: Boolean(opts.statusActive && (opts.statusBargeIn || ui.bargeInActive) && !liveActWhileSpeaking),
    userSpeaking: ui.userSpeaking,
    hasLivePartial: Boolean(ui.livePartial),
  });

  return { ...ui, voiceStateRef, liveActWhileSpeaking, voicePhase, voiceActive, ...actions };
}
