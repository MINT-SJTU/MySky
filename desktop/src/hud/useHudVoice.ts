import type React from "react";
import { useCallback, useEffect, useRef, useState } from "react";
import { buildMicAudioConstraints, MicStreamCapture } from "../shared/audio";
import {
  LOCAL_AUDIO_PARTIAL_INTERVAL_MS,
  type AudioFinalPayload,
  type AudioStreamHandle,
  type AudioUtteranceMeta,
  type MySkyHudClient,
  type VoiceCommandMeta,
} from "../shared/client";
import {
  BARGE_IN_DRAFT_HINT,
  BARGE_IN_VOICE_HINT,
  isAmbiguousStopDraft,
  isEmergencyStopUtterance,
  isIdleVoiceNoise,
  isPureVoiceFiller,
  isShortActiveVoiceDraft,
  LIVE_ACT_VOICE_HINT,
} from "../shared/copy";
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
  isConflictingStopPreviewFinal,
  isLiveActWhileSpeakingBargeIn,
  isStaleEndedRunUtterance,
  isStatusActWhileSpeaking,
  isUnpromotedStreamingInitStatus,
  mergeUtteranceChunk,
  quantizeAudioLevel,
  rememberBoundedEntry,
  rememberBoundedId,
  resolveBargeInVoiceHint,
  shouldClearLocalBargeInOnStatus,
  shouldDispatchPartialSteer,
  shouldResumeBargeInOnTeardown,
  updateUtteranceStopPreview,
  UTTERANCE_CHUNK_TTL_MS,
  VOICE_SPEECH_HOLD_MS,
  VOICE_SPEECH_RMS_THRESHOLD,
  type BargeInHoldReason,
  type PendingUtterance,
  type UtteranceStopPreview,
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
  statusActWhileSpeaking?: boolean;
  actWhileSpeaking?: boolean;
  voiceAutoSend?: boolean;
  isRunning: boolean;
  ttsSpeaking: boolean;
  stopSpeech: () => void;
  stopTaskCore: (reason: string) => boolean;
  submitGoal: (rawText?: string, voiceMeta?: VoiceCommandMeta) => void;
  steerGoal: (
    text: string,
    steerOpts?: { isManualText?: boolean; voiceMeta?: VoiceCommandMeta },
  ) => boolean;
  expandHud: (opts?: { focus?: boolean }) => void;
  scheduleDomFocus: (fn: () => void, delayMs?: number) => void;
  clearToast: () => void;
  showToast: (text: string, ms?: number, opts?: { tone?: "info" | "warn" | "error" }) => void;
  setInput: React.Dispatch<React.SetStateAction<string>>;
  setDispatchError: React.Dispatch<React.SetStateAction<string>>;
  setNotice: React.Dispatch<React.SetStateAction<NoticeItem | null>>;
  onVoiceError?: (text: string) => void;
}

export function useHudVoice(opts: UseHudVoiceOptions) {
  const {
    clientRef,
    statusRef,
    settingsRef,
    ttsSpeakingRef,
    inputRef,
    statusActive,
    statusBargeIn,
    statusRunId,
    statusStopEpoch,
    statusActWhileSpeaking,
    actWhileSpeaking,
    voiceAutoSend,
    isRunning,
    ttsSpeaking,
    stopSpeech,
    stopTaskCore,
    submitGoal,
    steerGoal,
    expandHud,
    scheduleDomFocus,
    clearToast,
    showToast,
    setInput,
    setDispatchError,
    setNotice,
    onVoiceError,
  } = opts;

  const [micOn, setMicOn] = useState(false);
  const [micStarting, setMicStarting] = useState(false);
  const [drainingReopen, setDrainingReopen] = useState(false);
  const [audioLevel, setAudioLevel] = useState(0);
  const [voiceHint, setVoiceHint] = useState("");
  const [livePartial, setLivePartial] = useState("");
  const [lastRecognized, setLastRecognized] = useState("");
  const [bargeInActive, setBargeInActive] = useState(false);
  const [bargeInHoldReason, setBargeInHoldReason] = useState<BargeInHoldReason | null>(null);
  const [stopPreviewFrozen, setStopPreviewFrozen] = useState(false);
  const [userSpeaking, setUserSpeaking] = useState(false);

  const micOnRef = useRef(micOn);
  const micStartingRef = useRef(micStarting);
  const drainingReopenRef = useRef(drainingReopen);
  const pendingReopenTokenRef = useRef(0);
  const bargeInActiveRef = useRef(bargeInActive);
  const bargeInRunIdRef = useRef<number | null>(null);
  const bargeInHoldReasonRef = useRef<BargeInHoldReason | null>(null);
  const prevBackendBargeInRef = useRef(statusBargeIn);
  const prevStatusActiveRef = useRef(statusActive);
  const lastStopEpochRef = useRef<number | undefined>(statusStopEpoch);
  micOnRef.current = micOn;
  micStartingRef.current = micStarting;
  drainingReopenRef.current = drainingReopen;
  bargeInActiveRef.current = bargeInActive;

  const audioRef = useRef<MicStreamCapture | null>(null);
  const audioStreamRef = useRef<AudioStreamHandle | null>(null);
  const drainingStreamRef = useRef<AudioStreamHandle | null>(null);
  const activeAudioBindingRef = useRef<{
    channel: VoiceChannel;
    localAsrModel: LocalAsrModel;
    denoiseMode: VoiceDenoiseMode;
    sensitivity: VoiceSensitivity;
  } | null>(null);
  const captureAbortRef = useRef<AbortController>(new AbortController());
  const pendingUtteranceRef = useRef<PendingUtterance | null>(null);
  const settledUtteranceIdsRef = useRef<Set<string>>(new Set());
  const stoppedUtteranceIdsRef = useRef<Set<string>>(new Set());
  const openUtteranceIdsRef = useRef<Set<string>>(new Set());
  const utteranceOriginRunIdRef = useRef<Map<string, number>>(new Map());
  const utteranceStopEpochRef = useRef<Map<string, number>>(new Map());
  const utteranceStopPreviewRef = useRef<Map<string, UtteranceStopPreview>>(new Map());
  const stopPreviewFrozenKeysRef = useRef<Set<string>>(new Set());
  const lastPartialSteerTextRef = useRef<Map<string, string>>(new Map());
  const partialSteerStartedIdleRunRef = useRef<Set<string>>(new Set());
  const partialAnonSeqRef = useRef<number>(0);
  const activeAnonPartialUidRef = useRef<string | null>(null);
  const unnamedSpeechOriginRunIdRef = useRef<number | null>(null);
  const deferredVoiceTextRef = useRef<string>("");
  const deferredVoiceMetaRef = useRef<VoiceCommandMeta | null>(null);
  const activeSpeechUtteranceIdRef = useRef<string | null>(null);
  const poisonedUnidentifiedRef = useRef(false);
  const droppedAudioInFlightRef = useRef(false);
  const recognizedTimerRef = useRef<number | null>(null);
  const speechHoldTimerRef = useRef<number | null>(null);

  const clearUserSpeaking = useCallback(() => {
    if (speechHoldTimerRef.current !== null) {
      window.clearTimeout(speechHoldTimerRef.current);
      speechHoldTimerRef.current = null;
    }
    setUserSpeaking(false);
  }, []);

  const pulseUserSpeaking = useCallback((holdMs: number = VOICE_SPEECH_HOLD_MS) => {
    setUserSpeaking(true);
    if (speechHoldTimerRef.current !== null) {
      window.clearTimeout(speechHoldTimerRef.current);
    }
    speechHoldTimerRef.current = window.setTimeout(() => {
      speechHoldTimerRef.current = null;
      setUserSpeaking(false);
    }, holdMs);
  }, []);

  const clearRecognized = useCallback(() => {
    if (recognizedTimerRef.current !== null) {
      window.clearTimeout(recognizedTimerRef.current);
      recognizedTimerRef.current = null;
    }
    setLastRecognized("");
  }, []);

  const showRecognized = useCallback((text: string, ms = 3000) => {
    if (recognizedTimerRef.current !== null) {
      window.clearTimeout(recognizedTimerRef.current);
      recognizedTimerRef.current = null;
    }
    setLastRecognized(text);
    recognizedTimerRef.current = window.setTimeout(() => {
      setLastRecognized("");
      recognizedTimerRef.current = null;
    }, ms);
  }, []);

  const clearPendingUtterance = useCallback(() => {
    const pending = pendingUtteranceRef.current;
    if (pending && pending.timer !== null) {
      window.clearTimeout(pending.timer);
    }
    pendingUtteranceRef.current = null;
  }, []);

  const clearDeferredVoiceAction = useCallback(() => {
    deferredVoiceTextRef.current = "";
    deferredVoiceMetaRef.current = null;
  }, []);

  const clearUtteranceRefs = useCallback((clearOpts?: { includeStopPreview?: boolean }) => {
    openUtteranceIdsRef.current.clear();
    utteranceOriginRunIdRef.current.clear();
    utteranceStopEpochRef.current.clear();
    if (clearOpts?.includeStopPreview) {
      utteranceStopPreviewRef.current.clear();
      stopPreviewFrozenKeysRef.current.clear();
      setStopPreviewFrozen(false);
    }
    lastPartialSteerTextRef.current.clear();
    partialSteerStartedIdleRunRef.current.clear();
    activeAnonPartialUidRef.current = null;
    unnamedSpeechOriginRunIdRef.current = null;
    activeSpeechUtteranceIdRef.current = null;
  }, []);

  const resetCaptureSessionState = useCallback(() => {
    captureAbortRef.current.abort();
    captureAbortRef.current = new AbortController();
    clearPendingUtterance();
    clearDeferredVoiceAction();
    settledUtteranceIdsRef.current.clear();
    stoppedUtteranceIdsRef.current.clear();
    clearUtteranceRefs({ includeStopPreview: true });
    poisonedUnidentifiedRef.current = false;
    droppedAudioInFlightRef.current = false;
  }, [clearDeferredVoiceAction, clearPendingUtterance, clearUtteranceRefs]);

  const setHoldReason = useCallback((reason: BargeInHoldReason | null) => {
    bargeInHoldReasonRef.current = reason;
    setBargeInHoldReason(reason);
  }, []);

  const getActiveBargeInHint = useCallback(
    () =>
      resolveBargeInVoiceHint({
        actWhileSpeaking: settingsRef.current?.act_while_speaking !== false,
        statusActWhileSpeaking: isStatusActWhileSpeaking(statusRef.current),
        voiceAutoSend: settingsRef.current?.voice_auto_send !== false,
        holdReason: bargeInHoldReasonRef.current,
        stopPreviewFrozen: stopPreviewFrozenKeysRef.current.size > 0,
      }),
    [settingsRef, statusRef],
  );

  const ensureBargeInActive = useCallback(
    (voiceMeta?: VoiceCommandMeta): boolean => {
      if (bargeInActiveRef.current) return true;
      if (!clientRef.current?.bargeIn(voiceMeta)) return false;
      const runId =
        typeof statusRef.current?.run_id === "number" ? statusRef.current.run_id : null;
      bargeInActiveRef.current = true;
      bargeInRunIdRef.current = runId;
      setBargeInActive(true);
      return true;
    },
    [clientRef, statusRef],
  );

  const clearBargeInState = useCallback(() => {
    bargeInActiveRef.current = false;
    bargeInRunIdRef.current = null;
    stopPreviewFrozenKeysRef.current.clear();
    setStopPreviewFrozen(false);
    setHoldReason(null);
    setBargeInActive(false);
    setVoiceHint((prev) =>
      prev === BARGE_IN_VOICE_HINT ||
      prev === LIVE_ACT_VOICE_HINT ||
      prev === BARGE_IN_DRAFT_HINT
        ? micOnRef.current
          ? "聆听中"
          : ""
        : prev,
    );
  }, [setHoldReason]);

  const resumeBargeInIfNeeded = useCallback(
    (resumeOpts?: { stoppingTask?: boolean; gracefulDrainActive?: boolean }): boolean => {
      const shouldResume = shouldResumeBargeInOnTeardown({
        statusActive: Boolean(statusRef.current?.active),
        bargeInActive: bargeInActiveRef.current,
        stoppingTask: resumeOpts?.stoppingTask,
        gracefulDrainActive: resumeOpts?.gracefulDrainActive,
        holdReason: bargeInHoldReasonRef.current,
        bargeInRunId: bargeInRunIdRef.current,
        currentRunId: statusRef.current?.run_id,
      });
      if (resumeOpts?.gracefulDrainActive) {
        return false;
      }
      if (
        bargeInHoldReasonRef.current &&
        !resumeOpts?.stoppingTask &&
        statusRef.current?.active &&
        (bargeInRunIdRef.current === null ||
          bargeInRunIdRef.current === statusRef.current?.run_id)
      ) {
        // Keep active barge-in pause intact while waiting on an editable draft or after an audio error.
        return false;
      }
      if (bargeInActiveRef.current) {
        clearBargeInState();
      }
      if (!shouldResume) return false;
      return Boolean(clientRef.current?.resumeAfterBargeIn());
    },
    [clearBargeInState, clientRef, statusRef],
  );

  const isUnpromotedStreamingInit = useCallback(
    (previewKey?: string): boolean =>
      isUnpromotedStreamingInitStatus(
        statusRef.current,
        previewKey
          ? partialSteerStartedIdleRunRef.current.has(previewKey)
          : partialSteerStartedIdleRunRef.current.size > 0,
      ),
    [statusRef],
  );

  const discardUnpromotedStreamingInit = useCallback(
    (previewKey?: string) => {
      if (previewKey) {
        partialSteerStartedIdleRunRef.current.delete(previewKey);
        lastPartialSteerTextRef.current.delete(previewKey);
      } else {
        partialSteerStartedIdleRunRef.current.clear();
        lastPartialSteerTextRef.current.clear();
      }
      clearBargeInState();
      clientRef.current?.resumeAfterBargeIn();
    },
    [clearBargeInState, clientRef],
  );

  const rememberUtteranceStopEpoch = useCallback(
    (previewKey: string): number | undefined => {
      const existing = utteranceStopEpochRef.current.get(previewKey);
      if (existing !== undefined) return existing;
      const curEpoch = statusRef.current?.stop_epoch;
      if (typeof curEpoch !== "number") return undefined;
      rememberBoundedEntry(utteranceStopEpochRef.current, previewKey, curEpoch);
      return curEpoch;
    },
    [statusRef],
  );

  const preserveBargeInHoldOnError = useCallback(
    (forceUnpromotedIdle = false, voiceMeta?: VoiceCommandMeta): boolean => {
      if (forceUnpromotedIdle || isUnpromotedStreamingInit()) {
        discardUnpromotedStreamingInit();
        return false;
      }
      const statusNowActive = Boolean(statusRef.current?.active);
      const sameBargeInRun =
        bargeInRunIdRef.current === null ||
        statusRef.current?.run_id === undefined ||
        bargeInRunIdRef.current === statusRef.current?.run_id;
      const shouldHold = Boolean(statusNowActive && bargeInActiveRef.current && sameBargeInRun);
      if (shouldHold) {
        setHoldReason("error");
        if (micOnRef.current) {
          setVoiceHint(BARGE_IN_VOICE_HINT);
        }
        const effectiveRunId = bargeInRunIdRef.current ?? statusRef.current?.run_id ?? null;
        clientRef.current?.holdBargeIn(effectiveRunId, "error", voiceMeta);
      }
      return shouldHold;
    },
    [clientRef, discardUnpromotedStreamingInit, isUnpromotedStreamingInit, setHoldReason, statusRef],
  );

  const resumeBargeInIfIdleSpeech = useCallback((): boolean => {
    if (
      activeSpeechUtteranceIdRef.current ||
      openUtteranceIdsRef.current.size > 0 ||
      deferredVoiceTextRef.current ||
      pendingUtteranceRef.current ||
      drainingStreamRef.current?.hasPendingDrain() ||
      drainingStreamRef.current?.hasUnfinalizedSpeech()
    ) {
      return false;
    }
    return resumeBargeInIfNeeded();
  }, [resumeBargeInIfNeeded]);

  /**
   * Release microphone tracks and AudioContext immediately.
   * When `graceful` is true (user clicked mic-off), flushes any buffered tail PCM samples
   * before sending `flush` and keeps the socket briefly in `drainingStreamRef` so any trailing
   * final transcript still completes cleanly without colliding with a newly reopened mic.
   */
  const teardownAudio = useCallback(
    (teardownOpts?: { graceful?: boolean; stoppingTask?: boolean }) => {
      const graceful = Boolean(teardownOpts?.graceful);
      const draining = drainingStreamRef.current;
      const hadUnresolvedBeforeTeardown = Boolean(
        !graceful &&
          !teardownOpts?.stoppingTask &&
          (pendingUtteranceRef.current ||
            deferredVoiceTextRef.current ||
            openUtteranceIdsRef.current.size > 0 ||
            activeSpeechUtteranceIdRef.current ||
            draining?.hasPendingDrain() ||
            draining?.hasUnfinalizedSpeech() ||
            audioStreamRef.current?.hasUnfinalizedSpeech()),
      );
      if (draining) {
        drainingStreamRef.current = null;
        draining.closeImmediate();
      }
      audioRef.current?.stop({ flushTail: graceful });
      audioRef.current = null;
      const stream = audioStreamRef.current;
      audioStreamRef.current = null;
      activeAudioBindingRef.current = null;
      let gracefulDrainActive = false;
      if (stream) {
        if (graceful) {
          gracefulDrainActive = stream.close({ graceful: true, drainTimeoutMs: 3000 });
          if (gracefulDrainActive) {
            drainingStreamRef.current = stream;
          }
        } else {
          stream.closeImmediate();
        }
      }
      const hadIdleStreamingBeforeTeardown = partialSteerStartedIdleRunRef.current.size > 0;
      if (!graceful) {
        resetCaptureSessionState();
      }
      let discardedIdleInTeardown = false;
      if (hadUnresolvedBeforeTeardown && !teardownOpts?.stoppingTask) {
        const wasAlreadyHeld = Boolean(bargeInHoldReasonRef.current);
        const preservedPause = preserveBargeInHoldOnError(hadIdleStreamingBeforeTeardown);
        if (!preservedPause && hadIdleStreamingBeforeTeardown) {
          discardedIdleInTeardown = true;
        }
        if (preservedPause && !wasAlreadyHeld) {
          const msg = "语音尚未收尾已中断，任务已保持暂停，请重试、改用文字或手动继续";
          showToast(msg, 3400, { tone: "error" });
          onVoiceError?.(msg);
        }
      }
      const resumed = resumeBargeInIfNeeded({
        stoppingTask: teardownOpts?.stoppingTask,
        gracefulDrainActive,
      });
      if (
        !resumed &&
        !discardedIdleInTeardown &&
        hadIdleStreamingBeforeTeardown &&
        !teardownOpts?.stoppingTask &&
        !gracefulDrainActive
      ) {
        discardUnpromotedStreamingInit();
      }
      micOnRef.current = false;
      micStartingRef.current = false;
      drainingReopenRef.current = false;
      setMicOn(false);
      setMicStarting(false);
      setDrainingReopen(false);
      setAudioLevel(0);
      clearUserSpeaking();
      setVoiceHint("");
      if (!graceful) {
        setLivePartial("");
        clearRecognized();
      }
    },
    [
      clearRecognized,
      clearUserSpeaking,
      discardUnpromotedStreamingInit,
      onVoiceError,
      preserveBargeInHoldOnError,
      resetCaptureSessionState,
      resumeBargeInIfNeeded,
      showToast,
    ],
  );

  const resetForStop = useCallback(
    (stopOpts?: { keepMic?: boolean }) => {
      clearPendingUtterance();
      clearDeferredVoiceAction();
      clearBargeInState();
      clearUserSpeaking();
      if (stopOpts?.keepMic) {
        setLivePartial("");
        clearRecognized();
        audioStreamRef.current?.setActive(false, false, LOCAL_AUDIO_PARTIAL_INTERVAL_MS);
        if (micOnRef.current) setVoiceHint("聆听中");
      } else {
        teardownAudio({ graceful: false, stoppingTask: true });
      }
    },
    [
      clearBargeInState,
      clearDeferredVoiceAction,
      clearPendingUtterance,
      clearRecognized,
      clearUserSpeaking,
      teardownAudio,
    ],
  );

  const hasLiveCapture = useCallback(
    () => Boolean(audioRef.current || micStartingRef.current),
    [],
  );

  const cleanupVoice = useCallback(() => {
    clearRecognized();
    clearUserSpeaking();
    clearPendingUtterance();
    teardownAudio({ graceful: false });
  }, [clearPendingUtterance, clearRecognized, clearUserSpeaking, teardownAudio]);

  const markUtteranceSettled = useCallback((utteranceId?: string) => {
    if (utteranceId) {
      rememberBoundedId(settledUtteranceIdsRef.current, utteranceId);
    }
  }, []);

  // Synchronize local barge-in state when the backend task stops, switches run_id,
  // transitions `barge_in` from true -> false, or bumps `stop_epoch` (e.g. external POST /api/stop).
  useEffect(() => {
    const prevBackendBargeIn = prevBackendBargeInRef.current;
    prevBackendBargeInRef.current = statusBargeIn;
    const prevActive = prevStatusActiveRef.current;
    prevStatusActiveRef.current = statusActive;
    const prevStopEpoch = lastStopEpochRef.current;
    lastStopEpochRef.current = statusStopEpoch;

    const stopEpochIncreased =
      typeof statusStopEpoch === "number" &&
      typeof prevStopEpoch === "number" &&
      statusStopEpoch > prevStopEpoch;

    if (stopEpochIncreased) {
      const hadUnnamedSpeech = Boolean(
        unnamedSpeechOriginRunIdRef.current !== null ||
          lastPartialSteerTextRef.current.has("__unnamed__") ||
          partialSteerStartedIdleRunRef.current.has("__unnamed__") ||
          utteranceStopEpochRef.current.has("__unnamed__") ||
          activeAnonPartialUidRef.current !== null,
      );
      for (const uid of openUtteranceIdsRef.current) {
        markUtteranceSettled(uid);
      }
      if (activeSpeechUtteranceIdRef.current) {
        markUtteranceSettled(activeSpeechUtteranceIdRef.current);
      }
      for (const key of lastPartialSteerTextRef.current.keys()) {
        if (key !== "__unnamed__") markUtteranceSettled(key);
      }
      if (hadUnnamedSpeech) {
        poisonedUnidentifiedRef.current = true;
      }
      clearUtteranceRefs({ includeStopPreview: true });
      clearPendingUtterance();
      clearDeferredVoiceAction();
      clearBargeInState();
      setLivePartial("");
      return;
    }

    if (prevActive && !statusActive && partialSteerStartedIdleRunRef.current.size > 0) {
      partialSteerStartedIdleRunRef.current.clear();
      lastPartialSteerTextRef.current.clear();
    }

    // Bind active idle-started streaming_init utterances to the new run_id once status arrives.
    if (
      statusActive &&
      statusRef.current?.streaming_init === true &&
      typeof statusRunId === "number" &&
      partialSteerStartedIdleRunRef.current.size > 0
    ) {
      for (const key of partialSteerStartedIdleRunRef.current) {
        if (key === "__unnamed__") {
          unnamedSpeechOriginRunIdRef.current = statusRunId;
        } else {
          rememberBoundedEntry(utteranceOriginRunIdRef.current, key, statusRunId);
        }
      }
    }

    // Sweep stale closed origin-run entries once their run completes naturally and hub is idle.
    if (!statusActive && typeof statusRef.current?.last_completed_run_id === "number") {
      const completedRid = statusRef.current.last_completed_run_id;
      for (const [uid, rid] of utteranceOriginRunIdRef.current) {
        if (rid === completedRid && !openUtteranceIdsRef.current.has(uid)) {
          utteranceOriginRunIdRef.current.delete(uid);
        }
      }
    }

    if (
      shouldClearLocalBargeInOnStatus({
        bargeInActive: bargeInActiveRef.current,
        prevStatusActive: prevActive,
        statusActive,
        prevBackendBargeIn,
        backendBargeIn: statusBargeIn,
        bargeInRunId: bargeInRunIdRef.current,
        currentRunId: statusRunId,
      })
    ) {
      if (!prevActive && statusActive && !statusBargeIn && bargeInRunIdRef.current === null) {
        partialSteerStartedIdleRunRef.current.clear();
        lastPartialSteerTextRef.current.clear();
      }
      clearBargeInState();
    }
  }, [
    clearBargeInState,
    clearDeferredVoiceAction,
    clearPendingUtterance,
    clearUtteranceRefs,
    markUtteranceSettled,
    statusActive,
    statusBargeIn,
    statusRunId,
    statusStopEpoch,
  ]);

  // Report both active-run state and actual TTS playback state to the audio gate.
  useEffect(() => {
    audioStreamRef.current?.setActive(isRunning, ttsSpeaking, LOCAL_AUDIO_PARTIAL_INTERVAL_MS);
  }, [isRunning, ttsSpeaking]);

  const rememberUtteranceOriginRun = useCallback(
    (utteranceId?: string) => {
      if (!statusRef.current?.active || typeof statusRef.current?.run_id !== "number") {
        return;
      }
      const runId = statusRef.current.run_id;
      if (utteranceId) {
        if (utteranceOriginRunIdRef.current.has(utteranceId)) return;
        rememberBoundedEntry(utteranceOriginRunIdRef.current, utteranceId, runId);
      } else if (unnamedSpeechOriginRunIdRef.current === null) {
        unnamedSpeechOriginRunIdRef.current = runId;
      }
    },
    [statusRef],
  );

  const syncAuthoritativeUtteranceMeta = useCallback(
    (utteranceId: string | undefined, meta?: AudioUtteranceMeta): number | undefined => {
      const key = utteranceId ?? "__unnamed__";
      let resolvedStopEpoch: number | undefined;
      if (typeof meta?.stopEpoch === "number") {
        rememberBoundedEntry(utteranceStopEpochRef.current, key, meta.stopEpoch);
        resolvedStopEpoch = meta.stopEpoch;
      } else {
        resolvedStopEpoch = rememberUtteranceStopEpoch(key);
      }
      if (meta && Object.prototype.hasOwnProperty.call(meta, "originRunId")) {
        if (typeof meta.originRunId === "number") {
          if (utteranceId) {
            const existing = utteranceOriginRunIdRef.current.get(utteranceId);
            if (
              existing === undefined ||
              !partialSteerStartedIdleRunRef.current.has(key) ||
              meta.originRunId >= existing
            ) {
              rememberBoundedEntry(utteranceOriginRunIdRef.current, utteranceId, meta.originRunId);
            }
          } else if (
            unnamedSpeechOriginRunIdRef.current === null ||
            !partialSteerStartedIdleRunRef.current.has(key) ||
            meta.originRunId >= unnamedSpeechOriginRunIdRef.current
          ) {
            unnamedSpeechOriginRunIdRef.current = meta.originRunId;
          }
        } else if (meta.originRunId === null) {
          if (utteranceId) {
            utteranceOriginRunIdRef.current.delete(utteranceId);
          } else {
            unnamedSpeechOriginRunIdRef.current = null;
          }
        }
      } else if (!isUnpromotedStreamingInit(key)) {
        rememberUtteranceOriginRun(utteranceId);
      }
      return resolvedStopEpoch;
    },
    [isUnpromotedStreamingInit, rememberUtteranceOriginRun, rememberUtteranceStopEpoch],
  );

  const triggerVoiceEmergencyStop = useCallback(
    (stopOpts: { utteranceId?: string; chunkTruncated?: boolean; fromPartial?: boolean }) => {
      clearPendingUtterance();
      clearDeferredVoiceAction();
      clearBargeInState();
      setLivePartial("");
      if (stopOpts.utteranceId) {
        openUtteranceIdsRef.current.delete(stopOpts.utteranceId);
        utteranceStopEpochRef.current.delete(stopOpts.utteranceId);
        utteranceStopPreviewRef.current.delete(stopOpts.utteranceId);
        lastPartialSteerTextRef.current.delete(stopOpts.utteranceId);
        partialSteerStartedIdleRunRef.current.delete(stopOpts.utteranceId);
        markUtteranceSettled(stopOpts.utteranceId);
        rememberBoundedId(stoppedUtteranceIdsRef.current, stopOpts.utteranceId);
      } else if (stopOpts.fromPartial || stopOpts.chunkTruncated) {
        utteranceStopEpochRef.current.delete("__unnamed__");
        utteranceStopPreviewRef.current.delete("__unnamed__");
        lastPartialSteerTextRef.current.delete("__unnamed__");
        partialSteerStartedIdleRunRef.current.delete("__unnamed__");
        activeAnonPartialUidRef.current = null;
        poisonedUnidentifiedRef.current = true;
      }
      if (!stopOpts.fromPartial) {
        activeSpeechUtteranceIdRef.current = null;
      }
      droppedAudioInFlightRef.current = false;
      const keepMic =
        (!stopOpts.fromPartial || Boolean(stopOpts.utteranceId)) &&
        settingsRef.current?.work_mode === "continuous" &&
        micOnRef.current;
      if (statusRef.current?.active) {
        resetForStop({ keepMic });
        const sent = stopTaskCore("voice_stop");
        showToast(
          sent ? (stopOpts.fromPartial ? "已停止" : "已发送停止指令") : "连接断开，已尝试停止",
          2000,
          { tone: sent ? "warn" : "error" },
        );
      } else {
        // Even when idle (or if status lags slightly), send stop safely and NEVER start a task.
        if (!keepMic) teardownAudio({ graceful: false, stoppingTask: true });
        clientRef.current?.stopGoal("voice_stop");
        showToast("当前已停止", 1800, { tone: "info" });
      }
    },
    [
      clearBargeInState,
      clearDeferredVoiceAction,
      clearPendingUtterance,
      clientRef,
      markUtteranceSettled,
      resetForStop,
      settingsRef,
      showToast,
      statusRef,
      stopTaskCore,
      teardownAudio,
    ],
  );

  const hasMatchingOpenUtterance = useCallback(
    (excludeUid?: string): boolean => {
      const curRunId =
        typeof statusRef.current?.run_id === "number" ? statusRef.current.run_id : null;
      const curStopEpoch =
        typeof statusRef.current?.stop_epoch === "number" ? statusRef.current.stop_epoch : null;
      const statusActive = Boolean(statusRef.current?.active);
      for (const openUid of openUtteranceIdsRef.current) {
        if (excludeUid && openUid === excludeUid) continue;
        const openEpoch = utteranceStopEpochRef.current.get(openUid);
        if (curStopEpoch !== null && openEpoch !== undefined && openEpoch !== curStopEpoch) {
          continue;
        }
        const openOrigin = utteranceOriginRunIdRef.current.get(openUid);
        if (statusActive && curRunId !== null && openOrigin !== undefined && openOrigin !== curRunId) {
          continue;
        }
        return true;
      }
      return false;
    },
    [statusRef],
  );

  const dispatchResolvedVoiceText = useCallback(
    (
      combinedText: string,
      payload: AudioFinalPayload,
      opts?: {
        holdAsDraft?: boolean;
        voiceMeta?: VoiceCommandMeta;
        awaitingStartedRunStatus?: boolean;
      },
    ) => {
      const clean = combinedText.trim();
      if (!clean) return;
      const statusActive = Boolean(statusRef.current?.active);
      const voiceAutoSend = settingsRef.current?.voice_auto_send !== false;
      const isStop = isEmergencyStopUtterance(clean);
      const isNoise =
        !statusActive && voiceAutoSend ? isIdleVoiceNoise(clean) : isPureVoiceFiller(clean);
      const holdAsDraft = Boolean(
        opts?.holdAsDraft ||
          (!isStop &&
            !isNoise &&
            (isAmbiguousStopDraft(clean) || (statusActive && isShortActiveVoiceDraft(clean)))),
      );
      const effectiveOriginRunId =
        opts?.voiceMeta && Object.prototype.hasOwnProperty.call(opts.voiceMeta, "originRunId")
          ? opts.voiceMeta.originRunId
          : payload.originRunId;
      const resolvedRoute = decideVoiceFinalRoute({
        text: clean,
        statusActive,
        bargeInActive: bargeInActiveRef.current,
        voiceAutoSend,
        isStop,
        suppressed: false,
        isNoise: holdAsDraft ? false : isNoise,
        holdAsDraft,
        holdReason: bargeInHoldReasonRef.current,
        hasNewerActiveSpeech: false,
        bargeInRunId: bargeInRunIdRef.current,
        currentRunId: statusRef.current?.run_id,
        originRunId: effectiveOriginRunId,
        lastCompletedRunId: statusRef.current?.last_completed_run_id,
        staleAfterStop: payload.staleAfterStop,
        awaitingStartedRunStatus: opts?.awaitingStartedRunStatus,
      });
      if (resolvedRoute === "stop") {
        triggerVoiceEmergencyStop({ utteranceId: payload.utteranceId });
        return;
      }
      if (resolvedRoute === "resume") {
        resumeBargeInIfNeeded();
        return;
      }
      if (resolvedRoute === "ignore") {
        return;
      }
      const voiceMeta: VoiceCommandMeta = opts?.voiceMeta ?? {
        stopEpoch: payload.stopEpoch,
        utteranceId: payload.utteranceId,
        audioSessionId: payload.audioSessionId ?? audioStreamRef.current?.getSessionId(),
        originRunId: effectiveOriginRunId,
      };
      if (resolvedRoute === "draft") {
        if (isUnpromotedStreamingInit()) {
          discardUnpromotedStreamingInit();
        } else if (statusRef.current?.active && ensureBargeInActive(voiceMeta)) {
          const sameBargeInRun =
            bargeInRunIdRef.current === null ||
            statusRef.current?.run_id === undefined ||
            bargeInRunIdRef.current === statusRef.current?.run_id;
          if (sameBargeInRun) {
            setHoldReason("draft");
            const effectiveRunId = bargeInRunIdRef.current ?? statusRef.current?.run_id ?? null;
            clientRef.current?.holdBargeIn(effectiveRunId, "draft", voiceMeta);
          }
        }
        setInput(clean);
        if (bargeInActiveRef.current && micOnRef.current) {
          setVoiceHint(BARGE_IN_DRAFT_HINT);
        }
        expandHud({ focus: true });
        scheduleDomFocus(() => inputRef.current?.focus(), 60);
        return;
      }
      if (resolvedRoute === "steer") {
        if (steerGoal(clean, { voiceMeta })) {
          showRecognized(clean, 3000);
          if (hasMatchingOpenUtterance(payload.utteranceId) && statusRef.current?.active) {
            const runId =
              typeof statusRef.current?.run_id === "number" ? statusRef.current.run_id : null;
            bargeInActiveRef.current = true;
            setHoldReason(null);
            bargeInRunIdRef.current = runId;
            setBargeInActive(true);
            setVoiceHint(getActiveBargeInHint());
            // Local `/ws/hud-audio` sessions atomically preserve backend barge-in inside
            // `UiControlHub.steer_goal()`; only send fallback `bargeIn` when no session is bound.
            if (!voiceMeta.audioSessionId) {
              clientRef.current?.bargeIn(voiceMeta);
            }
          }
        }
        return;
      }
      showRecognized(clean, 3000);
      submitGoal(clean, voiceMeta);
    },
    [
      clientRef,
      discardUnpromotedStreamingInit,
      ensureBargeInActive,
      expandHud,
      getActiveBargeInHint,
      hasMatchingOpenUtterance,
      inputRef,
      isUnpromotedStreamingInit,
      resumeBargeInIfNeeded,
      scheduleDomFocus,
      setHoldReason,
      setInput,
      settingsRef,
      showRecognized,
      statusRef,
      steerGoal,
      submitGoal,
      triggerVoiceEmergencyStop,
    ],
  );

  const handleFinalVoiceText = useCallback(
    (payload: AudioFinalPayload) => {
      const text = payload.text.trim();
      const trackedOriginRunId = payload.utteranceId
        ? utteranceOriginRunIdRef.current.get(payload.utteranceId)
        : (unnamedSpeechOriginRunIdRef.current ?? undefined);
      // Authoritative backend `origin_run_id` (`number` or explicit `null`) overrides local mirror;
      // fall back to local mirror only when omitted by legacy payloads (`undefined`).
      const originRunId =
        payload.originRunId !== undefined ? payload.originRunId : trackedOriginRunId;
      const stopPreviewKey = payload.utteranceId ?? "__unnamed__";
      const stopPreview = utteranceStopPreviewRef.current.get(stopPreviewKey);
      const startedIdleStreamingRun = partialSteerStartedIdleRunRef.current.has(stopPreviewKey);
      const uttStopEpoch = payload.stopEpoch ?? utteranceStopEpochRef.current.get(stopPreviewKey);
      const unpromotedIdle = startedIdleStreamingRun || isUnpromotedStreamingInit(stopPreviewKey);
      const currentVoiceMeta: VoiceCommandMeta = {
        stopEpoch: uttStopEpoch,
        utteranceId: payload.utteranceId,
        audioSessionId: payload.audioSessionId ?? audioStreamRef.current?.getSessionId(),
        originRunId,
      };
      if (!payload.chunkTruncated) {
        utteranceStopPreviewRef.current.delete(stopPreviewKey);
        if (stopPreviewFrozenKeysRef.current.delete(stopPreviewKey)) {
          setStopPreviewFrozen(stopPreviewFrozenKeysRef.current.size > 0);
        }
        utteranceStopEpochRef.current.delete(stopPreviewKey);
        lastPartialSteerTextRef.current.delete(stopPreviewKey);
        partialSteerStartedIdleRunRef.current.delete(stopPreviewKey);
        if (payload.utteranceId) {
          openUtteranceIdsRef.current.delete(payload.utteranceId);
          utteranceOriginRunIdRef.current.delete(payload.utteranceId);
          if (activeSpeechUtteranceIdRef.current === payload.utteranceId) {
            activeSpeechUtteranceIdRef.current = null;
          }
        } else {
          unnamedSpeechOriginRunIdRef.current = null;
          activeAnonPartialUidRef.current = null;
        }
      }
      const hasOtherOpenUtterance = hasMatchingOpenUtterance(payload.utteranceId);
      const hasNewerActiveSpeech = Boolean(
        hasOtherOpenUtterance ||
          (activeSpeechUtteranceIdRef.current &&
            activeSpeechUtteranceIdRef.current !== payload.utteranceId),
      );
      const flushDeferredIfSettled = (): boolean => {
        if (hasNewerActiveSpeech || !deferredVoiceTextRef.current) return false;
        const pendingText = deferredVoiceTextRef.current;
        const pendingMeta = deferredVoiceMetaRef.current;
        deferredVoiceTextRef.current = "";
        deferredVoiceMetaRef.current = null;
        dispatchResolvedVoiceText(pendingText, payload, {
          voiceMeta: pendingMeta ?? currentVoiceMeta,
        });
        return true;
      };
      const resumeIfDiscarded = (discardOpts?: { audioIncomplete?: boolean }) => {
        if (payload.utteranceId && activeSpeechUtteranceIdRef.current === payload.utteranceId) {
          activeSpeechUtteranceIdRef.current = null;
        }
        const route = decideVoiceFinalRoute({
          text: "",
          statusActive: Boolean(statusRef.current?.active),
          bargeInActive: bargeInActiveRef.current,
          voiceAutoSend: settingsRef.current?.voice_auto_send !== false,
          isStop: false,
          audioIncomplete: discardOpts?.audioIncomplete,
          discarded: !discardOpts?.audioIncomplete,
          holdReason: bargeInHoldReasonRef.current,
          hasNewerActiveSpeech,
          bargeInRunId: bargeInRunIdRef.current,
          currentRunId: statusRef.current?.run_id,
        });
        if (route === "resume") {
          resumeBargeInIfNeeded();
        } else if (startedIdleStreamingRun && !hasNewerActiveSpeech) {
          clearBargeInState();
          clientRef.current?.resumeAfterBargeIn();
        }
      };

      // Deduplicate emergency stop finals for an utterance ID that ALREADY triggered
      // `triggerVoiceEmergencyStop` on an earlier partial, so a late duplicate final
      // can never cancel a brand-new task started manually right after the stop.
      if (payload.utteranceId && stoppedUtteranceIdsRef.current.has(payload.utteranceId)) {
        if (pendingUtteranceRef.current?.key === payload.utteranceId) {
          clearPendingUtterance();
        }
        setLivePartial("");
        return;
      }

      // Always consume emergency stop utterances FIRST in EVERY mode (both continuous & step,
      // both active & idle, including truncated mid-utterance chunks) so stop signals can NEVER
      // be mis-dispatched as `task.start` or `task.steer`.
      if (
        payload.isStop ||
        (!payload.suppressed &&
          !payload.error &&
          text &&
          isEmergencyStopUtterance(text, { partial: Boolean(payload.chunkTruncated) }))
      ) {
        triggerVoiceEmergencyStop({
          utteranceId: payload.utteranceId,
          chunkTruncated: payload.chunkTruncated,
        });
        return;
      }

      // Drop stale mid-task or pre-stop utterances whose origin run or stop_epoch has ended
      // so a late ASR final after `POST /api/stop` can never launch an unintended `task.start`,
      // while allowing an already-started follow-up utterance to proceed after natural completion.
      const staleFromStopEpoch =
        typeof uttStopEpoch === "number" &&
        typeof statusRef.current?.stop_epoch === "number" &&
        uttStopEpoch !== statusRef.current.stop_epoch;
      const lastCompletedRunId = statusRef.current?.last_completed_run_id;
      const currentRunId = statusRef.current?.run_id;
      const awaitingStartedRunStatus = Boolean(
        typeof payload.originRunId === "number" &&
          (typeof currentRunId !== "number" || payload.originRunId > currentRunId),
      );
      const staleFromEndedRun = isStaleEndedRunUtterance({
        statusActive: Boolean(statusRef.current?.active),
        currentRunId,
        originRunId,
        lastCompletedRunId,
        staleAfterStop: payload.staleAfterStop,
        staleFromStopEpoch,
        awaitingStartedRunStatus,
      });
      if (staleFromEndedRun) {
        if (!payload.utteranceId || pendingUtteranceRef.current?.key === payload.utteranceId) {
          clearPendingUtterance();
        }
        clearDeferredVoiceAction();
        setLivePartial("");
        if (payload.utteranceId) {
          markUtteranceSettled(payload.utteranceId);
        } else if (payload.chunkTruncated) {
          poisonedUnidentifiedRef.current = true;
        } else {
          poisonedUnidentifiedRef.current = false;
        }
        return;
      }

      // Audio transport/chunk/model errors must NEVER be treated as benign silence that
      // auto-resumes a paused barge-in task. Keep any active barge-in pause intact and alert user.
      if (payload.error) {
        clearPendingUtterance();
        clearDeferredVoiceAction();
        setLivePartial("");
        if (payload.utteranceId) {
          markUtteranceSettled(payload.utteranceId);
        } else if (payload.chunkTruncated) {
          poisonedUnidentifiedRef.current = true;
        }
        const statusNowActive = Boolean(statusRef.current?.active);
        if (unpromotedIdle) {
          discardUnpromotedStreamingInit(stopPreviewKey);
        } else {
          preserveBargeInHoldOnError(false, currentVoiceMeta);
        }
        const effectiveStatusActive = unpromotedIdle ? false : statusNowActive;
        const effectiveBargeIn = unpromotedIdle ? false : bargeInActiveRef.current;
        const errorRoute = decideVoiceFinalRoute({
          text,
          statusActive: effectiveStatusActive,
          bargeInActive: effectiveBargeIn,
          voiceAutoSend: settingsRef.current?.voice_auto_send !== false,
          isStop: false,
          audioError: true,
          suppressed: payload.suppressed,
          holdReason: bargeInHoldReasonRef.current,
          hasNewerActiveSpeech,
          bargeInRunId: bargeInRunIdRef.current,
          currentRunId: statusRef.current?.run_id,
        });
        if (errorRoute === "ignore") {
          const errMsg = formatAudioFinalErrorToast(payload.error, {
            statusActive: effectiveStatusActive,
            bargeInActive: effectiveBargeIn,
          });
          showToast(errMsg, 3200, { tone: "warn" });
          onVoiceError?.(errMsg);
        }
        return;
      }

      const holdOnStopPreviewConflict = (): void => {
        if (
          !payload.utteranceId ||
          pendingUtteranceRef.current?.key === (payload.utteranceId ?? "__default__")
        ) {
          clearPendingUtterance();
        }
        clearDeferredVoiceAction();
        setLivePartial("");
        markUtteranceSettled(payload.utteranceId);
        if (unpromotedIdle) {
          discardUnpromotedStreamingInit(stopPreviewKey);
          showToast("识别到疑似停止词，已忽略本次启动，请重说", 2800, { tone: "warn" });
          return;
        }
        const statusNowActive = Boolean(statusRef.current?.active);
        if (statusNowActive) {
          ensureBargeInActive(currentVoiceMeta);
          preserveBargeInHoldOnError(false, currentVoiceMeta);
          showToast(
            "识别到疑似停止词，任务已保持暂停，请确认停止或重说指令",
            3400,
            { tone: "warn" },
          );
        } else {
          showToast(
            "识别到疑似停止词，已忽略本次启动，请重说",
            2800,
            { tone: "warn" },
          );
        }
      };

      // Suppressed noise/echo finals must never trigger steer/start;
      // route directly through `decideVoiceFinalRoute` so active barge-in resumes cleanly.
      // Never settle or resume on a mid-utterance `chunkTruncated` chunk: flow through
      // `mergeUtteranceChunk` with empty text so `lastIndex` and TTL stay intact until the end.
      const isTruncatedSuppressed = Boolean(
        payload.suppressed && payload.chunkTruncated && !payload.staleAfterStop,
      );
      if (payload.suppressed && !isTruncatedSuppressed) {
        const uttKey = payload.utteranceId ?? "__default__";
        const hasBufferedSameUtterance =
          !payload.staleAfterStop &&
          Boolean(
            pendingUtteranceRef.current &&
              pendingUtteranceRef.current.key === uttKey &&
              pendingUtteranceRef.current.parts.length > 0,
          );
        if (!hasBufferedSameUtterance) {
          if (stopPreview) {
            holdOnStopPreviewConflict();
            return;
          }
          if (!payload.utteranceId || pendingUtteranceRef.current?.key === uttKey) {
            clearPendingUtterance();
          }
          setLivePartial("");
          markUtteranceSettled(payload.utteranceId);
          if (flushDeferredIfSettled()) {
            return;
          }
          const suppressedRoute = decideVoiceFinalRoute({
            text,
            statusActive: Boolean(statusRef.current?.active),
            bargeInActive: bargeInActiveRef.current,
            voiceAutoSend: settingsRef.current?.voice_auto_send !== false,
            isStop: false,
            suppressed: true,
            holdReason: bargeInHoldReasonRef.current,
            hasNewerActiveSpeech,
            bargeInRunId: bargeInRunIdRef.current,
            currentRunId: statusRef.current?.run_id,
          });
          if (suppressedRoute === "resume") {
            resumeBargeInIfNeeded();
          } else if (startedIdleStreamingRun && !hasNewerActiveSpeech) {
            clearBargeInState();
            clientRef.current?.resumeAfterBargeIn();
          }
          return;
        }
      }

      // Discard incomplete post-reset tail utterances produced while recovering from
      // mid-utterance WS backpressure (emergency stops were already honored above).
      if (payload.audioIncomplete) {
        clearPendingUtterance();
        clearDeferredVoiceAction();
        setLivePartial("");
        if (payload.utteranceId) {
          markUtteranceSettled(payload.utteranceId);
        } else if (payload.chunkTruncated) {
          poisonedUnidentifiedRef.current = true;
        }
        resumeIfDiscarded({ audioIncomplete: true });
        return;
      }

      // Discard any remaining chunks or replayed finals for an already-settled (stopped,
      // backpressure-poisoned, rejected, or submitted) utterance ID.
      if (payload.utteranceId && settledUtteranceIdsRef.current.has(payload.utteranceId)) {
        if (pendingUtteranceRef.current?.key === payload.utteranceId) {
          clearPendingUtterance();
        }
        setLivePartial("");
        if (flushDeferredIfSettled()) {
          return;
        }
        resumeIfDiscarded();
        return;
      }
      if (!payload.utteranceId && poisonedUnidentifiedRef.current) {
        clearPendingUtterance();
        clearDeferredVoiceAction();
        setLivePartial("");
        if (!payload.chunkTruncated) {
          poisonedUnidentifiedRef.current = false;
        }
        resumeIfDiscarded();
        return;
      }

      // If frames were dropped locally under WS backpressure before an utterance ID was known,
      // bind the poison strictly to THIS utterance so subsequent healthy utterances are unaffected.
      if (droppedAudioInFlightRef.current) {
        droppedAudioInFlightRef.current = false;
        clearPendingUtterance();
        clearDeferredVoiceAction();
        setLivePartial("");
        if (payload.utteranceId) {
          markUtteranceSettled(payload.utteranceId);
        } else if (payload.chunkTruncated) {
          poisonedUnidentifiedRef.current = true;
        }
        resumeIfDiscarded();
        return;
      }

      // Bounded utterance chunk reassembly: never dispatch an incomplete `chunkTruncated` prefix.
      const prev = pendingUtteranceRef.current;
      clearPendingUtterance();
      const merged = mergeUtteranceChunk(prev, {
        utteranceId: payload.utteranceId,
        chunkIndex: payload.chunkIndex,
        text: payload.suppressed ? "" : text,
      });
      if (merged.abandonedPrevKey && merged.abandonedPrevKey !== "__default__") {
        markUtteranceSettled(merged.abandonedPrevKey);
      }
      if (!merged.ok) {
        clearDeferredVoiceAction();
        markUtteranceSettled(payload.utteranceId);
        setLivePartial("");
        const preservedPause = preserveBargeInHoldOnError(unpromotedIdle, currentVoiceMeta);
        const msg =
          merged.reason === "missing_chunk"
            ? preservedPause
              ? "语音分段丢失，任务已保持暂停，请重新口述、改用文字或手动继续"
              : "语音分段丢失，请重新口述"
            : preservedPause
              ? "语音指令过长，任务已保持暂停，请分段重说、改用文字或手动继续"
              : "语音指令过长，请分段下达";
        showToast(msg, preservedPause ? 3400 : 3000, { tone: preservedPause ? "error" : "warn" });
        onVoiceError?.(msg);
        if (!preservedPause) {
          resumeIfDiscarded();
        }
        return;
      }
      if (merged.abandonedPrevKey) {
        showToast("上一条长语音未完整结束，已忽略", 2400, { tone: "warn" });
      }

      if (payload.chunkTruncated) {
        const timer = window.setTimeout(() => {
          const wasIdleStreaming =
            unpromotedIdle || partialSteerStartedIdleRunRef.current.has(stopPreviewKey);
          pendingUtteranceRef.current = null;
          utteranceStopPreviewRef.current.delete(stopPreviewKey);
          utteranceStopEpochRef.current.delete(stopPreviewKey);
          lastPartialSteerTextRef.current.delete(stopPreviewKey);
          partialSteerStartedIdleRunRef.current.delete(stopPreviewKey);
          if (!payload.utteranceId) {
            activeAnonPartialUidRef.current = null;
          }
          clearDeferredVoiceAction();
          markUtteranceSettled(payload.utteranceId);
          if (payload.utteranceId) {
            openUtteranceIdsRef.current.delete(payload.utteranceId);
            if (activeSpeechUtteranceIdRef.current === payload.utteranceId) {
              activeSpeechUtteranceIdRef.current = null;
            }
          }
          setLivePartial("");
          const preservedPause = preserveBargeInHoldOnError(wasIdleStreaming, currentVoiceMeta);
          const msg = preservedPause
            ? "长语音接收超时，任务已保持暂停，请重试、改用文字或手动继续"
            : "长语音接收超时，未执行，请重试";
          showToast(msg, 3400, { tone: preservedPause ? "error" : "warn" });
          onVoiceError?.(msg);
          if (!preservedPause) {
            const timeoutRoute = decideVoiceFinalRoute({
              text: "",
              statusActive: Boolean(statusRef.current?.active),
              bargeInActive: bargeInActiveRef.current,
              voiceAutoSend: settingsRef.current?.voice_auto_send !== false,
              isStop: false,
              discarded: true,
              holdReason: bargeInHoldReasonRef.current,
              hasNewerActiveSpeech: Boolean(
                activeSpeechUtteranceIdRef.current || openUtteranceIdsRef.current.size > 0,
              ),
              bargeInRunId: bargeInRunIdRef.current,
              currentRunId: statusRef.current?.run_id,
            });
            if (timeoutRoute === "resume") {
              resumeBargeInIfNeeded();
            }
          }
        }, UTTERANCE_CHUNK_TTL_MS);
        pendingUtteranceRef.current = {
          key: merged.uttKey,
          parts: merged.parts,
          lastIndex: merged.chunkIdx,
          timer,
        };
        setLivePartial(merged.joined ? `${merged.joined}…` : "");
        return;
      }

      const finalText = merged.joined;
      const isMultiChunk = merged.parts.length > 1 || (payload.chunkIndex ?? 0) > 0;
      const statusActive = Boolean(statusRef.current?.active);
      const voiceAutoSend = settingsRef.current?.voice_auto_send !== false;
      const finalIsStop = Boolean(finalText && isEmergencyStopUtterance(finalText));
      const finalIsFiller = isPureVoiceFiller(finalText);
      const finalIsNoise =
        !statusActive && voiceAutoSend ? isIdleVoiceNoise(finalText) : finalIsFiller;
      // Rule A: stop-evidence conflict (stop partial or boundary stop without long continuation).
      const stopPreviewConflict = Boolean(
        !finalIsStop &&
          !isMultiChunk &&
          (isAmbiguousStopDraft(finalText, { sawStopPreview: Boolean(stopPreview) }) ||
            (stopPreview &&
              (finalIsFiller ||
                isConflictingStopPreviewFinal(stopPreview, finalText, isEmergencyStopUtterance, {
                  multiChunk: isMultiChunk,
                  voicedMs: payload.voicedMs,
                })))),
      );
      // Rule A & B unified draft hold: non-filler stop conflicts (any mode/state) and short
      // active-run interruptions always keep the task paused and place text in the draft box.
      const holdAsDraft = Boolean(
        !finalIsStop &&
          !isMultiChunk &&
          !finalIsFiller &&
          finalText &&
          (stopPreviewConflict || (statusActive && isShortActiveVoiceDraft(finalText))),
      );
      if (stopPreviewConflict && !holdAsDraft) {
        holdOnStopPreviewConflict();
        return;
      }
      const route = decideVoiceFinalRoute({
        text: finalText,
        statusActive,
        bargeInActive: bargeInActiveRef.current,
        voiceAutoSend,
        isStop: finalIsStop,
        suppressed: Boolean(payload.suppressed && !finalText),
        isNoise: holdAsDraft ? false : finalIsNoise,
        holdAsDraft,
        holdReason: bargeInHoldReasonRef.current,
        hasNewerActiveSpeech,
        bargeInRunId: bargeInRunIdRef.current,
        currentRunId,
        originRunId,
        lastCompletedRunId,
        staleAfterStop: payload.staleAfterStop,
        awaitingStartedRunStatus,
        stopPreviewConflict,
      });

      if (route === "stop") {
        triggerVoiceEmergencyStop({ utteranceId: payload.utteranceId });
        return;
      }

      markUtteranceSettled(payload.utteranceId);

      if (route === "defer") {
        deferredVoiceTextRef.current = deferredVoiceTextRef.current
          ? `${deferredVoiceTextRef.current} ${finalText}`
          : finalText;
        if (deferredVoiceMetaRef.current === null) {
          deferredVoiceMetaRef.current = currentVoiceMeta;
        } else if (
          typeof currentVoiceMeta.stopEpoch === "number" &&
          (deferredVoiceMetaRef.current.stopEpoch === undefined ||
            currentVoiceMeta.stopEpoch < deferredVoiceMetaRef.current.stopEpoch)
        ) {
          deferredVoiceMetaRef.current = {
            ...deferredVoiceMetaRef.current,
            stopEpoch: currentVoiceMeta.stopEpoch,
          };
        }
        return;
      }
      if (route === "resume" || route === "ignore") {
        if (flushDeferredIfSettled()) {
          return;
        }
        if (route === "resume") {
          resumeBargeInIfNeeded();
        } else if (startedIdleStreamingRun && !hasNewerActiveSpeech) {
          clearBargeInState();
          clientRef.current?.resumeAfterBargeIn();
        }
        return;
      }
      if (stopPreviewConflict) {
        clearDeferredVoiceAction();
        setLivePartial("");
      }
      const pendingText = deferredVoiceTextRef.current;
      const pendingMeta = deferredVoiceMetaRef.current;
      deferredVoiceTextRef.current = "";
      deferredVoiceMetaRef.current = null;
      const combinedText = pendingText ? `${pendingText} ${finalText}` : finalText;
      const dispatchMeta: VoiceCommandMeta =
        pendingMeta &&
        typeof pendingMeta.stopEpoch === "number" &&
        (currentVoiceMeta.stopEpoch === undefined ||
          pendingMeta.stopEpoch < currentVoiceMeta.stopEpoch)
          ? { ...currentVoiceMeta, stopEpoch: pendingMeta.stopEpoch }
          : currentVoiceMeta;
      dispatchResolvedVoiceText(combinedText, payload, {
        holdAsDraft,
        voiceMeta: dispatchMeta,
        awaitingStartedRunStatus,
      });
    },
    [
      clearBargeInState,
      clearDeferredVoiceAction,
      clearPendingUtterance,
      clientRef,
      discardUnpromotedStreamingInit,
      dispatchResolvedVoiceText,
      ensureBargeInActive,
      hasMatchingOpenUtterance,
      isUnpromotedStreamingInit,
      markUtteranceSettled,
      onVoiceError,
      preserveBargeInHoldOnError,
      resumeBargeInIfNeeded,
      settingsRef,
      showToast,
      statusRef,
      triggerVoiceEmergencyStop,
    ],
  );

  const toggleVoiceImpl = useCallback(async (opts?: { autoReopen?: boolean }) => {
    const isAutoReopen = Boolean(opts?.autoReopen);
    if (micStartingRef.current && !micOnRef.current) {
      teardownAudio({ graceful: false });
      return;
    }
    if (micOnRef.current) {
      // User manually clicked mic-off: release mic tracks immediately, flush tail PCM, and
      // allow a brief drain window so trailing spoken words still finalize cleanly.
      teardownAudio({ graceful: true });
      return;
    }
    if (audioStreamRef.current || audioRef.current) return;
    const client = clientRef.current;
    if (!client) return;
    if (settingsRef.current?.voice_channel === "off") {
      setDispatchError("当前仅键盘输入，可在设置中开启语音。");
      expandHud();
      return;
    }

    // Let any in-flight graceful drain finish settling (stop / steer / draft / noise resume /
    // error hold) before opening a fresh microphone capture, so rapidly turning the mic off and
    // back on never drops a trailing stop/correction or fires a premature `task.resume`.
    const draining = drainingStreamRef.current;
    let waitedForDrain = false;
    if (draining) {
      const mustWaitForDrain = Boolean(
        draining.hasPendingDrain() ||
          draining.hasUnfinalizedSpeech() ||
          (bargeInActiveRef.current && !bargeInHoldReasonRef.current) ||
          pendingUtteranceRef.current ||
          deferredVoiceTextRef.current ||
          openUtteranceIdsRef.current.size > 0 ||
          activeSpeechUtteranceIdRef.current,
      );
      if (mustWaitForDrain) {
        waitedForDrain = true;
        const reopenToken = ++pendingReopenTokenRef.current;
        const drainSignal = captureAbortRef.current.signal;
        drainingReopenRef.current = true;
        setDrainingReopen(true);
        micStartingRef.current = true;
        setMicStarting(true);
        setDispatchError("");
        setVoiceHint("等待语音收尾…");
        try {
          await draining.whenDrained();
        } finally {
          if (
            pendingReopenTokenRef.current === reopenToken &&
            !drainSignal.aborted &&
            !audioStreamRef.current &&
            !audioRef.current
          ) {
            drainingReopenRef.current = false;
            setDrainingReopen(false);
          }
        }
        const latestVoiceChannel: string | undefined = settingsRef.current?.voice_channel;
        if (
          drainSignal.aborted ||
          pendingReopenTokenRef.current !== reopenToken ||
          !micStartingRef.current ||
          audioStreamRef.current ||
          audioRef.current ||
          latestVoiceChannel === "off"
        ) {
          if (
            pendingReopenTokenRef.current === reopenToken &&
            !drainSignal.aborted &&
            !audioStreamRef.current &&
            !audioRef.current
          ) {
            micStartingRef.current = false;
            setMicStarting(false);
            drainingReopenRef.current = false;
            setDrainingReopen(false);
            setVoiceHint("");
          }
          return;
        }
      }
      if (drainingStreamRef.current) {
        const leftover = drainingStreamRef.current;
        drainingStreamRef.current = null;
        const hadUnresolved = Boolean(
          leftover.hasPendingDrain() ||
            leftover.hasUnfinalizedSpeech() ||
            pendingUtteranceRef.current ||
            deferredVoiceTextRef.current ||
            openUtteranceIdsRef.current.size > 0 ||
            activeSpeechUtteranceIdRef.current,
        );
        leftover.closeImmediate();
        if (hadUnresolved) {
          const preservedPause = preserveBargeInHoldOnError();
          if (preservedPause) {
            const msg = "上一条语音尚未收尾，任务已保持暂停，请重新口述、改用文字或手动继续";
            showToast(msg, 3400, { tone: "error" });
            onVoiceError?.(msg);
          }
        } else if (!waitedForDrain) {
          resumeBargeInIfNeeded();
        }
      }
    }
    resetCaptureSessionState();

    stopSpeech();
    micStartingRef.current = true;
    setMicStarting(true);
    if (!waitedForDrain) {
      clearToast();
    }
    setDispatchError("");
    setNotice((prev) => (prev?.kind === "error" ? null : prev));
    setVoiceHint(bargeInActiveRef.current ? getActiveBargeInHint() : "聆听中");

    const signal = captureAbortRef.current.signal;
    const voiceDenoiseMode: VoiceDenoiseMode =
      settingsRef.current?.voice_denoise_mode ?? "balanced";
    const voiceSensitivity: VoiceSensitivity = settingsRef.current?.voice_sensitivity ?? "balanced";
    const noiseSuppression = voiceDenoiseMode !== "off";
    let preStreamPromise: Promise<{ stream?: MediaStream; error?: string }> | null = null;
    // Defer getUserMedia until daemon `audio.ready` on automatic reopens (after settings change
    // or graceful drain) so a rejected channel handshake never even opens the mic.
    if (!waitedForDrain && !isAutoReopen && navigator.mediaDevices?.getUserMedia) {
      const p = navigator.mediaDevices
        .getUserMedia({
          audio: buildMicAudioConstraints(voiceDenoiseMode),
          video: false,
        })
        .then((stream): { stream?: MediaStream; error?: string } => {
          if (signal.aborted) {
            stream.getTracks().forEach((t) => t.stop());
            return {};
          }
          return { stream };
        })
        .catch((err): { stream?: MediaStream; error?: string } => ({
          error: err instanceof Error ? err.message : String(err),
        }));
      preStreamPromise = p;
      signal.addEventListener(
        "abort",
        () => {
          void p.then((res) => res.stream?.getTracks().forEach((t) => t.stop()));
        },
        { once: true },
      );
    }

    const boundSettings = settingsRef.current;
    const boundChannel: VoiceChannel =
      boundSettings?.voice_channel === "off" ? "off" : "local";
    const boundAsrModel: LocalAsrModel = normalizeLocalAsrModel(boundSettings?.local_asr_model);
    activeAudioBindingRef.current = boundSettings
      ? {
          channel: boundChannel,
          localAsrModel: boundAsrModel,
          denoiseMode: voiceDenoiseMode,
          sensitivity: voiceSensitivity,
        }
      : null;

    const openOpts = boundSettings
      ? { expectedVoiceChannel: boundChannel, expectedLocalAsrModel: boundAsrModel }
      : undefined;

    let handle: AudioStreamHandle | null = null;
    handle = client.openAudioStream(
      {
      onReady: async () => {
        if (signal.aborted || audioRef.current) {
          handle?.closeImmediate();
          return;
        }
        const pre = preStreamPromise ? await preStreamPromise : {};
        preStreamPromise = null;
        if (signal.aborted || audioRef.current) {
          pre.stream?.getTracks().forEach((t) => t.stop());
          handle?.closeImmediate();
          return;
        }
        if (pre.error) {
          handle?.closeImmediate();
          if (audioStreamRef.current === handle) {
            audioStreamRef.current = null;
            activeAudioBindingRef.current = null;
          }
          micStartingRef.current = false;
          setMicStarting(false);
          setVoiceHint("");
          setDispatchError(`无法启动麦克风：${pre.error}`);
          expandHud();
          return;
        }
        const capture = new MicStreamCapture({
          noiseSuppression,
          onPcmChunk: (chunk) => {
            if (!signal.aborted && !handle?.sendPcm(chunk)) {
              teardownAudio({ graceful: false });
              showToast("语音连接中断，请重试", 3200, { tone: "error" });
            }
          },
          onLevel: (lvl) => {
            const q = quantizeAudioLevel(lvl);
            setAudioLevel((prev) => (prev === q ? prev : q));
            if (q >= VOICE_SPEECH_RMS_THRESHOLD) {
              pulseUserSpeaking();
            }
          },
          onError: (msg) => {
            if (signal.aborted) return;
            teardownAudio({ graceful: false });
            setDispatchError(`无法启动麦克风：${msg}`);
            expandHud();
          },
        });
        audioRef.current = capture;
        await capture.start(pre.stream);
        if (signal.aborted || audioRef.current !== capture) {
          capture.stop();
          handle?.closeImmediate();
          return;
        }
        micStartingRef.current = false;
        setMicStarting(false);
        if (capture.active) {
          micOnRef.current = true;
          setMicOn(true);
          const running = Boolean(
            statusRef.current?.active && statusRef.current?.state === "running",
          );
          handle?.setActive(running, ttsSpeakingRef.current, LOCAL_AUDIO_PARTIAL_INTERVAL_MS);
          setVoiceHint(bargeInActiveRef.current ? getActiveBargeInHint() : "聆听中");
        } else {
          teardownAudio({ graceful: false });
        }
      },
      onSpeechStart: (_isBargeIn, utteranceId, meta) => {
        if (signal.aborted) return;
        const curStatus = statusRef.current;
        const staleStopEpoch =
          typeof meta?.stopEpoch === "number" &&
          typeof curStatus?.stop_epoch === "number" &&
          meta.stopEpoch !== curStatus.stop_epoch;
        const awaitingStartedSpeechStatus = Boolean(
          typeof meta?.originRunId === "number" &&
            (typeof curStatus?.run_id !== "number" || meta.originRunId > curStatus.run_id),
        );
        if (
          isStaleEndedRunUtterance({
            statusActive: Boolean(curStatus?.active),
            currentRunId: curStatus?.run_id,
            originRunId: meta?.originRunId,
            lastCompletedRunId: curStatus?.last_completed_run_id,
            staleFromStopEpoch: staleStopEpoch,
            awaitingStartedRunStatus: awaitingStartedSpeechStatus,
          })
        ) {
          return;
        }
        if (utteranceId) {
          openUtteranceIdsRef.current.add(utteranceId);
        } else {
          activeAnonPartialUidRef.current = null;
        }
        const resolvedStopEpoch = syncAuthoritativeUtteranceMeta(utteranceId, meta);
        activeSpeechUtteranceIdRef.current = utteranceId ?? null;
        pulseUserSpeaking(900);
        stopSpeech();
        const speechAction = decideSpeechStartAction({
          statusActive: Boolean(curStatus?.active),
          bargeInActive: bargeInActiveRef.current,
        });
        const speechVoiceMeta: VoiceCommandMeta = {
          stopEpoch: resolvedStopEpoch,
          utteranceId,
          audioSessionId: audioStreamRef.current?.getSessionId(),
          originRunId: typeof meta?.originRunId === "number" ? meta.originRunId : undefined,
        };
        if (speechAction === "barge_in" && clientRef.current?.bargeIn(speechVoiceMeta)) {
          const runId =
            typeof meta?.originRunId === "number"
              ? meta.originRunId
              : typeof curStatus?.run_id === "number"
                ? curStatus.run_id
                : null;
          bargeInActiveRef.current = true;
          setHoldReason(null);
          bargeInRunIdRef.current = runId;
          setBargeInActive(true);
          if (runId !== null) {
            clientRef.current?.holdBargeIn(runId, "speech", speechVoiceMeta);
          }
        }
        setVoiceHint(bargeInActiveRef.current ? getActiveBargeInHint() : "聆听中…");
      },
      onBackpressureDrop: () => {
        if (signal.aborted) return;
        clearDeferredVoiceAction();
        const activeUid = activeSpeechUtteranceIdRef.current;
        let hadIdleStreaming = false;
        if (activeUid) {
          openUtteranceIdsRef.current.delete(activeUid);
          utteranceOriginRunIdRef.current.delete(activeUid);
          utteranceStopEpochRef.current.delete(activeUid);
          utteranceStopPreviewRef.current.delete(activeUid);
          stopPreviewFrozenKeysRef.current.delete(activeUid);
          lastPartialSteerTextRef.current.delete(activeUid);
          hadIdleStreaming = partialSteerStartedIdleRunRef.current.delete(activeUid);
          markUtteranceSettled(activeUid);
          activeSpeechUtteranceIdRef.current = null;
          droppedAudioInFlightRef.current = false;
        } else {
          utteranceStopEpochRef.current.delete("__unnamed__");
          utteranceStopPreviewRef.current.delete("__unnamed__");
          stopPreviewFrozenKeysRef.current.delete("__unnamed__");
          lastPartialSteerTextRef.current.delete("__unnamed__");
          hadIdleStreaming = partialSteerStartedIdleRunRef.current.delete("__unnamed__");
          activeAnonPartialUidRef.current = null;
          droppedAudioInFlightRef.current = true;
        }
        setStopPreviewFrozen(stopPreviewFrozenKeysRef.current.size > 0);
        clearPendingUtterance();
        setLivePartial("");
        if (!resumeBargeInIfNeeded() && hadIdleStreaming) {
          clearBargeInState();
          clientRef.current?.resumeAfterBargeIn();
        }
        showToast("音频发送拥塞丢帧，本次语音已作废，请重说", 3000, { tone: "warn" });
      },
      onBackpressureRecovered: () => {
        if (signal.aborted) return;
        droppedAudioInFlightRef.current = false;
        clearUtteranceRefs();
      },
      onPartial: (text, utteranceId, audioIncomplete, voicedMs, meta) => {
        if (signal.aborted) return;
        stopSpeech();
        // Always detect explicit emergency-stop previews FIRST (even while idle or if status lags)
        // so the same utterance's final transcript can never dispatch `task.start` or `task.steer`.
        // Skip if this exact utterance ID already fired emergency stop.
        if (utteranceId && stoppedUtteranceIdsRef.current.has(utteranceId)) {
          return;
        }
        if (isEmergencyStopUtterance(text, { partial: true })) {
          triggerVoiceEmergencyStop({ utteranceId, fromPartial: true });
          return;
        }
        if (audioIncomplete) {
          if (utteranceId) {
            openUtteranceIdsRef.current.delete(utteranceId);
            utteranceStopPreviewRef.current.delete(utteranceId);
            stopPreviewFrozenKeysRef.current.delete(utteranceId);
            lastPartialSteerTextRef.current.delete(utteranceId);
          } else {
            utteranceStopPreviewRef.current.delete("__unnamed__");
            stopPreviewFrozenKeysRef.current.delete("__unnamed__");
            lastPartialSteerTextRef.current.delete("__unnamed__");
          }
          setStopPreviewFrozen(stopPreviewFrozenKeysRef.current.size > 0);
          markUtteranceSettled(utteranceId);
          if (utteranceId && activeSpeechUtteranceIdRef.current === utteranceId) {
            activeSpeechUtteranceIdRef.current = null;
          }
          return;
        }
        if (
          (utteranceId && settledUtteranceIdsRef.current.has(utteranceId)) ||
          droppedAudioInFlightRef.current
        ) {
          return;
        }
        const previewKey = utteranceId ?? "__unnamed__";
        const uttStopEpoch = syncAuthoritativeUtteranceMeta(utteranceId, meta);
        const currentStopEpoch = statusRef.current?.stop_epoch;
        const stalePartialStopEpoch =
          typeof uttStopEpoch === "number" &&
          typeof currentStopEpoch === "number" &&
          uttStopEpoch !== currentStopEpoch;
        const trackedPartialOriginRunId = utteranceId
          ? utteranceOriginRunIdRef.current.get(utteranceId)
          : (unnamedSpeechOriginRunIdRef.current ?? undefined);
        const statusActiveNow = Boolean(statusRef.current?.active);
        const currentRunIdNow = statusRef.current?.run_id;
        const lastCompletedNow = statusRef.current?.last_completed_run_id;
        const isIdleStreamingRun =
          partialSteerStartedIdleRunRef.current.has(previewKey) ||
          isUnpromotedStreamingInit(previewKey);
        const awaitingStartedPartialStatus = Boolean(
          (isIdleStreamingRun && statusActiveNow && statusRef.current?.streaming_init === true) ||
            (typeof meta?.originRunId === "number" &&
              (typeof currentRunIdNow !== "number" || meta.originRunId > currentRunIdNow)),
        );
        if (
          isStaleEndedRunUtterance({
            statusActive: statusActiveNow,
            currentRunId: currentRunIdNow,
            originRunId: trackedPartialOriginRunId,
            lastCompletedRunId: lastCompletedNow,
            staleFromStopEpoch: stalePartialStopEpoch,
            awaitingStartedRunStatus: awaitingStartedPartialStatus,
          })
        ) {
          return;
        }
        const nextPreview = updateUtteranceStopPreview(
          utteranceStopPreviewRef.current.get(previewKey),
          text,
          isEmergencyStopUtterance,
          { voicedMs },
        );
        if (nextPreview) {
          rememberBoundedEntry(utteranceStopPreviewRef.current, previewKey, nextPreview);
        }
        if (utteranceId) {
          openUtteranceIdsRef.current.add(utteranceId);
          activeSpeechUtteranceIdRef.current = utteranceId;
        }
        pulseUserSpeaking(1100);
        clearToast();
        clearRecognized();
        setLivePartial(`${text}…`);

        const isStopPreview = Boolean(nextPreview && !nextPreview.sawNonStopContinuation);
        const isAmbiguousStop = isAmbiguousStopDraft(text, {
          sawStopPreview: Boolean(nextPreview),
        });
        const isStopLikePartial = Boolean(isStopPreview || isAmbiguousStop);
        const actWhileSpeaking = settingsRef.current?.act_while_speaking !== false;
        const voiceAutoSend = settingsRef.current?.voice_auto_send !== false;
        const statusNowActive = Boolean(statusRef.current?.active);
        const holdPartialAsDraft = Boolean(
          isAmbiguousStop ||
            (statusNowActive && !isIdleStreamingRun && isShortActiveVoiceDraft(text)),
        );
        const audioSessionId = handle?.getSessionId() ?? audioStreamRef.current?.getSessionId();
        if (isStopLikePartial && (statusNowActive || bargeInActiveRef.current)) {
          if (!stopPreviewFrozenKeysRef.current.has(previewKey)) {
            rememberBoundedId(stopPreviewFrozenKeysRef.current, previewKey);
            lastPartialSteerTextRef.current.delete(previewKey);
            clientRef.current?.bargeIn({
              stopEpoch: uttStopEpoch,
              utteranceId,
              audioSessionId,
              originRunId: trackedPartialOriginRunId,
            });
          }
          setStopPreviewFrozen(true);
          setVoiceHint(BARGE_IN_VOICE_HINT);
        } else if (!isStopLikePartial && stopPreviewFrozenKeysRef.current.delete(previewKey)) {
          const stillFrozen = stopPreviewFrozenKeysRef.current.size > 0;
          setStopPreviewFrozen(stillFrozen);
          if (!stillFrozen && bargeInActiveRef.current) {
            setVoiceHint(getActiveBargeInHint());
          }
        }
        if (
          !holdPartialAsDraft &&
          shouldDispatchPartialSteer({
            text,
            prevDispatchedText: lastPartialSteerTextRef.current.get(previewKey),
            actWhileSpeaking,
            voiceAutoSend,
            isStopPreview,
            isNoise: isIdleVoiceNoise(text),
            audioIncomplete,
            statusActive: statusNowActive,
            bargeInActive: bargeInActiveRef.current,
            isIdleStreamingRun,
            utteranceStopEpoch: uttStopEpoch,
            currentStopEpoch,
          })
        ) {
          const wasIdle = !statusNowActive;
          let effectiveUid = utteranceId;
          if (!effectiveUid) {
            if (!activeAnonPartialUidRef.current) {
              activeAnonPartialUidRef.current = `partial-anon-${++partialAnonSeqRef.current}`;
            }
            effectiveUid = activeAnonPartialUidRef.current;
          }
          if (clientRef.current?.partialSteer(text, effectiveUid, uttStopEpoch, audioSessionId)) {
            rememberBoundedEntry(lastPartialSteerTextRef.current, previewKey, text);
            if (wasIdle) {
              rememberBoundedId(partialSteerStartedIdleRunRef.current, previewKey);
              bargeInActiveRef.current = true;
              setHoldReason(null);
              bargeInRunIdRef.current = null;
              setBargeInActive(true);
              setVoiceHint(LIVE_ACT_VOICE_HINT);
            }
          }
        }
      },
      onFinal: (payload) => {
        if (signal.aborted) return;
        if (
          !payload.chunkTruncated &&
          drainingStreamRef.current === handle &&
          !handle?.hasPendingDrain()
        ) {
          drainingStreamRef.current = null;
        }
        handleFinalVoiceText(payload);
        if (!payload.chunkTruncated && openUtteranceIdsRef.current.size === 0) {
          setLivePartial("");
          clearUserSpeaking();
        }
        if (!payload.chunkTruncated && micOnRef.current && !bargeInActiveRef.current) {
          setVoiceHint("聆听中");
        }
      },
      onFlushed: (info) => {
        const isCurrentOrDraining =
          audioStreamRef.current === handle || drainingStreamRef.current === handle;
        if (!isCurrentOrDraining) return;
        if (drainingStreamRef.current === handle) {
          drainingStreamRef.current = null;
        }
        const hadDeferred = Boolean(deferredVoiceTextRef.current);
        const hadPendingChunk = Boolean(pendingUtteranceRef.current);
        const hadIdleStreaming = partialSteerStartedIdleRunRef.current.size > 0;
        clearDeferredVoiceAction();
        if (hadPendingChunk) {
          clearPendingUtterance();
          setLivePartial("");
        }
        clearUtteranceRefs();
        if (hadDeferred || hadPendingChunk || info.hadUnfinalizedSpeech) {
          const preservedPause = preserveBargeInHoldOnError(hadIdleStreaming);
          const msg = preservedPause
            ? "语音收尾异常，任务已保持暂停，请重试、改用文字或手动继续"
            : "语音收尾异常，未执行未确认指令，请重试";
          showToast(msg, 3400, { tone: preservedPause ? "error" : "warn" });
          onVoiceError?.(msg);
          return;
        }
        if (!resumeBargeInIfNeeded() && hadIdleStreaming) {
          discardUnpromotedStreamingInit();
        }
      },
      onUnavailable: (detail, source) => {
        const isCurrentOrDraining =
          audioStreamRef.current === handle || drainingStreamRef.current === handle;
        if (!isCurrentOrDraining) return;
        const hadIdleStreaming = partialSteerStartedIdleRunRef.current.size > 0;
        clearDeferredVoiceAction();
        clearUtteranceRefs();
        if (drainingStreamRef.current === handle) {
          drainingStreamRef.current = null;
        }
        if (pendingUtteranceRef.current) {
          clearPendingUtterance();
          setLivePartial("");
        }
        const preservedPause = preserveBargeInHoldOnError(hadIdleStreaming);
        const fallbackDetail =
          source === "transcript.error" ? "语音识别失败，请重试" : "语音服务暂不可用";
        const toastMsg = preservedPause
          ? "语音识别失败，任务已保持暂停，请重试或改用文字"
          : detail || fallbackDetail;
        const toastMs = preservedPause ? 3600 : 3200;
        if (audioStreamRef.current === handle) {
          teardownAudio({ graceful: false });
        } else {
          resumeBargeInIfNeeded();
        }
        showToast(toastMsg, toastMs, { tone: "error" });
        onVoiceError?.(toastMsg);
      },
      onClose: (info) => {
        const isCurrentOrDraining =
          audioStreamRef.current === handle || drainingStreamRef.current === handle;
        if (!isCurrentOrDraining) return;
        const hadDeferred = Boolean(deferredVoiceTextRef.current);
        const hadPendingChunk = Boolean(pendingUtteranceRef.current);
        const hadIdleStreaming = partialSteerStartedIdleRunRef.current.size > 0;
        const hadLocalOpenSpeech =
          openUtteranceIdsRef.current.size > 0 || Boolean(activeSpeechUtteranceIdRef.current);
        const unresolvedSpeech = Boolean(
          info?.hadUnfinalizedSpeech || hadDeferred || hadPendingChunk || hadLocalOpenSpeech,
        );
        clearDeferredVoiceAction();
        clearUtteranceRefs();
        if (drainingStreamRef.current === handle) {
          drainingStreamRef.current = null;
        }
        if (pendingUtteranceRef.current) {
          clearPendingUtterance();
          setLivePartial("");
          if (!info?.timedOut && !unresolvedSpeech) {
            showToast("语音连接断开，长语音未完整接收，已取消", 3000, { tone: "warn" });
          }
        }
        if (unresolvedSpeech) {
          const preservedPause = preserveBargeInHoldOnError(hadIdleStreaming);
          const msg = info?.timedOut
            ? preservedPause
              ? "语音收尾超时，任务已保持暂停，请重试、改用文字或手动继续"
              : "语音收尾超时，未执行未确认指令，请重试"
            : preservedPause
              ? "语音连接中断，任务已保持暂停，请重试、改用文字或手动继续"
              : "语音连接断开，未执行未确认指令，请重试";
          showToast(msg, 3600, { tone: preservedPause ? "error" : "warn" });
          onVoiceError?.(msg);
          if (audioStreamRef.current === handle) {
            audioStreamRef.current = null;
            activeAudioBindingRef.current = null;
            teardownAudio({ graceful: false });
          } else {
            resumeBargeInIfNeeded();
          }
          return;
        }
        if (audioStreamRef.current === handle) {
          audioStreamRef.current = null;
          activeAudioBindingRef.current = null;
          if (audioRef.current || micStartingRef.current) {
            teardownAudio({ graceful: false });
            const msg = "语音已断开，请重试";
            showToast(msg, 3200, { tone: "error" });
            onVoiceError?.(msg);
          } else {
            resumeBargeInIfNeeded();
          }
        } else {
          resumeBargeInIfNeeded();
        }
      },
      },
      openOpts,
    );
    audioStreamRef.current = handle;
  }, [
    clearDeferredVoiceAction,
    clearPendingUtterance,
    clearRecognized,
    clearToast,
    clearUserSpeaking,
    clearUtteranceRefs,
    clientRef,
    discardUnpromotedStreamingInit,
    expandHud,
    getActiveBargeInHint,
    handleFinalVoiceText,
    isUnpromotedStreamingInit,
    markUtteranceSettled,
    onVoiceError,
    preserveBargeInHoldOnError,
    pulseUserSpeaking,
    rememberUtteranceOriginRun,
    rememberUtteranceStopEpoch,
    resetCaptureSessionState,
    resumeBargeInIfNeeded,
    setDispatchError,
    setHoldReason,
    setNotice,
    settingsRef,
    showToast,
    statusRef,
    stopSpeech,
    syncAuthoritativeUtteranceMeta,
    teardownAudio,
    triggerVoiceEmergencyStop,
    ttsSpeakingRef,
  ]);

  const toggleVoice = useCallback(() => toggleVoiceImpl(), [toggleVoiceImpl]);

  const handleVoiceSettingsChange = useCallback(
    (prev: UiSettings, next: UiSettings) => {
      const bound = activeAudioBindingRef.current;
      const effectivePrevChannel: VoiceChannel = bound
        ? bound.channel
        : prev.voice_channel === "off"
          ? "off"
          : "local";
      const nextChannel: VoiceChannel = next.voice_channel === "off" ? "off" : "local";
      const effectivePrevAsrModel: LocalAsrModel = bound
        ? bound.localAsrModel
        : normalizeLocalAsrModel(prev.local_asr_model);
      const nextAsrModel: LocalAsrModel = normalizeLocalAsrModel(next.local_asr_model);
      const effectivePrevDenoise: VoiceDenoiseMode = bound
        ? bound.denoiseMode
        : (prev.voice_denoise_mode ?? "balanced");
      const effectivePrevSensitivity: VoiceSensitivity = bound
        ? bound.sensitivity
        : (prev.voice_sensitivity ?? "balanced");
      const nextDenoise: VoiceDenoiseMode = next.voice_denoise_mode ?? "balanced";
      const nextSensitivity: VoiceSensitivity = next.voice_sensitivity ?? "balanced";
      const channelChanged = effectivePrevChannel !== nextChannel;
      const asrModelChanged = effectivePrevAsrModel !== nextAsrModel;
      const audioTuningChanged =
        effectivePrevDenoise !== nextDenoise || effectivePrevSensitivity !== nextSensitivity;
      const audioConfigChanged = asrModelChanged || audioTuningChanged;
      const action = decideVoiceSettingsChangeAction({
        prevChannel: effectivePrevChannel,
        nextChannel,
        audioConfigChanged,
        micOn: micOnRef.current,
        micStarting: micStartingRef.current,
        drainingReopen: drainingReopenRef.current,
      });
      if (action === "none") {
        return;
      }

      if (action === "defer_reopen_off") {
        pendingReopenTokenRef.current += 1;
        drainingReopenRef.current = false;
        setDrainingReopen(false);
        micStartingRef.current = false;
        setMicStarting(false);
        setVoiceHint("");
        showToast("语音输入已关闭，当前语音收尾后将不再开麦", 2600, { tone: "info" });
        return;
      }
      if (action === "defer_reopen_switch") {
        showToast(
          formatVoiceSettingsChangeToast({
            action,
            channelChanged,
            asrModelChanged,
            audioTuningChanged,
          }),
          2600,
          { tone: "info" },
        );
        return;
      }
      if (action === "teardown_graceful" || action === "teardown_immediate") {
        teardownAudio({ graceful: action === "teardown_graceful" });
        showToast("语音输入已关闭，已安全关闭麦克风", 2600, { tone: "info" });
        return;
      }
      if (action === "reconnect_graceful" || action === "reconnect_immediate") {
        teardownAudio({ graceful: action === "reconnect_graceful" });
        void toggleVoiceImpl({ autoReopen: true });
        showToast(
          formatVoiceSettingsChangeToast({
            action,
            channelChanged,
            asrModelChanged,
            audioTuningChanged,
          }),
          2400,
          { tone: "info" },
        );
      }
    },
    [showToast, teardownAudio, toggleVoiceImpl],
  );

  const voiceActive = micOn || micStarting;
  const effectiveActWhileSpeaking =
    actWhileSpeaking ?? settingsRef.current?.act_while_speaking !== false;
  const effectiveStatusActWhileSpeaking =
    statusActWhileSpeaking ?? isStatusActWhileSpeaking(statusRef.current);
  const effectiveVoiceAutoSend =
    voiceAutoSend ?? settingsRef.current?.voice_auto_send !== false;
  const liveActWhileSpeaking = isLiveActWhileSpeakingBargeIn({
    statusActive,
    statusBargeIn,
    bargeInActive,
    actWhileSpeaking: effectiveActWhileSpeaking,
    statusActWhileSpeaking: effectiveStatusActWhileSpeaking,
    voiceAutoSend: effectiveVoiceAutoSend,
    holdReason: bargeInHoldReason,
    stopPreviewFrozen,
    voiceActive,
  });
  const voicePhase = deriveVoiceActivityPhase({
    micOn,
    micStarting,
    isBargeIn: Boolean(statusActive && (statusBargeIn || bargeInActive) && !liveActWhileSpeaking),
    userSpeaking,
    hasLivePartial: Boolean(livePartial),
  });

  return {
    micOn,
    micStarting,
    drainingReopen,
    micOnRef,
    micStartingRef,
    bargeInActive,
    bargeInHoldReason,
    stopPreviewFrozen,
    liveActWhileSpeaking,
    userSpeaking,
    voicePhase,
    audioLevel,
    voiceHint,
    livePartial,
    lastRecognized,
    voiceActive,
    teardownAudio,
    toggleVoice,
    handleVoiceSettingsChange,
    resetForStop,
    clearBargeInState,
    resumeBargeInIfIdleSpeech,
    hasLiveCapture,
    cleanupVoice,
  };
}
