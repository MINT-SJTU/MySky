import React, { useEffect, useRef, useState } from "react";
import { buildUiAuthHeaders, resolveBrowserDaemonConfig } from "../shared/client";
import { humanizeProbeError } from "../shared/copy";
import type {
  AudioCapabilities,
  GatewayProbeResult,
  LocalAsrModel,
  SafetyMode,
  UiSettings,
  UpdateChannel,
  UpdateStatusSnapshot,
  VoiceChannel,
  VoiceDenoiseMode,
  VoiceHotkeyState,
  VoiceModelDownloadSnapshot,
  VoiceModelDownloadSource,
  VoiceModelsOverview,
  VoiceSensitivity,
} from "../shared/types";
import {
  classifyRecorderKeyDown,
  classifyRecorderKeyUp,
  formatVoiceHotkeyDisplay,
  getDefaultVoiceHotkey,
} from "../shared/voiceHotkey";
import {
  buildSparsePatch,
  describeLocalAsrModel,
  describeLocalAudioCapabilities,
  describeUpdateState,
  describeVoiceDenoiseMode,
  describeVoiceModelCardState,
  describeVoiceModelProgress,
  describeVoiceSensitivity,
  formatBytes,
  formatShortCommit,
  formatUpdateTimestamp,
  formatUpdateVersion,
  getVoiceModelDisplayName,
  isSafeExternalHttpsUrl,
  isVoiceModelDownloadActive,
  nextDeleteConfirmState,
  normalizeGatewayOrigin,
  normalizeLocalAsrModel,
  normalizeUpdateChannel,
  normalizeUpdateIntervalHours,
  normalizeVoiceModelSource,
  rebaseDraftOnRemote,
  shouldApplyRemoteSnapshot,
  toDraft,
  type DraftKey,
  type SettingsDraft,
} from "./settingsHelpers";
import {
  completeApplyUpdateWithAutoRelaunch,
  isUpdateRestartRequired,
  type AutoRelaunchHandle,
} from "./updateAutoRelaunch";
export { normalizeGatewayOrigin };

type Notice = { ok: boolean; text: string };

function BrandMark() {
  return (
    <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
      <circle cx="12" cy="12" r="8.4" stroke="currentColor" strokeWidth="1.9" />
      <circle cx="12" cy="12" r="2.8" fill="currentColor" />
    </svg>
  );
}

function ChevronGlyph() {
  return (
    <svg
      className="dev-chevron"
      width="12"
      height="12"
      viewBox="0 0 12 12"
      fill="none"
      aria-hidden="true"
    >
      <path
        d="M4.25 2.5 7.75 6l-3.5 3.5"
        stroke="currentColor"
        strokeWidth="1.5"
        strokeLinecap="round"
        strokeLinejoin="round"
      />
    </svg>
  );
}

function SwitchRow({
  title,
  badge,
  badgeTone,
  desc,
  checked,
  onChange,
  disabled = false,
  className,
}: {
  title: string;
  badge?: string;
  badgeTone?: "ok" | "info" | "warn" | "error";
  desc?: string;
  checked: boolean;
  onChange: (next: boolean) => void;
  disabled?: boolean;
  className?: string;
}) {
  return (
    <label
      className={`pref-row${disabled ? " is-disabled" : ""}${className ? ` ${className}` : ""}`}
    >
      <span className="pref-copy">
        <span className="pref-title-row">
          <span className="pref-title">{title}</span>
          {badge && (
            <span
              className={`pref-badge pref-badge-rec${
                badgeTone && badgeTone !== "ok" ? ` ${badgeTone}` : ""
              }`}
            >
              {badge}
            </span>
          )}
        </span>
        {desc && <span className="pref-desc">{desc}</span>}
      </span>
      <span className="ios-switch">
        <input
          type="checkbox"
          checked={checked}
          disabled={disabled}
          onChange={(e) => onChange(e.target.checked)}
        />
        <span className="ios-track" />
      </span>
    </label>
  );
}

function SettingsEditor({
  http,
  uiToken,
  platform,
  initial,
  initialCapabilities,
}: {
  http: string;
  uiToken: string;
  platform: string;
  initial: UiSettings;
  initialCapabilities: AudioCapabilities | null;
}) {
  const [saved, setSaved] = useState(initial);
  const [audioCapabilities, setAudioCapabilities] = useState<AudioCapabilities | null>(
    initialCapabilities,
  );
  const [baseDraft, setBaseDraft] = useState(() => toDraft(initial, platform));
  const [draft, setDraft] = useState(() => toDraft(initial, platform));
  const [dirtyKeys, setDirtyKeys] = useState<Set<DraftKey>>(() => new Set());
  const [busy, setBusy] = useState<"save" | "probe" | null>(null);
  const [hotkeyState, setHotkeyState] = useState<VoiceHotkeyState | null>(null);
  const [recordingHotkey, setRecordingHotkey] = useState(false);
  const [recordingPreview, setRecordingPreview] = useState("");
  const [captureHint, setCaptureHint] = useState<{
    tone: "info" | "warn" | "error";
    text: string;
  } | null>(null);
  const [updateStatus, setUpdateStatus] = useState<UpdateStatusSnapshot | null>(null);
  const [updateStatusLoaded, setUpdateStatusLoaded] = useState(false);
  const [updatePollTick, setUpdatePollTick] = useState(0);
  const [updateBusy, setUpdateBusy] = useState<"check" | "apply" | "relaunch" | null>(null);
  const [updateFeedback, setUpdateFeedback] = useState<Notice | null>(null);
  const [voiceModelsOverview, setVoiceModelsOverview] = useState<VoiceModelsOverview | null>(null);
  const [voiceModelSource, setVoiceModelSource] = useState<VoiceModelDownloadSource>("huggingface");
  const [voiceModelActionBusy, setVoiceModelActionBusy] = useState<
    "download" | "cancel" | "delete" | null
  >(null);
  const [deleteConfirmModel, setDeleteConfirmModel] = useState<LocalAsrModel | null>(null);
  const [voiceModelFeedback, setVoiceModelFeedback] = useState<Notice | null>(null);
  const [voiceModelPollTick, setVoiceModelPollTick] = useState(0);
  const [pageVisible, setPageVisible] = useState<boolean>(() =>
    typeof document !== "undefined" ? !document.hidden : true,
  );
  const [notice, setNotice] = useState<Notice | null>(null);
  const [confirmRetryExhausted, setConfirmRetryExhausted] = useState(false);
  const [probeMsg, setProbeMsg] = useState<Notice | null>(null);
  const [devOpen, setDevOpen] = useState(false);
  const devDrawerRef = useRef<HTMLElement | null>(null);
  const recorderBtnRef = useRef<HTMLButtonElement | null>(null);
  const recordingHotkeyRef = useRef(false);
  const pendingModifierKeyRef = useRef<string | null>(null);

  useEffect(() => {
    if (!devOpen) return;
    const timer = window.setTimeout(() => {
      const reduced =
        typeof window.matchMedia === "function" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      devDrawerRef.current?.scrollIntoView({
        behavior: reduced ? "auto" : "smooth",
        block: "nearest",
      });
    }, 120);
    return () => window.clearTimeout(timer);
  }, [devOpen]);

  const savedRef = useRef(saved);
  const baseDraftRef = useRef(baseDraft);
  const draftRef = useRef(draft);
  const dirtyKeysRef = useRef(dirtyKeys);
  const busyRef = useRef(busy);
  const updateBusyRef = useRef(updateBusy);
  const latestRevisionRef = useRef<number>(initial.revision);
  const fetchGenRef = useRef<number>(0);
  const inFlightGetGenRef = useRef<number>(0);
  const confirmRetryTimerRef = useRef<number | null>(null);
  const pendingResetConfirmRef = useRef<boolean>(false);
  const confirmRetryAttemptRef = useRef<number>(0);
  const syncFromDaemonRef = useRef<(() => Promise<void>) | null>(null);
  const healthCtrlRef = useRef<AbortController | null>(null);
  const updateCtrlRef = useRef<AbortController | null>(null);
  const updatePollTimerRef = useRef<number | null>(null);
  const autoRelaunchHandleRef = useRef<AutoRelaunchHandle | null>(null);
  const voiceModelsLoadedRef = useRef<boolean>(false);
  const voiceDownloadActiveRef = useRef<boolean>(false);
  const voiceModelsCtrlRef = useRef<AbortController | null>(null);
  const voiceModelsPollTimerRef = useRef<number | null>(null);
  const voiceModelActionBusyRef = useRef(voiceModelActionBusy);
  const prevVoiceDownloadActiveRef = useRef<boolean>(false);
  const unmountedRef = useRef<boolean>(false);
  const updateGenRef = useRef<number>(0);

  const clearUpdatePollTimer = () => {
    if (updatePollTimerRef.current !== null) {
      window.clearTimeout(updatePollTimerRef.current);
      updatePollTimerRef.current = null;
    }
  };

  const cancelAutoRelaunch = () => {
    if (autoRelaunchHandleRef.current !== null) {
      autoRelaunchHandleRef.current.cancel();
      autoRelaunchHandleRef.current = null;
    }
  };

  const clearVoiceModelsPollTimer = () => {
    if (voiceModelsPollTimerRef.current !== null) {
      window.clearTimeout(voiceModelsPollTimerRef.current);
      voiceModelsPollTimerRef.current = null;
    }
  };

  savedRef.current = saved;
  baseDraftRef.current = baseDraft;
  draftRef.current = draft;
  dirtyKeysRef.current = dirtyKeys;
  busyRef.current = busy;
  updateBusyRef.current = updateBusy;
  voiceModelsLoadedRef.current = voiceModelsOverview !== null;
  voiceDownloadActiveRef.current = isVoiceModelDownloadActive(voiceModelsOverview?.download);
  voiceModelActionBusyRef.current = voiceModelActionBusy;
  recordingHotkeyRef.current = recordingHotkey;

  const stopHotkeyRecording = (opts?: { clearHint?: boolean }) => {
    const wasRecording = recordingHotkeyRef.current;
    recordingHotkeyRef.current = false;
    pendingModifierKeyRef.current = null;
    setRecordingHotkey(false);
    setRecordingPreview("");
    if (opts?.clearHint) {
      setCaptureHint(null);
    }
    recorderBtnRef.current?.blur();
    if (wasRecording) {
      void window.myskyDesktop?.setHotkeyCapture?.(false).catch(() => {});
    }
  };

  const startHotkeyRecording = () => {
    if (busyRef.current) return;
    pendingModifierKeyRef.current = null;
    setCaptureHint(null);
    setRecordingPreview("");
    recordingHotkeyRef.current = true;
    setRecordingHotkey(true);
    void window.myskyDesktop?.setHotkeyCapture?.(true).catch(() => {});
  };

  const dirty = dirtyKeys.size > 0;

  useEffect(() => {
    window.myskyDesktop?.setSettingsDirty?.(dirty);
  }, [dirty]);

  useEffect(() => {
    let alive = true;
    void window.myskyDesktop
      ?.getVoiceHotkeyState?.()
      .then((st) => {
        if (alive && st && typeof st === "object") {
          setHotkeyState(st);
        }
      })
      .catch(() => {});
    const offHotkeyState = window.myskyDesktop?.onVoiceHotkeyState?.((st) => {
      if (alive && st && typeof st === "object") {
        setHotkeyState(st);
      }
    });
    return () => {
      alive = false;
      offHotkeyState?.();
      window.myskyDesktop?.setSettingsDirty?.(false);
      if (recordingHotkeyRef.current) {
        recordingHotkeyRef.current = false;
        void window.myskyDesktop?.setHotkeyCapture?.(false).catch(() => {});
      }
    };
  }, []);

  useEffect(() => {
    if (!recordingHotkey) return;
    const onKeyDown = (ev: KeyboardEvent) => {
      ev.preventDefault();
      ev.stopPropagation();
      if (ev.repeat) return;
      const result = classifyRecorderKeyDown(ev, platform);
      if (result.kind === "cancel") {
        stopHotkeyRecording({ clearHint: true });
        return;
      }
      if (result.kind === "modifier_pending") {
        if (pendingModifierKeyRef.current && pendingModifierKeyRef.current !== result.key) {
          pendingModifierKeyRef.current = null;
          setRecordingPreview("");
          setCaptureHint({ tone: "warn", text: "只需按单个按键，不用组合键" });
          return;
        }
        pendingModifierKeyRef.current = result.key;
        setRecordingPreview(result.label);
        setCaptureHint(null);
        return;
      }
      if (result.kind === "combo_rejected") {
        pendingModifierKeyRef.current = null;
        setRecordingPreview("");
        setCaptureHint({ tone: "warn", text: result.message });
        return;
      }
      if (result.kind === "unsupported") {
        pendingModifierKeyRef.current = null;
        setRecordingPreview("");
        setCaptureHint({ tone: "error", text: result.message });
        return;
      }
      update({ voice_hotkey: result.key, voice_hotkey_enabled: true });
      stopHotkeyRecording({ clearHint: true });
    };
    const onKeyUp = (ev: KeyboardEvent) => {
      if (!recordingHotkeyRef.current) return;
      ev.preventDefault();
      ev.stopPropagation();
      const result = classifyRecorderKeyUp(ev, pendingModifierKeyRef.current);
      if (result.kind === "key") {
        update({ voice_hotkey: result.key, voice_hotkey_enabled: true });
        stopHotkeyRecording({ clearHint: true });
      }
    };
    const onWindowBlur = () => {
      stopHotkeyRecording();
    };
    const onVisibilityChange = () => {
      if (document.visibilityState === "hidden") {
        stopHotkeyRecording();
      }
    };
    window.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("keyup", onKeyUp, true);
    window.addEventListener("blur", onWindowBlur);
    document.addEventListener("visibilitychange", onVisibilityChange);
    return () => {
      window.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("keyup", onKeyUp, true);
      window.removeEventListener("blur", onWindowBlur);
      document.removeEventListener("visibilitychange", onVisibilityChange);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recordingHotkey, platform]);

  const applyRemoteRebase = (remote: UiSettings) => {
    latestRevisionRef.current = remote.revision;
    const result = rebaseDraftOnRemote(
      draftRef.current,
      baseDraftRef.current,
      dirtyKeysRef.current,
      remote,
      platform,
    );
    savedRef.current = remote;
    baseDraftRef.current = result.nextBase;
    draftRef.current = result.nextDraft;
    dirtyKeysRef.current = result.nextDirty;
    setSaved(remote);
    setBaseDraft(result.nextBase);
    setDraft(result.nextDraft);
    setDirtyKeys(result.nextDirty);
    return result;
  };

  // Fetch `/api/health` capabilities independently (single-flight) so a slow or hanging health
  // probe never blocks rendering or syncing `/api/settings` and rapid focus events never pile up.
  const refreshAudioCapabilities = (parentSignal?: AbortSignal) => {
    healthCtrlRef.current?.abort();
    const healthCtrl = new AbortController();
    healthCtrlRef.current = healthCtrl;
    const timer = window.setTimeout(() => healthCtrl.abort(), 4500);
    const onParentAbort = () => healthCtrl.abort();
    parentSignal?.addEventListener("abort", onParentAbort, { once: true });
    void fetch(`${http}/api/health`, {
      cache: "no-store",
      signal: healthCtrl.signal,
      headers: buildUiAuthHeaders(uiToken),
    })
      .then(async (healthRes) => {
        if (!healthRes.ok || healthCtrl.signal.aborted || healthCtrlRef.current !== healthCtrl) {
          return;
        }
        const healthData = (await healthRes.json()) as {
          audio_capabilities?: AudioCapabilities;
        };
        if (
          !healthCtrl.signal.aborted &&
          healthCtrlRef.current === healthCtrl &&
          healthData?.audio_capabilities
        ) {
          setAudioCapabilities(healthData.audio_capabilities);
        }
      })
      .catch(() => {
        // Ignore slow/failed/malformed /api/health responses so Settings remains interactive.
      })
      .finally(() => {
        window.clearTimeout(timer);
        parentSignal?.removeEventListener("abort", onParentAbort);
        if (healthCtrlRef.current === healthCtrl) {
          healthCtrlRef.current = null;
        }
      });
  };

  // Fetch `/api/audio/models` (single-flight) for local model inventory + live download progress.
  const refreshVoiceModels = (parentSignal?: AbortSignal) => {
    if (unmountedRef.current) return;
    clearVoiceModelsPollTimer();
    voiceModelsCtrlRef.current?.abort();
    const ctrl = new AbortController();
    voiceModelsCtrlRef.current = ctrl;
    const timer = window.setTimeout(() => ctrl.abort(), 4500);
    const onParentAbort = () => ctrl.abort();
    parentSignal?.addEventListener("abort", onParentAbort, { once: true });
    let applied = false;
    void fetch(`${http}/api/audio/models`, {
      cache: "no-store",
      signal: ctrl.signal,
      headers: buildUiAuthHeaders(uiToken),
    })
      .then(async (res) => {
        if (!res.ok || unmountedRef.current || ctrl.signal.aborted || voiceModelsCtrlRef.current !== ctrl) {
          return;
        }
        const data = (await res.json()) as VoiceModelsOverview;
        if (
          !unmountedRef.current &&
          !ctrl.signal.aborted &&
          voiceModelsCtrlRef.current === ctrl &&
          data &&
          Array.isArray(data.models) &&
          data.download
        ) {
          applied = true;
          const wasActive = prevVoiceDownloadActiveRef.current;
          const nowActive = isVoiceModelDownloadActive(data.download);
          prevVoiceDownloadActiveRef.current = nowActive;
          setVoiceModelsOverview(data);
          if (data.audio_capabilities) {
            setAudioCapabilities(data.audio_capabilities);
          }
          if (wasActive && !nowActive && data.download.state === "completed") {
            setDeleteConfirmModel(null);
            setVoiceModelFeedback(null);
          }
        }
      })
      .catch(() => {
        // Ignore transient /api/audio/models errors; polling or next focus will recover.
      })
      .finally(() => {
        window.clearTimeout(timer);
        parentSignal?.removeEventListener("abort", onParentAbort);
        if (voiceModelsCtrlRef.current === ctrl) {
          voiceModelsCtrlRef.current = null;
          if (!unmountedRef.current && !applied && !parentSignal?.aborted) {
            setVoiceModelPollTick((t) => t + 1);
          }
        }
      });
  };

  // Fetch `/api/update/status` independently (single-flight) so slow update metadata never
  // blocks `/api/settings`, and passive focus refreshes never overwrite active check/apply actions.
  const refreshUpdateStatus = (parentSignal?: AbortSignal) => {
    if (updateBusyRef.current !== null || unmountedRef.current) return;
    clearUpdatePollTimer();
    updateCtrlRef.current?.abort();
    const updateCtrl = new AbortController();
    updateCtrlRef.current = updateCtrl;
    const reqGen = ++updateGenRef.current;
    const timer = window.setTimeout(() => updateCtrl.abort(), 4500);
    const onParentAbort = () => updateCtrl.abort();
    parentSignal?.addEventListener("abort", onParentAbort, { once: true });
    let snapshotApplied = false;
    void fetch(`${http}/api/update/status`, {
      cache: "no-store",
      signal: updateCtrl.signal,
      headers: buildUiAuthHeaders(uiToken),
    })
      .then(async (res) => {
        if (
          !res.ok ||
          unmountedRef.current ||
          updateCtrl.signal.aborted ||
          updateCtrlRef.current !== updateCtrl ||
          reqGen !== updateGenRef.current ||
          updateBusyRef.current !== null
        ) {
          return;
        }
        const snapshot = (await res.json()) as UpdateStatusSnapshot;
        if (
          !unmountedRef.current &&
          !updateCtrl.signal.aborted &&
          updateCtrlRef.current === updateCtrl &&
          reqGen === updateGenRef.current &&
          snapshot &&
          typeof snapshot.state === "string"
        ) {
          snapshotApplied = true;
          setUpdateStatus(snapshot);
        }
      })
      .catch(() => {
        // Ignore slow/failed/malformed /api/update/status responses so Settings stays responsive.
      })
      .finally(() => {
        window.clearTimeout(timer);
        parentSignal?.removeEventListener("abort", onParentAbort);
        if (updateCtrlRef.current === updateCtrl) {
          updateCtrlRef.current = null;
          if (!unmountedRef.current && (!updateCtrl.signal.aborted || !parentSignal?.aborted)) {
            setUpdateStatusLoaded(true);
            if (!snapshotApplied && updateBusyRef.current === null && !parentSignal?.aborted) {
              setUpdatePollTick((t) => t + 1);
            }
          }
        }
      });
  };

  useEffect(() => {
    unmountedRef.current = false;
    if (updateBusyRef.current !== null) {
      updateBusyRef.current = null;
      setUpdateBusy(null);
    }
    const mountCtrl = new AbortController();
    refreshAudioCapabilities(mountCtrl.signal);
    refreshVoiceModels(mountCtrl.signal);
    refreshUpdateStatus(mountCtrl.signal);
    return () => {
      unmountedRef.current = true;
      updateGenRef.current += 1;
      clearUpdatePollTimer();
      cancelAutoRelaunch();
      clearVoiceModelsPollTimer();
      mountCtrl.abort();
      healthCtrlRef.current?.abort();
      healthCtrlRef.current = null;
      voiceModelsCtrlRef.current?.abort();
      voiceModelsCtrlRef.current = null;
      updateCtrlRef.current?.abort();
      updateCtrlRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [http, uiToken]);

  useEffect(() => {
    const onVisibility = () => {
      const visible = !document.hidden;
      setPageVisible(visible);
      if (!visible) {
        clearVoiceModelsPollTimer();
      } else if (!unmountedRef.current) {
        refreshVoiceModels();
      }
    };
    document.addEventListener("visibilitychange", onVisibility);
    return () => document.removeEventListener("visibilitychange", onVisibility);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [http, uiToken]);

  useEffect(() => {
    clearVoiceModelsPollTimer();
    if (!pageVisible) {
      return;
    }
    const dlActive = isVoiceModelDownloadActive(voiceModelsOverview?.download);
    if (!dlActive && voiceModelsOverview !== null) {
      return;
    }
    const delayMs = dlActive ? 400 : 1500;
    voiceModelsPollTimerRef.current = window.setTimeout(() => {
      voiceModelsPollTimerRef.current = null;
      refreshVoiceModels();
    }, delayMs);
    return () => clearVoiceModelsPollTimer();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [voiceModelsOverview, voiceModelPollTick, pageVisible, http, uiToken]);

  useEffect(() => {
    clearUpdatePollTimer();
    if (
      updateBusy !== null ||
      (updateStatus?.state !== "checking" && updateStatus?.state !== "updating")
    ) {
      return;
    }
    updatePollTimerRef.current = window.setTimeout(() => {
      updatePollTimerRef.current = null;
      refreshUpdateStatus();
    }, 1500);
    return () => clearUpdatePollTimer();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [updateBusy, updateStatus, updatePollTick, http, uiToken]);

  // Keep a hidden Settings window fresh whenever reopened or focused, rebasing safely.
  useEffect(() => {
    const CONFIRM_RETRY_DELAYS_MS = [350, 700, 1200, 2000];
    const clearConfirmRetry = () => {
      if (confirmRetryTimerRef.current !== null) {
        window.clearTimeout(confirmRetryTimerRef.current);
        confirmRetryTimerRef.current = null;
      }
    };
    const clearResetConfirmState = () => {
      clearConfirmRetry();
      pendingResetConfirmRef.current = false;
      confirmRetryAttemptRef.current = 0;
      setConfirmRetryExhausted(false);
    };
    const scheduleConfirmRetry = () => {
      clearConfirmRetry();
      pendingResetConfirmRef.current = true;
      const attempt = confirmRetryAttemptRef.current;
      if (attempt >= CONFIRM_RETRY_DELAYS_MS.length) {
        setConfirmRetryExhausted(true);
        setNotice({
          ok: false,
          text: "无法确认本地保护配置（连接中断），当前开关状态可能已过时，请点击重新确认。",
        });
        return;
      }
      confirmRetryAttemptRef.current = attempt + 1;
      setConfirmRetryExhausted(false);
      setNotice({
        ok: false,
        text: "检测到本地配置可能已重置，正在重新确认最新保护状态…",
      });
      const delayMs = CONFIRM_RETRY_DELAYS_MS[attempt];
      confirmRetryTimerRef.current = window.setTimeout(() => {
        confirmRetryTimerRef.current = null;
        void syncFromDaemon();
      }, delayMs);
    };
    const isSaving = () => busyRef.current === "save";
    const syncFromDaemon = async () => {
      if (isSaving()) return;
      if (inFlightGetGenRef.current !== 0 && inFlightGetGenRef.current === fetchGenRef.current) {
        return;
      }
      clearConfirmRetry();
      const reqGen = ++fetchGenRef.current;
      inFlightGetGenRef.current = reqGen;
      refreshAudioCapabilities();
      refreshVoiceModels();
      refreshUpdateStatus();
      void window.myskyDesktop
        ?.getVoiceHotkeyState?.()
        .then((st) => {
          if (!unmountedRef.current && st && typeof st === "object") {
            setHotkeyState(st);
          }
        })
        .catch(() => {});
      try {
        const res = await fetch(`${http}/api/settings`, {
          cache: "no-store",
          headers: buildUiAuthHeaders(uiToken),
        });
        if (!res.ok) {
          if (pendingResetConfirmRef.current && reqGen === fetchGenRef.current && !isSaving()) {
            scheduleConfirmRetry();
          }
          return;
        }
        let fresh = (await res.json()) as UiSettings;
        if (isSaving()) return;
        if (reqGen !== fetchGenRef.current) return;
        if (!shouldApplyRemoteSnapshot(fresh.revision, latestRevisionRef.current)) {
          // A lower revision on the newest generation may indicate an external settings reset
          // (e.g. settings file deleted on disk -> revision 1). Confirm with one fresh no-store GET
          // so genuine resets recover immediately while stale responses can never revert newer saves.
          let confirmed: UiSettings | null = null;
          try {
            const confirmRes = await fetch(`${http}/api/settings`, {
              cache: "no-store",
              headers: buildUiAuthHeaders(uiToken),
            });
            if (confirmRes.ok) {
              confirmed = (await confirmRes.json()) as UiSettings;
            }
          } catch {
            confirmed = null;
          }
          if (isSaving()) return;
          if (reqGen !== fetchGenRef.current) return;
          if (confirmed === null) {
            scheduleConfirmRetry();
            return;
          }
          if (
            !shouldApplyRemoteSnapshot(confirmed.revision, latestRevisionRef.current) &&
            confirmed.revision !== fresh.revision
          ) {
            clearResetConfirmState();
            return;
          }
          fresh = confirmed;
        }
        const wasPendingReset = pendingResetConfirmRef.current;
        clearResetConfirmState();
        latestRevisionRef.current = fresh.revision;
        if (JSON.stringify(fresh) === JSON.stringify(savedRef.current)) {
          if (wasPendingReset) setNotice(null);
          return;
        }

        const { nextDirty, safetyConflict, originTokenDropped, otherConflict } =
          applyRemoteRebase(fresh);
        if (originTokenDropped) {
          setNotice({
            ok: false,
            text: "其他窗口已修改网关地址，已清空未保存的鉴权令牌，请核对新地址后重新输入。",
          });
        } else if (safetyConflict) {
          setNotice({
            ok: false,
            text: "其他窗口已更新安全保护项，已同步最新安全状态，请核对后再保存。",
          });
        } else if (otherConflict) {
          setNotice({
            ok: false,
            text: "其他窗口修改了部分配置项，已保留你的草稿，请核对后再保存。",
          });
        } else if (nextDirty.size === 0) {
          setNotice(null);
        }
      } catch {
        if (pendingResetConfirmRef.current && reqGen === fetchGenRef.current && !isSaving()) {
          scheduleConfirmRetry();
        }
      } finally {
        if (inFlightGetGenRef.current === reqGen) {
          inFlightGetGenRef.current = 0;
        }
      }
    };
    syncFromDaemonRef.current = syncFromDaemon;
    const onFocus = () => {
      if (pendingResetConfirmRef.current) {
        confirmRetryAttemptRef.current = 0;
      }
      void syncFromDaemon();
    };
    window.addEventListener("focus", onFocus);
    const offRefresh = window.myskyDesktop?.onSettingsRefresh?.(() => {
      if (pendingResetConfirmRef.current) {
        confirmRetryAttemptRef.current = 0;
      }
      void syncFromDaemon();
    });
    return () => {
      fetchGenRef.current += 1;
      syncFromDaemonRef.current = null;
      clearConfirmRetry();
      window.removeEventListener("focus", onFocus);
      offRefresh?.();
    };
  }, [http, uiToken]);

  const update = (fields: Partial<SettingsDraft>) => {
    if ("gateway_url" in fields || "gateway_auth_token" in fields || "clear_auth_token" in fields) {
      setProbeMsg(null);
    }
    setNotice(null);
    const merged: Partial<SettingsDraft> = { ...fields };
    if ("gateway_url" in fields) {
      const prevOrigin = normalizeGatewayOrigin(draftRef.current.gateway_url);
      const nextOrigin = normalizeGatewayOrigin(fields.gateway_url ?? "");
      if (prevOrigin !== nextOrigin) {
        // Clear any unsaved token draft or pending clear flag whenever gateway origin changes.
        merged.gateway_auth_token = "";
        merged.clear_auth_token = false;
      }
    }
    const nextDraft = { ...draftRef.current, ...merged };
    const nextDirty = new Set(dirtyKeysRef.current);
    for (const k of Object.keys(merged) as DraftKey[]) {
      if (nextDraft[k] === baseDraftRef.current[k]) {
        nextDirty.delete(k);
      } else {
        nextDirty.add(k);
      }
    }
    draftRef.current = nextDraft;
    dirtyKeysRef.current = nextDirty;
    setDraft(nextDraft);
    setDirtyKeys(nextDirty);
  };

  const reset = (next: UiSettings) => {
    stopHotkeyRecording({ clearHint: true });
    latestRevisionRef.current = next.revision;
    const freshDraft = toDraft(next, platform);
    const emptyDirty = new Set<DraftKey>();
    savedRef.current = next;
    baseDraftRef.current = freshDraft;
    draftRef.current = freshDraft;
    dirtyKeysRef.current = emptyDirty;
    setSaved(next);
    setBaseDraft(freshDraft);
    setDraft(freshDraft);
    setDirtyKeys(emptyDirty);
    setNotice(null);
    setProbeMsg(null);
  };

  const probe = async () => {
    if (busyRef.current) return;
    if (!draftRef.current.gateway_url.trim()) {
      setProbeMsg({ ok: false, text: "请先填写网关地址。" });
      return;
    }
    busyRef.current = "probe";
    setBusy("probe");
    setProbeMsg(null);
    try {
      const explicitToken = draftRef.current.clear_auth_token
        ? ""
        : draftRef.current.gateway_auth_token.trim() || undefined;
      const res = await fetch(`${http}/api/gateway/probe`, {
        method: "POST",
        headers: buildUiAuthHeaders(uiToken, { "Content-Type": "application/json" }),
        body: JSON.stringify({
          gateway_url: draftRef.current.gateway_url.trim(),
          gateway_auth_token: explicitToken,
        }),
      });
      const result = (await res.json()) as GatewayProbeResult & { detail?: string };
      if (!res.ok || !result.ok) {
        const rawErr = result.error || result.detail || `HTTP ${res.status}`;
        throw new Error(humanizeProbeError(rawErr));
      }
      setProbeMsg({
        ok: true,
        text: `连接正常 · ${result.latency_ms ?? 0} ms${result.model ? ` · ${result.model}` : ""}`,
      });
    } catch (err) {
      setProbeMsg({
        ok: false,
        text: humanizeProbeError(err instanceof Error ? err.message : "连接失败。"),
      });
    } finally {
      if (busyRef.current === "probe") {
        busyRef.current = null;
        setBusy(null);
      }
    }
  };

  const save = async () => {
    if (busyRef.current || dirtyKeysRef.current.size === 0) return;
    stopHotkeyRecording({ clearHint: true });
    if (confirmRetryTimerRef.current !== null) {
      window.clearTimeout(confirmRetryTimerRef.current);
      confirmRetryTimerRef.current = null;
    }
    pendingResetConfirmRef.current = false;
    confirmRetryAttemptRef.current = 0;
    setConfirmRetryExhausted(false);
    fetchGenRef.current += 1;
    busyRef.current = "save";
    setBusy("save");
    setNotice(null);
    try {
      const patch = buildSparsePatch(draftRef.current, savedRef.current, dirtyKeysRef.current);
      const res = await fetch(`${http}/api/settings`, {
        method: "PUT",
        headers: buildUiAuthHeaders(uiToken, { "Content-Type": "application/json" }),
        body: JSON.stringify(patch),
      });
      const data = await res.json();
      if (res.status === 409) {
        if (data?.current) {
          const remote = data.current as UiSettings;
          const { safetyConflict, originTokenDropped, otherConflict } =
            applyRemoteRebase(remote);
          if (originTokenDropped || data?.code === "gateway_origin_mismatch") {
            throw new Error(
              "其他窗口修改了网关地址，已清空未保存的鉴权令牌，请核对新地址后重新输入。",
            );
          }
          if (safetyConflict) {
            throw new Error("其他窗口修改了安全项，已同步最新安全状态，请核对后再保存。");
          }
          if (otherConflict) {
            throw new Error("其他窗口同时修改了你正在编辑的配置项，请核对后再保存。");
          }
          throw new Error(
            "其他配置已更新，已保留你的未冲突修改并同步最新版本，请再次点击保存。",
          );
        }
        throw new Error("配置已被其他操作更新，请重试。");
      }
      if (!res.ok) throw new Error(data?.detail || "保存失败。");
      const savedData = data as UiSettings;
      reset(savedData);
      const fallbackDefault = getDefaultVoiceHotkey(platform);
      let nextHk: VoiceHotkeyState | null = null;
      if (window.myskyDesktop?.syncVoiceHotkey) {
        try {
          nextHk = await window.myskyDesktop.syncVoiceHotkey({
            enabled: savedData.voice_hotkey_enabled !== false,
            accelerator:
              typeof savedData.voice_hotkey === "string" ? savedData.voice_hotkey : fallbackDefault,
          });
          if (nextHk && typeof nextHk === "object") {
            setHotkeyState(nextHk);
          }
        } catch {
          nextHk = null;
        }
      }
      if (nextHk && !nextHk.ok && nextHk.enabled) {
        setNotice({
          ok: false,
          text: nextHk.error
            ? `已保存，但${nextHk.error}`
            : "已保存，但语音按键未生效，请更换按键。",
        });
      } else {
        setNotice({ ok: true, text: "已保存并生效" });
      }
      refreshAudioCapabilities();
      refreshVoiceModels();
      refreshUpdateStatus();
    } catch (err) {
      setNotice({ ok: false, text: err instanceof Error ? err.message : "无法连接本地服务。" });
    } finally {
      busyRef.current = null;
      setBusy(null);
    }
  };

  const startVoiceModelDownload = async () => {
    if (busyRef.current || voiceModelActionBusyRef.current) return;
    if (isVoiceModelDownloadActive(voiceModelsOverview?.download)) return;
    const targetModel = draftRef.current.local_asr_model;
    const selectedInfo = voiceModelsOverview?.models.find((m) => m.id === targetModel) ?? null;
    const source: VoiceModelDownloadSource =
      !selectedInfo?.installed && selectedInfo?.supports_source_select
        ? voiceModelSource
        : "huggingface";
    voiceModelActionBusyRef.current = "download";
    setVoiceModelActionBusy("download");
    setDeleteConfirmModel(null);
    setVoiceModelFeedback(null);
    try {
      const res = await fetch(`${http}/api/audio/models/download`, {
        method: "POST",
        headers: buildUiAuthHeaders(uiToken, { "Content-Type": "application/json" }),
        body: JSON.stringify({ asr_model: targetModel, source }),
      });
      const data = (await res.json().catch(() => null)) as {
        ok?: boolean;
        detail?: string;
        download?: VoiceModelDownloadSnapshot;
      } | null;
      if (!res.ok) {
        setVoiceModelFeedback({
          ok: false,
          text: data?.detail || `启动模型下载失败（HTTP ${res.status}）。`,
        });
        if (res.status === 409) {
          refreshVoiceModels();
        }
        return;
      }
      if (data?.download) {
        prevVoiceDownloadActiveRef.current = isVoiceModelDownloadActive(data.download);
        setVoiceModelsOverview((prev) =>
          prev
            ? { ...prev, download: data.download as VoiceModelDownloadSnapshot }
            : prev,
        );
      }
      refreshVoiceModels();
    } catch (err) {
      setVoiceModelFeedback({
        ok: false,
        text: err instanceof Error ? err.message : "无法连接本地服务，启动下载失败。",
      });
    } finally {
      if (voiceModelActionBusyRef.current === "download") {
        voiceModelActionBusyRef.current = null;
        setVoiceModelActionBusy(null);
      }
    }
  };

  const cancelVoiceModelDownload = async () => {
    if (voiceModelActionBusyRef.current === "cancel") return;
    voiceModelActionBusyRef.current = "cancel";
    setVoiceModelActionBusy("cancel");
    setVoiceModelFeedback(null);
    try {
      const res = await fetch(`${http}/api/audio/models/cancel`, {
        method: "POST",
        headers: buildUiAuthHeaders(uiToken),
      });
      const data = (await res.json().catch(() => null)) as {
        ok?: boolean;
        detail?: string;
        download?: VoiceModelDownloadSnapshot;
      } | null;
      if (!res.ok) {
        setVoiceModelFeedback({
          ok: false,
          text: data?.detail || `取消下载失败（HTTP ${res.status}）。`,
        });
        return;
      }
      if (data?.download) {
        prevVoiceDownloadActiveRef.current = isVoiceModelDownloadActive(data.download);
        setVoiceModelsOverview((prev) =>
          prev
            ? { ...prev, download: data.download as VoiceModelDownloadSnapshot }
            : prev,
        );
      }
      refreshVoiceModels();
    } catch (err) {
      setVoiceModelFeedback({
        ok: false,
        text: err instanceof Error ? err.message : "无法连接本地服务，取消下载失败。",
      });
    } finally {
      if (voiceModelActionBusyRef.current === "cancel") {
        voiceModelActionBusyRef.current = null;
        setVoiceModelActionBusy(null);
      }
    }
  };

  const deleteVoiceModel = async (targetModel: LocalAsrModel) => {
    if (busyRef.current || voiceModelActionBusyRef.current) return;
    clearVoiceModelsPollTimer();
    voiceModelsCtrlRef.current?.abort();
    voiceModelsCtrlRef.current = null;
    voiceModelActionBusyRef.current = "delete";
    setVoiceModelActionBusy("delete");
    setVoiceModelFeedback(null);
    try {
      const res = await fetch(`${http}/api/audio/models/${encodeURIComponent(targetModel)}`, {
        method: "DELETE",
        headers: buildUiAuthHeaders(uiToken),
      });
      const data = (await res.json().catch(() => null)) as
        | (VoiceModelsOverview & {
            detail?: string;
            deleted?: boolean;
            freed_bytes?: number;
          })
        | null;
      if (!res.ok) {
        setDeleteConfirmModel(null);
        setVoiceModelFeedback({
          ok: false,
          text: data?.detail || `删除本地模型失败（HTTP ${res.status}）。`,
        });
        return;
      }
      setDeleteConfirmModel(nextDeleteConfirmState(deleteConfirmModel, { type: "done" }));
      if (data && Array.isArray(data.models) && data.download) {
        prevVoiceDownloadActiveRef.current = isVoiceModelDownloadActive(data.download);
        setVoiceModelsOverview(data);
        if (data.audio_capabilities) {
          setAudioCapabilities(data.audio_capabilities);
        }
      } else {
        refreshVoiceModels();
        refreshAudioCapabilities();
      }
      const freed = typeof data?.freed_bytes === "number" ? data.freed_bytes : 0;
      setVoiceModelFeedback({
        ok: true,
        text:
          freed > 0
            ? `已删除本地模型，释放 ${formatBytes(freed)} 空间。`
            : "已清理本地模型文件。",
      });
    } catch (err) {
      setDeleteConfirmModel(null);
      setVoiceModelFeedback({
        ok: false,
        text: err instanceof Error ? err.message : "无法连接本地服务，删除失败。",
      });
    } finally {
      if (voiceModelActionBusyRef.current === "delete") {
        voiceModelActionBusyRef.current = null;
        setVoiceModelActionBusy(null);
      }
    }
  };

  const hasUnsavedUpdateConfig = () =>
    dirtyKeysRef.current.has("auto_update_enabled") ||
    dirtyKeysRef.current.has("auto_update_interval_hours") ||
    dirtyKeysRef.current.has("auto_update_channel");

  const checkUpdates = async () => {
    if (busyRef.current || updateBusyRef.current) return;
    if (hasUnsavedUpdateConfig()) {
      setUpdateFeedback({ ok: false, text: "更新检查设置尚未保存，请先保存后再检查更新。" });
      return;
    }
    clearUpdatePollTimer();
    cancelAutoRelaunch();
    updateCtrlRef.current?.abort();
    updateCtrlRef.current = null;
    const reqGen = ++updateGenRef.current;
    updateBusyRef.current = "check";
    setUpdateBusy("check");
    setUpdateFeedback(null);
    try {
      const res = await fetch(`${http}/api/update/check`, {
        method: "POST",
        headers: buildUiAuthHeaders(uiToken, { "Content-Type": "application/json" }),
        body: JSON.stringify({ auto_apply: false }),
      });
      const data = (await res.json().catch(() => null)) as
        | (UpdateStatusSnapshot & { detail?: string; status?: UpdateStatusSnapshot })
        | null;
      if (unmountedRef.current || reqGen !== updateGenRef.current) return;
      const snapshot =
        data && typeof data.state === "string"
          ? data
          : data?.status && typeof data.status.state === "string"
            ? data.status
            : null;
      if (snapshot) {
        setUpdateStatus(snapshot);
        setUpdateStatusLoaded(true);
      }
      if (!res.ok) {
        setUpdateFeedback({
          ok: false,
          text:
            data?.detail ||
            data?.message ||
            data?.error ||
            `检查更新失败（HTTP ${res.status}）。`,
        });
        return;
      }
      if (snapshot?.state === "error") {
        setUpdateFeedback(null);
      } else if (snapshot?.restart_required || snapshot?.state === "restart_required") {
        setUpdateFeedback({ ok: true, text: "新版本已就绪，请点击立即重启生效。" });
      } else if (snapshot?.update_available || snapshot?.state === "update_available") {
        const latestVer = formatUpdateVersion(snapshot.latest_version || snapshot.latest_tag);
        setUpdateFeedback({ ok: true, text: `发现新版本 ${latestVer}。` });
      } else {
        setUpdateFeedback({ ok: true, text: snapshot?.message || "当前已是最新版本。" });
      }
    } catch (err) {
      if (!unmountedRef.current && reqGen === updateGenRef.current) {
        setUpdateFeedback({
          ok: false,
          text: err instanceof Error ? err.message : "无法连接本地服务，检查更新失败。",
        });
      }
    } finally {
      if (!unmountedRef.current && reqGen === updateGenRef.current && updateBusyRef.current === "check") {
        updateBusyRef.current = null;
        setUpdateBusy(null);
      }
    }
  };

  const applyUpdate = async () => {
    if (busyRef.current || updateBusyRef.current) return;
    if (voiceDownloadActiveRef.current || voiceModelActionBusyRef.current !== null) {
      setUpdateFeedback({
        ok: false,
        text: "语音模型正在下载或变更中，请等待完成或取消后再更新或重启。",
      });
      return;
    }
    if (hasUnsavedUpdateConfig()) {
      setUpdateFeedback({ ok: false, text: "更新检查设置尚未保存，请先保存后再立即更新。" });
      return;
    }
    clearUpdatePollTimer();
    cancelAutoRelaunch();
    updateCtrlRef.current?.abort();
    updateCtrlRef.current = null;
    const reqGen = ++updateGenRef.current;
    updateBusyRef.current = "apply";
    setUpdateBusy("apply");
    setUpdateFeedback(null);
    try {
      const res = await fetch(`${http}/api/update/apply`, {
        method: "POST",
        headers: buildUiAuthHeaders(uiToken),
      });
      const data = (await res.json().catch(() => null)) as
        | (UpdateStatusSnapshot & { detail?: string; status?: UpdateStatusSnapshot })
        | null;
      if (unmountedRef.current || reqGen !== updateGenRef.current) return;
      const snapshot =
        data && typeof data.state === "string"
          ? data
          : data?.status && typeof data.status.state === "string"
            ? data.status
            : null;
      if (snapshot) {
        setUpdateStatus(snapshot);
        setUpdateStatusLoaded(true);
      }
      if (res.status === 409) {
        setUpdateFeedback({
          ok: false,
          text: data?.detail || "当前有任务正在运行，请停止后再更新。",
        });
        return;
      }
      if (!res.ok) {
        setUpdateFeedback({
          ok: false,
          text: data?.detail || data?.message || data?.error || `更新失败（HTTP ${res.status}）。`,
        });
        return;
      }
      if (snapshot?.state === "error") {
        setUpdateFeedback(null);
      } else {
        const handle = completeApplyUpdateWithAutoRelaunch({
          trigger: "user_apply",
          snapshot,
          isActive: () => !unmountedRef.current && reqGen === updateGenRef.current,
          getDirtyCount: () => dirtyKeysRef.current.size,
          isVoiceDownloadActive: () =>
            voiceDownloadActiveRef.current || voiceModelActionBusyRef.current !== null,
          isVoiceDownloadStatusKnown: () => voiceModelsLoadedRef.current,
          isSettingsBusy: () => busyRef.current !== null,
          getRelaunchApp: () => window.myskyDesktop?.relaunchApp,
          setBusyRelaunching: () => {
            updateBusyRef.current = "relaunch";
            setUpdateBusy("relaunch");
          },
          clearBusyRelaunching: () => {
            if (updateBusyRef.current === "relaunch") {
              updateBusyRef.current = null;
              setUpdateBusy(null);
            }
          },
          setFeedback: (feedback) => setUpdateFeedback(feedback),
          setTimer: (fn, ms) => window.setTimeout(fn, ms),
          clearTimer: (timer) => window.clearTimeout(timer as number),
        });
        if (handle) {
          autoRelaunchHandleRef.current = handle;
          void handle.done.then(() => {
            if (autoRelaunchHandleRef.current === handle) {
              autoRelaunchHandleRef.current = null;
            }
          });
        }
      }
    } catch (err) {
      if (!unmountedRef.current && reqGen === updateGenRef.current) {
        setUpdateFeedback({
          ok: false,
          text: err instanceof Error ? err.message : "无法连接本地服务，更新失败。",
        });
      }
    } finally {
      if (!unmountedRef.current && reqGen === updateGenRef.current && updateBusyRef.current === "apply") {
        updateBusyRef.current = null;
        setUpdateBusy(null);
      }
    }
  };

  const relaunchForUpdate = async () => {
    if (busyRef.current || updateBusyRef.current) return;
    if (voiceDownloadActiveRef.current || voiceModelActionBusyRef.current !== null) {
      setUpdateFeedback({
        ok: false,
        text: "语音模型正在下载或变更中，请等待完成或取消后再重启。",
      });
      return;
    }
    if (dirtyKeysRef.current.size > 0) {
      setUpdateFeedback({
        ok: false,
        text: "当前有未保存的设置更改，请先保存或还原后再重启生效。",
      });
      return;
    }
    const relaunch = window.myskyDesktop?.relaunchApp;
    if (!relaunch) {
      setUpdateFeedback({
        ok: false,
        text: "当前运行在浏览器模式，请手动重启 MySky 应用以生效。",
      });
      return;
    }
    clearUpdatePollTimer();
    cancelAutoRelaunch();
    const reqGen = ++updateGenRef.current;
    updateBusyRef.current = "relaunch";
    setUpdateBusy("relaunch");
    setUpdateFeedback({ ok: true, text: "正在重启 MySky…" });
    try {
      const ok = await relaunch({ mode: "manual" });
      if (unmountedRef.current || reqGen !== updateGenRef.current) return;
      if (!ok) {
        setUpdateFeedback({
          ok: false,
          text: "当前可能有任务或语音模型下载正在执行，或重启未完成，请先停止后再手动重启 MySky。",
        });
        updateBusyRef.current = null;
        setUpdateBusy(null);
      }
    } catch {
      if (unmountedRef.current || reqGen !== updateGenRef.current) return;
      setUpdateFeedback({ ok: false, text: "重启失败，请手动重启 MySky。" });
      updateBusyRef.current = null;
      setUpdateBusy(null);
    }
  };

  const openReleaseNotesUrl = async (url: string) => {
    if (!isSafeExternalHttpsUrl(url)) return;
    const openExternal = window.myskyDesktop?.openExternalUrl;
    if (!openExternal) {
      setUpdateFeedback({ ok: false, text: "当前环境不支持直接打开外部链接。" });
      return;
    }
    const ok = await openExternal(url).catch(() => false);
    if (!ok) {
      setUpdateFeedback({ ok: false, text: "无法打开更新日志链接，请稍后重试。" });
    }
  };

  const isContinuous = draft.work_mode === "continuous";
  const voiceEnabled = draft.voice_channel !== "off";
  const defaultHotkey = getDefaultVoiceHotkey(platform);
  const hotkeyDirty = dirtyKeys.has("voice_hotkey_enabled") || dirtyKeys.has("voice_hotkey");
  const hotkeyDisplay = formatVoiceHotkeyDisplay(draft.voice_hotkey, platform);
  const hotkeyRegisterFailed = Boolean(
    !hotkeyDirty && hotkeyState && !hotkeyState.ok && hotkeyState.enabled,
  );
  const hotkeySwitchBadge: { text: string; tone: "ok" | "info" | "error" } | null = hotkeyDirty
    ? { text: "未保存", tone: "info" }
    : hotkeyRegisterFailed
      ? { text: "未生效", tone: "error" }
      : draft.voice_hotkey_enabled && hotkeyState?.active
        ? { text: "已生效", tone: "ok" }
        : null;
  const audioStatus = describeLocalAudioCapabilities(
    audioCapabilities,
    draft.voice_denoise_mode,
    draft.local_asr_model,
  );
  const selectedVoiceModelInfo =
    voiceModelsOverview?.models.find((m) => m.id === draft.local_asr_model) ?? null;
  const voiceModelCard = describeVoiceModelCardState(selectedVoiceModelInfo, voiceModelsOverview);
  const activeVoiceDownload = voiceModelsOverview?.download ?? null;
  const voiceDownloadActive = isVoiceModelDownloadActive(activeVoiceDownload);
  const voiceProgress = describeVoiceModelProgress(activeVoiceDownload, draft.local_asr_model);
  const downloadingOtherModel = Boolean(
    voiceDownloadActive &&
      activeVoiceDownload?.asr_model &&
      activeVoiceDownload.asr_model !== draft.local_asr_model,
  );
  const showInlineDeleteConfirm = deleteConfirmModel === draft.local_asr_model;
  const updateDesc = updateStatus
    ? describeUpdateState(updateStatus)
    : updateStatusLoaded
      ? { badgeText: "待检查", badgeTone: "info" as const, summary: "尚未获取版本状态" }
      : describeUpdateState(null);
  const restartRequired = isUpdateRestartRequired(updateStatus);
  const updateAvailable = Boolean(
    updateStatus &&
      !restartRequired &&
      (updateStatus.update_available || updateStatus.state === "update_available"),
  );
  const currentVersionLabel = updateStatus
    ? formatUpdateVersion(updateStatus.current_version)
    : updateStatusLoaded
      ? "未知版本"
      : "读取中";
  const currentCommitShort = formatShortCommit(updateStatus?.current_commit);
  const currentReleasedText = updateStatus
    ? formatUpdateTimestamp(updateStatus.current_released_at)
    : updateStatusLoaded
      ? "未知"
      : "读取中";
  const latestVersionLabel = formatUpdateVersion(
    updateStatus?.latest_version || updateStatus?.latest_tag,
  );
  const latestReleasedText = formatUpdateTimestamp(updateStatus?.latest_released_at);
  const latestCommitShort = formatShortCommit(updateStatus?.latest_commit);
  const safeReleaseUrl =
    updateStatus?.release_url && isSafeExternalHttpsUrl(updateStatus.release_url)
      ? updateStatus.release_url
      : null;
  const showNextCheckTime = Boolean(
    (updateStatus ? updateStatus.auto_update_enabled : draft.auto_update_enabled) &&
      (updateStatus ? updateStatus.auto_update_interval_hours : draft.auto_update_interval_hours) >
        0,
  );
  const updateConfigDirty =
    dirtyKeys.has("auto_update_enabled") ||
    dirtyKeys.has("auto_update_interval_hours") ||
    dirtyKeys.has("auto_update_channel");
  const activeSavedChannelLabel =
    saved.auto_update_channel === "main" ? "主干最新提交" : "正式发版";
  const canClickApplyUpdate = Boolean(
    updateAvailable &&
      !busy &&
      !updateBusy &&
      !updateConfigDirty &&
      !voiceDownloadActive &&
      voiceModelActionBusy === null &&
      updateStatus?.state !== "updating" &&
      !updateStatus?.dirty_working_tree &&
      updateStatus?.can_auto_apply,
  );
  const updateErrorDetail =
    updateStatus?.state === "error"
      ? updateStatus.message || updateStatus.error || "检查或更新失败，请稍后重试。"
      : "";
  const isConfigured = Boolean(saved.gateway_url);
  const draftMatchesSavedOrigin =
    Boolean(draft.gateway_url.trim()) &&
    normalizeGatewayOrigin(draft.gateway_url) === normalizeGatewayOrigin(saved.gateway_url);
  const showSavedTokenBadge =
    saved.has_auth_token && draftMatchesSavedOrigin && !draft.clear_auth_token;

  return (
    <>
      <main className="content">
        <fieldset disabled={Boolean(busy)}>
          {/* 1. Voice Interaction Mode */}
          <section className="pref-group">
            <div className="pref-group-head">
              <h2>交互模式</h2>
              <span className={`conn-pill ${isConfigured ? "ok" : "warn"}`}>
                <i />
                {isConfigured ? "服务已配置" : "未配置服务"}
              </span>
            </div>
            <div className="mode-cards" role="radiogroup" aria-label="交互模式">
              <button
                type="button"
                className={`mode-card ${isContinuous ? "active" : ""}`}
                aria-pressed={isContinuous}
                onClick={() => update({ work_mode: "continuous" })}
              >
                <span className="mode-name">连续语音模式</span>
                <span className="mode-desc">默认 · 执行与急停后保持麦克风待命，随时语音打断</span>
              </button>
              <button
                type="button"
                className={`mode-card ${!isContinuous ? "active" : ""}`}
                aria-pressed={!isContinuous}
                onClick={() => update({ work_mode: "step" })}
              >
                <span className="mode-name">单次收音模式</span>
                <span className="mode-desc">单轮发令并按需开麦，停止后自动关闭麦克风</span>
              </button>
            </div>
          </section>

          {/* 2. Voice & Feedback */}
          <section className="pref-group">
            <h2>语音与反馈</h2>
            <div className="pref-list">
              <div className="pref-row">
                <span className="pref-copy">
                  <span className="pref-title">语音识别方式</span>
                  <span className="pref-desc">
                    本机离线中英双语语音识别，默认使用 Qwen3-ASR-0.6B（Apple Silicon 走 MLX 8bit，Windows / Linux 走 sherpa-onnx INT8），保留小红书 FireRedASR2-CTC 作为按需下载备选且不占远端显卡
                  </span>
                </span>
                <select
                  className="pref-select"
                  aria-label="语音识别方式"
                  value={draft.voice_channel}
                  onChange={(e) => {
                    const nextChannel = e.target.value as VoiceChannel;
                    if (nextChannel === "off") {
                      stopHotkeyRecording({ clearHint: true });
                      setDeleteConfirmModel(null);
                    }
                    update({ voice_channel: nextChannel });
                  }}
                >
                  <option value="local">本机离线识别（默认）</option>
                  <option value="off">关闭语音</option>
                </select>
              </div>
              {voiceEnabled && (
                <>
                  <div className="pref-row conditional">
                    <span className="pref-copy">
                      <span className="pref-title">本地语音模型</span>
                      <span className="pref-desc">
                        {describeLocalAsrModel(draft.local_asr_model)}
                      </span>
                    </span>
                    <select
                      className="pref-select"
                      aria-label="本地语音模型"
                      value={draft.local_asr_model}
                      onChange={(e) => {
                        const nextModel = normalizeLocalAsrModel(e.target.value as LocalAsrModel);
                        setDeleteConfirmModel((prev) =>
                          nextDeleteConfirmState(prev, { type: "model_changed", model: nextModel }),
                        );
                        setVoiceModelFeedback(null);
                        update({ local_asr_model: nextModel });
                      }}
                    >
                      <option value="qwen3_asr_06b">Qwen3-ASR-0.6B（默认 · 推荐）</option>
                      <option value="qwen3_asr_17b">Qwen3-ASR-1.7B（高精备选）</option>
                      <option value="firered_asr2">FireRedASR2-CTC（小红书 · CPU 备选）</option>
                    </select>
                  </div>
                  <div className="pref-row conditional voice-model-panel">
                    <div className="voice-model-head">
                      <div className="voice-model-status">
                        <span
                          className={`pref-badge${
                            voiceModelCard.statusTone === "ok" ? "" : ` ${voiceModelCard.statusTone}`
                          }`}
                        >
                          {voiceModelCard.statusLabel}
                        </span>
                        {downloadingOtherModel && activeVoiceDownload?.asr_model && (
                          <span className="voice-model-sub">
                            正在下载 {getVoiceModelDisplayName(activeVoiceDownload.asr_model)}…
                          </span>
                        )}
                      </div>
                      <div className="voice-model-actions">
                        {voiceModelCard.needsDownload && !voiceDownloadActive && (
                          <>
                            {!selectedVoiceModelInfo?.installed &&
                              selectedVoiceModelInfo?.supports_source_select && (
                                <select
                                  className="pref-select voice-source-select"
                                  aria-label="模型下载源"
                                  value={voiceModelSource}
                                  disabled={Boolean(voiceModelActionBusy)}
                                  onChange={(e) =>
                                    setVoiceModelSource(normalizeVoiceModelSource(e.target.value))
                                  }
                                >
                                  <option value="huggingface">HuggingFace</option>
                                  <option value="modelscope">ModelScope 国内镜像</option>
                                </select>
                              )}
                            <button
                              type="button"
                              className="btn primary voice-model-btn"
                              disabled={Boolean(voiceModelActionBusy)}
                              onClick={() => void startVoiceModelDownload()}
                            >
                              {voiceModelActionBusy === "download" && (
                                <span className="btn-spinner dark" aria-hidden="true" />
                              )}
                              <span>
                                {voiceModelActionBusy === "download"
                                  ? "准备中…"
                                  : voiceModelCard.downloadButtonLabel}
                              </span>
                            </button>
                          </>
                        )}
                        {voiceModelCard.canDelete && !voiceDownloadActive && (
                          <>
                            {showInlineDeleteConfirm ? (
                              <>
                                <button
                                  type="button"
                                  className="btn danger voice-model-btn"
                                  disabled={Boolean(voiceModelActionBusy)}
                                  onClick={() => void deleteVoiceModel(draft.local_asr_model)}
                                >
                                  {voiceModelActionBusy === "delete" && (
                                    <span className="btn-spinner" aria-hidden="true" />
                                  )}
                                  <span>
                                    {voiceModelActionBusy === "delete"
                                      ? "删除中…"
                                      : selectedVoiceModelInfo && selectedVoiceModelInfo.bytes_on_disk > 0
                                        ? `确认删除 (释放 ${formatBytes(selectedVoiceModelInfo.bytes_on_disk)})`
                                        : "确认删除"}
                                  </span>
                                </button>
                                <button
                                  type="button"
                                  className="btn subtle voice-model-btn"
                                  disabled={Boolean(voiceModelActionBusy)}
                                  onClick={() =>
                                    setDeleteConfirmModel((prev) =>
                                      nextDeleteConfirmState(prev, { type: "cancel" }),
                                    )
                                  }
                                >
                                  取消
                                </button>
                              </>
                            ) : (
                              <button
                                type="button"
                                className="btn subtle voice-model-btn"
                                disabled={Boolean(voiceModelActionBusy)}
                                onClick={() => {
                                  setVoiceModelFeedback(null);
                                  setDeleteConfirmModel((prev) =>
                                    nextDeleteConfirmState(prev, {
                                      type: "arm",
                                      model: draft.local_asr_model,
                                    }),
                                  );
                                }}
                              >
                                删除本地模型
                              </button>
                            )}
                          </>
                        )}
                      </div>
                    </div>

                    {voiceModelCard.installHint && (
                      <div className="pref-hint-warn">{voiceModelCard.installHint}</div>
                    )}

                    {voiceProgress.visible && activeVoiceDownload && (
                      <div className="voice-progress-card" role="status" aria-live="polite">
                        <div className="voice-progress-head">
                          <span className="voice-progress-title">
                            {activeVoiceDownload.asr_model
                              ? getVoiceModelDisplayName(activeVoiceDownload.asr_model)
                              : getVoiceModelDisplayName(draft.local_asr_model)}
                          </span>
                          <span
                            className={`pref-badge pref-badge-rec${
                              voiceProgress.tone === "ok" ? "" : ` ${voiceProgress.tone}`
                            }`}
                          >
                            {voiceProgress.phaseLabel}
                          </span>
                          {voiceProgress.active && (
                            <button
                              type="button"
                              className="btn subtle voice-cancel-btn"
                              disabled={
                                voiceModelActionBusy === "cancel" ||
                                activeVoiceDownload.state === "cancelling"
                              }
                              onClick={() => void cancelVoiceModelDownload()}
                            >
                              {activeVoiceDownload.state === "cancelling" ||
                              voiceModelActionBusy === "cancel"
                                ? "正在取消…"
                                : "取消下载"}
                            </button>
                          )}
                        </div>
                        {(voiceProgress.active || activeVoiceDownload.state === "completed") && (
                          <div
                            className="voice-progress-track"
                            role="progressbar"
                            aria-valuemin={0}
                            aria-valuemax={100}
                            aria-valuenow={
                              voiceProgress.indeterminate
                                ? undefined
                                : voiceProgress.ariaPercent
                            }
                          >
                            <div
                              className={`voice-progress-fill${
                                voiceProgress.indeterminate ? " is-indeterminate" : ""
                              }${activeVoiceDownload.state === "completed" ? " is-ok" : ""}`}
                              style={
                                voiceProgress.indeterminate
                                  ? undefined
                                  : { width: `${voiceProgress.barPercent}%` }
                              }
                            />
                          </div>
                        )}
                        <div className="voice-progress-meta">
                          <span
                            className={`voice-progress-summary${
                              activeVoiceDownload.state === "error" ? " is-error" : ""
                            }`}
                          >
                            {voiceProgress.summaryLine}
                          </span>
                          {voiceProgress.detailLine && (
                            <span className="voice-progress-file" title={voiceProgress.detailLine}>
                              {voiceProgress.detailLine}
                            </span>
                          )}
                        </div>
                      </div>
                    )}

                    {voiceModelFeedback &&
                      !(
                        voiceModelFeedback.ok &&
                        voiceProgress.visible &&
                        activeVoiceDownload?.state === "completed"
                      ) && (
                        <span
                          key={`${voiceModelFeedback.ok}-${voiceModelFeedback.text}`}
                          role="status"
                          className={`status-feedback ${voiceModelFeedback.ok ? "ok" : "error"}`}
                        >
                          <i aria-hidden="true" />
                          <span>{voiceModelFeedback.text}</span>
                        </span>
                      )}
                  </div>
                  <SwitchRow
                    className="conditional"
                    title="语音按键"
                    badge={hotkeySwitchBadge?.text}
                    badgeTone={hotkeySwitchBadge?.tone}
                    desc="按一下开始语音，再按一下关闭"
                    checked={draft.voice_hotkey_enabled}
                    onChange={(voice_hotkey_enabled) => {
                      if (!voice_hotkey_enabled) {
                        stopHotkeyRecording({ clearHint: true });
                      }
                      update({ voice_hotkey_enabled });
                    }}
                  />
                  {draft.voice_hotkey_enabled && (
                    <>
                      <div className="pref-row conditional hotkey-row">
                        <span className="pref-copy">
                          <span className="pref-title">绑定按键</span>
                          <span className="pref-desc">
                            {recordingHotkey
                              ? "请按任意单个按键（按 Esc 取消）"
                              : hotkeyDirty
                                ? "已更改，点击底部「保存」生效"
                                : "点击右侧后按任意单个按键即可"}
                          </span>
                          {captureHint && (
                            <span
                              role="status"
                              className={`hotkey-capture-hint ${captureHint.tone}`}
                            >
                              {captureHint.text}
                            </span>
                          )}
                        </span>
                        <div className="hotkey-actions">
                          <button
                            ref={recorderBtnRef}
                            type="button"
                            className={`hotkey-recorder${recordingHotkey ? " is-recording" : ""}${
                              !draft.voice_hotkey ? " is-empty" : ""
                            }`}
                            aria-pressed={recordingHotkey}
                            data-recording={recordingHotkey ? "true" : "false"}
                            onClick={() => {
                              if (recordingHotkey) {
                                stopHotkeyRecording({ clearHint: true });
                              } else {
                                startHotkeyRecording();
                              }
                            }}
                          >
                            {recordingHotkey ? (
                              <>
                                <span className="hotkey-recorder-live">
                                  {recordingPreview || "请按单个按键…"}
                                </span>
                                <span className="hotkey-recorder-sub">Esc 取消</span>
                              </>
                            ) : (
                              <>
                                <span className="hotkey-kbd-group">
                                  {hotkeyDisplay ? (
                                    <kbd className="hotkey-kbd">{hotkeyDisplay}</kbd>
                                  ) : (
                                    <span className="hotkey-unbound">未绑定</span>
                                  )}
                                </span>
                                <span className="hotkey-recorder-sub">点击修改</span>
                              </>
                            )}
                          </button>
                          {draft.voice_hotkey !== defaultHotkey && (
                            <button
                              type="button"
                              className="btn subtle hotkey-reset"
                              onClick={() => {
                                stopHotkeyRecording({ clearHint: true });
                                update({
                                  voice_hotkey: defaultHotkey,
                                  voice_hotkey_enabled: true,
                                });
                              }}
                            >
                              恢复默认
                            </button>
                          )}
                        </div>
                      </div>
                      {hotkeyRegisterFailed && (
                        <div className="pref-row pref-alert error conditional" role="alert">
                          <span className="pref-alert-dot" aria-hidden="true" />
                          <span className="pref-alert-text">
                            {hotkeyState?.error ||
                              "该按键可能已被系统或其他应用占用，请更换其他单键。"}
                          </span>
                        </div>
                      )}
                    </>
                  )}
                  <div className="pref-row conditional">
                    <span className="pref-copy">
                      <span className="pref-title">降噪模式</span>
                      <span className="pref-desc">
                        {describeVoiceDenoiseMode(draft.voice_denoise_mode)}
                      </span>
                      {audioStatus.denoiserWarning && (
                        <span className="pref-hint-warn">{audioStatus.denoiserWarning}</span>
                      )}
                    </span>
                    <select
                      className="pref-select"
                      aria-label="降噪模式"
                      value={draft.voice_denoise_mode}
                      onChange={(e) =>
                        update({ voice_denoise_mode: e.target.value as VoiceDenoiseMode })
                      }
                    >
                      <option value="off">关闭降噪（原声直通）</option>
                      <option value="balanced">标准降噪（默认）</option>
                      <option value="neural">深度神经降噪（GTCRN）</option>
                    </select>
                  </div>
                  <div className="pref-row conditional">
                    <span className="pref-copy">
                      <span className="pref-title">收音灵敏度</span>
                      <span className="pref-desc">
                        {describeVoiceSensitivity(draft.voice_sensitivity)}
                      </span>
                    </span>
                    <select
                      className="pref-select"
                      aria-label="收音灵敏度"
                      value={draft.voice_sensitivity}
                      onChange={(e) =>
                        update({ voice_sensitivity: e.target.value as VoiceSensitivity })
                      }
                    >
                      <option value="high">高灵敏（轻声 / 远距）</option>
                      <option value="balanced">标准（默认）</option>
                      <option value="strict">强抗噪（嘈杂近场）</option>
                    </select>
                  </div>
                  {audioCapabilities && (
                    <div className="pref-row conditional">
                      <span className="pref-copy">
                        <span className="pref-title">语音检测与本地组件</span>
                        <span className="pref-desc">
                          {draft.voice_channel === "local" && audioStatus.asrHint
                            ? audioStatus.asrHint
                            : audioCapabilities.silero_vad_hint ||
                              `当前语音检测：${audioStatus.vadLabel}`}
                        </span>
                      </span>
                      <span
                        className={`pref-badge${audioStatus.vadReady ? "" : " warn"}`}
                      >
                        {audioStatus.vadLabel}
                      </span>
                    </div>
                  )}
                  <SwitchRow
                    className="conditional"
                    title="说完自动发送"
                    desc="关闭后转写文字会先填入输入框供确认"
                    checked={draft.voice_auto_send}
                    onChange={(voice_auto_send) => update({ voice_auto_send })}
                  />
                </>
              )}
              {voiceEnabled && draft.voice_auto_send && (
                <SwitchRow
                  className="conditional"
                  title="边说边干"
                  badge="★ 推荐"
                  desc="说话过程中实时基于流式字幕抢先执行安全动作（高危操作仍需说完确认）；默认开启，可随时关闭"
                  checked={draft.act_while_speaking}
                  onChange={(act_while_speaking) => update({ act_while_speaking })}
                />
              )}
              <SwitchRow
                title="语音播报结果"
                desc="朗读模型的提问与完成提示"
                checked={draft.voice_tts}
                onChange={(voice_tts) => update({ voice_tts })}
              />
            </div>
          </section>

          {/* 3. Safety & Controls */}
          <section className="pref-group">
            <h2>安全与保护</h2>
            <div className="pref-list">
              <div className="pref-row">
                <span className="pref-copy">
                  <span className="pref-title">运行策略</span>
                  <span className="pref-desc">控制高风险操作的确认与执行范围</span>
                </span>
                <select
                  className="pref-select"
                  value={draft.safety_mode}
                  onChange={(e) => update({ safety_mode: e.target.value as SafetyMode })}
                >
                  <option value="supervised">敏感操作确认（推荐）</option>
                  <option value="guide">仅标注指导</option>
                  <option value="autonomous">宽松自动执行</option>
                </select>
              </div>
              {draft.safety_mode === "supervised" && (
                <div className="pref-row conditional">
                  <span className="pref-copy">
                    <span className="pref-title">高风险动作弹窗确认（已强制开启）</span>
                    <span className="pref-desc">
                      敏感操作确认模式下始终拦截高风险点击、热键与破坏性输入；如需免确认请切换至「宽松自动执行」
                    </span>
                  </span>
                  <span className="pref-badge">已启用</span>
                </div>
              )}
              <SwitchRow
                title="敏感窗口强制保护"
                desc="默认开启；开启后将拦截密码管理器、钥匙串及受保护窗口，避免自动操作或采集敏感画面"
                checked={draft.protect_sensitive_windows}
                onChange={(protect_sensitive_windows) => update({ protect_sensitive_windows })}
              />
              {!draft.protect_sensitive_windows && (
                <div className="pref-row pref-alert conditional" role="alert">
                  <span className="pref-alert-dot" aria-hidden="true" />
                  <span className="pref-alert-text">
                    已关闭全部敏感窗口保护，MySky 将可在包括密码管理器与系统设置在内的任意窗口执行操作，请注意操作风险。
                  </span>
                </div>
              )}
              <SwitchRow
                title="保护「系统设置」窗口"
                desc={
                  draft.protect_sensitive_windows
                    ? "默认开启；关闭后允许 MySky 自动操作 macOS / Windows 系统设置（如系统偏好、权限与常规配置），同时仍默认保护 1Password、钥匙串等密码窗口"
                    : "已随「敏感窗口强制保护」总开关一并关闭，重新开启总开关后可单独控制"
                }
                checked={draft.protect_system_settings}
                disabled={!draft.protect_sensitive_windows}
                onChange={(protect_system_settings) => update({ protect_system_settings })}
              />
              <SwitchRow
                title="我动鼠标时自动暂停"
                desc="默认关闭；开启后，检测到移动鼠标将立即暂停并交还控制权"
                checked={draft.takeover_guard}
                onChange={(takeover_guard) => update({ takeover_guard })}
              />
              <SwitchRow
                title="界面元素树（macOS AX Tree）"
                desc="默认关闭，纯截图跨平台更通用；开启后在 macOS 上附带控件树辅助小图标定位，保存后下一轮立即生效"
                checked={draft.use_ax_tree}
                onChange={(use_ax_tree) => update({ use_ax_tree })}
              />
              <SwitchRow
                title="本地录制会话轨迹"
                desc="仅写入结构化步骤类型与耗时到 .mysky/sessions/（0600 私有权限，不含文本与凭据）"
                checked={draft.record_session}
                onChange={(record_session) => update({ record_session })}
              />
            </div>
          </section>

          {/* 4. Version & Updates */}
          <section className="pref-group">
            <h2>版本与更新</h2>
            <div className="pref-list">
              <div className="pref-row">
                <span className="pref-copy">
                  <span className="pref-title-row">
                    <span className="pref-title">当前版本 {currentVersionLabel}</span>
                    {currentCommitShort && (
                      <code className="update-commit">{currentCommitShort}</code>
                    )}
                  </span>
                  <span className="pref-desc">
                    发布时间：{currentReleasedText} · 生效通道：{activeSavedChannelLabel}
                  </span>
                </span>
                <span
                  className={`pref-badge${
                    updateDesc.badgeTone === "ok" ? "" : ` ${updateDesc.badgeTone}`
                  }`}
                >
                  {updateDesc.badgeText}
                </span>
              </div>

              <SwitchRow
                title="自动检查新版本"
                desc="按设定周期在后台检查新版本并提示，不会未经确认自动安装更新"
                checked={draft.auto_update_enabled}
                onChange={(auto_update_enabled) => update({ auto_update_enabled })}
              />

              {draft.auto_update_enabled && (
                <div className="pref-row conditional">
                  <span className="pref-copy">
                    <span className="pref-title">检查周期</span>
                    <span className="pref-desc">
                      控制后台定时检查新版本的频率，设为仅手动时不自动检查
                    </span>
                  </span>
                  <select
                    className="pref-select"
                    aria-label="检查周期"
                    value={String(draft.auto_update_interval_hours)}
                    onChange={(e) =>
                      update({
                        auto_update_interval_hours: normalizeUpdateIntervalHours(
                          Number(e.target.value),
                        ),
                      })
                    }
                  >
                    <option value="24">每天（默认）</option>
                    <option value="12">每 12 小时</option>
                    <option value="6">每 6 小时</option>
                    <option value="0">仅手动检查</option>
                  </select>
                </div>
              )}

              <div className="pref-row">
                <span className="pref-copy">
                  <span className="pref-title">更新通道</span>
                  <span className="pref-desc">正式发版由维护者手动发布；主干通道可跟踪最新提交</span>
                </span>
                <select
                  className="pref-select"
                  aria-label="更新通道"
                  value={draft.auto_update_channel}
                  onChange={(e) =>
                    update({
                      auto_update_channel: normalizeUpdateChannel(
                        e.target.value as UpdateChannel,
                      ),
                    })
                  }
                >
                  <option value="release">正式发版（默认）</option>
                  <option value="main">主干最新提交</option>
                </select>
              </div>

              {updateConfigDirty && (
                <div className="pref-row pref-alert conditional" role="status">
                  <span className="pref-alert-dot" aria-hidden="true" />
                  <span className="pref-alert-text">
                    更新检查配置有未保存的更改（当前生效通道：{activeSavedChannelLabel}），请先点击底部「保存」后再检查或更新。
                  </span>
                </div>
              )}

              {restartRequired && dirty && (
                <div className="pref-row pref-alert conditional" role="alert">
                  <span className="pref-alert-dot" aria-hidden="true" />
                  <span className="pref-alert-text">
                    当前存在未保存的设置更改，请先保存或还原后再重启生效，以免丢失修改。
                  </span>
                </div>
              )}

              {restartRequired && (
                <div className="pref-row pref-alert ok conditional" role="status">
                  <span className="pref-alert-dot" aria-hidden="true" />
                  <span className="pref-alert-text">
                    {updateStatus?.latest_version || updateStatus?.latest_tag
                      ? `已同步新版本 ${latestVersionLabel}，重启 MySky 后即可生效。`
                      : "新版本已同步完成，重启 MySky 后即可生效。"}
                  </span>
                </div>
              )}

              {updateStatus?.dirty_working_tree && (
                <div className="pref-row pref-alert conditional" role="alert">
                  <span className="pref-alert-dot" aria-hidden="true" />
                  <span className="pref-alert-text">
                    检测到本地存在未提交改动，已阻止应用更新以免覆盖你的修改；请先提交或清理工作区后再更新。
                  </span>
                </div>
              )}

              {updateStatus?.busy_deferred && (
                <div className="pref-row pref-alert conditional" role="status">
                  <span className="pref-alert-dot" aria-hidden="true" />
                  <span className="pref-alert-text">
                    当前有任务正在执行，请等待任务结束后再点击下方「立即更新」。
                  </span>
                </div>
              )}

              {(updateAvailable || restartRequired) &&
                (voiceDownloadActive || voiceModelActionBusy !== null) && (
                  <div className="pref-row pref-alert conditional" role="status">
                    <span className="pref-alert-dot" aria-hidden="true" />
                    <span className="pref-alert-text">
                      语音模型正在下载或变更中，请等待完成或取消后再更新或重启。
                    </span>
                  </div>
                )}

              {updateAvailable && !updateStatus?.dirty_working_tree && !updateStatus?.can_auto_apply && (
                <div className="pref-row pref-alert conditional" role="status">
                  <span className="pref-alert-dot" aria-hidden="true" />
                  <span className="pref-alert-text">
                    {updateStatus?.message || "当前安装方式不支持一键更新，请查看更新日志手动升级。"}
                  </span>
                </div>
              )}

              {updateErrorDetail && (
                <div className="pref-row pref-alert error conditional" role="alert">
                  <span className="pref-alert-dot" aria-hidden="true" />
                  <span className="pref-alert-text">{updateErrorDetail}</span>
                </div>
              )}

              <div className="pref-row update-panel">
                <div className="update-times">
                  <span>
                    上次检查：
                    {updateStatus
                      ? updateStatus.last_checked_at
                        ? formatUpdateTimestamp(updateStatus.last_checked_at)
                        : "尚未检查"
                      : updateStatusLoaded
                        ? "未知"
                        : "读取中"}
                  </span>
                  {showNextCheckTime && (
                    <span>
                      下次后台检查：
                      {updateStatus?.next_check_at
                        ? formatUpdateTimestamp(updateStatus.next_check_at)
                        : "未知"}
                    </span>
                  )}
                </div>

                {updateAvailable && (
                  <div className="update-release-card">
                    <div className="update-release-head">
                      <strong>最新版本 {latestVersionLabel}</strong>
                      {latestCommitShort && (
                        <code className="update-commit">{latestCommitShort}</code>
                      )}
                      <span className="update-release-time">发布时间：{latestReleasedText}</span>
                    </div>
                    {updateStatus?.release_notes?.trim() && (
                      <div className="update-notes">{updateStatus.release_notes.trim()}</div>
                    )}
                  </div>
                )}

                <div className="update-actions">
                  {restartRequired && (
                    <button
                      type="button"
                      className="btn primary"
                      disabled={
                        Boolean(busy) ||
                        Boolean(updateBusy) ||
                        dirty ||
                        voiceDownloadActive ||
                        voiceModelActionBusy !== null
                      }
                      onClick={() => void relaunchForUpdate()}
                    >
                      {updateBusy === "relaunch" && (
                        <span className="btn-spinner dark" aria-hidden="true" />
                      )}
                      <span>{updateBusy === "relaunch" ? "正在重启…" : "立即重启生效"}</span>
                    </button>
                  )}
                  {updateAvailable && (
                    <button
                      type="button"
                      className="btn primary"
                      disabled={!canClickApplyUpdate}
                      onClick={() => void applyUpdate()}
                    >
                      {(updateBusy === "apply" || updateStatus?.state === "updating") && (
                        <span className="btn-spinner dark" aria-hidden="true" />
                      )}
                      <span>
                        {updateBusy === "apply" || updateStatus?.state === "updating"
                          ? "更新中…"
                          : "立即更新"}
                      </span>
                    </button>
                  )}
                  <button
                    type="button"
                    className="btn"
                    disabled={
                      Boolean(busy) ||
                      Boolean(updateBusy) ||
                      updateConfigDirty ||
                      updateStatus?.state === "checking" ||
                      updateStatus?.state === "updating"
                    }
                    onClick={() => void checkUpdates()}
                  >
                    {(updateBusy === "check" || updateStatus?.state === "checking") && (
                      <span className="btn-spinner" aria-hidden="true" />
                    )}
                    <span>
                      {updateBusy === "check" || updateStatus?.state === "checking"
                        ? "检查中…"
                        : "检查更新"}
                    </span>
                  </button>
                  {safeReleaseUrl && (
                    <button
                      type="button"
                      className="btn subtle"
                      disabled={Boolean(busy) || updateBusy === "relaunch"}
                      onClick={() => void openReleaseNotesUrl(safeReleaseUrl)}
                    >
                      查看更新日志
                    </button>
                  )}
                  {updateFeedback && updateFeedback.text !== updateErrorDetail && (
                    <span
                      key={`${updateFeedback.ok}-${updateFeedback.text}`}
                      role="status"
                      className={`status-feedback ${updateFeedback.ok ? "ok" : "error"}`}
                    >
                      <i aria-hidden="true" />
                      <span>{updateFeedback.text}</span>
                    </span>
                  )}
                </div>
              </div>
            </div>
          </section>

          {/* 5. Developer / Connection Drawer (collapsed by default) */}
          <section ref={devDrawerRef} className={`dev-drawer ${devOpen ? "open" : ""}`}>
            <button
              type="button"
              className="dev-summary"
              aria-expanded={devOpen}
              aria-controls="mysky-dev-body"
              onClick={() => setDevOpen((prev) => !prev)}
            >
              <ChevronGlyph />
              <span>开发者与连接配置</span>
            </button>
            <div id="mysky-dev-body" className="dev-collapse" aria-hidden={!devOpen}>
              <div className="dev-collapse-inner">
                <fieldset className="dev-fieldset" disabled={!devOpen || Boolean(busy)}>
                  <div className="dev-body">
                    <label className="field">
                      推理网关地址 (WebSocket，切换主机或降级协议时会自动清除旧令牌)
                      <input
                        value={draft.gateway_url}
                        placeholder="ws://127.0.0.1:8000/ws/session"
                        onChange={(e) => update({ gateway_url: e.target.value })}
                      />
                    </label>
                    <label className="field">
                      <span>
                        鉴权令牌 (Bearer Token)
                        {showSavedTokenBadge && <small>已保存</small>}
                        {draft.clear_auth_token && draftMatchesSavedOrigin && (
                          <small>保存后清除</small>
                        )}
                      </span>
                      <input
                        type="password"
                        autoComplete="new-password"
                        value={draft.gateway_auth_token}
                        placeholder={
                          showSavedTokenBadge
                            ? "留空保留当前同源令牌"
                            : saved.has_auth_token && !draftMatchesSavedOrigin
                              ? "目标网关已变更，如需鉴权请重新输入"
                              : "无需鉴权可留空"
                        }
                        onChange={(e) =>
                          update({ gateway_auth_token: e.target.value, clear_auth_token: false })
                        }
                      />
                    </label>
                    <div className="probe-row">
                      <button type="button" className="btn" onClick={() => void probe()}>
                        {busy === "probe" && <span className="btn-spinner" aria-hidden="true" />}
                        <span>{busy === "probe" ? "检测中…" : "测试连接"}</span>
                      </button>
                      {showSavedTokenBadge && (
                        <button
                          type="button"
                          className="btn subtle"
                          onClick={() => update({ clear_auth_token: true, gateway_auth_token: "" })}
                        >
                          清除已存令牌
                        </button>
                      )}
                      {probeMsg && (
                        <span
                          key={`${probeMsg.ok}-${probeMsg.text}`}
                          role="status"
                          className={`status-feedback ${probeMsg.ok ? "ok" : "error"}`}
                        >
                          <i aria-hidden="true" />
                          <span>{probeMsg.text}</span>
                        </span>
                      )}
                    </div>
                    <div className="field-grid">
                      <label className="field">
                        最大推帧速率 (FPS)
                        <input
                          type="number"
                          step="0.5"
                          min="0.5"
                          max="15"
                          value={draft.max_fps}
                          onChange={(e) => update({ max_fps: e.target.value })}
                        />
                      </label>
                      <label className="field">
                        单任务最大步数
                        <input
                          type="number"
                          min="1"
                          max="100"
                          value={draft.max_steps}
                          onChange={(e) => update({ max_steps: e.target.value })}
                        />
                      </label>
                    </div>
                    <label
                      className={`field${!draft.protect_sensitive_windows ? " is-dimmed" : ""}`}
                    >
                      <span>
                        受保护窗口关键词（英文逗号分隔）
                        {!draft.protect_sensitive_windows && (
                          <small className="field-warn">总开关已关闭，当前不生效</small>
                        )}
                      </span>
                      <input
                        value={draft.protected_titles}
                        disabled={!draft.protect_sensitive_windows}
                        placeholder="1password, bitwarden, keychain"
                        onChange={(e) => update({ protected_titles: e.target.value })}
                      />
                    </label>
                  </div>
                </fieldset>
              </div>
            </div>
          </section>
        </fieldset>
      </main>

      <footer>
        <span
          key={notice ? `${notice.ok}-${notice.text}` : dirty ? "dirty" : "clean"}
          role="status"
          className={`footer-status ${notice ? `status-feedback ${notice.ok ? "ok" : "error"}` : dirty ? "is-dirty" : ""}`}
        >
          {notice && <i aria-hidden="true" />}
          <span>{notice?.text || (dirty ? "有未保存的更改" : "")}</span>
        </span>
        {confirmRetryExhausted && (
          <button
            className="btn subtle"
            type="button"
            disabled={Boolean(busy)}
            onClick={() => {
              confirmRetryAttemptRef.current = 0;
              setConfirmRetryExhausted(false);
              void syncFromDaemonRef.current?.();
            }}
          >
            重新确认
          </button>
        )}
        {dirty && (
          <button
            className="btn subtle"
            type="button"
            disabled={Boolean(busy)}
            onClick={() => reset(saved)}
          >
            还原
          </button>
        )}
        <button
          className="btn primary"
          type="button"
          disabled={Boolean(busy) || !dirty}
          onClick={() => void save()}
        >
          {busy === "save" && <span className="btn-spinner dark" aria-hidden="true" />}
          <span>{busy === "save" ? "保存中…" : "保存"}</span>
        </button>
      </footer>
    </>
  );
}

export function SettingsApp() {
  const [loaded, setLoaded] = useState<{
    http: string;
    uiToken: string;
    platform: string;
    settings: UiSettings;
    audioCapabilities: AudioCapabilities | null;
  } | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    async function load() {
      try {
        const shellCfg = await window.myskyDesktop?.getConfig();
        const fallback = resolveBrowserDaemonConfig();
        const http = (shellCfg?.daemonHttp || fallback.daemonHttp).replace(/\/+$/, "");
        const uiToken = shellCfg?.uiToken || fallback.uiToken;
        const platform =
          shellCfg?.platform || (typeof navigator !== "undefined" ? navigator.platform || "" : "");
        const res = await fetch(`${http}/api/settings`, {
          signal: controller.signal,
          headers: buildUiAuthHeaders(uiToken),
        });
        if (!res.ok) throw new Error(res.statusText);
        const settings = (await res.json()) as UiSettings;
        if (!controller.signal.aborted) {
          setLoaded({ http, uiToken, platform, settings, audioCapabilities: null });
        }
      } catch {
        if (!controller.signal.aborted) setFailed(true);
      }
    }
    void load();
    return () => controller.abort();
  }, [attempt]);

  return (
    <div className="settings-shell">
      <header>
        <span className="brand-mark">
          <BrandMark />
        </span>
        <strong>MySky</strong>
        <span className="header-sub">偏好设置</span>
        <div className="window-controls">
          <button
            type="button"
            title="最小化"
            onClick={() => window.myskyDesktop?.minimizeSettings()}
          >
            —
          </button>
          <button type="button" title="关闭" onClick={() => window.myskyDesktop?.closeSettings()}>
            ✕
          </button>
        </div>
      </header>
      {loaded ? (
        <SettingsEditor
          http={loaded.http}
          uiToken={loaded.uiToken}
          platform={loaded.platform}
          initial={loaded.settings}
          initialCapabilities={loaded.audioCapabilities}
        />
      ) : (
        <main className="loading">
          {failed ? (
            <>
              <p>无法读取本机配置，请确认 MySky 客户端服务已启动并已携带有效会话令牌。</p>
              <button
                type="button"
                className="btn"
                onClick={() => {
                  setFailed(false);
                  setAttempt((n) => n + 1);
                }}
              >
                重试
              </button>
            </>
          ) : (
            "正在读取设置…"
          )}
        </main>
      )}
    </div>
  );
}
