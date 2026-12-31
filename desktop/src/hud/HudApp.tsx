import React, { useCallback, useEffect, useLayoutEffect, useRef, useState } from "react";
import { cancelSpeech, speakText } from "../shared/audio";
import { buildUiAuthHeaders, MySkyHudClient, resolveBrowserDaemonConfig, type VoiceCommandMeta } from "../shared/client";
import { humanizeNoticeText, STEER_SENT_TOAST } from "../shared/copy";
import type {
  ConfirmRequest,
  HudLayout,
  HudStatus,
  NoticeItem,
  OverlayCaptionPayload,
  TraceEvent,
  UiSettings,
  UpdateStatusSnapshot,
} from "../shared/types";
import { formatVoiceHotkeyDisplay, getDefaultVoiceHotkey } from "../shared/voiceHotkey";
import { deriveOverlayCaption, extractOverlayActionFromTrace, overlayCaptionsEqual } from "../overlay/overlayHelpers";
import {
  classifyHudKeyAction,
  computeHudLayout,
  decideTextSubmitRoute,
  deriveBriefText,
  deriveHudMood,
  deriveHudVisualTone,
  formatNativeAvCapability,
  HUD_MOTION_TIMINGS,
  normalizeReportedHudRects,
  rememberBoundedId,
  resolveBargeInVoiceHint,
  sanitizeHudNoticeText,
  serializeHudInteractiveRects,
} from "./hudHelpers";
import { HudPill } from "./HudPill";
import { HudSheets } from "./HudSheets";
import { useHudVoice } from "./useHudVoice";

type TimerKey = "shrink" | "domFocus" | "toast" | "idleNotice" | "captionNotice";

const createHudRefs = () => ({
  clientInstanceId: `hud-${typeof globalThis.crypto?.randomUUID === "function" ? globalThis.crypto.randomUUID().slice(0, 8) : Math.random().toString(36).slice(2, 10)}`,
  nextReqSeq: 0,
  pendingStart: null as { reqId: string; baseRunId: number } | null,
  lastStatusVersion: null as { runId: number | null; seq: number | null } | null,
  timers: {} as Partial<Record<TimerKey, number>>,
  pendingShrink: false,
  expandRaf: null as number | null,
  focusEpoch: 0,
  repliedConfirm: null as string | null,
  resolvedConfirmIds: new Set<string>(),
  pendingConfirmTimer: null as { requestId: string; timer: number } | null,
  updateStatus: null as UpdateStatusSnapshot | null,
  updateFetchSeq: 0,
  daemonConn: null as { http: string; uiToken: string } | null,
  confirmReq: null as ConfirmRequest | null,
  expanded: false,
  hasCollapsedActive: false,
  hasCollapsedAlert: false,
  pendingRecChange: null as boolean | null,
  lastLayout: null as HudLayout | null,
  drag: { active: false, moved: false, startX: 0, startY: 0, lastX: 0, lastY: 0 },
  hudPointerActive: false,
  lastInteractiveRectsKey: "",
  lastOverlayCaption: null as OverlayCaptionPayload | null,
  clearBargeIn: () => {},
  toggleVoice: async () => {},
  handleVoiceSettingsChange: (_prev: UiSettings, _next: UiSettings) => {},
});
type HudRuntimeRefs = ReturnType<typeof createHudRefs>;

const syncDesktopVoiceHotkey = (cfg: UiSettings, platform: string) => {
  void window.myskyDesktop
    ?.syncVoiceHotkey?.({
      enabled: cfg.voice_hotkey_enabled !== false,
      accelerator: typeof cfg.voice_hotkey === "string" ? cfg.voice_hotkey : getDefaultVoiceHotkey(platform),
    })
    .catch(() => {});
};

export function HudApp() {
  const [connected, setConnected] = useState(false);
  const [status, setStatus] = useState<HudStatus | null>(null);
  const [settings, setSettings] = useState<UiSettings | null>(null);
  const [confirmReq, setConfirmReq] = useState<ConfirmRequest | null>(null);
  const [notice, setNotice] = useState<NoticeItem | null>(null);
  const [expanded, setExpanded] = useState(false);
  const [input, setInput] = useState("");
  const [dispatchError, setDispatchError] = useState("");
  const [ttsSpeaking, setTtsSpeaking] = useState(false);
  const [toastText, setToastText] = useState("");
  const [toastTone, setToastTone] = useState<"info" | "warn" | "error">("info");
  const [hasPendingStart, setHasPendingStart] = useState(false);
  const [captionNotice, setCaptionNotice] = useState<NoticeItem | null>(null);
  const [platform, setPlatform] = useState(() => (typeof navigator !== "undefined" ? navigator.platform || "" : ""));
  const [overlayEnabled, setOverlayEnabled] = useState(() => Boolean(typeof window !== "undefined" && window.myskyDesktop?.sendOverlayEvent));

  const clientRef = useRef<MySkyHudClient | null>(null);
  const statusRef = useRef(status);
  const settingsRef = useRef(settings);
  const ttsSpeakingRef = useRef(ttsSpeaking);
  const inputRef = useRef<HTMLInputElement | null>(null);
  const rejectRef = useRef<HTMLButtonElement | null>(null);
  const stackRef = useRef<HTMLDivElement | null>(null);
  const rRef = useRef<HudRuntimeRefs | null>(null);
  rRef.current ??= createHudRefs();
  const r = rRef.current;
  statusRef.current = status;
  settingsRef.current = settings;
  ttsSpeakingRef.current = ttsSpeaking;
  r.confirmReq = confirmReq;
  r.expanded = expanded;

  const clearTimer = (key: TimerKey) => {
    if (r.timers[key] !== undefined) (window.clearTimeout(r.timers[key]), delete r.timers[key]);
    if (key === "shrink") r.pendingShrink = false;
  };
  const setTimer = (key: TimerKey, fn: () => void, ms: number) => {
    clearTimer(key);
    r.timers[key] = window.setTimeout(() => (delete r.timers[key], fn()), ms);
  };
  const clearExpandRaf = () => {
    if (r.expandRaf !== null) (window.cancelAnimationFrame(r.expandRaf), (r.expandRaf = null));
  };
  const clearPendingConfirmTimer = (requestId?: string) => {
    if (!r.pendingConfirmTimer || (requestId && r.pendingConfirmTimer.requestId !== requestId)) return;
    window.clearTimeout(r.pendingConfirmTimer.timer);
    r.pendingConfirmTimer = null;
  };

  const setSpeakingState = useCallback((speaking: boolean) => {
    ttsSpeakingRef.current = speaking;
    setTtsSpeaking(speaking);
  }, []);
  const stopSpeech = useCallback(() => cancelSpeech(setSpeakingState), [setSpeakingState]);
  const speakNotice = (text: string) => speakText(text, Boolean(settingsRef.current?.voice_tts), setSpeakingState);

  const setHudPointerActive = (active: boolean) => {
    const desktop = window.myskyDesktop;
    if (!desktop?.setHudPointerActive || r.hudPointerActive === Boolean(active)) return;
    r.hudPointerActive = Boolean(active);
    desktop.setHudPointerActive(r.hudPointerActive);
  };
  const resetDrag = () => ((r.drag.active = r.drag.moved = false), setHudPointerActive(false));
  const reportInteractiveRects = (force = false) => {
    const desktop = window.myskyDesktop;
    if (!desktop?.setHudInteractiveRects || !stackRef.current) return;
    const normalized = normalizeReportedHudRects(
      Array.from(stackRef.current.querySelectorAll(".ms-pill, .ms-sheet, .ms-toast")).map((el) => el.getBoundingClientRect()),
    );
    if (!normalized.length) return;
    const key = serializeHudInteractiveRects(normalized);
    if (!force && key === r.lastInteractiveRectsKey) return;
    r.lastInteractiveRectsKey = key;
    desktop.setHudInteractiveRects(normalized);
  };

  const scheduleDomFocus = useCallback((fn: () => void, delayMs = 60) => setTimer("domFocus", fn, delayMs), []);

  const pushLayout = (target: HudLayout, opts: { releaseFocus: boolean; yieldToExternal?: boolean; epoch: number; preferAsync?: boolean }) => {
    const desktop = window.myskyDesktop;
    if (!desktop?.setHudLayout && !desktop?.setHudLayoutAsync) return;
    r.lastLayout = target;
    const payload = { ...target, releaseFocus: opts.releaseFocus, ...(opts.yieldToExternal ? { yieldToExternal: true } : {}), epoch: opts.epoch };
    if (opts.preferAsync && desktop.setHudLayoutAsync) return void desktop.setHudLayoutAsync(payload);
    desktop.setHudLayout?.(payload);
    if (opts.releaseFocus) {
      desktop.releaseFocus?.(opts.yieldToExternal ? { yieldToExternal: true, epoch: opts.epoch } : { ifCollapsed: true, epoch: opts.epoch });
    }
  };
  const commitCollapsedLayout = (opts: { releaseFocus: boolean; yieldToExternal?: boolean; epoch: number; preferAsync?: boolean }) =>
    pushLayout(
      computeHudLayout({
        isOpen: false,
        isCollapsedActive: r.hasCollapsedActive,
        hasCollapsedAlert: r.hasCollapsedAlert,
        measuredHeight: r.hasCollapsedAlert && stackRef.current ? Math.ceil(stackRef.current.getBoundingClientRect().height) : 38,
      }),
      opts,
    );

  const expandHud = useCallback((opts?: { focus?: boolean; immediate?: boolean; afterOpen?: () => void }) => {
    clearTimer("shrink");
    clearExpandRaf();
    const epoch = ++r.focusEpoch;
    const runAfter = () => {
      if (!opts?.afterOpen) return;
      r.expandRaf = window.requestAnimationFrame(() => {
        r.expandRaf = null;
        if (r.focusEpoch === epoch) opts.afterOpen?.();
      });
    };
    const finishOpen = () => {
      if (r.focusEpoch !== epoch) return;
      r.expanded = true;
      setExpanded(true);
      runAfter();
    };
    const desktop = window.myskyDesktop;
    if (r.lastLayout?.expanded || opts?.immediate || !desktop?.setHudLayoutAsync) {
      r.expanded = true;
      setExpanded(true);
      if (opts?.focus) desktop?.focusHud({ epoch });
      return runAfter();
    }
    const hasCap = Boolean(formatNativeAvCapability(statusRef.current)) && !r.confirmReq;
    const pre = computeHudLayout({ isOpen: true, isCollapsedActive: false, measuredHeight: hasCap ? 78 : 44, hasCapabilityBadge: hasCap });
    r.lastLayout = pre;
    void desktop
      .setHudLayoutAsync({ ...pre, focus: Boolean(opts?.focus), epoch })
      .then((applied) => {
        if (!applied || r.focusEpoch !== epoch) return;
        r.expandRaf = window.requestAnimationFrame(() => {
          r.expandRaf = null;
          finishOpen();
        });
      })
      .catch(() => finishOpen());
  }, []);

  const collapseHud = (releaseDelayMs: number = HUD_MOTION_TIMINGS.windowShrinkDelayMs) => {
    clearTimer("domFocus");
    clearTimer("shrink");
    clearExpandRaf();
    const epoch = ++r.focusEpoch;
    inputRef.current?.blur();
    r.expanded = false;
    setExpanded(false);
    if (releaseDelayMs <= 0) {
      commitCollapsedLayout({ releaseFocus: true, yieldToExternal: true, epoch });
      return reportInteractiveRects();
    }
    r.pendingShrink = true;
    setTimer(
      "shrink",
      () => {
        r.pendingShrink = false;
        if (r.focusEpoch !== epoch || r.expanded || r.confirmReq) return;
        reportInteractiveRects();
        commitCollapsedLayout({ releaseFocus: true, epoch, preferAsync: true });
      },
      releaseDelayMs,
    );
  };

  const clearPendingStart = () => ((r.pendingStart = null), setHasPendingStart(false));
  const clearToast = useCallback(() => (clearTimer("toast"), setToastText("")), []);
  const showToast = useCallback((text: string, ms = 2400, opts?: { tone?: "info" | "warn" | "error" }) => {
    setToastTone(opts?.tone ?? "info");
    setToastText(text);
    setTimer("toast", () => setToastText(""), ms);
  }, []);
  const clearCaptionNotice = () => (clearTimer("captionNotice"), setCaptionNotice(null));

  const applyHudStatus = (st: HudStatus, opts?: { resetBaseline?: boolean }): boolean => {
    const inRun = typeof st.run_id === "number" ? st.run_id : null;
    const inSeq = typeof st.status_seq === "number" ? st.status_seq : null;
    const prev = r.lastStatusVersion;
    if (!opts?.resetBaseline && prev && ((inRun !== null && prev.runId !== null && inRun < prev.runId) || (inSeq !== null && prev.seq !== null && inSeq < prev.seq))) {
      return false;
    }
    r.lastStatusVersion = { runId: inRun, seq: inSeq };
    statusRef.current = st;
    setStatus(st);
    if (opts?.resetBaseline || (r.pendingStart && (st.active || st.client_req_id === r.pendingStart.reqId || (inRun !== null && inRun > r.pendingStart.baseRunId)))) {
      clearPendingStart();
    }
    return true;
  };

  const prepareDispatch = (clearExistingToast: boolean): boolean => {
    stopSpeech();
    setDispatchError("");
    setNotice((prev) => (prev?.kind === "error" ? null : prev));
    if (clearExistingToast) clearToast();
    clearCaptionNotice();
    if (!clientRef.current?.isConnected()) {
      expandHud();
      setDispatchError("连接已断开，指令未发送。");
      return false;
    }
    collapseHud(0);
    return true;
  };

  const submitSteer = useCallback(
    (text: string, steerOpts?: { isManualText?: boolean; voiceMeta?: VoiceCommandMeta }): boolean => {
      const clean = text.trim();
      if (!clean || !clientRef.current || !prepareDispatch(true)) return false;
      if (!clientRef.current.steerGoal(clean, steerOpts?.voiceMeta)) {
        expandHud({ focus: true });
        setDispatchError("连接已断开，指令未发送。");
        return false;
      }
      r.clearBargeIn();
      if (steerOpts?.isManualText) {
        setInput("");
        showToast(STEER_SENT_TOAST, 2000, { tone: "info" });
      }
      return true;
    },
    [expandHud, showToast],
  );

  const submitGoal = useCallback(
    (rawText?: string, voiceMeta?: VoiceCommandMeta) => {
      const text = (rawText ?? inputRef.current?.value ?? "").trim();
      const isManual = rawText === undefined;
      const route = decideTextSubmitRoute({ text, statusActive: Boolean(statusRef.current?.active) });
      if (route === "ignore" || !clientRef.current) return;
      if (route === "steer") return void submitSteer(text, { isManualText: isManual, voiceMeta });
      if (!prepareDispatch(isManual)) return;
      const reqId = isManual ? `${r.clientInstanceId}-${++r.nextReqSeq}` : undefined;
      if (!clientRef.current.startGoal(text, reqId, voiceMeta)) {
        expandHud({ focus: true });
        return setDispatchError("连接已断开，指令未发送。");
      }
      if (isManual) {
        setInput("");
        if (reqId) {
          r.pendingStart = { reqId, baseRunId: r.lastStatusVersion?.runId ?? (typeof statusRef.current?.run_id === "number" ? statusRef.current.run_id : 0) };
          setHasPendingStart(true);
        }
      }
    },
    [expandHud, submitSteer],
  );

  const stopTaskCore = useCallback(
    (reason: string, opts?: { skipSend?: boolean }): boolean => {
      const pending = r.pendingStart;
      const scopePending = Boolean(pending && !statusRef.current?.active);
      clearPendingStart();
      stopSpeech();
      clearPendingConfirmTimer();
      clearCaptionNotice();
      r.lastOverlayCaption = null;
      window.myskyDesktop?.sendOverlayEvent?.({ type: "overlay.reset" });
      setNotice((prev) => (prev?.kind === "ask" || prev?.kind === "error" ? null : prev));
      if (opts?.skipSend) return true;
      return Boolean(clientRef.current?.stopGoal(reason, scopePending && pending ? { cancelReqId: pending.reqId } : undefined));
    },
    [stopSpeech],
  );

  const statusActive = Boolean(status?.active);
  const statusBargeIn = Boolean(status?.barge_in);
  const actWhileSpeakingEnabled = settings?.act_while_speaking !== false;
  const voiceAutoSendEnabled = settings?.voice_auto_send !== false;
  const isRunning = Boolean(status?.active && status?.state === "running");

  const voice = useHudVoice({
    clientRef,
    statusRef,
    settingsRef,
    ttsSpeakingRef,
    inputRef,
    statusActive,
    statusBargeIn,
    statusRunId: status?.run_id,
    statusStopEpoch: status?.stop_epoch,
    actWhileSpeaking: actWhileSpeakingEnabled,
    voiceAutoSend: voiceAutoSendEnabled,
    isRunning,
    ttsSpeaking,
    stopSpeech,
    stopTaskCore,
    submitGoal,
    steerGoal: submitSteer,
    expandHud,
    scheduleDomFocus,
    clearToast,
    showToast,
    setInput,
    setDispatchError,
    setNotice,
  });

  const overlayHandlesCaption = Boolean(window.myskyDesktop?.sendOverlayEvent && overlayEnabled && !confirmReq);
  const handleToggleVoice = async () => {
    const turningOn = !voice.voiceStateRef.current.micOn && !voice.voiceStateRef.current.micStarting;
    if (turningOn && overlayHandlesCaption && !r.confirmReq && settingsRef.current?.voice_channel !== "off" && r.expanded) collapseHud();
    await voice.toggleVoice();
  };
  r.clearBargeIn = voice.clearBargeInState;
  r.toggleVoice = handleToggleVoice;
  r.handleVoiceSettingsChange = voice.handleVoiceSettingsChange;

  const stopAll = (reason: string, opts?: { keepMic?: boolean }): boolean => {
    voice.resetForStop(opts);
    return stopTaskCore(reason);
  };

  const replyConfirm = (requestId: string, approved: boolean) => {
    if (r.repliedConfirm === requestId) return;
    r.repliedConfirm = requestId;
    clearPendingConfirmTimer();
    r.confirmReq = null;
    setConfirmReq(null);
    collapseHud(0);
    const send = () => {
      if (!clientRef.current?.replyConfirm(requestId, approved) && r.repliedConfirm === requestId) r.repliedConfirm = null;
    };
    if (!approved || !window.myskyDesktop) return send();
    r.pendingConfirmTimer = {
      requestId,
      timer: window.setTimeout(() => {
        if (r.pendingConfirmTimer?.requestId !== requestId) return;
        r.pendingConfirmTimer = null;
        if (!r.resolvedConfirmIds.has(requestId)) send();
      }, 80),
    };
  };

  const isBargeIn = Boolean(status?.active && (status?.barge_in || voice.bargeInActive));
  const pausedBargeIn = isBargeIn && !voice.liveActWhileSpeaking;
  const canStopTask = Boolean(status?.active || hasPendingStart);
  const tracePassthrough = Boolean(connected && isRunning && !pausedBargeIn && !confirmReq);
  const isOpen = expanded || Boolean(confirmReq);

  useEffect(() => {
    window.myskyDesktop?.setTracePassthrough?.(tracePassthrough);
  }, [tracePassthrough]);
  useEffect(() => () => window.myskyDesktop?.setTracePassthrough?.(false), []);

  const hasCollapsedActive =
    canStopTask || isBargeIn || Boolean(toastText) || (!overlayHandlesCaption && (voice.voiceActive || Boolean(voice.livePartial) || Boolean(voice.lastRecognized)));
  r.hasCollapsedActive = hasCollapsedActive;
  const hasCollapsedAlert = Boolean(!isOpen && toastTone === "error" && toastText && !confirmReq && !dispatchError);
  r.hasCollapsedAlert = hasCollapsedAlert;
  const isCollapsedActive = !isOpen && hasCollapsedActive;
  const nativeAvCapability = formatNativeAvCapability(status);
  const hasCapabilityBadge = Boolean(nativeAvCapability) && !confirmReq;

  const syncLayout = () => {
    if (!window.myskyDesktop?.setHudLayout && !window.myskyDesktop?.setHudLayoutAsync) return;
    if (isOpen || hasCollapsedAlert) clearTimer("shrink");
    else if (r.pendingShrink) return;
    const measuredHeight = stackRef.current ? Math.ceil(stackRef.current.getBoundingClientRect().height) : 44;
    const next = computeHudLayout({ isOpen, isCollapsedActive, measuredHeight, hasCapabilityBadge, hasCollapsedAlert });
    const prev = r.lastLayout;
    if (prev && prev.width === next.width && prev.height === next.height && prev.expanded === next.expanded) return;
    if (!isOpen && prev && !prev.expanded && next.width < prev.width) {
      const epoch = r.focusEpoch;
      r.pendingShrink = true;
      return setTimer(
        "shrink",
        () => {
          r.pendingShrink = false;
          if (r.focusEpoch !== epoch || r.expanded || r.confirmReq) return;
          commitCollapsedLayout({ releaseFocus: false, epoch, preferAsync: true });
        },
        HUD_MOTION_TIMINGS.windowShrinkDelayMs,
      );
    }
    pushLayout(next, { releaseFocus: false, epoch: r.focusEpoch, preferAsync: !(confirmReq && !prev?.expanded) });
  };

  useLayoutEffect(() => {
    syncLayout();
    reportInteractiveRects();
  }, [
    isOpen, isCollapsedActive, hasCapabilityBadge, hasCollapsedAlert, confirmReq, notice, voice.voiceHint,
    toastText, toastTone, dispatchError, status?.state, status?.barge_in, status?.action_format,
    status?.video_stream_fps, voice.voiceActive, voice.bargeInActive, voice.drainingReopen,
  ]);

  useEffect(() => {
    const desktop = window.myskyDesktop;
    if (!desktop?.setHudInteractiveRects) return;
    r.hudPointerActive = false;
    desktop.setHudPointerActive?.(false);
    reportInteractiveRects(true);
    const onRelease = () => (setHudPointerActive(false), reportInteractiveRects());
    const onCancel = () => (resetDrag(), reportInteractiveRects());
    const onResize = () => reportInteractiveRects();
    const offSync = desktop.onSyncMousePassthrough?.(() => reportInteractiveRects(true));
    const listeners: [string, EventListener, AddEventListenerOptions?][] = [
      ["pointerup", onRelease, { passive: true }],
      ["pointercancel", onCancel, { passive: true }],
      ["lostpointercapture", onCancel, { passive: true }],
      ["blur", resetDrag],
      ["resize", onResize, { passive: true }],
    ];
    for (const [ev, fn, opts] of listeners) window.addEventListener(ev, fn, opts);
    return () => {
      offSync?.();
      setHudPointerActive(false);
      for (const [ev, fn] of listeners) window.removeEventListener(ev, fn);
    };
  }, []);

  useEffect(() => {
    if (!stackRef.current || typeof ResizeObserver === "undefined") return;
    const ro = new ResizeObserver(() => {
      if (isOpen || hasCollapsedAlert) syncLayout();
      reportInteractiveRects();
    });
    ro.observe(stackRef.current);
    return () => ro.disconnect();
  }, [hasCollapsedAlert, isOpen]);

  useEffect(() => {
    clearTimer("idleNotice");
    if (notice?.kind === "error" && !status?.active) {
      setTimer("idleNotice", () => setNotice((prev) => (prev?.id === notice.id ? null : prev)), 10_000);
    }
    return () => clearTimer("idleNotice");
  }, [notice, status?.active]);

  useEffect(() => {
    let mounted = true;
    let client: MySkyHudClient | null = null;
    const refreshUpdateStatusOnce = () => {
      const conn = r.daemonConn;
      if (!mounted || !conn?.http || typeof fetch !== "function") return;
      const seq = ++r.updateFetchSeq;
      void fetch(`${conn.http}/api/update/status`, { cache: "no-store", headers: buildUiAuthHeaders(conn.uiToken) })
        .then(async (res) => {
          if (!res.ok || !mounted || seq !== r.updateFetchSeq) return;
          const data = (await res.json()) as UpdateStatusSnapshot;
          if (mounted && seq === r.updateFetchSeq && typeof data?.state === "string") r.updateStatus = data;
        })
        .catch(() => {});
    };
    const clearConfirmUi = () => {
      clearPendingConfirmTimer();
      r.repliedConfirm = null;
      r.confirmReq = null;
      setConfirmReq(null);
    };

    void (async () => {
      const shellCfg = window.myskyDesktop ? await window.myskyDesktop.getConfig() : null;
      const fallback = resolveBrowserDaemonConfig();
      if (!mounted) return;
      const resolvedPlatform = shellCfg?.platform || (typeof navigator !== "undefined" ? navigator.platform || "" : "");
      if (shellCfg?.platform) setPlatform(shellCfg.platform);
      if (typeof shellCfg?.overlayEnabled === "boolean") setOverlayEnabled(shellCfg.overlayEnabled);
      const daemonHttp = (shellCfg?.daemonHttp || fallback.daemonHttp).replace(/\/+$/, "");
      const uiToken = shellCfg?.uiToken || fallback.uiToken;
      r.daemonConn = { http: daemonHttp, uiToken };

      client = new MySkyHudClient(
        daemonHttp,
        shellCfg?.daemonWs || fallback.daemonWs,
        {
          onConnectionChange: (ok) => {
            setConnected(ok);
            if (ok) return refreshUpdateStatusOnce();
            r.lastStatusVersion = null;
            clearPendingStart();
            clearConfirmUi();
            clearCaptionNotice();
            r.lastOverlayCaption = null;
            window.myskyDesktop?.sendOverlayEvent?.({ type: "overlay.reset" });
            voice.teardownAudio({ graceful: false });
            setStatus(null);
            statusRef.current = null;
          },
          onSnapshot: (st, cfg) => {
            applyHudStatus(st, { resetBaseline: true });
            settingsRef.current = cfg;
            setSettings(cfg);
            syncDesktopVoiceHotkey(cfg, resolvedPlatform);
            if (!st.confirmation) clearConfirmUi();
            refreshUpdateStatusOnce();
          },
          onStatus: (st) => {
            if (st.confirmation && r.resolvedConfirmIds.has(st.confirmation.request_id)) return;
            if (applyHudStatus(st) && !st.confirmation) clearConfirmUi();
          },
          onSettings: (next) => {
            const prev = settingsRef.current;
            settingsRef.current = next;
            setSettings(next);
            syncDesktopVoiceHotkey(next, resolvedPlatform);
            if (prev) r.handleVoiceSettingsChange(prev, next);
            refreshUpdateStatusOnce();
            if (r.pendingRecChange !== null && next.record_session === r.pendingRecChange) {
              const confirmed = next.record_session;
              r.pendingRecChange = null;
              showToast(confirmed ? "已开启本地轨迹录制" : "已停止录制", 1800, { tone: "info" });
            }
          },
          onConfirmRequest: (req, st) => {
            if (req && (r.resolvedConfirmIds.has(req.request_id) || r.repliedConfirm === req.request_id)) return;
            if (st && !applyHudStatus(st)) return;
            clearPendingConfirmTimer();
            r.repliedConfirm = null;
            r.confirmReq = req;
            setConfirmReq(req);
            if (req) {
              expandHud({ focus: true, immediate: true });
              scheduleDomFocus(() => rejectRef.current?.focus(), 60);
            }
          },
          onConfirmResolved: (requestId, _approved, st) => {
            clearPendingConfirmTimer(requestId || undefined);
            const already = Boolean(requestId && r.resolvedConfirmIds.has(requestId));
            if (requestId) rememberBoundedId(r.resolvedConfirmIds, requestId);
            if (r.repliedConfirm === requestId) r.repliedConfirm = null;
            if ((r.confirmReq && requestId && r.confirmReq.request_id !== requestId) || already) return;
            r.confirmReq = null;
            setConfirmReq(null);
            if (st) applyHudStatus(st);
          },
          onNotice: (item) => {
            setNotice(item);
            const friendly = humanizeNoticeText(item.text, { ok: item.ok, kind: item.kind }) || item.text;
            if (item.kind === "ask") {
              clearTimer("captionNotice");
              setCaptionNotice(item);
              expandHud();
              speakNotice(friendly);
            } else if (item.kind === "done") {
              setCaptionNotice(item);
              setTimer("captionNotice", () => setCaptionNotice((prev) => (prev?.id === item.id ? null : prev)), 4200);
              showToast(friendly.slice(0, 36), 3200, { tone: "info" });
              speakNotice(friendly);
            } else if (item.kind === "error") {
              clearCaptionNotice();
              showToast(friendly.slice(0, 42), 3600, { tone: "error" });
            } else if (item.kind === "action" && item.ok === false) {
              showToast(friendly.slice(0, 36), 3200, { tone: "error" });
            }
          },
          onToggleVoice: () => void r.toggleVoice(),
          onTraceEvent: (ev: TraceEvent) => {
            const ov = extractOverlayActionFromTrace(ev);
            if (ov) window.myskyDesktop?.sendOverlayEvent?.(ov);
          },
        },
        uiToken,
      );
      clientRef.current = client;
      client.connect();
    })();

    const unsubs = [
      window.myskyDesktop?.onToggleRecording(() => {
        const next = !Boolean(settingsRef.current?.record_session);
        r.pendingRecChange = next;
        if (!clientRef.current?.setRecording(next)) {
          r.pendingRecChange = null;
          showToast("未连接到本地服务，录制状态未修改", 2200, { tone: "error" });
        }
      }),
      window.myskyDesktop?.onEmergencyStop((reason) => {
        stopAll(reason || "global_hotkey");
        showToast("已紧急停止", 2000, { tone: "warn" });
      }),
      window.myskyDesktop?.onToggleVoice?.(() => void r.toggleVoice()),
      window.myskyDesktop?.onOverlayEnabled?.((en) => setOverlayEnabled(Boolean(en))),
    ];

    return () => {
      mounted = false;
      r.updateFetchSeq += 1;
      r.daemonConn = null;
      for (const off of unsubs) off?.();
      for (const k of Object.keys(r.timers) as TimerKey[]) clearTimer(k);
      r.lastOverlayCaption = null;
      window.myskyDesktop?.sendOverlayEvent?.({ type: "overlay.reset" });
      clearExpandRaf();
      clearPendingStart();
      clearPendingConfirmTimer();
      stopSpeech();
      voice.cleanupVoice();
      if (clientRef.current === client) clientRef.current = null;
      client?.disconnect();
    };
  }, [expandHud, scheduleDomFocus, showToast, stopSpeech, voice.cleanupVoice, voice.teardownAudio]);

  useEffect(() => {
    const handleKey = (ev: KeyboardEvent) => {
      const action = classifyHudKeyAction(ev, {
        hasConfirm: Boolean(confirmReq),
        hasActiveTask: Boolean(statusRef.current?.active || r.pendingStart || voice.voiceStateRef.current.micOn || voice.voiceStateRef.current.micStarting),
        isExpanded: r.expanded,
        inputFocused: document.activeElement === inputRef.current,
      });
      if (action === "emergency_stop") {
        stopAll("esc_key");
        if (r.expanded && !confirmReq) collapseHud();
      } else if (action === "collapse") {
        collapseHud();
      } else if (confirmReq && (action === "confirm_approve" || action === "confirm_reject")) {
        ev.preventDefault();
        replyConfirm(confirmReq.request_id, action === "confirm_approve");
      }
    };
    window.addEventListener("keydown", handleKey);
    return () => window.removeEventListener("keydown", handleKey);
  }, [confirmReq]);

  const openMenu = (e?: React.MouseEvent) => {
    e?.preventDefault();
    e?.stopPropagation();
    resetDrag();
    const upd = r.updateStatus;
    window.myskyDesktop?.showHudMenu({
      recording: Boolean(settings?.record_session),
      active: canStopTask,
      voiceModelDownloading: Boolean(status?.voice_model_downloading),
      ...(upd ? { updateState: upd.restart_required ? "restart_required" : upd.state, currentVersion: upd.current_version, latestVersion: upd.latest_version ?? upd.latest_tag } : {}),
    });
  };
  const onDragStart = (e: React.PointerEvent<HTMLElement>) => {
    if (e.button !== 0 || (e.target as HTMLElement).closest("button, input, form")) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    setHudPointerActive(true);
    r.drag = { active: true, moved: false, startX: e.screenX, startY: e.screenY, lastX: e.screenX, lastY: e.screenY };
  };
  const onDragMove = (e: React.PointerEvent<HTMLElement>) => {
    if (!r.drag.active) return;
    if (!r.drag.moved && Math.hypot(e.screenX - r.drag.startX, e.screenY - r.drag.startY) > 4) r.drag.moved = true;
    if (!r.drag.moved) return;
    const dx = e.screenX - r.drag.lastX;
    const dy = e.screenY - r.drag.lastY;
    r.drag.lastX = e.screenX;
    r.drag.lastY = e.screenY;
    if (dx !== 0 || dy !== 0) window.myskyDesktop?.moveHudBy(dx, dy);
  };
  const onDragEnd = (e: React.PointerEvent<HTMLElement>, onClick?: () => void) => {
    if (!r.drag.active) return;
    if (e.currentTarget.hasPointerCapture(e.pointerId)) e.currentTarget.releasePointerCapture(e.pointerId);
    const moved = r.drag.moved;
    resetDrag();
    reportInteractiveRects();
    if (!moved) onClick?.();
  };

  const engineState = status?.state || "idle";
  const moodParams = { connected, confirmReq, voiceActive: voice.voiceActive, engineState, status, hasPendingStart, bargeInActive: voice.bargeInActive, liveActWhileSpeaking: voice.liveActWhileSpeaking };
  const mood = deriveHudMood(moodParams);
  const visualTone = deriveHudVisualTone({ ...moodParams, dispatchError, noticeKind: notice?.kind ?? null, toastText, toastTone });
  const noticeText = notice ? humanizeNoticeText(notice.text, { ok: notice.ok, kind: notice.kind }) || notice.text : "";
  const hudNoticeText = sanitizeHudNoticeText(noticeText, overlayHandlesCaption);
  const bargeInCopy = voice.drainingReopen
    ? "上一句识别中，暂未收音…"
    : resolveBargeInVoiceHint({
        actWhileSpeaking: actWhileSpeakingEnabled,
        status,
        voiceAutoSend: voiceAutoSendEnabled,
        holdReason: voice.bargeInHoldReason,
        stopPreviewFrozen: voice.stopPreviewFrozen,
        voiceActive: voice.voiceActive,
      });
  const briefText = deriveBriefText({
    livePartial: voice.livePartial,
    toastText,
    lastRecognized: voice.lastRecognized,
    engineState,
    statusActive,
    statusBargeIn: isBargeIn,
    bargeInText: bargeInCopy,
    noticeText: hudNoticeText,
    hasPendingStart,
    voiceActive: voice.voiceActive,
    voiceHint: voice.voiceHint,
    suppressVoiceTranscript: overlayHandlesCaption,
  });
  const expandedVoiceText =
    (!overlayHandlesCaption ? voice.livePartial : "") ||
    (voice.drainingReopen ? "上一句识别中，暂未收音…" : "") ||
    toastText ||
    (!overlayHandlesCaption ? voice.lastRecognized : "") ||
    (isBargeIn ? bargeInCopy : voice.voiceHint) ||
    (overlayHandlesCaption && (voice.voicePhase === "speaking" || Boolean(voice.livePartial)) ? "收音中" : "聆听中");
  const showNoticeSheet = Boolean(isOpen && !confirmReq && !dispatchError && notice && (notice.kind === "ask" || notice.kind === "error" || (!voice.voiceActive && status?.active)));
  const showExpandedToast = Boolean(isOpen && !confirmReq && !dispatchError && !voice.voiceActive && toastText && (!showNoticeSheet || toastText !== hudNoticeText));
  const micDisabled = !connected || (!voice.voiceActive && settings?.voice_channel === "off");
  const voiceHotkeyLabel =
    settings?.voice_hotkey_enabled === false
      ? ""
      : typeof settings?.voice_hotkey === "string"
        ? settings.voice_hotkey
          ? formatVoiceHotkeyDisplay(settings.voice_hotkey, platform)
          : ""
        : formatVoiceHotkeyDisplay(getDefaultVoiceHotkey(platform), platform);
  const captionNoticeText = captionNotice ? humanizeNoticeText(captionNotice.text, { ok: captionNotice.ok, kind: captionNotice.kind }) || captionNotice.text : "";

  useEffect(() => {
    const sendOverlay = window.myskyDesktop?.sendOverlayEvent;
    if (!sendOverlay) return;
    if (!overlayEnabled) return void (r.lastOverlayCaption = null);
    const nextCaption = deriveOverlayCaption({
      voiceActive: voice.voiceActive,
      voicePhase: voice.voicePhase,
      isBargeIn: pausedBargeIn,
      liveActWhileSpeaking: voice.liveActWhileSpeaking,
      audioLevel: voice.audioLevel,
      livePartial: voice.livePartial,
      lastRecognized: voice.lastRecognized,
      voiceHint: isBargeIn ? bargeInCopy : voice.voiceHint,
      notice: captionNotice,
      noticeText: captionNoticeText,
      confirmOpen: Boolean(confirmReq),
    });
    if (overlayCaptionsEqual(r.lastOverlayCaption, nextCaption)) return;
    r.lastOverlayCaption = nextCaption;
    sendOverlay(nextCaption ? { type: "caption.update", caption: nextCaption } : { type: "caption.clear" });
  }, [
    overlayEnabled, voice.audioLevel, bargeInCopy, captionNotice, captionNoticeText, confirmReq, isBargeIn, pausedBargeIn,
    voice.liveActWhileSpeaking, voice.lastRecognized, voice.livePartial, voice.voiceActive, voice.voiceHint, voice.voicePhase,
  ]);

  const voiceUiProps = {
    voiceActive: voice.voiceActive,
    voicePhase: voice.voicePhase,
    micStarting: voice.micStarting,
    drainingReopen: voice.drainingReopen,
    micOn: voice.micOn,
    audioLevel: voice.audioLevel,
  };

  return (
    <div className="ms-stage" onContextMenu={openMenu}>
      <div
        ref={stackRef}
        className="ms-stack"
        onTransitionEnd={() => reportInteractiveRects()}
        onAnimationEnd={() => reportInteractiveRects()}
        title={isOpen && nativeAvCapability ? nativeAvCapability.title : undefined}
      >
        {isOpen && !confirmReq && nativeAvCapability && (
          <div className="ms-sheet whisper ms-cap-badge" title={nativeAvCapability.title}>
            {nativeAvCapability.label}
          </div>
        )}
        <HudSheets
          {...voiceUiProps}
          isOpen={isOpen}
          confirmReq={confirmReq}
          rejectRef={rejectRef}
          onReplyConfirm={replyConfirm}
          dispatchError={dispatchError}
          onDismissDispatchError={() => setDispatchError("")}
          showNoticeSheet={showNoticeSheet}
          notice={notice}
          noticeText={hudNoticeText}
          onDismissNotice={() => (setNotice(null), clearToast(), clearCaptionNotice())}
          showExpandedToast={showExpandedToast}
          toastText={toastText}
          toastTone={toastTone}
          onClearToast={clearToast}
          expandedVoiceText={expandedVoiceText}
        />
        <HudPill
          {...voiceUiProps}
          isOpen={isOpen}
          isCollapsedActive={isCollapsedActive}
          mood={mood}
          visualTone={visualTone}
          engineState={engineState}
          statusActive={statusActive}
          hasPendingStart={hasPendingStart}
          connected={connected}
          confirmReq={confirmReq}
          canStopTask={canStopTask}
          micDisabled={micDisabled}
          voiceHotkeyLabel={voiceHotkeyLabel}
          briefText={briefText}
          input={input}
          inputRef={inputRef}
          onInputChange={(val) => {
            setInput(val);
            if (dispatchError) setDispatchError("");
            if (notice?.kind === "error") setNotice(null);
            if (toastText) clearToast();
          }}
          onSubmit={() => submitGoal()}
          onStop={() => stopAll("user")}
          onToggleVoice={() => void handleToggleVoice()}
          onOpenMenu={openMenu}
          onCollapse={() => (voice.resumeBargeInIfIdleSpeech(), collapseHud())}
          onExpandCollapsed={() => {
            expandHud({
              focus: true,
              afterOpen: () => {
                inputRef.current?.focus({ preventScroll: true });
                if (document.activeElement !== inputRef.current) scheduleDomFocus(() => inputRef.current?.focus({ preventScroll: true }), 24);
              },
            });
          }}
          onDragStart={onDragStart}
          onDragMove={onDragMove}
          onDragEnd={onDragEnd}
        />
      </div>
    </div>
  );
}
