import React, { useCallback, useEffect, useRef, useState } from "react";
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
export { normalizeGatewayOrigin };

type Notice = { ok: boolean; text: string };
type Opts = readonly [string, string][];

const ASR_OPTIONS: Opts = [
  ["qwen3_asr_06b", "Qwen3-ASR-0.6B（默认 · 推荐）"],
  ["qwen3_asr_17b", "Qwen3-ASR-1.7B（高精备选）"],
];
const DENOISE_OPTIONS: Opts = [
  ["off", "关闭降噪（原声直通）"],
  ["balanced", "标准降噪（默认）"],
  ["neural", "深度神经降噪（GTCRN）"],
];
const SENSITIVITY_OPTIONS: Opts = [
  ["high", "高灵敏（轻声 / 远距）"],
  ["balanced", "标准（默认）"],
  ["strict", "强抗噪（嘈杂近场）"],
];
const SAFETY_OPTIONS: Opts = [
  ["supervised", "敏感操作确认（推荐）"],
  ["guide", "仅标注指导"],
  ["autonomous", "宽松自动执行"],
];
const INTERVAL_OPTIONS: Opts = [
  ["24", "每天（默认）"],
  ["12", "每 12 小时"],
  ["6", "每 6 小时"],
  ["0", "仅手动检查"],
];
const CHANNEL_OPTIONS: Opts = [
  ["release", "正式发版（默认）"],
  ["main", "主干最新提交"],
];

/** Shared single-flight polling resource with AbortController, timeout, and generation guard. */
function usePollingResource<T>(opts: {
  url: string;
  uiToken: string;
  paused?: boolean;
  timeoutMs?: number;
  parse: (raw: unknown) => T | null;
  pollDelayMs?: (data: T | null, loaded: boolean) => number | null;
  onData?: (data: T) => void;
}) {
  const [data, setDataState] = useState<T | null>(null);
  const [loaded, setLoaded] = useState(false);
  const [tick, setTick] = useState(0);
  const ref = useRef({ opts, ctrl: null as AbortController | null, timer: null as number | null, gen: 0, alive: true });
  ref.current.opts = opts;

  const clearTimer = useCallback(() => {
    if (ref.current.timer !== null) {
      window.clearTimeout(ref.current.timer);
      ref.current.timer = null;
    }
  }, []);

  const abort = useCallback(() => {
    ref.current.gen += 1;
    clearTimer();
    ref.current.ctrl?.abort();
    ref.current.ctrl = null;
  }, [clearTimer]);

  const setData = useCallback((next: T | ((prev: T | null) => T | null)) => {
    ref.current.gen += 1;
    setDataState(next);
    setLoaded(true);
  }, []);

  const refresh = useCallback((force = false) => {
    const st = ref.current;
    if (!st.alive || (!force && st.opts.paused)) return;
    clearTimer();
    st.ctrl?.abort();
    const ctrl = new AbortController();
    st.ctrl = ctrl;
    const reqGen = ++st.gen;
    const timer = window.setTimeout(() => ctrl.abort(), st.opts.timeoutMs ?? 4500);
    let applied = false;
    void fetch(st.opts.url, { cache: "no-store", signal: ctrl.signal, headers: buildUiAuthHeaders(st.opts.uiToken) })
      .then(async (res) => {
        if (!res.ok || !st.alive || ctrl.signal.aborted || st.gen !== reqGen) return;
        const parsed = st.opts.parse(await res.json());
        if (parsed !== null && st.alive && !ctrl.signal.aborted && st.gen === reqGen) {
          applied = true;
          setDataState(parsed);
          st.opts.onData?.(parsed);
        }
      })
      .catch(() => {})
      .finally(() => {
        window.clearTimeout(timer);
        if (st.ctrl === ctrl) {
          st.ctrl = null;
          if (st.alive) {
            setLoaded(true);
            if (!applied && !st.opts.paused) setTick((n) => n + 1);
          }
        }
      });
  }, [clearTimer]);

  useEffect(() => {
    ref.current.alive = true;
    refresh();
    return () => {
      ref.current.alive = false;
      abort();
    };
  }, [opts.url, opts.uiToken, refresh, abort]);

  useEffect(() => {
    clearTimer();
    if (opts.paused) return;
    const delay = ref.current.opts.pollDelayMs?.(data, loaded) ?? null;
    if (delay === null) return;
    ref.current.timer = window.setTimeout(() => {
      ref.current.timer = null;
      refresh();
    }, delay);
    return clearTimer;
  }, [data, loaded, tick, opts.paused, refresh, clearTimer]);

  return { data, loaded, setData, refresh, abort };
}

function SwitchRow(p: {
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
    <label className={`pref-row${p.disabled ? " is-disabled" : ""}${p.className ? ` ${p.className}` : ""}`}>
      <span className="pref-copy">
        <span className="pref-title-row">
          <span className="pref-title">{p.title}</span>
          {p.badge && (
            <span className={`pref-badge pref-badge-rec${p.badgeTone && p.badgeTone !== "ok" ? ` ${p.badgeTone}` : ""}`}>
              {p.badge}
            </span>
          )}
        </span>
        {p.desc && <span className="pref-desc">{p.desc}</span>}
      </span>
      <span className="ios-switch">
        <input type="checkbox" checked={p.checked} disabled={p.disabled} onChange={(e) => p.onChange(e.target.checked)} />
        <span className="ios-track" />
      </span>
    </label>
  );
}

function SelectRow(p: {
  title: string;
  desc: string;
  warn?: string;
  ariaLabel?: string;
  value: string;
  options: Opts;
  onChange: (next: string) => void;
  conditional?: boolean;
}) {
  return (
    <div className={`pref-row${p.conditional ? " conditional" : ""}`}>
      <span className="pref-copy">
        <span className="pref-title">{p.title}</span>
        <span className="pref-desc">{p.desc}</span>
        {p.warn && <span className="pref-hint-warn">{p.warn}</span>}
      </span>
      <select className="pref-select" aria-label={p.ariaLabel} value={p.value} onChange={(e) => p.onChange(e.target.value)}>
        {p.options.map(([v, label]) => <option key={v} value={v}>{label}</option>)}
      </select>
    </div>
  );
}

function AlertRow({ text, tone, role = "status" }: { text: string; tone?: "ok" | "error"; role?: "status" | "alert" }) {
  return (
    <div className={`pref-row pref-alert${tone ? ` ${tone}` : ""} conditional`} role={role}>
      <span className="pref-alert-dot" aria-hidden="true" />
      <span className="pref-alert-text">{text}</span>
    </div>
  );
}

function FeedbackPill({ feedback }: { feedback: Notice }) {
  return (
    <span key={`${feedback.ok}-${feedback.text}`} role="status" className={`status-feedback ${feedback.ok ? "ok" : "error"}`}>
      <i aria-hidden="true" />
      <span>{feedback.text}</span>
    </span>
  );
}

function ActionBtn(p: {
  className: string;
  disabled?: boolean;
  busy?: boolean;
  darkSpinner?: boolean;
  label: string;
  busyLabel: string;
  onClick: () => void;
}) {
  return (
    <button type="button" className={p.className} disabled={p.disabled} onClick={p.onClick}>
      {p.busy && <span className={`btn-spinner${p.darkSpinner ? " dark" : ""}`} aria-hidden="true" />}
      <span>{p.busy ? p.busyLabel : p.label}</span>
    </button>
  );
}

function SettingsEditor({ http, uiToken, platform, initial }: { http: string; uiToken: string; platform: string; initial: UiSettings }) {
  const [saved, setSaved] = useState(initial);
  const [audioCapabilities, setAudioCapabilities] = useState<AudioCapabilities | null>(null);
  const [baseDraft, setBaseDraft] = useState(() => toDraft(initial, platform));
  const [draft, setDraft] = useState(() => toDraft(initial, platform));
  const [dirtyKeys, setDirtyKeys] = useState<Set<DraftKey>>(() => new Set());
  const [busy, setBusy] = useState<"save" | "probe" | null>(null);
  const [hotkeyState, setHotkeyState] = useState<VoiceHotkeyState | null>(null);
  const [recordingHotkey, setRecordingHotkey] = useState(false);
  const [recordingPreview, setRecordingPreview] = useState("");
  const [captureHint, setCaptureHint] = useState<{ tone: "info" | "warn" | "error"; text: string } | null>(null);
  const [updateBusy, setUpdateBusy] = useState<"check" | "apply" | "relaunch" | null>(null);
  const [updateFeedback, setUpdateFeedback] = useState<Notice | null>(null);
  const [voiceModelSource, setVoiceModelSource] = useState<VoiceModelDownloadSource>("huggingface");
  const [voiceModelActionBusy, setVoiceModelActionBusy] = useState<"download" | "cancel" | "delete" | null>(null);
  const [deleteConfirmModel, setDeleteConfirmModel] = useState<LocalAsrModel | null>(null);
  const [voiceModelFeedback, setVoiceModelFeedback] = useState<Notice | null>(null);
  const [pageVisible, setPageVisible] = useState(() => (typeof document !== "undefined" ? !document.hidden : true));
  const [notice, setNotice] = useState<Notice | null>(null);
  const [probeMsg, setProbeMsg] = useState<Notice | null>(null);
  const [devOpen, setDevOpen] = useState(false);

  const devDrawerRef = useRef<HTMLElement | null>(null);
  const recorderBtnRef = useRef<HTMLButtonElement | null>(null);
  const latestRevisionRef = useRef(initial.revision);
  const fetchGenRef = useRef(0);
  const updateGenRef = useRef(0);
  const liveRef = useRef({
    saved,
    baseDraft,
    draft,
    dirtyKeys,
    busy,
    updateBusy,
    voiceModelActionBusy,
    voiceDownloadActive: false,
    prevVoiceDlActive: false,
    recordingHotkey: false,
    pendingModifier: null as string | null,
    unmounted: false,
  });

  const healthRes = usePollingResource<AudioCapabilities>({
    url: `${http}/api/health`,
    uiToken,
    parse: (raw) => {
      const caps = (raw as { audio_capabilities?: AudioCapabilities } | null)?.audio_capabilities;
      return caps && typeof caps === "object" ? caps : null;
    },
    onData: (caps) => setAudioCapabilities(caps),
  });

  const voiceModelsRes = usePollingResource<VoiceModelsOverview>({
    url: `${http}/api/audio/models`,
    uiToken,
    paused: !pageVisible,
    parse: (raw) => {
      const d = raw as VoiceModelsOverview | null;
      return d && Array.isArray(d.models) && d.download ? d : null;
    },
    pollDelayMs: (d, loaded) => (isVoiceModelDownloadActive(d?.download) ? 400 : loaded && d === null ? 1500 : null),
    onData: (d) => {
      const wasActive = liveRef.current.prevVoiceDlActive;
      const nowActive = isVoiceModelDownloadActive(d.download);
      liveRef.current.prevVoiceDlActive = nowActive;
      if (d.audio_capabilities) setAudioCapabilities(d.audio_capabilities);
      if (wasActive && !nowActive && d.download.state === "completed") {
        setDeleteConfirmModel(null);
        setVoiceModelFeedback(null);
      }
    },
  });

  const updateRes = usePollingResource<UpdateStatusSnapshot>({
    url: `${http}/api/update/status`,
    uiToken,
    paused: updateBusy !== null,
    parse: (raw) => {
      const s = raw as UpdateStatusSnapshot | null;
      return s && typeof s.state === "string" ? s : null;
    },
    pollDelayMs: (s, loaded) => ((loaded && s === null) || s?.state === "checking" || s?.state === "updating" ? 1500 : null),
  });

  const voiceModelsOverview = voiceModelsRes.data;
  const updateStatus = updateRes.data;
  const voiceDownloadActive = isVoiceModelDownloadActive(voiceModelsOverview?.download);
  Object.assign(liveRef.current, {
    saved, baseDraft, draft, dirtyKeys, busy, updateBusy, voiceModelActionBusy, voiceDownloadActive, recordingHotkey,
  });

  useEffect(() => {
    liveRef.current.unmounted = false;
    return () => {
      liveRef.current.unmounted = true;
      updateGenRef.current += 1;
    };
  }, []);

  useEffect(() => {
    if (!devOpen) return;
    const t = window.setTimeout(() => {
      const reduced = window.matchMedia?.("(prefers-reduced-motion: reduce)").matches;
      devDrawerRef.current?.scrollIntoView({ behavior: reduced ? "auto" : "smooth", block: "nearest" });
    }, 120);
    return () => window.clearTimeout(t);
  }, [devOpen]);

  useEffect(() => {
    const onVis = () => {
      const visible = !document.hidden;
      setPageVisible(visible);
      if (visible && !liveRef.current.unmounted) voiceModelsRes.refresh(true);
    };
    document.addEventListener("visibilitychange", onVis);
    return () => document.removeEventListener("visibilitychange", onVis);
  }, [voiceModelsRes.refresh]);

  const stopHotkeyRecording = (clearHint = false) => {
    const was = liveRef.current.recordingHotkey;
    liveRef.current.recordingHotkey = false;
    liveRef.current.pendingModifier = null;
    setRecordingHotkey(false);
    setRecordingPreview("");
    if (clearHint) setCaptureHint(null);
    recorderBtnRef.current?.blur();
    if (was) void window.myskyDesktop?.setHotkeyCapture?.(false).catch(() => {});
  };

  const dirty = dirtyKeys.size > 0;
  useEffect(() => {
    window.myskyDesktop?.setSettingsDirty?.(dirty);
  }, [dirty]);

  useEffect(() => {
    let alive = true;
    void window.myskyDesktop?.getVoiceHotkeyState?.().then((s) => alive && s && setHotkeyState(s)).catch(() => {});
    const off = window.myskyDesktop?.onVoiceHotkeyState?.((s) => alive && s && setHotkeyState(s));
    return () => {
      alive = false;
      off?.();
      window.myskyDesktop?.setSettingsDirty?.(false);
      if (liveRef.current.recordingHotkey) {
        liveRef.current.recordingHotkey = false;
        void window.myskyDesktop?.setHotkeyCapture?.(false).catch(() => {});
      }
    };
  }, []);

  const update = (fields: Partial<SettingsDraft>) => {
    if ("gateway_url" in fields || "gateway_auth_token" in fields || "clear_auth_token" in fields) setProbeMsg(null);
    setNotice(null);
    const merged: Partial<SettingsDraft> = { ...fields };
    if ("gateway_url" in fields && normalizeGatewayOrigin(liveRef.current.draft.gateway_url) !== normalizeGatewayOrigin(fields.gateway_url ?? "")) {
      merged.gateway_auth_token = "";
      merged.clear_auth_token = false;
    }
    const nextDraft = { ...liveRef.current.draft, ...merged };
    const nextDirty = new Set(liveRef.current.dirtyKeys);
    for (const k of Object.keys(merged) as DraftKey[]) {
      if (nextDraft[k] === liveRef.current.baseDraft[k]) nextDirty.delete(k);
      else nextDirty.add(k);
    }
    liveRef.current.draft = nextDraft;
    liveRef.current.dirtyKeys = nextDirty;
    setDraft(nextDraft);
    setDirtyKeys(nextDirty);
  };

  useEffect(() => {
    if (!recordingHotkey) return;
    const onKeyDown = (ev: KeyboardEvent) => {
      ev.preventDefault();
      ev.stopPropagation();
      if (ev.repeat) return;
      const res = classifyRecorderKeyDown(ev, platform);
      if (res.kind === "cancel") return stopHotkeyRecording(true);
      if (res.kind === "modifier_pending") {
        if (liveRef.current.pendingModifier && liveRef.current.pendingModifier !== res.key) {
          liveRef.current.pendingModifier = null;
          setRecordingPreview("");
          setCaptureHint({ tone: "warn", text: "只需按单个按键，不用组合键" });
          return;
        }
        liveRef.current.pendingModifier = res.key;
        setRecordingPreview(res.label);
        setCaptureHint(null);
        return;
      }
      if (res.kind === "combo_rejected" || res.kind === "unsupported") {
        liveRef.current.pendingModifier = null;
        setRecordingPreview("");
        setCaptureHint({ tone: res.kind === "combo_rejected" ? "warn" : "error", text: res.message });
        return;
      }
      update({ voice_hotkey: res.key, voice_hotkey_enabled: true });
      stopHotkeyRecording(true);
    };
    const onKeyUp = (ev: KeyboardEvent) => {
      if (!liveRef.current.recordingHotkey) return;
      ev.preventDefault();
      ev.stopPropagation();
      const res = classifyRecorderKeyUp(ev, liveRef.current.pendingModifier);
      if (res.kind === "key") {
        update({ voice_hotkey: res.key, voice_hotkey_enabled: true });
        stopHotkeyRecording(true);
      }
    };
    const onBlur = () => stopHotkeyRecording();
    const onVis = () => document.visibilityState === "hidden" && stopHotkeyRecording();
    window.addEventListener("keydown", onKeyDown, true);
    window.addEventListener("keyup", onKeyUp, true);
    window.addEventListener("blur", onBlur);
    document.addEventListener("visibilitychange", onVis);
    return () => {
      window.removeEventListener("keydown", onKeyDown, true);
      window.removeEventListener("keyup", onKeyUp, true);
      window.removeEventListener("blur", onBlur);
      document.removeEventListener("visibilitychange", onVis);
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [recordingHotkey, platform]);

  const applyRemoteRebase = (remote: UiSettings) => {
    latestRevisionRef.current = remote.revision;
    const res = rebaseDraftOnRemote(liveRef.current.draft, liveRef.current.baseDraft, liveRef.current.dirtyKeys, remote, platform);
    Object.assign(liveRef.current, { saved: remote, baseDraft: res.nextBase, draft: res.nextDraft, dirtyKeys: res.nextDirty });
    setSaved(remote);
    setBaseDraft(res.nextBase);
    setDraft(res.nextDraft);
    setDirtyKeys(res.nextDirty);
    return res;
  };

  useEffect(() => {
    const isSaving = () => liveRef.current.busy === "save";
    let settingsCtrl: AbortController | null = null;
    const syncFromDaemon = async () => {
      if (isSaving()) return;
      const reqGen = ++fetchGenRef.current;
      settingsCtrl?.abort();
      const ctrl = new AbortController();
      settingsCtrl = ctrl;
      healthRes.refresh();
      voiceModelsRes.refresh();
      updateRes.refresh();
      void window.myskyDesktop?.getVoiceHotkeyState?.().then((s) => !liveRef.current.unmounted && s && setHotkeyState(s)).catch(() => {});
      try {
        const res = await fetch(`${http}/api/settings`, { cache: "no-store", signal: ctrl.signal, headers: buildUiAuthHeaders(uiToken) });
        if (!res.ok) return;
        let fresh = (await res.json()) as UiSettings;
        if (isSaving() || ctrl.signal.aborted || reqGen !== fetchGenRef.current) return;
        if (!shouldApplyRemoteSnapshot(fresh.revision, latestRevisionRef.current)) {
          if (liveRef.current.dirtyKeys.size > 0) return;
          const confirmRes = await fetch(`${http}/api/settings`, { cache: "no-store", signal: ctrl.signal, headers: buildUiAuthHeaders(uiToken) });
          if (!confirmRes.ok) return;
          const confirmed = (await confirmRes.json()) as UiSettings;
          if (isSaving() || ctrl.signal.aborted || reqGen !== fetchGenRef.current || liveRef.current.dirtyKeys.size > 0) return;
          if (confirmed.revision !== fresh.revision && confirmed.revision < latestRevisionRef.current) return;
          fresh = confirmed;
        }
        if (JSON.stringify(fresh) === JSON.stringify(liveRef.current.saved)) return;
        const { nextDirty, safetyConflict, originTokenDropped, otherConflict } = applyRemoteRebase(fresh);
        if (originTokenDropped) setNotice({ ok: false, text: "其他窗口已修改网关地址，已清空未保存的鉴权令牌，请核对新地址后重新输入。" });
        else if (safetyConflict) setNotice({ ok: false, text: "其他窗口已更新安全保护项，已同步最新安全状态，请核对后再保存。" });
        else if (otherConflict) setNotice({ ok: false, text: "其他窗口修改了部分配置项，已保留你的草稿，请核对后再保存。" });
        else if (nextDirty.size === 0) setNotice(null);
      } catch {
        // Ignore transient focus sync errors.
      } finally {
        if (settingsCtrl === ctrl) settingsCtrl = null;
      }
    };
    const onFocus = () => void syncFromDaemon();
    window.addEventListener("focus", onFocus);
    const offRefresh = window.myskyDesktop?.onSettingsRefresh?.(() => void syncFromDaemon());
    return () => {
      fetchGenRef.current += 1;
      settingsCtrl?.abort();
      window.removeEventListener("focus", onFocus);
      offRefresh?.();
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [http, uiToken]);

  const reset = (next: UiSettings) => {
    stopHotkeyRecording(true);
    latestRevisionRef.current = next.revision;
    const freshDraft = toDraft(next, platform);
    const emptyDirty = new Set<DraftKey>();
    Object.assign(liveRef.current, { saved: next, baseDraft: freshDraft, draft: freshDraft, dirtyKeys: emptyDirty });
    setSaved(next);
    setBaseDraft(freshDraft);
    setDraft(freshDraft);
    setDirtyKeys(emptyDirty);
    setNotice(null);
    setProbeMsg(null);
  };

  const probe = async () => {
    if (liveRef.current.busy) return;
    if (!liveRef.current.draft.gateway_url.trim()) return setProbeMsg({ ok: false, text: "请先填写网关地址。" });
    liveRef.current.busy = "probe";
    setBusy("probe");
    setProbeMsg(null);
    try {
      const explicitToken = liveRef.current.draft.clear_auth_token ? "" : liveRef.current.draft.gateway_auth_token.trim() || undefined;
      const res = await fetch(`${http}/api/gateway/probe`, {
        method: "POST",
        headers: buildUiAuthHeaders(uiToken, { "Content-Type": "application/json" }),
        body: JSON.stringify({ gateway_url: liveRef.current.draft.gateway_url.trim(), gateway_auth_token: explicitToken }),
      });
      const result = (await res.json()) as GatewayProbeResult & { detail?: string };
      if (!res.ok || !result.ok) throw new Error(humanizeProbeError(result.error || result.detail || `HTTP ${res.status}`));
      setProbeMsg({ ok: true, text: `连接正常 · ${result.latency_ms ?? 0} ms${result.model ? ` · ${result.model}` : ""}` });
    } catch (err) {
      setProbeMsg({ ok: false, text: humanizeProbeError(err instanceof Error ? err.message : "连接失败。") });
    } finally {
      if (liveRef.current.busy === "probe") {
        liveRef.current.busy = null;
        setBusy(null);
      }
    }
  };

  const save = async () => {
    if (liveRef.current.busy || liveRef.current.dirtyKeys.size === 0) return;
    stopHotkeyRecording(true);
    fetchGenRef.current += 1;
    liveRef.current.busy = "save";
    setBusy("save");
    setNotice(null);
    try {
      const patch = buildSparsePatch(liveRef.current.draft, liveRef.current.saved, liveRef.current.dirtyKeys);
      const res = await fetch(`${http}/api/settings`, {
        method: "PUT",
        headers: buildUiAuthHeaders(uiToken, { "Content-Type": "application/json" }),
        body: JSON.stringify(patch),
      });
      const data = await res.json();
      if (res.status === 409) {
        if (data?.current) {
          const { safetyConflict, originTokenDropped, otherConflict } = applyRemoteRebase(data.current as UiSettings);
          if (originTokenDropped || data?.code === "gateway_origin_mismatch") throw new Error("其他窗口修改了网关地址，已清空未保存的鉴权令牌，请核对新地址后重新输入。");
          if (safetyConflict) throw new Error("其他窗口修改了安全项，已同步最新安全状态，请核对后再保存。");
          if (otherConflict) throw new Error("其他窗口同时修改了你正在编辑的配置项，请核对后再保存。");
          throw new Error("其他配置已更新，已保留你的未冲突修改并同步最新版本，请再次点击保存。");
        }
        throw new Error("配置已被其他操作更新，请重试。");
      }
      if (!res.ok) throw new Error(data?.detail || "保存失败。");
      const savedData = data as UiSettings;
      reset(savedData);
      let nextHk: VoiceHotkeyState | null = null;
      if (window.myskyDesktop?.syncVoiceHotkey) {
        nextHk = await window.myskyDesktop
          .syncVoiceHotkey({
            enabled: savedData.voice_hotkey_enabled !== false,
            accelerator: typeof savedData.voice_hotkey === "string" ? savedData.voice_hotkey : getDefaultVoiceHotkey(platform),
          })
          .catch(() => null);
        if (nextHk && typeof nextHk === "object") setHotkeyState(nextHk);
      }
      setNotice(
        nextHk && !nextHk.ok && nextHk.enabled
          ? { ok: false, text: nextHk.error ? `已保存，但${nextHk.error}` : "已保存，但语音按键未生效，请更换按键。" }
          : { ok: true, text: "已保存并生效" },
      );
      healthRes.refresh();
      voiceModelsRes.refresh();
      updateRes.refresh();
    } catch (err) {
      setNotice({ ok: false, text: err instanceof Error ? err.message : "无法连接本地服务。" });
    } finally {
      liveRef.current.busy = null;
      setBusy(null);
    }
  };

  const runVoiceModelAction = async (kind: "download" | "cancel" | "delete", targetModel?: LocalAsrModel) => {
    const st = liveRef.current;
    if (kind !== "cancel" && (st.busy || st.voiceModelActionBusy)) return;
    if ((kind === "cancel" && st.voiceModelActionBusy === "cancel") || (kind === "download" && st.voiceDownloadActive)) return;
    if (kind === "delete") voiceModelsRes.abort();
    st.voiceModelActionBusy = kind;
    setVoiceModelActionBusy(kind);
    if (kind === "download") setDeleteConfirmModel(null);
    setVoiceModelFeedback(null);
    try {
      const model: LocalAsrModel = targetModel ?? (st.draft.local_asr_model === "qwen3_asr_17b" ? "qwen3_asr_17b" : "qwen3_asr_06b");
      const sel = voiceModelsOverview?.models.find((m) => m.id === model) ?? null;
      const res =
        kind === "download"
          ? await fetch(`${http}/api/audio/models/download`, {
              method: "POST",
              headers: buildUiAuthHeaders(uiToken, { "Content-Type": "application/json" }),
              body: JSON.stringify({ asr_model: model, source: !sel?.installed && sel?.supports_source_select ? voiceModelSource : "huggingface" }),
            })
          : await fetch(
              kind === "cancel" ? `${http}/api/audio/models/cancel` : `${http}/api/audio/models/${encodeURIComponent(model)}`,
              { method: kind === "cancel" ? "POST" : "DELETE", headers: buildUiAuthHeaders(uiToken) },
            );
      const data = (await res.json().catch(() => null)) as (Partial<VoiceModelsOverview> & { detail?: string; freed_bytes?: number }) | null;
      if (!res.ok) {
        if (kind === "delete") setDeleteConfirmModel(null);
        setVoiceModelFeedback({ ok: false, text: data?.detail || `操作失败（HTTP ${res.status}）。` });
        if (kind === "download" && res.status === 409) voiceModelsRes.refresh();
        return;
      }
      if (kind === "delete") {
        setDeleteConfirmModel(nextDeleteConfirmState(deleteConfirmModel, { type: "done" }));
        if (data && Array.isArray(data.models) && data.download) {
          st.prevVoiceDlActive = isVoiceModelDownloadActive(data.download);
          voiceModelsRes.setData(data as VoiceModelsOverview);
          if (data.audio_capabilities) setAudioCapabilities(data.audio_capabilities);
        } else {
          voiceModelsRes.refresh();
          healthRes.refresh();
        }
        const freed = typeof data?.freed_bytes === "number" ? data.freed_bytes : 0;
        setVoiceModelFeedback({ ok: true, text: freed > 0 ? `已删除本地模型，释放 ${formatBytes(freed)} 空间。` : "已清理本地模型文件。" });
        return;
      }
      if (data?.download) {
        st.prevVoiceDlActive = isVoiceModelDownloadActive(data.download);
        voiceModelsRes.setData((prev) => (prev ? { ...prev, download: data.download as VoiceModelDownloadSnapshot } : prev));
      }
      voiceModelsRes.refresh();
    } catch (err) {
      if (kind === "delete") setDeleteConfirmModel(null);
      setVoiceModelFeedback({ ok: false, text: err instanceof Error ? err.message : "无法连接本地服务。" });
    } finally {
      if (st.voiceModelActionBusy === kind) {
        st.voiceModelActionBusy = null;
        setVoiceModelActionBusy(null);
      }
    }
  };

  const hasUnsavedUpdateConfig = () =>
    liveRef.current.dirtyKeys.has("auto_update_enabled") ||
    liveRef.current.dirtyKeys.has("auto_update_interval_hours") ||
    liveRef.current.dirtyKeys.has("auto_update_channel");

  const runUpdateRequest = async (kind: "check" | "apply") => {
    const st = liveRef.current;
    if (st.busy || st.updateBusy) return;
    if (kind === "apply" && (st.voiceDownloadActive || st.voiceModelActionBusy !== null)) {
      return setUpdateFeedback({ ok: false, text: "语音模型正在下载或变更中，请等待完成或取消后再更新或重启。" });
    }
    if (hasUnsavedUpdateConfig()) {
      return setUpdateFeedback({ ok: false, text: `更新检查设置尚未保存，请先保存后再${kind === "check" ? "检查更新" : "立即更新"}。` });
    }
    updateRes.abort();
    const reqGen = ++updateGenRef.current;
    st.updateBusy = kind;
    setUpdateBusy(kind);
    setUpdateFeedback(null);
    try {
      const endpoint = kind === "check" ? `${http}/api/update/check` : `${http}/api/update/apply`;
      const res = await fetch(endpoint, {
        method: "POST",
        headers: kind === "check" ? buildUiAuthHeaders(uiToken, { "Content-Type": "application/json" }) : buildUiAuthHeaders(uiToken),
        body: kind === "check" ? JSON.stringify({ auto_apply: false }) : undefined,
      });
      const data = (await res.json().catch(() => null)) as (UpdateStatusSnapshot & { detail?: string; status?: UpdateStatusSnapshot }) | null;
      if (st.unmounted || reqGen !== updateGenRef.current) return;
      const snap = data && typeof data.state === "string" ? data : data?.status && typeof data.status.state === "string" ? data.status : null;
      if (snap) updateRes.setData(snap);
      if (kind === "apply" && res.status === 409) {
        return setUpdateFeedback({ ok: false, text: data?.detail || "当前有任务正在运行，请停止后再更新。" });
      }
      if (!res.ok) {
        return setUpdateFeedback({ ok: false, text: data?.detail || data?.message || data?.error || `操作失败（HTTP ${res.status}）。` });
      }
      if (snap?.state === "error") setUpdateFeedback(null);
      else if (snap?.restart_required || snap?.state === "restart_required") setUpdateFeedback({ ok: true, text: "新版本已就绪，请点击「立即重启生效」。" });
      else if (kind === "check" && (snap?.update_available || snap?.state === "update_available")) {
        setUpdateFeedback({ ok: true, text: `发现新版本 ${formatUpdateVersion(snap.latest_version || snap.latest_tag)}。` });
      } else {
        setUpdateFeedback({ ok: true, text: snap?.message || "当前已是最新版本。" });
      }
    } catch (err) {
      if (!st.unmounted && reqGen === updateGenRef.current) {
        setUpdateFeedback({ ok: false, text: err instanceof Error ? err.message : "无法连接本地服务。" });
      }
    } finally {
      if (!st.unmounted && reqGen === updateGenRef.current && st.updateBusy === kind) {
        st.updateBusy = null;
        setUpdateBusy(null);
      }
    }
  };

  const relaunchForUpdate = async () => {
    const st = liveRef.current;
    if (st.busy || st.updateBusy) return;
    if (st.voiceDownloadActive || st.voiceModelActionBusy !== null) {
      return setUpdateFeedback({ ok: false, text: "语音模型正在下载或变更中，请等待完成或取消后再重启。" });
    }
    if (st.dirtyKeys.size > 0) {
      return setUpdateFeedback({ ok: false, text: "当前有未保存的设置更改，请先保存或还原后再重启生效。" });
    }
    const relaunch = window.myskyDesktop?.relaunchApp;
    if (!relaunch) return setUpdateFeedback({ ok: false, text: "当前运行在浏览器模式，请手动重启 MySky 应用以生效。" });
    updateRes.abort();
    const reqGen = ++updateGenRef.current;
    st.updateBusy = "relaunch";
    setUpdateBusy("relaunch");
    setUpdateFeedback({ ok: true, text: "正在重启 MySky…" });
    try {
      const ok = await relaunch({ mode: "manual" });
      if (!st.unmounted && reqGen === updateGenRef.current && !ok) {
        setUpdateFeedback({ ok: false, text: "当前可能有任务或语音模型下载正在执行，请先停止后再手动重启 MySky。" });
        st.updateBusy = null;
        setUpdateBusy(null);
      }
    } catch {
      if (!st.unmounted && reqGen === updateGenRef.current) {
        setUpdateFeedback({ ok: false, text: "重启失败，请手动重启 MySky。" });
        st.updateBusy = null;
        setUpdateBusy(null);
      }
    }
  };

  const openReleaseNotesUrl = async (url: string) => {
    if (!isSafeExternalHttpsUrl(url)) return;
    const openExternal = window.myskyDesktop?.openExternalUrl;
    if (!openExternal) return setUpdateFeedback({ ok: false, text: "当前环境不支持直接打开外部链接。" });
    if (!(await openExternal(url).catch(() => false))) {
      setUpdateFeedback({ ok: false, text: "无法打开更新日志链接，请稍后重试。" });
    }
  };

  const isContinuous = draft.work_mode === "continuous";
  const voiceEnabled = draft.voice_channel !== "off";
  const uiAsrModel: LocalAsrModel = draft.local_asr_model === "qwen3_asr_17b" ? "qwen3_asr_17b" : "qwen3_asr_06b";
  const defaultHotkey = getDefaultVoiceHotkey(platform);
  const hotkeyDirty = dirtyKeys.has("voice_hotkey_enabled") || dirtyKeys.has("voice_hotkey");
  const hotkeyDisplay = formatVoiceHotkeyDisplay(draft.voice_hotkey, platform);
  const hotkeyRegisterFailed = Boolean(!hotkeyDirty && hotkeyState && !hotkeyState.ok && hotkeyState.enabled);
  const hotkeyBadge: { text: string; tone: "ok" | "info" | "error" } | null = hotkeyDirty
    ? { text: "未保存", tone: "info" }
    : hotkeyRegisterFailed
      ? { text: "未生效", tone: "error" }
      : draft.voice_hotkey_enabled && hotkeyState?.active
        ? { text: "已生效", tone: "ok" }
        : null;
  const audioStatus = describeLocalAudioCapabilities(audioCapabilities, draft.voice_denoise_mode, uiAsrModel);
  const selectedVoiceModelInfo = voiceModelsOverview?.models.find((m) => m.id === uiAsrModel) ?? null;
  const voiceModelCard = describeVoiceModelCardState(selectedVoiceModelInfo, voiceModelsOverview);
  const activeVoiceDl = voiceModelsOverview?.download ?? null;
  const voiceProgress = describeVoiceModelProgress(activeVoiceDl, uiAsrModel);
  const updateDesc = updateStatus
    ? describeUpdateState(updateStatus)
    : updateRes.loaded
      ? { badgeText: "待检查", badgeTone: "info" as const, summary: "尚未获取版本状态" }
      : describeUpdateState(null);
  const restartRequired = Boolean(updateStatus && updateStatus.state !== "error" && (updateStatus.restart_required || updateStatus.state === "restart_required"));
  const updateAvailable = Boolean(updateStatus && !restartRequired && (updateStatus.update_available || updateStatus.state === "update_available"));
  const safeReleaseUrl = updateStatus?.release_url && isSafeExternalHttpsUrl(updateStatus.release_url) ? updateStatus.release_url : null;
  const updateConfigDirty = hasUnsavedUpdateConfig();
  const activeChannelLabel = saved.auto_update_channel === "main" ? "主干最新提交" : "正式发版";
  const updateErrorDetail = updateStatus?.state === "error" ? updateStatus.message || updateStatus.error || "检查或更新失败，请稍后重试。" : "";
  const canApplyUpdate = Boolean(
    updateAvailable && !busy && !updateBusy && !updateConfigDirty && !voiceDownloadActive && voiceModelActionBusy === null &&
      updateStatus?.state !== "updating" && !updateStatus?.dirty_working_tree && updateStatus?.can_auto_apply,
  );
  const relaunchDisabled = Boolean(busy || updateBusy || dirty || voiceDownloadActive || voiceModelActionBusy !== null);
  const draftMatchesSavedOrigin = Boolean(draft.gateway_url.trim()) && normalizeGatewayOrigin(draft.gateway_url) === normalizeGatewayOrigin(saved.gateway_url);
  const showSavedTokenBadge = saved.has_auth_token && draftMatchesSavedOrigin && !draft.clear_auth_token;

  return (
    <>
      <main className="content">
        <fieldset disabled={Boolean(busy)}>
          <section className="pref-group">
            <div className="pref-group-head">
              <h2>交互模式</h2>
              <span className={`conn-pill ${saved.gateway_url ? "ok" : "warn"}`}><i />{saved.gateway_url ? "服务已配置" : "未配置服务"}</span>
            </div>
            <div className="mode-cards" role="radiogroup" aria-label="交互模式">
              <button type="button" className={`mode-card ${isContinuous ? "active" : ""}`} aria-pressed={isContinuous} onClick={() => update({ work_mode: "continuous" })}>
                <span className="mode-name">连续语音模式</span>
                <span className="mode-desc">默认 · 执行与急停后保持麦克风待命，随时语音打断</span>
              </button>
              <button type="button" className={`mode-card ${!isContinuous ? "active" : ""}`} aria-pressed={!isContinuous} onClick={() => update({ work_mode: "step" })}>
                <span className="mode-name">单次收音模式</span>
                <span className="mode-desc">单轮发令并按需开麦，停止后自动关闭麦克风</span>
              </button>
            </div>
          </section>

          <section className="pref-group">
            <h2>语音与反馈</h2>
            <div className="pref-list">
              <SwitchRow
                title="本地离线语音"
                desc="使用 Qwen3-ASR 在本机离线识别中英双语语音，不占远端显卡"
                checked={voiceEnabled}
                onChange={(on) => {
                  if (!on) {
                    stopHotkeyRecording(true);
                    setDeleteConfirmModel(null);
                  }
                  update({ voice_channel: on ? "local" : "off" });
                }}
              />
              {voiceEnabled && (
                <>
                  <SelectRow
                    conditional title="本地语音模型" desc={describeLocalAsrModel(uiAsrModel)} ariaLabel="本地语音模型"
                    value={uiAsrModel} options={ASR_OPTIONS}
                    onChange={(v) => {
                      const nextModel = normalizeLocalAsrModel(v as LocalAsrModel);
                      setDeleteConfirmModel((p) => nextDeleteConfirmState(p, { type: "model_changed", model: nextModel }));
                      setVoiceModelFeedback(null);
                      update({ local_asr_model: nextModel });
                    }}
                  />

                  <div className="pref-row conditional voice-model-panel">
                    <div className="voice-model-head">
                      <div className="voice-model-status">
                        <span className={`pref-badge${voiceModelCard.statusTone === "ok" ? "" : ` ${voiceModelCard.statusTone}`}`}>{voiceModelCard.statusLabel}</span>
                        {voiceDownloadActive && activeVoiceDl?.asr_model && activeVoiceDl.asr_model !== uiAsrModel && (
                          <span className="voice-model-sub">正在下载 {getVoiceModelDisplayName(activeVoiceDl.asr_model)}…</span>
                        )}
                      </div>
                      <div className="voice-model-actions">
                        {voiceModelCard.needsDownload && !voiceDownloadActive && (
                          <>
                            {!selectedVoiceModelInfo?.installed && selectedVoiceModelInfo?.supports_source_select && (
                              <select className="pref-select voice-source-select" aria-label="模型下载源" value={voiceModelSource} disabled={Boolean(voiceModelActionBusy)} onChange={(e) => setVoiceModelSource(normalizeVoiceModelSource(e.target.value))}>
                                <option value="huggingface">HuggingFace</option>
                                <option value="modelscope">ModelScope 国内镜像</option>
                              </select>
                            )}
                            <ActionBtn className="btn primary voice-model-btn" darkSpinner disabled={Boolean(voiceModelActionBusy)} busy={voiceModelActionBusy === "download"} label={voiceModelCard.downloadButtonLabel} busyLabel="准备中…" onClick={() => void runVoiceModelAction("download")} />
                          </>
                        )}
                        {voiceModelCard.canDelete && !voiceDownloadActive && (
                          deleteConfirmModel === uiAsrModel ? (
                            <>
                              <ActionBtn
                                className="btn danger voice-model-btn" disabled={Boolean(voiceModelActionBusy)} busy={voiceModelActionBusy === "delete"} busyLabel="删除中…"
                                label={selectedVoiceModelInfo && selectedVoiceModelInfo.bytes_on_disk > 0 ? `确认删除 (释放 ${formatBytes(selectedVoiceModelInfo.bytes_on_disk)})` : "确认删除"}
                                onClick={() => void runVoiceModelAction("delete", uiAsrModel)}
                              />
                              <button type="button" className="btn subtle voice-model-btn" disabled={Boolean(voiceModelActionBusy)} onClick={() => setDeleteConfirmModel((p) => nextDeleteConfirmState(p, { type: "cancel" }))}>取消</button>
                            </>
                          ) : (
                            <button type="button" className="btn subtle voice-model-btn" disabled={Boolean(voiceModelActionBusy)} onClick={() => { setVoiceModelFeedback(null); setDeleteConfirmModel((p) => nextDeleteConfirmState(p, { type: "arm", model: uiAsrModel })); }}>
                              删除本地模型
                            </button>
                          )
                        )}
                      </div>
                    </div>
                    {voiceModelCard.installHint && <div className="pref-hint-warn">{voiceModelCard.installHint}</div>}
                    {voiceProgress.visible && activeVoiceDl && (
                      <div className="voice-progress-card" role="status" aria-live="polite">
                        <div className="voice-progress-head">
                          <span className="voice-progress-title">{getVoiceModelDisplayName(activeVoiceDl.asr_model || uiAsrModel)}</span>
                          <span className={`pref-badge pref-badge-rec${voiceProgress.tone === "ok" ? "" : ` ${voiceProgress.tone}`}`}>{voiceProgress.phaseLabel}</span>
                          {voiceProgress.active && (
                            <button type="button" className="btn subtle voice-cancel-btn" disabled={voiceModelActionBusy === "cancel" || activeVoiceDl.state === "cancelling"} onClick={() => void runVoiceModelAction("cancel")}>
                              {activeVoiceDl.state === "cancelling" || voiceModelActionBusy === "cancel" ? "正在取消…" : "取消下载"}
                            </button>
                          )}
                        </div>
                        {(voiceProgress.active || activeVoiceDl.state === "completed") && (
                          <div className="voice-progress-track" role="progressbar" aria-valuemin={0} aria-valuemax={100} aria-valuenow={voiceProgress.indeterminate ? undefined : voiceProgress.ariaPercent}>
                            <div className={`voice-progress-fill${voiceProgress.indeterminate ? " is-indeterminate" : ""}${activeVoiceDl.state === "completed" ? " is-ok" : ""}`} style={voiceProgress.indeterminate ? undefined : { width: `${voiceProgress.barPercent}%` }} />
                          </div>
                        )}
                        <div className="voice-progress-meta">
                          <span className={`voice-progress-summary${activeVoiceDl.state === "error" ? " is-error" : ""}`}>{voiceProgress.summaryLine}</span>
                          {voiceProgress.detailLine && <span className="voice-progress-file" title={voiceProgress.detailLine}>{voiceProgress.detailLine}</span>}
                        </div>
                      </div>
                    )}
                    {voiceModelFeedback && !(voiceModelFeedback.ok && voiceProgress.visible && activeVoiceDl?.state === "completed") && <FeedbackPill feedback={voiceModelFeedback} />}
                  </div>

                  <SwitchRow
                    className="conditional" title="语音按键" badge={hotkeyBadge?.text} badgeTone={hotkeyBadge?.tone}
                    desc="按一下开始语音，再按一下关闭" checked={draft.voice_hotkey_enabled}
                    onChange={(voice_hotkey_enabled) => { if (!voice_hotkey_enabled) stopHotkeyRecording(true); update({ voice_hotkey_enabled }); }}
                  />
                  {draft.voice_hotkey_enabled && (
                    <>
                      <div className="pref-row conditional hotkey-row">
                        <span className="pref-copy">
                          <span className="pref-title">绑定按键</span>
                          <span className="pref-desc">{recordingHotkey ? "请按任意单个按键（按 Esc 取消）" : hotkeyDirty ? "已更改，点击底部「保存」生效" : "点击右侧后按任意单个按键即可"}</span>
                          {captureHint && <span role="status" className={`hotkey-capture-hint ${captureHint.tone}`}>{captureHint.text}</span>}
                        </span>
                        <div className="hotkey-actions">
                          <button
                            ref={recorderBtnRef} type="button"
                            className={`hotkey-recorder${recordingHotkey ? " is-recording" : ""}${!draft.voice_hotkey ? " is-empty" : ""}`}
                            aria-pressed={recordingHotkey} data-recording={recordingHotkey ? "true" : "false"}
                            onClick={() => {
                              if (recordingHotkey) stopHotkeyRecording(true);
                              else if (!liveRef.current.busy) {
                                liveRef.current.pendingModifier = null;
                                liveRef.current.recordingHotkey = true;
                                setCaptureHint(null);
                                setRecordingPreview("");
                                setRecordingHotkey(true);
                                void window.myskyDesktop?.setHotkeyCapture?.(true).catch(() => {});
                              }
                            }}
                          >
                            {recordingHotkey ? (
                              <><span className="hotkey-recorder-live">{recordingPreview || "请按单个按键…"}</span><span className="hotkey-recorder-sub">Esc 取消</span></>
                            ) : (
                              <><span className="hotkey-kbd-group">{hotkeyDisplay ? <kbd className="hotkey-kbd">{hotkeyDisplay}</kbd> : <span className="hotkey-unbound">未绑定</span>}</span><span className="hotkey-recorder-sub">点击修改</span></>
                            )}
                          </button>
                          {draft.voice_hotkey !== defaultHotkey && (
                            <button type="button" className="btn subtle hotkey-reset" onClick={() => { stopHotkeyRecording(true); update({ voice_hotkey: defaultHotkey, voice_hotkey_enabled: true }); }}>
                              恢复默认
                            </button>
                          )}
                        </div>
                      </div>
                      {hotkeyRegisterFailed && <AlertRow tone="error" role="alert" text={hotkeyState?.error || "该按键可能已被系统或其他应用占用，请更换其他单键。"} />}
                    </>
                  )}

                  <SelectRow conditional title="降噪模式" desc={describeVoiceDenoiseMode(draft.voice_denoise_mode)} warn={audioStatus.denoiserWarning} ariaLabel="降噪模式" value={draft.voice_denoise_mode} options={DENOISE_OPTIONS} onChange={(v) => update({ voice_denoise_mode: v as VoiceDenoiseMode })} />
                  <SelectRow conditional title="收音灵敏度" desc={describeVoiceSensitivity(draft.voice_sensitivity)} ariaLabel="收音灵敏度" value={draft.voice_sensitivity} options={SENSITIVITY_OPTIONS} onChange={(v) => update({ voice_sensitivity: v as VoiceSensitivity })} />
                  {audioCapabilities && (
                    <div className="pref-row conditional">
                      <span className="pref-copy">
                        <span className="pref-title">语音检测与本地组件</span>
                        <span className="pref-desc">{audioStatus.asrHint || audioCapabilities.silero_vad_hint || `当前语音检测：${audioStatus.vadLabel}`}</span>
                      </span>
                      <span className={`pref-badge${audioStatus.vadReady ? "" : " warn"}`}>{audioStatus.vadLabel}</span>
                    </div>
                  )}
                  <SwitchRow className="conditional" title="说完自动发送" desc="关闭后转写文字会先填入输入框供确认" checked={draft.voice_auto_send} onChange={(voice_auto_send) => update({ voice_auto_send })} />
                  {draft.voice_auto_send && (
                    <SwitchRow className="conditional" title="边说边干" badge="★ 推荐" desc="说话过程中实时基于流式字幕抢先执行安全动作（高危操作仍需说完确认）；默认开启，可随时关闭" checked={draft.act_while_speaking} onChange={(act_while_speaking) => update({ act_while_speaking })} />
                  )}
                </>
              )}
              <SwitchRow title="语音播报结果" desc="朗读模型的提问与完成提示" checked={draft.voice_tts} onChange={(voice_tts) => update({ voice_tts })} />
            </div>
          </section>

          <section className="pref-group">
            <h2>安全与保护</h2>
            <div className="pref-list">
              <SelectRow title="运行策略" desc="控制高风险操作的确认与执行范围" value={draft.safety_mode} options={SAFETY_OPTIONS} onChange={(v) => update({ safety_mode: v as SafetyMode })} />
              {draft.safety_mode === "supervised" && (
                <div className="pref-row conditional">
                  <span className="pref-copy">
                    <span className="pref-title">高风险动作弹窗确认（已强制开启）</span>
                    <span className="pref-desc">敏感操作确认模式下始终拦截高风险点击、热键与破坏性输入；如需免确认请切换至「宽松自动执行」</span>
                  </span>
                  <span className="pref-badge">已启用</span>
                </div>
              )}
              <SwitchRow title="敏感窗口强制保护" desc="默认开启；开启后将拦截密码管理器、钥匙串及受保护窗口，避免自动操作或采集敏感画面" checked={draft.protect_sensitive_windows} onChange={(protect_sensitive_windows) => update({ protect_sensitive_windows })} />
              {!draft.protect_sensitive_windows && (
                <div className="pref-row pref-alert conditional" role="alert">
                  <span className="pref-alert-dot" aria-hidden="true" />
                  <span className="pref-alert-text">已关闭全部敏感窗口保护，MySky 将可在包括密码管理器与系统设置在内的任意窗口执行操作，请注意操作风险。</span>
                </div>
              )}
              <SwitchRow
                title="保护「系统设置」窗口"
                desc={draft.protect_sensitive_windows ? "默认开启；关闭后允许 MySky 自动操作 macOS / Windows 系统设置，同时仍默认保护密码窗口" : "已随「敏感窗口强制保护」总开关一并关闭，重新开启总开关后可单独控制"}
                checked={draft.protect_system_settings} disabled={!draft.protect_sensitive_windows}
                onChange={(protect_system_settings) => update({ protect_system_settings })}
              />
              <SwitchRow title="我动鼠标时自动暂停" desc="默认关闭；开启后，检测到移动鼠标将立即暂停并交还控制权" checked={draft.takeover_guard} onChange={(takeover_guard) => update({ takeover_guard })} />
              <SwitchRow title="本地录制会话轨迹" desc="仅写入结构化步骤类型与耗时到 .mysky/sessions/（0600 私有权限，不含文本与凭据）" checked={draft.record_session} onChange={(record_session) => update({ record_session })} />
            </div>
          </section>

          <section className="pref-group">
            <h2>版本与更新</h2>
            <div className="pref-list">
              <div className="pref-row">
                <span className="pref-copy">
                  <span className="pref-title-row">
                    <span className="pref-title">当前版本 {updateStatus ? formatUpdateVersion(updateStatus.current_version) : updateRes.loaded ? "未知版本" : "读取中"}</span>
                    {formatShortCommit(updateStatus?.current_commit) && <code className="update-commit">{formatShortCommit(updateStatus?.current_commit)}</code>}
                  </span>
                  <span className="pref-desc">发布时间：{updateStatus ? formatUpdateTimestamp(updateStatus.current_released_at) : updateRes.loaded ? "未知" : "读取中"} · 生效通道：{activeChannelLabel}</span>
                </span>
                <span className={`pref-badge${updateDesc.badgeTone === "ok" ? "" : ` ${updateDesc.badgeTone}`}`}>{updateDesc.badgeText}</span>
              </div>
              <SwitchRow title="自动检查新版本" desc="按设定周期在后台检查新版本并提示，不会未经确认自动安装更新" checked={draft.auto_update_enabled} onChange={(auto_update_enabled) => update({ auto_update_enabled })} />
              {draft.auto_update_enabled && (
                <SelectRow conditional title="检查周期" desc="控制后台定时检查新版本的频率，设为仅手动时不自动检查" ariaLabel="检查周期" value={String(draft.auto_update_interval_hours)} options={INTERVAL_OPTIONS} onChange={(v) => update({ auto_update_interval_hours: normalizeUpdateIntervalHours(Number(v)) })} />
              )}
              <SelectRow title="更新通道" desc="正式发版由维护者手动发布；主干通道可跟踪最新提交" ariaLabel="更新通道" value={draft.auto_update_channel} options={CHANNEL_OPTIONS} onChange={(v) => update({ auto_update_channel: normalizeUpdateChannel(v as UpdateChannel) })} />
              {updateConfigDirty && <AlertRow text={`更新检查配置有未保存的更改（当前生效通道：${activeChannelLabel}），请先点击底部「保存」后再检查或更新。`} />}
              {restartRequired && dirty && <AlertRow role="alert" text="当前存在未保存的设置更改，请先保存或还原后再重启生效，以免丢失修改。" />}
              {restartRequired && <AlertRow tone="ok" text={updateStatus?.latest_version || updateStatus?.latest_tag ? `已同步新版本 ${formatUpdateVersion(updateStatus.latest_version || updateStatus.latest_tag)}，重启 MySky 后即可生效。` : "新版本已同步完成，重启 MySky 后即可生效。"} />}
              {updateStatus?.dirty_working_tree && <AlertRow role="alert" text="检测到本地存在未提交改动，已阻止应用更新以免覆盖你的修改；请先提交或清理工作区后再更新。" />}
              {updateStatus?.busy_deferred && <AlertRow text="当前有任务正在执行，请等待任务结束后再点击下方「立即更新」。" />}
              {(updateAvailable || restartRequired) && (voiceDownloadActive || voiceModelActionBusy !== null) && <AlertRow text="语音模型正在下载或变更中，请等待完成或取消后再更新或重启。" />}
              {updateAvailable && !updateStatus?.dirty_working_tree && !updateStatus?.can_auto_apply && <AlertRow text={updateStatus?.message || "当前安装方式不支持一键更新，请查看更新日志手动升级。"} />}
              {updateErrorDetail && <AlertRow tone="error" role="alert" text={updateErrorDetail} />}

              <div className="pref-row update-panel">
                <div className="update-times">
                  <span>上次检查：{updateStatus ? (updateStatus.last_checked_at ? formatUpdateTimestamp(updateStatus.last_checked_at) : "尚未检查") : updateRes.loaded ? "未知" : "读取中"}</span>
                  {(updateStatus ? updateStatus.auto_update_enabled : draft.auto_update_enabled) && (updateStatus ? updateStatus.auto_update_interval_hours : draft.auto_update_interval_hours) > 0 && (
                    <span>下次后台检查：{updateStatus?.next_check_at ? formatUpdateTimestamp(updateStatus.next_check_at) : "未知"}</span>
                  )}
                </div>
                {updateAvailable && (
                  <div className="update-release-card">
                    <div className="update-release-head">
                      <strong>最新版本 {formatUpdateVersion(updateStatus?.latest_version || updateStatus?.latest_tag)}</strong>
                      {formatShortCommit(updateStatus?.latest_commit) && <code className="update-commit">{formatShortCommit(updateStatus?.latest_commit)}</code>}
                      <span className="update-release-time">发布时间：{formatUpdateTimestamp(updateStatus?.latest_released_at)}</span>
                    </div>
                    {updateStatus?.release_notes?.trim() && <div className="update-notes">{updateStatus.release_notes.trim()}</div>}
                  </div>
                )}
                <div className="update-actions">
                  {restartRequired && <ActionBtn className="btn primary" darkSpinner disabled={relaunchDisabled} busy={updateBusy === "relaunch"} label="立即重启生效" busyLabel="正在重启…" onClick={() => void relaunchForUpdate()} />}
                  {updateAvailable && <ActionBtn className="btn primary" darkSpinner disabled={!canApplyUpdate} busy={updateBusy === "apply" || updateStatus?.state === "updating"} label="立即更新" busyLabel="更新中…" onClick={() => void runUpdateRequest("apply")} />}
                  <ActionBtn className="btn" disabled={Boolean(busy || updateBusy || updateConfigDirty || updateStatus?.state === "checking" || updateStatus?.state === "updating")} busy={updateBusy === "check" || updateStatus?.state === "checking"} label="检查更新" busyLabel="检查中…" onClick={() => void runUpdateRequest("check")} />
                  {safeReleaseUrl && <button type="button" className="btn subtle" disabled={Boolean(busy) || updateBusy === "relaunch"} onClick={() => void openReleaseNotesUrl(safeReleaseUrl)}>查看更新日志</button>}
                  {updateFeedback && updateFeedback.text !== updateErrorDetail && <FeedbackPill feedback={updateFeedback} />}
                </div>
              </div>
            </div>
          </section>

          <section ref={devDrawerRef} className={`dev-drawer ${devOpen ? "open" : ""}`}>
            <button type="button" className="dev-summary" aria-expanded={devOpen} aria-controls="mysky-dev-body" onClick={() => setDevOpen((p) => !p)}>
              <svg className="dev-chevron" width="12" height="12" viewBox="0 0 12 12" fill="none" aria-hidden="true">
                <path d="M4.25 2.5 7.75 6l-3.5 3.5" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" />
              </svg>
              <span>开发者与连接配置</span>
            </button>
            <div id="mysky-dev-body" className="dev-collapse" aria-hidden={!devOpen}>
              <div className="dev-collapse-inner">
                <fieldset className="dev-fieldset" disabled={!devOpen || Boolean(busy)}>
                  <div className="dev-body">
                    <label className="field">
                      推理网关地址 (WebSocket，切换主机或降级协议时会自动清除旧令牌)
                      <input value={draft.gateway_url} placeholder="ws://127.0.0.1:8000/ws/session" onChange={(e) => update({ gateway_url: e.target.value })} />
                    </label>
                    <label className="field">
                      <span>
                        鉴权令牌 (Bearer Token)
                        {showSavedTokenBadge && <small>已保存</small>}
                        {draft.clear_auth_token && draftMatchesSavedOrigin && <small>保存后清除</small>}
                      </span>
                      <input
                        type="password" autoComplete="new-password" value={draft.gateway_auth_token}
                        placeholder={showSavedTokenBadge ? "留空保留当前同源令牌" : saved.has_auth_token && !draftMatchesSavedOrigin ? "目标网关已变更，如需鉴权请重新输入" : "无需鉴权可留空"}
                        onChange={(e) => update({ gateway_auth_token: e.target.value, clear_auth_token: false })}
                      />
                    </label>
                    <div className="probe-row">
                      <ActionBtn className="btn" busy={busy === "probe"} label="测试连接" busyLabel="检测中…" onClick={() => void probe()} />
                      {showSavedTokenBadge && <button type="button" className="btn subtle" onClick={() => update({ clear_auth_token: true, gateway_auth_token: "" })}>清除已存令牌</button>}
                      {probeMsg && <FeedbackPill feedback={probeMsg} />}
                    </div>
                    <div className="field-grid">
                      <label className="field">最大推帧速率 (FPS)<input type="number" step="0.5" min="0.5" max="15" value={draft.max_fps} onChange={(e) => update({ max_fps: e.target.value })} /></label>
                      <label className="field">单任务最大步数<input type="number" min="1" max="100" value={draft.max_steps} onChange={(e) => update({ max_steps: e.target.value })} /></label>
                    </div>
                    <label className={`field${!draft.protect_sensitive_windows ? " is-dimmed" : ""}`}>
                      <span>
                        受保护窗口关键词（英文逗号分隔）
                        {!draft.protect_sensitive_windows && <small className="field-warn">总开关已关闭，当前不生效</small>}
                      </span>
                      <input value={draft.protected_titles} disabled={!draft.protect_sensitive_windows} placeholder="1password, bitwarden, keychain" onChange={(e) => update({ protected_titles: e.target.value })} />
                    </label>
                  </div>
                </fieldset>
              </div>
            </div>
          </section>
        </fieldset>
      </main>

      <footer>
        <span key={notice ? `${notice.ok}-${notice.text}` : dirty ? "dirty" : "clean"} role="status" className={`footer-status ${notice ? `status-feedback ${notice.ok ? "ok" : "error"}` : dirty ? "is-dirty" : ""}`}>
          {notice && <i aria-hidden="true" />}
          <span>{notice?.text || (dirty ? "有未保存的更改" : "")}</span>
        </span>
        {dirty && <button className="btn subtle" type="button" disabled={Boolean(busy)} onClick={() => reset(saved)}>还原</button>}
        <ActionBtn className="btn primary" darkSpinner disabled={Boolean(busy) || !dirty} busy={busy === "save"} label="保存" busyLabel="保存中…" onClick={() => void save()} />
      </footer>
    </>
  );
}

export function SettingsApp() {
  const [loaded, setLoaded] = useState<{ http: string; uiToken: string; platform: string; settings: UiSettings } | null>(null);
  const [failed, setFailed] = useState(false);
  const [attempt, setAttempt] = useState(0);

  useEffect(() => {
    const controller = new AbortController();
    void (async () => {
      try {
        const shellCfg = await window.myskyDesktop?.getConfig();
        const fallback = resolveBrowserDaemonConfig();
        const http = (shellCfg?.daemonHttp || fallback.daemonHttp).replace(/\/+$/, "");
        const uiToken = shellCfg?.uiToken || fallback.uiToken;
        const platform = shellCfg?.platform || (typeof navigator !== "undefined" ? navigator.platform || "" : "");
        const res = await fetch(`${http}/api/settings`, { signal: controller.signal, headers: buildUiAuthHeaders(uiToken) });
        if (!res.ok) throw new Error(res.statusText);
        const settings = (await res.json()) as UiSettings;
        if (!controller.signal.aborted) setLoaded({ http, uiToken, platform, settings });
      } catch {
        if (!controller.signal.aborted) setFailed(true);
      }
    })();
    return () => controller.abort();
  }, [attempt]);

  return (
    <div className="settings-shell">
      <header>
        <span className="brand-mark">
          <svg width="16" height="16" viewBox="0 0 24 24" fill="none" aria-hidden="true">
            <circle cx="12" cy="12" r="8.4" stroke="currentColor" strokeWidth="1.9" />
            <circle cx="12" cy="12" r="2.8" fill="currentColor" />
          </svg>
        </span>
        <strong>MySky</strong>
        <span className="header-sub">偏好设置</span>
        <div className="window-controls">
          <button type="button" title="最小化" onClick={() => window.myskyDesktop?.minimizeSettings()}>—</button>
          <button type="button" title="关闭" onClick={() => window.myskyDesktop?.closeSettings()}>✕</button>
        </div>
      </header>
      {loaded ? (
        <SettingsEditor http={loaded.http} uiToken={loaded.uiToken} platform={loaded.platform} initial={loaded.settings} />
      ) : (
        <main className="loading">
          {failed ? (
            <>
              <p>无法读取本机配置，请确认 MySky 客户端服务已启动并已携带有效会话令牌。</p>
              <button type="button" className="btn" onClick={() => { setFailed(false); setAttempt((n) => n + 1); }}>重试</button>
            </>
          ) : (
            "正在读取设置…"
          )}
        </main>
      )}
    </div>
  );
}
