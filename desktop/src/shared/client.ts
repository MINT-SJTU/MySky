import type {
  AudioTranscriptEvent,
  ConfirmRequest,
  HudStatus,
  LocalAsrModel,
  NoticeItem,
  TraceEvent,
  UiSettings,
  VoiceChannel,
  VoiceRouteKind,
} from "./types";

export const UI_TOKEN_HEADER = "X-MySky-UI-Token";
export const WS_SUBPROTOCOL = "mysky.ui.v1";
export const WS_TICKET_PREFIX = "mysky-ticket.";
export const DEFAULT_AUDIO_PARTIAL_INTERVAL_MS = 450;
export const LOCAL_AUDIO_PARTIAL_INTERVAL_MS = 250;

const toWsUrl = (httpBase: string, wsPath: string): string => {
  const wsBase = httpBase.replace(/^http/, "ws").replace(/\/+$/, "");
  return wsBase ? `${wsBase}${wsPath}` : wsPath;
};

export function resolveBrowserDaemonConfig(): { daemonHttp: string; daemonWs: string; uiToken: string } {
  let daemonHttp = "";
  let uiToken = "";
  if (typeof window !== "undefined" && window.location) {
    const { protocol, origin, hash, pathname, search } = window.location;
    if ((protocol === "http:" || protocol === "https:") && origin && origin !== "null") daemonHttp = origin;
    if (typeof hash === "string" && hash.includes("token=")) {
      const fromHash = (new URLSearchParams(hash.replace(/^#/, "")).get("token") || "").trim();
      if (fromHash) {
        uiToken = fromHash;
        try {
          window.sessionStorage?.setItem("mysky_ui_token", fromHash);
          window.history?.replaceState?.(null, "", `${pathname || ""}${search || ""}`);
        } catch {}
      }
    }
    if (!uiToken) {
      try {
        uiToken = (window.sessionStorage?.getItem("mysky_ui_token") || "").trim();
      } catch {
        uiToken = "";
      }
    }
  }
  return { daemonHttp, daemonWs: toWsUrl(daemonHttp, "/ws/hud"), uiToken };
}

export const buildUiAuthHeaders = (uiToken: string, extra?: Record<string, string>): Record<string, string> =>
  uiToken ? { ...(extra || {}), [UI_TOKEN_HEADER]: uiToken } : { ...(extra || {}) };

export const buildWsProtocols = (ticket?: string): string[] => {
  const clean = (ticket || "").trim();
  return clean ? [WS_SUBPROTOCOL, `${WS_TICKET_PREFIX}${clean}`] : [WS_SUBPROTOCOL];
};

export async function requestWsTicket(httpBase: string, uiToken: string, scope: "hud" | "audio"): Promise<string> {
  const res = await fetch(`${httpBase.replace(/\/+$/, "")}/api/ws-ticket`, {
    method: "POST",
    headers: buildUiAuthHeaders(uiToken, { "Content-Type": "application/json" }),
    body: JSON.stringify({ scope }),
  });
  if (!res.ok) throw new Error(`ws_ticket_${res.status}`);
  const data = (await res.json()) as { ticket?: unknown };
  const ticket = typeof data.ticket === "string" ? data.ticket.trim() : "";
  if (!ticket) throw new Error("ws_ticket_empty");
  return ticket;
}

function openAuthedWs(
  httpBase: string,
  wsUrl: string,
  uiToken: string,
  scope: "hud" | "audio",
  isActive: () => boolean,
  onSocket: (ws: WebSocket) => void,
  onFail: () => void,
): void {
  if (!uiToken || !httpBase || typeof fetch !== "function") return onSocket(new WebSocket(wsUrl, buildWsProtocols()));
  void requestWsTicket(httpBase, uiToken, scope)
    .then((ticket) => {
      if (isActive()) onSocket(new WebSocket(wsUrl, buildWsProtocols(ticket)));
    })
    .catch(() => {
      if (isActive()) onFail();
    });
}

const safeCloseWs = (ws: WebSocket | null) => {
  if (!ws) return;
  try {
    ws.close();
  } catch {}
};

export interface HudClientCallbacks {
  onConnectionChange: (connected: boolean) => void;
  onSnapshot: (status: HudStatus, settings: UiSettings) => void;
  onStatus: (status: HudStatus) => void;
  onSettings: (settings: UiSettings) => void;
  onConfirmRequest: (req: ConfirmRequest | null, status?: HudStatus) => void;
  onConfirmResolved: (requestId: string, approved: boolean, status?: HudStatus) => void;
  onNotice: (item: NoticeItem) => void;
  onToggleVoice?: () => void;
  onTraceEvent?: (event: TraceEvent) => void;
  onTraceCleared?: () => void;
}

export interface AudioUtteranceMeta {
  originRunId?: number | null;
  stopEpoch?: number;
  isStop?: boolean;
  stopHandled?: boolean;
  isAmbiguousStopPreview?: boolean;
  isAmbiguousStopDraft?: boolean;
  isShortActiveDraft?: boolean;
  isFiller?: boolean;
  isIdleNoise?: boolean;
  voiceRoute?: VoiceRouteKind;
}

export interface VoiceCommandMeta {
  stopEpoch?: number;
  utteranceId?: string;
  audioSessionId?: string;
  originRunId?: number | null;
}

export interface AudioFinalPayload {
  text: string;
  isStop: boolean;
  stopHandled?: boolean;
  isAmbiguousStopDraft?: boolean;
  isShortActiveDraft?: boolean;
  isFiller?: boolean;
  isIdleNoise?: boolean;
  stopPreviewConflict?: boolean;
  voiceRoute?: VoiceRouteKind;
  mergedVoiceRoute?: VoiceRouteKind;
  mergedIsShortActiveDraft?: boolean;
  mergedIsAmbiguousStopDraft?: boolean;
  suppressed?: boolean;
  bytes?: number;
  voicedMs?: number;
  chunkTruncated?: boolean;
  chunkReason?: string;
  chunkIndex?: number;
  utteranceId?: string;
  audioIncomplete?: boolean;
  originRunId?: number | null;
  stopEpoch?: number;
  audioSessionId?: string;
  staleAfterStop?: boolean;
  error?: string;
}

export interface AudioCloseInfo {
  timedOut?: boolean;
  hadUnfinalizedSpeech?: boolean;
}

export type AudioErrorSource = "audio.error" | "transcript.error";
export interface AudioStreamOpenOptions {
  expectedVoiceChannel?: VoiceChannel;
  expectedLocalAsrModel?: LocalAsrModel;
}

export interface AudioStreamCallbacks {
  onReady: () => void;
  onSpeechStart: (isBargeIn: boolean, utteranceId?: string, meta?: AudioUtteranceMeta) => void;
  onPartial: (text: string, utteranceId?: string, audioIncomplete?: boolean, voicedMs?: number, meta?: AudioUtteranceMeta) => void;
  onFinal: (payload: AudioFinalPayload) => void;
  onFlushed?: (info: { hadUnfinalizedSpeech: boolean }) => void;
  onBackpressureDrop?: () => void;
  onBackpressureRecovered?: () => void;
  onUnavailable: (detail: string, source?: AudioErrorSource) => void;
  onClose: (info?: AudioCloseInfo) => void;
}

const VALID_VOICE_ROUTES = new Set<VoiceRouteKind>(["stop", "ambiguous_stop_preview", "draft", "filler", "idle_noise", "command"]);
const WIRE_META_BOOLS: readonly [string, keyof AudioUtteranceMeta][] = [
  ["is_stop", "isStop"],
  ["stop_handled", "stopHandled"],
  ["is_ambiguous_stop_preview", "isAmbiguousStopPreview"],
  ["is_ambiguous_stop_draft", "isAmbiguousStopDraft"],
  ["is_short_active_draft", "isShortActiveDraft"],
  ["is_filler", "isFiller"],
  ["is_idle_noise", "isIdleNoise"],
];
const parseVoiceRoute = (raw: unknown): VoiceRouteKind | undefined =>
  typeof raw === "string" && VALID_VOICE_ROUTES.has(raw as VoiceRouteKind) ? (raw as VoiceRouteKind) : undefined;
const parseNonNegNumber = (raw: unknown): number | undefined => (typeof raw === "number" && Number.isFinite(raw) && raw >= 0 ? raw : undefined);
const parseNonNegInt = (raw: unknown): number | undefined => (typeof raw === "number" && Number.isInteger(raw) && raw >= 0 ? raw : undefined);
const parseJsonObject = (raw: unknown): Record<string, unknown> | null => {
  if (typeof raw !== "string") return null;
  try {
    const parsed = JSON.parse(raw);
    return parsed && typeof parsed === "object" ? (parsed as Record<string, unknown>) : null;
  } catch {
    return null;
  }
};
const pcm16HasSpeechEnergy = (buf: ArrayBuffer): boolean => {
  if (buf.byteLength < 2) return false;
  const view = new Int16Array(buf, 0, Math.floor(buf.byteLength / 2));
  if (!view.length) return false;
  let sumSq = 0;
  for (let i = 0; i < view.length; i += 1) {
    const s = view[i] / 32768;
    sumSq += s * s;
  }
  return Math.sqrt(sumSq / view.length) >= 0.008;
};

function parseUtteranceMeta(msg: Record<string, unknown>, includeCls: boolean): AudioUtteranceMeta | undefined {
  const meta: AudioUtteranceMeta = {};
  let populated = false;
  if (Object.prototype.hasOwnProperty.call(msg, "origin_run_id")) {
    meta.originRunId = typeof msg.origin_run_id === "number" && Number.isInteger(msg.origin_run_id) ? msg.origin_run_id : null;
    populated = true;
  }
  const stopEpoch = parseNonNegInt(msg.stop_epoch);
  if (stopEpoch !== undefined) {
    meta.stopEpoch = stopEpoch;
    populated = true;
  }
  if (includeCls) {
    for (const [wk, pk] of WIRE_META_BOOLS) {
      if (typeof msg[wk] === "boolean") {
        (meta as Record<string, unknown>)[pk] = msg[wk];
        populated = true;
      }
    }
    const route = parseVoiceRoute(msg.voice_route);
    if (route) {
      meta.voiceRoute = route;
      populated = true;
    }
  }
  return populated ? meta : undefined;
}

let audioStreamInstanceSeq = 0;

export class AudioStreamHandle {
  private ws: WebSocket | null = null;
  private disposed = false;
  private backpressureActive = false;
  private droppedSpeechUnderBackpressure = false;
  private supportsFlushAck = false;
  private audioSessionId: string;
  private readonly openUtteranceIds = new Set<string>();
  private drainTimer: number | null = null;
  private drainPromise: Promise<void> | null = null;
  private drainResolve: (() => void) | null = null;
  private readonly httpBase: string;
  private readonly wsUrl: string;
  private readonly cb: AudioStreamCallbacks;
  private readonly uiToken: string;

  constructor(httpBase: string, wsUrl: string, cb: AudioStreamCallbacks, uiToken = "") {
    this.httpBase = httpBase;
    this.wsUrl = wsUrl;
    this.cb = cb;
    this.uiToken = uiToken;
    this.audioSessionId = `hud-as-${Date.now().toString(36)}-${++audioStreamInstanceSeq}`;
    openAuthedWs(this.httpBase, this.wsUrl, this.uiToken, "audio", () => !this.disposed, (ws) => this.attachSocket(ws), () => {
      this.cb.onUnavailable("语音通道鉴权失败");
      this.cb.onClose();
    });
  }

  getSessionId(): string {
    return this.audioSessionId;
  }

  private attachSocket(ws: WebSocket): void {
    ws.binaryType = "arraybuffer";
    this.backpressureActive = this.droppedSpeechUnderBackpressure = this.supportsFlushAck = false;
    this.openUtteranceIds.clear();
    this.ws = ws;

    ws.onmessage = (ev) => {
      if (this.disposed) return;
      const msg = parseJsonObject(ev.data);
      if (!msg) return;
      const mtype = String(msg.type || "");
      const rawUid = msg.utterance_id;
      const utteranceId = typeof rawUid === "number" || typeof rawUid === "string" ? String(rawUid).trim() || undefined : undefined;

      if (mtype === "audio.ready") {
        this.supportsFlushAck = msg.flush_ack === true || msg.asr_mode === "local";
        if (typeof msg.audio_session_id === "string" && msg.audio_session_id.trim()) {
          this.audioSessionId = msg.audio_session_id.trim().slice(0, 64);
        }
        this.cb.onReady();
      } else if (mtype === "audio.flushed") {
        if (this.drainTimer !== null) {
          const hadUnfinalizedSpeech = this.openUtteranceIds.size > 0;
          this.closeImmediate({ deferResolveDrain: true });
          try {
            this.cb.onFlushed?.({ hadUnfinalizedSpeech });
          } finally {
            this.resolveDrainWaiters();
          }
        }
      } else if (mtype === "speech_start" || mtype === "barge_in") {
        if (utteranceId) this.openUtteranceIds.add(utteranceId);
        this.cb.onSpeechStart(mtype === "barge_in", utteranceId, parseUtteranceMeta(msg, false));
      } else if (mtype === "transcript.partial") {
        if (utteranceId) this.openUtteranceIds.add(utteranceId);
        const text = String(msg.text || "").trim();
        if (text) this.cb.onPartial(text, utteranceId, Boolean(msg.audio_incomplete), parseNonNegNumber(msg.voiced_ms), parseUtteranceMeta(msg, true));
      } else if (mtype === "transcript.final") {
        const f = msg as Partial<AudioTranscriptEvent>;
        const chunkTruncated = Boolean(f.chunk_truncated);
        if (!chunkTruncated && utteranceId) this.openUtteranceIds.delete(utteranceId);
        const shouldClose = this.drainTimer !== null && !chunkTruncated && !this.supportsFlushAck && this.openUtteranceIds.size === 0;
        const p = parseUtteranceMeta(msg, true);
        const mergedRoute = parseVoiceRoute(f.merged_voice_route);
        try {
          this.cb.onFinal({
            text: String(f.text || "").trim(),
            isStop: Boolean(f.is_stop),
            ...(p?.stopHandled !== undefined ? { stopHandled: p.stopHandled } : {}),
            ...(p?.isAmbiguousStopDraft !== undefined ? { isAmbiguousStopDraft: p.isAmbiguousStopDraft } : {}),
            ...(p?.isShortActiveDraft !== undefined ? { isShortActiveDraft: p.isShortActiveDraft } : {}),
            ...(p?.isFiller !== undefined ? { isFiller: p.isFiller } : {}),
            ...(p?.isIdleNoise !== undefined ? { isIdleNoise: p.isIdleNoise } : {}),
            ...(typeof f.stop_preview_conflict === "boolean" ? { stopPreviewConflict: f.stop_preview_conflict } : {}),
            ...(p?.voiceRoute ? { voiceRoute: p.voiceRoute } : {}),
            ...(mergedRoute ? { mergedVoiceRoute: mergedRoute } : {}),
            ...(typeof f.merged_is_short_active_draft === "boolean" ? { mergedIsShortActiveDraft: f.merged_is_short_active_draft } : {}),
            ...(typeof f.merged_is_ambiguous_stop_draft === "boolean" ? { mergedIsAmbiguousStopDraft: f.merged_is_ambiguous_stop_draft } : {}),
            suppressed: typeof f.suppressed === "boolean" ? f.suppressed : undefined,
            bytes: typeof f.bytes === "number" ? f.bytes : undefined,
            voicedMs: parseNonNegNumber(f.voiced_ms),
            chunkTruncated,
            chunkReason: typeof f.reason === "string" ? f.reason : undefined,
            chunkIndex: typeof f.chunk_index === "number" ? f.chunk_index : undefined,
            utteranceId,
            audioIncomplete: Boolean(f.audio_incomplete),
            originRunId: p?.originRunId,
            stopEpoch: p?.stopEpoch,
            audioSessionId: this.audioSessionId,
            staleAfterStop: Boolean(f.stale_after_stop),
            error: typeof f.error === "string" && f.error.trim() ? f.error.trim() : undefined,
          });
        } finally {
          if (shouldClose && this.drainTimer !== null) this.closeImmediate();
        }
      } else if (mtype === "audio.error" || mtype === "transcript.error") {
        if (mtype === "transcript.error" && utteranceId) this.openUtteranceIds.delete(utteranceId);
        try {
          this.cb.onUnavailable(String(msg.detail || "语音识别通道异常"), mtype === "transcript.error" ? "transcript.error" : "audio.error");
        } finally {
          if (this.drainTimer !== null) this.closeImmediate();
        }
      }
    };

    ws.onclose = () => {
      const hadUnfinalizedSpeech = this.openUtteranceIds.size > 0;
      this.clearDrainTimer();
      this.backpressureActive = this.droppedSpeechUnderBackpressure = false;
      this.openUtteranceIds.clear();
      this.ws = null;
      try {
        if (!this.disposed) this.cb.onClose({ timedOut: false, hadUnfinalizedSpeech });
      } finally {
        this.resolveDrainWaiters();
      }
    };
  }

  private resolveDrainWaiters(): void {
    const resolve = this.drainResolve;
    this.drainResolve = this.drainPromise = null;
    resolve?.();
  }

  private clearDrainTimer(): void {
    if (this.drainTimer !== null) {
      window.clearTimeout(this.drainTimer);
      this.drainTimer = null;
    }
  }

  setActive(active: boolean, ttsActive?: boolean, partialIntervalMs: number = DEFAULT_AUDIO_PARTIAL_INTERVAL_MS): void {
    if (this.ws?.readyState !== WebSocket.OPEN) return;
    const payload: Record<string, unknown> = { type: "state", active: Boolean(active) };
    if (ttsActive !== undefined) payload.tts_active = Boolean(ttsActive);
    if (Number.isFinite(partialIntervalMs) && partialIntervalMs >= 0) payload.partial_interval_ms = Math.round(partialIntervalMs);
    this.ws.send(JSON.stringify(payload));
  }

  sendPcm(buf: ArrayBuffer): boolean {
    if (this.ws?.readyState !== WebSocket.OPEN) return false;
    if (this.ws.bufferedAmount > 256 * 1024) {
      if (pcm16HasSpeechEnergy(buf)) this.droppedSpeechUnderBackpressure = true;
      if (!this.backpressureActive) {
        this.backpressureActive = true;
        this.cb.onBackpressureDrop?.();
      }
      return true;
    }
    try {
      if (this.backpressureActive) {
        const speechDropped = this.droppedSpeechUnderBackpressure;
        this.backpressureActive = this.droppedSpeechUnderBackpressure = false;
        this.openUtteranceIds.clear();
        this.ws.send(JSON.stringify(speechDropped ? { type: "reset", speech_dropped: true } : { type: "reset" }));
        this.cb.onBackpressureRecovered?.();
      }
      this.ws.send(buf);
      return true;
    } catch {
      return false;
    }
  }

  hasPendingDrain(): boolean {
    return this.drainTimer !== null && !this.disposed && (this.supportsFlushAck || this.openUtteranceIds.size > 0);
  }
  hasUnfinalizedSpeech(): boolean {
    return this.openUtteranceIds.size > 0;
  }
  whenDrained(): Promise<void> {
    return this.drainPromise ?? Promise.resolve();
  }
  flush(opts?: { ack?: boolean }): void {
    if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify(opts?.ack ? { type: "flush", ack: true } : { type: "flush" }));
  }

  close(opts?: { graceful?: boolean; drainTimeoutMs?: number }): boolean {
    if (!opts?.graceful || this.ws?.readyState !== WebSocket.OPEN || this.disposed) {
      this.closeImmediate();
      return false;
    }
    this.flush({ ack: true });
    this.clearDrainTimer();
    this.drainPromise ??= new Promise<void>((resolve) => {
      this.drainResolve = resolve;
    });
    this.drainTimer = window.setTimeout(() => {
      if (this.disposed) return;
      const hadUnfinalizedSpeech = this.openUtteranceIds.size > 0;
      this.closeImmediate({ deferResolveDrain: true });
      try {
        this.cb.onClose({ timedOut: true, hadUnfinalizedSpeech });
      } finally {
        this.resolveDrainWaiters();
      }
    }, opts.drainTimeoutMs ?? 1200);
    return true;
  }

  closeImmediate(opts?: { deferResolveDrain?: boolean }): void {
    this.disposed = true;
    this.clearDrainTimer();
    this.openUtteranceIds.clear();
    safeCloseWs(this.ws);
    this.ws = null;
    if (!opts?.deferResolveDrain) this.resolveDrainWaiters();
  }
}

export interface HudClientOptions {
  observer?: boolean;
}

export class MySkyHudClient {
  private ws: WebSocket | null = null;
  private reconnectTimer: number | null = null;
  private heartbeatTimer: number | null = null;
  private closed = false;
  private connectSeq = 0;
  private noticeSeq = 0;
  private readonly httpBase: string;
  private readonly cb: HudClientCallbacks;
  private readonly uiToken: string;
  private readonly wsUrl: string;

  constructor(httpBase: string, wsUrl: string, cb: HudClientCallbacks, uiToken = "", options: HudClientOptions = {}) {
    this.httpBase = httpBase;
    this.cb = cb;
    this.uiToken = uiToken;
    this.wsUrl = options.observer ? `${wsUrl}${wsUrl.includes("?") ? "&" : "?"}role=observer` : wsUrl;
  }

  connect(): void {
    this.closed = false;
    this.openSocket();
  }
  disconnect(): void {
    this.closed = true;
    this.connectSeq += 1;
    this.clearTimers();
    safeCloseWs(this.ws);
    this.ws = null;
  }

  private clearTimers(): void {
    if (this.reconnectTimer !== null) {
      window.clearTimeout(this.reconnectTimer);
      this.reconnectTimer = null;
    }
    if (this.heartbeatTimer !== null) {
      window.clearInterval(this.heartbeatTimer);
      this.heartbeatTimer = null;
    }
  }
  private scheduleReconnect(): void {
    if (this.closed) return;
    if (this.reconnectTimer !== null) window.clearTimeout(this.reconnectTimer);
    this.reconnectTimer = window.setTimeout(() => this.openSocket(), 1500);
  }
  private openSocket(): void {
    if (this.closed) return;
    const seq = ++this.connectSeq;
    openAuthedWs(this.httpBase, this.wsUrl, this.uiToken, "hud", () => !this.closed && seq === this.connectSeq, (ws) => this.attachSocket(ws, seq), () => {
      this.cb.onConnectionChange(false);
      this.scheduleReconnect();
    });
  }

  private attachSocket(ws: WebSocket, seq: number): void {
    this.ws = ws;
    ws.onopen = () => {
      if (this.closed || seq !== this.connectSeq) return;
      this.cb.onConnectionChange(true);
      this.clearTimers();
      if (typeof window.setInterval === "function") {
        this.heartbeatTimer = window.setInterval(() => {
          if (this.ws?.readyState === WebSocket.OPEN) this.ws.send(JSON.stringify({ type: "ping" }));
        }, 15000);
      }
    };
    ws.onmessage = (ev) => {
      const msg = parseJsonObject(ev.data);
      if (!msg) return;
      const mtype = String(msg.type || "");
      const st = msg.status && typeof msg.status === "object" ? (msg.status as HudStatus) : undefined;
      if (mtype === "snapshot") {
        const cfg = msg.settings as UiSettings | undefined;
        if (st && cfg) {
          this.cb.onSnapshot(st, cfg);
          if (st.confirmation) this.cb.onConfirmRequest(st.confirmation);
        }
      } else if (mtype === "status") {
        if (st) this.cb.onStatus(st);
      } else if (mtype === "settings.updated") {
        if (msg.settings && typeof msg.settings === "object") this.cb.onSettings(msg.settings as UiSettings);
      } else if (mtype === "confirm.request") {
        const requestId = String(msg.request_id || "").trim();
        if (requestId) this.cb.onConfirmRequest({ request_id: requestId, describe: String(msg.describe || ""), reason: String(msg.reason || "") }, st);
        else if (st) this.cb.onStatus(st);
      } else if (mtype === "confirm.resolved") {
        this.cb.onConfirmResolved(String(msg.request_id || ""), Boolean(msg.approved), st);
      } else if (mtype === "notice") {
        const rk = String(msg.kind || "action");
        const kind: NoticeItem["kind"] = rk === "ask" || rk === "done" || rk === "error" ? rk : "action";
        this.cb.onNotice({
          id: `n-${++this.noticeSeq}`,
          kind,
          text: String(msg.text || ""),
          ok: msg.ok === undefined ? undefined : Boolean(msg.ok),
          step: typeof msg.step === "number" ? msg.step : undefined,
          ...(msg.speculative === true ? { speculative: true } : {}),
        });
      } else if (mtype === "hotkey.toggle_voice") {
        this.cb.onToggleVoice?.();
      } else if (mtype === "trace.event") {
        if (msg.event && typeof msg.event === "object") this.cb.onTraceEvent?.(msg.event as TraceEvent);
      } else if (mtype === "trace.cleared") {
        this.cb.onTraceCleared?.();
      }
    };
    ws.onclose = () => {
      if (seq !== this.connectSeq) return;
      this.cb.onConnectionChange(false);
      this.clearTimers();
      this.ws = null;
      this.scheduleReconnect();
    };
    ws.onerror = () => {};
  }

  private sendJson(payload: Record<string, unknown>, voiceMeta?: VoiceCommandMeta): boolean {
    if (this.ws?.readyState !== WebSocket.OPEN) return false;
    if (voiceMeta) {
      const ep = parseNonNegInt(voiceMeta.stopEpoch);
      if (ep !== undefined) payload.stop_epoch = ep;
      const uid = (voiceMeta.utteranceId || "").trim().slice(0, 64);
      if (uid) payload.utterance_id = uid;
      const sid = (voiceMeta.audioSessionId || "").trim().slice(0, 64);
      if (sid) payload.audio_session_id = sid;
      if (typeof voiceMeta.originRunId === "number" && Number.isInteger(voiceMeta.originRunId)) payload.origin_run_id = voiceMeta.originRunId;
    }
    try {
      this.ws.send(JSON.stringify(payload));
      return true;
    } catch {
      return false;
    }
  }

  isConnected(): boolean {
    return this.ws?.readyState === WebSocket.OPEN;
  }
  startGoal(goal: string, clientReqId?: string, voiceMeta?: VoiceCommandMeta): boolean {
    const clean = goal.trim();
    if (!clean) return false;
    return this.sendJson(clientReqId ? { type: "task.start", goal: clean, client_req_id: clientReqId } : { type: "task.start", goal: clean }, voiceMeta);
  }
  steerGoal(text: string, voiceMeta?: VoiceCommandMeta): boolean {
    const clean = text.trim();
    return clean ? this.sendJson({ type: "task.steer", text: clean }, voiceMeta) : false;
  }
  partialSteer(text: string, utteranceId?: string, stopEpoch?: number, audioSessionId?: string): boolean {
    const clean = text.trim();
    return clean ? this.sendJson({ type: "task.partial_steer", text: clean }, { utteranceId, stopEpoch, audioSessionId }) : false;
  }
  bargeIn(voiceMeta?: VoiceCommandMeta): boolean {
    return this.sendJson({ type: "task.barge_in" }, voiceMeta);
  }
  holdBargeIn(runId: number | null | undefined, reason: "speech" | "error" | "draft" = "error", voiceMeta?: VoiceCommandMeta): boolean {
    return typeof runId === "number" && Number.isInteger(runId)
      ? this.sendJson({ type: "task.barge_in_hold", reason, run_id: runId }, voiceMeta)
      : false;
  }
  resumeAfterBargeIn(): boolean {
    return this.sendJson({ type: "task.resume" });
  }
  stopGoal(reason = "stopped_by_user", opts?: { cancelReqId?: string }): boolean {
    const sent = this.sendJson(opts?.cancelReqId ? { type: "task.stop", reason, cancel_req_id: opts.cancelReqId } : { type: "task.stop", reason });
    if (!sent && !opts?.cancelReqId && this.httpBase && typeof fetch === "function") {
      void fetch(`${this.httpBase.replace(/\/+$/, "")}/api/stop`, { method: "POST", headers: buildUiAuthHeaders(this.uiToken) }).catch(() => undefined);
    }
    return sent;
  }
  replyConfirm(requestId: string, approved: boolean): boolean {
    const cleanId = (requestId || "").trim();
    return cleanId && typeof approved === "boolean" ? this.sendJson({ type: "confirm.reply", request_id: cleanId, approved }) : false;
  }
  setRecording(enabled: boolean): boolean {
    return this.sendJson({ type: "recording.set", enabled: Boolean(enabled) });
  }
  openAudioStream(callbacks: AudioStreamCallbacks, opts?: AudioStreamOpenOptions): AudioStreamHandle {
    const params = new URLSearchParams();
    if (opts?.expectedVoiceChannel) params.set("expected_voice_channel", opts.expectedVoiceChannel);
    if (opts?.expectedLocalAsrModel) params.set("expected_local_asr_model", opts.expectedLocalAsrModel);
    const qs = params.toString();
    return new AudioStreamHandle(this.httpBase, `${toWsUrl(this.httpBase, "/ws/hud-audio")}${qs ? `?${qs}` : ""}`, callbacks, this.uiToken);
  }
}
