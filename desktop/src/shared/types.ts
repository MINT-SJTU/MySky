export type WorkMode = "continuous" | "step";
export type VoiceChannel = "local" | "off";
export type LocalAsrModel = "qwen3_asr_06b" | "qwen3_asr_17b" | "firered_asr2";
export const DEFAULT_LOCAL_ASR_MODEL: LocalAsrModel = "qwen3_asr_06b";

export function normalizeLocalAsrModel(raw: unknown): LocalAsrModel {
  if (raw === "qwen3_asr_17b") return "qwen3_asr_17b";
  if (raw === "firered_asr2") return "firered_asr2";
  return DEFAULT_LOCAL_ASR_MODEL;
}
export type VoiceDenoiseMode = "off" | "balanced" | "neural";
export type VoiceSensitivity = "high" | "balanced" | "strict";
export type VadBackendKind = "silero" | "fire_red" | "energy";
export type SafetyMode = "supervised" | "guide" | "autonomous";
export type EngineState = "idle" | "running" | "waiting_user";
export type ActionFormat = "skydive_17" | "json";
export type UpdateChannel = "release" | "main";
export type UpdateIntervalHours = 0 | 6 | 12 | 24;
export type UpdateStateKind =
  | "idle"
  | "checking"
  | "up_to_date"
  | "update_available"
  | "updating"
  | "restart_required"
  | "error";

export interface UpdateStatusSnapshot {
  state: UpdateStateKind;
  repo: string;
  channel: UpdateChannel;
  auto_update_enabled: boolean;
  auto_update_interval_hours: UpdateIntervalHours;
  current_version: string;
  current_commit: string;
  current_released_at: string | null;
  latest_version: string | null;
  latest_tag: string | null;
  latest_commit: string | null;
  latest_released_at: string | null;
  release_notes: string;
  release_url: string | null;
  update_available: boolean;
  restart_required: boolean;
  can_auto_apply: boolean;
  dirty_working_tree: boolean;
  busy_deferred: boolean;
  last_checked_at: string | null;
  next_check_at: string | null;
  last_updated_at: string | null;
  message: string;
  error: string;
}

export interface AudioCapabilities {
  apple_silicon?: boolean;
  mlx_audio_installed?: boolean;
  sherpa_onnx_installed: boolean;
  qwen3_torch_installed?: boolean;
  cuda_available?: boolean;
  local_asr_model?: LocalAsrModel;
  local_asr_engine?: string;
  local_asr_ready: boolean;
  silero_vad_ready: boolean;
  neural_vad_ready: boolean;
  gtcrn_denoiser_ready: boolean;
  vad_backend: VadBackendKind;
  silero_vad_hint?: string;
  gtcrn_denoiser_hint?: string;
  local_asr_hint?: string;
}

export type VoiceModelDownloadSource = "huggingface" | "modelscope";
export type VoiceModelEngine = "mlx" | "sherpa_onnx" | "torch" | "unsupported";
export type VoiceModelDownloadStateKind =
  | "idle"
  | "downloading"
  | "extracting"
  | "verifying"
  | "cancelling"
  | "completed"
  | "cancelled"
  | "error";

export interface LocalVoiceModelInfo {
  id: LocalAsrModel;
  engine: VoiceModelEngine;
  installed: boolean;
  installable: boolean;
  install_hint?: string;
  bytes_on_disk: number;
  supports_source_select: boolean;
}

export interface VoiceModelDownloadSnapshot {
  state: VoiceModelDownloadStateKind;
  asr_model: LocalAsrModel | null;
  source: VoiceModelDownloadSource | null;
  phase: string;
  percent: number | null;
  indeterminate: boolean;
  downloaded_bytes: number;
  total_bytes: number | null;
  file_index: number;
  file_count: number;
  current_file: string;
  speed_bps: number;
  message: string;
  error: string;
}

export interface VoiceModelsOverview {
  ok: boolean;
  selected_model: LocalAsrModel;
  models: LocalVoiceModelInfo[];
  silero_vad_ready: boolean;
  gtcrn_denoiser_ready: boolean;
  download: VoiceModelDownloadSnapshot;
  audio_capabilities?: AudioCapabilities;
}

export interface ConfirmRequest {
  request_id: string;
  describe: string;
  reason: string;
}

export interface HudStatus {
  state: EngineState;
  active: boolean;
  goal: string;
  step: number;
  runtime: "desktop" | "virtual";
  gateway_url: string;
  work_mode: WorkMode;
  barge_in?: boolean;
  streaming_init?: boolean;
  stop_epoch?: number;
  confirmation: ConfirmRequest | null;
  run_id?: number;
  last_completed_run_id?: number | null;
  status_seq?: number;
  client_req_id?: string | null;
  voice_model_downloading?: boolean;
  readonly action_format?: ActionFormat;
  readonly video_stream_fps?: number;
  readonly act_while_speaking?: boolean;
}

export interface UiSettings {
  work_mode: WorkMode;
  voice_channel: VoiceChannel;
  local_asr_model?: LocalAsrModel;
  voice_hotkey_enabled?: boolean;
  voice_hotkey?: string;
  voice_denoise_mode: VoiceDenoiseMode;
  voice_sensitivity: VoiceSensitivity;
  voice_auto_send: boolean;
  act_while_speaking?: boolean;
  voice_tts: boolean;
  safety_mode: SafetyMode;
  protect_sensitive_windows: boolean;
  protect_system_settings: boolean;
  takeover_guard: boolean;
  use_ax_tree: boolean;
  record_session: boolean;
  gateway_url: string;
  has_auth_token: boolean;
  max_fps: number;
  max_steps: number;
  protected_titles: string[];
  auto_update_enabled?: boolean;
  auto_update_interval_hours?: UpdateIntervalHours;
  auto_update_channel?: UpdateChannel;
  revision: number;
}

export interface UiSettingsPatch {
  expected_revision: number;
  expected_gateway_url?: string;
  work_mode?: WorkMode;
  voice_channel?: VoiceChannel;
  local_asr_model?: LocalAsrModel;
  voice_hotkey_enabled?: boolean;
  voice_hotkey?: string;
  voice_denoise_mode?: VoiceDenoiseMode;
  voice_sensitivity?: VoiceSensitivity;
  voice_auto_send?: boolean;
  act_while_speaking?: boolean;
  voice_tts?: boolean;
  safety_mode?: SafetyMode;
  protect_sensitive_windows?: boolean;
  protect_system_settings?: boolean;
  takeover_guard?: boolean;
  use_ax_tree?: boolean;
  record_session?: boolean;
  gateway_url?: string;
  gateway_auth_token?: string;
  clear_auth_token?: boolean;
  max_fps?: number;
  max_steps?: number;
  protected_titles?: string[];
  auto_update_enabled?: boolean;
  auto_update_interval_hours?: UpdateIntervalHours;
  auto_update_channel?: UpdateChannel;
}

export interface GatewayProbeResult {
  ok: boolean;
  latency_ms?: number;
  protocol?: string;
  provider?: string;
  model?: string;
  duplex_profile?: string;
  duplex_streaming?: boolean;
  live_steering?: boolean;
  readonly action_format?: ActionFormat;
  readonly video_stream_fps?: number;
  readonly act_while_speaking?: boolean;
  error?: string;
}

export interface AudioTranscriptEvent {
  type: "transcript.partial" | "transcript.final";
  text?: string;
  is_stop?: boolean;
  suppressed?: boolean;
  bytes?: number;
  voiced_ms?: number;
  reason?: string;
  chunk_index?: number;
  chunk_truncated?: boolean;
  utterance_id?: string | number;
  audio_incomplete?: boolean;
  origin_run_id?: number | null;
  stop_epoch?: number;
  stale_after_stop?: boolean;
  error?: string;
}

export interface NoticeItem {
  id: string;
  kind: "action" | "ask" | "done" | "error";
  text: string;
  ok?: boolean;
  step?: number;
  speculative?: boolean;
}

export interface TraceEvent {
  id: number;
  ts_ms: number;
  kind:
    | "run.start"
    | "run.goal"
    | "step.proposal"
    | "step.result"
    | "step.error"
    | "step.partial_hold"
    | "run.end";
  run_id: number;
  goal?: string;
  work_mode?: WorkMode;
  gateway_url?: string;
  step?: number;
  action_id?: string;
  model?: string;
  model_latency_ms?: number | null;
  exec_latency_ms?: number | null;
  action?: Record<string, unknown>;
  atomic_action?: string;
  window_app?: string;
  window_title?: string;
  ok?: boolean;
  blocked?: boolean;
  denied?: boolean;
  detail?: string;
  raw?: unknown;
  completed?: boolean;
  steps?: number;
  reason?: string;
  elapsed_ms?: number | null;
  speculative?: boolean;
  utterance_id?: string;
}

export interface ShellConfig {
  daemonHttp: string;
  daemonWs: string;
  uiToken?: string;
  runtime?: "desktop" | "virtual";
  platform: string;
  overlayEnabled?: boolean;
}

export interface VoiceHotkeyState {
  ok: boolean;
  enabled: boolean;
  active: boolean;
  suspended: boolean;
  accelerator: string;
  error: string;
}

export interface HudLayout {
  expanded: boolean;
  width: number;
  height: number;
  focus?: boolean;
  releaseFocus?: boolean;
  yieldToExternal?: boolean;
  epoch?: number;
}

export interface HudMenuState {
  recording: boolean;
  active: boolean;
  voiceModelDownloading?: boolean;
  updateState?: UpdateStateKind;
  currentVersion?: string;
  latestVersion?: string | null;
}

export type OverlayActionKind =
  | "click"
  | "double_click"
  | "right_click"
  | "move"
  | "drag"
  | "scroll"
  | "annotate"
  | "type_text"
  | "hotkey";

export type OverlayScrollDirection = "up" | "down" | "left" | "right";

export type OverlayCaptionTone = "speaking" | "barge_in" | "recognized" | "ask" | "done";

export interface OverlayCaptionPayload {
  tone: OverlayCaptionTone;
  tag: string;
  text: string;
  showWave: boolean;
  audioLevel: number;
  connecting: boolean;
}

export type OverlayEvent =
  | {
      type: "pointer.action";
      action: OverlayActionKind;
      label: string;
      x?: number;
      y?: number;
      endX?: number;
      endY?: number;
      scrollDir?: OverlayScrollDirection;
      step?: number;
      speculative?: boolean;
    }
  | {
      type: "pointer.result";
      ok: boolean;
      blocked?: boolean;
      denied?: boolean;
      step?: number;
    }
  | {
      type: "pointer.hide";
      delayMs?: number;
    }
  | {
      type: "caption.update";
      caption: OverlayCaptionPayload;
    }
  | {
      type: "caption.clear";
    }
  | {
      type: "overlay.reset";
    };

export interface MySkyDesktopBridge {
  getConfig: () => Promise<ShellConfig>;
  getVoiceHotkeyState?: () => Promise<VoiceHotkeyState>;
  syncVoiceHotkey?: (payload: {
    enabled: boolean;
    accelerator: string;
  }) => Promise<VoiceHotkeyState>;
  setHotkeyCapture?: (active: boolean) => Promise<VoiceHotkeyState>;
  copyText?: (text: string) => Promise<boolean>;
  relaunchApp?: (opts?: { mode?: "auto" | "manual" }) => Promise<boolean>;
  openExternalUrl?: (url: string) => Promise<boolean>;
  setHudLayout: (layout: HudLayout) => boolean;
  setHudLayoutAsync?: (layout: HudLayout) => Promise<boolean>;
  setHudIgnoreMouse?: (ignore: boolean) => void;
  setHudInteractiveRects?: (
    rects: readonly { left: number; top: number; right: number; bottom: number }[] | null,
  ) => void;
  setHudPointerActive?: (active: boolean) => void;
  setTracePassthrough?: (ignore: boolean) => void;
  sendOverlayEvent?: (event: OverlayEvent) => void;
  moveHudBy: (dx: number, dy: number) => void;
  showHudMenu: (state: HudMenuState) => void;
  focusHud: (opts?: { epoch?: number }) => void;
  releaseFocus: (opts?: {
    ifCollapsed?: boolean;
    yieldToExternal?: boolean;
    epoch?: number;
  }) => void;
  openTrace: () => void;
  closeSettings: () => void;
  minimizeSettings: () => void;
  setSettingsDirty?: (dirty: boolean) => void;
  closeTrace: () => void;
  minimizeTrace: () => void;
  setTracePinned: (pinned: boolean) => Promise<boolean>;
  onToggleRecording: (cb: () => void) => () => void;
  onToggleVoice?: (cb: () => void) => () => void;
  onEmergencyStop: (cb: (reason?: string) => void) => () => void;
  onSyncMousePassthrough?: (
    cb: (pt: { inside: boolean; clientX: number; clientY: number }) => void,
  ) => () => void;
  onOverlayEvent?: (cb: (event: OverlayEvent) => void) => () => void;
  onOverlayEnabled?: (cb: (enabled: boolean) => void) => () => void;
  onTracePassthrough?: (cb: (passthrough: boolean) => void) => () => void;
  onSettingsRefresh: (cb: () => void) => () => void;
  onVoiceHotkeyState?: (cb: (state: VoiceHotkeyState) => void) => () => void;
}

declare global {
  interface Window {
    myskyDesktop?: MySkyDesktopBridge;
  }
}
