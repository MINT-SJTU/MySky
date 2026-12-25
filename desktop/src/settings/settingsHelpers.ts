import type {
  AudioCapabilities,
  LocalAsrModel,
  SafetyMode,
  UiSettings,
  UiSettingsPatch,
  UpdateChannel,
  UpdateIntervalHours,
  UpdateStatusSnapshot,
  VoiceChannel,
  VoiceDenoiseMode,
  VoiceSensitivity,
  WorkMode,
} from "../shared/types";

export const DEFAULT_LOCAL_ASR_MODEL: LocalAsrModel = "qwen3_asr_06b";
export const DEFAULT_VOICE_HOTKEY_MAC = "RightOption";
export const DEFAULT_VOICE_HOTKEY_OTHER = "F5";

export function getDefaultVoiceHotkey(platform = ""): string {
  const lower = (platform || "").toLowerCase();
  return lower.startsWith("darwin") || lower.includes("mac")
    ? DEFAULT_VOICE_HOTKEY_MAC
    : DEFAULT_VOICE_HOTKEY_OTHER;
}

export interface SettingsDraft {
  work_mode: WorkMode;
  voice_channel: VoiceChannel;
  local_asr_model: LocalAsrModel;
  voice_hotkey_enabled: boolean;
  voice_hotkey: string;
  voice_denoise_mode: VoiceDenoiseMode;
  voice_sensitivity: VoiceSensitivity;
  voice_auto_send: boolean;
  act_while_speaking: boolean;
  voice_tts: boolean;
  safety_mode: SafetyMode;
  protect_sensitive_windows: boolean;
  protect_system_settings: boolean;
  takeover_guard: boolean;
  use_ax_tree: boolean;
  record_session: boolean;
  gateway_url: string;
  gateway_auth_token: string;
  clear_auth_token: boolean;
  max_fps: string;
  max_steps: string;
  protected_titles: string;
  auto_update_enabled: boolean;
  auto_update_interval_hours: UpdateIntervalHours;
  auto_update_channel: UpdateChannel;
}

export type DraftKey = keyof SettingsDraft;

export const SAFETY_KEYS: ReadonlySet<DraftKey> = new Set([
  "safety_mode",
  "protect_sensitive_windows",
  "protect_system_settings",
  "takeover_guard",
  "protected_titles",
]);

/**
 * Normalize a gateway URL into a scheme+host+port origin key matching the backend policy
 * (http/ws share non-TLS level, https/wss share TLS level; downgrades or host changes differ).
 */
export function normalizeGatewayOrigin(rawUrl: string): string {
  const trimmed = (rawUrl || "").trim();
  if (!trimmed) return "";
  try {
    const parsed = new URL(trimmed);
    const scheme = parsed.protocol.toLowerCase();
    if (scheme !== "ws:" && scheme !== "wss:" && scheme !== "http:" && scheme !== "https:") {
      return "";
    }
    const tls = scheme === "wss:" || scheme === "https:";
    const host = parsed.hostname.toLowerCase();
    if (!host) return "";
    const port = parsed.port || (tls ? "443" : "80");
    return `${tls ? "wss" : "ws"}://${host}:${port}`;
  } catch {
    return "";
  }
}

export function normalizeUpdateIntervalHours(raw: unknown): UpdateIntervalHours {
  const num = typeof raw === "number" ? raw : Number(raw);
  if (num === 0 || num === 6 || num === 12 || num === 24) {
    return num;
  }
  return 24;
}

export function normalizeUpdateChannel(raw: unknown): UpdateChannel {
  return raw === "main" ? "main" : "release";
}

export function normalizeVoiceChannel(raw: unknown): VoiceChannel {
  return raw === "off" ? "off" : "local";
}

export function normalizeLocalAsrModel(raw: unknown): LocalAsrModel {
  if (raw === "qwen3_asr_17b") return "qwen3_asr_17b";
  if (raw === "firered_asr2") return "firered_asr2";
  return DEFAULT_LOCAL_ASR_MODEL;
}

export function toDraft(s: UiSettings, platform = ""): SettingsDraft {
  return {
    work_mode: s.work_mode,
    voice_channel: normalizeVoiceChannel(s.voice_channel),
    local_asr_model: normalizeLocalAsrModel(s.local_asr_model),
    voice_hotkey_enabled: s.voice_hotkey_enabled !== false,
    voice_hotkey:
      typeof s.voice_hotkey === "string" ? s.voice_hotkey : getDefaultVoiceHotkey(platform),
    voice_denoise_mode: s.voice_denoise_mode ?? "balanced",
    voice_sensitivity: s.voice_sensitivity ?? "balanced",
    voice_auto_send: s.voice_auto_send,
    act_while_speaking: s.act_while_speaking !== false,
    voice_tts: s.voice_tts,
    safety_mode: s.safety_mode,
    protect_sensitive_windows: s.protect_sensitive_windows ?? true,
    protect_system_settings: s.protect_system_settings ?? true,
    takeover_guard: s.takeover_guard,
    use_ax_tree: Boolean(s.use_ax_tree),
    record_session: s.record_session,
    gateway_url: s.gateway_url,
    gateway_auth_token: "",
    clear_auth_token: false,
    max_fps: String(s.max_fps),
    max_steps: String(s.max_steps),
    protected_titles: s.protected_titles.join(", "),
    auto_update_enabled: s.auto_update_enabled !== false,
    auto_update_interval_hours: normalizeUpdateIntervalHours(s.auto_update_interval_hours),
    auto_update_channel: normalizeUpdateChannel(s.auto_update_channel),
  };
}

/**
 * Accept a remote settings snapshot only if its revision is at least as fresh as
 * the latest revision already accepted by the editor (prevents out-of-order focus
 * GET responses from overwriting a newer PUT save or 409 conflict sync).
 */
export function shouldApplyRemoteSnapshot(incomingRev: number, latestRev: number): boolean {
  if (!Number.isFinite(incomingRev)) return false;
  if (!Number.isFinite(latestRev) || latestRev <= 0) return true;
  return incomingRev >= latestRev;
}

/**
 * Rebase local edits onto a fresher server snapshot without clobbering untouched fields,
 * silently reverting remotely updated safety controls, or carrying an unsaved gateway token
 * across a gateway origin/TLS change.
 */
export function rebaseDraftOnRemote(
  currentDraft: SettingsDraft,
  prevBase: SettingsDraft,
  dirtyKeys: ReadonlySet<DraftKey>,
  remote: UiSettings,
  platform = "",
): {
  nextDraft: SettingsDraft;
  nextBase: SettingsDraft;
  nextDirty: Set<DraftKey>;
  safetyConflict: boolean;
  originTokenDropped: boolean;
  otherConflict: boolean;
} {
  const freshBase = toDraft(remote, platform);
  const nextDraft: SettingsDraft = { ...freshBase };
  const nextDirty = new Set<DraftKey>();
  let safetyConflict = false;
  let originTokenDropped = false;
  let otherConflict = false;

  const remoteOriginChanged =
    normalizeGatewayOrigin(freshBase.gateway_url) !== normalizeGatewayOrigin(prevBase.gateway_url);

  for (const key of dirtyKeys) {
    const remoteChanged = freshBase[key] !== prevBase[key];
    if (SAFETY_KEYS.has(key) && remoteChanged) {
      // Never allow stale safety drafts to silently revert newly strengthened protections.
      safetyConflict = true;
      continue;
    }
    if (key === "gateway_auth_token" || key === "clear_auth_token") {
      // Never carry an unsaved credential draft onto a different remote gateway origin.
      if (remoteOriginChanged) {
        originTokenDropped = true;
        continue;
      }
    }
    if (remoteChanged) {
      otherConflict = true;
    }
    (nextDraft as unknown as Record<string, unknown>)[key] = currentDraft[key];
    nextDirty.add(key);
  }
  return {
    nextDraft,
    nextBase: freshBase,
    nextDirty,
    safetyConflict,
    originTokenDropped,
    otherConflict,
  };
}

/**
 * Build a sparse patch containing ONLY fields explicitly modified by the user.
 */
export function buildSparsePatch(
  draft: SettingsDraft,
  saved: UiSettings,
  dirtyKeys: ReadonlySet<DraftKey>,
): UiSettingsPatch {
  const patch: UiSettingsPatch = { expected_revision: saved.revision };
  if (dirtyKeys.has("work_mode")) patch.work_mode = draft.work_mode;
  if (dirtyKeys.has("voice_channel")) patch.voice_channel = draft.voice_channel;
  if (dirtyKeys.has("local_asr_model")) patch.local_asr_model = draft.local_asr_model;
  if (dirtyKeys.has("voice_hotkey_enabled")) {
    patch.voice_hotkey_enabled = draft.voice_hotkey_enabled;
  }
  if (dirtyKeys.has("voice_hotkey")) {
    patch.voice_hotkey = draft.voice_hotkey;
  }
  if (dirtyKeys.has("voice_denoise_mode")) patch.voice_denoise_mode = draft.voice_denoise_mode;
  if (dirtyKeys.has("voice_sensitivity")) patch.voice_sensitivity = draft.voice_sensitivity;
  if (dirtyKeys.has("voice_auto_send")) patch.voice_auto_send = draft.voice_auto_send;
  if (dirtyKeys.has("act_while_speaking")) patch.act_while_speaking = draft.act_while_speaking;
  if (dirtyKeys.has("voice_tts")) patch.voice_tts = draft.voice_tts;
  if (dirtyKeys.has("safety_mode")) patch.safety_mode = draft.safety_mode;
  if (dirtyKeys.has("protect_sensitive_windows")) {
    patch.protect_sensitive_windows = draft.protect_sensitive_windows;
  }
  if (dirtyKeys.has("protect_system_settings")) {
    patch.protect_system_settings = draft.protect_system_settings;
  }
  if (dirtyKeys.has("takeover_guard")) patch.takeover_guard = draft.takeover_guard;
  if (dirtyKeys.has("use_ax_tree")) patch.use_ax_tree = draft.use_ax_tree;
  if (dirtyKeys.has("record_session")) patch.record_session = draft.record_session;
  if (dirtyKeys.has("gateway_url")) {
    const trimmed = draft.gateway_url.trim();
    if (trimmed) patch.gateway_url = trimmed;
  }
  if (dirtyKeys.has("clear_auth_token") && draft.clear_auth_token) {
    patch.clear_auth_token = true;
  } else if (dirtyKeys.has("gateway_auth_token") && draft.gateway_auth_token.trim()) {
    patch.gateway_auth_token = draft.gateway_auth_token.trim();
    patch.expected_gateway_url = (patch.gateway_url || saved.gateway_url).trim();
  }
  if (dirtyKeys.has("max_fps")) {
    patch.max_fps = Math.min(15, Math.max(0.5, Number(draft.max_fps) || saved.max_fps));
  }
  if (dirtyKeys.has("max_steps")) {
    patch.max_steps = Math.min(
      100,
      Math.max(1, Math.round(Number(draft.max_steps) || saved.max_steps)),
    );
  }
  if (dirtyKeys.has("protected_titles")) {
    patch.protected_titles = draft.protected_titles
      .split(",")
      .map((t) => t.trim().toLowerCase())
      .filter(Boolean);
  }
  if (dirtyKeys.has("auto_update_enabled")) {
    patch.auto_update_enabled = draft.auto_update_enabled;
  }
  if (dirtyKeys.has("auto_update_interval_hours")) {
    patch.auto_update_interval_hours = normalizeUpdateIntervalHours(
      draft.auto_update_interval_hours,
    );
  }
  if (dirtyKeys.has("auto_update_channel")) {
    patch.auto_update_channel = normalizeUpdateChannel(draft.auto_update_channel);
  }
  return patch;
}

export function describeLocalAsrModel(model: LocalAsrModel): string {
  if (model === "qwen3_asr_17b") {
    return "Apple Silicon MLX 4bit 高精档，强噪与中英混说准确率最高（约 1.5 GB）；未选小红书时不下载 FireRedASR2";
  }
  if (model === "firered_asr2") {
    return "小红书开源 CPU 离线备选（sherpa-onnx INT8，跨平台可用）；仅在选择本项后按需下载（mysky setup-voice --asr-model firered_asr2）";
  }
  return "默认 · Apple Silicon MLX 8bit，中英专有名词与口音表现大幅领先（约 1.1 GB 内存）；未选小红书时不下载 FireRedASR2";
}

export function describeVoiceDenoiseMode(mode: VoiceDenoiseMode): string {
  if (mode === "off") {
    return "关闭浏览器与后端降噪，仅保留 80 Hz 低频滤除，适合安静房间或已开启系统语音突显";
  }
  if (mode === "neural") {
    return "启用 GTCRN 轻量神经降噪并同步增强识别音频，适合风扇、空调、开放办公等持续噪声环境";
  }
  return "默认 · 启用轻量频谱降噪与浏览器抑噪，兼顾空调/键盘底噪抑制与自然人声清晰度";
}

export function describeVoiceSensitivity(sensitivity: VoiceSensitivity): string {
  if (sensitivity === "high") {
    return "更易捕获轻声或较远距离口述，适合安静环境";
  }
  if (sensitivity === "strict") {
    return "提高起音与能量门槛，减少嘈杂环境旁人说话或键盘声误触发";
  }
  return "默认 · 平衡近场正常音量触发率与环境底噪抗干扰能力";
}

export function describeLocalAudioCapabilities(
  caps: AudioCapabilities | null,
  denoiseMode: VoiceDenoiseMode,
  selectedAsrModel?: LocalAsrModel,
): {
  vadLabel: string;
  vadReady: boolean;
  denoiserWarning: string;
  asrHint: string;
} {
  if (!caps) {
    return {
      vadLabel: "检测中",
      vadReady: true,
      denoiserWarning: "",
      asrHint: "",
    };
  }
  const vadLabel =
    caps.vad_backend === "silero"
      ? "Silero 神经 VAD"
      : caps.vad_backend === "fire_red"
        ? "FireRedVAD 神经检测"
        : "能量频谱 VAD 回退";
  const vadReady = caps.vad_backend !== "energy";
  const denoiserWarning =
    denoiseMode === "neural" && !caps.gtcrn_denoiser_ready
      ? caps.gtcrn_denoiser_hint ||
        "未检测到 gtcrn_simple.onnx，当前将自动回退到标准降噪；运行 mysky setup-voice 可一键下载"
      : "";
  const effectiveModel = selectedAsrModel ?? normalizeLocalAsrModel(caps.local_asr_model);
  const draftModelDiffers =
    Boolean(selectedAsrModel) &&
    Boolean(caps.local_asr_model) &&
    selectedAsrModel !== caps.local_asr_model;
  const fallbackAsrHint =
    effectiveModel === "firered_asr2"
      ? "按需下载小红书备选模型：运行 mysky setup-voice --asr-model firered_asr2"
      : effectiveModel === "qwen3_asr_17b"
        ? "运行 mysky setup-voice --asr-model qwen3_asr_17b 可一键下载 Qwen3-ASR-1.7B + VAD + GTCRN"
        : "运行 mysky setup-voice 可一键下载默认 Qwen3-ASR-0.6B + VAD + GTCRN 本地模型包";
  const asrHint = draftModelDiffers
    ? "本地语音模型已更改，点击底部「保存」后将自动检测并切换"
    : !caps.local_asr_ready
      ? caps.local_asr_hint || fallbackAsrHint
      : "";
  return { vadLabel, vadReady, denoiserWarning, asrHint };
}

export function formatUpdateTimestamp(raw: string | null | undefined): string {
  const clean = typeof raw === "string" ? raw.trim() : "";
  if (!clean) return "未知";
  const date = new Date(clean);
  if (Number.isNaN(date.getTime())) return "未知";
  const pad = (n: number) => String(n).padStart(2, "0");
  return `${date.getFullYear()}-${pad(date.getMonth() + 1)}-${pad(date.getDate())} ${pad(
    date.getHours(),
  )}:${pad(date.getMinutes())}`;
}

export function formatUpdateVersion(raw: string | null | undefined): string {
  const clean = typeof raw === "string" ? raw.trim() : "";
  if (!clean) return "未知版本";
  if (/^v/i.test(clean)) return `v${clean.slice(1)}`;
  return /^\d/.test(clean) ? `v${clean}` : clean;
}

export function formatShortCommit(raw: string | null | undefined): string {
  const clean = typeof raw === "string" ? raw.trim() : "";
  if (!clean) return "";
  return clean.slice(0, 8);
}

export function isSafeExternalHttpsUrl(raw: string | null | undefined): boolean {
  const clean = typeof raw === "string" ? raw.trim() : "";
  if (!clean || /[\u0000-\u001f\u007f]/.test(clean)) return false;
  try {
    const parsed = new URL(clean);
    return (
      parsed.protocol === "https:" &&
      Boolean(parsed.hostname) &&
      !parsed.username &&
      !parsed.password
    );
  } catch {
    return false;
  }
}

export type UpdateBadgeTone = "ok" | "info" | "warn" | "error";

export function describeUpdateState(status: UpdateStatusSnapshot | null | undefined): {
  badgeText: string;
  badgeTone: UpdateBadgeTone;
  summary: string;
} {
  if (!status) {
    return {
      badgeText: "读取中",
      badgeTone: "info",
      summary: "正在读取本地版本与更新状态",
    };
  }
  if (status.state === "updating") {
    return {
      badgeText: "更新中",
      badgeTone: "info",
      summary: status.message || "正在同步并安装新版本，请稍候",
    };
  }
  if (status.state === "checking") {
    return {
      badgeText: "检查中",
      badgeTone: "info",
      summary: status.message || "正在检查远程最新版本",
    };
  }
  if (status.state === "restart_required") {
    return {
      badgeText: "待重启生效",
      badgeTone: "ok",
      summary: status.message || "新版本已安装完成，重启 MySky 后生效",
    };
  }
  if (status.state === "error") {
    return {
      badgeText: "更新异常",
      badgeTone: "error",
      summary: status.message || status.error || "检查或更新失败，请稍后重试",
    };
  }
  if (status.restart_required) {
    return {
      badgeText: "待重启生效",
      badgeTone: "ok",
      summary: status.message || "新版本已安装完成，重启 MySky 后生效",
    };
  }
  if (status.state === "update_available" || status.update_available) {
    return {
      badgeText: "发现新版本",
      badgeTone: "info",
      summary:
        status.message ||
        (status.busy_deferred
          ? "发现新版本，当前有任务正在执行，请等待任务结束后再点击立即更新"
          : "发现新版本，可点击立即更新"),
    };
  }
  if (status.state === "up_to_date") {
    return {
      badgeText: "已是最新",
      badgeTone: "ok",
      summary: status.message || "当前已是最新版本",
    };
  }
  return {
    badgeText: "待检查",
    badgeTone: "info",
    summary: status.message || "尚未检查更新",
  };
}
