import type {
  AudioCapabilities,
  SafetyMode,
  UiSettings,
  UiSettingsPatch,
  VoiceChannel,
  VoiceDenoiseMode,
  VoiceSensitivity,
  WorkMode,
} from "../shared/types";

export interface SettingsDraft {
  work_mode: WorkMode;
  voice_channel: VoiceChannel;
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

export function toDraft(s: UiSettings): SettingsDraft {
  return {
    work_mode: s.work_mode,
    voice_channel: s.voice_channel,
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
): {
  nextDraft: SettingsDraft;
  nextBase: SettingsDraft;
  nextDirty: Set<DraftKey>;
  safetyConflict: boolean;
  originTokenDropped: boolean;
  otherConflict: boolean;
} {
  const freshBase = toDraft(remote);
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
  return patch;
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
  const asrHint = !caps.local_asr_ready
    ? caps.local_asr_hint || "运行 mysky setup-voice 可一键下载 FireRedASR2-CTC + VAD + GTCRN 本地模型包"
    : "";
  return { vadLabel, vadReady, denoiserWarning, asrHint };
}
