import test from "node:test";
import assert from "node:assert/strict";
import fs from "node:fs";
import path from "node:path";

import {
  buildSparsePatch,
  describeUpdateState,
  describeVoiceModelCardState,
  describeVoiceModelProgress,
  formatUpdateVersion,
  isSafeExternalHttpsUrl,
  rebaseDraftOnRemote,
  toDraft,
} from "../src/settings/settingsHelpers.ts";

const SETTINGS_DIR = path.resolve(import.meta.dirname, "../src/settings");

test("settings slimming: retired modules, dead controls, and duplicate polling boilerplate are removed", () => {
  assert.equal(
    fs.existsSync(path.join(SETTINGS_DIR, "updateAutoRelaunch.ts")),
    false,
    "updateAutoRelaunch.ts should be deleted",
  );
  const src = fs.readFileSync(path.join(SETTINGS_DIR, "SettingsApp.tsx"), "utf8");

  // Retired controls and dead complexity must not be rendered in SettingsApp.
  for (const banned of [
    "use_ax_tree",
    "FireRedASR2",
    "updateAutoRelaunch",
    "CONFIRM_RETRY_DELAYS_MS",
    "scheduleConfirmRetry",
    "pendingResetConfirmRef",
    "healthCtrlRef",
    "updateCtrlRef",
    "updatePollTimerRef",
    "Promise.all([",
  ]) {
    assert.equal(src.includes(banned), false, `SettingsApp.tsx must not contain ${banned}`);
  }

  // Shared single-flight polling hook replaces 3x duplicated AbortController boilerplate.
  assert.ok(src.includes("function usePollingResource<T>"));
  assert.ok(src.includes("/api/health"));
  assert.ok(src.includes("/api/audio/models"));
  assert.ok(src.includes("/api/update/status"));
  assert.ok(src.includes("/api/update/check"));
  assert.ok(src.includes("/api/update/apply"));

  // Active user capabilities remain wired.
  assert.ok(src.includes('title="本地离线语音"'));
  assert.ok(src.includes("Qwen3-ASR-0.6B（默认"));
  assert.ok(src.includes("Qwen3-ASR-1.7B"));
  assert.ok(src.includes("relaunchForUpdate"));
  assert.ok(src.includes("openReleaseNotesUrl"));

  // Rev 2 behavioral wiring: 1-shot low-revision confirm read, foreground force refresh, and npm test script.
  assert.ok(src.includes("const confirmRes = await fetch(`${http}/api/settings`"));
  assert.ok(src.includes("voiceModelsRes.refresh(true)"));
  const pkg = JSON.parse(fs.readFileSync(path.resolve(SETTINGS_DIR, "../../package.json"), "utf8"));
  assert.ok(pkg.scripts.test.includes("tests/hud-logic.test.mjs"));
  assert.ok(pkg.scripts.test.includes("tests/settings.test.mjs"));
});

test("settingsHelpers: draft/patch/rebase, update state description, and voice model card helpers", () => {
  const base = {
    work_mode: "continuous",
    voice_channel: "local",
    local_asr_model: "qwen3_asr_06b",
    voice_hotkey_enabled: true,
    voice_hotkey: "RightOption",
    voice_denoise_mode: "balanced",
    voice_sensitivity: "balanced",
    voice_auto_send: true,
    act_while_speaking: true,
    voice_tts: false,
    safety_mode: "supervised",
    protect_sensitive_windows: true,
    protect_system_settings: true,
    takeover_guard: false,
    use_ax_tree: false,
    record_session: false,
    gateway_url: "wss://example.com/ws/session",
    has_auth_token: true,
    max_fps: 2,
    max_steps: 20,
    protected_titles: ["1password"],
    auto_update_enabled: true,
    auto_update_interval_hours: 24,
    auto_update_channel: "release",
    revision: 3,
  };

  const draft = { ...toDraft(base, "darwin"), voice_channel: "off", max_steps: "35" };
  const patch = buildSparsePatch(draft, base, new Set(["voice_channel", "max_steps"]));
  assert.deepEqual(patch, { expected_revision: 3, voice_channel: "off", max_steps: 35 });

  // Origin change drops unsaved token during rebase.
  const tokenDraft = { ...toDraft(base, "darwin"), gateway_auth_token: "secret-tok" };
  const rebased = rebaseDraftOnRemote(
    tokenDraft,
    toDraft(base, "darwin"),
    new Set(["gateway_auth_token"]),
    { ...base, gateway_url: "wss://other.example.com/ws/session", revision: 4 },
    "darwin",
  );
  assert.equal(rebased.originTokenDropped, true);
  assert.equal(rebased.nextDraft.gateway_auth_token, "");

  assert.equal(formatUpdateVersion("0.2.0"), "v0.2.0");
  assert.equal(isSafeExternalHttpsUrl("https://github.com/a/b/releases/tag/v0.2.0"), true);
  assert.equal(isSafeExternalHttpsUrl("javascript:alert(1)"), false);
  assert.equal(describeUpdateState({ state: "restart_required", restart_required: true }).badgeText, "待重启生效");

  const card = describeVoiceModelCardState(
    { id: "qwen3_asr_06b", installed: true, installable: true, bytes_on_disk: 2_097_152, supports_source_select: true, install_hint: "" },
    { silero_vad_ready: true, gtcrn_denoiser_ready: true, models: [], download: { state: "idle" } },
  );
  assert.equal(card.statusTone, "ok");
  assert.equal(card.needsDownload, false);
  assert.equal(card.canDelete, true);

  const prog = describeVoiceModelProgress(
    { state: "downloading", asr_model: "qwen3_asr_06b", percent: 42.4, downloaded_bytes: 512, total_bytes: 1024, speed_bps: 128, file_index: 1, file_count: 1 },
    "qwen3_asr_06b",
  );
  assert.equal(prog.visible, true);
  assert.equal(prog.active, true);
  assert.equal(prog.percentText, "42%");
});
