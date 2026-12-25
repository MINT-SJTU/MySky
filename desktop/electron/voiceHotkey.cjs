"use strict";

/**
 * Pure main-process global voice hotkey grammar, printable-key classification,
 * and registration lifecycle controller.
 *
 * Kept dependency-free (zero Electron imports) so both `desktop/electron/main.cjs`
 * and Node unit tests can exercise identical validation, suspension, debounce,
 * and emergency-stop isolation guarantees.
 */

const DEFAULT_VOICE_HOTKEY = "CommandOrControl+Shift+M";
const EMERGENCY_STOP_ACCELERATOR = "CommandOrControl+Shift+Escape";
const VOICE_HOTKEY_DEBOUNCE_MS = 220;

const MODIFIER_ALIASES = Object.freeze({
  commandorcontrol: "CommandOrControl",
  cmdorctrl: "CommandOrControl",
  command: "Command",
  cmd: "Command",
  control: "Control",
  ctrl: "Control",
  alt: "Alt",
  option: "Alt",
  opt: "Alt",
  super: "Super",
  meta: "Super",
  shift: "Shift",
});

const MODIFIER_ORDER = Object.freeze([
  "CommandOrControl",
  "Command",
  "Control",
  "Alt",
  "Super",
  "Shift",
]);

const UNSUPPORTED_MODIFIERS = new Set([
  "capslock",
  "numlock",
  "scrolllock",
  "fn",
  "altgr",
  "altgraph",
  "os",
]);

const NAMED_KEYS = Object.freeze({
  space: "Space",
  tab: "Tab",
  return: "Return",
  enter: "Return",
  backspace: "Backspace",
  delete: "Delete",
  insert: "Insert",
  home: "Home",
  end: "End",
  pageup: "PageUp",
  pagedown: "PageDown",
  up: "Up",
  down: "Down",
  left: "Left",
  right: "Right",
  printscreen: "PrintScreen",
  plus: "Plus",
  num0: "num0",
  num1: "num1",
  num2: "num2",
  num3: "num3",
  num4: "num4",
  num5: "num5",
  num6: "num6",
  num7: "num7",
  num8: "num8",
  num9: "num9",
  numdec: "numdec",
  numadd: "numadd",
  numsub: "numsub",
  nummult: "nummult",
  numdiv: "numdiv",
  volumeup: "VolumeUp",
  volumedown: "VolumeDown",
  volumemute: "VolumeMute",
  medianexttrack: "MediaNextTrack",
  mediaprevioustrack: "MediaPreviousTrack",
  mediastop: "MediaStop",
  mediaplaypause: "MediaPlayPause",
});

const PUNCTUATION_KEYS = new Set(["`", "-", "=", "[", "]", "\\", ";", "'", ",", ".", "/"]);

const PRINTABLE_NAMED_KEYS = new Set([
  "Space",
  "Tab",
  "Return",
  "Backspace",
  "Delete",
  "Plus",
  "num0",
  "num1",
  "num2",
  "num3",
  "num4",
  "num5",
  "num6",
  "num7",
  "num8",
  "num9",
  "numdec",
  "numadd",
  "numsub",
  "nummult",
  "numdiv",
]);

function normalizeMainKey(token) {
  const low = token.toLowerCase();
  if (low === "escape" || low === "esc") {
    return {
      ok: false,
      key: "",
      error: "Escape 保留用于取消与全局紧急停止 (CommandOrControl+Shift+Escape)，无法占用",
    };
  }
  if (UNSUPPORTED_MODIFIERS.has(low)) {
    return { ok: false, key: "", error: "暂不支持单独修饰键或锁定键，请改用其他按键" };
  }
  if (token.length === 1) {
    const code = token.charCodeAt(0);
    if ((code >= 65 && code <= 90) || (code >= 97 && code <= 122)) {
      return { ok: true, key: token.toUpperCase(), error: "" };
    }
    if (code >= 48 && code <= 57) {
      return { ok: true, key: token, error: "" };
    }
    if (PUNCTUATION_KEYS.has(token)) {
      return { ok: true, key: token, error: "" };
    }
  }
  const fnMatch = /^f([1-9]|1[0-9]|2[0-4])$/.exec(low);
  if (fnMatch) {
    return { ok: true, key: `F${fnMatch[1]}`, error: "" };
  }
  if (Object.prototype.hasOwnProperty.call(NAMED_KEYS, low)) {
    return { ok: true, key: NAMED_KEYS[low], error: "" };
  }
  return { ok: false, key: "", error: `不支持的按键：${token}` };
}

/**
 * Validate and canonicalize an Electron `globalShortcut` accelerator string.
 * Mirrors Python `normalize_voice_hotkey()` and TypeScript `normalizeVoiceHotkey()`.
 */
function normalizeVoiceHotkey(raw) {
  if (typeof raw !== "string") {
    return { ok: false, accelerator: "", error: "热键格式无效，必须是字符串" };
  }
  const cleaned = raw.trim();
  if (!cleaned) {
    return { ok: true, accelerator: "", error: "" };
  }
  if (cleaned.length > 128) {
    return { ok: false, accelerator: "", error: "热键长度超出限制" };
  }

  const rawParts = cleaned.split("+");
  const parts = [];
  for (let i = 0; i < rawParts.length; i += 1) {
    const seg = rawParts[i].trim();
    if (!seg) {
      return { ok: false, accelerator: "", error: "热键格式无效（包含空白或多余的 + 号）" };
    }
    parts.push(seg);
  }

  const modifiers = new Set();
  let mainKey = "";
  for (let i = 0; i < parts.length; i += 1) {
    const part = parts[i];
    const low = part.toLowerCase();
    if (Object.prototype.hasOwnProperty.call(MODIFIER_ALIASES, low)) {
      const canonicalMod = MODIFIER_ALIASES[low];
      if (modifiers.has(canonicalMod)) {
        return { ok: false, accelerator: "", error: `热键包含重复修饰键：${canonicalMod}` };
      }
      modifiers.add(canonicalMod);
      continue;
    }
    const keyRes = normalizeMainKey(part);
    if (!keyRes.ok) {
      return { ok: false, accelerator: "", error: keyRes.error };
    }
    if (mainKey) {
      return { ok: false, accelerator: "", error: "热键只能包含一个主键" };
    }
    mainKey = keyRes.key;
  }

  if (modifiers.has("CommandOrControl") && (modifiers.has("Command") || modifiers.has("Control"))) {
    return {
      ok: false,
      accelerator: "",
      error: "CommandOrControl 不可与 Command 或 Control 同时使用",
    };
  }
  if (!mainKey) {
    return { ok: false, accelerator: "", error: "暂不支持单独修饰键，请配合主键或改用单键" };
  }

  const orderedMods = MODIFIER_ORDER.filter((mod) => modifiers.has(mod));
  const accelerator = orderedMods.length > 0 ? `${orderedMods.join("+")}+${mainKey}` : mainKey;
  return { ok: true, accelerator, error: "" };
}

/**
 * Return true when an accelerator uses 0 modifiers or Shift-only on a printable
 * typing/editing key (which intercepts normal text input globally while active).
 */
function isSinglePrintableVoiceHotkey(accelerator) {
  const norm = normalizeVoiceHotkey(accelerator);
  if (!norm.ok || !norm.accelerator) return false;
  const parts = norm.accelerator.split("+");
  const mainKey = parts[parts.length - 1];
  const mods = parts.slice(0, -1);
  if (mods.length > 0 && !(mods.length === 1 && mods[0] === "Shift")) {
    return false;
  }
  if (mainKey.length === 1) {
    const code = mainKey.charCodeAt(0);
    if ((code >= 65 && code <= 90) || (code >= 48 && code <= 57)) {
      return true;
    }
    return PUNCTUATION_KEYS.has(mainKey);
  }
  return PRINTABLE_NAMED_KEYS.has(mainKey);
}

/**
 * Manage registration, rebinding, capture suspension, and debounce for the global
 * voice toggle shortcut without ever touching `EMERGENCY_STOP_ACCELERATOR`.
 */
function createVoiceHotkeyController({
  globalShortcut,
  onTrigger,
  now = () => Date.now(),
  debounceMs = VOICE_HOTKEY_DEBOUNCE_MS,
} = {}) {
  let desired = { enabled: true, accelerator: DEFAULT_VOICE_HOTKEY };
  let registeredAccelerator = null;
  let captureSuspended = false;
  let lastError = "";
  let lastTriggerAt = -Infinity;
  let disposed = false;
  let currentState = {
    ok: true,
    enabled: true,
    active: false,
    suspended: false,
    accelerator: DEFAULT_VOICE_HOTKEY,
    error: "",
  };

  function setState(next) {
    currentState = next;
    return { ...currentState };
  }

  function unregisterCurrent() {
    if (!registeredAccelerator) return;
    const prev = registeredAccelerator;
    registeredAccelerator = null;
    if (prev === EMERGENCY_STOP_ACCELERATOR) return;
    if (globalShortcut && typeof globalShortcut.unregister === "function") {
      try {
        globalShortcut.unregister(prev);
      } catch (_err) {
        // Non-fatal in headless or teardown environments
      }
    }
  }

  function applyDesired() {
    if (disposed) {
      unregisterCurrent();
      return setState({
        ok: true,
        enabled: false,
        active: false,
        suspended: false,
        accelerator: desired.accelerator,
        error: "",
      });
    }
    if (captureSuspended) {
      unregisterCurrent();
      lastError = "";
      return setState({
        ok: true,
        enabled: Boolean(desired.enabled),
        active: false,
        suspended: true,
        accelerator: desired.accelerator,
        error: "",
      });
    }
    if (!desired.enabled || !desired.accelerator) {
      unregisterCurrent();
      lastError = "";
      return setState({
        ok: true,
        enabled: false,
        active: false,
        suspended: false,
        accelerator: desired.accelerator,
        error: "",
      });
    }

    const target = desired.accelerator;
    const stillRegistered =
      registeredAccelerator === target &&
      !(
        globalShortcut &&
        typeof globalShortcut.isRegistered === "function" &&
        globalShortcut.isRegistered(target) === false
      );
    if (stillRegistered) {
      lastError = "";
      return setState({
        ok: true,
        enabled: true,
        active: true,
        suspended: false,
        accelerator: target,
        error: "",
      });
    }

    unregisterCurrent();
    if (!globalShortcut || typeof globalShortcut.register !== "function") {
      lastError = "该热键可能已被系统或其他应用占用，请更换按键";
      return setState({
        ok: false,
        enabled: true,
        active: false,
        suspended: false,
        accelerator: target,
        error: lastError,
      });
    }

    const handler = () => {
      if (disposed || captureSuspended || registeredAccelerator !== target) return;
      const ts = typeof now === "function" ? Number(now()) : Date.now();
      const windowMs =
        typeof debounceMs === "number" && Number.isFinite(debounceMs) && debounceMs > 0
          ? debounceMs
          : 0;
      if (windowMs > 0 && Number.isFinite(ts) && ts - lastTriggerAt < windowMs) {
        return;
      }
      if (Number.isFinite(ts)) {
        lastTriggerAt = ts;
      }
      if (typeof onTrigger === "function") {
        onTrigger();
      }
    };

    let registered = false;
    try {
      registered = Boolean(globalShortcut.register(target, handler));
    } catch (_err) {
      registered = false;
    }

    if (!registered) {
      registeredAccelerator = null;
      lastError = "该热键可能已被系统或其他应用占用，请更换按键";
      return setState({
        ok: false,
        enabled: true,
        active: false,
        suspended: false,
        accelerator: target,
        error: lastError,
      });
    }

    registeredAccelerator = target;
    lastError = "";
    return setState({
      ok: true,
      enabled: true,
      active: true,
      suspended: false,
      accelerator: target,
      error: "",
    });
  }

  function sync(payload) {
    if (disposed) {
      return { ...currentState };
    }
    const opts = payload && typeof payload === "object" ? payload : {};
    const enabled = opts.enabled === undefined ? desired.enabled : Boolean(opts.enabled);
    const rawAccel = opts.accelerator === undefined ? desired.accelerator : opts.accelerator;
    const norm = normalizeVoiceHotkey(rawAccel);

    if (!norm.ok) {
      unregisterCurrent();
      if (enabled) {
        desired = { enabled: true, accelerator: "" };
        lastError = norm.error || "热键格式无效，请重新录制按键";
        return setState({
          ok: false,
          enabled: true,
          active: false,
          suspended: Boolean(captureSuspended),
          accelerator: "",
          error: lastError,
        });
      }
      desired = { enabled: false, accelerator: "" };
      lastError = "";
      return setState({
        ok: true,
        enabled: false,
        active: false,
        suspended: Boolean(captureSuspended),
        accelerator: "",
        error: "",
      });
    }

    desired = { enabled, accelerator: norm.accelerator };
    return applyDesired();
  }

  function setCaptureSuspended(suspended) {
    if (disposed) {
      return { ...currentState };
    }
    const next = Boolean(suspended);
    if (next) {
      captureSuspended = true;
      return applyDesired();
    }
    if (!captureSuspended) {
      return { ...currentState };
    }
    captureSuspended = false;
    return applyDesired();
  }

  function getState() {
    return { ...currentState };
  }

  function dispose() {
    disposed = true;
    captureSuspended = false;
    unregisterCurrent();
    setState({
      ok: true,
      enabled: false,
      active: false,
      suspended: false,
      accelerator: desired.accelerator,
      error: "",
    });
  }

  return {
    sync,
    setCaptureSuspended,
    getState,
    dispose,
  };
}

module.exports = {
  DEFAULT_VOICE_HOTKEY,
  EMERGENCY_STOP_ACCELERATOR,
  VOICE_HOTKEY_DEBOUNCE_MS,
  normalizeVoiceHotkey,
  isSinglePrintableVoiceHotkey,
  createVoiceHotkeyController,
};
