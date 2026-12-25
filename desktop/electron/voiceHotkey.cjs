"use strict";

/**
 * Pure main-process single-key voice hotkey grammar and Electron globalShortcut
 * lifecycle controller.
 *
 * Single-modifier bindings (e.g. RightOption on macOS) are delegated to the local
 * daemon's passive Quartz tap (`delegatedToNative: true`), while regular/function
 * single keys (e.g. F5, `, Space) are registered via Electron `globalShortcut`.
 * Multi-key combos containing `+` are strictly rejected.
 */

const DEFAULT_VOICE_HOTKEY_MAC = "RightOption";
const DEFAULT_VOICE_HOTKEY_OTHER = "F5";
const EMERGENCY_STOP_ACCELERATOR = "CommandOrControl+Shift+Escape";
const VOICE_HOTKEY_DEBOUNCE_MS = 220;

const SINGLE_MODIFIER_ALIASES = Object.freeze({
  rightoption: "RightOption",
  altright: "RightOption",
  optionright: "RightOption",
  rightalt: "RightOption",
  leftoption: "LeftOption",
  altleft: "LeftOption",
  optionleft: "LeftOption",
  leftalt: "LeftOption",
  rightcommand: "RightCommand",
  metaright: "RightCommand",
  commandright: "RightCommand",
  cmdright: "RightCommand",
  rightcmd: "RightCommand",
  leftcommand: "LeftCommand",
  metaleft: "LeftCommand",
  commandleft: "LeftCommand",
  cmdleft: "LeftCommand",
  leftcmd: "LeftCommand",
  rightcontrol: "RightControl",
  controlright: "RightControl",
  ctrlright: "RightControl",
  rightctrl: "RightControl",
  leftcontrol: "LeftControl",
  controlleft: "LeftControl",
  ctrlleft: "LeftControl",
  leftctrl: "LeftControl",
  rightshift: "RightShift",
  shiftright: "RightShift",
  leftshift: "LeftShift",
  shiftleft: "LeftShift",
  capslock: "CapsLock",
  fn: "Fn",
  globe: "Fn",
});

const SINGLE_MODIFIER_KEYS = new Set([
  "RightOption",
  "LeftOption",
  "RightCommand",
  "LeftCommand",
  "RightControl",
  "LeftControl",
  "RightShift",
  "LeftShift",
  "CapsLock",
  "Fn",
]);

const AMBIGUOUS_MODIFIERS = new Set([
  "commandorcontrol",
  "cmdorctrl",
  "command",
  "cmd",
  "control",
  "ctrl",
  "alt",
  "option",
  "opt",
  "super",
  "meta",
  "shift",
  "altgr",
  "altgraph",
  "os",
  "numlock",
  "scrolllock",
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

function getDefaultVoiceHotkey(platform = "") {
  const lower = String(platform || "").toLowerCase();
  return lower.startsWith("darwin") || lower.includes("mac")
    ? DEFAULT_VOICE_HOTKEY_MAC
    : DEFAULT_VOICE_HOTKEY_OTHER;
}

/**
 * Validate and canonicalize a single-key voice toggle binding (no multi-key combos).
 * Mirrors Python `normalize_voice_hotkey()` and TypeScript `normalizeVoiceHotkey()`.
 */
function normalizeVoiceHotkey(raw) {
  if (typeof raw !== "string") {
    return { ok: false, accelerator: "", error: "按键格式无效，必须是字符串" };
  }
  const cleaned = raw.trim();
  if (!cleaned) {
    return { ok: true, accelerator: "", error: "" };
  }
  if (cleaned.length > 64) {
    return { ok: false, accelerator: "", error: "按键格式过长" };
  }
  if (cleaned.includes("+")) {
    return { ok: false, accelerator: "", error: "只需绑定单个按键，不支持组合键" };
  }

  const low = cleaned.toLowerCase();
  if (low === "escape" || low === "esc") {
    return { ok: false, accelerator: "", error: "Esc 保留用于取消与停止，请改用其他单键" };
  }
  if (AMBIGUOUS_MODIFIERS.has(low)) {
    return { ok: false, accelerator: "", error: "请绑定具体的单个按键（例如右 Option 或 F5）" };
  }
  if (Object.prototype.hasOwnProperty.call(SINGLE_MODIFIER_ALIASES, low)) {
    return { ok: true, accelerator: SINGLE_MODIFIER_ALIASES[low], error: "" };
  }
  if (cleaned.length === 1) {
    const code = cleaned.charCodeAt(0);
    if ((code >= 65 && code <= 90) || (code >= 97 && code <= 122)) {
      return { ok: true, accelerator: cleaned.toUpperCase(), error: "" };
    }
    if (code >= 48 && code <= 57) {
      return { ok: true, accelerator: cleaned, error: "" };
    }
    if (PUNCTUATION_KEYS.has(cleaned)) {
      return { ok: true, accelerator: cleaned, error: "" };
    }
  }
  const fnMatch = /^f([1-9]|1[0-9]|2[0-4])$/.exec(low);
  if (fnMatch) {
    return { ok: true, accelerator: `F${fnMatch[1]}`, error: "" };
  }
  if (Object.prototype.hasOwnProperty.call(NAMED_KEYS, low)) {
    return { ok: true, accelerator: NAMED_KEYS[low], error: "" };
  }
  return { ok: false, accelerator: "", error: `不支持的按键：${cleaned}` };
}

function isSingleModifierVoiceHotkey(key) {
  const norm = normalizeVoiceHotkey(key);
  return Boolean(norm.ok && norm.accelerator && SINGLE_MODIFIER_KEYS.has(norm.accelerator));
}

/**
 * Manage Electron `globalShortcut` registration for non-modifier single keys and
 * delegate single-modifier keys (`RightOption`, `CapsLock`, etc.) to the daemon's
 * native monitor, never touching `EMERGENCY_STOP_ACCELERATOR`.
 */
function createVoiceHotkeyController({
  globalShortcut,
  onTrigger,
  now = () => Date.now(),
  debounceMs = VOICE_HOTKEY_DEBOUNCE_MS,
  defaultAccelerator = DEFAULT_VOICE_HOTKEY_OTHER,
} = {}) {
  const initialAccel = normalizeVoiceHotkey(defaultAccelerator).accelerator;
  let desired = { enabled: true, accelerator: initialAccel };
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
    delegatedToNative: SINGLE_MODIFIER_KEYS.has(initialAccel),
    accelerator: initialAccel,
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
        delegatedToNative: false,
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
        suspended: Boolean(captureSuspended),
        delegatedToNative: false,
        accelerator: desired.accelerator,
        error: "",
      });
    }

    const target = desired.accelerator;
    if (SINGLE_MODIFIER_KEYS.has(target)) {
      unregisterCurrent();
      lastError = "";
      return setState({
        ok: true,
        enabled: true,
        active: false,
        suspended: Boolean(captureSuspended),
        delegatedToNative: true,
        accelerator: target,
        error: "",
      });
    }

    if (captureSuspended) {
      unregisterCurrent();
      lastError = "";
      return setState({
        ok: true,
        enabled: true,
        active: false,
        suspended: true,
        delegatedToNative: false,
        accelerator: target,
        error: "",
      });
    }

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
        delegatedToNative: false,
        accelerator: target,
        error: "",
      });
    }

    unregisterCurrent();
    if (!globalShortcut || typeof globalShortcut.register !== "function") {
      lastError = "该按键可能已被系统或其他应用占用，请更换其他单键";
      return setState({
        ok: false,
        enabled: true,
        active: false,
        suspended: false,
        delegatedToNative: false,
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
      lastError = "该按键可能已被系统或其他应用占用，请更换其他单键";
      return setState({
        ok: false,
        enabled: true,
        active: false,
        suspended: false,
        delegatedToNative: false,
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
      delegatedToNative: false,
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
        lastError = norm.error || "按键格式无效，请重新绑定";
        return setState({
          ok: false,
          enabled: true,
          active: false,
          suspended: Boolean(captureSuspended),
          delegatedToNative: false,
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
        delegatedToNative: false,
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
      delegatedToNative: false,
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
  DEFAULT_VOICE_HOTKEY_MAC,
  DEFAULT_VOICE_HOTKEY_OTHER,
  EMERGENCY_STOP_ACCELERATOR,
  VOICE_HOTKEY_DEBOUNCE_MS,
  SINGLE_MODIFIER_KEYS,
  getDefaultVoiceHotkey,
  isSingleModifierVoiceHotkey,
  normalizeVoiceHotkey,
  createVoiceHotkeyController,
};
