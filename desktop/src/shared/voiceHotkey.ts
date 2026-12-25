export const DEFAULT_VOICE_HOTKEY_MAC = "RightOption";
export const DEFAULT_VOICE_HOTKEY_OTHER = "F5";
export const EMERGENCY_STOP_ACCELERATOR = "CommandOrControl+Shift+Escape";

export interface VoiceHotkeyNormalizeResult {
  ok: boolean;
  accelerator: string;
  error: string;
}

export type RecorderKeyDownResult =
  | { kind: "cancel" }
  | { kind: "key"; key: string }
  | { kind: "modifier_pending"; key: string; label: string }
  | { kind: "combo_rejected"; message: string }
  | { kind: "unsupported"; message: string };

export type RecorderKeyUpResult = { kind: "key"; key: string } | { kind: "ignore" };

export type KeyboardEventLike = Pick<
  KeyboardEvent,
  "key" | "code" | "metaKey" | "ctrlKey" | "altKey" | "shiftKey"
>;

const SINGLE_MODIFIER_ALIASES: Readonly<Record<string, string>> = {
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
};

export const SINGLE_MODIFIER_KEYS: ReadonlySet<string> = new Set([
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

const AMBIGUOUS_MODIFIERS: ReadonlySet<string> = new Set([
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

const NAMED_KEYS: Readonly<Record<string, string>> = {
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
};

const PUNCTUATION_KEYS: ReadonlySet<string> = new Set([
  "`",
  "-",
  "=",
  "[",
  "]",
  "\\",
  ";",
  "'",
  ",",
  ".",
  "/",
]);

const MODIFIER_CODE_TO_KEY: Readonly<Record<string, string>> = {
  AltRight: "RightOption",
  AltLeft: "LeftOption",
  MetaRight: "RightCommand",
  MetaLeft: "LeftCommand",
  ControlRight: "RightControl",
  ControlLeft: "LeftControl",
  ShiftRight: "RightShift",
  ShiftLeft: "LeftShift",
  Fn: "Fn",
};

const CODE_TO_MAIN_KEY: Readonly<Record<string, string>> = {
  Space: "Space",
  Tab: "Tab",
  Enter: "Return",
  NumpadEnter: "Return",
  Backspace: "Backspace",
  Delete: "Delete",
  Insert: "Insert",
  Home: "Home",
  End: "End",
  PageUp: "PageUp",
  PageDown: "PageDown",
  ArrowUp: "Up",
  ArrowDown: "Down",
  ArrowLeft: "Left",
  ArrowRight: "Right",
  PrintScreen: "PrintScreen",
  Backquote: "`",
  Minus: "-",
  Equal: "=",
  BracketLeft: "[",
  BracketRight: "]",
  Backslash: "\\",
  Semicolon: ";",
  Quote: "'",
  Comma: ",",
  Period: ".",
  Slash: "/",
  NumpadDecimal: "numdec",
  NumpadAdd: "numadd",
  NumpadSubtract: "numsub",
  NumpadMultiply: "nummult",
  NumpadDivide: "numdiv",
  AudioVolumeUp: "VolumeUp",
  AudioVolumeDown: "VolumeDown",
  AudioVolumeMute: "VolumeMute",
  MediaTrackNext: "MediaNextTrack",
  MediaTrackPrevious: "MediaPreviousTrack",
  MediaStop: "MediaStop",
  MediaPlayPause: "MediaPlayPause",
};

const KEY_FALLBACK_ALIASES: Readonly<Record<string, string>> = {
  " ": "Space",
  "+": "Plus",
  Enter: "Return",
  ArrowUp: "Up",
  ArrowDown: "Down",
  ArrowLeft: "Left",
  ArrowRight: "Right",
  AudioVolumeUp: "VolumeUp",
  AudioVolumeDown: "VolumeDown",
  AudioVolumeMute: "VolumeMute",
  MediaTrackNext: "MediaNextTrack",
  MediaTrackPrevious: "MediaPreviousTrack",
  MediaStop: "MediaStop",
  MediaPlayPause: "MediaPlayPause",
};

const MAC_DISPLAY_LABELS: Readonly<Record<string, string>> = {
  RightOption: "右 ⌥",
  LeftOption: "左 ⌥",
  RightCommand: "右 ⌘",
  LeftCommand: "左 ⌘",
  RightControl: "右 ⌃",
  LeftControl: "左 ⌃",
  RightShift: "右 ⇧",
  LeftShift: "左 ⇧",
  CapsLock: "Caps Lock",
  Fn: "Fn",
  Return: "↩",
  Backspace: "⌫",
  Delete: "⌦",
  Tab: "⇥",
  Up: "↑",
  Down: "↓",
  Left: "←",
  Right: "→",
  Plus: "+",
};

const OTHER_DISPLAY_LABELS: Readonly<Record<string, string>> = {
  RightOption: "Right Alt",
  LeftOption: "Left Alt",
  RightCommand: "Right Meta",
  LeftCommand: "Left Meta",
  RightControl: "Right Ctrl",
  LeftControl: "Left Ctrl",
  RightShift: "Right Shift",
  LeftShift: "Left Shift",
  CapsLock: "Caps Lock",
  Fn: "Fn",
  Plus: "+",
};

function isMacPlatform(platform?: string): boolean {
  const lower = (platform || "").toLowerCase();
  return lower.startsWith("darwin") || lower.includes("mac");
}

export function getDefaultVoiceHotkey(platform = ""): string {
  return isMacPlatform(platform) ? DEFAULT_VOICE_HOTKEY_MAC : DEFAULT_VOICE_HOTKEY_OTHER;
}

export function normalizeVoiceHotkey(raw: unknown): VoiceHotkeyNormalizeResult {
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

export function isSingleModifierVoiceHotkey(key: string): boolean {
  const norm = normalizeVoiceHotkey(key);
  return Boolean(norm.ok && norm.accelerator && SINGLE_MODIFIER_KEYS.has(norm.accelerator));
}

function codeToMainKey(code: string): string {
  const letterMatch = /^Key([A-Z])$/.exec(code);
  if (letterMatch) return letterMatch[1];
  const digitMatch = /^Digit([0-9])$/.exec(code);
  if (digitMatch) return digitMatch[1];
  const fnMatch = /^F([1-9]|1[0-9]|2[0-4])$/.exec(code);
  if (fnMatch) return `F${fnMatch[1]}`;
  const numpadMatch = /^Numpad([0-9])$/.exec(code);
  if (numpadMatch) return `num${numpadMatch[1]}`;
  if (Object.prototype.hasOwnProperty.call(CODE_TO_MAIN_KEY, code)) {
    return CODE_TO_MAIN_KEY[code];
  }
  return "";
}

function fallbackKeyToMainKey(key: string): string {
  if (!key) return "";
  if (Object.prototype.hasOwnProperty.call(KEY_FALLBACK_ALIASES, key)) {
    return KEY_FALLBACK_ALIASES[key];
  }
  const norm = normalizeVoiceHotkey(key);
  return norm.ok ? norm.accelerator : "";
}

export function formatVoiceHotkeyDisplay(key: string, platform = ""): string {
  const norm = normalizeVoiceHotkey(key);
  if (!norm.ok || !norm.accelerator) return "";
  const canonical = norm.accelerator;
  if (isMacPlatform(platform)) {
    return MAC_DISPLAY_LABELS[canonical] ?? canonical;
  }
  return OTHER_DISPLAY_LABELS[canonical] ?? canonical;
}

export function formatVoiceHotkeyTokens(key: string, platform = ""): string[] {
  const display = formatVoiceHotkeyDisplay(key, platform);
  return display ? [display] : [];
}

function hasOtherModifierHeld(
  modKey: string,
  flags: { metaKey: boolean; ctrlKey: boolean; altKey: boolean; shiftKey: boolean },
): boolean {
  if (modKey === "RightOption" || modKey === "LeftOption") {
    return flags.metaKey || flags.ctrlKey || flags.shiftKey;
  }
  if (modKey === "RightCommand" || modKey === "LeftCommand") {
    return flags.ctrlKey || flags.altKey || flags.shiftKey;
  }
  if (modKey === "RightControl" || modKey === "LeftControl") {
    return flags.metaKey || flags.altKey || flags.shiftKey;
  }
  if (modKey === "RightShift" || modKey === "LeftShift") {
    return flags.metaKey || flags.ctrlKey || flags.altKey;
  }
  return flags.metaKey || flags.ctrlKey || flags.altKey || flags.shiftKey;
}

export function classifyRecorderKeyDown(
  ev: KeyboardEventLike,
  platform = "",
): RecorderKeyDownResult {
  const code = typeof ev.code === "string" ? ev.code : "";
  const key = typeof ev.key === "string" ? ev.key : "";
  const metaKey = Boolean(ev.metaKey);
  const ctrlKey = Boolean(ev.ctrlKey);
  const altKey = Boolean(ev.altKey);
  const shiftKey = Boolean(ev.shiftKey);

  if (code === "Escape" || key === "Escape" || key === "Esc") {
    return { kind: "cancel" };
  }

  if (code === "CapsLock" || key === "CapsLock") {
    if (metaKey || ctrlKey || altKey || shiftKey) {
      return { kind: "combo_rejected", message: "只需按单个按键，不用组合键" };
    }
    return { kind: "key", key: "CapsLock" };
  }

  if (Object.prototype.hasOwnProperty.call(MODIFIER_CODE_TO_KEY, code)) {
    const modKey = MODIFIER_CODE_TO_KEY[code];
    if (hasOtherModifierHeld(modKey, { metaKey, ctrlKey, altKey, shiftKey })) {
      return { kind: "combo_rejected", message: "只需按单个按键，不用组合键" };
    }
    return {
      kind: "modifier_pending",
      key: modKey,
      label: formatVoiceHotkeyDisplay(modKey, platform),
    };
  }

  if (!code && AMBIGUOUS_MODIFIERS.has(key.toLowerCase())) {
    return { kind: "unsupported", message: "无法识别左右修饰键，请改按其他单个按键" };
  }

  if (metaKey || ctrlKey || altKey || shiftKey) {
    return { kind: "combo_rejected", message: "只需按单个按键，不用组合键" };
  }

  const mainKey = code ? codeToMainKey(code) : fallbackKeyToMainKey(key);
  if (!mainKey) {
    return { kind: "unsupported", message: "该按键暂不支持，请按其他单个按键" };
  }

  const norm = normalizeVoiceHotkey(mainKey);
  if (!norm.ok || !norm.accelerator) {
    return {
      kind: "unsupported",
      message: norm.error || "该按键暂不支持，请按其他单个按键",
    };
  }
  return { kind: "key", key: norm.accelerator };
}

export function classifyRecorderKeyUp(
  ev: Pick<KeyboardEvent, "key" | "code">,
  pendingModifierKey: string | null,
): RecorderKeyUpResult {
  const code = typeof ev.code === "string" ? ev.code : "";
  const key = typeof ev.key === "string" ? ev.key : "";

  if (code === "CapsLock" || key === "CapsLock") {
    return { kind: "key", key: "CapsLock" };
  }

  if (pendingModifierKey && MODIFIER_CODE_TO_KEY[code] === pendingModifierKey) {
    return { kind: "key", key: pendingModifierKey };
  }

  return { kind: "ignore" };
}
