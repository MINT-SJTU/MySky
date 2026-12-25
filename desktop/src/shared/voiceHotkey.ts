export const DEFAULT_VOICE_HOTKEY = "CommandOrControl+Shift+M";
export const EMERGENCY_STOP_ACCELERATOR = "CommandOrControl+Shift+Escape";

export interface VoiceHotkeyNormalizeResult {
  ok: boolean;
  accelerator: string;
  error: string;
}

export type VoiceHotkeyCaptureResult =
  | { kind: "cancel" }
  | { kind: "reserved"; message: string }
  | { kind: "modifier_only"; label: string; hint: string }
  | { kind: "accelerator"; accelerator: string; isSinglePrintable: boolean }
  | { kind: "unsupported"; message: string };

export type KeyboardEventLike = Pick<
  KeyboardEvent,
  "key" | "code" | "metaKey" | "ctrlKey" | "altKey" | "shiftKey"
>;

const MODIFIER_ALIASES: Readonly<Record<string, string>> = {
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
};

const MODIFIER_ORDER: readonly string[] = [
  "CommandOrControl",
  "Command",
  "Control",
  "Alt",
  "Super",
  "Shift",
];

const UNSUPPORTED_MODIFIERS: ReadonlySet<string> = new Set([
  "capslock",
  "numlock",
  "scrolllock",
  "fn",
  "altgr",
  "altgraph",
  "os",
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

const PRINTABLE_NAMED_KEYS: ReadonlySet<string> = new Set([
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

const LONE_MODIFIER_CODES: ReadonlySet<string> = new Set([
  "MetaLeft",
  "MetaRight",
  "ControlLeft",
  "ControlRight",
  "AltLeft",
  "AltRight",
  "ShiftLeft",
  "ShiftRight",
  "CapsLock",
]);

const LONE_MODIFIER_KEYS: ReadonlySet<string> = new Set([
  "Meta",
  "Control",
  "Alt",
  "AltGraph",
  "Shift",
  "CapsLock",
  "OS",
]);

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

const MAC_KEY_SYMBOLS: Readonly<Record<string, string>> = {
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

function isMacPlatform(platform?: string): boolean {
  const lower = (platform || "").toLowerCase();
  return lower.startsWith("darwin") || lower.includes("mac");
}

function normalizeMainKey(token: string): { ok: boolean; key: string; error: string } {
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

export function normalizeVoiceHotkey(raw: unknown): VoiceHotkeyNormalizeResult {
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
  const parts: string[] = [];
  for (let i = 0; i < rawParts.length; i += 1) {
    const seg = rawParts[i].trim();
    if (!seg) {
      return { ok: false, accelerator: "", error: "热键格式无效（包含空白或多余的 + 号）" };
    }
    parts.push(seg);
  }

  const modifiers = new Set<string>();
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

export function isSinglePrintableVoiceHotkey(accelerator: string): boolean {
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
  const norm = normalizeMainKey(key);
  return norm.ok ? norm.key : "";
}

export function keyboardEventToVoiceHotkey(
  ev: KeyboardEventLike,
  platform = "",
): VoiceHotkeyCaptureResult {
  const code = typeof ev.code === "string" ? ev.code : "";
  const key = typeof ev.key === "string" ? ev.key : "";
  const metaKey = Boolean(ev.metaKey);
  const ctrlKey = Boolean(ev.ctrlKey);
  const altKey = Boolean(ev.altKey);
  const shiftKey = Boolean(ev.shiftKey);
  const isMac = isMacPlatform(platform);

  if (code === "Escape" || key === "Escape" || key === "Esc") {
    if (!metaKey && !ctrlKey && !altKey && !shiftKey) {
      return { kind: "cancel" };
    }
    if (shiftKey && !altKey && (metaKey || ctrlKey)) {
      return {
        kind: "reserved",
        message: "⇧⌘Esc / Ctrl+Shift+Esc 为全局紧急停止保留快捷键，无法占用",
      };
    }
    return {
      kind: "reserved",
      message: "Esc 保留用于取消与收起，请改用其他按键",
    };
  }

  if (LONE_MODIFIER_CODES.has(code) || LONE_MODIFIER_KEYS.has(key)) {
    const heldCtrl =
      ctrlKey || code === "ControlLeft" || code === "ControlRight" || key === "Control";
    const heldAlt =
      altKey ||
      code === "AltLeft" ||
      code === "AltRight" ||
      key === "Alt" ||
      key === "AltGraph";
    const heldShift =
      shiftKey || code === "ShiftLeft" || code === "ShiftRight" || key === "Shift";
    const heldMeta =
      metaKey || code === "MetaLeft" || code === "MetaRight" || key === "Meta" || key === "OS";

    const tokens: string[] = [];
    if (isMac) {
      if (heldCtrl) tokens.push("⌃");
      if (heldAlt) tokens.push("⌥");
      if (heldShift) tokens.push("⇧");
      if (heldMeta) tokens.push("⌘");
    } else {
      if (heldCtrl) tokens.push("Ctrl");
      if (heldAlt) tokens.push("Alt");
      if (heldMeta) tokens.push("Meta");
      if (heldShift) tokens.push("Shift");
    }
    return {
      kind: "modifier_only",
      label: tokens.length > 0 ? `${tokens.join(" + ")} + …` : "请按下主键…",
      hint: "组合键请同时按下主键（如 ⌥+Space），或直接按任意单键（如 F5、`、Space 等）",
    };
  }

  const mainKey = code ? codeToMainKey(code) : fallbackKeyToMainKey(key);
  if (!mainKey) {
    return {
      kind: "unsupported",
      message: "当前按键暂不支持作为全局热键，请改用其他单键或组合键",
    };
  }

  const mods: string[] = [];
  if (isMac) {
    if (metaKey) mods.push("Command");
    if (ctrlKey) mods.push("Control");
    if (altKey) mods.push("Alt");
    if (shiftKey) mods.push("Shift");
  } else {
    if (ctrlKey) mods.push("Control");
    if (altKey) mods.push("Alt");
    if (metaKey) mods.push("Super");
    if (shiftKey) mods.push("Shift");
  }

  const rawAccel = mods.length > 0 ? `${mods.join("+")}+${mainKey}` : mainKey;
  const normalized = normalizeVoiceHotkey(rawAccel);
  if (!normalized.ok || !normalized.accelerator) {
    return {
      kind: "unsupported",
      message: normalized.error || "当前按键暂不支持作为全局热键，请改用其他单键或组合键",
    };
  }
  return {
    kind: "accelerator",
    accelerator: normalized.accelerator,
    isSinglePrintable: isSinglePrintableVoiceHotkey(normalized.accelerator),
  };
}

export function formatVoiceHotkeyTokens(accelerator: string, platform = ""): string[] {
  const norm = normalizeVoiceHotkey(accelerator);
  if (!norm.ok || !norm.accelerator) return [];
  const parts = norm.accelerator.split("+");
  const mainKey = parts[parts.length - 1];
  const modSet = new Set(parts.slice(0, -1));
  const tokens: string[] = [];

  if (isMacPlatform(platform)) {
    if (modSet.has("Control")) tokens.push("⌃");
    if (modSet.has("Alt")) tokens.push("⌥");
    if (modSet.has("Shift")) tokens.push("⇧");
    if (modSet.has("CommandOrControl") || modSet.has("Command") || modSet.has("Super")) {
      tokens.push("⌘");
    }
    tokens.push(MAC_KEY_SYMBOLS[mainKey] ?? mainKey);
    return tokens;
  }

  if (modSet.has("CommandOrControl") || modSet.has("Control")) tokens.push("Ctrl");
  if (modSet.has("Alt")) tokens.push("Alt");
  if (modSet.has("Command") || modSet.has("Super")) tokens.push("Meta");
  if (modSet.has("Shift")) tokens.push("Shift");
  tokens.push(mainKey === "Plus" ? "+" : mainKey);
  return tokens;
}

export function formatVoiceHotkeyDisplay(accelerator: string, platform = ""): string {
  const tokens = formatVoiceHotkeyTokens(accelerator, platform);
  if (tokens.length === 0) return "";
  return isMacPlatform(platform) ? tokens.join("") : tokens.join("+");
}
