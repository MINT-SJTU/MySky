"use strict";

const { contextBridge, ipcRenderer } = require("electron");

function bindChannel(channel, listener) {
  const wrapped = (_event, payload) => listener(payload);
  ipcRenderer.on(channel, wrapped);
  return () => ipcRenderer.removeListener(channel, wrapped);
}

contextBridge.exposeInMainWorld("myskyDesktop", {
  getConfig: () => ipcRenderer.invoke("shell:get-config"),
  getVoiceHotkeyState: () => ipcRenderer.invoke("shell:get-voice-hotkey-state"),
  syncVoiceHotkey: (payload) => ipcRenderer.invoke("shell:sync-voice-hotkey", payload),
  setHotkeyCapture: (active) => ipcRenderer.invoke("settings:set-hotkey-capture", Boolean(active)),
  copyText: (text) => ipcRenderer.invoke("shell:copy-text", String(text ?? "")),
  relaunchApp: (opts) =>
    ipcRenderer.invoke("app:relaunch", opts && opts.mode === "auto" ? { mode: "auto" } : undefined),
  openExternalUrl: (url) => ipcRenderer.invoke("shell:open-external", String(url ?? "")),
  setHudLayout: (layout) => ipcRenderer.sendSync("hud:set-layout", layout),
  setHudLayoutAsync: (layout) => ipcRenderer.invoke("hud:set-layout-async", layout),
  setHudIgnoreMouse: (ignore) => ipcRenderer.send("hud:set-ignore-mouse", Boolean(ignore)),
  setHudInteractiveRects: (rects) => ipcRenderer.send("hud:set-interactive-rects", rects),
  setHudPointerActive: (active) => {
    if (typeof active === "boolean") ipcRenderer.send("hud:set-pointer-active", active);
  },
  setTracePassthrough: (ignore) => ipcRenderer.send("hud:set-trace-passthrough", Boolean(ignore)),
  sendOverlayEvent: (event) => ipcRenderer.send("hud:overlay-event", event),
  moveHudBy: (dx, dy) => ipcRenderer.send("hud:move-by", { dx, dy }),
  showHudMenu: (state) => ipcRenderer.send("hud:show-menu", state),
  focusHud: (opts) => ipcRenderer.send("hud:focus", opts),
  releaseFocus: (opts) => ipcRenderer.send("hud:release-focus", opts),
  openTrace: () => ipcRenderer.send("hud:open-trace"),
  closeSettings: () => ipcRenderer.send("settings:close"),
  minimizeSettings: () => ipcRenderer.send("settings:minimize"),
  setSettingsDirty: (dirty) => ipcRenderer.send("settings:set-dirty", Boolean(dirty)),
  closeTrace: () => ipcRenderer.send("trace:close"),
  minimizeTrace: () => ipcRenderer.send("trace:minimize"),
  setTracePinned: (pinned) => ipcRenderer.invoke("trace:set-pinned", pinned),
  onToggleRecording: (cb) => bindChannel("hud:toggle-recording", cb),
  onToggleVoice: (cb) => bindChannel("hud:toggle-voice", cb),
  onEmergencyStop: (cb) => bindChannel("hud:emergency-stop", cb),
  onSyncMousePassthrough: (cb) => bindChannel("hud:sync-mouse-passthrough", cb),
  onOverlayEvent: (cb) => bindChannel("overlay:event", cb),
  onOverlayEnabled: (cb) => bindChannel("hud:overlay-enabled", cb),
  onTracePassthrough: (cb) => bindChannel("trace:passthrough", cb),
  onSettingsRefresh: (cb) => bindChannel("settings:refresh", cb),
  onVoiceHotkeyState: (cb) => bindChannel("shell:voice-hotkey-state", cb),
});
