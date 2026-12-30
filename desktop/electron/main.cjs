"use strict";

const crypto = require("node:crypto");
const fs = require("node:fs");
const http = require("node:http");
const net = require("node:net");
const path = require("node:path");
const { spawn, spawnSync } = require("node:child_process");
const electron = require("electron");
const {
  HUD_HOVER_POLL_MS,
  cursorToHudLocalPoint,
  decideHudIgnoreMouse,
  sanitizeInteractiveRects,
} = require("./hudPassthrough.cjs");
const {
  EMERGENCY_STOP_ACCELERATOR,
  createVoiceHotkeyController,
  getDefaultVoiceHotkey,
} = require("./voiceHotkey.cjs");

const { app, BrowserWindow, Menu, clipboard, ipcMain, screen } = electron;
const dialog = electron.dialog;
const globalShortcut = electron.globalShortcut;
const session = electron.session;

const PROJECT_ROOT = path.resolve(__dirname, "..", "..");
const DESKTOP_ROOT = path.resolve(__dirname, "..");
const RENDERER_DIST = path.join(DESKTOP_ROOT, "dist");
const PRELOAD_ENTRY = path.join(__dirname, "preload.cjs");
const DEFAULT_WEB_PREFS = Object.freeze({
  preload: PRELOAD_ENTRY,
  contextIsolation: true,
  nodeIntegration: false,
  sandbox: true,
  webSecurity: true,
});
const ENV_DATA_DIR = String(process.env.MYSKY_ELECTRON_DATA || "").trim();
const DATA_DIR = ENV_DATA_DIR
  ? path.resolve(ENV_DATA_DIR)
  : path.join(PROJECT_ROOT, ".electron-data");
const ALLOW_SCREEN_CAPTURE = /^(1|true|yes|on)$/i.test(
  String(process.env.MYSKY_ALLOW_SCREEN_CAPTURE || "").trim(),
);

const MARGIN_EDGE = 20;
const CAPSULE_W = 96;
const CAPSULE_H = 50;
const HUD_CANVAS_W = 392;
const HUD_CANVAS_H = 300;
const UI_TOKEN_HEADER = "x-mysky-ui-token";

try {
  fs.mkdirSync(DATA_DIR, { recursive: true });
} catch (err) {
  const detail = err instanceof Error ? err.message : String(err);
  throw new Error(`Failed to prepare Electron data directory '${DATA_DIR}': ${detail}`);
}
app.setPath("userData", DATA_DIR);
app.setPath("sessionData", DATA_DIR);

const shell = {
  hud: null,
  settings: null,
  trace: null,
  overlay: null,
  daemonChild: null,
  daemonOrigin: "",
  daemonWs: "",
  uiToken: "",
  runtimeKind: "desktop",
  pinned: true,
  tracePinned: true,
  traceClickThrough: false,
  overlayEnabled: true,
  overlayReady: false,
  overlayVisible: false,
  overlayPendingEvents: [],
  expanded: false,
  hudFixedCanvas: false,
  hudIgnoreMouse: false,
  hudInteractiveRects: null,
  hudPointerActive: false,
  hudMenuOpen: false,
  hudMenuSeq: 0,
  hudHoverTimer: null,
  hudContentW: CAPSULE_W,
  hudContentH: CAPSULE_H,
  stoleAppFocus: false,
  appActive: false,
  clientFocusEpoch: 0,
  anchorRight: 0,
  anchorBottom: 0,
  captureExclusionsDesiredJson: "",
  captureExclusionsSentJson: "",
  captureExclusionsInFlight: false,
  shuttingDown: false,
  relaunchInFlight: null,
  settingsDirty: false,
};

const voiceHotkeyController = createVoiceHotkeyController({
  globalShortcut,
  defaultAccelerator: getDefaultVoiceHotkey(process.platform),
  onTrigger: () => {
    if (shell.hud && !shell.hud.isDestroyed()) {
      shell.hud.webContents.send("hud:toggle-voice");
    }
  },
});

function broadcastVoiceHotkeyState(state) {
  if (
    shell.settings &&
    !shell.settings.isDestroyed() &&
    shell.settings.webContents &&
    typeof shell.settings.webContents.send === "function"
  ) {
    shell.settings.webContents.send("shell:voice-hotkey-state", state);
  }
  if (
    shell.hud &&
    !shell.hud.isDestroyed() &&
    shell.hud.webContents &&
    typeof shell.hud.webContents.send === "function"
  ) {
    shell.hud.webContents.send("shell:voice-hotkey-state", state);
  }
}

async function resolveVoiceHotkeyState(localState, prefetchedNativeStatus) {
  const base = {
    ok: Boolean(localState.ok),
    enabled: Boolean(localState.enabled),
    active: Boolean(localState.active),
    suspended: Boolean(localState.suspended),
    accelerator: String(localState.accelerator || ""),
    error: String(localState.error || ""),
  };
  if (!localState.delegatedToNative) {
    return base;
  }
  const nativeStatus =
    prefetchedNativeStatus &&
    typeof prefetchedNativeStatus === "object" &&
    typeof prefetchedNativeStatus.backend === "string"
      ? prefetchedNativeStatus
      : await queryDaemonHotkeyStatus(shell.daemonOrigin, shell.uiToken);
  if (!nativeStatus || typeof nativeStatus !== "object") {
    return {
      ok: false,
      enabled: true,
      active: false,
      suspended: base.suspended,
      accelerator: base.accelerator,
      error: "本地热键服务未就绪，请重启 MySky 或改绑其他单键",
    };
  }
  const ok = Boolean(nativeStatus.ok);
  const suspended = Boolean(base.suspended || nativeStatus.suspended);
  return {
    ok,
    enabled: true,
    active: Boolean(ok && !suspended && nativeStatus.active),
    suspended,
    accelerator:
      typeof nativeStatus.accelerator === "string" && nativeStatus.accelerator
        ? nativeStatus.accelerator
        : base.accelerator,
    error: typeof nativeStatus.error === "string" ? nativeStatus.error : "",
  };
}

function resumeVoiceHotkeyCaptureIfSuspended() {
  if (!voiceHotkeyController.getState().suspended) return;
  const localState = voiceHotkeyController.setCaptureSuspended(false);
  void postDaemonHotkeyCapture(shell.daemonOrigin, shell.uiToken, false)
    .then((nativeStatus) => resolveVoiceHotkeyState(localState, nativeStatus))
    .then((state) => {
      broadcastVoiceHotkeyState(state);
    })
    .catch(() => {});
}

function parseSafeExternalHttpsUrl(rawUrl) {
  if (typeof rawUrl !== "string") return null;
  const trimmed = rawUrl.trim();
  if (!trimmed || /[\u0000-\u001f\u007f]/.test(trimmed)) return null;
  try {
    const parsed = new URL(trimmed);
    if (parsed.protocol !== "https:") return null;
    if (!parsed.hostname) return null;
    if (parsed.username || parsed.password) return null;
    return parsed.toString();
  } catch (_err) {
    return null;
  }
}

function formatMenuVersion(raw) {
  const clean = typeof raw === "string" ? raw.trim() : "";
  if (!clean) return "";
  if (/^v/i.test(clean)) return `v${clean.slice(1)}`;
  return /^\d/.test(clean) ? `v${clean}` : clean;
}

function queryDaemonStatus(origin, token) {
  return new Promise((resolve) => {
    if (!origin || !token) {
      resolve(null);
      return;
    }
    const headers = { [UI_TOKEN_HEADER]: token };
    const req = http.get(`${origin}/api/status`, { timeout: 1000, headers }, (res) => {
      const chunks = [];
      res.on("data", (chunk) => chunks.push(chunk));
      res.on("end", () => {
        if (res.statusCode !== 200) {
          resolve({ _httpStatus: res.statusCode });
          return;
        }
        try {
          const parsed = JSON.parse(Buffer.concat(chunks).toString("utf8"));
          resolve(parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : null);
        } catch (_err) {
          resolve(null);
        }
      });
      res.on("error", () => resolve(null));
    });
    req.on("error", () => resolve(null));
    req.on("timeout", () => {
      if (typeof req.destroy === "function") req.destroy();
      resolve(null);
    });
  });
}

function queryDaemonSettings(origin, token) {
  return new Promise((resolve) => {
    if (!origin || !token) {
      resolve(null);
      return;
    }
    const headers = { [UI_TOKEN_HEADER]: token };
    const req = http.get(`${origin}/api/settings`, { timeout: 1000, headers }, (res) => {
      const chunks = [];
      res.on("data", (chunk) => chunks.push(chunk));
      res.on("end", () => {
        if (res.statusCode !== 200) {
          resolve(null);
          return;
        }
        try {
          const parsed = JSON.parse(Buffer.concat(chunks).toString("utf8"));
          resolve(parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : null);
        } catch (_err) {
          resolve(null);
        }
      });
      res.on("error", () => resolve(null));
    });
    req.on("error", () => resolve(null));
    req.on("timeout", () => {
      if (typeof req.destroy === "function") req.destroy();
      resolve(null);
    });
  });
}

function queryDaemonHotkeyStatus(origin, token) {
  return new Promise((resolve) => {
    if (!origin || !token) {
      resolve(null);
      return;
    }
    const headers = { [UI_TOKEN_HEADER]: token };
    const req = http.get(`${origin}/api/voice-hotkey/status`, { timeout: 1000, headers }, (res) => {
      const chunks = [];
      res.on("data", (chunk) => chunks.push(chunk));
      res.on("end", () => {
        if (res.statusCode !== 200) {
          resolve(null);
          return;
        }
        try {
          const parsed = JSON.parse(Buffer.concat(chunks).toString("utf8"));
          resolve(parsed && typeof parsed === "object" && !Array.isArray(parsed) ? parsed : null);
        } catch (_err) {
          resolve(null);
        }
      });
      res.on("error", () => resolve(null));
    });
    req.on("error", () => resolve(null));
    req.on("timeout", () => {
      if (typeof req.destroy === "function") req.destroy();
      resolve(null);
    });
  });
}

function postDaemonHotkeyCapture(origin, token, suspended) {
  return new Promise((resolve) => {
    if (!origin || !token) {
      resolve(null);
      return;
    }
    const parsed = new URL(`${origin}/api/voice-hotkey/capture`);
    const bodyJson = JSON.stringify({ suspended: Boolean(suspended) });
    const headers = {
      [UI_TOKEN_HEADER]: token,
      "Content-Type": "application/json",
      "Content-Length": String(Buffer.byteLength(bodyJson, "utf8")),
    };
    const req = http.request(
      {
        hostname: parsed.hostname,
        port: parsed.port,
        path: parsed.pathname,
        method: "POST",
        timeout: 1500,
        headers,
      },
      (res) => {
        const chunks = [];
        if (typeof res.on === "function") {
          res.on("data", (chunk) => chunks.push(chunk));
          res.on("end", () => {
            if (res.statusCode !== 200) {
              resolve(null);
              return;
            }
            try {
              const out = JSON.parse(Buffer.concat(chunks).toString("utf8"));
              resolve(out && typeof out === "object" ? out : null);
            } catch (_err) {
              resolve(null);
            }
          });
        } else {
          if (typeof res.resume === "function") res.resume();
          resolve(res.statusCode === 200 ? { ok: true } : null);
        }
      },
    );
    req.on("error", () => resolve(null));
    req.on("timeout", () => {
      if (typeof req.destroy === "function") req.destroy();
      resolve(null);
    });
    req.end(bodyJson);
  });
}

async function relaunchMySkyApp(opts) {
  const isAuto = Boolean(opts && opts.mode === "auto");
  if (shell.relaunchInFlight) return shell.relaunchInFlight;
  if (shell.settingsDirty && shell.settings && !shell.settings.isDestroyed()) {
    openPreferencesWindow();
    return false;
  }
  let finishedEarly = false;
  const pending = (async () => {
    let status = null;
    try {
      status = await queryDaemonStatus(shell.daemonOrigin, shell.uiToken);
    } catch (_err) {
      status = null;
    }
    if (isAuto) {
      // Auto-relaunch is fail-closed: only proceed when the daemon explicitly reports
      // HTTP 200 JSON with both no active task and no active voice model download.
      const explicitlyIdle =
        Boolean(status) &&
        !status._httpStatus &&
        status.active === false &&
        status.voice_model_downloading === false;
      if (!explicitlyIdle) {
        finishedEarly = true;
        shell.relaunchInFlight = null;
        return false;
      }
    } else if (
      status &&
      !status._httpStatus &&
      (status.active === true || status.voice_model_downloading === true)
    ) {
      finishedEarly = true;
      shell.relaunchInFlight = null;
      return false;
    }
    if (shell.settingsDirty && shell.settings && !shell.settings.isDestroyed()) {
      openPreferencesWindow();
      finishedEarly = true;
      shell.relaunchInFlight = null;
      return false;
    }
    try {
      await postDaemonStop(shell.daemonOrigin, shell.uiToken);
    } catch (_err) {
      // Best-effort stop before relaunch
    }
    try {
      if (typeof app.relaunch === "function") {
        app.relaunch();
      }
      shell.shuttingDown = true;
      if (typeof app.quit === "function") {
        app.quit();
      }
      return true;
    } catch (_err) {
      finishedEarly = true;
      shell.relaunchInFlight = null;
      return false;
    }
  })();
  if (!finishedEarly) {
    shell.relaunchInFlight = pending;
  }
  return pending;
}

function clampNumber(val, lo, hi) {
  return Math.max(lo, Math.min(hi, val));
}

function reserveLoopbackPort() {
  return new Promise((resolve, reject) => {
    const probe = net.createServer();
    probe.unref();
    probe.on("error", reject);
    probe.listen(0, "127.0.0.1", () => {
      const addr = probe.address();
      const port = typeof addr === "object" && addr ? addr.port : 0;
      probe.close(() => resolve(port));
    });
  });
}

function resolvePythonExecutable() {
  const explicit = (process.env.MYSKY_PYTHON || "").trim();
  if (explicit) return explicit;
  const venvBins = [
    path.join(PROJECT_ROOT, ".venv", "bin", "python"),
    path.join(PROJECT_ROOT, ".venv", "Scripts", "python.exe"),
  ];
  for (const candidate of venvBins) {
    if (fs.existsSync(candidate)) return candidate;
  }
  return process.platform === "win32" ? "python" : "python3";
}

function queryDaemonHealth(origin, token) {
  return new Promise((resolve) => {
    const headers = token ? { [UI_TOKEN_HEADER]: token } : {};
    const req = http.get(`${origin}/api/health`, { timeout: 1000, headers }, (res) => {
      const chunks = [];
      res.on("data", (chunk) => chunks.push(chunk));
      res.on("end", () => {
        if (res.statusCode !== 200) {
          resolve(null);
          return;
        }
        try {
          const parsed = JSON.parse(Buffer.concat(chunks).toString("utf8"));
          if (parsed && parsed.ok === true && parsed.service === "mysky-ui") {
            resolve(parsed);
            return;
          }
        } catch (_err) {
          // Ignore malformed health payload
        }
        resolve(null);
      });
    });
    req.on("error", () => resolve(null));
    req.on("timeout", () => {
      req.destroy();
      resolve(null);
    });
  });
}

function postDaemonRequest(origin, token, endpointPath, bodyJson) {
  return new Promise((resolve) => {
    if (!origin || !token) {
      resolve(false);
      return;
    }
    const parsed = new URL(`${origin}${endpointPath}`);
    const hasBody = typeof bodyJson === "string";
    const headers = {
      [UI_TOKEN_HEADER]: token,
      ...(hasBody ? { "Content-Type": "application/json" } : {}),
      "Content-Length": hasBody ? String(Buffer.byteLength(bodyJson, "utf8")) : "0",
    };
    const req = http.request(
      {
        hostname: parsed.hostname,
        port: parsed.port,
        path: parsed.pathname,
        method: "POST",
        timeout: 1500,
        headers,
      },
      (res) => {
        if (typeof res.resume === "function") res.resume();
        resolve(res.statusCode === 200);
      },
    );
    req.on("error", () => resolve(false));
    req.on("timeout", () => {
      if (typeof req.destroy === "function") req.destroy();
      resolve(false);
    });
    if (hasBody) {
      req.end(bodyJson);
    } else {
      req.end();
    }
  });
}

function postDaemonStop(origin, token) {
  return postDaemonRequest(origin, token, "/api/stop");
}

function extractNativeWindowId(win) {
  if (!win || win.isDestroyed() || typeof win.getMediaSourceId !== "function") {
    return null;
  }
  try {
    const raw = String(win.getMediaSourceId() || "");
    const match = /^window:(\d+):/.exec(raw);
    if (!match) return null;
    const id = Number.parseInt(match[1], 10);
    return Number.isSafeInteger(id) && id > 0 && id <= 0xffffffff ? id : null;
  } catch (_err) {
    return null;
  }
}

function postCaptureExclusions(origin, token, bodyJson) {
  return postDaemonRequest(origin, token, "/api/capture-exclusions", bodyJson);
}

function buildCaptureExclusionsPayload({ clear = false } = {}) {
  if (clear) {
    return JSON.stringify({ window_ids: [], owner_pid: null });
  }
  const seen = new Set();
  for (const win of [shell.hud, shell.trace, shell.overlay]) {
    const wid = extractNativeWindowId(win);
    if (wid !== null) seen.add(wid);
  }
  const ownerPid =
    Number.isSafeInteger(process.pid) && process.pid > 0 && process.pid <= 0x7fffffff
      ? process.pid
      : null;
  return JSON.stringify({
    window_ids: Array.from(seen).sort((a, b) => a - b),
    owner_pid: ownerPid,
  });
}

function flushCaptureExclusions() {
  if (shell.captureExclusionsInFlight) return;
  const targetJson = shell.captureExclusionsDesiredJson;
  if (!targetJson || targetJson === shell.captureExclusionsSentJson) return;
  if (!shell.daemonOrigin || !shell.uiToken) return;
  shell.captureExclusionsInFlight = true;
  void postCaptureExclusions(shell.daemonOrigin, shell.uiToken, targetJson)
    .then((ok) => {
      if (ok) {
        shell.captureExclusionsSentJson = targetJson;
      }
    })
    .finally(() => {
      shell.captureExclusionsInFlight = false;
      if (
        shell.captureExclusionsDesiredJson &&
        shell.captureExclusionsDesiredJson !== targetJson
      ) {
        flushCaptureExclusions();
      }
    });
}

function syncCaptureExclusions(opts) {
  if (!ALLOW_SCREEN_CAPTURE || process.platform !== "darwin") return;
  if (!shell.daemonOrigin || !shell.uiToken) return;
  const clear = Boolean((opts && opts.clear) || shell.shuttingDown);
  shell.captureExclusionsDesiredJson = buildCaptureExclusionsPayload({ clear });
  flushCaptureExclusions();
}

async function waitForDaemonReady(origin, token, expectedRuntime, childRef, timeoutMs) {
  let exitInfo = null;
  let spawnErr = null;
  if (childRef && typeof childRef.once === "function") {
    childRef.once("error", (err) => {
      spawnErr = err;
    });
    childRef.once("exit", (code, signal) => {
      exitInfo = { code, signal };
    });
  }
  const deadline = Date.now() + timeoutMs;
  while (Date.now() < deadline) {
    if (spawnErr) {
      throw new Error(`Failed to launch MySky UI daemon: ${spawnErr.message || spawnErr}`);
    }
    if (exitInfo) {
      throw new Error(
        `MySky UI daemon exited prematurely (code=${exitInfo.code}, signal=${exitInfo.signal})`,
      );
    }
    const info = await queryDaemonHealth(origin, token);
    if (info) {
      if (info.runtime !== expectedRuntime) {
        throw new Error(
          `MySky UI daemon runtime mismatch: expected ${expectedRuntime}, got ${info.runtime}`,
        );
      }
      return info;
    }
    await new Promise((r) => setTimeout(r, 150));
  }
  throw new Error(`Timed out waiting for MySky UI daemon at ${origin}`);
}

function parseLoopbackOrigin(raw) {
  const url = new URL(raw);
  const host = url.hostname.toLowerCase();
  if (!["http:", "https:"].includes(url.protocol)) {
    throw new Error("Only HTTP/HTTPS daemon URLs are permitted");
  }
  if (!["127.0.0.1", "localhost", "::1", "[::1]"].includes(host)) {
    throw new Error(`Refusing non-loopback UI daemon host: ${host}`);
  }
  if (url.username || url.password) {
    throw new Error("UI daemon URL must not include credentials");
  }
  return url.origin;
}

async function bootstrapDaemon() {
  const wantVirtual = ["1", "true", "yes"].includes(
    String(process.env.MYSKY_VIRTUAL || "").trim().toLowerCase(),
  );
  const expectedRuntime = wantVirtual ? "virtual" : "desktop";
  const externalHttp = (process.env.MYSKY_UI_HTTP || "").trim();
  const externalToken = (process.env.MYSKY_UI_TOKEN || "").trim();

  if (externalHttp) {
    if (!externalToken) {
      throw new Error("MYSKY_UI_HTTP requires MYSKY_UI_TOKEN for authenticated daemon reuse");
    }
    const origin = parseLoopbackOrigin(externalHttp);
    const health = await queryDaemonHealth(origin, externalToken);
    if (health && health.runtime === expectedRuntime) {
      shell.daemonOrigin = origin;
      shell.daemonWs = `${origin.replace(/^http/, "ws")}/ws/hud`;
      shell.uiToken = externalToken;
      shell.runtimeKind = health.runtime;
      return;
    }
    throw new Error(
      `External UI daemon at ${origin} failed authenticated health/runtime check (expected ${expectedRuntime})`,
    );
  }

  const port = await reserveLoopbackPort();
  const origin = `http://127.0.0.1:${port}`;
  const token = externalToken || crypto.randomBytes(32).toString("base64url");
  const pyBin = resolvePythonExecutable();
  const spawnArgs = ["-m", "mysky", "ui", "--host", "127.0.0.1", "--port", String(port)];
  if (wantVirtual) spawnArgs.push("--virtual");
  const gatewayUrl = (process.env.MYSKY_GATEWAY_URL || "").trim();
  if (gatewayUrl) spawnArgs.push("--gateway-url", gatewayUrl);

  const childEnv = {
    ...process.env,
    MYSKY_UI_TOKEN: token,
    MYSKY_UI_DIST: RENDERER_DIST,
  };
  if (
    ALLOW_SCREEN_CAPTURE &&
    process.platform === "darwin" &&
    Number.isSafeInteger(process.pid) &&
    process.pid > 0 &&
    process.pid <= 0x7fffffff
  ) {
    childEnv.MYSKY_CAPTURE_EXCLUDE_PID = String(process.pid);
  } else {
    delete childEnv.MYSKY_CAPTURE_EXCLUDE_PID;
  }
  const isWin = process.platform === "win32";
  if (
    (isWin || process.platform === "darwin") &&
    Number.isSafeInteger(process.pid) &&
    process.pid > 0 &&
    process.pid <= 0x7fffffff
  ) {
    childEnv.MYSKY_SHELL_PID = String(process.pid);
  }
  const proc = spawn(pyBin, spawnArgs, {
    cwd: PROJECT_ROOT,
    env: childEnv,
    stdio: isWin ? ["ignore", "pipe", "pipe"] : "inherit",
    ...(isWin ? { windowsHide: true } : {}),
  });
  if (isWin) {
    if (proc.stdout && process.stdout) proc.stdout.pipe(process.stdout);
    if (proc.stderr && process.stderr) proc.stderr.pipe(process.stderr);
  }
  shell.daemonChild = proc;
  if (typeof proc.once === "function") {
    proc.once("exit", () => {
      if (shell.daemonChild === proc) {
        shell.daemonChild = null;
      }
    });
  }

  const health = await waitForDaemonReady(origin, token, expectedRuntime, proc, 12000);
  shell.daemonOrigin = origin;
  shell.daemonWs = `ws://127.0.0.1:${port}/ws/hud`;
  shell.uiToken = token;
  shell.runtimeKind = health.runtime;
}

function lockWindowNavigation(win) {
  win.webContents.setWindowOpenHandler(() => ({ action: "deny" }));
  win.webContents.on("will-navigate", (ev, targetUrl) => {
    try {
      if (new URL(targetUrl).origin !== shell.daemonOrigin) {
        ev.preventDefault();
      }
    } catch (_err) {
      ev.preventDefault();
    }
  });
}

function isAuthorizedIpc(event, expectedWin) {
  if (!expectedWin || expectedWin.isDestroyed()) return false;
  if (event.sender !== expectedWin.webContents) return false;
  const frame = event.senderFrame;
  if (!frame || frame !== expectedWin.webContents.mainFrame) return false;
  if (!shell.daemonOrigin) return false;
  try {
    return new URL(frame.url).origin === shell.daemonOrigin;
  } catch (_err) {
    return false;
  }
}

function isAnyShellWindow(event) {
  return (
    isAuthorizedIpc(event, shell.hud) ||
    isAuthorizedIpc(event, shell.settings) ||
    isAuthorizedIpc(event, shell.trace)
  );
}

function hudWorkAreaForMove(rawRight, rawBottom, visibleW, visibleH, dx, dy) {
  const centerX = Math.round(rawRight - visibleW / 2);
  const centerY = Math.round(rawBottom - visibleH / 2);
  const probeX = dx > 0 ? Math.round(rawRight) : dx < 0 ? Math.round(rawRight - visibleW) : centerX;
  const probeY =
    dy > 0 ? Math.round(rawBottom) : dy < 0 ? Math.round(rawBottom - visibleH) : centerY;
  if (typeof screen.getDisplayNearestPoint === "function") {
    const nearest = screen.getDisplayNearestPoint({ x: probeX, y: probeY });
    if (nearest && nearest.workArea) return nearest.workArea;
  }
  return currentWorkArea();
}

function clampAnchorInDisplays(rawRight, rawBottom, visibleW, visibleH, area) {
  const displays = typeof screen.getAllDisplays === "function" ? screen.getAllDisplays() : [];
  const otherWorkAreas = [];
  for (const disp of displays) {
    const wa = disp && disp.workArea;
    if (!wa) continue;
    if (wa.x === area.x && wa.y === area.y && wa.width === area.width && wa.height === area.height) {
      continue;
    }
    otherWorkAreas.push(wa);
  }

  // Step 1: clamp vertical motion; only cross a top/bottom seam where the adjacent
  // display actually spans the capsule's horizontal footprint.
  const rawLeft = rawRight - visibleW;
  let topNeighbor = null;
  let bottomNeighbor = null;
  for (const wa of otherWorkAreas) {
    const fitsX = rawLeft >= wa.x + 8 && rawRight <= wa.x + wa.width - 8;
    if (!fitsX) continue;
    if (Math.abs(wa.y + wa.height - area.y) <= 2) topNeighbor = wa;
    if (Math.abs(wa.y - (area.y + area.height)) <= 2) bottomNeighbor = wa;
  }
  const minBottom = topNeighbor ? topNeighbor.y + 8 + visibleH : area.y + 8 + visibleH;
  const maxBottom = bottomNeighbor ? bottomNeighbor.y + bottomNeighbor.height - 8 : area.y + area.height - 8;
  const nextBottom = clampNumber(Math.round(rawBottom), minBottom, maxBottom);

  // If vertical motion crossed into a vertical neighbor, evaluate horizontal seams against it.
  let activeArea = area;
  if (topNeighbor && nextBottom - visibleH < area.y) {
    activeArea = topNeighbor;
  } else if (bottomNeighbor && nextBottom > area.y + area.height) {
    activeArea = bottomNeighbor;
  }

  // Step 2: clamp horizontal motion; only cross a left/right seam where the adjacent
  // display actually spans the capsule's clamped vertical footprint.
  const nextTop = nextBottom - visibleH;
  let leftNeighbor = null;
  let rightNeighbor = null;
  for (const disp of displays) {
    const wa = disp && disp.workArea;
    if (!wa) continue;
    if (
      wa.x === activeArea.x &&
      wa.y === activeArea.y &&
      wa.width === activeArea.width &&
      wa.height === activeArea.height
    ) {
      continue;
    }
    const fitsY = nextTop >= wa.y + 8 && nextBottom <= wa.y + wa.height - 8;
    if (!fitsY) continue;
    if (Math.abs(wa.x + wa.width - activeArea.x) <= 2) leftNeighbor = wa;
    if (Math.abs(wa.x - (activeArea.x + activeArea.width)) <= 2) rightNeighbor = wa;
  }
  const minRight = leftNeighbor ? leftNeighbor.x + 8 + visibleW : activeArea.x + 8 + visibleW;
  const maxRight = rightNeighbor
    ? rightNeighbor.x + rightNeighbor.width - 8
    : activeArea.x + activeArea.width - 8;
  const nextRight = clampNumber(Math.round(rawRight), minRight, maxRight);

  return { right: nextRight, bottom: nextBottom };
}

function currentWorkArea() {
  if (shell.hud && !shell.hud.isDestroyed() && typeof shell.hud.getBounds === "function") {
    const b = shell.hud.getBounds();
    if (shell.hudFixedCanvas) {
      const vw = Math.min(b.width, shell.hudContentW || CAPSULE_W);
      const vh = Math.min(b.height, shell.hudContentH || CAPSULE_H);
      return screen.getDisplayMatching({
        x: b.x + b.width - vw,
        y: b.y + b.height - vh,
        width: vw,
        height: vh,
      }).workArea;
    }
    return screen.getDisplayMatching(b).workArea;
  }
  return screen.getPrimaryDisplay().workArea;
}

function applyHudIgnoreMouse(ignore, opts) {
  const next = Boolean(ignore);
  if (!shell.hud || shell.hud.isDestroyed() || !shell.hudFixedCanvas) {
    shell.hudIgnoreMouse = false;
    return;
  }
  const force = Boolean(opts && opts.force);
  if (!force && shell.hudIgnoreMouse === next) return;
  shell.hudIgnoreMouse = next;
  if (typeof shell.hud.setIgnoreMouseEvents === "function") {
    if (next) {
      shell.hud.setIgnoreMouseEvents(true, { forward: true });
    } else {
      shell.hud.setIgnoreMouseEvents(false);
    }
  }
}

function getHudZoomFactor(win) {
  if (!win || win.isDestroyed() || !win.webContents) return 1;
  if (typeof win.webContents.getZoomFactor !== "function") return 1;
  try {
    const z = Number(win.webContents.getZoomFactor());
    return Number.isFinite(z) && z > 0 ? z : 1;
  } catch (_err) {
    return 1;
  }
}

function stopHudHoverPoller() {
  if (shell.hudHoverTimer !== null) {
    clearInterval(shell.hudHoverTimer);
    shell.hudHoverTimer = null;
  }
}

function syncHudMousePassthrough(opts) {
  if (!shell.hudFixedCanvas) return;
  const win = shell.hud;
  if (!win || win.isDestroyed()) {
    stopHudHoverPoller();
    shell.hudIgnoreMouse = false;
    return;
  }
  const hudVisible = typeof win.isVisible === "function" ? Boolean(win.isVisible()) : true;
  const hudMinimized = typeof win.isMinimized === "function" ? Boolean(win.isMinimized()) : false;
  let cursor = null;
  let bounds = null;
  if (hudVisible && !hudMinimized && !shell.hudPointerActive && !shell.hudMenuOpen) {
    try {
      if (typeof screen.getCursorScreenPoint === "function") {
        cursor = screen.getCursorScreenPoint();
      }
      if (typeof win.getBounds === "function") {
        bounds = win.getBounds();
      }
    } catch (_err) {
      cursor = null;
      bounds = null;
    }
  }
  const shouldIgnore = decideHudIgnoreMouse({
    hudDestroyed: false,
    hudVisible,
    hudMinimized,
    pointerActive: shell.hudPointerActive,
    menuOpen: shell.hudMenuOpen,
    cursor,
    bounds,
    interactiveRects: shell.hudInteractiveRects,
    contentW: shell.hudContentW || CAPSULE_W,
    contentH: shell.hudContentH || CAPSULE_H,
    zoomFactor: getHudZoomFactor(win),
  });
  applyHudIgnoreMouse(shouldIgnore, opts);
}

function startHudHoverPoller() {
  stopHudHoverPoller();
  if (!shell.hudFixedCanvas || !shell.hud || shell.hud.isDestroyed() || shell.shuttingDown) {
    return;
  }
  const timer = setInterval(() => {
    if (!shell.hudFixedCanvas || !shell.hud || shell.hud.isDestroyed() || shell.shuttingDown) {
      stopHudHoverPoller();
      return;
    }
    syncHudMousePassthrough();
  }, HUD_HOVER_POLL_MS);
  if (timer && typeof timer.unref === "function") {
    timer.unref();
  }
  shell.hudHoverTimer = timer;
}

function placeHudAnchored(width, height) {
  if (!shell.hud || shell.hud.isDestroyed()) return;
  const area = currentWorkArea();
  const maxW = Math.max(CAPSULE_W, Math.min(460, area.width - 24));
  const maxH = Math.max(CAPSULE_H, Math.min(440, area.height - 24));
  const visibleW = clampNumber(Math.round(width), CAPSULE_W, maxW);
  const visibleH = clampNumber(Math.round(height), CAPSULE_H, maxH);
  shell.hudContentW = visibleW;
  shell.hudContentH = visibleH;
  const minW = shell.hudFixedCanvas ? Math.min(HUD_CANVAS_W, maxW) : CAPSULE_W;
  const minH = shell.hudFixedCanvas ? Math.min(HUD_CANVAS_H, maxH) : CAPSULE_H;
  const targetW = clampNumber(Math.max(visibleW, minW), minW, maxW);
  const targetH = clampNumber(Math.max(visibleH, minH), minH, maxH);
  const clampedRight = clampNumber(
    Math.round(shell.anchorRight),
    area.x + 8 + visibleW,
    area.x + area.width - 8,
  );
  const clampedBottom = clampNumber(
    Math.round(shell.anchorBottom),
    area.y + 8 + visibleH,
    area.y + area.height - 8,
  );
  const left = clampedRight - targetW;
  const top = clampedBottom - targetH;
  if (typeof shell.hud.getBounds === "function") {
    const cur = shell.hud.getBounds();
    if (
      cur &&
      cur.x === left &&
      cur.y === top &&
      cur.width === targetW &&
      cur.height === targetH
    ) {
      if (shell.hudFixedCanvas) {
        syncHudMousePassthrough();
      }
      return;
    }
  }
  if (typeof shell.hud.setBounds === "function") {
    shell.hud.setBounds({ x: left, y: top, width: targetW, height: targetH }, false);
  }
  if (shell.hudFixedCanvas) {
    syncHudMousePassthrough();
  }
}

function applyFloatingSpacePinning(win, opts) {
  if (!win || win.isDestroyed()) return;
  const pinned = opts ? opts.pinned !== false : true;
  const level = (opts && opts.level) || "screen-saver";
  const relativeLevel = opts && typeof opts.relativeLevel === "number" ? opts.relativeLevel : 0;
  if (process.platform === "darwin" && typeof win.setVisibleOnAllWorkspaces === "function") {
    // Keep floating NSPanel windows visible across every Space including native macOS
    // Full-Screen App Spaces, without triggering Electron's process-type bounce.
    win.setVisibleOnAllWorkspaces(pinned, {
      visibleOnFullScreen: pinned,
      skipTransformProcessType: true,
    });
  }
  if (typeof win.setAlwaysOnTop === "function") {
    if (pinned) {
      win.setAlwaysOnTop(true, level, relativeLevel);
    } else {
      win.setAlwaysOnTop(false, "normal");
    }
  }
}

function applyPinState(nextPinned) {
  shell.pinned = Boolean(nextPinned);
  applyFloatingSpacePinning(shell.hud, {
    pinned: shell.pinned,
    level: "screen-saver",
    relativeLevel: 1,
  });
}

function createHudWindow() {
  stopHudHoverPoller();
  const area = screen.getPrimaryDisplay().workArea;
  shell.anchorRight = area.x + area.width - MARGIN_EDGE;
  shell.anchorBottom = area.y + area.height - MARGIN_EDGE;
  shell.clientFocusEpoch = 0;
  shell.expanded = false;
  shell.hudFixedCanvas = false;
  shell.hudIgnoreMouse = false;
  shell.hudInteractiveRects = null;
  shell.hudPointerActive = false;
  shell.hudMenuOpen = false;
  shell.hudMenuSeq += 1;
  shell.hudContentW = CAPSULE_W;
  shell.hudContentH = CAPSULE_H;

  const protoHasClickThrough =
    process.platform === "darwin" &&
    typeof BrowserWindow.prototype?.setIgnoreMouseEvents === "function";
  const maxW = Math.max(CAPSULE_W, Math.min(460, area.width - 24));
  const maxH = Math.max(CAPSULE_H, Math.min(440, area.height - 24));
  const initialW = protoHasClickThrough ? Math.min(HUD_CANVAS_W, maxW) : CAPSULE_W;
  const initialH = protoHasClickThrough ? Math.min(HUD_CANVAS_H, maxH) : CAPSULE_H;

  const win = new BrowserWindow({
    ...(process.platform === "darwin" ? { type: "panel" } : {}),
    width: initialW,
    height: initialH,
    x: clampNumber(shell.anchorRight - initialW, area.x + 8, area.x + area.width - initialW - 8),
    y: clampNumber(shell.anchorBottom - initialH, area.y + 8, area.y + area.height - initialH - 8),
    frame: false,
    transparent: true,
    backgroundColor: "#00000000",
    hasShadow: false,
    resizable: false,
    movable: true,
    minimizable: false,
    maximizable: false,
    fullscreenable: false,
    skipTaskbar: true,
    focusable: false,
    alwaysOnTop: shell.pinned,
    show: false,
    webPreferences: { ...DEFAULT_WEB_PREFS },
  });

  if (typeof win.setContentProtection === "function") {
    // Exclude the floating HUD overlay (and its running spinner) from OS screen captures
    // (macOS NSWindow.sharingType = .none; Windows WDA_EXCLUDEFROMCAPTURE) so screen
    // capture / frame_digest / VLM grounding observe only the underlying desktop,
    // unless explicitly opted into screen recording via MYSKY_ALLOW_SCREEN_CAPTURE=1.
    win.setContentProtection(!ALLOW_SCREEN_CAPTURE);
  }
  applyFloatingSpacePinning(win, {
    pinned: shell.pinned,
    level: "screen-saver",
    relativeLevel: 1,
  });
  lockWindowNavigation(win);

  const resetHudRendererState = () => {
    if (shell.hud !== win) return;
    shell.hudPointerActive = false;
    shell.hudMenuOpen = false;
    shell.hudMenuSeq += 1;
    shell.hudInteractiveRects = null;
    if (shell.hudFixedCanvas) {
      syncHudMousePassthrough();
    }
  };
  if (win.webContents && typeof win.webContents.on === "function") {
    win.webContents.on("render-process-gone", resetHudRendererState);
    win.webContents.on("did-start-navigation", (_event, _url, isInPlace, isMainFrame) => {
      if (isMainFrame === false || isInPlace === true) return;
      resetHudRendererState();
    });
  }

  win.once("ready-to-show", () => {
    if (!win.isDestroyed()) {
      applyFloatingSpacePinning(win, {
        pinned: shell.pinned,
        level: "screen-saver",
        relativeLevel: 1,
      });
      win.showInactive();
      if (shell.hudFixedCanvas) {
        syncHudMousePassthrough({ force: true });
      }
      syncCaptureExclusions();
    }
  });
  win.on("show", () => {
    if (shell.hud === win && shell.hudFixedCanvas) {
      syncHudMousePassthrough();
    }
  });
  win.on("hide", () => {
    if (shell.hud === win) {
      shell.hudPointerActive = false;
      if (shell.hudFixedCanvas) {
        syncHudMousePassthrough();
      }
    }
  });
  win.on("blur", () => {
    if (shell.hud === win) {
      shell.hudPointerActive = false;
      if (shell.hudFixedCanvas) {
        syncHudMousePassthrough();
      }
    }
  });
  win.on("moved", () => {
    if (shell.hud === win && shell.hudFixedCanvas) {
      syncHudMousePassthrough();
    }
  });
  win.on("closed", () => {
    if (shell.hud !== win) return;
    stopHudHoverPoller();
    shell.hud = null;
    shell.hudFixedCanvas = false;
    shell.hudIgnoreMouse = false;
    shell.hudInteractiveRects = null;
    shell.hudPointerActive = false;
    shell.hudMenuOpen = false;
    shell.hudMenuSeq += 1;
    applyTraceClickThrough(false);
    syncCaptureExclusions();
  });

  shell.hud = win;
  shell.hudFixedCanvas =
    process.platform === "darwin" && typeof win.setIgnoreMouseEvents === "function";
  if (shell.hudFixedCanvas) {
    if (!protoHasClickThrough) {
      placeHudAnchored(HUD_CANVAS_W, HUD_CANVAS_H);
    }
    syncHudMousePassthrough({ force: true });
    startHudHoverPoller();
  }
  syncCaptureExclusions();
  win.loadURL(`${shell.daemonOrigin}/hud.html`);
}

function openPreferencesWindow() {
  if (shell.settings && !shell.settings.isDestroyed()) {
    if (shell.settings.isMinimized()) shell.settings.restore();
    if (process.platform === "darwin" && typeof app.focus === "function") {
      app.focus({ steal: true });
      shell.stoleAppFocus = true;
      shell.appActive = true;
    }
    shell.settings.show();
    shell.settings.focus();
    shell.settings.webContents.send("settings:refresh");
    return;
  }

  const win = new BrowserWindow({
    width: 780,
    height: 600,
    minWidth: 680,
    minHeight: 500,
    frame: false,
    transparent: true,
    backgroundColor: "#00000000",
    hasShadow: true,
    resizable: true,
    show: false,
    webPreferences: { ...DEFAULT_WEB_PREFS },
  });

  lockWindowNavigation(win);
  win.once("ready-to-show", () => {
    if (!win.isDestroyed()) {
      if (process.platform === "darwin" && typeof app.focus === "function") {
        app.focus({ steal: true });
        shell.stoleAppFocus = true;
        shell.appActive = true;
      }
      win.show();
      win.focus();
    }
  });
  win.on("close", (ev) => {
    if (!shell.shuttingDown) {
      ev.preventDefault();
      win.hide();
    }
  });
  win.on("hide", () => {
    resumeVoiceHotkeyCaptureIfSuspended();
  });
  win.on("blur", () => {
    resumeVoiceHotkeyCaptureIfSuspended();
  });
  win.on("closed", () => {
    shell.settings = null;
    shell.settingsDirty = false;
    resumeVoiceHotkeyCaptureIfSuspended();
  });

  shell.settings = win;
  win.loadURL(`${shell.daemonOrigin}/settings.html`);
}

function applyTracePinState(nextPinned) {
  shell.tracePinned = Boolean(nextPinned);
  applyFloatingSpacePinning(shell.trace, {
    pinned: shell.tracePinned,
    level: "screen-saver",
    relativeLevel: 0,
  });
}

function applyTraceClickThrough(nextIgnore) {
  shell.traceClickThrough = Boolean(nextIgnore);
  if (
    shell.trace &&
    !shell.trace.isDestroyed() &&
    typeof shell.trace.setIgnoreMouseEvents === "function"
  ) {
    shell.trace.setIgnoreMouseEvents(shell.traceClickThrough);
  }
  if (
    shell.trace &&
    !shell.trace.isDestroyed() &&
    shell.trace.webContents &&
    typeof shell.trace.webContents.send === "function"
  ) {
    shell.trace.webContents.send("trace:passthrough", shell.traceClickThrough);
  }
}

function showTraceWindow(win) {
  if (!win || win.isDestroyed()) return;
  applyFloatingSpacePinning(win, {
    pinned: shell.tracePinned,
    level: "screen-saver",
    relativeLevel: 0,
  });
  if (
    (shell.traceClickThrough || (process.platform === "darwin" && shell.tracePinned)) &&
    typeof win.showInactive === "function"
  ) {
    win.showInactive();
    if (shell.traceClickThrough && typeof win.setIgnoreMouseEvents === "function") {
      win.setIgnoreMouseEvents(true);
    }
    return;
  }
  win.show();
  win.focus();
}

function openTraceWindow() {
  if (shell.trace && !shell.trace.isDestroyed()) {
    if (typeof shell.trace.isMinimized === "function" && shell.trace.isMinimized()) {
      shell.trace.restore();
    }
    applyTraceClickThrough(shell.traceClickThrough);
    showTraceWindow(shell.trace);
    return;
  }

  const area = currentWorkArea();
  const width = Math.min(480, Math.max(400, area.width - 80));
  const height = Math.min(600, Math.max(400, area.height - 96));
  const win = new BrowserWindow({
    ...(process.platform === "darwin" ? { type: "panel" } : {}),
    width,
    height,
    minWidth: 400,
    minHeight: 340,
    x: area.x + area.width - width - 20,
    y: area.y + 44,
    frame: false,
    transparent: true,
    backgroundColor: "#00000000",
    hasShadow: true,
    resizable: true,
    fullscreenable: false,
    alwaysOnTop: shell.tracePinned,
    show: false,
    webPreferences: { ...DEFAULT_WEB_PREFS },
  });

  if (typeof win.setContentProtection === "function") {
    win.setContentProtection(!ALLOW_SCREEN_CAPTURE);
  }
  applyFloatingSpacePinning(win, {
    pinned: shell.tracePinned,
    level: "screen-saver",
    relativeLevel: 0,
  });
  if (shell.traceClickThrough && typeof win.setIgnoreMouseEvents === "function") {
    win.setIgnoreMouseEvents(true);
  }
  lockWindowNavigation(win);
  win.once("ready-to-show", () => {
    showTraceWindow(win);
    syncCaptureExclusions();
  });
  if (win.webContents && typeof win.webContents.once === "function") {
    win.webContents.once("did-finish-load", () => {
      if (shell.trace === win && !win.isDestroyed()) {
        win.webContents.send("trace:passthrough", shell.traceClickThrough);
      }
    });
  }
  win.on("close", (ev) => {
    if (!shell.shuttingDown) {
      ev.preventDefault();
      win.hide();
    }
  });
  win.on("closed", () => {
    shell.trace = null;
    syncCaptureExclusions();
  });

  shell.trace = win;
  syncCaptureExclusions();
  win.loadURL(`${shell.daemonOrigin}/trace.html`);
}

function overlayDisplayRect() {
  const disp = typeof screen.getPrimaryDisplay === "function" ? screen.getPrimaryDisplay() : null;
  const rect = (disp && (disp.bounds || disp.workArea)) || {
    x: 0,
    y: 0,
    width: 1280,
    height: 720,
  };
  return {
    x: Math.round(rect.x || 0),
    y: Math.round(rect.y || 0),
    width: Math.max(320, Math.round(rect.width || 1280)),
    height: Math.max(240, Math.round(rect.height || 720)),
  };
}

function syncOverlayBounds() {
  if (!shell.overlay || shell.overlay.isDestroyed()) return;
  if (typeof shell.overlay.setBounds === "function") {
    shell.overlay.setBounds(overlayDisplayRect(), false);
  }
}

function ensureOverlayWindow() {
  if (!shell.overlayEnabled || shell.shuttingDown || !shell.daemonOrigin) {
    return null;
  }
  if (shell.overlay && !shell.overlay.isDestroyed()) {
    return shell.overlay;
  }

  const rect = overlayDisplayRect();
  const win = new BrowserWindow({
    ...(process.platform === "darwin" ? { type: "panel", enableLargerThanScreen: true } : {}),
    x: rect.x,
    y: rect.y,
    width: rect.width,
    height: rect.height,
    frame: false,
    transparent: true,
    backgroundColor: "#00000000",
    hasShadow: false,
    resizable: false,
    movable: false,
    minimizable: false,
    maximizable: false,
    fullscreenable: false,
    skipTaskbar: true,
    focusable: false,
    alwaysOnTop: true,
    show: false,
    webPreferences: { ...DEFAULT_WEB_PREFS },
  });

  if (typeof win.setIgnoreMouseEvents === "function") {
    win.setIgnoreMouseEvents(true);
  }
  if (typeof win.setContentProtection === "function") {
    // Exclude AI pointer & subtitle overlay from OS screen capture so model frames stay clean,
    // unless explicitly opted into demo screen recording via MYSKY_ALLOW_SCREEN_CAPTURE=1.
    win.setContentProtection(!ALLOW_SCREEN_CAPTURE);
  }
  applyFloatingSpacePinning(win, {
    pinned: true,
    level: "screen-saver",
    relativeLevel: 0,
  });
  lockWindowNavigation(win);

  shell.overlay = win;
  shell.overlayReady = false;
  shell.overlayVisible = false;

  win.once("ready-to-show", () => {
    if (shell.overlay !== win || win.isDestroyed() || !shell.overlayEnabled) return;
    applyFloatingSpacePinning(win, {
      pinned: true,
      level: "screen-saver",
      relativeLevel: 0,
    });
    if (typeof win.showInactive === "function") {
      win.showInactive();
    } else if (typeof win.show === "function") {
      win.show();
    }
    if (process.platform === "win32") {
      syncOverlayBounds();
    }
    shell.overlayVisible = true;
    syncCaptureExclusions();
  });

  if (win.webContents && typeof win.webContents.once === "function") {
    win.webContents.once("did-finish-load", () => {
      if (shell.overlay !== win || win.isDestroyed()) return;
      shell.overlayReady = true;
      if (shell.overlayEnabled && shell.overlayPendingEvents.length > 0) {
        const queued = shell.overlayPendingEvents.splice(0, shell.overlayPendingEvents.length);
        for (const item of queued) {
          win.webContents.send("overlay:event", item);
        }
      }
    });
  } else {
    shell.overlayReady = true;
  }

  win.on("closed", () => {
    if (shell.overlay === win) {
      shell.overlay = null;
      shell.overlayReady = false;
      shell.overlayVisible = false;
      shell.overlayPendingEvents = [];
      syncCaptureExclusions();
    }
  });

  syncCaptureExclusions();
  win.loadURL(`${shell.daemonOrigin}/overlay.html`);
  return win;
}

function forwardOverlayEvent(payload) {
  if (!payload || typeof payload !== "object" || typeof payload.type !== "string") {
    return;
  }
  const passiveClear =
    payload.type === "overlay.reset" ||
    payload.type === "caption.clear" ||
    payload.type === "pointer.hide";
  if (!shell.overlayEnabled) return;
  if (passiveClear && (!shell.overlay || shell.overlay.isDestroyed())) {
    return;
  }
  const win = ensureOverlayWindow();
  if (!win || win.isDestroyed()) return;
  if (!shell.overlayReady) {
    if (payload.type === "overlay.reset") {
      shell.overlayPendingEvents = [payload];
    } else {
      shell.overlayPendingEvents.push(payload);
      if (shell.overlayPendingEvents.length > 16) {
        shell.overlayPendingEvents.splice(0, shell.overlayPendingEvents.length - 16);
      }
    }
    return;
  }
  if (!shell.overlayVisible && !passiveClear && typeof win.showInactive === "function") {
    syncOverlayBounds();
    applyFloatingSpacePinning(win, {
      pinned: true,
      level: "screen-saver",
      relativeLevel: 0,
    });
    win.showInactive();
    shell.overlayVisible = true;
  }
  win.webContents.send("overlay:event", payload);
}

function applyOverlayEnabled(nextEnabled) {
  shell.overlayEnabled = Boolean(nextEnabled);
  if (
    shell.hud &&
    !shell.hud.isDestroyed() &&
    shell.hud.webContents &&
    typeof shell.hud.webContents.send === "function"
  ) {
    shell.hud.webContents.send("hud:overlay-enabled", shell.overlayEnabled);
  }
  if (!shell.overlay || shell.overlay.isDestroyed()) {
    shell.overlayPendingEvents = [];
    return;
  }
  if (!shell.overlayEnabled) {
    shell.overlayPendingEvents = [];
    if (shell.overlayReady && shell.overlay.webContents) {
      shell.overlay.webContents.send("overlay:event", { type: "overlay.reset" });
    }
    if (typeof shell.overlay.hide === "function") {
      shell.overlay.hide();
    }
    shell.overlayVisible = false;
    return;
  }
  syncOverlayBounds();
  applyFloatingSpacePinning(shell.overlay, {
    pinned: true,
    level: "screen-saver",
    relativeLevel: 0,
  });
  if (typeof shell.overlay.showInactive === "function") {
    shell.overlay.showInactive();
    shell.overlayVisible = true;
  }
}

function registerOverlayDisplaySync() {
  if (!screen || typeof screen.on !== "function") return;
  const resync = () => {
    syncOverlayBounds();
    if (shell.hudFixedCanvas) {
      syncHudMousePassthrough();
    }
  };
  screen.on("display-metrics-changed", resync);
  screen.on("display-added", resync);
  screen.on("display-removed", resync);
}

function configurePermissions() {
  if (!session || !session.defaultSession) return;
  session.defaultSession.setPermissionRequestHandler((webContents, permission, callback) => {
    try {
      const origin = new URL(webContents.getURL()).origin;
      callback(origin === shell.daemonOrigin && permission === "media");
    } catch (_err) {
      callback(false);
    }
  });
}

function registerEmergencyShortcut() {
  if (!globalShortcut || typeof globalShortcut.register !== "function") return;
  const triggerEmergencyStop = () => {
    void postDaemonStop(shell.daemonOrigin, shell.uiToken);
    if (shell.hud && !shell.hud.isDestroyed()) {
      shell.hud.webContents.send("hud:emergency-stop", "global_hotkey");
    }
  };
  const candidates =
    process.platform === "win32"
      ? ["Alt+Shift+Escape", EMERGENCY_STOP_ACCELERATOR]
      : [EMERGENCY_STOP_ACCELERATOR];
  let ok = false;
  for (const accelerator of candidates) {
    try {
      if (globalShortcut.register(accelerator, triggerEmergencyStop)) {
        ok = true;
        break;
      }
    } catch (err) {
      console.error(
        `[MySky] Warning: error registering global emergency stop shortcut (${accelerator}):`,
        err && err.message ? err.message : err,
      );
    }
  }
  if (!ok) {
    console.error("[MySky] Warning: failed to register global emergency stop shortcut");
  }
}

async function syncVoiceHotkeyFromDaemon() {
  let enabled = true;
  let accelerator = getDefaultVoiceHotkey(process.platform);
  try {
    const settings = await queryDaemonSettings(shell.daemonOrigin, shell.uiToken);
    if (settings && typeof settings === "object") {
      if (typeof settings.voice_hotkey_enabled === "boolean") {
        enabled = settings.voice_hotkey_enabled;
      }
      if (typeof settings.voice_hotkey === "string") {
        accelerator = settings.voice_hotkey;
      }
    }
  } catch (_err) {
    // Fall back to platform default voice hotkey if daemon settings cannot be queried
  }
  const localState = voiceHotkeyController.sync({ enabled, accelerator });
  const state = await resolveVoiceHotkeyState(localState);
  if (!state.ok && state.enabled) {
    console.error(
      `[MySky] Warning: failed to register global voice shortcut '${state.accelerator}': ${state.error}`,
    );
  }
  return state;
}

function releaseHudFocus(opts) {
  if (!shell.hud || shell.hud.isDestroyed()) return;
  const yieldToExternal = Boolean(opts && typeof opts === "object" && opts.yieldToExternal);
  const wasFocused = Boolean(
    shell.stoleAppFocus ||
      shell.appActive ||
      (typeof BrowserWindow.getFocusedWindow === "function" &&
        BrowserWindow.getFocusedWindow() !== null) ||
      (typeof shell.hud.isFocused === "function" && shell.hud.isFocused()) ||
      (shell.trace &&
        !shell.trace.isDestroyed() &&
        typeof shell.trace.isFocused === "function" &&
        shell.trace.isFocused()) ||
      (shell.settings &&
        !shell.settings.isDestroyed() &&
        typeof shell.settings.isFocused === "function" &&
        shell.settings.isFocused()),
  );
  const settingsVisible = Boolean(
    shell.settings &&
      !shell.settings.isDestroyed() &&
      typeof shell.settings.isVisible === "function" &&
      shell.settings.isVisible(),
  );
  const willHideDarwinApp = Boolean(
    !shell.expanded &&
      process.platform === "darwin" &&
      wasFocused &&
      (yieldToExternal || !settingsVisible) &&
      typeof app.hide === "function",
  );
  const willFocusSettings = Boolean(
    !shell.expanded &&
      process.platform === "darwin" &&
      wasFocused &&
      !yieldToExternal &&
      settingsVisible &&
      shell.settings &&
      !shell.settings.isDestroyed() &&
      typeof shell.settings.focus === "function",
  );
  // On macOS, BrowserWindow.blur() on a transparent always-on-top HUD triggers AppKit's
  // order-out shrink/fade animation (visible ~20ms twitch right after collapse). Skip
  // hud.blur() on darwin whenever setFocusable(false) + app.hide() or focusing Settings
  // already yields focus cleanly without ordering out the floating HUD window.
  const canYieldWithoutDarwinBlur = Boolean(
    process.platform === "darwin" &&
      !shell.expanded &&
      (!wasFocused || willHideDarwinApp || willFocusSettings),
  );
  if (!canYieldWithoutDarwinBlur && typeof shell.hud.blur === "function") {
    shell.hud.blur();
  }
  if (!shell.expanded) {
    shell.hudPointerActive = false;
    shell.hudMenuOpen = false;
    if (typeof shell.hud.setFocusable === "function") shell.hud.setFocusable(false);
    if (process.platform === "darwin" && wasFocused) {
      shell.stoleAppFocus = false;
      if (willHideDarwinApp) {
        shell.appActive = false;
        const traceVisible = Boolean(
          shell.trace &&
            !shell.trace.isDestroyed() &&
            typeof shell.trace.isVisible === "function" &&
            shell.trace.isVisible(),
        );
        app.hide();
        if (typeof shell.hud.showInactive === "function") {
          shell.hud.showInactive();
        }
        applyFloatingSpacePinning(shell.hud, {
          pinned: shell.pinned,
          level: "screen-saver",
          relativeLevel: 1,
        });
        if (shell.hudFixedCanvas) {
          syncHudMousePassthrough({ force: true });
        }
        if (
          traceVisible &&
          shell.tracePinned &&
          shell.trace &&
          !shell.trace.isDestroyed() &&
          typeof shell.trace.showInactive === "function"
        ) {
          shell.trace.showInactive();
          applyFloatingSpacePinning(shell.trace, {
            pinned: shell.tracePinned,
            level: "screen-saver",
            relativeLevel: 0,
          });
          if (shell.traceClickThrough && typeof shell.trace.setIgnoreMouseEvents === "function") {
            shell.trace.setIgnoreMouseEvents(true);
          }
        }
        if (
          shell.overlayEnabled &&
          shell.overlayVisible &&
          shell.overlay &&
          !shell.overlay.isDestroyed() &&
          typeof shell.overlay.showInactive === "function"
        ) {
          shell.overlay.showInactive();
          applyFloatingSpacePinning(shell.overlay, {
            pinned: true,
            level: "screen-saver",
            relativeLevel: 0,
          });
        }
      } else if (willFocusSettings) {
        shell.settings.focus();
      }
    }
  }
}

function focusHudWindow(opts) {
  if (!shell.hud || shell.hud.isDestroyed()) return;
  if (opts && typeof opts === "object" && typeof opts.epoch === "number") {
    shell.clientFocusEpoch = Math.max(shell.clientFocusEpoch || 0, opts.epoch);
  }
  shell.expanded = true;
  if (typeof shell.hud.setFocusable === "function") shell.hud.setFocusable(true);
  if (process.platform === "darwin" && typeof app.focus === "function") {
    app.focus({ steal: true });
    shell.stoleAppFocus = true;
    shell.appActive = true;
  }
  if (typeof shell.hud.show === "function") shell.hud.show();
  if (typeof shell.hud.focus === "function") shell.hud.focus();
  if (shell.hud.webContents && typeof shell.hud.webContents.focus === "function") {
    shell.hud.webContents.focus();
  }
}

function applyHudLayout(layout) {
  if (!shell.hud || shell.hud.isDestroyed() || !layout || typeof layout !== "object") {
    return false;
  }
  const hasEpoch = typeof layout.epoch === "number";
  if (hasEpoch && layout.epoch < (shell.clientFocusEpoch || 0)) {
    return false;
  }
  if (hasEpoch) {
    shell.clientFocusEpoch = Math.max(shell.clientFocusEpoch || 0, layout.epoch);
  }
  const nextExpanded = Boolean(layout.expanded);
  shell.expanded = nextExpanded;
  if (nextExpanded && typeof shell.hud.setFocusable === "function") {
    shell.hud.setFocusable(true);
  }
  placeHudAnchored(Number(layout.width) || CAPSULE_W, Number(layout.height) || CAPSULE_H);
  if (nextExpanded && layout.focus) {
    focusHudWindow({ epoch: layout.epoch });
  } else if (!nextExpanded && layout.releaseFocus !== false) {
    releaseHudFocus({ yieldToExternal: Boolean(layout.yieldToExternal) });
  }
  return true;
}

function registerIpcEndpoints() {
  ipcMain.handle("shell:get-config", (event) => {
    if (!isAnyShellWindow(event)) {
      throw new Error("Unauthorized IPC sender");
    }
    return {
      daemonHttp: shell.daemonOrigin,
      daemonWs: shell.daemonWs,
      uiToken: shell.uiToken,
      runtime: shell.runtimeKind,
      platform: process.platform,
      overlayEnabled: Boolean(shell.overlayEnabled),
    };
  });

  ipcMain.handle("shell:copy-text", (event, rawText) => {
    if (!isAnyShellWindow(event)) {
      throw new Error("Unauthorized IPC sender");
    }
    if (!clipboard || typeof clipboard.writeText !== "function") {
      return false;
    }
    clipboard.writeText(String(rawText ?? ""));
    return true;
  });

  ipcMain.handle("app:relaunch", async (event, opts) => {
    if (!isAnyShellWindow(event)) {
      throw new Error("Unauthorized IPC sender");
    }
    return relaunchMySkyApp({ mode: opts && opts.mode === "auto" ? "auto" : "manual" });
  });

  ipcMain.handle("shell:open-external", async (event, rawUrl) => {
    if (!isAnyShellWindow(event)) {
      throw new Error("Unauthorized IPC sender");
    }
    const safeUrl = parseSafeExternalHttpsUrl(rawUrl);
    if (!safeUrl) {
      return false;
    }
    if (!electron.shell || typeof electron.shell.openExternal !== "function") {
      return false;
    }
    try {
      await electron.shell.openExternal(safeUrl);
      return true;
    } catch (_err) {
      return false;
    }
  });

  ipcMain.on("hud:set-layout", (event, layout) => {
    if (!isAuthorizedIpc(event, shell.hud) || !layout || typeof layout !== "object") {
      event.returnValue = false;
      return;
    }
    event.returnValue = applyHudLayout(layout);
  });

  ipcMain.handle("hud:set-layout-async", (event, layout) => {
    if (!isAuthorizedIpc(event, shell.hud) || !layout || typeof layout !== "object") {
      return false;
    }
    return applyHudLayout(layout);
  });

  ipcMain.on("hud:set-ignore-mouse", (event, ignore) => {
    if (!isAuthorizedIpc(event, shell.hud)) return;
    applyHudIgnoreMouse(Boolean(ignore));
  });

  ipcMain.on("hud:set-interactive-rects", (event, rawRects) => {
    if (!isAuthorizedIpc(event, shell.hud)) return;
    if (rawRects === null) {
      shell.hudInteractiveRects = null;
      syncHudMousePassthrough();
      return;
    }
    if (!Array.isArray(rawRects)) return;
    if (rawRects.length === 0) {
      shell.hudInteractiveRects = [];
      syncHudMousePassthrough();
      return;
    }
    const sanitized = sanitizeInteractiveRects(rawRects, 1);
    if (sanitized.length === 0) return;
    shell.hudInteractiveRects = sanitized;
    syncHudMousePassthrough();
  });

  ipcMain.on("hud:set-pointer-active", (event, active) => {
    if (!isAuthorizedIpc(event, shell.hud)) return;
    if (typeof active !== "boolean") return;
    shell.hudPointerActive = active;
    syncHudMousePassthrough();
  });

  ipcMain.on("hud:set-trace-passthrough", (event, ignore) => {
    if (!isAuthorizedIpc(event, shell.hud)) return;
    applyTraceClickThrough(Boolean(ignore));
  });

  ipcMain.on("hud:overlay-event", (event, payload) => {
    if (!isAuthorizedIpc(event, shell.hud)) return;
    forwardOverlayEvent(payload);
  });

  ipcMain.on("hud:move-by", (event, delta) => {
    if (!isAuthorizedIpc(event, shell.hud) || !delta || typeof delta !== "object") return;
    const dx = Number(delta.dx) || 0;
    const dy = Number(delta.dy) || 0;
    const bounds = shell.hud.getBounds();
    const rawRight = bounds.x + bounds.width + dx;
    const rawBottom = bounds.y + bounds.height + dy;
    const visibleW = shell.hudFixedCanvas
      ? Math.min(bounds.width, shell.hudContentW || CAPSULE_W)
      : bounds.width;
    const visibleH = shell.hudFixedCanvas
      ? Math.min(bounds.height, shell.hudContentH || CAPSULE_H)
      : bounds.height;
    const area = hudWorkAreaForMove(rawRight, rawBottom, visibleW, visibleH, dx, dy);
    const clamped = clampAnchorInDisplays(rawRight, rawBottom, visibleW, visibleH, area);
    const nextRight = clamped.right;
    const nextBottom = clamped.bottom;
    const nextX = nextRight - bounds.width;
    const nextY = nextBottom - bounds.height;
    shell.hud.setPosition(nextX, nextY, false);
    shell.anchorRight = nextRight;
    shell.anchorBottom = nextBottom;
    if (shell.hudFixedCanvas) {
      syncHudMousePassthrough();
    }
  });

  ipcMain.on("hud:focus", (event, opts) => {
    if (!isAuthorizedIpc(event, shell.hud)) return;
    focusHudWindow(opts);
  });

  ipcMain.on("hud:release-focus", (event, opts) => {
    if (!isAuthorizedIpc(event, shell.hud)) return;
    const isStaleEpoch = Boolean(
      opts &&
        typeof opts === "object" &&
        typeof opts.epoch === "number" &&
        opts.epoch < (shell.clientFocusEpoch || 0),
    );
    const blockedByExpanded = Boolean(
      opts && typeof opts === "object" && opts.ifCollapsed && shell.expanded,
    );
    if (isStaleEpoch || blockedByExpanded) {
      return;
    }
    shell.expanded = false;
    releaseHudFocus({
      yieldToExternal: Boolean(opts && typeof opts === "object" && opts.yieldToExternal),
    });
  });

  ipcMain.on("hud:show-menu", (event, state) => {
    if (!isAuthorizedIpc(event, shell.hud)) return;
    const recordingNow = Boolean(state && state.recording);
    const activeNow = Boolean(state && state.active);
    const voiceModelDownloadingNow = Boolean(state && state.voiceModelDownloading);
    const updateState =
      state && typeof state.updateState === "string" ? state.updateState.trim() : "";
    const currentVersionLabel = formatMenuVersion(state && state.currentVersion);
    const latestVersionLabel = formatMenuVersion(state && state.latestVersion);

    const items = [];
    if (activeNow) {
      items.push({
        label: "立即停止当前任务",
        click: () => {
          void postDaemonStop(shell.daemonOrigin, shell.uiToken);
          shell.hud?.webContents.send("hud:emergency-stop", "menu");
        },
      });
      items.push({ type: "separator" });
    }
    items.push(
      {
        label: shell.pinned ? "✓ 置顶悬浮" : "置顶悬浮",
        click: () => applyPinState(!shell.pinned),
      },
      {
        label: shell.overlayEnabled ? "✓ 屏幕跟随动效与字幕" : "屏幕跟随动效与字幕",
        click: () => applyOverlayEnabled(!shell.overlayEnabled),
      },
      {
        label: recordingNow ? "停止录制本次会话" : "开始录制本次会话",
        click: () => shell.hud?.webContents.send("hud:toggle-recording"),
      },
      { type: "separator" },
      {
        label: "模型返回日志…",
        click: () => openTraceWindow(),
      },
      {
        label: "偏好设置…",
        click: () => openPreferencesWindow(),
      },
    );
    if (updateState === "restart_required") {
      if (activeNow) {
        items.push({
          label: "重启生效（请先停止当前任务）",
          enabled: false,
        });
      } else if (voiceModelDownloadingNow) {
        items.push({
          label: "重启生效（请先等待或取消语音模型下载）",
          enabled: false,
        });
      } else if (shell.settingsDirty && shell.settings && !shell.settings.isDestroyed()) {
        items.push({
          label: "重启生效（请先保存偏好设置）",
          enabled: false,
        });
      } else {
        items.push({
          label: latestVersionLabel
            ? `重启生效（已更新至 ${latestVersionLabel}）`
            : "重启生效（已更新至新版本）",
          click: () => {
            void relaunchMySkyApp({ mode: "manual" });
          },
        });
      }
    } else if (updateState === "update_available") {
      items.push({
        label: latestVersionLabel
          ? `发现新版本 ${latestVersionLabel} · 查看更新…`
          : "发现新版本 · 查看更新…",
        click: () => openPreferencesWindow(),
      });
    } else if (currentVersionLabel) {
      items.push({
        label: `版本 ${currentVersionLabel}`,
        click: () => openPreferencesWindow(),
      });
    }
    items.push(
      { type: "separator" },
      {
        label: "退出 MySky",
        click: () => {
          shell.shuttingDown = true;
          app.quit();
        },
      },
    );
    const hudWin = shell.hud;
    const menuSeq = ++shell.hudMenuSeq;
    const isCurrentMenu = () => shell.hud === hudWin && shell.hudMenuSeq === menuSeq;
    const wrappedItems = items.map((item) => {
      if (!item || typeof item !== "object" || typeof item.click !== "function") {
        return item;
      }
      const origClick = item.click;
      return {
        ...item,
        click: (...args) => {
          if (isCurrentMenu()) {
            shell.hudMenuOpen = false;
            syncHudMousePassthrough();
          }
          return origClick(...args);
        },
      };
    });
    shell.hudMenuOpen = true;
    shell.hudPointerActive = false;
    syncHudMousePassthrough();
    try {
      const menu = Menu.buildFromTemplate(wrappedItems);
      menu.popup({
        window: hudWin,
        callback: () => {
          if (!isCurrentMenu()) return;
          shell.hudMenuOpen = false;
          shell.hudPointerActive = false;
          if (!shell.hudFixedCanvas || !hudWin || hudWin.isDestroyed()) return;
          let payload = { inside: false, clientX: -1, clientY: -1 };
          if (
            typeof screen.getCursorScreenPoint === "function" &&
            typeof hudWin.getBounds === "function"
          ) {
            try {
              const pt = screen.getCursorScreenPoint();
              const b = hudWin.getBounds();
              const local = cursorToHudLocalPoint(pt, b);
              if (local) {
                payload = {
                  inside: local.insideBounds,
                  clientX: local.localX,
                  clientY: local.localY,
                };
              }
            } catch (_err) {
              // Keep default outside payload if cursor/bounds query fails
            }
          }
          syncHudMousePassthrough();
          hudWin.webContents?.send("hud:sync-mouse-passthrough", payload);
        },
      });
    } catch (err) {
      if (isCurrentMenu()) {
        shell.hudMenuOpen = false;
        syncHudMousePassthrough();
      }
      throw err;
    }
  });

  ipcMain.on("hud:open-trace", (event) => {
    if (!isAuthorizedIpc(event, shell.hud)) return;
    openTraceWindow();
  });

  ipcMain.on("settings:close", (event) => {
    if (!isAuthorizedIpc(event, shell.settings)) return;
    shell.settings.hide();
  });

  ipcMain.on("settings:minimize", (event) => {
    if (!isAuthorizedIpc(event, shell.settings)) return;
    shell.settings.minimize();
  });

  ipcMain.handle("shell:get-voice-hotkey-state", async (event) => {
    if (!isAnyShellWindow(event)) {
      throw new Error("Unauthorized IPC sender");
    }
    return resolveVoiceHotkeyState(voiceHotkeyController.getState());
  });

  ipcMain.handle("shell:sync-voice-hotkey", async (event, payload) => {
    if (!isAnyShellWindow(event)) {
      throw new Error("Unauthorized IPC sender");
    }
    const localState = voiceHotkeyController.sync(
      payload && typeof payload === "object" ? payload : {},
    );
    const state = await resolveVoiceHotkeyState(localState);
    broadcastVoiceHotkeyState(state);
    return state;
  });

  ipcMain.handle("settings:set-hotkey-capture", async (event, active) => {
    if (!isAuthorizedIpc(event, shell.settings)) {
      throw new Error("Unauthorized IPC sender");
    }
    const flag = Boolean(active);
    const localState = voiceHotkeyController.setCaptureSuspended(flag);
    const nativeStatus = await postDaemonHotkeyCapture(shell.daemonOrigin, shell.uiToken, flag);
    const state = await resolveVoiceHotkeyState(localState, nativeStatus);
    broadcastVoiceHotkeyState(state);
    return state;
  });

  ipcMain.on("settings:set-dirty", (event, dirty) => {
    if (!isAuthorizedIpc(event, shell.settings)) return;
    shell.settingsDirty = Boolean(dirty);
  });

  ipcMain.on("trace:close", (event) => {
    if (!isAuthorizedIpc(event, shell.trace)) return;
    shell.trace.hide();
  });

  ipcMain.on("trace:minimize", (event) => {
    if (!isAuthorizedIpc(event, shell.trace)) return;
    shell.trace.minimize();
  });

  ipcMain.handle("trace:set-pinned", (event, nextPinned) => {
    if (!isAuthorizedIpc(event, shell.trace)) {
      throw new Error("Unauthorized IPC sender");
    }
    applyTracePinState(nextPinned);
    return shell.tracePinned;
  });
}

function stopDaemonChild() {
  const child = shell.daemonChild;
  shell.daemonChild = null;
  if (!child || child.killed) return;
  if (
    (child.exitCode !== null && child.exitCode !== undefined) ||
    (child.signalCode !== null && child.signalCode !== undefined)
  ) {
    return;
  }
  if (
    process.platform === "win32" &&
    Number.isInteger(child.pid) &&
    child.pid > 0 &&
    typeof spawnSync === "function"
  ) {
    // On Windows, venv launchers (e.g. `uv venv` `.venv/Scripts/python.exe`) spawn the real
    // interpreter as a child process; terminating the whole tree prevents orphaned daemons.
    try {
      spawnSync("taskkill", ["/PID", String(child.pid), "/T", "/F"], {
        stdio: "ignore",
        windowsHide: true,
        timeout: 3000,
      });
    } catch (_err) {
      // Fall through to direct child.kill()
    }
  }
  if (typeof child.kill === "function") {
    try {
      child.kill("SIGTERM");
    } catch (_err) {
      // Best-effort cleanup
    }
  }
}

app.on("did-become-active", () => {
  shell.appActive = true;
});

app.on("did-resign-active", () => {
  shell.appActive = false;
  shell.stoleAppFocus = false;
});

app.on("browser-window-focus", () => {
  shell.appActive = true;
});

app.on("activate", () => {
  if (!shell.shuttingDown && shell.daemonOrigin && (!shell.hud || shell.hud.isDestroyed())) {
    createHudWindow();
  }
});

app.on("before-quit", () => {
  shell.shuttingDown = true;
  stopHudHoverPoller();
  syncCaptureExclusions({ clear: true });
  voiceHotkeyController.dispose();
  if (globalShortcut && typeof globalShortcut.unregisterAll === "function") {
    try {
      globalShortcut.unregisterAll();
    } catch (_err) {
      // Ignore during shutdown
    }
  }
  if (shell.overlay && !shell.overlay.isDestroyed()) {
    if (typeof shell.overlay.destroy === "function") {
      shell.overlay.destroy();
    } else if (typeof shell.overlay.close === "function") {
      shell.overlay.close();
    }
    shell.overlay = null;
  }
  stopDaemonChild();
});

app.on("window-all-closed", () => {
  if (process.platform !== "darwin") {
    app.quit();
  }
});

app.whenReady()
  .then(async () => {
    if (process.platform === "darwin" && app.dock && typeof app.dock.hide === "function") {
      // Run as an accessory agent app on macOS so NSPanel floating windows (HUD, overlay, trace)
      // remain visible over native Full-Screen App Spaces without triggering Space switches.
      app.dock.hide();
    }
    await bootstrapDaemon();
    syncCaptureExclusions();
    configurePermissions();
    registerIpcEndpoints();
    registerOverlayDisplaySync();
    createHudWindow();
    registerEmergencyShortcut();
    await syncVoiceHotkeyFromDaemon();
    console.log(`[MySky] Shell ready (${shell.runtimeKind}): ${shell.daemonOrigin}/hud.html`);
  })
  .catch((err) => {
    stopHudHoverPoller();
    const message = err instanceof Error ? err.message : String(err);
    console.error(`[MySky] Startup failed: ${message}`);
    if (shell.overlay && !shell.overlay.isDestroyed()) {
      if (typeof shell.overlay.destroy === "function") {
        shell.overlay.destroy();
      } else if (typeof shell.overlay.close === "function") {
        shell.overlay.close();
      }
      shell.overlay = null;
    }
    stopDaemonChild();
    if (dialog && typeof dialog.showErrorBox === "function") {
      dialog.showErrorBox("MySky 启动失败", message);
    }
    if (typeof app.quit === "function") {
      app.quit();
    }
  });
