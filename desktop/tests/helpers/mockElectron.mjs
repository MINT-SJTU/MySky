import fs from "node:fs";
import { createRequire } from "node:module";
import path from "node:path";
import vm from "node:vm";

const requireCjs = createRequire(import.meta.url);
const hudPassthroughMod = requireCjs("../../electron/hudPassthrough.cjs");
const voiceHotkeyMod = requireCjs("../../electron/voiceHotkey.cjs");

const MAIN_CJS_SOURCE = fs.readFileSync(
  new URL("../../electron/main.cjs", import.meta.url),
  "utf8",
);

const DEFAULT_DISPLAYS = [
  {
    bounds: { x: 0, y: 0, width: 1440, height: 900 },
    workArea: { x: 0, y: 25, width: 1440, height: 855 },
  },
];

function inferWindowKind(opts, idx) {
  if (idx === 0) return "hud";
  if (opts.width === 780 && opts.height === 600) return "settings";
  if (opts.minWidth === 400) return "trace";
  if (opts.movable === false) return "overlay";
  return `win-${idx}`;
}

function nearestDisplayForPoint(displays, x, y) {
  let best = displays[0];
  let bestDist = Infinity;
  for (const d of displays) {
    const wa = d.workArea;
    const dx = x < wa.x ? wa.x - x : x > wa.x + wa.width ? x - (wa.x + wa.width) : 0;
    const dy = y < wa.y ? wa.y - y : y > wa.y + wa.height ? y - (wa.y + wa.height) : 0;
    const dist = dx * dx + dy * dy;
    if (dist < bestDist) {
      bestDist = dist;
      best = d;
    }
  }
  return best;
}

/**
 * Boot `desktop/electron/main.cjs` inside an isolated `vm` context with mock Electron
 * and Node built-ins, returning handles to inspect IPC handlers, windows, traces, and events.
 */
export async function bootMainShell(options = {}) {
  const {
    platform = "darwin",
    pid = process.pid,
    env = {},
    displays = DEFAULT_DISPLAYS,
    supportsClickThrough = true,
    trackFocus = false,
    initialVisible = true,
    recordPinningOps = false,
    nextWidStart = 4100,
    httpRequest = null,
    daemonSettings = null,
    daemonHotkeyStatus = null,
    registerShortcut = null,
    spawn = null,
    spawnSync = null,
    consoleError = null,
    cursorPoint: initialCursorPoint = { x: 100, y: 100 },
    zoomFactor: initialZoomFactor = 1,
  } = options;

  let currentDisplays = displays.map((d) => ({ ...d }));
  let cursorPoint = { ...initialCursorPoint };
  let focusedWindow = null;
  let lastMenuItems = [];
  let menuCallback = null;
  let nextWid = nextWidStart;
  let boot = null;
  let nextIntervalId = 1;
  const activeIntervals = new Map();

  const mockSetInterval = (fn, ms) => {
    const id = nextIntervalId++;
    const handle = { id, ms, unref() {} };
    activeIntervals.set(id, { fn, ms, handle });
    return handle;
  };
  const mockClearInterval = (handle) => {
    const id = typeof handle === "object" && handle !== null ? handle.id : handle;
    activeIntervals.delete(id);
  };

  const trace = [];
  const appOps = [];
  const paths = {};
  const handlers = {};
  const appEvents = {};
  const screenHandlers = {};
  const shortcuts = {};
  const shortcutOps = [];
  const hotkeyCaptureCalls = [];
  let nativeHotkeySuspended = false;
  const windows = [];

  class BaseMockBrowserWindow {
    static getFocusedWindow() {
      return trackFocus ? focusedWindow : null;
    }

    constructor(opts = {}) {
      this.opts = opts;
      this._kind = inferWindowKind(opts, windows.length);
      this._wid = nextWid++;
      this._destroyed = false;
      this.bounds = {
        x: opts.x ?? 0,
        y: opts.y ?? 0,
        width: opts.width ?? 96,
        height: opts.height ?? 50,
      };
      this.visible = initialVisible === "fromOpts" ? Boolean(opts.show) : Boolean(initialVisible);
      this.minimized = false;
      this.focused = false;
      this.contentProtection = null;
      this.loadedUrl = "";
      this._zoomFactor = initialZoomFactor;
      this.sent = [];
      this.ops = [];
      this._winEvents = {};
      this._wcEvents = {};
      this.webContents = {
        mainFrame: {},
        send: (ch, payload) => {
          this.sent.push([ch, payload]);
        },
        focus: () => {
          trace.push(["wc.focus"]);
        },
        getZoomFactor: () => this._zoomFactor,
        setZoomFactor: (z) => {
          this._zoomFactor = z;
        },
        setWindowOpenHandler() {},
        on: (k, fn) => {
          this._wcEvents[k] = fn;
        },
        once: (k, fn) => {
          this._wcEvents[k] = fn;
        },
      };
      windows.push(this);
    }

    isDestroyed() {
      return this._destroyed;
    }

    destroy() {
      this._destroyed = true;
      this._winEvents.closed?.();
    }

    getMediaSourceId() {
      return `window:${this._wid}:0`;
    }

    isFocused() {
      return trackFocus ? this.focused : false;
    }

    isVisible() {
      return this.visible;
    }

    isMinimized() {
      return this.minimized;
    }

    getBounds() {
      return { ...this.bounds };
    }

    setBounds(next) {
      this.bounds = { ...next };
      this.ops.push(["setBounds", next]);
      trace.push([`${this._kind}.setBounds`, next.width, next.height]);
    }

    setPosition(x, y) {
      this.bounds = { ...this.bounds, x, y };
      this.ops.push(["setPosition", x, y]);
      trace.push([`${this._kind}.setPosition`, x, y]);
    }

    setFocusable(v) {
      this.ops.push(["setFocusable", v]);
      trace.push([`${this._kind}.setFocusable`, v]);
    }

    show() {
      this.visible = true;
      this.ops.push(["show"]);
      trace.push([`${this._kind}.show`]);
    }

    showInactive() {
      this.visible = true;
      this.ops.push(["showInactive"]);
      trace.push([`${this._kind}.showInactive`]);
    }

    hide() {
      this.visible = false;
      this.ops.push(["hide"]);
      trace.push([`${this._kind}.hide`]);
    }

    focus() {
      if (trackFocus) {
        this.focused = true;
        focusedWindow = this;
      }
      this.ops.push(["focus"]);
      trace.push([`${this._kind}.focus`]);
    }

    blur() {
      if (trackFocus) {
        this.focused = false;
        if (focusedWindow === this) focusedWindow = null;
      }
      this.ops.push(["blur"]);
      trace.push([`${this._kind}.blur`]);
    }

    setAlwaysOnTop(flag, level, rel) {
      if (recordPinningOps) {
        this.ops.push(["setAlwaysOnTop", flag, level, rel]);
      }
    }

    setVisibleOnAllWorkspaces(visible, pinOpts) {
      if (recordPinningOps) {
        this.ops.push(["setVisibleOnAllWorkspaces", visible, pinOpts]);
      }
    }

    setContentProtection(v) {
      this.contentProtection = v;
      this.ops.push(["setContentProtection", v]);
    }

    setFullScreenable() {}

    loadURL(u) {
      this.loadedUrl = u;
      this.webContents.mainFrame.url = u;
    }

    once(k, fn) {
      this._winEvents[k] = fn;
    }

    on(k, fn) {
      this._winEvents[k] = fn;
    }
  }

  class ClickThroughBrowserWindow extends BaseMockBrowserWindow {
    setIgnoreMouseEvents(ignore, ignoreOpts) {
      const flag = Boolean(ignore);
      const forward = Boolean(ignoreOpts?.forward);
      this.ops.push(["setIgnoreMouseEvents", flag, forward]);
      trace.push([`${this._kind}.setIgnoreMouseEvents`, flag, forward]);
    }
  }

  const electron = {
    app: {
      dock: {
        hide() {
          appOps.push(["dock.hide"]);
        },
      },
      setPath(k, v) {
        paths[k] = v;
      },
      focus(focusOpts) {
        appOps.push(["app.focus", focusOpts]);
        trace.push(["app.focus", focusOpts]);
      },
      hide() {
        appOps.push(["app.hide"]);
        trace.push(["app.hide"]);
        if (trackFocus) {
          for (const w of windows) {
            w.focused = false;
          }
          focusedWindow = null;
        }
      },
      whenReady() {
        return {
          then(fn) {
            return {
              catch(err) {
                boot = fn().catch(err);
              },
            };
          },
        };
      },
      on(k, fn) {
        appEvents[k] = fn;
      },
      quit() {},
    },
    screen: {
      getPrimaryDisplay: () => currentDisplays[0],
      getAllDisplays: () => currentDisplays,
      getDisplayMatching: (rect) =>
        nearestDisplayForPoint(currentDisplays, rect.x + rect.width / 2, rect.y + rect.height / 2),
      getDisplayNearestPoint: (pt) => nearestDisplayForPoint(currentDisplays, pt.x, pt.y),
      getCursorScreenPoint: () => ({ ...cursorPoint }),
      on(evName, fn) {
        screenHandlers[evName] = fn;
      },
    },
    clipboard: { writeText() {} },
    dialog: { showErrorBox() {} },
    session: {
      defaultSession: { setPermissionCheckHandler() {}, setPermissionRequestHandler() {} },
    },
    globalShortcut: {
      register(accel, cb) {
        const ok =
          typeof registerShortcut === "function" ? Boolean(registerShortcut(accel, cb)) : true;
        shortcutOps.push(["register", accel, ok]);
        if (ok) {
          shortcuts[accel] = cb;
        }
        return ok;
      },
      unregister(accel) {
        shortcutOps.push(["unregister", accel]);
        delete shortcuts[accel];
      },
      isRegistered(accel) {
        return Object.prototype.hasOwnProperty.call(shortcuts, accel);
      },
      unregisterAll() {
        shortcutOps.push(["unregisterAll"]);
        for (const k of Object.keys(shortcuts)) {
          delete shortcuts[k];
        }
      },
    },
    Menu: {
      buildFromTemplate(items) {
        lastMenuItems = Array.from(items, (it) => (it && typeof it === "object" ? { ...it } : it));
        return {
          popup(popupOpts) {
            menuCallback = popupOpts?.callback ?? null;
          },
        };
      },
    },
    ipcMain: {
      handle(k, fn) {
        handlers[k] = fn;
      },
      on(k, fn) {
        handlers[k] = fn;
      },
    },
    BrowserWindow: supportsClickThrough ? ClickThroughBrowserWindow : BaseMockBrowserWindow,
  };

  const modules = {
    electron,
    "./hudPassthrough.cjs": hudPassthroughMod,
    "./voiceHotkey.cjs": voiceHotkeyMod,
    "node:path": path,
    "node:crypto": { randomBytes: () => Buffer.from("0123456789abcdef0123456789abcdef") },
    "node:child_process": {
      spawn: (...args) =>
        typeof spawn === "function" ? spawn(...args) : { once() {}, kill() {} },
      spawnSync: (...args) =>
        typeof spawnSync === "function" ? spawnSync(...args) : { status: 0 },
    },
    "node:net": {
      createServer: () => ({
        unref() {},
        on() {},
        listen(_p, _h, cb) {
          cb();
        },
        address: () => ({ port: 8000 }),
        close: (cb) => cb?.(),
      }),
    },
    "node:fs": { mkdirSync() {}, existsSync: () => false },
    "node:http": {
      request(opts, cb) {
        if (httpRequest) {
          return httpRequest(opts, cb);
        }
        return {
          on() {},
          destroy() {},
          end(body) {
            if (opts && opts.path === "/api/voice-hotkey/capture") {
              let parsed = {};
              try {
                parsed = JSON.parse(String(body || "{}"));
              } catch (_err) {
                parsed = {};
              }
              nativeHotkeySuspended = Boolean(parsed.suspended);
              hotkeyCaptureCalls.push({
                path: opts.path,
                token: opts.headers?.["x-mysky-ui-token"],
                suspended: nativeHotkeySuspended,
              });
              const statusPayload =
                typeof daemonHotkeyStatus === "function"
                  ? daemonHotkeyStatus({ suspended: nativeHotkeySuspended })
                  : daemonHotkeyStatus
                    ? {
                        ...daemonHotkeyStatus,
                        suspended: nativeHotkeySuspended,
                        active: Boolean(daemonHotkeyStatus.ok && !nativeHotkeySuspended),
                      }
                    : {
                        backend: "native_modifier",
                        ok: true,
                        enabled: true,
                        active: !nativeHotkeySuspended,
                        suspended: nativeHotkeySuspended,
                        accelerator:
                          (daemonSettings && daemonSettings.voice_hotkey) || "RightOption",
                        error: "",
                      };
              cb?.({
                statusCode: 200,
                on(k, fn) {
                  if (k === "data") fn(Buffer.from(JSON.stringify(statusPayload)));
                  if (k === "end") fn();
                },
                resume() {},
              });
              return;
            }
            cb?.({ statusCode: 200, resume() {} });
          },
        };
      },
      get(u, _o, cb) {
        const urlStr = String(u);
        let obj = { ok: true, service: "mysky-ui", runtime: "virtual" };
        if (urlStr.endsWith("/api/settings") && daemonSettings !== null) {
          obj = daemonSettings;
        } else if (urlStr.endsWith("/api/voice-hotkey/status")) {
          obj =
            typeof daemonHotkeyStatus === "function"
              ? daemonHotkeyStatus({ suspended: nativeHotkeySuspended })
              : daemonHotkeyStatus !== null
                ? {
                    ...daemonHotkeyStatus,
                    suspended: Boolean(daemonHotkeyStatus.suspended || nativeHotkeySuspended),
                  }
                : {
                    backend: "native_modifier",
                    ok: true,
                    enabled: true,
                    active: !nativeHotkeySuspended,
                    suspended: nativeHotkeySuspended,
                    accelerator: (daemonSettings && daemonSettings.voice_hotkey) || "RightOption",
                    error: "",
                  };
        }
        cb({
          statusCode: 200,
          on(k, fn) {
            if (k === "data") fn(Buffer.from(JSON.stringify(obj)));
            if (k === "end") fn();
          },
        });
        return { on() {} };
      },
    },
  };

  vm.runInNewContext(MAIN_CJS_SOURCE, {
    require: (k) => modules[k],
    process: {
      pid,
      env: {
        MYSKY_VIRTUAL: "1",
        MYSKY_UI_HTTP: "http://127.0.0.1:8000",
        MYSKY_UI_TOKEN: "tok",
        MYSKY_ELECTRON_DATA: "/tmp/mysky-isolated-data",
        ...env,
      },
      platform,
    },
    console: {
      log() {},
      error(...args) {
        if (typeof consoleError === "function") consoleError(...args);
      },
    },
    __dirname: "/fixture/desktop/electron",
    URL,
    Buffer,
    setTimeout,
    setInterval: mockSetInterval,
    clearInterval: mockClearInterval,
  });
  await boot;

  const makeIpcEvent = (win) => ({
    sender: win.webContents,
    senderFrame: win.webContents.mainFrame,
  });

  return {
    handlers,
    windows,
    hudWin: windows[0],
    trace,
    appOps,
    appEvents,
    screenHandlers,
    shortcuts,
    shortcutOps,
    hotkeyCaptureCalls,
    paths,
    getLastMenuItems: () => lastMenuItems,
    getMenuCallback: () => menuCallback,
    setCursorPoint: (pt) => {
      cursorPoint = { ...pt };
    },
    setPrimaryDisplay: (disp) => {
      currentDisplays = [disp, ...currentDisplays.slice(1)];
    },
    setDisplays: (next) => {
      currentDisplays = next.map((d) => ({ ...d }));
    },
    tickIntervals: (times = 1) => {
      for (let i = 0; i < times; i += 1) {
        for (const entry of Array.from(activeIntervals.values())) {
          if (activeIntervals.has(entry.handle.id)) {
            entry.fn();
          }
        }
      }
    },
    activeIntervalCount: () => activeIntervals.size,
    makeIpcEvent,
  };
}
