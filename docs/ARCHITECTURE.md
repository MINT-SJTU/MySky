# MySky Architecture

MySky separates **local desktop observation/control** from **model inference**, communicating over a typed WebSocket protocol (`mysky.v1`) with normalized `0..1000` coordinates.

## Module Overview

```text
src/mysky/
├── config.py              # Typed MYSKY_* environment & CLI settings (default provider: duplex)
├── protocol.py            # mysky.v1 wire messages, 0..1000 NormCoord, strict action parser
├── skydive_dsl.py         # Skydive-17 zero-JSON action DSL parser & prompt builder
├── safety.py              # Local safety guard (protected windows, Guide mode, loop & takeover checks)
├── runtime/
│   ├── base.py            # DesktopRuntime interface & ExecutionReceipt
│   ├── virtual.py         # Deterministic headless PIL desktop for offline E2E testing
│   ├── macos_ax.py        # Zero-dependency macOS AXUIElement ctypes accessibility tree extractor
│   ├── macos_hotkey.py    # Native single-modifier global voice hotkey listener (macOS CGEventTap & Windows WH_KEYBOARD_LL)
│   ├── win32_backend.py   # Native Windows Win32 input, DPI, UWP process resolution & protected-window guard
│   ├── win32_dxgi.py      # Native Windows DXGI Desktop Duplication capture (with automatic mss/GDI fallback)
│   ├── win32_uia.py       # Native Windows UI Automation focused-control guard & independent green-cursor clicking
│   └── desktop.py         # Cross-platform macOS (Quartz), Windows (DXGI/Win32/UIA) & Linux X11 (mss/xdotool) runtime
├── audio/
│   ├── pipeline.py        # 5-layer anti-noise & barge-in speech gate (80Hz HPF + DenoiserHook + VAD + SNR + onset)
│   └── asr.py             # Cross-platform on-device ASR backends (Qwen3-ASR-0.6B/1.7B via MLX / sherpa-onnx / PyTorch, FireRedASR2-CTC, Mock)
├── duplex/
│   ├── vllm_duplex.py      # Native standard vLLM HTTP/SSE full-duplex planner (default vllm_mysky profile)
│   ├── realtime_adapter.py # Optional Realtime WebSocket planner (aura_silent & minicpm_tdm)
│   ├── _prompts.py         # Shared non-transport duplex prompt formatting & action-parsing helpers
│   ├── gating.py           # Cognitive silent-token detection & control tag stripping
│   └── bench.py            # Offline synthetic 3-turn full-duplex benchmark (vllm_mysky + WS profiles)
├── providers/
│   ├── base.py            # VisionPlanner interface & TurnContext
│   ├── openai_compat.py   # Explicit OpenAI-compatible HTTP vision-action planner (MYSKY_MODEL_PROVIDER=openai_compat)
│   └── mock.py            # Scripted planner for deterministic testing (MYSKY_MODEL_PROVIDER=mock)
├── gateway/
│   └── server.py          # FastAPI HTTP + WebSocket gateway (/healthz, /v1/plan, /ws/session, /)
├── client/
│   └── controller.py      # ScreenMonitor frame pump + MySkyController agent loop
├── ui_server.py           # Local FastAPI/WS UI daemon for HUD, Preferences & on-device audio channel
└── cli.py                 # Unified CLI (`mysky gateway|run|ui|duplex-bench|demo|doctor|setup-voice|update`)
desktop/                   # Clean-room Electron + React/Vite shadowless Liquid Glass HUD & Settings
```

## Wire Protocol (`mysky.v1`)

1. **Coordinate System**: All model-proposed coordinates use inclusive normalized integers `x, y in [0, 1000]`. The client projects coordinates to physical screen pixels using the observed frame dimensions (`round(n * (extent - 1) / 1000)`).
2. **Revision Isolation**: Every new user goal, correction, cancellation, or human takeover increments a monotonic `revision`. Proposals carrying stale revisions are discarded before dispatch.
3. **Frame Pump**: `ScreenMonitor` captures frames at up to `max_fps`, computes a fast downscaled thumbnail digest, and pushes only changed frames plus a 1-second heartbeat.
4. **Action Atomicity**: Each planning turn yields a single canonical `DesktopAction` (`click`, `double_click`, `right_click`, `move`, `drag`, `scroll`, `type_text`, `hotkey`, `open_app`, `wait`, `annotate`, `ask`, `done`, `noop`), decoded from Skydive-17 (default duplex format) or `mysky.v1` JSON and verified locally by `SafetyGuard` before execution.
