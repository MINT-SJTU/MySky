"""Unified CLI entry point for MySky (`mysky gateway|run|ui|demo|doctor|setup-voice|update`)."""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import math
import os
import re
import sys
from dataclasses import replace

import uvicorn

from . import format_version_string
from .audio import coerce_local_asr_model, setup_local_voice_models
from .client import MySkyController
from .config import (
    DEFAULT_LOCAL_ASR_MODEL,
    LOCAL_ASR_MODELS,
    AppSettings,
    same_gateway_origin,
)
from .duplex.bench import run_duplex_bench
from .gateway import create_gateway_app
from .protocol import DesktopAction
from .runtime import LocalDesktopRuntime, VirtualDesktopRuntime, doctor_checks
from .ui_server import DEFAULT_UI_PORT, _default_state_dir, create_ui_app
from .updater import UpdateManager

_LOG_QUERY_RE = re.compile(r"(/[^\s\"']*)\?[^\s\"']*")


class _RedactUiLogsFilter(logging.Filter):
    """Strip query strings and redact the UI session token from Uvicorn server logs."""

    def __init__(self, secret_token: str) -> None:
        super().__init__()
        self._secret = secret_token

    def _scrub(self, value: object) -> object:
        if not isinstance(value, str):
            return value
        cleaned = _LOG_QUERY_RE.sub(r"\1", value)
        if self._secret and self._secret in cleaned:
            cleaned = cleaned.replace(self._secret, "[REDACTED]")
        return cleaned

    def filter(self, record: logging.LogRecord) -> bool:
        if isinstance(record.msg, str):
            record.msg = str(self._scrub(record.msg))
        if isinstance(record.args, tuple):
            record.args = tuple(self._scrub(a) for a in record.args)
        elif isinstance(record.args, dict):
            record.args = {k: self._scrub(v) for k, v in record.args.items()}
        return True


def _install_ui_log_redaction(secret_token: str) -> _RedactUiLogsFilter:
    flt = _RedactUiLogsFilter(secret_token)
    for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
        logging.getLogger(name).addFilter(flt)
    return flt


def _cli_confirm(action: DesktopAction, reason: str) -> bool:
    """Prompt an interactive terminal user before destructive actions in supervised mode."""
    if not sys.stdin.isatty():
        return False
    print(
        f"[MySky Confirm] {reason} -> {action.to_dict()} [y/N]: ",
        end="",
        file=sys.stderr,
        flush=True,
    )
    try:
        answer = input().strip().lower()
    except EOFError:
        return False
    return answer in {"y", "yes"}


class _VersionAction(argparse.Action):
    """Lazily resolve build version, short commit SHA, and UTC release time on `--version`."""

    def __init__(
        self,
        option_strings: list[str],
        dest: str = argparse.SUPPRESS,
        default: str = argparse.SUPPRESS,
        help: str = "show program's version number and exit",
    ) -> None:
        super().__init__(
            option_strings=option_strings,
            dest=dest,
            default=default,
            nargs=0,
            help=help,
        )

    def __call__(
        self,
        parser: argparse.ArgumentParser,
        namespace: argparse.Namespace,
        values: object,
        option_string: str | None = None,
    ) -> None:
        parser._print_message(f"{format_version_string()}\n", sys.stdout)
        parser.exit()


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="mysky",
        description="MySky real-time desktop control framework",
        allow_abbrev=False,
    )
    parser.add_argument("--version", action=_VersionAction)
    sub = parser.add_subparsers(dest="command", required=True)

    gw = sub.add_parser(
        "gateway", help="Start the MySky HTTP/WebSocket gateway", allow_abbrev=False
    )
    gw.add_argument(
        "--host", default=None, help="Bind host (default: MYSKY_GATEWAY_HOST or 127.0.0.1)"
    )
    gw.add_argument(
        "--port", type=int, default=None, help="Bind port (default: MYSKY_GATEWAY_PORT or 8000)"
    )
    gw.add_argument("--provider", choices=["openai_compat", "mock", "duplex"], default=None)
    gw.add_argument("--model-base-url", default=None)
    gw.add_argument("--model", default=None)
    gw.add_argument(
        "--duplex-base-url",
        default=None,
        help="Standard OpenAI-compatible vLLM base URL for vllm_mysky profile (e.g. http://127.0.0.1:8001/v1)",
    )
    gw.add_argument(
        "--duplex-url", default=None, help="External Realtime full-duplex WebSocket URL"
    )
    gw.add_argument("--duplex-model", default=None, help="External full-duplex model name")
    gw.add_argument(
        "--duplex-profile",
        choices=["vllm_mysky", "aura_silent", "minicpm_tdm"],
        default=None,
    )
    gw.add_argument(
        "--duplex-persistent-session",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="Reuse a persistent per-session duplex session across turns (default: env or true)",
    )
    gw.add_argument(
        "--duplex-max-session-turns",
        type=int,
        default=None,
        help=(
            "Retained turns in vllm_mysky (batch trim, rebase if smaller than image window) "
            "or turns before WebSocket rebase (default: env or 20)"
        ),
    )
    gw.add_argument(
        "--duplex-evict-text-turns",
        type=int,
        help="Oldest text-only turns to drop per vllm_mysky batch (default: env or 6)",
    )
    gw.add_argument(
        "--duplex-max-image-rounds",
        type=int,
        default=None,
        help=(
            "Maximum image-bearing turns in vllm_mysky history, 1..16; set 1 for Compact1f "
            "text-only history + 1 fresh frame/turn (default: env or 6)"
        ),
    )
    gw.add_argument(
        "--duplex-evict-image-rounds",
        type=int,
        default=None,
        help="Image turns batch-evicted on overflow in vllm_mysky (default: env or 3)",
    )
    gw.add_argument(
        "--duplex-prompt-protocol",
        choices=("skydive_17", "v32_stream"),
        default=None,
        help="vLLM duplex prompt protocol (default: env or skydive_17)",
    )
    gw.add_argument(
        "--duplex-action-format",
        choices=["skydive_17", "json"],
        default=None,
        help="Duplex action format (default: env or skydive_17)",
    )
    gw.add_argument(
        "--duplex-video-stream-fps",
        type=float,
        default=None,
        help="Live desktop video frame push rate in FPS, clamped to 0.0..4.0 (default: env or 1.5)",
    )

    run = sub.add_parser(
        "run", help="Run a desktop goal against a MySky gateway", allow_abbrev=False
    )
    run.add_argument("goal", help="Natural-language desktop goal")
    run.add_argument("--gateway-url", default=None)
    run.add_argument("--mode", choices=["supervised", "guide", "autonomous"], default=None)
    run.add_argument(
        "--virtual", action="store_true", help="Use headless virtual desktop instead of OS display"
    )
    run.add_argument(
        "--ax-tree",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable or disable foreground UI accessibility tree context "
            "(default: disabled / pure-screenshot; overrides MYSKY_AX_TREE_ENABLED)"
        ),
    )

    bench = sub.add_parser(
        "duplex-bench", help="Run a synthetic offline full-duplex benchmark", allow_abbrev=False
    )
    bench.add_argument(
        "--profile",
        choices=["vllm_mysky", "aura_silent", "minicpm_tdm"],
        default="vllm_mysky",
    )
    bench.add_argument(
        "--action-format",
        "--duplex-action-format",
        dest="duplex_action_format",
        choices=["skydive_17", "json"],
        default="skydive_17",
        help="Duplex action format to benchmark (default: skydive_17)",
    )
    bench.add_argument(
        "--duplex-video-stream-fps",
        type=float,
        default=1.5,
        help="Video stream FPS setting in benchmark, clamped to 0.0..4.0 (default: 1.5)",
    )

    ui = sub.add_parser(
        "ui", help="Start the local UI daemon for the MySky desktop capsule", allow_abbrev=False
    )
    ui.add_argument(
        "--host", default="127.0.0.1", help="Loopback bind host (127.0.0.1, localhost, or ::1)"
    )
    ui.add_argument(
        "--port",
        type=int,
        default=DEFAULT_UI_PORT,
        help=f"Bind port (default: {DEFAULT_UI_PORT}; use 0 for ephemeral)",
    )
    ui.add_argument("--gateway-url", default=None, help="Target MySky gateway WebSocket URL")
    ui.add_argument(
        "--virtual", action="store_true", help="Use headless virtual desktop instead of OS display"
    )
    ui.add_argument(
        "--ax-tree",
        action=argparse.BooleanOptionalAction,
        default=None,
        help=(
            "Enable or disable foreground UI accessibility tree context "
            "(default: disabled / pure-screenshot; overrides MYSKY_AX_TREE_ENABLED)"
        ),
    )

    sub.add_parser(
        "demo", help="Run a self-contained offline virtual desktop demo", allow_abbrev=False
    )
    sub.add_parser(
        "doctor", help="Inspect OS display and input runtime readiness", allow_abbrev=False
    )
    setup_voice = sub.add_parser(
        "setup-voice",
        help=(
            "Download selected on-device ASR model (default Qwen3-ASR-0.6B: Apple Silicon MLX 8bit "
            "/ Windows & Linux sherpa-onnx INT8; optional PyTorch CUDA 1.7B or FireRedASR2-CTC) "
            "+ Silero VAD + GTCRN denoiser"
        ),
        allow_abbrev=False,
    )
    setup_voice.add_argument(
        "--asr-model",
        choices=list(LOCAL_ASR_MODELS),
        default=None,
        help=(
            "Local ASR model to download: qwen3_asr_06b (default, Apple Silicon MLX 8bit / "
            "Windows & Linux sherpa-onnx INT8), qwen3_asr_17b (Apple Silicon MLX 4bit / "
            "Windows & Linux optional PyTorch CUDA), or firered_asr2 (Xiaohongshu CPU optional; "
            "never downloaded unless selected). "
            f"Defaults to MYSKY_LOCAL_ASR_MODEL or {DEFAULT_LOCAL_ASR_MODEL}."
        ),
    )
    setup_voice.add_argument(
        "--source",
        choices=["huggingface", "modelscope"],
        default="huggingface",
        help=(
            "Download source for Qwen3-ASR weights (MLX / PyTorch; "
            "default: huggingface; honors HTTPS HF_ENDPOINT)"
        ),
    )
    setup_voice.add_argument(
        "--models-dir",
        default="",
        help="Target directory for local voice models (default: ~/.cache/mysky/models)",
    )
    setup_voice.add_argument(
        "--skip-vad",
        action="store_true",
        help="Skip downloading silero_vad.onnx",
    )
    setup_voice.add_argument(
        "--skip-denoiser",
        action="store_true",
        help="Skip downloading gtcrn_simple.onnx",
    )
    setup_voice.add_argument(
        "--force",
        action="store_true",
        help="Re-download and overwrite existing local voice model files",
    )
    upd = sub.add_parser(
        "update",
        help="Check for or manually apply MySky updates from GitHub Releases or main",
        allow_abbrev=False,
    )
    upd.add_argument(
        "--check",
        action="store_true",
        help="Check for available updates without modifying the local checkout",
    )
    upd.add_argument(
        "--channel",
        choices=["release", "main"],
        default=None,
        help="Update channel override: release (official GitHub Releases only) or main (default: MYSKY_AUTO_UPDATE_CHANNEL or release)",
    )
    return parser


async def _run_demo() -> int:
    settings = AppSettings.from_env()
    settings = replace(
        settings,
        model=replace(settings.model, provider="mock"),
        safety=replace(settings.safety, mode="autonomous"),
    )
    app = create_gateway_app(settings)
    config = uvicorn.Config(app, host="127.0.0.1", port=0, log_level="error")
    server = uvicorn.Server(config)
    task = asyncio.create_task(server.serve())
    while not server.started:
        await asyncio.sleep(0.02)
    try:
        sock = server.servers[0].sockets[0]
        port = sock.getsockname()[1]
        runtime = VirtualDesktopRuntime()
        ctrl = MySkyController(runtime, settings)
        summary = await ctrl.run_goal(
            "Click CONFIRM button", gateway_url=f"ws://127.0.0.1:{port}/ws/session"
        )
        print(
            json.dumps(
                {
                    "completed": summary.completed,
                    "steps": summary.steps,
                    "reason": summary.reason,
                    "confirm_clicks": runtime.buttons[0].clicked_count,
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if summary.completed and runtime.buttons[0].clicked_count == 1 else 1
    finally:
        server.should_exit = True
        await task


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    if args.command == "doctor":
        print(json.dumps(doctor_checks(), ensure_ascii=False, indent=2))
        return 0

    if args.command == "setup-voice":
        selected_model = (
            args.asr_model
            if args.asr_model is not None
            else coerce_local_asr_model(
                os.environ.get("MYSKY_LOCAL_ASR_MODEL", ""),
                DEFAULT_LOCAL_ASR_MODEL,
            )
        )
        try:
            voice_summary = setup_local_voice_models(
                models_dir=args.models_dir,
                asr_model=selected_model,
                source=args.source,
                skip_vad=bool(args.skip_vad),
                skip_denoiser=bool(args.skip_denoiser),
                force=bool(args.force),
            )
        except Exception as exc:
            print(f"Local voice model setup failed: {exc}", file=sys.stderr)
            return 1
        print(json.dumps(voice_summary, ensure_ascii=False, indent=2))
        return 0

    try:
        settings = AppSettings.from_env()
    except ValueError as exc:
        print(f"Configuration error: {exc}", file=sys.stderr)
        return 2

    if args.command == "demo":
        return asyncio.run(_run_demo())

    if args.command == "update":
        upd_cfg = (
            replace(settings.update, channel=args.channel)
            if args.channel is not None
            else settings.update
        )
        manager = UpdateManager(upd_cfg, state_dir=_default_state_dir())

        async def _run_update_cmd() -> tuple[dict[str, object], int]:
            checked = await manager.check_for_updates(auto_apply=False)
            if args.check or checked.state == "error" or not checked.update_available:
                return checked.to_dict(), (0 if checked.state != "error" else 1)
            applied = await manager.apply_update()
            return (
                applied.to_dict(),
                (0 if applied.state in {"restart_required", "up_to_date"} else 1),
            )

        payload, rc = asyncio.run(_run_update_cmd())
        print(json.dumps(payload, ensure_ascii=False, indent=2))
        return rc

    if args.command == "duplex-bench":
        if not math.isfinite(args.duplex_video_stream_fps) or not (
            0.0 <= args.duplex_video_stream_fps <= 4.0
        ):
            print(
                "Configuration error: --duplex-video-stream-fps must be within 0.0..4.0",
                file=sys.stderr,
            )
            return 2
        report = asyncio.run(
            run_duplex_bench(
                profile=args.profile,
                action_format=args.duplex_action_format,
                video_stream_fps=args.duplex_video_stream_fps,
            )
        )
        print(json.dumps(report, ensure_ascii=False, indent=2))
        transport_ok = (
            report.get("http_requests") == 3
            if args.profile == "vllm_mysky"
            else report.get("ws_connections") == 1
        )
        ok = (
            report["silent_gate_noop"]
            and report["confirm_clicks"] == 1
            and report["step1_action"] == "click"
            and report["step2_action"] == "done"
            and transport_ok
        )
        return 0 if ok else 1

    if args.command == "gateway":
        if args.duplex_max_session_turns is not None and args.duplex_max_session_turns < 1:
            print("Configuration error: --duplex-max-session-turns must be >= 1", file=sys.stderr)
            return 2
        if args.duplex_evict_text_turns is not None and args.duplex_evict_text_turns < 1:
            print("Configuration error: --duplex-evict-text-turns must be >= 1", file=sys.stderr)
            return 2
        if args.duplex_max_image_rounds is not None and not (
            1 <= args.duplex_max_image_rounds <= 16
        ):
            print(
                "Configuration error: --duplex-max-image-rounds must be within 1..16",
                file=sys.stderr,
            )
            return 2
        effective_max_image_rounds = (
            args.duplex_max_image_rounds
            if args.duplex_max_image_rounds is not None
            else settings.duplex.max_image_rounds
        )
        if args.duplex_evict_image_rounds is not None and not (
            1 <= args.duplex_evict_image_rounds <= effective_max_image_rounds
        ):
            print(
                "Configuration error: --duplex-evict-image-rounds must be within "
                f"1..{effective_max_image_rounds}",
                file=sys.stderr,
            )
            return 2
        effective_evict_image_rounds = (
            args.duplex_evict_image_rounds
            if args.duplex_evict_image_rounds is not None
            else min(effective_max_image_rounds, settings.duplex.evict_image_rounds)
        )
        if args.duplex_video_stream_fps is not None and (
            not math.isfinite(args.duplex_video_stream_fps)
            or not (0.0 <= args.duplex_video_stream_fps <= 4.0)
        ):
            print(
                "Configuration error: --duplex-video-stream-fps must be within 0.0..4.0",
                file=sys.stderr,
            )
            return 2
        gw = replace(
            settings.gateway,
            host=args.host or settings.gateway.host,
            port=args.port if args.port is not None else settings.gateway.port,
        )
        mdl = replace(
            settings.model,
            provider=args.provider or settings.model.provider,
            base_url=args.model_base_url or settings.model.base_url,
            model=args.model or settings.model.model,
        )
        effective_profile = args.duplex_profile or settings.duplex.profile
        effective_base_url = settings.duplex.base_url
        if args.duplex_base_url:
            effective_base_url = args.duplex_base_url
        elif args.duplex_url and effective_profile == "vllm_mysky":
            if args.duplex_url.strip().lower().startswith(("http://", "https://")):
                effective_base_url = args.duplex_url
            else:
                print(
                    "Configuration error: --duplex-url with a non-HTTP(S) URL is not valid for "
                    "profile='vllm_mysky'; pass --duplex-base-url http(s)://... or select "
                    "--duplex-profile aura_silent|minicpm_tdm",
                    file=sys.stderr,
                )
                return 2
        dpx = replace(
            settings.duplex,
            ws_url=args.duplex_url or settings.duplex.ws_url,
            base_url=effective_base_url,
            model=args.duplex_model or settings.duplex.model,
            profile=effective_profile,
            persistent_session=(
                args.duplex_persistent_session
                if args.duplex_persistent_session is not None
                else settings.duplex.persistent_session
            ),
            max_session_turns=(
                args.duplex_max_session_turns
                if args.duplex_max_session_turns is not None
                else settings.duplex.max_session_turns
            ),
            evict_text_turns=args.duplex_evict_text_turns or settings.duplex.evict_text_turns,
            max_image_rounds=effective_max_image_rounds,
            evict_image_rounds=effective_evict_image_rounds,
            prompt_protocol=args.duplex_prompt_protocol or settings.duplex.prompt_protocol,
            action_format=args.duplex_action_format or settings.duplex.action_format,
            video_stream_fps=(
                args.duplex_video_stream_fps
                if args.duplex_video_stream_fps is not None
                else settings.duplex.video_stream_fps
            ),
        )
        try:
            app = create_gateway_app(replace(settings, gateway=gw, model=mdl, duplex=dpx))
        except ValueError as exc:
            print(f"Configuration error: {exc}", file=sys.stderr)
            return 2
        uvicorn.run(app, host=gw.host, port=gw.port)
        return 0

    if args.command == "ui":
        host = (args.host or "127.0.0.1").strip()
        if host.lower() not in {"127.0.0.1", "localhost", "::1"}:
            print(
                f"Refusing to bind local UI daemon to non-loopback host {host!r}; "
                "use 127.0.0.1, localhost, or ::1.",
                file=sys.stderr,
            )
            return 2
        target_gw = args.gateway_url or settings.gateway_url
        gw_cfg = settings.gateway
        if (
            args.gateway_url
            and gw_cfg.auth_token
            and not same_gateway_origin(args.gateway_url, settings.gateway_url)
        ):
            gw_cfg = replace(gw_cfg, auth_token="")
        ax_cfg = (
            replace(settings.ax_tree, enabled=bool(args.ax_tree))
            if args.ax_tree is not None
            else settings.ax_tree
        )
        cfg = replace(settings, gateway=gw_cfg, ax_tree=ax_cfg, gateway_url=target_gw)
        try:
            app = create_ui_app(cfg, virtual_runtime=bool(args.virtual))
        except ValueError as exc:
            print(f"Invalid UI configuration: {exc}", file=sys.stderr)
            return 2
        if sys.stderr.isatty() and not os.environ.get("MYSKY_UI_TOKEN", "").strip():
            # Expose per-process token ONLY on an interactive terminal for standalone browser launch.
            print(
                f"MySky UI token (pass via X-MySky-UI-Token or #token=...): "
                f"{app.state.mysky_ui_token}",
                file=sys.stderr,
                flush=True,
            )
        config = uvicorn.Config(app, host=host, port=args.port, access_log=False)
        log_filter = _install_ui_log_redaction(app.state.mysky_ui_token)
        try:
            uvicorn.Server(config).run()
        finally:
            for name in ("uvicorn", "uvicorn.error", "uvicorn.access"):
                logging.getLogger(name).removeFilter(log_filter)
        return 0

    if args.command == "run":
        safety = replace(settings.safety, mode=args.mode or settings.safety.mode)
        gw_cfg = settings.gateway
        if (
            args.gateway_url
            and gw_cfg.auth_token
            and not same_gateway_origin(args.gateway_url, settings.gateway_url)
        ):
            gw_cfg = replace(gw_cfg, auth_token="")
        ax_cfg = (
            replace(settings.ax_tree, enabled=bool(args.ax_tree))
            if args.ax_tree is not None
            else settings.ax_tree
        )
        cfg = replace(settings, gateway=gw_cfg, safety=safety, ax_tree=ax_cfg)
        runtime = VirtualDesktopRuntime() if args.virtual else LocalDesktopRuntime()
        ctrl = MySkyController(runtime, cfg, confirm_callback=_cli_confirm)
        summary = asyncio.run(ctrl.run_goal(args.goal, gateway_url=args.gateway_url))
        print(
            json.dumps(
                {
                    "goal": summary.goal,
                    "completed": summary.completed,
                    "steps": summary.steps,
                    "reason": summary.reason,
                    "receipts": [r.to_dict() for r in summary.receipts],
                },
                ensure_ascii=False,
                indent=2,
            )
        )
        return 0 if summary.completed else 1

    return 2


if __name__ == "__main__":
    sys.exit(main())
