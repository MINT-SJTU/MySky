"""Comprehensive tests for MySky local UI daemon security, lifecycle, confirmations, and local audio."""

from __future__ import annotations

import asyncio
import json
import os
import pathlib
import stat
import sys
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from typing import Any
from unittest.mock import patch

import httpx
import numpy as np
import pytest
import uvicorn
from fastapi.testclient import TestClient
from starlette.websockets import WebSocketDisconnect

from mysky.audio import MockASRBackend
from mysky.config import AppSettings
from mysky.gateway import create_gateway_app
from mysky.protocol import ActionKind, DesktopAction, NormCoord
from mysky.providers import ScriptedPlanner
from mysky.runtime import (
    MacOSModifierHotkeyMonitor,
    SingleModifierTapDetector,
    VirtualDesktopRuntime,
)
from mysky.safety import SafetyGuard
from mysky.ui_server import (
    DEFAULT_VOICE_HOTKEY_MAC,
    DEFAULT_VOICE_HOTKEY_OTHER,
    UI_TOKEN_HEADER,
    WS_SUBPROTOCOL,
    WS_TICKET_PREFIX,
    UiSettings,
    UiSettingsPatch,
    UiSettingsStore,
    _PendingConfirm,
    create_ui_app,
    default_voice_hotkey,
    derive_gateway_http_health,
    normalize_voice_hotkey,
    parse_gateway_url,
)


def _auth_headers(app: Any, extra: dict[str, str] | None = None) -> dict[str, str]:
    headers = {UI_TOKEN_HEADER: app.state.mysky_ui_token}
    if extra:
        headers.update(extra)
    return headers


def test_gateway_url_derivation_and_validation() -> None:
    assert (
        derive_gateway_http_health("ws://127.0.0.1:8000/ws/session")
        == "http://127.0.0.1:8000/healthz"
    )
    assert (
        derive_gateway_http_health("wss://gpu.example.com/proxy/ws/session")
        == "https://gpu.example.com/proxy/healthz"
    )
    with pytest.raises(ValueError, match="embedded credentials"):
        parse_gateway_url("wss://user:pass@gpu.example.com/ws/session")
    with pytest.raises(ValueError, match="credential parameters"):
        parse_gateway_url("wss://gpu.example.com/ws/session?token=secret123")
    with pytest.raises(ValueError, match="credential parameters"):
        parse_gateway_url("wss://gpu.example.com/ws/session?api_key=abc")
    with pytest.raises(ValueError, match="credential parameters"):
        parse_gateway_url("wss://gpu.example.com/ws/session?api-key=abc")
    with pytest.raises(ValueError, match="Unsupported gateway URL scheme"):
        parse_gateway_url("file:///etc/passwd")
    with pytest.raises(ValueError, match="Gateway URL is malformed"):
        parse_gateway_url("ws://[")


def test_empty_explicit_ui_token_rejected(tmp_path: pathlib.Path) -> None:
    with pytest.raises(ValueError, match="non-empty"):
        create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path, ui_token="")
    with pytest.raises(ValueError, match="non-empty"):
        create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path, ui_token="   ")


def test_ui_security_boundary_blocks_unauthenticated_and_cross_origin(
    tmp_path: pathlib.Path,
) -> None:
    cfg = replace(
        AppSettings(),
        gateway=replace(AppSettings().gateway, auth_token="secret-gw-token"),
    )
    app = create_ui_app(cfg, virtual_runtime=True, state_dir=tmp_path / "sec_state")
    with TestClient(app) as client:
        # Missing UI token is rejected with 401 on all /api/* endpoints.
        assert client.get("/api/health").status_code == 401
        assert client.get("/api/settings").status_code == 401
        assert client.post("/api/stop").status_code == 401

        # Untrusted cross-origin requests are rejected with 403 and emit NO CORS wildcard header.
        evil_hdr = {"Origin": "https://evil.invalid", UI_TOKEN_HEADER: app.state.mysky_ui_token}
        r_evil = client.get("/api/settings", headers=evil_hdr)
        assert r_evil.status_code == 403
        assert r_evil.headers.get("access-control-allow-origin") is None

        # Non-loopback Host header (DNS rebinding) is rejected with 403.
        r_host = client.get(
            "/api/settings",
            headers={"Host": "evil.invalid", UI_TOKEN_HEADER: app.state.mysky_ui_token},
        )
        assert r_host.status_code == 403

        # Same-host HTTPS Origin against HTTP loopback daemon is rejected with 403.
        r_scheme = client.get(
            "/api/settings",
            headers={
                "Host": "127.0.0.1:8000",
                "Origin": "https://127.0.0.1:8000",
                UI_TOKEN_HEADER: app.state.mysky_ui_token,
            },
        )
        assert r_scheme.status_code == 403

        # Unauthenticated, query-token, or untrusted-origin WebSocket handshakes fail before accept.
        with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws/hud"):
            pass
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(f"/ws/hud?token={app.state.mysky_ui_token}"),
        ):
            pass
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                "/ws/hud",
                headers={
                    "Origin": "https://evil.invalid",
                    UI_TOKEN_HEADER: app.state.mysky_ui_token,
                },
            ),
        ):
            pass
        with pytest.raises(WebSocketDisconnect), client.websocket_connect("/ws/hud-audio"):
            pass

        # Single-use, scope-bound WS ticket works once for its own scope and rejects reuse/wrong scope.
        t_wrong = client.post("/api/ws-ticket", headers=_auth_headers(app), json={"scope": "hud"})
        assert t_wrong.status_code == 200
        wrong_ticket = t_wrong.json()["ticket"]
        # Wrong scope fails and invalidates the single-use ticket
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                "/ws/hud-audio",
                subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{wrong_ticket}"],
            ),
        ):
            pass
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                "/ws/hud",
                subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{wrong_ticket}"],
            ),
        ):
            pass

        t_resp = client.post("/api/ws-ticket", headers=_auth_headers(app), json={"scope": "hud"})
        assert t_resp.status_code == 200
        hud_ticket = t_resp.json()["ticket"]
        # Right scope succeeds once
        with client.websocket_connect(
            "/ws/hud",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{hud_ticket}"],
        ) as ws_ok:
            assert ws_ok.receive_json()["type"] == "snapshot"
        # Reuse fails
        with (
            pytest.raises(WebSocketDisconnect),
            client.websocket_connect(
                "/ws/hud",
                subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{hud_ticket}"],
            ),
        ):
            pass

        # Authenticated same-origin requests succeed and never leak tokens.
        ok = client.get("/api/settings", headers=_auth_headers(app))
        assert ok.status_code == 200
        assert "secret-gw-token" not in ok.text
        assert ok.headers.get("access-control-allow-origin") is None
        health = client.get("/api/health", headers=_auth_headers(app))
        assert health.status_code == 200
        assert health.json()["service"] == "mysky-ui"
        assert health.json()["runtime"] == "virtual"


def test_settings_persistence_permissions_origin_token_isolation_and_cross_instance_lock(
    tmp_path: pathlib.Path,
) -> None:
    old_umask = os.umask(0o022)
    try:
        state_dir = tmp_path / "state"
        env_token = "env-default-bearer-token"
        cfg = replace(
            AppSettings(),
            gateway=replace(AppSettings().gateway, auth_token=env_token),
            gateway_url="wss://first.invalid/ws/session",
        )
        app = create_ui_app(cfg, virtual_runtime=True, state_dir=state_dir)
        store: UiSettingsStore = app.state.mysky_ui_store

        with TestClient(app) as client:
            # PUT without expected_revision is rejected with 409.
            no_rev = client.put(
                "/api/settings",
                headers=_auth_headers(app),
                json={"work_mode": "step"},
            )
            assert no_rev.status_code == 409

            # Valid revision update persists with 0o700 dir / 0o600 file and does NOT write env token.
            upd = client.put(
                "/api/settings",
                headers=_auth_headers(app),
                json={"expected_revision": 1, "work_mode": "step", "record_session": True},
            )
            assert upd.status_code == 200
            assert upd.json()["revision"] == 2
            if sys.platform != "win32":
                assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700
                assert stat.S_IMODE(store.file_path.stat().st_mode) == 0o600
            assert env_token not in store.file_path.read_text(encoding="utf-8")

            # Stale revision returns 409 with latest current settings.
            stale = client.put(
                "/api/settings",
                headers=_auth_headers(app),
                json={"expected_revision": 1, "max_steps": 5},
            )
            assert stale.status_code == 409
            assert stale.json()["current"]["revision"] == 2

            # Changing gateway origin without providing a new token clears stored token.
            switched = client.put(
                "/api/settings",
                headers=_auth_headers(app),
                json={"expected_revision": 2, "gateway_url": "wss://second.invalid/ws/session"},
            )
            assert switched.status_code == 200
            assert switched.json()["has_auth_token"] is False

            # Supplying a token without binding gateway_url/expected_gateway_url is rejected with 409.
            unbound_tok = client.put(
                "/api/settings",
                headers=_auth_headers(app),
                json={"expected_revision": 3, "gateway_auth_token": "tok-unbound"},
            )
            assert unbound_tok.status_code == 409
            assert unbound_tok.json()["code"] == "gateway_origin_required"
            assert store.get().gateway_auth_token == ""

            # Supplying a token with mismatched expected_gateway_url is rejected with 409.
            wrong_origin = client.put(
                "/api/settings",
                headers=_auth_headers(app),
                json={
                    "expected_revision": 3,
                    "gateway_auth_token": "tok-for-first",
                    "expected_gateway_url": "wss://first.invalid/ws/session",
                },
            )
            assert wrong_origin.status_code == 409
            assert wrong_origin.json()["code"] == "gateway_origin_mismatch"
            assert store.get().gateway_auth_token == ""

        # Reloading store keeps the cleared token cleared even though cfg still has env_token.
        store_reloaded = UiSettingsStore(state_dir, UiSettings.from_app_settings(cfg))
        assert store_reloaded.get().gateway_url == "wss://second.invalid/ws/session"
        assert store_reloaded.get().gateway_auth_token == ""

        # Explicit clear persists across reload on same origin too.
        state_dir2 = tmp_path / "state_clear"
        s_clear = UiSettingsStore(state_dir2, UiSettings.from_app_settings(cfg))
        s_clear.update(UiSettingsPatch(expected_revision=1, clear_auth_token=True))
        s_clear2 = UiSettingsStore(state_dir2, UiSettings.from_app_settings(cfg))
        assert s_clear2.get().gateway_auth_token == ""

        # Write failure keeps in-memory state identical to disk.
        rev_before = store_reloaded.get().revision
        with (
            patch.object(store_reloaded, "_persist_locked", side_effect=OSError("disk full")),
            pytest.raises(OSError),
        ):
            store_reloaded.update(UiSettingsPatch(expected_revision=rev_before, max_steps=7))
        assert store_reloaded.get().revision == rev_before
        assert (
            json.loads(store_reloaded.file_path.read_text(encoding="utf-8"))["revision"]
            == rev_before
        )

        # Cross-instance concurrent updates on same base revision reject the second writer,
        # and reads from inst_b reflect inst_a's disk update immediately.
        shared_dir = tmp_path / "shared_lock"
        inst_a = UiSettingsStore(shared_dir, UiSettings())
        inst_b = UiSettingsStore(shared_dir, UiSettings())
        inst_a.update(UiSettingsPatch(expected_revision=1, max_steps=5))
        assert inst_b.get().revision == 2
        assert inst_b.get().max_steps == 5
        with pytest.raises(ValueError, match="stale_revision"):
            inst_b.update(UiSettingsPatch(expected_revision=1, voice_tts=True))
        assert UiSettingsStore(shared_dir, UiSettings()).get().max_steps == 5

        # Concurrent threads in same process also enforce optimistic concurrency.
        def _race(_: int) -> str:
            try:
                return str(
                    inst_a.update(UiSettingsPatch(expected_revision=2, max_steps=9)).revision
                )
            except ValueError as exc:
                return str(exc)

        with ThreadPoolExecutor(2) as pool:
            results = sorted(pool.map(_race, range(2)))
        assert results == ["3", "stale_revision"]

        # Corrupt / out-of-range disk state recovers safely and drops disk token if URL was corrupt.
        bad_dir = tmp_path / "corrupt"
        bad_dir.mkdir()
        (bad_dir / "ui_settings.json").write_text(
            json.dumps(
                {
                    "gateway_url": "file:///etc/passwd",
                    "gateway_auth_token": "leaked-for-bad-url",
                    "max_fps": "fast",
                    "max_steps": 0,
                    "work_mode": "step",
                }
            ),
            encoding="utf-8",
        )
        recovered = UiSettingsStore(bad_dir, UiSettings()).get()
        assert recovered.work_mode == "step"
        assert recovered.max_fps == 4.0
        assert recovered.max_steps == 40
        assert recovered.gateway_auth_token == ""
    finally:
        os.umask(old_umask)


@pytest.mark.asyncio
async def test_gateway_probe_origin_bound_token_and_no_exfiltration(
    tmp_path: pathlib.Path,
) -> None:
    cfg = replace(
        AppSettings(),
        gateway=replace(AppSettings().gateway, auth_token="probe-secret-token"),
        gateway_url="wss://first.invalid/ws/session",
    )
    app = create_ui_app(cfg, virtual_runtime=True, state_dir=tmp_path / "probe")
    observed: list[tuple[str, str, bool]] = []

    def _handler(req: httpx.Request) -> httpx.Response:
        observed.append((req.url.scheme, req.url.host, "authorization" in req.headers))
        return httpx.Response(200, json={"ok": True, "protocol": "mysky.v1"})

    orig_async_client = httpx.AsyncClient

    def _mock_client(**kwargs: Any) -> httpx.AsyncClient:
        assert kwargs.get("follow_redirects") is False
        return orig_async_client(**kwargs, transport=httpx.MockTransport(_handler), trust_env=False)

    with patch("mysky.ui_server.httpx.AsyncClient", _mock_client), TestClient(app) as client:
        # Same normalized origin & TLS level attaches stored token.
        r1 = client.post(
            "/api/gateway/probe",
            headers=_auth_headers(app),
            json={"gateway_url": "wss://first.invalid/ws/session"},
        )
        assert r1.status_code == 200 and r1.json()["ok"] is True

        # Different host does NOT attach stored token.
        r2 = client.post(
            "/api/gateway/probe",
            headers=_auth_headers(app),
            json={"gateway_url": "wss://second.invalid/ws/session"},
        )
        assert r2.status_code == 200 and r2.json()["ok"] is True

        # TLS downgrade on same host does NOT attach stored wss token.
        r3 = client.post(
            "/api/gateway/probe",
            headers=_auth_headers(app),
            json={"gateway_url": "ws://first.invalid/ws/session"},
        )
        assert r3.status_code == 200 and r3.json()["ok"] is True

        # Embedded credentials are rejected with 400.
        r4 = client.post(
            "/api/gateway/probe",
            headers=_auth_headers(app),
            json={"gateway_url": "wss://u:p@first.invalid/ws/session"},
        )
        assert r4.status_code == 400

    assert observed == [
        ("https", "first.invalid", True),
        ("https", "second.invalid", False),
        ("http", "first.invalid", False),
    ]


def test_confirm_strict_types_exact_id_and_single_shot(tmp_path: pathlib.Path) -> None:
    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "cfm")
    hub = app.state.mysky_ui_hub
    hub._run_id = 7

    # Empty ID, string "false", mismatched ID, and duplicate reply after deny must all be rejected.
    for mode in ("empty_id", "string_false", "mismatch", "duplicate_after_deny"):
        p = _PendingConfirm(request_id="cfm-123", run_id=7, describe="hotkey cmd+q", reason="risky")
        hub._pending_confirm = p
        if mode == "duplicate_after_deny":
            assert hub.resolve_confirm("cfm-123", False) is True
            assert p.approved is False
            assert hub.resolve_confirm("cfm-123", True) is False
            assert p.approved is False
        elif mode == "empty_id":
            assert hub.resolve_confirm("", True) is False
            assert p.approved is False
        elif mode == "string_false":
            assert hub.resolve_confirm("cfm-123", "false") is False
            assert p.approved is False
        elif mode == "mismatch":
            assert hub.resolve_confirm("cfm-other", True) is False
            assert p.approved is False
        hub._pending_confirm = None


@pytest.mark.asyncio
async def test_ui_lifecycle_stop_supersede_and_disconnect_prevent_stale_clicks(
    tmp_path: pathlib.Path,
) -> None:
    class _PauseGate:
        def __init__(self) -> None:
            self.entered = asyncio.Event()
            self.release = asyncio.Event()

        async def send_json(self, msg: dict[str, Any]) -> None:
            if (
                msg.get("type") == "status"
                and msg.get("status", {}).get("state") == "running"
                and not self.entered.is_set()
            ):
                self.entered.set()
                await asyncio.wait_for(self.release.wait(), timeout=4.0)

    gw_app = create_gateway_app(AppSettings(), planner=ScriptedPlanner())
    gw_server = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_server.serve())
    while not gw_server.started:
        await asyncio.sleep(0.01)
    gw_port = gw_server.servers[0].sockets[0].getsockname()[1]
    base_cfg = replace(AppSettings(), gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session")

    try:
        for mode, expected_clicks in (
            ("control", [1]),
            ("stop", [0]),
            ("supersede", [0, 1]),
            ("disconnect", [0]),
        ):
            created: list[VirtualDesktopRuntime] = []

            def _factory(
                bucket: list[VirtualDesktopRuntime] = created,
            ) -> VirtualDesktopRuntime:
                rt = VirtualDesktopRuntime()
                bucket.append(rt)
                return rt

            app = create_ui_app(
                base_cfg,
                virtual_runtime=True,
                runtime_factory=_factory,
                state_dir=tmp_path / f"life_{mode}",
            )
            hub = app.state.mysky_ui_hub
            gate = _PauseGate()
            await hub.register(gate)

            start_t = asyncio.create_task(hub.start_goal("first"))
            await asyncio.wait_for(gate.entered.wait(), timeout=4.0)
            if mode == "stop":
                stopped = await hub.stop_goal("user")
                assert stopped is True
                assert hub.status_dict()["state"] == "idle"
                assert created[0].buttons[0].clicked_count == 0
            elif mode == "supersede":
                await hub.start_goal("second")
                if hub._task is not None:
                    await asyncio.wait_for(hub._task, timeout=5.0)
            elif mode == "disconnect":
                hub.unregister(gate)

            gate.release.set()
            await start_t
            if hub._task is not None:
                await asyncio.wait_for(hub._task, timeout=5.0)

            actual = [rt.buttons[0].clicked_count for rt in created]
            assert actual == expected_clicks, f"mode={mode}: {actual} != {expected_clicks}"
            await hub.close()
    finally:
        gw_server.should_exit = True
        await gw_task


@pytest.mark.asyncio
async def test_ui_server_e2e_confirm_hit_deny_recording_and_local_audio(
    tmp_path: pathlib.Path,
) -> None:
    # (500, 500) hits VirtualButton("CONFIRM", 540..740, 310..410) on 1280x720.
    planner = ScriptedPlanner(
        actions=[
            DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "q"), reason="Close app"),
            DesktopAction(
                kind=ActionKind.CLICK,
                target=NormCoord(x=500, y=500),
                label="CONFIRM",
                reason="Click confirm",
            ),
            DesktopAction(kind=ActionKind.DONE, reason="All done"),
        ]
    )
    gw_cfg = replace(AppSettings(), model=replace(AppSettings().model, provider="mock"))
    gw_app = create_gateway_app(gw_cfg, planner=planner)
    gw_server = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_server.serve())
    while not gw_server.started:
        await asyncio.sleep(0.01)
    gw_port = gw_server.servers[0].sockets[0].getsockname()[1]

    runtime = VirtualDesktopRuntime()
    state_dir = tmp_path / "e2e_state"
    ui_cfg = replace(
        AppSettings(),
        gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
        safety=replace(AppSettings().safety, mode="supervised"),
    )
    ui_app = create_ui_app(
        ui_cfg,
        virtual_runtime=True,
        runtime_factory=lambda: runtime,
        state_dir=state_dir,
        local_asr=MockASRBackend(["停下"]),
    )
    ui_server = uvicorn.Server(uvicorn.Config(ui_app, host="127.0.0.1", port=0, log_level="error"))
    ui_task = asyncio.create_task(ui_server.serve())
    while not ui_server.started:
        await asyncio.sleep(0.01)
    ui_port = ui_server.servers[0].sockets[0].getsockname()[1]
    token = ui_app.state.mysky_ui_token

    try:
        import websockets

        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{ui_port}",
            headers={UI_TOKEN_HEADER: token},
            trust_env=False,
        ) as api_client:
            t_hud = (await api_client.post("/api/ws-ticket", json={"scope": "hud"})).json()[
                "ticket"
            ]
            t_aud1 = (await api_client.post("/api/ws-ticket", json={"scope": "audio"})).json()[
                "ticket"
            ]
            t_aud2 = (await api_client.post("/api/ws-ticket", json={"scope": "audio"})).json()[
                "ticket"
            ]

        ws_url = f"ws://127.0.0.1:{ui_port}/ws/hud"
        async with websockets.connect(
            ws_url,
            subprotocols=[
                websockets.Subprotocol(WS_SUBPROTOCOL),
                websockets.Subprotocol(f"{WS_TICKET_PREFIX}{t_hud}"),
            ],
        ) as ws:
            snap = json.loads(await ws.recv())
            assert snap["type"] == "snapshot"

            # Enable real local session trace recording.
            await ws.send(json.dumps({"type": "recording.set", "enabled": True}))
            rec_msg = json.loads(await ws.recv())
            assert rec_msg["type"] == "settings.updated"
            assert rec_msg["settings"]["record_session"] is True

            # Run 1: deny confirmation -> CONFIRM button must remain 0 clicks.
            await ws.send(json.dumps({"type": "task.start", "goal": "Deny risky"}))
            for _ in range(25):
                ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                if ev.get("type") == "confirm.request":
                    assert "hotkey cmd+q" in ev["describe"]
                    await ws.send(
                        json.dumps(
                            {
                                "type": "confirm.reply",
                                "request_id": ev["request_id"],
                                "approved": False,
                            }
                        )
                    )
                elif ev.get("type") == "notice" and ev.get("kind") == "error":
                    break
            assert runtime.buttons[0].clicked_count == 0

            # Run 2: approve confirmation -> CONFIRM button clicked once & JSONL trace written (0o600).
            await ws.send(json.dumps({"type": "task.start", "goal": "Approve target"}))
            seen_done = False
            for _ in range(30):
                ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                if ev.get("type") == "confirm.request":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "confirm.reply",
                                "request_id": ev["request_id"],
                                "approved": True,
                            }
                        )
                    )
                elif ev.get("type") == "notice" and ev.get("kind") == "done":
                    seen_done = True
                    break
            assert seen_done is True
            assert runtime.buttons[0].clicked_count == 1

            trace_files = sorted((state_dir / "sessions").glob("run-*.jsonl"))
            assert len(trace_files) >= 2
            if sys.platform != "win32":
                assert stat.S_IMODE(trace_files[-1].stat().st_mode) == 0o600
            entries = [
                json.loads(line)
                for line in trace_files[-1].read_text(encoding="utf-8").splitlines()
            ]
            assert entries[0]["event"] == "run.start"
            assert "goal" not in entries[0]
            assert any(e["event"] == "step" and e["action_kind"] == "click" for e in entries)
            assert entries[-1]["event"] == "run.end" and entries[-1]["completed"] is True

        # Local audio WS streams synthetic speech on-device and returns final stop transcript.
        audio_url = f"ws://127.0.0.1:{ui_port}/ws/hud-audio"
        async with websockets.connect(
            audio_url,
            subprotocols=[
                websockets.Subprotocol(WS_SUBPROTOCOL),
                websockets.Subprotocol(f"{WS_TICKET_PREFIX}{t_aud1}"),
            ],
        ) as aws:
            ready = json.loads(await asyncio.wait_for(aws.recv(), timeout=3.0))
            assert ready["type"] == "audio.ready"
            pcm = (np.sin(2 * np.pi * 440 * np.arange(5600) / 16000) * 6500).astype("<i2").tobytes()
            await aws.send(pcm)
            await aws.send(json.dumps({"type": "flush"}))
            final_ev: dict[str, Any] = {}
            for _ in range(5):
                ev = json.loads(await asyncio.wait_for(aws.recv(), timeout=3.0))
                if ev.get("type") == "transcript.final":
                    final_ev = ev
                    break
            assert final_ev.get("is_stop") is True
            assert final_ev.get("text") == "停下"

        # Disabling voice_channel rejects /ws/hud-audio with audio.error (never audio.ready).
        cur = ui_app.state.mysky_ui_store.get()
        ui_app.state.mysky_ui_store.update(
            UiSettingsPatch(expected_revision=cur.revision, voice_channel="off")
        )
        async with websockets.connect(
            audio_url,
            subprotocols=[
                websockets.Subprotocol(WS_SUBPROTOCOL),
                websockets.Subprotocol(f"{WS_TICKET_PREFIX}{t_aud2}"),
            ],
        ) as aws_off:
            err_ev = json.loads(await asyncio.wait_for(aws_off.recv(), timeout=3.0))
            assert err_ev["type"] == "audio.error"
    finally:
        ui_server.should_exit = True
        gw_server.should_exit = True
        await asyncio.gather(ui_task, gw_task)


@pytest.mark.asyncio
async def test_confirm_cancel_race_never_leaves_hub_stuck_in_waiting_user(
    tmp_path: pathlib.Path,
) -> None:
    import threading

    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "race")
    hub = app.state.mysky_ui_hub
    loop = asyncio.get_running_loop()
    hub._run_id = 1
    hub._state = "running"
    confirm_cb = hub._make_confirm_callback(loop, run_id=1)

    entered = threading.Event()
    release = threading.Event()

    class _SlowLock:
        def __init__(self) -> None:
            self._inner = threading.Lock()
            self._exits = 0

        def __enter__(self) -> None:
            self._inner.acquire()

        def __exit__(self, *args: Any) -> None:
            self._exits += 1
            self._inner.release()
            if self._exits == 1:
                entered.set()
                release.wait(2.0)

    hub._confirm_lock = _SlowLock()  # type: ignore[assignment]
    result_box: list[bool] = []

    def _run_cb() -> None:
        result_box.append(
            confirm_cb(DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "q")), "risky")
        )

    worker = threading.Thread(target=_run_cb)
    worker.start()
    assert await asyncio.to_thread(entered.wait, 2.0) is True
    hub._invalidate_active_sync()
    assert hub._state == "idle"
    release.set()
    await asyncio.to_thread(worker.join, 2.0)
    await asyncio.sleep(0.05)

    assert result_box == [False]
    assert hub._state == "idle"
    assert hub.status_dict()["active"] is False


@pytest.mark.asyncio
async def test_ui_cli_subprocess_logs_never_leak_token_on_accept_or_reject(
    tmp_path: pathlib.Path,
) -> None:
    import re
    import secrets
    import sys

    import websockets
    import websockets.exceptions

    marker = secrets.token_urlsafe(24)
    env = dict(os.environ)
    env["MYSKY_UI_TOKEN"] = marker
    env["MYSKY_HOME"] = str(tmp_path / "cli_home")
    proc = await asyncio.create_subprocess_exec(
        sys.executable,
        "-m",
        "mysky.cli",
        "ui",
        "--host",
        "127.0.0.1",
        "--port",
        "0",
        "--virtual",
        env=env,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.PIPE,
    )
    try:
        port = 0
        assert proc.stderr is not None
        collected_startup = bytearray()
        for _ in range(40):
            line = await asyncio.wait_for(proc.stderr.readline(), timeout=5.0)
            if not line:
                break
            collected_startup.extend(line)
            m = re.search(rb"http://127\.0\.0\.1:(\d+)", line)
            if m:
                port = int(m.group(1))
                break
        assert port > 0

        # 1) Rejected legacy query-token WS attempt must fail AND not leak marker into server logs.
        with pytest.raises(websockets.exceptions.WebSocketException):
            async with websockets.connect(f"ws://127.0.0.1:{port}/ws/hud?token={marker}"):
                pass

        # 2) Valid ticket-authenticated HUD WS attempt must succeed AND not leak marker into logs.
        async with httpx.AsyncClient(
            base_url=f"http://127.0.0.1:{port}",
            headers={UI_TOKEN_HEADER: marker},
            trust_env=False,
        ) as client:
            ticket = (await client.post("/api/ws-ticket", json={"scope": "hud"})).json()["ticket"]
        async with websockets.connect(
            f"ws://127.0.0.1:{port}/ws/hud",
            subprotocols=[
                websockets.Subprotocol(WS_SUBPROTOCOL),
                websockets.Subprotocol(f"{WS_TICKET_PREFIX}{ticket}"),
            ],
        ) as ws:
            snap = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
            assert snap["type"] == "snapshot"
    finally:
        proc.terminate()
        try:
            out, err = await asyncio.wait_for(proc.communicate(), timeout=5.0)
        except asyncio.TimeoutError:
            proc.kill()
            out, err = await proc.communicate()

    combined = bytes(collected_startup) + out + err
    assert marker.encode("utf-8") not in combined
    assert b"?token=" not in combined


@pytest.mark.asyncio
async def test_cli_override_disk_missing_url_delete_and_supersede_confirm_and_trace_safety(
    tmp_path: pathlib.Path,
) -> None:
    import secrets

    from mysky import cli

    marker = secrets.token_hex(10)
    a = "wss://first.invalid/ws/session"
    b = "wss://second.invalid/ws/session"
    down = "ws://first.invalid/ws/session"

    # 1. Disk missing gateway_url drops orphaned disk token; deleting file drops cached token.
    d_state = tmp_path / "disk_edges"
    d_state.mkdir()
    (d_state / "ui_settings.json").write_text(
        json.dumps({"gateway_auth_token": marker}), encoding="utf-8"
    )
    assert UiSettingsStore(d_state, UiSettings()).get().gateway_auth_token == ""
    (d_state / "ui_settings.json").write_text(
        json.dumps({"gateway_url": a, "gateway_auth_token": marker}), encoding="utf-8"
    )
    st = UiSettingsStore(d_state, UiSettings())
    assert st.get().gateway_auth_token == marker
    # Deleting ui_settings.json then immediately calling update() without prior get() must
    # enforce stale_revision and never resurrect the deleted gateway_auth_token.
    st_direct = UiSettingsStore(d_state, UiSettings())
    saved = st_direct.update(UiSettingsPatch(work_mode="step", expected_revision=1))
    assert saved.revision == 2
    assert saved.gateway_auth_token == marker
    st_direct.file_path.unlink()
    with pytest.raises(ValueError, match="stale_revision"):
        st_direct.update(UiSettingsPatch(work_mode="continuous", expected_revision=2))
    assert not st_direct.file_path.exists()
    assert st_direct.get().gateway_auth_token == ""
    assert st.get().gateway_auth_token == ""

    # 2. CLI `--gateway-url` cross-origin / TLS downgrade drops inherited env token.
    seen_token: list[str] = []
    for url, expect_retained in ((a, True), (b, False), (down, False)):

        class _CaptureServer:
            def __init__(self, config: Any) -> None:
                self._app = config.app

            def run(self) -> None:
                seen_token.append(self._app.state.mysky_ui_store.get().gateway_auth_token)

        home = tmp_path / f"cli_{expect_retained}_{url.split(':')[0]}"
        with (
            patch.dict(
                os.environ,
                {
                    "MYSKY_HOME": str(home),
                    "MYSKY_GATEWAY_URL": a,
                    "MYSKY_GATEWAY_AUTH_TOKEN": marker,
                },
            ),
            patch.object(cli.uvicorn, "Server", _CaptureServer),
        ):
            assert cli.main(["ui", "--virtual", "--gateway-url", url]) == 0
        assert (seen_token[-1] == marker) is expect_retained

    # 3. Immediate cancel writes run.end AND ASK trace records closed enum reason_code (no free text).
    gw_app = create_gateway_app(
        AppSettings(),
        planner=ScriptedPlanner([DesktopAction(kind=ActionKind.ASK, reason=marker)]),
    )
    gw_srv = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_srv.serve())
    while not gw_srv.started:
        await asyncio.sleep(0.01)
    gw_port = gw_srv.servers[0].sockets[0].getsockname()[1]
    base_cfg = replace(AppSettings(), gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session")
    try:
        for mode in ("immediate_cancel", "ask"):
            rec_dir = tmp_path / f"rec_{mode}"
            ui_app = create_ui_app(base_cfg, virtual_runtime=True, state_dir=rec_dir)
            ui_app.state.mysky_ui_store.update(UiSettingsPatch(record_session=True))
            hub = ui_app.state.mysky_ui_hub
            await hub.start_goal(marker)
            if mode == "immediate_cancel":
                await hub.stop_goal("instant")
            else:
                assert hub._task is not None
                await asyncio.wait_for(hub._task, timeout=5.0)
            await hub.close()
            trace_file = next((rec_dir / "sessions").glob("*.jsonl"))
            rows = [
                json.loads(line) for line in trace_file.read_text(encoding="utf-8").splitlines()
            ]
            assert rows[0]["event"] == "run.start"
            assert rows[-1]["event"] == "run.end"
            assert marker not in trace_file.read_text(encoding="utf-8")

        # 4. Superseding a task waiting for confirmation broadcasts `confirm.resolved`.
        sup_app = create_ui_app(base_cfg, virtual_runtime=True, state_dir=tmp_path / "sup_cfm")
        sup_hub = sup_app.state.mysky_ui_hub
        captured: list[dict[str, Any]] = []

        class _Sink:
            async def send_json(self, payload: dict[str, Any]) -> None:
                captured.append(payload)

        await sup_hub.register(_Sink())
        p = _PendingConfirm(
            request_id="cfm-sup-1", run_id=1, describe="hotkey cmd+q", reason="risky"
        )
        sup_hub._run_id = 1
        sup_hub._state = "waiting_user"
        sup_hub._pending_confirm = p
        await sup_hub.start_goal("new goal")
        assert any(
            m.get("type") == "confirm.resolved"
            and m.get("request_id") == "cfm-sup-1"
            and m.get("approved") is False
            for m in captured
        )
        await sup_hub.close()
    finally:
        gw_srv.should_exit = True
        await gw_task


@pytest.mark.asyncio
async def test_ui_hub_monotonic_status_seq_and_scoped_cancel_req_id(
    tmp_path: pathlib.Path,
) -> None:
    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "seq_scope")
    hub = app.state.mysky_ui_hub
    s0 = hub.status_dict()
    assert s0["run_id"] == 0 and s0["status_seq"] == 0

    started = await hub.start_goal("task A", client_req_id="hud-a-1")
    assert started is True
    s1 = hub.status_dict()
    assert s1["active"] is True
    assert s1["run_id"] > s0["run_id"]
    assert s1["status_seq"] > s0["status_seq"]
    assert s1["client_req_id"] == "hud-a-1"

    # Scoped cancel for a different client_req_id must NOT stop task A.
    stopped_other = await hub.stop_goal("esc_key", cancel_req_id="hud-b-1")
    assert stopped_other is False
    assert hub.status_dict()["active"] is True
    assert hub.status_dict()["client_req_id"] == "hud-a-1"

    # Pre-cancelled client_req_id is ignored if it later arrives.
    assert await hub.start_goal("stale task B", client_req_id="hud-b-1") is False
    assert hub.status_dict()["client_req_id"] == "hud-a-1"

    # Scoped cancel for the matching client_req_id stops task A and bumps status_seq.
    stopped_own = await hub.stop_goal("esc_key", cancel_req_id="hud-a-1")
    assert stopped_own is True
    s2 = hub.status_dict()
    assert s2["active"] is False
    assert s2["run_id"] > s1["run_id"]
    assert s2["status_seq"] > s1["status_seq"]
    assert s2["client_req_id"] is None
    await hub.close()


def test_legacy_confirm_destructive_ignored_and_supervised_confirm_enforced(
    tmp_path: pathlib.Path,
) -> None:
    state_dir = tmp_path / "legacy_cfg"
    state_dir.mkdir()
    (state_dir / "ui_settings.json").write_text(
        json.dumps(
            {
                "work_mode": "step",
                "safety_mode": "supervised",
                "confirm_destructive": False,
                "revision": 3,
            }
        ),
        encoding="utf-8",
    )

    store = UiSettingsStore(state_dir, UiSettings())
    loaded = store.get()
    assert loaded.work_mode == "step"
    assert loaded.safety_mode == "supervised"
    assert loaded.revision == 3
    assert "confirm_destructive" not in loaded.public_dict()
    assert "confirm_destructive" not in loaded.disk_dict()

    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=state_dir)
    with TestClient(app) as client:
        resp = client.get("/api/settings", headers=_auth_headers(app))
        assert resp.status_code == 200
        body = resp.json()
        assert body["work_mode"] == "step"
        assert "confirm_destructive" not in body

        # Legacy clients sending `confirm_destructive` in PUT payload are accepted via extra="ignore".
        upd = client.put(
            "/api/settings",
            headers=_auth_headers(app),
            json={"expected_revision": 3, "confirm_destructive": False, "max_steps": 15},
        )
        assert upd.status_code == 200
        assert upd.json()["max_steps"] == 15
        assert "confirm_destructive" not in upd.json()

    # Persisted disk file no longer writes the deprecated field.
    persisted = json.loads((state_dir / "ui_settings.json").read_text(encoding="utf-8"))
    assert "confirm_destructive" not in persisted

    # Supervised mode continues to enforce destructive confirmation without passing removed field.
    merged_app_cfg = store.get().to_app_settings(AppSettings())
    assert merged_app_cfg.safety.mode == "supervised"
    guard = SafetyGuard(merged_app_cfg.safety)
    verdict_hotkey = guard.check_action(
        DesktopAction(kind=ActionKind.HOTKEY, keys=("cmd", "q")),
        window_title="Editor",
        frame_digest="f1",
    )
    assert verdict_hotkey.allowed is False
    assert verdict_hotkey.requires_confirmation is True
    verdict_model = guard.check_action(
        DesktopAction(
            kind=ActionKind.CLICK,
            target=NormCoord(x=500, y=500),
            risk="destructive",
        ),
        window_title="Editor",
        frame_digest="f2",
    )
    assert verdict_model.allowed is False
    assert verdict_model.requires_confirmation is True


@pytest.mark.asyncio
async def test_ui_direct_duplex_probe_no_mode_exposure_and_e2e_run(
    tmp_path: pathlib.Path,
) -> None:
    from mysky.config import DuplexSettings, ModelSettings, SafetySettings
    from mysky.duplex import VllmDuplexPlanner

    # 1. Local UI settings/status/WS snapshot never expose duplex_mode or grounding_model,
    #    and legacy disk files containing stale duplex_mode keys load cleanly.
    state_dir = tmp_path / "duplex_ui_state"
    ui_app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=state_dir)
    with TestClient(ui_app) as client:
        s0 = client.get("/api/settings", headers=_auth_headers(ui_app)).json()
        assert "duplex_mode" not in s0
        st0 = client.get("/api/status", headers=_auth_headers(ui_app)).json()
        assert "duplex_mode" not in st0

        with client.websocket_connect("/ws/hud", headers=_auth_headers(ui_app)) as ws:
            snap = ws.receive_json()
            assert snap["type"] == "snapshot"
            assert "duplex_mode" not in snap["settings"]
            assert "duplex_mode" not in snap["status"]

    legacy_dir = tmp_path / "duplex_legacy"
    legacy_dir.mkdir()
    (legacy_dir / "ui_settings.json").write_text(
        json.dumps({"duplex_mode": "invalid_mode", "work_mode": "step"}),
        encoding="utf-8",
    )
    rec = UiSettingsStore(legacy_dir, UiSettings()).get()
    assert rec.work_mode == "step"
    assert not hasattr(rec, "duplex_mode")

    # 2. Live gateway probe + E2E full-duplex vllm_mysky Skydive-17 run via UiControlHub.
    call_n = 0

    def _vllm_handler(request: httpx.Request) -> httpx.Response:
        nonlocal call_n
        call_n += 1
        out = (
            "<|respond|>move 500,500\nclick<|im_end|>"
            if call_n == 1
            else "<|respond|>stop<|im_end|>"
        )
        sse = (
            f"data: {json.dumps({'choices': [{'index': 0, 'delta': {'content': out}, 'finish_reason': 'stop', 'stop_reason': 248046}]})}\n\n"
            "data: [DONE]\n\n"
        ).encode()
        return httpx.Response(200, content=sse)

    mock_client = httpx.AsyncClient(transport=httpx.MockTransport(_vllm_handler))
    duplex_cfg = DuplexSettings(
        base_url="http://127.0.0.1:8001/v1",
        model="MySky-9B-test",
        profile="vllm_mysky",
    )
    gw_cfg = AppSettings(
        model=ModelSettings(provider="duplex"),
        duplex=duplex_cfg,
        safety=SafetySettings(mode="autonomous"),
    )
    gw_app = create_gateway_app(gw_cfg, planner=VllmDuplexPlanner(duplex_cfg, client=mock_client))
    gw_srv = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_srv.serve())
    while not gw_srv.started:
        await asyncio.sleep(0.01)
    try:
        gw_port = gw_srv.servers[0].sockets[0].getsockname()[1]
        gw_url = f"ws://127.0.0.1:{gw_port}/ws/session"
        e2e_cfg = replace(
            AppSettings(),
            gateway_url=gw_url,
            safety=SafetySettings(mode="autonomous"),
        )
        rt = VirtualDesktopRuntime()
        e2e_ui = create_ui_app(
            e2e_cfg,
            virtual_runtime=True,
            runtime_factory=lambda: rt,
            state_dir=tmp_path / "e2e_ui",
        )

        # Verify /api/gateway/probe returns clean duplex metadata without mode fields.
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=e2e_ui), base_url="http://127.0.0.1"
        ) as probe_client:
            probe = await probe_client.post(
                "/api/gateway/probe",
                headers=_auth_headers(e2e_ui),
                json={"gateway_url": gw_url},
            )
            assert probe.status_code == 200
            pdata = probe.json()
            assert pdata["ok"] is True
            assert pdata["provider"] == "duplex"
            assert pdata["model"] == "MySky-9B-test"
            assert pdata["duplex_profile"] == "vllm_mysky"
            assert pdata["action_format"] == "skydive_17"
            assert "duplex_mode" not in pdata
            assert "duplex_modes" not in pdata
            assert "grounding_model" not in pdata

        hub = e2e_ui.state.mysky_ui_hub
        await hub.start_goal("Click CONFIRM")
        assert hub._task is not None
        await asyncio.wait_for(hub._task, timeout=5.0)
        assert rt.buttons[0].clicked_count == 1
        await hub.close()
    finally:
        gw_srv.should_exit = True
        await gw_task
        await mock_client.aclose()


@pytest.mark.asyncio
async def test_ui_hub_barge_in_resume_steer_confirm_yield_idle_fallback_and_probe_passthrough(
    tmp_path: pathlib.Path,
) -> None:
    import websockets as ws_lib

    from mysky.config import GatewaySettings, SafetySettings

    # 1. /api/gateway/probe passes through boolean duplex_streaming & live_steering when present.
    probe_app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "probe_cap")
    responses = [
        {"ok": True, "protocol": "mysky.v1", "duplex_streaming": True, "live_steering": True},
        {"ok": True, "protocol": "mysky.v1"},
    ]
    idx = [0]

    def _probe_handler(_req: httpx.Request) -> httpx.Response:
        body = responses[idx[0]]
        idx[0] += 1
        return httpx.Response(200, json=body)

    orig_async_client = httpx.AsyncClient

    def _mock_probe_client(**kwargs: Any) -> httpx.AsyncClient:
        return orig_async_client(
            **kwargs, transport=httpx.MockTransport(_probe_handler), trust_env=False
        )

    with (
        patch("mysky.ui_server.httpx.AsyncClient", _mock_probe_client),
        TestClient(probe_app) as client,
    ):
        r_cap = client.post(
            "/api/gateway/probe",
            headers=_auth_headers(probe_app),
            json={"gateway_url": "ws://127.0.0.1:8000/ws/session"},
        )
        assert r_cap.status_code == 200
        cap_json = r_cap.json()
        assert cap_json["duplex_streaming"] is True
        assert cap_json["live_steering"] is True

        r_leg = client.post(
            "/api/gateway/probe",
            headers=_auth_headers(probe_app),
            json={"gateway_url": "ws://127.0.0.1:8000/ws/session"},
        )
        assert r_leg.status_code == 200
        leg_json = r_leg.json()
        assert "duplex_streaming" not in leg_json
        assert "live_steering" not in leg_json

    # 2. Live HUD WS: task.barge_in / task.resume / task.steer (active + confirm yield + idle fallback).
    wait_started = asyncio.Event()
    barge_seen = asyncio.Event()
    resume_seen = asyncio.Event()
    steer_events: list[dict[str, Any]] = []
    goal_starts: list[str] = []

    async def _duplex_ws_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "hud-duplex",
                    "live_steering": True,
                    "duplex_streaming": True,
                }
            )
        )
        seq = 0
        goal_text = ""
        turn_n = 0
        steered_once = False
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                goal_text = str(msg.get("goal") or "")
                goal_starts.append(goal_text)
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "hud-duplex",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
                if msg.get("trigger") == "passive":
                    await ws.send(
                        json.dumps(
                            {
                                "type": "turn.silent",
                                "session_id": "hud-duplex",
                                "revision": 1,
                                "frame_seq": seq,
                            }
                        )
                    )
            elif mtype == "goal.barge_in":
                barge_seen.set()
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.barge_in.ack",
                            "session_id": "hud-duplex",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.resume":
                resume_seen.set()
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.resumed",
                            "session_id": "hud-duplex",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.steer":
                steered_once = True
                steer_events.append(msg)
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.steered",
                            "session_id": "hud-duplex",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "turn.request":
                turn_n += 1
                if goal_text == "空闲补发任务":
                    act: dict[str, Any] = (
                        {"action": "click", "x": 500, "y": 500}
                        if turn_n == 1
                        else {"action": "done", "reason": "fallback_started_ok"}
                    )
                elif not steered_once:
                    if turn_n == 1:
                        wait_started.set()
                        act = {"action": "wait", "duration_ms": 5000}
                    elif turn_n == 2:
                        # Trigger confirmation modal -> barge_in yields safely without killing run.
                        act = {"action": "hotkey", "keys": ["cmd", "q"]}
                    else:
                        # Second confirmation modal -> task.steer yields safely and redirects.
                        act = {"action": "hotkey", "keys": ["cmd", "w"]}
                elif turn_n <= 4:
                    act = {"action": "click", "x": 500, "y": 500}
                else:
                    act = {"action": "done", "reason": "steered_done"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "hud-duplex",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": f"hud-{turn_n}",
                            "action": act,
                        }
                    )
                )

    runtime = VirtualDesktopRuntime()
    state_dir = tmp_path / "hud_steer_state"
    async with ws_lib.serve(_duplex_ws_gw, "127.0.0.1", 0) as gw_srv:
        gw_port = gw_srv.sockets[0].getsockname()[1]
        ui_cfg = replace(
            AppSettings(),
            gateway=GatewaySettings(max_fps=15.0),
            gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
            safety=SafetySettings(mode="supervised", max_steps=10),
        )
        ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            runtime_factory=lambda: runtime,
            state_dir=state_dir,
        )
        cur_rev = ui_app.state.mysky_ui_store.get().revision
        ui_app.state.mysky_ui_store.update(
            UiSettingsPatch(expected_revision=cur_rev, record_session=True)
        )
        ui_server = uvicorn.Server(
            uvicorn.Config(ui_app, host="127.0.0.1", port=0, log_level="error")
        )
        ui_task = asyncio.create_task(ui_server.serve())
        while not ui_server.started:
            await asyncio.sleep(0.01)
        ui_port = ui_server.servers[0].sockets[0].getsockname()[1]
        token = ui_app.state.mysky_ui_token

        try:
            async with ws_lib.connect(
                f"ws://127.0.0.1:{ui_port}/ws/hud",
                additional_headers={UI_TOKEN_HEADER: token},
            ) as ws:
                snap = json.loads(await asyncio.wait_for(ws.recv(), timeout=3.0))
                assert snap["type"] == "snapshot"
                assert snap["status"]["state"] == "idle"
                assert snap["status"]["barge_in"] is False

                async def _recv_until(pred: Any) -> list[dict[str, Any]]:
                    bag: list[dict[str, Any]] = []
                    for _ in range(40):
                        ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=4.0))
                        bag.append(ev)
                        if pred(ev):
                            return bag
                    raise AssertionError(f"Expected event not received; saw: {bag}")

                await ws.send(json.dumps({"type": "task.start", "goal": "初始任务"}))
                await asyncio.wait_for(wait_started.wait(), timeout=3.0)
                await asyncio.sleep(0.05)

                # A) Barge-in & resume during WAIT keeps task alive and toggles status.barge_in.
                await ws.send(json.dumps({"type": "task.barge_in"}))
                await asyncio.wait_for(barge_seen.wait(), timeout=2.0)
                ev_barge = await _recv_until(
                    lambda e: e.get("type") == "status" and e["status"].get("barge_in") is True
                )
                assert ev_barge[-1]["status"]["state"] == "running"

                await ws.send(json.dumps({"type": "task.resume"}))
                await asyncio.wait_for(resume_seen.wait(), timeout=2.0)
                await _recv_until(
                    lambda e: e.get("type") == "status" and e["status"].get("barge_in") is False
                )

                # B) First confirm.request -> task.barge_in safely denies confirm without killing run.
                await _recv_until(lambda e: e.get("type") == "confirm.request")
                await ws.send(json.dumps({"type": "task.barge_in"}))
                ev_cfm_barge = await _recv_until(
                    lambda e: e.get("type") == "status" and e["status"].get("barge_in") is True
                )
                assert any(
                    e.get("type") == "confirm.resolved" and e.get("approved") is False
                    for e in ev_cfm_barge
                )
                assert ev_cfm_barge[-1]["status"]["state"] == "running"
                await ws.send(json.dumps({"type": "task.resume"}))

                # C) Second confirm.request -> task.steer safely yields confirm & steers in-place.
                await _recv_until(lambda e: e.get("type") == "confirm.request")
                steer_text = "别关窗口，直接点确认"
                await ws.send(json.dumps({"type": "task.steer", "text": steer_text}))
                ev_done = await _recv_until(
                    lambda e: e.get("type") == "status" and e["status"].get("state") == "idle"
                )
                assert any(
                    e.get("type") == "confirm.resolved" and e.get("approved") is False
                    for e in ev_done
                )
                assert any(
                    e.get("type") == "notice"
                    and e.get("kind") == "action"
                    and e.get("text") == f"已按新指令调整：{steer_text}"
                    for e in ev_done
                )
                assert any(e.get("type") == "notice" and e.get("kind") == "done" for e in ev_done)
                assert ev_done[-1]["status"]["barge_in"] is False
                assert runtime.hotkeys == []
                assert runtime.buttons[0].clicked_count == 1
                assert len(steer_events) == 1
                assert steer_events[0]["revision"] == 1
                assert steer_events[0]["text"] == steer_text

                # Verify trace recorded goal.steer without leaking raw steering text.
                trace_files = sorted((state_dir / "sessions").glob("run-*.jsonl"))
                assert trace_files
                raw_trace = trace_files[-1].read_text(encoding="utf-8")
                assert steer_text not in raw_trace
                trace_rows = [json.loads(line) for line in raw_trace.splitlines()]
                assert any(
                    r.get("event") == "goal.steer" and r.get("steer_len") == len(steer_text)
                    for r in trace_rows
                )

                # D) Idle race: task.steer when no task is active seamlessly falls back to start_goal.
                await ws.send(json.dumps({"type": "task.steer", "text": "空闲补发任务"}))
                ev_fb = await _recv_until(
                    lambda e: e.get("type") == "notice" and e.get("kind") == "done"
                )
                assert ev_fb[-1]["text"] == "fallback_started_ok"
                assert runtime.buttons[0].clicked_count == 2
                assert goal_starts == ["初始任务", "空闲补发任务"]
        finally:
            ui_server.should_exit = True
            await ui_task


@pytest.mark.asyncio
async def test_ui_gateway_probe_caches_duplex_capabilities_on_status(
    tmp_path: pathlib.Path,
) -> None:
    """UI server caches duplex action_format and clamped video_stream_fps onto /api/status."""
    probe_app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "av_probe")

    def _av_probe_handler(_req: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json={
                "ok": True,
                "protocol": "mysky.v1",
                "duplex_streaming": True,
                "live_steering": True,
                "action_format": "compact",
                "video_stream_fps": 6.0,  # clamped to 4.0
            },
        )

    orig_async_client = httpx.AsyncClient

    def _mock_probe_client(**kwargs: Any) -> httpx.AsyncClient:
        return orig_async_client(
            **kwargs, transport=httpx.MockTransport(_av_probe_handler), trust_env=False
        )

    with (
        patch("mysky.ui_server.httpx.AsyncClient", _mock_probe_client),
        TestClient(probe_app) as client,
    ):
        st_before = client.get("/api/status", headers=_auth_headers(probe_app)).json()
        assert st_before["action_format"] == "json"
        assert st_before["video_stream_fps"] == 0.0
        assert "native_audio_stream" not in st_before
        assert "external_asr_configured" not in st_before

        r_probe = client.post(
            "/api/gateway/probe",
            headers=_auth_headers(probe_app),
            json={"gateway_url": "ws://127.0.0.1:8000/ws/session"},
        )
        assert r_probe.status_code == 200
        pj = r_probe.json()
        assert pj["action_format"] == "compact"
        assert pj["video_stream_fps"] == 4.0
        assert "native_audio_stream" not in pj
        assert "external_asr_configured" not in pj

        st_after = client.get("/api/status", headers=_auth_headers(probe_app)).json()
        assert st_after["action_format"] == "compact"
        assert st_after["video_stream_fps"] == 4.0
        assert "native_audio_stream" not in st_after
        assert "external_asr_configured" not in st_after


@pytest.mark.asyncio
async def test_ui_stop_goal_broadcasts_info_notice_not_done(tmp_path: pathlib.Path) -> None:
    """P2-1: manual stop_goal broadcasts kind='info', ok=False so HUD never flashes green done."""
    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "stop_notice")
    hub = app.state.mysky_ui_hub
    received: list[dict[str, Any]] = []

    class _Sink:
        async def send_json(self, payload: dict[str, Any]) -> None:
            received.append(payload)

    await hub.register(_Sink())
    assert await hub.start_goal("Long running task") is True
    assert await hub.stop_goal("emergency_stop") is True
    await hub.close()

    stop_notices = [
        m
        for m in received
        if m.get("type") == "notice" and "已停止当前操作（emergency_stop）" in str(m.get("text"))
    ]
    assert len(stop_notices) == 1
    assert stop_notices[0]["kind"] == "info"
    assert stop_notices[0]["ok"] is False


@pytest.mark.asyncio
async def test_ui_trace_privacy_default_and_opt_in_atomic_persistence(
    tmp_path: pathlib.Path,
) -> None:
    gw_app = create_gateway_app(AppSettings(), planner=ScriptedPlanner())
    gw_server = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_server.serve())
    while not gw_server.started:
        await asyncio.sleep(0.01)
    gw_port = gw_server.servers[0].sockets[0].getsockname()[1]

    try:
        # 1) Default (trace_verbose=False): zero disk file, raw goal/text/title redacted from memory & WS.
        default_dir = tmp_path / "trace_default"
        ui_cfg = replace(AppSettings(), gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session")
        default_app = create_ui_app(
            ui_cfg, virtual_runtime=True, state_dir=default_dir, trace_verbose=False
        )
        default_hub = default_app.state.mysky_ui_hub
        default_file = default_dir / "latest_trace.jsonl"

        await default_hub.start_goal("Secret goal marker XYZ")
        assert default_hub._task is not None
        await asyncio.wait_for(default_hub._task, timeout=5.0)
        assert not default_file.exists()
        mem_events = default_hub.traces_list()
        assert mem_events[0]["kind"] == "run.start"
        assert "goal" not in mem_events[0]
        assert mem_events[-1]["kind"] == "run.end"
        serialized_default = json.dumps(mem_events, ensure_ascii=False)
        assert "Secret goal marker XYZ" not in serialized_default
        for ev in mem_events:
            assert "window_title" not in ev
            act = ev.get("action")
            if isinstance(act, dict):
                assert "text" not in act
        # GET /api/traces must also keep status minimal (no goal or gateway_url).
        default_client = TestClient(default_app)
        default_headers = {UI_TOKEN_HEADER: default_app.state.mysky_ui_token}
        api_res = default_client.get("/api/traces", headers=default_headers)
        assert api_res.status_code == 200
        api_body = api_res.json()
        assert set(api_body["status"].keys()) == {"active"}
        assert "duplex_mode" not in json.dumps(api_body, ensure_ascii=False)
        assert "Secret goal marker XYZ" not in json.dumps(api_body, ensure_ascii=False)
        assert f":{gw_port}" not in json.dumps(api_body, ensure_ascii=False)
        await default_hub.close()

        # 2) Explicit opt-in (trace_verbose=True): atomic per-run replacement + truthful DELETE failure.
        verbose_dir = tmp_path / "trace_verbose"
        verbose_app = create_ui_app(
            ui_cfg, virtual_runtime=True, state_dir=verbose_dir, trace_verbose=True
        )
        hub = verbose_app.state.mysky_ui_hub
        trace_file = verbose_dir / "latest_trace.jsonl"

        assert not trace_file.exists()
        await hub.start_goal("First goal")
        assert hub._task is not None
        await asyncio.wait_for(hub._task, timeout=5.0)
        assert trace_file.exists()
        run1_lines = [json.loads(ln) for ln in trace_file.read_text(encoding="utf-8").splitlines()]
        assert run1_lines[0]["kind"] == "run.start"
        assert run1_lines[0]["goal"] == "First goal"
        assert run1_lines[-1]["kind"] == "run.end"
        assert any(ev["kind"] == "step.proposal" for ev in run1_lines)
        assert any(ev["kind"] == "step.result" for ev in run1_lines)

        # Starting a new goal atomically replaces the previous file with only the new run's events.
        await hub.start_goal("Second goal")
        assert hub._task is not None
        await asyncio.wait_for(hub._task, timeout=5.0)
        run2_lines = [json.loads(ln) for ln in trace_file.read_text(encoding="utf-8").splitlines()]
        assert run2_lines[0]["kind"] == "run.start"
        assert run2_lines[0]["goal"] == "Second goal"
        assert all(ev["run_id"] == run2_lines[0]["run_id"] for ev in run2_lines)
        assert run2_lines[-1]["kind"] == "run.end"

        # Failed file unlink surfaces HTTP 500 and preserves in-memory traces.
        client = TestClient(verbose_app)
        headers = {UI_TOKEN_HEADER: verbose_app.state.mysky_ui_token}
        with patch.object(pathlib.Path, "unlink", side_effect=OSError("disk busy")):
            fail_resp = client.delete("/api/traces", headers=headers)
            assert fail_resp.status_code == 500
            assert fail_resp.json()["ok"] is False
            assert len(hub.traces_list()) > 0
            assert trace_file.exists()

        # Succeeding DELETE removes latest_trace.jsonl and clears memory.
        ok_resp = client.delete("/api/traces", headers=headers)
        assert ok_resp.status_code == 200
        assert ok_resp.json()["ok"] is True
        assert not trace_file.exists()
        assert hub.traces_list() == []
        await hub.close()
    finally:
        gw_server.should_exit = True
        await gw_task


@pytest.mark.asyncio
async def test_ui_observer_ws_never_blocks_hud_disconnect_cancel_or_mutates(
    tmp_path: pathlib.Path,
) -> None:
    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path / "obs")
    hub = app.state.mysky_ui_hub

    class _MemWs:
        def __init__(self) -> None:
            self.sent: list[dict[str, Any]] = []

        async def send_json(self, payload: dict[str, Any]) -> None:
            self.sent.append(payload)

    hud_ws = _MemWs()
    obs_ws = _MemWs()
    await hub.register(hud_ws, observer=False)
    await hub.register(obs_ws, observer=True)
    assert hud_ws in hub._clients
    assert obs_ws in hub._observers
    assert obs_ws not in hub._clients

    # Both control and observer receive trace events, but observer NEVER gets goal/notice/gateway_url.
    hub._goal = "Private goal secret"
    await hub.broadcast({"type": "status", "status": hub.status_dict()})
    await hub.broadcast(
        {"type": "notice", "kind": "action", "text": "typed secret text", "ok": True}
    )
    await hub.record_trace_async({"kind": "run.start", "run_id": 1, "goal": "Private goal secret"})
    assert any(m.get("type") == "trace.event" for m in obs_ws.sent)
    assert any(m.get("type") == "trace.event" for m in hud_ws.sent)
    assert not any(m.get("type") == "notice" for m in obs_ws.sent)
    obs_dump = json.dumps(obs_ws.sent, ensure_ascii=False)
    assert "Private goal secret" not in obs_dump
    assert "typed secret text" not in obs_dump
    assert "gateway_url" not in obs_dump

    # Two verbose hubs sharing a state_dir: stale Hub A cannot overwrite Hub B's run or recreate cleared file.
    shared_dir = tmp_path / "shared_trace_owners"
    app_a = create_ui_app(
        AppSettings(), virtual_runtime=True, state_dir=shared_dir, trace_verbose=True
    )
    app_b = create_ui_app(
        AppSettings(), virtual_runtime=True, state_dir=shared_dir, trace_verbose=True
    )
    hub_a = app_a.state.mysky_ui_hub
    hub_b = app_b.state.mysky_ui_hub
    shared_file = shared_dir / "latest_trace.jsonl"

    await hub_a.record_trace_async({"kind": "run.start", "run_id": 1, "goal": "Goal A"})
    await hub_b.record_trace_async({"kind": "run.start", "run_id": 1, "goal": "Goal B"})
    await hub_a.record_trace_async({"kind": "step.result", "run_id": 1, "step": 1, "ok": True})
    lines_after_b = [json.loads(ln) for ln in shared_file.read_text(encoding="utf-8").splitlines()]
    assert len(lines_after_b) == 1
    assert lines_after_b[0]["goal"] == "Goal B"

    await hub_a.record_trace_async({"kind": "run.start", "run_id": 2, "goal": "Goal A2"})
    await hub_b.clear_traces()
    assert not shared_file.exists()
    await hub_a.record_trace_async({"kind": "step.result", "run_id": 2, "step": 1, "ok": True})
    assert not shared_file.exists()
    await hub_a.close()
    await hub_b.close()

    # Disconnecting the HUD control client MUST cancel active work even while observer remains connected.
    cancelled = asyncio.Event()

    async def _worker() -> None:
        try:
            await asyncio.Event().wait()
        except asyncio.CancelledError:
            cancelled.set()
            raise

    hub._state = "running"
    hub._run_id = 1
    hub._task = asyncio.create_task(_worker())
    await asyncio.sleep(0)

    hub.unregister(hud_ws)
    await asyncio.wait_for(cancelled.wait(), timeout=2.0)
    assert obs_ws in hub._observers
    assert hub._state == "idle"

    # Observer disconnect leaves clean state; endpoint rejects control commands from role=observer.
    hub.unregister(obs_ws)
    assert not hub._observers
    run_id_before = hub._run_id
    client = TestClient(app)
    token = app.state.mysky_ui_token
    with client.websocket_connect("/ws/hud?role=observer", headers={UI_TOKEN_HEADER: token}) as ws:
        snap = ws.receive_json()
        assert snap["type"] == "snapshot"
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"
        ws.send_json({"type": "task.start", "goal": "ignored by observer"})
        ws.send_json({"type": "ping"})
        assert ws.receive_json()["type"] == "pong"
        assert hub._run_id == run_id_before
        assert hub._task is None
    await hub.close()


@pytest.mark.asyncio
async def test_run_worker_locks_outcome_when_cancelled_during_outcome_broadcast(
    tmp_path: pathlib.Path,
) -> None:
    """Cancellation during outcome broadcast must not diverge recorder JSONL vs trace run.end."""
    from types import SimpleNamespace

    from mysky.ui_server import _SessionRecorder

    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=tmp_path)
    hub = app.state.mysky_ui_hub
    recorder = _SessionRecorder(tmp_path, run_id=1, goal_len=4)

    class _DoneController:
        def __init__(self) -> None:
            self.cancelled = False

        async def run_goal(self, goal: str, *, gateway_url: str) -> Any:
            return SimpleNamespace(completed=True, steps=2, reason="done")

        def cancel(self) -> None:
            self.cancelled = True

    ctrl = _DoneController()
    hub._run_id = 1
    hub._state = "running"
    hub._controller = ctrl
    ready = asyncio.Event()
    ready.set()

    async def _cancel_on_outcome(summary: Any, last_ask: list[str]) -> None:
        raise asyncio.CancelledError

    with (
        patch.object(hub, "_broadcast_run_outcome", side_effect=_cancel_on_outcome),
        pytest.raises(asyncio.CancelledError),
    ):
        await hub._run_worker(
            1,
            ctrl,  # type: ignore[arg-type]
            "test",
            hub._store.get(),
            ready,
            None,
            [],
            recorder,
        )

    assert ctrl.cancelled is False
    rec_rows = [json.loads(line) for line in recorder.path.read_text("utf-8").splitlines()]
    rec_ends = [r for r in rec_rows if r.get("event") == "run.end"]
    assert len(rec_ends) == 1
    assert rec_ends[0]["completed"] is True
    assert rec_ends[0]["reason_code"] == "completed"

    trace_ends = [ev for ev in hub.traces_list() if ev.get("kind") == "run.end"]
    assert len(trace_ends) == 1
    assert trace_ends[0]["completed"] is True
    assert trace_ends[0]["reason"] == "completed"
    await hub.close()


def test_overlay_static_page_route_served(tmp_path: pathlib.Path) -> None:
    dist_dir = tmp_path / "dist"
    dist_dir.mkdir()
    (dist_dir / "overlay.html").write_text(
        "<!doctype html><html><body><div id='root'>overlay</div></body></html>",
        encoding="utf-8",
    )
    app = create_ui_app(
        AppSettings(),
        virtual_runtime=True,
        state_dir=tmp_path / "state",
        dist_dir=dist_dir,
    )
    with TestClient(app) as client:
        resp = client.get("/overlay.html")
        assert resp.status_code == 200
        assert "text/html" in resp.headers.get("content-type", "")
        assert "overlay" in resp.text


@pytest.mark.asyncio
async def test_ui_local_voice_channel_streams_without_upstream_gateway(
    tmp_path: pathlib.Path,
) -> None:
    import socket
    from dataclasses import replace

    # Reserve and immediately release an ephemeral loopback port to guarantee zero upstream listener.
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]

    cfg = replace(
        AppSettings(),
        gateway_url=f"ws://127.0.0.1:{closed_port}/ws/session",
        audio=replace(AppSettings().audio, partial_interval_ms=250),
    )
    app = create_ui_app(
        cfg,
        virtual_runtime=True,
        state_dir=tmp_path / "state_ok",
        ui_token="tok-local",
        local_asr=MockASRBackend(["打开", "打开浏览器"]),
    )
    cur = app.state.mysky_ui_store.get()
    app.state.mysky_ui_store.update(
        UiSettingsPatch(expected_revision=cur.revision, voice_channel="local")
    )

    with TestClient(app) as client:
        tk = client.post(
            "/api/ws-ticket",
            headers={UI_TOKEN_HEADER: "tok-local"},
            json={"scope": "audio"},
        ).json()["ticket"]
        with client.websocket_connect(
            "/ws/hud-audio",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk}"],
        ) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "audio.ready"
            assert ready["asr_mode"] == "local"
            ws.send_json({"type": "state", "active": False, "partial_interval_ms": 250})
            pcm = (np.sin(2 * np.pi * 440 * np.arange(8000) / 16000) * 6500).astype("<i2").tobytes()
            ws.send_bytes(pcm)
            ws.send_json({"type": "flush"})
            msgs: list[dict[str, Any]] = []
            for _ in range(5):
                ev = ws.receive_json()
                msgs.append(ev)
                if ev.get("type") == "transcript.final":
                    break
        types = [m["type"] for m in msgs]
        assert "speech_start" in types
        assert "transcript.partial" in types
        assert msgs[-1]["type"] == "transcript.final"
        assert msgs[-1]["text"] == "打开浏览器"

    # Missing model directory surfaces an explicit audio.error rather than hanging or crashing.
    missing_cfg = replace(
        cfg,
        audio=replace(cfg.audio, local_asr_model_dir=str(tmp_path / "missing_models")),
    )
    app_missing = create_ui_app(
        missing_cfg,
        virtual_runtime=True,
        state_dir=tmp_path / "state_missing",
        ui_token="tok-missing",
    )
    cur2 = app_missing.state.mysky_ui_store.get()
    app_missing.state.mysky_ui_store.update(
        UiSettingsPatch(expected_revision=cur2.revision, voice_channel="local")
    )
    with TestClient(app_missing) as client:
        tk2 = client.post(
            "/api/ws-ticket",
            headers={UI_TOKEN_HEADER: "tok-missing"},
            json={"scope": "audio"},
        ).json()["ticket"]
        with client.websocket_connect(
            "/ws/hud-audio",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk2}"],
        ) as ws:
            err = ws.receive_json()
            assert err["type"] == "audio.error"
            assert err.get("detail")


@pytest.mark.asyncio
async def test_ui_local_asr_prewarm_on_settings_switch_clean_close_and_error_redaction(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created: list[Any] = []

    class _FakeLocalBackend:
        def __init__(self, **_kwargs: Any) -> None:
            self.ready = False
            self.closed = False
            created.append(self)

        async def ensure_ready(self) -> None:
            self.ready = True

        async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
            return "ok" if pcm16 else ""

        async def close(self) -> None:
            self.closed = True

    # Default voice_channel="local" automatically prewarms on lifespan startup and closes cleanly.
    monkeypatch.delenv("MYSKY_VOICE_CHANNEL", raising=False)
    app_default = create_ui_app(
        AppSettings(),
        virtual_runtime=True,
        state_dir=tmp_path / "state_prewarm_default",
        ui_token="tok-prewarm-default",
    )
    with (
        patch("mysky.ui_server.build_local_asr_backend", lambda _cfg: _FakeLocalBackend()),
        TestClient(app_default),
    ):
        for _ in range(50):
            if created and created[0].ready:
                break
            await asyncio.sleep(0.01)
        assert len(created) == 1
        assert created[0].ready is True
    assert created[0].closed is True
    assert app_default.state.mysky_ui_hub._local_asr is None

    # Starting in off mode skips startup prewarm, then switching to local triggers prewarm.
    created.clear()
    monkeypatch.setenv("MYSKY_VOICE_CHANNEL", "off")
    app = create_ui_app(
        AppSettings(),
        virtual_runtime=True,
        state_dir=tmp_path / "state_prewarm",
        ui_token="tok-prewarm",
    )
    with (
        patch("mysky.ui_server.build_local_asr_backend", lambda _cfg: _FakeLocalBackend()),
        TestClient(app) as client,
    ):
        assert created == []
        rev = app.state.mysky_ui_store.get().revision
        resp = client.put(
            "/api/settings",
            headers=_auth_headers(app),
            json={"expected_revision": rev, "voice_channel": "local"},
        )
        assert resp.status_code == 200
        assert resp.json()["voice_channel"] == "local"
        # Wait briefly for background prewarm task to finish on the portal loop.
        for _ in range(50):
            if created and created[0].ready:
                break
            await asyncio.sleep(0.01)
        assert len(created) == 1
        assert created[0].ready is True
    # Lifespan exit closes hub and tears down cached local ASR backend cleanly.
    assert created[0].closed is True
    assert app.state.mysky_ui_hub._local_asr is None

    # In-flight prewarm cancelled during hub.close() must still close backend without leaking.
    started = asyncio.Event()
    never_set = asyncio.Event()
    inflight_backends: list[Any] = []

    class _SlowLocalBackend:
        def __init__(self, **_kwargs: Any) -> None:
            self.closed = False
            inflight_backends.append(self)

        async def ensure_ready(self) -> None:
            started.set()
            await never_set.wait()

        async def close(self) -> None:
            self.closed = True

    app2 = create_ui_app(
        AppSettings(),
        virtual_runtime=True,
        state_dir=tmp_path / "state_close",
        ui_token="tok-close",
    )
    hub2 = app2.state.mysky_ui_hub
    with patch("mysky.ui_server.build_local_asr_backend", lambda _cfg: _SlowLocalBackend()):
        hub2.prewarm_local_asr_background()
        await asyncio.wait_for(started.wait(), timeout=1.0)
        await hub2.close()
    assert len(inflight_backends) == 1
    assert inflight_backends[0].closed is True
    assert hub2._local_asr is None
    assert hub2._prewarm_task is None
    with pytest.raises(RuntimeError, match="UI hub is closed"):
        await hub2.get_local_asr()

    # Unexpected internal exceptions over /ws/hud-audio redact host paths.
    app3 = create_ui_app(
        AppSettings(),
        virtual_runtime=True,
        state_dir=tmp_path / "state_redact",
        ui_token="tok-redact",
    )
    cur3 = app3.state.mysky_ui_store.get()
    app3.state.mysky_ui_store.update(
        UiSettingsPatch(expected_revision=cur3.revision, voice_channel="local")
    )

    async def _fail_with_path(*_args: Any, **_kwargs: Any) -> Any:
        raise OSError("cannot read /secret/private/dir/model.int8.onnx")

    with (
        patch.object(app3.state.mysky_ui_hub, "acquire_local_asr", side_effect=_fail_with_path),
        TestClient(app3) as client,
    ):
        tk = client.post(
            "/api/ws-ticket",
            headers={UI_TOKEN_HEADER: "tok-redact"},
            json={"scope": "audio"},
        ).json()["ticket"]
        with client.websocket_connect(
            "/ws/hud-audio",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk}"],
        ) as ws:
            err = ws.receive_json()
            assert err["type"] == "audio.error"
            assert "/secret/private/dir" not in err["detail"]
            assert "本机语音识别未就绪" in err["detail"]


def test_doctor_checks_local_asr_status_and_conditional_warning(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: pathlib.Path,
) -> None:
    import mysky.runtime.desktop as desktop_mod

    seen_dirs: list[str] = []
    custom_model_dir = str(tmp_path / "custom-sensevoice")

    def _probe_unready(model_dir: str = "", **_kw: object) -> tuple[bool, str]:
        seen_dirs.append(model_dir)
        return False, "未找到本机 SenseVoice 模型文件"

    monkeypatch.setattr(desktop_mod.platform, "system", lambda: "Linux")
    monkeypatch.setattr(desktop_mod, "_has_module", lambda _name: True)
    monkeypatch.setattr(desktop_mod.shutil, "which", lambda _name: "/usr/bin/tool")
    monkeypatch.setenv("DISPLAY", ":0")
    monkeypatch.setenv("MYSKY_LOCAL_ASR_MODEL_DIR", custom_model_dir)
    monkeypatch.delenv("MYSKY_VOICE_CHANNEL", raising=False)
    monkeypatch.setattr(desktop_mod, "probe_local_asr_status", _probe_unready)

    # Default (unset MYSKY_VOICE_CHANNEL) now resolves to "local" and warns when unready.
    rep_default = desktop_mod.doctor_checks()
    assert rep_default["local_asr_ready"] is False
    assert rep_default["local_asr_detail"] == "未找到本机 SenseVoice 模型文件"
    assert seen_dirs == [custom_model_dir]
    assert any("local ASR not ready" in w for w in rep_default["warnings"])

    # Explicit off mode suppresses local ASR readiness warnings; legacy gateway coerces to local.
    monkeypatch.setenv("MYSKY_VOICE_CHANNEL", "off")
    rep_off = desktop_mod.doctor_checks()
    assert rep_off["local_asr_ready"] is False
    assert not any("local ASR" in w for w in rep_off["warnings"])

    monkeypatch.setenv("MYSKY_VOICE_CHANNEL", "gateway")
    rep_legacy_gw = desktop_mod.doctor_checks()
    assert rep_legacy_gw["local_asr_ready"] is False
    assert any("local ASR not ready" in w for w in rep_legacy_gw["warnings"])

    monkeypatch.setenv("MYSKY_VOICE_CHANNEL", "local")
    rep_local_unready = desktop_mod.doctor_checks()
    assert rep_local_unready["local_asr_ready"] is False
    assert any("local ASR not ready" in w for w in rep_local_unready["warnings"])

    def _probe_ready(_dir: str = "", **_kw: object) -> tuple[bool, str]:
        return True, "files_present_unverified"

    monkeypatch.setattr(desktop_mod, "probe_local_asr_status", _probe_ready)
    monkeypatch.setenv("MYSKY_AUDIO_SAMPLE_RATE", "invalid-int")
    rep_local_ready = desktop_mod.doctor_checks()
    assert rep_local_ready["local_asr_ready"] is True
    assert rep_local_ready["local_asr_files_present"] is True
    assert rep_local_ready["local_asr_verified"] is False
    assert rep_local_ready["local_asr_detail"] == "files_present_unverified"
    assert not any("local ASR" in w for w in rep_local_ready["warnings"])

    # mlx_audio_installed=False overrides local_asr_ready for default Qwen3-ASR on Apple Silicon.
    import mysky.audio.asr as asr_mod

    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(desktop_mod, "is_apple_silicon", lambda: True)
    monkeypatch.setattr(desktop_mod, "_has_module", lambda name: name != "mlx_audio")
    rep_qwen_inconsistent = desktop_mod.doctor_checks()
    assert rep_qwen_inconsistent["mlx_audio_installed"] is False
    assert rep_qwen_inconsistent["local_asr_ready"] is False
    assert "mlx-audio" in rep_qwen_inconsistent["local_asr_detail"]
    assert any("local ASR not ready" in w for w in rep_qwen_inconsistent["warnings"])

    # On non-Apple-Silicon, sherpa_onnx_installed=False overrides local_asr_ready for 0.6B ONNX.
    monkeypatch.setattr(asr_mod, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(desktop_mod, "is_apple_silicon", lambda: False)
    monkeypatch.setattr(desktop_mod, "_has_module", lambda name: name != "sherpa_onnx")
    monkeypatch.setattr(asr_mod, "resolve_qwen3_asr_engine", lambda *_a, **_kw: "sherpa_onnx")
    monkeypatch.setattr(desktop_mod, "resolve_qwen3_asr_engine", lambda *_a, **_kw: "sherpa_onnx")
    rep_qwen_onnx_inconsistent = desktop_mod.doctor_checks()
    assert rep_qwen_onnx_inconsistent["sherpa_onnx_installed"] is False
    assert rep_qwen_onnx_inconsistent["local_asr_ready"] is False
    assert "sherpa-onnx" in rep_qwen_onnx_inconsistent["local_asr_detail"]
    assert any("local ASR not ready" in w for w in rep_qwen_onnx_inconsistent["warnings"])

    # Legacy MYSKY_LOCAL_ASR_MODEL=firered_asr2 smoothly coerces to active qwen3_asr_06b.
    monkeypatch.setenv("MYSKY_LOCAL_ASR_MODEL", "firered_asr2")
    monkeypatch.setattr(desktop_mod, "_has_module", lambda name: name != "sherpa_onnx")
    rep_inconsistent = desktop_mod.doctor_checks()
    assert rep_inconsistent["local_asr_model"] == "qwen3_asr_06b"
    assert rep_inconsistent["sherpa_onnx_installed"] is False
    assert rep_inconsistent["local_asr_ready"] is False
    assert rep_inconsistent["local_asr_files_present"] is False
    assert rep_inconsistent["local_asr_verified"] is False
    assert "sherpa-onnx" in rep_inconsistent["local_asr_detail"]
    assert any("local ASR not ready" in w for w in rep_inconsistent["warnings"])


def test_ui_local_asr_e2e_barge_in_partial_flush_and_reset_drops_queued_final(
    tmp_path: pathlib.Path,
) -> None:
    import socket
    import threading

    from mysky.audio import ASRBackend

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]

    cfg = replace(
        AppSettings(),
        gateway_url=f"ws://127.0.0.1:{closed_port}/ws/session",
        audio=replace(AppSettings().audio, partial_interval_ms=250),
    )

    # Part 1: active=True barge-in, streaming partial, and graceful mic-off flush.
    app1 = create_ui_app(
        cfg,
        virtual_runtime=True,
        state_dir=tmp_path / "state_barge_in",
        ui_token="tok-e2e-1",
        local_asr=MockASRBackend(["打开", "打开设置"]),
    )
    cur1 = app1.state.mysky_ui_store.get()
    app1.state.mysky_ui_store.update(
        UiSettingsPatch(expected_revision=cur1.revision, voice_channel="local")
    )
    pcm_500ms = (np.sin(2 * np.pi * 440 * np.arange(8000) / 16000) * 6500).astype("<i2").tobytes()
    with TestClient(app1) as client:
        tk = client.post(
            "/api/ws-ticket",
            headers={UI_TOKEN_HEADER: "tok-e2e-1"},
            json={"scope": "audio"},
        ).json()["ticket"]
        with client.websocket_connect(
            "/ws/hud-audio",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk}"],
        ) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "audio.ready"
            assert ready["asr_mode"] == "local"
            ws.send_json({"type": "state", "active": True, "partial_interval_ms": 250})
            ws.send_bytes(pcm_500ms)
            ws.send_json({"type": "flush"})
            msgs: list[dict[str, Any]] = []
            for _ in range(8):
                ev = ws.receive_json()
                msgs.append(ev)
                if ev.get("type") == "transcript.final":
                    break
        types = [m["type"] for m in msgs]
        assert "barge_in" in types
        assert "transcript.partial" in types
        assert msgs[-1]["type"] == "transcript.final"
        assert msgs[-1]["reason"] == "flush"
        assert msgs[-1]["text"] == "打开设置"

    # Part 2: reset drops both in-flight and queued pre-reset finals while delivering post-reset.
    first_started = threading.Event()
    release_first = threading.Event()
    asr_calls: list[int] = []

    class _BlockingLocalASR(ASRBackend):
        async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
            idx = len(asr_calls)
            asr_calls.append(len(pcm16))
            if idx == 0:
                first_started.set()
                while not release_first.is_set():
                    await asyncio.sleep(0.005)
                return "stale-inflight"
            return "post-reset-final"

    app2 = create_ui_app(
        cfg,
        virtual_runtime=True,
        state_dir=tmp_path / "state_reset",
        ui_token="tok-e2e-2",
        local_asr=_BlockingLocalASR(),
    )
    cur2 = app2.state.mysky_ui_store.get()
    app2.state.mysky_ui_store.update(
        UiSettingsPatch(expected_revision=cur2.revision, voice_channel="local")
    )
    pcm_300ms = (np.sin(2 * np.pi * 440 * np.arange(4800) / 16000) * 6500).astype("<i2").tobytes()
    with TestClient(app2) as client:
        tk2 = client.post(
            "/api/ws-ticket",
            headers={UI_TOKEN_HEADER: "tok-e2e-2"},
            json={"scope": "audio"},
        ).json()["ticket"]
        with client.websocket_connect(
            "/ws/hud-audio",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk2}"],
        ) as ws:
            assert ws.receive_json()["type"] == "audio.ready"
            ws.send_json({"type": "state", "active": False, "partial_interval_ms": 0})
            # Utterance 1 blocks in-flight inside ASR.
            ws.send_bytes(pcm_300ms)
            ws.send_json({"type": "flush"})
            assert first_started.wait(timeout=2.0)
            # Utterance 2 is queued behind Utterance 1, then reset invalidates both.
            ws.send_bytes(pcm_300ms)
            ws.send_json({"type": "flush"})
            ws.send_json({"type": "reset", "speech_dropped": False})
            # Send clean silence + Utterance 3; receiving speech_start(3) proves reset ran first.
            ws.send_bytes(bytes(4 * 1024) + pcm_300ms)
            received: list[dict[str, Any]] = []
            while True:
                ev = ws.receive_json()
                received.append(ev)
                if ev.get("type") == "speech_start" and ev.get("utterance_id") == 3:
                    break
            release_first.set()
            ws.send_json({"type": "flush"})
            while True:
                ev = ws.receive_json()
                received.append(ev)
                if ev.get("type") == "transcript.final":
                    break
        finals = [m for m in received if m.get("type") == "transcript.final"]
        assert len(finals) == 1
        assert finals[0]["utterance_id"] == 3
        assert finals[0]["text"] == "post-reset-final"
        assert finals[0]["audio_incomplete"] is False
        # Utterance 2 was drained from _final_queue before ever calling ASR.
        assert len(asr_calls) == 2


def test_audio_ws_flush_ack_in_local_mode(tmp_path: pathlib.Path) -> None:
    import socket

    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        closed_port = sock.getsockname()[1]

    cfg = replace(
        AppSettings(),
        gateway_url=f"ws://127.0.0.1:{closed_port}/ws/session",
        audio=replace(AppSettings().audio, partial_interval_ms=0),
    )
    app_local = create_ui_app(
        cfg,
        virtual_runtime=True,
        state_dir=tmp_path / "state_flush_ack",
        ui_token="tok-flush-ack",
        local_asr=MockASRBackend(["第一句", "第二句", "第三句"]),
    )
    cur = app_local.state.mysky_ui_store.get()
    app_local.state.mysky_ui_store.update(
        UiSettingsPatch(expected_revision=cur.revision, voice_channel="local")
    )
    pcm_300ms = (np.sin(2 * np.pi * 440 * np.arange(4800) / 16000) * 6500).astype("<i2").tobytes()
    silence_release = bytes((cfg.audio.silence_release_frames + 4) * 1024)

    with TestClient(app_local) as client:
        tk = client.post(
            "/api/ws-ticket",
            headers={UI_TOKEN_HEADER: "tok-flush-ack"},
            json={"scope": "audio"},
        ).json()["ticket"]
        with client.websocket_connect(
            "/ws/hud-audio",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk}"],
        ) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "audio.ready"
            assert ready["flush_ack"] is True

            # 1. Silent flush with ack=true replies immediately with audio.flushed.
            ws.send_json({"type": "flush", "ack": True})
            assert ws.receive_json() == {"type": "audio.flushed"}

            # 2. Multi-utterance followed by flush(ack=True) emits finals then audio.flushed last.
            ws.send_bytes(pcm_300ms + silence_release + pcm_300ms)
            ws.send_json({"type": "flush", "ack": True})
            ev_list: list[dict[str, Any]] = []
            while True:
                ev = ws.receive_json()
                ev_list.append(ev)
                if ev.get("type") == "audio.flushed":
                    break
            finals = [m for m in ev_list if m.get("type") == "transcript.final"]
            assert [m["text"] for m in finals] == ["第一句", "第二句"]
            assert ev_list[-1] == {"type": "audio.flushed"}

            # 3. Plain flush without ack=true does NOT emit audio.flushed.
            ws.send_bytes(pcm_300ms)
            ws.send_json({"type": "flush"})
            assert ws.receive_json()["type"] == "speech_start"
            fin3 = ws.receive_json()
            assert fin3["type"] == "transcript.final"
            assert fin3["text"] == "第三句"
            ws.send_json({"type": "flush", "ack": True})
            assert ws.receive_json() == {"type": "audio.flushed"}


@pytest.mark.asyncio
async def test_ui_barge_in_hold_prevents_controller_auto_resume_and_isolates_run_id(
    tmp_path: pathlib.Path,
) -> None:
    import websockets

    from mysky.audio import ASRBackend
    from mysky.client.controller import MySkyController
    from mysky.ui_server import (
        _handle_hud_ws_message,
        _run_local_asr_loop,
        _UiAppContext,
        _WsTicketStore,
    )

    turn_reached = asyncio.Event()
    barge_in_acked = asyncio.Event()
    resumes_seen: list[dict[str, Any]] = []
    steers_seen: list[dict[str, Any]] = []

    async def _hold_gw(ws: Any) -> None:
        await ws.send(
            json.dumps(
                {
                    "type": "welcome",
                    "session_id": "hold-test-sess",
                    "duplex_streaming": True,
                    "live_steering": True,
                }
            )
        )
        seq = 0
        steered = False
        async for raw in ws:
            msg = json.loads(raw)
            mtype = msg["type"]
            if mtype == "goal.set":
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.ack",
                            "session_id": "hold-test-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.barge_in":
                barge_in_acked.set()
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.barge_in.ack",
                            "session_id": "hold-test-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.resume":
                resumes_seen.append(msg)
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.resumed",
                            "session_id": "hold-test-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "goal.steer":
                steers_seen.append(msg)
                steered = True
                await ws.send(
                    json.dumps(
                        {
                            "type": "goal.steered",
                            "session_id": "hold-test-sess",
                            "revision": msg["revision"],
                        }
                    )
                )
            elif mtype == "frame.push":
                seq = msg["frame_seq"]
                await ws.send(json.dumps({"type": "frame.ack", "frame_seq": seq}))
            elif mtype == "turn.request":
                if not steered:
                    turn_reached.set()
                    act: dict[str, Any] = {"action": "wait", "duration_ms": 4000}
                else:
                    act = {"action": "done", "reason": "explicit_steer_ok"}
                await ws.send(
                    json.dumps(
                        {
                            "type": "action.proposal",
                            "session_id": "hold-test-sess",
                            "revision": msg["revision"],
                            "frame_seq": seq,
                            "action_id": f"act-{seq}",
                            "action": act,
                        }
                    )
                )

    class _DummyHudWs:
        async def send_json(self, _payload: dict[str, Any]) -> None:
            return None

    class _FailingLocalASR(ASRBackend):
        async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
            raise RuntimeError("synthetic local asr crash")

    class _FakeAudioWs:
        def __init__(self, incoming: list[dict[str, Any]]) -> None:
            self._incoming = list(incoming)
            self.sent: list[dict[str, Any]] = []
            self.error_sent = asyncio.Event()

        async def receive(self) -> dict[str, Any]:
            if self._incoming:
                return self._incoming.pop(0)
            await self.error_sent.wait()
            return {"type": "websocket.disconnect"}

        async def send_json(self, payload: dict[str, Any]) -> None:
            self.sent.append(payload)
            if payload.get("type") == "transcript.error":
                self.error_sent.set()

    async with websockets.serve(_hold_gw, "127.0.0.1", 0) as srv:
        port = srv.sockets[0].getsockname()[1]
        rt = VirtualDesktopRuntime()
        cfg = replace(
            AppSettings(),
            gateway_url=f"ws://127.0.0.1:{port}/ws/session",
            audio=replace(AppSettings().audio, partial_interval_ms=0),
        )
        app = create_ui_app(
            cfg,
            virtual_runtime=True,
            runtime_factory=lambda: rt,
            state_dir=tmp_path / "state_barge_hold",
            ui_token="tok-hold",
            local_asr=_FailingLocalASR(),
        )
        hub = app.state.mysky_ui_hub
        ctx = _UiAppContext(
            store=app.state.mysky_ui_store,
            hub=hub,
            tickets=_WsTicketStore(),
            ui_token="tok-hold",
            instance_id="inst-hold",
            virtual_runtime=True,
            dist_dir=tmp_path / "dist",
        )
        with patch.object(MySkyController, "_BARGE_IN_AUTO_RESUME_S", 0.15):
            # 1. Explicit task.barge_in_hold prevents auto-resume past timeout; stale run_id ignored.
            assert await hub.start_goal("test hold") is True
            await asyncio.wait_for(turn_reached.wait(), timeout=2.0)
            assert await hub.barge_in() is True
            await asyncio.wait_for(barge_in_acked.wait(), timeout=2.0)

            assert await hub.hold_barge_in(run_id=hub._run_id + 99, reason="error") is False
            assert not await hub.hold_barge_in(run_id=None, reason="error", require_run_id=True)
            ctrl = hub._controller
            assert ctrl is not None
            assert ctrl._active_token is not None
            assert ctrl._active_token.is_barge_in_held() is False

            # Malformed / unscoped external WS hold messages MUST be rejected.
            for bad_msg in (
                {"type": "task.barge_in_hold", "reason": "speech"},
                {"type": "task.barge_in_hold", "run_id": None, "reason": "speech"},
                {"type": "task.barge_in_hold", "run_id": False, "reason": "speech"},
                {"type": "task.barge_in_hold", "run_id": "0", "reason": "speech"},
                {"type": "task.barge_in_hold", "run_id": str(hub._run_id), "reason": "speech"},
            ):
                await _handle_hud_ws_message(
                    _DummyHudWs(),  # type: ignore[arg-type]
                    ctx,
                    bad_msg,
                )
            assert ctrl._active_token.is_barge_in_held() is False

            # Exact integer run_id with reason="speech" holds pause past timeout until steer.
            await _handle_hud_ws_message(
                _DummyHudWs(),  # type: ignore[arg-type]
                ctx,
                {"type": "task.barge_in_hold", "run_id": hub._run_id, "reason": "speech"},
            )
            assert ctrl._active_token.is_barge_in_held() is True

            await asyncio.sleep(0.4)
            assert hub._state == "running"
            assert hub._barge_in is True
            assert resumes_seen == []
            assert rt.buttons[0].clicked_count == 0

            run_task = hub._task
            assert run_task is not None
            assert await hub.steer_goal("继续并完成") is True
            await asyncio.wait_for(run_task, timeout=3.0)
            assert resumes_seen == []
            assert len(steers_seen) == 1

            # 1b. Without valid integer run_id hold, controller STILL auto-resumes after timeout.
            turn_reached.clear()
            barge_in_acked.clear()
            assert await hub.start_goal("test auto resume on invalid hold") is True
            await asyncio.wait_for(turn_reached.wait(), timeout=2.0)
            assert await hub.barge_in() is True
            await asyncio.wait_for(barge_in_acked.wait(), timeout=2.0)
            await _handle_hud_ws_message(
                _DummyHudWs(),  # type: ignore[arg-type]
                ctx,
                {"type": "task.barge_in_hold", "run_id": "1", "reason": "speech"},
            )
            for _ in range(40):
                if resumes_seen:
                    break
                await asyncio.sleep(0.02)
            assert len(resumes_seen) == 1
            resumes_seen.clear()
            await hub.stop_goal("test_auto_resume_done")

            # 2. Local transcript.error automatically holds barge-in pause even without HUD WS msg.
            turn_reached.clear()
            barge_in_acked.clear()
            assert await hub.start_goal("test local transcript error hold") is True
            await asyncio.wait_for(turn_reached.wait(), timeout=2.0)
            assert await hub.barge_in() is True
            await asyncio.wait_for(barge_in_acked.wait(), timeout=2.0)

            pcm_300ms = (
                (np.sin(2 * np.pi * 440 * np.arange(4800) / 16000) * 6500).astype("<i2").tobytes()
            )
            state_pkt = json.dumps({"type": "state", "active": True})
            fake_audio_ws = _FakeAudioWs(
                [
                    {"type": "websocket.receive", "text": state_pkt},
                    {"type": "websocket.receive", "bytes": pcm_300ms},
                    {"type": "websocket.receive", "text": json.dumps({"type": "flush"})},
                ]
            )
            await _run_local_asr_loop(
                fake_audio_ws,  # type: ignore[arg-type]
                asyncio.Lock(),
                ctx,
            )
            assert any(m.get("type") == "transcript.error" for m in fake_audio_ws.sent)
            await asyncio.sleep(0.4)
            assert hub._state == "running"
            assert hub._barge_in is True
            assert resumes_seen == []
            assert rt.buttons[0].clicked_count == 0
            await hub.stop_goal("test_done")
            await hub.close()


@pytest.mark.asyncio
async def test_ui_defaults_local_voice_ax_tree_off_and_live_hot_switches(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mysky.client.controller import MySkyController
    from mysky.config import AxTreeSettings
    from mysky.providers.base import PlannerResult, TurnContext, VisionPlanner

    monkeypatch.delenv("MYSKY_VOICE_CHANNEL", raising=False)
    monkeypatch.delenv("MYSKY_AX_TREE_ENABLED", raising=False)
    monkeypatch.delenv("MYSKY_GATEWAY_ACCEPT_AX_TREE", raising=False)

    # 1. Defaults: voice_channel="local", use_ax_tree=False on UiSettings & AppSettings;
    #    gateway accepts optional client AX trees by default so Settings hot-switch works.
    default_ax = AxTreeSettings()
    assert default_ax.enabled is False
    assert default_ax.gateway_accept is True
    default_ui = UiSettings()
    assert default_ui.voice_channel == "local"
    assert default_ui.use_ax_tree is False

    app_cfg_default = AppSettings.from_env()
    assert app_cfg_default.ax_tree.enabled is False
    assert app_cfg_default.ax_tree.gateway_accept is True
    from_app = UiSettings.from_app_settings(app_cfg_default)
    assert from_app.voice_channel == "local"
    assert from_app.use_ax_tree is False
    assert from_app.to_app_settings(app_cfg_default).ax_tree.enabled is False

    # Env overrides still take effect cleanly (and legacy "gateway" coerces to "local").
    monkeypatch.setenv("MYSKY_VOICE_CHANNEL", "off")
    monkeypatch.setenv("MYSKY_AX_TREE_ENABLED", "1")
    monkeypatch.setenv("MYSKY_GATEWAY_ACCEPT_AX_TREE", "0")
    app_cfg_override = AppSettings.from_env()
    assert app_cfg_override.ax_tree.gateway_accept is False
    from_env_override = UiSettings.from_app_settings(app_cfg_override)
    assert from_env_override.voice_channel == "off"
    assert from_env_override.use_ax_tree is True
    assert from_env_override.to_app_settings(app_cfg_default).ax_tree.enabled is True
    monkeypatch.setenv("MYSKY_VOICE_CHANNEL", "gateway")
    assert UiSettings.from_app_settings(app_cfg_override).voice_channel == "local"
    monkeypatch.delenv("MYSKY_VOICE_CHANNEL", raising=False)
    monkeypatch.delenv("MYSKY_AX_TREE_ENABLED", raising=False)
    monkeypatch.delenv("MYSKY_GATEWAY_ACCEPT_AX_TREE", raising=False)

    # 2. Settings API persists & hot-switches use_ax_tree on an active controller mid-run
    #    and switches voice_channel ("local" <-> "off") with zero restart.
    seen_ax: list[str] = []
    step1_done = asyncio.Event()
    step2_allow = asyncio.Event()
    step2_done = asyncio.Event()
    step3_allow = asyncio.Event()

    class _HotTogglePlanner(VisionPlanner):
        model_name = "hot-toggle-ax"

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            seen_ax.append(ctx.frame.ax_tree)
            if ctx.step == 1:
                step1_done.set()
                await asyncio.wait_for(step2_allow.wait(), timeout=3.0)
                return PlannerResult(
                    action=DesktopAction(
                        kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                    ),
                    latency_ms=1.0,
                    model=self.model_name,
                )
            if ctx.step == 2:
                step2_done.set()
                await asyncio.wait_for(step3_allow.wait(), timeout=3.0)
                return PlannerResult(
                    action=DesktopAction(
                        kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                    ),
                    latency_ms=1.0,
                    model=self.model_name,
                )
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.DONE, reason="hot_switch_verified"),
                latency_ms=1.0,
                model=self.model_name,
            )

    # Default gateway (`AxTreeSettings()` with `enabled=False`, `gateway_accept=True`) accepts
    # client opt-in AX trees immediately when toggled on in Settings, with zero server config.
    gw_cfg = replace(
        AppSettings(),
        safety=replace(AppSettings().safety, mode="autonomous", max_steps=6),
    )
    gw_app = create_gateway_app(gw_cfg, planner=_HotTogglePlanner())
    gw_server = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_server.serve())
    while not gw_server.started:
        await asyncio.sleep(0.01)
    gw_port = gw_server.servers[0].sockets[0].getsockname()[1]

    try:
        state_dir = tmp_path / "hot_switch_state"
        ui_cfg = replace(
            AppSettings(),
            gateway=replace(AppSettings().gateway, max_fps=15.0),
            gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
            safety=replace(AppSettings().safety, mode="autonomous", max_steps=6),
        )
        ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            state_dir=state_dir,
            ui_token="tok-hot",
            local_asr=MockASRBackend(["ok"]),
        )
        hub = ui_app.state.mysky_ui_hub
        store = ui_app.state.mysky_ui_store
        assert store.get().voice_channel == "local"
        assert store.get().use_ax_tree is False

        # Live controller mid-run toggle: Step 1 (OFF) -> Step 2 (ON) -> Step 3 (OFF).
        assert await hub.start_goal("Verify AX hot switch") is True
        await asyncio.wait_for(step1_done.wait(), timeout=3.0)
        active_ctrl = hub._controller
        assert isinstance(active_ctrl, MySkyController)
        assert active_ctrl.ax_tree_enabled is False

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=ui_app),
            base_url="http://127.0.0.1:8000",
            headers={UI_TOKEN_HEADER: "tok-hot"},
            trust_env=False,
        ) as client:
            r1 = await client.put(
                "/api/settings",
                json={"expected_revision": store.get().revision, "use_ax_tree": True},
            )
            assert r1.status_code == 200
            assert r1.json()["use_ax_tree"] is True
            assert active_ctrl.ax_tree_enabled is True
            step2_allow.set()

            await asyncio.wait_for(step2_done.wait(), timeout=3.0)
            r2 = await client.put(
                "/api/settings",
                json={"expected_revision": store.get().revision, "use_ax_tree": False},
            )
            assert r2.status_code == 200
            assert r2.json()["use_ax_tree"] is False
            assert active_ctrl.ax_tree_enabled is False
            step3_allow.set()

            run_task = hub._task
            assert run_task is not None
            await asyncio.wait_for(run_task, timeout=3.0)

            assert len(seen_ax) == 3
            assert seen_ax[0] == ""
            assert '[e1] button "CONFIRM (1)" @(500,500)' in seen_ax[1]
            assert seen_ax[2] == ""

            # Persistence check for use_ax_tree=True across reload.
            r_persist = await client.put(
                "/api/settings",
                json={"expected_revision": store.get().revision, "use_ax_tree": True},
            )
            assert r_persist.status_code == 200
            reloaded = UiSettingsStore(state_dir, UiSettings.from_app_settings(ui_cfg)).get()
            assert reloaded.use_ax_tree is True

            # Hot-switch voice_channel across supported values; removed "gateway" returns 422.
            bad_ch = await client.put(
                "/api/settings",
                json={"expected_revision": store.get().revision, "voice_channel": "gateway"},
            )
            assert bad_ch.status_code == 422
            for ch in ("off", "local"):
                rch = await client.put(
                    "/api/settings",
                    json={"expected_revision": store.get().revision, "voice_channel": ch},
                )
                assert rch.status_code == 200
                assert rch.json()["voice_channel"] == ch
                assert store.get().voice_channel == ch
        await hub.close()
    finally:
        gw_server.should_exit = True
        await gw_task


def test_ui_settings_legacy_gateway_voice_channel_migration(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Persisted ui_settings.json with legacy voice_channel='gateway' migrates to 'local'."""
    state_dir = tmp_path / "legacy_gateway_voice"
    state_dir.mkdir(parents=True, exist_ok=True)
    (state_dir / "ui_settings.json").write_text(
        json.dumps(
            {
                "gateway_url": "ws://127.0.0.1:8000/ws/session",
                "voice_channel": "gateway",
                "work_mode": "step",
                "revision": 4,
            }
        ),
        encoding="utf-8",
    )

    # Coerces persisted "gateway" -> "local" even when env defaults to "off".
    monkeypatch.setenv("MYSKY_VOICE_CHANNEL", "off")
    store = UiSettingsStore(state_dir, UiSettings.from_app_settings(AppSettings()))
    loaded = store.get()
    assert loaded.voice_channel == "local"
    assert loaded.work_mode == "step"
    assert loaded.revision == 4

    # Env MYSKY_VOICE_CHANNEL=gateway also coerces cleanly to "local".
    monkeypatch.setenv("MYSKY_VOICE_CHANNEL", "gateway")
    assert UiSettings.from_app_settings(AppSettings()).voice_channel == "local"

    # API writes reject removed "gateway" voice_channel with 422.
    app = create_ui_app(
        AppSettings(),
        virtual_runtime=True,
        state_dir=state_dir,
        ui_token="tok-legacy-mig",
        local_asr=MockASRBackend(["ok"]),
    )
    with TestClient(app) as client:
        cur = client.get("/api/settings", headers=_auth_headers(app)).json()
        assert cur["voice_channel"] == "local"
        bad = client.put(
            "/api/settings",
            headers=_auth_headers(app),
            json={"expected_revision": cur["revision"], "voice_channel": "gateway"},
        )
        assert bad.status_code == 422


@pytest.mark.asyncio
async def test_ui_hub_reports_executed_steps_on_cancel_and_unexpected_exception(
    tmp_path: pathlib.Path,
) -> None:
    """Issue #29: trace run.end and SessionRecorder JSONL both record executed steps on cancel/error."""
    from mysky.protocol import ExecutionReceipt

    state_dir = tmp_path / "issue29_state"
    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=state_dir)
    hub = app.state.mysky_ui_hub
    store = app.state.mysky_ui_store
    store.update(UiSettingsPatch(expected_revision=store.get().revision, record_session=True))

    # Case A: Run cancelled via stop_goal() after 2 steps.
    two_steps_done = asyncio.Event()
    never_finish = asyncio.Event()

    class _CancelAfterTwoStepsController:
        def __init__(self, _rt: Any, _cfg: Any, **kwargs: Any) -> None:
            self._on_step: Any = kwargs.get("on_step")
            self.has_active_session = False
            self.action_format = "json"
            self.video_stream_fps = 0.0

        def set_ax_tree_enabled(self, _enabled: bool) -> None:
            return None

        def set_window_protection(self, **_kwargs: Any) -> None:
            return None

        def cancel(self) -> None:
            return None

        async def run_goal(self, _goal: str, *, gateway_url: str) -> Any:
            _ = gateway_url
            for step_num in (1, 2):
                self._on_step(
                    step_num,
                    DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                    ExecutionReceipt(action_id=f"a-{step_num}", ok=True, detail="ok"),
                )
            two_steps_done.set()
            await never_finish.wait()

    with patch("mysky.ui_server.MySkyController", _CancelAfterTwoStepsController):
        assert await hub.start_goal("Cancel after 2 steps") is True
        await asyncio.wait_for(two_steps_done.wait(), timeout=2.0)
        cancel_run_id = hub._run_id
        assert await hub.stop_goal("user_cancel") is True

    cancel_traces = [
        ev
        for ev in hub.traces_list()
        if ev.get("kind") == "run.end" and ev.get("run_id") == cancel_run_id
    ]
    assert len(cancel_traces) == 1
    assert cancel_traces[0]["completed"] is False
    assert cancel_traces[0]["steps"] == 2
    assert cancel_traces[0]["reason"] == "cancelled"

    rec_files_a = sorted((state_dir / "sessions").glob(f"run-*-{cancel_run_id}.jsonl"))
    assert len(rec_files_a) == 1
    rec_rows_a = [json.loads(ln) for ln in rec_files_a[0].read_text("utf-8").splitlines()]
    rec_ends_a = [r for r in rec_rows_a if r.get("event") == "run.end"]
    assert len(rec_ends_a) == 1
    assert rec_ends_a[0]["completed"] is False
    assert rec_ends_a[0]["steps"] == 2
    assert rec_ends_a[0]["reason_code"] == "cancelled"

    # Case B: Run directly task-cancelled (without _invalidate_active_sync) after 2 steps.
    two_steps_done.clear()
    with patch("mysky.ui_server.MySkyController", _CancelAfterTwoStepsController):
        assert await hub.start_goal("Direct task cancel after 2 steps") is True
        await asyncio.wait_for(two_steps_done.wait(), timeout=2.0)
        direct_run_id = hub._run_id
        task_b = hub._task
        assert task_b is not None
        task_b.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task_b

    direct_traces = [
        ev
        for ev in hub.traces_list()
        if ev.get("kind") == "run.end" and ev.get("run_id") == direct_run_id
    ]
    assert len(direct_traces) == 1
    assert direct_traces[0]["steps"] == 2
    assert direct_traces[0]["reason"] == "cancelled"

    rec_files_b = sorted((state_dir / "sessions").glob(f"run-*-{direct_run_id}.jsonl"))
    assert len(rec_files_b) == 1
    rec_rows_b = [json.loads(ln) for ln in rec_files_b[0].read_text("utf-8").splitlines()]
    rec_ends_b = [r for r in rec_rows_b if r.get("event") == "run.end"]
    assert len(rec_ends_b) == 1
    assert rec_ends_b[0]["steps"] == 2

    # Case C: Unexpected Exception after 3 executed steps.
    class _CrashAfterThreeStepsController(_CancelAfterTwoStepsController):
        async def run_goal(self, _goal: str, *, gateway_url: str) -> Any:
            _ = gateway_url
            for step_num in (1, 2, 3):
                self._on_step(
                    step_num,
                    DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500)),
                    ExecutionReceipt(action_id=f"c-{step_num}", ok=True, detail="ok"),
                )
            raise RuntimeError("gateway dropped mid-run")

    with patch("mysky.ui_server.MySkyController", _CrashAfterThreeStepsController):
        assert await hub.start_goal("Crash after 3 steps") is True
        crash_run_id = hub._run_id
        task_c = hub._task
        assert task_c is not None
        await asyncio.wait_for(task_c, timeout=2.0)

    crash_traces = [
        ev
        for ev in hub.traces_list()
        if ev.get("kind") == "run.end" and ev.get("run_id") == crash_run_id
    ]
    assert len(crash_traces) == 1
    assert crash_traces[0]["completed"] is False
    assert crash_traces[0]["steps"] == 3
    assert crash_traces[0]["reason"] == "error:RuntimeError"

    rec_files_c = sorted((state_dir / "sessions").glob(f"run-*-{crash_run_id}.jsonl"))
    assert len(rec_files_c) == 1
    rec_rows_c = [json.loads(ln) for ln in rec_files_c[0].read_text("utf-8").splitlines()]
    rec_ends_c = [r for r in rec_rows_c if r.get("event") == "run.end"]
    assert len(rec_ends_c) == 1
    assert rec_ends_c[0]["completed"] is False
    assert rec_ends_c[0]["steps"] == 3
    assert rec_ends_c[0]["reason_code"] == "error:RuntimeError"

    await hub.close()


@pytest.mark.asyncio
async def test_stale_mid_task_utterance_suppressed_after_stop_on_local_path(
    tmp_path: pathlib.Path,
) -> None:
    """P1 C: external stop invalidates mid-task ASR finals while post-stop speech works."""
    from mysky.audio import ASRBackend
    from mysky.ui_server import (
        _run_local_asr_loop,
        _UiAppContext,
        _WsTicketStore,
    )

    pcm_300ms = (np.sin(2 * np.pi * 440 * np.arange(4800) / 16000) * 6500).astype("<i2").tobytes()

    # Local on-device ASR path (_run_local_asr_loop).
    first_started = asyncio.Event()
    release_first = asyncio.Event()
    call_idx = [0]

    class _DelayedLocalASR(ASRBackend):
        async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
            _ = (pcm16, sample_rate)
            call_idx[0] += 1
            if call_idx[0] == 1:
                first_started.set()
                await release_first.wait()
                return "旧任务指令"
            return "新任务指令"

    app_loc = create_ui_app(
        AppSettings(),
        virtual_runtime=True,
        state_dir=tmp_path / "stale_local",
        local_asr=_DelayedLocalASR(),
    )
    hub_loc = app_loc.state.mysky_ui_hub
    hub_loc._run_id = 1
    hub_loc._state = "running"
    ctx_loc = _UiAppContext(
        store=app_loc.state.mysky_ui_store,
        hub=hub_loc,
        tickets=_WsTicketStore(),
        ui_token="tok-stale-loc",
        instance_id="inst-stale-loc",
        virtual_runtime=True,
        dist_dir=tmp_path / "dist",
    )
    in_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
    sent_loc: list[dict[str, Any]] = []
    final_count_ev = asyncio.Event()

    class _QueueWs:
        async def receive(self) -> dict[str, Any]:
            return await in_q.get()

        async def send_json(self, payload: dict[str, Any]) -> None:
            sent_loc.append(payload)
            if payload.get("type") == "transcript.final":
                final_count_ev.set()

    loop_task = asyncio.create_task(
        _run_local_asr_loop(_QueueWs(), asyncio.Lock(), ctx_loc)  # type: ignore[arg-type]
    )
    await in_q.put(
        {"type": "websocket.receive", "text": json.dumps({"type": "state", "active": True})}
    )
    await in_q.put({"type": "websocket.receive", "bytes": pcm_300ms})
    await in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "flush"})})
    await asyncio.wait_for(first_started.wait(), timeout=2.0)

    # External POST /api/stop stops run 1 before delayed ASR finishes.
    assert await hub_loc.stop_goal("emergency_stop") is True
    assert hub_loc.active_run_id() is None
    release_first.set()
    await asyncio.wait_for(final_count_ev.wait(), timeout=2.0)

    # Subsequent utterance spoken AFTER stop succeeds cleanly.
    final_count_ev.clear()
    await in_q.put(
        {"type": "websocket.receive", "text": json.dumps({"type": "state", "active": False})}
    )
    await in_q.put({"type": "websocket.receive", "bytes": pcm_300ms})
    await in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "flush"})})
    await asyncio.wait_for(final_count_ev.wait(), timeout=2.0)
    await in_q.put({"type": "websocket.disconnect"})
    await asyncio.wait_for(loop_task, timeout=2.0)

    finals_loc = [m for m in sent_loc if m.get("type") == "transcript.final"]
    assert len(finals_loc) == 2
    assert finals_loc[0]["origin_run_id"] == 1
    assert finals_loc[0]["stale_after_stop"] is True
    assert finals_loc[0]["suppressed"] is True
    assert finals_loc[0]["text"] == ""
    assert finals_loc[1]["text"] == "新任务指令"
    assert finals_loc[1].get("stale_after_stop") is None


@pytest.mark.asyncio
async def test_ui_hub_same_tick_cancel_emits_unique_run_end_and_records_inflight_dispatch_step(
    tmp_path: pathlib.Path,
) -> None:
    """P2 F + P2 G: same-tick cancels emit unique run.end; in-flight dispatch steps are counted."""
    import threading
    import time

    # Part 1 (P2 F): Same-tick instant stop, immediate replacement, and direct cancel
    # all emit unique run.end in both Trace and JSONL (and Trace-only when record_session=False).
    state_dir = tmp_path / "p2f_state"
    gw_app = create_gateway_app(AppSettings(), planner=ScriptedPlanner([]))
    gw_srv = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_srv.serve())
    while not gw_srv.started:
        await asyncio.sleep(0.01)
    gw_port = gw_srv.servers[0].sockets[0].getsockname()[1]

    try:
        cfg = replace(AppSettings(), gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session")
        app = create_ui_app(cfg, virtual_runtime=True, state_dir=state_dir)
        store = app.state.mysky_ui_store
        hub = app.state.mysky_ui_hub

        # P2 F without session recording (recorder is None): Trace MUST still emit unique run.end.
        assert await hub.start_goal("instant no recorder") is True
        rid_norec = hub._run_id
        assert await hub.stop_goal("instant") is True
        ends_norec = [
            ev
            for ev in hub.traces_list()
            if ev.get("kind") == "run.end" and ev.get("run_id") == rid_norec
        ]
        assert len(ends_norec) == 1
        assert ends_norec[0]["steps"] == 0
        assert ends_norec[0]["reason"] == "cancelled"

        # Enable session recording for instant / immediateNew / early checks.
        store.update(UiSettingsPatch(expected_revision=store.get().revision, record_session=True))

        assert await hub.start_goal("instant with recorder") is True
        rid_inst = hub._run_id
        assert await hub.stop_goal("instant") is True

        assert await hub.start_goal("replaced immediately") is True
        rid_repl = hub._run_id
        assert await hub.start_goal("replacement goal") is True
        rid_new = hub._run_id
        new_task = hub._task
        assert new_task is not None
        await asyncio.wait_for(new_task, timeout=3.0)

        assert await hub.start_goal("early direct cancel") is True
        rid_early = hub._run_id
        early_task = hub._task
        assert early_task is not None
        early_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await early_task
        await asyncio.sleep(0.02)

        for rid in (rid_inst, rid_repl, rid_early):
            t_ends = [
                ev
                for ev in hub.traces_list()
                if ev.get("kind") == "run.end" and ev.get("run_id") == rid
            ]
            assert len(t_ends) == 1, f"missing/duplicate trace run.end for run {rid}: {t_ends}"
            assert t_ends[0]["steps"] == 0
            assert t_ends[0]["reason"] == "cancelled"
            j_files = sorted((state_dir / "sessions").glob(f"run-*-{rid}.jsonl"))
            assert len(j_files) == 1
            j_rows = [json.loads(ln) for ln in j_files[0].read_text("utf-8").splitlines()]
            j_ends = [r for r in j_rows if r.get("event") == "run.end"]
            assert len(j_ends) == 1
            assert j_ends[0]["steps"] == 0

        new_ends = [
            ev
            for ev in hub.traces_list()
            if ev.get("kind") == "run.end" and ev.get("run_id") == rid_new
        ]
        assert len(new_ends) == 1
        assert new_ends[0]["completed"] is True
        await hub.close()
    finally:
        gw_srv.should_exit = True
        await gw_task

    # Part 2 (P2 G): stop_goal() during post-dispatch return window still counts executed click #2.
    dispatched_kinds: list[str] = []
    second_dispatch_entered = threading.Event()

    class _SlowReturnRuntime(VirtualDesktopRuntime):
        def dispatch(self, action: DesktopAction, action_id: str) -> Any:
            receipt = super().dispatch(action, action_id)
            dispatched_kinds.append(action.kind.value)
            if len(dispatched_kinds) == 2:
                second_dispatch_entered.set()
                time.sleep(0.08)
            return receipt

    class _TwoClickPlanner(ScriptedPlanner):
        async def plan(self, ctx: Any) -> Any:
            if ctx.step >= 3:
                await asyncio.sleep(5.0)
            return await super().plan(replace(ctx, step=1))

    rt = _SlowReturnRuntime()
    gw_app2 = create_gateway_app(AppSettings(), planner=_TwoClickPlanner())
    gw_srv2 = uvicorn.Server(uvicorn.Config(gw_app2, host="127.0.0.1", port=0, log_level="error"))
    gw_task2 = asyncio.create_task(gw_srv2.serve())
    while not gw_srv2.started:
        await asyncio.sleep(0.01)
    gw_port2 = gw_srv2.servers[0].sockets[0].getsockname()[1]

    try:
        state_dir2 = tmp_path / "p2g_state"
        cfg2 = replace(AppSettings(), gateway_url=f"ws://127.0.0.1:{gw_port2}/ws/session")
        app2 = create_ui_app(
            cfg2,
            virtual_runtime=True,
            runtime_factory=lambda: rt,
            state_dir=state_dir2,
        )
        store2 = app2.state.mysky_ui_store
        store2.update(UiSettingsPatch(expected_revision=store2.get().revision, record_session=True))
        hub2 = app2.state.mysky_ui_hub

        assert await hub2.start_goal("two clicks then stop during dispatch return") is True
        rid_disp = hub2._run_id
        assert await asyncio.to_thread(second_dispatch_entered.wait, 4.0) is True
        assert await hub2.stop_goal("stop_during_dispatch") is True

        assert len(dispatched_kinds) == 2
        assert sum(b.clicked_count for b in rt.buttons) == 2

        disp_traces = [
            ev
            for ev in hub2.traces_list()
            if ev.get("kind") == "run.end" and ev.get("run_id") == rid_disp
        ]
        assert len(disp_traces) == 1
        assert disp_traces[0]["steps"] == 2
        assert disp_traces[0]["reason"] == "cancelled"

        disp_files = sorted((state_dir2 / "sessions").glob(f"run-*-{rid_disp}.jsonl"))
        assert len(disp_files) == 1
        disp_rows = [json.loads(ln) for ln in disp_files[0].read_text("utf-8").splitlines()]
        disp_steps = [r["step"] for r in disp_rows if r.get("event") == "step"]
        disp_ends = [r for r in disp_rows if r.get("event") == "run.end"]
        assert disp_steps == [1, 2]
        assert len(disp_ends) == 1
        assert disp_ends[0]["steps"] == 2
        assert disp_ends[0]["reason_code"] == "cancelled"
        await hub2.close()
    finally:
        gw_srv2.should_exit = True
        await gw_task2


@pytest.mark.asyncio
async def test_rev3_slow_dispatch_reconciliation(
    tmp_path: pathlib.Path,
) -> None:
    """Rev 3 P2 G: >1s slow dispatch keeps stop_goal() fast and reconciles step #2 in Trace/JSONL."""
    import contextlib
    import threading
    import time

    dispatched_g: list[str] = []
    second_entered = threading.Event()

    class _VerySlowReturnRuntime(VirtualDesktopRuntime):
        def dispatch(self, action: DesktopAction, action_id: str) -> Any:
            receipt = super().dispatch(action, action_id)
            dispatched_g.append(action.kind.value)
            if len(dispatched_g) == 2:
                second_entered.set()
                time.sleep(1.25)
            return receipt

    class _TwoClickSlowPlanner(ScriptedPlanner):
        async def plan(self, ctx: Any) -> Any:
            if ctx.step >= 3:
                await asyncio.sleep(5.0)
            return await super().plan(replace(ctx, step=1))

    rt_g = _VerySlowReturnRuntime()
    gw_app_g = create_gateway_app(AppSettings(), planner=_TwoClickSlowPlanner())
    gw_srv_g = uvicorn.Server(uvicorn.Config(gw_app_g, host="127.0.0.1", port=0, log_level="error"))
    gw_task_g = asyncio.create_task(gw_srv_g.serve())
    while not gw_srv_g.started:
        await asyncio.sleep(0.01)
    gw_port_g = gw_srv_g.servers[0].sockets[0].getsockname()[1]
    try:
        state_dir_g = tmp_path / "rev3_p2g_state"
        cfg_g = replace(AppSettings(), gateway_url=f"ws://127.0.0.1:{gw_port_g}/ws/session")
        app_g = create_ui_app(
            cfg_g,
            virtual_runtime=True,
            runtime_factory=lambda: rt_g,
            state_dir=state_dir_g,
        )
        store_g = app_g.state.mysky_ui_store
        store_g.update(
            UiSettingsPatch(expected_revision=store_g.get().revision, record_session=True)
        )
        hub_g = app_g.state.mysky_ui_hub

        assert await hub_g.start_goal("slow dispatch reconciliation") is True
        rid_g = hub_g._run_id
        assert await asyncio.to_thread(second_entered.wait, 4.0) is True
        t_stop = time.monotonic()
        assert await hub_g.stop_goal("stop_slow_dispatch") is True
        stop_elapsed = time.monotonic() - t_stop
        assert stop_elapsed < 0.75, f"stop_goal blocked too long: {stop_elapsed:.3f}s"
        assert hub_g._state == "idle"
        assert hub_g._task is None

        # Wait for the 1.25s slow dispatch to return and finalize the cancelled run cleanly.
        for draining in list(hub_g._draining_tasks):
            if not draining.done():
                with contextlib.suppress(BaseException):
                    await asyncio.wait_for(asyncio.shield(draining), timeout=3.0)
        assert len(dispatched_g) == 2
        assert sum(b.clicked_count for b in rt_g.buttons) == 2
        g_traces = [
            ev
            for ev in hub_g.traces_list()
            if ev.get("kind") == "run.end" and ev.get("run_id") == rid_g
        ]
        assert len(g_traces) == 1
        assert g_traces[0]["steps"] == 2
        g_files = sorted((state_dir_g / "sessions").glob(f"run-*-{rid_g}.jsonl"))
        assert len(g_files) == 1
        g_rows = [json.loads(ln) for ln in g_files[0].read_text("utf-8").splitlines()]
        assert [r["step"] for r in g_rows if r.get("event") == "step"] == [1, 2]
        g_ends = [r for r in g_rows if r.get("event") == "run.end"]
        assert len(g_ends) == 1
        assert g_ends[0]["steps"] == 2
        await hub_g.close()
    finally:
        gw_srv_g.should_exit = True
        await gw_task_g


@pytest.mark.asyncio
async def test_rev4_triple_replace_shield(
    tmp_path: pathlib.Path,
) -> None:
    """Rev 4: rapid R1 -> R2 -> R3 replacement serializes OS clicks and preserves R1 step #2."""
    import threading
    import time

    dispatch_lock = threading.Lock()
    in_flight = 0
    max_concurrent = 0
    dispatch_count = 0
    r1_second_entered = threading.Event()
    r1_second_finished_at = 0.0
    r3_first_started_at = 0.0

    class _OverlapProbeRuntime(VirtualDesktopRuntime):
        def dispatch(self, action: Any, action_id: str) -> Any:
            nonlocal in_flight, max_concurrent, dispatch_count
            nonlocal r1_second_finished_at, r3_first_started_at
            with dispatch_lock:
                in_flight += 1
                max_concurrent = max(max_concurrent, in_flight)
                dispatch_count += 1
                idx = dispatch_count
                if idx == 3:
                    r3_first_started_at = time.monotonic()
            try:
                receipt = super().dispatch(action, action_id)
                if idx == 2:
                    r1_second_entered.set()
                    time.sleep(1.25)
                    r1_second_finished_at = time.monotonic()
                return receipt
            finally:
                with dispatch_lock:
                    in_flight -= 1

    class _SlowThenDonePlanner(ScriptedPlanner):
        async def plan(self, ctx: Any) -> Any:
            if ctx.goal == "run1 slow" and ctx.step >= 3:
                await asyncio.sleep(5.0)
            return await super().plan(replace(ctx, step=1))

    rt = _OverlapProbeRuntime()
    gw_app = create_gateway_app(AppSettings(), planner=_SlowThenDonePlanner())
    gw_srv = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_srv.serve())
    while not gw_srv.started:
        await asyncio.sleep(0.01)
    gw_port = gw_srv.servers[0].sockets[0].getsockname()[1]
    try:
        state_dir = tmp_path / "rev4_triple_state"
        cfg = replace(AppSettings(), gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session")
        app = create_ui_app(
            cfg,
            virtual_runtime=True,
            runtime_factory=lambda: rt,
            state_dir=state_dir,
        )
        store = app.state.mysky_ui_store
        store.update(UiSettingsPatch(expected_revision=store.get().revision, record_session=True))
        hub = app.state.mysky_ui_hub

        assert await hub.start_goal("run1 slow") is True
        rid1 = hub._run_id
        assert await asyncio.to_thread(r1_second_entered.wait, 4.0) is True
        # Replace R1 with R2, then immediately replace R2 with R3 while R1 is still draining.
        assert await hub.start_goal("run2 cancelled fast") is True
        rid2 = hub._run_id
        assert await hub.start_goal("run3 successor") is True
        rid3 = hub._run_id

        t_end = time.monotonic() + 6.0
        while time.monotonic() < t_end:
            r3_ends = [
                ev
                for ev in hub.traces_list()
                if ev.get("kind") == "run.end" and ev.get("run_id") == rid3
            ]
            if r3_ends and not hub._draining_tasks:
                break
            await asyncio.sleep(0.03)

        assert max_concurrent == 1, f"OS clicks overlapped across runs: {max_concurrent}"
        assert r1_second_finished_at > 0.0
        assert r3_first_started_at >= r1_second_finished_at - 0.005
        r1_traces = [
            ev
            for ev in hub.traces_list()
            if ev.get("kind") == "run.end" and ev.get("run_id") == rid1
        ]
        assert len(r1_traces) == 1 and r1_traces[0]["steps"] == 2
        r1_files = sorted((state_dir / "sessions").glob(f"run-*-{rid1}.jsonl"))
        assert len(r1_files) == 1
        r1_rows = [json.loads(ln) for ln in r1_files[0].read_text("utf-8").splitlines()]
        assert [r["step"] for r in r1_rows if r.get("event") == "step"] == [1, 2]
        assert [r["steps"] for r in r1_rows if r.get("event") == "run.end"] == [2]
        r2_traces = [
            ev
            for ev in hub.traces_list()
            if ev.get("kind") == "run.end" and ev.get("run_id") == rid2
        ]
        assert len(r2_traces) == 1 and r2_traces[0]["steps"] == 0
        await hub.close()
    finally:
        gw_srv.should_exit = True
        await gw_task


def test_rev5_atomic_action_trace_wire_and_privacy_redaction() -> None:
    """Rev 5: Trace events carry raw atomic-action DSL (not JSON) with non-verbose redaction."""
    from mysky.client.controller import _format_proposal_atomic_action
    from mysky.protocol import ActionProposal
    from mysky.ui_server import _sanitize_trace_event

    click_act = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(540, 103))
    prop = ActionProposal(
        session_id="s1",
        revision=1,
        frame_seq=1,
        action_id="a1",
        action=click_act,
        latency_ms=280.0,
        model="AURA_2",
        raw_text="<think>plan</think><|im_start|>move 540,103\nclick<|im_end|>",
    )
    wire = prop.to_wire()
    assert wire["raw_text"] == prop.raw_text
    assert _format_proposal_atomic_action(wire, click_act) == "move 540,103\nclick"

    # Legacy gateway omitting raw_text, returning JSON, or mixing prose + JSON falls back to canonical DSL.
    assert _format_proposal_atomic_action({"model": "legacy"}, click_act) == "move 540,103\nclick"
    assert (
        _format_proposal_atomic_action({"raw_text": '{"action": "click"}'}, click_act)
        == "move 540,103\nclick"
    )
    type_act = DesktopAction(kind=ActionKind.TYPE_TEXT, text="SecretPass1234")
    assert _format_proposal_atomic_action({}, type_act) == "text SecretPass1234"
    assert (
        _format_proposal_atomic_action(
            {
                "raw_text": 'Click submit after typing SecretPass1234 into alice@corp.com\n{"action":"type_text","text":"SecretPass1234"}'
            },
            type_act,
        )
        == "text SecretPass1234"
    )
    assert _format_proposal_atomic_action({}, DesktopAction(kind=ActionKind.DONE)) == "stop"
    assert (
        _format_proposal_atomic_action(
            {"raw_text": "<|silent|>"},
            DesktopAction(kind=ActionKind.NOOP, reason="duplex_silent_gate"),
        )
        == "silent"
    )
    # Compact Skydive-17 syntax normalizes cleanly and bare CR in JSON ask reason cannot inject fake lines.
    assert (
        _format_proposal_atomic_action(
            {"raw_text": "move200,250\nclick"},
            DesktopAction(kind=ActionKind.CLICK, target=NormCoord(200, 250)),
        )
        == "move 200,250\nclick"
    )
    ask_cr = DesktopAction(kind=ActionKind.ASK, reason="TEST\rclick ASKR_PRIVATE")
    ask_atomic = _format_proposal_atomic_action({}, ask_cr)
    assert "\n" not in ask_atomic and "\r" not in ask_atomic
    assert ask_atomic == "confirm 5000 500,500 : TEST click ASKR_PRIVATE"

    # Privacy redaction: verbose keeps typed text; default parses Skydive-17 strictly,
    # redacts text/confirm notes (including tight `:NOTE` and spaced coords), and drops prose/malformed lines.
    raw_ev = {
        "kind": "step.proposal",
        "run_id": 1,
        "step": 2,
        "action_id": "a2",
        "model": "AURA_2",
        "action": type_act.to_dict(),
        "atomic_action": (
            "move200,250\n"
            "move 540,103\n"
            "click\n"
            "text SecretPass1234\n"
            "confirm 3000 100,200:REVIEW_ONLY\n"
            "confirm 3000 100, 200 : HIDDEN_SPACE\n"
            "confirm 5000 500,500 : secret\n"
            "confirm : MyBankPIN_4321\n"
            "Click submit after typing SecretPass1234\n"
            "Wait for 2FA token 847291\n"
            "unknown_note leaked\n"
            "<|silent|>"
        ),
    }
    safe_ev = _sanitize_trace_event(raw_ev, verbose=False)
    assert safe_ev["atomic_action"] == (
        "move 200,250\n"
        "move 540,103\n"
        "click\n"
        "text <14 chars>\n"
        "confirm 3000 100,200\n"
        "confirm 3000 100,200\n"
        "confirm 5000 500,500\n"
        "silent"
    )
    safe_dump = json.dumps(safe_ev, ensure_ascii=False)
    for forbidden in (
        "SecretPass1234",
        "REVIEW_ONLY",
        "HIDDEN_SPACE",
        "secret",
        "MyBankPIN_4321",
        "847291",
        "leaked",
    ):
        assert forbidden not in safe_dump

    ask_safe = _sanitize_trace_event(
        {
            "kind": "step.proposal",
            "run_id": 1,
            "step": 3,
            "action": ask_cr.to_dict(),
            "atomic_action": ask_atomic,
        },
        verbose=False,
    )
    assert ask_safe["atomic_action"] == "confirm 5000 500,500"
    assert "ASKR_PRIVATE" not in json.dumps(ask_safe, ensure_ascii=False)

    # Unicode line separator (\u2028) inside a text payload must stay part of the text line,
    # never splitting out a spurious second command in default non-verbose trace mode.
    uni_safe = _sanitize_trace_event(
        {
            "kind": "step.proposal",
            "run_id": 1,
            "step": 4,
            "action": DesktopAction(
                kind=ActionKind.TYPE_TEXT, text="Queue\u2028wait 314159"
            ).to_dict(),
            "atomic_action": "text Queue\u2028wait 314159",
        },
        verbose=False,
    )
    assert uni_safe["atomic_action"] == "text <17 chars>"
    assert "314159" not in json.dumps(uni_safe, ensure_ascii=False)

    verb_ev = _sanitize_trace_event(raw_ev, verbose=True)
    assert "text SecretPass1234" in verb_ev["atomic_action"]


def test_api_capture_exclusions_auth_validation_and_dead_pid_cleanup(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MYSKY_CAPTURE_EXCLUDE_PID", raising=False)
    app = create_ui_app(state_dir=tmp_path, virtual_runtime=True, ui_token="cap-secret")
    headers = {"X-MySky-UI-Token": "cap-secret"}
    with TestClient(app) as client:
        # 1. Requires UI token.
        unauth = client.post("/api/capture-exclusions", json={"window_ids": [101], "owner_pid": 1})
        assert unauth.status_code == 401

        # 2. Strict schema validation rejects extra fields, booleans, non-positive IDs, and >32 entries.
        for bad_payload in (
            {"window_ids": [True]},
            {"window_ids": [0]},
            {"window_ids": list(range(1, 34))},
            {"owner_pid": True},
            {"owner_pid": 0},
            {"window_ids": [101], "unexpected": 1},
        ):
            bad_resp = client.post("/api/capture-exclusions", headers=headers, json=bad_payload)
            assert bad_resp.status_code == 422

        # 3. Valid registration stores deduplicated sorted window_ids and live owner_pid.
        live_pid = os.getpid()
        ok_resp = client.post(
            "/api/capture-exclusions",
            headers=headers,
            json={"window_ids": [303, 101, 303], "owner_pid": live_pid},
        )
        assert ok_resp.status_code == 200
        assert ok_resp.json() == {"ok": True, "window_ids": [101, 303], "owner_pid": live_pid}
        hub = app.state.mysky_ui_hub
        assert hub.capture_exclusions() == (frozenset({101, 303}), frozenset({live_pid}))

        # 4. Dead owner_pid automatically clears stale exclusions on query.
        def _fake_dead_kill(pid: int, sig: int) -> None:
            if pid == live_pid and sig == 0:
                raise ProcessLookupError
            raise AssertionError(f"unexpected kill({pid}, {sig})")

        monkeypatch.setattr("mysky.ui_server.os.kill", _fake_dead_kill)
        assert hub.capture_exclusions() == (frozenset(), frozenset())

        # 5. Explicit clear resets both fields cleanly.
        monkeypatch.undo()
        client.post(
            "/api/capture-exclusions",
            headers=headers,
            json={"window_ids": [202], "owner_pid": live_pid},
        )
        clear_resp = client.post(
            "/api/capture-exclusions",
            headers=headers,
            json={"window_ids": [], "owner_pid": None},
        )
        assert clear_resp.status_code == 200
        assert clear_resp.json() == {"ok": True, "window_ids": [], "owner_pid": None}
        assert hub.capture_exclusions() == (frozenset(), frozenset())


@pytest.mark.asyncio
async def test_two_tier_window_protection_settings_api_persistence_and_live_hot_sync(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Two-tier window protection persists via /api/settings, defaults safely, and hot-syncs live."""
    from mysky.client.controller import MySkyController
    from mysky.providers.base import PlannerResult, TurnContext, VisionPlanner
    from mysky.runtime.base import WindowInfo

    monkeypatch.delenv("MYSKY_PROTECT_SENSITIVE_WINDOWS", raising=False)
    monkeypatch.delenv("MYSKY_PROTECT_SYSTEM_SETTINGS", raising=False)

    # 1) Default UiSettings and from_app_settings preserve both protections ON.
    default_ui = UiSettings()
    assert default_ui.protect_sensitive_windows is True
    assert default_ui.protect_system_settings is True

    app_default = AppSettings.from_env()
    from_default = UiSettings.from_app_settings(app_default)
    assert from_default.protect_sensitive_windows is True
    assert from_default.protect_system_settings is True

    # Env overrides flow through from_app_settings -> to_app_settings cleanly.
    monkeypatch.setenv("MYSKY_PROTECT_SENSITIVE_WINDOWS", "1")
    monkeypatch.setenv("MYSKY_PROTECT_SYSTEM_SETTINGS", "0")
    app_env = AppSettings.from_env()
    from_env = UiSettings.from_app_settings(app_env)
    assert from_env.protect_sensitive_windows is True
    assert from_env.protect_system_settings is False
    merged_env = from_env.to_app_settings(app_default)
    assert merged_env.safety.protect_sensitive_windows is True
    assert merged_env.safety.protect_system_settings is False
    monkeypatch.delenv("MYSKY_PROTECT_SENSITIVE_WINDOWS", raising=False)
    monkeypatch.delenv("MYSKY_PROTECT_SYSTEM_SETTINGS", raising=False)

    # 2) Backward compatibility: older ui_settings.json without the new keys defaults to True.
    legacy_dir = tmp_path / "legacy_window_protection"
    legacy_dir.mkdir()
    (legacy_dir / "ui_settings.json").write_text(
        json.dumps({"work_mode": "step", "safety_mode": "supervised", "revision": 4}),
        encoding="utf-8",
    )
    legacy_store = UiSettingsStore(legacy_dir, UiSettings())
    legacy_loaded = legacy_store.get()
    assert legacy_loaded.protect_sensitive_windows is True
    assert legacy_loaded.protect_system_settings is True
    assert legacy_loaded.revision == 4

    # 3) GET/PUT /api/settings persistence, live hot-sync to active controller/guard,
    #    and end-to-end execution on macOS System Settings when protect_system_settings=False.
    step1_entered = asyncio.Event()
    step1_release = asyncio.Event()

    class _HotSafetyPlanner(VisionPlanner):
        model_name = "hot-safety-planner"

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            if ctx.step == 1:
                step1_entered.set()
                await asyncio.wait_for(step1_release.wait(), timeout=3.0)
                return PlannerResult(
                    action=DesktopAction(
                        kind=ActionKind.CLICK, target=NormCoord(500, 500), label="CONFIRM"
                    ),
                    latency_ms=1.0,
                    model=self.model_name,
                )
            return PlannerResult(
                action=DesktopAction(kind=ActionKind.DONE, reason="verified"),
                latency_ms=1.0,
                model=self.model_name,
            )

    gw_cfg = replace(
        AppSettings(),
        safety=replace(AppSettings().safety, mode="autonomous", max_steps=6),
    )
    gw_app = create_gateway_app(gw_cfg, planner=_HotSafetyPlanner())
    gw_server = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_server.serve())
    while not gw_server.started:
        await asyncio.sleep(0.01)
    gw_port = gw_server.servers[0].sockets[0].getsockname()[1]

    class _SystemSettingsRuntime(VirtualDesktopRuntime):
        def foreground_window(self) -> WindowInfo:
            return WindowInfo(
                title="通用",
                app_name="系统设置",
                owner_name="系统设置",
                window_id="cgwin:42:1",
                bundle_id="com.apple.systempreferences",
                readable=True,
            )

    try:
        state_dir = tmp_path / "window_protection_live"
        ui_cfg = replace(
            AppSettings(),
            gateway=replace(AppSettings().gateway, max_fps=15.0),
            gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
            safety=replace(AppSettings().safety, mode="autonomous", max_steps=6),
        )
        ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            state_dir=state_dir,
            ui_token="tok-safety-live",
            local_asr=MockASRBackend(["ok"]),
        )
        hub = ui_app.state.mysky_ui_hub
        store = ui_app.state.mysky_ui_store

        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=ui_app),
            base_url="http://127.0.0.1:8000",
            headers={UI_TOKEN_HEADER: "tok-safety-live"},
            trust_env=False,
        ) as client:
            g0 = await client.get("/api/settings")
            assert g0.status_code == 200
            assert g0.json()["protect_sensitive_windows"] is True
            assert g0.json()["protect_system_settings"] is True

            # Start an active run and hot-toggle both protection switches mid-run via PUT /api/settings.
            assert await hub.start_goal("Verify live window protection sync") is True
            await asyncio.wait_for(step1_entered.wait(), timeout=3.0)
            active_ctrl = hub._controller
            assert isinstance(active_ctrl, MySkyController)
            assert active_ctrl.guard.is_protected_window("系统设置") is True
            assert active_ctrl.guard.is_protected_bundle_id("com.apple.systempreferences") is True

            r1 = await client.put(
                "/api/settings",
                json={
                    "expected_revision": store.get().revision,
                    "protect_system_settings": False,
                },
            )
            assert r1.status_code == 200
            assert r1.json()["protect_sensitive_windows"] is True
            assert r1.json()["protect_system_settings"] is False
            assert active_ctrl.guard.is_protected_window("系统设置") is False
            assert active_ctrl.guard.is_protected_bundle_id("com.apple.systempreferences") is False
            assert active_ctrl.guard.is_protected_window("1Password - Vault") is True
            assert active_ctrl.guard.is_protected_bundle_id("com.apple.Passwords") is True

            r2 = await client.put(
                "/api/settings",
                json={
                    "expected_revision": store.get().revision,
                    "protect_sensitive_windows": False,
                },
            )
            assert r2.status_code == 200
            assert r2.json()["protect_sensitive_windows"] is False
            assert active_ctrl.guard.is_protected_window("1Password - Vault") is False
            assert active_ctrl.guard.is_protected_bundle_id("com.apple.Passwords") is False

            # Restore master ON while keeping System Settings protection OFF for persistence + E2E check.
            r3 = await client.put(
                "/api/settings",
                json={
                    "expected_revision": store.get().revision,
                    "protect_sensitive_windows": True,
                    "protect_system_settings": False,
                },
            )
            assert r3.status_code == 200
            step1_release.set()
            assert hub._task is not None
            await asyncio.wait_for(hub._task, timeout=3.0)

        # Reload store from disk and verify persistence + to_app_settings propagation.
        reloaded = UiSettingsStore(state_dir, UiSettings.from_app_settings(ui_cfg)).get()
        assert reloaded.protect_sensitive_windows is True
        assert reloaded.protect_system_settings is False
        reloaded_app = reloaded.to_app_settings(ui_cfg)
        assert reloaded_app.safety.protect_sensitive_windows is True
        assert reloaded_app.safety.protect_system_settings is False
        await hub.close()

        # E2E contrast on a System Settings foreground window (com.apple.systempreferences / 系统设置):
        # default settings (protect_system_settings=True) block at 0 clicks;
        # persisted settings (protect_system_settings=False) execute the click cleanly.
        step1_entered.clear()
        step1_release.set()
        blocked_rt = _SystemSettingsRuntime(window_title="系统设置")
        blocked_ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            runtime_factory=lambda: blocked_rt,
            state_dir=tmp_path / "window_protection_default_blocked",
            ui_token="tok-sys-blocked",
            local_asr=MockASRBackend(["ok"]),
        )
        blocked_hub = blocked_ui_app.state.mysky_ui_hub
        assert await blocked_hub.start_goal("Blocked inside System Settings by default") is True
        assert blocked_hub._task is not None
        await asyncio.wait_for(blocked_hub._task, timeout=5.0)
        assert blocked_rt.buttons[0].clicked_count == 0
        assert any(
            ev.get("kind") == "run.end" and "protected" in str(ev.get("reason", "")).lower()
            for ev in blocked_hub.traces_list()
        )
        await blocked_hub.close()

        sys_rt = _SystemSettingsRuntime(window_title="系统设置")
        sys_ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            runtime_factory=lambda: sys_rt,
            state_dir=state_dir,
            ui_token="tok-sys-e2e",
            local_asr=MockASRBackend(["ok"]),
        )
        sys_hub = sys_ui_app.state.mysky_ui_hub
        assert await sys_hub.start_goal("Click CONFIRM inside System Settings") is True
        assert sys_hub._task is not None
        await asyncio.wait_for(sys_hub._task, timeout=5.0)
        assert sys_rt.buttons[0].clicked_count == 1
        assert not any(ev.get("blocked") for ev in sys_hub.traces_list())
        assert any(
            ev.get("kind") == "run.end" and ev.get("completed") is True
            for ev in sys_hub.traces_list()
        )
        await sys_hub.close()
    finally:
        gw_server.should_exit = True
        await gw_task


def test_ui_denoise_modes_sensitivity_health_capabilities_and_audio_ready(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty_xdg"))
    cfg = replace(
        AppSettings(),
        audio=replace(
            AppSettings().audio,
            local_asr_model_dir=str(tmp_path / "missing_models"),
            vad_model_path=str(tmp_path / "missing_vad.onnx"),
            denoiser_model_path=str(tmp_path / "missing_gtcrn.onnx"),
        ),
    )
    app = create_ui_app(
        cfg,
        virtual_runtime=True,
        state_dir=tmp_path / "state_denoise",
        ui_token="tok-denoise",
        local_asr=MockASRBackend(["打开设置"]),
    )
    headers = {UI_TOKEN_HEADER: "tok-denoise"}

    with TestClient(app) as client:
        # 1. Defaults & /api/health capability probe (never leaks raw local filesystem paths).
        s0 = client.get("/api/settings", headers=headers).json()
        assert s0["voice_channel"] == "local"
        assert s0["local_asr_model"] == "qwen3_asr_06b"
        assert s0["voice_denoise_mode"] == "balanced"
        assert s0["voice_sensitivity"] == "balanced"

        health = client.get("/api/health", headers=headers)
        assert health.status_code == 200
        hdata = health.json()
        assert isinstance(hdata["audio_capabilities"], dict)
        assert hdata["silero_vad_ready"] is False
        assert hdata["gtcrn_denoiser_ready"] is False
        assert hdata["audio_capabilities"]["vad_backend"] == "energy"
        assert str(tmp_path) not in health.text

        # 2. Invalid denoise_mode or sensitivity rejected with 422; valid updates persist.
        bad = client.put(
            "/api/settings",
            headers=headers,
            json={"expected_revision": s0["revision"], "voice_denoise_mode": "turbo"},
        )
        assert bad.status_code == 422

        upd_neural = client.put(
            "/api/settings",
            headers=headers,
            json={
                "expected_revision": s0["revision"],
                "voice_denoise_mode": "neural",
                "voice_sensitivity": "high",
            },
        )
        assert upd_neural.status_code == 200
        s1 = upd_neural.json()
        assert s1["voice_denoise_mode"] == "neural"
        assert s1["voice_sensitivity"] == "high"

        # 3. /ws/hud-audio reports requested vs effective denoise fallback and handles live config.
        tk = client.post("/api/ws-ticket", headers=headers, json={"scope": "audio"}).json()[
            "ticket"
        ]
        with client.websocket_connect(
            "/ws/hud-audio",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk}"],
        ) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "audio.ready"
            assert ready["asr_mode"] == "local"
            assert ready["asr_backend"] == "qwen3_asr_06b"
            assert ready["denoise_mode"] == "neural"
            assert ready["effective_denoise_mode"] == "balanced"
            assert ready["vad_backend"] == "energy"
            assert ready["voice_sensitivity"] == "high"
            # Live runtime config control frame switches cleanly without tearing down socket.
            ws.send_json({"type": "config", "denoise_mode": "off", "voice_sensitivity": "strict"})
            pcm = (np.sin(2 * np.pi * 440 * np.arange(8000) / 16000) * 6500).astype("<i2").tobytes()
            ws.send_bytes(pcm)
            ws.send_json({"type": "flush", "ack": True})
            seen_final = False
            for _ in range(6):
                ev = ws.receive_json()
                if ev.get("type") == "transcript.final":
                    assert ev["text"] == "打开设置"
                    seen_final = True
                if ev.get("type") == "audio.flushed":
                    break
            assert seen_final is True

        # 4. Switching local_asr_model persists, migrates legacy firered_asr2, rejects invalid values,
        #    and guards expected_local_asr_model.
        bad_asr = client.put(
            "/api/settings",
            headers=headers,
            json={"expected_revision": s1["revision"], "local_asr_model": "unknown_asr"},
        )
        assert bad_asr.status_code == 422

        upd_17b = client.put(
            "/api/settings",
            headers=headers,
            json={"expected_revision": s1["revision"], "local_asr_model": "qwen3_asr_17b"},
        )
        assert upd_17b.status_code == 200
        assert upd_17b.json()["local_asr_model"] == "qwen3_asr_17b"
        h_17b = client.get("/api/health", headers=headers).json()
        assert h_17b["audio_capabilities"]["local_asr_model"] == "qwen3_asr_17b"

        tk_mismatch = client.post(
            "/api/ws-ticket", headers=headers, json={"scope": "audio"}
        ).json()["ticket"]
        with client.websocket_connect(
            "/ws/hud-audio?expected_voice_channel=local&expected_local_asr_model=qwen3_asr_06b",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk_mismatch}"],
        ) as ws_mis:
            err_msg = ws_mis.receive_json()
            assert err_msg["type"] == "audio.error"
            assert err_msg["code"] == "settings_mismatch"

        tk_17b = client.post("/api/ws-ticket", headers=headers, json={"scope": "audio"}).json()[
            "ticket"
        ]
        with client.websocket_connect(
            "/ws/hud-audio?expected_voice_channel=local&expected_local_asr_model=qwen3_asr_17b",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk_17b}"],
        ) as ws_17b:
            ready_17b = ws_17b.receive_json()
            assert ready_17b["type"] == "audio.ready"
            assert ready_17b["asr_backend"] == "qwen3_asr_17b"

        # Legacy persisted/submitted "firered_asr2" migrates cleanly to "qwen3_asr_06b".
        upd_legacy = client.put(
            "/api/settings",
            headers=headers,
            json={
                "expected_revision": upd_17b.json()["revision"],
                "local_asr_model": "firered_asr2",
            },
        )
        assert upd_legacy.status_code == 200
        assert upd_legacy.json()["local_asr_model"] == "qwen3_asr_06b"


@pytest.mark.asyncio
async def test_review_p1_local_monotonic_reconfig(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "empty_xdg"))
    base_audio = replace(
        AppSettings().audio,
        local_asr_model_dir=str(tmp_path / "missing_models"),
        vad_model_path=str(tmp_path / "missing_vad.onnx"),
        denoiser_model_path=str(tmp_path / "missing_gtcrn.onnx"),
        partial_interval_ms=250,
    )

    # Monotonic utterance_id + non-dropped partials + clean utt_origin_run across `config`
    # on local /ws/hud-audio.
    app_local = create_ui_app(
        replace(AppSettings(), audio=base_audio),
        virtual_runtime=True,
        state_dir=tmp_path / "state_reconfig_local",
        ui_token="tok-reconfig",
        local_asr=MockASRBackend(["第一句部分", "第一句结束", "第二句部分", "第二句结束"]),
    )
    headers = {UI_TOKEN_HEADER: "tok-reconfig"}
    pcm_500ms = (np.sin(2 * np.pi * 440 * np.arange(8000) / 16000) * 6500).astype("<i2").tobytes()

    with TestClient(app_local) as client:
        hub = app_local.state.mysky_ui_hub
        tk = client.post("/api/ws-ticket", headers=headers, json={"scope": "audio"}).json()[
            "ticket"
        ]
        with client.websocket_connect(
            "/ws/hud-audio",
            subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk}"],
        ) as ws:
            ready = ws.receive_json()
            assert ready["type"] == "audio.ready"

            # Utterance #1 occurs while a task run is active (run_id=42).
            hub._state = "running"
            hub._run_id = 42
            ws.send_json({"type": "state", "active": True, "partial_interval_ms": 250})
            ws.send_bytes(pcm_500ms)
            ws.send_json({"type": "flush", "ack": True})
            msgs1: list[dict[str, Any]] = []
            for _ in range(8):
                ev = ws.receive_json()
                msgs1.append(ev)
                if ev.get("type") == "audio.flushed":
                    break
            finals1 = [m for m in msgs1 if m.get("type") == "transcript.final"]
            assert len(finals1) == 1
            assert finals1[0]["utterance_id"] == 1

            # Task finishes (run_id advances to 43 / idle), then live `config` rebuilds gate.
            hub._state = "idle"
            hub._run_id = 43
            ws.send_json({"type": "state", "active": False, "partial_interval_ms": 250})
            ws.send_json({"type": "config", "denoise_mode": "off", "voice_sensitivity": "high"})
            ws.send_bytes(pcm_500ms)
            ws.send_json({"type": "flush", "ack": True})
            msgs2: list[dict[str, Any]] = []
            for _ in range(8):
                ev = ws.receive_json()
                msgs2.append(ev)
                if ev.get("type") == "audio.flushed":
                    break
            partials2 = [m for m in msgs2 if m.get("type") == "transcript.partial"]
            finals2 = [m for m in msgs2 if m.get("type") == "transcript.final"]
            assert partials2, "utterance #2 partials must NOT be dropped after config rebuild"
            assert partials2[0]["utterance_id"] == 2
            assert len(finals2) == 1
            assert finals2[0]["utterance_id"] == 2
            assert finals2[0].get("stale_after_stop") is not True

            # Unflushed mid-run utterance (#3 during run_id=44) followed by stop + `config`:
            # `config` must cancel in-flight partials and clear `utt_origin_run` cleanly.
            hub._state = "running"
            hub._run_id = 44
            ws.send_json({"type": "state", "active": True, "partial_interval_ms": 250})
            ws.send_bytes(pcm_500ms)
            # Drain speech_start/barge_in without flushing utterance #3.
            ev_mid = ws.receive_json()
            assert ev_mid["type"] == "barge_in" and ev_mid["utterance_id"] == 3
            hub._state = "idle"
            hub._run_id = 45
            ws.send_json({"type": "state", "active": False, "partial_interval_ms": 250})
            ws.send_json(
                {"type": "config", "denoise_mode": "balanced", "voice_sensitivity": "balanced"}
            )
            ws.send_bytes(pcm_500ms)
            ws.send_json({"type": "flush", "ack": True})
            msgs4: list[dict[str, Any]] = []
            for _ in range(10):
                ev = ws.receive_json()
                msgs4.append(ev)
                if ev.get("type") == "audio.flushed":
                    break
            finals4 = [m for m in msgs4 if m.get("type") == "transcript.final"]
            assert len(finals4) == 1
            assert finals4[0]["utterance_id"] == 4
            assert finals4[0].get("stale_after_stop") is not True


@pytest.mark.asyncio
async def test_rev4_hud_audio_channel_guard_and_offline_gtcrn_reconfig_offloop(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject mismatched expected_voice_channel with 4409; keep offline GTCRN off-loop on reconfig."""
    import threading
    from types import SimpleNamespace

    from mysky.audio import GtcrnOnnxDenoiser, build_audio_gate_pipeline
    from mysky.config import AudioSettings
    from mysky.ui_server import (
        _run_local_asr_loop,
        _run_ws_hud_audio,
        _UiAppContext,
        _WsTicketStore,
    )

    monkeypatch.delenv("MYSKY_VOICE_CHANNEL", raising=False)
    gtcrn_file = tmp_path / "gtcrn_simple.onnx"
    gtcrn_file.write_bytes(b"g" * 60_000)
    app = create_ui_app(
        AppSettings(audio=AudioSettings(denoiser_model_path=str(gtcrn_file))),
        virtual_runtime=True,
        state_dir=tmp_path / "state",
        dist_dir=tmp_path / "dist",
        local_asr=MockASRBackend(["第一句", "第二句", "第三句"]),
    )
    store = app.state.mysky_ui_store
    ctx = _UiAppContext(
        store=store,
        hub=app.state.mysky_ui_hub,
        tickets=_WsTicketStore(),
        ui_token="tok-rev4",
        instance_id="inst-rev4",
        virtual_runtime=True,
        dist_dir=tmp_path / "dist",
    )

    class _FakeAudioWs:
        def __init__(self, query_params: dict[str, str]) -> None:
            self.query_params = query_params
            self.headers = {
                "host": "127.0.0.1:8000",
                "x-mysky-ui-token": "tok-rev4",
            }
            self.url = SimpleNamespace(scheme="ws")
            self.client = SimpleNamespace(host="127.0.0.1")
            self.accepted = False
            self.sent: list[dict[str, Any]] = []
            self.closed_code: int | None = None

        async def accept(self, subprotocol: str | None = None) -> None:
            _ = subprotocol
            self.accepted = True

        async def send_json(self, payload: dict[str, Any]) -> None:
            self.sent.append(payload)

        async def close(self, code: int = 1000) -> None:
            self.closed_code = code

        async def receive(self) -> dict[str, Any]:
            return {"type": "websocket.disconnect"}

    # 1. Channel mismatch (off expected while server is local) is rejected with 4409.
    ws_bad_chan = _FakeAudioWs({"expected_voice_channel": "off"})
    await _run_ws_hud_audio(ws_bad_chan, ctx)  # type: ignore[arg-type]
    assert ws_bad_chan.closed_code == 4409
    assert ws_bad_chan.sent and ws_bad_chan.sent[0]["type"] == "audio.error"
    assert ws_bad_chan.sent[0]["code"] == "settings_mismatch"

    # Matching expected_voice_channel="local" succeeds and emits audio.ready.
    ws_ok_chan = _FakeAudioWs({"expected_voice_channel": "local"})
    await _run_ws_hud_audio(ws_ok_chan, ctx)  # type: ignore[arg-type]
    assert ws_ok_chan.closed_code != 4409
    assert any(m.get("type") == "audio.ready" for m in ws_ok_chan.sent)

    # 2. Reconfiguring local gate (neural -> balanced -> neural) preserves
    #    defer_utterance_enhance=True so offline GTCRN runs strictly off the event loop.
    store.update(
        UiSettingsPatch(expected_revision=store.get().revision, voice_denoise_mode="neural")
    )
    main_tid = threading.current_thread().ident
    call_tids: list[int | None] = []

    def _offline_factory(**_kw: object) -> Any:
        def _run(samples: np.ndarray, _sr: int) -> SimpleNamespace:
            call_tids.append(threading.current_thread().ident)
            return SimpleNamespace(samples=samples.copy(), sample_rate=16000)

        return _run

    offline_denoiser = GtcrnOnnxDenoiser(gtcrn_file, denoiser_factory=_offline_factory)
    assert offline_denoiser.mode == "offline"

    t = np.arange(8000, dtype=np.float32) / 16000.0
    speech_pcm = (0.25 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0).astype("<i2").tobytes()
    silence_pcm = bytes(32000)
    utterance_pcm = speech_pcm + silence_pcm

    built_defers: list[bool] = []
    real_build = build_audio_gate_pipeline

    def _wrapped_build(*args: Any, **kwargs: Any) -> Any:
        gate, meta = real_build(*args, **kwargs)
        built_defers.append(gate.defer_utterance_enhance)
        if kwargs.get("denoise_mode") == "neural":
            gate.denoiser = offline_denoiser
        return gate, meta

    class _LocalReconfigWs:
        def __init__(self, items: list[dict[str, Any]]) -> None:
            self._items = list(items)
            self.sent: list[dict[str, Any]] = []
            self._flushed = asyncio.Event()

        async def receive(self) -> dict[str, Any]:
            if self._items:
                return self._items.pop(0)
            await asyncio.wait_for(self._flushed.wait(), timeout=3.0)
            return {"type": "websocket.disconnect"}

        async def send_json(self, payload: dict[str, Any]) -> None:
            self.sent.append(payload)
            if payload.get("type") == "audio.flushed":
                self._flushed.set()

    ws_hot = _LocalReconfigWs(
        [
            {"type": "websocket.receive", "text": json.dumps({"type": "state", "active": False})},
            {"type": "websocket.receive", "bytes": utterance_pcm},
            {"type": "websocket.receive", "text": json.dumps({"type": "flush"})},
            {
                "type": "websocket.receive",
                "text": json.dumps(
                    {"type": "config", "denoise_mode": "balanced", "voice_sensitivity": "balanced"}
                ),
            },
            {"type": "websocket.receive", "bytes": utterance_pcm},
            {"type": "websocket.receive", "text": json.dumps({"type": "flush"})},
            {
                "type": "websocket.receive",
                "text": json.dumps(
                    {"type": "config", "denoise_mode": "neural", "voice_sensitivity": "high"}
                ),
            },
            {"type": "websocket.receive", "bytes": utterance_pcm},
            {"type": "websocket.receive", "text": json.dumps({"type": "flush", "ack": True})},
        ]
    )
    with patch("mysky.ui_server.build_audio_gate_pipeline", side_effect=_wrapped_build):
        await _run_local_asr_loop(
            ws_hot,  # type: ignore[arg-type]
            asyncio.Lock(),
            ctx,
        )
    assert built_defers == [True, True, True]
    assert len(call_tids) >= 1
    assert main_tid not in call_tids


def test_voice_hotkey_normalization_and_defaults() -> None:
    assert default_voice_hotkey("darwin") == DEFAULT_VOICE_HOTKEY_MAC == "RightOption"
    assert default_voice_hotkey("linux") == DEFAULT_VOICE_HOTKEY_OTHER == "F5"
    assert default_voice_hotkey("win32") == DEFAULT_VOICE_HOTKEY_OTHER == "F5"

    defaults = UiSettings()
    assert defaults.voice_hotkey_enabled is True
    assert defaults.voice_hotkey == default_voice_hotkey()

    assert normalize_voice_hotkey("") == ""
    assert normalize_voice_hotkey("   ") == ""
    assert normalize_voice_hotkey("RightOption") == "RightOption"
    assert normalize_voice_hotkey("altright") == "RightOption"
    assert normalize_voice_hotkey("optionleft") == "LeftOption"
    assert normalize_voice_hotkey("metaright") == "RightCommand"
    assert normalize_voice_hotkey("cmdleft") == "LeftCommand"
    assert normalize_voice_hotkey("ctrlright") == "RightControl"
    assert normalize_voice_hotkey("controlleft") == "LeftControl"
    assert normalize_voice_hotkey("shiftright") == "RightShift"
    assert normalize_voice_hotkey("shiftleft") == "LeftShift"
    assert normalize_voice_hotkey("capslock") == "CapsLock"
    assert normalize_voice_hotkey("globe") == "Fn"
    assert normalize_voice_hotkey("f5") == "F5"
    assert normalize_voice_hotkey("F24") == "F24"
    assert normalize_voice_hotkey("space") == "Space"
    assert normalize_voice_hotkey("`") == "`"
    assert normalize_voice_hotkey("k") == "K"
    assert normalize_voice_hotkey("enter") == "Return"
    assert normalize_voice_hotkey("plus") == "Plus"
    assert normalize_voice_hotkey("num5") == "num5"
    assert normalize_voice_hotkey("volumeup") == "VolumeUp"

    non_str: Any = 123
    with pytest.raises(ValueError):
        normalize_voice_hotkey(non_str)

    for bad_raw in (
        "CommandOrControl+Shift+M",
        "Alt+Space",
        "Alt+M",
        "Ctrl+Space",
        "Shift+F5",
        "RightOption+M",
        "Alt",
        "Option",
        "Command",
        "Control",
        "Shift",
        "Super",
        "Meta",
        "Escape",
        "Esc",
        "CommandOrControl+Shift+Escape",
        "Ctrl++",
        "+",
        "F0",
        "F25",
        "UnknownKey",
    ):
        with pytest.raises(ValueError):
            normalize_voice_hotkey(bad_raw)


def test_single_modifier_tap_detector_and_monitor() -> None:
    det = SingleModifierTapDetector("RightOption", max_tap_s=0.65, debounce_s=0.22)
    right_opt_kc = 61
    right_opt_mask = 0x80000
    caps_mask = 0x10000
    shift_kc = 60
    shift_mask = 0x20000

    # Clean solo tap triggers on release.
    assert det.handle_flags_changed(right_opt_kc, right_opt_mask, 1.0) is False
    assert det.handle_flags_changed(right_opt_kc, 0, 1.15) is True

    # Rapid double tap within debounce window is suppressed.
    assert det.handle_flags_changed(right_opt_kc, right_opt_mask, 1.20) is False
    assert det.handle_flags_changed(right_opt_kc, 0, 1.25) is False

    # Tap after debounce window triggers again even when CapsLock (0x10000) is active.
    assert det.handle_flags_changed(right_opt_kc, right_opt_mask | caps_mask, 2.0) is False
    assert det.handle_flags_changed(right_opt_kc, caps_mask, 2.10) is True

    # Holding longer than max_tap_s does NOT trigger.
    assert det.handle_flags_changed(right_opt_kc, right_opt_mask, 3.0) is False
    assert det.handle_flags_changed(right_opt_kc, 0, 3.80) is False

    # Option+KeyDown or Option+MouseDown cancels armed tap.
    assert det.handle_flags_changed(right_opt_kc, right_opt_mask, 5.0) is False
    det.handle_other_input()
    assert det.handle_flags_changed(right_opt_kc, 0, 5.10) is False

    # Option+Shift combo does NOT trigger.
    assert det.handle_flags_changed(right_opt_kc, right_opt_mask, 6.0) is False
    assert det.handle_flags_changed(shift_kc, right_opt_mask | shift_mask, 6.05) is False
    assert det.handle_flags_changed(right_opt_kc, shift_mask, 6.12) is False

    # LeftOption (keycode 58) does NOT trigger a RightOption detector.
    assert det.handle_flags_changed(58, right_opt_mask, 7.0) is False
    assert det.handle_flags_changed(58, 0, 7.10) is False

    # CapsLock toggle key triggers cleanly on solo tap and respects debounce & other modifiers.
    caps_det = SingleModifierTapDetector("CapsLock", debounce_s=0.22)
    assert caps_det.handle_flags_changed(57, caps_mask, 1.0) is True
    assert caps_det.handle_flags_changed(57, 0, 1.10) is False
    assert caps_det.handle_flags_changed(57, caps_mask | shift_mask, 2.0) is False
    assert caps_det.handle_flags_changed(57, 0, 2.5) is True

    # Monitor lifecycle with enable_os_tap=False (virtual/deterministic mode).
    mon = MacOSModifierHotkeyMonitor(on_trigger=lambda: None, enable_os_tap=False)
    st = mon.configure(enabled=True, key="RightOption")
    assert st == {
        "backend": "native_modifier",
        "ok": True,
        "enabled": True,
        "active": True,
        "suspended": False,
        "accelerator": "RightOption",
        "error": "",
    }
    st_susp = mon.set_suspended(True)
    assert st_susp["suspended"] is True and st_susp["active"] is False
    st_res = mon.set_suspended(False)
    assert st_res["suspended"] is False and st_res["active"] is True
    st_f5 = mon.configure(enabled=True, key="F5")
    assert st_f5["backend"] == "none" and st_f5["enabled"] is False
    mon.stop()

    # Monitor on non-macOS with enable_os_tap=True reports clear error for single modifiers.
    with patch("mysky.runtime.macos_hotkey.sys.platform", "linux"):
        linux_mon = MacOSModifierHotkeyMonitor(on_trigger=lambda: None, enable_os_tap=True)
        linux_st = linux_mon.configure(enabled=True, key="RightOption")
        assert linux_st["ok"] is False
        assert linux_st["active"] is False
        assert "F5" in linux_st["error"]
        linux_mon.stop()


def test_voice_hotkey_settings_persistence_reload_validation_and_corrupt_fallback(
    tmp_path: pathlib.Path,
) -> None:
    state_dir = tmp_path / "voice_hotkey_state"
    app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=state_dir)

    with TestClient(app) as client:
        hdrs = _auth_headers(app)
        initial = client.get("/api/settings", headers=hdrs)
        assert initial.status_code == 200
        body = initial.json()
        assert body["voice_hotkey_enabled"] is True
        assert body["voice_hotkey"] == default_voice_hotkey()
        rev = body["revision"]

        # Persist single modifier keys, regular single keys, unbound empty string, and disabled flag.
        for payload, expected_enabled, expected_key in (
            ({"voice_hotkey": "RightOption"}, True, "RightOption"),
            ({"voice_hotkey": "capslock"}, True, "CapsLock"),
            ({"voice_hotkey": "f5"}, True, "F5"),
            ({"voice_hotkey": "Space"}, True, "Space"),
            ({"voice_hotkey": "`"}, True, "`"),
            ({"voice_hotkey": ""}, True, ""),
            ({"voice_hotkey": "RightOption", "voice_hotkey_enabled": False}, False, "RightOption"),
        ):
            resp = client.put(
                "/api/settings",
                headers=hdrs,
                json={"expected_revision": rev, **payload},
            )
            assert resp.status_code == 200, resp.text
            updated = resp.json()
            assert updated["voice_hotkey_enabled"] is expected_enabled
            assert updated["voice_hotkey"] == expected_key
            rev = updated["revision"]

        # Combos, ambiguous modifiers, Escape, and malformed values are rejected with 400 or 422.
        for bad_patch in (
            {"voice_hotkey": "CommandOrControl+Shift+M"},
            {"voice_hotkey": "Alt+Space"},
            {"voice_hotkey": "Alt"},
            {"voice_hotkey": "Escape"},
            {"voice_hotkey": "CommandOrControl+Shift+Escape"},
            {"voice_hotkey": "Ctrl++"},
            {"voice_hotkey": "UnknownKey"},
            {"voice_hotkey_enabled": "yes"},
        ):
            bad_resp = client.put(
                "/api/settings",
                headers=hdrs,
                json={"expected_revision": rev, **bad_patch},
            )
            assert bad_resp.status_code in {400, 422}, f"expected rejection for {bad_patch}"

        # Re-enable RightOption and verify /api/voice-hotkey/status & /api/voice-hotkey/capture + WS dispatch.
        en_resp = client.put(
            "/api/settings",
            headers=hdrs,
            json={
                "expected_revision": rev,
                "work_mode": "step",
                "voice_hotkey_enabled": True,
                "voice_hotkey": "RightOption",
            },
        )
        assert en_resp.status_code == 200
        rev = en_resp.json()["revision"]

        assert client.get("/api/voice-hotkey/status").status_code == 401
        hk_st = client.get("/api/voice-hotkey/status", headers=hdrs)
        assert hk_st.status_code == 200
        assert hk_st.json() == {
            "backend": "native_modifier",
            "ok": True,
            "enabled": True,
            "active": True,
            "suspended": False,
            "accelerator": "RightOption",
            "error": "",
        }

        cap_on = client.post("/api/voice-hotkey/capture", headers=hdrs, json={"suspended": True})
        assert cap_on.status_code == 200
        assert cap_on.json()["suspended"] is True
        assert cap_on.json()["active"] is False

        assert (
            client.post(
                "/api/voice-hotkey/capture", headers=hdrs, json={"suspended": "yes"}
            ).status_code
            == 422
        )
        assert (
            client.post(
                "/api/voice-hotkey/capture",
                headers=hdrs,
                json={"suspended": False, "extra_field": 1},
            ).status_code
            == 422
        )

        cap_off = client.post("/api/voice-hotkey/capture", headers=hdrs, json={"suspended": False})
        assert cap_off.status_code == 200
        assert cap_off.json()["suspended"] is False
        assert cap_off.json()["active"] is True

        # Triggering the native hotkey callback sends `hotkey.toggle_voice` to HUD WS client ONLY.
        with (
            client.websocket_connect("/ws/hud", headers=hdrs) as ws_hud,
            client.websocket_connect("/ws/hud?role=observer", headers=hdrs) as ws_obs,
        ):
            assert ws_hud.receive_json()["type"] == "snapshot"
            assert ws_obs.receive_json()["type"] == "snapshot"
            app.state.mysky_ui_hub._schedule_hotkey_toggle_voice()
            assert ws_hud.receive_json() == {"type": "hotkey.toggle_voice"}
            ws_obs.send_json({"type": "ping"})
            assert ws_obs.receive_json() == {"type": "pong"}

    # Verify reload from disk persists RightOption.
    reloaded_app = create_ui_app(AppSettings(), virtual_runtime=True, state_dir=state_dir)
    with TestClient(reloaded_app) as client2:
        reloaded = client2.get("/api/settings", headers=_auth_headers(reloaded_app))
        assert reloaded.status_code == 200
        data = reloaded.json()
        assert data["work_mode"] == "step"
        assert data["voice_hotkey_enabled"] is True
        assert data["voice_hotkey"] == "RightOption"

    # Legacy combo `CommandOrControl+Shift+M` and corrupt enabled flag on disk fall back safely.
    settings_file = state_dir / "ui_settings.json"
    disk_data = json.loads(settings_file.read_text(encoding="utf-8"))
    disk_data["voice_hotkey"] = "CommandOrControl+Shift+M"
    disk_data["voice_hotkey_enabled"] = "not-a-bool"
    disk_data["voice_tts"] = True
    settings_file.write_text(json.dumps(disk_data), encoding="utf-8")

    recovered_store = UiSettingsStore(state_dir, UiSettings())
    recovered = recovered_store.get()
    assert recovered.work_mode == "step"
    assert recovered.voice_tts is True
    assert recovered.voice_hotkey_enabled is True
    assert recovered.voice_hotkey == default_voice_hotkey()


@pytest.mark.asyncio
async def test_ui_hub_local_asr_model_hot_switch_refcounted_close(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import mysky.ui_server as ui_mod
    from mysky.audio import ASRBackend
    from mysky.ui_server import UiControlHub, UiSettings, UiSettingsPatch, UiSettingsStore

    created: list[tuple[str, _StubBackend]] = []

    class _StubBackend(ASRBackend):
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name
            self.closed = False

        async def ensure_ready(self) -> None:
            return None

        async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
            return self.model_name if pcm16 else ""

        async def close(self) -> None:
            self.closed = True

    def _fake_build(audio_cfg: Any) -> _StubBackend:
        b = _StubBackend(str(audio_cfg.local_asr_model))
        created.append((str(audio_cfg.local_asr_model), b))
        return b

    monkeypatch.setattr(ui_mod, "build_local_asr_backend", _fake_build)
    store = UiSettingsStore(tmp_path / "asr_switch_state", UiSettings())
    hub = UiControlHub(AppSettings(), store, virtual_runtime=True, auto_update_background=False)
    try:
        # 1. Acquire default qwen3_asr_06b while a live session holds a reference.
        b_qwen, model_qwen = await hub.acquire_local_asr()
        assert model_qwen == "qwen3_asr_06b"
        assert isinstance(b_qwen, _StubBackend) and b_qwen.closed is False

        # 2. Switch to qwen3_asr_17b while b_qwen is still referenced -> must stay open until released.
        updated = store.update(
            UiSettingsPatch(expected_revision=store.get().revision, local_asr_model="qwen3_asr_17b")
        )
        await hub.reconcile_local_asr(updated)
        assert b_qwen.closed is False

        # Acquiring new model returns qwen3_asr_17b immediately.
        b_17, model_17 = await hub.acquire_local_asr()
        assert model_17 == "qwen3_asr_17b"
        assert isinstance(b_17, _StubBackend) and b_17 is not b_qwen and b_17.closed is False

        # Releasing the last ref on retired b_qwen closes it automatically.
        await hub.release_local_asr(b_qwen)
        assert b_qwen.closed is True
        assert b_17.closed is False

        # 3. Switching voice_channel off when idle closes b_17 immediately.
        await hub.release_local_asr(b_17)
        assert b_17.closed is False
        off_cfg = store.update(
            UiSettingsPatch(expected_revision=store.get().revision, voice_channel="off")
        )
        await hub.reconcile_local_asr(off_cfg)
        assert b_17.closed is True
    finally:
        await hub.close()


@pytest.mark.asyncio
async def test_ui_hub_local_asr_lifecycle_early_disconnect_deferred_prewarm_and_stale_guard(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import json
    import struct
    import sys
    import types
    from dataclasses import replace

    import mysky.audio.asr as asr_mod
    import mysky.ui_server as ui_mod
    from mysky.audio import QWEN3_ASR_06B_DIR_NAME, ASRBackend
    from mysky.ui_server import (
        UI_TOKEN_HEADER,
        WS_SUBPROTOCOL,
        WS_TICKET_PREFIX,
        UiControlHub,
        UiSettings,
        UiSettingsPatch,
        UiSettingsStore,
        create_ui_app,
    )

    # 1. Non-blocking reconcile_local_asr + stale load discard when settings switch mid-load,
    #    plus deferred background prewarm while a retired backend drains and CancelledError safety.
    created: list[_ControlledBackend] = []
    ready_gates: dict[str, asyncio.Event] = {}
    started_events: dict[str, asyncio.Event] = {}
    close_gates: dict[int, asyncio.Event] = {}

    class _ControlledBackend(ASRBackend):
        def __init__(self, model_name: str) -> None:
            self.model_name = model_name
            self.closed = False
            self.close_started = asyncio.Event()
            created.append(self)

        async def ensure_ready(self) -> None:
            ev = started_events.get(self.model_name)
            if ev is not None:
                ev.set()
            gate = ready_gates.get(self.model_name)
            if gate is not None:
                await gate.wait()

        async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
            return self.model_name if pcm16 else ""

        async def close(self) -> None:
            self.close_started.set()
            cg = close_gates.get(id(self))
            if cg is not None:
                await cg.wait()
            self.closed = True

    monkeypatch.setattr(
        ui_mod,
        "build_local_asr_backend",
        lambda cfg: _ControlledBackend(str(cfg.local_asr_model)),
    )

    store = UiSettingsStore(tmp_path / "lifecycle_state", UiSettings())
    hub = UiControlHub(AppSettings(), store, virtual_runtime=True, auto_update_background=False)
    try:
        # 1a. Stale voice_channel="off" mid-load: reconcile returns immediately without blocking,
        #     and the finishing load closes itself and is NEVER cached into hub._local_asr.
        started_06 = asyncio.Event()
        gate_06 = asyncio.Event()
        started_events["qwen3_asr_06b"] = started_06
        ready_gates["qwen3_asr_06b"] = gate_06

        acquire_task = asyncio.create_task(hub.acquire_local_asr("qwen3_asr_06b"))
        await asyncio.wait_for(started_06.wait(), timeout=1.0)
        off_settings = store.update(
            UiSettingsPatch(expected_revision=store.get().revision, voice_channel="off")
        )
        # reconcile_local_asr MUST NOT wait on the blocked ensure_ready().
        await asyncio.wait_for(hub.reconcile_local_asr(off_settings), timeout=0.3)
        gate_06.set()
        with pytest.raises(RuntimeError, match="语音设置已更新"):
            await acquire_task
        assert len(created) == 1 and created[0].closed is True
        assert hub._local_asr is None and hub._local_asr_refs == {}

        # 1b. Deferred prewarm while retired backend drains + CancelledError safety in release.
        started_events.clear()
        ready_gates.clear()
        on_settings = store.update(
            UiSettingsPatch(
                expected_revision=store.get().revision,
                voice_channel="local",
                local_asr_model="qwen3_asr_06b",
            )
        )
        await hub.reconcile_local_asr(on_settings)
        # Cancel initial prewarm and acquire 0.6B actively.
        b06, m06 = await hub.acquire_local_asr("qwen3_asr_06b")
        assert m06 == "qwen3_asr_06b"
        created_before_switch = len(created)

        # Switch to 1.7B while 0.6B still holds ref -> prewarm MUST be deferred (not started yet).
        sw_settings = store.update(
            UiSettingsPatch(expected_revision=store.get().revision, local_asr_model="qwen3_asr_17b")
        )
        await hub.reconcile_local_asr(sw_settings)
        await asyncio.sleep(0.05)
        assert hub._pending_local_asr_prewarm is True
        assert len(created) == created_before_switch
        assert b06.closed is False

        # Cancel caller mid-release while retired.close() awaits: refs already drop to 0,
        # shielded close still finishes, and deferred prewarm launches automatically!
        b06_close_gate = asyncio.Event()
        close_gates[id(b06)] = b06_close_gate
        rel_task = asyncio.create_task(hub.release_local_asr(b06))
        await asyncio.wait_for(b06.close_started.wait(), timeout=1.0)
        assert hub._local_asr_refs == {}
        assert hub._retired_local_asrs == {}
        rel_task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await rel_task
        # While shielded close is still awaiting b06_close_gate, prewarm must stay deferred.
        await asyncio.sleep(0.03)
        assert hub._local_asr_model_loaded is None
        # Even though rel_task was cancelled, shielded close completes when gate opens.
        b06_close_gate.set()
        for _ in range(50):
            if b06.closed and hub._local_asr_model_loaded == "qwen3_asr_17b":
                break
            await asyncio.sleep(0.02)
        assert b06.closed is True
        assert hub._local_asr_model_loaded == "qwen3_asr_17b"
    finally:
        await hub.close()

    # 2. _run_local_asr_loop early failure before audio.ready & runner.close() raising still release.
    class _FakeWs:
        async def send_json(self, _payload: dict[str, Any]) -> None:
            raise RuntimeError("client disconnected before audio.ready")

        async def receive(self) -> dict[str, Any]:
            return {"type": "websocket.disconnect"}

    class _ExplodingRunner:
        def __init__(self, **_kwargs: Any) -> None:
            return None

        async def close(self) -> None:
            raise RuntimeError("runner close exploded")

    app_early = create_ui_app(
        AppSettings(),
        virtual_runtime=True,
        state_dir=tmp_path / "early_state",
        ui_token="tok-early",
        auto_update_background=False,
    )
    hub_early = app_early.state.mysky_ui_hub
    try:
        ctx_early = ui_mod._UiAppContext(
            store=app_early.state.mysky_ui_store,
            hub=hub_early,
            tickets=ui_mod._WsTicketStore(),
            ui_token="tok-early",
            virtual_runtime=True,
            instance_id="test-early",
            dist_dir=tmp_path / "early_dist",
        )
        with monkeypatch.context() as mp:
            mp.setattr(ui_mod, "AudioStreamSession", _ExplodingRunner)
            with pytest.raises(RuntimeError, match="runner close exploded"):
                await ui_mod._run_local_asr_loop(
                    _FakeWs(),  # type: ignore[arg-type]
                    asyncio.Lock(),
                    ctx_early,
                )
        assert hub_early._local_asr_refs == {}
        # Switch off -> cached backend closes cleanly because refs == 0.
        off2 = app_early.state.mysky_ui_store.update(
            UiSettingsPatch(
                expected_revision=app_early.state.mysky_ui_store.get().revision,
                voice_channel="off",
            )
        )
        await hub_early.reconcile_local_asr(off2)
        assert hub_early._local_asr is None
        assert hub_early._retired_local_asrs == {}
    finally:
        await hub_early.close()

    # 3. Single-directory MYSKY_LOCAL_ASR_MODEL_DIR pointing at 0.6B rejects 1.7B over /ws/hud-audio
    #    with audio.error (never audio.ready) and never invokes MLX loader.
    direct_06 = tmp_path / QWEN3_ASR_06B_DIR_NAME
    direct_06.mkdir(parents=True, exist_ok=True)
    for fname in asr_mod.QWEN3_ASR_METADATA_FILES:
        (direct_06 / fname).write_text("{}", encoding="utf-8")
    (direct_06 / "config.json").write_text(
        json.dumps(
            {
                "model_type": "qwen3_asr",
                "quantization": {"bits": 8},
                "thinker_config": {"text_config": {"hidden_size": 1024}},
            }
        ),
        encoding="utf-8",
    )
    hdr = json.dumps({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode("utf-8")
    (direct_06 / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"abcd")
    (direct_06 / "model.safetensors.index.json").write_text(
        json.dumps({"weight_map": {"a": "model.safetensors"}}), encoding="utf-8"
    )

    loaded_paths: list[str] = []
    fake_mods = {
        n: types.ModuleType(n)
        for n in ("mlx_audio", "mlx_audio.stt", "mlx_audio.stt.utils", "mlx", "mlx.core")
    }

    def _record_load(path_str: str) -> object:
        loaded_paths.append(path_str)
        return object()

    ma_utils: Any = fake_mods["mlx_audio.stt.utils"]
    mx_core: Any = fake_mods["mlx.core"]
    ma_utils.load_model = _record_load
    mx_core.synchronize = lambda: None
    with monkeypatch.context() as mp:
        for mod_name, mod_obj in fake_mods.items():
            mp.setitem(sys.modules, mod_name, mod_obj)
        mp.setattr(asr_mod, "is_apple_silicon", lambda: True)
        mp.setattr(ui_mod, "build_local_asr_backend", asr_mod.build_local_asr_backend)
        base_cfg = AppSettings()
        cfg_direct = replace(
            base_cfg,
            audio=replace(
                base_cfg.audio,
                local_asr_model="qwen3_asr_17b",
                local_asr_model_dir=str(direct_06),
            ),
        )
        app_mm = create_ui_app(
            cfg_direct,
            virtual_runtime=True,
            state_dir=tmp_path / "mm_state",
            ui_token="tok-mm",
            auto_update_background=False,
        )
        with TestClient(app_mm) as tc:
            tk = tc.post(
                "/api/ws-ticket",
                headers={UI_TOKEN_HEADER: "tok-mm"},
                json={"scope": "audio"},
            ).json()["ticket"]
            with tc.websocket_connect(
                "/ws/hud-audio?expected_local_asr_model=qwen3_asr_17b",
                subprotocols=[WS_SUBPROTOCOL, f"{WS_TICKET_PREFIX}{tk}"],
            ) as ws:
                msg = ws.receive_json()
                assert msg["type"] == "audio.error"
                assert "不匹配" in msg["detail"]
                assert str(tmp_path) not in msg["detail"]
        assert loaded_paths == []


@pytest.mark.asyncio
async def test_ui_hub_qwen3_worker_thread_serialization_and_inflight_disconnect(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextlib
    import struct
    import sys
    import threading
    import time
    import types

    import mysky.audio.asr as asr_mod
    from mysky.audio import QWEN3_ASR_06B_DIR_NAME, QWEN3_ASR_17B_DIR_NAME
    from mysky.ui_server import UiControlHub, UiSettings, UiSettingsPatch, UiSettingsStore

    def _populate_variant(root: pathlib.Path, dir_name: str, bits: int, hidden: int) -> None:
        target = root / dir_name
        target.mkdir(parents=True, exist_ok=True)
        for fname in asr_mod.QWEN3_ASR_METADATA_FILES:
            (target / fname).write_text("{}", encoding="utf-8")
        (target / "config.json").write_text(
            json.dumps(
                {
                    "model_type": "qwen3_asr",
                    "quantization": {"bits": bits},
                    "thinker_config": {"text_config": {"hidden_size": hidden}},
                }
            ),
            encoding="utf-8",
        )
        hdr = json.dumps({"a": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode(
            "utf-8"
        )
        (target / "model.safetensors").write_bytes(struct.pack("<Q", len(hdr)) + hdr + b"abcd")
        (target / "model.safetensors.index.json").write_text(
            json.dumps({"weight_map": {"a": "model.safetensors"}}),
            encoding="utf-8",
        )

    models_root = tmp_path / "models"
    _populate_variant(models_root, QWEN3_ASR_06B_DIR_NAME, 8, 1024)
    _populate_variant(models_root, QWEN3_ASR_17B_DIR_NAME, 4, 2048)

    # 1. Cold-load & warmup model switch 0.6B -> 1.7B: reconcile returns immediately without
    #    blocking, old worker thread exits before mx.clear_cache() and before 1.7B starts.
    async def _run_race_scenario(scenario: str) -> None:
        trace: list[tuple[str, int, tuple[int, ...]]] = []
        trace_lock = threading.Lock()
        active_bits: set[int] = set()
        old_entered = threading.Event()
        release_old = threading.Event()
        new_warmed = threading.Event()

        def _mark(ev: str, bits: int = 0) -> None:
            with trace_lock:
                if ev.startswith("enter-"):
                    active_bits.add(bits)
                trace.append((ev, bits, tuple(sorted(active_bits))))
                if ev.startswith("exit-"):
                    active_bits.discard(bits)

        class _BoundaryModel:
            def __init__(self, path_str: str) -> None:
                cfg = json.loads((pathlib.Path(path_str) / "config.json").read_text("utf-8"))
                self.bits = int(cfg["quantization"]["bits"])
                if scenario == "loader" and self.bits == 8:
                    _mark("enter-load", 8)
                    old_entered.set()
                    release_old.wait(4.0)
                    _mark("exit-load", 8)

            def generate(self, samples: np.ndarray, **kw: Any) -> str:
                _ = samples, kw
                _mark("enter-warm", self.bits)
                if scenario == "warmup" and self.bits == 8:
                    old_entered.set()
                    release_old.wait(4.0)
                _mark("exit-warm", self.bits)
                if self.bits == 4:
                    new_warmed.set()
                return ""

        fake_mods = {
            n: types.ModuleType(n)
            for n in ("mlx_audio", "mlx_audio.stt", "mlx_audio.stt.utils", "mlx", "mlx.core")
        }
        ma_utils: Any = fake_mods["mlx_audio.stt.utils"]
        mx_core: Any = fake_mods["mlx.core"]
        ma_utils.load_model = _BoundaryModel
        mx_core.synchronize = lambda: _mark("sync")
        mx_core.clear_cache = lambda: _mark("clear")

        with monkeypatch.context() as mp:
            for mod_name, mod_obj in fake_mods.items():
                mp.setitem(sys.modules, mod_name, mod_obj)
            mp.setattr(asr_mod, "is_apple_silicon", lambda: True)
            base_cfg = AppSettings()
            cfg = replace(
                base_cfg,
                audio=replace(base_cfg.audio, local_asr_model_dir=str(models_root)),
            )
            store = UiSettingsStore(tmp_path / f"race_{scenario}", UiSettings())
            hub = UiControlHub(cfg, store, virtual_runtime=True, auto_update_background=False)
            try:
                hub.prewarm_local_asr_background()
                assert await asyncio.to_thread(old_entered.wait, 3.0)
                t_put = time.monotonic()
                updated = store.update(
                    UiSettingsPatch(
                        expected_revision=store.get().revision,
                        local_asr_model="qwen3_asr_17b",
                    )
                )
                await hub.reconcile_local_asr(updated)
                assert time.monotonic() - t_put < 0.2
                # While old 0.6B worker is still blocked, 1.7B must not have started or cleared.
                await asyncio.sleep(0.05)
                assert not new_warmed.is_set()
                release_old.set()
                assert await asyncio.to_thread(new_warmed.wait, 3.0)
                for _ in range(100):
                    if hub._local_asr_model_loaded == "qwen3_asr_17b":
                        break
                    await asyncio.sleep(0.01)
                assert hub._local_asr_model_loaded == "qwen3_asr_17b"
            finally:
                await hub.close()

        has_overlap = any(len(row[2]) > 1 for row in trace)
        clear_while_active = any(row[0] == "clear" and row[2] for row in trace)
        assert not has_overlap, f"Worker overlap in {scenario}: {trace}"
        assert not clear_while_active, f"clear_cache while active in {scenario}: {trace}"
        if scenario == "loader":
            assert not any(row[0] == "enter-warm" and row[1] == 8 for row in trace)

    for race_scenario in ("loader", "warmup"):
        await _run_race_scenario(race_scenario)

    # 2. Mid-decode disconnect + switch 0.6B -> 1.7B waits for decode worker thread exit before
    #    mx.clear_cache() and before 1.7B warmup, and never resurrects _mx_module on closed old.
    decode_active = threading.Event()
    release_decode = threading.Event()
    decode_events: list[tuple[str, bool]] = []

    class _DecodeBoundary:
        def __init__(self, path_str: str) -> None:
            cfg = json.loads((pathlib.Path(path_str) / "config.json").read_text("utf-8"))
            self.bits = int(cfg["quantization"]["bits"])

        def generate(self, samples: np.ndarray, **kw: Any) -> str:
            _ = samples
            if kw.get("max_tokens") == 8:
                decode_events.append((f"warm{self.bits}", decode_active.is_set()))
                return ""
            decode_active.set()
            decode_events.append(("decode-start", True))
            release_decode.wait(4.0)
            decode_active.clear()
            decode_events.append(("decode-end", False))
            return "spoken"

    fake_mods2 = {
        n: types.ModuleType(n)
        for n in ("mlx_audio", "mlx_audio.stt", "mlx_audio.stt.utils", "mlx", "mlx.core")
    }
    ma_utils2: Any = fake_mods2["mlx_audio.stt.utils"]
    mx_core2: Any = fake_mods2["mlx.core"]
    ma_utils2.load_model = _DecodeBoundary
    mx_core2.synchronize = lambda: decode_events.append(("sync", decode_active.is_set()))
    mx_core2.clear_cache = lambda: decode_events.append(("clear", decode_active.is_set()))

    with monkeypatch.context() as mp:
        for mod_name, mod_obj in fake_mods2.items():
            mp.setitem(sys.modules, mod_name, mod_obj)
        mp.setattr(asr_mod, "is_apple_silicon", lambda: True)
        base_cfg = AppSettings()
        cfg = replace(
            base_cfg,
            audio=replace(base_cfg.audio, local_asr_model_dir=str(models_root)),
        )
        store = UiSettingsStore(tmp_path / "inflight_disconnect", UiSettings())
        hub = UiControlHub(cfg, store, virtual_runtime=True, auto_update_background=False)
        try:
            old_backend, active_model = await hub.acquire_local_asr("qwen3_asr_06b")
            assert active_model == "qwen3_asr_06b"
            wave = np.sin(2.0 * np.pi * 440.0 * np.arange(3200) / 16000.0) * 12000.0
            pcm = wave.astype("<i2").tobytes()
            decode_task = asyncio.create_task(old_backend.transcribe(pcm, sample_rate=16000))
            assert await asyncio.to_thread(decode_active.wait, 3.0)

            switched = store.update(
                UiSettingsPatch(
                    expected_revision=store.get().revision,
                    local_asr_model="qwen3_asr_17b",
                )
            )
            await hub.reconcile_local_asr(switched)
            assert hub._pending_local_asr_prewarm is True

            # Simulate abrupt WS disconnect mid-decode: cancel transcribe & release handle.
            decode_task.cancel()
            with contextlib.suppress(asyncio.CancelledError):
                await decode_task
            rel_task = asyncio.create_task(hub.release_local_asr(old_backend))
            await asyncio.sleep(0.05)
            # While decode thread is still blocked, clear_cache & 1.7B warmup must not have run.
            assert ("clear", True) not in decode_events
            assert ("warm4", True) not in decode_events
            assert hub._local_asr_model_loaded is None

            release_decode.set()
            await asyncio.wait_for(rel_task, timeout=3.0)
            for _ in range(100):
                if hub._local_asr_model_loaded == "qwen3_asr_17b":
                    break
                await asyncio.sleep(0.01)
            assert hub._local_asr_model_loaded == "qwen3_asr_17b"
            assert isinstance(old_backend, asr_mod.Qwen3MlxLocalASRBackend)
            assert old_backend._closed is True
            assert old_backend._recognizer is None
            assert old_backend._mx_module is None
            assert not any(t.is_alive() for t in old_backend._executor._threads)
        finally:
            await hub.close()

    assert ("warm4", True) not in decode_events
    assert ("clear", True) not in decode_events


def test_ui_server_voice_models_api_auth_download_cancel_delete_and_guards(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify /api/audio/models* auth, download progress/409/400, cancel cleanup, cache unload & active-session 409."""
    import importlib.util
    import io
    import tarfile
    import threading
    import time
    from dataclasses import replace

    from mysky.audio import (
        GTCRN_DENOISER_FILENAME,
        GTCRN_DENOISER_URL,
        QWEN3_ASR_06B_ONNX_DIR_NAME,
        QWEN3_ASR_06B_ONNX_URL,
        SILERO_VAD_FILENAME,
        SILERO_VAD_URL,
        ASRBackend,
    )
    from mysky.audio import asr as asr_mod
    from mysky.audio import enhancer as enh_mod
    from mysky.ui_server import UiControlHub, UiSettings

    def _varint(val: int) -> bytes:
        out = bytearray()
        while True:
            b = val & 0x7F
            val >>= 7
            if val:
                out.append(b | 0x80)
            else:
                out.append(b)
                return bytes(out)

    def _ld(fnum: int, payload: bytes) -> bytes:
        return _varint((fnum << 3) | 2) + _varint(len(payload)) + payload

    model_raw = b"\x08\x08" + _ld(7, _ld(5, _ld(9, b"\x00" * 1_050_000))) + _ld(8, b"\x10\x0d")
    tar_buf = io.BytesIO()
    with tarfile.open(fileobj=tar_buf, mode="w:bz2") as tf:
        for name, raw in (
            (f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/conv_frontend.onnx", model_raw),
            (f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/encoder.int8.onnx", model_raw),
            (f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/decoder.int8.onnx", model_raw),
            (f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/tokenizer/vocab.json", b'{"a": 0}'),
            (f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/tokenizer/merges.txt", b"a b\n"),
            (f"{QWEN3_ASR_06B_ONNX_DIR_NAME}/tokenizer/tokenizer_config.json", b"{}"),
        ):
            info = tarfile.TarInfo(name=name)
            info.size = len(raw)
            tf.addfile(info, io.BytesIO(raw))
    onnx_tar = tar_buf.getvalue()

    models_dir = tmp_path / "models"
    models_dir.mkdir()
    download_started = threading.Event()
    allow_finish = threading.Event()

    def _slow_fake_download(url: str, dest: pathlib.Path) -> None:
        if url == QWEN3_ASR_06B_ONNX_URL:
            download_started.set()
            assert allow_finish.wait(timeout=5.0)
            dest.write_bytes(onnx_tar)
        elif url == SILERO_VAD_URL:
            dest.write_bytes(b"v" * 120_000)
        elif url == GTCRN_DENOISER_URL:
            dest.write_bytes(b"g" * 60_000)
        else:
            raise AssertionError(f"Unexpected download URL: {url}")

    # Legacy UiSettings(local_asr_model="firered_asr2") migrates cleanly to active default.
    assert UiSettings(local_asr_model="firered_asr2").local_asr_model == "qwen3_asr_06b"  # type: ignore[arg-type]

    token = "voice-mgr-test-token"
    hdrs = {UI_TOKEN_HEADER: token}
    base_cfg = AppSettings()
    cfg = replace(
        base_cfg,
        audio=replace(base_cfg.audio, local_asr_model_dir=str(models_dir)),
    )

    with monkeypatch.context() as mp:
        mp.setattr(asr_mod, "is_apple_silicon", lambda: False)
        mp.setattr(enh_mod, "is_apple_silicon", lambda: False)
        mp.setattr(
            importlib.util,
            "find_spec",
            lambda name: object() if name == "sherpa_onnx" else None,
        )

        app = create_ui_app(
            cfg,
            virtual_runtime=True,
            state_dir=tmp_path / "state",
            ui_token=token,
            auto_update_background=False,
            voice_model_download_fn=_slow_fake_download,
        )
        hub: UiControlHub = app.state.mysky_ui_hub

        with TestClient(app) as tc:
            # 1. Auth enforcement across all 4 endpoints.
            assert tc.get("/api/audio/models").status_code == 401
            assert (
                tc.post(
                    "/api/audio/models/download", json={"asr_model": "qwen3_asr_06b"}
                ).status_code
                == 401
            )
            assert tc.post("/api/audio/models/cancel").status_code == 401
            assert tc.delete("/api/audio/models/qwen3_asr_06b").status_code == 401

            # 2. Initial inventory exposes only active models (no retired firered_asr2).
            init_resp = tc.get("/api/audio/models", headers=hdrs)
            assert init_resp.status_code == 200
            init_data = init_resp.json()
            assert init_data["ok"] is True
            assert init_data["download"]["state"] == "idle"
            by_id = {m["id"]: m for m in init_data["models"]}
            assert set(by_id) == {"qwen3_asr_06b", "qwen3_asr_17b"}
            assert by_id["qwen3_asr_06b"]["installed"] is False
            assert by_id["qwen3_asr_17b"]["installable"] is False

            # 3. 400 validation errors: invalid/retired model, invalid source, unsupported platform 1.7B.
            for bad_id in ("bad_model", "firered_asr2"):
                assert (
                    tc.post(
                        "/api/audio/models/download",
                        headers=hdrs,
                        json={"asr_model": bad_id},
                    ).status_code
                    == 400
                )
            assert (
                tc.post(
                    "/api/audio/models/download",
                    headers=hdrs,
                    json={"asr_model": "qwen3_asr_06b", "source": "invalid_src"},
                ).status_code
                == 400
            )
            r_unsup = tc.post(
                "/api/audio/models/download",
                headers=hdrs,
                json={"asr_model": "qwen3_asr_17b"},
            )
            assert r_unsup.status_code == 400
            detail_17 = r_unsup.json()["detail"]
            assert "Apple Silicon" in detail_17 and "Qwen3-ASR-0.6B" in detail_17
            assert "local-asr-torch" not in detail_17
            assert tc.get("/api/audio/models", headers=hdrs).json()["download"]["state"] == "idle"

            # 4. Start download, verify 409 concurrent conflict & 409 delete-while-downloading, then cancel & clean.
            r_start = tc.post(
                "/api/audio/models/download",
                headers=hdrs,
                json={"asr_model": "qwen3_asr_06b"},
            )
            assert r_start.status_code == 200
            assert download_started.wait(timeout=3.0)

            r_conflict = tc.post(
                "/api/audio/models/download",
                headers=hdrs,
                json={"asr_model": "qwen3_asr_06b"},
            )
            assert r_conflict.status_code == 409

            r_del_while_dl = tc.delete("/api/audio/models/qwen3_asr_06b", headers=hdrs)
            assert r_del_while_dl.status_code == 409

            r_cancel = tc.post("/api/audio/models/cancel", headers=hdrs)
            assert r_cancel.status_code == 200
            assert r_cancel.json()["cancelling"] is True
            allow_finish.set()

            final_cancel_state = ""
            for _ in range(100):
                st = tc.get("/api/audio/models", headers=hdrs).json()["download"]["state"]
                final_cancel_state = st
                if st == "cancelled":
                    break
                time.sleep(0.02)
            assert final_cancel_state == "cancelled"
            assert [p for p in models_dir.iterdir() if p.name.startswith(".")] == []
            assert not (models_dir / QWEN3_ASR_06B_ONNX_DIR_NAME).exists()

            # Idempotent cancel when idle/terminal.
            r_cancel_idle = tc.post("/api/audio/models/cancel", headers=hdrs)
            assert r_cancel_idle.status_code == 200
            assert r_cancel_idle.json()["cancelling"] is False

            # 5. Full successful download.
            download_started.clear()
            allow_finish.set()
            r_start2 = tc.post(
                "/api/audio/models/download",
                headers=hdrs,
                json={"asr_model": "qwen3_asr_06b"},
            )
            assert r_start2.status_code == 200
            done_overview: dict[str, Any] = {}
            for _ in range(150):
                done_overview = tc.get("/api/audio/models", headers=hdrs).json()
                if done_overview["download"]["state"] == "completed":
                    break
                time.sleep(0.02)
            assert done_overview["download"]["state"] == "completed"
            # Re-fetch after terminal state to avoid reading pre-publish inventory from the polling tick.
            done_overview = tc.get("/api/audio/models", headers=hdrs).json()
            assert done_overview["download"]["state"] == "completed"
            by_id_done = {m["id"]: m for m in done_overview["models"]}
            assert by_id_done["qwen3_asr_06b"]["installed"] is True
            assert by_id_done["qwen3_asr_06b"]["bytes_on_disk"] > 1_000_000
            assert done_overview["silero_vad_ready"] is True
            assert done_overview["gtcrn_denoiser_ready"] is True

            # 6. DELETE rejects invalid model (400) and rejects when active audio session uses model (409).
            assert tc.delete("/api/audio/models/not_a_model", headers=hdrs).status_code == 400
            assert tc.delete("/api/audio/models/firered_asr2", headers=hdrs).status_code == 400
            hub.register_active_audio_session("as-live-1", "qwen3_asr_06b")
            try:
                r_in_use = tc.delete("/api/audio/models/qwen3_asr_06b", headers=hdrs)
                assert r_in_use.status_code == 409
                assert "关闭语音" in r_in_use.json()["detail"]
            finally:
                hub.unregister_active_audio_session("as-live-1")

            # 7. DELETE unloads cached ASR backend handle before removing disk dir, and keeps VAD/GTCRN.
            class _TrackedAsr(ASRBackend):
                def __init__(self) -> None:
                    self.closed = False

                async def transcribe(self, pcm16: bytes, sample_rate: int = 16000) -> str:
                    _ = pcm16, sample_rate
                    return ""

                async def close(self) -> None:
                    self.closed = True

            cached_backend = _TrackedAsr()
            hub._local_asr = cached_backend
            hub._local_asr_model_loaded = "qwen3_asr_06b"

            r_del = tc.delete("/api/audio/models/qwen3_asr_06b", headers=hdrs)
            assert r_del.status_code == 200
            del_data = r_del.json()
            assert cached_backend.closed is True
            assert hub._local_asr is None
            assert hub._local_asr_model_loaded is None
            assert del_data["deleted"] is True
            assert del_data["freed_bytes"] > 1_000_000
            assert del_data["silero_vad_ready"] is True
            assert del_data["gtcrn_denoiser_ready"] is True
            assert (models_dir / SILERO_VAD_FILENAME).is_file()
            assert (models_dir / GTCRN_DENOISER_FILENAME).is_file()
            assert not (models_dir / QWEN3_ASR_06B_ONNX_DIR_NAME).exists()
            assert {m["id"]: m["installed"] for m in del_data["models"]}["qwen3_asr_06b"] is False

        # 8. Lifespan shutdown cancels an active download cleanly and leaves zero temp files.
        shutdown_started = threading.Event()
        shutdown_models_dir = tmp_path / "models_shutdown"
        shutdown_models_dir.mkdir()

        def _blocking_download(url: str, dest: pathlib.Path) -> None:
            _ = url
            dest.write_bytes(b"partial")
            shutdown_started.set()
            # Wait briefly so hub.close() triggers cancel_event while this file is in flight.
            time.sleep(0.4)

        cfg_sd = replace(
            base_cfg,
            audio=replace(base_cfg.audio, local_asr_model_dir=str(shutdown_models_dir)),
        )
        app_sd = create_ui_app(
            cfg_sd,
            virtual_runtime=True,
            state_dir=tmp_path / "state_sd",
            ui_token=token,
            auto_update_background=False,
            voice_model_download_fn=_blocking_download,
        )
        with TestClient(app_sd) as tc_sd:
            r_sd = tc_sd.post(
                "/api/audio/models/download",
                headers=hdrs,
                json={"asr_model": "qwen3_asr_06b"},
            )
            assert r_sd.status_code == 200
            assert shutdown_started.wait(timeout=3.0)
        # After exiting lifespan context, hub.close() must have cancelled & joined the worker.
        assert app_sd.state.mysky_ui_hub.voice_model_download_snapshot()["state"] == "cancelled"
        assert [p for p in shutdown_models_dir.iterdir() if p.name.startswith(".")] == []


def test_ui_server_voice_models_rev2_stalled_cancel_symlink_lock409_status_and_error_scope(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Rev 2 fixes: fast stalled-stream cancel & immediate mirror switch, symlink 400, lock 409, status flag, error scoping."""
    import asyncio
    import contextlib
    import importlib.util
    import threading
    import time
    from collections.abc import AsyncIterator
    from dataclasses import replace

    from mysky.audio import QWEN3_ASR_17B_DIR_NAME
    from mysky.audio import asr as asr_mod
    from mysky.audio import enhancer as enh_mod
    from mysky.audio import models as models_mod
    from mysky.ui_server import UiControlHub

    token = "voice-rev2-token"
    hdrs = {UI_TOKEN_HEADER: token}
    base_cfg = AppSettings()

    # 1. Stalled AsyncClient stream: status exposes voice_model_downloading, cancel completes in < 1s,
    #    immediate retry with modelscope does NOT 409, and shutdown cleans up with zero residue.
    stalled_entered = threading.Event()
    seen_urls: list[str] = []

    class _StalledResp:
        def __init__(self) -> None:
            self.status_code = 200
            self.url = type("_Url", (), {"scheme": "https"})()
            self.headers = {"content-length": "5242880"}

        def raise_for_status(self) -> None:
            return None

        async def aiter_bytes(self, chunk_size: int = 65536) -> AsyncIterator[bytes]:
            _ = chunk_size
            yield b"partial-data"
            stalled_entered.set()
            await asyncio.sleep(60.0)

        async def __aenter__(self) -> _StalledResp:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

    class _StalledClient:
        def __init__(self, **kwargs: object) -> None:
            _ = kwargs

        async def __aenter__(self) -> _StalledClient:
            return self

        async def __aexit__(self, *args: object) -> None:
            return None

        def stream(self, method: str, url: str) -> _StalledResp:
            _ = method
            seen_urls.append(url)
            return _StalledResp()

    models_dir = tmp_path / "models_stalled"
    models_dir.mkdir()
    cfg_stalled = replace(
        base_cfg,
        audio=replace(base_cfg.audio, local_asr_model_dir=str(models_dir)),
    )
    with monkeypatch.context() as mp:
        mp.setattr(asr_mod, "is_apple_silicon", lambda: True)
        mp.setattr(enh_mod, "is_apple_silicon", lambda: True)
        mp.setattr(models_mod.httpx, "AsyncClient", _StalledClient)
        app = create_ui_app(
            cfg_stalled,
            virtual_runtime=True,
            state_dir=tmp_path / "state_stalled",
            ui_token=token,
            auto_update_background=False,
        )
        with TestClient(app) as tc:
            assert tc.get("/api/status", headers=hdrs).json()["voice_model_downloading"] is False

            r1 = tc.post(
                "/api/audio/models/download",
                headers=hdrs,
                json={"asr_model": "qwen3_asr_06b", "source": "huggingface"},
            )
            assert r1.status_code == 200
            assert stalled_entered.wait(timeout=3.0)
            assert tc.get("/api/status", headers=hdrs).json()["voice_model_downloading"] is True

            # POST /api/update/apply must be rejected with 409 while voice download is active.
            r_upd_busy = tc.post("/api/update/apply", headers=hdrs)
            assert r_upd_busy.status_code == 409
            assert "语音模型" in r_upd_busy.json()["detail"]

            t0 = time.monotonic()
            rc = tc.post("/api/audio/models/cancel", headers=hdrs)
            assert rc.status_code == 200
            for _ in range(100):
                if (
                    tc.get("/api/audio/models", headers=hdrs).json()["download"]["state"]
                    == "cancelled"
                ):
                    break
                time.sleep(0.02)
            assert time.monotonic() - t0 < 1.5
            assert (
                tc.get("/api/audio/models", headers=hdrs).json()["download"]["state"] == "cancelled"
            )
            assert tc.get("/api/status", headers=hdrs).json()["voice_model_downloading"] is False
            assert [p for p in models_dir.iterdir() if p.name.startswith(".")] == []

            # Immediately switching to modelscope must succeed (no 409 stuck worker).
            stalled_entered.clear()
            r2 = tc.post(
                "/api/audio/models/download",
                headers=hdrs,
                json={"asr_model": "qwen3_asr_06b", "source": "modelscope"},
            )
            assert r2.status_code == 200
            assert stalled_entered.wait(timeout=3.0)
            assert any("modelscope.cn" in u for u in seen_urls)
        # Exiting lifespan while stalled must actively abort & leave zero temp residue.
        assert app.state.mysky_ui_hub.voice_model_download_snapshot()["state"] == "cancelled"
        assert [p for p in models_dir.iterdir() if p.name.startswith(".")] == []

    # 2. Symlinked models_dir returns installable=False and POST download returns 400 with zero writes.
    real_target = tmp_path / "real_target_dir"
    real_target.mkdir()
    marker = real_target / "marker.txt"
    marker.write_text("do-not-touch", encoding="utf-8")
    sym_root = tmp_path / "symlink_models_root"
    sym_created = False
    with contextlib.suppress(OSError):
        sym_root.symlink_to(real_target, target_is_directory=True)
        sym_created = sym_root.is_symlink()
    if sym_created:
        cfg_sym = replace(
            base_cfg,
            audio=replace(base_cfg.audio, local_asr_model_dir=str(sym_root)),
        )
        app_sym = create_ui_app(
            cfg_sym,
            virtual_runtime=True,
            state_dir=tmp_path / "state_sym",
            ui_token=token,
            auto_update_background=False,
        )
        with TestClient(app_sym) as tc_sym:
            inv_sym = tc_sym.get("/api/audio/models", headers=hdrs).json()
            assert all(m["installable"] is False for m in inv_sym["models"])
            r_sym = tc_sym.post(
                "/api/audio/models/download",
                headers=hdrs,
                json={"asr_model": "qwen3_asr_06b"},
            )
            assert r_sym.status_code == 400
            assert "符号链接" in r_sym.json()["detail"]
            assert marker.read_text(encoding="utf-8") == "do-not-touch"
            assert list(real_target.iterdir()) == [marker]

    # 3. DELETE lock contention (BlockingIOError) returns 409 (not 500), and deleting a non-selected
    #    model preserves the selected model's _local_asr_load_error.
    lock_dir = tmp_path / "models_lock"
    (lock_dir / QWEN3_ASR_17B_DIR_NAME).mkdir(parents=True)
    (lock_dir / QWEN3_ASR_17B_DIR_NAME / "dummy.bin").write_bytes(b"abc")
    cfg_lock = replace(
        base_cfg,
        audio=replace(
            base_cfg.audio,
            local_asr_model="qwen3_asr_06b",
            local_asr_model_dir=str(lock_dir),
        ),
    )
    with monkeypatch.context() as mp:
        mp.setattr(asr_mod, "is_apple_silicon", lambda: False)
        mp.setattr(enh_mod, "is_apple_silicon", lambda: False)
        mp.setattr(importlib.util, "find_spec", lambda _name: None)
        app_lock = create_ui_app(
            cfg_lock,
            virtual_runtime=True,
            state_dir=tmp_path / "state_lock",
            ui_token=token,
            auto_update_background=False,
        )
        hub_lock: UiControlHub = app_lock.state.mysky_ui_hub
        hub_lock._local_asr_load_error = (("fp",), "本机 Qwen3 加载错误应保留")
        with TestClient(app_lock) as tc_lock:

            @contextlib.contextmanager
            def _busy_lock(*_args: object, **_kwargs: object) -> Any:
                raise BlockingIOError("busy")
                yield

            with mp.context() as mp2:
                mp2.setattr(models_mod, "_target_install_lock", _busy_lock)
                r_busy = tc_lock.delete("/api/audio/models/qwen3_asr_17b", headers=hdrs)
                assert r_busy.status_code == 409
                assert "占用" in r_busy.json()["detail"]

            # Delete non-selected qwen3_asr_17b cleanly; selected qwen3_asr_06b load error must stay intact.
            r_ok_del = tc_lock.delete("/api/audio/models/qwen3_asr_17b", headers=hdrs)
            assert r_ok_del.status_code == 200
            assert r_ok_del.json()["deleted"] is True
            assert hub_lock._local_asr_load_error == (("fp",), "本机 Qwen3 加载错误应保留")


async def test_ui_hangup_outcome_reports_cancelled_not_done() -> None:
    from types import SimpleNamespace

    from mysky.client.controller import ControllerRunSummary
    from mysky.ui_server import UiControlHub, _classify_end_reason_code

    events: list[dict[str, Any]] = []

    async def _broadcast(msg: dict[str, Any]) -> None:
        events.append(msg)

    summary = ControllerRunSummary(
        goal="发送邮件",
        completed=False,
        steps=1,
        revision=1,
        reason="skydive_hangup",
    )
    await UiControlHub._broadcast_run_outcome(
        SimpleNamespace(broadcast=_broadcast),  # type: ignore[arg-type]
        summary,
        ["prior ask should not override hangup"],
    )
    assert len(events) == 1
    assert events[0]["kind"] == "info"
    assert events[0]["ok"] is False
    assert (
        _classify_end_reason_code(completed=False, has_ask=True, raw_reason="skydive_hangup")
        == "cancelled"
    )


@pytest.mark.asyncio
async def test_p0_overlapping_utt_steer_keeps_barge_in_and_natural_completion_preserves_followup(
    tmp_path: pathlib.Path,
) -> None:
    """Single-source _audio_utterances: scoped barge-in keepalive, atomic partial_steer rebind, and voice stop_epoch/origin guards."""
    from mysky.audio.asr import ASRBackend
    from mysky.config import GatewaySettings, SafetySettings
    from mysky.providers import PlannerResult, TurnContext, VisionPlanner
    from mysky.ui_server import (
        UiControlHub,
        _run_local_asr_loop,
        _UiAppContext,
        _WsTicketStore,
    )

    # Part A: Live gateway + controller + UiControlHub verifying:
    # 1) overlapping utt=1 steer while utt=2 is open for SAME (run_id, stop_epoch) keeps barge_in;
    # 2) stale open utt=2 from a stopped/prior run NEVER pauses manual steer on a newer run (P1-3);
    # 3) voice-originated start_goal / steer_goal carrying old stop_epoch are rejected (P1-2).
    turn_calls: list[tuple[int, str]] = []
    first_step_done = asyncio.Event()
    utt1_steered_seen = asyncio.Event()
    second_run_started = asyncio.Event()

    class _OverlapPlanner(VisionPlanner):
        model_name = "overlap-test"

        async def plan(self, ctx: TurnContext) -> PlannerResult:
            turn_calls.append((len(turn_calls) + 1, ctx.goal))
            if "独立新任务" in ctx.goal:
                second_run_started.set()
                if "换成整理表格" in ctx.goal:
                    act = DesktopAction(kind=ActionKind.DONE, reason="skydive_stop")
                else:
                    act = DesktopAction(
                        kind=ActionKind.CLICK, target=NormCoord(400, 400), label="note"
                    )
            elif "utt2" in ctx.goal:
                act = DesktopAction(kind=ActionKind.DONE, reason="skydive_stop")
            elif "utt1" in ctx.goal:
                utt1_steered_seen.set()
                act = DesktopAction(kind=ActionKind.DONE, reason="skydive_stop")
            else:
                first_step_done.set()
                act = DesktopAction(kind=ActionKind.CLICK, target=NormCoord(500, 500), label="btn")
            return PlannerResult(action=act, latency_ms=1.0, model=self.model_name)

    gw_app = create_gateway_app(
        AppSettings(gateway=GatewaySettings(max_fps=15.0)),
        planner=_OverlapPlanner(),
    )
    gw_srv = uvicorn.Server(uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error"))
    gw_task = asyncio.create_task(gw_srv.serve())
    while not gw_srv.started:
        await asyncio.sleep(0.01)
    gw_port = gw_srv.servers[0].sockets[0].getsockname()[1]

    try:
        cfg_a = AppSettings(
            gateway=GatewaySettings(max_fps=15.0),
            safety=SafetySettings(mode="autonomous", max_steps=6),
            gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
        )
        store_a = UiSettingsStore(tmp_path / "overlap_a", UiSettings.from_app_settings(cfg_a))
        hub_a = UiControlHub(cfg_a, store_a, virtual_runtime=True, auto_update_background=False)
        try:
            assert await hub_a.start_goal("initial goal") is True
            await asyncio.wait_for(first_step_done.wait(), timeout=3.0)
            assert hub_a.active_run_id() == 1
            assert hub_a.last_completed_run_id() is None

            # utt=2 opens while run 1 is running -> barge_in active, open utterance tracked.
            hub_a.record_audio_utterance_event("as-1", 2, is_open=True)
            assert hub_a.has_open_audio_utterance() is True
            assert await hub_a.barge_in() is True
            assert hub_a.status_dict()["barge_in"] is True

            # Late utt=1 final sends steer_goal while utt=2 is STILL open for same (run 1, epoch 0):
            # must NOT clear barge_in or let run 1 exit early on skydive_stop!
            assert (
                await hub_a.steer_goal(
                    "utt1",
                    expected_stop_epoch=0,
                    utterance_id="1",
                    audio_session_id="as-1",
                    origin_run_id=1,
                )
                is True
            )
            assert hub_a.status_dict()["barge_in"] is True
            await asyncio.sleep(0.15)
            assert hub_a.active_run_id() == 1
            assert hub_a.status_dict()["barge_in"] is True
            assert not utt1_steered_seen.is_set()

            # utt=2 finishes speaking -> closes open utterance and steers -> clears barge_in -> completes!
            hub_a.record_audio_utterance_event("as-1", 2, is_open=False)
            assert hub_a.has_open_audio_utterance() is False
            assert (
                await hub_a.steer_goal(
                    "utt2",
                    expected_stop_epoch=0,
                    utterance_id="2",
                    audio_session_id="as-1",
                    origin_run_id=1,
                )
                is True
            )
            assert hub_a.status_dict()["barge_in"] is False

            for _ in range(100):
                if hub_a.active_run_id() is None:
                    break
                await asyncio.sleep(0.02)
            assert hub_a.active_run_id() is None
            assert hub_a.last_completed_run_id() == 1
            assert hub_a.status_dict()["last_completed_run_id"] == 1
            assert any("utt1" in g and "utt2" in g for _, g in turn_calls)

            # P1-3 + P1-2: Open stale utt=3 from epoch 0, then POST /api/stop (epoch -> 1).
            hub_a.record_audio_utterance_event("as-1", 3, is_open=True)
            assert await hub_a.stop_goal("manual_stop") is False
            assert hub_a.stop_epoch == 1
            assert hub_a.last_completed_run_id() is None
            assert hub_a.status_dict()["last_completed_run_id"] is None

            # In-flight voice task.start / task.steer from old epoch 0 MUST be rejected (P1-2)!
            assert (
                await hub_a.start_goal(
                    "stale voice start",
                    expected_stop_epoch=0,
                    utterance_id="3",
                    audio_session_id="as-1",
                )
                is False
            )
            assert (
                await hub_a.steer_goal(
                    "stale voice steer",
                    expected_stop_epoch=0,
                    utterance_id="3",
                    audio_session_id="as-1",
                )
                is False
            )
            assert hub_a.active_run_id() is None

            # Start an independent manual task in epoch 1 while old utt=3 is STILL open:
            # 1) Stale barge_in / hold_barge_in carrying old origin_run_id=1 or stop_epoch=0 MUST be rejected (Rev 3 P1-2)!
            # 2) Stale late steer_goal carrying origin_run_id=1 after mic-off cleared _audio_utterances MUST be rejected (Rev 3 P1-1)!
            # 3) Manual steer MUST NOT be paused by stale utt=3 and MUST finish immediately (P1-3)!
            assert await hub_a.start_goal("独立新任务整理笔记") is True
            await asyncio.wait_for(second_run_started.wait(), timeout=3.0)
            new_rid = hub_a.active_run_id()
            assert new_rid is not None and new_rid >= 2
            assert hub_a.has_open_audio_utterance() is False
            assert (
                await hub_a.barge_in(
                    expected_stop_epoch=0,
                    utterance_id="3",
                    audio_session_id="as-1",
                    origin_run_id=1,
                )
                is False
            )
            assert (
                await hub_a.barge_in(
                    expected_stop_epoch=1,
                    origin_run_id=1,
                )
                is False
            )
            assert hub_a.status_dict()["barge_in"] is False
            # Simulate mic-off clearing the audio session table while run 2 is active (tailOff):
            hub_a.clear_audio_utterances("as-1")
            assert (
                await hub_a.steer_goal(
                    "然后发送草稿给同事",
                    expected_stop_epoch=1,
                    utterance_id="2",
                    audio_session_id="as-1",
                    origin_run_id=1,
                )
                is False
            )
            assert (
                await hub_a.hold_barge_in(
                    run_id=new_rid,
                    reason="speech",
                    require_run_id=True,
                    expected_stop_epoch=1,
                    origin_run_id=1,
                )
                is False
            )
            assert await hub_a.steer_goal("换成整理表格") is True
            assert hub_a.status_dict()["barge_in"] is False
            for _ in range(100):
                if hub_a.active_run_id() is None:
                    break
                await asyncio.sleep(0.02)
            assert hub_a.active_run_id() is None
            assert hub_a.last_completed_run_id() == new_rid
            # Legitimate mic-off natural-completion handoff (table cleared, idle, origin == last_completed_run_id) stays valid:
            assert (
                hub_a._is_voice_command_stale(
                    expected_stop_epoch=1,
                    utterance_id="9",
                    audio_session_id="as-closed",
                    origin_run_id=new_rid,
                )
                is False
            )
        finally:
            await hub_a.close()
    finally:
        gw_srv.should_exit = True
        await gw_task

    # Part B: Local /ws/hud-audio single-source scenarios:
    # - natural_complete: utt=2 after run 1 natural completion preserves true origin_run_id=1, stop_epoch=0, and text;
    # - natural_partial_steer: partial_steer starts streaming_init run 2 & atomically rebinds rec.origin_run_id=2;
    # - foreign_after_short_partial: short partial while idle does NOT clear origin_run_id=1 -> external run 2 blocks final;
    # - streaming_init_failed_after_rebind: partial_steer binds run 2 -> run 2 fails -> utt=2 final blocked (no run 3!);
    # - failed_run / stop_goal / new_run controls + failed_run residual partial_steer rejected (Neon P1-1(c)).
    t = np.arange(int(16000 * 0.50), dtype=np.float32) / 16000.0
    pcm_speech = (
        np.clip(0.30 * np.sin(2.0 * np.pi * 440.0 * t) * 32767.0, -32768, 32767)
        .astype(np.int16)
        .tobytes()
    )

    class _ControlledAsr(ASRBackend):
        def __init__(self, reply: str = "然后提这个 issue") -> None:
            self.final_started = asyncio.Event()
            self.release_final = asyncio.Event()
            self.reply = reply

        async def transcribe(self, pcm16: bytes, *, sample_rate: int = 16000) -> str:
            _ = (pcm16, sample_rate)
            self.final_started.set()
            await self.release_final.wait()
            return self.reply

    async def _run_single_case(mode: str) -> list[dict[str, Any]]:
        asr = _ControlledAsr(
            reply="然后" if mode == "foreign_after_short_partial" else "然后提这个 issue"
        )
        cfg = AppSettings()
        store = UiSettingsStore(tmp_path / f"case_{mode}", UiSettings.from_app_settings(cfg))
        hub = UiControlHub(
            cfg, store, virtual_runtime=True, local_asr=asr, auto_update_background=False
        )
        ctx = _UiAppContext(
            store=store,
            hub=hub,
            tickets=_WsTicketStore(),
            ui_token=f"tok-{mode}",
            instance_id=f"inst-{mode}",
            virtual_runtime=True,
            dist_dir=tmp_path / "dist",
        )
        in_q: asyncio.Queue[dict[str, Any]] = asyncio.Queue()
        sent: list[dict[str, Any]] = []
        partial_ev = asyncio.Event()
        final_ev = asyncio.Event()

        class _QueueWs:
            async def receive(self) -> dict[str, Any]:
                return await in_q.get()

            async def send_json(self, payload: dict[str, Any]) -> None:
                sent.append(payload)
                if payload.get("type") == "transcript.partial":
                    partial_ev.set()
                elif payload.get("type") == "transcript.final":
                    final_ev.set()

        # Simulate active run 1 when utt begins.
        hub._run_id = 1
        hub._state = "running"
        session_id = f"as-{mode}"
        loop_task = asyncio.create_task(
            _run_local_asr_loop(
                _QueueWs(),  # type: ignore[arg-type]
                asyncio.Lock(),
                ctx,
                audio_session_id=session_id,
            )
        )
        partial_ms = (
            250
            if mode
            in {
                "foreign_after_short_partial",
                "natural_partial_steer",
                "streaming_init_failed_after_rebind",
            }
            else 0
        )
        await in_q.put(
            {
                "type": "websocket.receive",
                "text": json.dumps(
                    {"type": "state", "active": True, "partial_interval_ms": partial_ms}
                ),
            }
        )
        await in_q.put({"type": "websocket.receive", "bytes": pcm_speech})

        if mode == "foreign_after_short_partial":
            # Astra P1-1 (`foreign`): short partial after natural completion MUST NOT erase origin_run_id=1.
            await asyncio.wait_for(asr.final_started.wait(), timeout=2.0)
            await hub._finalize_worker_run(1, completed=True)
            asr.release_final.set()
            await asyncio.wait_for(partial_ev.wait(), timeout=2.0)
            p_msg = next(m for m in sent if m.get("type") == "transcript.partial")
            assert p_msg["origin_run_id"] == 1
            assert p_msg["stop_epoch"] == 0
            # External manual run 2 starts -> utt's final MUST be suppressed as stale!
            hub._invalidate_active_sync(release_task_lock=False)
            hub._state = "running"
            assert hub.active_run_id() == 2
            asr.reply = "然后发送草稿给同事"
            await in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "flush"})})
            await asyncio.wait_for(final_ev.wait(), timeout=2.0)
            await in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(loop_task, timeout=2.0)
            await hub.close()
            return [m for m in sent if m.get("type") == "transcript.final"]

        if mode in {"natural_partial_steer", "streaming_init_failed_after_rebind"}:
            await asyncio.wait_for(asr.final_started.wait(), timeout=2.0)
            await hub._finalize_worker_run(1, completed=True)
            asr.release_final.set()
            await asyncio.wait_for(partial_ev.wait(), timeout=2.0)
            # partial_steer creates streaming_init run 2 and atomically rebinds ONLY this utterance to run 2.
            assert (
                await hub.partial_steer(
                    "然后提这个 issue",
                    utterance_id="1",
                    stop_epoch=0,
                    audio_session_id=session_id,
                )
                is True
            )
            assert hub.active_run_id() == 2
            found_after = hub.lookup_audio_utterance("1", audio_session_id=session_id)
            assert found_after is not None and found_after[1].origin_run_id == 2
            if mode == "streaming_init_failed_after_rebind":
                # Simulate takeover/hangup ending run 2 with completed=False -> final MUST be suppressed!
                await hub._finalize_worker_run(2, completed=False)
                assert hub.active_run_id() is None
                assert hub.last_completed_run_id() is None
            await in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "flush"})})
            await asyncio.wait_for(final_ev.wait(), timeout=2.0)
            await in_q.put({"type": "websocket.disconnect"})
            await asyncio.wait_for(loop_task, timeout=2.0)
            await hub.close()
            return [m for m in sent if m.get("type") == "transcript.final"]

        await in_q.put({"type": "websocket.receive", "text": json.dumps({"type": "flush"})})
        await asyncio.wait_for(asr.final_started.wait(), timeout=2.0)

        if mode == "natural_complete":
            await hub._finalize_worker_run(1, completed=True)
            assert hub.active_run_id() is None
            assert hub.last_completed_run_id() == 1
        elif mode == "failed_run":
            await hub._finalize_worker_run(1, completed=False)
            assert hub.active_run_id() is None
            assert hub.last_completed_run_id() is None
            # Neon P1-1(c): residual partial_steer from failed run 1 MUST be rejected!
            assert (
                await hub.partial_steer(
                    "再打开浏览器",
                    utterance_id="1",
                    stop_epoch=0,
                    audio_session_id=session_id,
                )
                is False
            )
            assert hub.active_run_id() is None
        elif mode == "stop_goal":
            await hub._finalize_worker_run(1, completed=True)
            await hub.stop_goal("emergency_stop")
            assert hub.last_completed_run_id() is None
        elif mode == "new_run":
            await hub._finalize_worker_run(1, completed=True)
            hub._invalidate_active_sync(release_task_lock=False)
            hub._state = "running"
            assert hub.active_run_id() == 2
            assert hub.last_completed_run_id() is None
            # Residual partial_steer from run 1 MUST NOT inject into foreign run 2!
            assert (
                await hub.partial_steer(
                    "再打开浏览器",
                    utterance_id="1",
                    stop_epoch=0,
                    audio_session_id=session_id,
                )
                is False
            )

        asr.release_final.set()
        await asyncio.wait_for(final_ev.wait(), timeout=2.0)
        await in_q.put({"type": "websocket.disconnect"})
        await asyncio.wait_for(loop_task, timeout=2.0)
        await hub.close()
        return [m for m in sent if m.get("type") == "transcript.final"]

    # Positive 1: natural completion idle handoff -> keeps true origin_run_id=1, stop_epoch=0, text preserved.
    nat_finals = await _run_single_case("natural_complete")
    assert len(nat_finals) == 1
    assert nat_finals[0]["text"] == "然后提这个 issue"
    assert nat_finals[0]["suppressed"] is False
    assert nat_finals[0].get("stale_after_stop") is None
    assert nat_finals[0]["origin_run_id"] == 1
    assert nat_finals[0]["stop_epoch"] == 0

    # Positive 2 (Neon P1-1(a)): partial_steer atomically rebinds origin_run_id=2 -> final passes with origin_run_id=2!
    ps_finals = await _run_single_case("natural_partial_steer")
    assert len(ps_finals) == 1
    assert ps_finals[0]["text"] == "然后提这个 issue"
    assert ps_finals[0]["suppressed"] is False
    assert ps_finals[0].get("stale_after_stop") is None
    assert ps_finals[0]["origin_run_id"] == 2
    assert ps_finals[0]["stop_epoch"] == 0

    # Negative controls: foreign short-partial, failed rebind (takeover2/hangup2), failed_run, stop_goal, new_run.
    for blocked_mode, expected_origin in (
        ("foreign_after_short_partial", 1),
        ("streaming_init_failed_after_rebind", 2),
        ("failed_run", 1),
        ("stop_goal", 1),
        ("new_run", 1),
    ):
        blocked_finals = await _run_single_case(blocked_mode)
        assert len(blocked_finals) == 1, blocked_mode
        assert blocked_finals[0]["text"] == "", blocked_mode
        assert blocked_finals[0]["suppressed"] is True, blocked_mode
        assert blocked_finals[0]["stale_after_stop"] is True, blocked_mode
        assert blocked_finals[0]["stale_from_ended_run"] is True, blocked_mode
        assert blocked_finals[0]["origin_run_id"] == expected_origin, blocked_mode
        assert blocked_finals[0]["stop_epoch"] == 0, blocked_mode


@pytest.mark.asyncio
async def test_ui_server_v32_confirm_hud_notice_and_supervised_confirm_click_gate(
    tmp_path: pathlib.Path,
) -> None:
    """Supervised v32_confirm emits instant HUD notice and blocks subsequent click until approved/denied."""
    import websockets

    from mysky.config import DuplexSettings, SafetySettings
    from mysky.duplex import VllmDuplexPlanner

    v32_cfg = DuplexSettings(prompt_protocol="v32_stream")
    scripted = [
        # Run 1 (approve): confirm card -> click -> stop
        ("<|respond|>confirm 30000 500,500 : 确认删除文件？", 248046),
        ("<|respond|>move 500,500\nclick", 248046),
        ("<|respond|>stop", 248046),
        # Run 2 (deny): confirm card -> click (denied, never executes)
        ("<|respond|>confirm 30000 500,500 : 确认删除文件？", 248046),
        ("<|respond|>move 500,500\nclick", 248046),
    ]

    def _sse_reply(_req: httpx.Request) -> httpx.Response:
        content, stop = scripted.pop(0) if scripted else ("<|respond|>stop", 248046)
        payload = json.dumps(
            {
                "id": f"req-{len(scripted)}",
                "choices": [
                    {
                        "index": 0,
                        "delta": {"content": content},
                        "finish_reason": "stop",
                        "stop_reason": stop,
                    }
                ],
            }
        )
        return httpx.Response(200, content=f"data: {payload}\n\ndata: [DONE]\n\n".encode())

    gw_cfg = AppSettings(
        duplex=v32_cfg,
        safety=SafetySettings(mode="supervised", max_steps=10),
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(_sse_reply)) as mock_hc:
        gw_app = create_gateway_app(gw_cfg, planner=VllmDuplexPlanner(v32_cfg, client=mock_hc))
        gw_server = uvicorn.Server(
            uvicorn.Config(gw_app, host="127.0.0.1", port=0, log_level="error")
        )
        gw_task = asyncio.create_task(gw_server.serve())
        while not gw_server.started:
            await asyncio.sleep(0.01)
        gw_port = gw_server.servers[0].sockets[0].getsockname()[1]

        runtime = VirtualDesktopRuntime()
        ui_cfg = replace(
            AppSettings(),
            gateway_url=f"ws://127.0.0.1:{gw_port}/ws/session",
            safety=SafetySettings(mode="supervised", max_steps=10),
        )
        ui_app = create_ui_app(
            ui_cfg,
            virtual_runtime=True,
            runtime_factory=lambda: runtime,
            state_dir=tmp_path / "v32_confirm_state",
            local_asr=MockASRBackend(["不对。", "不对，先别搜那个，改成打开计算器"]),
        )
        ui_server = uvicorn.Server(
            uvicorn.Config(ui_app, host="127.0.0.1", port=0, log_level="error")
        )
        ui_task = asyncio.create_task(ui_server.serve())
        while not ui_server.started:
            await asyncio.sleep(0.01)
        ui_port = ui_server.servers[0].sockets[0].getsockname()[1]
        token = ui_app.state.mysky_ui_token

        try:
            async with httpx.AsyncClient(
                base_url=f"http://127.0.0.1:{ui_port}",
                headers={UI_TOKEN_HEADER: token},
                trust_env=False,
            ) as api_client:
                t_hud = (await api_client.post("/api/ws-ticket", json={"scope": "hud"})).json()[
                    "ticket"
                ]
                t_aud = (await api_client.post("/api/ws-ticket", json={"scope": "audio"})).json()[
                    "ticket"
                ]

            ws_url = f"ws://127.0.0.1:{ui_port}/ws/hud"
            async with websockets.connect(
                ws_url,
                subprotocols=[
                    websockets.Subprotocol(WS_SUBPROTOCOL),
                    websockets.Subprotocol(f"{WS_TICKET_PREFIX}{t_hud}"),
                ],
            ) as ws:
                snap = json.loads(await ws.recv())
                assert snap["type"] == "snapshot"

                # Run 1: v32_confirm emits instant HUD notice -> click triggers confirm.request & blocks until approved.
                await ws.send(json.dumps({"type": "task.start", "goal": "删除临时文件"}))
                saw_confirm_notice = False
                saw_confirm_req = False
                saw_done = False
                for _ in range(40):
                    ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                    if (
                        ev.get("type") == "notice"
                        and ev.get("kind") == "ask"
                        and "等待确认：确认删除文件？" in str(ev.get("text") or "")
                    ):
                        saw_confirm_notice = True
                    elif ev.get("type") == "confirm.request":
                        saw_confirm_req = True
                        assert saw_confirm_notice is True
                        assert "确认删除文件？" in str(ev.get("reason") or "")
                        # Click MUST remain blocked until user replies.
                        await asyncio.sleep(0.05)
                        assert runtime.buttons[0].clicked_count == 0
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "confirm.reply",
                                    "request_id": ev["request_id"],
                                    "approved": True,
                                }
                            )
                        )
                    elif ev.get("type") == "notice" and ev.get("kind") == "done":
                        saw_done = True
                        break
                assert saw_confirm_notice is True
                assert saw_confirm_req is True
                assert saw_done is True
                assert runtime.buttons[0].clicked_count == 1

                # Run 2: deny confirmation -> click never executes.
                await ws.send(json.dumps({"type": "task.start", "goal": "再次删除临时文件"}))
                saw_notice_2 = False
                saw_req_2 = False
                saw_err_2 = False
                for _ in range(40):
                    ev = json.loads(await asyncio.wait_for(ws.recv(), timeout=5.0))
                    if (
                        ev.get("type") == "notice"
                        and ev.get("kind") == "ask"
                        and "等待确认：确认删除文件？" in str(ev.get("text") or "")
                    ):
                        saw_notice_2 = True
                    elif ev.get("type") == "confirm.request":
                        saw_req_2 = True
                        assert runtime.buttons[0].clicked_count == 1
                        await ws.send(
                            json.dumps(
                                {
                                    "type": "confirm.reply",
                                    "request_id": ev["request_id"],
                                    "approved": False,
                                }
                            )
                        )
                    elif ev.get("type") == "notice" and ev.get("kind") == "error":
                        saw_err_2 = True
                        break
                assert saw_notice_2 is True
                assert saw_req_2 is True
                assert saw_err_2 is True
                assert runtime.buttons[0].clicked_count == 1

            # Also verify local audio WS partial '不对' -> final correction does NOT set is_stop or stale_after_stop.
            audio_url = f"ws://127.0.0.1:{ui_port}/ws/hud-audio"
            async with websockets.connect(
                audio_url,
                subprotocols=[
                    websockets.Subprotocol(WS_SUBPROTOCOL),
                    websockets.Subprotocol(f"{WS_TICKET_PREFIX}{t_aud}"),
                ],
            ) as aws:
                ready = json.loads(await asyncio.wait_for(aws.recv(), timeout=3.0))
                assert ready["type"] == "audio.ready"
                await aws.send(
                    json.dumps({"type": "state", "active": True, "partial_interval_ms": 250})
                )
                pcm = (
                    (np.sin(2 * np.pi * 440 * np.arange(8000) / 16000) * 6500)
                    .astype("<i2")
                    .tobytes()
                )
                await aws.send(pcm)
                await asyncio.sleep(0.05)
                await aws.send(json.dumps({"type": "flush", "ack": True}))
                aud_msgs: list[dict[str, Any]] = []
                for _ in range(12):
                    ev = json.loads(await asyncio.wait_for(aws.recv(), timeout=3.0))
                    aud_msgs.append(ev)
                    if ev.get("type") == "audio.flushed":
                        break
                partials = [m for m in aud_msgs if m.get("type") == "transcript.partial"]
                finals = [m for m in aud_msgs if m.get("type") == "transcript.final"]
                assert partials and partials[0]["text"] == "不对。"
                assert partials[0]["is_stop"] is False
                assert finals and finals[0]["text"] == "不对，先别搜那个，改成打开计算器"
                assert finals[0]["is_stop"] is False
                assert finals[0].get("stale_after_stop") is not True
        finally:
            ui_server.should_exit = True
            await ui_task
            gw_server.should_exit = True
            await gw_task
