from __future__ import annotations

import asyncio
import json
import os
import pathlib
import stat
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

import pytest
from fastapi.testclient import TestClient

from mysky.cli import main as cli_main
from mysky.config import AppSettings, UpdateSettings, validate_update_api_url, validate_update_repo
from mysky.ui_server import create_ui_app
from mysky.updater import (
    BuildInfo,
    UpdateBusyError,
    UpdateManager,
    compare_versions,
    format_version_string,
    is_newer_version,
    normalize_version,
    parse_version_tuple,
    resolve_build_info,
)


def _git(repo: pathlib.Path, *args: str) -> str:
    env = {
        **os.environ,
        "GIT_AUTHOR_NAME": "Test User",
        "GIT_AUTHOR_EMAIL": "test@example.com",
        "GIT_COMMITTER_NAME": "Test User",
        "GIT_COMMITTER_EMAIL": "test@example.com",
        "GIT_TERMINAL_PROMPT": "0",
    }
    proc = subprocess.run(
        ["git", "-C", str(repo), *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        env=env,
        check=True,
    )
    return proc.stdout.strip()


def _init_repo_with_origin(tmp_path: pathlib.Path) -> tuple[pathlib.Path, pathlib.Path, str]:
    remote = tmp_path / "origin.git"
    local = tmp_path / "local"
    remote.mkdir()
    _git(remote, "init", "--bare", "-b", "main")
    local.mkdir()
    _git(local, "init", "-b", "main")
    (local / "README.md").write_text("v1\n", encoding="utf-8")
    _git(local, "add", "README.md")
    _git(local, "commit", "-m", "init")
    _git(local, "remote", "add", "origin", str(remote))
    _git(local, "push", "-u", "origin", "main")
    return local, remote, _git(local, "rev-parse", "HEAD")


def _push_remote_commit(
    tmp_path: pathlib.Path,
    remote: pathlib.Path,
    *,
    filename: str = "README.md",
    content: str = "v2\n",
    tag: str | None = None,
) -> str:
    work = tmp_path / f"pusher_{time.monotonic_ns()}"
    subprocess.run(
        ["git", "clone", "-b", "main", str(remote), str(work)],
        capture_output=True,
        text=True,
        check=True,
    )
    target = work / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(content, encoding="utf-8")
    _git(work, "add", filename)
    _git(work, "commit", "-m", f"update {filename}")
    sha = _git(work, "rev-parse", "HEAD")
    _git(work, "push", "origin", "main")
    if tag:
        _git(work, "tag", tag)
        _git(work, "push", "origin", f"refs/tags/{tag}")
    return sha


class _MockGitHubServer:
    def __init__(self, handler: Callable[[str], tuple[int, dict[str, str], bytes]]) -> None:
        self.calls: list[str] = []
        server_ref = self

        class _Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                server_ref.calls.append(self.path)
                status, headers, body = handler(self.path)
                self.send_response(status)
                for k, v in headers.items():
                    self.send_header(k, v)
                if "Content-Length" not in headers:
                    self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                if body:
                    self.wfile.write(body)

            def log_message(self, format: str, *args: Any) -> None:
                return

        self._httpd = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self.base_url = f"http://127.0.0.1:{self._httpd.server_address[1]}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    def __enter__(self) -> _MockGitHubServer:
        self._thread.start()
        return self

    def __exit__(self, *args: Any) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=3.0)


def _json_resp(payload: dict[str, Any], status: int = 200) -> tuple[int, dict[str, str], bytes]:
    return status, {"Content-Type": "application/json"}, json.dumps(payload).encode("utf-8")


def test_version_resolution_and_comparison(tmp_path: pathlib.Path) -> None:
    local, _remote, sha1 = _init_repo_with_origin(tmp_path)
    info = resolve_build_info(local)
    assert info.source == "git"
    assert info.version == "0.1.1"
    assert info.commit == sha1[:8].lower()
    assert info.released_at is not None
    assert info.version in format_version_string(local)

    non_git = tmp_path / "packaged"
    non_git.mkdir()
    assert resolve_build_info(non_git).source == "package"
    bi_file = non_git / ".mysky_build_info.json"
    bi_file.write_text(
        json.dumps(
            {"version": "v0.1.42", "commit": "abcdef123456", "released_at": "2026-12-20T01:02:03Z"}
        ),
        encoding="utf-8",
    )
    file_info = resolve_build_info(non_git)
    assert file_info == BuildInfo(
        version="0.1.42", commit="abcdef12", released_at="2026-12-20T01:02:03Z", source="build_info"
    )

    assert normalize_version("v0.1.108") == "0.1.108"
    assert parse_version_tuple("v0.1.108") == (0, 1, 108)
    assert compare_versions("0.1.2", "0.1.1") == 1
    assert compare_versions("0.1.2-rc.1", "0.1.2") == -1
    assert is_newer_version("v0.1.10", "0.1.9") is True
    assert is_newer_version("0.1.9", "0.1.9") is False
    assert compare_versions("bad", "0.1.1") is None

    assert validate_update_repo("MINT-SJTU/MySky") == "MINT-SJTU/MySky"
    with pytest.raises(ValueError):
        validate_update_repo("not-a-repo")
    assert validate_update_api_url("https://api.github.com/") == "https://api.github.com"
    with pytest.raises(ValueError):
        validate_update_api_url("http://example.com")
    with pytest.raises(ValueError):
        UpdateSettings(interval_hours=5)


async def test_check_release_404_main_channel_and_security_guards(tmp_path: pathlib.Path) -> None:
    local, _remote, _sha1 = _init_repo_with_origin(tmp_path)
    state_dir = tmp_path / "state"
    mode = {"case": "release_ok"}

    def _route(path: str) -> tuple[int, dict[str, str], bytes]:
        case = mode["case"]
        if case == "release_ok" and path == "/repos/MINT-SJTU/MySky/releases/latest":
            return _json_resp(
                {
                    "tag_name": "v0.1.99",
                    "published_at": "2026-12-29T10:00:00Z",
                    "body": "Release highlights",
                    "html_url": "https://github.com/MINT-SJTU/MySky/releases/tag/v0.1.99",
                }
            )
        if case == "release_404" and path == "/repos/MINT-SJTU/MySky/releases/latest":
            return _json_resp({"message": "Not Found"}, status=404)
        if case == "main_branch" and path == "/repos/MINT-SJTU/MySky/branches/main":
            return _json_resp(
                {
                    "name": "main",
                    "commit": {
                        "sha": "deadbeef1234567890abcdef1234567890abcdef",
                        "html_url": "https://github.com/MINT-SJTU/MySky/commit/deadbeef",
                        "commit": {
                            "message": "feat: faster loop",
                            "committer": {"date": "2030-01-01T00:00:00Z"},
                        },
                    },
                }
            )
        if case == "cross_redirect":
            return 302, {"Location": "https://evil.example/payload"}, b""
        if case == "too_large":
            return 200, {"Content-Type": "application/json"}, b"x" * (600 * 1024)
        if case == "bad_tag":
            return _json_resp({"tag_name": "../bad-tag", "html_url": "javascript:alert(1)"})
        return _json_resp({"message": "Not Found"}, status=404)

    fixed_now = datetime(2026, 12, 30, 12, 0, 0, tzinfo=timezone.utc)
    with _MockGitHubServer(_route) as srv:
        mgr = UpdateManager(
            UpdateSettings(channel="release", api_base_url=srv.base_url, interval_hours=12),
            state_dir=state_dir,
            repo_root=local,
            now_fn=lambda: fixed_now,
        )
        # 1. Release found (strictly notify-only even if auto_apply=True is passed).
        snap = await mgr.check_for_updates(auto_apply=True)
        assert snap.state == "update_available"
        assert snap.update_available is True
        assert snap.latest_version == "0.1.99"
        assert snap.latest_tag == "v0.1.99"
        assert snap.release_url == "https://github.com/MINT-SJTU/MySky/releases/tag/v0.1.99"
        assert snap.next_check_at == "2026-12-31T00:00:00Z"
        assert mgr.state_path is not None and mgr.state_path.is_file()
        if sys.platform != "win32":
            assert stat.S_IMODE(mgr.state_path.stat().st_mode) == 0o600

        # 2. Release 404 never falls back to main.
        mode["case"] = "release_404"
        srv.calls.clear()
        snap_404 = await mgr.check_for_updates()
        assert snap_404.state == "up_to_date"
        assert snap_404.update_available is False
        assert "暂无正式发版" in snap_404.message
        assert all("branches/main" not in c and "commits/main" not in c for c in srv.calls)

        # 3. Main channel check via /branches/main.
        mgr.configure(enabled=True, interval_hours=24, channel="main")
        assert mgr.snapshot().state == "idle"
        mode["case"] = "main_branch"
        snap_main = await mgr.check_for_updates()
        assert snap_main.state == "update_available"
        assert snap_main.latest_commit == "deadbeef"

        # 4. Security guards: cross-host redirect, oversized payload, unsafe tag.
        mode["case"] = "cross_redirect"
        assert (await mgr.check_for_updates()).error == "cross_host_redirect_blocked"

        mode["case"] = "too_large"
        assert (await mgr.check_for_updates()).error == "response_too_large"

        mgr.configure(enabled=True, interval_hours=24, channel="release")
        mode["case"] = "bad_tag"
        assert (await mgr.check_for_updates()).error == "invalid_release_tag"


async def test_task_lock_mutual_exclusion_and_busy_error(tmp_path: pathlib.Path) -> None:
    local, remote, _sha1 = _init_repo_with_origin(tmp_path)
    _push_remote_commit(tmp_path, remote, content="v2\n")
    busy_flag = {"active": False}
    mgr = UpdateManager(
        UpdateSettings(channel="main"),
        state_dir=tmp_path / "state",
        repo_root=local,
        is_busy=lambda: busy_flag["active"],
    )

    # Task lock prevents apply_update with UpdateBusyError; release is idempotent.
    assert mgr.acquire_task_lock() is True
    assert mgr.acquire_task_lock() is True  # idempotent
    with pytest.raises(UpdateBusyError):
        await mgr.apply_update()
    mgr.release_task_lock()
    mgr.release_task_lock()  # idempotent

    # is_busy callback also blocks apply_update.
    busy_flag["active"] = True
    with pytest.raises(UpdateBusyError):
        await mgr.apply_update()
    busy_flag["active"] = False

    # While apply is running, acquire_task_lock returns False and second apply returns update_in_progress.
    entered = threading.Event()
    proceed = threading.Event()
    orig_exec = mgr._execute_git_ff_sync

    def _blocking_exec(*args: Any, **kwargs: Any) -> Any:
        entered.set()
        proceed.wait(timeout=5.0)
        return orig_exec(*args, **kwargs)

    mgr._execute_git_ff_sync = _blocking_exec  # type: ignore[method-assign]
    apply_task = asyncio.create_task(mgr.apply_update())
    await asyncio.to_thread(entered.wait, 5.0)
    assert mgr.is_updating() is True
    assert mgr.acquire_task_lock() is False
    dup_snap = await mgr.apply_update()
    assert dup_snap.state == "error"
    assert dup_snap.error == "update_in_progress"
    proceed.set()
    applied = await apply_task
    assert applied.state == "restart_required"
    assert mgr.acquire_task_lock() is True
    mgr.release_task_lock()


async def test_apply_fail_closed_guards_and_clean_fast_forward(tmp_path: pathlib.Path) -> None:
    # 1. Non-git checkout rejected.
    non_git = tmp_path / "not_git"
    non_git.mkdir()
    mgr_ng = UpdateManager(UpdateSettings(channel="main"), repo_root=non_git)
    snap_ng = await mgr_ng.apply_update()
    assert snap_ng.state == "error"
    assert snap_ng.error == "not_a_git_repository"
    assert snap_ng.can_auto_apply is False

    # 2. Dirty working tree, detached HEAD, non-main branch, and diverged history all fail closed.
    local, remote, sha1 = _init_repo_with_origin(tmp_path)
    sha2 = _push_remote_commit(tmp_path, remote, filename="new_file.txt", content="from remote\n")
    mgr = UpdateManager(
        UpdateSettings(channel="main"), state_dir=tmp_path / "state", repo_root=local
    )

    # Dirty tracked modification.
    (local / "README.md").write_text("dirty\n", encoding="utf-8")
    snap_dirty = await mgr.apply_update()
    assert snap_dirty.state == "error"
    assert snap_dirty.error == "dirty_working_tree"
    assert snap_dirty.dirty_working_tree is True
    assert _git(local, "rev-parse", "HEAD") == sha1
    (local / "README.md").write_text("v1\n", encoding="utf-8")

    # Detached HEAD.
    _git(local, "checkout", "--detach", sha1)
    snap_det = await mgr.apply_update()
    assert snap_det.state == "error"
    assert snap_det.error == "detached_head"
    assert snap_det.can_auto_apply is False

    # Non-main branch.
    _git(local, "checkout", "-b", "feature/test")
    snap_br = await mgr.apply_update()
    assert snap_br.state == "error"
    assert snap_br.error == "non_main_branch"
    _git(local, "checkout", "main")
    _git(local, "branch", "-D", "feature/test")

    # Untracked local file colliding with incoming tracked file -> git merge --ff-only fails closed!
    (local / "new_file.txt").write_text("keep my private file\n", encoding="utf-8")
    snap_col = await mgr.apply_update()
    assert snap_col.state == "error"
    assert snap_col.error in {"dirty_working_tree", "fast_forward_failed"}
    assert (local / "new_file.txt").read_text(encoding="utf-8") == "keep my private file\n"
    (local / "new_file.txt").unlink()

    # Clean fast-forward succeeds, transitions to restart_required, and clears after simulated restart.
    snap_ok = await mgr.apply_update()
    assert snap_ok.state == "restart_required"
    assert snap_ok.restart_required is True
    assert _git(local, "rev-parse", "HEAD") == sha2

    restarted = UpdateManager(
        UpdateSettings(channel="main"), state_dir=tmp_path / "state", repo_root=local
    )
    assert restarted.snapshot().restart_required is False
    assert restarted.snapshot().state == "up_to_date"
    assert restarted.build_info.commit == sha2[:8].lower()

    # Diverged local commit fails closed on subsequent apply.
    _push_remote_commit(tmp_path, remote, filename="README.md", content="remote v3\n")
    (local / "local_only.txt").write_text("local\n", encoding="utf-8")
    _git(local, "add", "local_only.txt")
    _git(local, "commit", "-m", "diverge")
    div_head = _git(local, "rev-parse", "HEAD")
    snap_div = await restarted.apply_update()
    assert snap_div.state == "error"
    assert snap_div.error == "fast_forward_failed"
    assert _git(local, "rev-parse", "HEAD") == div_head


async def test_origin_mismatch_and_target_commit_mismatch_and_channel_race(
    tmp_path: pathlib.Path,
) -> None:
    local, remote, sha1 = _init_repo_with_origin(tmp_path)
    _push_remote_commit(tmp_path, remote, content="v2\n", tag="v0.1.5")

    # Mismatched target_commitish rejected before mutating HEAD.
    def _route(path: str) -> tuple[int, dict[str, str], bytes]:
        if path == "/repos/MINT-SJTU/MySky/releases/latest":
            return _json_resp(
                {
                    "tag_name": "v0.1.5",
                    "target_commitish": "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa",
                    "published_at": "2026-12-30T00:00:00Z",
                }
            )
        return _json_resp({}, status=404)

    with _MockGitHubServer(_route) as srv:
        mgr = UpdateManager(
            UpdateSettings(channel="release", api_base_url=srv.base_url),
            state_dir=tmp_path / "state",
            repo_root=local,
        )
        checked = await mgr.check_for_updates()
        assert checked.update_available is True
        applied = await mgr.apply_update()
        assert applied.state == "error"
        assert applied.error == "target_commit_mismatch"
        assert _git(local, "rev-parse", "HEAD") == sha1

    # Origin GitHub slug mismatch rejected.
    _git(local, "remote", "set-url", "origin", "https://github.com/other-org/other-repo.git")
    mgr_bad_origin = UpdateManager(UpdateSettings(channel="main"), repo_root=local)
    snap_bad = await mgr_bad_origin.apply_update()
    assert snap_bad.state == "error"
    assert snap_bad.error == "origin_repo_mismatch"


def test_ui_server_routes_cli_and_background_scheduler(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    local, remote, _sha1 = _init_repo_with_origin(tmp_path)
    sha2 = _push_remote_commit(tmp_path, remote, content="v2\n", tag="v0.1.2")

    def _route(path: str) -> tuple[int, dict[str, str], bytes]:
        if path == "/repos/MINT-SJTU/MySky/releases/latest":
            return _json_resp(
                {
                    "tag_name": "v0.1.2",
                    "target_commitish": sha2,
                    "published_at": "2026-12-30T01:00:00Z",
                    "html_url": "https://github.com/MINT-SJTU/MySky/releases/tag/v0.1.2",
                }
            )
        return _json_resp({}, status=404)

    with _MockGitHubServer(_route) as srv:
        busy = {"active": False}
        mgr = UpdateManager(
            UpdateSettings(channel="release", api_base_url=srv.base_url, startup_delay_s=0.01),
            state_dir=tmp_path / "ui_state",
            repo_root=local,
            is_busy=lambda: busy["active"],
        )
        app = create_ui_app(
            AppSettings(),
            virtual_runtime=True,
            state_dir=tmp_path / "ui_state",
            ui_token="tok-123",
            update_manager=mgr,
            auto_update_background=False,
        )
        hdrs = {"X-MySky-UI-Token": "tok-123"}
        with TestClient(app) as tc:
            health = tc.get("/api/health", headers=hdrs).json()
            assert health["ok"] is True
            assert health["update"]["state"] == "idle"

            chk = tc.post("/api/update/check", headers=hdrs, json={"auto_apply": True}).json()
            assert chk["state"] == "update_available"
            assert chk["latest_tag"] == "v0.1.2"

            busy["active"] = True
            r_busy = tc.post("/api/update/apply", headers=hdrs)
            assert r_busy.status_code == 409
            busy["active"] = False

            r_ok = tc.post("/api/update/apply", headers=hdrs)
            assert r_ok.status_code == 200
            assert r_ok.json()["state"] == "restart_required"

        # Background scheduler runs notify-only and cancels cleanly.
        async def _run_bg() -> None:
            bg_mgr = UpdateManager(
                UpdateSettings(
                    channel="release",
                    api_base_url=srv.base_url,
                    startup_delay_s=0.01,
                    interval_hours=6,
                ),
                repo_root=local,
            )
            bg_mgr.start_background()
            await asyncio.sleep(0.15)
            await bg_mgr.stop_background()
            assert bg_mgr.snapshot().last_checked_at is not None

        asyncio.run(_run_bg())

        # CLI --version and `update --check`.
        monkeypatch.setenv("MYSKY_UPDATE_API_URL", srv.base_url)
        with pytest.raises(SystemExit) as exc:
            cli_main(["--version"])
        assert exc.value.code == 0
        assert "mysky " in capsys.readouterr().out

        rc = cli_main(["update", "--check", "--channel", "release"])
        assert rc == 0
        out = json.loads(capsys.readouterr().out)
        assert out["latest_tag"] == "v0.1.2"


async def test_shared_repo_lock_worker_exception_and_cancel_reconciliation(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local, remote, sha1 = _init_repo_with_origin(tmp_path)
    sha2 = _push_remote_commit(tmp_path, remote, content="v2\n")
    state_dir = tmp_path / "state"

    # 1. Cross-instance shared repo lock blocks apply_update without moving HEAD.
    mgr_a = UpdateManager(UpdateSettings(channel="main"), state_dir=state_dir, repo_root=local)
    mgr_b = UpdateManager(UpdateSettings(channel="main"), state_dir=state_dir, repo_root=local)
    assert mgr_b.acquire_task_lock() is True
    snap_inst = await mgr_a.apply_update()
    assert (snap_inst.state, snap_inst.error, snap_inst.restart_required) == (
        "error",
        "update_in_progress",
        False,
    )
    assert _git(local, "rev-parse", "HEAD") == sha1
    mgr_b.release_task_lock()

    # 2. Cross-process shared repo lock also blocks apply_update.
    holder_code = (
        "import pathlib, sys; "
        "from mysky.config import UpdateSettings; "
        "from mysky.updater import UpdateManager; "
        "m = UpdateManager(UpdateSettings(channel='main'), "
        "repo_root=pathlib.Path(sys.argv[1]), state_dir=pathlib.Path(sys.argv[2])); "
        "print(m.acquire_task_lock(), flush=True); input(); m.release_task_lock()"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", holder_code, str(local), str(state_dir)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(pathlib.Path(__file__).resolve().parents[1] / "src")},
    )
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == "True"
        snap_proc = await mgr_a.apply_update()
        assert (snap_proc.state, snap_proc.error, snap_proc.restart_required) == (
            "error",
            "update_in_progress",
            False,
        )
        assert _git(local, "rev-parse", "HEAD") == sha1
    finally:
        proc.communicate("quit\n", timeout=5)

    # 3. UpdateBusyError preserves previous snapshot state and marks busy_deferred=True.
    mgr_a._patch(state="up_to_date", update_available=False, error="")
    assert mgr_a.acquire_task_lock() is True
    with pytest.raises(UpdateBusyError) as exc_info:
        await mgr_a.apply_update()
    assert exc_info.value.snapshot.state == "up_to_date"
    assert exc_info.value.snapshot.busy_deferred is True
    mgr_a.release_task_lock()

    # 4. Unexpected worker RuntimeError never deadlocks state="updating" or locks.
    orig_run = subprocess.run

    def _boom_on_merge(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and "merge" in cmd:
            raise RuntimeError("synthetic merge crash")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _boom_on_merge)
    snap_err = await mgr_a.apply_update()
    assert (snap_err.state, snap_err.error, snap_err.restart_required) == (
        "error",
        "apply_failed",
        False,
    )
    assert mgr_a.is_updating() is False
    assert mgr_a.acquire_task_lock() is True
    mgr_a.release_task_lock()

    # 5. Cancelling outer coroutine during git merge keeps lock held until worker exits and reconciles HEAD.
    gate, release, done = threading.Event(), threading.Event(), threading.Event()

    def _hold_merge(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and "merge" in cmd:
            gate.set()
            assert release.wait(5.0)
            try:
                return orig_run(cmd, *args, **kwargs)
            finally:
                done.set()
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _hold_merge)
    task = asyncio.create_task(mgr_a.apply_update())
    assert await asyncio.to_thread(gate.wait, 5.0)
    task.cancel()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert mgr_a.is_updating() is True
    assert mgr_a.acquire_task_lock() is False
    release.set()
    assert await asyncio.to_thread(done.wait, 5.0)
    # Give worker thread a brief slice to finalize snapshot & release lock.
    for _ in range(50):
        if not mgr_a.is_updating():
            break
        await asyncio.sleep(0.01)
    assert _git(local, "rev-parse", "HEAD") == sha2
    assert mgr_a.snapshot().state == "restart_required"
    assert mgr_a.snapshot().restart_required is True
    assert mgr_a.acquire_task_lock() is True
    mgr_a.release_task_lock()


async def test_target_binding_channel_switch_ancestor_env_and_lookalike_remote(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local, remote, sha1 = _init_repo_with_origin(tmp_path)
    sha2 = _push_remote_commit(tmp_path, remote, content="v2\n", tag="v99.0.0")
    state_dir = tmp_path / "state"
    rel_state = {"tag": "v99.0.0", "sha": sha2}

    def _route(path: str) -> tuple[int, dict[str, str], bytes]:
        if path == "/repos/MINT-SJTU/MySky/releases/latest":
            return _json_resp(
                {
                    "tag_name": rel_state["tag"],
                    "target_commitish": rel_state["sha"],
                    "published_at": "2026-12-30T01:00:00Z",
                }
            )
        return _json_resp({}, status=404)

    with _MockGitHubServer(_route) as srv:
        # 1. Reloaded manager refuses silent upgrade when remote advances v99 -> v100.
        m1 = UpdateManager(
            UpdateSettings(channel="release", api_base_url=srv.base_url),
            state_dir=state_dir,
            repo_root=local,
        )
        assert (await m1.check_for_updates()).latest_tag == "v99.0.0"

        sha3 = _push_remote_commit(tmp_path, remote, content="v3\n", tag="v100.0.0")
        rel_state.update(tag="v100.0.0", sha=sha3)
        m2 = UpdateManager(
            UpdateSettings(channel="release", api_base_url=srv.base_url),
            state_dir=state_dir,
            repo_root=local,
        )
        assert m2.snapshot().latest_tag == "v99.0.0"
        reconfirm = await m2.apply_update()
        assert reconfirm.state == "update_available"
        assert reconfirm.latest_tag == "v100.0.0"
        assert reconfirm.restart_required is False
        assert _git(local, "rev-parse", "HEAD") == sha1

        # 2. Mid-fetch channel switch aborts apply_update without mutating HEAD.
        gate, release = threading.Event(), threading.Event()
        orig_run = subprocess.run

        def _hold_fetch(cmd: Any, *args: Any, **kwargs: Any) -> Any:
            if isinstance(cmd, list) and "fetch" in cmd:
                gate.set()
                assert release.wait(5.0)
            return orig_run(cmd, *args, **kwargs)

        monkeypatch.setattr(subprocess, "run", _hold_fetch)
        t = asyncio.create_task(m2.apply_update())
        assert await asyncio.to_thread(gate.wait, 5.0)
        m2.configure(enabled=True, interval_hours=24, channel="main")
        release.set()
        aborted = await t
        assert (aborted.state, aborted.error, aborted.restart_required) == (
            "error",
            "channel_changed",
            False,
        )
        assert m2.snapshot().channel == "main"
        assert m2.snapshot().latest_tag is None
        assert _git(local, "rev-parse", "HEAD") == sha1
        monkeypatch.setattr(subprocess, "run", orig_run)

    # 3. Ancestor commit target returns up_to_date without phantom restart_required.
    m_main = UpdateManager(
        UpdateSettings(channel="main"), state_dir=tmp_path / "st2", repo_root=local
    )
    applied = await m_main.apply_update()
    assert applied.state == "restart_required"
    assert _git(local, "rev-parse", "HEAD") == sha3
    m_anc = UpdateManager(
        UpdateSettings(channel="main"), state_dir=tmp_path / "st3", repo_root=local
    )
    snap_anc = await m_anc.apply_update(target_ref="refs/tags/v99.0.0")
    assert snap_anc.state == "up_to_date"
    assert snap_anc.restart_required is False

    # 4. Inherited GIT_DIR / GIT_WORK_TREE cannot hijack resolve_build_info or updater git calls.
    decoy = tmp_path / "decoy"
    decoy.mkdir()
    _git(decoy, "init", "-b", "main")
    (decoy / "d.txt").write_text("decoy\n", encoding="utf-8")
    _git(decoy, "add", "d.txt")
    _git(decoy, "commit", "-m", "decoy")
    monkeypatch.setenv("GIT_DIR", str(decoy / ".git"))
    monkeypatch.setenv("GIT_WORK_TREE", str(decoy))
    assert resolve_build_info(local).commit == sha3[:8].lower()
    monkeypatch.delenv("GIT_DIR", raising=False)
    monkeypatch.delenv("GIT_WORK_TREE", raising=False)

    # 5. Unknown HTTPS lookalike remote is rejected BEFORE git fetch runs.
    _git(local, "remote", "set-url", "origin", "https://mirror.invalid/MINT-SJTU/MySky.git")
    fetched_called = False
    orig_run2 = subprocess.run

    def _no_fetch(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        nonlocal fetched_called
        if isinstance(cmd, list) and "fetch" in cmd:
            fetched_called = True
        return orig_run2(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _no_fetch)
    snap_bad = await UpdateManager(UpdateSettings(channel="main"), repo_root=local).apply_update()
    assert snap_bad.error == "origin_repo_mismatch"
    assert fetched_called is False


async def test_desktop_dist_atomic_rebuild_and_fail_closed_rollback(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    local, remote, sha1 = _init_repo_with_origin(tmp_path)
    (local / ".gitignore").write_text("desktop/dist\n", encoding="utf-8")
    _git(local, "add", ".gitignore")
    _git(local, "commit", "-m", "ignore dist")
    _git(local, "push", "origin", "main")
    base_head = _git(local, "rev-parse", "HEAD")

    dist = local / "desktop" / "dist"
    dist.mkdir(parents=True)
    (dist / "settings.html").write_text("OLD-HTML", encoding="utf-8")

    sha_new = _push_remote_commit(
        tmp_path,
        remote,
        filename="desktop/src/settings/SettingsApp.tsx",
        content="export const v = 2;\n",
    )

    orig_run = subprocess.run
    mode = {"ok": False}

    def _fake_npm(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and "build:web" in cmd:
            out_dir = pathlib.Path(kwargs["cwd"]) / cmd[cmd.index("--outDir") + 1]
            if not mode["ok"]:
                return subprocess.CompletedProcess(cmd, 1, "", "build boom")
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "settings.html").write_text("NEW-HTML", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "ok", "")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _fake_npm)
    mgr = UpdateManager(UpdateSettings(channel="main"), state_dir=tmp_path / "st", repo_root=local)

    # Build failure rolls back HEAD and preserves old dist cleanly with no staging leftovers.
    snap_fail = await mgr.apply_update()
    assert (snap_fail.state, snap_fail.error, snap_fail.restart_required) == (
        "error",
        "desktop_build_failed",
        False,
    )
    assert _git(local, "rev-parse", "HEAD") == base_head
    assert (dist / "settings.html").read_text(encoding="utf-8") == "OLD-HTML"
    assert not list((local / "desktop").glob(".dist.*"))

    # Build success swaps dist atomically and advances HEAD.
    mode["ok"] = True
    snap_ok = await mgr.apply_update()
    assert snap_ok.state == "restart_required"
    assert snap_ok.restart_required is True
    assert _git(local, "rev-parse", "HEAD") == sha_new
    assert (dist / "settings.html").read_text(encoding="utf-8") == "NEW-HTML"
    assert not list((local / "desktop").glob(".dist.*"))
    assert sha1 != sha_new


async def test_rev3_isolated_build_preserves_user_work_lock_path_queue_cancel_and_aba(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import httpx

    local, remote, sha1 = _init_repo_with_origin(tmp_path)
    (local / ".gitignore").write_text("desktop/dist/\n", encoding="utf-8")
    (local / "notes.md").write_text("original", encoding="utf-8")
    _git(local, "add", ".gitignore", "notes.md")
    _git(local, "commit", "-m", "add notes")
    _git(local, "push", "origin", "main")
    base_head = _git(local, "rev-parse", "HEAD")

    dist = local / "desktop" / "dist"
    dist.mkdir(parents=True)
    (dist / "settings.html").write_text("v1", encoding="utf-8")
    sha2 = _push_remote_commit(
        tmp_path,
        remote,
        filename="desktop/src/item.ts",
        content="export const x = 2;\n",
        tag="v99.0.0",
    )

    # 1. Pre-merge isolated build failure NEVER runs git reset --hard: user draft & commit survive.
    orig_run = subprocess.run
    build_mode = {"ok": False, "action": "draft"}

    def _build_with_user_edit(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and "build:web" in cmd:
            if build_mode["action"] == "draft":
                (local / "notes.md").write_text("user draft during build", encoding="utf-8")
            elif build_mode["action"] == "commit":
                (local / "notes.md").write_text("user commit during build", encoding="utf-8")
                _git(local, "add", "notes.md")
                _git(local, "commit", "-m", "concurrent user commit")
            elif build_mode["action"] == "lock":
                (local / ".git" / "index.lock").touch()
            if not build_mode["ok"]:
                return subprocess.CompletedProcess(cmd, 1, "", "fail")
            out_dir = pathlib.Path(kwargs["cwd"]) / cmd[cmd.index("--outDir") + 1]
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "settings.html").write_text("v2", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "ok", "")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _build_with_user_edit)
    mgr = UpdateManager(UpdateSettings(channel="main"), state_dir=tmp_path / "s1", repo_root=local)

    snap_draft = await mgr.apply_update()
    assert snap_draft.error == "desktop_build_failed"
    assert (local / "notes.md").read_text(encoding="utf-8") == "user draft during build"
    assert _git(local, "rev-parse", "HEAD") == base_head
    assert (dist / "settings.html").read_text(encoding="utf-8") == "v1"
    (local / "notes.md").write_text("original", encoding="utf-8")

    # Even if build succeeds while .git/index.lock exists, merge fails cleanly and keeps v1 dist.
    build_mode.update(ok=True, action="lock")
    snap_lock = await mgr.apply_update()
    (local / ".git" / "index.lock").unlink(missing_ok=True)
    assert snap_lock.error == "fast_forward_failed"
    assert _git(local, "rev-parse", "HEAD") == base_head
    assert (dist / "settings.html").read_text(encoding="utf-8") == "v1"

    # Even if build succeeds while user commits concurrently, user commit is preserved!
    build_mode.update(ok=True, action="commit")
    snap_cm = await mgr.apply_update()
    assert snap_cm.error == "fast_forward_failed"
    assert (local / "notes.md").read_text(encoding="utf-8") == "user commit during build"
    assert _git(local, "rev-parse", "HEAD") not in {base_head, sha2}
    assert (dist / "settings.html").read_text(encoding="utf-8") == "v1"
    monkeypatch.setattr(subprocess, "run", orig_run)

    # 2. Cross-process lock path is anchored to repo_root (.git/mysky.updater.lock), ignoring state_dir.
    lock_dir = tmp_path / "lockcase"
    lock_dir.mkdir()
    l2, r2, s2_1 = _init_repo_with_origin(lock_dir)
    _push_remote_commit(lock_dir, r2, content="v2\n", tag="v99.0.0")
    holder = (
        "import pathlib, sys; "
        "from mysky.config import UpdateSettings; "
        "from mysky.updater import UpdateManager; "
        "m = UpdateManager(UpdateSettings(channel='main'), "
        "repo_root=pathlib.Path(sys.argv[1]), state_dir=None); "
        "print(m.acquire_task_lock(), flush=True); input(); m.release_task_lock()"
    )
    proc = subprocess.Popen(
        [sys.executable, "-c", holder, str(l2)],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env={**os.environ, "PYTHONPATH": str(pathlib.Path(__file__).resolve().parents[1] / "src")},
    )
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == "True"
        m_diff_state = UpdateManager(
            UpdateSettings(channel="main"), state_dir=tmp_path / "other_state", repo_root=l2
        )
        assert (await m_diff_state.apply_update()).error == "update_in_progress"
        assert _git(l2, "rev-parse", "HEAD") == s2_1
    finally:
        proc.communicate("\n", timeout=5)

    # 3. main-reload binds shown commit (no silent v3 install) & release-meta ABA aborts cleanly.
    tgt_dir = tmp_path / "tgt"
    tgt_dir.mkdir()
    l3, r3, s3_1 = _init_repo_with_origin(tgt_dir)
    s3_2 = _push_remote_commit(tgt_dir, r3, content="v2\n", tag="v99.0.0")
    cur_remote = {"sha": s3_2, "tag": "v99.0.0"}

    def _stub(req: httpx.Request) -> httpx.Response:
        if req.url.path.endswith("/releases/latest"):
            return httpx.Response(
                200, json={"tag_name": cur_remote["tag"], "target_commitish": cur_remote["sha"]}
            )
        c = {"sha": cur_remote["sha"], "commit": {"committer": {"date": "2090-01-01T00:00:00Z"}}}
        return httpx.Response(200, json={"commit": c} if "/branches/" in req.url.path else c)

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **kw: real_client(*a, transport=httpx.MockTransport(_stub), **kw),
    )
    st3 = tmp_path / "st3"
    m_main1 = UpdateManager(UpdateSettings(channel="main"), state_dir=st3, repo_root=l3)
    assert (await m_main1.check_for_updates()).latest_commit == s3_2[:8]
    s3_3 = _push_remote_commit(tgt_dir, r3, content="v3\n", tag="v100.0.0")
    cur_remote.update(sha=s3_3, tag="v100.0.0")
    m_main2 = UpdateManager(UpdateSettings(channel="main"), state_dir=st3, repo_root=l3)
    reconfirm = await m_main2.apply_update()
    assert reconfirm.state == "update_available"
    assert reconfirm.latest_commit == s3_3[:8]
    assert _git(l3, "rev-parse", "HEAD") == s3_1

    # release-meta-aba: switch release -> main -> release during git show --format=%cI aborts.
    m_rel = UpdateManager(
        UpdateSettings(channel="release"), state_dir=tmp_path / "st4", repo_root=l3
    )
    assert (await m_rel.check_for_updates()).latest_tag == "v100.0.0"
    gate, rel_ev = threading.Event(), threading.Event()

    def _pause_meta(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and "show" in cmd and "--format=%cI" in cmd:
            gate.set()
            assert rel_ev.wait(5.0)
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _pause_meta)
    t_aba = asyncio.create_task(m_rel.apply_update())
    assert await asyncio.to_thread(gate.wait, 5.0)
    m_rel.configure(enabled=True, interval_hours=24, channel="main")
    m_rel.configure(enabled=True, interval_hours=24, channel="release")
    rel_ev.set()
    aborted = await t_aba
    assert (aborted.state, aborted.error, aborted.restart_required) == (
        "error",
        "channel_changed",
        False,
    )
    assert _git(l3, "rev-parse", "HEAD") == s3_1
    monkeypatch.setattr(subprocess, "run", orig_run)

    # 4. Queued cancel before worker thread starts releases lock & resets state="idle".
    loop = asyncio.get_running_loop()
    pool = ThreadPoolExecutor(max_workers=1)
    loop.set_default_executor(pool)
    inside, resume, start_busy, leave_busy = (
        threading.Event(),
        threading.Event(),
        threading.Event(),
        threading.Event(),
    )

    def _preflight_pause(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and "status" in cmd and not inside.is_set():
            inside.set()
            assert resume.wait(5.0)
        return orig_run(cmd, *args, **kwargs)

    m_q = UpdateManager(UpdateSettings(channel="main"), state_dir=tmp_path / "sq", repo_root=l2)
    monkeypatch.setattr(subprocess, "run", _preflight_pause)
    t_q = asyncio.create_task(m_q.apply_update())
    try:
        for _ in range(500):
            if inside.is_set():
                break
            await asyncio.sleep(0.004)
        assert inside.is_set()
        comp = loop.run_in_executor(None, lambda: (start_busy.set(), leave_busy.wait(5.0)))
        resume.set()
        for _ in range(500):
            if m_q.is_updating() and start_busy.is_set():
                break
            await asyncio.sleep(0.004)
        assert m_q.is_updating() and start_busy.is_set()
        t_q.cancel()
        with pytest.raises(asyncio.CancelledError):
            await t_q
    finally:
        resume.set()
        leave_busy.set()
    await comp
    monkeypatch.setattr(subprocess, "run", orig_run)
    pool.shutdown(wait=True)
    assert m_q.snapshot().state == "idle"
    assert m_q.is_updating() is False
    assert m_q.acquire_task_lock() is True
    m_q.release_task_lock()
    assert _git(l2, "rev-parse", "HEAD") == s2_1
    assert sha1 != sha2


async def test_rev4_dist_install_self_heal_linked_worktree_and_readonly_git(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # 1. Unwritable desktop/ fails BEFORE merge (Layer 1) and retry succeeds once restored.
    d1 = tmp_path / "dist_guard"
    d1.mkdir()
    local, remote, _s0 = _init_repo_with_origin(d1)
    (local / ".gitignore").write_text("desktop/dist/\n", encoding="utf-8")
    _git(local, "add", ".gitignore")
    _git(local, "commit", "-m", "ignore dist")
    _git(local, "push", "origin", "main")
    base_head = _git(local, "rev-parse", "HEAD")
    dist = local / "desktop" / "dist"
    dist.mkdir(parents=True)
    (dist / "settings.html").write_text("v1", encoding="utf-8")
    sha2 = _push_remote_commit(
        d1, remote, filename="desktop/src/item.ts", content="v2", tag="v99.0.0"
    )

    orig_run = subprocess.run

    def _fake_build(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and "build:web" in cmd:
            out_dir = pathlib.Path(kwargs["cwd"]) / cmd[cmd.index("--outDir") + 1]
            out_dir.mkdir(parents=True, exist_ok=True)
            (out_dir / "settings.html").write_text("v2", encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "ok", "")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _fake_build)
    st1 = d1 / "state"
    mgr = UpdateManager(UpdateSettings(channel="main"), state_dir=st1, repo_root=local)

    if sys.platform != "win32" and os.geteuid() != 0:
        (local / "desktop").chmod(0o555)
        try:
            snap_denied = await mgr.apply_update()
        finally:
            (local / "desktop").chmod(0o755)
        assert snap_denied.error == "desktop_build_failed"
        assert _git(local, "rev-parse", "HEAD") == base_head
        assert (dist / "settings.html").read_text(encoding="utf-8") == "v1"

    # 2. Layer 2: even if _install_staged_dist fails AFTER merge, pending_dist_commit self-heals
    # across both same-manager retry and fresh restarted manager!
    orig_install = mgr._install_staged_dist
    fail_once = {"hit": False}

    def _flaky_install(stage_dist: pathlib.Path) -> None:
        if not fail_once["hit"]:
            fail_once["hit"] = True
            raise _UpdateError_for_test()
        orig_install(stage_dist)

    def _UpdateError_for_test() -> Exception:
        from mysky.updater import _UpdateError

        return _UpdateError("desktop_build_failed", "simulated post-merge swap failure")

    mgr._install_staged_dist = _flaky_install  # type: ignore[method-assign]
    snap_post_fail = await mgr.apply_update()
    assert snap_post_fail.error == "desktop_build_failed"
    assert _git(local, "rev-parse", "HEAD") == sha2
    assert (dist / "settings.html").read_text(encoding="utf-8") == "v1"

    # Fresh manager after simulated restart still sees pending_dist_commit and heals dist -> v2!
    fresh_mgr = UpdateManager(UpdateSettings(channel="main"), state_dir=st1, repo_root=local)
    healed = await fresh_mgr.apply_update()
    assert healed.state == "restart_required"
    assert healed.restart_required is True
    assert (dist / "settings.html").read_text(encoding="utf-8") == "v2"
    monkeypatch.setattr(subprocess, "run", orig_run)

    # 3. Linked worktree shares <gitdir>/mysky.updater.lock across different TMPDIRs & state_dirs.
    d2 = tmp_path / "wt_lock"
    d2.mkdir()
    main_repo, r2, s2_1 = _init_repo_with_origin(d2)
    _push_remote_commit(d2, r2, content="v2\n")
    _git(main_repo, "checkout", "-b", "other")
    linked = d2 / "linked_tree"
    _git(main_repo, "worktree", "add", str(linked), "main")
    assert (linked / ".git").is_file()

    sep_tmp = d2 / "sep_tmp"
    sep_tmp.mkdir()
    holder = (
        "import pathlib, sys; "
        "from mysky.config import UpdateSettings; "
        "from mysky.updater import UpdateManager; "
        "m = UpdateManager(UpdateSettings(channel='main'), "
        "repo_root=pathlib.Path(sys.argv[1]), state_dir=pathlib.Path(sys.argv[2])); "
        "print(m.acquire_task_lock(), flush=True); input(); m.release_task_lock()"
    )
    env_child = {
        **os.environ,
        "TMPDIR": str(sep_tmp),
        "PYTHONPATH": str(pathlib.Path(__file__).resolve().parents[1] / "src"),
    }
    proc = subprocess.Popen(
        [sys.executable, "-c", holder, str(linked), str(d2 / "child_state")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        env=env_child,
    )
    try:
        assert proc.stdout is not None and proc.stdout.readline().strip() == "True"
        m_parent = UpdateManager(
            UpdateSettings(channel="main"), state_dir=d2 / "parent_state", repo_root=linked
        )
        assert (await m_parent.apply_update()).error == "update_in_progress"
        assert _git(linked, "rev-parse", "HEAD") == s2_1
    finally:
        proc.communicate("\n", timeout=5)

    # 4. Read-only .git/ gracefully falls back for acquire_task_lock without PermissionError.
    if sys.platform != "win32" and os.geteuid() != 0:
        d3 = tmp_path / "ro_git"
        d3.mkdir()
        ro_repo, _r3, _s3 = _init_repo_with_origin(d3)
        (ro_repo / ".git").chmod(0o555)
        try:
            m_ro = UpdateManager(
                UpdateSettings(channel="main", enabled=False),
                state_dir=d3 / "state",
                repo_root=ro_repo,
            )
            assert m_ro.acquire_task_lock() is True
            m_ro.release_task_lock()
            assert m_ro.acquire_task_lock() is True
            m_ro.release_task_lock()
        finally:
            (ro_repo / ".git").chmod(0o755)


async def test_rev5_pure_local_pending_heal_recheck_crash_reload_and_git_perm_restore(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import httpx

    # 1. Pure local pending_dist_commit repair: ZERO HTTP, ZERO git fetch even if remote returns
    # 404 (gone) or advances to v100.0.0; check_for_updates keeps repair entry visible; crash
    # reload with state="updating" restores update_available=True; pre-install dirty check blocks.
    d1 = tmp_path / "heal"
    d1.mkdir()
    local, remote, _s0 = _init_repo_with_origin(d1)
    (local / ".gitignore").write_text("desktop/dist/\n", encoding="utf-8")
    _git(local, "add", ".gitignore")
    _git(local, "commit", "-m", "ignore dist")
    _git(local, "push", "origin", "main")
    dist = local / "desktop" / "dist"
    dist.mkdir(parents=True)
    (dist / "settings.html").write_text("v1", encoding="utf-8")
    sha2 = _push_remote_commit(
        d1, remote, filename="desktop/src/item.ts", content="v2", tag="v99.0.0"
    )
    sha3 = _push_remote_commit(
        d1, remote, filename="desktop/src/item.ts", content="main-only", tag="v100.0.0"
    )
    assert sha2 != sha3

    remote_mode = {"state": "v99", "hits": 0}

    def _stub(req: httpx.Request) -> httpx.Response:
        remote_mode["hits"] += 1
        if remote_mode["state"] == "404":
            return httpx.Response(404, json={})
        if remote_mode["state"] == "v100":
            return httpx.Response(200, json={"tag_name": "v100.0.0", "target_commitish": sha3})
        return httpx.Response(200, json={"tag_name": "v99.0.0", "target_commitish": sha2})

    real_client = httpx.AsyncClient
    monkeypatch.setattr(
        httpx,
        "AsyncClient",
        lambda *a, **kw: real_client(*a, transport=httpx.MockTransport(_stub), **kw),
    )

    orig_run = subprocess.run
    fetches: list[str] = []
    dirty_during_build = {"enable": False}

    def _fake_build(cmd: Any, *args: Any, **kwargs: Any) -> Any:
        if isinstance(cmd, list) and "fetch" in cmd:
            fetches.append(str(cmd[-1]))
        if isinstance(cmd, list) and "build:web" in cmd:
            if dirty_during_build["enable"]:
                (local / "notes.tmp").write_text("dirty during heal\n", encoding="utf-8")
            out_dir = pathlib.Path(kwargs["cwd"]) / cmd[cmd.index("--outDir") + 1]
            out_dir.mkdir(parents=True, exist_ok=True)
            src_txt = (pathlib.Path(kwargs["cwd"]) / "src" / "item.ts").read_text(encoding="utf-8")
            (out_dir / "settings.html").write_text(src_txt, encoding="utf-8")
            return subprocess.CompletedProcess(cmd, 0, "ok", "")
        return orig_run(cmd, *args, **kwargs)

    monkeypatch.setattr(subprocess, "run", _fake_build)
    st_dir = d1 / "state"
    m1 = UpdateManager(UpdateSettings(channel="release"), state_dir=st_dir, repo_root=local)
    chk = await m1.check_for_updates()
    assert chk.update_available and chk.latest_tag == "v99.0.0"

    # Simulate post-merge _install_staged_dist failure leaving HEAD=v2, dist=v1, pending=sha2.
    def _fail_install(_stage_dist: pathlib.Path) -> None:
        from mysky.updater import _UpdateError

        raise _UpdateError("desktop_build_failed", "simulated post-merge swap failure")

    m1._install_staged_dist = _fail_install  # type: ignore[method-assign]
    first = await m1.apply_update()
    assert (first.state, first.error, first.update_available) == (
        "error",
        "desktop_build_failed",
        True,
    )
    assert _git(local, "rev-parse", "HEAD") == sha2
    assert (dist / "settings.html").read_text(encoding="utf-8") == "v1"

    # Crash reload while state="updating" preserves update_available=True (button stays visible).
    state_file = st_dir / "update_state.json"
    saved = json.loads(state_file.read_text(encoding="utf-8"))
    assert saved["pending_dist_commit"] == sha2
    saved["state"] = "updating"
    saved["update_available"] = False
    state_file.write_text(json.dumps(saved), encoding="utf-8")
    m_crash = UpdateManager(UpdateSettings(channel="release"), state_dir=st_dir, repo_root=local)
    assert m_crash.snapshot().state == "update_available"
    assert m_crash.snapshot().update_available is True

    # Recheck keeps repair entry visible (never hides behind up_to_date) and makes ZERO HTTP calls.
    remote_mode.update(state="404", hits=0)
    rechecked = await m_crash.check_for_updates()
    assert (rechecked.state, rechecked.error, rechecked.update_available) == (
        "error",
        "desktop_build_failed",
        True,
    )
    assert rechecked.latest_tag == "v99.0.0"
    assert remote_mode["hits"] == 0

    # Pre-install clean-tree re-check aborts heal if user creates files during npm build.
    dirty_during_build["enable"] = True
    dirty_heal = await m_crash.apply_update()
    assert dirty_heal.error == "dirty_working_tree"
    assert (dist / "settings.html").read_text(encoding="utf-8") == "v1"
    (local / "notes.tmp").unlink()
    dirty_during_build["enable"] = False

    # Even when remote moves to v100.0.0, pure local heal makes 0 HTTP & 0 git fetch and installs v2.
    remote_mode.update(state="v100", hits=0)
    fetches.clear()
    m_reload = UpdateManager(UpdateSettings(channel="release"), state_dir=st_dir, repo_root=local)
    healed = await m_reload.apply_update()
    assert remote_mode["hits"] == 0
    assert fetches == []
    assert (healed.state, healed.error, healed.restart_required, healed.update_available) == (
        "restart_required",
        "",
        True,
        False,
    )
    assert healed.latest_tag == "v99.0.0"
    assert _git(local, "rev-parse", "HEAD") == sha2
    assert (dist / "settings.html").read_text(encoding="utf-8") == "v2"
    assert "pending_dist_commit" not in json.loads(state_file.read_text(encoding="utf-8"))
    monkeypatch.setattr(subprocess, "run", orig_run)

    # 2. Cross-process lock remains mutually exclusive across .git/ 0o555 -> 0o755 restore
    # even with separate state_dir and separate TMPDIR.
    if sys.platform != "win32" and os.geteuid() != 0:
        d2 = tmp_path / "perm_restore"
        d2.mkdir()
        l2, r2, s2_1 = _init_repo_with_origin(d2)
        _push_remote_commit(d2, r2, content="v2\n")
        sep_tmp = d2 / "sep_tmp"
        sep_tmp.mkdir()
        holder = (
            "import pathlib, sys; "
            "from mysky.config import UpdateSettings; "
            "from mysky.updater import UpdateManager; "
            "m = UpdateManager(UpdateSettings(channel='main'), "
            "repo_root=pathlib.Path(sys.argv[1]), state_dir=pathlib.Path(sys.argv[2])); "
            "print(m.acquire_task_lock(), flush=True); input(); m.release_task_lock()"
        )
        m_parent = UpdateManager(UpdateSettings(channel="main"), state_dir=d2 / "one", repo_root=l2)
        (l2 / ".git").chmod(0o555)
        proc = subprocess.Popen(
            [sys.executable, "-c", holder, str(l2), str(d2 / "two")],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            text=True,
            env={
                **os.environ,
                "TMPDIR": str(sep_tmp),
                "PYTHONPATH": str(pathlib.Path(__file__).resolve().parents[1] / "src"),
            },
        )
        try:
            assert proc.stdout is not None and proc.stdout.readline().strip() == "True"
            (l2 / ".git").chmod(0o755)
            snap_blocked = await m_parent.apply_update()
            assert (snap_blocked.state, snap_blocked.error, snap_blocked.restart_required) == (
                "error",
                "update_in_progress",
                False,
            )
            assert _git(l2, "rev-parse", "HEAD") == s2_1
        finally:
            (l2 / ".git").chmod(0o755)
            proc.communicate("\n", timeout=5)
