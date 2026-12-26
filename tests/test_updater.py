"""Unit and integration tests for MySky version resolution, auto-updater, CLI, and routes."""

from __future__ import annotations

import asyncio
import http.server
import json
import os
import pathlib
import stat
import subprocess
import sys
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone
from typing import Any
from unittest.mock import patch

import pytest
from fastapi.testclient import TestClient

from mysky import BuildInfo, __version__, format_version_string, resolve_build_info
from mysky.cli import main as cli_main
from mysky.config import (
    AppSettings,
    UpdateSettings,
    validate_update_api_url,
    validate_update_repo,
)
from mysky.ui_server import UI_TOKEN_HEADER, create_ui_app
from mysky.updater import (
    DEFAULT_BUILD_INFO_FILENAME,
    UPDATE_STATE_FILENAME,
    UpdateBusyError,
    UpdateManager,
    compare_versions,
    is_newer_version,
    parse_version_tuple,
)

EXPECTED_SNAPSHOT_KEYS: frozenset[str] = frozenset(
    {
        "state",
        "repo",
        "channel",
        "auto_update_enabled",
        "auto_update_interval_hours",
        "current_version",
        "current_commit",
        "current_released_at",
        "latest_version",
        "latest_tag",
        "latest_commit",
        "latest_released_at",
        "release_notes",
        "release_url",
        "update_available",
        "restart_required",
        "can_auto_apply",
        "dirty_working_tree",
        "busy_deferred",
        "last_checked_at",
        "next_check_at",
        "last_updated_at",
        "message",
        "error",
    }
)


def _git(cwd: pathlib.Path, *args: str, env: dict[str, str] | None = None) -> str:
    merged_env = os.environ.copy()
    merged_env["GIT_TERMINAL_PROMPT"] = "0"
    if env:
        merged_env.update(env)
    proc = subprocess.run(
        ["git", "-C", str(cwd), *args],
        stdin=subprocess.DEVNULL,
        capture_output=True,
        text=True,
        env=merged_env,
        check=True,
    )
    return proc.stdout.strip()


def _init_git_repo(
    path: pathlib.Path,
    *,
    commit_date: str = "2026-12-24T00:26:09+08:00",
    files: dict[str, str] | None = None,
) -> str:
    path.mkdir(parents=True, exist_ok=True)
    _git(path, "init", "-b", "main")
    _git(path, "config", "user.name", "Test User")
    _git(path, "config", "user.email", "test@example.invalid")
    initial_files = files or {
        ".gitignore": ".env\n.mysky/\n.venv/\ndesktop/node_modules/\ndesktop/dist/\n",
        "README.md": "# MySky test repo\n",
    }
    for rel, content in initial_files.items():
        target = path / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
    _git(path, "add", "-A")
    _git(
        path,
        "commit",
        "-m",
        "initial commit",
        env={"GIT_AUTHOR_DATE": commit_date, "GIT_COMMITTER_DATE": commit_date},
    )
    return _git(path, "rev-parse", "HEAD")


def _setup_origin_and_clone(
    tmp_path: pathlib.Path,
    *,
    initial_files: dict[str, str] | None = None,
) -> tuple[pathlib.Path, pathlib.Path, pathlib.Path, str]:
    """Create a bare `origin`, a `pusher` worktree, and a `local` client clone."""
    bare = tmp_path / "origin.git"
    bare.mkdir(parents=True, exist_ok=True)
    _git(bare, "init", "--bare", "-b", "main")

    pusher = tmp_path / "pusher"
    first_sha = _init_git_repo(pusher, files=initial_files)
    _git(pusher, "remote", "add", "origin", str(bare))
    _git(pusher, "push", "-u", "origin", "main")

    local = tmp_path / "local"
    subprocess.run(
        ["git", "clone", "-q", str(bare), str(local)],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    _git(local, "config", "user.name", "Local User")
    _git(local, "config", "user.email", "local@example.invalid")
    return bare, pusher, local, first_sha


class _FakeGitHubServer:
    """Real loopback HTTP server simulating GitHub Releases / commits endpoints."""

    def __init__(self, routes: dict[str, tuple[int, dict[str, Any], dict[str, str]]]) -> None:
        self.routes = dict(routes)
        self.requests: list[tuple[str, dict[str, str]]] = []
        self.delay_s: float = 0.0
        self._lock = threading.Lock()
        server_ref = self

        class _Handler(http.server.BaseHTTPRequestHandler):
            def do_GET(self) -> None:
                if server_ref.delay_s > 0:
                    time.sleep(server_ref.delay_s)
                with server_ref._lock:
                    server_ref.requests.append((self.path, dict(self.headers.items())))
                    entry = server_ref.routes.get(self.path)
                if entry is None:
                    self.send_response(404)
                    self.send_header("Content-Type", "application/json")
                    self.end_headers()
                    self.wfile.write(b'{"message": "Not Found"}')
                    return
                status, body, extra_headers = entry
                self.send_response(status)
                for hk, hv in extra_headers.items():
                    self.send_header(hk, hv)
                if status in {301, 302, 303, 307, 308}:
                    self.end_headers()
                    return
                raw = json.dumps(body).encode("utf-8")
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

            def log_message(self, format: str, *args: object) -> None:
                return

        self._httpd = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True)

    @property
    def base_url(self) -> str:
        port = self._httpd.server_address[1]
        return f"http://127.0.0.1:{port}"

    def __enter__(self) -> _FakeGitHubServer:
        self._thread.start()
        return self

    def __exit__(self, *args: object) -> None:
        self._httpd.shutdown()
        self._httpd.server_close()
        self._thread.join(timeout=3.0)


def _write_exec_py_stub(directory: pathlib.Path, stem: str, py_body: str) -> pathlib.Path:
    """Write a cross-platform executable stub invoking `sys.executable` (POSIX shebang / Win32 .cmd)."""
    script_path = directory / f"{stem}.py"
    script_path.write_text(f"#!{sys.executable}\n{py_body}", encoding="utf-8")
    if sys.platform == "win32":
        wrapper = directory / f"{stem}.cmd"
        wrapper.write_text(f'@"{sys.executable}" "{script_path}" %*\r\n', encoding="utf-8")
        return wrapper
    os.chmod(script_path, 0o755)
    return script_path


def _write_fake_npm(
    tmp_path: pathlib.Path,
    *,
    fail_on: str = "",
) -> tuple[pathlib.Path, pathlib.Path]:
    """Create a real executable stub `npm` script that records invocations to a log file."""
    log_path = tmp_path / "npm_calls.jsonl"
    exe_path = _write_exec_py_stub(
        tmp_path,
        "fake_npm",
        "import json, os, pathlib, sys\n"
        f"log_path = pathlib.Path({str(log_path)!r})\n"
        "args = sys.argv[1:]\n"
        "entry = {\n"
        "    'args': args,\n"
        "    'cwd': os.getcwd(),\n"
        "    'skip_electron': os.environ.get('ELECTRON_SKIP_BINARY_DOWNLOAD', ''),\n"
        "}\n"
        "with log_path.open('a', encoding='utf-8') as fh:\n"
        "    fh.write(json.dumps(entry) + '\\n')\n"
        f"fail_on = {fail_on!r}\n"
        "if fail_on and fail_on in ' '.join(args):\n"
        "    sys.stderr.write('simulated build failure\\n')\n"
        "    sys.exit(1)\n"
        "sys.exit(0)\n",
    )
    return exe_path, log_path


def test_version_resolution_git_build_info_and_fallback(tmp_path: pathlib.Path) -> None:
    repo = tmp_path / "ver_repo"
    sha1 = _init_git_repo(repo, commit_date="2026-12-24T00:26:09+08:00")
    info1 = resolve_build_info(repo)
    assert info1.source == "git"
    assert info1.version == "0.1.1"
    assert info1.commit == sha1[:8].lower()
    assert info1.released_at == "2026-12-23T16:26:09Z"
    assert format_version_string(repo) == f"mysky 0.1.1 ({sha1[:8].lower()}, 2026-12-23T16:26:09Z)"

    (repo / "README.md").write_text("# Updated\n", encoding="utf-8")
    _git(repo, "add", "README.md")
    _git(
        repo,
        "commit",
        "-m",
        "second commit",
        env={
            "GIT_AUTHOR_DATE": "2026-12-24T01:00:00+08:00",
            "GIT_COMMITTER_DATE": "2026-12-24T01:00:00+08:00",
        },
    )
    sha2 = _git(repo, "rev-parse", "HEAD")
    info2 = resolve_build_info(repo)
    assert info2.version == "0.1.2"
    assert info2.commit == sha2[:8].lower()
    assert info2.released_at == "2026-12-23T17:00:00Z"

    # Non-git directory with `.mysky_build_info.json` resolves packaged build metadata.
    packaged = tmp_path / "packaged"
    packaged.mkdir()
    (packaged / DEFAULT_BUILD_INFO_FILENAME).write_text(
        json.dumps(
            {
                "version": "v0.1.120",
                "commit": "abcdef123456",
                "released_at": "2026-12-24T02:00:00+00:00",
            }
        ),
        encoding="utf-8",
    )
    pkg_info = resolve_build_info(packaged)
    assert pkg_info.source == "build_info"
    assert pkg_info.version == "0.1.120"
    assert pkg_info.commit == "abcdef12"
    assert pkg_info.released_at == "2026-12-24T02:00:00Z"

    # Bare non-git directory falls back cleanly to package `__version__`.
    plain = tmp_path / "plain"
    plain.mkdir()
    fallback = resolve_build_info(plain)
    assert fallback == BuildInfo(version=__version__, commit="", released_at=None, source="package")
    assert fallback.format_cli_version() == f"mysky {__version__}"


def test_version_comparison_and_config_validation(monkeypatch: pytest.MonkeyPatch) -> None:
    assert parse_version_tuple("v0.1.109") == (0, 1, 109)
    assert parse_version_tuple("0.1.108") == (0, 1, 108)
    assert parse_version_tuple("invalid") is None
    assert is_newer_version("v0.1.109", "0.1.108") is True
    assert is_newer_version("0.1.10", "0.1.9") is True
    assert is_newer_version("v0.1.108", "0.1.108") is False
    assert is_newer_version("v0.1.107", "0.1.108") is False
    assert compare_versions("0.1.109", "0.1.109-rc.1") == 1
    assert compare_versions("0.1.109-rc.2", "0.1.109-rc.1") == 1

    # Repo and URL security validators
    assert validate_update_repo("MINT-SJTU/MySky") == "MINT-SJTU/MySky"
    with pytest.raises(ValueError, match="Invalid update repository"):
        validate_update_repo("../escape")
    assert validate_update_api_url("https://api.github.com/") == "https://api.github.com"
    assert validate_update_api_url("http://127.0.0.1:8000/") == "http://127.0.0.1:8000"
    with pytest.raises(ValueError, match="loopback"):
        validate_update_api_url("http://example.invalid")
    with pytest.raises(ValueError, match="embedded credentials"):
        validate_update_api_url("https://user:pass@api.github.com")
    with pytest.raises(ValueError, match="query"):
        validate_update_api_url("https://api.github.com?token=abc")
    with pytest.raises(ValueError, match="Unsupported update API URL scheme"):
        validate_update_api_url("file:///etc/passwd")

    # Environment parsing
    monkeypatch.setenv("MYSKY_AUTO_UPDATE_ENABLED", "false")
    monkeypatch.setenv("MYSKY_AUTO_UPDATE_INTERVAL_HOURS", "6")
    monkeypatch.setenv("MYSKY_AUTO_UPDATE_CHANNEL", "main")
    monkeypatch.setenv("MYSKY_UPDATE_REPO", "MINT-SJTU/MySky")
    monkeypatch.setenv("MYSKY_AUTO_UPDATE_STARTUP_DELAY_S", "5")
    upd = UpdateSettings.from_env()
    assert upd.enabled is False
    assert upd.interval_hours == 6
    assert upd.channel == "main"
    assert upd.startup_delay_s == 5.0

    monkeypatch.setenv("MYSKY_AUTO_UPDATE_INTERVAL_HOURS", "5")
    with pytest.raises(ValueError, match="0, 6, 12, 24"):
        UpdateSettings.from_env()


async def test_check_release_no_404_main_fallback_redirects_and_persistence(
    tmp_path: pathlib.Path,
) -> None:
    repo = tmp_path / "repo"
    sha1 = _init_git_repo(repo, commit_date="2026-12-23T10:00:00Z")
    state_dir = tmp_path / "state"

    # 1. Release channel with newer release tag + User-Agent check + 0600 atomic persistence.
    release_routes = {
        "/repos/MINT-SJTU/MySky/releases/latest": (
            200,
            {
                "tag_name": "v0.1.5",
                "published_at": "2026-12-23T12:00:00Z",
                "body": "Bug fixes and updater support.",
                "html_url": "https://github.com/MINT-SJTU/MySky/releases/tag/v0.1.5",
                "target_commitish": "main",
            },
            {},
        ),
    }
    with _FakeGitHubServer(release_routes) as srv:
        mgr = UpdateManager(
            UpdateSettings(api_base_url=srv.base_url, channel="release"),
            state_dir=state_dir,
            repo_root=repo,
        )
        snap = await mgr.check_for_updates(auto_apply=False)
        assert set(snap.to_dict().keys()) == EXPECTED_SNAPSHOT_KEYS
        assert snap.state == "update_available"
        assert snap.update_available is True
        assert snap.current_version == "0.1.1"
        assert snap.current_commit == sha1[:8].lower()
        assert snap.latest_version == "0.1.5"
        assert snap.latest_tag == "v0.1.5"
        assert snap.latest_commit is None
        assert snap.latest_released_at == "2026-12-23T12:00:00Z"
        assert snap.release_notes == "Bug fixes and updater support."
        assert snap.release_url == "https://github.com/MINT-SJTU/MySky/releases/tag/v0.1.5"
        assert snap.last_checked_at is not None
        assert snap.next_check_at is not None
        assert len(srv.requests) == 1
        req_headers = {k.lower(): v for k, v in srv.requests[0][1].items()}
        assert req_headers["user-agent"] == "MySky/0.1.1"

        state_file = state_dir / UPDATE_STATE_FILENAME
        assert state_file.is_file()
        if sys.platform != "win32":
            assert stat.S_IMODE(state_dir.stat().st_mode) == 0o700
            assert stat.S_IMODE(state_file.stat().st_mode) == 0o600

        # Reload into a new manager preserves persisted snapshot.
        mgr_reloaded = UpdateManager(
            UpdateSettings(api_base_url=srv.base_url, channel="release"),
            state_dir=state_dir,
            repo_root=repo,
        )
        assert mgr_reloaded.snapshot().latest_version == "0.1.5"
        assert mgr_reloaded.snapshot().update_available is True

    # 2. Release channel returns `up_to_date` (no fallback to `/branches/main` or `/commits/main`) when `/releases/latest` is 404.
    newer_sha = "deadbeef1234567890abcdef1234567890abcdef"
    no_release_routes = {
        "/repos/MINT-SJTU/MySky/branches/main": (
            200,
            {
                "name": "main",
                "commit": {
                    "sha": newer_sha,
                    "html_url": f"https://github.com/MINT-SJTU/MySky/commit/{newer_sha}",
                    "commit": {
                        "message": "feat: unreleased main commit",
                        "committer": {"date": "2026-12-23T15:00:00Z"},
                    },
                },
            },
            {},
        ),
    }
    with _FakeGitHubServer(no_release_routes) as srv:
        mgr = UpdateManager(
            UpdateSettings(api_base_url=srv.base_url, channel="release"),
            state_dir=tmp_path / "state_no_release",
            repo_root=repo,
        )
        snap = await mgr.check_for_updates(auto_apply=False)
        assert snap.state == "up_to_date"
        assert snap.update_available is False
        assert snap.latest_version is None
        assert snap.latest_tag is None
        assert snap.latest_commit is None
        assert snap.latest_released_at is None
        assert snap.release_notes == ""
        assert snap.release_url is None
        assert snap.message == "暂无正式发版，当前版本无需更新。"
        assert [p for p, _ in srv.requests] == ["/repos/MINT-SJTU/MySky/releases/latest"]

        # Manual apply on `release` channel with 404 also stays cleanly `up_to_date` without touching git.
        applied_none = await mgr.apply_update()
        assert applied_none.state == "up_to_date"
        assert applied_none.update_available is False
        assert applied_none.message == "暂无正式发版，当前版本无需更新。"
        assert _git(repo, "rev-parse", "HEAD") == sha1
        assert all(p == "/repos/MINT-SJTU/MySky/releases/latest" for p, _ in srv.requests)

    # 3. `main` channel skips `/releases/latest`, tracks newer commits, and recognizes up-to-date SHA.
    with _FakeGitHubServer(no_release_routes) as srv:
        mgr_main_new = UpdateManager(
            UpdateSettings(api_base_url=srv.base_url, channel="main"),
            state_dir=tmp_path / "state_main_new",
            repo_root=repo,
        )
        snap_main_new = await mgr_main_new.check_for_updates(auto_apply=False)
        assert snap_main_new.state == "update_available"
        assert snap_main_new.update_available is True
        assert snap_main_new.latest_commit == "deadbeef"
        assert snap_main_new.latest_released_at == "2026-12-23T15:00:00Z"
        assert snap_main_new.release_notes == "feat: unreleased main commit"
        assert snap_main_new.release_url == f"https://github.com/MINT-SJTU/MySky/commit/{newer_sha}"
        assert [p for p, _ in srv.requests] == ["/repos/MINT-SJTU/MySky/branches/main"]

    same_sha_routes = {
        "/repos/MINT-SJTU/MySky/branches/main": (
            200,
            {
                "name": "main",
                "commit": {
                    "sha": sha1,
                    "html_url": f"https://github.com/MINT-SJTU/MySky/commit/{sha1}",
                    "commit": {
                        "message": "initial commit",
                        "committer": {"date": "2026-12-23T10:00:00Z"},
                    },
                },
            },
            {},
        ),
    }
    with _FakeGitHubServer(same_sha_routes) as srv:
        mgr = UpdateManager(
            UpdateSettings(api_base_url=srv.base_url, channel="main"),
            state_dir=tmp_path / "state_main",
            repo_root=repo,
        )
        snap = await mgr.check_for_updates(auto_apply=False)
        assert snap.state == "up_to_date"
        assert snap.update_available is False
        assert snap.latest_commit == sha1[:8].lower()
        assert [p for p, _ in srv.requests] == ["/repos/MINT-SJTU/MySky/branches/main"]

    # 3b. `main` channel falls back to `/commits/main` only when `/branches/main` returns 404.
    legacy_commit_routes = {
        "/repos/MINT-SJTU/MySky/commits/main": (
            200,
            {
                "sha": newer_sha,
                "html_url": f"https://github.com/MINT-SJTU/MySky/commit/{newer_sha}",
                "commit": {
                    "message": "legacy commit endpoint",
                    "committer": {"date": "2026-12-23T16:00:00Z"},
                },
            },
            {},
        ),
    }
    with _FakeGitHubServer(legacy_commit_routes) as srv:
        mgr_fb = UpdateManager(
            UpdateSettings(api_base_url=srv.base_url, channel="main"),
            state_dir=tmp_path / "state_main_fallback",
            repo_root=repo,
        )
        snap_fb = await mgr_fb.check_for_updates(auto_apply=False)
        assert snap_fb.state == "update_available"
        assert snap_fb.latest_commit == "deadbeef"
        assert snap_fb.release_notes == "legacy commit endpoint"
        assert [p for p, _ in srv.requests] == [
            "/repos/MINT-SJTU/MySky/branches/main",
            "/repos/MINT-SJTU/MySky/commits/main",
        ]

    # 4. Cross-host redirect is blocked while same-origin redirect is allowed.
    redirect_routes = {
        "/repos/MINT-SJTU/MySky/releases/latest": (
            302,
            {},
            {"Location": "https://evil.invalid/hijack"},
        ),
    }
    with _FakeGitHubServer(redirect_routes) as srv:
        mgr = UpdateManager(
            UpdateSettings(api_base_url=srv.base_url, channel="release"),
            state_dir=tmp_path / "state_redir",
            repo_root=repo,
        )
        snap = await mgr.check_for_updates(auto_apply=False)
        assert snap.state == "error"
        assert snap.error == "cross_host_redirect_blocked"
        assert str(tmp_path) not in snap.message
        assert str(tmp_path) not in snap.error

    same_origin_routes = {
        "/repos/MINT-SJTU/MySky/releases/latest": (
            302,
            {},
            {"Location": "/v2/latest"},
        ),
        "/v2/latest": (
            200,
            {
                "tag_name": "v0.1.1",
                "published_at": "2026-12-23T10:00:00Z",
                "body": "Current release",
                "html_url": "https://github.com/MINT-SJTU/MySky/releases/tag/v0.1.1",
            },
            {},
        ),
    }
    with _FakeGitHubServer(same_origin_routes) as srv:
        mgr = UpdateManager(
            UpdateSettings(api_base_url=srv.base_url, channel="release"),
            state_dir=tmp_path / "state_same_orig",
            repo_root=repo,
        )
        snap = await mgr.check_for_updates(auto_apply=False)
        assert snap.state == "up_to_date"
        assert snap.update_available is False


async def test_git_fast_forward_update_preserves_local_files_and_clears_restart_after_reboot(
    tmp_path: pathlib.Path,
) -> None:
    _bare, pusher, local, _first_sha = _setup_origin_and_clone(tmp_path)
    state_dir = local / ".mysky"
    state_dir.mkdir(parents=True, exist_ok=True)
    (local / ".env").write_text("MYSKY_MAX_FPS=4.0\n", encoding="utf-8")
    (state_dir / "ui_settings.json").write_text('{"revision": 3}\n', encoding="utf-8")
    (local / ".venv").mkdir()
    (local / ".venv" / "marker.txt").write_text("keep-venv\n", encoding="utf-8")

    # Push a new tagged release commit to origin.
    (pusher / "README.md").write_text("# MySky v0.1.2\n", encoding="utf-8")
    _git(pusher, "add", "README.md")
    _git(
        pusher,
        "commit",
        "-m",
        "release v0.1.2",
        env={
            "GIT_AUTHOR_DATE": "2026-12-23T18:00:00Z",
            "GIT_COMMITTER_DATE": "2026-12-23T18:00:00Z",
        },
    )
    new_sha = _git(pusher, "rev-parse", "HEAD")
    _git(pusher, "tag", "-a", "v0.1.2", "-m", "Release v0.1.2")
    _git(pusher, "push", "origin", "main", "refs/tags/v0.1.2")

    routes = {
        "/repos/MINT-SJTU/MySky/releases/latest": (
            200,
            {
                "tag_name": "v0.1.2",
                "published_at": "2026-12-23T18:00:00Z",
                "body": "Release 0.1.2",
                "html_url": "https://github.com/MINT-SJTU/MySky/releases/tag/v0.1.2",
                "target_commitish": new_sha,
            },
            {},
        ),
    }
    with _FakeGitHubServer(routes) as srv:
        mgr = UpdateManager(
            UpdateSettings(api_base_url=srv.base_url, channel="release"),
            state_dir=state_dir,
            repo_root=local,
        )
        checked = await mgr.check_for_updates(auto_apply=False)
        assert checked.state == "update_available"
        assert checked.latest_tag == "v0.1.2"

        applied = await mgr.apply_update()
        assert applied.state == "restart_required"
        assert applied.restart_required is True
        assert applied.update_available is False
        assert applied.last_updated_at is not None
        assert applied.message == "已更新至 v0.1.2，请重启 MySky 生效"
        assert _git(local, "rev-parse", "HEAD") == new_sha
        assert (local / "README.md").read_text(encoding="utf-8") == "# MySky v0.1.2\n"
        # Untracked ignored local state is completely preserved.
        assert (local / ".env").read_text(encoding="utf-8") == "MYSKY_MAX_FPS=4.0\n"
        assert (state_dir / "ui_settings.json").read_text(encoding="utf-8") == '{"revision": 3}\n'
        assert (local / ".venv" / "marker.txt").read_text(encoding="utf-8") == "keep-venv\n"

        # Calling apply_update() again before restart is idempotent.
        again = await mgr.apply_update()
        assert again.state == "restart_required"
        assert again.restart_required is True

        # After restarting into the updated checkout, restart_required clears automatically.
        restarted = UpdateManager(
            UpdateSettings(api_base_url=srv.base_url, channel="release"),
            state_dir=state_dir,
            repo_root=local,
        )
        assert restarted.build_info.version == "0.1.2"
        assert restarted.snapshot().restart_required is False
        assert restarted.snapshot().state == "up_to_date"
        assert restarted.snapshot().last_updated_at == applied.last_updated_at


async def test_dirty_working_tree_and_diverged_branch_and_non_git_protection(
    tmp_path: pathlib.Path,
) -> None:
    _bare, pusher, local, first_sha = _setup_origin_and_clone(tmp_path)

    # Push upstream commit.
    (pusher / "README.md").write_text("# Upstream change\n", encoding="utf-8")
    _git(pusher, "add", "README.md")
    _git(pusher, "commit", "-m", "upstream update")
    _git(pusher, "push", "origin", "main")

    # 1. Dirty tracked edit MUST NOT be overwritten or reset.
    (local / "README.md").write_text("# Local uncommitted edit\n", encoding="utf-8")
    mgr = UpdateManager(
        UpdateSettings(channel="main"),
        state_dir=tmp_path / "state_dirty",
        repo_root=local,
    )
    dirty_res = await mgr.apply_update()
    assert dirty_res.state == "error"
    assert dirty_res.dirty_working_tree is True
    assert dirty_res.restart_required is False
    assert dirty_res.error == "dirty_working_tree"
    assert dirty_res.message == "检测到本地有未提交改动，已跳过更新，请先提交或手动同步"
    assert _git(local, "rev-parse", "HEAD") == first_sha
    assert (local / "README.md").read_text(encoding="utf-8") == "# Local uncommitted edit\n"

    # 2. Commit local edit -> branch diverges from origin -> `--ff-only` refuses safely.
    _git(local, "add", "README.md")
    _git(local, "commit", "-m", "local diverged commit")
    local_head = _git(local, "rev-parse", "HEAD")
    ff_res = await mgr.apply_update()
    assert ff_res.state == "error"
    assert ff_res.dirty_working_tree is False
    assert ff_res.error == "fast_forward_failed"
    assert _git(local, "rev-parse", "HEAD") == local_head

    # 3. Non-git directory sets `can_auto_apply=False`.
    non_git = tmp_path / "not_a_repo"
    non_git.mkdir()
    mgr_plain = UpdateManager(
        UpdateSettings(channel="main"),
        state_dir=tmp_path / "state_plain",
        repo_root=non_git,
    )
    assert mgr_plain.snapshot().can_auto_apply is False
    plain_res = await mgr_plain.apply_update()
    assert plain_res.state == "error"
    assert plain_res.can_auto_apply is False
    assert plain_res.error == "not_a_git_repository"


async def test_desktop_change_triggers_npm_rebuild_and_rolls_back_on_failure(
    tmp_path: pathlib.Path,
) -> None:
    initial_files = {
        ".gitignore": ".env\n.mysky/\n.venv/\ndesktop/node_modules/\ndesktop/dist/\n",
        "desktop/package.json": '{"name": "mysky-desktop", "version": "0.1.0"}\n',
        "desktop/package-lock.json": '{"lockfileVersion": 3}\n',
        "desktop/src/main.ts": "export const ver = 1;\n",
    }
    _bare, pusher, local, first_sha = _setup_origin_and_clone(tmp_path, initial_files=initial_files)
    (local / ".env").write_text("MYSKY_SAFETY_MODE=supervised\n", encoding="utf-8")
    (local / "desktop" / "node_modules").mkdir(parents=True, exist_ok=True)

    # Upstream commit 2: changes desktop/src/main.ts (lockfile unchanged -> isolated rebuild).
    (pusher / "desktop" / "src" / "main.ts").write_text("export const ver = 2;\n", encoding="utf-8")
    _git(pusher, "add", "-A")
    _git(pusher, "commit", "-m", "update desktop UI")
    second_sha = _git(pusher, "rev-parse", "HEAD")
    _git(pusher, "push", "origin", "main")

    # Case A: `npm run build:web` fails in isolated staging dir -> HEAD never moves and live
    # `desktop/node_modules` stays untouched!
    (local / "desktop" / "node_modules" / "electron").mkdir(parents=True, exist_ok=True)
    (local / "desktop" / "node_modules" / "electron" / "path.txt").write_text(
        "electron-bin\n", encoding="utf-8"
    )
    fail_bin_dir = tmp_path / "fail_bin"
    fail_bin_dir.mkdir(exist_ok=True)
    npm_fail, fail_log = _write_fake_npm(fail_bin_dir, fail_on="build:web")

    mgr_fail = UpdateManager(
        UpdateSettings(channel="main"),
        state_dir=tmp_path / "state_fail",
        repo_root=local,
        npm_executable=str(npm_fail),
    )
    res_fail = await mgr_fail.apply_update()
    assert res_fail.state == "error"
    assert res_fail.restart_required is False
    assert res_fail.error == "npm_build_failed"
    assert "保留" in res_fail.message
    assert _git(local, "rev-parse", "HEAD") == first_sha
    assert (local / "desktop" / "src" / "main.ts").read_text(encoding="utf-8") == (
        "export const ver = 1;\n"
    )
    assert (local / ".env").read_text(encoding="utf-8") == "MYSKY_SAFETY_MODE=supervised\n"
    assert (local / "desktop" / "node_modules" / "electron" / "path.txt").read_text(
        encoding="utf-8"
    ) == "electron-bin\n"
    fail_calls = [json.loads(line) for line in fail_log.read_text(encoding="utf-8").splitlines()]
    assert [c["args"] for c in fail_calls] == [["run", "build:web"]]
    assert all(c["skip_electron"] == "1" for c in fail_calls)

    # Case B: `npm` succeeds -> update completes and sets `restart_required=True`.
    ok_bin_dir = tmp_path / "ok_bin"
    ok_bin_dir.mkdir(exist_ok=True)
    npm_ok, ok_log = _write_fake_npm(ok_bin_dir)
    mgr_ok = UpdateManager(
        UpdateSettings(channel="main"),
        state_dir=tmp_path / "state_ok",
        repo_root=local,
        npm_executable=str(npm_ok),
    )
    res_ok = await mgr_ok.apply_update()
    assert res_ok.state == "restart_required"
    assert res_ok.restart_required is True
    assert res_ok.message == "已更新至 v0.1.2，请重启 MySky 生效"
    assert _git(local, "rev-parse", "HEAD") == second_sha
    assert (local / "desktop" / "src" / "main.ts").read_text(encoding="utf-8") == (
        "export const ver = 2;\n"
    )
    ok_calls = [json.loads(line) for line in ok_log.read_text(encoding="utf-8").splitlines()]
    assert [c["args"] for c in ok_calls] == [["run", "build:web"]]


async def test_single_flight_concurrency_notify_only_and_busy_guard(
    tmp_path: pathlib.Path,
) -> None:
    _bare, pusher, local, first_sha = _setup_origin_and_clone(tmp_path)
    (pusher / "README.md").write_text("# v2\n", encoding="utf-8")
    _git(pusher, "add", "README.md")
    _git(
        pusher,
        "commit",
        "-m",
        "v2",
        env={
            "GIT_AUTHOR_DATE": "2026-12-23T19:00:00Z",
            "GIT_COMMITTER_DATE": "2026-12-23T19:00:00Z",
        },
    )
    sha2 = _git(pusher, "rev-parse", "HEAD")
    _git(pusher, "push", "origin", "main")

    routes = {
        "/repos/MINT-SJTU/MySky/branches/main": (
            200,
            {
                "name": "main",
                "commit": {
                    "sha": sha2,
                    "html_url": f"https://github.com/MINT-SJTU/MySky/commit/{sha2}",
                    "commit": {
                        "message": "v2",
                        "committer": {"date": "2026-12-23T19:00:00Z"},
                    },
                },
            },
            {},
        ),
    }
    busy_flag = [False]
    with _FakeGitHubServer(routes) as srv:
        srv.delay_s = 0.08
        mgr = UpdateManager(
            UpdateSettings(api_base_url=srv.base_url, channel="main"),
            state_dir=tmp_path / "state_conc",
            repo_root=local,
            is_busy=lambda: busy_flag[0],
        )
        # Two simultaneous checks coalesce into one request and NEVER auto-apply (even when idle).
        s1, s2 = await asyncio.gather(
            mgr.check_for_updates(auto_apply=True),
            mgr.check_for_updates(auto_apply=False),
        )
        assert len(srv.requests) == 1
        assert s1.state == "update_available"
        assert s2.state == "update_available"
        assert s1.update_available is True
        assert s1.busy_deferred is False
        assert s2.busy_deferred is False
        assert _git(local, "rev-parse", "HEAD") == first_sha

        # Explicit apply while busy raises UpdateBusyError without deferring a silent install.
        busy_flag[0] = True
        with pytest.raises(UpdateBusyError) as busy_exc:
            await mgr.apply_update()
        assert busy_exc.value.snapshot.busy_deferred is False
        assert _git(local, "rev-parse", "HEAD") == first_sha

        # Once idle, notify_hub_idle() is a safe no-op and NEVER silently applies updates.
        busy_flag[0] = False
        mgr.notify_hub_idle()
        await asyncio.sleep(0.15)
        assert mgr.snapshot().state == "update_available"
        assert mgr.snapshot().restart_required is False
        assert mgr.snapshot().busy_deferred is False
        assert _git(local, "rev-parse", "HEAD") == first_sha

        # Only an explicit user-triggered apply_update() while idle advances HEAD.
        applied = await mgr.apply_update()
        assert applied.state == "restart_required"
        assert applied.restart_required is True
        assert applied.busy_deferred is False
        assert _git(local, "rev-parse", "HEAD") == sha2


def test_ui_server_update_routes_auth_settings_health_and_409_busy(
    tmp_path: pathlib.Path,
) -> None:
    _bare, pusher, local, first_sha = _setup_origin_and_clone(tmp_path)
    (pusher / "README.md").write_text("# Release 2\n", encoding="utf-8")
    _git(pusher, "add", "README.md")
    _git(
        pusher,
        "commit",
        "-m",
        "release 2",
        env={
            "GIT_AUTHOR_DATE": "2026-12-23T20:00:00Z",
            "GIT_COMMITTER_DATE": "2026-12-23T20:00:00Z",
        },
    )
    sha2 = _git(pusher, "rev-parse", "HEAD")
    _git(pusher, "tag", "v0.1.2")
    _git(pusher, "push", "origin", "main", "refs/tags/v0.1.2")

    routes = {
        "/repos/MINT-SJTU/MySky/releases/latest": (
            200,
            {
                "tag_name": "v0.1.2",
                "published_at": "2026-12-23T20:00:00Z",
                "body": "Notes for 0.1.2",
                "html_url": "https://github.com/MINT-SJTU/MySky/releases/tag/v0.1.2",
                "target_commitish": sha2,
            },
            {},
        ),
    }

    with _FakeGitHubServer(routes) as srv:
        state_dir = tmp_path / "ui_state"
        busy_box = [False]
        upd_mgr = UpdateManager(
            UpdateSettings(api_base_url=srv.base_url, channel="release"),
            state_dir=state_dir,
            repo_root=local,
            is_busy=lambda: busy_box[0],
        )
        cfg = replace(
            AppSettings(),
            update=UpdateSettings(api_base_url=srv.base_url, channel="release"),
        )
        app = create_ui_app(
            cfg,
            virtual_runtime=True,
            state_dir=state_dir,
            ui_token="tok-updater-test",
            update_manager=upd_mgr,
            auto_update_background=False,
        )
        headers = {UI_TOKEN_HEADER: "tok-updater-test"}

        with TestClient(app) as client:
            # 1. Auth & cross-origin security boundaries on all update routes.
            assert client.get("/api/update/status").status_code == 401
            assert client.post("/api/update/check").status_code == 401
            assert client.post("/api/update/apply").status_code == 401
            assert (
                client.get(
                    "/api/update/status",
                    headers={**headers, "Origin": "https://evil.invalid"},
                ).status_code
                == 403
            )

            # 2. `/api/health` includes version/commit/released_at/update with zero network I/O.
            health = client.get("/api/health", headers=headers)
            assert health.status_code == 200
            hdata = health.json()
            assert hdata["version"] == "0.1.1"
            assert hdata["commit"] == first_sha[:8].lower()
            assert hdata["released_at"] == "2026-12-23T16:26:09Z"
            assert set(hdata["update"].keys()) == EXPECTED_SNAPSHOT_KEYS
            assert hdata["update"]["state"] == "idle"
            assert str(tmp_path) not in health.text
            assert len(srv.requests) == 0

            # 3. `UiSettings` exposes, validates, and persists the 3 auto-update fields.
            s0 = client.get("/api/settings", headers=headers).json()
            assert s0["auto_update_enabled"] is True
            assert s0["auto_update_interval_hours"] == 24
            assert s0["auto_update_channel"] == "release"

            # Reject invalid interval hours (5, bool) and invalid channel with 422.
            assert (
                client.put(
                    "/api/settings",
                    headers=headers,
                    json={"expected_revision": s0["revision"], "auto_update_interval_hours": 5},
                ).status_code
                == 422
            )
            assert (
                client.put(
                    "/api/settings",
                    headers=headers,
                    json={"expected_revision": s0["revision"], "auto_update_interval_hours": False},
                ).status_code
                == 422
            )
            assert (
                client.put(
                    "/api/settings",
                    headers=headers,
                    json={"expected_revision": s0["revision"], "auto_update_channel": "nightly"},
                ).status_code
                == 422
            )

            s1_resp = client.put(
                "/api/settings",
                headers=headers,
                json={
                    "expected_revision": s0["revision"],
                    "auto_update_enabled": False,
                    "auto_update_interval_hours": 12,
                    "auto_update_channel": "main",
                },
            )
            assert s1_resp.status_code == 200
            s1 = s1_resp.json()
            assert s1["auto_update_enabled"] is False
            assert s1["auto_update_interval_hours"] == 12
            assert s1["auto_update_channel"] == "main"

            st_after_cfg = client.get("/api/update/status", headers=headers).json()
            assert st_after_cfg["auto_update_enabled"] is False
            assert st_after_cfg["auto_update_interval_hours"] == 12
            assert st_after_cfg["channel"] == "main"

            # Switch back to release channel for check + apply tests.
            s2 = client.put(
                "/api/settings",
                headers=headers,
                json={
                    "expected_revision": s1["revision"],
                    "auto_update_enabled": True,
                    "auto_update_interval_hours": 24,
                    "auto_update_channel": "release",
                },
            ).json()
            assert s2["auto_update_channel"] == "release"

            # 4. `POST /api/update/check` forbids extra body fields, supports empty body,
            #    and remains strictly notify-only even if `auto_apply=True` is passed.
            bad_check = client.post(
                "/api/update/check",
                headers=headers,
                json={"auto_apply": False, "unknown_key": 1},
            )
            assert bad_check.status_code == 422

            chk = client.post("/api/update/check", headers=headers, json={"auto_apply": True})
            assert chk.status_code == 200
            chk_data = chk.json()
            assert chk_data["state"] == "update_available"
            assert chk_data["latest_tag"] == "v0.1.2"
            assert chk_data["restart_required"] is False
            assert _git(local, "rev-parse", "HEAD") == first_sha

            # 5. `POST /api/update/apply` returns HTTP 409 when hub reports active task,
            #    and becoming idle NEVER triggers an automatic install.
            busy_box[0] = True
            busy_resp = client.post("/api/update/apply", headers=headers)
            assert busy_resp.status_code == 409
            busy_body = busy_resp.json()
            assert busy_body["detail"] == "当前有任务正在运行，请停止后再更新。"
            assert set(busy_body["status"].keys()) == EXPECTED_SNAPSHOT_KEYS
            assert busy_body["status"]["busy_deferred"] is False
            assert _git(local, "rev-parse", "HEAD") == first_sha

            # 6. Transitioning to idle leaves HEAD unchanged until user explicitly applies.
            busy_box[0] = False
            upd_mgr.notify_hub_idle()
            time.sleep(0.1)
            assert _git(local, "rev-parse", "HEAD") == first_sha
            st_idle = client.get("/api/update/status", headers=headers).json()
            assert st_idle["state"] == "update_available"

            ok_apply = client.post("/api/update/apply", headers=headers)
            assert ok_apply.status_code == 200
            apply_data = ok_apply.json()
            assert apply_data["state"] == "restart_required"
            assert apply_data["restart_required"] is True
            assert apply_data["message"] == "已更新至 v0.1.2，请重启 MySky 生效"
            assert _git(local, "rev-parse", "HEAD") == sha2


def test_background_scheduler_notify_only_and_cancels_cleanly(
    tmp_path: pathlib.Path,
) -> None:
    _bare, pusher, local, first_sha = _setup_origin_and_clone(tmp_path)
    (pusher / "README.md").write_text("# Release v0.1.2\n", encoding="utf-8")
    _git(pusher, "add", "README.md")
    _git(
        pusher,
        "commit",
        "-m",
        "release v0.1.2",
        env={
            "GIT_AUTHOR_DATE": "2026-12-23T18:00:00Z",
            "GIT_COMMITTER_DATE": "2026-12-23T18:00:00Z",
        },
    )
    sha2 = _git(pusher, "rev-parse", "HEAD")
    _git(pusher, "tag", "v0.1.2")
    _git(pusher, "push", "origin", "main", "refs/tags/v0.1.2")

    routes = {
        "/repos/MINT-SJTU/MySky/releases/latest": (
            200,
            {
                "tag_name": "v0.1.2",
                "published_at": "2026-12-23T18:00:00Z",
                "body": "New official release",
                "html_url": "https://github.com/MINT-SJTU/MySky/releases/tag/v0.1.2",
                "target_commitish": sha2,
            },
            {},
        ),
    }

    with _FakeGitHubServer(routes) as srv:
        state_dir = tmp_path / "bg_state"
        upd_cfg = UpdateSettings(
            enabled=True,
            interval_hours=6,
            channel="release",
            api_base_url=srv.base_url,
            startup_delay_s=0.05,
        )
        upd_mgr = UpdateManager(upd_cfg, state_dir=state_dir, repo_root=local)
        app = create_ui_app(
            replace(AppSettings(), update=upd_cfg),
            virtual_runtime=True,
            state_dir=state_dir,
            ui_token="tok-bg",
            update_manager=upd_mgr,
            auto_update_background=True,
        )
        headers = {UI_TOKEN_HEADER: "tok-bg"}
        with TestClient(app) as client:
            deadline = time.monotonic() + 3.0
            st: dict[str, Any] = {}
            while time.monotonic() < deadline:
                st = client.get("/api/update/status", headers=headers).json()
                if st.get("last_checked_at") is not None:
                    break
                time.sleep(0.05)
            # Background loop only notifies (`update_available`) and NEVER auto-installs.
            assert st["state"] == "update_available"
            assert st["update_available"] is True
            assert st["latest_tag"] == "v0.1.2"
            assert st["restart_required"] is False
            assert st["busy_deferred"] is False
            assert st["last_checked_at"] is not None
            assert st["next_check_at"] is not None
            assert len(srv.requests) >= 1
            upd_mgr.notify_hub_idle()
            time.sleep(0.15)
            assert _git(local, "rev-parse", "HEAD") == first_sha
            st_after = client.get("/api/update/status", headers=headers).json()
            assert st_after["restart_required"] is False

        # Verify background task stopped cleanly on shutdown.
        assert upd_mgr._bg_task is None
        assert upd_mgr._closed is True


def test_cli_version_and_update_subcommand(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    # `--version` exits 0 and prints version + commit + timestamp.
    with pytest.raises(SystemExit) as exc_info:
        cli_main(["--version"])
    assert exc_info.value.code == 0
    ver_out = capsys.readouterr().out.strip()
    assert ver_out.startswith("mysky 0.1.")

    # `mysky update --check --channel main` uses MYSKY_UPDATE_API_URL and outputs snapshot JSON.
    fake_sha = "1234567890abcdef1234567890abcdef12345678"
    routes = {
        "/repos/MINT-SJTU/MySky/branches/main": (
            200,
            {
                "name": "main",
                "commit": {
                    "sha": fake_sha,
                    "html_url": f"https://github.com/MINT-SJTU/MySky/commit/{fake_sha}",
                    "commit": {
                        "message": "feat: cli update check",
                        "committer": {"date": "2099-01-01T00:00:00Z"},
                    },
                },
            },
            {},
        ),
    }
    with _FakeGitHubServer(routes) as srv:
        monkeypatch.setenv("MYSKY_HOME", str(tmp_path / "cli_home"))
        monkeypatch.setenv("MYSKY_UPDATE_API_URL", srv.base_url)
        rc = cli_main(["update", "--check", "--channel", "main"])
        assert rc == 0
        payload = json.loads(capsys.readouterr().out)
        assert set(payload.keys()) == EXPECTED_SNAPSHOT_KEYS
        assert payload["channel"] == "main"
        assert payload["latest_commit"] == "12345678"
        assert payload["update_available"] is True
        assert payload["state"] == "update_available"

        # `mysky update --check --channel release` with 404 returns `up_to_date` without fallback.
        rc_rel = cli_main(["update", "--check", "--channel", "release"])
        assert rc_rel == 0
        payload_rel = json.loads(capsys.readouterr().out)
        assert payload_rel["channel"] == "release"
        assert payload_rel["state"] == "up_to_date"
        assert payload_rel["update_available"] is False
        assert payload_rel["message"] == "暂无正式发版，当前版本无需更新。"
        assert [p for p, _ in srv.requests] == [
            "/repos/MINT-SJTU/MySky/branches/main",
            "/repos/MINT-SJTU/MySky/releases/latest",
        ]


def test_release_workflow_definition() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    wf_path = repo_root / ".github" / "workflows" / "release.yml"
    assert wf_path.is_file()
    text = wf_path.read_text(encoding="utf-8")
    # Releases must be strictly manual-only (never scheduled or daily).
    assert "schedule:" not in text
    assert "cron:" not in text
    assert "Publish Daily Release" not in text
    assert "workflow_dispatch:" in text
    assert "Publish Manual Release" in text
    assert "force:" in text
    assert "prerelease:" in text
    assert "contents: read" in text
    assert "contents: write" in text
    assert "refs/heads/main" in text
    assert "TAG_COMMIT" in text
    assert "refusing to overwrite mismatched release" in text
    assert "refusing --clobber" in text
    assert "Manifest version mismatch" in text
    assert "Manifest repository mismatch" in text
    assert "fetch-depth: 0" in text
    assert "python scripts/check_hygiene.py --all" in text
    assert "ruff check src tests scripts" in text
    assert "ruff format --check src tests scripts" in text
    assert "mypy src" in text
    assert "pytest -q tests/test_updater.py tests/test_ui_server.py" in text
    assert "npm ci --ignore-scripts" in text
    assert "node --check electron/main.cjs" in text
    assert "node --check electron/preload.cjs" in text
    assert "npm run typecheck" in text
    assert "npm test" in text
    assert "npm run build:web" in text
    assert "release-manifest.json" in text
    assert "desktop-dist.tar.gz" in text
    assert "gh release create" in text
    assert "git rev-list --count HEAD" in text
    assert "git tag --points-at HEAD --list 'v0.1.*'" in text


def test_update_manager_fixed_clock_next_check_at(tmp_path: pathlib.Path) -> None:
    repo = tmp_path / "clock_repo"
    _init_git_repo(repo)
    fixed_now = datetime(2026, 12, 23, 12, 0, 0, tzinfo=timezone.utc)
    routes = {
        "/repos/MINT-SJTU/MySky/releases/latest": (
            200,
            {
                "tag_name": "v0.1.1",
                "published_at": "2026-12-23T10:00:00Z",
                "body": "",
                "html_url": "https://github.com/MINT-SJTU/MySky/releases/tag/v0.1.1",
            },
            {},
        ),
    }
    with _FakeGitHubServer(routes) as srv:
        mgr = UpdateManager(
            UpdateSettings(api_base_url=srv.base_url, interval_hours=6, channel="release"),
            state_dir=tmp_path / "clock_state",
            repo_root=repo,
            now_fn=lambda: fixed_now,
        )
        snap = asyncio.run(mgr.check_for_updates(auto_apply=False))
        assert snap.last_checked_at == "2026-12-23T12:00:00Z"
        assert snap.next_check_at == "2026-12-23T18:00:00Z"
        # Interval 0 disables next_check_at (manual only).
        snap_manual = mgr.configure(enabled=True, interval_hours=0, channel="release")
        assert snap_manual.next_check_at is None
        with patch.object(mgr, "_detect_git_checkout_fast", return_value=True):
            assert mgr.snapshot().auto_update_interval_hours == 0


def test_default_hub_wiring_and_real_is_active_busy_guard(tmp_path: pathlib.Path) -> None:
    """Verify default `create_ui_app` wires `hub.is_active` directly into `UpdateManager`."""
    state_dir = tmp_path / "default_wire_state"
    app = create_ui_app(
        AppSettings(),
        virtual_runtime=True,
        state_dir=state_dir,
        ui_token="tok-default-wire",
    )
    headers = {UI_TOKEN_HEADER: "tok-default-wire"}
    hub = app.state.mysky_ui_hub
    with TestClient(app) as client:
        assert hub.is_active() is False
        # Virtual runtime defaults to background updater disabled (zero outbound network traffic).
        assert hub.updater._bg_task is None
        hub._state = "running"
        try:
            assert hub.is_active() is True
            resp = client.post("/api/update/apply", headers=headers)
            assert resp.status_code == 409
            body = resp.json()
            assert body["detail"] == "当前有任务正在运行，请停止后再更新。"
            assert set(body["status"].keys()) == EXPECTED_SNAPSHOT_KEYS
        finally:
            hub._state = "idle"


def test_resolve_npm_command_falls_back_to_user_local_bin(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_home = tmp_path / "fake_home"
    local_bin = fake_home / ".local" / "bin"
    local_bin.mkdir(parents=True)
    fake_npm = local_bin / ("npm.cmd" if sys.platform == "win32" else "npm")
    fake_npm.write_text(
        "@exit /b 0\r\n" if sys.platform == "win32" else "#!/bin/sh\nexit 0\n",
        encoding="utf-8",
    )
    if sys.platform != "win32":
        fake_npm.chmod(0o755)

    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: fake_home))
    mgr = UpdateManager(UpdateSettings(), repo_root=tmp_path)
    cmd, env = mgr._resolve_npm_command({"PATH": "/nonexistent-empty-bin"})
    assert cmd == str(fake_npm)
    assert env["PATH"].split(os.pathsep)[0] == str(local_bin)


async def test_local_path_collision_and_concurrent_edit_protection(
    tmp_path: pathlib.Path,
) -> None:
    # 1. Upstream newly tracks files colliding with ignored local private files -> abort before HEAD moves.
    base_dir = tmp_path / "collision"
    _bare, pusher, local, first_sha = _setup_origin_and_clone(base_dir)
    for rel, content in (
        (".env", "SECRET=local\n"),
        (".mysky/settings.json", '{"local": true}\n'),
        (".venv/marker", "local-venv\n"),
    ):
        target = local / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(content, encoding="utf-8")
        upstream = pusher / rel
        upstream.parent.mkdir(parents=True, exist_ok=True)
        upstream.write_text("upstream-overwrite\n", encoding="utf-8")
        _git(pusher, "add", "-f", rel)
    _git(pusher, "commit", "-m", "track private paths upstream")
    _git(pusher, "push", "origin", "main")

    mgr_col = UpdateManager(
        UpdateSettings(channel="main"),
        state_dir=tmp_path / "state_col",
        repo_root=local,
    )
    res_col = await mgr_col.apply_update()
    assert res_col.state == "error"
    assert res_col.error == "local_file_collision"
    assert _git(local, "rev-parse", "HEAD") == first_sha
    assert (local / ".env").read_text(encoding="utf-8") == "SECRET=local\n"
    assert (local / ".mysky/settings.json").read_text(encoding="utf-8") == '{"local": true}\n'
    assert (local / ".venv/marker").read_text(encoding="utf-8") == "local-venv\n"

    # 2. User edits/stages a file while desktop isolated build is running -> edit MUST NOT be reset.
    edit_dir = tmp_path / "during_edit"
    init_files = {
        ".gitignore": ".env\ndesktop/node_modules/\ndesktop/dist/\n",
        "README.md": "original\n",
        "desktop/package.json": '{"name": "mysky-desktop"}\n',
        "desktop/src/main.ts": "export const v = 1;\n",
    }
    _bare2, pusher2, local2, sha_orig = _setup_origin_and_clone(edit_dir, initial_files=init_files)
    (local2 / "desktop" / "node_modules").mkdir(parents=True, exist_ok=True)
    (pusher2 / "desktop" / "src" / "main.ts").write_text("export const v = 2;\n", encoding="utf-8")
    _git(pusher2, "add", "-A")
    _git(pusher2, "commit", "-m", "desktop change")
    _git(pusher2, "push", "origin", "main")

    started = edit_dir / "npm_started"
    proceed = edit_dir / "npm_proceed"
    pause_npm = _write_exec_py_stub(
        edit_dir,
        "pause_npm",
        "import pathlib, sys, time\n"
        f"pathlib.Path({str(started)!r}).touch()\n"
        f"proceed = pathlib.Path({str(proceed)!r})\n"
        "for _ in range(200):\n"
        "    if proceed.exists():\n"
        "        break\n"
        "    time.sleep(0.02)\n"
        "sys.exit(0)\n",
    )

    mgr_edit = UpdateManager(
        UpdateSettings(channel="main"),
        state_dir=tmp_path / "state_edit",
        repo_root=local2,
        npm_executable=str(pause_npm),
    )
    task = asyncio.create_task(mgr_edit.apply_update())
    for _ in range(200):
        if started.exists() or task.done():
            break
        await asyncio.sleep(0.02)
    assert started.exists()
    # HEAD has not moved while isolated build runs.
    assert _git(local2, "rev-parse", "HEAD") == sha_orig
    (local2 / "README.md").write_text("user-saved-during-build\n", encoding="utf-8")
    _git(local2, "add", "README.md")
    proceed.touch()

    res_edit = await task
    assert res_edit.state == "error"
    assert res_edit.error == "dirty_working_tree"
    assert _git(local2, "rev-parse", "HEAD") == sha_orig
    assert (local2 / "README.md").read_text(encoding="utf-8") == "user-saved-during-build\n"


async def test_desktop_electron_change_and_missing_node_modules_guards(
    tmp_path: pathlib.Path,
) -> None:
    # 1. Electron dependency version change in lockfile requires manual update instead of live npm ci.
    d1 = tmp_path / "electron_bump"
    lock_v1 = json.dumps(
        {
            "lockfileVersion": 3,
            "packages": {
                "node_modules/electron": {
                    "version": "45.8.2",
                    "resolved": "https://registry.npmjs.org/electron/-/electron-45.8.2.tgz",
                    "integrity": "sha512-aaa",
                }
            },
        }
    )
    lock_v2 = json.dumps(
        {
            "lockfileVersion": 3,
            "packages": {
                "node_modules/electron": {
                    "version": "46.0.0",
                    "resolved": "https://registry.npmjs.org/electron/-/electron-46.0.0.tgz",
                    "integrity": "sha512-bbb",
                }
            },
        }
    )
    _bare, pusher, local, sha1 = _setup_origin_and_clone(
        d1,
        initial_files={
            ".gitignore": "desktop/node_modules/\ndesktop/dist/\n",
            "desktop/package.json": '{"name": "mysky-desktop"}\n',
            "desktop/package-lock.json": lock_v1,
        },
    )
    (local / "desktop" / "node_modules" / "electron").mkdir(parents=True, exist_ok=True)
    (local / "desktop" / "node_modules" / "electron" / "path.txt").write_text(
        "keep-me\n", encoding="utf-8"
    )
    (pusher / "desktop" / "package-lock.json").write_text(lock_v2, encoding="utf-8")
    _git(pusher, "add", "-A")
    _git(pusher, "commit", "-m", "bump electron")
    _git(pusher, "push", "origin", "main")

    mgr1 = UpdateManager(UpdateSettings(channel="main"), state_dir=d1 / "state", repo_root=local)
    res1 = await mgr1.apply_update()
    assert res1.state == "error"
    assert res1.error == "manual_desktop_deps_required"
    assert _git(local, "rev-parse", "HEAD") == sha1
    assert (local / "desktop" / "node_modules" / "electron" / "path.txt").read_text(
        encoding="utf-8"
    ) == "keep-me\n"

    # 2. Existing desktop/dist without desktop/node_modules refuses to silently skip rebuild.
    d2 = tmp_path / "missing_nm"
    _bare2, pusher2, local2, sha2 = _setup_origin_and_clone(
        d2,
        initial_files={
            ".gitignore": "desktop/node_modules/\ndesktop/dist/\n",
            "desktop/src/main.ts": "export const x = 1;\n",
        },
    )
    (local2 / "desktop" / "dist").mkdir(parents=True, exist_ok=True)
    (local2 / "desktop" / "dist" / "hud.html").write_text("<html>old</html>", encoding="utf-8")
    (pusher2 / "desktop" / "src" / "main.ts").write_text("export const x = 2;\n", encoding="utf-8")
    _git(pusher2, "add", "-A")
    _git(pusher2, "commit", "-m", "ui update")
    _git(pusher2, "push", "origin", "main")

    mgr2 = UpdateManager(UpdateSettings(channel="main"), state_dir=d2 / "state", repo_root=local2)
    res2 = await mgr2.apply_update()
    assert res2.state == "error"
    assert res2.error == "desktop_node_modules_missing"
    assert _git(local2, "rev-parse", "HEAD") == sha2


async def test_cross_process_lock_and_bidirectional_task_update_mutex(
    tmp_path: pathlib.Path,
) -> None:
    import mysky.updater as updater_mod
    from mysky.ui_server import MySkyController

    # 1. Cross-process exclusive lock prevents concurrent UpdateManagers from clobbering HEAD.
    d1 = tmp_path / "xproc"
    _bare, pusher, local, sha1 = _setup_origin_and_clone(
        d1,
        initial_files={
            ".gitignore": "desktop/node_modules/\ndesktop/dist/\n",
            "desktop/src/main.ts": "export const v = 1;\n",
        },
    )
    (local / "desktop" / "node_modules").mkdir(parents=True, exist_ok=True)
    (pusher / "desktop" / "src" / "main.ts").write_text("export const v = 2;\n", encoding="utf-8")
    _git(pusher, "add", "-A")
    _git(pusher, "commit", "-m", "v2")
    sha2 = _git(pusher, "rev-parse", "HEAD")
    _git(pusher, "push", "origin", "main")

    started = d1 / "started"
    proceed = d1 / "proceed"
    npm = _write_exec_py_stub(
        d1,
        "npm_pause",
        "import pathlib, sys, time\n"
        f"pathlib.Path({str(started)!r}).touch()\n"
        f"proceed = pathlib.Path({str(proceed)!r})\n"
        "for _ in range(200):\n"
        "    if proceed.exists():\n"
        "        break\n"
        "    time.sleep(0.02)\n"
        "sys.exit(0)\n",
    )

    m1 = UpdateManager(
        UpdateSettings(channel="main"),
        state_dir=d1 / "state",
        repo_root=local,
        npm_executable=str(npm),
    )
    m2 = UpdateManager(
        UpdateSettings(channel="main"),
        state_dir=d1 / "state",
        repo_root=local,
        npm_executable=str(npm),
    )
    t1 = asyncio.create_task(m1.apply_update())
    for _ in range(200):
        if started.exists() or t1.done():
            break
        await asyncio.sleep(0.02)
    assert started.exists()
    assert m1.is_updating() is True

    r2 = await m2.apply_update()
    assert r2.state == "error"
    assert r2.error == "update_in_progress"
    assert m2.is_updating() is False
    assert m2.snapshot().state != "updating"
    assert _git(local, "rev-parse", "HEAD") == sha1

    proceed.touch()
    r1 = await t1
    assert r1.state == "restart_required"
    assert _git(local, "rev-parse", "HEAD") == sha2
    # External update_state.json written by m1 is picked up automatically by m2.
    assert m2.snapshot().state == "restart_required"
    assert m2.acquire_task_lock() is True
    m2.release_task_lock()

    # 2. Bidirectional mutex: `hub.start_goal` is rejected while `hub.updater.is_updating()` is True.
    d2 = tmp_path / "bidir"
    _bare2, pusher2, local2, _sha_base = _setup_origin_and_clone(d2)
    (pusher2 / "README.md").write_text("v2\n", encoding="utf-8")
    _git(pusher2, "add", "README.md")
    _git(pusher2, "commit", "-m", "v2")
    sha_new = _git(pusher2, "rev-parse", "HEAD")
    _git(pusher2, "push", "origin", "main")

    fetched = threading.Event()
    unblock = threading.Event()
    real_run_git = updater_mod._run_git

    def paused_run_git(repo_root: pathlib.Path, args: list[str], **kwargs: Any) -> Any:
        res = real_run_git(repo_root, args, **kwargs)
        if args and args[0] == "fetch":
            fetched.set()
            assert unblock.wait(8)
        return res

    async def noop_run_goal(*args: Any, **kwargs: Any) -> None:
        await asyncio.Event().wait()

    with (
        patch.object(updater_mod, "default_repo_root", lambda: local2),
        patch.object(updater_mod, "_run_git", paused_run_git),
        patch.object(MySkyController, "run_goal", noop_run_goal),
    ):
        app = create_ui_app(
            AppSettings(update=UpdateSettings(channel="main")),
            state_dir=d2 / "state",
            ui_token="tok-bidir",
            virtual_runtime=True,
            auto_update_background=False,
        )
        hub = app.state.mysky_ui_hub
        with TestClient(app, headers={UI_TOKEN_HEADER: "tok-bidir"}) as client:
            fut = client.portal.start_task_soon(hub.updater.apply_update)
            try:
                assert fetched.wait(4)
                assert hub.updater.is_updating() is True
                started_ok = client.portal.call(hub.start_goal, "blocked task")
                assert started_ok is False
                assert hub.is_active() is False
            finally:
                unblock.set()
            res_apply = fut.result(5)
            assert res_apply.state == "restart_required"
            assert _git(local2, "rev-parse", "HEAD") == sha_new


def test_settings_race_target_verification_branch_guard_and_shallow_clone(
    tmp_path: pathlib.Path,
) -> None:
    # 1. Settings race (`off`, `manual`, `switch`, `manual_after_busy`) never installs disallowed targets.
    def _run_race_case(case: str) -> None:
        d = tmp_path / f"case_{case}"
        _bare, pusher, local, base_sha = _setup_origin_and_clone(d)
        (pusher / "README.md").write_text("stable\n", encoding="utf-8")
        _git(pusher, "add", "README.md")
        _git(pusher, "commit", "-m", "stable")
        stable_sha = _git(pusher, "rev-parse", "HEAD")
        (pusher / "README.md").write_text("newer main\n", encoding="utf-8")
        _git(pusher, "add", "README.md")
        _git(pusher, "commit", "-m", "main")
        main_sha = _git(pusher, "rev-parse", "HEAD")
        _git(pusher, "tag", "v0.1.2", main_sha if case == "tag_mismatch" else stable_sha)
        _git(pusher, "push", "origin", "main", "refs/tags/v0.1.2")

        seen = threading.Event()
        release_ev = threading.Event()
        if case in ("unchecked", "tag_mismatch"):
            release_ev.set()

        class _GatedHandler(http.server.BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def do_GET(self) -> None:
                seen.set()
                release_ev.wait(5)
                if self.path.endswith("/branches/main"):
                    body = json.dumps({"name": "main", "commit": {"sha": main_sha}}).encode("utf-8")
                else:
                    body = json.dumps(
                        {
                            "tag_name": "v0.1.2",
                            "target_commitish": stable_sha,
                            "body": "Stable build",
                        }
                    ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

        srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _GatedHandler)
        t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
        t.start()
        try:
            cfg = UpdateSettings(
                channel="main" if case == "switch" else "release",
                startup_delay_s=0.01,
                api_base_url=f"http://127.0.0.1:{srv.server_port}",
            )
            busy_box = [case == "busy_notify_only"]
            mgr = UpdateManager(
                cfg,
                state_dir=d / "state",
                repo_root=local,
                is_busy=lambda: busy_box[0],
            )
            app = create_ui_app(
                AppSettings(update=cfg),
                state_dir=d / "state",
                update_manager=mgr,
                ui_token="tok-race",
                virtual_runtime=True,
                auto_update_background=case not in ("unchecked", "tag_mismatch"),
            )
            with TestClient(app, headers={UI_TOKEN_HEADER: "tok-race"}) as client:
                if case in ("unchecked", "tag_mismatch"):
                    r = client.post("/api/update/apply")
                    assert r.status_code == 200
                    if case == "unchecked":
                        assert _git(local, "rev-parse", "HEAD") == stable_sha
                        assert r.json()["state"] == "restart_required"
                    else:
                        assert _git(local, "rev-parse", "HEAD") == base_sha
                        assert r.json()["error"] == "target_commit_mismatch"
                else:
                    assert seen.wait(4)
                    rev = client.get("/api/settings").json()["revision"]
                    if case == "off":
                        assert (
                            client.put(
                                "/api/settings",
                                json={"expected_revision": rev, "auto_update_enabled": False},
                            ).status_code
                            == 200
                        )
                    elif case == "manual":
                        assert (
                            client.put(
                                "/api/settings",
                                json={"expected_revision": rev, "auto_update_interval_hours": 0},
                            ).status_code
                            == 200
                        )
                    elif case == "switch":
                        assert (
                            client.put(
                                "/api/settings",
                                json={"expected_revision": rev, "auto_update_channel": "release"},
                            ).status_code
                            == 200
                        )
                    release_ev.set()
                    for _ in range(200):
                        st = client.get("/api/update/status").json()
                        if st["state"] not in ("checking", "updating"):
                            break
                        time.sleep(0.01)
                    if case == "busy_notify_only":
                        st_busy = client.get("/api/update/status").json()
                        assert st_busy["state"] == "update_available"
                        assert st_busy["busy_deferred"] is False
                        busy_box[0] = False
                        client.portal.call(mgr.notify_hub_idle)
                        time.sleep(0.15)
                    elif case == "switch":
                        st_sw = client.get("/api/update/status").json()
                        assert st_sw["channel"] == "release"
                        assert st_sw["latest_commit"] is None
                    assert _git(local, "rev-parse", "HEAD") == base_sha
        finally:
            srv.shutdown()
            srv.server_close()

    for case in ("off", "manual", "switch", "busy_notify_only", "unchecked", "tag_mismatch"):
        _run_race_case(case)

    # 2. Detached HEAD, non-main branch, and mismatched GitHub origin are rejected safely.
    d_br = tmp_path / "branch_guard"
    _bare_b, _pusher_b, local_b, sha_b = _setup_origin_and_clone(d_br)
    _git(local_b, "checkout", "-q", "--detach")
    mgr_det = UpdateManager(UpdateSettings(channel="main"), repo_root=local_b)
    res_det = asyncio.run(mgr_det.apply_update())
    assert res_det.state == "error"
    assert res_det.error == "detached_head"
    assert _git(local_b, "rev-parse", "HEAD") == sha_b

    _git(local_b, "checkout", "-qb", "feature-x")
    res_side = asyncio.run(mgr_det.apply_update())
    assert res_side.state == "error"
    assert res_side.error == "non_main_branch"
    assert _git(local_b, "rev-parse", "HEAD") == sha_b

    _git(local_b, "checkout", "-q", "main")
    _git(local_b, "remote", "set-url", "origin", "https://github.com/other-org/other-repo.git")
    res_orig = asyncio.run(mgr_det.apply_update())
    assert res_orig.state == "error"
    assert res_orig.error == "origin_repo_mismatch"
    assert res_orig.can_auto_apply is False
    # Verify origin mismatch fails fast offline before making any remote HTTP check.
    with _FakeGitHubServer({}) as srv_orig:
        mgr_orig_offline = UpdateManager(
            UpdateSettings(api_base_url=srv_orig.base_url, channel="main"),
            state_dir=d_br / "state_orig_offline",
            repo_root=local_b,
        )
        res_orig_offline = asyncio.run(mgr_orig_offline.apply_update())
        assert res_orig_offline.state == "error"
        assert res_orig_offline.error == "origin_repo_mismatch"
        assert srv_orig.requests == []

    # 3. Shallow clone already on latest release commit returns `up_to_date` (no update loop).
    d_sh = tmp_path / "shallow"
    bare_s, pusher_s, _local_s, _ = _setup_origin_and_clone(d_sh)
    (pusher_s / "README.md").write_text("v2\n", encoding="utf-8")
    _git(pusher_s, "add", "README.md")
    _git(pusher_s, "commit", "-m", "v2")
    sha_v2 = _git(pusher_s, "rev-parse", "HEAD")
    _git(pusher_s, "push", "origin", "main")
    shallow_clone = d_sh / "shallow_client"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", f"file://{bare_s}", str(shallow_clone)],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    assert _git(shallow_clone, "rev-list", "--count", "HEAD") == "1"
    routes_sh = {
        "/repos/MINT-SJTU/MySky/releases/latest": (
            200,
            {
                "tag_name": "v0.1.2",
                "published_at": "2026-12-23T18:00:00Z",
                "body": "v2",
                "html_url": "https://github.com/MINT-SJTU/MySky/releases/tag/v0.1.2",
                "target_commitish": sha_v2,
            },
            {},
        ),
    }
    with _FakeGitHubServer(routes_sh) as srv_sh:
        mgr_sh = UpdateManager(
            UpdateSettings(api_base_url=srv_sh.base_url, channel="release"),
            repo_root=shallow_clone,
        )
        snap_sh = asyncio.run(mgr_sh.check_for_updates(auto_apply=False))
        assert snap_sh.state == "up_to_date"
        assert snap_sh.update_available is False


async def test_http_total_deadline_payload_cap_and_sanitized_subprocess_env(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from mysky.updater import _git_env, _npm_env

    # 1. Subprocess env allowlist strips unrelated secrets from git/npm invocations.
    monkeypatch.setenv("OPENAI_API_KEY", "sk-secret-do-not-leak")
    monkeypatch.setenv("MYSKY_GATEWAY_AUTH_TOKEN", "tok-secret-do-not-leak")
    git_env = _git_env()
    npm_env = _npm_env()
    assert "OPENAI_API_KEY" not in git_env
    assert "MYSKY_GATEWAY_AUTH_TOKEN" not in git_env
    assert git_env["GIT_TERMINAL_PROMPT"] == "0"
    assert "OPENAI_API_KEY" not in npm_env
    assert "MYSKY_GATEWAY_AUTH_TOKEN" not in npm_env
    assert npm_env["ELECTRON_SKIP_BINARY_DOWNLOAD"] == "1"

    # 2. Trickling response exceeds total deadline (`timeout`) and 2 MiB JSON exceeds size cap.
    class _EdgeHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def do_GET(self) -> None:
            if "trickle" in self.path:
                payload = b'{"tag_name":"v0.1.99","body":"slow"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                for idx in range(0, len(payload), 4):
                    try:
                        self.wfile.write(payload[idx : idx + 4])
                        self.wfile.flush()
                    except OSError:
                        return
                    time.sleep(0.06)
                return
            big_body = json.dumps({"tag_name": "v0.1.99", "body": "x" * (600 * 1024)}).encode(
                "utf-8"
            )
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(big_body)))
            self.end_headers()
            try:
                self.wfile.write(big_body)
            except OSError:
                return

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _EdgeHandler)
    t = threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True)
    t.start()
    try:
        repo = tmp_path / "edge_repo"
        _init_git_repo(repo)
        mgr_slow = UpdateManager(
            UpdateSettings(
                repo="test/trickle",
                api_base_url=f"http://127.0.0.1:{srv.server_port}",
                request_timeout_s=0.2,
            ),
            repo_root=repo,
        )
        t0 = time.monotonic()
        slow_snap = await mgr_slow.check_for_updates(auto_apply=False)
        elapsed = time.monotonic() - t0
        assert slow_snap.state == "error"
        assert slow_snap.error == "timeout"
        assert elapsed < 1.0

        mgr_big = UpdateManager(
            UpdateSettings(
                repo="test/large",
                api_base_url=f"http://127.0.0.1:{srv.server_port}",
                request_timeout_s=2.0,
            ),
            repo_root=repo,
        )
        big_snap = await mgr_big.check_for_updates(auto_apply=False)
        assert big_snap.state == "error"
        assert big_snap.error == "response_too_large"
    finally:
        srv.shutdown()
        srv.server_close()


async def test_rev3_swap_rollback_ownership_output_validation_and_shallow_branch_target(
    tmp_path: pathlib.Path,
) -> None:
    import mysky.updater as updater_mod

    # 1. Missing dist output from build refuses BEFORE moving HEAD (`desktop_build_output_missing`).
    d_out = tmp_path / "no_dist"
    _bare, pusher, local, sha1 = _setup_origin_and_clone(
        d_out,
        initial_files={
            ".gitignore": "desktop/node_modules/\ndesktop/dist/\n",
            "desktop/page": "v1\n",
        },
    )
    (local / "desktop" / "node_modules").mkdir(parents=True)
    (local / "desktop" / "dist").mkdir(parents=True)
    (local / "desktop" / "dist" / "hud.html").write_text("old-hud", encoding="utf-8")
    (pusher / "desktop" / "page").write_text("v2\n", encoding="utf-8")
    _git(pusher, "add", "-A")
    _git(pusher, "commit", "-m", "v2")
    _git(pusher, "push", "origin", "main")

    noop_npm = _write_exec_py_stub(d_out, "noop_npm", "import sys\nsys.exit(0)\n")
    mgr_out = UpdateManager(
        UpdateSettings(channel="main"),
        state_dir=d_out / "state",
        repo_root=local,
        npm_executable=str(noop_npm),
    )
    res_out = await mgr_out.apply_update()
    assert res_out.state == "error"
    assert res_out.error == "desktop_build_output_missing"
    assert _git(local, "rev-parse", "HEAD") == sha1
    assert (local / "desktop" / "dist" / "hud.html").read_text(encoding="utf-8") == "old-hud"

    # 2. User commit or branch switch during dist swap MUST NOT be wiped by rollback.
    for swap_case in ("commit", "switch", "restore_fail"):
        d_sw = tmp_path / f"swap_{swap_case}"
        _b, p, dst, _base = _setup_origin_and_clone(
            d_sw,
            initial_files={
                ".gitignore": "desktop/node_modules/\ndesktop/dist/\n",
                "README.md": "orig\n",
                "desktop/page": "v1\n",
            },
        )
        (dst / "desktop" / "node_modules").mkdir(parents=True)
        dist_dir = dst / "desktop" / "dist"
        dist_dir.mkdir(parents=True)
        (dist_dir / "hud.html").write_text("old", encoding="utf-8")
        (p / "desktop" / "page").write_text("v2\n", encoding="utf-8")
        _git(p, "add", "-A")
        _git(p, "commit", "-m", "v2")
        _git(p, "push", "origin", "main")

        good_npm = _write_exec_py_stub(
            d_sw,
            "good_npm",
            "import pathlib, sys\n"
            "d = pathlib.Path('dist')\n"
            "d.mkdir(parents=True, exist_ok=True)\n"
            "(d / 'hud.html').write_text('new', encoding='utf-8')\n"
            "sys.exit(0)\n",
        )
        real_replace = os.replace
        user_sha_box: list[str] = []

        def fake_replace(
            src: Any,
            target: Any,
            *,
            _case: str = swap_case,
            _dst: pathlib.Path = dst,
            _dist: pathlib.Path = dist_dir,
            _box: list[str] = user_sha_box,
            _real_replace: Any = real_replace,
        ) -> None:
            sp, tp = pathlib.Path(src), pathlib.Path(target)
            if tp == _dist and sp.name.startswith(".dist_incoming_"):
                if _case in ("commit", "switch"):
                    if _case == "switch":
                        _git(_dst, "checkout", "-qb", "work")
                    (_dst / "README.md").write_text("user-edit\n", encoding="utf-8")
                    _git(_dst, "add", "README.md")
                    _git(_dst, "commit", "-m", "user commit")
                    _box.append(_git(_dst, "rev-parse", "HEAD"))
                raise PermissionError("simulated swap failure")
            if tp == _dist and sp.name.startswith(".dist_backup_") and _case == "restore_fail":
                raise PermissionError("simulated restore failure")
            _real_replace(src, target)

        mgr_sw = UpdateManager(
            UpdateSettings(channel="main"),
            state_dir=d_sw / "state",
            repo_root=dst,
            npm_executable=str(good_npm),
        )
        with patch.object(updater_mod.os, "replace", fake_replace):
            r_sw = await mgr_sw.apply_update()
        assert r_sw.state == "error"
        assert r_sw.error == "dist_swap_rollback_failed"
        if swap_case in ("commit", "switch"):
            assert _git(dst, "rev-parse", "HEAD") == user_sha_box[0]
            assert (dst / "README.md").read_text(encoding="utf-8") == "user-edit\n"
            if swap_case == "switch":
                assert _git(dst, "symbolic-ref", "--short", "HEAD") == "work"
        else:
            assert list((dst / "desktop").glob(".dist_backup_*/hud.html"))

    # 3. Shallow clone on tagged commit with branch `target_commitish="main"` returns `up_to_date`.
    d_sh = tmp_path / "shallow_branch_target"
    bare_s, pusher_s, _local_s, _ = _setup_origin_and_clone(d_sh)
    (pusher_s / "README.md").write_text("stable\n", encoding="utf-8")
    _git(pusher_s, "add", "README.md")
    _git(pusher_s, "commit", "-m", "stable")
    _git(pusher_s, "tag", "v0.1.2")
    _git(pusher_s, "push", "origin", "main", "refs/tags/v0.1.2")
    shallow_dir = d_sh / "shallow_repo"
    subprocess.run(
        ["git", "clone", "-q", "--depth", "1", f"file://{bare_s}", str(shallow_dir)],
        stdin=subprocess.DEVNULL,
        check=True,
    )
    routes = {
        "/repos/MINT-SJTU/MySky/releases/latest": (
            200,
            {"tag_name": "v0.1.2", "target_commitish": "main"},
            {},
        ),
    }
    with _FakeGitHubServer(routes) as srv:
        mgr_sh = UpdateManager(
            UpdateSettings(api_base_url=srv.base_url, channel="release"),
            repo_root=shallow_dir,
        )
        s1 = await mgr_sh.check_for_updates(auto_apply=False)
        assert s1.state == "up_to_date"
        assert s1.update_available is False


def test_rev3_main_channel_pinning_and_auto_switch_generation_guard(
    tmp_path: pathlib.Path,
) -> None:
    # 1. Checked main commit A stays pinned even if origin/main advances to B, across off/interval/restart.
    d = tmp_path / "pin_main"
    _bare, pusher, local, _base = _setup_origin_and_clone(d)
    (pusher / "README.md").write_text("commit A\n", encoding="utf-8")
    _git(pusher, "add", "README.md")
    _git(pusher, "commit", "-m", "commit A")
    sha_a = _git(pusher, "rev-parse", "HEAD")
    _git(pusher, "push", "origin", "main")

    routes = {
        "/repos/MINT-SJTU/MySky/branches/main": (
            200,
            {
                "name": "main",
                "commit": {
                    "sha": sha_a,
                    "html_url": f"https://github.com/MINT-SJTU/MySky/commit/{sha_a}",
                    "commit": {
                        "message": "commit A",
                        "committer": {"date": "2026-12-23T20:00:00Z"},
                    },
                },
            },
            {},
        ),
    }
    with _FakeGitHubServer(routes) as srv:
        cfg = UpdateSettings(api_base_url=srv.base_url, channel="main")
        mgr = UpdateManager(cfg, state_dir=d / "state", repo_root=local)
        chk = asyncio.run(mgr.check_for_updates(auto_apply=False))
        assert chk.latest_commit == sha_a[:8]

        # Advance origin/main to commit B (child of A) while API still reports A.
        (pusher / "README.md").write_text("commit B\n", encoding="utf-8")
        _git(pusher, "add", "README.md")
        _git(pusher, "commit", "-m", "commit B")
        _git(pusher, "push", "origin", "main")

        # Changing enabled/interval preserves checked target A and installs exact A (not B).
        mgr.configure(enabled=False, interval_hours=12, channel="main")
        applied = asyncio.run(mgr.apply_update())
        assert applied.state == "restart_required"
        assert _git(local, "rev-parse", "HEAD") == sha_a

    # 2. Unchecked main apply queries `/branches/main` first when custom API URL is configured.
    d2 = tmp_path / "pin_unchecked"
    _bare2, pusher2, local2, _base2 = _setup_origin_and_clone(d2)
    (pusher2 / "README.md").write_text("commit A2\n", encoding="utf-8")
    _git(pusher2, "add", "README.md")
    _git(pusher2, "commit", "-m", "commit A2")
    sha_a2 = _git(pusher2, "rev-parse", "HEAD")
    _git(pusher2, "push", "origin", "main")
    routes2 = {
        "/repos/MINT-SJTU/MySky/branches/main": (
            200,
            {
                "name": "main",
                "commit": {
                    "sha": sha_a2,
                    "commit": {"committer": {"date": "2026-12-23T20:00:00Z"}},
                },
            },
            {},
        ),
    }
    with _FakeGitHubServer(routes2) as srv2:
        mgr2 = UpdateManager(
            UpdateSettings(api_base_url=srv2.base_url, channel="main"),
            state_dir=d2 / "state",
            repo_root=local2,
        )
        res2 = asyncio.run(mgr2.apply_update())
        assert res2.state == "restart_required"
        assert _git(local2, "rev-parse", "HEAD") == sha_a2
        assert len(srv2.requests) == 1


def test_rev4_external_check_invalidates_stale_target_and_cancelled_stale_syncs_settings(
    tmp_path: pathlib.Path,
) -> None:
    """External state reload invalidates stale `_checked_target`, and `cancelled_stale` syncs live settings."""
    # 1. External check (e.g. CLI `mysky update --check`) updates shared state from A -> B;
    #    subsequent desktop apply installs B (with matching tag/commit), while no external check keeps A.
    for channel in ("release", "main"):
        d = tmp_path / f"crosscheck_{channel}"
        _bare, pusher, local, _base = _setup_origin_and_clone(d)
        (pusher / "README.md").write_text("release A\n", encoding="utf-8")
        _git(pusher, "add", "README.md")
        _git(pusher, "commit", "-m", "release A")
        sha_a = _git(pusher, "rev-parse", "HEAD")
        _git(pusher, "tag", "v0.1.3")
        _git(pusher, "push", "origin", "main", "refs/tags/v0.1.3")

        routes: dict[str, tuple[int, Any, dict[str, str]]] = {
            "/repos/MINT-SJTU/MySky/releases/latest": (
                200,
                {"tag_name": "v0.1.3", "target_commitish": sha_a},
                {},
            ),
            "/repos/MINT-SJTU/MySky/branches/main": (
                200,
                {
                    "name": "main",
                    "commit": {
                        "sha": sha_a,
                        "commit": {"committer": {"date": "2026-12-23T20:00:00Z"}},
                    },
                },
                {},
            ),
        }
        with _FakeGitHubServer(routes) as srv:
            state_dir = d / "state"
            cfg = UpdateSettings(api_base_url=srv.base_url, channel=channel, interval_hours=0)
            ui_mgr = UpdateManager(cfg, state_dir=state_dir, repo_root=local)
            first = asyncio.run(ui_mgr.check_for_updates(auto_apply=False))
            assert first.latest_commit == sha_a[:8]

            # Publish B and simulate a separate CLI `--check` writing B into shared update_state.json.
            (pusher / "README.md").write_text("release B\n", encoding="utf-8")
            _git(pusher, "add", "README.md")
            _git(pusher, "commit", "-m", "release B")
            sha_b = _git(pusher, "rev-parse", "HEAD")
            _git(pusher, "tag", "v0.1.4")
            _git(pusher, "push", "origin", "main", "refs/tags/v0.1.4")
            srv.routes["/repos/MINT-SJTU/MySky/releases/latest"] = (
                200,
                {"tag_name": "v0.1.4", "target_commitish": sha_b},
                {},
            )
            srv.routes["/repos/MINT-SJTU/MySky/branches/main"] = (
                200,
                {
                    "name": "main",
                    "commit": {
                        "sha": sha_b,
                        "commit": {"committer": {"date": "2026-12-23T21:00:00Z"}},
                    },
                },
                {},
            )

            cli_mgr = UpdateManager(cfg, state_dir=state_dir, repo_root=local)
            cli_chk = asyncio.run(cli_mgr.check_for_updates(auto_apply=False))
            assert cli_chk.latest_commit == sha_b[:8]

            # Desktop sees B via snapshot() and applying installs exact B (never stale A).
            shown = ui_mgr.snapshot()
            assert shown.latest_commit == sha_b[:8]
            applied = asyncio.run(ui_mgr.apply_update())
            assert applied.state == "restart_required"
            assert _git(local, "rev-parse", "HEAD") == sha_b
            assert applied.latest_commit == sha_b[:8]
            assert applied.latest_tag == ("v0.1.4" if channel == "release" else None)

    # 2. `cancelled_stale` during mid-build settings change keeps new channel/policy in snapshot.
    import mysky.updater as updater_mod

    d_cs = tmp_path / "cancelled_stale_sync"
    _bare_c, pusher_c, local_c, base_c = _setup_origin_and_clone(d_cs)
    (local_c / "desktop" / "node_modules").mkdir(parents=True, exist_ok=True)
    (pusher_c / "desktop").mkdir(parents=True, exist_ok=True)
    (pusher_c / "desktop" / "page.txt").write_text("v1\n", encoding="utf-8")
    _git(pusher_c, "add", "desktop/page.txt")
    _git(pusher_c, "commit", "-m", "desktop change")
    sha_rel = _git(pusher_c, "rev-parse", "HEAD")
    _git(pusher_c, "tag", "v0.1.3")
    _git(pusher_c, "push", "origin", "main", "refs/tags/v0.1.3")

    routes_c = {
        "/repos/MINT-SJTU/MySky/releases/latest": (
            200,
            {"tag_name": "v0.1.3", "target_commitish": sha_rel},
            {},
        ),
    }
    with _FakeGitHubServer(routes_c) as srv_c:
        cfg_c = UpdateSettings(api_base_url=srv_c.base_url, channel="release", interval_hours=24)
        mgr_c = UpdateManager(cfg_c, state_dir=d_cs / "state", repo_root=local_c)
        asyncio.run(mgr_c.check_for_updates(auto_apply=False))

        def _fake_exec(*_args: Any, **kwargs: Any) -> updater_mod._GitApplyOutcome:
            still_valid = kwargs.get("still_valid")
            assert callable(still_valid)
            assert still_valid() is True
            mgr_c.configure(enabled=False, interval_hours=0, channel="main")
            assert still_valid() is False
            return updater_mod._GitApplyOutcome(kind="cancelled_stale")

        with patch.object(mgr_c, "_execute_git_apply_sync", side_effect=_fake_exec):
            out = asyncio.run(mgr_c.apply_update())
        assert out.channel == "main"
        assert out.auto_update_enabled is False
        assert out.auto_update_interval_hours == 0
        assert out.state == "idle"
        assert out.latest_tag is None
        assert _git(local_c, "rev-parse", "HEAD") == base_c

    # 3. `UiControlHub.start_goal` releases shared task lock if controller setup raises.
    d_ex = tmp_path / "start_goal_exc"
    _bare_e, _pusher_e, local_e, _base_e = _setup_origin_and_clone(d_ex)
    mgr_e = UpdateManager(
        UpdateSettings(channel="main", interval_hours=0),
        state_dir=d_ex / "state",
        repo_root=local_e,
    )
    from mysky.ui_server import UiControlHub, UiSettings, UiSettingsStore

    base_app = AppSettings()
    hub = UiControlHub(
        base_app,
        UiSettingsStore(d_ex / "state", UiSettings.from_app_settings(base_app)),
        virtual_runtime=True,
        update_manager=mgr_e,
        auto_update_background=False,
    )
    with (
        patch.object(hub, "_make_runtime", side_effect=RuntimeError("boom")),
        pytest.raises(RuntimeError, match="boom"),
    ):
        asyncio.run(hub.start_goal("test goal"))
    with mgr_e._apply_repo_lock() as free:
        assert free is True
    asyncio.run(hub.close())


def test_real_subprocess_cross_process_repo_lock_and_junction_safety(
    tmp_path: pathlib.Path,
) -> None:
    """Verify OS-level shared/exclusive cross-process locking (flock / Win32 LockFileEx) and safe node_modules link cleanup."""
    _bare, pusher, local, _sha1 = _setup_origin_and_clone(
        tmp_path / "xproc_os",
        initial_files={
            ".gitignore": "desktop/node_modules/\ndesktop/dist/\n",
            "desktop/page": "v1\n",
        },
    )
    live_nm = local / "desktop" / "node_modules"
    sentinel_pkg = live_nm / "keep-pkg"
    sentinel_pkg.mkdir(parents=True, exist_ok=True)
    sentinel_file = sentinel_pkg / "index.js"
    sentinel_file.write_text("module.exports = 'alive';\n", encoding="utf-8")

    # 1. Real subprocess holding shared task lock blocks exclusive apply lock in parent, then releases cleanly.
    ready_file = tmp_path / "lock_ready"
    release_file = tmp_path / "lock_release"
    helper_code = (
        "import pathlib, time\n"
        "from mysky.config import UpdateSettings\n"
        "from mysky.updater import UpdateManager\n"
        f"mgr = UpdateManager(UpdateSettings(channel='main'), state_dir=pathlib.Path({str(tmp_path / 'st_child')!r}), repo_root=pathlib.Path({str(local)!r}))\n"
        "assert mgr.acquire_task_lock() is True\n"
        f"pathlib.Path({str(ready_file)!r}).touch()\n"
        f"rel = pathlib.Path({str(release_file)!r})\n"
        "for _ in range(400):\n"
        "    if rel.exists():\n"
        "        break\n"
        "    time.sleep(0.02)\n"
        "mgr.release_task_lock()\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", helper_code])
    try:
        for _ in range(300):
            if ready_file.exists() or proc.poll() is not None:
                break
            time.sleep(0.02)
        assert ready_file.exists()
        mgr_parent = UpdateManager(
            UpdateSettings(channel="main"),
            state_dir=tmp_path / "st_parent",
            repo_root=local,
        )
        # Another shared task lock succeeds concurrently; exclusive apply lock MUST fail.
        assert mgr_parent.acquire_task_lock() is True
        mgr_parent.release_task_lock()
        with mgr_parent._apply_repo_lock() as acquired:
            assert acquired is False
        release_file.touch()
        assert proc.wait(timeout=10.0) == 0
        with mgr_parent._apply_repo_lock() as acquired_after:
            assert acquired_after is True
    finally:
        release_file.touch()
        if proc.poll() is None:
            proc.terminate()
            proc.wait(timeout=5.0)

    # 2. Staged desktop build via symlink / Win32 NTFS junction leaves live `node_modules` intact.
    (pusher / "desktop" / "page").write_text("v2\n", encoding="utf-8")
    _git(pusher, "add", "desktop/page")
    _git(pusher, "commit", "-m", "v2")
    _git(pusher, "push", "origin", "main")
    good_npm = _write_exec_py_stub(
        tmp_path,
        "verify_nm_npm",
        "import pathlib, sys\n"
        "assert pathlib.Path('node_modules/keep-pkg/index.js').is_file()\n"
        "d = pathlib.Path('dist')\n"
        "d.mkdir(parents=True, exist_ok=True)\n"
        "(d / 'hud.html').write_text('built', encoding='utf-8')\n"
        "sys.exit(0)\n",
    )
    mgr_build = UpdateManager(
        UpdateSettings(channel="main"),
        state_dir=tmp_path / "st_build",
        repo_root=local,
        npm_executable=str(good_npm),
    )
    res = asyncio.run(mgr_build.apply_update())
    assert res.state == "restart_required"
    assert sentinel_file.is_file()
    assert sentinel_file.read_text(encoding="utf-8") == "module.exports = 'alive';\n"


def test_win32_junction_detection_py310_fallback_and_safe_unlink(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Python 3.10/3.11 Windows NTFS junction fallback never recurses into live node_modules."""
    from types import SimpleNamespace

    import mysky.updater as updater_mod

    live_nm = tmp_path / "live_node_modules"
    live_pkg = live_nm / "keep-pkg"
    live_pkg.mkdir(parents=True, exist_ok=True)
    sentinel_file = live_pkg / "index.js"
    sentinel_file.write_text("module.exports = 'live';\n", encoding="utf-8")

    staged_nm = tmp_path / "stage" / "node_modules"
    staged_nm.mkdir(parents=True, exist_ok=True)
    regular_dir = tmp_path / "stage" / "regular_dir"
    regular_dir.mkdir(parents=True, exist_ok=True)
    missing_path = tmp_path / "stage" / "missing"

    monkeypatch.delattr(os.path, "isjunction", raising=False)
    monkeypatch.setattr(updater_mod.sys, "platform", "win32")

    real_lstat = os.lstat

    def _fake_lstat(p: Any) -> Any:
        pp = pathlib.Path(p)
        if pp == staged_nm:
            return SimpleNamespace(st_reparse_tag=0xA0000003)
        if pp == regular_dir:
            return SimpleNamespace(st_reparse_tag=0)
        return real_lstat(p)

    monkeypatch.setattr(updater_mod.os, "lstat", _fake_lstat)

    assert updater_mod._is_win32_junction(staged_nm) is True
    assert updater_mod._is_win32_junction(regular_dir) is False
    assert updater_mod._is_win32_junction(missing_path) is False

    rmdir_calls: list[pathlib.Path] = []
    real_rmdir = os.rmdir

    def _spy_rmdir(p: Any) -> None:
        rmdir_calls.append(pathlib.Path(p))
        real_rmdir(p)

    def _forbid_rmtree(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("shutil.rmtree must never be called on a Windows NTFS junction")

    monkeypatch.setattr(updater_mod.os, "rmdir", _spy_rmdir)
    monkeypatch.setattr(updater_mod.shutil, "rmtree", _forbid_rmtree)

    updater_mod._unlink_staged_node_modules(staged_nm)

    assert rmdir_calls == [staged_nm]
    assert not staged_nm.exists()
    assert sentinel_file.is_file()
    assert sentinel_file.read_text(encoding="utf-8") == "module.exports = 'live';\n"
