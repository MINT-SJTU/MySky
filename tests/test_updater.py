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
    bare.mkdir()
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


def _write_fake_npm(
    tmp_path: pathlib.Path,
    *,
    fail_on: str = "",
) -> tuple[pathlib.Path, pathlib.Path]:
    """Create a real executable stub `npm` script that records invocations to a log file."""
    log_path = tmp_path / "npm_calls.jsonl"
    script_path = tmp_path / "fake_npm.py"
    script_path.write_text(
        f"#!{sys.executable}\n"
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
        encoding="utf-8",
    )
    os.chmod(script_path, 0o755)
    return script_path, log_path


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


async def test_check_release_fallback_main_redirects_and_persistence(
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

    # 2. Release channel gracefully falls back to `/commits/main` when `/releases/latest` returns 404.
    newer_sha = "deadbeef1234567890abcdef1234567890abcdef"
    fallback_routes = {
        "/repos/MINT-SJTU/MySky/commits/main": (
            200,
            {
                "sha": newer_sha,
                "html_url": f"https://github.com/MINT-SJTU/MySky/commit/{newer_sha}",
                "commit": {
                    "message": "feat: add auto updater",
                    "committer": {"date": "2026-12-23T15:00:00Z"},
                },
            },
            {},
        ),
    }
    with _FakeGitHubServer(fallback_routes) as srv:
        mgr = UpdateManager(
            UpdateSettings(api_base_url=srv.base_url, channel="release"),
            state_dir=tmp_path / "state_fallback",
            repo_root=repo,
        )
        snap = await mgr.check_for_updates(auto_apply=False)
        assert snap.state == "update_available"
        assert snap.update_available is True
        assert snap.latest_tag is None
        assert snap.latest_version is None
        assert snap.latest_commit == "deadbeef"
        assert snap.latest_released_at == "2026-12-23T15:00:00Z"
        assert "main" in snap.message
        assert [p for p, _ in srv.requests] == [
            "/repos/MINT-SJTU/MySky/releases/latest",
            "/repos/MINT-SJTU/MySky/commits/main",
        ]

    # 3. `main` channel skips `/releases/latest` and recognizes already-up-to-date SHA.
    same_sha_routes = {
        "/repos/MINT-SJTU/MySky/commits/main": (
            200,
            {
                "sha": sha1,
                "html_url": f"https://github.com/MINT-SJTU/MySky/commit/{sha1}",
                "commit": {
                    "message": "initial commit",
                    "committer": {"date": "2026-12-23T10:00:00Z"},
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
        assert [p for p, _ in srv.requests] == ["/repos/MINT-SJTU/MySky/commits/main"]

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
    assert dirty_res.message == "检测到本地有未提交改动，已跳过自动更新，请先提交或手动同步"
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

    # Upstream commit 2: changes desktop/src/main.ts + desktop/package-lock.json.
    (pusher / "desktop" / "src" / "main.ts").write_text("export const ver = 2;\n", encoding="utf-8")
    (pusher / "desktop" / "package-lock.json").write_text(
        '{"lockfileVersion": 3, "rev": 2}\n', encoding="utf-8"
    )
    _git(pusher, "add", "-A")
    _git(pusher, "commit", "-m", "update desktop UI and lockfile")
    second_sha = _git(pusher, "rev-parse", "HEAD")
    _git(pusher, "push", "origin", "main")

    # Case A: `npm run build:web` fails -> MUST roll back cleanly to `first_sha`!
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
    assert "回滚" in res_fail.message
    assert _git(local, "rev-parse", "HEAD") == first_sha
    assert (local / "desktop" / "src" / "main.ts").read_text(encoding="utf-8") == (
        "export const ver = 1;\n"
    )
    assert (local / ".env").read_text(encoding="utf-8") == "MYSKY_SAFETY_MODE=supervised\n"
    fail_calls = [json.loads(line) for line in fail_log.read_text(encoding="utf-8").splitlines()]
    assert [c["args"] for c in fail_calls] == [["ci", "--ignore-scripts"], ["run", "build:web"]]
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
    assert [c["args"] for c in ok_calls] == [["ci", "--ignore-scripts"], ["run", "build:web"]]


async def test_single_flight_concurrency_and_busy_deferral(tmp_path: pathlib.Path) -> None:
    _bare, pusher, local, _first_sha = _setup_origin_and_clone(tmp_path)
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
        "/repos/MINT-SJTU/MySky/commits/main": (
            200,
            {
                "sha": sha2,
                "html_url": f"https://github.com/MINT-SJTU/MySky/commit/{sha2}",
                "commit": {
                    "message": "v2",
                    "committer": {"date": "2026-12-23T19:00:00Z"},
                },
            },
            {},
        ),
    }
    busy_flag = [True]
    with _FakeGitHubServer(routes) as srv:
        srv.delay_s = 0.08
        mgr = UpdateManager(
            UpdateSettings(api_base_url=srv.base_url, channel="main"),
            state_dir=tmp_path / "state_conc",
            repo_root=local,
            is_busy=lambda: busy_flag[0],
        )
        # Two simultaneous checks coalesce into a single outbound HTTP request.
        s1, s2 = await asyncio.gather(
            mgr.check_for_updates(auto_apply=True),
            mgr.check_for_updates(auto_apply=True),
        )
        assert len(srv.requests) == 1
        assert s1.state == "update_available"
        assert s2.state == "update_available"
        assert s1.busy_deferred is True
        assert s2.busy_deferred is True

        # Explicit apply while busy raises UpdateBusyError.
        with pytest.raises(UpdateBusyError):
            await mgr.apply_update()

        # Once idle, notify_hub_idle() automatically applies the deferred update.
        busy_flag[0] = False
        mgr.notify_hub_idle()
        for _ in range(50):
            if mgr.snapshot().restart_required:
                break
            await asyncio.sleep(0.05)
        assert mgr.snapshot().state == "restart_required"
        assert mgr.snapshot().restart_required is True
        assert mgr.snapshot().busy_deferred is False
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

            # 4. `POST /api/update/check` forbids extra body fields and supports empty body.
            bad_check = client.post(
                "/api/update/check",
                headers=headers,
                json={"auto_apply": False, "unknown_key": 1},
            )
            assert bad_check.status_code == 422

            chk = client.post("/api/update/check", headers=headers)
            assert chk.status_code == 200
            chk_data = chk.json()
            assert chk_data["state"] == "update_available"
            assert chk_data["latest_tag"] == "v0.1.2"

            # 5. `POST /api/update/apply` returns HTTP 409 when hub reports active task.
            busy_box[0] = True
            busy_resp = client.post("/api/update/apply", headers=headers)
            assert busy_resp.status_code == 409
            busy_body = busy_resp.json()
            assert busy_body["detail"] == "当前有任务正在运行，请停止后再更新。"
            assert set(busy_body["status"].keys()) == EXPECTED_SNAPSHOT_KEYS
            assert busy_body["status"]["busy_deferred"] is True

            # 6. Once idle, `POST /api/update/apply` fast-forwards and marks `restart_required`.
            busy_box[0] = False
            ok_apply = client.post("/api/update/apply", headers=headers)
            assert ok_apply.status_code == 200
            apply_data = ok_apply.json()
            assert apply_data["state"] == "restart_required"
            assert apply_data["restart_required"] is True
            assert apply_data["message"] == "已更新至 v0.1.2，请重启 MySky 生效"
            assert _git(local, "rev-parse", "HEAD") == sha2


def test_background_scheduler_runs_when_enabled_and_cancels_cleanly(
    tmp_path: pathlib.Path,
) -> None:
    repo = tmp_path / "bg_repo"
    sha1 = _init_git_repo(repo, commit_date="2026-12-23T10:00:00Z")
    routes = {
        "/repos/MINT-SJTU/MySky/releases/latest": (
            200,
            {
                "tag_name": "v0.1.1",
                "published_at": "2026-12-23T10:00:00Z",
                "body": "Up to date",
                "html_url": "https://github.com/MINT-SJTU/MySky/releases/tag/v0.1.1",
                "target_commitish": sha1,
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
        upd_mgr = UpdateManager(upd_cfg, state_dir=state_dir, repo_root=repo)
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
            assert st["state"] == "up_to_date"
            assert st["last_checked_at"] is not None
            assert st["next_check_at"] is not None
            assert len(srv.requests) >= 1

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
        "/repos/MINT-SJTU/MySky/commits/main": (
            200,
            {
                "sha": fake_sha,
                "html_url": f"https://github.com/MINT-SJTU/MySky/commit/{fake_sha}",
                "commit": {
                    "message": "feat: cli update check",
                    "committer": {"date": "2099-01-01T00:00:00Z"},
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


def test_release_workflow_definition() -> None:
    repo_root = pathlib.Path(__file__).resolve().parents[1]
    wf_path = repo_root / ".github" / "workflows" / "release.yml"
    assert wf_path.is_file()
    text = wf_path.read_text(encoding="utf-8")
    assert 'cron: "0 2 * * *"' in text
    assert "workflow_dispatch:" in text
    assert "force:" in text
    assert "prerelease:" in text
    assert "contents: write" in text
    assert "fetch-depth: 0" in text
    assert "python scripts/check_hygiene.py --all" in text
    assert "npm ci --ignore-scripts" in text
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
    fake_npm = local_bin / "npm"
    fake_npm.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
    fake_npm.chmod(0o755)

    monkeypatch.setattr(pathlib.Path, "home", classmethod(lambda cls: fake_home))
    mgr = UpdateManager(UpdateSettings(), repo_root=tmp_path)
    cmd, env = mgr._resolve_npm_command({"PATH": "/nonexistent-empty-bin"})
    assert cmd == str(fake_npm)
    assert env["PATH"].split(os.pathsep)[0] == str(local_bin)
