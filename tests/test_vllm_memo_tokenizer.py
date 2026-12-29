"""Unit tests for offline local `memo_tokenizer_path` loading in `VllmDuplexPlanner`."""

from __future__ import annotations

import builtins
import json
import pathlib
import sys
import types
from dataclasses import dataclass
from typing import Any

import httpx
import pytest

from mysky.config import DuplexSettings
from mysky.duplex import VllmDuplexPlanner
from mysky.protocol import ActionKind, FrameRecord
from mysky.providers import PlannerError, TurnContext


@dataclass
class _FakeEncoding:
    ids: list[int]


def _install_fake_tokenizers(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Install a lightweight fake `tokenizers` module backed by real JSON file reads."""
    loaded_paths: list[str] = []

    class _FakeTokenizer:
        def __init__(self, vocab: dict[str, int]) -> None:
            self._vocab = vocab

        @classmethod
        def from_file(cls, path: str) -> _FakeTokenizer:
            loaded_paths.append(path)
            data = json.loads(pathlib.Path(path).read_text(encoding="utf-8"))
            if "model" not in data:
                raise ValueError("missing model section")
            return cls(dict(data["model"].get("vocab", {})))

        def encode(self, text: str, add_special_tokens: bool = False) -> _FakeEncoding:
            assert add_special_tokens is False
            tokens = text.split()
            return _FakeEncoding([self._vocab.get(tok, idx + 1) for idx, tok in enumerate(tokens)])

    mod = types.ModuleType("tokenizers")
    mod.Tokenizer = _FakeTokenizer  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "tokenizers", mod)
    return loaded_paths


def _block_imports(monkeypatch: pytest.MonkeyPatch, blocked: set[str]) -> None:
    for name in blocked:
        monkeypatch.delitem(sys.modules, name, raising=False)
    real_import = builtins.__import__

    def _guarded_import(
        name: str,
        globals_: Any = None,
        locals_: Any = None,
        fromlist: tuple[str, ...] = (),
        level: int = 0,
    ) -> Any:
        if name.split(".", 1)[0] in blocked:
            raise ModuleNotFoundError(f"No module named {name!r}", name=name)
        return real_import(name, globals_, locals_, fromlist, level)

    monkeypatch.setattr(builtins, "__import__", _guarded_import)


def _write_sample_tokenizer_json(path: pathlib.Path) -> None:
    payload = {
        "version": "1.0",
        "added_tokens": [
            {"id": 100, "content": "<custom_reserved>", "special": True},
            {"id": 101, "content": "regular_added_tok", "special": False},
        ],
        "model": {"type": "WordLevel", "vocab": {"memo": 1, "[READ]": 2}},
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _v32_client(reply: str) -> httpx.AsyncClient:
    def _handler(request: httpx.Request) -> httpx.Response:
        _ = request
        chunk = {
            "id": "req-memo",
            "choices": [
                {
                    "index": 0,
                    "delta": {"content": reply},
                    "finish_reason": "stop",
                    "stop_reason": 248046,
                }
            ],
        }
        raw = f"data: {json.dumps(chunk)}\n\ndata: [DONE]\n\n".encode()
        return httpx.Response(200, content=raw, headers={"content-type": "text/event-stream"})

    return httpx.AsyncClient(transport=httpx.MockTransport(_handler))


def _v32_ctx() -> TurnContext:
    frame = FrameRecord(1, 0, 1280, 720, b"fake-jpeg", "d-1", window_title="Editor")
    return TurnContext("s-memo", 1, 1, "Save note", frame, platform_os="macOS")


def test_memo_tokenizer_path_config_defaults_env_and_control_char_rejection(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("MYSKY_DUPLEX_MEMO_TOKENIZER_PATH", raising=False)
    assert DuplexSettings().memo_tokenizer_path == ""
    assert DuplexSettings.from_env().memo_tokenizer_path == ""

    planner = VllmDuplexPlanner(DuplexSettings(prompt_protocol="v32_stream"))
    assert planner._memo_tokenizer is None

    monkeypatch.setenv("MYSKY_DUPLEX_MEMO_TOKENIZER_PATH", "/tmp/tok/tokenizer.json")
    assert DuplexSettings.from_env().memo_tokenizer_path == "/tmp/tok/tokenizer.json"

    for bad in ("/tmp/a\nb", "/tmp/a\x00b", "/tmp/a\x7fb"):
        with pytest.raises(ValueError, match="memo_tokenizer_path"):
            DuplexSettings(memo_tokenizer_path=bad)


@pytest.mark.asyncio
@pytest.mark.parametrize("use_dir", [False, True])
async def test_offline_load_from_file_and_dir_validates_v32_memo_and_special_tokens(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    use_dir: bool,
) -> None:
    loaded = _install_fake_tokenizers(monkeypatch)
    tok_file = tmp_path / "tokenizer.json"
    _write_sample_tokenizer_json(tok_file)
    target = str(tmp_path if use_dir else tok_file)

    # 1) Valid memo passes v32_stream validation and commits cleanly
    client_ok = _v32_client("<|respond|>memo [READ] k=abc | n=1\nmove 10,20\nclick<|im_end|>")
    planner = VllmDuplexPlanner(
        DuplexSettings(prompt_protocol="v32_stream", memo_tokenizer_path=target),
        client=client_ok,
    )
    try:
        assert loaded == [str(tok_file)]
        assert planner._memo_tokenizer is not None
        assert planner._memo_tokenizer.all_special_tokens == ("<custom_reserved>",)

        res = await planner.plan(_v32_ctx())
        assert res.action.kind is ActionKind.CLICK
        assert planner._sessions["s-memo"].turns[0].assistant_content == (
            "<|respond|>memo [READ] k=abc | n=1\nmove 10,20\nclick"
        )
    finally:
        await planner.close()
        await client_ok.aclose()

    # 2) Special token extracted from tokenizer.json added_tokens is blocked in memo
    client_bad = _v32_client("<|respond|>memo [READ] k=<custom_reserved>\nmove 10,20<|im_end|>")
    planner_bad = VllmDuplexPlanner(
        DuplexSettings(prompt_protocol="v32_stream", memo_tokenizer_path=target),
        client=client_bad,
    )
    try:
        with pytest.raises(PlannerError, match="invalid Skydive-17"):
            await planner_bad.plan(_v32_ctx())
    finally:
        await planner_bad.close()
        await client_bad.aclose()

    # 3) Memo within 145 chars but exceeding 32 tokens is rejected fail-closed
    long_memo = "memo [READ] k=" + "a " * 31 + "b"
    assert len(long_memo) <= 145
    client_long = _v32_client(f"<|respond|>{long_memo}\nmove 10,20<|im_end|>")
    planner_long = VllmDuplexPlanner(
        DuplexSettings(prompt_protocol="v32_stream", memo_tokenizer_path=target),
        client=client_long,
    )
    try:
        with pytest.raises(PlannerError, match="invalid Skydive-17"):
            await planner_long.plan(_v32_ctx())
    finally:
        await planner_long.close()
        await client_long.aclose()


def test_fallback_to_transformers_local_files_only(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls: list[tuple[str, bool]] = []
    sentinel = object()

    class _FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, path: str, *, local_files_only: bool = False) -> Any:
            calls.append((path, local_files_only))
            return sentinel

    fake_tf = types.ModuleType("transformers")
    fake_tf.AutoTokenizer = _FakeAutoTokenizer  # type: ignore[attr-defined]

    # Case 1: tokenizers package missing, directory with tokenizer.json falls back to transformers
    _block_imports(monkeypatch, {"tokenizers"})
    monkeypatch.setitem(sys.modules, "transformers", fake_tf)
    tok_file = tmp_path / "tokenizer.json"
    _write_sample_tokenizer_json(tok_file)

    p1 = VllmDuplexPlanner(
        DuplexSettings(prompt_protocol="v32_stream", memo_tokenizer_path=str(tok_file))
    )
    assert p1._memo_tokenizer is sentinel
    assert calls == [(str(tmp_path), True)]

    # Case 2: tokenizers installed, directory has NO tokenizer.json -> falls back to transformers
    _install_fake_tokenizers(monkeypatch)
    no_json_dir = tmp_path / "spm_model"
    no_json_dir.mkdir()
    p2 = VllmDuplexPlanner(
        DuplexSettings(prompt_protocol="v32_stream", memo_tokenizer_path=str(no_json_dir))
    )
    assert p2._memo_tokenizer is sentinel
    assert calls[-1] == (str(no_json_dir), True)


def test_fail_closed_invalid_paths_corrupt_json_missing_deps_and_explicit_override(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Explicit memo_tokenizer always takes precedence over memo_tokenizer_path
    explicit = object()
    p_override = VllmDuplexPlanner(
        DuplexSettings(
            prompt_protocol="v32_stream",
            memo_tokenizer_path=str(tmp_path / "does_not_exist"),
        ),
        memo_tokenizer=explicit,
    )
    assert p_override._memo_tokenizer is explicit

    # Non-existent path fails closed immediately
    with pytest.raises(ValueError, match="does not exist"):
        VllmDuplexPlanner(
            DuplexSettings(
                prompt_protocol="v32_stream",
                memo_tokenizer_path=str(tmp_path / "missing" / "tokenizer.json"),
            )
        )

    # Non-JSON standalone file fails closed immediately
    bad_ext = tmp_path / "notes.txt"
    bad_ext.write_text("hello", encoding="utf-8")
    with pytest.raises(ValueError, match=r"\.json"):
        VllmDuplexPlanner(
            DuplexSettings(prompt_protocol="v32_stream", memo_tokenizer_path=str(bad_ext))
        )

    # Corrupted tokenizer.json fails closed when tokenizers is installed
    _install_fake_tokenizers(monkeypatch)
    corrupt = tmp_path / "corrupt.json"
    corrupt.write_text("{not-valid-json", encoding="utf-8")
    with pytest.raises(ValueError, match="Failed to load local memo tokenizer"):
        VllmDuplexPlanner(
            DuplexSettings(prompt_protocol="v32_stream", memo_tokenizer_path=str(corrupt))
        )

    # Missing both tokenizers and transformers fails closed with RuntimeError
    _block_imports(monkeypatch, {"tokenizers", "transformers"})
    valid = tmp_path / "tokenizer.json"
    _write_sample_tokenizer_json(valid)
    with pytest.raises(RuntimeError, match=r"tokenizers.*transformers"):
        VllmDuplexPlanner(
            DuplexSettings(prompt_protocol="v32_stream", memo_tokenizer_path=str(valid))
        )
