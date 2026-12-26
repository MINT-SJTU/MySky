"""Shared pytest fixtures for test isolation across developer hosts."""

from __future__ import annotations

import pathlib

import pytest


@pytest.fixture(autouse=True)
def _isolate_mysky_model_cache(monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path) -> None:
    """Prevent user-installed ONNX/MLX models in ~/.cache/mysky from altering unit tests.

    Tests that expect specific cached models explicitly populate or override
    ``XDG_CACHE_HOME`` / ``local_asr_model_dir`` themselves; without this guard,
    a developer machine that ran ``mysky setup-voice`` loads real Silero VAD /
    GTCRN ONNX weights during synthetic 440 Hz sine-wave tests and rejects them
    as non-speech.
    """
    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "_xdg_cache"))
