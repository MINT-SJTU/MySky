"""Neural VAD (Silero / FireRedVAD), GTCRN neural denoiser, pure-NumPy spectral denoiser, and pipeline factory."""

from __future__ import annotations

import contextlib
import importlib.util
import os
import pathlib
import threading
from collections.abc import Callable
from dataclasses import dataclass, replace
from typing import Any, Literal

import numpy as np

from ..config import (
    DEFAULT_LOCAL_ASR_MODEL,
    AudioSettings,
    DenoiseMode,
    LocalAsrModel,
    VoiceSensitivity,
)
from .asr import (
    _MISSING_QWEN3_TORCH_MSG,
    _default_model_cache_root,
    coerce_local_asr_model,
    is_apple_silicon,
    is_cuda_available,
    is_qwen3_torch_available,
    probe_local_asr_status,
    qwen3_asr_display_name,
    resolve_qwen3_asr_engine,
)
from .pipeline import AudioGatePipeline, DenoiserHook, EnergySpectralVad, VadHook

NeuralVadKind = Literal["silero", "fire_red"]
VadBackendKind = Literal["silero", "fire_red", "energy"]
_Float32Array = np.ndarray[Any, np.dtype[np.float32]]

_SILERO_VAD_CANDIDATES: tuple[str, ...] = (
    "silero_vad.onnx",
    "silero_vad_v5.onnx",
    "silero_vad.int8.onnx",
)
_FIRERED_VAD_CANDIDATES: tuple[str, ...] = (
    "fire_red_vad.int8.onnx",
    "fire_red_vad.onnx",
)
_GTCRN_DENOISER_CANDIDATES: tuple[str, ...] = (
    "gtcrn_simple.onnx",
    "gtcrn.onnx",
    "gtcrn_int8.onnx",
)
_MIN_VAD_MODEL_BYTES = 100_000
_MIN_DENOISER_MODEL_BYTES = 50_000


def _valid_model_file(path: pathlib.Path, min_bytes: int) -> bool:
    try:
        return path.is_file() and path.stat().st_size >= min_bytes
    except OSError:
        return False


def _search_named_file_in_dir(
    directory: pathlib.Path,
    candidates: tuple[str, ...],
    min_bytes: int,
) -> pathlib.Path | None:
    try:
        if not directory.is_dir():
            return None
    except OSError:
        return None
    for name in candidates:
        p = directory / name
        if _valid_model_file(p, min_bytes):
            return p
    return None


def _search_named_file_tree(
    roots: list[pathlib.Path],
    candidates: tuple[str, ...],
    min_bytes: int,
) -> pathlib.Path | None:
    seen: set[pathlib.Path] = set()
    for root in roots:
        try:
            resolved = root.resolve()
        except OSError:
            resolved = root
        if resolved in seen:
            continue
        seen.add(resolved)
        direct = _search_named_file_in_dir(root, candidates, min_bytes)
        if direct is not None:
            return direct
        try:
            if not root.is_dir():
                continue
            entries = list(root.iterdir())
        except OSError:
            continue
        children: list[pathlib.Path] = []
        for entry in entries:
            with contextlib.suppress(OSError):
                if entry.is_dir():
                    children.append(entry)
        children.sort(key=lambda p: p.name)
        for child in children:
            found = _search_named_file_in_dir(child, candidates, min_bytes)
            if found is not None:
                return found
    return None


def _default_search_roots(local_asr_model_dir: str = "") -> list[pathlib.Path]:
    roots: list[pathlib.Path] = []
    if local_asr_model_dir.strip():
        roots.append(pathlib.Path(local_asr_model_dir.strip()).expanduser())
    roots.append(_default_model_cache_root())
    return roots


def resolve_silero_vad_model(
    model_path: str = "",
    *,
    local_asr_model_dir: str = "",
) -> pathlib.Path | None:
    """Locate a valid Silero VAD ONNX model file (`>= 100 KB`)."""
    explicit = (model_path or "").strip() or os.environ.get("MYSKY_VAD_MODEL_PATH", "").strip()
    if explicit:
        p = pathlib.Path(explicit).expanduser()
        if _valid_model_file(p, _MIN_VAD_MODEL_BYTES):
            if "fire_red" in p.name.lower() or "firered" in p.name.lower():
                return None
            return p
        return _search_named_file_tree([p], _SILERO_VAD_CANDIDATES, _MIN_VAD_MODEL_BYTES)
    return _search_named_file_tree(
        _default_search_roots(local_asr_model_dir),
        _SILERO_VAD_CANDIDATES,
        _MIN_VAD_MODEL_BYTES,
    )


def resolve_firered_vad_model(
    model_path: str = "",
    *,
    local_asr_model_dir: str = "",
) -> pathlib.Path | None:
    """Locate a valid FireRedVAD ONNX model file (`>= 100 KB`)."""
    explicit = (model_path or "").strip() or os.environ.get("MYSKY_VAD_MODEL_PATH", "").strip()
    if explicit:
        p = pathlib.Path(explicit).expanduser()
        if _valid_model_file(p, _MIN_VAD_MODEL_BYTES):
            if "fire_red" in p.name.lower() or "firered" in p.name.lower():
                return p
            return None
        return _search_named_file_tree([p], _FIRERED_VAD_CANDIDATES, _MIN_VAD_MODEL_BYTES)
    return _search_named_file_tree(
        _default_search_roots(local_asr_model_dir),
        _FIRERED_VAD_CANDIDATES,
        _MIN_VAD_MODEL_BYTES,
    )


def resolve_neural_vad_model(
    model_path: str = "",
    *,
    local_asr_model_dir: str = "",
) -> tuple[pathlib.Path, NeuralVadKind] | None:
    """Locate an installed neural VAD ONNX file (Silero VAD or FireRedVAD)."""
    explicit = (model_path or "").strip() or os.environ.get("MYSKY_VAD_MODEL_PATH", "").strip()
    if explicit:
        p = pathlib.Path(explicit).expanduser()
        if _valid_model_file(p, _MIN_VAD_MODEL_BYTES):
            low = p.name.lower()
            kind: NeuralVadKind = (
                "fire_red" if ("fire_red" in low or "firered" in low) else "silero"
            )
            return p, kind
        silero_dir = _search_named_file_tree([p], _SILERO_VAD_CANDIDATES, _MIN_VAD_MODEL_BYTES)
        if silero_dir is not None:
            return silero_dir, "silero"
        firered_dir = _search_named_file_tree([p], _FIRERED_VAD_CANDIDATES, _MIN_VAD_MODEL_BYTES)
        if firered_dir is not None:
            return firered_dir, "fire_red"
        return None
    silero = resolve_silero_vad_model("", local_asr_model_dir=local_asr_model_dir)
    if silero is not None:
        return silero, "silero"
    firered = resolve_firered_vad_model("", local_asr_model_dir=local_asr_model_dir)
    if firered is not None:
        return firered, "fire_red"
    return None


def resolve_gtcrn_denoiser_model(
    model_path: str = "",
    *,
    local_asr_model_dir: str = "",
) -> pathlib.Path | None:
    """Locate a valid GTCRN ONNX speech enhancement model file (`>= 50 KB`)."""
    explicit = (model_path or "").strip() or os.environ.get("MYSKY_DENOISER_MODEL_PATH", "").strip()
    if explicit:
        p = pathlib.Path(explicit).expanduser()
        if _valid_model_file(p, _MIN_DENOISER_MODEL_BYTES):
            return p
        return _search_named_file_tree([p], _GTCRN_DENOISER_CANDIDATES, _MIN_DENOISER_MODEL_BYTES)
    return _search_named_file_tree(
        _default_search_roots(local_asr_model_dir),
        _GTCRN_DENOISER_CANDIDATES,
        _MIN_DENOISER_MODEL_BYTES,
    )


def coerce_denoise_mode(raw: object, default: DenoiseMode) -> DenoiseMode:
    if raw == "off":
        return "off"
    if raw == "balanced":
        return "balanced"
    if raw == "neural":
        return "neural"
    return default


def coerce_voice_sensitivity(raw: object, default: VoiceSensitivity) -> VoiceSensitivity:
    if raw == "high":
        return "high"
    if raw == "balanced":
        return "balanced"
    if raw == "strict":
        return "strict"
    return default


def probe_local_audio_capabilities(audio_cfg: AudioSettings | None = None) -> dict[str, Any]:
    """Inspect local ASR (`mlx-audio` / `sherpa-onnx`) availability and discovered VAD / GTCRN / ASR models."""
    if audio_cfg is not None:
        local_asr_model: LocalAsrModel = coerce_local_asr_model(
            audio_cfg.local_asr_model, DEFAULT_LOCAL_ASR_MODEL
        )
        local_asr_model_dir = audio_cfg.local_asr_model_dir
        vad_model_path = audio_cfg.vad_model_path
        denoiser_model_path = audio_cfg.denoiser_model_path
    else:
        local_asr_model = coerce_local_asr_model(
            os.environ.get("MYSKY_LOCAL_ASR_MODEL", ""), DEFAULT_LOCAL_ASR_MODEL
        )
        local_asr_model_dir = os.environ.get("MYSKY_LOCAL_ASR_MODEL_DIR", "").strip()
        vad_model_path = os.environ.get("MYSKY_VAD_MODEL_PATH", "").strip()
        denoiser_model_path = os.environ.get("MYSKY_DENOISER_MODEL_PATH", "").strip()
    apple_silicon = is_apple_silicon()
    mlx_audio_installed = importlib.util.find_spec("mlx_audio") is not None
    sherpa_installed = importlib.util.find_spec("sherpa_onnx") is not None
    qwen3_torch_installed = is_qwen3_torch_available()
    silero_path = resolve_silero_vad_model(vad_model_path, local_asr_model_dir=local_asr_model_dir)
    firered_vad_path = resolve_firered_vad_model(
        vad_model_path, local_asr_model_dir=local_asr_model_dir
    )
    neural_vad = resolve_neural_vad_model(vad_model_path, local_asr_model_dir=local_asr_model_dir)
    gtcrn_path = resolve_gtcrn_denoiser_model(
        denoiser_model_path, local_asr_model_dir=local_asr_model_dir
    )
    local_asr_ready, local_asr_detail = probe_local_asr_status(
        local_asr_model_dir, model=local_asr_model
    )
    local_asr_engine: str
    if local_asr_model == "firered_asr2":
        local_asr_engine = "firered_onnx" if sherpa_installed else "unsupported"
        if not sherpa_installed:
            local_asr_ready = False
    else:
        local_asr_engine = resolve_qwen3_asr_engine(local_asr_model, model_dir=local_asr_model_dir)
        if local_asr_engine == "mlx":
            if not (apple_silicon and mlx_audio_installed):
                local_asr_ready = False
        elif local_asr_engine == "sherpa_onnx":
            if not sherpa_installed:
                local_asr_ready = False
        elif local_asr_engine == "torch":
            if not qwen3_torch_installed:
                local_asr_ready = False
        else:
            local_asr_ready = False
    cuda_available = (
        is_cuda_available() if (local_asr_engine == "torch" and qwen3_torch_installed) else False
    )
    neural_vad_ready = bool(sherpa_installed and neural_vad is not None)
    vad_backend: VadBackendKind = (
        neural_vad[1] if (sherpa_installed and neural_vad is not None) else "energy"
    )
    return {
        "apple_silicon": apple_silicon,
        "mlx_audio_installed": mlx_audio_installed,
        "sherpa_onnx_installed": sherpa_installed,
        "qwen3_torch_installed": qwen3_torch_installed,
        "cuda_available": cuda_available,
        "local_asr_model": local_asr_model,
        "local_asr_engine": local_asr_engine,
        "local_asr_ready": bool(local_asr_ready),
        "local_asr_detail": local_asr_detail,
        "silero_vad_ready": bool(sherpa_installed and silero_path is not None),
        "silero_vad_path": str(silero_path) if silero_path is not None else "",
        "firered_vad_ready": bool(sherpa_installed and firered_vad_path is not None),
        "firered_vad_path": str(firered_vad_path) if firered_vad_path is not None else "",
        "neural_vad_ready": neural_vad_ready,
        "vad_backend": vad_backend,
        "gtcrn_denoiser_ready": bool(sherpa_installed and gtcrn_path is not None),
        "gtcrn_denoiser_path": str(gtcrn_path) if gtcrn_path is not None else "",
    }


def public_local_audio_capabilities(audio_cfg: AudioSettings | None = None) -> dict[str, Any]:
    """Return HTTP-safe local audio readiness flags and user hints (never raw host paths)."""
    caps = probe_local_audio_capabilities(audio_cfg)
    apple_silicon = bool(caps["apple_silicon"])
    mlx_audio_installed = bool(caps["mlx_audio_installed"])
    sherpa_installed = bool(caps["sherpa_onnx_installed"])
    qwen3_torch_installed = bool(caps.get("qwen3_torch_installed", False))
    cuda_available = bool(caps.get("cuda_available", False))
    local_asr_model: LocalAsrModel = coerce_local_asr_model(
        caps.get("local_asr_model"), DEFAULT_LOCAL_ASR_MODEL
    )
    local_asr_engine = str(caps.get("local_asr_engine") or "")
    silero_ready = bool(caps["silero_vad_ready"])
    neural_vad_ready = bool(caps["neural_vad_ready"])
    gtcrn_ready = bool(caps["gtcrn_denoiser_ready"])
    local_asr_ready = bool(caps["local_asr_ready"])
    vad_backend = str(caps["vad_backend"])
    local_asr_detail = str(caps.get("local_asr_detail") or "")

    if not sherpa_installed:
        vad_hint = "未安装 sherpa-onnx，当前使用能量频谱 VAD 回退"
        gtcrn_hint = "未安装 sherpa-onnx，深度降噪将自动回退到标准降噪"
    else:
        if vad_backend == "silero":
            vad_hint = "Silero 神经 VAD 已就绪"
        elif vad_backend == "fire_red":
            vad_hint = "FireRedVAD 神经检测已就绪"
        else:
            vad_hint = (
                "未检测到神经 VAD 权重（运行 mysky setup-voice 可一键下载，当前使用能量频谱回退）"
            )
        gtcrn_hint = (
            "GTCRN 深度神经降噪已就绪"
            if gtcrn_ready
            else "未检测到 gtcrn_simple.onnx（运行 mysky setup-voice 后生效，当前自动回退到标准降噪）"
        )

    if local_asr_model == "firered_asr2":
        if not sherpa_installed:
            asr_hint = "未安装 sherpa-onnx（运行 pip install 'mysky[local-asr]'）"
        elif local_asr_ready:
            asr_hint = "FireRedASR2-CTC（小红书备选）离线识别已就绪"
        elif "不兼容" in local_asr_detail or "不完整" in local_asr_detail:
            asr_hint = local_asr_detail
        else:
            asr_hint = "未检测到 FireRedASR2 模型（按需下载：运行 mysky setup-voice --asr-model firered_asr2）"
    else:
        qwen_label = qwen3_asr_display_name(local_asr_model)
        quant_tag = "MLX 4bit" if local_asr_model == "qwen3_asr_17b" else "MLX 8bit"
        setup_cmd = (
            "mysky setup-voice"
            if local_asr_model == DEFAULT_LOCAL_ASR_MODEL
            else f"mysky setup-voice --asr-model {local_asr_model}"
        )
        if local_asr_engine == "mlx":
            if not mlx_audio_installed:
                asr_hint = "未安装 mlx-audio（运行 pip install 'mysky[local-asr]'）"
            elif local_asr_ready:
                asr_hint = f"{qwen_label} ({quant_tag}) 离线识别已就绪"
            elif "不兼容" in local_asr_detail or "不完整" in local_asr_detail:
                asr_hint = local_asr_detail
            else:
                asr_hint = f"未检测到 {qwen_label} 模型（运行 {setup_cmd} 一键下载）"
        elif local_asr_engine == "sherpa_onnx":
            if not sherpa_installed:
                asr_hint = "未安装 sherpa-onnx（运行 pip install 'mysky[local-asr]'）"
            elif local_asr_ready:
                asr_hint = "Qwen3-ASR-0.6B (sherpa-onnx INT8) 离线识别已就绪"
            elif "不兼容" in local_asr_detail or "不完整" in local_asr_detail:
                asr_hint = local_asr_detail
            else:
                asr_hint = "未检测到 Qwen3-ASR-0.6B (ONNX) 模型（运行 mysky setup-voice 一键下载）"
        elif local_asr_engine == "torch":
            device_tag = "PyTorch CUDA" if cuda_available else "PyTorch CPU"
            if not qwen3_torch_installed:
                asr_hint = _MISSING_QWEN3_TORCH_MSG
            elif local_asr_ready:
                asr_hint = f"{qwen_label} ({device_tag}) 离线识别已就绪"
            elif "不兼容" in local_asr_detail or "不完整" in local_asr_detail:
                asr_hint = local_asr_detail
            else:
                asr_hint = f"未检测到 {qwen_label} ({device_tag}) 模型（运行 {setup_cmd} 一键下载）"
        elif local_asr_model == "qwen3_asr_17b":
            asr_hint = _MISSING_QWEN3_TORCH_MSG
        else:
            asr_hint = "未安装 sherpa-onnx 或 qwen-asr（运行 pip install 'mysky[local-asr]' 启用 Qwen3-ASR-0.6B）"

    return {
        "apple_silicon": apple_silicon,
        "mlx_audio_installed": mlx_audio_installed,
        "sherpa_onnx_installed": sherpa_installed,
        "qwen3_torch_installed": qwen3_torch_installed,
        "cuda_available": cuda_available,
        "local_asr_model": local_asr_model,
        "local_asr_engine": local_asr_engine,
        "local_asr_ready": local_asr_ready,
        "silero_vad_ready": silero_ready,
        "neural_vad_ready": neural_vad_ready,
        "gtcrn_denoiser_ready": gtcrn_ready,
        "vad_backend": vad_backend,
        "silero_vad_hint": vad_hint,
        "gtcrn_denoiser_hint": gtcrn_hint,
        "local_asr_hint": asr_hint,
    }


class SpectralDenoiser:
    """Zero-dependency pure-NumPy streaming STFT Wiener denoiser (256-sample sqrt-Hann, 128-hop).

    Tracks stationary broadband noise PSD only on low-tonality / quiet frames (never adapting
    upward during speech or pure tonal signals) and applies a decision-directed Wiener gain
    with a conservative floor (`gain_floor=0.20`) so stationary HVAC/fan/keyboard noise drops
    ~10-13 dB while preserving natural near-field speech clarity, 16 ms total startup latency,
    and exact frame length across arbitrary chunk-size transitions.
    """

    def __init__(
        self,
        *,
        sample_rate: int = 16000,
        fft_size: int = 256,
        hop_size: int = 128,
        gain_floor: float = 0.20,
        alpha: float = 0.85,
        dd_beta: float = 0.75,
    ) -> None:
        self.sample_rate = max(8000, int(sample_rate))
        self.fft_size = max(128, int(fft_size))
        self.hop_size = max(64, int(hop_size))
        if self.hop_size * 2 != self.fft_size:
            self.hop_size = self.fft_size // 2
            self.fft_size = self.hop_size * 2
        self.gain_floor = max(0.05, min(0.95, float(gain_floor)))
        self.alpha = max(0.1, float(alpha))
        self.dd_beta = max(0.0, min(0.98, float(dd_beta)))
        # Periodic sqrt-Hann window guarantees exact COLA: win[:hop]^2 + win[hop:]^2 == 1.0.
        n = np.arange(self.fft_size, dtype=np.float32)
        self._win = np.sqrt(
            np.maximum(0.0, 0.5 * (1.0 - np.cos(2.0 * np.pi * n / float(self.fft_size))))
        ).astype(np.float32)
        self._n_bins = self.fft_size // 2 + 1
        self._lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._prev_half: _Float32Array = np.zeros(self.hop_size, dtype=np.float32)
            self._ola_tail: _Float32Array = np.zeros(self.hop_size, dtype=np.float32)
            self._in_buf: _Float32Array = np.zeros(0, dtype=np.float32)
            # Pre-prime exact 1-hop startup latency at stream start so mid-stream chunk
            # size changes (e.g. 512 -> 320 -> 173) never insert zero gaps.
            self._out_buf: _Float32Array = np.zeros(self.hop_size, dtype=np.float32)
            self._noise_psd: _Float32Array = np.zeros(self._n_bins, dtype=np.float32)
            self._prev_clean_power: _Float32Array = np.zeros(self._n_bins, dtype=np.float32)
            self._prev_gain: _Float32Array = np.ones(self._n_bins, dtype=np.float32)
            self._noise_frames = 0
            self._hops_seen = 0
            self._primed_samples = self.hop_size

    def _process_hop_locked(self, hop_in: np.ndarray) -> np.ndarray:
        self._hops_seen += 1
        block = np.concatenate((self._prev_half, hop_in))
        self._prev_half = hop_in.copy()

        block_rms = float(np.sqrt(np.mean(block * block)))
        if block_rms < 1e-7:
            out_hop = self._ola_tail.copy()
            self._ola_tail.fill(0.0)
            self._prev_clean_power.fill(0.0)
            return out_hop

        windowed = block * self._win
        spec = np.fft.rfft(windowed)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        total_power = float(np.sum(power)) + 1e-12

        # Distinguish broadband stationary noise from tonal / harmonic speech so clean speech
        # or synthetic sine probes never poison the noise PSD estimate.
        # Skip hop #1 for noise PSD seeding because its leading half is zero-padded and would
        # underestimate stationary noise power by ~2x on hop #2.
        eps = 1e-12
        peak_ratio = float(np.max(power)) / total_power
        sfm = float(np.exp(np.mean(np.log(power + eps)))) / (float(np.mean(power)) + eps)
        is_broadband = sfm >= 0.16 and peak_ratio <= 0.18
        noise_total = float(np.sum(self._noise_psd))

        if self._hops_seen >= 2 and is_broadband and block_rms <= 0.05:
            if self._noise_frames == 0:
                self._noise_psd = power.copy()
                self._noise_frames = 1
            elif total_power <= 2.2 * max(noise_total, 1e-12) or block_rms <= 0.015:
                rate = 0.35 if self._noise_frames < 8 else 0.08
                self._noise_psd = ((1.0 - rate) * self._noise_psd + rate * power).astype(np.float32)
                self._noise_frames += 1
        elif self._hops_seen >= 2 and self._noise_frames > 0 and total_power < 0.8 * noise_total:
            # Allow slow downward tracking if ambient noise genuinely drops.
            self._noise_psd = (0.96 * self._noise_psd + 0.04 * power).astype(np.float32)

        if self._noise_frames == 0 or float(np.sum(self._noise_psd)) <= 1e-12:
            gain: _Float32Array = np.ones(self._n_bins, dtype=np.float32)
            self._prev_clean_power = power.copy()
        else:
            noise_floor = np.maximum(self._noise_psd, 1e-12)
            gamma = power / noise_floor
            xi = self.dd_beta * (self._prev_clean_power / noise_floor) + (
                1.0 - self.dd_beta
            ) * np.maximum(0.0, gamma - 1.0)
            wiener = xi / (xi + self.alpha)
            g_target = np.clip(wiener, self.gain_floor, 1.0).astype(np.float32)
            gain = (0.25 * self._prev_gain + 0.75 * g_target).astype(np.float32)
            self._prev_clean_power = (gain * gain) * power
        self._prev_gain = gain

        enhanced_block = np.fft.irfft(spec * gain, n=self.fft_size).astype(np.float32) * self._win
        out_hop = (self._ola_tail + enhanced_block[: self.hop_size]).astype(np.float32)
        self._ola_tail = enhanced_block[self.hop_size :].copy()
        if not np.all(np.isfinite(out_hop)):
            out_hop = np.nan_to_num(out_hop, nan=0.0, posinf=0.0, neginf=0.0)
        return out_hop

    def _sanitize_input(self, frame_f32: np.ndarray) -> np.ndarray:
        arr: _Float32Array = np.asarray(frame_f32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return np.zeros(0, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return arr

    def _drain_complete_hops_locked(self, arr: np.ndarray) -> None:
        self._in_buf = np.concatenate((self._in_buf, arr)) if self._in_buf.size else arr.copy()
        chunks: list[np.ndarray] = []
        while self._in_buf.size >= self.hop_size:
            hop_in = self._in_buf[: self.hop_size]
            self._in_buf = self._in_buf[self.hop_size :]
            chunks.append(self._process_hop_locked(hop_in))
        if chunks:
            produced = np.concatenate(chunks)
            self._out_buf = (
                np.concatenate((self._out_buf, produced)) if self._out_buf.size else produced
            )

    def enhance(self, frame_f32: np.ndarray) -> np.ndarray:
        """Stream frame enhancement with exact length and zero mid-stream zero-padding holes."""
        arr = self._sanitize_input(frame_f32)
        n = int(arr.size)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        with self._lock:
            self._drain_complete_hops_locked(arr)
            if self._out_buf.size < n:
                # Prime constant hop startup latency ONCE so arbitrary non-hop streams never insert holes.
                deficit = n - self._out_buf.size
                budget_left = max(0, self.hop_size - self._primed_samples)
                pad_len = max(deficit, budget_left)
                self._primed_samples += pad_len
                prefix = np.zeros(pad_len, dtype=np.float32)
                self._out_buf = (
                    np.concatenate((prefix, self._out_buf)) if self._out_buf.size else prefix
                )
            out = self._out_buf[:n].copy()
            self._out_buf = self._out_buf[n:]
            return out

    def flush_tail(self, tail_f32: np.ndarray) -> np.ndarray:
        """Drain an end-of-utterance tail frame, zero-padding any final partial hop cleanly."""
        arr = self._sanitize_input(tail_f32)
        n = int(arr.size)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        with self._lock:
            self._drain_complete_hops_locked(arr)
            if self._out_buf.size < n and self._in_buf.size > 0:
                pad = np.zeros(self.hop_size - self._in_buf.size, dtype=np.float32)
                tail_hop = np.concatenate((self._in_buf, pad))
                self._in_buf = np.zeros(0, dtype=np.float32)
                tail_out = self._process_hop_locked(tail_hop)
                self._out_buf = (
                    np.concatenate((self._out_buf, tail_out)) if self._out_buf.size else tail_out
                )
            if self._out_buf.size >= n:
                out = self._out_buf[:n].copy()
                self._out_buf = self._out_buf[n:]
                return out
            out = np.zeros(n, dtype=np.float32)
            if self._out_buf.size:
                out[: self._out_buf.size] = self._out_buf
                self._out_buf = np.zeros(0, dtype=np.float32)
            return out


def _call_with_ndarray_or_list(fn: Callable[[Any], Any], samples: np.ndarray) -> Any:
    contiguous = np.ascontiguousarray(samples, dtype=np.float32)
    try:
        return fn(contiguous)
    except TypeError:
        return fn(contiguous.tolist())


class SileroOnnxVad:
    """Streaming neural VAD backed by `sherpa-onnx` (supports Silero VAD and FireRedVAD)."""

    is_neural: bool = True

    def __init__(
        self,
        model_path: str | pathlib.Path,
        *,
        sample_rate: int = 16000,
        threshold: float = 0.50,
        window_size: int = 512,
        num_threads: int = 1,
        vad_kind: NeuralVadKind = "silero",
        vad_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_path = pathlib.Path(model_path)
        self.sample_rate = max(8000, int(sample_rate))
        self.threshold = float(threshold)
        self.window_size = max(128, int(window_size))
        self.num_threads = max(1, int(num_threads))
        self.vad_kind: NeuralVadKind = vad_kind
        self._lock = threading.Lock()
        self._buf: _Float32Array = np.zeros(0, dtype=np.float32)
        self._last_prob = 0.0
        self._model = self._create_model(vad_factory)
        self._uses_is_speech = callable(getattr(self._model, "is_speech", None))
        if not self._uses_is_speech and not (
            callable(getattr(self._model, "accept_waveform", None))
            and callable(getattr(self._model, "is_speech_detected", None))
        ):
            raise TypeError("Unsupported neural VAD backend object")

    def _create_model(self, vad_factory: Callable[..., Any] | None) -> Any:
        if vad_factory is not None:
            return vad_factory(
                model=str(self.model_path),
                sample_rate=self.sample_rate,
                threshold=self.threshold,
                window_size=self.window_size,
                num_threads=self.num_threads,
                vad_kind=self.vad_kind,
            )
        import sherpa_onnx

        if self.vad_kind == "fire_red":
            fr_cls = getattr(sherpa_onnx, "FireRedVadModelConfig", None)
            if fr_cls is None:
                raise RuntimeError("Installed sherpa-onnx does not support FireRedVadModelConfig")
            try:
                fr_cfg = fr_cls(
                    model=str(self.model_path),
                    threshold=self.threshold,
                    min_silence_duration=0.0,
                    min_speech_duration=0.0,
                    window_size=self.window_size,
                )
            except TypeError:
                fr_cfg = fr_cls(
                    model=str(self.model_path),
                    threshold=self.threshold,
                    min_silence_duration=0.0,
                    min_speech_duration=0.0,
                )
            vad_cfg = sherpa_onnx.VadModelConfig(
                fire_red_vad=fr_cfg,
                sample_rate=self.sample_rate,
                num_threads=self.num_threads,
                provider="cpu",
            )
        else:
            silero_cfg = sherpa_onnx.SileroVadModelConfig(
                model=str(self.model_path),
                threshold=self.threshold,
                min_silence_duration=0.0,
                min_speech_duration=0.0,
                window_size=self.window_size,
            )
            vad_cfg = sherpa_onnx.VadModelConfig(
                silero_vad=silero_cfg,
                sample_rate=self.sample_rate,
                num_threads=self.num_threads,
                provider="cpu",
            )

        vad_model_cls = getattr(sherpa_onnx, "VadModel", None)
        if vad_model_cls is not None and callable(getattr(vad_model_cls, "create", None)):
            return vad_model_cls.create(vad_cfg)
        detector_cls = getattr(sherpa_onnx, "VoiceActivityDetector", None)
        if detector_cls is not None:
            return detector_cls(vad_cfg, buffer_size_in_seconds=5.0)
        raise RuntimeError(
            "Installed sherpa-onnx provides neither VadModel nor VoiceActivityDetector"
        )

    def _eval_window_locked(self, win: np.ndarray) -> float:
        if self._uses_is_speech:
            res = _call_with_ndarray_or_list(self._model.is_speech, win)
            if isinstance(res, bool):
                return 1.0 if res else 0.0
            return max(0.0, min(1.0, float(res)))
        _call_with_ndarray_or_list(self._model.accept_waveform, win)
        detected = bool(self._model.is_speech_detected())
        empty_fn = getattr(self._model, "empty", None)
        pop_fn = getattr(self._model, "pop", None)
        if callable(empty_fn) and callable(pop_fn):
            while not empty_fn():
                pop_fn()
        return 1.0 if detected else 0.0

    def probability(self, frame_f32: np.ndarray) -> float:
        arr: _Float32Array = np.asarray(frame_f32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return 0.0
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        with self._lock:
            self._buf = np.concatenate((self._buf, arr)) if self._buf.size else arr.copy()
            if self._buf.size < self.window_size:
                return self._last_prob
            max_prob = 0.0
            while self._buf.size >= self.window_size:
                win = self._buf[: self.window_size]
                self._buf = self._buf[self.window_size :]
                try:
                    prob = self._eval_window_locked(win)
                except Exception:
                    prob = 0.0
                self._last_prob = prob
                if prob > max_prob:
                    max_prob = prob
            return max_prob

    def reset(self) -> None:
        with self._lock:
            self._buf = np.zeros(0, dtype=np.float32)
            self._last_prob = 0.0
            reset_fn = getattr(self._model, "reset", None)
            if callable(reset_fn):
                reset_fn()


def _run_speech_denoiser(sd: Any, chunk: np.ndarray, sample_rate: int) -> np.ndarray:
    contiguous = np.ascontiguousarray(chunk, dtype=np.float32)
    runner = sd if callable(sd) else getattr(sd, "run", None)
    if not callable(runner):
        raise TypeError("Unsupported speech denoiser object")
    try:
        result = runner(contiguous, sample_rate)
    except TypeError:
        result = runner(contiguous.tolist(), sample_rate)
    samples = getattr(result, "samples", result)
    return np.asarray(samples, dtype=np.float32).reshape(-1)


class GtcrnOnnxDenoiser:
    """Neural GTCRN speech denoiser backed by `sherpa-onnx` Online/OfflineSpeechDenoiser.

    Prefers streaming `OnlineSpeechDenoiser` with exact sample-count buffering so `enhance()`
    always returns an array matching `len(frame_f32)`. When an older `sherpa-onnx` wheel only
    exposes `OfflineSpeechDenoiser`, uses `SpectralDenoiser` for real-time Track A gating and
    runs GTCRN `OfflineSpeechDenoiser` on completed utterances via `enhance_utterance()`.
    """

    is_neural: bool = True

    def __init__(
        self,
        model_path: str | pathlib.Path,
        *,
        sample_rate: int = 16000,
        num_threads: int = 1,
        denoiser_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_path = pathlib.Path(model_path)
        self.sample_rate = max(8000, int(sample_rate))
        self.num_threads = max(1, int(num_threads))
        self._lock = threading.Lock()
        self._in_buf: _Float32Array = np.zeros(0, dtype=np.float32)
        self._out_buf: _Float32Array = np.zeros(0, dtype=np.float32)
        self._primed_samples = 0
        self._hops_processed = 0
        self._online_sd: Any | None = None
        self._offline_sd: Any | None = None
        self._fallback_spectral: SpectralDenoiser | None = None
        self.utterance_only_asr: bool = False
        self.mode: Literal["online", "offline"] = "online"
        self._frame_shift: int = 256
        self._init_backend(denoiser_factory)
        if self._online_sd is not None:
            self._out_buf = np.zeros(self._frame_shift, dtype=np.float32)
            self._primed_samples = self._frame_shift

    def _init_backend(self, denoiser_factory: Callable[..., Any] | None) -> None:
        if denoiser_factory is not None:
            sd = denoiser_factory(
                model=str(self.model_path),
                sample_rate=self.sample_rate,
                num_threads=self.num_threads,
            )
            frame_shift = getattr(sd, "frame_shift_in_samples", None)
            if (
                isinstance(frame_shift, int)
                and not isinstance(frame_shift, bool)
                and frame_shift > 0
            ):
                self._online_sd = sd
                self._frame_shift = frame_shift
                self.mode = "online"
                self.utterance_only_asr = False
            else:
                self._offline_sd = sd
                self._fallback_spectral = SpectralDenoiser(sample_rate=self.sample_rate)
                self.mode = "offline"
                self.utterance_only_asr = True
            return

        import sherpa_onnx

        gtcrn_cfg = sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=str(self.model_path))
        model_cfg = sherpa_onnx.OfflineSpeechDenoiserModelConfig(
            gtcrn=gtcrn_cfg,
            num_threads=self.num_threads,
            provider="cpu",
        )
        online_cfg_cls = getattr(sherpa_onnx, "OnlineSpeechDenoiserConfig", None)
        online_cls = getattr(sherpa_onnx, "OnlineSpeechDenoiser", None)
        if online_cfg_cls is not None and online_cls is not None:
            sd = online_cls(online_cfg_cls(model=model_cfg))
            self._online_sd = sd
            raw_shift = getattr(sd, "frame_shift_in_samples", 256)
            self._frame_shift = (
                raw_shift
                if isinstance(raw_shift, int) and not isinstance(raw_shift, bool) and raw_shift > 0
                else 256
            )
            self.mode = "online"
            self.utterance_only_asr = False
            return

        offline_cfg_cls = getattr(sherpa_onnx, "OfflineSpeechDenoiserConfig", None)
        offline_cls = getattr(sherpa_onnx, "OfflineSpeechDenoiser", None)
        if offline_cfg_cls is not None and offline_cls is not None:
            self._offline_sd = offline_cls(offline_cfg_cls(model=model_cfg))
            self._fallback_spectral = SpectralDenoiser(sample_rate=self.sample_rate)
            self.mode = "offline"
            self.utterance_only_asr = True
            return

        raise RuntimeError(
            "Installed sherpa-onnx provides neither OnlineSpeechDenoiser nor OfflineSpeechDenoiser"
        )

    def _sanitize_input(self, frame_f32: np.ndarray) -> np.ndarray:
        arr: _Float32Array = np.asarray(frame_f32, dtype=np.float32).reshape(-1)
        if arr.size == 0:
            return np.zeros(0, dtype=np.float32)
        if not np.all(np.isfinite(arr)):
            arr = np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)
        return arr

    def _run_online_hop_safe_locked(self, hop_in: np.ndarray) -> np.ndarray:
        assert self._online_sd is not None
        try:
            y = _run_speech_denoiser(self._online_sd, hop_in, self.sample_rate)
            if y.size and not np.all(np.isfinite(y)):
                y = np.nan_to_num(y, nan=0.0, posinf=0.0, neginf=0.0)
            return y
        except Exception:
            return hop_in.copy()

    def _drain_online_hops_locked(self, arr: np.ndarray) -> None:
        self._in_buf = np.concatenate((self._in_buf, arr)) if self._in_buf.size else arr.copy()
        chunks: list[np.ndarray] = []
        hop = self._frame_shift
        while self._in_buf.size >= hop:
            hop_in = self._in_buf[:hop]
            self._in_buf = self._in_buf[hop:]
            y = self._run_online_hop_safe_locked(hop_in)
            self._hops_processed += 1
            if y.size == 0 and self._hops_processed == 1:
                # Online GTCRN STFT warm-up emits 0 samples on hop #1 and `hop` samples
                # thereafter; absorb that warm-up delay once at stream start (never mid-stream).
                y = np.zeros(hop, dtype=np.float32)
                self._primed_samples += hop
            if y.size:
                chunks.append(y)
        if chunks:
            produced = np.concatenate(chunks)
            self._out_buf = (
                np.concatenate((self._out_buf, produced)) if self._out_buf.size else produced
            )

    def enhance(self, frame_f32: np.ndarray) -> np.ndarray:
        """Stream frame enhancement with exact length and zero mid-stream zero-padding holes."""
        arr = self._sanitize_input(frame_f32)
        n = int(arr.size)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        if self._online_sd is None:
            assert self._fallback_spectral is not None
            return self._fallback_spectral.enhance(arr)

        with self._lock:
            self._drain_online_hops_locked(arr)
            if self._out_buf.size < n:
                deficit = n - self._out_buf.size
                budget_left = max(0, self._frame_shift - self._primed_samples)
                pad_len = max(deficit, budget_left)
                self._primed_samples += pad_len
                prefix = np.zeros(pad_len, dtype=np.float32)
                self._out_buf = (
                    np.concatenate((prefix, self._out_buf)) if self._out_buf.size else prefix
                )
            out = self._out_buf[:n].copy()
            self._out_buf = self._out_buf[n:]
            return out

    def flush_tail(self, tail_f32: np.ndarray) -> np.ndarray:
        """Drain an end-of-utterance tail frame, zero-padding any final partial hop cleanly."""
        arr = self._sanitize_input(tail_f32)
        n = int(arr.size)
        if n == 0:
            return np.zeros(0, dtype=np.float32)
        if self._online_sd is None:
            assert self._fallback_spectral is not None
            return self._fallback_spectral.flush_tail(arr)

        with self._lock:
            self._drain_online_hops_locked(arr)
            hop = self._frame_shift
            if self._out_buf.size < n and self._in_buf.size > 0:
                pad = np.zeros(hop - self._in_buf.size, dtype=np.float32)
                tail_in = np.concatenate((self._in_buf, pad))
                self._in_buf = np.zeros(0, dtype=np.float32)
                y_tail = self._run_online_hop_safe_locked(tail_in)
                if y_tail.size:
                    self._out_buf = (
                        np.concatenate((self._out_buf, y_tail)) if self._out_buf.size else y_tail
                    )
            if self._out_buf.size >= n:
                out = self._out_buf[:n].copy()
                self._out_buf = self._out_buf[n:]
                return out
            out = np.zeros(n, dtype=np.float32)
            if self._out_buf.size:
                out[: self._out_buf.size] = self._out_buf
                self._out_buf = np.zeros(0, dtype=np.float32)
            return out

    def enhance_utterance(self, pcm16: bytes, sample_rate: int = 16000) -> bytes:
        """Apply offline GTCRN enhancement on a finalized utterance (no-op in online mode)."""
        if self._offline_sd is None or not pcm16:
            return pcm16
        usable = len(pcm16) - (len(pcm16) % 2)
        if usable <= 0:
            return pcm16
        samples = np.frombuffer(pcm16[:usable], dtype="<i2").astype(np.float32) / 32768.0
        with self._lock:
            try:
                enhanced = _run_speech_denoiser(
                    self._offline_sd, samples, max(8000, int(sample_rate))
                )
            except Exception:
                return pcm16
        if enhanced.size == 0:
            return pcm16
        if not np.all(np.isfinite(enhanced)):
            enhanced = np.nan_to_num(enhanced, nan=0.0, posinf=0.0, neginf=0.0)
        return np.clip(enhanced * 32767.0, -32768, 32767).astype("<i2").tobytes()

    def reset(self) -> None:
        with self._lock:
            self._in_buf = np.zeros(0, dtype=np.float32)
            self._hops_processed = 0
            if self._online_sd is not None:
                self._out_buf = np.zeros(self._frame_shift, dtype=np.float32)
                self._primed_samples = self._frame_shift
                reset_fn = getattr(self._online_sd, "reset", None)
                if callable(reset_fn):
                    reset_fn()
                else:
                    flush_fn = getattr(self._online_sd, "flush", None)
                    if callable(flush_fn):
                        with contextlib.suppress(Exception):
                            flush_fn()
            else:
                self._out_buf = np.zeros(0, dtype=np.float32)
                self._primed_samples = 0
            if self._fallback_spectral is not None:
                self._fallback_spectral.reset()


@dataclass(frozen=True)
class AudioPipelineMeta:
    requested_denoise_mode: DenoiseMode
    effective_denoise_mode: DenoiseMode
    vad_backend: VadBackendKind
    voice_sensitivity: VoiceSensitivity
    denoise_fallback_reason: str = ""


def apply_voice_sensitivity(
    audio_cfg: AudioSettings,
    sensitivity: VoiceSensitivity,
    *,
    is_neural_vad: bool = False,
) -> AudioSettings:
    """Return calibrated `AudioSettings` for the selected voice sensitivity preset."""
    if sensitivity == "high":
        return replace(
            audio_cfg,
            vad_threshold=0.42,
            min_speech_rms=0.007,
            min_snr_ratio=1.65,
            onset_frames_idle=2,
            onset_frames_active=3,
            voice_sensitivity="high",
        )
    if sensitivity == "strict":
        return replace(
            audio_cfg,
            vad_threshold=max(audio_cfg.vad_threshold, 0.65),
            min_speech_rms=max(audio_cfg.min_speech_rms, 0.016),
            min_snr_ratio=max(audio_cfg.min_snr_ratio, 2.6),
            onset_frames_idle=max(audio_cfg.onset_frames_idle, 3),
            onset_frames_active=max(audio_cfg.onset_frames_active, 4),
            voice_sensitivity="strict",
        )
    # "balanced": preserve calibrated AudioSettings defaults (0.50 default threshold for neural VAD).
    vad_thr = (
        0.50
        if (is_neural_vad and audio_cfg.vad_threshold == AudioSettings.vad_threshold)
        else audio_cfg.vad_threshold
    )
    return replace(audio_cfg, vad_threshold=vad_thr, voice_sensitivity="balanced")


def build_audio_gate_pipeline(
    audio_cfg: AudioSettings,
    *,
    denoise_mode: DenoiseMode | None = None,
    sensitivity: VoiceSensitivity | None = None,
    active: bool = False,
    tts_active: bool = False,
    partial_interval_ms: int | None = None,
    initial_utterance_id: int = 0,
    defer_utterance_enhance: bool = False,
    vad_factory: Callable[..., Any] | None = None,
    denoiser_factory: Callable[..., Any] | None = None,
    pipeline_cls: type[AudioGatePipeline] = AudioGatePipeline,
) -> tuple[AudioGatePipeline, AudioPipelineMeta]:
    """Build a calibrated `AudioGatePipeline` with real neural VAD and selectable denoising.

    Never fails audio startup if optional `sherpa-onnx` or neural ONNX models are missing:
    - Neural VAD gracefully falls back to calibrated `EnergySpectralVad`.
    - `denoise_mode="neural"` gracefully falls back to `SpectralDenoiser` (`balanced`).
    """
    req_mode: DenoiseMode = denoise_mode if denoise_mode is not None else audio_cfg.denoise_mode
    req_sens: VoiceSensitivity = (
        sensitivity if sensitivity is not None else audio_cfg.voice_sensitivity
    )
    sherpa_installed = importlib.util.find_spec("sherpa_onnx") is not None

    # 1. Resolve VAD (prefer neural Silero / FireRedVAD when installed; safe fallback to Energy).
    vad: VadHook
    vad_backend: VadBackendKind = "energy"
    is_neural_vad = False
    neural_cfg = apply_voice_sensitivity(audio_cfg, req_sens, is_neural_vad=True)
    discovered_vad = resolve_neural_vad_model(
        audio_cfg.vad_model_path,
        local_asr_model_dir=audio_cfg.local_asr_model_dir,
    )
    if vad_factory is not None or (sherpa_installed and discovered_vad is not None):
        vad_path: str | pathlib.Path
        vad_kind: NeuralVadKind
        if discovered_vad is not None:
            vad_path, vad_kind = discovered_vad
        else:
            vad_path = audio_cfg.vad_model_path or "silero_vad.onnx"
            low_name = str(vad_path).lower()
            vad_kind = "fire_red" if ("fire_red" in low_name or "firered" in low_name) else "silero"
        try:
            vad_window_size = (
                (512 if neural_cfg.sample_rate >= 16000 else 256)
                if vad_kind == "silero"
                else max(128, neural_cfg.frame_samples)
            )
            vad = SileroOnnxVad(
                vad_path,
                sample_rate=neural_cfg.sample_rate,
                threshold=neural_cfg.vad_threshold,
                window_size=vad_window_size,
                vad_kind=vad_kind,
                vad_factory=vad_factory,
            )
            vad_backend = vad_kind
            is_neural_vad = True
        except Exception:
            vad = EnergySpectralVad(sample_rate=audio_cfg.sample_rate)
            vad_backend = "energy"
            is_neural_vad = False
    else:
        vad = EnergySpectralVad(sample_rate=audio_cfg.sample_rate)

    effective_cfg = replace(
        apply_voice_sensitivity(audio_cfg, req_sens, is_neural_vad=is_neural_vad),
        denoise_mode=req_mode,
    )

    # 2. Resolve Denoiser according to requested mode.
    denoiser: DenoiserHook | None = None
    denoise_asr = False
    eff_mode: DenoiseMode = req_mode
    fallback_reason = ""

    if req_mode == "off":
        denoiser = None
        denoise_asr = False
        eff_mode = "off"
    elif req_mode == "balanced":
        denoiser = SpectralDenoiser(sample_rate=effective_cfg.sample_rate)
        denoise_asr = True
        eff_mode = "balanced"
    else:
        gtcrn_path = resolve_gtcrn_denoiser_model(
            audio_cfg.denoiser_model_path,
            local_asr_model_dir=audio_cfg.local_asr_model_dir,
        )
        if denoiser_factory is not None or (sherpa_installed and gtcrn_path is not None):
            target_path: str | pathlib.Path = (
                gtcrn_path
                if gtcrn_path is not None
                else (audio_cfg.denoiser_model_path or "gtcrn_simple.onnx")
            )
            try:
                denoiser = GtcrnOnnxDenoiser(
                    target_path,
                    sample_rate=effective_cfg.sample_rate,
                    denoiser_factory=denoiser_factory,
                )
                denoise_asr = True
                eff_mode = "neural"
            except Exception as exc:
                denoiser = SpectralDenoiser(sample_rate=effective_cfg.sample_rate)
                denoise_asr = True
                eff_mode = "balanced"
                fallback_reason = f"gtcrn_load_failed:{type(exc).__name__}"
        else:
            denoiser = SpectralDenoiser(sample_rate=effective_cfg.sample_rate)
            denoise_asr = True
            eff_mode = "balanced"
            fallback_reason = (
                "sherpa_onnx_missing" if not sherpa_installed else "gtcrn_model_missing"
            )

    gate = pipeline_cls(
        settings=effective_cfg,
        denoiser=denoiser,
        vad=vad,
        active=active,
        tts_active=tts_active,
        partial_interval_ms=partial_interval_ms,
        denoise_asr=denoise_asr,
        initial_utterance_id=initial_utterance_id,
        defer_utterance_enhance=defer_utterance_enhance,
    )
    meta = AudioPipelineMeta(
        requested_denoise_mode=req_mode,
        effective_denoise_mode=eff_mode,
        vad_backend=vad_backend,
        voice_sensitivity=req_sens,
        denoise_fallback_reason=fallback_reason,
    )
    return gate, meta


def extract_utterance_enhancer(
    gate: AudioGatePipeline,
) -> Callable[[bytes, int], bytes] | None:
    """Return an off-loop utterance enhancer callback when offline neural denoising is active."""
    if not gate.denoise_asr or gate.denoiser is None:
        return None
    if not bool(getattr(gate.denoiser, "utterance_only_asr", False)):
        return None
    fn = getattr(gate.denoiser, "enhance_utterance", None)
    return fn if callable(fn) else None
