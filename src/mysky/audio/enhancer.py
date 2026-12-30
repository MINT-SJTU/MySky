"""Neural Silero VAD, GTCRN denoiser, pure-NumPy spectral denoiser, and pipeline factory."""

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

from ..config import DEFAULT_LOCAL_ASR_MODEL, AudioSettings, DenoiseMode, VoiceSensitivity
from .asr import (
    _MISSING_MLX_AUDIO_MSG,
    _MISSING_SHERPA_ONNX_MSG,
    _active_qwen3_model,
    _default_model_cache_root,
    _qwen3_meta,
    _unsupported_msg,
    coerce_local_asr_model,
    is_apple_silicon,
    probe_local_asr_status,
    resolve_qwen3_asr_engine,
)
from .pipeline import AudioGatePipeline, DenoiserHook, EnergySpectralVad, VadHook

NeuralVadKind = Literal["silero"]
VadBackendKind = Literal["silero", "energy"]
_Float32Array = np.ndarray[Any, np.dtype[np.float32]]
_SILERO_VAD_CANDIDATES = ("silero_vad.onnx", "silero_vad_v5.onnx", "silero_vad.int8.onnx")
_GTCRN_DENOISER_CANDIDATES = ("gtcrn_simple.onnx", "gtcrn.onnx", "gtcrn_int8.onnx")
_MIN_VAD_MODEL_BYTES, _MIN_DENOISER_MODEL_BYTES = 100_000, 50_000
_DENOISE_MODES: dict[str, DenoiseMode] = {"off": "off", "balanced": "balanced", "neural": "neural"}
_VOICE_SENSITIVITIES: dict[str, VoiceSensitivity] = {
    "high": "high",
    "balanced": "balanced",
    "strict": "strict",
}


def _valid_model_file(path: pathlib.Path, min_bytes: int) -> bool:
    try:
        return path.is_file() and path.stat().st_size >= min_bytes
    except OSError:
        return False


def _resolve_onnx_asset(
    model_path: str, env_var: str, cands: tuple[str, ...], min_b: int, asr_dir: str = ""
) -> pathlib.Path | None:
    def _in_dir(d: pathlib.Path) -> pathlib.Path | None:
        with contextlib.suppress(OSError):
            if d.is_dir():
                return next((p for n in cands if _valid_model_file(p := d / n, min_b)), None)
        return None

    if explicit := (model_path or "").strip() or os.environ.get(env_var, "").strip():
        p = pathlib.Path(explicit).expanduser()
        if _valid_model_file(p, min_b):
            return p
        roots = [p]
    else:
        roots = [pathlib.Path(asr_dir.strip()).expanduser()] if asr_dir.strip() else []
        roots.append(_default_model_cache_root())
    seen: set[pathlib.Path] = set()
    for root in roots:
        try:
            key = root.resolve()
        except OSError:
            key = root
        if key in seen:
            continue
        seen.add(key)
        if (hit := _in_dir(root)) is not None:
            return hit
        with contextlib.suppress(OSError):
            if root.is_dir():
                for entry in sorted(root.iterdir(), key=lambda p: p.name):
                    if (hit := _in_dir(entry)) is not None:
                        return hit
    return None


def resolve_silero_vad_model(
    model_path: str = "", *, local_asr_model_dir: str = ""
) -> pathlib.Path | None:
    return _resolve_onnx_asset(
        model_path,
        "MYSKY_VAD_MODEL_PATH",
        _SILERO_VAD_CANDIDATES,
        _MIN_VAD_MODEL_BYTES,
        local_asr_model_dir,
    )


def resolve_neural_vad_model(
    model_path: str = "", *, local_asr_model_dir: str = ""
) -> tuple[pathlib.Path, NeuralVadKind] | None:
    p = resolve_silero_vad_model(model_path, local_asr_model_dir=local_asr_model_dir)
    return (p, "silero") if p is not None else None


def resolve_gtcrn_denoiser_model(
    model_path: str = "", *, local_asr_model_dir: str = ""
) -> pathlib.Path | None:
    return _resolve_onnx_asset(
        model_path,
        "MYSKY_DENOISER_MODEL_PATH",
        _GTCRN_DENOISER_CANDIDATES,
        _MIN_DENOISER_MODEL_BYTES,
        local_asr_model_dir,
    )


def coerce_denoise_mode(raw: object, default: DenoiseMode) -> DenoiseMode:
    return _DENOISE_MODES.get(raw, default) if isinstance(raw, str) else default


def coerce_voice_sensitivity(raw: object, default: VoiceSensitivity) -> VoiceSensitivity:
    return _VOICE_SENSITIVITIES.get(raw, default) if isinstance(raw, str) else default


def probe_local_audio_capabilities(audio_cfg: AudioSettings | None = None) -> dict[str, Any]:
    """Inspect local ASR (`mlx-audio` / `sherpa-onnx`) availability and Silero / GTCRN / ASR files."""
    if audio_cfg is not None:
        raw_m: object = audio_cfg.local_asr_model
        asr_dir, vad_p, dn_p = (
            audio_cfg.local_asr_model_dir,
            audio_cfg.vad_model_path,
            audio_cfg.denoiser_model_path,
        )
    else:
        raw_m = os.environ.get("MYSKY_LOCAL_ASR_MODEL", "")
        asr_dir = os.environ.get("MYSKY_LOCAL_ASR_MODEL_DIR", "").strip()
        vad_p = os.environ.get("MYSKY_VAD_MODEL_PATH", "").strip()
        dn_p = os.environ.get("MYSKY_DENOISER_MODEL_PATH", "").strip()
    model = coerce_local_asr_model(raw_m, DEFAULT_LOCAL_ASR_MODEL)
    apple, mlx_ok = is_apple_silicon(), importlib.util.find_spec("mlx_audio") is not None
    sh_ok = importlib.util.find_spec("sherpa_onnx") is not None
    sil_p = resolve_silero_vad_model(vad_p, local_asr_model_dir=asr_dir)
    gt_p = resolve_gtcrn_denoiser_model(dn_p, local_asr_model_dir=asr_dir)
    active = _active_qwen3_model(model)
    asr_ready, asr_detail = probe_local_asr_status(asr_dir, model=active)
    eng = resolve_qwen3_asr_engine(active, model_dir=asr_dir)
    dep_ok = (eng == "mlx" and apple and mlx_ok) or (eng == "sherpa_onnx" and sh_ok)
    sil_ok = bool(sh_ok and sil_p is not None)
    return {
        "apple_silicon": apple,
        "mlx_audio_installed": mlx_ok,
        "sherpa_onnx_installed": sh_ok,
        "qwen3_torch_installed": False,
        "cuda_available": False,
        "local_asr_model": model,
        "local_asr_engine": eng,
        "local_asr_ready": bool(asr_ready and dep_ok),
        "local_asr_detail": asr_detail,
        "silero_vad_ready": sil_ok,
        "silero_vad_path": str(sil_p) if sil_p else "",
        "neural_vad_ready": sil_ok,
        "vad_backend": "silero" if sil_ok else "energy",
        "gtcrn_denoiser_ready": bool(sh_ok and gt_p is not None),
        "gtcrn_denoiser_path": str(gt_p) if gt_p else "",
    }


def public_local_audio_capabilities(audio_cfg: AudioSettings | None = None) -> dict[str, Any]:
    """Return HTTP-safe local audio readiness flags and user hints (never raw host paths)."""
    caps = probe_local_audio_capabilities(audio_cfg)
    mlx_ok, sh_ok = bool(caps["mlx_audio_installed"]), bool(caps["sherpa_onnx_installed"])
    active = _active_qwen3_model(
        coerce_local_asr_model(caps["local_asr_model"], DEFAULT_LOCAL_ASR_MODEL)
    )
    eng, ready, detail = (
        str(caps["local_asr_engine"]),
        bool(caps["local_asr_ready"]),
        str(caps["local_asr_detail"]),
    )
    if not sh_ok:
        vad_hint = "未安装 sherpa-onnx，当前使用能量频谱 VAD 回退"
        gtcrn_hint = "未安装 sherpa-onnx，深度降噪将自动回退到标准降噪"
    else:
        vad_hint = (
            "Silero 神经 VAD 已就绪"
            if caps["silero_vad_ready"]
            else "未检测到神经 VAD 权重（运行 mysky setup-voice 可一键下载，当前使用能量频谱回退）"
        )
        gtcrn_hint = (
            "GTCRN 深度神经降噪已就绪"
            if caps["gtcrn_denoiser_ready"]
            else "未检测到 gtcrn_simple.onnx（运行 mysky setup-voice 后生效，当前自动回退到标准降噪）"
        )
    lbl = _qwen3_meta(active)[0]
    cmd = (
        "mysky setup-voice"
        if active == DEFAULT_LOCAL_ASR_MODEL
        else f"mysky setup-voice --asr-model {active}"
    )
    err = detail if ("不兼容" in detail or "不完整" in detail) else ""
    if eng == "mlx":
        q = "MLX 4bit" if active == "qwen3_asr_17b" else "MLX 8bit"
        miss = err or f"未检测到 {lbl} 模型（运行 {cmd} 一键下载）"
        asr_hint = (
            _MISSING_MLX_AUDIO_MSG
            if not mlx_ok
            else (f"{lbl} ({q}) 离线识别已就绪" if ready else miss)
        )
    elif eng == "sherpa_onnx":
        miss = err or "未检测到 Qwen3-ASR-0.6B (ONNX) 模型（运行 mysky setup-voice 一键下载）"
        asr_hint = (
            _MISSING_SHERPA_ONNX_MSG
            if not sh_ok
            else ("Qwen3-ASR-0.6B (sherpa-onnx INT8) 离线识别已就绪" if ready else miss)
        )
    elif active == "qwen3_asr_17b":
        asr_hint = _unsupported_msg(active)
    else:
        asr_hint = "未安装 sherpa-onnx（运行 pip install 'mysky[local-asr]' 启用 Qwen3-ASR-0.6B）"
    out = {k: v for k, v in caps.items() if not k.endswith("_path") and k != "local_asr_detail"}
    out.update(silero_vad_hint=vad_hint, gtcrn_denoiser_hint=gtcrn_hint, local_asr_hint=asr_hint)
    return out


def _sanitize_f32(frame_f32: np.ndarray) -> _Float32Array:
    arr: _Float32Array = np.asarray(frame_f32, dtype=np.float32).reshape(-1)
    if arr.size == 0:
        return np.zeros(0, dtype=np.float32)
    return arr if np.all(np.isfinite(arr)) else np.nan_to_num(arr, nan=0.0, posinf=0.0, neginf=0.0)


def _cat_f32(a: _Float32Array, b: np.ndarray) -> _Float32Array:
    if a.size:
        return np.concatenate((a, b)).astype(np.float32, copy=False)
    return np.asarray(b, dtype=np.float32).copy()


def _call_f32(fn: Callable[..., Any], samples: np.ndarray, *args: Any) -> Any:
    c = np.ascontiguousarray(samples, dtype=np.float32)
    try:
        return fn(c, *args)
    except TypeError:
        return fn(c.tolist(), *args)


class _HopStreamDenoiser:
    """Shared exact-length hop-buffered streaming denoiser base with 1-hop startup priming."""

    def __init__(self, hop_size: int, *, prime: bool = True) -> None:
        self._lock = threading.Lock()
        self._reset_stream_locked(hop_size=hop_size, prime=prime)

    def _reset_stream_locked(self, *, hop_size: int | None = None, prime: bool = True) -> None:
        if hop_size is not None:
            self._hop = max(1, int(hop_size))
        self._in_buf: _Float32Array = np.zeros(0, dtype=np.float32)
        self._primed = self._hop if prime else 0
        self._out_buf: _Float32Array = np.zeros(self._primed, dtype=np.float32)

    def _process_hop_locked(self, hop_in: np.ndarray) -> np.ndarray:
        raise NotImplementedError

    def _drain_hops_locked(self, arr: _Float32Array) -> None:
        self._in_buf = _cat_f32(self._in_buf, arr)
        chunks: list[np.ndarray] = []
        while self._in_buf.size >= self._hop:
            hop_in, self._in_buf = self._in_buf[: self._hop], self._in_buf[self._hop :]
            if (y := self._process_hop_locked(hop_in)).size:
                chunks.append(y)
        if chunks:
            self._out_buf = _cat_f32(self._out_buf, np.concatenate(chunks))

    def _pop_locked(self, n: int) -> np.ndarray:
        out, self._out_buf = self._out_buf[:n].copy(), self._out_buf[n:]
        return out

    def enhance(self, frame_f32: np.ndarray) -> np.ndarray:
        arr = _sanitize_f32(frame_f32)
        if not (n := int(arr.size)):
            return arr
        with self._lock:
            self._drain_hops_locked(arr)
            if self._out_buf.size < n:
                pad_len = max(n - self._out_buf.size, max(0, self._hop - self._primed))
                self._primed += pad_len
                self._out_buf = _cat_f32(np.zeros(pad_len, dtype=np.float32), self._out_buf)
            return self._pop_locked(n)

    def flush_tail(self, tail_f32: np.ndarray) -> np.ndarray:
        arr = _sanitize_f32(tail_f32)
        if not (n := int(arr.size)):
            return arr
        with self._lock:
            self._drain_hops_locked(arr)
            if self._out_buf.size < n and self._in_buf.size > 0:
                pad = np.zeros(self._hop - self._in_buf.size, dtype=np.float32)
                tail_out = self._process_hop_locked(np.concatenate((self._in_buf, pad)))
                self._in_buf = np.zeros(0, dtype=np.float32)
                if tail_out.size:
                    self._out_buf = _cat_f32(self._out_buf, tail_out)
            if self._out_buf.size >= n:
                return self._pop_locked(n)
            out = np.zeros(n, dtype=np.float32)
            if self._out_buf.size:
                out[: self._out_buf.size] = self._out_buf
                self._out_buf = np.zeros(0, dtype=np.float32)
            return out


class SpectralDenoiser(_HopStreamDenoiser):
    """Zero-dependency pure-NumPy streaming STFT Wiener denoiser (256-sample sqrt-Hann, 128-hop)."""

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
        self.fft_size, self.hop_size = max(128, int(fft_size)), max(64, int(hop_size))
        if self.hop_size * 2 != self.fft_size:
            self.hop_size, self.fft_size = self.fft_size // 2, (self.fft_size // 2) * 2
        self.gain_floor = max(0.05, min(0.95, float(gain_floor)))
        self.alpha, self.dd_beta = max(0.1, float(alpha)), max(0.0, min(0.98, float(dd_beta)))
        idx = np.arange(self.fft_size, dtype=np.float32)
        hann = np.maximum(0.0, 0.5 * (1.0 - np.cos(2.0 * np.pi * idx / float(self.fft_size))))
        self._win = np.sqrt(hann).astype(np.float32)
        self._n_bins = self.fft_size // 2 + 1
        super().__init__(self.hop_size, prime=True)
        self.reset()

    def reset(self) -> None:
        with self._lock:
            self._reset_stream_locked(hop_size=self.hop_size, prime=True)
            self._prev_half: _Float32Array = np.zeros(self.hop_size, dtype=np.float32)
            self._ola_tail: _Float32Array = np.zeros(self.hop_size, dtype=np.float32)
            self._noise_psd: _Float32Array = np.zeros(self._n_bins, dtype=np.float32)
            self._prev_clean_power: _Float32Array = np.zeros(self._n_bins, dtype=np.float32)
            self._prev_gain: _Float32Array = np.ones(self._n_bins, dtype=np.float32)
            self._noise_frames = self._hops_seen = 0

    def _process_hop_locked(self, hop_in: np.ndarray) -> np.ndarray:
        self._hops_seen += 1
        block = np.concatenate((self._prev_half, hop_in))
        self._prev_half = hop_in.copy()
        rms = float(np.sqrt(np.mean(block * block)))
        if rms < 1e-7:
            out_hop = self._ola_tail.copy()
            self._ola_tail.fill(0.0)
            self._prev_clean_power.fill(0.0)
            return out_hop
        spec = np.fft.rfft(block * self._win)
        power = (spec.real * spec.real + spec.imag * spec.imag).astype(np.float32)
        tot_p = float(np.sum(power)) + 1e-12
        sfm = float(np.exp(np.mean(np.log(power + 1e-12)))) / (float(np.mean(power)) + 1e-12)
        broadband = sfm >= 0.16 and (float(np.max(power)) / tot_p) <= 0.18
        noise_tot = float(np.sum(self._noise_psd))
        if self._hops_seen >= 2 and broadband and rms <= 0.05:
            if self._noise_frames == 0:
                self._noise_psd, self._noise_frames = power.copy(), 1
            elif tot_p <= 2.2 * max(noise_tot, 1e-12) or rms <= 0.015:
                r = 0.35 if self._noise_frames < 8 else 0.08
                self._noise_psd = ((1.0 - r) * self._noise_psd + r * power).astype(np.float32)
                self._noise_frames += 1
        elif self._hops_seen >= 2 and self._noise_frames > 0 and tot_p < 0.8 * noise_tot:
            self._noise_psd = (0.96 * self._noise_psd + 0.04 * power).astype(np.float32)
        if self._noise_frames == 0 or float(np.sum(self._noise_psd)) <= 1e-12:
            gain: _Float32Array = np.ones(self._n_bins, dtype=np.float32)
            self._prev_clean_power = power.copy()
        else:
            nf = np.maximum(self._noise_psd, 1e-12)
            post = np.maximum(0.0, power / nf - 1.0)
            xi = self.dd_beta * (self._prev_clean_power / nf) + (1.0 - self.dd_beta) * post
            gt = np.clip(xi / (xi + self.alpha), self.gain_floor, 1.0).astype(np.float32)
            gain = (0.25 * self._prev_gain + 0.75 * gt).astype(np.float32)
            self._prev_clean_power = (gain * gain) * power
        self._prev_gain = gain
        enh = np.fft.irfft(spec * gain, n=self.fft_size).astype(np.float32) * self._win
        out_hop = (self._ola_tail + enh[: self.hop_size]).astype(np.float32)
        self._ola_tail = enh[self.hop_size :].copy()
        return _sanitize_f32(out_hop)


class SileroOnnxVad:
    """Streaming Silero neural VAD backed by `sherpa-onnx`."""

    is_neural: bool = True

    def __init__(
        self,
        model_path: str | pathlib.Path,
        *,
        sample_rate: int = 16000,
        threshold: float = 0.50,
        window_size: int = 512,
        num_threads: int = 1,
        vad_factory: Callable[..., Any] | None = None,
    ) -> None:
        self.model_path = pathlib.Path(model_path)
        self.sample_rate, self.num_threads = max(8000, int(sample_rate)), max(1, int(num_threads))
        self.threshold, self.window_size = float(threshold), max(128, int(window_size))
        self.vad_kind: NeuralVadKind = "silero"
        self._lock = threading.Lock()
        self._buf: _Float32Array = np.zeros(0, dtype=np.float32)
        self._last_prob = 0.0
        if vad_factory is not None:
            self._model = vad_factory(
                model=str(self.model_path),
                sample_rate=self.sample_rate,
                threshold=self.threshold,
                window_size=self.window_size,
                num_threads=self.num_threads,
                vad_kind="silero",
            )
        else:
            import sherpa_onnx

            scfg = sherpa_onnx.SileroVadModelConfig(
                model=str(self.model_path),
                threshold=self.threshold,
                min_silence_duration=0.0,
                min_speech_duration=0.0,
                window_size=self.window_size,
            )
            vcfg = sherpa_onnx.VadModelConfig(
                silero_vad=scfg,
                sample_rate=self.sample_rate,
                num_threads=self.num_threads,
                provider="cpu",
            )
            vc, dc = (
                getattr(sherpa_onnx, "VadModel", None),
                getattr(sherpa_onnx, "VoiceActivityDetector", None),
            )
            if vc and callable(getattr(vc, "create", None)):
                self._model = vc.create(vcfg)
            elif dc is not None:
                self._model = dc(vcfg, buffer_size_in_seconds=5.0)
            else:
                raise RuntimeError(
                    "Installed sherpa-onnx provides neither VadModel nor VoiceActivityDetector"
                )
        self._uses_is_speech = callable(getattr(self._model, "is_speech", None))
        has_det = callable(getattr(self._model, "accept_waveform", None)) and callable(
            getattr(self._model, "is_speech_detected", None)
        )
        if not self._uses_is_speech and not has_det:
            raise TypeError("Unsupported neural VAD backend object")

    def _eval_window_locked(self, win: np.ndarray) -> float:
        if self._uses_is_speech:
            res = _call_f32(self._model.is_speech, win)
            return (
                (1.0 if res else 0.0) if isinstance(res, bool) else max(0.0, min(1.0, float(res)))
            )
        _call_f32(self._model.accept_waveform, win)
        det = bool(self._model.is_speech_detected())
        empty, pop = getattr(self._model, "empty", None), getattr(self._model, "pop", None)
        if callable(empty) and callable(pop):
            while not empty():
                pop()
        return 1.0 if det else 0.0

    def probability(self, frame_f32: np.ndarray) -> float:
        arr = _sanitize_f32(frame_f32)
        if arr.size == 0:
            return 0.0
        with self._lock:
            self._buf = _cat_f32(self._buf, arr)
            if self._buf.size < self.window_size:
                return self._last_prob
            max_p = 0.0
            while self._buf.size >= self.window_size:
                win, self._buf = self._buf[: self.window_size], self._buf[self.window_size :]
                try:
                    p = self._eval_window_locked(win)
                except Exception:
                    p = 0.0
                self._last_prob, max_p = p, max(max_p, p)
            return max_p

    def reset(self) -> None:
        with self._lock:
            self._buf, self._last_prob = np.zeros(0, dtype=np.float32), 0.0
            if callable(fn := getattr(self._model, "reset", None)):
                fn()


class GtcrnOnnxDenoiser(_HopStreamDenoiser):
    """Neural GTCRN speech denoiser backed by `sherpa-onnx` Online/OfflineSpeechDenoiser."""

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
        self.sample_rate, self.num_threads = max(8000, int(sample_rate)), max(1, int(num_threads))
        self._hops_processed, self._frame_shift = 0, 256
        self._online_sd: Any | None = None
        self._offline_sd: Any | None = None
        self._fallback_spectral: SpectralDenoiser | None = None
        self.utterance_only_asr = False
        self.mode: Literal["online", "offline"] = "online"
        sd, online = self._build_sd(denoiser_factory)
        if online:
            raw = getattr(sd, "frame_shift_in_samples", 256)
            self._online_sd = sd
            self._frame_shift = (
                raw if (isinstance(raw, int) and not isinstance(raw, bool) and raw > 0) else 256
            )
        else:
            self._offline_sd = sd
            self._fallback_spectral = SpectralDenoiser(sample_rate=self.sample_rate)
            self.mode, self.utterance_only_asr = "offline", True
        super().__init__(self._frame_shift, prime=self._online_sd is not None)

    def _build_sd(self, denoiser_factory: Callable[..., Any] | None) -> tuple[Any, bool]:
        if denoiser_factory is not None:
            sd = denoiser_factory(
                model=str(self.model_path),
                sample_rate=self.sample_rate,
                num_threads=self.num_threads,
            )
            sh = getattr(sd, "frame_shift_in_samples", None)
            return sd, bool(isinstance(sh, int) and not isinstance(sh, bool) and sh > 0)
        import sherpa_onnx

        gt = sherpa_onnx.OfflineSpeechDenoiserGtcrnModelConfig(model=str(self.model_path))
        mcfg = sherpa_onnx.OfflineSpeechDenoiserModelConfig(
            gtcrn=gt, num_threads=self.num_threads, provider="cpu"
        )
        for is_on, cn, kln in (
            (True, "OnlineSpeechDenoiserConfig", "OnlineSpeechDenoiser"),
            (False, "OfflineSpeechDenoiserConfig", "OfflineSpeechDenoiser"),
        ):
            if (ct := getattr(sherpa_onnx, cn, None)) and (kt := getattr(sherpa_onnx, kln, None)):
                return kt(ct(model=mcfg)), is_on
        raise RuntimeError("Installed sherpa-onnx provides no SpeechDenoiser")

    @staticmethod
    def _run_sd(sd: Any, chunk: np.ndarray, sr: int) -> np.ndarray:
        runner = sd if callable(sd) else getattr(sd, "run", None)
        if not callable(runner):
            raise TypeError("Unsupported speech denoiser object")
        res = _call_f32(runner, chunk, sr)
        return np.asarray(getattr(res, "samples", res), dtype=np.float32).reshape(-1)

    def _process_hop_locked(self, hop_in: np.ndarray) -> np.ndarray:
        assert self._online_sd is not None
        try:
            y = _sanitize_f32(self._run_sd(self._online_sd, hop_in, self.sample_rate))
        except Exception:
            y = hop_in.copy()
        self._hops_processed += 1
        if y.size == 0 and self._hops_processed == 1:
            self._primed += self._frame_shift
            return np.zeros(self._frame_shift, dtype=np.float32)
        return y

    def enhance(self, frame_f32: np.ndarray) -> np.ndarray:
        return (
            self._fallback_spectral.enhance(frame_f32)
            if self._fallback_spectral
            else super().enhance(frame_f32)
        )

    def flush_tail(self, tail_f32: np.ndarray) -> np.ndarray:
        return (
            self._fallback_spectral.flush_tail(tail_f32)
            if self._fallback_spectral
            else super().flush_tail(tail_f32)
        )

    def enhance_utterance(self, pcm16: bytes, sample_rate: int = 16000) -> bytes:
        usable = len(pcm16) - (len(pcm16) % 2)
        if self._offline_sd is None or usable <= 0:
            return pcm16
        samples = np.frombuffer(pcm16[:usable], dtype="<i2").astype(np.float32) / 32768.0
        with self._lock:
            try:
                enh = self._run_sd(self._offline_sd, samples, max(8000, int(sample_rate)))
            except Exception:
                return pcm16
        if enh.size == 0:
            return pcm16
        return np.clip(_sanitize_f32(enh) * 32767.0, -32768, 32767).astype("<i2").tobytes()

    def reset(self) -> None:
        with self._lock:
            self._hops_processed = 0
            self._reset_stream_locked(hop_size=self._frame_shift, prime=self._online_sd is not None)
            if self._online_sd is not None:
                if callable(fn := getattr(self._online_sd, "reset", None)):
                    fn()
                elif callable(fl := getattr(self._online_sd, "flush", None)):
                    with contextlib.suppress(Exception):
                        fl()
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
    audio_cfg: AudioSettings, sensitivity: VoiceSensitivity, *, is_neural_vad: bool = False
) -> AudioSettings:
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
    is_def = is_neural_vad and audio_cfg.vad_threshold == AudioSettings.vad_threshold
    return replace(
        audio_cfg,
        vad_threshold=0.50 if is_def else audio_cfg.vad_threshold,
        voice_sensitivity="balanced",
    )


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
    """Build a calibrated `AudioGatePipeline` with Silero VAD / Energy fallback and denoising."""
    req_mode: DenoiseMode = audio_cfg.denoise_mode if denoise_mode is None else denoise_mode
    req_sens: VoiceSensitivity = audio_cfg.voice_sensitivity if sensitivity is None else sensitivity
    sh_ok = importlib.util.find_spec("sherpa_onnx") is not None
    vad: VadHook = EnergySpectralVad(sample_rate=audio_cfg.sample_rate)
    vad_kind: VadBackendKind = "energy"
    ncfg = apply_voice_sensitivity(audio_cfg, req_sens, is_neural_vad=True)
    sil_p = resolve_silero_vad_model(
        audio_cfg.vad_model_path, local_asr_model_dir=audio_cfg.local_asr_model_dir
    )
    if vad_factory is not None or (sh_ok and sil_p is not None):
        with contextlib.suppress(Exception):
            vad = SileroOnnxVad(
                sil_p or audio_cfg.vad_model_path or "silero_vad.onnx",
                sample_rate=ncfg.sample_rate,
                threshold=ncfg.vad_threshold,
                window_size=512 if ncfg.sample_rate >= 16000 else 256,
                vad_factory=vad_factory,
            )
            vad_kind = "silero"
    eff_cfg = replace(
        apply_voice_sensitivity(audio_cfg, req_sens, is_neural_vad=(vad_kind == "silero")),
        denoise_mode=req_mode,
    )
    denoiser: DenoiserHook | None = None
    denoise_asr, eff_mode, fb = False, req_mode, ""
    if req_mode == "balanced":
        denoiser, denoise_asr = SpectralDenoiser(sample_rate=eff_cfg.sample_rate), True
    elif req_mode == "neural":
        gt_p = resolve_gtcrn_denoiser_model(
            audio_cfg.denoiser_model_path, local_asr_model_dir=audio_cfg.local_asr_model_dir
        )
        if denoiser_factory is not None or (sh_ok and gt_p is not None):
            try:
                denoiser = GtcrnOnnxDenoiser(
                    gt_p or audio_cfg.denoiser_model_path or "gtcrn_simple.onnx",
                    sample_rate=eff_cfg.sample_rate,
                    denoiser_factory=denoiser_factory,
                )
                denoise_asr = True
            except Exception as exc:
                fb = f"gtcrn_load_failed:{type(exc).__name__}"
        else:
            fb = "sherpa_onnx_missing" if not sh_ok else "gtcrn_model_missing"
        if fb:
            denoiser = SpectralDenoiser(sample_rate=eff_cfg.sample_rate)
            denoise_asr, eff_mode = True, "balanced"
    gate = pipeline_cls(
        settings=eff_cfg,
        denoiser=denoiser,
        vad=vad,
        active=active,
        tts_active=tts_active,
        partial_interval_ms=partial_interval_ms,
        denoise_asr=denoise_asr,
        initial_utterance_id=initial_utterance_id,
        defer_utterance_enhance=defer_utterance_enhance,
    )
    return gate, AudioPipelineMeta(req_mode, eff_mode, vad_kind, req_sens, fb)


def extract_utterance_enhancer(gate: AudioGatePipeline) -> Callable[[bytes, int], bytes] | None:
    dn = gate.denoiser
    if not gate.denoise_asr or dn is None or not bool(getattr(dn, "utterance_only_asr", False)):
        return None
    fn = getattr(dn, "enhance_utterance", None)
    return fn if callable(fn) else None
