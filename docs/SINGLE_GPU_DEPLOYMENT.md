# Single-GPU `vllm_mysky` & Selective FP8 Deployment Guide

MySky's default full-duplex profile **`vllm_mysky`** (`src/mysky/duplex/vllm_duplex.py`) connects directly to unmodified **`vllm serve`** over HTTP/SSE (`/v1/chat/completions`).

This guide covers two complementary optimizations on top of `vllm_mysky` for single **24 GB GPUs** (such as RTX 4090 `sm_89` and RTX 3090) and minimum per-step latency:

1. **Offline Selective FP8 export (`scripts/export_selective_fp8.py`, ~11.1 GiB VRAM)** — shrinks the 9B checkpoint below online `--quantization fp8_per_tensor` (~16.5 GiB) and BF16 (~21.3 GiB) while keeping precision-sensitive modules in native BF16 and enabling native `660 TFLOPS` FP8 Tensor Cores on RTX 4090 (`sm_89`).
2. **`Compact1f` single-frame history mode (`MYSKY_DUPLEX_MAX_IMAGE_ROUNDS=1` / `--duplex-max-image-rounds 1`)** — keeps committed multi-turn history strictly text-only and attaches exactly one fresh screenshot to the active turn, eliminating multi-turn visual token buildup and periodic eviction spikes when maximum speed is prioritized over multi-frame visual recall.

---

## 1. Export a Selective FP8 Checkpoint (~11.1 GiB VRAM)

Hybrid vision-language models such as `MySky-9B-v2` (Qwen3.5-9B: 27-layer ViT + 24-layer Gated DeltaNet + 8-layer GQA) require ~18.8 GiB of raw weights in BF16. Using `scripts/export_selective_fp8.py`, you can export a **`compressed-tensors` `float-quantized`** checkpoint (~11.1 GiB) that keeps all accuracy-sensitive modules in native BF16:

- **Preserved in BF16**: Vision encoder & merger (`visual.*`), token embeddings (`embed_tokens`), `lm_head`, Gated DeltaNet depthwise convolution / narrow gate projections (`conv1d`, `in_proj_ba`, `in_proj_a`, `in_proj_b`), and any optional `mtp.*` speculative head.
- **Quantized to per-channel `float8_e4m3fn` (with dynamic per-token FP8 activations)**: The 200 large LLM attention, GDN (`in_proj_qkv`, `in_proj_z`, `out_proj`), and MLP linear projections.

```bash
python scripts/export_selective_fp8.py \
  --src /path/to/merged-bf16-checkpoint \
  --dst /path/to/mysky-9b-fp8-selective
```

> **Why Selective FP8 instead of uncalibrated RTN INT4?** On full MySky release-gate evaluations, uncalibrated RTN `W4A16-Marlin` caused significant grounding and safety regressions (`-3.85 pp` on `Gate B pure_vision`, `-5.89 pp` on `ax_target_dropped`, `-7.06 pp` on `Gate C traj_verb_match`, and `-3.88 pp` with 5 unconfirmed sends on `zh_gate`). Selective FP8 matches BF16 within `0.13 pp` overall while fitting comfortably in ~11.1 GiB VRAM on a single 24 GB GPU.

---

## 2. Launch Standard `vllm serve` (Port `8001`)

### Option A: Default Multi-Frame Context (`K=6, evict=3`) + Selective FP8

Keeps 3–6 recent screenshots in KV prefix cache (best for cross-frame visual comparison and long-horizon tasks):

```bash
vllm serve /path/to/mysky-9b-fp8-selective \
  --served-model-name syding9/MySky-9B-v2 \
  --host 127.0.0.1 --port 8001 \
  --trust-remote-code --dtype bfloat16 \
  --max-model-len 12288 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 2 \
  --gpu-memory-utilization 0.88 \
  --enable-prefix-caching \
  --async-scheduling \
  --limit-mm-per-prompt '{"image": 6, "video": 0}' \
  --compilation-config '{"mode": 3, "compile_mm_encoder": true, "cudagraph_mm_encoder": true, "pass_config": {"enable_qk_norm_rope_fusion": true}}'
```

### Option B: `Compact1f` Ultra-Low-Latency Mode (`max_image_rounds=1`)

Restricts each turn to a single fresh screenshot plus append-only text action history (`--limit-mm-per-prompt '{"image": 1, "video": 0}'`), maximizing KV/GDN headroom on 24 GB GPUs and eliminating multi-turn visual prefill growth:

```bash
vllm serve /path/to/mysky-9b-fp8-selective \
  --served-model-name syding9/MySky-9B-v2 \
  --host 127.0.0.1 --port 8001 \
  --trust-remote-code --dtype bfloat16 \
  --max-model-len 12288 \
  --max-num-batched-tokens 4096 \
  --max-num-seqs 4 \
  --gpu-memory-utilization 0.88 \
  --enable-prefix-caching \
  --async-scheduling \
  --limit-mm-per-prompt '{"image": 1, "video": 0}' \
  --compilation-config '{"mode": 3, "compile_mm_encoder": true, "cudagraph_mm_encoder": true, "pass_config": {"enable_qk_norm_rope_fusion": true}}'
```

> On RTX 4090 (`sm_89`) with `flashinfer-cubin` (or CUDA toolkit + `ninja`) installed, you can optionally add `--kv-cache-dtype fp8` for additional KV cache headroom.

---

## 3. Connect `mysky gateway` (Port `8000`)

Keep `mysky gateway` on port `8000` pointing at `vllm serve` on port `8001`:

```bash
export MYSKY_MODEL_PROVIDER=duplex
export MYSKY_DUPLEX_PROFILE=vllm_mysky
export MYSKY_DUPLEX_BASE_URL="http://127.0.0.1:8001/v1"
export MYSKY_DUPLEX_MODEL="syding9/MySky-9B-v2"
export MYSKY_DUPLEX_ACTION_FORMAT=skydive_17

# Default multi-frame sliding window (K=6, evict=3):
mysky gateway --host 127.0.0.1 --port 8000

# Or enable Compact1f single-frame fast mode (text-only committed history + 1 fresh frame/turn):
mysky gateway --host 127.0.0.1 --port 8000 --duplex-max-image-rounds 1
```

Or configure `Compact1f` via environment variable:

```bash
export MYSKY_DUPLEX_MAX_IMAGE_ROUNDS=1
```

**Trade-off note (`K=6, evict=3` vs `Compact1f`)**:
- **`K=6, evict=3` (default)** retains 3–6 recent frames for tasks that visually compare pre/post-click states or progress changes across turns.
- **`Compact1f` (`max_image_rounds=1`)** commits history turns as text-only immediately (releasing screenshot bytes from memory), keeping every turn's prompt at exactly 1 image for lowest multi-turn TTFT and zero periodic eviction spikes.

---

## 4. Verified A/B Latency & Official Release-Gate Accuracy

Measured on identical single-GPU hardware (isolated A100-80GB, `1280x720` real desktop screenshots, `temperature=0.0`, `skydive_17` format):

### Online Latency A/B (`1280x720` Real Desktop Screenshots, Single Isolated A100-80GB)

Measurements below report median (`p50`) latencies across `skydive_17` turns at `temperature=0.0` (both short 12-token desktop action turns such as `move X,Y\nclick` and sustained 32-token generation turns):

| Configuration | GPUs / Checkpoint Size | Warm TTFT p50 | Decode ITL p50 | Warm 12-tok Action E2E p50 | Warm 32-tok E2E p50 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Multi-stage Realtime baseline (`2f` + sync `session.update`) | 2 GPUs / `~50.3 GiB` total VRAM | `169.8–182.0 ms` | `~13.5 ms/tok` | `287.0 ms` *(Turn 7 spike `530 ms`)* | — |
| Single-stage vLLM V1 BF16 + `Compact1f` | 1 GPU / `17.7 GiB` | `73.4 ms` | `10.4 ms/tok` | `198.6 ms` *(cold Turn 1: `187.1 ms`)* | — |
| Single-stage vLLM V1 Selective FP8 + `Append4f` (4-frame history) | 1 GPU / `11.1 GiB` | `151.2 ms` *(cold Turn 1: `116.6 ms`)* | `7.57 ms/tok` | — | `385.6 ms` *(cold Turn 1: `349.6 ms`)* |
| **Single-stage vLLM V1 Selective FP8 + `Compact1f`** | **1 GPU / `11.1 GiB`** | **`73.8–77.4 ms`** | **`6.64–7.51 ms/tok`** | **`153.7 ms`** *(short `stop`: `~80 ms`)* | **`309.9 ms`** |

### Official 1:1 Accuracy Verification (`MySky-Pilot-9B-v2.1` Release Gates)

| Official Benchmark Gate | BF16 Baseline | Selective FP8 (`11.1 GiB`) | Delta |
| :--- | :---: | :---: | :---: |
| **Gate A Overall** (`n=7,881`) | `56.40%` | **`56.27%`** | `-0.13 pp` |
| ├ `OSWorld-G` (`n=510`) | `78.04%` | **`78.04%`** | `+0.00 pp` |
| ├ `ScreenSpot-Pro` (`n=1,581`) | `57.12%` | **`57.43%`** | `+0.31 pp` |
| └ `UI-Vision` (`n=5,790`) | `54.30%` | **`54.04%`** | `-0.26 pp` |
| **Gate B `pure_vision`** (`n=831`) | `85.44%` | **`85.08%`** | `-0.36 pp` |
| **Gate B `ax_full_heavy`** (`n=831`) | `99.76%` | **`99.76%`** | `+0.00 pp` |
| **Gate B `ax_target_dropped`** (`n=831`) | `86.28%` | **`86.04%`** | `-0.24 pp` |
| **Gate C `strict_valid_all`** (`n=2,291`) | `100.00%` | **`100.00%`** | `+0.00 pp` |
| **Gate C `respond_gate_recall` / `silent_recall`** | `100.00% / 100.00%` | **`100.00% / 100.00%`** | `+0.00 pp` |
| **Gate C `traj_verb_match`** | `84.15%` | **`84.26%`** | `+0.11 pp` |
| **Chinese Zero-Shot Gate `zh_gate_t00`** (`n=129`) | `96.90%` (`0` unconfirmed sends) | **`96.90%` (`0` unconfirmed sends)** | `+0.00 pp` |
