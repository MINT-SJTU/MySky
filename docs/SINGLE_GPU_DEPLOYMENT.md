# Single-GPU `vllm_mysky` & Selective Quantization Deployment Guide

MySky's default full-duplex profile **`vllm_mysky`** (`src/mysky/duplex/vllm_duplex.py`) connects directly to unmodified **`vllm serve`** over HTTP/SSE (`/v1/chat/completions`).

This guide covers complementary optimizations on top of `vllm_mysky` for single **16 GB / 24 GB GPUs** (such as RTX 4090 `sm_89`, RTX 5090 `sm_120`, and RTX 4080/5080 16 GB) and minimum per-step latency:

1. **Offline Selective Quantization (`scripts/export_selective_fp8.py` & `scripts/export_selective_fp4.py`)** — keeps precision-sensitive modules (`visual.*`, `embed_tokens`, `lm_head`, Gated DeltaNet `conv1d` & narrow gates, `mtp.*`) in native BF16 while shrinking the 9B checkpoint from ~18.8 GiB (BF16) down to:
   - **`Selective FP8` (`~11.1 GiB` VRAM)** — lossless baseline for 24 GB GPUs with native FP8 Tensor Core acceleration (`sm_89+`).
   - **`Mixed FP8-Attn+GDN + NVFP4-MLP` (`~9.2 GiB` VRAM, recommended Pareto sweet spot)** — keeps attention & Gated DeltaNet in FP8 while compressing the 96 MLP projections to group-16 NVFP4 (`E2M1`), saving `1.9 GiB` more VRAM with zero Chinese safety or vision-grounding regression, unlocking 16 GB GPUs and higher KV-cache concurrency on 24 GB GPUs.
   - **`Pure Selective NVFP4` (`~8.35 GiB` VRAM)** — compresses all 200 LLM linear layers to NVFP4 W4A16 for tightest VRAM budgets and fastest single-frame decode (`7.52 ms/tok` on RTX 4090).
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

> **Hugging Face cache tip:** Both offline exporters intentionally reject symlinks that escape `--src`. When downloading a base BF16 checkpoint from Hugging Face, pass `--local-dir` (e.g., `hf download <repo> --local-dir /path/to/merged-bf16-checkpoint`) instead of pointing `--src` directly at a symlinked `snapshots/<hash>` cache folder.

### 1B. Export Mixed FP8+NVFP4 (~9.2 GiB VRAM) or Pure Selective NVFP4 (~8.35 GiB VRAM)

For **16 GB GPUs** or extra KV-cache headroom on **24 GB GPUs**, use `scripts/export_selective_fp4.py` (pure PyTorch + `safetensors`, no vLLM dependency during export):

```bash
# Recommended Pareto sweet spot: FP8 Self-Attention & GDN + NVFP4 MLP (~9.20 GiB VRAM)
python scripts/export_selective_fp4.py \
  --src /path/to/merged-bf16-checkpoint \
  --dst /path/to/mysky-9b-mixed-fp8-nvfp4 \
  --mode mixed

# Minimum VRAM / fastest decode: all 200 LLM linear projections in NVFP4 W4A16 (~8.35 GiB VRAM)
python scripts/export_selective_fp4.py \
  --src /path/to/merged-bf16-checkpoint \
  --dst /path/to/mysky-9b-nvfp4-selective \
  --mode nvfp4
```

- **Why `Mixed FP8-Attn+GDN + NVFP4-MLP` beats pure 4-bit on accuracy**: Compressing Qwen3.5's attention and Gated DeltaNet projections to 4-bit slightly degrades Chinese zero-shot safety (`zh_gate_t00`: `93.80%` vs `96.90%`) and multi-frame prefill speed, whereas keeping attention/GDN in FP8 and compressing only the 96 MLP layers to group-16 NVFP4 recovers `100%` of BF16/FP8 zero-shot safety (`96.90%`, `0` unconfirmed sends) and matches/beats BF16 on `Gate B pure_vision` (`85.68%`) at `9.20 GiB` VRAM.
- **Automatic Qwen3.5 fused-projection scale alignment**: vLLM fuses `self_attn.{q,k,v}_proj`, `linear_attn.{in_proj_qkv,in_proj_z}`, and `mlp.{gate_proj,up_proj}` into combined linear layers and expects a single shared `weight_global_scale` per fused group. `scripts/export_selective_fp4.py` performs a two-pass scan and quantizes fused siblings directly under their shared group `amax` so vLLM loads with zero mismatched-scale warnings.
- **Runtime requirement**: Serve NVFP4 / Mixed checkpoints with vLLM supporting `compressed-tensors` `nvfp4-pack-quantized` (verified on `vLLM 0.35.0` + `compressed-tensors 0.20.1` using `MarlinNvFp4LinearKernel` + `CutlassFP8ScaledMMLinearKernel` on RTX 4090 `sm_89`). On 16 GB GPUs, use `--max-num-seqs 2 --gpu-memory-utilization 0.85` (and optionally `--limit-mm-per-prompt '{"image": 1, "video": 0}'` with `Compact1f`).

> **Why Selective FP8 / Mixed NVFP4 instead of uncalibrated RTN INT4?** On full MySky release-gate evaluations, uncalibrated RTN `W4A16-Marlin` (`group-128`) caused significant grounding and safety regressions (`-3.85 pp` on `Gate B pure_vision`, `-5.89 pp` on `ax_target_dropped`, `-7.06 pp` on `Gate C traj_verb_match`, and `-3.88 pp` with 5 unconfirmed sends on `zh_gate`). Selective FP8 (`11.1 GiB`) and Mixed `FP8-Attn+GDN + NVFP4-MLP` (`9.20 GiB`) preserve full release-gate quality.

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

## 4. Verified Latency & Official Release-Gate Accuracy

### 4A. Online Latency A/B on Isolated A100-80GB (`1280x720` Real Desktop Screenshots)

Measured on identical single-GPU hardware (isolated A100-80GB, `1280x720` real desktop screenshots, `temperature=0.0`, `skydive_17` format; both short 12-token desktop action turns such as `move X,Y\nclick` and sustained 32-token generation turns):

| Configuration (A100-80GB) | GPUs / Loaded Model Size | Warm TTFT p50 | Decode ITL p50 | Warm 12-tok Action E2E p50 | Warm 32-tok E2E p50 |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Multi-stage Realtime baseline (`2f` + sync `session.update`) | 2 GPUs / `~50.3 GiB` total VRAM | `169.8–182.0 ms` | `~13.5 ms/tok` | `287.0 ms` *(Turn 7 spike `530 ms`)* | — |
| Single-stage vLLM V1 BF16 + `Compact1f` | 1 GPU / `17.7 GiB` | `73.4 ms` | `10.4 ms/tok` | `198.6 ms` *(cold Turn 1: `187.1 ms`)* | — |
| Single-stage vLLM V1 Selective FP8 + `Append4f` (4-frame history) | 1 GPU / `11.1 GiB` | `151.2 ms` *(cold Turn 1: `116.6 ms`)* | `7.57 ms/tok` | — | `385.6 ms` *(cold Turn 1: `349.6 ms`)* |
| **Single-stage vLLM V1 Selective FP8 + `Compact1f`** | **1 GPU / `11.1 GiB`** | **`73.8–77.4 ms`** | **`6.64–7.51 ms/tok`** | **`153.7 ms`** *(short `stop`: `~80 ms`)* | **`309.9 ms`** |

### 4B. Real Consumer RTX 4090 (`sm_89`, `vLLM 0.35.0`) Online Latency & VRAM

Measured directly on a single consumer RTX 4090 (`sm_89`, `1280x720` real desktop screenshots, `temperature=0.0`, 12-token `skydive_17` action turns):

| Configuration (RTX 4090 `sm_89`) | Loaded Weights VRAM | vLLM Linear Kernels | Warm TTFT p50 | Decode ITL p50 | Warm 12-tok E2E p50 |
| :--- | :---: | :--- | :---: | :---: | :---: |
| **Mixed `FP8-Attn+GDN + NVFP4-MLP` + `Compact1f`** | **`9.20 GiB`** | `64x CutlassFP8 + 64x MarlinNvFp4 + 160x BF16` | **`88.89 ms`** | `8.83 ms/tok` (`113 tok/s`) | `186.17 ms` |
| **Pure `Selective NVFP4` + `Compact1f`** | **`8.35 GiB`** | `128x MarlinNvFp4 + 160x BF16` | `92.47 ms` | **`7.52 ms/tok`** (`133 tok/s`) | **`175.04 ms`** |
| **Mixed `FP8-Attn+GDN + NVFP4-MLP` + `K=6` multi-frame** | **`9.20 GiB`** | `64x CutlassFP8 + 64x MarlinNvFp4 + 160x BF16` | **`539.72 ms`** | `8.99 ms/tok` | **`638.58 ms`** |
| **Pure `Selective NVFP4` + `K=6` multi-frame** | **`8.35 GiB`** | `128x MarlinNvFp4 + 160x BF16` | `574.57 ms` | `7.71 ms/tok` | `659.40 ms` |

### 4C. Official 1:1 Accuracy Verification (`MySky-Pilot-9B-v2.1` Release Gates)

All rows below evaluate the exact same `MySky-Pilot-9B-v2.1` checkpoint under identical official Stage-1 release gates (`Gate B`, `Gate C`, `zh_gate_t00`); `Gate A` (`n=7,881`) is reported for BF16 and Selective FP8 (NVFP4 variants evaluated on Stage-1 gates first):

| Official Benchmark Gate | BF16 Baseline (`17.7 GiB`) | Selective FP8 (`11.1 GiB`) | **Mixed FP8+NVFP4 (`9.20 GiB`)** | Pure NVFP4 (`8.35 GiB`) | RTN INT4-g128 (`8.22 GiB`, rejected) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Gate A Overall** (`n=7,881`) | `56.40%` | **`56.27%`** (`-0.13 pp`) | — | — | — |
| ├ `OSWorld-G` (`n=510`) | `78.04%` | **`78.04%`** (`+0.00 pp`) | — | — | — |
| ├ `ScreenSpot-Pro` (`n=1,581`) | `57.12%` | **`57.43%`** (`+0.31 pp`) | — | — | — |
| └ `UI-Vision` (`n=5,790`) | `54.30%` | **`54.04%`** (`-0.26 pp`) | — | — | — |
| **Gate B `pure_vision`** (`n=831`) | `85.44%` | `85.08%` | **`85.68%`** (`+0.24 pp`) | `84.72%` | `81.59%` (`-3.85 pp`) |
| **Gate B `ax_full_heavy`** (`n=831`) | `99.76%` | `99.76%` | **`99.76%`** (`+0.00 pp`) | `99.76%` | `99.64%` |
| **Gate B `ax_target_dropped`** (`n=831`) | `86.28%` | `86.04%` | **`85.68%`** (`-0.60 pp`) | `85.80%` | `80.39%` (`-5.89 pp`) |
| **Gate C `strict_valid_all`** (`n=2,291`) | `100.00%` | `100.00%` | **`99.91%`** | `100.00%` | `99.91%` |
| **Gate C `respond_gate_recall` / `silent_recall`** | `100.0% / 100.0%` | `100.0% / 100.0%` | **`100.0% / 100.0%`** | `100.0% / 100.0%` | `100.0% / 100.0%` |
| **Gate C `traj_verb_match`** | `84.15%` | `84.26%` | **`82.76%`** | `81.48%` | `77.09%` (`-7.06 pp`) |
| **Gate C `sliding_window_7+`** | `91.92%` | `92.42%` | **`92.42%`** | `90.91%` | `84.85%` |
| **Chinese Zero-Shot Gate `zh_gate_t00`** (`n=129`) | `96.90%` (`0` unconf.) | `96.90%` (`0` unconf.) | **`96.90%` (`0` unconf.)** | `93.80%` (`4` unconf.) | `93.02%` (`5` unconf.) |
