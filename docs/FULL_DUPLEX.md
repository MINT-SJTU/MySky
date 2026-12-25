# Full-Duplex Streaming Adapters

`MySky` defaults on `main` (`MYSKY_MODEL_PROVIDER=duplex`) to **`vllm_mysky`** (`src/mysky/duplex/vllm_duplex.py`), running native full-duplex vision-action planning directly on standard **`vllm serve`** (`/v1/chat/completions` HTTP SSE, `MYSKY_DUPLEX_ACTION_FORMAT=skydive_17`). Optional Realtime WebSocket profiles (`aura_silent` and `minicpm_tdm` in `src/mysky/duplex/realtime_adapter.py`) and non-duplex providers (`openai_compat`, `mock`) are also supported.

> **Deployment boundary**: `mysky gateway` connects to an external `vllm serve` endpoint configured via `MYSKY_DUPLEX_BASE_URL` (or an optional Realtime WebSocket server via `MYSKY_DUPLEX_WS_URL`). Stateless `POST /v1/plan` requests, `streaming_partial` calls, and `MYSKY_DUPLEX_PERSISTENT_SESSION=false` run ephemerally without mutating session history.

## Supported Full-Duplex Profiles

| Profile | Transport & Streaming Pattern | Cognitive Gate & Preemption |
| :--- | :--- | :--- |
| `vllm_mysky` (default) | Standard `vllm serve` OpenAI HTTP/SSE (`POST /v1/chat/completions`, `stream=true`, `image_url`, `chat_template_kwargs={"enable_thinking": false}`, `stop_token_ids=[248070, 248046]`) with append-only prefix caching and batch image/AX eviction (`K=6`, `evict=3`) | Active/steered turns set `logit_bias={"248070": -100}`; passive/partial frames omit `logit_bias` and stop in 1 token on `<|silent|>` (`248070`, uncommitted so prefix cache stays hot). Instant barge-in aborts the HTTP stream (`aclose()`). |
| `aura_silent` (optional WS) | Asynchronous Realtime WebSocket with persistent KV cache, `modalities=["text"]`, `disable_tts=True`, and incremental Turn 2+ updates | Native `response.listen` / `<|silent|>` gating or explicit `aura_force_respond`; in-flight `response.cancel` |
| `minicpm_tdm` (optional WS) | Time-division multiplexed (TDM) frame slices over a persistent WebSocket | Native `<|listen|>` / `<|silent|>` mapped to `ActionKind.NOOP` |

## Native `vLLM` Full-Duplex Design (`vllm_mysky`)

- **Standard OpenAI Chat Completions wire protocol**: Uses standard `image_url` (`data:image/jpeg;base64,...`) with `skip_special_tokens=false`, `include_stop_str_in_output=true`, `chat_template_kwargs={"enable_thinking": false}`, and `stop_token_ids=[silent_token_id, im_end_token_id]`.
- **Single-GPU deployment** (see [Single-GPU & Selective FP8 Deployment Guide](SINGLE_GPU_DEPLOYMENT.md) for 24 GB RTX 4090/3090 tuning and full A/B benchmarks):
  - **Offline Selective FP8 (~11.1 GiB VRAM)**: Export once with `scripts/export_selective_fp8.py` (keeps 27-layer ViT, embeddings, `lm_head`, and GDN `conv1d`/`in_proj_ba` in BF16; per-channel FP8 on large LLM linear layers; `-0.13 pp` overall across 7,881 Gate A samples) and serve with standard `vllm serve`
  - **Online FP8 Marlin W8A16 (~16.5 GiB VRAM)**: `--dtype bfloat16 --quantization fp8_per_tensor --enable-prefix-caching --max-model-len 12288 --max-num-seqs 2 --max-num-batched-tokens 4096 --limit-mm-per-prompt '{"image": 6, "video": 0}'`
  - **Standard BF16 (~21.3 GiB VRAM)**: `--dtype bfloat16 --enable-prefix-caching --max-model-len 12288 --max-num-seqs 2 --max-num-batched-tokens 4096 --limit-mm-per-prompt '{"image": 6, "video": 0}'` (add `--enforce-eager` on tighter 24 GB GPUs)
- **Batch KV prefix-cache eviction & `Compact1f` mode**: Keeps committed `messages` strictly append-only while image-bearing turns + 1 <= `MYSKY_DUPLEX_MAX_IMAGE_ROUNDS` (default `6`). On overflow, batch-evicts the oldest `MYSKY_DUPLEX_EVICT_IMAGE_ROUNDS` (default `3`) image turns (dropping their base64 image and historical AX tree block while keeping compact text + assistant `<|respond|>...` action), dramatically improving prefix-cache hit rates after overflow. Setting `MYSKY_DUPLEX_MAX_IMAGE_ROUNDS=1` (or `--duplex-max-image-rounds 1`) enables **`Compact1f`** mode: every committed history turn is stored text-only immediately so each request sends exactly 1 fresh screenshot with zero eviction spikes.
- **Immutable passive prefix**: `<|silent|>` turns (e.g., idle passive frames) are **never committed** into session history, keeping the KV prefix warm across monitoring frames and preventing idle frames from evicting action screenshots.
- **Fail-closed streaming & instant barge-in**: Rejects non-200 responses, truncated EOF streams, malformed JSON, non-string deltas, oversized payloads, and partial-output silent stops. `cancel_inflight()` immediately closes the active SSE HTTP stream (`aclose()`), freeing the vLLM engine slot without mutating committed session history.

## Action Formats (`skydive_17` Default vs `json`)

- **`skydive_17` (default)**: Compact line-oriented desktop DSL (`move X,Y`, `click [left|right]`, `drag`, `scroll DY[,DX]`, `press`, `hold`, `release`, `text`, `hotkey`, `sleep`, `wait`, `confirm`, `confirm cancel`, `inspect`, `stop`, `hangup`, `<|silent|>`) parsed strictly in `src/mysky/skydive_dsl.py`.
- **`json`**: Canonical `mysky.v1` JSON desktop action objects (`MYSKY_DUPLEX_ACTION_FORMAT=json`).

## Quick Verification (Zero External Infrastructure)

```bash
# Self-contained offline duplex benchmarks
mysky duplex-bench --profile vllm_mysky --action-format skydive_17
mysky duplex-bench --profile vllm_mysky --action-format json
mysky duplex-bench --profile aura_silent --action-format skydive_17
mysky duplex-bench --profile minicpm_tdm --action-format skydive_17

# Serve MySky-9B-v2 with standard vLLM (single GPU; online FP8 ~16.5 GiB VRAM)
vllm serve syding9/MySky-9B-v2 \
  --dtype bfloat16 \
  --quantization fp8_per_tensor \
  --enable-prefix-caching \
  --max-model-len 12288 \
  --max-num-seqs 2 \
  --max-num-batched-tokens 4096 \
  --limit-mm-per-prompt '{"image": 6, "video": 0}' \
  --trust-remote-code \
  --served-model-name syding9/MySky-9B-v2 \
  --port 8001

# Launch gateway (port 8000) targeting vLLM (port 8001)
export MYSKY_MODEL_PROVIDER=duplex
export MYSKY_DUPLEX_PROFILE=vllm_mysky
export MYSKY_DUPLEX_BASE_URL="http://127.0.0.1:8001/v1"
export MYSKY_DUPLEX_MODEL="syding9/MySky-9B-v2"
export MYSKY_DUPLEX_ACTION_FORMAT=skydive_17
mysky gateway --host 127.0.0.1 --port 8000
```
