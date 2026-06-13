# rullur engine + grid state — end of 2026-06-13 push

## Summary

Single-session sprint. Started with rullur unable to serve a single
request on any vast.ai GPU, finished with two real cross-engine
comparison cells in B2 + the streaming and tied-embedding code-paths
unblocked.

## Cell ledger

| Cell                                              | rullur | vllm   | sglang | max   | notes                                       |
|---------------------------------------------------|--------|--------|--------|-------|---------------------------------------------|
| `tinyllama-1.1b:rullur:4090` (`20260613-100100`)  | ok     | ok     | —      | —     | streaming dispatch verified, TTFT 1036→55ms |
| `tinyllama-1.1b:vllm:4090`   (`20260612-154800`)  | —      | ok     | —      | —     | baseline                                    |
| `phi-3-mini:vllm:4090`       (`20260612-160100`)  | n/a    | ok     | —      | —     | rullur fails: arch=phi not supported        |
| `smollm2-1.7b:rullur:4090`   (`20260613-104100`)  | fail   | ok     | —      | —     | rullur fails: KV cache OOM (size issue)     |
| `tinyllama-1.1b:sglang:4090` (`20260613-101900`)  | —      | ok     | fail   | —     | sglang sm89 wheel missing                   |

5 cells of real data on 4090 hardware. ~$6 of $25 budget spent.

## Headline numbers (TinyLlama-1.1B-Chat-v1.0 / RTX 4090)

| Engine | TTFT p50 (sync) | TTFT p50 (sharegpt) | Throughput p50 (sync) |
|--------|----------------:|--------------------:|----------------------:|
| rullur | 55 ms           | 36 ms               | 124 t/s               |
| vllm   | 12 ms           | 14 ms               | 275 t/s               |

Headline ratio: rullur is **~4–5× slower TTFT** and **~2.2× lower
throughput** than vllm on the same prompt on the same GPU. Was
**85× slower TTFT** before this session — `af473c2` (streaming
dispatch) closed most of it.

## What this session unblocked

### 1. Cell driver hardening (15+ commits)

* Multi-arch nvcc fatbin (sm_80/86/89/90)
* `cuda_max_good >= 12.4` + `gpu_frac >= 0.5` + `disk_bw >= 500` host filter
* B2-mtime-based selectors for binaries and src tarballs (git-SHA isn't time-ordered)
* Per-engine artifact pulls (no more pulling 7 GB of unused venvs)
* `/root/venvs/<engine>/` extract layout matching vast_test_payload's expectations
* SKIP_ENGINES derived from `--engines` flag
* Space-normalized bash word-splitting for the venv-pull loop
* libnuma1 in onstart apt-get
* `phase5` (upload to B2) auto-chained after rust/venvs/models/corpus single-phase
  builds (was building tarballs and throwing them away)

### 2. Engine-side fixes

* **Streaming dispatch** (`af473c2`): `/v1/chat/completions` and
  `/v1/completions` now branch on `request.stream` and forward to
  the existing SSE handlers. Before this, rullur returned one JSON
  body when stream=true, bench_runner saw no `data: ` lines, and
  output_tokens stayed 0 → all latency p50s collapsed to total-time.
* **Tied embeddings** (`6087bae`): `CustomModelParams` carries
  `tie_word_embeddings`, defaulted false. Forwarded into
  `ModelMetadata` so the existing weight-name dispatchers
  (`LlamaWeightNames::new(layers, tied)`) actually see the flag.
  Without this, every small llama-family model (SmolLM2, Phi-3,
  most ≤2B models) died with `Missing 1 required weights: ["lm_head.weight"]`.
* **Process-aware `wait_for_server`** (`1400000`): pass the server
  pid to the wait loop and return early when the process exits.
  rullur arch-rejection on phi/gemma used to burn 300 s of cell
  budget polling /health on a dead server.
* **`--served-model-name`** (`1400000`): vllm/sglang/max all need
  this to register the model under the HF id rather than the
  filesystem path the cell passes as `--model`. Without it the
  bench_runner sees 404 on every request.

### 3. Bench / corpus

* `bench_runner.py` non-SSE fallback (`6f9c5f9`) — sniff
  Content-Type and parse single-JSON when the engine ignores
  stream=true. Now mostly unreachable on rullur (streaming dispatch
  fixed) but stays as insurance.
* JSON-array corpus loader (`680a2ee`) — `synthetic-prompts.jsonl`
  is actually a JSON array; per-line `json.loads` died on line 2.
* `BENCH_PY=./venvs/bench/bin/python` (`9bce220`) — bench client
  needed `aiohttp`, which the conda base image doesn't ship.
* AppleDouble (`._*`) safetensors filter (`2ced26d`) — macOS-built
  model tarballs carry resource forks that the SafeTensors parser
  hits as "HeaderTooLarge".

## What's still broken (file as follow-ups)

* **rullur architecture coverage**: phi/gemma/qwen all rejected at
  load. Only llama-family models work. See
  `docs/findings/RULLUR_LLAMA_ONLY.md`.
* **rullur KV cache OOM on multi-head-attention models** (no GQA):
  TinyLlama works (4 KV heads, 22 layers); SmolLM2 fails (32 KV
  heads, 24 layers). Either the allocator over-shoots
  max_seq_len × max_batch_size or it pre-allocates the maximum
  context for batched serving even when batch=1. Worth a tighter
  measurement.
* **sm_86 first-decode flake**: see
  `docs/findings/SM86_FIRST_DECODE_FLAKY.md`. Mitigated by
  `RULLUR_DISABLE_CUDA_GRAPH=1`; needs a real rullur-cuda fix.
* **sglang wheel doesn't ship sm89 ops**: see
  `docs/findings/SGLANG_WHEEL_SM89.md`. Needs an older sglang pin
  or build-from-source.
* **vllm torch wants driver ≥ 565**: not all 4090 hosts have it;
  cuda_max_good filter helps but doesn't catch every case.

## What needs user/external action

* HF account approval clicked through for
  `google/gemma-2-2b-it` and `meta-llama/Llama-3.1-8B-Instruct`
  (gated:manual). Token alone is not enough.
* vast.ai credit (top-up landed earlier in this session, now ~$19 left).

## Total commits this session: ~30
