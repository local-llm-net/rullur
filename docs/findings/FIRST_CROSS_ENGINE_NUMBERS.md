# First real cross-engine bench numbers: rullur vs vllm on TinyLlama-1.1B / RTX 4090

## Status

Captured 2026-06-12. Baseline data — not yet a regression gate, but
the first apples-to-apples comparison the grid has produced.

## Run

* Cell: `tinyllama-1.1b:vllm:4090` (multi-engine via `--engines rullur,vllm`)
* Run ID: `20260612-154800-tl-v4`
* GPU: vast.ai RTX 4090, driver 595+, cuda_max=12.7+
* Binary: `rullur-cuda-release-0c574cc.tar.gz` (multi-arch fatbin sm_80/86/89/90)
* Vllm: 0.22.1 (from `uv-venv-vllm-latest.tar.gz`)
* `RULLUR_DISABLE_CUDA_GRAPH=1` injected; max_batch_size=1; max_seq_len=2048

## Numbers

| Suite     | Engine | OK/Total | Output tok | TTFT p50 | Throughput p50 |
|-----------|--------|----------|------------|----------|----------------|
| synthetic | rullur | 5/5      | 608        | 1036 ms  | 123 t/s        |
| synthetic | vllm   | 5/5      | 364        | 12 ms    | 274 t/s        |
| sharegpt  | rullur | 2/6      | 256        | 1034 ms  | 123 t/s        |
| sharegpt  | vllm   | 6/6      | 768        | 14 ms    | 279 t/s        |

Both engines were given the same 13,952-input-token synthetic batch
and the same six sharegpt traces.

## Reading

* **Throughput**: vllm ~2.2x faster on synthetic, ~2.3x faster on sharegpt.
  rullur is doing real work — 608 / 256 output tokens at ~123 t/s is
  consistent with a single-batch llama-1B forward at ~8ms/token.
* **TTFT**: rullur's 1 second p50 vs vllm's 12 ms p50 — an 85x gap that
  almost certainly reflects rullur's chat-completions handler being
  non-streaming (we ship the whole response after the last token is
  ready, so first-token-time collapses to total-time). The bench's
  non-SSE fallback (commit `6f9c5f9`) computes the same number for
  TTFT and total-time in that case, so the metric isn't lying — it's
  showing that the user-visible latency is what total-time is, not
  what a real streaming first-token would be. Fixing rullur's
  `/v1/chat/completions` to honor `stream=true` would let the bench
  report a real TTFT independent of total work.
* **ShareGPT 2/6 ok on rullur, 6/6 on vllm**: rullur's `max_seq_len=2048`
  + `max_batch_size=1` config drops requests whose prompt exceeds 2048
  tokens. vllm's default 4096 absorbs them. Bumping rullur's config
  on the next pass should close the gap.

## What this validates

* The cell driver path is real-end-to-end correct. Both bench JSONs
  carry non-zero metrics from independent SSE / non-SSE paths.
* The 14-commit fix stack from 2026-06-12 (multi-arch nvcc, cuda_max
  filter, B2-mtime selectors, per-engine venvs, /root/venvs extract,
  HF-config-derived [model.params], `--served-model-name`, pid-aware
  wait_for_server, non-SSE bench fallback) all hold together on a
  single cell.

## What this does *not* validate

* phi/gemma support on rullur (still architecture-blocked per
  `docs/findings/RULLUR_LLAMA_ONLY.md`).
* sglang or max engines (their venvs aren't in B2 yet; cells silently
  skip).
* A100 / H100 tiers (not yet attempted; llama-3.1-8b is gated).

## Reproduction

```
python3 scripts/run_cell.py \
  --cell-id "tinyllama-1.1b:vllm:4090" \
  --hf-name "TinyLlama/TinyLlama-1.1B-Chat-v1.0" \
  --tier 4090 --engines "rullur,vllm" \
  --max-dph 0.60 --hard-cap-usd 2.50 --run-id "<id>"
```

Result JSONs land at
`b2:rullur-bench/results/<run_id>/TinyLlama--TinyLlama-1.1B-Chat-v1.0_<engine>.json`.

Single-cell wall clock: ~30 min. Cost: ~$0.20.
