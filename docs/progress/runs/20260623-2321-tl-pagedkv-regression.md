---
run_id: 20260623-2321-tl-pagedkv-regression
date: 2026-06-23
engine: rullur
model: tinyllama-1.1b
gpu: RTX-4090 (sm_89)
driver_cuda: "580.65.06 / 12.4"
cell_id: vast 42286144
commands:
  - "python3 scripts/run_cell.py --cell-id tinyllama-1.1b:rullur-paged:4090 --hf-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 --tier 4090 --engines rullur --run-id 20260623-2321-tl-pagedkv-regression --max-dph 0.60 --poll-min 100 --enable-paged-kv --skip-offers 30872861,32240912,24912147,25277893"
status: pass
cost_usd: 0.0288
commits:
  - 5296c26   # infer_* PagedAttentionV2 recognition (wiring hygiene)
  - 6e44f4e   # paged_attention_v2 kernel warp-max broadcast — THE numerics fix
  - 89ea2e8   # gpuemu harness + recommendations (snapshot binary under test)
  - 6b21129   # KUT_FIXED toggle + EXPECTED_BIN_SHA pin
  - 2361601   # poll_marker rclone-timeout resilience (patched driver for this re-launch)
finding_refs:
  - PAGED_KV_EXECUTION_DISCONNECT.md
tags: [paged-kv, kernel-fix, regression, end-to-end, serving]
---

# 20260623-2321-tl-pagedkv-regression

## What was run

The end-to-end serving regression for the paged-KV bridge (`RULLUR_PAGED_KV=1`)
with the FIXED binary (`rullur-cuda-release-89ea2e8.tar.gz`, newest B2 snapshot —
contains the `6e44f4e` kernel fix + the `5296c26` `infer_*` fix). One vast.ai 4090
(instance 42286144). The cell runs the full bench payload (synthetic 5 prompts +
sharegpt 6 prompts) with paged ON, plus the correctness suite (HumanEval/GSM8K,
informational). This is the re-launch after the first regression attempt
(`20260623-2310`, instance 42284906) was destroyed at 9.5 min by a dev-host
rclone `TimeoutExpired` crashing the unpatched `poll_marker` (`finally: destroy()`
killed a healthy cell mid-pull). The patched driver (`2361601`) survived this run.

## Results

**Verdict: `SUCCESS rc=0`.** Synthetic 5/5 + sharegpt 6/6, zero request errors,
zero error-log lines. The paged-KV path serves end-to-end.

| suite | ok / total | err | TTFT p50 | TPOT p50 | throughput p50 | total tok/s | in tok | out tok | wall |
|---|---|---|---|---|---|---|---|---|---|
| synthetic | 5/5 | 0 | 58.2 ms | 7.1 ms | 140.7 tok/s | 142.4 | 13952 | 496 | 3.48 s |
| sharegpt | 6/6 | 0 | 47.6 ms | 7.0 ms | 57.2 tok/s | 95.5 | 0 | 259 | 2.71 s |

Error-log counts (onstart.log): `out of slots`=0, `reshape`=0,
`RequestId not found`/`Step error`=0, `ERROR rullur`=0, `Traceback`/`panicked`=0.

Config inference (server log): `Inferred model config: 22 layers, 32 heads,
4 kv_heads, head_dim=64, hidden=2048, vocab=32000` — **correct for TinyLlama**
(the `5296c26` fix; pre-fix it fell back to 32 layers / head_dim=128 because
`infer_*` only matched `FlashAttention`/`Attention`/`RoPE`, not
`PagedAttentionV2`). `RULLUR_PAGED_KV=1` confirmed set in the onstart env.

Correctness suite (informational): HumanEval 0/2, GSM8K 0/3 — accuracy 0.0 is
**expected for TinyLlama-1.1B** greedy code/math completion (a 1.1B chat-tuned
model degenerates on raw code completion: `WHERE2.` / `[in [in [` repetition).
This is a model-capability limit, NOT a paged-KV bug — the A/B
(`20260623-2345-tl-pagedkv-fixverify`) already proved paged-ON produces the same
character of output as the FlashAttention control. Not a regression.

## Outcome / decision

**The paged-KV bridge LARGE keystone is verified end-to-end on GPU.** Together
with the A/B re-verify (`20260623-2345-tl-pagedkv-fixverify`: token-identity vs
FlashAttention, degenerate output GONE, `AMBIG_fpnoise_shared_prefix`
`n_diverge_from_char0=0`), this closes the numerics + serving path. Finding
`PAGED_KV_EXECUTION_DISCONNECT.md` LARGE keystone **Closed by `6e44f4e`**.

The bridge: route CUDA attention through the 4D paged KV cache
`[layers, blocks, block_size, kv_hidden]` + `PagedAttentionV2` + block tables +
the new `paged_kv_cache_scatter_fp32` kernel, env-gated `RULLUR_PAGED_KV=1`
(default OFF, mirroring `RULLUR_FUSED_QKV`/`RULLUR_FUSED_MLP`). Hybrid
prefill/decode (one attention op per layer + internal branch on `seq_len`):
prefill scatters K/V + flash attention over the transient; decode scatters 1
token + the paged kernel over the 4D cache. `gpu_max_batch=1` for the first
slice. The default-OFF path stays byte-identical (unit-tested).

Driver-robustness side-fix: `run_cell.py`/`run_fused_qkv_ab.py` `poll_marker`
now catch `subprocess.TimeoutExpired` from a flaky dev-host rclone poll
(`2361601`) — one 60s rclone timeout no longer crashes the driver and destroys a
healthy cell via `finally: destroy()`.

## Next

- Step 9e (this run is part of it): regen INDEX; append DECISIONS D021; close
  `PAGED_KV_EXECUTION_DISCONNECT.md`; add the CLAUDE.md `RULLUR_PAGED_KV`
  invariants bullet.
- Follow-ons (Open, out of v1 scope, toward vLLM parity): variable-length
  multi-request batching (`gpu_max_batch>1` with per-request `seq_lens` +
  batched `block_tables`), prefix-cache-hit cell (shared-prefix workload, radix
  block reuse — scatter must not overwrite refcounted shared blocks),
  FP16/BF16 paged path, Llama-3 head_dim=128 ((128,16)/(128,32) template),
  `use_split_kv` benchmarking for long-context decode, native CUDA arm for the
  generic `Split` op.