---
run_id: 20260625-1143-tl-paged-batch4-perf
date: 2026-06-25
engine: rullur
model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
gpu: RTX-4090 (sm_89)
driver_cuda: "560.35.03 / 12.4"
cell_id: vast-42500545
commands:
  - "run_cell.py --gpu-max-batch 4 --enable-paged-kv (RULLUR_PAGED_KV=1, gpu_max_batch=4, full bench synthetic+sharegpt + batched-decode probe), binary 68e6e71"
status: pass
cost_usd: 0.032
commits: ["68e6e71"]
finding_refs: ["PAGED_KV_EXECUTION_DISCONNECT.md", "PAGED_BATCH_DECODE_CONTAMINATION.md"]
tags: [paged-kv, batch-decode, perf, throughput, operator-decision, gpu-max-batch]
---

# 20260625-1143-tl-paged-batch4-perf

## What was run

First **throughput** cell for the now-correct paged batch>1 path (D022 closed
correctness; this measures perf). Full bench suite (synthetic + sharegpt) on
TinyLlama-1.1B, 4090, binary `rullur-cuda-release-68e6e71` (auto-picked newest
in B2), `RULLUR_PAGED_KV=1` + `RULLUR_GPU_MAX_BATCH=4`, capture-OFF
(`RULLUR_DISABLE_CUDA_GRAPH=1`). The batched-decode identity probe also ran
(gpu_max_batch>1) as a bonus correctness re-confirm. Goal: operator-decision
data for flipping `RULLUR_PAGED_KV`/`gpu_max_batch` defaults, and the paged
baseline before the continuous-batching work (DECISIONS D023).

## Results

**Correctness: probe PASS 4/4** (token-identical sequential batch=1 vs
concurrent batch=4, `n_mismatches=0`) — re-confirms D022's paged batch>1 fix on
a second cell. Bench 5/5 synthetic + 6/6 sharegpt, 0 request errors, 0 reshape,
0 `out of slots`, 0 `Host copy size mismatch`, 0 `WHERE2`. Config inferred
correct (22/32/4/64, KV cache batch=4 seq_len=2048 BF16).

**Throughput (this run, paged + batch4):**

| suite | OK | TTFT p50 | TPOT p50 | tput p50 | AGGREGATE t/s | wall | out tok |
|-------|----|----------|----------|----------|---------------|------|---------|
| synthetic | 5/5 | 85.6 ms | 7.35 ms | 136.0 | 135.1 | 3.91 s | 528 |
| sharegpt | 6/6 | 59.0 ms | 16.90 ms | 59.0 | 84.0 | 6.12 s | 514 |

**vs baselines (cross-instance 4090s — ±~10% variance):**

| config | run | synth AGG | sharegpt AGG | synth TPOT |
|--------|-----|-----------|--------------|------------|
| paged batch1 | 20260623-2321 (`6e44f4e`) | 142.4 t/s | 95.5 t/s | 7.1 ms |
| flat batch1 | 20260618-2345 (`3beec3f`) | ~121 t/s | ~68 t/s | 7.83 ms |
| flat batch4 | 20260622-1851 (`9942210`) | (per-req 45.2) | (per-req 41.1) | 15.55 ms |
| **paged batch4** | **this run** | **135.1 t/s** | **84.0 t/s** | **7.35 ms** |

## Outcome / decision

**Key finding: paged-batch4 does NOT beat paged-batch1 on aggregate throughput**
(synthetic 135.1 vs 142.4 ≈ parity; sharegpt 84.0 vs 95.5 ≈ -12%, within
cross-instance variance + concurrency queueing). **batch>1 today is
correctness-only, not a throughput win.** This is consistent with the D011
design (CLAUDE.md): batch>1 decode is a **per-request launch loop** with
`batch_size=1` launched N times — NOT a true batched kernel — so the N requests
run serially per step with no parallelism gain (plus launch overhead). sharegpt
TPOT inflates 7.0→16.9 ms under concurrency (queueing + the launch loop's
serialized per-request forwards), the same shape as flat-batch4's TPOT 15.55 ms
(20260622-1851).

**No regression:** paged-batch4 synthetic single-request latency (TTFT 85.6 ms,
TPOT 7.35 ms, aggregate 135.1 t/s) matches the established verified baseline
(20260618-1318: 78 ms / 7.5 ms / 127 t/s; 20260618-2345: 85.1 ms / 7.83 ms /
121 t/s) — paged ON + batch4 does not regress single-request serving vs the
default. The paged path itself shows no overhead vs flat at batch=1 (135.1 vs
~121-142 across baselines = parity).

**Operator-decision data (the point of this cell):** flipping `RULLUR_PAGED_KV=1`
+ `gpu_max_batch=4` today yields **correctness-under-concurrency** (probe
PASS 4/4, 6/6 sharegpt, 0 errors — robustness under load) but **NOT a
throughput win**. So the operator decision splits:
- Flip for **robustness/correctness-under-load** (concurrent requests no longer
  serialize-reject / log-flood) — a legitimate reason today (the out-of-slots
  flood fix `3beec3f` + batch>1 correctness `68e6e71` make concurrent serving
  clean).
- Do NOT flip expecting **throughput** — the batch>1 throughput win requires the
  **true batched/varlen decode kernel** (one launch handling N requests), which
  is the continuous-batching keystone (D023, L-sized). The per-request launch
  loop is a correctness scaffold, not a perf path.

**This re-prioritizes the next increment's framing:** the continuous-batching
varlen kernel isn't just a padding-removal win — it's the **only** path to ANY
batch>1 throughput gain. The per-request launch loop caps aggregate throughput
at ~batch1 regardless of `gpu_max_batch`. D023's L-step (varlen prefix-attention
kernel) is therefore the throughput keystone, not just a parity item.

## Next

The continuous-batching keystone (D023): a true varlen/batched decode kernel to
replace the per-request launch loop. Scoped shape (read-only agent
`ae6f068bed750b9a0`): the prefill kernel `launch_flattened_attention_gqa_fp32`
(`attention_helpers.cu:524`) assumes uniform seq_len (grid
`(q_seq_len, num_heads, batch)`); the paged v2 decode kernel
(`paged_attention.cu:424`) is per-row kv but decode-only (q_seq_len=1); the
shape morph (`session.rs:286,416-455`) stamps ONE scalar seq_len across all
attention ops; the dispatch's `is_decode` (`lib.rs:2082`) is a single scalar.
First slice: the varlen kernel itself (CUDA + ffi), validated via the gpuemu
differential oracle before any decomposer/forward/morph changes. No operator
default flip recommended until that lands a measured throughput win.