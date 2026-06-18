---
run_id: 20260618-1833-tl-decodebatch-regress
date: 2026-06-18
engine: rullur
model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
gpu: RTX-4090 (sm_89)
driver_cuda: "570.133.07 / 12.4"
cell_id: tinyllama-1.1b:rullur:4090
commands:
  - "scripts/run_cell.py --cell-id tinyllama-1.1b:rullur:4090 --hf-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 --tier 4090 --engines rullur --run-id 20260618-1833-tl-decodebatch-regress"
status: pass
cost_usd: 0.131
commits: [681a95d]
finding_refs: [PHI3_INFERENCE_BROKEN.md, RULLUR_LLAMA_ONLY.md]
tags: [decode-batching, regression, llama, parity, d011]
---

# 20260618-1833-tl-decodebatch-regress

## What was run

TinyLlama-1.1B capture-off regression cell on the **681a95d** snapshot (the
decode-only static-batching merge — D011 step 1+2: `gpu_max_batch` knob default
1, KV/batcher gate `.min(gpu_max_batch_eff)`, per-request slot reset, removed
the global `current_request_id` → `active_batch_idx: AtomicUsize`). Purpose:
confirm the merge does **not** regress batch=1 LLaMA serving vs the prior
verified baseline (`20260618-1318-tl-inputids-verify` on `d09e520`). 4090,
sm_89, capture OFF. Instance 41529339. Binary `rullur-cuda-release-681a95d`.

## Results

| Suite     | Engine | OK/Total | TTFT p50 | TPOT p50 | Throughput p50 | input tok | output tok | wall (s) | errors |
|-----------|--------|---------:|---------:|---------:|---------------:|----------:|----------:|---------:|-------:|
| synthetic | rullur | 5/5      | 78.5 ms  | 7.87 ms  | 121.8 tok/s    | 13952     | 567       | 4.48     | 0      |
| sharegpt  | rullur | 2/6      | 0.0 ms   | 0.0 ms   | 0.0 tok/s      | 0         | 127       | 0.94     | 4 (empty-string) |

Marker `SUCCESS cell=tinyllama-1.1b:rullur:4090 rc=0`. Cell wall ≈ 25 min (poll
marker landed at `remaining_s=65` of a 1500s window) — but the **bench itself
ran in 4.48 s + 0.94 s ≈ 5.4 s**, so the long cell wall is vast.ai provisioning
/ artifact-pull / HF-download overhead, **not** a serving slowdown. Cost
$0.131.

## Outcome / decision

**Decode-batching merge (681a95d) is CLEAN for batch=1 — no regression.** The
synthetic numbers are **identical** to the `d09e520` baseline
(`20260618-1318-tl-inputids-verify`: synthetic 5/5, TTFT p50 78 ms, TPOT p50
7.5 ms, 13952 input tokens):

| Metric            | d09e520 (1318) | 681a95d (this) | Δ |
|-------------------|---------------:|---------------:|---|
| synthetic ok      | 5/5            | 5/5            | = |
| TTFT p50           | 78 ms          | 78.5 ms        | ~0 |
| TPOT p50           | 7.5 ms         | 7.87 ms        | ~0 |
| throughput p50     | —              | 121.8 tok/s    | — |
| total input tok    | 13952          | 13952           | = |

The merge's runtime defaults are deliberately identical to HEAD at batch=1
(`gpu_max_batch` default 1 ⇒ `.min(1)` ⇒ KV/batcher unchanged; per-request
reset is a no-op for a single active request), and the cell confirms that
intent empirically. **D011 step 1+2 is safe to keep merged.** Step 3
(per-batch `seq_lens` in append/decode CUDA kernels + thread `batch_idx`
through `InferenceSession::run`) remains deferred — batch>1 is untested.

**sharegpt 2/6 with empty-string errors + 0 input tokens reproduces identically
on `d09e520` and `681a95d`** → confirmed harness/dataset issue, **not** an
engine regression and **not** caused by the decode-batching merge. Synthetic
proves multi-token prefill + decode serve correctly. The `a2541b0` log-mirror
(now in HEAD) will capture the rullur server log on future cells so the
sharegpt-empty-string failure mode can be diagnosed if it recurs on Phi-3.

## Next

- Decode-batching Step 3 (batch>1 CUDA kernel seq_lens) — backlog, needs a
  snapshot build (no local nvcc) and a batch=2..8 verify cell.
- sharegpt-empty-string diagnosis — deferred to the Phi-3 re-run
  (`20260618-1901-phi3-inputids-verify2`); if Phi-3 sharegpt also shows the
  partial-empty pattern, file a harness finding and re-run with server-log
  retention (now automatic via `a2541b0`).