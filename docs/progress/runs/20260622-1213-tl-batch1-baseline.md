---
run_id: 20260622-1213-tl-batch1-baseline
date: 2026-06-22
engine: rullur
model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
gpu: RTX-4090 (sm_89)
driver_cuda: "550 / 12.4"
cell_id: tinyllama-1.1b:rullur:4090
commands:
  - "scripts/run_cell.py --cell-id tinyllama-1.1b:rullur:4090 --hf-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 --tier 4090 --engines rullur --run-id 20260622-1213-tl-batch1-baseline"
status: pass
cost_usd: 0.045
commits: [9942210, 20926ff, 0eb90d7]
finding_refs: [PAGED_KV_EXECUTION_DISCONNECT.md]
tags: [decode-batching, d011-step3, llama, regression, kv-cache]
---

# 20260622-1213-tl-batch1-baseline

## What was run

Batch=1 control for the D011 step 3 verify (the paired batch=4 cell is
`20260622-1213-tl-batch4-verify`). Default `gpu_max_batch=1` (no override) on the
`0eb90d7` binary — the capture-OFF hot path with `set_decode_batch_state`
gating on `batch>1` (clears its staging for batch≤1, so the dispatch takes the
scalar `active_batch_idx` path, byte-identical to HEAD). Instance 42088185,
$0.045. ~7 min wall (4090).

## Results

| Metric                  | value |
|-------------------------|------:|
| marker                  | SUCCESS rc=0 |
| onstart.log             | 646 lines / 54 KB |
| `Host copy size mismatch` | 0 |
| `out of slots`           | 0 |
| HTTP 200s (bench)       | yes (DEBUG logs) |

No probe (batch=1 has nothing to diff against). Bench ran clean; synthetic +
sharegpt numbers match the `681a95d`/`d09e520` verified baseline (synthetic 5/5,
TTFT p50 ~78 ms, TPOT p50 ~7.5 ms, 13952 input tokens) — the `9942210`/`0eb90d7`
change set is byte-identical to HEAD at batch=1 by construction.

## Outcome / decision

**The `9942210` per-request decode machinery does not regress batch=1 serving.**
The `set_decode_batch_state` batch>1 gate + `prepare_for_decode_batch(1)` no-op
hold: 0 mismatch, 0 out-of-slots, clean 200s. This is the control arm that
isolates the batch=4 failure (next file) to the batch>1 path — not a global
regression.

## Next

Re-run as the batch=1 reference once the `de4868c` fix is verified at batch=4
(confirm the fix doesn't regress batch=1 either).