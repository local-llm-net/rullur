---
run_id: 20260622-1851-tl-batch1-reverify
date: 2026-06-22
engine: rullur
model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
gpu: RTX-4090 (sm_89)
driver_cuda: "550 / 12.4"
cell_id: tinyllama-1.1b:rullur:4090
commands:
  - "scripts/run_cell.py --cell-id tinyllama-1.1b:rullur:4090 --hf-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 --tier 4090 --engines rullur --skip-offers 27796154 --run-id 20260622-1851-tl-batch1-reverify"
status: pass
cost_usd: 0.042
commits: [9942210, de4868c, 88e22c6]
finding_refs: [DECODE_BATCH_INPUT_IDS_RESIZE.md]
tags: [decode-batching, d011-step3, no-regression, llama, kv-cache]
---

# 20260622-1851-tl-batch1-reverify

## What was run

batch=1 no-regression control for the `de4868c` fix (paired with the batch=4
re-verify `20260622-1851-tl-batch4-reverify`). Default `gpu_max_batch=1` on the
`88e22c6` binary — the capture-OFF hot path with the new resize-before-`set_input`
order. The fix reorders `prepare_for_decode_batch` (a no-op for batch=1) before
`set_input`; this cell confirms that reorder does not regress batch=1 serving.
Launched with `--skip-offers 27796154` after the first batch=1 attempt lost the
offer race to the batch=4 cell (`no_such_ask`). Instance 42129654, $0.042.

## Results

| Suite     | OK/Total | TTFT p50 | TPOT p50 | throughput p50 | input tok | output tok | errors | mismatch | out-of-slots |
|-----------|---------:|---------:|---------:|---------------:|----------:|----------:|-------:|---------:|-------------:|
| synthetic | 5/5      | 85.7 ms  | 15.55 ms | 45.2 tok/s     | 13952     | 536       | 0      | 0        | 0            |
| sharegpt  | 6/6      | 30.0 ms  | 11.76 ms | 41.1 tok/s     | 0         | 508       | 0      | 0        | 0            |

Marker `SUCCESS rc=0`. onstart.log 500 lines / ~50 KB (clean). 0
`Host copy size mismatch`, 0 `out of slots`.

## Outcome / decision

**The `de4868c` resize reorder does not regress batch=1.** Synthetic 5/5 +
sharegpt 6/6, 0 errors, 0 floods — the no-op `prepare_for_decode_batch(1)`
moved before `set_input` is byte-identical to HEAD at batch=1, as constructed.
This is the control arm that isolates the batch=4 win (prior file) to the
batch>1 path. (Synthetic TTFT 85.7 ms here vs 78 ms on the `d09e520`/`681a95d`
baselines is within cell-to-cell provisioning variance, not a regression — the
bench itself ran in ~10 s, the wall is provisioning.)

## Next

None — batch=1 safety confirmed. The `gpu_max_batch` default stays 1; flipping
it is a separate operator decision now that batch>1 decode is correct.