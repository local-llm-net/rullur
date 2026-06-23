---
run_id: 20260623-0330-tl-p3-teardown-verify
date: 2026-06-23
engine: rullur
model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
gpu: RTX-4090 (sm_89)
driver_cuda: "550.120 / 12.4"
cell_id: tinyllama-1.1b:rullur:4090
commands:
  - "scripts/build_snapshot.py --phases patch   # 3060 build host, binary rullur-cuda-release-3d611b5.tar.gz"
  - "scripts/run_cell.py --cell-id tinyllama-1.1b:rullur:4090 --hf-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 --tier 4090 --engines rullur --max-dph 0.60 --hard-cap-usd 2.00 --poll-min 100 --wallclock-min 80 --run-id 20260623-0330-tl-p3-teardown-verify"
status: pass
cost_usd: 0.041
commits: [3d611b5]
finding_refs: [CHUNKED_COMPLETE_HITS_UNDRIVEN_BATCHER.md]
tags: [p3, log-hygiene, chunked-scheduler, teardown, cuda, llama]
---

# 20260623-0330-tl-p3-teardown-verify

## What was run

GPU verification of the P3 teardown-log-noise fix (`3d611b5`): guards the three
unconditional `self.batcher.*` call sites in
`rullur-executor/src/serving_engine/lifecycle.rs` (`add_request`,
`abort_request`, `complete_request_with_tokens`) behind
`chunked_scheduler.is_none()`, so the never-driven `ContinuousBatcher` is no
longer touched on the chunked path (the default, `chunk_size > 0`). Pre-fix,
every verify cell emitted 5-19 one-shot `ERROR rullur_api::engine::step_loop:
Step error: Backend error: Request RequestId(N) not found` lines at teardown
(no correctness impact — the chunked scheduler + BlockAllocator + PagedKVCache
are the source of truth; the batcher lookup just missed). A snapshot build on
a 3060 (instance 42210880, $0.007) compiled the cuda-feature binary from
`3d611b5` (SUCCESS, `rullur-cuda-release-3d611b5.tar.gz`), then a TinyLlama
4090 cell (instance 42211495, $0.034) ran the standard bench (synthetic +
sharegpt) on the new binary.

## Results

**P3 signal eliminated:**

```
grep -cE "RequestId|Step error: Backend error: Request" onstart.log   # 0   (was 5-19)
grep -cE "ERROR rullur" onstart.log                                    # 0
grep -c "out of slots" onstart.log                                    # 0
```

(The single `not found` match in the raw log is `mandb not found. The rclone
man docs will not be installed.` — the rclone installer noting `mandb` isn't
present; harmless, unrelated to the P3 issue.)

**Bench (correctness/serve, on `rullur-cuda-release-3d611b5`):**

| suite | requests_total | requests_ok | requests_error | throughput (tok/s) |
|---|---:|---:|---:|---:|
| synthetic | 5 | 5 | 0 | 57.1 |
| sharegpt  | 6 | 6 | 0 | 57.5 |

synthetic 5/5 + sharegpt 6/6, 0 `requests_error` in both. (The separate
correctness suite — humaneeval/gsm8k/mmlu — scores ~0 for TinyLlama-1.1B, as
expected for a 1.1B model on hard benchmarks; the model produces real output,
serving is functional. Not a regression — same as prior runs.) 0 reshape, 0
`out of slots`.

## Outcome / decision

The P3 fix is **verified on GPU**. `RequestId ... not found` teardown noise
5-19 → **0**, 0 `ERROR rullur` lines, synthetic 5/5 + sharegpt 6/6, 0 errors.
Finding `CHUNKED_COMPLETE_HITS_UNDRIVEN_BATCHER.md` **Closed by `3d611b5`**
(verified GPU run `20260623-0330-tl-p3-teardown-verify`).

The fix also closes a small leak: the old `?` early-return on
`batcher.abort`/`batcher.complete` (which errored on the chunked path) had
skipped `generated_tokens`/`request_states` cleanup — now completed via the
`else` guard.

`cost_usd`: snapshot $0.007 + verify $0.034 = $0.041. Within guardrails.

This was the last open P3; every future verify cell should now have a clean
log (the 5 `RequestId not found` lines that appeared identically in the QKV
A/B, MLP A/B, and batch4 reverify cells are gone at the source). DECISIONS
D020.

## Next

- None for this finding (Closed). The chunked-vs-continuous scheduler seam is
  the same one noted in `PAGED_KV_EXECUTION_DISCONNECT.md` (the LARGE paged-KV
  bridge follow-on, Open — next throughput increment toward vLLM parity).
- The `rullur-api` vs `rullur-executor` crate-prefix drift in the finding's
  path references is corrected in this change (the code lives in
  `rullur-executor/src/serving_engine/`; the `tracing::error!` is in the
  `rullur-api` API layer).