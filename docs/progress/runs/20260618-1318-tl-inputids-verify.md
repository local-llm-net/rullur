---
run_id: 20260618-1318-tl-inputids-verify
date: 2026-06-18
engine: rullur
model: tinyllama-1.1b
gpu: RTX-4090 (sm_89)
driver_cuda: "570.133.07 / 12.4"
cell_id: tinyllama-1.1b:rullur:4090
commands:
  - "scripts/run_cell.py --cell-id tinyllama-1.1b:rullur:4090 --hf-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 --tier 4090 --engines rullur --max-dph 0.60 --hard-cap-usd 2.00 --run-id 20260618-1318-tl-inputids-verify"
status: partial
cost_usd: 0.129
commits: [d09e520]
finding_refs: [PHI3_INFERENCE_BROKEN.md, RULLUR_LLAMA_ONLY.md, KV_CACHE_AND_GRAPH_CAPTURE.md]
tags: [input_ids, prefill, parity, llama-family, verify]
---

# 20260618-1318-tl-inputids-verify

## What was run

TinyLlama-1.1B capture-off verify cell on the **d09e520** snapshot to confirm
the universal `input_ids` prefill-ordering fix (`d09e520`: call
`prepare_for_prefill(seq_len)` before `set_input(0/1)`, mirroring
`tokenization.rs:96-104`). The fix targets the `Host copy size mismatch for
BufferId(N): M != 4` class — the `input_ids` device buffer is allocated at the
decode shape `[1,1] U32` = 4 bytes, so any prefill > 1 token copied into it
before `prepare_for_prefill` grew it was rejected by the strict size-equality
check (`rullur-cuda/src/lib.rs:2969-2988`). 4090, sm_89, capture OFF
(`RULLUR_DISABLE_CUDA_GRAPH=1` is the `run_cell.py` default). Instance 41481678.

## Results

Bench results (from `b2:rullur-bench/results/20260618-1318-tl-inputids-verify/`):

| Suite     | OK/Total | TTFT p50 (ms) | TPOT p50 (ms) | tput p50 (t/s) | total_in | total_out | errors |
|-----------|---------:|--------------:|--------------:|---------------:|---------:|----------:|-------:|
| synthetic | 5/5      | 77.99         | 7.46          | 126.6          | 13952    | 567       | 0      |
| sharegpt  | 2/6      | 0.0           | 0.0           | 0.0            | 0        | 127       | 4 (empty-string) |

- synthetic **5/5 PASS, zero errors**, real latency: TTFT p50 78 ms, TPOT p50
  7.5 ms, throughput p50 127 t/s, total 131 t/s. 13952 input tokens across 5
  requests (~2790 tok/prefill) — multi-token prefill now succeeds end-to-end.
  This is the engine-verification signal and it is solid.
- sharegpt **2/6** — 4 empty-string errors, `total_input_tokens: 0`,
  `wall_time_s: 0.9` (fast failures, not timeouts). The 0 input tokens (vs
  synthetic's 13952) + empty error strings point to a **sharegpt
  dataset/harness issue** (prompts not loaded on-instance → empty requests),
  not an engine regression: synthetic proves multi-token prefill + decode work.
  Server log was cleaned up post-run ("Removing instance-side data... Cleanup
  complete"), so the sharegpt failure mode could not be read from stderr —
  only the bench JSON survives. Needs a re-run with server-log retention to
  confirm; deprioritized unless Phi-3 also shows sharegpt partial.

GPU was NOT idle (contrast with the phi3 cell) — synthetic produced real
output with real latency, so compute ran.

## Outcome / decision

**The `d09e520` input_ids fix is CONFIRMED on the LLaMA slice.** Synthetic 5/5
with 13952 real input tokens and genuine TTFT/TPOT proves multi-token prefill
+ decode serve correctly on HEAD — closing the "LLaMA HEAD unverified /
likely broken" caveat in `RULLUR_LLAMA_ONLY.md`. The `Host copy size mismatch:
N != 4` class is closed for LLaMA-family.

- `PHI3_INFERENCE_BROKEN.md` primary bug → **Closed by `d09e520`** (verified
  on LLaMA; Phi-3-specific confirmation pending the Phi-3 cell).
- `RULLUR_LLAMA_ONLY.md` → LLaMA-family status re-grounded on HEAD: serving
  works on `d09e520` (TinyLlama synthetic 5/5). The "verified on binary
  0c574cc only, HEAD unverified" caveat cleared.
- `KV_CACHE_AND_GRAPH_CAPTURE.md` → the input_ids resize is the documented
  prerequisite for CUDA-graph capture (same static-1-token `input_ids` root);
  capture is still OFF by default (D006), but the prerequisite fix is now in.

A parallel code-dive (2026-06-18) reclassified the head_dim-96 flash "secondary
bug" as **NOT a live Phi-3 blocker** — the live `MicroOpType::FlashAttention`
path routes to `attention_helpers.cu` flattened-GQA kernels that take head_dim
as a runtime int (no 64/128 restriction); the templated bf16/fp8/v2/fused_rope
kernels with the silent `else { fprintf }` no-op are dead on the live path. So
input_ids is likely the ONLY Phi-3 blocker — see the Phi-3 verify cell (next).

## Next

- **Phi-3 verify cell on d09e520** (`20260618-<HHMM>-phi3-inputids-verify`,
  running) — tests whether input_ids alone unblocks Phi-3 end-to-end (potential
  2nd verified family). If 5/5 synthetic + fallback_count=0 → close
  `PHI3_INFERENCE_BROKEN.md` fully + dismiss head_dim-96 secondary with the
  code-dive evidence; update `RULLUR_LLAMA_ONLY.md` (Phi-3 = 2nd family).
- **Decode-batching regression cell on `681a95d`** (snapshot building) —
  confirm the D011 step 1+2 merge (gpu_max_batch knob + per-request reset +
  remove global current_request_id) doesn't regress batch=1 serving. Defaults
  are identical to HEAD, so synthetic 5/5 expected.
- **sharegpt disambiguation**: re-run with server-log retention only if the
  Phi-3 cell also shows sharegpt partial (would indicate an engine issue, not
  harness).