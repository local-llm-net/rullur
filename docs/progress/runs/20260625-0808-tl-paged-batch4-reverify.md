---
run_id: 20260625-0808-tl-paged-batch4-reverify
date: 2026-06-25
engine: rullur
model: TinyLlama-1.1B-Chat-v1.0
gpu: RTX-4090 (sm_89)
driver_cuda: "n/a / 12.4"
cell_id: vast-42477926
commands:
  - "run_cell.py verify_batched_decode.py probe, RULLUR_PAGED_KV=1, RULLUR_PAGED_DEBUG=1, RULLUR_GPU_MAX_BATCH=4, --skip-bench, binary 68e6e71"
status: pass
cost_usd: 0.044
commits: ["68e6e71", "b313582", "4daaaed"]
finding_refs: ["PAGED_BATCH_DECODE_CONTAMINATION.md", "PAGED_KV_EXECUTION_DISCONNECT.md"]
tags: [paged-kv, batch-decode, contamination-fix, gpu-max-batch, d022]
---

# 20260625-0808-tl-paged-batch4-reverify

## What was run

Re-verify of **paged batch>1 decode** after the `forward_decode` paged-upload
fix (`68e6e71`), on the same workload that FAILed 4/4 on `05143b8`/`f3d3bdc`
(run `20260624-1540-tl-paged-batch4-verify`): concurrent decode of 4 requests
through the 4D paged KV cache (`RULLUR_PAGED_KV=1` +
`RULLUR_GPU_MAX_BATCH=4`), TinyLlama on a 4090, binary built from `68e6e71`
(auto-picked as the newest `rullur-cuda-release-68e6e71.tar.gz` in B2).

The cell ran `scripts/verify_batched_decode.py`: 4 fixed greedy
(temperature=0) **raw, un-chat-templated** prompts, SEQUENTIAL (batch=1,
scalar `active_batch_idx` path = reference) vs CONCURRENT (batch=4,
per-request launch loop = path under test); byte-identical per prompt = PASS.
`max_tokens=48`. `--skip-bench` isolated the probe as the only batch>1
workload so the first-N-fire `PAGED_DEBUG`/`PAGED_UPLOAD_DEBUG` dumps capture
the probe batch. `RULLUR_PAGED_DEBUG=1` enabled the device readback +
host-side upload dump.

## Results

**Probe verdict: `PASS` — 4/4 prompts token-identical sequential (batch=1)
vs concurrent (batch=4).**

```
[verify] sequential phase: 4 prompts, batch=1 scalar path
[verify] concurrent phase: 4 prompts, batch=4 per-request path
[verify] PASS: 4/4 prompts token-identical sequential (batch=1) vs concurrent (batch=4)
```

**The fix is mechanically confirmed by the diagnostic dumps.** Before the
fix (`f3d3bdc`, run `20260624-1546`), `PAGED_UPLOAD_DEBUG` never fired
(`count=0`) and the device `PAGED_DEBUG` readback showed `seq_lens` frozen at
a single request's **prefill** state (`[13,0,0,0]`) with all rows reading the
same `block_tables[0]=[30,31,32,33]`. After the fix:

- **`PAGED_UPLOAD_DEBUG` fired 5×** (was 0) — the upload now runs in
  `forward_decode`. `set_input(2) block_tables` → `TensorId(203)`,
  `set_input(3) seq_lens` → `TensorId(204)`; `sl_flat` grows each step:
  `[16,17,20,17]` → `[17,18,21,18]` → `[18,19,22,19]` → `[19,20,23,20]` →
  `[20,21,24,21]` (post-step totals, vLLM-style).
- **Device `PAGED_DEBUG` seq_lens are fresh, distinct, and growing per
  request** — identical to the host values above (host↔device agree). Compare
  the frozen `[13,0,0,0]` before:
  `[16,17,20,17]`, `[17,18,21,18]`, `[18,19,22,19]`, `[19,20,23,20]`,
  `[20,21,24,21]`.
- **`block_tables` are distinct per request** (no cross-request block
  overlap): req0=`[30,31,32,33]`, req1=`[17,18,19,20]`, req2=`[21,22,23,24,25]`,
  req3=`[26,27,28,29]`.
- **Host `PAGED_HOST_DEBUG` matches**: 4 requests, `initial_seq_lens`
  `[16,17,20,17]` (prompt 15/13/19/16 tokens → +1 for the first decoded
  token), growing `gen.len` each step.

**Shapes / config (inferred, correct):** 22 layers, 32 heads, 4 kv_heads,
head_dim=64, hidden=2048, vocab=32000; GPU KV cache batch=4 seq_len=2048
BF16. Paged op shapes: `q=[4,1,2048]`,
`k_cache=v_cache=[22,512,16,256]` (layers×blocks×block_size×kv_hidden),
`block_tables=[4,128]`, `seq_lens=[4]`, `k_new=v_new=[4,1,256]`,
`out=[4,1,2048]`.

**Cell health:** 0 reshape, 0 `out of slots`, 0 `ERROR rullur`, 0 `WHERE2`,
0 `Host copy size mismatch`, 0 `Traceback`/panic. Instance 42477926 destroyed
(rc=0, `SUCCESS`), billed $0.044.

## Outcome / decision

**Task #25 (paged batch>1 decode contamination) is CLOSED.** The root cause
was that `forward_decode()` — the decode entry point the CUDA build always
routes through (`use_cuda_graphs = is_cuda()`, independent of
`RULLUR_DISABLE_CUDA_GRAPH`) — lacked the paged upload block
(`set_input(2) block_tables` / `set_input(3) seq_lens`) that `forward()`
has, so the `PagedAttentionV2` op read stale `block_tables`/`seq_lens` frozen
at the last prefill upload → garbage attention → stuck loop at batch>1.
**Fix (`68e6e71`):** extract `SessionBackedModel::upload_paged_state(batch,
block_tables, seq_lens, total_seq_len)` and call it from BOTH `forward()` and
`forward_decode()` — eliminating the asymmetry. No-op when `paged_kv` is off,
so the default unpaged path stays byte-identical. This also fixes batch=1
paged decode (D021's `AMBIG_fpnoise_shared_prefix` / `n_same=0/5` verdict was
the milder, self-consistent off-by-one form of the same bug — see the finding).

**Next (operator decisions, separate from this fix):** flipping
`RULLUR_PAGED_KV` on and `gpu_max_batch` > 1 are now-unblocked operator
decisions (exactly like `RULLUR_FUSED_QKV`/`RULLUR_FUSED_MLP`). Follow-ons
remain Open: variable-length (no-padding) multi-request batching via the
paged bridge's variable-length path, prefix-cache-hit cell (radix block
reuse — scatter must not overwrite refcounted shared blocks), FP16/BF16 paged
decode, Llama-3 head_dim=128, `use_split_kv` benchmarking, and a re-run of
`run_paged_kv_ab.py` to confirm batch=1 paged now agrees more cleanly with
the flat `FlashAttention` path (the D021 reconciliation).