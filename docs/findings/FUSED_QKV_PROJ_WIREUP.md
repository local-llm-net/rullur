# Finding: fused-QKV projection wire-up (#18) — env-gated `RULLUR_FUSED_QKV=1` on the LLaMA path

## Status

**Closed by `e80c7e3`** (verified GPU run `20260623-0012-tl-fusedqkv-ab`,
verdict `AMBIG_fpnoise_shared_prefix` — no wiring bug). Shipped in `e80c7e3`
(wire-up) + `bca3a2f` (verification tooling). Two GPU bench cells on `e80c7e3`
(TinyLlama-1.1B-Chat, RTX 4090, capture OFF, `gpu_max_batch=1`) both returned
SUCCESS rc=0 and exercised the fused path with 0 reshape / 0 `out of slots`
errors. A same-instance text-probe A/B (`20260623-0012-tl-fusedqkv-ab`,
instance 42198695) classified the 2/5 bench divergence as **FP-noise** (the
fused GEMM tiles differently than 3 separate Q/K/V GEMMs → different FP
accumulation order → bit-different logits → near-tie argmax flips), **not** a
wiring bug: 4/5 prompts byte-identical, the 5th shares a 188-char common prefix
before flipping, **0 diverge-from-char-0**. Correct but not byte-identical —
acceptable for an env-gated experiment. `RULLUR_FUSED_QKV` default stays OFF.

## What the change is

Wires the existing-but-dead `MicroOpType::FusedQKVProj` op +
`split_qkv_kernel_fp32` / `FusedQkvProjection::split_qkv` CUDA kernel into the
live LLaMA path, env-gated behind `RULLUR_FUSED_QKV=1` (default OFF — mirrors
the `RULLUR_FORCE_CUDA_GRAPH` / `RULLUR_DISABLE_CUDA_GRAPH` precedent in
CLAUDE.md). The default unfused path stays byte-identical (parallel
`qkv_weights: Vec<Option<TensorId>>` in `LlamaModelWeights`; `[1]`-dummy
q/k/v when fused to avoid VRAM waste).

- **Decomposer** `decompose_attention_fused` emits one fused GEMM
  `Gemm(input, qkv_weight, trans_b=true -> fused_qkv [m, q_dim+k_dim+v_dim])`
  + `FusedQKVProj` split + unchanged RoPE/FlashAttention (3 GEMMs -> 1 GEMM +
  1 cheap split).
- **CPU** `fused_qkv_split_f32` generalized from MHA-only (3*hidden) to GQA
  (separate q_dim/k_dim/v_dim).
- **Loader** `load_llama_fused_weights` arm row-concatenates the three on-disk
  q/k/v weights (Q rows, then K rows, then V rows — pure byte concatenation,
  all `[out_i, hidden]` row-major sharing the hidden in-dim) into the fused
  `qkv_weight [q_dim+k_dim+v_dim, hidden]`. GQA: q_dim=num_heads*head_dim,
  k_dim=v_dim=num_kv_heads*head_dim (LLaMA K/V smaller than Q).
- **Dtype constraint:** F32/F16 only; BF16 errors (kernel constraint).

## Root cause (of the gap this closes)

`MicroOpType::FusedQKVProj` and the `split_qkv_kernel_fp32` /
`FusedQkvProjection::split_qkv` CUDA kernel existed in the codebase but were
never wired into the live serving path — dead code. The LLaMA decomposer
emitted three separate q/k/v GEMMs, leaving the fused op and kernel
unreachable. This finding records the wire-up and its first GPU verification.

## What was done

- `e80c7e3` — wires `FusedQKVProj` into the LLaMA path behind
  `RULLUR_FUSED_QKV=1` (default OFF); unfused path byte-identical; loader
  `load_llama_fused_weights` arm row-concatenates on-disk q/k/v; CPU
  `fused_qkv_split_f32` generalized to GQA.
- `bca3a2f` — verification tooling: `run_cell.py --enable-fused-qkv`,
  `verify_fused_qkv_ab.py`, `fused_qkv_ab_onstart.sh`, `run_fused_qkv_ab.py`.
- `db270c1` — hardened `fused_qkv_ab_onstart.sh` (immediate log upload +
  `flush_log` on the EXIT trap) after a bad-host instance (42188285) wedged in
  vast.ai Bootstrap and never ran the onstart, producing zero B2 artifacts.

## Evidence

### GPU bench — two cells on `e80c7e3`

TinyLlama-1.1B-Chat-v1.0, RTX 4090, binary `rullur-cuda-release-e80c7e3.tar.gz`,
capture OFF, `gpu_max_batch=1`.

| cell | env | run-id | instance | cost | rc |
|------|-----|--------|----------|------|----|
| control | `RULLUR_FUSED_QKV` unset | `20260622-2244-tl-fusedqkv-control` | 42148357 | $0.147 | SUCCESS 0 |
| fused  | `RULLUR_FUSED_QKV=1`        | `20260622-2244-tl-fusedqkv-on`     | 42148325 | $0.042 | SUCCESS 0 |

**Fused path WAS exercised.** Server log shows:

```
Loading 157 LLaMA-fused weight tensors (concatenating q/k/v into 22 fused qkv slots)...
Successfully loaded all 157 LLaMA-fused weights
```

157 = 1 embed + 22 layers x 7 + 1 final_norm + 1 lm_head (TinyLlama-1.1B-Chat
is untied). Control loaded 201 (unfused: 1 + 22x9 + 1 + 1). Loader count-check
passed (no "graph has N tensor IDs but fused layout expected M" error) — the
names<->tensor-ID order alignment is correct on the real model.

**Errors.** 0 reshape errors, 0 `CUDA KV cache out of slots` in BOTH cells.
The `Step error: Backend error: Request RequestId(N) not found` lines appear
identically in both — that is the known P3
[[CHUNKED_COMPLETE_HITS_UNDRIVEN_BATCHER]] teardown noise (pre-existing,
non-fatal), NOT a fused regression.

### Per-request greedy (temperature=0) token-count A/B (bench, two hosts)

11 requests: 5 synthetic + 6 sharegpt. **9/11 byte-identical token counts**
(all 6 sharegpt + 3/5 synthetic: synth-128-32=0, synth-8192-128=124,
synth-prefix=59).

2/5 synthetic diverge on the longest/capped generations:

| prompt | control | fused |
|--------|--------:|------:|
| synth-512-128  | 127 | 43  |
| synth-4096-256 | 226 | 230 |

The 9/11 match rules out a Q/K/V wiring permutation (which would corrupt all
11); the 2/5 divergence is on the longest/capped generations — consistent with
FP-noise argmax flips from a differently-tiled fused GEMM (one launch
with n=q_dim+k_dim+v_dim vs 3 separate launches with n=q_dim/k_dim/v_dim
tile differently -> different FP accumulation order -> bit-different logits
-> near-tie argmax flips on some prompts). The same-instance A/B below
confirms this — the larger bench divergence was cross-host GPU-tiling noise.

### Bench suite p50 (control / fused)

| metric | control | fused |
|--------|--------:|------:|
| synthetic TTFT         | 162.4 ms | 65.1 ms |
| synthetic TPOT         | 15.8 ms  | 14.7 ms |
| synthetic throughput   | 44.7 tok/s | 49.2 tok/s |
| synthetic output tokens | 536 | 456 |
| sharegpt TTFT          | 63.1 ms  | 28.2 ms |
| sharegpt TPOT          | 11.9 ms  | 11.3 ms |
| sharegpt output tokens | 508 | 508 (identical) |

Note: the two cells ran on different host instances at different speeds, so
TTFT/TPOT deltas are host-confounded and NOT a clean fused-vs-unfused perf
comparison — a same-host A/B would be needed for a fair perf claim.

## A/B text-probe verdict — AMBIG_fpnoise_shared_prefix (no wiring bug)

Run `20260623-0012-tl-fusedqkv-ab` (instance 42198695, RTX 4090, binary
`rullur-cuda-release-e80c7e3.tar.gz`, capture OFF, `gpu_max_batch=1`). The
probe starts the rullur server twice on the SAME instance/weights
(`RULLUR_FUSED_QKV=1` then unset), probes the exact divergent + matched greedy
prompts (temperature=0), and diffs the full generated text.

**Verdict: `AMBIG_fpnoise_shared_prefix` — same=4/5, diverge-from-char0=0.**

| prompt | same | common_prefix | fused | control | finish |
|--------|:----:|--------------:|------:|--------:|--------|
| synth-512-128  | True  | 210 | 210c | 210c | stop/stop |
| synth-4096-256 | True  | 676 | 676c | 676c | stop/stop |
| synth-8192-128 | False | 188 | 243c | 242c | stop/stop |
| synth-prefix   | True  | 169 | 169c | 169c | stop/stop |
| sharegpt-1x-0  | True  | 158 | 158c | 158c | stop/stop |

The one divergence (synth-8192-128) shares a 188-char common prefix — the
fused + control heads are identical through `[instruction]…[INSTALL]…` — then
flips at one token. Both finish cleanly (`stop/stop`). **0 prompts diverge
from char 0**, which rules out a Q/K/V wiring / GQA head-grouping bug (that
would diverge from token 1 on every prompt).

**Cross-instance vs same-instance note.** The bench cells (which ran on two
*different* host instances) showed 2/5 divergence including synth-512-128
(127 vs 43). The same-instance A/B shows synth-512-128 **byte-identical**
(210/210) — the larger bench divergence was cross-host GPU-tiling FP-noise
(different driver/GPU → different GEMM tiling → different FP accumulation
order), not a wiring bug. This strengthens the FP-noise conclusion: the
divergence is tiling-sensitive, exactly what an unfused→fused GEMM-shape
change produces.

Verdict scheme:
- **PASS** — byte-identical text on all probed prompts.
- **AMBIG_fpnoise_shared_prefix** — some prompts diverge but all share a
  common prefix = FP-noise, acceptable for an env-gated experiment. ← this run
- **FAIL_wiring_suspected** — any diverge from char 0 = a real Q/K/V wiring
  bug.

## Refs

- [[PHI3_INFERENCE_BROKEN.md]] — vocab_size from graph (not tokenizer); same
  env-gate-default-OFF pattern precedent.
- [[KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md]] — `3beec3f` scheduler cap; the
  `RequestId(N) not found` P3 teardown noise seen here is
  [[CHUNKED_COMPLETE_HITS_UNDRIVEN_BATCHER]] (pre-existing, non-fatal).
- [[DECODE_BATCH_INPUT_IDS_RESIZE.md]] — same verify-cell discipline (two
  cells, control + treatment, same sha).
- [[PHI3_GEMM_TRANSPOSE_CONVENTION.md]] — the Phi-3 fused follow-on is NOT a
  trivial verbatim fill (Phi uses `trans_b:false` vs LLaMA's `trans_b:true`);
  the earlier "no concat needed" follow-on note is corrected there.
- `docs/progress/runs/20260622-2244-tl-fusedqkv-control.md` — control cell.
- `docs/progress/runs/20260622-2244-tl-fusedqkv-on.md` — fused cell.
- `docs/progress/runs/20260623-0012-tl-fusedqkv-ab.md` — A/B text probe
  (verdict AMBIG_fpnoise_shared_prefix).

## Commits

- `e80c7e3` — fused-QKV wire-up on the LLaMA path, env-gated
  `RULLUR_FUSED_QKV=1` (default OFF); unfused path byte-identical.
- `bca3a2f` — verification tooling: `run_cell.py --enable-fused-qkv`,
  `verify_fused_qkv_ab.py`, `fused_qkv_ab_onstart.sh`, `run_fused_qkv_ab.py`.
- `db270c1` — hardened `fused_qkv_ab_onstart.sh` (immediate log upload +
  flush on EXIT trap) after a bad-host instance wedged in vast.ai Bootstrap.

## Cost

- `20260622-2244-tl-fusedqkv-control`: $0.147 (control cell, instance 42148357).
- `20260622-2244-tl-fusedqkv-on`: $0.042 (fused cell, instance 42148325).
- `20260623-0012-tl-fusedqkv-ab`: $0.0175 (A/B text probe, instance 42198695).
- `20260622-2332-tl-fusedqkv-ab`: ~$0 (bad-host instance 42188285 wedged in
  vast.ai Bootstrap, never booted, destroyed on 60-min timeout; no artifacts).