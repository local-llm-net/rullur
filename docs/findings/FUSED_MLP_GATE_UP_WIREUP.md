# Finding: fused MLP `gate_up_proj` wire-up (#18 follow-on, Tier 2) — env-gated `RULLUR_FUSED_MLP=1` on the LLaMA path

## Status

**Closed by `feae70d`** (verified GPU run `20260623-0230-tl-fusedmlp-ab`,
verdict **PASS** — byte-identical text on all probed prompts, no wiring bug
*and* no FP-noise divergence on these prompts). Shipped in `feae70d` (impl,
13 files) + `717fc3f` (A/B infra generalized to verify either fuse). The fused
path fuses the LLaMA MLP `gate_proj`+`up_proj` into one GEMM + a 2-way split
kernel, env-gated behind `RULLUR_FUSED_MLP=1` (default OFF, a **separate**
flag from `RULLUR_FUSED_QKV`; all four `RULLUR_FUSED_QKV × RULLUR_FUSED_MLP`
combinations are valid and unit-tested). The default unfused path stays
byte-identical to HEAD. This was **Tier 2** (a new CUDA split kernel was
required — no gate_up split op/kernel existed on the GPU path), unlike #18
which reused an existing kernel.

## What the change is

LLaMA MLP is SwiGLU: `down_proj( silu(gate_proj(x)) * up_proj(x) )`.
`gate_proj` + `up_proj` are each `[intermediate, hidden]` (out, in), sharing
the `hidden` in-dim. `feae70d` fuses them into one `gate_up_weight
[2*intermediate, hidden]` = **row-stack of gate rows then up rows** (pure
byte concatenation), computed by one GEMM, then split back into gate/up
before the unchanged `SwiGLU` + `down_proj`. ~44 fewer launches/step on
TinyLlama's 22 layers (gate+up 2 GEMMs → 1).

- **New op** `MicroOpType::FusedGateUpProj { hidden_size, intermediate_size }`
  (`rullur-micro-ops/src/micro_op.rs`): inputs the fused `[m, 2*intermediate]`
  tensor, outputs gate `[m, intermediate]` + up `[m, intermediate]`.
- **New CUDA kernel** `split_gate_up_kernel_fp32`/`_fp16`
  (`rullur-cuda/src/fused_mlp.cu`, new file): one block per row, threads
  stride the `intermediate`-length halves — `gate_row[i] = fused_row[i]`
  (cols `0..intermediate`), `up_row[i] = fused_row[intermediate + i]` (cols
  `intermediate..2*intermediate`). Trivial 2-way equal split (simpler than
  QKV's 3-way GQA split). FFI `launch_split_gate_up_{fp32,fp16}` +
  `FusedMlpProjection::split_gate_up` wrapper (`fused_ops.rs`). F32/F16 only;
  BF16 errors (kernel constraint). Registered in `build.rs`.
- **CPU arm** `fused_gate_up_split_f32` (`rullur-cpu/src/ops/gemm.rs`) +
  `execute_fused_gate_up_proj` (`backend/ops_dense.rs`) for test parity.
- **CUDA dispatch** (`rullur-cuda/src/lib.rs:854`): `FusedGateUpProj { .. }
  => self.execute_fused_gate_up_proj_native(...)` before `_ => Ok(false)`;
  guards: matching dtypes, F32/F16-only, `m` from leading dims, trailing-dim
  `== 2*intermediate` check (mirrors the `FusedQKVProj` arm).
- **Decomposer** (`llama.rs` + `llama_model.rs`): `TransformerLayerWeights`
  `gate_weight`/`up_weight` → `Option<TensorId>` + `gate_up_weight:
  Option<TensorId>` (mirrors `qkv_weights`). `decompose_transformer_layer`
  (used by ~20 external model decomposers) and `decompose_attention_fused`
  kept intact; replaced the qkv-only fused layer fn with
  `decompose_transformer_layer_with_fuses(.., qkv_weight: Option<TensorId>,
  gate_up_weight: Option<TensorId>, ..)` branching on **both** Options (covers
  all four combos; residuals/norms written once). Unfused (default): gate/up =
  `Some`, gate_up = `None` — byte-identical to HEAD. Fused: gate_up = `Some`,
  gate/up = `None` (`[1]`-dummy, like QKV, to avoid VRAM waste).
  `get_weight_tensor_ids` per-layer order: `[attn_norm, qkv|q,k,v, o, mlp_norm,
  gate_up|gate,up, down]`. New `fused_mlp_enabled()` + `LlamaModel::with_fused_mlp`.
- **Loader** (`model_loader.rs`): `LlamaFusedSrc::GateUpConcat { gate, up }`
  (mirrors `QkvConcat`); `llama_fused_srcs(metadata, fused_qkv, fused_mlp)`
  emits per-layer 9/7/8/6 names for the four combos; `load_llama_fused_weights`
  byte row-stacks gate+up into `gate_up_weight`, count-check first, shape-check
  vs `graph.tensor_shapes`; the fused loader runs when **either** flag is on.
- **Math (why it matches the unfused path):** LLaMA uses `trans_b:true`
  (`input @ W^T`, standard linear). Fused `Gemm(input, gate_up_weight,
  trans_b:true -> [m, 2*intermediate])` → `result[:,0:intermediate] = input @
  gate_up_weight[0:intermediate,:]^T = input @ gate_weight^T` (since
  `gate_up_weight[0:intermediate,:] = gate_weight`), and `result[:,
  intermediate:] = input @ up_weight^T`. Identical to the 2 unfused GEMMs.

## Root cause (of the gap this closes)

No `FusedGateUpProj` op and no gate_up split kernel existed on the GPU path
(the generic `Split { axis, num_splits }` op has no CUDA dispatch arm — it
**falls back to the CPU bridge** on GPU via `execute_micro_op`'s
`execute_via_cpu_bridge` path, correct but slow, not broken; the
mamba/dbrx/mpt/starcoder decomposers that emit `Split` run that way on GPU).
The MLP ran 2 separate gate/up GEMMs. This finding records the new op + kernel
+ wire-up and its GPU verification. (Discovered as Tier 2 by the worktree fork
that produced the design plan — see DECISIONS D018/D019.)

## What was done

- `feae70d` — the impl (above): new op, kernel, CPU arm, dispatch, decomposer
  four-combo, loader `GateUpConcat`, 4-combo + byte-identical-default unit
  tests. Local `cargo build --release --workspace` clean; `cargo test
  --workspace` green (167+12+42); clippy clean. The cuda-feature build is not
  locally compilable (no nvcc on the dev host) — the snapshot build verified
  it (see below).
- `717fc3f` — generalized the #18 A/B probe infra (`FUSE_FLAG`/`FUSE_TAG` env
  vars) so the same one-instance A/B verifies either fuse; the probe script
  `verify_fused_qkv_ab.py` is already fuse-agnostic (greedy prompts + text
  diff, no fuse-specific logic).

## Evidence

### GPU A/B — same-instance, fused vs control (`feae70d`/`717fc3f`)

Run `20260623-0230-tl-fusedmlp-ab`, instance 42209537, RTX 4090, binary
`rullur-cuda-release-717fc3f.tar.gz`, capture OFF, `gpu_max_batch=1`. The
rullur server started twice on the SAME instance/weights (`RULLUR_FUSED_MLP=1`
then unset), probed 5 fixed greedy prompts (temperature=0), full text diffed.

**Verdict: PASS — same=5/5, diverge-from-char0=0.** Byte-identical text on
every prompt:

| prompt | same | common_prefix | fused | control | finish |
|--------|:----:|--------------:|------:|--------:|--------|
| synth-512-128  | True | 210 | 210c | 210c | stop/stop |
| synth-4096-256 | True | 676 | 676c | 676c | stop/stop |
| synth-8192-128 | True | 243 | 243c | 243c | stop/stop |
| synth-prefix   | True | 169 | 169c | 169c | stop/stop |
| sharegpt-1x-0  | True | 158 | 158c | 158c | stop/stop |

Both servers came up cleanly (fused ready in 7s, control in 6s — no early
exit, no load failure). Notably this is **cleaner than #18's QKV A/B** (which
was `AMBIG_fpnoise_shared_prefix`, 4/5 identical, 1 diverging at a 188-char
prefix): the MLP 2-way equal split produced **no FP-noise divergence** on these
prompts — the fused GEMM's accumulation matched the 2 separate gate/up GEMMs
closely enough that no near-tie argmax flipped. (The FP-noise caveat from #18
still applies in principle — a different prompt set could flip — but this run
shows the MLP fuse is at least as stable as the QKV fuse, and on these prompts
bit-exact.)

### Reliability — loader + errors

Fused server log: `Loading 179 LLaMA-fused weight tensors (fused_qkv=false,
fused_mlp=true; concatenating q/k/v and/or gate_up into fused slots)...` →
`Successfully loaded all 179 LLaMA-fused weights`. **179 = 1 embed + 22 layers
× 8 + 1 final_norm + 1 lm_head** (untied; gate+up → one gate_up per layer,
9→8/layer). Control loaded **201** (unfused: 1 + 22×9 + 1 + 1). Loader
count-check passed (names↔tensor-ID order correct for the MLP-only combo).
0 reshape/incompatible errors, 0 `out of slots` in **both**. The 5
`Step error: Backend error: Request RequestId(N) not found` lines appear
identically in both — the known P3 [[CHUNKED_COMPLETE_HITS_UNDRIVEN_BATCHER]]
teardown noise (pre-existing, non-fatal), NOT an MLP regression.

### Snapshot build — nvcc compile verified

`scripts/build_snapshot.py --phases patch` on a vast.ai 3060 (instance
42204488, $0.050): built `rullur-cli --features cuda` from `717fc3f` clean —
this is the **first nvcc compile** of `fused_mlp.cu` + the gated Rust
(`FusedMlpProjection`, the dispatch arm), which the dev host couldn't do
(no nvcc). Build SUCCESS `sha=717fc3f`; binary `rullur-cuda-release-717fc3f.tar.gz`
uploaded to B2. The new kernel + dispatch compiled + linked cleanly (low risk
confirmed: it's a structural mirror of the verified `fused_qkv.cu`/`FusedQkvProjection`).

## Refs

- [[FUSED_QKV_PROJ_WIREUP.md]] — #18 (QKV fuse, Closed by `e80c7e3`); same
  env-gate-default-OFF pattern; this is its MLP analogue (Tier 2, new kernel).
- [[PHI3_GEMM_TRANSPOSE_CONVENTION.md]] — the Phi-3 fused follow-on is
  design-blocked (Phi uses `trans_b:false`); the MLP fuse here is LLaMA-only
  (standard `trans_b:true`), so it sidesteps that. A Phi-3 MLP fuse would hit
  the same convention blocker.
- [[CHUNKED_COMPLETE_HITS_UNDRIVEN_BATCHER]] — the 5 `RequestId not found`
  teardown lines seen here (pre-existing P3, non-fatal).
- [[DECODE_BATCH_INPUT_IDS_RESIZE.md]] — same verify-cell discipline.

## Commits

- `feae70d` — fused MLP `gate_up_proj` wire-up on the LLaMA path, env-gated
  `RULLUR_FUSED_MLP=1` (default OFF, separate flag); unfused path
  byte-identical; new `FusedGateUpProj` op + `split_gate_up_kernel` (fp32/fp16)
  + CPU arm + dispatch + decomposer four-combo + loader `GateUpConcat`.
- `717fc3f` — generalized the fused-proj A/B probe infra (`FUSE_FLAG`/
  `FUSE_TAG`) so the same onstart + probe verifies either fuse.

## Cost

- Snapshot build: $0.050 (instance 42204488, 3060).
- A/B cell: $0.0198 (instance 42209537, 4090).
- Total ≈ $0.07 for the build + verify cycle. Within guardrails.

## Next

- The `RULLUR_FUSED_MLP` default stays OFF (env-gated experiment; flipping it
  is a separate operator decision, exactly like `RULLUR_FUSED_QKV` /
  `gpu_max_batch`).
- Optional perf measurement: a same-host fused-vs-unfused bench (the A/B cell
  wasn't timed — it only proved correctness). If a measurable TPOT win is
  wanted, run a timed bench cell; otherwise the ~44-launch/step reduction is
  the structural win and the default stays off.
- Follow-ons: full fused GEMM+split in one kernel (`FusedQkvProjection::forward_full`
  + an MLP analogue); Phi-3 MLP fuse (blocked by
  [[PHI3_GEMM_TRANSPOSE_CONVENTION]]); a native CUDA arm for the generic `Split`
  op (perf — it currently falls back to the CPU bridge on GPU; mamba/dbrx/mpt/
  starcoder use it; separate project).