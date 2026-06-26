# Finding: Qwen2.5 forward is numerically wrong — GEMM `trans_b` convention mismatch

## Status

**Fix implemented; GPU verification pending.** Root cause **proven locally**
(safetensors header + stdlib index-math, no GPU): Qwen declared projection
weights `[in,out]` + `trans_b:false` while HF ships `[out,in]`, so the raw-byte
loader read every weight transposed → garbage. Fixed by declaring weights
`[out,in]` + `trans_b:true` (the verified LLaMA convention) across the Qwen
decomposer (`qwen_model.rs` + `qwen.rs`, all 8 GEMMs incl. lm_head). **The same
bug + fix was extended to Phi-3** (`phi_model.rs` + `phi.rs`) — Phi declared the
identical transposed layout, so its prior "serves coherent text" was
**numerically wrong-but-coherent-looking**, never HF-verified. A snapshot +
re-verify cell covering BOTH Qwen and Phi-3 (raw-greedy probe must return
coherent English) is the remaining gate. `phi4`/`phi3_vision` share the same
latent bug but are deferred (not serveable/verifiable this cycle).

The bug was originally GPU-confirmed by run `20260626-1350-qwen25-reverify`
(4090, binary `45dea4d`): the raw-greedy `/v1/completions` probe (NO chat
template) returned `:numel:numel…` for trivial prompts ("The capital of France
is" → `:numel.onResume far…`), eval 0/8 — ruling out the chat template (fixed
`b849e26`) and proving a forward-numerics bug.

### Local proof (no GPU)

HF `model.safetensors` header for Qwen2.5-0.5B: `k_proj.weight` shape
`[128, 896]` = `[kv_hidden, hidden]` = `[out, in]` (standard `nn.Linear`).
rullur declared the tensor `[896, 128]` = `[in, out]` and raw-copied the bytes,
so a `trans_b:false` GEMM read them with the wrong stride. A 2×3 worked example:
HF reference `x@W^T = [10, 20]`; the old layout computed `[10, 11]` (scrambled);
the fix (`[out,in]`+`trans_b:true`) computes `[10, 20]` ✓.

## How we know it's the forward, not the prompt framing

The decisive evidence is the **raw-greedy probe** (`scripts/probe_raw_greedy.py`,
added in `b849e26`), which hits `/v1/completions` → `engine.generate(prompt)`
directly with **no chat template** (`handlers.rs:277`). On the `45dea4d`
snapshot (chat-template fix included, WARN gone):

| prompt (raw, temp=0) | output |
|---|---|
| `The capital of France is` | `:numel.onResume far:numel far:numel:numel…` |
| `1, 2, 3, 4, 5,` | `:numel:numelankstonesanksanks…` |
| `2 + 2 =` | `avel:numel:numel;};\n;};\nrophe…` |

A correct 0.5B base model would obviously continue "Paris" / "6, 7, 8" / "4".
The output is degenerate regardless of framing → the model forward is wrong.

## Root cause (hypothesis, code-confirmed; GPU A/B pending)

**The Qwen decomposer declares projection weights in `[in, out]` orientation and
runs the GEMM with `trans_b: false`, but HF ships the weights in `[out, in]`
orientation.** The on-disk `[out, in]` bytes are loaded into a tensor *declared*
`[in, out]` (the loader's count check passes — `hidden*kv_hidden ==
kv_hidden*hidden`), so cuBLAS reads an effectively-transposed weight → wrong
projection → garbage.

Code evidence (the LLaMA-vs-Qwen mirror image):

| | weight shape declared | `trans_b` | matches HF `[out,in]`? |
|---|---|---|---|
| **LLaMA** (verified correct) | `[kv_hidden, hidden]` = `[out, in]` (`llama_model.rs:598`, commented "`[out, in]` convention") | **`true`** | ✅ yes |
| **Qwen** (garbage) | `[hidden, kv_hidden]` = `[in, out]` (`qwen_model.rs:170-172`) | **`false`** (all 7 GEMMs, `qwen.rs`) | ❌ no — transposed |

LLaMA's `trans_b: true` over a `[out, in]` weight computes `input @ W^T`, the HF
convention. Qwen's `trans_b: false` over a weight whose *bytes* are `[out, in]`
but whose *declared shape* is `[in, out]` computes `input @ W_declared` =
`input @ (on-disk bytes reinterpreted as [in,out])` — i.e. it treats the HF
`[out, in]` matrix as if it were already `[in, out]`, which is the transpose of
what's needed.

This is the **exact convention trap already documented for Phi-3** in
`PHI3_GEMM_TRANSPOSE_CONVENTION.md` (Phi also uses `trans_b: false` for all 7
GEMMs). **Implication: Phi-3's "coherent but HF-logit-unverified" output is now
suspect** — it may be wrong-but-less-obviously, or Phi's weight layout/loader
may differ. That must be checked as part of this fix.

## Why this was latent

- **The byte-count load check cannot catch a transpose** — `[in, out]` and
  `[out, in]` have identical element counts, so the loader happily loads the
  transposed bytes (see `FAILURE_CATALOG.md` §2.2/§2.4: a count check can't see
  orientation).
- **LLaMA never hit it** — LLaMA's decomposer uses the HF convention
  (`trans_b: true` over `[out, in]`), so it was correct from the start; the bug
  is specific to the `trans_b: false` decomposers (Qwen, Phi).
- **The 3 `428ac99` load/serve blockers masked it** — until bias loading, the
  bias-add, and the tied lm_head were all fixed, Qwen couldn't produce *any*
  output to inspect. And until `b849e26`, the chat-template fallback masked it
  again. This is the **third** mask peeled off the same model
  (load → chat-template → forward-numerics).

## Bisection / fix plan (next `/dev-loop` cycle)

1. **Prove it locally first (no GPU spend).** Use the **gpuemu** GPU-less oracle
   (`gpuemu/`) to run one Qwen layer's `q_proj` both ways against an HF
   reference vector: (a) current — declared `[in,out]`, `trans_b:false`; (b)
   fixed — declared `[out,in]`, `trans_b:true` (LLaMA convention). Confirm (b)
   matches HF and (a) is the transpose.
2. **Fix options** (mirror the Phi finding's two options):
   - **Option 1 (preferred):** switch the Qwen decomposer to the LLaMA
     convention — declare weights `[out, in]` + `trans_b: true` for all 7 GEMMs.
     Re-check the fused-QKV/MLP and tied-lm_head transpose interactions
     (`decompose_model` already uses `trans_b: lm_head.is_none()` — verify that's
     still correct under the new convention).
   - **Option 2:** load-time transpose of the on-disk weights into the declared
     `[in, out]` orientation, keeping `trans_b: false`. More memory traffic at
     load; avoids touching the GEMM emission.
3. **Verify:** snapshot + a re-verify cell; gate = the **raw-greedy probe
   returns coherent English** AND correctness eval > 0/8.
4. **Check Phi-3** with the same raw-greedy probe — if Phi is also wrong, fix it
   the same way and close `PHI3_GEMM_TRANSPOSE_CONVENTION.md`.

## Refs

- `crates/rullur-decomposer/src/qwen_model.rs:170-172` (k/v weight shape
  `[hidden, kv_hidden]` = `[in, out]`), `:128-132`/`:148-153` (q/lm_head shapes).
- `crates/rullur-decomposer/src/qwen.rs` (all 7 GEMMs `trans_b: false`).
- `crates/rullur-decomposer/src/llama_model.rs:597-602` (LLaMA weight shapes
  `[out, in]`, explicitly commented), `crates/rullur-decomposer/src/llama.rs`
  (all GEMMs `trans_b: true`).
- `crates/rullur-cuda/src/lib.rs:1038-1067` (the cuBLAS Gemm trans_b semantics).
- `docs/findings/PHI3_GEMM_TRANSPOSE_CONVENTION.md` (the same trap for Phi-3).
- `docs/findings/QWEN_SERVING_BLOCKERS.md` (the 3 load/serve + 1 chat-template
  blockers, all CLOSED — this finding is the correctness successor).
- Run `20260626-1350-qwen25-reverify` (the raw-greedy probe result).
