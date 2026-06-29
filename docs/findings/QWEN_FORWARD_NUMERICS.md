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

## Update (2026-06-27): 2nd bug narrowed to the RoPE CONVENTION

The `trans_b` fix (`59d1920`) was verified correct but insufficient (run
`20260626-2129`: output moved from `:numel` gap-tokens → real-but-incoherent
vocab; D033). Local investigation of the remaining bug found a **strong,
specific lead: rullur's RoPE uses the interleaved (GPT-J/NeoX) convention, but
HF Qwen2 uses rotate_half.**

Evidence (code, no GPU):
- `rope_kernel.cu:66-87` rotates **adjacent pairs** `(2j, 2j+1)` with
  `y0=x0·cos−x1·sin; y1=x0·sin+x1·cos`. `precompute_rope_cache_fp32:157` indexes
  `cos[dim_pair]` for pair `j` — internally consistent interleaved RoPE.
- HF Qwen2/LLaMA `rotate_half` rotates element `j` with `j+head_dim/2` using
  `freq[j]`. **Different rotation**; rullur pairs `(2j,2j+1)`, HF pairs
  `(j, j+32)`.
- **No loader permutes q/k weights** to reconcile the two (grep: no
  `permute`/`interleave` in the loaders). llama.cpp-style models permute q/k at
  load to use interleaved kernels; rullur does not.
- **Why LLaMA "works" anyway:** no run ever did a **strict HF-logit compare** —
  every "verified" claim (incl. TinyLlama) is synthetic 5/5 liveness +
  coherent-*looking* text. A wrong-but-self-consistent RoPE can still yield
  fluent text on a 1.1B model; Qwen2.5-0.5B (smaller, q/k bias, different
  weights) tips it into visible garbage. This is the G2 "strict HF-logit parity
  never executed" gap biting.

**Decisive test authored (no GPU spend, runs on a cheap CPU cell):**
`gpuemu/diff_qwen_forward.py` — loads the real Qwen weights and runs the full
forward TWICE (RoPE `halves` vs `interleaved`), greedy-decodes each, and prints
the decoded text. If `halves` is coherent and `interleaved` is garbage, the RoPE
convention IS the bug. `gpuemu/gpuemu_qwen_forward_onstart.sh` drives it.

**If confirmed, the fix is one of:** (a) a `rotate_half` RoPE kernel variant
(emit it for Qwen/LLaMA-HF models), or (b) permute q/k weights at load to the
interleaved layout (llama.cpp-style). Option (a) also retroactively fixes
LLaMA's latent HF-parity gap; option (b) is per-model. Decision pending.

## Update (2026-06-27, run 20260627-2033): rotate_half fix is correct but STILL a 3rd bug

The rotate_half RoPE fix (`430bc57`) was GPU-verified and the result is
SURPRISING: Qwen raw-greedy output CHANGED (kernel took effect) but is STILL
garbage (`/\n\n /)!!!! 性的 billionaires consulate`), not the predicted " Paris".

This is a genuine contradiction, carefully checked:
- numpy rotate_half forward → " Paris. It is the largest city in Europe…" (re-confirmed).
- the new CUDA kernel provably equals HF rotate_half (index-for-index port,
  head_dim=64, theta=1e6: max|kernel−ref|=0.0; cache unchanged + consistent).
- the live binary running that kernel → garbage.

The FIRST prefill token is wrong (`/` ≠ ` Paris`), so the bug is in the prefill
path — not decode. Since the numpy oracle replicates the full prefill op-by-op
(RmsNorm, Gemm, BiasAdd, RoPE, GQA attention, SwiGLU MLP) and gets " Paris", the
bug must be in how one of those ops is **executed on GPU** vs numpy.

### Update (2026-06-29): layout hypothesis REFUTED $0 locally (uv venv)

D035's leading hypothesis — that the live forward applies RoPE to a tensor
LAYOUT the numpy oracle doesn't capture (numpy reshapes to `[seq, heads,
head_dim]`, so it's blind to a layout bug) — was tested with a
**layout-faithful oracle** (`gpuemu/diff_qwen_layout.py`): applies RoPE to the
flat `[seq, hidden]` buffer using the kernel's EXACT index formula
(`base_idx = ((b*seq+s)*num_heads + head)*head_dim`), no reshape.

Result (Qwen2.5-0.5B, "The capital of France is", 8 greedy steps):
- `reshape_halves` (D034 control): **" Paris. It is the largest city in"**
- `flat_halves` (kernel-exact index): **" Paris. It is the largest city in"** (identical)
- `flat_interleaved`: " 1000000" (garbage, as before)

**The flat index math is identical to the reshaped rotate_half. Layout is NOT
the 3rd bug.** The kernel's `base_idx = ((b*seq+s)*num_heads+head)*head_dim`
equals `(b*seq+s)*hidden + head*head_dim` since `hidden = num_heads*head_dim` —
the same contiguous `[batch,seq,hidden]` layout the GEMM produces.

### FOUND (2026-06-29, on-device dump, run 20260629-130004): the 3rd bug is RmsNorm weight silently dropped

The on-device activation dump (`RULLUR_DUMP_ACTIVATIONS=1`, binary `24f0e81`,
4090, $0.06) dumped 40 ops' L2 norms for the first forward. The first diverging
op was **RmsNorm (idx=1)**: live norm = 126.66 vs numpy reference ~16.8 (for
seq=18). The live norm matched the **unweighted** RmsNorm output (126.996
predicted for seq=18 — `sqrt(seq*hidden)`), not the correct weighted output
(~16.8).

**Root cause:** the Qwen decomposer (`qwen.rs:303`) emits `RmsNorm` (the
**unweighted** op, contract: 1 input `[input]`, weight applied separately via
`ElementwiseBinary(Mul)`) but passes **2 inputs** `[input, weight]`. The CUDA
dispatch (`execute_rmsnorm_native`, lib.rs:1448) correctly implements the
unweighted contract — it reads only `op.inputs[0]` and calls
`launch_rmsnorm_unweighted_fp32`, **silently ignoring the weight buffer**.

LLaMA never hit this because it uses the correct LLaMA pattern: `RmsNorm` with
1 input + separate `ElementwiseBinary(Mul)` with the weight (`llama.rs:780-799`).
The Qwen decomposer passed the weight directly to `RmsNorm` instead.

**Fix:** switch the Qwen decomposer from `RmsNorm` to `RmsNormWeighted` (the
fused op, contract: 2 inputs `[input, weight]`, `micro_op.rs:230-234`). The
CUDA dispatch (`execute_rmsnorm_weighted_native`, lib.rs:1500) correctly reads
both inputs and applies the weight. This mirrors what the LLaMA fusion pass
collapses to.
