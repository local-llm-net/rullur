# Finding: Phi-3 uses a different GEMM transpose convention than LLaMA (`trans_b:false` everywhere) — blocks the trivial "verbatim-fill" fused-QKV follow-on; intersects #2 (HF-logit unverified)

## Status

**RESOLVED — it was a real numerics bug; fix implemented, GPU verify pending.**
The "which convention is correct vs HF" question is now answered definitively
(see [[QWEN_FORWARD_NUMERICS]]): Phi's `trans_b:false` over `[in,out]`-declared
weights read HF's `[out,in]` weights **transposed → numerically wrong**. Phi-3's
prior "serves coherent text" was wrong-but-coherent-looking, never HF-verified —
the same bug just proven on Qwen (whose raw-greedy output was outright garbage).
**Fixed** by declaring Phi weights `[out,in]` + `trans_b:true` (the LLaMA
convention) in `phi_model.rs` + `phi.rs`; the fused `qkv_proj`/`gate_up_proj`
loader needs **no change** (its byte-slices along the output dim already produce
`[out,in]` sub-matrices). Awaiting the same snapshot + re-verify cell as Qwen
(raw-greedy probe must return coherent English). The fused-QKV follow-on is now
unblocked — under `trans_b:true` the fused Phi path matches the LLaMA fuse.

---

### Original framing (retained for history)

**Open** — design-blocked, not a crash. The #18 follow-on "Phi-3 fused-QKV
path" was assumed (in the #18 plan + `FUSED_QKV_PROJ_WIREUP.md` follow-ons +
CLAUDE.md) to be a **trivial verbatim fill** (qkv_proj is already fused on
disk → stop splitting at load + emit the fused graph, "no concat"). That
assumption is **wrong**: a verbatim fill produces wrong Q/K/V and the
same-instance A/B would diverge from char 0. The follow-on needs a
**load-time transpose** (to keep Phi's convention) OR a prior fix of Phi's
convention + HF re-verify. Resolving the "which convention is correct vs HF"
half is the existing [[PHI3_INFERENCE_BROKEN]] #2 (HF-logit unverified).

## What the code does (verified on HEAD `1e51ca5`)

- **LLaMA** (`crates/rullur-decomposer/src/llama.rs:45` and every LLaMA GEMM):
  `trans_b: true`, weight `[out, in]` → `input @ W^T` = **standard linear**
  (the HF `F.linear(x, W)` convention). #18's fused arm
  (`decompose_attention_fused`, `e80c7e3`) mirrors this — verified correct.
- **Phi-3** (`crates/rullur-decomposer/src/phi.rs:57,77,95,150,188,206,235`
  — ALL 7 GEMMs: Q, K, V, o_proj, gate, up, down): `trans_b: false`, weight
  `[out, in]` → `input @ W` = the **transposed** linear relative to HF. The
  per-slice q/k/v are square (Phi is MHA, `test_phi_not_gqa` at `phi.rs:393`:
  `num_kv_heads == num_heads == 32`, `head_dim = 3072/32 = 96`,
  `kv_hidden == hidden == 3072`), so `trans_b:false` is dimension-valid per
  slice and Phi serves end-to-end (run `20260618-2100-phi3-vocabfix-verify`,
  599 output tokens, 0 reshape errors) — coherent text, but HF-logit parity
  is **unverified** (#2).

## Why the fused-QKV follow-on is NOT a verbatim fill

The on-disk `qkv_proj` is `[fused_dim, hidden] = [9216, 3072]` (Q rows then K
then V; offsets confirmed at `model_loader.rs:2580-2599`, sliced verbatim
into q/k/v via `PhiSrc::Slice` at `model_loader.rs:1751-1770`). Two fused
options, both non-trivial:

1. **Match Phi's `trans_b:false`** (keep the current convention, whatever its
   HF-correctness): the fused GEMM `input[m,3072] @ qkv_proj[9216,3072]` is a
   **dimension mismatch** (3072 ≠ 9216). Must **transpose** the on-disk
   `qkv_proj` at load time into `[hidden, fused_dim] = [3072, 9216]`, then
   `trans_b:false` gives `input @ W = [m, 9216]`. This is real work (a
   load-time transpose of a 9216×3072 F32 tensor per layer), not a verbatim
   fill. `FusedQKVProj` then splits `[m,9216]` into q/k/v (each `[m,3072]`),
   matching the unfused `input @ W_slice` results → same-instance A/B
   byte-identical (modulo FP-noise), no false "wiring bug."
2. **Switch Phi to `trans_b:true`** (LLaMA/HF convention): the fused arm
   becomes the LLaMA-style verbatim fill — but this **changes every Phi
   projection's result** (all 7 GEMMs), so it requires an HF-logit re-verify
   to know whether it's a fix or a regression. That is the #2 effort. The
   fused path would then be trivial, but only AFTER #2 is resolved.

Either way the follow-on is gated on a design decision + (for option 2) the
#2 HF-logit compare. It is **not** the trivial post-#18 win the plan assumed.

## Scope note

The convention mismatch is **global to Phi** (all 7 GEMMs), not just QKV.
If option 2 is chosen (switch to `trans_b:true`), it's a Phi-wide change.
Whether Phi's current `trans_b:false` is even correct vs HF is exactly the
demoted #2 question — coherent generation suggests it is internally
consistent (not grossly transposed-wrong), but bit-exact HF parity is
unverified. **Do not assume `trans_b:false` is a bug** — it may be correct
given an `[in,out]` on-disk layout the loader reconciles; resolving that
needs the HF-logit cell.

## What was done

- A worktree fork (task #21) attempted the verbatim-fill implementation per
  the #18 plan's follow-on note, **read the code, found this mismatch, and
  stopped without shipping code** (per its "report blockers, don't ship
  guesses" directive). No code changed; no GPU cell burned. This finding
  records what it found so the next attempt starts from the right premise.

## Refs

- [[PHI3_INFERENCE_BROKEN.md]] — #2 (HF-logit unverified); the
  `vocab_size`-from-graph fix (`bfb0555`) is a separate, closed issue.
- [[FUSED_QKV_PROJ_WIREUP.md]] — #18 (LLaMA fused-QKV, Closed by `e80c7e3`);
  its follow-on note "Phi-3 fused path (already-fused on disk, no concat)"
  is the assumption this finding corrects.
- `crates/rullur-decomposer/src/phi.rs:57,77,95,150,188,206,235` —
  `trans_b:false` (all Phi GEMMs).
- `crates/rullur-decomposer/src/llama.rs:45` — `trans_b:true` (LLaMA).
- `crates/rullur-api/src/model_loader.rs:1751-1770,2580-2599` — `PhiSrc::Slice`
  + the qkv_proj `[9216,3072]` offsets.

## Commits

- None (finding only; code unchanged).

## Next

- Decide option 1 (load-time transpose, keeps Phi convention, no #2 needed)
  vs option 2 (switch Phi to `trans_b:true` + HF re-verify, the #2 effort).
  Option 1 is the lower-risk increment (no convention change, no HF verify)
  and still delivers the ~44-launch/step fuse win; option 2 is the cleaner
  end state but expands scope into #2. Recommend option 1 as the next fused
  increment, with option 2 tracked under #2.