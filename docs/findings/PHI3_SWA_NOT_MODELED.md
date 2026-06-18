# Finding: Phi-3 sliding-window attention (SWA) is not modeled — latent correctness gap for >2048-token contexts

## Status

**Open (latent, P3). NOT the Phi-3 hang** (`PHI3_INFERENCE_BROKEN.md` #3) —
confirmed by code-dive 2026-06-18. Demoted out of the hang suspect list: SWA
is a *correctness* gap, not a *hang*. Does **not** affect the verify cell
(synthetic + sharegpt prompts are ≤2048 tokens, where full-causal ≡ windowed).

## Root cause

The `MicroOpType::FlashAttention` variant (`crates/rullur-micro-ops/src/micro_op.rs:73-79`)
has **no `sliding_window` field** — only `num_heads, head_dim, seq_len, causal,
num_kv_heads`. SWA is therefore **fundamentally unexpressible** in the current
op set: no model (Phi-3, Gemma-2, Mistral-SWA) can request a sliding window.

The Phi decomposer (`crates/rullur-decomposer/src/phi.rs:131-137`) emits plain
`FlashAttention { causal: true, ... }` with no window. The live kernel
(`attention_helpers.cu` flattened-GQA, prefill `flattened_attention_gqa_fp32`
/ decode `flattened_attention_decode_gqa_*`) walks the **full** `kv_seq_len`
with only a causal mask — there is no window clamp anywhere in the dispatch
or the kernel.

## Effect

- Phi-3-mini-4k has `sliding_window=2047` (config.json) over a 4096 context.
- For **seq_len ≤ 2048**: full-causal attention == SWA attention (the window
  covers the whole sequence) → **outputs are correct**. This is why the verify
  cell (short prompts) is unaffected.
- For **2048 < seq_len ≤ 4096**: rullur attends to the full causal range
  instead of the last 2047 tokens → **wrong logits** vs HF Phi-3. Diverges
  from reference; long-context generation is incorrect.

## What's expected to ship the fix

1. Add a `sliding_window: Option<usize>` field to `MicroOpType::FlashAttention`
   (`micro_op.rs:73`) — and decide whether the FP8/BF16/v2/FA3 siblings get it
   too (they're dead on the live path today, but keep the schema consistent).
2. Phi decomposer (`phi.rs:131`) reads `metadata.sliding_window` and passes it.
3. The flattened-GQA kernels (`attention_helpers.cu`) clamp `kv_pos` to
   `max(0, q_pos - window + 1)` when `window.is_some()` (causal path already
   computes `causal_limit`; add a window floor symmetrically).
4. Wire other SWA models (Gemma-2, Mistral variants) the same way once their
   loaders exist.

Out of v1 scope (verify cell uses short prompts); file for the long-context
parity work in E4+.

## Reproduction / verification

No GPU needed — this is a code-confirmed structural gap:
```
grep -n "FlashAttention {" crates/rullur-micro-ops/src/micro_op.rs   # no window field
sed -n '126,141p'    crates/rullur-decomposer/src/phi.rs             # causal:true, no window
```
A future correctness cell would compare rullur vs HF logits on a >2048-token
Phi-3 prompt and expect divergence until the fix lands.

## Commits

* Discovered against HEAD `368db93` (2026-06-18 code-dive).
* Related: `PHI3_INFERENCE_BROKEN.md` #2 (hang suspects — SWA demoted here),
  `RULLUR_LLAMA_ONLY.md`.