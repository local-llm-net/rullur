# Finding: Qwen2.5 serving blocked by 3 bugs — bias ignored, bias-add never emitted, tied lm_head unhandled

## Status

**Load/serve + chat-template: CLOSED** (`428ac99` 3 blockers + `b849e26`
chat-template). **Forward correctness: still broken — moved to
[`QWEN_FORWARD_NUMERICS.md`](QWEN_FORWARD_NUMERICS.md).**

The re-verify cell (`20260626-1350-qwen25-reverify`, 4090, binary `45dea4d`
with the chat-template fix compiled in) ran the **raw-greedy `/v1/completions`
probe** (no chat template) and proved the garbage is a **forward-numerics bug,
NOT the chat template**: raw greedy output is `:numel:numel…` for trivial
prompts; correctness eval still 0/8 even with the ChatML fix active. So all four
blockers in this finding are genuinely fixed (Qwen loads + serves cleanly,
chat template now correct), but the model forward is numerically wrong — the
leading hypothesis is the GEMM `trans_b` convention mismatch (Qwen declares
weights `[in,out]`+`trans_b:false` vs LLaMA's HF-correct `[out,in]`+`trans_b:true`).
That correctness work is tracked in the new finding. See DECISIONS D031 + the
two run files.

The CLAUDE.md / `RULLUR_LLAMA_ONLY.md` framing "Gemma/Qwen are still
blocked at the loader (no codepath wired)" was **stale doc drift** — the loader
*does* dispatch Qwen (`crates/rullur-api/src/model_loader.rs`
`ModelArchitecture::Qwen => QwenModel::new(...)`) and `qwen_model.rs` /
`qwen.rs` / `qwen_loader.rs` are **real implementations** (not stubs), with
passing unit tests and a `ModelMetadata::qwen2_5_0_5b()` fixture. The codepath
was wired; it was just **not correct** for the real Qwen2.5-0.5B checkpoint.
This finding corrected that drift per the "findings must reflect HEAD" rule.

### Resolution summary

| # | Blocker | Fixed by | Verified |
|---|---|---|---|
| 1 | `has_attention_bias` hardcoded false (72 biases silently dropped) | `428ac99` | GPU (290 weights loaded) |
| 2 | decomposer never emitted `BiasAdd` (stale TODO) | `428ac99` | GPU (411-op graph) |
| 3 | tied `lm_head` unhandled ("Missing 1 weights") | `428ac99` | GPU (290==290, 0 load errors) |
| 4 | chat template fell back to LLaMA-2 for a ChatML model | `b849e26` | **pending re-verify** |

The forward's numeric correctness is **still unproven**: every quality signal
to date used `/v1/chat/completions` (chat-template-formatted), so blocker 4
masks any forward bug. `b849e26` adds `scripts/probe_raw_greedy.py` (raw
`/v1/completions`, no chat template) to make the next cell decisive.

The Qwen2.5-0.5B local fixture (`models/qwen2.5-0.5b/`) is
`Qwen2ForCausalLM`: hidden 896, 24 layers, 14 heads / 2 kv_heads (head_dim 64),
intermediate 4864, vocab 151936, **`tie_word_embeddings=true`**, silu/SwiGLU,
RMSNorm, rope_theta 1M. Its `model.safetensors` has **290 tensors**, of which
**72 are attention biases** (`q_proj.bias` [896], `k_proj.bias` [128],
`v_proj.bias` [128] × 24 layers; no `o_proj.bias`), and **no `lm_head.weight`**
(tied to `model.embed_tokens.weight`). `generate_model_config.py` maps
`Qwen2ForCausalLM → "qwen" → ModelArchitecture::Qwen` (NOT `Qwen25`).

## Bug 1 — `has_attention_bias` hardcoded `false` (silent wrong-math)

`model_loader.rs:1176` builds the Qwen graph with
`QwenModel::new(metadata.clone(), false)` and `:2120` generates weight names
with `QwenWeightNames::new(metadata.num_layers, false)`. The `false` is
`has_attention_bias`. Since **both** the graph allocation and the name list
agree on "no bias" (219 tensors / 219 names), the count check
(`model_loader.rs:~2418`) passes and the loader happily loads the 219
non-bias weights from the 290-tensor checkpoint, **silently ignoring the 72
on-disk q/k/v biases**. No crash, no error — but q/k/v projections run without
their bias → wrong attention scores → garbage output.

The `test_qwen2_5_0_5b` test (`qwen_loader.rs:229`) enshrines the false
assumption: its comment claims *"Qwen2.5-0.5B has 24 layers without attention
bias"* and asserts `!has_attention_bias` — directly contradicted by the
on-disk checkpoint (72 bias tensors). Qwen2/Qwen2.5 ship q/k/v bias in the
checkpoint regardless of the `attention_bias` config field (HF Qwen2Attention
creates q/k/v with `bias=True` unconditionally; `attention_bias` only gates
`o_proj`).

**Fix:** determine `has_attention_bias` from the checkpoint (probe the
safetensors for `model.layers.0.self_attn.q_proj.bias`), not a hardcoded
`false`. Qwen3 (also mapped to `ModelArchitecture::Qwen`) reportedly has no
bias, so per-checkpoint probing is the correct generalization (not hardcoding
`true`). Thread it through both `QwenModel::new` (graph) and
`QwenWeightNames::new` (names) via a `ModelMetadata::has_attention_bias` field
(mirroring `tie_word_embeddings`).

## Bug 2 — decomposer never emits a bias-add (silent wrong-math, stale TODO)

`qwen.rs:38-40` `decompose_attention` takes `_q_bias`/`_k_bias`/`_v_bias`
(leading `_` = **unused**) and `qwen.rs:68` has the comment
`// TODO: Add bias if present (requires ElementwiseBinary broadcast support)`.
So even if bug 1 is fixed and the bias weights are loaded into graph tensors,
the decomposer **never emits an op that consumes them** → the biases are dead
tensors → q/k/v still run without bias.

The TODO is **stale**: broadcast bias-add support now exists as the
`MicroOpType::BiasAdd { size }` op (`micro_op.rs:221`) with a full CUDA native
arm (`rullur-cuda/src/lib.rs:779` dispatch, `:2995 execute_bias_add_native`,
F32/F16/BF16) and working precedent — `bge.rs`, `gpt_neox.rs`, `bloom.rs`,
`gemma2.rs`, `mamba.rs`, `qwen2_vl.rs` all emit `BiasAdd` after their q/k/v
GEMMs.

**Fix:** mirror `bge.rs:98-155` — after each q/k/v `Gemm`, emit
`BiasAdd { size: <hidden|kv_hidden> }` with inputs `[proj, bias]` → `*_biased`,
then feed `q_biased`/`k_biased` into RoPE and `v_biased` into attention. Only
emit when the bias `Option` is `Some` (preserves the no-bias path for Qwen3).

## Bug 3 — tied `lm_head` unhandled (loud load failure)

`QwenModel::allocate_weights` (`qwen_model.rs:136-141`) allocates an `lm_head`
tensor **unconditionally** (unlike `GemmaModel::allocate_weights` at
`model_loader.rs:1194` which respects `metadata.tie_word_embeddings`), and
`QwenWeightNames` (`qwen_loader.rs:102`) emits `lm_head.weight`
unconditionally. For tied Qwen2.5-0.5B (no on-disk `lm_head.weight`), the
generic loader's zip loop (`model_loader.rs:~2460`) does
`model_weights.get("lm_head.weight")` → `None` → pushed to `missing_weights`
→ `return Err("Missing 1 required weights from model file")`. **Loud failure
at load.**

**Fix:** mirror Gemma — make `QwenModelWeights.lm_head: Option<TensorId>`
(None = tied), `QwenModel::allocate_weights(&mut builder, tie: bool)` (None
when tied), `decompose_model` uses
`weights.lm_head.unwrap_or(weights.token_embeddings)` with
`trans_b: weights.lm_head.is_none()` (tied `embed_tokens` is `[vocab, hidden]`
so the lm_head Gemm must transpose), `get_weight_tensor_ids` pushes `lm_head`
only if `Some`, and `QwenWeightNames::new(num_layers, has_attention_bias, tie)`
emits `lm_head.weight` only when `!tie`.

## Bug 4 — chat template falls back to LLaMA-2 for a ChatML model (found by the verify cell)

**Closed by `b849e26`.** With bugs 1–3 fixed, the `428ac99` verify cell
(`20260625-1558-qwen25-serve-verify`) loaded + served Qwen2.5-0.5B cleanly
(290 weights, synthetic 5/5, sharegpt 6/6, 0 errors) but the correctness eval
scored **0/8** with degenerate output (`numel LTR numel LTR ...`). The server
log showed `WARN ... Could not auto-detect chat template, using LLaMA-2 format
as fallback` on every request.

Root cause: `chat_template.rs:from_model_name` had no `qwen` arm → returned
`None` for `Qwen2.5-0.5B` → `engine/generation.rs:339` fell back to LLaMA-2
`[INST]...[/INST]` framing. Qwen2/2.5/3 are **ChatML** (`<|im_start|>system\n
...<|im_end|>`) models, so LLaMA-2 framing is out-of-distribution → degenerate
output. The correctness eval (`eval_runner.py`) hits `/v1/chat/completions`, so
it was fully subject to this; the synthetic/sharegpt bench only checks
liveness/throughput, so it passed regardless.

**Fix:** add `name_lower.contains("qwen") → ChatTemplateType::ChatML` to
`from_model_name` (+ `test_auto_detect_qwen_is_chatml`). This is a serving-path
formatting bug, **distinct from** the 3 load/serve bugs in `428ac99`.

## Correctness is still unproven — the raw-greedy probe (next cell)

Bug 4 masks any forward-numerics bug: **every quality signal to date used the
chat-template-formatted `/v1/chat/completions`**, so we cannot yet distinguish
"chat template was the only problem" from "the forward (BiasAdd / RoPE / decode)
is also wrong." `b849e26` adds `scripts/probe_raw_greedy.py` — greedy
(temperature=0) completions against `/v1/completions`, the RAW endpoint that
calls `engine.generate()` with **no chat template** (`handlers.rs:277`) — wired
into `vast_test_payload.sh`. The next verify cell (on a `b849e26` snapshot) is
then decisive:

- **Raw output coherent** ⇒ the forward is numerically correct; the garbage was
  purely the chat template. Close this finding; Qwen is the 3rd verified family.
- **Raw output also degenerate** ⇒ a Qwen forward-numerics bug remains. Open a
  new finding and bisect BiasAdd / RoPE / decode (the BiasAdd CUDA arm was never
  GPU-exercised before this — only LLaMA + Phi-3 are GPU-verified, and neither
  uses BiasAdd).

## Why this is a parity milestone

LLaMA-family + Phi-3 are the only verified CUDA families today. Qwen2.5 is
structurally near-identical to LLaMA (GQA, SwiGLU, RMSNorm, RoPE) — the only
Qwen-specific deltas are (a) attention bias and (b) the `trans_b:false` GEMM
convention (same as Phi, already verified). Once these three bugs are fixed,
Qwen2.5-0.5B should serve end-to-end → a **3rd verified model family**
directly in line with "prioritize parity/performance."

## Verification plan

1. Implement all three fixes (+ fix the stale `test_qwen2_5_0_5b` test +
   `qwen_model.rs` tests to reflect bias=true / tied for the real fixture).
2. `cargo build --release --workspace` + `cargo test --workspace` +
   `cargo clippy --workspace` on the dev host (non-CUDA crates; no nvcc here).
3. `python3 scripts/generate_model_config.py --model-path models/qwen2.5-0.5b
   --backend cuda > models/qwen2.5-0.5b/rullur_config.toml`.
4. Snapshot build (`build_snapshot.py`) for the nvcc compile, then a GPU verify
   cell on a 4090: synthetic correctness + sharegpt + the HF-logits sanity
   (greedy text should be coherent Qwen2.5 output, not garbage/repeat-loop).
5. Progress-log run file + DECISIONS; close this finding "**Closed by `<sha>`**";
   update CLAUDE.md (correct the stale "Gemma/Qwen blocked at the loader").

## Refs

- `crates/rullur-api/src/model_loader.rs:1174-1190` (Qwen graph-build arm,
  hardcoded `false`), `:2119-2126` (Qwen weight-names arm, hardcoded `false`),
  `:~2418` (count check), `:~2460` (zip + missing-weight error).
- `crates/rullur-decomposer/src/qwen_model.rs:136-141` (unconditional lm_head),
  `:99-112` (lm_head Gemm, no tied handling), `:118-149` (allocate_weights),
  `:200-235` (get_weight_tensor_ids).
- `crates/rullur-decomposer/src/qwen.rs:34-68` (decompose_attention, unused
  bias params + stale TODO), `:295-304` (call site passing q/k/v_bias).
- `crates/rullur-model-loader/src/qwen_loader.rs:67-105` (QwenWeightNames::new,
  hardcoded lm_head), `:229-234` (stale test_qwen2_5_0_5b).
- Precedent: `crates/rullur-decomposer/src/bge.rs:98-155` (BiasAdd after q/k/v),
  `crates/rullur-decomposer/src/gemma_model.rs:91-105` (tied lm_head
  `unwrap_or` + `trans_b: is_none()`), `model_loader.rs:1194` (Gemma threads
  `tie_word_embeddings` into allocate_weights).
- `crates/rullur-cuda/src/lib.rs:779,2995` (BiasAdd CUDA native arm).
- `docs/findings/RULLUR_LLAMA_ONLY.md` (the stale "blocked at the loader"
  claim this corrects).