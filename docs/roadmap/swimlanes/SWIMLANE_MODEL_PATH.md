# Swimlane: Model Path

**Owner:** Agent E
**Last Updated:** 2026-05-11
**Status:** Green

## Objective

Harden one truthful LLaMA-family production slice end to end, including model loading, tokenizer assumptions, graph construction, execution, and serving correctness.

## In Scope

- LLaMA-family first
- PR smoke model selection
- Nightly stronger model selection
- Tokenizer, weight mapping, and graph-build correctness for the supported slice
- Correctness checks for generation and serving

## Out of Scope

- Broad architecture expansion before the first slice is stable
- Multimodal or embedding model production work
- Marketing claims about broad architecture support

## Completed This Period

- Locked the v1 production slice to LLaMA-family first.
- Completed full gap analysis of LLaMA-family forward path (see `docs/roadmap/swimlanes/MODEL_PATH_GAP_ANALYSIS.md`).
- Verified that both candidate models (TinyLlama, Llama-3.1-8B) map through `ModelArchitecture::Llama` and are correctly handled by the existing graph-build and weight-loading paths.
- Identified all 7 micro-op types in the LLaMA forward path and confirmed CUDA native coverage for all 7 (F32 only).
- **Resolved tokenizer gaps for Llama-3.1:** multi-EOS support, BOS auto-prepend, and LLaMA-3 chat template.
- **Multi-EOS from tokenizer:** `eos_token_id` resolves from tokenizer special tokens (`<|end_of_text|>`, `<|eot_id|>`, `</s>`), `additional_eos_token_ids` populated from `<|eot_id|>` and similar tokens. `ServableModel::eos_token_ids()` returns `Vec<u32>` instead of single `u32`.
- **BOS auto-prepend:** `bos_token_id` resolved from tokenizer; `prepend_bos` auto-enabled for models with a BOS token.
- **LLaMA-3/3.1 chat template:** `ChatTemplateType::Llama3` with `<|begin_of_text|>`, `<|start_header_id|>`, `<|end_header_id|>`, `<|eot_id|>` tokens, auto-detected from model names containing "llama-3" or "llama3".
- **Structured output wired to inference:** API `build_constraint()` maps `regex`/`json_schema` fields to `ConstraintType`; serving `step()` applies logit masking via `StructuredGenerator`.
- **Added config-parsing correctness tests:** `test_from_hf_config_tinyllama` and `test_from_hf_config_llama3_1` verify `ModelMetadata::from_hf_config` correctly extracts architecture, layer counts, vocab size, and EOS token ID (including array-form `eos_token_id: [128001, 128009]`). `test_detect_architecture_llama_variants` confirms `LlamaForCausalLM` and `SmolLM2ForCausalLM` both map to `ModelArchitecture::Llama`.

## In Progress

- Implementing correctness checks per the gap analysis recommendations.
  - ~~Config parsing checks (T1, T3)~~ — DONE: `from_hf_config` tests for TinyLlama and Llama-3.1.
  - Tokenization checks (T4-T6), generation checks (G1-G6), stop behavior checks (S1-S6), weight loading (W1-W6), end-to-end (E1-E5) — pending model weights or GPU hardware.

## Model Candidates (Verified)

- PR smoke lane: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
  - Architecture: `LlamaForCausalLM` -> `ModelArchitecture::Llama`
  - 22 layers, hidden=2048, kv_heads=4, vocab=32000, rope_theta=10000
  - tie_word_embeddings=true (lm_head shares embed_tokens)
  - EOS=2 (`</s>`), correctly found by fallback
- Nightly lane: `meta-llama/Llama-3.1-8B-Instruct`
  - Architecture: `LlamaForCausalLM` -> `ModelArchitecture::Llama`
  - 32 layers, hidden=4096, kv_heads=8, vocab=128256, rope_theta=500000
  - tie_word_embeddings=false (separate lm_head)
  - EOS=[128001, 128009] from config.json; fallback `</s>` would return wrong ID=2

## Forward Path Micro-Ops (7 types, all have native CUDA F32)

1. `EmbeddingLookup` -- CUDA native
2. `RmsNorm` -- CUDA native (unweighted; scale is separate ElementwiseBinary(Mul))
3. `Gemm` -- CUDA native (via cuBLAS)
4. `RoPE` -- CUDA native
5. `FlashAttention` -- CUDA native (GQA supported)
6. `Swiglu` -- CUDA native
7. `ElementwiseBinary(Add/Mul)` -- CUDA native

Per layer: 16 ops. Top-level: 4 ops. Total for TinyLlama: 356 ops. Total for Llama-3.1-8B: 516 ops.

## Blocking Gaps (from gap analysis)

1. ~~**CRITICAL: No KV cache in FlashAttention.**~~ **RESOLVED:** CudaKVCache wired into CudaBackend with GPU-resident per-layer buffers, append kernel for prefill, decode kernel for autoregressive generation. GPU KV cache lifecycle wired into serving (per-request reset, per-pass counter reset).
2. **HIGH: F32-only CUDA kernels.** All 7 native CUDA ops are F32 only. Production throughput requires FP16/BF16. Partially resolved: Gemm covers FP16/BF16; `RmsNormWeighted` and `RoPE` now dtype-dispatch to BF16 kernels (Ampere+).
3. ~~**MEDIUM: Multiple EOS tokens not handled.**~~ **RESOLVED:** `ServableModel::eos_token_ids()` returns `Vec<u32>`; tokenizer special tokens (`<|end_of_text|>`, `<|eot_id|>`, `</s>`) are resolved correctly.
4. ~~**MEDIUM: Unfused RmsNorm.**~~ **RESOLVED:** `RmsNormWeighted` micro-op + fusion pass collapses RmsNorm + ElementwiseBinary(Mul) into a single kernel launch.
5. **LOW: Llama3Model lm_head shape bug.** Allocates [hidden, vocab] with trans_b=false; should be [vocab, hidden] with trans_b=true. Non-blocking because Llama-3.1 routes through LlamaModel, not Llama3Model.
6. ~~**LOW: BOS not auto-prepended.**~~ **RESOLVED:** `bos_token_id` resolved from tokenizer; `prepend_bos` auto-enabled when BOS token detected.
7. ~~**LOW: Chat template not applied by engine.**~~ **RESOLVED:** `ChatTemplateType::Llama3` auto-detected and applied for llama-3/llama3 model names.

## Weight Mapping Coverage

All 9 per-layer weights + 3 top-level weights are mapped via `LlamaWeightNames`. No missing weights for LLaMA-family. Shape validation is enforced at load time with byte-level checks.

## Next 3 Tasks

1. ~~Integrate PagedFlashAttention micro-op into the CUDA backend~~ — DONE: CudaKVCache with append/decode kernels wired into serving.
2. Implement correctness check suite per gap analysis Section 6 (tokenization, generation, stop, weight loading, end-to-end)
3. ~~Add FP16/BF16 support to CUDA native Gemm and FlashAttention kernels~~ — DONE for Gemm; BF16 `RmsNormWeighted` and `RoPE` done; remaining activation/elementwise/embedding/layernorm kernels still F32-only.

## Blocked On

- Real CUDA hardware validation for end-to-end correctness (fallback count = 0 experiment).

## Evidence

- The current codebase contains real model-loading and graph-building paths, but the production slice must be narrowed and hardened before claiming support.
- The current graph-building and weight-mapping path already narrows the supported production slice to a LLaMA-family subset, which matches the chosen v1 focus.
- Full gap analysis is documented in `docs/roadmap/swimlanes/MODEL_PATH_GAP_ANALYSIS.md`.
- All 7 LLaMA forward-path micro-ops have native CUDA F32 implementations; the gap is KV cache integration and FP16/BF16, not missing ops.

## Risks

- Trying to support too many architectures at once
- Relying on narrow unit tests instead of end-to-end correctness evidence
- Llama-3.1 EOS token handling bug in manual config path (not from_hf_directory)

## Decisions

- LLaMA-family is the only production model family until the first slice is release-ready.
- Both candidate models route through `LlamaModel` (not `Llama3Model`) due to `LlamaForCausalLM` architecture detection.
- `ModelArchitecture::Llama3` is effectively dead code for standard HuggingFace models and should be cleaned up or given versioned detection logic.
