# Swimlane: Model Path

**Owner:** Agent E
**Last Updated:** 2026-04-20
**Status:** Yellow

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
- Identified 3 tokenizer gaps for Llama-3.1 (multiple EOS tokens, EOS fallback, BOS prepend).

## In Progress

- Implementing correctness checks per the gap analysis recommendations.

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

1. **CRITICAL: No KV cache in FlashAttention.** The CUDA FlashAttention kernel does not integrate with PagedAttention/KV cache. This blocks autoregressive serving; the current path recomputes full attention each step.
2. **HIGH: F32-only CUDA kernels.** All 7 native CUDA ops are F32 only. Production throughput requires FP16/BF16.
3. **MEDIUM: Multiple EOS tokens not handled.** Llama-3.1 config has `eos_token_id: [128001, 128009]`. The serving engine only checks a single `eos_token_id: u32`.
4. **MEDIUM: Unfused RmsNorm.** Each norm site requires 2 kernel launches (RmsNorm + ElementwiseBinary(Mul)). A fused kernel would eliminate 2N+1 launches per forward pass.
5. **LOW: Llama3Model lm_head shape bug.** Allocates [hidden, vocab] with trans_b=false; should be [vocab, hidden] with trans_b=true. Non-blocking because Llama-3.1 routes through LlamaModel, not Llama3Model.
6. **LOW: BOS not auto-prepended.** Serving engine calls `encode(prompt, false)`. Chat models expect BOS.
7. **LOW: Chat template not applied by engine.** Caller must format prompts externally.

## Weight Mapping Coverage

All 9 per-layer weights + 3 top-level weights are mapped via `LlamaWeightNames`. No missing weights for LLaMA-family. Shape validation is enforced at load time with byte-level checks.

## Next 3 Tasks

1. Integrate PagedFlashAttention micro-op into the CUDA backend (unblocks autoregressive serving)
2. Implement correctness check suite per gap analysis Section 6 (tokenization, generation, stop, weight loading, end-to-end)
3. Add FP16/BF16 support to CUDA native Gemm and FlashAttention kernels

## Blocked On

- A truthful CUDA serving path for end-to-end execution validation (blocked on KV cache integration)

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
