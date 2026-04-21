# Production Status

**Date:** 2026-04-21
**Overall Status:** Yellow-Green
**Coordinator:** Production execution lead
**Review Cadence:** Daily status updates, Friday milestone review

## This Week's Review

- Completed KV cache integration: CudaKVCache wired into CudaBackend with GPU-resident per-layer buffers, append kernel for prefill, decode kernel for autoregressive generation.
- Completed FP16/BF16 Gemm dispatch: cublasHgemm for FP16, cublasGemmEx for BF16 (SM80+), mixed-precision paths with SM version gating.
- Completed CI workflows: PR lane (15min, cargo fmt/clippy/check/test), Nightly lane (self-hosted GPU), Release lane (manual dispatch).
- Completed benchmark cleanup: BaselineSource enum, estimated baselines labeled, RealBenchmarkRunner with serving feature.
- Completed model path hardening: Multi-EOS, BOS, ConstraintType wired through API.
- **Wired structured generation into inference:** handlers.rs now calls build_constraint(), serving_engine step() applies logit masking via StructuredGenerator. structured_gen.rs deprecated.
- **Populated multi-EOS and BOS from model config:** eos_token_id resolves from tokenizer special tokens (<|end_of_text|>, <|eot_id|>, </s>), additional_eos_token_ids populated, bos_token_id resolved, prepend_bos auto-enabled for models with BOS token.
- **Enabled tensor-core GEMM:** cublasSetMathMode(CUBLAS_TENSOR_OP_MATH) for Ampere+, CUBLAS_GEMM_DEFAULT_TENSOR_OP for FP16/BF16 paths.
- **Added production ops endpoints:** /health/ready distinguishes "server up" from "model loaded", /metrics returns actual GPU cache usage.
- **Fixed streaming infrastructure:** vocab_size configurable in StreamConfig, kv_cache_memory populated from actual cache, streaming text detokenization via tokenizer, StreamingGeneratorBuilder supports with_tokenizer() and with_vocab_size().
- **Added LLaMA-3/3.1 chat template:** ChatTemplateType::Llama3 with <|begin_of_text|>, <|start_header_id|>, <|end_header_id|>, <|eot_id|> tokens, auto-detected from model names containing "llama-3" or "llama3".

## Decisions

- `single-node CUDA` is the immediate production target.
- Both datacenter and prosumer/server GPU lanes are first-class benchmark targets.
- Multi-node remains design-only until the single-node CUDA release gate is green.
- Weekly Friday review is the steering cadence.
- `structured_generation.rs` is the canonical constrained-generation implementation for production.
- Multi-EOS support: `ServableModel::eos_token_ids()` returns `Vec<u32>` instead of single `u32`.
- Structured output fully wired: API request → build_constraint() → SamplingParams → GenerationParams → step() applies logit masking.
- KV cache is GPU-resident: CudaKVCache holds per-layer CudaBuffer<f32>, append/decode kernels avoid host round-trips.
- Estimated baselines are reference-only; production claims must use `RealBenchmarkRunner` (serving feature) or `BaselineSource::Measured`.
- Llama-3.1 EOS tokens resolved from tokenizer: <|end_of_text|> (128001), <|eot_id|> (128009).
- BOS auto-prepend enabled when BOS token detected from tokenizer.

## Top Risks

- KV cache integration needs real hardware validation (correctness + fallback count = 0).
- No GPU CI runners yet; nightly/release lanes are placeholders.
- GPU KV cache is wired at CudaBackend level but not yet connected to the session-based serving path (CudaBackend.create_kv_cache is never called from engine.rs).
- All compute kernels are F32-only except Gemm (FP16/BF16/BF16→F32 supported via cuBLAS).

## Benchmark Summary

- Real production benchmark corpus: not yet active (needs GPU hardware)
- Stored hardware-lane baselines: not yet active
- Benchmark policy: use real serving measurements only for production tracking
- Estimated baselines clearly labeled as reference-only in BaselineSource::Estimated

## Swimlane Status

| Swimlane | Status | Summary |
|----------|--------|---------|
| Truth Baseline | Green | Production plan created and v1 scope frozen |
| API Compat | Yellow->Green-ish | Live-server harness; structured generation fully wired; LLaMA-3 template added |
| Benchmarks | Green-ish | Real measurement infrastructure complete; estimated baselines labeled; needs GPU validation |
| CUDA Runtime | Yellow->Green-ish | All 8 LLaMA hot-path micro-ops native; KV cache kernels; FP16/BF16 Gemm with tensor cores; needs hardware validation |
| Model Path | Green | Multi-EOS from tokenizer; BOS auto-prepend; LLaMA-3 chat template; structured output wired to inference |
| Structured Output | Green | Canonical implementation; logit masking applied in step(); build_constraint() called in handlers |
| Ops and Release | Yellow->Green-ish | CI workflows; /health/ready endpoint; GPU cache usage in /metrics; needs GPU runners |
| Multi-Node Readiness | Yellow | Gated design lane only |

## Next Week Commitments

- Wire CudaBackend.create_kv_cache() into SessionBackedModel serving path (eliminate host round-trips).
- Run first real CUDA end-to-end correctness experiment with fallback count = 0.
- Validate structured generation: send regex/json_schema constraints and verify output conformance.
- Set up self-hosted GPU CI runner (nightly lane activation).
- Freeze initial compat smoke suite for PR and nightly lanes.