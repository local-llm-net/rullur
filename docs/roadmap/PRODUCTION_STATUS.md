# Production Status

**Date:** 2026-05-11
**Overall Status:** Yellow-Green
**Coordinator:** Production execution lead
**Review Cadence:** Daily status updates, Friday milestone review

## This Week's Review

- **(2026-06-25) Qwen2.5-0.5B loads + serves on CUDA — 3rd family at the loader (correctness pending).** The stale "Gemma/Qwen blocked at the loader" claim was doc drift; the Qwen codepath was always wired, just wrong for the real checkpoint. 3 load/serve blockers fixed by `428ac99` (q/k/v bias loaded via a `ModelMetadata::has_attention_bias` checkpoint probe; `BiasAdd` emitted in the decomposer; tied `lm_head` handled like Gemma), GPU-verified (run `20260625-1558-qwen25-serve-verify`, 4090: 290/290 weights, synthetic 5/5 + sharegpt 6/6, 0 errors). Correctness **not yet verified** — a 4th blocker (chat-template detector had no `qwen` arm → LLaMA-2 `[INST]` fallback for a ChatML model) made the eval garbage; fixed by `b849e26` + a raw `/v1/completions` no-template probe (`probe_raw_greedy.py`). A re-verify cell on a `b849e26` snapshot is the gate for "3rd verified family." See `docs/findings/QWEN_SERVING_BLOCKERS.md` + DECISIONS D031.
- **F16 RoPE dispatch wired.** Reuses the existing `launch_rope_fp16` kernel and `precompute_rope_cache_fp16_launch` cache. `execute_rope_native` now covers F32, F16, and BF16 via dtype branching.
- **BF16 dispatch for `RmsNormWeighted` and `RoPE`.** `execute_rmsnorm_weighted_native` and `execute_rope_native` now branch on input dtype and route to `launch_bf16_rmsnorm` / `launch_bf16_rope` (Ampere+ guarded by SM80 check) without introducing new micro-op variants — the dtype lives on the buffer shape, mirroring the cuBLAS Gemm pattern. Added a new `precompute_rope_cache_bf16` kernel and `precompute_rope_cache_bf16_launch` FFI so `RoPECache::new` can produce a BF16 cos/sin cache. Updates the "F32 only" Known Limitation to reflect partial BF16 coverage on the LLaMA hot path.
- **Added `RmsNormWeighted` fused micro-op + compiler pass.** New `MicroOpType::RmsNormWeighted { eps, hidden_size }` (inputs `[input, weight]`); a fusion-detection pass collapses the LLaMA-decomposer pattern `RmsNorm → ElementwiseBinary(Mul)` into the single op. CUDA dispatches via the already-present `launch_rmsnorm_fp32` (weighted) kernel; CPU implements via `rms_norm_weighted_f32`. Eliminates the 2N+1 RmsNorm kernel launches per forward pass on backends that adopt it. Compiler pass tested (3 new tests in `passes::fusion_detection::tests`).
- **Extended ElementwiseBinary to Sub/Div in CUDA.** `launch_elementwise_binary_fp32` now handles op_type 0..3 (Add/Mul/Sub/Div); dispatch in CUDA backend covers all four `BinaryOp` variants. Removes the silent fallthrough that was silently hitting the CPU bridge.
- **Wired GPU KV cache lifecycle into serving:** added `Backend::begin_forward_pass()` and `Backend::reset_request_state(request_id)` (default no-ops). `CudaBackend` overrides both to (a) reset `attn_layer_counter` per pass instead of relying on modular wrap-around, and (b) clear the GPU KV cache when the active request changes. `SessionBackedModel::forward` and `forward_decode` call both at entry. v1 single-request constraint is now explicit: a `warn!` fires when the request_id alternates with stale cached tokens. Marked the host-side `decode_with_kv_cache()` path as legacy/non-CUDA only.
- **Added warm-path CUDA kernels:** `Silu`, `Gelu`, `Relu`, `BiasAdd` now have native CUDA dispatch (kernels in `fused_kernels.cu`, FFI in `ffi.rs`, dispatch in `lib.rs:execute_micro_op_native`). Unblocks Gemma/GPT-J/Mamba/Qwen2-VL/StarCoder/BLOOM/InternVL/ViT warm paths. `LayerNorm` and `Geglu` confirmed already wired (status doc was stale). Fixed `c_float`/`c_void` import gap in `ffi.rs` so `cargo check -p rullur-cuda --features cuda` now passes on macOS.
- **BF16/F16 Swiglu and Geglu kernels.** Added `swiglu_fp16/bf16` and `geglu_fp16/bf16` kernels, FFI, and dispatch. Completes warm-path activation half-precision coverage.
- **Partial-rotation RoPE.** Extended `rope_forward_fp32/fp16` and `bf16_rope_kernel` to accept `rotary_dim`, with cache precomputation sized by `rotary_dim/2`. Removed `rotary_dim == head_dim` hard-error. Enables GPT-NeoX, Phi, and other models.
- **BF16/F16 ElementwiseBinary and LayerNorm kernels.** Added `elementwise_binary_fp16/bf16` and `layernorm_kernel_fp16/bf16` in `fused_kernels.cu`, FFI, and dtype-dispatch. All warm-path native ops except EmbeddingLookup now have half-precision dispatch.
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
- **Added LLaMA-3/3.1 chat template:** ChatTemplateType::Llama3 with <|begin_of_text|>, <think>, <think>, <|eot_id|> tokens, auto-detected from model names containing "llama-3" or "llama3".
- **Wired stop sequences through serving path:** API `stop` strings are tokenized via the engine tokenizer, passed through `GenerationRequest` -> `GenerationParams` -> `ServingEngine`, and checked after every generated token in all step variants (standard, continuous, chunked, speculative). `StopReason::StopSequence` correctly maps to `finish_reason="stop"`.
- **Fixed clippy warnings and added config-parsing tests:** Resolved unused-import warnings across rullur-api, rullur-executor, rullur-distributed, and rullur-cpu (cross-platform conditional imports). Added `test_from_hf_config_*` tests in `rullur-model-loader/src/metadata/mod.rs` verifying TinyLlama and Llama-3.1 config parsing, plus architecture detection tests.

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
- GPU KV cache lifecycle is now wired to serving (per-request reset, per-pass counter reset) but is single-active-request only; continuous batching with the GPU cache is intentionally out of v1 scope and emits a runtime warning if attempted.
- ~~All compute kernels are F32-only except Gemm~~ — RESOLVED: `RmsNormWeighted`, `RoPE`, `Swiglu`, `Geglu`, `Silu`, `Gelu`, `Relu`, `BiasAdd`, `ElementwiseBinary`, and `LayerNorm` all dtype-dispatch to F16/BF16. Only `EmbeddingLookup` remains F32-only (U32 token IDs).

## Benchmark Summary

- Real production benchmark corpus: not yet active (needs GPU hardware)
- Stored hardware-lane baselines: not yet active
- Benchmark policy: use real serving measurements only for production tracking
- Estimated baselines clearly labeled as reference-only in BaselineSource::Estimated

## Swimlane Status

| Swimlane | Status | Summary |
|----------|--------|---------|
| Truth Baseline | Green | Production plan created and v1 scope frozen |
| API Compat | Yellow->Green-ish | Live-server harness; structured generation fully wired; LLaMA-3 template added; stop sequences wired through serving path |
| Benchmarks | Green-ish | Real measurement infrastructure complete; estimated baselines labeled; needs GPU validation |
| CUDA Runtime | Yellow->Green-ish | All 8 LLaMA hot-path micro-ops native; KV cache kernels; FP16/BF16 Gemm with tensor cores; needs hardware validation |
| Model Path | Green | Multi-EOS from tokenizer; BOS auto-prepend; LLaMA-3 chat template; structured output wired to inference; config-parsing correctness tests added |
| Structured Output | Green | Canonical implementation; logit masking applied in step(); build_constraint() called in handlers |
| Ops and Release | Yellow->Green-ish | CI workflows; /health/ready endpoint; GPU cache usage in /metrics; clippy clean; needs GPU runners |
| Multi-Node Readiness | Yellow | Gated design lane only |

## Next Week Commitments

- Run first real CUDA end-to-end correctness experiment with fallback count = 0 (now unblocked: GPU KV cache lifecycle is wired into serving).
- Validate structured generation: send regex/json_schema constraints and verify output conformance.
- Set up self-hosted GPU CI runner (nightly lane activation).
- ~~Freeze initial compat smoke suite for PR and nightly lanes.~~ — DONE.
- ~~Design per-session GPU KV cache slot allocation (gates continuous batching beyond v1).~~ — DONE: slot allocator + offset cache pointers + step loop release.
- ~~F16 RmsNorm kernel.~~ — DONE.
- ~~BF16/F16 for activation kernels (Swiglu/Geglu/Silu/Gelu/Relu/BiasAdd).~~ — DONE.
- ~~Partial-rotation RoPE.~~ — DONE.
- ~~BF16/F16 for ElementwiseBinary and LayerNorm.~~ — DONE.
