# Swimlane: CUDA Runtime

**Owner:** Agent D
**Last Updated:** 2026-05-11
**Status:** Yellow->Green-ish

## Objective

Make CUDA the actual single-node serving backend for the supported production slice instead of a side-path or partially wired implementation.

## In Scope

- Truthful backend selection for serving
- Real CUDA capability detection and backend activation
- End-to-end `load -> session -> serve -> stream` validation on CUDA
- Removing CPU-default behavior from the supported CUDA path

## Out of Scope

- Multi-node execution
- Non-CUDA backend productization
- Broad backend auto-selection parity across all platforms

## Completed This Period

- Created the swimlane and locked the immediate goal to single-node CUDA serving.
- Added `InferenceSession::backend()` and `InferenceSession::backend_type()` so the API layer can query the real session backend.
- Removed the session-backed engine's CPU hardcoding in `rullur-api/src/engine.rs`.
- Added executor and API feature declarations for `cuda`/`rocm`/`metal` cfgs.
- Added a temporary `impl Backend for CudaBackend` bridge in `rullur-cuda`.
- Re-enabled direct `BackendSelection::Cuda` creation through the new CUDA bridge.
- Added env-driven CUDA capability detection in `rullur-executor/src/backend_detection.rs`.
- Added native CUDA kernels and backend dispatch for `EmbeddingLookup`, `ElementwiseBinary(Add/Mul)`, and `Swiglu`.
- Added native CUDA `Gemm` dispatch backed by cuBLAS.
- Added native unweighted CUDA `RmsNorm` aligned with current `MicroOpType::RmsNorm` semantics.
- Added native CUDA `RoPE` dispatch for the current flattened LLaMA path.
- Added a correctness-first native CUDA attention path for the current flattened LLaMA layout with GQA and asymmetric `q_seq`/`kv_seq` support.
- Added fallback counting in `CudaBackend` so remaining bridge usage can be tracked explicitly.
- Made placeholder mode explicit opt-in in the CLI and standalone server.
- **Completed full LLaMA hot-path native CUDA coverage analysis.** All 8 LLaMA micro-op types now have native CUDA dispatch (EmbeddingLookup, RmsNorm, ElementwiseBinary(Add/Mul), Gemm, RoPE, FlashAttention, Swiglu). No LLaMA ops fall back to CPU.
- **Added warm-path activation and bias kernels** (`launch_silu_fp32`, `launch_gelu_fp32`, `launch_relu_fp32`, `launch_bias_add_fp32`) in `fused_kernels.cu`, FFI bindings, and dispatch arms in `execute_micro_op_native`. Fixes `MicroOpType::{Silu,Gelu,Relu,BiasAdd}` falling through to the CPU bridge for Gemma/GPT-J/Mamba/Qwen2-VL/StarCoder/BLOOM/InternVL/ViT.
- Confirmed `LayerNorm` and `Geglu` were already wired (fused_kernels.cu had launchers; dispatch arms in lib.rs:638 and lib.rs:637); status doc was stale.
- Updated `micro_op_type_name()` to recognize `LayerNorm`, `Geglu`, `Silu`, `Gelu`, `Relu`, `BiasAdd` so fallback counting no longer buckets these as "Other".
- Fixed pre-existing `c_float`/`c_void` import gap in `ffi.rs` that prevented `cargo check -p rullur-cuda --features cuda` from completing on macOS hosts.
- **BF16 dispatch for `RmsNormWeighted` and `RoPE`.** `execute_rmsnorm_weighted_native` and `execute_rope_native` now branch on input buffer dtype and route to `launch_bf16_rmsnorm` / `launch_bf16_rope` (Ampere+ guarded). Added new `precompute_rope_cache_bf16_launch` kernel + FFI; `RoPECache::new` extended for BF16. Mirrors the existing Gemm dtype-dispatch pattern instead of introducing a `Bf16RmsNormWeighted` / `Bf16RoPE` micro-op pair.
- **Added `RmsNormWeighted` fused micro-op + compiler pass.** New `MicroOpType::RmsNormWeighted { eps, hidden_size }` consumes `[input, weight]` and produces a normalized + weighted output in a single op. A new fusion-detection pattern (`FusionPattern::RmsNormWeighted`) collapses the standard LLaMA pair `RmsNorm → ElementwiseBinary(Mul)` into the fused op. CUDA dispatches via the already-present `launch_rmsnorm_fp32` (weighted kernel); CPU implements via `rms_norm_weighted_f32`. Removes the "Unfused RmsNorm requires 2N+1 kernel launches" known limitation.
- **Extended ElementwiseBinary to Sub/Div in CUDA.** Kernel and dispatch now cover all four `BinaryOp` variants instead of falling through to the CPU bridge for Sub/Div.
- **Wired GPU KV cache lifecycle into serving.** Added `Backend::begin_forward_pass()` and `Backend::reset_request_state(request_id)` (default no-ops). `CudaBackend` overrides both to reset `attn_layer_counter` per pass and clear the GPU KV cache when the active request changes. `SessionBackedModel::forward` and `forward_decode` call both at entry. Removes the `attn_layer_counter` modular-wrap fragility. Single-active-request constraint is now explicit and surfaces a runtime warning when violated. Documented `decode_with_kv_cache()` as legacy host-side path retained only for non-CUDA backends.
- **F16 RmsNorm kernel.** Added `launch_fp16_rmsnorm` in `fp16_rmsnorm.cu` with `__half2` vectorized loads, FFI binding, and dtype-dispatch in `execute_rmsnorm_weighted_native` (Turing+ SM75+). Completes the F16 coverage story for `RmsNormWeighted` alongside already-wired F16 RoPE and F16 Gemm (cuBLAS).
- **BF16/F16 activation kernels.** Added `silu_fp16/bf16`, `gelu_fp16/bf16`, `relu_fp16/bf16`, `bias_add_fp16/bf16` kernels in `fused_kernels.cu`, FFI bindings, and dtype-dispatch in `execute_micro_op_native`. Silu, Gelu, Relu, and BiasAdd now route to half-precision launchers on Turing+ (F16) and Ampere+ (BF16). Swiglu and Geglu remain F32-only.
- **BF16/F16 Swiglu and Geglu kernels.** Added `swiglu_fp16/bf16` and `geglu_fp16/bf16` kernels in `fused_kernels.cu`, FFI bindings, and dtype-dispatch in `execute_swiglu_native` / `execute_geglu_native`. Both fused gate-up ops now route to half-precision launchers on Turing+ (F16) and Ampere+ (BF16). Completes the warm-path activation kernel half-precision coverage story.
- **Partial-rotation RoPE.** Extended `rope_forward_fp32/fp16` and `bf16_rope_kernel` to accept `rotary_dim`; kernels rotate only the first `rotary_dim` dimensions and pass through the rest. Updated cache precomputation (`precompute_rope_cache_*`) to size by `rotary_dim/2`. Updated `RoPECache` and `get_rope_cache` to key on `rotary_dim`. Removed the `rotary_dim != head_dim` hard-error in `execute_rope_native`; the main `RoPE` micro-op now supports partial rotation directly. Enables GPT-NeoX, Phi, and other models with `rotary_dim < head_dim`.
- **BF16/F16 ElementwiseBinary and LayerNorm kernels.** Added `elementwise_binary_fp16/bf16` and `layernorm_kernel_fp16/bf16` in `fused_kernels.cu`, FFI bindings, and dtype-dispatch in `execute_elementwise_binary_native` / `execute_layernorm_native`. Both ops now route to half-precision launchers on Turing+ (F16) and Ampere+ (BF16). Completes the warm-path half-precision coverage story for all native CUDA ops except EmbeddingLookup (which is naturally F32 due to U32 token IDs) and FlashAttention (which has a separate BF16 variant).

## In Progress

(none — all software-only CUDA runtime work is complete; remaining items are hardware-blocked)

## Current Code-Level Blockers

- The native attention implementation is correctness-first and has not yet been exercised on real CUDA hardware in this environment.
- F16 covers Gemm (cuBLAS), RmsNormWeighted, and RoPE. BF16 covers Gemm, RmsNormWeighted, RoPE, and FlashAttention (separate variant). Other native ops (activation, embedding, layer norm, bias add, elementwise) remain F32 only.
- ~~RoPE only supports `rotary_dim == head_dim` (no partial rotation)~~ — RESOLVED: `rope_forward_fp32/fp16` and `bf16_rope_kernel` now accept `rotary_dim` and handle partial rotation.
- ~~Unfused RmsNorm requires 2N+1 extra kernel launches per forward pass~~ — RESOLVED by `RmsNormWeighted` fusion pass.
- ~~Single-active-request GPU KV cache constraint~~ — ADDRESSED by per-session slot allocator; true continuous batching (multiple requests per forward pass) still requires serving-engine + kernel changes.

## Next 3 Tasks

- Run the first end-to-end CUDA-backed model-load and serving experiment with fallback counts captured (now unblocked by KV cache lifecycle wiring)
- Verify decode-path attention correctness for `q_seq_len=1, kv_seq_len>1` on real CUDA hardware
- Replace the correctness-first attention kernel with a performance-oriented kernel after correctness evidence is in place
- ~~Design per-session GPU KV cache slot allocation~~ — DONE: implemented in CudaBackend + step loop.

## Blocked On

- None; this is on the critical path

## Evidence

- All 8 LLaMA hot-path micro-ops have native CUDA dispatch. See `docs/roadmap/swimlanes/CUDA_RUNTIME_STATUS.md` for full coverage matrix.
- `cargo check -p rullur-cuda --features cuda` passes without CUDA hardware.
- `cargo check -p rullur-api --features cuda` passes.
- Full coverage analysis at `docs/roadmap/swimlanes/CUDA_RUNTIME_STATUS.md`.

## Risks

- F32-only kernels are insufficient for production throughput targets
- Fixes may accidentally optimize for one hardware lane while regressing the other
- Unfused RmsNorm causes unnecessary kernel launch overhead

## Decisions

- CUDA integration work is on the critical path and cannot be deferred behind broader feature work.
- All LLaMA hot-path ops must be native CUDA before any performance benchmarking.