# Swimlane: CUDA Runtime

**Owner:** Agent D
**Last Updated:** 2026-04-20
**Status:** Yellow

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

## In Progress

- Replacing the remaining temporary CPU-execution bridge on the LLaMA hot path.

## Current Code-Level Blockers

- The native attention implementation is correctness-first and has not yet been exercised on real CUDA hardware in this environment.
- F32-only kernels block production throughput — FP16/BF16 support needed.
- RoPE only supports `rotary_dim == head_dim` (no partial rotation).
- Unfused RmsNorm requires 2N+1 extra kernel launches per forward pass.

## Next 3 Tasks

- Run the first end-to-end CUDA-backed model-load and serving experiment with fallback counts captured
- Verify decode-path attention correctness for `q_seq_len=1, kv_seq_len>1` on real CUDA hardware
- Replace the correctness-first attention kernel with a performance-oriented kernel after correctness evidence is in place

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