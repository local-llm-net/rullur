# Swimlane: CUDA Runtime

**Owner:** Agent D
**Last Updated:** 2026-04-19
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
- Removed the session-backed engine's CPU hardcoding in `rullur-api/src/engine.rs` and mapped the real `BackendType` back to `BackendSelection`.
- Added executor and API feature declarations so `cuda`/`rocm`/`metal` cfgs are at least declared consistently.
- Added a temporary `impl Backend for CudaBackend` bridge in `rullur-cuda`.
- Re-enabled direct `BackendSelection::Cuda` creation through the new CUDA bridge.
- Added env-driven CUDA capability detection in `rullur-executor/src/backend_detection.rs`.
- Added native CUDA kernels and backend dispatch for `EmbeddingLookup`, `ElementwiseBinary(Add/Mul)`, and `Swiglu`.
- Added native CUDA `Gemm` dispatch backed by cuBLAS.
- Added native unweighted CUDA `RmsNorm` aligned with current `MicroOpType::RmsNorm` semantics.
- Added native CUDA `RoPE` dispatch for the current flattened LLaMA path, reusing the existing kernel with cached cos/sin tables and `start_pos` cache offset.
- Added a correctness-first native CUDA attention path for the current flattened LLaMA layout with GQA and asymmetric `q_seq`/`kv_seq` support.
- Added fallback counting in `CudaBackend` so remaining bridge usage can be tracked explicitly.
- Made placeholder mode explicit opt-in in the CLI and standalone server.

## In Progress

- Replacing the remaining temporary CPU-execution bridge on the LLaMA hot path after the first native subset landed.

## Current Code-Level Blockers

- The current native attention implementation is correctness-first and has not yet been exercised on a real CUDA box in this environment.
- This bridge can unlock correctness-oriented bring-up, but it is not acceptable for performance measurement or production claims.
- The current native subset now covers the current LLaMA forward surface, but runtime evidence on real CUDA hardware is still required.

## Next 3 Tasks

- Run the first end-to-end CUDA-backed model-load and serving experiment with fallback counts captured
- Verify decode-path attention correctness for `q_seq_len=1, kv_seq_len>1` on real CUDA hardware
- Replace the correctness-first attention kernel with a performance-oriented kernel after correctness evidence is in place
- Run the first end-to-end CUDA-backed model-load and serving experiment on the bridge path for correctness only
- Measure and document which ops still fall back to CPU so the native CUDA critical path is explicit

## Blocked On

- None; this is on the critical path

## Evidence

- CUDA primitives and kernels exist in `rullur-cuda`, but the current production path is not yet a truthful CUDA-first serving path.
- The session-backed engine now derives its backend from the actual session instead of forcing CPU.
- Placeholder mode now requires explicit opt-in via `--allow-placeholder` in both `rullur-server` and `rullur serve`.
- `cargo test -p rullur-api --test compat_live_test --no-run` and `cargo build -p rullur-cli` both pass after this change.
- `cargo check -p rullur-api --features cuda` now passes in an environment without CUDA installed because the build script skips kernel compilation and the Rust-side CUDA integration compiles.
- The temporary CUDA bridge uses real CUDA buffers and copies, but it currently warns that micro-op execution still falls back to the CPU reference backend.
- Native CUDA backend dispatch now exists for `EmbeddingLookup`, `ElementwiseBinary(Add/Mul)`, `Swiglu`, `Gemm`, unweighted `RmsNorm`, the current flattened LLaMA `RoPE` path, and a correctness-first flattened attention/GQA path.

## Risks

- CUDA code exists without end-to-end serving integration
- Backend autodetection remains incomplete
- Fixes may accidentally optimize for one hardware lane while regressing the other

## Decisions

- CUDA integration work is on the critical path and cannot be deferred behind broader feature work.
