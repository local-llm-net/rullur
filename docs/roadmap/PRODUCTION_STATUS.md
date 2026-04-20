# Production Status

**Date:** 2026-04-19
**Overall Status:** Yellow
**Coordinator:** Production execution lead
**Review Cadence:** Daily status updates, Friday milestone review

## This Week's Review

- Created the living production plan doc set for single-node CUDA execution.
- Set the production target to a narrow, truthful slice instead of broad parity claims.
- Defined two benchmark lanes from day 1: `A100/H100` and `4090/L40S`.
- Kept multi-node as a gated phase-2 activity.
- Added the first live API compatibility harness in `crates/rullur-api/tests/compat_live_test.rs`.
- Patched the session-backed engine path to derive backend information from the real session instead of hardcoding CPU.
- Made placeholder mode explicit opt-in in the CLI and standalone server.
- Made direct CUDA backend selection fail truthfully instead of pretending the core `Backend` integration exists.
- Added a temporary CUDA `Backend` bridge in `rullur-cuda` with real CUDA buffers/copies and CPU reference execution fallback for micro-ops.
- Re-enabled direct `BackendSelection::Cuda` creation through the new bridge and added env-driven CUDA capability detection.
- Added the first native CUDA micro-op subset for the LLaMA path: `EmbeddingLookup`, `ElementwiseBinary(Add/Mul)`, and `Swiglu`.
- Added native CUDA `Gemm` using cuBLAS and native unweighted `RmsNorm` matching current micro-op semantics.
- Added native CUDA `RoPE` for the current flattened LLaMA path, including cache reuse and `start_pos` offset handling.
- Added a correctness-first native CUDA attention path for the current flattened LLaMA layout with GQA and asymmetric `q_seq`/`kv_seq` support.

## Decisions

- `single-node CUDA` is the immediate production target.
- Both datacenter and prosumer/server GPU lanes are first-class benchmark targets.
- Multi-node remains design-only until the single-node CUDA release gate is green.
- Weekly Friday review is the steering cadence.

## Top Risks

- Existing documentation overstates readiness and parity, which can mislead execution.
- The current serve path still is not end-to-end CUDA-backed, even though the session path no longer hardcodes CPU.
- Current benchmark infrastructure contains synthetic logic and estimated baselines.
- Structured generation exists in multiple implementations and needs consolidation.
- The current CUDA bridge uses CPU execution for micro-ops, so it is not valid for performance benchmarking.

## Benchmark Summary

- Real production benchmark corpus: not yet active
- Stored hardware-lane baselines: not yet active
- Benchmark policy: use real serving measurements only for production tracking

## Swimlane Status

| Swimlane | Status | Summary |
|----------|--------|---------|
| Truth Baseline | Green | Production plan created and v1 scope frozen |
| API Compat | Yellow | Initial live-server Rust harness added; upstream case expansion still pending |
| Benchmarks | Yellow | Corpus defined, real harness not yet implemented |
| CUDA Runtime | Yellow | Session-backed engine preserves actual backend; the current LLaMA hot path now has native CUDA implementations, but the new attention path is correctness-first and not yet validated on real CUDA hardware |
| Model Path | Yellow | LLaMA-family slice selected, correctness lane not yet hardened |
| Structured Output | Yellow | Canonical implementation not yet selected and wired |
| Ops and Release | Yellow | CI split and release gates not yet implemented |
| Multi-Node Readiness | Yellow | Gated design lane only |

## Next Week Commitments

- Expand the API compatibility harness from the initial live-server smoke suite to mirrored upstream cases.
- Freeze the benchmark corpus and output schema in the benchmark swimlane.
- Run the first real CUDA end-to-end correctness experiment and capture fallback counts from the supported LLaMA slice.
- Define the LLaMA-family PR and nightly model matrix.

## Update Template

When updating this file daily, keep the following sections current:

- `Date`
- `Overall Status`
- `This Week's Review`
- `Decisions`
- `Top Risks`
- `Benchmark Summary`
- `Swimlane Status`
- `Next Week Commitments`
