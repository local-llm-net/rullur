# Swimlane: Ops and Release

**Owner:** Agent G
**Last Updated:** 2026-05-11
**Status:** Yellow->Green-ish

## Objective

Create the release, CI, observability, and deployment gates required to call the single-node CUDA slice production-candidate.

## In Scope

- CI split for PR, nightly, and release lanes
- Metrics and observability requirements
- Readiness and liveness requirements
- Packaging and release checklist
- Security defaults that apply to the supported slice

## Out of Scope

- Multi-node deployment tooling before the phase-2 gate opens
- Cloud-specific packaging for every target environment
- Broad non-CUDA backend release support

## Completed This Period

- Created the swimlane and defined the release-hardening scope.
- Created `docs/roadmap/swimlanes/CI_TOPOLOGY.md` defining PR, nightly, and release CI lanes with runner requirements and gating rules.
- Created `docs/roadmap/swimlanes/RELEASE_CHECKLIST.md` with step-by-step validation for all 7 release gate criteria.
- Created `docs/roadmap/swimlanes/METRICS_REQUIREMENTS.md` defining required server metrics, health/readiness probes, benchmark output schema, and Prometheus integration.
- **Completed CI workflows:** PR lane (15min, cargo fmt/clippy/check/test), Nightly lane (self-hosted GPU), Release lane (manual dispatch).
- **Added production ops endpoints:** `/health/ready` distinguishes "server up" from "model loaded"; `/metrics` returns actual GPU cache usage via Prometheus metrics registry.
- **Benchmark cleanup:** `BaselineSource` enum distinguishes estimated vs measured baselines; `RealBenchmarkRunner` with serving feature for real HTTP-based measurements.

## In Progress

- CI workflows exist but need GPU runners for nightly/release lane activation.
- ~~Freezing the initial compat smoke suite for PR and nightly lanes.~~ — DONE: documented in SWIMLANE_API_COMPAT.md; PR lane passes cleanly; 1 pre-existing executor test fixed (Turboquant threshold).

## Next 3 Tasks

- ~~Create `.github/workflows/pr.yml`~~ — DONE
- ~~Create `.github/workflows/nightly.yml`~~ — DONE (placeholder; needs self-hosted GPU runners)
- ~~Create `.github/workflows/release.yml`~~ — DONE (manual dispatch)
- Set up self-hosted GPU CI runner (nightly lane activation)
- Freeze initial compat smoke suite for PR and nightly lanes

## Blocked On

- Self-hosted GPU runners to activate nightly/release lanes
- Real CUDA hardware validation for end-to-end serving correctness

## Evidence

- CI topology document defines three lanes: PR (15min, no GPU), Nightly (60min, both GPU lanes), Release (120min, both GPU lanes).
- Release checklist covers all 7 gate criteria from the production plan.
- Metrics requirements define TTFT, TPOT, throughput, error rate, GPU memory, and cache hit ratio as required metrics.

## Risks

- Shipping a technically working CUDA path without release instrumentation
- Letting release criteria drift because they are not written down in one place

## Decisions

- Release hardening begins before feature-complete parity work.
- PR lane must not require GPU hardware — most contributors don't have CUDA GPUs.
- Both GPU lanes are required from day 1 for nightly and release.