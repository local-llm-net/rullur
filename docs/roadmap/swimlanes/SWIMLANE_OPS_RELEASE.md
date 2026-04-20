# Swimlane: Ops and Release

**Owner:** Agent G
**Last Updated:** 2026-04-19
**Status:** Yellow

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

## In Progress

- Defining the minimum release gate for the first production slice.

## Next 3 Tasks

- Define PR, nightly, and release CI responsibilities
- Define the required metrics, probes, and release artifacts
- Define the release checklist for the single-node CUDA slice

## Blocked On

- Compat, benchmark, and model-path definitions to finalize the release gate

## Evidence

- Security and server-related components exist in the codebase, but release criteria and CI lane boundaries are not yet the source of truth.

## Risks

- Shipping a technically working CUDA path without release instrumentation
- Letting release criteria drift because they are not written down in one place

## Decisions

- Release hardening begins before feature-complete parity work.
