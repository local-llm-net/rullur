# Multi-Node Readiness

**Owner:** Agent H
**Last Updated:** 2026-04-19
**Status:** Yellow

## Objective

Prepare a concrete, implementation-ready plan for multi-node execution without pulling focus from the single-node CUDA production gate.

## Phase Boundary

This document is for design, validation criteria, and prerequisites only. Multi-node implementation work does not start until the single-node CUDA release gate is complete.

## Assumptions

- NCCL is the primary communication path for CUDA multi-GPU and multi-node work.
- Tensor parallelism is prioritized before pipeline parallelism.
- Single-node correctness and benchmark instrumentation must be trustworthy first.
- Multi-node benchmarks must be built from the same frozen corpus used in the single-node benchmark harness.

## In Scope

- Define the entry criteria for phase 2
- Define topology assumptions and supported deployment shapes
- Define benchmark methodology for multi-node
- Define observability, failure handling, and operational requirements
- Define the minimum viable tensor-parallel rollout plan

## Out of Scope

- Shipping multi-node runtime code before the single-node gate is complete
- Broad distributed backend parity work
- Pipeline-parallel productization in the first multi-node release

## Entry Criteria

- Single-node CUDA release gate is green
- NCCL path has been selected and documented as primary
- Single-node performance counters are stable on both hardware lanes
- Release and observability foundations exist for single-node

## Initial Rollout Sequence

1. Single-node multi-GPU tensor parallelism on one host
2. Small-cluster NCCL validation with one supported topology
3. Expand benchmark and failure injection coverage
4. Consider pipeline parallelism only after tensor-parallel correctness and observability are stable

## Next 3 Tasks

- Define supported cluster topologies for the first multi-node milestone
- Define multi-node benchmark success criteria and stored outputs
- Define operational failure cases that must be observable before rollout

## Risks

- Building distributed features on top of untrustworthy single-node metrics
- Pursuing multiple communication backends before the primary NCCL path is stable
- Allowing pipeline-parallel work to distract from the tensor-parallel critical path

## Evidence

- Current distributed code and docs exist, but execution remains gated behind the single-node CUDA release plan.
