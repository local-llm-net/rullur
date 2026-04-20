# Swimlane: Benchmarks

**Owner:** Agent C
**Last Updated:** 2026-04-19
**Status:** Yellow

## Objective

Build the real benchmark and eval harness that will measure progress from this point forward across both supported GPU hardware lanes.

## In Scope

- Real serving benchmarks only
- Stored JSON outputs for repeatable baseline comparison
- Frozen benchmark corpus for PR and nightly use
- Tiny eval or perplexity drift checks for the supported slice
- Benchmark runs on `A100/H100` and `4090/L40S`

## Out of Scope

- Synthetic sleep-based benchmark logic as a source of production truth
- Estimated competitor baselines as release evidence
- Broad architecture benchmark coverage before the first LLaMA-family slice is stable

## Completed This Period

- Defined the two hardware lanes and the benchmark policy.
- Froze the initial benchmark scenario list in the master production plan.

## In Progress

- Converting benchmark requirements into a concrete harness plan.

## Current Code-Level Blockers

- `crates/rullur-bench/src/single_model.rs:139-150` simulates prefill and decode with `sleep` and mock memory values instead of measuring a live serving path.
- `crates/rullur-bench/src/single_model.rs:180-212` still uses mock iteration helpers for prefill, decode, and end-to-end benchmarks.
- `crates/rullur-bench/src/comparison.rs` stores estimated published baselines rather than measured peer-system runs, which is useful for context but not for release evidence.

## Next 3 Tasks

- Define the output schema for real serving benchmark results
- Freeze the PR and nightly model matrix for benchmarks
- Define the first stored baseline set for both hardware lanes

## Blocked On

- A live CUDA serving path and supported model slice

## Evidence

- Existing benchmark infrastructure exists in `rullur-bench`, but production tracking must move to real serving measurements.
- Current benchmark code contains synthetic prefill/decode/end-to-end logic and mock memory accounting, so it cannot be used as the source of truth for production progress.

## Risks

- Reusing synthetic benchmark results as if they were production evidence
- Optimizing for only one hardware lane and missing regressions in the other

## Decisions

- Both hardware lanes are required from day 1.
- Real serving measurements are mandatory for production tracking.
