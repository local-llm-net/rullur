# Swimlane: Benchmarks

**Owner:** Agent C
**Last Updated:** 2026-05-11
**Status:** Green-ish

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
- Created `ServingBenchmarkOutput` schema in `crates/rullur-bench/src/output_schema.rs` with:
  - `BenchmarkMetadata` (timestamp, git hash, hardware lane, GPU device, model name)
  - `LatencyPercentiles` (p50/p95/p99 for TTFT, TPOT, e2e)
  - `ScenarioResult` (per-scenario metrics including input/output tokens, throughput, error rate, GPU memory, cache hit ratio)
  - `HardwareLane` enum (DatacenterA100H100, Prosumer4090L40S, Custom)
- Created `ServingBenchmarkRunner` struct for live HTTP-based benchmarking (replaces synthetic logic).
- Schema compiles and round-trips through JSON serialization correctly.
- Wired `output_schema` module into `rullur-bench/src/lib.rs`.
- **Benchmark cleanup:** `BaselineSource` enum (`Estimated` vs `Measured`), estimated baselines clearly labeled; `RealBenchmarkRunner` with serving feature for real HTTP-based measurements. Production claims require `BaselineSource::Measured`.

## In Progress

- Defining the first stored baseline set for both hardware lanes (pending real CUDA hardware).

## Current Code-Level Blockers

- `crates/rullur-bench/src/single_model.rs:139-150` simulates prefill and decode with `sleep` and mock memory values instead of measuring a live serving path.
- `crates/rullur-bench/src/single_model.rs:180-212` still uses mock iteration helpers for prefill, decode, and end-to-end benchmarks.
- `crates/rullur-bench/src/comparison.rs` stores estimated published baselines rather than measured peer-system runs.

## Next 3 Tasks

- ~~Implement the `ServingBenchmarkRunner::run_scenario()` method~~ — DONE: `RealBenchmarkRunner` with serving feature.
- Freeze the PR and nightly model matrix for benchmarks (TinyLlama-1.1B-Chat for PR, Llama-3.1-8B-Instruct for nightly)
- Define the first stored baseline set for both hardware lanes (needs GPU validation)

## Blocked On

- Real CUDA hardware validation for measured baseline collection

## Evidence

- Output schema is defined, compiles, and round-trips correctly.
- Existing `single_model.rs` still has synthetic logic that must be replaced.
- `ServingBenchmarkRunner` provides the structural foundation for real HTTP-based measurements.

## Risks

- Reusing synthetic benchmark results as if they were production evidence
- Optimizing for only one hardware lane and missing regressions in the other

## Decisions

- Both hardware lanes are required from day 1.
- Real serving measurements are mandatory for production tracking.
- `ServingBenchmarkOutput` JSON is the canonical format for stored results.