# Single-Node CUDA Production Plan

**Last Updated:** 2026-04-19
**Review Cadence:** Weekly Friday review
**Source of Truth:** This document is the active execution plan for production work. Historical roadmap documents remain for context, but execution, sequencing, and status should be tracked through this plan and its linked swimlanes.

## Objective

Ship a truthful, benchmarked, production-candidate `single-node CUDA` serving slice for Rullur before beginning multi-node implementation.

This production slice targets two hardware lanes in parallel:
- `A100/H100` datacenter lane
- `4090/L40S` prosumer/server lane

## Scope

### In Scope for v1

- Single-node serving only
- CUDA as the primary production backend
- LLaMA-family models first
- OpenAI-compatible core endpoints
- Real benchmark and compatibility harnesses
- Useful structured-output subset
- Release and operations hardening

### Explicitly Out of Scope for v1

- Multi-node serving or distributed execution
- Broad architecture parity claims
- Multimodal production support
- Production embeddings service
- Non-CUDA backend parity

## Success Metrics

- CUDA is the actual serving backend for the supported slice
- One LLaMA-family model serves correctly over HTTP on CUDA
- No placeholder behavior on production endpoints for the supported slice
- Core compat suite is green for `/v1/models`, `/v1/completions`, `/v1/chat/completions`, and SSE streaming
- Benchmark outputs are real, repeatable, and stored for both hardware lanes
- One structured-output subset is real and tested
- CI, metrics, readiness, and packaging gates are operational

## Supported Now

- Rust workspace with modular inference, API, executor, CUDA, and distributed crates
- Unit-test-heavy codebase with meaningful subsystem coverage
- OpenAI- and vLLM-shaped HTTP routes in the API server
- Early CUDA kernels and runtime primitives available in `rullur-cuda`

## Experimental

- CUDA end-to-end serving integration
- Paged attention, scheduling, and advanced structured generation behavior
- Distributed and tensor-parallel implementations
- Broad architecture support beyond the narrow production slice

## Future

- Multi-node tensor parallelism via NCCL
- Additional model families after the LLaMA-family slice is stable
- Multimodal and embedding production work
- Non-CUDA backend productization

## Execution Rules

- Each parallel agent owns one swimlane document and updates it at the end of every session.
- `docs/roadmap/PRODUCTION_STATUS.md` is updated daily by the coordinator.
- This master plan changes only when scope, milestones, or dependencies change.
- No multi-node implementation work starts until the single-node CUDA gate is green.
- No benchmark claim is accepted unless it comes from the real benchmark harness, not synthetic sleeps or estimated baselines.

## Epics

| Epic | Weeks | Goal | Deliverables | Depends On |
|------|-------|------|--------------|------------|
| E0 | 1-2 | Truth baseline | Support matrix, production slice definition, doc reset | None |
| E1 | 1-4 | API compat harness | Black-box live-server compat suite | E0 |
| E2 | 1-4 | Benchmark harness | Real serving benchmark runner, JSON outputs, frozen corpus | E0 |
| E3 | 2-6 | CUDA runtime integration | Truthful backend selection, capability detection, end-to-end CUDA serve path | E0 |
| E4 | 3-7 | LLaMA production slice | One LLaMA-family small model running correctly on CUDA | E3 |
| E5 | 6-9 | Structured output slice | Regex, JSON subset, single-tool path wired into serving | E1, E4 |
| E6 | 6-10 | Ops and release | CI split, metrics, probes, packaging, release checklist | E1, E2, E4 |
| E7 | 9-12 | Multi-node readiness | NCCL-first design and rollout plan | E4, E6 |

## Swimlanes

| Swimlane | Owner | Goal | Document |
|----------|-------|------|----------|
| Truth Baseline | Agent A | Define the real supported production slice | `docs/roadmap/PRODUCTION_PLAN_SINGLE_NODE_CUDA.md` |
| API Compat | Agent B | Mirror selected vLLM/SGLang black-box tests | `docs/roadmap/swimlanes/SWIMLANE_API_COMPAT.md` |
| Benchmarks | Agent C | Replace synthetic serving benchmarks with real ones | `docs/roadmap/swimlanes/SWIMLANE_BENCHMARKS.md` |
| CUDA Runtime | Agent D | Make serving truly CUDA-backed | `docs/roadmap/swimlanes/SWIMLANE_CUDA_RUNTIME.md` |
| Model Path | Agent E | Harden one LLaMA-family production slice | `docs/roadmap/swimlanes/SWIMLANE_MODEL_PATH.md` |
| Structured Output | Agent F | Consolidate and wire constrained generation | `docs/roadmap/swimlanes/SWIMLANE_STRUCTURED_OUTPUT.md` |
| Ops and Release | Agent G | CI, metrics, packaging, release gates | `docs/roadmap/swimlanes/SWIMLANE_OPS_RELEASE.md` |
| Multi-Node Readiness | Agent H | Prepare phase 2 without blocking v1 | `docs/roadmap/MULTI_NODE_READINESS.md` |

## Dependency Graph

1. `E0 -> E1, E2, E3`
2. `E3 -> E4`
3. `E1 + E4 -> E5`
4. `E1 + E2 + E4 -> E6`
5. `E4 + E6 -> E7`
6. Multi-node execution stays gated until the single-node CUDA release gate is complete.

## 12-Week Milestones

| Week | Milestone |
|------|-----------|
| 1 | Create living plan docs, publish truthful support matrix, freeze v1 scope |
| 2 | Scaffold compat suite and benchmark harness, define model and hardware matrix |
| 3 | Make backend selection and detection truthful, isolate placeholder production behavior |
| 4 | Run one small LLaMA-family model through the internal CUDA path |
| 5 | Run live HTTP CUDA serve path for core endpoints |
| 6 | Produce first real benchmark outputs on both hardware lanes |
| 7 | Get compat smoke suite green on the supported slice |
| 8 | Land regex path and first JSON subset path |
| 9 | Land single-tool-call path and structured-output conformance set |
| 10 | Finish metrics, probes, rate limiting, packaging, and CI split |
| 11 | Single-node CUDA release candidate on `A100/H100` |
| 12 | Single-node CUDA release candidate on `4090/L40S`; approve multi-node readiness plan |

## Hardware Lanes

### Datacenter Lane

- Hardware: `A100/H100`
- Purpose: primary performance and feature-completeness lane
- Goal: performance reference and production throughput target

### Prosumer/Server Lane

- Hardware: `4090/L40S`
- Purpose: deployability and cost-efficiency lane
- Goal: catch regressions that only appear outside the datacenter lane

## Benchmark Corpus

- `128 in / 32 out`
- `512 in / 128 out`
- `4k in / 32 out`
- Prefix-heavy repeated prompt workload
- Streaming chat workload
- Structured-output workload

### Required Metrics

- TTFT `p50/p95/p99`
- TPOT `p50/p95/p99`
- Requests per second
- Input tokens per second
- Output tokens per second
- Error rate
- GPU memory
- Prefix-cache hit ratio when available

## Model Matrix

- PR lane: `TinyLlama/TinyLlama-1.1B-Chat-v1.0`
- Nightly lane: `meta-llama/Llama-3.1-8B-Instruct`
- Expansion gate: do not add `Mistral` or `Qwen` until the first LLaMA-family slice is stable

These initial model selections are provisional until the model-path swimlane confirms licensing, tokenizer compatibility, cache availability, and load-path assumptions.

## Week 1 Commitments

| Agent | Week 1 Tasks |
|-------|--------------|
| A | Define `supported now / experimental / future`, document production slice, and identify superseded docs |
| B | Select exact upstream black-box compat cases for core HTTP endpoints and SSE |
| C | Freeze benchmark corpus, output schema, model matrix, and hardware lane matrix |
| D | Trace CUDA selection path end-to-end and list code changes needed to remove CPU-default serving behavior |
| E | Choose PR and nightly models, define correctness checks, and document tokenizer/model assumptions |
| F | Choose the canonical structured-generation implementation and integration points |
| G | Define CI topology, required metrics, and release gates |
| H | Define NCCL-first multi-node assumptions and entry criteria without implementation work |

## Single-Node CUDA Release Gate

The single-node CUDA slice is release-ready only when all of the following are true:

- CUDA is the actual serving backend
- One LLaMA-family model serves correctly over HTTP
- No placeholder behavior exists on production endpoints for the supported slice
- Compat smoke suite is green
- Benchmark outputs are real and stored for both hardware lanes
- One structured-output subset is real and tested
- CI and release gates are operational

## Multi-Node Gate

Multi-node implementation can begin only when all of the following are true:

- The single-node CUDA release gate is complete
- NCCL is the selected primary communication path
- Tensor parallelism is prioritized before pipeline parallelism
- Multi-node benchmark methodology is defined
- Failure handling and observability requirements are documented and approved

## Review Checklist

Use this checklist in the Friday review:

- Did any swimlane change status color this week?
- Did either hardware lane regress?
- Did any benchmark result come from synthetic logic rather than the real harness?
- Did any agent change scope without updating this master plan?
- Are there new blockers that change the critical path?
