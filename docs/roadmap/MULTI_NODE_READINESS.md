# Multi-Node Readiness

**Owner:** Agent H
**Last Updated:** 2026-05-20
**Status:** Yellow (design complete, gated on single-node CUDA release)

## Objective

Prepare a concrete, implementation-ready plan for multi-node execution without
pulling focus from the single-node CUDA production gate. This document is the
deliverable for Week 12 of `PRODUCTION_PLAN_SINGLE_NODE_CUDA.md` and the
**source of truth for Phase 2 entry criteria**.

## Phase Boundary

This document is for design, validation criteria, and prerequisites only.
Multi-node implementation work does not start until the single-node CUDA
release gate is complete (`PRODUCTION_PLAN_SINGLE_NODE_CUDA.md` lines 181-191).

## Assumptions

- NCCL is the primary communication path for CUDA multi-GPU and multi-node work.
- Tensor parallelism is prioritized before pipeline parallelism.
- Single-node correctness and benchmark instrumentation must be trustworthy first.
- Multi-node benchmarks reuse the frozen single-node corpus so cross-phase
  comparisons stay meaningful.
- The first multi-node milestone targets a homogeneous hardware lane (all ranks
  identical GPU SKU). Mixed-SKU support is post-MVP.

## Supported Cluster Topologies

Three topologies are in scope, ordered by rollout sequence:

### T1: Single-node multi-GPU NVLink (**first milestone target**)

- **Shape:** 1 host, 2/4/8 GPUs connected via NVLink/NVSwitch.
- **Communication:** NCCL `single-process-per-GPU` mode, intra-node only.
- **Hardware:** any A100/H100 box with NVLink, or 8x4090 PCIe (degraded link).
- **Why first:** zero network risk; NCCL handles topology auto-detection;
  fastest path to producing measurable speedup numbers.
- **Goal:** prove tensor-parallel correctness and characterize all-reduce
  overhead before introducing network variables.

### T2: 2-node, single-NIC Ethernet (10/25 GbE)

- **Shape:** 2 hosts, each with 1 or more GPUs, connected by Ethernet.
- **Communication:** NCCL over TCP fallback (no IB).
- **Hardware:** any 2x4090 split across two boxes; vast.ai sources easily.
- **Why second:** introduces network variance and tail latency without
  requiring InfiniBand hardware. Surfaces head-of-line blocking, MTU, and
  ARP/discovery issues early.
- **Goal:** validate that the failure-handling story works under realistic
  packet loss and that benchmark methodology survives non-uniform latency.

### T3: 2-node InfiniBand (HDR/NDR)

- **Shape:** 2 hosts on HDR (200 Gbps) or NDR (400 Gbps) IB fabric.
- **Communication:** NCCL with `NCCL_IB_HCA` and GPUDirect RDMA.
- **Hardware:** datacenter-class only (A100/H100 with ConnectX-6/7).
- **Why third:** the actual production target, but most expensive to source.
  Establish T1 and T2 first to isolate "is the bug in our code, or in IB
  config?" issues.
- **Goal:** characterize the performance ceiling and confirm GPUDirect path.

Out of scope for the first multi-node release: 3+ node topologies,
heterogeneous-SKU clusters, multi-rail RDMA, RoCE-only environments.

## Tensor-Parallel Rollout Plan

The existing `crates/rullur-distributed/src/tensor_parallel.rs` already exposes:

- `ColumnParallelLinear` — splits weight matrix along the output dimension;
  output is sharded; consumer all-gathers or feeds RowParallel.
- `RowParallelLinear` — splits along input dimension; input is pre-sharded;
  output requires all-reduce.
- `ParallelEmbedding` — splits vocabulary across ranks.
- `dispatch_gemm_f32` (with `cuda` feature) — dispatches to either CPU or
  cuBLAS, with a TODO for "extract device pointer directly" (currently allocates
  per-call temporary device buffers).

### Sharding map (LLaMA-family forward path, TP-N)

The seven LLaMA hot-path micro-ops shard as follows:

| Layer / weight | Strategy | Rationale |
|----------------|----------|-----------|
| `embed_tokens` | `ParallelEmbedding` (split vocab) | Saves embedding-table memory; all-gather output before first RmsNorm |
| `q_proj`, `k_proj`, `v_proj` | `ColumnParallelLinear` | Each rank owns a head-shard contiguous in head dim |
| `o_proj` | `RowParallelLinear` | Consumes head-sharded input; all-reduces output |
| `gate_proj`, `up_proj` | `ColumnParallelLinear` | Sharded along intermediate dim |
| `down_proj` | `RowParallelLinear` | All-reduces back to hidden dim |
| `lm_head` | `ColumnParallelLinear` (split vocab) | Returns sharded logits; gather only for argmax/softmax |

### All-reduce insertion points

- One all-reduce per `RowParallelLinear` forward (`o_proj`, `down_proj`).
- One all-reduce per `lm_head` if logits must be unified pre-softmax;
  sharded-softmax avoids it when sampling can be local.
- Total: **2 all-reduces per transformer block** + at most 1 at logit time.

### Correctness validation harness (CPU/single-GPU as oracle)

A multi-rank correctness run is considered passing only when, for an identical
prompt and seed:

1. Single-GPU baseline produces output token IDs `T_ref` (already the v1 production path).
2. TP-2 / TP-4 / TP-8 runs produce token IDs `T_par`.
3. `T_ref == T_par` for the first N=128 tokens at temperature=0 (deterministic).
4. At temperature>0, logits before sampling agree within absolute tolerance
   `1e-3` (BF16) / `1e-4` (F16) / `1e-5` (F32) at every step.

This harness is **prerequisite for Phase 2 entry**; it lives in
`crates/rullur-distributed/tests/` (new file `tp_correctness_test.rs`) and is
gated behind `--features cuda,distributed` plus a multi-GPU runtime flag.

### Rollout sequence

1. **TP-2 on T1 (single-node, 2-GPU NVLink)** — smallest meaningful step;
   exercises the full machinery without network risk.
2. **TP-4 on T1** — validates that the all-reduce ring scales.
3. **TP-2 across T2 (2-node Ethernet)** — same TP degree but introduces network.
4. **TP-4 across T2** — combined intra+inter-node communication.
5. **TP-8 on T3 (IB)** — performance ceiling lane.

Each step has its own benchmark corpus run and correctness harness gate.

## Multi-Node Benchmark Methodology

Reuses the single-node frozen corpus from `PRODUCTION_PLAN_SINGLE_NODE_CUDA.md`
lines 140-148:

- `128 in / 32 out`
- `512 in / 128 out`
- `4k in / 32 out`
- Prefix-heavy repeated prompt workload
- Streaming chat workload
- Structured-output workload

### Required additional metrics (multi-node only)

On top of the single-node metrics (TTFT/TPOT p50/p95/p99, RPS, token/s, error
rate, GPU memory, prefix-cache hit ratio):

- **All-reduce time per layer** (mean, p99) — exposed via NCCL profiling hooks.
- **Network bytes in/out per request** — sanity-check against expected sharded
  weight movement.
- **Per-rank queue depth** under continuous-batching mode — surfaces stragglers.

### Success criteria

The multi-node release gate requires, for each target topology:

| Metric | T1 (NVLink) target | T2 (Ethernet) target | T3 (IB) target |
|--------|--------------------|-----------------------|-----------------|
| TTFT degradation vs single-GPU | ≤ 1.5x | ≤ 3.0x | ≤ 1.8x |
| TPOT degradation | ≤ 1.3x | ≤ 2.5x | ≤ 1.4x |
| Throughput-per-GPU at TP-N | ≥ 0.7 × single-GPU | ≥ 0.4 × single-GPU | ≥ 0.65 × single-GPU |
| Correctness harness | green | green | green |

These thresholds are deliberately permissive for first-release; tightening
happens in Phase 2.1 after baseline data is in hand.

### Output storage

All multi-node benchmark runs emit `ServingBenchmarkOutput` JSON (same schema
as single-node, defined in `crates/rullur-bench/src/output_schema.rs`) with
the `hardware_lane` field extended to include `MultiNodeT1Nvlink`,
`MultiNodeT2Ethernet`, `MultiNodeT3Infiniband`. Stored alongside single-node
baselines in the same versioned baseline directory.

## Failure Cases That Must Be Observable

Each of these must be detectable from server metrics or logs before Phase 2
ships. A failure handling matrix lives in
`crates/rullur-distributed/src/backend.rs` (extend `DistributedBackend` trait
with `health()` and `last_error()` hooks).

| Failure mode | Detection mechanism | Recovery posture |
|--------------|---------------------|------------------|
| NCCL connection loss (TCP reset / IB link down) | `nccl_async_error` hook; `/metrics` exposes counter `nccl_errors_total` | Surface 503 to client; mark server unready; do not silently retry |
| Rank death (one process crashes) | NCCL collective times out; `health()` returns degraded | Fail-stop the whole serving group; orchestrator restarts cleanly |
| Per-rank OOM | Per-rank GPU memory metric crosses high-water mark; KV-cache slot allocator surfaces `OutOfSlots` | Reduce continuous-batching batch size; if persistent, restart |
| Partial network partition | Reduce-scatter / all-reduce wall time > 10x rolling p99 | Page on-call; the v1 stance is fail-stop, not partition-tolerant |
| Clock skew between ranks | Add NTP-sync precondition to readiness probe | Fail-fast on startup if skew > 100ms |
| KV-cache slot exhaustion across ranks | Per-rank slot allocator emits `SlotsExhausted` event with rank id | Reject new requests at the API layer with 503 + `Retry-After` |
| Weight-load drift across ranks | Per-rank hash of loaded weights compared at startup | Fail-stop with explicit log line; ranks must agree byte-for-byte |
| Async-error backlog | `tokio::sync::mpsc` backpressure on the NCCL async-error channel | Saturate channel, switch server to unready |

### Observability requirements

Before Phase 2 ships:

- Prometheus metrics: `nccl_errors_total`, `nccl_collective_p99_ms`,
  `multi_node_rank_alive{rank=...}`, `kv_slot_exhaustion_total{rank=...}`.
- Per-rank structured logs include `rank` and `world_size` labels.
- `/health/ready` returns 503 if any rank is unhealthy.
- `/health/live` returns 200 as long as this rank's process is up (so
  orchestrators can distinguish liveness from group health).
- Failure-injection test harness in `crates/rullur-distributed/tests/` that
  exercises at least: rank death, NCCL link drop, and OOM.

## Phase 2 Entry Checklist

Multi-node implementation can begin only when **all** of the following are
true. These map 1-to-1 to the four bullets in
`PRODUCTION_PLAN_SINGLE_NODE_CUDA.md` lines 195-201.

- [ ] **Single-node CUDA release gate is complete** — see
  `PRODUCTION_PLAN_SINGLE_NODE_CUDA.md` lines 181-191 (all 7 bullets green).
- [ ] **NCCL is the selected primary communication path** — documented above;
  `crates/rullur-distributed/src/nccl_backend.rs` is the supported path for v2.
- [ ] **Tensor parallelism is prioritized before pipeline parallelism** — see
  "Rollout sequence" above; pipeline parallelism work parked until TP-4 ships.
- [ ] **Multi-node benchmark methodology is defined** — see "Multi-Node
  Benchmark Methodology" above.
- [ ] **Failure handling and observability requirements are documented and
  approved** — see "Failure Cases That Must Be Observable" above.

In addition, before Phase 2 starts coding:

- [ ] Single-node performance counters are stable on both hardware lanes
  (A100/H100 and 4090/L40S) — meaning real bench numbers exist and don't
  fluctuate more than ±5% run-to-run.
- [ ] Release and observability foundations exist for single-node (the
  `/health/ready`, `/metrics`, `nccl_errors_total`-shaped infrastructure is
  already partly in place under the `Ops and Release` swimlane).
- [ ] Correctness harness scaffolding exists and passes for single-GPU
  reference (so TP runs have a meaningful oracle on day 1).

## Initial Rollout Sequence (Restated)

1. Single-node multi-GPU tensor parallelism on T1 (NVLink).
2. Small-cluster NCCL validation on T2 (Ethernet).
3. Expand benchmark and failure-injection coverage on T2.
4. T3 (InfiniBand) baseline establishment and performance-ceiling run.
5. Consider pipeline parallelism only after TP-4 correctness and observability
   are stable across T1 + T2.

## Risks

- Building distributed features on top of untrustworthy single-node metrics
  (mitigated by the "stable single-node counters" entry-criterion above).
- Pursuing multiple communication backends before NCCL is stable (mitigated
  by the assumption above; NNG backend stays a CPU-side / dev-only path).
- Allowing pipeline-parallel work to distract from the tensor-parallel
  critical path (enforced by the rollout sequence — PP gated behind TP-4).
- Mixed-SKU configurations creating heisenbugs that look like distributed
  issues (mitigated by homogeneous-only assumption for first release).
- Network-related flakiness misattributed to model code (mitigated by the
  T1 → T2 → T3 sequence: each step adds exactly one new variable).

## Evidence

- Current distributed code already includes `ColumnParallelLinear`,
  `RowParallelLinear`, `ParallelEmbedding`, NNG and NCCL backends, expert
  parallelism, and tensor abstractions — the foundation exists.
- Single-node CUDA hot-path is native (see `SWIMLANE_CUDA_RUNTIME.md`); the
  ops sharded above already have CUDA implementations.
- The benchmark output schema (`ServingBenchmarkOutput`) already has a
  `HardwareLane` enum that extends cleanly to multi-node variants.
- Compatibility live tests (`crates/rullur-api/tests/compat_live_test.rs`)
  exist and can be reused unchanged against a multi-rank serving group.
