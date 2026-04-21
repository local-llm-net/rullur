# CI Topology

**Date:** 2026-04-20
**Scope:** Single-node CUDA production slice

## CI Lanes

### PR Lane (fast feedback, every push)

**Goal:** Catch regressions before merge without requiring GPU hardware.

**Runs on:** macOS runner (or any Linux runner with Rust toolchain)

**Steps:**
1. `cargo fmt --check`
2. `cargo clippy --workspace -- -D warnings`
3. `cargo check --workspace`
4. `cargo test --workspace --exclude rullur-cuda --exclude rullur-rocm` (CPU tests only)
5. `cargo test -p rullur-api --test compat_live_test --no-run` (compile check only, no live server)

**Timeout:** 15 minutes

**Gating:** Must pass before merge to main.

### Nightly Lane (full validation, daily)

**Goal:** Full test suite including GPU-dependent tests and benchmark baselines.

**Runs on:**
- **Lane A:** Self-hosted Linux runner with A100 or H100
- **Lane B:** Self-hosted Linux runner with 4090 or L40S

**Steps:**
1. `cargo test --workspace` (including CUDA tests on GPU runners)
2. `cargo test -p rullur-api --test compat_live_test` (against live CUDA server)
3. `cargo run -p rullur-bench -- serving-benchmark --output results.json` (real measurements)
4. Compare results.json against stored baseline (fail if >5% regression on any metric)

**Timeout:** 60 minutes

**Gating:** Regressions block the next release candidate but not PR merges.

### Release Lane (pre-ship gate)

**Goal:** Validate all release gate criteria before publishing a release candidate.

**Runs on:** Same hardware as Nightly (both lanes required)

**Steps:**
1. Full nightly steps
2. Release gate checklist validation (see RELEASE_CHECKLIST.md)
3. Benchmark results stored and tagged with release version
4. Packaging: build release binaries for target platforms

**Timeout:** 120 minutes

**Gating:** Must pass before tagging a release.

## Runner Requirements

| Runner Type | OS | GPU | Purpose | Required For |
|------------|-----|-----|---------|--------------|
| macOS | macOS 13+ | None (Metal for local dev only) | PR lane, cargo checks | PR Lane |
| Linux A100/H100 | Ubuntu 22.04 | A100 or H100 + CUDA 12.x | Datacenter benchmark lane | Nightly, Release |
| Linux 4090/L40S | Ubuntu 22.04 | 4090 or L40S + CUDA 12.x | Prosumer benchmark lane | Nightly, Release |

## CI Split Rationale

- **PR lane** must not require GPU hardware — most contributors don't have CUDA GPUs
- **Nightly lane** requires both GPU hardware lanes to catch lane-specific regressions
- **Release lane** is the full gate before shipping; both lanes must pass