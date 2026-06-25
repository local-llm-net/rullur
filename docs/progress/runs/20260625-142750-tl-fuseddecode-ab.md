---
run_id: 20260625-142750-tl-fuseddecode-ab
date: 2026-06-25
engine: rullur
model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
gpu: RTX-4090 (sm_89)
driver_cuda: "550.144.03 / 12.4"
cell_id: vast-fused-decode-ab (instance 42535026)
commands:
  - "run_cell.py --enable-paged-kv --profile-decode --buffer-pool --enable-fused-qkv --enable-fused-mlp --gpu-max-batch 4 --engines rullur (RULLUR_PAGED_KV=1 + RULLUR_PROFILE_DECODE=1 + RULLUR_BUFFER_POOL=1 + RULLUR_FUSED_QKV=1 + RULLUR_FUSED_MLP=1 + gpu_max_batch=4, full bench synthetic+sharegpt+correctness + batched-decode probe), binary b6039a7"
status: pass
cost_usd: 0.0497
commits: ["b6039a7", "4f50507"]
finding_refs: ["PAGED_DECODE_KERNEL_IS_BATCHED.md"]
tags: [perf, decode-tpot, fused-qkv, fused-mlp, gpu-time-split, d028, d029]
---

# 20260625-142750-tl-fuseddecode-ab

## What was run

The **D028 next-step measurement**: does enabling the fused QKV + MLP GEMMs
(`RULLUR_FUSED_QKV=1` + `RULLUR_FUSED_MLP=1`, env-gated, default OFF) reduce the
decode-forward GPU kernel time? D028 (`20260625-1339-tl-profdecode-gpu`,
**fuses OFF**) established that decode TPOT is GPU-kernel-bound (`kernel_us` ≈
`launch_us` ~5.5ms, `launch_overhead_us` ≈ 0) and named "fuses for memory-traffic
reduction at batch=1" the natural next lever to test. This cell is the **fuses ON**
half of that A/B.

Config is byte-identical to the D028 baseline except the two fuse flags: same
binary `b6039a7`, `RULLUR_PAGED_KV=1` + `RULLUR_PROFILE_DECODE=1` +
`RULLUR_BUFFER_POOL=1` + `gpu_max_batch=4`, capture-OFF. The loader confirms the
fuses took effect: `Loaded 201 weight tensors` then `Loading 135 LLaMA-fused
weight tensors (fused_qkv=true, fused_mlp=true; concatenating q/k/v and/or gate/up
into fused slots)` → `Successfully loaded all 135 LLaMA-fused weights`. (135 =
201 base − 44 qkv − 22 mlp; the `201/157/179/137` quartet in CLAUDE.md lists 137
for both-fused — a minor 2-off doc drift, the loader count 135 is self-consistent.)

This is a **cross-instance** comparison (this cell: instance 42535026; D028
baseline: instance 42527591) — same binary + config, only fuses differ. The
confound is 4090-to-4090 kernel-time variance (~3-5%); see the Decision for why
this does not change the conclusion.

## Results — fuse-ON kernel_us vs D028 fuse-OFF baseline

**PROF_DECODE (1000 lines: 876 batch=1, 124 batch=2), p50:**

| batch | n | host_us | launch_us | kernel_us | launch_overhead_us |
|-------|---|---------|-----------|-----------|--------------------|
| 1 | 876 | 36 | 5365 | **5361** | 3 |
| 2 | 124 | 167 | 6006 | **6003** | 4 |

**vs D028 fuse-OFF baseline (`20260625-1339-tl-profdecode-gpu`):**

| batch | fuse-OFF kernel_us p50 | fuse-ON kernel_us p50 | Δ |
|-------|------------------------|------------------------|----|
| 1 | 5520 | 5361 | **−159µs / −2.9%** |
| 2 | 6060 | 6003 | **−57µs / −0.9%** |

**Verdict: fuses are NOT a meaningful decode-TPOT win.** The kernel_us reduction
is 2.9% (batch=1) / 0.9% (batch=2) — well below the 10% GO threshold, and within
the cross-instance 4090 noise floor. `launch_overhead_us` stays ~0 (3-4µs) with
fuses ON, confirming D028's "launch overhead is hidden behind GPU work" holds
even with ~88 fewer launches/step (22 layers × 4 saved GEMM launches ×
multi_step) — launch-count reduction was never the lever, as D028 predicted.

### Why the effect is small (mechanism)

D028's framing — "fuses reduce memory traffic at batch=1" — is only weakly true.
At decode batch=1 (seq=1, GEMV-shaped), each unfused Q/K/V GEMV reads the input
activation (2048 floats = 8KB) PLUS its weight slab. Fusing QKV reads the input
ONCE instead of 3×, saving ~2×8KB = 16KB/layer of input re-read. But the QKV
**weight** read dominates (2048×3072×4B ≈ 25MB/layer × 22 = ~553MB/step), so the
input-read saving is ~16KB×22 / 553MB ≈ **0.06%** of QKV weight traffic —
negligible. The total fused vs unfused weight bytes are identical
(2048×(q_dim+k_dim+v_dim) = 2048×3072 either way).

The only plausible real benefit is **K/V GEMV parallelism**: unfused, the K and V
GEMVs are 2048×512 (512 output elements → low GPU occupancy); fused into a
2048×3072 GEMM they share the Q output's 3072-wide parallelism. The measured 2.9%
is consistent with a small occupancy gain on the K/V portion, diluted by Q (already
2048-wide) and the unchanged attention/MLP/down kernels. The MLP fuse (gate/up
already 5632-wide → decent occupancy) gives ~0, consistent with the smaller
batch=2 delta (batch=2 GEMVs are already more GEMM-like → less headroom). This
matches the pre-cell prediction (2-8%, K/V-parallelism-bound, MLP ~0).

## Correctness

Fuses ON + pool + paged + profile, 0 regressions: `grep -c` all patterns 0 (`out of
slots`, `incompatible shapes`, `Host copy size mismatch`, `WHERE2`, `RequestId ...
not found`, `panicked`). batched-decode probe **PASS 4/4** (token-identical
sequential batch=1 vs concurrent batch=4). Reproduces the D018/D019 correctness
A/B verdicts (fuses correct) on the profile path.

## Throughput

PROF_DECODE per-forward TPOT (total_mean = host+launch): batch=1 **5.42ms**,
batch=2 **6.20ms** — reproduces the D028/D027 baseline (no regression; the
~2.9% kernel_us gain is within cross-instance TPOT variance). Bench-level TPOT
p50 (incl. step-loop overhead) was not captured to the cell results dir this run
(the bench JSON uploaded to a separate `results/` path); the PROF_DECODE
per-forward TPOT is the relevant metric for this A/B and is reported above.

## Findings (data-backed)

1. **Fuses give ≤3% kernel_us at batch=1** (−2.9%) / ≤1% at batch=2 (−0.9%) —
   below the 10% GO threshold, within cross-instance noise. NOT a meaningful
   decode-TPOT win. (876/876 batch=1, 124/124 batch=2.)
2. **`launch_overhead_us` stays ~0 with fuses ON** — the ~88 fewer launches/step
   are irrelevant (D028's "launch overhead hidden" holds). Launch-count reduction
   is NOT the fuse mechanism.
3. **The effect is bounded small by theory** — input-read saving is ~0.06% of
   QKV weight traffic; the only real lever was K/V GEMV occupancy, which is
   marginal. This explains why fuses don't help decode despite helping launch
   count.
4. **Correctness unaffected** — probe PASS 4/4, 0 errors (reproduces D018/D019).

## Outcome / decision (D029)

**D029 — fuses are NOT a meaningful decode-TPOT lever; the fuse default stays OFF
for throughput.** The fuse-ON cell (this) measured kernel_us p50 5361µs (batch=1)
vs the D028 fuse-OFF baseline 5520µs — a 2.9% reduction, below the 10% GO
threshold and within cross-instance 4090 noise. A same-instance A/B was considered
and **skipped**: it cannot change the decision (even a confirmed 3% is below the
flip threshold), and spending ~$0.04 + authoring on a measurement that can't
change the outcome violates the budget guardrail. The theoretical bound
(input-read is ~0.06% of weight traffic; the only real lever is K/V GEMV occupancy,
which is marginal) explains why the effect is small.

This **closes the D028 fuse-decode-TPOT follow-on**: the remaining decode-TPOT
levers are (1) **batch>1** (GEMV→GEMM, already shown 1.76× cheaper per token
post-pool, D027) and (2) **kernel-level** persistent/fused-kernel work (collapse
the ~400 small memory-bound GEMV kernels into fewer larger ones — the
`FusedQkvProjection::forward_full` Open item is the QKV instance, but its value
is now downgraded: a single fused GEMM+split kernel saves launch overhead which is
already ~0, and saves input-read which is ~0.06% — so its expected decode-TPOT
win is also marginal; it is NOT a priority). See `docs/findings/PAGED_DECODE_
KERNEL_IS_BATCHED.md` step 4 + DECISIONS D028/D029.

## Cost

Cell $0.0497 (instance 42535026, 4090, dph 0.336, ~9 min — includes the first
attempt's hung-rclone host 34369607 which was DELETEd at ~$0.0036 before this
host). No snapshot rebuild (binary `b6039a7` already contained the fuse code
`feae70d`/`e80c7e3` and the event-split `7a9e542`/`b6039a7`). Total D029
investigation ≈ **$0.05**. Within guardrails.

## Refs

- `docs/progress/runs/20260625-1339-tl-profdecode-gpu.md` (D028 — the fuse-OFF
  baseline this cell compares against; established decode is GPU-kernel-bound +
  named the fuse A/B as the next measurement).
- `docs/findings/PAGED_DECODE_KERNEL_IS_BATCHED.md` step 4 (the event-split
  measurement this builds on).
- `docs/progress/DECISIONS.md` D018 (fused-QKV correctness A/B), D019 (fused-MLP
  correctness A/B), D028 (decode GPU-kernel-bound), D029 (this — fuses not a
  decode-TPOT win).
- `scripts/analyze_profile_decode.py` (4f50507 — captures `launch_overhead_us` +
  fixed total semantics; used to parse this cell's PROF_DECODE).
- `crates/rullur-api/src/engine/session_model.rs:1030` (the event-split prof path).