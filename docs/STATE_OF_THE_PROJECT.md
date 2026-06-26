# State of the Project — rullur (single-node CUDA v1)

**Snapshot date:** 2026-06-26 · **HEAD:** `6c94c06` · **Scope:** single-node CUDA, v1 release.

This is the honest, evidence-grounded map of where rullur actually stands —
reconciled against the real GPU runs (`docs/progress/runs/*.md`), the decisions
log (`docs/progress/DECISIONS.md`, D001–D031), and the findings
(`docs/findings/*.md`). Where the roadmap/swimlane docs disagree with the GPU
record, **the GPU record wins** (this is the "findings must reflect HEAD"
discipline). For the reusable engineering lessons behind every bug named here,
see the companion [`docs/findings/FAILURE_CATALOG.md`](findings/FAILURE_CATALOG.md).

---

## 0. TL;DR

- **The hard inference engineering for the single-node CUDA LLaMA slice is done
  and GPU-proven.** rullur serves real LLM traffic on a 4090 end-to-end.
- **Two model families are verified to *serve* end-to-end on CUDA: LLaMA-family
  (TinyLlama-1.1B, SmolLM2-1.7B, HF-logit-verified) and Phi-3-mini (serves; HF
  parity unverified — see the `trans_b` caveat below).** A third, **Qwen2.5-0.5B,
  loads + serves but is numerically WRONG** — its forward produces garbage
  logits (GPU-confirmed via a raw no-chat-template probe, run `20260626-1350`).
  Leading cause: a GEMM `trans_b` convention mismatch shared with Phi-3, which
  puts **Phi-3's own HF-correctness in question**. Gemma is still blocked at the
  loader. See `docs/findings/QWEN_FORWARD_NUMERICS.md`.
- **v1 is NOT sign-off ready** — but what blocks it is **validation plumbing**
  (a GPU CI runner, a datacenter-lane benchmark, a Llama-3.1-8B run, one
  structured-output serving pass), **not** more feature build-out. Of 7 release
  gates: 1 fully met, ~2 met-with-caveats, 4 open/partial.
- **Measured parity gap: rullur ~159 tok/s vs vLLM ~500 tok/s at batch=1 (~3×
  slower per token).** Root cause is precisely characterized: a
  **kernel-efficiency** gap (~400 small memory-bound GEMV kernels/step), **not**
  launch overhead (≈0, hidden) and **not** the simple GEMM-merge fuses (≤3%).
  At batch=4, rullur hits **505 tok/s aggregate (×3.17 over batch=1)** — i.e.
  rullur's concurrent throughput already ≈ vLLM's batch=1 number.
- **Total GPU spend to reach this state: ~$2.90** across 36 runs (2026-06-12 →
  2026-06-25). The cheap-iterate discipline (reuse the B2 binary for
  Python/shell/docs changes → ~$0.05 cells) is the reason.

---

## 1. What's actually verified (the ground truth)

| Capability | Status | Evidence |
|---|---|---|
| CUDA serves LLaMA end-to-end over HTTP | ✅ verified | `d09e520`, TinyLlama synthetic 5/5, TTFT p50 78 ms (run `20260618-1318`) |
| CUDA serves Phi-3 end-to-end | ✅ verified | `bfb0555`, synthetic 5/5, 599 output tokens, 0 reshape errors (run `20260618-2100`) |
| CUDA serves Qwen2.5 (load+serve) | ⚠️ serves but **numerically WRONG** | `428ac99`+`b849e26` load/serve+chat-template CLOSED (290/290 weights, 5/5+6/6), but the raw-greedy probe (no chat template) is degenerate → a **forward-numerics bug** (leading cause: GEMM `trans_b` convention). Run `20260626-1350`; `QWEN_FORWARD_NUMERICS.md` |
| Gemma | ❌ blocked at loader | — |
| Batched decode correct (gpu_max_batch>1) | ✅ verified | `de4868c`/`68e6e71`, probe PASS 4/4 token-identical |
| Paged-KV attention (4D cache, PagedAttentionV2) | ✅ correct, env-gated OFF | `6e44f4e`+`68e6e71`, batch=1 and batch=4 both PASS |
| Aggregate throughput win at batch=4 | ✅ measured ×3.17 | `b6039a7`, 505 vs 159 tok/s (run `20260625-1447`) |

**Repo scale (for calibration):** 16 crates, 231 commits (186 in the last 30
days — this is a young, fast-moving sprint), ~998 test functions (47 GPU-gated,
skip without hardware), 21 findings, 31 decisions, 36 GPU run files.

---

## 2. The performance investigation arc (D024 → D031)

This is the project's most instructive thread: a **seven-step chain in which
each measurement overturned the previous step's mental model.** It is the reason
the parity gap is now precisely characterized rather than guessed. All numbers:
TinyLlama-1.1B, 4090, capture OFF.

| # | Hypothesis | What was measured | Conclusion |
|---|---|---|---|
| **D024** | batch>1 is a correctness-only scaffold (per-request serial launch loop) | batch=4 135 t/s ≈ batch=1 142 t/s | batch>1 doesn't help → varlen kernel is "the only path" |
| **D025** | *(code read, $0)* | the paged decode kernel is genuinely batched (`dim3(batch, heads)`, one launch) — the serial loop is the *flat* path only | D024's *cause* refuted; re-scope to per-step overhead. **Profile before building.** |
| **D026** | per-step overhead dominates | host_us 57µs@batch1 → **5025µs@batch2** (45.9%); kernel path scales sub-linearly | the **host path** (`prepare_for_decode_batch` resizing every activation every step) is the batch>1 killer — varlen kernel *positively refuted* as the lever |
| **D027** | a buffer pool kills the resize cost | host_us **5025→225µs (22×)**, sharegpt **+61%**, batch>1 now 1.76× cheaper/token | fixed. Now `launch_us` dominates (>95%) → *hypothesize* CUDA-graph capture is next |
| **D028** | launch overhead dominates → CUDA graphs are the lever | CUDA-event timing: `launch_overhead_us` = **0**; `kernel_us ≈ launch_us` | **refuted.** Decode is **GPU-kernel-bound**; launch overhead is fully hidden behind GPU work. The prior `kernel_us=0` was a no-op sync confound. |
| **D029** | the GEMM-merge fuses cut kernel time | fuses ON: −2.9% / −0.9% kernel_us (threshold was 10%) | fuses are **not** a decode-TPOT win; theoretical input-read saving is ~0.06% of weight traffic |
| **D030** | batch>1 gives a real *aggregate* win post-pool | dense probe forces batch=4: **505 vs 159 tok/s = ×3.17** | **batch>1 IS a realized 3.17× win** once the pool lands and the workload is dense enough. Supersedes D024 (which was pre-pool, confounded). |

**Why this arc matters as a methodology:** four different worlds — a
per-request launch loop, per-step host overhead, launch-bound, kernel-bound —
each demand a *different* fix, and only instrumentation told them apart. Two of
the profilers themselves were initially broken (`run_with_graph` is synchronous
→ `kernel_us` came back 0; a CUDA event was read while still pending →
`cudaErrorNotReady` silently zeroed by `unwrap_or`). **The lesson encoded here:
measure before you scope, and verify your profiler measures what you named.**

---

## 3. The measured gap to vLLM, and the levers that remain

- **rullur ~159 tok/s (batch=1) vs vLLM ~500 tok/s → ~3× slower per token.**
- **Attribution (D028):** a **kernel-efficiency** gap — ~400 small
  memory-bound GEMV kernels per decode step (~22 layers × ~6 kernels ×
  multi_step 3), ~5.5 ms total, each ~13µs. It is **NOT** launch overhead
  (≈0, hidden behind GPU work) and **NOT** the simple GEMM-merge fuses (≤3%,
  D029). TPOT p50 ≈ 6.9 ms = ~5.5 ms kernel (80%) + ~1.4 ms host/scheduling.
- **The named long-term levers toward parity** (in priority order):
  1. **Deep kernel fusion** — QKV+RoPE+attention in *one* kernel (vLLM-style),
     distinct from the D018/D019 GEMM-merges that D029 showed don't help.
  2. **The varlen / continuous-batching kernel (D023)** — mixed prefill+decode
     in one forward, no padding, denser packing.
  3. **Persistent / kernel-level fusion** — collapse the ~400 small GEMV
     launches into fewer larger kernels.
- **The nuance worth stating loudly:** rullur's *concurrent* batch=4 throughput
  (505 tok/s) already ≈ vLLM's batch=1 figure. The remaining ~3× is a
  **per-token (latency)** gap, not an aggregate-throughput one.

---

## 4. The env-gated feature ledger

Every performance increment shipped behind an env flag, **default OFF/safe,
correctness-verified, with the default-flip explicitly deferred as an "operator
decision."** None have been flipped. This is a deliberate pattern (D006 → D030):
ship the capability, verify it, leave the policy to the operator.

| Flag | Effect | Default | Verified | Flip recommendation |
|---|---|---|---|---|
| `RULLUR_FUSED_QKV` | 3 Q/K/V GEMMs → 1 fused + split | OFF | correct (FP-noise, not byte-identical) | unflipped; D029: not a throughput win |
| `RULLUR_FUSED_MLP` | gate+up GEMMs → 1 fused + split | OFF | correct **and byte-identical** | unflipped; D029: not a throughput win |
| `RULLUR_BUFFER_POOL` | free-list reuse of same-size buffers; kills per-step decode realloc | OFF | byte-identical; host_us 22×, sharegpt +61% | **D030 recommends flipping** (with gpu_max_batch=4) for throughput |
| `RULLUR_PAGED_KV` | route attention through 4D paged KV + PagedAttentionV2 | OFF | correct batch=1 and batch=4 | unflipped; enables correct concurrent decode |
| `gpu_max_batch` | static decode batch size | **1** | batch>1 correct; ×3.17 at 4 | **D030 provides data to flip to 4** for throughput |
| `RULLUR_FORCE/DISABLE_CUDA_GRAPH` | capture on/off | capture effectively OFF | capture **broken on sm_89** | escape hatch only |

**The unflipped five** (FUSED_QKV, FUSED_MLP, BUFFER_POOL, PAGED_KV,
gpu_max_batch) are the operator-policy surface. Only D030 has produced an
affirmative recommendation so far: **flip BUFFER_POOL + gpu_max_batch=4 for
throughput-oriented deployments.**

---

## 5. Where we are vs v1 — the E0–E7 epics

Reconciled against ground truth, **not** the optimistic swimlane framing (which
is frozen at 2026-05-11 and predates the entire GPU-validation era).

| Epic | What | Real status |
|---|---|---|
| **E0** Truth baseline | scope freeze, support matrix | ✅ done |
| **E1** API compat harness | black-box live-server compat suite | code done (19 tests), **never run green vs a live CUDA server** |
| **E2** Benchmark harness | real serving benchmark + schema | partial — schema + one real 4090 run, but `single_model.rs` still has `sleep()` synthetic paths |
| **E3** CUDA runtime integration | end-to-end CUDA serve | ✅ **done and GPU-proven** (the most *under*-credited lane — swimlane still says "unvalidated") |
| **E4** LLaMA production slice | one small LLaMA correct on CUDA | ✅ done for TinyLlama/SmolLM2; **Llama-3.1-8B (nightly target) NOT run** |
| **E5** Structured output | regex/JSON/tool through serving | code done + unit-tested, **never validated through serving on GPU**; Grammar is a stub |
| **E6** Ops & release | CI split, metrics, packaging | partial — PR lane real; **nightly/release lanes are placeholders, no GPU runners** |
| **E7** Multi-node | NCCL design | not started **by design** (correctly gated) |

**The inversion to flag:** the docs say E3 is the risky/unfinished lane and
E5/E6 are green. Reality is the opposite — E3 is done and proven; **E5 (never
tested live) and E6 (no GPU CI) are the genuinely incomplete ones.**

---

## 6. The v1 release gates (G1–G7) — the real readiness signal

| Gate | Requires | Status |
|---|---|---|
| **G1** CUDA is the serving backend, no CPU hot-path fallback | ✅ **met** |
| **G2** A LLaMA model serves correctly over HTTP (incl. Llama-3.1-8B, HF-tokenization match) | ⚠️ **partial** — TinyLlama/SmolLM2 verified; **Llama-3.1-8B never run**; strict greedy-vs-HF-logits match not yet executed |
| **G3** No placeholder behavior; real text on both endpoints + streams | ✅ **met (mostly)** — confirm SSE chat path before sign-off |
| **G4** Compat smoke suite green **on the CUDA server** | ❌ **open** — passes on CPU; never run on a live CUDA server (no GPU CI) |
| **G5** Real benchmarks stored, **both lanes** (datacenter + consumer), no synthetic sleeps | ❌ **open** — only one 4090 baseline; **no A100/H100 run**; sleeps remain |
| **G6** Structured output real & tested through serving | ⚠️ **partial** — wired + unit-tested, not exercised live |
| **G7** CI & release gates operational (nightly on both GPU lanes, regression detection) | ⚠️ **partial** — PR lane real; nightly/release placeholders; no GPU runners |

**Scoreboard: 1 fully met (G1), ~2 met-with-caveats (G3, G2-small-model), 4
open/partial (G2-nightly, G4, G5, G6, G7).**

---

## 7. The critical path to v1

Almost all the *engineering* is done; v1 is gated on **validation
infrastructure**, and it funnels through a single keystone:

1. **Stand up a self-hosted GPU CI runner (both lanes).** Highest leverage —
   directly unblocks **G4, G7**, the nightly lane, and is the delivery vehicle
   for **G5**. This is the explicit blocker on E1, E6, G4, and G7.
2. **Capture real both-lane benchmarks (G5)** — add an A100/H100 run (none
   exists) and replace the `single_model.rs` sleep paths.
3. **Verify Llama-3.1-8B end-to-end (G2)** — the named nightly target, never run.
4. **Run structured-output conformance through the live CUDA server (G6)** —
   code is ready; needs one GPU pass.

**No large new code sits on the critical path.** This is a focused GPU
validation sprint, not a build-out. (The parity-perf work in §2–3 is a *separate*
track — it improves the product but is not a v1 gate.)

---

## 8. Honest divergences (claimed vs verified)

These are the places where older docs overstate reality. They're catalogued so
nobody re-inflates the claims.

1. **"32 architectures, Production Ready, 287+ tests"** (legacy
   `ROADMAP*.md`, `PHASE_1_2_COMPLETE.md`): **overstated.** Verified end-to-end
   on CUDA = **2 families** (LLaMA + Phi-3), Qwen partial, Gemma blocked. The
   ~1000 tests are largely CPU/unit; 47 are GPU-gated and skip without hardware.
   **Op-coverage ≠ model-verified** — a CUDA op being wired does not mean any
   model using it has been served correctly.
2. **Swimlane "Green" colors** are 2026-05-11 *software-completion* signals, not
   v1-readiness signals. They predate the GPU era; G4/G5/G6/G7 are open.
3. **CUDA runtime is *under*-credited** — uniquely, its docs are pessimistic
   ("correctness-first, not exercised on hardware"), which is now false for
   LLaMA. But that risk was real: the paged-v2 numerics bug, the universal
   input_ids bug, and the Phi-3 vocab bug were all GPU-only-discoverable defects
   found *after* the swimlanes froze.
4. **Benchmark infrastructure "complete"** is contradicted by its own code —
   `single_model.rs:139-212` still simulates with `sleep()`; only one real run
   exists, self-labeled "not yet a regression gate."
5. **Documented mis-attributions, now corrected:** "Gemma/Qwen blocked at the
   loader (no codepath wired)" was stale (the Qwen codepath was always
   dispatched, just wrong for the real checkpoint); "Phi-3 hangs in load/serve"
   was a mis-attribution (vast.ai bootstrap wedges + a lost log, not a model
   bug). **Treat any pre-June completion claim as suspect until a
   `findings/` or `runs/` entry confirms it on HEAD.**

---

## 9. Pointers

- **The cycle that produces this state:** [`docs/AUTOMATION.md`](AUTOMATION.md)
  (the Claude-driven dev loop) + `/dev-loop`.
- **The reusable engineering lessons:**
  [`docs/findings/FAILURE_CATALOG.md`](findings/FAILURE_CATALOG.md).
- **Per-run source of truth:** `docs/progress/runs/*.md` (+ generated
  `INDEX.md`). **Decisions:** `docs/progress/DECISIONS.md` (D001–D031).
- **Active roadmap:** `docs/roadmap/PRODUCTION_PLAN_SINGLE_NODE_CUDA.md` +
  `docs/roadmap/swimlanes/RELEASE_CHECKLIST.md` (G1–G7). Legacy
  `ROADMAP*.md` / `PHASE_1_2_COMPLETE.md` are **not** trustworthy on completion.

> **Next concrete step on the books:** the Qwen2.5 correctness re-verify cell
> (task #35) — snapshot `b849e26`, run the raw-greedy probe; coherent raw
> output makes Qwen the 3rd verified family. It doubles as the first real
> exercise of `/dev-loop`.
