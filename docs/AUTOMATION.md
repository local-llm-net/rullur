# AUTOMATION.md — the Claude-driven development loop (contract)

This is the **contract** for autonomous, Claude-driven development on rullur. It
defines *what the loop does, in what order, with what guardrails, and where it
must stop and ask*. The runnable entry point is `/dev-loop`
(`.claude/commands/dev-loop.md`), which executes this contract. **This document
is the source of truth for the rules; the skill is the implementation.** If the
two ever disagree, this file wins — fix the skill.

> Scope: this governs the *development* cycle (pick → implement → verify →
> document → commit). It composes with — does not replace — `/babysit-vast`,
> which drives the *benchmark-matrix exploration* cycle. `/dev-loop` is for
> "advance the codebase toward v1"; `/babysit-vast` is for "sweep the
> model×engine×tier grid." They share the same guardrails
> (`scripts/run_plan.yaml`) and the same GPU drivers.

---

## 0. Operating mode (decided 2026-06-25)

- **Autonomy: auto-within-guardrails.** Run full cycles without per-step
  approval, as long as every action stays inside the guardrails in §3. Stop
  only when (a) a guardrail would be crossed, (b) a genuine decision with no
  safe default is reached, or (c) the backlog is empty. See §6 for the exact
  stop conditions.
- **Priority: roadmap-gated.** The next unit of work is selected by the §4
  priority ladder: open release gate (G1–G7) → blocking item in the current
  epic (E0–E7) → open finding with a verification plan → follow-on from the
  latest `DECISIONS.md` Dxx. Never pick work that contradicts a "do NOT trust"
  roadmap doc (`CLAUDE.md` Roadmap section).
- **Iterate, don't one-shot sweep.** One unit of work per cycle, fully closed
  (implemented + verified + documented + committed) before the next. This
  matches the standing progress-log convention.

---

## 1. The cycle

Each cycle is seven phases. A cycle is **atomic at the commit boundary**: either
it ends with a clean commit + synced docs, or it ends stopped-and-asking with
the working tree in a known state (committed or explicitly left dirty with a
note to the user).

```
  ┌─────────────────────────────────────────────────────────────┐
  │  Phase 0  PREFLIGHT   guardrail + state sanity; abort if red │
  │  Phase 1  SELECT      pick next unit of work (§4 ladder)     │
  │  Phase 2  PLAN        scope it; decide if GPU spend needed   │
  │  Phase 3  IMPLEMENT   code + local test + clippy (no GPU)    │
  │  Phase 4  VERIFY      GPU cell IF the change needs it (§5)   │
  │  Phase 5  DOCUMENT    run file + findings + DECISIONS + CLAUDE│
  │  Phase 6  COMMIT      focused commit(s); update task list    │
  └─────────────────────────────────────────────────────────────┘
                      ↓ loop to Phase 0
```

### Phase 0 — PREFLIGHT (blocking gate)
- `git status` clean or known; on a non-`main` branch (never commit to `main`).
- Confirm **0 unexpected live vast.ai instances** (`/instances/` API). Any live
  instance not owned by the current cycle → investigate before spending.
- `python3 scripts/budget_guard.py check` is green (spend under the day cap).
- If any is red → **stop and ask**. Do not self-clear.

### Phase 1 — SELECT
- Run the §4 priority ladder. Output: exactly one unit of work + a one-line
  justification naming the gate/epic/finding it advances.
- Cross-check it isn't already in-flight (task list, open run files).

### Phase 2 — PLAN
- Scope the change to the smallest verifiable increment.
- **Decide the verification tier (§5):** local-only, or GPU-cell. If GPU, decide
  whether a **snapshot rebuild** is needed (any Rust/CUDA change ⇒ yes; Python/
  shell/docs-only ⇒ no, reuse the newest B2 binary).
- Estimate cost. If the estimate would breach a guardrail → stop and ask.

### Phase 3 — IMPLEMENT
- Make the change. Match surrounding code idiom.
- `cargo build` + `cargo test` + `cargo clippy` on the **touched crates**
  (workspace build fails on macOS-only deps on Linux — scope to `-p <crate>`).
- All green before proceeding. Red local tests → fix or stop; never carry a
  red build into a GPU spend.

### Phase 4 — VERIFY (only if Phase 2 said GPU)
- If snapshot needed: `build_snapshot.py --phases patch` on the committed sha
  (commit first — `build_snapshot.py` archives HEAD).
- `run_cell.py` for the verify cell. Drive it as a background process with a
  Monitor watching for the completion marker / failure signatures.
- **Billing safety is non-negotiable (§3.2):** every instance labeled; destroy
  before stopping any driver; verify 0 instances after.
- Pull artifacts from B2; interpret into pass/fail/partial/blocked.

### Phase 5 — DOCUMENT (the bridge — see §7)
Every meaningful cycle produces, in the **same change** as the code:
1. A run file `docs/progress/runs/<run-id>.md` (GPU cycles) — from the
   `_TEMPLATE.md` schema, filled from real cell stdout. Then
   `python3 scripts/progress_index.py` to regen `INDEX.md` (never hand-edit it).
2. Findings: open/close/update `docs/findings/<slug>.md`. Closing requires
   `Closed by <sha>` **in the same change** + fixing cited line refs ("findings
   must reflect HEAD"). Partial results → status `PENDING` with the gating
   next-step spelled out.
3. `DECISIONS.md`: append a new `Dxx` block for any cross-cutting decision
   (append-only; never edit prior blocks).
4. `CLAUDE.md` / `PRODUCTION_STATUS.md`: update if a stated invariant or family
   status changed.

### Phase 6 — COMMIT
- Focused commit(s); message ends with the project `Co-Authored-By` trailer.
- Update the task list (complete the unit; create follow-ons the cycle
  surfaced).
- Only push / open a PR if the user asked or durable authorization exists; PRs
  always `--draft` (mirrors `/babysit-vast` rule, honors `run_plan.yaml`
  `autonomy`).

---

## 2. State & artifacts the loop reads/writes

| Artifact | Role | Writer |
|---|---|---|
| `scripts/run_plan.yaml` | **Guardrails + autonomy + thresholds + fix_mappings.** Single source of truth for caps. | human only |
| `scripts/spend_ledger.jsonl` | Rolling-24h spend (vast billing lags). | `budget_guard`/`run_cell`/`build_snapshot` |
| `docs/progress/runs/*.md` | The per-run source of truth. | this loop (Phase 5) |
| `docs/progress/INDEX.md` | Generated board. | `progress_index.py` only |
| `docs/progress/DECISIONS.md` | Append-only cross-cutting decisions. | this loop (Phase 5) |
| `docs/findings/*.md` | Live backlog of what's broken / next increment. | this loop (Phase 5) |
| `docs/roadmap/**` | Gates (G1–G7), epics (E0–E7), swimlanes — the §4 priority input. | human (loop reads) |
| task list (harness) | In-session work tracking + follow-ons. | this loop |

---

## 3. Guardrails — hard ceilings (never raise)

All values live in `scripts/run_plan.yaml:guardrails` — **that yaml is the
source of truth**, the numbers below are a readable copy. Env may only *tighten*
a cap, never raise. If a cap seems wrong → stop and ask; never self-authorize.

| Guardrail | Value | Enforced by |
|---|---|---|
| `spend_per_run_usd` | 25.0 | `budget_guard.py check` (code) |
| `spend_per_day_usd` | 100.0 | `budget_guard.py check` (code, rolling 24h ledger) |
| `max_concurrent_instances` | 2 | **prompt-only today** — the loop MUST count live instances itself before each launch (see §8 gap G5) |
| `per_instance_wall_clock_min` | 90 | `vast_watchdog.py` + `run_cell.py` projected-cost gate (code) |
| `event_silence_min` | 20 | `vast_watchdog.py` (code) |

### 3.1 Spend discipline
- `budget_guard.py check` before every launch and on a ≤5-min poll while any
  instance is alive. Non-zero exit → `budget_guard.py kill --reason
  budget_exceeded` immediately.
- Python/shell/docs-only changes need **no snapshot rebuild** — reuse the newest
  B2 binary; a verify cell is then ~$0.05, not ~$25. Always prefer this.

### 3.2 Billing-safety protocol (the one that has actually bitten us)
- Every instance launched with `--label rullur:<run-id>` (what `budget_guard`
  queries). An unlabeled instance escapes enforcement and bills until manually
  killed.
- **Killing a driver ≠ stopping the instance.** SIGTERM'ing `run_cell.py` /
  `build_snapshot.py` orphans the vast.ai instance (onstart keeps billing).
  Always `DELETE /instances/{iid}/` **first**, then stop the driver, then verify
  0 instances via the API.

### 3.3 Secrets
- Credentials in `/home/dipankar/.vast_env.sh` (chmod 600, outside the repo,
  never committed). Source with `set -a; source ...; set +a`. Never echo key
  values or write them into the repo — only presence/length. `.gitignore`
  excludes `models/`, `*.safetensors`, `rclone*.conf`, `.env*`.

---

## 4. Priority ladder — "what to work on next" (roadmap-gated)

Evaluate top-to-bottom; take the first that yields an actionable, in-scope unit.

1. **Open RELEASE_CHECKLIST gate (G1–G7).** `docs/roadmap/swimlanes/RELEASE_CHECKLIST.md`.
   An unchecked gate that the current code could plausibly advance is the
   highest-value work (it directly unblocks v1).
2. **Blocking item in the active epic (E0–E7).**
   `docs/roadmap/PRODUCTION_PLAN_SINGLE_NODE_CUDA.md` — the current week's
   commitment / dependency-graph frontier.
3. **Open finding with a verification plan.** `docs/findings/*.md` whose
   `## Status` is `Open` or `PENDING` and that carries a concrete next-step
   (e.g. the Qwen raw-greedy re-verify). PENDING findings with a spelled-out
   gating step are *ready-to-run* work.
4. **Follow-on from the latest `DECISIONS.md` Dxx.** The "Next" pointer of the
   most recent run file or an `Open` follow-on in a recent decision.

Tie-breakers, in order: (a) closes a measured vLLM parity gap (perf or
model-family coverage — the north star); (b) cheaper to verify (local > reuse-
binary cell > snapshot+cell); (c) unblocks the most downstream work.

**Never select:** anything from a "do NOT trust" roadmap doc (`ROADMAP.md`,
`ROADMAP_INTEGRATED.md`, `PHASE_1_2_COMPLETE.md`); anything that would edit
another agent's in-flight run file; anything requiring a guardrail to be raised.

---

## 5. Verification tiers — when a change needs a GPU

| Change kind | Local gate | GPU cell? | Snapshot rebuild? |
|---|---|---|---|
| Docs / progress / findings | markdown sanity | no | no |
| Python / shell (scripts, payload) | `python3 -c ast`, `bash -n`, unit | cell **iff** it changes runtime behavior | no (reuse newest binary) |
| Rust/CUDA, no behavior change (refactor) | `cargo test`/`clippy` touched crates | optional smoke | yes if shipping |
| Rust/CUDA, behavior change (a fix/feature) | `cargo test`/`clippy` touched crates | **yes** — correctness/regression | **yes** |
| New CUDA kernel | `cargo` + (if possible) gpuemu oracle | **yes** | **yes** (nvcc compile is itself a check) |

- **gpuemu** (`gpuemu/`) is the GPU-less kernel-correctness oracle — use it to
  isolate silently-wrong kernels *before* spending on a cell (it found the
  paged-KV warp-max bug). The dev host has no nvcc/GPU/pip/numpy (authoring-only).
- A GPU verify cell is the **iterate mechanism**: if it reveals a further
  blocker, file it (Phase 5) and that becomes the next cycle's selected work —
  do not try to fix everything in one cycle.

---

## 6. Stop conditions — when the loop halts and asks

Stop **and ask the user** at the first of:
- **Guardrail would be crossed** — spend cap, concurrency cap, a cap that seems
  wrong. Never raise a cap to proceed.
- **Genuine decision with no safe default** — e.g. flipping a default flag
  (`gpu_max_batch`, a fuse, `RULLUR_PAGED_KV`) is an *operator* decision, not a
  loop decision; an ambiguous A/B verdict; a finding that contradicts the
  roadmap.
- **Backlog empty** — the §4 ladder yields nothing actionable.
- **Repeated failure** — the same cell/signal fails 3× (mirrors `/babysit-vast`),
  or a GPU result is inconsistent with local tests.
- **Outward / irreversible action** — push, PR, deleting/overwriting something
  the loop didn't create, anything that publishes to an external service. These
  always require explicit authorization even in auto mode.

When stopping: leave the tree committed or clearly note what's dirty, summarize
what was learned, and state the single decision you need from the user.

---

## 7. The documentation bridge (closes survey gap G3)

The biggest manual seam today is **results → run file**: `triage_run.py` emits a
machine `findings.json`, but a human hand-writes `docs/progress/runs/*.md`. This
loop **is** that bridge — Phase 5 is not optional. The discipline:

- A GPU cycle without a run file is an **incomplete cycle** — do not advance to
  the next SELECT until the run file exists and `INDEX.md` is regenerated.
- The run file is written from **real cell stdout** (pulled from B2), not from
  expectation. Numbers must be traceable to the artifact.
- `status: partial` is a first-class outcome (e.g. Qwen: load/serve pass,
  correctness pending). Do not inflate `partial` to `pass`.
- Findings and the run file are committed **together** with the code they
  describe, so HEAD, findings, and run history never drift (the failure mode the
  "findings must reflect HEAD" rule exists to prevent).

---

## 8. Known gaps in the underlying machinery (build on, don't trust blindly)

These are scaffolding seams the survey (2026-06-25) found. The loop works around
them today; closing them in code is itself good `/dev-loop` work (each is a
selectable unit under §4).

- **G1 — no code driver chains the loop.** `run_state.py → run_cell.py →
  triage_run.py → auto_action.py` all exist but are never chained; `/dev-loop`
  is the chain, executed by Claude. A future increment: a thin driver script.
- **G2 — `run_cell.py` bypasses triage.** The real GPU path doesn't call
  `run_state.mark` / `triage_run` / `auto_action`. The loop does triage by hand
  in Phase 4–5.
- **G3 — no artifact→run-file generator.** Phase 5 is manual authorship. A
  `results → runs/*.md` scaffolder would remove the biggest handoff.
- **G4 — two findings systems.** Machine `findings.json`/GH-issues vs human
  `docs/findings/*.md` are unreconciled. The loop treats `docs/findings/*.md` as
  the human source of truth.
- **G5 — `max_concurrent_instances` is prompt-only.** Not code-enforced; the
  loop MUST count live instances itself before every launch.
- **G6 — no machine-readable backlog.** Gates/epics/swimlanes are prose; the §4
  ladder is read by Claude, not parsed. A roadmap→queue layer is future work.
- **G7 — matrix schema fork.** `run_plan.yaml` models vs `generate_grid.py`
  hardcoded grid — keep in sync by hand until unified.
- **G8 — no scheduler.** Everything is invoke-on-demand. Cadence (if wanted)
  comes from the harness `/loop` or `/schedule`, not repo cron.

---

## 9. Relationship to the other automation entry points

- **`/babysit-vast`** — benchmark-matrix exploration (model×engine×tier sweep).
  Same guardrails, same GPU drivers, same triage scripts. Use it for "run the
  grid"; use `/dev-loop` for "advance the code."
- **`/loop`, `/schedule`** (harness skills) — cadence wrappers. To run
  `/dev-loop` on an interval, wrap it; the loop itself is cadence-agnostic.
- **gpuemu** — pre-GPU kernel oracle (§5).
