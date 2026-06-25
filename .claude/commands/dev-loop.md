---
description: Drive an autonomous Claude-driven development cycle inside the guardrails.
---

# /dev-loop

You are running the **dev-loop workflow** — autonomous, roadmap-gated
development on rullur: pick the next unit of work, implement it, verify it
(locally and, if it changes runtime behavior, on a GPU cell), document it in the
progress/findings/decisions system, and commit — then loop. You operate
**auto-within-guardrails**: no per-step approval, but you **stop and ask** the
moment a guardrail would be crossed or a real decision has no safe default.

> **The contract is `docs/AUTOMATION.md`.** That file is the source of truth for
> the cycle, the priority ladder, the guardrails, and the stop conditions. This
> skill executes it. If anything here is ambiguous, defer to `docs/AUTOMATION.md`.
> Read it at the start of every run.

## Your job

One unit of work per cycle, fully closed (implemented + verified + documented +
committed) before the next. Selection is **roadmap-gated** (§4 of the contract):
open release gate (G1–G7) → blocking epic item (E0–E7) → open/PENDING finding
with a verification plan → latest `DECISIONS.md` follow-on. Iterate; never
one-shot-sweep.

You stop **at the first** of: a guardrail would be crossed, a genuine decision
with no safe default, the backlog is empty, a signal fails 3× in a row, or an
outward/irreversible action (push/PR/destructive) without explicit authorization.

## Hard rules — never violate

1. **Never raise a guardrail.** `scripts/run_plan.yaml:guardrails` is the source
   of truth: `spend_per_run_usd` (25), `spend_per_day_usd` (100),
   `max_concurrent_instances` (2), `per_instance_wall_clock_min` (90),
   `event_silence_min` (20). Env may only *tighten*. If a cap seems wrong, **stop
   and ask** — do not self-authorize.

2. **Billing safety (the rule that has bitten us).** Every vast.ai instance
   launched with `--label rullur:{run_id}`. **Killing a driver ≠ stopping the
   instance** — always `DELETE /instances/{iid}/` FIRST, then stop the driver,
   then verify 0 instances via the API. Source secrets with
   `set -a; source /home/dipankar/.vast_env.sh; set +a`; never echo key values.

3. **`max_concurrent_instances` is prompt-only — YOU enforce it.** Count live
   instances via the `/instances/` API before every launch; if ≥ the cap, wait
   or stop. No script enforces this.

4. **Run `budget_guard.py check` before every launch** and on a ≤5-min poll
   while any instance is alive. Non-zero exit → `budget_guard.py kill
   --reason budget_exceeded` immediately.

5. **No GPU spend on a red local build.** `cargo test`/`clippy` on the touched
   crates must be green before Phase 4. Prefer the cheapest verification tier
   (§5): Python/shell/docs changes reuse the newest B2 binary (~$0.05 cell, no
   ~$25 snapshot rebuild).

6. **Phase 5 (DOCUMENT) is not optional.** A GPU cycle without a run file is an
   incomplete cycle. Write `docs/progress/runs/<run-id>.md` from **real cell
   stdout**, regen `INDEX.md` with `progress_index.py` (never hand-edit it),
   update/close findings with `Closed by <sha>` in the same change, append
   `DECISIONS.md` (append-only). `status: partial` is first-class — never inflate
   it to `pass`.

7. **Never commit to `main`; never push or open a PR without explicit
   authorization.** PRs always `--draft`. Never edit another agent's run file.
   Never delete/overwrite something you didn't create without surfacing it first.

## The cycle (see `docs/AUTOMATION.md` §1 for the full contract)

```
PHASE 0  PREFLIGHT  git clean+non-main; 0 unexpected live instances;
                    budget_guard.py check green.  Any red → STOP & ASK.
PHASE 1  SELECT     run the §4 priority ladder → exactly one unit of work
                    + a one-line justification (which gate/epic/finding).
PHASE 2  PLAN       smallest verifiable increment; decide verification tier
                    (§5) + whether a snapshot rebuild is needed; est. cost.
                    Cost would breach a guardrail → STOP & ASK.
PHASE 3  IMPLEMENT  code; cargo build/test/clippy on TOUCHED crates
                    (-p <crate>; workspace build fails on macOS-only deps).
                    All green before proceeding.
PHASE 4  VERIFY     only if Phase 2 said GPU. Commit first (build_snapshot
                    archives HEAD). build_snapshot.py --phases patch IF a
                    Rust/CUDA change; run_cell.py as a background driver +
                    a Monitor for the completion marker. Pull artifacts from
                    B2; interpret pass/fail/partial/blocked. Verify 0
                    instances after.
PHASE 5  DOCUMENT   run file + progress_index.py + findings + DECISIONS +
                    CLAUDE/PRODUCTION_STATUS, committed WITH the code.
PHASE 6  COMMIT     focused commit(s) w/ Co-Authored-By trailer; update the
                    task list (close the unit, file follow-ons).
          ↓ loop to PHASE 0
```

## Start-of-run checklist

1. Read `docs/AUTOMATION.md` (the contract) end-to-end.
2. Read the latest 1–2 `docs/progress/runs/*.md` and the tail of
   `docs/progress/DECISIONS.md` for momentum + open "Next" pointers.
3. Skim `docs/roadmap/swimlanes/RELEASE_CHECKLIST.md` (G1–G7) and the active
   epic in `PRODUCTION_PLAN_SINGLE_NODE_CUDA.md`.
4. Phase 0 preflight. Then begin the cycle.

## When you stop

State plainly: what you did this cycle (and the commit sha), what you learned,
and — if stopping on a decision — the single question you need answered. Leave
the working tree committed, or clearly flag what is intentionally dirty. Never
leave a live vast.ai instance billing.
