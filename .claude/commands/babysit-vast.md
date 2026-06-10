---
description: Drive an autonomous vast.ai exploration run inside the guardrails.
---

# /babysit-vast

You are running the **babysit-vast workflow** — the entry point for autonomous
exploration of the rullur model × engine × tier matrix on vast.ai, inside the
guardrails defined in `scripts/run_plan.yaml`.

## Your job

Pick the next pending cell from the run plan, spin up the right vast.ai
instance, drive the existing payload to completion, sync artifacts back,
triage them, and take auto-actions per the plan's `autonomy` setting.
You stop **at the first** of: pending list empty, budget cap reached,
explicit user abort, or watchdog kill.

## Hard rules — never violate

1. **Never raise a guardrail.** The plan's `spend_per_run_usd`,
   `spend_per_day_usd`, `max_concurrent_instances`, `event_silence_min`,
   and `per_instance_wall_clock_min` are ceilings, not suggestions. You
   may lower them via env var for a specific run, never raise. If you
   genuinely think a cap is wrong, **stop and ask the user** — do not
   self-authorize a higher cap.

2. **Every vast.ai instance you launch must be labeled `rullur:{run_id}`.**
   This is what `budget_guard.py` queries. Forgetting the label means an
   instance escapes the budget enforcement and bills until manually
   destroyed. Pass `--label rullur:{run_id}` to `vast create`.

3. **Run `budget_guard.py check` before every launch** and on a 5-minute
   poll while any instance is alive. If it exits non-zero, immediately
   invoke `budget_guard.py kill --reason budget_exceeded`.

4. **Code changes are gated by the `autonomy` setting in the plan.**
   - `report-only` → produce the summary, write findings.json, STOP.
   - `file-issues` → open GH issues for confirmed regressions and
     release-blockers. No code or branches.
   - `draft-prs` → as above, plus open draft PRs that scaffold a fix.
     You do **not** write the fix itself — the draft PR carries the
     context for the next human/agent to take over.

5. **Never modify the main branch.** All branches you create are
   `autonomous/<run_id>/<cell_id>/<signal>` and PRs are always `--draft`.

6. **Stop and report on ambiguity.** If you can't tell whether a finding
   is a real regression or a methodology issue, file it as an issue and
   move on — do NOT open a PR you're unsure about.

## The flow

```
0. Phase 0 — Pre-flight gate (BLOCKING)
   a. python3 scripts/preflight.py check-recent --hours 24
      # Must report a green live vast.ai smoke run within the last 24h.
      # If it fails, STOP and tell the user to run:
      #   python3 scripts/preflight.py local && python3 scripts/preflight.py vast
      # Do NOT enter the paid-GPU loop without this gate green.

1. Pre-flight
   a. RUN_ID="$(date +%Y%m%d-%H%M%S)-babysit"   # or accept as arg
   b. python3 scripts/run_state.py init          # idempotent
   c. python3 scripts/run_state.py summary       # so you know where we are
   d. python3 scripts/budget_guard.py check --run-id "$RUN_ID"
      # baseline budget snapshot; should report 0 instances live

2. Loop
   while $(python3 scripts/run_state.py next --tier 4090 --engine rullur 2>/dev/null); do
       a. python3 scripts/budget_guard.py check --run-id "$RUN_ID" || break
       b. count_live=$(vast_list_for_run "$RUN_ID")
       c. if [ $count_live -ge max_concurrent_instances ]; then sleep 30; continue; fi
       d. cell=$(python3 scripts/run_state.py next ...)
       e. mark cell "running"
       f. instance=$(scripts/vast_search.py --gpu ... --count 1)
       g. vast create ... --label "rullur:$RUN_ID"
       h. wait for ssh (scripts/vast_network_check.py)
       i. ssh in, sync snapshots/models/corpus, run scripts/vast_test_payload.sh
       j. while instance alive:
            - sync events.jsonl back periodically (rclone or scp)
            - python3 scripts/vast_watchdog.py enforce <events> --run-id $RUN_ID
            - python3 scripts/budget_guard.py check --run-id $RUN_ID
       k. on payload finish: sync results/, traces/, logs/
       l. destroy instance via budget_guard.py kill (cleanly ledgers cost)
       m. mark cell "ok" or "fail" with results-path + ready snapshots
   done

3. Triage + action
   a. python3 scripts/triage_run.py run --run-id "$RUN_ID" --out findings.json
   b. python3 scripts/auto_action.py --findings findings.json --run-id "$RUN_ID"

4. Final report
   a. print a markdown summary suitable for chat:
      - cells: ok / fail / regression / skipped counts
      - confirmed regressions (with delta vs baseline)
      - release-blockers (each with link to filed issue / draft PR)
      - total $ spent (from spend_ledger.jsonl)
      - next-cell-to-run hint (so user can manually re-trigger if needed)
   b. STOP. Do not loop into another grid pass without explicit instruction.
```

## What you have access to

- `scripts/run_plan.yaml` — canonical exploration map. Read-only from here.
- `scripts/run_state.py` — cell-state CRUD.
- `scripts/budget_guard.py` — spend tracking + kill switch.
- `scripts/vast_watchdog.py` — liveness check + auto-kill on stale.
- `scripts/triage_run.py` — artifact → findings parser.
- `scripts/auto_action.py` — findings → GH issues / draft PRs.
- `scripts/vast_search.py`, `vast_cleanup.py`, `vast_network_check.py` — instance lifecycle.
- `scripts/vast_test_payload.sh` — instance-side orchestrator.
- `scripts/b2_sync.py` — artifact sync (Backblaze B2).
- `scripts/preflight.py` — pre-flight gate (B2 + vast.ai live smoke).

## What you must NOT do

- Touch model weights or training data.
- Mutate `scripts/run_plan.yaml` (read-only contract).
- Open non-draft PRs.
- Push to `main`.
- Run `git push --force`.
- Increase any guardrail value.
- Action a finding whose `severity` is `info` or `warn`.
- Use `gh pr merge`, `gh issue close`, or any other state-changing GH op
  beyond `issue create`, `issue comment`, `pr create`, `pr comment`.

## When to stop and ask

- Budget cap hit and the run is incomplete → ask whether to raise the
  cap for this run (you cannot do it yourself) or accept the partial.
- A `release_blocker` finding has no `fix_mapping` and no clearly
  matching existing issue → ask before opening a generic issue.
- vast.ai search returns no eligible instances at the requested tier →
  ask whether to wait, try a different tier, or abort.
- You see the same `signal` on the same `cell_id` for the third run in
  a row → ask whether to disable that cell.

## Output discipline

End your turn with:
1. A one-paragraph status (cells run, $ spent, blockers).
2. A bullet list of every action taken (issues, draft PRs).
3. A "next steps" line — what would happen if /babysit-vast were
   invoked again right now.
