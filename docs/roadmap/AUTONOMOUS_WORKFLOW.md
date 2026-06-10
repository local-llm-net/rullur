# Autonomous Workflow (vast.ai)

**Owner:** Production execution lead
**Last Updated:** 2026-05-21
**Status:** Wired up; awaiting first live run

This document is the operator's manual for the `/babysit-vast` workflow —
the autonomous loop that explores rullur's model × engine × hardware
matrix on vast.ai, parses results, and (optionally) opens issues / draft
PRs for findings.

## TL;DR

```sh
# Local — interactive
claude
> /babysit-vast

# Cron / unattended
RUN_ID="$(date +%Y%m%d-%H%M%S)-nightly" claude --headless /babysit-vast
```

The workflow stops on the first of:
1. No pending cells in `scripts/run_state.json`.
2. Spend cap reached (`spend_per_run_usd` or `spend_per_day_usd`).
3. Concurrency cap reached and current instances aren't terminating.
4. Watchdog kills a hung instance (run continues for other cells).
5. User aborts (Ctrl-C / claude stop).

It **never** modifies `main`, **never** opens a non-draft PR, **never**
self-authorizes a higher spend cap.

## Map of what we're exploring

Canonical source: `scripts/run_plan.yaml`. The current matrix is:

| Tier | Hardware lane           | Models (priority order)                       |
|------|-------------------------|-----------------------------------------------|
| 4090 | Prosumer 4090 / L40S   | TinyLlama-1.1B, Phi-3-mini, Gemma-2-2B        |
| a100 | Datacenter A100 / H100 | Llama-3.1-8B                                  |
| h100 | Datacenter H100        | (Mixtral-8x7B gated — manual enable only)     |

Engines compared at every cell: `rullur` (system under test), `vllm`,
`sglang`, `max`. Per-cell scenarios (6): `128_in_32_out`,
`512_in_128_out`, `4k_in_32_out`, `prefix_heavy`, `streaming_chat`,
`structured_output`.

Models in `enabled: false` state in the YAML stay out of the autonomous
loop until a human enables them — that gate exists so MoE / SSM /
non-LLaMA-family work can't get autonomously billed before the v1 slice
ships (see `PRODUCTION_PLAN_SINGLE_NODE_CUDA.md`).

## Guardrails

All caps live in `scripts/run_plan.yaml::guardrails`. **Env-var overrides
may only tighten** — an attempt to raise a cap is rejected with a clear
error.

| Guardrail                       | Default | Env override                |
|---------------------------------|---------|-----------------------------|
| Spend per run (USD)             | 25      | `RULLUR_SPEND_PER_RUN_USD`  |
| Spend per rolling 24h (USD)     | 100     | `RULLUR_SPEND_PER_DAY_USD`  |
| Max concurrent vast.ai instances| 2       | (edit plan)                 |
| Per-instance wall-clock (min)   | 90      | (edit plan)                 |
| Event silence before stale (min)| 20      | (edit plan)                 |

### Cost enforcement (`scripts/budget_guard.py`)

- Queries vast.ai `/instances` filtered on the run's instance label
  (`rullur:{run_id}`), sums `dph_total × running_time` across them.
- Cross-references the rolling 24h ledger at `scripts/spend_ledger.jsonl`
  for the per-day cap (vast.ai's billing endpoint lags by hours, so we
  ledger every destruction ourselves).
- `check` returns non-zero when any cap is breached; orchestrator branches
  immediately into `kill`.
- `kill` destroys every instance for the run and appends to the ledger.

### Liveness enforcement (`scripts/vast_watchdog.py`)

- Reads the events.jsonl that vast_test_payload.sh emits every phase
  boundary.
- Classifies into `healthy` / `terminal` / `stale` / `wall_clock_exceeded`
  / `no_events`.
- `enforce` chains directly into `budget_guard.py kill` for any
  non-healthy / non-terminal verdict so all destructions stay auditable.

### Concurrency cap

The orchestrator (the slash command logic) queries vast.ai for live
instances under the `rullur:{run_id}` label before each launch and
blocks above `max_concurrent_instances`. This is the only cap that's
enforced at orchestrator level rather than by a dedicated script — open
to factoring into its own script if it grows.

## Triage (`scripts/triage_run.py`)

Pure read-only. Pulls together per-run artifacts and emits a structured
findings document. Each finding has:

- `cell_id`, `run_id`, `signal`, `severity`
- `summary` — one-line human description
- `evidence` — the raw data the auto-action layer routes on
- `fix_mapping` — when the signal lines up with a known TODO/swimlane
- `confirmation_runs` — how many independent runs see the same signal

Signal types and severities:

| Signal                          | Severity         | Source                                |
|---------------------------------|------------------|----------------------------------------|
| `ready_probe_failed`            | release_blocker  | `/health/ready` pre-bench              |
| `server_failed`                 | release_blocker  | bench result error JSON                |
| `fallback:<op>`                 | release_blocker  | `/health/ready` post-bench             |
| `error_rate_high`               | release_blocker  | bench `scenarios[].error_rate`         |
| `regression:<metric>`           | regression       | bench vs `results/baselines/<cell>.json` |
| `gpu_low_memory`                | warn             | `gpu_timeline.jsonl` samples           |
| `gpu_throttled`                 | warn             | `gpu_timeline.jsonl` samples           |

A regression requires N confirmation runs (default 2) before its severity
becomes `regression` rather than `warn`. Release-blocker signals fire on
a single observation — they're hard production-gate semantics, not
statistical signals.

## Auto-action (`scripts/auto_action.py`)

Driven by `autonomy:` in run_plan.yaml. Current setting: **`draft-prs`**.

| autonomy        | What fires                                                   |
|-----------------|--------------------------------------------------------------|
| `report-only`   | Markdown summary only. No GH writes.                         |
| `file-issues`   | Open GH issues for confirmed regressions + release-blockers. |
| `draft-prs`     | As above, plus draft PRs for signals with `fix_mapping`.     |

Idempotence via labels: every issue/PR carries `autonomous-run`,
`cell:<cell_id>`, `signal:<signal>`. Re-occurrences add comments rather
than re-filing.

Draft PRs are scaffolds only — they create a branch from current HEAD,
push it, and open a draft PR pointing at the file named in `fix_mapping`.
**The pipeline does not write code.** Picking up that draft and fixing
the underlying issue is the next human's (or next agent's) job.

## Kill switches

| Goal                                       | Command                                                                 |
|--------------------------------------------|-------------------------------------------------------------------------|
| Stop the current run + destroy instances   | `python3 scripts/budget_guard.py kill --run-id $RUN_ID --reason abort`  |
| Stop a specific stale instance             | `python3 scripts/vast_watchdog.py enforce <events.jsonl> --run-id $RUN_ID` |
| Pause the loop temporarily                 | Ctrl-C the orchestrator; instances finish current cell then idle out    |
| Disable a misbehaving cell                 | `python3 scripts/run_state.py mark <cell_id> skipped --run-id manual`   |
| Reset everything to pending                | `python3 scripts/run_state.py reset`                                    |

## Audit trail

Every autonomous action lands on disk for review:

- `scripts/run_state.json` — current cell statuses + per-cell history
- `scripts/spend_ledger.jsonl` — one record per instance destruction
  with run_id, instance_id, cost_usd, reason
- `/tmp/logs/<run_id>/events.jsonl` — phase-level events from the payload
- `/tmp/logs/<run_id>/gpu_timeline.jsonl` — 1Hz nvidia-smi samples
- `/tmp/results/<run_id>/*_<engine>.json` — bench outputs (or error JSONs)
- `findings.json` — triage output for the run
- GitHub issues + draft PRs labeled `autonomous-run`

## Setup checklist (first-time only)

- [ ] `pip install pyyaml requests` (orchestrator host).
- [ ] `rclone` installed locally (`curl https://rclone.org/install.sh | bash`).
- [ ] `VAST_AI_API_KEY` env var set.
- [ ] `B2_APPLICATION_KEY_ID` + `B2_APPLICATION_KEY` + `B2_BUCKET`
      (default `rullur-bench`, must start with `rullur-`) set for
      artifact sync.
- [ ] `gh` CLI authenticated against the rullur repo
      (`gh auth status`).
- [ ] `python3 scripts/preflight.py local` — auth + bucket round-trip
      passes locally.
- [ ] `python3 scripts/preflight.py vast` — live cheapest-CPU smoke
      instance round-trips through B2, destroys itself, and the
      spend ledger logs the charge. **Must be green within the last
      24h** before `/babysit-vast` will enter its paid loop.
- [ ] `python3 scripts/run_state.py init` to seed the state file.
- [ ] `python3 scripts/run_state.py summary` to confirm 16 pending cells.
- [ ] `python3 scripts/budget_guard.py check --run-id setup-test`
      to confirm the API key works and zero instances are live under
      a fresh run_id.
- [ ] If you want stricter caps than the plan defaults, export
      `RULLUR_SPEND_PER_RUN_USD` / `RULLUR_SPEND_PER_DAY_USD` lower —
      env vars may only tighten, never loosen.

## When NOT to use this

- Active development of a single op in isolation — run the CPU tests
  locally or spin up an on-demand A100 manually.
- Tuning a single benchmark scenario — the matrix is overkill.
- Validating a fix before merge — the grid runs everything in parallel,
  but for a focused fix you want one cell at a time. Use:
  ```sh
  python3 scripts/run_state.py reset --cell-id <cell_id>
  /babysit-vast   # will pick just that cell next
  ```

## Open questions / future work

- Self-hosted GPU CI runner: once vast.ai-via-babysit proves out, the
  same payload can target a self-hosted runner with `gh actions self-hosted`.
  The orchestrator path collapses to a no-op for instance create/destroy.
- Mixed-cell scheduling: today the loop runs cells sequentially; with
  the concurrency cap > 1, it could fan out to N tiers in parallel.
  Holds for v1; revisit once we've seen real run shapes.
- Cost forecasting: prepend an estimator that simulates the run plan
  against a price model so the human gets a "this will cost $X" prompt
  before the loop begins.
