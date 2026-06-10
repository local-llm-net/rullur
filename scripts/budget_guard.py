#!/usr/bin/env python3
"""budget_guard.py — Spend ceiling enforcement for vast.ai autonomous runs.

The guard is the only component allowed to call `vast_cleanup.py destroy`
on its own initiative. It does three things:

  1. `check`  — sum live cost across this run's instances, compare to caps,
                return non-zero exit if any cap is exceeded.
  2. `kill`   — destroy every instance tagged with this run_id. Used as the
                action half of `check` when a cap is breached; also used by
                the watchdog and by manual abort.
  3. `ledger` — append a record to `scripts/spend_ledger.jsonl` after every
                instance destruction so the per-day ceiling has a real
                source of truth (vast.ai's billing endpoint lags by hours).

Caps come from `scripts/run_plan.yaml` under `guardrails:` unless overridden
by env vars `RULLUR_SPEND_PER_RUN_USD` and `RULLUR_SPEND_PER_DAY_USD`.
Overrides may only tighten; an attempt to raise the cap via env var is
rejected with a clear error.

Tag convention: every vast.ai instance launched by the autonomous workflow
is tagged with `label = rullur:{run_id}`. budget_guard.py queries
`/instances` filtered on that tag.

Environment:
  VAST_AI_API_KEY  — required for live cost lookup.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from typing import Any

import requests

try:
    import yaml
except ImportError:  # pragma: no cover
    print("error: PyYAML required. pip install pyyaml", file=sys.stderr)
    sys.exit(1)


HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / "run_plan.yaml"
LEDGER_PATH = HERE / "spend_ledger.jsonl"

VAST_API_URL = "https://console.vast.ai/api/v0"


def _load_caps() -> tuple[float, float]:
    with open(PLAN_PATH) as fp:
        plan = yaml.safe_load(fp)
    per_run = float(plan["guardrails"]["spend_per_run_usd"])
    per_day = float(plan["guardrails"]["spend_per_day_usd"])

    # Env-var override may only tighten.
    env_run = os.environ.get("RULLUR_SPEND_PER_RUN_USD")
    if env_run is not None:
        v = float(env_run)
        if v > per_run:
            print(
                f"error: RULLUR_SPEND_PER_RUN_USD={v} exceeds plan cap {per_run}; "
                "env vars may only tighten, not loosen, the budget. "
                "Edit run_plan.yaml directly if you genuinely need a higher cap.",
                file=sys.stderr,
            )
            sys.exit(2)
        per_run = v
    env_day = os.environ.get("RULLUR_SPEND_PER_DAY_USD")
    if env_day is not None:
        v = float(env_day)
        if v > per_day:
            print(
                f"error: RULLUR_SPEND_PER_DAY_USD={v} exceeds plan cap {per_day}",
                file=sys.stderr,
            )
            sys.exit(2)
        per_day = v
    return per_run, per_day


def _api_key() -> str:
    k = os.environ.get("VAST_AI_API_KEY")
    if not k:
        print("error: VAST_AI_API_KEY not set", file=sys.stderr)
        sys.exit(1)
    return k


def _fetch_instances(label: str) -> list[dict[str, Any]]:
    """Return live instances whose label matches `label`.

    vast.ai's filtering on `label` is brittle (it ignores unknown filters
    silently), so we fetch all owned instances and filter client-side.
    Cheaper than risking a $0 reported cap because of a query miss.
    """
    headers = {"Authorization": f"Bearer {_api_key()}"}
    resp = requests.get(f"{VAST_API_URL}/instances", headers=headers, timeout=15)
    resp.raise_for_status()
    body = resp.json()
    instances = body.get("instances", body) if isinstance(body, dict) else body
    return [i for i in instances if (i.get("label") or "") == label]


def _instance_cost_usd(inst: dict[str, Any]) -> float:
    """Compute live cost for a single instance: rate × runtime hours.

    `dph_total` is the rentable rate in $/hr (USD). `cur_state` and timing
    fields give runtime. Returns 0.0 for instances in pre-billing states.
    """
    rate = float(inst.get("dph_total") or 0.0)
    # Pick the most precise runtime field available.
    runtime_s = (
        inst.get("running_time")
        or inst.get("duration")
        or 0.0
    )
    try:
        runtime_hours = float(runtime_s) / 3600.0
    except (TypeError, ValueError):
        runtime_hours = 0.0
    return rate * runtime_hours


def _label_for_run(run_id: str) -> str:
    return f"rullur:{run_id}"


def _append_ledger(entry: dict[str, Any]) -> None:
    entry = {"ts": dt.datetime.utcnow().isoformat() + "Z", **entry}
    with open(LEDGER_PATH, "a") as fp:
        fp.write(json.dumps(entry, separators=(",", ":")) + "\n")


def _spend_in_last_24h() -> float:
    """Sum the ledger entries from the last 24h (rolling window).

    The ledger is the source of truth for the per-day cap because vast.ai's
    billing API lags by hours. Any instance the orchestrator destroys
    appends to the ledger with its observed cost.
    """
    if not LEDGER_PATH.exists():
        return 0.0
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=24)
    total = 0.0
    with open(LEDGER_PATH) as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            try:
                entry = json.loads(line)
                raw_ts = entry["ts"].replace("Z", "+00:00")
                ts = dt.datetime.fromisoformat(raw_ts)
                if ts.tzinfo is None:
                    ts = ts.replace(tzinfo=dt.timezone.utc)
                if ts >= cutoff:
                    total += float(entry.get("cost_usd", 0.0))
            except (json.JSONDecodeError, KeyError, ValueError):
                continue
    return total


def cmd_check(args: argparse.Namespace) -> int:
    """Return 0 if under all caps, non-zero (with reason on stderr) if not."""
    per_run, per_day = _load_caps()
    label = _label_for_run(args.run_id)
    instances = _fetch_instances(label)

    live_cost = sum(_instance_cost_usd(i) for i in instances)
    day_cost = _spend_in_last_24h() + live_cost  # live cost not yet ledgered

    report = {
        "run_id": args.run_id,
        "label": label,
        "instances_live": len(instances),
        "live_cost_usd": round(live_cost, 4),
        "rolling_24h_cost_usd": round(day_cost, 4),
        "cap_per_run_usd": per_run,
        "cap_per_day_usd": per_day,
        "exceeded": False,
        "reason": None,
    }

    if live_cost >= per_run:
        report["exceeded"] = True
        report["reason"] = "spend_per_run_exceeded"
    elif day_cost >= per_day:
        report["exceeded"] = True
        report["reason"] = "spend_per_day_exceeded"

    print(json.dumps(report, indent=2))
    return 1 if report["exceeded"] else 0


def cmd_kill(args: argparse.Namespace) -> int:
    """Destroy every instance tagged with this run_id and ledger its cost."""
    headers = {"Authorization": f"Bearer {_api_key()}"}
    label = _label_for_run(args.run_id)
    instances = _fetch_instances(label)

    destroyed = []
    for inst in instances:
        inst_id = inst.get("id")
        if inst_id is None:
            continue
        cost = _instance_cost_usd(inst)
        try:
            r = requests.delete(
                f"{VAST_API_URL}/instances/{inst_id}/",
                headers=headers,
                timeout=15,
            )
            r.raise_for_status()
            destroyed.append({"id": inst_id, "cost_usd": round(cost, 4)})
            _append_ledger(
                {
                    "run_id": args.run_id,
                    "instance_id": inst_id,
                    "cost_usd": round(cost, 4),
                    "reason": args.reason,
                    "gpu_name": inst.get("gpu_name"),
                }
            )
        except requests.RequestException as exc:
            print(
                f"warning: failed to destroy instance {inst_id}: {exc}",
                file=sys.stderr,
            )
    print(json.dumps({"destroyed": destroyed, "run_id": args.run_id}, indent=2))
    return 0


def cmd_ledger(args: argparse.Namespace) -> int:
    """Append a record to the spend ledger (used by external destruction paths)."""
    entry = {
        "run_id": args.run_id,
        "instance_id": args.instance_id,
        "cost_usd": float(args.cost_usd),
        "reason": args.reason,
    }
    _append_ledger(entry)
    print(json.dumps(entry, indent=2))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_check = sub.add_parser("check", help="check live spend against caps")
    p_check.add_argument("--run-id", required=True)
    p_check.set_defaults(func=cmd_check)

    p_kill = sub.add_parser("kill", help="destroy all instances for this run_id")
    p_kill.add_argument("--run-id", required=True)
    p_kill.add_argument("--reason", default="manual")
    p_kill.set_defaults(func=cmd_kill)

    p_ledger = sub.add_parser("ledger", help="append a ledger record")
    p_ledger.add_argument("--run-id", required=True)
    p_ledger.add_argument("--instance-id", required=True)
    p_ledger.add_argument("--cost-usd", required=True)
    p_ledger.add_argument("--reason", default="manual")
    p_ledger.set_defaults(func=cmd_ledger)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
