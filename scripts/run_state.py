#!/usr/bin/env python3
"""run_state.py — Read/update the autonomous-run state file.

State lives in `scripts/run_state.json` as a flat list of cells (one per
model × engine × tier combo). Each cell tracks:

  cell_id:       "{model_id}:{engine}:{tier}"     — canonical name
  status:        "pending" | "running" | "ok" | "fail" | "regression" | "skipped"
  last_run_id:   the most recent run that touched this cell
  last_run_ts:   ISO timestamp of last terminal status change
  results_path:  relative path to the ServingBenchmarkOutput JSON
  events_path:   relative path to events.jsonl
  ready_pre:     dict from /health/ready snapshot before bench
  ready_post:    dict from /health/ready snapshot after bench
  history:       list of past terminal results (last 8) for trend detection

CLI subcommands:

  init       — generate the cell list from run_plan.yaml (no-op if present)
  next       — print the next pending cell as JSON, or empty if none left
  mark       — update a cell's status
  list       — print cells matching a filter (--status, --tier, --engine)
  reset      — reset cells to pending (e.g., for a re-run after a fix)
  summary    — print a one-line summary suitable for the babysit dashboard

State is append-friendly: concurrent updates use file locking. The babysit
orchestrator is the sole writer; readers are safe to run anytime.
"""

from __future__ import annotations

import argparse
import datetime as dt
import fcntl
import json
import os
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover — runtime check
    print("error: PyYAML required. pip install pyyaml", file=sys.stderr)
    sys.exit(1)


HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / "run_plan.yaml"
STATE_PATH = HERE / "run_state.json"

# Terminal statuses — cells in these states are not re-run unless `reset`-ed.
TERMINAL = {"ok", "fail", "regression", "skipped"}


def _load_plan() -> dict[str, Any]:
    with open(PLAN_PATH) as fp:
        return yaml.safe_load(fp)


def _cell_id(model_id: str, engine: str, tier: str) -> str:
    return f"{model_id}:{engine}:{tier}"


def _enumerate_cells(plan: dict[str, Any]) -> list[dict[str, Any]]:
    cells = []
    engines = plan["engines"]
    for model in plan["models"]:
        if not model.get("enabled", True):
            continue
        for engine in engines:
            cells.append(
                {
                    "cell_id": _cell_id(model["id"], engine, model["tier"]),
                    "model_id": model["id"],
                    "hf_name": model["hf_name"],
                    "family": model["family"],
                    "size": model["size"],
                    "tier": model["tier"],
                    "engine": engine,
                    "priority": model.get("priority", 100),
                    "status": "pending",
                    "last_run_id": None,
                    "last_run_ts": None,
                    "results_path": None,
                    "events_path": None,
                    "ready_pre": None,
                    "ready_post": None,
                    "history": [],
                }
            )
    return cells


def _open_locked(path: Path, mode: str):
    """Open `path` with an advisory lock so concurrent writers serialize.

    The babysit orchestrator is the canonical writer, but the user may
    also reset cells manually — locking keeps both safe.
    """
    fp = open(path, mode)
    try:
        fcntl.flock(fp.fileno(), fcntl.LOCK_EX)
    except OSError:
        # Some filesystems (NFS, FUSE) lack flock; fall back to best-effort.
        pass
    return fp


def _read_state() -> list[dict[str, Any]]:
    if not STATE_PATH.exists():
        return []
    with open(STATE_PATH) as fp:
        return json.load(fp)


def _write_state(cells: list[dict[str, Any]]) -> None:
    tmp = STATE_PATH.with_suffix(".json.tmp")
    with _open_locked(tmp, "w") as fp:
        json.dump(cells, fp, indent=2, sort_keys=True)
        fp.write("\n")
    os.replace(tmp, STATE_PATH)


def cmd_init(args: argparse.Namespace) -> int:
    plan = _load_plan()
    existing = _read_state()
    existing_ids = {c["cell_id"] for c in existing}
    fresh = _enumerate_cells(plan)
    # Preserve history for cells that already exist; add only new ones.
    new = [c for c in fresh if c["cell_id"] not in existing_ids]
    if not new and not args.force:
        print(f"state already populated ({len(existing)} cells); use --force to recreate")
        return 0
    if args.force:
        merged = fresh
    else:
        merged = existing + new
    _write_state(merged)
    print(f"initialized: {len(merged)} cells ({len(new)} new)")
    return 0


def cmd_next(args: argparse.Namespace) -> int:
    cells = _read_state()
    pending = [c for c in cells if c["status"] == "pending"]
    if args.tier:
        pending = [c for c in pending if c["tier"] == args.tier]
    if args.engine:
        pending = [c for c in pending if c["engine"] == args.engine]
    # Sort by (priority, engine_rank, cell_id) so the system-under-test
    # (rullur) gets the first GPU-hour each cycle and the comparators
    # follow in plan order.
    plan = _load_plan()
    engine_rank = {e: i for i, e in enumerate(plan["engines"])}
    pending.sort(
        key=lambda c: (c["priority"], engine_rank.get(c["engine"], 99), c["cell_id"])
    )
    if not pending:
        return 1  # explicit non-zero so shell callers can detect "nothing to do"
    print(json.dumps(pending[0], indent=2))
    return 0


def cmd_mark(args: argparse.Namespace) -> int:
    cells = _read_state()
    target = None
    for c in cells:
        if c["cell_id"] == args.cell_id:
            target = c
            break
    if target is None:
        print(f"error: cell {args.cell_id!r} not found", file=sys.stderr)
        return 2
    # Persist the prior terminal entry in history so we can detect trends.
    if target["status"] in TERMINAL:
        target["history"] = (target.get("history") or [])[-7:] + [
            {
                "status": target["status"],
                "run_id": target.get("last_run_id"),
                "ts": target.get("last_run_ts"),
                "results_path": target.get("results_path"),
            }
        ]
    target["status"] = args.status
    target["last_run_id"] = args.run_id
    target["last_run_ts"] = dt.datetime.utcnow().isoformat() + "Z"
    if args.results_path:
        target["results_path"] = args.results_path
    if args.events_path:
        target["events_path"] = args.events_path
    if args.ready_pre:
        target["ready_pre"] = json.loads(args.ready_pre)
    if args.ready_post:
        target["ready_post"] = json.loads(args.ready_post)
    _write_state(cells)
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    cells = _read_state()
    if args.status:
        cells = [c for c in cells if c["status"] == args.status]
    if args.tier:
        cells = [c for c in cells if c["tier"] == args.tier]
    if args.engine:
        cells = [c for c in cells if c["engine"] == args.engine]
    print(json.dumps(cells, indent=2))
    return 0


def cmd_reset(args: argparse.Namespace) -> int:
    cells = _read_state()
    n_reset = 0
    for c in cells:
        if args.cell_id and c["cell_id"] != args.cell_id:
            continue
        if args.status_match and c["status"] != args.status_match:
            continue
        c["status"] = "pending"
        n_reset += 1
    _write_state(cells)
    print(f"reset {n_reset} cells to pending")
    return 0


def cmd_summary(args: argparse.Namespace) -> int:  # noqa: ARG001
    cells = _read_state()
    counts: dict[str, int] = {}
    for c in cells:
        counts[c["status"]] = counts.get(c["status"], 0) + 1
    total = len(cells)
    parts = [f"{k}={v}" for k, v in sorted(counts.items())]
    print(f"total={total} | " + " ".join(parts))
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="generate cell list from run_plan.yaml")
    p_init.add_argument("--force", action="store_true", help="overwrite history")
    p_init.set_defaults(func=cmd_init)

    p_next = sub.add_parser("next", help="print the next pending cell as JSON")
    p_next.add_argument("--tier", help="filter by tier")
    p_next.add_argument("--engine", help="filter by engine")
    p_next.set_defaults(func=cmd_next)

    p_mark = sub.add_parser("mark", help="update a cell's status")
    p_mark.add_argument("cell_id")
    p_mark.add_argument("status", choices=sorted(TERMINAL | {"running", "pending"}))
    p_mark.add_argument("--run-id", required=True)
    p_mark.add_argument("--results-path")
    p_mark.add_argument("--events-path")
    p_mark.add_argument("--ready-pre", help="JSON blob of /health/ready snapshot before bench")
    p_mark.add_argument("--ready-post", help="JSON blob of /health/ready snapshot after bench")
    p_mark.set_defaults(func=cmd_mark)

    p_list = sub.add_parser("list", help="list cells")
    p_list.add_argument("--status")
    p_list.add_argument("--tier")
    p_list.add_argument("--engine")
    p_list.set_defaults(func=cmd_list)

    p_reset = sub.add_parser("reset", help="reset cells to pending")
    p_reset.add_argument("--cell-id", help="reset just this cell")
    p_reset.add_argument("--status-match", help="reset only cells currently in this status")
    p_reset.set_defaults(func=cmd_reset)

    p_summary = sub.add_parser("summary", help="one-line summary")
    p_summary.set_defaults(func=cmd_summary)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
