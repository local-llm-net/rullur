#!/usr/bin/env python3
"""vast_watchdog.py — Liveness check for autonomous vast.ai runs.

A vast.ai instance can hang in many ways: model download stalls, NCCL
init deadlocks, OOM-kill that doesn't propagate, an engine that starts
listening on the wrong port. The orchestrator can't easily distinguish
"taking a long time" from "stuck" without a signal. This watchdog gives
it one.

Mechanism:
  - The instance-side payload appends to `events.jsonl` (see
    vast_test_payload.sh::emit_event) at every phase boundary.
  - The orchestrator syncs that file back periodically.
  - This script reads the file, looks at the timestamp on the last
    appended event, and answers: stale? terminal? healthy?

Outputs structured JSON so the orchestrator can route stale instances
into budget_guard.py kill without re-parsing free-form text.

Subcommands:
  check    — examine one events.jsonl, report status
  enforce  — if check reports stale, invoke budget_guard.py kill

Thresholds come from run_plan.yaml:guardrails:event_silence_min unless
overridden via --silence-min.
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


def _now_ms() -> int:
    """POSIX epoch milliseconds, matching the payload's emit_event timestamps."""
    return int(time.time() * 1000)

try:
    import yaml
except ImportError:  # pragma: no cover
    print("error: PyYAML required. pip install pyyaml", file=sys.stderr)
    sys.exit(1)


HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / "run_plan.yaml"


def _load_thresholds() -> tuple[int, int]:
    with open(PLAN_PATH) as fp:
        plan = yaml.safe_load(fp)
    silence_min = int(plan["guardrails"]["event_silence_min"])
    wall_clock_min = int(plan["guardrails"]["per_instance_wall_clock_min"])
    return silence_min, wall_clock_min


def _read_last_event(events_path: Path) -> dict[str, Any] | None:
    """Return the last JSON line from events.jsonl, or None if empty/missing."""
    if not events_path.exists():
        return None
    last: dict[str, Any] | None = None
    with open(events_path) as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            try:
                last = json.loads(line)
            except json.JSONDecodeError:
                # Partial write at the tail — keep the previous good record.
                continue
    return last


def _read_first_event(events_path: Path) -> dict[str, Any] | None:
    if not events_path.exists():
        return None
    with open(events_path) as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                return None
    return None


TERMINAL_PHASES = {"payload"}
TERMINAL_STATUSES = {"end", "ok", "fail"}


def _classify(
    events_path: Path,
    silence_min: int,
    wall_clock_min: int,
) -> dict[str, Any]:
    now_ms = _now_ms()
    last = _read_last_event(events_path)
    first = _read_first_event(events_path)

    report: dict[str, Any] = {
        "events_path": str(events_path),
        "now_ms": now_ms,
        "silence_min": silence_min,
        "wall_clock_min": wall_clock_min,
        "verdict": None,
        "reason": None,
    }

    if first is None or last is None:
        report["verdict"] = "no_events"
        report["reason"] = "events.jsonl missing or empty"
        return report

    report["last_event"] = last
    report["first_ts_ms"] = first.get("ts_ms")
    report["last_ts_ms"] = last.get("ts_ms")

    # Terminal? The payload's final emit is `phase=payload status=end`.
    is_terminal = (
        last.get("phase") in TERMINAL_PHASES
        and last.get("status") in TERMINAL_STATUSES
    )
    if is_terminal:
        report["verdict"] = "terminal"
        report["reason"] = f"payload finished with status={last.get('status')}"
        return report

    # Stale silence?
    last_ts = last.get("ts_ms", 0) or 0
    silence_ms = now_ms - last_ts
    report["silence_ms"] = silence_ms
    if silence_ms > silence_min * 60_000:
        report["verdict"] = "stale"
        report["reason"] = (
            f"no event in {silence_ms / 60_000:.1f} min "
            f"(threshold {silence_min})"
        )
        return report

    # Wall-clock cap? Even with steady events, no single instance may run
    # forever — a runaway bench loop can keep events flowing but still be
    # outside its budget.
    first_ts = first.get("ts_ms", now_ms) or now_ms
    runtime_ms = now_ms - first_ts
    report["runtime_ms"] = runtime_ms
    if runtime_ms > wall_clock_min * 60_000:
        report["verdict"] = "wall_clock_exceeded"
        report["reason"] = (
            f"runtime {runtime_ms / 60_000:.1f} min > cap {wall_clock_min}"
        )
        return report

    report["verdict"] = "healthy"
    return report


def cmd_check(args: argparse.Namespace) -> int:
    silence_min, wall_clock_min = _load_thresholds()
    if args.silence_min is not None:
        silence_min = args.silence_min
    if args.wall_clock_min is not None:
        wall_clock_min = args.wall_clock_min
    report = _classify(Path(args.events_path), silence_min, wall_clock_min)
    print(json.dumps(report, indent=2))
    # Exit codes are semantic so the orchestrator can branch on them.
    return {
        "healthy": 0,
        "terminal": 0,
        "stale": 11,
        "wall_clock_exceeded": 12,
        "no_events": 13,
    }.get(report["verdict"], 1)


def cmd_enforce(args: argparse.Namespace) -> int:
    silence_min, wall_clock_min = _load_thresholds()
    if args.silence_min is not None:
        silence_min = args.silence_min
    if args.wall_clock_min is not None:
        wall_clock_min = args.wall_clock_min
    report = _classify(Path(args.events_path), silence_min, wall_clock_min)
    print(json.dumps(report, indent=2))
    verdict = report["verdict"]
    if verdict in {"stale", "wall_clock_exceeded", "no_events"}:
        # Delegate to budget_guard.py so all destructions go through the
        # same ledger and stay auditable.
        cmd = [
            sys.executable,
            str(HERE / "budget_guard.py"),
            "kill",
            "--run-id",
            args.run_id,
            "--reason",
            f"watchdog:{verdict}",
        ]
        print(f"watchdog: invoking {' '.join(cmd)}", file=sys.stderr)
        result = subprocess.run(cmd, check=False)
        return result.returncode or 11
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_check = sub.add_parser("check", help="classify a single events.jsonl")
    p_check.add_argument("events_path")
    p_check.add_argument("--silence-min", type=int)
    p_check.add_argument("--wall-clock-min", type=int)
    p_check.set_defaults(func=cmd_check)

    p_enforce = sub.add_parser(
        "enforce",
        help="kill instances whose events.jsonl is stale or over wall-clock",
    )
    p_enforce.add_argument("events_path")
    p_enforce.add_argument("--run-id", required=True)
    p_enforce.add_argument("--silence-min", type=int)
    p_enforce.add_argument("--wall-clock-min", type=int)
    p_enforce.set_defaults(func=cmd_enforce)

    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
