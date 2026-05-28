#!/usr/bin/env python3
"""triage_run.py — Convert post-run vast.ai artifacts into structured findings.

Inputs (per cell):
  - results/<run_id>/<safe_model>_<engine>.json    (ServingBenchmarkOutput or error)
  - logs/<run_id>/<safe_model>_<engine>_ready.json (pre-bench /health/ready)
  - logs/<run_id>/<safe_model>_<engine>_ready_post.json (post-bench)
  - logs/<run_id>/events.jsonl
  - logs/<run_id>/gpu_timeline.jsonl
  - logs/<run_id>/<safe_model>_<engine>.log       (server log, possibly JSON-lines)

Compares against baselines at `results/baselines/<cell_id>.json` when
present and against the thresholds in `run_plan.yaml`.

Output: `findings.json` with one finding per (cell × signal) pair.

Finding shape:
  {
    "cell_id": "tinyllama-1.1b:rullur:4090",
    "run_id": "...",
    "signal": "fallback_nonzero" | "regression:ttft_p50" | "ready_probe_failed"
              | "error_rate_high" | "gpu_oom" | "wall_clock_exceeded" | ...,
    "severity": "info" | "warn" | "regression" | "release_blocker",
    "summary": "Llama-3.1-8B on rullur fell back 14 times on Silu",
    "evidence": {...},                # raw data the auto-action layer routes on
    "fix_mapping": {"target": "...", "swimlane": "..."} | null,
    "confirmation_runs": N            # how many independent runs confirm this
  }

This script is pure read-only — it does not destroy instances, file
issues, or mutate state.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any

try:
    import yaml
except ImportError:  # pragma: no cover
    print("error: PyYAML required. pip install pyyaml", file=sys.stderr)
    sys.exit(1)


HERE = Path(__file__).resolve().parent
PLAN_PATH = HERE / "run_plan.yaml"


def _safe_load_json(path: Path) -> Any | None:
    if not path.exists():
        return None
    try:
        with open(path) as fp:
            return json.load(fp)
    except json.JSONDecodeError:
        return None


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    if not path.exists():
        return out
    with open(path) as fp:
        for line in fp:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return out


def _safe_model(hf_name: str) -> str:
    return hf_name.replace("/", "--")


def _load_plan() -> dict[str, Any]:
    with open(PLAN_PATH) as fp:
        return yaml.safe_load(fp)


def _classify_severity(release_blocker: bool, is_regression: bool) -> str:
    if release_blocker:
        return "release_blocker"
    if is_regression:
        return "regression"
    return "warn"


def _baseline_path(baseline_dir: Path, cell_id: str) -> Path:
    return baseline_dir / f"{cell_id}.json"


def _percentile_get(metrics: dict[str, Any], dotted: str) -> float | None:
    """Index into the nested ServingBenchmarkOutput structure by dotted path."""
    parts = dotted.split(".")
    cur: Any = metrics
    for p in parts:
        if not isinstance(cur, dict) or p not in cur:
            return None
        cur = cur[p]
    if isinstance(cur, (int, float)):
        return float(cur)
    return None


# Map plan-yaml threshold keys → dotted paths into a ServingBenchmarkOutput
# scenario record. Adjust here if the schema changes.
METRIC_PATHS: dict[str, str] = {
    "ttft_p50": "ttft.p50_ms",
    "ttft_p99": "ttft.p99_ms",
    "tpot_p50": "tpot.p50_ms",
    "tpot_p99": "tpot.p99_ms",
    "output_tokens_per_second": "output_tokens_per_second",
    "prefix_cache_hit_ratio": "prefix_cache_hit_ratio",
}

# For these metrics, HIGHER is better — flip the comparison.
HIGHER_IS_BETTER = {"output_tokens_per_second", "prefix_cache_hit_ratio"}


def _fix_mapping_for(plan: dict[str, Any], signal: str) -> dict[str, Any] | None:
    for entry in plan.get("fix_mappings", []):
        if entry.get("signal") == signal:
            return entry
    return None


def _regression_finding(
    metric_key: str,
    cell_id: str,
    candidate: float,
    baseline: float,
    threshold: dict[str, Any],
    plan: dict[str, Any],
    history: list[dict[str, Any]],
) -> dict[str, Any] | None:
    """Return a regression finding for `metric_key` or None if not regressed."""
    pct = threshold.get("pct")
    abs_drop = threshold.get("absolute_drop")
    higher_better = metric_key in HIGHER_IS_BETTER

    delta = candidate - baseline
    pct_change = (delta / baseline) if baseline != 0 else float("inf")

    if higher_better:
        # Regression = candidate dropped below baseline.
        if abs_drop is not None:
            is_reg = baseline - candidate >= abs_drop
        else:
            is_reg = -pct_change >= (pct or 1.0)
    else:
        # Regression = candidate grew above baseline.
        if pct is None:
            return None
        is_reg = pct_change >= pct

    if not is_reg:
        return None

    confirms = sum(
        1
        for h in history
        if h.get(metric_key) is not None and _is_regression_value(
            h[metric_key], baseline, threshold, higher_better
        )
    )
    needed = threshold.get("confirmation_runs", 2)
    confirmed = confirms + 1 >= needed

    return {
        "signal": f"regression:{metric_key}",
        "severity": "regression" if confirmed else "warn",
        "summary": (
            f"{cell_id}: {metric_key} = {candidate:.3f} vs baseline {baseline:.3f} "
            f"(delta {delta:+.3f}, {pct_change * 100:+.1f}%)"
        ),
        "evidence": {
            "metric": metric_key,
            "candidate": candidate,
            "baseline": baseline,
            "delta": delta,
            "pct_change": pct_change,
            "threshold": threshold,
            "confirmation_runs": confirms + 1,
            "confirmations_required": needed,
            "history_used": len(history),
        },
        "fix_mapping": _fix_mapping_for(plan, f"regression:{metric_key}"),
        "confirmation_runs": confirms + 1,
    }


def _is_regression_value(
    value: float, baseline: float, threshold: dict[str, Any], higher_better: bool
) -> bool:
    pct = threshold.get("pct")
    abs_drop = threshold.get("absolute_drop")
    if higher_better:
        if abs_drop is not None:
            return baseline - value >= abs_drop
        return (baseline - value) / baseline >= (pct or 1.0) if baseline != 0 else False
    if pct is None:
        return False
    return (value - baseline) / baseline >= pct if baseline != 0 else False


def _collect_scenario_metrics(bench_json: dict[str, Any]) -> dict[str, float]:
    """Flatten a ServingBenchmarkOutput into a single scenario-summary dict.

    For multi-scenario outputs we use the worst-case (p50/p99 max,
    throughput min) per metric to keep the regression signal conservative.
    """
    scenarios = bench_json.get("scenarios") or []
    if not scenarios:
        return {}
    summary: dict[str, float] = {}
    for metric_key, path in METRIC_PATHS.items():
        higher_better = metric_key in HIGHER_IS_BETTER
        values = []
        for s in scenarios:
            v = _percentile_get(s, path)
            if v is not None:
                values.append(v)
        if not values:
            continue
        summary[metric_key] = min(values) if higher_better else max(values)
    return summary


def triage_cell(
    cell: dict[str, Any],
    run_id: str,
    results_dir: Path,
    logs_dir: Path,
    plan: dict[str, Any],
) -> list[dict[str, Any]]:
    findings: list[dict[str, Any]] = []
    safe = _safe_model(cell["hf_name"])
    engine = cell["engine"]
    cell_id = cell["cell_id"]

    bench = _safe_load_json(results_dir / f"{safe}_{engine}.json")
    ready_pre = _safe_load_json(logs_dir / f"{safe}_{engine}_ready.json")
    ready_post = _safe_load_json(logs_dir / f"{safe}_{engine}_ready_post.json")

    # ---- Release-gate signals (cannot be silenced by thresholds) ----
    gate = plan.get("release_gate", {})

    if plan.get("release_gate", {}).get("require_ready_probe", True):
        if not (isinstance(ready_pre, dict) and ready_pre.get("ready") is True):
            findings.append(
                {
                    "cell_id": cell_id,
                    "run_id": run_id,
                    "signal": "ready_probe_failed",
                    "severity": "release_blocker",
                    "summary": f"{cell_id}: server never reported ready=true",
                    "evidence": {"ready_pre": ready_pre},
                    "fix_mapping": _fix_mapping_for(plan, "ready_probe_failed"),
                    "confirmation_runs": 1,
                }
            )

    # Server-failure case: bench output is the error JSON we wrote.
    if isinstance(bench, dict) and bench.get("error"):
        findings.append(
            {
                "cell_id": cell_id,
                "run_id": run_id,
                "signal": "server_failed",
                "severity": "release_blocker",
                "summary": (
                    f"{cell_id}: server failed to start "
                    f"(reason={bench.get('error')})"
                ),
                "evidence": {
                    "log_tail": (bench.get("log_tail") or "")[:1500],
                    "log_path": bench.get("log_path"),
                },
                "fix_mapping": None,
                "confirmation_runs": 1,
            }
        )
        return findings  # nothing further to compare on

    # Fallback signal — only meaningful for rullur (other engines don't have it).
    if engine == "rullur" and isinstance(ready_post, dict):
        fb = int(ready_post.get("fallback_count") or 0)
        gate_max = int(gate.get("fallback_count_max", 0))
        if fb > gate_max:
            for op, count in (ready_post.get("fallbacks_by_op") or {}).items():
                signal = f"fallback:{op}"
                findings.append(
                    {
                        "cell_id": cell_id,
                        "run_id": run_id,
                        "signal": signal,
                        "severity": "release_blocker",
                        "summary": (
                            f"{cell_id}: {op} fell back {count}× "
                            f"(release-gate requires {gate_max})"
                        ),
                        "evidence": {
                            "op": op,
                            "count": count,
                            "total_fallback": fb,
                            "ready_post": ready_post,
                        },
                        "fix_mapping": _fix_mapping_for(plan, signal),
                        "confirmation_runs": 1,
                    }
                )

    # Error-rate gate.
    if isinstance(bench, dict) and bench.get("scenarios"):
        max_err = max(
            (float(s.get("error_rate") or 0.0) for s in bench["scenarios"]),
            default=0.0,
        )
        if max_err > float(gate.get("error_rate_max", 0.01)):
            findings.append(
                {
                    "cell_id": cell_id,
                    "run_id": run_id,
                    "signal": "error_rate_high",
                    "severity": "release_blocker",
                    "summary": f"{cell_id}: worst-scenario error_rate={max_err:.3f}",
                    "evidence": {"max_error_rate": max_err},
                    "fix_mapping": None,
                    "confirmation_runs": 1,
                }
            )

    # ---- Regression signals (compared against measured baseline) ----
    baseline_dir = Path(plan.get("baseline_dir", "results/baselines"))
    baseline = _safe_load_json(_baseline_path(baseline_dir, cell_id))
    if isinstance(bench, dict) and bench.get("scenarios") and isinstance(baseline, dict):
        candidate = _collect_scenario_metrics(bench)
        ref = _collect_scenario_metrics(baseline)
        history = (
            cell.get("history") or []
        )  # state-file history; each entry is a prior terminal result
        for metric_key, threshold in plan.get("regression_thresholds", {}).items():
            cand = candidate.get(metric_key)
            base = ref.get(metric_key)
            if cand is None or base is None:
                continue
            finding = _regression_finding(
                metric_key=metric_key,
                cell_id=cell_id,
                candidate=cand,
                baseline=base,
                threshold=threshold,
                plan=plan,
                history=[h.get("metrics") or {} for h in history if isinstance(h, dict)],
            )
            if finding is not None:
                finding["run_id"] = run_id
                finding["cell_id"] = cell_id
                findings.append(finding)

    # ---- GPU timeline anomalies (OOM, throttle clamp) ----
    timeline = _read_jsonl(logs_dir / "gpu_timeline.jsonl")
    if timeline:
        # OOM-adjacent: any sample with memory_free <= 64 MB is danger zone.
        low_mem = [
            s
            for s in timeline
            if isinstance(s.get("memory_free"), (int, float)) and s["memory_free"] <= 64
        ]
        if low_mem:
            findings.append(
                {
                    "cell_id": cell_id,
                    "run_id": run_id,
                    "signal": "gpu_low_memory",
                    "severity": "warn",
                    "summary": (
                        f"{cell_id}: GPU dropped below 64MB free in "
                        f"{len(low_mem)} samples"
                    ),
                    "evidence": {
                        "samples_below_64mb": len(low_mem),
                        "first_sample_ts_ms": low_mem[0].get("ts_ms"),
                    },
                    "fix_mapping": None,
                    "confirmation_runs": 1,
                }
            )
        throttled = [
            s
            for s in timeline
            if isinstance(s.get("clocks_throttle_reasons_active"), str)
            and s["clocks_throttle_reasons_active"] not in {"0x0", "0x0000000000000000"}
        ]
        if throttled:
            findings.append(
                {
                    "cell_id": cell_id,
                    "run_id": run_id,
                    "signal": "gpu_throttled",
                    "severity": "warn",
                    "summary": (
                        f"{cell_id}: GPU throttling reasons asserted in "
                        f"{len(throttled)} samples"
                    ),
                    "evidence": {
                        "throttled_samples": len(throttled),
                        "first_reason": throttled[0].get("clocks_throttle_reasons_active"),
                    },
                    "fix_mapping": None,
                    "confirmation_runs": 1,
                }
            )

    return findings


def cmd_run(args: argparse.Namespace) -> int:
    plan = _load_plan()
    state = json.loads((HERE / "run_state.json").read_text())

    run_id = args.run_id
    results_dir = Path(args.results_dir or f"/tmp/results/{run_id}")
    logs_dir = Path(args.logs_dir or f"/tmp/logs/{run_id}")

    all_findings: list[dict[str, Any]] = []
    for cell in state:
        if args.cell_id and cell["cell_id"] != args.cell_id:
            continue
        if cell.get("last_run_id") != run_id and not args.include_all:
            continue
        all_findings.extend(triage_cell(cell, run_id, results_dir, logs_dir, plan))

    output = {
        "run_id": run_id,
        "results_dir": str(results_dir),
        "logs_dir": str(logs_dir),
        "findings": all_findings,
    }
    if args.out:
        Path(args.out).write_text(json.dumps(output, indent=2) + "\n")
    print(json.dumps(output, indent=2))

    # Return non-zero if any release_blocker present so the orchestrator
    # can branch without re-parsing the JSON.
    has_blocker = any(f["severity"] == "release_blocker" for f in all_findings)
    return 21 if has_blocker else 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("run", help="triage a run's artifacts into findings.json")
    p.add_argument("--run-id", required=True)
    p.add_argument("--results-dir")
    p.add_argument("--logs-dir")
    p.add_argument("--cell-id", help="triage only this cell")
    p.add_argument("--include-all", action="store_true", help="ignore last_run_id match")
    p.add_argument("--out", help="write findings.json here")
    p.set_defaults(func=cmd_run)
    args = parser.parse_args()
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
