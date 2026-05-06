#!/usr/bin/env python3
"""resume_grid.py — Resume benchmark grid from Hetzner object storage state.

Downloads existing results, identifies missing model × engine combinations,
and outputs a resume plan.

Usage:
    python scripts/resume_grid.py \
        --run-id 20250430-rtx4090 \
        --results-dir ./results \
        --output resume_plan.json

    # Then pass the resume plan to vast_test_payload.sh:
    export MODELS="$(jq -r '.remaining_models | join(\" \")' resume_plan.json)"
    export SKIP_ENGINES="$(jq -r '.completed_engines[] | \"\(.model):\(.engine)\"' resume_plan.json)"
"""

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

from generate_grid import MODEL_GRID, ENGINES, safe_model_name

BUCKET = os.environ.get("HETZNER_BUCKET", "rullur-benchmark-grid")
ENDPOINT = os.environ.get("HETZNER_ENDPOINT", "")
ACCESS_KEY = os.environ.get("HETZNER_ACCESS_KEY", "")
SECRET_KEY = os.environ.get("HETZNER_SECRET_KEY", "")


def rclone_ls(remote_path: str) -> list[str]:
    """List files via rclone lsf."""
    config = f"""[hetzner]
type = s3
provider = Other
env_auth = false
access_key_id = {ACCESS_KEY}
secret_access_key = {SECRET_KEY}
endpoint = {ENDPOINT}
"""
    config_file = "/tmp/rclone_resume.conf"
    with open(config_file, "w") as f:
        f.write(config)

    env = os.environ.copy()
    env["RCLONE_CONFIG"] = config_file
    proc = subprocess.run(
        ["rclone", "lsf", f"hetzner:{BUCKET}/{remote_path}"],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(f"rclone error: {proc.stderr}", file=sys.stderr)
        return []
    return [line.strip() for line in proc.stdout.splitlines() if line.strip()]


def download_results(run_id: str, local_dir: str) -> None:
    """Download results for a run_id from Hetzner."""
    config = f"""[hetzner]
type = s3
provider = Other
env_auth = false
access_key_id = {ACCESS_KEY}
secret_access_key = {SECRET_KEY}
endpoint = {ENDPOINT}
"""
    config_file = "/tmp/rclone_resume.conf"
    with open(config_file, "w") as f:
        f.write(config)

    env = os.environ.copy()
    env["RCLONE_CONFIG"] = config_file
    os.makedirs(local_dir, exist_ok=True)
    proc = subprocess.run(
        ["rclone", "copy", f"hetzner:{BUCKET}/results/{run_id}", local_dir, "--checksum"],
        env=env,
        capture_output=True,
        text=True,
    )
    if proc.returncode != 0:
        print(f"rclone download error: {proc.stderr}", file=sys.stderr)


def check_completeness(results_dir: str) -> dict[str, Any]:
    """Check which model × engine combos have results."""
    completed: list[dict[str, str]] = []
    missing: list[dict[str, str]] = []

    for entry in MODEL_GRID:
        model = entry["model"]
        safe = safe_model_name(model)
        for engine in ENGINES:
            # Check bench result
            bench_path = Path(results_dir) / f"{safe}_{engine}.json"
            # Check correctness result
            correct_path = Path(results_dir) / f"{safe}_{engine}_correct.json"

            if bench_path.exists() and correct_path.exists():
                # Validate JSON is not an error placeholder
                try:
                    with open(bench_path) as f:
                        data = json.load(f)
                    if "error" in data and data.get("error"):
                        missing.append({"model": model, "engine": engine, "reason": "error_placeholder"})
                    else:
                        completed.append({"model": model, "engine": engine})
                except json.JSONDecodeError:
                    missing.append({"model": model, "engine": engine, "reason": "invalid_json"})
            else:
                missing.append({"model": model, "engine": engine, "reason": "missing_files"})

    # Group missing by model for easy resumption
    models_with_missing: set[str] = set()
    for m in missing:
        models_with_missing.add(m["model"])

    return {
        "total_cells": len(MODEL_GRID) * len(ENGINES),
        "completed_count": len(completed),
        "missing_count": len(missing),
        "completed": completed,
        "missing": missing,
        "remaining_models": sorted(models_with_missing),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Resume benchmark grid from Hetzner")
    parser.add_argument("--run-id", required=True, help="Run ID to resume")
    parser.add_argument("--results-dir", default="./results", help="Local results directory")
    parser.add_argument("--output", default="resume_plan.json", help="Resume plan output")
    parser.add_argument("--skip-download", action="store_true", help="Assume local results are current")
    args = parser.parse_args()

    if not all([ENDPOINT, ACCESS_KEY, SECRET_KEY]):
        print("error: HETZNER_ENDPOINT, HETZNER_ACCESS_KEY, HETZNER_SECRET_KEY required", file=sys.stderr)
        sys.exit(1)

    if not args.skip_download:
        print(f"Downloading existing results for run {args.run_id}...")
        download_results(args.run_id, args.results_dir)

    plan = check_completeness(args.results_dir)
    plan["run_id"] = args.run_id

    with open(args.output, "w") as f:
        json.dump(plan, f, indent=2)

    print(f"Resume plan written to {args.output}")
    print(f"  Completed: {plan['completed_count']} / {plan['total_cells']}")
    print(f"  Missing:   {plan['missing_count']} / {plan['total_cells']}")
    print(f"  Remaining models: {len(plan['remaining_models'])}")
    for m in plan["remaining_models"]:
        missing_engines = [x["engine"] for x in plan["missing"] if x["model"] == m]
        print(f"    {m}: missing {', '.join(missing_engines)}")


if __name__ == "__main__":
    main()
