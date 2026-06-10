#!/usr/bin/env python3
"""Backblaze B2 sync wrapper (rclone native b2 backend).

Mirrors the bucket layout defined in the benchmark grid plan.

Usage:
    # Download snapshots and models
    python scripts/b2_sync.py down --snapshots --models tinyllama --corpus

    # Upload results and traces for a run
    python scripts/b2_sync.py up --run-id 20250430-rtx4090

Environment:
    B2_APPLICATION_KEY_ID   — required (Backblaze keyID)
    B2_APPLICATION_KEY      — required (Backblaze applicationKey)
    B2_BUCKET               — bucket name (default: rullur-bench)
"""

import argparse
import os
import subprocess
import sys
from pathlib import Path

BUCKET = os.environ.get("B2_BUCKET", "rullur-bench")
KEY_ID = os.environ.get("B2_APPLICATION_KEY_ID", "")
APP_KEY = os.environ.get("B2_APPLICATION_KEY", "")

REMOTE_NAME = "b2"


def rclone_config() -> str:
    """Return a minimal rclone config string for B2 native backend."""
    return f"""[{REMOTE_NAME}]
type = b2
account = {KEY_ID}
key = {APP_KEY}
hard_delete = true
"""


def run_rclone(*args: str) -> subprocess.CompletedProcess:
    """Run rclone with temporary config."""
    config_dir = Path("/tmp/rclone_b2")
    config_dir.mkdir(parents=True, exist_ok=True)
    config_file = config_dir / "rclone.conf"
    config_file.write_text(rclone_config())

    env = os.environ.copy()
    env["RCLONE_CONFIG"] = str(config_file)

    cmd = ["rclone"] + list(args)
    return subprocess.run(cmd, env=env, capture_output=True, text=True)


def cmd_down(args: argparse.Namespace) -> int:
    """Download artifacts from B2."""
    errors = []

    if args.snapshots:
        rc = run_rclone(
            "copy", f"{REMOTE_NAME}:{BUCKET}/snapshots", "./snapshots",
            "--checksum", "--progress", "-P",
        )
        if rc.returncode != 0:
            errors.append(f"snapshots: {rc.stderr}")

    if args.models:
        for model in args.models:
            rc = run_rclone(
                "copy", f"{REMOTE_NAME}:{BUCKET}/models/{model}", f"./models/{model}",
                "--checksum", "--progress", "-P",
            )
            if rc.returncode != 0:
                errors.append(f"model {model}: {rc.stderr}")

    if args.corpus:
        rc = run_rclone(
            "copy", f"{REMOTE_NAME}:{BUCKET}/benchmark-corpus", "./benchmark-corpus",
            "--checksum", "--progress", "-P",
        )
        if rc.returncode != 0:
            errors.append(f"corpus: {rc.stderr}")

    if args.traces and args.run_id:
        rc = run_rclone(
            "copy", f"{REMOTE_NAME}:{BUCKET}/traces/{args.run_id}", f"./traces/{args.run_id}",
            "--checksum", "--progress", "-P",
        )
        if rc.returncode != 0:
            errors.append(f"traces: {rc.stderr}")

    if errors:
        print("Sync down errors:", file=sys.stderr)
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        return 1
    return 0


def cmd_up(args: argparse.Namespace) -> int:
    """Upload results and traces to B2."""
    if not args.run_id:
        print("error: --run-id required for up", file=sys.stderr)
        return 1

    errors = []

    results_dir = Path("./results") / args.run_id
    if results_dir.exists():
        rc = run_rclone(
            "copy", str(results_dir), f"{REMOTE_NAME}:{BUCKET}/results/{args.run_id}",
            "--checksum", "--progress", "-P",
        )
        if rc.returncode != 0:
            errors.append(f"results: {rc.stderr}")

    traces_dir = Path("./traces") / args.run_id
    if traces_dir.exists():
        rc = run_rclone(
            "copy", str(traces_dir), f"{REMOTE_NAME}:{BUCKET}/traces/{args.run_id}",
            "--checksum", "--progress", "-P",
        )
        if rc.returncode != 0:
            errors.append(f"traces: {rc.stderr}")

    if errors:
        print("Sync up errors:", file=sys.stderr)
        for e in errors:
            print(f"  {e}", file=sys.stderr)
        return 1
    return 0


def cmd_list(args: argparse.Namespace) -> int:
    """List bucket contents."""
    prefix = args.prefix or ""
    rc = run_rclone("lsf", f"{REMOTE_NAME}:{BUCKET}/{prefix}")
    if rc.returncode != 0:
        print(f"error: {rc.stderr}", file=sys.stderr)
        return 1
    print(rc.stdout)
    return 0


def main() -> None:
    parser = argparse.ArgumentParser(description="Backblaze B2 sync")
    sub = parser.add_subparsers(dest="command", required=True)

    down = sub.add_parser("down", help="Download from bucket")
    down.add_argument("--snapshots", action="store_true", help="Download snapshots/")
    down.add_argument("--models", nargs="*", default=[], help="Model IDs to download")
    down.add_argument("--corpus", action="store_true", help="Download benchmark-corpus/")
    down.add_argument("--traces", action="store_true", help="Download traces/")
    down.add_argument("--run-id", default=None, help="Run ID for traces")

    up = sub.add_parser("up", help="Upload to bucket")
    up.add_argument("--run-id", required=True, help="Run ID")

    listp = sub.add_parser("list", help="List bucket contents")
    listp.add_argument("--prefix", default="", help="Path prefix")

    args = parser.parse_args()

    if not all([KEY_ID, APP_KEY]):
        print("error: B2_APPLICATION_KEY_ID and B2_APPLICATION_KEY required", file=sys.stderr)
        sys.exit(1)

    if not BUCKET.startswith("rullur-"):
        print(f"error: B2_BUCKET must start with 'rullur-' (got '{BUCKET}')", file=sys.stderr)
        sys.exit(1)

    if args.command == "down":
        sys.exit(cmd_down(args))
    elif args.command == "up":
        sys.exit(cmd_up(args))
    elif args.command == "list":
        sys.exit(cmd_list(args))


if __name__ == "__main__":
    main()
