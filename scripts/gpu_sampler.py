#!/usr/bin/env python3
"""gpu_sampler.py — Background nvidia-smi sampler.

Polls `nvidia-smi --query-gpu=...` at a fixed interval and writes one JSONL
record per sample. Designed to run in the background during a vast.ai
benchmark so post-run analysis can correlate latency anomalies with:

  * GPU memory pressure (memory.used / memory.total / memory.free)
  * Thermal throttling (temperature.gpu, throttle reasons)
  * Power-cap clipping (power.draw vs power.limit)
  * Utilization saturation (utilization.gpu / utilization.memory)
  * Clock-step changes (clocks.current.sm / clocks.current.mem)

The output JSONL is consumed by grid analysis tooling; each line is a
self-contained record with a precise timestamp, so concatenation across
multiple runs is safe.

Usage:
  python3 scripts/gpu_sampler.py \\
      --output /tmp/logs/RUN_ID/gpu_timeline.jsonl \\
      --interval-s 1.0 \\
      --run-id RUN_ID

The process exits cleanly on SIGTERM/SIGINT so the orchestrator's `kill`
in cleanup() doesn't truncate the last record mid-write. Sampling errors
are logged to stderr but do not stop the loop — vast.ai instances can have
nvidia-smi blip during heavy GPU activity, and we'd rather keep sampling.
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from typing import Optional


# Fields requested from nvidia-smi --query-gpu. Order matters — must match
# the parsing below. Picked for vast.ai relevance: every field here either
# diagnoses a slowdown or proves the absence of one.
NV_FIELDS = [
    "index",
    "name",
    "memory.used",  # MB
    "memory.free",  # MB
    "memory.total",  # MB
    "utilization.gpu",  # %
    "utilization.memory",  # %
    "temperature.gpu",  # C
    "power.draw",  # W
    "power.limit",  # W
    "clocks.current.sm",  # MHz
    "clocks.current.memory",  # MHz
    "fan.speed",  # %
    "pstate",  # P0..P15
    "clocks_throttle_reasons.active",  # bitmask hex
]


_STOP = False


def _handle_signal(signum, _frame):  # pylint: disable=unused-argument
    global _STOP  # noqa: PLW0603
    _STOP = True


def parse_value(field: str, raw: str) -> object:
    """Convert nvidia-smi CSV value to a typed JSON value.

    `nvidia-smi --query-gpu=... --format=csv,noheader,nounits` returns
    plain decimal strings for numeric fields; "[Not Supported]" for
    unsupported ones. We map both to clean JSON: int/float for numerics,
    null for unsupported, original string for opaque fields like name.
    """
    s = raw.strip()
    if s == "[Not Supported]" or s == "[N/A]" or s == "":
        return None
    if field in {"name", "pstate", "clocks_throttle_reasons.active"}:
        return s
    # All other fields are numeric (units stripped via --format=...,nounits).
    try:
        if "." in s:
            return float(s)
        return int(s)
    except ValueError:
        # Unexpected non-numeric; preserve as string so we don't lose it.
        return s


def sample_once(timestamp_ms: int, run_id: Optional[str], host: Optional[str]) -> list[dict]:
    """Run nvidia-smi once and return one dict per GPU."""
    query = ",".join(NV_FIELDS)
    cmd = [
        "nvidia-smi",
        f"--query-gpu={query}",
        "--format=csv,noheader,nounits",
    ]
    try:
        out = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
            timeout=5.0,
        ).stdout
    except (subprocess.CalledProcessError, subprocess.TimeoutExpired, FileNotFoundError) as exc:
        # Emit a single error record so post-run analysis can see the gap.
        return [
            {
                "ts_ms": timestamp_ms,
                "run_id": run_id,
                "host": host,
                "error": str(exc),
            }
        ]

    records = []
    for line in out.strip().splitlines():
        cols = [c for c in line.split(",")]
        if len(cols) != len(NV_FIELDS):
            # nvidia-smi added/removed a column unexpectedly — record raw.
            records.append(
                {
                    "ts_ms": timestamp_ms,
                    "run_id": run_id,
                    "host": host,
                    "raw": line,
                    "error": "column_count_mismatch",
                }
            )
            continue
        record = {"ts_ms": timestamp_ms, "run_id": run_id, "host": host}
        for field, value in zip(NV_FIELDS, cols):
            # nvidia-smi prefixes the field as-is; lower-case dots → underscores
            # so JSON keys are friendly.
            key = field.replace(".", "_")
            record[key] = parse_value(field, value)
        records.append(record)
    return records


def main() -> int:
    parser = argparse.ArgumentParser(description="Background nvidia-smi sampler")
    parser.add_argument(
        "--output",
        required=True,
        help="JSONL output file (one record per GPU per sample).",
    )
    parser.add_argument(
        "--interval-s",
        type=float,
        default=1.0,
        help="Sample interval in seconds (default 1.0).",
    )
    parser.add_argument(
        "--run-id",
        default=None,
        help="Optional run identifier embedded in each record.",
    )
    args = parser.parse_args()

    signal.signal(signal.SIGTERM, _handle_signal)
    signal.signal(signal.SIGINT, _handle_signal)

    host = os.uname().nodename if hasattr(os, "uname") else None
    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)

    # Open in append mode so a respawn doesn't truncate prior samples.
    with open(args.output, "a", buffering=1) as fp:
        while not _STOP:
            ts_ms = int(time.time() * 1000)
            for record in sample_once(ts_ms, args.run_id, host):
                fp.write(json.dumps(record, separators=(",", ":")) + "\n")
            # Sleep in 100ms slices so SIGTERM is responsive.
            elapsed = 0.0
            while not _STOP and elapsed < args.interval_s:
                time.sleep(min(0.1, args.interval_s - elapsed))
                elapsed += 0.1
    return 0


if __name__ == "__main__":
    sys.exit(main())
