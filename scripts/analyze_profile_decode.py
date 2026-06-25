#!/usr/bin/env python3
"""analyze_profile_decode.py — parse RULLUR_PROFILE_DECODE PROF_DECODE lines.

Reads an onstart.log (or any text) on stdin or --log, parses lines of the form

    PROF_DECODE batch=<B> host_us=<H> launch_us=<L> kernel_us=<K>

and reports per-batch + overall stats (count, min, p50, p95, max, mean) for
host_us / launch_us / kernel_us, plus the derived total_us = host+launch+kernel
and the share each region takes of total. Used to confirm whether per-step
overhead (host + launch) dominates decode TPOT — see
docs/findings/PAGED_DECODE_KERNEL_IS_BATCHED.md + DECISIONS D025.

Usage:
    python3 scripts/analyze_profile_decode.py --log /path/to/onstart.log
    b2_helper.py get cells/<run_id>/<cell_id>/onstart.log - | python3 scripts/analyze_profile_decode.py
"""
import argparse
import re
from statistics import mean, median

_LINE = re.compile(
    r"PROF_DECODE batch=(\d+) host_us=(\d+) launch_us=(\d+) kernel_us=(\d+)"
)


def pct(sorted_vals, p):
    if not sorted_vals:
        return 0
    k = max(0, min(len(sorted_vals) - 1, int(round((p / 100.0) * (len(sorted_vals) - 1)))))
    return sorted_vals[k]


def stats(vals):
    s = sorted(vals)
    return {
        "n": len(s),
        "min": s[0] if s else 0,
        "p50": pct(s, 50),
        "p95": pct(s, 95),
        "max": s[-1] if s else 0,
        "mean": int(round(mean(s))) if s else 0,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--log", help="path to onstart.log; default reads stdin")
    args = ap.parse_args()
    import sys
    if args.log:
        fh = open(args.log, errors="replace")
    else:
        fh = sys.stdin
    buckets = {}  # batch -> {"host":[],"launch":[],"kernel":[]}
    n_lines = 0
    for line in fh:
        m = _LINE.search(line)
        if not m:
            continue
        b = int(m.group(1))
        h, l, k = int(m.group(2)), int(m.group(3)), int(m.group(4))
        d = buckets.setdefault(b, {"host": [], "launch": [], "kernel": [], "total": []})
        d["host"].append(h)
        d["launch"].append(l)
        d["kernel"].append(k)
        d["total"].append(h + l + k)
        n_lines += 1
    if fh is not sys.stdin:
        fh.close()
    if not buckets:
        print("no PROF_DECODE lines found")
        return
    print(f"parsed {n_lines} PROF_DECODE lines across {len(buckets)} batch size(s)\n")
    for b in sorted(buckets):
        d = buckets[b]
        print(f"=== batch={b} (n={len(d['host'])}) ===")
        for region in ("host", "launch", "kernel", "total"):
            st = stats(d[region])
            print(
                f"  {region:7s} min={st['min']:6d} p50={st['p50']:6d} "
                f"p95={st['p95']:6d} max={st['max']:6d} mean={st['mean']:6d} us"
            )
        # share of total (mean)
        tm = stats(d["total"])["mean"] or 1
        hm, lm, km = stats(d["host"])["mean"], stats(d["launch"])["mean"], stats(d["kernel"])["mean"]
        print(
            f"  share   host={hm * 100 / tm:5.1f}%  launch={lm * 100 / tm:5.1f}%  "
            f"kernel={km * 100 / tm:5.1f}%  (of mean total {tm} us)"
        )
        # per-token decode: multi_step_size=3 -> 3 forwards/token. Approx
        # per-token TPOT contribution = total_mean/3 (if multi_step=3).
        print(f"  approx TPOT/step (total_mean) = {tm} us = {tm/1000:.2f} ms")
        print()


if __name__ == "__main__":
    main()