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
    r"PROF_DECODE batch=(\d+)"
    r"(?: reset_us=(\d+))?(?: prepare_us=(\d+))?(?: upload_us=(\d+))?"
    r" host_us=(\d+) launch_us=(\d+) kernel_us=(\d+)"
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
    buckets = {}  # batch -> {region: [us]}
    n_lines = 0
    has_fine = False
    for line in fh:
        m = _LINE.search(line)
        if not m:
            continue
        b = int(m.group(1))
        # groups: 2=reset 3=prepare 4=upload 5=host 6=launch 7=kernel
        reset, prepare, upload = m.group(2), m.group(3), m.group(4)
        h, l, k = int(m.group(5)), int(m.group(6)), int(m.group(7))
        if reset is not None:
            has_fine = True
        d = buckets.setdefault(
            b,
            {
                "host": [], "launch": [], "kernel": [], "total": [],
                "reset": [], "prepare": [], "upload": [],
            },
        )
        d["host"].append(h)
        d["launch"].append(l)
        d["kernel"].append(k)
        d["total"].append(h + l + k)
        if reset is not None:
            d["reset"].append(int(reset))
            d["prepare"].append(int(prepare))
            d["upload"].append(int(upload))
        n_lines += 1
    if fh is not sys.stdin:
        fh.close()
    if not buckets:
        print("no PROF_DECODE lines found")
        return
    fine = "(fine host split: reset/prepare/upload)" if has_fine else "(coarse: host only)"
    print(f"parsed {n_lines} PROF_DECODE lines across {len(buckets)} batch size(s) {fine}\n")
    for b in sorted(buckets):
        d = buckets[b]
        print(f"=== batch={b} (n={len(d['host'])}) ===")
        regions = ("reset", "prepare", "upload") if has_fine else ()
        regions = regions + ("host", "launch", "kernel", "total")
        for region in regions:
            if not d[region]:
                continue
            st = stats(d[region])
            print(
                f"  {region:7s} min={st['min']:6d} p50={st['p50']:6d} "
                f"p95={st['p95']:6d} max={st['max']:6d} mean={st['mean']:6d} us"
            )
        # share of total (mean)
        tm = stats(d["total"])["mean"] or 1
        def sh(r):
            v = stats(d[r])["mean"]
            return f"{r}={v * 100 / tm:5.1f}%"
        parts = []
        if has_fine:
            parts += [sh("reset"), sh("prepare"), sh("upload")]
        parts += [sh("host"), sh("launch"), sh("kernel")]
        print(f"  share   {'  '.join(parts)}  (of mean total {tm} us)")
        # per-token decode: multi_step_size=3 -> 3 forwards/token. Approx
        # per-token TPOT contribution = total_mean/3 (if multi_step=3).
        print(f"  approx TPOT/step (total_mean) = {tm} us = {tm/1000:.2f} ms")
        print()


if __name__ == "__main__":
    main()