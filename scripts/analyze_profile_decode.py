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

# groups: 1=batch 2=reset 3=prepare 4=upload 5=host 6=launch 7=kernel
#         8=launch_overhead (added by b6039a7 CUDA-event split; absent on older logs)
_LINE = re.compile(
    r"PROF_DECODE batch=(\d+)"
    r"(?: reset_us=(\d+))?(?: prepare_us=(\d+))?(?: upload_us=(\d+))?"
    r" host_us=(\d+) launch_us=(\d+) kernel_us=(\d+)"
    r"(?: launch_overhead_us=(\d+))?"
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
    has_overhead = False
    for line in fh:
        m = _LINE.search(line)
        if not m:
            continue
        b = int(m.group(1))
        # groups: 2=reset 3=prepare 4=upload 5=host 6=launch 7=kernel
        #         8=launch_overhead
        reset, prepare, upload = m.group(2), m.group(3), m.group(4)
        h, l, k = int(m.group(5)), int(m.group(6)), int(m.group(7))
        lo = m.group(8)
        if reset is not None:
            has_fine = True
        if lo is not None:
            has_overhead = True
        d = buckets.setdefault(
            b,
            {
                "host": [], "launch": [], "kernel": [], "total": [],
                "reset": [], "prepare": [], "upload": [],
                "launch_overhead": [],
            },
        )
        d["host"].append(h)
        d["launch"].append(l)
        d["kernel"].append(k)
        # run_with_graph is synchronous (executor.execute syncs), so launch_us
        # ALREADY includes kernel_us (and launch_overhead_us = launch_us -
        # kernel_us). total must NOT add kernel again. Old logs where kernel_us
        # was the buggy 0 are unaffected (host+launch+0 == host+launch).
        d["total"].append(h + l)
        if reset is not None:
            d["reset"].append(int(reset))
            d["prepare"].append(int(prepare))
            d["upload"].append(int(upload))
        if lo is not None:
            d["launch_overhead"].append(int(lo))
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
        regions = regions + ("host", "launch", "kernel", "launch_overhead", "total")
        for region in regions:
            if not d[region]:
                continue
            st = stats(d[region])
            print(
                f"  {region:7s} min={st['min']:6d} p50={st['p50']:6d} "
                f"p95={st['p95']:6d} max={st['max']:6d} mean={st['mean']:6d} us"
            )
        # shares: host + launch are the additive components of total
        # (run_with_graph is synchronous, so launch ALREADY includes kernel;
        # kernel + launch_overhead are a sub-breakdown OF launch, not of total).
        tm = stats(d["total"])["mean"] or 1
        def sh(r):
            v = stats(d[r])["mean"]
            return f"{r}={v * 100 / tm:5.1f}%"
        parts = []
        if has_fine:
            parts += [sh("reset"), sh("prepare"), sh("upload")]
        parts += [sh("host"), sh("launch")]
        print(f"  share   {'  '.join(parts)}  (of mean total {tm} us)")
        # sub-breakdown of launch: kernel (GPU work) vs launch_overhead (host issuance)
        if has_overhead and d["launch_overhead"]:
            lm = stats(d["launch"])["mean"] or 1
            km = stats(d["kernel"])["mean"]
            om = stats(d["launch_overhead"])["mean"]
            print(
                f"  launch breakdown: kernel={km * 100 / lm:5.1f}%  "
                f"launch_overhead={om * 100 / lm:5.1f}%  (of launch {lm} us)"
            )
        # per-token decode: multi_step_size=3 -> 3 forwards/token. Approx
        # per-token TPOT contribution = total_mean/3 (if multi_step=3).
        print(f"  approx TPOT/step (total_mean) = {tm} us = {tm/1000:.2f} ms")
        print()


if __name__ == "__main__":
    main()