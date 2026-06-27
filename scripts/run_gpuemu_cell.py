#!/usr/bin/env python3
"""run_gpuemu_cell.py — drive a custom gpuemu onstart on a cheap instance.

A thin launcher that REUSES run_cell.py's battle-tested plumbing (offer search,
instance create, marker poll, destroy, ledger — including the billing-safety
`finally: destroy`) but runs an arbitrary gpuemu onstart script instead of the
benchmark payload. Used for GPU-less numpy differentials (e.g.
gpuemu/diff_qwen_forward.py) that only need CPU + the model from B2.

Usage:
    python3 scripts/run_gpuemu_cell.py \
        --onstart gpuemu/gpuemu_qwen_forward_onstart.sh \
        --result-prefix-glob qwen-forward-fuzz \
        --tier 3060 --max-dph 0.30 --wallclock-min 30

Env: same as run_cell.py (B2_*, VAST_AI_API_KEY).
"""
from __future__ import annotations

import argparse
import base64
import sys
from pathlib import Path

import run_cell  # reuse its functions + module globals

HERE = Path(__file__).resolve().parent


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--onstart", required=True, help="path to the onstart .sh")
    ap.add_argument("--cell-id", default="gpuemu-fuzz")
    ap.add_argument("--run-id", default=None)
    ap.add_argument("--tier", default="3060", choices=list(run_cell.TIER_FILTERS))
    ap.add_argument("--max-dph", type=float, default=0.30)
    ap.add_argument("--hard-cap-usd", type=float, default=1.00)
    ap.add_argument("--wallclock-min", type=int, default=30)
    ap.add_argument("--poll-min", type=int, default=40)
    ap.add_argument("--skip-offers", default="")
    args = ap.parse_args()

    run_cell._check_env()
    import datetime as dt
    run_id = args.run_id or f"{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S')}-gpuemu"
    label = f"rullur:{run_id}"
    # The onstart writes its marker to cells/<RUN_ID>/<result-prefix>/marker.txt.
    marker_key = f"cells/{run_id}/qwen-forward-fuzz/marker.txt"
    marker_remote = f"b2:{run_cell.BUCKET}/{marker_key}"

    onstart_body = Path(args.onstart).read_text()
    onstart_b64 = base64.b64encode(onstart_body.encode()).decode()

    # b2_helper.py shipped to the instance via B2_HELPER_B64 (the canonical
    # pattern — decoded at onstart top, zero rclone dependency for the result
    # marker + log pulls). See memory: vast-ai-onstart-limit-b2-helper.
    b2_helper_b64 = base64.b64encode((HERE / "b2_helper.py").read_bytes()).decode()

    env = {
        "B2_APPLICATION_KEY_ID": run_cell.KEY_ID,
        "B2_APPLICATION_KEY": run_cell.APP_KEY,
        "B2_BUCKET": run_cell.BUCKET,
        "B2_HELPER_B64": b2_helper_b64,
        "RUN_ID": run_id,
    }
    payload = {
        "client_id": "me",
        "image": "pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel",
        "disk": 60,
        "label": label,
        "env": env,
        "onstart": f"echo '{onstart_b64}' | base64 -d > /onstart.sh && bash /onstart.sh",
        "runtype": "ssh",
    }

    skip_ids = {int(x) for x in args.skip_offers.split(",") if x.strip()}
    offer = run_cell.find_gpu_offer(args.tier, args.max_dph, skip_offers=skip_ids)
    if offer is None:
        print(f"error: no {args.tier} offers <= ${args.max_dph}/hr", file=sys.stderr)
        return 1
    dph = float(offer.get("dph_total", 0.0))
    projected = dph * (args.wallclock_min / 60.0)
    if projected > args.hard_cap_usd:
        run_cell._log("hard_cap_would_breach", projected=projected, cap=args.hard_cap_usd)
        return 1
    run_cell._log("offer_selected", offer_id=offer["id"], gpu=offer.get("gpu_name"),
                  dph=dph, projected_max_cost_usd=projected)

    import requests
    resp = requests.put(f"{run_cell.VAST_API_URL}/asks/{offer['id']}/",
                        headers=run_cell._vast_headers(), json=payload, timeout=30)
    if resp.status_code != 200 or not resp.json().get("success"):
        run_cell._log("create_fail", status=resp.status_code, body=resp.text[:400])
        return 1
    iid = resp.json().get("new_contract")
    run_cell._log("instance_created", instance_id=iid, dph=dph)

    try:
        marker = run_cell.poll_marker(marker_remote, args.poll_min)
        if marker:
            run_cell._log("marker_received", body=marker)
            print(f"\nMARKER: {marker}")
        else:
            run_cell._log("poll_timeout", remote=marker_remote)
            print("TIMEOUT: no marker", file=sys.stderr)
    finally:
        run_cell.destroy_instance(iid)
        cost = dph * (args.wallclock_min / 60.0)
        run_cell.append_ledger(iid, cost, run_id, args.cell_id)
        print(f"run_id={run_id} (result under cells/{run_id}/qwen-forward-fuzz/)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
