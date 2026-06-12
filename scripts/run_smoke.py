#!/usr/bin/env python3
"""run_smoke.py — Minimal end-to-end rullur smoke test on a vast.ai GPU.

The full vast_test_payload.sh path needs ~22 GB of disk (rullur binary +
bench venv + vllm venv + model + corpus) and routinely hangs partway
through the extract phase on shared cheap hosts. Smoke skips everything
except what's strictly required to prove rullur boots and responds:

  rullur binary tarball (~7 MB)
  ONE model tarball (TinyLlama ~1.7 GB compressed → 4 GB extracted)
  source tarball for sibling scripts (~2 MB)

That's ~5 GB of disk peak — fits anywhere — and pulls in ~30 s on a
decent host. Total per-cell GPU time should drop to ~5 min.

Usage:
    python3 scripts/run_smoke.py \\
        --hf-name "TinyLlama/TinyLlama-1.1B-Chat-v1.0" \\
        --tier 3060 --max-dph 0.10
"""

from __future__ import annotations

import argparse
import base64
import datetime as dt
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
LEDGER_PATH = HERE / "spend_ledger.jsonl"
LOG_PATH = HERE / "preflight_log.jsonl"

VAST_API_URL = "https://console.vast.ai/api/v0"

BUCKET = os.environ.get("B2_BUCKET", "rullur-bench")
KEY_ID = os.environ.get("B2_APPLICATION_KEY_ID", "")
APP_KEY = os.environ.get("B2_APPLICATION_KEY", "")

TIER_FILTERS = {
    "3060": {"gpu_name": "RTX 3060", "min_gpu_ram_mb": 11000, "min_compute_cap": 860},
    "4090": {"gpu_name": "RTX 4090", "min_gpu_ram_mb": 22000, "min_compute_cap": 890},
    "a100": {"gpu_name": "A100",     "min_gpu_ram_mb": 40000, "min_compute_cap": 800},
    "h100": {"gpu_name": "H100",     "min_gpu_ram_mb": 80000, "min_compute_cap": 900},
}


def _log(event: str, **kv) -> None:
    rec = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(), "event": event, **kv}
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[smoke] {event} {kv}", flush=True)


def _rclone_config() -> str:
    return f"""[b2]
type = b2
account = {KEY_ID}
key = {APP_KEY}
hard_delete = true
"""


def _rclone(*args: str, timeout: int = 300) -> subprocess.CompletedProcess:
    config_dir = Path("/tmp/rclone_smoke")
    config_dir.mkdir(parents=True, exist_ok=True)
    config_file = config_dir / "rclone.conf"
    config_file.write_text(_rclone_config())
    env = os.environ.copy()
    env["RCLONE_CONFIG"] = str(config_file)
    return subprocess.run(["rclone", *args], env=env, capture_output=True, text=True, timeout=timeout)


def _check_env() -> None:
    missing = [k for k in ("B2_APPLICATION_KEY_ID", "B2_APPLICATION_KEY", "VAST_AI_API_KEY")
               if not os.environ.get(k)]
    if missing:
        print(f"error: missing env vars: {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)
    if not BUCKET.startswith("rullur-"):
        print(f"error: B2_BUCKET must start with 'rullur-' (got '{BUCKET}')", file=sys.stderr)
        sys.exit(1)


def _vast_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {os.environ['VAST_AI_API_KEY']}"}


def find_gpu_offer(tier: str, max_dph: float, skip: set[int]) -> dict | None:
    """Pick the cheapest verified offer that is also reliable.

    We've burned through several cheap-but-flaky hosts (image-pull stalls,
    onstart-never-fires, mid-tar hangs). The vast.ai marketplace exposes:
      - reliability2: rolling host-uptime probability (1.0 best)
      - disk_bw    : MB/s disk bandwidth — low values correlate with
                     the hang-during-tar failure mode we kept hitting.

    Require reliability2 >= 0.99 and disk_bw >= 500 MB/s — still cheap on
    the 3060 tier (plenty of offers at $0.06-$0.12/hr meet both).

    `cuda_max_good >= 12.4`: the rullur binary is built inside
    pytorch:2.4.0-cuda12.4-cudnn9-devel, which links cudart 12.4. Hosts
    with an older driver (cuda_max_good=12.2, driver=535.x) load the
    binary but fail at the first `cudaStreamCreate` with
    "Failed to create CUDA stream" because the runtime can't talk to the
    older driver. Filter those out at offer time rather than wasting
    a $0.005 instance discovering it the hard way.
    """
    f = TIER_FILTERS[tier]
    query = {
        "verified": {"eq": True}, "external": {"eq": False}, "rentable": {"eq": True},
        "dph_total": {"lte": max_dph}, "disk_space": {"gte": 50},
        "gpu_ram": {"gte": f["min_gpu_ram_mb"]}, "cuda_max_good": {"gte": 12.4},
        "compute_cap": {"gte": f["min_compute_cap"]}, "gpu_name": {"eq": f["gpu_name"]},
        "reliability2": {"gte": 0.99},
        "disk_bw": {"gte": 500},
        "order": [["dph_total", "asc"]], "type": "ask",
    }
    resp = requests.get(f"{VAST_API_URL}/bundles/", headers=_vast_headers(),
                        params={"q": json.dumps(query)}, timeout=30)
    resp.raise_for_status()
    offers = [o for o in resp.json().get("offers", []) if o["id"] not in skip]
    return offers[0] if offers else None


def latest_rullur_tarball() -> str:
    """Find the most recently built rullur binary tarball in B2.

    The filename suffix is a git SHA, which sorts alphabetically — not
    chronologically. A build with sha=0c574cc would otherwise lose to an
    older sha=d17e613. Use `rclone lsf --format tp` so we get
    (timestamp, path) and pick the highest timestamp; fall back to
    reverse-alphabetic if the format string isn't honored by this rclone
    version.
    """
    rc = _rclone("lsf", f"b2:{BUCKET}/snapshots/", "--max-depth", "1",
                 "--format", "tp", "--separator", "|")
    candidates: list[tuple[str, str]] = []
    for line in rc.stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        if "|" in line:
            ts, name = line.split("|", 1)
        else:
            ts, name = "", line
        name = name.rstrip("/")
        if name.startswith("rullur-cuda-release-") and name.endswith(".tar.gz"):
            candidates.append((ts, name))
    if not candidates:
        print("error: no rullur-cuda-release-*.tar.gz in b2 snapshots/", file=sys.stderr)
        sys.exit(1)
    # Sort by (timestamp DESC, name DESC). Empty ts falls to the bottom.
    candidates.sort(key=lambda x: (x[0] or "", x[1]), reverse=True)
    return candidates[0][1]


def upload_smoke_script_to_b2() -> None:
    """Push the local smoke_rullur.sh to B2 so the onstart can pull it.

    Inlining as base64 blew past vast.ai's 16 KB onstart-args limit once
    the config-generator grew. Keeping the script in B2 means the
    onstart blob stays tiny and we don't have to round-trip a new
    snapshot-src tarball every time we tweak the script.
    """
    src = HERE / "smoke_rullur.sh"
    remote = f"b2:{BUCKET}/smoke-scripts/smoke_rullur.sh"
    rc = _rclone("copyto", str(src), remote, "--checksum")
    if rc.returncode != 0:
        raise RuntimeError(f"failed to upload smoke_rullur.sh to B2: {rc.stderr}")
    _log("smoke_script_uploaded", remote=remote)


def build_onstart(*, run_id: str, hf_name: str, rullur_tar: str, marker_key: str) -> str:
    safe_model = hf_name.replace("/", "--")
    return f"""#!/usr/bin/env bash
set -euxo pipefail
exec > >(tee -a /var/log/rullur_smoke.log) 2>&1
echo "=== rullur smoke $(date -u +%FT%TZ) ==="

apt-get update -y
# unzip is critical: the rclone installer downloads a zip and silently
# fails its post-install step without `unzip`/`7z`/`busybox`. Combined with
# `set -e` upstream, that killed the entire onstart on every prior smoke
# attempt (cpu briefly hit ~58% then fell to 0; no log ever streamed
# because the heartbeat hadn't started yet). build_snapshot.py worked
# because its apt-get list included unzip already.
apt-get install -y --no-install-recommends curl ca-certificates unzip jq lsof psmisc procps python3
curl -sfL https://rclone.org/install.sh | bash

mkdir -p ~/.config/rclone
cat > ~/.config/rclone/rclone.conf <<EOF
[b2]
type = b2
account = ${{B2_APPLICATION_KEY_ID}}
key = ${{B2_APPLICATION_KEY}}
hard_delete = true
EOF

# Background log streamer
(
  while true; do
    sleep 20
    rclone copyto /var/log/rullur_smoke.log \\
      "b2:${{B2_BUCKET}}/smoke/{run_id}/onstart.log" --checksum 2>/dev/null || true
  done
) &
SYNC_PID=$!
trap "kill $SYNC_PID 2>/dev/null || true" EXIT

cd /root
mkdir -p models

echo "=== nvidia-smi state ==="
nvidia-smi --query-gpu=name,driver_version,compute_cap,memory.total --format=csv 2>&1 || echo "nvidia-smi not available"
echo "--- nvcc ---"
nvcc --version 2>&1 | tail -3 || echo "nvcc not in PATH"
echo "--- cudart ---"
ldconfig -p 2>/dev/null | grep -i cudart | head -3 || echo "ldconfig cudart not found"

echo "=== pull smoke_rullur.sh from B2 ==="
rclone copyto "b2:${{B2_BUCKET}}/smoke-scripts/smoke_rullur.sh" /root/smoke_rullur.sh --checksum
chmod +x /root/smoke_rullur.sh

echo "=== pull rullur binary ({rullur_tar}, ~7 MB) ==="
rclone copyto "b2:${{B2_BUCKET}}/snapshots/{rullur_tar}" /tmp/rullur.tar.gz --checksum
tar -xzf /tmp/rullur.tar.gz -C /root
rm -f /tmp/rullur.tar.gz
test -x /root/rullur || {{ echo "FAIL: no /root/rullur"; ls -la /root; exit 1; }}
file /root/rullur || true

echo "=== pull model {hf_name} (~1.7 GB) ==="
rclone copyto "b2:${{B2_BUCKET}}/models/{safe_model}.tar.gz" /tmp/model.tar.gz --checksum
mkdir -p /root/models
tar -xzf /tmp/model.tar.gz -C /root/models
rm -f /tmp/model.tar.gz
ls -la /root/models/

echo "=== disk + memory state before smoke ==="
df -h /root | head -3
free -h | head -3

echo "=== run smoke test ==="
export MODEL_PATH="/root/models/{hf_name}"
export RULLUR_BIN="/root/rullur"
export PORT="8000"
export SMOKE_LOG_DIR="/root/smoke_results"
# Hard-force CUDA graph capture off. The runtime classifier in rullur-cuda
# reads RULLUR_CUDA_ARCH/CUDA_ARCH and defaults to "cuda-ada" (sm_version=89)
# when neither is set, which incorrectly turns on graph capture on Ampere
# (sm_86) hardware. The captured decode graph then collides with
# variable-length prefill input_ids and dies with "Host copy size mismatch".
export RULLUR_DISABLE_CUDA_GRAPH="1"

set +e
bash /root/smoke_rullur.sh
RC=$?
set -e

# Upload results + log regardless of outcome
rclone copy /root/smoke_results/ "b2:${{B2_BUCKET}}/smoke/{run_id}/results/" --checksum || true
rclone copyto /var/log/rullur_smoke.log "b2:${{B2_BUCKET}}/smoke/{run_id}/onstart.log" --checksum || true

if [[ $RC -eq 0 ]]; then
    RESULT="SUCCESS rullur={rullur_tar} model={hf_name} host=$(hostname)"
else
    RESULT="FAIL rc=$RC rullur={rullur_tar} model={hf_name} host=$(hostname)"
fi
echo "$RESULT" > /tmp/marker.txt
rclone copyto /tmp/marker.txt "b2:${{B2_BUCKET}}/{marker_key}" --checksum
echo "marker uploaded to {marker_key}"
"""


def create_instance(offer: dict, label: str, onstart_b64: str) -> int | None:
    payload = {
        "client_id": "me",
        # Match build_snapshot.py exactly — that script ran 24 successful
        # builders on the same vast.ai marketplace with this exact payload
        # shape. The only ENV difference there (HF_TOKEN, GIT_SHA) doesn't
        # affect onstart firing.
        "image": "pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel",
        "disk": 100,
        "label": label,
        "env": {
            "B2_APPLICATION_KEY_ID": KEY_ID,
            "B2_APPLICATION_KEY": APP_KEY,
            "B2_BUCKET": BUCKET,
            "HF_TOKEN": "",
            "GIT_SHA": "",
            # Force CUDA graph capture off — the runtime classifier in
            # rullur-cuda reads RULLUR_CUDA_ARCH/CUDA_ARCH and defaults to
            # "cuda-ada" (sm_version=89) when neither is set, which incorrectly
            # turns on graph capture on Ampere (sm_86) hardware. The captured
            # decode graph then collides with variable-length prefill input_ids
            # and dies with "Host copy size mismatch ... 56 != 4".
            "RULLUR_DISABLE_CUDA_GRAPH": "1",
        },
        "onstart": f"echo '{onstart_b64}' | base64 -d > /onstart.sh && bash /onstart.sh",
        "runtype": "ssh",
    }
    resp = requests.put(f"{VAST_API_URL}/asks/{offer['id']}/", headers=_vast_headers(),
                        json=payload, timeout=30)
    if resp.status_code != 200:
        _log("create_fail", status=resp.status_code, body=resp.text[:400]); return None
    data = resp.json()
    if not data.get("success"):
        _log("create_fail_api", body=data); return None
    iid = data.get("new_contract")
    _log("instance_created", instance_id=iid, dph=offer.get("dph_total"), gpu=offer.get("gpu_name"))
    return iid


def destroy_instance(iid: int) -> bool:
    resp = requests.delete(f"{VAST_API_URL}/instances/{iid}/", headers=_vast_headers(), timeout=30)
    return resp.status_code == 200


def poll_marker(remote: str, timeout_min: int) -> str | None:
    deadline = time.time() + timeout_min * 60
    tmp = Path("/tmp/smoke_marker.txt")
    last_log = 0.0
    while time.time() < deadline:
        rc = _rclone("copyto", remote, str(tmp), timeout=60)
        if rc.returncode == 0 and tmp.exists():
            return tmp.read_text().strip()
        now = time.time()
        if now - last_log > 45:
            _log("poll_waiting", remote=remote, remaining_s=int(deadline - now))
            last_log = now
        time.sleep(20)
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description="One-shot rullur smoke on vast.ai")
    ap.add_argument("--hf-name", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    ap.add_argument("--tier", default="3060", choices=list(TIER_FILTERS))
    ap.add_argument("--max-dph", type=float, default=0.10)
    ap.add_argument("--hard-cap-usd", type=float, default=1.0)
    ap.add_argument("--wallclock-min", type=int, default=30)
    ap.add_argument("--poll-min", type=int, default=40)
    ap.add_argument("--skip-offers", default="")
    args = ap.parse_args()

    _check_env()
    run_id = f"smoke-{int(time.time())}"
    label = f"rullur-smoke:{run_id}"
    marker_key = f"smoke/{run_id}/result.txt"
    marker_remote = f"b2:{BUCKET}/{marker_key}"

    rullur_tar = latest_rullur_tarball()
    upload_smoke_script_to_b2()
    _log("artifacts_chosen", rullur_tar=rullur_tar)

    onstart = build_onstart(run_id=run_id, hf_name=args.hf_name,
                            rullur_tar=rullur_tar, marker_key=marker_key)
    onstart_b64 = base64.b64encode(onstart.encode()).decode()

    skip_ids = {int(x) for x in args.skip_offers.split(",") if x.strip()}
    offer = find_gpu_offer(args.tier, args.max_dph, skip_ids)
    if offer is None:
        print(f"error: no {args.tier} offers <= ${args.max_dph}/hr", file=sys.stderr); return 1
    dph = float(offer["dph_total"])
    projected = dph * (args.wallclock_min / 60.0)
    if projected > args.hard_cap_usd:
        _log("would_exceed_cap", projected=projected, cap=args.hard_cap_usd); return 1
    _log("offer_selected", offer_id=offer["id"], gpu=offer.get("gpu_name"),
         dph=dph, projected_max=projected)

    iid = create_instance(offer, label, onstart_b64)
    if iid is None: return 1

    start = time.time()
    try:
        result = poll_marker(marker_remote, args.poll_min)
        if result is None:
            _log("poll_timeout", minutes=args.poll_min)
            return 1
        _log("marker_received", body=result)
        if not result.startswith("SUCCESS"):
            log_local = Path(f"/tmp/smoke-{run_id}.log")
            _rclone("copyto", f"b2:{BUCKET}/smoke/{run_id}/onstart.log", str(log_local), timeout=60)
            if log_local.exists():
                tail = "\n".join(log_local.read_text(errors="replace").splitlines()[-100:])
                print(f"\n--- last 100 lines of smoke onstart.log ---\n{tail}\n--- end ---\n",
                      flush=True)
            return 1
        return 0
    finally:
        destroy_instance(iid)
        elapsed_h = (time.time() - start) / 3600.0
        cost = dph * elapsed_h
        rec = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(),
               "instance_id": iid, "cost_usd": cost, "reason": "smoke", "run_id": run_id}
        with LEDGER_PATH.open("a") as f:
            f.write(json.dumps(rec) + "\n")
        _log("billed", instance_id=iid, cost_usd=cost)


if __name__ == "__main__":
    sys.exit(main())
