#!/usr/bin/env python3
"""build_snapshot.py — One-shot vast.ai builder for the B2 snapshot artifacts.

The /babysit-vast loop expects B2 to already contain `snapshots/` (rullur
binary + uv venvs), `models/{id}/` (HF weights), and `benchmark-corpus/`.
This script rents a single GPU instance, ships the rullur source to it,
runs `scripts/snapshot_builder.sh`, and lets phase-5 upload to B2. The
instance self-destroys when done. Spend is ledgered with reason=builder.

Usage:
    python3 scripts/build_snapshot.py \\
        --models "TinyLlama/TinyLlama-1.1B-Chat-v1.0 microsoft/Phi-3-mini-4k-instruct" \\
        --engines "vllm" \\
        --phases "all" \\
        --max-dph 0.80 \\
        --hard-cap-usd 3.00 \\
        --wallclock-min 90

Environment:
    B2_APPLICATION_KEY_ID  — required
    B2_APPLICATION_KEY     — required
    B2_BUCKET              — default rullur-bench
    VAST_AI_API_KEY        — required
    HF_TOKEN               — optional; needed for gated models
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
REPO_ROOT = HERE.parent
LEDGER_PATH = HERE / "spend_ledger.jsonl"
LOG_PATH = HERE / "preflight_log.jsonl"

VAST_API_URL = "https://console.vast.ai/api/v0"

BUCKET = os.environ.get("B2_BUCKET", "rullur-bench")
KEY_ID = os.environ.get("B2_APPLICATION_KEY_ID", "")
APP_KEY = os.environ.get("B2_APPLICATION_KEY", "")


def _log(event: str, **kv) -> None:
    rec = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(), "event": event, **kv}
    with LOG_PATH.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[builder] {event} {kv}", flush=True)


def _rclone_config() -> str:
    return f"""[b2]
type = b2
account = {KEY_ID}
key = {APP_KEY}
hard_delete = true
"""


def _rclone(*args: str, timeout: int = 600) -> subprocess.CompletedProcess:
    config_dir = Path("/tmp/rclone_builder")
    config_dir.mkdir(parents=True, exist_ok=True)
    config_file = config_dir / "rclone.conf"
    config_file.write_text(_rclone_config())
    env = os.environ.copy()
    env["RCLONE_CONFIG"] = str(config_file)
    return subprocess.run(
        ["rclone", *args],
        env=env,
        capture_output=True,
        text=True,
        timeout=timeout,
    )


def _check_env() -> None:
    missing = []
    for k in ("B2_APPLICATION_KEY_ID", "B2_APPLICATION_KEY", "VAST_AI_API_KEY"):
        if not os.environ.get(k):
            missing.append(k)
    if missing:
        print(f"error: missing env vars: {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)
    if not BUCKET.startswith("rullur-"):
        print(f"error: B2_BUCKET must start with 'rullur-' (got '{BUCKET}')", file=sys.stderr)
        sys.exit(1)


def _vast_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {os.environ['VAST_AI_API_KEY']}"}


def build_source_tarball() -> tuple[Path, str]:
    """Create a clean source tarball via `git archive` (excludes target/, models/)."""
    sha = subprocess.run(
        ["git", "rev-parse", "--short", "HEAD"],
        cwd=REPO_ROOT, check=True, capture_output=True, text=True,
    ).stdout.strip()
    out = Path(f"/tmp/rullur-src-{sha}.tar.gz")
    if out.exists():
        _log("source_tarball_cached", path=str(out), sha=sha, size=out.stat().st_size)
        return out, sha
    with out.open("wb") as f:
        proc = subprocess.Popen(
            ["git", "archive", "--format=tar.gz", "HEAD"],
            cwd=REPO_ROOT, stdout=f,
        )
        if proc.wait() != 0:
            print("error: git archive failed", file=sys.stderr)
            sys.exit(1)
    _log("source_tarball_built", path=str(out), sha=sha, size=out.stat().st_size)
    return out, sha


def upload_source(tarball: Path, sha: str) -> str:
    """Upload source tarball to B2; return the bucket-relative path."""
    remote = f"snapshots-src/rullur-src-{sha}.tar.gz"
    full = f"b2:{BUCKET}/{remote}"
    rc = _rclone("copyto", str(tarball), full, "--checksum", "--progress", timeout=1800)
    if rc.returncode != 0:
        _log("source_upload_fail", stderr=rc.stderr[-500:])
        print(f"rclone error: {rc.stderr}", file=sys.stderr)
        sys.exit(1)
    _log("source_uploaded", remote=remote)
    return remote


def find_builder_offer(max_dph: float, min_gpu_ram_mb: int = 12_000,
                       skip_offers: set[int] | None = None,
                       offer_rank: int = 0) -> dict | None:
    """Pick the cheapest verified Ampere-or-newer GPU.

    `compute_cap >= 800` excludes Turing (sm_75: 2080 Ti, T4) — the rullur
    flash-attention kernel requests ~256 KB of shared memory per block,
    which only exists on sm_80+ (A100 has 164 KB, sm_86/89 have 100 KB,
    sm_90 has 228 KB; Turing caps at 64 KB and ptxas hard-errors).

    `skip_offers` excludes specific offer IDs (e.g. a host that wedges in
    vast.ai image-pull "loading"). `offer_rank` picks the N-th cheapest
    after skipping (0 = cheapest). Both help avoid a known-flaky host on
    relaunch.
    """
    query = {
        "verified": {"eq": True},
        "external": {"eq": False},
        "rentable": {"eq": True},
        "dph_total": {"lte": max_dph},
        "disk_space": {"gte": 150},
        "gpu_ram": {"gte": min_gpu_ram_mb},
        "cuda_max_good": {"gte": 12.1},
        "compute_cap": {"gte": 800},
        "order": [["dph_total", "asc"]],
        "type": "ask",
    }
    resp = requests.get(
        f"{VAST_API_URL}/bundles/",
        headers=_vast_headers(),
        params={"q": json.dumps(query)},
        timeout=30,
    )
    resp.raise_for_status()
    offers = resp.json().get("offers", [])
    skip = skip_offers or set()
    offers = [o for o in offers if int(o["id"]) not in skip]
    if not offers:
        return None
    if offer_rank >= len(offers):
        return None
    return offers[offer_rank]


def create_instance(offer: dict, label: str, onstart_b64: str, hf_token: str, git_sha: str) -> int | None:
    """Create the builder instance with a CUDA-devel image and the onstart blob."""
    payload = {
        "client_id": "me",
        # PyTorch image: has CUDA toolkit + nvcc + cuDNN, ~10GB, fast pull.
        "image": "pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel",
        "disk": 100,
        "label": label,
        "env": {
            "B2_APPLICATION_KEY_ID": KEY_ID,
            "B2_APPLICATION_KEY": APP_KEY,
            "B2_BUCKET": BUCKET,
            "HF_TOKEN": hf_token,
            "GIT_SHA": git_sha,
        },
        "onstart": f"echo '{onstart_b64}' | base64 -d > /onstart.sh && bash /onstart.sh",
        "runtype": "ssh",
    }
    resp = requests.put(
        f"{VAST_API_URL}/asks/{offer['id']}/",
        headers=_vast_headers(),
        json=payload,
        timeout=30,
    )
    if resp.status_code != 200:
        _log("create_fail", status=resp.status_code, body=resp.text[:400])
        return None
    data = resp.json()
    if not data.get("success"):
        _log("create_fail_api", body=data)
        return None
    iid = data.get("new_contract")
    _log("instance_created", instance_id=iid, dph=offer.get("dph_total"))
    return iid


def destroy_instance(iid: int) -> bool:
    resp = requests.delete(
        f"{VAST_API_URL}/instances/{iid}/", headers=_vast_headers(), timeout=30,
    )
    ok = resp.status_code == 200
    _log("destroy", instance_id=iid, ok=ok, status=resp.status_code)
    return ok


def poll_marker(marker_remote: str, timeout_min: int) -> str | None:
    deadline = time.time() + timeout_min * 60
    tmp = Path("/tmp/builder_marker.txt")
    last_log = 0.0
    while time.time() < deadline:
        # Transient rclone/B2 hiccups (TimeoutExpired, connection resets) must
        # NOT propagate — the caller's `finally: destroy_instance` would kill a
        # still-compiling builder on a flaky marker-fetch. Catch and retry.
        try:
            rc = _rclone("copyto", marker_remote, str(tmp), timeout=120)
        except subprocess.TimeoutExpired:
            now = time.time()
            if now - last_log > 60:
                _log("poll_marker_timeout_retry", remote=marker_remote, remaining_s=int(deadline - now))
                last_log = now
            time.sleep(30)
            continue
        if rc.returncode == 0 and tmp.exists():
            return tmp.read_text().strip()
        now = time.time()
        if now - last_log > 60:
            _log("poll_marker_waiting", remote=marker_remote, remaining_s=int(deadline - now))
            last_log = now
        time.sleep(30)
    return None


def append_ledger(iid: int, cost: float, reason: str, run_id: str) -> None:
    rec = {
        "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
        "instance_id": iid,
        "cost_usd": cost,
        "reason": reason,
        "run_id": run_id,
    }
    with LEDGER_PATH.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser(description="One-shot snapshot builder")
    ap.add_argument("--models", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0 microsoft/Phi-3-mini-4k-instruct",
                    help="space-separated HF model names to download")
    ap.add_argument("--engines", default="vllm",
                    help="space-separated inference engine venvs to build (vllm sglang max)")
    ap.add_argument("--phases", default="all",
                    choices=["all", "rust", "venvs", "models", "corpus", "upload",
                             "rust-upload", "patch"],
                    help="snapshot_builder.sh phase (patch = rust + upload only)")
    ap.add_argument("--max-dph", type=float, default=0.80, help="max $/hr for builder instance")
    ap.add_argument("--hard-cap-usd", type=float, default=3.00, help="hard $ ceiling for this build")
    ap.add_argument("--wallclock-min", type=int, default=90, help="onstart wallclock cap (min)")
    ap.add_argument("--poll-min", type=int, default=120, help="how long to poll for marker (min)")
    ap.add_argument("--skip-offers", default="",
                    help="comma-separated offer IDs to exclude (e.g. a host that wedges in image-pull)")
    ap.add_argument("--offer-rank", type=int, default=0,
                    help="N-th cheapest offer after skipping (0=cheapest)")
    args = ap.parse_args()

    _check_env()
    hf_token = os.environ.get("HF_TOKEN", "")

    src_tar, sha = build_source_tarball()
    remote_src = upload_source(src_tar, sha)

    ts = int(time.time())
    run_id = f"builder-{ts}"
    label = f"rullur-builder:{ts}"
    marker_key = f"builder/{run_id}/result.txt"
    marker_remote = f"b2:{BUCKET}/{marker_key}"

    onstart = f"""#!/usr/bin/env bash
set -euxo pipefail
exec > >(tee -a /var/log/rullur_builder.log) 2>&1
echo "=== rullur snapshot builder $(date -u +%FT%TZ) ==="

# --- rclone FIRST (curl install is fast + reliable), then start the
#     background log-sync BEFORE the slow/hang-prone apt-get below. A prior
#     run wedged in apt-get on a bad vast.ai instance and never reached the
#     log-sync, leaving zero B2 artifacts to diagnose from; starting the
#     sync here means even a bootstrap wedge uploads the partial log.
curl -sfL https://rclone.org/install.sh | bash
mkdir -p ~/.config/rclone
cat > ~/.config/rclone/rclone.conf <<EOF
[b2]
type = b2
account = ${{B2_APPLICATION_KEY_ID}}
key = ${{B2_APPLICATION_KEY}}
hard_delete = true
EOF
(
  while true; do
    sleep 30
    rclone copyto /var/log/rullur_builder.log \\
      "b2:${{B2_BUCKET}}/builder/{run_id}/onstart.log" --checksum 2>/dev/null || true
  done
) &
LOG_SYNC_PID=$!
trap "kill ${{LOG_SYNC_PID}} 2>/dev/null || true" EXIT

# --- Tools we need (slow / hang-prone — after log-sync so output is captured) ---
apt-get update -y
apt-get install -y --no-install-recommends \\
    curl ca-certificates git unzip build-essential pkg-config libssl-dev \\
    python3 python3-pip python3-venv jq
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null; then
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
    source "$HOME/.cargo/env"
fi

# --- Pull source ---
cd /root
rclone copyto b2:${{B2_BUCKET}}/{remote_src} /root/rullur-src.tar.gz --checksum
mkdir -p /root/rullur && tar -xzf /root/rullur-src.tar.gz -C /root/rullur
cd /root/rullur

# --- Run the snapshot builder ---
export MODELS_FILTER="{args.models}"
export ENGINES_FILTER="{args.engines}"
export HF_TOKEN="${{HF_TOKEN:-}}"
chmod +x scripts/snapshot_builder.sh
set +e
bash scripts/snapshot_builder.sh {args.phases}
RC=$?
set -e

if [[ $RC -eq 0 ]]; then
  echo "SUCCESS sha={sha} host=$(hostname) phases={args.phases} models='{args.models}' engines='{args.engines}'" > /tmp/result.txt
else
  echo "FAIL rc=$RC sha={sha} host=$(hostname)" > /tmp/result.txt
fi
# Always ship the log too, so we can diagnose failures without re-renting blind.
rclone copyto /var/log/rullur_builder.log "b2:${{B2_BUCKET}}/builder/{run_id}/onstart.log" --checksum || true
rclone copyto /tmp/result.txt b2:${{B2_BUCKET}}/{marker_key} --checksum
echo "marker uploaded to {marker_key}"
"""

    onstart_b64 = base64.b64encode(onstart.encode()).decode()

    skip_ids = {int(x) for x in args.skip_offers.split(",") if x.strip()}
    offer = find_builder_offer(args.max_dph, skip_offers=skip_ids, offer_rank=args.offer_rank)
    if offer is None:
        _log("no_offer", max_dph=args.max_dph, skip=sorted(skip_ids), rank=args.offer_rank)
        print(f"error: no offers <= ${args.max_dph}/hr with 12GB+ VRAM "
              f"(skip={sorted(skip_ids)} rank={args.offer_rank})", file=sys.stderr)
        return 1
    dph = float(offer.get("dph_total", 0.0))
    projected_max = dph * (args.wallclock_min / 60.0)
    if projected_max > args.hard_cap_usd:
        _log("hard_cap_would_breach", projected=projected_max, cap=args.hard_cap_usd)
        return 1
    _log("offer_selected",
         offer_id=offer["id"], gpu=offer.get("gpu_name"),
         gpu_ram=offer.get("gpu_ram"), dph=dph,
         projected_max_cost_usd=projected_max)

    iid = create_instance(offer, label, onstart_b64, hf_token, sha)
    if iid is None:
        return 1

    start_ts = time.time()
    try:
        result = poll_marker(marker_remote, args.poll_min)
        if result is None:
            _log("poll_timeout", minutes=args.poll_min)
            return 1
        _log("marker_received", body=result)
        if not result.startswith("SUCCESS"):
            # Pull the instance log so we don't have to re-rent to diagnose.
            log_local = Path(f"/tmp/builder-{run_id}.log")
            _rclone("copyto", f"b2:{BUCKET}/builder/{run_id}/onstart.log", str(log_local), timeout=60)
            if log_local.exists():
                tail = "\n".join(log_local.read_text(errors="replace").splitlines()[-120:])
                print(f"\n--- last 120 lines of builder onstart.log ({log_local}) ---\n{tail}\n--- end log ---\n", flush=True)
                _log("fail_log_saved", path=str(log_local))
            else:
                _log("fail_log_missing", expected=f"b2:{BUCKET}/builder/{run_id}/onstart.log")
            return 1
        return 0
    finally:
        destroy_instance(iid)
        elapsed_h = (time.time() - start_ts) / 3600.0
        cost = dph * elapsed_h
        append_ledger(iid, cost, "builder", run_id)
        _log("billed", instance_id=iid, cost_usd=cost)
        if cost > args.hard_cap_usd:
            print(f"[builder] WARNING: spend ${cost:.4f} exceeded cap ${args.hard_cap_usd}", file=sys.stderr)


if __name__ == "__main__":
    sys.exit(main())
