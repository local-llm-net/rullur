#!/usr/bin/env python3
"""preflight.py — Two-phase pre-flight gate for the autonomous vast.ai workflow.

Gates the workflow with two phases that must both pass before /babysit-vast is
allowed to rent paid GPU instances:

  1. preflight local — auth checks (B2 + vast.ai), bucket existence/creation
                       with `rullur-` prefix enforcement, 1MB round-trip.
  2. preflight vast  — rents the cheapest available instance (max $0.10/hr,
                       hard $0.50 cap), runs a B2 round-trip from the
                       instance via onstart command, polls the bucket for a
                       success marker, destroys the instance, ledgers spend.

Environment:
    B2_APPLICATION_KEY_ID   — required
    B2_APPLICATION_KEY      — required
    B2_BUCKET               — default: rullur-bench (must start with `rullur-`)
    VAST_AI_API_KEY         — required for `preflight vast`

Exit codes:
    0  — all checked phases passed
    1  — any check failed; do NOT proceed to /babysit-vast
"""

from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
import secrets
import subprocess
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
LEDGER_PATH = HERE / "spend_ledger.jsonl"
PREFLIGHT_LOG = HERE / "preflight_log.jsonl"

VAST_API_URL = "https://console.vast.ai/api/v0"
PREFLIGHT_HARD_CAP_USD = 0.50
PREFLIGHT_MAX_DPH_USD = 0.10
PREFLIGHT_WALLCLOCK_MIN = 15
PREFLIGHT_POLL_MAX_MIN = 25

BUCKET = os.environ.get("B2_BUCKET", "rullur-bench")
KEY_ID = os.environ.get("B2_APPLICATION_KEY_ID", "")
APP_KEY = os.environ.get("B2_APPLICATION_KEY", "")


def _log(event: str, **kv) -> None:
    """Append a structured event to preflight_log.jsonl."""
    rec = {"ts": dt.datetime.now(dt.timezone.utc).isoformat(), "event": event, **kv}
    with PREFLIGHT_LOG.open("a") as f:
        f.write(json.dumps(rec) + "\n")
    print(f"[preflight] {event} {kv}")


def _rclone_config() -> str:
    return f"""[b2]
type = b2
account = {KEY_ID}
key = {APP_KEY}
hard_delete = true
"""


def _rclone(*args: str, timeout: int = 120) -> subprocess.CompletedProcess:
    config_dir = Path("/tmp/rclone_preflight")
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
    if not KEY_ID:
        missing.append("B2_APPLICATION_KEY_ID")
    if not APP_KEY:
        missing.append("B2_APPLICATION_KEY")
    if missing:
        print(f"error: missing env vars: {', '.join(missing)}", file=sys.stderr)
        sys.exit(1)
    if not BUCKET.startswith("rullur-"):
        print(
            f"error: B2_BUCKET must start with 'rullur-' (got '{BUCKET}')",
            file=sys.stderr,
        )
        sys.exit(1)


def _check_vast_env() -> None:
    if not os.environ.get("VAST_AI_API_KEY"):
        print("error: VAST_AI_API_KEY required", file=sys.stderr)
        sys.exit(1)


# ---------------------------------------------------------------------------
# Phase 1: local
# ---------------------------------------------------------------------------

def auth_b2() -> bool:
    """Authenticate with B2 by listing buckets."""
    rc = _rclone("lsd", "b2:")
    if rc.returncode != 0:
        _log("b2_auth_fail", stderr=rc.stderr.strip())
        return False
    _log("b2_auth_ok", buckets=len(rc.stdout.strip().splitlines()))
    return True


def auth_vast() -> bool:
    """Verify vast.ai key by hitting /users/current."""
    api_key = os.environ.get("VAST_AI_API_KEY", "")
    if not api_key:
        _log("vast_auth_fail", reason="no_key")
        return False
    try:
        resp = requests.get(
            f"{VAST_API_URL}/users/current",
            headers={"Authorization": f"Bearer {api_key}"},
            timeout=15,
        )
        if resp.status_code != 200:
            _log("vast_auth_fail", status=resp.status_code, body=resp.text[:200])
            return False
        data = resp.json()
        _log(
            "vast_auth_ok",
            user_id=data.get("id"),
            credit=data.get("credit"),
            balance=data.get("balance"),
        )
        return True
    except Exception as e:
        _log("vast_auth_fail", exc=str(e))
        return False


def ensure_bucket() -> bool:
    """Create bucket if missing. Enforces `rullur-` prefix."""
    rc = _rclone("lsd", "b2:")
    if rc.returncode != 0:
        _log("bucket_list_fail", stderr=rc.stderr.strip())
        return False
    existing = {
        line.split()[-1]
        for line in rc.stdout.strip().splitlines()
        if line.strip()
    }
    if BUCKET in existing:
        _log("bucket_exists", bucket=BUCKET)
        return True
    rc = _rclone("mkdir", f"b2:{BUCKET}")
    if rc.returncode != 0:
        _log("bucket_create_fail", bucket=BUCKET, stderr=rc.stderr.strip())
        return False
    _log("bucket_created", bucket=BUCKET)
    return True


def round_trip_local(size_bytes: int = 1_048_576) -> bool:
    """Upload random blob, download, checksum-compare, delete."""
    tmp = Path("/tmp/rullur_preflight")
    tmp.mkdir(parents=True, exist_ok=True)
    src = tmp / "blob.bin"
    dst = tmp / "blob_dl.bin"
    src.write_bytes(secrets.token_bytes(size_bytes))
    src_sha = hashlib.sha256(src.read_bytes()).hexdigest()

    remote_path = f"b2:{BUCKET}/preflight/local-roundtrip-{int(time.time())}.bin"

    rc = _rclone("copyto", str(src), remote_path, "--checksum")
    if rc.returncode != 0:
        _log("upload_fail", stderr=rc.stderr.strip())
        return False

    rc = _rclone("copyto", remote_path, str(dst), "--checksum")
    if rc.returncode != 0:
        _log("download_fail", stderr=rc.stderr.strip())
        return False

    dst_sha = hashlib.sha256(dst.read_bytes()).hexdigest()
    if dst_sha != src_sha:
        _log("checksum_mismatch", src=src_sha, dst=dst_sha)
        return False

    rc = _rclone("deletefile", remote_path)
    if rc.returncode != 0:
        _log("delete_fail", stderr=rc.stderr.strip())
        return False

    _log("local_roundtrip_ok", size_bytes=size_bytes, sha256=src_sha)
    return True


def cmd_local(args: argparse.Namespace) -> int:
    _check_env()
    if args.auth_only:
        _check_vast_env()
        ok_b2 = auth_b2()
        ok_vast = auth_vast()
        return 0 if (ok_b2 and ok_vast) else 1

    if not auth_b2():
        return 1
    if not ensure_bucket():
        return 1
    if not round_trip_local():
        return 1
    print("[preflight] local OK")
    return 0


# ---------------------------------------------------------------------------
# Phase 2: vast.ai live smoke
# ---------------------------------------------------------------------------

def _vast_headers() -> dict[str, str]:
    return {"Authorization": f"Bearer {os.environ['VAST_AI_API_KEY']}"}


def find_cheap_offer() -> dict | None:
    """Find the cheapest verified rentable offer at <= $0.10/hr."""
    query = {
        "verified": {"eq": True},
        "external": {"eq": False},
        "rentable": {"eq": True},
        "dph_total": {"lte": PREFLIGHT_MAX_DPH_USD},
        "disk_space": {"gte": 10},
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
    if not offers:
        return None
    return offers[0]


def create_instance(offer: dict, run_label: str, onstart_b64: str) -> int | None:
    """Create instance from an offer; returns instance ID."""
    offer_id = offer["id"]
    payload = {
        "client_id": "me",
        "image": "ubuntu:22.04",
        "disk": 10,
        "label": run_label,
        "env": {
            "B2_APPLICATION_KEY_ID": KEY_ID,
            "B2_APPLICATION_KEY": APP_KEY,
            "B2_BUCKET": BUCKET,
        },
        "onstart": f"echo '{onstart_b64}' | base64 -d > /onstart.sh && bash /onstart.sh",
        "runtype": "ssh",
    }
    resp = requests.put(
        f"{VAST_API_URL}/asks/{offer_id}/",
        headers=_vast_headers(),
        json=payload,
        timeout=30,
    )
    if resp.status_code != 200:
        _log(
            "create_fail",
            offer_id=offer_id,
            status=resp.status_code,
            body=resp.text[:300],
        )
        return None
    data = resp.json()
    if not data.get("success"):
        _log("create_fail_api", body=data)
        return None
    instance_id = data.get("new_contract")
    _log("instance_created", instance_id=instance_id, dph=offer.get("dph_total"))
    return instance_id


def destroy_instance(instance_id: int) -> bool:
    resp = requests.delete(
        f"{VAST_API_URL}/instances/{instance_id}/",
        headers=_vast_headers(),
        timeout=30,
    )
    ok = resp.status_code == 200
    _log("destroy", instance_id=instance_id, ok=ok, status=resp.status_code)
    return ok


def get_instance(instance_id: int) -> dict | None:
    resp = requests.get(
        f"{VAST_API_URL}/instances", headers=_vast_headers(), timeout=30
    )
    if resp.status_code != 200:
        return None
    for inst in resp.json().get("instances", []):
        if inst.get("id") == instance_id:
            return inst
    return None


def poll_marker(marker_path: str, timeout_min: int) -> str | None:
    """Poll B2 for a success/fail marker. Returns body text, or None on timeout."""
    deadline = time.time() + timeout_min * 60
    tmp = Path("/tmp/rullur_preflight/marker.txt")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    last_log = 0.0
    while time.time() < deadline:
        rc = _rclone("copyto", marker_path, str(tmp), timeout=30)
        if rc.returncode == 0 and tmp.exists():
            return tmp.read_text().strip()
        now = time.time()
        if now - last_log > 30:
            _log("poll_marker_waiting", remote=marker_path, remaining_s=int(deadline - now))
            last_log = now
        time.sleep(15)
    return None


def append_ledger(instance_id: int, cost: float, reason: str) -> None:
    rec = {
        "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
        "instance_id": instance_id,
        "cost_usd": cost,
        "reason": reason,
        "run_id": "preflight",
    }
    with LEDGER_PATH.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def cmd_vast(args: argparse.Namespace) -> int:
    _check_env()
    _check_vast_env()

    if not auth_b2() or not auth_vast():
        print("[preflight] auth gate failed; not proceeding to vast.ai", file=sys.stderr)
        return 1
    if not ensure_bucket():
        return 1

    ts = int(time.time())
    run_label = f"rullur-preflight:{ts}"
    marker_key = f"preflight/vast-{ts}/result.txt"
    marker_remote = f"b2:{BUCKET}/{marker_key}"

    onstart_script = f"""#!/usr/bin/env bash
set -euo pipefail
exec > >(tee -a /var/log/rullur_preflight.log) 2>&1
echo "=== rullur preflight $(date -u +%FT%TZ) ==="

apt-get update -y || true
apt-get install -y curl unzip ca-certificates || true

curl -sfL https://rclone.org/install.sh | bash

mkdir -p ~/.config/rclone
cat > ~/.config/rclone/rclone.conf <<EOF
[b2]
type = b2
account = ${{B2_APPLICATION_KEY_ID}}
key = ${{B2_APPLICATION_KEY}}
hard_delete = true
EOF

# Round-trip a 10MB blob
dd if=/dev/urandom of=/tmp/blob.bin bs=1M count=10 2>/dev/null
SRC_SHA=$(sha256sum /tmp/blob.bin | awk '{{print $1}}')
echo "src sha: $SRC_SHA"

REMOTE=b2:${{B2_BUCKET}}/preflight/vast-{ts}/blob.bin
rclone copyto /tmp/blob.bin "$REMOTE" --checksum
rclone copyto "$REMOTE" /tmp/blob_dl.bin --checksum
DST_SHA=$(sha256sum /tmp/blob_dl.bin | awk '{{print $1}}')
echo "dst sha: $DST_SHA"

if [[ "$SRC_SHA" == "$DST_SHA" ]]; then
  RESULT="SUCCESS sha=$SRC_SHA host=$(hostname)"
else
  RESULT="FAIL src=$SRC_SHA dst=$DST_SHA"
fi

echo "$RESULT" > /tmp/result.txt
rclone copyto /tmp/result.txt b2:${{B2_BUCKET}}/{marker_key}
echo "marker uploaded: {marker_key}"
"""
    import base64
    onstart_b64 = base64.b64encode(onstart_script.encode()).decode()

    offer = find_cheap_offer()
    if offer is None:
        _log("no_offer", max_dph=PREFLIGHT_MAX_DPH_USD)
        print(f"[preflight] no offers available at <= ${PREFLIGHT_MAX_DPH_USD}/hr", file=sys.stderr)
        return 1
    dph = float(offer.get("dph_total", 0.0))
    if dph > PREFLIGHT_MAX_DPH_USD:
        _log("offer_too_expensive", dph=dph)
        return 1
    max_cost = dph * (PREFLIGHT_WALLCLOCK_MIN / 60.0)
    if max_cost > PREFLIGHT_HARD_CAP_USD:
        _log("hard_cap_would_breach", projected_cost=max_cost)
        return 1
    _log(
        "offer_selected",
        offer_id=offer["id"],
        gpu=offer.get("gpu_name"),
        dph=dph,
        projected_max_cost=max_cost,
    )

    instance_id = create_instance(offer, run_label, onstart_b64)
    if instance_id is None:
        return 1

    start_ts = time.time()
    try:
        # Wait for the marker (the script self-uploads success/fail to B2).
        result = poll_marker(marker_remote, PREFLIGHT_POLL_MAX_MIN)
        elapsed_h = (time.time() - start_ts) / 3600.0

        if result is None:
            _log("poll_timeout", minutes=PREFLIGHT_POLL_MAX_MIN)
            return 1
        _log("marker_received", body=result)
        if not result.startswith("SUCCESS"):
            return 1
        return 0
    finally:
        ok = destroy_instance(instance_id)
        elapsed_h = (time.time() - start_ts) / 3600.0
        approx_cost = dph * elapsed_h
        append_ledger(instance_id, approx_cost, "preflight")
        _log("preflight_billed", instance_id=instance_id, cost_usd=approx_cost, destroyed=ok)
        if approx_cost > PREFLIGHT_HARD_CAP_USD:
            print(f"[preflight] WARNING: spend ${approx_cost:.4f} exceeded cap ${PREFLIGHT_HARD_CAP_USD}", file=sys.stderr)


def cmd_check_recent(args: argparse.Namespace) -> int:
    """Check that a successful vast preflight ran within the last N hours.

    Used by /babysit-vast as a Phase 0 gate.
    """
    hours = args.hours
    cutoff = dt.datetime.now(dt.timezone.utc) - dt.timedelta(hours=hours)
    if not PREFLIGHT_LOG.exists():
        print(f"error: no preflight_log.jsonl found", file=sys.stderr)
        return 1
    with PREFLIGHT_LOG.open() as f:
        for line in f:
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("event") != "marker_received":
                continue
            ts = dt.datetime.fromisoformat(rec["ts"])
            body = rec.get("body", "")
            if ts >= cutoff and body.startswith("SUCCESS"):
                print(f"[preflight] last green vast smoke at {ts.isoformat()}")
                return 0
    print(
        f"error: no green vast smoke within last {hours}h. Run: python3 scripts/preflight.py vast",
        file=sys.stderr,
    )
    return 1


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-flight gate for /babysit-vast")
    sub = parser.add_subparsers(dest="command", required=True)

    local = sub.add_parser("local", help="Local B2 + vast.ai auth checks")
    local.add_argument(
        "--auth-only",
        action="store_true",
        help="Skip bucket creation and round-trip; just verify both API keys.",
    )

    sub.add_parser("vast", help="Live vast.ai CPU smoke instance round-trip")

    recent = sub.add_parser("check-recent", help="Verify a green smoke ran recently")
    recent.add_argument(
        "--hours",
        type=int,
        default=24,
        help="Max staleness in hours (default 24)",
    )

    args = parser.parse_args()
    if args.command == "local":
        sys.exit(cmd_local(args))
    elif args.command == "vast":
        sys.exit(cmd_vast(args))
    elif args.command == "check-recent":
        sys.exit(cmd_check_recent(args))


if __name__ == "__main__":
    main()
