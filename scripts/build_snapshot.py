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

# Pure-Python B2 uploader/downloader (scripts/b2_helper.py), base64-embedded
# into the cell onstart so the builder has it BEFORE the source tarball is
# extracted. Decouples log + result-marker + 2.6 MB source-pull from rclone
# (see the onstart comment for why this matters).
_B2_HELPER_B64 = base64.b64encode((HERE / "b2_helper.py").read_bytes()).decode()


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


def _probe_egress(remote: str, timeout_min: int) -> bool:
    """Poll for the onstart's early `egress_probe.txt` marker. Returns True if
    the host can egress to B2 (marker landed within timeout). Used to detect
    bad-egress vast.ai hosts in ~5 min instead of waiting a full poll-min for
    a result marker that will never come."""
    import urllib.request, urllib.error
    deadline = time.time() + timeout_min * 60
    # egress_probe.txt is uploaded to the SAME bucket the builder uses; parse
    # the b2:<bucket>/<key> remote into a b2_helper get call (pure-python).
    key = remote.split("b2:", 1)[1].split("/", 1)[1]  # drop "b2:<bucket>/"
    while time.time() < deadline:
        try:
            helper = HERE / "b2_helper.py"
            rc = subprocess.run(
                ["python3", str(helper), "get", key, "/tmp/egress_probe_check.txt"],
                capture_output=True, text=True, timeout=60,
            )
            if rc.returncode == 0 and Path("/tmp/egress_probe_check.txt").exists():
                return True
        except subprocess.TimeoutExpired:
            pass
        time.sleep(20)
    return False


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
    ap.add_argument("--cuda-arch", default="",
                    help="override CUDA_ARCH for snapshot_builder.sh phase 1 (e.g. 'sm_89' "
                         "for a 4090-only verify build — compiles ~4x faster than the default "
                         "'sm_80;sm_86;sm_89;sm_90', so a wedged host is detectable in minutes "
                         "not 120. Default empty = snapshot_builder.sh's 4-arch default)")
    ap.add_argument("--max-egress-retries", type=int, default=3,
                    help="max bad-egress host retries before aborting (each costs ~$0.005)")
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

    # Inject a CUDA_ARCH override into the onstart env when --cuda-arch is set.
    # Empty -> snapshot_builder.sh keeps its 4-arch default.
    cuda_arch_export = (f'export CUDA_ARCH="{args.cuda_arch}"\n'
                        if args.cuda_arch.strip() else '')

    onstart = f"""#!/usr/bin/env bash
set -Eeuo pipefail
exec > >(tee -a /var/log/rullur_builder.log) 2>&1
echo "=== rullur snapshot builder $(date -u +%FT%TZ) ==="

# --- Pure-Python B2 helper (bulletproof log/marker/source upload; no rclone) ---
# Embedded as base64 so the cell has it before the source tarball is extracted.
# Builds #1 and #2 died BLIND (zero B2 artifacts to diagnose from) when the
# `curl rclone.org/install.sh` step / rclone's B2 auth flaked on the host: every
# rclone upload silently failed via `|| true`, the source-pull then tripped
# `set -e` and killed the onstart before the build ran. This helper reads creds
# straight from env (no config file, no XDG dependency), so a broken rclone can
# never make a run blind again — rclone stays only for the large phase-5 binary
# upload, and even if THAT fails, the log still lands.
echo '{_B2_HELPER_B64}' | base64 -d > /usr/local/bin/b2_helper.py
chmod +x /usr/local/bin/b2_helper.py

# --- Cred-presence check (loud + early). The other way these builds died blind
#     is empty B2 env vars in the cell; if so, say so to the log and abort fast
#     instead of burning 2 hours of apt+rustup for nothing. ---
echo "cell env: B2_BUCKET=${{B2_BUCKET:-<empty>}} B2_KEY_ID_len=${{#B2_APPLICATION_KEY_ID}} B2_APP_KEY_len=${{#B2_APPLICATION_KEY}} HF_TOKEN=${{HF_TOKEN:+set}}"
if [ -z "${{B2_APPLICATION_KEY_ID:-}}" ] || [ -z "${{B2_APPLICATION_KEY:-}}" ] || [ -z "${{B2_BUCKET:-}}" ]; then
  echo "FATAL: B2 creds missing in cell env — cannot upload artifacts. Aborting."
  exit 2
fi

# --- B2 egress probe (loud + early). Some vast.ai hosts (two RTX 3060s:
#     offer 30784974 + 30784976) could not egress to B2 — b2_helper PUT failed
#     silently from t=0 (the log-sync `|| true` swallowed it), so the build ran
#     BLIND for 50+ min with zero onstart.log / marker / binary ever landing.
#     Probe PUT a 1-byte marker now; if it fails, abort fast (~1 min in) so the
#     driver can destroy + relaunch on a healthy host instead of waiting a full
#     poll-min for a marker that will never come. ---
echo "egress-probe" > /tmp/egress_probe.txt
if ! python3 /usr/local/bin/b2_helper.py put /tmp/egress_probe.txt "builder/{run_id}/egress_probe.txt" 2>>/var/log/b2helper_egress.err; then
  echo "FATAL: B2 egress probe FAILED — this host cannot upload to B2 (bad-egress host; see offer skip-list). Aborting before apt+rustup. err:"; cat /var/log/b2helper_egress.err 2>/dev/null || true
  exit 3
fi
echo "egress probe OK — host can reach B2"

# --- log-sync via pure-python (every 30s; survives rclone being broken) ---
(
  while true; do
    sleep 30
    python3 /usr/local/bin/b2_helper.py put /var/log/rullur_builder.log "builder/{run_id}/onstart.log" 2>>/var/log/b2helper_sync.err || true
  done
) &
LOG_SYNC_PID=$!
trap 'kill ${{LOG_SYNC_PID}} 2>/dev/null || true' EXIT

# --- Tools: apt installs rclone (robust Debian mirror; drops the fragile
#     single-host `curl rclone.org/install.sh` that flaked on builds #1/#2) ---
apt-get update -y
apt-get install -y --no-install-recommends \\
    curl ca-certificates git unzip build-essential pkg-config libssl-dev \\
    python3 python3-pip python3-venv jq rclone
curl -LsSf --max-time 120 https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
if ! command -v cargo >/dev/null; then
    curl --proto '=https' --tlsv1.2 --max-time 180 -sSf https://sh.rustup.rs | sh -s -- -y --default-toolchain stable
    source "$HOME/.cargo/env"
fi

# --- Pull source: pure-python first (robust), fall back to rclone ---
cd /root
if python3 /usr/local/bin/b2_helper.py get "{remote_src}" /root/rullur-src.tar.gz 2>>/var/log/b2helper_src.err; then
  echo "source pulled via b2_helper"
else
  echo "b2_helper source pull failed; falling back to rclone:"; cat /var/log/b2helper_src.err
  rclone copyto "b2:${{B2_BUCKET}}/{remote_src}" /root/rullur-src.tar.gz --checksum --retries 3
fi
mkdir -p /root/rullur && tar -xzf /root/rullur-src.tar.gz -C /root/rullur
cd /root/rullur

# --- Run the snapshot builder ---
export MODELS_FILTER="{args.models}"
export ENGINES_FILTER="{args.engines}"
export HF_TOKEN="${{HF_TOKEN:-}}"
{cuda_arch_export}chmod +x scripts/snapshot_builder.sh
set +e
bash scripts/snapshot_builder.sh {args.phases}
RC=$?
set -e

if [[ $RC -eq 0 ]]; then
  echo "SUCCESS sha={sha} host=$(hostname) phases={args.phases} models='{args.models}' engines='{args.engines}'" > /tmp/result.txt
else
  echo "FAIL rc=$RC sha={sha} host=$(hostname)" > /tmp/result.txt
fi
# Ship log + marker via pure-python (bulletproof, independent of rclone).
python3 /usr/local/bin/b2_helper.py put /var/log/rullur_builder.log "builder/{run_id}/onstart.log" || true
python3 /usr/local/bin/b2_helper.py put /tmp/result.txt "builder/{run_id}/result.txt" || true
echo "marker uploaded to builder/{run_id}/result.txt"
"""

    onstart_b64 = base64.b64encode(onstart.encode()).decode()

    skip_ids = {int(x) for x in args.skip_offers.split(",") if x.strip()}

    # Auto-retry across bad-egress hosts (task #36): some RTX 3060 hosts can't
    # egress to B2 at all (their builds run BLIND for 50+ min). Instead of
    # bailing on the first such host (which forced a manual relaunch with an
    # ever-growing --skip-offers list — 5 hits in one session), loop: pick the
    # next-cheapest offer, create, run the ~5-min egress probe; if it fails,
    # destroy + add to the skip-set + try the next offer. Bounded by
    # --max-egress-retries so a systemic B2 outage can't spin forever (each
    # bad host costs only ~$0.005 — the probe + teardown).
    offer = None
    iid = None
    dph = 0.0
    start_ts = time.time()
    for attempt in range(args.max_egress_retries + 1):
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
             projected_max_cost_usd=projected_max, attempt=attempt)

        iid = create_instance(offer, label, onstart_b64, hf_token, sha)
        if iid is None:
            # Transient create failure (stale offer): skip it and try the next.
            skip_ids.add(int(offer["id"]))
            continue

        # --- B2 egress pre-check: a healthy host uploads `egress_probe.txt`
        # within ~1 min of onstart start (probed right after b2_helper install +
        # cred check, BEFORE the 50-min apt+rustup+compile). If it never lands,
        # the host is bad-egress — destroy it, skip the offer, retry next. ---
        egress_remote = f"b2:{BUCKET}/builder/{run_id}/egress_probe.txt"
        if _probe_egress(egress_remote, timeout_min=5):
            _log("egress_probe_ok", offer_id=offer["id"])
            break
        # Bad-egress: tear down + ledger the (tiny) probe cost, then retry.
        _log("egress_probe_failed", offer_id=offer["id"],
             gpu=offer.get("gpu_name"), attempt=attempt)
        print(f"[builder] B2 egress probe FAILED on offer {offer['id']} "
              f"({offer.get('gpu_name')}) — bad-egress; destroying + retrying next offer "
              f"(attempt {attempt + 1}/{args.max_egress_retries + 1}).", file=sys.stderr)
        destroy_instance(iid)
        cost = dph * ((time.time() - start_ts) / 3600.0)
        append_ledger(iid, cost, "builder-badegress", run_id)
        _log("billed", instance_id=iid, cost_usd=cost)
        skip_ids.add(int(offer["id"]))
        iid = None
        start_ts = time.time()
    else:
        # Loop exhausted without a good-egress host.
        _log("egress_retries_exhausted", retries=args.max_egress_retries, skip=sorted(skip_ids))
        print(f"error: {args.max_egress_retries + 1} consecutive bad-egress hosts "
              f"(skip={sorted(skip_ids)}). Possible B2 outage — aborting.", file=sys.stderr)
        return 2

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
