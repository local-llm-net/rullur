#!/usr/bin/env python3
"""Launch the fused-proj QKV A/B identity probe (#18) on a vast.ai 4090 cell.

One instance, same model weights + GPU. The onstart starts the rullur server
twice (RULLUR_FUSED_QKV=1 then unset), probes fixed greedy prompts both ways,
diffs the captured text, and uploads ab/{fused,control,diff}.json + the result
marker to B2. Verdict: PASS (byte-identical) | AMBIG_fpnoise_shared_prefix
(acceptable for an env-gated experiment) | FAIL_wiring_suspected (diverge from
char 0). This driver mirrors build_snapshot.py's vast.ai offer-search + create
+ poll + destroy pattern; it is intentionally minimal and separate from
run_cell.py (whose onstart runs the full bench payload).

Env (source /home/dipankar/.vast_env.sh first): B2_APPLICATION_KEY_ID,
B2_APPLICATION_KEY, B2_BUCKET (rullur-bench), VAST_AI_API_KEY.
"""
from __future__ import annotations
import argparse, base64, json, os, subprocess, sys, time
from pathlib import Path
import requests

VAST_API_URL = "https://console.vast.ai/api/v0"
BUCKET = os.environ.get("B2_BUCKET", "rullur-bench")
KEY_ID = os.environ.get("B2_APPLICATION_KEY_ID", "")
APP_KEY = os.environ.get("B2_APPLICATION_KEY", "")
VAST_KEY = os.environ.get("VAST_AI_API_KEY", "")
ONSTART_SCRIPT = Path(__file__).resolve().parent / "fused_qkv_ab_onstart.sh"
# b2_helper.py shipped as an env var (B2_HELPER_B64) so the onstart can decode
# it at the very top with ZERO rclone dependency (rclone B2 auth is flaky on
# some vast.ai hosts — the failure that killed cells 1948/2046 blind). Lives in
# env, not the onstart: its ~6.3 KB base64 blob would exceed vast.ai's 16384-char
# onstart field limit.
_B2_HELPER_B64 = base64.b64encode((Path(__file__).resolve().parent / "b2_helper.py").read_bytes()).decode()
RC = "/tmp/rc/rclone.conf"


def _vast_headers():
    return {"Authorization": f"Bearer {VAST_KEY}"}


# vast.ai's console API is flaky: transient SSLEOFError / ConnectionError /
# ChunkedEncodingError are common (one crashed an A/B run mid-flight on
# 2026-06-25 when destroy() threw SSL on a bad host). Retry any of these a
# few times with backoff so a transient network blip never kills the driver
# (the `finally: destroy()` would otherwise take a healthy cell with it).
_TRANSIENT = (
    requests.exceptions.ConnectionError,
    requests.exceptions.SSLError,
    requests.exceptions.ChunkedEncodingError,
    requests.exceptions.ReadTimeout,
)


def _vast_request(method, url, *, retries=4, **kw):
    last = None
    for i in range(retries):
        try:
            return requests.request(method, url, headers=_vast_headers(), **kw)
        except _TRANSIENT as e:
            last = e
            if i + 1 < retries:
                time.sleep(2 * (i + 1))
    raise last


def _check_env():
    missing = [k for k in ("B2_APPLICATION_KEY_ID", "B2_APPLICATION_KEY", "VAST_AI_API_KEY") if not os.environ.get(k)]
    if missing:
        print(f"error: missing env vars: {', '.join(missing)}", file=sys.stderr); sys.exit(1)


def _rclone(*args, timeout=120):
    env = os.environ.copy(); env["RCLONE_CONFIG"] = RC
    return subprocess.run(["rclone", "--config", RC, *args], env=env, capture_output=True, text=True, timeout=timeout)


def find_4090_offer(max_dph, skip_ids):
    # Mirrors run_cell.py TIER_FILTERS["4090"] + the shared quality filters.
    query = {
        "external": {"eq": False},
        "rentable": {"eq": True}, "rented": {"eq": False},
        "dph_total": {"lte": max_dph},
        "disk_space": {"gte": 100},
        "gpu_name": {"eq": "RTX 4090"},
        "gpu_ram": {"gte": 22000},
        "cuda_max_good": {"gte": 12.4},
        "compute_cap": {"gte": 890},
        "reliability2": {"gte": 0.99}, "disk_bw": {"gte": 500},
        "gpu_frac": {"gte": 0.5}, "order": [["dph_total", "asc"]], "type": "ask",
    }
    r = _vast_request("GET", f"{VAST_API_URL}/bundles/",
                      params={"q": json.dumps(query)}, timeout=30)
    r.raise_for_status()
    offers = [o for o in r.json().get("offers", []) if o["id"] not in skip_ids]
    return offers[0] if offers else None


def create_instance(offer, label, onstart_b64, run_id, hf_model, fuse_flag, fuse_tag):
    env = {"B2_APPLICATION_KEY_ID": KEY_ID, "B2_APPLICATION_KEY": APP_KEY,
           "B2_BUCKET": BUCKET, "RUN_ID": run_id, "HF_MODEL": hf_model,
           "FUSE_FLAG": fuse_flag, "FUSE_TAG": fuse_tag, "B2_HELPER_B64": _B2_HELPER_B64}
    # Pin the binary sha the onstart falls back to when `rclone lsf` (the
    # newest-binary listing) flakes. The onstart pulls the NEWEST snapshot via
    # rclone lsf first; EXPECTED_BIN_SHA is only the flaky-listing fallback.
    # Without it the fallback is the stale onstart default, so a flaky-listing
    # cell would pull an OLD binary and the A/B would test the wrong sha. Pass
    # via the launcher env (export EXPECTED_BIN_SHA=<sha>) so each run pins the
    # exact binary it intends to validate. Empty/unset → onstart default.
    expected_bin = os.environ.get("EXPECTED_BIN_SHA", "")
    if expected_bin:
        env["EXPECTED_BIN_SHA"] = expected_bin
    payload = {"client_id": "me", "image": "pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel",
               "disk": 200, "label": label, "env": env,
               "onstart": f"echo '{onstart_b64}' | base64 -d > /onstart.sh && bash /onstart.sh",
               "runtype": "ssh"}
    r = _vast_request("PUT", f"{VAST_API_URL}/asks/{offer['id']}/", json=payload, timeout=30)
    if r.status_code != 200:
        print(f"[ab] create_fail status={r.status_code} body={r.text[:300]}", file=sys.stderr); return None
    d = r.json()
    if not d.get("success"):
        print(f"[ab] create_fail_api body={d}", file=sys.stderr); return None
    iid = d.get("new_contract")
    print(f"[ab] instance_created iid={iid} dph={offer.get('dph_total')} gpu={offer.get('gpu_name')}")
    return iid


def destroy(iid):
    # Retried via _vast_request: a transient SSL/conn blip on destroy() must
    # not strand a billing instance (the 2026-06-25 crash left iid 42479459 in
    # 'stopped' until a manual DELETE).
    try:
        _vast_request("DELETE", f"{VAST_API_URL}/instances/{iid}/", timeout=30)
    except _TRANSIENT as e:
        print(f"[ab] destroy_failed iid={iid} err={str(e)[:120]}", file=sys.stderr)
    print(f"[ab] destroy iid={iid}")


def poll_marker(marker_remote, timeout_min):
    deadline = time.time() + timeout_min * 60
    tmp = Path("/tmp/ab_marker.txt")
    last = 0.0
    last_err = 0.0
    while time.time() < deadline:
        # A flaky dev-host rclone call (60s TimeoutExpired) MUST NOT crash the
        # driver — the `finally: destroy()` would kill a healthy cell mid-payload
        # (run_cell.py lost a regression cell this way on 2026-06-23). Treat any
        # rclone exception as a failed poll and keep waiting.
        try:
            rc = _rclone("copyto", marker_remote, str(tmp), timeout=60)
        except Exception as e:
            # Any rclone exception (TimeoutExpired, OSError, ...) is a failed
            # poll, not a fatal driver error — the `finally: destroy()` would
            # kill a healthy cell mid-payload otherwise (the D021 comment's
            # stated intent; broaden beyond TimeoutExpired alone).
            now = time.time()
            if now - last_err > 120:
                print(f"[ab] poll_marker_rclone_timeout remaining_s={int(deadline-now)} err={str(e)[:100]}")
                last_err = now
            time.sleep(30)
            continue
        if rc.returncode == 0 and tmp.exists():
            return tmp.read_text().strip()
        now = time.time()
        if now - last > 60:
            print(f"[ab] poll_marker_waiting remaining_s={int(deadline-now)}"); last = now
        time.sleep(30)
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--hf-name", default="TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--max-dph", type=float, default=0.60)
    ap.add_argument("--poll-min", type=int, default=60)
    ap.add_argument("--skip-offers", default="")
    ap.add_argument("--fuse-flag", default="RULLUR_FUSED_QKV",
                    help="env flag to toggle on/off (RULLUR_FUSED_QKV or RULLUR_FUSED_MLP)")
    ap.add_argument("--tag", default="fusedqkv-ab",
                    help="artifact subdirectory under cells/$RUN_ID/ (fusedqkv-ab or fusedmlp-ab)")
    args = ap.parse_args()
    _check_env()
    skip = {int(x) for x in args.skip_offers.split(",") if x.strip()}
    offer = find_4090_offer(args.max_dph, skip)
    if not offer:
        print("[ab] no 4090 offer", file=sys.stderr); return 1
    print(f"[ab] offer_selected id={offer['id']} dph={offer.get('dph_total')} fuse_flag={args.fuse_flag} tag={args.tag}")
    onstart = ONSTART_SCRIPT.read_text()
    # b2_helper.py is NOT inlined into the onstart anymore — its ~6.3 KB base64
    # blob pushed the rendered onstart over vast.ai's 16384-char `onstart` field
    # limit (cell creation 400 invalid_args). The onstart instead copies it from
    # the extracted source tarball (scripts/b2_helper.py is committed) right
    # after the source pull. No token replacement needed here.
    onstart_b64 = base64.b64encode(onstart.encode()).decode()
    iid = create_instance(offer, f"rullur:{args.run_id}", onstart_b64, args.run_id, args.hf_name,
                          args.fuse_flag, args.tag)
    if iid is None:
        return 1
    start = time.time()
    marker_remote = f"b2:{BUCKET}/cells/{args.run_id}/{args.tag}/result.txt"
    try:
        result = poll_marker(marker_remote, args.poll_min)
        if result is None:
            print("[ab] poll_timeout"); return 1
        print(f"[ab] marker_received: {result}")
        return 0 if result.startswith("SUCCESS") else 1
    finally:
        destroy(iid)
        dph = offer.get("dph_total", 0) or 0
        cost = dph * (time.time() - start) / 3600.0
        print(f"[ab] billed iid={iid} cost_usd={cost:.4f}")


if __name__ == "__main__":
    sys.exit(main())