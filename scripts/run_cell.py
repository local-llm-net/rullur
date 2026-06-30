#!/usr/bin/env python3
"""run_cell.py — One-shot vast.ai driver for a single (model, engine, tier) cell.

Drives a single GPU instance through `scripts/vast_test_payload.sh` against
the snapshot artifacts already in B2. The pattern mirrors `build_snapshot.py`:
the onstart script does everything — pull from B2, extract, run the payload,
upload results back to B2, write a SUCCESS/FAIL marker. The driver polls the
marker, destroys the instance, ledgers the spend.

Usage:
    python3 scripts/run_cell.py \\
        --cell-id "tinyllama-1.1b:rullur:4090" \\
        --hf-name "TinyLlama/TinyLlama-1.1B-Chat-v1.0" \\
        --tier 4090 \\
        --engines "rullur vllm"

Cells are read from `scripts/run_state.py next --tier <T> --engine <E>` but
this driver takes them as args so it stays uncoupled from the babysit loop.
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

# Tier → vast.ai search filter. The `gpu_name` field accepts a single value
# in `{eq: ...}`; regex/OR doesn't work, so each tier picks one model.
# `3060` is for end-to-end validation only — same instances that built the
# snapshots, so reliability is known-good even at the cheapest tier.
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
    print(f"[cell] {event} {kv}", flush=True)


def _rclone_config() -> str:
    return f"""[b2]
type = b2
account = {KEY_ID}
key = {APP_KEY}
hard_delete = true
"""


def _rclone(*args: str, timeout: int = 600) -> subprocess.CompletedProcess:
    config_dir = Path("/tmp/rclone_runcell")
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


def find_gpu_offer(tier: str, max_dph: float,
                   skip_offers: set[int] | None = None,
                   offer_rank: int = 0) -> dict | None:
    """Pick the cheapest verified offer matching the tier.

    `skip_offers` excludes specific offer ids (e.g. ones that just timed out
    on boot). `offer_rank` returns the N-th cheapest match (0 = cheapest).
    """
    f = TIER_FILTERS[tier]
    query = {
        "verified": {"eq": True},
        "external": {"eq": False},
        "rentable": {"eq": True},
        "dph_total": {"lte": max_dph},
        # Need disk for: source tarball + 7 GB models + ~7 GB venvs + a few
        # GB scratch. 100 GB is plenty and keeps cheap offers in scope.
        "disk_space": {"gte": 100},
        "gpu_ram": {"gte": f["min_gpu_ram_mb"]},
        # The rullur binary is built against cudart 12.4 (pytorch:2.4.0-cuda12.4
        # builder image). Hosts with cuda_max_good < 12.4 fail at the very
        # first cudaStreamCreate ("Failed to create CUDA stream"). See
        # scripts/run_smoke.py for the same filter and the underlying root cause.
        "cuda_max_good": {"gte": 12.4},
        "compute_cap": {"gte": f["min_compute_cap"]},
        "gpu_name": {"eq": f["gpu_name"]},
        # gpu_frac < 0.5 = heavily-shared GPU host. We've seen these stall
        # in `actual_status=None` for >1 h before ever booting the container
        # while still billing. Demand a mostly-dedicated GPU.
        "gpu_frac": {"gte": 0.5},
        # disk_bw < 500 MB/s correlates with mid-tar-extract hangs and very
        # slow image pulls. Filter aggressively — there are plenty of >2 GB/s
        # 4090 offers at this price point.
        "disk_bw": {"gte": 500},
        # reliability2 < 0.99 hosts have been the source of every "container
        # never starts" failure today. Same filter the smoke driver uses.
        "reliability2": {"gte": 0.99},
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
    if skip_offers:
        offers = [o for o in offers if o["id"] not in skip_offers]
    if offer_rank >= len(offers):
        return None
    return offers[offer_rank]


def create_instance(offer: dict, label: str, onstart_b64: str,
                    enable_cuda_graph: bool = False,
                    gpu_max_batch: int = 0,
                    enable_fused_qkv: bool = False,
                    enable_fused_mlp: bool = False,
                    enable_fused_attn: bool = False,
                    enable_paged_kv: bool = False,
                    enable_paged_debug: bool = False,
                    enable_profile_decode: bool = False,
                    enable_buffer_pool: bool = False,
                    skip_bench: bool = False) -> int | None:
    # CUDA graph capture default: OFF. The runtime classifier in rullur-cuda
    # defaults to "cuda-ada" (sm_version=89) when RULLUR_CUDA_ARCH/CUDA_ARCH
    # are unset, which turns capture on even on Ampere where the captured
    # decode graph collides with variable-length prefill input_ids. Leaving
    # it off across the grid until the underlying bug is fixed.
    # The --enable-cuda-graph flag forces it on for sm_89 TTFT experiments.
    env = {
        "B2_APPLICATION_KEY_ID": KEY_ID,
        "B2_APPLICATION_KEY": APP_KEY,
        "B2_BUCKET": BUCKET,
    }
    if enable_cuda_graph:
        env["RULLUR_FORCE_CUDA_GRAPH"] = "1"
    else:
        env["RULLUR_DISABLE_CUDA_GRAPH"] = "1"
    # Batched-decode experiment override (D011 step 3): raise the GPU KV-cache
    # slot budget + scheduler clamp so the cell exercises batch>1 decode. The
    # onstart payload reads RULLUR_GPU_MAX_BATCH and threads it into
    # generate_model_config.py (both max_batch_size and gpu_max_batch). 0/unset
    # = the verified single-request path.
    if gpu_max_batch and gpu_max_batch > 1:
        env["RULLUR_GPU_MAX_BATCH"] = str(gpu_max_batch)
    # Fused-proj QKV experiment (#18): wire the existing FusedQKVProj op +
    # split_qkv CUDA kernel into the live LLaMA path (1 GEMM + 1 cheap split
    # instead of 3 Q/K/V GEMMs). Default off — the verified LLaMA path stays
    # byte-identical. The onstart re-exports it so the rullur serve subprocess
    # inherits it regardless of vast.ai env propagation into nested shells.
    if enable_fused_qkv:
        env["RULLUR_FUSED_QKV"] = "1"
    # Fused-proj MLP (gate_up_proj, #22 follow-on / D019): a SEPARATE flag from
    # RULLUR_FUSED_QKV (all four QKV×MLP combos are valid). 1 fused GEMM + 1
    # split instead of 2 gate/up GEMMs. Default off — byte-identical. The D028
    # decode-TPOT hypothesis: at batch=1 the fused GEMV reads the input once +
    # weights contiguously (less memory traffic) AND collapses 2 GPU kernel
    # startups into 1 (launch overhead is hidden per D028, but GPU-side
    # kernel-startup fixed cost is not). Measure via kernel_us.
    if enable_fused_mlp:
        env["RULLUR_FUSED_MLP"] = "1"
    # Deep kernel fusion (D041): fuse RoPE + FlashAttention into one kernel pass.
    # Eliminates 2 RoPE launches + 1 attention launch → 1 fused launch per layer.
    # Default off — the verified separate RoPE + FlashAttention path stays
    # byte-identical (or FP-noise, like the QKV fusion).
    if enable_fused_attn:
        env["RULLUR_FUSED_ATTN"] = "1"
    # Paged-KV experiment (#24): route CUDA attention through the 4D paged KV
    # cache + PagedAttentionV2 + block tables + scatter kernel. Default off —
    # the verified FlashAttention over the flat CudaKVCache path stays
    # byte-identical. Gated behind the paged-KV A/B token-identity cell first.
    if enable_paged_kv:
        env["RULLUR_PAGED_KV"] = "1"
    # Paged batch>1 decode contamination diagnostic (see
    # docs/findings/PAGED_BATCH_DECODE_CONTAMINATION.md): dump the device
    # block_tables/seq_lens once on the first batch>1 decode step so we can see
    # whether the per-request block IDs are distinct (no cross-request block
    # overlap) and seq_lens are per-request. Only meaningful with paged + batch>1.
    if enable_paged_debug:
        env["RULLUR_PAGED_DEBUG"] = "1"
    # D025 decode-step profiling: emit per-decode-forward PROF_DECODE INFO
    # lines splitting the step into host_us / launch_us (async CUDA launch CPU
    # overhead) / kernel_us (explicit backend.synchronize). Used to confirm
    # whether per-step overhead (launch + host) dominates the ~7ms TinyLlama
    # decode TPOT — the re-framed throughput bottleneck. See
    # docs/findings/PAGED_DECODE_KERNEL_IS_BATCHED.md + DECISIONS D025.
    if enable_profile_decode:
        env["RULLUR_PROFILE_DECODE"] = "1"
    # D026 host-path fix: device-buffer free-list pool. Reuse a freed same-size
    # buffer (no cudaMalloc + zeroing H2D copy + cudaFree) on resize — eliminates
    # the ~5ms/step `prepare_for_decode_batch` grow/shrink at batch>1 (the
    # measured host-path culprit; D026 cell 20260625-1216: host_us 57us@batch1 vs
    # ~5ms@batch2). Default off — default path byte-identical (activations are
    # overwritten before read). See CudaBackend::allocate_buffer + DECISIONS D027.
    if enable_buffer_pool:
        env["RULLUR_BUFFER_POOL"] = "1"
    # RULLUR_SKIP_BENCH=1 (with --skip-bench) skips the bench+eval suites in
    # vast_test_payload.sh so the batched-decode identity probe is the first
    # (and only) batch>1 workload — lets the first-N-fire PAGED_DEBUG dumps
    # capture the probe batch (4 real prompts) instead of the bench's
    # degenerate empty-prompt concurrent requests.
    if skip_bench:
        env["RULLUR_SKIP_BENCH"] = "1"
    # RULLUR_DUMP_ACTIVATIONS pass-through (diagnostic, D035): if the driver's own
    # env sets it, forward it to the instance so the serving `rullur serve` logs
    # per-op DUMP_ACT lines on the first forward. No CLI flag — set it in the
    # shell before invoking run_cell.py. Default unset => no-op.
    if os.environ.get("RULLUR_DUMP_ACTIVATIONS"):
        env["RULLUR_DUMP_ACTIVATIONS"] = "1"
    payload = {
        "client_id": "me",
        "image": "pytorch/pytorch:2.4.0-cuda12.4-cudnn9-devel",
        "disk": 200,
        "label": label,
        "env": env,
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
    _log("instance_created", instance_id=iid, dph=offer.get("dph_total"), gpu=offer.get("gpu_name"))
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
    tmp = Path("/tmp/runcell_marker.txt")
    tmp.parent.mkdir(parents=True, exist_ok=True)
    last_log = 0.0
    last_err_log = 0.0
    while time.time() < deadline:
        # A flaky dev-host rclone call (60s TimeoutExpired) MUST NOT crash the
        # driver — the `finally: destroy()` in main() would then kill a healthy
        # cell mid-payload (lost a regression cell at 9.5 min on 2026-06-23 to a
        # single rclone timeout while the cell was still pulling artifacts).
        # Treat any rclone exception as a failed poll and keep waiting.
        try:
            rc = _rclone("copyto", marker_remote, str(tmp), timeout=60)
        except subprocess.TimeoutExpired as e:
            now = time.time()
            if now - last_err_log > 120:
                _log("poll_marker_rclone_timeout", remote=marker_remote,
                     remaining_s=int(deadline - now), err=str(e)[:120])
                last_err_log = now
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


def append_ledger(iid: int, cost: float, run_id: str, cell_id: str) -> None:
    rec = {
        "ts": dt.datetime.now(dt.timezone.utc).isoformat(),
        "instance_id": iid,
        "cost_usd": cost,
        "reason": "cell",
        "run_id": run_id,
        "cell_id": cell_id,
    }
    with LEDGER_PATH.open("a") as f:
        f.write(json.dumps(rec) + "\n")


def build_onstart(*, run_id: str, cell_id: str, hf_name: str, gpu_tier: str,
                  engines: str, marker_key: str,
                  enable_cuda_graph: bool = False,
                  gpu_max_batch: int = 0,
                  enable_fused_qkv: bool = False,
                  enable_fused_mlp: bool = False,
                  enable_fused_attn: bool = False,
                  enable_paged_kv: bool = False,
                  enable_paged_debug: bool = False,
                  enable_profile_decode: bool = False,
                  enable_buffer_pool: bool = False,
                  skip_bench: bool = False) -> str:
    cuda_graph_env = (
        'RULLUR_FORCE_CUDA_GRAPH="1"'
        if enable_cuda_graph
        else 'RULLUR_DISABLE_CUDA_GRAPH="1"'
    )
    # Fused-proj QKV (#18): empty string when off so the export is a harmless
    # no-op line; `RULLUR_FUSED_QKV="1"` when on. Read at graph-build time in
    # LlamaModel::new + the loader dispatch (same process-level value).
    fused_qkv_env = (
        'RULLUR_FUSED_QKV="1"'
        if enable_fused_qkv
        else 'RULLUR_FUSED_QKV=""'
    )
    # Fused MLP (gate_up_proj, D019): SEPARATE flag from RULLUR_FUSED_QKV (all
    # four combos valid + unit-tested). Same empty-when-off pattern. Read at
    # graph-build time in LlamaModel::new. Default off keeps the 2-GEMM path.
    fused_mlp_env = (
        'RULLUR_FUSED_MLP="1"'
        if enable_fused_mlp
        else 'RULLUR_FUSED_MLP=""'
    )
    # Deep kernel fusion (D041): same empty-when-off pattern. Read at graph-build
    # time in the decomposer. Default off keeps the separate RoPE+FlashAttention path.
    fused_attn_env = (
        'RULLUR_FUSED_ATTN="1"'
        if enable_fused_attn
        else 'RULLUR_FUSED_ATTN=""'
    )
    # Paged-KV (#24): same empty-when-off pattern so the export line is a
    # harmless no-op; `RULLUR_PAGED_KV="1"` when on. Read at graph-build time in
    # LlamaModel::new (paged_kv_enabled). Default off keeps the FlashAttention path.
    paged_kv_env = (
        'RULLUR_PAGED_KV="1"'
        if enable_paged_kv
        else 'RULLUR_PAGED_KV=""'
    )
    # Paged batch>1 decode contamination diagnostic: empty when off so the
    # export is a harmless no-op; `RULLUR_PAGED_DEBUG="1"` when on. Read in
    # execute_paged_attention_v2_native (rullur-cuda/src/lib.rs) to gate the
    # fire-once device block_tables/seq_lens readback dump.
    paged_debug_env = (
        'RULLUR_PAGED_DEBUG="1"'
        if enable_paged_debug
        else 'RULLUR_PAGED_DEBUG=""'
    )
    # D025 decode-step profiling: empty when off (harmless no-op export);
    # `RULLUR_PROFILE_DECODE="1"` when on. Read in SessionBackedModel::
    # forward_decode (session_model.rs) to gate the PROF_DECODE host/launch/
    # kernel timing split. Default off keeps the decode path byte-identical.
    profile_decode_env = (
        'RULLUR_PROFILE_DECODE="1"'
        if enable_profile_decode
        else 'RULLUR_PROFILE_DECODE=""'
    )
    # D026 host-path fix: device-buffer free-list pool. Empty when off (harmless
    # no-op export); `RULLUR_BUFFER_POOL="1"` when on. Read in
    # CudaBackend::allocate_buffer/free_buffer (buffer_pool_enabled) to gate the
    # free-list reuse that eliminates the per-step cudaMalloc+zero+cudaFree at
    # batch>1. Default off keeps the path byte-identical.
    buffer_pool_env = (
        'RULLUR_BUFFER_POOL="1"'
        if enable_buffer_pool
        else 'RULLUR_BUFFER_POOL=""'
    )
    # RULLUR_SKIP_BENCH=1 (with --skip-bench): empty when off so the export is a
    # harmless no-op; "1" when on. vast_test_payload.sh gates the bench+eval
    # suites on this so the batched-decode probe is the only batch>1 workload.
    skip_bench_env = (
        'RULLUR_SKIP_BENCH="1"'
        if skip_bench
        else 'RULLUR_SKIP_BENCH=""'
    )
    # Exported into the payload env so vast_test_payload.sh threads it into
    # generate_model_config.py (D011 step 3 batched-decode override). 0 = the
    # verified single-request path (generate_model_config omits gpu_max_batch).
    gpu_max_batch_env = f'export RULLUR_GPU_MAX_BATCH="{gpu_max_batch}"'
    safe_model = hf_name.replace("/", "--")
    # Derive SKIP_ENGINES so vast_test_payload.sh runs only what --engines asked
    # for. Every other engine becomes `<hf_name>:<engine>` in SKIP_ENGINES.
    # Also normalize the engines list to whitespace-separated so the bash
    # `for engine in {engines_list}` loop iterates per-engine. With a raw
    # comma-separated string ("rullur,vllm,sglang,max") bash treats the whole
    # thing as a single token and the per-engine venv pull never fires.
    all_engines = ["rullur", "vllm", "sglang", "max"]
    wanted = {e.strip() for e in engines.replace(",", " ").split() if e.strip()}
    engines_list = " ".join(e for e in all_engines if e in wanted)
    skip_engines = " ".join(
        f"{hf_name}:{eng}" for eng in all_engines if eng not in wanted
    )
    return f"""#!/usr/bin/env bash
set -euxo pipefail
exec > >(tee -a /var/log/rullur_cell.log) 2>&1
echo "=== rullur cell run $(date -u +%FT%TZ) cell={cell_id} ==="

# --- Tools we need ---
apt-get update -y
apt-get install -y --no-install-recommends \\
    curl ca-certificates git unzip jq lsof psmisc procps \\
    libnuma1
curl -sfL https://rclone.org/install.sh | bash
curl -LsSf https://astral.sh/uv/install.sh | sh
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# --- Rclone config ---
mkdir -p ~/.config/rclone
cat > ~/.config/rclone/rclone.conf <<EOF
[b2]
type = b2
account = ${{B2_APPLICATION_KEY_ID}}
key = ${{B2_APPLICATION_KEY}}
hard_delete = true
EOF

# --- Background log streamer (push to B2 every 30s for live diagnostics) ---
(
  while true; do
    sleep 30
    rclone copyto /var/log/rullur_cell.log \\
      "b2:${{B2_BUCKET}}/cells/{run_id}/{cell_id}/onstart.log" --checksum 2>/dev/null || true
  done
) &
LOG_SYNC_PID=$!
trap "kill ${{LOG_SYNC_PID}} 2>/dev/null || true" EXIT

# --- Pull artifacts from B2 ---
cd /root
mkdir -p snapshots models benchmark-corpus scripts

echo "=== pulling snapshots/ ==="
# Pull only what this cell needs. The previous bulk `rclone copy snapshots/`
# fetched ~7 GB of vllm/sglang/max venvs even when --engines was just
# "rullur", and a single hung tar -xzf of uv-venv-vllm-latest.tar.gz
# stalled the cell for 50+ min in our first attempt. Drive artifact
# selection from the --engines list instead.
#
# Always-needed: the newest rullur binary + the bench client venv + versions.json.
# Per requested engine: only that engine's venv tarball.
NEWEST_RULLUR_REMOTE=$(rclone lsf "b2:${{B2_BUCKET}}/snapshots/" --max-depth 1 \\
    --format tp --separator "|" 2>/dev/null \\
    | awk -F'|' '$2 ~ /^rullur-cuda-release-.*\\.tar\\.gz$/ {{print $1"|"$2}}' \\
    | sort -r | head -1 | cut -d'|' -f2)
if [[ -z "$NEWEST_RULLUR_REMOTE" ]]; then
    echo "FAIL: no rullur-cuda-release-*.tar.gz in snapshots/"; exit 1
fi
echo "  pull rullur binary: $NEWEST_RULLUR_REMOTE"
rclone copyto "b2:${{B2_BUCKET}}/snapshots/$NEWEST_RULLUR_REMOTE" \\
    /root/snapshots/$NEWEST_RULLUR_REMOTE --checksum

echo "  pull bench venv"
rclone copyto "b2:${{B2_BUCKET}}/snapshots/uv-venv-bench-latest.tar.gz" \\
    /root/snapshots/uv-venv-bench-latest.tar.gz --checksum

rclone copyto "b2:${{B2_BUCKET}}/snapshots/versions.json" \\
    /root/snapshots/versions.json --checksum 2>/dev/null || true

for engine in {engines_list}; do
    case "$engine" in
        rullur) ;;  # binary already pulled above
        vllm|sglang|max)
            venv_tar="uv-venv-${{engine}}-latest.tar.gz"
            echo "  pull engine venv: $venv_tar"
            rclone copyto "b2:${{B2_BUCKET}}/snapshots/$venv_tar" \\
                "/root/snapshots/$venv_tar" --checksum
            ;;
        *) echo "  unknown engine '$engine'; skipping venv pull" ;;
    esac
done

echo "=== pulling models/{safe_model}.tar.gz ==="
rclone copyto "b2:${{B2_BUCKET}}/models/{safe_model}.tar.gz" \\
    /root/models/{safe_model}.tar.gz --checksum

echo "=== pulling benchmark-corpus/ ==="
rclone copy "b2:${{B2_BUCKET}}/benchmark-corpus/" /root/benchmark-corpus/ --checksum

# --- Pull rullur source for scripts/vast_test_payload.sh + gpu_sampler.py etc ---
# Same B2-mtime sort as the binary selector — the filename suffix is a git SHA
# which is alphabetical, not chronological, so a plain `sort -r` would pick an
# older src tarball over a newly built one whose SHA happens to start with 0.
SRC_REMOTE=$(rclone lsf "b2:${{B2_BUCKET}}/snapshots-src/" --max-depth 1 \\
    --format tp --separator "|" 2>/dev/null \\
    | awk -F'|' '$2 ~ /\\.tar\\.gz$/ {{print $1"|"$2}}' \\
    | sort -r | head -1 | cut -d'|' -f2)
if [[ -z "$SRC_REMOTE" ]]; then
    echo "FAIL: no source tarball found in snapshots-src/"; exit 1
fi
echo "=== pulling source $SRC_REMOTE ==="
rclone copyto "b2:${{B2_BUCKET}}/snapshots-src/$SRC_REMOTE" /root/rullur-src.tar.gz --checksum
mkdir -p /root/rullur-src && tar -xzf /root/rullur-src.tar.gz -C /root/rullur-src

# --- Stage on instance: vast_test_payload expects ./rullur, ./venvs/{{engine}}, ./models/{{model}}, ./benchmark-corpus, ./scripts/* ---
echo "=== extracting snapshots ==="
# Venv tarballs have top-level entries `bench/`, `vllm/`, `sglang/`, `max/`
# (per snapshot_builder.sh phase2: `tar czf ... -C ${{venv_base}} <engine>`).
# Extract them under /root/venvs/ so they land at /root/venvs/<engine>/ —
# which is where vast_test_payload.sh looks (`if [[ -d ./venvs/<engine> ]]`).
mkdir -p /root/venvs
for tar in /root/snapshots/uv-venv-*.tar.gz; do
    [[ -e "$tar" ]] || continue
    base=$(basename "$tar")
    echo "  extract $base -> /root/venvs/"
    tar -xzf "$tar" -C /root/venvs
done

NEWEST_RULLUR=$(ls -t /root/snapshots/rullur-cuda-release-*.tar.gz 2>/dev/null | head -1)
if [[ -z "$NEWEST_RULLUR" ]]; then
    echo "FAIL: no rullur-cuda-release-*.tar.gz in snapshots/"; exit 1
fi
echo "  extract newest rullur binary: $(basename "$NEWEST_RULLUR")"
tar -xzf "$NEWEST_RULLUR" -C /root
test -x /root/rullur || {{ echo "FAIL: tar did not produce /root/rullur"; exit 1; }}

echo "=== extracting model {safe_model} ==="
mkdir -p /root/models
tar -xzf /root/models/{safe_model}.tar.gz -C /root/models
rm -f /root/models/{safe_model}.tar.gz

# Copy scripts from source so vast_test_payload.sh can find sibling scripts.
cp -r /root/rullur-src/scripts/* /root/scripts/

# Verify the binary
if [[ ! -x /root/rullur ]]; then
    echo "FAIL: /root/rullur not found after snapshot extraction"; ls -la /root | head -20; exit 1
fi
# Diagnostic only — don't let a missing /root/venvs (or empty listing) abort the
# whole onstart via `set -euo pipefail`. The actual existence check is per-engine
# inside vast_test_payload.sh (`if [[ -d ./venvs/<engine> ]]`).
ls -la /root/rullur 2>&1 | head -5 || true
ls -la /root/venvs/ 2>&1 | head -10 || true

# --- Run the payload ---
cd /root
export RUN_ID="{run_id}"
export GPU_TIER="{gpu_tier}"
export MODELS="{hf_name}"
export DESTROY_ON_EXIT=0
# Belt-and-suspenders: also export the CUDA graph flag here so
# vast_test_payload subprocesses inherit it regardless of how vast.ai
# propagates the container-level env into nested shells. Mirrors the
# choice made in create_instance.
export {cuda_graph_env}
# D011 step 3 batched-decode override: threaded into generate_model_config.py
# by vast_test_payload.sh (both max_batch_size and gpu_max_batch). 0 = single.
{gpu_max_batch_env}
# Fused-proj QKV experiment (#18): default off (empty) keeps the verified
# 3-Gemm LLaMA path; on wires FusedQKVProj + split_qkv into the live path.
export {fused_qkv_env}
# Fused MLP (gate_up_proj, D019): default off (empty) keeps the verified 2-GEMM
# path; on wires FusedGateUpProj + split_gate_up. Separate from QKV.
export {fused_mlp_env}
# Deep kernel fusion (D041): default off (empty) keeps the verified separate
# RoPE+FlashAttention path; on fuses RoPE+FlashAttention into one kernel.
export {fused_attn_env}
# Paged-KV experiment (#24): default off (empty) keeps the verified
# FlashAttention path; on routes attention through the 4D paged KV cache.
export {paged_kv_env}
# Paged batch>1 decode contamination diagnostic: default off (empty); on dumps
# the device block_tables/seq_lens once on the first batch>1 decode step.
export {paged_debug_env}
# D025 decode-step profiling: default off (empty); on emits PROF_DECODE INFO
# lines splitting each decode forward into host_us / launch_us / kernel_us.
export {profile_decode_env}
# D026 host-path fix: default off (empty) keeps the per-step cudaMalloc+zero+
# cudaFree path; on enables the device-buffer free-list pool that eliminates
# the ~5ms/step prepare_for_decode_batch grow/shrink at batch>1.
export {buffer_pool_env}
# Skip bench+eval so the batched-decode probe is the only batch>1 workload
# (lets the first-N-fire PAGED_DEBUG dumps capture the probe batch).
export {skip_bench_env}
# vast_test_payload.sh runs all 4 engines unconditionally unless SKIP_ENGINES
# names them. Derive SKIP_ENGINES from --engines so a "--engines vllm" cell
# actually runs only vllm (otherwise rullur runs first for 10 minutes and
# we pay for engine work the cell didn't ask for, as happened on cells
# v1-v7 of the dry-run).
export SKIP_ENGINES="{skip_engines}"
chmod +x scripts/vast_test_payload.sh

set +e
bash scripts/vast_test_payload.sh
RC=$?
set -e

# --- Final marker upload ---
if [[ $RC -eq 0 ]]; then
    RESULT="SUCCESS cell={cell_id} rc=$RC engines='{engines}' host=$(hostname)"
else
    RESULT="FAIL cell={cell_id} rc=$RC host=$(hostname)"
fi
echo "$RESULT" > /tmp/result.txt
rclone copyto /var/log/rullur_cell.log "b2:${{B2_BUCKET}}/cells/{run_id}/{cell_id}/onstart.log" --checksum || true
rclone copyto /tmp/result.txt "b2:${{B2_BUCKET}}/{marker_key}" --checksum
echo "marker uploaded to {marker_key}"
"""


def main() -> int:
    ap = argparse.ArgumentParser(description="One-shot vast.ai cell driver")
    ap.add_argument("--cell-id", required=True, help="e.g. tinyllama-1.1b:rullur:4090")
    ap.add_argument("--hf-name", required=True, help="HF model id (e.g. TinyLlama/TinyLlama-1.1B-Chat-v1.0)")
    ap.add_argument("--tier", required=True, choices=list(TIER_FILTERS), help="GPU tier")
    ap.add_argument("--engines", default="rullur vllm", help="space-separated engines to actually benchmark (informational)")
    ap.add_argument("--run-id", default=None, help="defaults to YYYYMMDD-HHMMSS-cell")
    ap.add_argument("--max-dph", type=float, default=0.80, help="max $/hr")
    ap.add_argument("--hard-cap-usd", type=float, default=5.00, help="hard $ ceiling")
    ap.add_argument("--wallclock-min", type=int, default=90, help="payload wallclock cap (min)")
    ap.add_argument("--poll-min", type=int, default=120, help="how long the driver polls (min)")
    ap.add_argument("--skip-offers", default="", help="comma-separated offer IDs to exclude (eg. ones that stuck on boot)")
    ap.add_argument("--offer-rank", type=int, default=0, help="N-th cheapest offer (0=cheapest)")
    ap.add_argument("--enable-cuda-graph", action="store_true",
                    help="Set RULLUR_FORCE_CUDA_GRAPH=1 (default disables capture)")
    ap.add_argument("--gpu-max-batch", type=int, default=0,
                    help="Batched-decode override (D011 step 3): raise GPU KV slot budget + "
                         "scheduler clamp to N. 0 = single-request (verified default).")
    ap.add_argument("--enable-fused-qkv", action="store_true",
                    help="Set RULLUR_FUSED_QKV=1 — wire FusedQKVProj + split_qkv into the "
                         "live LLaMA path (1 GEMM + 1 split vs 3 Q/K/V GEMMs). Default off.")
    ap.add_argument("--enable-fused-mlp", action="store_true",
                    help="Set RULLUR_FUSED_MLP=1 — wire FusedGateUpProj + split_gate_up into the "
                         "live LLaMA path (1 GEMM + 1 split vs 2 gate/up GEMMs). Separate flag "
                         "from --enable-fused-qkv; all 4 QKV×MLP combos valid. Default off.")
    ap.add_argument("--enable-fused-attn", action="store_true",
                    help="Set RULLUR_FUSED_ATTN=1 — fuse RoPE + FlashAttention into one kernel "
                         "pass (D041). Eliminates 2 RoPE launches + 1 attn launch per layer. "
                         "Default off; on is correct (rotate_half, GQA-aware) but not byte-identical.")
    ap.add_argument("--enable-paged-kv", action="store_true",
                    help="Set RULLUR_PAGED_KV=1 — route CUDA attention through the 4D paged "
                         "KV cache + PagedAttentionV2 + block tables (#24). Default off.")
    ap.add_argument("--paged-debug", action="store_true",
                    help="Set RULLUR_PAGED_DEBUG=1 — dump device block_tables/seq_lens once on "
                         "the first batch>1 decode step (paged-batch>1 contamination diagnostic).")
    ap.add_argument("--profile-decode", action="store_true",
                    help="Set RULLUR_PROFILE_DECODE=1 (D025) — emit per-decode-forward PROF_DECODE "
                         "INFO lines splitting the step into host_us / launch_us / kernel_us, to "
                         "confirm whether per-step overhead dominates decode TPOT. Use with "
                         "--enable-paged-kv to profile the paged path.")
    ap.add_argument("--buffer-pool", action="store_true",
                    help="Set RULLUR_BUFFER_POOL=1 (D026) — enable the device-buffer free-list pool "
                         "that eliminates the per-step cudaMalloc+zero+cudaFree in "
                         "prepare_for_decode_batch at batch>1 (the ~5ms host-path culprit). Default "
                         "off; on is byte-identical (activations are overwritten before read).")
    ap.add_argument("--skip-bench", action="store_true",
                    help="Set RULLUR_SKIP_BENCH=1 — skip the bench+eval suites so the "
                         "batched-decode identity probe is the FIRST (and only) batch>1 "
                         "workload. Use with --paged-debug so the first-N-fire dumps capture "
                         "the PROBE batch (4 real prompts) instead of the bench's degenerate "
                         "empty-prompt concurrent requests.")
    args = ap.parse_args()

    _check_env()
    run_id = args.run_id or f"{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%d-%H%M%S')}-cell"
    label = f"rullur:{run_id}"
    marker_key = f"cells/{run_id}/{args.cell_id}/result.txt"
    marker_remote = f"b2:{BUCKET}/{marker_key}"

    onstart = build_onstart(
        run_id=run_id,
        cell_id=args.cell_id,
        hf_name=args.hf_name,
        gpu_tier=args.tier,
        engines=args.engines,
        marker_key=marker_key,
        enable_cuda_graph=args.enable_cuda_graph,
        gpu_max_batch=args.gpu_max_batch,
        enable_fused_qkv=args.enable_fused_qkv,
        enable_fused_mlp=args.enable_fused_mlp,
        enable_fused_attn=args.enable_fused_attn,
        enable_paged_kv=args.enable_paged_kv,
        enable_paged_debug=args.paged_debug,
        enable_profile_decode=args.profile_decode,
        enable_buffer_pool=args.buffer_pool,
        skip_bench=args.skip_bench,
    )
    onstart_b64 = base64.b64encode(onstart.encode()).decode()

    skip_ids = {int(x) for x in args.skip_offers.split(",") if x.strip()}
    offer = find_gpu_offer(args.tier, args.max_dph, skip_offers=skip_ids, offer_rank=args.offer_rank)
    if offer is None:
        _log("no_offer", tier=args.tier, max_dph=args.max_dph)
        print(f"error: no {args.tier} offers <= ${args.max_dph}/hr", file=sys.stderr)
        return 1
    dph = float(offer.get("dph_total", 0.0))
    projected = dph * (args.wallclock_min / 60.0)
    if projected > args.hard_cap_usd:
        _log("hard_cap_would_breach", projected=projected, cap=args.hard_cap_usd)
        return 1
    _log("offer_selected",
         offer_id=offer["id"], gpu=offer.get("gpu_name"),
         gpu_ram=offer.get("gpu_ram"), dph=dph, projected_max_cost_usd=projected)

    iid = create_instance(offer, label, onstart_b64,
                          enable_cuda_graph=args.enable_cuda_graph,
                          gpu_max_batch=args.gpu_max_batch,
                          enable_fused_qkv=args.enable_fused_qkv,
                          enable_fused_mlp=args.enable_fused_mlp,
                          enable_fused_attn=args.enable_fused_attn,
                          enable_paged_kv=args.enable_paged_kv,
                          enable_paged_debug=args.paged_debug,
                          enable_profile_decode=args.profile_decode,
                          enable_buffer_pool=args.buffer_pool,
                          skip_bench=args.skip_bench)
    if iid is None:
        return 1

    start = time.time()
    try:
        result = poll_marker(marker_remote, args.poll_min)
        if result is None:
            _log("poll_timeout", minutes=args.poll_min)
            return 1
        _log("marker_received", body=result)
        if not result.startswith("SUCCESS"):
            log_local = Path(f"/tmp/cell-{run_id}-{args.cell_id.replace(':', '-')}.log")
            _rclone("copyto", f"b2:{BUCKET}/cells/{run_id}/{args.cell_id}/onstart.log",
                    str(log_local), timeout=60)
            if log_local.exists():
                tail = "\n".join(log_local.read_text(errors="replace").splitlines()[-120:])
                print(f"\n--- last 120 lines of cell onstart.log ---\n{tail}\n--- end ---\n",
                      flush=True)
            return 1
        return 0
    finally:
        destroy_instance(iid)
        elapsed_h = (time.time() - start) / 3600.0
        cost = dph * elapsed_h
        append_ledger(iid, cost, run_id, args.cell_id)
        _log("billed", instance_id=iid, cost_usd=cost)


if __name__ == "__main__":
    sys.exit(main())
