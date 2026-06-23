#!/usr/bin/env bash
# Fused-proj QKV A/B identity probe (#18). One instance, same model weights +
# GPU. Starts the rullur server with RULLUR_FUSED_QKV=1, probes fixed greedy
# prompts (full text captured); restarts it with the flag unset; probes again;
# diffs per-prompt. A shared-prefix-then-flip = FP-noise from a differently-
# tiled fused GEMM (acceptable for an env-gated perf experiment); diverge-from-
# char-0 = a wiring bug (Q/K/V row-stack vs split-kernel mismatch). Writes a
# result marker + uploads ab/{fused,control,diff}.json + onstart.log to B2.
set -euo pipefail
exec > >(tee -a /var/log/rullur_cell.log) 2>&1

# Artifact subdirectory + the fuse flag are configurable so this same probe can
# verify either the QKV fuse (#18) or the MLP gate_up fuse (#18 follow-on), and
# (via run_paged_kv_ab.py) the paged-KV bridge (#24, FUSE_FLAG=RULLUR_PAGED_KV).
# Defaults preserve the #18 QKV A/B path unchanged.
FUSE_TAG="${FUSE_TAG:-fusedqkv-ab}"
echo "=== fused-proj A/B probe $(date -u +%FT%TZ) run_id=${RUN_ID:-?} tag=${FUSE_TAG} ==="

export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# b2_helper.py: pure-Python B2 REST (urllib); bypasses rclone B2-auth flakiness
# (the failure that killed builds #1/#2 + the 1948 paged-KV cell blind). Pulled
# EARLY below (tiny ~4.7 KB) so binary + source pulls use it PRIMARY (rclone
# fallback). NOT inlined (its ~6.3 KB base64 blob exceeds vast.ai's 16384-char
# onstart limit). Source tarball also has it (backup cp after extraction).

# --- Cred-presence check (loud + early; mirror build_snapshot.py) ---
echo "cell env: B2_BUCKET=${B2_BUCKET:-<empty>} B2_KEY_ID_len=${#B2_APPLICATION_KEY_ID} B2_APP_KEY_len=${#B2_APPLICATION_KEY} HF_TOKEN=${HF_TOKEN:+set}"
if [ -z "${B2_APPLICATION_KEY_ID:-}" ] || [ -z "${B2_APPLICATION_KEY:-}" ] || [ -z "${B2_BUCKET:-}" ]; then
  echo "FATAL: B2 creds missing in cell env — cannot upload artifacts. Aborting."
  exit 2
fi

# --- Tools: apt installs rclone (robust Debian mirror; drops the fragile
#     single-host `curl rclone.org/install.sh` that flaked on builds #1/#2) ---
apt-get update -y
apt-get install -y --no-install-recommends curl ca-certificates git unzip jq lsof psmisc procps libnuma1 rclone

# --- Rclone config (for the large binary + model downloads; log/marker use b2_helper) ---
mkdir -p ~/.config/rclone
cat > ~/.config/rclone/rclone.conf <<EOF
[b2]
type = b2
account = ${B2_APPLICATION_KEY_ID}
key = ${B2_APPLICATION_KEY}
hard_delete = true
EOF

# Pull b2_helper.py EARLY (tiny) so binary+source pulls below use it PRIMARY.
# Best-effort: if this tiny rclone pull fails, the cp from the extracted source
# (after the source pull) still installs it before the probe/log uploads.
if rclone copyto "b2:${B2_BUCKET}/scripts/b2_helper.py" /usr/local/bin/b2_helper.py --retries 3 2>/dev/null; then
  chmod +x /usr/local/bin/b2_helper.py
  echo "b2_helper.py installed early via rclone ($(wc -c </usr/local/bin/b2_helper.py 2>/dev/null) bytes)"
else
  echo "WARN: early b2_helper.py rclone pull failed; will cp from extracted source after the source pull"
fi

# Final log flush on any exit via b2_helper (survives rclone being broken).
flush_log() {
  python3 /usr/local/bin/b2_helper.py put /var/log/rullur_cell.log "cells/${RUN_ID}/${FUSE_TAG}/onstart.log" 2>/dev/null || true
}
# --- Log streamer (pure-python; every 30s) ---
(
  while true; do sleep 30; flush_log; done
) &
LOG_SYNC_PID=$!
trap 'kill ${LOG_SYNC_PID} 2>/dev/null || true; flush_log' EXIT
flush_log  # immediate first upload so early crashes are visible without 30s wait

cd /root
mkdir -p snapshots models scripts

# Pull newest rullur binary (~100 MB). b2_helper PRIMARY (bypasses rclone B2
# auth); rclone fallback. rclone lsf listing is quick; if it flakes, fall back
# to EXPECTED_BIN_SHA (default build-#4 sha) to construct the filename.
NEWEST_RULLUR_REMOTE=$(rclone lsf "b2:${B2_BUCKET}/snapshots/" --max-depth 1 \
    --format tp --separator "|" 2>/dev/null \
    | awk -F'|' '$2 ~ /^rullur-cuda-release-.*\.tar\.gz$/ {print $1"|"$2}' \
    | sort -r | head -1 | cut -d'|' -f2)
NEWEST_RULLUR_REMOTE="${NEWEST_RULLUR_REMOTE:-rullur-cuda-release-${EXPECTED_BIN_SHA:-124bcaa}.tar.gz}"
echo "pull rullur binary: $NEWEST_RULLUR_REMOTE"
if python3 /usr/local/bin/b2_helper.py get "snapshots/$NEWEST_RULLUR_REMOTE" /root/rullur-bin.tar.gz 2>/var/log/b2helper_bin.err; then
  echo "binary via b2_helper"
else
  echo "b2_helper binary pull failed; rclone fallback:"; tail -3 /var/log/b2helper_bin.err 2>/dev/null
  rclone copyto "b2:${B2_BUCKET}/snapshots/$NEWEST_RULLUR_REMOTE" /root/rullur-bin.tar.gz --checksum --retries 3
fi
tar -xzf /root/rullur-bin.tar.gz -C /root
test -x /root/rullur || { echo "FAIL: no /root/rullur"; flush_log; exit 1; }

# Pull source (~2.6 MB; for generate_model_config.py). b2_helper PRIMARY;
# rclone fallback. EXPECTED_SRC_SHA fallback if the rclone lsf listing flakes.
SRC_REMOTE=$(rclone lsf "b2:${B2_BUCKET}/snapshots-src/" --max-depth 1 \
    --format tp --separator "|" 2>/dev/null \
    | awk -F'|' '$2 ~ /\.tar\.gz$/ {print $1"|"$2}' | sort -r | head -1 | cut -d'|' -f2)
SRC_REMOTE="${SRC_REMOTE:-rullur-src-${EXPECTED_SRC_SHA:-124bcaa}.tar.gz}"
echo "pull source: $SRC_REMOTE"
if python3 /usr/local/bin/b2_helper.py get "snapshots-src/$SRC_REMOTE" /root/rullur-src.tar.gz 2>>/var/log/b2helper_src.err; then
  echo "source via b2_helper"
else
  echo "b2_helper source pull failed; rclone fallback:"; tail -3 /var/log/b2helper_src.err 2>/dev/null
  rclone copyto "b2:${B2_BUCKET}/snapshots-src/$SRC_REMOTE" /root/rullur-src.tar.gz --checksum --retries 3
fi
mkdir -p /root/rullur-src && tar -xzf /root/rullur-src.tar.gz -C /root/rullur-src
cp -r /root/rullur-src/scripts/* /root/scripts/
# Belt-and-suspenders: ensure b2_helper.py is on disk from the extracted source
# (in case the early rclone pull above failed or pulled a stale copy).
cp /root/rullur-src/scripts/b2_helper.py /usr/local/bin/b2_helper.py && chmod +x /usr/local/bin/b2_helper.py 2>/dev/null || true

# Pull the A/B probe from B2 scripts/ (b2_helper first; rclone fallback) — the
# snapshot's source tarball is built from a sha that may predate this probe, so
# don't rely on it being present. Canonical copy: b2:rullur-bench/scripts/.
if python3 /usr/local/bin/b2_helper.py get "scripts/verify_fused_qkv_ab.py" /root/scripts/verify_fused_qkv_ab.py 2>>/var/log/b2helper_probe.err; then
  echo "probe via b2_helper"
else
  echo "b2_helper probe pull failed; rclone fallback:"; cat /var/log/b2helper_probe.err
  rclone copyto "b2:${B2_BUCKET}/scripts/verify_fused_qkv_ab.py" /root/scripts/verify_fused_qkv_ab.py --checksum
fi
test -f /root/scripts/verify_fused_qkv_ab.py || { echo "FAIL: probe script not found"; exit 1; }

# --- Pull + extract model (rclone; large ~GBs, retries) ---
SAFE_MODEL="${HF_MODEL//\//--}"
echo "pull model: ${SAFE_MODEL}.tar.gz"
rclone copyto "b2:${B2_BUCKET}/models/${SAFE_MODEL}.tar.gz" /root/model.tar.gz --checksum --retries 3
mkdir -p /root/models
tar -xzf /root/model.tar.gz -C /root/models
MODEL_DIR="/root/models/${HF_MODEL}"
test -d "$MODEL_DIR" || { echo "FAIL: model dir $MODEL_DIR not found"; ls -la /root/models; exit 1; }

# --- Generate rullur config (verified single-request path: gpu_max_batch=1) ---
RULLUR_CONFIG=/tmp/rullur_ab.toml
python3 /root/scripts/generate_model_config.py \
    --model-path "$MODEL_DIR" --backend cuda --port 8000 --output "$RULLUR_CONFIG"
echo "=== rullur_config ==="; cat "$RULLUR_CONFIG"

# --- start_server <fused_value> : "1" = fused, "0" = control (unset) ---
# The flag name is configurable via the FUSE_FLAG env var (set by the launcher)
# so the same probe can verify either RULLUR_FUSED_QKV or RULLUR_FUSED_MLP. Defaults
# to RULLUR_FUSED_QKV (the #18 QKV A/B path is unchanged).
FUSE_FLAG="${FUSE_FLAG:-RULLUR_FUSED_QKV}"
start_server() {
  local fused="$1"
  pkill -f "rullur serve" 2>/dev/null || true
  sleep 2
  local extra_env
  if [[ "$fused" == "1" ]]; then
    extra_env="${FUSE_FLAG}=1"
  else
    extra_env="${FUSE_FLAG}=0"
  fi
  echo "=== starting rullur (${FUSE_FLAG}=$fused, RULLUR_DISABLE_CUDA_GRAPH=1) ==="
  env $extra_env RULLUR_DISABLE_CUDA_GRAPH=1 RULLUR_LOG=info \
      /root/rullur serve --config "$RULLUR_CONFIG" > /tmp/rullur_${fused}.log 2>&1 &
  local pid=$!
  # Wait for readiness (up to 90s).
  for i in $(seq 1 90); do
    if curl -s --max-time 3 http://127.0.0.1:8000/health/ready >/dev/null 2>&1; then
      echo "ready after ${i}s (${FUSE_FLAG}=$fused)"
      return 0
    fi
    if ! kill -0 "$pid" 2>/dev/null; then
      echo "FAIL: rullur (fused=$fused) exited early"; tail -40 /tmp/rullur_${fused}.log; exit 1
    fi
    sleep 1
  done
  echo "FAIL: rullur (fused=$fused) not ready in 90s"; tail -40 /tmp/rullur_${fused}.log; exit 1
}

mkdir -p /tmp/ab

start_server 1
python3 /root/scripts/verify_fused_qkv_ab.py --base-url http://127.0.0.1:8000 \
    --model "$HF_MODEL" --tag fused --output-dir /tmp/ab
pkill -f "rullur serve" 2>/dev/null || true; sleep 3

start_server 0
python3 /root/scripts/verify_fused_qkv_ab.py --base-url http://127.0.0.1:8000 \
    --model "$HF_MODEL" --tag control --output-dir /tmp/ab
pkill -f "rullur serve" 2>/dev/null || true; sleep 2

# --- Diff fused vs control per prompt ---
python3 - <<'PYDIFF'
import json, os
fused=json.load(open("/tmp/ab/fused.json"))["prompts"]
control=json.load(open("/tmp/ab/control.json"))["prompts"]
diffs=[]
for f,c in zip(fused,control):
    ft,ct=f["text"],c["text"]
    # common char prefix length
    cp=0
    while cp<min(len(ft),len(ct)) and ft[cp]==ct[cp]: cp+=1
    same = (ft==ct)
    diverge_at_token1 = (not same and cp==0)
    diffs.append({"id":f["id"],"same":same,"common_prefix_chars":cp,
                  "fused_chars":len(ft),"control_chars":len(ct),
                  "fused_finish":f.get("finish_reason"),"control_finish":c.get("finish_reason"),
                  "diverge_from_char0":diverge_at_token1,
                  "fused_head":ft[:80],"control_head":ct[:80]})
    print(f"  {f['id']:18} same={same} common_prefix={cp} fused={len(ft)}c control={len(ct)}c finish={f.get('finish_reason')}/{c.get('finish_reason')}")
n_same=sum(1 for d in diffs if d["same"])
n_div0=sum(1 for d in diffs if d["diverge_from_char0"])
# Verdict: PASS = all byte-identical. AMBIG = some diverge but all share a prefix
# (FP-noise, acceptable for env-gated experiment). FAIL = any diverge from char 0
# (wiring bug suspected).
if n_same==len(diffs): verdict="PASS"
elif n_div0>0: verdict="FAIL_wiring_suspected"
else: verdict="AMBIG_fpnoise_shared_prefix"
res={"probe":"fused_qkv_ab","n_prompts":len(diffs),"n_same":n_same,
     "n_diverge_from_char0":n_div0,"verdict":verdict,"diffs":diffs}
json.dump(res,open("/tmp/ab/diff.json","w"),indent=2)
print(f"VERDICT: {verdict}  same={n_same}/{len(diffs)}  diverge-from-char0={n_div0}")
open("/tmp/ab/verdict.txt","w").write(verdict)
PYDIFF

VERDICT=$(cat /tmp/ab/verdict.txt)
echo "fused-proj A/B verdict: $VERDICT (tag=${FUSE_TAG})"
if [[ "$VERDICT" == "FAIL_wiring_suspected" ]]; then
  echo "FAIL ${FUSE_TAG} verdict=$VERDICT host=$(hostname)" > /tmp/result.txt
else
  echo "SUCCESS ${FUSE_TAG} verdict=$VERDICT host=$(hostname)" > /tmp/result.txt
fi

# --- Upload artifacts: ab/ dir via rclone (directory copy); marker + log via
#     b2_helper (bulletproof — the driver polls the marker, so it MUST land even
#     if rclone is broken) ---
rclone copy /tmp/ab "b2:${B2_BUCKET}/cells/${RUN_ID}/${FUSE_TAG}/" --checksum || true
rclone copyto /tmp/rullur_1.log "b2:${B2_BUCKET}/cells/${RUN_ID}/${FUSE_TAG}/rullur_fused.log" --checksum || true
rclone copyto /tmp/rullur_0.log "b2:${B2_BUCKET}/cells/${RUN_ID}/${FUSE_TAG}/rullur_control.log" --checksum || true
python3 /usr/local/bin/b2_helper.py put /var/log/rullur_cell.log "cells/${RUN_ID}/${FUSE_TAG}/onstart.log" || true
python3 /usr/local/bin/b2_helper.py put /tmp/result.txt "cells/${RUN_ID}/${FUSE_TAG}/result.txt" || true
echo "marker uploaded to cells/${RUN_ID}/${FUSE_TAG}/result.txt"