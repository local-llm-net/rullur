#!/usr/bin/env bash
# gpuemu paged-KV fuzz onstart (vast.ai 4090 cell).
#
# Isolates whether the paged-KV degenerate-output bug is in the kernel/scatter
# MATH vs the wiring by running two differentials:
#   1. GPU-less numpy differential (diff_fuzz_paged.py): kut (faithful .cu port,
#      carries bugs) vs ref (independent correct fp64). Catches algorithm bugs
#      immediately with no GPU. Reproduces the V2 missing-local_max-broadcast
#      bug in numpy.
#   2. gpuemu fuzz: the REAL CUDA kernel (compiled via nvcc) vs fp64 ref.
#      Catches .cu bugs the numpy port might have missed.
#
# Uploads fuzz_result.txt marker + fuzz.log to cells/<RUN_ID>/pagedkv-fuzz/.
set -euo pipefail
exec > >(tee -a /var/log/rullur_cell.log) 2>&1

echo "=== gpuemu paged-KV fuzz $(date -u +%FT%TZ) run_id=${RUN_ID:-?} ==="
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"

# b2_helper.py from B2_HELPER_B64 env (canonical pattern; see
# scripts/fused_qkv_ab_onstart.sh:21-30). ~6.3 KB base64 blob lives in env to
# stay under vast.ai's 16384-char onstart limit.
echo "${B2_HELPER_B64:-}" | base64 -d > /usr/local/bin/b2_helper.py 2>/dev/null \
  && chmod +x /usr/local/bin/b2_helper.py \
  || echo "WARN: B2_HELPER_B64 unset/undecodable — pulls fall back to rclone"
test -x /usr/local/bin/b2_helper.py && echo "b2_helper.py installed ($(wc -c </usr/local/bin/b2_helper.py) bytes)"

# Cred check (loud + early).
echo "cell env: B2_BUCKET=${B2_BUCKET:-<empty>} B2_KEY_ID_len=${#B2_APPLICATION_KEY_ID} HF_TOKEN=${HF_TOKEN:+set}"
if [ -z "${B2_APPLICATION_KEY_ID:-}" ] || [ -z "${B2_APPLICATION_KEY:-}" ] || [ -z "${B2_BUCKET:-}" ]; then
  echo "FATAL: B2 creds missing — cannot upload artifacts. Aborting."; exit 2
fi

apt-get update -y
apt-get install -y --no-install-recommends curl ca-certificates git unzip jq lsof psmisc procps libnuma1 rclone

# Rclone config.
mkdir -p ~/.config/rclone
cat > ~/.config/rclone/rclone.conf <<EOF
[b2]
type = b2
account = ${B2_APPLICATION_KEY_ID}
key = ${B2_APPLICATION_KEY}
hard_delete = true
EOF

flush_log() {
  python3 /usr/local/bin/b2_helper.py put /var/log/rullur_cell.log "cells/${RUN_ID}/pagedkv-fuzz/onstart.log" 2>/dev/null || true
}
( while true; do sleep 30; flush_log; done ) &
LOG_SYNC_PID=$!
trap 'kill ${LOG_SYNC_PID} 2>/dev/null || true; flush_log' EXIT
flush_log

cd /root
mkdir -p snapshots scripts

# --- Pull rullur source (for the .cu kernel files) ---
SRC_REMOTE=$(rclone lsf "b2:${B2_BUCKET}/snapshots-src/" --max-depth 1 --format tp --separator "|" 2>/dev/null \
    | awk -F'|' '$2 ~ /\.tar\.gz$/ {print $1"|"$2}' | sort -r | head -1 | cut -d'|' -f2)
SRC_REMOTE="${SRC_REMOTE:-rullur-src-${EXPECTED_SRC_SHA:-124bcaa}.tar.gz}"
echo "pull source: $SRC_REMOTE"
if python3 /usr/local/bin/b2_helper.py get "snapshots-src/$SRC_REMOTE" /root/rullur-src.tar.gz 2>/var/log/b2h_src.err; then
  echo "source via b2_helper"
else
  echo "b2_helper source pull failed; rclone fallback:"; tail -3 /var/log/b2h_src.err 2>/dev/null
  rclone copyto "b2:${B2_BUCKET}/snapshots-src/$SRC_REMOTE" /root/rullur-src.tar.gz --checksum --retries 3
fi
mkdir -p /root/rullur-src && tar -xzf /root/rullur-src.tar.gz -C /root/rullur-src
test -d /root/rullur-src/crates/rullur-cuda/src || { echo "FAIL: no CUDA src"; flush_log; exit 1; }

# --- Pull the gpuemu project from B2 (primary); source-tarball fallback ---
GPUEMU_DIR=/root/gpuemu
if rclone copy "b2:${B2_BUCKET}/gpuemu" "$GPUEMU_DIR" --checksum --retries 3 2>/dev/null; then
  echo "gpuemu project via rclone"
elif [ -d /root/rullur-src/gpuemu ]; then
  echo "gpuemu project from source tarball fallback"
  cp -r /root/rullur-src/gpuemu "$GPUEMU_DIR"
else
  echo "FAIL: no gpuemu project found (neither B2 nor source tarball)"; flush_log; exit 1
fi
test -f "$GPUEMU_DIR/gpuemu.toml" || { echo "FAIL: no $GPUEMU_DIR/gpuemu.toml"; flush_log; exit 1; }
# Belt-and-suspenders: overlay from source tarball if present (latest commits win).
[ -d /root/rullur-src/gpuemu ] && cp -r /root/rullur-src/gpuemu/. "$GPUEMU_DIR/" 2>/dev/null || true

# --- Install gpuemu CLI (Rust). The pytorch image has no Rust by default. ---
if ! command -v gpuemu >/dev/null 2>&1; then
  echo "installing gpuemu CLI"
  if command -v cargo >/dev/null 2>&1; then
    cargo install gpuemu --locked --quiet || pip install --quiet gpuemu
  else
    # Install rustup + stable toolchain, then gpuemu.
    curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y --profile minimal --quiet
    source "$HOME/.cargo/env"
    cargo install gpuemu --locked --quiet || pip install --quiet gpuemu
  fi
fi
command -v gpuemu >/dev/null 2>&1 || { echo "FAIL: gpuemu CLI not installed"; flush_log; exit 1; }
gpuemu --version || true

# pytorch:2.4.0-cuda12.4 image already has torch + numpy. Verify.
python3 -c "import numpy, torch; print('numpy', numpy.__version__, 'torch', torch.__version__, 'cuda', torch.cuda.is_available())"

cd "$GPUEMU_DIR"

# --- Phase 1: GPU-less numpy differential (fast; catches algorithm bugs) ---
echo "=== Phase 1: GPU-less numpy differential (diff_fuzz_paged.py) ==="
NUMPY_FAIL=0
python3 diff_fuzz_paged.py --iterations 200 > /tmp/diff_fuzz.log 2>&1 || NUMPY_FAIL=$?
cat /tmp/diff_fuzz.log
echo "diff_fuzz exit=$NUMPY_FAIL"

# --- Phase 2: gpuemu fuzz (real CUDA kernel vs fp64 ref) ---
echo "=== Phase 2: gpuemu fuzz (real CUDA vs fp64 ref) ==="
# gpuemu commands need the daemon; start it (background), wait for readiness.
gpuemu daemon start > /tmp/gpuemu_daemon.log 2>&1 || true
for i in $(seq 1 15); do
  gpuemu status >/dev/null 2>&1 && break
  sleep 1
done
gpuemu status 2>&1 | head -3 || true
GPUEMU_FAIL=0
# script_based mode: gpuemu invokes the op_script (run_*.py) per case; the
# script compiles+runs the real CUDA kernel via nvcc+ctypes+torch.
gpuemu fuzz --iterations 50 --fail-fast > /tmp/gpuemu_fuzz.log 2>&1 || GPUEMU_FAIL=$?
tail -80 /tmp/gpuemu_fuzz.log
echo "gpuemu fuzz exit=$GPUEMU_FAIL"
gpuemu daemon stop >/dev/null 2>&1 || true

# --- Verdict + marker ---
if [ "$NUMPY_FAIL" -eq 0 ] && [ "$GPUEMU_FAIL" -eq 0 ]; then
  echo "SUCCESS pagedkv-fuzz numpy=$NUMPY_FAIL gpuemu=$GPUEMU_FAIL host=$(hostname)" > /tmp/fuzz_result.txt
elif [ "$NUMPY_FAIL" -ne 0 ] && [ "$GPUEMU_FAIL" -eq 0 ]; then
  # numpy kut caught the bug but the real kernel (gpuemu) passed — means the
  # numpy port has a bug the .cu doesn't, OR the .cu path didn't exercise the
  # buggy config. Investigate.
  echo "AMBIG pagedkv-fuzz numpy=$NUMPY_FAIL gpuemu=$GPUEMU_FAIL (kut caught bug, real kernel clean) host=$(hostname)" > /tmp/fuzz_result.txt
elif [ "$NUMPY_FAIL" -eq 0 ] && [ "$GPUEMU_FAIL" -ne 0 ]; then
  echo "FAIL pagedkv-fuzz numpy=$NUMPY_FAIL gpuemu=$GPUEMU_FAIL (real kernel bug not in kut port) host=$(hostname)" > /tmp/fuzz_result.txt
else
  echo "FAIL pagedkv-fuzz numpy=$NUMPY_FAIL gpuemu=$GPUEMU_FAIL (both caught it) host=$(hostname)" > /tmp/fuzz_result.txt
fi
cat /tmp/fuzz_result.txt

# --- Upload artifacts (marker via b2_helper bulletproof; logs via rclone) ---
python3 /usr/local/bin/b2_helper.py put /tmp/fuzz_result.txt "cells/${RUN_ID}/pagedkv-fuzz/fuzz_result.txt" || true
python3 /usr/local/bin/b2_helper.py put /tmp/diff_fuzz.log "cells/${RUN_ID}/pagedkv-fuzz/diff_fuzz.log" || true
python3 /usr/local/bin/b2_helper.py put /tmp/gpuemu_fuzz.log "cells/${RUN_ID}/pagedkv-fuzz/gpuemu_fuzz.log" || true
python3 /usr/local/bin/b2_helper.py put /var/log/rullur_cell.log "cells/${RUN_ID}/pagedkv-fuzz/onstart.log" || true
echo "marker uploaded to cells/${RUN_ID}/pagedkv-fuzz/fuzz_result.txt"