#!/usr/bin/env bash
# gpuemu_qwen_forward_onstart.sh — run the GPU-less Qwen RoPE differential.
#
# Pulls the Qwen2.5-0.5B model + the source tarball (for gpuemu/diff_qwen_forward.py),
# installs numpy + tokenizers, runs the differential, uploads the result. No GPU
# used (pure numpy on CPU) — pick the cheapest instance. See
# docs/findings/QWEN_FORWARD_NUMERICS.md + DECISIONS D033.
set -euo pipefail
echo "=== gpuemu qwen-forward differential $(date -u +%FT%TZ) run_id=${RUN_ID:-?} ==="

echo "${B2_HELPER_B64:-}" | base64 -d > /usr/local/bin/b2_helper.py 2>/dev/null \
  && chmod +x /usr/local/bin/b2_helper.py && echo "b2_helper installed" || echo "no B2_HELPER_B64"

export RCLONE_CONFIG=/tmp/rclone.conf
cat > "$RCLONE_CONFIG" <<EOF
[b2]
type = b2
account = ${B2_APPLICATION_KEY_ID}
key = ${B2_APPLICATION_KEY}
hard_delete = true
EOF

RESULT_PREFIX="cells/${RUN_ID:-manual}/qwen-forward-fuzz"
flush_log() { python3 /usr/local/bin/b2_helper.py put /var/log/qwen_fuzz.log "${RESULT_PREFIX}/onstart.log" 2>/dev/null || true; }
( while true; do sleep 30; flush_log; done ) & LOG_SYNC_PID=$!
trap 'kill ${LOG_SYNC_PID} 2>/dev/null || true; flush_log' EXIT
exec > >(tee -a /var/log/qwen_fuzz.log) 2>&1
flush_log

cd /root && mkdir -p models

# --- source tarball (for gpuemu/diff_qwen_forward.py) ---
SRC_REMOTE=$(rclone lsf "b2:${B2_BUCKET}/snapshots-src/" --max-depth 1 --format tp --separator "|" 2>/dev/null \
    | awk -F'|' '$2 ~ /\.tar\.gz$/ {print $1"|"$2}' | sort -r | head -1 | cut -d'|' -f2)
echo "pull source: ${SRC_REMOTE:-<none>}"
python3 /usr/local/bin/b2_helper.py get "snapshots-src/$SRC_REMOTE" /root/rullur-src.tar.gz \
  || rclone copyto "b2:${B2_BUCKET}/snapshots-src/$SRC_REMOTE" /root/rullur-src.tar.gz --checksum --retries 3
mkdir -p /root/rullur-src && tar -xzf /root/rullur-src.tar.gz -C /root/rullur-src
test -f /root/rullur-src/gpuemu/diff_qwen_forward.py || { echo "FAIL: no diff_qwen_forward.py"; exit 1; }

# --- Qwen model ---
echo "pull model Qwen--Qwen2.5-0.5B.tar.gz"
python3 /usr/local/bin/b2_helper.py get "models/Qwen--Qwen2.5-0.5B.tar.gz" /root/models/q.tar.gz \
  || rclone copyto "b2:${B2_BUCKET}/models/Qwen--Qwen2.5-0.5B.tar.gz" /root/models/q.tar.gz --checksum --retries 3
tar -xzf /root/models/q.tar.gz -C /root/models
MODEL_DIR=/root/models/Qwen/Qwen2.5-0.5B
test -f "$MODEL_DIR/model.safetensors" || { echo "FAIL: no safetensors at $MODEL_DIR"; ls -R /root/models | head; exit 1; }

# --- deps: numpy + tokenizers (pure-CPU) ---
pip install --quiet numpy tokenizers 2>/dev/null || pip3 install --quiet numpy tokenizers

# --- run the differential ---
echo "=== RUNNING diff_qwen_forward.py ==="
python3 /root/rullur-src/gpuemu/diff_qwen_forward.py --model "$MODEL_DIR" --steps 12 \
  | tee /root/qwen_forward_result.txt || echo "HARNESS ERROR rc=$?"

python3 /usr/local/bin/b2_helper.py put /root/qwen_forward_result.txt "${RESULT_PREFIX}/result.txt" || true
echo "SUCCESS qwen-forward-fuzz run_id=${RUN_ID:-manual}" > /root/marker.txt
python3 /usr/local/bin/b2_helper.py put /root/marker.txt "${RESULT_PREFIX}/marker.txt" || true
flush_log
echo "=== done ==="
