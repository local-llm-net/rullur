#!/usr/bin/env bash
# smoke_rullur.sh — Minimal end-to-end rullur GPU validation.
#
# Goal: in <5 min, prove that the rullur CUDA binary can:
#   1. Start
#   2. Load a model (TinyLlama)
#   3. Serve one OpenAI-compatible chat completion request
#   4. Return a non-empty response
#
# Skips the full benchmark grid (no vllm/sglang/max comparisons,
# no corpus, no tracing). Used as a fast smoke gate before
# spending big GPU time on the full vast_test_payload.sh.
#
# Required env:
#   MODEL_PATH     — path to the model dir (e.g. /root/models/TinyLlama/TinyLlama-1.1B-Chat-v1.0)
#   RULLUR_BIN     — path to the rullur binary (default /root/rullur)
#   PORT           — port to serve on (default 8000)
#   SMOKE_LOG_DIR  — where to write the structured result (default /tmp/smoke)

set -euo pipefail

MODEL_PATH="${MODEL_PATH:?MODEL_PATH is required (e.g. /root/models/TinyLlama/TinyLlama-1.1B-Chat-v1.0)}"
RULLUR_BIN="${RULLUR_BIN:-/root/rullur}"
PORT="${PORT:-8000}"
SMOKE_LOG_DIR="${SMOKE_LOG_DIR:-/tmp/smoke}"
mkdir -p "${SMOKE_LOG_DIR}"

SERVER_LOG="${SMOKE_LOG_DIR}/rullur_server.log"
RESULT_JSON="${SMOKE_LOG_DIR}/result.json"

echo "=== rullur smoke test $(date -u +%FT%TZ) ==="
echo "MODEL_PATH=${MODEL_PATH}"
echo "RULLUR_BIN=${RULLUR_BIN}"
echo "PORT=${PORT}"

# --- Generate a proper rullur ModelConfig TOML ---
# Schema (from crates/rullur-api/src/model_loader.rs::ModelConfig):
#   [model]      name, architecture, size, params (optional)
#   [weights]    path (to safetensors), format, quantization (optional)
#   [tokenizer]  path
#   [runtime]    backend, max_batch_size, max_seq_len, use_kv_cache
#   [server]     host, port, enable_cors, log_level
#   [generation] default_max_tokens, default_temperature, default_top_p,
#                default_top_k, stop_token_ids
WEIGHTS=$(ls "${MODEL_PATH}"/*.safetensors 2>/dev/null | sort | head -1)
WEIGHTS_FORMAT="safetensors"
if [[ -z "${WEIGHTS}" ]]; then
    WEIGHTS=$(ls "${MODEL_PATH}"/*.bin 2>/dev/null | sort | head -1)
    WEIGHTS_FORMAT="pytorch"
fi
TOKENIZER="${MODEL_PATH}/tokenizer.json"
[[ -f "${TOKENIZER}" ]] || TOKENIZER="${MODEL_PATH}"

CONFIG="/tmp/rullur_smoke.toml"
# Pull the per-model architecture params straight from HF's config.json
# (read by Python rather than jq/grep to handle the inevitable trailing
# commas and per-architecture key differences). For the smoke gate any
# correct-looking values are enough — rullur will fail loudly if a number
# disagrees with the weights file.
PARAMS_JSON=$(python3 <<PY
import json, sys
cfg = json.load(open("${MODEL_PATH}/config.json"))
print(json.dumps({
    "num_layers": cfg.get("num_hidden_layers", 22),
    "hidden_size": cfg.get("hidden_size", 2048),
    "intermediate_size": cfg.get("intermediate_size", 5632),
    "num_heads": cfg.get("num_attention_heads", 32),
    "num_kv_heads": cfg.get("num_key_value_heads", cfg.get("num_attention_heads", 32)),
    "vocab_size": cfg.get("vocab_size", 32000),
    "max_seq_len": cfg.get("max_position_embeddings", 2048),
    "rope_theta": cfg.get("rope_theta", 10000.0),
    "rms_norm_eps": cfg.get("rms_norm_eps", 1e-5),
}))
PY
)
echo "extracted params: ${PARAMS_JSON}"
NUM_LAYERS=$(echo "${PARAMS_JSON}" | python3 -c 'import json,sys;print(json.load(sys.stdin)["num_layers"])')
HIDDEN_SIZE=$(echo "${PARAMS_JSON}" | python3 -c 'import json,sys;print(json.load(sys.stdin)["hidden_size"])')
INTERMEDIATE=$(echo "${PARAMS_JSON}" | python3 -c 'import json,sys;print(json.load(sys.stdin)["intermediate_size"])')
NUM_HEADS=$(echo "${PARAMS_JSON}" | python3 -c 'import json,sys;print(json.load(sys.stdin)["num_heads"])')
NUM_KV_HEADS=$(echo "${PARAMS_JSON}" | python3 -c 'import json,sys;print(json.load(sys.stdin)["num_kv_heads"])')
VOCAB_SIZE=$(echo "${PARAMS_JSON}" | python3 -c 'import json,sys;print(json.load(sys.stdin)["vocab_size"])')
MAX_SEQ=$(echo "${PARAMS_JSON}" | python3 -c 'import json,sys;print(json.load(sys.stdin)["max_seq_len"])')
ROPE_THETA=$(echo "${PARAMS_JSON}" | python3 -c 'import json,sys;print(json.load(sys.stdin)["rope_theta"])')
RMS_NORM_EPS=$(echo "${PARAMS_JSON}" | python3 -c 'import json,sys;print(json.load(sys.stdin)["rms_norm_eps"])')

cat > "${CONFIG}" <<EOF
# Auto-generated smoke config for rullur

[model]
name = "$(basename "${MODEL_PATH}")"
architecture = "llama"
size = "custom"

[model.params]
num_layers = ${NUM_LAYERS}
hidden_size = ${HIDDEN_SIZE}
intermediate_size = ${INTERMEDIATE}
num_heads = ${NUM_HEADS}
num_kv_heads = ${NUM_KV_HEADS}
vocab_size = ${VOCAB_SIZE}
max_seq_len = ${MAX_SEQ}
rope_theta = ${ROPE_THETA}
rms_norm_eps = ${RMS_NORM_EPS}

[weights]
path = "${WEIGHTS}"
format = "${WEIGHTS_FORMAT}"

[tokenizer]
path = "${TOKENIZER}"

[runtime]
backend = "cuda"
# Rullur's v1 GPU KV cache supports batch=1 only; the loader will
# warn "clamping configured=N effective=1" and then buffers allocated
# downstream get sized to 1, so anything else mismatches at inference
# (`Host copy size mismatch for BufferId(...)`). Keep it 1 here.
max_batch_size = 1
max_seq_len = 2048
use_kv_cache = true

[server]
host = "0.0.0.0"
port = ${PORT}
enable_cors = false
log_level = "info"

[generation]
default_max_tokens = 64
default_temperature = 0.7
default_top_p = 0.9
default_top_k = 50
stop_token_ids = [2]
EOF
echo "wrote ${CONFIG}:"
cat "${CONFIG}"

# --- Retry-restart wrapper ---
# rullur's first decode after a cold CUDA context occasionally dies with
# "Decode run failed: CUDA stream synchronization failed", which poisons
# the CUDA context for the lifetime of the process. The only recovery is
# kill server → restart → retry. See docs/findings/SM86_FIRST_DECODE_FLAKY.md.
# 3 attempts × ~90 s each fits comfortably under per_instance_wall_clock_min.
MAX_ATTEMPTS="${MAX_ATTEMPTS:-3}"
SERVER_PID=""

cleanup() {
    if [[ -n "${SERVER_PID:-}" ]]; then
        kill "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

# run_one_attempt — start server, wait for /health, send one /v1/completions,
# validate. Returns 0 on success (response.json + result.json written),
# nonzero on any failure. Caller is responsible for cleanup_server_only.
run_one_attempt() {
    local attempt="$1"
    local attempt_response="${SMOKE_LOG_DIR}/attempt_${attempt}_response.json"
    local attempt_server_log="${SMOKE_LOG_DIR}/attempt_${attempt}_server.log"

    echo "=== attempt ${attempt}/${MAX_ATTEMPTS}: starting rullur server ==="
    RULLUR_NVTX=1 RULLUR_LOG=debug RULLUR_LOG_FORMAT=json \
        "${RULLUR_BIN}" serve --config "${CONFIG}" \
        > "${attempt_server_log}" 2>&1 &
    SERVER_PID=$!
    echo "server pid=${SERVER_PID}"

    # Wait for /health (max 90 s)
    local up=""
    for i in {1..90}; do
        if curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; then
            echo "server up after ${i}s"
            up="yes"
            break
        fi
        sleep 1
    done
    if [[ -z "${up}" ]]; then
        echo "attempt ${attempt}: server did not become healthy"
        echo "--- server log tail ---"
        tail -100 "${attempt_server_log}" || true
        return 1
    fi

    # /v1/completions: tiny prompt avoids the chat-template buffer-blowup.
    local req_body='{
        "model": "rullur",
        "prompt": "Hello",
        "max_tokens": 8,
        "temperature": 0.0
    }'
    local resp
    resp=$(curl -sf --max-time 60 "http://localhost:${PORT}/v1/completions" \
        -H "Content-Type: application/json" \
        -d "${req_body}" 2>&1) || resp="ERROR: ${resp}"
    echo "attempt ${attempt} response: ${resp:0:500}"

    # printf '%s' to preserve JSON escape sequences (echo can mangle them).
    printf '%s' "${resp}" > "${attempt_response}"
    cp "${attempt_response}" "${SMOKE_LOG_DIR}/response.json"

    export RESPONSE_PATH="${SMOKE_LOG_DIR}/response.json"
    export RESULT_PATH="${RESULT_JSON}"
    if python3 - <<'PY'
import json, os, sys
resp_path = os.environ['RESPONSE_PATH']
result_path = os.environ['RESULT_PATH']
raw = open(resp_path).read()
try:
    data = json.loads(raw)
    choices = data.get('choices', [])
    if not choices:
        raise ValueError(f'no choices in response: {data}')
    c0 = choices[0]
    content = c0.get('text') or c0.get('message', {}).get('content', '')
    if not content.strip():
        raise ValueError(f'empty content in choice: {c0}')
    result = {'status': 'ok', 'content': content,
              'usage': data.get('usage', {}),
              'model': data.get('model', 'unknown')}
    json.dump(result, open(result_path, 'w'), indent=2)
    print(f'SMOKE PASS: content={content[:200]!r}')
except Exception as e:
    json.dump({'status': 'fail', 'reason': str(e), 'raw_response': raw[:4096]},
              open(result_path, 'w'))
    print(f'SMOKE FAIL: {e}')
    sys.exit(1)
PY
    then
        return 0
    fi
    return 1
}

# Kill the current rullur server (if any) before retrying. We do NOT touch
# the EXIT trap — it stays armed to mop up if the loop itself aborts.
cleanup_server_only() {
    if [[ -n "${SERVER_PID:-}" ]]; then
        kill -TERM "${SERVER_PID}" 2>/dev/null || true
        # Give it 5 s to exit cleanly, then SIGKILL.
        for _ in {1..5}; do
            kill -0 "${SERVER_PID}" 2>/dev/null || break
            sleep 1
        done
        kill -KILL "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
        SERVER_PID=""
    fi
}

OVERALL_RC=1
for attempt in $(seq 1 "${MAX_ATTEMPTS}"); do
    if run_one_attempt "${attempt}"; then
        echo "=== attempt ${attempt} GREEN ==="
        OVERALL_RC=0
        break
    fi
    echo "=== attempt ${attempt} RED — restarting server ==="
    cleanup_server_only
    sleep 3
done

if [[ "${OVERALL_RC}" -ne 0 ]]; then
    # All retries failed. Patch the result JSON with the attempt count so
    # the orchestrator can distinguish "single transient flake" from
    # "consistently broken on this host".
    export RESULT_PATH="${RESULT_JSON}" ATTEMPTS_TRIED="${MAX_ATTEMPTS}"
    python3 - <<'PY'
import json, os
result_path = os.environ['RESULT_PATH']
attempts = int(os.environ['ATTEMPTS_TRIED'])
try:
    prev = json.load(open(result_path))
except Exception:
    prev = {'status': 'fail', 'reason': 'no_result_json'}
prev['attempts'] = attempts
prev.setdefault('reason', 'exhausted retries')
json.dump(prev, open(result_path, 'w'), indent=2)
PY
fi

echo "=== smoke complete: ${RESULT_JSON} ==="
cat "${RESULT_JSON}"
exit "${OVERALL_RC}"
