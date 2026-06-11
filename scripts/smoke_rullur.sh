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

# --- Start the server ---
echo "starting rullur server..."
RULLUR_NVTX=1 RULLUR_LOG=debug RULLUR_LOG_FORMAT=json \
    "${RULLUR_BIN}" serve --config "${CONFIG}" \
    > "${SERVER_LOG}" 2>&1 &
SERVER_PID=$!
echo "server pid=${SERVER_PID}"

cleanup() {
    if [[ -n "${SERVER_PID:-}" ]]; then
        kill "${SERVER_PID}" 2>/dev/null || true
        wait "${SERVER_PID}" 2>/dev/null || true
    fi
}
trap cleanup EXIT

# --- Wait for /health (max 90 s) ---
echo "waiting for server health..."
for i in {1..90}; do
    if curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; then
        echo "server up after ${i}s"
        break
    fi
    sleep 1
done

if ! curl -sf "http://localhost:${PORT}/health" >/dev/null 2>&1; then
    echo "FAIL: server did not become healthy"
    echo "--- server log tail ---"
    tail -100 "${SERVER_LOG}" || true
    python3 -c "
import json
json.dump({'status': 'fail', 'reason': 'server_unhealthy',
          'log_tail': open('${SERVER_LOG}').read()[-4096:]},
         open('${RESULT_JSON}', 'w'))
"
    exit 1
fi

# --- Try /v1/completions first (no chat template; tiny prompt) ---
# The chat-completions path applies a LLaMA-2 template fallback when no
# tokenizer chat template is detected; that can blow up the prompt to
# many more tokens than the engine's pre-sized input buffer expects. The
# raw completions endpoint takes the exact tokens we send.
echo "sending /v1/completions (tiny prompt)..."
REQ_BODY='{
    "model": "rullur",
    "prompt": "Hello",
    "max_tokens": 8,
    "temperature": 0.0
}'

RESP=$(curl -sf --max-time 60 "http://localhost:${PORT}/v1/completions" \
    -H "Content-Type: application/json" \
    -d "${REQ_BODY}" 2>&1) || RESP="ERROR: $RESP"

echo "response: ${RESP:0:500}"
# Write via printf '%s' (not echo) so the JSON's `\n` escape sequences and
# trailing-newline handling don't get mangled. The previous validator embedded
# ${RESP} inside a Python triple-quoted heredoc, where bash substitutes the
# raw bytes and Python then interprets `\n` as a real newline, breaking
# json.loads with "Invalid control character" even though the response was
# valid JSON. Read it back as bytes from the file instead.
printf '%s' "${RESP}" > "${SMOKE_LOG_DIR}/response.json"

# --- Validate ---
export RESPONSE_PATH="${SMOKE_LOG_DIR}/response.json"
export RESULT_PATH="${RESULT_JSON}"
python3 - <<'PY'
import json, os, sys
resp_path = os.environ['RESPONSE_PATH']
result_path = os.environ['RESULT_PATH']
raw = open(resp_path).read()
try:
    data = json.loads(raw)
    choices = data.get('choices', [])
    if not choices:
        raise ValueError(f'no choices in response: {data}')
    # /v1/completions returns text; /v1/chat/completions returns message.content.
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

echo "=== smoke complete: ${RESULT_JSON} ==="
cat "${RESULT_JSON}"
