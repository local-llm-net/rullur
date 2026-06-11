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

# --- Generate a minimal rullur config ---
CONFIG="/tmp/rullur_smoke.toml"
cat > "${CONFIG}" <<EOF
[backend]
type = "cuda"

[server]
host = "0.0.0.0"
port = ${PORT}

[model]
path = "${MODEL_PATH}"
EOF
echo "wrote ${CONFIG}:"
cat "${CONFIG}"

# Fall back to generate_model_config.py if the inline toml doesn't satisfy
# rullur's schema (it's been changing); use whichever loads.
if [[ -f /root/scripts/generate_model_config.py ]]; then
    /root/scripts/generate_model_config.py \
        --model-path "${MODEL_PATH}" \
        --backend cuda --port "${PORT}" \
        --output "${CONFIG}" 2>/dev/null || true
fi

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

# --- Send a single chat completion request ---
echo "sending chat completion..."
REQ_BODY='{
    "model": "rullur",
    "messages": [{"role": "user", "content": "Say hello in five words."}],
    "max_tokens": 32,
    "temperature": 0.7
}'

RESP=$(curl -sf --max-time 60 "http://localhost:${PORT}/v1/chat/completions" \
    -H "Content-Type: application/json" \
    -d "${REQ_BODY}" 2>&1) || RESP="ERROR: $RESP"

echo "response: ${RESP:0:500}"
echo "${RESP}" > "${SMOKE_LOG_DIR}/response.json"

# --- Validate ---
python3 - <<PY
import json, sys
try:
    data = json.loads("""${RESP}""")
    choices = data.get('choices', [])
    if not choices:
        raise ValueError(f'no choices in response: {data}')
    content = choices[0].get('message', {}).get('content', '')
    if not content.strip():
        raise ValueError(f'empty content in choice: {choices[0]}')
    result = {'status': 'ok', 'content': content,
              'usage': data.get('usage', {}),
              'model': data.get('model', 'unknown')}
    json.dump(result, open('${RESULT_JSON}', 'w'), indent=2)
    print(f'SMOKE PASS: content={content[:200]!r}')
except Exception as e:
    json.dump({'status': 'fail', 'reason': str(e),
               'raw_response': """${RESP}"""[:4096]},
              open('${RESULT_JSON}', 'w'))
    print(f'SMOKE FAIL: {e}')
    sys.exit(1)
PY

echo "=== smoke complete: ${RESULT_JSON} ==="
cat "${RESULT_JSON}"
