#!/usr/bin/env bash
# vast_test_payload.sh — Instance-side orchestrator for one grid run.
#
# Designed to be copied onto a freshly-booted Vast.ai instance and executed.
# Assumes snapshots, models, and corpus are synced from Hetzner first.
#
# Usage on instance:
#   export RUN_ID="20250430-rtx4090"
#   export GPU_TIER="4090"   # 4090 | a100 | h100
#   export MODELS="TinyLlama/TinyLlama-1.1B-Chat-v1.0 microsoft/Phi-3-mini-4k-instruct"
#   ./vast_test_payload.sh

set -euo pipefail

RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)-${GPU_TIER:-unknown}}"
GPU_TIER="${GPU_TIER:-4090}"
RESULTS_DIR="/tmp/results/${RUN_ID}"
TRACES_DIR="/tmp/traces/${RUN_ID}"
LOG_DIR="/tmp/logs/${RUN_ID}"
SNAPSHOT_DIR="./snapshots"
MODELS_DIR="./models"
CORPUS_DIR="./benchmark-corpus"

echo "=== Rullur Benchmark Payload ==="
echo "Run ID:   ${RUN_ID}"
echo "GPU Tier: ${GPU_TIER}"
echo "Models:   ${MODELS}"
echo ""

mkdir -p "${RESULTS_DIR}" "${TRACES_DIR}" "${LOG_DIR}"

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
wait_for_server() {
    local port="$1"
    local timeout="${2:-60}"
    for ((i=0; i<timeout; i++)); do
        if curl -s "http://localhost:${port}/health" > /dev/null 2>&1; then
            return 0
        fi
        sleep 1
    done
    return 1
}

kill_server() {
    local port="$1"
    local pid
    pid=$(lsof -ti :"${port}" 2>/dev/null || true)
    if [[ -n "${pid}" ]]; then
        kill "${pid}" 2>/dev/null || true
        sleep 2
    fi
}

# ---------------------------------------------------------------------------
# Bootstrap (if not already done by external script)
# ---------------------------------------------------------------------------
bootstrap() {
    echo "--- Bootstrap ---"
    if ! command -v uv &> /dev/null; then
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.cargo/bin:$PATH"
    fi
    # Extract snapshots if present
    if [[ -d "${SNAPSHOT_DIR}" ]]; then
        for tar in "${SNAPSHOT_DIR}"/*.tar.gz; do
            [[ -e "$tar" ]] || continue
            echo "Extracting $(basename "$tar")"
            tar xzf "$tar" -C ./ || true
        done
    fi
}

# ---------------------------------------------------------------------------
# Run model × engine grid
# ---------------------------------------------------------------------------
run_grid() {
    for model in ${MODELS}; do
        local safe_model="${model//\//--}"
        echo ""
        echo "========== Model: ${model} =========="

        # -------- Rullur --------
        echo "--- Rullur ---"
        kill_server 8000
        local rullur_config="/tmp/rullur_${safe_model}.toml"
        python ./scripts/generate_model_config.py \
            --model-path "${MODELS_DIR}/${model}" \
            --backend cuda --port 8000 \
            --output "${rullur_config}"
        RULLUR_NVTX=1 RULLUR_LOG=debug \
            ./rullur serve --config "${rullur_config}" \
            > "${LOG_DIR}/${safe_model}_rullur.log" 2>&1 &
        if wait_for_server 8000; then
            python ./scripts/bench_runner.py \
                --engine rullur --model "${model}" --base-url http://localhost:8000 \
                --suite synthetic,sharegpt \
                --corpus "${CORPUS_DIR}" \
                --output "${RESULTS_DIR}/${safe_model}_rullur.json" \
                --trace "${TRACES_DIR}/${safe_model}_rullur_requests.jsonl"

            python ./scripts/eval_runner.py \
                --engine rullur --model "${model}" --base-url http://localhost:8000 \
                --suite correctness \
                --corpus "${CORPUS_DIR}" \
                --output "${RESULTS_DIR}/${safe_model}_rullur_correct.json"

            kill_server 8000
        else
            echo "Rullur server failed to start for ${model}"
            echo '{"error": "server_failed"}' > "${RESULTS_DIR}/${safe_model}_rullur.json"
        fi

        # -------- vLLM --------
        echo "--- vLLM ---"
        kill_server 8001
        if [[ -d "./venvs/vllm" ]]; then
            uv run --python ./venvs/vllm/bin/python -m vllm.entrypoints.openai.api_server \
                --model "${MODELS_DIR}/${model}" --port 8001 \
                > "${LOG_DIR}/${safe_model}_vllm.log" 2>&1 &
            if wait_for_server 8001; then
                python ./scripts/bench_runner.py \
                    --engine vllm --model "${model}" --base-url http://localhost:8001 \
                    --suite synthetic,sharegpt \
                    --corpus "${CORPUS_DIR}" \
                    --output "${RESULTS_DIR}/${safe_model}_vllm.json" \
                    --trace "${TRACES_DIR}/${safe_model}_vllm_requests.jsonl"
                kill_server 8001
            else
                echo "vLLM server failed for ${model}"
            fi
        else
            echo "vLLM venv not found; skipping"
        fi

        # -------- SGLang --------
        echo "--- SGLang ---"
        kill_server 8002
        if [[ -d "./venvs/sglang" ]]; then
            uv run --python ./venvs/sglang/bin/python -m sglang.launch_server \
                --model "${MODELS_DIR}/${model}" --port 8002 \
                > "${LOG_DIR}/${safe_model}_sglang.log" 2>&1 &
            if wait_for_server 8002; then
                python ./scripts/bench_runner.py \
                    --engine sglang --model "${model}" --base-url http://localhost:8002 \
                    --suite synthetic,sharegpt \
                    --corpus "${CORPUS_DIR}" \
                    --output "${RESULTS_DIR}/${safe_model}_sglang.json" \
                    --trace "${TRACES_DIR}/${safe_model}_sglang_requests.jsonl"
                kill_server 8002
            else
                echo "SGLang server failed for ${model}"
            fi
        else
            echo "SGLang venv not found; skipping"
        fi

        # -------- MAX --------
        echo "--- MAX ---"
        kill_server 8003
        if [[ -d "./venvs/max" ]]; then
            uv run --python ./venvs/max/bin/python -m modularmagic.serve \
                --model "${MODELS_DIR}/${model}" --port 8003 \
                > "${LOG_DIR}/${safe_model}_max.log" 2>&1 &
            if wait_for_server 8003; then
                python ./scripts/bench_runner.py \
                    --engine max --model "${model}" --base-url http://localhost:8003 \
                    --suite synthetic,sharegpt \
                    --corpus "${CORPUS_DIR}" \
                    --output "${RESULTS_DIR}/${safe_model}_max.json" \
                    --trace "${TRACES_DIR}/${safe_model}_max_requests.jsonl"
                kill_server 8003
            else
                echo "MAX server failed for ${model}"
            fi
        else
            echo "MAX venv not found; skipping"
        fi
    done
}

# ---------------------------------------------------------------------------
# Upload results
# ---------------------------------------------------------------------------
upload() {
    echo "--- Upload results ---"
    if command -v rclone &> /dev/null; then
        local rclone_conf="/tmp/rclone_hetzner_payload.conf"
        cat > "${rclone_conf}" <<EOF
[hetzner]
type = s3
provider = Other
env_auth = false
access_key_id = ${HETZNER_ACCESS_KEY}
secret_access_key = ${HETZNER_SECRET_KEY}
endpoint = ${HETZNER_ENDPOINT}
EOF
        export RCLONE_CONFIG="${rclone_conf}"
        rclone copy "${RESULTS_DIR}" "hetzner:${HETZNER_BUCKET}/results/${RUN_ID}" --checksum --progress -P
        rclone copy "${TRACES_DIR}" "hetzner:${HETZNER_BUCKET}/traces/${RUN_ID}" --checksum --progress -P
        rclone copy "${LOG_DIR}" "hetzner:${HETZNER_BUCKET}/logs/${RUN_ID}" --checksum --progress -P
    else
        echo "rclone not available; results remain in /tmp"
    fi
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
main() {
    bootstrap
    run_grid
    upload
    echo "=== Payload complete: ${RUN_ID} ==="
}

main "$@"
