#!/usr/bin/env bash
# vast_test_payload.sh — Instance-side orchestrator for one grid run.
#
# Designed to be copied onto a freshly-booted Vast.ai instance and executed.
# Assumes snapshots, models, and corpus are synced from Backblaze B2 first.
#
# Usage on instance:
#   export RUN_ID="20250430-rtx4090"
#   export GPU_TIER="4090"   # 4090 | a100 | h100
#   export MODELS="TinyLlama/TinyLlama-1.1B-Chat-v1.0 microsoft/Phi-3-mini-4k-instruct"
#   ./vast_test_payload.sh
#
# Cleanup:
#   This script kills all servers, uploads results, and optionally destroys the
#   Vast.ai instance on exit (set DESTROY_ON_EXIT=1). It also writes a version
#   manifest so results can be correlated with exact software versions.

set -euo pipefail

RUN_ID="${RUN_ID:-$(date +%Y%m%d-%H%M%S)-${GPU_TIER:-unknown}}"
GPU_TIER="${GPU_TIER:-4090}"
DESTROY_ON_EXIT="${DESTROY_ON_EXIT:-0}"
INSTANCE_ID="${INSTANCE_ID:-}"
RESULTS_DIR="/tmp/results/${RUN_ID}"
TRACES_DIR="/tmp/traces/${RUN_ID}"
LOG_DIR="/tmp/logs/${RUN_ID}"
VERSION_FILE="${RESULTS_DIR}/versions.json"
EVENTS_FILE="${LOG_DIR}/events.jsonl"
GPU_TIMELINE_FILE="${LOG_DIR}/gpu_timeline.jsonl"
export VERSION_FILE EVENTS_FILE GPU_TIMELINE_FILE
SNAPSHOT_DIR="./snapshots"
MODELS_DIR="./models"
CORPUS_DIR="./benchmark-corpus"

# Tell the rullur server to emit JSON tracing so per-request events are
# post-run-parseable from `*_rullur.log` without regex.
export RULLUR_LOG_FORMAT="json"

# Resolve the bench/eval-runner Python. Both runners `import aiohttp`, which
# isn't in the container's default `python` (conda pytorch image). The
# snapshot builder ships ./venvs/bench with aiohttp + datasets + transformers
# preinstalled — use it. Fall back to system python only so the script is
# still runnable in a manual debug session without the snapshot venv.
if [[ -x "./venvs/bench/bin/python" ]]; then
    BENCH_PY="./venvs/bench/bin/python"
elif command -v python3 >/dev/null; then
    BENCH_PY="python3"
else
    BENCH_PY="python"
fi
echo "Using BENCH_PY=${BENCH_PY}"
export BENCH_PY

mkdir -p "${RESULTS_DIR}" "${TRACES_DIR}" "${LOG_DIR}"

# ---------------------------------------------------------------------------
# Structured event log (JSONL): one event per phase boundary so post-run
# analysis can compute wall-clock breakdowns without re-parsing free-form
# echos. Fields: ts (epoch ms), phase, status (begin|ok|fail|skip),
# duration_ms (only on terminal events), exit_code, plus arbitrary kwargs.
# ---------------------------------------------------------------------------
emit_event() {
    local phase="$1"
    local status="$2"
    shift 2
    local ts_ms
    ts_ms=$(python3 -c 'import time; print(int(time.time()*1000))' 2>/dev/null || date +%s000)
    local kv=""
    while (( "$#" )); do
        local k="${1%%=*}"
        local v="${1#*=}"
        # JSON-escape v minimally — caller is trusted with content shape.
        v="${v//\\/\\\\}"
        v="${v//\"/\\\"}"
        kv="${kv}, \"${k}\": \"${v}\""
        shift
    done
    printf '{"ts_ms": %s, "run_id": "%s", "phase": "%s", "status": "%s"%s}\n' \
        "${ts_ms}" "${RUN_ID}" "${phase}" "${status}" "${kv}" >> "${EVENTS_FILE}"
}

# Wraps a step with begin/end events that include duration and exit code.
# Usage: run_step <phase_name> <command...>
run_step() {
    local phase="$1"; shift
    local start_ms
    start_ms=$(python3 -c 'import time; print(int(time.time()*1000))' 2>/dev/null || date +%s000)
    emit_event "${phase}" "begin"
    set +e
    "$@"
    local rc=$?
    set -e
    local end_ms
    end_ms=$(python3 -c 'import time; print(int(time.time()*1000))' 2>/dev/null || date +%s000)
    local dur=$(( end_ms - start_ms ))
    if [[ "${rc}" -eq 0 ]]; then
        emit_event "${phase}" "ok" "duration_ms=${dur}" "exit_code=0"
    else
        emit_event "${phase}" "fail" "duration_ms=${dur}" "exit_code=${rc}"
    fi
    return ${rc}
}

emit_event "payload" "begin" "gpu_tier=${GPU_TIER}" "instance_id=${INSTANCE_ID}" "models=${MODELS}"

echo "=== Rullur Benchmark Payload ==="
echo "Run ID:   ${RUN_ID}"
echo "GPU Tier: ${GPU_TIER}"
echo "Models:   ${MODELS}"
echo "Events:   ${EVENTS_FILE}"
echo ""

# ---------------------------------------------------------------------------
# Cleanup on exit
# ---------------------------------------------------------------------------
cleanup() {
    local rc=$?
    echo ""
    echo "=== Cleanup (exit code: ${rc}) ==="
    emit_event "payload" "cleanup" "exit_code=${rc}"

    # Stop the background GPU sampler so we get a clean tail-flush.
    stop_gpu_sampler || true

    # Kill any remaining inference servers
    for port in 8000 8001 8002 8003; do
        kill_server "${port}" || true
    done

    # Upload whatever we have so far
    upload || true

    # Write version manifest
    capture_versions || true

    # Clean up local instance storage to avoid leaving model weights / traces behind
    echo "Removing instance-side data..."
    rm -rf "./models" "./snapshots" "./venvs" "./benchmark-corpus" ./rullur ./rullur-* 2>/dev/null || true

    # Optionally destroy the Vast.ai instance
    if [[ "${DESTROY_ON_EXIT}" == "1" && -n "${INSTANCE_ID}" ]]; then
        echo "Destroying Vast.ai instance ${INSTANCE_ID}..."
        python ./scripts/vast_cleanup.py destroy --instance-id "${INSTANCE_ID}" --force || true
    fi

    emit_event "payload" "end" "exit_code=${rc}"
    echo "=== Cleanup complete ==="
}

# ---------------------------------------------------------------------------
# GPU sampler — background nvidia-smi polling at 1s resolution. Writes one
# JSONL record per sample to ${GPU_TIMELINE_FILE} so post-run analysis can
# correlate latency spikes with memory pressure, thermal throttling, or
# power-cap clipping.
# ---------------------------------------------------------------------------
GPU_SAMPLER_PID=""
start_gpu_sampler() {
    if ! command -v nvidia-smi &> /dev/null; then
        emit_event "gpu_sampler" "skip" "reason=no_nvidia_smi"
        return 0
    fi
    if [[ -x "./scripts/gpu_sampler.py" ]] || [[ -f "./scripts/gpu_sampler.py" ]]; then
        python3 ./scripts/gpu_sampler.py \
            --output "${GPU_TIMELINE_FILE}" \
            --interval-s 1.0 \
            --run-id "${RUN_ID}" \
            >> "${LOG_DIR}/gpu_sampler.log" 2>&1 &
        GPU_SAMPLER_PID=$!
        emit_event "gpu_sampler" "begin" "pid=${GPU_SAMPLER_PID}"
    else
        emit_event "gpu_sampler" "skip" "reason=script_missing"
    fi
}
stop_gpu_sampler() {
    if [[ -n "${GPU_SAMPLER_PID}" ]]; then
        kill "${GPU_SAMPLER_PID}" 2>/dev/null || true
        wait "${GPU_SAMPLER_PID}" 2>/dev/null || true
        emit_event "gpu_sampler" "ok" "pid=${GPU_SAMPLER_PID}"
        GPU_SAMPLER_PID=""
    fi
}

trap cleanup EXIT INT TERM

# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
wait_for_server() {
    local port="$1"
    # Default 300s. rullur is normally ready in 5-15s; vllm cold-loads with
    # cudagraph capture for 60-180s on a 1B-class model and longer on phi/llama.
    local timeout="${2:-300}"
    # Optional 3rd arg: pid of the server process. If it exits during the
    # poll loop, return early instead of waiting the full timeout — saves
    # ~5 min on rullur model-load crashes (e.g. unsupported architecture).
    local server_pid="${3:-}"
    for ((i=0; i<timeout; i++)); do
        # --max-time is critical: without it, a server that binds the port but
        # hangs mid-load (accepts the TCP connection, never responds) blocks
        # curl forever, this loop never advances, vast_test_payload.sh never
        # returns, no marker is written, and the per-engine server log is lost
        # with the instance at the poll timeout (reproduced by the phi3
        # 20260618-1348-inputids-verify cell: 25-min timeout, empty results).
        if curl -s --max-time 3 "http://localhost:${port}/health" > /dev/null 2>&1; then
            return 0
        fi
        if [[ -n "${server_pid}" ]] && ! kill -0 "${server_pid}" 2>/dev/null; then
            echo "server pid ${server_pid} exited before /health came up"
            return 2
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
# Version capture
# ---------------------------------------------------------------------------
capture_versions() {
    echo "--- Capturing software versions ---"
    local rullur_sha="unknown"
    if command -v ./rullur &> /dev/null; then
        rullur_sha=$(./rullur --version 2>/dev/null | grep -oE '[a-f0-9]{7,}' | head -1 || echo "unknown")
    fi

    local vllm_version="not_installed"
    if [[ -d "./venvs/vllm" ]]; then
        vllm_version=$(uv run --python ./venvs/vllm/bin/python -c "import vllm; print(vllm.__version__)" 2>/dev/null || echo "unknown")
    fi

    local sglang_version="not_installed"
    if [[ -d "./venvs/sglang" ]]; then
        sglang_version=$(uv run --python ./venvs/sglang/bin/python -c "import sglang; print(sglang.__version__)" 2>/dev/null || echo "unknown")
    fi

    local max_version="not_installed"
    if [[ -d "./venvs/max" ]]; then
        max_version=$(uv run --python ./venvs/max/bin/python -c "import modularmagic; print(modularmagic.__version__)" 2>/dev/null || echo "unknown")
    fi

    local nvcc_version="unknown"
    if command -v nvcc &> /dev/null; then
        nvcc_version=$(nvcc --version | grep "release" | sed 's/.*release //' | sed 's/,.*//' || echo "unknown")
    fi

    local driver_version="unknown"
    if command -v nvidia-smi &> /dev/null; then
        driver_version=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader | head -1 | tr -d ' ' || echo "unknown")
    fi

    local python_version
    python_version=$(python3 --version 2>/dev/null || echo "unknown")

    cat > "${VERSION_FILE}" <<EOF
{
  "run_id": "${RUN_ID}",
  "gpu_tier": "${GPU_TIER}",
  "instance_id": "${INSTANCE_ID}",
  "timestamp": "$(date -u +%Y-%m-%dT%H:%M:%SZ)",
  "rullur_sha": "${rullur_sha}",
  "vllm_version": "${vllm_version}",
  "sglang_version": "${sglang_version}",
  "max_version": "${max_version}",
  "nvcc_version": "${nvcc_version}",
  "driver_version": "${driver_version}",
  "python_version": "${python_version}",
  "cuda_visible_devices": "${CUDA_VISIBLE_DEVICES:-not_set}"
}
EOF
    echo "Versions written to ${VERSION_FILE}"
}

# ---------------------------------------------------------------------------
# Resume support — skip completed cells
# ---------------------------------------------------------------------------
SKIP_ENGINES="${SKIP_ENGINES:-}"

should_skip() {
    local model="$1"
    local engine="$2"
    if [[ -z "${SKIP_ENGINES}" ]]; then
        return 1
    fi
    local key="${model}:${engine}"
    # SKIP_ENGINES is a space-separated list of "model:engine" pairs
    for skip in ${SKIP_ENGINES}; do
        if [[ "${skip}" == "${key}" ]]; then
            echo "[skip] ${key} already completed"
            return 0
        fi
    done
    return 1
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
        if ! should_skip "${model}" "rullur"; then
            emit_event "engine" "begin" "engine=rullur" "model=${model}"
            kill_server 8000
            local rullur_config="/tmp/rullur_${safe_model}.toml"
            # Batched-decode experiment override (D011 step 3): when
            # RULLUR_GPU_MAX_BATCH>1, raise both max_batch_size and
            # gpu_max_batch so the scheduler clamp (min(max_batch_size,
            # gpu_max_batch)) and the KV-cache slot budget both admit batch>1.
            # Default (unset/0) -> generate_model_config omits gpu_max_batch
            # and keeps max_batch_size=1 (the verified single-request path).
            local gmab="${RULLUR_GPU_MAX_BATCH:-0}"
            local gen_args=(--model-path "${MODELS_DIR}/${model}" \
                --backend cuda --port 8000 --output "${rullur_config}")
            if [[ "${gmab}" -gt 1 ]]; then
                gen_args+=(--max-batch-size "${gmab}" --gpu-max-batch "${gmab}")
            fi
            python ./scripts/generate_model_config.py "${gen_args[@]}"
            RULLUR_NVTX=1 RULLUR_LOG=debug RULLUR_LOG_FORMAT=json \
                ./rullur serve --config "${rullur_config}" \
                > "${LOG_DIR}/${safe_model}_rullur.log" 2>&1 &
            local rullur_pid=$!
            # Mirror the per-engine rullur log into the B2-streamed cell log
            # (LOG_SYNC pushes /var/log/rullur_cell.log to B2 every 30s). Without
            # this, the server log lives only in ${safe_model}_rullur.log, which
            # is uploaded at cleanup — lost entirely if the cell times out before
            # then (the 20260618-1348 phi3 cell produced no marker and no server
            # log). --pid auto-stops the tail when rullur exits.
            tail -f --pid="${rullur_pid}" "${LOG_DIR}/${safe_model}_rullur.log" \
                >> /var/log/rullur_cell.log 2>/dev/null &
            emit_event "engine" "server_starting" "engine=rullur" "model=${model}" "pid=${rullur_pid}"

            if wait_for_server 8000 60 "${rullur_pid}"; then
                emit_event "engine" "ready" "engine=rullur" "model=${model}"

                # Probe the readiness endpoint to capture pre-bench fallback
                # count + GPU memory headroom alongside the bench output so
                # post-run analysis can verify the v1 production gate.
                local ready_snapshot
                ready_snapshot=$(curl -s --max-time 5 http://localhost:8000/health/ready || echo '{}')
                printf '%s\n' "${ready_snapshot}" > "${LOG_DIR}/${safe_model}_rullur_ready.json"
                emit_event "engine" "ready_snapshot" "engine=rullur" "model=${model}" \
                    "snapshot=${LOG_DIR}/${safe_model}_rullur_ready.json"

                # RULLUR_SKIP_BENCH=1 skips the bench+eval suites so the
                # batched-decode identity probe below is the FIRST (and only)
                # batch>1 workload. Used with RULLUR_PAGED_DEBUG so the
                # first-N-fire device/host dumps capture the PROBE batch (4 real
                # prompts) rather than the bench's degenerate empty-prompt
                # concurrent requests (which otherwise consume the dump budget
                # — see docs/findings/PAGED_BATCH_DECODE_CONTAMINATION.md).
                if [[ "${RULLUR_SKIP_BENCH:-0}" != "1" ]]; then
                run_step "rullur_bench" "${BENCH_PY}" ./scripts/bench_runner.py \
                    --engine rullur --model "${model}" --base-url http://localhost:8000 \
                    --suite synthetic,sharegpt \
                    --corpus "${CORPUS_DIR}" \
                    --output "${RESULTS_DIR}/${safe_model}_rullur.json" \
                    --trace "${TRACES_DIR}/${safe_model}_rullur_requests.jsonl" || true

                run_step "rullur_eval" "${BENCH_PY}" ./scripts/eval_runner.py \
                    --engine rullur --model "${model}" --base-url http://localhost:8000 \
                    --suite correctness \
                    --corpus "${CORPUS_DIR}" \
                    --output "${RESULTS_DIR}/${safe_model}_rullur_correct.json" || true
                fi

                # D011 step 3 batched-decode identity probe: only when the cell
                # raised gpu_max_batch>1. Sends fixed greedy prompts sequentially
                # (batch=1, scalar CUDA path) then concurrently (batch>1,
                # per-request launch loop) and asserts the full generated text is
                # byte-identical per prompt — the real proof decode batching is
                # correct (a per-prompt output-token count match is only weak
                # evidence). Stdlib-only so it runs in the bare container.
                if [[ "${RULLUR_GPU_MAX_BATCH:-0}" -gt 1 ]]; then
                    echo "--- rullur batched-decode identity probe (gpu_max_batch=${RULLUR_GPU_MAX_BATCH}) ---"
                    run_step "rullur_decodebatch_probe" python3 ./scripts/verify_batched_decode.py \
                        --base-url http://localhost:8000 --model "${model}" \
                        --concurrency "${RULLUR_GPU_MAX_BATCH}" \
                        --output "${RESULTS_DIR}/${safe_model}_rullur_decodebatch_probe.json" || true

                    # D030 concurrent-throughput probe: fire N long-decode requests
                    # at once (forces the scheduler to pack gpu_max_batch into one
                    # batch — the synthetic/sharegpt bench only sustains batch=1/2,
                    # so the batch>1 per-forward win D027 measured is NOT realized
                    # as aggregate throughput by the default bench). Compares
                    # aggregate tok/s concurrent (batch=N) vs sequential (batch=1)
                    # → the batch>1 throughput multiplier. Decisive for whether
                    # operators should flip gpu_max_batch+buffer-pool for throughput
                    # (the vLLM-parity throughput milestone) or whether the varlen
                    # kernel D023 is the needed increment. Stdlib-only.
                    echo "--- rullur concurrent-throughput probe (gpu_max_batch=${RULLUR_GPU_MAX_BATCH}) ---"
                    run_step "rullur_concurrent_thruput_probe" python3 ./scripts/probe_concurrent_throughput.py \
                        --base-url http://localhost:8000 --model "${model}" \
                        --concurrency "${RULLUR_GPU_MAX_BATCH}" --max-tokens 256 \
                        --output "${RESULTS_DIR}/${safe_model}_rullur_concurrent_thruput.json" || true
                fi

                # Raw (non-chat) greedy coherence probe. POSTs to
                # /v1/completions (handlers.rs:277 calls engine.generate()
                # directly — NO chat template), so it isolates the model
                # forward from chat-template formatting. Decisive for the
                # Qwen2.5 chat-template-vs-numerics question (the correctness
                # eval uses /v1/chat/completions, so a chat-template bug there
                # is indistinguishable from a forward-numerics bug without this
                # raw probe). Coherent greedy output = forward is correct.
                # Stdlib-only. See scripts/probe_raw_greedy.py.
                echo "--- rullur raw-greedy coherence probe (no chat template) ---"
                run_step "rullur_raw_greedy_probe" python3 ./scripts/probe_raw_greedy.py \
                    --base-url http://localhost:8000 --model "${model}" --max-tokens 48 \
                    --output "${RESULTS_DIR}/${safe_model}_rullur_raw_greedy.json" || true

                # Structured generation conformance probe (G6 gate): verifies
                # that regex/JSON-schema constraints are actually applied through
                # the live serving path (build_constraint -> logit masking).
                echo "--- rullur structured-output probe (regex + JSON schema) ---"
                run_step "rullur_structured_probe" python3 ./scripts/probe_structured.py \
                    --base-url http://localhost:8000 --model "${model}" --max-tokens 48 \
                    --output "${RESULTS_DIR}/${safe_model}_rullur_structured.json" || true

                # API compatibility smoke suite (G4 gate): exercises /health,
                # /v1/models, /v1/completions, /v1/chat/completions, SSE streams,
                # and validation — the key OpenAI-compat surface.
                echo "--- rullur API compat smoke suite ---"
                run_step "rullur_compat_smoke" python3 ./scripts/probe_compat_smoke.py \
                    --base-url http://localhost:8000 --model "${model}" \
                    --output "${RESULTS_DIR}/${safe_model}_rullur_compat_smoke.json" || true

                # Final readiness probe so we see post-bench fallback counts
                # and the production-gate signal lands in artifacts.
                curl -s --max-time 5 http://localhost:8000/health/ready \
                    > "${LOG_DIR}/${safe_model}_rullur_ready_post.json" || true

                kill_server 8000
                emit_event "engine" "ok" "engine=rullur" "model=${model}"
            else
                # Preserve the FULL server log (already on disk) and inline
                # the tail in the error JSON so debugging doesn't require
                # round-tripping the full file.
                local tail_log
                tail_log=$(tail -c 4096 "${LOG_DIR}/${safe_model}_rullur.log" 2>/dev/null | tr -d '\000' | head -c 4096 || true)
                python3 -c "import json,sys; json.dump({'error':'server_failed','engine':'rullur','model':sys.argv[1],'log_tail':sys.argv[2],'log_path':sys.argv[3]}, sys.stdout)" \
                    "${model}" "${tail_log}" "${LOG_DIR}/${safe_model}_rullur.log" \
                    > "${RESULTS_DIR}/${safe_model}_rullur.json"
                emit_event "engine" "fail" "engine=rullur" "model=${model}" "reason=server_start_timeout" \
                    "log_path=${LOG_DIR}/${safe_model}_rullur.log"
                echo "Rullur server failed to start for ${model}; full log at ${LOG_DIR}/${safe_model}_rullur.log"
            fi
        fi

        # -------- vLLM --------
        if ! should_skip "${model}" "vllm"; then
            echo "--- vLLM ---"
            kill_server 8001
            if [[ -d "./venvs/vllm" ]]; then
                # --served-model-name aliases the served name to the HF id
                # that the bench client sends in its payload. Without it,
                # vllm registers the model under its filesystem path
                # ("./models/microsoft/Phi-3-mini-4k-instruct") and every
                # bench request 404s with "The model X does not exist".
                uv run --python ./venvs/vllm/bin/python -m vllm.entrypoints.openai.api_server \
                    --model "${MODELS_DIR}/${model}" --port 8001 \
                    --served-model-name "${model}" \
                    > "${LOG_DIR}/${safe_model}_vllm.log" 2>&1 &
                local vllm_pid=$!
                if wait_for_server 8001 300 "${vllm_pid}"; then
                    "${BENCH_PY}" ./scripts/bench_runner.py \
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
        fi

        # -------- SGLang --------
        if ! should_skip "${model}" "sglang"; then
            echo "--- SGLang ---"
            kill_server 8002
            if [[ -d "./venvs/sglang" ]]; then
                uv run --python ./venvs/sglang/bin/python -m sglang.launch_server \
                    --model "${MODELS_DIR}/${model}" --port 8002 \
                    --served-model-name "${model}" \
                    > "${LOG_DIR}/${safe_model}_sglang.log" 2>&1 &
                local sglang_pid=$!
                if wait_for_server 8002 300 "${sglang_pid}"; then
                    "${BENCH_PY}" ./scripts/bench_runner.py \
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
        fi

        # -------- MAX --------
        if ! should_skip "${model}" "max"; then
            echo "--- MAX ---"
            kill_server 8003
            if [[ -d "./venvs/max" ]]; then
                uv run --python ./venvs/max/bin/python -m modularmagic.serve \
                    --model "${MODELS_DIR}/${model}" --port 8003 \
                    --served-model-name "${model}" \
                    > "${LOG_DIR}/${safe_model}_max.log" 2>&1 &
                local max_pid=$!
                if wait_for_server 8003 300 "${max_pid}"; then
                    "${BENCH_PY}" ./scripts/bench_runner.py \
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
        fi
    done
}

# ---------------------------------------------------------------------------
# Upload results
# ---------------------------------------------------------------------------
upload() {
    echo "--- Upload results ---"
    if command -v rclone &> /dev/null; then
        # Ensure version manifest exists before upload
        if [[ ! -f "${VERSION_FILE}" ]]; then
            capture_versions || true
        fi

        local rclone_conf="/tmp/rclone_b2_payload.conf"
        cat > "${rclone_conf}" <<EOF
[b2]
type = b2
account = ${B2_APPLICATION_KEY_ID}
key = ${B2_APPLICATION_KEY}
hard_delete = true
EOF
        export RCLONE_CONFIG="${rclone_conf}"
        rclone copy "${RESULTS_DIR}" "b2:${B2_BUCKET}/results/${RUN_ID}" --checksum --progress -P
        rclone copy "${TRACES_DIR}" "b2:${B2_BUCKET}/traces/${RUN_ID}" --checksum --progress -P
        rclone copy "${LOG_DIR}" "b2:${B2_BUCKET}/logs/${RUN_ID}" --checksum --progress -P
    else
        echo "rclone not available; results remain in /tmp"
    fi
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
main() {
    run_step "bootstrap" bootstrap
    capture_versions  # write versions.json early so it ships even on partial failure
    start_gpu_sampler
    run_step "run_grid" run_grid
    stop_gpu_sampler
    run_step "upload" upload
    emit_event "payload" "ok"
    echo "=== Payload complete: ${RUN_ID} ==="
}

main "$@"
