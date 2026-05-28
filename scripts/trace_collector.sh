#!/usr/bin/env bash
# trace_collector.sh — Nsight Systems / Compute wrapper.
#
# Usage:
#   # Start background collection before server launch
#   ./scripts/trace_collector.sh start --output /tmp/traces/myrun
#
#   # Stop and finalize after benchmark completes
#   ./scripts/trace_collector.sh stop
#
#   # Profile a single command (blocking)
#   ./scripts/trace_collector.sh profile --output /tmp/traces/myrun -- ./rullur-server ...
#
# Requires: nsys (Nsight Systems) and optionally nv-nsight-cu-cli (Nsight Compute)

set -euo pipefail

COMMAND="${1:-}"
OUTPUT_DIR="/tmp/rullur_traces"
NSYS_PID_FILE="/tmp/rullur_nsys.pid"

# ---------------------------------------------------------------------------
# Sidecar manifest helper.
#
# Nsight `.nsys-rep` files are opaque binaries — useful only inside the
# Nsight UI. The sidecar JSON next to each trace lets post-run tooling
# decide whether a given trace is worth opening:
#   * which command produced it
#   * which run_id / gpu_tier / instance it came from
#   * what NVTX ranges were expected (so missing ranges signal a regression)
#   * SHA-256 of the trace itself so we can detect transport corruption
write_sidecar() {
    local trace_path="$1"     # e.g. /tmp/traces/myrun/nsys_session.nsys-rep
    local capture_cmd="$2"    # the nsys invocation that produced it
    local sidecar="${trace_path%.nsys-rep}.json"
    sidecar="${sidecar%.qdrep}.json"
    local started="$3"
    local finished
    finished=$(date -u +%Y-%m-%dT%H:%M:%SZ)

    local sha="unknown"
    if [[ -f "${trace_path}" ]] && command -v shasum &> /dev/null; then
        sha=$(shasum -a 256 "${trace_path}" | awk '{print $1}')
    elif [[ -f "${trace_path}" ]] && command -v sha256sum &> /dev/null; then
        sha=$(sha256sum "${trace_path}" | awk '{print $1}')
    fi

    local size_bytes=0
    if [[ -f "${trace_path}" ]]; then
        size_bytes=$(wc -c < "${trace_path}" 2>/dev/null | tr -d ' ' || echo 0)
    fi

    local driver="unknown"
    if command -v nvidia-smi &> /dev/null; then
        driver=$(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1 | tr -d ' ' || echo unknown)
    fi
    local gpu="unknown"
    if command -v nvidia-smi &> /dev/null; then
        gpu=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr -d ',' || echo unknown)
    fi

    # Expected NVTX ranges from the rullur server (set RULLUR_NVTX=1) — used
    # to verify the trace contains the spans we expect rather than just
    # raw CUDA kernels with no semantic labels.
    cat > "${sidecar}" <<EOF
{
  "trace_path": "${trace_path}",
  "trace_size_bytes": ${size_bytes},
  "trace_sha256": "${sha}",
  "capture_cmd": "${capture_cmd}",
  "started_at": "${started}",
  "finished_at": "${finished}",
  "run_id": "${RUN_ID:-unknown}",
  "gpu_tier": "${GPU_TIER:-unknown}",
  "instance_id": "${INSTANCE_ID:-unknown}",
  "gpu_name": "${gpu}",
  "driver_version": "${driver}",
  "nvtx_ranges_expected": [
    "rullur::serve",
    "rullur::forward",
    "rullur::flash_attention",
    "rullur::gemm",
    "rullur::rms_norm",
    "rullur::sample"
  ],
  "format": "nsys-rep",
  "schema_version": "1"
}
EOF
    echo "Sidecar manifest: ${sidecar}"
}

usage() {
    echo "Usage:"
    echo "  $0 start --output DIR [--duration SECONDS]"
    echo "  $0 stop"
    echo "  $0 profile --output DIR -- COMMAND..."
    exit 1
}

# Parse common flags
parse_args() {
    shift  # drop command
    while [[ $# -gt 0 ]]; do
        case "$1" in
            --output)
                OUTPUT_DIR="$2"
                shift 2
                ;;
            --duration)
                DURATION="$2"
                shift 2
                ;;
            --)
                shift
                break
                ;;
            *)
                break
                ;;
        esac
    done
    REMAINDER=("$@")
}

cmd_start() {
    parse_args "$@"
    mkdir -p "${OUTPUT_DIR}"

    if ! command -v nsys &> /dev/null; then
        echo "warning: nsys not found; trace collection disabled"
        exit 0
    fi

    local out="${OUTPUT_DIR}/nsys_session"
    local started
    started=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    echo "Starting Nsight Systems profiling: ${out}"
    nsys start --output="${out}" --trace=cuda,nvtx,osrt &
    local pid=$!
    echo "${pid}" > "${NSYS_PID_FILE}"
    # Stash the start metadata for the eventual `stop` sidecar.
    {
        echo "started=${started}"
        echo "out=${out}"
        echo "capture_cmd=nsys start --output=${out} --trace=cuda,nvtx,osrt"
    } > "${NSYS_PID_FILE}.meta"
    echo "NSYS started (PID ${pid})"

    # If duration specified, auto-stop
    if [[ -n "${DURATION:-}" ]]; then
        (
            sleep "${DURATION}"
            if [[ -f "${NSYS_PID_FILE}" ]]; then
                echo "Auto-stopping after ${DURATION}s"
                "$0" stop
            fi
        ) &
    fi
}

cmd_stop() {
    if ! command -v nsys &> /dev/null; then
        echo "warning: nsys not found"
        exit 0
    fi

    if [[ -f "${NSYS_PID_FILE}" ]]; then
        local pid
        pid=$(cat "${NSYS_PID_FILE}")
        # nsys stop waits for session finalization
        nsys stop || true

        # Read the start-time metadata so the sidecar carries accurate
        # capture timestamps and the exact nsys invocation used.
        local started="unknown"
        local out=""
        local capture_cmd="nsys start"
        if [[ -f "${NSYS_PID_FILE}.meta" ]]; then
            # shellcheck disable=SC1090,SC1091
            source "${NSYS_PID_FILE}.meta"
            rm -f "${NSYS_PID_FILE}.meta"
        fi
        rm -f "${NSYS_PID_FILE}"

        # nsys emits either ${out}.nsys-rep (current) or ${out}.qdrep (older).
        local rep="${out}.nsys-rep"
        if [[ ! -f "${rep}" && -f "${out}.qdrep" ]]; then
            rep="${out}.qdrep"
        fi
        if [[ -f "${rep}" ]]; then
            write_sidecar "${rep}" "${capture_cmd}" "${started}"
        else
            echo "warning: expected trace file ${rep} not present; no sidecar written"
        fi
        echo "Nsight Systems session finalized."
    else
        echo "No active nsys session found."
    fi

    # Also collect a quick nvidia-smi log summary if present
    if [[ -f /tmp/rullur_nvidia_smi.log ]]; then
        echo "nvidia-smi log present at /tmp/rullur_nvidia_smi.log"
    fi
}

cmd_profile() {
    parse_args "$@"
    mkdir -p "${OUTPUT_DIR}"

    if ! command -v nsys &> /dev/null; then
        echo "warning: nsys not found; running command without trace"
        "${REMAINDER[@]}"
        exit $?
    fi

    local out="${OUTPUT_DIR}/nsys_profile"
    local started
    started=$(date -u +%Y-%m-%dT%H:%M:%SZ)
    local capture_cmd="nsys profile --output=${out} --trace=cuda,nvtx,osrt --sample=none -- ${REMAINDER[*]}"
    echo "Profiling command with Nsight Systems: ${out}"
    nsys profile \
        --output="${out}" \
        --trace=cuda,nvtx,osrt \
        --sample=none \
        "${REMAINDER[@]}"
    local rc=$?

    local rep="${out}.nsys-rep"
    if [[ ! -f "${rep}" && -f "${out}.qdrep" ]]; then
        rep="${out}.qdrep"
    fi
    if [[ -f "${rep}" ]]; then
        write_sidecar "${rep}" "${capture_cmd}" "${started}"
    fi
    return ${rc}
}

case "${COMMAND}" in
    start) cmd_start "$@" ;;
    stop) cmd_stop "$@" ;;
    profile) cmd_profile "$@" ;;
    *) usage ;;
esac
