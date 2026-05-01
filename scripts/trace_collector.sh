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
    echo "Starting Nsight Systems profiling: ${out}"
    nsys start --output="${out}" --trace=cuda,nvtx,osrt &
    local pid=$!
    echo "${pid}" > "${NSYS_PID_FILE}"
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
        rm -f "${NSYS_PID_FILE}"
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
    echo "Profiling command with Nsight Systems: ${out}"
    nsys profile \
        --output="${out}" \
        --trace=cuda,nvtx,osrt \
        --sample=none \
        "${REMAINDER[@]}"
}

case "${COMMAND}" in
    start) cmd_start "$@" ;;
    stop) cmd_stop "$@" ;;
    profile) cmd_profile "$@" ;;
    *) usage ;;
esac
