#!/usr/bin/env bash
# snapshot_builder.sh — Build Rust binary, uv venvs, models, corpus; upload to Hetzner.
#
# Usage:
#   export VAST_AI_API_KEY=...
#   export HF_TOKEN=...
#   export HETZNER_ACCESS_KEY=...
#   export HETZNER_SECRET_KEY=...
#   export HETZNER_BUCKET=rullur-benchmark-grid
#   export HETZNER_ENDPOINT=...
#   ./scripts/snapshot_builder.sh
#
# Phases:
#   1. Build Rullur CUDA release binary
#   2. Create uv venvs for vLLM, SGLang, MAX, bench tools
#   3. Download models in the grid
#   4. Prepare benchmark corpus
#   5. Tar and upload to Hetzner

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
GIT_SHA=$(git -C "${PROJECT_ROOT}" rev-parse --short HEAD)
SNAPSHOT_DIR="${PROJECT_ROOT}/snapshots"
MODELS_DIR="${PROJECT_ROOT}/models"
CORPUS_DIR="${PROJECT_ROOT}/benchmark-corpus"
BUCKET="${HETZNER_BUCKET:-rullur-benchmark-grid}"

echo "=== Rullur Snapshot Builder ==="
echo "Git SHA: ${GIT_SHA}"
echo "Bucket:  ${BUCKET}"
echo ""

mkdir -p "${SNAPSHOT_DIR}" "${MODELS_DIR}" "${CORPUS_DIR}"

# ---------------------------------------------------------------------------
# Phase 1: Build Rullur CUDA release binary
# ---------------------------------------------------------------------------
phase1() {
    echo "--- Phase 1: Build Rullur CUDA release ---"
    cd "${PROJECT_ROOT}"
    cargo build --release --features cuda
    tar czf "${SNAPSHOT_DIR}/rullur-cuda-release-${GIT_SHA}.tar.gz" \
        -C "${PROJECT_ROOT}/target/release" \
        rullur \
        $(find "${PROJECT_ROOT}/target/release" -maxdepth 1 -name "*.so" -o -name "*.dylib" 2>/dev/null || true)
    echo "Built: ${SNAPSHOT_DIR}/rullur-cuda-release-${GIT_SHA}.tar.gz"
}

# ---------------------------------------------------------------------------
# Phase 2: Create uv venv snapshots
# ---------------------------------------------------------------------------
phase2() {
    echo "--- Phase 2: Build Python venv snapshots ---"
    if ! command -v uv &> /dev/null; then
        echo "Installing uv..."
        curl -LsSf https://astral.sh/uv/install.sh | sh
        export PATH="$HOME/.cargo/bin:$PATH"
    fi

    local venv_base="${SNAPSHOT_DIR}/venvs"
    mkdir -p "${venv_base}"

    # vLLM
    echo "Creating vLLM venv..."
    uv venv "${venv_base}/vllm"
    uv pip install --python "${venv_base}/vllm/bin/python" vllm
    local vllm_ver
    vllm_ver=$(uv run --python "${venv_base}/vllm/bin/python" -c "import vllm; print(vllm.__version__)" 2>/dev/null || echo "unknown")
    tar czf "${SNAPSHOT_DIR}/uv-venv-vllm-latest.tar.gz" -C "${venv_base}" vllm

    # SGLang
    echo "Creating SGLang venv..."
    uv venv "${venv_base}/sglang"
    uv pip install --python "${venv_base}/sglang/bin/python" sglang[all]
    local sglang_ver
    sglang_ver=$(uv run --python "${venv_base}/sglang/bin/python" -c "import sglang; print(sglang.__version__)" 2>/dev/null || echo "unknown")
    tar czf "${SNAPSHOT_DIR}/uv-venv-sglang-latest.tar.gz" -C "${venv_base}" sglang

    # MAX (Modular Magic)
    echo "Creating MAX venv..."
    uv venv "${venv_base}/max"
    uv pip install --python "${venv_base}/max/bin/python" modularmagic
    local max_ver
    max_ver=$(uv run --python "${venv_base}/max/bin/python" -c "import modularmagic; print(modularmagic.__version__)" 2>/dev/null || echo "unknown")
    tar czf "${SNAPSHOT_DIR}/uv-venv-max-latest.tar.gz" -C "${venv_base}" max

    # Bench tools (shared evaluation deps)
    echo "Creating bench tools venv..."
    uv venv "${venv_base}/bench"
    uv pip install --python "${venv_base}/bench/bin/python" \
        datasets transformers torch numpy scipy sentencepiece protobuf \
        requests aiohttp tqdm
    tar czf "${SNAPSHOT_DIR}/uv-venv-bench-latest.tar.gz" -C "${venv_base}" bench

    # Write version manifest into snapshot dir
    cat > "${SNAPSHOT_DIR}/versions.json" <<EOF
{
  "rullur_sha": "${GIT_SHA}",
  "vllm_version": "${vllm_ver}",
  "sglang_version": "${sglang_ver}",
  "max_version": "${max_ver}",
  "build_timestamp": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
    echo "Venv snapshots built."
}

# ---------------------------------------------------------------------------
# Phase 3: Download models
# ---------------------------------------------------------------------------
phase3() {
    echo "--- Phase 3: Download models ---"
    if ! command -v huggingface-cli &> /dev/null; then
        uv pip install --system huggingface-hub
    fi

    # Small models (RTX 4090 tier)
    download_model "HuggingFaceTB/SmolLM2-135M-Instruct"
    download_model "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    download_model "microsoft/Phi-3-mini-4k-instruct"
    download_model "microsoft/Phi-4-mini-instruct"
    download_model "google/gemma-2-2b-it"
    download_model "ibm-granite/granite-3.1-2b-instruct"
    download_model "state-spaces/mamba-2.8b"
    download_model "bigcode/starcoder2-3b"
    download_model "openai/whisper-base"

    # Medium models (A100 tier)
    download_model "meta-llama/Llama-3.1-8B-Instruct"
    download_model "mistralai/Mistral-7B-Instruct-v0.3"
    download_model "Qwen/Qwen2.5-7B-Instruct"
    download_model "deepseek-ai/DeepSeek-V2-Lite"
    download_model "tiiuae/falcon-7b-instruct"
    download_model "EleutherAI/gpt-j-6b"
    download_model "liuhaotian/llava-v1.5-7b"

    # Large models (H100 4-bit tier)
    download_model "mistralai/Mixtral-8x7B-Instruct-v0.1"
    download_model "databricks/dbrx-instruct"
    download_model "CohereForAI/c4ai-command-r-08-2024"

    echo "Model downloads complete."
}

download_model() {
    local model_id="$1"
    local target="${MODELS_DIR}/${model_id}"
    if [[ -d "${target}" ]]; then
        echo "  [skip] ${model_id} already present"
        return
    fi
    echo "  [download] ${model_id}"
    huggingface-cli download "${model_id}" \
        --local-dir "${target}" \
        --local-dir-use-symlinks False \
        --token "${HF_TOKEN:-}"
    # Tar for upload
    local safe_name="${model_id//\//--}"
    tar czf "${MODELS_DIR}/${safe_name}.tar.gz" -C "${MODELS_DIR}" "${model_id}"
}

# ---------------------------------------------------------------------------
# Phase 4: Prepare benchmark corpus
# ---------------------------------------------------------------------------
phase4() {
    echo "--- Phase 4: Prepare benchmark corpus ---"
    uv run --python "${SNAPSHOT_DIR}/venvs/bench/bin/python" \
        python "${SCRIPT_DIR}/prepare_corpus.py"
    echo "Corpus prepared."
}

# ---------------------------------------------------------------------------
# Phase 5: Upload to Hetzner
# ---------------------------------------------------------------------------
phase5() {
    echo "--- Phase 5: Upload to Hetzner ---"
    if ! command -v rclone &> /dev/null; then
        echo "rclone not found; install with: curl https://rclone.org/install.sh | bash"
        exit 1
    fi

    # Write temporary rclone config
    local rclone_conf="/tmp/rclone_hetzner_snapshot.conf"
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

    # Upload snapshots
    rclone copy "${SNAPSHOT_DIR}" "hetzner:${BUCKET}/snapshots" --checksum --progress -P

    # Upload models (one-by-one to avoid giant sync)
    for f in "${MODELS_DIR}"/*.tar.gz; do
        [[ -e "$f" ]] || continue
        rclone copy "$f" "hetzner:${BUCKET}/models/" --checksum --progress -P
    done

    # Upload corpus
    rclone copy "${CORPUS_DIR}" "hetzner:${BUCKET}/benchmark-corpus" --checksum --progress -P

    echo "Upload complete."
}

# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
main() {
    local phases="${1:-all}"
    case "${phases}" in
        all)
            phase1
            phase2
            phase3
            phase4
            phase5
            ;;
        rust|1) phase1 ;;
        venvs|2) phase2 ;;
        models|3) phase3 ;;
        corpus|4) phase4 ;;
        upload|5) phase5 ;;
        *) echo "Unknown phase: ${phases}"; exit 1 ;;
    esac
}

main "$@"
