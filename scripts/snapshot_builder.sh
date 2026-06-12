#!/usr/bin/env bash
# snapshot_builder.sh — Build Rust binary, uv venvs, models, corpus; upload to Backblaze B2.
#
# Usage:
#   export VAST_AI_API_KEY=...
#   export HF_TOKEN=...
#   export B2_APPLICATION_KEY_ID=...
#   export B2_APPLICATION_KEY=...
#   export B2_BUCKET=rullur-bench
#   ./scripts/snapshot_builder.sh
#
# Phases:
#   1. Build Rullur CUDA release binary
#   2. Create uv venvs for vLLM, SGLang, MAX, bench tools
#   3. Download models in the grid
#   4. Prepare benchmark corpus
#   5. Tar and upload to Backblaze B2

set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd "${SCRIPT_DIR}/.." && pwd)"
# When run inside a `git archive` source tarball (e.g. on a builder instance)
# there is no .git/ directory. Accept GIT_SHA from env first, then fall back
# to a live `git rev-parse`, then to "unknown" so the script doesn't abort
# on `set -e` just because of missing git metadata.
GIT_SHA="${GIT_SHA:-$(git -C "${PROJECT_ROOT}" rev-parse --short HEAD 2>/dev/null || echo unknown)}"
SNAPSHOT_DIR="${PROJECT_ROOT}/snapshots"
MODELS_DIR="${PROJECT_ROOT}/models"
CORPUS_DIR="${PROJECT_ROOT}/benchmark-corpus"
BUCKET="${B2_BUCKET:-rullur-bench}"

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
    # The `rullur` binary lives in `crates/rullur-cli` (`[[bin]] name = "rullur"`);
    # its `cuda` feature pulls in rullur-api/cuda → rullur-cuda, -executor, -distributed.
    #
    # CUDA_ARCH is read by `crates/rullur-cuda/build.rs` and forwarded to nvcc.
    # Without it the build picks whatever GPU the builder happened to grab, which
    # leaves a binary that only runs on that one sm. The grid spans sm_80
    # (A100), sm_86 (RTX 3060/3090), sm_89 (RTX 4090 / L40S) and sm_90 (H100);
    # a multi-arch fatbin covers all four with one rebuild.
    export CUDA_ARCH="${CUDA_ARCH:-sm_80;sm_86;sm_89;sm_90}"
    echo "Compiling CUDA kernels for: ${CUDA_ARCH}"
    cargo build --release -p rullur-cli --features cuda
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

    # ENGINES_FILTER controls which inference-engine venvs to build.
    # Default to all four if unset. Set to e.g. "vllm" for a minimal first
    # builder so we don't burn ~10GB of sglang+max wheels we won't use yet.
    local engines="${ENGINES_FILTER:-vllm sglang max}"
    local vllm_ver="not_built" sglang_ver="not_built" max_ver="not_built"

    if [[ " ${engines} " == *" vllm "* ]]; then
        echo "Creating vLLM venv..."
        uv venv "${venv_base}/vllm"
        uv pip install --python "${venv_base}/vllm/bin/python" vllm
        vllm_ver=$(uv run --python "${venv_base}/vllm/bin/python" -c "import vllm; print(vllm.__version__)" 2>/dev/null || echo "unknown")
        tar czf "${SNAPSHOT_DIR}/uv-venv-vllm-latest.tar.gz" -C "${venv_base}" vllm
    fi

    if [[ " ${engines} " == *" sglang "* ]]; then
        echo "Creating SGLang venv..."
        uv venv "${venv_base}/sglang"
        uv pip install --python "${venv_base}/sglang/bin/python" sglang[all]
        sglang_ver=$(uv run --python "${venv_base}/sglang/bin/python" -c "import sglang; print(sglang.__version__)" 2>/dev/null || echo "unknown")
        tar czf "${SNAPSHOT_DIR}/uv-venv-sglang-latest.tar.gz" -C "${venv_base}" sglang
    fi

    if [[ " ${engines} " == *" max "* ]]; then
        echo "Creating MAX venv..."
        uv venv "${venv_base}/max"
        uv pip install --python "${venv_base}/max/bin/python" modularmagic
        max_ver=$(uv run --python "${venv_base}/max/bin/python" -c "import modularmagic; print(modularmagic.__version__)" 2>/dev/null || echo "unknown")
        tar czf "${SNAPSHOT_DIR}/uv-venv-max-latest.tar.gz" -C "${venv_base}" max
    fi

    # Bench tools (shared evaluation deps) — always built; cheap.
    echo "Creating bench tools venv..."
    uv venv "${venv_base}/bench"
    uv pip install --python "${venv_base}/bench/bin/python" \
        datasets transformers torch numpy scipy sentencepiece protobuf \
        requests aiohttp tqdm
    tar czf "${SNAPSHOT_DIR}/uv-venv-bench-latest.tar.gz" -C "${venv_base}" bench

    cat > "${SNAPSHOT_DIR}/versions.json" <<EOF
{
  "rullur_sha": "${GIT_SHA}",
  "vllm_version": "${vllm_ver}",
  "sglang_version": "${sglang_ver}",
  "max_version": "${max_ver}",
  "engines_built": "${engines}",
  "build_timestamp": "$(date -u +%Y-%m-%dT%H:%M:%SZ)"
}
EOF
    echo "Venv snapshots built (engines: ${engines})."
}

# ---------------------------------------------------------------------------
# Phase 3: Download models
# ---------------------------------------------------------------------------
phase3() {
    echo "--- Phase 3: Download models ---"
    if ! command -v huggingface-cli &> /dev/null; then
        uv pip install --system huggingface-hub
    fi

    # MODELS_FILTER, if set, is a space-separated list of HF model names to
    # download. Otherwise the full default set below runs. Used to scope a
    # first builder run to just the tier-1 4090 models.
    local default_models=(
        # Small (RTX 4090 tier)
        "HuggingFaceTB/SmolLM2-135M-Instruct"
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        "microsoft/Phi-3-mini-4k-instruct"
        "microsoft/Phi-4-mini-instruct"
        "google/gemma-2-2b-it"
        "ibm-granite/granite-3.1-2b-instruct"
        "state-spaces/mamba-2.8b"
        "bigcode/starcoder2-3b"
        "openai/whisper-base"
        # Medium (A100 tier)
        "meta-llama/Llama-3.1-8B-Instruct"
        "mistralai/Mistral-7B-Instruct-v0.3"
        "Qwen/Qwen2.5-7B-Instruct"
        "deepseek-ai/DeepSeek-V2-Lite"
        "tiiuae/falcon-7b-instruct"
        "EleutherAI/gpt-j-6b"
        "liuhaotian/llava-v1.5-7b"
        # Large (H100 4-bit tier)
        "mistralai/Mixtral-8x7B-Instruct-v0.1"
        "databricks/dbrx-instruct"
        "CohereForAI/c4ai-command-r-08-2024"
    )
    local to_download
    if [[ -n "${MODELS_FILTER:-}" ]]; then
        read -r -a to_download <<<"${MODELS_FILTER}"
    else
        to_download=("${default_models[@]}")
    fi

    for model_id in "${to_download[@]}"; do
        download_model "${model_id}" || echo "  [warn] ${model_id} failed; continuing"
    done

    echo "Model downloads complete (${#to_download[@]} attempted)."
}

download_model() {
    local model_id="$1"
    local target="${MODELS_DIR}/${model_id}"
    if [[ -d "${target}" ]]; then
        echo "  [skip] ${model_id} already present"
        return
    fi
    echo "  [download] ${model_id}"
    # `huggingface-cli` was removed in huggingface_hub 1.0; the replacement is
    # `hf download`. The new CLI also drops `--local-dir-use-symlinks` (it
    # always copies). Pick the right command and flags for whichever is
    # available on the instance.
    # Critical: do NOT pass --token when HF_TOKEN is empty. The hub CLI
    # then sets `Authorization: Bearer ` (with a trailing space, no token)
    # and httpx hard-errors with `LocalProtocolError: Illegal header value`,
    # killing the download silently. For public models we want zero auth.
    local token_args=()
    if [[ -n "${HF_TOKEN:-}" ]]; then
        token_args=(--token "${HF_TOKEN}")
    fi
    if command -v hf &> /dev/null; then
        hf download "${model_id}" \
            --local-dir "${target}" \
            "${token_args[@]}"
    else
        huggingface-cli download "${model_id}" \
            --local-dir "${target}" \
            --local-dir-use-symlinks False \
            "${token_args[@]}"
    fi
    # Tar for upload
    local safe_name="${model_id//\//--}"
    tar czf "${MODELS_DIR}/${safe_name}.tar.gz" -C "${MODELS_DIR}" "${model_id}"
}

# ---------------------------------------------------------------------------
# Phase 4: Prepare benchmark corpus
# ---------------------------------------------------------------------------
phase4() {
    echo "--- Phase 4: Prepare benchmark corpus ---"
    # The benchmark-corpus/ directory is git-tracked, so it's already on
    # disk after the source tarball is extracted. Running prepare_corpus.py
    # here only matters when regenerating from HF datasets — which (a) requires
    # HF_TOKEN to not hit Hub rate limits, and (b) reliably hung on
    # `from datasets import load_dataset` even on warm caches on small
    # instances. If the corpus is missing, drop minimal stubs; if it's
    # present, ship it as-is.
    if [[ -d "${CORPUS_DIR}" ]] && [[ -n "$(ls -A "${CORPUS_DIR}" 2>/dev/null)" ]]; then
        local count
        count=$(find "${CORPUS_DIR}" -name "*.jsonl" -type f | wc -l | tr -d ' ')
        echo "Corpus present from source tree (${count} jsonl files); skipping regeneration."
    else
        echo "Corpus dir empty; writing minimal stubs."
        mkdir -p "${CORPUS_DIR}"
        printf '{"id": "stub-%d", "prompt": "Hello %d"}\n' 0 0 > "${CORPUS_DIR}/synthetic-prompts.jsonl"
        printf '{"id": "sharegpt-stub-0", "concurrency": 1, "prompt": "Hello"}\n' > "${CORPUS_DIR}/sharegpt-traces.jsonl"
        : > "${CORPUS_DIR}/humaneval-40.jsonl"
        : > "${CORPUS_DIR}/gsm8k-200.jsonl"
        : > "${CORPUS_DIR}/mmlu-stem.jsonl"
        : > "${CORPUS_DIR}/c4-eval-slice.jsonl"
    fi
    echo "Corpus prepared."
}

# ---------------------------------------------------------------------------
# Phase 5: Upload to Backblaze B2
# ---------------------------------------------------------------------------
phase5() {
    echo "--- Phase 5: Upload to Backblaze B2 ---"
    if ! command -v rclone &> /dev/null; then
        echo "rclone not found; install with: curl https://rclone.org/install.sh | bash"
        exit 1
    fi

    # Write temporary rclone config
    local rclone_conf="/tmp/rclone_b2_snapshot.conf"
    cat > "${rclone_conf}" <<EOF
[b2]
type = b2
account = ${B2_APPLICATION_KEY_ID}
key = ${B2_APPLICATION_KEY}
hard_delete = true
EOF

    export RCLONE_CONFIG="${rclone_conf}"

    # Upload snapshot tarballs ONLY — phase 2 leaves both ${SNAPSHOT_DIR}/*.tar.gz
    # (the things we want) and ${SNAPSHOT_DIR}/venvs/<engine>/ extracted dirs
    # (the things we very much don't — 40k+ small files at ~200 ms/upload
    # turns a 5 min copy into multiple hours and blew past the 180 min wall
    # clock cap in builder #23). Use --include so rclone only picks up the
    # tarballs, plus versions.json for the manifest.
    rclone copy "${SNAPSHOT_DIR}" "b2:${BUCKET}/snapshots" \
        --include "*.tar.gz" --include "versions.json" \
        --checksum --progress -P --transfers 4

    # Upload models (one-by-one to avoid giant sync)
    for f in "${MODELS_DIR}"/*.tar.gz; do
        [[ -e "$f" ]] || continue
        rclone copy "$f" "b2:${BUCKET}/models/" --checksum --progress -P --transfers 4
    done

    # Upload corpus
    rclone copy "${CORPUS_DIR}" "b2:${BUCKET}/benchmark-corpus" --checksum --progress -P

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
        rust|1) phase1; phase5 ;;
        venvs|2) phase2; phase5 ;;
        models|3) phase3; phase5 ;;
        corpus|4) phase4; phase5 ;;
        upload|5) phase5 ;;
        # Quick patch path: rebuild rullur binary, then ship just it.
        # Reuses venvs/models/corpus already in B2 — saves ~40 min of
        # redundant work when iterating on a rullur source fix.
        rust-upload|patch) phase1; phase5 ;;
        *) echo "Unknown phase: ${phases}"; exit 1 ;;
    esac
}

main "$@"
