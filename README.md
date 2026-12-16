# Rullur: A Transparent LLM Inference Engine in Rust

**Every inference step is a named micro-op you can inspect. Add a model by writing one decomposer. Swap backends behind one trait.**

[![Status](https://img.shields.io/badge/status-pre--v1-orange)](docs/STATE_OF_THE_PROJECT.md)
[![Rust](https://img.shields.io/badge/rust-stable-orange)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

**[Docs](https://github.com/local-llm-net/rullur/tree/main/documentation/docs)** · **[State of the project](docs/STATE_OF_THE_PROJECT.md)** · **[GitHub](https://github.com/local-llm-net/rullur)** · [local-llm.net](https://www.local-llm.net) (project site and hosted docs coming soon)

Rullur is an LLM inference engine that decomposes every model into explicit micro-operations, routes them through pluggable hardware backends, and lets you read, modify, or replace any layer of the stack. The host side (loader, decomposers, graph executor, scheduler, HTTP server) is Rust; GPU kernels are CUDA / HIP / Metal sources called through FFI.

Rullur is **early and pre-v1**. Today it serves real traffic correctly on NVIDIA CUDA for three model families (LLaMA, Phi-3, Qwen2.5-0.5B), and many more architectures and backends are implemented but not yet verified end-to-end. The [status section](#project-status) below spells out exactly what is verified and what is not.

### Where it stands

From [docs/STATE_OF_THE_PROJECT.md](docs/STATE_OF_THE_PROJECT.md) (snapshot 2026-07-01, single NVIDIA RTX 4090):

- **3 model families verified correct end-to-end on CUDA:** LLaMA-family (TinyLlama-1.1B, SmolLM2-1.7B), Phi-3-mini and Qwen2.5-0.5B (raw-greedy coherent, 6/6 prompts each).
- **Throughput, TinyLlama-1.1B:** ~159 tok/s at batch 1, and 505 tok/s aggregate at batch 4 (3.17x over batch 1). The per-token gap to vLLM is traced to ~400 small memory-bound GEMV kernels per decode step. The project's vLLM reference figure is ~500 tok/s at batch 1, but that hasn't been re-measured head to head on the current build: the only logged side-by-side run ([FIRST_CROSS_ENGINE_NUMBERS](docs/findings/FIRST_CROSS_ENGINE_NUMBERS.md)), on an earlier build, measured vLLM at 274–279 tok/s against rullur's 123. A same-harness rerun is tracked in #19.
- **Cost:** roughly $3.40–$4.20 of total GPU spend across 45 runs to get here (the logged per-run costs sum to $3.41; the status doc's $4.20 includes costs recorded outside the run logs).
- **v1 is not ready:** 2 of 7 release gates fully met; the rest wait mainly on a GPU CI runner, a datacenter-GPU benchmark and a Llama-3.1-8B run.

![rullur --help and rullur serve on CPU with SmolLM2-135M: the loader builds a compute graph with 484 ops and 788 tensors (highlighted), loads 272 weights and starts the API server on 127.0.0.1:4409](docs/images/rullur-cli-serve-cpu.png)

<sub>Real terminal output from a CPU release build with SmolLM2-135M. The serve log is cut at the `…` marker, after the server starts; the security settings and endpoint list (OpenAI-compatible, vLLM-compatible, `/health`, `/metrics`) follow.</sub>

---

## Why Rullur?

| | |
|---|---|
| **Transparent by design** | Every inference step is a named micro-op in a `ComputeGraph` (`ops: Vec<MicroOp>`) you can inspect, print, and modify. The server logs the graph it builds (e.g. "Built graph with 484 ops, 788 tensors" for SmolLM2-135M). No hidden runtime magic. |
| **Extend with one decomposer** | Adding an architecture means writing a decomposer that emits existing micro-ops, then checking backend coverage. The [Architecture Addition Guide](documentation/docs/extending/adding-models.md) walks through it. |
| **Rust host, explicit kernels** | Loader, graph builder, executor, scheduler, and HTTP layer are Rust. GPU kernels live as readable `.cu` / HIP / Metal sources next to the backend that launches them. |
| **One `Backend` trait** | CPU, NVIDIA CUDA, AMD ROCm, Apple Metal, and Vulkan backends all target the same trait. CUDA is the verified serving backend today; see [Backends](#backends). |

---

## Quick Start

### Download

Prebuilt CPU binaries for Linux (x86_64, aarch64), macOS (Apple Silicon, Intel) and Windows x86_64 are attached to each [GitHub release](https://github.com/local-llm-net/rullur/releases/latest), with `SHA256SUMS.txt` and build provenance (`gh attestation verify <archive> -R local-llm-net/rullur`). For CUDA, build from source as below.

```bash
# Linux x86_64 example; pick the archive for your platform from the release page
VERSION=0.1.0
curl -fsSLO https://github.com/local-llm-net/rullur/releases/download/v$VERSION/rullur-$VERSION-x86_64-unknown-linux-gnu.tar.gz
tar xzf rullur-$VERSION-x86_64-unknown-linux-gnu.tar.gz
./rullur-$VERSION-x86_64-unknown-linux-gnu/rullur --help
```

### Build from source

```bash
git clone https://github.com/local-llm-net/rullur.git
cd rullur

# CPU-only build (no GPU toolchain required)
cargo build --release --package rullur-cli

# CUDA build (the verified serving path; needs the CUDA toolkit)
cargo build --release --package rullur-cli --features cuda
```

The binary is `./target/release/rullur`.

### Serve a model (OpenAI-compatible API)

`rullur serve` loads a model from a small TOML config. Generate one from a Hugging Face model directory (`models/` is git-ignored):

```bash
# Download a model
./target/release/rullur download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --output models/tinyllama

# Write a config for it (--backend cuda or cpu; default port 8000)
python3 scripts/generate_model_config.py --model-path models/tinyllama --backend cuda \
    > models/tinyllama/rullur_config.toml

# Start the server (run from the repo root: the config uses relative paths)
./target/release/rullur serve --config models/tinyllama/rullur_config.toml
```

Without `--config`, `rullur serve` refuses to start unless you pass `--allow-placeholder` (a development mode that returns placeholder responses and does not load a model).

### Test the API

```bash
# Completion ("model" is the name from the [model] section of the config)
curl -s http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "tinyllama", "prompt": "The capital of France is", "max_tokens": 32, "temperature": 0}'

# Chat completion
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "tinyllama", "messages": [{"role": "user", "content": "Hi!"}]}'
```

The server also exposes SSE streaming variants, `/v1/models`, `/v1/embeddings`, a vLLM-style `/generate`, `/health`, and `/metrics`.

### Standalone CPU generation

```bash
./target/release/rullur download HuggingFaceTB/SmolLM2-135M --output models/SmolLM2-135M
./target/release/rullur run \
    --model models/SmolLM2-135M \
    --prompt "Once upon a time" \
    --max-tokens 50
```

`rullur run` is a small, self-contained CPU reference implementation for LLaMA-architecture checkpoints (`crates/rullur-cli/src/llama.rs`). It does not go through the micro-op graph engine, and its output quality has not been validated against a reference implementation. For the full engine, use `rullur serve`.

---

## CLI Commands

| Command | Description | Example |
|---------|-------------|---------|
| `rullur download` | Download models from the Hugging Face Hub (`--list` shows suggested small models) | `rullur download HuggingFaceTB/SmolLM2-135M` |
| `rullur serve` | Start the OpenAI/vLLM-compatible HTTP server from a model config | `rullur serve --config model.toml` |
| `rullur run` | Standalone CPU text generation (LLaMA-architecture models) | `rullur run -m ./model -p "Hello" -n 50` |
| `rullur convert` | Convert model weights to the native `.rullur` format | `rullur convert -i model.safetensors -o model.rullur` |
| `rullur info` | Show `.rullur` file metadata | `rullur info model.rullur` |
| `rullur validate` | Validate `.rullur` file integrity | `rullur validate model.rullur` |
| `rullur benchmark` | Benchmark `.rullur` loading performance | `rullur benchmark model.rullur --iterations 100` |

---

## Architecture Overview

```
  User                          Rullur
  ─────                         ──────

  rullur serve              ┌──────────────────────┐
  (OpenAI / vLLM API)       │      CLI / HTTP       │
                            └──────────┬───────────┘
                                       │
                            ┌──────────▼───────────┐
                            │    Model Loader       │  SafeTensors (incl. sharded),
                            │    + Tokenizer        │  .rullur
                            └──────────┬───────────┘
                                       │
                            ┌──────────▼───────────┐
                            │    Decomposer         │  Model → micro-op graph
                            │    (per architecture) │  (one file per architecture)
                            └──────────┬───────────┘
                                       │
                            ┌──────────▼───────────┐
                            │    Executor           │  KV cache, scheduling,
                            │                       │  batching, sampling
                            └──────────┬───────────┘
                                       │
                  ┌────────┬───────────▼───────┬──────────┬─────────┐
                  │  CPU   │   CUDA    │ ROCm  │  Metal   │ Vulkan  │
                  │        │ (verified)│       │          │         │
                  └────────┴──────────┴───────┴──────────┴─────────┘
```

---

## Crate Map

Rullur is a Cargo workspace of 16 crates across four layers.

### Interface Layer

| Crate | Purpose |
|-------|---------|
| `rullur-cli` | Unified CLI binary (`rullur` command) |
| `rullur-api` | HTTP API server (OpenAI + vLLM compatible), model loading, serving engine |

### Intelligence Layer

| Crate | Purpose |
|-------|---------|
| `rullur-decomposer` | Model → computation graph (one decomposer per architecture) |
| `rullur-executor` | Graph execution, KV cache, batching/scheduling, LoRA, structured generation |
| `rullur-compiler` | Graph optimization and fusion passes |

### Foundation Layer

| Crate | Purpose |
|-------|---------|
| `rullur-core` | Shared types, traits, error types, quantization primitives |
| `rullur-micro-ops` | Micro-operation definitions (~100 op types) |
| `rullur-model-loader` | Weight loading from SafeTensors and `.rullur` |
| `rullur-format` | Native `.rullur` binary format |
| `rullur-distributed` | Multi-GPU communication scaffolding (NCCL) |

### Backend Layer

| Crate | Purpose |
|-------|---------|
| `rullur-cpu` | CPU backend (SIMD kernels, reference implementations) |
| `rullur-cuda` | NVIDIA CUDA backend (flash/paged attention, cuBLAS) |
| `rullur-rocm` | AMD ROCm backend (HIP, hipBLAS) |
| `rullur-metal` | Apple Metal backend |
| `rullur-vulkan` | Vulkan compute backend (excluded from the default workspace build) |
| `rullur-bench` | Benchmarks |

---

## Project Status

The honest, evidence-backed snapshot lives in [docs/STATE_OF_THE_PROJECT.md](docs/STATE_OF_THE_PROJECT.md), reconciled against real GPU runs (`docs/progress/runs/`) and per-issue findings (`docs/findings/`). Summary:

### Models

| Status | Models |
|--------|--------|
| **Verified end-to-end on CUDA** (RTX 4090; serves over HTTP, coherent greedy output) | LLaMA family (TinyLlama-1.1B, SmolLM2-1.7B), Phi-3-mini-4k, Qwen2.5-0.5B |
| **Loads and serves, output not yet correct** | Qwen2.5-3B-Instruct (degenerates into repetition) |
| **Blocked** | Gemma (fails at the loader) |
| **Decomposer implemented, not yet verified on real checkpoints** | Mistral, Mixtral, Yi, CodeLlama, Aquila, Baichuan, InternLM, GPT-J, GPT-NeoX, MPT, StarCoder, Falcon, Bloom, ChatGLM, Gemma 2, DeepSeek, Command R, StableLM, Granite, DBRX, Mamba, Mamba2, InternVL, Phi-3-Vision, Qwen2-VL, LLaVA, Whisper, E5-Mistral, GTE-Qwen, BGE, and others (see `crates/rullur-decomposer/src/`) |

"Verified" means a real GPU run with recorded results, not a strict logit-for-logit match against Hugging Face (that comparison has not been run yet). Having a decomposer and backend ops for an architecture does **not** mean a model of that architecture has been served correctly.

### Backends

| Backend | Status |
|---------|--------|
| **CUDA** | Verified serving backend (RTX 4090 / sm_89). CUDA-graph capture is off by default (broken on sm_86/sm_89). |
| **CPU** | Default build; runs the full pipeline end-to-end (screenshot above) and backs most unit tests. Not performance-tuned, and model output correctness on CPU has not been verified. |
| **ROCm, Metal** | Implemented; not yet verified on hardware. |
| **Vulkan** | Implemented; excluded from the workspace build until its `shaderc`/`ash` setup is reconciled. |

### Features

- **Verified on CUDA:** OpenAI-compatible completions and chat (including SSE streaming; compat smoke suite 8/8), batched decode (token-identical to batch=1), paged-KV attention (opt-in), regex-constrained generation (2 of 3 conformance cases pass).
- **Implemented, not yet validated end-to-end:** JSON-schema-guided generation (validation works, generation guidance is future work), LoRA adapters, speculative decoding, GPTQ/AWQ/FP8 quantization, fusion passes.
- **Not started (by design for v1):** multi-node / multi-GPU tensor parallelism.

Several performance features ship behind environment flags that default to off (`RULLUR_BUFFER_POOL`, `RULLUR_PAGED_KV`, `RULLUR_FUSED_QKV`, `RULLUR_FUSED_MLP`, `gpu_max_batch`). See the [state of the project](docs/STATE_OF_THE_PROJECT.md#4-the-env-gated-feature-ledger) for what each does and how it was verified.

### Road to v1

v1 targets single-node CUDA serving. What remains is mostly validation infrastructure: a self-hosted GPU CI runner, datacenter-GPU (A100/H100) benchmarks, a Llama-3.1-8B end-to-end run, and structured-output conformance through the live server. The release checklist is [docs/roadmap/swimlanes/RELEASE_CHECKLIST.md](docs/roadmap/swimlanes/RELEASE_CHECKLIST.md).

---

## Performance

Measured on an RTX 4090 with TinyLlama-1.1B (run `20260625-144719-tl-batch1-thruput`):

| Setting | Decode throughput |
|---------|-------------------|
| batch=1 | ~159 tok/s |
| batch=4 (`RULLUR_BUFFER_POOL=1`, `gpu_max_batch=4`) | ~505 tok/s aggregate (×3.17) |
| vLLM, batch=1 (the project's reference figure on the same GPU class; not yet re-measured on the current build, see #19) | ~500 tok/s |

Rullur is roughly 3× slower per token than vLLM today. Profiling attributes this to kernel efficiency (hundreds of small memory-bound GEMV kernels per decode step), not launch overhead. The investigation, including the hypotheses it ruled out, is written up in [docs/STATE_OF_THE_PROJECT.md](docs/STATE_OF_THE_PROJECT.md#2-the-performance-investigation-arc-d024--d031). No datacenter-GPU (A100/H100) numbers exist yet.

---

## How Rullur Compares

| | **Rullur** | **vLLM** | **SGLang** | **Modular MAX** |
|---|---|---|---|---|
| **Language** | Rust (+ CUDA/HIP/Metal kernels) | Python/C++/CUDA | Python/C++/CUDA | Mojo/Python |
| **Philosophy** | Transparent micro-ops, pluggable backends | Production throughput, PagedAttention | Fast serving, structured generation | Graph compiler, automatic fusion |
| **Models verified** | 3 families (more decomposed) | 100+ architectures | Many | Many |
| **Extension** | Write a decomposer + verify backend coverage | Python model files | Python model files | Custom Mojo ops |
| **Maturity** | Early, pre-v1 | Production | Production | Production |
| **Best for** | Learning inference internals, research, Rust-native experimentation | High-throughput production serving | Structured generation workloads | Enterprise deployment, hardware portability |

> Rullur is not trying to be the fastest engine on H100s. It is trying to be the engine where you can read every line, change any layer, and understand exactly what happens between prompt and token. If that matters to you more than peak throughput today, Rullur is worth exploring.

---

## Extending Rullur

Adding a new model architecture takes three phases.

### Phase 1: Decompose

Create a decomposer that breaks the model into micro-ops (sketch):

```rust
// crates/rullur-decomposer/src/your_model.rs
pub struct YourModelDecomposer { metadata: ModelMetadata }

impl YourModelDecomposer {
    pub fn decompose_layer(&self, builder: &mut GraphBuilder, input: TensorId)
        -> Result<TensorId>
    {
        // Use existing micro-ops: Gemm, RmsNorm, RoPE, FlashAttention, Swiglu...
        let normed = builder.add_op(MicroOpType::RmsNorm { eps: 1e-5, hidden_size: 4096 }, ...)?;
        let projected = builder.add_op(MicroOpType::Gemm { m: 1, n: 4096, k: 4096, .. }, ...)?;
        Ok(projected)
    }
}
```

`crates/rullur-decomposer/src/llama.rs` is the reference: it is the most heavily verified decomposer.

### Phase 2: Verify backend coverage

```bash
# Which micro-ops does your decomposer use?
grep -o "MicroOpType::[A-Za-z0-9]*" crates/rullur-decomposer/src/your_model.rs | sort -u

# Which ones does the CPU backend dispatch?
grep -rho "MicroOpType::[A-Za-z0-9]*" crates/rullur-cpu/src/backend/ | sort -u
```

### Phase 3: Validate end-to-end

```bash
cargo test --package rullur-decomposer your_model
cargo test --package rullur-cpu
```

Then serve a real checkpoint and compare its output against a reference implementation. Unit tests passing is necessary but not sufficient: several real bugs (GEMM transpose conventions, RoPE layout, dropped RmsNorm weights) only showed up on real checkpoints. [docs/findings/FAILURE_CATALOG.md](docs/findings/FAILURE_CATALOG.md) collects these lessons.

**Key files when extending:**

| What | Where |
|------|-------|
| Micro-op definitions | `crates/rullur-micro-ops/src/micro_op.rs` |
| CPU backend dispatch | `crates/rullur-cpu/src/backend/mod.rs` |
| CPU op implementations | `crates/rullur-cpu/src/ops/` |
| Reference decomposer | `crates/rullur-decomposer/src/llama.rs` |
| Live weight loading per architecture | `crates/rullur-api/src/model_loader.rs` |
| Full addition guide | [Adding Models](documentation/docs/extending/adding-models.md) |

---

## Testing

```bash
# Run the workspace test suite (rullur-vulkan is excluded from the workspace)
cargo test --workspace

# CPU backend tests only
cargo test --package rullur-cpu

# Benchmarks
cargo bench --package rullur-cpu
```

The workspace has roughly 1,000 test functions, mostly CPU and unit level. About 50 are `#[ignore]`d, mostly because they need a GPU, and skip without hardware. End-to-end GPU validation runs on rented GPUs and is recorded in `docs/progress/runs/`.

---

## Contributing

Contributions are welcome. Good starting points:

- **Verify an architecture** that already has a decomposer: serve a real checkpoint, compare against a reference, and file what you find in `docs/findings/`.
- **Add a model architecture**: see the [Architecture Addition Guide](documentation/docs/extending/adding-models.md).
- **Implement a missing backend op**: unsupported ops fall through to an `UnsupportedOp` error in `crates/rullur-cpu/src/backend/mod.rs`.
- **Test a backend on real hardware** (ROCm, Metal, Vulkan).
- **Improve documentation**: fix errors, add examples, clarify explanations.

---

## Documentation

| Resource | Description |
|----------|-------------|
| [State of the Project](docs/STATE_OF_THE_PROJECT.md) | What is verified, the performance investigation, the gap to vLLM, v1 gates |
| [Quick Start](documentation/docs/getting-started/quick-start.md) | Build, download, run, serve |
| [Architecture Overview](documentation/docs/architecture/index.md) | How the crate layers work together |
| [Micro-Op Pipeline](documentation/docs/architecture/micro-op-pipeline.md) | The core abstraction: models as micro-op graphs |
| [Extending: Adding Models](documentation/docs/extending/adding-models.md) | Step-by-step guide to add a new architecture |
| [Extending: Adding Ops](documentation/docs/extending/adding-backend-ops.md) | Implement a new micro-op in a backend |
| [Micro-Op Reference](documentation/docs/extending/micro-op-reference.md) | Micro-ops with parameters and backend support |
| [Comparison: Rullur vs Others](documentation/docs/comparison/index.md) | Positioning vs vLLM, SGLang, Modular MAX |
| [CLI Reference](documentation/docs/user-guide/cli.md) | All 7 subcommands with flags and examples |
| [Failure Catalog](docs/findings/FAILURE_CATALOG.md) | Every real bug found so far and the lesson behind it |
| [MkDocs sources](documentation/) | Full documentation source (`mkdocs serve` in `documentation/`) |

---

## License

Apache License 2.0. See [LICENSE](LICENSE).

---

## Acknowledgments

Rullur builds on ideas from [llama.cpp](https://github.com/ggml-org/llama.cpp), [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang), and [Modular MAX](https://www.modular.com/max). The micro-op decomposition approach was inspired by MLIR's progressive lowering and traditional compiler IRs.

## Which local-llm.net project should I use?

| If you want to... | Use |
|---|---|
| Run local models today: a production server and in-process bindings, backed by llama.cpp | [mullama](https://github.com/local-llm-net/mullama) |
| Run many model architectures in pure Rust | [unillm](https://github.com/local-llm-net/unillm) |
| Understand GPU serving, with every inference step an inspectable micro-op | [rullur](https://github.com/local-llm-net/rullur) |
| Measure honestly: evaluation methodology and AOT-compiled deployment bundles | [smid](https://github.com/local-llm-net/smid) |
| Run GGUF models from .NET | [llmdot](https://github.com/local-llm-net/llmdot) |
| Run models on-device in a Flutter / mobile app | [llamafu](https://github.com/local-llm-net/llamafu) |
| Use a desktop app to chat with local models and your documents | [clowd](https://github.com/local-llm-net/clowd) |
| Explore an experiment: LLM inference in a bare-metal unikernel | [cllm](https://github.com/local-llm-net/cllm) |
| Learn how LLMs work by building one | [zigllm](https://github.com/local-llm-net/zigllm) |

---

## Part of the local-llm.net stack

**[local-llm.net](https://www.local-llm.net)** builds open-source LLM inference for every language and every device — *LLM inference, everywhere.* This project is one of nine:

| Project | Language | What it does |
|---|---|---|
| [mullama](https://github.com/local-llm-net/mullama) | Python · Node · Go · PHP · Rust · C | Local LLM runtime & server, drop-in Ollama alternative |
| [unillm](https://github.com/local-llm-net/unillm) | Rust | Modular pure-Rust inference runtime, 47 architectures implemented (LLaMA validated with real weights) |
| [llamafu](https://github.com/local-llm-net/llamafu) | Dart / Flutter | On-device inference for mobile apps |
| [llmdot](https://github.com/local-llm-net/llmdot) | C# / .NET | Local GGUF inference for the .NET ecosystem |
| [cllm](https://github.com/local-llm-net/cllm) | C | Bare-metal unikernel — boots and serves HTTP; linking inference in is in progress |
| [zigllm](https://github.com/local-llm-net/zigllm) | Zig | Learn LLMs by building one, from tensors to text |
| [clowd](https://github.com/local-llm-net/clowd) | Rust / Tauri | CPU-first desktop AI assistant with document RAG and MCP tools |
| rullur **(this project)** | Rust | Transparent inference engine, every step an inspectable micro-op |
| [smid](https://github.com/local-llm-net/smid) | Rust | Compile a known LLM deployment into an immutable .smid bundle |

[www.local-llm.net](https://www.local-llm.net) · docs.local-llm.net (coming soon) · [github.com/local-llm-net](https://github.com/local-llm-net)
