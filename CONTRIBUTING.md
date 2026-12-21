# Contributing to rullur

rullur is an LLM inference engine that breaks every model into named micro-ops, builds them into a compute graph, and runs that graph on a pluggable backend (CPU, CUDA, ROCm, Metal, Vulkan). The host side is Rust and the GPU kernels are CUDA/HIP/Metal sources. It's pre-v1: CUDA is the verified serving path today, but most open issues are CPU-side Rust work you can do on any laptop.

This file covers what is specific to rullur. For claiming issues, the Contributors team, mentorship, security reporting and the code of conduct, see the [org-wide contributing guide](https://github.com/local-llm-net/.github/blob/main/CONTRIBUTING.md).

## Dev setup

You need:

- Rust stable with `rustfmt` and `clippy` (`rustup component add rustfmt clippy`). CI uses the latest stable.
- A C compiler, plus `pkg-config` and the OpenSSL headers on Linux (`libssl-dev` on Debian/Ubuntu). `ubuntu-latest` has these already.
- Python 3, only for the helper scripts in `scripts/` (for example `generate_model_config.py`, which writes the TOML config `rullur serve` needs).
- No GPU and no model file for the build or the test suite. The CUDA, ROCm and Metal crates compile without their toolkits and are excluded from `cargo test`.

```bash
git clone https://github.com/local-llm-net/rullur.git
cd rullur
```

These are the steps of the PR Lane workflow (`.github/workflows/pr.yml`), in the same order. Run them before you push:

```bash
cargo fmt --check --all
cargo clippy --workspace --exclude rullur-metal -- -D warnings
cargo check --workspace --exclude rullur-metal
cargo test --workspace --exclude rullur-cuda --exclude rullur-rocm --exclude rullur-metal
cargo test -p rullur-api --test compat_live_test --no-run
```

All five were run on a fresh clone while writing this guide. The first full run took about 5 minutes on a 24-core machine, most of it compiling `cargo test`; about 900 tests pass and 11 are ignored because they need a GPU. Later runs take seconds to a minute. Expect 20 to 30 minutes from a clean machine, including installing Rust.

To try the engine on a CPU (about 270 MB download):

```bash
cargo build --release -p rullur-cli
./target/release/rullur download HuggingFaceTB/SmolLM2-135M --output models/SmolLM2-135M
./target/release/rullur run --model models/SmolLM2-135M --prompt "Once upon a time" --max-tokens 50
```

`rullur run` is a small standalone CPU reference, not the graph engine. `rullur serve` goes through the full engine. It needs a config from `scripts/generate_model_config.py` (see the README's Quick Start). Serving with `--features cuda` needs an NVIDIA GPU and the CUDA toolkit. Real GPU runs are recorded in `docs/progress/runs/`.

## Code map

| Path | What lives there | Start here if you want to... |
|---|---|---|
| `crates/rullur-core/` | Core types: `Backend` trait, tensors, dtypes, errors, quantization formats | understand the types every other crate shares |
| `crates/rullur-micro-ops/` | `MicroOp` and `MicroOpType` (`src/micro_op.rs`), op signatures and attributes | see the list of operations a graph can contain |
| `crates/rullur-decomposer/` | One decomposer per architecture (`llama.rs`, `phi.rs`, `qwen25.rs`, ...) that turns a model into a `ComputeGraph` | add or fix a model architecture |
| `crates/rullur-model-loader/` | Per-architecture weight loaders, and `src/metadata/` (`ModelMetadata::from_hf_config`) | change how `config.json` and weights are read (#11) |
| `crates/rullur-format/` | The `.rullur` weight format: writer, readers, and the SafeTensors and GGUF converters | work on the file format, conversion or fuzzing (#15, #20) |
| `crates/rullur-cpu/` | CPU backend; `src/backend/mod.rs` dispatches each micro-op to `ops_*.rs` | implement a missing CPU op (#10) |
| `crates/rullur-cuda/`, `rullur-rocm/`, `rullur-metal/`, `rullur-vulkan/` | GPU backends with their `.cu`, `.hip` and Metal kernels | work on a GPU backend (needs that hardware) |
| `crates/rullur-compiler/` | Graph passes: fusion, memory planning, FLOP counting | optimise the graph before execution |
| `crates/rullur-executor/` | Graph executor, KV cache, sampling, batching, the serving engine | change how a graph runs or how requests are scheduled |
| `crates/rullur-api/` | HTTP server (OpenAI- and vLLM-compatible endpoints); `src/engine/` connects it to the executor | work on the API |
| `crates/rullur-cli/` | The `rullur` binary: `download`, `run`, `convert`, `info`, `validate`, `serve` | add a CLI command or test one (#16) |
| `crates/rullur-bench/`, `crates/rullur-distributed/` | Benchmark harness; multi-node scaffolding (not started) | measure performance |
| `scripts/`, `gpuemu/` | Python helpers for configs, GPU runs and progress logs | run or record a GPU experiment |
| `docs/` | `STATE_OF_THE_PROJECT.md` (start here), `findings/`, `guides/`, `roadmap/`, `progress/` | learn what is verified and what is not |
| `documentation/` | MkDocs user docs, including `docs/extending/adding-models.md` | follow the walkthrough for adding a model |

Read `docs/STATE_OF_THE_PROJECT.md` before trusting any claim in older roadmap files. [CLAUDE.md](CLAUDE.md) lists which documents are current and the conventions for findings and progress logs.

## Your first change

These are open, unclaimed code tasks that build and test on a CPU. Comment on the issue to claim it first.

- **#10 The CPU backend's unsupported-op error prints `Discriminant(N)` instead of the op name.** Start at the `_ =>` arm in `crates/rullur-cpu/src/backend/mod.rs` and `MicroOpType` in `crates/rullur-micro-ops/src/micro_op.rs`.
- **#15 `rullur convert --quantize` is silently ignored for SafeTensors input.** Start in `crates/rullur-cli/src/commands/convert.rs` and the TODO in `crates/rullur-format/src/converters/safetensors.rs`.
- **#16 Tests for `rullur validate` and `rullur info`.** Start in `crates/rullur-cli/src/commands/validate.rs`, and write a tiny `.rullur` file with `RullurWriter` from `crates/rullur-format/src/writer.rs`.
- **#11 `from_hf_config` tests for Phi-3-mini and Qwen2.5-0.5B.** Start at `test_from_hf_config_tinyllama` in `crates/rullur-model-loader/src/metadata/mod.rs` and copy its shape, using the published `config.json` values (no weights needed).

The [roadmap board](https://github.com/orgs/local-llm-net/projects/1) has the rest.

## How to test a change

- Run the five PR Lane commands above. Clippy runs with `-D warnings`, so a new warning fails CI.
- While iterating, test one crate, for example `cargo test -p rullur-cpu` or `cargo test -p rullur-cli`.
- Tests that need a GPU are `#[ignore]`d and skip in CI. If you changed GPU code, say which GPU you ran it on, or that you couldn't.
- If your change resolves something in `docs/findings/`, mark that finding **Closed by `<sha>`** in the same PR, as [CLAUDE.md](CLAUDE.md) describes.

## What a good PR looks like

- One issue per PR, linked with `Fixes #N`.
- A description that says what changed, why, and which of the commands above you ran.
- A test that fails before the change and passes after it, when the change is a bug fix.
- No performance or correctness claims without a run to back them. If you ran on a GPU, link or add the run file under `docs/progress/runs/`.
- `cargo fmt` applied, and no unrelated reformatting or dependency bumps.

## Releasing

1. Move the `## [Unreleased]` entries in [CHANGELOG.md](CHANGELOG.md) under a new `## [X.Y.Z] - YYYY-MM-DD` heading and bump the workspace version in `Cargo.toml`.
2. Tag the release commit `vX.Y.Z` and push the tag (`git tag vX.Y.Z && git push origin vX.Y.Z`).
3. The "Release binaries" workflow builds the CLI and creates the GitHub Release; its notes start with that changelog section. If the section is missing, the release job fails and no release is made.

## Everything else

Claiming issues, becoming a member of the Contributors team, mentorship, design discussions and the code of conduct are covered in the [org-wide contributing guide](https://github.com/local-llm-net/.github/blob/main/CONTRIBUTING.md).

Please don't report security problems in a public issue. Use this repository's **Security** tab and choose **Report a vulnerability**.
