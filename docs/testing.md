# How to help test rullur

You don't need to write code to help rullur. Running it on your own machine and telling us what happened is one of the most useful contributions there is: it shows where rullur works, where it breaks, and how fast it is on hardware we don't have.

## What to run

Install rullur with the [Quick Start](../README.md#quick-start): `cargo build --release --package rullur-cli` (add `--features cuda` on NVIDIA). Then:

1. `rullur download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --output models/tinyllama`
2. `python3 scripts/generate_model_config.py --model-path models/tinyllama --backend cpu > models/tinyllama/rullur_config.toml` (`--backend cuda` on NVIDIA)
3. `rullur serve --config models/tinyllama/rullur_config.toml` and the two curl calls from the README, with `temperature: 0`
4. Say whether the output text is coherent

Write down the tokens/s, peak memory and load time if they're shown, plus every step that didn't work as documented.

## How to report

- **Open a [Test report](https://github.com/local-llm-net/rullur/issues/new?template=test-report.yml)** issue. The form asks for OS, CPU, GPU, RAM, version, model, command, tokens/s, result and logs, and labels it `test-report`.
- Or comment on the **[community test matrix](https://github.com/local-llm-net/rullur/issues/27)** with the same details; it tracks which platforms have been tested.
- If something is clearly a bug (a crash, wrong output, an error message), a bug report with the logs is even better.

Reports that say "it works" are as valuable as failures.

## What we're especially looking for

- Operating systems and CPU architectures that CI doesn't cover (Windows, macOS, ARM64)
- GPU runs (CUDA, Metal, Vulkan, ROCm) next to a CPU-only run on the same machine
- Low-memory machines (8 GB RAM or less)
- Popular models and quantizations not mentioned in the README
- Install friction on a clean machine

Issues labelled [`testing`](https://github.com/local-llm-net/rullur/labels/testing) list specific things to try, and some of them are about writing tests if you'd rather code.
