# Changelog

All notable changes to this project are documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [Unreleased]

### Fixed

- The model converters reject unsupported `--quantize` values before creating
  or replacing any files, and list the accepted options. (Both converters
  currently write unquantized output.)

## [0.1.0] - 2026-12-16

First tagged release. Rullur is pre-v1; see
[docs/STATE_OF_THE_PROJECT.md](docs/STATE_OF_THE_PROJECT.md) for what is
verified.

### Added

- An inference engine that decomposes each model into named micro-ops in an
  inspectable `ComputeGraph`, with one `Backend` trait for CPU, CUDA, ROCm,
  Metal and Vulkan backends.
- Verified end-to-end serving on NVIDIA CUDA for LLaMA-family models
  (TinyLlama-1.1B, SmolLM2-1.7B), Phi-3-mini and Qwen2.5-0.5B.
- An HTTP server with OpenAI- and vLLM-compatible endpoints, `/health`,
  `/metrics` and optional API-key authentication.
- Structured output constraints (regex, and JSON schema with required
  properties and property types).
- A `serving-benchmark` tool for live-server throughput measurements.
- Prebuilt CPU binaries of the `rullur` CLI for Linux (x86_64, aarch64),
  macOS (arm64, x86_64) and Windows x86_64, with `SHA256SUMS.txt` and build
  provenance attestations.

### Fixed

- The API returns 400 instead of 500 for an empty or missing prompt.

[Unreleased]: https://github.com/local-llm-net/rullur/compare/v0.1.0...HEAD
[0.1.0]: https://github.com/local-llm-net/rullur/releases/tag/v0.1.0
