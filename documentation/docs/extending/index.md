# Extending Rullur

This section covers how to extend Rullur with new model architectures, backend operations, and quantization schemes.

## Philosophy

Rullur follows two guiding principles for extension work:

1. **Explicit over implicit.** Every micro-op a decomposer emits must have a corresponding implementation in every backend that will execute it. There are no silent fallbacks -- if a backend cannot handle an op, it returns `UnsupportedOp` at runtime. This means you always know exactly what is and is not supported.

2. **Verify before ship.** The architecture addition workflow is designed so that you catch missing ops *before* runtime. Build the support matrix, check the match statement, and run end-to-end tests. A model that decomposes successfully but fails at execution time is a bug in the process, not the code.

## Three Extension Paths

### 1. Add a Model Architecture

This is the most common extension. You write a *decomposer* that breaks a model's forward pass into micro-ops, then verify that backends can execute those ops.

**When to do this:** You want to run a new model family (e.g., a new open-weight release) that does not match any existing decomposer.

**Guide:** [Adding a Model Architecture](adding-models.md)

### 2. Add Backend Operations

Sometimes a new architecture requires micro-ops that do not exist yet, or existing ops that a particular backend has not implemented. This path covers adding op implementations to the CPU, CUDA, Metal, or ROCm backends.

**When to do this:** Your decomposer emits an op and the backend returns `UnsupportedOp`, or you need a GPU-optimized kernel for an op that only has a CPU fallback.

**Guide:** [Adding Backend Operations](adding-backend-ops.md)

### 3. Add Quantization Support

Quantization reduces model memory footprint and can improve throughput. Adding a new quantization scheme means defining new micro-ops for quantized computation and implementing them across backends.

**When to do this:** You want to support a new quantization format (e.g., a new GPTQ variant, GGUF sub-formats, or a novel scheme from a research paper).

**Guide:** [Adding Quantization Support](adding-quantization.md)

## Reference

For a complete catalog of every micro-op in the system -- parameters, descriptions, and which architectures use each one -- see the [Micro-Op Reference](micro-op-reference.md).

## Prerequisites

Before extending Rullur, you should be comfortable with:

- **Rust fundamentals.** Enums, pattern matching, traits, and the module system. The codebase uses `serde` for serialization and `ndarray` for CPU tensor operations.
- **Basic ML concepts.** What attention, normalization, and activation functions do. You do not need to derive backpropagation, but you should understand the forward pass of a transformer.
- **The Rullur crate structure.** The key crates are:
  - `rullur-micro-ops` -- defines `MicroOpType` and `MicroOp`
  - `rullur-decomposer` -- breaks models into micro-op graphs
  - `rullur-cpu` -- reference CPU backend
  - `rullur-model-loader` -- `ModelMetadata` and `ModelArchitecture`
  - `rullur-cuda`, `rullur-metal`, `rullur-rocm` -- GPU backends

If you have not already, read through the LLaMA decomposer at `crates/rullur-decomposer/src/llama.rs` as a concrete example of how a model maps to micro-ops. It is the simplest decomposer in the codebase and serves as the reference implementation.

## Quick Start Decision Tree

```
Do you want to run a new model?
  YES --> Does it use only existing micro-ops?
            YES --> Write a decomposer only (Path 1)
            NO  --> Write a decomposer + new ops (Path 1 + Path 2)
  NO  --> Do you want to add a quantization format?
            YES --> Path 3
            NO  --> Do you want to optimize an existing op for a GPU backend?
                      YES --> Path 2
```

## File Locations at a Glance

| What | Where |
|------|-------|
| Micro-op definitions | `crates/rullur-micro-ops/src/micro_op.rs` |
| CPU backend dispatch | `crates/rullur-cpu/src/backend.rs` |
| CPU op implementations | `crates/rullur-cpu/src/ops.rs` |
| Decomposers | `crates/rullur-decomposer/src/<arch>.rs` |
| Model metadata | `crates/rullur-model-loader/src/metadata.rs` |
| Decomposer registration | `crates/rullur-decomposer/src/lib.rs` |
