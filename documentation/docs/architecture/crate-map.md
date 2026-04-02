# Crate Map

Rullur is a workspace of 16 crates organized into four layers. This document
maps every crate, its purpose, its key types, and how data flows between them.

## Overview Table

| Crate | Layer | Purpose |
|-------|-------|---------|
| `rullur-cli` | Interface | Unified CLI: download, run, convert, info, validate, benchmark, serve |
| `rullur-api` | Interface | OpenAI-compatible HTTP/REST server (Axum-based) |
| `rullur-decomposer` | Intelligence | Per-architecture model decomposers that emit `ComputeGraph` |
| `rullur-executor` | Intelligence | Graph execution, KV cache, batching, speculative decoding, LoRA, streaming |
| `rullur-compiler` | Intelligence | Memory planning (`MemoryPlan`) and operator fusion |
| `rullur-core` | Foundation | `Backend` trait, `TensorShape`, `DataType`, `TensorId`, error types |
| `rullur-micro-ops` | Foundation | `MicroOp`, `MicroOpType` (~60 variants), `MicroOpSignature`, `MicroOpLibrary` |
| `rullur-model-loader` | Foundation | SafeTensors/GGUF loading, `ModelMetadata`, weight-name mappings, tokenizer |
| `rullur-format` | Foundation | Rullur-native binary format for fast weight serialization |
| `rullur-distributed` | Foundation | Multi-GPU communication: AllReduce, AllGather, ReduceScatter, P2P |
| `rullur-cpu` | Backend | SIMD CPU kernels (AVX2, AVX-512, NEON, scalar fallback) |
| `rullur-cuda` | Backend | NVIDIA CUDA: FlashAttention v2, Tensor Cores, Paged Attention, AWQ/GPTQ |
| `rullur-rocm` | Backend | AMD ROCm: HIP kernels, Matrix Cores (MI300) |
| `rullur-metal` | Backend | Apple Metal: MSL shaders, Metal Performance Shaders (M-series) |
| `rullur-vulkan` | Backend | Vulkan compute shaders for cross-platform GPU |
| `rullur-bench` | Backend | Backend-agnostic benchmarking harness |

## Dependency Diagram

The following shows which crates depend on which. Arrows point from
dependent to dependency.

```
                    +-----------+     +-----------+
                    | rullur-cli|     | rullur-api|
                    +-----+-----+     +-----+-----+
                          |                 |
               Interface  |                 |
              ============|=================|==============
               Intelligence|                |
                          v                 v
                    +-----------+     +-----------+
                    | rullur-   |     | rullur-   |
                    | executor  |<----| compiler  |
                    +-----+-----+     +-----------+
                          |
                          v
                    +-----------+
                    | rullur-   |
                    | decomposer|
                    +-----+-----+
                          |
               Intelligence|
              ============|========================================
               Foundation  |
                          v
    +-----------+   +-----------+   +-----------+   +-----------+
    | rullur-   |   | rullur-   |   | rullur-   |   | rullur-   |
    | micro-ops |   | model-    |   | format    |   |distributed|
    +-----+-----+   | loader    |   +-----------+   +-----------+
          |         +-----+-----+
          |               |
          v               v
        +-------------------+
        |    rullur-core    |
        +-------------------+
               Foundation
              ========================================
               Backend
        +-------+  +-------+  +-------+  +-------+  +-------+  +-------+
        |  cpu  |  | cuda  |  | rocm  |  | metal |  |vulkan |  | bench |
        +-------+  +-------+  +-------+  +-------+  +-------+  +-------+
```

All backend crates depend on `rullur-core` for the `Backend` trait.
The `rullur-micro-ops` crate depends on `rullur-core` for `TensorId`,
`MicroOpId`, `DataType`, and `BackendType`. The `rullur-decomposer` crate
depends on both `rullur-core` and `rullur-micro-ops` (for `MicroOpType`)
and on `rullur-model-loader` (for `ModelMetadata`).

## Layer-by-Layer Walkthrough

### Interface Layer

**rullur-cli** provides the `rullur` binary. Subcommands:

- `download` -- fetch model weights from Hugging Face Hub
- `run` -- interactive text generation
- `convert` -- convert between weight formats (SafeTensors, GGUF, Rullur native)
- `info` -- print model metadata and architecture details
- `validate` -- check weight integrity
- `benchmark` -- run throughput and latency benchmarks
- `serve` -- start the HTTP server

**rullur-api** exposes an OpenAI-compatible REST API built on Axum. It wraps
the `ServingEngine` from `rullur-executor` and handles request routing,
streaming SSE responses, and CORS.

### Intelligence Layer

**rullur-decomposer** contains one decomposer per supported architecture.
Each decomposer (e.g., `LlamaDecomposer`, `MistralDecomposer`,
`DeepSeekDecomposer`, `MambaDecomposer`) takes a `ModelMetadata` and uses a
`GraphBuilder` to emit a `ComputeGraph`. Key types:

- `GraphBuilder` -- allocates tensor IDs, adds ops, marks inputs/outputs,
  validates and builds the final graph.
- `ComputeGraph` -- the output: a `Vec<MicroOp>` plus a
  `HashMap<TensorId, TensorShape>` for tensor metadata.
- Per-architecture weight structs (e.g., `TransformerLayerWeights`,
  `MixtralLayerWeights`, `DeepSeekLayerWeights`).

The decomposer crate currently supports 30+ architectures including LLaMA,
LLaMA-3, Mistral, Mixtral, Phi, Gemma, Qwen, DeepSeek, Command-R, Falcon,
BLOOM, GPT-NeoX, GPT-J, MPT, StarCoder, ChatGLM, DBRX, Yi, CodeLlama,
Aquila, Baichuan, InternLM, StableLM, Mamba, Mamba-2, ViT, LLaVA,
InternVL, Phi-3 Vision, Qwen2-VL, and embedding models (E5-Mistral,
GTE-Qwen, BGE).

**rullur-executor** runs a `ComputeGraph` on a `Backend`. Key types:

- `Executor` -- basic graph executor: allocates buffers, iterates ops,
  calls `backend.execute_micro_op()`.
- `ZeroAllocExecutor` -- pre-allocates all buffers from a `MemoryPlan`,
  achieving zero allocations during inference.
- `KVCache` / `PagedKVCache` -- key-value cache for autoregressive
  generation.
- `DynamicBatcher` / `ContinuousBatcher` -- request batching for serving.
- `SpeculativeGenerator` -- speculative decoding with draft models.
- `LoRAManager` -- hot-swappable LoRA adapter management.
- `StreamingGenerator` -- token-by-token streaming output.
- `ServingEngine` -- production-ready serving with batching, scheduling,
  and paged attention.
- `TextGenerator` / `BatchedTextGenerator` -- high-level generation APIs.
- `StructuredGenerator` -- constrained generation (JSON, regex, grammar).

**rullur-compiler** analyzes a `ComputeGraph` and produces a `MemoryPlan`
that maps each `TensorId` to a reusable buffer slot. It also identifies
fusion opportunities and replaces op sequences with fused variants.

### Foundation Layer

**rullur-core** defines the types that every other crate depends on:

- `Backend` trait -- 10 methods for executing micro-ops, allocating buffers,
  and transferring data.
- `BackendType` -- `CudaAmpere`, `CudaHopper`, `RocmMI300`,
  `XpuPontevecchio`, `Cpu`.
- `TensorShape` -- dims, dtype, layout, plus dimension bucketing for
  dispatch cache efficiency.
- `DataType` -- F32, F16, BF16, INT8, INT4, NF4, FP8E4M3, FP8E5M2.
- `TensorId`, `BufferId`, `BufferMap`, `MicroOpId` -- handle types.
- Quantization utilities: INT4/INT8/NF4/FP8 quantize and dequantize
  functions, GPTQ and AWQ support.

**rullur-micro-ops** defines the micro-op abstraction:

- `MicroOp` -- the struct (id, op_type, inputs, outputs, attributes,
  hardware_hint, flops, fusable).
- `MicroOpType` -- the ~60-variant enum.
- `MicroOpSignature` -- op type + shapes + backend + dtype, used as a
  dispatch key.
- `MicroOpLibrary` -- concurrent registry mapping signatures to kernel
  implementations with priority-based selection and a lock-free perf cache.
- `MicroOpAttributes` -- flexible key-value attribute bag.
- `HardwareHint` -- TensorCore, CudaCore, MemoryBound, ComputeBound,
  Specialized.

**rullur-model-loader** handles weight I/O:

- `ModelMetadata` -- architecture hyperparameters (layers, dimensions,
  heads, vocab, RoPE config, MoE config, Mamba config).
- `SafeTensorsLoader` -- reads SafeTensors files via memory-mapped I/O.
- `WeightStore` -- in-memory weight storage.
- Per-architecture weight-name mappings (e.g., `LlamaWeightNames`,
  `MistralWeightNames`) that translate HuggingFace tensor names to Rullur
  internal names.
- `LlamaTokenizer` -- tokenizer integration.
- `QuantizationConfig` / `QuantizedWeights` -- weight quantization pipeline.

**rullur-format** defines Rullur's native binary format for weights,
optimized for fast memory-mapped loading.

**rullur-distributed** provides multi-GPU communication primitives that
map to the communication micro-ops (AllReduce, AllGather, ReduceScatter,
P2PSend, P2PRecv).

### Backend Layer

**rullur-cpu** implements the `Backend` trait using SIMD intrinsics.
Supports AVX2, AVX-512, ARM NEON, and a scalar fallback. Feature-gated:
the SIMD paths are selected at compile time based on target features.

**rullur-cuda** implements the `Backend` trait for NVIDIA GPUs. Includes
FlashAttention v2 kernels, Tensor Core GEMM wrappers, Paged Attention for
the KV cache, and AWQ/GPTQ dequantization kernels. Feature-gated behind
the `cuda` feature flag; FFI bindings in `src/ffi.rs`.

**rullur-rocm** implements the `Backend` trait for AMD GPUs via HIP.
Includes Matrix Core GEMM and ROCm-specific memory management. Feature-gated
behind the `rocm` feature flag.

**rullur-metal** implements the `Backend` trait for Apple Silicon using
Metal compute shaders and Metal Performance Shaders. Gated behind
`#[cfg(target_os = "macos")]` in the build script.

**rullur-vulkan** implements the `Backend` trait using Vulkan compute
shaders for cross-platform GPU access on systems without CUDA or Metal.

**rullur-bench** provides a backend-agnostic benchmarking framework for
measuring kernel throughput, latency, and memory bandwidth across all
backends.

## Data Flow Example

Trace a single prompt through all crates from input to output:

```
User types: "Hello, world"
        |
        v
[rullur-cli or rullur-api]    Accept input, tokenize
        |
        v
[rullur-model-loader]         ModelMetadata + WeightStore loaded from SafeTensors
        |
        v
[rullur-decomposer]           LlamaDecomposer builds ComputeGraph (~520 micro-ops)
        |
        v
[rullur-compiler]             MemoryPlan: maps TensorIds to reusable buffer slots
        |
        v
[rullur-executor]             ZeroAllocExecutor pre-allocates buffers
        |
        v
[rullur-micro-ops]            MicroOpLibrary resolves each op to a KernelExecutor
        |
        v
[rullur-core Backend trait]   backend.execute_micro_op() called ~520 times
        |
        v
[rullur-cuda / metal / ...]   Actual GPU kernels execute
        |
        v
[rullur-executor]             Sampling op selects next token, updates KV cache
        |
        v
[rullur-cli or rullur-api]    Decode token, stream to user
```

Each autoregressive step after the first (prefill) re-executes the graph
with a single-token input, reusing the KV cache. The `ComputeGraph` is
built once and executed repeatedly.
