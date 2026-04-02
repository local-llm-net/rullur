# Architecture Overview

Rullur is a Rust-native LLM inference engine built around a single organizing
principle: **micro-op decomposition**. Every model -- LLaMA, Mistral, Mixtral,
DeepSeek, Mamba, vision-language models, and dozens more -- is broken into a
flat sequence of roughly 60 primitive operations that are dispatched to
pluggable hardware backends. There is no graph compiler, no intermediate
representation rewriting pass, and no JIT. The result is predictable latency,
transparent profiling, and portable performance across NVIDIA, AMD, Apple
Silicon, Intel, and CPU targets.

## What Makes Rullur Different

Most inference engines fall into one of two camps:

1. **Framework wrappers** (vLLM, TGI) that call into PyTorch or ONNX and
   inherit their scheduling overhead.
2. **Graph compilers** (TVM, XLA, Triton) that spend significant time lowering
   and optimizing a high-level graph before execution begins.

Rullur takes a third path. Instead of compiling a graph, it **decomposes**
each model into a sequence of typed micro-ops at load time and dispatches them
one by one through a signature-based lookup table. Dispatch overhead is under
100 nanoseconds per op. This means:

- Zero compilation latency on cold start.
- Deterministic execution order visible in a single flat list of ops.
- Straightforward profiling: every micro-op carries a `flops` estimate and a
  `hardware_hint`, so you can attribute wall-clock time to individual kernels.
- Backend portability without abstraction tax: the `Backend` trait has ten
  methods, not ten thousand.

## The Four Layers

The 16 crates in the workspace are organized into four layers. Each layer
depends only on layers below it.

### Interface Layer

The entry points that users and services interact with.

| Crate | Purpose |
|-------|---------|
| `rullur-cli` | Unified CLI binary with subcommands: `download`, `run`, `convert`, `info`, `validate`, `benchmark`, `serve` |
| `rullur-api` | OpenAI-compatible HTTP server built on Axum |

### Intelligence Layer

The logic that turns a model description into executable work.

| Crate | Purpose |
|-------|---------|
| `rullur-decomposer` | Per-architecture decomposers that emit `ComputeGraph` objects filled with micro-ops |
| `rullur-executor` | Runs a `ComputeGraph` on a `Backend`, manages KV cache, batching, speculative decoding, LoRA, and structured generation |
| `rullur-compiler` | Memory planning and operator fusion (feeds into the `ZeroAllocExecutor`) |

### Foundation Layer

Shared types, formats, and distributed primitives.

| Crate | Purpose |
|-------|---------|
| `rullur-core` | `Backend` trait, `TensorShape`, `DataType`, `TensorId`, `BufferMap`, error types |
| `rullur-micro-ops` | `MicroOp` struct, `MicroOpType` enum (~60 variants), `MicroOpSignature`, `MicroOpLibrary` |
| `rullur-model-loader` | SafeTensors/GGUF loading, `ModelMetadata`, per-architecture weight-name mappings, tokenizer |
| `rullur-format` | Rullur-native serialization format for fast weight loading |
| `rullur-distributed` | AllReduce, AllGather, ReduceScatter, P2P communication for multi-GPU tensor parallelism |

### Backend Layer

Hardware-specific kernel implementations behind the `Backend` trait.

| Crate | Purpose |
|-------|---------|
| `rullur-cpu` | SIMD-accelerated CPU kernels (AVX2, AVX-512, NEON, fallback) |
| `rullur-cuda` | NVIDIA CUDA backend (Ampere and Hopper), FlashAttention v2, Tensor Cores, Paged Attention |
| `rullur-rocm` | AMD ROCm backend (MI300), HIP kernels, Matrix Cores |
| `rullur-metal` | Apple Metal backend, Metal Performance Shaders, M-series GPU support |
| `rullur-vulkan` | Vulkan compute shaders for cross-platform GPU access |
| `rullur-bench` | Backend-agnostic benchmarking harness |

## Design Decisions

### Why micro-ops instead of a graph compiler?

Graph compilers produce highly optimized fused kernels, but at the cost of
compilation latency (seconds to minutes), non-deterministic scheduling, and
opaque internal representations. For serving workloads where cold-start time
matters and models are loaded once and run millions of times, the compilation
cost is amortized but the debugging cost is not. Micro-ops make every
operation visible, measurable, and replaceable.

### Why per-architecture decomposers?

A generic "torch.nn to graph" converter would need to handle every possible
layer configuration. By writing a dedicated decomposer per architecture
(LLaMA, Mistral, Mixtral, DeepSeek, Mamba, and so on), each decomposer can
emit the exact micro-op sequence that the architecture requires, choose the
right attention variant (FlashAttention vs SlidingWindowAttention vs MLA),
and set accurate FLOP estimates. The decomposer for LLaMA-2 7B emits roughly
16 ops per transformer layer. The decomposer for Mixtral adds MoE routing
ops. The decomposer for Mamba replaces attention entirely with
SelectiveScan. None of these need to go through a generic lowering pass.

### Why multiple backends behind one trait?

The `Backend` trait in `rullur-core` has a deliberately small surface:

```rust
pub trait Backend: Send + Sync {
    fn execute_micro_op(&self, op: &dyn MicroOpTrait, buffers: &BufferMap) -> Result<()>;
    fn allocate_buffer(&self, shape: &TensorShape) -> Result<BufferId>;
    fn free_buffer(&self, buffer_id: BufferId) -> Result<()>;
    fn synchronize(&self) -> Result<()>;
    fn copy_buffer(&self, src: BufferId, dst: BufferId, size: usize) -> Result<()>;
    fn copy_host_to_device(&self, src: &[u8], dst: BufferId) -> Result<()>;
    fn copy_device_to_host(&self, src: BufferId, dst: &mut [u8]) -> Result<()>;
    fn backend_type(&self) -> BackendType;
    fn total_memory(&self) -> usize;
    fn free_memory(&self) -> usize;
}
```

Every backend crate (CUDA, ROCm, Metal, Vulkan, CPU) implements this trait.
The executor does not know which backend it is running on. This means the
same `ComputeGraph` produced by the decomposer runs on any backend without
modification.

## Data Flow

A complete inference pass follows these steps:

1. **Load weights.** The model loader (`rullur-model-loader`) reads
   SafeTensors or GGUF files, extracts `ModelMetadata` (architecture,
   dimensions, hyperparameters), and stores raw weight data in a
   `WeightStore`.

2. **Decompose.** The appropriate decomposer (e.g., `LlamaDecomposer`)
   reads `ModelMetadata` and uses a `GraphBuilder` to emit a
   `ComputeGraph` -- a flat list of `MicroOp` nodes with typed inputs and
   outputs connected by `TensorId` references.

3. **Plan memory.** The compiler (`rullur-compiler`) analyzes the graph to
   produce a `MemoryPlan` that maps every `TensorId` to a pre-allocated
   buffer, enabling the `ZeroAllocExecutor` to run with zero allocations
   during inference.

4. **Execute.** The executor iterates over the `ComputeGraph`'s ops in
   order. For each `MicroOp` it calls `backend.execute_micro_op()`,
   passing a `BufferMap` that resolves `TensorId` values to physical
   `BufferId` handles.

5. **Sample.** After the final layer's output projection, a sampling op
   (`TopPTopKSample`, `GreedySample`, or `BeamSearchSample`) selects the
   next token.

6. **Return.** The selected token is decoded, appended to the KV cache,
   and returned to the caller. For streaming, tokens are yielded through
   a `StreamingGenerator`.

## Key Abstractions

### MicroOp

Defined in `rullur-micro-ops/src/micro_op.rs`. Each micro-op carries:

- `id: MicroOpId` -- unique u64 identifier within the graph.
- `op_type: MicroOpType` -- one of ~60 enum variants (Gemm, FlashAttention, RoPE, Swiglu, ...).
- `inputs: Vec<TensorId>` -- input tensor references.
- `outputs: Vec<TensorId>` -- output tensor references.
- `attributes: MicroOpAttributes` -- key-value bag for extra parameters.
- `hardware_hint: HardwareHint` -- TensorCore, CudaCore, MemoryBound, ComputeBound, or Specialized.
- `flops: u64` -- estimated floating-point operations.
- `fusable: bool` -- whether this op can participate in operator fusion.

### ComputeGraph

Defined in `rullur-decomposer/src/graph.rs`. Contains:

- `ops: Vec<MicroOp>` -- all operations in execution order.
- `tensor_shapes: HashMap<TensorId, TensorShape>` -- shape metadata for every tensor.
- `inputs: Vec<TensorId>` and `outputs: Vec<TensorId>` -- graph boundary tensors.

Built using the `GraphBuilder` API (`alloc_tensor`, `add_op`, `mark_inputs`,
`mark_outputs`, `build`).

### Backend Trait

Defined in `rullur-core/src/backend.rs`. Ten methods, described above.
Every hardware crate provides one or more implementations. The
`BackendType` enum distinguishes `CudaAmpere`, `CudaHopper`, `RocmMI300`,
`XpuPontevecchio`, and `Cpu`.

### ModelMetadata

Defined in `rullur-model-loader/src/metadata.rs`. Captures all
architecture-specific hyperparameters: `num_layers`, `hidden_size`,
`intermediate_size`, `num_heads`, `num_kv_heads`, `vocab_size`,
`max_seq_len`, `rope_theta`, `rms_norm_eps`, plus optional fields for
sliding-window attention, MoE configuration, DeepSeek MLA parameters, and
Mamba SSM dimensions.
