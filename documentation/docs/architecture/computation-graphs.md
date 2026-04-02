# Computation Graphs

This document explains how Rullur represents, builds, schedules, and
executes computation graphs -- the data structure that sits between the
decomposer and the backend.

## What Is a Computation Graph?

In Rullur, a **computation graph** is a flat, ordered list of micro-ops
with named tensor inputs and outputs. Unlike the DAGs used by PyTorch or
TensorFlow, Rullur's `ComputeGraph` has no explicit edges. Dependencies
are implicit: if op B reads a `TensorId` that op A writes, then B depends
on A. Because ops are stored in execution order, the executor can iterate
the list linearly without topological sorting.

The `ComputeGraph` struct is defined in `crates/rullur-decomposer/src/graph.rs`:

```rust
pub struct ComputeGraph {
    /// All micro-ops in execution order
    pub ops: Vec<MicroOp>,

    /// Tensor shapes for every tensor in the graph
    pub tensor_shapes: HashMap<TensorId, TensorShape>,

    /// Input tensor IDs (graph boundary)
    pub inputs: Vec<TensorId>,

    /// Output tensor IDs (graph boundary)
    pub outputs: Vec<TensorId>,
}
```

The graph answers three questions:

1. **What operations?** The `ops` vector lists every `MicroOp` in order.
2. **What shapes?** The `tensor_shapes` map provides the `TensorShape`
   (dimensions, dtype, layout) for every tensor referenced by any op.
3. **What are the boundaries?** The `inputs` and `outputs` vectors
   identify the tensors that the caller must provide (weights, token
   embeddings) and the tensors that the caller will read (logits,
   embeddings).

## GraphBuilder API

Decomposers construct computation graphs using the `GraphBuilder`:

```rust
pub struct GraphBuilder {
    graph: ComputeGraph,
    next_op_id: u64,
    next_tensor_id: u64,
}
```

### alloc_tensor

```rust
pub fn alloc_tensor(&mut self, shape: TensorShape) -> TensorId
```

Allocates a new `TensorId` and records its shape in the graph's
`tensor_shapes` map. This does not allocate physical memory -- that
happens later in the executor. The returned `TensorId` is an opaque u64
handle used to wire ops together.

### add_op

```rust
pub fn add_op(
    &mut self,
    op_type: MicroOpType,
    inputs: Vec<TensorId>,
    outputs: Vec<TensorId>,
    flops: u64,
) -> Result<TensorId>
```

Appends a `MicroOp` to the graph. The builder:

- Assigns a monotonically increasing `op_id`.
- Infers a `HardwareHint` from the op type (e.g., `Gemm` and
  `FlashAttention` get `TensorCore`; most others get `ComputeBound`).
- Constructs the `MicroOp` with the provided inputs, outputs, and FLOP
  estimate.
- Returns the first output `TensorId` for convenient chaining.

### mark_inputs / mark_outputs

```rust
pub fn mark_inputs(&mut self, inputs: Vec<TensorId>);
pub fn mark_outputs(&mut self, outputs: Vec<TensorId>);
```

Designate which tensors are the graph's external inputs (weight tensors,
token embedding tensors) and external outputs (logits, hidden states).

### build

```rust
pub fn build(self) -> Result<ComputeGraph>
```

Validates the graph and returns it. Validation checks that every
`TensorId` referenced by any op's inputs or outputs has a corresponding
entry in `tensor_shapes`. If a tensor is referenced but never allocated,
the build fails with a `DecompositionError`.

## Tensor Allocation

### TensorId

A `TensorId` is a `Copy` newtype around `u64`:

```rust
pub struct TensorId(pub u64);
```

It serves as a handle that connects ops to tensors. `TensorId` values are
local to a single `ComputeGraph` -- they have no meaning outside the graph
that created them. The `GraphBuilder` assigns IDs sequentially starting
from 0, so the first tensor allocated is `TensorId(0)`, the second is
`TensorId(1)`, and so on. There are also sentinel constructors:

- `TensorId::input()` -- `u64::MAX - 1`
- `TensorId::output()` -- `u64::MAX`
- `TensorId::activation(layer, name)` -- hash-based ID for named
  activations.

### TensorShape

Every tensor has a `TensorShape` that captures:

- `dims: Vec<usize>` -- e.g., `[batch_size, seq_len, hidden_size]`
- `dtype: DataType` -- F32, F16, BF16, INT8, INT4, NF4, FP8E4M3, FP8E5M2
- `layout: TensorLayout` -- RowMajor, ColumnMajor, TensorCoreOptimized,
  or Packed

The shape is used at two points: by the executor to allocate physical
buffers of the right size, and by the micro-op dispatch system to build
signatures for kernel lookup (with dimension bucketing for cache
efficiency).

### Data Types

Rullur supports eight data types:

| Type | Size | Notes |
|------|------|-------|
| F32 | 4 bytes | Default precision |
| F16 | 2 bytes | Standard half precision |
| BF16 | 2 bytes | Brain float, wider dynamic range |
| INT8 | 1 byte | Symmetric/asymmetric quantization |
| INT4 | 0.5 bytes | Packed (two values per byte) |
| NF4 | 0.5 bytes | NormalFloat 4-bit (QLoRA-style) |
| FP8E4M3 | 1 byte | Higher precision FP8 |
| FP8E5M2 | 1 byte | Wider range FP8 |

## Scheduling

### Operation Ordering

Ops in a `ComputeGraph` are stored in a `Vec<MicroOp>` in the order they
should execute. The decomposer is responsible for emitting ops in a valid
topological order -- that is, every op's input tensors must be produced by
an earlier op (or be a graph input). The `GraphBuilder` does not reorder
ops; it appends them in the order `add_op` is called.

This explicit ordering has two benefits:

1. The executor can iterate the vector linearly with no scheduling overhead.
2. The execution order is deterministic and visible for debugging.

### Dependency Tracking

Dependencies are implicit, encoded by shared `TensorId` values. If op 5
writes `TensorId(42)` as an output and op 8 reads `TensorId(42)` as an
input, then op 8 depends on op 5. The `rullur-compiler` crate can analyze
these data dependencies to:

- Identify which tensors are "live" at each point (for memory planning).
- Find ops that could theoretically execute in parallel (for future
  multi-stream backends).
- Detect fusion candidates (adjacent ops with sole-consumer intermediate
  tensors).

### Memory Planning

The `rullur-compiler` crate's `MemoryPlan` assigns each `TensorId` to a
physical buffer slot. Tensors whose lifetimes do not overlap can share the
same buffer slot, reducing peak memory. The `ZeroAllocExecutor` uses this
plan to pre-allocate all buffers before the first inference pass, achieving
zero allocations during execution.

## Backend Dispatch

When the `Executor` processes a `ComputeGraph`, it follows this sequence
for each micro-op:

1. **Resolve buffers.** Build a `BufferMap` (`HashMap<TensorId, BufferId>`)
   from the executor's allocation table.

2. **Call the backend.** Invoke `backend.execute_micro_op(op, &buffer_map)`.
   The backend receives the op as a `&dyn MicroOpTrait` trait object.

3. **Downcast and dispatch.** Inside the backend implementation, the op is
   downcast to a concrete `MicroOp` using `op.as_any().downcast_ref()`.
   The backend then matches on the `MicroOpType` variant to select the
   appropriate kernel.

4. **Execute kernel.** The kernel reads from input buffers and writes to
   output buffers identified by the `BufferMap`.

5. **Continue.** The executor moves to the next op. After all ops complete,
   it calls `backend.synchronize()` to ensure all asynchronous work has
   finished.

The `Executor` itself is backend-agnostic. It holds an `Arc<dyn Backend>`
and never inspects which backend it is using:

```rust
pub struct Executor {
    backend: Arc<dyn Backend>,
    buffers: RwLock<HashMap<TensorId, BufferId>>,
}
```

## LLaMA Example: Step-by-Step Graph Construction

The following walkthrough shows how `LlamaDecomposer` builds a
`ComputeGraph` for one transformer layer. All code paths are from
`crates/rullur-decomposer/src/llama.rs`.

### Setup

```rust
let metadata = ModelMetadata::llama2_7b();
let decomposer = LlamaDecomposer::new(metadata);
let mut builder = GraphBuilder::new();
```

### Step 1: Pre-attention RmsNorm

```rust
// Allocate output tensor for normalized hidden states
let norm1 = builder.alloc_tensor(TensorShape::new(
    vec![batch, seq, hidden], DataType::F32,
));

builder.add_op(
    MicroOpType::RmsNorm { eps: 1e-5, hidden_size: 4096 },
    vec![input],
    vec![norm1],
    flops,
)?;

// Scale by norm weight (element-wise multiply)
let norm1_scaled = builder.alloc_tensor(/* ... */);
builder.add_op(
    MicroOpType::ElementwiseBinary { op: BinaryOp::Mul },
    vec![norm1, attn_norm_weight],
    vec![norm1_scaled],
    flops,
)?;
```

### Step 2: Q, K, V Projections

Three `Gemm` ops project the normalized input into query, key, and value
spaces:

```rust
builder.add_op(
    MicroOpType::Gemm {
        trans_a: false, trans_b: false,
        m: batch * seq, n: hidden, k: hidden,
        alpha: 1.0, beta: 0.0,
    },
    vec![norm1_scaled, q_weight],
    vec![q_proj],
    2 * batch * seq * hidden * hidden,
)?;
// Similarly for k_proj and v_proj
```

For GQA models (where `num_kv_heads < num_heads`), the K and V projections
use a smaller output dimension (`num_kv_heads * head_dim`).

### Step 3: Rotary Position Embeddings

A single `RoPE` op applies rotary embeddings to both Q and K:

```rust
builder.add_op(
    MicroOpType::RoPE {
        theta: 10000.0,
        max_seq_len: 4096,
        rotary_dim: 128,
    },
    vec![q_proj, k_proj],
    vec![q_rope, k_rope],
    flops,
)?;
```

### Step 4: FlashAttention

One `FlashAttention` op computes the full attention output:

```rust
builder.add_op(
    MicroOpType::FlashAttention {
        num_heads: 32,
        head_dim: 128,
        seq_len: seq,
        causal: true,
    },
    vec![q_rope, k_rope, v_proj],
    vec![attn_output],
    4 * batch * num_heads * seq * seq * head_dim,
)?;
```

### Step 5: Output Projection + Residual

A `Gemm` for the output projection, then an `ElementwiseBinary(Add)` for
the residual connection:

```rust
builder.add_op(
    MicroOpType::Gemm { /* ... */ },
    vec![attn_output, o_weight],
    vec![o_proj],
    flops,
)?;

builder.add_op(
    MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
    vec![input, o_proj],
    vec![residual1],
    flops,
)?;
```

### Step 6: Pre-MLP RmsNorm

Same pattern as Step 1, applied to `residual1`.

### Step 7: MLP (Gate + Up + SwiGLU + Down)

```rust
// Gate projection
builder.add_op(
    MicroOpType::Gemm { /* m, n=intermediate, k=hidden */ },
    vec![norm2_scaled, gate_weight],
    vec![gate],
    flops,
)?;

// Up projection
builder.add_op(
    MicroOpType::Gemm { /* m, n=intermediate, k=hidden */ },
    vec![norm2_scaled, up_weight],
    vec![up],
    flops,
)?;

// SwiGLU activation
builder.add_op(
    MicroOpType::Swiglu,
    vec![gate, up],
    vec![activated],
    flops,
)?;

// Down projection
builder.add_op(
    MicroOpType::Gemm { /* m, n=hidden, k=intermediate */ },
    vec![activated, down_weight],
    vec![down],
    flops,
)?;
```

### Step 8: Final Residual

```rust
builder.add_op(
    MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
    vec![residual1, down],
    vec![output],
    flops,
)?;
```

### Result

The builder now contains 16 ops for one layer. For a 32-layer model, the
decomposer repeats this sequence 32 times (with different weight tensors),
adds an embedding lookup at the start and a final norm + output projection
at the end, then calls `builder.build()` to validate and finalize the graph.

The resulting `ComputeGraph` is roughly 520 ops with approximately 400
allocated tensors. The compiler's `MemoryPlan` typically reduces this to
around 50 reusable buffer slots by exploiting non-overlapping tensor
lifetimes.
