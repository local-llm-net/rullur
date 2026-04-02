# The Micro-Op Pipeline

This document explains how Rullur turns model architectures into executable
work through micro-op decomposition, the central abstraction of the engine.

## What Are Micro-Ops?

A **micro-op** is the smallest unit of compute that Rullur dispatches to a
hardware backend. Every model -- regardless of architecture -- is decomposed
into a flat sequence of micro-ops before execution begins. There is no
intermediate graph representation that gets lowered or optimized: the
micro-op sequence *is* the execution plan.

Each micro-op is a `MicroOp` struct defined in
`crates/rullur-micro-ops/src/micro_op.rs`:

```rust
pub struct MicroOp {
    pub id: MicroOpId,                  // Unique u64 identifier
    pub op_type: MicroOpType,           // Which operation (Gemm, RoPE, Swiglu, ...)
    pub inputs: Vec<TensorId>,          // Input tensor references
    pub outputs: Vec<TensorId>,         // Output tensor references
    pub attributes: MicroOpAttributes,  // Key-value bag for extra parameters
    pub hardware_hint: HardwareHint,    // TensorCore | CudaCore | MemoryBound | ComputeBound | Specialized
    pub flops: u64,                     // Estimated FLOPs for profiling
    pub fusable: bool,                  // Can this op be fused with neighbors?
}
```

The `MicroOpType` enum has roughly 60 variants organized into categories.
Each variant carries its own typed parameters inline -- no need to fish
values out of a generic attribute map for the hot path.

## Why Micro-Ops?

### vs. PyTorch native ops

PyTorch dispatches through Python, the autograd engine, and a dynamic
dispatch layer before reaching a kernel. Each hop adds microseconds. Rullur
micro-ops are Rust structs dispatched through a pre-built lookup table.
There is no Python, no autograd, and no dynamic dispatch beyond a single
`dyn Backend` trait call.

### vs. graph compilers (TVM, XLA, Triton)

Graph compilers convert a high-level graph into an optimized kernel through
multiple lowering passes, tiling decisions, and code generation. This
produces excellent peak throughput but introduces compilation latency
(seconds to minutes per new shape), non-deterministic scheduling, and opaque
internals. Rullur skips compilation entirely. The decomposer emits
micro-ops at model load time with zero compilation overhead, and each op
maps directly to a pre-registered kernel.

### Dispatch overhead

The `MicroOpLibrary` stores implementations in a `DashMap` keyed by
`MicroOpSignature`. On the hot path, the library computes a hash of the
signature (op type discriminant + backend + dtype + bucketed shapes), checks
a lock-free performance cache, and returns a `KernelExecutor` function
pointer. Measured dispatch overhead is under 100 nanoseconds per op.

## All Micro-Op Categories

The complete `MicroOpType` enum, organized by category:

### Compute

| Op | Description |
|----|-------------|
| `Gemm` | General matrix multiply: C = alpha * A @ B + beta * C |
| `GemmInt4` | INT4 quantized GEMM with group-wise scales |
| `Attention` | Standard multi-head attention (short sequences) |
| `FlashAttention` | FlashAttention v2 (IO-aware, tiled, causal optional) |
| `RingAttention` | Distributed attention for very long sequences across GPUs |
| `SlidingWindowAttention` | Mistral-style local attention with configurable window |
| `MLA` | Multi-head Latent Attention (DeepSeek-V2/V3), compresses KV cache |
| `ViTAttention` | Vision Transformer attention (non-causal, patch sequences) |
| `FusedQKVProj` | Single weight matrix for Q, K, V (Falcon, BLOOM, GPT-NeoX) |
| `FusedQKVAttention` | Fused QKV split + attention with optional ALiBi |

### Fused Ops

| Op | Description |
|----|-------------|
| `FusedRmsNormGemm` | RmsNorm + GEMM in one kernel (expected 1.7x speedup) |
| `FusedElementwiseChain` | Chain of elementwise binary ops in a single pass |
| `FusedGemmGemm` | Two consecutive GEMMs: C = (A @ B) @ D (expected 1.3x speedup) |

### Activation

| Op | Description |
|----|-------------|
| `Swiglu` | SwiGLU: swish(gate) * up (LLaMA, Mistral, Qwen) |
| `Geglu` | GeGLU: gelu(gate) * up (Gemma) |
| `Gelu` | Gaussian Error Linear Unit |
| `Relu` | Rectified Linear Unit |
| `Silu` | SiLU / Swish activation |

### Elementwise

| Op | Description |
|----|-------------|
| `ElementwiseBinary` | Add, Sub, Mul, or Div between tensors |
| `BiasAdd` | Broadcast bias across batch and sequence dimensions |

### Normalization

| Op | Description |
|----|-------------|
| `RmsNorm` | Root Mean Square normalization (LLaMA-family) |
| `LayerNorm` | Layer normalization (GPT-family, BLOOM) |

### Positional Encoding

| Op | Description |
|----|-------------|
| `RoPE` | Rotary Position Embedding (standard) |
| `ALiBi` | Attention with Linear Biases (BLOOM, MPT) |
| `PartialRoPE` | Partial rotation (GPT-NeoX), only a fraction of dims rotated |
| `DynamicNTKRoPE` | NTK-aware scaling for extended context (InternLM) |

### Embedding

| Op | Description |
|----|-------------|
| `EmbeddingLookup` | Token IDs to embedding vectors |

### Pooling (Embedding Models)

| Op | Description |
|----|-------------|
| `MeanPooling` | Average over sequence dimension (sentence embeddings) |
| `CLSPooling` | Extract CLS token (BERT-style) |
| `LastTokenPooling` | Extract last non-padding token (decoder-only embeddings) |
| `L2Normalize` | Normalize to unit length |
| `MatryoshkaSlice` | Truncate embeddings to smaller target dimension |

### Tensor Manipulation

| Op | Description |
|----|-------------|
| `Im2Col` | Reshape image patches for efficient convolution |
| `Concat` | Concatenate tensors along an axis |
| `Split` | Split tensor along an axis |
| `Reshape` | Change tensor view without data movement |
| `Transpose` | Permute tensor dimensions |

### Communication (Multi-GPU)

| Op | Description |
|----|-------------|
| `AllReduce` | Reduce across GPUs (Sum, Product, Max, Min) |
| `AllGather` | Gather full tensor from all GPUs |
| `ReduceScatter` | Reduce + scatter across GPUs |
| `P2PSend` | Point-to-point send to a target rank |
| `P2PRecv` | Point-to-point receive from a source rank |

### Mixture of Experts (MoE)

| Op | Description |
|----|-------------|
| `MoeRouting` | Route tokens to top-k experts |
| `ConditionalExpertCompute` | Execute a single expert's FFN |
| `MoeCombine` | Weighted combination of expert outputs |
| `DeepSeekMoeRouting` | Fine-grained routing with shared experts (DeepSeek-V2/V3) |
| `SharedExpertCompute` | Always-active shared experts (DeepSeek) |

### LoRA

| Op | Description |
|----|-------------|
| `FusedLoraGemm` | GEMM with low-rank adapter: y = x @ W + scale * (x @ A) @ B |

### Sampling

| Op | Description |
|----|-------------|
| `TopPTopKSample` | Combined top-p (nucleus) and top-k sampling with temperature |
| `GreedySample` | Argmax sampling |
| `BeamSearchSample` | Beam search with configurable beam width |

### Quantization

| Op | Description |
|----|-------------|
| `Quantize` | FP32 to INT8/INT4 |
| `Dequantize` | INT8/INT4 to FP32 |
| `GemmInt8` | INT8 quantized GEMM with scales |
| `Fp8Quantize` | FP32/FP16/BF16 to FP8 (E4M3 or E5M2) with block-wise scaling |
| `Fp8Dequantize` | FP8 to FP32 |
| `GemmFp8` | FP8 GEMM with block-wise scaling |
| `AwqDequantize` | AWQ group-wise dequantization (INT4 packed) |
| `AwqGemm` | Fused AWQ dequantize + GEMM |

### Vision

| Op | Description |
|----|-------------|
| `PatchEmbed` | Image to patch embeddings (ViT-style) |
| `Conv2d` | 2D convolution for hybrid vision models |

### Audio

| Op | Description |
|----|-------------|
| `MelSpectrogram` | Waveform to mel-spectrogram (Whisper-style) |
| `Conv1d` | 1D convolution for audio processing |

### Multimodal

| Op | Description |
|----|-------------|
| `PerceiverResampler` | Cross-attention resampler (Flamingo-style) for reducing vision/audio tokens |

### State-Space Models (Mamba)

| Op | Description |
|----|-------------|
| `SelectiveScan` | Mamba-1 core: input-dependent state transitions |
| `SSMDiscretize` | Continuous-to-discrete SSM parameter conversion (ZOH) |
| `CausalConv1D` | Short causal convolution before SSM |
| `MambaGate` | Final gating: output = ssm_output * silu(z) |
| `SSD` | Structured State-Space Duality (Mamba-2 core) with head parallelism |
| `ChunkedScan` | GPU-efficient chunked parallel scan (Mamba-2) |

## A LLaMA Layer in Micro-Ops

A single LLaMA-2 transformer layer decomposes into the following micro-op
sequence. This is the actual trace from `LlamaDecomposer::decompose_transformer_layer`:

```
 #  MicroOpType              Inputs              Outputs          Notes
 ── ─────────────────────── ──────────────────── ──────────────── ─────────────
 0  RmsNorm                  x                   norm1            Pre-attention norm
 1  ElementwiseBinary(Mul)   norm1, attn_norm_w  norm1_scaled     Scale by weight
 2  Gemm                     norm1_scaled, W_q   q_proj           Q projection
 3  Gemm                     norm1_scaled, W_k   k_proj           K projection
 4  Gemm                     norm1_scaled, W_v   v_proj           V projection
 5  RoPE                     q_proj, k_proj      q_rope, k_rope   Rotary embeddings
 6  FlashAttention           q_rope, k_rope,     attn_out         Causal attention
                             v_proj
 7  Gemm                     attn_out, W_o       o_proj           Output projection
 8  ElementwiseBinary(Add)   x, o_proj           residual1        Residual connection
 9  RmsNorm                  residual1           norm2            Pre-MLP norm
10  ElementwiseBinary(Mul)   norm2, mlp_norm_w   norm2_scaled     Scale by weight
11  Gemm                     norm2_scaled, W_g   gate             Gate projection
12  Gemm                     norm2_scaled, W_u   up               Up projection
13  Swiglu                   gate, up            activated        SwiGLU activation
14  Gemm                     activated, W_d      down             Down projection
15  ElementwiseBinary(Add)   residual1, down     output           Residual connection
```

That is **16 micro-ops per layer**. For a 32-layer LLaMA-2 7B model, the
full `ComputeGraph` contains roughly 512 micro-ops (plus embedding lookup
at the start and a final norm + output projection at the end).

The attention sub-block alone is 6 ops: Q/K/V Gemm, RoPE, FlashAttention,
O Gemm. The MLP sub-block is 4 ops: Gate Gemm, Up Gemm, Swiglu, Down Gemm.
The remaining ops are norms, residuals, and weight scaling.

## Dispatch and Execution

When the `Executor` processes a `ComputeGraph`, it calls
`backend.execute_micro_op()` for each op in sequence. Inside the backend,
the op is dispatched through the `MicroOpLibrary`:

1. **Build signature.** A `MicroOpSignature` is constructed from the op type
   discriminant, input shapes, backend type, and data type.

2. **Hash lookup.** The signature is hashed. Dimension bucketing rounds
   tensor dimensions to the nearest power of two (e.g., 4000 and 4096 both
   bucket to 4096), so similar shapes share the same cache entry.

3. **Performance cache.** A lock-free `DashMap` maps signature hashes to
   implementation IDs. Cache hits return in under 100 nanoseconds.

4. **Compatible variant fallback.** On a cache miss, the library scans
   registered implementations for one with a matching op type discriminant,
   backend, and dtype. Among compatible candidates, the one with the highest
   `priority` field is selected.

5. **Execute kernel.** The winning `KernelExecutor` function pointer is
   invoked with raw buffer pointers and a stream handle.

The signature-based dispatch means backends only need to register their
kernels once at initialization. There is no per-inference compilation or
specialization step.

## Operator Fusion

While Rullur's default execution model is one-op-at-a-time, the
`rullur-compiler` crate can identify fusion opportunities and replace
sequences of micro-ops with fused variants:

### FusedRmsNormGemm

Replaces a `RmsNorm` followed by a `Gemm` with a single kernel that
reads the input once, normalizes, and multiplies. Measured speedup: 1.7x
over separate kernels. This fusion is common in every transformer layer
(the pre-attention and pre-MLP norms are always followed by projections).

### FusedGemmGemm

Replaces two consecutive `Gemm` operations where the output of the first
is the input of the second: C = (A @ B) @ D. The fused kernel avoids
writing the intermediate result to global memory. Measured speedup: 1.3x,
primarily from reduced memory bandwidth pressure.

### FusedElementwiseChain

Replaces a chain of `ElementwiseBinary` operations (e.g., add then
multiply then subtract) with a single pass over memory. Since elementwise
ops are memory-bound, fusing N ops into one kernel gives close to Nx
speedup.

### How fusion works

Each `MicroOp` carries a `fusable: bool` field. The compiler scans the
op sequence for patterns where adjacent fusable ops have matching shapes
and no other consumers of the intermediate tensors. When a pattern is
found, the original ops are replaced by the corresponding fused variant
(`FusedRmsNormGemm`, `FusedGemmGemm`, or `FusedElementwiseChain`), and
the intermediate tensor allocations are removed from the memory plan.

Fusion is optional. The `Executor` can run an unfused graph directly;
the `ZeroAllocExecutor` benefits from fusion because it reduces peak
memory and total kernel launches.
