# Micro-Op Reference

This is a comprehensive reference for every micro-op type defined in Rullur. Each entry lists the op's parameters, a description of what it computes, and which architecture patterns use it.

All micro-ops are defined as variants of `MicroOpType` in `crates/rullur-micro-ops/src/micro_op.rs`.

## Compute Ops

These are the core compute-intensive operations: matrix multiplications and attention mechanisms.

### Gemm

General Matrix Multiply: `C = alpha * A @ B + beta * C`

| Parameter | Type | Description |
|-----------|------|-------------|
| `trans_a` | `bool` | Transpose A before multiply |
| `trans_b` | `bool` | Transpose B before multiply |
| `m` | `usize` | Rows of output (and A) |
| `n` | `usize` | Columns of output (and B) |
| `k` | `usize` | Inner dimension (cols of A, rows of B) |
| `alpha` | `f32` | Scaling factor for A @ B |
| `beta` | `f32` | Scaling factor for existing C |

**Used by:** All architectures. This is the workhorse op for linear projections (Q/K/V, output, gate, up, down).

### GemmInt4

INT4 quantized GEMM with group-wise dequantization.

| Parameter | Type | Description |
|-----------|------|-------------|
| `trans_a` | `bool` | Transpose A |
| `trans_b` | `bool` | Transpose B |
| `m` | `usize` | Output rows |
| `n` | `usize` | Output columns |
| `k` | `usize` | Inner dimension |
| `group_size` | `usize` | Quantization group size (typically 128) |
| `bits` | `u8` | Bit width (4) |

**Used by:** GPTQ-quantized models.

### Attention

Standard scaled dot-product attention for short sequences.

| Parameter | Type | Description |
|-----------|------|-------------|
| `num_heads` | `usize` | Number of attention heads |
| `head_dim` | `usize` | Dimension per head |
| `seq_len` | `usize` | Sequence length |

**Used by:** Fallback when FlashAttention is not available.

### FlashAttention

FlashAttention v2 -- memory-efficient fused attention with tiling.

| Parameter | Type | Description |
|-----------|------|-------------|
| `num_heads` | `usize` | Number of attention heads |
| `head_dim` | `usize` | Dimension per head |
| `seq_len` | `usize` | Sequence length |
| `causal` | `bool` | Apply causal mask (true for autoregressive) |

**Used by:** LLaMA, Llama3, Mistral, Phi, Qwen, Gemma, Yi, CodeLlama, CommandR, GPT-NeoX, GPT-J, StableLM, InternLM, Baichuan, ChatGLM, Aquila, StarCoder, and all multimodal/embedding models (for the LLM backbone).

### RingAttention

Ring attention for very long sequences distributed across multiple GPUs.

| Parameter | Type | Description |
|-----------|------|-------------|
| `num_heads` | `usize` | Number of attention heads |
| `head_dim` | `usize` | Dimension per head |
| `seq_len` | `usize` | Total sequence length |
| `ring_size` | `usize` | Number of GPUs in the ring |

**Used by:** Distributed inference with sequence parallelism.

### SlidingWindowAttention

Sliding window attention where each token attends only to the previous `window_size` tokens.

| Parameter | Type | Description |
|-----------|------|-------------|
| `num_heads` | `usize` | Number of attention heads |
| `head_dim` | `usize` | Dimension per head |
| `seq_len` | `usize` | Sequence length |
| `window_size` | `usize` | Attention window size |
| `causal` | `bool` | Apply causal mask |

**Used by:** Mistral (window=4096), Phi3 (window=2047), CommandR (on non-global layers), StarCoder2.

### MLA

Multi-head Latent Attention. Compresses KV cache into a low-dimensional latent space, significantly reducing memory bandwidth.

| Parameter | Type | Description |
|-----------|------|-------------|
| `num_heads` | `usize` | Number of attention heads |
| `head_dim` | `usize` | Dimension per head |
| `kv_compression_dim` | `usize` | Dimension of compressed KV latent (typically 512) |
| `rope_head_dim` | `usize` | Dimension for decoupled RoPE queries |
| `seq_len` | `usize` | Sequence length |
| `causal` | `bool` | Apply causal mask |

**Used by:** DeepSeek-V2, DeepSeek-V3.

### ViTAttention

Vision Transformer attention (non-causal) for image patch sequences.

| Parameter | Type | Description |
|-----------|------|-------------|
| `num_heads` | `usize` | Number of attention heads |
| `head_dim` | `usize` | Dimension per head |
| `num_patches` | `usize` | Number of image patches |

**Used by:** InternVL (vision encoder), Phi3Vision (vision encoder), LLaVA (CLIP encoder).

### FusedQKVProj

Fused Q, K, V projection using a single weight matrix.

| Parameter | Type | Description |
|-----------|------|-------------|
| `hidden_size` | `usize` | Model hidden dimension |
| `num_heads` | `usize` | Number of Q heads |
| `num_kv_heads` | `usize` | Number of KV heads |
| `head_dim` | `usize` | Dimension per head |

**Used by:** Falcon, BLOOM, GPT-NeoX.

### FusedQKVAttention

Fused QKV split and attention computation. Takes fused QKV output and computes attention in one operation.

| Parameter | Type | Description |
|-----------|------|-------------|
| `num_heads` | `usize` | Number of Q heads |
| `num_kv_heads` | `usize` | Number of KV heads |
| `head_dim` | `usize` | Dimension per head |
| `seq_len` | `usize` | Sequence length |
| `use_alibi` | `bool` | Apply ALiBi positional bias |

**Used by:** Falcon, BLOOM.

## Fused Ops

Operator fusion combines multiple operations into a single kernel for better performance.

### FusedRmsNormGemm

Combines RMS normalization with matrix multiplication. Expected speedup: 1.7x.

| Parameter | Type | Description |
|-----------|------|-------------|
| `eps` | `f32` | Normalization epsilon |
| `hidden_size` | `usize` | Hidden dimension |
| `trans_a`, `trans_b` | `bool` | Transpose flags |
| `m`, `n`, `k` | `usize` | GEMM dimensions |
| `alpha`, `beta` | `f32` | GEMM scaling factors |

**Used by:** Optimization pass on any architecture using RmsNorm + Gemm sequences.

### FusedElementwiseChain

Combines multiple elementwise operations into a single kernel. Expected speedup: 2x for simple chains.

| Parameter | Type | Description |
|-----------|------|-------------|
| `ops` | `Vec<BinaryOp>` | Chain of binary operations (Add, Sub, Mul, Div) |
| `num_inputs` | `usize` | Number of input tensors |

**Used by:** Optimization pass.

### FusedGemmGemm

Combines two consecutive matrix multiplications: `C = (A @ B) @ D`. Expected speedup: 1.3x.

| Parameter | Type | Description |
|-----------|------|-------------|
| `m`, `n`, `k`, `p` | `usize` | Dimensions (A is m x k, B is k x n, D is n x p) |
| `trans_a1`, `trans_b1` | `bool` | Transpose flags for first GEMM |
| `trans_a2`, `trans_b2` | `bool` | Transpose flags for second GEMM |

**Used by:** Optimization pass.

## Activation Ops

Non-linear activation functions applied element-wise.

### Swiglu

SwiGLU activation: `swish(gate) * up`. Takes two inputs (gate and up projections) and produces one output.

**Parameters:** None (unit variant).

**Used by:** LLaMA, Llama3, Mistral, Mixtral, Qwen, Yi, CodeLlama, CommandR, DeepSeek, Baichuan, InternLM, ChatGLM, DBRX, Aquila.

### Geglu

GeGLU activation: `gelu(gate) * up`. Takes two inputs.

**Parameters:** None (unit variant).

**Used by:** Gemma.

### Gelu

GELU activation applied element-wise.

**Parameters:** None (unit variant).

**Used by:** Falcon, BLOOM, GPT-NeoX, GPT-J, StableLM, MPT, StarCoder, BGE (BERT-based).

### Relu

ReLU activation applied element-wise.

**Parameters:** None (unit variant).

**Used by:** Available as fallback; not the primary activation for any current architecture.

### Silu

SiLU (Swish) activation applied element-wise: `x * sigmoid(x)`.

**Parameters:** None (unit variant).

**Used by:** Phi (standalone, not as part of SwiGLU), Mamba (within gating).

## Elementwise Ops

### ElementwiseBinary

Element-wise binary operation between two tensors.

| Parameter | Type | Description |
|-----------|------|-------------|
| `op` | `BinaryOp` | Operation: `Add`, `Sub`, `Mul`, or `Div` |

**Used by:** All architectures (residual connections use Add; RmsNorm weight scaling uses Mul).

### BiasAdd

Broadcast bias addition across batch and sequence dimensions.

| Parameter | Type | Description |
|-----------|------|-------------|
| `size` | `usize` | Bias vector size (hidden dimension) |

Input: `[batch, seq, hidden]`, Bias: `[hidden]`, Output: `[batch, seq, hidden]`.

**Used by:** Falcon, BLOOM, GPT-NeoX, GPT-J, StarCoder, MPT.

## Normalization Ops

### RmsNorm

RMS Normalization: `x / sqrt(mean(x^2) + eps)`.

| Parameter | Type | Description |
|-----------|------|-------------|
| `eps` | `f32` | Small constant for numerical stability |
| `hidden_size` | `usize` | Dimension to normalize over |

**Used by:** LLaMA, Llama3, Mistral, Mixtral, Phi, Qwen, Gemma, Yi, CodeLlama, CommandR, DeepSeek, Baichuan, InternLM, ChatGLM, DBRX, Aquila, Mamba, Mamba2, StableLM, all embedding and multimodal models (LLM backbone).

### LayerNorm

Layer Normalization: `(x - mean) / sqrt(var + eps)`.

| Parameter | Type | Description |
|-----------|------|-------------|
| `eps` | `f32` | Small constant for numerical stability |
| `hidden_size` | `usize` | Dimension to normalize over |

**Used by:** Falcon, BLOOM, GPT-NeoX, GPT-J, MPT, StarCoder, InternVL (vision encoder), Phi3Vision (vision encoder), BGE (BERT encoder).

## Positional Encoding Ops

### RoPE

Rotary Position Embedding. Encodes position by rotating pairs of dimensions.

| Parameter | Type | Description |
|-----------|------|-------------|
| `theta` | `f32` | Base frequency (10000.0 default, up to 5M for long context) |
| `max_seq_len` | `usize` | Maximum supported sequence length |
| `rotary_dim` | `usize` | Number of dimensions to rotate (typically head_dim) |

**Used by:** LLaMA, Llama3, Mistral, Mixtral, Phi, Qwen, Gemma, Yi, CodeLlama, CommandR, Baichuan (7B), InternLM, ChatGLM, Aquila, StableLM, all embedding models, all multimodal models (LLM backbone).

### ALiBi

Attention with Linear Biases. Adds position-dependent bias directly to attention scores.

| Parameter | Type | Description |
|-----------|------|-------------|
| `num_heads` | `usize` | Number of attention heads |
| `max_seq_len` | `usize` | Maximum sequence length |

**Used by:** Falcon, BLOOM, MPT, Baichuan2 (13B).

### PartialRoPE

Partial Rotary Position Embedding. Only applies rotation to a fraction of dimensions.

| Parameter | Type | Description |
|-----------|------|-------------|
| `theta` | `f32` | Base frequency |
| `max_seq_len` | `usize` | Maximum sequence length |
| `rotary_dim` | `usize` | Total rotary dimension |
| `rotary_pct` | `f32` | Fraction of dimensions to rotate (e.g., 0.25 for GPT-NeoX) |

**Used by:** GPT-NeoX, StableLM.

### DynamicNTKRoPE

Dynamic NTK-aware RoPE scaling for extended context lengths.

| Parameter | Type | Description |
|-----------|------|-------------|
| `theta` | `f32` | Base frequency |
| `max_seq_len` | `usize` | Maximum sequence length |
| `rotary_dim` | `usize` | Rotary dimension |
| `scaling_factor` | `f32` | Base scaling factor |
| `ntk_alpha` | `f32` | NTK alpha for frequency adjustment |

**Used by:** InternLM.

## Embedding Ops

### EmbeddingLookup

Token ID to embedding vector lookup.

| Parameter | Type | Description |
|-----------|------|-------------|
| `vocab_size` | `usize` | Vocabulary size |
| `hidden_size` | `usize` | Embedding dimension |

Input: `[batch, seq_len]` (token IDs), Weight: `[vocab_size, hidden_size]`, Output: `[batch, seq_len, hidden_size]`.

**Used by:** All architectures (first op in every model).

## Pooling Ops

Used by embedding models to collapse sequence-length dimension into a fixed-size vector.

### MeanPooling

Average hidden states across the sequence dimension, optionally masked.

| Parameter | Type | Description |
|-----------|------|-------------|
| `seq_len` | `usize` | Sequence length |
| `hidden_dim` | `usize` | Hidden dimension |

Input: `[batch, seq_len, hidden_dim]`, Output: `[batch, hidden_dim]`.

**Used by:** GTE-Qwen.

### CLSPooling

Extract the first token's (CLS token) representation.

| Parameter | Type | Description |
|-----------|------|-------------|
| `hidden_dim` | `usize` | Hidden dimension |

Input: `[batch, seq_len, hidden_dim]`, Output: `[batch, hidden_dim]`.

**Used by:** BGE.

### LastTokenPooling

Extract the last non-padding token's representation.

| Parameter | Type | Description |
|-----------|------|-------------|
| `hidden_dim` | `usize` | Hidden dimension |

Input: `[batch, seq_len, hidden_dim]`, Output: `[batch, hidden_dim]`.

**Used by:** E5-Mistral.

### L2Normalize

Normalize vectors to unit length.

| Parameter | Type | Description |
|-----------|------|-------------|
| `dim` | `usize` | Vector dimension |
| `eps` | `f32` | Epsilon for numerical stability |

Input: `[batch, dim]`, Output: `[batch, dim]` (unit vectors).

**Used by:** E5-Mistral, GTE-Qwen, BGE (final normalization step for embedding models).

### MatryoshkaSlice

Truncate embeddings to a smaller target dimension (Matryoshka representation learning).

| Parameter | Type | Description |
|-----------|------|-------------|
| `full_dim` | `usize` | Original embedding dimension |
| `target_dim` | `usize` | Target (truncated) dimension |

Input: `[batch, full_dim]`, Output: `[batch, target_dim]`.

**Used by:** Embedding models that support flexible dimensionality.

## Tensor Manipulation Ops

### Im2Col

Reshape image patches for efficient convolution and patch extraction.

| Parameter | Type | Description |
|-----------|------|-------------|
| `kernel_h` | `usize` | Kernel height |
| `kernel_w` | `usize` | Kernel width |
| `stride_h` | `usize` | Vertical stride |
| `stride_w` | `usize` | Horizontal stride |
| `pad_h` | `usize` | Vertical padding |
| `pad_w` | `usize` | Horizontal padding |

**Used by:** Vision encoders (InternVL, Phi3Vision) for patch embedding.

### Concat

Concatenate tensors along a specified axis.

| Parameter | Type | Description |
|-----------|------|-------------|
| `axis` | `usize` | Axis to concatenate along |

**Used by:** Models with split/concat patterns (fused QKV split, MoE expert combination).

### Split

Split a tensor into equal parts along an axis.

| Parameter | Type | Description |
|-----------|------|-------------|
| `axis` | `usize` | Axis to split along |
| `num_splits` | `usize` | Number of output tensors |

**Used by:** Fused QKV projection (split into Q, K, V after projection).

### Reshape

Reshape a tensor without data movement (view change only).

| Parameter | Type | Description |
|-----------|------|-------------|
| `new_shape` | `Vec<usize>` | Target shape |

**Used by:** Many architectures for reshaping between [batch, seq, heads, head_dim] and [batch, seq, hidden].

### Transpose

Transpose tensor dimensions according to a permutation.

| Parameter | Type | Description |
|-----------|------|-------------|
| `perm` | `Vec<usize>` | Dimension permutation |

**Used by:** Attention mechanisms (transposing to [batch, heads, seq, head_dim]).

## Communication Ops

For multi-GPU distributed inference.

### AllReduce

Reduce a tensor across all GPUs and broadcast the result.

| Parameter | Type | Description |
|-----------|------|-------------|
| `op` | `ReductionOp` | Reduction operation: `Sum`, `Product`, `Max`, `Min` |
| `size` | `usize` | Tensor size in elements |

**Used by:** Tensor-parallel models (after column-parallel or row-parallel linear layers).

### AllGather

Gather tensor chunks from all GPUs into a complete tensor on every GPU.

| Parameter | Type | Description |
|-----------|------|-------------|
| `size` | `usize` | Size of each GPU's chunk |

**Used by:** Tensor-parallel inference (gathering split embeddings or outputs).

### ReduceScatter

Reduce a tensor across GPUs and scatter equal chunks to each.

| Parameter | Type | Description |
|-----------|------|-------------|
| `op` | `ReductionOp` | Reduction operation |
| `size` | `usize` | Total tensor size |

**Used by:** Pipeline-parallel and tensor-parallel patterns.

### P2PSend / P2PRecv

Point-to-point tensor transfer between specific GPUs.

| P2PSend Parameter | Type | Description |
|-------------------|------|-------------|
| `target_rank` | `usize` | Destination GPU rank |
| `size` | `usize` | Tensor size |

| P2PRecv Parameter | Type | Description |
|-------------------|------|-------------|
| `source_rank` | `usize` | Source GPU rank |
| `size` | `usize` | Tensor size |

**Used by:** Pipeline parallelism (sending activations between pipeline stages).

## MoE Ops

Mixture-of-Experts operations for sparse models.

### MoeRouting

Route tokens to top-k experts based on a gating network.

| Parameter | Type | Description |
|-----------|------|-------------|
| `num_experts` | `usize` | Total number of experts |
| `top_k` | `usize` | Number of experts per token |
| `capacity_factor` | `f32` | Expert capacity scaling factor for load balancing |

**Used by:** Mixtral, DBRX.

### ConditionalExpertCompute

Compute the output of a single expert for its assigned tokens.

| Parameter | Type | Description |
|-----------|------|-------------|
| `expert_id` | `usize` | Which expert to execute |
| `num_experts` | `usize` | Total expert count |

**Used by:** Mixtral, DBRX.

### MoeCombine

Combine outputs from top-k experts using routing weights.

| Parameter | Type | Description |
|-----------|------|-------------|
| `num_experts` | `usize` | Total expert count |
| `top_k` | `usize` | Number of experts combined |

**Used by:** Mixtral, DBRX.

### DeepSeekMoeRouting

Fine-grained MoE routing with shared experts (DeepSeek-specific).

| Parameter | Type | Description |
|-----------|------|-------------|
| `num_experts` | `usize` | Total routed experts (e.g., 256) |
| `num_shared_experts` | `usize` | Always-active shared experts (e.g., 1) |
| `top_k` | `usize` | Routed experts per token (e.g., 6-8) |
| `capacity_factor` | `f32` | Load balancing factor |
| `routed_scaling_factor` | `f32` | Scaling for routed expert outputs |

**Used by:** DeepSeek-V2, DeepSeek-V3.

### SharedExpertCompute

Always-active expert computation (processes all tokens regardless of routing).

| Parameter | Type | Description |
|-----------|------|-------------|
| `num_shared_experts` | `usize` | Number of shared experts |
| `hidden_size` | `usize` | Hidden dimension |
| `intermediate_size` | `usize` | FFN intermediate dimension |

**Used by:** DeepSeek-V2, DeepSeek-V3.

## LoRA Ops

### FusedLoraGemm

Fused LoRA GEMM: `output = x @ W + (x @ A @ B) * scale`.

| Parameter | Type | Description |
|-----------|------|-------------|
| `m` | `usize` | Output rows |
| `n` | `usize` | Output columns |
| `k` | `usize` | Inner dimension |
| `rank` | `usize` | LoRA rank |
| `scale` | `f32` | LoRA scaling factor (alpha / rank) |

**Used by:** Any model with LoRA adapters applied.

## Sampling Ops

### TopPTopKSample

Combined top-p (nucleus) and top-k sampling with temperature.

| Parameter | Type | Description |
|-----------|------|-------------|
| `vocab_size` | `usize` | Vocabulary size |
| `top_p` | `f32` | Nucleus sampling threshold (0.0-1.0) |
| `top_k` | `usize` | Top-k cutoff (0 = disabled) |
| `temperature` | `f32` | Temperature scaling |

**Used by:** All generative models.

### GreedySample

Greedy decoding (argmax over logits).

| Parameter | Type | Description |
|-----------|------|-------------|
| `vocab_size` | `usize` | Vocabulary size |

**Used by:** All generative models (when temperature = 0).

### BeamSearchSample

Beam search decoding maintaining multiple hypotheses.

| Parameter | Type | Description |
|-----------|------|-------------|
| `vocab_size` | `usize` | Vocabulary size |
| `beam_size` | `usize` | Number of beams |

**Used by:** Translation and summarization tasks.

## Quantization Ops

### Quantize

Quantize a tensor from FP32 to INT8 or INT4.

| Parameter | Type | Description |
|-----------|------|-------------|
| `size` | `usize` | Number of elements |
| `bits` | `u8` | Target bit width (4 or 8) |
| `symmetric` | `bool` | Use symmetric quantization (zero-point = 0) |

**Used by:** Dynamic quantization pipelines.

### Dequantize

Dequantize from INT8/INT4 back to FP32.

| Parameter | Type | Description |
|-----------|------|-------------|
| `size` | `usize` | Number of elements |
| `bits` | `u8` | Source bit width (4 or 8) |

**Used by:** Dynamic quantization pipelines.

### GemmInt8

INT8 quantized GEMM with separate scales.

| Parameter | Type | Description |
|-----------|------|-------------|
| `trans_a` | `bool` | Transpose A |
| `trans_b` | `bool` | Transpose B |
| `m`, `n`, `k` | `usize` | Matrix dimensions |

**Used by:** INT8-quantized models.

### Fp8Quantize

FP8 quantization with block-wise scaling.

| Parameter | Type | Description |
|-----------|------|-------------|
| `size` | `usize` | Number of elements |
| `block_size` | `usize` | Elements per scaling block (32-128) |
| `is_e4m3` | `bool` | true = E4M3 (precision), false = E5M2 (range) |

**Used by:** FP8-quantized models on Hopper/Ada GPUs.

### Fp8Dequantize

FP8 dequantization (reverse of Fp8Quantize).

| Parameter | Type | Description |
|-----------|------|-------------|
| `size` | `usize` | Number of elements |
| `block_size` | `usize` | Block size |
| `is_e4m3` | `bool` | Format flag |

**Used by:** FP8 inference pipelines.

### GemmFp8

FP8 GEMM with block-wise scaling.

| Parameter | Type | Description |
|-----------|------|-------------|
| `trans_a`, `trans_b` | `bool` | Transpose flags |
| `m`, `n`, `k` | `usize` | Matrix dimensions |
| `block_size` | `usize` | Scaling block size |
| `is_e4m3` | `bool` | Format flag |

**Used by:** FP8-quantized models.

### AwqDequantize

AWQ dequantization with group-wise scales and zero-points.

| Parameter | Type | Description |
|-----------|------|-------------|
| `size` | `usize` | Total elements |
| `bits` | `u8` | Bit width (4 or 8) |
| `group_size` | `usize` | Group size (typically 128) |

**Used by:** AWQ-quantized models.

### AwqGemm

Fused AWQ dequantize + GEMM in one kernel.

| Parameter | Type | Description |
|-----------|------|-------------|
| `m`, `n`, `k` | `usize` | Matrix dimensions |
| `bits` | `u8` | Bit width |
| `group_size` | `usize` | Group size |

**Used by:** AWQ-quantized models.

## Vision Ops

### PatchEmbed

Convert image into patch embeddings for Vision Transformers.

| Parameter | Type | Description |
|-----------|------|-------------|
| `image_size` | `usize` | Input image size (e.g., 224) |
| `patch_size` | `usize` | Patch size (e.g., 16) |
| `in_channels` | `usize` | Image channels (3 for RGB) |
| `hidden_dim` | `usize` | Output embedding dimension (e.g., 768) |

Input: `[batch, channels, height, width]`, Output: `[batch, num_patches, hidden_dim]`.

**Used by:** InternVL, Phi3Vision, LLaVA (vision encoder).

### Conv2d

2D convolution for CNNs and hybrid vision models.

| Parameter | Type | Description |
|-----------|------|-------------|
| `in_channels` | `usize` | Input channels |
| `out_channels` | `usize` | Output channels |
| `kernel_size` | `usize` | Kernel size |
| `stride` | `usize` | Stride |
| `padding` | `usize` | Padding |

**Used by:** Hybrid vision encoders, some patch embedding implementations.

## Audio Ops

### MelSpectrogram

Convert raw audio waveform to mel-spectrogram representation.

| Parameter | Type | Description |
|-----------|------|-------------|
| `sample_rate` | `usize` | Audio sample rate (e.g., 16000) |
| `n_fft` | `usize` | FFT size (e.g., 400) |
| `hop_length` | `usize` | Hop length between frames (e.g., 160) |
| `n_mels` | `usize` | Number of mel filterbanks (e.g., 80) |

Input: `[batch, channels, samples]`, Output: `[batch, n_mels, time_frames]`.

**Used by:** Audio encoders (Whisper-style models).

### Conv1d

1D convolution for audio processing.

| Parameter | Type | Description |
|-----------|------|-------------|
| `in_channels` | `usize` | Input channels |
| `out_channels` | `usize` | Output channels |
| `kernel_size` | `usize` | Kernel size |
| `stride` | `usize` | Stride |
| `padding` | `usize` | Padding |

**Used by:** Audio feature extraction pipelines.

## Multimodal Ops

### PerceiverResampler

Flamingo-style perceiver resampler. Reduces the number of vision/audio tokens using cross-attention with learned queries.

| Parameter | Type | Description |
|-----------|------|-------------|
| `num_queries` | `usize` | Number of output tokens (e.g., 64) |
| `dim` | `usize` | Hidden dimension (e.g., 768) |
| `num_heads` | `usize` | Number of cross-attention heads |
| `num_layers` | `usize` | Number of resampler layers |

Input: `[batch, num_tokens_in, dim]`, Output: `[batch, num_queries, dim]`.

**Used by:** Multimodal models using perceiver-style token reduction.

## State-Space Model Ops

### SelectiveScan

Core operation of Mamba-1. Input-dependent state transitions: `h_t = A_bar * h_{t-1} + B_bar * x_t; y_t = C * h_t`.

| Parameter | Type | Description |
|-----------|------|-------------|
| `d_model` | `usize` | Model dimension |
| `d_state` | `usize` | SSM state dimension (typically 16) |
| `d_inner` | `usize` | Inner dimension (d_model * expand) |
| `d_conv` | `usize` | Conv kernel size (typically 4) |
| `expand` | `usize` | Expansion factor (typically 2) |

**Used by:** Mamba.

### SSMDiscretize

Convert continuous SSM parameters (A, B) to discrete (A_bar, B_bar) using zero-order hold discretization.

| Parameter | Type | Description |
|-----------|------|-------------|
| `d_state` | `usize` | State dimension |
| `d_inner` | `usize` | Inner dimension |
| `dt_rank` | `usize` | Rank for delta projection (d_model / 16) |

**Used by:** Mamba.

### CausalConv1D

Short causal 1D convolution for local context before the SSM. Typically depth-wise.

| Parameter | Type | Description |
|-----------|------|-------------|
| `in_channels` | `usize` | Number of channels (d_inner) |
| `kernel_size` | `usize` | Kernel size (typically 4) |
| `groups` | `usize` | Number of groups (same as in_channels for depth-wise) |

**Used by:** Mamba, Mamba2.

### MambaGate

Final gating operation: `output = ssm_output * silu(z)`.

| Parameter | Type | Description |
|-----------|------|-------------|
| `d_inner` | `usize` | Inner dimension |

**Used by:** Mamba.

### SSD

Structured State-Space Duality (Mamba-2 core). Uses head structure for GPU parallelism with chunked computation.

| Parameter | Type | Description |
|-----------|------|-------------|
| `d_model` | `usize` | Model dimension |
| `d_state` | `usize` | State dimension per head (64-128) |
| `nheads` | `usize` | Number of heads |
| `headdim` | `usize` | Dimension per head |
| `chunk_size` | `usize` | Chunk size for parallel scan (typically 256) |

**Used by:** Mamba2.

### ChunkedScan

GPU-efficient chunked parallel scan for Mamba-2. Computes intra-chunk in parallel, inter-chunk sequentially.

| Parameter | Type | Description |
|-----------|------|-------------|
| `d_state` | `usize` | State dimension |
| `chunk_size` | `usize` | Chunk size |
| `nheads` | `usize` | Number of heads |

**Used by:** Mamba2.
