# Micro-Ops Analysis for High-Level Features

## Executive Summary

Analysis of our 6 high-level features to determine which micro-ops are needed.

**Result**: 4 features work with existing micro-ops, 2 need new micro-ops.

## Feature Analysis

### ✅ Features Using Existing Micro-Ops

#### 1. RadixAttention (Prefix Caching)
- **Type**: Orchestration/Metadata
- **Micro-Ops Used**: None (cache management only)
- **Status**: No new micro-ops needed

#### 2. Chunked Prefill
- **Type**: Scheduling Strategy
- **Micro-Ops Used**: Existing `Attention`/`FlashAttention`
- **Status**: No new micro-ops needed

#### 3. Pipeline Parallelism
- **Type**: Multi-Stage Orchestration
- **Micro-Ops Used**: Existing communication ops (`P2PSend`, `P2PRecv`)
- **Status**: No new micro-ops needed

#### 4. Structured Generation
- **Type**: CPU-side Token Filtering
- **Micro-Ops Used**: None (logit masking in CPU)
- **Status**: No new micro-ops needed

---

### ⚠️ Features Needing New Micro-Ops

#### 5. AWQ Quantization

**Current State:**
- ✅ Have: Generic `Quantize`/`Dequantize`
- ✅ Have: `GemmInt4`, `GemmInt8`
- ❌ Missing: AWQ-specific dequantization with group-wise scales/zeros

**New Micro-Ops Needed:**

```rust
/// AWQ Dequantization with group-wise scales and zero-points
AwqDequantize {
    size: usize,           // Total elements
    bits: u8,              // 4 or 8
    group_size: usize,     // 128 typical
},

/// Fused AWQ GEMM: Dequantize + GEMM in one kernel
AwqGemm {
    m: usize,
    n: usize,
    k: usize,
    bits: u8,              // 4 or 8
    group_size: usize,     // 128
},
```

**Why Needed:**
- AWQ uses per-group scales and zero-points (not per-tensor)
- Fused dequant+GEMM is 2-3x faster than separate ops
- Different memory layout than standard quantization

---

#### 6. Multi-Modal Support

**Current State:**
- ✅ Have: `EmbeddingLookup` (for text)
- ✅ Have: `FlashAttention` (can reuse for vision)
- ✅ Have: `Gemm` (for projections)
- ❌ Missing: Vision/Audio-specific preprocessing

**New Micro-Ops Needed:**

##### Vision Encoder Ops:

```rust
/// Patch Embedding: Convert image patches to embeddings
/// Input: [batch, channels, height, width]
/// Output: [batch, num_patches, hidden_dim]
PatchEmbed {
    image_size: usize,     // 224
    patch_size: usize,     // 16
    in_channels: usize,    // 3 (RGB)
    hidden_dim: usize,     // 768
},

/// 2D Convolution (for CNNs/hybrid models)
Conv2d {
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
},
```

##### Audio Encoder Ops:

```rust
/// Mel-Spectrogram: Waveform → Mel-spectrogram
/// Input: [batch, channels, samples]
/// Output: [batch, n_mels, time_frames]
MelSpectrogram {
    sample_rate: usize,    // 16000
    n_fft: usize,          // 400
    hop_length: usize,     // 160
    n_mels: usize,         // 80
},

/// 1D Convolution (for audio)
Conv1d {
    in_channels: usize,
    out_channels: usize,
    kernel_size: usize,
    stride: usize,
    padding: usize,
},
```

##### Multi-Modal Projection Ops:

```rust
/// Perceiver Resampler (Flamingo-style)
/// Reduces vision tokens from 196 → 64
/// Input: [batch, num_tokens_in, dim]
/// Output: [batch, num_queries, dim]
PerceiverResampler {
    num_queries: usize,    // 64
    dim: usize,            // 768
    num_heads: usize,      // 12
    num_layers: usize,     // 6
},
```

**Why Needed:**
- Image preprocessing (patch embedding) is compute-intensive
- Mel-spectrogram requires FFT + filterbank operations
- Perceiver resampler is complex cross-attention
- Need GPU acceleration for real-time inference

---

## Summary of New Micro-Ops Required

### Priority 1: AWQ (2 ops)
1. ✅ `AwqDequantize` - Group-wise dequantization
2. ✅ `AwqGemm` - Fused dequant+GEMM

### Priority 2: Vision (2 ops)
3. ✅ `PatchEmbed` - Image → patch embeddings
4. ✅ `Conv2d` - 2D convolutions (optional, for hybrid models)

### Priority 3: Audio (2 ops)
5. ✅ `MelSpectrogram` - Waveform → spectrogram
6. ✅ `Conv1d` - 1D convolutions

### Priority 4: Multi-Modal Projection (1 op)
7. ✅ `PerceiverResampler` - Token count reduction

**Total: 7 new micro-ops needed**

---

## Existing Ops That Can Be Reused

### For Multi-Modal:
- ✅ `FlashAttention` - Vision/audio attention layers
- ✅ `Gemm` - Linear projections
- ✅ `RmsNorm`/`LayerNorm` - Normalization
- ✅ `Gelu` - Vision transformer activations
- ✅ `EmbeddingLookup` - Text embeddings

### For AWQ:
- ✅ `GemmInt4`/`GemmInt8` - Can adapt for AWQ if needed
- ✅ `Quantize` - Calibration phase (CPU)

---

## Backend Implementation Requirements

For each new micro-op, we need implementations in:

### CPU Backend (`rullur-cpu`)
- Reference implementations
- Used for testing and small models
- ~50-100 lines per op

### CUDA Backend (`rullur-cuda`)
- Optimized GPU kernels
- Critical for performance
- ~100-300 lines per op

### ROCm Backend (`rullur-rocm`)
- AMD GPU kernels
- HIP port of CUDA kernels
- ~100-300 lines per op

**Total Implementation Effort:**
- 7 ops × 3 backends = 21 implementations
- Estimated: ~3,500 lines of code

---

## Implementation Strategy

### Phase 1: Define Micro-Ops (Now)
1. Add new ops to `MicroOpType` enum
2. Update micro-op library registration
3. Add tests for op creation

### Phase 2: CPU Implementations
1. Implement reference versions
2. Validate correctness
3. Add unit tests

### Phase 3: CUDA Implementations
1. Write optimized kernels
2. Benchmark performance
3. Compare with PyTorch/vLLM

### Phase 4: ROCm Implementations
1. Port CUDA kernels to HIP
2. Test on AMD GPUs
3. Optimize for RDNA/CDNA

### Phase 5: Integration
1. Update high-level features to use new ops
2. End-to-end testing
3. Performance validation

---

## Can We Avoid New Micro-Ops?

### Short Answer: Not Really

**For AWQ:**
- Generic dequant is 2-3x slower than fused
- Group-wise scales are different data layout
- Production systems need the performance

**For Multi-Modal:**
- Image preprocessing is too slow on CPU
- Mel-spectrogram requires GPU for real-time
- Vision transformers need patch embedding on GPU

**For Structured Gen / Other Features:**
- ✅ Work fine with existing ops
- CPU-side filtering is adequate

---

## Next Steps

1. ✅ Add 7 new micro-op definitions to `MicroOpType`
2. ✅ Implement CPU backend (reference)
3. ✅ Implement CUDA backend (performance)
4. ✅ Implement ROCm backend (AMD support)
5. ✅ Integrate with high-level features
6. ✅ Benchmark and validate

Proceed with implementation?
