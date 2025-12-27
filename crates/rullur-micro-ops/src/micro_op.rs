//! Micro-operation type definitions

use rullur_core::{MicroOpId, TensorId};
use serde::{Deserialize, Serialize};

use crate::attributes::MicroOpAttributes;

/// Micro-operation
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MicroOp {
    /// Unique identifier
    pub id: MicroOpId,

    /// Operation type
    pub op_type: MicroOpType,

    /// Input tensor IDs
    pub inputs: Vec<TensorId>,

    /// Output tensor IDs
    pub outputs: Vec<TensorId>,

    /// Operation attributes
    pub attributes: MicroOpAttributes,

    /// Hardware hint
    pub hardware_hint: HardwareHint,

    /// Estimated FLOPs
    pub flops: u64,

    /// Can this op be fused?
    pub fusable: bool,
}

/// Micro-operation types
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MicroOpType {
    // ==========================================
    // COMPUTE OPS
    // ==========================================

    /// General Matrix Multiply: C = alpha * A @ B + beta * C
    Gemm {
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    },

    /// INT4 Quantized GEMM
    GemmInt4 {
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        group_size: usize,
        bits: u8,
    },

    /// Standard attention (for short sequences)
    Attention {
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
    },

    /// FlashAttention v2
    FlashAttention {
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        causal: bool,
    },

    /// Ring Attention (for very long sequences)
    RingAttention {
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        ring_size: usize,
    },

    /// Sliding Window Attention (Mistral-style)
    /// Each token attends to the previous window_size tokens
    SlidingWindowAttention {
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        window_size: usize,
        causal: bool,
    },

    // ==========================================
    // FUSED OPS (Phase 2.3)
    // ==========================================

    /// Fused RmsNorm + GEMM
    /// Combines RMS normalization with matrix multiplication
    /// Expected speedup: 1.7x (measured baseline)
    /// Input: x [m, k]
    /// Output: y = (RmsNorm(x) @ weight^T) [m, n]
    FusedRmsNormGemm {
        eps: f32,
        hidden_size: usize,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    },

    /// Fused Elementwise Chain
    /// Combines multiple elementwise operations into a single kernel
    /// Expected speedup: 2x for simple chains
    /// Example: ((x + y) * z) - w
    FusedElementwiseChain {
        ops: Vec<BinaryOp>,
        num_inputs: usize,
    },

    /// Fused GEMM + GEMM
    /// Combines two consecutive matrix multiplications
    /// Expected speedup: 1.3x (memory bandwidth reduction)
    /// C = (A @ B) @ D
    FusedGemmGemm {
        m: usize,
        n: usize,
        k: usize,
        p: usize,
        trans_a1: bool,
        trans_b1: bool,
        trans_a2: bool,
        trans_b2: bool,
    },

    // ==========================================
    // ACTIVATION OPS
    // ==========================================

    /// SwiGLU: swish(gate) * up
    Swiglu,

    /// GeGLU: gelu(gate) * up (used by Gemma)
    Geglu,

    /// GELU activation
    Gelu,

    /// ReLU activation
    Relu,

    /// Silu (Swish) activation
    Silu,

    // ==========================================
    // ELEMENTWISE OPS
    // ==========================================

    /// Element-wise binary operation
    ElementwiseBinary {
        op: BinaryOp,
    },

    // ==========================================
    // NORMALIZATION OPS
    // ==========================================

    /// RMS Normalization
    RmsNorm {
        eps: f32,
        hidden_size: usize,
    },

    /// Layer Normalization
    LayerNorm {
        eps: f32,
        hidden_size: usize,
    },

    // ==========================================
    // POSITIONAL ENCODING
    // ==========================================

    /// Rotary Position Embedding
    RoPE {
        theta: f32,
        max_seq_len: usize,
        rotary_dim: usize,
    },

    /// ALiBi (Attention with Linear Biases)
    ALiBi {
        num_heads: usize,
        max_seq_len: usize,
    },

    // ==========================================
    // EMBEDDING OPS
    // ==========================================

    /// Embedding lookup: token_ids -> embeddings
    /// Input: token_ids [batch_size, seq_len] (f32 for now, treated as indices)
    /// Weight: embedding_table [vocab_size, hidden_size]
    /// Output: embeddings [batch_size, seq_len, hidden_size]
    EmbeddingLookup {
        vocab_size: usize,
        hidden_size: usize,
    },

    // ==========================================
    // COMMUNICATION OPS (Multi-GPU)
    // ==========================================

    /// All-Reduce across GPUs
    AllReduce {
        op: ReductionOp,
        size: usize,
    },

    /// All-Gather
    AllGather {
        size: usize,
    },

    /// Reduce-Scatter
    ReduceScatter {
        op: ReductionOp,
        size: usize,
    },

    /// Point-to-point send
    P2PSend {
        target_rank: usize,
        size: usize,
    },

    /// Point-to-point receive
    P2PRecv {
        source_rank: usize,
        size: usize,
    },

    // ==========================================
    // MoE OPS (Phase 3)
    // ==========================================

    /// MoE Routing
    MoeRouting {
        num_experts: usize,
        top_k: usize,
        capacity_factor: f32,
    },

    /// Conditional expert compute
    ConditionalExpertCompute {
        expert_id: usize,
        num_experts: usize,
    },

    /// Combine expert outputs
    MoeCombine {
        num_experts: usize,
        top_k: usize,
    },

    // ==========================================
    // LORA OPS (Phase 3)
    // ==========================================

    /// Fused LoRA GEMM
    FusedLoraGemm {
        m: usize,
        n: usize,
        k: usize,
        rank: usize,
        scale: f32,
    },

    // ==========================================
    // SAMPLING OPS
    // ==========================================

    /// Top-P/Top-K sampling
    TopPTopKSample {
        vocab_size: usize,
        top_p: f32,
        top_k: usize,
        temperature: f32,
    },

    /// Greedy sampling (argmax)
    GreedySample {
        vocab_size: usize,
    },

    /// Beam search
    BeamSearchSample {
        vocab_size: usize,
        beam_size: usize,
    },

    // ==========================================
    // QUANTIZATION OPS
    // ==========================================

    /// Quantize tensor from FP32 to INT8/INT4
    Quantize {
        size: usize,
        bits: u8,  // 4 or 8
        symmetric: bool,
    },

    /// Dequantize tensor from INT8/INT4 to FP32
    Dequantize {
        size: usize,
        bits: u8,  // 4 or 8
    },

    /// INT8 Quantized GEMM: C = A_int8 @ B_int8 (with scales)
    GemmInt8 {
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
    },

    // ==========================================
    // AWQ QUANTIZATION OPS
    // ==========================================

    /// AWQ Dequantization with group-wise scales and zero-points
    /// Input: quantized weights [out_features * in_features / 2] (INT4 packed)
    ///        scales [out_features, in_features / group_size]
    ///        zeros [out_features, in_features / group_size] (optional)
    /// Output: dequantized weights [out_features, in_features] (FP16/FP32)
    AwqDequantize {
        size: usize,           // Total elements
        bits: u8,              // 4 or 8
        group_size: usize,     // 128 typical
    },

    /// Fused AWQ GEMM: Dequantize + GEMM in one kernel
    /// Faster than separate dequant + gemm
    AwqGemm {
        m: usize,
        n: usize,
        k: usize,
        bits: u8,              // 4 or 8
        group_size: usize,     // 128
    },

    // ==========================================
    // VISION ENCODER OPS
    // ==========================================

    /// Patch Embedding: Convert image patches to embeddings
    /// Input: [batch, channels, height, width]
    /// Output: [batch, num_patches, hidden_dim]
    PatchEmbed {
        image_size: usize,     // 224
        patch_size: usize,     // 16
        in_channels: usize,    // 3 (RGB)
        hidden_dim: usize,     // 768
    },

    /// 2D Convolution (for CNNs/hybrid vision models)
    Conv2d {
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
    },

    // ==========================================
    // AUDIO ENCODER OPS
    // ==========================================

    /// Mel-Spectrogram: Waveform → Mel-spectrogram
    /// Input: [batch, channels, samples]
    /// Output: [batch, n_mels, time_frames]
    MelSpectrogram {
        sample_rate: usize,    // 16000
        n_fft: usize,          // 400
        hop_length: usize,     // 160
        n_mels: usize,         // 80
    },

    /// 1D Convolution (for audio processing)
    Conv1d {
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        stride: usize,
        padding: usize,
    },

    // ==========================================
    // MULTI-MODAL PROJECTION OPS
    // ==========================================

    /// Perceiver Resampler (Flamingo-style)
    /// Reduces vision/audio tokens using cross-attention
    /// Input: [batch, num_tokens_in, dim]
    /// Output: [batch, num_queries, dim]
    PerceiverResampler {
        num_queries: usize,    // 64
        dim: usize,            // 768
        num_heads: usize,      // 12
        num_layers: usize,     // 6
    },
}

/// Reduction operation types
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ReductionOp {
    /// Sum reduction
    Sum,
    /// Product reduction
    Product,
    /// Max reduction
    Max,
    /// Min reduction
    Min,
}

/// Binary operation types for element-wise operations
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum BinaryOp {
    /// Addition
    Add,
    /// Subtraction
    Sub,
    /// Multiplication
    Mul,
    /// Division
    Div,
}

/// Hardware hint for optimization
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum HardwareHint {
    /// Prefer tensor cores
    TensorCore,
    /// Prefer standard CUDA cores
    CudaCore,
    /// Memory-bound operation
    MemoryBound,
    /// Compute-bound operation
    ComputeBound,
    /// Use specialized hardware
    Specialized,
}

impl MicroOp {
    /// Create a new micro-op
    pub fn new(id: MicroOpId, op_type: MicroOpType) -> Self {
        Self {
            id,
            op_type,
            inputs: Vec::new(),
            outputs: Vec::new(),
            attributes: MicroOpAttributes::new(),
            hardware_hint: HardwareHint::ComputeBound,
            flops: 0,
            fusable: false,
        }
    }

    /// Get operation discriminant for type matching
    pub fn discriminant(&self) -> std::mem::Discriminant<MicroOpType> {
        std::mem::discriminant(&self.op_type)
    }
}

// Implement MicroOpTrait from rullur-core
impl rullur_core::MicroOpTrait for MicroOp {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_micro_op_creation() {
        let op = MicroOp::new(
            0,
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: 1,
                n: 4096,
                k: 4096,
                alpha: 1.0,
                beta: 0.0,
            },
        );

        assert_eq!(op.id, 0);
        assert_eq!(op.inputs.len(), 0);
        assert_eq!(op.outputs.len(), 0);
    }

    #[test]
    fn test_op_discriminant() {
        let op1 = MicroOp::new(
            0,
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: 1,
                n: 100,
                k: 100,
                alpha: 1.0,
                beta: 0.0,
            },
        );

        let op2 = MicroOp::new(
            1,
            MicroOpType::Gemm {
                trans_a: true,
                trans_b: false,
                m: 2,
                n: 200,
                k: 200,
                alpha: 1.0,
                beta: 0.0,
            },
        );

        let op3 = MicroOp::new(2, MicroOpType::Swiglu);

        // Same discriminant for same type
        assert_eq!(op1.discriminant(), op2.discriminant());

        // Different discriminant for different type
        assert_ne!(op1.discriminant(), op3.discriminant());
    }

    #[test]
    fn test_flash_attention_op() {
        let op = MicroOp::new(
            0,
            MicroOpType::FlashAttention {
                num_heads: 32,
                head_dim: 128,
                seq_len: 2048,
                causal: true,
            },
        );

        matches!(op.op_type, MicroOpType::FlashAttention { .. });
    }
}
