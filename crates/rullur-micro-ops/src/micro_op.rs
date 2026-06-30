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
        num_kv_heads: Option<usize>,
    },

    /// FlashAttention v2
    FlashAttention {
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        causal: bool,
        num_kv_heads: Option<usize>,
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
        num_kv_heads: Option<usize>,
    },

    /// Multi-head Latent Attention (DeepSeek-V2/V3 style)
    /// Compresses KV cache into low-dimensional latent space
    /// Significantly reduces memory bandwidth requirements
    MLA {
        num_heads: usize,
        head_dim: usize,
        /// Dimension of compressed KV latent (typically 512)
        kv_compression_dim: usize,
        /// Dimension for decoupled RoPE queries
        rope_head_dim: usize,
        seq_len: usize,
        causal: bool,
    },

    /// Vision Transformer Attention (non-causal)
    /// For image patch sequences without causal masking
    ViTAttention {
        num_heads: usize,
        head_dim: usize,
        num_patches: usize,
    },

    /// Fused QKV Projection (Falcon, BLOOM, GPT-NeoX style)
    /// Single weight matrix for all of Q, K, V
    FusedQKVProj {
        hidden_size: usize,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    },

    /// Fused MLP Gate+Up Projection (LLaMA SwiGLU style, #18 follow-on).
    /// Splits a fused `gate_up` GEMM output `[m, 2*intermediate_size]` column-wise
    /// into `gate [m, intermediate_size]` and `up [m, intermediate_size]`, feeding
    /// the existing `Swiglu` op. Env-gated `RULLUR_FUSED_MLP=1` (default OFF).
    FusedGateUpProj {
        hidden_size: usize,
        intermediate_size: usize,
    },

    /// Fused QKV Split + Attention (Falcon, BLOOM style)
    /// Takes fused QKV output and computes attention in one op
    /// Supports ALiBi positional encoding
    FusedQKVAttention {
        num_heads: usize,
        num_kv_heads: Option<usize>,
        head_dim: Option<usize>,
        seq_len: usize,
        use_alibi: bool,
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
    ElementwiseBinary { op: BinaryOp },

    /// Bias add (broadcast bias across batch/sequence dimensions)
    /// input: [batch, seq, hidden], bias: [hidden] -> output: [batch, seq, hidden]
    BiasAdd { size: usize },

    // ==========================================
    // NORMALIZATION OPS
    // ==========================================
    /// RMS Normalization (unweighted). Inputs: [input]. Outputs: [normalized].
    /// Weight is applied separately via ElementwiseBinary(Mul).
    RmsNorm { eps: f32, hidden_size: usize },

    /// RMS Normalization fused with weight scaling. Inputs: [input, weight].
    /// Outputs: [normalized * weight]. Backends with a weighted RmsNorm kernel
    /// dispatch this in a single pass; otherwise the fusion pass leaves the
    /// unfused RmsNorm + ElementwiseBinary(Mul) pair in place.
    RmsNormWeighted { eps: f32, hidden_size: usize },

    /// Layer Normalization
    LayerNorm { eps: f32, hidden_size: usize },

    // ==========================================
    // POSITIONAL ENCODING
    // ==========================================
    /// Rotary Position Embedding
    RoPE {
        theta: f32,
        max_seq_len: usize,
        rotary_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
    },

    /// ALiBi (Attention with Linear Biases)
    ALiBi {
        num_heads: usize,
        max_seq_len: usize,
    },

    /// Partial Rotary Position Embedding (GPT-NeoX style)
    /// Only applies rotation to a fraction of dimensions
    PartialRoPE {
        theta: f32,
        max_seq_len: usize,
        rotary_dim: usize,
        /// Fraction of dimensions to rotate (e.g., 0.25 for GPT-NeoX)
        rotary_pct: f32,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
    },

    /// Fused RoPE + Flash Attention (deep kernel fusion, D041).
    /// Applies rotate_half RoPE to Q and K during the FlashAttention load,
    /// eliminating separate RoPE kernel launches. GQA-aware.
    /// Inputs: [q_in (pre-RoPE), k_in (pre-RoPE), v_in]
    /// Output: [attn_out]
    /// The cos/sin cache is created internally by the CUDA dispatch (same as RoPE).
    FusedRopeFlashAttention {
        theta: f32,
        max_seq_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        causal: bool,
        start_pos: usize,
    },

    /// Dynamic NTK-aware RoPE scaling (InternLM style)
    /// Extends context length via dynamic scaling
    DynamicNTKRoPE {
        theta: f32,
        max_seq_len: usize,
        rotary_dim: usize,
        /// Base scaling factor
        scaling_factor: f32,
        /// NTK alpha parameter for frequency adjustment
        ntk_alpha: f32,
    },

    // ==========================================
    // EMBEDDING OPS
    // ==========================================
    /// Embedding lookup: token_ids -> embeddings
    /// Input: token_ids [batch_size, seq_len] (U32 for proper integer semantics, or F32 for legacy)
    /// Weight: embedding_table [vocab_size, hidden_size]
    /// Output: embeddings [batch_size, seq_len, hidden_size]
    EmbeddingLookup {
        vocab_size: usize,
        hidden_size: usize,
    },

    // ==========================================
    // POOLING OPS (Embedding Models)
    // ==========================================
    /// Mean pooling over sequence dimension
    /// Input: [batch, seq_len, hidden_dim]
    /// Mask: [batch, seq_len] (optional attention mask)
    /// Output: [batch, hidden_dim]
    MeanPooling { seq_len: usize, hidden_dim: usize },

    /// CLS token extraction (BERT-style pooling)
    /// Extracts the first token's representation
    /// Input: [batch, seq_len, hidden_dim]
    /// Output: [batch, hidden_dim]
    CLSPooling { hidden_dim: usize },

    /// Last token pooling (decoder-only embedding models)
    /// Extracts the last non-padding token's representation
    /// Input: [batch, seq_len, hidden_dim]
    /// Output: [batch, hidden_dim]
    LastTokenPooling { hidden_dim: usize },

    /// L2 Normalization
    /// Normalizes vectors to unit length
    /// Input: [batch, dim]
    /// Output: [batch, dim] (normalized)
    L2Normalize { dim: usize, eps: f32 },

    /// Matryoshka dimension slicing
    /// Truncates embeddings to smaller dimensions
    /// Input: [batch, full_dim]
    /// Output: [batch, target_dim]
    MatryoshkaSlice { full_dim: usize, target_dim: usize },

    // ==========================================
    // TENSOR MANIPULATION OPS
    // ==========================================
    /// Im2Col - reshape image patches for efficient convolution/patch extraction
    /// Used for ViT patch embedding
    Im2Col {
        kernel_h: usize,
        kernel_w: usize,
        stride_h: usize,
        stride_w: usize,
        pad_h: usize,
        pad_w: usize,
    },

    /// Concatenate tensors along an axis
    Concat { axis: usize },

    /// Split tensor along an axis
    Split { axis: usize, num_splits: usize },

    /// Reshape tensor (no data movement, just view change)
    Reshape { new_shape: Vec<usize> },

    /// Transpose tensor dimensions
    Transpose { perm: Vec<usize> },

    // ==========================================
    // COMMUNICATION OPS (Multi-GPU)
    // ==========================================
    /// All-Reduce across GPUs
    AllReduce { op: ReductionOp, size: usize },

    /// All-Gather
    AllGather { size: usize },

    /// Reduce-Scatter
    ReduceScatter { op: ReductionOp, size: usize },

    /// Point-to-point send
    P2PSend { target_rank: usize, size: usize },

    /// Point-to-point receive
    P2PRecv { source_rank: usize, size: usize },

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
    MoeCombine { num_experts: usize, top_k: usize },

    /// DeepSeek-style fine-grained MoE Routing
    /// Features shared experts and finer-grained expert segmentation
    DeepSeekMoeRouting {
        /// Total number of routed experts (e.g., 256)
        num_experts: usize,
        /// Number of shared experts that always activate (e.g., 1)
        num_shared_experts: usize,
        /// Number of routed experts selected per token (e.g., 6-8)
        top_k: usize,
        /// Capacity factor for load balancing
        capacity_factor: f32,
        /// Scaling factor for routed expert outputs
        routed_scaling_factor: f32,
    },

    /// Shared expert computation (DeepSeek MoE)
    /// Always-active experts that process all tokens
    SharedExpertCompute {
        num_shared_experts: usize,
        hidden_size: usize,
        intermediate_size: usize,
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
    GreedySample { vocab_size: usize },

    /// Beam search
    BeamSearchSample { vocab_size: usize, beam_size: usize },

    // ==========================================
    // QUANTIZATION OPS
    // ==========================================
    /// Quantize tensor from FP32 to INT8/INT4
    Quantize {
        size: usize,
        bits: u8, // 4 or 8
        symmetric: bool,
    },

    /// Dequantize tensor from INT8/INT4 to FP32
    Dequantize {
        size: usize,
        bits: u8, // 4 or 8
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
    // FP8 QUANTIZATION OPS
    // ==========================================
    /// FP8 Quantization (FP32/FP16/BF16 -> FP8)
    /// Supports E4M3 and E5M2 formats with block-wise scaling
    Fp8Quantize {
        size: usize,
        /// Block size for scaling (typically 32-128)
        block_size: usize,
        /// true = E4M3 (higher precision), false = E5M2 (larger range)
        is_e4m3: bool,
    },

    /// FP8 Dequantization (FP8 -> FP32)
    Fp8Dequantize {
        size: usize,
        block_size: usize,
        is_e4m3: bool,
    },

    /// FP8 GEMM with block-wise scaling
    /// C = dequant(A_fp8) @ dequant(B_fp8)
    GemmFp8 {
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        block_size: usize,
        is_e4m3: bool,
    },

    /// FP8 GEMM via cuBLASLt (Hopper-optimized)
    /// Uses CUDA_R_8F_E4M3 / CUDA_R_8F_E5M2 with FP32 accumulation
    Fp8Gemm {
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
        /// true = E4M3, false = E5M2
        is_e4m3: bool,
    },

    /// FP8 FlashAttention (Hopper-optimized)
    /// Q/K/V in FP8, accumulation in FP32
    Fp8FlashAttention {
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        causal: bool,
        num_kv_heads: Option<usize>,
    },

    /// BF16 FlashAttention (Ampere+/Hopper)
    /// Uses __nv_bfloat16 with vectorized loads/stores
    Bf16FlashAttention {
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        causal: bool,
        num_kv_heads: Option<usize>,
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
        size: usize,       // Total elements
        bits: u8,          // 4 or 8
        group_size: usize, // 128 typical
    },

    /// Fused AWQ GEMM: Dequantize + GEMM in one kernel
    /// Faster than separate dequant + gemm
    AwqGemm {
        m: usize,
        n: usize,
        k: usize,
        bits: u8,          // 4 or 8
        group_size: usize, // 128
    },

    /// GPTQ INT4 dequantization
    /// Input: quantized weights [out_features * in_features / 2] (INT4 packed)
    ///        scales [out_features, in_features / group_size]
    ///        zeros [out_features, in_features / group_size] (optional)
    /// Output: dequantized weights [out_features, in_features] (FP32)
    GptqDequantizeInt4 {
        out_features: usize,
        in_features: usize,
        group_size: usize,
        symmetric: bool,
    },

    /// GPTQ INT8 dequantization
    GptqDequantizeInt8 {
        out_features: usize,
        in_features: usize,
        group_size: usize,
        symmetric: bool,
    },

    /// Fused GPTQ GEMM: Dequantize + GEMM in one kernel
    GptqGemmInt4 {
        in_features: usize,
        out_features: usize,
        group_size: usize,
        symmetric: bool,
    },

    /// Marlin 4-bit quantized GEMM
    /// High-performance kernel for 4-bit weight inference.
    /// Weights must be pre-packed to Marlin interleaved format.
    MarlinGemm {
        m: usize,
        n: usize,
        k: usize,
        group_size: usize,
    },

    // ==========================================
    // VISION ENCODER OPS
    // ==========================================
    /// Patch Embedding: Convert image patches to embeddings
    /// Input: [batch, channels, height, width]
    /// Output: [batch, num_patches, hidden_dim]
    PatchEmbed {
        image_size: usize,  // 224
        patch_size: usize,  // 16
        in_channels: usize, // 3 (RGB)
        hidden_dim: usize,  // 768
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
        sample_rate: usize, // 16000
        n_fft: usize,       // 400
        hop_length: usize,  // 160
        n_mels: usize,      // 80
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
        num_queries: usize, // 64
        dim: usize,         // 768
        num_heads: usize,   // 12
        num_layers: usize,  // 6
    },

    // ==========================================
    // STATE-SPACE MODEL OPS (Mamba)
    // ==========================================
    /// Selective Scan (Mamba-1 core operation)
    /// The key innovation of Mamba: input-dependent state transitions
    /// Implements: h_t = A_bar * h_{t-1} + B_bar * x_t; y_t = C * h_t
    /// where A_bar, B_bar are discretized from continuous params
    /// Input: x [batch, seq_len, d_inner], dt [batch, seq_len, d_inner]
    ///        A [d_inner, d_state], B [batch, seq_len, d_state], C [batch, seq_len, d_state]
    /// Output: y [batch, seq_len, d_inner]
    SelectiveScan {
        d_model: usize, // Model dimension (e.g., 768)
        d_state: usize, // SSM state dimension (typically 16)
        d_inner: usize, // Inner dimension (d_model * expand)
        d_conv: usize,  // Conv kernel size (typically 4)
        expand: usize,  // Expansion factor (typically 2)
    },

    /// SSM Discretization (Mamba-1)
    /// Converts continuous SSM parameters (A, B) to discrete (A_bar, B_bar)
    /// Uses zero-order hold (ZOH) discretization
    /// Input: dt [batch, seq_len, d_inner], A [d_inner, d_state], B [batch, seq_len, d_state]
    /// Output: A_bar [batch, seq_len, d_inner, d_state], B_bar [batch, seq_len, d_inner, d_state]
    SSMDiscretize {
        d_state: usize, // State dimension
        d_inner: usize, // Inner dimension
        dt_rank: usize, // Rank for delta projection (typically d_model / 16)
    },

    /// Causal 1D Convolution (Mamba-1)
    /// Short convolution before SSM for local context
    /// Input: x [batch, d_inner, seq_len]
    /// Output: y [batch, d_inner, seq_len]
    CausalConv1D {
        in_channels: usize, // d_inner
        kernel_size: usize, // Typically 4
        groups: usize,      // Typically same as in_channels (depthwise)
    },

    /// Mamba Gate (Mamba-1)
    /// Final gating: output = ssm_output * silu(z)
    /// Input: ssm_out [batch, seq_len, d_inner], z [batch, seq_len, d_inner]
    /// Output: [batch, seq_len, d_inner]
    MambaGate { d_inner: usize },

    /// Structured State-Space Duality (Mamba-2)
    /// Core operation of Mamba-2 with head structure for parallelism
    /// Uses chunked computation for efficient GPU implementation
    /// Input: x [batch, seq_len, d_model]
    /// Output: y [batch, seq_len, d_model]
    SSD {
        d_model: usize,    // Model dimension
        d_state: usize,    // State dimension per head (typically 64-128)
        nheads: usize,     // Number of heads
        headdim: usize,    // Dimension per head
        chunk_size: usize, // Chunk size for parallel scan (typically 256)
    },

    /// Chunked Parallel Scan (Mamba-2)
    /// GPU-efficient scan using chunking for Mamba-2 SSD
    /// Computes intra-chunk in parallel, then inter-chunk sequentially
    /// Input: x [batch, nchunks, chunk_size, headdim], states [batch, nheads, d_state]
    /// Output: y [batch, nchunks, chunk_size, headdim]
    ChunkedScan {
        d_state: usize,    // State dimension
        chunk_size: usize, // Size of each chunk
        nheads: usize,     // Number of heads
    },

    // ==========================================
    // MODERN ATTENTION VARIANTS
    // ==========================================
    /// Grouped-Query Attention (GQA)
    /// Used by Llama-2/3/4, Mistral, etc. where K,V heads < Q heads
    GQA {
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        causal: bool,
    },

    /// Multi-Query Attention (MQA)
    /// Single K,V head shared across all Q heads (used by PaLM, Falcon)
    MQA {
        num_q_heads: usize,
        head_dim: usize,
        seq_len: usize,
        causal: bool,
    },

    /// Cross-Attention (encoder-decoder, multimodal)
    /// Q from one source, K/V from another
    CrossAttention {
        num_heads: usize,
        head_dim: usize,
        q_seq_len: usize,
        kv_seq_len: usize,
    },

    /// FlashAttention-3 (Hopper-optimized)
    /// Leverages TMA and async warpgroup MMA on H100
    FlashAttention3 {
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        causal: bool,
    },

    /// Paged Flash Attention with KV block table
    /// Integrates PagedAttention with Flash Attention for production serving
    PagedFlashAttention {
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        max_num_blocks_per_seq: usize,
        causal: bool,
    },

    /// PagedAttention v2 (high-performance split-KV)
    /// Production-grade PagedAttention with warp-level parallelism and
    /// shared-memory Q tile reuse.  Supports FP16/BF16 and variable-length
    /// sequences via cu_seqlens-style indexing.
    PagedAttentionV2 {
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        num_blocks: usize,
        max_num_blocks_per_seq: usize,
        causal: bool,
        use_split_kv: bool,
        num_splits: Option<usize>,
        /// Index into the 4D KV cache's layer dim. The native dispatch forwards
        /// this to the paged kernel / scatter kernel so multi-layer models read
        /// and write the correct layer (the prior dispatch hardcoded `0`).
        layer_idx: usize,
        /// Number of Q rows for this step. `> 1` selects the prefill branch
        /// (scatter K/V into the 4D cache + causal flash attention over the
        /// transient K/V); `== 1` selects the decode branch (scatter the single
        /// new token's K/V + paged attention reading the full 4D cache). Also
        /// drives the prefill/decode shape morph in `prepare_for_prefill`.
        seq_len: usize,
    },

    // ==========================================
    // POSITIONAL ENCODING - MODERN VARIANTS
    // ==========================================
    /// YaRN RoPE scaling (used for extended context)
    /// Yet another RoPE extensioN method for dynamic context extension
    YarnRoPE {
        theta: f32,
        max_seq_len: usize,
        rotary_dim: usize,
        scaling_factor: f32,
        original_max_seq_len: usize,
    },

    /// Llama-3 RoPE with frequency scaling
    /// Supports the 8x and 16x context extension used by Llama-3.1
    Llama3RoPE {
        theta: f32,
        max_seq_len: usize,
        rotary_dim: usize,
        scaling_factor: f32,
        low_freq_factor: f32,
        high_freq_factor: f32,
    },

    // ==========================================
    // FUSION OPS - PRODUCTION
    // ==========================================
    /// Fused RmsNorm + GEMM + ResidualAdd
    /// Eliminates two memory round-trips vs unfused
    FusedRmsNormGemmResidual {
        eps: f32,
        hidden_size: usize,
        m: usize,
        n: usize,
        k: usize,
    },

    /// Fused GEMM + Bias + GELU
    /// Common in GPT-style and Gemma models
    FusedGemmBiasGelu { m: usize, n: usize, k: usize },

    /// Fused GEMM + SiLU (Swish) Gating
    /// Combines gate projection, up projection, SiLU, and multiply
    /// Used in Llama, Mistral, Qwen, etc.
    FusedGemmSwiglu {
        m: usize,
        n: usize,
        k: usize,
        intermediate_size: usize,
    },

    // ==========================================
    // AUDIO / SPEECH OPS
    // ==========================================
    /// Whisper-style audio encoder attention
    /// Includes sinusoidal position encoding
    WhisperAttention {
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        is_decoder: bool,
    },

    /// Conv1D with causal padding (Whisper/GPT-style)
    CausalConv1DGeneral {
        in_channels: usize,
        out_channels: usize,
        kernel_size: usize,
        dilation: usize,
    },

    // ==========================================
    // SAMPLING - ADVANCED
    // ==========================================
    /// Min-P sampling (dynamic threshold based on top probability)
    /// More effective than top-p for varied probability distributions
    MinPSample {
        vocab_size: usize,
        min_p: f32,
        temperature: f32,
    },

    /// Eta-cutoff sampling
    /// Adaptive sampling that balances diversity and coherence
    EtaCutoffSample {
        vocab_size: usize,
        eta: f32,
        temperature: f32,
    },

    /// Penalty sampling with repetition/frequency/presence penalties
    PenaltySample {
        vocab_size: usize,
        temperature: f32,
        presence_penalty: f32,
        frequency_penalty: f32,
        repetition_penalty: f32,
    },

    // ==========================================
    // KV CACHE OPS
    // ==========================================
    /// KV cache update: append new K/V to existing cache
    KVCacheUpdate {
        num_layers: usize,
        num_heads: usize,
        head_dim: usize,
        block_size: usize,
    },

    /// KV cache rotation (RoPE applied during cache update)
    /// Used in streaming inference where positions shift
    KVCacheRotate {
        num_layers: usize,
        num_heads: usize,
        head_dim: usize,
        rotary_dim: usize,
    },

    // ==========================================
    // TURBOQUANT OPS (KV Cache Compression)
    // ==========================================
    /// TurboQuant KV cache quantization
    /// Applies random rotation + optimal codebook quantization
    /// Compresses KV cache from FP16 to 3-4 bits per element
    /// Input: vectors [num_vectors, dim] (FP16/FP32)
    /// Output: indices [num_vectors, dim] (uint8), norms [num_vectors] (FP32)
    TqQuantize {
        dim: usize,
        bits: u8,
        residual_window: usize,
    },

    /// TurboQuant KV cache dequantization
    /// Reconstructs approximate vectors from compressed indices + norms
    /// Output quality is near-identical at 4-bit, minor artifacts at 3-bit
    /// Input: indices [num_vectors, dim] (uint8), norms [num_vectors] (FP32)
    /// Output: vectors [num_vectors, dim] (FP16/FP32)
    TqDequantize { dim: usize, bits: u8 },

    /// TurboQuant fused GEMM with dequantization
    /// Computes attention scores directly from compressed KV cache
    /// Avoids materializing full dequantized K/V matrices
    /// q @ TqDequantize(k_indices, k_norms) in one fused kernel
    TqGemm {
        m: usize,
        n: usize,
        k: usize,
        dim: usize,
        bits: u8,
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
                num_kv_heads: None,
            },
        );

        matches!(op.op_type, MicroOpType::FlashAttention { .. });
    }
}
