//! CUDA FFI bindings
//!
//! Low-level FFI declarations for CUDA kernels.

use std::os::raw::{c_float, c_int, c_void};

// Opaque types for CUDA handles
#[repr(C)]
pub struct CudaStream {
    _private: [u8; 0],
}

#[repr(C)]
pub struct CublasHandle {
    _private: [u8; 0],
}

pub type CudaStreamT = *mut CudaStream;
pub type CublasHandleT = *mut CublasHandle;

/// Opaque CUDA IPC memory handle (cudaIpcMemHandle_t)
#[repr(C)]
pub struct CudaIpcMemHandle {
    _private: [u8; 64],
}
pub type CudaIpcMemHandleT = *mut CudaIpcMemHandle;

#[repr(C)]
pub struct CublasLtHandle {
    _private: [u8; 0],
}
pub type CublasLtHandleT = *mut CublasLtHandle;

#[repr(C)]
pub struct CudaGraph {
    _private: [u8; 0],
}
pub type CudaGraphT = *mut CudaGraph;

#[repr(C)]
pub struct CudaGraphExec {
    _private: [u8; 0],
}
pub type CudaGraphExecT = *mut CudaGraphExec;

#[cfg(feature = "cuda")]
extern "C" {
    // ========================================================================
    // Flash Attention
    // ========================================================================

    /// Launch Flash Attention kernel (FP32)
    pub fn launch_flash_attention_fp32(
        q: *const c_float,
        k: *const c_float,
        v: *const c_float,
        o: *mut c_float,
        batch_size: c_int,
        num_heads: c_int,
        seq_len: c_int,
        head_dim: c_int,
        scale: c_float,
        causal: bool,
        stream: CudaStreamT,
    );

    /// Launch Flash Attention kernel (FP16)
    pub fn launch_flash_attention_fp16(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        o: *mut c_void,
        batch_size: c_int,
        num_heads: c_int,
        seq_len: c_int,
        head_dim: c_int,
        scale: c_float,
        causal: bool,
        stream: CudaStreamT,
    );

    /// Launch correctness-first flattened attention kernel (FP32)
    pub fn launch_flattened_attention_gqa_fp32(
        q: *const c_float,
        k: *const c_float,
        v: *const c_float,
        o: *mut c_float,
        batch_size: c_int,
        q_seq_len: c_int,
        kv_seq_len: c_int,
        num_q_heads: c_int,
        num_kv_heads: c_int,
        head_dim: c_int,
        causal: bool,
        stream: CudaStreamT,
    );

    // ========================================================================
    // KV Cache + Decode Attention
    // ========================================================================

    /// Append new K/V rows to the GPU-resident KV cache (FP32).
    ///
    /// `new_k` / `new_v` have layout `[batch, seq_len, kv_hidden]`.
    /// The cache has layout `[batch, max_seq_len, kv_hidden]`.
    /// New rows are written starting at position `cache_seq_len`.
    pub fn launch_kv_cache_append_fp32(
        new_k: *const c_float,
        new_v: *const c_float,
        key_cache: *mut c_float,
        value_cache: *mut c_float,
        batch_size: c_int,
        seq_len: c_int,
        cache_seq_len: c_int,
        kv_hidden: c_int,
        max_seq_len: c_int,
        stream: CudaStreamT,
    );

    /// Launch decode-mode flattened attention with KV cache (FP32, GQA).
    ///
    /// Q:  `[batch, q_seq_len, num_q_heads * head_dim]`
    /// K_cache / V_cache: `[batch, max_seq_len, num_kv_heads * head_dim]`
    /// O:  `[batch, q_seq_len, num_q_heads * head_dim]`
    ///
    /// `kv_seq_len` is the number of valid rows in the cache (after append).
    pub fn launch_flattened_attention_decode_gqa_fp32(
        q: *const c_float,
        k_cache: *const c_float,
        v_cache: *const c_float,
        o: *mut c_float,
        batch_size: c_int,
        q_seq_len: c_int,
        kv_seq_len: c_int,
        num_q_heads: c_int,
        num_kv_heads: c_int,
        head_dim: c_int,
        causal: bool,
        max_seq_len: c_int,
        stream: CudaStreamT,
    );

    // ========================================================================
    // Fused Kernels
    // ========================================================================

    /// GEMM + Bias + GELU (FP32)
    pub fn gemm_bias_gelu_fp32(
        handle: CublasHandleT,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: c_float,
        a: *const c_float,
        b: *const c_float,
        bias: *const c_float,
        c: *mut c_float,
        stream: CudaStreamT,
    );

    /// GEMM + Bias + GELU (FP16)
    pub fn gemm_bias_gelu_fp16(
        handle: CublasHandleT,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: c_float,
        a: *const c_void,
        b: *const c_void,
        bias: *const c_void,
        c: *mut c_void,
        stream: CudaStreamT,
    );

    /// RMSNorm (FP32)
    pub fn launch_rmsnorm_fp32(
        input: *const c_float,
        weight: *const c_float,
        output: *mut c_float,
        batch_size: c_int,
        seq_len: c_int,
        hidden_size: c_int,
        eps: c_float,
        stream: CudaStreamT,
    );

    pub fn launch_rmsnorm_unweighted_fp32(
        input: *const c_float,
        output: *mut c_float,
        batch_size: c_int,
        seq_len: c_int,
        hidden_size: c_int,
        eps: c_float,
        stream: CudaStreamT,
    );

    /// LayerNorm (FP32)
    pub fn launch_layernorm_fp32(
        input: *const c_float,
        weight: *const c_float,
        bias: *const c_float,
        output: *mut c_float,
        batch_size: c_int,
        seq_len: c_int,
        hidden_size: c_int,
        eps: c_float,
        stream: CudaStreamT,
    );

    /// GEMM + Bias (FP32) - No activation
    pub fn gemm_bias_fp32(
        handle: CublasHandleT,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: c_float,
        a: *const c_float,
        b: *const c_float,
        bias: *const c_float,
        c: *mut c_float,
        stream: CudaStreamT,
    );

    /// GEMM + Bias (FP16) - No activation
    pub fn gemm_bias_fp16(
        handle: CublasHandleT,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: c_float,
        a: *const c_void,
        b: *const c_void,
        bias: *const c_void,
        c: *mut c_void,
        stream: CudaStreamT,
    );

    // ========================================================================
    // Fused RMSNorm + GEMM
    // ========================================================================

    /// Fused RMSNorm + GEMM (FP32)
    /// output = RMSNorm(input, gamma) @ weight
    pub fn fused_rmsnorm_gemm_fp32(
        handle: CublasHandleT,
        input: *const c_float,
        gamma: *const c_float,
        weight: *const c_float,
        output: *mut c_float,
        temp: *mut c_float,
        m: c_int,
        k: c_int,
        n: c_int,
        eps: c_float,
        stream: CudaStreamT,
    );

    /// Fused RMSNorm + GEMM (FP16)
    pub fn fused_rmsnorm_gemm_fp16(
        handle: CublasHandleT,
        input: *const c_void,
        gamma: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        temp: *mut c_void,
        m: c_int,
        k: c_int,
        n: c_int,
        eps: c_float,
        stream: CudaStreamT,
    );

    /// RMSNorm prepare for GEMM (standalone)
    pub fn launch_rmsnorm_gemm_prepare_fp32(
        input: *const c_float,
        gamma: *const c_float,
        normalized: *mut c_float,
        m: c_int,
        k: c_int,
        eps: c_float,
        stream: CudaStreamT,
    );

    // ========================================================================
    // Fused QKV Projection
    // ========================================================================

    /// Fused QKV Projection (FP32)
    /// qkv = input @ wqkv
    pub fn fused_qkv_projection_fp32(
        handle: CublasHandleT,
        input: *const c_float,
        wqkv: *const c_float,
        qkv: *mut c_float,
        m: c_int,
        hidden: c_int,
        qkv_dim: c_int,
        stream: CudaStreamT,
    );

    /// Fused QKV Projection (FP16)
    pub fn fused_qkv_projection_fp16(
        handle: CublasHandleT,
        input: *const c_void,
        wqkv: *const c_void,
        qkv: *mut c_void,
        m: c_int,
        hidden: c_int,
        qkv_dim: c_int,
        stream: CudaStreamT,
    );

    /// Fused QKV Projection with Bias (FP32)
    pub fn fused_qkv_projection_bias_fp32(
        handle: CublasHandleT,
        input: *const c_float,
        wqkv: *const c_float,
        bias: *const c_float,
        qkv: *mut c_float,
        m: c_int,
        hidden: c_int,
        qkv_dim: c_int,
        stream: CudaStreamT,
    );

    /// Fused QKV Projection with Bias (FP16)
    pub fn fused_qkv_projection_bias_fp16(
        handle: CublasHandleT,
        input: *const c_void,
        wqkv: *const c_void,
        bias: *const c_void,
        qkv: *mut c_void,
        m: c_int,
        hidden: c_int,
        qkv_dim: c_int,
        stream: CudaStreamT,
    );

    /// Split QKV into Q, K, V (FP32)
    pub fn launch_split_qkv_fp32(
        qkv: *const c_float,
        q: *mut c_float,
        k: *mut c_float,
        v: *mut c_float,
        m: c_int,
        q_dim: c_int,
        k_dim: c_int,
        v_dim: c_int,
        stream: CudaStreamT,
    );

    /// Split QKV into Q, K, V (FP16)
    pub fn launch_split_qkv_fp16(
        qkv: *const c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        m: c_int,
        q_dim: c_int,
        k_dim: c_int,
        v_dim: c_int,
        stream: CudaStreamT,
    );

    /// Full Fused QKV: Projection + Split (FP32)
    pub fn fused_qkv_full_fp32(
        handle: CublasHandleT,
        input: *const c_float,
        wqkv: *const c_float,
        qkv_temp: *mut c_float,
        q: *mut c_float,
        k: *mut c_float,
        v: *mut c_float,
        m: c_int,
        hidden: c_int,
        q_dim: c_int,
        k_dim: c_int,
        v_dim: c_int,
        stream: CudaStreamT,
    );

    /// Full Fused QKV: Projection + Split (FP16)
    pub fn fused_qkv_full_fp16(
        handle: CublasHandleT,
        input: *const c_void,
        wqkv: *const c_void,
        qkv_temp: *mut c_void,
        q: *mut c_void,
        k: *mut c_void,
        v: *mut c_void,
        m: c_int,
        hidden: c_int,
        q_dim: c_int,
        k_dim: c_int,
        v_dim: c_int,
        stream: CudaStreamT,
    );

    // ========================================================================
    // RoPE (Rotary Position Embedding)
    // ========================================================================

    /// Precompute RoPE cache (FP32)
    pub fn precompute_rope_cache_fp32_launch(
        cos_cache: *mut c_float,
        sin_cache: *mut c_float,
        max_seq_len: c_int,
        head_dim: c_int,
        base: c_float,
        stream: CudaStreamT,
    );

    /// Precompute RoPE cache (FP16)
    pub fn precompute_rope_cache_fp16_launch(
        cos_cache: *mut c_void,
        sin_cache: *mut c_void,
        max_seq_len: c_int,
        head_dim: c_int,
        base: c_float,
        stream: CudaStreamT,
    );

    /// Apply RoPE (FP32)
    pub fn launch_rope_fp32(
        input: *const c_float,
        output: *mut c_float,
        cos_cache: *const c_float,
        sin_cache: *const c_float,
        batch_size: c_int,
        seq_len: c_int,
        num_heads: c_int,
        head_dim: c_int,
        stream: CudaStreamT,
    );

    /// Apply RoPE (FP16)
    pub fn launch_rope_fp16(
        input: *const c_void,
        output: *mut c_void,
        cos_cache: *const c_void,
        sin_cache: *const c_void,
        batch_size: c_int,
        seq_len: c_int,
        num_heads: c_int,
        head_dim: c_int,
        stream: CudaStreamT,
    );

    // ========================================================================
    // CUDA Runtime API
    // ========================================================================

    pub fn cudaMalloc(devPtr: *mut *mut c_void, size: usize) -> c_int;
    pub fn cudaFree(devPtr: *mut c_void) -> c_int;
    pub fn cudaMemcpy(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: c_int,
    ) -> c_int;
    pub fn cudaMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        count: usize,
        kind: c_int,
        stream: CudaStreamT,
    ) -> c_int;
    pub fn cudaStreamCreate(pStream: *mut CudaStreamT) -> c_int;
    pub fn cudaStreamDestroy(stream: CudaStreamT) -> c_int;
    pub fn cudaStreamSynchronize(stream: CudaStreamT) -> c_int;
    pub fn cudaGetLastError() -> c_int;
    pub fn cudaGetErrorString(error: c_int) -> *const i8;
    pub fn cudaDeviceSynchronize() -> c_int;

    // ========================================================================
    // cuBLAS API
    // ========================================================================

    pub fn cublasCreate_v2(handle: *mut CublasHandleT) -> c_int;
    pub fn cublasDestroy_v2(handle: CublasHandleT) -> c_int;
    pub fn cublasSetStream_v2(handle: CublasHandleT, stream: CudaStreamT) -> c_int;

    pub fn cublasSgemm_v2(
        handle: CublasHandleT,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_float,
        a: *const c_float,
        lda: c_int,
        b: *const c_float,
        ldb: c_int,
        beta: *const c_float,
        c: *mut c_float,
        ldc: c_int,
    ) -> c_int;

    pub fn cublasHgemm(
        handle: CublasHandleT,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        a: *const c_void,
        lda: c_int,
        b: *const c_void,
        ldb: c_int,
        beta: *const c_void,
        c: *mut c_void,
        ldc: c_int,
    ) -> c_int;

    /// Extended GEMM with explicit data types (supports FP16, BF16, mixed precision).
    /// Requires cuBLAS 9.0+.
    pub fn cublasGemmEx(
        handle: CublasHandleT,
        transa: c_int,
        transb: c_int,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_void,
        A: *const c_void,
        Atype: c_int,
        lda: c_int,
        B: *const c_void,
        Btype: c_int,
        ldb: c_int,
        beta: *const c_void,
        C: *mut c_void,
        Ctype: c_int,
        ldc: c_int,
        computeType: c_int,
        algo: c_int,
    ) -> c_int;

    /// Set the math mode for a cuBLAS handle.
    /// CUBLAS_TENSOR_OP_MATH enables tensor core usage where possible.
    pub fn cublasSetMathMode(handle: CublasHandleT, mode: c_int) -> c_int;

    pub fn launch_embedding_lookup_u32_f32(
        token_ids: *const u32,
        embedding_table: *const c_float,
        output: *mut c_float,
        num_tokens: c_int,
        vocab_size: c_int,
        hidden_size: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_elementwise_binary_fp32(
        a: *const c_float,
        b: *const c_float,
        output: *mut c_float,
        a_rows: c_int,
        b_rows: c_int,
        cols: c_int,
        op_type: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_swiglu_fp32(
        gate: *const c_float,
        up: *const c_float,
        output: *mut c_float,
        rows: c_int,
        cols: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_geglu_fp32(
        gate: *const c_float,
        up: *const c_float,
        output: *mut c_float,
        rows: c_int,
        cols: c_int,
        stream: CudaStreamT,
    );

    // ========================================================================
    // Partial RoPE
    // ========================================================================
    pub fn precompute_partial_rope_cache_fp32_launch(
        cos_cache: *mut c_float,
        sin_cache: *mut c_float,
        max_seq_len: c_int,
        rotary_dim: c_int,
        base: c_float,
        stream: CudaStreamT,
    );

    pub fn launch_partial_rope_fp32(
        input: *const c_float,
        output: *mut c_float,
        cos_cache: *const c_float,
        sin_cache: *const c_float,
        batch_size: c_int,
        seq_len: c_int,
        num_heads: c_int,
        head_dim: c_int,
        rotary_dim: c_int,
        stream: CudaStreamT,
    );

    // ========================================================================
    // ALiBi
    // ========================================================================
    pub fn launch_alibi_bias_fp32(
        bias: *mut c_float,
        slopes: *const c_float,
        num_heads: c_int,
        seq_len: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_alibi_precompute_slopes_fp32(
        slopes: *mut c_float,
        num_heads: c_int,
        stream: CudaStreamT,
    );

    // ========================================================================
    // MoE
    // ========================================================================
    pub fn launch_moe_routing_fp32(
        gate_logits: *const c_float,
        expert_indices: *mut c_int,
        expert_weights: *mut c_float,
        num_tokens: c_int,
        num_experts: c_int,
        top_k: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_moe_combine_fp32(
        expert_outputs: *const c_float,
        expert_weights: *const c_float,
        combined: *mut c_float,
        num_tokens: c_int,
        top_k: c_int,
        hidden_size: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_deepseek_moe_routing_fp32(
        gate_logits: *const c_float,
        routed_indices: *mut c_int,
        routed_weights: *mut c_float,
        num_tokens: c_int,
        num_routed_experts: c_int,
        top_k: c_int,
        stream: CudaStreamT,
    );

    // ========================================================================
    // TurboQuant
    // ========================================================================
    pub fn launch_turboquant_quantize_fp32(
        input: *const c_float,
        rotation: *const c_float,
        codebook: *const c_float,
        indices: *mut u8,
        norms: *mut c_float,
        num_vectors: c_int,
        dim: c_int,
        codebook_size: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_turboquant_dequantize_fp32(
        indices: *const u8,
        rotation: *const c_float,
        codebook: *const c_float,
        norms: *const c_float,
        output: *mut c_float,
        num_vectors: c_int,
        dim: c_int,
        codebook_size: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_turboquant_attention_qk_fp32(
        query: *const c_float,
        k_indices: *const u8,
        k_norms: *const c_float,
        codebook: *const c_float,
        scores: *mut c_float,
        num_q: c_int,
        seq_len: c_int,
        dim: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_turboquant_attention_v_fp32(
        attn_weights: *const c_float,
        v_indices: *const u8,
        v_norms: *const c_float,
        codebook: *const c_float,
        output: *mut c_float,
        num_q: c_int,
        seq_len: c_int,
        dim: c_int,
        stream: CudaStreamT,
    );

    // ========================================================================
    // PagedAttention V2
    // ========================================================================
    pub fn launch_paged_attention_v2_fp32(
        output: *mut c_float,
        query: *const c_float,
        key_cache: *const c_float,
        value_cache: *const c_float,
        block_tables: *const c_int,
        seq_lens: *const c_int,
        batch_size: c_int,
        layer_idx: c_int,
        num_heads: c_int,
        head_dim: c_int,
        num_blocks: c_int,
        max_num_blocks_per_seq: c_int,
        scale: c_float,
        block_size: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_paged_attention_v2_fp16(
        output: *mut c_void,
        query: *const c_void,
        key_cache: *const c_void,
        value_cache: *const c_void,
        block_tables: *const c_int,
        seq_lens: *const c_int,
        batch_size: c_int,
        layer_idx: c_int,
        num_heads: c_int,
        head_dim: c_int,
        num_blocks: c_int,
        max_num_blocks_per_seq: c_int,
        scale: c_float,
        block_size: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_paged_attention_v2_bf16(
        output: *mut c_void,
        query: *const c_void,
        key_cache: *const c_void,
        value_cache: *const c_void,
        block_tables: *const c_int,
        seq_lens: *const c_int,
        batch_size: c_int,
        layer_idx: c_int,
        num_heads: c_int,
        head_dim: c_int,
        num_blocks: c_int,
        max_num_blocks_per_seq: c_int,
        scale: c_float,
        block_size: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_paged_attention_v2_split_kv_fp32(
        output: *mut c_float,
        query: *const c_float,
        key_cache: *const c_float,
        value_cache: *const c_float,
        block_tables: *const c_int,
        seq_lens: *const c_int,
        batch_size: c_int,
        layer_idx: c_int,
        num_heads: c_int,
        head_dim: c_int,
        num_blocks: c_int,
        max_num_blocks_per_seq: c_int,
        scale: c_float,
        block_size: c_int,
        num_splits: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_paged_attention_v2_split_kv_fp16(
        output: *mut c_void,
        query: *const c_void,
        key_cache: *const c_void,
        value_cache: *const c_void,
        block_tables: *const c_int,
        seq_lens: *const c_int,
        batch_size: c_int,
        layer_idx: c_int,
        num_heads: c_int,
        head_dim: c_int,
        num_blocks: c_int,
        max_num_blocks_per_seq: c_int,
        scale: c_float,
        block_size: c_int,
        num_splits: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_paged_attention_v2_split_kv_bf16(
        output: *mut c_void,
        query: *const c_void,
        key_cache: *const c_void,
        value_cache: *const c_void,
        block_tables: *const c_int,
        seq_lens: *const c_int,
        batch_size: c_int,
        layer_idx: c_int,
        num_heads: c_int,
        head_dim: c_int,
        num_blocks: c_int,
        max_num_blocks_per_seq: c_int,
        scale: c_float,
        block_size: c_int,
        num_splits: c_int,
        stream: CudaStreamT,
    );

    // ========================================================================
    // CUDA IPC (Inter-Process Communication) for pipeline parallelism
    // ========================================================================

    /// Opaque IPC memory handle (64-byte struct)
    pub fn cudaIpcGetMemHandle(pHandle: *mut CudaIpcMemHandle, dptr: *mut c_void) -> c_int;
    pub fn cudaIpcOpenMemHandle(
        pdptr: *mut *mut c_void,
        handle: CudaIpcMemHandle,
        flags: c_uint,
    ) -> c_int;
    pub fn cudaIpcCloseMemHandle(dptr: *mut c_void) -> c_int;
}

// CUDA constants
pub const CUDA_SUCCESS: c_int = 0;
pub const CUDA_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const CUDA_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const CUDA_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

pub const CUBLAS_STATUS_SUCCESS: c_int = 0;
pub const CUBLAS_OP_N: c_int = 0;
pub const CUBLAS_OP_T: c_int = 1;

// cuBLAS data types (cudaDataType_t values)
pub const CUDA_R_16F: c_int = 2;    // half (IEEE 754 FP16)
pub const CUDA_R_16BF: c_int = 14;  // bfloat16
pub const CUDA_R_32F: c_int = 0;    // float (IEEE 754 FP32)

// cuBLAS math modes (cublasMath_t values)
pub const CUBLAS_DEFAULT_MATH: c_int = 0;
pub const CUBLAS_TENSOR_OP_MATH: c_int = 1;

// cuBLAS GEMM algorithms (cublasGemmAlgo_t values)
pub const CUBLAS_GEMM_DEFAULT: c_int = -1;
pub const CUBLAS_GEMM_DEFAULT_TENSOR_OP: c_int = 99;

// CUDA Graph constants
pub const CUDA_STREAM_CAPTURE_MODE_GLOBAL: c_int = 0;
pub const CUDA_STREAM_CAPTURE_MODE_THREAD_LOCAL: c_int = 1;
pub const CUDA_STREAM_CAPTURE_MODE_RELAXED: c_int = 2;

// FP8 data types (cudaDataType_t extensions)
pub const CUDA_R_8F_E4M3: c_int = 28; // NVIDIA FP8 E4M3
pub const CUDA_R_8F_E5M2: c_int = 29; // NVIDIA FP8 E5M2

#[cfg(feature = "cuda")]
extern "C" {
    // ========================================================================
    // CUDA Graph API
    // ========================================================================
    pub fn cudaStreamBeginCapture(stream: CudaStreamT, mode: c_int) -> c_int;
    pub fn cudaStreamEndCapture(stream: CudaStreamT, pGraph: *mut CudaGraphT) -> c_int;
    pub fn cudaGraphInstantiate(
        pGraphExec: *mut CudaGraphExecT,
        graph: CudaGraphT,
        pErrorNode: *mut *mut CudaGraph,
        pLogBuffer: *mut i8,
        bufferSize: usize,
    ) -> c_int;
    pub fn cudaGraphLaunch(graphExec: CudaGraphExecT, stream: CudaStreamT) -> c_int;
    pub fn cudaGraphDestroy(graph: CudaGraphT) -> c_int;
    pub fn cudaGraphExecDestroy(graphExec: CudaGraphExecT) -> c_int;

    // ========================================================================
    // cuBLAS-Lt API
    // ========================================================================
    pub fn cublasLtCreate(lightHandle: *mut CublasLtHandleT) -> c_int;
    pub fn cublasLtDestroy(lightHandle: CublasLtHandleT) -> c_int;

    // ========================================================================
    // FP8 GEMM (cuBLAS-Lt wrapper)
    // ========================================================================
    pub fn fp8_gemm_cublaslt(
        handle: CublasLtHandleT,
        trans_a: bool,
        trans_b: bool,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: c_float,
        a: *const c_void,
        a_type: c_int,
        b: *const c_void,
        b_type: c_int,
        beta: c_float,
        c: *mut c_void,
        c_type: c_int,
        stream: CudaStreamT,
    ) -> c_int;

    // ========================================================================
    // FP8 FlashAttention
    // ========================================================================
    pub fn launch_fp8_flash_attention(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        o: *mut c_float,
        batch_size: c_int,
        q_seq_len: c_int,
        kv_seq_len: c_int,
        num_q_heads: c_int,
        num_kv_heads: c_int,
        head_dim: c_int,
        causal: bool,
        stream: CudaStreamT,
    );

    // ========================================================================
    // BF16 FlashAttention
    // ========================================================================
    pub fn launch_bf16_flash_attention(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        o: *mut c_void,
        batch_size: c_int,
        q_seq_len: c_int,
        kv_seq_len: c_int,
        num_q_heads: c_int,
        num_kv_heads: c_int,
        head_dim: c_int,
        causal: bool,
        stream: CudaStreamT,
    );

    // ========================================================================
    // BF16 RMSNorm
    // ========================================================================
    pub fn launch_bf16_rmsnorm(
        input: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        batch_size: c_int,
        seq_len: c_int,
        hidden_size: c_int,
        eps: c_float,
        stream: CudaStreamT,
    );

    // ========================================================================
    // BF16 RoPE
    // ========================================================================
    pub fn launch_bf16_rope(
        input: *const c_void,
        output: *mut c_void,
        cos_cache: *const c_void,
        sin_cache: *const c_void,
        batch_size: c_int,
        seq_len: c_int,
        num_heads: c_int,
        head_dim: c_int,
        stream: CudaStreamT,
    );

    // ========================================================================
    // FP8 conversion kernels
    // ========================================================================
    pub fn launch_fp8_quantize_e4m3(
        input: *const c_float,
        output: *mut u8,
        scale: c_float,
        n: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_fp8_quantize_e5m2(
        input: *const c_float,
        output: *mut u8,
        scale: c_float,
        n: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_fp8_dequantize_e4m3(
        input: *const u8,
        output: *mut c_float,
        scale: c_float,
        n: c_int,
        stream: CudaStreamT,
    );

    pub fn launch_fp8_dequantize_e5m2(
        input: *const u8,
        output: *mut c_float,
        scale: c_float,
        n: c_int,
        stream: CudaStreamT,
    );
}
