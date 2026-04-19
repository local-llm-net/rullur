//! Rullur CPU Backend
//!
//! CPU implementation of the Rullur backend using BLAS/LAPACK for optimized
//! linear algebra operations.
//!
//! ## SIMD Optimizations
//!
//! This crate includes SIMD-optimized implementations that automatically
//! dispatch to the best available instruction set:
//! - AVX-512 (x86_64): 16x f32 per register
//! - AVX2 (x86_64): 8x f32 per register
//! - NEON (ARM): 4x f32 per register
//! - Scalar fallback
//!
//! ## Kernel Fusion
//!
//! Fused operations combine multiple kernels to reduce memory traffic:
//! - RMSNorm + GEMM: 30-40% bandwidth reduction
//! - GEMM + Add: Eliminate separate bias kernel
//! - Add + RMSNorm: Fused residual normalization

pub mod allocator;
pub mod backend;
pub mod flash_attention_simple;
pub mod fp16_gemm;
pub mod fusion;
pub mod ops;
pub mod paged_attention_kernel;
pub mod quantized_ops;
pub mod simd;

// New micro-ops for feature parity
pub mod audio_ops;
pub mod awq_ops;
pub mod fp8_ops;
pub mod perceiver_ops;
pub mod turboquant_ops;
pub mod vision_ops;

pub use allocator::CpuAllocator;
pub use backend::CpuBackend;
pub use flash_attention_simple as flash_attention;
pub use fp16_gemm::{
    convert_f16_to_f32, convert_f32_to_f16, gemm_fp16, gemm_fp32_fp16, has_f16c_support,
};
pub use paged_attention_kernel::{
    append_kv_to_paged_cache, batched_paged_attention, copy_blocks, paged_attention_forward,
    BlockId, BlockTable, PagedAttentionConfig,
};
pub use turboquant_ops::CpuTurboQuant;
