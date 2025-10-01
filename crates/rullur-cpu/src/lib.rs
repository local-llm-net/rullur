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

pub mod backend;
pub mod allocator;
pub mod ops;
pub mod quantized_ops;
pub mod simd;
pub mod fusion;
pub mod flash_attention_simple;

// New micro-ops for feature parity
pub mod awq_ops;
pub mod vision_ops;
pub mod audio_ops;
pub mod perceiver_ops;

pub use backend::CpuBackend;
pub use allocator::CpuAllocator;
pub use flash_attention_simple as flash_attention;
