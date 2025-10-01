//! Rullur ROCm/HIP Accelerated Kernels
//!
//! This crate provides AMD GPU-accelerated implementations of core operations:
//! - Flash Attention (memory-efficient attention)
//! - Fused kernels (GEMM+Bias+GELU, RMSNorm, LayerNorm)
//! - RoPE (Rotary Position Embedding)
//! - INT8/INT4 quantized GEMM
//! - AWQ quantization operations
//! - Vision operations (patch embedding, Conv2D)
//! - Audio operations (Conv1D, mel filterbank)
//! - Perceiver resampler (cross-attention)
//!
//! # Features
//!
//! - `rocm`: Enable ROCm/HIP support (requires ROCm installation)
//!
//! # Example
//!
//! ```no_run
//! use rullur_rocm::HipContext;
//!
//! // Create HIP context with 4 streams
//! let ctx = HipContext::new(4).unwrap();
//!
//! // Get a stream for async operations
//! let stream = ctx.get_stream();
//!
//! // Use kernels...
//! ```

pub mod ffi;
pub mod hip_context;
pub mod new_ops;

// Hardware-specific accelerations
pub mod matrix_cores;

pub use hip_context::{HipContext, HipDeviceMemory, HipStreamHandle, RocblasHandleWrapper};

// Re-export for convenience
pub use ffi::{HipError, RocblasStatus};

// New micro-ops exports
pub use new_ops::{
    AwqDequantizeHip, AwqGemmHip, Conv1dHip, Conv2dHip, GeluHip, HipOpError, HipOpResult,
    PatchEmbedHip, PerceiverCrossAttentionHip,
};

// Matrix Core exports
pub use matrix_cores::{
    MfmaCapability, MfmaGemm, MfmaGemmBiasGelu, init_matrix_cores,
};

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore] // Requires AMD GPU
    fn test_hip_context_creation() {
        let ctx = HipContext::new(4);
        assert!(ctx.is_ok(), "Failed to create HIP context");
    }

    #[test]
    #[ignore]
    fn test_device_memory() {
        let mut mem = HipDeviceMemory::allocate(1024).unwrap();

        let data = vec![42u8; 1024];
        mem.copy_from_host(&data).unwrap();

        let mut result = vec![0u8; 1024];
        mem.copy_to_host(&mut result).unwrap();

        assert_eq!(data, result);
    }

    #[test]
    #[ignore]
    fn test_stream_synchronization() {
        let ctx = HipContext::new(2).unwrap();

        let stream = ctx.get_stream();
        stream.synchronize().unwrap();

        ctx.synchronize_all().unwrap();
        ctx.device_synchronize().unwrap();
    }
}
