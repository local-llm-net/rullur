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
//! ```rust,ignore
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
#[cfg(feature = "rocm")]
pub mod hip_context;
pub mod new_ops;

#[cfg(feature = "rocm")]
pub mod buffer;
#[cfg(feature = "rocm")]
pub mod backend;

// Hardware-specific accelerations
pub mod matrix_cores;

#[cfg(feature = "rocm")]
pub use hip_context::{HipContext, HipDeviceMemory, HipStreamHandle, RocblasHandleWrapper};

// Re-export for convenience
pub use ffi::{HipError, RocblasStatus};

// New micro-ops exports
#[cfg(feature = "rocm")]
pub use new_ops::{
    AwqDequantizeHip, AwqGemmHip, Conv1dHip, Conv2dHip, GeluHip, HipOpError, HipOpResult,
    PatchEmbedHip, PerceiverCrossAttentionHip,
};

// Backend exports
#[cfg(feature = "rocm")]
pub use backend::{RocmBackend, RocmError, check_hip_error};
#[cfg(feature = "rocm")]
pub use buffer::HipBuffer;

// When rocm is disabled, still export error types
#[cfg(not(feature = "rocm"))]
pub use new_ops::{HipOpError, HipOpResult};

// Matrix Core exports
#[cfg(feature = "rocm")]
pub use matrix_cores::{
    MfmaCapability, MfmaGemm, MfmaGemmBiasGelu, init_matrix_cores,
};

// When rocm is disabled, export non-FFI types
#[cfg(not(feature = "rocm"))]
pub use matrix_cores::MfmaCapability;

#[cfg(all(test, feature = "rocm"))]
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
