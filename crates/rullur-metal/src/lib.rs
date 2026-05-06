//! Rullur Metal Backend
//!
//! Apple Silicon GPU acceleration using Metal.
//!
//! # Features
//!
//! - Unified memory architecture (zero-copy)
//! - Metal Performance Shaders (MPS) integration
//! - Neural Engine support for quantized ops
//! - Native M1/M2/M3/M4 optimization
//!
//! # Example
//!
//! ```no_run
//! use rullur_metal::MetalContext;
//!
//! // Create Metal context
//! let ctx = MetalContext::new().unwrap();
//!
//! // Get command queue
//! let queue = ctx.queue();
//!
//! // Run kernels...
//! ```

#![cfg(target_os = "macos")]

pub mod attention;
pub mod buffer;
pub mod context;
pub mod gemm;
pub mod ops;

pub use attention::FlashAttentionMetal;
pub use buffer::MetalBuffer;
pub use context::{MetalContext, MetalDevice, MetalQueue};
pub use gemm::GemmMetal;
pub use ops::{AwqDequantizeMetal, AwqGemmMetal, RmsNormMetal, TensorCoreGemmMetal};

use thiserror::Error;

/// Metal backend error type
#[derive(Error, Debug)]
pub enum MetalError {
    #[error("Metal device error: {0}")]
    Device(String),

    #[error("Metal kernel error: {0}")]
    Kernel(String),

    #[error("Buffer allocation failed: {0}")]
    BufferAllocation(String),

    #[error("Invalid argument: {0}")]
    InvalidArgument(String),

    #[error("Unsupported data type: {0}")]
    UnsupportedDataType(String),

    #[error("Metal not available")]
    NotAvailable,
}

pub type MetalResult<T> = Result<T, MetalError>;

/// Initialize Metal backend
pub fn init_metal() -> MetalResult<()> {
    let ctx = MetalContext::new()?;

    println!("✅ Metal Backend initialized");
    println!("   Device: {}", ctx.device_name());
    println!("   Unified Memory: Yes");
    println!(
        "   Max Buffer Size: {} GB",
        ctx.max_buffer_size() / (1024 * 1024 * 1024)
    );

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metal_initialization() {
        let result = MetalContext::new();
        assert!(result.is_ok(), "Metal context creation failed");
    }
}
