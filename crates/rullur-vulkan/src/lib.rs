//! Rullur Vulkan Backend
//!
//! Cross-platform GPU acceleration using Vulkan Compute.
//!
//! # Features
//!
//! - Works on NVIDIA, AMD, Intel, ARM Mali, Qualcomm Adreno
//! - Cross-platform (Linux, Windows, Android)
//! - SPIR-V compute shaders
//! - Explicit memory management
//!
//! # Example
//!
//! ```no_run
//! use rullur_vulkan::VulkanContext;
//!
//! // Create Vulkan context
//! let ctx = VulkanContext::new(false).unwrap();
//!
//! // Get device info
//! println!("Device: {}", ctx.device_name());
//!
//! // Run kernels...
//! ```

pub mod context;
pub mod buffer;
pub mod pipeline;
pub mod ops;

pub use context::{VulkanContext, VulkanDevice, VulkanQueue};
pub use buffer::VulkanBuffer;
pub use pipeline::{ComputePipeline, PipelineCache};
pub use ops::{GemmVulkan, RmsNormVulkan, FlashAttentionVulkan};

use thiserror::Error;

/// Vulkan backend error type
#[derive(Error, Debug)]
pub enum VulkanError {
    #[error("Vulkan initialization failed: {0}")]
    Initialization(String),

    #[error("Device error: {0}")]
    Device(String),

    #[error("Pipeline error: {0}")]
    Pipeline(String),

    #[error("Buffer error: {0}")]
    Buffer(String),

    #[error("Shader compilation failed: {0}")]
    ShaderCompilation(String),

    #[error("Invalid argument: {0}")]
    InvalidArgument(String),

    #[error("Unsupported operation: {0}")]
    Unsupported(String),

    #[error("Vulkan not available")]
    NotAvailable,
}

pub type VulkanResult<T> = Result<T, VulkanError>;

/// Initialize Vulkan backend
pub fn init_vulkan(enable_validation: bool) -> VulkanResult<()> {
    let ctx = VulkanContext::new(enable_validation)?;

    println!("✅ Vulkan Backend initialized");
    println!("   Device: {}", ctx.device_name());
    println!("   Vendor: {}", ctx.vendor_name());
    println!("   API Version: {}", ctx.api_version());
    println!("   Compute Queues: {}", ctx.compute_queue_count());

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore] // Requires Vulkan drivers
    fn test_vulkan_initialization() {
        let result = VulkanContext::new(false);
        assert!(result.is_ok(), "Vulkan context creation failed");
    }
}
