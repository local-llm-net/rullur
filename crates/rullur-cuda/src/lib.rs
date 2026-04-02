//! CUDA Backend for Rullur
//!
//! This crate provides CUDA implementations of performance-critical operations:
//! - Flash Attention
//! - Fused kernels (GEMM+Bias+GELU, LayerNorm, etc.)
//! - RoPE (Rotary Position Embedding)
//! - FP16 operations with tensor cores
//!
//! # Features
//!
//! All CUDA functionality is gated behind the `cuda` feature flag.
//!
//! # Example
//!
//! ```rust,ignore
//! use rullur_cuda::{FlashAttention, FlashAttentionConfig};
//! use rullur_core::DataType;
//!
//! let config = FlashAttentionConfig {
//!     causal: true,
//!     scale: 0.125, // 1/sqrt(64)
//! };
//!
//! let flash_attn = FlashAttention::new(config, DataType::F32);
//! ```

#![allow(dead_code)]

pub mod ffi;

#[cfg(feature = "cuda")]
pub mod flash_attention;
#[cfg(feature = "cuda")]
pub mod fused;
#[cfg(feature = "cuda")]
pub mod fused_ops;
#[cfg(feature = "cuda")]
pub mod rope;
#[cfg(feature = "cuda")]
pub mod cuda_context;

// New micro-ops for feature parity
#[cfg(feature = "cuda")]
pub mod awq;

// Hardware-specific accelerations
#[cfg(feature = "cuda")]
pub mod tensor_cores;
#[cfg(feature = "cuda")]
pub mod flash_attention_v2;

// Advanced memory management
#[cfg(feature = "cuda")]
pub mod paged_attention;
#[cfg(feature = "cuda")]
pub mod gptq_kernels;

#[cfg(feature = "cuda")]
pub use flash_attention::{FlashAttention, FlashAttentionConfig};
#[cfg(feature = "cuda")]
pub use fused::{FusedGemmBiasGelu, LayerNorm, RmsNorm};
#[cfg(feature = "cuda")]
pub use fused_ops::{FusedGemmBias, FusedQkvProjection, FusedRmsNormGemm};
#[cfg(feature = "cuda")]
pub use rope::{RoPE, RoPECache};
#[cfg(feature = "cuda")]
pub use cuda_context::{CudaContext, CudaStream};
#[cfg(feature = "cuda")]
pub use awq::{AwqDequantize, AwqGemm};

// Tensor Core exports
#[cfg(feature = "cuda")]
pub use tensor_cores::{
    TensorCoreCapability, TensorCoreGemm, TensorCoreGemmBiasGelu, init_tensor_cores,
};

// Flash Attention V2 exports
#[cfg(feature = "cuda")]
pub use flash_attention_v2::{FlashAttentionV2, FlashAttentionV2Config, FlashAttentionComparison};

// PagedAttention exports
#[cfg(feature = "cuda")]
pub use paged_attention::PagedAttention;

// GPTQ exports
#[cfg(feature = "cuda")]
pub use gptq_kernels::{GptqDequantizeInt4, GptqDequantizeInt8, GptqGemmInt4};

use thiserror::Error;

/// CUDA error type
#[derive(Error, Debug)]
pub enum CudaError {
    #[error("CUDA runtime error: {0}")]
    Runtime(String),

    #[error("cuBLAS error: {0}")]
    Cublas(String),

    #[error("Unsupported data type: {0}")]
    UnsupportedDataType(String),

    #[error("Invalid argument: {0}")]
    InvalidArgument(String),

    #[error("Memory allocation failed")]
    OutOfMemory,

    #[error("Kernel launch failed")]
    KernelLaunch,
}

pub type CudaResult<T> = Result<T, CudaError>;

/// Check last CUDA error
#[cfg(feature = "cuda")]
pub fn check_cuda_error() -> CudaResult<()> {
    unsafe {
        let error = ffi::cudaGetLastError();
        if error != ffi::CUDA_SUCCESS {
            let msg_ptr = ffi::cudaGetErrorString(error);
            let msg = std::ffi::CStr::from_ptr(msg_ptr)
                .to_str()
                .unwrap_or("Unknown CUDA error");
            return Err(CudaError::Runtime(msg.to_string()));
        }
    }
    Ok(())
}

/// CUDA backend for high-level memory management operations
///
/// This provides a higher-level API for CUDA operations with
/// automatic memory management.
#[cfg(feature = "cuda")]
pub struct CudaBackend {
    stream: ffi::CudaStreamT,
}

#[cfg(feature = "cuda")]
impl CudaBackend {
    /// Create a new CUDA backend
    pub fn new(_device_id: i32) -> CudaResult<Self> {
        let mut stream: ffi::CudaStreamT = std::ptr::null_mut();
        unsafe {
            let result = ffi::cudaStreamCreate(&mut stream);
            if result != ffi::CUDA_SUCCESS {
                return Err(CudaError::Runtime("Failed to create CUDA stream".to_string()));
            }
        }
        Ok(Self { stream })
    }

    /// Get the CUDA stream
    pub fn stream(&self) -> CudaStreamWrapper {
        CudaStreamWrapper(self.stream)
    }

    /// Allocate device memory
    pub fn allocate<T>(&self, len: usize) -> CudaResult<CudaBuffer<T>> {
        CudaBuffer::new(len)
    }

    /// Upload data to device
    pub fn upload<T>(&self, data: &[T]) -> CudaResult<CudaBuffer<T>> {
        let mut buffer = CudaBuffer::new(data.len())?;
        buffer.copy_from_host(data)?;
        Ok(buffer)
    }

    /// Upload i32 data to device
    pub fn upload_i32(&self, data: &[i32]) -> CudaResult<CudaBuffer<i32>> {
        self.upload(data)
    }

    /// Upload u8 data to device
    pub fn upload_u8(&self, data: &[u8]) -> CudaResult<CudaBuffer<u8>> {
        self.upload(data)
    }

    /// Upload i8 data to device
    pub fn upload_i8(&self, data: &[i8]) -> CudaResult<CudaBuffer<i8>> {
        self.upload(data)
    }

    /// Download data from device
    pub fn download<T>(&self, buffer: &CudaBuffer<T>, dst: &mut [T]) -> CudaResult<()> {
        buffer.copy_to_host(dst)
    }

    /// Check last CUDA error
    pub fn check_last_error(&self) -> CudaResult<()> {
        check_cuda_error()
    }
}

/// Wrapper for CUDA stream pointer
#[cfg(feature = "cuda")]
pub struct CudaStreamWrapper(ffi::CudaStreamT);

#[cfg(feature = "cuda")]
impl CudaStreamWrapper {
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        self.0 as *mut std::ffi::c_void
    }
}

/// CUDA device memory buffer
#[cfg(feature = "cuda")]
pub struct CudaBuffer<T> {
    ptr: *mut T,
    len: usize,
}

#[cfg(feature = "cuda")]
impl<T> CudaBuffer<T> {
    /// Allocate device memory
    pub fn new(len: usize) -> CudaResult<Self> {
        let size = len * std::mem::size_of::<T>();
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();

        unsafe {
            let result = ffi::cudaMalloc(&mut ptr, size);
            if result != ffi::CUDA_SUCCESS {
                return Err(CudaError::OutOfMemory);
            }
        }

        Ok(Self {
            ptr: ptr as *mut T,
            len,
        })
    }

    /// Copy from host to device
    pub fn copy_from_host(&mut self, src: &[T]) -> CudaResult<()> {
        if src.len() != self.len {
            return Err(CudaError::InvalidArgument(format!(
                "Source length {} doesn't match buffer length {}",
                src.len(),
                self.len
            )));
        }

        let size = self.len * std::mem::size_of::<T>();

        unsafe {
            let result = ffi::cudaMemcpy(
                self.ptr as *mut std::ffi::c_void,
                src.as_ptr() as *const std::ffi::c_void,
                size,
                ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
            );

            if result != ffi::CUDA_SUCCESS {
                return Err(CudaError::Runtime("cudaMemcpy failed".to_string()));
            }
        }

        Ok(())
    }

    /// Copy from device to host
    pub fn copy_to_host(&self, dst: &mut [T]) -> CudaResult<()> {
        if dst.len() != self.len {
            return Err(CudaError::InvalidArgument(format!(
                "Destination length {} doesn't match buffer length {}",
                dst.len(),
                self.len
            )));
        }

        let size = self.len * std::mem::size_of::<T>();

        unsafe {
            let result = ffi::cudaMemcpy(
                dst.as_mut_ptr() as *mut std::ffi::c_void,
                self.ptr as *const std::ffi::c_void,
                size,
                ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
            );

            if result != ffi::CUDA_SUCCESS {
                return Err(CudaError::Runtime("cudaMemcpy failed".to_string()));
            }
        }

        Ok(())
    }

    /// Get raw device pointer
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    /// Get mutable raw device pointer
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Get buffer length
    pub fn len(&self) -> usize {
        self.len
    }

    /// Check if buffer is empty
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[cfg(feature = "cuda")]
impl<T> Drop for CudaBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                ffi::cudaFree(self.ptr as *mut std::ffi::c_void);
            }
        }
    }
}

#[cfg(feature = "cuda")]
unsafe impl<T> Send for CudaBuffer<T> {}
#[cfg(feature = "cuda")]
unsafe impl<T> Sync for CudaBuffer<T> {}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    #[test]
    #[ignore] // Only run when CUDA is available
    fn test_cuda_buffer_allocation() {
        let buffer: CudaBuffer<f32> = CudaBuffer::new(1024).expect("Failed to allocate");
        assert_eq!(buffer.len(), 1024);
        assert!(!buffer.is_empty());
    }

    #[test]
    #[ignore]
    fn test_cuda_buffer_copy() {
        let mut buffer: CudaBuffer<f32> = CudaBuffer::new(10).expect("Failed to allocate");

        let host_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        buffer.copy_from_host(&host_data).expect("Failed to copy to device");

        let mut result = vec![0.0; 10];
        buffer.copy_to_host(&mut result).expect("Failed to copy from device");

        assert_eq!(host_data, result);
    }
}
