//! CUDA context and stream management

use crate::ffi::{
    cublasCreate_v2, cublasDestroy_v2, cublasSetStream_v2, CublasHandleT, CudaStreamT,
};
use crate::{CudaError, CudaResult};
use parking_lot::Mutex;
use std::ptr;
use std::sync::Arc;

/// CUDA stream wrapper
pub struct CudaStream {
    stream: CudaStreamT,
    owned: bool,
}

impl CudaStream {
    /// Create a new CUDA stream
    pub fn new() -> CudaResult<Self> {
        let mut stream: CudaStreamT = ptr::null_mut();

        unsafe {
            let result = crate::ffi::cudaStreamCreate(&mut stream);
            if result != crate::ffi::CUDA_SUCCESS {
                return Err(CudaError::Runtime(
                    "Failed to create CUDA stream".to_string(),
                ));
            }
        }

        Ok(Self {
            stream,
            owned: true,
        })
    }

    /// Wrap an existing CUDA stream (not owned)
    pub fn from_raw(stream: CudaStreamT) -> Self {
        Self {
            stream,
            owned: false,
        }
    }

    /// Get the default stream
    pub fn default_stream() -> Self {
        Self {
            stream: ptr::null_mut(),
            owned: false,
        }
    }

    /// Get raw stream handle
    pub fn as_raw(&self) -> CudaStreamT {
        self.stream
    }

    /// Synchronize stream
    pub fn synchronize(&self) -> CudaResult<()> {
        unsafe {
            let result = crate::ffi::cudaStreamSynchronize(self.stream);
            if result != crate::ffi::CUDA_SUCCESS {
                return Err(CudaError::Runtime(
                    "Stream synchronization failed".to_string(),
                ));
            }
        }
        Ok(())
    }
}

impl Drop for CudaStream {
    fn drop(&mut self) {
        if self.owned && !self.stream.is_null() {
            unsafe {
                crate::ffi::cudaStreamDestroy(self.stream);
            }
        }
    }
}

unsafe impl Send for CudaStream {}
unsafe impl Sync for CudaStream {}

/// cuBLAS handle wrapper
pub struct CublasHandle {
    handle: CublasHandleT,
}

impl CublasHandle {
    /// Create a new cuBLAS handle
    pub fn new() -> CudaResult<Self> {
        let mut handle: CublasHandleT = ptr::null_mut();

        unsafe {
            let result = cublasCreate_v2(&mut handle);
            if result != crate::ffi::CUBLAS_STATUS_SUCCESS {
                return Err(CudaError::Cublas(
                    "Failed to create cuBLAS handle".to_string(),
                ));
            }
        }

        Ok(Self { handle })
    }

    /// Set the stream for this cuBLAS handle
    pub fn set_stream(&mut self, stream: &CudaStream) -> CudaResult<()> {
        unsafe {
            let result = cublasSetStream_v2(self.handle, stream.as_raw());
            if result != crate::ffi::CUBLAS_STATUS_SUCCESS {
                return Err(CudaError::Cublas("Failed to set cuBLAS stream".to_string()));
            }
        }
        Ok(())
    }

    /// Get raw handle
    pub fn as_raw(&self) -> CublasHandleT {
        self.handle
    }
}

impl Drop for CublasHandle {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                cublasDestroy_v2(self.handle);
            }
        }
    }
}

unsafe impl Send for CublasHandle {}
unsafe impl Sync for CublasHandle {}

/// CUDA execution context
///
/// Manages CUDA streams and cuBLAS handles for efficient GPU execution.
pub struct CudaContext {
    streams: Vec<Arc<CudaStream>>,
    cublas_handles: Vec<Arc<Mutex<CublasHandle>>>,
}

impl CudaContext {
    /// Create a new CUDA context with the specified number of streams
    pub fn new(num_streams: usize) -> CudaResult<Self> {
        let mut streams = Vec::with_capacity(num_streams);
        let mut cublas_handles = Vec::with_capacity(num_streams);

        // Create streams and cuBLAS handles
        for _ in 0..num_streams {
            let stream = Arc::new(CudaStream::new()?);
            let mut cublas = CublasHandle::new()?;
            cublas.set_stream(&stream)?;
            cublas_handles.push(Arc::new(Mutex::new(cublas)));
            streams.push(stream);
        }

        Ok(Self {
            streams,
            cublas_handles,
        })
    }

    /// Get a stream by index
    pub fn stream(&self, idx: usize) -> Option<Arc<CudaStream>> {
        self.streams.get(idx).cloned()
    }

    /// Get a cuBLAS handle by index
    pub fn cublas_handle(&self, idx: usize) -> Option<Arc<Mutex<CublasHandle>>> {
        self.cublas_handles.get(idx).cloned()
    }

    /// Get the number of streams
    pub fn num_streams(&self) -> usize {
        self.streams.len()
    }

    /// Synchronize all streams
    pub fn synchronize_all(&self) -> CudaResult<()> {
        for stream in &self.streams {
            stream.synchronize()?;
        }
        Ok(())
    }

    /// Synchronize device (wait for all operations)
    pub fn device_synchronize() -> CudaResult<()> {
        unsafe {
            let result = crate::ffi::cudaDeviceSynchronize();
            if result != crate::ffi::CUDA_SUCCESS {
                return Err(CudaError::Runtime(
                    "Device synchronization failed".to_string(),
                ));
            }
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore] // Only run when CUDA is available
    fn test_stream_creation() {
        let stream = CudaStream::new().expect("Failed to create stream");
        stream.synchronize().expect("Failed to synchronize");
    }

    #[test]
    #[ignore]
    fn test_cublas_handle() {
        let handle = CublasHandle::new().expect("Failed to create cuBLAS handle");
        assert!(!handle.as_raw().is_null());
    }

    #[test]
    #[ignore]
    fn test_cuda_context() {
        let ctx = CudaContext::new(4).expect("Failed to create CUDA context");
        assert_eq!(ctx.num_streams(), 4);

        let stream = ctx.stream(0).expect("Failed to get stream");
        stream.synchronize().expect("Failed to synchronize");
    }
}
