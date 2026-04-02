//! HIP Context Management
//!
//! Provides safe wrappers around HIP runtime and rocBLAS.

#[cfg(feature = "rocm")]
use crate::ffi::*;
#[cfg(feature = "rocm")]
use parking_lot::Mutex;
#[cfg(feature = "rocm")]
use rullur_core::{Result, RullurError};
#[cfg(feature = "rocm")]
use std::os::raw::c_int;
#[cfg(feature = "rocm")]
use std::sync::Arc;

#[cfg(feature = "rocm")]
/// HIP Stream wrapper
pub struct HipStreamHandle {
    stream: HipStream,
}

#[cfg(feature = "rocm")]
impl HipStreamHandle {
    pub fn new() -> Result<Self> {
        let mut stream: HipStream = std::ptr::null_mut();

        unsafe {
            match hipStreamCreate(&mut stream) {
                HipError::Success => Ok(Self { stream }),
                err => Err(RullurError::Backend(format!(
                    "Failed to create HIP stream: {:?}",
                    err
                ))),
            }
        }
    }

    pub fn as_ptr(&self) -> HipStream {
        self.stream
    }

    pub fn synchronize(&self) -> Result<()> {
        unsafe {
            match hipStreamSynchronize(self.stream) {
                HipError::Success => Ok(()),
                err => Err(RullurError::Backend(format!(
                    "Failed to synchronize stream: {:?}",
                    err
                ))),
            }
        }
    }
}

#[cfg(feature = "rocm")]
impl Drop for HipStreamHandle {
    fn drop(&mut self) {
        unsafe {
            let _ = hipStreamDestroy(self.stream);
        }
    }
}

#[cfg(feature = "rocm")]
unsafe impl Send for HipStreamHandle {}
#[cfg(feature = "rocm")]
unsafe impl Sync for HipStreamHandle {}

#[cfg(feature = "rocm")]
/// rocBLAS Handle wrapper
pub struct RocblasHandleWrapper {
    handle: RocblasHandle,
}

#[cfg(feature = "rocm")]
impl RocblasHandleWrapper {
    pub fn new() -> Result<Self> {
        let mut handle: RocblasHandle = std::ptr::null_mut();

        unsafe {
            match rocblas_create_handle(&mut handle) {
                RocblasStatus::Success => Ok(Self { handle }),
                err => Err(RullurError::Backend(format!(
                    "Failed to create rocBLAS handle: {:?}",
                    err
                ))),
            }
        }
    }

    pub fn as_ptr(&self) -> RocblasHandle {
        self.handle
    }

    pub fn set_stream(&self, stream: &HipStreamHandle) -> Result<()> {
        unsafe {
            match rocblas_set_stream(self.handle, stream.as_ptr()) {
                RocblasStatus::Success => Ok(()),
                err => Err(RullurError::Backend(format!(
                    "Failed to set rocBLAS stream: {:?}",
                    err
                ))),
            }
        }
    }
}

#[cfg(feature = "rocm")]
impl Drop for RocblasHandleWrapper {
    fn drop(&mut self) {
        unsafe {
            let _ = rocblas_destroy_handle(self.handle);
        }
    }
}

#[cfg(feature = "rocm")]
unsafe impl Send for RocblasHandleWrapper {}
#[cfg(feature = "rocm")]
unsafe impl Sync for RocblasHandleWrapper {}

#[cfg(feature = "rocm")]
/// HIP Context with multiple streams and rocBLAS handle
pub struct HipContext {
    streams: Vec<Arc<HipStreamHandle>>,
    rocblas_handle: Arc<RocblasHandleWrapper>,
    current_stream: Mutex<usize>,
    device_id: c_int,
}

#[cfg(feature = "rocm")]
impl HipContext {
    /// Create a new HIP context with multiple streams
    pub fn new(num_streams: usize) -> Result<Self> {
        // Initialize HIP device
        let mut device_count: c_int = 0;
        unsafe {
            match hipGetDeviceCount(&mut device_count) {
                HipError::Success => {
                    if device_count == 0 {
                        return Err(RullurError::Backend(
                            "No AMD GPU devices found".to_string(),
                        ));
                    }
                }
                err => {
                    return Err(RullurError::Backend(format!(
                        "Failed to get device count: {:?}",
                        err
                    )))
                }
            }

            // Set device 0
            match hipSetDevice(0) {
                HipError::Success => {}
                err => {
                    return Err(RullurError::Backend(format!(
                        "Failed to set device: {:?}",
                        err
                    )))
                }
            }
        }

        // Create streams
        let mut streams = Vec::new();
        for _ in 0..num_streams {
            streams.push(Arc::new(HipStreamHandle::new()?));
        }

        // Create rocBLAS handle
        let rocblas_handle = Arc::new(RocblasHandleWrapper::new()?);

        Ok(Self {
            streams,
            rocblas_handle,
            current_stream: Mutex::new(0),
            device_id: 0,
        })
    }

    /// Get current stream
    pub fn get_stream(&self) -> Arc<HipStreamHandle> {
        let idx = *self.current_stream.lock();
        self.streams[idx].clone()
    }

    /// Get stream by index
    pub fn get_stream_by_index(&self, index: usize) -> Arc<HipStreamHandle> {
        self.streams[index % self.streams.len()].clone()
    }

    /// Get rocBLAS handle
    pub fn get_rocblas_handle(&self) -> Arc<RocblasHandleWrapper> {
        self.rocblas_handle.clone()
    }

    /// Round-robin to next stream
    pub fn next_stream(&self) {
        let mut idx = self.current_stream.lock();
        *idx = (*idx + 1) % self.streams.len();
    }

    /// Synchronize all streams
    pub fn synchronize_all(&self) -> Result<()> {
        for stream in &self.streams {
            stream.synchronize()?;
        }
        Ok(())
    }

    /// Synchronize device
    pub fn device_synchronize(&self) -> Result<()> {
        unsafe {
            match hipDeviceSynchronize() {
                HipError::Success => Ok(()),
                err => Err(RullurError::Backend(format!(
                    "Failed to synchronize device: {:?}",
                    err
                ))),
            }
        }
    }

    /// Get device ID
    pub fn device_id(&self) -> c_int {
        self.device_id
    }
}

#[cfg(feature = "rocm")]
impl Drop for HipContext {
    fn drop(&mut self) {
        // Streams and handle are automatically dropped
        unsafe {
            let _ = hipDeviceReset();
        }
    }
}

#[cfg(feature = "rocm")]
unsafe impl Send for HipContext {}
#[cfg(feature = "rocm")]
unsafe impl Sync for HipContext {}

#[cfg(feature = "rocm")]
/// HIP Device Memory
pub struct HipDeviceMemory {
    ptr: *mut std::os::raw::c_void,
    size: usize,
}

#[cfg(feature = "rocm")]
impl HipDeviceMemory {
    pub fn allocate(size: usize) -> Result<Self> {
        let mut ptr: *mut std::os::raw::c_void = std::ptr::null_mut();

        unsafe {
            match hipMalloc(&mut ptr, size) {
                HipError::Success => Ok(Self { ptr, size }),
                err => Err(RullurError::Backend(format!(
                    "Failed to allocate device memory: {:?}",
                    err
                ))),
            }
        }
    }

    pub fn as_ptr(&self) -> *mut std::os::raw::c_void {
        self.ptr
    }

    pub fn as_ptr_mut(&mut self) -> *mut std::os::raw::c_void {
        self.ptr
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn copy_from_host(&mut self, data: &[u8]) -> Result<()> {
        if data.len() > self.size {
            return Err(RullurError::InvalidRequest(
                "Data size exceeds allocated memory".to_string(),
            ));
        }

        unsafe {
            match hipMemcpy(
                self.ptr,
                data.as_ptr() as *const _,
                data.len(),
                HIP_MEMCPY_HOST_TO_DEVICE,
            ) {
                HipError::Success => Ok(()),
                err => Err(RullurError::Backend(format!(
                    "Failed to copy to device: {:?}",
                    err
                ))),
            }
        }
    }

    pub fn copy_to_host(&self, data: &mut [u8]) -> Result<()> {
        if data.len() > self.size {
            return Err(RullurError::InvalidRequest(
                "Data size exceeds allocated memory".to_string(),
            ));
        }

        unsafe {
            match hipMemcpy(
                data.as_mut_ptr() as *mut _,
                self.ptr,
                data.len(),
                HIP_MEMCPY_DEVICE_TO_HOST,
            ) {
                HipError::Success => Ok(()),
                err => Err(RullurError::Backend(format!(
                    "Failed to copy from device: {:?}",
                    err
                ))),
            }
        }
    }

    pub fn copy_from_host_async(&mut self, data: &[u8], stream: &HipStreamHandle) -> Result<()> {
        if data.len() > self.size {
            return Err(RullurError::InvalidRequest(
                "Data size exceeds allocated memory".to_string(),
            ));
        }

        unsafe {
            match hipMemcpyAsync(
                self.ptr,
                data.as_ptr() as *const _,
                data.len(),
                HIP_MEMCPY_HOST_TO_DEVICE,
                stream.as_ptr(),
            ) {
                HipError::Success => Ok(()),
                err => Err(RullurError::Backend(format!(
                    "Failed to copy to device async: {:?}",
                    err
                ))),
            }
        }
    }
}

#[cfg(feature = "rocm")]
impl Drop for HipDeviceMemory {
    fn drop(&mut self) {
        unsafe {
            let _ = hipFree(self.ptr);
        }
    }
}

#[cfg(feature = "rocm")]
unsafe impl Send for HipDeviceMemory {}
#[cfg(feature = "rocm")]
unsafe impl Sync for HipDeviceMemory {}
