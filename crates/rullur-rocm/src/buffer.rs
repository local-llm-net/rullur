//! HIP device buffer management
//!
//! Provides safe wrappers around hipMalloc/hipFree with typed device buffers.

use crate::backend::RocmError;
use crate::ffi::{self, HipError};

/// HIP device buffer
pub struct HipBuffer<T> {
    ptr: *mut T,
    len: usize,
}

#[cfg(feature = "rocm")]
impl<T> HipBuffer<T> {
    /// Allocate device memory
    pub fn new(len: usize) -> Result<Self, RocmError> {
        let size = len * std::mem::size_of::<T>();
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();

        unsafe {
            let result = ffi::hipMalloc(&mut ptr, size);
            if result != HipError::Success {
                return Err(RocmError::OutOfMemory);
            }
        }

        Ok(Self {
            ptr: ptr as *mut T,
            len,
        })
    }

    /// Copy from host to device
    pub fn copy_from_host(&mut self, src: &[T]) -> Result<(), RocmError> {
        if src.len() != self.len {
            return Err(RocmError::InvalidArgument(format!(
                "Source length {} doesn't match buffer length {}",
                src.len(),
                self.len
            )));
        }

        let size = self.len * std::mem::size_of::<T>();

        unsafe {
            let result = ffi::hipMemcpy(
                self.ptr as *mut std::ffi::c_void,
                src.as_ptr() as *const std::ffi::c_void,
                size,
                ffi::HIP_MEMCPY_HOST_TO_DEVICE,
            );

            if result != HipError::Success {
                return Err(RocmError::Runtime("hipMemcpy H2D failed".to_string()));
            }
        }

        Ok(())
    }

    /// Copy from device to host
    pub fn copy_to_host(&self, dst: &mut [T]) -> Result<(), RocmError> {
        if dst.len() != self.len {
            return Err(RocmError::InvalidArgument(format!(
                "Destination length {} doesn't match buffer length {}",
                dst.len(),
                self.len
            )));
        }

        let size = self.len * std::mem::size_of::<T>();

        unsafe {
            let result = ffi::hipMemcpy(
                dst.as_mut_ptr() as *mut std::ffi::c_void,
                self.ptr as *const std::ffi::c_void,
                size,
                ffi::HIP_MEMCPY_DEVICE_TO_HOST,
            );

            if result != HipError::Success {
                return Err(RocmError::Runtime("hipMemcpy D2H failed".to_string()));
            }
        }

        Ok(())
    }

    /// Get raw device pointer
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    pub fn as_raw_ptr(&self) -> *mut T {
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

#[cfg(feature = "rocm")]
impl<T> Drop for HipBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                let _ = ffi::hipFree(self.ptr as *mut std::ffi::c_void);
            }
        }
    }
}

#[cfg(feature = "rocm")]
unsafe impl<T> Send for HipBuffer<T> {}
#[cfg(feature = "rocm")]
unsafe impl<T> Sync for HipBuffer<T> {}
