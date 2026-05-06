//! Metal Buffer Management
//!
//! Provides unified memory buffers for zero-copy data sharing
//! between CPU and GPU on Apple Silicon.

use crate::{MetalDevice, MetalError, MetalResult};
use metal::{Buffer, MTLResourceOptions};
use std::sync::Arc;

/// Metal buffer with unified memory
pub struct MetalBuffer {
    buffer: Buffer,
    len: usize,
    device: Arc<MetalDevice>,
}

impl MetalBuffer {
    /// Allocate new buffer with unified memory (zero-copy)
    pub fn new(device: Arc<MetalDevice>, len: usize) -> MetalResult<Self> {
        let size = len * std::mem::size_of::<u8>();

        // Use shared storage mode for unified memory
        let options = MTLResourceOptions::StorageModeShared;

        let buffer = device.raw_device().new_buffer(size as u64, options);

        Ok(Self {
            buffer,
            len,
            device,
        })
    }

    /// Create buffer from existing data (copies to GPU)
    pub fn from_slice<T: Copy + bytemuck::Pod>(
        device: Arc<MetalDevice>,
        data: &[T],
    ) -> MetalResult<Self> {
        let len = data.len() * std::mem::size_of::<T>();
        let mut buf = Self::new(device, len)?;

        // Copy data
        buf.copy_from_host(bytemuck::cast_slice(data))?;

        Ok(buf)
    }

    /// Get buffer length in bytes
    pub fn len(&self) -> usize {
        self.len
    }

    /// Check if buffer is empty
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }

    /// Copy from host to device (actually no-op on unified memory!)
    pub fn copy_from_host(&mut self, data: &[u8]) -> MetalResult<()> {
        if data.len() > self.len {
            return Err(MetalError::InvalidArgument(format!(
                "Data size {} exceeds buffer size {}",
                data.len(),
                self.len
            )));
        }

        // On unified memory, just memcpy to the buffer pointer
        unsafe {
            let ptr = self.buffer.contents() as *mut u8;
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr, data.len());
        }

        Ok(())
    }

    /// Copy from device to host (actually no-op on unified memory!)
    pub fn copy_to_host(&self, data: &mut [u8]) -> MetalResult<()> {
        if data.len() > self.len {
            return Err(MetalError::InvalidArgument(format!(
                "Destination size {} exceeds buffer size {}",
                data.len(),
                self.len
            )));
        }

        // On unified memory, just memcpy from the buffer pointer
        unsafe {
            let ptr = self.buffer.contents() as *const u8;
            std::ptr::copy_nonoverlapping(ptr, data.as_mut_ptr(), data.len());
        }

        Ok(())
    }

    /// Get raw Metal buffer
    pub(crate) fn raw_buffer(&self) -> &Buffer {
        &self.buffer
    }

    /// Get mutable raw pointer to buffer contents (unified memory)
    pub fn as_mut_ptr<T>(&mut self) -> *mut T {
        self.buffer.contents() as *mut T
    }

    /// Get raw pointer to buffer contents (unified memory)
    pub fn as_ptr<T>(&self) -> *const T {
        self.buffer.contents() as *const T
    }

    /// Create typed view of buffer
    pub fn as_slice<T>(&self) -> &[T] {
        let count = self.len / std::mem::size_of::<T>();
        unsafe { std::slice::from_raw_parts(self.as_ptr(), count) }
    }

    /// Create mutable typed view of buffer
    pub fn as_mut_slice<T>(&mut self) -> &mut [T] {
        let count = self.len / std::mem::size_of::<T>();
        unsafe { std::slice::from_raw_parts_mut(self.as_mut_ptr(), count) }
    }
}

unsafe impl Send for MetalBuffer {}
unsafe impl Sync for MetalBuffer {}

/// Helper for creating buffers with specific types
pub trait MetalBufferExt {
    fn new_typed<T>(device: Arc<MetalDevice>, count: usize) -> MetalResult<MetalBuffer>;
}

impl MetalBufferExt for MetalBuffer {
    fn new_typed<T>(device: Arc<MetalDevice>, count: usize) -> MetalResult<MetalBuffer> {
        let len = count * std::mem::size_of::<T>();
        MetalBuffer::new(device, len)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MetalDevice;

    #[test]
    fn test_buffer_creation() {
        let device = Arc::new(MetalDevice::new().unwrap());
        let buffer = MetalBuffer::new(device, 1024);

        assert!(buffer.is_ok());
        assert_eq!(buffer.unwrap().len(), 1024);
    }

    #[test]
    fn test_buffer_copy() {
        let device = Arc::new(MetalDevice::new().unwrap());
        let mut buffer = MetalBuffer::new(device, 1024).unwrap();

        let data = vec![42u8; 1024];
        buffer.copy_from_host(&data).unwrap();

        let mut result = vec![0u8; 1024];
        buffer.copy_to_host(&mut result).unwrap();

        assert_eq!(data, result);
    }

    #[test]
    fn test_unified_memory_access() {
        let device = Arc::new(MetalDevice::new().unwrap());
        let mut buffer = MetalBuffer::new_typed::<f32>(device, 256).unwrap();

        // Write directly through unified memory
        {
            let slice = buffer.as_mut_slice::<f32>();
            for (i, val) in slice.iter_mut().enumerate() {
                *val = i as f32;
            }
        }

        // Read directly through unified memory
        {
            let slice = buffer.as_slice::<f32>();
            assert_eq!(slice[0], 0.0);
            assert_eq!(slice[255], 255.0);
        }
    }
}
