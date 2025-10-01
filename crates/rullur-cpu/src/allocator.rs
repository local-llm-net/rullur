//! CPU memory allocator

use parking_lot::RwLock;
use rullur_core::{BufferId, Result, RullurError};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

/// CPU memory allocator
pub struct CpuAllocator {
    /// Map from buffer ID to actual memory
    buffers: Arc<RwLock<HashMap<BufferId, Vec<u8>>>>,

    /// Next buffer ID
    next_id: AtomicU64,

    /// Total allocated bytes
    total_allocated: AtomicU64,
}

impl CpuAllocator {
    /// Create a new CPU allocator
    pub fn new() -> Self {
        Self {
            buffers: Arc::new(RwLock::new(HashMap::new())),
            next_id: AtomicU64::new(0),
            total_allocated: AtomicU64::new(0),
        }
    }

    /// Allocate a buffer
    pub fn allocate(&self, size_bytes: usize) -> Result<BufferId> {
        // Allocate memory
        let buffer = vec![0u8; size_bytes];

        // Get buffer ID
        let id = BufferId(self.next_id.fetch_add(1, Ordering::SeqCst));

        // Store buffer
        self.buffers.write().insert(id, buffer);

        // Track allocation
        self.total_allocated.fetch_add(size_bytes as u64, Ordering::SeqCst);

        Ok(id)
    }

    /// Free a buffer
    pub fn free(&self, buffer_id: BufferId) -> Result<()> {
        let mut buffers = self.buffers.write();

        if let Some(buffer) = buffers.remove(&buffer_id) {
            let size = buffer.len();
            self.total_allocated.fetch_sub(size as u64, Ordering::SeqCst);
            Ok(())
        } else {
            Err(RullurError::AllocationError(format!(
                "Buffer {:?} not found",
                buffer_id
            )))
        }
    }

    /// Get a buffer as a slice
    pub fn get_buffer(&self, buffer_id: BufferId) -> Result<Vec<u8>> {
        let buffers = self.buffers.read();

        buffers
            .get(&buffer_id)
            .map(|b| b.clone())
            .ok_or_else(|| {
                RullurError::AllocationError(format!("Buffer {:?} not found", buffer_id))
            })
    }

    /// Get a buffer as a mutable reference
    pub fn get_buffer_mut(&self, buffer_id: BufferId) -> Result<Vec<u8>> {
        let buffers = self.buffers.read();

        buffers
            .get(&buffer_id)
            .map(|b| b.clone())
            .ok_or_else(|| {
                RullurError::AllocationError(format!("Buffer {:?} not found", buffer_id))
            })
    }

    /// Update a buffer's contents
    pub fn update_buffer(&self, buffer_id: BufferId, data: Vec<u8>) -> Result<()> {
        let mut buffers = self.buffers.write();

        if let Some(buffer) = buffers.get_mut(&buffer_id) {
            *buffer = data;
            Ok(())
        } else {
            Err(RullurError::AllocationError(format!(
                "Buffer {:?} not found",
                buffer_id
            )))
        }
    }

    /// Get total allocated bytes
    pub fn total_allocated(&self) -> usize {
        self.total_allocated.load(Ordering::SeqCst) as usize
    }

    /// Get number of buffers
    pub fn num_buffers(&self) -> usize {
        self.buffers.read().len()
    }
}

impl Default for CpuAllocator {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_allocate_free() {
        let allocator = CpuAllocator::new();

        let buffer_id = allocator.allocate(1024).unwrap();
        assert_eq!(allocator.total_allocated(), 1024);
        assert_eq!(allocator.num_buffers(), 1);

        allocator.free(buffer_id).unwrap();
        assert_eq!(allocator.total_allocated(), 0);
        assert_eq!(allocator.num_buffers(), 0);
    }

    #[test]
    fn test_multiple_allocations() {
        let allocator = CpuAllocator::new();

        let id1 = allocator.allocate(1024).unwrap();
        let id2 = allocator.allocate(2048).unwrap();
        let id3 = allocator.allocate(512).unwrap();

        assert_eq!(allocator.total_allocated(), 3584);
        assert_eq!(allocator.num_buffers(), 3);

        allocator.free(id2).unwrap();
        assert_eq!(allocator.total_allocated(), 1536);
        assert_eq!(allocator.num_buffers(), 2);
    }

    #[test]
    fn test_get_buffer() {
        let allocator = CpuAllocator::new();

        let id = allocator.allocate(10).unwrap();
        let data = vec![1, 2, 3, 4, 5, 6, 7, 8, 9, 10];

        allocator.update_buffer(id, data.clone()).unwrap();

        let retrieved = allocator.get_buffer(id).unwrap();
        assert_eq!(retrieved, data);
    }
}
