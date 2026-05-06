//! Block-based memory allocator for KV cache
//!
//! Manages physical memory blocks similar to OS virtual memory paging.

use parking_lot::Mutex;
use rullur_core::{Result, RullurError};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

/// Block identifier
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockId(pub usize);

/// Physical memory block
#[derive(Debug)]
pub struct Block {
    pub id: BlockId,
    pub ref_count: usize,
}

/// Block table: logical to physical block mapping
pub type BlockTable = Vec<BlockId>;

/// Request identifier
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RequestId(pub u64);

/// Block allocator
///
/// Manages a pool of physical memory blocks and allocates them to requests.
pub struct BlockAllocator {
    /// Block size in tokens
    block_size: usize,

    /// Total number of blocks
    num_blocks: usize,

    /// Free blocks
    free_blocks: Mutex<VecDeque<BlockId>>,

    /// Allocated blocks per request
    block_tables: Mutex<HashMap<RequestId, BlockTable>>,

    /// Block reference counts
    ref_counts: Mutex<HashMap<BlockId, usize>>,
}

impl BlockAllocator {
    /// Create new block allocator
    pub fn new(block_size: usize, num_blocks: usize) -> Self {
        let free_blocks: VecDeque<BlockId> = (0..num_blocks).map(BlockId).collect();

        Self {
            block_size,
            num_blocks,
            free_blocks: Mutex::new(free_blocks),
            block_tables: Mutex::new(HashMap::new()),
            ref_counts: Mutex::new(HashMap::new()),
        }
    }

    /// Get block size
    pub fn block_size(&self) -> usize {
        self.block_size
    }

    /// Get number of free blocks
    pub fn num_free_blocks(&self) -> usize {
        self.free_blocks.lock().len()
    }

    /// Get total number of blocks
    pub fn num_total_blocks(&self) -> usize {
        self.num_blocks
    }

    /// Share existing blocks with a new request (for prefix caching).
    ///
    /// Increments reference counts and stores the block table.
    /// Additional blocks can be appended with `append_tokens`.
    pub fn share_blocks(&self, request_id: RequestId, blocks: &[BlockId]) -> Result<()> {
        let mut block_tables = self.block_tables.lock();
        if block_tables.contains_key(&request_id) {
            return Err(RullurError::Backend(format!(
                "Request {:?} already has a block table",
                request_id
            )));
        }

        let mut ref_counts = self.ref_counts.lock();
        for &block_id in blocks {
            *ref_counts.entry(block_id).or_insert(0) += 1;
        }

        block_tables.insert(request_id, blocks.to_vec());
        Ok(())
    }

    /// Allocate blocks for a new request
    ///
    /// # Arguments
    ///
    /// * `request_id` - Request identifier
    /// * `num_tokens` - Number of tokens to allocate
    pub fn allocate(&self, request_id: RequestId, num_tokens: usize) -> Result<()> {
        // Skip if already allocated (idempotent)
        {
            let block_tables = self.block_tables.lock();
            if block_tables.contains_key(&request_id) {
                return Ok(());
            }
        }

        let num_blocks = (num_tokens + self.block_size - 1) / self.block_size;

        let mut free_blocks = self.free_blocks.lock();
        if free_blocks.len() < num_blocks {
            return Err(RullurError::Backend(format!(
                "Out of memory: requested {} blocks, only {} available",
                num_blocks,
                free_blocks.len()
            )));
        }

        // Allocate blocks
        let mut block_table = Vec::with_capacity(num_blocks);
        for _ in 0..num_blocks {
            let block_id = free_blocks.pop_front().unwrap();
            block_table.push(block_id);
        }

        // Update reference counts
        let mut ref_counts = self.ref_counts.lock();
        for &block_id in &block_table {
            *ref_counts.entry(block_id).or_insert(0) += 1;
        }

        // Store block table
        let mut block_tables = self.block_tables.lock();
        block_tables.insert(request_id, block_table);

        Ok(())
    }

    /// Append tokens to an existing request
    ///
    /// Allocates additional blocks if needed.
    pub fn append_tokens(&self, request_id: RequestId, num_new_tokens: usize) -> Result<()> {
        let mut block_tables = self.block_tables.lock();

        let block_table = block_tables
            .get_mut(&request_id)
            .ok_or_else(|| RullurError::Backend(format!("Request {:?} not found", request_id)))?;

        let current_tokens = block_table.len() * self.block_size;
        let total_tokens = current_tokens + num_new_tokens;
        let needed_blocks = (total_tokens + self.block_size - 1) / self.block_size;
        let additional_blocks = needed_blocks.saturating_sub(block_table.len());

        if additional_blocks == 0 {
            return Ok(());
        }

        // Allocate additional blocks
        let mut free_blocks = self.free_blocks.lock();
        if free_blocks.len() < additional_blocks {
            return Err(RullurError::Backend(format!(
                "Out of memory: requested {} additional blocks, only {} available",
                additional_blocks,
                free_blocks.len()
            )));
        }

        let mut ref_counts = self.ref_counts.lock();
        for _ in 0..additional_blocks {
            let block_id = free_blocks.pop_front().unwrap();
            block_table.push(block_id);
            *ref_counts.entry(block_id).or_insert(0) += 1;
        }

        Ok(())
    }

    /// Free blocks for a completed request
    pub fn free(&self, request_id: RequestId) -> Result<()> {
        let mut block_tables = self.block_tables.lock();

        let block_table = block_tables
            .remove(&request_id)
            .ok_or_else(|| RullurError::Backend(format!("Request {:?} not found", request_id)))?;

        let mut free_blocks = self.free_blocks.lock();
        let mut ref_counts = self.ref_counts.lock();

        for block_id in block_table {
            let count = ref_counts.get_mut(&block_id).unwrap();
            *count -= 1;

            if *count == 0 {
                ref_counts.remove(&block_id);
                free_blocks.push_back(block_id);
            }
        }

        Ok(())
    }

    /// Get block table for a request
    pub fn get_block_table(&self, request_id: RequestId) -> Option<BlockTable> {
        self.block_tables.lock().get(&request_id).cloned()
    }

    /// Check if can allocate blocks
    pub fn can_allocate(&self, num_tokens: usize) -> bool {
        let num_blocks = (num_tokens + self.block_size - 1) / self.block_size;
        self.free_blocks.lock().len() >= num_blocks
    }

    /// Get memory utilization
    pub fn utilization(&self) -> f32 {
        let free = self.num_free_blocks();
        let total = self.num_total_blocks();
        1.0 - (free as f32 / total as f32)
    }

    /// Fork a request (for beam search or speculative decoding)
    pub fn fork(&self, parent_id: RequestId, child_id: RequestId) -> Result<()> {
        let block_tables = self.block_tables.lock();

        let parent_table = block_tables.get(&parent_id).ok_or_else(|| {
            RullurError::Backend(format!("Parent request {:?} not found", parent_id))
        })?;

        // Share blocks with parent (copy-on-write)
        let child_table = parent_table.clone();

        // Increment reference counts
        let mut ref_counts = self.ref_counts.lock();
        for &block_id in &child_table {
            *ref_counts.get_mut(&block_id).unwrap() += 1;
        }

        drop(block_tables);
        self.block_tables.lock().insert(child_id, child_table);

        Ok(())
    }

    /// Free individual blocks by decrementing their reference counts.
    /// Blocks with ref count reaching zero are returned to the free pool.
    pub fn free_blocks(&self, blocks: &[BlockId]) {
        let mut free_blocks = self.free_blocks.lock();
        let mut ref_counts = self.ref_counts.lock();
        for &block_id in blocks {
            if let Some(count) = ref_counts.get_mut(&block_id) {
                *count = count.saturating_sub(1);
                if *count == 0 {
                    ref_counts.remove(&block_id);
                    free_blocks.push_back(block_id);
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_block_allocator_basic() {
        let allocator = BlockAllocator::new(16, 100);

        assert_eq!(allocator.block_size(), 16);
        assert_eq!(allocator.num_total_blocks(), 100);
        assert_eq!(allocator.num_free_blocks(), 100);
    }

    #[test]
    fn test_allocate_and_free() {
        let allocator = BlockAllocator::new(16, 100);
        let request_id = RequestId(1);

        // Allocate 32 tokens (2 blocks)
        allocator.allocate(request_id, 32).unwrap();
        assert_eq!(allocator.num_free_blocks(), 98);

        let block_table = allocator.get_block_table(request_id).unwrap();
        assert_eq!(block_table.len(), 2);

        // Free
        allocator.free(request_id).unwrap();
        assert_eq!(allocator.num_free_blocks(), 100);
    }

    #[test]
    fn test_append_tokens() {
        let allocator = BlockAllocator::new(16, 100);
        let request_id = RequestId(1);

        // Initial allocation: 16 tokens (1 block)
        allocator.allocate(request_id, 16).unwrap();
        assert_eq!(allocator.num_free_blocks(), 99);

        // Append 8 tokens (total 24 tokens needs 2 blocks: ceil(24/16) = 2)
        allocator.append_tokens(request_id, 8).unwrap();
        assert_eq!(allocator.num_free_blocks(), 98);

        // Append 16 more tokens (total 40 tokens needs 3 blocks: ceil(40/16) = 3)
        allocator.append_tokens(request_id, 16).unwrap();
        assert_eq!(allocator.num_free_blocks(), 97);

        let block_table = allocator.get_block_table(request_id).unwrap();
        assert_eq!(block_table.len(), 3);
    }

    #[test]
    fn test_out_of_memory() {
        let allocator = BlockAllocator::new(16, 2);
        let request_id = RequestId(1);

        // Try to allocate more blocks than available
        let result = allocator.allocate(request_id, 64);
        assert!(result.is_err());
    }

    #[test]
    fn test_can_allocate() {
        let allocator = BlockAllocator::new(16, 10);

        assert!(allocator.can_allocate(16 * 10));
        assert!(!allocator.can_allocate(16 * 11));
    }

    #[test]
    fn test_utilization() {
        let allocator = BlockAllocator::new(16, 100);

        assert_eq!(allocator.utilization(), 0.0);

        allocator.allocate(RequestId(1), 16 * 50).unwrap();
        assert_eq!(allocator.utilization(), 0.5);
    }

    #[test]
    fn test_fork() {
        let allocator = BlockAllocator::new(16, 100);
        let parent_id = RequestId(1);
        let child_id = RequestId(2);

        // Allocate parent
        allocator.allocate(parent_id, 32).unwrap();
        assert_eq!(allocator.num_free_blocks(), 98);

        // Fork to child (shares blocks)
        allocator.fork(parent_id, child_id).unwrap();
        assert_eq!(allocator.num_free_blocks(), 98); // No new blocks allocated

        // Free parent
        allocator.free(parent_id).unwrap();
        assert_eq!(allocator.num_free_blocks(), 98); // Blocks still referenced by child

        // Free child
        allocator.free(child_id).unwrap();
        assert_eq!(allocator.num_free_blocks(), 100); // Now blocks are freed
    }
}
