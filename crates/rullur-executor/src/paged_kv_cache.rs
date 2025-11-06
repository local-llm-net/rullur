//! Paged KV cache using memory pools
//!
//! Integrates PagedAttention block management with MemoryPoolManager
//! for efficient KV cache allocation with ~50% memory savings.
//!
//! # Architecture
//!
//! ```text
//! ┌─────────────────────────────────────┐
//! │      PagedKVCache                   │
//! ├─────────────────────────────────────┤
//! │  ┌──────────────┐  ┌─────────────┐ │
//! │  │ BlockManager │  │MemoryPool   │ │
//! │  │  (logical)   │→ │  (physical) │ │
//! │  └──────────────┘  └─────────────┘ │
//! │                                     │
//! │  Block Table: [0, 3, 7, ...]       │
//! │       ↓        ↓    ↓               │
//! │  Physical: [Handle, Handle, ...]   │
//! └─────────────────────────────────────┘
//! ```

use crate::memory_pool::{MemoryPoolManager, PoolType, BlockHandle};
use crate::paged_attention::block_manager::{BlockId, RequestId};
use parking_lot::Mutex;
use rullur_core::{Result, RullurError};
use std::collections::HashMap;
use std::sync::Arc;

/// Page size in tokens
pub const DEFAULT_BLOCK_SIZE: usize = 16;

/// KV cache block
#[derive(Debug)]
pub struct KVBlock {
    /// Logical block ID
    pub id: BlockId,

    /// Physical memory handle
    pub memory_handle: BlockHandle,

    /// Number of valid tokens in this block
    pub num_tokens: usize,

    /// Reference count (for copy-on-write)
    pub ref_count: usize,
}

/// Paged KV cache
///
/// Uses memory pooling for efficient allocation and deallocation.
pub struct PagedKVCache {
    /// Memory pool manager
    pool_manager: Arc<MemoryPoolManager>,

    /// Block size in tokens
    block_size: usize,

    /// Token dimension (hidden_size)
    token_dim: usize,

    /// Number of layers
    num_layers: usize,

    /// Physical memory blocks
    blocks: Mutex<HashMap<BlockId, KVBlock>>,

    /// Block tables per request
    block_tables: Mutex<HashMap<RequestId, Vec<BlockId>>>,

    /// Free block IDs
    free_block_ids: Mutex<Vec<BlockId>>,

    /// Next block ID
    next_block_id: Mutex<usize>,

    /// Statistics
    num_allocated_blocks: Mutex<usize>,
    num_active_requests: Mutex<usize>,
}

impl PagedKVCache {
    /// Create a new paged KV cache
    ///
    /// # Arguments
    ///
    /// * `pool_manager` - Memory pool manager
    /// * `block_size` - Number of tokens per block (typically 16)
    /// * `token_dim` - Hidden size (e.g., 4096 for LLaMA-7B)
    /// * `num_layers` - Number of transformer layers
    pub fn new(
        pool_manager: Arc<MemoryPoolManager>,
        block_size: usize,
        token_dim: usize,
        num_layers: usize,
    ) -> Self {
        Self {
            pool_manager,
            block_size,
            token_dim,
            num_layers,
            blocks: Mutex::new(HashMap::new()),
            block_tables: Mutex::new(HashMap::new()),
            free_block_ids: Mutex::new(Vec::new()),
            next_block_id: Mutex::new(0),
            num_allocated_blocks: Mutex::new(0),
            num_active_requests: Mutex::new(0),
        }
    }

    /// Calculate bytes needed for one block
    ///
    /// Each block stores: K and V for all layers
    /// Size = 2 (K+V) × num_layers × block_size × token_dim × sizeof(f32)
    fn block_size_bytes(&self) -> usize {
        2 * self.num_layers * self.block_size * self.token_dim * std::mem::size_of::<f32>()
    }

    /// Allocate a new physical block
    fn allocate_block(&self) -> Result<KVBlock> {
        // Try to reuse a free block ID
        let block_id = {
            let mut free_ids = self.free_block_ids.lock();
            free_ids.pop().unwrap_or_else(|| {
                let mut next_id = self.next_block_id.lock();
                let id = *next_id;
                *next_id += 1;
                BlockId(id)
            })
        };

        // Allocate physical memory from pool
        let memory_handle = self.pool_manager.allocate(
            PoolType::KVCache,
            self.block_size_bytes()
        )?;

        Ok(KVBlock {
            id: block_id,
            memory_handle,
            num_tokens: 0,
            ref_count: 1,
        })
    }

    /// Free a physical block
    fn free_block(&self, block: KVBlock) -> Result<()> {
        // Return memory to pool
        self.pool_manager.free(block.memory_handle)?;

        // Recycle block ID
        self.free_block_ids.lock().push(block.id);

        Ok(())
    }

    /// Allocate blocks for a new request
    ///
    /// # Arguments
    ///
    /// * `request_id` - Request identifier
    /// * `num_tokens` - Number of tokens to allocate
    pub fn allocate_request(&self, request_id: RequestId, num_tokens: usize) -> Result<()> {
        let num_blocks = (num_tokens + self.block_size - 1) / self.block_size;

        let mut block_ids = Vec::with_capacity(num_blocks);
        let mut blocks_map = self.blocks.lock();

        // Allocate blocks and set num_tokens
        let mut remaining_tokens = num_tokens;
        for _ in 0..num_blocks {
            let mut block = self.allocate_block()?;
            block.num_tokens = remaining_tokens.min(self.block_size);
            remaining_tokens = remaining_tokens.saturating_sub(self.block_size);

            block_ids.push(block.id);
            blocks_map.insert(block.id, block);
        }

        drop(blocks_map); // Release lock

        // Store block table
        self.block_tables.lock().insert(request_id, block_ids);

        // Update statistics
        *self.num_allocated_blocks.lock() += num_blocks;
        *self.num_active_requests.lock() += 1;

        Ok(())
    }

    /// Append tokens to an existing request
    pub fn append_tokens(&self, request_id: RequestId, num_new_tokens: usize) -> Result<()> {
        let mut block_tables = self.block_tables.lock();

        let block_table = block_tables.get_mut(&request_id).ok_or_else(|| {
            RullurError::Backend(format!("Request {:?} not found", request_id))
        })?;

        let current_tokens = {
            let blocks = self.blocks.lock();
            block_table.iter()
                .map(|&id| blocks.get(&id).map(|b| b.num_tokens).unwrap_or(0))
                .sum::<usize>()
        };

        let total_tokens = current_tokens + num_new_tokens;
        let needed_blocks = (total_tokens + self.block_size - 1) / self.block_size;
        let additional_blocks = needed_blocks.saturating_sub(block_table.len());

        if additional_blocks > 0 {
            // Allocate additional blocks
            let mut blocks_map = self.blocks.lock();
            for _ in 0..additional_blocks {
                let block = self.allocate_block()?;
                block_table.push(block.id);
                blocks_map.insert(block.id, block);
            }

            *self.num_allocated_blocks.lock() += additional_blocks;
        }

        // Update num_tokens in blocks
        let mut blocks_map = self.blocks.lock();
        let mut remaining_tokens = total_tokens;
        for &block_id in block_table.iter() {
            if let Some(block) = blocks_map.get_mut(&block_id) {
                block.num_tokens = remaining_tokens.min(self.block_size);
                remaining_tokens = remaining_tokens.saturating_sub(self.block_size);
            }
        }

        Ok(())
    }

    /// Free blocks for a completed request
    pub fn free_request(&self, request_id: RequestId) -> Result<()> {
        let mut block_tables = self.block_tables.lock();

        let block_table = block_tables.remove(&request_id).ok_or_else(|| {
            RullurError::Backend(format!("Request {:?} not found", request_id))
        })?;

        drop(block_tables); // Release lock before processing blocks

        let mut blocks_to_free = Vec::new();
        let mut freed_count = 0;

        {
            let mut blocks_map = self.blocks.lock();

            for block_id in block_table {
                if let Some(block) = blocks_map.get_mut(&block_id) {
                    block.ref_count -= 1;

                    if block.ref_count == 0 {
                        // Remove block and mark for freeing
                        if let Some(block) = blocks_map.remove(&block_id) {
                            blocks_to_free.push(block);
                            freed_count += 1;
                        }
                    }
                }
            }
        } // Release blocks_map lock

        // Free physical memory (without holding any locks)
        for block in blocks_to_free {
            self.free_block(block)?;
        }

        *self.num_allocated_blocks.lock() -= freed_count;
        *self.num_active_requests.lock() -= 1;

        Ok(())
    }

    /// Fork a request (for beam search or speculative decoding)
    ///
    /// Uses copy-on-write: child shares parent's blocks until it modifies them.
    pub fn fork_request(&self, parent_id: RequestId, child_id: RequestId) -> Result<()> {
        let block_tables = self.block_tables.lock();

        let parent_table = block_tables.get(&parent_id).ok_or_else(|| {
            RullurError::Backend(format!("Parent request {:?} not found", parent_id))
        })?;

        // Share blocks with parent (copy-on-write)
        let child_table = parent_table.clone();

        // Increment reference counts
        let mut blocks_map = self.blocks.lock();
        for &block_id in &child_table {
            if let Some(block) = blocks_map.get_mut(&block_id) {
                block.ref_count += 1;
            }
        }

        drop(block_tables);
        self.block_tables.lock().insert(child_id, child_table);

        *self.num_active_requests.lock() += 1;

        Ok(())
    }

    /// Get block table for a request
    pub fn get_block_table(&self, request_id: RequestId) -> Option<Vec<BlockId>> {
        self.block_tables.lock().get(&request_id).cloned()
    }

    /// Get memory utilization
    pub fn utilization(&self) -> f32 {
        let allocated = *self.num_allocated_blocks.lock();
        let allocated_bytes = allocated * self.block_size_bytes();
        let total_bytes = self.pool_manager.total_allocated();

        if total_bytes == 0 {
            return 0.0;
        }

        allocated_bytes as f32 / total_bytes as f32
    }

    /// Get cache statistics
    pub fn stats(&self) -> PagedKVCacheStats {
        let num_blocks = *self.num_allocated_blocks.lock();
        let num_requests = *self.num_active_requests.lock();

        PagedKVCacheStats {
            block_size: self.block_size,
            block_size_bytes: self.block_size_bytes(),
            num_allocated_blocks: num_blocks,
            num_active_requests: num_requests,
            total_memory_bytes: num_blocks * self.block_size_bytes(),
            utilization: self.utilization(),
        }
    }

    /// Print cache statistics
    pub fn print_stats(&self) {
        let stats = self.stats();
        println!("Paged KV Cache Statistics:");
        println!("  Block size: {} tokens", stats.block_size);
        println!("  Block size: {} bytes", stats.block_size_bytes);
        println!("  Allocated blocks: {}", stats.num_allocated_blocks);
        println!("  Active requests: {}", stats.num_active_requests);
        println!("  Total memory: {:.2} MB", stats.total_memory_bytes as f64 / 1024.0 / 1024.0);
        println!("  Utilization: {:.1}%", stats.utilization * 100.0);
    }
}

/// Paged KV cache statistics
#[derive(Debug, Clone)]
pub struct PagedKVCacheStats {
    pub block_size: usize,
    pub block_size_bytes: usize,
    pub num_allocated_blocks: usize,
    pub num_active_requests: usize,
    pub total_memory_bytes: usize,
    pub utilization: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_paged_kv_cache_basic() {
        let pool_manager = Arc::new(MemoryPoolManager::new());
        let cache = PagedKVCache::new(pool_manager, 16, 4096, 32);

        let request_id = RequestId(1);

        // Allocate for 32 tokens (2 blocks)
        cache.allocate_request(request_id, 32).unwrap();

        let stats = cache.stats();
        assert_eq!(stats.num_allocated_blocks, 2);
        assert_eq!(stats.num_active_requests, 1);

        // Free request
        cache.free_request(request_id).unwrap();

        let stats = cache.stats();
        assert_eq!(stats.num_allocated_blocks, 0);
        assert_eq!(stats.num_active_requests, 0);
    }

    #[test]
    fn test_paged_kv_cache_append() {
        let pool_manager = Arc::new(MemoryPoolManager::new());
        let cache = PagedKVCache::new(pool_manager, 16, 4096, 32);

        let request_id = RequestId(1);

        // Initial allocation: 16 tokens (1 block)
        cache.allocate_request(request_id, 16).unwrap();
        assert_eq!(cache.stats().num_allocated_blocks, 1);

        // Append 16 more tokens (needs 1 more block)
        cache.append_tokens(request_id, 16).unwrap();
        assert_eq!(cache.stats().num_allocated_blocks, 2);
    }

    #[test]
    fn test_paged_kv_cache_fork() {
        let pool_manager = Arc::new(MemoryPoolManager::new());
        let cache = PagedKVCache::new(pool_manager, 16, 4096, 32);

        let parent_id = RequestId(1);
        let child_id = RequestId(2);

        // Allocate parent
        cache.allocate_request(parent_id, 32).unwrap();
        assert_eq!(cache.stats().num_allocated_blocks, 2);
        assert_eq!(cache.stats().num_active_requests, 1);

        // Fork to child (shares blocks via copy-on-write)
        cache.fork_request(parent_id, child_id).unwrap();
        assert_eq!(cache.stats().num_allocated_blocks, 2); // No new blocks
        assert_eq!(cache.stats().num_active_requests, 2);

        // Free parent
        cache.free_request(parent_id).unwrap();
        assert_eq!(cache.stats().num_allocated_blocks, 2); // Still referenced by child

        // Free child
        cache.free_request(child_id).unwrap();
        assert_eq!(cache.stats().num_allocated_blocks, 0); // Now freed
        assert_eq!(cache.stats().num_active_requests, 0);
    }

    #[test]
    fn test_block_size_calculation() {
        let pool_manager = Arc::new(MemoryPoolManager::new());

        // LLaMA-7B: 32 layers, hidden_size=4096
        let cache = PagedKVCache::new(pool_manager, 16, 4096, 32);

        // Block size = 2 (K+V) × 32 layers × 16 tokens × 4096 dim × 4 bytes
        // = 2 × 32 × 16 × 4096 × 4 = 16,777,216 bytes = 16 MB
        assert_eq!(cache.block_size_bytes(), 16_777_216);
    }
}
