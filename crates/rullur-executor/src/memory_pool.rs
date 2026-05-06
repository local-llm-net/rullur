//! Memory pool for efficient tensor allocation
//!
//! Implements pooled memory allocation to reduce allocation overhead and fragmentation.
//!
//! # Key Features
//!
//! - **Pre-allocated Pools**: Allocate large chunks upfront, subdivide on demand
//! - **Size Classes**: Group allocations by size for better reuse
//! - **Zero Allocation**: Reuse tensors between inference steps
//! - **Thread-Safe**: Concurrent allocation/deallocation
//!
//! # Architecture
//!
//! ```text
//! ┌─────────────────┐
//! │  Memory Pool    │
//! ├─────────────────┤
//! │ Weight Pool     │ ← Static, never freed
//! │ KV Cache Pool   │ ← PagedAttention blocks
//! │ Activation Pool │ ← Reused per-layer
//! └─────────────────┘
//! ```

use parking_lot::{Mutex, RwLock};
use rullur_core::{Result, RullurError};
use std::collections::{HashMap, VecDeque};
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::sync::Arc;

/// Pool type for different usage patterns
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PoolType {
    /// For model weights (static, never freed)
    Weights,
    /// For KV cache blocks (paged, can grow)
    KVCache,
    /// For activation tensors (reused frequently)
    Activations,
}

/// Memory pool ID
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct PoolId(pub u64);

/// Memory block handle
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BlockHandle {
    pub pool_id: PoolId,
    pub block_id: u64,
}

/// A single memory block
#[derive(Debug)]
struct MemoryBlock {
    /// Block ID
    id: u64,

    /// Size in bytes
    size: usize,

    /// Actual memory
    data: Vec<u8>,

    /// Is currently allocated?
    in_use: bool,
}

/// Size class for grouping similar-sized allocations
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct SizeClass {
    /// Minimum size (inclusive)
    min_size: usize,

    /// Maximum size (inclusive)
    max_size: usize,
}

impl SizeClass {
    /// Get size class for a given allocation size
    fn for_size(size: usize) -> Self {
        // Round up to nearest power of 2
        let class_size = size.next_power_of_two();
        Self {
            min_size: class_size / 2 + 1,
            max_size: class_size,
        }
    }

    /// Actual allocation size for this class
    fn alloc_size(&self) -> usize {
        self.max_size
    }
}

/// Memory pool for a specific type
#[derive(Debug)]
struct TypedPool {
    /// Pool type
    pool_type: PoolType,

    /// Blocks grouped by size class
    blocks: HashMap<SizeClass, VecDeque<MemoryBlock>>,

    /// Next block ID
    next_block_id: u64,

    /// Total allocated bytes
    total_allocated: usize,

    /// Total bytes in use
    bytes_in_use: usize,

    /// Number of allocations served
    num_allocs: usize,

    /// Number of hits from pool
    num_hits: usize,
}

impl TypedPool {
    fn new(pool_type: PoolType) -> Self {
        Self {
            pool_type,
            blocks: HashMap::new(),
            next_block_id: 0,
            total_allocated: 0,
            bytes_in_use: 0,
            num_allocs: 0,
            num_hits: 0,
        }
    }

    /// Allocate a block from the pool
    fn allocate(&mut self, size: usize) -> BlockHandle {
        self.num_allocs += 1;

        let size_class = SizeClass::for_size(size);
        let alloc_size = size_class.alloc_size();

        // Try to reuse existing free block
        if let Some(blocks) = self.blocks.get_mut(&size_class) {
            // Find first block that is not in use
            if let Some(pos) = blocks.iter().position(|b| !b.in_use) {
                let mut block = blocks.remove(pos).unwrap();
                block.in_use = true;
                self.bytes_in_use += block.size;
                self.num_hits += 1;

                let block_id = block.id;
                blocks.push_back(block);

                return BlockHandle {
                    pool_id: PoolId(0), // Will be set by caller
                    block_id,
                };
            }
        }

        // No reusable block found, allocate new
        let block = MemoryBlock {
            id: self.next_block_id,
            size: alloc_size,
            data: vec![0u8; alloc_size],
            in_use: true,
        };

        let block_id = block.id;
        self.next_block_id += 1;
        self.total_allocated += alloc_size;
        self.bytes_in_use += alloc_size;

        self.blocks
            .entry(size_class)
            .or_insert_with(VecDeque::new)
            .push_back(block);

        BlockHandle {
            pool_id: PoolId(0), // Will be set by caller
            block_id,
        }
    }

    /// Free a block back to the pool
    fn free(&mut self, block_id: u64) -> Result<()> {
        // Find the block
        for blocks in self.blocks.values_mut() {
            for block in blocks.iter_mut() {
                if block.id == block_id && block.in_use {
                    block.in_use = false;
                    self.bytes_in_use -= block.size;

                    // For activation pool, clear the data
                    if self.pool_type == PoolType::Activations {
                        block.data.fill(0);
                    }

                    return Ok(());
                }
            }
        }

        Err(RullurError::AllocationError(format!(
            "Block {} not found or already freed",
            block_id
        )))
    }

    /// Get mutable access to block data
    fn get_mut(&mut self, block_id: u64) -> Result<&mut [u8]> {
        for blocks in self.blocks.values_mut() {
            for block in blocks.iter_mut() {
                if block.id == block_id {
                    return Ok(&mut block.data);
                }
            }
        }

        Err(RullurError::AllocationError(format!(
            "Block {} not found",
            block_id
        )))
    }

    /// Get read-only access to block data
    fn get(&self, block_id: u64) -> Result<&[u8]> {
        for blocks in self.blocks.values() {
            for block in blocks.iter() {
                if block.id == block_id {
                    return Ok(&block.data);
                }
            }
        }

        Err(RullurError::AllocationError(format!(
            "Block {} not found",
            block_id
        )))
    }

    /// Get pool hit rate
    fn hit_rate(&self) -> f64 {
        if self.num_allocs == 0 {
            return 0.0;
        }
        self.num_hits as f64 / self.num_allocs as f64
    }
}

/// Multi-pool memory manager
pub struct MemoryPoolManager {
    /// Pools by type
    pools: RwLock<HashMap<PoolType, TypedPool>>,

    /// Pool statistics
    total_allocated: AtomicUsize,
    total_in_use: AtomicUsize,
}

impl MemoryPoolManager {
    /// Create a new memory pool manager
    pub fn new() -> Self {
        let mut pools = HashMap::new();
        pools.insert(PoolType::Weights, TypedPool::new(PoolType::Weights));
        pools.insert(PoolType::KVCache, TypedPool::new(PoolType::KVCache));
        pools.insert(PoolType::Activations, TypedPool::new(PoolType::Activations));

        Self {
            pools: RwLock::new(pools),
            total_allocated: AtomicUsize::new(0),
            total_in_use: AtomicUsize::new(0),
        }
    }

    /// Allocate from a specific pool
    pub fn allocate(&self, pool_type: PoolType, size: usize) -> Result<BlockHandle> {
        let mut pools = self.pools.write();
        let pool = pools.get_mut(&pool_type).ok_or_else(|| {
            RullurError::AllocationError(format!("Pool {:?} not found", pool_type))
        })?;

        let mut handle = pool.allocate(size);
        handle.pool_id = PoolId(pool_type as u64);

        // Update global stats
        self.total_allocated.store(
            pools.values().map(|p| p.total_allocated).sum(),
            Ordering::Relaxed,
        );
        self.total_in_use.store(
            pools.values().map(|p| p.bytes_in_use).sum(),
            Ordering::Relaxed,
        );

        Ok(handle)
    }

    /// Free a block
    pub fn free(&self, handle: BlockHandle) -> Result<()> {
        let pool_type = PoolType::from_pool_id(handle.pool_id)?;
        let mut pools = self.pools.write();
        let pool = pools.get_mut(&pool_type).ok_or_else(|| {
            RullurError::AllocationError(format!("Pool {:?} not found", pool_type))
        })?;

        pool.free(handle.block_id)?;

        // Update global stats
        self.total_in_use.store(
            pools.values().map(|p| p.bytes_in_use).sum(),
            Ordering::Relaxed,
        );

        Ok(())
    }

    /// Get mutable access to block data
    pub fn get_mut(&self, handle: BlockHandle) -> Result<Vec<u8>> {
        let pool_type = PoolType::from_pool_id(handle.pool_id)?;
        let mut pools = self.pools.write();
        let pool = pools.get_mut(&pool_type).ok_or_else(|| {
            RullurError::AllocationError(format!("Pool {:?} not found", pool_type))
        })?;

        Ok(pool.get_mut(handle.block_id)?.to_vec())
    }

    /// Get read-only access to block data
    pub fn get(&self, handle: BlockHandle) -> Result<Vec<u8>> {
        let pool_type = PoolType::from_pool_id(handle.pool_id)?;
        let pools = self.pools.read();
        let pool = pools.get(&pool_type).ok_or_else(|| {
            RullurError::AllocationError(format!("Pool {:?} not found", pool_type))
        })?;

        Ok(pool.get(handle.block_id)?.to_vec())
    }

    /// Get total allocated bytes across all pools
    pub fn total_allocated(&self) -> usize {
        self.total_allocated.load(Ordering::Relaxed)
    }

    /// Get total bytes in use across all pools
    pub fn total_in_use(&self) -> usize {
        self.total_in_use.load(Ordering::Relaxed)
    }

    /// Get pool statistics
    pub fn stats(&self, pool_type: PoolType) -> Result<PoolStats> {
        let pools = self.pools.read();
        let pool = pools.get(&pool_type).ok_or_else(|| {
            RullurError::AllocationError(format!("Pool {:?} not found", pool_type))
        })?;

        Ok(PoolStats {
            pool_type,
            total_allocated: pool.total_allocated,
            bytes_in_use: pool.bytes_in_use,
            num_blocks: pool.blocks.values().map(|v| v.len()).sum(),
            num_allocs: pool.num_allocs,
            num_hits: pool.num_hits,
            hit_rate: pool.hit_rate(),
        })
    }

    /// Print statistics for all pools
    pub fn print_stats(&self) {
        println!("Memory Pool Statistics:");
        println!("  Total allocated: {} bytes", self.total_allocated());
        println!("  Total in use: {} bytes", self.total_in_use());
        println!();

        for pool_type in &[PoolType::Weights, PoolType::KVCache, PoolType::Activations] {
            if let Ok(stats) = self.stats(*pool_type) {
                println!("  {:?} Pool:", stats.pool_type);
                println!("    Allocated: {} bytes", stats.total_allocated);
                println!("    In use: {} bytes", stats.bytes_in_use);
                println!("    Blocks: {}", stats.num_blocks);
                println!("    Allocations: {}", stats.num_allocs);
                println!(
                    "    Hits: {} ({:.1}% hit rate)",
                    stats.num_hits,
                    stats.hit_rate * 100.0
                );
                println!();
            }
        }
    }
}

impl Default for MemoryPoolManager {
    fn default() -> Self {
        Self::new()
    }
}

/// Pool statistics
#[derive(Debug, Clone)]
pub struct PoolStats {
    pub pool_type: PoolType,
    pub total_allocated: usize,
    pub bytes_in_use: usize,
    pub num_blocks: usize,
    pub num_allocs: usize,
    pub num_hits: usize,
    pub hit_rate: f64,
}

impl PoolType {
    fn from_pool_id(pool_id: PoolId) -> Result<Self> {
        match pool_id.0 {
            0 => Ok(PoolType::Weights),
            1 => Ok(PoolType::KVCache),
            2 => Ok(PoolType::Activations),
            _ => Err(RullurError::AllocationError(format!(
                "Invalid pool ID: {}",
                pool_id.0
            ))),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_size_class() {
        assert_eq!(SizeClass::for_size(100).alloc_size(), 128);
        assert_eq!(SizeClass::for_size(1024).alloc_size(), 1024);
        assert_eq!(SizeClass::for_size(1025).alloc_size(), 2048);
    }

    #[test]
    fn test_pool_allocate_free() {
        let manager = MemoryPoolManager::new();

        let handle = manager.allocate(PoolType::Activations, 1024).unwrap();
        assert_eq!(manager.total_in_use(), 1024);

        manager.free(handle).unwrap();
        assert_eq!(manager.total_in_use(), 0);
    }

    #[test]
    fn test_pool_reuse() {
        let manager = MemoryPoolManager::new();

        // Allocate and free
        let handle1 = manager.allocate(PoolType::Activations, 1024).unwrap();
        manager.free(handle1).unwrap();

        // Second allocation should reuse
        let _handle2 = manager.allocate(PoolType::Activations, 1024).unwrap();

        let stats = manager.stats(PoolType::Activations).unwrap();
        assert_eq!(stats.num_allocs, 2);
        assert_eq!(stats.num_hits, 1);
        assert_eq!(stats.hit_rate, 0.5);
    }

    #[test]
    fn test_multiple_pools() {
        let manager = MemoryPoolManager::new();

        let h1 = manager.allocate(PoolType::Weights, 1024).unwrap();
        let h2 = manager.allocate(PoolType::KVCache, 2048).unwrap();
        let h3 = manager.allocate(PoolType::Activations, 512).unwrap();

        assert!(manager.total_in_use() >= 1024 + 2048 + 512);

        manager.free(h1).unwrap();
        manager.free(h2).unwrap();
        manager.free(h3).unwrap();

        assert_eq!(manager.total_in_use(), 0);
    }

    #[test]
    fn test_large_kv_cache_blocks() {
        let manager = MemoryPoolManager::new();

        // Simulate paged KV cache allocations (16MB blocks)
        let block_size = 16_777_216; // 16MB like LLaMA KV cache

        // Allocate first block
        let h1 = manager.allocate(PoolType::KVCache, block_size).unwrap();
        println!(
            "Allocated h1: pool_id={:?}, block_id={}",
            h1.pool_id, h1.block_id
        );

        // Allocate second block
        let h2 = manager.allocate(PoolType::KVCache, block_size).unwrap();
        println!(
            "Allocated h2: pool_id={:?}, block_id={}",
            h2.pool_id, h2.block_id
        );

        // Free first block
        println!("Freeing h1...");
        manager.free(h1).unwrap();

        // Free second block
        println!("Freeing h2...");
        manager.free(h2).unwrap();

        assert_eq!(manager.total_in_use(), 0);
    }
}
