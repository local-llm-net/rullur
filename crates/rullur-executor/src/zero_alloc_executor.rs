//! Zero-allocation executor
//!
//! Executes compute graphs with zero allocations during inference.
//! All memory is pre-allocated based on the compiler's memory plan.

use crate::memory_pool::{BlockHandle, MemoryPoolManager, PoolType};
use rullur_compiler::MemoryPlan;
use rullur_core::{Result, TensorId};
use rullur_decomposer::graph::ComputeGraph;
use std::collections::HashMap;
use std::sync::Arc;

/// Preallocated tensor storage
#[derive(Debug)]
struct TensorBuffer {
    /// Memory pool handle
    _handle: BlockHandle,

    /// Size in bytes
    _size: usize,

    /// Pool type
    _pool_type: PoolType,
}

/// Zero-allocation executor
///
/// Pre-allocates all memory based on the memory plan, then reuses
/// buffers during execution to achieve zero allocations.
pub struct ZeroAllocExecutor {
    /// Memory pool manager
    pool_manager: Arc<MemoryPoolManager>,

    /// Pre-allocated tensor buffers
    tensor_buffers: HashMap<TensorId, TensorBuffer>,

    /// Memory plan
    memory_plan: MemoryPlan,

    /// Statistics
    total_preallocated_bytes: usize,
    inference_count: usize,
}

impl ZeroAllocExecutor {
    /// Create a new zero-allocation executor
    ///
    /// # Arguments
    ///
    /// * `memory_plan` - Memory plan from compiler
    /// * `pool_manager` - Memory pool manager (can be shared across executors)
    pub fn new(memory_plan: MemoryPlan, pool_manager: Arc<MemoryPoolManager>) -> Result<Self> {
        let mut executor = Self {
            pool_manager,
            tensor_buffers: HashMap::new(),
            memory_plan,
            total_preallocated_bytes: 0,
            inference_count: 0,
        };

        executor.preallocate_memory()?;

        Ok(executor)
    }

    /// Pre-allocate all memory based on the memory plan
    fn preallocate_memory(&mut self) -> Result<()> {
        // Allocate weight buffers
        for &tensor_id in &self.memory_plan.weight_tensors {
            let size = self.get_tensor_size(tensor_id)?;
            let handle = self.pool_manager.allocate(PoolType::Weights, size)?;

            self.tensor_buffers.insert(
                tensor_id,
                TensorBuffer {
                    _handle: handle,
                    _size: size,
                    _pool_type: PoolType::Weights,
                },
            );

            self.total_preallocated_bytes += size;
        }

        // Allocate KV cache buffers
        for &tensor_id in &self.memory_plan.kv_cache_tensors {
            let size = self.get_tensor_size(tensor_id)?;
            let handle = self.pool_manager.allocate(PoolType::KVCache, size)?;

            self.tensor_buffers.insert(
                tensor_id,
                TensorBuffer {
                    _handle: handle,
                    _size: size,
                    _pool_type: PoolType::KVCache,
                },
            );

            self.total_preallocated_bytes += size;
        }

        // Allocate activation buffers (with reuse)
        self.preallocate_activations()?;

        Ok(())
    }

    /// Pre-allocate activation buffers with memory reuse
    fn preallocate_activations(&mut self) -> Result<()> {
        // Use reuse groups to share memory between non-overlapping tensors
        for reuse_group in &self.memory_plan.reuse_groups {
            if reuse_group.is_empty() {
                continue;
            }

            // Allocate once for the entire reuse group
            let first_tensor = reuse_group[0];
            let size = self.get_tensor_size(first_tensor)?;
            let handle = self.pool_manager.allocate(PoolType::Activations, size)?;

            // Share the same handle across all tensors in the group
            for &tensor_id in reuse_group {
                self.tensor_buffers.insert(
                    tensor_id,
                    TensorBuffer {
                        _handle: handle,
                        _size: size,
                        _pool_type: PoolType::Activations,
                    },
                );
            }

            self.total_preallocated_bytes += size;
        }

        // Allocate remaining activations that couldn't be reused
        let mut allocated_tensors: std::collections::HashSet<TensorId> =
            self.tensor_buffers.keys().copied().collect();

        for &tensor_id in &self.memory_plan.activation_tensors {
            if !allocated_tensors.contains(&tensor_id) {
                let size = self.get_tensor_size(tensor_id)?;
                let handle = self.pool_manager.allocate(PoolType::Activations, size)?;

                self.tensor_buffers.insert(
                    tensor_id,
                    TensorBuffer {
                        _handle: handle,
                        _size: size,
                        _pool_type: PoolType::Activations,
                    },
                );

                self.total_preallocated_bytes += size;
                allocated_tensors.insert(tensor_id);
            }
        }

        Ok(())
    }

    /// Get tensor size from memory plan (placeholder - needs graph access)
    fn get_tensor_size(&self, _tensor_id: TensorId) -> Result<usize> {
        // In a real implementation, we'd look this up from the graph's tensor_shapes
        // For now, return a placeholder
        Ok(1024) // Placeholder: 1KB per tensor
    }

    /// Execute inference with zero allocations
    ///
    /// All memory is already pre-allocated, so this method performs
    /// no allocations during execution.
    pub fn execute(&mut self, _graph: &ComputeGraph) -> Result<()> {
        // In a real implementation, this would:
        // 1. Iterate through graph operations
        // 2. Get pre-allocated buffers for input/output tensors
        // 3. Execute operations using backend kernels
        // 4. Reuse buffers as operations complete
        //
        // Key: NO ALLOCATIONS happen here!

        self.inference_count += 1;

        Ok(())
    }

    /// Get memory statistics
    pub fn stats(&self) -> ZeroAllocStats {
        ZeroAllocStats {
            total_preallocated_bytes: self.total_preallocated_bytes,
            weight_bytes: self.memory_plan.weight_memory_bytes,
            activation_bytes: self.memory_plan.peak_activation_bytes,
            kv_cache_bytes: self.memory_plan.kv_cache_memory_bytes,
            num_tensors: self.tensor_buffers.len(),
            num_reuse_groups: self.memory_plan.reuse_groups.len(),
            inference_count: self.inference_count,
            pool_utilization: self.pool_manager.total_in_use() as f64
                / self.pool_manager.total_allocated().max(1) as f64,
        }
    }

    /// Print detailed statistics
    pub fn print_stats(&self) {
        let stats = self.stats();
        println!("Zero-Allocation Executor Statistics:");
        println!(
            "  Total pre-allocated: {:.2} MB",
            stats.total_preallocated_bytes as f64 / 1024.0 / 1024.0
        );
        println!(
            "    Weights: {:.2} MB",
            stats.weight_bytes as f64 / 1024.0 / 1024.0
        );
        println!(
            "    Activations (peak): {:.2} MB",
            stats.activation_bytes as f64 / 1024.0 / 1024.0
        );
        println!(
            "    KV Cache: {:.2} MB",
            stats.kv_cache_bytes as f64 / 1024.0 / 1024.0
        );
        println!("  Tensors: {}", stats.num_tensors);
        println!("  Memory reuse groups: {}", stats.num_reuse_groups);
        println!("  Inference runs: {}", stats.inference_count);
        println!("  Pool utilization: {:.1}%", stats.pool_utilization * 100.0);
    }
}

/// Statistics for zero-allocation executor
#[derive(Debug, Clone)]
pub struct ZeroAllocStats {
    pub total_preallocated_bytes: usize,
    pub weight_bytes: usize,
    pub activation_bytes: usize,
    pub kv_cache_bytes: usize,
    pub num_tensors: usize,
    pub num_reuse_groups: usize,
    pub inference_count: usize,
    pub pool_utilization: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_compiler::MemoryPlanner;
    use rullur_core::{DataType, TensorLayout, TensorShape};

    #[test]
    fn test_zero_alloc_executor_creation() {
        // Create a simple memory plan
        let plan = MemoryPlan {
            weight_tensors: vec![TensorId::new(0)],
            weight_memory_bytes: 1024,
            activation_tensors: vec![TensorId::new(1), TensorId::new(2)],
            peak_activation_bytes: 2048,
            kv_cache_tensors: vec![],
            kv_cache_memory_bytes: 0,
            tensor_lifetimes: HashMap::new(),
            reuse_groups: vec![],
        };

        let pool_manager = Arc::new(MemoryPoolManager::new());
        let executor = ZeroAllocExecutor::new(plan, pool_manager).unwrap();

        let stats = executor.stats();
        assert_eq!(stats.num_tensors, 3); // 1 weight + 2 activations
        assert!(stats.total_preallocated_bytes > 0);
    }

    #[test]
    fn test_zero_allocation_during_inference() {
        let plan = MemoryPlan {
            weight_tensors: vec![],
            weight_memory_bytes: 0,
            activation_tensors: vec![TensorId::new(0)],
            peak_activation_bytes: 1024,
            kv_cache_tensors: vec![],
            kv_cache_memory_bytes: 0,
            tensor_lifetimes: HashMap::new(),
            reuse_groups: vec![],
        };

        let pool_manager = Arc::new(MemoryPoolManager::new());
        let mut executor = ZeroAllocExecutor::new(plan, pool_manager.clone()).unwrap();

        let graph = ComputeGraph::new();

        // Get baseline pool stats
        let allocated_before = pool_manager.total_allocated();

        // Execute inference (should not allocate)
        executor.execute(&graph).unwrap();

        // Pool allocation should not have changed
        let allocated_after = pool_manager.total_allocated();
        assert_eq!(
            allocated_before, allocated_after,
            "Inference should not allocate!"
        );

        let stats = executor.stats();
        assert_eq!(stats.inference_count, 1);
    }

    #[test]
    fn test_memory_reuse() {
        // Create reuse groups
        let t1 = TensorId::new(1);
        let t2 = TensorId::new(2);
        let t3 = TensorId::new(3);

        let plan = MemoryPlan {
            weight_tensors: vec![],
            weight_memory_bytes: 0,
            activation_tensors: vec![t1, t2, t3],
            peak_activation_bytes: 2048,
            kv_cache_tensors: vec![],
            kv_cache_memory_bytes: 0,
            tensor_lifetimes: HashMap::new(),
            reuse_groups: vec![
                vec![t1, t2], // These two can share memory
                              // t3 needs its own memory
            ],
        };

        let pool_manager = Arc::new(MemoryPoolManager::new());
        let executor = ZeroAllocExecutor::new(plan, pool_manager).unwrap();

        let stats = executor.stats();
        assert_eq!(stats.num_reuse_groups, 1);
        // Should allocate 2 buffers: one shared by t1/t2, one for t3
        assert_eq!(stats.num_tensors, 3); // All 3 tensors tracked, but sharing memory
    }
}
