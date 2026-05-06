//! Hybrid Parallelism: Tensor + Pipeline + Data Parallel
//!
//! Combines multiple parallelism strategies for large-scale distributed inference.
//!
//! # Typical 8-GPU setup
//! ```text
//! TP=4  (tensor parallel within a node)
//! PP=2  (pipeline parallel across nodes)
//! DP=1  (data parallel for batching)
//! World = TP * PP * DP = 8
//! ```

use std::sync::Arc;
use tracing::info;

use crate::backend::{BackendConfig, CollectiveOp, DistributedBackend, ProcessGroup};
use crate::{Device, DistributedTensor, Result, RullurError};

/// Parallelism configuration for distributed inference.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ParallelConfig {
    /// Tensor-parallel size (number of GPUs per pipeline stage)
    pub tensor_parallel_size: usize,

    /// Pipeline-parallel size (number of stages)
    pub pipeline_parallel_size: usize,

    /// Data-parallel size (number of replicas)
    pub data_parallel_size: usize,
}

impl ParallelConfig {
    /// Create a new parallel config.
    ///
    /// # Panics
    /// Panics in debug mode if `tp * pp * dp != world_size`.
    pub fn new(tp: usize, pp: usize, dp: usize, world_size: usize) -> Self {
        let total = tp * pp * dp;
        debug_assert_eq!(
            total, world_size,
            "tp({}) * pp({}) * dp({}) = {} must equal world_size({})",
            tp, pp, dp, total, world_size
        );
        Self {
            tensor_parallel_size: tp,
            pipeline_parallel_size: pp,
            data_parallel_size: dp,
        }
    }

    /// Total world size implied by this config.
    pub fn world_size(&self) -> usize {
        self.tensor_parallel_size * self.pipeline_parallel_size * self.data_parallel_size
    }

    /// Is tensor parallelism enabled?
    pub fn is_tensor_parallel(&self) -> bool {
        self.tensor_parallel_size > 1
    }

    /// Is pipeline parallelism enabled?
    pub fn is_pipeline_parallel(&self) -> bool {
        self.pipeline_parallel_size > 1
    }

    /// Is data parallelism enabled?
    pub fn is_data_parallel(&self) -> bool {
        self.data_parallel_size > 1
    }
}

impl Default for ParallelConfig {
    fn default() -> Self {
        Self {
            tensor_parallel_size: 1,
            pipeline_parallel_size: 1,
            data_parallel_size: 1,
        }
    }
}

/// Process groups for hybrid parallelism.
///
/// Holds the world group plus sub-groups for TP, PP, and DP.
pub struct HybridProcessGroups {
    pub world: ProcessGroup,
    pub tensor_parallel: Vec<ProcessGroup>,
    pub pipeline_parallel: Vec<ProcessGroup>,
    pub data_parallel: Vec<ProcessGroup>,
}

impl HybridProcessGroups {
    /// Build process groups from a parallel config.
    ///
    /// # Layout
    /// Ranks are laid out as `[pp_stage][tp_rank][dp_rank]`.
    pub fn from_config(config: &ParallelConfig) -> Self {
        let tp = config.tensor_parallel_size;
        let pp = config.pipeline_parallel_size;
        let dp = config.data_parallel_size;
        let world_size = config.world_size();

        // Tensor-parallel groups: one per (pp_stage, dp_replica)
        let mut tp_groups = Vec::new();
        for stage in 0..pp {
            for replica in 0..dp {
                let mut ranks = Vec::new();
                for t in 0..tp {
                    let rank = stage * tp * dp + t * dp + replica;
                    ranks.push(rank);
                }
                let ranks_static = leak_vec(ranks);
                tp_groups.push(ProcessGroup::new(tp_groups.len(), ranks_static));
            }
        }

        // Pipeline-parallel groups: one per (tp_rank, dp_replica)
        let mut pp_groups = Vec::new();
        for t in 0..tp {
            for replica in 0..dp {
                let mut ranks = Vec::new();
                for stage in 0..pp {
                    let rank = stage * tp * dp + t * dp + replica;
                    ranks.push(rank);
                }
                let ranks_static = leak_vec(ranks);
                pp_groups.push(ProcessGroup::new(pp_groups.len(), ranks_static));
            }
        }

        // Data-parallel groups: one per (pp_stage, tp_rank)
        let mut dp_groups = Vec::new();
        for stage in 0..pp {
            for t in 0..tp {
                let mut ranks = Vec::new();
                for replica in 0..dp {
                    let rank = stage * tp * dp + t * dp + replica;
                    ranks.push(rank);
                }
                let ranks_static = leak_vec(ranks);
                dp_groups.push(ProcessGroup::new(dp_groups.len(), ranks_static));
            }
        }

        Self {
            world: ProcessGroup::world(),
            tensor_parallel: tp_groups,
            pipeline_parallel: pp_groups,
            data_parallel: dp_groups,
        }
    }

    /// Get the tensor-parallel group that contains `rank`.
    pub fn tp_group_for_rank(&self, rank: usize) -> Option<&ProcessGroup> {
        self.tensor_parallel
            .iter()
            .find(|g| g.ranks.contains(&rank))
    }

    /// Get the pipeline-parallel group that contains `rank`.
    pub fn pp_group_for_rank(&self, rank: usize) -> Option<&ProcessGroup> {
        self.pipeline_parallel
            .iter()
            .find(|g| g.ranks.contains(&rank))
    }

    /// Get the data-parallel group that contains `rank`.
    pub fn dp_group_for_rank(&self, rank: usize) -> Option<&ProcessGroup> {
        self.data_parallel.iter().find(|g| g.ranks.contains(&rank))
    }
}

/// Leak a `Vec<usize>` to get a `&'static [usize]` for `ProcessGroup`.
fn leak_vec(v: Vec<usize>) -> &'static [usize] {
    Box::leak(v.into_boxed_slice())
}

/// Hybrid parallel manager that coordinates TP + PP + DP.
pub struct HybridParallelManager {
    config: ParallelConfig,
    groups: HybridProcessGroups,
    backend: Arc<dyn DistributedBackend>,
}

impl HybridParallelManager {
    /// Create a new hybrid parallel manager.
    pub fn new(config: ParallelConfig, backend: Arc<dyn DistributedBackend>) -> Self {
        let groups = HybridProcessGroups::from_config(&config);
        info!(
            "HybridParallelManager: tp={}, pp={}, dp={}",
            config.tensor_parallel_size, config.pipeline_parallel_size, config.data_parallel_size
        );
        Self {
            config,
            groups,
            backend,
        }
    }

    /// Get the parallelism config.
    pub fn config(&self) -> &ParallelConfig {
        &self.config
    }

    /// Get the process groups.
    pub fn groups(&self) -> &HybridProcessGroups {
        &self.groups
    }

    /// Get the global rank of this process.
    pub fn rank(&self) -> usize {
        self.backend.rank()
    }

    /// All-reduce across the tensor-parallel group containing this rank.
    pub async fn all_reduce_tensor_parallel(
        &self,
        tensor: &mut DistributedTensor,
        op: CollectiveOp,
    ) -> Result<()> {
        let rank = self.backend.rank();
        if let Some(group) = self.groups.tp_group_for_rank(rank) {
            self.backend.all_reduce_group(tensor, op, group).await
        } else {
            Ok(())
        }
    }

    /// All-reduce across the data-parallel group containing this rank.
    pub async fn all_reduce_data_parallel(
        &self,
        tensor: &mut DistributedTensor,
        op: CollectiveOp,
    ) -> Result<()> {
        let rank = self.backend.rank();
        if let Some(group) = self.groups.dp_group_for_rank(rank) {
            self.backend.all_reduce_group(tensor, op, group).await
        } else {
            Ok(())
        }
    }

    /// Get the pipeline stage index for this rank.
    pub fn pipeline_stage(&self) -> usize {
        let rank = self.backend.rank();
        let tp = self.config.tensor_parallel_size;
        let dp = self.config.data_parallel_size;
        rank / (tp * dp)
    }

    /// Get the tensor-parallel rank within the pipeline stage.
    pub fn tensor_parallel_rank(&self) -> usize {
        let rank = self.backend.rank();
        let tp = self.config.tensor_parallel_size;
        let dp = self.config.data_parallel_size;
        (rank % (tp * dp)) / dp
    }

    /// Get the data-parallel replica index.
    pub fn data_parallel_rank(&self) -> usize {
        let rank = self.backend.rank();
        let tp = self.config.tensor_parallel_size;
        let dp = self.config.data_parallel_size;
        rank % dp
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendConfig;
    use crate::nng_backend::NngBackend;

    #[test]
    fn test_parallel_config() {
        let config = ParallelConfig::new(4, 2, 1, 8);
        assert_eq!(config.world_size(), 8);
        assert!(config.is_tensor_parallel());
        assert!(config.is_pipeline_parallel());
        assert!(!config.is_data_parallel());
    }

    #[tokio::test]
    async fn test_hybrid_groups() {
        let config = ParallelConfig::new(2, 2, 2, 8);
        let groups = HybridProcessGroups::from_config(&config);

        // TP groups: 4 groups of 2 (one per stage, dp_replica)
        assert_eq!(groups.tensor_parallel.len(), 4);
        // PP groups: 4 groups of 2 (one per tp_rank, dp_replica)
        assert_eq!(groups.pipeline_parallel.len(), 4);
        // DP groups: 4 groups of 2 (one per stage, tp_rank)
        assert_eq!(groups.data_parallel.len(), 4);

        // Layout formula: rank = stage * tp * dp + t * dp + replica
        // For TP=2, PP=2, DP=2:
        //   stage=0,t=0,rep=0 -> 0    stage=0,t=0,rep=1 -> 1
        //   stage=0,t=1,rep=0 -> 2    stage=0,t=1,rep=1 -> 3
        //   stage=1,t=0,rep=0 -> 4    stage=1,t=0,rep=1 -> 5
        //   stage=1,t=1,rep=0 -> 6    stage=1,t=1,rep=1 -> 7
        //
        // Rank 0 is in TP group [0, 2] (same stage=0, same replica=0)
        let tp0 = groups.tp_group_for_rank(0).unwrap();
        assert!(tp0.ranks.contains(&0));
        assert!(tp0.ranks.contains(&2));

        // Rank 0 is in PP group [0, 4] (same tp_rank=0, same replica=0)
        let pp0 = groups.pp_group_for_rank(0).unwrap();
        assert!(pp0.ranks.contains(&0));
        assert!(pp0.ranks.contains(&4));

        // Rank 0 is in DP group [0, 1] (same stage=0, same tp_rank=0)
        let dp0 = groups.dp_group_for_rank(0).unwrap();
        assert!(dp0.ranks.contains(&0));
        assert!(dp0.ranks.contains(&1));
    }

    #[tokio::test]
    async fn test_hybrid_manager() {
        let config = BackendConfig::default();
        let backend = Arc::new(NngBackend::new(config).await.unwrap());
        let parallel_config = ParallelConfig::new(1, 1, 1, 1);
        let manager = HybridParallelManager::new(parallel_config, backend);

        assert_eq!(manager.pipeline_stage(), 0);
        assert_eq!(manager.tensor_parallel_rank(), 0);
        assert_eq!(manager.data_parallel_rank(), 0);
    }
}
