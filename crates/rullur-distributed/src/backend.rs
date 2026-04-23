//! Distributed backend trait for communication primitives

use async_trait::async_trait;
use rullur_core::Result;
use crate::tensor::DistributedTensor;

/// Collective operation types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CollectiveOp {
    /// Sum across all ranks
    Sum,
    /// Product across all ranks
    Product,
    /// Maximum across all ranks
    Max,
    /// Minimum across all ranks
    Min,
    /// Average across all ranks
    Average,
}

/// Process group for subset of workers
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ProcessGroup {
    /// Group ID
    pub id: usize,
    /// Ranks in this group
    pub ranks: &'static [usize],
}

impl ProcessGroup {
    /// World group (all ranks)
    pub const WORLD: ProcessGroup = ProcessGroup {
        id: 0,
        ranks: &[],
    };

    /// Create a new process group
    pub fn new(id: usize, ranks: &'static [usize]) -> Self {
        Self { id, ranks }
    }

    /// Get the world group (convenience method)
    pub fn world() -> Self {
        Self::WORLD
    }
}

/// Distributed backend for collective communication
///
/// This trait abstracts over different communication libraries:
/// - Gloo (cross-platform, CPU/GPU)
/// - NCCL (NVIDIA GPU-to-GPU)
/// - MPI (HPC environments)
/// - gRPC (multi-node over network)
#[async_trait]
pub trait DistributedBackend: Send + Sync {
    /// Get the rank (worker ID) of this process
    ///
    /// Rank is 0-indexed, from 0 to world_size-1
    fn rank(&self) -> usize;

    /// Get the world size (total number of processes)
    fn world_size(&self) -> usize;

    /// Get the local rank (rank within the local node)
    ///
    /// Used for assigning GPUs: GPU ID = local_rank
    fn local_rank(&self) -> usize;

    /// Get the number of processes on this node
    fn local_world_size(&self) -> usize;

    /// Check if this is the master rank (rank 0)
    fn is_master(&self) -> bool {
        self.rank() == 0
    }

    /// Barrier - synchronize all processes
    ///
    /// Blocks until all processes reach this point
    async fn barrier(&self) -> Result<()> {
        self.barrier_group(&ProcessGroup::WORLD).await
    }

    /// Barrier for a specific process group
    async fn barrier_group(&self, group: &ProcessGroup) -> Result<()>;

    /// All-reduce operation
    ///
    /// Reduces tensor across all ranks using the specified operation,
    /// then broadcasts the result to all ranks.
    ///
    /// After this call, all ranks have the same value.
    ///
    /// # Example
    /// ```
    /// // Rank 0: tensor = [1, 2, 3]
    /// // Rank 1: tensor = [4, 5, 6]
    /// backend.all_reduce(&mut tensor, CollectiveOp::Sum).await?;
    /// // Rank 0: tensor = [5, 7, 9]
    /// // Rank 1: tensor = [5, 7, 9]
    /// ```
    async fn all_reduce(
        &self,
        tensor: &mut DistributedTensor,
        op: CollectiveOp,
    ) -> Result<()> {
        self.all_reduce_group(tensor, op, &ProcessGroup::WORLD).await
    }

    /// All-reduce for a specific process group
    async fn all_reduce_group(
        &self,
        tensor: &mut DistributedTensor,
        op: CollectiveOp,
        group: &ProcessGroup,
    ) -> Result<()>;

    /// Broadcast tensor from root to all other ranks
    ///
    /// # Arguments
    /// * `tensor` - Tensor to broadcast (only root's value is used)
    /// * `root` - Rank that provides the value
    ///
    /// # Example
    /// ```
    /// // Rank 0: tensor = [1, 2, 3]
    /// // Rank 1: tensor = [0, 0, 0]
    /// backend.broadcast(&mut tensor, 0).await?;
    /// // Rank 0: tensor = [1, 2, 3]
    /// // Rank 1: tensor = [1, 2, 3]
    /// ```
    async fn broadcast(
        &self,
        tensor: &mut DistributedTensor,
        root: usize,
    ) -> Result<()> {
        self.broadcast_group(tensor, root, &ProcessGroup::WORLD).await
    }

    /// Broadcast for a specific process group
    async fn broadcast_group(
        &self,
        tensor: &mut DistributedTensor,
        root: usize,
        group: &ProcessGroup,
    ) -> Result<()>;

    /// All-gather operation
    ///
    /// Gather tensors from all ranks and concatenate them.
    ///
    /// # Example
    /// ```
    /// // Rank 0: tensor = [1, 2]
    /// // Rank 1: tensor = [3, 4]
    /// let result = backend.all_gather(&tensor).await?;
    /// // Both ranks: result = [1, 2, 3, 4]
    /// ```
    async fn all_gather(
        &self,
        tensor: &DistributedTensor,
    ) -> Result<Vec<DistributedTensor>> {
        self.all_gather_group(tensor, &ProcessGroup::WORLD).await
    }

    /// All-gather for a specific process group
    async fn all_gather_group(
        &self,
        tensor: &DistributedTensor,
        group: &ProcessGroup,
    ) -> Result<Vec<DistributedTensor>>;

    /// Reduce-scatter operation
    ///
    /// Reduce a list of tensors and scatter the result across ranks.
    /// Useful for distributing partial results.
    async fn reduce_scatter(
        &self,
        tensors: &[DistributedTensor],
        op: CollectiveOp,
    ) -> Result<DistributedTensor> {
        self.reduce_scatter_group(tensors, op, &ProcessGroup::WORLD).await
    }

    /// Reduce-scatter for a specific process group
    async fn reduce_scatter_group(
        &self,
        tensors: &[DistributedTensor],
        op: CollectiveOp,
        group: &ProcessGroup,
    ) -> Result<DistributedTensor>;

    /// Point-to-point send
    ///
    /// Send tensor to a specific rank (non-blocking)
    async fn send(&self, tensor: &DistributedTensor, dest: usize) -> Result<()>;

    /// Point-to-point receive
    ///
    /// Receive tensor from a specific rank (blocking)
    async fn recv(&self, tensor: &mut DistributedTensor, src: usize) -> Result<()>;

    /// Initialize the backend
    ///
    /// Called once at startup to establish connections
    async fn initialize(&self) -> Result<()>;

    /// Shutdown the backend
    ///
    /// Clean up resources and close connections
    async fn shutdown(&self) -> Result<()>;

    /// Get backend name for debugging
    fn name(&self) -> &str;
}

/// Backend configuration
#[derive(Debug, Clone)]
pub struct BackendConfig {
    /// Master address (host:port)
    pub master_addr: String,

    /// Master port
    pub master_port: u16,

    /// Rank of this process
    pub rank: usize,

    /// World size (total processes)
    pub world_size: usize,

    /// Backend type identifier
    pub backend_type: String,

    /// Timeout for operations (milliseconds)
    pub timeout_ms: u64,
}

/// Concrete backend variant for runtime selection.
///
/// Wraps the available distributed backend implementations and delegates
/// trait methods to the active variant.
#[derive(Clone)]
pub enum BackendVariant {
    /// CPU/network backend via NNG
    Nng(Arc<crate::nng_backend::NngBackend>),
    /// GPU backend via NCCL (requires CUDA)
    #[cfg(feature = "cuda")]
    Nccl(Arc<crate::nccl_backend::NcclBackend>),
}

impl BackendVariant {
    /// Create a backend variant from configuration.
    ///
    /// For the NCCL variant, the caller must supply a pre-created `NcclId`.
    pub async fn from_config(config: BackendConfig) -> crate::Result<Self> {
        match config.backend_type.as_str() {
            "nccl" => {
                #[cfg(feature = "cuda")]
                {
                    use cudarc::nccl::Id as NcclId;
                    let nccl_id = NcclId::new()
                        .map_err(|e| rullur_core::RullurError::Backend(
                            format!("Failed to create NCCL ID: {}", e)
                        ))?;
                    let backend = crate::nccl_backend::NcclBackend::new(config, nccl_id).await?;
                    Ok(Self::Nccl(Arc::new(backend)))
                }
                #[cfg(not(feature = "cuda"))]
                {
                    Err(rullur_core::RullurError::Backend(
                        "NCCL backend requested but cuda feature is not enabled".to_string()
                    ))
                }
            }
            _ => {
                let backend = crate::nng_backend::NngBackend::new(config).await?;
                Ok(Self::Nng(Arc::new(backend)))
            }
        }
    }
}

#[async_trait]
impl DistributedBackend for BackendVariant {
    fn rank(&self) -> usize {
        match self {
            Self::Nng(b) => b.rank(),
            #[cfg(feature = "cuda")]
            Self::Nccl(b) => b.rank(),
        }
    }

    fn world_size(&self) -> usize {
        match self {
            Self::Nng(b) => b.world_size(),
            #[cfg(feature = "cuda")]
            Self::Nccl(b) => b.world_size(),
        }
    }

    fn local_rank(&self) -> usize {
        match self {
            Self::Nng(b) => b.local_rank(),
            #[cfg(feature = "cuda")]
            Self::Nccl(b) => b.local_rank(),
        }
    }

    fn local_world_size(&self) -> usize {
        match self {
            Self::Nng(b) => b.local_world_size(),
            #[cfg(feature = "cuda")]
            Self::Nccl(b) => b.local_world_size(),
        }
    }

    async fn barrier_group(&self, group: &ProcessGroup) -> crate::Result<()> {
        match self {
            Self::Nng(b) => b.barrier_group(group).await,
            #[cfg(feature = "cuda")]
            Self::Nccl(b) => b.barrier_group(group).await,
        }
    }

    async fn all_reduce_group(
        &self,
        tensor: &mut DistributedTensor,
        op: CollectiveOp,
        group: &ProcessGroup,
    ) -> crate::Result<()> {
        match self {
            Self::Nng(b) => b.all_reduce_group(tensor, op, group).await,
            #[cfg(feature = "cuda")]
            Self::Nccl(b) => b.all_reduce_group(tensor, op, group).await,
        }
    }

    async fn broadcast_group(
        &self,
        tensor: &mut DistributedTensor,
        root: usize,
        group: &ProcessGroup,
    ) -> crate::Result<()> {
        match self {
            Self::Nng(b) => b.broadcast_group(tensor, root, group).await,
            #[cfg(feature = "cuda")]
            Self::Nccl(b) => b.broadcast_group(tensor, root, group).await,
        }
    }

    async fn all_gather_group(
        &self,
        tensor: &DistributedTensor,
        group: &ProcessGroup,
    ) -> crate::Result<Vec<DistributedTensor>> {
        match self {
            Self::Nng(b) => b.all_gather_group(tensor, group).await,
            #[cfg(feature = "cuda")]
            Self::Nccl(b) => b.all_gather_group(tensor, group).await,
        }
    }

    async fn reduce_scatter_group(
        &self,
        tensors: &[DistributedTensor],
        op: CollectiveOp,
        group: &ProcessGroup,
    ) -> crate::Result<DistributedTensor> {
        match self {
            Self::Nng(b) => b.reduce_scatter_group(tensors, op, group).await,
            #[cfg(feature = "cuda")]
            Self::Nccl(b) => b.reduce_scatter_group(tensors, op, group).await,
        }
    }

    async fn send(&self, tensor: &DistributedTensor, dest: usize) -> crate::Result<()> {
        match self {
            Self::Nng(b) => b.send(tensor, dest).await,
            #[cfg(feature = "cuda")]
            Self::Nccl(b) => b.send(tensor, dest).await,
        }
    }

    async fn recv(&self, tensor: &mut DistributedTensor, src: usize) -> crate::Result<()> {
        match self {
            Self::Nng(b) => b.recv(tensor, src).await,
            #[cfg(feature = "cuda")]
            Self::Nccl(b) => b.recv(tensor, src).await,
        }
    }

    async fn initialize(&self) -> crate::Result<()> {
        match self {
            Self::Nng(b) => b.initialize().await,
            #[cfg(feature = "cuda")]
            Self::Nccl(b) => b.initialize().await,
        }
    }

    async fn shutdown(&self) -> crate::Result<()> {
        match self {
            Self::Nng(b) => b.shutdown().await,
            #[cfg(feature = "cuda")]
            Self::Nccl(b) => b.shutdown().await,
        }
    }

    fn name(&self) -> &str {
        match self {
            Self::Nng(_) => "NNG",
            #[cfg(feature = "cuda")]
            Self::Nccl(_) => "NCCL",
        }
    }
}

impl Default for BackendConfig {
    fn default() -> Self {
        Self {
            master_addr: "localhost".to_string(),
            master_port: 29500,
            rank: 0,
            world_size: 1,
            backend_type: "gloo".to_string(),
            timeout_ms: 30000, // 30 seconds
        }
    }
}

impl BackendConfig {
    /// Create config from environment variables
    ///
    /// Expected environment variables:
    /// - MASTER_ADDR: Master node address
    /// - MASTER_PORT: Master node port
    /// - RANK: Process rank
    /// - WORLD_SIZE: Total number of processes
    /// - BACKEND: Backend type (optional, default: gloo)
    pub fn from_env() -> Result<Self> {
        let master_addr = std::env::var("MASTER_ADDR")
            .unwrap_or_else(|_| "localhost".to_string());

        let master_port = std::env::var("MASTER_PORT")
            .unwrap_or_else(|_| "29500".to_string())
            .parse()
            .map_err(|e| rullur_core::RullurError::InvalidRequest(
                format!("Invalid MASTER_PORT: {}", e)
            ))?;

        let rank = std::env::var("RANK")
            .unwrap_or_else(|_| "0".to_string())
            .parse()
            .map_err(|e| rullur_core::RullurError::InvalidRequest(
                format!("Invalid RANK: {}", e)
            ))?;

        let world_size = std::env::var("WORLD_SIZE")
            .unwrap_or_else(|_| "1".to_string())
            .parse()
            .map_err(|e| rullur_core::RullurError::InvalidRequest(
                format!("Invalid WORLD_SIZE: {}", e)
            ))?;

        let backend_type = std::env::var("BACKEND")
            .unwrap_or_else(|_| "gloo".to_string());

        Ok(Self {
            master_addr,
            master_port,
            rank,
            world_size,
            backend_type,
            timeout_ms: 30000,
        })
    }

    /// Get full master address (host:port)
    pub fn master_address(&self) -> String {
        format!("{}:{}", self.master_addr, self.master_port)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_backend_config_default() {
        let config = BackendConfig::default();
        assert_eq!(config.rank, 0);
        assert_eq!(config.world_size, 1);
        assert_eq!(config.backend_type, "gloo");
    }

    #[test]
    fn test_process_group() {
        let world = ProcessGroup::WORLD;
        assert_eq!(world.id, 0);

        let custom = ProcessGroup::new(1, &[0, 1, 2]);
        assert_eq!(custom.id, 1);
        assert_eq!(custom.ranks.len(), 3);
    }

    #[test]
    fn test_master_address() {
        let config = BackendConfig {
            master_addr: "192.168.1.100".to_string(),
            master_port: 12345,
            ..Default::default()
        };
        assert_eq!(config.master_address(), "192.168.1.100:12345");
    }
}
