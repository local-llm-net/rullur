//! NNG-based distributed backend
//!
//! Uses nanomsg-next-generation (NNG) for lightweight, fast multi-node communication.
//! NNG provides simple messaging patterns without the overhead of gRPC.
//!
//! This is the foundation backend - production systems can also use:
//! - NCCL for GPU-to-GPU within a node (fastest)
//! - This NNG backend for multi-node CPU/GPU communication

use async_trait::async_trait;
use dashmap::DashMap;
use nng::{Message, Protocol, Socket};
use parking_lot::RwLock;
use std::sync::Arc;
use tokio::sync::Mutex;
use tracing::{debug, info, warn};

use crate::backend::{BackendConfig, CollectiveOp, DistributedBackend, ProcessGroup};
use crate::tensor::DistributedTensor;
use rullur_core::{Result, RullurError};

/// NNG-based distributed backend
pub struct NngBackend {
    /// Configuration
    config: BackendConfig,

    /// Rank of this process
    rank: usize,

    /// World size
    world_size: usize,

    /// Local rank (for GPU assignment)
    local_rank: usize,

    /// Local world size
    local_world_size: usize,

    /// Connection pool to other ranks
    connections: Arc<DashMap<usize, Connection>>,

    /// Receiver socket for incoming messages
    receiver: Arc<Mutex<Option<Socket>>>,

    /// Barrier state
    barrier_state: Arc<Mutex<BarrierState>>,

    /// Is initialized
    initialized: Arc<RwLock<bool>>,
}

/// Connection to another rank
#[allow(dead_code)]
struct Connection {
    rank: usize,
    /// Socket for sending data to this rank
    socket: Socket,
}

/// Barrier synchronization state
#[allow(dead_code)]
struct BarrierState {
    count: usize,
    target: usize,
}

impl NngBackend {
    /// Create a new NNG backend
    pub async fn new(config: BackendConfig) -> Result<Self> {
        let rank = config.rank;
        let world_size = config.world_size;

        // For now, assume single-node setup (can extend later)
        let local_rank = rank;
        let local_world_size = world_size;

        info!(
            "Creating NNG backend: rank={}/{}, master={}",
            rank,
            world_size,
            config.master_address()
        );

        Ok(Self {
            config,
            rank,
            world_size,
            local_rank,
            local_world_size,
            connections: Arc::new(DashMap::new()),
            receiver: Arc::new(Mutex::new(None)),
            barrier_state: Arc::new(Mutex::new(BarrierState {
                count: 0,
                target: world_size,
            })),
            initialized: Arc::new(RwLock::new(false)),
        })
    }

    /// Connect to all other ranks
    async fn connect_all(&self) -> Result<()> {
        debug!("Connecting to {} other ranks", self.world_size - 1);

        // Skip socket creation for single-process testing
        if self.world_size == 1 {
            info!("Single-process mode: skipping socket creation");
            return Ok(());
        }

        // Create receiver socket for incoming messages
        let recv_socket = Socket::new(Protocol::Pull0).map_err(|e| {
            RullurError::Backend(format!("Failed to create receiver socket: {}", e))
        })?;

        // Bind receiver socket to a port based on rank
        let recv_addr = format!("tcp://0.0.0.0:{}", 9000 + self.rank);
        recv_socket
            .listen(&recv_addr)
            .map_err(|e| RullurError::Backend(format!("Failed to bind receiver socket: {}", e)))?;

        info!("Receiver socket listening on {}", recv_addr);

        // Store receiver socket
        *self.receiver.lock().await = Some(recv_socket);

        // Create sender sockets to all other ranks
        for other_rank in 0..self.world_size {
            if other_rank != self.rank {
                let socket = Socket::new(Protocol::Push0).map_err(|e| {
                    RullurError::Backend(format!("Failed to create sender socket: {}", e))
                })?;

                // Connect to other rank's receiver port
                let target_addr = format!(
                    "tcp://{}:{}",
                    self.config.master_address(),
                    9000 + other_rank
                );
                socket.dial(&target_addr).map_err(|e| {
                    RullurError::Backend(format!("Failed to connect to rank {}: {}", other_rank, e))
                })?;

                debug!("Connected to rank {} at {}", other_rank, target_addr);

                let conn = Connection {
                    rank: other_rank,
                    socket,
                };
                self.connections.insert(other_rank, conn);
            }
        }

        info!("Connected to all ranks");
        Ok(())
    }

    /// Reduce operation (helper for all-reduce)
    #[allow(dead_code)]
    fn reduce(&self, values: &[f32], op: CollectiveOp) -> f32 {
        match op {
            CollectiveOp::Sum => values.iter().sum(),
            CollectiveOp::Product => values.iter().product(),
            CollectiveOp::Max => values.iter().copied().fold(f32::NEG_INFINITY, f32::max),
            CollectiveOp::Min => values.iter().copied().fold(f32::INFINITY, f32::min),
            CollectiveOp::Average => values.iter().sum::<f32>() / values.len() as f32,
        }
    }
}

#[async_trait]
impl DistributedBackend for NngBackend {
    fn rank(&self) -> usize {
        self.rank
    }

    fn world_size(&self) -> usize {
        self.world_size
    }

    fn local_rank(&self) -> usize {
        self.local_rank
    }

    fn local_world_size(&self) -> usize {
        self.local_world_size
    }

    async fn barrier_group(&self, group: &ProcessGroup) -> Result<()> {
        // Simple barrier implementation
        // In production, this would use actual network synchronization

        let target = if group.ranks.is_empty() {
            self.world_size
        } else {
            group.ranks.len()
        };

        let mut state = self.barrier_state.lock().await;

        state.count += 1;

        if state.count >= target {
            state.count = 0;
            debug!("Barrier reached by all {} ranks", target);
            Ok(())
        } else {
            // In real impl, this would wait for other ranks
            // For mock, just succeed
            Ok(())
        }
    }

    async fn all_reduce_group(
        &self,
        tensor: &mut DistributedTensor,
        op: CollectiveOp,
        _group: &ProcessGroup,
    ) -> Result<()> {
        debug!(
            "All-reduce: rank={}, op={:?}, numel={}",
            self.rank,
            op,
            tensor.numel()
        );

        // MOCK IMPLEMENTATION for single-process testing
        // In production with NNG, this would:
        // 1. Send tensor to all other ranks via NNG sockets
        // 2. Receive tensors from all other ranks
        // 3. Apply reduction operation element-wise
        // 4. Write result back to tensor

        if self.world_size == 1 {
            // Single rank - no-op
            return Ok(());
        }

        // For now, just apply identity (would need actual NNG communication)
        warn!("All-reduce is mocked for single-process testing");

        Ok(())
    }

    async fn broadcast_group(
        &self,
        tensor: &mut DistributedTensor,
        root: usize,
        _group: &ProcessGroup,
    ) -> Result<()> {
        debug!(
            "Broadcast: rank={}, root={}, numel={}",
            self.rank,
            root,
            tensor.numel()
        );

        if self.world_size == 1 {
            return Ok(());
        }

        if self.rank == root {
            // Root sends to all others
            // MOCK: would send via NNG pub socket
            warn!("Broadcast is mocked for single-process testing");
        } else {
            // Non-root receives from root
            // MOCK: would receive via NNG sub socket
        }

        Ok(())
    }

    async fn all_gather_group(
        &self,
        tensor: &DistributedTensor,
        _group: &ProcessGroup,
    ) -> Result<Vec<DistributedTensor>> {
        debug!("All-gather: rank={}, numel={}", self.rank, tensor.numel());

        if self.world_size == 1 {
            return Ok(vec![tensor.clone()]);
        }

        // MOCK: Would gather from all ranks
        warn!("All-gather is mocked for single-process testing");

        // Return tensor from each rank (mocked)
        Ok(vec![tensor.clone(); self.world_size])
    }

    async fn reduce_scatter_group(
        &self,
        tensors: &[DistributedTensor],
        op: CollectiveOp,
        _group: &ProcessGroup,
    ) -> Result<DistributedTensor> {
        debug!(
            "Reduce-scatter: rank={}, op={:?}, num_tensors={}",
            self.rank,
            op,
            tensors.len()
        );

        if tensors.is_empty() {
            return Err(RullurError::Backend(
                "Reduce-scatter requires at least one tensor".to_string(),
            ));
        }

        // MOCK: Return first tensor
        warn!("Reduce-scatter is mocked for single-process testing");
        Ok(tensors[0].clone())
    }

    async fn send(&self, tensor: &DistributedTensor, dest: usize) -> Result<()> {
        debug!(
            "Send: rank={} -> dest={}, numel={}",
            self.rank,
            dest,
            tensor.numel()
        );

        if dest >= self.world_size {
            return Err(RullurError::Backend(format!(
                "Invalid dest rank: {} (world_size={})",
                dest, self.world_size
            )));
        }

        // Serialize tensor
        let data = tensor.serialize()?;

        // Get connection to destination rank
        let conn = self
            .connections
            .get(&dest)
            .ok_or_else(|| RullurError::Backend(format!("No connection to rank {}", dest)))?;

        // Send via NNG socket
        let msg = Message::from(&data[..]);
        conn.socket.send(msg).map_err(|(_, e)| {
            RullurError::Backend(format!("Failed to send to rank {}: {}", dest, e))
        })?;

        debug!("Sent {} bytes to rank {}", data.len(), dest);
        Ok(())
    }

    async fn recv(&self, tensor: &mut DistributedTensor, src: usize) -> Result<()> {
        debug!(
            "Recv: rank={} <- src={}, numel={}",
            self.rank,
            src,
            tensor.numel()
        );

        if src >= self.world_size {
            return Err(RullurError::Backend(format!(
                "Invalid src rank: {} (world_size={})",
                src, self.world_size
            )));
        }

        // Receive from NNG socket
        let receiver = self.receiver.lock().await;
        let socket = receiver
            .as_ref()
            .ok_or_else(|| RullurError::Backend("Receiver socket not initialized".to_string()))?;

        let msg = socket.recv().map_err(|e| {
            RullurError::Backend(format!("Failed to receive from rank {}: {}", src, e))
        })?;

        // Deserialize tensor
        let received_tensor = DistributedTensor::deserialize(&msg, tensor.device())?;

        // Validate shape matches
        if !tensor.is_compatible(&received_tensor) {
            return Err(RullurError::Backend(format!(
                "Received tensor shape mismatch: expected {:?}, got {:?}",
                tensor.shape(),
                received_tensor.shape()
            )));
        }

        // Copy data
        let data = received_tensor.clone_data();
        tensor.as_bytes_mut().copy_from_slice(&data);

        debug!("Received {} bytes from rank {}", data.len(), src);
        Ok(())
    }

    async fn initialize(&mut self) -> Result<()> {
        info!(
            "Initializing NNG backend: rank={}/{}",
            self.rank, self.world_size
        );

        // Connect to all other ranks via NNG sockets
        self.connect_all().await?;

        // Wait for all ranks to be ready
        self.barrier().await?;

        *self.initialized.write() = true;

        info!("NNG backend initialized successfully");
        Ok(())
    }

    async fn shutdown(&mut self) -> Result<()> {
        info!("Shutting down NNG backend");

        *self.initialized.write() = false;

        // Close all NNG connections
        self.connections.clear();

        info!("NNG backend shutdown complete");
        Ok(())
    }

    fn name(&self) -> &str {
        "NNG"
    }
}

impl Drop for NngBackend {
    fn drop(&mut self) {
        debug!("Dropping NNG backend");
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Device, TensorShape};

    #[tokio::test]
    async fn test_backend_creation() {
        let config = BackendConfig::default();
        let backend = NngBackend::new(config).await.unwrap();

        assert_eq!(backend.rank(), 0);
        assert_eq!(backend.world_size(), 1);
        assert!(backend.is_master());
    }

    #[tokio::test]
    async fn test_backend_initialization() {
        let config = BackendConfig::default();
        let mut backend = NngBackend::new(config).await.unwrap();

        backend.initialize().await.unwrap();
        assert!(*backend.initialized.read());

        backend.shutdown().await.unwrap();
        assert!(!*backend.initialized.read());
    }

    #[tokio::test]
    async fn test_barrier() {
        let config = BackendConfig::default();
        let mut backend = NngBackend::new(config).await.unwrap();
        backend.initialize().await.unwrap();

        // Single rank barrier should succeed
        backend.barrier().await.unwrap();
    }

    #[tokio::test]
    async fn test_all_reduce_single_rank() {
        let config = BackendConfig::default();
        let mut backend = NngBackend::new(config).await.unwrap();
        backend.initialize().await.unwrap();

        let data = vec![1.0f32, 2.0, 3.0, 4.0];
        let shape = TensorShape::new(vec![2, 2], rullur_core::DataType::F32);
        let mut tensor = DistributedTensor::from_f32(&data, shape, Device::Cpu);

        // Single rank all-reduce is identity
        backend
            .all_reduce(&mut tensor, CollectiveOp::Sum)
            .await
            .unwrap();

        let result = tensor.as_f32().unwrap();
        assert_eq!(result, vec![1.0, 2.0, 3.0, 4.0]);
    }

    #[tokio::test]
    async fn test_broadcast_single_rank() {
        let config = BackendConfig::default();
        let mut backend = NngBackend::new(config).await.unwrap();
        backend.initialize().await.unwrap();

        let data = vec![1.0f32, 2.0, 3.0];
        let shape = TensorShape::new(vec![3], rullur_core::DataType::F32);
        let mut tensor = DistributedTensor::from_f32(&data, shape, Device::Cpu);

        backend.broadcast(&mut tensor, 0).await.unwrap();

        let result = tensor.as_f32().unwrap();
        assert_eq!(result, vec![1.0, 2.0, 3.0]);
    }
}
