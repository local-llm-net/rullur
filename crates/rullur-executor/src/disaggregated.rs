//! Disaggregated Serving: Prefill/Decode Split
//!
//! Separates prefill and decode into different nodes to eliminate
//! prefill-decode interference. At high QPS, this can 2-3x throughput.
//!
//! ## Architecture
//!
//! - **Prefill nodes**: Run the full prefill forward pass for new requests.
//!   After prefill completes, transfer KV cache blocks to a decode node.
//! - **Decode nodes**: Receive KV cache blocks from prefill nodes and run
//!   decode steps (autoregressive token generation).
//! - **KV Transfer Connector**: Abstracts the transport (NCCL, TCP, shared memory).
//!
//! ## Flow
//!
//! 1. Request arrives at prefill node.
//! 2. Prefill node runs forward pass, populates KV cache blocks.
//! 3. Prefill node serializes block table + KV data.
//! 4. Prefill node sends via `KvTransferConnector` to decode node.
//! 5. Decode node deserializes and injects blocks into its KV cache.
//! 6. Decode node runs decode loop until completion.

use crate::paged_attention::{
    block_manager::{BlockId, BlockTable, RequestId},
    cache::{CacheConfig, PagedKVCache},
};
use ndarray::Array3;
use parking_lot::Mutex;
use rullur_core::{DataType, Result, RullurError};
use std::collections::HashMap;
use std::sync::Arc;

/// Configuration for disaggregated serving
#[derive(Debug, Clone)]
pub struct DisaggregatedConfig {
    /// Role of this node
    pub role: NodeRole,
    /// Prefill node addresses (for decode nodes to connect)
    pub prefill_nodes: Vec<String>,
    /// Decode node addresses (for prefill nodes to connect)
    pub decode_nodes: Vec<String>,
    /// Number of prefill layers this node handles (for pipeline parallelism within prefill)
    pub num_prefill_layers: usize,
    /// Number of decode layers this node handles
    pub num_decode_layers: usize,
    /// Enable async KV transfer (non-blocking send)
    pub async_transfer: bool,
    /// Max concurrent KV transfers
    pub max_concurrent_transfers: usize,
}

impl Default for DisaggregatedConfig {
    fn default() -> Self {
        Self {
            role: NodeRole::Combined,
            prefill_nodes: Vec::new(),
            decode_nodes: Vec::new(),
            num_prefill_layers: 0,
            num_decode_layers: 0,
            async_transfer: true,
            max_concurrent_transfers: 4,
        }
    }
}

/// Node role in disaggregated serving
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum NodeRole {
    /// Combined prefill + decode (default, no disaggregation)
    Combined,
    /// Prefill-only node
    Prefill,
    /// Decode-only node
    Decode,
}

/// Serialized block table for KV transfer between nodes.
#[derive(Debug, Clone)]
pub struct BlockTableTransfer {
    /// Request ID
    pub request_id: RequestId,
    /// Number of tokens in the sequence
    pub num_tokens: usize,
    /// Block IDs in the block table
    pub block_ids: Vec<usize>,
    /// KV cache data per layer: (layer_idx, key_array, value_array)
    ///
    /// Key shape: [num_tokens, num_heads, head_dim]
    /// Value shape: [num_tokens, num_heads, head_dim]
    pub kv_data: Vec<KvLayerData>,
}

/// KV cache data for a single layer
#[derive(Debug, Clone)]
pub struct KvLayerData {
    pub layer_idx: usize,
    pub key: Array3<f32>,
    pub value: Array3<f32>,
}

/// Trait for KV cache transfer between prefill and decode nodes.
///
/// Implementations can use NCCL (GPU-GPU), TCP (network), or shared memory.
pub trait KvTransferConnector: Send + Sync {
    /// Send KV cache blocks to a decode node.
    ///
    /// # Arguments
    /// * `transfer` - Serialized block table + KV data
    /// * `target_rank` - Rank/address of the target decode node
    fn send_blocks(
        &self,
        transfer: BlockTableTransfer,
        target_rank: usize,
    ) -> Result<()>;

    /// Receive KV cache blocks from a prefill node.
    ///
    /// Blocks until data is available.
    fn receive_blocks(
        &self,
        source_rank: usize,
    ) -> Result<BlockTableTransfer>;

    /// Check if the connector is healthy.
    fn is_healthy(&self) -> bool;

    /// Shutdown the connector.
    fn shutdown(&self) -> Result<()>;
}

/// In-memory KV transfer connector for single-node testing.
///
/// Uses a shared `Mutex<HashMap>` to simulate cross-node transfer.
pub struct MemoryKvTransfer {
    inbox: Arc<Mutex<HashMap<usize, Vec<BlockTableTransfer>>>>,
    my_rank: usize,
}

impl MemoryKvTransfer {
    pub fn new(my_rank: usize) -> Self {
        Self {
            inbox: Arc::new(Mutex::new(HashMap::new())),
            my_rank,
        }
    }

    /// Create a paired connector for testing (sender -> receiver).
    pub fn pair() -> (Self, Self) {
        let inbox = Arc::new(Mutex::new(HashMap::new()));
        (
            Self {
                inbox: Arc::clone(&inbox),
                my_rank: 0,
            },
            Self {
                inbox: Arc::clone(&inbox),
                my_rank: 1,
            },
        )
    }

    /// Create a connector with a specific rank sharing the given inbox.
    #[cfg(test)]
    pub fn with_rank(inbox: Arc<Mutex<HashMap<usize, Vec<BlockTableTransfer>>>>, my_rank: usize) -> Self {
        Self { inbox, my_rank }
    }
}

impl KvTransferConnector for MemoryKvTransfer {
    fn send_blocks(
        &self,
        transfer: BlockTableTransfer,
        target_rank: usize,
    ) -> Result<()> {
        let mut inbox = self.inbox.lock();
        inbox.entry(target_rank).or_default().push(transfer);
        Ok(())
    }

    fn receive_blocks(
        &self,
        _source_rank: usize,
    ) -> Result<BlockTableTransfer> {
        let mut inbox = self.inbox.lock();
        let queue = inbox
            .get_mut(&self.my_rank)
            .ok_or_else(|| RullurError::Backend("No incoming KV transfers".to_string()))?;
        queue
            .pop()
            .ok_or_else(|| RullurError::Backend("No incoming KV transfers".to_string()))
    }

    fn is_healthy(&self) -> bool {
        true
    }

    fn shutdown(&self) -> Result<()> {
        Ok(())
    }
}

/// Helper: serialize a request's KV cache blocks into a `BlockTableTransfer`.
///
/// Gathers KV data from all layers and blocks for the given request.
pub fn serialize_kv_blocks(
    request_id: RequestId,
    kv_cache: &PagedKVCache,
    block_allocator: &crate::paged_attention::BlockAllocator,
    num_layers: usize,
) -> Result<BlockTableTransfer> {
    let block_table = block_allocator
        .get_block_table(request_id)
        .ok_or_else(|| RullurError::Backend(format!("Request {:?} has no block table", request_id)))?;

    let num_tokens = kv_cache
        .num_tokens(request_id)
        .unwrap_or(0);

    let block_ids: Vec<usize> = block_table.iter().map(|b| b.0).collect();

    let mut kv_data = Vec::with_capacity(num_layers);
    for layer_idx in 0..num_layers {
        let (key, value) = kv_cache.get(request_id, layer_idx)?;
        kv_data.push(KvLayerData {
            layer_idx,
            key,
            value,
        });
    }

    Ok(BlockTableTransfer {
        request_id,
        num_tokens,
        block_ids,
        kv_data,
    })
}

/// Helper: deserialize and inject KV blocks into the local KV cache.
///
/// Allocates blocks, copies KV data, and sets up metadata.
pub fn deserialize_kv_blocks(
    transfer: &BlockTableTransfer,
    kv_cache: &PagedKVCache,
    block_allocator: &crate::paged_attention::BlockAllocator,
) -> Result<()> {
    // Allocate blocks for the incoming request
    let total_tokens = transfer.num_tokens;
    block_allocator
        .allocate(transfer.request_id, total_tokens)
        .map_err(|e| RullurError::Backend(format!("Failed to allocate blocks for transfer: {}", e)))?;

    kv_cache
        .allocate(transfer.request_id, total_tokens)
        .map_err(|e| RullurError::Backend(format!("Failed to allocate KV cache for transfer: {}", e)))?;

    // Append KV data layer by layer
    for layer in &transfer.kv_data {
        kv_cache.append(
            transfer.request_id,
            layer.layer_idx,
            &layer.key,
            &layer.value,
        )?;
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::paged_attention::{BlockAllocator, CacheConfig, PagedKVCache};

    fn create_test_cache() -> (PagedKVCache, Arc<BlockAllocator>) {
        let config = CacheConfig {
            block_size: 16,
            num_blocks: 100,
            num_layers: 2,
            num_heads: 4,
            head_dim: 64,
            dtype: DataType::F32,
            turboquant_config: None,
            fp8_kv_cache: false,
        };
        let allocator = Arc::new(BlockAllocator::new(config.block_size, config.num_blocks));
        let cache = PagedKVCache::new(config, allocator.clone()).unwrap();
        (cache, allocator)
    }

    #[test]
    fn test_memory_kv_transfer() {
        let (sender, receiver) = MemoryKvTransfer::pair();

        let transfer = BlockTableTransfer {
            request_id: RequestId(42),
            num_tokens: 32,
            block_ids: vec![0, 1],
            kv_data: vec![],
        };

        sender.send_blocks(transfer.clone(), 1).unwrap();
        let received = receiver.receive_blocks(0).unwrap();

        assert_eq!(received.request_id.0, 42);
        assert_eq!(received.num_tokens, 32);
        assert_eq!(received.block_ids, vec![0, 1]);
    }

    #[test]
    fn test_serialize_deserialize_kv_blocks() {
        let (cache, allocator) = create_test_cache();
        let request_id = RequestId(1);

        // Allocate and populate
        allocator.allocate(request_id, 32).unwrap();
        cache.allocate(request_id, 32).unwrap();

        let key = Array3::from_elem((2, 4, 64), 1.0f32);
        let value = Array3::from_elem((2, 4, 64), 2.0f32);
        cache.append(request_id, 0, &key, &value).unwrap();

        // Serialize
        let transfer = serialize_kv_blocks(request_id, &cache, &allocator, 1).unwrap();
        assert_eq!(transfer.request_id.0, 1);
        assert_eq!(transfer.num_tokens, 2);
        assert_eq!(transfer.kv_data.len(), 1);

        // Deserialize into a fresh cache
        let (target_cache, target_allocator) = create_test_cache();
        deserialize_kv_blocks(&transfer, &target_cache, &target_allocator,
        )
        .unwrap();

        // Verify data was copied
        let (key_out, value_out) = target_cache.get(request_id, 0).unwrap();
        assert_eq!(key_out.shape(), &[2, 4, 64]);
        assert_eq!(value_out.shape(), &[2, 4, 64]);
        assert!(key_out.iter().all(|&v| v == 1.0));
        assert!(value_out.iter().all(|&v| v == 2.0));
    }

    #[test]
    fn test_node_role() {
        assert_eq!(NodeRole::Combined, NodeRole::Combined);
        assert_ne!(NodeRole::Prefill, NodeRole::Decode);
    }
}
