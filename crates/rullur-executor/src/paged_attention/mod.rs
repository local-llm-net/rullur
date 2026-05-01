//! PagedAttention: Memory-Efficient KV Cache Management
//!
//! Implements block-based memory allocation for KV cache, similar to virtual memory paging.
//! This enables:
//! - Dynamic batching of variable-length sequences
//! - Efficient memory utilization
//! - High throughput continuous batching
//!
//! Based on vLLM: https://arxiv.org/abs/2309.06180

pub mod block_manager;
pub mod cache;
pub mod scheduler;
pub mod radix_cache;
pub mod chunked_prefill;
pub mod offloader;

pub use block_manager::{BlockAllocator, BlockId, BlockTable, RequestId};
pub use cache::{PagedKVCache, CacheConfig};
pub use scheduler::{ContinuousBatcher, Request, Batch, RequestState};
pub use radix_cache::{RadixCache, RadixStats, TokenSeq};
pub use chunked_prefill::{ChunkedBatch, ChunkedPrefillScheduler, ChunkedRequest, ChunkConfig};
pub use offloader::{KVCacheOffloader, CpuKVBlock};

use rullur_core::Result;

/// Configuration for PagedAttention
#[derive(Debug, Clone)]
pub struct PagedAttentionConfig {
    /// Block size in tokens (typically 16)
    pub block_size: usize,

    /// Maximum number of blocks
    pub max_blocks: usize,

    /// Maximum batch size
    pub max_batch_size: usize,

    /// Maximum total tokens in a batch
    pub max_tokens_per_batch: usize,

    /// KV cache data type
    pub cache_dtype: rullur_core::DataType,
}

impl Default for PagedAttentionConfig {
    fn default() -> Self {
        Self {
            block_size: 16,
            max_blocks: 4096,
            max_batch_size: 256,
            max_tokens_per_batch: 8192,
            cache_dtype: rullur_core::DataType::F16,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_default() {
        let config = PagedAttentionConfig::default();
        assert_eq!(config.block_size, 16);
        assert_eq!(config.max_blocks, 4096);
    }
}
