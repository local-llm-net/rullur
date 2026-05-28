//! RadixAttention: Automatic Prefix Caching
//!
//! Implements SGLang-style automatic KV cache reuse using a radix tree.
//! Enables dramatic speedups for workloads with shared prefixes (agents, chat).
//!
//! Paper: Efficiently Programming Large Language Models using SGLang
//! https://arxiv.org/abs/2312.07104

use super::block_manager::{BlockAllocator, BlockId, RequestId};
use parking_lot::RwLock;
use rullur_core::{Result, RullurError};
use std::collections::HashMap;
use std::sync::Arc;

/// Token sequence type
pub type TokenSeq = Vec<u32>;

/// Radix tree node for prefix caching
#[derive(Debug)]
pub struct RadixNode {
    /// Token at this node (None for root)
    _token: Option<u32>,

    /// Children nodes (token -> node)
    children: HashMap<u32, Arc<RwLock<RadixNode>>>,

    /// KV cache blocks for this prefix
    blocks: Vec<BlockId>,

    /// Reference count (number of requests using this prefix)
    ref_count: usize,

    /// Last access time (for eviction)
    last_access: std::time::Instant,

    /// Total length of prefix up to this node
    prefix_len: usize,
}

impl RadixNode {
    fn new_root() -> Self {
        Self {
            _token: None,
            children: HashMap::new(),
            blocks: Vec::new(),
            ref_count: 0,
            last_access: std::time::Instant::now(),
            prefix_len: 0,
        }
    }

    fn new_child(token: u32, prefix_len: usize) -> Self {
        Self {
            _token: Some(token),
            children: HashMap::new(),
            blocks: Vec::new(),
            ref_count: 0,
            last_access: std::time::Instant::now(),
            prefix_len,
        }
    }

    /// Increment reference count
    fn inc_ref(&mut self) {
        self.ref_count += 1;
        self.last_access = std::time::Instant::now();
    }

    /// Decrement reference count
    fn dec_ref(&mut self) -> usize {
        self.ref_count = self.ref_count.saturating_sub(1);
        self.ref_count
    }

    /// Check if node can be evicted
    fn is_evictable(&self) -> bool {
        self.ref_count == 0 && self.children.is_empty()
    }
}

/// Radix tree for automatic prefix caching
pub struct RadixCache {
    /// Root of the radix tree
    root: Arc<RwLock<RadixNode>>,

    /// Block allocator
    block_allocator: Arc<BlockAllocator>,

    /// Active requests (request_id -> current node)
    active_requests: RwLock<HashMap<RequestId, Arc<RwLock<RadixNode>>>>,

    /// Statistics
    stats: RwLock<RadixStats>,

    /// Utilization threshold (0.0–1.0) above which automatic LRU eviction
    /// kicks in. Default 0.85: at 85% block usage, evict idle prefixes.
    eviction_pressure: parking_lot::RwLock<f32>,
}

#[derive(Debug, Default, Clone)]
pub struct RadixStats {
    /// Total cache hits
    pub cache_hits: u64,

    /// Total cache misses
    pub cache_misses: u64,

    /// Total tokens reused
    pub tokens_reused: u64,

    /// Total tokens computed
    pub tokens_computed: u64,

    /// Number of active nodes
    pub num_nodes: usize,
}

impl RadixStats {
    pub fn cache_hit_rate(&self) -> f64 {
        let total = self.cache_hits + self.cache_misses;
        if total == 0 {
            0.0
        } else {
            self.cache_hits as f64 / total as f64
        }
    }

    pub fn token_reuse_rate(&self) -> f64 {
        let total = self.tokens_reused + self.tokens_computed;
        if total == 0 {
            0.0
        } else {
            self.tokens_reused as f64 / total as f64
        }
    }
}

impl RadixCache {
    /// Create a new radix cache
    pub fn new(block_allocator: Arc<BlockAllocator>) -> Self {
        Self {
            root: Arc::new(RwLock::new(RadixNode::new_root())),
            block_allocator,
            active_requests: RwLock::new(HashMap::new()),
            stats: RwLock::new(RadixStats::default()),
            eviction_pressure: parking_lot::RwLock::new(0.85),
        }
    }

    /// Override the utilization threshold at which automatic LRU eviction
    /// runs. Clamped to `[0.5, 0.99]`.
    pub fn set_eviction_pressure(&self, threshold: f32) {
        *self.eviction_pressure.write() = threshold.clamp(0.5, 0.99);
    }

    /// Run eviction if block-allocator utilization has crossed the configured
    /// pressure threshold. Uses an aggressive age window when pressure is
    /// high so older idle prefixes are released first.
    ///
    /// Returns the number of nodes evicted (zero if no pressure).
    pub fn maybe_evict_under_pressure(&self) -> usize {
        let utilization = self.block_allocator.utilization();
        let threshold = *self.eviction_pressure.read();
        if utilization < threshold {
            return 0;
        }
        // Tighten max_age as utilization climbs: 0.85 → 60s, 0.95 → 1s, 0.99 → 0s.
        let over = (utilization - threshold).max(0.0);
        let span = (1.0 - threshold).max(0.01);
        let frac = (over / span).clamp(0.0, 1.0); // 0..=1
        let max_age_ms = (60_000.0 * (1.0 - frac)).max(0.0) as u64;
        let evicted = self.evict_lru(std::time::Duration::from_millis(max_age_ms));
        if evicted > 0 {
            tracing::info!(
                evicted,
                utilization,
                threshold,
                max_age_ms,
                "RadixCache evicted nodes under memory pressure"
            );
        }
        evicted
    }

    /// Insert a new request and find matching prefix
    ///
    /// Returns:
    /// - Matched prefix length
    /// - Blocks for the matched prefix
    /// - Node to continue from
    pub fn insert_request(
        &self,
        request_id: RequestId,
        tokens: &TokenSeq,
    ) -> Result<(usize, Vec<BlockId>)> {
        let mut current = self.root.clone();
        let mut matched_len = 0;
        let mut matched_blocks = Vec::new();

        // Traverse tree to find longest matching prefix
        for (i, &token) in tokens.iter().enumerate() {
            let node_read = current.read();

            if let Some(child) = node_read.children.get(&token) {
                // Match found, continue traversing
                let child_clone = child.clone();
                drop(node_read);

                let child_read = child_clone.read();
                matched_len = i + 1;
                matched_blocks.extend_from_slice(&child_read.blocks);
                drop(child_read);

                current = child_clone;
            } else {
                // No match, need to create new nodes
                drop(node_read);
                break;
            }
        }

        // Increment reference count on matched node
        {
            let mut node = current.write();
            node.inc_ref();
        }

        // Store current node for this request
        self.active_requests
            .write()
            .insert(request_id, current.clone());

        // Update statistics
        {
            let mut stats = self.stats.write();
            if matched_len > 0 {
                stats.cache_hits += 1;
                stats.tokens_reused += matched_len as u64;
            } else {
                stats.cache_misses += 1;
            }

            let remaining = tokens.len() - matched_len;
            stats.tokens_computed += remaining as u64;
        }

        Ok((matched_len, matched_blocks))
    }

    /// Extend the cache with newly computed tokens
    ///
    /// Called after computing KV cache for new tokens
    pub fn extend_cache(
        &self,
        request_id: RequestId,
        new_tokens: &[u32],
        new_blocks: &[BlockId],
    ) -> Result<()> {
        let current_node = {
            let active = self.active_requests.read();
            active.get(&request_id).cloned().ok_or_else(|| {
                RullurError::Backend(format!("Request {:?} not found in radix cache", request_id))
            })?
        };

        let mut current = current_node;

        let block_size = self.block_allocator.block_size();

        // Add new tokens to the tree
        for (i, &token) in new_tokens.iter().enumerate() {
            let mut node = current.write();

            // Check if child exists
            if let Some(child) = node.children.get(&token) {
                // Child exists, just increment ref
                let child_clone = child.clone();
                drop(node);

                current = child_clone;
                let mut child_node = current.write();
                child_node.inc_ref();
            } else {
                // Create new child
                let new_node = Arc::new(RwLock::new(RadixNode::new_child(
                    token,
                    node.prefix_len + 1,
                )));

                // Assign blocks at block boundaries: one block covers block_size tokens.
                // Only the first token in each block gets the block assigned.
                let block_idx = i / block_size;
                if i % block_size == 0 && block_idx < new_blocks.len() {
                    let mut new_node_mut = new_node.write();
                    new_node_mut.blocks.push(new_blocks[block_idx]);
                    new_node_mut.inc_ref();
                    drop(new_node_mut);
                }

                node.children.insert(token, new_node.clone());
                drop(node);

                current = new_node;
            }
        }

        // Update active request to new node
        self.active_requests.write().insert(request_id, current);

        Ok(())
    }

    /// Remove a request from the cache
    pub fn remove_request(&self, request_id: RequestId) -> Result<()> {
        let node = {
            let mut active = self.active_requests.write();
            active.remove(&request_id).ok_or_else(|| {
                RullurError::Backend(format!("Request {:?} not found", request_id))
            })?
        };

        // Decrement reference count
        {
            let mut node_mut = node.write();
            node_mut.dec_ref();
        }

        // Auto-evict if the block allocator has crossed its pressure threshold.
        // This keeps the cache bounded under long-running serving workloads
        // where requests cycle through but prefixes never time out.
        self.maybe_evict_under_pressure();

        Ok(())
    }

    /// Get statistics
    pub fn stats(&self) -> RadixStats {
        self.stats.read().clone()
    }

    /// Evict unused nodes (LRU)
    pub fn evict_lru(&self, max_age: std::time::Duration) -> usize {
        let mut evicted = 0;
        self.evict_recursive(&self.root, max_age, &mut evicted);
        evicted
    }

    fn evict_recursive(
        &self,
        node: &Arc<RwLock<RadixNode>>,
        max_age: std::time::Duration,
        evicted: &mut usize,
    ) {
        let children: Vec<_> = {
            let node_read = node.read();
            node_read.children.values().cloned().collect()
        };

        // Recursively evict grandchildren first
        for child in &children {
            self.evict_recursive(child, max_age, evicted);
        }

        // Evict direct children that are now leaf nodes
        let mut node_mut = node.write();
        let mut to_remove = Vec::new();
        for (token, child) in &node_mut.children {
            let child_read = child.read();
            let age = child_read.last_access.elapsed();

            if child_read.is_evictable() && age > max_age {
                to_remove.push(*token);
                self.block_allocator.free_blocks(&child_read.blocks);
                *evicted += 1;
            }
            drop(child_read);
        }

        for token in to_remove {
            node_mut.children.remove(&token);
        }
    }

    /// Get the longest matching prefix for a sequence
    pub fn match_prefix(&self, tokens: &TokenSeq) -> (usize, Vec<BlockId>) {
        let mut current = self.root.clone();
        let mut matched_len = 0;
        let mut matched_blocks = Vec::new();

        for (i, &token) in tokens.iter().enumerate() {
            let node_read = current.read();

            if let Some(child) = node_read.children.get(&token) {
                let child_clone = child.clone();
                drop(node_read);

                let child_read = child_clone.read();
                matched_len = i + 1;
                matched_blocks.extend_from_slice(&child_read.blocks);
                drop(child_read);

                current = child_clone;
            } else {
                break;
            }
        }

        (matched_len, matched_blocks)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_radix_cache_basic() {
        let allocator = Arc::new(BlockAllocator::new(16, 1000));
        let cache = RadixCache::new(allocator);

        // Insert first request
        let req1 = RequestId(1);
        let tokens1 = vec![1, 2, 3, 4, 5];
        let (matched, _) = cache.insert_request(req1, &tokens1).unwrap();
        assert_eq!(matched, 0); // No prefix match initially

        // Extend cache with computed blocks
        let blocks = vec![BlockId(0), BlockId(1), BlockId(2)];
        cache.extend_cache(req1, &tokens1, &blocks).unwrap();

        // Insert second request with shared prefix
        let req2 = RequestId(2);
        let tokens2 = vec![1, 2, 3, 6, 7]; // Shares [1,2,3]
        let (matched, matched_blocks) = cache.insert_request(req2, &tokens2).unwrap();

        assert_eq!(matched, 3); // Should match first 3 tokens
        assert!(!matched_blocks.is_empty());

        // Check statistics
        let stats = cache.stats();
        assert_eq!(stats.cache_hits, 1);
        assert_eq!(stats.cache_misses, 1);
        assert_eq!(stats.tokens_reused, 3);
    }

    #[test]
    fn test_radix_cache_branching() {
        let allocator = Arc::new(BlockAllocator::new(16, 1000));
        let cache = RadixCache::new(allocator);

        // Request 1: [1, 2, 3, 4]
        let req1 = RequestId(1);
        let tokens1 = vec![1, 2, 3, 4];
        cache.insert_request(req1, &tokens1).unwrap();
        cache.extend_cache(req1, &tokens1, &[BlockId(0)]).unwrap();

        // Request 2: [1, 2, 3, 5] - branches at position 3
        let req2 = RequestId(2);
        let tokens2 = vec![1, 2, 3, 5];
        let (matched, _) = cache.insert_request(req2, &tokens2).unwrap();
        assert_eq!(matched, 3);

        // Request 3: [1, 2, 6, 7] - branches at position 2
        let req3 = RequestId(3);
        let tokens3 = vec![1, 2, 6, 7];
        let (matched, _) = cache.insert_request(req3, &tokens3).unwrap();
        assert_eq!(matched, 2);
    }

    #[test]
    fn test_prefix_matching() {
        let allocator = Arc::new(BlockAllocator::new(16, 1000));
        let cache = RadixCache::new(allocator);

        // Build cache
        let req1 = RequestId(1);
        let tokens = vec![1, 2, 3, 4, 5];
        cache.insert_request(req1, &tokens).unwrap();
        cache.extend_cache(req1, &tokens, &[BlockId(0)]).unwrap();

        // Test exact match
        let (len, _) = cache.match_prefix(&vec![1, 2, 3, 4, 5]);
        assert_eq!(len, 5);

        // Test partial match
        let (len, _) = cache.match_prefix(&vec![1, 2, 3]);
        assert_eq!(len, 3);

        // Test no match
        let (len, _) = cache.match_prefix(&vec![9, 8, 7]);
        assert_eq!(len, 0);

        // Test prefix with extension
        let (len, _) = cache.match_prefix(&vec![1, 2, 3, 4, 5, 6, 7]);
        assert_eq!(len, 5);
    }
}
