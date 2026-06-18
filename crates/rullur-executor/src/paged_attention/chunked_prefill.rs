//! Chunked Prefill: Efficient Long Context Processing
//!
//! Implements vLLM-style chunked prefill to handle very long input sequences (>8K tokens).
//! Instead of processing all tokens at once, splits into smaller chunks to:
//! - Avoid GPU OOM
//! - Enable preemption
//! - Mix prefill and decode in same batch
//!
//! Paper: Efficient Memory Management for Large Language Model Serving with PagedAttention
//! https://arxiv.org/abs/2309.06180

use super::block_manager::{BlockAllocator, RequestId};
use super::cache::PagedKVCache;
use super::scheduler::Request;
use parking_lot::Mutex;
use rullur_core::{Result, RullurError};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;

/// Configuration for chunked prefill
#[derive(Debug, Clone)]
pub struct ChunkConfig {
    /// Maximum chunk size in tokens
    pub max_chunk_size: usize,

    /// Minimum chunk size (for last chunk)
    pub min_chunk_size: usize,

    /// Enable mixing prefill and decode
    pub enable_mixed_batch: bool,

    /// Maximum prefill tokens in a mixed batch
    pub max_prefill_tokens_mixed: usize,

    /// Maximum number of requests (decode + prefill) scheduled per batch.
    ///
    /// This is the request-count cap that mirrors `ContinuousBatcher::max_batch_size`
    /// and MUST be set to the GPU KV-cache slot budget (`min(max_batch_size,
    /// gpu_max_batch)`). Without it, `schedule()` packs every active decode
    /// request into one batch (only the `max_batch_tokens` token budget gates
    /// it) — with the default `gpu_max_batch = 1` that is one KV slot, so all but
    /// the first request hit `CudaBackend::reset_request_state`'s "out of
    /// slots" error every step, flooding the log at ERROR (see
    /// `KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md`). Default `usize::MAX` preserves
    /// the old unbounded behavior for tests/legacy callers; production sets
    /// this from `ServingConfig.max_batch_size` (already clamped).
    pub max_batch_size: usize,
}

impl Default for ChunkConfig {
    fn default() -> Self {
        Self {
            max_chunk_size: 512,
            min_chunk_size: 128,
            enable_mixed_batch: true,
            max_prefill_tokens_mixed: 4096,
            max_batch_size: usize::MAX,
        }
    }
}

/// Request in chunked prefill
#[derive(Debug, Clone)]
pub struct ChunkedRequest {
    /// Original request
    pub request: Request,

    /// Current chunk index
    pub current_chunk: usize,

    /// Total number of chunks
    pub total_chunks: usize,

    /// Tokens per chunk
    pub chunk_sizes: Vec<usize>,

    /// Whether this request is in prefill phase
    pub is_prefill: bool,
}

impl ChunkedRequest {
    pub fn new(request: Request, chunk_config: &ChunkConfig) -> Self {
        let prompt_len = request.prompt_tokens.len();

        // Calculate chunks
        let mut chunk_sizes = Vec::new();
        let mut remaining = prompt_len;

        while remaining > 0 {
            let chunk_size = remaining.min(chunk_config.max_chunk_size);
            chunk_sizes.push(chunk_size);
            remaining -= chunk_size;
        }

        // Merge last chunk if too small
        if chunk_sizes.len() > 1 {
            let last = chunk_sizes.last().unwrap();
            if *last < chunk_config.min_chunk_size {
                let last_val = chunk_sizes.pop().unwrap();
                if let Some(second_last) = chunk_sizes.last_mut() {
                    *second_last += last_val;
                }
            }
        }

        let total_chunks = chunk_sizes.len();

        Self {
            request,
            current_chunk: 0,
            total_chunks,
            chunk_sizes,
            is_prefill: true,
        }
    }

    /// Get tokens for current chunk
    pub fn current_chunk_tokens(&self) -> &[u32] {
        let start: usize = self.chunk_sizes[..self.current_chunk].iter().sum();
        let end = start + self.chunk_sizes[self.current_chunk];
        &self.request.prompt_tokens[start..end]
    }

    /// Move to next chunk
    pub fn advance_chunk(&mut self) -> bool {
        self.current_chunk += 1;
        if self.current_chunk >= self.total_chunks {
            self.is_prefill = false;
            true // Prefill complete
        } else {
            false // More chunks remaining
        }
    }

    /// Check if prefill is complete
    pub fn is_prefill_complete(&self) -> bool {
        !self.is_prefill
    }
}

/// Batch for chunked prefill
#[derive(Debug, Default)]
pub struct ChunkedBatch {
    /// Prefill requests (in chunked processing)
    pub prefill_requests: Vec<ChunkedRequest>,

    /// Decode requests (generating tokens)
    pub decode_requests: Vec<Request>,

    /// Total prefill tokens
    pub total_prefill_tokens: usize,

    /// Total decode tokens
    pub total_decode_tokens: usize,
}

impl ChunkedBatch {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn add_prefill(&mut self, request: ChunkedRequest) {
        self.total_prefill_tokens += request.chunk_sizes[request.current_chunk];
        self.prefill_requests.push(request);
    }

    pub fn add_decode(&mut self, request: Request) {
        self.total_decode_tokens += 1; // Each decode request generates 1 token
        self.decode_requests.push(request);
    }

    pub fn is_empty(&self) -> bool {
        self.prefill_requests.is_empty() && self.decode_requests.is_empty()
    }

    /// Total number of requests (decode + prefill) in this batch — the
    /// request-count used to gate scheduling against `ChunkConfig::max_batch_size`.
    pub fn len(&self) -> usize {
        self.decode_requests.len() + self.prefill_requests.len()
    }

    pub fn total_tokens(&self) -> usize {
        self.total_prefill_tokens + self.total_decode_tokens
    }
}

/// Chunked prefill scheduler
pub struct ChunkedPrefillScheduler {
    /// Chunk configuration
    config: ChunkConfig,

    /// Waiting prefill requests
    waiting_prefill: Mutex<VecDeque<ChunkedRequest>>,

    /// Active prefill requests (being chunked)
    active_prefill: Mutex<HashMap<RequestId, ChunkedRequest>>,

    /// Active decode requests
    active_decode: Mutex<HashMap<RequestId, Request>>,

    /// Block allocator
    _block_allocator: Arc<BlockAllocator>,

    /// KV cache
    kv_cache: Arc<PagedKVCache>,

    /// Maximum batch tokens
    max_batch_tokens: usize,

    /// Statistics
    stats: Mutex<ChunkedStats>,
}

#[derive(Debug, Default, Clone)]
pub struct ChunkedStats {
    /// Total prefill chunks processed
    pub prefill_chunks: u64,

    /// Total decode steps
    pub decode_steps: u64,

    /// Average chunk size
    pub avg_chunk_size: f64,

    /// Number of mixed batches
    pub mixed_batches: u64,

    /// Number of prefill-only batches
    pub prefill_only_batches: u64,

    /// Number of decode-only batches
    pub decode_only_batches: u64,
}

impl ChunkedPrefillScheduler {
    pub fn new(
        config: ChunkConfig,
        max_batch_tokens: usize,
        block_allocator: Arc<BlockAllocator>,
        kv_cache: Arc<PagedKVCache>,
    ) -> Self {
        Self {
            config,
            waiting_prefill: Mutex::new(VecDeque::new()),
            active_prefill: Mutex::new(HashMap::new()),
            active_decode: Mutex::new(HashMap::new()),
            _block_allocator: block_allocator,
            kv_cache,
            max_batch_tokens,
            stats: Mutex::new(ChunkedStats::default()),
        }
    }

    /// Add a new request
    pub fn add_request(&self, request: Request) -> Result<()> {
        let chunked = ChunkedRequest::new(request, &self.config);
        self.waiting_prefill.lock().push_back(chunked);
        Ok(())
    }

    /// Schedule next batch
    pub fn schedule(&self) -> Result<ChunkedBatch> {
        let mut batch = ChunkedBatch::new();

        // First, add decode requests (higher priority for latency)
        let active_decode = self.active_decode.lock();
        for request in active_decode.values() {
            // Request-count cap: never schedule more requests than the GPU KV
            // cache has slots. With the default `gpu_max_batch = 1` this holds
            // the batch to a single decode request, matching the 1-slot cache
            // and preventing the "out of slots" flood (see
            // `KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md`). Checked before the token
            // budget so a full batch stops packing regardless of token headroom.
            if batch.len() >= self.config.max_batch_size {
                break;
            }
            if batch.total_tokens() + 1 > self.max_batch_tokens {
                break;
            }
            batch.add_decode(request.clone());
        }
        drop(active_decode);

        // Add continuing prefill requests
        let mut active_prefill = self.active_prefill.lock();
        let mut to_remove = Vec::new();

        for (id, chunked_req) in active_prefill.iter_mut() {
            if !self.config.enable_mixed_batch {
                // Prefill-only batch
                if !batch.decode_requests.is_empty() {
                    break;
                }
            }

            // Request-count cap (see decode loop above). `break`, not
            // `continue`: a full batch means no more prefill chunks this step,
            // not that we should skip this one and try the next.
            if batch.len() >= self.config.max_batch_size {
                break;
            }

            let chunk_size = chunked_req.chunk_sizes[chunked_req.current_chunk];

            if batch.total_tokens() + chunk_size > self.max_batch_tokens {
                continue;
            }

            if self.config.enable_mixed_batch
                && batch.total_prefill_tokens + chunk_size > self.config.max_prefill_tokens_mixed
            {
                continue;
            }

            batch.add_prefill(chunked_req.clone());

            // Mark for advancement
            to_remove.push(*id);
        }

        // Advance chunks
        for id in &to_remove {
            if let Some(mut chunked) = active_prefill.remove(id) {
                if chunked.advance_chunk() {
                    // Prefill complete, move to decode
                    let mut decode = self.active_decode.lock();
                    decode.insert(*id, chunked.request.clone());
                } else {
                    // More chunks remain
                    active_prefill.insert(*id, chunked);
                }
            }
        }
        drop(active_prefill);

        // Add new prefill requests from waiting queue
        let mut waiting = self.waiting_prefill.lock();
        while let Some(mut chunked_req) = waiting.pop_front() {
            // Request-count cap (see decode loop above). Checked before the
            // token budget and before `kv_cache.allocate` so a full batch does
            // not allocate a cache slot it then can't use this step.
            if batch.len() >= self.config.max_batch_size {
                waiting.push_front(chunked_req);
                break;
            }

            let chunk_size = chunked_req.chunk_sizes[chunked_req.current_chunk];

            // Check constraints
            if batch.total_tokens() + chunk_size > self.max_batch_tokens {
                waiting.push_front(chunked_req);
                break;
            }

            if self.config.enable_mixed_batch
                && batch.total_prefill_tokens + chunk_size > self.config.max_prefill_tokens_mixed
            {
                waiting.push_front(chunked_req);
                break;
            }

            // Allocate cache
            let total_len =
                chunked_req.request.prompt_tokens.len() + chunked_req.request.max_tokens;
            self.kv_cache.allocate(chunked_req.request.id, total_len)?;

            batch.add_prefill(chunked_req.clone());

            // Move to active
            if chunked_req.advance_chunk() {
                // Single chunk, move directly to decode
                let mut decode = self.active_decode.lock();
                decode.insert(chunked_req.request.id, chunked_req.request);
            } else {
                // Multiple chunks, keep in prefill
                let mut active = self.active_prefill.lock();
                active.insert(chunked_req.request.id, chunked_req);
            }
        }

        // Update statistics
        {
            let mut stats = self.stats.lock();
            stats.prefill_chunks += batch.prefill_requests.len() as u64;
            stats.decode_steps += batch.decode_requests.len() as u64;

            if !batch.prefill_requests.is_empty() && !batch.decode_requests.is_empty() {
                stats.mixed_batches += 1;
            } else if !batch.prefill_requests.is_empty() {
                stats.prefill_only_batches += 1;
            } else if !batch.decode_requests.is_empty() {
                stats.decode_only_batches += 1;
            }
        }

        Ok(batch)
    }

    /// Complete a request
    pub fn complete_request(&self, request_id: RequestId) -> Result<()> {
        let mut active_decode = self.active_decode.lock();
        active_decode
            .remove(&request_id)
            .ok_or_else(|| RullurError::Backend(format!("Request {:?} not found", request_id)))?;

        self.kv_cache.free(request_id)?;

        Ok(())
    }

    /// Abort / cancel a request
    pub fn abort_request(&self, request_id: RequestId) -> Result<()> {
        let mut waiting = self.waiting_prefill.lock();
        let mut active_prefill = self.active_prefill.lock();
        let mut active_decode = self.active_decode.lock();

        // Remove from all queues
        waiting.retain(|r| r.request.id != request_id);
        active_prefill.remove(&request_id);
        active_decode.remove(&request_id);

        // Free KV cache and blocks if they were allocated
        let _ = self.kv_cache.free(request_id);

        Ok(())
    }

    /// Get generated tokens for an active decode request
    pub fn get_generated_tokens(&self, request_id: RequestId) -> Option<Vec<u32>> {
        let active_decode = self.active_decode.lock();
        active_decode
            .get(&request_id)
            .map(|r| r.generated_tokens.clone())
    }

    /// Number of waiting requests
    pub fn num_waiting(&self) -> usize {
        self.waiting_prefill.lock().len()
    }

    /// Number of running requests (prefill + decode)
    pub fn num_running(&self) -> usize {
        let active_prefill = self.active_prefill.lock().len();
        let active_decode = self.active_decode.lock().len();
        active_prefill + active_decode
    }

    /// Get statistics
    pub fn stats(&self) -> ChunkedStats {
        self.stats.lock().clone()
    }
}

#[cfg(test)]
mod tests {
    use super::super::cache::CacheConfig;
    use super::*;

    #[test]
    fn test_chunked_request() {
        let config = ChunkConfig {
            max_chunk_size: 100,
            min_chunk_size: 30,
            ..Default::default()
        };

        let request = Request::new(
            RequestId(1),
            vec![1; 250], // 250 tokens
            100,
            1.0,
            0.9,
        );

        let chunked = ChunkedRequest::new(request, &config);

        // Should split into 3 chunks: 100, 100, 50
        assert_eq!(chunked.total_chunks, 3);
        assert_eq!(chunked.chunk_sizes[0], 100);
        assert_eq!(chunked.chunk_sizes[1], 100);
        assert_eq!(chunked.chunk_sizes[2], 50);
    }

    #[test]
    fn test_small_last_chunk_merge() {
        let config = ChunkConfig {
            max_chunk_size: 100,
            min_chunk_size: 30,
            ..Default::default()
        };

        let request = Request::new(
            RequestId(1),
            vec![1; 220], // 220 tokens
            100,
            1.0,
            0.9,
        );

        let chunked = ChunkedRequest::new(request, &config);

        // Should merge last chunk: 100, 120 (instead of 100, 100, 20)
        assert_eq!(chunked.total_chunks, 2);
        assert_eq!(chunked.chunk_sizes[0], 100);
        assert_eq!(chunked.chunk_sizes[1], 120);
    }

    #[test]
    fn test_chunked_scheduler() {
        let chunk_config = ChunkConfig::default();
        let cache_config = CacheConfig {
            block_size: 16,
            num_blocks: 1000,
            num_layers: 4,
            num_heads: 8,
            head_dim: 64,
            dtype: rullur_core::DataType::F32,
            turboquant_config: None,
            fp8_kv_cache: false,
        };

        let allocator = Arc::new(BlockAllocator::new(16, 1000));
        let cache = Arc::new(PagedKVCache::new(cache_config, allocator.clone()).unwrap());
        let scheduler = ChunkedPrefillScheduler::new(chunk_config, 2048, allocator, cache);

        // Add a long request
        let request = Request::new(
            RequestId(1),
            vec![1; 1000], // 1000 tokens
            100,
            1.0,
            0.9,
        );

        scheduler.add_request(request).unwrap();

        // Schedule should create chunked batch
        let batch = scheduler.schedule().unwrap();
        assert!(!batch.prefill_requests.is_empty());
        assert!(batch.total_prefill_tokens <= 512); // One chunk at a time
    }

    #[test]
    fn test_schedule_caps_batch_to_max_batch_size() {
        // Regression for KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md: the chunked
        // scheduler must cap the batch to `ChunkConfig::max_batch_size`
        // requests, matching the GPU KV-cache slot budget. With
        // `gpu_max_batch = 1` the batch must hold <=1 request even when many
        // are decode-active, so `forward`'s `reset_request_state` loop never
        // over-schedules the 1-slot cache — the source of the 197 MB "out of
        // slots" ERROR flood.
        let mk_scheduler = |max_batch_size: usize| {
            let chunk_config = ChunkConfig {
                max_chunk_size: 512,
                max_batch_size,
                ..Default::default()
            };
            let cache_config = CacheConfig {
                block_size: 16,
                num_blocks: 1000,
                num_layers: 4,
                num_heads: 8,
                head_dim: 64,
                dtype: rullur_core::DataType::F32,
                turboquant_config: None,
                fp8_kv_cache: false,
            };
            let allocator = Arc::new(BlockAllocator::new(16, 1000));
            let cache = Arc::new(PagedKVCache::new(cache_config, allocator.clone()).unwrap());
            ChunkedPrefillScheduler::new(chunk_config, 4096, allocator, cache)
        };

        // Inject three decode-active requests (the state they reach after
        // prefill completes). Without the cap, schedule() packs all three
        // into one decode batch — each costs only 1 token of the 4096-token
        // budget, so the token cap alone never stops it.
        let inject = |sched: &ChunkedPrefillScheduler| {
            for id in 1u64..=3 {
                let request = Request::new(RequestId(id), vec![1u32; 16], 100, 1.0, 0.9);
                sched.active_decode.lock().insert(RequestId(id), request);
            }
        };

        // Capped to 1 (the gpu_max_batch=1 production default).
        let capped = mk_scheduler(1);
        inject(&capped);
        let batch = capped.schedule().unwrap();
        assert_eq!(batch.len(), 1, "capped scheduler must hold <=1 request");
        assert_eq!(batch.decode_requests.len(), 1);
        assert_eq!(batch.prefill_requests.len(), 0);
        // The two un-scheduled requests stay decode-active (not consumed).
        assert_eq!(capped.active_decode.lock().len(), 3);

        // Uncapped (the legacy usize::MAX default): all three are packed —
        // proving the count cap is what limits the capped case above.
        let uncapped = mk_scheduler(usize::MAX);
        inject(&uncapped);
        let batch = uncapped.schedule().unwrap();
        assert_eq!(
            batch.decode_requests.len(),
            3,
            "uncapped scheduler packs all active decode requests"
        );
    }
}
