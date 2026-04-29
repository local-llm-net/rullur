//! Continuous Batching Scheduler
//!
//! Dynamically schedules requests for maximum GPU utilization.

use super::block_manager::{BlockAllocator, RequestId};
use super::cache::PagedKVCache;
use parking_lot::Mutex;
use rullur_core::{Result, RullurError};
use std::collections::{HashMap, VecDeque};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// Request state
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RequestState {
    Waiting,
    Running,
    Completed,
    Failed,
}

/// Request for inference
#[derive(Debug, Clone)]
pub struct Request {
    pub id: RequestId,
    pub prompt_tokens: Vec<u32>,
    pub max_tokens: usize,
    pub temperature: f32,
    pub top_p: f32,

    // Runtime state
    pub state: RequestState,
    pub generated_tokens: Vec<u32>,
    pub num_prompt_tokens: usize,
    pub arrival_time: Instant,

    /// Number of prefix tokens already cached (from radix cache hit)
    pub prefix_len: usize,

    /// Number of prompt tokens already processed in chunked prefill
    pub prefill_progress: usize,
}

impl Request {
    pub fn new(
        id: RequestId,
        prompt_tokens: Vec<u32>,
        max_tokens: usize,
        temperature: f32,
        top_p: f32,
    ) -> Self {
        let num_prompt_tokens = prompt_tokens.len();

        Self {
            id,
            prompt_tokens,
            max_tokens,
            temperature,
            top_p,
            state: RequestState::Waiting,
            generated_tokens: Vec::new(),
            num_prompt_tokens,
            arrival_time: Instant::now(),
            prefix_len: 0,
            prefill_progress: 0,
        }
    }

    /// Get total tokens (prompt + generated)
    pub fn total_tokens(&self) -> usize {
        self.num_prompt_tokens + self.generated_tokens.len()
    }

    /// Check if request is finished
    pub fn is_finished(&self) -> bool {
        self.generated_tokens.len() >= self.max_tokens
    }

    /// Get current sequence length (including cached prefix)
    pub fn seq_len(&self) -> usize {
        self.prefix_len + self.prefill_progress + self.generated_tokens.len()
    }
}

/// Batch of requests
#[derive(Debug)]
pub struct Batch {
    pub requests: Vec<Request>,
    pub total_tokens: usize,
}

impl Batch {
    pub fn new() -> Self {
        Self {
            requests: Vec::new(),
            total_tokens: 0,
        }
    }

    pub fn add(&mut self, request: Request) {
        self.total_tokens += request.total_tokens();
        self.requests.push(request);
    }

    pub fn is_empty(&self) -> bool {
        self.requests.is_empty()
    }

    pub fn len(&self) -> usize {
        self.requests.len()
    }
}

/// Continuous batching scheduler
pub struct ContinuousBatcher {
    /// Maximum batch size
    max_batch_size: usize,

    /// Maximum total tokens per batch
    max_tokens_per_batch: usize,

    /// Waiting queue
    waiting: Mutex<VecDeque<Request>>,

    /// Running requests
    running: Mutex<HashMap<RequestId, Request>>,

    /// Block allocator
    block_allocator: Arc<BlockAllocator>,

    /// KV cache
    kv_cache: Arc<PagedKVCache>,

    /// Statistics
    stats: Mutex<SchedulerStats>,
}

#[derive(Debug, Default, Clone)]
pub struct SchedulerStats {
    pub total_requests: u64,
    pub completed_requests: u64,
    pub failed_requests: u64,
    pub total_prompt_tokens: u64,
    pub total_generated_tokens: u64,
    pub avg_latency_ms: f64,
}

impl ContinuousBatcher {
    pub fn new(
        max_batch_size: usize,
        max_tokens_per_batch: usize,
        block_allocator: Arc<BlockAllocator>,
        kv_cache: Arc<PagedKVCache>,
    ) -> Self {
        Self {
            max_batch_size,
            max_tokens_per_batch,
            waiting: Mutex::new(VecDeque::new()),
            running: Mutex::new(HashMap::new()),
            block_allocator,
            kv_cache,
            stats: Mutex::new(SchedulerStats::default()),
        }
    }

    /// Add a new request to the queue
    pub fn add_request(&self, mut request: Request) -> Result<()> {
        request.state = RequestState::Waiting;

        let mut stats = self.stats.lock();
        stats.total_requests += 1;
        stats.total_prompt_tokens += request.num_prompt_tokens as u64;
        drop(stats);

        self.waiting.lock().push_back(request);

        Ok(())
    }

    /// Schedule next batch
    ///
    /// Returns a batch of requests to execute:
    /// - Continue running requests
    /// - Add new requests from queue if space available
    pub fn schedule(&self) -> Result<Batch> {
        let mut batch = Batch::new();

        // First, add all running requests
        let mut running = self.running.lock();

        for request in running.values() {
            if batch.len() >= self.max_batch_size
                || batch.total_tokens + request.total_tokens() > self.max_tokens_per_batch
            {
                break;
            }

            batch.add(request.clone());
        }

        // Try to add new requests from waiting queue
        // Sort by prefix_len descending so cache-hit requests are scheduled first
        let mut waiting = self.waiting.lock();
        {
            let mut waiting_vec: Vec<Request> = waiting.drain(..).collect();
            waiting_vec.sort_by(|a, b| b.prefix_len.cmp(&a.prefix_len));
            for req in waiting_vec {
                waiting.push_back(req);
            }
        }

        while !waiting.is_empty() {
            let request = waiting.front().unwrap();

            // Check constraints
            if batch.len() >= self.max_batch_size {
                break;
            }

            if batch.total_tokens + request.total_tokens() > self.max_tokens_per_batch {
                break;
            }

            // Check if we can allocate blocks (skip if already allocated via prefix cache)
            let already_allocated = self.block_allocator.get_block_table(request.id).is_some();
            if !already_allocated && !self.block_allocator.can_allocate(request.total_tokens()) {
                break;
            }

            // Add to batch
            let mut request = waiting.pop_front().unwrap();
            request.state = RequestState::Running;

            // Allocate cache (idempotent — skips if already allocated)
            self.kv_cache
                .allocate(request.id, request.total_tokens() + request.max_tokens)?;

            batch.add(request.clone());
            running.insert(request.id, request);
        }

        Ok(batch)
    }

    /// Mark request as completed
    pub fn complete_request(&self, request_id: RequestId) -> Result<()> {
        let mut running = self.running.lock();

        let request = running
            .remove(&request_id)
            .ok_or_else(|| RullurError::Backend(format!("Request {:?} not found", request_id)))?;

        // Free cache
        self.kv_cache.free(request_id)?;

        // Update stats
        let mut stats = self.stats.lock();
        stats.completed_requests += 1;
        stats.total_generated_tokens += request.generated_tokens.len() as u64;

        let latency = request.arrival_time.elapsed().as_millis() as f64;
        let n = stats.completed_requests as f64;
        stats.avg_latency_ms = (stats.avg_latency_ms * (n - 1.0) + latency) / n;

        Ok(())
    }

    /// Mark request as failed
    pub fn fail_request(&self, request_id: RequestId, _error: String) -> Result<()> {
        let mut running = self.running.lock();

        let _request = running
            .remove(&request_id)
            .ok_or_else(|| RullurError::Backend(format!("Request {:?} not found", request_id)))?;

        // Free cache
        self.kv_cache.free(request_id)?;

        // Update stats
        let mut stats = self.stats.lock();
        stats.failed_requests += 1;

        Ok(())
    }

    /// Update request with new generated token
    pub fn update_request(&self, request_id: RequestId, token: u32) -> Result<()> {
        let mut running = self.running.lock();

        let request = running
            .get_mut(&request_id)
            .ok_or_else(|| RullurError::Backend(format!("Request {:?} not found", request_id)))?;

        request.generated_tokens.push(token);

        // Check if finished
        if request.is_finished() {
            request.state = RequestState::Completed;
        }

        Ok(())
    }

    /// Update prefill progress for chunked prefill
    pub fn update_prefill_progress(&self, request_id: RequestId, processed: usize) -> Result<()> {
        let mut running = self.running.lock();

        let request = running
            .get_mut(&request_id)
            .ok_or_else(|| RullurError::Backend(format!("Request {:?} not found", request_id)))?;

        request.prefill_progress += processed;

        Ok(())
    }

    /// Get number of waiting requests
    pub fn num_waiting(&self) -> usize {
        self.waiting.lock().len()
    }

    /// Get number of running requests
    pub fn num_running(&self) -> usize {
        self.running.lock().len()
    }

    /// Get statistics
    pub fn stats(&self) -> SchedulerStats {
        self.stats.lock().clone()
    }

    /// Get utilization
    pub fn utilization(&self) -> f32 {
        let num_running = self.num_running() as f32;
        let max_batch = self.max_batch_size as f32;

        if max_batch == 0.0 {
            0.0
        } else {
            num_running / max_batch
        }
    }

    /// Get all generated tokens for a request
    pub fn get_generated_tokens(&self, request_id: RequestId) -> Option<Vec<u32>> {
        let running = self.running.lock();
        running.get(&request_id).map(|r| r.generated_tokens.clone())
    }

    /// Abort a request
    pub fn abort_request(&self, request_id: RequestId) -> Result<()> {
        // Try running requests first
        {
            let mut running = self.running.lock();
            if running.remove(&request_id).is_some() {
                drop(running);
                self.kv_cache.free(request_id)?;
                return Ok(());
            }
        }

        // Try waiting queue
        {
            let mut waiting = self.waiting.lock();
            if let Some(pos) = waiting.iter().position(|r| r.id == request_id) {
                waiting.remove(pos);
                return Ok(());
            }
        }

        Err(RullurError::Backend(format!(
            "Request {:?} not found",
            request_id
        )))
    }
}

#[cfg(test)]
mod tests {
    use super::super::cache::{CacheConfig, PagedKVCache};
    use super::*;

    fn create_test_scheduler() -> ContinuousBatcher {
        let config = CacheConfig {
            block_size: 16,
            num_blocks: 100,
            num_layers: 4,
            num_heads: 8,
            head_dim: 64,
            dtype: rullur_core::DataType::F32,
            turboquant_config: None,
            fp8_kv_cache: false,
        };

        let allocator = Arc::new(BlockAllocator::new(config.block_size, config.num_blocks));
        let cache = Arc::new(PagedKVCache::new(config, allocator.clone()).unwrap());

        ContinuousBatcher::new(32, 2048, allocator, cache)
    }

    #[test]
    fn test_scheduler_add_request() {
        let scheduler = create_test_scheduler();

        let request = Request::new(RequestId(1), vec![1, 2, 3], 10, 1.0, 0.9);

        scheduler.add_request(request).unwrap();

        assert_eq!(scheduler.num_waiting(), 1);
        assert_eq!(scheduler.num_running(), 0);
    }

    #[test]
    fn test_scheduler_schedule() {
        let scheduler = create_test_scheduler();

        // Add requests
        for i in 0..5 {
            let request = Request::new(RequestId(i), vec![1, 2, 3], 10, 1.0, 0.9);
            scheduler.add_request(request).unwrap();
        }

        // Schedule
        let batch = scheduler.schedule().unwrap();

        assert_eq!(batch.len(), 5);
        assert_eq!(scheduler.num_waiting(), 0);
        assert_eq!(scheduler.num_running(), 5);
    }

    #[test]
    fn test_scheduler_complete_request() {
        let scheduler = create_test_scheduler();

        let request = Request::new(RequestId(1), vec![1, 2, 3], 10, 1.0, 0.9);
        scheduler.add_request(request).unwrap();

        // Schedule
        scheduler.schedule().unwrap();
        assert_eq!(scheduler.num_running(), 1);

        // Complete
        scheduler.complete_request(RequestId(1)).unwrap();
        assert_eq!(scheduler.num_running(), 0);

        let stats = scheduler.stats();
        assert_eq!(stats.completed_requests, 1);
    }

    #[test]
    fn test_scheduler_update_request() {
        let scheduler = create_test_scheduler();

        let request = Request::new(RequestId(1), vec![1, 2, 3], 2, 1.0, 0.9);
        scheduler.add_request(request).unwrap();

        scheduler.schedule().unwrap();

        // Generate 2 tokens
        scheduler.update_request(RequestId(1), 100).unwrap();
        scheduler.update_request(RequestId(1), 101).unwrap();

        // Should be marked as completed
        let running = scheduler.running.lock();
        let request = running.get(&RequestId(1)).unwrap();
        assert_eq!(request.state, RequestState::Completed);
    }

    #[test]
    fn test_scheduler_batch_limits() {
        let scheduler = ContinuousBatcher::new(
            2,   // max_batch_size
            100, // max_tokens_per_batch
            Arc::new(BlockAllocator::new(16, 100)),
            Arc::new(
                PagedKVCache::new(
                    CacheConfig {
                        block_size: 16,
                        num_blocks: 100,
                        num_layers: 4,
                        num_heads: 8,
                        head_dim: 64,
                        dtype: rullur_core::DataType::F32,
                        turboquant_config: None,
                        fp8_kv_cache: false,
                    },
                    Arc::new(BlockAllocator::new(16, 100)),
                )
                .unwrap(),
            ),
        );

        // Add 5 requests
        for i in 0..5 {
            let request = Request::new(RequestId(i), vec![1; 10], 10, 1.0, 0.9);
            scheduler.add_request(request).unwrap();
        }

        // Schedule should only take 2 (max_batch_size)
        let batch = scheduler.schedule().unwrap();
        assert_eq!(batch.len(), 2);
        assert_eq!(scheduler.num_waiting(), 3);
    }
}
