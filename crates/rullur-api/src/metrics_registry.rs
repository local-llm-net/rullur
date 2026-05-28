//! Prometheus metrics registry for Rullur API
//!
//! Provides counters, gauges, and histograms for request latency,
//! token throughput, KV cache utilization, and GPU metrics.

use prometheus::{
    Counter, CounterVec, Encoder, Gauge, Histogram, HistogramOpts, Opts, Registry, TextEncoder,
};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

/// Central metrics registry for the API server.
#[derive(Clone)]
pub struct MetricsRegistry {
    registry: Arc<Registry>,
    /// Total number of completed requests
    pub requests_total: Counter,
    /// Total number of failed requests
    pub requests_failed_total: Counter,
    /// Currently running requests
    pub requests_running: Gauge,
    /// Requests waiting in queue
    pub requests_waiting: Gauge,
    /// Total tokens generated
    pub tokens_generated_total: Counter,
    /// Total prompt tokens processed
    pub prompt_tokens_total: Counter,
    /// Request latency histogram (seconds)
    pub request_latency_seconds: Histogram,
    /// GPU KV cache usage (0.0 - 1.0)
    pub gpu_cache_usage: Gauge,
    /// Serving engine running requests
    pub serving_requests_running: Gauge,
    /// Serving engine waiting requests
    pub serving_requests_waiting: Gauge,
    /// Paged KV cache utilization
    pub serving_kv_cache_usage: Gauge,
    /// CUDA fallback counter per micro-op type. Driven from
    /// `InferenceEngine::fallback_counts()`; production gate requires this
    /// to stay at zero on the LLaMA hot path.
    pub cuda_fallback_total: CounterVec,
    /// Aggregate fallback counter (sum across ops). Convenience scalar so
    /// dashboards don't need to sum the labeled series.
    pub cuda_fallback_total_sum: Counter,
    /// Absolute GPU memory metrics in MB.
    pub gpu_memory_used_mb: Gauge,
    pub gpu_memory_total_mb: Gauge,
    /// KV cache block-level accounting.
    pub kv_cache_blocks_used: Gauge,
    pub kv_cache_blocks_total: Gauge,
    /// Prefix-cache hit ratio (0.0–1.0). -1 if not tracked.
    pub prefix_cache_hit_ratio: Gauge,
    /// Internal error counters that distinguish from request-level failures.
    pub request_timeout_count: Counter,
    pub internal_error_count: Counter,
    // Last-seen counter values for delta computation
    last_requests_completed: Arc<AtomicU64>,
    last_requests_failed: Arc<AtomicU64>,
    last_tokens_generated: Arc<AtomicU64>,
    last_prompt_tokens: Arc<AtomicU64>,
    /// Last-observed fallback counts per op, used so we only emit deltas
    /// into the cumulative `CounterVec`.
    last_fallback_counts: Arc<Mutex<HashMap<String, u64>>>,
}

impl MetricsRegistry {
    /// Create and register all metrics.
    pub fn new() -> Self {
        let registry = Registry::new();

        let requests_total = Counter::with_opts(Opts::new(
            "rullur_requests_total",
            "Total number of completed requests",
        ))
        .unwrap();
        registry.register(Box::new(requests_total.clone())).unwrap();

        let requests_failed_total = Counter::with_opts(Opts::new(
            "rullur_requests_failed_total",
            "Total number of failed requests",
        ))
        .unwrap();
        registry
            .register(Box::new(requests_failed_total.clone()))
            .unwrap();

        let requests_running = Gauge::with_opts(Opts::new(
            "rullur_requests_running",
            "Number of requests currently running",
        ))
        .unwrap();
        registry
            .register(Box::new(requests_running.clone()))
            .unwrap();

        let requests_waiting = Gauge::with_opts(Opts::new(
            "rullur_requests_waiting",
            "Number of requests waiting in queue",
        ))
        .unwrap();
        registry
            .register(Box::new(requests_waiting.clone()))
            .unwrap();

        let tokens_generated_total = Counter::with_opts(Opts::new(
            "rullur_tokens_generated_total",
            "Total number of generated tokens",
        ))
        .unwrap();
        registry
            .register(Box::new(tokens_generated_total.clone()))
            .unwrap();

        let prompt_tokens_total = Counter::with_opts(Opts::new(
            "rullur_prompt_tokens_total",
            "Total number of prompt tokens processed",
        ))
        .unwrap();
        registry
            .register(Box::new(prompt_tokens_total.clone()))
            .unwrap();

        let request_latency_seconds = Histogram::with_opts(
            HistogramOpts::new(
                "rullur_request_latency_seconds",
                "Request latency in seconds",
            )
            .buckets(vec![
                0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0, 2.5, 5.0, 10.0,
            ]),
        )
        .unwrap();
        registry
            .register(Box::new(request_latency_seconds.clone()))
            .unwrap();

        let gpu_cache_usage = Gauge::with_opts(Opts::new(
            "rullur_gpu_cache_usage",
            "GPU KV cache usage as a fraction (0.0 - 1.0)",
        ))
        .unwrap();
        registry
            .register(Box::new(gpu_cache_usage.clone()))
            .unwrap();

        let serving_requests_running = Gauge::with_opts(Opts::new(
            "rullur_serving_requests_running",
            "Serving engine requests currently running",
        ))
        .unwrap();
        registry
            .register(Box::new(serving_requests_running.clone()))
            .unwrap();

        let serving_requests_waiting = Gauge::with_opts(Opts::new(
            "rullur_serving_requests_waiting",
            "Serving engine requests waiting",
        ))
        .unwrap();
        registry
            .register(Box::new(serving_requests_waiting.clone()))
            .unwrap();

        let serving_kv_cache_usage = Gauge::with_opts(Opts::new(
            "rullur_serving_kv_cache_usage",
            "Paged KV cache usage fraction",
        ))
        .unwrap();
        registry
            .register(Box::new(serving_kv_cache_usage.clone()))
            .unwrap();

        let cuda_fallback_total = CounterVec::new(
            Opts::new(
                "rullur_cuda_fallback_total",
                "CUDA backend fallbacks to host bridge, labeled by micro-op type. \
                 Must stay at 0 for the production gate (LLaMA hot path).",
            ),
            &["op"],
        )
        .unwrap();
        registry
            .register(Box::new(cuda_fallback_total.clone()))
            .unwrap();

        let cuda_fallback_total_sum = Counter::with_opts(Opts::new(
            "rullur_cuda_fallback_total_sum",
            "Aggregate CUDA fallback count across all micro-op types.",
        ))
        .unwrap();
        registry
            .register(Box::new(cuda_fallback_total_sum.clone()))
            .unwrap();

        let gpu_memory_used_mb = Gauge::with_opts(Opts::new(
            "rullur_gpu_memory_used_mb",
            "Absolute GPU memory currently allocated in MB.",
        ))
        .unwrap();
        registry
            .register(Box::new(gpu_memory_used_mb.clone()))
            .unwrap();

        let gpu_memory_total_mb = Gauge::with_opts(Opts::new(
            "rullur_gpu_memory_total_mb",
            "Total GPU memory available in MB.",
        ))
        .unwrap();
        registry
            .register(Box::new(gpu_memory_total_mb.clone()))
            .unwrap();

        let kv_cache_blocks_used = Gauge::with_opts(Opts::new(
            "rullur_kv_cache_blocks_used",
            "Paged KV cache blocks currently in use.",
        ))
        .unwrap();
        registry
            .register(Box::new(kv_cache_blocks_used.clone()))
            .unwrap();

        let kv_cache_blocks_total = Gauge::with_opts(Opts::new(
            "rullur_kv_cache_blocks_total",
            "Total paged KV cache blocks allocated to the backend.",
        ))
        .unwrap();
        registry
            .register(Box::new(kv_cache_blocks_total.clone()))
            .unwrap();

        let prefix_cache_hit_ratio = Gauge::with_opts(Opts::new(
            "rullur_prefix_cache_hit_ratio",
            "Radix prefix-cache hit ratio (0.0–1.0). -1.0 when unavailable.",
        ))
        .unwrap();
        prefix_cache_hit_ratio.set(-1.0);
        registry
            .register(Box::new(prefix_cache_hit_ratio.clone()))
            .unwrap();

        let request_timeout_count = Counter::with_opts(Opts::new(
            "rullur_request_timeout_count",
            "Requests that hit a serving-engine timeout.",
        ))
        .unwrap();
        registry
            .register(Box::new(request_timeout_count.clone()))
            .unwrap();

        let internal_error_count = Counter::with_opts(Opts::new(
            "rullur_internal_error_count",
            "Internal (non-request-validation) server errors.",
        ))
        .unwrap();
        registry
            .register(Box::new(internal_error_count.clone()))
            .unwrap();

        Self {
            registry: Arc::new(registry),
            requests_total,
            requests_failed_total,
            requests_running,
            requests_waiting,
            tokens_generated_total,
            prompt_tokens_total,
            request_latency_seconds,
            gpu_cache_usage,
            serving_requests_running,
            serving_requests_waiting,
            serving_kv_cache_usage,
            cuda_fallback_total,
            cuda_fallback_total_sum,
            gpu_memory_used_mb,
            gpu_memory_total_mb,
            kv_cache_blocks_used,
            kv_cache_blocks_total,
            prefix_cache_hit_ratio,
            request_timeout_count,
            internal_error_count,
            last_requests_completed: Arc::new(AtomicU64::new(0)),
            last_requests_failed: Arc::new(AtomicU64::new(0)),
            last_tokens_generated: Arc::new(AtomicU64::new(0)),
            last_prompt_tokens: Arc::new(AtomicU64::new(0)),
            last_fallback_counts: Arc::new(Mutex::new(HashMap::new())),
        }
    }

    /// Update gauges and increment counters from engine stats.
    ///
    /// Call this from the `/metrics` handler before encoding.
    #[allow(clippy::too_many_arguments)]
    pub fn update_from_stats(
        &self,
        stats: &crate::engine::EngineStats,
        serving_stats: Option<&rullur_executor::EngineStats>,
        gpu_cache: f32,
        gpu_memory_mb: Option<(u64, u64)>, // (used_mb, total_mb)
        fallback_counts: &HashMap<String, u64>,
        kv_cache_blocks: Option<(u64, u64)>, // (used, total)
        prefix_cache_hit_ratio: Option<f32>,
    ) {
        // Gauges: set directly from current values
        self.requests_running.set(stats.num_running as f64);
        self.requests_waiting.set(stats.num_waiting as f64);
        self.gpu_cache_usage.set(gpu_cache as f64);

        // Counters: compute delta and increment
        let prev_completed = self.last_requests_completed.load(Ordering::Relaxed);
        let delta_completed = stats.requests_completed.saturating_sub(prev_completed);
        if delta_completed > 0 {
            self.requests_total.inc_by(delta_completed as f64);
            self.last_requests_completed
                .store(stats.requests_completed, Ordering::Relaxed);
        }

        let prev_failed = self.last_requests_failed.load(Ordering::Relaxed);
        let delta_failed = stats.requests_failed.saturating_sub(prev_failed);
        if delta_failed > 0 {
            self.requests_failed_total.inc_by(delta_failed as f64);
            self.last_requests_failed
                .store(stats.requests_failed, Ordering::Relaxed);
        }

        let prev_tokens = self.last_tokens_generated.load(Ordering::Relaxed);
        let delta_tokens = stats.total_tokens_generated.saturating_sub(prev_tokens);
        if delta_tokens > 0 {
            self.tokens_generated_total.inc_by(delta_tokens as f64);
            self.last_tokens_generated
                .store(stats.total_tokens_generated, Ordering::Relaxed);
        }

        let prev_prompt = self.last_prompt_tokens.load(Ordering::Relaxed);
        let delta_prompt = stats.prompt_tokens_processed.saturating_sub(prev_prompt);
        if delta_prompt > 0 {
            self.prompt_tokens_total.inc_by(delta_prompt as f64);
            self.last_prompt_tokens
                .store(stats.prompt_tokens_processed, Ordering::Relaxed);
        }

        if let Some(s) = serving_stats {
            self.serving_requests_running.set(s.running_requests as f64);
            self.serving_requests_waiting.set(s.waiting_requests as f64);
            self.serving_kv_cache_usage.set(s.cache_utilization as f64);
        }

        if let Some((used_mb, total_mb)) = gpu_memory_mb {
            self.gpu_memory_used_mb.set(used_mb as f64);
            self.gpu_memory_total_mb.set(total_mb as f64);
        }

        if let Some((used, total)) = kv_cache_blocks {
            self.kv_cache_blocks_used.set(used as f64);
            self.kv_cache_blocks_total.set(total as f64);
        }

        if let Some(ratio) = prefix_cache_hit_ratio {
            self.prefix_cache_hit_ratio.set(ratio as f64);
        }

        // Emit fallback deltas — Prometheus counters are monotonic, so we
        // need to translate the absolute counts the backend reports into
        // per-scrape deltas before calling `inc_by`.
        let mut last = self.last_fallback_counts.lock().unwrap();
        let mut total_delta: u64 = 0;
        for (op, &current) in fallback_counts {
            let prev = last.get(op).copied().unwrap_or(0);
            let delta = current.saturating_sub(prev);
            if delta > 0 {
                self.cuda_fallback_total
                    .with_label_values(&[op.as_str()])
                    .inc_by(delta as f64);
                total_delta += delta;
                last.insert(op.clone(), current);
            }
        }
        if total_delta > 0 {
            self.cuda_fallback_total_sum.inc_by(total_delta as f64);
        }
    }

    /// Encode all metrics as Prometheus text format.
    pub fn encode(&self) -> String {
        let encoder = TextEncoder::new();
        let metric_families = self.registry.gather();
        let mut buffer = Vec::new();
        encoder.encode(&metric_families, &mut buffer).unwrap();
        String::from_utf8(buffer).unwrap()
    }
}

impl Default for MetricsRegistry {
    fn default() -> Self {
        Self::new()
    }
}
