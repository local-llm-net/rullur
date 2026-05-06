//! Prometheus metrics registry for Rullur API
//!
//! Provides counters, gauges, and histograms for request latency,
//! token throughput, KV cache utilization, and GPU metrics.

use prometheus::{Counter, Encoder, Gauge, Histogram, HistogramOpts, Opts, Registry, TextEncoder};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;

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
    // Last-seen counter values for delta computation
    last_requests_completed: Arc<AtomicU64>,
    last_requests_failed: Arc<AtomicU64>,
    last_tokens_generated: Arc<AtomicU64>,
    last_prompt_tokens: Arc<AtomicU64>,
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
            last_requests_completed: Arc::new(AtomicU64::new(0)),
            last_requests_failed: Arc::new(AtomicU64::new(0)),
            last_tokens_generated: Arc::new(AtomicU64::new(0)),
            last_prompt_tokens: Arc::new(AtomicU64::new(0)),
        }
    }

    /// Update gauges and increment counters from engine stats.
    ///
    /// Call this from the `/metrics` handler before encoding.
    pub fn update_from_stats(
        &self,
        stats: &crate::engine::EngineStats,
        serving_stats: Option<&rullur_executor::EngineStats>,
        gpu_cache: f32,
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
