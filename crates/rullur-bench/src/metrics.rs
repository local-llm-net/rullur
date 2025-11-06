//! Core metrics collection utilities

use std::time::{Duration, Instant};

/// Metrics collector for a single inference run
pub struct MetricsCollector {
    start_time: Instant,
    first_token_time: Option<Instant>,
    token_times: Vec<Duration>,
    memory_snapshots: Vec<usize>,
}

impl MetricsCollector {
    pub fn new() -> Self {
        Self {
            start_time: Instant::now(),
            first_token_time: None,
            token_times: Vec::new(),
            memory_snapshots: Vec::new(),
        }
    }

    /// Record the time when the first token was generated
    pub fn record_first_token(&mut self) {
        if self.first_token_time.is_none() {
            self.first_token_time = Some(Instant::now());
        }
    }

    /// Record a token generation
    pub fn record_token(&mut self) {
        let now = Instant::now();
        if self.first_token_time.is_none() {
            self.first_token_time = Some(now);
        }
        let duration = now.duration_since(self.start_time);
        self.token_times.push(duration);
    }

    /// Record memory usage (in bytes)
    pub fn record_memory(&mut self, bytes: usize) {
        self.memory_snapshots.push(bytes);
    }

    /// Get time to first token in milliseconds
    pub fn time_to_first_token_ms(&self) -> f64 {
        self.first_token_time
            .map(|t| t.duration_since(self.start_time).as_secs_f64() * 1000.0)
            .unwrap_or(0.0)
    }

    /// Get time per output token (excluding first token) in milliseconds
    pub fn time_per_output_token_ms(&self) -> f64 {
        if self.token_times.len() <= 1 {
            return 0.0;
        }

        let first_token_time = self.first_token_time.unwrap();
        let total_time_after_first = Instant::now().duration_since(first_token_time);
        let num_tokens_after_first = (self.token_times.len() - 1) as f64;

        total_time_after_first.as_secs_f64() * 1000.0 / num_tokens_after_first
    }

    /// Get total latency in milliseconds
    pub fn total_latency_ms(&self) -> f64 {
        self.start_time.elapsed().as_secs_f64() * 1000.0
    }

    /// Get throughput in tokens per second
    pub fn throughput_tokens_per_sec(&self) -> f64 {
        let total_secs = self.start_time.elapsed().as_secs_f64();
        if total_secs == 0.0 {
            return 0.0;
        }
        self.token_times.len() as f64 / total_secs
    }

    /// Get average memory usage in MB
    pub fn avg_memory_mb(&self) -> f64 {
        if self.memory_snapshots.is_empty() {
            return 0.0;
        }
        let sum: usize = self.memory_snapshots.iter().sum();
        (sum as f64 / self.memory_snapshots.len() as f64) / (1024.0 * 1024.0)
    }

    /// Get peak memory usage in MB
    pub fn peak_memory_mb(&self) -> f64 {
        self.memory_snapshots
            .iter()
            .max()
            .copied()
            .unwrap_or(0) as f64
            / (1024.0 * 1024.0)
    }
}

impl Default for MetricsCollector {
    fn default() -> Self {
        Self::new()
    }
}

/// Statistics calculator for multiple runs
pub struct Statistics {
    values: Vec<f64>,
}

impl Statistics {
    pub fn new(values: Vec<f64>) -> Self {
        Self { values }
    }

    pub fn mean(&self) -> f64 {
        if self.values.is_empty() {
            return 0.0;
        }
        self.values.iter().sum::<f64>() / self.values.len() as f64
    }

    pub fn median(&self) -> f64 {
        if self.values.is_empty() {
            return 0.0;
        }
        let mut sorted = self.values.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let mid = sorted.len() / 2;
        if sorted.len() % 2 == 0 {
            (sorted[mid - 1] + sorted[mid]) / 2.0
        } else {
            sorted[mid]
        }
    }

    pub fn std_dev(&self) -> f64 {
        if self.values.len() < 2 {
            return 0.0;
        }
        let mean = self.mean();
        let variance = self
            .values
            .iter()
            .map(|v| (v - mean).powi(2))
            .sum::<f64>()
            / (self.values.len() - 1) as f64;
        variance.sqrt()
    }

    pub fn min(&self) -> f64 {
        self.values
            .iter()
            .copied()
            .min_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap_or(0.0)
    }

    pub fn max(&self) -> f64 {
        self.values
            .iter()
            .copied()
            .max_by(|a, b| a.partial_cmp(b).unwrap())
            .unwrap_or(0.0)
    }

    pub fn p50(&self) -> f64 {
        self.median()
    }

    pub fn p95(&self) -> f64 {
        self.percentile(95.0)
    }

    pub fn p99(&self) -> f64 {
        self.percentile(99.0)
    }

    fn percentile(&self, p: f64) -> f64 {
        if self.values.is_empty() {
            return 0.0;
        }
        let mut sorted = self.values.clone();
        sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
        let idx = ((p / 100.0) * (sorted.len() - 1) as f64).round() as usize;
        sorted[idx.min(sorted.len() - 1)]
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn test_metrics_collector() {
        let mut collector = MetricsCollector::new();

        thread::sleep(Duration::from_millis(10));
        collector.record_first_token();

        thread::sleep(Duration::from_millis(5));
        collector.record_token();

        thread::sleep(Duration::from_millis(5));
        collector.record_token();

        assert!(collector.time_to_first_token_ms() >= 10.0);
        assert!(collector.time_per_output_token_ms() >= 5.0);
        assert!(collector.total_latency_ms() >= 20.0);
    }

    #[test]
    fn test_statistics() {
        let values = vec![1.0, 2.0, 3.0, 4.0, 5.0];
        let stats = Statistics::new(values);

        assert_eq!(stats.mean(), 3.0);
        assert_eq!(stats.median(), 3.0);
        assert_eq!(stats.min(), 1.0);
        assert_eq!(stats.max(), 5.0);
        assert!(stats.std_dev() > 0.0);
    }
}
