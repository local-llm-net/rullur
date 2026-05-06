//! Real serving benchmark output schema
//!
//! Defines the JSON-serializable output format for production benchmark results.
//! All production benchmark claims must come from measurements stored in this format.
//!
//! The `ServingBenchmarkRunner` sends HTTP requests to a live rullur server and
//! measures real TTFT, TPOT, and e2e latency from streaming responses. It does
//! NOT start a server — that is the responsibility of the test infrastructure.

use serde::{Deserialize, Serialize};

/// Hardware lane identifier
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
pub enum HardwareLane {
    /// A100 or H100 datacenter GPUs
    DatacenterA100H100,
    /// 4090 or L40S prosumer/server GPUs
    Prosumer4090L40S,
    /// Custom lane (e.g., specific GPU model)
    Custom(String),
}

/// Test metadata captured with every benchmark run
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkMetadata {
    /// ISO 8601 timestamp of the benchmark run
    pub timestamp: String,

    /// Git commit hash (short form)
    pub git_hash: String,

    /// Git branch name
    pub git_branch: String,

    /// Hardware lane this run was executed on
    pub hardware_lane: HardwareLane,

    /// GPU device name (e.g., "NVIDIA A100-SXM4-80GB")
    pub gpu_device: String,

    /// CUDA driver version
    pub cuda_driver_version: String,

    /// Model name (e.g., "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    pub model_name: String,

    /// Rullur version
    pub rullur_version: String,
}

/// Latency percentile measurements
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LatencyPercentiles {
    /// p50 latency in milliseconds
    pub p50_ms: f64,
    /// p95 latency in milliseconds
    pub p95_ms: f64,
    /// p99 latency in milliseconds
    pub p99_ms: f64,
}

/// Per-scenario benchmark result
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ScenarioResult {
    /// Scenario name (e.g., "128_in_32_out")
    pub scenario_name: String,

    /// Number of input tokens per request
    pub input_tokens: usize,

    /// Number of output tokens per request
    pub output_tokens: usize,

    /// Number of concurrent requests
    pub concurrent_requests: usize,

    /// Number of successful requests
    pub successful_requests: usize,

    /// Number of failed requests
    pub failed_requests: usize,

    /// Time to first token percentiles
    pub ttft: LatencyPercentiles,

    /// Time per output token percentiles
    pub tpot: LatencyPercentiles,

    /// End-to-end latency percentiles
    pub e2e_latency: LatencyPercentiles,

    /// Requests per second (aggregate throughput)
    pub requests_per_second: f64,

    /// Input tokens per second
    pub input_tokens_per_second: f64,

    /// Output tokens per second
    pub output_tokens_per_second: f64,

    /// Error rate (0.0 to 1.0)
    pub error_rate: f64,

    /// GPU memory used in MB
    pub gpu_memory_mb: f64,

    /// Prefix cache hit ratio (0.0 to 1.0), if available
    pub prefix_cache_hit_ratio: Option<f64>,
}

/// Complete benchmark output — the top-level JSON object stored for each run
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServingBenchmarkOutput {
    /// Run metadata
    pub metadata: BenchmarkMetadata,

    /// Per-scenario results
    pub scenarios: Vec<ScenarioResult>,
}

impl ServingBenchmarkOutput {
    /// Create a new output with metadata
    pub fn new(metadata: BenchmarkMetadata) -> Self {
        Self {
            metadata,
            scenarios: Vec::new(),
        }
    }

    /// Add a scenario result
    pub fn add_scenario(&mut self, result: ScenarioResult) {
        self.scenarios.push(result);
    }

    /// Serialize to JSON string
    pub fn to_json(&self) -> Result<String, serde_json::Error> {
        serde_json::to_string_pretty(self)
    }

    /// Deserialize from JSON string
    pub fn from_json(json: &str) -> Result<Self, serde_json::Error> {
        serde_json::from_str(json)
    }
}

/// Configuration for a single benchmark scenario
#[derive(Debug, Clone)]
pub struct ScenarioConfig {
    /// Name for this scenario (e.g., "128_in_32_out")
    pub scenario_name: String,

    /// Number of input tokens per request (approximated by prompt length)
    pub input_tokens: usize,

    /// Requested max output tokens
    pub output_tokens: usize,

    /// Number of concurrent requests
    pub concurrent_requests: usize,

    /// Model name to send in the request
    pub model: String,

    /// Prompt text to send (if None, a synthetic prompt of approximately
    /// `input_tokens` length will be generated)
    pub prompt: Option<String>,
}

impl ScenarioConfig {
    /// Create a scenario config with a synthetic prompt of the given token count
    pub fn new(model: &str, input_tokens: usize, output_tokens: usize) -> Self {
        Self {
            scenario_name: format!("{}_in_{}_out", input_tokens, output_tokens),
            input_tokens,
            output_tokens,
            concurrent_requests: 1,
            model: model.to_string(),
            prompt: None,
        }
    }

    /// Set a custom prompt
    pub fn with_prompt(mut self, prompt: String) -> Self {
        self.prompt = Some(prompt);
        self
    }

    /// Set concurrency
    pub fn with_concurrency(mut self, n: usize) -> Self {
        self.concurrent_requests = n;
        self
    }
}

/// Timing data captured from a single streaming request
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct RequestTiming {
    /// Time to first token in milliseconds
    ttft_ms: f64,
    /// Time per output token in milliseconds (average across all output tokens)
    tpot_ms: f64,
    /// End-to-end latency in milliseconds
    e2e_ms: f64,
    /// Number of output tokens received
    output_token_count: usize,
}

/// Serving benchmark runner that measures a live rullur server over HTTP.
///
/// This runner sends real HTTP requests to a running rullur server and measures
/// TTFT, TPOT, and e2e latency from the streaming responses. It does NOT start
/// a server — that is the responsibility of the test infrastructure.
///
/// Requires the `serving` feature to be enabled.
#[cfg(feature = "serving")]
pub struct ServingBenchmarkRunner {
    /// Server base URL (e.g., "http://localhost:8080")
    server_url: String,

    /// Number of warmup requests (not measured)
    warmup_requests: usize,

    /// Number of measured requests per scenario
    measured_requests: usize,

    /// Timeout per request in seconds
    request_timeout_secs: u64,

    /// HTTP client
    client: reqwest::Client,
}

/// Serving benchmark runner (without serving feature — stub only)
#[cfg(not(feature = "serving"))]
pub struct ServingBenchmarkRunner {
    /// Server base URL
    server_url: String,

    /// Number of warmup requests (not measured)
    warmup_requests: usize,

    /// Number of measured requests per scenario
    measured_requests: usize,

    /// Timeout per request in seconds
    request_timeout_secs: u64,
}

impl ServingBenchmarkRunner {
    /// Create a new runner targeting a live server
    pub fn new(server_url: String) -> Self {
        #[cfg(feature = "serving")]
        {
            let client = reqwest::Client::builder()
                .timeout(std::time::Duration::from_secs(120))
                .build()
                .expect("failed to build reqwest client");
            Self {
                server_url,
                warmup_requests: 5,
                measured_requests: 100,
                request_timeout_secs: 60,
                client,
            }
        }
        #[cfg(not(feature = "serving"))]
        Self {
            server_url,
            warmup_requests: 5,
            measured_requests: 100,
            request_timeout_secs: 60,
        }
    }

    /// Set number of warmup requests
    pub fn with_warmup(mut self, count: usize) -> Self {
        self.warmup_requests = count;
        self
    }

    /// Set number of measured requests
    pub fn with_measured_requests(mut self, count: usize) -> Self {
        self.measured_requests = count;
        self
    }

    /// Set request timeout in seconds
    pub fn with_timeout(mut self, secs: u64) -> Self {
        self.request_timeout_secs = secs;
        self
    }

    /// Get the server URL
    pub fn server_url(&self) -> &str {
        &self.server_url
    }

    /// Get warmup request count
    pub fn warmup_requests(&self) -> usize {
        self.warmup_requests
    }

    /// Get measured request count
    pub fn measured_requests(&self) -> usize {
        self.measured_requests
    }

    /// Check server health before running benchmarks
    #[cfg(feature = "serving")]
    pub async fn check_health(&self) -> Result<bool, String> {
        let url = format!("{}/health", self.server_url);
        let resp = self
            .client
            .get(&url)
            .send()
            .await
            .map_err(|e| format!("health check failed: {}", e))?;
        Ok(resp.status().is_success())
    }

    /// Run a single benchmark scenario against a live server.
    ///
    /// Sends `warmup_requests + measured_requests` streaming completion requests
    /// and records TTFT, TPOT, and e2e latency. Percentiles are computed across
    /// the measured requests only.
    ///
    /// Requires the `serving` feature and a running rullur server.
    #[cfg(feature = "serving")]
    pub async fn run_scenario(&self, config: &ScenarioConfig) -> Result<ScenarioResult, String> {
        let prompt = config
            .prompt
            .clone()
            .unwrap_or_else(|| generate_synthetic_prompt(config.input_tokens));
        let total_requests = self.warmup_requests + self.measured_requests;
        let mut all_timings: Vec<RequestTiming> = Vec::with_capacity(self.measured_requests);
        let mut successful = 0usize;
        let mut failed = 0usize;

        let scenario_start = std::time::Instant::now();

        for i in 0..total_requests {
            let is_warmup = i < self.warmup_requests;

            match self
                .run_streaming_request(&config.model, &prompt, config.output_tokens)
                .await
            {
                Ok(timing) => {
                    if !is_warmup {
                        all_timings.push(timing);
                        successful += 1;
                    }
                }
                Err(_) => {
                    if !is_warmup {
                        failed += 1;
                    }
                }
            }
        }

        let total_wall_secs = scenario_start.elapsed().as_secs_f64();

        // Also run a non-streaming request to measure e2e latency
        // (streaming e2e is already captured, but this gives us the
        // non-streaming path measurement)
        let non_stream_timings = self
            .run_non_streaming_batch(
                &config.model,
                &prompt,
                config.output_tokens,
                self.measured_requests,
            )
            .await;

        // Merge non-streaming e2e latencies if available
        let e2e_latencies: Vec<f64> = if !non_stream_timings.is_empty() {
            non_stream_timings
        } else {
            all_timings.iter().map(|t| t.e2e_ms).collect()
        };

        let ttft_values: Vec<f64> = all_timings.iter().map(|t| t.ttft_ms).collect();
        let tpot_values: Vec<f64> = all_timings.iter().map(|t| t.tpot_ms).collect();

        let total_measured = successful + failed;
        let error_rate = if total_measured > 0 {
            failed as f64 / total_measured as f64
        } else {
            1.0
        };

        let requests_per_second = if total_wall_secs > 0.0 {
            successful as f64 / total_wall_secs
        } else {
            0.0
        };

        let total_output_tokens: usize = all_timings.iter().map(|t| t.output_token_count).sum();
        let output_tokens_per_second = if total_wall_secs > 0.0 {
            total_output_tokens as f64 / total_wall_secs
        } else {
            0.0
        };

        let input_tokens_per_second = if total_wall_secs > 0.0 {
            (successful * config.input_tokens) as f64 / total_wall_secs
        } else {
            0.0
        };

        // Fetch GPU memory from /metrics endpoint
        let gpu_memory_mb = self.fetch_gpu_memory().await;

        Ok(ScenarioResult {
            scenario_name: config.scenario_name.clone(),
            input_tokens: config.input_tokens,
            output_tokens: config.output_tokens,
            concurrent_requests: config.concurrent_requests,
            successful_requests: successful,
            failed_requests: failed,
            ttft: compute_percentiles(&ttft_values),
            tpot: compute_percentiles(&tpot_values),
            e2e_latency: compute_percentiles(&e2e_latencies),
            requests_per_second,
            input_tokens_per_second,
            output_tokens_per_second,
            error_rate,
            gpu_memory_mb,
            prefix_cache_hit_ratio: None,
        })
    }

    /// Run a streaming completion request and measure TTFT/TPOT/e2e.
    ///
    /// Connects to `/v1/completions/stream` and parses SSE events to time
    /// each token arrival.
    #[cfg(feature = "serving")]
    async fn run_streaming_request(
        &self,
        model: &str,
        prompt: &str,
        max_tokens: usize,
    ) -> Result<RequestTiming, String> {
        use futures::StreamExt;

        let url = format!("{}/v1/completions/stream", self.server_url);
        let body = serde_json::json!({
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": true,
        });

        let request_start = std::time::Instant::now();
        let response = self
            .client
            .post(&url)
            .json(&body)
            .timeout(std::time::Duration::from_secs(self.request_timeout_secs))
            .send()
            .await
            .map_err(|e| format!("streaming request failed: {}", e))?;

        if !response.status().is_success() {
            let status = response.status();
            let text = response.text().await.unwrap_or_default();
            return Err(format!("streaming request returned {}: {}", status, text));
        }

        let mut first_token_time: Option<std::time::Instant> = None;
        let mut token_times: Vec<std::time::Instant> = Vec::new();
        let mut is_final = false;

        let mut stream = response.bytes_stream();

        // Buffer for partial SSE lines
        let mut line_buf = String::new();

        while let Some(chunk_result) = stream.next().await {
            let chunk = chunk_result.map_err(|e| format!("stream read error: {}", e))?;
            let text = String::from_utf8_lossy(&chunk);
            line_buf.push_str(&text);

            // Process complete lines from the buffer
            while let Some(newline_pos) = line_buf.find('\n') {
                let line = line_buf[..newline_pos].trim().to_string();
                line_buf = line_buf[newline_pos + 1..].to_string();

                if line.starts_with("data:") {
                    let data = line.strip_prefix("data:").unwrap().trim();
                    if data == "[DONE]" {
                        is_final = true;
                        break;
                    }

                    // Parse the JSON to detect finish_reason
                    if let Ok(parsed) = serde_json::from_str::<serde_json::Value>(data) {
                        let finish_reason = parsed
                            .get("choices")
                            .and_then(|c| c.get(0))
                            .and_then(|c| c.get("finish_reason"))
                            .and_then(|v| v.as_str());

                        if finish_reason == Some("stop") {
                            is_final = true;
                        }
                    }

                    // Record token arrival time
                    let now = std::time::Instant::now();
                    if first_token_time.is_none() {
                        first_token_time = Some(now);
                    }
                    token_times.push(now);

                    if is_final {
                        break;
                    }
                }
            }

            if is_final {
                break;
            }
        }

        let end_time = std::time::Instant::now();

        let first_token =
            first_token_time.ok_or_else(|| "no tokens received in stream".to_string())?;
        let ttft_ms = first_token.duration_since(request_start).as_secs_f64() * 1000.0;
        let e2e_ms = end_time.duration_since(request_start).as_secs_f64() * 1000.0;

        let output_token_count = token_times.len().max(1);
        let tpot_ms = if token_times.len() > 1 {
            // Average inter-token time (excluding the first token for TPOT)
            let decode_start = token_times[0];
            let decode_end = token_times[token_times.len() - 1];
            let decode_duration_ms = decode_end.duration_since(decode_start).as_secs_f64() * 1000.0;
            // TPOT = decode time / (tokens - 1) since first token is part of TTFT
            if token_times.len() > 1 {
                decode_duration_ms / (token_times.len() - 1) as f64
            } else {
                0.0
            }
        } else {
            e2e_ms - ttft_ms
        };

        Ok(RequestTiming {
            ttft_ms,
            tpot_ms,
            e2e_ms,
            output_token_count,
        })
    }

    /// Run a batch of non-streaming completion requests and return e2e latencies.
    #[cfg(feature = "serving")]
    async fn run_non_streaming_batch(
        &self,
        model: &str,
        prompt: &str,
        max_tokens: usize,
        count: usize,
    ) -> Vec<f64> {
        let url = format!("{}/v1/completions", self.server_url);
        let mut latencies = Vec::with_capacity(count);

        for _ in 0..count {
            let body = serde_json::json!({
                "model": model,
                "prompt": prompt,
                "max_tokens": max_tokens,
                "temperature": 0.0,
            });

            let start = std::time::Instant::now();
            let result = self
                .client
                .post(&url)
                .json(&body)
                .timeout(std::time::Duration::from_secs(self.request_timeout_secs))
                .send()
                .await;

            match result {
                Ok(resp) if resp.status().is_success() => {
                    // Wait for the full response body
                    let _ = resp.bytes().await;
                    latencies.push(start.elapsed().as_secs_f64() * 1000.0);
                }
                _ => {
                    // Skip failed requests
                }
            }
        }

        latencies
    }

    /// Attempt to fetch GPU memory usage from the /metrics endpoint.
    #[cfg(feature = "serving")]
    async fn fetch_gpu_memory(&self) -> f64 {
        let url = format!("{}/metrics", self.server_url);
        match self.client.get(&url).send().await {
            Ok(resp) if resp.status().is_success() => {
                // Try to parse metrics response for gpu_cache_usage or similar
                if let Ok(body) = resp.json::<serde_json::Value>().await {
                    // Look for common memory fields; return 0.0 if not found
                    body.get("gpu_cache_usage")
                        .and_then(|v| v.as_f64())
                        .unwrap_or(0.0)
                } else {
                    0.0
                }
            }
            _ => 0.0,
        }
    }
}

/// Generate a synthetic prompt of approximately the given token count.
///
/// A rough heuristic: 1 token ~ 4 characters for English text.
#[allow(dead_code)]
fn generate_synthetic_prompt(token_count: usize) -> String {
    let char_count = token_count * 4;
    let word = "benchmark ";
    let repeats = char_count / word.len();
    let prompt: String = word.repeat(repeats);
    prompt.trim().to_string()
}

/// Compute p50, p95, and p99 percentiles from a slice of f64 values.
#[allow(dead_code)]
fn compute_percentiles(values: &[f64]) -> LatencyPercentiles {
    if values.is_empty() {
        return LatencyPercentiles {
            p50_ms: 0.0,
            p95_ms: 0.0,
            p99_ms: 0.0,
        };
    }

    let mut sorted: Vec<f64> = values.to_vec();
    sorted.sort_by(|a, b| a.partial_cmp(b).unwrap_or(std::cmp::Ordering::Equal));

    let p50 = percentile_from_sorted(&sorted, 50.0);
    let p95 = percentile_from_sorted(&sorted, 95.0);
    let p99 = percentile_from_sorted(&sorted, 99.0);

    LatencyPercentiles {
        p50_ms: p50,
        p95_ms: p95,
        p99_ms: p99,
    }
}

/// Index into a sorted slice for the given percentile.
/// Uses linear interpolation between adjacent ranks for accuracy.
#[allow(dead_code)]
fn percentile_from_sorted(sorted: &[f64], p: f64) -> f64 {
    if sorted.len() == 1 {
        return sorted[0];
    }
    let n = sorted.len() as f64;
    // Nearest-rank method: rank = (p/100) * (n + 1), clamped to [1, n]
    let rank = (p / 100.0) * (n + 1.0);
    let rank = rank.clamp(1.0, n);
    let lower = (rank.floor() as usize)
        .saturating_sub(1)
        .min(sorted.len() - 2);
    let upper = lower + 1;
    let frac = rank - rank.floor();
    sorted[lower] * (1.0 - frac) + sorted[upper] * frac
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_output_schema_roundtrip() {
        let metadata = BenchmarkMetadata {
            timestamp: "2026-04-20T12:00:00Z".to_string(),
            git_hash: "abc1234".to_string(),
            git_branch: "main".to_string(),
            hardware_lane: HardwareLane::DatacenterA100H100,
            gpu_device: "NVIDIA A100-SXM4-80GB".to_string(),
            cuda_driver_version: "12.4".to_string(),
            model_name: "TinyLlama-1.1B-Chat-v1.0".to_string(),
            rullur_version: "0.1.0".to_string(),
        };

        let mut output = ServingBenchmarkOutput::new(metadata);
        output.add_scenario(ScenarioResult {
            scenario_name: "128_in_32_out".to_string(),
            input_tokens: 128,
            output_tokens: 32,
            concurrent_requests: 1,
            successful_requests: 100,
            failed_requests: 0,
            ttft: LatencyPercentiles {
                p50_ms: 50.0,
                p95_ms: 75.0,
                p99_ms: 100.0,
            },
            tpot: LatencyPercentiles {
                p50_ms: 15.0,
                p95_ms: 20.0,
                p99_ms: 25.0,
            },
            e2e_latency: LatencyPercentiles {
                p50_ms: 530.0,
                p95_ms: 675.0,
                p99_ms: 900.0,
            },
            requests_per_second: 1.8,
            input_tokens_per_second: 230.4,
            output_tokens_per_second: 57.6,
            error_rate: 0.0,
            gpu_memory_mb: 2048.0,
            prefix_cache_hit_ratio: Some(0.85),
        });

        let json = output.to_json().unwrap();
        let roundtripped = ServingBenchmarkOutput::from_json(&json).unwrap();

        assert_eq!(roundtripped.metadata.git_hash, "abc1234");
        assert_eq!(
            roundtripped.metadata.hardware_lane,
            HardwareLane::DatacenterA100H100
        );
        assert_eq!(roundtripped.scenarios.len(), 1);
        assert_eq!(roundtripped.scenarios[0].scenario_name, "128_in_32_out");
        assert_eq!(roundtripped.scenarios[0].ttft.p50_ms, 50.0);
    }

    #[test]
    fn test_compute_percentiles_empty() {
        let p = compute_percentiles(&[]);
        assert_eq!(p.p50_ms, 0.0);
        assert_eq!(p.p95_ms, 0.0);
        assert_eq!(p.p99_ms, 0.0);
    }

    #[test]
    fn test_compute_percentiles_single() {
        let p = compute_percentiles(&[42.0]);
        assert_eq!(p.p50_ms, 42.0);
        assert_eq!(p.p95_ms, 42.0);
        assert_eq!(p.p99_ms, 42.0);
    }

    #[test]
    fn test_compute_percentiles_many() {
        // 100 values: 1.0, 2.0, ..., 100.0
        let values: Vec<f64> = (1..=100).map(|v| v as f64).collect();
        let p = compute_percentiles(&values);
        // Linear interpolation with (n+1) method:
        // p50 rank=50.5 → sorted[49]*0.5 + sorted[50]*0.5 = 50.5
        // p95 rank=95.95 → sorted[94]*0.05 + sorted[95]*0.95 = 95.95
        // p99 rank=99.99 → sorted[98]*0.01 + sorted[99]*0.99 = 99.99
        assert!((p.p50_ms - 50.5).abs() < 0.1);
        assert!((p.p95_ms - 95.95).abs() < 0.1);
        assert!((p.p99_ms - 99.99).abs() < 0.1);
    }

    #[test]
    fn test_generate_synthetic_prompt() {
        let prompt = generate_synthetic_prompt(128);
        // Should be approximately 128 * 4 = 512 characters
        assert!(!prompt.is_empty());
        assert!(prompt.len() > 400);
        assert!(prompt.len() < 600);
    }

    #[test]
    fn test_scenario_config() {
        let config = ScenarioConfig::new("test-model", 128, 32)
            .with_concurrency(4)
            .with_prompt("hello world".to_string());

        assert_eq!(config.scenario_name, "128_in_32_out");
        assert_eq!(config.input_tokens, 128);
        assert_eq!(config.output_tokens, 32);
        assert_eq!(config.concurrent_requests, 4);
        assert_eq!(config.model, "test-model");
        assert_eq!(config.prompt, Some("hello world".to_string()));
    }

    #[test]
    fn test_serving_benchmark_runner_builder() {
        let runner = ServingBenchmarkRunner::new("http://localhost:8080".to_string())
            .with_warmup(3)
            .with_measured_requests(50)
            .with_timeout(30);

        assert_eq!(runner.server_url(), "http://localhost:8080");
        assert_eq!(runner.warmup_requests(), 3);
        assert_eq!(runner.measured_requests(), 50);
    }
}
