//! Streaming inference infrastructure for progressive token generation
//!
//! Enables real-time token-by-token generation with async support,
//! allowing clients to receive tokens as they're generated rather than
//! waiting for complete sequence generation.

use crate::{InferenceSession, KVCache, SamplingStrategy};
use rullur_core::{Result, RullurError};
use std::sync::Arc;
use tokio::sync::{mpsc, watch};
use parking_lot::Mutex;

/// Token generated during streaming
#[derive(Debug, Clone)]
pub struct StreamToken {
    /// Token ID
    pub token_id: u32,

    /// Token text (if available)
    pub text: Option<String>,

    /// Position in sequence
    pub position: usize,

    /// Logit/probability (if requested)
    pub logprob: Option<f32>,

    /// Is this the final token (EOS or max length reached)?
    pub is_final: bool,

    /// Generation statistics
    pub stats: Option<TokenStats>,
}

/// Statistics for a single token generation
#[derive(Debug, Clone)]
pub struct TokenStats {
    /// Time taken to generate this token (ms)
    pub generation_time_ms: f64,

    /// Tokens generated per second
    pub tokens_per_second: f64,

    /// KV cache memory usage (bytes)
    pub kv_cache_memory: usize,
}

/// Configuration for streaming generation
#[derive(Debug, Clone)]
pub struct StreamConfig {
    /// Maximum number of tokens to generate
    pub max_tokens: usize,

    /// Stop token IDs
    pub stop_tokens: Vec<u32>,

    /// Sampling strategy
    pub sampling_strategy: SamplingStrategy,

    /// Include logprobs in stream tokens
    pub include_logprobs: bool,

    /// Include generation statistics
    pub include_stats: bool,

    /// Buffer size for the token channel
    pub channel_buffer_size: usize,

    /// Vocabulary size (used for logits buffer allocation)
    pub vocab_size: usize,
}

impl Default for StreamConfig {
    fn default() -> Self {
        Self {
            max_tokens: 512,
            stop_tokens: vec![2], // Common EOS token
            sampling_strategy: SamplingStrategy::Greedy,
            include_logprobs: false,
            include_stats: true,
            channel_buffer_size: 10,
            vocab_size: 32000,
        }
    }
}

/// Stream status for monitoring
#[derive(Debug, Clone, PartialEq)]
pub enum StreamStatus {
    /// Stream is active and generating tokens
    Generating,

    /// Stream completed successfully
    Completed,

    /// Stream was cancelled by user
    Cancelled,

    /// Stream encountered an error
    Error(String),
}

/// Streaming generator for async token generation
pub struct StreamingGenerator {
    /// Inference session
    session: Arc<InferenceSession>,

    /// KV cache
    kv_cache: Arc<Mutex<Option<KVCache>>>,

    /// Configuration
    config: StreamConfig,

    /// Current stream status
    status: Arc<Mutex<StreamStatus>>,

    /// Cancellation token
    cancel_tx: Option<watch::Sender<bool>>,

    /// Optional tokenizer for incremental text detokenization
    tokenizer: Option<Arc<tokenizers::Tokenizer>>,
}

impl StreamingGenerator {
    /// Create a new streaming generator
    pub fn new(session: Arc<InferenceSession>, config: StreamConfig) -> Self {
        let kv_cache = Arc::new(Mutex::new(Some(KVCache::new(2048))));

        Self {
            session,
            kv_cache,
            config,
            status: Arc::new(Mutex::new(StreamStatus::Generating)),
            cancel_tx: None,
            tokenizer: None,
        }
    }

    /// Set the tokenizer for incremental text detokenization
    pub fn with_tokenizer(mut self, tokenizer: Arc<tokenizers::Tokenizer>) -> Self {
        self.tokenizer = Some(tokenizer);
        self
    }

    /// Start streaming generation
    ///
    /// Returns a receiver channel that will yield tokens as they're generated.
    pub async fn generate_stream(
        &mut self,
        prompt: Vec<u32>,
    ) -> Result<mpsc::Receiver<StreamToken>> {
        let (tx, rx) = mpsc::channel(self.config.channel_buffer_size);
        let (cancel_tx, cancel_rx) = watch::channel(false);

        self.cancel_tx = Some(cancel_tx);

        // Clone everything needed for the async task
        let session = Arc::clone(&self.session);
        let kv_cache = Arc::clone(&self.kv_cache);
        let status = Arc::clone(&self.status);
        let config = self.config.clone();
        let tokenizer = self.tokenizer.clone();

        // Spawn async generation task
        tokio::spawn(async move {
            let result = Self::generate_tokens_async(
                session,
                kv_cache,
                prompt,
                config,
                tokenizer,
                tx,
                cancel_rx,
            ).await;

            // Update status based on result
            let mut status_guard = status.lock();
            *status_guard = match result {
                Ok(_) => StreamStatus::Completed,
                Err(e) => StreamStatus::Error(e.to_string()),
            };
        });

        Ok(rx)
    }

    /// Internal async token generation
    async fn generate_tokens_async(
        session: Arc<InferenceSession>,
        kv_cache: Arc<Mutex<Option<KVCache>>>,
        prompt: Vec<u32>,
        config: StreamConfig,
        tokenizer: Option<Arc<tokenizers::Tokenizer>>,
        tx: mpsc::Sender<StreamToken>,
        mut cancel_rx: watch::Receiver<bool>,
    ) -> Result<()> {
        let mut current_sequence = prompt;
        let start_time = std::time::Instant::now();
        let mut last_token_time = start_time;

        // Vocab size for logits (from config)
        let vocab_size = config.vocab_size;

        for position in 0..config.max_tokens {
            // Check for cancellation
            if *cancel_rx.borrow() {
                return Err(RullurError::Backend("Generation cancelled".to_string()));
            }

            // Get last token for inference
            let input_token = *current_sequence.last().unwrap();

            // Run model inference
            let logits = Self::forward_step(&session, input_token, vocab_size)?;

            // Get logprob if requested
            let logprob = if config.include_logprobs {
                // Calculate softmax for probabilities
                let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let exp_sum: f32 = logits.iter().map(|&l| (l - max_logit).exp()).sum();
                Some(max_logit + exp_sum.ln())
            } else {
                None
            };

            // Sample next token using configured strategy
            let token_id = crate::sample_token(&logits, &config.sampling_strategy)?;

            // Check for stop tokens
            let is_final = config.stop_tokens.contains(&(token_id as u32))
                || position == config.max_tokens - 1;

            // Calculate stats
            let now = std::time::Instant::now();
            let token_time = (now - last_token_time).as_secs_f64() * 1000.0;
            let total_time = (now - start_time).as_secs_f64();
            let tokens_per_second = if total_time > 0.0 {
                (position + 1) as f64 / total_time
            } else {
                0.0
            };

            let stats = if config.include_stats {
                let kv_mem = kv_cache
                    .lock()
                    .as_ref()
                    .map(|c| c.memory_usage())
                    .unwrap_or(0);
                Some(TokenStats {
                    generation_time_ms: token_time,
                    tokens_per_second,
                    kv_cache_memory: kv_mem,
                })
            } else {
                None
            };

            // Create stream token with optional text detokenization
            let text = if let Some(ref tok) = tokenizer {
                tok.decode(&[token_id as u32], false)
                    .ok()
            } else {
                None
            };

            let stream_token = StreamToken {
                token_id: token_id as u32,
                text,
                position,
                logprob,
                is_final,
                stats,
            };

            // Send token to channel
            if tx.send(stream_token).await.is_err() {
                // Channel closed by receiver
                return Err(RullurError::Backend("Stream channel closed".to_string()));
            }

            if is_final {
                break;
            }

            current_sequence.push(token_id as u32);
            last_token_time = now;
        }

        Ok(())
    }

    /// Single forward pass for one token
    fn forward_step(
        session: &InferenceSession,
        token_id: u32,
        vocab_size: usize,
    ) -> Result<Vec<f32>> {
        // Convert token ID to bytes for session input
        let token_bytes = token_id.to_le_bytes().to_vec();

        // Set token as input
        session.set_input(0, &token_bytes)?;

        // Run inference
        session.run()?;

        // Get output logits
        let mut output_bytes = vec![0u8; vocab_size * 4]; // f32 = 4 bytes
        session.get_output(0, &mut output_bytes)?;

        // Convert bytes to f32 logits
        let logits: Vec<f32> = output_bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        Ok(logits)
    }

    /// Cancel the current generation
    pub fn cancel(&mut self) {
        if let Some(ref cancel_tx) = self.cancel_tx {
            let _ = cancel_tx.send(true);
        }
        let mut status = self.status.lock();
        *status = StreamStatus::Cancelled;
    }

    /// Get current stream status
    pub fn status(&self) -> StreamStatus {
        self.status.lock().clone()
    }

    /// Check if generation is active
    pub fn is_generating(&self) -> bool {
        matches!(*self.status.lock(), StreamStatus::Generating)
    }
}

/// Streaming generator builder for easy configuration
pub struct StreamingGeneratorBuilder {
    session: Option<Arc<InferenceSession>>,
    config: StreamConfig,
    tokenizer: Option<Arc<tokenizers::Tokenizer>>,
}

impl StreamingGeneratorBuilder {
    /// Create a new builder
    pub fn new() -> Self {
        Self {
            session: None,
            config: StreamConfig::default(),
            tokenizer: None,
        }
    }

    /// Set the inference session
    pub fn session(mut self, session: Arc<InferenceSession>) -> Self {
        self.session = Some(session);
        self
    }

    /// Set maximum tokens
    pub fn max_tokens(mut self, max_tokens: usize) -> Self {
        self.config.max_tokens = max_tokens;
        self
    }

    /// Set stop tokens
    pub fn stop_tokens(mut self, stop_tokens: Vec<u32>) -> Self {
        self.config.stop_tokens = stop_tokens;
        self
    }

    /// Set sampling strategy
    pub fn sampling_strategy(mut self, strategy: SamplingStrategy) -> Self {
        self.config.sampling_strategy = strategy;
        self
    }

    /// Enable logprob inclusion
    pub fn with_logprobs(mut self) -> Self {
        self.config.include_logprobs = true;
        self
    }

    /// Enable statistics
    pub fn with_stats(mut self) -> Self {
        self.config.include_stats = true;
        self
    }

    /// Set vocabulary size for logits buffer allocation
    pub fn vocab_size(mut self, size: usize) -> Self {
        self.config.vocab_size = size;
        self
    }

    /// Set tokenizer for incremental text detokenization
    pub fn tokenizer(mut self, tokenizer: Arc<tokenizers::Tokenizer>) -> Self {
        self.tokenizer = Some(tokenizer);
        self
    }

    /// Build the streaming generator
    pub fn build(self) -> Result<StreamingGenerator> {
        let session = self.session.ok_or_else(|| {
            RullurError::InvalidRequest("Session must be provided".to_string())
        })?;

        let generator = StreamingGenerator::new(session, self.config);
        if let Some(tokenizer) = self.tokenizer {
            Ok(generator.with_tokenizer(tokenizer))
        } else {
            Ok(generator)
        }
    }
}

impl Default for StreamingGeneratorBuilder {
    fn default() -> Self {
        Self::new()
    }
}

/// Helper for consuming a stream and collecting all tokens
pub async fn collect_stream(mut rx: mpsc::Receiver<StreamToken>) -> Vec<StreamToken> {
    let mut tokens = Vec::new();
    while let Some(token) = rx.recv().await {
        let is_final = token.is_final;
        tokens.push(token);
        if is_final {
            break;
        }
    }
    tokens
}

/// Helper for printing stream tokens as they arrive
pub async fn print_stream(mut rx: mpsc::Receiver<StreamToken>) {
    while let Some(token) = rx.recv().await {
        if let Some(text) = &token.text {
            print!("{}", text);
        } else {
            print!("[{}]", token.token_id);
        }

        if let Some(stats) = &token.stats {
            if token.is_final {
                println!(
                    "\n[Stats: {:.2} tokens/sec, {:.2} ms/token]",
                    stats.tokens_per_second, stats.generation_time_ms
                );
            }
        }

        if token.is_final {
            println!();
            break;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_stream_config_default() {
        let config = StreamConfig::default();
        assert_eq!(config.max_tokens, 512);
        assert!(config.stop_tokens.contains(&2));
        assert!(config.include_stats);
    }

    #[test]
    fn test_stream_token_creation() {
        let token = StreamToken {
            token_id: 42,
            text: Some("hello".to_string()),
            position: 5,
            logprob: Some(-0.5),
            is_final: false,
            stats: None,
        };

        assert_eq!(token.token_id, 42);
        assert_eq!(token.text.as_ref().unwrap(), "hello");
        assert_eq!(token.position, 5);
        assert!(!token.is_final);
    }

    #[test]
    fn test_stream_status() {
        assert_eq!(StreamStatus::Generating, StreamStatus::Generating);
        assert_eq!(StreamStatus::Completed, StreamStatus::Completed);
        assert_eq!(StreamStatus::Cancelled, StreamStatus::Cancelled);
    }

    #[tokio::test]
    async fn test_streaming_builder() {
        let builder = StreamingGeneratorBuilder::new()
            .max_tokens(100)
            .stop_tokens(vec![1, 2, 3])
            .with_logprobs()
            .with_stats();

        // Can't build without session, should error
        assert!(builder.build().is_err());
    }

    #[tokio::test]
    async fn test_collect_stream() {
        let (tx, rx) = mpsc::channel(10);

        // Spawn task to send tokens
        tokio::spawn(async move {
            for i in 0..5 {
                let token = StreamToken {
                    token_id: i,
                    text: None,
                    position: i as usize,
                    logprob: None,
                    is_final: i == 4,
                    stats: None,
                };
                let _ = tx.send(token).await;
            }
        });

        let tokens = collect_stream(rx).await;
        assert_eq!(tokens.len(), 5);
        assert!(tokens.last().unwrap().is_final);
    }
}
