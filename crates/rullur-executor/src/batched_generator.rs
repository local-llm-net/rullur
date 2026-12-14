//! Batched text generation for high throughput

use crate::{sample_token, Batch, ContinuousBatcher, InferenceSession, KVCache, SamplingStrategy};
use rullur_core::{Result, RullurError};
use std::collections::HashMap;
use std::sync::Arc;

/// Batched text generator for processing multiple sequences in parallel
pub struct BatchedTextGenerator {
    session: Arc<InferenceSession>,
    config: BatchGenerationConfig,
    kv_caches: HashMap<usize, KVCache>,
    batcher: ContinuousBatcher,
}

/// Configuration for batched generation
#[derive(Debug, Clone)]
pub struct BatchGenerationConfig {
    /// Maximum batch size
    pub max_batch_size: usize,

    /// Maximum sequence length
    pub max_seq_len: usize,

    /// Maximum number of new tokens per sequence
    pub max_new_tokens: usize,

    /// Sampling strategy
    pub sampling_strategy: SamplingStrategy,

    /// Stop token IDs
    pub stop_token_ids: Vec<u32>,

    /// Padding token ID
    pub pad_token_id: u32,

    /// Use KV cache for efficiency
    pub use_kv_cache: bool,
}

impl Default for BatchGenerationConfig {
    fn default() -> Self {
        Self {
            max_batch_size: 8,
            max_seq_len: 2048,
            max_new_tokens: 50,
            sampling_strategy: SamplingStrategy::Greedy,
            stop_token_ids: vec![2], // EOS
            pad_token_id: 0,
            use_kv_cache: true,
        }
    }
}

/// Result of a single sequence generation
#[derive(Debug, Clone)]
pub struct GenerationResult {
    /// Generated token IDs (including prompt)
    pub tokens: Vec<u32>,

    /// Number of tokens generated (not including prompt)
    pub num_generated: usize,

    /// Whether the sequence finished naturally (hit stop token)
    pub finished: bool,

    /// Reason for stopping
    pub stop_reason: StopReason,
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StopReason {
    /// Hit stop token (EOS)
    StopToken,

    /// Reached maximum length
    MaxLength,

    /// Still generating
    Generating,
}

impl BatchedTextGenerator {
    /// Create a new batched text generator
    pub fn new(session: Arc<InferenceSession>, config: BatchGenerationConfig) -> Self {
        let batcher = ContinuousBatcher::new(config.max_batch_size);

        Self {
            session,
            config,
            kv_caches: HashMap::new(),
            batcher,
        }
    }

    /// Add a new sequence to the generation queue
    pub fn add_sequence(&mut self, prompt_tokens: Vec<u32>) -> Result<usize> {
        if prompt_tokens.is_empty() {
            return Err(RullurError::Backend("Empty prompt tokens".to_string()));
        }

        let seq_id = self.batcher.add_sequence(prompt_tokens.clone())?;

        // Initialize KV cache for this sequence if enabled
        if self.config.use_kv_cache {
            self.kv_caches
                .insert(seq_id, KVCache::new(self.config.max_seq_len));
        }

        Ok(seq_id)
    }

    /// Generate one step for all active sequences
    pub fn generate_step(&mut self) -> Result<HashMap<usize, u32>> {
        if self.batcher.num_active() == 0 {
            return Ok(HashMap::new());
        }

        // Get current batch
        let batch = self.batcher.get_batch(self.config.pad_token_id)?;

        // Run inference on batch
        let logits_batch = self.forward_batch(&batch)?;

        // Sample next tokens for each sequence
        let mut next_tokens = HashMap::new();
        let mut finished_sequences = Vec::new();

        for (batch_idx, seq_len) in batch.sequence_lengths.iter().enumerate() {
            // Get logits for this sequence (last real token, not padding)
            let logits_start = batch_idx * batch.max_seq_len + seq_len - 1;
            let logits_end = logits_start + 1;
            let logits = &logits_batch[logits_start..logits_end];

            // Sample next token
            let next_token = sample_token(logits, &self.config.sampling_strategy)? as u32;

            // Check stop conditions
            let should_stop = self.config.stop_token_ids.contains(&next_token)
                || *seq_len >= self.config.max_seq_len;

            if should_stop {
                finished_sequences.push(batch_idx);
            } else {
                next_tokens.insert(batch_idx, next_token);
            }
        }

        // Append tokens to active sequences
        if !next_tokens.is_empty() {
            let tokens_vec: Vec<u32> = (0..batch.batch_size)
                .map(|i| {
                    next_tokens
                        .get(&i)
                        .copied()
                        .unwrap_or(self.config.pad_token_id)
                })
                .collect();
            self.batcher.append_tokens(&tokens_vec)?;
        }

        // Mark finished sequences
        for &idx in &finished_sequences {
            // We need to map batch index to sequence ID - simplified for now
            self.batcher.finish_sequence(idx);
        }

        Ok(next_tokens)
    }

    /// Generate tokens for all sequences until completion
    pub fn generate_all(&mut self) -> Result<HashMap<usize, GenerationResult>> {
        let mut results = HashMap::new();
        let initial_sequences: Vec<_> = (0..self.batcher.num_active()).collect();

        for _ in 0..self.config.max_new_tokens {
            // Generate one step
            let next_tokens = self.generate_step()?;

            if next_tokens.is_empty() {
                break; // All sequences finished
            }

            // Check if any sequence should stop
            // ... (implementation details)
        }

        // Collect results
        for seq_id in initial_sequences {
            // Build result for this sequence
            let result = GenerationResult {
                tokens: vec![], // Would get from batcher
                num_generated: 0,
                finished: true,
                stop_reason: StopReason::MaxLength,
            };
            results.insert(seq_id, result);
        }

        Ok(results)
    }

    /// Forward pass on a batch
    fn forward_batch(&self, batch: &Batch) -> Result<Vec<f32>> {
        // Flatten batch to [batch_size * max_seq_len] for inference
        let flattened_tokens = batch.flatten_token_ids();

        // Convert to bytes
        let token_bytes: Vec<u8> = flattened_tokens
            .iter()
            .flat_map(|&token| token.to_le_bytes())
            .collect();

        // Set input
        self.session.set_input(0, &token_bytes)?;

        // Run inference
        self.session.run()?;

        // Get output logits
        let vocab_size = 32000; // Should be configurable
        let output_size = batch.batch_size * batch.max_seq_len * vocab_size;
        let mut output_bytes = vec![0u8; output_size * 4];
        self.session.get_output(0, &mut output_bytes)?;

        // Convert bytes to f32
        let logits: Vec<f32> = output_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        Ok(logits)
    }

    /// Get statistics about current batching
    pub fn stats(&self) -> BatchStats {
        BatchStats {
            num_active: self.batcher.num_active(),
            max_batch_size: self.config.max_batch_size,
            batch_utilization: self.batcher.num_active() as f32 / self.config.max_batch_size as f32,
        }
    }

    /// Clear all KV caches
    pub fn clear_caches(&mut self) {
        self.kv_caches.clear();
    }
}

/// Statistics for batched generation
#[derive(Debug, Clone)]
pub struct BatchStats {
    /// Number of active sequences
    pub num_active: usize,

    /// Maximum batch size
    pub max_batch_size: usize,

    /// Batch utilization (0.0 to 1.0)
    pub batch_utilization: f32,
}

impl BatchStats {
    /// Format as human-readable string
    pub fn format(&self) -> String {
        format!(
            "Active: {}/{} ({:.1}% utilization)",
            self.num_active,
            self.max_batch_size,
            self.batch_utilization * 100.0
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_batch_generation_config() {
        let config = BatchGenerationConfig::default();
        assert_eq!(config.max_batch_size, 8);
        assert_eq!(config.max_seq_len, 2048);
        assert!(config.use_kv_cache);
    }

    #[test]
    fn test_stop_reason() {
        assert_eq!(StopReason::StopToken, StopReason::StopToken);
        assert_ne!(StopReason::StopToken, StopReason::MaxLength);
    }

    #[test]
    fn test_batch_stats_format() {
        let stats = BatchStats {
            num_active: 6,
            max_batch_size: 8,
            batch_utilization: 0.75,
        };

        let formatted = stats.format();
        assert!(formatted.contains("6/8"));
        assert!(formatted.contains("75.0%"));
    }
}
