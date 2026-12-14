//! Text generation with autoregressive decoding

use crate::structured_generation::{ConstraintType, StructuredGenerator, Vocabulary};
use crate::{sample_token, InferenceSession, KVCache, LoRAManager, SamplingStrategy};
use rullur_core::{Result, RullurError};
use std::sync::Arc;

/// Configuration for text generation
#[derive(Debug, Clone)]
pub struct GenerationConfig {
    /// Maximum number of new tokens to generate
    pub max_new_tokens: usize,

    /// Maximum total sequence length
    pub max_seq_len: usize,

    /// Sampling strategy
    pub sampling_strategy: SamplingStrategy,

    /// Stop token IDs (e.g., EOS token)
    pub stop_token_ids: Vec<u32>,

    /// Whether to use KV cache (highly recommended for efficiency)
    pub use_kv_cache: bool,
}

impl Default for GenerationConfig {
    fn default() -> Self {
        Self {
            max_new_tokens: 50,
            max_seq_len: 2048,
            sampling_strategy: SamplingStrategy::Greedy,
            stop_token_ids: vec![2], // Common EOS token
            use_kv_cache: true,
        }
    }
}

/// Text generator for autoregressive generation
pub struct TextGenerator {
    session: Arc<InferenceSession>,
    config: GenerationConfig,
    kv_cache: Option<KVCache>,
    lora_manager: Option<LoRAManager>,
    constraint: Option<StructuredGenerator>,
}

impl TextGenerator {
    /// Create a new text generator
    pub fn new(session: Arc<InferenceSession>, config: GenerationConfig) -> Self {
        let kv_cache = if config.use_kv_cache {
            Some(KVCache::new(config.max_seq_len))
        } else {
            None
        };

        Self {
            session,
            config,
            kv_cache,
            lora_manager: None,
            constraint: None,
        }
    }

    /// Create a new text generator with LoRA support
    pub fn with_lora(
        session: Arc<InferenceSession>,
        config: GenerationConfig,
        lora_manager: LoRAManager,
    ) -> Self {
        let kv_cache = if config.use_kv_cache {
            Some(KVCache::new(config.max_seq_len))
        } else {
            None
        };

        Self {
            session,
            config,
            kv_cache,
            lora_manager: Some(lora_manager),
            constraint: None,
        }
    }

    /// Set the LoRA manager
    pub fn set_lora_manager(&mut self, manager: LoRAManager) {
        self.lora_manager = Some(manager);
    }

    /// Get the LoRA manager
    pub fn lora_manager(&self) -> Option<&LoRAManager> {
        self.lora_manager.as_ref()
    }

    /// Get mutable reference to LoRA manager
    pub fn lora_manager_mut(&mut self) -> Option<&mut LoRAManager> {
        self.lora_manager.as_mut()
    }

    /// Set a structured generation constraint
    pub fn set_constraint(&mut self, constraint: ConstraintType, vocab: Arc<Vocabulary>) {
        self.constraint = Some(StructuredGenerator::new(constraint, vocab));
    }

    /// Clear the structured generation constraint
    pub fn clear_constraint(&mut self) {
        self.constraint = None;
    }

    /// Get the current constraint generator
    pub fn constraint(&self) -> Option<&StructuredGenerator> {
        self.constraint.as_ref()
    }

    /// Generate text autoregressively
    ///
    /// Takes initial token IDs and generates new tokens one at a time.
    ///
    /// # Arguments
    /// * `input_token_ids` - Initial prompt tokens
    ///
    /// # Returns
    /// Complete sequence including prompt and generated tokens
    pub fn generate(&mut self, input_token_ids: &[u32]) -> Result<Vec<u32>> {
        if input_token_ids.is_empty() {
            return Err(RullurError::Backend("Empty input tokens".to_string()));
        }

        let mut generated_tokens = input_token_ids.to_vec();

        // Clear KV cache for new generation
        if let Some(ref mut cache) = self.kv_cache {
            cache.clear();
        }

        // Prefill phase: process prompt tokens (all at once or in chunks)
        // For simplicity, we'll process one token at a time
        // In production, you'd batch the prompt for efficiency

        // Track generated text for constraint validation
        let mut partial_text = String::new();

        // Generate new tokens autoregressively
        for _step in 0..self.config.max_new_tokens {
            // Check if we've hit max sequence length
            if generated_tokens.len() >= self.config.max_seq_len {
                break;
            }

            // Jump-forward decoding: if constraint allows exactly one token, emit it directly
            if let Some(ref constraint) = self.constraint {
                if let Some(jump_tokens) = constraint.jump_forward_decode(&partial_text, 16) {
                    for token_id in jump_tokens {
                        if let Some(token_str) = constraint.vocab().id_to_str(token_id) {
                            partial_text.push_str(token_str);
                        }
                        generated_tokens.push(token_id);
                        if generated_tokens.len() >= self.config.max_seq_len {
                            break;
                        }
                    }
                    // After jump-forward, check completion
                    if constraint.is_complete(&partial_text) {
                        break;
                    }
                    continue;
                }
            }

            // Get the last token to process
            let current_token = generated_tokens[generated_tokens.len() - 1];

            // Run inference for current token
            let mut logits = self.forward_step(current_token)?;

            // Apply constraint logit mask if present
            if let Some(ref constraint) = self.constraint {
                constraint.apply_logit_mask(&mut logits, &partial_text);
            }

            // Sample next token
            let next_token = sample_token(&logits, &self.config.sampling_strategy)?;

            // Check for stop tokens
            if self.config.stop_token_ids.contains(&(next_token as u32)) {
                break;
            }

            // Update partial text for next constraint check
            if let Some(ref constraint) = self.constraint {
                if let Some(token_str) = constraint.vocab().id_to_str(next_token as u32) {
                    partial_text.push_str(token_str);
                }
                // Check if constraint is satisfied
                if constraint.is_complete(&partial_text) {
                    generated_tokens.push(next_token as u32);
                    break;
                }
            }

            // Add to sequence
            generated_tokens.push(next_token as u32);
        }

        Ok(generated_tokens)
    }

    /// Single forward pass for one token
    ///
    /// If LoRA adapters are active, they will be applied during the inference.
    /// The LoRA application happens inside the executor when processing GEMM operations:
    /// 1. Standard GEMM: output = input @ W
    /// 2. LoRA application: for each active adapter, call adapter.apply(input, output, batch_size)
    ///
    /// This adds the LoRA delta: output += scaling * (input @ A @ B)
    fn forward_step(&mut self, token_id: u32) -> Result<Vec<f32>> {
        let token_bytes = token_id.to_le_bytes().to_vec();

        self.session.set_input(0, &token_bytes)?;

        self.session.run()?;

        let output_id = self.session.output_ids()[0];
        let output_size = {
            let graph = self.session.graph();
            let output_shape = graph
                .tensor_shapes
                .get(&output_id)
                .ok_or_else(|| RullurError::Backend("No output tensor shape found".to_string()))?;
            output_shape.size_bytes()
        };

        let mut output_bytes = vec![0u8; output_size];
        self.session.get_output(0, &mut output_bytes)?;

        let logits: Vec<f32> = output_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        Ok(logits)
    }

    /// Get the current KV cache (if enabled)
    pub fn kv_cache(&self) -> Option<&KVCache> {
        self.kv_cache.as_ref()
    }

    /// Get mutable reference to KV cache
    pub fn kv_cache_mut(&mut self) -> Option<&mut KVCache> {
        self.kv_cache.as_mut()
    }

    /// Clear the KV cache
    pub fn clear_cache(&mut self) {
        if let Some(ref mut cache) = self.kv_cache {
            cache.clear();
        }
    }

    /// Get generation statistics
    pub fn stats(&self) -> GenerationStats {
        GenerationStats {
            kv_cache_enabled: self.kv_cache.is_some(),
            kv_cache_memory: self
                .kv_cache
                .as_ref()
                .map(|c| c.memory_usage())
                .unwrap_or(0),
            kv_cache_seq_len: self.kv_cache.as_ref().map(|c| c.len()).unwrap_or(0),
        }
    }
}

/// Generation statistics
#[derive(Debug, Clone)]
pub struct GenerationStats {
    pub kv_cache_enabled: bool,
    pub kv_cache_memory: usize,
    pub kv_cache_seq_len: usize,
}

impl GenerationStats {
    /// Format memory usage as human-readable string
    pub fn format_memory(&self) -> String {
        let mb = self.kv_cache_memory as f64 / (1024.0 * 1024.0);
        format!("{:.2} MB", mb)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_generation_config_default() {
        let config = GenerationConfig::default();
        assert_eq!(config.max_new_tokens, 50);
        assert_eq!(config.max_seq_len, 2048);
        assert!(config.use_kv_cache);
        assert!(config.stop_token_ids.contains(&2));
    }

    #[test]
    fn test_generation_config_custom() {
        let config = GenerationConfig {
            max_new_tokens: 100,
            max_seq_len: 4096,
            sampling_strategy: SamplingStrategy::TopK {
                k: 50,
                temperature: 0.8,
            },
            stop_token_ids: vec![2, 3],
            use_kv_cache: false,
        };

        assert_eq!(config.max_new_tokens, 100);
        assert_eq!(config.max_seq_len, 4096);
        assert!(!config.use_kv_cache);
    }

    #[test]
    fn test_generation_stats_format_memory() {
        let stats = GenerationStats {
            kv_cache_enabled: true,
            kv_cache_memory: 1024 * 1024 * 5, // 5 MB
            kv_cache_seq_len: 100,
        };

        let formatted = stats.format_memory();
        assert!(formatted.contains("5.00"));
        assert!(formatted.contains("MB"));
    }
}
