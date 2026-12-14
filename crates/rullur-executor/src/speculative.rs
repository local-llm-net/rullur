//! Speculative decoding for faster autoregressive generation
//!
//! Speculative decoding accelerates generation by using a smaller "draft" model
//! to propose multiple tokens, which are then verified in parallel by the target model.
//! This can achieve 2-3x speedup while maintaining identical output distribution.
//!
//! Also includes N-gram cache speculation (draft-less) which caches recent token
//! sequences and reuses them as draft tokens without a separate draft model.

use crate::paged_attention::block_manager::RequestId;
use crate::{InferenceSession, KVCache, PagedKVCache, SamplingStrategy, ServableModel};
use ndarray::Array2;
use rullur_core::{Result, RullurError};
use std::collections::HashMap;
use std::sync::Arc;

/// Configuration for speculative decoding
#[derive(Clone)]
pub struct SpeculativeConfig {
    /// Number of tokens to speculate ahead (typically 4-8)
    pub n_speculate: usize,

    /// Draft model session (smaller/faster model)
    pub draft_session: Option<Arc<InferenceSession>>,

    /// Minimum acceptance rate before falling back to standard generation
    pub min_acceptance_rate: f32,

    /// Enable adaptive speculation (adjust n_speculate based on acceptance rate)
    pub adaptive: bool,

    /// Vocabulary size (for probability calculations)
    pub vocab_size: usize,

    /// Optional N-gram cache for draft-less speculation.
    /// When set and no draft model is available, uses n-gram matching
    /// to propose draft tokens.
    pub ngram_cache: Option<NgramCache>,
}

impl Default for SpeculativeConfig {
    fn default() -> Self {
        Self {
            n_speculate: 4,
            draft_session: None,
            min_acceptance_rate: 0.4,
            adaptive: true,
            vocab_size: 32000,
            ngram_cache: None,
        }
    }
}

/// Result of verifying draft tokens
#[derive(Debug)]
pub struct VerificationResult {
    /// Number of tokens accepted from draft
    pub n_accepted: usize,

    /// Resampled token (if rejection occurred)
    pub resampled_token: Option<u32>,

    /// Acceptance rate for this round
    pub acceptance_rate: f32,
}

/// Statistics for speculative decoding
#[derive(Debug, Clone)]
pub struct SpeculativeStats {
    /// Total tokens generated
    pub total_tokens: usize,

    /// Total tokens accepted from draft
    pub tokens_accepted: usize,

    /// Average acceptance rate
    pub avg_acceptance_rate: f32,

    /// Number of speculation rounds
    pub speculation_rounds: usize,

    /// Time spent in draft generation (ms)
    pub draft_time_ms: f64,

    /// Time spent in verification (ms)
    pub verification_time_ms: f64,

    /// Estimated speedup vs standard generation
    pub estimated_speedup: f32,
}

impl Default for SpeculativeStats {
    fn default() -> Self {
        Self {
            total_tokens: 0,
            tokens_accepted: 0,
            avg_acceptance_rate: 0.0,
            speculation_rounds: 0,
            draft_time_ms: 0.0,
            verification_time_ms: 0.0,
            estimated_speedup: 1.0,
        }
    }
}

impl SpeculativeStats {
    pub fn new() -> Self {
        Self::default()
    }

    /// Update stats with a new verification result
    pub fn update(&mut self, result: &VerificationResult, draft_time: f64, verify_time: f64) {
        self.tokens_accepted += result.n_accepted;
        self.speculation_rounds += 1;
        self.draft_time_ms += draft_time;
        self.verification_time_ms += verify_time;

        // Update average acceptance rate (exponential moving average)
        let alpha = 0.1;
        self.avg_acceptance_rate =
            alpha * result.acceptance_rate + (1.0 - alpha) * self.avg_acceptance_rate;
    }

    /// Compute estimated speedup
    pub fn compute_speedup(&mut self, t_draft_per_token: f32, t_target_per_token: f32) {
        if self.speculation_rounds == 0 {
            self.estimated_speedup = 1.0;
            return;
        }

        let avg_accepted = self.tokens_accepted as f32 / self.speculation_rounds as f32;
        let n_spec = 4.0; // Assume 4 tokens per speculation

        // Speedup formula: (accepted_per_round * t_target) / (n_spec * t_draft + t_target)
        if avg_accepted > 0.0 {
            self.estimated_speedup = (avg_accepted * t_target_per_token)
                / (n_spec * t_draft_per_token + t_target_per_token);
        }
    }
}

/// Speculative text generator
pub struct SpeculativeGenerator {
    /// Target model session
    target_session: Arc<InferenceSession>,

    /// Draft model session (optional, for testing can be None)
    draft_session: Option<Arc<InferenceSession>>,

    /// Configuration
    config: SpeculativeConfig,

    /// Statistics
    stats: SpeculativeStats,

    /// KV cache for target model
    target_cache: Option<KVCache>,

    /// KV cache for draft model
    draft_cache: Option<KVCache>,
}

impl SpeculativeGenerator {
    /// Create a new speculative generator
    pub fn new(
        target_session: Arc<InferenceSession>,
        config: SpeculativeConfig,
        max_seq_len: usize,
    ) -> Self {
        let draft_session = config.draft_session.clone();

        Self {
            target_session,
            draft_session,
            config,
            stats: SpeculativeStats::new(),
            target_cache: Some(KVCache::new(max_seq_len)),
            draft_cache: Some(KVCache::new(max_seq_len)),
        }
    }

    /// Generate with speculative decoding
    pub fn generate(
        &mut self,
        prompt: &[u32],
        max_new_tokens: usize,
        sampling_strategy: &SamplingStrategy,
        stop_tokens: &[u32],
    ) -> Result<Vec<u32>> {
        if prompt.is_empty() {
            return Err(RullurError::Backend("Empty prompt".to_string()));
        }

        let mut tokens = prompt.to_vec();

        // Clear caches
        if let Some(ref mut cache) = self.target_cache {
            cache.clear();
        }
        if let Some(ref mut cache) = self.draft_cache {
            cache.clear();
        }

        let mut generated = 0;

        while generated < max_new_tokens {
            // Check if we should use speculation or fall back
            if self.should_use_speculation() {
                // Speculative decoding round
                let n_spec = self.get_speculation_count();

                let result =
                    self.speculative_round(&tokens, n_spec, sampling_strategy, stop_tokens)?;

                // Add accepted tokens
                tokens.extend_from_slice(&result.accepted_tokens);
                generated += result.accepted_tokens.len();

                // Check for stop token
                if result
                    .accepted_tokens
                    .iter()
                    .any(|t| stop_tokens.contains(t))
                {
                    break;
                }
            } else {
                // Fallback to standard generation for one token
                let token = self.generate_one_standard(&tokens, sampling_strategy)?;
                tokens.push(token);
                generated += 1;

                if stop_tokens.contains(&token) {
                    break;
                }
            }
        }

        Ok(tokens)
    }

    /// Generate with speculative decoding using ServableModel and PagedKVCache.
    ///
    /// This is the new integration path for the serving engine. The existing
    /// `generate()` method is kept for backward compatibility with raw
    /// InferenceSession usage.
    ///
    /// # Note
    /// This method assumes the caller has already allocated the KV caches and
    /// block tables. For production serving, use `ServingEngine::step()` which
    /// manages block allocation internally.
    #[allow(clippy::too_many_arguments)]
    pub fn generate_with_servable_model(
        &mut self,
        target: &dyn ServableModel,
        draft: Option<&dyn ServableModel>,
        prompt: &[u32],
        max_new_tokens: usize,
        sampling_strategy: &SamplingStrategy,
        stop_tokens: &[u32],
        target_kv_cache: &PagedKVCache,
        draft_kv_cache: Option<&PagedKVCache>,
    ) -> Result<Vec<u32>> {
        let draft_model = match draft {
            Some(d) => d,
            None => {
                return Err(RullurError::Backend(
                    "Draft model required for speculative decoding".to_string(),
                ))
            }
        };
        let draft_cache = match draft_kv_cache {
            Some(c) => c,
            None => {
                return Err(RullurError::Backend(
                    "Draft KV cache required for speculative decoding".to_string(),
                ))
            }
        };

        let temperature = match sampling_strategy {
            SamplingStrategy::TopP { temperature, .. } => *temperature,
            SamplingStrategy::TopK { temperature, .. } => *temperature,
            _ => 1.0,
        };
        let n_speculate = self.config.n_speculate;
        let request_id = RequestId(0);

        let mut tokens = prompt.to_vec();
        let mut generated = 0;

        while generated < max_new_tokens {
            if tokens.is_empty() {
                break;
            }

            // Generate draft tokens
            let mut draft_tokens = Vec::with_capacity(n_speculate);
            let mut draft_probs = Vec::with_capacity(n_speculate);
            let mut draft_seq = tokens.clone();

            // Prefill draft model
            if !draft_seq.is_empty() {
                let positions: Vec<u32> = (0..draft_seq.len()).map(|p| p as u32).collect();
                let input = Array2::from_shape_vec((1, draft_seq.len()), draft_seq.clone())
                    .map_err(|e| {
                        RullurError::Backend(format!("Draft prefill shape error: {}", e))
                    })?;
                let pos = Array2::from_shape_vec((1, positions.len()), positions).map_err(|e| {
                    RullurError::Backend(format!("Draft prefill positions error: {}", e))
                })?;
                let _ = draft_model.forward(
                    &input,
                    &pos,
                    draft_cache,
                    &[Vec::new()],
                    &[draft_seq.len()],
                    &[request_id],
                );
            }

            // Autoregressive draft generation
            for _ in 0..n_speculate {
                let last_token = *draft_seq.last().unwrap_or(&0);
                let position = draft_seq.len() as u32;
                let input = Array2::from_shape_vec((1, 1), vec![last_token])
                    .map_err(|e| RullurError::Backend(format!("Draft input shape error: {}", e)))?;
                let pos = Array2::from_shape_vec((1, 1), vec![position]).map_err(|e| {
                    RullurError::Backend(format!("Draft positions shape error: {}", e))
                })?;

                let logits = draft_model.forward(
                    &input,
                    &pos,
                    draft_cache,
                    &[Vec::new()],
                    &[draft_seq.len()],
                    &[request_id],
                );
                let logits_vec = match logits {
                    Ok(l) => l.row(0).to_vec(),
                    Err(_) => break,
                };
                let probs = apply_temperature_softmax(&logits_vec, temperature.max(0.01));
                let token = sample_categorical(&probs) as u32;
                draft_tokens.push(token);
                draft_probs.push(probs);
                draft_seq.push(token);
            }

            if draft_tokens.is_empty() {
                // Fallback to standard generation
                let last_token = *tokens.last().unwrap_or(&0);
                let position = tokens.len() as u32;
                let input = Array2::from_shape_vec((1, 1), vec![last_token]).map_err(|e| {
                    RullurError::Backend(format!("Target input shape error: {}", e))
                })?;
                let pos = Array2::from_shape_vec((1, 1), vec![position]).map_err(|e| {
                    RullurError::Backend(format!("Target positions shape error: {}", e))
                })?;
                let logits = target.forward(
                    &input,
                    &pos,
                    target_kv_cache,
                    &[Vec::new()],
                    &[tokens.len()],
                    &[request_id],
                )?;
                let logits_vec = logits.row(0).to_vec();
                let probs = apply_temperature_softmax(&logits_vec, temperature.max(0.01));
                let token = sample_categorical(&probs) as u32;
                tokens.push(token);
                generated += 1;
                if stop_tokens.contains(&token) {
                    break;
                }
                continue;
            }

            // Verify draft tokens with target model
            let mut accepted = Vec::new();
            for (i, &draft_token) in draft_tokens.iter().enumerate() {
                let input_token = if accepted.is_empty() {
                    *tokens.last().unwrap_or(&0)
                } else {
                    accepted.last().copied().unwrap_or(0)
                };
                let position = (tokens.len() + accepted.len()) as u32;
                let input = Array2::from_shape_vec((1, 1), vec![input_token]).map_err(|e| {
                    RullurError::Backend(format!("Verify input shape error: {}", e))
                })?;
                let pos = Array2::from_shape_vec((1, 1), vec![position]).map_err(|e| {
                    RullurError::Backend(format!("Verify positions shape error: {}", e))
                })?;

                let logits = target.forward(
                    &input,
                    &pos,
                    target_kv_cache,
                    &[Vec::new()],
                    &[tokens.len() + accepted.len()],
                    &[request_id],
                );
                let logits_vec = match logits {
                    Ok(l) => l.row(0).to_vec(),
                    Err(_) => break,
                };
                let target_probs = apply_temperature_softmax(&logits_vec, 1.0);
                let draft_prob = draft_probs[i][draft_token as usize];
                let target_prob = target_probs[draft_token as usize];
                let acceptance_prob = (target_prob / draft_prob.max(1e-10)).min(1.0);

                if rand::random::<f32>() < acceptance_prob {
                    accepted.push(draft_token);
                } else {
                    let mut adjusted_probs = vec![0.0; target_probs.len()];
                    let mut sum = 0.0;
                    for j in 0..target_probs.len() {
                        adjusted_probs[j] = (target_probs[j] - draft_probs[i][j]).max(0.0);
                        sum += adjusted_probs[j];
                    }
                    let resampled = if sum > 0.0 {
                        for p in adjusted_probs.iter_mut() {
                            *p /= sum;
                        }
                        sample_categorical(&adjusted_probs) as u32
                    } else {
                        sample_categorical(&target_probs) as u32
                    };
                    accepted.push(resampled);
                    break;
                }
            }

            // Bonus token if all accepted
            if accepted.len() == draft_tokens.len() {
                let last_token = *accepted.last().unwrap_or(&0);
                let position = (tokens.len() + accepted.len() - 1) as u32;
                let input = Array2::from_shape_vec((1, 1), vec![last_token])
                    .map_err(|e| RullurError::Backend(format!("Bonus input shape error: {}", e)))?;
                let pos = Array2::from_shape_vec((1, 1), vec![position]).map_err(|e| {
                    RullurError::Backend(format!("Bonus positions shape error: {}", e))
                })?;

                if let Ok(logits) = target.forward(
                    &input,
                    &pos,
                    target_kv_cache,
                    &[Vec::new()],
                    &[tokens.len() + accepted.len()],
                    &[request_id],
                ) {
                    let logits_vec = logits.row(0).to_vec();
                    let bonus_probs = apply_temperature_softmax(&logits_vec, temperature.max(0.01));
                    let bonus_token = sample_categorical(&bonus_probs) as u32;
                    accepted.push(bonus_token);
                }
            }

            tokens.extend_from_slice(&accepted);
            generated += accepted.len();

            if accepted.iter().any(|t| stop_tokens.contains(t)) {
                break;
            }
        }

        Ok(tokens)
    }

    /// Single speculation round
    fn speculative_round(
        &mut self,
        context: &[u32],
        n_speculate: usize,
        sampling_strategy: &SamplingStrategy,
        stop_tokens: &[u32],
    ) -> Result<SpeculativeRoundResult> {
        // Step 1: Draft model generates K tokens
        let start_draft = std::time::Instant::now();
        let draft_result = self.generate_draft_tokens(context, n_speculate, sampling_strategy)?;
        let draft_time = start_draft.elapsed().as_secs_f64() * 1000.0;

        // Step 2: Target model verifies all draft tokens in parallel
        let start_verify = std::time::Instant::now();
        let verification = self.verify_draft_tokens(
            context,
            &draft_result.tokens,
            &draft_result.probs,
            sampling_strategy,
        )?;
        let verify_time = start_verify.elapsed().as_secs_f64() * 1000.0;

        // Update stats
        self.stats.update(&verification, draft_time, verify_time);

        // Build result
        let mut accepted_tokens = Vec::new();

        // Add accepted draft tokens
        for &token in &draft_result.tokens[..verification.n_accepted] {
            accepted_tokens.push(token);

            // Check for stop token
            if stop_tokens.contains(&token) {
                break;
            }
        }

        // If rejected, add resampled token
        if let Some(token) = verification.resampled_token {
            accepted_tokens.push(token);
        }

        // If all accepted, generate one more token from target
        if verification.n_accepted == n_speculate && verification.resampled_token.is_none() {
            let bonus_token = self.generate_one_target(
                &[context, &draft_result.tokens].concat(),
                sampling_strategy,
            )?;
            accepted_tokens.push(bonus_token);
        }

        Ok(SpeculativeRoundResult {
            accepted_tokens,
            _acceptance_rate: verification.acceptance_rate,
        })
    }

    /// Generate draft tokens (fast, lower quality)
    fn generate_draft_tokens(
        &mut self,
        context: &[u32],
        n_tokens: usize,
        sampling_strategy: &SamplingStrategy,
    ) -> Result<DraftResult> {
        // Try N-gram cache first if no draft model is available
        if self.draft_session.is_none() {
            if let Some(ref cache) = self.config.ngram_cache {
                let draft = cache.lookup(context, n_tokens);
                if !draft.is_empty() {
                    let probs: Vec<Vec<f32>> = draft
                        .iter()
                        .map(|t| {
                            let mut dist = vec![0.0f32; self.config.vocab_size];
                            if (*t as usize) < dist.len() {
                                dist[*t as usize] = 1.0;
                            }
                            dist
                        })
                        .collect();
                    return Ok(DraftResult {
                        tokens: draft,
                        probs,
                    });
                }
            }

            // Fallback: generate placeholder tokens if no draft model or cache miss
            let mut tokens = Vec::new();
            let mut probs = Vec::new();
            for _ in 0..n_tokens {
                let token = ((context.len() + tokens.len()) % 1000) as u32;
                tokens.push(token);
                let prob_dist = vec![1.0 / self.config.vocab_size as f32; self.config.vocab_size];
                probs.push(prob_dist);
            }
            return Ok(DraftResult { tokens, probs });
        }

        let _draft_session = self.draft_session.as_ref().unwrap();

        let mut tokens = Vec::new();
        let mut probs = Vec::new();
        let mut current_context = context.to_vec();

        // Generate n_tokens autoregressively using draft model
        for _ in 0..n_tokens {
            let last_token = *current_context.last().unwrap();

            // Run draft model inference
            let logits = self.forward_step_draft(last_token)?;

            // Apply temperature and softmax
            let temperature = match sampling_strategy {
                SamplingStrategy::TopP { temperature, .. } => *temperature,
                SamplingStrategy::TopK { temperature, .. } => *temperature,
                _ => 1.0,
            };
            let prob_dist = apply_temperature_softmax(&logits, temperature);

            // Sample token
            let token_idx = sample_categorical(&prob_dist);
            let token = token_idx as u32;

            tokens.push(token);
            probs.push(prob_dist);
            current_context.push(token);
        }

        Ok(DraftResult { tokens, probs })
    }

    /// Verify draft tokens using target model
    fn verify_draft_tokens(
        &mut self,
        context: &[u32],
        draft_tokens: &[u32],
        draft_probs: &[Vec<f32>],
        _sampling_strategy: &SamplingStrategy,
    ) -> Result<VerificationResult> {
        let mut n_accepted = 0;
        let mut resampled_token = None;

        // Build full sequence: context + all draft tokens
        let mut full_sequence = context.to_vec();
        full_sequence.extend_from_slice(draft_tokens);

        // Verify each draft token using target model
        for (i, &draft_token) in draft_tokens.iter().enumerate() {
            let input_token = if i == 0 {
                *context.last().unwrap()
            } else {
                draft_tokens[i - 1]
            };

            // Run target model to get logits
            let target_logits = self.forward_step_target(input_token)?;
            let target_probs = apply_temperature_softmax(&target_logits, 1.0);

            // Get probabilities for the draft token
            let draft_prob = draft_probs[i][draft_token as usize];
            let target_prob = target_probs[draft_token as usize];

            // Acceptance test: accept with probability min(1, target_prob / draft_prob)
            let acceptance_prob = (target_prob / draft_prob.max(1e-10)).min(1.0);

            if rand::random::<f32>() < acceptance_prob {
                // Accept this token
                n_accepted += 1;
            } else {
                // Reject: resample from adjusted distribution
                // Adjusted distribution: max(0, target_prob - draft_prob) / normalization
                let mut adjusted_probs = vec![0.0; target_probs.len()];
                let mut sum = 0.0;

                for j in 0..target_probs.len() {
                    adjusted_probs[j] = (target_probs[j] - draft_probs[i][j]).max(0.0);
                    sum += adjusted_probs[j];
                }

                // Normalize
                if sum > 0.0 {
                    for prob in adjusted_probs.iter_mut() {
                        *prob /= sum;
                    }
                    resampled_token = Some(sample_categorical(&adjusted_probs) as u32);
                } else {
                    // Fallback: sample from target distribution
                    resampled_token = Some(sample_categorical(&target_probs) as u32);
                }
                break;
            }
        }

        let acceptance_rate = n_accepted as f32 / draft_tokens.len() as f32;

        Ok(VerificationResult {
            n_accepted,
            resampled_token,
            acceptance_rate,
        })
    }

    /// Generate one token from target model (standard generation)
    fn generate_one_standard(
        &mut self,
        context: &[u32],
        sampling_strategy: &SamplingStrategy,
    ) -> Result<u32> {
        let last_token = *context.last().unwrap();
        let logits = self.forward_step_target(last_token)?;

        // Apply temperature and sample
        let temperature = match sampling_strategy {
            SamplingStrategy::TopP { temperature, .. } => *temperature,
            SamplingStrategy::TopK { temperature, .. } => *temperature,
            _ => 1.0,
        };
        let probs = apply_temperature_softmax(&logits, temperature);
        Ok(sample_categorical(&probs) as u32)
    }

    /// Generate one token from target model
    fn generate_one_target(
        &mut self,
        context: &[u32],
        sampling_strategy: &SamplingStrategy,
    ) -> Result<u32> {
        self.generate_one_standard(context, sampling_strategy)
    }

    /// Run target model forward pass for one token
    fn forward_step_target(&self, token_id: u32) -> Result<Vec<f32>> {
        // Convert token ID to bytes for session input
        let token_bytes = token_id.to_le_bytes().to_vec();

        // Set token as input
        self.target_session.set_input(0, &token_bytes)?;

        // Run inference
        self.target_session.run()?;

        // Get output logits
        let vocab_size = self.config.vocab_size;
        let mut output_bytes = vec![0u8; vocab_size * 4]; // f32 = 4 bytes
        self.target_session.get_output(0, &mut output_bytes)?;

        // Convert bytes to f32 logits
        let logits: Vec<f32> = output_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        Ok(logits)
    }

    /// Run draft model forward pass for one token
    fn forward_step_draft(&self, token_id: u32) -> Result<Vec<f32>> {
        let draft_session = self
            .draft_session
            .as_ref()
            .ok_or_else(|| RullurError::InvalidRequest("No draft session available".to_string()))?;

        // Convert token ID to bytes for session input
        let token_bytes = token_id.to_le_bytes().to_vec();

        // Set token as input
        draft_session.set_input(0, &token_bytes)?;

        // Run inference
        draft_session.run()?;

        // Get output logits
        let vocab_size = self.config.vocab_size;
        let mut output_bytes = vec![0u8; vocab_size * 4]; // f32 = 4 bytes
        draft_session.get_output(0, &mut output_bytes)?;

        // Convert bytes to f32 logits
        let logits: Vec<f32> = output_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        Ok(logits)
    }

    /// Check if we should use speculation
    fn should_use_speculation(&self) -> bool {
        if self.draft_session.is_none() {
            return false;
        }

        // If acceptance rate is too low, fall back to standard
        if self.stats.speculation_rounds > 10
            && self.stats.avg_acceptance_rate < self.config.min_acceptance_rate
        {
            return false;
        }

        true
    }

    /// Get number of tokens to speculate
    fn get_speculation_count(&self) -> usize {
        if !self.config.adaptive {
            return self.config.n_speculate;
        }

        // Adaptive: adjust based on acceptance rate
        if self.stats.avg_acceptance_rate > 0.7 {
            (self.config.n_speculate + 2).min(8)
        } else if self.stats.avg_acceptance_rate < 0.5 {
            (self.config.n_speculate.saturating_sub(1)).max(2)
        } else {
            self.config.n_speculate
        }
    }

    /// Get current statistics
    pub fn stats(&self) -> &SpeculativeStats {
        &self.stats
    }
}

/// Result from draft model generation
struct DraftResult {
    tokens: Vec<u32>,
    probs: Vec<Vec<f32>>, // Probability distribution for each token
}

/// Result from a speculation round
struct SpeculativeRoundResult {
    accepted_tokens: Vec<u32>,
    _acceptance_rate: f32,
}

/// N-gram cache for draft-less speculative decoding.
///
/// Caches recently observed token n-grams and their continuations.
/// During decode, if the current suffix matches a cached n-gram,
/// the cached continuation is proposed as draft tokens.
/// This avoids the need for a separate draft model.
#[derive(Clone)]
pub struct NgramCache {
    /// n-gram size (e.g., 3 for trigrams)
    n: usize,
    /// Maximum number of n-grams to store
    capacity: usize,
    /// Map from n-gram sequence to most frequent next token
    cache: HashMap<Vec<u32>, (u32, usize)>,
    /// Total number of entries added (for eviction)
    total_added: usize,
}

impl NgramCache {
    /// Create a new N-gram cache.
    ///
    /// # Arguments
    /// * `n` - Size of n-grams (must be >= 1)
    /// * `capacity` - Maximum number of n-grams to cache
    pub fn new(n: usize, capacity: usize) -> Self {
        assert!(n >= 1, "n-gram size must be at least 1");
        Self {
            n,
            capacity,
            cache: HashMap::new(),
            total_added: 0,
        }
    }

    /// Update the cache with a new token sequence.
    pub fn update(&mut self, tokens: &[u32]) {
        if tokens.len() <= self.n {
            return;
        }
        for i in 0..=(tokens.len() - self.n - 1) {
            let ngram = tokens[i..i + self.n].to_vec();
            let next = tokens[i + self.n];

            // Simple eviction: clear cache when full
            if self.cache.len() >= self.capacity {
                self.cache.clear();
            }

            let entry = self.cache.entry(ngram).or_insert((next, 0));
            if entry.0 == next {
                entry.1 += 1;
            } else if entry.1 == 0 {
                entry.0 = next;
                entry.1 = 1;
            }
            self.total_added += 1;
        }
    }

    /// Look up the current suffix in the cache and return draft tokens.
    ///
    /// Proposes up to `max_draft` continuation tokens by following cached n-grams.
    pub fn lookup(&self, tokens: &[u32], max_draft: usize) -> Vec<u32> {
        if tokens.len() < self.n {
            return Vec::new();
        }
        let mut draft = Vec::new();
        let mut current = tokens.to_vec();
        while draft.len() < max_draft {
            let suffix = current[current.len().saturating_sub(self.n)..].to_vec();
            match self.cache.get(&suffix) {
                Some(&(next, _)) => {
                    draft.push(next);
                    current.push(next);
                }
                None => break,
            }
        }
        draft
    }

    /// Get cache statistics.
    pub fn stats(&self) -> (usize, usize) {
        (self.cache.len(), self.total_added)
    }
}

/// Helper: Apply temperature and softmax to logits
pub fn apply_temperature_softmax(logits: &[f32], temperature: f32) -> Vec<f32> {
    let max_logit = logits.iter().copied().fold(f32::NEG_INFINITY, f32::max);

    let exp_logits: Vec<f32> = logits
        .iter()
        .map(|&l| ((l - max_logit) / temperature).exp())
        .collect();

    let sum: f32 = exp_logits.iter().sum();

    exp_logits.iter().map(|&e| e / sum).collect()
}

/// Helper: Sample from categorical distribution
pub fn sample_categorical(probs: &[f32]) -> usize {
    let u: f32 = rand::random();
    let mut cumsum = 0.0;

    for (i, &p) in probs.iter().enumerate() {
        cumsum += p;
        if u < cumsum {
            return i;
        }
    }

    probs.len() - 1
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_speculative_config_default() {
        let config = SpeculativeConfig::default();
        assert_eq!(config.n_speculate, 4);
        assert_eq!(config.min_acceptance_rate, 0.4);
        assert!(config.adaptive);
    }

    #[test]
    fn test_speculative_stats() {
        let mut stats = SpeculativeStats::new();

        let result = VerificationResult {
            n_accepted: 3,
            resampled_token: None,
            acceptance_rate: 0.75,
        };

        stats.update(&result, 10.0, 50.0);

        assert_eq!(stats.tokens_accepted, 3);
        assert_eq!(stats.speculation_rounds, 1);
        assert!(stats.avg_acceptance_rate > 0.0);
    }

    #[test]
    fn test_apply_temperature_softmax() {
        let logits = vec![1.0, 2.0, 3.0, 4.0];
        let probs = apply_temperature_softmax(&logits, 1.0);

        // Check probabilities sum to 1
        let sum: f32 = probs.iter().sum();
        assert!((sum - 1.0).abs() < 1e-5);

        // Check probabilities are positive
        assert!(probs.iter().all(|&p| p > 0.0));

        // Check monotonic (higher logit = higher prob)
        assert!(probs[3] > probs[2]);
        assert!(probs[2] > probs[1]);
        assert!(probs[1] > probs[0]);
    }

    #[test]
    fn test_sample_categorical() {
        let probs = vec![0.1, 0.2, 0.3, 0.4];

        // Sample many times and check distribution
        let mut counts = vec![0; 4];
        for _ in 0..10000 {
            let idx = sample_categorical(&probs);
            counts[idx] += 1;
        }

        // Check rough distribution (with tolerance)
        for (i, &count) in counts.iter().enumerate() {
            let expected = probs[i] * 10000.0;
            let actual = count as f32;
            assert!((actual - expected).abs() < 500.0); // 5% tolerance
        }
    }

    #[test]
    fn test_ngram_cache_update_and_lookup() {
        let mut cache = NgramCache::new(3, 100);

        let tokens = vec![1u32, 2, 3, 4, 1, 2, 3, 5];
        cache.update(&tokens);

        // Unique n-grams: [1,2,3]->4 (freq 1), [2,3,4]->1,
        // [3,4,1]->2, [4,1,2]->3. [1,2,3] seen again with next=5 is ignored
        // because the existing entry already has freq > 0.
        assert_eq!(cache.cache.len(), 4);

        // Lookup with suffix [1,2,3] should propose 4 (first write wins)
        let draft = cache.lookup(&vec![0, 1, 2, 3], 2);
        assert!(!draft.is_empty());
        assert_eq!(draft[0], 4);
    }

    #[test]
    fn test_ngram_cache_lookup_chain() {
        let mut cache = NgramCache::new(2, 100);

        // Build a chain: 1->2->3->4->5
        let tokens = vec![1u32, 2, 3, 4, 5];
        cache.update(&tokens);

        // Lookup from [1,2] should propose 3, then from [2,3] propose 4, then [3,4] propose 5
        let draft = cache.lookup(&vec![1, 2], 3);
        assert_eq!(draft, vec![3, 4, 5]);
    }

    #[test]
    fn test_ngram_cache_eviction() {
        let mut cache = NgramCache::new(1, 2);

        cache.update(&vec![1u32, 2, 3]);
        assert_eq!(cache.cache.len(), 2); // [1]->2, [2]->3

        cache.update(&vec![4u32, 5]);
        // Cache should have been cleared and then added [4]->5
        assert_eq!(cache.cache.len(), 1);
    }

    #[test]
    fn test_ngram_cache_lookup_short_context() {
        let cache = NgramCache::new(3, 100);
        // tokens shorter than n should return empty
        let draft = cache.lookup(&vec![1, 2], 2);
        assert!(draft.is_empty());
    }

    #[test]
    fn test_ngram_cache_stats() {
        let mut cache = NgramCache::new(2, 100);
        cache.update(&vec![1u32, 2, 3]);
        let (entries, added) = cache.stats();
        assert_eq!(entries, 1);
        assert_eq!(added, 1);
    }
}
