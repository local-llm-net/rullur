//! Serving engine sub-module — split out of the original `serving_engine.rs`.
//!
//! Each sub-file adds an `impl<M: ServableModel> ServingEngine<M>` block.

#![allow(unused_imports)]

use crate::disaggregated::{
    deserialize_kv_blocks, serialize_kv_blocks, DisaggregatedConfig, KvTransferConnector, NodeRole,
};
use crate::lora::{LoRAAdapter, LoRAManager};
use crate::paged_attention::block_manager::RequestId;
use crate::paged_attention::radix_cache::{RadixCache, RadixStats};
use crate::paged_attention::{
    BlockAllocator, CacheConfig, ChunkConfig, ChunkedPrefillScheduler, ContinuousBatcher,
    PagedKVCache, Request,
};
use crate::sampling::{sample_token, SamplingStrategy};
use crate::speculative::{apply_temperature_softmax, sample_categorical};
use crate::structured_generation::{ConstraintType, StructuredGenerator, Vocabulary};
use ndarray::Array2;
use parking_lot::Mutex;
use rullur_core::quantization_turboquant::TurboQuantConfig;
use rullur_core::{DataType, Result, RullurError};
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer as HfTokenizer;

use super::{
    compute_logprob, DraftRequestState, GenerationOutput, GenerationParams, InternalRequest,
    ServableModel, ServingEngine, StopReason, StreamToken,
};

impl<M: ServableModel> ServingEngine<M> {
    /// Run speculative decoding for a single decode request.
    ///
    /// Generates `n_speculate` draft tokens using the draft model, then verifies
    /// them with the target model using rejection sampling. Accepted tokens are
    /// committed to the target KV cache and returned as stream tokens.
    ///
    /// Falls back to a single standard decode step if the draft model is unavailable
    /// or draft generation fails.
    pub(super) fn speculative_decode(
        &self,
        request_id: RequestId,
        request: &Request,
        eos_tokens: &[u32],
    ) -> Result<Vec<StreamToken>> {
        let draft_model = match self.draft_model.as_ref() {
            Some(m) => m,
            None => return self.standard_decode_step(request_id, request, eos_tokens),
        };
        let draft_kv_cache = match self.draft_kv_cache.as_ref() {
            Some(c) => c,
            None => return self.standard_decode_step(request_id, request, eos_tokens),
        };
        let draft_allocator = match self.draft_block_allocator.as_ref() {
            Some(a) => a,
            None => return self.standard_decode_step(request_id, request, eos_tokens),
        };

        let n_speculate = self.config.n_speculate.max(1);
        let temperature = request.temperature;

        // Build full current sequence (prompt + generated)
        let gen_tokens = self
            .batcher
            .get_generated_tokens(request_id)
            .unwrap_or_default();
        let mut full_sequence: Vec<u32> = request.prompt_tokens.clone();
        full_sequence.extend_from_slice(&gen_tokens);

        // Allocate draft blocks and cache for this request
        let draft_seq_len = full_sequence.len() + n_speculate + 1;
        if let Err(e) = draft_allocator.allocate(request_id, draft_seq_len) {
            tracing::warn!(
                "Draft block allocation failed for request {:?}: {}. Falling back.",
                request_id,
                e
            );
            return self.standard_decode_step(request_id, request, eos_tokens);
        }
        if let Err(e) = draft_kv_cache.allocate(request_id, draft_seq_len) {
            tracing::warn!(
                "Draft KV cache allocation failed for request {:?}: {}. Falling back.",
                request_id,
                e
            );
            let _ = draft_allocator.free(request_id);
            return self.standard_decode_step(request_id, request, eos_tokens);
        }

        let draft_block_table = draft_allocator
            .get_block_table(request_id)
            .unwrap_or_default()
            .iter()
            .map(|b| b.0)
            .collect::<Vec<_>>();

        // Prefill draft model with the full current sequence
        if !full_sequence.is_empty() {
            let positions: Vec<u32> = (0..full_sequence.len()).map(|p| p as u32).collect();
            let input_array =
                match Array2::from_shape_vec((1, full_sequence.len()), full_sequence.clone()) {
                    Ok(a) => a,
                    Err(e) => {
                        tracing::warn!("Failed to build draft prefill array: {}. Falling back.", e);
                        let _ = draft_kv_cache.free(request_id);
                        let _ = draft_allocator.free(request_id);
                        return self.standard_decode_step(request_id, request, eos_tokens);
                    }
                };
            let position_array = match Array2::from_shape_vec((1, positions.len()), positions) {
                Ok(a) => a,
                Err(e) => {
                    tracing::warn!(
                        "Failed to build draft prefill positions: {}. Falling back.",
                        e
                    );
                    let _ = draft_kv_cache.free(request_id);
                    let _ = draft_allocator.free(request_id);
                    return self.standard_decode_step(request_id, request, eos_tokens);
                }
            };

            if let Err(e) = draft_model.forward(
                &input_array,
                &position_array,
                draft_kv_cache,
                std::slice::from_ref(&draft_block_table),
                &[full_sequence.len()],
                &[request_id],
            ) {
                tracing::warn!(
                    "Draft model prefill failed for request {:?}: {}. Falling back.",
                    request_id,
                    e
                );
                let _ = draft_kv_cache.free(request_id);
                let _ = draft_allocator.free(request_id);
                return self.standard_decode_step(request_id, request, eos_tokens);
            }
        }

        // Generate draft tokens autoregressively
        let mut draft_tokens: Vec<u32> = Vec::with_capacity(n_speculate);
        let mut draft_distributions: Vec<Vec<f32>> = Vec::with_capacity(n_speculate);
        let mut draft_seq = full_sequence.clone();

        for _ in 0..n_speculate {
            let last_token = *draft_seq.last().unwrap_or(&0);
            let position = draft_seq.len() as u32;
            let input = match Array2::from_shape_vec((1, 1), vec![last_token]) {
                Ok(a) => a,
                Err(e) => {
                    tracing::warn!(
                        "Failed to build draft decode input: {}. Stopping draft gen.",
                        e
                    );
                    break;
                }
            };
            let pos = match Array2::from_shape_vec((1, 1), vec![position]) {
                Ok(a) => a,
                Err(e) => {
                    tracing::warn!(
                        "Failed to build draft decode positions: {}. Stopping draft gen.",
                        e
                    );
                    break;
                }
            };
            let seq_len = draft_seq.len();

            let logits = match draft_model.forward(
                &input,
                &pos,
                draft_kv_cache,
                std::slice::from_ref(&draft_block_table),
                &[seq_len],
                &[request_id],
            ) {
                Ok(l) => l,
                Err(e) => {
                    tracing::warn!("Draft model forward failed: {}. Stopping draft gen.", e);
                    break;
                }
            };

            let logits_vec = logits.row(0).to_vec();
            let probs = apply_temperature_softmax(&logits_vec, temperature.max(0.01));
            let token = sample_categorical(&probs) as u32;

            draft_tokens.push(token);
            draft_distributions.push(probs);
            draft_seq.push(token);
        }

        // Free draft blocks immediately (simple but correct; optimized path would keep them warm)
        let _ = draft_kv_cache.free(request_id);
        let _ = draft_allocator.free(request_id);

        if draft_tokens.is_empty() {
            return self.standard_decode_step(request_id, request, eos_tokens);
        }

        // Verify draft tokens with target model using rejection sampling
        let target_block_table = self
            .block_allocator
            .get_block_table(request_id)
            .unwrap_or_default()
            .iter()
            .map(|b| b.0)
            .collect::<Vec<_>>();

        let mut accepted_tokens: Vec<u32> = Vec::new();
        let mut verification_logits: Vec<Vec<f32>> = Vec::new();

        for (i, &draft_token) in draft_tokens.iter().enumerate() {
            let input_token = if accepted_tokens.is_empty() {
                *full_sequence.last().unwrap_or(&0)
            } else {
                accepted_tokens.last().copied().unwrap_or(0)
            };
            let position = (full_sequence.len() + accepted_tokens.len()) as u32;
            let input = match Array2::from_shape_vec((1, 1), vec![input_token]) {
                Ok(a) => a,
                Err(e) => {
                    tracing::warn!(
                        "Failed to build target verify input: {}. Aborting speculation.",
                        e
                    );
                    break;
                }
            };
            let pos = match Array2::from_shape_vec((1, 1), vec![position]) {
                Ok(a) => a,
                Err(e) => {
                    tracing::warn!(
                        "Failed to build target verify positions: {}. Aborting speculation.",
                        e
                    );
                    break;
                }
            };
            let target_seq_len = full_sequence.len() + accepted_tokens.len();

            let logits = match self.model.forward(
                &input,
                &pos,
                &self.kv_cache,
                std::slice::from_ref(&target_block_table),
                &[target_seq_len],
                &[request_id],
            ) {
                Ok(l) => l,
                Err(e) => {
                    tracing::warn!(
                        "Target model verify forward failed: {}. Aborting speculation.",
                        e
                    );
                    break;
                }
            };

            let logits_vec = logits.row(0).to_vec();
            verification_logits.push(logits_vec.clone());
            let target_probs = apply_temperature_softmax(&logits_vec, 1.0);
            let draft_prob = draft_distributions[i][draft_token as usize];
            let target_prob = target_probs[draft_token as usize];
            let acceptance_prob = (target_prob / draft_prob.max(1e-10)).min(1.0);

            if rand::random::<f32>() < acceptance_prob {
                accepted_tokens.push(draft_token);
            } else {
                // Reject: resample from adjusted distribution max(0, target - draft)
                let mut adjusted_probs = vec![0.0; target_probs.len()];
                let mut sum = 0.0;
                for j in 0..target_probs.len() {
                    adjusted_probs[j] = (target_probs[j] - draft_distributions[i][j]).max(0.0);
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
                accepted_tokens.push(resampled);
                break;
            }
        }

        // Bonus token if all draft tokens were accepted
        let all_accepted = accepted_tokens.len() == draft_tokens.len();
        if all_accepted {
            let last_token = *accepted_tokens.last().unwrap_or(&0);
            let position = (full_sequence.len() + accepted_tokens.len() - 1) as u32;
            let target_seq_len = full_sequence.len() + accepted_tokens.len();

            if let (Ok(input), Ok(pos)) = (
                Array2::from_shape_vec((1, 1), vec![last_token]),
                Array2::from_shape_vec((1, 1), vec![position]),
            ) {
                if let Ok(logits) = self.model.forward(
                    &input,
                    &pos,
                    &self.kv_cache,
                    std::slice::from_ref(&target_block_table),
                    &[target_seq_len],
                    &[request_id],
                ) {
                    let logits_vec = logits.row(0).to_vec();
                    verification_logits.push(logits_vec.clone());
                    let bonus_probs = apply_temperature_softmax(&logits_vec, temperature.max(0.01));
                    let bonus_token = sample_categorical(&bonus_probs) as u32;
                    accepted_tokens.push(bonus_token);
                }
            } else {
                tracing::warn!("Failed to build bonus token arrays. Skipping bonus.");
            }
        }

        // Convert accepted tokens to StreamTokens and update request state
        let mut stream_tokens = Vec::new();
        for (token_idx, token) in accepted_tokens.iter().enumerate() {
            self.batcher.update_request(request_id, *token)?;

            let mut states = self.request_states.lock();
            if let Some(state) = states.get_mut(&request_id) {
                if state.first_token_time.is_none() {
                    state.first_token_time = Some(Instant::now());
                }
                state.num_generated += 1;
            }
            drop(states);

            let gen_len = self
                .batcher
                .get_generated_tokens(request_id)
                .map(|t| t.len())
                .unwrap_or(0);
            let is_eos = eos_tokens.contains(token);
            let is_max_tokens = gen_len >= request.max_tokens;
            let is_stop_sequence = self.check_stop_sequences(request_id).is_some();
            let is_final = is_eos || is_max_tokens || is_stop_sequence;

            let logprob = self.request_states.lock().get(&request_id).and_then(|s| {
                if s.params.logprobs > 0 && token_idx < verification_logits.len() {
                    Some(compute_logprob(&verification_logits[token_idx], *token))
                } else {
                    None
                }
            });

            stream_tokens.push(StreamToken {
                request_id,
                token: *token,
                is_final,
                logprob,
            });

            if is_final {
                let generated_tokens = self
                    .batcher
                    .get_generated_tokens(request_id)
                    .unwrap_or_default();
                let stop_reason = if is_eos {
                    StopReason::EndOfSequence
                } else if is_stop_sequence {
                    StopReason::StopSequence
                } else {
                    StopReason::MaxTokens
                };
                self.complete_request_with_tokens(request_id, generated_tokens, stop_reason)?;
                break;
            }
        }

        Ok(stream_tokens)
    }
}
