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
    pub(super) fn step_continuous(&self) -> Result<Vec<StreamToken>> {
        // On decode nodes, poll for incoming KV transfers and inject them before scheduling
        if self.config.disaggregated_config.as_ref().map(|c| c.role) == Some(NodeRole::Decode) {
            if let Some(ref connector) = *self.kv_connector.lock() {
                while let Ok(transfer) = connector.receive_blocks(0) {
                    if let Some((tokens, params)) = self
                        .pending_decode_requests
                        .lock()
                        .remove(&transfer.request_id)
                    {
                        deserialize_kv_blocks(&transfer, &self.kv_cache, &self.block_allocator)?;
                        let mut request = Request::new(
                            transfer.request_id,
                            tokens.clone(),
                            params.max_tokens,
                            params.temperature,
                            params.top_p,
                        );
                        request.prefix_len = tokens.len();
                        self.batcher.add_request(request)?;
                        self.request_states.lock().insert(
                            transfer.request_id,
                            InternalRequest {
                                params,
                                start_time: Instant::now(),
                                first_token_time: None,
                                num_generated: 0,
                            },
                        );
                    }
                }
            }
        }

        // Schedule batch
        let batch = self.batcher.schedule()?;

        if batch.is_empty() {
            return Ok(Vec::new());
        }

        // Separate prefill and decode requests
        let mut prefill_indices = Vec::new();
        let mut decode_indices = Vec::new();

        for (idx, request) in batch.requests.iter().enumerate() {
            if request.generated_tokens.is_empty() {
                prefill_indices.push(idx);
            } else {
                decode_indices.push(idx);
            }
        }

        let mut stream_tokens = Vec::new();
        let eos_tokens = self.model.eos_token_ids();

        // Process prefill requests: chunked prefill + first-token generation on final chunk.
        for &idx in &prefill_indices {
            let request = &batch.requests[idx];
            let prompt_tokens = &request.prompt_tokens;

            if prompt_tokens.is_empty() {
                continue;
            }

            let prefix_len = request.prefix_len;
            let prefill_progress = request.prefill_progress;
            let unprocessed = prompt_tokens
                .len()
                .saturating_sub(prefix_len)
                .saturating_sub(prefill_progress);

            let block_table = if let Some(bt) = self.block_allocator.get_block_table(request.id) {
                bt.iter().map(|b| b.0).collect()
            } else {
                Vec::new()
            };

            // Special case: all prompt tokens are already cached via prefix cache hit.
            // We still need to run the model to get the first output logit.
            if unprocessed == 0 {
                let last_token = *prompt_tokens.last().unwrap_or(&0);
                let position = prompt_tokens.len().saturating_sub(1) as u32;
                let input_array =
                    Array2::from_shape_vec((1, 1), vec![last_token]).map_err(|e| {
                        RullurError::Backend(format!(
                            "Failed to create cached-prefill input array: {}",
                            e
                        ))
                    })?;
                let position_array =
                    Array2::from_shape_vec((1, 1), vec![position]).map_err(|e| {
                        RullurError::Backend(format!(
                            "Failed to create cached-prefill position array: {}",
                            e
                        ))
                    })?;
                let total_seq_len = prompt_tokens.len();
                let logits = self.model.forward(
                    &input_array,
                    &position_array,
                    &self.kv_cache,
                    &[block_table],
                    &[total_seq_len],
                    &[request.id],
                )?;
                // Fall through to sampling below using these logits
                let last_row = logits.row(0).to_owned();
                let mut logits_vec = last_row.to_vec();

                // Apply logit masking for structured generation constraints
                let constraint = self
                    .request_states
                    .lock()
                    .get(&request.id)
                    .and_then(|s| s.params.constraint.clone());

                if let Some(ref constraint_type) = constraint {
                    if !matches!(constraint_type, ConstraintType::None) {
                        let generator = StructuredGenerator::new(
                            constraint_type.clone(),
                            self.vocabulary.clone(),
                        );
                        generator.apply_logit_mask(&mut logits_vec, "");
                    }
                }

                let last_row = ndarray::Array1::from_vec(logits_vec);

                let temperature = self
                    .request_states
                    .lock()
                    .get(&request.id)
                    .map(|s| s.params.temperature)
                    .unwrap_or(1.0);

                let token = if temperature <= 0.0 {
                    last_row
                        .iter()
                        .enumerate()
                        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                        .map(|(i, _)| i as u32)
                        .unwrap_or(0)
                } else {
                    let strategy = SamplingStrategy::TopP {
                        temperature,
                        p: request.top_p,
                    };
                    sample_token(&last_row.to_vec(), &strategy)
                        .map(|idx| idx as u32)
                        .unwrap_or(0)
                };

                self.batcher.update_request(request.id, token)?;

                let mut states = self.request_states.lock();
                if let Some(state) = states.get_mut(&request.id) {
                    if state.first_token_time.is_none() {
                        state.first_token_time = Some(Instant::now());
                    }
                    state.num_generated += 1;
                }
                drop(states);

                let is_eos = eos_tokens.contains(&token);
                let is_max_tokens = request.generated_tokens.len() + 1 >= request.max_tokens;
                let is_stop_sequence = self.check_stop_sequences(request.id).is_some();
                let is_final = is_eos || is_max_tokens || is_stop_sequence;

                let logprob = self.request_states.lock().get(&request.id).and_then(|s| {
                    if s.params.logprobs > 0 {
                        Some(compute_logprob(&last_row.to_vec(), token))
                    } else {
                        None
                    }
                });

                stream_tokens.push(StreamToken {
                    request_id: request.id,
                    token,
                    is_final,
                    logprob,
                });

                if is_final {
                    let generated_tokens = self
                        .batcher
                        .get_generated_tokens(request.id)
                        .unwrap_or_default();
                    let stop_reason = if is_eos {
                        StopReason::EndOfSequence
                    } else if is_stop_sequence {
                        StopReason::StopSequence
                    } else {
                        StopReason::MaxTokens
                    };
                    self.complete_request_with_tokens(request.id, generated_tokens, stop_reason)?;
                }
                continue;
            }

            // Determine chunk size: full prompt if chunked prefill disabled, else capped
            let chunk_size = if self.config.chunk_size == 0 {
                unprocessed
            } else {
                unprocessed.min(self.config.chunk_size)
            };
            let is_final_chunk = chunk_size >= unprocessed;

            // Slice the chunk tokens and compute their positions
            let chunk_start = prefix_len + prefill_progress;
            let chunk_end = chunk_start + chunk_size;
            let chunk_tokens: Vec<u32> = prompt_tokens[chunk_start..chunk_end].to_vec();
            let chunk_positions: Vec<u32> = (chunk_start..chunk_end).map(|p| p as u32).collect();

            let input_array = Array2::from_shape_vec((1, chunk_tokens.len()), chunk_tokens)
                .map_err(|e| {
                    RullurError::Backend(format!("Failed to create prefill input array: {}", e))
                })?;

            let position_array = Array2::from_shape_vec(
                (1, chunk_positions.len()),
                chunk_positions,
            )
            .map_err(|e| {
                RullurError::Backend(format!("Failed to create prefill position array: {}", e))
            })?;

            // Total seq len for KV cache / attention bookkeeping
            let total_seq_len = prefix_len + prefill_progress + chunk_size;

            let logits = self.model.forward(
                &input_array,
                &position_array,
                &self.kv_cache,
                &[block_table],
                &[total_seq_len],
                &[request.id],
            )?;

            if !is_final_chunk {
                // Intermediate chunk: just populate KV cache, no sampling yet
                self.batcher
                    .update_prefill_progress(request.id, chunk_size)?;
                continue;
            }

            // Prefill complete: extend radix cache with newly computed prompt tokens
            let new_tokens = &request.prompt_tokens[request.prefix_len..];
            if !new_tokens.is_empty() {
                let block_size = self.config.block_size;
                let block_table = self
                    .block_allocator
                    .get_block_table(request.id)
                    .unwrap_or_default();
                let prefix_blocks = request.prefix_len.div_ceil(block_size);
                let prompt_blocks = request.prompt_tokens.len().div_ceil(block_size);
                let new_block_count = prompt_blocks.saturating_sub(prefix_blocks);
                let new_blocks: Vec<_> = block_table
                    .iter()
                    .skip(prefix_blocks)
                    .take(new_block_count)
                    .cloned()
                    .collect();
                let _ = self
                    .radix_cache
                    .extend_cache(request.id, new_tokens, &new_blocks);
            }

            // Disaggregated serving: on prefill nodes, transfer KV and skip local decode
            if self.config.disaggregated_config.as_ref().map(|c| c.role) == Some(NodeRole::Prefill)
            {
                if let Some(ref connector) = *self.kv_connector.lock() {
                    let transfer = serialize_kv_blocks(
                        request.id,
                        &self.kv_cache,
                        &self.block_allocator,
                        self.config.num_layers,
                    )?;
                    let target_rank = request.id.0 as usize
                        % self
                            .config
                            .disaggregated_config
                            .as_ref()
                            .unwrap()
                            .decode_nodes
                            .len()
                            .max(1);
                    connector.send_blocks(transfer, target_rank)?;
                    self.batcher.abort_request(request.id)?;
                    self.request_states.lock().remove(&request.id);
                    continue;
                }
            }

            // Final chunk: sample the first generated token
            let last_row = logits.row(0).to_owned();
            let mut logits_vec = last_row.to_vec();

            // Apply logit masking for structured generation constraints
            let constraint = self
                .request_states
                .lock()
                .get(&request.id)
                .and_then(|s| s.params.constraint.clone());

            if let Some(ref constraint_type) = constraint {
                if !matches!(constraint_type, ConstraintType::None) {
                    let generator =
                        StructuredGenerator::new(constraint_type.clone(), self.vocabulary.clone());
                    generator.apply_logit_mask(&mut logits_vec, "");

                    // Jump Forward Decoding on first generated token
                    if let Some(jump_tokens) =
                        self.try_jump_forward(request.id, request, &eos_tokens)
                    {
                        stream_tokens.extend(jump_tokens);
                        let is_max = request.generated_tokens.len() + 1 >= request.max_tokens;
                        if !is_max {
                            continue;
                        }
                    }
                }
            }

            let last_row = ndarray::Array1::from_vec(logits_vec);

            let temperature = self
                .request_states
                .lock()
                .get(&request.id)
                .map(|s| s.params.temperature)
                .unwrap_or(1.0);

            let token = if temperature <= 0.0 {
                last_row
                    .iter()
                    .enumerate()
                    .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                    .map(|(i, _)| i as u32)
                    .unwrap_or(0)
            } else {
                let strategy = SamplingStrategy::TopP {
                    temperature,
                    p: request.top_p,
                };
                sample_token(&last_row.to_vec(), &strategy)
                    .map(|idx| idx as u32)
                    .unwrap_or(0)
            };

            // Update request
            self.batcher.update_request(request.id, token)?;

            // Update internal state
            let mut states = self.request_states.lock();
            if let Some(state) = states.get_mut(&request.id) {
                if state.first_token_time.is_none() {
                    state.first_token_time = Some(Instant::now());
                }
                state.num_generated += 1;
            }
            drop(states);

            // Check for completion
            let is_eos = eos_tokens.contains(&token);
            let is_max_tokens = request.generated_tokens.len() + 1 >= request.max_tokens;
            let is_stop_sequence = self.check_stop_sequences(request.id).is_some();
            let is_final = is_eos || is_max_tokens || is_stop_sequence;

            let logprob = self.request_states.lock().get(&request.id).and_then(|s| {
                if s.params.logprobs > 0 {
                    Some(compute_logprob(&last_row.to_vec(), token))
                } else {
                    None
                }
            });

            stream_tokens.push(StreamToken {
                request_id: request.id,
                token,
                is_final,
                logprob,
            });

            if is_final {
                let generated_tokens = self
                    .batcher
                    .get_generated_tokens(request.id)
                    .unwrap_or_default();
                let stop_reason = if is_eos {
                    StopReason::EndOfSequence
                } else if is_stop_sequence {
                    StopReason::StopSequence
                } else {
                    StopReason::MaxTokens
                };
                self.complete_request_with_tokens(request.id, generated_tokens, stop_reason)?;
            }
        }

        // Process decode requests with multi-step support
        if !decode_indices.is_empty() {
            // Speculative decoding: only trigger when a single decode request is
            // in flight, a draft model is configured, and speculation is enabled.
            if self.draft_model.is_some()
                && decode_indices.len() == 1
                && self.config.n_speculate > 0
            {
                let idx = decode_indices[0];
                let request = &batch.requests[idx];
                let eos_tokens = self.model.eos_token_ids();
                match self.speculative_decode(request.id, request, &eos_tokens) {
                    Ok(tokens) => {
                        stream_tokens.extend(tokens);
                        return Ok(stream_tokens);
                    }
                    Err(e) => {
                        tracing::warn!(
                            "Speculative decode failed for request {:?}: {}. Falling back to standard decode.",
                            request.id,
                            e
                        );
                        // Fall through to standard decode path
                    }
                }
            }

            let max_steps = self.config.multi_step_size.max(1);

            // Track active decode requests: (batch_idx, request_id, initial_seq_len)
            let mut active_decode: Vec<(usize, RequestId, usize)> = decode_indices
                .iter()
                .map(|&idx| {
                    let req = &batch.requests[idx];
                    (idx, req.id, req.seq_len())
                })
                .collect();

            for step_idx in 0..max_steps {
                if active_decode.is_empty() {
                    break;
                }

                let decode_batch_size = active_decode.len();
                let mut input_ids = Vec::with_capacity(decode_batch_size);
                let mut positions = Vec::with_capacity(decode_batch_size);
                let mut block_tables = Vec::with_capacity(decode_batch_size);
                let mut seq_lens = Vec::with_capacity(decode_batch_size);
                let mut request_ids = Vec::with_capacity(decode_batch_size);

                for &(_batch_idx, req_id, initial_seq_len) in &active_decode {
                    let gen_tokens = self
                        .batcher
                        .get_generated_tokens(req_id)
                        .unwrap_or_default();
                    let last_token = *gen_tokens.last().unwrap_or(&0);
                    input_ids.push(last_token);
                    positions.push((initial_seq_len - 1 + step_idx) as u32);
                    seq_lens.push(initial_seq_len + step_idx);
                    request_ids.push(req_id);

                    if let Some(bt) = self.block_allocator.get_block_table(req_id) {
                        block_tables.push(bt.iter().map(|b| b.0).collect());
                    } else {
                        block_tables.push(Vec::new());
                    }
                }

                let input_array = Array2::from_shape_vec((decode_batch_size, 1), input_ids)
                    .map_err(|e| {
                        RullurError::Backend(format!("Failed to create decode input array: {}", e))
                    })?;

                let position_array = Array2::from_shape_vec((decode_batch_size, 1), positions)
                    .map_err(|e| {
                        RullurError::Backend(format!("Failed to create position array: {}", e))
                    })?;

                // Activate LoRA adapter if any request in the batch specifies one.
                // For mixed-adapter batches, use the first request's adapter.
                let adapter = active_decode.first().and_then(|(_, req_id, _)| {
                    self.request_states
                        .lock()
                        .get(req_id)
                        .and_then(|s| s.params.lora_adapter.clone())
                });
                self.model.set_current_adapter(adapter);

                // Use CUDA graph replay for static-shape decode steps when enabled.
                let logits = if self.config.use_cuda_graphs {
                    self.model.forward_decode(
                        &input_array,
                        &position_array,
                        &self.kv_cache,
                        &block_tables,
                        &seq_lens,
                        &request_ids,
                    )?
                } else {
                    self.model.forward(
                        &input_array,
                        &position_array,
                        &self.kv_cache,
                        &block_tables,
                        &seq_lens,
                        &request_ids,
                    )?
                };

                let mut next_active = Vec::with_capacity(active_decode.len());

                for (decode_idx, &(batch_idx, req_id, initial_seq_len)) in
                    active_decode.iter().enumerate()
                {
                    let request = &batch.requests[batch_idx];
                    let request_logits = logits.row(decode_idx).to_owned();
                    let mut logits_vec = request_logits.to_vec();

                    // Apply logit masking for structured generation constraints
                    let constraint = self
                        .request_states
                        .lock()
                        .get(&req_id)
                        .and_then(|s| s.params.constraint.clone());

                    if let Some(ref constraint_type) = constraint {
                        if !matches!(constraint_type, ConstraintType::None) {
                            let generator = StructuredGenerator::new(
                                constraint_type.clone(),
                                self.vocabulary.clone(),
                            );
                            // Build partial text from all previously generated tokens (including this step)
                            let gen_tokens = self
                                .batcher
                                .get_generated_tokens(req_id)
                                .unwrap_or_default();
                            let partial = self
                                .tokenizer
                                .decode(&gen_tokens, false)
                                .unwrap_or_default();
                            generator.apply_logit_mask(&mut logits_vec, &partial);

                            // Jump Forward Decoding: if exactly one token is valid,
                            // chain deterministic tokens without additional model calls.
                            if let Some(jump_tokens) =
                                self.try_jump_forward(req_id, request, &eos_tokens)
                            {
                                stream_tokens.extend(jump_tokens);
                                // After jump-forward, this request may still be active.
                                // Only add back to active if not completed.
                                let gen_len = self
                                    .batcher
                                    .get_generated_tokens(req_id)
                                    .map(|t| t.len())
                                    .unwrap_or(0);
                                let is_max = gen_len >= request.max_tokens;
                                if !is_max {
                                    next_active.push((batch_idx, req_id, initial_seq_len));
                                }
                                continue;
                            }
                        }
                    }

                    let request_logits = ndarray::Array1::from_vec(logits_vec);

                    let temperature = self
                        .request_states
                        .lock()
                        .get(&req_id)
                        .map(|s| s.params.temperature)
                        .unwrap_or(1.0);

                    let token = if temperature <= 0.0 {
                        request_logits
                            .iter()
                            .enumerate()
                            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
                            .map(|(i, _)| i as u32)
                            .unwrap_or(0)
                    } else {
                        let strategy = SamplingStrategy::TopP {
                            temperature,
                            p: request.top_p,
                        };
                        sample_token(&request_logits.to_vec(), &strategy)
                            .map(|idx| idx as u32)
                            .unwrap_or(0)
                    };

                    self.batcher.update_request(req_id, token)?;

                    let mut states = self.request_states.lock();
                    if let Some(state) = states.get_mut(&req_id) {
                        if state.first_token_time.is_none() {
                            state.first_token_time = Some(Instant::now());
                        }
                        state.num_generated += 1;
                    }
                    drop(states);

                    let gen_len = self
                        .batcher
                        .get_generated_tokens(req_id)
                        .map(|t| t.len())
                        .unwrap_or(0);
                    let is_eos = eos_tokens.contains(&token);
                    let is_max_tokens = gen_len >= request.max_tokens;
                    let is_stop_sequence = self.check_stop_sequences(req_id).is_some();
                    let is_final = is_eos || is_max_tokens || is_stop_sequence;

                    let logprob = self.request_states.lock().get(&req_id).and_then(|s| {
                        if s.params.logprobs > 0 {
                            Some(compute_logprob(&request_logits.to_vec(), token))
                        } else {
                            None
                        }
                    });

                    stream_tokens.push(StreamToken {
                        request_id: req_id,
                        token,
                        is_final,
                        logprob,
                    });

                    if is_final {
                        let generated_tokens = self
                            .batcher
                            .get_generated_tokens(req_id)
                            .unwrap_or_default();
                        let stop_reason = if is_eos {
                            StopReason::EndOfSequence
                        } else if is_stop_sequence {
                            StopReason::StopSequence
                        } else {
                            StopReason::MaxTokens
                        };
                        self.complete_request_with_tokens(req_id, generated_tokens, stop_reason)?;
                    } else {
                        next_active.push((batch_idx, req_id, initial_seq_len));
                    }
                }

                active_decode = next_active;
            }
        }

        Ok(stream_tokens)
    }

    /// Attempt Jump Forward Decoding for a request.
    ///
    /// When a structured generation constraint allows exactly one valid next
    /// token, this method chains deterministic tokens and returns them as
    /// stream tokens, avoiding repeated model forward passes.
    ///
    /// Returns `Some(stream_tokens)` if jump-forward tokens were emitted,
    /// `None` if the constraint is not active or has >1 valid token.
    pub(super) fn try_jump_forward(
        &self,
        request_id: RequestId,
        request: &Request,
        eos_tokens: &[u32],
    ) -> Option<Vec<StreamToken>> {
        let constraint = self
            .request_states
            .lock()
            .get(&request_id)
            .and_then(|s| s.params.constraint.clone())?;

        if matches!(constraint, ConstraintType::None) {
            return None;
        }

        let gen_tokens = self
            .batcher
            .get_generated_tokens(request_id)
            .unwrap_or_default();
        let partial = self
            .tokenizer
            .decode(&gen_tokens, false)
            .unwrap_or_default();

        let generator = StructuredGenerator::new(constraint, self.vocabulary.clone());
        let jump_tokens = generator.jump_forward_decode(&partial, 16)?;

        let mut stream_tokens = Vec::new();

        for token in jump_tokens {
            self.batcher.update_request(request_id, token).ok()?;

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
            let is_eos = eos_tokens.contains(&token);
            let is_max_tokens = gen_len >= request.max_tokens;
            let is_stop_sequence = self.check_stop_sequences(request_id).is_some();
            let is_final = is_eos || is_max_tokens || is_stop_sequence;

            stream_tokens.push(StreamToken {
                request_id,
                token,
                is_final,
                logprob: None, // Deterministic tokens don't have model logprobs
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
                let _ = self.complete_request_with_tokens(
                    request_id,
                    generated_tokens,
                    stop_reason,
                );
                break;
            }
        }

        Some(stream_tokens)
    }
}
