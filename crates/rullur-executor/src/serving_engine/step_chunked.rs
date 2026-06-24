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
    pub(super) fn step_chunked(
        &self,
        scheduler: &ChunkedPrefillScheduler,
    ) -> Result<Vec<StreamToken>> {
        let batch = scheduler.schedule()?;

        if batch.is_empty() {
            return Ok(Vec::new());
        }

        let mut stream_tokens = Vec::new();
        let eos_tokens = self.model.eos_token_ids();

        // Process prefill chunks
        for chunked_req in &batch.prefill_requests {
            let request = &chunked_req.request;
            let chunk_tokens = chunked_req.current_chunk_tokens();
            let is_final_chunk = chunked_req.current_chunk + 1 >= chunked_req.total_chunks;

            if chunk_tokens.is_empty() {
                continue;
            }

            let positions: Vec<u32> = (0..chunk_tokens.len()).map(|p| p as u32).collect();
            let input_array = Array2::from_shape_vec(
                (1, chunk_tokens.len()),
                chunk_tokens.to_vec(),
            )
            .map_err(|e| {
                RullurError::Backend(format!("Failed to create chunked prefill input: {}", e))
            })?;
            let position_array =
                Array2::from_shape_vec((1, positions.len()), positions).map_err(|e| {
                    RullurError::Backend(format!(
                        "Failed to create chunked prefill positions: {}",
                        e
                    ))
                })?;

            let block_table = if let Some(bt) = self.block_allocator.get_block_table(request.id) {
                bt.iter().map(|b| b.0).collect()
            } else {
                Vec::new()
            };

            let total_seq_len = chunk_tokens.len();

            let logits = self.model.forward(
                &input_array,
                &position_array,
                &self.kv_cache,
                &[block_table],
                &[total_seq_len],
                &[request.id],
            )?;

            if !is_final_chunk {
                // Intermediate chunk: just populate KV cache
                continue;
            }

            // Final chunk: sample first token
            let last_row = logits.row(0).to_owned();
            let mut logits_vec = last_row.to_vec();

            // Apply structured generation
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
                        let gen = self
                            .generated_tokens
                            .lock()
                            .get(&request.id)
                            .cloned()
                            .unwrap_or_default();
                        let is_max = gen.len() >= request.max_tokens;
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

            // Track generated token
            self.generated_tokens
                .lock()
                .entry(request.id)
                .or_default()
                .push(token);

            // Update internal state
            let mut states = self.request_states.lock();
            if let Some(state) = states.get_mut(&request.id) {
                if state.first_token_time.is_none() {
                    state.first_token_time = Some(Instant::now());
                }
                state.num_generated += 1;
            }
            drop(states);

            let is_eos = eos_tokens.contains(&token);
            let is_max_tokens = self
                .generated_tokens
                .lock()
                .get(&request.id)
                .map(|t| t.len() >= request.max_tokens)
                .unwrap_or(false);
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
                    .generated_tokens
                    .lock()
                    .get(&request.id)
                    .cloned()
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
        if !batch.decode_requests.is_empty() {
            let max_steps = self.config.multi_step_size.max(1);

            // Track active decode requests: (batch_idx, initial_seq_len)
            let mut active_decode: Vec<(usize, usize)> = batch
                .decode_requests
                .iter()
                .enumerate()
                .map(|(idx, req)| {
                    let gen = self
                        .generated_tokens
                        .lock()
                        .get(&req.id)
                        .cloned()
                        .unwrap_or_default();
                    let seq_len = req.prompt_tokens.len() + gen.len();
                    (idx, seq_len)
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

                for (batch_idx, initial_seq_len) in &active_decode {
                    let request = &batch.decode_requests[*batch_idx];
                    let gen = self
                        .generated_tokens
                        .lock()
                        .get(&request.id)
                        .cloned()
                        .unwrap_or_default();
                    let last_token = *gen.last().unwrap_or(&0);
                    input_ids.push(last_token);
                    positions.push((initial_seq_len - 1 + step_idx) as u32);
                    seq_lens.push(initial_seq_len + step_idx);
                    request_ids.push(request.id);

                    if let Some(bt) = self.block_allocator.get_block_table(request.id) {
                        block_tables.push(bt.iter().map(|b| b.0).collect());
                    } else {
                        block_tables.push(Vec::new());
                    }
                }

                // --- DEBUG: dump the host-side per-request decode-batch state on
                //     the first N batch>1 decode steps, BEFORE forward(). The
                //     device-side dump (lib.rs RULLUR_PAGED_DEBUG) showed (on the
                //     FIRST batch>1) seq_lens=[10,0,0,0] + block_tables[1]=[] at
                //     batch=2 — i.e. request 1 has seq_len 0 + no blocks. That
                //     first batch>1 may be a stray degenerate request batched with
                //     a real one, NOT the real contamination batch (the probe's
                //     48-step \nWHERE2. loop hits the 4 real probe requests in a
                //     LATER batch). So dump the first 5 batch>1 decode events to
                //     capture both the stray batch and the real probe batch. Per-
                //     request: id, prompt_tokens.len, gen.len, max_tokens,
                //     initial_seq_len, block_table Some/None+len. See
                //     PAGED_BATCH_DECODE_CONTAMINATION.
                if decode_batch_size > 1
                    && std::env::var("RULLUR_PAGED_DEBUG")
                        .ok()
                        .as_deref()
                        .map(|v| v == "1")
                        .unwrap_or(false)
                {
                    static HOST_DUMPED: std::sync::atomic::AtomicUsize =
                        std::sync::atomic::AtomicUsize::new(0);
                    let n = HOST_DUMPED.fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                    if n < 5 {
                        eprintln!(
                            "[PAGED_HOST_DEBUG] #{} step_idx={} decode_batch_size={} host seq_lens.len={} seq_lens={:?} host block_tables.len={}",
                            n,
                            step_idx,
                            decode_batch_size,
                            seq_lens.len(),
                            seq_lens,
                            block_tables.len()
                        );
                        for (i, &(bidx, initial)) in active_decode.iter().enumerate() {
                            let req = &batch.decode_requests[bidx];
                            let gen_len = self
                                .generated_tokens
                                .lock()
                                .get(&req.id)
                                .map(|v| v.len())
                                .unwrap_or(0);
                            let bt = self.block_allocator.get_block_table(req.id);
                            eprintln!(
                                "[PAGED_HOST_DEBUG] req[{}] id={:?} prompt_tokens.len={} gen.len={} max_tokens={} initial_seq_len={} block_table={} (len {})",
                                i,
                                req.id,
                                req.prompt_tokens.len(),
                                gen_len,
                                req.max_tokens,
                                initial,
                                if bt.is_some() { "Some" } else { "None" },
                                bt.map(|b| b.len()).unwrap_or(0)
                            );
                        }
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

                for (idx, (batch_idx, initial_seq_len)) in active_decode.iter().enumerate() {
                    let request = &batch.decode_requests[*batch_idx];
                    let request_logits = logits.row(idx).to_owned();
                    let mut logits_vec = request_logits.to_vec();

                    // Apply structured generation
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
                            let gen = self
                                .generated_tokens
                                .lock()
                                .get(&request.id)
                                .cloned()
                                .unwrap_or_default();
                            let partial = self.tokenizer.decode(&gen, false).unwrap_or_default();
                            generator.apply_logit_mask(&mut logits_vec, &partial);

                            // Jump Forward Decoding
                            if let Some(jump_tokens) =
                                self.try_jump_forward(request.id, request, &eos_tokens)
                            {
                                stream_tokens.extend(jump_tokens);
                                let gen_len = self
                                    .generated_tokens
                                    .lock()
                                    .get(&request.id)
                                    .map(|t| t.len())
                                    .unwrap_or(0);
                                let is_max = gen_len >= request.max_tokens;
                                if !is_max {
                                    next_active.push((*batch_idx, *initial_seq_len));
                                }
                                continue;
                            }
                        }
                    }

                    let request_logits = ndarray::Array1::from_vec(logits_vec);

                    let temperature = self
                        .request_states
                        .lock()
                        .get(&request.id)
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

                    self.generated_tokens
                        .lock()
                        .entry(request.id)
                        .or_default()
                        .push(token);

                    let mut states = self.request_states.lock();
                    if let Some(state) = states.get_mut(&request.id) {
                        if state.first_token_time.is_none() {
                            state.first_token_time = Some(Instant::now());
                        }
                        state.num_generated += 1;
                    }
                    drop(states);

                    let is_eos = eos_tokens.contains(&token);
                    let is_max_tokens = self
                        .generated_tokens
                        .lock()
                        .get(&request.id)
                        .map(|t| t.len() >= request.max_tokens)
                        .unwrap_or(false);
                    let is_stop_sequence = self.check_stop_sequences(request.id).is_some();
                    let is_final = is_eos || is_max_tokens || is_stop_sequence;

                    let logprob = self.request_states.lock().get(&request.id).and_then(|s| {
                        if s.params.logprobs > 0 {
                            Some(compute_logprob(&request_logits.to_vec(), token))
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
                            .generated_tokens
                            .lock()
                            .get(&request.id)
                            .cloned()
                            .unwrap_or_default();
                        let stop_reason = if is_eos {
                            StopReason::EndOfSequence
                        } else if is_stop_sequence {
                            StopReason::StopSequence
                        } else {
                            StopReason::MaxTokens
                        };
                        self.complete_request_with_tokens(
                            request.id,
                            generated_tokens,
                            stop_reason,
                        )?;
                    } else {
                        next_active.push((*batch_idx, *initial_seq_len));
                    }
                }

                active_decode = next_active;
            }
        }

        Ok(stream_tokens)
    }
}
