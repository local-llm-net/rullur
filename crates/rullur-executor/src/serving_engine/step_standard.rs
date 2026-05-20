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
    /// Run a single standard decode step for one request (fallback when speculative decoding fails).
    pub(super) fn standard_decode_step(
        &self,
        request_id: RequestId,
        request: &Request,
        eos_tokens: &[u32],
    ) -> Result<Vec<StreamToken>> {
        let gen_tokens = self
            .batcher
            .get_generated_tokens(request_id)
            .unwrap_or_default();
        let last_token = *gen_tokens.last().unwrap_or(&0);
        let position = request.seq_len() as u32;
        let input_array = Array2::from_shape_vec((1, 1), vec![last_token]).map_err(|e| {
            RullurError::Backend(format!("Failed to create decode input array: {}", e))
        })?;
        let position_array = Array2::from_shape_vec((1, 1), vec![position])
            .map_err(|e| RullurError::Backend(format!("Failed to create position array: {}", e)))?;

        let block_table = if let Some(bt) = self.block_allocator.get_block_table(request_id) {
            bt.iter().map(|b| b.0).collect()
        } else {
            Vec::new()
        };
        let seq_len = request.seq_len();

        let logits = if self.config.use_cuda_graphs {
            self.model.forward_decode(
                &input_array,
                &position_array,
                &self.kv_cache,
                &[block_table],
                &[seq_len],
                &[request_id],
            )?
        } else {
            self.model.forward(
                &input_array,
                &position_array,
                &self.kv_cache,
                &[block_table],
                &[seq_len],
                &[request_id],
            )?
        };

        let request_logits = logits.row(0).to_owned();
        let mut logits_vec = request_logits.to_vec();

        // Apply structured generation constraints
        let constraint = self
            .request_states
            .lock()
            .get(&request_id)
            .and_then(|s| s.params.constraint.clone());

        if let Some(ref constraint_type) = constraint {
            if !matches!(constraint_type, ConstraintType::None) {
                let generator =
                    StructuredGenerator::new(constraint_type.clone(), self.vocabulary.clone());
                let gen_tokens = self
                    .batcher
                    .get_generated_tokens(request_id)
                    .unwrap_or_default();
                let partial = self
                    .tokenizer
                    .decode(&gen_tokens, false)
                    .unwrap_or_default();
                generator.apply_logit_mask(&mut logits_vec, &partial);
            }
        }

        let request_logits = ndarray::Array1::from_vec(logits_vec);
        let temperature = self
            .request_states
            .lock()
            .get(&request_id)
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
            let strategy = crate::sampling::SamplingStrategy::TopP {
                temperature,
                p: request.top_p,
            };
            crate::sampling::sample_token(&request_logits.to_vec(), &strategy)
                .map(|idx| idx as u32)
                .unwrap_or(0)
        };

        self.batcher.update_request(request_id, token)?;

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

        let logprob = self.request_states.lock().get(&request_id).and_then(|s| {
            if s.params.logprobs > 0 {
                Some(compute_logprob(&request_logits.to_vec(), token))
            } else {
                None
            }
        });

        let stream_token = StreamToken {
            request_id,
            token,
            is_final,
            logprob,
        };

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
        }

        Ok(vec![stream_token])
    }
}
