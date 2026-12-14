//! Inference engine sub-module — split out of the original `engine.rs`.
//!
//! Each sub-file adds an `impl InferenceEngine` block. Private helpers are
//! `pub(super)` so siblings and `mod.rs` can call them.

#![allow(unused_imports)]

use crate::errors::{ApiError, ApiResult};
use crate::models::{GenerateOutput, SamplingParams};
use ndarray::Array2;
use rullur_core::{Backend, BackendType, DataType};
use rullur_cpu::CpuBackend;
#[cfg(feature = "cuda")]
use rullur_distributed::NcclBackend;
#[cfg(feature = "cuda")]
use rullur_distributed::NcclId;
use rullur_distributed::{DistributedBackend, HybridParallelManager, ParallelConfig, ProcessGroup};
use rullur_executor::serving_engine::StopReason as ServingStopReason;
use rullur_executor::{
    EngineStats as ServingEngineStats, GenerationOutput, GenerationParams, InferenceSession,
    LoRAAdapter, PagedKVCache, SamplingStrategy, ServableModel, ServingConfig, ServingEngine,
    SpeculativeConfig, SpeculativeGenerator, StreamToken, Vocabulary,
};
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

use super::{
    map_backend_selection, BackendSelection, DistributedInitResult, EngineStats,
    ExecutorStreamEvent, GenerationRequest, GenerationResult, InferenceEngine, LayerBoundary,
    PendingRequest, SessionBackedModel,
};

impl InferenceEngine {
    /// Get vocab size
    pub fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Build a Vocabulary from the engine's tokenizer for structured generation
    pub fn vocabulary(&self) -> rullur_executor::Vocabulary {
        let id_to_token: Vec<String> = (0..self.vocab_size)
            .map(|id| {
                self.tokenizer
                    .id_to_token(id as u32)
                    .unwrap_or_else(|| format!("<unk:{}>", id))
            })
            .collect();
        rullur_executor::Vocabulary::new(id_to_token)
    }

    /// Tokenize text
    pub fn tokenize(&self, text: &str) -> ApiResult<Vec<u32>> {
        self.tokenizer
            .encode(text, false)
            .map_err(|e| ApiError::TokenizationError(e.to_string()))
            .map(|enc| enc.get_ids().to_vec())
    }

    /// Detokenize tokens
    pub fn detokenize(&self, tokens: &[u32]) -> ApiResult<String> {
        self.tokenizer
            .decode(tokens, false)
            .map_err(|e| ApiError::TokenizationError(e.to_string()))
    }

    /// Compute embeddings for a list of input texts.
    ///
    /// Runs the model forward pass for each text and returns the embedding vectors.
    /// Processes texts one at a time (batching can be added later).
    pub fn embed(&self, texts: &[&str]) -> ApiResult<Vec<Vec<f32>>> {
        let session = self.session.as_ref().ok_or_else(|| {
            ApiError::Internal("No model session available for embeddings".to_string())
        })?;

        let mut embeddings = Vec::with_capacity(texts.len());

        for text in texts {
            let tokens = self.tokenize(text)?;
            let seq_len = tokens.len();
            if seq_len == 0 {
                // Return zero embedding for empty input
                let output_size = session
                    .graph()
                    .tensor_shapes
                    .get(&session.output_ids()[0])
                    .ok_or_else(|| ApiError::Internal("No output tensor shape".to_string()))?
                    .size_bytes();
                let dim = output_size / std::mem::size_of::<f32>();
                embeddings.push(vec![0.0f32; dim]);
                continue;
            }

            // Resize buffers for the actual sequence length
            let snapshot = session
                .prepare_for_prefill(seq_len)
                .map_err(|e| ApiError::Internal(format!("prepare_for_prefill failed: {}", e)))?;

            // Set input tokens
            let input_bytes: Vec<u8> = tokens.iter().flat_map(|&id| id.to_le_bytes()).collect();
            session
                .set_input(0, &input_bytes)
                .map_err(|e| ApiError::Internal(format!("Failed to set input: {}", e)))?;

            // Run inference
            session
                .run()
                .map_err(|e| ApiError::Internal(format!("Embedding inference failed: {}", e)))?;

            // Get output
            let output_size = session
                .graph()
                .tensor_shapes
                .get(&session.output_ids()[0])
                .ok_or_else(|| ApiError::Internal("No output tensor shape".to_string()))?
                .size_bytes();
            let mut output_bytes = vec![0u8; output_size];
            session
                .get_output(0, &mut output_bytes)
                .map_err(|e| ApiError::Internal(format!("Failed to get output: {}", e)))?;

            let embedding: Vec<f32> = output_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();

            embeddings.push(embedding);

            // Restore decode shapes for next request
            session
                .restore_decode_shapes(snapshot)
                .map_err(|e| ApiError::Internal(format!("restore_decode_shapes failed: {}", e)))?;
        }

        Ok(embeddings)
    }
}
