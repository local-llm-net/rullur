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
    /// Set the LoRA manager for dynamic adapter serving.
    pub fn set_lora_manager(&self, manager: Arc<std::sync::RwLock<LoRAManager>>) {
        *self.lora_manager.lock() = Some(manager);
    }

    /// Load a LoRA adapter from a directory and register it with the manager.
    ///
    /// Returns the adapter name on success.
    pub fn load_lora_adapter(&self, path: &std::path::Path) -> Result<String> {
        let adapter = LoRAAdapter::load_from_directory(path)?;
        let name = adapter.name.clone();
        let manager = self.lora_manager.lock();
        if let Some(ref mgr) = *manager {
            mgr.write().unwrap().register(adapter);
            Ok(name)
        } else {
            Err(RullurError::InvalidRequest(
                "LoRA manager not initialized. Call set_lora_manager first.".to_string(),
            ))
        }
    }

    /// Unload a LoRA adapter by name.
    pub fn unload_lora_adapter(&self, name: &str) {
        let manager = self.lora_manager.lock();
        if let Some(ref mgr) = *manager {
            mgr.write().unwrap().deactivate(name);
        }
    }

    /// Activate a LoRA adapter for subsequent requests.
    pub fn activate_lora_adapter(&self, name: &str) -> Result<()> {
        let manager = self.lora_manager.lock();
        if let Some(ref mgr) = *manager {
            mgr.write().unwrap().activate(name)
        } else {
            Err(RullurError::InvalidRequest(
                "LoRA manager not initialized. Call set_lora_manager first.".to_string(),
            ))
        }
    }

    /// Get the LoRA manager if set.
    pub fn lora_manager(&self) -> Option<Arc<std::sync::RwLock<LoRAManager>>> {
        self.lora_manager.lock().clone()
    }

    /// List all registered LoRA adapter names.
    pub fn list_lora_adapters(&self) -> Vec<String> {
        let manager = self.lora_manager.lock();
        if let Some(ref mgr) = *manager {
            mgr.read().unwrap().list_adapters()
        } else {
            Vec::new()
        }
    }
}
