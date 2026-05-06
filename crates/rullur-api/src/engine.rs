//! Inference engine
//!
//! Manages model loading and inference execution through a unified ServingEngine
//! with continuous batching, PagedAttention, and streaming support.

use crate::errors::{ApiError, ApiResult};
use crate::models::{GenerateOutput, SamplingParams};
use ndarray::Array2;
use rullur_core::{Backend, BackendType, DataType};
use rullur_cpu::CpuBackend;
#[cfg(feature = "cuda")]
use rullur_distributed::NcclBackend;
#[cfg(feature = "cuda")]
use rullur_distributed::NcclId;
use rullur_distributed::{
    DistributedBackend, HybridParallelManager, ParallelConfig,
    ProcessGroup,
};
use rullur_executor::serving_engine::StopReason as ServingStopReason;
use rullur_executor::{
    InferenceSession, PagedKVCache, SamplingStrategy, ServableModel, ServingConfig, ServingEngine,
    SpeculativeConfig, SpeculativeGenerator,
};
use std::sync::Arc;
use std::time::Instant;
use tokenizers::Tokenizer;
use tokio::sync::mpsc;

/// Backend selection for inference
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BackendSelection {
    Cpu,
    #[cfg(feature = "cuda")]
    Cuda,
    #[cfg(feature = "rocm")]
    Rocm,
    #[cfg(feature = "metal")]
    Metal,
    Auto,
}

/// Engine statistics for /metrics endpoint
#[derive(Debug, Default, Clone)]
pub struct EngineStats {
    pub requests_completed: u64,
    pub requests_failed: u64,
    pub total_generation_time: f64,
    pub total_tokens_generated: u64,
    pub num_running: usize,
    pub num_waiting: usize,
    pub prompt_tokens_processed: u64,
    pub cache_utilization: f32,
}

/// Layer boundary within the compute graph for KV cache interception
#[derive(Debug, Clone)]
#[allow(dead_code)]
struct LayerBoundary {
    /// Index of the pre-attention norm op (start of attention block)
    norm_op_idx: usize,
    /// Index of the K projection op
    k_proj_op_idx: usize,
    /// Index of the V projection op
    v_proj_op_idx: usize,
    /// Index of the RoPE op
    rope_op_idx: usize,
    /// Index of the FlashAttention op
    attention_op_idx: usize,
    /// Output tensor ID of K projection (pre-RoPE)
    k_proj_output: rullur_core::TensorId,
    /// Output tensor ID of V projection
    v_proj_output: rullur_core::TensorId,
    /// Output tensor ID of K after RoPE (k_rope)
    k_rope_output: rullur_core::TensorId,
    /// Output tensor ID of Q after RoPE (q_rope)
    q_rope_output: rullur_core::TensorId,
    /// Output tensor ID of attention output
    attn_output: rullur_core::TensorId,
    /// Number of KV heads in this layer
    num_kv_heads: usize,
    /// Head dimension in this layer
    head_dim: usize,
}

/// Inference model backed by an InferenceSession implementing ServableModel
#[allow(dead_code)]
pub struct SessionBackedModel {
    session: Arc<InferenceSession>,
    vocab_size: usize,
    eos_token_id: u32,
    /// Additional EOS token IDs (e.g., Llama-3.1 has [128001, 128009])
    additional_eos_token_ids: Vec<u32>,
    /// Pre-computed layer boundaries for KV cache interception
    layer_boundaries: Vec<LayerBoundary>,
    /// Number of transformer layers (inferred from graph)
    num_layers: usize,
    /// Number of query attention heads
    num_heads: usize,
    /// Number of KV attention heads (for GQA)
    num_kv_heads: usize,
    /// Head dimension
    head_dim: usize,
    /// Hidden size
    hidden_size: usize,
    /// Distributed backend for TP collectives
    distributed_backend: Option<Arc<dyn DistributedBackend>>,
    /// Tensor-parallel process group
    tp_group: Option<ProcessGroup>,
    /// LoRA manager for dynamic adapter application
    lora_manager: std::sync::Mutex<Option<Arc<std::sync::RwLock<rullur_executor::LoRAManager>>>>,
    /// Currently active LoRA adapter name
    current_adapter: std::sync::Mutex<Option<String>>,
}

#[allow(dead_code)]
impl SessionBackedModel {
    /// Analyze the compute graph to find layer boundaries for KV cache interception
    fn analyze_graph(session: &InferenceSession) -> Vec<LayerBoundary> {
        let ops = &session.graph().ops;
        let mut boundaries = Vec::new();

        // Find all FlashAttention ops
        let attn_ops: Vec<(usize, &rullur_micro_ops::MicroOp)> = ops
            .iter()
            .enumerate()
            .filter(|(_, op)| {
                matches!(
                    op.op_type,
                    rullur_micro_ops::MicroOpType::FlashAttention { .. }
                )
            })
            .collect();

        for (attn_idx, _attn_op) in &attn_ops {
            let attn_op = &ops[*attn_idx];

            // Extract attention parameters
            let (num_kv_heads, head_dim) = match &attn_op.op_type {
                rullur_micro_ops::MicroOpType::FlashAttention {
                    num_kv_heads: Some(nkv),
                    head_dim: hd,
                    ..
                } => (*nkv, *hd),
                rullur_micro_ops::MicroOpType::FlashAttention {
                    num_heads: nh,
                    head_dim: hd,
                    ..
                } => (*nh, *hd),
                _ => continue,
            };

            // FlashAttention inputs: [q_rope, k_rope, v_proj]
            // The V input (index 2) is the v_proj output
            let v_proj_output = attn_op.inputs[2];

            // RoPE outputs: [q_rope, k_rope]
            // RoPE inputs: [q_proj, k_proj]
            // Find the RoPE op just before this attention
            let rope_idx = ops[..*attn_idx]
                .iter()
                .enumerate()
                .rev()
                .find(|(_, op)| matches!(op.op_type, rullur_micro_ops::MicroOpType::RoPE { .. }))
                .map(|(idx, _)| idx);

            let (k_proj_output, k_rope_output, q_rope_output, rope_idx) = if let Some(ri) = rope_idx
            {
                let rope_op = &ops[ri];
                let k_proj_output = rope_op.inputs[1]; // RoPE input[1] = k_proj
                let k_rope_output = rope_op.outputs[1]; // RoPE output[1] = k_rope
                let q_rope_output = rope_op.outputs[0]; // RoPE output[0] = q_rope
                (k_proj_output, k_rope_output, q_rope_output, ri)
            } else {
                continue;
            };

            // Find K projection Gemm: its output is k_proj_output
            let k_proj_op_idx = ops[..rope_idx]
                .iter()
                .enumerate()
                .rev()
                .find(|(_, op)| {
                    if let rullur_micro_ops::MicroOpType::Gemm { .. } = op.op_type {
                        op.outputs.contains(&k_proj_output)
                    } else {
                        false
                    }
                })
                .map(|(idx, _)| idx)
                .unwrap_or(0);

            // Find V projection Gemm: its output is v_proj_output
            let v_proj_op_idx = ops[..rope_idx]
                .iter()
                .enumerate()
                .rev()
                .find(|(_, op)| {
                    if let rullur_micro_ops::MicroOpType::Gemm { .. } = op.op_type {
                        op.outputs.contains(&v_proj_output)
                    } else {
                        false
                    }
                })
                .map(|(idx, _)| idx)
                .unwrap_or(0);

            // Find pre-attention norm: walk backward from k_proj to find RmsNorm
            let norm_op_idx = ops[..k_proj_op_idx]
                .iter()
                .enumerate()
                .rev()
                .find(|(_, op)| matches!(op.op_type, rullur_micro_ops::MicroOpType::RmsNorm { .. }))
                .map(|(idx, _)| idx)
                .unwrap_or(0);

            // Attention output is the first output of the FlashAttention op
            let attn_output = attn_op.outputs[0];

            boundaries.push(LayerBoundary {
                norm_op_idx,
                k_proj_op_idx,
                v_proj_op_idx,
                rope_op_idx: rope_idx,
                attention_op_idx: *attn_idx,
                k_proj_output,
                v_proj_output,
                k_rope_output,
                q_rope_output,
                attn_output,
                num_kv_heads,
                head_dim,
            });
        }

        boundaries
    }

    /// Extract K/V tensors from executor buffers after prefill and save to PagedKVCache
    fn extract_and_save_kv(
        &self,
        kv_cache: &PagedKVCache,
        request_ids: &[rullur_executor::paged_attention::block_manager::RequestId],
        _seq_len: usize,
    ) -> rullur_core::Result<()> {
        let kv_hidden = self.num_kv_heads * self.head_dim;

        for (layer_idx, boundary) in self.layer_boundaries.iter().enumerate() {
            // Get the shape of K_rope and V projection outputs
            let k_shape = self.session.tensor_shape(boundary.k_rope_output);
            let v_shape = self.session.tensor_shape(boundary.v_proj_output);

            if k_shape.is_none() || v_shape.is_none() {
                tracing::warn!("Missing shape for K/V output at layer {}", layer_idx);
                continue;
            }
            let k_shape = k_shape.unwrap();
            let v_shape = v_shape.unwrap();

            // Read K_rope output from executor
            let k_size = k_shape.size_bytes();
            let mut k_bytes = vec![0u8; k_size];
            self.session
                .get_tensor_data(boundary.k_rope_output, &mut k_bytes)
                .map_err(|e| {
                    rullur_core::RullurError::Backend(format!(
                        "Failed to read K_rope layer {}: {}",
                        layer_idx, e
                    ))
                })?;

            let k_data: Vec<f32> = k_bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();

            // Read V proj output from executor
            let v_size = v_shape.size_bytes();
            let mut v_bytes = vec![0u8; v_size];
            self.session
                .get_tensor_data(boundary.v_proj_output, &mut v_bytes)
                .map_err(|e| {
                    rullur_core::RullurError::Backend(format!(
                        "Failed to read V_proj layer {}: {}",
                        layer_idx, e
                    ))
                })?;

            let v_data: Vec<f32> = v_bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();

            // Reshape from flat -> [seq_len, num_kv_heads, head_dim]
            let actual_k_seq = k_data.len() / kv_hidden;
            let actual_v_seq = v_data.len() / kv_hidden;

            let k_array = ndarray::Array3::from_shape_vec(
                (actual_k_seq, self.num_kv_heads, self.head_dim),
                k_data,
            )
            .map_err(|e| {
                rullur_core::RullurError::Backend(format!(
                    "Failed to reshape K layer {}: {}",
                    layer_idx, e
                ))
            })?;

            let v_array = ndarray::Array3::from_shape_vec(
                (actual_v_seq, self.num_kv_heads, self.head_dim),
                v_data,
            )
            .map_err(|e| {
                rullur_core::RullurError::Backend(format!(
                    "Failed to reshape V layer {}: {}",
                    layer_idx, e
                ))
            })?;

            // Save K/V to PagedKVCache for each request
            for request_id in request_ids {
                kv_cache
                    .append(*request_id, layer_idx, &k_array, &v_array)
                    .map_err(|e| {
                        rullur_core::RullurError::Backend(format!(
                            "Failed to append KV cache layer {}: {}",
                            layer_idx, e
                        ))
                    })?;
            }
        }

        Ok(())
    }

    /// Decode step with KV cache injection
    ///
    /// Executes the model layer-by-layer, injecting cached K/V from PagedKVCache
    /// into each attention layer so the model attends over the full context.
    ///
    /// For the first token (total_seq_len == 1), runs the full model normally
    /// since there's no past context to inject.
    fn decode_with_kv_cache(
        &self,
        kv_cache: &PagedKVCache,
        request_ids: &[rullur_executor::paged_attention::block_manager::RequestId],
        total_seq_len: usize,
    ) -> rullur_core::Result<()> {
        if self.layer_boundaries.is_empty() || request_ids.is_empty() {
            self.session.run().map_err(|e| {
                rullur_core::RullurError::Backend(format!("Decode run failed: {}", e))
            })?;
            return Ok(());
        }

        // First token: no past context, run normally and save K/V
        if total_seq_len <= 1 {
            self.session.run().map_err(|e| {
                rullur_core::RullurError::Backend(format!("First token run failed: {}", e))
            })?;
            self.extract_and_save_kv(kv_cache, request_ids, 1)?;
            return Ok(());
        }

        let request_id = request_ids[0];
        let kv_hidden = self.num_kv_heads * self.head_dim;
        let num_layers = self.layer_boundaries.len();
        let num_ops = self.session.num_ops();

        // For each layer, we execute in three phases:
        // Phase 1: Run from layer_start through RoPE (produces q_rope, k_rope, v_proj)
        // Phase 2: Inject cached K/V, resize buffers, set seq_len, run FlashAttention
        // Phase 3: Resize K/V buffers back, run rest of layer (output proj + residual + MLP + residual)
        let layer_ends: Vec<usize> = self
            .layer_boundaries
            .iter()
            .enumerate()
            .map(|(i, _)| {
                if i + 1 < num_layers {
                    self.layer_boundaries[i + 1].norm_op_idx
                } else {
                    num_ops
                }
            })
            .collect();

        for (layer_idx, boundary) in self.layer_boundaries.iter().enumerate() {
            let layer_start = boundary.norm_op_idx;
            let rope_end = boundary.rope_op_idx + 1; // inclusive end → exclusive: +1
            let attn_idx = boundary.attention_op_idx;
            let layer_end = layer_ends[layer_idx]; // exclusive

            // Phase 1: Run ops from layer_start through RoPE
            self.session.run_range(layer_start, rope_end).map_err(|e| {
                rullur_core::RullurError::Backend(format!(
                    "Decode phase1 layer {} run {}..{} failed: {}",
                    layer_idx, layer_start, rope_end, e
                ))
            })?;

            // Read new K_rope and V_proj from executor buffers
            let new_k_data = {
                let k_shape = self.session.tensor_shape(boundary.k_rope_output);
                let k_size = k_shape.map(|s| s.size_bytes()).unwrap_or(kv_hidden * 4);
                let mut k_bytes = vec![0u8; k_size];
                self.session
                    .get_tensor_data(boundary.k_rope_output, &mut k_bytes)
                    .map_err(|e| {
                        rullur_core::RullurError::Backend(format!(
                            "Failed to read K_rope layer {}: {}",
                            layer_idx, e
                        ))
                    })?;
                k_bytes
                    .chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect::<Vec<f32>>()
            };

            let new_v_data = {
                let v_shape = self.session.tensor_shape(boundary.v_proj_output);
                let v_size = v_shape.map(|s| s.size_bytes()).unwrap_or(kv_hidden * 4);
                let mut v_bytes = vec![0u8; v_size];
                self.session
                    .get_tensor_data(boundary.v_proj_output, &mut v_bytes)
                    .map_err(|e| {
                        rullur_core::RullurError::Backend(format!(
                            "Failed to read V_proj layer {}: {}",
                            layer_idx, e
                        ))
                    })?;
                v_bytes
                    .chunks_exact(4)
                    .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                    .collect::<Vec<f32>>()
            };

            // Save new K/V to PagedKVCache
            let new_k_seq = new_k_data.len() / kv_hidden;
            let new_v_seq = new_v_data.len() / kv_hidden;
            let new_k_array = ndarray::Array3::from_shape_vec(
                (new_k_seq, self.num_kv_heads, self.head_dim),
                new_k_data,
            )
            .map_err(|e| {
                rullur_core::RullurError::Backend(format!(
                    "Failed to reshape new K layer {}: {}",
                    layer_idx, e
                ))
            })?;
            let new_v_array = ndarray::Array3::from_shape_vec(
                (new_v_seq, self.num_kv_heads, self.head_dim),
                new_v_data,
            )
            .map_err(|e| {
                rullur_core::RullurError::Backend(format!(
                    "Failed to reshape new V layer {}: {}",
                    layer_idx, e
                ))
            })?;
            kv_cache
                .append(request_id, layer_idx, &new_k_array, &new_v_array)
                .map_err(|e| {
                    rullur_core::RullurError::Backend(format!(
                        "Failed to append KV cache layer {}: {}",
                        layer_idx, e
                    ))
                })?;

            // Load full cached K/V from PagedKVCache
            let (cached_k, cached_v) = kv_cache.get(request_id, layer_idx).map_err(|e| {
                rullur_core::RullurError::Backend(format!(
                    "Failed to get KV cache layer {}: {}",
                    layer_idx, e
                ))
            })?;

            // Concatenate cached + new K/V into flat f32 buffers
            // cached_k shape: [total_seq_len, num_kv_heads, head_dim]
            // After append above, total_seq_len includes the new token
            let concat_k: Vec<f32> = cached_k
                .as_slice()
                .ok_or_else(|| {
                    rullur_core::RullurError::Backend(format!(
                        "Failed to flatten cached K layer {}",
                        layer_idx
                    ))
                })?
                .to_vec();
            let concat_v: Vec<f32> = cached_v
                .as_slice()
                .ok_or_else(|| {
                    rullur_core::RullurError::Backend(format!(
                        "Failed to flatten cached V layer {}",
                        layer_idx
                    ))
                })?
                .to_vec();

            let total_k_len = concat_k.len();
            let _total_v_len = concat_v.len();
            let cached_seq_len = total_k_len / kv_hidden;

            // Resize K_rope and V_proj buffers to hold full sequence
            // Shape: [1, cached_seq_len, kv_hidden] (3D) to match graph convention
            let k_new_shape = rullur_core::TensorShape::new(
                vec![1, cached_seq_len, kv_hidden],
                rullur_core::DataType::F32,
            );
            let v_new_shape = rullur_core::TensorShape::new(
                vec![1, cached_seq_len, kv_hidden],
                rullur_core::DataType::F32,
            );
            self.session
                .resize_buffer(boundary.k_rope_output, k_new_shape.clone())?;
            self.session
                .resize_buffer(boundary.v_proj_output, v_new_shape.clone())?;

            // Write concatenated K/V data into the resized buffers
            let k_bytes: Vec<u8> = concat_k.iter().flat_map(|f| f.to_le_bytes()).collect();
            let v_bytes: Vec<u8> = concat_v.iter().flat_map(|f| f.to_le_bytes()).collect();
            self.session
                .set_tensor_data(boundary.k_rope_output, &k_bytes)?;
            self.session
                .set_tensor_data(boundary.v_proj_output, &v_bytes)?;

            // Set attention seq_len to full sequence length for this layer
            {
                let mut graph = self.session.graph_mut();
                for op in &mut graph.ops {
                    if let rullur_micro_ops::MicroOpType::FlashAttention {
                        seq_len: ref mut sl,
                        ..
                    } = op.op_type
                    {
                        if op.outputs.contains(&boundary.attn_output) {
                            *sl = cached_seq_len;
                        }
                    }
                    // Also handle Attention ops (non-flash variant)
                    if let rullur_micro_ops::MicroOpType::Attention {
                        seq_len: ref mut sl,
                        ..
                    } = op.op_type
                    {
                        if op.outputs.contains(&boundary.attn_output) {
                            *sl = cached_seq_len;
                        }
                    }
                }
            }

            // Phase 2: Run FlashAttention with full-context K/V
            self.session
                .run_range(attn_idx, attn_idx + 1)
                .map_err(|e| {
                    rullur_core::RullurError::Backend(format!(
                        "Decode attention layer {} run {}..{} failed: {}",
                        layer_idx,
                        attn_idx,
                        attn_idx + 1,
                        e
                    ))
                })?;

            // Phase 3: Resize K/V buffers back to decode shape
            let k_decode_shape =
                rullur_core::TensorShape::new(vec![1, 1, kv_hidden], rullur_core::DataType::F32);
            let v_decode_shape =
                rullur_core::TensorShape::new(vec![1, 1, kv_hidden], rullur_core::DataType::F32);
            self.session
                .resize_buffer(boundary.k_rope_output, k_decode_shape)?;
            self.session
                .resize_buffer(boundary.v_proj_output, v_decode_shape)?;

            // Reset attention seq_len back to 1
            {
                let mut graph = self.session.graph_mut();
                for op in &mut graph.ops {
                    if let rullur_micro_ops::MicroOpType::FlashAttention {
                        seq_len: ref mut sl,
                        ..
                    } = op.op_type
                    {
                        if op.outputs.contains(&boundary.attn_output) {
                            *sl = 1;
                        }
                    }
                    if let rullur_micro_ops::MicroOpType::Attention {
                        seq_len: ref mut sl,
                        ..
                    } = op.op_type
                    {
                        if op.outputs.contains(&boundary.attn_output) {
                            *sl = 1;
                        }
                    }
                }
            }

            // Run the rest of the layer (output projection + residual + MLP + residual)
            self.session
                .run_range(attn_idx + 1, layer_end)
                .map_err(|e| {
                    rullur_core::RullurError::Backend(format!(
                        "Decode phase3 layer {} run {}..{} failed: {}",
                        layer_idx,
                        attn_idx + 1,
                        layer_end,
                        e
                    ))
                })?;
        }

        // TP all-reduce placeholder after full layer-by-layer decode
        if self.distributed_backend.is_some() && self.tp_group.is_some() {
            tracing::info!("TP all-reduce would run here after decode_with_kv_cache");
        }

        Ok(())
    }

    /// Set the LoRA manager for dynamic adapter application.
    pub fn set_lora_manager(&self, manager: Arc<std::sync::RwLock<rullur_executor::LoRAManager>>) {
        *self.lora_manager.lock().unwrap() = Some(manager);
    }

    /// Set the currently active LoRA adapter by name.
    ///
    /// The adapter must have been loaded into the LoRA manager first.
    pub fn set_current_adapter(&self, adapter_name: Option<String>) {
        *self.current_adapter.lock().unwrap() = adapter_name.clone();
        if let Some(name) = adapter_name {
            if let Ok(mgr) = self.lora_manager.lock() {
                if let Some(manager) = mgr.as_ref() {
                    let _ = manager.write().unwrap().activate(&name);
                }
            }
        }
    }

    /// Get the currently active LoRA adapter name.
    pub fn current_adapter(&self) -> Option<String> {
        self.current_adapter.lock().unwrap().clone()
    }
}

impl ServableModel for SessionBackedModel {
    fn set_current_adapter(&self, adapter_name: Option<String>) {
        self.set_current_adapter(adapter_name);
    }

    fn forward(
        &self,
        input_ids: &Array2<u32>,
        positions: &Array2<u32>,
        _kv_cache: &PagedKVCache,
        _block_tables: &[Vec<usize>],
        seq_lens: &[usize],
        _request_ids: &[rullur_executor::paged_attention::block_manager::RequestId],
    ) -> rullur_core::Result<Array2<f32>> {
        let _batch_size = input_ids.shape()[0];
        let seq_len = input_ids.shape()[1];
        let is_prefill = seq_len > 1;

        let total_seq_len = if is_prefill {
            seq_len
        } else {
            seq_lens.first().copied().unwrap_or(seq_len)
        };

        // Set input token IDs
        let input_bytes: Vec<u8> = input_ids.iter().flat_map(|&id| id.to_le_bytes()).collect();
        self.session.set_input(0, &input_bytes).map_err(|e| {
            rullur_core::RullurError::Backend(format!("Failed to set input_ids: {}", e))
        })?;

        // Set position IDs if the graph has a second input
        if self.session.input_ids().len() > 1 {
            let pos_bytes: Vec<u8> = positions.iter().flat_map(|&p| p.to_le_bytes()).collect();
            self.session.set_input(1, &pos_bytes).map_err(|e| {
                rullur_core::RullurError::Backend(format!("Failed to set positions: {}", e))
            })?;
        }

        if is_prefill {
            // ===== BATCHED PREFILL: Process all prompt tokens =====
            let snapshot = self.session.prepare_for_prefill(seq_len).map_err(|e| {
                rullur_core::RullurError::Backend(format!("prepare_for_prefill failed: {}", e))
            })?;

            self.session.run().map_err(|e| {
                rullur_core::RullurError::Backend(format!("Prefill run failed: {}", e))
            })?;

            // TP all-reduce placeholder after prefill forward
            if self.distributed_backend.is_some() && self.tp_group.is_some() {
                tracing::info!("TP all-reduce would run here on prefill output");
            }

            // Extract output logits — only need the last token's logits
            let output_size = {
                let graph = self.session.graph();
                let output_shape = graph
                    .tensor_shapes
                    .get(&self.session.output_ids()[0])
                    .ok_or_else(|| {
                        rullur_core::RullurError::Backend("No output tensor shape".to_string())
                    })?;
                output_shape.size_bytes()
            };
            let mut output_bytes = vec![0u8; output_size];
            self.session.get_output(0, &mut output_bytes).map_err(|e| {
                rullur_core::RullurError::Backend(format!("Failed to get output: {}", e))
            })?;

            let output_f32: Vec<f32> = output_bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();

            self.session.restore_decode_shapes(snapshot).map_err(|e| {
                rullur_core::RullurError::Backend(format!("restore_decode_shapes failed: {}", e))
            })?;

            let vocab_size = self.vocab_size;
            let total_elements = output_f32.len();
            let last_token_logits_start = total_elements.saturating_sub(vocab_size);

            let logits: Vec<f32> = output_f32[last_token_logits_start..].to_vec();
            ndarray::Array2::from_shape_vec((1, vocab_size), logits).map_err(|e| {
                rullur_core::RullurError::Backend(format!("Failed to reshape output: {}", e))
            })
        } else {
            // ===== DECODE: GPU KV cache handled automatically by CudaBackend =====
            let start_pos = total_seq_len.saturating_sub(1);
            self.session.set_rope_start_pos(start_pos);

            self.session.run().map_err(|e| {
                rullur_core::RullurError::Backend(format!("Decode run failed: {}", e))
            })?;

            // TP all-reduce placeholder after decode forward
            if self.distributed_backend.is_some() && self.tp_group.is_some() {
                tracing::info!("TP all-reduce would run here on decode output");
            }

            let output_size = {
                let graph = self.session.graph();
                let output_shape = graph
                    .tensor_shapes
                    .get(&self.session.output_ids()[0])
                    .ok_or_else(|| {
                        rullur_core::RullurError::Backend("No output tensor shape".to_string())
                    })?;
                output_shape.size_bytes()
            };
            let mut output_bytes = vec![0u8; output_size];
            self.session.get_output(0, &mut output_bytes).map_err(|e| {
                rullur_core::RullurError::Backend(format!("Failed to get output: {}", e))
            })?;

            let output_f32: Vec<f32> = output_bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();

            let vocab_size = self.vocab_size;
            ndarray::Array2::from_shape_vec((1, vocab_size), output_f32).map_err(|e| {
                rullur_core::RullurError::Backend(format!("Failed to reshape output: {}", e))
            })
        }
    }

    fn forward_decode(
        &self,
        input_ids: &Array2<u32>,
        positions: &Array2<u32>,
        _kv_cache: &PagedKVCache,
        _block_tables: &[Vec<usize>],
        seq_lens: &[usize],
        _request_ids: &[rullur_executor::paged_attention::block_manager::RequestId],
    ) -> rullur_core::Result<Array2<f32>> {
        let batch_size = input_ids.shape()[0];
        let seq_len = input_ids.shape()[1];
        let total_seq_len = seq_lens.first().copied().unwrap_or(seq_len);

        // Set input token IDs
        let input_bytes: Vec<u8> = input_ids.iter().flat_map(|&id| id.to_le_bytes()).collect();
        self.session.set_input(0, &input_bytes).map_err(|e| {
            rullur_core::RullurError::Backend(format!("Failed to set input_ids: {}", e))
        })?;

        // Set position IDs if the graph has a second input
        if self.session.input_ids().len() > 1 {
            let pos_bytes: Vec<u8> = positions.iter().flat_map(|&p| p.to_le_bytes()).collect();
            self.session.set_input(1, &pos_bytes).map_err(|e| {
                rullur_core::RullurError::Backend(format!("Failed to set positions: {}", e))
            })?;
        }

        // Decode: GPU KV cache handled automatically by CudaBackend
        let start_pos = total_seq_len.saturating_sub(1);
        self.session.set_rope_start_pos(start_pos);
        self.session.set_attention_seq_len(total_seq_len);

        // Use CUDA graph replay when enabled (static-shape decode step)
        self.session.run_with_graph(batch_size).map_err(|e| {
            rullur_core::RullurError::Backend(format!("Decode run_with_graph failed: {}", e))
        })?;

        // TP all-reduce placeholder after decode forward
        if self.distributed_backend.is_some() && self.tp_group.is_some() {
            tracing::info!("TP all-reduce would run here on decode output");
        }

        let output_size = {
            let graph = self.session.graph();
            let output_shape = graph
                .tensor_shapes
                .get(&self.session.output_ids()[0])
                .ok_or_else(|| {
                    rullur_core::RullurError::Backend("No output tensor shape".to_string())
                })?;
            output_shape.size_bytes()
        };
        let mut output_bytes = vec![0u8; output_size];
        self.session.get_output(0, &mut output_bytes).map_err(|e| {
            rullur_core::RullurError::Backend(format!("Failed to get output: {}", e))
        })?;

        let output_f32: Vec<f32> = output_bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        let vocab_size = self.vocab_size;
        ndarray::Array2::from_shape_vec((batch_size, vocab_size), output_f32).map_err(|e| {
            rullur_core::RullurError::Backend(format!("Failed to reshape output: {}", e))
        })
    }

    fn vocab_size(&self) -> usize {
        self.vocab_size
    }

    fn eos_token_ids(&self) -> Vec<u32> {
        let mut ids = vec![self.eos_token_id];
        ids.extend(&self.additional_eos_token_ids);
        ids
    }
}

/// Inference engine
///
/// Primary interface between HTTP API handlers and the execution backend.
/// Uses ServingEngine for continuous batching with PagedAttention when a model
/// is loaded. Falls back to placeholder mode when no model is available.
#[allow(dead_code)]
pub struct InferenceEngine {
    model_name: String,
    tokenizer: Arc<tokenizers::Tokenizer>,
    backend: Arc<dyn Backend>,
    backend_type: BackendSelection,
    allow_placeholder: bool,
    stats: parking_lot::RwLock<EngineStats>,
    vocab_size: usize,
    eos_token_id: u32,
    /// Additional EOS token IDs (e.g., Llama-3.1 uses both 128001 and 128009)
    additional_eos_token_ids: Vec<u32>,
    /// BOS token ID (e.g., 128000 for Llama-3, 1 for Llama-2)
    bos_token_id: Option<u32>,

    /// ServingEngine for continuous batching (set when model is loaded)
    serving_engine: Option<Arc<ServingEngine<SessionBackedModel>>>,

    /// Channel for submitting generation requests to the step loop
    request_tx: Option<mpsc::UnboundedSender<GenerationRequest>>,

    /// Background step loop handle
    step_loop_handle: Option<tokio::task::JoinHandle<()>>,

    /// Shutdown flag for the step loop
    shutdown_flag: Arc<std::sync::atomic::AtomicBool>,

    /// Raw inference session (used for embeddings and direct inference)
    session: Option<Arc<InferenceSession>>,

    /// Optional draft model session for speculative decoding
    draft_session: Option<Arc<InferenceSession>>,

    /// Speculative generator (initialized when draft model is available)
    speculative: Option<parking_lot::Mutex<SpeculativeGenerator>>,

    /// Distributed parallel configuration (TP / PP / DP)
    parallel_config: Option<rullur_distributed::ParallelConfig>,

    /// Tensor-parallel rank (0 if not distributed)
    tp_rank: usize,

    /// Pipeline-parallel rank (0 if not distributed)
    pp_rank: usize,

    /// Distributed backend for TP/PP/DP collectives
    distributed_backend: Option<Arc<dyn DistributedBackend>>,

    /// Hybrid parallel manager (coordinates TP + PP + DP)
    hybrid_manager: Option<Arc<HybridParallelManager>>,

    /// Data type for inference (F32, F16, BF16)
    dtype: DataType,
}

/// Internal generation request
struct GenerationRequest {
    prompt_tokens: Vec<u32>,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    logprobs: usize,
    /// Optional constraint for structured generation (regex, JSON schema, etc.)
    constraint: Option<rullur_executor::ConstraintType>,
    /// Optional LoRA adapter name for this generation
    lora_adapter: Option<String>,
    result_tx: tokio::sync::oneshot::Sender<GenerationResult>,
    /// Optional streaming channel for token-by-token delivery
    stream_tx: Option<mpsc::Sender<ExecutorStreamEvent>>,
}

/// Internal generation result
struct GenerationResult {
    tokens: Vec<u32>,
    finish_reason: String,
    logprobs: Vec<f32>,
}

/// Tracks a pending request in the step loop
struct PendingRequest {
    result_tx: tokio::sync::oneshot::Sender<GenerationResult>,
    stream_tx: Option<mpsc::Sender<ExecutorStreamEvent>>,
    position: usize,
    logprobs: Vec<f32>,
}

/// Return type for `InferenceEngine::try_init_distributed` to avoid clippy::type_complexity.
type DistributedInitResult = (
    Option<Arc<dyn DistributedBackend>>,
    Option<Arc<HybridParallelManager>>,
    Option<ParallelConfig>,
    usize,
    usize,
);

impl InferenceEngine {
    /// Create a new inference engine without a loaded model
    pub fn new(
        model_name: String,
        tokenizer_path: &str,
        backend_type: BackendSelection,
        allow_placeholder: bool,
        dtype: DataType,
    ) -> ApiResult<Self> {
        let tokenizer_raw = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| ApiError::Internal(format!("Failed to load tokenizer: {}", e)))?;

        let backend = Self::create_backend(backend_type)?;
        let vocab_size = tokenizer_raw.get_vocab_size(true);

        // Read EOS token: try Llama-3/3.1 tokens first, then legacy tokens
        let eos_token_id = tokenizer_raw
            .token_to_id("<|end_of_text|>")
            .or_else(|| tokenizer_raw.token_to_id("</s>"))
            .unwrap_or(2);

        // Additional EOS tokens for multi-EOS models (e.g., Llama-3.1 has <|eot_id|>)
        let additional_eos_token_ids: Vec<u32> = [tokenizer_raw.token_to_id("<|eot_id|>")]
            .into_iter()
            .flatten()
            .collect();

        // Read BOS token: try Llama-3/3.1 tokens first, then legacy tokens
        let bos_token_id = tokenizer_raw
            .token_to_id("<|begin_of_text|>")
            .or_else(|| tokenizer_raw.token_to_id("<s>"));

        if !additional_eos_token_ids.is_empty() {
            tracing::info!(
                "EOS token ID: {}, additional EOS tokens: {:?}, BOS token ID: {:?}",
                eos_token_id,
                additional_eos_token_ids,
                bos_token_id
            );
        }

        let tokenizer = Arc::new(tokenizer_raw);

        let (distributed_backend, hybrid_manager, parallel_config, tp_rank, pp_rank) =
            Self::try_init_distributed();

        Ok(Self {
            model_name,
            tokenizer,
            backend,
            backend_type,
            allow_placeholder,
            stats: parking_lot::RwLock::new(EngineStats::default()),
            vocab_size,
            eos_token_id,
            additional_eos_token_ids,
            bos_token_id,
            serving_engine: None,
            request_tx: None,
            step_loop_handle: None,
            shutdown_flag: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            session: None,
            draft_session: None,
            speculative: None,
            parallel_config,
            tp_rank,
            pp_rank,
            distributed_backend,
            hybrid_manager,
            dtype,
        })
    }

    /// Create engine with a pre-loaded inference session
    pub fn with_session(
        model_name: String,
        tokenizer_path: &str,
        session: Arc<InferenceSession>,
        max_seq_len: usize,
        eos_token_id_override: Option<u32>,
        dtype: DataType,
    ) -> ApiResult<Self> {
        Self::with_draft_session(
            model_name,
            tokenizer_path,
            session,
            None,
            max_seq_len,
            eos_token_id_override,
            dtype,
        )
    }

    /// Create engine with target and optional draft inference session
    pub fn with_draft_session(
        model_name: String,
        tokenizer_path: &str,
        session: Arc<InferenceSession>,
        draft_session: Option<Arc<InferenceSession>>,
        max_seq_len: usize,
        eos_token_id_override: Option<u32>,
        dtype: DataType,
    ) -> ApiResult<Self> {
        let tokenizer_raw = Tokenizer::from_file(tokenizer_path)
            .map_err(|e| ApiError::Internal(format!("Failed to load tokenizer: {}", e)))?;

        let vocab_size = tokenizer_raw.get_vocab_size(true);

        // Read EOS token: use override if provided, otherwise try Llama-3/3.1 tokens, then legacy
        let eos_token_id = eos_token_id_override
            .or_else(|| tokenizer_raw.token_to_id("<|end_of_text|>"))
            .or_else(|| tokenizer_raw.token_to_id("</s>"))
            .unwrap_or(2);

        // Additional EOS tokens for multi-EOS models (e.g., Llama-3.1 has <|eot_id|>)
        let additional_eos_token_ids: Vec<u32> = [tokenizer_raw.token_to_id("<|eot_id|>")]
            .into_iter()
            .flatten()
            .collect();

        // Read BOS token: try Llama-3/3.1 tokens first, then legacy tokens
        let bos_token_id = tokenizer_raw
            .token_to_id("<|begin_of_text|>")
            .or_else(|| tokenizer_raw.token_to_id("<s>"));

        tracing::info!(
            "Token config: EOS={}, additional EOS={:?}, BOS={:?}",
            eos_token_id,
            additional_eos_token_ids,
            bos_token_id
        );

        let backend = session.backend();
        let backend_type = map_backend_selection(session.backend_type());

        let (distributed_backend, hybrid_manager, parallel_config, tp_rank, pp_rank) =
            Self::try_init_distributed();
        let tp_group = hybrid_manager
            .as_ref()
            .and_then(|m| m.groups().tp_group_for_rank(m.rank()).copied());

        // Derive model config from the compute graph
        let num_layers = Self::infer_num_layers(&session);
        let num_heads = Self::infer_num_heads(&session);
        let num_kv_heads = Self::infer_num_kv_heads(&session);
        let head_dim = Self::infer_head_dim(&session);

        // Analyze graph for layer boundaries (KV cache interception points)
        let layer_boundaries = SessionBackedModel::analyze_graph(&session);
        let hidden_size = num_heads * head_dim;

        tracing::info!(
            "Inferred model config: {} layers, {} heads, {} kv_heads, head_dim={}, hidden={}, {} layer boundaries found",
            num_layers, num_heads, num_kv_heads, head_dim, hidden_size, layer_boundaries.len()
        );

        // Initialize GPU-resident KV cache for autoregressive generation.
        // This eliminates host↔device copies on every attention layer.
        backend
            .init_kv_cache(num_layers, 32, max_seq_len, num_kv_heads, head_dim)
            .map_err(|e| ApiError::Internal(format!("Failed to initialize KV cache: {}", e)))?;
        tracing::info!(
            "GPU-resident KV cache initialized: {} layers, batch=32, seq_len={}",
            num_layers,
            max_seq_len
        );

        // Enable CUDA graph capture on Ampere+ GPUs for static-shape decode steps.
        #[cfg(feature = "cuda")]
        {
            if let Some(cuda_backend) = backend.as_any().downcast_ref::<rullur_cuda::CudaBackend>()
            {
                if cuda_backend.backend_type().is_cuda() && cuda_backend.sm_version() >= 80 {
                    cuda_backend.set_graph_capture_enabled(true);
                    tracing::info!(
                        "CUDA graph capture enabled for decode steps (SM{}+)",
                        cuda_backend.sm_version()
                    );
                }
            }
        }

        let serving_config = ServingConfig {
            max_batch_size: 32,
            max_tokens_per_batch: 4096,
            block_size: 16,
            max_blocks: 1024,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            offload_config: Some(rullur_executor::OffloadConfig::default()),
            max_seq_len,
            request_timeout_secs: 600,
            bos_token_id,
            prepend_bos: bos_token_id.is_some(),
            turboquant_config: None,
            chunk_size: 512,
            dtype,
            draft_model_path: None,
            use_cuda_graphs: {
                #[cfg(feature = "cuda")]
                {
                    backend.backend_type().is_cuda()
                }
                #[cfg(not(feature = "cuda"))]
                {
                    false
                }
            },
            multi_step_size: 3,
            fp8_kv_cache: false,
            n_speculate: 4,
            disaggregated_config: None,
        };

        let model = SessionBackedModel {
            session: session.clone(),
            vocab_size,
            eos_token_id,
            additional_eos_token_ids: additional_eos_token_ids.clone(),
            layer_boundaries,
            num_layers,
            num_heads,
            num_kv_heads,
            head_dim,
            hidden_size,
            distributed_backend: distributed_backend.clone(),
            tp_group,
            lora_manager: std::sync::Mutex::new(None),
            current_adapter: std::sync::Mutex::new(None),
        };

        // Wrap draft session as a ServableModel if available
        let draft_model: Option<Arc<dyn ServableModel>> = draft_session.as_ref().map(|draft| {
            let draft_layer_boundaries = SessionBackedModel::analyze_graph(draft);
            let draft_num_layers = Self::infer_num_layers(draft);
            let draft_num_heads = Self::infer_num_heads(draft);
            let draft_num_kv_heads = Self::infer_num_kv_heads(draft);
            let draft_head_dim = Self::infer_head_dim(draft);
            let draft_hidden_size = draft_num_heads * draft_head_dim;

            Arc::new(SessionBackedModel {
                session: draft.clone(),
                vocab_size,
                eos_token_id,
                additional_eos_token_ids: additional_eos_token_ids.clone(),
                layer_boundaries: draft_layer_boundaries,
                num_layers: draft_num_layers,
                num_heads: draft_num_heads,
                num_kv_heads: draft_num_kv_heads,
                head_dim: draft_head_dim,
                hidden_size: draft_hidden_size,
                distributed_backend: distributed_backend.clone(),
                tp_group,
                lora_manager: std::sync::Mutex::new(None),
                current_adapter: std::sync::Mutex::new(None),
            }) as Arc<dyn ServableModel>
        });

        let tokenizer = Arc::new(tokenizer_raw);
        let serving_engine = Arc::new(
            ServingEngine::new(model, tokenizer.clone(), serving_config, draft_model).map_err(
                |e| ApiError::Internal(format!("Failed to create serving engine: {}", e)),
            )?,
        );

        let (request_tx, request_rx) = mpsc::unbounded_channel::<GenerationRequest>();
        let shutdown_flag = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let shutdown_flag_clone = shutdown_flag.clone();

        // Start the background step loop on a dedicated OS thread
        // to avoid Tokio scheduler interference and enable true CPU-GPU overlap.
        let engine_clone = serving_engine.clone();
        let step_handle = tokio::task::spawn_blocking(move || {
            Self::run_step_loop_blocking(engine_clone, request_rx, shutdown_flag_clone);
        });

        // Initialize speculative generator if draft model is available
        let speculative = draft_session.as_ref().map(|draft| {
            let spec_config = SpeculativeConfig {
                n_speculate: 4,
                draft_session: Some(draft.clone()),
                min_acceptance_rate: 0.4,
                adaptive: true,
                vocab_size,
                ngram_cache: None,
            };
            parking_lot::Mutex::new(SpeculativeGenerator::new(
                session.clone(),
                spec_config,
                max_seq_len,
            ))
        });

        Ok(Self {
            model_name,
            tokenizer,
            backend,
            backend_type,
            allow_placeholder: false,
            stats: parking_lot::RwLock::new(EngineStats::default()),
            vocab_size,
            eos_token_id,
            additional_eos_token_ids,
            bos_token_id,
            serving_engine: Some(serving_engine),
            request_tx: Some(request_tx),
            step_loop_handle: Some(step_handle),
            shutdown_flag,
            session: Some(session),
            draft_session,
            speculative,
            parallel_config,
            tp_rank,
            pp_rank,
            distributed_backend,
            hybrid_manager,
            dtype,
        })
    }

    /// Background step loop that drives the serving engine (blocking thread).
    ///
    /// Runs on a dedicated OS thread via `tokio::task::spawn_blocking` to avoid
    /// Tokio scheduler interference and enable true CPU-GPU overlap.
    fn run_step_loop_blocking(
        engine: Arc<ServingEngine<SessionBackedModel>>,
        mut request_rx: mpsc::UnboundedReceiver<GenerationRequest>,
        shutdown_flag: Arc<std::sync::atomic::AtomicBool>,
    ) {
        #[allow(unused_imports)]
        use rullur_executor::GenerationParams;

        // Track pending requests by request_id
        let pending: Arc<parking_lot::Mutex<std::collections::HashMap<u64, PendingRequest>>> =
            Arc::new(parking_lot::Mutex::new(std::collections::HashMap::new()));

        // Timeout check interval
        let timeout_check_interval = std::time::Duration::from_secs(1);
        let mut last_timeout_check = std::time::Instant::now();

        loop {
            // Check for shutdown
            if shutdown_flag.load(std::sync::atomic::Ordering::Relaxed) {
                tracing::info!(
                    "Step loop shutting down, draining {} remaining requests",
                    pending.lock().len()
                );
                // Drain remaining completed requests
                for output in engine.get_completed() {
                    let rid = output.request_id.0;
                    if let Some(pending_req) = pending.lock().remove(&rid) {
                        let finish_reason = match output.stop_reason {
                            ServingStopReason::MaxTokens => "length".to_string(),
                            ServingStopReason::EndOfSequence => "stop".to_string(),
                            ServingStopReason::StopSequence => "stop".to_string(),
                            ServingStopReason::Cancelled => "cancel".to_string(),
                            ServingStopReason::Timeout => "timeout".to_string(),
                        };
                        let _ = pending_req.result_tx.send(GenerationResult {
                            tokens: output.tokens,
                            finish_reason,
                            logprobs: pending_req.logprobs,
                        });
                    }
                }
                break;
            }

            // Enforce request timeouts periodically
            if last_timeout_check.elapsed() >= timeout_check_interval {
                let cancelled = engine.check_timeouts();
                if cancelled > 0 {
                    tracing::info!("Cancelled {} timed-out requests", cancelled);
                }
                last_timeout_check = std::time::Instant::now();
            }

            // If no pending work, block waiting for a new request instead of busy-polling.
            let has_work = engine.has_pending() || !pending.lock().is_empty();
            if !has_work {
                match request_rx.blocking_recv() {
                    Some(req) => {
                        Self::handle_generation_request(&engine, &pending, req);
                    }
                    None => break, // channel closed
                }
                // Fall through to step the engine with this new request
            } else {
                // Drain any additional requests that arrived while we were stepping
                while let Ok(req) = request_rx.try_recv() {
                    Self::handle_generation_request(&engine, &pending, req);
                }
            }

            // Step the engine
            match engine.step() {
                Ok(tokens) => {
                    for stream_token in tokens {
                        let rid = stream_token.request_id.0;
                        let mut pending_guard = pending.lock();
                        if let Some(pending_req) = pending_guard.get_mut(&rid) {
                            if let Some(lp) = stream_token.logprob {
                                pending_req.logprobs.push(lp);
                            }
                            if let Some(ref stx) = pending_req.stream_tx {
                                let _ = stx.try_send(ExecutorStreamEvent {
                                    token_id: stream_token.token,
                                    text: String::new(),
                                    position: pending_req.position,
                                    is_final: stream_token.is_final,
                                    logprob: stream_token.logprob,
                                });
                            }
                            pending_req.position += 1;
                        }
                    }
                }
                Err(e) => {
                    tracing::error!("Step error: {}", e);
                }
            }

            // Check for completed requests
            for output in engine.get_completed() {
                let rid = output.request_id.0;
                if let Some(pending_req) = pending.lock().remove(&rid) {
                    let finish_reason = match output.stop_reason {
                        ServingStopReason::MaxTokens => "length".to_string(),
                        ServingStopReason::EndOfSequence => "stop".to_string(),
                        ServingStopReason::StopSequence => "stop".to_string(),
                        ServingStopReason::Cancelled => "cancel".to_string(),
                        ServingStopReason::Timeout => "timeout".to_string(),
                    };

                    // For non-streaming requests, send the full result
                    let _ = pending_req.result_tx.send(GenerationResult {
                        tokens: output.tokens,
                        finish_reason,
                        logprobs: pending_req.logprobs.clone(),
                    });
                }
            }

            // Small sleep to avoid tight-spinning when there is pending work
            // but no requests are completing (e.g., long-running generation).
            if engine.has_pending() {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
        }
    }

    /// Helper to add a generation request to the serving engine from the step loop.
    fn handle_generation_request(
        engine: &Arc<ServingEngine<SessionBackedModel>>,
        pending: &Arc<parking_lot::Mutex<std::collections::HashMap<u64, PendingRequest>>>,
        mut req: GenerationRequest,
    ) {
        use rullur_executor::GenerationParams;

        let params = GenerationParams {
            max_tokens: req.max_tokens,
            temperature: req.temperature,
            top_p: req.top_p,
            top_k: 0,
            stop_sequences: Vec::new(),
            stream: req.stream_tx.is_some(),
            constraint: req.constraint.take(),
            logprobs: req.logprobs,
            lora_adapter: req.lora_adapter.clone(),
        };

        let stream_tx = req.stream_tx.take();
        match engine.add_request_tokens(req.prompt_tokens, params) {
            Ok(rid) => {
                pending.lock().insert(
                    rid.0,
                    PendingRequest {
                        result_tx: req.result_tx,
                        stream_tx,
                        position: 0,
                        logprobs: Vec::new(),
                    },
                );
            }
            Err(e) => {
                tracing::warn!("Failed to add request: {}", e);
                let _ = req.result_tx.send(GenerationResult {
                    tokens: Vec::new(),
                    finish_reason: "error".to_string(),
                    logprobs: Vec::new(),
                });
            }
        }
    }

    /// Infer number of layers from the session graph
    fn infer_num_layers(session: &InferenceSession) -> usize {
        let graph = session.graph();
        let attn_count = graph
            .ops
            .iter()
            .filter(|op| {
                matches!(
                    op.op_type,
                    rullur_micro_ops::MicroOpType::FlashAttention { .. }
                        | rullur_micro_ops::MicroOpType::Attention { .. }
                )
            })
            .count();

        if attn_count > 0 {
            attn_count
        } else {
            32
        }
    }

    /// Infer number of attention heads from the session graph
    fn infer_num_heads(session: &InferenceSession) -> usize {
        let graph = session.graph();
        for op in &graph.ops {
            if let rullur_micro_ops::MicroOpType::FlashAttention { num_heads, .. } = op.op_type {
                return num_heads;
            }
        }
        32
    }

    /// Infer number of KV heads from the session graph
    fn infer_num_kv_heads(session: &InferenceSession) -> usize {
        let graph = session.graph();
        for op in &graph.ops {
            if let rullur_micro_ops::MicroOpType::FlashAttention {
                num_heads,
                num_kv_heads,
                ..
            } = op.op_type
            {
                return num_kv_heads.unwrap_or(num_heads);
            }
        }
        // Fallback: try RoPE ops
        for op in &graph.ops {
            if let rullur_micro_ops::MicroOpType::RoPE { num_kv_heads, .. } = op.op_type {
                return num_kv_heads;
            }
        }
        32
    }

    /// Infer head dimension from the session graph
    fn infer_head_dim(session: &InferenceSession) -> usize {
        let graph = session.graph();
        for op in &graph.ops {
            if let rullur_micro_ops::MicroOpType::FlashAttention { head_dim, .. } = op.op_type {
                return head_dim;
            }
        }
        128
    }

    fn create_backend(backend_type: BackendSelection) -> ApiResult<Arc<dyn Backend>> {
        match backend_type {
            BackendSelection::Cpu => Ok(Arc::new(CpuBackend::new()) as Arc<dyn Backend>),
            #[cfg(feature = "cuda")]
            BackendSelection::Cuda => {
                use rullur_cuda::CudaBackend;
                CudaBackend::new(0)
                    .map(|b| Arc::new(b) as Arc<dyn Backend>)
                    .map_err(|e| {
                        ApiError::Internal(format!("Failed to create CUDA backend: {}", e))
                    })
            }
            #[cfg(feature = "metal")]
            BackendSelection::Metal => {
                tracing::info!(
                    "Metal backend selected, using CPU backend (Metal integration pending)"
                );
                Ok(Arc::new(CpuBackend::new()) as Arc<dyn Backend>)
            }
            BackendSelection::Auto => {
                #[cfg(feature = "cuda")]
                {
                    use rullur_cuda::CudaBackend;
                    if let Ok(cuda_backend) = CudaBackend::new(0) {
                        tracing::info!("Using CUDA backend with temporary CPU execution bridge");
                        return Ok(Arc::new(cuda_backend) as Arc<dyn Backend>);
                    }
                }
                tracing::info!("Using CPU backend");
                Ok(Arc::new(CpuBackend::new()) as Arc<dyn Backend>)
            }
            #[allow(unreachable_patterns)]
            _ => Err(ApiError::Internal(format!(
                "Backend {:?} not supported in this build",
                backend_type
            ))),
        }
    }

    /// Generate text from a prompt (non-streaming)
    pub async fn generate(
        &self,
        prompt: String,
        params: SamplingParams,
    ) -> ApiResult<(Vec<GenerateOutput>, usize, f64)> {
        let start = Instant::now();

        {
            let mut stats = self.stats.write();
            stats.num_running += 1;
        }

        let encoding = self
            .tokenizer
            .encode(prompt.clone(), false)
            .map_err(|e| ApiError::TokenizationError(e.to_string()))?;

        let prompt_tokens: Vec<u32> = encoding.get_ids().to_vec();
        let prompt_len = prompt_tokens.len();

        if !self.has_model() {
            if !self.allow_placeholder {
                return Err(ApiError::ServiceUnavailable(
                    "No model is loaded; start the server with a model config or explicitly enable placeholder mode".to_string(),
                ));
            }

            let generated_text = format!("[Placeholder] {}", prompt);
            let generated_encoding = self
                .tokenizer
                .encode(generated_text.as_str(), false)
                .map_err(|e| ApiError::TokenizationError(e.to_string()))?;

            let output = GenerateOutput {
                text: generated_text,
                tokens: generated_encoding.get_ids().to_vec(),
                finish_reason: Some("length".to_string()),
                logprobs: None,
            };

            let elapsed = start.elapsed().as_secs_f64();

            {
                let mut stats = self.stats.write();
                stats.num_running = stats.num_running.saturating_sub(1);
                stats.requests_completed += 1;
                stats.total_generation_time += elapsed;
            }

            return Ok((vec![output], prompt_len, elapsed));
        }

        // Try speculative decoding for single non-streaming requests when draft model is available
        if let Some(ref spec) = self.speculative {
            if params.n == 1 && params.constraint.is_none() {
                let strategy = if params.temperature <= 0.01 || params.top_p >= 1.0 {
                    SamplingStrategy::Greedy
                } else {
                    SamplingStrategy::TopP {
                        p: params.top_p,
                        temperature: params.temperature,
                    }
                };

                let stop_tokens: Vec<u32> = {
                    let mut stops = vec![self.eos_token_id];
                    stops.extend(&self.additional_eos_token_ids);
                    stops
                };

                let mut generator = spec.lock();
                match generator.generate(&prompt_tokens, params.max_tokens, &strategy, &stop_tokens)
                {
                    Ok(all_tokens) => {
                        let generated_tokens = &all_tokens[prompt_len..];
                        let decoded = self
                            .tokenizer
                            .decode(generated_tokens, false)
                            .unwrap_or_default();

                        let elapsed = start.elapsed().as_secs_f64();
                        {
                            let mut stats = self.stats.write();
                            stats.num_running = stats.num_running.saturating_sub(1);
                            stats.requests_completed += 1;
                            stats.total_generation_time += elapsed;
                            stats.total_tokens_generated += generated_tokens.len() as u64;
                            stats.prompt_tokens_processed += prompt_len as u64;
                        }

                        let output = GenerateOutput {
                            text: decoded,
                            tokens: generated_tokens.to_vec(),
                            finish_reason: Some("stop".to_string()),
                            logprobs: None,
                        };
                        return Ok((vec![output], prompt_len, elapsed));
                    }
                    Err(e) => {
                        tracing::warn!(
                            "Speculative decoding failed, falling back to serving engine: {}",
                            e
                        );
                    }
                }
            }
        }

        // Submit request to serving engine via channel
        let (tx, rx) = tokio::sync::oneshot::channel();

        let request = GenerationRequest {
            prompt_tokens: prompt_tokens.clone(),
            max_tokens: params.max_tokens,
            temperature: params.temperature,
            top_p: params.top_p,
            logprobs: params.logprobs.unwrap_or(0),
            constraint: params.constraint,
            lora_adapter: params.lora_adapter.clone(),
            result_tx: tx,
            stream_tx: None,
        };

        if let Some(ref request_tx) = self.request_tx {
            request_tx
                .send(request)
                .map_err(|e| ApiError::Internal(format!("Failed to submit request: {}", e)))?;
        } else {
            return Err(ApiError::Internal(
                "No serving engine available".to_string(),
            ));
        }

        // Wait for response
        let response = rx
            .await
            .map_err(|_| ApiError::Internal("Request channel closed".to_string()))?;

        let elapsed = start.elapsed().as_secs_f64();

        // Decode tokens
        let decoded = self
            .tokenizer
            .decode(&response.tokens, false)
            .unwrap_or_default();

        let output = GenerateOutput {
            text: decoded,
            tokens: response.tokens,
            finish_reason: Some(response.finish_reason),
            logprobs: if response.logprobs.is_empty() {
                None
            } else {
                Some(response.logprobs)
            },
        };

        {
            let mut stats = self.stats.write();
            stats.num_running = stats.num_running.saturating_sub(1);
            stats.requests_completed += 1;
            stats.total_generation_time += elapsed;
            stats.total_tokens_generated += output.tokens.len() as u64;
            stats.prompt_tokens_processed += prompt_len as u64;
        }

        Ok((vec![output], prompt_len, elapsed))
    }

    /// Generate streaming tokens via channel
    ///
    /// Submits the request to the serving engine and returns a channel
    /// that receives tokens as they are generated.
    pub async fn generate_stream(
        &self,
        prompt: String,
        params: SamplingParams,
    ) -> ApiResult<mpsc::Receiver<ExecutorStreamEvent>> {
        let encoding = self
            .tokenizer
            .encode(prompt.clone(), false)
            .map_err(|e| ApiError::TokenizationError(e.to_string()))?;

        let prompt_tokens: Vec<u32> = encoding.get_ids().to_vec();

        if !self.has_model() {
            if !self.allow_placeholder {
                return Err(ApiError::ServiceUnavailable(
                    "No model is loaded; start the server with a model config or explicitly enable placeholder mode".to_string(),
                ));
            }

            let (tx, rx) = mpsc::channel(32);
            let placeholder_text = format!("[Placeholder streaming] {}", prompt);
            let tokenizer = self.tokenizer.clone();
            tokio::spawn(async move {
                if let Ok(encoding) = tokenizer.encode(placeholder_text.as_str(), false) {
                    let tokens = encoding.get_ids();
                    for (i, &token_id) in tokens.iter().enumerate() {
                        let text = tokenizer.decode(&[token_id], false).unwrap_or_default();
                        let is_final = i == tokens.len() - 1;
                        let event = ExecutorStreamEvent {
                            token_id,
                            text,
                            position: i,
                            is_final,
                            logprob: None,
                        };
                        if tx.send(event).await.is_err() {
                            break;
                        }
                    }
                }
            });
            return Ok(rx);
        }

        // Real streaming: create a channel and pass the sender to the step loop
        let (stream_tx, stream_rx) = mpsc::channel(32);
        let (result_tx, result_rx) = tokio::sync::oneshot::channel();

        let request = GenerationRequest {
            prompt_tokens,
            max_tokens: params.max_tokens,
            temperature: params.temperature,
            top_p: params.top_p,
            logprobs: params.logprobs.unwrap_or(0),
            constraint: params.constraint,
            lora_adapter: params.lora_adapter.clone(),
            result_tx,
            stream_tx: Some(stream_tx),
        };

        if let Some(ref request_tx) = self.request_tx {
            request_tx.send(request).map_err(|e| {
                ApiError::Internal(format!("Failed to submit streaming request: {}", e))
            })?;
        } else {
            return Err(ApiError::Internal(
                "No serving engine available".to_string(),
            ));
        }

        // Spawn a task that waits for the final result and detokenizes stream tokens
        let tokenizer = self.tokenizer.clone();
        tokio::spawn(async move {
            // Wait for the final result (needed to clean up the request)
            if let Ok(result) = result_rx.await {
                tracing::debug!(
                    "Streaming request completed: {} tokens, reason: {}",
                    result.tokens.len(),
                    result.finish_reason
                );
            }
            // The stream_rx is returned to the caller — they'll read tokens
            // as they arrive from the step loop via stream_tx
            let _ = tokenizer; // suppress unused warning
        });

        Ok(stream_rx)
    }

    /// Generate chat completion
    pub async fn chat_completion(
        &self,
        messages: Vec<crate::models::ChatMessage>,
        params: SamplingParams,
    ) -> ApiResult<(String, usize, usize, Vec<f32>)> {
        let template = crate::chat_template::ChatTemplate::from_model(&self.model_name)
            .unwrap_or_else(|_| {
                tracing::warn!(
                    "Could not auto-detect chat template, using LLaMA-2 format as fallback"
                );
                crate::chat_template::ChatTemplate::llama2()
            });

        let prompt = template.apply(&messages)?;

        let (outputs, prompt_tokens, _) = self.generate(prompt, params).await?;

        let completion_text = outputs.first().map(|o| o.text.clone()).unwrap_or_default();
        let completion_tokens = outputs.first().map(|o| o.tokens.len()).unwrap_or(0);
        let logprobs = outputs
            .first()
            .and_then(|o| o.logprobs.clone())
            .unwrap_or_default();

        Ok((completion_text, prompt_tokens, completion_tokens, logprobs))
    }

    /// Get current statistics
    pub fn get_stats(&self) -> EngineStats {
        self.stats.read().clone()
    }

    /// Check if engine has a loaded model
    pub fn has_model(&self) -> bool {
        self.serving_engine.is_some()
    }

    /// Get model name
    pub fn model_name(&self) -> &str {
        &self.model_name
    }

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
                .chunks_exact(4)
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

    /// Check if engine is loaded (not placeholder)
    pub fn is_loaded(&self) -> bool {
        self.serving_engine.is_some() || self.session.is_some()
    }

    pub fn tokenizer(&self) -> &tokenizers::Tokenizer {
        &self.tokenizer
    }

    pub fn backend(&self) -> BackendSelection {
        self.backend_type
    }

    /// Get backend type
    pub fn backend_type(&self) -> BackendSelection {
        self.backend_type
    }

    /// Get the serving engine stats if available
    pub fn serving_stats(&self) -> Option<rullur_executor::EngineStats> {
        self.serving_engine.as_ref().map(|e| e.stats())
    }

    /// Get GPU memory info from the backend.
    /// Returns (total, free) if the backend supports it, None otherwise.
    pub fn gpu_memory_info(&self) -> Option<(usize, usize)> {
        let total = self.backend.total_memory();
        if total == 0 {
            return None;
        }
        let free = self.backend.free_memory();
        Some((total, free))
    }

    /// Compute GPU cache usage as a fraction: (total - free) / total.
    /// Returns 0.0 if GPU info is not available.
    pub fn gpu_cache_usage(&self) -> f32 {
        if let Some((total, free)) = self.gpu_memory_info() {
            if total == 0 {
                return 0.0;
            }
            (total - free) as f32 / total as f32
        } else {
            0.0
        }
    }

    /// Set the distributed parallel configuration.
    pub fn with_parallel_config(mut self, config: rullur_distributed::ParallelConfig) -> Self {
        self.parallel_config = Some(config);
        self
    }

    /// Get the tensor-parallel size (1 if not configured).
    pub fn tp_size(&self) -> usize {
        self.parallel_config
            .map(|c| c.tensor_parallel_size)
            .unwrap_or(1)
    }

    /// Get the pipeline-parallel size (1 if not configured).
    pub fn pp_size(&self) -> usize {
        self.parallel_config
            .map(|c| c.pipeline_parallel_size)
            .unwrap_or(1)
    }

    /// Get the tensor-parallel rank.
    pub fn tp_rank(&self) -> usize {
        self.tp_rank
    }

    /// Get the pipeline-parallel rank.
    pub fn pp_rank(&self) -> usize {
        self.pp_rank
    }

    /// Create a ServingEngine for continuous batching from the loaded session
    ///
    /// Returns None if no session is available.
    pub fn create_serving_engine(&self) -> Option<Arc<ServingEngine<SessionBackedModel>>> {
        self.serving_engine.clone()
    }

    /// Load a LoRA adapter from a directory.
    ///
    /// Returns the adapter name on success.
    pub fn load_lora_adapter(&self, path: &std::path::Path) -> ApiResult<String> {
        if let Some(ref engine) = self.serving_engine {
            engine
                .load_lora_adapter(path)
                .map_err(|e| ApiError::Internal(format!("Failed to load LoRA adapter: {}", e)))
        } else {
            Err(ApiError::ServiceUnavailable(
                "No model loaded; cannot load LoRA adapter".to_string(),
            ))
        }
    }

    /// Unload a LoRA adapter by name.
    pub fn unload_lora_adapter(&self, name: &str) {
        if let Some(ref engine) = self.serving_engine {
            engine.unload_lora_adapter(name);
        }
    }

    /// Activate a LoRA adapter by name.
    pub fn activate_lora_adapter(&self, name: &str) -> ApiResult<()> {
        if let Some(ref engine) = self.serving_engine {
            engine
                .activate_lora_adapter(name)
                .map_err(|e| ApiError::Internal(format!("Failed to activate LoRA adapter: {}", e)))
        } else {
            Err(ApiError::ServiceUnavailable(
                "No model loaded; cannot activate LoRA adapter".to_string(),
            ))
        }
    }

    /// List all registered LoRA adapter names.
    pub fn list_lora_adapters(&self) -> Vec<String> {
        if let Some(ref engine) = self.serving_engine {
            engine.list_lora_adapters()
        } else {
            Vec::new()
        }
    }

    /// Get the currently active LoRA adapter name.
    pub fn current_adapter(&self) -> Option<String> {
        if let Some(ref _engine) = self.serving_engine {
            // Try to get from the model's current_adapter if it implements it
            // Since we can't call current_adapter on dyn ServableModel,
            // we track it locally on the engine for API purposes.
            None
        } else {
            None
        }
    }

    /// Gracefully shut down the inference engine.
    ///
    /// Signals the background step loop to stop and waits for it to finish.
    pub async fn shutdown(&self) {
        if let Some(ref handle) = self.step_loop_handle {
            // Signal shutdown
            self.shutdown_flag
                .store(true, std::sync::atomic::Ordering::Relaxed);
            // Give the loop a moment to drain
            tokio::time::sleep(std::time::Duration::from_millis(100)).await;
            // Abort if still running (last resort)
            if !handle.is_finished() {
                tracing::warn!("Step loop did not shut down gracefully, aborting");
                handle.abort();
            }
        }
    }

    /// Attempt to initialize distributed backend from environment variables.
    ///
    /// Detects `RANK` and `WORLD_SIZE` env vars. If world size > 1 and the CUDA
    /// feature is enabled, creates an NCCL backend and a HybridParallelManager.
    #[cfg(feature = "cuda")]
    fn try_init_distributed() -> DistributedInitResult {
        let config = match BackendConfig::from_env() {
            Ok(c) => c,
            Err(_) => return (None, None, None, 0, 0),
        };
        if config.world_size <= 1 {
            return (None, None, None, 0, 0);
        }
        let nccl_id = match NcclId::new() {
            Ok(id) => id,
            Err(e) => {
                tracing::warn!("Failed to create NCCL ID: {:?}", e);
                return (None, None, None, 0, 0);
            }
        };
        let backend = match futures::executor::block_on(NcclBackend::new(config.clone(), nccl_id)) {
            Ok(b) => Arc::new(b) as Arc<dyn DistributedBackend>,
            Err(e) => {
                tracing::warn!("Failed to create NCCL backend: {}", e);
                return (None, None, None, 0, 0);
            }
        };
        let parallel_config = ParallelConfig::new(config.world_size, 1, 1, config.world_size);
        let manager = Arc::new(HybridParallelManager::new(parallel_config, backend.clone()));
        let tp_rank = manager.tensor_parallel_rank();
        let pp_rank = manager.pipeline_stage();
        tracing::info!(
            "Initialized NCCL distributed backend: rank={}/{}, tp_rank={}, pp_rank={}",
            config.rank,
            config.world_size,
            tp_rank,
            pp_rank
        );
        (
            Some(backend),
            Some(manager),
            Some(parallel_config),
            tp_rank,
            pp_rank,
        )
    }

    #[cfg(not(feature = "cuda"))]
    fn try_init_distributed() -> DistributedInitResult {
        (None, None, None, 0, 0)
    }
}

fn map_backend_selection(backend_type: BackendType) -> BackendSelection {
    if backend_type.is_cuda() {
        #[cfg(feature = "cuda")]
        {
            return BackendSelection::Cuda;
        }
        #[cfg(not(feature = "cuda"))]
        {
            return BackendSelection::Auto;
        }
    }

    if backend_type.is_rocm() {
        #[cfg(feature = "rocm")]
        {
            return BackendSelection::Rocm;
        }
        #[cfg(not(feature = "rocm"))]
        {
            return BackendSelection::Auto;
        }
    }

    if backend_type.is_metal() {
        #[cfg(feature = "metal")]
        {
            return BackendSelection::Metal;
        }
        #[cfg(not(feature = "metal"))]
        {
            return BackendSelection::Auto;
        }
    }

    match backend_type {
        BackendType::Cpu => BackendSelection::Cpu,
        _ => BackendSelection::Auto,
    }
}

/// Streaming event from the engine
#[derive(Debug, Clone)]
pub struct ExecutorStreamEvent {
    pub token_id: u32,
    pub text: String,
    pub position: usize,
    pub is_final: bool,
    pub logprob: Option<f32>,
}
