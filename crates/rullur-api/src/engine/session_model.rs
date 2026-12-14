//! `SessionBackedModel` — split out of `engine.rs`.
//!
//! Holds the inherent impl + the `ServableModel` trait impl together,
//! plus the struct definition.

#![allow(unused_imports)]

use crate::errors::{ApiError, ApiResult};
use ndarray::Array2;
use rullur_core::DataType;
use rullur_distributed::{DistributedBackend, ProcessGroup};
use rullur_executor::{
    GenerationOutput, GenerationParams, InferenceSession, PagedKVCache, ServableModel,
};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use super::LayerBoundary;

/// Inference model backed by an InferenceSession implementing ServableModel
#[allow(dead_code)]
pub struct SessionBackedModel {
    pub(super) session: Arc<InferenceSession>,
    pub(super) vocab_size: usize,
    pub(super) eos_token_id: u32,
    /// Additional EOS token IDs (e.g., Llama-3.1 has [128001, 128009])
    pub(super) additional_eos_token_ids: Vec<u32>,
    /// Pre-computed layer boundaries for KV cache interception
    pub(super) layer_boundaries: Vec<LayerBoundary>,
    /// Number of transformer layers (inferred from graph)
    pub(super) num_layers: usize,
    /// Number of query attention heads
    pub(super) num_heads: usize,
    /// Number of KV attention heads (for GQA)
    pub(super) num_kv_heads: usize,
    /// Head dimension
    pub(super) head_dim: usize,
    /// Hidden size
    pub(super) hidden_size: usize,
    /// Distributed backend for TP collectives
    pub(super) distributed_backend: Option<Arc<dyn DistributedBackend>>,
    /// Tensor-parallel process group
    pub(super) tp_group: Option<ProcessGroup>,
    /// LoRA manager for dynamic adapter application
    pub(super) lora_manager:
        std::sync::Mutex<Option<Arc<std::sync::RwLock<rullur_executor::LoRAManager>>>>,
    /// Currently active LoRA adapter name
    pub(super) current_adapter: std::sync::Mutex<Option<String>>,
    /// Whether this session runs the paged-KV path (`RULLUR_PAGED_KV=1`).
    /// When true, `forward()` uploads `block_tables`/`seq_lens` to graph inputs
    /// 2/3 and the graph's `PagedAttentionV2` ops scatter/read the 4D paged KV
    /// cache in-device (no flat `CudaKVCache` round-trip). Default false.
    pub(super) paged_kv: bool,
}

/// Read the `RULLUR_PAGED_KV` env gate (mirrors
/// `rullur_decomposer::llama_model::paged_kv_enabled`).
pub(super) fn paged_kv_enabled() -> bool {
    std::env::var("RULLUR_PAGED_KV")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Read the `RULLUR_PROFILE_DECODE` env gate (D025). When set, `forward_decode`
/// emits per-decode-forward `PROF_DECODE` INFO lines splitting the step into
/// `host_us` (reset + shape-morph + set_input + upload_paged_state +
/// set_decode_batch_state), `launch_us` (`run_with_graph` wall — host launch
/// issuance + GPU kernel execution combined, since `executor.execute` syncs at
/// executor.rs:143), `kernel_us` (true GPU kernel-execution time via a CUDA-event
/// pair recorded around `run_with_graph` — `cudaEventElapsedTime`, host launch
/// overhead excluded), and `launch_overhead_us` (`launch_us` − `kernel_us` —
/// the host launch-issuance overhead ~400 launches/step at capture-OFF; what
/// CUDA-graph capture would collapse). Bounded to the first 1000 forwards
/// (atomic counter) to avoid log flooding on long benches while covering both
/// batch=1 and batch>1 phases. Default off → no events created → default path
/// byte-identical. See `docs/findings/PAGED_DECODE_KERNEL_IS_BATCHED.md`.
pub(super) fn profile_decode_enabled() -> bool {
    std::env::var("RULLUR_PROFILE_DECODE")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Counter for `PROF_DECODE` lines emitted (bounds logging to 300 forwards).
static PROF_DECODE_COUNT: AtomicU64 = AtomicU64::new(0);

#[allow(dead_code)]
impl SessionBackedModel {
    /// Analyze the compute graph to find layer boundaries for KV cache interception
    pub(super) fn analyze_graph(session: &InferenceSession) -> Vec<LayerBoundary> {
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
                .as_chunks::<4>()
                .0
                .iter()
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
                .as_chunks::<4>()
                .0
                .iter()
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

    /// Legacy host-side KV cache decode path.
    ///
    /// Executes the model layer-by-layer, round-tripping K/V tensors between
    /// device and host so they can be staged through the host-resident
    /// `PagedKVCache`. Retained for backends that do not yet have a
    /// GPU-resident KV cache (CPU, ROCm, Metal, Vulkan).
    ///
    /// **CUDA does not use this path.** The CUDA backend's
    /// `execute_flash_attention_native` performs in-place GPU-resident
    /// caching via `CudaKVCache`; the serving path calls `forward()` /
    /// `forward_decode()` directly, which in turn invokes
    /// `Backend::reset_request_state` and `Backend::begin_forward_pass`
    /// to manage cache lifecycle.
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
                    .as_chunks::<4>()
                    .0
                    .iter()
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
                    .as_chunks::<4>()
                    .0
                    .iter()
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

    /// Upload the paged-KV per-step state to the device: `block_tables` (graph
    /// input 2) and `seq_lens` (graph input 3). Called from BOTH `forward` and
    /// `forward_decode` so the paged path is correct regardless of which decode
    /// entry the serving loop routes through. `use_cuda_graphs = is_cuda()`
    /// (construction.rs) is unconditionally true on the CUDA build, so decode
    /// runs through `forward_decode`; without an upload there, the
    /// `PagedAttentionV2` op read stale `block_tables`/`seq_lens` (frozen at
    /// the last prefill upload) → garbage attention → stuck loop at batch>1
    /// (docs/findings/PAGED_BATCH_DECODE_CONTAMINATION.md). No-op when the
    /// paged path is disabled (`self.paged_kv == false`).
    fn upload_paged_state(
        &self,
        batch: usize,
        block_tables: &[Vec<usize>],
        seq_lens: &[usize],
        total_seq_len: usize,
    ) -> rullur_core::Result<()> {
        if !self.paged_kv {
            return Ok(());
        }
        let graph = self.session.graph();
        let (max_batch, max_num_blocks_per_seq) = graph
            .tensor_shapes
            .get(&self.session.input_ids()[2])
            .and_then(|s| {
                let mb = s.dims.first().copied()?;
                let mnbps = s.dims.get(1).copied()?;
                Some((mb, mnbps))
            })
            .ok_or_else(|| {
                rullur_core::RullurError::Backend(
                    "Paged path: block_tables graph input missing shape".to_string(),
                )
            })?;

        // Flatten [max_batch, max_num_blocks_per_seq] u32. Active rows
        // 0..batch carry the per-request block tables (short tables padded
        // with 0 up to max_num_blocks_per_seq); rows batch..max_batch are
        // zero padding for the exact-sized host->device copy (the backend
        // rejects size-mismatched copies). Block ids are small positives →
        // u32 is bit-identical to the i32 the kernel reads.
        let mut bt_flat = Vec::<u32>::with_capacity(max_batch * max_num_blocks_per_seq);
        for b in 0..batch {
            let table = block_tables.get(b).map(|v| v.as_slice()).unwrap_or(&[]);
            for slot in 0..max_num_blocks_per_seq {
                bt_flat.push(table.get(slot).copied().map(|id| id as u32).unwrap_or(0));
            }
        }
        bt_flat.resize(max_batch * max_num_blocks_per_seq, 0);
        let bt_bytes: Vec<u8> = bt_flat.iter().flat_map(|&id| id.to_le_bytes()).collect();
        self.session.set_input(2, &bt_bytes).map_err(|e| {
            rullur_core::RullurError::Backend(format!("Failed to set block_tables: {}", e))
        })?;

        // seq_lens: POST-step total per request (vLLM-style). For decode each
        // request has its own running total in `seq_lens[b]`; for prefill
        // (batch=1) `seq_lens[0] == total_seq_len == prompt_len`. Pad to
        // `max_batch` rows with 0 for the exact-sized copy; the kernel reads
        // only `seq_lens[0..batch]`.
        let mut sl_flat = Vec::<u32>::with_capacity(max_batch);
        for b in 0..batch {
            let s = seq_lens.get(b).copied().unwrap_or(total_seq_len);
            sl_flat.push(s as u32);
        }
        sl_flat.resize(max_batch, 0);
        let sl_bytes: Vec<u8> = sl_flat.iter().flat_map(|&v| v.to_le_bytes()).collect();
        self.session.set_input(3, &sl_bytes).map_err(|e| {
            rullur_core::RullurError::Backend(format!("Failed to set seq_lens: {}", e))
        })?;

        drop(graph);
        Ok(())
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
        block_tables: &[Vec<usize>],
        seq_lens: &[usize],
        request_ids: &[rullur_executor::paged_attention::block_manager::RequestId],
    ) -> rullur_core::Result<Array2<f32>> {
        let _batch_size = input_ids.shape()[0];
        let seq_len = input_ids.shape()[1];
        let is_prefill = seq_len > 1;

        let total_seq_len = if is_prefill {
            seq_len
        } else {
            seq_lens.first().copied().unwrap_or(seq_len)
        };

        // Per-request reset on the GPU KV cache, then per-pass counter reset.
        // No-op for backends without resident state. Reset EVERY request in the
        // batch (D011 step 2a) so each gets its own KV slot; with the default
        // gpu_max_batch=1 the batcher gates request_ids to ≤1 entry, so this
        // loop runs once — identical to HEAD's `request_ids.first()` path.
        {
            let backend = self.session.backend();
            for rid in request_ids {
                backend.reset_request_state(rid.0)?;
            }
            backend.begin_forward_pass()?;
        }

        // Grow the per-activation device buffers BEFORE the host->device copy
        // below. The input_ids / position_ids buffers are allocated at the
        // decode shape [1, 1] = 4 bytes; the copy uses a strict size-equality
        // check, so copying a multi-token prefill OR a multi-request decode
        // into the 4-byte decode buffer fails with
        // `Host copy size mismatch for BufferId(N): M != 4`.
        //   - Prefill: `prepare_for_prefill` grows [1,1] -> [1, seq_len]. The
        //     resize-before-set_input order is the d09e520 fix (reproduced for
        //     Phi-3 AND, on capture-on, TinyLlama — see PHI3_INFERENCE_BROKEN.md
        //     / KV_CACHE_AND_GRAPH_CAPTURE.md).
        //   - Decode batch>1: `prepare_for_decode_batch` grows [1,1] ->
        //     [batch, 1] for input_ids / positions. The SAME resize-before-copy
        //     rule, completed for D011 step 3 — verified broken by run
        //     20260622-1213-tl-batch4-verify, which flooded 543K
        //     `Host copy size mismatch: {8,12,16} != 4` lines when the resize
        //     ran AFTER set_input (batch×4-byte copy into the 4-byte buffer).
        //     Decode batch=1 is a no-op (returns the current shapes).
        let (prefill_snapshot, decode_snapshot) = if is_prefill {
            (
                Some(self.session.prepare_for_prefill(seq_len).map_err(|e| {
                    rullur_core::RullurError::Backend(format!("prepare_for_prefill failed: {}", e))
                })?),
                None,
            )
        } else {
            (
                None,
                Some(
                    self.session
                        .prepare_for_decode_batch(input_ids.shape()[0])
                        .map_err(|e| {
                            rullur_core::RullurError::Backend(format!(
                                "prepare_for_decode_batch failed: {}",
                                e
                            ))
                        })?,
                ),
            )
        };

        // Set input token IDs (now into the correctly-sized buffer).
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

        // Paged-KV path: upload block_tables (graph input 2) + seq_lens (graph
        // input 3) for the current step. Shared with `forward_decode` via
        // `upload_paged_state` so the paged op never reads stale per-step state
        // regardless of which decode entry the serving loop routes through.
        self.upload_paged_state(input_ids.shape()[0], block_tables, seq_lens, total_seq_len)?;

        if is_prefill {
            // ===== BATCHED PREFILL: Process all prompt tokens =====
            let snapshot = prefill_snapshot.expect("prefill_snapshot is Some iff is_prefill");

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
                .as_chunks::<4>()
                .0
                .iter()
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
            let decode_batch = input_ids.shape()[0];
            let start_pos = total_seq_len.saturating_sub(1);
            // Scalar start_pos (request 0) is the op-field fallback; the CUDA
            // RoPE dispatch's per-request loop uses the staged start_positions
            // for batch>1 (D011 step 3).
            self.session.set_rope_start_pos(start_pos);

            // Stage per-request decode state (Q-row-ordered KV slot map +
            // start_pos) so the CUDA attention/RoPE dispatches drive each
            // request's slot/length independently (D011 step 3, MEDIUM). For
            // batch=1 this stages a length-1 array and the dispatch loop runs
            // one iteration — identical to HEAD.
            {
                let backend = self.session.backend();
                let request_ids_u64: Vec<u64> = request_ids.iter().map(|r| r.0).collect();
                backend
                    .set_decode_batch_state(seq_lens, &request_ids_u64)
                    .map_err(|e| {
                        rullur_core::RullurError::Backend(format!(
                            "set_decode_batch_state failed: {}",
                            e
                        ))
                    })?;
            }

            // prepare_for_decode_batch already ran before set_input (see
            // `decode_snapshot` above), so the input_ids / positions buffers
            // are sized [decode_batch, 1] for the host->device copy.

            self.session.run().map_err(|e| {
                rullur_core::RullurError::Backend(format!("Decode run failed: {}", e))
            })?;

            // TP all-reduce placeholder after decode forward
            if self.distributed_backend.is_some() && self.tp_group.is_some() {
                tracing::info!("TP all-reduce would run here on decode output");
            }

            // Read the (decode_batch, vocab) output BEFORE restoring decode
            // shapes — restore resizes the output buffer back to [1, 1, vocab].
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

            // Restore decode shapes (buffers back to [1, 1, ...]) for the next
            // step. Safe now that the output has been copied to the host.
            // `decode_snapshot` is Some iff this is the decode path (set above,
            // before set_input).
            self.session
                .restore_decode_shapes(decode_snapshot.expect("decode path sets decode_snapshot"))
                .map_err(|e| {
                    rullur_core::RullurError::Backend(format!(
                        "restore_decode_shapes failed: {}",
                        e
                    ))
                })?;

            let output_f32: Vec<f32> = output_bytes
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect();

            let vocab_size = self.vocab_size;
            ndarray::Array2::from_shape_vec((decode_batch, vocab_size), output_f32).map_err(|e| {
                rullur_core::RullurError::Backend(format!("Failed to reshape output: {}", e))
            })
        }
    }

    fn forward_decode(
        &self,
        input_ids: &Array2<u32>,
        positions: &Array2<u32>,
        _kv_cache: &PagedKVCache,
        block_tables: &[Vec<usize>],
        seq_lens: &[usize],
        request_ids: &[rullur_executor::paged_attention::block_manager::RequestId],
    ) -> rullur_core::Result<Array2<f32>> {
        let batch_size = input_ids.shape()[0];
        let seq_len = input_ids.shape()[1];
        let total_seq_len = seq_lens.first().copied().unwrap_or(seq_len);

        // D025 decode-step profiling (env-gated `RULLUR_PROFILE_DECODE`). `t0`
        // marks the start of the host-work region (reset + shape-morph + uploads
        // + set_decode_batch_state); `t_host` is captured just before
        // `run_with_graph`. Default off → `None` → no timing overhead.
        let prof = profile_decode_enabled();
        let t0 = if prof { Some(Instant::now()) } else { None };

        // Per-request reset on the GPU KV cache, then per-pass counter reset.
        // Reset EVERY request in the batch (D011 step 2a); with the default
        // gpu_max_batch=1 the batcher gates request_ids to ≤1 entry, so this
        // loop runs once — identical to HEAD's `request_ids.first()` path.
        {
            let backend = self.session.backend();
            for rid in request_ids {
                backend.reset_request_state(rid.0)?;
            }
            backend.begin_forward_pass()?;
        }
        let t_after_reset = prof.then(Instant::now);

        // Grow decode activation buffers to [batch, 1, ...] BEFORE the
        // host->device copy below (same resize-before-set_input rule as the
        // `forward` path above — d09e520 for prefill, D011 step 3 for decode
        // batch>1). The input_ids / positions buffers are allocated at [1, 1]
        // = 4 bytes; without this resize a batch>1 decode copies batch×4 bytes
        // into the 4-byte buffer and fails `Host copy size mismatch: N != 4`.
        // This resize invalidates any captured CUDA graph (clear_graph_cache);
        // run_with_graph then falls back to plain run(). Capture is off by
        // default anyway (broken on sm_86/89 — see KV_CACHE_AND_GRAPH_CAPTURE.md).
        let decode_snapshot = self
            .session
            .prepare_for_decode_batch(batch_size)
            .map_err(|e| {
                rullur_core::RullurError::Backend(format!("prepare_for_decode_batch failed: {}", e))
            })?;
        let t_after_prepare = prof.then(Instant::now);

        // Set input token IDs (now into the correctly-sized [batch, 1] buffer)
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

        // Paged-KV path: upload block_tables (graph input 2) + seq_lens (graph
        // input 3) for this decode step. THIS IS THE FIX for
        // PAGED_BATCH_DECODE_CONTAMINATION: `forward_decode` is the decode entry
        // the CUDA build always routes through (`use_cuda_graphs = is_cuda()`),
        // and it previously lacked this upload, so the paged op read stale
        // `block_tables`/`seq_lens` frozen at the last prefill upload → garbage
        // attention → stuck loop at batch>1. Shared with `forward` via
        // `upload_paged_state`. No-op when the paged path is disabled.
        self.upload_paged_state(batch_size, block_tables, seq_lens, total_seq_len)?;

        // Decode: GPU KV cache handled automatically by CudaBackend.
        // D011 step 3 (MEDIUM): stage per-request decode state so the CUDA
        // attention/RoPE dispatches drive each request's slot/length
        // independently. The scalar `set_attention_seq_len(total)` is dropped
        // — it stamped the op seq_len to the total length, which fails the
        // `seq_len == kv_seq_len` (==1 for decode) guard in the CUDA dispatch;
        // the per-request cache length is read inside the dispatch instead.
        let start_pos = total_seq_len.saturating_sub(1);
        self.session.set_rope_start_pos(start_pos);
        {
            let backend = self.session.backend();
            let request_ids_u64: Vec<u64> = request_ids.iter().map(|r| r.0).collect();
            backend
                .set_decode_batch_state(seq_lens, &request_ids_u64)
                .map_err(|e| {
                    rullur_core::RullurError::Backend(format!(
                        "set_decode_batch_state failed: {}",
                        e
                    ))
                })?;
        }

        // prepare_for_decode_batch already ran before set_input (see
        // `decode_snapshot` above), so the input_ids / positions buffers are
        // sized [batch, 1] for the host->device copy.

        // Use CUDA graph replay when enabled (static-shape decode step)
        // `t0.is_some()` borrows (not moves) so `t0.unwrap()` below is sound.
        let t_host = if t0.is_some() {
            Some(Instant::now())
        } else {
            None
        };
        // D026 GPU-time split: record a CUDA event BEFORE `run_with_graph` (the
        // GPU stream's position at host-issuance start) and one AFTER. Because
        // `executor.execute` already synchronizes at executor.rs:143, the
        // post-call event is recorded once the GPU is idle → `cudaEventElapsed
        // Time` between the pair is the TRUE GPU kernel-execution time (host
        // launch-issuance overhead excluded). This replaces the prior `kernel_us`
        // which measured 0 — it timed a no-op `synchronize()` (the prior comment
        // claiming `run_with_graph` returns immediately was wrong; it blocks).
        // `launch_us` (run_with_graph wall) − `kernel_us` = host launch overhead
        // (~400 launches/step at capture-OFF). Profiling-only; default off → no
        // events created → byte-identical.
        #[cfg(feature = "cuda")]
        let evt_start: Option<rullur_cuda::ffi::CudaEventT> = if t_host.is_some() {
            use rullur_core::Backend;
            self.session
                .backend()
                .as_any()
                .downcast_ref::<rullur_cuda::CudaBackend>()
                .and_then(|b| b.record_event().ok())
        } else {
            None
        };
        self.session.run_with_graph(batch_size).map_err(|e| {
            rullur_core::RullurError::Backend(format!("Decode run_with_graph failed: {}", e))
        })?;
        #[cfg(feature = "cuda")]
        let evt_end: Option<rullur_cuda::ffi::CudaEventT> = if evt_start.is_some() {
            use rullur_core::Backend;
            self.session
                .backend()
                .as_any()
                .downcast_ref::<rullur_cuda::CudaBackend>()
                .and_then(|b| b.record_event().ok())
        } else {
            None
        };
        if let Some(t_host) = t_host {
            let t_launch = Instant::now();
            // `kernel_us` = true GPU kernel-execution time via CUDA events
            // (non-CUDA backends / event-creation failure → 0).
            #[cfg(feature = "cuda")]
            let kernel_us: u128 = match (evt_start, evt_end) {
                (Some(s), Some(e)) => {
                    use rullur_core::Backend;
                    // Bind the backend ref to a `let` first so the downcast's
                    // borrow outlives the statement (else E0716: the temporary
                    // `&dyn Backend` from `.backend()` is freed mid-expression).
                    let backend = self.session.backend();
                    let cuda_b = backend.as_any().downcast_ref::<rullur_cuda::CudaBackend>();
                    let ms = cuda_b
                        .and_then(|b| b.event_elapsed_ms(s, e).ok())
                        .unwrap_or(0.0);
                    if let Some(b) = cuda_b {
                        b.destroy_event(s);
                        b.destroy_event(e);
                    }
                    (ms * 1000.0) as u128
                }
                _ => 0,
            };
            #[cfg(not(feature = "cuda"))]
            let kernel_us: u128 = 0;
            let launch_us = t_launch.duration_since(t_host).as_micros();
            // Host launch-issuance overhead = run_with_graph wall − GPU kernel
            // time. This is what CUDA-graph capture would collapse (broken on
            // sm_89 — see KV_CACHE_AND_GRAPH_CAPTURE.md).
            let launch_overhead_us = launch_us.saturating_sub(kernel_us);
            let n = PROF_DECODE_COUNT.fetch_add(1, Ordering::Relaxed);
            if n < 1000 {
                // Finer-grained host split (D026): reset = reset_request_state
                // loop + begin_forward_pass; prepare = prepare_for_decode_batch
                // (the batch>1 resize suspect); upload = set_input + upload_paged
                // _state + set_rope_start_pos + set_decode_batch_state.
                let t0 = t0.unwrap();
                let t_ar = t_after_reset.unwrap();
                let t_ap = t_after_prepare.unwrap();
                tracing::info!(
                    "PROF_DECODE batch={} reset_us={} prepare_us={} upload_us={} host_us={} launch_us={} kernel_us={} launch_overhead_us={}",
                    batch_size,
                    t_ar.duration_since(t0).as_micros(),
                    t_ap.duration_since(t_ar).as_micros(),
                    t_host.duration_since(t_ap).as_micros(),
                    t_host.duration_since(t0).as_micros(),
                    launch_us,
                    kernel_us,
                    launch_overhead_us,
                );
            }
        }

        // TP all-reduce placeholder after decode forward
        if self.distributed_backend.is_some() && self.tp_group.is_some() {
            tracing::info!("TP all-reduce would run here on decode output");
        }

        // Read the (batch, vocab) output BEFORE restoring decode shapes.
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

        self.session
            .restore_decode_shapes(decode_snapshot)
            .map_err(|e| {
                rullur_core::RullurError::Backend(format!("restore_decode_shapes failed: {}", e))
            })?;

        let output_f32: Vec<f32> = output_bytes
            .as_chunks::<4>()
            .0
            .iter()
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
