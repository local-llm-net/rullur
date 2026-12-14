//! Inference session management

use parking_lot::RwLock;
use rullur_core::{Backend, BackendType, Result, TensorId, TensorShape};
use rullur_decomposer::ComputeGraph;
use rullur_micro_ops::MicroOpType;
use std::collections::HashMap;
use std::sync::Arc;

use crate::executor::Executor;

/// Snapshot of tensor shapes and op parameters for decode mode (seq_len=1).
///
/// Used by `prepare_for_prefill` / `restore_decode_shapes` to save and restore
/// the original decode shapes after a batched prefill pass.
#[derive(Debug, Clone)]
pub struct DecodeSnapshot {
    tensor_shapes: HashMap<TensorId, TensorShape>,
    gemm_m_values: Vec<usize>,
    attention_seq_len_values: Vec<usize>,
}

/// Op types that have variable `m` (Gemm-like) or `seq_len` (Attention-like)
/// parameters that scale with the sequence length.
/// Inference session for stateful execution
pub struct InferenceSession {
    /// Executor
    executor: Executor,

    /// Compute graph (behind RwLock for dynamic parameter updates like RoPE start_pos)
    graph: RwLock<ComputeGraph>,

    /// Input tensor IDs
    input_ids: Vec<TensorId>,

    /// Output tensor IDs
    output_ids: Vec<TensorId>,
}

impl InferenceSession {
    /// Create a new inference session
    pub fn new(backend: Arc<dyn Backend>, graph: ComputeGraph) -> Result<Self> {
        let executor = Executor::new(backend);

        // Allocate buffers upfront
        executor.allocate_buffers(&graph)?;

        let input_ids = graph.inputs.clone();
        let output_ids = graph.outputs.clone();

        Ok(Self {
            executor,
            graph: RwLock::new(graph),
            input_ids,
            output_ids,
        })
    }

    /// Set input data
    pub fn set_input(&self, index: usize, data: &[u8]) -> Result<()> {
        let tensor_id = self.input_ids.get(index).ok_or_else(|| {
            rullur_core::RullurError::InvalidRequest(format!("Input index {} out of bounds", index))
        })?;

        self.executor.copy_to_device(*tensor_id, data)
    }

    /// Get output data
    pub fn get_output(&self, index: usize, data: &mut [u8]) -> Result<()> {
        let tensor_id = self.output_ids.get(index).ok_or_else(|| {
            rullur_core::RullurError::InvalidRequest(format!(
                "Output index {} out of bounds",
                index
            ))
        })?;

        self.executor.copy_from_device(*tensor_id, data)
    }

    /// Run inference on the full graph
    pub fn run(&self) -> Result<()> {
        let graph = self.graph.read();
        self.executor.execute(&graph)
    }

    /// Run inference on the full graph with CUDA graph capture/replay.
    ///
    /// If the backend is a `CudaBackend` and graph capture is enabled,
    /// this builds a key from the batch size and graph structure and
    /// attempts to replay a captured graph. On the first call with a
    /// given key, the graph is captured by executing the closure.
    ///
    /// Falls back to normal execution for non-CUDA backends or when
    /// graph capture is disabled.
    ///
    /// # Arguments
    /// * `batch_size` - Number of sequences in the current batch (used for key generation)
    pub fn run_with_graph(&self, _batch_size: usize) -> Result<()> {
        #[cfg(feature = "cuda")]
        {
            use rullur_core::BackendType;

            if self.backend_type().is_cuda() {
                if let Some(cuda_backend) = self
                    .backend()
                    .as_any()
                    .downcast_ref::<rullur_cuda::CudaBackend>()
                {
                    if cuda_backend.is_graph_capture_enabled() {
                        let num_ops = self.num_ops();
                        let key = format!("decode_b{}_ops{}", batch_size, num_ops);

                        let result = cuda_backend.run_with_graph(&key, || {
                            let graph = self.graph.read();
                            self.executor
                                .execute(&graph)
                                .map_err(|e| rullur_cuda::CudaError::Runtime(e.to_string()))
                        });

                        match result {
                            Ok(replayed) => {
                                if replayed {
                                    tracing::trace!("CUDA graph replayed for key: {}", key);
                                } else {
                                    tracing::trace!("CUDA graph captured for key: {}", key);
                                }
                                return Ok(());
                            }
                            Err(e) => {
                                tracing::warn!(
                                    "CUDA graph capture/replay failed for key {}: {:?}. Falling back to normal execution.",
                                    key,
                                    e
                                );
                                // Fall through to normal execution
                            }
                        }
                    }
                }
            }
        }

        // Normal execution (non-CUDA or graph disabled/failed)
        self.run()
    }

    /// Run a subset of ops in the graph (for layer-by-layer execution)
    ///
    /// Executes ops from `start` to `end` (exclusive).
    pub fn run_range(&self, start: usize, end: usize) -> Result<()> {
        let graph = self.graph.read();
        self.executor.execute_range(&graph, start, end)
    }

    /// Get input tensor IDs
    pub fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }

    /// Get output tensor IDs
    pub fn output_ids(&self) -> &[TensorId] {
        &self.output_ids
    }

    /// Get the compute graph (read access)
    pub fn graph(&self) -> parking_lot::RwLockReadGuard<'_, ComputeGraph> {
        self.graph.read()
    }

    /// Get the backend bound to this session.
    pub fn backend(&self) -> Arc<dyn Backend> {
        Arc::clone(self.executor.backend())
    }

    /// Get the concrete backend type used by this session.
    pub fn backend_type(&self) -> BackendType {
        self.executor.backend().backend_type()
    }

    /// Get the compute graph (write access for dynamic modifications)
    pub fn graph_mut(&self) -> parking_lot::RwLockWriteGuard<'_, ComputeGraph> {
        self.graph.write()
    }

    /// Resize a tensor's buffer to accommodate a new shape
    ///
    /// This allocates a new buffer with the required size and replaces the existing one.
    /// Used for KV caching where decode steps need to inject larger K/V tensors.
    pub fn resize_buffer(
        &self,
        tensor_id: TensorId,
        new_shape: rullur_core::TensorShape,
    ) -> Result<()> {
        // Update the shape in the graph
        {
            let mut graph = self.graph.write();
            graph.tensor_shapes.insert(tensor_id, new_shape.clone());
        }
        // Resize the underlying buffer
        self.executor.resize_buffer(tensor_id, &new_shape)
    }

    /// Get the shape of a tensor in the graph
    pub fn tensor_shape(&self, tensor_id: TensorId) -> Option<rullur_core::TensorShape> {
        self.graph.read().tensor_shapes.get(&tensor_id).cloned()
    }

    /// Set tensor data for a specific tensor ID
    /// This is primarily used for loading model weights
    pub fn set_tensor_data(&self, tensor_id: TensorId, data: &[u8]) -> Result<()> {
        self.executor.copy_to_device(tensor_id, data)
    }

    /// Get tensor data for a specific tensor ID
    pub fn get_tensor_data(&self, tensor_id: TensorId, data: &mut [u8]) -> Result<()> {
        self.executor.copy_from_device(tensor_id, data)
    }

    /// Update the start_pos parameter of all RoPE and PartialRoPE ops in the graph
    ///
    /// This is used for KV caching: during prefill, start_pos=0 for each
    /// position in the sequence. During decode, start_pos = current_position.
    pub fn set_rope_start_pos(&self, start_pos: usize) {
        let mut graph = self.graph.write();
        for op in &mut graph.ops {
            match &mut op.op_type {
                MicroOpType::RoPE {
                    start_pos: ref mut sp,
                    ..
                } => {
                    *sp = start_pos;
                }
                MicroOpType::PartialRoPE {
                    start_pos: ref mut sp,
                    ..
                } => {
                    *sp = start_pos;
                }
                _ => {}
            }
        }
    }

    /// Update the seq_len parameter of all FlashAttention ops in the graph
    ///
    /// During decode with KV cache, the effective sequence length is the total
    /// number of cached tokens + 1 (the new token). This method dynamically
    /// adjusts the attention op's seq_len parameter before each decode step.
    pub fn set_attention_seq_len(&self, seq_len: usize) {
        let mut graph = self.graph.write();
        for op in &mut graph.ops {
            match &mut op.op_type {
                MicroOpType::FlashAttention {
                    seq_len: ref mut sl,
                    ..
                } => {
                    *sl = seq_len;
                }
                MicroOpType::Attention {
                    seq_len: ref mut sl,
                    ..
                } => {
                    *sl = seq_len;
                }
                MicroOpType::PagedAttentionV2 {
                    seq_len: ref mut sl,
                    ..
                } => {
                    *sl = seq_len;
                }
                _ => {}
            }
        }
    }

    /// Prepare the session for a batched prefill forward pass with the given
    /// sequence length.
    ///
    /// This walks the compute graph and resizes all activation tensors that
    /// depend on `seq_len` from their decode shape `[1, 1, ...]` to the prefill
    /// shape `[1, seq_len, ...]`. It also updates Gemm `m` parameters and
    /// FlashAttention `seq_len` parameters accordingly.
    ///
    /// Must be followed by `restore_decode_shapes()` after prefill to reset
    /// everything back to decode shapes.
    pub fn prepare_for_prefill(&self, seq_len: usize) -> Result<DecodeSnapshot> {
        let graph = self.graph.read();

        // Identify weight tensors: they are graph inputs with 2D shapes
        // (like [hidden, hidden] or [hidden, vocab_size])
        let mut weight_tensor_ids: std::collections::HashSet<TensorId> =
            std::collections::HashSet::new();
        for &input_id in &graph.inputs {
            if let Some(shape) = graph.tensor_shapes.get(&input_id) {
                // Weight tensors have rank 2 (e.g., [hidden, hidden])
                // Activation inputs have rank 2 with last dim 1 (token_ids [1,1])
                // or rank 3 (which shouldn't happen for inputs in our graph)
                if shape.dims.len() == 2 && shape.dims.last() != Some(&1) {
                    weight_tensor_ids.insert(input_id);
                }
            }
        }

        // Also mark 1D tensors (norm weights like [hidden]) as weights
        for (&tensor_id, shape) in &graph.tensor_shapes {
            if shape.dims.len() == 1 && !graph.inputs.contains(&tensor_id) {
                // 1D intermediate tensors shouldn't exist in our architecture
                // but mark their shapes if they do
            }
            if shape.dims.len() == 1 {
                weight_tensor_ids.insert(tensor_id);
            }
        }

        // Snapshot all tensor shapes and op parameters for later restoration
        let mut snapshot = DecodeSnapshot {
            tensor_shapes: graph.tensor_shapes.clone(),
            gemm_m_values: Vec::new(),
            attention_seq_len_values: Vec::new(),
        };

        // Collect Gemm m values
        for op in &graph.ops {
            if let MicroOpType::Gemm { m, .. } = op.op_type {
                snapshot.gemm_m_values.push(m);
            }
        }

        // Collect FlashAttention, Attention, and PagedAttentionV2 seq_len
        // values. PagedAttentionV2 carries the same `seq_len` morph axis as
        // FlashAttention (prefill 1→prompt_len, decode stays 1) — the internal
        // prefill/decode branch in `execute_paged_attention_v2_native` keys on
        // it, so it MUST be snapshotted + morphed + restored identically.
        for op in &graph.ops {
            match &op.op_type {
                MicroOpType::FlashAttention { seq_len, .. } => {
                    snapshot.attention_seq_len_values.push(*seq_len);
                }
                MicroOpType::Attention { seq_len, .. } => {
                    snapshot.attention_seq_len_values.push(*seq_len);
                }
                MicroOpType::PagedAttentionV2 { seq_len, .. } => {
                    snapshot.attention_seq_len_values.push(*seq_len);
                }
                MicroOpType::FusedRopeFlashAttention { seq_len, .. } => {
                    snapshot.attention_seq_len_values.push(*seq_len);
                }
                _ => {}
            }
        }

        drop(graph); // Release read lock before mutations

        // Walk all tensors and resize activation tensors
        // Activation tensors are those whose shape contains a dimension of 1
        // that corresponds to the seq_len axis (second-to-last in 3D, or
        // second dimension in 2D input tensors).
        //
        // Strategy: for tensors that are NOT weight tensors:
        // - If shape is [1, 1, hidden] → resize to [1, seq_len, hidden]
        // - If shape is [1, 1] (input like token_ids) → resize to [1, seq_len]
        // - If shape is [1, hidden] (1D with batch) → resize to [seq_len, hidden]
        // - If shape is [hidden] (1D no batch) → leave alone (norm weights)
        // - If shape is [n, m] (2D weight) → leave alone

        let tensor_ids_to_resize: Vec<(TensorId, TensorShape)> = {
            let graph = self.graph.read();
            let mut resize_list = Vec::new();

            for (&tensor_id, shape) in &graph.tensor_shapes {
                if weight_tensor_ids.contains(&tensor_id) {
                    continue;
                }

                match shape.dims.as_slice() {
                    // [1, 1, hidden] → [1, seq_len, hidden]
                    [1, 1, hidden] if *hidden > 1 => {
                        let new_shape = TensorShape::new(vec![1, seq_len, *hidden], shape.dtype);
                        resize_list.push((tensor_id, new_shape));
                    }
                    // [1, 1] (U32/F32 input) → [1, seq_len]
                    [1, 1] => {
                        let new_shape = TensorShape::new(vec![1, seq_len], shape.dtype);
                        resize_list.push((tensor_id, new_shape));
                    }
                    // [1, hidden] → [seq_len, hidden] (flattened 2D activations)
                    [1, hidden] if *hidden > 1 => {
                        let new_shape = TensorShape::new(vec![seq_len, *hidden], shape.dtype);
                        resize_list.push((tensor_id, new_shape));
                    }
                    _ => {}
                }
            }

            resize_list
        };

        // Resize all activation tensors
        for (tensor_id, new_shape) in &tensor_ids_to_resize {
            self.resize_buffer(*tensor_id, new_shape.clone())?;
        }

        // Update Gemm `m` parameters: any Gemm with m=1 gets m=seq_len
        {
            let mut graph = self.graph.write();
            let mut gemm_idx = 0;
            for op in &mut graph.ops {
                if let MicroOpType::Gemm { ref mut m, .. } = op.op_type {
                    let original_m = snapshot.gemm_m_values[gemm_idx];
                    // Only update Gemms where original m was 1 (i.e., batch_size * seq_len = 1*1)
                    if original_m == 1 {
                        *m = seq_len;
                    }
                    gemm_idx += 1;
                }
            }
        }

        // Update FlashAttention, Attention, and PagedAttentionV2 seq_len
        // parameters (PagedAttentionV2 morphs identically — see collection).
        {
            let mut graph = self.graph.write();
            let mut attn_idx = 0;
            for op in &mut graph.ops {
                match op.op_type {
                    MicroOpType::FlashAttention {
                        seq_len: ref mut sl,
                        ..
                    } => {
                        let original = snapshot.attention_seq_len_values[attn_idx];
                        if original == 1 {
                            *sl = seq_len;
                        }
                        attn_idx += 1;
                    }
                    MicroOpType::Attention {
                        seq_len: ref mut sl,
                        ..
                    } => {
                        let original = snapshot.attention_seq_len_values[attn_idx];
                        if original == 1 {
                            *sl = seq_len;
                        }
                        attn_idx += 1;
                    }
                    MicroOpType::PagedAttentionV2 {
                        seq_len: ref mut sl,
                        ..
                    } => {
                        let original = snapshot.attention_seq_len_values[attn_idx];
                        if original == 1 {
                            *sl = seq_len;
                        }
                        attn_idx += 1;
                    }
                    MicroOpType::FusedRopeFlashAttention {
                        seq_len: ref mut sl,
                        ..
                    } => {
                        let original = snapshot.attention_seq_len_values[attn_idx];
                        if original == 1 {
                            *sl = seq_len;
                        }
                        attn_idx += 1;
                    }
                    _ => {}
                }
            }
        }

        // Set RoPE start_pos to 0 for prefill
        self.set_rope_start_pos(0);

        Ok(snapshot)
    }

    /// Grow the decode activation buffers from the decode batch shape
    /// (`[1, 1, hidden]`, batch=1) to a batched decode shape
    /// (`[batch, 1, hidden]`) so a batched decode step can run.
    ///
    /// This is the batch-dim analog of `prepare_for_prefill` (which grows the
    /// *seq* dim for prefill). D011 step 3 (MEDIUM): batched decode needs the
    /// input_ids / positions / Q / K / V / output buffers sized to the current
    /// decode batch, not the static `[1, 1, ...]` decode shape they're
    /// allocated at. Only the batch (first) axis grows; the seq axis stays 1
    /// (decode is one token/step). Gemm `m` (= batch * seq_len = batch) grows
    /// from 1 to `batch`. Attention `seq_len` stays 1 (the per-request cache
    /// length is read inside the CUDA dispatch, not via the op field). RoPE
    /// `start_pos` is left to the per-request staging (`set_decode_batch_state`).
    ///
    /// Returns a snapshot to pass to `restore_decode_shapes` after the pass so
    /// the next decode-1 (or prefill) step sees the original `[1, 1, ...]`
    /// shapes. Callers MUST read `get_output` before restoring (restore
    /// resizes the output buffer back to `[1, 1, vocab]`).
    pub fn prepare_for_decode_batch(&self, batch: usize) -> Result<DecodeSnapshot> {
        if batch <= 1 {
            // Nothing to do for batch=1; return a snapshot of the current
            // (decode) shapes so restore_decode_shapes is a no-op.
            let graph = self.graph.read();
            let mut gemm_m_values = Vec::new();
            let mut attention_seq_len_values = Vec::new();
            for op in &graph.ops {
                if let MicroOpType::Gemm { m, .. } = op.op_type {
                    gemm_m_values.push(m);
                }
                match op.op_type {
                    MicroOpType::FlashAttention { seq_len, .. } => {
                        attention_seq_len_values.push(seq_len);
                    }
                    MicroOpType::Attention { seq_len, .. } => {
                        attention_seq_len_values.push(seq_len);
                    }
                    MicroOpType::PagedAttentionV2 { seq_len, .. } => {
                        attention_seq_len_values.push(seq_len);
                    }
                    MicroOpType::FusedRopeFlashAttention { seq_len, .. } => {
                        attention_seq_len_values.push(seq_len);
                    }
                    _ => {}
                }
            }
            return Ok(DecodeSnapshot {
                tensor_shapes: graph.tensor_shapes.clone(),
                gemm_m_values,
                attention_seq_len_values,
            });
        }

        // Snapshot current (decode) tensor shapes + Gemm m + attn seq_len.
        let mut snapshot = DecodeSnapshot {
            tensor_shapes: self.graph.read().tensor_shapes.clone(),
            gemm_m_values: Vec::new(),
            attention_seq_len_values: Vec::new(),
        };
        for op in &self.graph.read().ops {
            if let MicroOpType::Gemm { m, .. } = op.op_type {
                snapshot.gemm_m_values.push(m);
            }
            match op.op_type {
                MicroOpType::FlashAttention { seq_len, .. } => {
                    snapshot.attention_seq_len_values.push(seq_len);
                }
                MicroOpType::Attention { seq_len, .. } => {
                    snapshot.attention_seq_len_values.push(seq_len);
                }
                MicroOpType::PagedAttentionV2 { seq_len, .. } => {
                    snapshot.attention_seq_len_values.push(seq_len);
                }
                MicroOpType::FusedRopeFlashAttention { seq_len, .. } => {
                    snapshot.attention_seq_len_values.push(seq_len);
                }
                _ => {}
            }
        }

        // Identify weight tensors (rank-2 with last dim > 1, and all rank-1)
        // so we only resize activations, not weights. Mirrors prepare_for_prefill.
        let weight_tensor_ids: std::collections::HashSet<TensorId> = {
            let graph = self.graph.read();
            let mut weights = std::collections::HashSet::new();
            for &input_id in &graph.inputs {
                if let Some(shape) = graph.tensor_shapes.get(&input_id) {
                    if shape.dims.len() == 2 && shape.dims.last() != Some(&1) {
                        weights.insert(input_id);
                    }
                }
            }
            for (&tensor_id, shape) in &graph.tensor_shapes {
                if shape.dims.len() == 1 {
                    weights.insert(tensor_id);
                }
            }
            weights
        };

        // Resize the batch (first) axis of activation tensors. Decode keeps
        // seq=1, so only the leading 1 grows:
        //   [1, 1, hidden] -> [batch, 1, hidden]
        //   [1, 1]         -> [batch, 1]        (input token_ids / positions)
        //   [1, hidden]    -> [batch, hidden]   (flattened [batch*seq, hidden])
        let tensor_ids_to_resize: Vec<(TensorId, TensorShape)> = {
            let graph = self.graph.read();
            let mut resize_list = Vec::new();
            for (&tensor_id, shape) in &graph.tensor_shapes {
                if weight_tensor_ids.contains(&tensor_id) {
                    continue;
                }
                match shape.dims.as_slice() {
                    [1, 1, hidden] if *hidden > 1 => {
                        resize_list.push((
                            tensor_id,
                            TensorShape::new(vec![batch, 1, *hidden], shape.dtype),
                        ));
                    }
                    [1, 1] => {
                        resize_list
                            .push((tensor_id, TensorShape::new(vec![batch, 1], shape.dtype)));
                    }
                    [1, hidden] if *hidden > 1 => {
                        resize_list.push((
                            tensor_id,
                            TensorShape::new(vec![batch, *hidden], shape.dtype),
                        ));
                    }
                    _ => {}
                }
            }
            resize_list
        };

        for (tensor_id, new_shape) in &tensor_ids_to_resize {
            self.resize_buffer(*tensor_id, new_shape.clone())?;
        }

        // Update Gemm `m` (decode m = batch * seq_len = batch). Only Gemms
        // whose original m was 1 (the decode-batch=1 value) grow.
        {
            let mut graph = self.graph.write();
            let mut gemm_idx = 0;
            for op in &mut graph.ops {
                if let MicroOpType::Gemm { ref mut m, .. } = op.op_type {
                    if snapshot.gemm_m_values[gemm_idx] == 1 {
                        *m = batch;
                    }
                    gemm_idx += 1;
                }
            }
        }

        Ok(snapshot)
    }

    /// Restore the session to decode shapes (seq_len=1) after a prefill pass.
    ///
    /// This reverses the changes made by `prepare_for_prefill`, restoring
    /// all tensor shapes, Gemm m parameters, and attention seq_len parameters
    /// to their original decode values.
    pub fn restore_decode_shapes(&self, snapshot: DecodeSnapshot) -> Result<()> {
        // Restore tensor shapes and resize buffers
        for (&tensor_id, original_shape) in &snapshot.tensor_shapes {
            let current_shape = self.graph.read().tensor_shapes.get(&tensor_id).cloned();
            if current_shape.as_ref() != Some(original_shape) {
                self.resize_buffer(tensor_id, original_shape.clone())?;
            }
        }

        // Restore Gemm m parameters
        {
            let mut graph = self.graph.write();
            let mut gemm_idx = 0;
            for op in &mut graph.ops {
                if let MicroOpType::Gemm { ref mut m, .. } = op.op_type {
                    *m = snapshot.gemm_m_values[gemm_idx];
                    gemm_idx += 1;
                }
            }
        }

        // Restore FlashAttention, Attention, and PagedAttentionV2 seq_len
        // parameters (PagedAttentionV2 restores identically — see collection).
        {
            let mut graph = self.graph.write();
            let mut attn_idx = 0;
            for op in &mut graph.ops {
                match op.op_type {
                    MicroOpType::FlashAttention {
                        seq_len: ref mut sl,
                        ..
                    } => {
                        *sl = snapshot.attention_seq_len_values[attn_idx];
                        attn_idx += 1;
                    }
                    MicroOpType::Attention {
                        seq_len: ref mut sl,
                        ..
                    } => {
                        *sl = snapshot.attention_seq_len_values[attn_idx];
                        attn_idx += 1;
                    }
                    MicroOpType::PagedAttentionV2 {
                        seq_len: ref mut sl,
                        ..
                    } => {
                        *sl = snapshot.attention_seq_len_values[attn_idx];
                        attn_idx += 1;
                    }
                    MicroOpType::FusedRopeFlashAttention {
                        seq_len: ref mut sl,
                        ..
                    } => {
                        *sl = snapshot.attention_seq_len_values[attn_idx];
                        attn_idx += 1;
                    }
                    _ => {}
                }
            }
        }

        Ok(())
    }

    /// Find attention-related operations in the graph
    ///
    /// Returns information about each attention op for KV cache layer slicing.
    pub fn find_attention_ops(&self) -> Vec<AttentionOpInfo> {
        let graph = self.graph.read();
        let mut result = Vec::new();
        for (idx, op) in graph.ops.iter().enumerate() {
            match &op.op_type {
                MicroOpType::FlashAttention {
                    num_heads,
                    head_dim,
                    seq_len,
                    num_kv_heads,
                    ..
                } => {
                    result.push(AttentionOpInfo {
                        op_index: idx,
                        attention_type: AttentionType::FlashAttention,
                        num_heads: *num_heads,
                        num_kv_heads: num_kv_heads.unwrap_or(*num_heads),
                        head_dim: *head_dim,
                        seq_len: *seq_len,
                    });
                }
                MicroOpType::Attention {
                    num_heads,
                    head_dim,
                    seq_len,
                    num_kv_heads,
                    ..
                } => {
                    result.push(AttentionOpInfo {
                        op_index: idx,
                        attention_type: AttentionType::StandardAttention,
                        num_heads: *num_heads,
                        num_kv_heads: num_kv_heads.unwrap_or(*num_heads),
                        head_dim: *head_dim,
                        seq_len: *seq_len,
                    });
                }
                MicroOpType::RoPE {
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    ..
                } => {
                    result.push(AttentionOpInfo {
                        op_index: idx,
                        attention_type: AttentionType::RoPE,
                        num_heads: *num_q_heads,
                        num_kv_heads: *num_kv_heads,
                        head_dim: *head_dim,
                        seq_len: 0,
                    });
                }
                _ => {}
            }
        }
        result
    }

    /// Get the number of ops in the graph
    pub fn num_ops(&self) -> usize {
        self.graph.read().ops.len()
    }
}

impl Drop for InferenceSession {
    fn drop(&mut self) {
        let _ = self.executor.free_buffers();
    }
}

/// Information about attention-related ops in the graph
#[derive(Debug, Clone)]
pub struct AttentionOpInfo {
    pub op_index: usize,
    pub attention_type: AttentionType,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub head_dim: usize,
    pub seq_len: usize,
}

/// Type of attention operation
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AttentionType {
    FlashAttention,
    StandardAttention,
    RoPE,
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::RwLock;
    use rullur_core::{
        BackendType, BufferId, BufferMap, DataType, MicroOpTrait, RullurError, TensorShape,
    };
    use rullur_decomposer::GraphBuilder;
    use rullur_micro_ops::MicroOpType;
    use std::collections::HashMap;

    // Mock backend for testing
    struct MockBackend {
        buffers: RwLock<HashMap<BufferId, Vec<u8>>>,
        next_id: RwLock<u64>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                buffers: RwLock::new(HashMap::new()),
                next_id: RwLock::new(0),
            }
        }
    }

    impl Backend for MockBackend {
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn execute_micro_op(&self, _op: &dyn MicroOpTrait, _buffers: &BufferMap) -> Result<()> {
            Ok(())
        }

        fn allocate_buffer(&self, shape: &TensorShape) -> Result<BufferId> {
            let mut next_id = self.next_id.write();
            let id = BufferId(*next_id);
            *next_id += 1;

            let mut buffers = self.buffers.write();
            buffers.insert(id, vec![0u8; shape.size_bytes()]);

            Ok(id)
        }

        fn free_buffer(&self, buffer_id: BufferId) -> Result<()> {
            self.buffers.write().remove(&buffer_id);
            Ok(())
        }

        fn synchronize(&self) -> Result<()> {
            Ok(())
        }

        fn copy_buffer(&self, _src: BufferId, _dst: BufferId, _size: usize) -> Result<()> {
            Ok(())
        }

        fn copy_host_to_device(&self, src: &[u8], dst: BufferId) -> Result<()> {
            let mut buffers = self.buffers.write();
            let buffer = buffers
                .get_mut(&dst)
                .ok_or_else(|| RullurError::Backend("Buffer not found".to_string()))?;

            if src.len() > buffer.len() {
                return Err(RullurError::Backend(
                    "Data too large for buffer".to_string(),
                ));
            }

            buffer[..src.len()].copy_from_slice(src);
            Ok(())
        }

        fn copy_device_to_host(&self, src: BufferId, dst: &mut [u8]) -> Result<()> {
            let buffers = self.buffers.read();
            let buffer = buffers
                .get(&src)
                .ok_or_else(|| RullurError::Backend("Buffer not found".to_string()))?;

            if dst.len() < buffer.len() {
                return Err(RullurError::Backend(
                    "Destination buffer too small".to_string(),
                ));
            }

            dst[..buffer.len()].copy_from_slice(buffer);
            Ok(())
        }

        fn backend_type(&self) -> BackendType {
            BackendType::Cpu
        }

        fn total_memory(&self) -> usize {
            1024 * 1024 * 1024
        }

        fn free_memory(&self) -> usize {
            self.total_memory()
        }
    }

    #[test]
    fn test_session_creation() {
        let backend = Arc::new(MockBackend::new());

        let mut builder = GraphBuilder::new();
        let input_shape = TensorShape::new(vec![1, 10], DataType::F32);
        let output_shape = TensorShape::new(vec![1, 10], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let output = builder.alloc_tensor(output_shape);

        builder.mark_inputs(vec![input]);
        builder.mark_outputs(vec![output]);

        let graph = builder.build().unwrap();

        let session = InferenceSession::new(backend, graph).unwrap();

        assert_eq!(session.input_ids().len(), 1);
        assert_eq!(session.output_ids().len(), 1);
    }

    #[test]
    fn test_session_execution() {
        let backend = Arc::new(MockBackend::new());

        let mut builder = GraphBuilder::new();

        let input_shape = TensorShape::new(vec![1, 10], DataType::F32);
        let weight_shape = TensorShape::new(vec![10, 20], DataType::F32);
        let output_shape = TensorShape::new(vec![1, 20], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let weight = builder.alloc_tensor(weight_shape);
        let output = builder.alloc_tensor(output_shape);

        builder
            .add_op(
                MicroOpType::Gemm {
                    trans_a: false,
                    trans_b: false,
                    m: 1,
                    n: 20,
                    k: 10,
                    alpha: 1.0,
                    beta: 0.0,
                },
                vec![input, weight],
                vec![output],
                400,
            )
            .unwrap();

        builder.mark_inputs(vec![input, weight]);
        builder.mark_outputs(vec![output]);

        let graph = builder.build().unwrap();

        let session = InferenceSession::new(backend, graph).unwrap();

        // Set inputs
        let input_data = vec![0u8; 40]; // 1x10 f32
        let weight_data = vec![0u8; 800]; // 10x20 f32

        session.set_input(0, &input_data).unwrap();
        session.set_input(1, &weight_data).unwrap();

        // Run inference
        session.run().unwrap();

        // Get output
        let mut output_data = vec![0u8; 80]; // 1x20 f32
        session.get_output(0, &mut output_data).unwrap();
    }

    #[test]
    fn test_prepare_for_prefill_and_restore() {
        use rullur_micro_ops::MicroOpType;

        let backend = Arc::new(MockBackend::new());
        let mut builder = GraphBuilder::new();

        // Simulate a LLaMA-like graph at decode shapes (batch=1, seq_len=1)
        let hidden = 64;
        let kv_hidden = 32;
        let vocab_size = 128;

        // Graph inputs: token_ids [1,1] U32, position_ids [1,1] U32
        let token_ids = builder.alloc_tensor(TensorShape::new(vec![1, 1], DataType::U32));
        let position_ids = builder.alloc_tensor(TensorShape::new(vec![1, 1], DataType::U32));

        // Weight-like tensors (2D, should NOT be resized)
        let embed_weight =
            builder.alloc_tensor(TensorShape::new(vec![vocab_size, hidden], DataType::F32));
        let q_weight = builder.alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32));
        let k_weight =
            builder.alloc_tensor(TensorShape::new(vec![hidden, kv_hidden], DataType::F32));

        // Activation tensors (3D with seq_len=1, should be resized)
        let embeddings = builder.alloc_tensor(TensorShape::new(vec![1, 1, hidden], DataType::F32));
        let q_proj = builder.alloc_tensor(TensorShape::new(vec![1, 1, hidden], DataType::F32));
        let k_proj = builder.alloc_tensor(TensorShape::new(vec![1, 1, kv_hidden], DataType::F32));
        let q_rope = builder.alloc_tensor(TensorShape::new(vec![1, 1, hidden], DataType::F32));
        let k_rope = builder.alloc_tensor(TensorShape::new(vec![1, 1, kv_hidden], DataType::F32));
        let attn_out = builder.alloc_tensor(TensorShape::new(vec![1, 1, hidden], DataType::F32));
        let logits = builder.alloc_tensor(TensorShape::new(vec![1, 1, vocab_size], DataType::F32));

        // Norm weight (1D, should NOT be resized)
        let norm_weight = builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32));

        // Add ops
        builder
            .add_op(
                MicroOpType::EmbeddingLookup {
                    vocab_size,
                    hidden_size: hidden,
                },
                vec![token_ids, embed_weight],
                vec![embeddings],
                64,
            )
            .unwrap();

        builder
            .add_op(
                MicroOpType::Gemm {
                    trans_a: false,
                    trans_b: false,
                    m: 1,
                    n: hidden,
                    k: hidden,
                    alpha: 1.0,
                    beta: 0.0,
                },
                vec![embeddings, q_weight],
                vec![q_proj],
                64,
            )
            .unwrap();

        builder
            .add_op(
                MicroOpType::Gemm {
                    trans_a: false,
                    trans_b: false,
                    m: 1,
                    n: kv_hidden,
                    k: hidden,
                    alpha: 1.0,
                    beta: 0.0,
                },
                vec![embeddings, k_weight],
                vec![k_proj],
                32,
            )
            .unwrap();

        builder
            .add_op(
                MicroOpType::RoPE {
                    theta: 10000.0,
                    max_seq_len: 2048,
                    rotary_dim: 8,
                    num_q_heads: 2,
                    num_kv_heads: 1,
                    head_dim: 32,
                    start_pos: 0,
                },
                vec![q_proj, k_proj],
                vec![q_rope, k_rope],
                32,
            )
            .unwrap();

        builder
            .add_op(
                MicroOpType::FlashAttention {
                    num_heads: 2,
                    head_dim: 32,
                    seq_len: 1,
                    causal: true,
                    num_kv_heads: Some(1),
                },
                vec![q_rope, k_rope, k_proj], // Using k_proj as v_proj for simplicity
                vec![attn_out],
                64,
            )
            .unwrap();

        builder
            .add_op(
                MicroOpType::Gemm {
                    trans_a: false,
                    trans_b: false,
                    m: 1,
                    n: vocab_size,
                    k: hidden,
                    alpha: 1.0,
                    beta: 0.0,
                },
                vec![attn_out, norm_weight], // Use norm_weight as a stand-in for lm_head
                vec![logits],
                128,
            )
            .unwrap();

        builder.mark_inputs(vec![
            token_ids,
            position_ids,
            embed_weight,
            q_weight,
            k_weight,
            norm_weight,
        ]);
        builder.mark_outputs(vec![logits]);

        let graph = builder.build().unwrap();
        let session = InferenceSession::new(backend, graph).unwrap();

        // Verify initial shapes
        assert_eq!(session.tensor_shape(token_ids).unwrap().dims, vec![1, 1]);
        assert_eq!(
            session.tensor_shape(embeddings).unwrap().dims,
            vec![1, 1, hidden]
        );
        assert_eq!(
            session.tensor_shape(q_proj).unwrap().dims,
            vec![1, 1, hidden]
        );
        assert_eq!(
            session.tensor_shape(k_proj).unwrap().dims,
            vec![1, 1, kv_hidden]
        );
        assert_eq!(
            session.tensor_shape(logits).unwrap().dims,
            vec![1, 1, vocab_size]
        );
        // Weights should be unchanged
        assert_eq!(
            session.tensor_shape(embed_weight).unwrap().dims,
            vec![vocab_size, hidden]
        );
        assert_eq!(
            session.tensor_shape(q_weight).unwrap().dims,
            vec![hidden, hidden]
        );
        assert_eq!(
            session.tensor_shape(norm_weight).unwrap().dims,
            vec![hidden]
        );

        // Prepare for prefill with seq_len=10
        let snapshot = session.prepare_for_prefill(10).unwrap();

        // Verify shapes are updated
        assert_eq!(session.tensor_shape(token_ids).unwrap().dims, vec![1, 10]);
        assert_eq!(
            session.tensor_shape(position_ids).unwrap().dims,
            vec![1, 10]
        );
        assert_eq!(
            session.tensor_shape(embeddings).unwrap().dims,
            vec![1, 10, hidden]
        );
        assert_eq!(
            session.tensor_shape(q_proj).unwrap().dims,
            vec![1, 10, hidden]
        );
        assert_eq!(
            session.tensor_shape(k_proj).unwrap().dims,
            vec![1, 10, kv_hidden]
        );
        assert_eq!(
            session.tensor_shape(q_rope).unwrap().dims,
            vec![1, 10, hidden]
        );
        assert_eq!(
            session.tensor_shape(k_rope).unwrap().dims,
            vec![1, 10, kv_hidden]
        );
        assert_eq!(
            session.tensor_shape(attn_out).unwrap().dims,
            vec![1, 10, hidden]
        );
        assert_eq!(
            session.tensor_shape(logits).unwrap().dims,
            vec![1, 10, vocab_size]
        );
        // Weights should still be unchanged
        assert_eq!(
            session.tensor_shape(embed_weight).unwrap().dims,
            vec![vocab_size, hidden]
        );
        assert_eq!(
            session.tensor_shape(q_weight).unwrap().dims,
            vec![hidden, hidden]
        );
        assert_eq!(
            session.tensor_shape(norm_weight).unwrap().dims,
            vec![hidden]
        );

        // Verify op parameters were updated
        {
            let graph = session.graph();
            // Check Gemm m values
            for op in &graph.ops {
                if let MicroOpType::Gemm { m, .. } = op.op_type {
                    assert_eq!(m, 10, "Gemm m should be seq_len=10");
                }
                if let MicroOpType::FlashAttention { seq_len, .. } = op.op_type {
                    assert_eq!(
                        seq_len, 10,
                        "FlashAttention seq_len should be 10 after prepare_for_prefill"
                    );
                }
            }
        }

        // Restore decode shapes
        session.restore_decode_shapes(snapshot).unwrap();

        // Verify shapes are restored
        assert_eq!(session.tensor_shape(token_ids).unwrap().dims, vec![1, 1]);
        assert_eq!(session.tensor_shape(position_ids).unwrap().dims, vec![1, 1]);
        assert_eq!(
            session.tensor_shape(embeddings).unwrap().dims,
            vec![1, 1, hidden]
        );
        assert_eq!(
            session.tensor_shape(q_proj).unwrap().dims,
            vec![1, 1, hidden]
        );
        assert_eq!(
            session.tensor_shape(logits).unwrap().dims,
            vec![1, 1, vocab_size]
        );
        // Weights unchanged
        assert_eq!(
            session.tensor_shape(embed_weight).unwrap().dims,
            vec![vocab_size, hidden]
        );

        // Verify op parameters were restored
        {
            let graph = session.graph();
            for op in &graph.ops {
                if let MicroOpType::Gemm { m, .. } = op.op_type {
                    assert_eq!(m, 1, "Gemm m should be restored to 1");
                }
                if let MicroOpType::FlashAttention { seq_len, .. } = op.op_type {
                    assert_eq!(seq_len, 1, "FlashAttention seq_len should be restored to 1");
                }
            }
        }
    }

    /// D011 step 3 (MEDIUM): `prepare_for_decode_batch(batch)` grows the batch
    /// (first) axis of decode activation tensors — `[1,1,hidden]` ->
    /// `[batch,1,hidden]`, `[1,1]` -> `[batch,1]` — leaves the seq axis at 1,
    /// grows decode Gemm `m` from 1 to `batch`, leaves attention `seq_len` at 1
    /// (the per-request cache length is read inside the CUDA dispatch), and
    /// never touches weights. `restore_decode_shapes` reverses it. Mirrors
    /// `test_prepare_for_prefill_and_restore` (which grows the seq axis).
    #[test]
    fn test_prepare_for_decode_batch_and_restore() {
        use rullur_micro_ops::MicroOpType;

        let backend = Arc::new(MockBackend::new());
        let mut builder = GraphBuilder::new();

        let hidden = 64;
        let kv_hidden = 32;
        let vocab_size = 128;
        let batch = 4;

        let token_ids = builder.alloc_tensor(TensorShape::new(vec![1, 1], DataType::U32));
        let position_ids = builder.alloc_tensor(TensorShape::new(vec![1, 1], DataType::U32));
        let embed_weight =
            builder.alloc_tensor(TensorShape::new(vec![vocab_size, hidden], DataType::F32));
        let q_weight = builder.alloc_tensor(TensorShape::new(vec![hidden, hidden], DataType::F32));
        let k_weight =
            builder.alloc_tensor(TensorShape::new(vec![hidden, kv_hidden], DataType::F32));
        let embeddings = builder.alloc_tensor(TensorShape::new(vec![1, 1, hidden], DataType::F32));
        let q_proj = builder.alloc_tensor(TensorShape::new(vec![1, 1, hidden], DataType::F32));
        let k_proj = builder.alloc_tensor(TensorShape::new(vec![1, 1, kv_hidden], DataType::F32));
        let q_rope = builder.alloc_tensor(TensorShape::new(vec![1, 1, hidden], DataType::F32));
        let k_rope = builder.alloc_tensor(TensorShape::new(vec![1, 1, kv_hidden], DataType::F32));
        let attn_out = builder.alloc_tensor(TensorShape::new(vec![1, 1, hidden], DataType::F32));
        let logits = builder.alloc_tensor(TensorShape::new(vec![1, 1, vocab_size], DataType::F32));
        let norm_weight = builder.alloc_tensor(TensorShape::new(vec![hidden], DataType::F32));

        builder
            .add_op(
                MicroOpType::EmbeddingLookup {
                    vocab_size,
                    hidden_size: hidden,
                },
                vec![token_ids, embed_weight],
                vec![embeddings],
                64,
            )
            .unwrap();
        builder
            .add_op(
                MicroOpType::Gemm {
                    trans_a: false,
                    trans_b: false,
                    m: 1,
                    n: hidden,
                    k: hidden,
                    alpha: 1.0,
                    beta: 0.0,
                },
                vec![embeddings, q_weight],
                vec![q_proj],
                64,
            )
            .unwrap();
        builder
            .add_op(
                MicroOpType::Gemm {
                    trans_a: false,
                    trans_b: false,
                    m: 1,
                    n: kv_hidden,
                    k: hidden,
                    alpha: 1.0,
                    beta: 0.0,
                },
                vec![embeddings, k_weight],
                vec![k_proj],
                32,
            )
            .unwrap();
        builder
            .add_op(
                MicroOpType::RoPE {
                    theta: 10000.0,
                    max_seq_len: 2048,
                    rotary_dim: 8,
                    num_q_heads: 2,
                    num_kv_heads: 1,
                    head_dim: 32,
                    start_pos: 0,
                },
                vec![q_proj, k_proj],
                vec![q_rope, k_rope],
                32,
            )
            .unwrap();
        builder
            .add_op(
                MicroOpType::FlashAttention {
                    num_heads: 2,
                    head_dim: 32,
                    seq_len: 1,
                    causal: true,
                    num_kv_heads: Some(1),
                },
                vec![q_rope, k_rope, k_proj],
                vec![attn_out],
                64,
            )
            .unwrap();
        builder
            .add_op(
                MicroOpType::Gemm {
                    trans_a: false,
                    trans_b: false,
                    m: 1,
                    n: vocab_size,
                    k: hidden,
                    alpha: 1.0,
                    beta: 0.0,
                },
                vec![attn_out, norm_weight],
                vec![logits],
                128,
            )
            .unwrap();
        builder.mark_inputs(vec![
            token_ids,
            position_ids,
            embed_weight,
            q_weight,
            k_weight,
            norm_weight,
        ]);
        builder.mark_outputs(vec![logits]);

        let graph = builder.build().unwrap();
        let session = InferenceSession::new(backend, graph).unwrap();

        // batch=1 is a no-op: shapes unchanged, snapshot captures current state.
        let snap1 = session.prepare_for_decode_batch(1).unwrap();
        assert_eq!(session.tensor_shape(token_ids).unwrap().dims, vec![1, 1]);
        assert_eq!(
            session.tensor_shape(embeddings).unwrap().dims,
            vec![1, 1, hidden]
        );
        session.restore_decode_shapes(snap1).unwrap();

        // batch=4 grows the batch axis; seq stays 1.
        let snapshot = session.prepare_for_decode_batch(batch).unwrap();
        assert_eq!(
            session.tensor_shape(token_ids).unwrap().dims,
            vec![batch, 1]
        );
        assert_eq!(
            session.tensor_shape(position_ids).unwrap().dims,
            vec![batch, 1]
        );
        assert_eq!(
            session.tensor_shape(embeddings).unwrap().dims,
            vec![batch, 1, hidden]
        );
        assert_eq!(
            session.tensor_shape(q_proj).unwrap().dims,
            vec![batch, 1, hidden]
        );
        assert_eq!(
            session.tensor_shape(k_proj).unwrap().dims,
            vec![batch, 1, kv_hidden]
        );
        assert_eq!(
            session.tensor_shape(attn_out).unwrap().dims,
            vec![batch, 1, hidden]
        );
        assert_eq!(
            session.tensor_shape(logits).unwrap().dims,
            vec![batch, 1, vocab_size]
        );
        // Weights untouched.
        assert_eq!(
            session.tensor_shape(embed_weight).unwrap().dims,
            vec![vocab_size, hidden]
        );
        assert_eq!(
            session.tensor_shape(q_weight).unwrap().dims,
            vec![hidden, hidden]
        );
        assert_eq!(
            session.tensor_shape(norm_weight).unwrap().dims,
            vec![hidden]
        );

        // Gemm m grew to batch; attention seq_len stayed 1.
        {
            let graph = session.graph();
            for op in &graph.ops {
                if let MicroOpType::Gemm { m, .. } = op.op_type {
                    assert_eq!(m, batch, "Gemm m should be decode batch");
                }
                if let MicroOpType::FlashAttention { seq_len, .. } = op.op_type {
                    assert_eq!(
                        seq_len, 1,
                        "FlashAttention seq_len stays 1 for decode-batch"
                    );
                }
            }
        }

        // Restore returns everything to [1, 1, ...] / m=1.
        session.restore_decode_shapes(snapshot).unwrap();
        assert_eq!(session.tensor_shape(token_ids).unwrap().dims, vec![1, 1]);
        assert_eq!(
            session.tensor_shape(embeddings).unwrap().dims,
            vec![1, 1, hidden]
        );
        assert_eq!(
            session.tensor_shape(logits).unwrap().dims,
            vec![1, 1, vocab_size]
        );
        {
            let graph = session.graph();
            for op in &graph.ops {
                if let MicroOpType::Gemm { m, .. } = op.op_type {
                    assert_eq!(m, 1, "Gemm m restored to 1");
                }
                if let MicroOpType::FlashAttention { seq_len, .. } = op.op_type {
                    assert_eq!(seq_len, 1, "FlashAttention seq_len restored to 1");
                }
            }
        }
    }
}
