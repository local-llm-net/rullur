//! Full Llama model decomposition

use crate::graph::GraphBuilder;
use crate::llama::{LlamaDecomposer, TransformerLayerWeights};
use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_model_loader::ModelMetadata;

/// Full Llama model weights
pub struct LlamaModelWeights {
    /// Token embedding weights [vocab_size, hidden_size]
    pub token_embeddings: TensorId,

    /// Weights for each transformer layer
    pub layers: Vec<TransformerLayerWeights>,

    /// Fused QKV projection weights per layer, `[q_dim+k_dim+v_dim, hidden]`
    /// (row-stack of q/k/v). `Some` only when `RULLUR_FUSED_QKV=1` — the
    /// decomposer then emits one fused GEMM + a `FusedQKVProj` split per layer
    /// instead of 3 separate Q/K/V GEMMs. When `None` (default), the layer's
    /// `q_weight`/`k_weight`/`v_weight` are used (the unfused, verified path).
    pub qkv_weights: Vec<Option<TensorId>>,

    /// Fused MLP gate+up projection weights per layer, `[2*intermediate, hidden]`
    /// (row-stack of gate then up). `Some` only when `RULLUR_FUSED_MLP=1` — the
    /// decomposer then emits one fused GEMM + a `FusedGateUpProj` split per layer
    /// instead of 2 separate gate/up GEMMs. When `None` (default), the layer's
    /// `gate_weight`/`up_weight` are used (the unfused, verified path).
    pub gate_up_weights: Vec<Option<TensorId>>,

    /// Final RMS norm weight [hidden_size]
    pub final_norm: TensorId,

    /// LM head weights [vocab_size, hidden_size]
    /// If None, uses tied weights (same as token_embeddings)
    pub lm_head: Option<TensorId>,

    /// Whether lm_head is tied to token_embeddings
    pub tied_weights: bool,

    /// Paged-KV bridge state tensors (graph inputs, NOT weights). `Some` only
    /// when `RULLUR_PAGED_KV=1` — the decomposer then emits `PagedAttentionV2`
    /// per layer instead of `FlashAttention`. `get_weight_tensor_ids` excludes
    /// these; see [`PagedState`].
    pub paged_state: Option<PagedState>,
}

/// Read the `RULLUR_FUSED_QKV` env gate.
///
/// Off by default — the verified LLaMA path (3 separate Q/K/V GEMMs) is
/// byte-identical to HEAD. `RULLUR_FUSED_QKV=1` opts into the fused
/// QKV-projection path (1 GEMM + 1 split per layer), mirroring the
/// `RULLUR_FORCE_CUDA_GRAPH` / `RULLUR_DISABLE_CUDA_GRAPH` precedent. The flag
/// is read once at model construction (graph-build time) and independently in
/// the loader dispatch; both see the same process-level value.
pub fn fused_qkv_enabled() -> bool {
    std::env::var("RULLUR_FUSED_QKV")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Read the `RULLUR_FUSED_MLP` env gate (#18 follow-on).
///
/// Off by default — the verified LLaMA MLP path (2 separate gate/up GEMMs) is
/// byte-identical to HEAD. `RULLUR_FUSED_MLP=1` opts into the fused gate+up
/// projection path (1 GEMM + 1 split per layer), mirroring `fused_qkv_enabled`.
/// The flag is read once at model construction (graph-build time) and
/// independently in the loader dispatch; both see the same process-level
/// value. It is independent of `RULLUR_FUSED_QKV` — the four combinations are
/// all valid and unit-tested.
pub fn fused_mlp_enabled() -> bool {
    std::env::var("RULLUR_FUSED_MLP")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Read the `RULLUR_PAGED_KV` env gate (LARGE paged-KV bridge).
///
/// Off by default — the verified LLaMA attention path (`FlashAttention` over
/// the flat `CudaKVCache`) is byte-identical to HEAD. `RULLUR_PAGED_KV=1` opts
/// into routing attention through the 4D paged KV cache
/// (`PagedAttentionV2`, block tables, and a new scatter kernel), mirroring the
/// `RULLUR_FUSED_QKV`/`RULLUR_FUSED_MLP` precedent. The flag is read once at
/// model construction (graph-build time); it branches ONLY the attention-op
/// emission, NOT `allocate_weights`/`get_weight_tensor_ids` (paged KV is a
/// cache-layout change, not a weight change — no loader branch needed). The
/// first slice is correctness-only on TinyLlama (head_dim=64, GQA 32→4) at
/// `gpu_max_batch=1`; variable-length multi-request batching, prefix-cache
/// hits, and FP16/BF16 are follow-ons.
pub fn paged_kv_enabled() -> bool {
    std::env::var("RULLUR_PAGED_KV")
        .map(|v| v == "1" || v.eq_ignore_ascii_case("true"))
        .unwrap_or(false)
}

/// Paged-KV bridge state tensors — graph inputs that are NOT weights.
///
/// Allocated once at graph-build time when `RULLUR_PAGED_KV=1` and registered
/// as graph inputs (after `input_ids`/`position_ids`). The executor's
/// `allocate_buffers` allocates a persistent device buffer for each; the
/// scatter kernel writes K/V into `k_cache_4d`/`v_cache_4d` in place, and
/// `block_tables`/`seq_lens` are re-uploaded each step via `set_input`.
/// `get_weight_tensor_ids` deliberately EXCLUDES these (they are not loaded
/// from safetensors).
#[derive(Clone, Copy)]
pub struct PagedState {
    /// 4D K cache `[num_layers, num_blocks, block_size, num_kv_heads*head_dim]` (F32).
    pub k_cache_4d: TensorId,
    /// 4D V cache, same shape as `k_cache_4d` (F32).
    pub v_cache_4d: TensorId,
    /// Per-sequence block table `[batch, max_num_blocks_per_seq]` (U32).
    pub block_tables: TensorId,
    /// Per-sequence post-step total length `[batch]` (U32).
    pub seq_lens: TensorId,
    /// Block size in tokens (16, system-wide default).
    pub block_size: usize,
    /// Total blocks in the cache pool. Sized for `max_batch` concurrent
    /// requests: `max_batch * ceil(max_seq_len / block_size)` (the worst case
    /// where every active request is at `max_seq_len`). For `max_batch=1`
    /// (the verified batch=1 slice) this collapses to
    /// `ceil(max_seq_len / block_size)`.
    pub num_blocks: usize,
    /// Max blocks a single sequence may use (`ceil(max_seq_len / block_size)`).
    pub max_num_blocks_per_seq: usize,
    /// Max concurrent requests the pool + `block_tables`/`seq_lens` leading
    /// dim are sized for. `forward()` pads per-step uploads to `max_batch`
    /// rows (zeros beyond the active `batch`) so the host->device copy is
    /// exact-sized; the kernel grid reads only the active `batch` rows.
    pub max_batch: usize,
}

/// Full Llama model decomposer
pub struct LlamaModel {
    metadata: ModelMetadata,
    decomposer: LlamaDecomposer,
    tied_weights: bool,
    fused_qkv: bool,
    fused_mlp: bool,
    paged_kv: bool,
    /// Max concurrent decode requests the paged-KV pool must hold (the 4D
    /// cache pool is sized `max_batch * ceil(max_seq_len / block_size)`
    /// blocks, and `block_tables`/`seq_lens` graph inputs are baked at
    /// `[max_batch, max_num_blocks_per_seq]` / `[max_batch]`). Defaults to 1
    /// (the verified batch=1 slice); the loader threads the runtime
    /// `gpu_max_batch` (TOML `RuntimeConfig`) in via [`Self::with_max_batch`]
    /// so the pool is sized from the SAME source the scheduler clamps to
    /// (`min(max_batch_size, gpu_max_batch) <= gpu_max_batch <= pool`). Only
    /// consulted when `paged_kv` is on; irrelevant otherwise (the default-OFF
    /// path is byte-identical to HEAD).
    max_batch: usize,
}

impl LlamaModel {
    /// Create a new Llama model decomposer.
    ///
    /// `fused_qkv` follows the `RULLUR_FUSED_QKV` env gate (see
    /// [`fused_qkv_enabled`]); `fused_mlp` follows the `RULLUR_FUSED_MLP` env
    /// gate (see [`fused_mlp_enabled`]); `paged_kv` follows the
    /// `RULLUR_PAGED_KV` env gate (see [`paged_kv_enabled`]); `tied_weights`
    /// follows `metadata`. The paged-KV pool is sized for `max_batch=1`
    /// (the verified batch=1 slice); use [`Self::with_max_batch`] to size it
    /// for concurrent decode (`gpu_max_batch > 1`).
    pub fn new(metadata: ModelMetadata) -> Self {
        let tied = metadata.tie_word_embeddings;
        Self::construct(
            metadata,
            tied,
            fused_qkv_enabled(),
            fused_mlp_enabled(),
            paged_kv_enabled(),
            1,
        )
    }

    /// Create with explicit tie_word_embeddings override.
    pub fn with_tied_weights(metadata: ModelMetadata, tied_weights: bool) -> Self {
        Self::construct(
            metadata,
            tied_weights,
            fused_qkv_enabled(),
            fused_mlp_enabled(),
            paged_kv_enabled(),
            1,
        )
    }

    /// Create with an explicit `fused_qkv` override (test-friendly — avoids
    /// mutating the process-global `RULLUR_FUSED_QKV` env var from tests).
    pub fn with_fused_qkv(metadata: ModelMetadata, fused_qkv: bool) -> Self {
        let tied = metadata.tie_word_embeddings;
        Self::construct(
            metadata,
            tied,
            fused_qkv,
            fused_mlp_enabled(),
            paged_kv_enabled(),
            1,
        )
    }

    /// Create with an explicit `fused_mlp` override (test-friendly — avoids
    /// mutating the process-global `RULLUR_FUSED_MLP` env var from tests).
    /// `fused_qkv` follows the `RULLUR_FUSED_QKV` env gate.
    pub fn with_fused_mlp(metadata: ModelMetadata, fused_mlp: bool) -> Self {
        let tied = metadata.tie_word_embeddings;
        Self::construct(
            metadata,
            tied,
            fused_qkv_enabled(),
            fused_mlp,
            paged_kv_enabled(),
            1,
        )
    }

    /// Create with explicit `fused_qkv` AND `fused_mlp` overrides (test-friendly
    /// — drives all four flag combinations without touching process env).
    pub fn with_fuses(metadata: ModelMetadata, fused_qkv: bool, fused_mlp: bool) -> Self {
        let tied = metadata.tie_word_embeddings;
        Self::construct(metadata, tied, fused_qkv, fused_mlp, paged_kv_enabled(), 1)
    }

    /// Create with an explicit `paged_kv` override (test-friendly — avoids
    /// mutating the process-global `RULLUR_PAGED_KV` env var from tests). The
    /// fuse flags follow their env gates. `paged_kv=true` emits
    /// `PagedAttentionV2` per layer + allocates the 4D paged state tensors.
    /// The paged pool is sized for `max_batch=1`; use [`Self::with_max_batch`]
    /// for concurrent decode.
    pub fn with_paged_kv(metadata: ModelMetadata, paged_kv: bool) -> Self {
        let tied = metadata.tie_word_embeddings;
        Self::construct(
            metadata,
            tied,
            fused_qkv_enabled(),
            fused_mlp_enabled(),
            paged_kv,
            1,
        )
    }

    /// Create with an explicit `max_batch` (the paged-KV pool concurrency).
    ///
    /// The fuse + paged flags follow their env gates. `max_batch` sizes the
    /// 4D paged-KV pool (`max_batch * ceil(max_seq_len / block_size)` blocks)
    /// and the `block_tables`/`seq_lens` graph-input leading dim. The loader
    /// passes the runtime `gpu_max_batch` here so the pool is sized from the
    /// same source the scheduler clamps to. Only consulted when
    /// `RULLUR_PAGED_KV=1`; irrelevant (and harmless) otherwise.
    pub fn with_max_batch(metadata: ModelMetadata, max_batch: usize) -> Self {
        let tied = metadata.tie_word_embeddings;
        Self::construct(
            metadata,
            tied,
            fused_qkv_enabled(),
            fused_mlp_enabled(),
            paged_kv_enabled(),
            max_batch.max(1),
        )
    }

    /// Create with explicit `paged_kv` AND `max_batch` overrides (test-friendly
    /// — drives the paged-on + concurrent-decode configuration without
    /// mutating process env). The fuse flags follow their env gates.
    pub fn with_paged_kv_and_max_batch(
        metadata: ModelMetadata,
        paged_kv: bool,
        max_batch: usize,
    ) -> Self {
        let tied = metadata.tie_word_embeddings;
        Self::construct(
            metadata,
            tied,
            fused_qkv_enabled(),
            fused_mlp_enabled(),
            paged_kv,
            max_batch.max(1),
        )
    }

    fn construct(
        metadata: ModelMetadata,
        tied_weights: bool,
        fused_qkv: bool,
        fused_mlp: bool,
        paged_kv: bool,
        max_batch: usize,
    ) -> Self {
        let decomposer = LlamaDecomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
            tied_weights,
            fused_qkv,
            fused_mlp,
            paged_kv,
            max_batch: max_batch.max(1),
        }
    }

    /// Whether this model builds the fused-QKV graph (env-gated).
    pub fn fused_qkv(&self) -> bool {
        self.fused_qkv
    }

    /// Whether this model builds the fused-MLP (gate+up) graph (env-gated).
    pub fn fused_mlp(&self) -> bool {
        self.fused_mlp
    }

    /// Whether this model builds the paged-KV (4D `PagedAttentionV2`) graph
    /// (env-gated, `RULLUR_PAGED_KV`).
    pub fn paged_kv(&self) -> bool {
        self.paged_kv
    }

    /// Decompose the full Llama model
    ///
    /// Inputs:
    /// - token_ids: [batch_size, seq_len] (f32, treated as indices for EmbeddingLookup)
    /// - position_ids: [batch_size, seq_len] (f32, position indices for RoPE)
    ///
    /// Output: logits [batch_size, seq_len, vocab_size] as f32
    pub fn decompose_model(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        _position_ids: TensorId,
        weights: &LlamaModelWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        // 1. Embedding lookup: token_ids -> embeddings
        let embeddings_shape = TensorShape::new(
            vec![batch_size, seq_len, self.metadata.hidden_size],
            DataType::F32,
        );
        let embeddings = builder.alloc_tensor(embeddings_shape);

        builder.add_op(
            rullur_micro_ops::MicroOpType::EmbeddingLookup {
                vocab_size: self.metadata.vocab_size,
                hidden_size: self.metadata.hidden_size,
            },
            vec![token_ids, weights.token_embeddings],
            vec![embeddings],
            (batch_size * seq_len * self.metadata.hidden_size) as u64,
        )?;

        // 2. Pass through all transformer layers
        let mut x = embeddings;
        let paged = weights.paged_state.as_ref();
        for (layer_idx, ((layer_weights, qkv_weight), gate_up_weight)) in weights
            .layers
            .iter()
            .zip(weights.qkv_weights.iter())
            .zip(weights.gate_up_weights.iter())
            .enumerate()
        {
            let qkv = if self.fused_qkv {
                Some(qkv_weight.expect(
                    "fused graph: qkv_weight must be Some for every layer (allocate_weights invariant)",
                ))
            } else {
                None
            };
            let gate_up = if self.fused_mlp {
                Some(gate_up_weight.expect(
                    "fused graph: gate_up_weight must be Some for every layer (allocate_weights invariant)",
                ))
            } else {
                None
            };
            x = self.decomposer.decompose_transformer_layer_with_fuses(
                builder,
                x,
                layer_weights,
                qkv,
                gate_up,
                batch_size,
                seq_len,
                layer_idx,
                paged,
            )?;
        }

        // 3. Final RMS normalization
        x = self.decomposer.decompose_rms_norm(
            builder,
            x,
            weights.final_norm,
            batch_size,
            seq_len,
        )?;

        // 4. LM head projection
        // Weight is [vocab_size, hidden_size] from safetensors (out, in) convention.
        // We always use trans_b: true since all weights are in [out, in] format.
        let lm_weight = weights.lm_head.unwrap_or(weights.token_embeddings);

        let lm_head_output_shape = TensorShape::new(
            vec![batch_size, seq_len, self.metadata.vocab_size],
            DataType::F32,
        );
        let logits = builder.alloc_tensor(lm_head_output_shape);

        builder.add_op(
            rullur_micro_ops::MicroOpType::Gemm {
                trans_a: false,
                trans_b: true, // Always true: weights are [out, in] from safetensors
                m: batch_size * seq_len,
                n: self.metadata.vocab_size,
                k: self.metadata.hidden_size,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![x, lm_weight],
            vec![logits],
            (2 * batch_size * seq_len * self.metadata.hidden_size * self.metadata.vocab_size)
                as u64,
        )?;

        Ok(logits)
    }

    /// Decompose the full Llama model (legacy API without position_ids)
    ///
    /// Input: token_ids [batch_size, seq_len] (f32, will be treated as indices)
    /// Output: logits [batch_size, seq_len, vocab_size] as f32
    ///
    /// Creates position_ids internally as a graph input.
    pub fn decompose_model_legacy(
        &self,
        builder: &mut GraphBuilder,
        token_ids: TensorId,
        weights: &LlamaModelWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let pos_shape = TensorShape::new(vec![batch_size, seq_len], DataType::F32);
        let position_ids = builder.alloc_tensor(pos_shape);

        self.decompose_model(
            builder,
            token_ids,
            position_ids,
            weights,
            batch_size,
            seq_len,
        )
    }

    /// Allocate weights for the full model
    pub fn allocate_weights(&self, builder: &mut GraphBuilder) -> LlamaModelWeights {
        // Token embeddings [vocab_size, hidden_size]
        let token_embeddings_shape = TensorShape::new(
            vec![self.metadata.vocab_size, self.metadata.hidden_size],
            DataType::F32,
        );
        let token_embeddings = builder.alloc_tensor(token_embeddings_shape);

        // Allocate weights for all layers
        let mut layers = Vec::with_capacity(self.metadata.num_layers);
        let mut qkv_weights = Vec::with_capacity(self.metadata.num_layers);
        let mut gate_up_weights = Vec::with_capacity(self.metadata.num_layers);
        for _ in 0..self.metadata.num_layers {
            let (layer, qkv, gate_up) =
                self.allocate_layer_weights(builder, self.fused_qkv, self.fused_mlp);
            layers.push(layer);
            qkv_weights.push(qkv);
            gate_up_weights.push(gate_up);
        }

        // Final norm
        let final_norm_shape = TensorShape::new(vec![self.metadata.hidden_size], DataType::F32);
        let final_norm = builder.alloc_tensor(final_norm_shape);

        // LM head: only allocate if NOT tied
        // When tied, lm_head shares the embedding tensor [vocab_size, hidden_size]
        // When not tied, allocate separately [vocab_size, hidden_size]
        let lm_head = if self.tied_weights {
            None
        } else {
            let lm_head_shape = TensorShape::new(
                vec![self.metadata.vocab_size, self.metadata.hidden_size],
                DataType::F32,
            );
            Some(builder.alloc_tensor(lm_head_shape))
        };

        // Paged-KV state tensors (graph inputs, NOT weights). Sized from
        // metadata + `self.max_batch`: `num_blocks = max_batch *
        // ceil(max_seq_len / block_size)` (pool for `max_batch` concurrent
        // requests), `max_num_blocks_per_seq = ceil(max_seq_len / block_size)`
        // (per-seq cap, batch-independent), `block_tables = [max_batch,
        // max_num_blocks_per_seq]`, `seq_lens = [max_batch]`, block_size = 16
        // (system default). `get_weight_tensor_ids` excludes these; they are
        // registered as graph inputs via `paged_state_inputs` and allocated as
        // persistent device buffers by the executor. For `max_batch=1` (the
        // default / verified slice) the shapes collapse to the batch=1 forms.
        let paged_state = if self.paged_kv {
            Some(self.allocate_paged_state(builder))
        } else {
            None
        };

        LlamaModelWeights {
            token_embeddings,
            layers,
            qkv_weights,
            gate_up_weights,
            final_norm,
            lm_head,
            tied_weights: self.tied_weights,
            paged_state,
        }
    }

    /// Allocate the 4D paged-KV state tensors (graph inputs, not weights).
    ///
    /// `block_size = 16`, `max_num_blocks_per_seq = ceil(max_seq_len / 16)`
    /// (per-sequence cap, batch-independent), `num_blocks = max_batch *
    /// max_num_blocks_per_seq` (pool for `max_batch` concurrent requests —
    /// worst case: every active request at `max_seq_len`). The 4D K/V cache
    /// shape is `[num_layers, num_blocks, block_size, num_kv_heads*head_dim]`;
    /// `block_tables` is `[max_batch, max_num_blocks_per_seq]` U32 and
    /// `seq_lens` is `[max_batch]` U32. `forward()` pads per-step uploads to
    /// `max_batch` rows (zeros beyond the active `batch`) for an exact-sized
    /// host->device copy; the kernel grid reads only the active `batch` rows.
    /// For `max_batch=1` (default) the shapes collapse to the batch=1 forms.
    fn allocate_paged_state(&self, builder: &mut GraphBuilder) -> PagedState {
        let block_size = 16usize;
        let head_dim = self.metadata.hidden_size / self.metadata.num_heads;
        let kv_hidden = self.metadata.num_kv_heads * head_dim;
        let max_num_blocks_per_seq = self.metadata.max_seq_len.div_ceil(block_size);
        let num_blocks = self.max_batch * max_num_blocks_per_seq;

        let kv_cache_shape = TensorShape::new(
            vec![self.metadata.num_layers, num_blocks, block_size, kv_hidden],
            DataType::F32,
        );
        let block_tables_shape =
            TensorShape::new(vec![self.max_batch, max_num_blocks_per_seq], DataType::U32);
        let seq_lens_shape = TensorShape::new(vec![self.max_batch], DataType::U32);

        PagedState {
            k_cache_4d: builder.alloc_tensor(kv_cache_shape.clone()),
            v_cache_4d: builder.alloc_tensor(kv_cache_shape),
            block_tables: builder.alloc_tensor(block_tables_shape),
            seq_lens: builder.alloc_tensor(seq_lens_shape),
            block_size,
            num_blocks,
            max_num_blocks_per_seq,
            max_batch: self.max_batch,
        }
    }

    /// The paged-KV graph-input TensorIds in `mark_inputs` order, appended
    /// AFTER `[input_token, position_ids]`: `[block_tables, seq_lens,
    /// k_cache_4d, v_cache_4d]`. Empty when paged-KV is off (default).
    ///
    /// The order fixes the `set_input` indices consumed by
    /// `SessionBackedModel::forward` (`set_input(2, block_tables)`,
    /// `set_input(3, seq_lens)`); `k_cache_4d`/`v_cache_4d` at indices 4/5 are
    /// never `set_input`'d — `allocate_buffers` allocates them once and the
    /// scatter kernel writes in place.
    pub fn paged_state_inputs(&self, weights: &LlamaModelWeights) -> Vec<TensorId> {
        match weights.paged_state.as_ref() {
            Some(ps) => vec![ps.block_tables, ps.seq_lens, ps.k_cache_4d, ps.v_cache_4d],
            None => Vec::new(),
        }
    }

    /// Allocate weights for a single transformer layer.
    ///
    /// Returns the per-layer weight struct plus, when `fused_qkv` is set, the
    /// fused `qkv_weight` tensor `[q_dim+k_dim+v_dim, hidden]` (a row-stack of
    /// q/k/v), and when `fused_mlp` is set, the fused `gate_up_weight` tensor
    /// `[2*intermediate, hidden]` (a row-stack of gate then up). When a fuse is
    /// enabled, the corresponding struct fields (`q/k/v` and/or `gate/up`) are
    /// allocated as 1-element dummies — the fused graph never references or
    /// fills them, so no VRAM is wasted; only the fused weight carries the real
    /// projection weight. When a fuse is disabled (default), those fields get
    /// their real shapes (byte-identical to HEAD) and the returned fused slot
    /// is `None`. The two fuses are independent — all four combinations are
    /// valid.
    fn allocate_layer_weights(
        &self,
        builder: &mut GraphBuilder,
        fused_qkv: bool,
        fused_mlp: bool,
    ) -> (TransformerLayerWeights, Option<TensorId>, Option<TensorId>) {
        let hidden = self.metadata.hidden_size;
        let kv_hidden =
            self.metadata.num_kv_heads * (self.metadata.hidden_size / self.metadata.num_heads);
        let attn_norm_shape = TensorShape::new(vec![hidden], DataType::F32);

        // Fused QKV weight: [q_dim + k_dim + v_dim, hidden] (row-stack of q/k/v,
        // [out, in] convention). q_dim = hidden, k_dim = v_dim = kv_hidden.
        let qkv_weight = if fused_qkv {
            let qkv_rows = hidden + 2 * kv_hidden;
            Some(builder.alloc_tensor(TensorShape::new(vec![qkv_rows, hidden], DataType::F32)))
        } else {
            None
        };

        // When fused, q/k/v are dead — allocate 1-element dummies to satisfy
        // the struct without wasting VRAM (the fused path uses qkv_weight).
        // When unfused, allocate the real [out, in] shapes (current behavior).
        let (q_shape, k_shape, v_shape) = if fused_qkv {
            let dummy = TensorShape::new(vec![1], DataType::F32);
            (dummy.clone(), dummy.clone(), dummy)
        } else {
            (
                TensorShape::new(vec![hidden, hidden], DataType::F32),
                TensorShape::new(vec![kv_hidden, hidden], DataType::F32),
                TensorShape::new(vec![kv_hidden, hidden], DataType::F32),
            )
        };
        let o_weight_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);
        let mlp_norm_shape = attn_norm_shape.clone();

        // Fused gate+up weight: [2*intermediate, hidden] (row-stack of gate then
        // up, [out, in] convention — pure byte concatenation at load time).
        let gate_up_weight = if fused_mlp {
            let gate_up_rows = 2 * self.metadata.intermediate_size;
            Some(builder.alloc_tensor(TensorShape::new(vec![gate_up_rows, hidden], DataType::F32)))
        } else {
            None
        };

        // When fused, gate/up are dead — 1-element dummies (fused path uses
        // gate_up_weight). When unfused, real [intermediate, hidden] shapes.
        let (gate_shape, up_shape) = if fused_mlp {
            let dummy = TensorShape::new(vec![1], DataType::F32);
            (dummy.clone(), dummy)
        } else {
            let real =
                TensorShape::new(vec![self.metadata.intermediate_size, hidden], DataType::F32);
            (real.clone(), real)
        };
        let down_weight_shape =
            TensorShape::new(vec![hidden, self.metadata.intermediate_size], DataType::F32);

        let layer = TransformerLayerWeights {
            attn_norm_weight: builder.alloc_tensor(attn_norm_shape),
            q_weight: builder.alloc_tensor(q_shape),
            k_weight: builder.alloc_tensor(k_shape),
            v_weight: builder.alloc_tensor(v_shape),
            o_weight: builder.alloc_tensor(o_weight_shape),
            mlp_norm_weight: builder.alloc_tensor(mlp_norm_shape),
            gate_weight: builder.alloc_tensor(gate_shape),
            up_weight: builder.alloc_tensor(up_shape),
            down_weight: builder.alloc_tensor(down_weight_shape),
        };
        (layer, qkv_weight, gate_up_weight)
    }

    /// Get all weight tensor IDs in order for setting inputs.
    ///
    /// The order MUST match the loader's `llama_fused_srcs` list (the two are
    /// zipped positionally in `load_llama_fused_weights`). Per layer the order
    /// is `[attn_norm, (qkv | q,k,v), o, mlp_norm, (gate_up | gate,up), down]`:
    /// - `RULLUR_FUSED_QKV=1` → one `qkv` slot (vs 3 separate q/k/v).
    /// - `RULLUR_FUSED_MLP=1` → one `gate_up` slot (vs 2 separate gate/up).
    ///
    /// The two flags are independent (four combinations); when both are off
    /// this is the 9-per-layer unfused order, byte-identical to HEAD — but note
    /// the default path routes through the generic name-zip loader, not this
    /// function (which only runs when at least one fuse is enabled).
    pub fn get_weight_tensor_ids(&self, weights: &LlamaModelWeights) -> Vec<TensorId> {
        let mut ids = Vec::new();

        // Token embeddings
        ids.push(weights.token_embeddings);

        // All layer weights
        for ((layer, qkv), gate_up) in weights
            .layers
            .iter()
            .zip(weights.qkv_weights.iter())
            .zip(weights.gate_up_weights.iter())
        {
            ids.push(layer.attn_norm_weight);
            if self.fused_qkv {
                ids.push(qkv.expect("fused: qkv_weight must be Some for every layer"));
            } else {
                ids.push(layer.q_weight);
                ids.push(layer.k_weight);
                ids.push(layer.v_weight);
            }
            ids.push(layer.o_weight);
            ids.push(layer.mlp_norm_weight);
            if self.fused_mlp {
                ids.push(gate_up.expect("fused: gate_up_weight must be Some for every layer"));
            } else {
                ids.push(layer.gate_weight);
                ids.push(layer.up_weight);
            }
            ids.push(layer.down_weight);
        }

        // Final norm
        ids.push(weights.final_norm);

        // LM head (if not tied)
        if let Some(lm_head) = weights.lm_head {
            ids.push(lm_head);
        }

        ids
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_micro_ops::MicroOpType;
    use rullur_model_loader::ModelArchitecture;

    #[test]
    fn test_allocate_weights() {
        let metadata = ModelMetadata {
            architecture: ModelArchitecture::Llama,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 4,
            intermediate_size: 128,
            vocab_size: 100,
            max_seq_len: 128,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: None,
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            has_attention_bias: false,
            eos_token_id: None,
        };

        let model = LlamaModel::new(metadata.clone());
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        // Check we have the right number of layers
        assert_eq!(weights.layers.len(), 2);

        // Check we can get all weight IDs
        let weight_ids = model.get_weight_tensor_ids(&weights);
        // token_emb + (9 per layer * 2 layers) + final_norm + lm_head = 1 + 18 + 1 + 1 = 21
        assert_eq!(weight_ids.len(), 21);
    }

    #[test]
    fn test_allocate_weights_tied() {
        let metadata = ModelMetadata {
            architecture: ModelArchitecture::Llama,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 4,
            intermediate_size: 128,
            vocab_size: 100,
            max_seq_len: 128,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: None,
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: true,
            has_attention_bias: false,
            eos_token_id: None,
        };

        let model = LlamaModel::new(metadata.clone());
        let mut builder = GraphBuilder::new();

        let weights = model.allocate_weights(&mut builder);

        // When tied, lm_head should be None
        assert!(weights.lm_head.is_none());

        // token_emb + (9 per layer * 2 layers) + final_norm = 1 + 18 + 1 = 20
        let weight_ids = model.get_weight_tensor_ids(&weights);
        assert_eq!(weight_ids.len(), 20);
    }

    // GQA metadata helper: num_kv_heads < num_heads (LLaMA-style). head_dim
    // = hidden/num_heads = 64/4 = 16; q_dim = 4*16 = 64 == hidden; k_dim = v_dim
    // = 2*16 = 32; fused_dim = 64 + 32 + 32 = 128.
    fn gqa_metadata(tied: bool) -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::Llama,
            hidden_size: 64,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            vocab_size: 100,
            max_seq_len: 128,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: None,
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: tied,
            has_attention_bias: false,
            eos_token_id: None,
        }
    }

    #[test]
    fn test_fused_qkv_weight_layout() {
        // Fused: token_emb + (7 per layer * 2) + final_norm + lm_head
        //      = 1 + 14 + 1 + 1 = 17 (not tied). Unfused would be 1 + 18 + 1 + 1 = 21.
        let model = LlamaModel::with_fused_qkv(gqa_metadata(false), true);
        let mut builder = GraphBuilder::new();
        let weights = model.allocate_weights(&mut builder);

        // Every layer has a fused qkv_weight; q/k/v in the struct are dummies.
        assert_eq!(weights.qkv_weights.len(), 2);
        assert!(weights.qkv_weights.iter().all(|q| q.is_some()));

        let weight_ids = model.get_weight_tensor_ids(&weights);
        assert_eq!(weight_ids.len(), 17, "fused: 1 + 7*2 + 1 + 1 = 17");
        // The default (fused off) gives 21 for the same metadata — i.e. the
        // fused path drops 2 weight slots per layer (3 q/k/v → 1 qkv).
        let model_unfused = LlamaModel::with_fused_qkv(gqa_metadata(false), false);
        let weights_unfused = model_unfused.allocate_weights(&mut GraphBuilder::new());
        assert_eq!(
            model_unfused.get_weight_tensor_ids(&weights_unfused).len(),
            21,
            "unfused: 1 + 9*2 + 1 + 1 = 21 (byte-identical to HEAD)"
        );
    }

    #[test]
    fn test_fused_qkv_graph_has_split_op() {
        let model = LlamaModel::with_fused_qkv(gqa_metadata(false), true);
        let mut builder = GraphBuilder::new();
        let weights = model.allocate_weights(&mut builder);

        let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
        let input_token = builder.alloc_tensor(input_shape.clone());
        let position_ids = builder.alloc_tensor(input_shape);
        let _logits = model
            .decompose_model(&mut builder, input_token, position_ids, &weights, 1, 1)
            .unwrap();
        let graph = builder.build().unwrap();

        // The fused graph must contain a FusedQKVProj op per layer (2 here)
        // and NO separate q_proj Gemm (the fused GEMM uses the qkv_weight).
        let n_fused_split = graph
            .ops
            .iter()
            .filter(|op| matches!(op.op_type, MicroOpType::FusedQKVProj { .. }))
            .count();
        assert_eq!(n_fused_split, 2, "one FusedQKVProj per layer");

        // The unfused graph has zero FusedQKVProj.
        let model_unfused = LlamaModel::with_fused_qkv(gqa_metadata(false), false);
        let mut b2 = GraphBuilder::new();
        let w2 = model_unfused.allocate_weights(&mut b2);
        let it = b2.alloc_tensor(TensorShape::new(vec![1, 1], DataType::U32));
        let pi = b2.alloc_tensor(TensorShape::new(vec![1, 1], DataType::U32));
        let _ = model_unfused
            .decompose_model(&mut b2, it, pi, &w2, 1, 1)
            .unwrap();
        let g2 = b2.build().unwrap();
        let n2 = g2
            .ops
            .iter()
            .filter(|op| matches!(op.op_type, MicroOpType::FusedQKVProj { .. }))
            .count();
        assert_eq!(n2, 0, "unfused path emits no FusedQKVProj");
    }

    /// All four `RULLUR_FUSED_QKV × RULLUR_FUSED_MLP` combinations must produce
    /// a consistent, valid weight-tensor-ID count. Per-layer slot count is
    /// 9 - 2*fused_qkv - 1*fused_mlp, so (off,off)=9, (on,off)=7, (off,on)=8,
    /// (on,on)=6 — and `gate_up_weights`/`qkv_weights` are `Some` iff their
    /// flag is on. Untied GQA fixture: 1 embed + per_layer*L + 1 final_norm +
    /// 1 lm_head. This pins the four-combination matrix end-to-end so a
    /// reorder between `allocate_layer_weights` and `get_weight_tensor_ids`
    /// is caught before a GPU cell.
    #[test]
    fn test_fused_mlp_four_combos() {
        // (fused_qkv, fused_mlp, per_layer)
        for (fqkv, fmlp, per_layer) in [
            (false, false, 9),
            (true, false, 7),
            (false, true, 8),
            (true, true, 6),
        ] {
            let model = LlamaModel::with_fuses(gqa_metadata(false), fqkv, fmlp);
            let mut builder = GraphBuilder::new();
            let weights = model.allocate_weights(&mut builder);

            // The per-fuse Vec is Some-per-layer iff its flag is on.
            assert_eq!(
                weights.qkv_weights.len(),
                2,
                "combo (qkv={}, mlp={}): qkv_weights len",
                fqkv,
                fmlp
            );
            assert_eq!(
                weights.gate_up_weights.len(),
                2,
                "combo (qkv={}, mlp={}): gate_up_weights len",
                fqkv,
                fmlp
            );
            assert!(
                weights.qkv_weights.iter().all(|w| w.is_some() == fqkv),
                "combo (qkv={}, mlp={}): qkv_weights must be Some iff fused_qkv",
                fqkv,
                fmlp
            );
            assert!(
                weights.gate_up_weights.iter().all(|w| w.is_some() == fmlp),
                "combo (qkv={}, mlp={}): gate_up_weights must be Some iff fused_mlp",
                fqkv,
                fmlp
            );

            let weight_ids = model.get_weight_tensor_ids(&weights);
            // 1 embed + per_layer*L + 1 final_norm + 1 lm_head (untied).
            let expected = 1 + per_layer * 2 + 1 + 1;
            assert_eq!(
                weight_ids.len(),
                expected,
                "combo (qkv={}, mlp={}): expected {} weight IDs, got {}",
                fqkv,
                fmlp,
                expected,
                weight_ids.len()
            );
        }
    }

    /// The fused-MLP graph must emit one `FusedGateUpProj` per layer (and no
    /// `FusedGateUpProj` when fused_mlp is off). Also checks the interaction
    /// with fused_qkv (both on → both split ops present).
    #[test]
    fn test_fused_mlp_graph_has_split_op() {
        // fused_mlp on, fused_qkv off: 2 FusedGateUpProj, 0 FusedQKVProj.
        let model = LlamaModel::with_fuses(gqa_metadata(false), false, true);
        let mut builder = GraphBuilder::new();
        let weights = model.allocate_weights(&mut builder);
        let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
        let input_token = builder.alloc_tensor(input_shape.clone());
        let position_ids = builder.alloc_tensor(input_shape);
        let _ = model
            .decompose_model(&mut builder, input_token, position_ids, &weights, 1, 1)
            .unwrap();
        let graph = builder.build().unwrap();
        let n_gate_up = graph
            .ops
            .iter()
            .filter(|op| matches!(op.op_type, MicroOpType::FusedGateUpProj { .. }))
            .count();
        assert_eq!(n_gate_up, 2, "fused_mlp on: one FusedGateUpProj per layer");
        let n_qkv = graph
            .ops
            .iter()
            .filter(|op| matches!(op.op_type, MicroOpType::FusedQKVProj { .. }))
            .count();
        assert_eq!(n_qkv, 0, "fused_qkv off: no FusedQKVProj");

        // Both fuses on: 2 FusedGateUpProj AND 2 FusedQKVProj.
        let model_both = LlamaModel::with_fuses(gqa_metadata(false), true, true);
        let mut b2 = GraphBuilder::new();
        let w2 = model_both.allocate_weights(&mut b2);
        let it = b2.alloc_tensor(TensorShape::new(vec![1, 1], DataType::U32));
        let pi = b2.alloc_tensor(TensorShape::new(vec![1, 1], DataType::U32));
        let _ = model_both
            .decompose_model(&mut b2, it, pi, &w2, 1, 1)
            .unwrap();
        let g2 = b2.build().unwrap();
        let n_gu2 = g2
            .ops
            .iter()
            .filter(|op| matches!(op.op_type, MicroOpType::FusedGateUpProj { .. }))
            .count();
        let n_qkv2 = g2
            .ops
            .iter()
            .filter(|op| matches!(op.op_type, MicroOpType::FusedQKVProj { .. }))
            .count();
        assert_eq!(n_gu2, 2, "both on: one FusedGateUpProj per layer");
        assert_eq!(n_qkv2, 2, "both on: one FusedQKVProj per layer");

        // Default (both off): zero of either split op — byte-identical to HEAD.
        let model_off = LlamaModel::with_fuses(gqa_metadata(false), false, false);
        let mut b3 = GraphBuilder::new();
        let w3 = model_off.allocate_weights(&mut b3);
        let it3 = b3.alloc_tensor(TensorShape::new(vec![1, 1], DataType::U32));
        let pi3 = b3.alloc_tensor(TensorShape::new(vec![1, 1], DataType::U32));
        let _ = model_off
            .decompose_model(&mut b3, it3, pi3, &w3, 1, 1)
            .unwrap();
        let g3 = b3.build().unwrap();
        let n_gu3 = g3
            .ops
            .iter()
            .filter(|op| matches!(op.op_type, MicroOpType::FusedGateUpProj { .. }))
            .count();
        let n_qkv3 = g3
            .ops
            .iter()
            .filter(|op| matches!(op.op_type, MicroOpType::FusedQKVProj { .. }))
            .count();
        assert_eq!(
            n_gu3, 0,
            "both off: no FusedGateUpProj (byte-identical to HEAD)"
        );
        assert_eq!(n_qkv3, 0, "both off: no FusedQKVProj");
    }

    /// Default path (`paged_kv=false`) must emit `FlashAttention` per layer and
    /// NO `PagedAttentionV2` — byte-identical to HEAD. This pins the env-gate:
    /// the default-OFF path is unchanged.
    #[test]
    fn test_default_path_emits_flashattention() {
        let model = LlamaModel::with_paged_kv(gqa_metadata(false), false);
        let mut builder = GraphBuilder::new();
        let weights = model.allocate_weights(&mut builder);
        let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
        let input_token = builder.alloc_tensor(input_shape.clone());
        let position_ids = builder.alloc_tensor(input_shape);
        let _ = model
            .decompose_model(&mut builder, input_token, position_ids, &weights, 1, 1)
            .unwrap();
        let graph = builder.build().unwrap();

        let n_flash = graph
            .ops
            .iter()
            .filter(|op| matches!(op.op_type, MicroOpType::FlashAttention { .. }))
            .count();
        assert_eq!(n_flash, 2, "default path: one FlashAttention per layer");

        let n_paged = graph
            .ops
            .iter()
            .filter(|op| matches!(op.op_type, MicroOpType::PagedAttentionV2 { .. }))
            .count();
        assert_eq!(n_paged, 0, "default path: no PagedAttentionV2");

        // No paged state tensors allocated when paged is off.
        assert!(weights.paged_state.is_none());
        assert!(model.paged_state_inputs(&weights).is_empty());
    }

    /// Paged path (`paged_kv=true`) must emit one `PagedAttentionV2` per layer
    /// with the correct shape/config fields, allocate exactly 4 paged-state
    /// graph tensors with the right shapes/dtypes, and expose them via
    /// `paged_state_inputs` in `[block_tables, seq_lens, k_cache_4d,
    /// v_cache_4d]` order (the `set_input` index order consumed by `forward`).
    /// Fixture: GQA hidden=64, num_layers=2, num_heads=4, num_kv_heads=2,
    /// max_seq_len=128 → head_dim=16, kv_hidden=32, num_blocks=8, 4D cache
    /// `[2, 8, 16, 32]`.
    #[test]
    fn test_paged_path_emits_pagedattentionv2() {
        let metadata = gqa_metadata(false);
        let model = LlamaModel::with_paged_kv(metadata.clone(), true);
        let mut builder = GraphBuilder::new();
        let weights = model.allocate_weights(&mut builder);
        assert!(model.paged_kv(), "with_paged_kv(true) sets the flag");

        let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
        let input_token = builder.alloc_tensor(input_shape.clone());
        let position_ids = builder.alloc_tensor(input_shape);
        let seq_len = 1usize;
        let _ = model
            .decompose_model(
                &mut builder,
                input_token,
                position_ids,
                &weights,
                1,
                seq_len,
            )
            .unwrap();
        let graph = builder.build().unwrap();

        // No FlashAttention on the paged path; exactly 2 PagedAttentionV2.
        let n_flash = graph
            .ops
            .iter()
            .filter(|op| matches!(op.op_type, MicroOpType::FlashAttention { .. }))
            .count();
        assert_eq!(n_flash, 0, "paged path: no FlashAttention");
        let paged_ops: Vec<&MicroOpType> = graph
            .ops
            .iter()
            .map(|op| &op.op_type)
            .filter(|op| matches!(op, MicroOpType::PagedAttentionV2 { .. }))
            .collect();
        assert_eq!(paged_ops.len(), 2, "one PagedAttentionV2 per layer");

        // Field-by-field on the first paged op.
        match paged_ops[0] {
            MicroOpType::PagedAttentionV2 {
                num_heads,
                num_kv_heads,
                head_dim,
                block_size,
                num_blocks,
                max_num_blocks_per_seq,
                causal,
                use_split_kv,
                num_splits,
                layer_idx: _,
                seq_len: op_seq_len,
            } => {
                assert_eq!(*num_heads, 4);
                assert_eq!(*num_kv_heads, 2);
                assert_eq!(*head_dim, 16);
                assert_eq!(*block_size, 16, "system default block_size");
                assert_eq!(*num_blocks, 8, "ceil(128/16)=8");
                assert_eq!(*max_num_blocks_per_seq, 8);
                assert!(*causal, "prefill/decode both causal");
                assert!(!*use_split_kv, "first slice: no split-kv");
                assert_eq!(*num_splits, None);
                assert_eq!(*op_seq_len, seq_len, "op carries the decompose seq_len");
            }
            _ => panic!("expected PagedAttentionV2"),
        }

        // Exactly 4 paged-state tensors with correct shapes/dtypes.
        let ps = weights.paged_state.as_ref().expect("paged_state allocated");
        let head_dim = metadata.hidden_size / metadata.num_heads;
        let kv_hidden = metadata.num_kv_heads * head_dim;
        let num_blocks = (metadata.max_seq_len + 16 - 1) / 16;

        let k_shape = graph.tensor_shapes.get(&ps.k_cache_4d).unwrap();
        assert_eq!(
            k_shape.dims,
            vec![metadata.num_layers, num_blocks, 16, kv_hidden]
        );
        assert_eq!(k_shape.dtype, DataType::F32, "4D K cache is F32");
        let v_shape = graph.tensor_shapes.get(&ps.v_cache_4d).unwrap();
        assert_eq!(v_shape.dims, k_shape.dims, "V cache shape == K cache shape");
        assert_eq!(v_shape.dtype, DataType::F32);

        let bt_shape = graph.tensor_shapes.get(&ps.block_tables).unwrap();
        assert_eq!(
            bt_shape.dims,
            vec![1, num_blocks],
            "block_tables [batch, max_blocks]"
        );
        assert_eq!(bt_shape.dtype, DataType::U32, "block_tables is U32");

        let sl_shape = graph.tensor_shapes.get(&ps.seq_lens).unwrap();
        assert_eq!(sl_shape.dims, vec![1], "seq_lens [batch]");
        assert_eq!(sl_shape.dtype, DataType::U32, "seq_lens is U32");

        // paged_state_inputs order = [block_tables, seq_lens, k_cache_4d,
        // v_cache_4d] (the set_input index order consumed by forward).
        let inputs = model.paged_state_inputs(&weights);
        assert_eq!(
            inputs,
            vec![ps.block_tables, ps.seq_lens, ps.k_cache_4d, ps.v_cache_4d],
            "paged_state_inputs order must match forward's set_input indices"
        );
    }

    /// `layer_idx` must increment 0..num_layers across the per-layer
    // `PagedAttentionV2` ops (the prior dispatch hardcoded 0 → multi-layer
    // models read only layer 0 of the 4D cache).
    #[test]
    fn test_paged_op_has_layer_idx_per_layer() {
        let metadata = gqa_metadata(false);
        let model = LlamaModel::with_paged_kv(metadata.clone(), true);
        let mut builder = GraphBuilder::new();
        let weights = model.allocate_weights(&mut builder);
        let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
        let input_token = builder.alloc_tensor(input_shape.clone());
        let position_ids = builder.alloc_tensor(input_shape);
        let _ = model
            .decompose_model(&mut builder, input_token, position_ids, &weights, 1, 1)
            .unwrap();
        let graph = builder.build().unwrap();

        let layer_idxs: Vec<usize> = graph
            .ops
            .iter()
            .filter_map(|op| match op.op_type {
                MicroOpType::PagedAttentionV2 { layer_idx, .. } => Some(layer_idx),
                _ => None,
            })
            .collect();
        assert_eq!(layer_idxs, vec![0, 1], "layer_idx increments per layer");
    }

    /// `max_batch > 1` must size the 4D paged pool + the `block_tables`/
    /// `seq_lens` leading dim for `max_batch` concurrent decode requests,
    /// while `max_num_blocks_per_seq` (the per-seq cap) stays
    /// batch-independent. Fixture: GQA hidden=64, num_layers=2, num_heads=4,
    /// num_kv_heads=2, max_seq_len=128 → head_dim=16, kv_hidden=32,
    /// max_num_blocks_per_seq=8; with `max_batch=4` the pool `num_blocks=32`,
    /// 4D cache `[2, 32, 16, 32]`, `block_tables=[4, 8]`, `seq_lens=[4]`.
    /// This is the decomposer half of paged batch>1 decode (the kernel +
    /// `forward()` halves are GPU-verified).
    #[test]
    fn test_paged_max_batch_sizes_pool() {
        let metadata = gqa_metadata(false);
        let max_batch = 4usize;
        let model = LlamaModel::with_paged_kv_and_max_batch(metadata.clone(), true, max_batch);
        let mut builder = GraphBuilder::new();
        let weights = model.allocate_weights(&mut builder);
        assert!(model.paged_kv());

        let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
        let input_token = builder.alloc_tensor(input_shape.clone());
        let position_ids = builder.alloc_tensor(input_shape);
        let _ = model
            .decompose_model(&mut builder, input_token, position_ids, &weights, 1, 1)
            .unwrap();
        let graph = builder.build().unwrap();

        let head_dim = metadata.hidden_size / metadata.num_heads;
        let kv_hidden = metadata.num_kv_heads * head_dim;
        let max_num_blocks_per_seq = (metadata.max_seq_len + 16 - 1) / 16; // 8
        let num_blocks = max_batch * max_num_blocks_per_seq; // 32

        // Pool sized for max_batch concurrent requests; per-seq cap unchanged.
        let ps = weights.paged_state.as_ref().expect("paged_state allocated");
        assert_eq!(ps.max_batch, max_batch);
        assert_eq!(ps.max_num_blocks_per_seq, max_num_blocks_per_seq);
        assert_eq!(ps.num_blocks, num_blocks);

        let k_shape = graph.tensor_shapes.get(&ps.k_cache_4d).unwrap();
        assert_eq!(
            k_shape.dims,
            vec![metadata.num_layers, num_blocks, 16, kv_hidden],
            "4D pool grows with max_batch"
        );
        let bt_shape = graph.tensor_shapes.get(&ps.block_tables).unwrap();
        assert_eq!(
            bt_shape.dims,
            vec![max_batch, max_num_blocks_per_seq],
            "block_tables leading dim = max_batch"
        );
        let sl_shape = graph.tensor_shapes.get(&ps.seq_lens).unwrap();
        assert_eq!(
            sl_shape.dims,
            vec![max_batch],
            "seq_lens leading dim = max_batch"
        );

        // The op carries the pool `num_blocks` (for layer_offset) + the
        // per-seq `max_num_blocks_per_seq` (for block_tables stride).
        let paged_op = graph
            .ops
            .iter()
            .map(|op| &op.op_type)
            .find(|op| matches!(op, MicroOpType::PagedAttentionV2 { .. }))
            .expect("a PagedAttentionV2 op");
        match paged_op {
            MicroOpType::PagedAttentionV2 {
                num_blocks: nb,
                max_num_blocks_per_seq: mnbps,
                ..
            } => {
                assert_eq!(*nb, num_blocks, "op num_blocks = pool");
                assert_eq!(
                    *mnbps, max_num_blocks_per_seq,
                    "op max_num_blocks_per_seq = per-seq cap"
                );
            }
            _ => unreachable!(),
        }
    }
}
