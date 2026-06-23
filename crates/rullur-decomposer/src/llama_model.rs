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

/// Full Llama model decomposer
pub struct LlamaModel {
    metadata: ModelMetadata,
    decomposer: LlamaDecomposer,
    tied_weights: bool,
    fused_qkv: bool,
    fused_mlp: bool,
}

impl LlamaModel {
    /// Create a new Llama model decomposer.
    ///
    /// `fused_qkv` follows the `RULLUR_FUSED_QKV` env gate (see
    /// [`fused_qkv_enabled`]); `fused_mlp` follows the `RULLUR_FUSED_MLP` env
    /// gate (see [`fused_mlp_enabled`]); `tied_weights` follows `metadata`.
    pub fn new(metadata: ModelMetadata) -> Self {
        let tied = metadata.tie_word_embeddings;
        Self::construct(metadata, tied, fused_qkv_enabled(), fused_mlp_enabled())
    }

    /// Create with explicit tie_word_embeddings override.
    pub fn with_tied_weights(metadata: ModelMetadata, tied_weights: bool) -> Self {
        Self::construct(metadata, tied_weights, fused_qkv_enabled(), fused_mlp_enabled())
    }

    /// Create with an explicit `fused_qkv` override (test-friendly — avoids
    /// mutating the process-global `RULLUR_FUSED_QKV` env var from tests).
    pub fn with_fused_qkv(metadata: ModelMetadata, fused_qkv: bool) -> Self {
        let tied = metadata.tie_word_embeddings;
        Self::construct(metadata, tied, fused_qkv, fused_mlp_enabled())
    }

    /// Create with an explicit `fused_mlp` override (test-friendly — avoids
    /// mutating the process-global `RULLUR_FUSED_MLP` env var from tests).
    /// `fused_qkv` follows the `RULLUR_FUSED_QKV` env gate.
    pub fn with_fused_mlp(metadata: ModelMetadata, fused_mlp: bool) -> Self {
        let tied = metadata.tie_word_embeddings;
        Self::construct(metadata, tied, fused_qkv_enabled(), fused_mlp)
    }

    /// Create with explicit `fused_qkv` AND `fused_mlp` overrides (test-friendly
    /// — drives all four flag combinations without touching process env).
    pub fn with_fuses(metadata: ModelMetadata, fused_qkv: bool, fused_mlp: bool) -> Self {
        let tied = metadata.tie_word_embeddings;
        Self::construct(metadata, tied, fused_qkv, fused_mlp)
    }

    fn construct(
        metadata: ModelMetadata,
        tied_weights: bool,
        fused_qkv: bool,
        fused_mlp: bool,
    ) -> Self {
        let decomposer = LlamaDecomposer::new(metadata.clone());
        Self {
            metadata,
            decomposer,
            tied_weights,
            fused_qkv,
            fused_mlp,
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
        for ((layer_weights, qkv_weight), gate_up_weight) in weights
            .layers
            .iter()
            .zip(weights.qkv_weights.iter())
            .zip(weights.gate_up_weights.iter())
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

        LlamaModelWeights {
            token_embeddings,
            layers,
            qkv_weights,
            gate_up_weights,
            final_norm,
            lm_head,
            tied_weights: self.tied_weights,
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
            Some(builder.alloc_tensor(TensorShape::new(
                vec![gate_up_rows, hidden],
                DataType::F32,
            )))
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
        for (fqkv, fmlp, per_layer) in
            [(false, false, 9), (true, false, 7), (false, true, 8), (true, true, 6)]
        {
            let model = LlamaModel::with_fuses(gqa_metadata(false), fqkv, fmlp);
            let mut builder = GraphBuilder::new();
            let weights = model.allocate_weights(&mut builder);

            // The per-fuse Vec is Some-per-layer iff its flag is on.
            assert_eq!(
                weights.qkv_weights.len(),
                2,
                "combo (qkv={}, mlp={}): qkv_weights len",
                fqkv, fmlp
            );
            assert_eq!(
                weights.gate_up_weights.len(),
                2,
                "combo (qkv={}, mlp={}): gate_up_weights len",
                fqkv, fmlp
            );
            assert!(
                weights.qkv_weights.iter().all(|w| w.is_some() == fqkv),
                "combo (qkv={}, mlp={}): qkv_weights must be Some iff fused_qkv",
                fqkv, fmlp
            );
            assert!(
                weights.gate_up_weights.iter().all(|w| w.is_some() == fmlp),
                "combo (qkv={}, mlp={}): gate_up_weights must be Some iff fused_mlp",
                fqkv, fmlp
            );

            let weight_ids = model.get_weight_tensor_ids(&weights);
            // 1 embed + per_layer*L + 1 final_norm + 1 lm_head (untied).
            let expected = 1 + per_layer * 2 + 1 + 1;
            assert_eq!(
                weight_ids.len(),
                expected,
                "combo (qkv={}, mlp={}): expected {} weight IDs, got {}",
                fqkv, fmlp, expected, weight_ids.len()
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
        assert_eq!(n_gu3, 0, "both off: no FusedGateUpProj (byte-identical to HEAD)");
        assert_eq!(n_qkv3, 0, "both off: no FusedQKVProj");
    }
}
