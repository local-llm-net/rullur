//! Llama model decomposer

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::MicroOpType;
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;
use crate::llama_model::PagedState;

/// Llama decomposer
pub struct LlamaDecomposer {
    metadata: ModelMetadata,
}

impl LlamaDecomposer {
    /// Create a new Llama decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Decompose a single attention layer
    pub fn decompose_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        q_weight: TensorId,
        k_weight: TensorId,
        v_weight: TensorId,
        o_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let num_heads = self.metadata.num_heads;
        let num_kv_heads = self.metadata.num_kv_heads;
        let head_dim = hidden / num_heads;

        // Q projection: [batch*seq, hidden] @ [hidden, hidden]^T = [batch*seq, hidden]
        // Weight is in [hidden, hidden] (out, in) convention from safetensors
        let q_proj_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let q_proj = builder.alloc_tensor(q_proj_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, q_weight],
            vec![q_proj],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        // K projection: [batch*seq, hidden] @ [kv_hidden, hidden]^T = [batch*seq, kv_hidden]
        // Weight is in [kv_hidden, hidden] (out, in) convention from safetensors
        let kv_hidden = num_kv_heads * head_dim;
        let k_proj_shape = TensorShape::new(vec![batch_size, seq_len, kv_hidden], DataType::F32);
        let k_proj = builder.alloc_tensor(k_proj_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: kv_hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, k_weight],
            vec![k_proj],
            (2 * (batch_size * seq_len * hidden * kv_hidden)) as u64,
        )?;

        // V projection: [batch*seq, hidden] @ [kv_hidden, hidden]^T = [batch*seq, kv_hidden]
        // Weight is in [kv_hidden, hidden] (out, in) convention from safetensors
        let v_proj = builder.alloc_tensor(k_proj_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: kv_hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, v_weight],
            vec![v_proj],
            (2 * (batch_size * seq_len * hidden * kv_hidden)) as u64,
        )?;

        // RoPE + Flash Attention, or fused RoPE+FlashAttention (D041).
        let fused_attn = std::env::var("RULLUR_FUSED_ATTN").is_ok();

        if fused_attn {
            let attn_output_shape =
                TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
            let attn_output = builder.alloc_tensor(attn_output_shape);

            builder.add_op(
                MicroOpType::FusedRopeFlashAttention {
                    theta: self.metadata.rope_theta,
                    max_seq_len: self.metadata.max_seq_len,
                    num_q_heads: num_heads,
                    num_kv_heads,
                    head_dim,
                    seq_len,
                    causal: true,
                    start_pos: 0,
                },
                vec![q_proj, k_proj, v_proj],
                vec![attn_output],
                (4 * batch_size * num_heads * seq_len * seq_len * head_dim) as u64,
            )?;

            let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
            let output = builder.alloc_tensor(output_shape);

            builder.add_op(
                MicroOpType::Gemm {
                    trans_a: false,
                    trans_b: true,
                    m: batch_size * seq_len,
                    n: hidden,
                    k: hidden,
                    alpha: 1.0,
                    beta: 0.0,
                },
                vec![attn_output, o_weight],
                vec![output],
                (2 * (batch_size * seq_len * hidden * hidden)) as u64,
            )?;

            return Ok(output);
        }

        // RoPE: Apply rotary position embeddings to Q and K
        let q_rope = builder.alloc_tensor(q_proj_shape.clone());
        let k_rope = builder.alloc_tensor(k_proj_shape.clone());

        builder.add_op(
            MicroOpType::RoPE {
                theta: self.metadata.rope_theta,
                max_seq_len: self.metadata.max_seq_len,
                rotary_dim: head_dim,
                num_q_heads: num_heads,
                num_kv_heads,
                head_dim,
                start_pos: 0,
            },
            vec![q_proj, k_proj],
            vec![q_rope, k_rope],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Attention with GQA support
        // Q: [batch*seq, num_heads * head_dim], K/V: [batch*seq, num_kv_heads * head_dim]
        let attn_output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_output = builder.alloc_tensor(attn_output_shape);

        builder.add_op(
            MicroOpType::FlashAttention {
                num_heads,
                head_dim,
                seq_len,
                causal: true,
                num_kv_heads: Some(num_kv_heads),
            },
            vec![q_rope, k_rope, v_proj],
            vec![attn_output],
            (4 * batch_size * num_heads * seq_len * seq_len * head_dim) as u64,
        )?;

        // Output projection: [batch*seq, hidden] @ [hidden, hidden]^T = [batch*seq, hidden]
        // Weight is in [hidden, hidden] (out, in) convention from safetensors
        // o_proj: [hidden, num_heads * head_dim] where input is num_heads * head_dim = hidden
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![attn_output, o_weight],
            vec![output],
            (2 * (batch_size * seq_len * hidden * hidden)) as u64,
        )?;

        Ok(output)
    }

    /// Decompose a single attention layer on the **paged-KV path** (unfused QKV).
    ///
    /// Identical to [`decompose_attention`] through RoPE (Q/K/V GEMMs + RoPE
    /// produce `q_rope`, `k_rope`, `v_proj`), then emits `PagedAttentionV2`
    /// instead of `FlashAttention`. The op takes 7 inputs —
    /// `[q_rope, k_cache_4d, v_cache_4d, block_tables, seq_lens, k_rope, v_proj]`
    /// — where `k_rope`/`v_proj` are the transient K/V this step (scattered
    /// into the 4D cache by the dispatch), and `k_cache_4d`/`v_cache_4d`/
    /// `block_tables`/`seq_lens` are the persistent paged state. The o_proj is
    /// identical. `layer_idx` selects this layer's slice of the 4D cache.
    pub fn decompose_attention_paged(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        q_weight: TensorId,
        k_weight: TensorId,
        v_weight: TensorId,
        o_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
        layer_idx: usize,
        paged: &PagedState,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let num_heads = self.metadata.num_heads;
        let num_kv_heads = self.metadata.num_kv_heads;
        let head_dim = hidden / num_heads;

        // Q projection (identical to the unfused path).
        let q_proj_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let q_proj = builder.alloc_tensor(q_proj_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, q_weight],
            vec![q_proj],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        // K/V projections (identical to the unfused path).
        let kv_hidden = num_kv_heads * head_dim;
        let k_proj_shape = TensorShape::new(vec![batch_size, seq_len, kv_hidden], DataType::F32);
        let k_proj = builder.alloc_tensor(k_proj_shape.clone());
        let v_proj = builder.alloc_tensor(k_proj_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: kv_hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, k_weight],
            vec![k_proj],
            (2 * (batch_size * seq_len * hidden * kv_hidden)) as u64,
        )?;
        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: kv_hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, v_weight],
            vec![v_proj],
            (2 * (batch_size * seq_len * hidden * kv_hidden)) as u64,
        )?;

        // RoPE on Q and K (identical to the unfused path).
        let q_rope = builder.alloc_tensor(q_proj_shape.clone());
        let k_rope = builder.alloc_tensor(k_proj_shape.clone());

        builder.add_op(
            MicroOpType::RoPE {
                theta: self.metadata.rope_theta,
                max_seq_len: self.metadata.max_seq_len,
                rotary_dim: head_dim,
                num_q_heads: num_heads,
                num_kv_heads,
                head_dim,
                start_pos: 0,
            },
            vec![q_proj, k_proj],
            vec![q_rope, k_rope],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // PagedAttentionV2: scatter k_rope/v_proj into the 4D cache, then
        //   prefill (seq_len>1): causal flash attention over the transient K/V
        //   decode  (seq_len==1): paged attention over the full 4D cache.
        // The internal branch is in `execute_paged_attention_v2_native`.
        let attn_output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_output = builder.alloc_tensor(attn_output_shape);

        builder.add_op(
            MicroOpType::PagedAttentionV2 {
                num_heads,
                num_kv_heads,
                head_dim,
                block_size: paged.block_size,
                num_blocks: paged.num_blocks,
                max_num_blocks_per_seq: paged.max_num_blocks_per_seq,
                causal: true,
                use_split_kv: false,
                num_splits: None,
                layer_idx,
                seq_len,
            },
            vec![
                q_rope,
                paged.k_cache_4d,
                paged.v_cache_4d,
                paged.block_tables,
                paged.seq_lens,
                k_rope,
                v_proj,
            ],
            vec![attn_output],
            (4 * batch_size * num_heads * seq_len * seq_len * head_dim) as u64,
        )?;

        // Output projection (identical to the unfused path).
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![attn_output, o_weight],
            vec![output],
            (2 * (batch_size * seq_len * hidden * hidden)) as u64,
        )?;

        Ok(output)
    }
    /// ONE GEMM into a fused `qkv_weight` `[q_dim+k_dim+v_dim, hidden]` (a
    /// row-stack of the q/k/v weights, `[out, in]` convention) producing
    /// `fused_qkv [batch, seq, q_dim+k_dim+v_dim]`, then a `FusedQKVProj` op
    /// that splits it column-wise into Q/K/V. RoPE + FlashAttention + o_proj
    /// are identical to the unfused path — Q/K/V tensors feeding them have the
    /// same shapes and content. The win is 3 GEMM launches → 1 GEMM + 1 cheap
    /// split kernel per layer.
    ///
    /// `qkv_weight` is the fused weight tensor (allocated by the loader as a
    /// row-stack of q_proj/k_proj/v_proj). GQA is honored: Q = num_heads*head_dim,
    /// K = V = num_kv_heads*head_dim.
    pub fn decompose_attention_fused(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        qkv_weight: TensorId,
        o_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let num_heads = self.metadata.num_heads;
        let num_kv_heads = self.metadata.num_kv_heads;
        let head_dim = hidden / num_heads;
        let q_dim = num_heads * head_dim; // == hidden
        let k_dim = num_kv_heads * head_dim; // == kv_hidden
        let v_dim = k_dim;
        let fused_dim = q_dim + k_dim + v_dim;

        // Fused QKV projection: [batch*seq, hidden] @ [fused_dim, hidden]^T
        //   = [batch*seq, fused_dim] -> reshaped [batch, seq, fused_dim].
        let fused_qkv_shape =
            TensorShape::new(vec![batch_size, seq_len, fused_dim], DataType::F32);
        let fused_qkv = builder.alloc_tensor(fused_qkv_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: fused_dim,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, qkv_weight],
            vec![fused_qkv],
            (2 * (batch_size * seq_len * hidden * fused_dim)) as u64,
        )?;

        // Split fused_qkv -> Q [batch, seq, q_dim], K/V [batch, seq, k_dim].
        // The split kernel is flat-indexed (m = batch*seq rows, fused_dim
        // cols), so the 3D tensor is consumed as 2D row-major — no reshape.
        let q_proj_shape = TensorShape::new(vec![batch_size, seq_len, q_dim], DataType::F32);
        let k_proj_shape = TensorShape::new(vec![batch_size, seq_len, k_dim], DataType::F32);
        let v_proj_shape = TensorShape::new(vec![batch_size, seq_len, v_dim], DataType::F32);
        let q_proj = builder.alloc_tensor(q_proj_shape.clone());
        let k_proj = builder.alloc_tensor(k_proj_shape.clone());
        let v_proj = builder.alloc_tensor(v_proj_shape);

        builder.add_op(
            MicroOpType::FusedQKVProj {
                hidden_size: hidden,
                num_heads,
                num_kv_heads,
                head_dim,
            },
            vec![fused_qkv],
            vec![q_proj, k_proj, v_proj],
            (batch_size * seq_len * fused_dim) as u64,
        )?;

        // RoPE on Q and K (identical to the unfused path).
        let q_rope = builder.alloc_tensor(q_proj_shape.clone());
        let k_rope = builder.alloc_tensor(k_proj_shape.clone());

        builder.add_op(
            MicroOpType::RoPE {
                theta: self.metadata.rope_theta,
                max_seq_len: self.metadata.max_seq_len,
                rotary_dim: head_dim,
                num_q_heads: num_heads,
                num_kv_heads,
                head_dim,
                start_pos: 0,
            },
            vec![q_proj, k_proj],
            vec![q_rope, k_rope],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Attention with GQA (identical to the unfused path).
        let attn_output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_output = builder.alloc_tensor(attn_output_shape);

        builder.add_op(
            MicroOpType::FlashAttention {
                num_heads,
                head_dim,
                seq_len,
                causal: true,
                num_kv_heads: Some(num_kv_heads),
            },
            vec![q_rope, k_rope, v_proj],
            vec![attn_output],
            (4 * batch_size * num_heads * seq_len * seq_len * head_dim) as u64,
        )?;

        // Output projection (identical to the unfused path).
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![attn_output, o_weight],
            vec![output],
            (2 * (batch_size * seq_len * hidden * hidden)) as u64,
        )?;

        Ok(output)
    }

    /// Decompose a single attention layer on the **paged-KV path** (fused QKV).
    ///
    /// Identical to [`decompose_attention_fused`] through RoPE (the fused QKV
    /// GEMM, `FusedQKVProj` split, and RoPE produce `q_rope`, `k_rope`,
    /// `v_proj`), then emits `PagedAttentionV2` instead of `FlashAttention`
    /// (see [`decompose_attention_paged`] for the op contract). `layer_idx`
    /// selects this layer's slice of the 4D cache.
    pub fn decompose_attention_fused_paged(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        qkv_weight: TensorId,
        o_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
        layer_idx: usize,
        paged: &PagedState,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let num_heads = self.metadata.num_heads;
        let num_kv_heads = self.metadata.num_kv_heads;
        let head_dim = hidden / num_heads;
        let q_dim = num_heads * head_dim;
        let k_dim = num_kv_heads * head_dim;
        let v_dim = k_dim;
        let fused_dim = q_dim + k_dim + v_dim;

        // Fused QKV projection + split (identical to the fused path).
        let fused_qkv_shape =
            TensorShape::new(vec![batch_size, seq_len, fused_dim], DataType::F32);
        let fused_qkv = builder.alloc_tensor(fused_qkv_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: fused_dim,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, qkv_weight],
            vec![fused_qkv],
            (2 * (batch_size * seq_len * hidden * fused_dim)) as u64,
        )?;

        let q_proj_shape = TensorShape::new(vec![batch_size, seq_len, q_dim], DataType::F32);
        let k_proj_shape = TensorShape::new(vec![batch_size, seq_len, k_dim], DataType::F32);
        let v_proj_shape = TensorShape::new(vec![batch_size, seq_len, v_dim], DataType::F32);
        let q_proj = builder.alloc_tensor(q_proj_shape.clone());
        let k_proj = builder.alloc_tensor(k_proj_shape.clone());
        let v_proj = builder.alloc_tensor(v_proj_shape);

        builder.add_op(
            MicroOpType::FusedQKVProj {
                hidden_size: hidden,
                num_heads,
                num_kv_heads,
                head_dim,
            },
            vec![fused_qkv],
            vec![q_proj, k_proj, v_proj],
            (batch_size * seq_len * fused_dim) as u64,
        )?;

        // RoPE on Q and K (identical to the fused path).
        let q_rope = builder.alloc_tensor(q_proj_shape.clone());
        let k_rope = builder.alloc_tensor(k_proj_shape.clone());

        builder.add_op(
            MicroOpType::RoPE {
                theta: self.metadata.rope_theta,
                max_seq_len: self.metadata.max_seq_len,
                rotary_dim: head_dim,
                num_q_heads: num_heads,
                num_kv_heads,
                head_dim,
                start_pos: 0,
            },
            vec![q_proj, k_proj],
            vec![q_rope, k_rope],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // PagedAttentionV2 (see `decompose_attention_paged`).
        let attn_output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let attn_output = builder.alloc_tensor(attn_output_shape);

        builder.add_op(
            MicroOpType::PagedAttentionV2 {
                num_heads,
                num_kv_heads,
                head_dim,
                block_size: paged.block_size,
                num_blocks: paged.num_blocks,
                max_num_blocks_per_seq: paged.max_num_blocks_per_seq,
                causal: true,
                use_split_kv: false,
                num_splits: None,
                layer_idx,
                seq_len,
            },
            vec![
                q_rope,
                paged.k_cache_4d,
                paged.v_cache_4d,
                paged.block_tables,
                paged.seq_lens,
                k_rope,
                v_proj,
            ],
            vec![attn_output],
            (4 * batch_size * num_heads * seq_len * seq_len * head_dim) as u64,
        )?;

        // Output projection (identical to the fused path).
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: hidden,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![attn_output, o_weight],
            vec![output],
            (2 * (batch_size * seq_len * hidden * hidden)) as u64,
        )?;

        Ok(output)
    }
    pub fn decompose_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        gate_weight: TensorId,
        up_weight: TensorId,
        down_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        // Gate projection: [batch*seq, hidden] @ [intermediate, hidden]^T = [batch*seq, intermediate]
        // Weight is in [intermediate_size, hidden_size] (out, in) convention from safetensors
        let gate_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let gate = builder.alloc_tensor(gate_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: intermediate,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, gate_weight],
            vec![gate],
            (2 * (batch_size * seq_len * hidden * intermediate)) as u64,
        )?;

        // Up projection: [batch*seq, hidden] @ [intermediate, hidden]^T = [batch*seq, intermediate]
        // Weight is in [intermediate_size, hidden_size] (out, in) convention from safetensors
        let up = builder.alloc_tensor(gate_shape.clone());

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: intermediate,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, up_weight],
            vec![up],
            (2 * (batch_size * seq_len * hidden * intermediate)) as u64,
        )?;

        // SwiGLU: element-wise activation
        let swiglu_output = builder.alloc_tensor(gate_shape);

        builder.add_op(
            MicroOpType::Swiglu,
            vec![gate, up],
            vec![swiglu_output],
            (batch_size * seq_len * intermediate * 10) as u64, // Approximate FLOPs for swish
        )?;

        // Down projection: [batch*seq, intermediate] @ [hidden, intermediate]^T = [batch*seq, hidden]
        // Weight is in [hidden_size, intermediate_size] (out, in) convention from safetensors
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: hidden,
                k: intermediate,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![swiglu_output, down_weight],
            vec![output],
            (2 * (batch_size * seq_len * intermediate * hidden)) as u64,
        )?;

        Ok(output)
    }

    /// Decompose a single MLP layer with a **fused gate+up projection**.
    ///
    /// Instead of 2 separate gate/up GEMMs (`decompose_mlp`), this emits ONE GEMM
    /// into a fused `gate_up_weight` `[2*intermediate, hidden]` (a row-stack of
    /// the gate/up weights, `[out, in]` convention — gate rows then up rows,
    /// pure byte concatenation at load time) producing `gate_up
    /// [batch, seq, 2*intermediate]`, then a `FusedGateUpProj` op that splits it
    /// column-wise into gate/up (the two equal-sized halves). `Swiglu` + the
    /// down projection are identical to the unfused path — the gate/up tensors
    /// feeding them have the same shapes and content. The win is 2 GEMM launches
    /// → 1 GEMM + 1 cheap split kernel per layer (~22 fewer launches/step on
    /// TinyLlama's 22 layers, on top of the QKV fuse).
    pub fn decompose_mlp_fused(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        gate_up_weight: TensorId,
        down_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;
        let fused_intermediate = 2 * intermediate;

        // Fused gate+up projection: [batch*seq, hidden] @ [2*intermediate, hidden]^T
        //   = [batch*seq, 2*intermediate] -> reshaped [batch, seq, 2*intermediate].
        let gate_up_shape =
            TensorShape::new(vec![batch_size, seq_len, fused_intermediate], DataType::F32);
        let gate_up = builder.alloc_tensor(gate_up_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: fused_intermediate,
                k: hidden,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, gate_up_weight],
            vec![gate_up],
            (2 * (batch_size * seq_len * hidden * fused_intermediate)) as u64,
        )?;

        // Split gate_up -> gate [batch, seq, intermediate], up [batch, seq, intermediate].
        // The split kernel is flat-indexed (m = batch*seq rows, 2*intermediate cols),
        // so the 3D tensor is consumed as 2D row-major — no reshape.
        let half_shape = TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let gate = builder.alloc_tensor(half_shape.clone());
        let up = builder.alloc_tensor(half_shape);

        builder.add_op(
            MicroOpType::FusedGateUpProj {
                hidden_size: hidden,
                intermediate_size: intermediate,
            },
            vec![gate_up],
            vec![gate, up],
            (batch_size * seq_len * fused_intermediate) as u64,
        )?;

        // SwiGLU: element-wise activation (identical to the unfused path).
        let swiglu_output_shape =
            TensorShape::new(vec![batch_size, seq_len, intermediate], DataType::F32);
        let swiglu_output = builder.alloc_tensor(swiglu_output_shape);

        builder.add_op(
            MicroOpType::Swiglu,
            vec![gate, up],
            vec![swiglu_output],
            (batch_size * seq_len * intermediate * 10) as u64, // Approximate FLOPs for swish
        )?;

        // Down projection (identical to the unfused path).
        let output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true,
                m: batch_size * seq_len,
                n: hidden,
                k: intermediate,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![swiglu_output, down_weight],
            vec![output],
            (2 * (batch_size * seq_len * intermediate * hidden)) as u64,
        )?;

        Ok(output)
    }

    /// Decompose RMSNorm layer
    pub fn decompose_rms_norm(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;

        // RMSNorm
        let norm_output_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        let norm_output = builder.alloc_tensor(norm_output_shape.clone());

        builder.add_op(
            MicroOpType::RmsNorm {
                eps: self.metadata.rms_norm_eps,
                hidden_size: hidden,
            },
            vec![input],
            vec![norm_output],
            (batch_size * seq_len * hidden * 5) as u64, // Approximate: sum of squares + normalization
        )?;

        // Element-wise multiply with weight
        let output = builder.alloc_tensor(norm_output_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary {
                op: rullur_micro_ops::BinaryOp::Mul,
            },
            vec![norm_output, weight],
            vec![output],
            (batch_size * seq_len * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose a full transformer layer
    pub fn decompose_transformer_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &TransformerLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        // Pre-attention norm
        let norm1_output = self.decompose_rms_norm(
            builder,
            input,
            weights.attn_norm_weight,
            batch_size,
            seq_len,
        )?;

        // Attention
        let attn_output = self.decompose_attention(
            builder,
            norm1_output,
            weights.q_weight,
            weights.k_weight,
            weights.v_weight,
            weights.o_weight,
            batch_size,
            seq_len,
        )?;

        // Residual connection 1
        let input_shape = TensorShape::new(
            vec![batch_size, seq_len, self.metadata.hidden_size],
            DataType::F32,
        );
        let residual1 = builder.alloc_tensor(input_shape.clone());

        builder.add_op(
            MicroOpType::ElementwiseBinary {
                op: rullur_micro_ops::BinaryOp::Add,
            },
            vec![input, attn_output],
            vec![residual1],
            (batch_size * seq_len * self.metadata.hidden_size) as u64,
        )?;

        // Pre-MLP norm
        let norm2_output = self.decompose_rms_norm(
            builder,
            residual1,
            weights.mlp_norm_weight,
            batch_size,
            seq_len,
        )?;

        // MLP
        let mlp_output = self.decompose_mlp(
            builder,
            norm2_output,
            weights.gate_weight,
            weights.up_weight,
            weights.down_weight,
            batch_size,
            seq_len,
        )?;

        // Residual connection 2
        let output = builder.alloc_tensor(input_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary {
                op: rullur_micro_ops::BinaryOp::Add,
            },
            vec![residual1, mlp_output],
            vec![output],
            (batch_size * seq_len * self.metadata.hidden_size) as u64,
        )?;

        Ok(output)
    }

    /// Decompose a full transformer layer with **optional fused QKV and/or fused
    /// gate+up** projections (#18 + follow-on).
    ///
    /// Same structure as `decompose_transformer_layer` (pre-attn norm → attention
    /// → residual → pre-MLP norm → MLP → residual). When `qkv_weight` is
    /// `Some`, attention routes through `decompose_attention_fused` (1 GEMM +
    /// `FusedQKVProj` split) using that fused weight instead of separate q/k/v.
    /// When `gate_up_weight` is `Some`, the MLP routes through
    /// `decompose_mlp_fused` (1 GEMM + `FusedGateUpProj` split) instead of
    /// separate gate/up GEMMs. The two flags are independent, covering all four
    /// combinations; all non-fused ops are byte-identical to the unfused path.
    /// When both are `None` this is equivalent to `decompose_transformer_layer`.
    pub fn decompose_transformer_layer_with_fuses(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &TransformerLayerWeights,
        qkv_weight: Option<TensorId>,
        gate_up_weight: Option<TensorId>,
        batch_size: usize,
        seq_len: usize,
        layer_idx: usize,
        paged: Option<&PagedState>,
    ) -> Result<TensorId> {
        // Pre-attention norm
        let norm1_output = self.decompose_rms_norm(
            builder,
            input,
            weights.attn_norm_weight,
            batch_size,
            seq_len,
        )?;

        // Attention: fused QKV when qkv_weight is Some, else separate q/k/v.
        // When `paged` is Some, emit `PagedAttentionV2` (4D paged KV cache +
        // block tables + scatter) instead of `FlashAttention`; the QKV
        // projection + RoPE are identical, only the attention op swaps.
        let attn_output = match (qkv_weight, paged) {
            (Some(qkv), Some(ps)) => self.decompose_attention_fused_paged(
                builder,
                norm1_output,
                qkv,
                weights.o_weight,
                batch_size,
                seq_len,
                layer_idx,
                ps,
            )?,
            (Some(qkv), None) => self.decompose_attention_fused(
                builder,
                norm1_output,
                qkv,
                weights.o_weight,
                batch_size,
                seq_len,
            )?,
            (None, Some(ps)) => self.decompose_attention_paged(
                builder,
                norm1_output,
                weights.q_weight,
                weights.k_weight,
                weights.v_weight,
                weights.o_weight,
                batch_size,
                seq_len,
                layer_idx,
                ps,
            )?,
            (None, None) => self.decompose_attention(
                builder,
                norm1_output,
                weights.q_weight,
                weights.k_weight,
                weights.v_weight,
                weights.o_weight,
                batch_size,
                seq_len,
            )?,
        };

        // Residual connection 1
        let input_shape = TensorShape::new(
            vec![batch_size, seq_len, self.metadata.hidden_size],
            DataType::F32,
        );
        let residual1 = builder.alloc_tensor(input_shape.clone());

        builder.add_op(
            MicroOpType::ElementwiseBinary {
                op: rullur_micro_ops::BinaryOp::Add,
            },
            vec![input, attn_output],
            vec![residual1],
            (batch_size * seq_len * self.metadata.hidden_size) as u64,
        )?;

        // Pre-MLP norm
        let norm2_output = self.decompose_rms_norm(
            builder,
            residual1,
            weights.mlp_norm_weight,
            batch_size,
            seq_len,
        )?;

        // MLP: fused gate+up when gate_up_weight is Some, else separate gate/up.
        let mlp_output = match gate_up_weight {
            Some(gate_up) => self.decompose_mlp_fused(
                builder,
                norm2_output,
                gate_up,
                weights.down_weight,
                batch_size,
                seq_len,
            )?,
            None => self.decompose_mlp(
                builder,
                norm2_output,
                weights.gate_weight,
                weights.up_weight,
                weights.down_weight,
                batch_size,
                seq_len,
            )?,
        };

        // Residual connection 2
        let output = builder.alloc_tensor(input_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary {
                op: rullur_micro_ops::BinaryOp::Add,
            },
            vec![residual1, mlp_output],
            vec![output],
            (batch_size * seq_len * self.metadata.hidden_size) as u64,
        )?;

        Ok(output)
    }
}

/// Weights for a single transformer layer
#[derive(Debug, Clone, Copy)]
pub struct TransformerLayerWeights {
    pub attn_norm_weight: TensorId,
    pub q_weight: TensorId,
    pub k_weight: TensorId,
    pub v_weight: TensorId,
    pub o_weight: TensorId,
    pub mlp_norm_weight: TensorId,
    pub gate_weight: TensorId,
    pub up_weight: TensorId,
    pub down_weight: TensorId,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelMetadata;

    #[test]
    fn test_llama_attention_decomposition() {
        let metadata = ModelMetadata::llama2_7b();
        let decomposer = LlamaDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        // Create input and weight tensors
        let batch_size = 1;
        let seq_len = 128;
        let hidden = metadata.hidden_size;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        // Weight shapes in [out, in] convention (matches safetensors layout)
        let weight_shape = TensorShape::new(vec![hidden, hidden], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let q_weight = builder.alloc_tensor(weight_shape.clone());
        let k_weight = builder.alloc_tensor(weight_shape.clone());
        let v_weight = builder.alloc_tensor(weight_shape.clone());
        let o_weight = builder.alloc_tensor(weight_shape);

        let _output = decomposer
            .decompose_attention(
                &mut builder,
                input,
                q_weight,
                k_weight,
                v_weight,
                o_weight,
                batch_size,
                seq_len,
            )
            .unwrap();

        // Should have: 4 GEMMs + 1 RoPE + 1 Attention = 6 ops
        assert_eq!(builder.graph_mut().num_ops(), 6);
    }

    #[test]
    fn test_llama_mlp_decomposition() {
        let metadata = ModelMetadata::llama2_7b();
        let decomposer = LlamaDecomposer::new(metadata.clone());

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 128;
        let hidden = metadata.hidden_size;
        let intermediate = metadata.intermediate_size;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32);
        // Weight shapes in [out, in] convention (matches safetensors layout)
        let gate_weight_shape = TensorShape::new(vec![intermediate, hidden], DataType::F32);
        let down_weight_shape = TensorShape::new(vec![hidden, intermediate], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let gate_weight = builder.alloc_tensor(gate_weight_shape.clone());
        let up_weight = builder.alloc_tensor(gate_weight_shape);
        let down_weight = builder.alloc_tensor(down_weight_shape);

        let _output = decomposer
            .decompose_mlp(
                &mut builder,
                input,
                gate_weight,
                up_weight,
                down_weight,
                batch_size,
                seq_len,
            )
            .unwrap();

        // Should have: 3 GEMMs + 1 SwiGLU = 4 ops
        assert_eq!(builder.graph_mut().num_ops(), 4);
    }
}
