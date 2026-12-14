//! CPU backend op handlers, split out of the original `backend.rs`.
//!
//! Adds methods to `CpuBackend` via inherent `impl` blocks. Each handler is
//! `pub(super)` so the `Backend` trait dispatch in `mod.rs` can call them.

#![allow(unused_imports)]

use ndarray::Array2;
use rullur_core::{BufferId, BufferMap, Result, RullurError};
use rullur_micro_ops::{MicroOp, MicroOpType};

use crate::awq_ops;
use crate::fp8_ops;
use crate::ops;
use crate::quantized_ops;

use super::CpuBackend;

impl CpuBackend {
    /// Execute GEMM operation
    pub(super) fn execute_gemm(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Gemm {
            trans_a,
            trans_b,
            alpha,
            beta,
            ..
        } = op.op_type
        {
            // Get input tensors
            let a_id = buffers[&op.inputs[0]];
            let b_id = buffers[&op.inputs[1]];
            let c_id = buffers[&op.outputs[0]];

            let a = self.get_tensor_f32(a_id)?;
            let b = self.get_tensor_f32(b_id)?;
            let mut c = self.get_tensor_f32(c_id)?;

            // Execute GEMM
            ops::gemm_f32(
                a.view(),
                b.view(),
                c.view_mut(),
                alpha,
                beta,
                trans_a,
                trans_b,
            )?;

            // Store result
            self.set_tensor_f32(c_id, c)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected GEMM op".to_string()))
        }
    }

    /// Execute RmsNorm operation
    pub(super) fn execute_rms_norm(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::RmsNorm { eps, .. } = op.op_type {
            let x_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let x = self.get_tensor_f32(x_id)?;
            let output = ops::rms_norm_f32(x.view(), eps);

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected RmsNorm op".to_string()))
        }
    }

    /// Execute fused weighted RmsNorm: rms_norm(x) * weight in one op.
    pub(super) fn execute_rms_norm_weighted(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
    ) -> Result<()> {
        if let MicroOpType::RmsNormWeighted { eps, .. } = op.op_type {
            let x_id = buffers[&op.inputs[0]];
            let weight_id = buffers[&op.inputs[1]];
            let out_id = buffers[&op.outputs[0]];

            let x = self.get_tensor_f32(x_id)?;
            let weight = self.get_tensor_f32(weight_id)?;
            // Weight may arrive as [hidden] or [1, hidden] depending on the
            // graph; the elements are contiguous in row-major order, so a
            // 1D view over the slice is what the op expects.
            let weight_slice = weight.as_slice().ok_or_else(|| {
                RullurError::Backend("RmsNormWeighted weight is not contiguous".to_string())
            })?;
            let weight_flat = ndarray::ArrayView1::from(weight_slice);
            let output = ops::rms_norm_weighted_f32(x.view(), weight_flat, eps);

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected RmsNormWeighted op".to_string(),
            ))
        }
    }

    /// Execute RoPE operation
    pub(super) fn execute_rope(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::RoPE {
            theta,
            rotary_dim,
            num_q_heads,
            num_kv_heads,
            head_dim,
            start_pos,
            ..
        } = op.op_type
        {
            let q_id = buffers[&op.inputs[0]];
            let k_id = buffers[&op.inputs[1]];
            let q_out_id = buffers[&op.outputs[0]];
            let k_out_id = buffers[&op.outputs[1]];

            let q = self.get_tensor_f32(q_id)?;
            let k = self.get_tensor_f32(k_id)?;

            let (q_out, k_out) = ops::rope_f32(
                q.view(),
                k.view(),
                theta,
                rotary_dim,
                num_q_heads,
                num_kv_heads,
                head_dim,
                start_pos,
            );

            self.set_tensor_f32(q_out_id, q_out)?;
            self.set_tensor_f32(k_out_id, k_out)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected RoPE op".to_string()))
        }
    }

    /// Execute Swiglu operation
    pub(super) fn execute_swiglu(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let gate_id = buffers[&op.inputs[0]];
        let up_id = buffers[&op.inputs[1]];
        let out_id = buffers[&op.outputs[0]];

        let gate = self.get_tensor_f32(gate_id)?;
        let up = self.get_tensor_f32(up_id)?;

        let output = ops::swiglu_f32(gate.view(), up.view());

        self.set_tensor_f32(out_id, output)?;

        Ok(())
    }

    /// Execute embedding lookup operation
    pub(super) fn execute_embedding_lookup(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::EmbeddingLookup {
            vocab_size,
            hidden_size,
        } = op.op_type
        {
            let token_ids_id = buffers[&op.inputs[0]];
            let embedding_table_id = buffers[&op.inputs[1]];
            let out_id = buffers[&op.outputs[0]];

            // Get embedding table [vocab_size, hidden_size]
            let embedding_table = self.get_tensor_f32(embedding_table_id)?;

            // Check input dtype and read token IDs accordingly
            let token_ids_metadata = self.tensor_metadata.read();
            let token_ids_shape = token_ids_metadata.get(&token_ids_id).ok_or_else(|| {
                RullurError::Backend(format!("No metadata for buffer {:?}", token_ids_id))
            })?;
            let is_u32 = matches!(token_ids_shape.dtype, rullur_core::DataType::U32);
            drop(token_ids_metadata);

            let output = if is_u32 {
                let token_ids = self.get_tensor_u32(token_ids_id)?;
                ops::embedding_lookup_u32(
                    token_ids.view(),
                    embedding_table.view(),
                    vocab_size,
                    hidden_size,
                )?
            } else {
                let token_ids = self.get_tensor_f32(token_ids_id)?;
                ops::embedding_lookup_f32(
                    token_ids.view(),
                    embedding_table.view(),
                    vocab_size,
                    hidden_size,
                )?
            };

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected EmbeddingLookup op".to_string(),
            ))
        }
    }

    /// Execute LayerNorm operation
    pub(super) fn execute_layer_norm(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::LayerNorm { eps, .. } = op.op_type {
            let x_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let x = self.get_tensor_f32(x_id)?;

            // Check if we have gamma and beta (affine transform)
            let output = if op.inputs.len() >= 3 {
                let gamma_id = buffers[&op.inputs[1]];
                let beta_id = buffers[&op.inputs[2]];
                let gamma = self.get_tensor_f32(gamma_id)?;
                let beta = self.get_tensor_f32(beta_id)?;
                ops::layer_norm_affine_f32(x.view(), gamma.view(), beta.view(), eps)
            } else {
                ops::layer_norm_f32(x.view(), eps)
            };

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected LayerNorm op".to_string()))
        }
    }

    /// Execute ALiBi operation (compute alibi bias for attention)
    pub(super) fn execute_alibi(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::ALiBi {
            num_heads,
            max_seq_len,
        } = op.op_type
        {
            let out_id = buffers[&op.outputs[0]];

            // Generate ALiBi bias matrix
            let alibi_bias = ops::alibi_bias_f32(num_heads, max_seq_len);

            self.set_tensor_f32(out_id, alibi_bias)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected ALiBi op".to_string()))
        }
    }

    /// Execute GeGLU activation (used by Gemma)
    pub(super) fn execute_geglu(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let gate_id = buffers[&op.inputs[0]];
        let up_id = buffers[&op.inputs[1]];
        let out_id = buffers[&op.outputs[0]];

        let gate = self.get_tensor_f32(gate_id)?;
        let up = self.get_tensor_f32(up_id)?;

        // GeGLU = GELU(gate) * up
        let mut output = Array2::zeros(gate.dim());
        for ((i, j), &g) in gate.indexed_iter() {
            // GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
            let sqrt_2_over_pi = 0.797_884_6_f32;
            let gelu = 0.5 * g * (1.0 + (sqrt_2_over_pi * (g + 0.044715 * g.powi(3))).tanh());
            output[[i, j]] = gelu * up[[i, j]];
        }

        self.set_tensor_f32(out_id, output)?;

        Ok(())
    }

    /// Execute bias addition
    pub(super) fn execute_bias_add(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let input_id = buffers[&op.inputs[0]];
        let bias_id = buffers[&op.inputs[1]];
        let out_id = buffers[&op.outputs[0]];

        let input = self.get_tensor_f32(input_id)?;
        let bias = self.get_tensor_f32(bias_id)?;

        let output = ops::bias_add_f32(input.view(), bias.view())?;

        self.set_tensor_f32(out_id, output)?;
        Ok(())
    }

    /// Execute partial RoPE (for GPT-NeoX style models)
    pub(super) fn execute_partial_rope(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::PartialRoPE {
            theta,
            rotary_dim,
            rotary_pct,
            num_q_heads,
            num_kv_heads,
            head_dim,
            start_pos,
            ..
        } = op.op_type
        {
            let q_id = buffers[&op.inputs[0]];
            let k_id = buffers[&op.inputs[1]];
            let q_out_id = buffers[&op.outputs[0]];
            let k_out_id = buffers[&op.outputs[1]];

            let q = self.get_tensor_f32(q_id)?;
            let k = self.get_tensor_f32(k_id)?;

            let (q_out, k_out) = ops::partial_rope_f32(
                q.view(),
                k.view(),
                theta,
                rotary_dim,
                rotary_pct,
                num_q_heads,
                num_kv_heads,
                head_dim,
                start_pos,
            );

            self.set_tensor_f32(q_out_id, q_out)?;
            self.set_tensor_f32(k_out_id, k_out)?;
            Ok(())
        } else {
            Err(RullurError::Backend("Expected PartialRoPE op".to_string()))
        }
    }

    /// Execute fused QKV projection split
    pub(super) fn execute_fused_qkv_proj(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::FusedQKVProj {
            num_heads,
            num_kv_heads,
            head_dim,
            ..
        } = op.op_type
        {
            let qkv_id = buffers[&op.inputs[0]];
            let q_out_id = buffers[&op.outputs[0]];
            let k_out_id = buffers[&op.outputs[1]];
            let v_out_id = buffers[&op.outputs[2]];

            // GQA: Q = num_heads*head_dim, K = V = num_kv_heads*head_dim (LLaMA:
            // K/V are smaller than Q). The 3D [batch, seq, fused_dim] input is
            // flattened to 2D [batch*seq, fused_dim] by `get_tensor_f32`, so the
            // 2D split here matches the CUDA kernel's flat layout.
            let q_dim = num_heads * head_dim;
            let k_dim = num_kv_heads * head_dim;
            let v_dim = k_dim;

            let qkv = self.get_tensor_f32(qkv_id)?;
            let (q, k, v) = ops::fused_qkv_split_f32(qkv.view(), q_dim, k_dim, v_dim)?;

            self.set_tensor_f32(q_out_id, q)?;
            self.set_tensor_f32(k_out_id, k)?;
            self.set_tensor_f32(v_out_id, v)?;
            Ok(())
        } else {
            Err(RullurError::Backend("Expected FusedQKVProj op".to_string()))
        }
    }

    /// Execute fused MLP gate+up projection split (#18 follow-on, env-gated via
    /// RULLUR_FUSED_MLP). Splits `gate_up` `[batch*seq, 2*intermediate]` into
    /// `gate` and `up` (the two equal-sized halves), feeding the unchanged
    /// `Swiglu` op. Mirrors `execute_fused_qkv_proj`.
    pub(super) fn execute_fused_gate_up_proj(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
    ) -> Result<()> {
        if let MicroOpType::FusedGateUpProj {
            intermediate_size, ..
        } = op.op_type
        {
            let gate_up_id = buffers[&op.inputs[0]];
            let gate_out_id = buffers[&op.outputs[0]];
            let up_out_id = buffers[&op.outputs[1]];

            // gate/up are the two equal-sized halves of the fused gate_up GEMM
            // output. The 3D [batch, seq, 2*intermediate] input is flattened to
            // 2D [batch*seq, 2*intermediate] by `get_tensor_f32`, matching the
            // CUDA kernel's flat layout.
            let gate_up = self.get_tensor_f32(gate_up_id)?;
            let (gate, up) = ops::fused_gate_up_split_f32(gate_up.view(), intermediate_size)?;

            self.set_tensor_f32(gate_out_id, gate)?;
            self.set_tensor_f32(up_out_id, up)?;
            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected FusedGateUpProj op".to_string(),
            ))
        }
    }
}
