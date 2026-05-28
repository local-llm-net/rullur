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
    /// Execute attention operation (MHA, GQA, or MQA)
    pub(super) fn execute_attention(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let q_id = buffers[&op.inputs[0]];
        let k_id = buffers[&op.inputs[1]];
        let v_id = buffers[&op.inputs[2]];
        let out_id = buffers[&op.outputs[0]];

        let q = self.get_tensor_f32(q_id)?;
        let k = self.get_tensor_f32(k_id)?;
        let v = self.get_tensor_f32(v_id)?;

        let output = match &op.op_type {
            MicroOpType::FlashAttention {
                num_heads,
                head_dim,
                num_kv_heads,
                ..
            }
            | MicroOpType::Attention {
                num_heads,
                head_dim,
                num_kv_heads,
                ..
            } => {
                let causal = match &op.op_type {
                    MicroOpType::FlashAttention { causal, .. } => *causal,
                    MicroOpType::Attention { .. } => false,
                    _ => unreachable!(),
                };
                let kv_heads = num_kv_heads.unwrap_or(*num_heads);
                if kv_heads == *num_heads {
                    ops::mha_f32(q.view(), k.view(), v.view(), *num_heads, *head_dim, causal)
                } else {
                    ops::gqa_f32(
                        q.view(),
                        k.view(),
                        v.view(),
                        *num_heads,
                        kv_heads,
                        *head_dim,
                        causal,
                    )
                }
            }
            MicroOpType::GQA {
                num_q_heads,
                num_kv_heads,
                head_dim,
                causal,
                ..
            } => ops::gqa_f32(
                q.view(),
                k.view(),
                v.view(),
                *num_q_heads,
                *num_kv_heads,
                *head_dim,
                *causal,
            ),
            MicroOpType::MQA {
                num_q_heads,
                head_dim,
                causal,
                ..
            } => ops::gqa_f32(
                q.view(),
                k.view(),
                v.view(),
                *num_q_heads,
                1,
                *head_dim,
                *causal,
            ),
            _ => return Err(RullurError::Backend("Expected attention op".to_string())),
        };

        self.set_tensor_f32(out_id, output)?;

        Ok(())
    }

    /// Execute sliding window attention (fallback to MHA/GQA)
    pub(super) fn execute_sliding_window_attention(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
    ) -> Result<()> {
        if let MicroOpType::SlidingWindowAttention {
            num_heads,
            head_dim,
            causal,
            num_kv_heads,
            ..
        } = op.op_type
        {
            let q_id = buffers[&op.inputs[0]];
            let k_id = buffers[&op.inputs[1]];
            let v_id = buffers[&op.inputs[2]];
            let out_id = buffers[&op.outputs[0]];

            let q = self.get_tensor_f32(q_id)?;
            let k = self.get_tensor_f32(k_id)?;
            let v = self.get_tensor_f32(v_id)?;

            let kv_heads = num_kv_heads.unwrap_or(num_heads);
            let output = if kv_heads == num_heads {
                ops::mha_f32(q.view(), k.view(), v.view(), num_heads, head_dim, causal)
            } else {
                ops::gqa_f32(
                    q.view(),
                    k.view(),
                    v.view(),
                    num_heads,
                    kv_heads,
                    head_dim,
                    causal,
                )
            };

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected SlidingWindowAttention op".to_string(),
            ))
        }
    }

    /// Execute fused QKV attention (with optional ALiBi)
    pub(super) fn execute_fused_qkv_attention(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
    ) -> Result<()> {
        if let MicroOpType::FusedQKVAttention {
            num_heads,
            num_kv_heads,
            head_dim,
            seq_len: _,
            use_alibi,
        } = op.op_type
        {
            let q_id = buffers[&op.inputs[0]];
            let k_id = buffers[&op.inputs[1]];
            let v_id = buffers[&op.inputs[2]];
            let out_id = buffers[&op.outputs[0]];

            let q = self.get_tensor_f32(q_id)?;
            let k = self.get_tensor_f32(k_id)?;
            let v = self.get_tensor_f32(v_id)?;

            let kv_heads = num_kv_heads.unwrap_or(num_heads);
            let hd = head_dim.unwrap_or(q.ncols() / num_heads);

            let mut output = if kv_heads == num_heads {
                ops::mha_f32(q.view(), k.view(), v.view(), num_heads, hd, true)
            } else {
                ops::gqa_f32(q.view(), k.view(), v.view(), num_heads, kv_heads, hd, true)
            };

            // Apply ALiBi if enabled
            if use_alibi {
                let alibi = ops::alibi_bias_f32(num_heads, output.nrows());
                output = &output
                    + &alibi
                        .slice(ndarray::s![0..output.nrows(), 0..output.ncols()])
                        .to_owned();
            }

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected FusedQKVAttention op".to_string(),
            ))
        }
    }
}
