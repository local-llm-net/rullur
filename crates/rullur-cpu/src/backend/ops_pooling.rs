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
    /// Execute mean pooling
    pub(super) fn execute_mean_pooling(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::MeanPooling {
            seq_len,
            hidden_dim,
        } = op.op_type
        {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let input = self.get_tensor_f32(input_id)?;
            let output = ops::mean_pooling_f32(input.view(), seq_len, hidden_dim)?;

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend("Expected MeanPooling op".to_string()))
        }
    }

    /// Execute CLS pooling
    pub(super) fn execute_cls_pooling(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::CLSPooling { hidden_dim } = op.op_type {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let input = self.get_tensor_f32(input_id)?;

            // Infer seq_len from input shape
            let metadata = self.tensor_metadata.read();
            let input_shape = metadata.get(&input_id).ok_or_else(|| {
                RullurError::Backend(format!("No metadata for buffer {:?}", input_id))
            })?;
            let seq_len = if input_shape.dims.len() >= 2 {
                input_shape.dims[input_shape.dims.len() - 2]
            } else {
                input.nrows()
            };
            drop(metadata);

            let output = ops::cls_pooling_f32(input.view(), seq_len, hidden_dim)?;

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend("Expected CLSPooling op".to_string()))
        }
    }

    /// Execute last token pooling
    pub(super) fn execute_last_token_pooling(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
    ) -> Result<()> {
        if let MicroOpType::LastTokenPooling { hidden_dim } = op.op_type {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let input = self.get_tensor_f32(input_id)?;

            // Infer seq_len from input shape
            let metadata = self.tensor_metadata.read();
            let input_shape = metadata.get(&input_id).ok_or_else(|| {
                RullurError::Backend(format!("No metadata for buffer {:?}", input_id))
            })?;
            let seq_len = if input_shape.dims.len() >= 2 {
                input_shape.dims[input_shape.dims.len() - 2]
            } else {
                input.nrows()
            };
            drop(metadata);

            let output = ops::last_token_pooling_f32(input.view(), seq_len, hidden_dim)?;

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected LastTokenPooling op".to_string(),
            ))
        }
    }

    /// Execute L2 normalization
    pub(super) fn execute_l2_normalize(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::L2Normalize { eps, .. } = op.op_type {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let input = self.get_tensor_f32(input_id)?;
            let output = ops::l2_normalize_f32(input.view(), eps);

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend("Expected L2Normalize op".to_string()))
        }
    }

    /// Execute Matryoshka dimension slicing
    pub(super) fn execute_matryoshka_slice(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::MatryoshkaSlice { target_dim, .. } = op.op_type {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let input = self.get_tensor_f32(input_id)?;
            let output = ops::matryoshka_slice_f32(input.view(), target_dim)?;

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected MatryoshkaSlice op".to_string(),
            ))
        }
    }
}
