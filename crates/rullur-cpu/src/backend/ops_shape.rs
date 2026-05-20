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
    /// Execute concatenation
    pub(super) fn execute_concat(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Concat { axis } = op.op_type {
            let a_id = buffers[&op.inputs[0]];
            let b_id = buffers[&op.inputs[1]];
            let out_id = buffers[&op.outputs[0]];

            let a = self.get_tensor_f32(a_id)?;
            let b = self.get_tensor_f32(b_id)?;

            let output = ops::concat_f32(a.view(), b.view(), axis)?;

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend("Expected Concat op".to_string()))
        }
    }

    /// Execute split
    pub(super) fn execute_split(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Split { axis, num_splits } = op.op_type {
            let input_id = buffers[&op.inputs[0]];
            let input = self.get_tensor_f32(input_id)?;

            let splits = ops::split_f32(input.view(), axis, num_splits)?;

            // Assign each split to its output buffer
            for (i, split) in splits.into_iter().enumerate() {
                if i < op.outputs.len() {
                    let out_id = buffers[&op.outputs[i]];
                    self.set_tensor_f32(out_id, split)?;
                }
            }

            Ok(())
        } else {
            Err(RullurError::Backend("Expected Split op".to_string()))
        }
    }

    /// Execute reshape
    pub(super) fn execute_reshape(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Reshape { ref new_shape } = op.op_type {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let input = self.get_tensor_f32(input_id)?;

            // For 2D output, use the last two dimensions
            let (new_rows, new_cols) = if new_shape.len() >= 2 {
                let n = new_shape.len();
                (new_shape[n - 2], new_shape[n - 1])
            } else if new_shape.len() == 1 {
                (1, new_shape[0])
            } else {
                return Err(RullurError::Backend("Reshape: empty shape".to_string()));
            };

            let output = ops::reshape_f32(input.view(), new_rows, new_cols)?;

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend("Expected Reshape op".to_string()))
        }
    }

    /// Execute transpose
    pub(super) fn execute_transpose(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let input_id = buffers[&op.inputs[0]];
        let out_id = buffers[&op.outputs[0]];

        let input = self.get_tensor_f32(input_id)?;
        let output = ops::transpose_f32(input.view());

        self.set_tensor_f32(out_id, output)?;
        Ok(())
    }

    /// Execute Im2Col (image to column transformation for ViT)
    pub(super) fn execute_im2col(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Im2Col {
            kernel_h,
            kernel_w,
            stride_h,
            stride_w,
            pad_h,
            pad_w,
        } = op.op_type
        {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let input = self.get_tensor_f32(input_id)?;

            // Get image dimensions from metadata
            let metadata = self.tensor_metadata.read();
            let shape = metadata.get(&input_id).ok_or_else(|| {
                RullurError::Backend(format!("No metadata for buffer {:?}", input_id))
            })?;

            // Assuming input is [batch, channels, height, width] flattened to [batch, C*H*W]
            // We need to infer H, W from the shape
            let channels = 3; // Default for RGB images
            let total_pixels = shape.dims.last().copied().unwrap_or(0);
            let spatial = total_pixels / channels;
            let height = (spatial as f64).sqrt() as usize;
            let width = height;

            drop(metadata);

            let output = ops::im2col_f32(
                input.view(),
                height,
                width,
                channels,
                kernel_h,
                kernel_w,
                stride_h,
                stride_w,
                pad_h,
                pad_w,
            )?;

            self.set_tensor_f32(out_id, output)?;
            Ok(())
        } else {
            Err(RullurError::Backend("Expected Im2Col op".to_string()))
        }
    }
}
