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
    /// Execute elementwise binary operation
    pub(super) fn execute_elementwise_binary(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
    ) -> Result<()> {
        if let MicroOpType::ElementwiseBinary { op: binary_op } = op.op_type {
            let a_id = buffers[&op.inputs[0]];
            let b_id = buffers[&op.inputs[1]];
            let out_id = buffers[&op.outputs[0]];

            let a = self.get_tensor_f32(a_id)?;
            let b = self.get_tensor_f32(b_id)?;

            let output = ops::elementwise_binary_f32(a.view(), b.view(), binary_op)?;

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected ElementwiseBinary op".to_string(),
            ))
        }
    }

    /// Execute GELU activation
    pub(super) fn execute_gelu(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let x_id = buffers[&op.inputs[0]];
        let out_id = buffers[&op.outputs[0]];

        let x = self.get_tensor_f32(x_id)?;
        let output = ops::gelu_f32(x.view());

        self.set_tensor_f32(out_id, output)?;
        Ok(())
    }

    /// Execute ReLU activation
    pub(super) fn execute_relu(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let x_id = buffers[&op.inputs[0]];
        let out_id = buffers[&op.outputs[0]];

        let x = self.get_tensor_f32(x_id)?;
        let output = ops::relu_f32(x.view());

        self.set_tensor_f32(out_id, output)?;
        Ok(())
    }

    /// Execute SiLU (Swish) activation
    pub(super) fn execute_silu(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let x_id = buffers[&op.inputs[0]];
        let out_id = buffers[&op.outputs[0]];

        let x = self.get_tensor_f32(x_id)?;
        let output = ops::silu_f32(x.view());

        self.set_tensor_f32(out_id, output)?;
        Ok(())
    }
}
