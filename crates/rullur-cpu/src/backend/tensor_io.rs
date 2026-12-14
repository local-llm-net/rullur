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
    /// Get tensor as Array2<f32>, automatically reshaping 3D tensors
    pub(super) fn get_tensor_f32(&self, buffer_id: BufferId) -> Result<Array2<f32>> {
        let data = self.allocator.get_buffer(buffer_id)?;
        let metadata = self.tensor_metadata.read();

        let shape = metadata.get(&buffer_id).ok_or_else(|| {
            RullurError::Backend(format!("No metadata for buffer {:?}", buffer_id))
        })?;

        // Convert bytes to f32
        let float_data: Vec<f32> = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        // Handle 1D, 2D, and 3D tensors
        match shape.dims.len() {
            1 => Array2::from_shape_vec((1, shape.dims[0]), float_data)
                .map_err(|e| RullurError::Backend(format!("Shape error: {}", e))),
            2 => Array2::from_shape_vec((shape.dims[0], shape.dims[1]), float_data)
                .map_err(|e| RullurError::Backend(format!("Shape error: {}", e))),
            3 => {
                let batch_seq = shape.dims[0] * shape.dims[1];
                let hidden = shape.dims[2];
                Array2::from_shape_vec((batch_seq, hidden), float_data)
                    .map_err(|e| RullurError::Backend(format!("Shape error: {}", e)))
            }
            _ => Err(RullurError::Backend(format!(
                "Expected 1D, 2D or 3D tensor, got {:?}",
                shape.dims
            ))),
        }
    }

    /// Get tensor data as Array2<u32>
    pub(super) fn get_tensor_u32(&self, buffer_id: BufferId) -> Result<Array2<u32>> {
        let data = self.allocator.get_buffer(buffer_id)?;
        let metadata = self.tensor_metadata.read();

        let shape = metadata.get(&buffer_id).ok_or_else(|| {
            RullurError::Backend(format!("No metadata for buffer {:?}", buffer_id))
        })?;

        let u32_data: Vec<u32> = data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        match shape.dims.len() {
            1 => Array2::from_shape_vec((1, shape.dims[0]), u32_data)
                .map_err(|e| RullurError::Backend(format!("Shape error: {}", e))),
            2 => Array2::from_shape_vec((shape.dims[0], shape.dims[1]), u32_data)
                .map_err(|e| RullurError::Backend(format!("Shape error: {}", e))),
            3 => {
                let batch_seq = shape.dims[0] * shape.dims[1];
                let cols = shape.dims[2];
                Array2::from_shape_vec((batch_seq, cols), u32_data)
                    .map_err(|e| RullurError::Backend(format!("Shape error: {}", e)))
            }
            _ => Err(RullurError::Backend(format!(
                "Expected 2D or 3D tensor, got {:?}",
                shape.dims
            ))),
        }
    }

    /// Set tensor from Array2<f32>
    pub(super) fn set_tensor_f32(&self, buffer_id: BufferId, array: Array2<f32>) -> Result<()> {
        // Convert f32 to bytes
        let mut bytes = Vec::with_capacity(array.len() * 4);
        for &val in array.iter() {
            bytes.extend_from_slice(&val.to_le_bytes());
        }

        self.allocator.update_buffer(buffer_id, bytes)?;

        Ok(())
    }
}
