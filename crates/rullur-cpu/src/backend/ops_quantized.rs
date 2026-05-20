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
    /// Execute FP8 quantization
    pub(super) fn execute_fp8_quantize(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Fp8Quantize {
            block_size,
            is_e4m3,
            ..
        } = op.op_type
        {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];
            let scales_id = buffers[&op.outputs[1]];

            let input = self.get_tensor_f32(input_id)?;

            let (quantized, scales) = fp8_ops::quantize_fp8(input.view(), block_size, is_e4m3)?;

            // Store quantized data (as u8 bytes)
            self.allocator.update_buffer(out_id, quantized)?;

            // Store scales as f32 array
            let scales_array = Array2::from_shape_vec((1, scales.len()), scales)
                .map_err(|e| RullurError::Backend(format!("Scales shape error: {}", e)))?;
            self.set_tensor_f32(scales_id, scales_array)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected Fp8Quantize op".to_string()))
        }
    }

    /// Execute FP8 dequantization
    pub(super) fn execute_fp8_dequantize(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Fp8Dequantize {
            size,
            block_size,
            is_e4m3,
        } = op.op_type
        {
            let input_id = buffers[&op.inputs[0]];
            let scales_id = buffers[&op.inputs[1]];
            let out_id = buffers[&op.outputs[0]];

            // Get FP8 data as raw bytes
            let fp8_data = self.allocator.get_buffer(input_id)?;

            // Get scales
            let scales_tensor = self.get_tensor_f32(scales_id)?;
            let scales: Vec<f32> = scales_tensor.iter().copied().collect();

            // Get output shape from metadata
            let metadata = self.tensor_metadata.read();
            let out_shape = metadata.get(&out_id).ok_or_else(|| {
                RullurError::Backend(format!("No metadata for buffer {:?}", out_id))
            })?;
            let shape = if out_shape.dims.len() >= 2 {
                (
                    out_shape.dims[out_shape.dims.len() - 2],
                    out_shape.dims[out_shape.dims.len() - 1],
                )
            } else {
                (1, size)
            };
            drop(metadata);

            let output = fp8_ops::dequantize_fp8(&fp8_data, &scales, shape, block_size, is_e4m3)?;

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected Fp8Dequantize op".to_string(),
            ))
        }
    }

    /// Execute FP8 GEMM
    pub(super) fn execute_gemm_fp8(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::GemmFp8 {
            trans_a,
            trans_b,
            m,
            n,
            k,
            block_size,
            is_e4m3,
        } = op.op_type
        {
            let a_id = buffers[&op.inputs[0]];
            let a_scales_id = buffers[&op.inputs[1]];
            let b_id = buffers[&op.inputs[2]];
            let b_scales_id = buffers[&op.inputs[3]];
            let c_id = buffers[&op.outputs[0]];

            // Get FP8 data
            let a_fp8 = self.allocator.get_buffer(a_id)?;
            let b_fp8 = self.allocator.get_buffer(b_id)?;

            // Get scales
            let a_scales_tensor = self.get_tensor_f32(a_scales_id)?;
            let b_scales_tensor = self.get_tensor_f32(b_scales_id)?;
            let a_scales: Vec<f32> = a_scales_tensor.iter().copied().collect();
            let b_scales: Vec<f32> = b_scales_tensor.iter().copied().collect();

            let output = fp8_ops::gemm_fp8(
                &a_fp8, &a_scales, &b_fp8, &b_scales, m, n, k, block_size, is_e4m3, trans_a,
                trans_b,
            )?;

            self.set_tensor_f32(c_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected GemmFp8 op".to_string()))
        }
    }

    /// Execute INT8 GEMM
    pub(super) fn execute_gemm_int8(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::GemmInt8 { m, n, k, .. } = op.op_type {
            let a_id = buffers[&op.inputs[0]];
            let a_params_id = buffers[&op.inputs[1]];
            let b_id = buffers[&op.inputs[2]];
            let b_params_id = buffers[&op.inputs[3]];
            let c_id = buffers[&op.outputs[0]];

            // Get INT8 data as raw bytes and convert to i8
            let a_bytes = self.allocator.get_buffer(a_id)?;
            let b_bytes = self.allocator.get_buffer(b_id)?;

            let a_int8: Vec<i8> = a_bytes.iter().map(|&b| b as i8).collect();
            let b_int8: Vec<i8> = b_bytes.iter().map(|&b| b as i8).collect();

            let a_arr = Array2::from_shape_vec((m, k), a_int8)
                .map_err(|e| RullurError::Backend(format!("A shape error: {}", e)))?;
            let b_arr = Array2::from_shape_vec((k, n), b_int8)
                .map_err(|e| RullurError::Backend(format!("B shape error: {}", e)))?;

            // Get quantization params (stored as f32: [scale, zero_point])
            let a_params_tensor = self.get_tensor_f32(a_params_id)?;
            let b_params_tensor = self.get_tensor_f32(b_params_id)?;

            let a_params = rullur_core::QuantizationParams::asymmetric(
                a_params_tensor[[0, 0]],
                a_params_tensor[[0, 1]] as i32,
                rullur_core::DataType::INT8,
            );
            let b_params = rullur_core::QuantizationParams::asymmetric(
                b_params_tensor[[0, 0]],
                b_params_tensor[[0, 1]] as i32,
                rullur_core::DataType::INT8,
            );

            let output =
                quantized_ops::gemm_int8(a_arr.view(), b_arr.view(), &a_params, &b_params)?;

            self.set_tensor_f32(c_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected GemmInt8 op".to_string()))
        }
    }

    /// Execute INT4 GEMM with group quantization
    pub(super) fn execute_gemm_int4(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::GemmInt4 {
            m,
            n,
            k,
            group_size,
            ..
        } = op.op_type
        {
            let a_id = buffers[&op.inputs[0]];
            let a_scales_id = buffers[&op.inputs[1]];
            let b_id = buffers[&op.inputs[2]];
            let b_scales_id = buffers[&op.inputs[3]];
            let c_id = buffers[&op.outputs[0]];

            // Get packed INT4 data
            let a_packed = self.allocator.get_buffer(a_id)?;
            let b_packed = self.allocator.get_buffer(b_id)?;

            // Get scales
            let a_scales_tensor = self.get_tensor_f32(a_scales_id)?;
            let b_scales_tensor = self.get_tensor_f32(b_scales_id)?;
            let a_scales: Vec<f32> = a_scales_tensor.iter().copied().collect();
            let b_scales: Vec<f32> = b_scales_tensor.iter().copied().collect();

            let output = quantized_ops::gemm_int4_grouped(
                &a_packed, &b_packed, &a_scales, &b_scales, m, n, k, group_size,
            )?;

            self.set_tensor_f32(c_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected GemmInt4 op".to_string()))
        }
    }

    /// Execute quantization (FP32 -> INT8/INT4)
    pub(super) fn execute_quantize(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Quantize {
            bits, symmetric, ..
        } = op.op_type
        {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];
            let params_out_id = buffers[&op.outputs[1]];

            let input = self.get_tensor_f32(input_id)?;
            let flat: Vec<f32> = input.iter().copied().collect();

            // Compute scale and zero point
            let (min_val, max_val) = flat
                .iter()
                .fold((f32::INFINITY, f32::NEG_INFINITY), |(min, max), &v| {
                    (min.min(v), max.max(v))
                });

            let (scale, zero_point) = if symmetric {
                let abs_max = min_val.abs().max(max_val.abs());
                let qmax = if bits == 8 { 127.0 } else { 7.0 };
                let scale = abs_max / qmax;
                (scale, 0i32)
            } else {
                let qmin = if bits == 8 { -128.0 } else { -8.0 };
                let qmax = if bits == 8 { 127.0 } else { 7.0 };
                let scale = (max_val - min_val) / (qmax - qmin);
                let zero_point = (qmin - min_val / scale) as i32;
                (scale, zero_point)
            };

            let dtype = if bits == 8 {
                rullur_core::DataType::INT8
            } else {
                rullur_core::DataType::INT4
            };
            let params = if symmetric {
                rullur_core::QuantizationParams::symmetric(scale, dtype)
            } else {
                rullur_core::QuantizationParams::asymmetric(scale, zero_point, dtype)
            };

            // Quantize
            let quantized = rullur_core::quantize_tensor(&flat, &params)?;

            // Store quantized data as bytes
            let quantized_bytes: Vec<u8> = quantized.iter().map(|&v| v as u8).collect();
            self.allocator.update_buffer(out_id, quantized_bytes)?;

            // Store params as [scale, zero_point]
            let params_arr = Array2::from_shape_vec((1, 2), vec![scale, zero_point as f32])
                .map_err(|e| RullurError::Backend(format!("Params shape error: {}", e)))?;
            self.set_tensor_f32(params_out_id, params_arr)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected Quantize op".to_string()))
        }
    }

    /// Execute dequantization (INT8/INT4 -> FP32)
    pub(super) fn execute_dequantize(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::Dequantize { size, bits } = op.op_type {
            let input_id = buffers[&op.inputs[0]];
            let params_id = buffers[&op.inputs[1]];
            let out_id = buffers[&op.outputs[0]];

            // Get quantized data
            let quantized_bytes = self.allocator.get_buffer(input_id)?;
            let quantized: Vec<i8> = quantized_bytes.iter().map(|&b| b as i8).collect();

            // Get params
            let params_tensor = self.get_tensor_f32(params_id)?;
            let dtype = if bits == 8 {
                rullur_core::DataType::INT8
            } else {
                rullur_core::DataType::INT4
            };
            let params = rullur_core::QuantizationParams::asymmetric(
                params_tensor[[0, 0]],
                params_tensor[[0, 1]] as i32,
                dtype,
            );

            // Dequantize
            let dequantized = rullur_core::dequantize_tensor(&quantized, &params);

            // Store as 2D array (1 x size)
            let output = Array2::from_shape_vec((1, size), dequantized)
                .map_err(|e| RullurError::Backend(format!("Output shape error: {}", e)))?;
            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected Dequantize op".to_string()))
        }
    }

    /// Execute AWQ dequantization
    pub(super) fn execute_awq_dequantize(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::AwqDequantize {
            bits, group_size, ..
        } = op.op_type
        {
            let qweight_id = buffers[&op.inputs[0]];
            let scales_id = buffers[&op.inputs[1]];
            let out_id = buffers[&op.outputs[0]];

            // Get quantized weights
            let qweight = self.allocator.get_buffer(qweight_id)?;

            // Get scales
            let scales = self.get_tensor_f32(scales_id)?;

            // Get zeros if provided
            let zeros = if op.inputs.len() > 2 {
                let zeros_id = buffers[&op.inputs[2]];
                Some(self.get_tensor_f32(zeros_id)?)
            } else {
                None
            };

            // Get output shape from metadata
            let metadata = self.tensor_metadata.read();
            let out_shape = metadata.get(&out_id).ok_or_else(|| {
                RullurError::Backend(format!("No metadata for buffer {:?}", out_id))
            })?;
            let (out_features, in_features) = if out_shape.dims.len() >= 2 {
                (
                    out_shape.dims[out_shape.dims.len() - 2],
                    out_shape.dims[out_shape.dims.len() - 1],
                )
            } else {
                return Err(RullurError::Backend("Expected 2D output shape".to_string()));
            };
            drop(metadata);

            let output = awq_ops::awq_dequantize(
                &qweight,
                scales.view(),
                zeros.as_ref().map(|z| z.view()),
                out_features,
                in_features,
                bits,
                group_size,
            )?;

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected AwqDequantize op".to_string(),
            ))
        }
    }

    /// Execute fused AWQ GEMM
    pub(super) fn execute_awq_gemm(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        if let MicroOpType::AwqGemm {
            m,
            n,
            bits,
            group_size,
            ..
        } = op.op_type
        {
            let input_id = buffers[&op.inputs[0]];
            let qweight_id = buffers[&op.inputs[1]];
            let scales_id = buffers[&op.inputs[2]];
            let out_id = buffers[&op.outputs[0]];

            // Get input tensor
            let input = self.get_tensor_f32(input_id)?;

            // Get quantized weights
            let qweight = self.allocator.get_buffer(qweight_id)?;

            // Get scales
            let scales = self.get_tensor_f32(scales_id)?;

            // Get zeros if provided
            let zeros = if op.inputs.len() > 3 {
                let zeros_id = buffers[&op.inputs[3]];
                Some(self.get_tensor_f32(zeros_id)?)
            } else {
                None
            };

            // Allocate output
            let mut output = Array2::zeros((m, n));

            awq_ops::awq_gemm(
                input.view(),
                &qweight,
                scales.view(),
                zeros.as_ref().map(|z| z.view()),
                output.view_mut(),
                bits,
                group_size,
            )?;

            self.set_tensor_f32(out_id, output)?;

            Ok(())
        } else {
            Err(RullurError::Backend("Expected AwqGemm op".to_string()))
        }
    }
}
