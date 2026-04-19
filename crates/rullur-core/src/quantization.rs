//! Quantization support for efficient inference

use crate::{DataType, Result, RullurError};
use serde::{Deserialize, Serialize};

/// Quantization parameters for a tensor
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct QuantizationParams {
    /// Scale factor for dequantization
    pub scale: f32,

    /// Zero point for asymmetric quantization
    pub zero_point: i32,

    /// Target quantized data type
    pub dtype: DataType,

    /// Quantization strategy used
    pub strategy: QuantizationStrategy,
}

/// Quantization strategies
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum QuantizationStrategy {
    /// Per-tensor quantization (single scale/zero-point)
    PerTensor,

    /// Per-channel quantization (scale/zero-point per output channel)
    PerChannel,

    /// Group-wise quantization (e.g., for GPTQ)
    GroupWise {
        /// Number of elements per quantization group
        group_size: usize,
    },

    /// Dynamic quantization (computed at runtime)
    Dynamic,
}

impl QuantizationParams {
    /// Create symmetric quantization parameters (zero_point = 0)
    pub fn symmetric(scale: f32, dtype: DataType) -> Self {
        Self {
            scale,
            zero_point: 0,
            dtype,
            strategy: QuantizationStrategy::PerTensor,
        }
    }

    /// Create asymmetric quantization parameters
    pub fn asymmetric(scale: f32, zero_point: i32, dtype: DataType) -> Self {
        Self {
            scale,
            zero_point,
            dtype,
            strategy: QuantizationStrategy::PerTensor,
        }
    }

    /// Compute quantization parameters from min/max values
    pub fn from_range(min: f32, max: f32, dtype: DataType) -> Result<Self> {
        let (qmin, qmax) = dtype.quantization_range()?;

        // Symmetric quantization if min/max are symmetric around zero
        if min.abs() == max.abs() {
            let scale = max / (qmax as f32);
            return Ok(Self::symmetric(scale, dtype));
        }

        // Asymmetric quantization
        let scale = (max - min) / ((qmax - qmin) as f32);
        let zero_point = qmin - (min / scale).round() as i32;

        Ok(Self::asymmetric(scale, zero_point, dtype))
    }

    /// Create per-channel quantization parameters
    pub fn per_channel(scales: Vec<f32>, zero_points: Vec<i32>, dtype: DataType) -> Self {
        // For now, use first channel's params (will extend later)
        Self {
            scale: scales[0],
            zero_point: zero_points[0],
            dtype,
            strategy: QuantizationStrategy::PerChannel,
        }
    }
}

impl DataType {
    /// Get the quantization range for a data type
    pub fn quantization_range(&self) -> Result<(i32, i32)> {
        match self {
            DataType::INT8 => Ok((-128, 127)),
            DataType::INT4 => Ok((-8, 7)),
            DataType::NF4 => Ok((-7, 7)),
            DataType::TQ4 => Ok((0, 15)),
            DataType::TQ3 => Ok((0, 7)), // NormalFloat uses special mapping
            _ => Err(RullurError::Backend(format!(
                "Data type {:?} is not a quantized integer type",
                self
            ))),
        }
    }
}

/// Quantize floating point values to integers
pub fn quantize_tensor(input: &[f32], params: &QuantizationParams) -> Result<Vec<i8>> {
    let (qmin, qmax) = params.dtype.quantization_range()?;

    let mut output = Vec::with_capacity(input.len());

    for &value in input {
        let quantized = ((value / params.scale) + params.zero_point as f32)
            .round()
            .clamp(qmin as f32, qmax as f32) as i8;
        output.push(quantized);
    }

    Ok(output)
}

/// Dequantize integers back to floating point
pub fn dequantize_tensor(input: &[i8], params: &QuantizationParams) -> Vec<f32> {
    input
        .iter()
        .map(|&q| (q as f32 - params.zero_point as f32) * params.scale)
        .collect()
}

/// Quantize to INT4 with packing (2 values per byte)
pub fn quantize_to_int4_packed(input: &[f32], params: &QuantizationParams) -> Result<Vec<u8>> {
    if params.dtype != DataType::INT4 {
        return Err(RullurError::Backend(
            "INT4 packing requires INT4 data type".to_string(),
        ));
    }

    let quantized = quantize_tensor(input, params)?;

    // Pack two 4-bit values into one byte
    let mut packed = Vec::with_capacity((quantized.len() + 1) / 2);

    for chunk in quantized.chunks(2) {
        let low = (chunk[0] & 0x0F) as u8;
        let high = if chunk.len() > 1 {
            ((chunk[1] & 0x0F) as u8) << 4
        } else {
            0
        };
        packed.push(high | low);
    }

    Ok(packed)
}

/// Unpack INT4 values from packed representation
pub fn unpack_int4(packed: &[u8]) -> Vec<i8> {
    let mut unpacked = Vec::with_capacity(packed.len() * 2);

    for &byte in packed {
        // Low 4 bits
        let low = ((byte & 0x0F) as i8) - if byte & 0x08 != 0 { 16 } else { 0 };
        unpacked.push(low);

        // High 4 bits
        let high = ((byte >> 4) as i8) - if byte & 0x80 != 0 { 16 } else { 0 };
        unpacked.push(high);
    }

    unpacked
}

/// NormalFloat 4-bit quantization (better than uniform INT4)
/// Maps to optimal quantile values for normal distribution
pub fn quantize_to_nf4(input: &[f32], scale: f32) -> Vec<u8> {
    // NF4 quantile values (optimized for normal distribution)
    const NF4_VALUES: [f32; 16] = [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ];

    let mut output = Vec::with_capacity((input.len() + 1) / 2);

    for chunk in input.chunks(2) {
        let q1 = quantize_to_nf4_single(chunk[0] / scale);
        let q2 = if chunk.len() > 1 {
            quantize_to_nf4_single(chunk[1] / scale)
        } else {
            0
        };
        output.push((q2 << 4) | q1);
    }

    output
}

fn quantize_to_nf4_single(value: f32) -> u8 {
    const NF4_VALUES: [f32; 16] = [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ];

    // Find closest NF4 value
    let mut best_idx = 0;
    let mut best_dist = (value - NF4_VALUES[0]).abs();

    for (i, &nf4_val) in NF4_VALUES.iter().enumerate().skip(1) {
        let dist = (value - nf4_val).abs();
        if dist < best_dist {
            best_dist = dist;
            best_idx = i;
        }
    }

    best_idx as u8
}

/// Dequantize NF4 values
pub fn dequantize_nf4(packed: &[u8], scale: f32) -> Vec<f32> {
    const NF4_VALUES: [f32; 16] = [
        -1.0,
        -0.6961928009986877,
        -0.5250730514526367,
        -0.39491748809814453,
        -0.28444138169288635,
        -0.18477343022823334,
        -0.09105003625154495,
        0.0,
        0.07958029955625534,
        0.16093020141124725,
        0.24611230194568634,
        0.33791524171829224,
        0.44070982933044434,
        0.5626170039176941,
        0.7229568362236023,
        1.0,
    ];

    let mut output = Vec::with_capacity(packed.len() * 2);

    for &byte in packed {
        let idx1 = (byte & 0x0F) as usize;
        let idx2 = (byte >> 4) as usize;

        output.push(NF4_VALUES[idx1] * scale);
        output.push(NF4_VALUES[idx2] * scale);
    }

    output
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantization_range() {
        assert_eq!(DataType::INT8.quantization_range().unwrap(), (-128, 127));
        assert_eq!(DataType::INT4.quantization_range().unwrap(), (-8, 7));
    }

    #[test]
    fn test_symmetric_quantization() {
        let params = QuantizationParams::symmetric(0.1, DataType::INT8);
        let input = vec![0.0, 1.0, -1.0, 5.0, -5.0];

        let quantized = quantize_tensor(&input, &params).unwrap();
        let dequantized = dequantize_tensor(&quantized, &params);

        // Check roundtrip with some tolerance
        for (orig, deq) in input.iter().zip(dequantized.iter()) {
            assert!((orig - deq).abs() < 0.15);
        }
    }

    #[test]
    fn test_from_range() {
        let params = QuantizationParams::from_range(-10.0, 10.0, DataType::INT8).unwrap();
        assert!(params.scale > 0.0);

        // Test symmetric range
        let symmetric = QuantizationParams::from_range(-5.0, 5.0, DataType::INT8).unwrap();
        assert_eq!(symmetric.zero_point, 0);
    }

    #[test]
    fn test_int4_packing() {
        let params = QuantizationParams::symmetric(0.5, DataType::INT4);
        let input = vec![0.0, 1.0, -1.0, 2.0];

        let packed = quantize_to_int4_packed(&input, &params).unwrap();
        assert_eq!(packed.len(), 2); // 4 values = 2 bytes

        let unpacked = unpack_int4(&packed);
        assert_eq!(unpacked.len(), 4);
    }

    #[test]
    fn test_nf4_quantization() {
        let input = vec![0.0, 0.5, -0.5, 1.0, -1.0, 0.25];
        let scale = 1.0;

        let quantized = quantize_to_nf4(&input, scale);
        let dequantized = dequantize_nf4(&quantized, scale);

        // Check approximate reconstruction
        for (i, (&orig, &deq)) in input.iter().zip(dequantized.iter()).enumerate() {
            if i < input.len() {
                assert!(
                    (orig - deq).abs() < 0.3,
                    "i={}, orig={}, deq={}",
                    i,
                    orig,
                    deq
                );
            }
        }
    }
}
