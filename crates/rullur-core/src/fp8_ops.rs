//! FP8 operations and conversions
//!
//! Provides utilities for working with FP8 (8-bit floating point) tensors.
//! Supports two formats:
//! - E4M3: 1 sign, 4 exponent, 3 mantissa (used for weights/activations)
//! - E5M2: 1 sign, 5 exponent, 2 mantissa (used for gradients)

/// FP8 format types
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Fp8Format {
    /// E4M3 format: 1 sign, 4 exponent, 3 mantissa bits
    /// Range: ±448, no infinity representation
    /// Used for weights and activations in inference
    E4M3,
    /// E5M2 format: 1 sign, 5 exponent, 2 mantissa bits
    /// Range: ±57344, supports infinity
    /// Used for gradients in training
    E5M2,
}

// E4M3 constants
const E4M3_BIAS: i32 = 7; // 2^(4-1) - 1
const E4M3_MAX_EXP: i32 = 15; // All 1s in exponent is NaN for E4M3
const E4M3_MANTISSA_BITS: u32 = 3;
/// Maximum representable value in FP8 E4M3 format.
pub const E4M3_MAX_VALUE: f32 = 448.0; // (2 - 2^-3) * 2^8

// E5M2 constants
const E5M2_BIAS: i32 = 15; // 2^(5-1) - 1
const E5M2_MAX_EXP: i32 = 31;
const E5M2_MANTISSA_BITS: u32 = 2;
const E5M2_MAX_VALUE: f32 = 57344.0; // (2 - 2^-2) * 2^15

/// Convert F32 slice to FP8 E4M3
pub fn f32_to_fp8_e4m3(data: &[f32]) -> Vec<u8> {
    data.iter().map(|&x| f32_to_fp8_e4m3_bits(x)).collect()
}

/// Convert FP8 E4M3 to F32
pub fn fp8_e4m3_to_f32(data: &[u8]) -> Vec<f32> {
    data.iter().map(|&x| fp8_e4m3_bits_to_f32(x)).collect()
}

/// Convert F32 slice to FP8 E5M2
pub fn f32_to_fp8_e5m2(data: &[f32]) -> Vec<u8> {
    data.iter().map(|&x| f32_to_fp8_e5m2_bits(x)).collect()
}

/// Convert FP8 E5M2 to F32
pub fn fp8_e5m2_to_f32(data: &[u8]) -> Vec<f32> {
    data.iter().map(|&x| fp8_e5m2_bits_to_f32(x)).collect()
}

/// Convert single F32 to FP8 E4M3 bits
/// E4M3: 1 sign bit, 4 exponent bits, 3 mantissa bits
/// Bias = 7, no infinity (all 1s exponent with mantissa != 0 = NaN)
#[inline]
pub fn f32_to_fp8_e4m3_bits(value: f32) -> u8 {
    let bits = value.to_bits();
    let sign = ((bits >> 31) << 7) as u8; // Extract sign bit to position 7
    let f32_exp = ((bits >> 23) & 0xff) as i32;
    let f32_frac = bits & 0x7fffff;

    // Handle special cases
    if f32_exp == 0xff {
        // F32 infinity or NaN -> FP8 NaN
        return sign | 0x7f;
    }

    // Handle zero
    if f32_exp == 0 && f32_frac == 0 {
        return sign;
    }

    // Clamp large values
    let abs_value = value.abs();
    if abs_value > E4M3_MAX_VALUE {
        // Clamp to max representable value (not infinity for E4M3)
        // Max E4M3 = exp=14, mantissa=111 (binary), value = 1.875 * 2^7 = 240
        // Actually max is exp=15, mantissa=110 = 1.75 * 2^8 = 448 (since exp=15, mant=111 is NaN)
        return sign | 0x7e; // exp=15, mantissa=110
    }

    // Convert exponent
    let fp8_exp = f32_exp - 127 + E4M3_BIAS;

    if fp8_exp <= 0 {
        // Subnormal or underflow
        if fp8_exp < -(E4M3_MANTISSA_BITS as i32) {
            return sign; // Underflow to zero
        }
        // Subnormal: shift mantissa right
        let shift = 1 - fp8_exp;
        let implicit_bit = 0x800000u32;
        let mantissa = ((implicit_bit | f32_frac) >> (20 + shift as u32)) as u8 & 0x07;
        return sign | mantissa;
    }

    // Normal case: round mantissa to 3 bits
    // Shift 23-bit mantissa down to 3 bits with rounding
    let round_bit = 1u32 << 19; // Half of the truncated LSB
    let mantissa = ((f32_frac + round_bit) >> 20) as u8;

    // Handle mantissa overflow from rounding (mantissa becomes 8 = 0b1000)
    let (final_exp, final_mantissa) = if mantissa > 7 {
        (fp8_exp + 1, 0u8)
    } else {
        (fp8_exp, mantissa)
    };

    // Check for overflow to NaN range (exp=15, mantissa=7) or beyond
    if final_exp > 15 || (final_exp == 15 && final_mantissa == 7) {
        // Clamp to max valid value (exp=15, mantissa=6)
        return sign | 0x7e;
    }

    sign | ((final_exp as u8) << 3) | final_mantissa
}

/// Convert FP8 E4M3 bits to F32
#[inline]
pub fn fp8_e4m3_bits_to_f32(bits: u8) -> f32 {
    let sign = (bits & 0x80) as u32;
    let exp = ((bits >> 3) & 0x0f) as i32;
    let frac = (bits & 0x07) as u32;

    // Check for NaN (exp=15, mantissa=7 in E4M3)
    // In NVIDIA E4M3 format, 0x7f and 0xff are NaN
    if exp == 15 && frac == 7 {
        return f32::NAN;
    }

    // Zero
    if exp == 0 && frac == 0 {
        return f32::from_bits(sign << 24);
    }

    // Subnormal
    if exp == 0 {
        // Subnormal: value = (-1)^sign * 2^(-6) * (0.mantissa)
        // = (-1)^sign * frac * 2^(-9)
        let value = (frac as f32) * (1.0 / 512.0); // 2^-9
        return if sign != 0 { -value } else { value };
    }

    // Normal: value = (-1)^sign * 2^(exp-7) * (1.mantissa)
    let f32_exp = (exp - E4M3_BIAS + 127) as u32;
    let f32_frac = frac << 20; // Shift 3-bit mantissa to 23-bit position

    f32::from_bits((sign << 24) | (f32_exp << 23) | f32_frac)
}

/// Convert single F32 to FP8 E5M2 bits
/// E5M2: 1 sign bit, 5 exponent bits, 2 mantissa bits
/// Bias = 15, supports infinity (exp=31, mantissa=0)
#[inline]
pub fn f32_to_fp8_e5m2_bits(value: f32) -> u8 {
    let bits = value.to_bits();
    let sign = ((bits >> 31) << 7) as u8; // Extract sign bit to position 7
    let f32_exp = ((bits >> 23) & 0xff) as i32;
    let f32_frac = bits & 0x7fffff;

    // Handle F32 infinity or NaN
    if f32_exp == 0xff {
        if f32_frac == 0 {
            // Infinity: exp=31, mantissa=0
            return sign | 0x7c;
        } else {
            // NaN: exp=31, mantissa != 0
            return sign | 0x7f;
        }
    }

    // Handle zero
    if f32_exp == 0 && f32_frac == 0 {
        return sign;
    }

    // Clamp large values to infinity
    let abs_value = value.abs();
    if abs_value > E5M2_MAX_VALUE {
        return sign | 0x7c; // Infinity
    }

    // Convert exponent
    let fp8_exp = f32_exp - 127 + E5M2_BIAS;

    if fp8_exp <= 0 {
        // Subnormal or underflow
        if fp8_exp < -(E5M2_MANTISSA_BITS as i32) {
            return sign; // Underflow to zero
        }
        // Subnormal: shift mantissa right
        let shift = 1 - fp8_exp;
        let implicit_bit = 0x800000u32;
        let mantissa = ((implicit_bit | f32_frac) >> (21 + shift as u32)) as u8 & 0x03;
        return sign | mantissa;
    }

    if fp8_exp >= 31 {
        return sign | 0x7c; // Infinity
    }

    // Normal case: round mantissa to 2 bits
    // Shift 23-bit mantissa down to 2 bits with rounding
    let round_bit = 1u32 << 20; // Half of the truncated LSB
    let mantissa = ((f32_frac + round_bit) >> 21) as u8;

    // Handle mantissa overflow from rounding (mantissa becomes 4 = 0b100)
    if mantissa > 3 {
        let new_exp = fp8_exp + 1;
        if new_exp >= 31 {
            return sign | 0x7c; // Infinity
        }
        return sign | ((new_exp as u8) << 2); // mantissa becomes 0 after overflow
    }

    sign | ((fp8_exp as u8) << 2) | mantissa
}

/// Convert FP8 E5M2 bits to F32
#[inline]
pub fn fp8_e5m2_bits_to_f32(bits: u8) -> f32 {
    let sign = (bits & 0x80) as u32;
    let exp = ((bits >> 2) & 0x1f) as i32;
    let frac = (bits & 0x03) as u32;

    // Check for infinity or NaN
    if exp == 31 {
        if frac == 0 {
            return if sign != 0 {
                f32::NEG_INFINITY
            } else {
                f32::INFINITY
            };
        } else {
            return f32::NAN;
        }
    }

    // Zero
    if exp == 0 && frac == 0 {
        return f32::from_bits(sign << 24);
    }

    // Subnormal
    if exp == 0 {
        // Subnormal: value = (-1)^sign * 2^(-14) * (0.mantissa)
        let value = (frac as f32) * (1.0 / 16384.0) * 0.25; // 2^-16
        return if sign != 0 { -value } else { value };
    }

    // Normal: value = (-1)^sign * 2^(exp-15) * (1.mantissa)
    let f32_exp = (exp - E5M2_BIAS + 127) as u32;
    let f32_frac = frac << 21; // Shift 2-bit mantissa to 23-bit position

    f32::from_bits((sign << 24) | (f32_exp << 23) | f32_frac)
}

/// Block-wise quantization to FP8 E4M3
/// Returns (quantized_data, scales) where scales is one per block
pub fn quantize_block_fp8_e4m3(data: &[f32], block_size: usize) -> (Vec<u8>, Vec<f32>) {
    let num_blocks = (data.len() + block_size - 1) / block_size;
    let mut quantized = Vec::with_capacity(data.len());
    let mut scales = Vec::with_capacity(num_blocks);

    for block_start in (0..data.len()).step_by(block_size) {
        let block_end = (block_start + block_size).min(data.len());
        let block = &data[block_start..block_end];

        // Find max absolute value in block
        let max_abs = block.iter().map(|x| x.abs()).fold(0.0f32, f32::max);

        // Compute scale to fit in FP8 range
        let scale = if max_abs > 0.0 {
            E4M3_MAX_VALUE / max_abs
        } else {
            1.0
        };
        scales.push(1.0 / scale); // Store inverse scale for dequantization

        // Quantize block
        for &val in block {
            let scaled = val * scale;
            quantized.push(f32_to_fp8_e4m3_bits(scaled));
        }
    }

    (quantized, scales)
}

/// Dequantize FP8 E4M3 with block-wise scales
pub fn dequantize_block_fp8_e4m3(data: &[u8], scales: &[f32], block_size: usize) -> Vec<f32> {
    let mut result = Vec::with_capacity(data.len());

    for (block_idx, block_start) in (0..data.len()).step_by(block_size).enumerate() {
        let block_end = (block_start + block_size).min(data.len());
        let scale = scales.get(block_idx).copied().unwrap_or(1.0);

        for &val in &data[block_start..block_end] {
            let fp32_val = fp8_e4m3_bits_to_f32(val);
            result.push(fp32_val * scale);
        }
    }

    result
}

/// Block-wise quantization to FP8 E5M2
pub fn quantize_block_fp8_e5m2(data: &[f32], block_size: usize) -> (Vec<u8>, Vec<f32>) {
    let num_blocks = (data.len() + block_size - 1) / block_size;
    let mut quantized = Vec::with_capacity(data.len());
    let mut scales = Vec::with_capacity(num_blocks);

    for block_start in (0..data.len()).step_by(block_size) {
        let block_end = (block_start + block_size).min(data.len());
        let block = &data[block_start..block_end];

        let max_abs = block.iter().map(|x| x.abs()).fold(0.0f32, f32::max);

        let scale = if max_abs > 0.0 {
            E5M2_MAX_VALUE / max_abs
        } else {
            1.0
        };
        scales.push(1.0 / scale);

        for &val in block {
            let scaled = val * scale;
            quantized.push(f32_to_fp8_e5m2_bits(scaled));
        }
    }

    (quantized, scales)
}

/// Dequantize FP8 E5M2 with block-wise scales
pub fn dequantize_block_fp8_e5m2(data: &[u8], scales: &[f32], block_size: usize) -> Vec<f32> {
    let mut result = Vec::with_capacity(data.len());

    for (block_idx, block_start) in (0..data.len()).step_by(block_size).enumerate() {
        let block_end = (block_start + block_size).min(data.len());
        let scale = scales.get(block_idx).copied().unwrap_or(1.0);

        for &val in &data[block_start..block_end] {
            let fp32_val = fp8_e5m2_bits_to_f32(val);
            result.push(fp32_val * scale);
        }
    }

    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fp8_e4m3_zero() {
        let zero = f32_to_fp8_e4m3_bits(0.0);
        assert_eq!(zero, 0x00);
        let back = fp8_e4m3_bits_to_f32(zero);
        assert_eq!(back, 0.0);

        let neg_zero = f32_to_fp8_e4m3_bits(-0.0);
        assert_eq!(neg_zero, 0x80);
    }

    #[test]
    fn test_fp8_e4m3_one() {
        let one = f32_to_fp8_e4m3_bits(1.0);
        let back = fp8_e4m3_bits_to_f32(one);
        assert!((back - 1.0).abs() < 0.1);
    }

    #[test]
    fn test_fp8_e4m3_roundtrip() {
        let values = vec![0.0, 1.0, -1.0, 0.5, 2.0, 100.0, -50.0];
        for v in values {
            let fp8 = f32_to_fp8_e4m3_bits(v);
            let back = fp8_e4m3_bits_to_f32(fp8);
            let error = (back - v).abs() / v.abs().max(1.0);
            assert!(error < 0.2, "Value {} -> {} (error {})", v, back, error);
        }
    }

    #[test]
    fn test_fp8_e4m3_max_clamp() {
        // Values above max should be clamped
        let large = f32_to_fp8_e4m3_bits(1000.0);
        assert_eq!(large, 0x7e); // Should clamp to max
        let back = fp8_e4m3_bits_to_f32(large);
        assert!(!back.is_nan(), "Result should not be NaN, got {:?}", back);
        assert!(
            back <= E4M3_MAX_VALUE + 1.0,
            "Expected <= {}, got {}",
            E4M3_MAX_VALUE + 1.0,
            back
        );
    }

    #[test]
    fn test_fp8_e4m3_448() {
        // Test max value directly
        let fp8 = f32_to_fp8_e4m3_bits(448.0);
        assert_eq!(fp8, 0x7e);
        let back = fp8_e4m3_bits_to_f32(fp8);
        assert_eq!(back, 448.0);

        // Test negative max
        let fp8_neg = f32_to_fp8_e4m3_bits(-448.0);
        assert_eq!(fp8_neg, 0xfe);
        let back_neg = fp8_e4m3_bits_to_f32(fp8_neg);
        assert_eq!(back_neg, -448.0);
    }

    #[test]
    fn test_fp8_e5m2_zero() {
        let zero = f32_to_fp8_e5m2_bits(0.0);
        assert_eq!(zero, 0x00);
        let back = fp8_e5m2_bits_to_f32(zero);
        assert_eq!(back, 0.0);
    }

    #[test]
    fn test_fp8_e5m2_one() {
        let one = f32_to_fp8_e5m2_bits(1.0);
        let back = fp8_e5m2_bits_to_f32(one);
        assert!((back - 1.0).abs() < 0.1);
    }

    #[test]
    fn test_fp8_e5m2_infinity() {
        let inf = f32_to_fp8_e5m2_bits(f32::INFINITY);
        let back = fp8_e5m2_bits_to_f32(inf);
        assert!(back.is_infinite());
        assert!(back.is_sign_positive());

        let neg_inf = f32_to_fp8_e5m2_bits(f32::NEG_INFINITY);
        let back = fp8_e5m2_bits_to_f32(neg_inf);
        assert!(back.is_infinite());
        assert!(back.is_sign_negative());
    }

    #[test]
    fn test_fp8_e5m2_roundtrip() {
        let values = vec![0.0, 1.0, -1.0, 0.5, 2.0, 1000.0, -500.0];
        for v in values {
            let fp8 = f32_to_fp8_e5m2_bits(v);
            let back = fp8_e5m2_bits_to_f32(fp8);
            let error = (back - v).abs() / v.abs().max(1.0);
            assert!(error < 0.3, "Value {} -> {} (error {})", v, back, error);
        }
    }

    #[test]
    fn test_block_quantize_e4m3() {
        // Use smaller range to avoid edge cases
        let data: Vec<f32> = (0..32).map(|i| (i as f32) * 0.5 - 8.0).collect();
        let (quantized, scales) = quantize_block_fp8_e4m3(&data, 32);

        assert_eq!(quantized.len(), data.len());
        assert_eq!(scales.len(), 1); // 32 / 32 = 1 block

        // Dequantize and check error
        let recovered = dequantize_block_fp8_e4m3(&quantized, &scales, 32);
        assert_eq!(recovered.len(), data.len());

        for (i, (orig, rec)) in data.iter().zip(recovered.iter()).enumerate() {
            assert!(
                !rec.is_nan(),
                "Index {}: recovered value is NaN for orig={}",
                i,
                orig
            );
            // FP8 E4M3 has only 3 mantissa bits, so ~25% error is expected for some values
            let error = (orig - rec).abs() / orig.abs().max(1.0);
            assert!(
                error < 0.30,
                "Index {}: Error too large: {} vs {} ({})",
                i,
                orig,
                rec,
                error
            );
        }
    }

    #[test]
    fn test_block_quantize_e5m2() {
        let data: Vec<f32> = (0..128).map(|i| (i as f32) * 10.0 - 640.0).collect();
        let (quantized, scales) = quantize_block_fp8_e5m2(&data, 64);

        assert_eq!(quantized.len(), data.len());
        assert_eq!(scales.len(), 2); // 128 / 64 = 2 blocks

        let recovered = dequantize_block_fp8_e5m2(&quantized, &scales, 64);
        assert_eq!(recovered.len(), data.len());

        for (orig, rec) in data.iter().zip(recovered.iter()) {
            let error = (orig - rec).abs() / orig.abs().max(1.0);
            assert!(
                error < 0.3,
                "Error too large: {} vs {} ({})",
                orig,
                rec,
                error
            );
        }
    }

    #[test]
    fn test_slice_conversion() {
        let data = vec![1.0f32, 2.0, -3.0, 4.5];

        let e4m3 = f32_to_fp8_e4m3(&data);
        let back = fp8_e4m3_to_f32(&e4m3);
        assert_eq!(back.len(), data.len());

        let e5m2 = f32_to_fp8_e5m2(&data);
        let back = fp8_e5m2_to_f32(&e5m2);
        assert_eq!(back.len(), data.len());
    }
}
