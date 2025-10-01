//! FP16 operations and conversions
//!
//! Provides utilities for working with FP16 (half precision) tensors

use crate::{DataType, Result, RullurError};

/// Convert F32 slice to F16 (stored as u16)
pub fn f32_to_f16(data: &[f32]) -> Vec<u16> {
    data.iter().map(|&x| f32_to_f16_bits(x)).collect()
}

/// Convert F16 (stored as u16) to F32
pub fn f16_to_f32(data: &[u16]) -> Vec<f32> {
    data.iter().map(|&x| f16_bits_to_f32(x)).collect()
}

/// Convert single F32 to F16 bits
#[inline]
pub fn f32_to_f16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    let sign = (bits >> 16) & 0x8000;
    let exp = ((bits >> 23) & 0xff) as i32;
    let frac = bits & 0x7fffff;

    // Handle special cases
    if exp == 0xff {
        // Infinity or NaN
        return (sign | 0x7c00 | (if frac != 0 { 0x0200 } else { 0 })) as u16;
    }

    if exp == 0 {
        // Zero or denormal
        return sign as u16;
    }

    // Normalized number
    let new_exp = exp - 127 + 15;

    if new_exp <= 0 {
        // Underflow to zero
        return sign as u16;
    }

    if new_exp >= 31 {
        // Overflow to infinity
        return (sign | 0x7c00) as u16;
    }

    // Normal case
    let new_frac = frac >> 13;
    ((sign | ((new_exp as u32) << 10) | new_frac) as u16)
}

/// Convert F16 bits to F32
#[inline]
pub fn f16_bits_to_f32(bits: u16) -> f32 {
    let sign = (bits & 0x8000) as u32;
    let exp = ((bits >> 10) & 0x1f) as u32;
    let frac = (bits & 0x3ff) as u32;

    // Handle special cases
    if exp == 0 {
        // Zero or denormal
        if frac == 0 {
            return f32::from_bits(sign << 16);
        }
        // Denormal - convert to normal in F32
        let mut e = 0u32;
        let mut f = frac;
        while (f & 0x400) == 0 {
            f <<= 1;
            e += 1;
        }
        f &= 0x3ff;
        let new_exp = 127 - 15 - e + 1;
        return f32::from_bits((sign << 16) | (new_exp << 23) | (f << 13));
    }

    if exp == 31 {
        // Infinity or NaN
        return f32::from_bits((sign << 16) | 0x7f800000 | (frac << 13));
    }

    // Normal case
    let new_exp = exp + 127 - 15;
    f32::from_bits((sign << 16) | (new_exp << 23) | (frac << 13))
}

/// Convert F32 slice to BF16 (stored as u16)
pub fn f32_to_bf16(data: &[f32]) -> Vec<u16> {
    data.iter().map(|&x| f32_to_bf16_bits(x)).collect()
}

/// Convert BF16 (stored as u16) to F32
pub fn bf16_to_f32(data: &[u16]) -> Vec<f32> {
    data.iter().map(|&x| bf16_bits_to_f32(x)).collect()
}

/// Convert single F32 to BF16 bits (simple truncation)
#[inline]
pub fn f32_to_bf16_bits(value: f32) -> u16 {
    let bits = value.to_bits();
    // BF16 is just the top 16 bits of F32
    // Simple truncation with rounding
    let rounding_bias = 0x00007fff + ((bits >> 16) & 1);
    ((bits + rounding_bias) >> 16) as u16
}

/// Convert BF16 bits to F32
#[inline]
pub fn bf16_bits_to_f32(bits: u16) -> f32 {
    // BF16 is just the top 16 bits of F32
    f32::from_bits((bits as u32) << 16)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_f32_to_f16_conversion() {
        let values = vec![0.0, 1.0, -1.0, 0.5, 65504.0]; // 65504 is max FP16
        let fp16 = f32_to_f16(&values);
        let recovered = f16_to_f32(&fp16);

        for (orig, recov) in values.iter().zip(recovered.iter()) {
            assert_relative_eq!(orig, recov, epsilon = 0.001);
        }
    }

    #[test]
    fn test_f32_to_bf16_conversion() {
        let values = vec![0.0, 1.0, -1.0, 0.5, 100.0];
        let bf16 = f32_to_bf16(&values);
        let recovered = bf16_to_f32(&bf16);

        for (orig, recov) in values.iter().zip(recovered.iter()) {
            assert_relative_eq!(orig, recov, epsilon = 0.01);
        }
    }

    #[test]
    fn test_special_values() {
        // Test infinity
        let inf = f32::INFINITY;
        let fp16 = f32_to_f16_bits(inf);
        let back = f16_bits_to_f32(fp16);
        assert!(back.is_infinite());

        // Test zero
        let zero = 0.0f32;
        let fp16 = f32_to_f16_bits(zero);
        let back = f16_bits_to_f32(fp16);
        assert_eq!(back, 0.0);
    }
}
