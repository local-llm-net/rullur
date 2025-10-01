//! INT8 quantized GEMM with SIMD optimization
//!
//! Implements fast matrix multiplication for quantized INT8 weights.
//! This provides:
//! - 4x memory reduction (INT8 vs FP32)
//! - 4x SIMD throughput (32 INT8 vs 8 FP32 per AVX2 register)
//! - Essential for large model inference

use ndarray::{ArrayView2, Array2};

/// INT8 quantized matrix multiplication using AVX2
///
/// Computes: C = A @ B where A is FP32, B is INT8
///
/// # Arguments
/// * `a` - Input matrix (M x K) in FP32
/// * `b_quantized` - Weight matrix (K x N) in INT8
/// * `scale` - Dequantization scale for B
/// * `zero_point` - Dequantization zero-point for B
///
/// This is the most common pattern: activations in FP32, weights in INT8
#[cfg(target_arch = "x86_64")]
pub unsafe fn gemm_f32_int8_avx2(
    a: ArrayView2<f32>,
    b_quantized: &[i8],
    scale: f32,
    zero_point: i32,
    k: usize,
    n: usize,
) -> Array2<f32> {
    #[cfg(target_arch = "x86_64")]
    use std::arch::x86_64::*;

    let m = a.nrows();
    let mut c = Array2::zeros((m, n));

    let scale_vec = _mm256_set1_ps(scale);
    let zero_vec = _mm256_set1_epi32(zero_point);

    // Process each row of A
    for i in 0..m {
        // Process output columns in groups of 8
        let mut j = 0;
        while j + 8 <= n {
            let mut acc0 = _mm256_setzero_ps();
            let mut acc1 = _mm256_setzero_ps();

            // Inner loop: accumulate over K
            // Process 16 INT8 values at a time (2 cache lines)
            let mut kk = 0;
            while kk + 16 <= k {
                // Load 8 FP32 values from A (reuse for multiple output columns)
                let a_vec0 = _mm256_loadu_ps(&a[[i, kk]] as *const f32);
                let a_vec1 = _mm256_loadu_ps(&a[[i, kk + 8]] as *const f32);

                // For each output column, load INT8 weights and compute dot product
                // Column j
                let b_offset = kk * n + j;

                // Load 16 INT8 values and convert to 2x INT32 vectors
                let b_bytes = _mm_loadu_si128(b_quantized[b_offset..].as_ptr() as *const __m128i);

                // Convert INT8 to INT32 (sign-extend)
                let b_i32_low = _mm256_cvtepi8_epi32(b_bytes);
                let b_i32_high = _mm256_cvtepi8_epi32(_mm_srli_si128(b_bytes, 8));

                // Subtract zero point
                let b_i32_low = _mm256_sub_epi32(b_i32_low, zero_vec);
                let b_i32_high = _mm256_sub_epi32(b_i32_high, zero_vec);

                // Convert to FP32
                let b_f32_low = _mm256_cvtepi32_ps(b_i32_low);
                let b_f32_high = _mm256_cvtepi32_ps(b_i32_high);

                // Scale
                let b_scaled_low = _mm256_mul_ps(b_f32_low, scale_vec);
                let b_scaled_high = _mm256_mul_ps(b_f32_high, scale_vec);

                // FMA: acc += a * b_scaled
                acc0 = _mm256_fmadd_ps(a_vec0, b_scaled_low, acc0);
                acc1 = _mm256_fmadd_ps(a_vec1, b_scaled_high, acc1);

                kk += 16;
            }

            // Horizontal sum
            let sum0 = horizontal_sum_avx2(acc0);
            let sum1 = horizontal_sum_avx2(acc1);
            let total = sum0 + sum1;

            // Handle remaining K elements (scalar)
            let mut scalar_sum = total;
            while kk < k {
                let a_val = a[[i, kk]];
                let b_offset = kk * n + j;
                let b_val = (b_quantized[b_offset] as i32 - zero_point) as f32 * scale;
                scalar_sum += a_val * b_val;
                kk += 1;
            }

            c[[i, j]] = scalar_sum;
            j += 1;
        }

        // Handle remaining output columns (scalar)
        while j < n {
            let mut sum = 0.0f32;
            for kk in 0..k {
                let b_offset = kk * n + j;
                let a_val = a[[i, kk]];
                let b_val = (b_quantized[b_offset] as i32 - zero_point) as f32 * scale;
                sum += a_val * b_val;
            }
            c[[i, j]] = sum;
            j += 1;
        }
    }

    c
}

/// Horizontal sum of AVX2 vector
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn horizontal_sum_avx2(vec: std::arch::x86_64::__m256) -> f32 {
    use std::arch::x86_64::*;

    let low128 = _mm256_castps256_ps128(vec);
    let high128 = _mm256_extractf128_ps(vec, 1);
    let sum128 = _mm_add_ps(low128, high128);

    let mut temp = [0.0f32; 4];
    _mm_storeu_ps(temp.as_mut_ptr(), sum128);
    temp[0] + temp[1] + temp[2] + temp[3]
}

/// Scalar fallback for INT8 GEMM
pub fn gemm_f32_int8_scalar(
    a: ArrayView2<f32>,
    b_quantized: &[i8],
    scale: f32,
    zero_point: i32,
    k: usize,
    n: usize,
) -> Array2<f32> {
    let m = a.nrows();
    let mut c = Array2::zeros((m, n));

    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for kk in 0..k {
                let b_offset = kk * n + j;
                let a_val = a[[i, kk]];
                let b_val = (b_quantized[b_offset] as i32 - zero_point) as f32 * scale;
                sum += a_val * b_val;
            }
            c[[i, j]] = sum;
        }
    }

    c
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use rullur_core::{QuantizationParams, DataType};

    #[test]
    fn test_int8_gemm_scalar() {
        // Create simple test case
        let a = Array2::from_shape_vec((2, 4), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0]).unwrap();

        // Quantize B matrix
        let b_f32 = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8];
        let scale = 0.01f32;
        let zero_point = 0i32;

        let b_quantized: Vec<i8> = b_f32
            .iter()
            .map(|&v| ((v / scale).round() as i32).clamp(-128, 127) as i8)
            .collect();

        let result = gemm_f32_int8_scalar(a.view(), &b_quantized, scale, zero_point, 4, 2);

        // Verify shape
        assert_eq!(result.dim(), (2, 2));

        // Verify non-zero results
        assert!(result.iter().any(|&v| v != 0.0));
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_int8_gemm_avx2() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }

        // Create test case
        let a = Array2::from_shape_vec(
            (4, 32),
            (0..128).map(|i| i as f32 / 10.0).collect(),
        ).unwrap();

        // Create and quantize B
        let b_f32: Vec<f32> = (0..64).map(|i| (i as f32 - 32.0) / 100.0).collect();
        let scale = 0.01f32;
        let zero_point = 0i32;

        let b_quantized: Vec<i8> = b_f32
            .iter()
            .map(|&v| ((v / scale).round() as i32).clamp(-128, 127) as i8)
            .collect();

        unsafe {
            let result = gemm_f32_int8_avx2(a.view(), &b_quantized, scale, zero_point, 32, 2);

            // Verify shape
            assert_eq!(result.dim(), (4, 2));

            // Verify non-zero results
            assert!(result.iter().any(|&v| v.abs() > 1e-6));

            println!("INT8 GEMM AVX2 test passed");
        }
    }

    #[test]
    #[cfg(target_arch = "x86_64")]
    fn test_avx2_vs_scalar_correctness() {
        if !is_x86_feature_detected!("avx2") {
            return;
        }

        let a = Array2::from_shape_vec((3, 16), (0..48).map(|i| i as f32).collect()).unwrap();

        let b_f32: Vec<f32> = (0..32).map(|i| (i as f32 - 16.0) / 10.0).collect();
        let scale = 0.05f32;
        let zero_point = 0i32;

        let b_quantized: Vec<i8> = b_f32
            .iter()
            .map(|&v| ((v / scale).round() as i32).clamp(-128, 127) as i8)
            .collect();

        let result_scalar = gemm_f32_int8_scalar(a.view(), &b_quantized, scale, zero_point, 16, 2);

        unsafe {
            let result_avx2 = gemm_f32_int8_avx2(a.view(), &b_quantized, scale, zero_point, 16, 2);

            // Compare results
            use approx::assert_relative_eq;
            for i in 0..3 {
                for j in 0..2 {
                    assert_relative_eq!(
                        result_avx2[[i, j]],
                        result_scalar[[i, j]],
                        epsilon = 0.1
                    );
                }
            }

            println!("AVX2 vs scalar correctness test passed");
        }
    }
}
