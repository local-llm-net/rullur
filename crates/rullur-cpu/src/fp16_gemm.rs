//! FP16 GEMM operations for mixed-precision inference
//!
//! This module provides half-precision (FP16) matrix multiplication with FP32 accumulation.
//! This is a common pattern in LLM inference:
//! - Weights stored in FP16 (50% memory savings)
//! - Activations in FP16 or FP32
//! - Accumulation in FP32 for numerical stability
//!
//! Supports:
//! - Scalar fallback (works everywhere)
//! - AVX2 + F16C SIMD (x86_64 with F16C support)

use half::f16;

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// FP16 GEMM configuration
#[derive(Debug, Clone, Copy)]
pub struct Fp16GemmConfig {
    /// Tile size for cache blocking
    pub tile_size: usize,
    /// Whether to use SIMD if available
    pub use_simd: bool,
}

impl Default for Fp16GemmConfig {
    fn default() -> Self {
        Self {
            tile_size: 64,
            use_simd: true,
        }
    }
}

/// FP16 GEMM: C = A @ B where A and B are FP16, C is FP32
///
/// This is the core operation for mixed-precision inference.
/// Weights are stored as FP16 to save memory, but we accumulate in FP32
/// for numerical stability.
///
/// # Arguments
/// * `a` - Left matrix in FP16 [M, K]
/// * `b` - Right matrix in FP16 [K, N]
/// * `c` - Output matrix in FP32 [M, N]
/// * `alpha` - Scaling factor for A @ B
/// * `beta` - Scaling factor for existing C
#[allow(clippy::too_many_arguments)]
pub fn gemm_fp16(
    a: &[f16],
    b: &[f16],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
) {
    assert_eq!(a.len(), m * k);
    assert_eq!(b.len(), k * n);
    assert_eq!(c.len(), m * n);

    // Dispatch to best available implementation
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            unsafe {
                gemm_fp16_avx2_f16c(a, b, c, m, n, k, alpha, beta);
            }
            return;
        }
    }

    // Scalar fallback
    gemm_fp16_scalar(a, b, c, m, n, k, alpha, beta);
}

/// Scalar FP16 GEMM fallback
#[allow(clippy::too_many_arguments)]
fn gemm_fp16_scalar(
    a: &[f16],
    b: &[f16],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
) {
    // Scale existing C by beta
    if beta == 0.0 {
        c.fill(0.0);
    } else if beta != 1.0 {
        for val in c.iter_mut() {
            *val *= beta;
        }
    }

    // Blocked GEMM for cache efficiency
    const BLOCK: usize = 32;

    for i_block in (0..m).step_by(BLOCK) {
        for j_block in (0..n).step_by(BLOCK) {
            for k_block in (0..k).step_by(BLOCK) {
                let i_end = (i_block + BLOCK).min(m);
                let j_end = (j_block + BLOCK).min(n);
                let k_end = (k_block + BLOCK).min(k);

                for i in i_block..i_end {
                    for j in j_block..j_end {
                        let mut acc = 0.0f32;
                        for l in k_block..k_end {
                            // Convert FP16 to FP32, multiply, accumulate
                            let a_val = a[i * k + l].to_f32();
                            let b_val = b[l * n + j].to_f32();
                            acc += a_val * b_val;
                        }
                        c[i * n + j] += alpha * acc;
                    }
                }
            }
        }
    }
}

/// AVX2 + F16C optimized FP16 GEMM
///
/// Uses F16C instructions (_mm256_cvtph_ps) for fast FP16->FP32 conversion,
/// FMA for fused multiply-add, and cache blocking for efficiency.
#[cfg(target_arch = "x86_64")]
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2", enable = "f16c", enable = "fma")]
unsafe fn gemm_fp16_avx2_f16c(
    a: &[f16],
    b: &[f16],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
) {
    // Scale existing C by beta
    if beta == 0.0 {
        c.fill(0.0);
    } else if beta != 1.0 {
        let beta_vec = _mm256_set1_ps(beta);
        let mut i = 0;
        while i + 8 <= c.len() {
            let val = _mm256_loadu_ps(c.as_ptr().add(i));
            let scaled = _mm256_mul_ps(val, beta_vec);
            _mm256_storeu_ps(c.as_mut_ptr().add(i), scaled);
            i += 8;
        }
        // Scalar tail
        while i < c.len() {
            c[i] *= beta;
            i += 1;
        }
    }

    let alpha_vec = _mm256_set1_ps(alpha);

    // Block sizes optimized for L1/L2 cache
    const M_BLOCK: usize = 32;
    const N_BLOCK: usize = 32;
    const K_BLOCK: usize = 64;

    for i_block in (0..m).step_by(M_BLOCK) {
        for j_block in (0..n).step_by(N_BLOCK) {
            for k_block in (0..k).step_by(K_BLOCK) {
                let i_end = (i_block + M_BLOCK).min(m);
                let j_end = (j_block + N_BLOCK).min(n);
                let k_end = (k_block + K_BLOCK).min(k);

                for i in i_block..i_end {
                    let mut j = j_block;

                    // Process 8 output columns at a time
                    while j + 8 <= j_end {
                        let mut acc = _mm256_setzero_ps();

                        // Process 8 K elements at a time
                        let mut l = k_block;
                        while l + 8 <= k_end {
                            // Load 8 elements from A row
                            // Note: f16 is 2 bytes, so we load 16 bytes = 8 f16 values
                            let a_ptr = a.as_ptr().add(i * k + l) as *const i16;
                            let a_i16 = _mm_loadu_si128(a_ptr as *const __m128i);
                            let _a_f32 = _mm256_cvtph_ps(a_i16);

                            // For each of the 8 k positions, accumulate B contributions
                            for kk in 0..8 {
                                if l + kk >= k_end {
                                    break;
                                }

                                // Get the a value for this k position
                                let a_val = a[i * k + l + kk].to_f32();
                                let a_broadcast = _mm256_set1_ps(a_val);

                                // Load 8 elements from B row at k=l+kk
                                let b_ptr = b.as_ptr().add((l + kk) * n + j) as *const i16;
                                let b_i16 = _mm_loadu_si128(b_ptr as *const __m128i);
                                let b_f32 = _mm256_cvtph_ps(b_i16);

                                // FMA: acc += a * b
                                acc = _mm256_fmadd_ps(a_broadcast, b_f32, acc);
                            }

                            l += 8;
                        }

                        // Handle remaining K elements
                        while l < k_end {
                            let a_val = a[i * k + l].to_f32();
                            let a_broadcast = _mm256_set1_ps(a_val);

                            let b_ptr = b.as_ptr().add(l * n + j) as *const i16;
                            let b_i16 = _mm_loadu_si128(b_ptr as *const __m128i);
                            let b_f32 = _mm256_cvtph_ps(b_i16);

                            acc = _mm256_fmadd_ps(a_broadcast, b_f32, acc);
                            l += 1;
                        }

                        // Scale by alpha and add to output
                        let scaled = _mm256_mul_ps(acc, alpha_vec);
                        let c_ptr = c.as_mut_ptr().add(i * n + j);
                        let existing = _mm256_loadu_ps(c_ptr);
                        let result = _mm256_add_ps(existing, scaled);
                        _mm256_storeu_ps(c_ptr, result);

                        j += 8;
                    }

                    // Handle remaining output columns
                    while j < j_end {
                        let mut acc = 0.0f32;
                        for l in k_block..k_end {
                            let a_val = a[i * k + l].to_f32();
                            let b_val = b[l * n + j].to_f32();
                            acc += a_val * b_val;
                        }
                        c[i * n + j] += alpha * acc;
                        j += 1;
                    }
                }
            }
        }
    }
}

/// Mixed precision GEMM: FP32 activation @ FP16 weight -> FP32
///
/// Common pattern for inference where:
/// - Activations are FP32 (from previous layer)
/// - Weights are stored as FP16 to save memory
/// - Output is FP32 for next layer
#[allow(clippy::too_many_arguments)]
pub fn gemm_fp32_fp16(
    a_f32: &[f32],
    b_fp16: &[f16],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
    beta: f32,
) {
    assert_eq!(a_f32.len(), m * k);
    assert_eq!(b_fp16.len(), k * n);
    assert_eq!(c.len(), m * n);

    // Scale existing C by beta
    if beta == 0.0 {
        c.fill(0.0);
    } else if beta != 1.0 {
        for val in c.iter_mut() {
            *val *= beta;
        }
    }

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("f16c")
            && is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("fma")
        {
            unsafe {
                gemm_fp32_fp16_avx2(a_f32, b_fp16, c, m, n, k, alpha);
            }
            return;
        }
    }

    // Scalar fallback
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for l in 0..k {
                let a_val = a_f32[i * k + l];
                let b_val = b_fp16[l * n + j].to_f32();
                acc += a_val * b_val;
            }
            c[i * n + j] += alpha * acc;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "f16c", enable = "fma")]
unsafe fn gemm_fp32_fp16_avx2(
    a: &[f32],
    b: &[f16],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
    alpha: f32,
) {
    let alpha_vec = _mm256_set1_ps(alpha);

    for i in 0..m {
        let mut j = 0;

        // Process 8 output columns at a time
        while j + 8 <= n {
            let mut acc = _mm256_setzero_ps();

            for l in 0..k {
                let a_val = a[i * k + l];
                let a_broadcast = _mm256_set1_ps(a_val);

                // Load 8 FP16 values and convert to FP32
                let b_ptr = b.as_ptr().add(l * n + j) as *const i16;
                let b_i16 = _mm_loadu_si128(b_ptr as *const __m128i);
                let b_f32 = _mm256_cvtph_ps(b_i16);

                acc = _mm256_fmadd_ps(a_broadcast, b_f32, acc);
            }

            // Scale and add to output
            let scaled = _mm256_mul_ps(acc, alpha_vec);
            let c_ptr = c.as_mut_ptr().add(i * n + j);
            let existing = _mm256_loadu_ps(c_ptr);
            let result = _mm256_add_ps(existing, scaled);
            _mm256_storeu_ps(c_ptr, result);

            j += 8;
        }

        // Handle remaining columns
        while j < n {
            let mut acc = 0.0f32;
            for l in 0..k {
                let a_val = a[i * k + l];
                let b_val = b[l * n + j].to_f32();
                acc += a_val * b_val;
            }
            c[i * n + j] += alpha * acc;
            j += 1;
        }
    }
}

/// Convert FP32 array to FP16
pub fn convert_f32_to_f16(src: &[f32]) -> Vec<f16> {
    src.iter().map(|&x| f16::from_f32(x)).collect()
}

/// Convert FP16 array to FP32
pub fn convert_f16_to_f32(src: &[f16]) -> Vec<f32> {
    src.iter().map(|x| x.to_f32()).collect()
}

/// Check if F16C is available on current CPU
pub fn has_f16c_support() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        is_x86_feature_detected!("f16c")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    #[test]
    fn test_gemm_fp16_basic() {
        let m = 4;
        let n = 3;
        let k = 5;

        // Create test matrices in FP32
        let a_f32: Vec<f32> = (0..m * k).map(|i| (i % 10) as f32 / 10.0).collect();
        let b_f32: Vec<f32> = (0..k * n).map(|i| ((i * 3) % 10) as f32 / 10.0).collect();

        // Convert to FP16
        let a_f16 = convert_f32_to_f16(&a_f32);
        let b_f16 = convert_f32_to_f16(&b_f32);

        // Compute reference in FP32
        let mut c_ref = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                for l in 0..k {
                    c_ref[i * n + j] += a_f32[i * k + l] * b_f32[l * n + j];
                }
            }
        }

        // Compute with FP16 GEMM
        let mut c_fp16 = vec![0.0f32; m * n];
        gemm_fp16(&a_f16, &b_f16, &mut c_fp16, m, n, k, 1.0, 0.0);

        // Compare (allow some error due to FP16 precision)
        for i in 0..m * n {
            assert_relative_eq!(c_fp16[i], c_ref[i], epsilon = 0.01, max_relative = 0.01);
        }
    }

    #[test]
    fn test_gemm_fp16_alpha_beta() {
        let m = 2;
        let n = 2;
        let k = 3;

        let a_f16 = convert_f32_to_f16(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let b_f16 = convert_f32_to_f16(&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0]);
        let mut c = vec![10.0, 20.0, 30.0, 40.0];

        gemm_fp16(&a_f16, &b_f16, &mut c, m, n, k, 2.0, 0.5);

        // Check that alpha and beta were applied
        // c = 2.0 * (A @ B) + 0.5 * c_original
        assert!(c[0] != 10.0); // Should have changed
    }

    #[test]
    fn test_gemm_fp32_fp16_mixed() {
        let m = 3;
        let n = 4;
        let k = 2;

        let a_f32: Vec<f32> = (0..m * k).map(|i| i as f32).collect();
        let b_f32: Vec<f32> = (0..k * n).map(|i| i as f32).collect();
        let b_f16 = convert_f32_to_f16(&b_f32);

        // Reference
        let mut c_ref = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                for l in 0..k {
                    c_ref[i * n + j] += a_f32[i * k + l] * b_f32[l * n + j];
                }
            }
        }

        // Mixed precision
        let mut c = vec![0.0f32; m * n];
        gemm_fp32_fp16(&a_f32, &b_f16, &mut c, m, n, k, 1.0, 0.0);

        // Compare
        for i in 0..m * n {
            assert_relative_eq!(c[i], c_ref[i], epsilon = 0.01, max_relative = 0.01);
        }
    }

    #[test]
    fn test_f16_conversion_roundtrip() {
        let values = vec![0.0, 1.0, -1.0, 0.5, 3.14159, 100.0, -50.5];

        let f16_values = convert_f32_to_f16(&values);
        let back_to_f32 = convert_f16_to_f32(&f16_values);

        for (orig, converted) in values.iter().zip(back_to_f32.iter()) {
            assert_relative_eq!(orig, converted, epsilon = 0.001, max_relative = 0.001);
        }
    }

    #[test]
    fn test_gemm_fp16_larger() {
        // Test with larger matrices to exercise SIMD paths
        let m = 64;
        let n = 64;
        let k = 64;

        let a_f32: Vec<f32> = (0..m * k).map(|i| ((i * 7) % 17) as f32 / 17.0).collect();
        let b_f32: Vec<f32> = (0..k * n).map(|i| ((i * 11) % 19) as f32 / 19.0).collect();

        let a_f16 = convert_f32_to_f16(&a_f32);
        let b_f16 = convert_f32_to_f16(&b_f32);

        // Reference
        let mut c_ref = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                for l in 0..k {
                    c_ref[i * n + j] += a_f32[i * k + l] * b_f32[l * n + j];
                }
            }
        }

        // FP16 GEMM
        let mut c = vec![0.0f32; m * n];
        gemm_fp16(&a_f16, &b_f16, &mut c, m, n, k, 1.0, 0.0);

        // Compare (allow slightly more error for accumulated operations)
        for i in 0..m * n {
            assert_relative_eq!(c[i], c_ref[i], epsilon = 0.05, max_relative = 0.02);
        }
    }

    #[test]
    fn test_has_f16c() {
        // Just verify the function runs without panicking
        let _has = has_f16c_support();
        println!("F16C support: {}", has_f16c_support());
    }
}
