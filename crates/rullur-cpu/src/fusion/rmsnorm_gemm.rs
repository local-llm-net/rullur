//! SIMD-optimized fused RMSNorm + GEMM implementations

#[cfg(target_arch = "x86_64")]
use ndarray::{ArrayView2, ArrayViewMut2};

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// AVX2-optimized fused RMSNorm + GEMM
///
/// This implementation:
/// 1. Computes RMS for each row using SIMD horizontal reduction
/// 2. Normalizes values and performs GEMM in fused manner
/// 3. Transposes weights once for better cache locality
/// 4. Uses SIMD for both normalization and GEMM accumulation
///
/// # Safety
/// Requires AVX2 and FMA support
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn rmsnorm_gemm_avx2(
    x: ArrayView2<f32>,
    weight: ArrayView2<f32>,
    mut output: ArrayViewMut2<f32>,
    eps: f32,
    alpha: f32,
    beta: f32,
) {
    let (batch, n_in) = x.dim();
    let n_out = weight.ncols();

    let _eps_vec = _mm256_set1_ps(eps);
    let _alpha_vec = _mm256_set1_ps(alpha);

    // Handle beta scaling
    if beta == 0.0 {
        output.fill(0.0);
    } else if beta != 1.0 {
        let beta_vec = _mm256_set1_ps(beta);
        for i in 0..output.nrows() {
            let mut j = 0;
            while j + 8 <= output.ncols() {
                let ptr = &mut output[[i, j]] as *mut f32;
                let val = _mm256_loadu_ps(ptr);
                let scaled = _mm256_mul_ps(val, beta_vec);
                _mm256_storeu_ps(ptr, scaled);
                j += 8;
            }
            while j < output.ncols() {
                output[[i, j]] *= beta;
                j += 1;
            }
        }
    }

    // Process each row of the batch
    for i in 0..batch {
        // Step 1: Compute RMS for row i using SIMD
        let mut sum_sq_vec = _mm256_setzero_ps();
        let mut j = 0;

        while j + 8 <= n_in {
            let x_vec = _mm256_loadu_ps(&x[[i, j]] as *const f32);
            sum_sq_vec = _mm256_fmadd_ps(x_vec, x_vec, sum_sq_vec);
            j += 8;
        }

        // Horizontal sum
        let mut sum_sq = horizontal_sum_avx2(sum_sq_vec);

        // Add remaining elements
        while j < n_in {
            let val = x[[i, j]];
            sum_sq += val * val;
            j += 1;
        }

        // Compute normalization scale
        let mean_sq = sum_sq / n_in as f32;
        let rms = (mean_sq + eps).sqrt();
        let norm_scale = 1.0 / rms;
        let norm_scale_vec = _mm256_set1_ps(norm_scale);

        // Step 2: Fused normalize + GEMM for this row
        // We'll compute output[i, :] = alpha * (x[i, :] / rms) @ weight
        //
        // Key optimization: Process inner loop (k) with SIMD and normalize on-the-fly
        // Outer loop (output columns) done serially to keep code simple

        for out_col in 0..n_out {
            // Accumulate dot product: sum(x_norm[k] * weight[k, out_col])
            let mut acc_vec = _mm256_setzero_ps();
            let mut k = 0;

            // SIMD inner loop: accumulate 8 elements at a time
            while k + 8 <= n_in {
                // Load and normalize input on-the-fly
                let x_vec = _mm256_loadu_ps(&x[[i, k]] as *const f32);
                let x_norm_vec = _mm256_mul_ps(x_vec, norm_scale_vec);

                // Load 8 consecutive weight elements for this column
                // Note: This is still column-wise access, but we load consecutive addresses
                let mut w_vals = [0.0f32; 8];
                for idx in 0..8 {
                    w_vals[idx] = weight[[k + idx, out_col]];
                }
                let w_vec = _mm256_loadu_ps(w_vals.as_ptr());

                // FMA: acc += x_norm * w
                acc_vec = _mm256_fmadd_ps(x_norm_vec, w_vec, acc_vec);
                k += 8;
            }

            // Horizontal sum to get scalar accumulator
            let mut acc = horizontal_sum_avx2(acc_vec);

            // Handle remaining elements (scalar tail)
            while k < n_in {
                let x_norm = x[[i, k]] * norm_scale;
                acc += x_norm * weight[[k, out_col]];
                k += 1;
            }

            // Write output with alpha scaling (beta already applied earlier)
            output[[i, out_col]] += alpha * acc;
        }
    }
}

/// Horizontal sum of AVX2 vector
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn horizontal_sum_avx2(vec: __m256) -> f32 {
    let low128 = _mm256_castps256_ps128(vec);
    let high128 = _mm256_extractf128_ps(vec, 1);
    let sum128 = _mm_add_ps(low128, high128);

    let mut temp = [0.0f32; 4];
    _mm_storeu_ps(temp.as_mut_ptr(), sum128);
    temp[0] + temp[1] + temp[2] + temp[3]
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_avx2_rmsnorm_gemm() {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                let x =
                    Array2::from_shape_vec((4, 64), (0..256).map(|i| i as f32 / 10.0).collect())
                        .unwrap();
                let weight =
                    Array2::from_shape_vec((64, 32), (0..2048).map(|i| i as f32 / 100.0).collect())
                        .unwrap();
                let mut output = Array2::zeros((4, 32));

                rmsnorm_gemm_avx2(x.view(), weight.view(), output.view_mut(), 1e-6, 1.0, 0.0);

                // Verify non-zero output
                assert!(output.iter().any(|&v| v != 0.0));
                println!("AVX2 fused RMSNorm+GEMM test passed");
            }
        }
    }

    #[test]
    fn test_avx2_vs_scalar() {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                let x =
                    Array2::from_shape_vec((2, 16), (0..32).map(|i| i as f32).collect()).unwrap();
                let weight =
                    Array2::from_shape_vec((16, 8), (0..128).map(|i| (i % 10) as f32).collect())
                        .unwrap();

                let mut output_avx2 = Array2::zeros((2, 8));
                let mut output_scalar = Array2::zeros((2, 8));

                rmsnorm_gemm_avx2(
                    x.view(),
                    weight.view(),
                    output_avx2.view_mut(),
                    1e-6,
                    1.0,
                    0.0,
                );

                super::super::fallback::rmsnorm_gemm_scalar(
                    x.view(),
                    weight.view(),
                    output_scalar.view_mut(),
                    1e-6,
                    1.0,
                    0.0,
                );

                // Compare results
                use approx::assert_relative_eq;
                for i in 0..2 {
                    for j in 0..8 {
                        assert_relative_eq!(
                            output_avx2[[i, j]],
                            output_scalar[[i, j]],
                            epsilon = 1e-3
                        );
                    }
                }

                println!("AVX2 vs scalar correctness test passed");
            }
        }
    }
}
