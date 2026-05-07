//! AVX2 optimized operations
//!
//! Requires AVX2 and FMA instruction sets.
//! Provides 256-bit SIMD operations (8x f32 per register).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use ndarray::{ArrayView2, ArrayViewMut2};

/// Tile sizes for cache-friendly GEMM
const TILE_M: usize = 64;
const TILE_N: usize = 64;
const TILE_K: usize = 64;

/// Micro-kernel tile size (fits in registers)
const MR: usize = 8; // Must be multiple of 8 for AVX2
const NR: usize = 8;

/// AVX2 GEMM: C = alpha * A @ B + beta * C
///
/// # Safety
/// Requires AVX2 and FMA support. Use `is_x86_feature_detected!("avx2", "fma")` to check.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn gemm_f32_avx2(
    a: ArrayView2<f32>,
    b: ArrayView2<f32>,
    mut c: ArrayViewMut2<f32>,
    alpha: f32,
    beta: f32,
) {
    let m = a.nrows();
    let n = b.ncols();
    let k = a.ncols();

    // Handle beta scaling of C
    if beta == 0.0 {
        c.fill(0.0);
    } else if beta != 1.0 {
        scale_matrix_avx2(c.view_mut(), beta);
    }

    // Tile over M dimension
    for i0 in (0..m).step_by(TILE_M) {
        let i_end = (i0 + TILE_M).min(m);

        // Tile over N dimension
        for j0 in (0..n).step_by(TILE_N) {
            let j_end = (j0 + TILE_N).min(n);

            // Tile over K dimension
            for k0 in (0..k).step_by(TILE_K) {
                let k_end = (k0 + TILE_K).min(k);

                // Call micro-kernel on this tile
                gemm_micro_kernel_avx2(
                    a.view(),
                    b.view(),
                    c.view_mut(),
                    i0,
                    i_end,
                    j0,
                    j_end,
                    k0,
                    k_end,
                    alpha,
                );
            }
        }
    }
}

/// Micro-kernel: optimized inner loop with register blocking
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gemm_micro_kernel_avx2(
    a: ArrayView2<f32>,
    b: ArrayView2<f32>,
    mut c: ArrayViewMut2<f32>,
    i_start: usize,
    i_end: usize,
    j_start: usize,
    j_end: usize,
    k_start: usize,
    k_end: usize,
    alpha: f32,
) {
    let alpha_vec = _mm256_set1_ps(alpha);

    // Process MR x NR blocks
    for i in (i_start..i_end).step_by(MR) {
        for j in (j_start..j_end).step_by(NR) {
            // Accumulator registers (8x8 = 64 values, using 8 registers)
            let mut acc = [_mm256_setzero_ps(); MR];

            // Compute the micro-tile
            for p in k_start..k_end {
                // Load 8 elements from B (one row segment)
                let mut temp = [0.0f32; 8];
                let cols_to_load = (j_end - j).min(8);
                for idx in 0..cols_to_load {
                    temp[idx] = b[[p, j + idx]];
                }
                let b_vec = _mm256_loadu_ps(temp.as_ptr());

                // Outer product: each element of a with all of b_vec
                let rows_to_process = (i_end - i).min(MR);
                for row in 0..rows_to_process {
                    let a_val = a[[i + row, p]];
                    let a_broadcast = _mm256_set1_ps(a_val);
                    acc[row] = _mm256_fmadd_ps(a_broadcast, b_vec, acc[row]);
                }
            }

            // Write results back to C with alpha scaling
            let rows_to_write = (i_end - i).min(MR);
            let cols_to_write = (j_end - j).min(8);
            for row in 0..rows_to_write {
                let result = _mm256_mul_ps(acc[row], alpha_vec);

                // Extract to temp array and write
                let mut temp = [0.0f32; 8];
                _mm256_storeu_ps(temp.as_mut_ptr(), result);
                for col in 0..cols_to_write {
                    c[[i + row, j + col]] += temp[col];
                }
            }
        }
    }
}

/// Scale matrix by a constant using AVX2
#[target_feature(enable = "avx2")]
unsafe fn scale_matrix_avx2(mut matrix: ArrayViewMut2<f32>, scale: f32) {
    let (rows, cols) = matrix.dim();
    let scale_vec = _mm256_set1_ps(scale);

    for i in 0..rows {
        let mut j = 0;

        // Process 8 elements at a time
        while j + 8 <= cols {
            let ptr = &mut matrix[[i, j]] as *mut f32;
            let vec = _mm256_loadu_ps(ptr);
            let result = _mm256_mul_ps(vec, scale_vec);
            _mm256_storeu_ps(ptr, result);
            j += 8;
        }

        // Handle remaining elements (scalar)
        while j < cols {
            matrix[[i, j]] *= scale;
            j += 1;
        }
    }
}

/// AVX2 RMSNorm implementation
///
/// # Safety
/// Requires AVX2 and FMA support. Use `is_x86_feature_detected!("avx2", "fma")` to check.
#[target_feature(enable = "avx2", enable = "fma")]
pub unsafe fn rmsnorm_f32_avx2(x: ArrayView2<f32>, eps: f32) -> ndarray::Array2<f32> {
    let (rows, cols) = x.dim();
    let mut output = ndarray::Array2::zeros((rows, cols));

    for i in 0..rows {
        // Compute sum of squares using AVX2
        let mut sum_sq_vec = _mm256_setzero_ps();
        let mut j = 0;

        while j + 8 <= cols {
            let vec = _mm256_loadu_ps(&x[[i, j]] as *const f32);
            sum_sq_vec = _mm256_fmadd_ps(vec, vec, sum_sq_vec);
            j += 8;
        }

        // Horizontal sum to get total
        let mut sum_sq = horizontal_sum_avx2(sum_sq_vec);

        // Add remaining elements (scalar)
        while j < cols {
            let val = x[[i, j]];
            sum_sq += val * val;
            j += 1;
        }

        // Compute scale: 1 / sqrt(mean + eps)
        let mean_sq = sum_sq / cols as f32;
        let rms = (mean_sq + eps).sqrt();
        let scale = 1.0 / rms;
        let scale_vec = _mm256_set1_ps(scale);

        // Normalize using AVX2
        j = 0;
        while j + 8 <= cols {
            let vec = _mm256_loadu_ps(&x[[i, j]] as *const f32);
            let result = _mm256_mul_ps(vec, scale_vec);
            _mm256_storeu_ps(&mut output[[i, j]] as *mut f32, result);
            j += 8;
        }

        // Handle remaining elements
        while j < cols {
            output[[i, j]] = x[[i, j]] * scale;
            j += 1;
        }
    }

    output
}

/// Horizontal sum of AVX2 vector (sum all 8 floats)
#[target_feature(enable = "avx2")]
unsafe fn horizontal_sum_avx2(vec: __m256) -> f32 {
    // Reduce 256-bit to 128-bit
    let low128 = _mm256_castps256_ps128(vec);
    let high128 = _mm256_extractf128_ps(vec, 1);
    let sum128 = _mm_add_ps(low128, high128);

    // Reduce 128-bit to scalar
    let mut temp = [0.0f32; 4];
    _mm_storeu_ps(temp.as_mut_ptr(), sum128);
    temp[0] + temp[1] + temp[2] + temp[3]
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_avx2_available() {
        #[cfg(target_arch = "x86_64")]
        {
            let available = is_x86_feature_detected!("avx2");
            println!("AVX2 available: {}", available);
        }
    }

    #[test]
    fn test_gemm_avx2() {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                let a = Array2::from_shape_vec((32, 32), (0..1024).map(|i| i as f32).collect())
                    .unwrap();
                let b =
                    Array2::from_shape_vec((32, 32), (0..1024).map(|i| (i + 1) as f32).collect())
                        .unwrap();
                let mut c = Array2::zeros((32, 32));

                gemm_f32_avx2(a.view(), b.view(), c.view_mut(), 1.0, 0.0);

                // Verify at least one non-zero result
                assert!(c.iter().any(|&x| x != 0.0));
                println!("AVX2 GEMM test passed");
            }
        }
    }

    #[test]
    fn test_rmsnorm_avx2() {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                let x =
                    Array2::from_shape_vec((4, 64), (0..256).map(|i| i as f32 / 10.0).collect())
                        .unwrap();
                let result = rmsnorm_f32_avx2(x.view(), 1e-6);

                assert_eq!(result.dim(), (4, 64));
                println!("AVX2 RMSNorm test passed");
            }
        }
    }
}
