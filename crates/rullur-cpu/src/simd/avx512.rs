//! AVX-512 optimized operations
//!
//! Requires AVX-512F (Foundation) instruction set.
//! Provides 512-bit SIMD operations (16x f32 per register).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use ndarray::{ArrayView2, ArrayViewMut2};

/// Tile sizes for cache-friendly GEMM
/// These are tuned for typical L1/L2 cache sizes
const TILE_M: usize = 64; // Rows of A
const TILE_N: usize = 64; // Cols of B
const TILE_K: usize = 64; // Inner dimension

/// Micro-kernel tile size (fits in registers)
const MR: usize = 16; // Must be multiple of 16 for AVX-512
const NR: usize = 16;

/// AVX-512 GEMM: C = alpha * A @ B + beta * C
///
/// This implementation uses:
/// - 3-level tiling (cache blocking)
/// - Register blocking (micro-kernel)
/// - AVX-512 intrinsics (16x f32)
/// - FMA instructions for efficiency
///
/// # Safety
/// Requires AVX-512F support. Use `is_x86_feature_detected!("avx512f")` to check.
#[target_feature(enable = "avx512f")]
pub unsafe fn gemm_f32_avx512(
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
        scale_matrix_avx512(c.view_mut(), beta);
    }

    // For now, use simple row-major access
    // TODO: Optimize memory layout handling

    // Tile over M dimension
    for i0 in (0..m).step_by(TILE_M) {
        let i_end = (i0 + TILE_M).min(m);

        // Tile over N dimension
        for j0 in (0..n).step_by(TILE_N) {
            let j_end = (j0 + TILE_N).min(n);

            // Tile over K dimension (for cache locality)
            for k0 in (0..k).step_by(TILE_K) {
                let k_end = (k0 + TILE_K).min(k);

                // Call micro-kernel on this tile
                gemm_micro_kernel_avx512(
                    a.view(),
                    b.view(),
                    c.view_mut(),
                    i0,
                    i_end,
                    j0,
                    j_end,
                    k0,
                    k_end,
                    m,
                    n,
                    k,
                    alpha,
                );
            }
        }
    }
}

/// Micro-kernel: optimized inner loop with register blocking
#[allow(clippy::too_many_arguments)]
#[target_feature(enable = "avx512f")]
unsafe fn gemm_micro_kernel_avx512(
    a: ArrayView2<f32>,
    b: ArrayView2<f32>,
    mut c: ArrayViewMut2<f32>,
    i_start: usize,
    i_end: usize,
    j_start: usize,
    j_end: usize,
    k_start: usize,
    k_end: usize,
    _m: usize,
    _n: usize,
    _k: usize,
    alpha: f32,
) {
    let alpha_vec = _mm512_set1_ps(alpha);

    // Process MR x NR blocks
    for i in (i_start..i_end).step_by(MR) {
        for j in (j_start..j_end).step_by(NR) {
            // Accumulator registers (16 of them for MR x NR = 16x16 tile)
            let mut acc = [[_mm512_setzero_ps(); 1]; MR];

            // Compute the micro-tile
            for p in k_start..k_end {
                // Load 16 elements from B (one row)
                let mut temp = [0.0f32; 16];
                let cols_to_load = (j_end - j).min(16);
                for idx in 0..cols_to_load {
                    temp[idx] = b[[p, j + idx]];
                }
                let b_vec = _mm512_loadu_ps(temp.as_ptr());

                // Outer product: each element of a with all of b_vec
                let rows_to_process = if i + MR <= i_end { MR } else { i_end - i };
                for row in 0..rows_to_process {
                    let a_val = a[[i + row, p]];
                    let a_broadcast = _mm512_set1_ps(a_val);
                    acc[row][0] = _mm512_fmadd_ps(a_broadcast, b_vec, acc[row][0]);
                }
            }

            // Write results back to C with alpha scaling
            let rows_to_write = if i + MR <= i_end { MR } else { i_end - i };
            let cols_to_write = (j_end - j).min(16);
            for row in 0..rows_to_write {
                let result = _mm512_mul_ps(acc[row][0], alpha_vec);

                // Extract to temp array and write
                let mut temp = [0.0f32; 16];
                _mm512_storeu_ps(temp.as_mut_ptr(), result);
                for col in 0..cols_to_write {
                    c[[i + row, j + col]] += temp[col];
                }
            }
        }
    }
}

/// Scale matrix by a constant using AVX-512
#[target_feature(enable = "avx512f")]
unsafe fn scale_matrix_avx512(mut matrix: ArrayViewMut2<f32>, scale: f32) {
    let (rows, cols) = matrix.dim();
    let scale_vec = _mm512_set1_ps(scale);

    for i in 0..rows {
        let mut j = 0;

        // Process 16 elements at a time
        while j + 16 <= cols {
            let ptr = &mut matrix[[i, j]] as *mut f32;
            let vec = _mm512_loadu_ps(ptr);
            let result = _mm512_mul_ps(vec, scale_vec);
            _mm512_storeu_ps(ptr, result);
            j += 16;
        }

        // Handle remaining elements (scalar)
        while j < cols {
            matrix[[i, j]] *= scale;
            j += 1;
        }
    }
}

/// AVX-512 RMSNorm implementation
///
/// # Safety
/// Requires AVX-512F support. Use `is_x86_feature_detected!("avx512f")` to check.
#[target_feature(enable = "avx512f")]
pub unsafe fn rmsnorm_f32_avx512(x: ArrayView2<f32>, eps: f32) -> ndarray::Array2<f32> {
    let (rows, cols) = x.dim();
    let mut output = ndarray::Array2::zeros((rows, cols));

    let _eps_vec = _mm512_set1_ps(eps);
    let _cols_inv = _mm512_set1_ps(1.0 / cols as f32);

    for i in 0..rows {
        // Compute sum of squares using AVX-512
        let mut sum_sq_vec = _mm512_setzero_ps();
        let mut j = 0;

        while j + 16 <= cols {
            let vec = _mm512_loadu_ps(&x[[i, j]] as *const f32);
            sum_sq_vec = _mm512_fmadd_ps(vec, vec, sum_sq_vec);
            j += 16;
        }

        // Horizontal sum to get total
        let mut sum_sq = horizontal_sum_avx512(sum_sq_vec);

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
        let scale_vec = _mm512_set1_ps(scale);

        // Normalize using AVX-512
        j = 0;
        while j + 16 <= cols {
            let vec = _mm512_loadu_ps(&x[[i, j]] as *const f32);
            let result = _mm512_mul_ps(vec, scale_vec);
            _mm512_storeu_ps(&mut output[[i, j]] as *mut f32, result);
            j += 16;
        }

        // Handle remaining elements
        while j < cols {
            output[[i, j]] = x[[i, j]] * scale;
            j += 1;
        }
    }

    output
}

/// Horizontal sum of AVX-512 vector (sum all 16 floats)
#[target_feature(enable = "avx512f")]
unsafe fn horizontal_sum_avx512(vec: __m512) -> f32 {
    // Reduce 512-bit to 256-bit
    let low = _mm512_castps512_ps256(vec);
    let high = _mm512_extractf32x8_ps(vec, 1);
    let sum256 = _mm256_add_ps(low, high);

    // Reduce 256-bit to 128-bit
    let low128 = _mm256_castps256_ps128(sum256);
    let high128 = _mm256_extractf128_ps(sum256, 1);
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
    fn test_avx512_available() {
        #[cfg(target_arch = "x86_64")]
        {
            let available = is_x86_feature_detected!("avx512f");
            println!("AVX-512 available: {}", available);
            // Test will still run if AVX-512 is not available
        }
    }

    #[test]
    fn test_gemm_avx512() {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") {
            unsafe {
                let a = Array2::from_shape_vec((32, 32), (0..1024).map(|i| i as f32).collect())
                    .unwrap();
                let b =
                    Array2::from_shape_vec((32, 32), (0..1024).map(|i| (i + 1) as f32).collect())
                        .unwrap();
                let mut c = Array2::zeros((32, 32));

                gemm_f32_avx512(a.view(), b.view(), c.view_mut(), 1.0, 0.0);

                // Verify at least one non-zero result
                assert!(c.iter().any(|&x| x != 0.0));
                println!("AVX-512 GEMM test passed");
            }
        }
    }

    #[test]
    fn test_rmsnorm_avx512() {
        #[cfg(target_arch = "x86_64")]
        if is_x86_feature_detected!("avx512f") {
            unsafe {
                let x =
                    Array2::from_shape_vec((4, 64), (0..256).map(|i| i as f32 / 10.0).collect())
                        .unwrap();
                let result = rmsnorm_f32_avx512(x.view(), 1e-6);

                assert_eq!(result.dim(), (4, 64));
                println!("AVX-512 RMSNorm test passed");
            }
        }
    }
}
