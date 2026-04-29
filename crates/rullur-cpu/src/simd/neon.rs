//! ARM NEON optimized operations
//!
//! Uses 128-bit SIMD registers (4x f32 per register).
//! Requires aarch64 target.

#[cfg(target_arch = "aarch64")]
use std::arch::aarch64::*;

use ndarray::{ArrayView2, ArrayViewMut2};

/// Tile sizes for cache-friendly GEMM
const TILE_M: usize = 32;
const TILE_N: usize = 32;
const TILE_K: usize = 32;

/// Micro-kernel tile size (fits in NEON registers)
const MR: usize = 4; // Must be multiple of 4 for NEON
const NR: usize = 4;

/// Horizontal sum of a float32x4_t vector
#[cfg(target_arch = "aarch64")]
#[inline]
unsafe fn horizontal_sum_neon(vec: float32x4_t) -> f32 {
    // Extract lanes and sum: [a, b, c, d] -> a + b + c + d
    let pair = vpadd_f32(vget_low_f32(vec), vget_high_f32(vec));
    let sum = vget_lane_f32(pair, 0) + vget_lane_f32(pair, 1);
    sum
}

/// NEON GEMM: C = alpha * A @ B + beta * C
///
/// # Safety
/// Requires aarch64 with NEON support.
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_f32_neon(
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
        scale_matrix_neon(c.view_mut(), beta);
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

                gemm_micro_kernel_neon(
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

/// Micro-kernel: optimized inner loop with NEON register blocking
#[cfg(target_arch = "aarch64")]
unsafe fn gemm_micro_kernel_neon(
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
    let alpha_vec = vdupq_n_f32(alpha);

    // Process MR x NR blocks
    for i in (i_start..i_end).step_by(MR) {
        for j in (j_start..j_end).step_by(NR) {
            // Accumulator registers (4x float32x4_t)
            let mut acc = [vdupq_n_f32(0.0); MR];

            // Compute the micro-tile
            for p in k_start..k_end {
                // Load 4 elements from B (one row segment)
                let mut temp = [0.0f32; 4];
                let cols_to_load = (j_end - j).min(4);
                for idx in 0..cols_to_load {
                    temp[idx] = b[[p, j + idx]];
                }
                let b_vec = vld1q_f32(temp.as_ptr());

                // Outer product: each element of a with all of b_vec
                let rows_to_process = (i_end - i).min(MR);
                for row in 0..rows_to_process {
                    let a_val = a[[i + row, p]];
                    let a_broadcast = vdupq_n_f32(a_val);
                    acc[row] = vfmaq_f32(acc[row], a_broadcast, b_vec);
                }
            }

            // Write results back to C with alpha scaling
            let rows_to_write = (i_end - i).min(MR);
            let cols_to_write = (j_end - j).min(4);
            for row in 0..rows_to_write {
                let result = vmulq_f32(acc[row], alpha_vec);

                // Extract to temp array and write
                let mut temp = [0.0f32; 4];
                vst1q_f32(temp.as_mut_ptr(), result);
                for col in 0..cols_to_write {
                    c[[i + row, j + col]] += temp[col];
                }
            }
        }
    }
}

/// Scale matrix by a constant using NEON
#[cfg(target_arch = "aarch64")]
unsafe fn scale_matrix_neon(mut matrix: ArrayViewMut2<f32>, scale: f32) {
    let (rows, cols) = matrix.dim();
    let scale_vec = vdupq_n_f32(scale);

    for i in 0..rows {
        let mut j = 0;

        // Process 4 elements at a time
        while j + 4 <= cols {
            let ptr = &mut matrix[[i, j]] as *mut f32;
            let vec = vld1q_f32(ptr);
            let result = vmulq_f32(vec, scale_vec);
            vst1q_f32(ptr, result);
            j += 4;
        }

        // Handle remaining elements (scalar)
        while j < cols {
            matrix[[i, j]] *= scale;
            j += 1;
        }
    }
}

/// NEON RMSNorm implementation
#[cfg(target_arch = "aarch64")]
pub unsafe fn rmsnorm_f32_neon(x: ArrayView2<f32>, eps: f32) -> ndarray::Array2<f32> {
    let (rows, cols) = x.dim();
    let mut output = ndarray::Array2::zeros((rows, cols));

    for i in 0..rows {
        // Compute sum of squares using NEON
        let mut sum_sq_vec = vdupq_n_f32(0.0);
        let mut j = 0;

        while j + 4 <= cols {
            let vec = vld1q_f32(&x[[i, j]] as *const f32);
            sum_sq_vec = vfmaq_f32(sum_sq_vec, vec, vec);
            j += 4;
        }

        // Horizontal sum to get total
        let mut sum_sq = horizontal_sum_neon(sum_sq_vec);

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
        let scale_vec = vdupq_n_f32(scale);

        // Normalize using NEON
        j = 0;
        while j + 4 <= cols {
            let vec = vld1q_f32(&x[[i, j]] as *const f32);
            let result = vmulq_f32(vec, scale_vec);
            vst1q_f32(&mut output[[i, j]] as *mut f32, result);
            j += 4;
        }

        // Handle remaining elements
        while j < cols {
            output[[i, j]] = x[[i, j]] * scale;
            j += 1;
        }
    }

    output
}

// Fallback implementations for non-aarch64 targets
#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn gemm_f32_neon(
    a: ArrayView2<f32>,
    b: ArrayView2<f32>,
    c: ArrayViewMut2<f32>,
    alpha: f32,
    beta: f32,
) {
    super::fallback::gemm_f32_scalar(a, b, c, alpha, beta);
}

#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn rmsnorm_f32_neon(x: ArrayView2<f32>, eps: f32) -> ndarray::Array2<f32> {
    super::fallback::rmsnorm_f32_scalar(x, eps)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_neon_available() {
        #[cfg(target_arch = "aarch64")]
        {
            println!("Running on aarch64 with NEON");
        }
        #[cfg(not(target_arch = "aarch64"))]
        {
            println!("Not on aarch64, NEON unavailable");
        }
    }

    #[test]
    fn test_gemm_neon() {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let a = Array2::from_shape_vec((16, 16), (0..256).map(|i| i as f32).collect())
                .unwrap();
            let b = Array2::from_shape_vec((16, 16), (0..256).map(|i| (i + 1) as f32).collect())
                .unwrap();
            let mut c = Array2::zeros((16, 16));

            gemm_f32_neon(a.view(), b.view(), c.view_mut(), 1.0, 0.0);

            // Verify at least one non-zero result
            assert!(c.iter().any(|x| *x != 0.0));
            println!("NEON GEMM test passed");
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            println!("Skipping NEON GEMM test (not aarch64)");
        }
    }

    #[test]
    fn test_rmsnorm_neon() {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let x = Array2::from_shape_vec((4, 16), (0..64).map(|i| i as f32 / 10.0).collect())
                .unwrap();
            let result = rmsnorm_f32_neon(x.view(), 1e-6);

            assert_eq!(result.dim(), (4, 16));
            println!("NEON RMSNorm test passed");
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            println!("Skipping NEON RMSNorm test (not aarch64)");
        }
    }

    #[test]
    fn test_gemm_neon_alpha_beta() {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let a = Array2::from_shape_vec((8, 8), vec![1.0f32; 64]).unwrap();
            let b = Array2::from_shape_vec((8, 8), vec![2.0f32; 64]).unwrap();
            let mut c = Array2::from_shape_vec((8, 8), vec![3.0f32; 64]).unwrap();

            // C = 0.5 * A@B + 2.0 * C
            gemm_f32_neon(a.view(), b.view(), c.view_mut(), 0.5, 2.0);

            // A@B = 8 * (1*2) = 16 for each element
            // 0.5 * 16 = 8
            // 2.0 * 3 = 6
            // Expected: 8 + 6 = 14
            assert!(c.iter().all(|x| (*x - 14.0).abs() < 0.01));
            println!("NEON GEMM alpha/beta test passed");
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            println!("Skipping NEON GEMM alpha/beta test (not aarch64)");
        }
    }
}
