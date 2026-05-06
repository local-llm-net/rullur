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
    vget_lane_f32(pair, 0) + vget_lane_f32(pair, 1)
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
#[allow(clippy::too_many_arguments)]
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
/// # Safety
/// Requires aarch64 with NEON support.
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

/// NEON GELU activation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
/// # Safety
/// Requires aarch64 with NEON support.
#[cfg(target_arch = "aarch64")]
pub unsafe fn gelu_f32_neon(x: ArrayView2<f32>) -> ndarray::Array2<f32> {
    let (rows, cols) = x.dim();
    let mut output = ndarray::Array2::zeros((rows, cols));
    let sqrt_2_over_pi = (2.0_f32 / std::f32::consts::PI).sqrt();
    let coeff = 0.044715_f32;
    let half = vdupq_n_f32(0.5);
    let one = vdupq_n_f32(1.0);
    let v_sqrt_2_over_pi = vdupq_n_f32(sqrt_2_over_pi);
    let v_coeff = vdupq_n_f32(coeff);

    for i in 0..rows {
        let mut j = 0;
        while j + 4 <= cols {
            let ptr_in = &x[[i, j]] as *const f32;
            let ptr_out = &mut output[[i, j]] as *mut f32;
            let vec = vld1q_f32(ptr_in);

            // x^2, x^3
            let x2 = vmulq_f32(vec, vec);
            let x3 = vmulq_f32(x2, vec);

            // inner = sqrt(2/pi) * (x + coeff * x^3)
            let cx3 = vmulq_f32(v_coeff, x3);
            let sum = vaddq_f32(vec, cx3);
            let inner = vmulq_f32(v_sqrt_2_over_pi, sum);

            // tanh(inner) — scalar fallback per lane
            let mut temp = [0.0f32; 4];
            vst1q_f32(temp.as_mut_ptr(), inner);
            for item in &mut temp {
                *item = item.tanh();
            }
            let tanh_vec = vld1q_f32(temp.as_ptr());

            // 0.5 * x * (1 + tanh)
            let one_plus = vaddq_f32(one, tanh_vec);
            let prod = vmulq_f32(vec, one_plus);
            let result = vmulq_f32(half, prod);

            vst1q_f32(ptr_out, result);
            j += 4;
        }

        // Scalar tail
        while j < cols {
            let v = x[[i, j]];
            let inner = sqrt_2_over_pi * (v + coeff * v.powi(3));
            output[[i, j]] = 0.5 * v * (1.0 + inner.tanh());
            j += 1;
        }
    }

    output
}

/// NEON SiLU activation: x * sigmoid(x)
/// # Safety
/// Requires aarch64 with NEON support.
#[cfg(target_arch = "aarch64")]
pub unsafe fn silu_f32_neon(x: ArrayView2<f32>) -> ndarray::Array2<f32> {
    let (rows, cols) = x.dim();
    let mut output = ndarray::Array2::zeros((rows, cols));

    for i in 0..rows {
        let mut j = 0;
        while j + 4 <= cols {
            let ptr_in = &x[[i, j]] as *const f32;
            let ptr_out = &mut output[[i, j]] as *mut f32;
            let vec = vld1q_f32(ptr_in);

            // sigmoid(x) = 1 / (1 + exp(-x)) — scalar exp fallback
            let mut temp = [0.0f32; 4];
            vst1q_f32(temp.as_mut_ptr(), vec);
            for item in &mut temp {
                *item = 1.0 / (1.0 + (-*item).exp());
            }
            let sigmoid_vec = vld1q_f32(temp.as_ptr());

            let result = vmulq_f32(vec, sigmoid_vec);
            vst1q_f32(ptr_out, result);
            j += 4;
        }

        while j < cols {
            let v = x[[i, j]];
            let sigmoid = 1.0 / (1.0 + (-v).exp());
            output[[i, j]] = v * sigmoid;
            j += 1;
        }
    }

    output
}

/// NEON SwiGLU: swish(gate) * up
/// # Safety
/// Requires aarch64 with NEON support.
#[cfg(target_arch = "aarch64")]
pub unsafe fn swiglu_f32_neon(gate: ArrayView2<f32>, up: ArrayView2<f32>) -> ndarray::Array2<f32> {
    let (rows, cols) = gate.dim();
    let mut output = ndarray::Array2::zeros((rows, cols));

    for i in 0..rows {
        let mut j = 0;
        while j + 4 <= cols {
            let g_ptr = &gate[[i, j]] as *const f32;
            let u_ptr = &up[[i, j]] as *const f32;
            let out_ptr = &mut output[[i, j]] as *mut f32;

            let g_vec = vld1q_f32(g_ptr);
            let u_vec = vld1q_f32(u_ptr);

            // swish(g) = g * sigmoid(g)
            let mut temp = [0.0f32; 4];
            vst1q_f32(temp.as_mut_ptr(), g_vec);
            for item in &mut temp {
                *item = 1.0 / (1.0 + (-*item).exp());
            }
            let sigmoid_vec = vld1q_f32(temp.as_ptr());
            let swish = vmulq_f32(g_vec, sigmoid_vec);

            let result = vmulq_f32(swish, u_vec);
            vst1q_f32(out_ptr, result);
            j += 4;
        }

        while j < cols {
            let g = gate[[i, j]];
            let u = up[[i, j]];
            let sigmoid = 1.0 / (1.0 + (-g).exp());
            output[[i, j]] = g * sigmoid * u;
            j += 1;
        }
    }

    output
}

/// NEON Layer Normalization: y = (x - mean) / sqrt(var + eps)
/// # Safety
/// Requires aarch64 with NEON support.
#[cfg(target_arch = "aarch64")]
pub unsafe fn layer_norm_f32_neon(x: ArrayView2<f32>, eps: f32) -> ndarray::Array2<f32> {
    let (rows, cols) = x.dim();
    let mut output = ndarray::Array2::zeros((rows, cols));
    let _v_eps = vdupq_n_f32(eps);
    let _recip_cols = vdupq_n_f32(1.0 / cols as f32);

    for i in 0..rows {
        // Compute mean using NEON
        let mut sum_vec = vdupq_n_f32(0.0);
        let mut j = 0;
        while j + 4 <= cols {
            let vec = vld1q_f32(&x[[i, j]] as *const f32);
            sum_vec = vaddq_f32(sum_vec, vec);
            j += 4;
        }
        let mut sum = horizontal_sum_neon(sum_vec);
        while j < cols {
            sum += x[[i, j]];
            j += 1;
        }
        let mean = sum / cols as f32;
        let mean_vec = vdupq_n_f32(mean);

        // Compute variance using NEON
        let mut var_sum_vec = vdupq_n_f32(0.0);
        j = 0;
        while j + 4 <= cols {
            let vec = vld1q_f32(&x[[i, j]] as *const f32);
            let diff = vsubq_f32(vec, mean_vec);
            var_sum_vec = vfmaq_f32(var_sum_vec, diff, diff);
            j += 4;
        }
        let mut var_sum = horizontal_sum_neon(var_sum_vec);
        while j < cols {
            let diff = x[[i, j]] - mean;
            var_sum += diff * diff;
            j += 1;
        }
        let var = var_sum / cols as f32;
        let std = (var + eps).sqrt();
        let std_vec = vdupq_n_f32(1.0 / std);

        // Normalize using NEON
        j = 0;
        while j + 4 <= cols {
            let vec = vld1q_f32(&x[[i, j]] as *const f32);
            let diff = vsubq_f32(vec, mean_vec);
            let result = vmulq_f32(diff, std_vec);
            vst1q_f32(&mut output[[i, j]] as *mut f32, result);
            j += 4;
        }
        while j < cols {
            output[[i, j]] = (x[[i, j]] - mean) / std;
            j += 1;
        }
    }

    output
}

// Fallback implementations for non-aarch64 targets
#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn rmsnorm_f32_neon(x: ArrayView2<f32>, eps: f32) -> ndarray::Array2<f32> {
    super::fallback::rmsnorm_f32_scalar(x, eps)
}

#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn gelu_f32_neon(x: ArrayView2<f32>) -> ndarray::Array2<f32> {
    super::fallback::gelu_f32_scalar(x)
}

#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn silu_f32_neon(x: ArrayView2<f32>) -> ndarray::Array2<f32> {
    super::fallback::silu_f32_scalar(x)
}

#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn swiglu_f32_neon(gate: ArrayView2<f32>, up: ArrayView2<f32>) -> ndarray::Array2<f32> {
    super::fallback::swiglu_f32_scalar(gate, up)
}

#[cfg(not(target_arch = "aarch64"))]
pub unsafe fn layer_norm_f32_neon(x: ArrayView2<f32>, eps: f32) -> ndarray::Array2<f32> {
    super::fallback::layer_norm_f32_scalar(x, eps)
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
            let a = Array2::from_shape_vec((16, 16), (0..256).map(|i| i as f32).collect()).unwrap();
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

    #[test]
    fn test_gelu_neon() {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let x = Array2::from_shape_vec((2, 4), vec![0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0])
                .unwrap();
            let result = gelu_f32_neon(x.view());
            assert_eq!(result.dim(), (2, 4));
            // GELU(0) ≈ 0
            assert!(result[[0, 0]].abs() < 1e-5);
            println!("NEON GELU test passed");
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            println!("Skipping NEON GELU test (not aarch64)");
        }
    }

    #[test]
    fn test_silu_neon() {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let x = Array2::from_shape_vec((2, 4), vec![0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0])
                .unwrap();
            let result = silu_f32_neon(x.view());
            assert_eq!(result.dim(), (2, 4));
            // SiLU(0) = 0
            assert!(result[[0, 0]].abs() < 1e-5);
            println!("NEON SiLU test passed");
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            println!("Skipping NEON SiLU test (not aarch64)");
        }
    }

    #[test]
    fn test_swiglu_neon() {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let gate =
                Array2::from_shape_vec((2, 4), vec![0.0, 1.0, -1.0, 2.0, -2.0, 0.5, -0.5, 3.0])
                    .unwrap();
            let up = Array2::ones((2, 4));
            let result = swiglu_f32_neon(gate.view(), up.view());
            assert_eq!(result.dim(), (2, 4));
            println!("NEON SwiGLU test passed");
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            println!("Skipping NEON SwiGLU test (not aarch64)");
        }
    }

    #[test]
    fn test_layer_norm_neon() {
        #[cfg(target_arch = "aarch64")]
        unsafe {
            let x = Array2::from_shape_vec(
                (2, 8),
                vec![
                    1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 2.0, 4.0, 6.0, 8.0, 10.0, 12.0, 14.0,
                    16.0,
                ],
            )
            .unwrap();
            let result = layer_norm_f32_neon(x.view(), 1e-6);
            assert_eq!(result.dim(), (2, 8));
            // Mean of first row should be ~0
            let mean1: f32 = result.row(0).iter().sum::<f32>() / 8.0;
            assert!(mean1.abs() < 1e-4);
            println!("NEON LayerNorm test passed");
        }

        #[cfg(not(target_arch = "aarch64"))]
        {
            println!("Skipping NEON LayerNorm test (not aarch64)");
        }
    }
}
