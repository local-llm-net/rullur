//! SIMD-optimized GEMM with automatic dispatch
//!
//! Automatically selects the best available SIMD implementation at runtime.

use super::{simd_level, SimdLevel};
use ndarray::{ArrayView2, ArrayViewMut2};

/// GEMM with automatic SIMD dispatch: C = alpha * A @ B + beta * C
///
/// This function automatically selects the best available SIMD implementation:
/// - AVX-512 (if available): ~3-4x faster
/// - AVX2 (if available): ~2-3x faster
/// - NEON (on ARM): ~2-3x faster
/// - Scalar fallback: baseline performance
///
/// # Arguments
/// * `a` - Matrix A (M x K)
/// * `b` - Matrix B (K x N)
/// * `c` - Output matrix C (M x N), will be updated in-place
/// * `alpha` - Scalar multiplier for A @ B
/// * `beta` - Scalar multiplier for existing C values
///
/// # Example
/// ```
/// use ndarray::Array2;
/// use rullur_cpu::simd::gemm::gemm_f32;
///
/// let a = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
/// let b = Array2::from_shape_vec((3, 2), vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
/// let mut c = Array2::zeros((2, 2));
///
/// gemm_f32(a.view(), b.view(), c.view_mut(), 1.0, 0.0);
/// // c is now [[58, 64], [139, 154]]
/// ```
pub fn gemm_f32(
    a: ArrayView2<f32>,
    b: ArrayView2<f32>,
    c: ArrayViewMut2<f32>,
    alpha: f32,
    beta: f32,
) {
    // Validate dimensions
    assert_eq!(a.ncols(), b.nrows(), "Inner dimensions must match for GEMM");
    assert_eq!(c.nrows(), a.nrows(), "Output rows must match A rows");
    assert_eq!(c.ncols(), b.ncols(), "Output cols must match B cols");

    // Dispatch to best available implementation
    match simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 if is_x86_feature_detected!("avx512f") => unsafe {
            super::avx512::gemm_f32_avx512(a, b, c, alpha, beta)
        },

        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 if is_x86_feature_detected!("avx2") => unsafe {
            super::avx2::gemm_f32_avx2(a, b, c, alpha, beta)
        },

        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe { super::neon::gemm_f32_neon(a, b, c, alpha, beta) },

        _ => super::fallback::gemm_f32_scalar(a, b, c, alpha, beta),
    }
}

/// RMSNorm with automatic SIMD dispatch
///
/// Normalizes each row of the input to have unit RMS (root mean square).
///
/// # Arguments
/// * `x` - Input matrix (rows, cols)
/// * `eps` - Small constant for numerical stability (typically 1e-6)
///
/// # Returns
/// Normalized matrix with same shape as input
pub fn rmsnorm_f32(x: ArrayView2<f32>, eps: f32) -> ndarray::Array2<f32> {
    match simd_level() {
        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx512 if is_x86_feature_detected!("avx512f") => unsafe {
            super::avx512::rmsnorm_f32_avx512(x, eps)
        },

        #[cfg(target_arch = "x86_64")]
        SimdLevel::Avx2 if is_x86_feature_detected!("avx2") => unsafe {
            super::avx2::rmsnorm_f32_avx2(x, eps)
        },

        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe { super::neon::rmsnorm_f32_neon(x, eps) },

        _ => super::fallback::rmsnorm_f32_scalar(x, eps),
    }
}

/// GELU with automatic SIMD dispatch
pub fn gelu_f32(x: ArrayView2<f32>) -> ndarray::Array2<f32> {
    match simd_level() {
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe { super::neon::gelu_f32_neon(x) },
        _ => super::fallback::gelu_f32_scalar(x),
    }
}

/// SiLU with automatic SIMD dispatch
pub fn silu_f32(x: ArrayView2<f32>) -> ndarray::Array2<f32> {
    match simd_level() {
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe { super::neon::silu_f32_neon(x) },
        _ => super::fallback::silu_f32_scalar(x),
    }
}

/// SwiGLU with automatic SIMD dispatch
pub fn swiglu_f32(
    gate: ArrayView2<f32>,
    up: ArrayView2<f32>,
) -> ndarray::Array2<f32> {
    match simd_level() {
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe { super::neon::swiglu_f32_neon(gate, up) },
        _ => super::fallback::swiglu_f32_scalar(gate, up),
    }
}

/// Layer Normalization with automatic SIMD dispatch
pub fn layer_norm_f32(x: ArrayView2<f32>, eps: f32) -> ndarray::Array2<f32> {
    match simd_level() {
        #[cfg(target_arch = "aarch64")]
        SimdLevel::Neon => unsafe { super::neon::layer_norm_f32_neon(x, eps) },
        _ => super::fallback::layer_norm_f32_scalar(x, eps),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_gemm_dispatch() {
        let a = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Array2::from_shape_vec((3, 2), vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
        let mut c = Array2::zeros((2, 2));

        gemm_f32(a.view(), b.view(), c.view_mut(), 1.0, 0.0);

        // Verify result
        assert!((c[[0, 0]] - 58.0).abs() < 1e-4);
        assert!((c[[0, 1]] - 64.0).abs() < 1e-4);
        assert!((c[[1, 0]] - 139.0).abs() < 1e-4);
        assert!((c[[1, 1]] - 154.0).abs() < 1e-4);
    }

    #[test]
    fn test_rmsnorm_dispatch() {
        let x =
            Array2::from_shape_vec((2, 4), vec![1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0]).unwrap();

        let result = rmsnorm_f32(x.view(), 1e-6);

        // Check shape
        assert_eq!(result.dim(), (2, 4));

        // Check normalization (each row should have approximately unit RMS)
        for i in 0..2 {
            let mut sum_sq = 0.0;
            for j in 0..4 {
                let val = result[[i, j]];
                sum_sq += val * val;
            }
            let rms = (sum_sq / 4.0).sqrt();
            assert!((rms - 1.0).abs() < 0.1);
        }
    }

    #[test]
    fn test_gemm_large() {
        // Test with larger matrices
        let size = 128;
        let a = Array2::from_shape_fn((size, size), |(i, j)| (i + j) as f32);
        let b = Array2::from_shape_fn((size, size), |(i, j)| (i as i32 - j as i32) as f32);
        let mut c = Array2::zeros((size, size));

        gemm_f32(a.view(), b.view(), c.view_mut(), 1.0, 0.0);

        // Just check it didn't crash and produced non-zero results
        assert!(c.iter().any(|&x| x != 0.0));
    }
}
