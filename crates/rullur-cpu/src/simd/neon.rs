//! ARM NEON optimized operations (placeholder)
//!
//! TODO: Implement NEON versions (4x f32 per register)
//! For now, fallback to scalar implementations

use ndarray::{ArrayView2, ArrayViewMut2};

/// NEON GEMM (placeholder - currently uses scalar)
pub unsafe fn gemm_f32_neon(
    a: ArrayView2<f32>,
    b: ArrayView2<f32>,
    c: ArrayViewMut2<f32>,
    alpha: f32,
    beta: f32,
) {
    // TODO: Implement NEON version
    super::fallback::gemm_f32_scalar(a, b, c, alpha, beta);
}

/// NEON RMSNorm (placeholder - currently uses scalar)
pub unsafe fn rmsnorm_f32_neon(x: ArrayView2<f32>, eps: f32) -> ndarray::Array2<f32> {
    // TODO: Implement NEON version
    super::fallback::rmsnorm_f32_scalar(x, eps)
}
