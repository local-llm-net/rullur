//! Normalization operations: RMS norm, layer norm, L2 normalize.

use ndarray::{Array2, ArrayView2};

/// RMS Normalization (SIMD-optimized)
pub fn rms_norm_f32(x: ArrayView2<f32>, eps: f32) -> Array2<f32> {
    // Use SIMD-optimized version
    crate::simd::gemm::rmsnorm_f32(x, eps)
}

/// Fused weighted RMS Normalization: rms_norm(x) * weight (broadcast over rows).
/// `weight` is `[hidden]`; broadcast across the batch/seq dimension flattened
/// into rows.
pub fn rms_norm_weighted_f32(
    x: ArrayView2<f32>,
    weight: ndarray::ArrayView1<f32>,
    eps: f32,
) -> Array2<f32> {
    let mut out = crate::simd::gemm::rmsnorm_f32(x, eps);
    let (rows, cols) = out.dim();
    debug_assert_eq!(weight.len(), cols);
    for r in 0..rows {
        for c in 0..cols {
            out[[r, c]] *= weight[c];
        }
    }
    out
}

/// Layer Normalization (SIMD-optimized)
/// Normalizes using mean and variance: y = (x - mean) / sqrt(var + eps)
/// Used by BLOOM, Falcon, and other architectures
pub fn layer_norm_f32(x: ArrayView2<f32>, eps: f32) -> Array2<f32> {
    crate::simd::gemm::layer_norm_f32(x, eps)
}

/// Layer Normalization with learnable scale (gamma) and bias (beta)
/// y = gamma * (x - mean) / sqrt(var + eps) + beta
pub fn layer_norm_affine_f32(
    x: ArrayView2<f32>,
    gamma: ArrayView2<f32>,
    beta: ArrayView2<f32>,
    eps: f32,
) -> Array2<f32> {
    let normalized = crate::simd::gemm::layer_norm_f32(x, eps);
    let (rows, cols) = normalized.dim();
    let mut output = Array2::zeros((rows, cols));
    for i in 0..rows {
        for j in 0..cols {
            output[[i, j]] = gamma[[0, j]] * normalized[[i, j]] + beta[[0, j]];
        }
    }
    output
}

/// L2 normalization (normalize vectors to unit length)
/// Input: [batch, dim] -> Output: [batch, dim] (unit vectors)
pub fn l2_normalize_f32(input: ArrayView2<f32>, eps: f32) -> Array2<f32> {
    let (batch, dim) = input.dim();
    let mut output = Array2::zeros((batch, dim));

    for b in 0..batch {
        // Compute L2 norm
        let mut norm_sq = 0.0f32;
        for d in 0..dim {
            norm_sq += input[[b, d]] * input[[b, d]];
        }
        let norm = (norm_sq + eps).sqrt();

        // Normalize
        for d in 0..dim {
            output[[b, d]] = input[[b, d]] / norm;
        }
    }

    output
}
