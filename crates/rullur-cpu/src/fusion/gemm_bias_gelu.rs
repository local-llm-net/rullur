//! Fused GEMM + Bias + GELU kernel
//!
//! Combines matrix multiplication, bias addition, and GELU activation
//! into a single operation to reduce memory bandwidth.

use ndarray::{Array2, ArrayView2, ArrayViewMut2};
use rullur_core::Result;

/// Fused GEMM + Bias + GELU
///
/// Computes: output = GELU(A @ B + bias)
///
/// # Arguments
///
/// * `a` - Left matrix [M, K]
/// * `b` - Right matrix [K, N]
/// * `bias` - Bias vector [N]
/// * `output` - Output matrix [M, N]
pub fn gemm_bias_gelu_fused(
    a: ArrayView2<f32>,
    b: ArrayView2<f32>,
    bias: &[f32],
    mut output: ArrayViewMut2<f32>,
) -> Result<()> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();

    assert_eq!(k, b.nrows(), "Inner dimensions must match");
    assert_eq!(bias.len(), n, "Bias length must match output columns");
    assert_eq!(output.nrows(), m);
    assert_eq!(output.ncols(), n);

    // Compute GEMM + Bias + GELU in a single pass
    for i in 0..m {
        for j in 0..n {
            // GEMM: compute dot product
            let mut sum = 0.0f32;
            for l in 0..k {
                sum += a[[i, l]] * b[[l, j]];
            }

            // Add bias
            sum += bias[j];

            // Apply GELU activation
            // GELU(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
            output[[i, j]] = gelu(sum);
        }
    }

    Ok(())
}

/// GELU activation function (approximation)
#[inline]
fn gelu(x: f32) -> f32 {
    const SQRT_2_OVER_PI: f32 = 0.7978845608;
    const COEFF: f32 = 0.044715;

    let x3 = x * x * x;
    let inner = SQRT_2_OVER_PI * (x + COEFF * x3);
    0.5 * x * (1.0 + inner.tanh())
}

/// Fused GEMM + Bias + ReLU (simpler, faster)
pub fn gemm_bias_relu_fused(
    a: ArrayView2<f32>,
    b: ArrayView2<f32>,
    bias: &[f32],
    mut output: ArrayViewMut2<f32>,
) -> Result<()> {
    let m = a.nrows();
    let k = a.ncols();
    let n = b.ncols();

    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for l in 0..k {
                sum += a[[i, l]] * b[[l, j]];
            }
            sum += bias[j];
            output[[i, j]] = sum.max(0.0); // ReLU
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_gemm_bias_gelu_fused() {
        let a = Array2::from_shape_fn((2, 3), |(i, j)| (i + j) as f32);
        let b = Array2::from_shape_fn((3, 2), |(i, j)| (i * 2 + j) as f32);
        let bias = vec![0.5, 1.0];
        let mut output = Array2::zeros((2, 2));

        gemm_bias_gelu_fused(a.view(), b.view(), &bias, output.view_mut()).unwrap();

        // Output should be finite and have correct shape
        assert!(output.iter().all(|&x| x.is_finite()));
        assert_eq!(output.shape(), &[2, 2]);
    }

    #[test]
    fn test_gelu() {
        // Test GELU properties
        assert!((gelu(0.0) - 0.0).abs() < 1e-6);
        assert!(gelu(1.0) > 0.8); // GELU(1) ≈ 0.84
        assert!(gelu(-1.0) < -0.1); // GELU(-1) ≈ -0.16
    }
}
