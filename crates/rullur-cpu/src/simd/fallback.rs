//! Scalar fallback implementation (no SIMD)
//!
//! Used when no SIMD instructions are available or as a reference implementation.

use ndarray::{ArrayView2, ArrayViewMut2};

/// Scalar GEMM: C = alpha * A @ B + beta * C
pub fn gemm_f32_scalar(
    a: ArrayView2<f32>,
    b: ArrayView2<f32>,
    mut c: ArrayViewMut2<f32>,
    alpha: f32,
    beta: f32,
) {
    let m = a.nrows();
    let n = b.ncols();
    let k = a.ncols();

    // Scale C by beta
    if beta == 0.0 {
        c.fill(0.0);
    } else if beta != 1.0 {
        c.mapv_inplace(|x| x * beta);
    }

    // C += alpha * A @ B
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for p in 0..k {
                sum += a[[i, p]] * b[[p, j]];
            }
            c[[i, j]] += alpha * sum;
        }
    }
}

/// Scalar RMSNorm
pub fn rmsnorm_f32_scalar(x: ArrayView2<f32>, eps: f32) -> ndarray::Array2<f32> {
    let (rows, cols) = x.dim();
    let mut output = ndarray::Array2::zeros((rows, cols));

    for i in 0..rows {
        // Compute sum of squares
        let mut sum_sq = 0.0;
        for j in 0..cols {
            let val = x[[i, j]];
            sum_sq += val * val;
        }

        // Compute RMS
        let rms = (sum_sq / cols as f32).sqrt();
        let scale = 1.0 / (rms + eps);

        // Normalize
        for j in 0..cols {
            output[[i, j]] = x[[i, j]] * scale;
        }
    }

    output
}

/// Raw-slice GEMM fallback (used by SVE when intrinsics unavailable)
pub fn gemm_f32_fallback(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;
            for p in 0..k {
                sum += a[i * k + p] * b[p * n + j];
            }
            c[i * n + j] += sum;
        }
    }
}

/// Raw-slice RMSNorm fallback (used by SVE when intrinsics unavailable)
pub fn rmsnorm_f32_fallback(input: &[f32], weight: &[f32], output: &mut [f32], eps: f32) {
    let n = input.len();
    let mut sum_sq = 0.0;
    for &x in input.iter().take(n) {
        sum_sq += x * x;
    }
    let rms = (sum_sq / n as f32).sqrt();
    let scale = 1.0 / (rms + eps);
    for (out, (inp, w)) in output
        .iter_mut()
        .zip(input.iter().zip(weight.iter()))
        .take(n)
    {
        *out = *inp * *w * scale;
    }
}

/// Scalar GELU activation
pub fn gelu_f32_scalar(x: ArrayView2<f32>) -> ndarray::Array2<f32> {
    let sqrt_2_over_pi = (2.0_f32 / std::f32::consts::PI).sqrt();
    x.mapv(|v| {
        let inner = sqrt_2_over_pi * (v + 0.044715 * v.powi(3));
        0.5 * v * (1.0 + inner.tanh())
    })
}

/// Scalar SiLU activation
pub fn silu_f32_scalar(x: ArrayView2<f32>) -> ndarray::Array2<f32> {
    x.mapv(|v| {
        let sigmoid = 1.0 / (1.0 + (-v).exp());
        v * sigmoid
    })
}

/// Scalar SwiGLU activation
pub fn swiglu_f32_scalar(gate: ArrayView2<f32>, up: ArrayView2<f32>) -> ndarray::Array2<f32> {
    let mut output = ndarray::Array2::zeros(gate.dim());
    for ((i, j), &g) in gate.indexed_iter() {
        let sigmoid = 1.0 / (1.0 + (-g).exp());
        let swish = g * sigmoid;
        output[[i, j]] = swish * up[[i, j]];
    }
    output
}

/// Scalar Layer Normalization
pub fn layer_norm_f32_scalar(x: ArrayView2<f32>, eps: f32) -> ndarray::Array2<f32> {
    let (rows, cols) = x.dim();
    let mut output = ndarray::Array2::zeros((rows, cols));
    for i in 0..rows {
        let mean: f32 = x.row(i).iter().sum::<f32>() / cols as f32;
        let var: f32 = x.row(i).iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / cols as f32;
        let std = (var + eps).sqrt();
        for j in 0..cols {
            output[[i, j]] = (x[[i, j]] - mean) / std;
        }
    }
    output
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_gemm_scalar() {
        let a = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Array2::from_shape_vec((3, 2), vec![7.0, 8.0, 9.0, 10.0, 11.0, 12.0]).unwrap();
        let mut c = Array2::zeros((2, 2));

        gemm_f32_scalar(a.view(), b.view(), c.view_mut(), 1.0, 0.0);

        // Expected: [58, 64], [139, 154]
        assert!((c[[0, 0]] - 58.0).abs() < 1e-5);
        assert!((c[[0, 1]] - 64.0).abs() < 1e-5);
        assert!((c[[1, 0]] - 139.0).abs() < 1e-5);
        assert!((c[[1, 1]] - 154.0).abs() < 1e-5);
    }

    #[test]
    fn test_rmsnorm_scalar() {
        let x =
            Array2::from_shape_vec((2, 4), vec![1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0]).unwrap();

        let result = rmsnorm_f32_scalar(x.view(), 1e-6);

        // Check output shape
        assert_eq!(result.dim(), (2, 4));

        // Check that each row has approximately unit RMS
        for i in 0..2 {
            let mut sum_sq = 0.0;
            for j in 0..4 {
                let val = result[[i, j]];
                sum_sq += val * val;
            }
            let rms = (sum_sq / 4.0).sqrt();
            assert!((rms - 1.0).abs() < 0.1); // Approximately normalized
        }
    }
}
