//! Scalar fallback implementations for fused operations
//!
//! These implementations serve as reference and fallback when SIMD is unavailable.

use ndarray::{ArrayView2, ArrayViewMut2};

/// Scalar implementation of fused RMSNorm + GEMM
///
/// This processes row-by-row to maintain cache locality even without SIMD.
pub fn rmsnorm_gemm_scalar(
    x: ArrayView2<f32>,
    weight: ArrayView2<f32>,
    mut output: ArrayViewMut2<f32>,
    eps: f32,
    alpha: f32,
    beta: f32,
) {
    let (batch, n_in) = x.dim();
    let n_out = weight.ncols();

    // Handle beta scaling of output
    if beta == 0.0 {
        output.fill(0.0);
    } else if beta != 1.0 {
        output.mapv_inplace(|v| v * beta);
    }

    // Process each row independently (cache-friendly)
    for i in 0..batch {
        // Step 1: Compute RMS for this row
        let mut sum_sq = 0.0f32;
        for j in 0..n_in {
            let val = x[[i, j]];
            sum_sq += val * val;
        }

        let mean_sq = sum_sq / n_in as f32;
        let rms = (mean_sq + eps).sqrt();
        let norm_scale = 1.0 / rms;

        // Step 2: Fused normalize + GEMM for this row
        // For each output column, compute dot product with normalized input
        for out_col in 0..n_out {
            let mut acc = 0.0f32;

            for k in 0..n_in {
                // Normalize on the fly (no intermediate storage)
                let x_norm = x[[i, k]] * norm_scale;

                // Accumulate: acc += x_norm * weight[k, out_col]
                acc += x_norm * weight[[k, out_col]];
            }

            // Write output with alpha scaling
            output[[i, out_col]] += alpha * acc;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_scalar_rmsnorm_gemm() {
        let x = Array2::from_shape_vec((2, 4), vec![
            1.0, 2.0, 3.0, 4.0,
            2.0, 4.0, 6.0, 8.0,
        ]).unwrap();

        let weight = Array2::from_shape_vec((4, 3), vec![
            1.0, 0.0, 0.0,
            0.0, 1.0, 0.0,
            0.0, 0.0, 1.0,
            0.0, 0.0, 0.0,
        ]).unwrap();

        let mut output = Array2::zeros((2, 3));

        rmsnorm_gemm_scalar(
            x.view(),
            weight.view(),
            output.view_mut(),
            1e-6,
            1.0,
            0.0,
        );

        // Verify non-zero output
        assert!(output.iter().any(|&v| v != 0.0));

        // Second row should have same pattern as first (scaled by RMS ratio)
        // Since second row is 2x first row, RMS is also 2x
        println!("Output:\n{}", output);
    }

    #[test]
    fn test_scalar_beta_scaling() {
        let x = Array2::ones((1, 2));
        let weight = Array2::ones((2, 2));
        let mut output = Array2::from_elem((1, 2), 10.0);

        rmsnorm_gemm_scalar(
            x.view(),
            weight.view(),
            output.view_mut(),
            1e-6,
            1.0,
            0.5,  // beta = 0.5
        );

        // Output should include 0.5 * 10.0 = 5.0 plus the GEMM result
        assert!(output[[0, 0]] > 5.0);
        assert!(output[[0, 1]] > 5.0);
    }
}
