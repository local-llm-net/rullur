//! CPU implementations of micro-operations

use ndarray::{Array2, ArrayView2, ArrayViewMut2};
use rullur_core::{Result, RullurError};

/// GEMM: C = alpha * A @ B + beta * C
pub fn gemm_f32(
    a: ArrayView2<f32>,
    b: ArrayView2<f32>,
    mut c: ArrayViewMut2<f32>,
    alpha: f32,
    beta: f32,
    trans_a: bool,
    trans_b: bool,
) -> Result<()> {
    // Get dimensions
    let (m, k_a) = if trans_a {
        (a.ncols(), a.nrows())
    } else {
        (a.nrows(), a.ncols())
    };

    let (k_b, n) = if trans_b {
        (b.ncols(), b.nrows())
    } else {
        (b.nrows(), b.ncols())
    };

    assert_eq!(k_a, k_b, "Inner dimensions must match for GEMM");
    assert_eq!(c.nrows(), m, "Output rows must match A rows");
    assert_eq!(c.ncols(), n, "Output cols must match B cols");

    // Handle transpose
    let a_mat = if trans_a { a.t().to_owned() } else { a.to_owned() };
    let b_mat = if trans_b { b.t().to_owned() } else { b.to_owned() };

    // Scale C by beta
    if beta != 0.0 {
        c.mapv_inplace(|x| x * beta);
    } else {
        c.fill(0.0);
    }

    // Compute: C += alpha * A @ B
    // This will use BLAS via ndarray-linalg
    let result = alpha * a_mat.dot(&b_mat);

    // Add to C
    c += &result;

    Ok(())
}

/// RMS Normalization (SIMD-optimized)
pub fn rms_norm_f32(x: ArrayView2<f32>, eps: f32) -> Array2<f32> {
    // Use SIMD-optimized version
    crate::simd::gemm::rmsnorm_f32(x, eps)
}

/// RoPE (Rotary Position Embedding)
pub fn rope_f32(
    q: ArrayView2<f32>,
    k: ArrayView2<f32>,
    theta: f32,
    rotary_dim: usize,
) -> (Array2<f32>, Array2<f32>) {
    let seq_len = q.nrows();
    let _hidden_dim = q.ncols();

    let mut q_out = q.to_owned();
    let mut k_out = k.to_owned();

    // Apply RoPE to the first rotary_dim dimensions
    for pos in 0..seq_len {
        for d in (0..rotary_dim).step_by(2) {
            let freq = 1.0 / theta.powf(d as f32 / rotary_dim as f32);
            let angle = pos as f32 * freq;

            let cos_val = angle.cos();
            let sin_val = angle.sin();

            // Rotate Q
            let q_0 = q_out[[pos, d]];
            let q_1 = q_out[[pos, d + 1]];
            q_out[[pos, d]] = q_0 * cos_val - q_1 * sin_val;
            q_out[[pos, d + 1]] = q_0 * sin_val + q_1 * cos_val;

            // Rotate K
            let k_0 = k_out[[pos, d]];
            let k_1 = k_out[[pos, d + 1]];
            k_out[[pos, d]] = k_0 * cos_val - k_1 * sin_val;
            k_out[[pos, d + 1]] = k_0 * sin_val + k_1 * cos_val;
        }
    }

    (q_out, k_out)
}

/// SwiGLU activation: swish(gate) * up
pub fn swiglu_f32(gate: ArrayView2<f32>, up: ArrayView2<f32>) -> Array2<f32> {
    assert_eq!(gate.dim(), up.dim(), "Gate and up must have same shape");

    let mut output = Array2::zeros(gate.dim());

    for ((i, j), &g) in gate.indexed_iter() {
        // Swish(x) = x * sigmoid(x)
        let sigmoid = 1.0 / (1.0 + (-g).exp());
        let swish = g * sigmoid;

        // SwiGLU = swish(gate) * up
        output[[i, j]] = swish * up[[i, j]];
    }

    output
}

/// Simple attention (non-flash, for testing)
pub fn attention_f32(
    q: ArrayView2<f32>,
    k: ArrayView2<f32>,
    v: ArrayView2<f32>,
    causal: bool,
) -> Array2<f32> {
    let seq_len = q.nrows();
    let head_dim = q.ncols();

    // Compute attention scores: Q @ K^T
    let k_t = k.t();
    let scores = q.dot(&k_t.to_owned());

    // Scale by sqrt(head_dim)
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores = scores * scale;

    // Apply causal mask if needed
    if causal {
        for i in 0..seq_len {
            for j in (i + 1)..seq_len {
                scores[[i, j]] = f32::NEG_INFINITY;
            }
        }
    }

    // Softmax
    let mut attn_weights = Array2::zeros((seq_len, seq_len));
    for i in 0..seq_len {
        let row = scores.row(i);
        let max_score = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

        let exp_sum: f32 = row.iter().map(|&s| (s - max_score).exp()).sum();

        for j in 0..seq_len {
            attn_weights[[i, j]] = (scores[[i, j]] - max_score).exp() / exp_sum;
        }
    }

    // Apply attention to values: attn_weights @ V
    attn_weights.dot(&v.to_owned())
}

/// Embedding lookup
/// token_ids: [batch*seq_len, 1] treated as indices (f32 converted to usize)
/// embedding_table: [vocab_size, hidden_size]
/// Returns: [batch*seq_len, hidden_size]
pub fn embedding_lookup_f32(
    token_ids: ArrayView2<f32>,
    embedding_table: ArrayView2<f32>,
    vocab_size: usize,
    hidden_size: usize,
) -> Result<Array2<f32>> {
    let batch_seq = token_ids.nrows();

    // Validate embedding table shape
    if embedding_table.nrows() != vocab_size || embedding_table.ncols() != hidden_size {
        return Err(RullurError::Backend(format!(
            "Embedding table shape mismatch: expected [{}, {}], got [{}, {}]",
            vocab_size,
            hidden_size,
            embedding_table.nrows(),
            embedding_table.ncols()
        )));
    }

    let mut output = Array2::zeros((batch_seq, hidden_size));

    for i in 0..batch_seq {
        // Get token ID (convert f32 to usize)
        let token_id = token_ids[[i, 0]] as usize;

        if token_id >= vocab_size {
            return Err(RullurError::Backend(format!(
                "Token ID {} out of range (vocab_size={})",
                token_id, vocab_size
            )));
        }

        // Copy embedding vector
        for j in 0..hidden_size {
            output[[i, j]] = embedding_table[[token_id, j]];
        }
    }

    Ok(output)
}

/// Elementwise binary operation
pub fn elementwise_binary_f32(
    a: ArrayView2<f32>,
    b: ArrayView2<f32>,
    op: rullur_micro_ops::BinaryOp,
) -> Result<Array2<f32>> {
    use rullur_micro_ops::BinaryOp;

    // Validate shapes match
    if a.dim() != b.dim() {
        return Err(RullurError::Backend(format!(
            "Elementwise operation requires matching shapes: got {:?} and {:?}",
            a.dim(),
            b.dim()
        )));
    }

    let result = match op {
        BinaryOp::Add => &a.to_owned() + &b.to_owned(),
        BinaryOp::Sub => &a.to_owned() - &b.to_owned(),
        BinaryOp::Mul => &a.to_owned() * &b.to_owned(),
        BinaryOp::Div => &a.to_owned() / &b.to_owned(),
    };

    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_gemm_identity() {
        // Test C = A @ I
        let a = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Array2::eye(3); // Identity matrix
        let mut c = Array2::zeros((2, 3));

        gemm_f32(a.view(), b.view(), c.view_mut(), 1.0, 0.0, false, false).unwrap();

        // C should equal A
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                assert!((c[[i, j]] - a[[i, j]]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_gemm_simple() {
        // Test simple 2x2 matrix multiplication
        let a = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap();
        let mut c = Array2::zeros((2, 2));

        gemm_f32(a.view(), b.view(), c.view_mut(), 1.0, 0.0, false, false).unwrap();

        // Expected: [[19, 22], [43, 50]]
        assert!((c[[0, 0]] - 19.0).abs() < 1e-5);
        assert!((c[[0, 1]] - 22.0).abs() < 1e-5);
        assert!((c[[1, 0]] - 43.0).abs() < 1e-5);
        assert!((c[[1, 1]] - 50.0).abs() < 1e-5);
    }

    #[test]
    fn test_rms_norm() {
        let x = Array2::from_shape_vec((2, 4), vec![
            1.0, 2.0, 3.0, 4.0,
            2.0, 4.0, 6.0, 8.0,
        ]).unwrap();

        let output = rms_norm_f32(x.view(), 1e-5);

        // Check that RMS is approximately 1
        for row in output.outer_iter() {
            let rms_squared: f32 = row.iter().map(|&v| v * v).sum::<f32>() / row.len() as f32;
            assert!((rms_squared.sqrt() - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn test_swiglu() {
        let gate = Array2::from_shape_vec((2, 2), vec![0.0, 1.0, -1.0, 2.0]).unwrap();
        let up = Array2::ones((2, 2));

        let output = swiglu_f32(gate.view(), up.view());

        // Check shapes match
        assert_eq!(output.dim(), gate.dim());

        // Check values are reasonable (between 0 and up values)
        for &val in output.iter() {
            assert!(val >= -1.0 && val <= 3.0);
        }
    }

    #[test]
    fn test_attention_shape() {
        let seq_len = 4;
        let head_dim = 8;

        let q = Array2::ones((seq_len, head_dim));
        let k = Array2::ones((seq_len, head_dim));
        let v = Array2::ones((seq_len, head_dim));

        let output = attention_f32(q.view(), k.view(), v.view(), false);

        assert_eq!(output.dim(), (seq_len, head_dim));
    }

    #[test]
    fn test_elementwise_add() {
        use rullur_micro_ops::BinaryOp;

        let a = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap();

        let result = elementwise_binary_f32(a.view(), b.view(), BinaryOp::Add).unwrap();

        // Expected: [[6, 8], [10, 12]]
        assert_eq!(result[[0, 0]], 6.0);
        assert_eq!(result[[0, 1]], 8.0);
        assert_eq!(result[[1, 0]], 10.0);
        assert_eq!(result[[1, 1]], 12.0);
    }

    #[test]
    fn test_elementwise_mul() {
        use rullur_micro_ops::BinaryOp;

        let a = Array2::from_shape_vec((2, 2), vec![2.0, 3.0, 4.0, 5.0]).unwrap();
        let b = Array2::from_shape_vec((2, 2), vec![2.0, 2.0, 2.0, 2.0]).unwrap();

        let result = elementwise_binary_f32(a.view(), b.view(), BinaryOp::Mul).unwrap();

        // Expected: [[4, 6], [8, 10]]
        assert_eq!(result[[0, 0]], 4.0);
        assert_eq!(result[[0, 1]], 6.0);
        assert_eq!(result[[1, 0]], 8.0);
        assert_eq!(result[[1, 1]], 10.0);
    }
}
