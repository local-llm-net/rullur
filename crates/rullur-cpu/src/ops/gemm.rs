//! GEMM and fused QKV projection.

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
    let a_mat = if trans_a {
        a.t().to_owned()
    } else {
        a.to_owned()
    };
    let b_mat = if trans_b {
        b.t().to_owned()
    } else {
        b.to_owned()
    };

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

/// Fused QKV projection: split combined QKV weights and compute attention
/// Input QKV: [batch*seq, 3*hidden] -> Q, K, V each [batch*seq, hidden]
pub fn fused_qkv_split_f32(
    qkv: ArrayView2<f32>,
    hidden_size: usize,
) -> Result<(Array2<f32>, Array2<f32>, Array2<f32>)> {
    let (_rows, cols) = qkv.dim();

    if cols != 3 * hidden_size {
        return Err(RullurError::Backend(format!(
            "FusedQKV: expected {} cols (3*{}), got {}",
            3 * hidden_size,
            hidden_size,
            cols
        )));
    }

    let q = qkv.slice(ndarray::s![.., 0..hidden_size]).to_owned();
    let k = qkv
        .slice(ndarray::s![.., hidden_size..2 * hidden_size])
        .to_owned();
    let v = qkv
        .slice(ndarray::s![.., 2 * hidden_size..3 * hidden_size])
        .to_owned();

    Ok((q, k, v))
}
