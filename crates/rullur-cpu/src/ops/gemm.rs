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

/// Fused QKV projection split: split combined QKV columns into Q, K, V.
///
/// Input `qkv`: `[batch*seq, q_dim + k_dim + v_dim]` (row-major; a 3D
/// `[batch, seq, fused_dim]` tensor flattened to 2D by `get_tensor_f32`).
/// Supports GQA — `k_dim`/`v_dim` may differ from `q_dim` (LLaMA: Q=hidden,
/// K=V=kv_hidden, smaller). The CUDA split kernel (`split_qkv_kernel_fp32`)
/// uses the same `q_dim + k_dim + v_dim` column layout, so the two backends
/// agree on the fused-weight row order: Q rows, then K rows, then V rows.
pub fn fused_qkv_split_f32(
    qkv: ArrayView2<f32>,
    q_dim: usize,
    k_dim: usize,
    v_dim: usize,
) -> Result<(Array2<f32>, Array2<f32>, Array2<f32>)> {
    let (_rows, cols) = qkv.dim();
    let fused = q_dim + k_dim + v_dim;

    if cols != fused {
        return Err(RullurError::Backend(format!(
            "FusedQKV: expected {} cols ({}+{}+{}), got {}",
            fused, q_dim, k_dim, v_dim, cols
        )));
    }

    let q = qkv.slice(ndarray::s![.., 0..q_dim]).to_owned();
    let k = qkv.slice(ndarray::s![.., q_dim..q_dim + k_dim]).to_owned();
    let v = qkv.slice(ndarray::s![.., q_dim + k_dim..fused]).to_owned();

    Ok((q, k, v))
}

/// Fused MLP gate+up projection split: split the combined gate_up columns into
/// gate and up (the two equal-sized halves).
///
/// Input `gate_up`: `[batch*seq, 2*intermediate]` (row-major; a 3D
/// `[batch, seq, 2*intermediate]` tensor flattened to 2D by `get_tensor_f32`).
/// `gate` is the first `intermediate` columns, `up` the second `intermediate`
/// columns. The CUDA split kernel (`split_gate_up_kernel_fp32`) uses the same
/// `2*intermediate` column layout, so the two backends agree on the fused-weight
/// row order: gate rows, then up rows (see `model_loader::llama_fused_srcs`).
pub fn fused_gate_up_split_f32(
    gate_up: ArrayView2<f32>,
    intermediate: usize,
) -> Result<(Array2<f32>, Array2<f32>)> {
    let (_rows, cols) = gate_up.dim();
    let fused = 2 * intermediate;

    if cols != fused {
        return Err(RullurError::Backend(format!(
            "FusedGateUp: expected {} cols (2*{}), got {}",
            fused, intermediate, cols
        )));
    }

    let gate = gate_up.slice(ndarray::s![.., 0..intermediate]).to_owned();
    let up = gate_up
        .slice(ndarray::s![.., intermediate..fused])
        .to_owned();

    Ok((gate, up))
}
