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

/// RMS Normalization (SIMD-optimized)
pub fn rms_norm_f32(x: ArrayView2<f32>, eps: f32) -> Array2<f32> {
    // Use SIMD-optimized version
    crate::simd::gemm::rmsnorm_f32(x, eps)
}

/// Layer Normalization
/// Normalizes using mean and variance: y = (x - mean) / sqrt(var + eps)
/// Used by BLOOM, Falcon, and other architectures
pub fn layer_norm_f32(x: ArrayView2<f32>, eps: f32) -> Array2<f32> {
    let (rows, cols) = x.dim();
    let mut output = Array2::zeros((rows, cols));

    for i in 0..rows {
        // Compute mean
        let mean: f32 = x.row(i).iter().sum::<f32>() / cols as f32;

        // Compute variance
        let variance: f32 = x.row(i).iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / cols as f32;

        // Normalize
        let std = (variance + eps).sqrt();
        for j in 0..cols {
            output[[i, j]] = (x[[i, j]] - mean) / std;
        }
    }

    output
}

/// Layer Normalization with learnable scale (gamma) and bias (beta)
/// y = gamma * (x - mean) / sqrt(var + eps) + beta
pub fn layer_norm_affine_f32(
    x: ArrayView2<f32>,
    gamma: ArrayView2<f32>,
    beta: ArrayView2<f32>,
    eps: f32,
) -> Array2<f32> {
    let (rows, cols) = x.dim();
    let mut output = Array2::zeros((rows, cols));

    for i in 0..rows {
        // Compute mean
        let mean: f32 = x.row(i).iter().sum::<f32>() / cols as f32;

        // Compute variance
        let variance: f32 = x.row(i).iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / cols as f32;

        // Normalize with affine transform
        let std = (variance + eps).sqrt();
        for j in 0..cols {
            let normalized = (x[[i, j]] - mean) / std;
            output[[i, j]] = gamma[[0, j]] * normalized + beta[[0, j]];
        }
    }

    output
}

/// ALiBi (Attention with Linear Biases)
/// Computes position-dependent bias matrix for attention scores
/// Used by Falcon, BLOOM, and other ALiBi-based models
pub fn alibi_bias_f32(num_heads: usize, seq_len: usize) -> Array2<f32> {
    let mut bias = Array2::zeros((num_heads * seq_len, seq_len));

    // Compute slopes for each head
    // Slopes follow a geometric sequence: 2^(-8/num_heads), 2^(-16/num_heads), ...
    let base = 2.0_f32;
    let closest_power_of_2 = 2_usize.pow((num_heads as f32).log2().floor() as u32);

    for head in 0..num_heads {
        // Calculate slope for this head
        let slope = if closest_power_of_2 == num_heads {
            // Power of 2 heads: use regular geometric sequence
            base.powf(-((head + 1) as f32) * 8.0 / num_heads as f32)
        } else {
            // Non-power of 2: interpolate
            if head < closest_power_of_2 {
                base.powf(-((head + 1) as f32) * 8.0 / closest_power_of_2 as f32)
            } else {
                base.powf(
                    -((2 * (head - closest_power_of_2) + 1) as f32) * 8.0
                        / (2 * closest_power_of_2) as f32,
                )
            }
        };

        // Fill bias for this head
        for i in 0..seq_len {
            for j in 0..seq_len {
                // ALiBi bias is slope * (j - i) for causal attention
                // Negative distance means looking at future tokens (masked out anyway)
                let distance = j as i32 - i as i32;
                bias[[head * seq_len + i, j]] = slope * distance as f32;
            }
        }
    }

    bias
}

/// Apply ALiBi bias to attention scores
/// attention_scores: [num_heads * seq_len, seq_len]
/// Returns: attention_scores + alibi_bias
pub fn apply_alibi_f32(
    attention_scores: ArrayView2<f32>,
    num_heads: usize,
    seq_len: usize,
) -> Array2<f32> {
    let alibi = alibi_bias_f32(num_heads, seq_len);
    &attention_scores.to_owned() + &alibi
}

/// RoPE (Rotary Position Embedding) with head-aware rotation
///
/// Q: [seq_len, num_heads * head_dim]  (all heads concatenated)
/// K: [seq_len, num_kv_heads * head_dim]
/// rotary_dim: typically equals head_dim
///
/// Applies rotation independently within each head's dimensions.
pub fn rope_f32(
    q: ArrayView2<f32>,
    k: ArrayView2<f32>,
    theta: f32,
    rotary_dim: usize,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    start_pos: usize,
) -> (Array2<f32>, Array2<f32>) {
    let seq_len = q.nrows();
    let mut q_out = q.to_owned();
    let mut k_out = k.to_owned();

    for pos_idx in 0..seq_len {
        let pos = (start_pos + pos_idx) as f32;

        for h in 0..num_q_heads {
            let h_off = h * head_dim;
            for d in (0..rotary_dim.min(head_dim)).step_by(2) {
                let freq_idx = d as f32 / rotary_dim as f32;
                let freq = 1.0 / theta.powf(freq_idx);
                let angle = pos * freq;
                let cos_val = angle.cos();
                let sin_val = angle.sin();

                let q_0 = q_out[[pos_idx, h_off + d]];
                let q_1 = q_out[[pos_idx, h_off + d + 1]];
                q_out[[pos_idx, h_off + d]] = q_0 * cos_val - q_1 * sin_val;
                q_out[[pos_idx, h_off + d + 1]] = q_0 * sin_val + q_1 * cos_val;
            }
        }

        for h in 0..num_kv_heads {
            let h_off = h * head_dim;
            for d in (0..rotary_dim.min(head_dim)).step_by(2) {
                let freq_idx = d as f32 / rotary_dim as f32;
                let freq = 1.0 / theta.powf(freq_idx);
                let angle = pos * freq;
                let cos_val = angle.cos();
                let sin_val = angle.sin();

                let k_0 = k_out[[pos_idx, h_off + d]];
                let k_1 = k_out[[pos_idx, h_off + d + 1]];
                k_out[[pos_idx, h_off + d]] = k_0 * cos_val - k_1 * sin_val;
                k_out[[pos_idx, h_off + d + 1]] = k_0 * sin_val + k_1 * cos_val;
            }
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

/// Multi-head attention (MHA)
///
/// Q: [seq_len, num_heads * head_dim]  (all heads concatenated)
/// K: [seq_len, num_heads * head_dim]
/// V: [seq_len, num_heads * head_dim]
/// Output: [seq_len, num_heads * head_dim]
pub fn mha_f32(
    q: ArrayView2<f32>,
    k: ArrayView2<f32>,
    v: ArrayView2<f32>,
    num_heads: usize,
    head_dim: usize,
    causal: bool,
) -> Array2<f32> {
    let seq_len = q.nrows();
    let q_dim = q.ncols();
    let k_dim = k.ncols();
    let v_dim = v.ncols();

    assert_eq!(
        q_dim,
        num_heads * head_dim,
        "Q dim must equal num_heads * head_dim"
    );
    assert_eq!(
        k_dim,
        num_heads * head_dim,
        "K dim must equal num_heads * head_dim for MHA"
    );
    assert_eq!(
        v_dim,
        num_heads * head_dim,
        "V dim must equal num_heads * head_dim for MHA"
    );

    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut output = Array2::zeros((seq_len, num_heads * head_dim));

    for h in 0..num_heads {
        let h_off = h * head_dim;

        let q_h = q.slice(ndarray::s![.., h_off..h_off + head_dim]).to_owned();
        let k_h = k.slice(ndarray::s![.., h_off..h_off + head_dim]).to_owned();
        let v_h = v.slice(ndarray::s![.., h_off..h_off + head_dim]).to_owned();

        let scores = q_h.dot(&k_h.t()) * scale;

        let mut masked_scores = scores;
        if causal {
            for i in 0..seq_len {
                for j in (i + 1)..seq_len {
                    masked_scores[[i, j]] = f32::NEG_INFINITY;
                }
            }
        }

        let mut attn_weights = Array2::zeros((seq_len, seq_len));
        for i in 0..seq_len {
            let row = masked_scores.row(i);
            let max_score = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
            let exp_sum: f32 = row.iter().map(|&s| (s - max_score).exp()).sum();
            for j in 0..seq_len {
                attn_weights[[i, j]] = (masked_scores[[i, j]] - max_score).exp() / exp_sum;
            }
        }

        let head_out = attn_weights.dot(&v_h);

        for i in 0..seq_len {
            for d in 0..head_dim {
                output[[i, h_off + d]] = head_out[[i, d]];
            }
        }
    }

    output
}

/// Grouped-Query Attention (GQA)
///
/// Q: [seq_len, num_q_heads * head_dim]
/// K: [seq_len, num_kv_heads * head_dim]
/// V: [seq_len, num_kv_heads * head_dim]
/// Output: [seq_len, num_q_heads * head_dim]
///
/// When num_kv_heads == num_q_heads, this is equivalent to MHA.
/// When num_kv_heads == 1, this is MQA.
/// K/V heads are repeated (grouped) to match Q heads.
pub fn gqa_f32(
    q: ArrayView2<f32>,
    k: ArrayView2<f32>,
    v: ArrayView2<f32>,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    causal: bool,
) -> Array2<f32> {
    if num_q_heads == num_kv_heads {
        return mha_f32(q, k, v, num_q_heads, head_dim, causal);
    }

    let seq_len = q.nrows();
    let heads_per_kv = num_q_heads / num_kv_heads;
    assert_eq!(
        num_q_heads % num_kv_heads,
        0,
        "num_q_heads must be divisible by num_kv_heads"
    );

    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut output = Array2::zeros((seq_len, num_q_heads * head_dim));

    for kv_h in 0..num_kv_heads {
        let kv_off = kv_h * head_dim;
        let k_h = k
            .slice(ndarray::s![.., kv_off..kv_off + head_dim])
            .to_owned();
        let v_h = v
            .slice(ndarray::s![.., kv_off..kv_off + head_dim])
            .to_owned();

        for q_local in 0..heads_per_kv {
            let q_h = kv_h * heads_per_kv + q_local;
            let q_off = q_h * head_dim;
            let q_head = q.slice(ndarray::s![.., q_off..q_off + head_dim]).to_owned();

            let mut scores = q_head.dot(&k_h.t()) * scale;

            if causal {
                for i in 0..seq_len {
                    for j in (i + 1)..seq_len {
                        scores[[i, j]] = f32::NEG_INFINITY;
                    }
                }
            }

            let mut attn_weights = Array2::zeros((seq_len, seq_len));
            for i in 0..seq_len {
                let row = scores.row(i);
                let max_score = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exp_sum: f32 = row.iter().map(|&s| (s - max_score).exp()).sum();
                for j in 0..seq_len {
                    attn_weights[[i, j]] = (scores[[i, j]] - max_score).exp() / exp_sum;
                }
            }

            let head_out = attn_weights.dot(&v_h);

            for i in 0..seq_len {
                for d in 0..head_dim {
                    output[[i, q_off + d]] = head_out[[i, d]];
                }
            }
        }
    }

    output
}

#[allow(dead_code)]
fn attention_f32_legacy(
    q: ArrayView2<f32>,
    k: ArrayView2<f32>,
    v: ArrayView2<f32>,
    causal: bool,
) -> Array2<f32> {
    let seq_len = q.nrows();
    let head_dim = q.ncols();

    let k_t = k.t();
    let scores = q.dot(&k_t.to_owned());

    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut scores = scores * scale;

    if causal {
        for i in 0..seq_len {
            for j in (i + 1)..seq_len {
                scores[[i, j]] = f32::NEG_INFINITY;
            }
        }
    }

    let mut attn_weights = Array2::zeros((seq_len, seq_len));
    for i in 0..seq_len {
        let row = scores.row(i);
        let max_score = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let exp_sum: f32 = row.iter().map(|&s| (s - max_score).exp()).sum();
        for j in 0..seq_len {
            attn_weights[[i, j]] = (scores[[i, j]] - max_score).exp() / exp_sum;
        }
    }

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
    let batch_seq = token_ids.nrows() * token_ids.ncols();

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

    let mut out_idx = 0;
    for row in token_ids.rows() {
        for &tid in row.iter() {
            let token_id = tid as usize;
            if token_id >= vocab_size {
                return Err(RullurError::Backend(format!(
                    "Token ID {} out of range (vocab_size={})",
                    token_id, vocab_size
                )));
            }
            for j in 0..hidden_size {
                output[[out_idx, j]] = embedding_table[[token_id, j]];
            }
            out_idx += 1;
        }
    }

    Ok(output)
}

/// Embedding lookup with U32 token IDs
/// token_ids: [batch*seq_len, 1] as u32 indices
/// embedding_table: [vocab_size, hidden_size]
/// Returns: [batch*seq_len, hidden_size]
pub fn embedding_lookup_u32(
    token_ids: ArrayView2<u32>,
    embedding_table: ArrayView2<f32>,
    vocab_size: usize,
    hidden_size: usize,
) -> Result<Array2<f32>> {
    let batch_seq = token_ids.nrows() * token_ids.ncols();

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

    let mut out_idx = 0;
    for row in token_ids.rows() {
        for &tid in row.iter() {
            let token_id = tid as usize;
            if token_id >= vocab_size {
                return Err(RullurError::Backend(format!(
                    "Token ID {} out of range (vocab_size={})",
                    token_id, vocab_size
                )));
            }
            for j in 0..hidden_size {
                output[[out_idx, j]] = embedding_table[[token_id, j]];
            }
            out_idx += 1;
        }
    }

    Ok(output)
}

/// GELU activation function
/// Uses the approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
pub fn gelu_f32(x: ArrayView2<f32>) -> Array2<f32> {
    let sqrt_2_over_pi = (2.0_f32 / std::f32::consts::PI).sqrt();

    x.mapv(|v| {
        let inner = sqrt_2_over_pi * (v + 0.044715 * v.powi(3));
        0.5 * v * (1.0 + inner.tanh())
    })
}

/// ReLU activation function: max(0, x)
pub fn relu_f32(x: ArrayView2<f32>) -> Array2<f32> {
    x.mapv(|v| v.max(0.0))
}

/// SiLU (Swish) activation function: x * sigmoid(x)
pub fn silu_f32(x: ArrayView2<f32>) -> Array2<f32> {
    x.mapv(|v| {
        let sigmoid = 1.0 / (1.0 + (-v).exp());
        v * sigmoid
    })
}

/// Bias addition with broadcasting
/// input: [batch, seq, hidden] or [batch*seq, hidden]
/// bias: [1, hidden] or [hidden]
/// Returns: input + bias (broadcast along batch/seq dimensions)
pub fn bias_add_f32(input: ArrayView2<f32>, bias: ArrayView2<f32>) -> Result<Array2<f32>> {
    let (rows, cols) = input.dim();
    let bias_cols = bias.ncols();

    if cols != bias_cols {
        return Err(RullurError::Backend(format!(
            "Bias dimension mismatch: input has {} cols, bias has {}",
            cols, bias_cols
        )));
    }

    let mut output = input.to_owned();
    for i in 0..rows {
        for j in 0..cols {
            output[[i, j]] += bias[[0, j]];
        }
    }

    Ok(output)
}

/// Concatenate tensors along an axis
/// For axis=1 (column concatenation): [batch, a_cols] + [batch, b_cols] -> [batch, a_cols + b_cols]
pub fn concat_f32(a: ArrayView2<f32>, b: ArrayView2<f32>, axis: usize) -> Result<Array2<f32>> {
    match axis {
        0 => {
            // Row concatenation
            if a.ncols() != b.ncols() {
                return Err(RullurError::Backend(format!(
                    "Concat axis 0: column mismatch {} vs {}",
                    a.ncols(),
                    b.ncols()
                )));
            }
            let mut result = Array2::zeros((a.nrows() + b.nrows(), a.ncols()));
            for i in 0..a.nrows() {
                for j in 0..a.ncols() {
                    result[[i, j]] = a[[i, j]];
                }
            }
            for i in 0..b.nrows() {
                for j in 0..b.ncols() {
                    result[[a.nrows() + i, j]] = b[[i, j]];
                }
            }
            Ok(result)
        }
        1 => {
            // Column concatenation
            if a.nrows() != b.nrows() {
                return Err(RullurError::Backend(format!(
                    "Concat axis 1: row mismatch {} vs {}",
                    a.nrows(),
                    b.nrows()
                )));
            }
            let mut result = Array2::zeros((a.nrows(), a.ncols() + b.ncols()));
            for i in 0..a.nrows() {
                for j in 0..a.ncols() {
                    result[[i, j]] = a[[i, j]];
                }
                for j in 0..b.ncols() {
                    result[[i, a.ncols() + j]] = b[[i, j]];
                }
            }
            Ok(result)
        }
        _ => Err(RullurError::Backend(format!(
            "Concat: unsupported axis {} for 2D arrays",
            axis
        ))),
    }
}

/// Reshape tensor (view change, validates element count matches)
pub fn reshape_f32(
    input: ArrayView2<f32>,
    new_rows: usize,
    new_cols: usize,
) -> Result<Array2<f32>> {
    let total_elements = input.nrows() * input.ncols();
    let new_elements = new_rows * new_cols;

    if total_elements != new_elements {
        return Err(RullurError::Backend(format!(
            "Reshape: element count mismatch {} vs {}",
            total_elements, new_elements
        )));
    }

    // Flatten and reshape
    let flat: Vec<f32> = input.iter().cloned().collect();
    Array2::from_shape_vec((new_rows, new_cols), flat)
        .map_err(|e| RullurError::Backend(format!("Reshape failed: {}", e)))
}

/// Transpose 2D array
pub fn transpose_f32(input: ArrayView2<f32>) -> Array2<f32> {
    input.t().to_owned()
}

/// Split tensor along axis into n_splits equal parts
pub fn split_f32(input: ArrayView2<f32>, axis: usize, n_splits: usize) -> Result<Vec<Array2<f32>>> {
    match axis {
        0 => {
            if input.nrows() % n_splits != 0 {
                return Err(RullurError::Backend(format!(
                    "Split axis 0: {} rows not divisible by {}",
                    input.nrows(),
                    n_splits
                )));
            }
            let split_size = input.nrows() / n_splits;
            let mut results = Vec::with_capacity(n_splits);
            for i in 0..n_splits {
                let start = i * split_size;
                let slice = input.slice(ndarray::s![start..start + split_size, ..]);
                results.push(slice.to_owned());
            }
            Ok(results)
        }
        1 => {
            if input.ncols() % n_splits != 0 {
                return Err(RullurError::Backend(format!(
                    "Split axis 1: {} cols not divisible by {}",
                    input.ncols(),
                    n_splits
                )));
            }
            let split_size = input.ncols() / n_splits;
            let mut results = Vec::with_capacity(n_splits);
            for i in 0..n_splits {
                let start = i * split_size;
                let slice = input.slice(ndarray::s![.., start..start + split_size]);
                results.push(slice.to_owned());
            }
            Ok(results)
        }
        _ => Err(RullurError::Backend(format!(
            "Split: unsupported axis {} for 2D arrays",
            axis
        ))),
    }
}

/// Im2Col: Extract image patches for convolution/ViT
/// input: [batch, channels * height * width] (flattened)
/// Returns: [batch * num_patches, patch_size * patch_size * channels]
pub fn im2col_f32(
    input: ArrayView2<f32>,
    height: usize,
    width: usize,
    channels: usize,
    kernel_h: usize,
    kernel_w: usize,
    stride_h: usize,
    stride_w: usize,
    pad_h: usize,
    pad_w: usize,
) -> Result<Array2<f32>> {
    let batch_size = input.nrows();
    let expected_cols = channels * height * width;

    if input.ncols() != expected_cols {
        return Err(RullurError::Backend(format!(
            "Im2Col: expected {} cols ({}*{}*{}), got {}",
            expected_cols,
            channels,
            height,
            width,
            input.ncols()
        )));
    }

    let out_h = (height + 2 * pad_h - kernel_h) / stride_h + 1;
    let out_w = (width + 2 * pad_w - kernel_w) / stride_w + 1;
    let num_patches = out_h * out_w;
    let patch_size = kernel_h * kernel_w * channels;

    let mut output = Array2::zeros((batch_size * num_patches, patch_size));

    for b in 0..batch_size {
        for ph in 0..out_h {
            for pw in 0..out_w {
                let patch_idx = b * num_patches + ph * out_w + pw;
                let mut col_idx = 0;

                for c in 0..channels {
                    for kh in 0..kernel_h {
                        for kw in 0..kernel_w {
                            let h_in = ph * stride_h + kh;
                            let w_in = pw * stride_w + kw;

                            // Handle padding
                            let h_padded = h_in as i32 - pad_h as i32;
                            let w_padded = w_in as i32 - pad_w as i32;

                            if h_padded >= 0
                                && h_padded < height as i32
                                && w_padded >= 0
                                && w_padded < width as i32
                            {
                                let input_idx = c * height * width
                                    + h_padded as usize * width
                                    + w_padded as usize;
                                output[[patch_idx, col_idx]] = input[[b, input_idx]];
                            }
                            // Else: padding region, value stays 0

                            col_idx += 1;
                        }
                    }
                }
            }
        }
    }

    Ok(output)
}

// ==========================================
// POOLING OPERATIONS
// ==========================================

/// Mean pooling over sequence dimension
/// Input: [batch, seq_len, hidden_dim] -> Output: [batch, hidden_dim]
pub fn mean_pooling_f32(
    input: ArrayView2<f32>,
    seq_len: usize,
    hidden_dim: usize,
) -> Result<Array2<f32>> {
    let total_rows = input.nrows();
    let batch_size = total_rows / seq_len;

    if input.ncols() != hidden_dim {
        return Err(RullurError::Backend(format!(
            "MeanPooling: expected {} cols, got {}",
            hidden_dim,
            input.ncols()
        )));
    }

    let mut output = Array2::zeros((batch_size, hidden_dim));

    for b in 0..batch_size {
        for h in 0..hidden_dim {
            let mut sum = 0.0f32;
            for s in 0..seq_len {
                sum += input[[b * seq_len + s, h]];
            }
            output[[b, h]] = sum / seq_len as f32;
        }
    }

    Ok(output)
}

/// CLS token pooling (extract first token)
/// Input: [batch, seq_len, hidden_dim] -> Output: [batch, hidden_dim]
pub fn cls_pooling_f32(
    input: ArrayView2<f32>,
    seq_len: usize,
    hidden_dim: usize,
) -> Result<Array2<f32>> {
    let total_rows = input.nrows();
    let batch_size = total_rows / seq_len;

    if input.ncols() != hidden_dim {
        return Err(RullurError::Backend(format!(
            "CLSPooling: expected {} cols, got {}",
            hidden_dim,
            input.ncols()
        )));
    }

    let mut output = Array2::zeros((batch_size, hidden_dim));

    for b in 0..batch_size {
        // CLS token is at position 0 of each sequence
        for h in 0..hidden_dim {
            output[[b, h]] = input[[b * seq_len, h]];
        }
    }

    Ok(output)
}

/// Last token pooling (extract last token)
/// Input: [batch, seq_len, hidden_dim] -> Output: [batch, hidden_dim]
pub fn last_token_pooling_f32(
    input: ArrayView2<f32>,
    seq_len: usize,
    hidden_dim: usize,
) -> Result<Array2<f32>> {
    let total_rows = input.nrows();
    let batch_size = total_rows / seq_len;

    if input.ncols() != hidden_dim {
        return Err(RullurError::Backend(format!(
            "LastTokenPooling: expected {} cols, got {}",
            hidden_dim,
            input.ncols()
        )));
    }

    let mut output = Array2::zeros((batch_size, hidden_dim));

    for b in 0..batch_size {
        // Last token is at position seq_len-1 of each sequence
        let last_pos = b * seq_len + seq_len - 1;
        for h in 0..hidden_dim {
            output[[b, h]] = input[[last_pos, h]];
        }
    }

    Ok(output)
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

/// Matryoshka dimension slicing (truncate embeddings)
/// Input: [batch, full_dim] -> Output: [batch, target_dim]
pub fn matryoshka_slice_f32(input: ArrayView2<f32>, target_dim: usize) -> Result<Array2<f32>> {
    let (batch, full_dim) = input.dim();

    if target_dim > full_dim {
        return Err(RullurError::Backend(format!(
            "MatryoshkaSlice: target_dim {} > full_dim {}",
            target_dim, full_dim
        )));
    }

    let mut output = Array2::zeros((batch, target_dim));

    for b in 0..batch {
        for d in 0..target_dim {
            output[[b, d]] = input[[b, d]];
        }
    }

    Ok(output)
}

/// Partial RoPE (applies rotation to only a fraction of dimensions per-head)
/// Used by GPT-NeoX which rotates only 25% of dimensions
pub fn partial_rope_f32(
    q: ArrayView2<f32>,
    k: ArrayView2<f32>,
    theta: f32,
    rotary_dim: usize,
    rotary_pct: f32,
    num_q_heads: usize,
    num_kv_heads: usize,
    head_dim: usize,
    start_pos: usize,
) -> (Array2<f32>, Array2<f32>) {
    let seq_len = q.nrows();
    let actual_rotary_dim = ((head_dim as f32 * rotary_pct) as usize).min(rotary_dim);
    let actual_rotary_dim = (actual_rotary_dim / 2) * 2;

    let mut q_out = q.to_owned();
    let mut k_out = k.to_owned();

    for pos_idx in 0..seq_len {
        let pos = (start_pos + pos_idx) as f32;

        for h in 0..num_q_heads {
            let h_off = h * head_dim;
            for d in (0..actual_rotary_dim).step_by(2) {
                let freq = 1.0 / theta.powf(d as f32 / actual_rotary_dim as f32);
                let angle = pos * freq;
                let cos_val = angle.cos();
                let sin_val = angle.sin();

                let q_0 = q_out[[pos_idx, h_off + d]];
                let q_1 = q_out[[pos_idx, h_off + d + 1]];
                q_out[[pos_idx, h_off + d]] = q_0 * cos_val - q_1 * sin_val;
                q_out[[pos_idx, h_off + d + 1]] = q_0 * sin_val + q_1 * cos_val;
            }
        }

        for h in 0..num_kv_heads {
            let h_off = h * head_dim;
            for d in (0..actual_rotary_dim).step_by(2) {
                let freq = 1.0 / theta.powf(d as f32 / actual_rotary_dim as f32);
                let angle = pos * freq;
                let cos_val = angle.cos();
                let sin_val = angle.sin();

                let k_0 = k_out[[pos_idx, h_off + d]];
                let k_1 = k_out[[pos_idx, h_off + d + 1]];
                k_out[[pos_idx, h_off + d]] = k_0 * cos_val - k_1 * sin_val;
                k_out[[pos_idx, h_off + d + 1]] = k_0 * sin_val + k_1 * cos_val;
            }
        }
    }

    (q_out, k_out)
}

/// Fused QKV projection: split combined QKV weights and compute attention
/// Input QKV: [batch*seq, 3*hidden] -> Q, K, V each [batch*seq, hidden]
pub fn fused_qkv_split_f32(
    qkv: ArrayView2<f32>,
    hidden_size: usize,
) -> Result<(Array2<f32>, Array2<f32>, Array2<f32>)> {
    let (rows, cols) = qkv.dim();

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

/// Elementwise binary operation
pub fn elementwise_binary_f32(
    a: ArrayView2<f32>,
    b: ArrayView2<f32>,
    op: rullur_micro_ops::BinaryOp,
) -> Result<Array2<f32>> {
    use rullur_micro_ops::BinaryOp;

    // Support broadcasting: if one operand has shape [1, hidden] and the other
    // has [seq_len, hidden], broadcast the singleton dimension.
    let (a_rows, a_cols) = a.dim();
    let (b_rows, b_cols) = b.dim();

    if a_cols != b_cols {
        return Err(RullurError::Backend(format!(
            "Elementwise operation requires matching column dimensions: got {:?} and {:?}",
            a.dim(),
            b.dim()
        )));
    }

    let out_rows = a_rows.max(b_rows);
    let out_cols = a_cols;

    let broadcast_a = a_rows == 1 && b_rows > 1;
    let broadcast_b = b_rows == 1 && a_rows > 1;

    if a.dim() == b.dim() {
        let result = match op {
            BinaryOp::Add => &a.to_owned() + &b.to_owned(),
            BinaryOp::Sub => &a.to_owned() - &b.to_owned(),
            BinaryOp::Mul => &a.to_owned() * &b.to_owned(),
            BinaryOp::Div => &a.to_owned() / &b.to_owned(),
        };
        Ok(result)
    } else if broadcast_a || broadcast_b {
        let mut result = Array2::zeros((out_rows, out_cols));
        match op {
            BinaryOp::Add => {
                for i in 0..out_rows {
                    let a_row = if broadcast_a { 0 } else { i };
                    let b_row = if broadcast_b { 0 } else { i };
                    for j in 0..out_cols {
                        result[[i, j]] = a[[a_row, j]] + b[[b_row, j]];
                    }
                }
            }
            BinaryOp::Sub => {
                for i in 0..out_rows {
                    let a_row = if broadcast_a { 0 } else { i };
                    let b_row = if broadcast_b { 0 } else { i };
                    for j in 0..out_cols {
                        result[[i, j]] = a[[a_row, j]] - b[[b_row, j]];
                    }
                }
            }
            BinaryOp::Mul => {
                for i in 0..out_rows {
                    let a_row = if broadcast_a { 0 } else { i };
                    let b_row = if broadcast_b { 0 } else { i };
                    for j in 0..out_cols {
                        result[[i, j]] = a[[a_row, j]] * b[[b_row, j]];
                    }
                }
            }
            BinaryOp::Div => {
                for i in 0..out_rows {
                    let a_row = if broadcast_a { 0 } else { i };
                    let b_row = if broadcast_b { 0 } else { i };
                    for j in 0..out_cols {
                        result[[i, j]] = a[[a_row, j]] / b[[b_row, j]];
                    }
                }
            }
        }
        Ok(result)
    } else {
        Err(RullurError::Backend(format!(
            "Elementwise operation requires matching or broadcastable shapes: got {:?} and {:?}",
            a.dim(),
            b.dim()
        )))
    }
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
        let x =
            Array2::from_shape_vec((2, 4), vec![1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0]).unwrap();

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
    fn test_mha_shape() {
        let seq_len = 4;
        let num_heads = 2;
        let head_dim = 8;
        let hidden = num_heads * head_dim;

        // Q, K, V all [seq_len, hidden] (all heads concatenated)
        let q = Array2::ones((seq_len, hidden));
        let k = Array2::ones((seq_len, hidden));
        let v = Array2::ones((seq_len, hidden));

        let output = mha_f32(q.view(), k.view(), v.view(), num_heads, head_dim, false);

        assert_eq!(output.dim(), (seq_len, hidden));
    }

    #[test]
    fn test_gqa_shape() {
        let seq_len = 4;
        let num_q_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 8;
        let q_dim = num_q_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let q = Array2::ones((seq_len, q_dim));
        let k = Array2::ones((seq_len, kv_dim));
        let v = Array2::ones((seq_len, kv_dim));

        let output = gqa_f32(
            q.view(),
            k.view(),
            v.view(),
            num_q_heads,
            num_kv_heads,
            head_dim,
            true,
        );

        assert_eq!(output.dim(), (seq_len, q_dim));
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

    #[test]
    fn test_gelu() {
        let x = Array2::from_shape_vec((2, 2), vec![0.0, 1.0, -1.0, 2.0]).unwrap();
        let output = gelu_f32(x.view());

        // GELU(0) ≈ 0
        assert!(output[[0, 0]].abs() < 1e-5);
        // GELU(1) ≈ 0.841
        assert!((output[[0, 1]] - 0.841).abs() < 0.01);
        // GELU(-1) ≈ -0.159
        assert!((output[[1, 0]] - (-0.159)).abs() < 0.01);
    }

    #[test]
    fn test_relu() {
        let x = Array2::from_shape_vec((2, 2), vec![0.0, 1.0, -1.0, 2.0]).unwrap();
        let output = relu_f32(x.view());

        assert_eq!(output[[0, 0]], 0.0);
        assert_eq!(output[[0, 1]], 1.0);
        assert_eq!(output[[1, 0]], 0.0);
        assert_eq!(output[[1, 1]], 2.0);
    }

    #[test]
    fn test_silu() {
        let x = Array2::from_shape_vec((2, 2), vec![0.0, 1.0, -1.0, 2.0]).unwrap();
        let output = silu_f32(x.view());

        // SiLU(0) = 0 * sigmoid(0) = 0 * 0.5 = 0
        assert!(output[[0, 0]].abs() < 1e-5);
        // SiLU(1) = 1 * sigmoid(1) ≈ 0.731
        assert!((output[[0, 1]] - 0.731).abs() < 0.01);
    }

    #[test]
    fn test_bias_add() {
        let input = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let bias = Array2::from_shape_vec((1, 3), vec![0.1, 0.2, 0.3]).unwrap();

        let output = bias_add_f32(input.view(), bias.view()).unwrap();

        assert!((output[[0, 0]] - 1.1).abs() < 1e-5);
        assert!((output[[0, 1]] - 2.2).abs() < 1e-5);
        assert!((output[[1, 2]] - 6.3).abs() < 1e-5);
    }

    #[test]
    fn test_concat_axis1() {
        let a = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = Array2::from_shape_vec((2, 3), vec![5.0, 6.0, 7.0, 8.0, 9.0, 10.0]).unwrap();

        let output = concat_f32(a.view(), b.view(), 1).unwrap();

        assert_eq!(output.dim(), (2, 5));
        assert_eq!(output[[0, 0]], 1.0);
        assert_eq!(output[[0, 2]], 5.0);
        assert_eq!(output[[1, 4]], 10.0);
    }

    #[test]
    fn test_concat_axis0() {
        let a = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Array2::from_shape_vec((1, 3), vec![7.0, 8.0, 9.0]).unwrap();

        let output = concat_f32(a.view(), b.view(), 0).unwrap();

        assert_eq!(output.dim(), (3, 3));
        assert_eq!(output[[2, 0]], 7.0);
    }

    #[test]
    fn test_reshape() {
        let input = Array2::from_shape_vec(
            (2, 6),
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
        )
        .unwrap();

        let output = reshape_f32(input.view(), 3, 4).unwrap();

        assert_eq!(output.dim(), (3, 4));
        assert_eq!(output[[0, 0]], 1.0);
        assert_eq!(output[[2, 3]], 12.0);
    }

    #[test]
    fn test_transpose() {
        let input = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();

        let output = transpose_f32(input.view());

        assert_eq!(output.dim(), (3, 2));
        assert_eq!(output[[0, 0]], 1.0);
        assert_eq!(output[[0, 1]], 4.0);
        assert_eq!(output[[2, 0]], 3.0);
    }

    #[test]
    fn test_split_axis1() {
        let input = Array2::from_shape_vec(
            (2, 6),
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
        )
        .unwrap();

        let splits = split_f32(input.view(), 1, 3).unwrap();

        assert_eq!(splits.len(), 3);
        assert_eq!(splits[0].dim(), (2, 2));
        assert_eq!(splits[0][[0, 0]], 1.0);
        assert_eq!(splits[1][[0, 0]], 3.0);
        assert_eq!(splits[2][[1, 1]], 12.0);
    }

    #[test]
    fn test_mean_pooling() {
        // 2 batches, 3 tokens each, 4 hidden dims
        let input = Array2::from_shape_vec(
            (6, 4),
            vec![
                1.0, 2.0, 3.0, 4.0, // batch 0, token 0
                2.0, 4.0, 6.0, 8.0, // batch 0, token 1
                3.0, 6.0, 9.0, 12.0, // batch 0, token 2
                10.0, 20.0, 30.0, 40.0, // batch 1, token 0
                20.0, 40.0, 60.0, 80.0, // batch 1, token 1
                30.0, 60.0, 90.0, 120.0, // batch 1, token 2
            ],
        )
        .unwrap();

        let output = mean_pooling_f32(input.view(), 3, 4).unwrap();

        assert_eq!(output.dim(), (2, 4));
        // Batch 0: mean of [1,2,3], [2,4,6], [3,6,9], [4,8,12] = [2, 4, 6, 8]
        assert_eq!(output[[0, 0]], 2.0);
        assert_eq!(output[[0, 1]], 4.0);
    }

    #[test]
    fn test_cls_pooling() {
        // 2 batches, 3 tokens each, 4 hidden dims
        let input = Array2::from_shape_vec(
            (6, 4),
            vec![
                1.0, 2.0, 3.0, 4.0, // batch 0, token 0 (CLS)
                2.0, 4.0, 6.0, 8.0, // batch 0, token 1
                3.0, 6.0, 9.0, 12.0, // batch 0, token 2
                10.0, 20.0, 30.0, 40.0, // batch 1, token 0 (CLS)
                20.0, 40.0, 60.0, 80.0, // batch 1, token 1
                30.0, 60.0, 90.0, 120.0, // batch 1, token 2
            ],
        )
        .unwrap();

        let output = cls_pooling_f32(input.view(), 3, 4).unwrap();

        assert_eq!(output.dim(), (2, 4));
        // Should be first token of each batch
        assert_eq!(output[[0, 0]], 1.0);
        assert_eq!(output[[1, 0]], 10.0);
    }

    #[test]
    fn test_last_token_pooling() {
        // 2 batches, 3 tokens each, 4 hidden dims
        let input = Array2::from_shape_vec(
            (6, 4),
            vec![
                1.0, 2.0, 3.0, 4.0, // batch 0, token 0
                2.0, 4.0, 6.0, 8.0, // batch 0, token 1
                3.0, 6.0, 9.0, 12.0, // batch 0, token 2 (last)
                10.0, 20.0, 30.0, 40.0, // batch 1, token 0
                20.0, 40.0, 60.0, 80.0, // batch 1, token 1
                30.0, 60.0, 90.0, 120.0, // batch 1, token 2 (last)
            ],
        )
        .unwrap();

        let output = last_token_pooling_f32(input.view(), 3, 4).unwrap();

        assert_eq!(output.dim(), (2, 4));
        // Should be last token of each batch
        assert_eq!(output[[0, 0]], 3.0);
        assert_eq!(output[[1, 0]], 30.0);
    }

    #[test]
    fn test_l2_normalize() {
        let input = Array2::from_shape_vec(
            (2, 3),
            vec![
                3.0, 4.0, 0.0, // norm = 5
                1.0, 0.0, 0.0, // norm = 1
            ],
        )
        .unwrap();

        let output = l2_normalize_f32(input.view(), 1e-6);

        assert_eq!(output.dim(), (2, 3));
        // First row: [3/5, 4/5, 0] = [0.6, 0.8, 0]
        assert!((output[[0, 0]] - 0.6).abs() < 1e-5);
        assert!((output[[0, 1]] - 0.8).abs() < 1e-5);
        // Second row: [1, 0, 0]
        assert!((output[[1, 0]] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_matryoshka_slice() {
        let input = Array2::from_shape_vec(
            (2, 6),
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
        )
        .unwrap();

        let output = matryoshka_slice_f32(input.view(), 4).unwrap();

        assert_eq!(output.dim(), (2, 4));
        assert_eq!(output[[0, 0]], 1.0);
        assert_eq!(output[[0, 3]], 4.0);
        assert_eq!(output[[1, 0]], 7.0);
    }

    #[test]
    fn test_partial_rope() {
        let num_heads = 2;
        let head_dim = 4;
        let q = Array2::from_shape_vec((4, 8), (0..32).map(|i| i as f32).collect()).unwrap();
        let k = Array2::from_shape_vec((4, 8), (0..32).map(|i| i as f32 + 0.5).collect()).unwrap();

        let (q_out, k_out) = partial_rope_f32(
            q.view(),
            k.view(),
            10000.0,
            8,
            0.25,
            num_heads,
            num_heads,
            head_dim,
            0,
        );

        assert_eq!(q_out.dim(), (4, 8));
        assert_eq!(k_out.dim(), (4, 8));
    }

    #[test]
    fn test_rope_head_aware() {
        let num_heads = 2;
        let num_kv_heads = 1;
        let head_dim = 4;
        let seq_len = 2;
        let q = Array2::zeros((seq_len, num_heads * head_dim));
        let k = Array2::zeros((seq_len, num_kv_heads * head_dim));

        let (q_out, k_out) = rope_f32(
            q.view(),
            k.view(),
            10000.0,
            head_dim,
            num_heads,
            num_kv_heads,
            head_dim,
            0,
        );

        assert_eq!(q_out.dim(), (seq_len, num_heads * head_dim));
        assert_eq!(k_out.dim(), (seq_len, num_kv_heads * head_dim));
    }

    #[test]
    fn test_fused_qkv_split() {
        // batch*seq = 2, hidden = 4, so QKV = 12
        let qkv = Array2::from_shape_vec(
            (2, 12),
            vec![
                1.0, 2.0, 3.0, 4.0, // Q
                5.0, 6.0, 7.0, 8.0, // K
                9.0, 10.0, 11.0, 12.0, // V
                13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0,
            ],
        )
        .unwrap();

        let (q, k, v) = fused_qkv_split_f32(qkv.view(), 4).unwrap();

        assert_eq!(q.dim(), (2, 4));
        assert_eq!(k.dim(), (2, 4));
        assert_eq!(v.dim(), (2, 4));
        assert_eq!(q[[0, 0]], 1.0);
        assert_eq!(k[[0, 0]], 5.0);
        assert_eq!(v[[0, 0]], 9.0);
    }
}
