//! Attention kernels: MHA, GQA, ALiBi.

use ndarray::{Array2, ArrayView2};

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
pub(crate) fn attention_f32_legacy(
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
