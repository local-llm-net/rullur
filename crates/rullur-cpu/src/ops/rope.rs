//! Rotary position embedding (full and partial).

use ndarray::{Array2, ArrayView2};

/// RoPE (Rotary Position Embedding) with head-aware rotation
///
/// Q: [seq_len, num_heads * head_dim]  (all heads concatenated)
/// K: [seq_len, num_kv_heads * head_dim]
/// rotary_dim: typically equals head_dim
///
/// Applies rotation independently within each head's dimensions.
#[allow(clippy::too_many_arguments)]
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

    // HF "rotate_half" RoPE (Qwen2/LLaMA): rotate element j with element
    // j + rotary_dim/2 (the two halves), NOT adjacent pairs (2j, 2j+1). The old
    // interleaved (GPT-J/NeoX) pairing is numerically wrong for HF checkpoints —
    // see docs/findings/QWEN_FORWARD_NUMERICS.md + DECISIONS D034 (the CUDA
    // kernels were fixed in the same change to keep CPU/CUDA consistent).
    let half = rotary_dim.min(head_dim) / 2;
    for pos_idx in 0..seq_len {
        let pos = (start_pos + pos_idx) as f32;

        for h in 0..num_q_heads {
            let h_off = h * head_dim;
            for j in 0..half {
                // freq for pair j matches the old `d = 2j` indexing: 2j/rotary_dim.
                let freq = 1.0 / theta.powf((2 * j) as f32 / rotary_dim as f32);
                let angle = pos * freq;
                let cos_val = angle.cos();
                let sin_val = angle.sin();

                let q_0 = q_out[[pos_idx, h_off + j]];
                let q_1 = q_out[[pos_idx, h_off + j + half]];
                q_out[[pos_idx, h_off + j]] = q_0 * cos_val - q_1 * sin_val;
                q_out[[pos_idx, h_off + j + half]] = q_1 * cos_val + q_0 * sin_val;
            }
        }

        for h in 0..num_kv_heads {
            let h_off = h * head_dim;
            for j in 0..half {
                let freq = 1.0 / theta.powf((2 * j) as f32 / rotary_dim as f32);
                let angle = pos * freq;
                let cos_val = angle.cos();
                let sin_val = angle.sin();

                let k_0 = k_out[[pos_idx, h_off + j]];
                let k_1 = k_out[[pos_idx, h_off + j + half]];
                k_out[[pos_idx, h_off + j]] = k_0 * cos_val - k_1 * sin_val;
                k_out[[pos_idx, h_off + j + half]] = k_1 * cos_val + k_0 * sin_val;
            }
        }
    }

    (q_out, k_out)
}

/// Partial RoPE (applies rotation to only a fraction of dimensions per-head)
/// Used by GPT-NeoX which rotates only 25% of dimensions
#[allow(clippy::too_many_arguments)]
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
