//! Perceiver Resampler Operations (CPU implementation)
//!
//! Implements Flamingo-style perceiver resampler for reducing token counts
//! in multi-modal models.

use ndarray::{Array2, Array3, ArrayView3};
use rullur_core::{Result, RullurError};

/// Perceiver Resampler: Reduce token count using cross-attention
///
/// Reduces visual/audio tokens (e.g., 196 patches) to a fixed number of
/// learned queries (e.g., 64 tokens) using cross-attention.
///
/// # Arguments
/// * `input` - Input tokens [batch, num_tokens_in, dim]
/// * `num_queries` - Number of output queries (e.g., 64)
/// * `num_heads` - Number of attention heads
/// * `num_layers` - Number of resampler layers
///
/// # Returns
/// Resampled tokens [batch, num_queries, dim]
pub fn perceiver_resample(
    input: ArrayView3<f32>,
    num_queries: usize,
    num_heads: usize,
    num_layers: usize,
) -> Result<Array3<f32>> {
    let (batch, num_tokens_in, dim) = input.dim();

    if dim % num_heads != 0 {
        return Err(RullurError::InvalidRequest(format!(
            "Dimension {} must be divisible by num_heads {}",
            dim, num_heads
        )));
    }

    let head_dim = dim / num_heads;

    // Initialize learned queries (in practice, these are trained parameters)
    // For demo, we'll initialize them randomly
    let queries = Array3::from_shape_fn((batch, num_queries, dim), |(b, q, d)| {
        ((b + q + d) as f32 * 0.01).sin()
    });

    let mut output = queries;

    // Apply multiple resampler layers
    for _layer in 0..num_layers {
        output = perceiver_layer(
            output.view(),
            input.view(),
            num_heads,
            head_dim,
        )?;
    }

    Ok(output)
}

/// Single perceiver layer with cross-attention
fn perceiver_layer(
    queries: ArrayView3<f32>,
    context: ArrayView3<f32>,
    num_heads: usize,
    head_dim: usize,
) -> Result<Array3<f32>> {
    let (batch, num_queries, dim) = queries.dim();
    let (_batch, num_context, _dim) = context.dim();

    // 1. Cross-attention: queries attend to context
    let attn_output = cross_attention(
        queries.view(),
        context.view(),
        num_heads,
        head_dim,
    )?;

    // 2. Add & Norm (simplified - just add for now)
    let mut residual = queries.to_owned();
    for b in 0..batch {
        for q in 0..num_queries {
            for d in 0..dim {
                residual[[b, q, d]] += attn_output[[b, q, d]];
            }
        }
    }

    // 3. FFN (feedforward network)
    let ffn_output = ffn(residual.view())?;

    // 4. Add & Norm
    let mut final_output = residual;
    for b in 0..batch {
        for q in 0..num_queries {
            for d in 0..dim {
                final_output[[b, q, d]] += ffn_output[[b, q, d]];
            }
        }
    }

    Ok(final_output)
}

/// Cross-attention: queries attend to context (keys/values)
fn cross_attention(
    queries: ArrayView3<f32>,
    context: ArrayView3<f32>,
    num_heads: usize,
    head_dim: usize,
) -> Result<Array3<f32>> {
    let (batch, num_queries, dim) = queries.dim();
    let (_batch, num_context, _dim) = context.dim();

    // Simplified cross-attention (no learned projection matrices for demo)
    // Q = queries, K = V = context

    let mut output = Array3::zeros((batch, num_queries, dim));

    for b in 0..batch {
        for h in 0..num_heads {
            let head_offset = h * head_dim;

            // Extract head
            let q_head = queries
                .slice(ndarray::s![b, .., head_offset..head_offset + head_dim])
                .to_owned();
            let k_head = context
                .slice(ndarray::s![b, .., head_offset..head_offset + head_dim])
                .to_owned();
            let v_head = context
                .slice(ndarray::s![b, .., head_offset..head_offset + head_dim])
                .to_owned();

            // Compute attention scores: Q @ K^T
            let scores = q_head.dot(&k_head.t());

            // Scale
            let scale = 1.0 / (head_dim as f32).sqrt();
            let mut scores = scores * scale;

            // Softmax over context dimension
            let mut attn_weights = Array2::zeros((num_queries, num_context));
            for i in 0..num_queries {
                let row = scores.row(i);
                let max_score = row.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exp_sum: f32 = row.iter().map(|&s| (s - max_score).exp()).sum();

                for j in 0..num_context {
                    attn_weights[[i, j]] = (scores[[i, j]] - max_score).exp() / exp_sum;
                }
            }

            // Apply attention to values: attn_weights @ V
            let head_output = attn_weights.dot(&v_head);

            // Write back to output
            for i in 0..num_queries {
                for d in 0..head_dim {
                    output[[b, i, head_offset + d]] = head_output[[i, d]];
                }
            }
        }
    }

    Ok(output)
}

/// Simple feedforward network
fn ffn(input: ArrayView3<f32>) -> Result<Array3<f32>> {
    let (batch, num_tokens, dim) = input.dim();

    // FFN: Linear -> GELU -> Linear
    // Simplified: just apply GELU activation
    let mut output = input.to_owned();

    for b in 0..batch {
        for t in 0..num_tokens {
            for d in 0..dim {
                let x = output[[b, t, d]];

                // GELU approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
                let sqrt_2_over_pi = (2.0 / std::f32::consts::PI).sqrt();
                let gelu = 0.5 * x * (1.0 + (sqrt_2_over_pi * (x + 0.044715 * x.powi(3))).tanh());

                output[[b, t, d]] = gelu;
            }
        }
    }

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array3;

    #[test]
    fn test_perceiver_resample_shape() {
        let batch = 2;
        let num_tokens_in = 196; // e.g., 14x14 patches
        let num_queries = 64;
        let dim = 768;
        let num_heads = 12;
        let num_layers = 6;

        let input = Array3::zeros((batch, num_tokens_in, dim));

        let output = perceiver_resample(
            input.view(),
            num_queries,
            num_heads,
            num_layers,
        )
        .unwrap();

        assert_eq!(output.shape(), &[batch, num_queries, dim]);
    }

    #[test]
    fn test_perceiver_dim_not_divisible() {
        let input = Array3::zeros((1, 100, 100)); // dim=100, num_heads=12 -> not divisible
        let result = perceiver_resample(input.view(), 64, 12, 1);

        assert!(result.is_err());
    }

    #[test]
    fn test_cross_attention_shape() {
        let batch = 1;
        let num_queries = 64;
        let num_context = 196;
        let dim = 768;
        let num_heads = 12;
        let head_dim = dim / num_heads;

        let queries = Array3::zeros((batch, num_queries, dim));
        let context = Array3::zeros((batch, num_context, dim));

        let output = cross_attention(
            queries.view(),
            context.view(),
            num_heads,
            head_dim,
        )
        .unwrap();

        assert_eq!(output.shape(), &[batch, num_queries, dim]);
    }

    #[test]
    fn test_ffn_shape() {
        let input = Array3::zeros((2, 64, 768));
        let output = ffn(input.view()).unwrap();

        assert_eq!(output.shape(), input.shape());
    }
}
