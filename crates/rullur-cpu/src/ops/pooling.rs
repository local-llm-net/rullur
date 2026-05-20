//! Sequence-pooling operations: mean, CLS, last-token.

use ndarray::{Array2, ArrayView2};
use rullur_core::{Result, RullurError};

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
