//! Embedding lookup (f32 and u32 token-id flavors).

use ndarray::{Array2, ArrayView2};
use rullur_core::{Result, RullurError};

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
