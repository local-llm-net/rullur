//! Miscellaneous ops that don't fit a larger family.

use ndarray::{Array2, ArrayView2};
use rullur_core::{Result, RullurError};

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
