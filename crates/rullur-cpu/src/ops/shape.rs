//! Shape-manipulating operations: bias_add, concat, reshape, transpose, split, im2col.

use ndarray::{Array2, ArrayView2};
use rullur_core::{Result, RullurError};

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
            if !input.nrows().is_multiple_of(n_splits) {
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
            if !input.ncols().is_multiple_of(n_splits) {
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
#[allow(clippy::too_many_arguments)]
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
