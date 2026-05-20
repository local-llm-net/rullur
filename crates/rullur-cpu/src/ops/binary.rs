//! Elementwise binary operations with broadcasting.

use ndarray::{Array2, ArrayView2};
use rullur_core::{Result, RullurError};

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
