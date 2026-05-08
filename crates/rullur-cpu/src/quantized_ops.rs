//! Quantized operations for CPU backend

use ndarray::{Array2, ArrayView2};
#[cfg(test)]
use rullur_core::quantize_tensor;
use rullur_core::{QuantizationParams, Result, RullurError};

/// INT8 Quantized Matrix Multiplication
/// Computes C = A_int8 @ B_int8, with dequantization to FP32
///
/// # Arguments
/// * `a_int8` - Left matrix in INT8 format [M, K]
/// * `b_int8` - Right matrix in INT8 format [K, N]
/// * `a_params` - Quantization parameters for A
/// * `b_params` - Quantization parameters for B
///
/// # Returns
/// Output matrix in FP32 format [M, N]
pub fn gemm_int8(
    a_int8: ArrayView2<i8>,
    b_int8: ArrayView2<i8>,
    a_params: &QuantizationParams,
    b_params: &QuantizationParams,
) -> Result<Array2<f32>> {
    let m = a_int8.nrows();
    let k = a_int8.ncols();
    let n = b_int8.ncols();

    if b_int8.nrows() != k {
        return Err(RullurError::Backend(format!(
            "Matrix dimension mismatch: A is {}x{}, B is {}x{}",
            m,
            k,
            b_int8.nrows(),
            n
        )));
    }

    // Allocate output in INT32 for accumulation
    let mut output_i32 = Array2::<i32>::zeros((m, n));

    // INT8 x INT8 -> INT32 accumulation (no overflow for typical cases)
    for i in 0..m {
        for j in 0..n {
            let mut acc: i32 = 0;
            for l in 0..k {
                acc += (a_int8[[i, l]] as i32) * (b_int8[[l, j]] as i32);
            }
            output_i32[[i, j]] = acc;
        }
    }

    // Dequantize to FP32
    // scale_out = scale_a * scale_b
    // output = (acc - zero_point_adjustment) * scale_out
    let scale_out = a_params.scale * b_params.scale;
    let zero_adjustment = a_params.zero_point * b_params.zero_point * (k as i32);

    let mut output_f32 = Array2::<f32>::zeros((m, n));
    for i in 0..m {
        for j in 0..n {
            output_f32[[i, j]] = ((output_i32[[i, j]] - zero_adjustment) as f32) * scale_out;
        }
    }

    Ok(output_f32)
}

/// INT4 Quantized Matrix Multiplication with Group Quantization
/// Uses group-wise quantization for better accuracy
///
/// # Arguments
/// * `a_int4_packed` - Left matrix in packed INT4 format
/// * `b_int4_packed` - Right matrix in packed INT4 format
/// * `a_scales` - Per-group scales for A
/// * `b_scales` - Per-group scales for B
/// * `m` - Number of rows in A
/// * `n` - Number of columns in B
/// * `k` - Shared dimension
/// * `group_size` - Size of quantization groups
#[allow(clippy::too_many_arguments)]
pub fn gemm_int4_grouped(
    a_int4_packed: &[u8],
    b_int4_packed: &[u8],
    a_scales: &[f32],
    b_scales: &[f32],
    m: usize,
    n: usize,
    k: usize,
    group_size: usize,
) -> Result<Array2<f32>> {
    // Unpack INT4 values
    let a_int4 = unpack_int4_to_array(a_int4_packed, m, k);
    let b_int4 = unpack_int4_to_array(b_int4_packed, k, n);

    let mut output = Array2::<f32>::zeros((m, n));

    let num_groups_k = k.div_ceil(group_size);

    // Group-wise multiplication
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;

            for group_idx in 0..num_groups_k {
                let group_start = group_idx * group_size;
                let group_end = (group_start + group_size).min(k);

                let scale_a = a_scales[group_idx];
                let scale_b = b_scales[group_idx];
                let scale_out = scale_a * scale_b;

                let mut group_acc = 0i32;
                for l in group_start..group_end {
                    group_acc += (a_int4[[i, l]] as i32) * (b_int4[[l, j]] as i32);
                }

                acc += (group_acc as f32) * scale_out;
            }

            output[[i, j]] = acc;
        }
    }

    Ok(output)
}

/// Unpack INT4 packed data to i8 array
fn unpack_int4_to_array(packed: &[u8], rows: usize, cols: usize) -> Array2<i8> {
    let mut output = Array2::<i8>::zeros((rows, cols));

    let mut idx = 0;
    for i in 0..rows {
        for j in 0..cols {
            let byte_idx = idx / 2;
            let is_high = (idx % 2) == 1;

            let value = if is_high {
                ((packed[byte_idx] >> 4) as i8) - if packed[byte_idx] & 0x80 != 0 { 16 } else { 0 }
            } else {
                ((packed[byte_idx] & 0x0F) as i8)
                    - if packed[byte_idx] & 0x08 != 0 { 16 } else { 0 }
            };

            output[[i, j]] = value;
            idx += 1;
        }
    }

    output
}

/// Mixed precision GEMM: FP32 @ INT8
/// Useful for activation @ quantized_weight
pub fn gemm_mixed_fp32_int8(
    a_f32: ArrayView2<f32>,
    b_int8: ArrayView2<i8>,
    b_params: &QuantizationParams,
) -> Result<Array2<f32>> {
    let m = a_f32.nrows();
    let k = a_f32.ncols();
    let n = b_int8.ncols();

    if b_int8.nrows() != k {
        return Err(RullurError::Backend(format!(
            "Matrix dimension mismatch: A is {}x{}, B is {}x{}",
            m,
            k,
            b_int8.nrows(),
            n
        )));
    }

    let mut output = Array2::<f32>::zeros((m, n));

    // Mixed precision multiply
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f32;
            for l in 0..k {
                // Dequantize B on-the-fly
                let b_val = ((b_int8[[l, j]] as f32) - b_params.zero_point as f32) * b_params.scale;
                acc += a_f32[[i, l]] * b_val;
            }
            output[[i, j]] = acc;
        }
    }

    Ok(output)
}

/// Optimized INT8 GEMM with SIMD-friendly layout
/// This is a simplified version - production would use SIMD intrinsics
pub fn gemm_int8_optimized(
    a_int8: ArrayView2<i8>,
    b_int8: ArrayView2<i8>,
    a_scale: f32,
    b_scale: f32,
) -> Result<Array2<f32>> {
    let m = a_int8.nrows();
    let k = a_int8.ncols();
    let n = b_int8.ncols();

    if b_int8.nrows() != k {
        return Err(RullurError::Backend(
            "Matrix dimension mismatch".to_string(),
        ));
    }

    let mut output = Array2::<f32>::zeros((m, n));
    let scale_out = a_scale * b_scale;

    // Blocked matrix multiply for cache efficiency
    const BLOCK_SIZE: usize = 64;

    for i_block in (0..m).step_by(BLOCK_SIZE) {
        for j_block in (0..n).step_by(BLOCK_SIZE) {
            for k_block in (0..k).step_by(BLOCK_SIZE) {
                let i_end = (i_block + BLOCK_SIZE).min(m);
                let j_end = (j_block + BLOCK_SIZE).min(n);
                let k_end = (k_block + BLOCK_SIZE).min(k);

                for i in i_block..i_end {
                    for j in j_block..j_end {
                        let mut acc: i32 = 0;
                        for l in k_block..k_end {
                            acc += (a_int8[[i, l]] as i32) * (b_int8[[l, j]] as i32);
                        }
                        // Accumulate into output
                        output[[i, j]] += (acc as f32) * scale_out;
                    }
                }
            }
        }
    }

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_core::{DataType, QuantizationParams};

    #[test]
    fn test_gemm_int8() {
        // Create simple test matrices
        let a_f32 = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b_f32 = Array2::from_shape_vec((3, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();

        // Quantize to INT8
        let a_params = QuantizationParams::symmetric(0.1, DataType::INT8);
        let b_params = QuantizationParams::symmetric(0.1, DataType::INT8);

        let a_quantized = quantize_tensor(&a_f32.as_slice().unwrap(), &a_params).unwrap();
        let b_quantized = quantize_tensor(&b_f32.as_slice().unwrap(), &b_params).unwrap();

        let a_int8 = Array2::from_shape_vec((2, 3), a_quantized).unwrap();
        let b_int8 = Array2::from_shape_vec((3, 2), b_quantized).unwrap();

        // Compute INT8 GEMM
        let result = gemm_int8(a_int8.view(), b_int8.view(), &a_params, &b_params).unwrap();

        // Compare with FP32 result
        let expected = a_f32.dot(&b_f32);

        // Check approximate equality (some quantization error expected)
        for i in 0..2 {
            for j in 0..2 {
                let diff = (result[[i, j]] - expected[[i, j]]).abs();
                assert!(
                    diff < 1.0,
                    "Result mismatch at [{}, {}]: {} vs {}",
                    i,
                    j,
                    result[[i, j]],
                    expected[[i, j]]
                );
            }
        }
    }

    #[test]
    fn test_gemm_mixed_fp32_int8() {
        let a_f32 = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b_f32 = Array2::from_shape_vec((3, 2), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();

        // Quantize B only
        let b_params = QuantizationParams::symmetric(0.1, DataType::INT8);
        let b_quantized = quantize_tensor(&b_f32.as_slice().unwrap(), &b_params).unwrap();
        let b_int8 = Array2::from_shape_vec((3, 2), b_quantized).unwrap();

        // Mixed precision GEMM
        let result = gemm_mixed_fp32_int8(a_f32.view(), b_int8.view(), &b_params).unwrap();

        // Compare with FP32 result
        let expected = a_f32.dot(&b_f32);

        for i in 0..2 {
            for j in 0..2 {
                let diff = (result[[i, j]] - expected[[i, j]]).abs();
                assert!(diff < 0.5);
            }
        }
    }
}
