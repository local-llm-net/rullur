//! AWQ Quantization Operations (CPU implementation)

use ndarray::{Array2, ArrayView2, ArrayViewMut2};
use rullur_core::{Result, RullurError};

/// AWQ Dequantization with group-wise scales and zero-points
///
/// # Arguments
/// * `qweight` - Quantized weights [out_features * in_features / 2] (INT4 packed as u8)
/// * `scales` - Scales [out_features, in_features / group_size]
/// * `zeros` - Zero points [out_features, in_features / group_size] (optional)
/// * `out_features` - Number of output features
/// * `in_features` - Number of input features
/// * `bits` - 4 or 8
/// * `group_size` - Group size (typically 128)
///
/// # Returns
/// Dequantized weights [out_features, in_features]
pub fn awq_dequantize(
    qweight: &[u8],
    scales: ArrayView2<f32>,
    zeros: Option<ArrayView2<f32>>,
    out_features: usize,
    in_features: usize,
    bits: u8,
    group_size: usize,
) -> Result<Array2<f32>> {
    if bits != 4 && bits != 8 {
        return Err(RullurError::InvalidRequest(format!(
            "AWQ only supports 4 or 8 bits, got {}",
            bits
        )));
    }

    let num_groups = (in_features + group_size - 1) / group_size;

    // Validate scales shape
    if scales.shape() != [out_features, num_groups] {
        return Err(RullurError::InvalidRequest(format!(
            "Scales shape mismatch: expected [{}, {}], got {:?}",
            out_features,
            num_groups,
            scales.shape()
        )));
    }

    // Validate zeros shape if provided
    if let Some(z) = zeros {
        if z.shape() != [out_features, num_groups] {
            return Err(RullurError::InvalidRequest(format!(
                "Zeros shape mismatch: expected [{}, {}], got {:?}",
                out_features,
                num_groups,
                z.shape()
            )));
        }
    }

    let mut weight = Array2::zeros((out_features, in_features));

    for i in 0..out_features {
        for g in 0..num_groups {
            let start = g * group_size;
            let end = (start + group_size).min(in_features);

            let scale = scales[[i, g]];
            let zero = zeros.map(|z| z[[i, g]]).unwrap_or(0.0);

            for j in start..end {
                let qval = if bits == 4 {
                    // Unpack INT4
                    let byte_idx = (i * in_features + j) / 2;
                    let shift = ((i * in_features + j) % 2) * 4;
                    ((qweight[byte_idx] >> shift) & 0xF) as f32
                } else {
                    // INT8
                    let idx = i * in_features + j;
                    qweight[idx] as i8 as f32
                };

                weight[[i, j]] = (qval - zero) * scale;
            }
        }
    }

    Ok(weight)
}

/// Fused AWQ GEMM: Dequantize + GEMM in one operation
///
/// This is faster than separate dequantize + gemm because:
/// 1. Avoids materializing full FP32 weight matrix
/// 2. Better cache locality
///
/// # Arguments
/// * `input` - Input tensor [m, k]
/// * `qweight` - Quantized weights [n * k / 2] (INT4 packed)
/// * `scales` - Scales [n, k / group_size]
/// * `zeros` - Zero points [n, k / group_size] (optional)
/// * `output` - Output tensor [m, n] (will be filled)
/// * `bits` - 4 or 8
/// * `group_size` - Group size (typically 128)
pub fn awq_gemm(
    input: ArrayView2<f32>,
    qweight: &[u8],
    scales: ArrayView2<f32>,
    zeros: Option<ArrayView2<f32>>,
    mut output: ArrayViewMut2<f32>,
    bits: u8,
    group_size: usize,
) -> Result<()> {
    let (m, k) = input.dim();
    let n = output.ncols(); // n is output columns, not rows

    let num_groups = (k + group_size - 1) / group_size;

    // Validate shapes
    if scales.shape() != [n, num_groups] {
        return Err(RullurError::InvalidRequest(format!(
            "Scales shape mismatch: expected [{}, {}], got {:?}",
            n,
            num_groups,
            scales.shape()
        )));
    }

    // Initialize output to zero
    output.fill(0.0);

    // Fused dequantize + matmul
    // For each output element output[i, j]:
    //   output[i, j] = sum_k (input[i, k] * dequant_weight[j, k])
    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0;

            for k_idx in 0..k {
                let g = k_idx / group_size;
                let scale = scales[[j, g]];
                let zero = zeros.map(|z| z[[j, g]]).unwrap_or(0.0);

                // Dequantize weight on-the-fly
                let qval = if bits == 4 {
                    let byte_idx = (j * k + k_idx) / 2;
                    let shift = ((j * k + k_idx) % 2) * 4;
                    ((qweight[byte_idx] >> shift) & 0xF) as f32
                } else {
                    let idx = j * k + k_idx;
                    qweight[idx] as i8 as f32
                };

                let w = (qval - zero) * scale;
                sum += input[[i, k_idx]] * w;
            }

            output[[i, j]] = sum;
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_awq_dequantize_int4() {
        // Create test quantized weights (INT4 packed)
        // 2x8 matrix -> 8 bytes (2 values per byte)
        let qweight = vec![
            0x10, 0x32, 0x54, 0x76, // Row 0
            0x89, 0xAB, 0xCD, 0xEF, // Row 1
        ];

        let scales = Array2::from_shape_vec((2, 1), vec![0.1, 0.2]).unwrap();
        let zeros = Array2::from_shape_vec((2, 1), vec![8.0, 8.0]).unwrap();

        let weight = awq_dequantize(
            &qweight,
            scales.view(),
            Some(zeros.view()),
            2, // out_features
            8, // in_features
            4, // bits
            8, // group_size
        )
        .unwrap();

        assert_eq!(weight.shape(), &[2, 8]);

        // Verify dequantization: w = (qval - zero) * scale
        // First value: qweight[0] = 0x10, low nibble = 0, high nibble = 1
        // weight[0,0] = (0 - 8) * 0.1 = -0.8
        assert!((weight[[0, 0]] - (-0.8)).abs() < 1e-5);
    }

    #[test]
    fn test_awq_gemm_shape() {
        let m = 2;
        let k = 8;
        let n = 4;
        let group_size = 8;

        let input = Array2::ones((m, k));
        let qweight = vec![0u8; n * k / 2]; // INT4 packed
        let scales = Array2::from_elem((n, 1), 0.1);
        let mut output = Array2::zeros((m, n));

        awq_gemm(
            input.view(),
            &qweight,
            scales.view(),
            None,
            output.view_mut(),
            4,
            group_size,
        )
        .unwrap();

        assert_eq!(output.shape(), &[m, n]);
    }

    #[test]
    fn test_awq_gemm_computation() {
        // Simple test: 1x2 @ 2x1 = 1x1
        let input = Array2::from_shape_vec((1, 2), vec![1.0, 2.0]).unwrap();

        // Quantized weight: packed as low nibble first, high nibble second
        // 0x34 = low nibble 4, high nibble 3 -> [4, 3]
        // With scale=1.0, zero=0.0, dequantized weights are [4.0, 3.0]
        let qweight = vec![0x34]; // low nibble = 4, high nibble = 3
        let scales = Array2::from_shape_vec((1, 1), vec![1.0]).unwrap();

        let mut output = Array2::zeros((1, 1));

        awq_gemm(
            input.view(),
            &qweight,
            scales.view(),
            None,
            output.view_mut(),
            4,
            2,
        )
        .unwrap();

        // Expected: 1*4 + 2*3 = 10 (with INT4 packing: low nibble first)
        assert!(
            (output[[0, 0]] - 10.0).abs() < 1e-5,
            "Got {}",
            output[[0, 0]]
        );
    }
}
