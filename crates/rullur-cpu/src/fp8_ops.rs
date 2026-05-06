//! FP8 CPU operations
//!
//! Implements FP8 quantization, dequantization, and GEMM for CPU backend.

use ndarray::{Array2, ArrayView2};
use rullur_core::{
    dequantize_block_fp8_e4m3, dequantize_block_fp8_e5m2,
    fp8_e4m3_to_f32, fp8_e5m2_to_f32, quantize_block_fp8_e4m3, quantize_block_fp8_e5m2, Result,
    RullurError,
};

/// Quantize F32 tensor to FP8 with block-wise scaling
/// Returns (quantized_data_bytes, scales_as_f32_bytes)
pub fn quantize_fp8(
    input: ArrayView2<f32>,
    block_size: usize,
    is_e4m3: bool,
) -> Result<(Vec<u8>, Vec<f32>)> {
    let flat: Vec<f32> = input.iter().copied().collect();

    let (quantized, scales) = if is_e4m3 {
        quantize_block_fp8_e4m3(&flat, block_size)
    } else {
        quantize_block_fp8_e5m2(&flat, block_size)
    };

    Ok((quantized, scales))
}

/// Dequantize FP8 tensor to F32
pub fn dequantize_fp8(
    data: &[u8],
    scales: &[f32],
    shape: (usize, usize),
    block_size: usize,
    is_e4m3: bool,
) -> Result<Array2<f32>> {
    let flat = if is_e4m3 {
        dequantize_block_fp8_e4m3(data, scales, block_size)
    } else {
        dequantize_block_fp8_e5m2(data, scales, block_size)
    };

    Array2::from_shape_vec(shape, flat)
        .map_err(|e| RullurError::Backend(format!("Dequantize shape error: {}", e)))
}

/// Simple FP8 dequantization without scaling (direct conversion)
pub fn dequantize_fp8_simple(
    data: &[u8],
    shape: (usize, usize),
    is_e4m3: bool,
) -> Result<Array2<f32>> {
    let flat: Vec<f32> = if is_e4m3 {
        fp8_e4m3_to_f32(data)
    } else {
        fp8_e5m2_to_f32(data)
    };

    Array2::from_shape_vec(shape, flat)
        .map_err(|e| RullurError::Backend(format!("Dequantize shape error: {}", e)))
}

/// FP8 GEMM: C = A @ B where A and/or B are FP8 quantized
/// This implementation dequantizes on-the-fly for correctness.
/// For production, this should be replaced with fused kernels.
#[allow(clippy::too_many_arguments)]
pub fn gemm_fp8(
    a_fp8: &[u8],
    a_scales: &[f32],
    b_fp8: &[u8],
    b_scales: &[f32],
    m: usize,
    n: usize,
    k: usize,
    block_size: usize,
    is_e4m3: bool,
    trans_a: bool,
    trans_b: bool,
) -> Result<Array2<f32>> {
    // Dequantize A: [M, K] or [K, M] if trans_a
    let a_shape = if trans_a { (k, m) } else { (m, k) };
    let a_f32 = dequantize_fp8(a_fp8, a_scales, a_shape, block_size, is_e4m3)?;

    // Dequantize B: [K, N] or [N, K] if trans_b
    let b_shape = if trans_b { (n, k) } else { (k, n) };
    let b_f32 = dequantize_fp8(b_fp8, b_scales, b_shape, block_size, is_e4m3)?;

    // Apply transposes
    let a_mat = if trans_a { a_f32.t().to_owned() } else { a_f32 };
    let b_mat = if trans_b { b_f32.t().to_owned() } else { b_f32 };

    // Perform GEMM
    let c = a_mat.dot(&b_mat);

    Ok(c)
}

/// FP8 GEMM with mixed precision: FP32 activations @ FP8 weights
/// This is the common inference pattern: A is FP32, B is FP8 quantized weights
#[allow(clippy::too_many_arguments)]
pub fn gemm_fp32_fp8(
    a: ArrayView2<f32>,
    b_fp8: &[u8],
    b_scales: &[f32],
    n: usize,
    k: usize,
    block_size: usize,
    is_e4m3: bool,
    trans_b: bool,
) -> Result<Array2<f32>> {
    // Dequantize B: [K, N] or [N, K] if trans_b
    let b_shape = if trans_b { (n, k) } else { (k, n) };
    let b_f32 = dequantize_fp8(b_fp8, b_scales, b_shape, block_size, is_e4m3)?;

    // Apply transpose if needed
    let b_mat = if trans_b { b_f32.t().to_owned() } else { b_f32 };

    // Perform GEMM: A [M, K] @ B [K, N] = C [M, N]
    let c = a.dot(&b_mat);

    Ok(c)
}

/// In-place FP8 quantization for a tensor
/// Stores quantized data directly into output buffer
pub fn quantize_to_fp8_inplace(
    input: &[f32],
    output: &mut [u8],
    scales_output: &mut [f32],
    block_size: usize,
    is_e4m3: bool,
) -> Result<()> {
    if output.len() < input.len() {
        return Err(RullurError::Backend(format!(
            "Output buffer too small: {} < {}",
            output.len(),
            input.len()
        )));
    }

    let num_blocks = input.len().div_ceil(block_size);
    if scales_output.len() < num_blocks {
        return Err(RullurError::Backend(format!(
            "Scales buffer too small: {} < {}",
            scales_output.len(),
            num_blocks
        )));
    }

    let (quantized, scales) = if is_e4m3 {
        quantize_block_fp8_e4m3(input, block_size)
    } else {
        quantize_block_fp8_e5m2(input, block_size)
    };

    output[..quantized.len()].copy_from_slice(&quantized);
    scales_output[..scales.len()].copy_from_slice(&scales);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_quantize_dequantize_e4m3() {
        let input =
            Array2::from_shape_vec((4, 4), (0..16).map(|i| i as f32 * 0.5).collect()).unwrap();

        let (quantized, scales) = quantize_fp8(input.view(), 8, true).unwrap();
        let recovered = dequantize_fp8(&quantized, &scales, (4, 4), 8, true).unwrap();

        // Check shape
        assert_eq!(recovered.dim(), input.dim());

        // Check values are approximately equal
        for (orig, rec) in input.iter().zip(recovered.iter()) {
            let error = (orig - rec).abs() / orig.abs().max(1.0);
            assert!(error < 0.2, "Error too large: {} vs {}", orig, rec);
        }
    }

    #[test]
    fn test_quantize_dequantize_e5m2() {
        let input =
            Array2::from_shape_vec((4, 8), (0..32).map(|i| i as f32 * 2.0 - 32.0).collect())
                .unwrap();

        let (quantized, scales) = quantize_fp8(input.view(), 16, false).unwrap();
        let recovered = dequantize_fp8(&quantized, &scales, (4, 8), 16, false).unwrap();

        assert_eq!(recovered.dim(), input.dim());

        for (orig, rec) in input.iter().zip(recovered.iter()) {
            let error = (orig - rec).abs() / orig.abs().max(1.0);
            assert!(error < 0.4, "Error too large: {} vs {}", orig, rec);
        }
    }

    #[test]
    fn test_gemm_fp8_e4m3() {
        // Simple 2x2 matrix multiplication using consistent E4M3 format
        let a = vec![1.0f32, 2.0, 3.0, 4.0];
        let b = vec![5.0f32, 6.0, 7.0, 8.0];

        // Use E4M3 for both A and B
        let (a_fp8, a_scales) = quantize_block_fp8_e4m3(&a, 4);
        let (b_fp8, b_scales) = quantize_block_fp8_e4m3(&b, 4);

        let result = gemm_fp8(
            &a_fp8, &a_scales, &b_fp8, &b_scales, 2, 2, 2, 4, true, // is_e4m3 = true
            false, false,
        )
        .unwrap();

        // Expected result of [[1,2],[3,4]] @ [[5,6],[7,8]] = [[19,22],[43,50]]
        assert_eq!(result.dim(), (2, 2));
        // FP8 has limited precision, so use reasonable tolerance
        assert!(
            (result[[0, 0]] - 19.0).abs() < 6.0,
            "Expected ~19, got {}",
            result[[0, 0]]
        );
        assert!(
            (result[[1, 1]] - 50.0).abs() < 15.0,
            "Expected ~50, got {}",
            result[[1, 1]]
        );
    }

    #[test]
    fn test_gemm_fp32_fp8() {
        let a = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0]; // 3x2

        let (b_fp8, b_scales) = quantize_block_fp8_e4m3(&b, 6);

        let result = gemm_fp32_fp8(a.view(), &b_fp8, &b_scales, 2, 3, 6, true, false).unwrap();

        // Expected: [[22,28],[49,64]]
        assert_eq!(result.dim(), (2, 2));
        assert!((result[[0, 0]] - 22.0).abs() < 5.0);
        assert!((result[[1, 1]] - 64.0).abs() < 10.0);
    }

    #[test]
    fn test_inplace_quantization() {
        let input = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0];
        let mut output = vec![0u8; 8];
        let mut scales = vec![0.0f32; 2]; // 8 / 4 = 2 blocks

        quantize_to_fp8_inplace(&input, &mut output, &mut scales, 4, true).unwrap();

        // Verify output is non-zero
        assert!(output.iter().any(|&x| x != 0));
        assert!(scales.iter().any(|&x| x != 0.0));
    }
}
