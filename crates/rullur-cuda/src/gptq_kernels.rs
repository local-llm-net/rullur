//! GPTQ CUDA kernel wrappers
//!
//! Fast dequantization of GPTQ-quantized weights.

#[cfg(feature = "cuda")]
use crate::CudaBackend;
use crate::{CudaError, CudaResult};
use std::os::raw::c_int;

// Symbols ship in the combined `rullur_cuda_kernels` static lib (build.rs:203).
#[cfg(feature = "cuda")]
extern "C" {
    fn launch_gptq_dequantize_int4(
        output: *mut f32,
        qweight: *const u8,
        scales: *const f32,
        zeros: *const f32,
        out_features: c_int,
        in_features: c_int,
        group_size: c_int,
        symmetric: bool,
        stream: *mut std::ffi::c_void,
    );

    fn launch_gptq_dequantize_int8(
        output: *mut f32,
        qweight: *const i8,
        scales: *const f32,
        zeros: *const f32,
        out_features: c_int,
        in_features: c_int,
        group_size: c_int,
        symmetric: bool,
        stream: *mut std::ffi::c_void,
    );

    pub fn launch_gptq_gemm_int4(
        output: *mut f32,
        input: *const f32,
        qweight: *const u8,
        scales: *const f32,
        zeros: *const f32,
        batch_size: c_int,
        in_features: c_int,
        out_features: c_int,
        group_size: c_int,
        symmetric: bool,
        stream: *mut std::ffi::c_void,
    );
}

/// GPTQ INT4 dequantization operator
#[cfg(feature = "cuda")]
pub struct GptqDequantizeInt4 {
    out_features: usize,
    in_features: usize,
    group_size: usize,
    symmetric: bool,
}

#[cfg(feature = "cuda")]
impl GptqDequantizeInt4 {
    /// Create new GPTQ INT4 dequantizer
    pub fn new(
        out_features: usize,
        in_features: usize,
        group_size: usize,
        symmetric: bool,
    ) -> Self {
        Self {
            out_features,
            in_features,
            group_size,
            symmetric,
        }
    }

    /// Dequantize INT4 weights to FP32
    pub fn forward(
        &self,
        output: &mut [f32],
        qweight: &[u8],
        scales: &[f32],
        zeros: Option<&[f32]>,
        backend: &CudaBackend,
    ) -> CudaResult<()> {
        // Validate shapes
        let expected_output_len = self.out_features * self.in_features;
        let expected_qweight_len = (self.out_features * self.in_features + 1) / 2;
        let num_groups = (self.in_features + self.group_size - 1) / self.group_size;
        let expected_scales_len = self.out_features * num_groups;

        if output.len() != expected_output_len {
            return Err(CudaError::InvalidArgument(format!(
                "Output shape mismatch: expected {}, got {}",
                expected_output_len,
                output.len()
            )));
        }

        if qweight.len() != expected_qweight_len {
            return Err(CudaError::InvalidArgument(format!(
                "Qweight shape mismatch: expected {}, got {}",
                expected_qweight_len,
                qweight.len()
            )));
        }

        if scales.len() != expected_scales_len {
            return Err(CudaError::InvalidArgument(format!(
                "Scales shape mismatch: expected {}, got {}",
                expected_scales_len,
                scales.len()
            )));
        }

        // Allocate GPU memory
        let mut d_output = backend.allocate::<f32>(output.len())?;
        let d_qweight = backend.upload_u8(qweight)?;
        let d_scales = backend.upload(scales)?;

        let zeros_ptr = if let Some(zeros_data) = zeros {
            if zeros_data.len() != expected_scales_len {
                return Err(CudaError::InvalidArgument(format!(
                    "Zeros shape mismatch: expected {}, got {}",
                    expected_scales_len,
                    zeros_data.len()
                )));
            }
            let d_zeros = backend.upload(zeros_data)?;
            d_zeros.as_ptr()
        } else {
            std::ptr::null()
        };

        // Launch kernel
        unsafe {
            launch_gptq_dequantize_int4(
                d_output.as_mut_ptr(),
                d_qweight.as_ptr(),
                d_scales.as_ptr(),
                zeros_ptr,
                self.out_features as c_int,
                self.in_features as c_int,
                self.group_size as c_int,
                self.symmetric,
                backend.stream().as_ptr(),
            );
        }

        backend.check_last_error()?;

        // Download result
        backend.download(&d_output, output)?;

        Ok(())
    }
}

/// GPTQ INT8 dequantization operator
#[cfg(feature = "cuda")]
pub struct GptqDequantizeInt8 {
    out_features: usize,
    in_features: usize,
    group_size: usize,
    symmetric: bool,
}

#[cfg(feature = "cuda")]
impl GptqDequantizeInt8 {
    /// Create new GPTQ INT8 dequantizer
    pub fn new(
        out_features: usize,
        in_features: usize,
        group_size: usize,
        symmetric: bool,
    ) -> Self {
        Self {
            out_features,
            in_features,
            group_size,
            symmetric,
        }
    }

    /// Dequantize INT8 weights to FP32
    pub fn forward(
        &self,
        output: &mut [f32],
        qweight: &[i8],
        scales: &[f32],
        zeros: Option<&[f32]>,
        backend: &CudaBackend,
    ) -> CudaResult<()> {
        let expected_output_len = self.out_features * self.in_features;
        let num_groups = (self.in_features + self.group_size - 1) / self.group_size;
        let expected_scales_len = self.out_features * num_groups;

        if output.len() != expected_output_len {
            return Err(CudaError::InvalidArgument(format!(
                "Output shape mismatch: expected {}, got {}",
                expected_output_len,
                output.len()
            )));
        }

        // Allocate GPU memory
        let mut d_output = backend.allocate::<f32>(output.len())?;
        let d_qweight = backend.upload_i8(qweight)?;
        let d_scales = backend.upload(scales)?;

        let zeros_ptr = if let Some(zeros_data) = zeros {
            let d_zeros = backend.upload(zeros_data)?;
            d_zeros.as_ptr()
        } else {
            std::ptr::null()
        };

        // Launch kernel
        unsafe {
            launch_gptq_dequantize_int8(
                d_output.as_mut_ptr(),
                d_qweight.as_ptr(),
                d_scales.as_ptr(),
                zeros_ptr,
                self.out_features as c_int,
                self.in_features as c_int,
                self.group_size as c_int,
                self.symmetric,
                backend.stream().as_ptr(),
            );
        }

        backend.check_last_error()?;

        // Download result
        backend.download(&d_output, output)?;

        Ok(())
    }
}

/// GPTQ INT4 fused GEMM operator
///
/// Fuses dequantization with matrix multiplication for better performance.
#[cfg(feature = "cuda")]
pub struct GptqGemmInt4 {
    in_features: usize,
    out_features: usize,
    group_size: usize,
    symmetric: bool,
}

#[cfg(feature = "cuda")]
impl GptqGemmInt4 {
    /// Create new GPTQ INT4 GEMM operator
    pub fn new(
        in_features: usize,
        out_features: usize,
        group_size: usize,
        symmetric: bool,
    ) -> Self {
        Self {
            in_features,
            out_features,
            group_size,
            symmetric,
        }
    }

    /// Forward pass: output = input @ dequantize(qweight)^T
    ///
    /// # Arguments
    ///
    /// * `output` - Output tensor [batch_size, out_features]
    /// * `input` - Input tensor [batch_size, in_features]
    /// * `qweight` - Quantized weights [out_features, in_features / 2] (INT4 packed)
    /// * `scales` - Scales [out_features, num_groups]
    /// * `zeros` - Zero points (optional) [out_features, num_groups]
    pub fn forward(
        &self,
        output: &mut [f32],
        input: &[f32],
        qweight: &[u8],
        scales: &[f32],
        zeros: Option<&[f32]>,
        backend: &CudaBackend,
    ) -> CudaResult<()> {
        let batch_size = input.len() / self.in_features;

        // Validate shapes
        if input.len() % self.in_features != 0 {
            return Err(CudaError::InvalidArgument(
                "Input size must be multiple of in_features".to_string(),
            ));
        }

        if output.len() != batch_size * self.out_features {
            return Err(CudaError::InvalidArgument(format!(
                "Output shape mismatch: expected {}, got {}",
                batch_size * self.out_features,
                output.len()
            )));
        }

        // Allocate GPU memory
        let mut d_output = backend.allocate::<f32>(output.len())?;
        let d_input = backend.upload(input)?;
        let d_qweight = backend.upload_u8(qweight)?;
        let d_scales = backend.upload(scales)?;

        let zeros_ptr = if let Some(zeros_data) = zeros {
            let d_zeros = backend.upload(zeros_data)?;
            d_zeros.as_ptr()
        } else {
            std::ptr::null()
        };

        // Launch kernel
        unsafe {
            launch_gptq_gemm_int4(
                d_output.as_mut_ptr(),
                d_input.as_ptr(),
                d_qweight.as_ptr(),
                d_scales.as_ptr(),
                zeros_ptr,
                batch_size as c_int,
                self.in_features as c_int,
                self.out_features as c_int,
                self.group_size as c_int,
                self.symmetric,
                backend.stream().as_ptr(),
            );
        }

        backend.check_last_error()?;

        // Download result
        backend.download(&d_output, output)?;

        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    #[test]
    fn test_gptq_dequantize_int4_creation() {
        let op = GptqDequantizeInt4::new(4096, 4096, 128, true);
        assert_eq!(op.out_features, 4096);
        assert_eq!(op.in_features, 4096);
        assert_eq!(op.group_size, 128);
        assert!(op.symmetric);
    }

    #[test]
    #[ignore] // Requires GPU
    fn test_gptq_dequantize_int4_forward() {
        let backend = CudaBackend::new(0).unwrap();
        let op = GptqDequantizeInt4::new(4, 8, 4, true);

        let mut output = vec![0.0f32; 4 * 8];
        let qweight = vec![
            0x12u8, 0x34, 0x56, 0x78, 0x9A, 0xBC, 0xDE, 0xF0, 0x01, 0x23, 0x45, 0x67, 0x89, 0xAB,
            0xCD, 0xEF,
        ];
        let scales = vec![0.1f32; 4 * 2]; // 2 groups per row

        op.forward(&mut output, &qweight, &scales, None, &backend)
            .unwrap();

        // Output should be non-zero
        assert!(output.iter().any(|&x| x != 0.0));
    }

    #[test]
    #[ignore] // Requires GPU
    fn test_gptq_gemm_int4_forward() {
        let backend = CudaBackend::new(0).unwrap();
        let op = GptqGemmInt4::new(8, 4, 4, true);

        let batch_size = 2;
        let mut output = vec![0.0f32; batch_size * 4];
        let input = vec![1.0f32; batch_size * 8];
        let qweight = vec![0x12u8; 16]; // Packed INT4
        let scales = vec![0.1f32; 4 * 2]; // 2 groups

        op.forward(&mut output, &input, &qweight, &scales, None, &backend)
            .unwrap();

        // Output should be non-zero
        assert!(output.iter().any(|&x| x != 0.0));
    }
}
