//! AWQ Quantization CUDA Kernels

use crate::{check_cuda_error, CudaBuffer, CudaResult};
use std::ptr;

// Symbols ship in the combined `rullur_cuda_kernels` static lib that
// build.rs already declares (see build.rs:203). No per-file #[link]
// attribute — those expect standalone libawq_kernels.a etc that don't exist.
#[cfg(feature = "cuda")]
extern "C" {
    fn awq_dequantize_int4_cuda(
        qweight: *const u8,
        scales: *const f32,
        zeros: *const f32,
        weight: *mut f32,
        out_features: i32,
        in_features: i32,
        group_size: i32,
        stream: *mut std::ffi::c_void,
    );

    fn awq_dequantize_int8_cuda(
        qweight: *const i8,
        scales: *const f32,
        zeros: *const f32,
        weight: *mut f32,
        out_features: i32,
        in_features: i32,
        group_size: i32,
        stream: *mut std::ffi::c_void,
    );

    pub fn awq_gemm_int4_cuda(
        input: *const f32,
        qweight: *const u8,
        scales: *const f32,
        zeros: *const f32,
        output: *mut f32,
        M: i32,
        N: i32,
        K: i32,
        group_size: i32,
        use_tiled: bool,
        stream: *mut std::ffi::c_void,
    );
}

/// AWQ Dequantization
#[cfg(feature = "cuda")]
pub struct AwqDequantize {
    bits: u8,
    group_size: usize,
}

#[cfg(feature = "cuda")]
impl AwqDequantize {
    pub fn new(bits: u8, group_size: usize) -> Self {
        assert!(bits == 4 || bits == 8, "AWQ only supports 4 or 8 bits");
        Self { bits, group_size }
    }

    /// Dequantize INT4/INT8 weights to FP32
    pub fn dequantize(
        &self,
        qweight: &CudaBuffer<u8>,
        scales: &CudaBuffer<f32>,
        zeros: Option<&CudaBuffer<f32>>,
        output: &mut CudaBuffer<f32>,
        out_features: usize,
        in_features: usize,
    ) -> CudaResult<()> {
        let zeros_ptr = zeros.map(|z| z.as_ptr()).unwrap_or(ptr::null());

        unsafe {
            if self.bits == 4 {
                awq_dequantize_int4_cuda(
                    qweight.as_ptr(),
                    scales.as_ptr(),
                    zeros_ptr,
                    output.as_mut_ptr(),
                    out_features as i32,
                    in_features as i32,
                    self.group_size as i32,
                    ptr::null_mut(), // Default stream
                );
            } else {
                awq_dequantize_int8_cuda(
                    qweight.as_ptr() as *const i8,
                    scales.as_ptr(),
                    zeros_ptr,
                    output.as_mut_ptr(),
                    out_features as i32,
                    in_features as i32,
                    self.group_size as i32,
                    ptr::null_mut(),
                );
            }
        }

        check_cuda_error()
    }
}

/// Fused AWQ GEMM
#[cfg(feature = "cuda")]
pub struct AwqGemm {
    bits: u8,
    group_size: usize,
    use_tiled: bool,
}

#[cfg(feature = "cuda")]
impl AwqGemm {
    pub fn new(bits: u8, group_size: usize, use_tiled: bool) -> Self {
        assert!(bits == 4 || bits == 8, "AWQ only supports 4 or 8 bits");
        Self {
            bits,
            group_size,
            use_tiled,
        }
    }

    /// Fused dequantize + GEMM: output = input @ weight_dequantized
    pub fn forward(
        &self,
        input: &CudaBuffer<f32>,
        qweight: &CudaBuffer<u8>,
        scales: &CudaBuffer<f32>,
        zeros: Option<&CudaBuffer<f32>>,
        output: &mut CudaBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
    ) -> CudaResult<()> {
        if self.bits != 4 {
            // For INT8, we currently fall back to separate dequant + gemm
            // TODO: Implement INT8 fused kernel
            return Err(crate::CudaError::InvalidArgument(
                "Fused GEMM currently only supports INT4".to_string(),
            ));
        }

        let zeros_ptr = zeros.map(|z| z.as_ptr()).unwrap_or(ptr::null());

        unsafe {
            awq_gemm_int4_cuda(
                input.as_ptr(),
                qweight.as_ptr(),
                scales.as_ptr(),
                zeros_ptr,
                output.as_mut_ptr(),
                m as i32,
                n as i32,
                k as i32,
                self.group_size as i32,
                self.use_tiled,
                ptr::null_mut(),
            );
        }

        check_cuda_error()
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    #[test]
    #[ignore] // Only run when CUDA is available
    fn test_awq_dequantize() {
        // Simple test: create quantized weights and dequantize
        let out_features = 4;
        let in_features = 8;
        let group_size = 8;

        // INT4 packed weights
        let qweight_host = vec![0x10u8, 0x32, 0x54, 0x76, 0x89, 0xAB, 0xCD, 0xEF];
        let mut qweight = CudaBuffer::new(qweight_host.len()).unwrap();
        qweight.copy_from_host(&qweight_host).unwrap();

        // Scales and zeros
        let scales_host = vec![0.1f32; out_features * (in_features / group_size)];
        let mut scales = CudaBuffer::new(scales_host.len()).unwrap();
        scales.copy_from_host(&scales_host).unwrap();

        let mut output = CudaBuffer::new(out_features * in_features).unwrap();

        let dequant = AwqDequantize::new(4, group_size);
        dequant
            .dequantize(
                &qweight,
                &scales,
                None,
                &mut output,
                out_features,
                in_features,
            )
            .unwrap();

        let mut result = vec![0.0f32; out_features * in_features];
        output.copy_to_host(&mut result).unwrap();

        // Verify some values are non-zero
        assert!(result.iter().any(|&x| x != 0.0));
    }
}
