//! Fused CUDA kernels wrapper

use crate::ffi::{
    gemm_bias_gelu_fp16, gemm_bias_gelu_fp32, launch_layernorm_fp32, launch_rmsnorm_fp32,
    CublasHandleT, CudaStreamT,
};
use crate::{CudaError, CudaResult};
use rullur_core::DataType;
use std::ptr;

/// Fused GEMM + Bias + GELU operator
pub struct FusedGemmBiasGelu {
    dtype: DataType,
}

impl FusedGemmBiasGelu {
    pub fn new(dtype: DataType) -> Self {
        Self { dtype }
    }

    /// Compute: C = GELU(alpha * A @ B + bias)
    ///
    /// # Safety
    ///
    /// All pointers must be valid device pointers.
    pub unsafe fn forward(
        &self,
        handle: CublasHandleT,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const u8,
        b: *const u8,
        bias: *const u8,
        c: *mut u8,
        stream: Option<CudaStreamT>,
    ) -> CudaResult<()> {
        let stream = stream.unwrap_or(ptr::null_mut());

        match self.dtype {
            DataType::F32 => {
                gemm_bias_gelu_fp32(
                    handle,
                    m,
                    n,
                    k,
                    alpha,
                    a as *const f32,
                    b as *const f32,
                    bias as *const f32,
                    c as *mut f32,
                    stream,
                );
            }
            DataType::F16 => {
                gemm_bias_gelu_fp16(
                    handle,
                    m,
                    n,
                    k,
                    alpha,
                    a as *const std::ffi::c_void,
                    b as *const std::ffi::c_void,
                    bias as *const std::ffi::c_void,
                    c as *mut std::ffi::c_void,
                    stream,
                );
            }
            _ => {
                return Err(CudaError::UnsupportedDataType(format!(
                    "Fused GEMM only supports F32 and F16, got {:?}",
                    self.dtype
                )));
            }
        }

        crate::check_cuda_error()?;
        Ok(())
    }
}

/// RMSNorm operator
pub struct RmsNorm {
    eps: f32,
}

impl RmsNorm {
    pub fn new(eps: f32) -> Self {
        Self { eps }
    }

    /// Compute: output = input / sqrt(mean(input^2) + eps) * weight
    ///
    /// # Safety
    ///
    /// All pointers must be valid device pointers.
    pub unsafe fn forward(
        &self,
        input: *const f32,
        weight: *const f32,
        output: *mut f32,
        batch_size: i32,
        seq_len: i32,
        hidden_size: i32,
        stream: Option<CudaStreamT>,
    ) -> CudaResult<()> {
        let stream = stream.unwrap_or(ptr::null_mut());

        launch_rmsnorm_fp32(
            input,
            weight,
            output,
            batch_size,
            seq_len,
            hidden_size,
            self.eps,
            stream,
        );

        crate::check_cuda_error()?;
        Ok(())
    }
}

/// LayerNorm operator
pub struct LayerNorm {
    eps: f32,
}

impl LayerNorm {
    pub fn new(eps: f32) -> Self {
        Self { eps }
    }

    /// Compute: output = (input - mean) / sqrt(var + eps) * weight + bias
    ///
    /// # Safety
    ///
    /// All pointers must be valid device pointers.
    pub unsafe fn forward(
        &self,
        input: *const f32,
        weight: *const f32,
        bias: *const f32,
        output: *mut f32,
        batch_size: i32,
        seq_len: i32,
        hidden_size: i32,
        stream: Option<CudaStreamT>,
    ) -> CudaResult<()> {
        let stream = stream.unwrap_or(ptr::null_mut());

        launch_layernorm_fp32(
            input,
            weight,
            bias,
            output,
            batch_size,
            seq_len,
            hidden_size,
            self.eps,
            stream,
        );

        crate::check_cuda_error()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_rmsnorm_creation() {
        let rmsnorm = RmsNorm::new(1e-5);
        assert_eq!(rmsnorm.eps, 1e-5);
    }

    #[test]
    fn test_layernorm_creation() {
        let layernorm = LayerNorm::new(1e-6);
        assert_eq!(layernorm.eps, 1e-6);
    }
}
