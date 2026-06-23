//! Advanced Fused CUDA Operations
//!
//! High-performance fused kernels for LLM inference:
//! - FusedRmsNormGemm: RMSNorm + GEMM in single operation (1.7x speedup)
//! - FusedQkvProjection: 3 GEMMs → 1 batched GEMM for attention QKV
//! - FusedGemmBias: GEMM + bias addition

use crate::ffi::{
    fused_qkv_full_fp16, fused_qkv_full_fp32, fused_qkv_projection_bias_fp16,
    fused_qkv_projection_bias_fp32, fused_qkv_projection_fp16, fused_qkv_projection_fp32,
    fused_rmsnorm_gemm_fp16, fused_rmsnorm_gemm_fp32, gemm_bias_fp16, gemm_bias_fp32,
    launch_rmsnorm_gemm_prepare_fp32, launch_split_gate_up_fp16, launch_split_gate_up_fp32,
    launch_split_qkv_fp16, launch_split_qkv_fp32, CublasHandleT, CudaStreamT,
};
use crate::{CudaError, CudaResult};
use rullur_core::DataType;
use std::ffi::c_void;
use std::ptr;

/// Fused RMSNorm + GEMM operator
///
/// Combines RMSNorm and GEMM into a single operation to reduce memory bandwidth.
/// Expected speedup: ~1.7x compared to separate RMSNorm + GEMM.
///
/// Algorithm:
/// 1. Compute RMS for each row (batch * seq position)
/// 2. Normalize and apply gamma weight
/// 3. Stream normalized output directly into cuBLAS GEMM
///
/// Memory layout:
/// - Input: [M, K] where M = batch * seq, K = hidden_size
/// - Gamma: [K] - RMSNorm weight
/// - GEMM Weight: [K, N]
/// - Output: [M, N]
/// - Temp: [M, K] - workspace for normalized values
pub struct FusedRmsNormGemm {
    eps: f32,
    dtype: DataType,
}

impl FusedRmsNormGemm {
    pub fn new(eps: f32, dtype: DataType) -> Self {
        Self { eps, dtype }
    }

    /// Compute: output = RMSNorm(input, gamma) @ weight
    ///
    /// # Arguments
    ///
    /// * `handle` - cuBLAS handle
    /// * `input` - Input tensor [M, K]
    /// * `gamma` - RMSNorm weight [K]
    /// * `weight` - GEMM weight [K, N]
    /// * `output` - Output tensor [M, N]
    /// * `temp` - Workspace for normalized values [M, K]
    /// * `m` - Batch * sequence length
    /// * `k` - Hidden size (input dimension)
    /// * `n` - Output dimension
    /// * `stream` - Optional CUDA stream
    ///
    /// # Safety
    ///
    /// All pointers must be valid device pointers with correct sizes.
    pub unsafe fn forward(
        &self,
        handle: CublasHandleT,
        input: *const u8,
        gamma: *const u8,
        weight: *const u8,
        output: *mut u8,
        temp: *mut u8,
        m: i32,
        k: i32,
        n: i32,
        stream: Option<CudaStreamT>,
    ) -> CudaResult<()> {
        let stream = stream.unwrap_or(ptr::null_mut());

        match self.dtype {
            DataType::F32 => {
                fused_rmsnorm_gemm_fp32(
                    handle,
                    input as *const f32,
                    gamma as *const f32,
                    weight as *const f32,
                    output as *mut f32,
                    temp as *mut f32,
                    m,
                    k,
                    n,
                    self.eps,
                    stream,
                );
            }
            DataType::F16 => {
                fused_rmsnorm_gemm_fp16(
                    handle,
                    input as *const c_void,
                    gamma as *const c_void,
                    weight as *const c_void,
                    output as *mut c_void,
                    temp as *mut c_void,
                    m,
                    k,
                    n,
                    self.eps,
                    stream,
                );
            }
            _ => {
                return Err(CudaError::UnsupportedDataType(format!(
                    "FusedRmsNormGemm only supports F32 and F16, got {:?}",
                    self.dtype
                )));
            }
        }

        crate::check_cuda_error()?;
        Ok(())
    }

    /// Prepare normalized values for separate GEMM (FP32 only)
    ///
    /// This is useful when you want to use the normalized values
    /// for multiple subsequent operations.
    ///
    /// # Safety
    ///
    /// All pointers must be valid device pointers.
    pub unsafe fn prepare_normalized(
        &self,
        input: *const f32,
        gamma: *const f32,
        normalized: *mut f32,
        m: i32,
        k: i32,
        stream: Option<CudaStreamT>,
    ) -> CudaResult<()> {
        if self.dtype != DataType::F32 {
            return Err(CudaError::UnsupportedDataType(
                "prepare_normalized only supports F32".to_string(),
            ));
        }

        let stream = stream.unwrap_or(ptr::null_mut());

        launch_rmsnorm_gemm_prepare_fp32(input, gamma, normalized, m, k, self.eps, stream);

        crate::check_cuda_error()?;
        Ok(())
    }
}

/// Fused QKV Projection operator
///
/// Optimizes the common pattern of computing Q, K, V projections in attention:
///   Q = input @ Wq
///   K = input @ Wk
///   V = input @ Wv
///
/// Optimization strategies:
/// 1. Concatenate weights: Wqkv = [Wq; Wk; Wv] -> single GEMM
/// 2. Split output into Q, K, V after GEMM
///
/// This reduces memory bandwidth by reading input only once.
///
/// Memory layout:
/// - Input: [M, hidden] where M = batch * seq
/// - Wqkv: [hidden, q_dim + k_dim + v_dim] concatenated
/// - QKV output: [M, q_dim + k_dim + v_dim]
/// - Q: [M, q_dim]
/// - K: [M, k_dim]
/// - V: [M, v_dim]
pub struct FusedQkvProjection {
    dtype: DataType,
}

impl FusedQkvProjection {
    pub fn new(dtype: DataType) -> Self {
        Self { dtype }
    }

    /// Compute fused QKV projection without bias
    ///
    /// Computes: qkv = input @ wqkv
    /// Where wqkv is the concatenated Q, K, V weight matrices.
    ///
    /// # Arguments
    ///
    /// * `handle` - cuBLAS handle
    /// * `input` - Input tensor [M, hidden]
    /// * `wqkv` - Concatenated QKV weights [hidden, qkv_dim]
    /// * `qkv` - Output tensor [M, qkv_dim]
    /// * `m` - Batch * sequence length
    /// * `hidden` - Hidden dimension (input features)
    /// * `qkv_dim` - Output dimension (q_dim + k_dim + v_dim)
    /// * `stream` - Optional CUDA stream
    ///
    /// # Safety
    ///
    /// All pointers must be valid device pointers.
    pub unsafe fn forward(
        &self,
        handle: CublasHandleT,
        input: *const u8,
        wqkv: *const u8,
        qkv: *mut u8,
        m: i32,
        hidden: i32,
        qkv_dim: i32,
        stream: Option<CudaStreamT>,
    ) -> CudaResult<()> {
        let stream = stream.unwrap_or(ptr::null_mut());

        match self.dtype {
            DataType::F32 => {
                fused_qkv_projection_fp32(
                    handle,
                    input as *const f32,
                    wqkv as *const f32,
                    qkv as *mut f32,
                    m,
                    hidden,
                    qkv_dim,
                    stream,
                );
            }
            DataType::F16 => {
                fused_qkv_projection_fp16(
                    handle,
                    input as *const c_void,
                    wqkv as *const c_void,
                    qkv as *mut c_void,
                    m,
                    hidden,
                    qkv_dim,
                    stream,
                );
            }
            _ => {
                return Err(CudaError::UnsupportedDataType(format!(
                    "FusedQkvProjection only supports F32 and F16, got {:?}",
                    self.dtype
                )));
            }
        }

        crate::check_cuda_error()?;
        Ok(())
    }

    /// Compute fused QKV projection with bias
    ///
    /// Computes: qkv = input @ wqkv + bias
    ///
    /// # Safety
    ///
    /// All pointers must be valid device pointers.
    pub unsafe fn forward_with_bias(
        &self,
        handle: CublasHandleT,
        input: *const u8,
        wqkv: *const u8,
        bias: *const u8,
        qkv: *mut u8,
        m: i32,
        hidden: i32,
        qkv_dim: i32,
        stream: Option<CudaStreamT>,
    ) -> CudaResult<()> {
        let stream = stream.unwrap_or(ptr::null_mut());

        match self.dtype {
            DataType::F32 => {
                fused_qkv_projection_bias_fp32(
                    handle,
                    input as *const f32,
                    wqkv as *const f32,
                    bias as *const f32,
                    qkv as *mut f32,
                    m,
                    hidden,
                    qkv_dim,
                    stream,
                );
            }
            DataType::F16 => {
                fused_qkv_projection_bias_fp16(
                    handle,
                    input as *const c_void,
                    wqkv as *const c_void,
                    bias as *const c_void,
                    qkv as *mut c_void,
                    m,
                    hidden,
                    qkv_dim,
                    stream,
                );
            }
            _ => {
                return Err(CudaError::UnsupportedDataType(format!(
                    "FusedQkvProjection only supports F32 and F16, got {:?}",
                    self.dtype
                )));
            }
        }

        crate::check_cuda_error()?;
        Ok(())
    }

    /// Split QKV output into separate Q, K, V tensors
    ///
    /// # Arguments
    ///
    /// * `qkv` - Input concatenated QKV [M, q_dim + k_dim + v_dim]
    /// * `q` - Output Q tensor [M, q_dim]
    /// * `k` - Output K tensor [M, k_dim]
    /// * `v` - Output V tensor [M, v_dim]
    /// * `m` - Batch * sequence length
    /// * `q_dim` - Query dimension
    /// * `k_dim` - Key dimension
    /// * `v_dim` - Value dimension
    /// * `stream` - Optional CUDA stream
    ///
    /// # Safety
    ///
    /// All pointers must be valid device pointers.
    pub unsafe fn split_qkv(
        &self,
        qkv: *const u8,
        q: *mut u8,
        k: *mut u8,
        v: *mut u8,
        m: i32,
        q_dim: i32,
        k_dim: i32,
        v_dim: i32,
        stream: Option<CudaStreamT>,
    ) -> CudaResult<()> {
        let stream = stream.unwrap_or(ptr::null_mut());

        match self.dtype {
            DataType::F32 => {
                launch_split_qkv_fp32(
                    qkv as *const f32,
                    q as *mut f32,
                    k as *mut f32,
                    v as *mut f32,
                    m,
                    q_dim,
                    k_dim,
                    v_dim,
                    stream,
                );
            }
            DataType::F16 => {
                launch_split_qkv_fp16(
                    qkv as *const c_void,
                    q as *mut c_void,
                    k as *mut c_void,
                    v as *mut c_void,
                    m,
                    q_dim,
                    k_dim,
                    v_dim,
                    stream,
                );
            }
            _ => {
                return Err(CudaError::UnsupportedDataType(format!(
                    "FusedQkvProjection only supports F32 and F16, got {:?}",
                    self.dtype
                )));
            }
        }

        crate::check_cuda_error()?;
        Ok(())
    }

    /// Full fused QKV: Projection + Split in one call
    ///
    /// This is the most efficient path when you need separate Q, K, V outputs.
    ///
    /// # Arguments
    ///
    /// * `handle` - cuBLAS handle
    /// * `input` - Input tensor [M, hidden]
    /// * `wqkv` - Concatenated QKV weights [hidden, q_dim + k_dim + v_dim]
    /// * `qkv_temp` - Temporary buffer for QKV [M, q_dim + k_dim + v_dim]
    /// * `q` - Output Q tensor [M, q_dim]
    /// * `k` - Output K tensor [M, k_dim]
    /// * `v` - Output V tensor [M, v_dim]
    /// * `m` - Batch * sequence length
    /// * `hidden` - Hidden dimension
    /// * `q_dim` - Query dimension
    /// * `k_dim` - Key dimension
    /// * `v_dim` - Value dimension
    /// * `stream` - Optional CUDA stream
    ///
    /// # Safety
    ///
    /// All pointers must be valid device pointers.
    pub unsafe fn forward_full(
        &self,
        handle: CublasHandleT,
        input: *const u8,
        wqkv: *const u8,
        qkv_temp: *mut u8,
        q: *mut u8,
        k: *mut u8,
        v: *mut u8,
        m: i32,
        hidden: i32,
        q_dim: i32,
        k_dim: i32,
        v_dim: i32,
        stream: Option<CudaStreamT>,
    ) -> CudaResult<()> {
        let stream = stream.unwrap_or(ptr::null_mut());

        match self.dtype {
            DataType::F32 => {
                fused_qkv_full_fp32(
                    handle,
                    input as *const f32,
                    wqkv as *const f32,
                    qkv_temp as *mut f32,
                    q as *mut f32,
                    k as *mut f32,
                    v as *mut f32,
                    m,
                    hidden,
                    q_dim,
                    k_dim,
                    v_dim,
                    stream,
                );
            }
            DataType::F16 => {
                fused_qkv_full_fp16(
                    handle,
                    input as *const c_void,
                    wqkv as *const c_void,
                    qkv_temp as *mut c_void,
                    q as *mut c_void,
                    k as *mut c_void,
                    v as *mut c_void,
                    m,
                    hidden,
                    q_dim,
                    k_dim,
                    v_dim,
                    stream,
                );
            }
            _ => {
                return Err(CudaError::UnsupportedDataType(format!(
                    "FusedQkvProjection only supports F32 and F16, got {:?}",
                    self.dtype
                )));
            }
        }

        crate::check_cuda_error()?;
        Ok(())
    }
}

/// Fused MLP Gate+Up Projection operator (#18 follow-on, Tier 2).
///
/// Splits a fused `gate_up` GEMM output `[M, 2*intermediate]` column-wise into
/// `gate [M, intermediate]` and `up [M, intermediate]` (the two equal-sized
/// halves), which then feed the existing `Swiglu` op. The fused GEMM itself is
/// handled by the existing `Gemm` dispatch (trans_b); this struct only does the
/// column-wise split, mirroring `FusedQkvProjection::split_qkv`.
///
/// Memory layout (row-major):
/// - gate_up: [M, 2*intermediate]
/// - gate:    [M, intermediate]  (cols 0..intermediate)
/// - up:      [M, intermediate]  (cols intermediate..2*intermediate)
pub struct FusedMlpProjection {
    dtype: DataType,
}

impl FusedMlpProjection {
    pub fn new(dtype: DataType) -> Self {
        Self { dtype }
    }

    /// Split fused gate_up output into separate gate, up tensors.
    ///
    /// # Arguments
    ///
    /// * `gate_up` - Input concatenated gate+up [M, 2*intermediate]
    /// * `gate` - Output gate tensor [M, intermediate]
    /// * `up` - Output up tensor [M, intermediate]
    /// * `m` - Batch * sequence length
    /// * `intermediate` - Per-projection (intermediate) dimension
    /// * `stream` - Optional CUDA stream
    ///
    /// # Safety
    ///
    /// All pointers must be valid device pointers.
    pub unsafe fn split_gate_up(
        &self,
        gate_up: *const u8,
        gate: *mut u8,
        up: *mut u8,
        m: i32,
        intermediate: i32,
        stream: Option<CudaStreamT>,
    ) -> CudaResult<()> {
        let stream = stream.unwrap_or(ptr::null_mut());

        match self.dtype {
            DataType::F32 => {
                launch_split_gate_up_fp32(
                    gate_up as *const f32,
                    gate as *mut f32,
                    up as *mut f32,
                    m,
                    intermediate,
                    stream,
                );
            }
            DataType::F16 => {
                launch_split_gate_up_fp16(
                    gate_up as *const c_void,
                    gate as *mut c_void,
                    up as *mut c_void,
                    m,
                    intermediate,
                    stream,
                );
            }
            _ => {
                return Err(CudaError::UnsupportedDataType(format!(
                    "FusedMlpProjection only supports F32 and F16, got {:?}",
                    self.dtype
                )));
            }
        }

        crate::check_cuda_error()?;
        Ok(())
    }
}

/// Fused GEMM + Bias operator (without activation)
///
/// Computes: C = alpha * A @ B + bias
///
/// This is simpler than FusedGemmBiasGelu but useful when
/// no activation is needed (e.g., output projection).
pub struct FusedGemmBias {
    dtype: DataType,
}

impl FusedGemmBias {
    pub fn new(dtype: DataType) -> Self {
        Self { dtype }
    }

    /// Compute: C = alpha * A @ B + bias
    ///
    /// # Arguments
    ///
    /// * `handle` - cuBLAS handle
    /// * `m` - Number of rows in A and C
    /// * `n` - Number of columns in B and C
    /// * `k` - Number of columns in A and rows in B
    /// * `alpha` - Scalar multiplier
    /// * `a` - Matrix A [M, K]
    /// * `b` - Matrix B [K, N]
    /// * `bias` - Bias vector [N]
    /// * `c` - Output matrix C [M, N]
    /// * `stream` - Optional CUDA stream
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
                gemm_bias_fp32(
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
                gemm_bias_fp16(
                    handle,
                    m,
                    n,
                    k,
                    alpha,
                    a as *const c_void,
                    b as *const c_void,
                    bias as *const c_void,
                    c as *mut c_void,
                    stream,
                );
            }
            _ => {
                return Err(CudaError::UnsupportedDataType(format!(
                    "FusedGemmBias only supports F32 and F16, got {:?}",
                    self.dtype
                )));
            }
        }

        crate::check_cuda_error()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fused_rmsnorm_gemm_creation() {
        let op = FusedRmsNormGemm::new(1e-5, DataType::F32);
        assert_eq!(op.eps, 1e-5);
    }

    #[test]
    fn test_fused_qkv_projection_creation() {
        let op = FusedQkvProjection::new(DataType::F32);
        assert_eq!(op.dtype, DataType::F32);
    }

    #[test]
    fn test_fused_mlp_projection_creation() {
        let op = FusedMlpProjection::new(DataType::F32);
        assert_eq!(op.dtype, DataType::F32);
    }

    #[test]
    fn test_fused_gemm_bias_creation() {
        let op = FusedGemmBias::new(DataType::F16);
        assert_eq!(op.dtype, DataType::F16);
    }
}
