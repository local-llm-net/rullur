//! FP8 CUDA Kernels (Hopper+)
//!
//! Wrappers and helpers for FP8 GEMM via cuBLAS-Lt and FP8 FlashAttention.
//! All operations require SM90+ (Hopper).

use crate::ffi;
use crate::{CudaError, CudaResult};

/// FP8 GEMM via cuBLAS-Lt.
///
/// Wraps `fp8_gemm_cublaslt` for high-performance matrix multiplication
/// with E4M3 or E5M2 inputs.
#[cfg(feature = "cuda")]
pub struct Fp8GemmCuda;

#[cfg(feature = "cuda")]
impl Fp8GemmCuda {
    /// Execute FP8 GEMM: C = alpha * A @ B + beta * C
    ///
    /// # Safety
    /// All pointers must be valid device pointers allocated on the same stream.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn execute(
        handle: ffi::CublasLtHandleT,
        trans_a: bool,
        trans_b: bool,
        m: i32,
        n: i32,
        k: i32,
        alpha: f32,
        a: *const std::ffi::c_void,
        a_type: i32,
        b: *const std::ffi::c_void,
        b_type: i32,
        beta: f32,
        c: *mut std::ffi::c_void,
        c_type: i32,
        stream: ffi::CudaStreamT,
    ) -> CudaResult<()> {
        let status = ffi::fp8_gemm_cublaslt(
            handle, trans_a, trans_b, m, n, k, alpha, a, a_type, b, b_type, beta, c, c_type, stream,
        );
        if status != ffi::CUBLAS_STATUS_SUCCESS {
            return Err(CudaError::Cublas(format!(
                "fp8_gemm_cublaslt failed with status {}",
                status
            )));
        }
        Ok(())
    }
}

/// FP8 FlashAttention (Hopper-optimized).
///
/// Uses FP8 for Q/K/V tensors with FP32 accumulation.
#[cfg(feature = "cuda")]
pub struct Fp8FlashAttentionCuda;

#[cfg(feature = "cuda")]
impl Fp8FlashAttentionCuda {
    /// Launch FP8 FlashAttention kernel.
    ///
    /// # Safety
    /// All pointers must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        q: *const std::ffi::c_void,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        o: *mut f32,
        batch_size: i32,
        q_seq_len: i32,
        kv_seq_len: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        causal: bool,
        stream: ffi::CudaStreamT,
    ) {
        ffi::launch_fp8_flash_attention(
            q,
            k,
            v,
            o,
            batch_size,
            q_seq_len,
            kv_seq_len,
            num_q_heads,
            num_kv_heads,
            head_dim,
            causal,
            stream,
        );
    }
}
