//! BF16 CUDA Kernels (Ampere+)
//!
//! Wrappers for BF16 FlashAttention, RMSNorm, and RoPE.
//! All operations require SM80+ (Ampere) for native BF16 support.

use crate::ffi;
use crate::CudaResult;

/// BF16 FlashAttention (Ampere+/Hopper).
///
/// Uses `__nv_bfloat16` / `__nv_bfloat162` for vectorized memory ops.
#[cfg(feature = "cuda")]
pub struct Bf16FlashAttentionCuda;

#[cfg(feature = "cuda")]
impl Bf16FlashAttentionCuda {
    /// Launch BF16 FlashAttention kernel.
    ///
    /// # Safety
    /// All pointers must be valid device pointers.
    #[allow(clippy::too_many_arguments)]
    pub unsafe fn launch(
        q: *const std::ffi::c_void,
        k: *const std::ffi::c_void,
        v: *const std::ffi::c_void,
        o: *mut std::ffi::c_void,
        batch_size: i32,
        q_seq_len: i32,
        kv_seq_len: i32,
        num_q_heads: i32,
        num_kv_heads: i32,
        head_dim: i32,
        causal: bool,
        stream: ffi::CudaStreamT,
    ) {
        ffi::launch_bf16_flash_attention(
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

/// BF16 RMSNorm (Ampere+/Hopper).
///
/// Vectorized loads/stores with `__nv_bfloat162`.
#[cfg(feature = "cuda")]
pub struct Bf16RmsNormCuda;

#[cfg(feature = "cuda")]
impl Bf16RmsNormCuda {
    /// Launch BF16 RMSNorm kernel.
    ///
    /// # Safety
    /// All pointers must be valid device pointers.
    pub unsafe fn launch(
        input: *const std::ffi::c_void,
        weight: *const std::ffi::c_void,
        output: *mut std::ffi::c_void,
        batch_size: i32,
        seq_len: i32,
        hidden_size: i32,
        eps: f32,
        stream: ffi::CudaStreamT,
    ) {
        ffi::launch_bf16_rmsnorm(
            input,
            weight,
            output,
            batch_size,
            seq_len,
            hidden_size,
            eps,
            stream,
        );
    }
}

/// BF16 RoPE (Ampere+/Hopper).
///
/// Vectorized sine/cosine computation with `__nv_bfloat162`.
#[cfg(feature = "cuda")]
pub struct Bf16RoPECuda;

#[cfg(feature = "cuda")]
impl Bf16RoPECuda {
    /// Launch BF16 RoPE kernel.
    ///
    /// # Safety
    /// All pointers must be valid device pointers.
    pub unsafe fn launch(
        input: *const std::ffi::c_void,
        output: *mut std::ffi::c_void,
        cos_cache: *const std::ffi::c_void,
        sin_cache: *const std::ffi::c_void,
        batch_size: i32,
        seq_len: i32,
        num_heads: i32,
        head_dim: i32,
        rotary_dim: i32,
        stream: ffi::CudaStreamT,
    ) {
        ffi::launch_bf16_rope(
            input, output, cos_cache, sin_cache, batch_size, seq_len, num_heads, head_dim,
            rotary_dim, stream,
        );
    }
}
