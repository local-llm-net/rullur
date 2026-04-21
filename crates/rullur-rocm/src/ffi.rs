//! FFI bindings for HIP/ROCm kernels

use std::os::raw::{c_float, c_int, c_void};

// HIP types
pub type HipStream = *mut c_void;
pub type RocblasHandle = *mut c_void;

// ============================================================================
// Flash Attention
// ============================================================================

#[cfg(feature = "rocm")]
extern "C" {
    pub fn launch_flash_attention_fp32(
        q: *const c_float,
        k: *const c_float,
        v: *const c_float,
        o: *mut c_float,
        batch_size: c_int,
        num_heads: c_int,
        seq_len: c_int,
        head_dim: c_int,
        scale: c_float,
        causal: bool,
        stream: HipStream,
    );

    pub fn launch_flash_attention_fp16(
        q: *const c_void,
        k: *const c_void,
        v: *const c_void,
        o: *mut c_void,
        batch_size: c_int,
        num_heads: c_int,
        seq_len: c_int,
        head_dim: c_int,
        scale: c_float,
        causal: bool,
        stream: HipStream,
    );
}

// ============================================================================
// Fused Kernels
// ============================================================================

#[cfg(feature = "rocm")]
extern "C" {
    pub fn gemm_bias_gelu_fp32(
        handle: RocblasHandle,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: c_float,
        a: *const c_float,
        b: *const c_float,
        bias: *const c_float,
        c: *mut c_float,
        stream: HipStream,
    );

    pub fn gemm_bias_gelu_fp16(
        handle: RocblasHandle,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: c_float,
        a: *const c_void,
        b: *const c_void,
        bias: *const c_void,
        c: *mut c_void,
        stream: HipStream,
    );

    pub fn launch_rmsnorm_fp32(
        input: *const c_float,
        weight: *const c_float,
        output: *mut c_float,
        m: c_int,
        n: c_int,
        eps: c_float,
        stream: HipStream,
    );

    pub fn launch_rmsnorm_fp16(
        input: *const c_void,
        weight: *const c_void,
        output: *mut c_void,
        m: c_int,
        n: c_int,
        eps: c_float,
        stream: HipStream,
    );

    pub fn launch_layernorm_fp32(
        input: *const c_float,
        gamma: *const c_float,
        beta: *const c_float,
        output: *mut c_float,
        m: c_int,
        n: c_int,
        eps: c_float,
        stream: HipStream,
    );

    pub fn launch_rmsnorm_unweighted_fp32(
        input: *const c_float,
        output: *mut c_float,
        m: c_int,
        n: c_int,
        eps: c_float,
        stream: HipStream,
    );

    pub fn launch_embedding_lookup_u32_f32(
        token_ids: *const u32,
        embedding_table: *const c_float,
        output: *mut c_float,
        num_tokens: c_int,
        vocab_size: c_int,
        hidden_size: c_int,
        stream: HipStream,
    );

    pub fn launch_elementwise_binary_fp32(
        a: *const c_float,
        b: *const c_float,
        output: *mut c_float,
        a_rows: c_int,
        b_rows: c_int,
        cols: c_int,
        op_type: c_int,
        stream: HipStream,
    );

    pub fn launch_swiglu_fp32(
        gate: *const c_float,
        up: *const c_float,
        output: *mut c_float,
        rows: c_int,
        cols: c_int,
        stream: HipStream,
    );
}

// ============================================================================
// RoPE
// ============================================================================

#[cfg(feature = "rocm")]
extern "C" {
    pub fn launch_rope_forward_fp32(
        input: *const c_float,
        output: *mut c_float,
        cos_cache: *const c_float,
        sin_cache: *const c_float,
        batch_size: c_int,
        seq_len: c_int,
        num_heads: c_int,
        head_dim: c_int,
        stream: HipStream,
    );

    pub fn launch_rope_forward_fp16(
        input: *const c_void,
        output: *mut c_void,
        cos_cache: *const c_void,
        sin_cache: *const c_void,
        batch_size: c_int,
        seq_len: c_int,
        num_heads: c_int,
        head_dim: c_int,
        stream: HipStream,
    );

    pub fn launch_rope_forward_mqa_fp32(
        input: *const c_float,
        output: *mut c_float,
        cos_cache: *const c_float,
        sin_cache: *const c_float,
        batch_size: c_int,
        seq_len: c_int,
        num_q_heads: c_int,
        num_kv_heads: c_int,
        head_dim: c_int,
        is_query: bool,
        stream: HipStream,
    );

    pub fn launch_build_rope_cache_fp32(
        cos_cache: *mut c_float,
        sin_cache: *mut c_float,
        max_seq_len: c_int,
        head_dim: c_int,
        base: c_float,
        stream: HipStream,
    );

    pub fn launch_build_rope_cache_fp16(
        cos_cache: *mut c_void,
        sin_cache: *mut c_void,
        max_seq_len: c_int,
        head_dim: c_int,
        base: c_float,
        stream: HipStream,
    );
}

// ============================================================================
// INT8 GEMM
// ============================================================================

#[cfg(feature = "rocm")]
extern "C" {
    pub fn launch_int8_gemm_fp32(
        a: *const c_float,
        w: *const i8,
        scales: *const c_float,
        zeros: *const c_float,
        bias: *const c_float,
        c: *mut c_float,
        m: c_int,
        n: c_int,
        k: c_int,
        group_size: c_int,
        use_vectorized: bool,
        stream: HipStream,
    );

    pub fn launch_int8_gemm_fp16(
        a: *const c_void,
        w: *const i8,
        scales: *const c_void,
        zeros: *const c_void,
        bias: *const c_void,
        c: *mut c_void,
        m: c_int,
        n: c_int,
        k: c_int,
        group_size: c_int,
        stream: HipStream,
    );

    pub fn launch_int4_gemm(
        a: *const c_float,
        w_packed: *const u8,
        scales: *const c_float,
        zeros: *const c_float,
        bias: *const c_float,
        c: *mut c_float,
        m: c_int,
        n: c_int,
        k: c_int,
        group_size: c_int,
        stream: HipStream,
    );
}

// ============================================================================
// HIP Runtime FFI
// ============================================================================

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum HipError {
    Success = 0,
    InvalidValue = 1,
    OutOfMemory = 2,
    NotInitialized = 3,
    Deinitialized = 4,
    ProfilerDisabled = 5,
    ProfilerNotInitialized = 6,
    ProfilerAlreadyStarted = 7,
    ProfilerAlreadyStopped = 8,
    InvalidConfiguration = 9,
    InvalidPitchValue = 12,
    InvalidSymbol = 13,
    InvalidDevicePointer = 17,
    InvalidTexture = 18,
    InvalidTextureBinding = 19,
    InvalidChannelDescriptor = 20,
    InvalidMemcpyDirection = 21,
    UnknownError = 999,
}

#[cfg(feature = "rocm")]
#[link(name = "amdhip64")]
extern "C" {
    pub fn hipMalloc(ptr: *mut *mut c_void, size: usize) -> HipError;
    pub fn hipFree(ptr: *mut c_void) -> HipError;
    pub fn hipMemcpy(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        kind: c_int,
    ) -> HipError;
    pub fn hipMemcpyAsync(
        dst: *mut c_void,
        src: *const c_void,
        size: usize,
        kind: c_int,
        stream: HipStream,
    ) -> HipError;
    pub fn hipMemset(ptr: *mut c_void, value: c_int, size: usize) -> HipError;
    pub fn hipMemsetAsync(
        ptr: *mut c_void,
        value: c_int,
        size: usize,
        stream: HipStream,
    ) -> HipError;
    pub fn hipStreamCreate(stream: *mut HipStream) -> HipError;
    pub fn hipStreamDestroy(stream: HipStream) -> HipError;
    pub fn hipStreamSynchronize(stream: HipStream) -> HipError;
    pub fn hipDeviceSynchronize() -> HipError;
    pub fn hipGetDeviceCount(count: *mut c_int) -> HipError;
    pub fn hipSetDevice(device: c_int) -> HipError;
    pub fn hipGetDevice(device: *mut c_int) -> HipError;
    pub fn hipDeviceReset() -> HipError;
    pub fn hipGetLastError() -> HipError;
    pub fn hipGetErrorString(error: HipError) -> *const i8;
    pub fn hipMemGetInfo(free: *mut usize, total: *mut usize) -> HipError;
}

// Memory copy kinds
pub const HIP_MEMCPY_HOST_TO_HOST: c_int = 0;
pub const HIP_MEMCPY_HOST_TO_DEVICE: c_int = 1;
pub const HIP_MEMCPY_DEVICE_TO_HOST: c_int = 2;
pub const HIP_MEMCPY_DEVICE_TO_DEVICE: c_int = 3;

// ============================================================================
// rocBLAS FFI
// ============================================================================

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum RocblasStatus {
    Success = 0,
    InvalidHandle = 1,
    NotImplemented = 2,
    InvalidPointer = 3,
    InvalidSize = 4,
    MemoryError = 5,
    InternalError = 6,
}

#[repr(C)]
#[derive(Debug, Copy, Clone, PartialEq, Eq)]
pub enum RocblasOperation {
    None = 111,
    Transpose = 112,
    ConjugateTranspose = 113,
}

#[cfg(feature = "rocm")]
#[link(name = "rocblas")]
extern "C" {
    pub fn rocblas_create_handle(handle: *mut RocblasHandle) -> RocblasStatus;
    pub fn rocblas_destroy_handle(handle: RocblasHandle) -> RocblasStatus;
    pub fn rocblas_set_stream(handle: RocblasHandle, stream: HipStream) -> RocblasStatus;

    pub fn rocblas_sgemm(
        handle: RocblasHandle,
        trans_a: RocblasOperation,
        trans_b: RocblasOperation,
        m: c_int,
        n: c_int,
        k: c_int,
        alpha: *const c_float,
        a: *const c_float,
        lda: c_int,
        b: *const c_float,
        ldb: c_int,
        beta: *const c_float,
        c: *mut c_float,
        ldc: c_int,
    ) -> RocblasStatus;
}
