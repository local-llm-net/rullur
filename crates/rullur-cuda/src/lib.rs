//! CUDA Backend for Rullur
//!
//! This crate provides CUDA implementations of performance-critical operations:
//! - Flash Attention
//! - Fused kernels (GEMM+Bias+GELU, LayerNorm, etc.)
//! - RoPE (Rotary Position Embedding)
//! - FP16 operations with tensor cores
//!
//! # Features
//!
//! All CUDA functionality is gated behind the `cuda` feature flag.
//!
//! # Example
//!
//! ```rust,ignore
//! use rullur_cuda::{FlashAttention, FlashAttentionConfig};
//! use rullur_core::DataType;
//!
//! let config = FlashAttentionConfig {
//!     causal: true,
//!     scale: 0.125, // 1/sqrt(64)
//! };
//!
//! let flash_attn = FlashAttention::new(config, DataType::F32);
//! ```

#![allow(dead_code)]

#[cfg(feature = "cuda")]
use half;
#[cfg(feature = "cuda")]
use parking_lot::{Mutex, RwLock};
#[cfg(feature = "cuda")]
use rullur_core::{
    Backend, BackendType, BufferId, BufferMap, DataType, MicroOpTrait, Result as RullurResult,
    RullurError, TensorShape,
};
#[cfg(feature = "cuda")]
use rullur_cpu::CpuBackend;
#[cfg(feature = "cuda")]
use rullur_micro_ops::{BinaryOp, MicroOp, MicroOpType};
#[cfg(feature = "cuda")]
use std::collections::{HashMap, HashSet};
#[cfg(feature = "cuda")]
use std::ffi::c_void;
#[cfg(feature = "cuda")]
use std::sync::atomic::{AtomicBool, AtomicU64, AtomicUsize, Ordering};
#[cfg(feature = "cuda")]
use std::sync::Arc;

pub mod ffi;

#[cfg(feature = "cuda")]
pub mod cuda_context;
// Flash Attention v1 module removed — superseded by flash_attention_v2.
#[cfg(feature = "cuda")]
pub mod fused;
#[cfg(feature = "cuda")]
pub mod fused_ops;
#[cfg(feature = "cuda")]
pub mod rope;

// New micro-ops for feature parity
#[cfg(feature = "cuda")]
pub mod awq;

// Hardware-specific accelerations
#[cfg(feature = "cuda")]
pub mod flash_attention_v2;
#[cfg(feature = "cuda")]
pub mod tensor_cores;

// Advanced memory management
#[cfg(feature = "cuda")]
pub mod gptq_kernels;
#[cfg(feature = "cuda")]
pub mod paged_attention;

// CUDA Graph capture and replay
#[cfg(feature = "cuda")]
pub mod cuda_graph;

// BF16/FP8 hardware-specific kernels
#[cfg(feature = "cuda")]
pub mod bf16_kernels;
#[cfg(feature = "cuda")]
pub mod fp8_kernels;

// Custom kernel runtime compilation and loading (Triton-equivalent)
#[cfg(feature = "cuda")]
pub mod custom_kernels;

// Mamba State-Space Model kernels
#[cfg(feature = "cuda")]
pub mod mamba;

#[cfg(feature = "cuda")]
pub use awq::{AwqDequantize, AwqGemm};
#[cfg(feature = "cuda")]
pub use cuda_context::{CudaContext, CudaStream};
// Flash Attention v1 re-exports removed — use FlashAttentionV2 below.
#[cfg(feature = "cuda")]
pub use fused::{FusedGemmBiasGelu, LayerNorm, RmsNorm};
#[cfg(feature = "cuda")]
pub use fused_ops::{FusedGemmBias, FusedMlpProjection, FusedQkvProjection, FusedRmsNormGemm};
#[cfg(feature = "cuda")]
pub use rope::{RoPE, RoPECache};

// Tensor Core exports
#[cfg(feature = "cuda")]
pub use tensor_cores::{
    init_tensor_cores, TensorCoreCapability, TensorCoreGemm, TensorCoreGemmBiasGelu,
};

// Flash Attention V2 exports
#[cfg(feature = "cuda")]
pub use flash_attention_v2::{FlashAttentionComparison, FlashAttentionV2, FlashAttentionV2Config};

// PagedAttention exports
#[cfg(feature = "cuda")]
pub use paged_attention::{PagedAttention, PagedAttentionComparison, PagedAttentionV2};

// KV Cache exports
#[cfg(feature = "cuda")]
pub mod kv_cache;
#[cfg(feature = "cuda")]
pub use kv_cache::{CudaKVCache, CudaKVCacheLayer};

// GPTQ exports
#[cfg(feature = "cuda")]
pub use gptq_kernels::{GptqDequantizeInt4, GptqDequantizeInt8, GptqGemmInt4};

// CUDA Graph export
#[cfg(feature = "cuda")]
pub use cuda_graph::CudaGraph;

// Custom kernel exports
#[cfg(feature = "cuda")]
pub use custom_kernels::{CustomKernelRegistry, KernelInfo};

// Mamba exports
#[cfg(feature = "cuda")]
pub use mamba::{DiscretizeDelta, MambaConfig, SelectiveScan};

use thiserror::Error;

/// CUDA error type
#[derive(Error, Debug)]
pub enum CudaError {
    #[error("CUDA runtime error: {0}")]
    Runtime(String),

    #[error("cuBLAS error: {0}")]
    Cublas(String),

    #[error("Unsupported data type: {0}")]
    UnsupportedDataType(String),

    #[error("Invalid argument: {0}")]
    InvalidArgument(String),

    #[error("Memory allocation failed")]
    OutOfMemory,

    #[error("Kernel launch failed")]
    KernelLaunch,
}

pub type CudaResult<T> = Result<T, CudaError>;

/// Check last CUDA error
#[cfg(feature = "cuda")]
pub fn check_cuda_error() -> CudaResult<()> {
    unsafe {
        let error = ffi::cudaGetLastError();
        if error != ffi::CUDA_SUCCESS {
            let msg_ptr = ffi::cudaGetErrorString(error);
            let msg = std::ffi::CStr::from_ptr(msg_ptr)
                .to_str()
                .unwrap_or("Unknown CUDA error");
            return Err(CudaError::Runtime(msg.to_string()));
        }
    }
    Ok(())
}

/// CUDA backend for high-level memory management operations
///
/// This provides a higher-level API for CUDA operations with
/// automatic memory management.
#[cfg(feature = "cuda")]
pub struct CudaBackend {
    device_id: i32,
    stream: ffi::CudaStreamT,
    cublas_handle: ffi::CublasHandleT,
    buffers: RwLock<HashMap<BufferId, DeviceBufferRecord>>,
    rope_caches: RwLock<HashMap<(u32, usize, usize, DataType), Arc<RoPECache>>>,
    next_buffer_id: AtomicU64,
    warned_cpu_bridge: AtomicBool,
    fallback_counts: RwLock<HashMap<String, u64>>,
    backend_type: BackendType,
    total_memory_bytes: usize,
    /// GPU-resident KV cache for autoregressive serving.
    kv_cache: RwLock<Option<CudaKVCache>>,
    /// Tracks which attention layer we're currently processing (resets each forward pass).
    attn_layer_counter: AtomicU64,
    /// Per-session GPU KV cache slot allocator.
    /// Maps active `request_id` to a `batch_idx` within the GPU KV cache.
    /// v1 starts with a single active request (batch_size=1); graduating to
    /// continuous batching requires using multiple slots.
    kv_cache_slots: RwLock<HashMap<u64, usize>>,
    /// Free batch indices available for allocation in the KV cache.
    kv_cache_free_slots: Mutex<Vec<usize>>,
    /// KV cache batch index (slot) for the request currently driving this
    /// forward pass. Set explicitly by `reset_request_state` (D011 step 2b)
    /// — replacing the former single global `current_request_id: Mutex<
    /// Option<u64>>` + `current_batch_idx()` request-id→slot lookup, which
    /// collapsed every active request to one slot and was a latent
    /// decode-corruption landmine once the batcher could schedule >1 decode
    /// request. This is still a single value (correct for gpu_max_batch=1,
    /// the default); Step 3 of D011 threads per-request batch_idx into the
    /// attention call site without any backend-global in the way.
    active_batch_idx: AtomicUsize,
    /// Per-request decode state staged by `set_decode_batch_state` (D011 step 3,
    /// MEDIUM). `decode_batch_slots[b]` is the KV cache slot for Q-row `b`;
    /// `decode_start_positions[b]` is that request's RoPE start position
    /// (= seq_len - 1). Both are Q-row-ordered (indexed by the Q tensor's batch
    /// dim) and staged once per decode step before `run()` / `run_with_graph()`.
    /// Empty outside a decode pass — the attention/RoPE dispatches fall back to
    /// the single-`active_batch_idx` scalar path (prefill, or `gpu_max_batch=1`
    /// when staging was skipped). With the per-request launch loop, `batch=1`
    /// stages a length-1 array and runs one iteration — identical to the
    /// scalar path, so behavior is preserved for the default `gpu_max_batch=1`.
    decode_batch_slots: RwLock<Vec<usize>>,
    decode_start_positions: RwLock<Vec<usize>>,
    /// Cache of captured CUDA graphs keyed by operation signature.
    graph_cache: RwLock<HashMap<String, CudaGraph>>,
    /// Whether to use CUDA graph capture/replay for eligible operations.
    use_cuda_graphs: AtomicBool,
    /// Free-list of device buffers keyed by allocation size (bytes) for O(1)
    /// reuse by `resize_buffer`. Eliminates the per-step `cudaMalloc` + zeroing
    /// H2D copy + `cudaFree` that `prepare_for_decode_batch`'s grow/shrink
    /// inflicts at batch>1 (the D026 host-path culprit — `host_us` 57us at
    /// batch=1 vs ~5ms at batch=2, scaling linearly with batch). Env-gated
    /// `RULLUR_BUFFER_POOL=1` (default OFF; default path byte-identical —
    /// activations are always overwritten before read, so skipping the zeroing
    /// on reuse is correctness-preserving; persistent buffers like the 4D KV
    /// cache are 4D-shaped and never hit a resize arm, so they always allocate
    /// fresh + zeroed at init).
    free_pool: RwLock<HashMap<usize, Vec<CudaBuffer<u8>>>>,
}

#[cfg(feature = "cuda")]
struct DeviceBufferRecord {
    buffer: CudaBuffer<u8>,
    shape: TensorShape,
}

#[cfg(feature = "cuda")]
impl CudaBackend {
    /// Create a new CUDA backend
    pub fn new(device_id: i32) -> CudaResult<Self> {
        let mut stream: ffi::CudaStreamT = std::ptr::null_mut();
        unsafe {
            let result = ffi::cudaStreamCreate(&mut stream);
            if result != ffi::CUDA_SUCCESS {
                return Err(CudaError::Runtime(
                    "Failed to create CUDA stream".to_string(),
                ));
            }
        }

        let mut cublas_handle: ffi::CublasHandleT = std::ptr::null_mut();
        unsafe {
            let result = ffi::cublasCreate_v2(&mut cublas_handle);
            if result != ffi::CUBLAS_STATUS_SUCCESS {
                ffi::cudaStreamDestroy(stream);
                return Err(CudaError::Cublas(
                    "Failed to create cuBLAS handle".to_string(),
                ));
            }

            let result = ffi::cublasSetStream_v2(cublas_handle, stream);
            if result != ffi::CUBLAS_STATUS_SUCCESS {
                ffi::cublasDestroy_v2(cublas_handle);
                ffi::cudaStreamDestroy(stream);
                return Err(CudaError::Cublas(
                    "Failed to bind cuBLAS handle to stream".to_string(),
                ));
            }
        }

        // Enable tensor core math mode for Ampere+ GPUs
        // Must read sm_version from env since self isn't constructed yet
        let backend_type = detect_backend_type();
        let sm_ver = match backend_type {
            BackendType::CudaAmpere => 80,
            BackendType::CudaAda => 89,
            BackendType::CudaHopper => 90,
            BackendType::CudaBlackwell => 100,
            _ => 0,
        };
        if sm_ver >= 80 {
            unsafe {
                ffi::cublasSetMathMode(cublas_handle, ffi::CUBLAS_TENSOR_OP_MATH);
            }
            // Note: We intentionally don't check the return value here.
            // If it fails (e.g., on older hardware), we fall back to default math.
        }

        Ok(Self {
            device_id,
            stream,
            cublas_handle,
            buffers: RwLock::new(HashMap::new()),
            rope_caches: RwLock::new(HashMap::new()),
            next_buffer_id: AtomicU64::new(1),
            warned_cpu_bridge: AtomicBool::new(false),
            fallback_counts: RwLock::new(HashMap::new()),
            backend_type: detect_backend_type(),
            total_memory_bytes: detect_total_memory_bytes(),
            kv_cache: RwLock::new(None),
            attn_layer_counter: AtomicU64::new(0),
            kv_cache_slots: RwLock::new(HashMap::new()),
            kv_cache_free_slots: Mutex::new(Vec::new()),
            active_batch_idx: AtomicUsize::new(0),
            decode_batch_slots: RwLock::new(Vec::new()),
            decode_start_positions: RwLock::new(Vec::new()),
            graph_cache: RwLock::new(HashMap::new()),
            use_cuda_graphs: AtomicBool::new(false),
            free_pool: RwLock::new(HashMap::new()),
        })
    }

    /// Synchronize the CUDA stream
    pub fn synchronize(&self) -> RullurResult<()> {
        unsafe {
            let result = ffi::cudaStreamSynchronize(self.stream);
            if result != ffi::CUDA_SUCCESS {
                return Err(RullurError::Cuda(
                    "CUDA stream synchronization failed".to_string(),
                ));
            }
        }
        Ok(())
    }

    /// Create + record a CUDA event on this backend's stream (D026
    /// `RULLUR_PROFILE_DECODE` GPU-time split). The event is recorded at the
    /// stream's current position; pairing two marks with `event_elapsed_ms`
    /// yields true GPU-side time between them (host launch overhead excluded).
    /// Profiling-only — the default decode path never calls this.
    pub fn record_event(&self) -> RullurResult<ffi::CudaEventT> {
        unsafe {
            let mut evt: ffi::CudaEventT = std::ptr::null_mut();
            let r = ffi::cudaEventCreate(&mut evt);
            if r != ffi::CUDA_SUCCESS {
                return Err(RullurError::Cuda(format!(
                    "cudaEventCreate failed: {}",
                    r
                )));
            }
            let r = ffi::cudaEventRecord(evt, self.stream);
            if r != ffi::CUDA_SUCCESS {
                ffi::cudaEventDestroy(evt);
                return Err(RullurError::Cuda(format!(
                    "cudaEventRecord failed: {}",
                    r
                )));
            }
            Ok(evt)
        }
    }

    /// Destroy a CUDA event previously returned by `record_event`.
    pub fn destroy_event(&self, evt: ffi::CudaEventT) {
        if !evt.is_null() {
            unsafe {
                let _ = ffi::cudaEventDestroy(evt);
            }
        }
    }

    /// Elapsed GPU milliseconds between a `start` and `end` event pair (both
    /// must have been recorded). The `end` event is recorded AFTER
    /// `run_with_graph` returns — but `executor.execute`'s sync drains the
    /// stream only up to the kernels; the `end` record (queued after) is still
    /// PENDING when we reach this call, so `cudaEventElapsedTime` would return
    /// `cudaErrorNotReady` (silently → kernel_us=0 via the caller's
    /// `unwrap_or(0.0)`). We therefore `cudaEventSynchronize(end)` first to
    /// block until the `end` record completes. `start` was recorded before the
    /// kernels and is already complete (execute synced). Returns the true GPU
    /// kernel-execution time between the two marks.
    pub fn event_elapsed_ms(
        &self,
        start: ffi::CudaEventT,
        end: ffi::CudaEventT,
    ) -> RullurResult<f32> {
        unsafe {
            // Wait for the `end` event's record to be processed by the GPU
            // (it was queued after execute's sync, so it is still pending).
            let r = ffi::cudaEventSynchronize(end);
            if r != ffi::CUDA_SUCCESS {
                return Err(RullurError::Cuda(format!(
                    "cudaEventSynchronize(end) failed: {}",
                    r
                )));
            }
            let mut ms: f32 = 0.0;
            let r = ffi::cudaEventElapsedTime(&mut ms, start, end);
            if r != ffi::CUDA_SUCCESS {
                return Err(RullurError::Cuda(format!(
                    "cudaEventElapsedTime failed: {}",
                    r
                )));
            }
            Ok(ms)
        }
    }

    /// Get the CUDA stream
    pub fn stream(&self) -> CudaStreamWrapper {
        CudaStreamWrapper(self.stream)
    }

    /// Allocate device memory
    pub fn allocate<T>(&self, len: usize) -> CudaResult<CudaBuffer<T>> {
        CudaBuffer::new(len)
    }

    /// Upload data to device
    pub fn upload<T>(&self, data: &[T]) -> CudaResult<CudaBuffer<T>> {
        let mut buffer = CudaBuffer::new(data.len())?;
        buffer.copy_from_host(data)?;
        Ok(buffer)
    }

    /// Upload i32 data to device
    pub fn upload_i32(&self, data: &[i32]) -> CudaResult<CudaBuffer<i32>> {
        self.upload(data)
    }

    /// Upload u8 data to device
    pub fn upload_u8(&self, data: &[u8]) -> CudaResult<CudaBuffer<u8>> {
        self.upload(data)
    }

    /// Upload i8 data to device
    pub fn upload_i8(&self, data: &[i8]) -> CudaResult<CudaBuffer<i8>> {
        self.upload(data)
    }

    /// Download data from device
    pub fn download<T>(&self, buffer: &CudaBuffer<T>, dst: &mut [T]) -> CudaResult<()> {
        buffer.copy_to_host(dst)
    }

    /// Check last CUDA error
    pub fn check_last_error(&self) -> CudaResult<()> {
        check_cuda_error()
    }

    fn allocated_bytes(&self) -> usize {
        self.buffers
            .read()
            .values()
            .map(|record| record.shape.size_bytes())
            .sum()
    }

    fn ensure_cpu_bridge_warning(&self) {
        if !self.warned_cpu_bridge.swap(true, Ordering::SeqCst) {
            eprintln!(
                "warning: CUDA backend is using the temporary CPU execution bridge for micro-op execution; GPU buffers are real, but compute still falls back to the CPU reference path"
            );
        }
    }

    pub fn fallback_counts(&self) -> HashMap<String, u64> {
        self.fallback_counts.read().clone()
    }

    /// Get the GPU compute capability as a numeric SM version (e.g., 80 for SM80).
    /// Used to gate features like BF16 GEMM which require SM80+.
    pub fn sm_version(&self) -> i32 {
        match self.backend_type {
            BackendType::CudaAmpere => 80,
            BackendType::CudaAda => 89,
            BackendType::CudaHopper => 90,
            BackendType::CudaBlackwell => 100,
            _ => 0,
        }
    }

    /// Run a closure under CUDA graph capture/replay.
    ///
    /// On the first call with a given key, captures the graph by recording
    /// all CUDA operations launched by `f`. On subsequent calls, replays the
    /// captured graph instead of re-executing `f`.
    ///
    /// # Returns
    /// * `Ok(true)` - Graph was replayed from cache
    /// * `Ok(false)` - Graph was captured for the first time
    /// * `Err(e)` - Capture or replay failed
    ///
    /// # Arguments
    /// * `key` - Unique identifier for this graph (typically op name + shape hash)
    /// * `f` - Closure that launches the CUDA operations to capture
    pub fn run_with_graph<F>(&self, key: &str, f: F) -> CudaResult<bool>
    where
        F: FnOnce() -> CudaResult<()>,
    {
        // Check if we already have a captured graph for this key
        {
            let cache = self.graph_cache.read();
            if let Some(graph) = cache.get(key) {
                if graph.is_ready() {
                    graph.launch(self.stream)?;
                    return Ok(true);
                }
            }
        }

        // No cached graph: capture a new one
        let mut graph = CudaGraph::new();
        graph.capture_begin(self.stream)?;

        f()?;

        graph.capture_end(self.stream)?;

        // Store in cache
        let mut cache = self.graph_cache.write();
        cache.insert(key.to_string(), graph);

        Ok(false)
    }

    /// Enable or disable CUDA graph usage.
    pub fn set_use_cuda_graphs(&self, enabled: bool) {
        self.use_cuda_graphs.store(enabled, Ordering::Relaxed);
    }

    /// Check if CUDA graphs are enabled.
    pub fn use_cuda_graphs(&self) -> bool {
        self.use_cuda_graphs.load(Ordering::Relaxed)
    }

    /// Alias for use_cuda_graphs, used by InferenceSession.
    pub fn is_graph_capture_enabled(&self) -> bool {
        self.use_cuda_graphs()
    }

    /// Enable or disable CUDA graph capture for static-shape decode steps.
    pub fn set_graph_capture_enabled(&self, enabled: bool) {
        self.use_cuda_graphs.store(enabled, Ordering::SeqCst);
    }

    /// Attempt to capture or replay a CUDA graph for the given micro-op.
    ///
    /// Returns `Ok(true)` if the op was handled via graph capture/replay,
    /// `Ok(false)` if normal execution should proceed.
    pub fn maybe_capture_graph(&self, op: &MicroOp, _buffers: &BufferMap) -> RullurResult<bool> {
        if !self.use_cuda_graphs() {
            return Ok(false);
        }

        // Graph capture requires SM 80+ (Ampere, Ada, Hopper, Blackwell)
        match self.backend_type {
            BackendType::CudaAmpere
            | BackendType::CudaAda
            | BackendType::CudaHopper
            | BackendType::CudaBlackwell => {
                // Build a stable key from the op type and dimensions
                let key = format!("{:?}", op.op_type);

                // Check if we have a cached graph
                {
                    let cache = self.graph_cache.read();
                    if let Some(graph) = cache.get(&key) {
                        if graph.is_ready() {
                            return graph.launch(self.stream).map(|_| true).map_err(|e| {
                                RullurError::Backend(format!("CUDA graph launch failed: {}", e))
                            });
                        }
                    }
                }

                // Not cached: fall through to normal execution for now.
                // Full capture would require executing the op inside capture_begin/end,
                // which is complex because execute_micro_op_native already launches kernels.
                // The caller should use run_with_graph for explicit capture instead.
                Ok(false)
            }
            _ => Ok(false),
        }
    }

    /// Create a GPU-resident KV cache for autoregressive generation.
    ///
    /// Once created, the FlashAttention handler will automatically append K/V
    /// to the cache and use the decode kernel for autoregressive steps.
    pub fn create_kv_cache(
        &self,
        num_layers: usize,
        batch_size: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        dtype: rullur_core::DataType,
    ) -> CudaResult<()> {
        let cache = CudaKVCache::new(
            num_layers,
            batch_size,
            max_seq_len,
            num_kv_heads,
            head_dim,
            dtype,
        )?;
        *self.kv_cache.write() = Some(cache);
        self.attn_layer_counter.store(0, Ordering::SeqCst);
        // Reset slot allocator: all batch indices are free
        let mut slots = self.kv_cache_slots.write();
        slots.clear();
        let mut free = self.kv_cache_free_slots.lock();
        free.clear();
        free.extend(0..batch_size);
        Ok(())
    }

    /// Clear the KV cache for a new sequence.
    ///
    /// Resets all layer seq_lens to 0 and the attention layer counter.
    pub fn clear_kv_cache(&self) {
        if let Some(ref mut cache) = *self.kv_cache.write() {
            cache.clear();
        }
        self.attn_layer_counter.store(0, Ordering::SeqCst);
    }

    /// Check if a KV cache is active.
    pub fn has_kv_cache(&self) -> bool {
        self.kv_cache.read().is_some()
    }

    /// Get the current sequence length in the KV cache for a given layer.
    pub fn kv_cache_seq_len(&self, layer_idx: usize) -> usize {
        self.kv_cache
            .read()
            .as_ref()
            .map(|c| c.seq_len(layer_idx))
            .unwrap_or(0)
    }

    /// Get the total GPU memory consumed by the KV cache, in bytes.
    pub fn kv_cache_memory_bytes(&self) -> usize {
        self.kv_cache
            .read()
            .as_ref()
            .map(|c| c.memory_bytes())
            .unwrap_or(0)
    }

    fn record_fallback(&self, op_name: &str) {
        let mut counts = self.fallback_counts.write();
        let entry = counts.entry(op_name.to_string()).or_insert(0);
        *entry += 1;
    }

    fn buffer_shape(&self, buffer_id: BufferId) -> RullurResult<TensorShape> {
        self.buffers
            .read()
            .get(&buffer_id)
            .map(|record| record.shape.clone())
            .ok_or_else(|| RullurError::Backend(format!("Unknown CUDA buffer {:?}", buffer_id)))
    }

    fn buffer_ptr(&self, buffer_id: BufferId) -> RullurResult<*mut u8> {
        self.buffers
            .read()
            .get(&buffer_id)
            .map(|record| record.buffer.as_raw_ptr())
            .ok_or_else(|| RullurError::Backend(format!("Unknown CUDA buffer {:?}", buffer_id)))
    }

    fn get_rope_cache(
        &self,
        theta: f32,
        max_seq_len: usize,
        rotary_dim: usize,
        dtype: DataType,
    ) -> RullurResult<Arc<RoPECache>> {
        let key = (theta.to_bits(), max_seq_len, rotary_dim, dtype);

        if let Some(cache) = self.rope_caches.read().get(&key) {
            return Ok(Arc::clone(cache));
        }

        let cache = Arc::new(
            RoPECache::new(max_seq_len, rotary_dim, theta, dtype).map_err(cuda_to_rullur_error)?,
        );
        let mut caches = self.rope_caches.write();
        Ok(Arc::clone(
            caches.entry(key).or_insert_with(|| Arc::clone(&cache)),
        ))
    }

    fn execute_micro_op_native(&self, op: &MicroOp, buffers: &BufferMap) -> RullurResult<bool> {
        let result = match op.op_type {
            MicroOpType::Gemm {
                trans_a,
                trans_b,
                m,
                n,
                k,
                alpha,
                beta,
            } => self
                .execute_gemm_native(op, buffers, trans_a, trans_b, m, n, k, alpha, beta)
                .map(|_| true),
            MicroOpType::RmsNorm { eps, hidden_size } => self
                .execute_rmsnorm_native(op, buffers, eps, hidden_size)
                .map(|_| true),
            MicroOpType::RmsNormWeighted { eps, hidden_size } => self
                .execute_rmsnorm_weighted_native(op, buffers, eps, hidden_size)
                .map(|_| true),
            MicroOpType::RoPE {
                theta,
                max_seq_len,
                rotary_dim,
                num_q_heads,
                num_kv_heads,
                head_dim,
                start_pos,
            } => self
                .execute_rope_native(
                    op,
                    buffers,
                    theta,
                    max_seq_len,
                    rotary_dim,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    start_pos,
                )
                .map(|_| true),
            MicroOpType::FlashAttention {
                num_heads,
                head_dim,
                seq_len,
                causal,
                num_kv_heads,
            } => self
                .execute_flash_attention_native(
                    op,
                    buffers,
                    num_heads,
                    head_dim,
                    seq_len,
                    causal,
                    num_kv_heads.unwrap_or(num_heads),
                )
                .map(|_| true),
            MicroOpType::FusedRopeFlashAttention {
                theta,
                max_seq_len,
                num_q_heads,
                num_kv_heads,
                head_dim,
                seq_len,
                causal,
                start_pos,
            } => self
                .execute_fused_rope_flash_attention_native(
                    op,
                    buffers,
                    theta,
                    max_seq_len,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    seq_len,
                    causal,
                    start_pos,
                )
                .map(|_| true),
            MicroOpType::EmbeddingLookup {
                vocab_size,
                hidden_size,
            } => self
                .execute_embedding_lookup_native(op, buffers, vocab_size, hidden_size)
                .map(|_| true),
            MicroOpType::ElementwiseBinary { op: binary_op } => self
                .execute_elementwise_binary_native(op, buffers, binary_op)
                .map(|_| true),
            MicroOpType::Swiglu => self.execute_swiglu_native(op, buffers).map(|_| true),
            MicroOpType::Geglu => self.execute_geglu_native(op, buffers).map(|_| true),
            MicroOpType::Silu => self.execute_silu_native(op, buffers).map(|_| true),
            MicroOpType::Gelu => self.execute_gelu_native(op, buffers).map(|_| true),
            MicroOpType::Relu => self.execute_relu_native(op, buffers).map(|_| true),
            MicroOpType::BiasAdd { size } => self
                .execute_bias_add_native(op, buffers, size)
                .map(|_| true),
            MicroOpType::LayerNorm { eps, hidden_size } => self
                .execute_layernorm_native(op, buffers, eps, hidden_size)
                .map(|_| true),
            MicroOpType::PartialRoPE {
                theta,
                max_seq_len,
                rotary_dim,
                num_q_heads,
                num_kv_heads,
                head_dim,
                start_pos,
                ..
            } => self
                .execute_partial_rope_native(
                    op,
                    buffers,
                    theta,
                    max_seq_len,
                    rotary_dim,
                    num_q_heads,
                    num_kv_heads,
                    head_dim,
                    start_pos,
                )
                .map(|_| true),
            MicroOpType::ALiBi {
                num_heads,
                max_seq_len,
            } => self
                .execute_alibi_native(op, buffers, num_heads, max_seq_len)
                .map(|_| true),
            MicroOpType::MoeRouting {
                num_experts, top_k, ..
            } => self
                .execute_moe_routing_native(op, buffers, num_experts, top_k)
                .map(|_| true),
            MicroOpType::MoeCombine { num_experts, top_k } => self
                .execute_moe_combine_native(op, buffers, num_experts, top_k)
                .map(|_| true),
            MicroOpType::DeepSeekMoeRouting {
                num_experts, top_k, ..
            } => self
                .execute_deepseek_moe_routing_native(op, buffers, num_experts, top_k)
                .map(|_| true),
            MicroOpType::PagedAttentionV2 {
                num_heads,
                num_kv_heads,
                head_dim,
                block_size,
                num_blocks,
                max_num_blocks_per_seq,
                causal,
                use_split_kv,
                num_splits,
                layer_idx,
                seq_len,
            } => self
                .execute_paged_attention_v2_native(
                    op,
                    buffers,
                    num_heads,
                    num_kv_heads,
                    head_dim,
                    block_size,
                    num_blocks,
                    max_num_blocks_per_seq,
                    causal,
                    use_split_kv,
                    num_splits,
                    layer_idx,
                    seq_len,
                )
                .map(|_| true),
            MicroOpType::AwqGemm {
                m,
                n,
                k,
                bits,
                group_size,
            } => self
                .execute_awq_gemm_native(op, buffers, m, n, k, bits, group_size)
                .map(|_| true),
            MicroOpType::GptqGemmInt4 {
                in_features,
                out_features,
                group_size,
                symmetric,
            } => self
                .execute_gptq_gemm_int4_native(
                    op,
                    buffers,
                    in_features,
                    out_features,
                    group_size,
                    symmetric,
                )
                .map(|_| true),
            MicroOpType::Bf16FlashAttention {
                num_heads,
                head_dim,
                seq_len,
                causal,
                num_kv_heads,
            } => self
                .execute_bf16_flash_attention_native(
                    op,
                    buffers,
                    num_heads,
                    head_dim,
                    seq_len,
                    causal,
                    num_kv_heads.unwrap_or(num_heads),
                )
                .map(|_| true),
            MicroOpType::Fp8Gemm {
                trans_a,
                trans_b,
                m,
                n,
                k,
                alpha,
                beta,
                is_e4m3,
            } => self
                .execute_fp8_gemm_native(
                    op, buffers, trans_a, trans_b, m, n, k, alpha, beta, is_e4m3,
                )
                .map(|_| true),
            MicroOpType::Fp8FlashAttention {
                num_heads,
                head_dim,
                seq_len,
                causal,
                num_kv_heads,
            } => self
                .execute_fp8_flash_attention_native(
                    op,
                    buffers,
                    num_heads,
                    head_dim,
                    seq_len,
                    causal,
                    num_kv_heads.unwrap_or(num_heads),
                )
                .map(|_| true),
            // Fused QKV projection split (#18, env-gated via RULLUR_FUSED_QKV).
            // The fused GEMM is handled by the existing `Gemm` dispatch; this
            // arm only does the column-wise split of `fused_qkv` into Q/K/V.
            // GQA: q_dim = num_heads*head_dim, k_dim = v_dim = num_kv_heads*head_dim.
            MicroOpType::FusedQKVProj {
                num_heads,
                num_kv_heads,
                head_dim,
                ..
            } => self
                .execute_fused_qkv_proj_native(op, buffers, num_heads, num_kv_heads, head_dim)
                .map(|_| true),
            // Fused MLP gate+up split (#18 follow-on, env-gated via
            // RULLUR_FUSED_MLP). The fused GEMM is handled by the existing
            // `Gemm` dispatch; this arm only does the column-wise split of
            // `gate_up` `[m, 2*intermediate]` into gate/up (equal halves).
            MicroOpType::FusedGateUpProj { intermediate_size, .. } => self
                .execute_fused_gate_up_proj_native(op, buffers, intermediate_size)
                .map(|_| true),
            _ => Ok(false),
        };

        match result {
            Err(RullurError::UnsupportedOp(_)) => Ok(false),
            other => other,
        }
    }

    fn execute_embedding_lookup_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        vocab_size: usize,
        hidden_size: usize,
    ) -> RullurResult<()> {
        let token_buffer = buffers[&op.inputs[0]];
        let table_buffer = buffers[&op.inputs[1]];
        let out_buffer = buffers[&op.outputs[0]];

        let token_shape = self.buffer_shape(token_buffer)?;
        let table_shape = self.buffer_shape(table_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        if token_shape.dtype != DataType::U32
            || table_shape.dtype != DataType::F32
            || out_shape.dtype != DataType::F32
        {
            return Err(RullurError::UnsupportedOp(
                "CUDA native EmbeddingLookup currently supports U32 token IDs and F32 embeddings only".to_string(),
            ));
        }

        let num_tokens = token_shape.num_elements();
        if table_shape.num_elements() != vocab_size * hidden_size {
            return Err(RullurError::Backend(format!(
                "Embedding table shape {:?} does not match vocab_size={} hidden_size={}",
                table_shape.dims, vocab_size, hidden_size
            )));
        }
        if out_shape.num_elements() != num_tokens * hidden_size {
            return Err(RullurError::Backend(format!(
                "Embedding output shape {:?} does not match num_tokens={} hidden_size={}",
                out_shape.dims, num_tokens, hidden_size
            )));
        }

        let token_ptr = self.buffer_ptr(token_buffer)? as *const u32;
        let table_ptr = self.buffer_ptr(table_buffer)? as *const f32;
        let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;

        unsafe {
            ffi::launch_embedding_lookup_u32_f32(
                token_ptr,
                table_ptr,
                out_ptr,
                num_tokens as i32,
                vocab_size as i32,
                hidden_size as i32,
                self.stream,
            );
        }
        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_gemm_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> RullurResult<()> {
        let a_buffer = buffers[&op.inputs[0]];
        let b_buffer = buffers[&op.inputs[1]];
        let out_buffer = buffers[&op.outputs[0]];

        let a_shape = self.buffer_shape(a_buffer)?;
        let b_shape = self.buffer_shape(b_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        // Common dimension validation (independent of dtype)
        let (a_rows, a_cols) = flatten_to_matrix_dims(&a_shape)?;
        let (b_rows, b_cols) = flatten_to_matrix_dims(&b_shape)?;
        let (out_rows, out_cols) = flatten_to_matrix_dims(&out_shape)?;

        let expected_m = if trans_a { a_cols } else { a_rows };
        let expected_k_from_a = if trans_a { a_rows } else { a_cols };
        let expected_k_from_b = if trans_b { b_cols } else { b_rows };
        let expected_n = if trans_b { b_rows } else { b_cols };

        if expected_m != m || expected_n != n || expected_k_from_a != k || expected_k_from_b != k {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA Gemm shape mismatch: a={:?}, b={:?}, out={:?}, op=({}, {}, {}, trans_a={}, trans_b={})",
                a_shape.dims, b_shape.dims, out_shape.dims, m, n, k, trans_a, trans_b
            )));
        }

        if out_rows != m || out_cols != n {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA Gemm output shape mismatch: out={:?}, expected flattened ({}, {})",
                out_shape.dims, m, n
            )));
        }

        // cuBLAS uses column-major layout; we swap trans_a/trans_b
        // and map row-major B/A to column-major A/B conventions
        let cublas_trans_a = if trans_b {
            ffi::CUBLAS_OP_T
        } else {
            ffi::CUBLAS_OP_N
        };
        let cublas_trans_b = if trans_a {
            ffi::CUBLAS_OP_T
        } else {
            ffi::CUBLAS_OP_N
        };
        let lda = if trans_b { k } else { n } as i32;
        let ldb = if trans_a { m } else { k } as i32;
        let ldc = n as i32;

        // Dispatch based on dtype combination
        match (a_shape.dtype, b_shape.dtype, out_shape.dtype) {
            // --- F32 x F32 -> F32 (existing path) ---
            (DataType::F32, DataType::F32, DataType::F32) => {
                let a_ptr = self.buffer_ptr(a_buffer)? as *const f32;
                let b_ptr = self.buffer_ptr(b_buffer)? as *const f32;
                let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;

                unsafe {
                    let status = ffi::cublasSgemm_v2(
                        self.cublas_handle,
                        cublas_trans_a,
                        cublas_trans_b,
                        n as i32,
                        m as i32,
                        k as i32,
                        &alpha as *const f32,
                        b_ptr,
                        lda,
                        a_ptr,
                        ldb,
                        &beta as *const f32,
                        out_ptr,
                        ldc,
                    );

                    if status != ffi::CUBLAS_STATUS_SUCCESS {
                        return Err(RullurError::Cuda(format!(
                            "cuBLAS SGEMM failed with status {}",
                            status
                        )));
                    }
                }
            }

            // --- F16 x F16 -> F16 (cublasHgemm) ---
            (DataType::F16, DataType::F16, DataType::F16) => {
                let a_ptr = self.buffer_ptr(a_buffer)? as *const std::ffi::c_void;
                let b_ptr = self.buffer_ptr(b_buffer)? as *const std::ffi::c_void;
                let out_ptr = self.buffer_ptr(out_buffer)? as *mut std::ffi::c_void;

                // cublasHgemm takes alpha/beta as __half pointers
                let alpha_f16 = half::f16::from_f32(alpha);
                let beta_f16 = half::f16::from_f32(beta);

                unsafe {
                    let status = ffi::cublasHgemm(
                        self.cublas_handle,
                        cublas_trans_a,
                        cublas_trans_b,
                        n as i32,
                        m as i32,
                        k as i32,
                        &alpha_f16 as *const half::f16 as *const std::ffi::c_void,
                        b_ptr,
                        lda,
                        a_ptr,
                        ldb,
                        &beta_f16 as *const half::f16 as *const std::ffi::c_void,
                        out_ptr,
                        ldc,
                    );

                    if status != ffi::CUBLAS_STATUS_SUCCESS {
                        return Err(RullurError::Cuda(format!(
                            "cuBLAS HGEMM failed with status {}",
                            status
                        )));
                    }
                }
            }

            // --- F16 x F16 -> F32 (mixed precision via cublasGemmEx) ---
            (DataType::F16, DataType::F16, DataType::F32) => {
                let a_ptr = self.buffer_ptr(a_buffer)? as *const std::ffi::c_void;
                let b_ptr = self.buffer_ptr(b_buffer)? as *const std::ffi::c_void;
                let out_ptr = self.buffer_ptr(out_buffer)? as *mut std::ffi::c_void;

                unsafe {
                    let status = ffi::cublasGemmEx(
                        self.cublas_handle,
                        cublas_trans_a,
                        cublas_trans_b,
                        n as i32,
                        m as i32,
                        k as i32,
                        &alpha as *const f32 as *const std::ffi::c_void,
                        b_ptr,
                        ffi::CUDA_R_16F,
                        lda,
                        a_ptr,
                        ffi::CUDA_R_16F,
                        ldb,
                        &beta as *const f32 as *const std::ffi::c_void,
                        out_ptr,
                        ffi::CUDA_R_32F,
                        ldc,
                        ffi::CUDA_R_32F, // FP32 accumulation for numerical stability
                        ffi::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    );

                    if status != ffi::CUBLAS_STATUS_SUCCESS {
                        return Err(RullurError::Cuda(format!(
                            "cuBLAS GEMM Ex (F16->F32) failed with status {}",
                            status
                        )));
                    }
                }
            }

            // --- BF16 x BF16 -> BF16 (cublasGemmEx, SM80+) ---
            (DataType::BF16, DataType::BF16, DataType::BF16) => {
                if self.sm_version() < 80 {
                    return Err(RullurError::UnsupportedOp(
                        "CUDA BF16 Gemm requires compute capability 8.0+ (Ampere)".to_string(),
                    ));
                }
                let a_ptr = self.buffer_ptr(a_buffer)? as *const std::ffi::c_void;
                let b_ptr = self.buffer_ptr(b_buffer)? as *const std::ffi::c_void;
                let out_ptr = self.buffer_ptr(out_buffer)? as *mut std::ffi::c_void;

                unsafe {
                    let status = ffi::cublasGemmEx(
                        self.cublas_handle,
                        cublas_trans_a,
                        cublas_trans_b,
                        n as i32,
                        m as i32,
                        k as i32,
                        &alpha as *const f32 as *const std::ffi::c_void,
                        b_ptr,
                        ffi::CUDA_R_16BF,
                        lda,
                        a_ptr,
                        ffi::CUDA_R_16BF,
                        ldb,
                        &beta as *const f32 as *const std::ffi::c_void,
                        out_ptr,
                        ffi::CUDA_R_16BF,
                        ldc,
                        ffi::CUDA_R_32F, // FP32 accumulation for numerical stability
                        ffi::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    );

                    if status != ffi::CUBLAS_STATUS_SUCCESS {
                        return Err(RullurError::Cuda(format!(
                            "cuBLAS GEMM Ex (BF16) failed with status {}",
                            status
                        )));
                    }
                }
            }

            // --- BF16 x BF16 -> F32 (mixed precision via cublasGemmEx, SM80+) ---
            (DataType::BF16, DataType::BF16, DataType::F32) => {
                if self.sm_version() < 80 {
                    return Err(RullurError::UnsupportedOp(
                        "CUDA BF16 Gemm requires compute capability 8.0+ (Ampere)".to_string(),
                    ));
                }
                let a_ptr = self.buffer_ptr(a_buffer)? as *const std::ffi::c_void;
                let b_ptr = self.buffer_ptr(b_buffer)? as *const std::ffi::c_void;
                let out_ptr = self.buffer_ptr(out_buffer)? as *mut std::ffi::c_void;

                unsafe {
                    let status = ffi::cublasGemmEx(
                        self.cublas_handle,
                        cublas_trans_a,
                        cublas_trans_b,
                        n as i32,
                        m as i32,
                        k as i32,
                        &alpha as *const f32 as *const std::ffi::c_void,
                        b_ptr,
                        ffi::CUDA_R_16BF,
                        lda,
                        a_ptr,
                        ffi::CUDA_R_16BF,
                        ldb,
                        &beta as *const f32 as *const std::ffi::c_void,
                        out_ptr,
                        ffi::CUDA_R_32F,
                        ldc,
                        ffi::CUDA_R_32F, // FP32 accumulation for numerical stability
                        ffi::CUBLAS_GEMM_DEFAULT_TENSOR_OP,
                    );

                    if status != ffi::CUBLAS_STATUS_SUCCESS {
                        return Err(RullurError::Cuda(format!(
                            "cuBLAS GEMM Ex (BF16->F32) failed with status {}",
                            status
                        )));
                    }
                }
            }

            _ => {
                return Err(RullurError::UnsupportedOp(format!(
                    "CUDA native Gemm unsupported dtype combination: A={:?}, B={:?}, C={:?}",
                    a_shape.dtype, b_shape.dtype, out_shape.dtype
                )));
            }
        }

        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    /// Execute the fused-QKV projection split (#18, env-gated via
    /// `RULLUR_FUSED_QKV`).
    ///
    /// Splits `fused_qkv` `[batch, seq, q_dim+k_dim+v_dim]` column-wise into
    /// Q `[batch, seq, q_dim]`, K `[batch, seq, k_dim]`, V `[batch, seq, v_dim]`.
    /// The split kernel is flat-indexed (`m = batch*seq` rows, `qkv_dim` cols),
    /// so the 3D tensor is consumed as 2D row-major — no reshape op needed,
    /// and Q/K/V outputs (3D) flatten to the same `[m, dim]` row-major layout.
    /// F32/F16 only (the `FusedQkvProjection` kernel constraint); BF16 errors.
    /// GQA: `q_dim = num_heads*head_dim`, `k_dim = v_dim = num_kv_heads*head_dim`.
    /// The fused GEMM that produces `fused_qkv` is handled by the existing
    /// `Gemm` dispatch — this method only does the column-wise split.
    fn execute_fused_qkv_proj_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> RullurResult<()> {
        let qkv_buffer = buffers[&op.inputs[0]];
        let q_buffer = buffers[&op.outputs[0]];
        let k_buffer = buffers[&op.outputs[1]];
        let v_buffer = buffers[&op.outputs[2]];

        let qkv_shape = self.buffer_shape(qkv_buffer)?;
        let q_shape = self.buffer_shape(q_buffer)?;
        let k_shape = self.buffer_shape(k_buffer)?;
        let v_shape = self.buffer_shape(v_buffer)?;

        // All four tensors must share a dtype (the split is dispatched by dtype).
        let dtype = qkv_shape.dtype;
        if q_shape.dtype != dtype || k_shape.dtype != dtype || v_shape.dtype != dtype {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FusedQKVProj requires matching dtypes: qkv={:?}, q={:?}, k={:?}, v={:?}",
                qkv_shape.dtype, q_shape.dtype, k_shape.dtype, v_shape.dtype
            )));
        }
        if !matches!(dtype, DataType::F32 | DataType::F16) {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA native FusedQKVProj split supports F32 or F16 only (kernel constraint); got {:?}",
                dtype
            )));
        }

        let q_dim = (num_heads * head_dim) as i32;
        let k_dim = (num_kv_heads * head_dim) as i32;
        let v_dim = k_dim;
        let fused_dim = q_dim + k_dim + v_dim;

        // m = product of the leading dims (batch*seq). fused_qkv is 3D
        // [batch, seq, fused_dim] (row-major) → flattened [m, fused_dim], the
        // exact 2D layout split_qkv_kernel expects. Q/K/V are 3D
        // [batch, seq, dim] → [m, dim], same row-major agreement.
        let m = qkv_shape
            .dims
            .split_last()
            .map(|(_last, leading)| leading.iter().product::<usize>())
            .unwrap_or(0) as i32;

        if qkv_shape.dims.last().copied().unwrap_or(0) as i32 != fused_dim {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FusedQKVProj fused_dim mismatch: qkv trailing={}, expected {} (q={}+k={}+v={})",
                qkv_shape.dims.last().copied().unwrap_or(0),
                fused_dim,
                q_dim,
                k_dim,
                v_dim
            )));
        }

        let qkv_ptr = self.buffer_ptr(qkv_buffer)? as *const u8;
        let q_ptr = self.buffer_ptr(q_buffer)? as *mut u8;
        let k_ptr = self.buffer_ptr(k_buffer)? as *mut u8;
        let v_ptr = self.buffer_ptr(v_buffer)? as *mut u8;

        unsafe {
            FusedQkvProjection::new(dtype).split_qkv(
                qkv_ptr,
                q_ptr,
                k_ptr,
                v_ptr,
                m,
                q_dim,
                k_dim,
                v_dim,
                Some(self.stream),
            )
        }
        .map_err(cuda_to_rullur_error)?;
        Ok(())
    }

    /// Splits `gate_up` `[batch, seq, 2*intermediate]` column-wise into
    /// `gate [batch, seq, intermediate]` and `up [batch, seq, intermediate]`
    /// (the two equal-sized halves), feeding the existing `Swiglu` op. The split
    /// kernel is flat-indexed (`m = batch*seq` rows, `2*intermediate` cols), so
    /// the 3D tensor is consumed as 2D row-major — no reshape op needed, and the
    /// 3D gate/up outputs flatten to the same `[m, intermediate]` row-major
    /// layout. F32/F16 only (the `FusedMlpProjection` kernel constraint); BF16
    /// errors. The fused GEMM that produces `gate_up` is handled by the existing
    /// `Gemm` dispatch — this method only does the column-wise split.
    fn execute_fused_gate_up_proj_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        intermediate_size: usize,
    ) -> RullurResult<()> {
        let gate_up_buffer = buffers[&op.inputs[0]];
        let gate_buffer = buffers[&op.outputs[0]];
        let up_buffer = buffers[&op.outputs[1]];

        let gate_up_shape = self.buffer_shape(gate_up_buffer)?;
        let gate_shape = self.buffer_shape(gate_buffer)?;
        let up_shape = self.buffer_shape(up_buffer)?;

        let dtype = gate_up_shape.dtype;
        if gate_shape.dtype != dtype || up_shape.dtype != dtype {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FusedGateUpProj requires matching dtypes: gate_up={:?}, gate={:?}, up={:?}",
                gate_up_shape.dtype, gate_shape.dtype, up_shape.dtype
            )));
        }
        if !matches!(dtype, DataType::F32 | DataType::F16) {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA native FusedGateUpProj split supports F32 or F16 only (kernel constraint); got {:?}",
                dtype
            )));
        }

        let intermediate = intermediate_size as i32;
        let fused_dim = 2 * intermediate;

        // m = product of the leading dims (batch*seq). gate_up is 3D
        // [batch, seq, 2*intermediate] (row-major) → flattened [m, fused_dim],
        // the 2D layout split_gate_up_kernel expects. gate/up are 3D
        // [batch, seq, intermediate] → [m, intermediate], same row-major agreement.
        let m = gate_up_shape
            .dims
            .split_last()
            .map(|(_last, leading)| leading.iter().product::<usize>())
            .unwrap_or(0) as i32;

        if gate_up_shape.dims.last().copied().unwrap_or(0) as i32 != fused_dim {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FusedGateUpProj fused_dim mismatch: gate_up trailing={}, expected {} (2*intermediate={})",
                gate_up_shape.dims.last().copied().unwrap_or(0),
                fused_dim,
                intermediate,
            )));
        }

        let gate_up_ptr = self.buffer_ptr(gate_up_buffer)? as *const u8;
        let gate_ptr = self.buffer_ptr(gate_buffer)? as *mut u8;
        let up_ptr = self.buffer_ptr(up_buffer)? as *mut u8;

        unsafe {
            FusedMlpProjection::new(dtype).split_gate_up(
                gate_up_ptr,
                gate_ptr,
                up_ptr,
                m,
                intermediate,
                Some(self.stream),
            )
        }
        .map_err(cuda_to_rullur_error)?;
        Ok(())
    }

    fn execute_rmsnorm_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        eps: f32,
        hidden_size: usize,
    ) -> RullurResult<()> {
        let input_buffer = buffers[&op.inputs[0]];
        let out_buffer = buffers[&op.outputs[0]];

        let input_shape = self.buffer_shape(input_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        if input_shape.dtype != DataType::F32 || out_shape.dtype != DataType::F32 {
            return Err(RullurError::UnsupportedOp(
                "CUDA native RmsNorm currently supports F32 only".to_string(),
            ));
        }

        if input_shape.dims != out_shape.dims {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA RmsNorm requires matching input/output shapes: input={:?}, out={:?}",
                input_shape.dims, out_shape.dims
            )));
        }

        let (batch_size, seq_len, inferred_hidden_size) = tensor_batch_seq_hidden(&input_shape)?;
        if inferred_hidden_size != hidden_size {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA RmsNorm hidden size mismatch: op={}, tensor={} for shape {:?}",
                hidden_size, inferred_hidden_size, input_shape.dims
            )));
        }

        let input_ptr = self.buffer_ptr(input_buffer)? as *const f32;
        let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;

        unsafe {
            ffi::launch_rmsnorm_unweighted_fp32(
                input_ptr,
                out_ptr,
                batch_size as i32,
                seq_len as i32,
                hidden_size as i32,
                eps,
                self.stream,
            );
        }

        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_rmsnorm_weighted_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        eps: f32,
        hidden_size: usize,
    ) -> RullurResult<()> {
        let input_buffer = buffers[&op.inputs[0]];
        let weight_buffer = buffers[&op.inputs[1]];
        let out_buffer = buffers[&op.outputs[0]];

        let input_shape = self.buffer_shape(input_buffer)?;
        let weight_shape = self.buffer_shape(weight_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        let dtype = input_shape.dtype;
        if weight_shape.dtype != dtype || out_shape.dtype != dtype {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA RmsNormWeighted requires matching dtypes: input={:?}, weight={:?}, out={:?}",
                dtype, weight_shape.dtype, out_shape.dtype
            )));
        }
        if !matches!(dtype, DataType::F32 | DataType::F16 | DataType::BF16) {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA native RmsNormWeighted supports F32, F16, or BF16; got {:?}",
                dtype
            )));
        }

        if input_shape.dims != out_shape.dims {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA RmsNormWeighted requires matching input/output shapes: input={:?}, out={:?}",
                input_shape.dims, out_shape.dims
            )));
        }

        if weight_shape.num_elements() != hidden_size {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA RmsNormWeighted weight length {} does not match hidden_size {}",
                weight_shape.num_elements(),
                hidden_size
            )));
        }

        let (batch_size, seq_len, inferred_hidden_size) = tensor_batch_seq_hidden(&input_shape)?;
        if inferred_hidden_size != hidden_size {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA RmsNormWeighted hidden size mismatch: op={}, tensor={} for shape {:?}",
                hidden_size, inferred_hidden_size, input_shape.dims
            )));
        }

        match dtype {
            DataType::F32 => {
                let input_ptr = self.buffer_ptr(input_buffer)? as *const f32;
                let weight_ptr = self.buffer_ptr(weight_buffer)? as *const f32;
                let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;
                unsafe {
                    ffi::launch_rmsnorm_fp32(
                        input_ptr,
                        weight_ptr,
                        out_ptr,
                        batch_size as i32,
                        seq_len as i32,
                        hidden_size as i32,
                        eps,
                        self.stream,
                    );
                }
            }
            DataType::F16 => {
                if self.sm_version() < 75 {
                    return Err(RullurError::UnsupportedOp(
                        "CUDA F16 RmsNorm requires compute capability 7.5+ (Turing)".to_string(),
                    ));
                }
                let input_ptr = self.buffer_ptr(input_buffer)? as *const std::ffi::c_void;
                let weight_ptr = self.buffer_ptr(weight_buffer)? as *const std::ffi::c_void;
                let out_ptr = self.buffer_ptr(out_buffer)? as *mut std::ffi::c_void;
                unsafe {
                    ffi::launch_fp16_rmsnorm(
                        input_ptr,
                        weight_ptr,
                        out_ptr,
                        batch_size as i32,
                        seq_len as i32,
                        hidden_size as i32,
                        eps,
                        self.stream,
                    );
                }
            }
            DataType::BF16 => {
                if self.sm_version() < 80 {
                    return Err(RullurError::UnsupportedOp(
                        "CUDA BF16 RmsNorm requires compute capability 8.0+ (Ampere)".to_string(),
                    ));
                }
                let input_ptr = self.buffer_ptr(input_buffer)? as *const std::ffi::c_void;
                let weight_ptr = self.buffer_ptr(weight_buffer)? as *const std::ffi::c_void;
                let out_ptr = self.buffer_ptr(out_buffer)? as *mut std::ffi::c_void;
                unsafe {
                    ffi::launch_bf16_rmsnorm(
                        input_ptr,
                        weight_ptr,
                        out_ptr,
                        batch_size as i32,
                        seq_len as i32,
                        hidden_size as i32,
                        eps,
                        self.stream,
                    );
                }
            }
            _ => unreachable!(),
        }

        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_rope_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        theta: f32,
        max_seq_len: usize,
        rotary_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
    ) -> RullurResult<()> {
        let q_in_buffer = buffers[&op.inputs[0]];
        let k_in_buffer = buffers[&op.inputs[1]];
        let q_out_buffer = buffers[&op.outputs[0]];
        let k_out_buffer = buffers[&op.outputs[1]];

        let q_in_shape = self.buffer_shape(q_in_buffer)?;
        let k_in_shape = self.buffer_shape(k_in_buffer)?;
        let q_out_shape = self.buffer_shape(q_out_buffer)?;
        let k_out_shape = self.buffer_shape(k_out_buffer)?;

        let dtype = q_in_shape.dtype;
        if k_in_shape.dtype != dtype || q_out_shape.dtype != dtype || k_out_shape.dtype != dtype {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA RoPE requires matching dtypes: q_in={:?}, k_in={:?}, q_out={:?}, k_out={:?}",
                dtype, k_in_shape.dtype, q_out_shape.dtype, k_out_shape.dtype
            )));
        }
        if !matches!(dtype, DataType::F32 | DataType::F16 | DataType::BF16) {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA native RoPE supports F32, F16, or BF16; got {:?}",
                dtype
            )));
        }

        if q_in_shape.dims != q_out_shape.dims || k_in_shape.dims != k_out_shape.dims {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA RoPE requires matching input/output shapes: q_in={:?}, q_out={:?}, k_in={:?}, k_out={:?}",
                q_in_shape.dims, q_out_shape.dims, k_in_shape.dims, k_out_shape.dims
            )));
        }

        let (q_batch, q_seq, q_hidden) = tensor_batch_seq_hidden(&q_in_shape)?;
        let (k_batch, k_seq, k_hidden) = tensor_batch_seq_hidden(&k_in_shape)?;

        if q_batch != k_batch || q_seq != k_seq {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA RoPE requires matching Q/K batch and seq dims: q={:?}, k={:?}",
                q_in_shape.dims, k_in_shape.dims
            )));
        }

        if q_hidden != num_q_heads * head_dim || k_hidden != num_kv_heads * head_dim {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA RoPE hidden mismatch: q_hidden={}, expected {}; k_hidden={}, expected {}",
                q_hidden,
                num_q_heads * head_dim,
                k_hidden,
                num_kv_heads * head_dim
            )));
        }

        if start_pos + q_seq > max_seq_len {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA RoPE start_pos {} with seq_len {} exceeds max_seq_len {}",
                start_pos, q_seq, max_seq_len
            )));
        }

        if dtype == DataType::BF16 && self.sm_version() < 80 {
            return Err(RullurError::UnsupportedOp(
                "CUDA BF16 RoPE requires compute capability 8.0+ (Ampere)".to_string(),
            ));
        }

        let cache = self.get_rope_cache(theta, max_seq_len, rotary_dim, dtype)?;
        let cache_offset = start_pos * (rotary_dim / 2);

        // D011 step 3 (MEDIUM): per-request RoPE for batched decode. When
        // `set_decode_batch_state` staged per-request start positions covering
        // the Q batch and this is decode (q_seq == 1), launch RoPE once per
        // request — slicing Q/K in/out per Q-row and offsetting cos/sin by that
        // request's start_pos. F32 only here (the forced-F32 weight path that
        // TinyLlama/LLaMA-family use); F16/BF16 batched-decode RoPE is a
        // follow-on (guarded below). `batch=1` stages a length-1 array → one
        // iteration with `start_positions[0] == start_pos`, byte-identical to
        // the single launch below, so the default `gpu_max_batch=1` unchanged.
        let staged_starts = self.decode_start_positions.read().clone();
        if q_seq == 1 && staged_starts.len() >= q_batch {
            if dtype != DataType::F32 {
                return Err(RullurError::UnsupportedOp(format!(
                    "Per-request batched decode RoPE (batch>1) not yet supported \
                     for {:?}; only F32 (forced-F32 weight path). See D011 step 3.",
                    dtype
                )));
            }
            let max_sp = staged_starts[..q_batch].iter().copied().max().unwrap_or(0);
            if max_sp + q_seq > max_seq_len {
                return Err(RullurError::UnsupportedOp(format!(
                    "CUDA RoPE per-request start_pos {} + seq {} exceeds max_seq_len {}",
                    max_sp, q_seq, max_seq_len
                )));
            }
            let q_in_ptr = self.buffer_ptr(q_in_buffer)? as *const f32;
            let k_in_ptr = self.buffer_ptr(k_in_buffer)? as *const f32;
            let q_out_ptr = self.buffer_ptr(q_out_buffer)? as *mut f32;
            let k_out_ptr = self.buffer_ptr(k_out_buffer)? as *mut f32;
            let cos_base = cache.cos_ptr();
            let sin_base = cache.sin_ptr();
            let q_stride = q_seq * num_q_heads * head_dim;
            let k_stride = q_seq * num_kv_heads * head_dim;
            for b in 0..q_batch {
                let sp = staged_starts[b];
                let off = sp * (rotary_dim / 2);
                let q_in_b = unsafe { q_in_ptr.add(b * q_stride) };
                let q_out_b = unsafe { q_out_ptr.add(b * q_stride) };
                let k_in_b = unsafe { k_in_ptr.add(b * k_stride) };
                let k_out_b = unsafe { k_out_ptr.add(b * k_stride) };
                let cos_ptr = unsafe { cos_base.add(off) };
                let sin_ptr = unsafe { sin_base.add(off) };
                unsafe {
                    ffi::launch_rope_fp32(
                        q_in_b,
                        q_out_b,
                        cos_ptr,
                        sin_ptr,
                        1,
                        q_seq as i32,
                        num_q_heads as i32,
                        head_dim as i32,
                        rotary_dim as i32,
                        self.stream,
                    );
                    ffi::launch_rope_fp32(
                        k_in_b,
                        k_out_b,
                        cos_ptr,
                        sin_ptr,
                        1,
                        q_seq as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        rotary_dim as i32,
                        self.stream,
                    );
                }
            }
            return check_cuda_error().map_err(cuda_to_rullur_error);
        }

        match dtype {
            DataType::F32 => {
                let q_in_ptr = self.buffer_ptr(q_in_buffer)? as *const f32;
                let k_in_ptr = self.buffer_ptr(k_in_buffer)? as *const f32;
                let q_out_ptr = self.buffer_ptr(q_out_buffer)? as *mut f32;
                let k_out_ptr = self.buffer_ptr(k_out_buffer)? as *mut f32;

                unsafe {
                    let cos_ptr = cache.cos_ptr().add(cache_offset);
                    let sin_ptr = cache.sin_ptr().add(cache_offset);

                    ffi::launch_rope_fp32(
                        q_in_ptr,
                        q_out_ptr,
                        cos_ptr,
                        sin_ptr,
                        q_batch as i32,
                        q_seq as i32,
                        num_q_heads as i32,
                        head_dim as i32,
                        rotary_dim as i32,
                        self.stream,
                    );

                    ffi::launch_rope_fp32(
                        k_in_ptr,
                        k_out_ptr,
                        cos_ptr,
                        sin_ptr,
                        k_batch as i32,
                        k_seq as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        rotary_dim as i32,
                        self.stream,
                    );
                }
            }
            DataType::F16 => {
                let q_in_ptr = self.buffer_ptr(q_in_buffer)? as *const std::ffi::c_void;
                let k_in_ptr = self.buffer_ptr(k_in_buffer)? as *const std::ffi::c_void;
                let q_out_ptr = self.buffer_ptr(q_out_buffer)? as *mut std::ffi::c_void;
                let k_out_ptr = self.buffer_ptr(k_out_buffer)? as *mut std::ffi::c_void;

                unsafe {
                    let cos_base = cache.cos_ptr() as *const u8;
                    let sin_base = cache.sin_ptr() as *const u8;
                    // F16 cache element is 2 bytes; advance by rotary_dim/2 stride.
                    let half_byte_offset = cache_offset * std::mem::size_of::<u16>();
                    let cos_ptr = cos_base.add(half_byte_offset) as *const std::ffi::c_void;
                    let sin_ptr = sin_base.add(half_byte_offset) as *const std::ffi::c_void;

                    ffi::launch_rope_fp16(
                        q_in_ptr,
                        q_out_ptr,
                        cos_ptr,
                        sin_ptr,
                        q_batch as i32,
                        q_seq as i32,
                        num_q_heads as i32,
                        head_dim as i32,
                        rotary_dim as i32,
                        self.stream,
                    );

                    ffi::launch_rope_fp16(
                        k_in_ptr,
                        k_out_ptr,
                        cos_ptr,
                        sin_ptr,
                        k_batch as i32,
                        k_seq as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        rotary_dim as i32,
                        self.stream,
                    );
                }
            }
            DataType::BF16 => {
                let q_in_ptr = self.buffer_ptr(q_in_buffer)? as *const std::ffi::c_void;
                let k_in_ptr = self.buffer_ptr(k_in_buffer)? as *const std::ffi::c_void;
                let q_out_ptr = self.buffer_ptr(q_out_buffer)? as *mut std::ffi::c_void;
                let k_out_ptr = self.buffer_ptr(k_out_buffer)? as *mut std::ffi::c_void;

                // BF16 cos/sin caches were precomputed at half the byte width
                // of the underlying CudaBuffer<f32> allocation; the pointer
                // arithmetic on the f32 cos_ptr advances by f32 strides, so
                // we offset on the c_void pointer using bf16 byte stride.
                unsafe {
                    let cos_base = cache.cos_ptr() as *const u8;
                    let sin_base = cache.sin_ptr() as *const u8;
                    let bf16_byte_offset = cache_offset * std::mem::size_of::<u16>();
                    let cos_ptr = cos_base.add(bf16_byte_offset) as *const std::ffi::c_void;
                    let sin_ptr = sin_base.add(bf16_byte_offset) as *const std::ffi::c_void;

                    ffi::launch_bf16_rope(
                        q_in_ptr,
                        q_out_ptr,
                        cos_ptr,
                        sin_ptr,
                        q_batch as i32,
                        q_seq as i32,
                        num_q_heads as i32,
                        head_dim as i32,
                        rotary_dim as i32,
                        self.stream,
                    );

                    ffi::launch_bf16_rope(
                        k_in_ptr,
                        k_out_ptr,
                        cos_ptr,
                        sin_ptr,
                        k_batch as i32,
                        k_seq as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        rotary_dim as i32,
                        self.stream,
                    );
                }
            }
            _ => unreachable!(),
        }

        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_flash_attention_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        causal: bool,
        num_kv_heads: usize,
    ) -> RullurResult<()> {
        if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FlashAttention requires num_heads divisible by num_kv_heads: {} vs {}",
                num_heads, num_kv_heads
            )));
        }

        let q_buffer = buffers[&op.inputs[0]];
        let k_buffer = buffers[&op.inputs[1]];
        let v_buffer = buffers[&op.inputs[2]];
        let out_buffer = buffers[&op.outputs[0]];

        let q_shape = self.buffer_shape(q_buffer)?;
        let k_shape = self.buffer_shape(k_buffer)?;
        let v_shape = self.buffer_shape(v_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        if q_shape.dtype != DataType::F32
            || k_shape.dtype != DataType::F32
            || v_shape.dtype != DataType::F32
            || out_shape.dtype != DataType::F32
        {
            return Err(RullurError::UnsupportedOp(
                "CUDA native FlashAttention currently supports F32 only".to_string(),
            ));
        }

        if q_shape.dims != out_shape.dims || k_shape.dims != v_shape.dims {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FlashAttention requires matching q/out and k/v shapes: q={:?}, out={:?}, k={:?}, v={:?}",
                q_shape.dims, out_shape.dims, k_shape.dims, v_shape.dims
            )));
        }

        let (q_batch, q_seq_len, q_hidden) = tensor_batch_seq_hidden(&q_shape)?;
        let (k_batch, kv_seq_len, k_hidden) = tensor_batch_seq_hidden(&k_shape)?;
        let (v_batch, v_seq_len, v_hidden) = tensor_batch_seq_hidden(&v_shape)?;
        let (out_batch, out_seq_len, out_hidden) = tensor_batch_seq_hidden(&out_shape)?;

        if q_batch != k_batch || q_batch != v_batch || q_batch != out_batch {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FlashAttention batch mismatch: q={:?}, k={:?}, v={:?}, out={:?}",
                q_shape.dims, k_shape.dims, v_shape.dims, out_shape.dims
            )));
        }

        if kv_seq_len != v_seq_len || q_seq_len != out_seq_len {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FlashAttention sequence mismatch: q_seq={}, out_seq={}, kv_seq={}, v_seq={}",
                q_seq_len, out_seq_len, kv_seq_len, v_seq_len
            )));
        }

        if q_hidden != num_heads * head_dim || out_hidden != num_heads * head_dim {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FlashAttention Q/output hidden mismatch: q_hidden={}, out_hidden={}, expected {}",
                q_hidden,
                out_hidden,
                num_heads * head_dim
            )));
        }

        if k_hidden != num_kv_heads * head_dim || v_hidden != num_kv_heads * head_dim {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FlashAttention K/V hidden mismatch: k_hidden={}, v_hidden={}, expected {}",
                k_hidden,
                v_hidden,
                num_kv_heads * head_dim
            )));
        }

        if seq_len != kv_seq_len {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FlashAttention expected op seq_len {} to match K/V seq_len {}",
                seq_len, kv_seq_len
            )));
        }

        if causal && kv_seq_len < q_seq_len {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FlashAttention causal mode requires kv_seq_len >= q_seq_len, got {} < {}",
                kv_seq_len, q_seq_len
            )));
        }

        let q_ptr = self.buffer_ptr(q_buffer)? as *const f32;
        let k_ptr = self.buffer_ptr(k_buffer)? as *const f32;
        let v_ptr = self.buffer_ptr(v_buffer)? as *const f32;
        let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;

        let kv_hidden = num_kv_heads * head_dim;

        // Check if KV cache is active for autoregressive serving
        let use_kv_cache = self.has_kv_cache();

        if use_kv_cache {
            // Determine which attention layer we're processing
            let layer_idx = {
                let num_layers = self.kv_cache.read().as_ref().unwrap().layers.len();
                let counter = self.attn_layer_counter.load(Ordering::SeqCst);
                let idx = if counter as usize >= num_layers {
                    0
                } else {
                    counter as usize
                };
                self.attn_layer_counter
                    .store(idx as u64 + 1, Ordering::SeqCst);
                idx
            };

            // D011 step 3 (MEDIUM): per-request decode launch loop. When
            // `set_decode_batch_state` staged a per-request slot array covering
            // the Q batch and this is a decode step (q_seq_len == 1), drive each
            // request's append + decode attention in its own launch — slicing
            // Q/K/V per Q-row and offsetting the cache to that request's slot.
            // `batch=1` stages a length-1 array → one iteration, byte-identical
            // to the single-launch path below, so the default `gpu_max_batch=1`
            // is unchanged. Prefill (q_seq_len > 1) and unstaged decode fall
            // through to the single-`active_batch_idx` path.
            let staged_slots = self.decode_batch_slots.read().clone();
            if q_seq_len == 1 && staged_slots.len() >= q_batch {
                let (max_seq_len, cache_dtype) = {
                    let cache_guard = self.kv_cache.read();
                    let cache = cache_guard.as_ref().unwrap();
                    (cache.max_seq_len, cache.dtype)
                };

                for b in 0..q_batch {
                    let slot = staged_slots[b];

                    // Read this slot's cached length, grab its cache region, and
                    // advance the per-slot length — all under one write lock.
                    let (cache_seq_len_before, cache_k_ptr, cache_v_ptr) = {
                        let mut cache_guard = self.kv_cache.write();
                        let cache = cache_guard.as_mut().unwrap();
                        let layer = &mut cache.layers[layer_idx];
                        let elem_size = layer.key_cache.elem_size();
                        let cache_offset = slot * max_seq_len * kv_hidden;
                        let ck = unsafe {
                            layer.key_cache.as_raw_ptr().add(cache_offset * elem_size)
                        };
                        let cv = unsafe {
                            layer.value_cache.as_raw_ptr().add(cache_offset * elem_size)
                        };
                        let before = layer.seq_lens[slot];
                        layer.seq_lens[slot] = before + q_seq_len;
                        (before, ck, cv)
                    };

                    // Append this request's new K/V (slice the source at Q-row b).
                    let src_off = b * q_seq_len * kv_hidden;
                    let k_b = unsafe { k_ptr.add(src_off) };
                    let v_b = unsafe { v_ptr.add(src_off) };
                    match cache_dtype {
                        DataType::F32 => unsafe {
                            ffi::launch_kv_cache_append_fp32(
                                k_b,
                                v_b,
                                cache_k_ptr as *mut f32,
                                cache_v_ptr as *mut f32,
                                1,
                                q_seq_len as i32,
                                cache_seq_len_before as i32,
                                kv_hidden as i32,
                                max_seq_len as i32,
                                self.stream,
                            );
                        },
                        DataType::BF16 => unsafe {
                            ffi::launch_kv_cache_append_f32_to_bf16(
                                k_b,
                                v_b,
                                cache_k_ptr as *mut std::ffi::c_void,
                                cache_v_ptr as *mut std::ffi::c_void,
                                1,
                                q_seq_len as i32,
                                cache_seq_len_before as i32,
                                kv_hidden as i32,
                                max_seq_len as i32,
                                self.stream,
                            );
                        },
                        _ => {
                            return Err(RullurError::UnsupportedOp(format!(
                                "Unsupported KV cache dtype for append: {:?}",
                                cache_dtype
                            )));
                        }
                    }

                    // Decode attention for this request (slice Q/output at Q-row b).
                    let total_kv_seq_len = cache_seq_len_before + q_seq_len;
                    let q_off = b * q_seq_len * q_hidden;
                    let q_b = unsafe { q_ptr.add(q_off) };
                    let out_b = unsafe { out_ptr.add(q_off) };
                    match cache_dtype {
                        DataType::F32 => unsafe {
                            ffi::launch_flattened_attention_decode_gqa_fp32(
                                q_b,
                                cache_k_ptr as *const f32,
                                cache_v_ptr as *const f32,
                                out_b,
                                1,
                                q_seq_len as i32,
                                total_kv_seq_len as i32,
                                num_heads as i32,
                                num_kv_heads as i32,
                                head_dim as i32,
                                causal,
                                max_seq_len as i32,
                                self.stream,
                            );
                        },
                        DataType::BF16 => unsafe {
                            ffi::launch_flattened_attention_decode_gqa_bf16_cache(
                                q_b,
                                cache_k_ptr as *const std::ffi::c_void,
                                cache_v_ptr as *const std::ffi::c_void,
                                out_b,
                                1,
                                q_seq_len as i32,
                                total_kv_seq_len as i32,
                                num_heads as i32,
                                num_kv_heads as i32,
                                head_dim as i32,
                                causal,
                                max_seq_len as i32,
                                self.stream,
                            );
                        },
                        _ => {
                            return Err(RullurError::UnsupportedOp(format!(
                                "Unsupported KV cache dtype for decode: {:?}",
                                cache_dtype
                            )));
                        }
                    }
                }
                return check_cuda_error().map_err(cuda_to_rullur_error);
            }

            // Read current cache state for the active request's slot.
            // `active_batch_idx` is set explicitly by `reset_request_state`
            // (D011 step 2b) — no more request-id→slot global lookup.
            let batch_idx = self.active_batch_idx.load(Ordering::SeqCst);
            let (cache_seq_len_before, max_seq_len, cache_dtype) = {
                let cache_guard = self.kv_cache.read();
                let cache = cache_guard.as_ref().unwrap();
                (
                    cache.seq_len_batch(layer_idx, batch_idx),
                    cache.max_seq_len,
                    cache.dtype,
                )
            };

            let total_kv_seq_len = cache_seq_len_before + q_seq_len;
            let is_decode = cache_seq_len_before > 0 && q_seq_len == 1;

            // Append K/V to cache (write lock). The byte-offset math uses
            // the live element size so the same code drives F32 and BF16
            // caches.
            {
                let mut cache_guard = self.kv_cache.write();
                let cache = cache_guard.as_mut().unwrap();
                let layer = &mut cache.layers[layer_idx];
                let elem_size = layer.key_cache.elem_size();

                let cache_offset = batch_idx * max_seq_len * kv_hidden;
                let cache_k_ptr = unsafe {
                    layer.key_cache.as_raw_ptr().add(cache_offset * elem_size)
                };
                let cache_v_ptr = unsafe {
                    layer.value_cache.as_raw_ptr().add(cache_offset * elem_size)
                };

                match cache_dtype {
                    DataType::F32 => unsafe {
                        ffi::launch_kv_cache_append_fp32(
                            k_ptr,
                            v_ptr,
                            cache_k_ptr as *mut f32,
                            cache_v_ptr as *mut f32,
                            q_batch as i32,
                            q_seq_len as i32,
                            cache_seq_len_before as i32,
                            kv_hidden as i32,
                            max_seq_len as i32,
                            self.stream,
                        );
                    },
                    DataType::BF16 => unsafe {
                        ffi::launch_kv_cache_append_f32_to_bf16(
                            k_ptr,
                            v_ptr,
                            cache_k_ptr as *mut std::ffi::c_void,
                            cache_v_ptr as *mut std::ffi::c_void,
                            q_batch as i32,
                            q_seq_len as i32,
                            cache_seq_len_before as i32,
                            kv_hidden as i32,
                            max_seq_len as i32,
                            self.stream,
                        );
                    },
                    _ => {
                        return Err(RullurError::UnsupportedOp(format!(
                            "Unsupported KV cache dtype for append: {:?}",
                            cache_dtype
                        )));
                    }
                }

                layer.seq_lens[batch_idx] = total_kv_seq_len;
            }

            if is_decode {
                // Decode mode: Q is [1, 1, q_hidden], K/V come from GPU cache slot
                let cache_guard = self.kv_cache.read();
                let cache = cache_guard.as_ref().unwrap();
                let layer = &cache.layers[layer_idx];
                let elem_size = layer.key_cache.elem_size();

                let cache_offset = batch_idx * max_seq_len * kv_hidden;
                let cache_k_ptr = unsafe {
                    layer.key_cache.as_raw_ptr().add(cache_offset * elem_size)
                };
                let cache_v_ptr = unsafe {
                    layer.value_cache.as_raw_ptr().add(cache_offset * elem_size)
                };

                match cache_dtype {
                    DataType::F32 => unsafe {
                        ffi::launch_flattened_attention_decode_gqa_fp32(
                            q_ptr,
                            cache_k_ptr as *const f32,
                            cache_v_ptr as *const f32,
                            out_ptr,
                            q_batch as i32,
                            q_seq_len as i32,
                            total_kv_seq_len as i32,
                            num_heads as i32,
                            num_kv_heads as i32,
                            head_dim as i32,
                            causal,
                            cache.max_seq_len as i32,
                            self.stream,
                        );
                    },
                    DataType::BF16 => unsafe {
                        ffi::launch_flattened_attention_decode_gqa_bf16_cache(
                            q_ptr,
                            cache_k_ptr as *const std::ffi::c_void,
                            cache_v_ptr as *const std::ffi::c_void,
                            out_ptr,
                            q_batch as i32,
                            q_seq_len as i32,
                            total_kv_seq_len as i32,
                            num_heads as i32,
                            num_kv_heads as i32,
                            head_dim as i32,
                            causal,
                            cache.max_seq_len as i32,
                            self.stream,
                        );
                    },
                    _ => {
                        return Err(RullurError::UnsupportedOp(format!(
                            "Unsupported KV cache dtype for decode: {:?}",
                            cache_dtype
                        )));
                    }
                }
            } else {
                // Prefill mode: use standard kernel, K/V already appended to cache
                unsafe {
                    ffi::launch_flattened_attention_gqa_fp32(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        out_ptr,
                        q_batch as i32,
                        q_seq_len as i32,
                        kv_seq_len as i32,
                        num_heads as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        causal,
                        self.stream,
                    );
                }
            }
        } else {
            // No KV cache: standard prefill-only path
            unsafe {
                ffi::launch_flattened_attention_gqa_fp32(
                    q_ptr,
                    k_ptr,
                    v_ptr,
                    out_ptr,
                    q_batch as i32,
                    q_seq_len as i32,
                    kv_seq_len as i32,
                    num_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    causal,
                    self.stream,
                );
            }
        }

        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    /// Fused RoPE + Flash Attention (D041): applies rotate_half RoPE to Q and K
    /// during the FlashAttention tile load, eliminating separate RoPE launches.
    /// GQA-aware (num_kv_heads < num_q_heads). Flat [batch, seq, hidden] layout.
    #[allow(clippy::too_many_arguments)]
    fn execute_fused_rope_flash_attention_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        theta: f32,
        max_seq_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        causal: bool,
        start_pos: usize,
    ) -> RullurResult<()> {
        let q_buffer = buffers[&op.inputs[0]];
        let k_buffer = buffers[&op.inputs[1]];
        let v_buffer = buffers[&op.inputs[2]];
        let out_buffer = buffers[&op.outputs[0]];

        let q_shape = self.buffer_shape(q_buffer)?;
        let k_shape = self.buffer_shape(k_buffer)?;
        let v_shape = self.buffer_shape(v_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        if q_shape.dtype != DataType::F32
            || k_shape.dtype != DataType::F32
            || v_shape.dtype != DataType::F32
            || out_shape.dtype != DataType::F32
        {
            return Err(RullurError::UnsupportedOp(
                "CUDA FusedRopeFlashAttention currently supports F32 only".to_string(),
            ));
        }

        let (q_batch, q_seq, q_hidden) = tensor_batch_seq_hidden(&q_shape)?;
        let (k_batch, k_seq, k_hidden) = tensor_batch_seq_hidden(&k_shape)?;
        let (v_batch, v_seq, v_hidden) = tensor_batch_seq_hidden(&v_shape)?;
        let (out_batch, out_seq, out_hidden) = tensor_batch_seq_hidden(&out_shape)?;

        if q_batch != k_batch || q_batch != v_batch || q_batch != out_batch {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FusedRopeFlashAttention batch mismatch: q={:?}, k={:?}, v={:?}, out={:?}",
                q_shape.dims, k_shape.dims, v_shape.dims, out_shape.dims
            )));
        }

        if q_seq != k_seq || q_seq != v_seq || q_seq != out_seq {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FusedRopeFlashAttention seq mismatch: q={}, k={}, v={}, out={}",
                q_seq, k_seq, v_seq, out_seq
            )));
        }

        if q_hidden != num_q_heads * head_dim || out_hidden != num_q_heads * head_dim {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FusedRopeFlashAttention Q/OUT hidden mismatch: q_hidden={}, out_hidden={}, expected {}",
                q_hidden, out_hidden, num_q_heads * head_dim
            )));
        }

        if k_hidden != num_kv_heads * head_dim || v_hidden != num_kv_heads * head_dim {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FusedRopeFlashAttention K/V hidden mismatch: k_hidden={}, v_hidden={}, expected {}",
                k_hidden, v_hidden, num_kv_heads * head_dim
            )));
        }

        if seq_len != q_seq {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FusedRopeFlashAttention seq_len {} != q_seq {}",
                seq_len, q_seq
            )));
        }

        // Get or create the RoPE cache (same as execute_rope_native)
        let cache = self.get_rope_cache(theta, max_seq_len, head_dim, DataType::F32)?;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        // If the KV cache is active (serving path), fall back to the separate
        // RoPE + FlashAttention path. The fused kernel doesn't manage the KV
        // cache (append/decode/layer counter), so it can't be used in the
        // serving path as-is. The fused kernel is a prefill-only optimization
        // for the no-cache path. This keeps RULLUR_FUSED_ATTN correct in serving
        // (the ops are split back to RoPE + FlashAttention) while the fused
        // kernel is used for standalone forward passes.
        if self.has_kv_cache() {
            // Fall back: run RoPE (on Q and K separately) then FlashAttention.
            // Reuse the existing dispatch infrastructure.
            eprintln!("D042 fused_attn: KV cache active, using fallback");
            drop(cache);
            return self.fused_attn_fallback_to_separate(
                op,
                buffers,
                theta,
                max_seq_len,
                num_q_heads,
                num_kv_heads,
                head_dim,
                seq_len,
                causal,
                start_pos,
            );
        }

        let q_ptr = self.buffer_ptr(q_buffer)? as *const f32;
        let k_ptr = self.buffer_ptr(k_buffer)? as *const f32;
        let v_ptr = self.buffer_ptr(v_buffer)? as *const f32;
        let cos_ptr = cache.cos_ptr();
        let sin_ptr = cache.sin_ptr();
        let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;

        eprintln!("D042 fused_attn: NO KV cache, running fused kernel directly q_seq={} q_batch={}", q_seq, q_batch);

        unsafe {
            ffi::fused_rope_flash_attention_v2_forward(
                q_ptr,
                k_ptr,
                v_ptr,
                cos_ptr,
                sin_ptr,
                out_ptr,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                q_batch as i32,
                num_q_heads as i32,
                num_kv_heads as i32,
                q_seq as i32,
                head_dim as i32,
                max_seq_len as i32,
                scale,
                causal,
                self.stream,
            );
        }

        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    /// Fallback for FusedRopeFlashAttention when KV cache is active: run the
    /// separate RoPE + FlashAttention path (which handles KV cache correctly).
    /// Allocates temp buffers for RoPE'd Q/K, runs RoPE with the correct
    /// start_pos offset, then delegates to execute_flash_attention_native.
    #[allow(clippy::too_many_arguments)]
    fn fused_attn_fallback_to_separate(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        theta: f32,
        max_seq_len: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        seq_len: usize,
        causal: bool,
        start_pos: usize,
    ) -> RullurResult<()> {
        let q_buffer = buffers[&op.inputs[0]];
        let k_buffer = buffers[&op.inputs[1]];

        let q_shape = self.buffer_shape(q_buffer)?;
        let k_shape = self.buffer_shape(k_buffer)?;
        let cache = self.get_rope_cache(theta, max_seq_len, head_dim, DataType::F32)?;
        let (q_batch, q_seq, q_hidden) = tensor_batch_seq_hidden(&q_shape)?;
        let (k_batch, k_seq, k_hidden) = tensor_batch_seq_hidden(&k_shape)?;

        // Allocate temp buffers for RoPE'd Q and K (can't do in-place — decode
        // needs the original un-RoPE'd Q/K for the next step's RoPE with a
        // different position).
        let q_rope_buf = self.allocate_buffer(&TensorShape::new(
            vec![q_batch, q_seq, q_hidden], DataType::F32,
        ))?;
        let k_rope_buf = self.allocate_buffer(&TensorShape::new(
            vec![k_batch, k_seq, k_hidden], DataType::F32,
        ))?;

        let q_in_ptr = self.buffer_ptr(q_buffer)? as *const f32;
        let k_in_ptr = self.buffer_ptr(k_buffer)? as *const f32;
        let q_rope_ptr = self.buffer_ptr(q_rope_buf)? as *mut f32;
        let k_rope_ptr = self.buffer_ptr(k_rope_buf)? as *mut f32;

        // Offset the cos/sin cache by start_pos (same as execute_rope_native).
        // For decode (q_seq == 1), use the per-request decode start positions
        // if available (set by set_decode_batch_state). For prefill, start_pos=0.
        let effective_start_pos = if q_seq == 1 {
            // Decode: read the staged start position for this request.
            let staged = self.decode_start_positions.read().clone();
            if !staged.is_empty() {
                staged[0] // batch=1 for now
            } else {
                start_pos
            }
        } else {
            start_pos
        };
        let cache_offset = effective_start_pos * (head_dim / 2);
        let cos_ptr = unsafe { cache.cos_ptr().add(cache_offset) };
        let sin_ptr = unsafe { cache.sin_ptr().add(cache_offset) };

        unsafe {
            ffi::launch_rope_fp32(
                q_in_ptr, q_rope_ptr, cos_ptr, sin_ptr,
                q_batch as i32, q_seq as i32,
                num_q_heads as i32, head_dim as i32, head_dim as i32,
                self.stream,
            );
            ffi::launch_rope_fp32(
                k_in_ptr, k_rope_ptr, cos_ptr, sin_ptr,
                k_batch as i32, k_seq as i32,
                num_kv_heads as i32, head_dim as i32, head_dim as i32,
                self.stream,
            );
        }

        // Synchronize so RoPE writes complete before FlashAttention reads.
        self.synchronize()?;

        eprintln!("D042 fused_attn_fallback: q_seq={} k_seq={} start_pos={} effective_start_pos={} head_dim={} num_q={} num_kv={} q_rope_buf={:?} k_rope_buf={:?}", q_seq, k_seq, start_pos, effective_start_pos, head_dim, num_q_heads, num_kv_heads, q_rope_buf, k_rope_buf);

        // Build a BufferMap with the RoPE'd Q/K swapped in.
        let mut fa_buffers = buffers.clone();
        fa_buffers.insert(op.inputs[0], q_rope_buf);
        fa_buffers.insert(op.inputs[1], k_rope_buf);

        // Call FlashAttention with the RoPE'd Q/K and original V.
        self.execute_flash_attention_native(
            op, &fa_buffers,
            num_q_heads, head_dim, seq_len, causal, num_kv_heads,
        )?;

        self.free_buffer(q_rope_buf)?;
        self.free_buffer(k_rope_buf)?;

        Ok(())
    }

    #[allow(clippy::too_many_arguments)]
    fn execute_paged_attention_v2_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        num_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        block_size: usize,
        num_blocks: usize,
        max_num_blocks_per_seq: usize,
        _causal: bool,
        use_split_kv: bool,
        num_splits: Option<usize>,
        layer_idx: usize,
        seq_len: usize,
    ) -> RullurResult<()> {
        // GQA guard — mirrors execute_flash_attention_native (lib.rs:1826).
        // Required: the paged kernel indexes K/V with num_kv_heads (fixed
        // from the prior num_heads-only stride bug), and the kv_head_idx
        // mapping `head_idx * num_kv_heads / num_heads` is integer-exact
        // only when num_heads is a multiple of num_kv_heads.
        if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA PagedAttentionV2 requires num_heads divisible by num_kv_heads: {} vs {}",
                num_heads, num_kv_heads
            )));
        }

        if op.inputs.len() < 7 {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA PagedAttentionV2 expects 7 inputs [q, k_cache, v_cache, block_tables, seq_lens, k_new, v_new], got {}",
                op.inputs.len()
            )));
        }

        let q_buffer = buffers[&op.inputs[0]];
        let k_cache_buffer = buffers[&op.inputs[1]];
        let v_cache_buffer = buffers[&op.inputs[2]];
        let block_tables_buffer = buffers[&op.inputs[3]];
        let seq_lens_buffer = buffers[&op.inputs[4]];
        let k_new_buffer = buffers[&op.inputs[5]];
        let v_new_buffer = buffers[&op.inputs[6]];
        let out_buffer = buffers[&op.outputs[0]];

        let q_shape = self.buffer_shape(q_buffer)?;
        let k_shape = self.buffer_shape(k_cache_buffer)?;
        let v_shape = self.buffer_shape(v_cache_buffer)?;
        let block_tables_shape = self.buffer_shape(block_tables_buffer)?;
        let seq_lens_shape = self.buffer_shape(seq_lens_buffer)?;
        let k_new_shape = self.buffer_shape(k_new_buffer)?;
        let v_new_shape = self.buffer_shape(v_new_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        if q_shape.dtype != DataType::F32
            || k_shape.dtype != DataType::F32
            || v_shape.dtype != DataType::F32
            || k_new_shape.dtype != DataType::F32
            || v_new_shape.dtype != DataType::F32
            || out_shape.dtype != DataType::F32
        {
            return Err(RullurError::UnsupportedOp(
                "CUDA native PagedAttentionV2 currently supports F32 only".to_string(),
            ));
        }

        if block_tables_shape.dtype != DataType::U32 || seq_lens_shape.dtype != DataType::U32 {
            return Err(RullurError::UnsupportedOp(
                "CUDA native PagedAttentionV2 requires I32 block_tables and seq_lens".to_string(),
            ));
        }

        // Q shape is branch-dependent:
        //   prefill (seq_len > 1): [batch, seq_len, num_heads*head_dim]
        //   decode  (seq_len == 1): [batch, num_heads, head_dim]
        let q_dims = &q_shape.dims;
        if q_dims.len() != 3 {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA PagedAttentionV2 Q must be 3D, got {:?}",
                q_dims
            )));
        }
        let (batch_size, q_seq_len) = if seq_len > 1 {
            // Prefill: [batch, seq_len, num_heads*head_dim]
            if q_dims[1] != seq_len || q_dims[2] != num_heads * head_dim {
                return Err(RullurError::UnsupportedOp(format!(
                    "CUDA PagedAttentionV2 prefill Q shape mismatch: expected [{}, {}, {}], got {:?}",
                    q_dims[0], seq_len, num_heads * head_dim, q_dims
                )));
            }
            (q_dims[0], q_dims[1])
        } else {
            // Decode: the Q buffer is the decode shape [batch, 1,
            // num_heads*head_dim] (same flat element count as
            // [batch, num_heads, head_dim] — the paged kernel reads it as the
            // latter via `query_offset = (batch_idx*num_heads + head_idx)*HEAD_DIM`).
            if q_dims[1] != 1 || q_dims[2] != num_heads * head_dim {
                return Err(RullurError::UnsupportedOp(format!(
                    "CUDA PagedAttentionV2 decode Q shape mismatch: expected [{}, 1, {}], got {:?}",
                    q_dims[0], num_heads * head_dim, q_dims
                )));
            }
            (q_dims[0], 1)
        };

        if out_shape.dims != q_shape.dims {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA PagedAttentionV2 output shape mismatch: expected {:?}, got {:?}",
                q_shape.dims, out_shape.dims
            )));
        }

        // Transient K/V (k_new/v_new): [batch, seq_len, num_kv_heads*head_dim]
        let kv_hidden = num_kv_heads * head_dim;
        let expected_kv_dims = vec![batch_size, seq_len, kv_hidden];
        if k_new_shape.dims != expected_kv_dims {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA PagedAttentionV2 k_new shape mismatch: expected {:?}, got {:?}",
                expected_kv_dims, k_new_shape.dims
            )));
        }
        if v_new_shape.dims != expected_kv_dims {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA PagedAttentionV2 v_new shape mismatch: expected {:?}, got {:?}",
                expected_kv_dims, v_new_shape.dims
            )));
        }

        // seq_lens + block_tables are baked at the decomposer's `max_batch`
        // leading dim (the 4D paged pool concurrency) and NOT resized per step
        // (they are rank-2-last->1 / rank-1, classified as weights and excluded
        // from prepare_for_decode_batch's batch morph). forward() pads each
        // per-step upload to `max_batch` rows (zeros beyond the active
        // `batch_size`) for an exact-sized host->device copy, and the kernel
        // grid `dim3(batch_size, num_heads)` reads only rows 0..batch_size. So
        // the correct check is `shape[0] >= batch_size` (the buffer holds
        // max_batch >= batch_size rows); the strict `== batch_size` only held
        // for the batch=1 slice where max_batch == 1. `shape[0] < batch_size`
        // also defensively catches a scheduler overflow (batch_size > max_batch
        // — the cap `min(max_batch_size, gpu_max_batch) <= gpu_max_batch =
        // max_batch` should prevent it). dim-1 (max_num_blocks_per_seq) stays
        // exact — it is batch-independent.
        if seq_lens_shape.dims.len() != 1 || seq_lens_shape.dims[0] < batch_size {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA PagedAttentionV2 seq_lens shape mismatch: expected at least [{}], got {:?}",
                batch_size, seq_lens_shape.dims
            )));
        }

        if block_tables_shape.dims.len() != 2
            || block_tables_shape.dims[0] < batch_size
            || block_tables_shape.dims[1] != max_num_blocks_per_seq
        {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA PagedAttentionV2 block_tables shape mismatch: expected at least [{}, {}], got {:?}",
                batch_size, max_num_blocks_per_seq, block_tables_shape.dims
            )));
        }

        if k_shape.dims.len() != 4 || v_shape.dims.len() != 4 {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA PagedAttentionV2 KV cache must be 4D [layers, blocks, block_size, hidden], got k={:?} v={:?}",
                k_shape.dims, v_shape.dims
            )));
        }

        if k_shape.dims[0] <= layer_idx || v_shape.dims[0] <= layer_idx {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA PagedAttentionV2 layer_idx {} out of range for k layers={} v layers={}",
                layer_idx, k_shape.dims[0], v_shape.dims[0]
            )));
        }

        if k_shape.dims[1] != num_blocks || k_shape.dims[2] != block_size {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA PagedAttentionV2 K cache block dims mismatch: expected [_, {}, {}, _], got {:?}",
                num_blocks, block_size, k_shape.dims
            )));
        }

        if v_shape.dims[1] != num_blocks || v_shape.dims[2] != block_size {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA PagedAttentionV2 V cache block dims mismatch: expected [_, {}, {}, _], got {:?}",
                num_blocks, block_size, v_shape.dims
            )));
        }

        if k_shape.dims[3] != kv_hidden || v_shape.dims[3] != kv_hidden {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA PagedAttentionV2 KV hidden mismatch: expected {}, got k={} v={}",
                kv_hidden, k_shape.dims[3], v_shape.dims[3]
            )));
        }

        let q_ptr = self.buffer_ptr(q_buffer)? as *const f32;
        let k_ptr = self.buffer_ptr(k_cache_buffer)? as *const f32;
        let v_ptr = self.buffer_ptr(v_cache_buffer)? as *const f32;
        let block_tables_ptr = self.buffer_ptr(block_tables_buffer)? as *const i32;
        let seq_lens_ptr = self.buffer_ptr(seq_lens_buffer)? as *const i32;
        let k_new_ptr = self.buffer_ptr(k_new_buffer)? as *const f32;
        let v_new_ptr = self.buffer_ptr(v_new_buffer)? as *const f32;
        let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;

        let scale = 1.0f32 / (head_dim as f32).sqrt();

        // Hybrid prefill/decode (vLLM architecture):
        //   prefill (seq_len > 1): scatter K/V into the 4D cache (side effect
        //     that hydrates it for future decode), then run causal flash
        //     attention over the transient K/V — reuses the proven
        //     launch_flattened_attention_gqa_fp32 (lib.rs:2200-2215).
        //   decode  (seq_len == 1): scatter the single new token's K/V, then
        //     run the paged kernel reading the full 4D cache.
        unsafe {
            ffi::launch_paged_kv_cache_scatter_fp32(
                k_new_ptr,
                v_new_ptr,
                k_ptr as *mut f32,
                v_ptr as *mut f32,
                block_tables_ptr,
                seq_lens_ptr,
                batch_size as i32,
                seq_len as i32,
                layer_idx as i32,
                num_kv_heads as i32,
                head_dim as i32,
                block_size as i32,
                num_blocks as i32,
                max_num_blocks_per_seq as i32,
                self.stream,
            );

            if seq_len > 1 {
                // Prefill: causal attention over the transient K/V.
                ffi::launch_flattened_attention_gqa_fp32(
                    q_ptr,
                    k_new_ptr,
                    v_new_ptr,
                    out_ptr,
                    batch_size as i32,
                    q_seq_len as i32,
                    seq_len as i32,
                    num_heads as i32,
                    num_kv_heads as i32,
                    head_dim as i32,
                    true, // causal — prefill is always causal
                    self.stream,
                );
            } else {
                // Decode: paged attention over the full 4D cache.
                if use_split_kv {
                    let splits = num_splits.unwrap_or(4) as i32;
                    ffi::launch_paged_attention_v2_split_kv_fp32(
                        out_ptr,
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        block_tables_ptr,
                        seq_lens_ptr,
                        batch_size as i32,
                        layer_idx as i32,
                        num_heads as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        num_blocks as i32,
                        max_num_blocks_per_seq as i32,
                        scale,
                        block_size as i32,
                        splits,
                        self.stream,
                    );
                } else {
                    ffi::launch_paged_attention_v2_fp32(
                        out_ptr,
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        block_tables_ptr,
                        seq_lens_ptr,
                        batch_size as i32,
                        layer_idx as i32,
                        num_heads as i32,
                        num_kv_heads as i32,
                        head_dim as i32,
                        num_blocks as i32,
                        max_num_blocks_per_seq as i32,
                        scale,
                        block_size as i32,
                        self.stream,
                    );
                }
            }
        }

        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_elementwise_binary_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        binary_op: BinaryOp,
    ) -> RullurResult<()> {
        let a_buffer = buffers[&op.inputs[0]];
        let b_buffer = buffers[&op.inputs[1]];
        let out_buffer = buffers[&op.outputs[0]];

        let a_shape = self.buffer_shape(a_buffer)?;
        let b_shape = self.buffer_shape(b_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        let dtype = a_shape.dtype;
        if b_shape.dtype != dtype || out_shape.dtype != dtype {
            return Err(RullurError::UnsupportedOp(
                "CUDA native ElementwiseBinary requires matching dtypes".to_string(),
            ));
        }

        let (a_rows, a_cols) = flatten_to_matrix_dims(&a_shape)?;
        let (b_rows, b_cols) = flatten_to_matrix_dims(&b_shape)?;
        let (out_rows, out_cols) = flatten_to_matrix_dims(&out_shape)?;

        if a_cols != b_cols || out_cols != a_cols || out_rows != a_rows.max(b_rows) {
            return Err(RullurError::UnsupportedOp(format!(
                "Unsupported CUDA elementwise shapes: a={:?}, b={:?}, out={:?}",
                a_shape.dims, b_shape.dims, out_shape.dims
            )));
        }

        let op_code = match binary_op {
            BinaryOp::Add => 0,
            BinaryOp::Mul => 1,
            BinaryOp::Sub => 2,
            BinaryOp::Div => 3,
        };

        let a_ptr = self.buffer_ptr(a_buffer)?;
        let b_ptr = self.buffer_ptr(b_buffer)?;
        let out_ptr = self.buffer_ptr(out_buffer)?;

        match dtype {
            DataType::F32 => unsafe {
                ffi::launch_elementwise_binary_fp32(
                    a_ptr as *const f32,
                    b_ptr as *const f32,
                    out_ptr as *mut f32,
                    a_rows as i32,
                    b_rows as i32,
                    a_cols as i32,
                    op_code,
                    self.stream,
                );
            },
            DataType::F16 => {
                if self.sm_version() < 75 {
                    return Err(RullurError::UnsupportedOp(
                        "F16 ElementwiseBinary requires Turing+ (SM75+)".to_string(),
                    ));
                }
                unsafe {
                    ffi::launch_elementwise_binary_fp16(
                        a_ptr as *const c_void,
                        b_ptr as *const c_void,
                        out_ptr as *mut c_void,
                        a_rows as i32,
                        b_rows as i32,
                        a_cols as i32,
                        op_code,
                        self.stream,
                    );
                }
            }
            DataType::BF16 => {
                if self.sm_version() < 80 {
                    return Err(RullurError::UnsupportedOp(
                        "BF16 ElementwiseBinary requires Ampere+ (SM80+)".to_string(),
                    ));
                }
                unsafe {
                    ffi::launch_elementwise_binary_bf16(
                        a_ptr as *const c_void,
                        b_ptr as *const c_void,
                        out_ptr as *mut c_void,
                        a_rows as i32,
                        b_rows as i32,
                        a_cols as i32,
                        op_code,
                        self.stream,
                    );
                }
            }
            _ => {
                return Err(RullurError::UnsupportedOp(
                    "CUDA native ElementwiseBinary supports F32, F16, BF16 only".to_string(),
                ));
            }
        }
        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_swiglu_native(&self, op: &MicroOp, buffers: &BufferMap) -> RullurResult<()> {
        let gate_buffer = buffers[&op.inputs[0]];
        let up_buffer = buffers[&op.inputs[1]];
        let out_buffer = buffers[&op.outputs[0]];

        let gate_shape = self.buffer_shape(gate_buffer)?;
        let up_shape = self.buffer_shape(up_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        let dtype = gate_shape.dtype;
        if up_shape.dtype != dtype || out_shape.dtype != dtype {
            return Err(RullurError::UnsupportedOp(
                "CUDA native Swiglu requires all inputs/outputs to have the same dtype".to_string(),
            ));
        }

        let (rows, cols) = flatten_to_matrix_dims(&gate_shape)?;
        let up_dims = flatten_to_matrix_dims(&up_shape)?;
        let out_dims = flatten_to_matrix_dims(&out_shape)?;
        if up_dims != (rows, cols) || out_dims != (rows, cols) {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA Swiglu shape mismatch: gate={:?}, up={:?}, out={:?}",
                gate_shape.dims, up_shape.dims, out_shape.dims
            )));
        }

        let gate_ptr = self.buffer_ptr(gate_buffer)?;
        let up_ptr = self.buffer_ptr(up_buffer)?;
        let out_ptr = self.buffer_ptr(out_buffer)?;

        match dtype {
            DataType::F32 => unsafe {
                ffi::launch_swiglu_fp32(
                    gate_ptr as *const f32,
                    up_ptr as *const f32,
                    out_ptr as *mut f32,
                    rows as i32,
                    cols as i32,
                    self.stream,
                );
            },
            DataType::F16 => {
                if self.sm_version() < 75 {
                    return Err(RullurError::UnsupportedOp(
                        "F16 Swiglu requires Turing+ (SM75+)".to_string(),
                    ));
                }
                unsafe {
                    ffi::launch_swiglu_fp16(
                        gate_ptr as *const c_void,
                        up_ptr as *const c_void,
                        out_ptr as *mut c_void,
                        rows as i32,
                        cols as i32,
                        self.stream,
                    );
                }
            }
            DataType::BF16 => {
                if self.sm_version() < 80 {
                    return Err(RullurError::UnsupportedOp(
                        "BF16 Swiglu requires Ampere+ (SM80+)".to_string(),
                    ));
                }
                unsafe {
                    ffi::launch_swiglu_bf16(
                        gate_ptr as *const c_void,
                        up_ptr as *const c_void,
                        out_ptr as *mut c_void,
                        rows as i32,
                        cols as i32,
                        self.stream,
                    );
                }
            }
            _ => {
                return Err(RullurError::UnsupportedOp(
                    "CUDA native Swiglu supports F32, F16, BF16 only".to_string(),
                ));
            }
        }
        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_geglu_native(&self, op: &MicroOp, buffers: &BufferMap) -> RullurResult<()> {
        let gate_buffer = buffers[&op.inputs[0]];
        let up_buffer = buffers[&op.inputs[1]];
        let out_buffer = buffers[&op.outputs[0]];

        let gate_shape = self.buffer_shape(gate_buffer)?;
        let up_shape = self.buffer_shape(up_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        let dtype = gate_shape.dtype;
        if up_shape.dtype != dtype || out_shape.dtype != dtype {
            return Err(RullurError::UnsupportedOp(
                "CUDA native Geglu requires all inputs/outputs to have the same dtype".to_string(),
            ));
        }

        let (rows, cols) = flatten_to_matrix_dims(&gate_shape)?;
        let up_dims = flatten_to_matrix_dims(&up_shape)?;
        let out_dims = flatten_to_matrix_dims(&out_shape)?;
        if up_dims != (rows, cols) || out_dims != (rows, cols) {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA Geglu shape mismatch: gate={:?}, up={:?}, out={:?}",
                gate_shape.dims, up_shape.dims, out_shape.dims
            )));
        }

        let gate_ptr = self.buffer_ptr(gate_buffer)?;
        let up_ptr = self.buffer_ptr(up_buffer)?;
        let out_ptr = self.buffer_ptr(out_buffer)?;

        match dtype {
            DataType::F32 => unsafe {
                ffi::launch_geglu_fp32(
                    gate_ptr as *const f32,
                    up_ptr as *const f32,
                    out_ptr as *mut f32,
                    rows as i32,
                    cols as i32,
                    self.stream,
                );
            },
            DataType::F16 => {
                if self.sm_version() < 75 {
                    return Err(RullurError::UnsupportedOp(
                        "F16 Geglu requires Turing+ (SM75+)".to_string(),
                    ));
                }
                unsafe {
                    ffi::launch_geglu_fp16(
                        gate_ptr as *const c_void,
                        up_ptr as *const c_void,
                        out_ptr as *mut c_void,
                        rows as i32,
                        cols as i32,
                        self.stream,
                    );
                }
            }
            DataType::BF16 => {
                if self.sm_version() < 80 {
                    return Err(RullurError::UnsupportedOp(
                        "BF16 Geglu requires Ampere+ (SM80+)".to_string(),
                    ));
                }
                unsafe {
                    ffi::launch_geglu_bf16(
                        gate_ptr as *const c_void,
                        up_ptr as *const c_void,
                        out_ptr as *mut c_void,
                        rows as i32,
                        cols as i32,
                        self.stream,
                    );
                }
            }
            _ => {
                return Err(RullurError::UnsupportedOp(
                    "CUDA native Geglu supports F32, F16, BF16 only".to_string(),
                ));
            }
        }
        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_unary_activation_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        op_name: &'static str,
        launch_f32: unsafe extern "C" fn(*const f32, *mut f32, i32, ffi::CudaStreamT),
        launch_f16: unsafe extern "C" fn(*const c_void, *mut c_void, i32, ffi::CudaStreamT),
        launch_bf16: unsafe extern "C" fn(*const c_void, *mut c_void, i32, ffi::CudaStreamT),
    ) -> RullurResult<()> {
        let in_buffer = buffers[&op.inputs[0]];
        let out_buffer = buffers[&op.outputs[0]];

        let in_shape = self.buffer_shape(in_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        if in_shape.dtype != out_shape.dtype {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA {} requires matching input/output dtypes: input={:?}, out={:?}",
                op_name, in_shape.dtype, out_shape.dtype
            )));
        }

        let total = in_shape.num_elements();
        if out_shape.num_elements() != total {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA {} output size mismatch: input {} vs output {}",
                op_name,
                total,
                out_shape.num_elements()
            )));
        }

        match in_shape.dtype {
            DataType::F32 => {
                let in_ptr = self.buffer_ptr(in_buffer)? as *const f32;
                let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;
                unsafe { launch_f32(in_ptr, out_ptr, total as i32, self.stream) };
            }
            DataType::F16 => {
                if self.sm_version() < 75 {
                    return Err(RullurError::UnsupportedOp(format!(
                        "CUDA F16 {} requires compute capability 7.5+ (Turing)",
                        op_name
                    )));
                }
                let in_ptr = self.buffer_ptr(in_buffer)? as *const c_void;
                let out_ptr = self.buffer_ptr(out_buffer)? as *mut c_void;
                unsafe { launch_f16(in_ptr, out_ptr, total as i32, self.stream) };
            }
            DataType::BF16 => {
                if self.sm_version() < 80 {
                    return Err(RullurError::UnsupportedOp(format!(
                        "CUDA BF16 {} requires compute capability 8.0+ (Ampere)",
                        op_name
                    )));
                }
                let in_ptr = self.buffer_ptr(in_buffer)? as *const c_void;
                let out_ptr = self.buffer_ptr(out_buffer)? as *mut c_void;
                unsafe { launch_bf16(in_ptr, out_ptr, total as i32, self.stream) };
            }
            _ => {
                return Err(RullurError::UnsupportedOp(format!(
                    "CUDA {} supports F32, F16, or BF16; got {:?}",
                    op_name, in_shape.dtype
                )));
            }
        }
        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_silu_native(&self, op: &MicroOp, buffers: &BufferMap) -> RullurResult<()> {
        self.execute_unary_activation_native(
            op,
            buffers,
            "Silu",
            ffi::launch_silu_fp32,
            ffi::launch_silu_fp16,
            ffi::launch_silu_bf16,
        )
    }

    fn execute_gelu_native(&self, op: &MicroOp, buffers: &BufferMap) -> RullurResult<()> {
        self.execute_unary_activation_native(
            op,
            buffers,
            "Gelu",
            ffi::launch_gelu_fp32,
            ffi::launch_gelu_fp16,
            ffi::launch_gelu_bf16,
        )
    }

    fn execute_relu_native(&self, op: &MicroOp, buffers: &BufferMap) -> RullurResult<()> {
        self.execute_unary_activation_native(
            op,
            buffers,
            "Relu",
            ffi::launch_relu_fp32,
            ffi::launch_relu_fp16,
            ffi::launch_relu_bf16,
        )
    }

    fn execute_bias_add_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        size: usize,
    ) -> RullurResult<()> {
        let in_buffer = buffers[&op.inputs[0]];
        let bias_buffer = buffers[&op.inputs[1]];
        let out_buffer = buffers[&op.outputs[0]];

        let in_shape = self.buffer_shape(in_buffer)?;
        let bias_shape = self.buffer_shape(bias_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        if in_shape.dtype != bias_shape.dtype || in_shape.dtype != out_shape.dtype {
            return Err(RullurError::UnsupportedOp(
                "CUDA BiasAdd requires matching dtypes for input, bias, and output".to_string(),
            ));
        }

        let (rows, cols) = flatten_to_matrix_dims(&in_shape)?;
        if cols != size {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA BiasAdd input width {} does not match declared size {}",
                cols, size
            )));
        }
        if bias_shape.num_elements() != size {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA BiasAdd bias length {} does not match declared size {}",
                bias_shape.num_elements(),
                size
            )));
        }
        if out_shape.num_elements() != rows * cols {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA BiasAdd output size mismatch: expected {}, got {}",
                rows * cols,
                out_shape.num_elements()
            )));
        }

        match in_shape.dtype {
            DataType::F32 => {
                let in_ptr = self.buffer_ptr(in_buffer)? as *const f32;
                let bias_ptr = self.buffer_ptr(bias_buffer)? as *const f32;
                let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;
                unsafe {
                    ffi::launch_bias_add_fp32(
                        in_ptr,
                        bias_ptr,
                        out_ptr,
                        rows as i32,
                        cols as i32,
                        self.stream,
                    );
                }
            }
            DataType::F16 => {
                if self.sm_version() < 75 {
                    return Err(RullurError::UnsupportedOp(
                        "CUDA F16 BiasAdd requires compute capability 7.5+ (Turing)".to_string(),
                    ));
                }
                let in_ptr = self.buffer_ptr(in_buffer)? as *const c_void;
                let bias_ptr = self.buffer_ptr(bias_buffer)? as *const c_void;
                let out_ptr = self.buffer_ptr(out_buffer)? as *mut c_void;
                unsafe {
                    ffi::launch_bias_add_fp16(
                        in_ptr,
                        bias_ptr,
                        out_ptr,
                        rows as i32,
                        cols as i32,
                        self.stream,
                    );
                }
            }
            DataType::BF16 => {
                if self.sm_version() < 80 {
                    return Err(RullurError::UnsupportedOp(
                        "CUDA BF16 BiasAdd requires compute capability 8.0+ (Ampere)".to_string(),
                    ));
                }
                let in_ptr = self.buffer_ptr(in_buffer)? as *const c_void;
                let bias_ptr = self.buffer_ptr(bias_buffer)? as *const c_void;
                let out_ptr = self.buffer_ptr(out_buffer)? as *mut c_void;
                unsafe {
                    ffi::launch_bias_add_bf16(
                        in_ptr,
                        bias_ptr,
                        out_ptr,
                        rows as i32,
                        cols as i32,
                        self.stream,
                    );
                }
            }
            _ => {
                return Err(RullurError::UnsupportedOp(format!(
                    "CUDA BiasAdd supports F32, F16, or BF16; got {:?}",
                    in_shape.dtype
                )));
            }
        }
        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_layernorm_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        eps: f32,
        hidden_size: usize,
    ) -> RullurResult<()> {
        let input_buffer = buffers[&op.inputs[0]];
        let weight_buffer = buffers[&op.inputs[1]];
        let bias_buffer = buffers[&op.inputs[2]];
        let out_buffer = buffers[&op.outputs[0]];

        let input_shape = self.buffer_shape(input_buffer)?;
        let weight_shape = self.buffer_shape(weight_buffer)?;
        let bias_shape = self.buffer_shape(bias_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        let dtype = input_shape.dtype;
        if weight_shape.dtype != dtype || bias_shape.dtype != dtype || out_shape.dtype != dtype {
            return Err(RullurError::UnsupportedOp(
                "CUDA native LayerNorm requires matching dtypes".to_string(),
            ));
        }

        let total_elements = input_shape.num_elements();
        let batch_size = total_elements / hidden_size;
        let seq_len = 1; // Flatten non-hidden dims

        if weight_shape.num_elements() != hidden_size || bias_shape.num_elements() != hidden_size {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA LayerNorm weight/bias size mismatch: expected hidden_size={}, got weight={} bias={}",
                hidden_size,
                weight_shape.num_elements(),
                bias_shape.num_elements()
            )));
        }

        if out_shape.num_elements() != total_elements {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA LayerNorm output size mismatch: expected {}, got {}",
                total_elements,
                out_shape.num_elements()
            )));
        }

        let input_ptr = self.buffer_ptr(input_buffer)?;
        let weight_ptr = self.buffer_ptr(weight_buffer)?;
        let bias_ptr = self.buffer_ptr(bias_buffer)?;
        let out_ptr = self.buffer_ptr(out_buffer)?;

        match dtype {
            DataType::F32 => unsafe {
                ffi::launch_layernorm_fp32(
                    input_ptr as *const f32,
                    weight_ptr as *const f32,
                    bias_ptr as *const f32,
                    out_ptr as *mut f32,
                    batch_size as i32,
                    seq_len as i32,
                    hidden_size as i32,
                    eps,
                    self.stream,
                );
            },
            DataType::F16 => {
                if self.sm_version() < 75 {
                    return Err(RullurError::UnsupportedOp(
                        "F16 LayerNorm requires Turing+ (SM75+)".to_string(),
                    ));
                }
                unsafe {
                    ffi::launch_layernorm_fp16(
                        input_ptr as *const c_void,
                        weight_ptr as *const c_void,
                        bias_ptr as *const c_void,
                        out_ptr as *mut c_void,
                        batch_size as i32,
                        seq_len as i32,
                        hidden_size as i32,
                        eps,
                        self.stream,
                    );
                }
            }
            DataType::BF16 => {
                if self.sm_version() < 80 {
                    return Err(RullurError::UnsupportedOp(
                        "BF16 LayerNorm requires Ampere+ (SM80+)".to_string(),
                    ));
                }
                unsafe {
                    ffi::launch_layernorm_bf16(
                        input_ptr as *const c_void,
                        weight_ptr as *const c_void,
                        bias_ptr as *const c_void,
                        out_ptr as *mut c_void,
                        batch_size as i32,
                        seq_len as i32,
                        hidden_size as i32,
                        eps,
                        self.stream,
                    );
                }
            }
            _ => {
                return Err(RullurError::UnsupportedOp(
                    "CUDA native LayerNorm supports F32, F16, BF16 only".to_string(),
                ));
            }
        }
        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_partial_rope_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        theta: f32,
        max_seq_len: usize,
        rotary_dim: usize,
        num_q_heads: usize,
        num_kv_heads: usize,
        head_dim: usize,
        start_pos: usize,
    ) -> RullurResult<()> {
        let q_in_buffer = buffers[&op.inputs[0]];
        let k_in_buffer = buffers[&op.inputs[1]];
        let q_out_buffer = buffers[&op.outputs[0]];
        let k_out_buffer = buffers[&op.outputs[1]];

        let q_in_shape = self.buffer_shape(q_in_buffer)?;
        let k_in_shape = self.buffer_shape(k_in_buffer)?;
        let q_out_shape = self.buffer_shape(q_out_buffer)?;
        let k_out_shape = self.buffer_shape(k_out_buffer)?;

        if q_in_shape.dtype != DataType::F32
            || k_in_shape.dtype != DataType::F32
            || q_out_shape.dtype != DataType::F32
            || k_out_shape.dtype != DataType::F32
        {
            return Err(RullurError::UnsupportedOp(
                "CUDA native PartialRoPE currently supports F32 only".to_string(),
            ));
        }

        let (q_batch, q_seq, q_hidden) = tensor_batch_seq_hidden(&q_in_shape)?;
        let (k_batch, k_seq, k_hidden) = tensor_batch_seq_hidden(&k_in_shape)?;

        if q_batch != k_batch || q_seq != k_seq {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA PartialRoPE requires matching Q/K batch and seq dims: q={:?}, k={:?}",
                q_in_shape.dims, k_in_shape.dims
            )));
        }

        if q_hidden != num_q_heads * head_dim || k_hidden != num_kv_heads * head_dim {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA PartialRoPE hidden mismatch: q_hidden={}, expected {}; k_hidden={}, expected {}",
                q_hidden,
                num_q_heads * head_dim,
                k_hidden,
                num_kv_heads * head_dim
            )));
        }

        if start_pos + q_seq > max_seq_len {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA PartialRoPE start_pos {} with seq_len {} exceeds max_seq_len {}",
                start_pos, q_seq, max_seq_len
            )));
        }

        // Precompute partial RoPE cache for the needed sequence positions
        let cache_elements = q_seq * (rotary_dim / 2);
        let cos_cache = unsafe {
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            ffi::cudaMalloc(&mut ptr, cache_elements * std::mem::size_of::<f32>());
            ptr as *mut f32
        };
        let sin_cache = unsafe {
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            ffi::cudaMalloc(&mut ptr, cache_elements * std::mem::size_of::<f32>());
            ptr as *mut f32
        };

        unsafe {
            ffi::precompute_partial_rope_cache_fp32_launch(
                cos_cache,
                sin_cache,
                q_seq as i32,
                rotary_dim as i32,
                theta,
                self.stream,
            );
        }

        let q_in_ptr = self.buffer_ptr(q_in_buffer)? as *const f32;
        let k_in_ptr = self.buffer_ptr(k_in_buffer)? as *const f32;
        let q_out_ptr = self.buffer_ptr(q_out_buffer)? as *mut f32;
        let k_out_ptr = self.buffer_ptr(k_out_buffer)? as *mut f32;

        unsafe {
            ffi::launch_partial_rope_fp32(
                q_in_ptr,
                q_out_ptr,
                cos_cache,
                sin_cache,
                q_batch as i32,
                q_seq as i32,
                num_q_heads as i32,
                head_dim as i32,
                rotary_dim as i32,
                self.stream,
            );

            ffi::launch_partial_rope_fp32(
                k_in_ptr,
                k_out_ptr,
                cos_cache,
                sin_cache,
                k_batch as i32,
                k_seq as i32,
                num_kv_heads as i32,
                head_dim as i32,
                rotary_dim as i32,
                self.stream,
            );

            ffi::cudaFree(cos_cache as *mut std::ffi::c_void);
            ffi::cudaFree(sin_cache as *mut std::ffi::c_void);
        }
        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_alibi_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        num_heads: usize,
        max_seq_len: usize,
    ) -> RullurResult<()> {
        let out_buffer = buffers[&op.outputs[0]];
        let out_shape = self.buffer_shape(out_buffer)?;

        if out_shape.dtype != DataType::F32 {
            return Err(RullurError::UnsupportedOp(
                "CUDA native ALiBi currently supports F32 only".to_string(),
            ));
        }

        let expected_elements = num_heads * max_seq_len * max_seq_len;
        if out_shape.num_elements() != expected_elements {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA ALiBi output size mismatch: expected {} (num_heads {} x seq_len {} x seq_len {}), got {}",
                expected_elements,
                num_heads,
                max_seq_len,
                max_seq_len,
                out_shape.num_elements()
            )));
        }

        // Precompute slopes on GPU
        let slopes = unsafe {
            let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();
            ffi::cudaMalloc(&mut ptr, num_heads * std::mem::size_of::<f32>());
            ptr as *mut f32
        };

        unsafe {
            ffi::launch_alibi_precompute_slopes_fp32(slopes, num_heads as i32, self.stream);
        }

        let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;

        unsafe {
            ffi::launch_alibi_bias_fp32(
                out_ptr,
                slopes,
                num_heads as i32,
                max_seq_len as i32,
                self.stream,
            );
            ffi::cudaFree(slopes as *mut std::ffi::c_void);
        }
        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_moe_routing_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        num_experts: usize,
        top_k: usize,
    ) -> RullurResult<()> {
        let gate_buffer = buffers[&op.inputs[0]];
        let idx_buffer = buffers[&op.outputs[0]];
        let weight_buffer = buffers[&op.outputs[1]];

        let gate_shape = self.buffer_shape(gate_buffer)?;
        let idx_shape = self.buffer_shape(idx_buffer)?;
        let weight_shape = self.buffer_shape(weight_buffer)?;

        if gate_shape.dtype != DataType::F32 {
            return Err(RullurError::UnsupportedOp(
                "CUDA native MoE routing currently supports F32 only".to_string(),
            ));
        }

        let (num_tokens, gate_experts) = flatten_to_matrix_dims(&gate_shape)?;
        if gate_experts != num_experts {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA MoE routing gate shape mismatch: expected num_experts={}, got {}",
                num_experts, gate_experts
            )));
        }

        if idx_shape.num_elements() != num_tokens * top_k {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA MoE routing indices shape mismatch: expected {}, got {:?}",
                num_tokens * top_k,
                idx_shape.dims
            )));
        }

        if weight_shape.num_elements() != num_tokens * top_k {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA MoE routing weights shape mismatch: expected {}, got {:?}",
                num_tokens * top_k,
                weight_shape.dims
            )));
        }

        let gate_ptr = self.buffer_ptr(gate_buffer)? as *const f32;
        let idx_ptr = self.buffer_ptr(idx_buffer)? as *mut i32;
        let weight_ptr = self.buffer_ptr(weight_buffer)? as *mut f32;

        unsafe {
            ffi::launch_moe_routing_fp32(
                gate_ptr,
                idx_ptr,
                weight_ptr,
                num_tokens as i32,
                num_experts as i32,
                top_k as i32,
                self.stream,
            );
        }
        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_moe_combine_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        num_experts: usize,
        top_k: usize,
    ) -> RullurResult<()> {
        let outputs_buffer = buffers[&op.inputs[0]];
        let weights_buffer = buffers[&op.inputs[1]];
        let out_buffer = buffers[&op.outputs[0]];

        let outputs_shape = self.buffer_shape(outputs_buffer)?;
        let weights_shape = self.buffer_shape(weights_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        if outputs_shape.dtype != DataType::F32 || weights_shape.dtype != DataType::F32 {
            return Err(RullurError::UnsupportedOp(
                "CUDA native MoE combine currently supports F32 only".to_string(),
            ));
        }

        let outputs_elements = outputs_shape.num_elements();
        let weights_elements = weights_shape.num_elements();
        let out_elements = out_shape.num_elements();

        if outputs_elements % top_k != 0 {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA MoE combine outputs shape not divisible by top_k: {} % {} != 0",
                outputs_elements, top_k
            )));
        }

        let hidden_size = outputs_elements / top_k;
        let num_tokens = weights_elements / top_k;

        if out_elements != num_tokens * hidden_size {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA MoE combine output shape mismatch: expected {} ({} x {}), got {}",
                num_tokens * hidden_size,
                num_tokens,
                hidden_size,
                out_elements
            )));
        }

        let outputs_ptr = self.buffer_ptr(outputs_buffer)? as *const f32;
        let weights_ptr = self.buffer_ptr(weights_buffer)? as *const f32;
        let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;

        unsafe {
            ffi::launch_moe_combine_fp32(
                outputs_ptr,
                weights_ptr,
                out_ptr,
                num_tokens as i32,
                top_k as i32,
                hidden_size as i32,
                self.stream,
            );
        }
        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_deepseek_moe_routing_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        num_experts: usize,
        top_k: usize,
    ) -> RullurResult<()> {
        let gate_buffer = buffers[&op.inputs[0]];
        let idx_buffer = buffers[&op.outputs[0]];
        let weight_buffer = buffers[&op.outputs[1]];

        let gate_shape = self.buffer_shape(gate_buffer)?;
        let idx_shape = self.buffer_shape(idx_buffer)?;
        let weight_shape = self.buffer_shape(weight_buffer)?;

        if gate_shape.dtype != DataType::F32 {
            return Err(RullurError::UnsupportedOp(
                "CUDA native DeepSeek MoE routing currently supports F32 only".to_string(),
            ));
        }

        let (num_tokens, gate_experts) = flatten_to_matrix_dims(&gate_shape)?;
        if gate_experts != num_experts {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA DeepSeek MoE routing gate shape mismatch: expected num_experts={}, got {}",
                num_experts, gate_experts
            )));
        }

        if idx_shape.num_elements() != num_tokens * top_k {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA DeepSeek MoE routing indices shape mismatch: expected {}, got {:?}",
                num_tokens * top_k,
                idx_shape.dims
            )));
        }

        if weight_shape.num_elements() != num_tokens * top_k {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA DeepSeek MoE routing weights shape mismatch: expected {}, got {:?}",
                num_tokens * top_k,
                weight_shape.dims
            )));
        }

        let gate_ptr = self.buffer_ptr(gate_buffer)? as *const f32;
        let idx_ptr = self.buffer_ptr(idx_buffer)? as *mut i32;
        let weight_ptr = self.buffer_ptr(weight_buffer)? as *mut f32;

        unsafe {
            ffi::launch_deepseek_moe_routing_fp32(
                gate_ptr,
                idx_ptr,
                weight_ptr,
                num_tokens as i32,
                num_experts as i32,
                top_k as i32,
                self.stream,
            );
        }
        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn copy_buffer_to_host(&self, buffer_id: BufferId) -> RullurResult<Vec<u8>> {
        let buffers = self.buffers.read();
        let record = buffers
            .get(&buffer_id)
            .ok_or_else(|| RullurError::Backend(format!("Unknown CUDA buffer {:?}", buffer_id)))?;

        let mut host = vec![0u8; record.shape.size_bytes()];
        record
            .buffer
            .copy_to_host(&mut host)
            .map_err(cuda_to_rullur_error)?;
        Ok(host)
    }

    fn copy_host_into_buffer(&self, buffer_id: BufferId, data: &[u8]) -> RullurResult<()> {
        let mut buffers = self.buffers.write();
        let record = buffers
            .get_mut(&buffer_id)
            .ok_or_else(|| RullurError::Backend(format!("Unknown CUDA buffer {:?}", buffer_id)))?;

        if data.len() != record.shape.size_bytes() {
            return Err(RullurError::Backend(format!(
                "Host copy size mismatch for {:?}: {} != {}",
                buffer_id,
                data.len(),
                record.shape.size_bytes()
            )));
        }

        record
            .buffer
            .copy_from_host(data)
            .map_err(cuda_to_rullur_error)
    }

    fn execute_via_cpu_bridge(
        &self,
        op: &dyn MicroOpTrait,
        buffers: &BufferMap,
    ) -> RullurResult<()> {
        self.ensure_cpu_bridge_warning();

        let cpu_backend = CpuBackend::new();
        let micro_op = op
            .as_any()
            .downcast_ref::<rullur_micro_ops::MicroOp>()
            .ok_or_else(|| RullurError::Backend("Failed to downcast MicroOp".to_string()))?;

        let mut tensor_ids = Vec::new();
        let mut seen = HashSet::new();
        for tensor_id in micro_op.inputs.iter().chain(micro_op.outputs.iter()) {
            if seen.insert(*tensor_id) {
                tensor_ids.push(*tensor_id);
            }
        }

        let mut cpu_buffer_map = BufferMap::new();

        for tensor_id in &tensor_ids {
            let gpu_buffer_id = *buffers.get(tensor_id).ok_or_else(|| {
                RullurError::Backend(format!("Missing GPU buffer for tensor {:?}", tensor_id))
            })?;

            let shape = {
                let registry = self.buffers.read();
                registry
                    .get(&gpu_buffer_id)
                    .ok_or_else(|| {
                        RullurError::Backend(format!("Unknown CUDA buffer {:?}", gpu_buffer_id))
                    })?
                    .shape
                    .clone()
            };

            let cpu_buffer_id = cpu_backend.allocate_buffer(&shape)?;
            let host = self.copy_buffer_to_host(gpu_buffer_id)?;
            cpu_backend.copy_host_to_device(&host, cpu_buffer_id)?;
            cpu_buffer_map.insert(*tensor_id, cpu_buffer_id);
        }

        cpu_backend.execute_micro_op(op, &cpu_buffer_map)?;

        for tensor_id in &micro_op.outputs {
            let cpu_buffer_id = *cpu_buffer_map.get(tensor_id).ok_or_else(|| {
                RullurError::Backend(format!(
                    "Missing CPU output buffer for tensor {:?}",
                    tensor_id
                ))
            })?;
            let gpu_buffer_id = *buffers.get(tensor_id).ok_or_else(|| {
                RullurError::Backend(format!(
                    "Missing GPU output buffer for tensor {:?}",
                    tensor_id
                ))
            })?;

            let shape = {
                let registry = self.buffers.read();
                registry
                    .get(&gpu_buffer_id)
                    .ok_or_else(|| {
                        RullurError::Backend(format!("Unknown CUDA buffer {:?}", gpu_buffer_id))
                    })?
                    .shape
                    .clone()
            };

            let mut host = vec![0u8; shape.size_bytes()];
            cpu_backend.copy_device_to_host(cpu_buffer_id, &mut host)?;
            self.copy_host_into_buffer(gpu_buffer_id, &host)?;
        }

        Ok(())
    }

    fn execute_awq_gemm_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        m: usize,
        n: usize,
        k: usize,
        bits: u8,
        group_size: usize,
    ) -> RullurResult<()> {
        if bits != 4 {
            return Err(RullurError::UnsupportedOp(
                "CUDA AWQ GEMM native only supports INT4 currently".to_string(),
            ));
        }

        let input_buffer = buffers[&op.inputs[0]];
        let qweight_buffer = buffers[&op.inputs[1]];
        let scales_buffer = buffers[&op.inputs[2]];
        let out_buffer = buffers[&op.outputs[0]];

        let input_ptr = self.buffer_ptr(input_buffer)? as *const f32;
        let qweight_ptr = self.buffer_ptr(qweight_buffer)? as *const u8;
        let scales_ptr = self.buffer_ptr(scales_buffer)? as *const f32;
        let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;

        let zeros_ptr = if op.inputs.len() > 3 {
            self.buffer_ptr(buffers[&op.inputs[3]])? as *const f32
        } else {
            std::ptr::null()
        };

        unsafe {
            awq::awq_gemm_int4_cuda(
                input_ptr,
                qweight_ptr,
                scales_ptr,
                zeros_ptr,
                out_ptr,
                m as i32,
                n as i32,
                k as i32,
                group_size as i32,
                true, // use_tiled
                self.stream as *mut std::ffi::c_void,
            );
        }

        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_gptq_gemm_int4_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        in_features: usize,
        out_features: usize,
        group_size: usize,
        symmetric: bool,
    ) -> RullurResult<()> {
        let input_buffer = buffers[&op.inputs[0]];
        let qweight_buffer = buffers[&op.inputs[1]];
        let scales_buffer = buffers[&op.inputs[2]];
        let out_buffer = buffers[&op.outputs[0]];

        let input_ptr = self.buffer_ptr(input_buffer)? as *const f32;
        let qweight_ptr = self.buffer_ptr(qweight_buffer)? as *const u8;
        let scales_ptr = self.buffer_ptr(scales_buffer)? as *const f32;
        let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;

        let zeros_ptr = if op.inputs.len() > 3 {
            self.buffer_ptr(buffers[&op.inputs[3]])? as *const f32
        } else {
            std::ptr::null()
        };

        let input_shape = self.buffer_shape(input_buffer)?;
        let batch_size = input_shape.num_elements() / in_features;

        unsafe {
            gptq_kernels::launch_gptq_gemm_int4(
                out_ptr,
                input_ptr,
                qweight_ptr,
                scales_ptr,
                zeros_ptr,
                batch_size as std::os::raw::c_int,
                in_features as std::os::raw::c_int,
                out_features as std::os::raw::c_int,
                group_size as std::os::raw::c_int,
                symmetric,
                self.stream as *mut std::ffi::c_void,
            );
        }

        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_bf16_flash_attention_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        causal: bool,
        num_kv_heads: usize,
    ) -> RullurResult<()> {
        if self.sm_version() < 80 {
            return Err(RullurError::UnsupportedOp(
                "CUDA BF16 FlashAttention requires compute capability 8.0+ (Ampere)".to_string(),
            ));
        }

        if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA BF16 FlashAttention requires num_heads divisible by num_kv_heads: {} vs {}",
                num_heads, num_kv_heads
            )));
        }

        let q_buffer = buffers[&op.inputs[0]];
        let k_buffer = buffers[&op.inputs[1]];
        let v_buffer = buffers[&op.inputs[2]];
        let out_buffer = buffers[&op.outputs[0]];

        let q_shape = self.buffer_shape(q_buffer)?;
        let k_shape = self.buffer_shape(k_buffer)?;
        let v_shape = self.buffer_shape(v_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        if q_shape.dtype != DataType::BF16
            || k_shape.dtype != DataType::BF16
            || v_shape.dtype != DataType::BF16
            || out_shape.dtype != DataType::BF16
        {
            return Err(RullurError::UnsupportedOp(
                "CUDA native BF16 FlashAttention currently supports BF16 only".to_string(),
            ));
        }

        if q_shape.dims != out_shape.dims || k_shape.dims != v_shape.dims {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA BF16 FlashAttention requires matching q/out and k/v shapes: q={:?}, out={:?}, k={:?}, v={:?}",
                q_shape.dims, out_shape.dims, k_shape.dims, v_shape.dims
            )));
        }

        let (q_batch, q_seq_len, q_hidden) = tensor_batch_seq_hidden(&q_shape)?;
        let (k_batch, kv_seq_len, k_hidden) = tensor_batch_seq_hidden(&k_shape)?;
        let (v_batch, v_seq_len, v_hidden) = tensor_batch_seq_hidden(&v_shape)?;
        let (out_batch, out_seq_len, out_hidden) = tensor_batch_seq_hidden(&out_shape)?;

        if q_batch != k_batch || q_batch != v_batch || q_batch != out_batch {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA BF16 FlashAttention batch mismatch: q={:?}, k={:?}, v={:?}, out={:?}",
                q_shape.dims, k_shape.dims, v_shape.dims, out_shape.dims
            )));
        }

        if kv_seq_len != v_seq_len || q_seq_len != out_seq_len {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA BF16 FlashAttention sequence mismatch: q_seq={}, out_seq={}, kv_seq={}, v_seq={}",
                q_seq_len, out_seq_len, kv_seq_len, v_seq_len
            )));
        }

        if q_hidden != num_heads * head_dim || out_hidden != num_heads * head_dim {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA BF16 FlashAttention Q/output hidden mismatch: q_hidden={}, out_hidden={}, expected {}",
                q_hidden,
                out_hidden,
                num_heads * head_dim
            )));
        }

        if k_hidden != num_kv_heads * head_dim || v_hidden != num_kv_heads * head_dim {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA BF16 FlashAttention K/V hidden mismatch: k_hidden={}, v_hidden={}, expected {}",
                k_hidden,
                v_hidden,
                num_kv_heads * head_dim
            )));
        }

        if seq_len != kv_seq_len {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA BF16 FlashAttention expected op seq_len {} to match K/V seq_len {}",
                seq_len, kv_seq_len
            )));
        }

        let q_ptr = self.buffer_ptr(q_buffer)? as *const std::ffi::c_void;
        let k_ptr = self.buffer_ptr(k_buffer)? as *const std::ffi::c_void;
        let v_ptr = self.buffer_ptr(v_buffer)? as *const std::ffi::c_void;
        let out_ptr = self.buffer_ptr(out_buffer)? as *mut std::ffi::c_void;

        unsafe {
            ffi::launch_bf16_flash_attention(
                q_ptr,
                k_ptr,
                v_ptr,
                out_ptr,
                q_batch as i32,
                q_seq_len as i32,
                kv_seq_len as i32,
                num_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                causal,
                self.stream,
            );
        }

        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_fp8_flash_attention_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        causal: bool,
        num_kv_heads: usize,
    ) -> RullurResult<()> {
        if self.sm_version() < 90 {
            return Err(RullurError::UnsupportedOp(
                "CUDA FP8 FlashAttention requires compute capability 9.0+ (Hopper)".to_string(),
            ));
        }

        if num_heads == 0 || num_kv_heads == 0 || num_heads % num_kv_heads != 0 {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FP8 FlashAttention requires num_heads divisible by num_kv_heads: {} vs {}",
                num_heads, num_kv_heads
            )));
        }

        let q_buffer = buffers[&op.inputs[0]];
        let k_buffer = buffers[&op.inputs[1]];
        let v_buffer = buffers[&op.inputs[2]];
        let out_buffer = buffers[&op.outputs[0]];

        let q_shape = self.buffer_shape(q_buffer)?;
        let k_shape = self.buffer_shape(k_buffer)?;
        let v_shape = self.buffer_shape(v_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        let valid_fp8 = |dt: DataType| matches!(dt, DataType::FP8E4M3 | DataType::FP8E5M2);
        if !valid_fp8(q_shape.dtype)
            || !valid_fp8(k_shape.dtype)
            || !valid_fp8(v_shape.dtype)
            || out_shape.dtype != DataType::F32
        {
            return Err(RullurError::UnsupportedOp(
                "CUDA native FP8 FlashAttention currently supports FP8 inputs and F32 output only"
                    .to_string(),
            ));
        }

        if q_shape.dims != out_shape.dims || k_shape.dims != v_shape.dims {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FP8 FlashAttention requires matching q/out and k/v shapes: q={:?}, out={:?}, k={:?}, v={:?}",
                q_shape.dims, out_shape.dims, k_shape.dims, v_shape.dims
            )));
        }

        let (q_batch, q_seq_len, q_hidden) = tensor_batch_seq_hidden(&q_shape)?;
        let (k_batch, kv_seq_len, k_hidden) = tensor_batch_seq_hidden(&k_shape)?;
        let (v_batch, v_seq_len, v_hidden) = tensor_batch_seq_hidden(&v_shape)?;
        let (out_batch, out_seq_len, out_hidden) = tensor_batch_seq_hidden(&out_shape)?;

        if q_batch != k_batch || q_batch != v_batch || q_batch != out_batch {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FP8 FlashAttention batch mismatch: q={:?}, k={:?}, v={:?}, out={:?}",
                q_shape.dims, k_shape.dims, v_shape.dims, out_shape.dims
            )));
        }

        if kv_seq_len != v_seq_len || q_seq_len != out_seq_len {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FP8 FlashAttention sequence mismatch: q_seq={}, out_seq={}, kv_seq={}, v_seq={}",
                q_seq_len, out_seq_len, kv_seq_len, v_seq_len
            )));
        }

        if q_hidden != num_heads * head_dim || out_hidden != num_heads * head_dim {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FP8 FlashAttention Q/output hidden mismatch: q_hidden={}, out_hidden={}, expected {}",
                q_hidden,
                out_hidden,
                num_heads * head_dim
            )));
        }

        if k_hidden != num_kv_heads * head_dim || v_hidden != num_kv_heads * head_dim {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FP8 FlashAttention K/V hidden mismatch: k_hidden={}, v_hidden={}, expected {}",
                k_hidden,
                v_hidden,
                num_kv_heads * head_dim
            )));
        }

        if seq_len != kv_seq_len {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FP8 FlashAttention expected op seq_len {} to match K/V seq_len {}",
                seq_len, kv_seq_len
            )));
        }

        let q_ptr = self.buffer_ptr(q_buffer)? as *const std::ffi::c_void;
        let k_ptr = self.buffer_ptr(k_buffer)? as *const std::ffi::c_void;
        let v_ptr = self.buffer_ptr(v_buffer)? as *const std::ffi::c_void;
        let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;

        unsafe {
            ffi::launch_fp8_flash_attention(
                q_ptr,
                k_ptr,
                v_ptr,
                out_ptr,
                q_batch as i32,
                q_seq_len as i32,
                kv_seq_len as i32,
                num_heads as i32,
                num_kv_heads as i32,
                head_dim as i32,
                causal,
                self.stream,
            );
        }

        check_cuda_error().map_err(cuda_to_rullur_error)
    }

    fn execute_fp8_gemm_native(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
        trans_a: bool,
        trans_b: bool,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
        is_e4m3: bool,
    ) -> RullurResult<()> {
        if self.sm_version() < 90 {
            return Err(RullurError::UnsupportedOp(
                "CUDA FP8 GEMM requires compute capability 9.0+ (Hopper)".to_string(),
            ));
        }

        let a_buffer = buffers[&op.inputs[0]];
        let b_buffer = buffers[&op.inputs[1]];
        let out_buffer = buffers[&op.outputs[0]];

        let a_shape = self.buffer_shape(a_buffer)?;
        let b_shape = self.buffer_shape(b_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        let expected_fp8_dtype = if is_e4m3 {
            DataType::FP8E4M3
        } else {
            DataType::FP8E5M2
        };
        if a_shape.dtype != expected_fp8_dtype || b_shape.dtype != expected_fp8_dtype {
            return Err(RullurError::UnsupportedOp(format!(
                "CUDA FP8 GEMM dtype mismatch: expected A={:?}, B={:?}, got A={:?}, B={:?}",
                expected_fp8_dtype, expected_fp8_dtype, a_shape.dtype, b_shape.dtype
            )));
        }

        if out_shape.dtype != DataType::F32 {
            return Err(RullurError::UnsupportedOp(
                "CUDA FP8 GEMM currently supports F32 output only".to_string(),
            ));
        }

        let a_ptr = self.buffer_ptr(a_buffer)? as *const std::ffi::c_void;
        let b_ptr = self.buffer_ptr(b_buffer)? as *const std::ffi::c_void;
        let out_ptr = self.buffer_ptr(out_buffer)? as *mut std::ffi::c_void;

        let a_type = if is_e4m3 {
            ffi::CUDA_R_8F_E4M3
        } else {
            ffi::CUDA_R_8F_E5M2
        };
        let b_type = a_type;
        let c_type = ffi::CUDA_R_32F;

        let mut cublaslt_handle: ffi::CublasLtHandleT = std::ptr::null_mut();
        unsafe {
            let result = ffi::cublasLtCreate(&mut cublaslt_handle);
            if result != ffi::CUBLAS_STATUS_SUCCESS {
                return Err(RullurError::Cuda(
                    "Failed to create cuBLAS-Lt handle".to_string(),
                ));
            }
        }

        let status = unsafe {
            ffi::fp8_gemm_cublaslt(
                cublaslt_handle,
                trans_a,
                trans_b,
                m as i32,
                n as i32,
                k as i32,
                alpha,
                a_ptr,
                a_type,
                b_ptr,
                b_type,
                beta,
                out_ptr,
                c_type,
                self.stream,
            )
        };

        unsafe {
            ffi::cublasLtDestroy(cublaslt_handle);
        }

        if status != ffi::CUBLAS_STATUS_SUCCESS {
            return Err(RullurError::Cuda(format!(
                "fp8_gemm_cublaslt failed with status {}",
                status
            )));
        }

        check_cuda_error().map_err(cuda_to_rullur_error)
    }
}

#[cfg(feature = "cuda")]
impl Backend for CudaBackend {
    fn as_any(&self) -> &dyn std::any::Any {
        self
    }

    fn execute_micro_op(&self, op: &dyn MicroOpTrait, buffers: &BufferMap) -> RullurResult<()> {
        let micro_op = op
            .as_any()
            .downcast_ref::<MicroOp>()
            .ok_or_else(|| RullurError::Backend("Failed to downcast MicroOp".to_string()))?;

        if self.execute_micro_op_native(micro_op, buffers)? {
            return Ok(());
        }

        self.record_fallback(micro_op_type_name(&micro_op.op_type));
        self.execute_via_cpu_bridge(op, buffers)
    }

    fn allocate_buffer(&self, shape: &TensorShape) -> RullurResult<BufferId> {
        let buffer_id = BufferId(self.next_buffer_id.fetch_add(1, Ordering::Relaxed));
        let size = shape.size_bytes();

        let buffer = if buffer_pool_enabled() {
            // Pool path: reuse a freed same-size buffer (no cudaMalloc, no
            // zeroing). Activations are always overwritten before read, so the
            // stale contents are harmless; persistent buffers (4D KV cache) are
            // 4D-shaped and never hit a resize arm, so they allocate fresh +
            // zeroed here on their one-time init (pool miss on first alloc).
            let mut pool = self.free_pool.write();
            if let Some(buf) = pool.get_mut(&size).and_then(|v| v.pop()) {
                drop(pool);
                buf
            } else {
                drop(pool);
                let mut b = CudaBuffer::<u8>::new(size).map_err(cuda_to_rullur_error)?;
                let zeros = vec![0u8; size];
                b.copy_from_host(&zeros).map_err(cuda_to_rullur_error)?;
                b
            }
        } else {
            // Default path (byte-identical to HEAD): fresh cudaMalloc + zero.
            let mut b = CudaBuffer::<u8>::new(size).map_err(cuda_to_rullur_error)?;
            let zeros = vec![0u8; size];
            b.copy_from_host(&zeros).map_err(cuda_to_rullur_error)?;
            b
        };

        self.buffers.write().insert(
            buffer_id,
            DeviceBufferRecord {
                buffer,
                shape: shape.clone(),
            },
        );

        Ok(buffer_id)
    }

    fn free_buffer(&self, buffer_id: BufferId) -> RullurResult<()> {
        let record = self
            .buffers
            .write()
            .remove(&buffer_id)
            .ok_or_else(|| RullurError::Backend(format!("Unknown CUDA buffer {:?}", buffer_id)))?;
        if buffer_pool_enabled() {
            // Return the device buffer to the free-list instead of cudaFree-ing
            // it; a subsequent same-size allocate will reuse it.
            let size = record.buffer.len();
            self.free_pool
                .write()
                .entry(size)
                .or_default()
                .push(record.buffer);
        }
        // else: `record` drops -> `CudaBuffer::drop` -> cudaFree (default path).
        Ok(())
    }

    fn synchronize(&self) -> RullurResult<()> {
        unsafe {
            let result = ffi::cudaStreamSynchronize(self.stream);
            if result != ffi::CUDA_SUCCESS {
                return Err(RullurError::Cuda(
                    "CUDA stream synchronization failed".to_string(),
                ));
            }
        }
        Ok(())
    }

    fn copy_buffer(&self, src: BufferId, dst: BufferId, size: usize) -> RullurResult<()> {
        let mut buffers = self.buffers.write();
        let src_ptr = {
            let src_record = buffers.get(&src).ok_or_else(|| {
                RullurError::Backend(format!("Unknown source CUDA buffer {:?}", src))
            })?;
            if size > src_record.shape.size_bytes() {
                return Err(RullurError::Backend(format!(
                    "Copy size {} exceeds source buffer size {}",
                    size,
                    src_record.shape.size_bytes()
                )));
            }
            src_record.buffer.as_ptr()
        };

        let dst_ptr = {
            let dst_record = buffers.get_mut(&dst).ok_or_else(|| {
                RullurError::Backend(format!("Unknown destination CUDA buffer {:?}", dst))
            })?;
            if size > dst_record.shape.size_bytes() {
                return Err(RullurError::Backend(format!(
                    "Copy size {} exceeds destination buffer size {}",
                    size,
                    dst_record.shape.size_bytes()
                )));
            }
            dst_record.buffer.as_mut_ptr()
        };

        unsafe {
            let result = ffi::cudaMemcpy(
                dst_ptr.cast(),
                src_ptr.cast(),
                size,
                ffi::CUDA_MEMCPY_DEVICE_TO_DEVICE,
            );
            if result != ffi::CUDA_SUCCESS {
                return Err(RullurError::Cuda(
                    "CUDA device-to-device copy failed".to_string(),
                ));
            }
        }

        Ok(())
    }

    fn copy_host_to_device(&self, src: &[u8], dst: BufferId) -> RullurResult<()> {
        self.copy_host_into_buffer(dst, src)
    }

    fn copy_device_to_host(&self, src: BufferId, dst: &mut [u8]) -> RullurResult<()> {
        let buffers = self.buffers.read();
        let record = buffers
            .get(&src)
            .ok_or_else(|| RullurError::Backend(format!("Unknown CUDA buffer {:?}", src)))?;

        if dst.len() < record.shape.size_bytes() {
            return Err(RullurError::Backend(format!(
                "Destination buffer too small: {} < {}",
                dst.len(),
                record.shape.size_bytes()
            )));
        }

        record
            .buffer
            .copy_to_host(&mut dst[..record.shape.size_bytes()])
            .map_err(cuda_to_rullur_error)
    }

    fn backend_type(&self) -> BackendType {
        self.backend_type
    }

    fn total_memory(&self) -> usize {
        self.total_memory_bytes
    }

    fn free_memory(&self) -> usize {
        self.total_memory_bytes
            .saturating_sub(self.allocated_bytes())
    }

    fn init_kv_cache(
        &self,
        num_layers: usize,
        batch_size: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        dtype: rullur_core::DataType,
    ) -> RullurResult<()> {
        self.create_kv_cache(num_layers, batch_size, max_seq_len, num_kv_heads, head_dim, dtype)
            .map_err(|e| RullurError::Backend(format!("Failed to create CUDA KV cache: {}", e)))
    }

    fn begin_forward_pass(&self) -> RullurResult<()> {
        self.attn_layer_counter.store(0, Ordering::SeqCst);
        Ok(())
    }

    fn reset_request_state(&self, request_id: u64) -> RullurResult<()> {
        let mut slots = self.kv_cache_slots.write();
        if !slots.contains_key(&request_id) {
            let mut free = self.kv_cache_free_slots.lock();
            if let Some(batch_idx) = free.pop() {
                slots.insert(request_id, batch_idx);
            } else {
                let max_slots = self
                    .kv_cache
                    .read()
                    .as_ref()
                    .map(|c| c.batch_size)
                    .unwrap_or(0);
                return Err(RullurError::Backend(format!(
                    "CUDA KV cache out of slots: request_id={} (max_slots={}). \
                     All slots are occupied by other active requests; \
                     continuous batching requires releasing completed requests.",
                    request_id, max_slots
                )));
            }
        }
        // Set the explicit per-call active batch index (D011 step 2b). This
        // replaces the former `current_request_id: Mutex<Option<u64>>` global
        // + `current_batch_idx()` request-id→slot lookup. With gpu_max_batch=1
        // (the default) `forward()` resets exactly one request, so this sets
        // the same single slot as before — identical behavior to HEAD.
        let batch_idx = slots[&request_id];
        self.active_batch_idx.store(batch_idx, Ordering::SeqCst);
        Ok(())
    }

    fn set_decode_batch_state(
        &self,
        seq_lens: &[usize],
        request_ids: &[u64],
    ) -> RullurResult<()> {
        // Batch=1 keeps the verified scalar path (single `active_batch_idx` +
        // scalar start_pos) byte-identical to HEAD — clear any stale per-request
        // arrays so the attention/RoPE dispatches' `staged.len() >= q_batch`
        // gates fall through to the scalar path. Only batch>1 (raised
        // `gpu_max_batch`) stages and exercises the per-request launch loop.
        if request_ids.len() <= 1 {
            self.decode_batch_slots.write().clear();
            self.decode_start_positions.write().clear();
            return Ok(());
        }
        // Map each Q-row's request_id to its KV cache slot (populated by the
        // `reset_request_state` loop in `forward()`/`forward_decode()`). Build
        // Q-row-ordered arrays the attention/RoPE dispatches consume.
        let slots = self.kv_cache_slots.read();
        let mut batch_slots = Vec::with_capacity(request_ids.len());
        for rid in request_ids {
            let slot = slots.get(rid).copied().ok_or_else(|| {
                RullurError::Backend(format!(
                    "set_decode_batch_state: request_id={} not in KV slot map \
                     (was reset_request_state called for it?)",
                    rid
                ))
            })?;
            batch_slots.push(slot);
        }
        let start_positions: Vec<usize> =
            seq_lens.iter().map(|&s| s.saturating_sub(1)).collect();
        if batch_slots.len() != start_positions.len() {
            return Err(RullurError::Backend(format!(
                "set_decode_batch_state: len mismatch ({} request_ids vs {} seq_lens)",
                batch_slots.len(),
                start_positions.len()
            )));
        }
        *self.decode_batch_slots.write() = batch_slots;
        *self.decode_start_positions.write() = start_positions;
        Ok(())
    }

    fn release_request_state(&self, request_id: u64) -> RullurResult<()> {
        let mut slots = self.kv_cache_slots.write();
        if let Some(batch_idx) = slots.remove(&request_id) {
            // Clear the slot so the next request starts with zero cache state
            if let Some(ref mut cache) = *self.kv_cache.write() {
                cache.clear_batch(batch_idx);
            }
            self.kv_cache_free_slots.lock().push(batch_idx);
            // If the released slot was the active one, drop the active batch
            // idx back to the backward-compatible default (slot 0). With
            // gpu_max_batch=1 there is only ever one active slot, so this is
            // identical to HEAD's `current_request_id = None` path.
            if self.active_batch_idx.load(Ordering::SeqCst) == batch_idx {
                self.active_batch_idx.store(0, Ordering::SeqCst);
            }
        }
        Ok(())
    }

    fn fallback_counts(&self) -> std::collections::HashMap<String, u64> {
        // Delegates to the inherent method (`pub fn fallback_counts`) so the
        // production gate observer (/metrics, /health/ready, per-request log)
        // sees the same counters the bridge increments.
        Self::fallback_counts(self)
    }

    fn clear_graph_cache(&self) {
        // Captured CUDA graphs hold GPU memory pointers baked in at capture
        // time. When the executor resizes a buffer (free old, allocate new),
        // any cached graph that referenced the old buffer would replay
        // against freed memory. Drop the whole cache so the next
        // run_with_graph re-captures against the live buffer table.
        self.graph_cache.write().clear();
    }
}

#[cfg(feature = "cuda")]
impl Drop for CudaBackend {
    fn drop(&mut self) {
        if !self.cublas_handle.is_null() {
            unsafe {
                ffi::cublasDestroy_v2(self.cublas_handle);
            }
        }
        if !self.stream.is_null() {
            unsafe {
                ffi::cudaStreamDestroy(self.stream);
            }
        }
    }
}

#[cfg(feature = "cuda")]
unsafe impl Send for CudaBackend {}

#[cfg(feature = "cuda")]
unsafe impl Sync for CudaBackend {}

#[cfg(feature = "cuda")]
fn cuda_to_rullur_error(err: CudaError) -> RullurError {
    match err {
        CudaError::OutOfMemory => RullurError::OutOfMemory {
            needed: 0,
            available: 0,
        },
        other => RullurError::Cuda(other.to_string()),
    }
}

/// Whether the device-buffer free-list pool is enabled (`RULLUR_BUFFER_POOL=1`).
///
/// When enabled, `allocate_buffer` reuses a same-size buffer from `free_pool`
/// (no `cudaMalloc`, no zeroing H2D copy) and `free_buffer` returns the buffer
/// to the pool instead of `cudaFree`-ing it. This eliminates the per-step
/// grow/shrink cost `prepare_for_decode_batch` inflicts at batch>1 — the D026
/// host-path culprit. Default OFF; the default path is byte-identical
/// (fresh `cudaMalloc` + zero on every allocate, `cudaFree` on every free).
/// Env-read is cached in a `OnceLock` (read once per process). Mirrors the
/// `RULLUR_FUSED_QKV` / `RULLUR_PAGED_KV` env-gate precedent.
#[cfg(feature = "cuda")]
fn buffer_pool_enabled() -> bool {
    use std::sync::OnceLock;
    static FLAG: OnceLock<bool> = OnceLock::new();
    *FLAG.get_or_init(|| {
        std::env::var("RULLUR_BUFFER_POOL")
            .ok()
            .map(|v| v == "1")
            .unwrap_or(false)
    })
}

#[cfg(feature = "cuda")]
fn detect_backend_type() -> BackendType {
    let runtime_value = std::env::var("RULLUR_CUDA_BACKEND_TYPE")
        .ok()
        .or_else(|| std::env::var("CUDA_ARCH").ok())
        .unwrap_or_else(|| "cuda-ada".to_string())
        .to_ascii_lowercase();

    match runtime_value.as_str() {
        // sm_86 (RTX 3060/3070/3080/3090) is architecturally Ampere even though
        // its compute-cap minor version is 6 rather than 0. Classifying it as
        // CudaAda made `sm_version()` return 89, which lit up the "Ada+"
        // CUDA-graph-capture path on Ampere-consumer cards and hit a buffer-
        // resize crash in step_loop ("Host copy size mismatch: 56 != 4").
        "sm_80" | "sm80" | "sm_86" | "sm86" | "cuda-ampere" | "ampere"
        | "a100" | "a30" | "a40" | "rtx3060" | "rtx3070" | "rtx3080" | "rtx3090" => {
            BackendType::CudaAmpere
        }
        "sm_89" | "sm89" | "cuda-ada" | "ada" | "4090" | "l40s" => {
            BackendType::CudaAda
        }
        "sm_90" | "sm90" | "cuda-hopper" | "hopper" | "h100" | "h200" => BackendType::CudaHopper,
        "sm_100" | "sm100" | "cuda-blackwell" | "blackwell" | "b100" | "b200" => {
            BackendType::CudaBlackwell
        }
        _ => BackendType::CudaAda,
    }
}

#[cfg(feature = "cuda")]
fn detect_total_memory_bytes() -> usize {
    std::env::var("RULLUR_CUDA_TOTAL_MEMORY_BYTES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0)
}

#[cfg(feature = "cuda")]
fn flatten_to_matrix_dims(shape: &TensorShape) -> RullurResult<(usize, usize)> {
    match shape.dims.as_slice() {
        [cols] => Ok((1, *cols)),
        [rows, cols] => Ok((*rows, *cols)),
        [batch, seq, hidden] => Ok((batch * seq, *hidden)),
        dims => Err(RullurError::UnsupportedOp(format!(
            "Expected 1D, 2D, or 3D tensor shape for CUDA native op, got {:?}",
            dims
        ))),
    }
}

#[cfg(feature = "cuda")]
fn tensor_batch_seq_hidden(shape: &TensorShape) -> RullurResult<(usize, usize, usize)> {
    match shape.dims.as_slice() {
        [hidden] => Ok((1, 1, *hidden)),
        [seq, hidden] => Ok((1, *seq, *hidden)),
        [batch, seq, hidden] => Ok((*batch, *seq, *hidden)),
        dims => Err(RullurError::UnsupportedOp(format!(
            "Expected 1D, 2D, or 3D tensor shape for CUDA RmsNorm, got {:?}",
            dims
        ))),
    }
}

#[cfg(feature = "cuda")]
fn micro_op_type_name(op_type: &MicroOpType) -> &'static str {
    match op_type {
        MicroOpType::EmbeddingLookup { .. } => "EmbeddingLookup",
        MicroOpType::Gemm { .. } => "Gemm",
        MicroOpType::RmsNorm { .. } => "RmsNorm",
        MicroOpType::RmsNormWeighted { .. } => "RmsNormWeighted",
        MicroOpType::ElementwiseBinary { op: BinaryOp::Add } => "ElementwiseBinary(Add)",
        MicroOpType::ElementwiseBinary { op: BinaryOp::Mul } => "ElementwiseBinary(Mul)",
        MicroOpType::ElementwiseBinary { op: BinaryOp::Sub } => "ElementwiseBinary(Sub)",
        MicroOpType::ElementwiseBinary { op: BinaryOp::Div } => "ElementwiseBinary(Div)",
        MicroOpType::Swiglu => "Swiglu",
        MicroOpType::Geglu => "Geglu",
        MicroOpType::Silu => "Silu",
        MicroOpType::Gelu => "Gelu",
        MicroOpType::Relu => "Relu",
        MicroOpType::BiasAdd { .. } => "BiasAdd",
        MicroOpType::LayerNorm { .. } => "LayerNorm",
        MicroOpType::RoPE { .. } => "RoPE",
        MicroOpType::FlashAttention { .. } => "FlashAttention",
        MicroOpType::FusedRopeFlashAttention { .. } => "FusedRopeFlashAttention",
        MicroOpType::Attention { .. } => "Attention",
        MicroOpType::PagedAttentionV2 { .. } => "PagedAttentionV2",
        _ => "Other",
    }
}

/// Wrapper for CUDA stream pointer
#[cfg(feature = "cuda")]
pub struct CudaStreamWrapper(ffi::CudaStreamT);

#[cfg(feature = "cuda")]
impl CudaStreamWrapper {
    pub fn as_ptr(&self) -> *mut std::ffi::c_void {
        self.0 as *mut std::ffi::c_void
    }
}

/// CUDA device memory buffer
#[cfg(feature = "cuda")]
pub struct CudaBuffer<T> {
    ptr: *mut T,
    len: usize,
}

#[cfg(feature = "cuda")]
impl<T> CudaBuffer<T> {
    /// Allocate device memory
    pub fn new(len: usize) -> CudaResult<Self> {
        let size = len * std::mem::size_of::<T>();
        let mut ptr: *mut std::ffi::c_void = std::ptr::null_mut();

        unsafe {
            let result = ffi::cudaMalloc(&mut ptr, size);
            if result != ffi::CUDA_SUCCESS {
                return Err(CudaError::OutOfMemory);
            }
        }

        Ok(Self {
            ptr: ptr as *mut T,
            len,
        })
    }

    /// Copy from host to device
    pub fn copy_from_host(&mut self, src: &[T]) -> CudaResult<()> {
        if src.len() != self.len {
            return Err(CudaError::InvalidArgument(format!(
                "Source length {} doesn't match buffer length {}",
                src.len(),
                self.len
            )));
        }

        let size = self.len * std::mem::size_of::<T>();

        unsafe {
            let result = ffi::cudaMemcpy(
                self.ptr as *mut std::ffi::c_void,
                src.as_ptr() as *const std::ffi::c_void,
                size,
                ffi::CUDA_MEMCPY_HOST_TO_DEVICE,
            );

            if result != ffi::CUDA_SUCCESS {
                return Err(CudaError::Runtime("cudaMemcpy failed".to_string()));
            }
        }

        Ok(())
    }

    /// Copy from device to host
    pub fn copy_to_host(&self, dst: &mut [T]) -> CudaResult<()> {
        if dst.len() != self.len {
            return Err(CudaError::InvalidArgument(format!(
                "Destination length {} doesn't match buffer length {}",
                dst.len(),
                self.len
            )));
        }

        let size = self.len * std::mem::size_of::<T>();

        unsafe {
            let result = ffi::cudaMemcpy(
                dst.as_mut_ptr() as *mut std::ffi::c_void,
                self.ptr as *const std::ffi::c_void,
                size,
                ffi::CUDA_MEMCPY_DEVICE_TO_HOST,
            );

            if result != ffi::CUDA_SUCCESS {
                return Err(CudaError::Runtime("cudaMemcpy failed".to_string()));
            }
        }

        Ok(())
    }

    /// Get raw device pointer
    pub fn as_ptr(&self) -> *const T {
        self.ptr
    }

    pub fn as_raw_ptr(&self) -> *mut T {
        self.ptr
    }

    /// Get mutable raw device pointer
    pub fn as_mut_ptr(&mut self) -> *mut T {
        self.ptr
    }

    /// Get buffer length
    pub fn len(&self) -> usize {
        self.len
    }

    /// Check if buffer is empty
    pub fn is_empty(&self) -> bool {
        self.len == 0
    }
}

#[cfg(feature = "cuda")]
impl<T> Drop for CudaBuffer<T> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            unsafe {
                ffi::cudaFree(self.ptr as *mut std::ffi::c_void);
            }
        }
    }
}

#[cfg(feature = "cuda")]
unsafe impl<T> Send for CudaBuffer<T> {}
#[cfg(feature = "cuda")]
unsafe impl<T> Sync for CudaBuffer<T> {}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    #[test]
    #[ignore] // Only run when CUDA is available
    fn test_cuda_buffer_allocation() {
        let buffer: CudaBuffer<f32> = CudaBuffer::new(1024).expect("Failed to allocate");
        assert_eq!(buffer.len(), 1024);
        assert!(!buffer.is_empty());
    }

    #[test]
    #[ignore]
    fn test_cuda_buffer_copy() {
        let mut buffer: CudaBuffer<f32> = CudaBuffer::new(10).expect("Failed to allocate");

        let host_data = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0];
        buffer
            .copy_from_host(&host_data)
            .expect("Failed to copy to device");

        let mut result = vec![0.0; 10];
        buffer
            .copy_to_host(&mut result)
            .expect("Failed to copy from device");

        assert_eq!(host_data, result);
    }
}
