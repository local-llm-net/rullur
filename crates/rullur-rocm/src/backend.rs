//! ROCm/HIP Backend for Rullur
//!
//! Provides a `Backend` trait implementation for AMD GPUs via ROCm/HIP.
//! The structure mirrors `CudaBackend` to ease maintenance and feature parity.

#![allow(dead_code)]

use parking_lot::RwLock;
use rullur_core::{
    Backend, BackendType, BufferId, BufferMap, DataType, MicroOpTrait, Result as RullurResult,
    RullurError, TensorShape,
};
use rullur_cpu::CpuBackend;
use rullur_micro_ops::{BinaryOp, MicroOp, MicroOpType};
use std::collections::{HashMap, HashSet};
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};
use std::sync::Arc;

use crate::buffer::HipBuffer;
use crate::ffi;

/// ROCm backend error type
#[derive(thiserror::Error, Debug)]
pub enum RocmError {
    #[error("HIP runtime error: {0}")]
    Runtime(String),

    #[error("rocBLAS error: {0}")]
    Rocblas(String),

    #[error("Unsupported data type: {0}")]
    UnsupportedDataType(String),

    #[error("Invalid argument: {0}")]
    InvalidArgument(String),

    #[error("Memory allocation failed")]
    OutOfMemory,

    #[error("Kernel launch failed")]
    KernelLaunch,
}

pub type RocmResult<T> = Result<T, RocmError>;

/// Check last HIP error
#[cfg(feature = "rocm")]
pub fn check_hip_error() -> RocmResult<()> {
    unsafe {
        let error = ffi::hipGetLastError();
        if error != ffi::HipError::Success {
            let msg_ptr = ffi::hipGetErrorString(error);
            let msg = std::ffi::CStr::from_ptr(msg_ptr)
                .to_str()
                .unwrap_or("Unknown HIP error");
            return Err(RocmError::Runtime(msg.to_string()));
        }
    }
    Ok(())
}

/// ROCm backend for high-level memory management operations
#[cfg(feature = "rocm")]
pub struct RocmBackend {
    device_id: i32,
    stream: ffi::HipStream,
    rocblas_handle: ffi::RocblasHandle,
    buffers: RwLock<HashMap<BufferId, DeviceBufferRecord>>,
    next_buffer_id: AtomicU64,
    warned_cpu_bridge: AtomicBool,
    fallback_counts: RwLock<HashMap<String, u64>>,
    backend_type: BackendType,
    total_memory_bytes: usize,
}

#[cfg(feature = "rocm")]
struct DeviceBufferRecord {
    buffer: HipBuffer<u8>,
    shape: TensorShape,
}

#[cfg(feature = "rocm")]
impl RocmBackend {
    /// Create a new ROCm backend
    pub fn new(device_id: i32) -> RocmResult<Self> {
        let mut stream: ffi::HipStream = std::ptr::null_mut();
        unsafe {
            let result = ffi::hipStreamCreate(&mut stream);
            if result != ffi::HipError::Success {
                return Err(RocmError::Runtime(
                    "Failed to create HIP stream".to_string(),
                ));
            }
        }

        let mut rocblas_handle: ffi::RocblasHandle = std::ptr::null_mut();
        unsafe {
            let result = ffi::rocblas_create_handle(&mut rocblas_handle);
            if result != ffi::RocblasStatus::Success {
                ffi::hipStreamDestroy(stream);
                return Err(RocmError::Rocblas(
                    "Failed to create rocBLAS handle".to_string(),
                ));
            }

            let result = ffi::rocblas_set_stream(rocblas_handle, stream);
            if result != ffi::RocblasStatus::Success {
                ffi::rocblas_destroy_handle(rocblas_handle);
                ffi::hipStreamDestroy(stream);
                return Err(RocmError::Rocblas(
                    "Failed to bind rocBLAS handle to stream".to_string(),
                ));
            }
        }

        Ok(Self {
            device_id,
            stream,
            rocblas_handle,
            buffers: RwLock::new(HashMap::new()),
            next_buffer_id: AtomicU64::new(1),
            warned_cpu_bridge: AtomicBool::new(false),
            fallback_counts: RwLock::new(HashMap::new()),
            backend_type: detect_backend_type(),
            total_memory_bytes: detect_total_memory_bytes(),
        })
    }

    pub fn stream(&self) -> ffi::HipStream {
        self.stream
    }

    pub fn rocblas_handle(&self) -> ffi::RocblasHandle {
        self.rocblas_handle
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
                "warning: ROCm backend is using the temporary CPU execution bridge for micro-op execution; GPU buffers are real, but compute still falls back to the CPU reference path"
            );
        }
    }

    pub fn fallback_counts(&self) -> HashMap<String, u64> {
        self.fallback_counts.read().clone()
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
            .ok_or_else(|| RullurError::Backend(format!("Unknown ROCm buffer {:?}", buffer_id)))
    }

    fn buffer_ptr(&self, buffer_id: BufferId) -> RullurResult<*mut u8> {
        self.buffers
            .read()
            .get(&buffer_id)
            .map(|record| record.buffer.as_raw_ptr())
            .ok_or_else(|| RullurError::Backend(format!("Unknown ROCm buffer {:?}", buffer_id)))
    }

    fn copy_buffer_to_host(&self, buffer_id: BufferId) -> RullurResult<Vec<u8>> {
        let buffers = self.buffers.read();
        let record = buffers
            .get(&buffer_id)
            .ok_or_else(|| RullurError::Backend(format!("Unknown ROCm buffer {:?}", buffer_id)))?;

        let mut host = vec![0u8; record.shape.size_bytes()];
        record
            .buffer
            .copy_to_host(&mut host)
            .map_err(|e| RullurError::Backend(e.to_string()))?;
        Ok(host)
    }

    fn copy_host_into_buffer(&self, buffer_id: BufferId, data: &[u8]) -> RullurResult<()> {
        let mut buffers = self.buffers.write();
        let record = buffers
            .get_mut(&buffer_id)
            .ok_or_else(|| RullurError::Backend(format!("Unknown ROCm buffer {:?}", buffer_id)))?;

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
            .map_err(|e| RullurError::Backend(e.to_string()))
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
            .downcast_ref::<MicroOp>()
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
                        RullurError::Backend(format!("Unknown ROCm buffer {:?}", gpu_buffer_id))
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
                        RullurError::Backend(format!("Unknown ROCm buffer {:?}", gpu_buffer_id))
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
            MicroOpType::EmbeddingLookup {
                vocab_size,
                hidden_size,
            } => self
                .execute_embedding_lookup_native(op, buffers, vocab_size, hidden_size)
                .map(|_| true),
            MicroOpType::ElementwiseBinary { op: binary_op }
                if matches!(binary_op, BinaryOp::Add | BinaryOp::Mul) =>
            {
                self.execute_elementwise_binary_native(op, buffers, binary_op)
                    .map(|_| true)
            }
            MicroOpType::Swiglu => self.execute_swiglu_native(op, buffers).map(|_| true),
            _ => Ok(false),
        };

        match result {
            Err(RullurError::UnsupportedOp(_)) => Ok(false),
            other => other,
        }
    }

    // ------------------------------------------------------------------
    // Native kernel dispatch implementations
    // ------------------------------------------------------------------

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

        if a_shape.dtype != DataType::F32
            || b_shape.dtype != DataType::F32
            || out_shape.dtype != DataType::F32
        {
            return Err(RullurError::UnsupportedOp(
                "ROCm native Gemm currently supports F32 only".to_string(),
            ));
        }

        let a_ptr = self.buffer_ptr(a_buffer)? as *const f32;
        let b_ptr = self.buffer_ptr(b_buffer)? as *const f32;
        let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;

        let rocblas_trans_a = if trans_b {
            ffi::RocblasOperation::Transpose
        } else {
            ffi::RocblasOperation::None
        };
        let rocblas_trans_b = if trans_a {
            ffi::RocblasOperation::Transpose
        } else {
            ffi::RocblasOperation::None
        };
        let lda = if trans_b { k as i32 } else { n as i32 };
        let ldb = if trans_a { m as i32 } else { k as i32 };
        let ldc = n as i32;

        unsafe {
            let result = ffi::rocblas_sgemm(
                self.rocblas_handle,
                rocblas_trans_a,
                rocblas_trans_b,
                n as i32,
                m as i32,
                k as i32,
                &alpha,
                b_ptr,
                lda,
                a_ptr,
                ldb,
                &beta,
                out_ptr,
                ldc,
            );

            if result != ffi::RocblasStatus::Success {
                return Err(RullurError::Backend(format!(
                    "rocBLAS sgemm failed: {:?}",
                    result
                )));
            }
        }

        check_hip_error().map_err(|e| RullurError::Backend(e.to_string()))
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
                "ROCm native RmsNorm currently supports F32 only".to_string(),
            ));
        }

        if input_shape.dims != out_shape.dims {
            return Err(RullurError::UnsupportedOp(format!(
                "ROCm RmsNorm requires matching input/output shapes: input={:?}, out={:?}",
                input_shape.dims, out_shape.dims
            )));
        }

        let (batch_size, seq_len, inferred_hidden) = tensor_batch_seq_hidden(&input_shape)?;
        if inferred_hidden != hidden_size {
            return Err(RullurError::UnsupportedOp(format!(
                "ROCm RmsNorm hidden size mismatch: op={}, tensor={} for shape {:?}",
                hidden_size, inferred_hidden, input_shape.dims
            )));
        }

        let input_ptr = self.buffer_ptr(input_buffer)? as *const f32;
        let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;

        unsafe {
            ffi::launch_rmsnorm_unweighted_fp32(
                input_ptr,
                out_ptr,
                (batch_size * seq_len) as i32,
                hidden_size as i32,
                eps,
                self.stream,
            );
        }

        check_hip_error().map_err(|e| RullurError::Backend(e.to_string()))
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
        if rotary_dim != head_dim {
            return Err(RullurError::UnsupportedOp(
                "ROCm native RoPE currently supports rotary_dim == head_dim only".to_string(),
            ));
        }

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
                "ROCm native RoPE currently supports F32 only".to_string(),
            ));
        }

        if q_in_shape.dims != q_out_shape.dims || k_in_shape.dims != k_out_shape.dims {
            return Err(RullurError::UnsupportedOp(format!(
                "ROCm RoPE requires matching input/output shapes: q_in={:?}, q_out={:?}, k_in={:?}, k_out={:?}",
                q_in_shape.dims, q_out_shape.dims, k_in_shape.dims, k_out_shape.dims
            )));
        }

        let (q_batch, q_seq, q_hidden) = tensor_batch_seq_hidden(&q_in_shape)?;
        let (k_batch, k_seq, k_hidden) = tensor_batch_seq_hidden(&k_in_shape)?;

        if q_batch != k_batch || q_seq != k_seq {
            return Err(RullurError::UnsupportedOp(format!(
                "ROCm RoPE requires matching Q/K batch and seq dims: q={:?}, k={:?}",
                q_in_shape.dims, k_in_shape.dims
            )));
        }

        if q_hidden != num_q_heads * head_dim || k_hidden != num_kv_heads * head_dim {
            return Err(RullurError::UnsupportedOp(format!(
                "ROCm RoPE hidden mismatch: q_hidden={}, expected {}; k_hidden={}, expected {}",
                q_hidden,
                num_q_heads * head_dim,
                k_hidden,
                num_kv_heads * head_dim
            )));
        }

        if start_pos + q_seq > max_seq_len {
            return Err(RullurError::UnsupportedOp(format!(
                "ROCm RoPE start_pos {} with seq_len {} exceeds max_seq_len {}",
                start_pos, q_seq, max_seq_len
            )));
        }

        // Precompute cos/sin cache on device
        let cos_cache_size = max_seq_len * (head_dim / 2);
        let sin_cache_size = cos_cache_size;
        let mut cos_cache = HipBuffer::<f32>::new(cos_cache_size)
            .map_err(|e| RullurError::Backend(e.to_string()))?;
        let mut sin_cache = HipBuffer::<f32>::new(sin_cache_size)
            .map_err(|e| RullurError::Backend(e.to_string()))?;

        unsafe {
            ffi::launch_build_rope_cache_fp32(
                cos_cache.as_mut_ptr(),
                sin_cache.as_mut_ptr(),
                max_seq_len as i32,
                head_dim as i32,
                theta,
                self.stream,
            );
        }
        check_hip_error().map_err(|e| RullurError::Backend(e.to_string()))?;

        let q_in_ptr = self.buffer_ptr(q_in_buffer)? as *const f32;
        let k_in_ptr = self.buffer_ptr(k_in_buffer)? as *const f32;
        let q_out_ptr = self.buffer_ptr(q_out_buffer)? as *mut f32;
        let k_out_ptr = self.buffer_ptr(k_out_buffer)? as *mut f32;
        let cache_offset = start_pos * (head_dim / 2);

        unsafe {
            ffi::launch_rope_forward_fp32(
                q_in_ptr,
                q_out_ptr,
                cos_cache.as_ptr().add(cache_offset),
                sin_cache.as_ptr().add(cache_offset),
                q_batch as i32,
                q_seq as i32,
                num_q_heads as i32,
                head_dim as i32,
                self.stream,
            );

            ffi::launch_rope_forward_fp32(
                k_in_ptr,
                k_out_ptr,
                cos_cache.as_ptr().add(cache_offset),
                sin_cache.as_ptr().add(cache_offset),
                k_batch as i32,
                k_seq as i32,
                num_kv_heads as i32,
                head_dim as i32,
                self.stream,
            );
        }

        check_hip_error().map_err(|e| RullurError::Backend(e.to_string()))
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
                "ROCm FlashAttention requires num_heads divisible by num_kv_heads: {} vs {}",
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
                "ROCm native FlashAttention currently supports F32 only".to_string(),
            ));
        }

        if q_shape.dims != out_shape.dims || k_shape.dims != v_shape.dims {
            return Err(RullurError::UnsupportedOp(format!(
                "ROCm FlashAttention requires matching q/out and k/v shapes: q={:?}, out={:?}, k={:?}, v={:?}",
                q_shape.dims, out_shape.dims, k_shape.dims, v_shape.dims
            )));
        }

        let (q_batch, q_seq_len, q_hidden) = tensor_batch_seq_hidden(&q_shape)?;
        let (k_batch, kv_seq_len, k_hidden) = tensor_batch_seq_hidden(&k_shape)?;
        let (v_batch, v_seq_len, v_hidden) = tensor_batch_seq_hidden(&v_shape)?;
        let (out_batch, out_seq_len, out_hidden) = tensor_batch_seq_hidden(&out_shape)?;

        if q_batch != k_batch || q_batch != v_batch || q_batch != out_batch {
            return Err(RullurError::UnsupportedOp(format!(
                "ROCm FlashAttention batch mismatch: q={:?}, k={:?}, v={:?}, out={:?}",
                q_shape.dims, k_shape.dims, v_shape.dims, out_shape.dims
            )));
        }

        if kv_seq_len != v_seq_len || q_seq_len != out_seq_len {
            return Err(RullurError::UnsupportedOp(format!(
                "ROCm FlashAttention sequence mismatch: q_seq={}, out_seq={}, kv_seq={}, v_seq={}",
                q_seq_len, out_seq_len, kv_seq_len, v_seq_len
            )));
        }

        if q_hidden != num_heads * head_dim || out_hidden != num_heads * head_dim {
            return Err(RullurError::UnsupportedOp(format!(
                "ROCm FlashAttention Q/output hidden mismatch: q_hidden={}, out_hidden={}, expected {}",
                q_hidden, out_hidden, num_heads * head_dim
            )));
        }

        if k_hidden != num_kv_heads * head_dim || v_hidden != num_kv_heads * head_dim {
            return Err(RullurError::UnsupportedOp(format!(
                "ROCm FlashAttention K/V hidden mismatch: k_hidden={}, v_hidden={}, expected {}",
                k_hidden,
                v_hidden,
                num_kv_heads * head_dim
            )));
        }

        if seq_len != kv_seq_len {
            return Err(RullurError::UnsupportedOp(format!(
                "ROCm FlashAttention expected op seq_len {} to match K/V seq_len {}",
                seq_len, kv_seq_len
            )));
        }

        if causal && kv_seq_len < q_seq_len {
            return Err(RullurError::UnsupportedOp(format!(
                "ROCm FlashAttention causal mode requires kv_seq_len >= q_seq_len, got {} < {}",
                kv_seq_len, q_seq_len
            )));
        }

        let q_ptr = self.buffer_ptr(q_buffer)? as *const f32;
        let k_ptr = self.buffer_ptr(k_buffer)? as *const f32;
        let v_ptr = self.buffer_ptr(v_buffer)? as *const f32;
        let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;
        let scale = 1.0f32 / (head_dim as f32).sqrt();

        unsafe {
            ffi::launch_flash_attention_fp32(
                q_ptr,
                k_ptr,
                v_ptr,
                out_ptr,
                q_batch as i32,
                num_heads as i32,
                q_seq_len as i32,
                head_dim as i32,
                scale,
                causal,
                self.stream,
            );
        }

        check_hip_error().map_err(|e| RullurError::Backend(e.to_string()))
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
                "ROCm native EmbeddingLookup currently supports U32 token IDs and F32 embeddings only".to_string(),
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
        check_hip_error().map_err(|e| RullurError::Backend(e.to_string()))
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

        if a_shape.dtype != DataType::F32
            || b_shape.dtype != DataType::F32
            || out_shape.dtype != DataType::F32
        {
            return Err(RullurError::UnsupportedOp(
                "ROCm native ElementwiseBinary currently supports F32 only".to_string(),
            ));
        }

        let (a_rows, a_cols) = flatten_to_matrix_dims(&a_shape)?;
        let (b_rows, b_cols) = flatten_to_matrix_dims(&b_shape)?;
        let (out_rows, out_cols) = flatten_to_matrix_dims(&out_shape)?;

        if a_cols != b_cols || out_cols != a_cols || out_rows != a_rows.max(b_rows) {
            return Err(RullurError::UnsupportedOp(format!(
                "Unsupported ROCm elementwise shapes: a={:?}, b={:?}, out={:?}",
                a_shape.dims, b_shape.dims, out_shape.dims
            )));
        }

        let op_code = match binary_op {
            BinaryOp::Add => 0,
            BinaryOp::Mul => 1,
            _ => unreachable!(),
        };

        let a_ptr = self.buffer_ptr(a_buffer)? as *const f32;
        let b_ptr = self.buffer_ptr(b_buffer)? as *const f32;
        let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;

        unsafe {
            ffi::launch_elementwise_binary_fp32(
                a_ptr,
                b_ptr,
                out_ptr,
                a_rows as i32,
                b_rows as i32,
                a_cols as i32,
                op_code,
                self.stream,
            );
        }
        check_hip_error().map_err(|e| RullurError::Backend(e.to_string()))
    }

    fn execute_swiglu_native(&self, op: &MicroOp, buffers: &BufferMap) -> RullurResult<()> {
        let gate_buffer = buffers[&op.inputs[0]];
        let up_buffer = buffers[&op.inputs[1]];
        let out_buffer = buffers[&op.outputs[0]];

        let gate_shape = self.buffer_shape(gate_buffer)?;
        let up_shape = self.buffer_shape(up_buffer)?;
        let out_shape = self.buffer_shape(out_buffer)?;

        if gate_shape.dtype != DataType::F32
            || up_shape.dtype != DataType::F32
            || out_shape.dtype != DataType::F32
        {
            return Err(RullurError::UnsupportedOp(
                "ROCm native Swiglu currently supports F32 only".to_string(),
            ));
        }

        let (rows, cols) = flatten_to_matrix_dims(&gate_shape)?;
        let up_dims = flatten_to_matrix_dims(&up_shape)?;
        let out_dims = flatten_to_matrix_dims(&out_shape)?;
        if up_dims != (rows, cols) || out_dims != (rows, cols) {
            return Err(RullurError::UnsupportedOp(format!(
                "ROCm Swiglu shape mismatch: gate={:?}, up={:?}, out={:?}",
                gate_shape.dims, up_shape.dims, out_shape.dims
            )));
        }

        let gate_ptr = self.buffer_ptr(gate_buffer)? as *const f32;
        let up_ptr = self.buffer_ptr(up_buffer)? as *const f32;
        let out_ptr = self.buffer_ptr(out_buffer)? as *mut f32;

        unsafe {
            ffi::launch_swiglu_fp32(
                gate_ptr,
                up_ptr,
                out_ptr,
                rows as i32,
                cols as i32,
                self.stream,
            );
        }
        check_hip_error().map_err(|e| RullurError::Backend(e.to_string()))
    }
}

#[cfg(feature = "rocm")]
impl Backend for RocmBackend {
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

        self.record_fallback(micro_op_type_name(&micro_op.op_type).as_str());
        self.execute_via_cpu_bridge(op, buffers)
    }

    fn allocate_buffer(&self, shape: &TensorShape) -> RullurResult<BufferId> {
        let buffer_id = BufferId(self.next_buffer_id.fetch_add(1, Ordering::Relaxed));
        let mut buffer = HipBuffer::<u8>::new(shape.size_bytes())
            .map_err(|e| RullurError::Backend(e.to_string()))?;
        let zeros = vec![0u8; shape.size_bytes()];
        buffer
            .copy_from_host(&zeros)
            .map_err(|e| RullurError::Backend(e.to_string()))?;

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
        self.buffers
            .write()
            .remove(&buffer_id)
            .ok_or_else(|| RullurError::Backend(format!("Unknown ROCm buffer {:?}", buffer_id)))?;
        Ok(())
    }

    fn synchronize(&self) -> RullurResult<()> {
        unsafe {
            let result = ffi::hipStreamSynchronize(self.stream);
            if result != ffi::HipError::Success {
                return Err(RullurError::Backend(
                    "HIP stream synchronization failed".to_string(),
                ));
            }
        }
        Ok(())
    }

    fn copy_buffer(&self, src: BufferId, dst: BufferId, size: usize) -> RullurResult<()> {
        let mut buffers = self.buffers.write();
        let src_ptr = {
            let src_record = buffers.get(&src).ok_or_else(|| {
                RullurError::Backend(format!("Unknown source ROCm buffer {:?}", src))
            })?;
            if size > src_record.shape.size_bytes() {
                return Err(RullurError::Backend(format!(
                    "Copy size {} exceeds source buffer size {}",
                    size,
                    src_record.shape.size_bytes()
                )));
            }
            src_record.buffer.as_raw_ptr()
        };

        let dst_ptr = {
            let dst_record = buffers.get_mut(&dst).ok_or_else(|| {
                RullurError::Backend(format!("Unknown destination ROCm buffer {:?}", dst))
            })?;
            if size > dst_record.shape.size_bytes() {
                return Err(RullurError::Backend(format!(
                    "Copy size {} exceeds destination buffer size {}",
                    size,
                    dst_record.shape.size_bytes()
                )));
            }
            dst_record.buffer.as_raw_ptr()
        };

        unsafe {
            let result = ffi::hipMemcpy(
                dst_ptr.cast(),
                src_ptr.cast(),
                size,
                ffi::HIP_MEMCPY_DEVICE_TO_DEVICE,
            );
            if result != ffi::HipError::Success {
                return Err(RullurError::Backend(
                    "HIP device-to-device copy failed".to_string(),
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
            .ok_or_else(|| RullurError::Backend(format!("Unknown ROCm buffer {:?}", src)))?;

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
            .map_err(|e| RullurError::Backend(e.to_string()))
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
        _num_layers: usize,
        _batch_size: usize,
        _max_seq_len: usize,
        _num_kv_heads: usize,
        _head_dim: usize,
        _dtype: rullur_core::DataType,
    ) -> RullurResult<()> {
        // ROCm GPU-resident KV cache is not yet implemented.
        // For now, the CPU-side PagedKVCache handles KV storage.
        Ok(())
    }
}

#[cfg(feature = "rocm")]
impl Drop for RocmBackend {
    fn drop(&mut self) {
        if !self.rocblas_handle.is_null() {
            unsafe {
                let _ = ffi::rocblas_destroy_handle(self.rocblas_handle);
            }
        }
        if !self.stream.is_null() {
            unsafe {
                let _ = ffi::hipStreamDestroy(self.stream);
            }
        }
    }
}

#[cfg(feature = "rocm")]
unsafe impl Send for RocmBackend {}
#[cfg(feature = "rocm")]
unsafe impl Sync for RocmBackend {}

fn detect_backend_type() -> BackendType {
    let runtime_value = std::env::var("RULLUR_ROCM_BACKEND_TYPE")
        .ok()
        .or_else(|| std::env::var("HIP_ARCH").ok())
        .unwrap_or_else(|| "rocm-mi300".to_string())
        .to_ascii_lowercase();

    match runtime_value.as_str() {
        "mi300" | "mi300x" | "mi300a" | "rocm-mi300" => BackendType::RocmMI300,
        "mi250" | "mi250x" | "rocm-mi250" => BackendType::RocmMI250,
        "cdna3" | "rocm-cdna3" => BackendType::RocmCdna3,
        _ => BackendType::RocmMI300,
    }
}

fn detect_total_memory_bytes() -> usize {
    #[cfg(feature = "rocm")]
    unsafe {
        let mut free = 0usize;
        let mut total = 0usize;
        if ffi::hipMemGetInfo(&mut free, &mut total) == ffi::HipError::Success {
            return total;
        }
    }
    // Fallback: assume 80GB for MI300X
    80 * 1024 * 1024 * 1024
}

fn flatten_to_matrix_dims(shape: &TensorShape) -> RullurResult<(usize, usize)> {
    match shape.dims.as_slice() {
        [cols] => Ok((1, *cols)),
        [rows, cols] => Ok((*rows, *cols)),
        [batch, seq, hidden] => Ok((batch * seq, *hidden)),
        dims => Err(RullurError::UnsupportedOp(format!(
            "Expected 1D, 2D, or 3D tensor shape for ROCm native op, got {:?}",
            dims
        ))),
    }
}

fn tensor_batch_seq_hidden(shape: &TensorShape) -> RullurResult<(usize, usize, usize)> {
    match shape.dims.as_slice() {
        [hidden] => Ok((1, 1, *hidden)),
        [seq, hidden] => Ok((1, *seq, *hidden)),
        [batch, seq, hidden] => Ok((*batch, *seq, *hidden)),
        dims => Err(RullurError::UnsupportedOp(format!(
            "Expected 1D, 2D, or 3D tensor shape for ROCm native op, got {:?}",
            dims
        ))),
    }
}

fn micro_op_type_name(op_type: &MicroOpType) -> String {
    match op_type {
        MicroOpType::Gemm { .. } => "Gemm".to_string(),
        MicroOpType::RmsNorm { .. } => "RmsNorm".to_string(),
        MicroOpType::RoPE { .. } => "RoPE".to_string(),
        MicroOpType::FlashAttention { .. } => "FlashAttention".to_string(),
        MicroOpType::EmbeddingLookup { .. } => "EmbeddingLookup".to_string(),
        MicroOpType::ElementwiseBinary { .. } => "ElementwiseBinary".to_string(),
        MicroOpType::Swiglu => "Swiglu".to_string(),
        other => format!("{:?}", other),
    }
}
