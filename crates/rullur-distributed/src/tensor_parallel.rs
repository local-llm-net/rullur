//! Tensor Parallel Layers
//!
//! Implements Megatron-LM style tensor parallelism for splitting large models across GPUs.
//!
//! # Column Parallel Linear
//!
//! Splits weight matrix along output dimension (columns):
//! ```text
//! Input:  [batch, in_features]
//! Weight: [out_features, in_features] → split to [out_features/n, in_features] per GPU
//! Output: [batch, out_features/n] → all-gather to [batch, out_features]
//! ```
//!
//! # Row Parallel Linear
//!
//! Splits weight matrix along input dimension (rows):
//! ```text
//! Input:  [batch, in_features/n] (already sharded)
//! Weight: [out_features, in_features] → split to [out_features, in_features/n] per GPU
//! Output: [batch, out_features/n] → all-reduce to [batch, out_features]
//! ```

use ndarray::{Array2, Axis};
use std::sync::Arc;

use crate::backend::CollectiveOp;
use crate::{Device, DistributedBackend, DistributedTensor, ProcessGroup};
use rullur_core::{DataType, Result, RullurError, TensorShape};

#[cfg(feature = "cuda")]
use std::sync::OnceLock;

/// Dispatch GEMM to CPU or CUDA backend.
///
/// For CPU tensors this delegates to `rullur_cpu::ops::gemm_f32`.
/// For CUDA tensors (when the `cuda` feature is enabled) it copies data to
/// the GPU, calls `cublasSgemm_v2`, and copies the result back.
///
/// # Note
/// The CUDA path allocates temporary device buffers for each call.  In
/// production these should be pooled or cached.
#[allow(clippy::too_many_arguments)]
fn dispatch_gemm_f32(
    a: ndarray::ArrayView2<f32>,
    b: ndarray::ArrayView2<f32>,
    c: ndarray::ArrayViewMut2<f32>,
    alpha: f32,
    beta: f32,
    trans_a: bool,
    trans_b: bool,
    _device: Device,
) -> Result<()> {
    #[cfg(feature = "cuda")]
    {
        if matches!(_device, Device::Cuda(_)) {
            // TODO: When DistributedTensor carries a GPU buffer, extract the
            // device pointer directly and call cuBLAS without this H<->D copy.
            return cuda_gemm_f32(a, b, c, alpha, beta, trans_a, trans_b);
        }
    }

    // CPU fallback
    rullur_cpu::ops::gemm_f32(a, b, c, alpha, beta, trans_a, trans_b)
}

#[cfg(feature = "cuda")]
use cudarc::cublas::{CudaBlas, Gemm, GemmConfig};
#[cfg(feature = "cuda")]
use cudarc::driver::CudaDevice;

/// Cached CUDA devices per ordinal to avoid repeated context creation.
#[cfg(feature = "cuda")]
static CUDA_DEVICES: OnceLock<std::sync::Mutex<std::collections::HashMap<usize, Arc<CudaDevice>>>> =
    OnceLock::new();

#[cfg(feature = "cuda")]
fn get_cuda_device(ordinal: usize) -> Result<Arc<CudaDevice>> {
    let cache =
        CUDA_DEVICES.get_or_init(|| std::sync::Mutex::new(std::collections::HashMap::new()));
    let mut devices = cache.lock().unwrap();

    if let Some(dev) = devices.get(&ordinal) {
        return Ok(dev.clone());
    }

    let dev = CudaDevice::new(ordinal).map_err(|e| {
        RullurError::Backend(format!("Failed to create CUDA device {}: {:?}", ordinal, e))
    })?;
    devices.insert(ordinal, dev.clone());
    Ok(dev)
}

/// GPU-resident GEMM using cudarc's safe cuBLAS bindings.
/// Skips all H<->D copies when inputs and output are already on GPU.
#[cfg(feature = "cuda")]
fn cuda_gemm_f32_fast(
    a: &cudarc::driver::CudaSlice<f32>,
    b: &cudarc::driver::CudaSlice<f32>,
    c: &mut cudarc::driver::CudaSlice<f32>,
    alpha: f32,
    beta: f32,
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    device_id: usize,
) -> Result<()> {
    let dev = get_cuda_device(device_id)?;
    let blas = CudaBlas::new(dev)
        .map_err(|e| RullurError::Backend(format!("Failed to create CudaBlas: {:?}", e)))?;

    // cublas uses column-major, so we swap the roles of A and B compared to row-major
    let cfg = GemmConfig {
        transa: if trans_b {
            cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N
        },
        transb: if trans_a {
            cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_T
        } else {
            cudarc::cublas::sys::cublasOperation_t::CUBLAS_OP_N
        },
        m: n as i32,
        n: m as i32,
        k: k as i32,
        alpha,
        lda: if trans_b { k as i32 } else { n as i32 },
        ldb: if trans_a { m as i32 } else { k as i32 },
        beta,
        ldc: n as i32,
    };

    unsafe {
        blas.gemm(cfg, b, a, c)
            .map_err(|e| RullurError::Backend(format!("cuBLAS GEMM failed: {:?}", e)))?;
    }

    Ok(())
}

#[cfg(feature = "cuda")]
fn cuda_gemm_f32(
    a: ndarray::ArrayView2<f32>,
    b: ndarray::ArrayView2<f32>,
    mut c: ndarray::ArrayViewMut2<f32>,
    alpha: f32,
    beta: f32,
    trans_a: bool,
    trans_b: bool,
) -> Result<()> {
    use rullur_cuda::ffi;
    use rullur_cuda::{cuda_context::CublasHandle, CudaBuffer, CudaStream};

    let (m, k_a) = if trans_a {
        (a.ncols(), a.nrows())
    } else {
        (a.nrows(), a.ncols())
    };
    let (k_b, n) = if trans_b {
        (b.ncols(), b.nrows())
    } else {
        (b.nrows(), b.ncols())
    };
    if k_a != k_b {
        return Err(RullurError::Backend(
            "Inner dimensions must match for GEMM".to_string(),
        ));
    }
    if c.nrows() != m || c.ncols() != n {
        return Err(RullurError::Backend(
            "Output dimensions mismatch in CUDA GEMM".to_string(),
        ));
    }
    let k = k_a;

    let a_flat: Vec<f32> = a.iter().copied().collect();
    let b_flat: Vec<f32> = b.iter().copied().collect();
    let mut c_flat: Vec<f32> = if beta != 0.0 {
        c.iter().copied().collect()
    } else {
        vec![0.0f32; m * n]
    };

    let stream = CudaStream::new().map_err(|e| RullurError::Backend(format!("{:?}", e)))?;
    let mut handle = CublasHandle::new().map_err(|e| RullurError::Backend(format!("{:?}", e)))?;
    handle
        .set_stream(&stream)
        .map_err(|e| RullurError::Backend(format!("{:?}", e)))?;

    let mut d_a =
        CudaBuffer::new(a_flat.len()).map_err(|e| RullurError::Backend(format!("{:?}", e)))?;
    let mut d_b =
        CudaBuffer::new(b_flat.len()).map_err(|e| RullurError::Backend(format!("{:?}", e)))?;
    let mut d_c =
        CudaBuffer::new(c_flat.len()).map_err(|e| RullurError::Backend(format!("{:?}", e)))?;

    d_a.copy_from_host(&a_flat)
        .map_err(|e| RullurError::Backend(format!("{:?}", e)))?;
    d_b.copy_from_host(&b_flat)
        .map_err(|e| RullurError::Backend(format!("{:?}", e)))?;
    if beta != 0.0 {
        d_c.copy_from_host(&c_flat)
            .map_err(|e| RullurError::Backend(format!("{:?}", e)))?;
    }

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

    unsafe {
        let status = ffi::cublasSgemm_v2(
            handle.as_raw(),
            cublas_trans_a,
            cublas_trans_b,
            n as i32,
            m as i32,
            k as i32,
            &alpha as *const f32,
            d_b.as_ptr() as *const f32,
            lda,
            d_a.as_ptr() as *const f32,
            ldb,
            &beta as *const f32,
            d_c.as_mut_ptr() as *mut f32,
            ldc,
        );
        if status != ffi::CUBLAS_STATUS_SUCCESS {
            return Err(RullurError::Backend(format!(
                "cuBLAS SGEMM failed with status {}",
                status
            )));
        }
    }

    stream
        .synchronize()
        .map_err(|e| RullurError::Backend(format!("{:?}", e)))?;
    d_c.copy_to_host(&mut c_flat)
        .map_err(|e| RullurError::Backend(format!("{:?}", e)))?;

    // Write back to ndarray
    for i in 0..m {
        for j in 0..n {
            c[[i, j]] = c_flat[i * n + j];
        }
    }

    Ok(())
}

/// Column-parallel linear layer
///
/// Splits weight matrix along output dimension. Each GPU holds a slice of the output features.
/// Requires all-gather after forward pass to reconstruct full output.
pub struct ColumnParallelLinear {
    /// Weight matrix: [out_features_per_gpu, in_features]
    weight: DistributedTensor,

    /// Optional bias: [out_features_per_gpu]
    bias: Option<DistributedTensor>,

    /// Input features (full)
    in_features: usize,

    /// Output features per GPU (total / world_size)
    #[allow(dead_code)]
    out_features_per_gpu: usize,

    /// Total output features
    #[allow(dead_code)]
    out_features_total: usize,

    /// Distributed backend
    backend: Arc<dyn DistributedBackend>,

    /// Process group for communication
    group: ProcessGroup,
}

/// Row-parallel linear layer
///
/// Splits weight matrix along input dimension. Each GPU holds a slice of the input features.
/// Input must be pre-sharded. Requires all-reduce after forward pass.
pub struct RowParallelLinear {
    /// Weight matrix: [out_features, in_features_per_gpu]
    weight: DistributedTensor,

    /// Optional bias: [out_features]
    /// Only rank 0 has non-zero bias to avoid duplication
    bias: Option<DistributedTensor>,

    /// Input features per GPU (total / world_size)
    in_features_per_gpu: usize,

    /// Input features (full)
    #[allow(dead_code)]
    in_features_total: usize,

    /// Output features
    #[allow(dead_code)]
    out_features: usize,

    /// Distributed backend
    backend: Arc<dyn DistributedBackend>,

    /// Process group for communication
    group: ProcessGroup,
}

impl ColumnParallelLinear {
    /// Create a new column-parallel linear layer
    ///
    /// # Arguments
    ///
    /// * `in_features` - Number of input features
    /// * `out_features` - Total number of output features (will be split across GPUs)
    /// * `bias` - Whether to include bias
    /// * `backend` - Distributed backend
    /// * `group` - Process group for communication
    pub fn new(
        in_features: usize,
        out_features: usize,
        bias: bool,
        backend: Arc<dyn DistributedBackend>,
        group: ProcessGroup,
    ) -> Result<Self> {
        let world_size = if group.ranks.is_empty() {
            backend.world_size()
        } else {
            group.ranks.len()
        };

        if !out_features.is_multiple_of(world_size) {
            return Err(RullurError::Backend(format!(
                "out_features ({}) must be divisible by world_size ({})",
                out_features, world_size
            )));
        }

        let out_features_per_gpu = out_features / world_size;
        // GPU-resident weights: place on this rank's CUDA device.
        let device = Device::Cuda(backend.local_rank());

        // Create weight tensor [out_features_per_gpu, in_features]
        let weight_shape = TensorShape::new(vec![out_features_per_gpu, in_features], DataType::F32);
        let weight = DistributedTensor::zeros(weight_shape, device);

        // Create bias tensor [out_features_per_gpu]
        let bias_tensor = if bias {
            let bias_shape = TensorShape::new(vec![out_features_per_gpu], DataType::F32);
            Some(DistributedTensor::zeros(bias_shape, device))
        } else {
            None
        };

        Ok(Self {
            weight,
            bias: bias_tensor,
            in_features,
            out_features_per_gpu,
            out_features_total: out_features,
            backend,
            group,
        })
    }

    /// Forward pass
    ///
    /// # Arguments
    ///
    /// * `input` - Input tensor [batch, in_features]
    ///
    /// # Returns
    ///
    /// Output tensor [batch, out_features_per_gpu] (sharded across GPUs)
    pub async fn forward(&self, input: &DistributedTensor) -> Result<DistributedTensor> {
        // Validate input shape
        if input.shape().dims.len() != 2 {
            return Err(RullurError::Backend(
                "Input must be 2D [batch, in_features]".to_string(),
            ));
        }

        let input_features = input.shape().dims[1];

        if input_features != self.in_features {
            return Err(RullurError::Backend(format!(
                "Input features mismatch: expected {}, got {}",
                self.in_features, input_features
            )));
        }

        // Matrix multiply: [batch, in_features] @ [in_features, out_features_per_gpu]
        // = [batch, out_features_per_gpu]
        let output = self.matmul(input)?;

        // Add bias if present
        let output = if let Some(ref bias) = self.bias {
            self.add_bias(&output, bias)?
        } else {
            output
        };

        Ok(output)
    }

    /// Gather outputs from all GPUs
    ///
    /// Concatenates sharded outputs along feature dimension to reconstruct full output.
    pub async fn all_gather_output(
        &self,
        sharded_output: &DistributedTensor,
    ) -> Result<DistributedTensor> {
        let gathered = self
            .backend
            .all_gather_group(sharded_output, &self.group)
            .await?;

        // Concatenate along feature dimension
        self.concat_tensors(&gathered, 1)
    }

    // Helper: Matrix multiply
    // Computes: output = input @ weight.T
    // input: [batch, in_features]
    // weight: [out_features_per_gpu, in_features]
    // output: [batch, out_features_per_gpu]
    fn matmul(&self, input: &DistributedTensor) -> Result<DistributedTensor> {
        #[cfg(feature = "cuda")]
        {
            if let (Some(input_slice), Some(weight_slice)) =
                (input.cuda_slice(), self.weight.cuda_slice())
            {
                if let (Device::Cuda(device_id), Device::Cuda(_)) =
                    (input.device(), self.weight.device())
                {
                    let batch_size = input.shape().dims[0];
                    let in_features = input.shape().dims[1];
                    let out_features = self.weight.shape().dims[0];

                    let m = batch_size;
                    let n = out_features;
                    let k = in_features;

                    let dev = get_cuda_device(device_id)?;
                    let mut output_slice = dev.alloc_zeros::<f32>(m * n).map_err(|e| {
                        RullurError::Backend(format!("Failed to allocate CUDA output: {:?}", e))
                    })?;

                    cuda_gemm_f32_fast(
                        input_slice,
                        weight_slice,
                        &mut output_slice,
                        1.0,
                        0.0,
                        false,
                        true,
                        m,
                        n,
                        k,
                        device_id,
                    )?;

                    let mut output = DistributedTensor::zeros(
                        TensorShape::new(vec![m, n], DataType::F32),
                        input.device(),
                    );
                    output.set_cuda_slice(output_slice);
                    return Ok(output);
                }
            }
        }

        let input_array = input.to_array2_f32()?;
        let weight_array = self.weight.to_array2_f32()?;

        let batch_size = input_array.nrows();
        let out_features = weight_array.nrows();

        // Initialize output
        let mut output = Array2::zeros((batch_size, out_features));

        // Perform GEMM: output = input @ weight.T
        dispatch_gemm_f32(
            input_array.view(),
            weight_array.view(),
            output.view_mut(),
            1.0,   // alpha
            0.0,   // beta
            false, // trans_a
            true,  // trans_b (transpose weight)
            input.device(),
        )?;

        Ok(DistributedTensor::from_array2_f32(&output, input.device()))
    }

    // Helper: Add bias
    // output: [batch, out_features_per_gpu]
    // bias: [out_features_per_gpu]
    fn add_bias(
        &self,
        output: &DistributedTensor,
        bias: &DistributedTensor,
    ) -> Result<DistributedTensor> {
        let mut output_array = output.to_array2_f32()?;
        let bias_data = bias.as_f32()?;

        // Add bias to each row
        for mut row in output_array.rows_mut() {
            for (val, &bias_val) in row.iter_mut().zip(bias_data.iter()) {
                *val += bias_val;
            }
        }

        Ok(DistributedTensor::from_array2_f32(
            &output_array,
            output.device(),
        ))
    }

    // Helper: Concatenate tensors along dimension
    fn concat_tensors(
        &self,
        tensors: &[DistributedTensor],
        dim: usize,
    ) -> Result<DistributedTensor> {
        if tensors.is_empty() {
            return Err(RullurError::Backend(
                "Cannot concat empty tensor list".to_string(),
            ));
        }

        if dim > 1 {
            return Err(RullurError::Backend(format!(
                "Can only concatenate along dim 0 or 1, got {}",
                dim
            )));
        }

        // Convert all tensors to arrays
        let arrays: Result<Vec<Array2<f32>>> = tensors.iter().map(|t| t.to_array2_f32()).collect();
        let arrays = arrays?;

        // Concatenate along specified axis
        let axis = Axis(dim);
        let views: Vec<_> = arrays.iter().map(|a| a.view()).collect();
        let concatenated = ndarray::concatenate(axis, &views)
            .map_err(|e| RullurError::Backend(format!("Concatenation failed: {}", e)))?;

        Ok(DistributedTensor::from_array2_f32(
            &concatenated,
            tensors[0].device(),
        ))
    }
}

impl RowParallelLinear {
    /// Create a new row-parallel linear layer
    ///
    /// # Arguments
    ///
    /// * `in_features` - Total number of input features (will be split across GPUs)
    /// * `out_features` - Number of output features
    /// * `bias` - Whether to include bias (only on rank 0)
    /// * `backend` - Distributed backend
    /// * `group` - Process group for communication
    pub fn new(
        in_features: usize,
        out_features: usize,
        bias: bool,
        backend: Arc<dyn DistributedBackend>,
        group: ProcessGroup,
    ) -> Result<Self> {
        let world_size = if group.ranks.is_empty() {
            backend.world_size()
        } else {
            group.ranks.len()
        };

        if !in_features.is_multiple_of(world_size) {
            return Err(RullurError::Backend(format!(
                "in_features ({}) must be divisible by world_size ({})",
                in_features, world_size
            )));
        }

        let in_features_per_gpu = in_features / world_size;
        // GPU-resident weights: place on this rank's CUDA device.
        let device = Device::Cuda(backend.local_rank());

        // Create weight tensor [out_features, in_features_per_gpu]
        let weight_shape = TensorShape::new(vec![out_features, in_features_per_gpu], DataType::F32);
        let weight = DistributedTensor::zeros(weight_shape, device);

        // Create bias tensor [out_features] - only non-zero on rank 0
        let bias_tensor = if bias {
            let bias_shape = TensorShape::new(vec![out_features], DataType::F32);
            Some(DistributedTensor::zeros(bias_shape, device))
        } else {
            None
        };

        Ok(Self {
            weight,
            bias: bias_tensor,
            in_features_per_gpu,
            in_features_total: in_features,
            out_features,
            backend,
            group,
        })
    }

    /// Forward pass
    ///
    /// # Arguments
    ///
    /// * `input` - Input tensor [batch, in_features_per_gpu] (already sharded)
    ///
    /// # Returns
    ///
    /// Output tensor [batch, out_features] (after all-reduce)
    pub async fn forward(&self, input: &DistributedTensor) -> Result<DistributedTensor> {
        // Validate input shape
        if input.shape().dims.len() != 2 {
            return Err(RullurError::Backend(
                "Input must be 2D [batch, in_features_per_gpu]".to_string(),
            ));
        }

        let input_features = input.shape().dims[1];

        if input_features != self.in_features_per_gpu {
            return Err(RullurError::Backend(format!(
                "Input features mismatch: expected {}, got {}",
                self.in_features_per_gpu, input_features
            )));
        }

        // Matrix multiply: [batch, in_features_per_gpu] @ [in_features_per_gpu, out_features]
        // = [batch, out_features]
        let mut output = self.matmul(input)?;

        // All-reduce to sum results from all GPUs
        self.backend
            .all_reduce_group(&mut output, CollectiveOp::Sum, &self.group)
            .await?;

        // Add bias if present (only rank 0 has non-zero bias)
        let output = if let Some(ref bias) = self.bias {
            self.add_bias(&output, bias)?
        } else {
            output
        };

        Ok(output)
    }

    // Helper: Matrix multiply
    // Computes: output = input @ weight.T
    // input: [batch, in_features_per_gpu]
    // weight: [out_features, in_features_per_gpu]
    // output: [batch, out_features]
    fn matmul(&self, input: &DistributedTensor) -> Result<DistributedTensor> {
        #[cfg(feature = "cuda")]
        {
            if let (Some(input_slice), Some(weight_slice)) =
                (input.cuda_slice(), self.weight.cuda_slice())
            {
                if let (Device::Cuda(device_id), Device::Cuda(_)) =
                    (input.device(), self.weight.device())
                {
                    let batch_size = input.shape().dims[0];
                    let in_features = input.shape().dims[1];
                    let out_features = self.weight.shape().dims[0];

                    let m = batch_size;
                    let n = out_features;
                    let k = in_features;

                    let dev = get_cuda_device(device_id)?;
                    let mut output_slice = dev.alloc_zeros::<f32>(m * n).map_err(|e| {
                        RullurError::Backend(format!("Failed to allocate CUDA output: {:?}", e))
                    })?;

                    cuda_gemm_f32_fast(
                        input_slice,
                        weight_slice,
                        &mut output_slice,
                        1.0,
                        0.0,
                        false,
                        true,
                        m,
                        n,
                        k,
                        device_id,
                    )?;

                    let mut output = DistributedTensor::zeros(
                        TensorShape::new(vec![m, n], DataType::F32),
                        input.device(),
                    );
                    output.set_cuda_slice(output_slice);
                    return Ok(output);
                }
            }
        }

        let input_array = input.to_array2_f32()?;
        let weight_array = self.weight.to_array2_f32()?;

        let batch_size = input_array.nrows();
        let out_features = weight_array.nrows();

        // Initialize output
        let mut output = Array2::zeros((batch_size, out_features));

        // Perform GEMM: output = input @ weight.T
        dispatch_gemm_f32(
            input_array.view(),
            weight_array.view(),
            output.view_mut(),
            1.0,   // alpha
            0.0,   // beta
            false, // trans_a
            true,  // trans_b (transpose weight)
            input.device(),
        )?;

        Ok(DistributedTensor::from_array2_f32(&output, input.device()))
    }

    // Helper: Add bias
    // output: [batch, out_features]
    // bias: [out_features]
    fn add_bias(
        &self,
        output: &DistributedTensor,
        bias: &DistributedTensor,
    ) -> Result<DistributedTensor> {
        let mut output_array = output.to_array2_f32()?;
        let bias_data = bias.as_f32()?;

        // Add bias to each row
        for mut row in output_array.rows_mut() {
            for (val, &bias_val) in row.iter_mut().zip(bias_data.iter()) {
                *val += bias_val;
            }
        }

        Ok(DistributedTensor::from_array2_f32(
            &output_array,
            output.device(),
        ))
    }
}

/// Tensor-parallel embedding layer
///
/// Splits embedding table along vocabulary dimension. Each GPU holds a slice of the vocabulary.
pub struct ParallelEmbedding {
    /// Embedding table: [vocab_size_per_gpu, hidden_size]
    weight: DistributedTensor,

    /// Vocabulary size per GPU
    vocab_size_per_gpu: usize,

    /// Total vocabulary size
    #[allow(dead_code)]
    vocab_size_total: usize,

    /// Hidden size
    hidden_size: usize,

    /// Vocabulary start index for this GPU
    vocab_start_idx: usize,

    /// Vocabulary end index for this GPU
    vocab_end_idx: usize,

    /// Distributed backend
    backend: Arc<dyn DistributedBackend>,

    /// Process group for communication
    group: ProcessGroup,
}

impl ParallelEmbedding {
    /// Create a new parallel embedding layer
    pub fn new(
        vocab_size: usize,
        hidden_size: usize,
        backend: Arc<dyn DistributedBackend>,
        group: ProcessGroup,
    ) -> Result<Self> {
        let world_size = if group.ranks.is_empty() {
            backend.world_size()
        } else {
            group.ranks.len()
        };

        if !vocab_size.is_multiple_of(world_size) {
            return Err(RullurError::Backend(format!(
                "vocab_size ({}) must be divisible by world_size ({})",
                vocab_size, world_size
            )));
        }

        let vocab_size_per_gpu = vocab_size / world_size;
        let rank = backend.rank();
        let vocab_start_idx = rank * vocab_size_per_gpu;
        let vocab_end_idx = vocab_start_idx + vocab_size_per_gpu;

        // GPU-resident weights: place on this rank's CUDA device.
        let device = Device::Cuda(backend.local_rank());

        // Create embedding table [vocab_size_per_gpu, hidden_size]
        let weight_shape = TensorShape::new(vec![vocab_size_per_gpu, hidden_size], DataType::F32);
        let weight = DistributedTensor::zeros(weight_shape, device);

        Ok(Self {
            weight,
            vocab_size_per_gpu,
            vocab_size_total: vocab_size,
            hidden_size,
            vocab_start_idx,
            vocab_end_idx,
            backend,
            group,
        })
    }

    /// Forward pass
    ///
    /// # Arguments
    ///
    /// * `input_ids` - Token IDs [batch, seq_len]
    ///
    /// # Returns
    ///
    /// Embeddings [batch, seq_len, hidden_size] (after all-reduce)
    pub async fn forward(&self, input_ids: &DistributedTensor) -> Result<DistributedTensor> {
        // Each GPU looks up embeddings for its vocabulary slice
        // If token is not in this GPU's range, return zeros
        let mut output = self.lookup(input_ids)?;

        // All-reduce to gather embeddings from all GPUs
        self.backend
            .all_reduce_group(&mut output, CollectiveOp::Sum, &self.group)
            .await?;

        Ok(output)
    }

    // Helper: Embedding lookup
    // For each token:
    // - If token in [vocab_start_idx, vocab_end_idx), look up from local table
    // - Otherwise, return zeros
    // After all-reduce, only the correct GPU's embeddings remain
    fn lookup(&self, input_ids: &DistributedTensor) -> Result<DistributedTensor> {
        let batch_size = input_ids.shape().dims[0];
        let seq_len = if input_ids.shape().dims.len() > 1 {
            input_ids.shape().dims[1]
        } else {
            1
        };

        // Get token IDs as integers
        let token_ids = input_ids.as_usize()?;

        // Get embedding weight table
        let weight_array = self.weight.to_array2_f32()?;

        // Initialize output with zeros
        let mut output = Array2::zeros((batch_size * seq_len, self.hidden_size));

        // Lookup embeddings
        for (i, &token_id) in token_ids.iter().enumerate() {
            // Check if this token is in our vocabulary range
            if token_id >= self.vocab_start_idx && token_id < self.vocab_end_idx {
                // Calculate local index
                let local_idx = token_id - self.vocab_start_idx;

                // Copy embedding from weight table
                if local_idx < self.vocab_size_per_gpu {
                    let embedding = weight_array.row(local_idx);
                    output.row_mut(i).assign(&embedding);
                }
            }
            // Otherwise leave as zeros (will be filled by other GPU after all-reduce)
        }

        // Reshape to [batch, seq_len, hidden_size]
        // Note: ndarray doesn't support 3D easily, so we'll keep it as 2D [batch*seq_len, hidden_size]
        // and store shape metadata
        let output_tensor = DistributedTensor::from_array2_f32(&output, input_ids.device());

        // Reshape to 3D shape
        let output_shape =
            TensorShape::new(vec![batch_size, seq_len, self.hidden_size], DataType::F32);
        output_tensor.reshape(output_shape)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendConfig;
    use crate::nng_backend::NngBackend;

    #[tokio::test]
    async fn test_column_parallel_creation() {
        let config = BackendConfig::default();
        let backend = Arc::new(NngBackend::new(config).await.unwrap());
        let group = ProcessGroup::world();

        let layer = ColumnParallelLinear::new(
            128,  // in_features
            256,  // out_features
            true, // bias
            backend, group,
        )
        .unwrap();

        assert_eq!(layer.in_features, 128);
        assert_eq!(layer.out_features_total, 256);
        assert_eq!(layer.out_features_per_gpu, 256); // world_size=1 in test
    }

    #[tokio::test]
    async fn test_row_parallel_creation() {
        let config = BackendConfig::default();
        let backend = Arc::new(NngBackend::new(config).await.unwrap());
        let group = ProcessGroup::world();

        let layer = RowParallelLinear::new(
            256,  // in_features
            128,  // out_features
            true, // bias
            backend, group,
        )
        .unwrap();

        assert_eq!(layer.in_features_total, 256);
        assert_eq!(layer.out_features, 128);
        assert_eq!(layer.in_features_per_gpu, 256); // world_size=1 in test
    }

    #[tokio::test]
    async fn test_parallel_embedding_creation() {
        let config = BackendConfig::default();
        let backend = Arc::new(NngBackend::new(config).await.unwrap());
        let group = ProcessGroup::world();

        let layer = ParallelEmbedding::new(
            50000, // vocab_size
            768,   // hidden_size
            backend, group,
        )
        .unwrap();

        assert_eq!(layer.vocab_size_total, 50000);
        assert_eq!(layer.hidden_size, 768);
        assert_eq!(layer.vocab_size_per_gpu, 50000); // world_size=1 in test
    }
}
