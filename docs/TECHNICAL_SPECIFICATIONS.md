# Rullur Technical Specifications

## 1. Core Type Definitions (`rullur-core`)

### 1.1 Tensor Types

```rust
/// Tensor shape with layout information
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorShape {
    /// Dimensions [batch, seq_len, hidden_dim, ...]
    pub dims: Vec<usize>,

    /// Data type
    pub dtype: DataType,

    /// Memory layout
    pub layout: TensorLayout,
}

impl TensorShape {
    pub fn new(dims: Vec<usize>, dtype: DataType) -> Self {
        Self {
            dims,
            dtype,
            layout: TensorLayout::RowMajor,
        }
    }

    pub fn num_elements(&self) -> usize {
        self.dims.iter().product()
    }

    pub fn size_bytes(&self) -> usize {
        self.num_elements() * self.dtype.size_bytes()
    }

    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Bucketed hash for dispatch caching
    pub fn bucketed_hash(&self) -> u64 {
        // Implementation in MICRO_OP_ARCHITECTURE.md
    }
}

/// Data types supported by Rullur
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DataType {
    F32,
    F16,
    BF16,
    INT8,
    INT4,
    NF4,
    FP8E4M3,
    FP8E5M2,
}

impl DataType {
    pub fn size_bytes(&self) -> usize {
        match self {
            DataType::F32 => 4,
            DataType::F16 | DataType::BF16 => 2,
            DataType::INT8 | DataType::FP8E4M3 | DataType::FP8E5M2 => 1,
            DataType::INT4 | DataType::NF4 => panic!("Packed types, use packed_size_bytes"),
        }
    }

    pub fn packed_size_bytes(&self, num_elements: usize) -> usize {
        match self {
            DataType::INT4 | DataType::NF4 => (num_elements + 1) / 2,
            _ => num_elements * self.size_bytes(),
        }
    }

    pub fn is_quantized(&self) -> bool {
        matches!(self, DataType::INT8 | DataType::INT4 | DataType::NF4)
    }

    pub fn is_float(&self) -> bool {
        matches!(
            self,
            DataType::F32
                | DataType::F16
                | DataType::BF16
                | DataType::FP8E4M3
                | DataType::FP8E5M2
        )
    }
}

/// Memory layout for tensors
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TensorLayout {
    /// C-style row-major (default)
    RowMajor,

    /// Fortran-style column-major
    ColumnMajor,

    /// Optimized for tensor cores (NVIDIA)
    TensorCoreOptimized,

    /// Packed format (for quantized weights)
    Packed,
}
```

---

### 1.2 Tensor IDs and Buffers

```rust
/// Unique identifier for tensors
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorId(pub u64);

impl TensorId {
    pub fn new(id: u64) -> Self {
        Self(id)
    }

    pub fn input() -> Self {
        Self(u64::MAX - 1)
    }

    pub fn output() -> Self {
        Self(u64::MAX)
    }

    pub fn activation(layer: usize, name: &str) -> Self {
        let mut hasher = DefaultHasher::new();
        layer.hash(&mut hasher);
        name.hash(&mut hasher);
        Self(hasher.finish())
    }
}

/// Buffer ID for actual memory allocations
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash)]
pub struct BufferId(pub u64);

/// Map from tensor IDs to actual buffers
pub type BufferMap = HashMap<TensorId, BufferId>;

/// Tensor storage handle
#[derive(Debug, Clone)]
pub struct TensorStorage {
    pub buffer_id: BufferId,
    pub shape: TensorShape,
    pub offset: usize,
    pub strides: Vec<usize>,
}
```

---

### 1.3 Backend Trait

```rust
/// Backend trait that all hardware backends must implement
pub trait Backend: Send + Sync {
    /// Execute a single micro-op
    fn execute_micro_op(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
    ) -> Result<()>;

    /// Allocate a buffer for a tensor
    fn allocate_buffer(&self, shape: &TensorShape) -> Result<BufferId>;

    /// Free a buffer
    fn free_buffer(&self, buffer_id: BufferId) -> Result<()>;

    /// Synchronize all operations
    fn synchronize(&self) -> Result<()>;

    /// Copy data between buffers
    fn copy_buffer(
        &self,
        src: BufferId,
        dst: BufferId,
        size: usize,
    ) -> Result<()>;

    /// Copy data from host to device
    fn copy_host_to_device(
        &self,
        src: &[u8],
        dst: BufferId,
    ) -> Result<()>;

    /// Copy data from device to host
    fn copy_device_to_host(
        &self,
        src: BufferId,
        dst: &mut [u8],
    ) -> Result<()>;

    /// Get backend type
    fn backend_type(&self) -> BackendType;

    /// Get total memory
    fn total_memory(&self) -> usize;

    /// Get free memory
    fn free_memory(&self) -> usize;
}

#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum BackendType {
    CudaAmpere,
    CudaHopper,
    RocmMI300,
    XpuPontevecchio,
    Cpu,
}
```

---

### 1.4 Error Types

```rust
/// Rullur error types
#[derive(Error, Debug)]
pub enum RullurError {
    #[error("Backend error: {0}")]
    Backend(String),

    #[error("Out of memory: needed {needed} bytes, available {available} bytes")]
    OutOfMemory { needed: usize, available: usize },

    #[error("Unsupported operation: {0}")]
    UnsupportedOp(String),

    #[error("Cache miss: {0}")]
    CacheMiss(String),

    #[error("Invalid shape: {0}")]
    InvalidShape(String),

    #[error("Model loading error: {0}")]
    ModelLoadError(String),

    #[error("Decomposition error: {0}")]
    DecompositionError(String),

    #[error("Allocation error: {0}")]
    AllocationError(String),

    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    #[error("Serialization error: {0}")]
    Serialization(#[from] bincode::Error),

    #[error("CUDA error: {0}")]
    Cuda(String),

    #[error("Invalid request: {0}")]
    InvalidRequest(String),
}

pub type Result<T> = std::result::Result<T, RullurError>;
```

---

## 2. Micro-Op Specifications (`rullur-micro-ops`)

### 2.1 Micro-Op Definition

Full definition in `MICRO_OP_ARCHITECTURE.md`. Key API:

```rust
pub struct MicroOp {
    pub id: MicroOpId,
    pub op_type: MicroOpType,
    pub inputs: Vec<TensorId>,
    pub outputs: Vec<TensorId>,
    pub attributes: MicroOpAttributes,
    pub hardware_hint: HardwareHint,
    pub flops: u64,
    pub fusable: bool,
}

pub type MicroOpId = u64;

/// Attributes for micro-ops
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct MicroOpAttributes {
    pub attrs: HashMap<String, AttributeValue>,
}

impl MicroOpAttributes {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn insert(&mut self, key: String, value: AttributeValue) {
        self.attrs.insert(key, value);
    }

    pub fn get(&self, key: &str) -> Option<&AttributeValue> {
        self.attrs.get(key)
    }

    pub fn get_tensor(&self, key: &str) -> Option<TensorId> {
        match self.get(key)? {
            AttributeValue::Tensor(tid) => Some(*tid),
            _ => None,
        }
    }

    pub fn get_int(&self, key: &str) -> Option<i64> {
        match self.get(key)? {
            AttributeValue::Int(i) => Some(*i),
            _ => None,
        }
    }

    pub fn get_float(&self, key: &str) -> Option<f64> {
        match self.get(key)? {
            AttributeValue::Float(f) => Some(*f),
            _ => None,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum AttributeValue {
    Int(i64),
    Float(f64),
    String(String),
    Tensor(TensorId),
    IntArray(Vec<i64>),
    FloatArray(Vec<f64>),
}
```

---

### 2.2 Micro-Op Library API

```rust
pub struct MicroOpLibrary {
    ops: HashMap<MicroOpSignature, MicroOpImplementation>,
    perf_cache: HashMap<MicroOpSignature, ImplId>,
    fallback_chain: Vec<FallbackStrategy>,
}

impl MicroOpLibrary {
    pub fn new() -> Self {
        Self {
            ops: HashMap::new(),
            perf_cache: HashMap::new(),
            fallback_chain: Vec::new(),
        }
    }

    /// Register a micro-op implementation
    pub fn register(
        &mut self,
        signature: MicroOpSignature,
        implementation: MicroOpImplementation,
    ) {
        self.ops.insert(signature, implementation);
    }

    /// Lookup implementation by signature
    pub fn lookup(
        &self,
        signature: &MicroOpSignature,
    ) -> Result<&MicroOpImplementation> {
        // Check perf cache
        if let Some(impl_id) = self.perf_cache.get(signature) {
            return Ok(self.get_impl(*impl_id));
        }

        // Exact match
        if let Some(impl_) = self.ops.get(signature) {
            return Ok(impl_);
        }

        // Compatible variant
        self.find_compatible_variant(signature)
    }

    /// Benchmark and cache best implementation
    pub fn auto_tune(
        &mut self,
        signature: &MicroOpSignature,
        backend: &dyn Backend,
    ) -> Result<ImplId>;

    /// Get all compatible implementations
    pub fn get_compatible_impls(
        &self,
        signature: &MicroOpSignature,
    ) -> Vec<&MicroOpImplementation>;

    /// Clear performance cache
    pub fn clear_cache(&mut self) {
        self.perf_cache.clear();
    }
}

pub struct MicroOpSignature {
    pub op_type: MicroOpType,
    pub input_shapes: Vec<TensorShape>,
    pub backend: BackendType,
    pub dtype: DataType,
}

pub struct MicroOpImplementation {
    pub id: ImplId,
    pub execute: KernelExecutor,
    pub constraints: ShapeConstraints,
    pub perf_model: PerformanceModel,
    pub priority: u32,
}

pub type ImplId = u64;

pub type KernelExecutor = unsafe fn(
    inputs: &[*const u8],
    outputs: &[*mut u8],
    params: &MicroOpParams,
    stream: cudaStream_t,
) -> Result<()>;

#[derive(Debug, Clone)]
pub struct ShapeConstraints {
    /// Minimum shape requirements
    pub min_shape: Option<Vec<usize>>,

    /// Maximum shape requirements
    pub max_shape: Option<Vec<usize>>,

    /// Alignment requirements (e.g., dims must be multiple of 8)
    pub alignment: Option<Vec<usize>>,

    /// Custom constraint checker
    pub custom_check: Option<fn(&[TensorShape]) -> bool>,
}

impl ShapeConstraints {
    pub fn check(&self, shapes: &[TensorShape]) -> bool {
        // Check min/max
        if let Some(min) = &self.min_shape {
            for (shape, min_dim) in shapes.iter().zip(min.iter()) {
                if shape.dims.iter().any(|&d| d < *min_dim) {
                    return false;
                }
            }
        }

        if let Some(max) = &self.max_shape {
            for (shape, max_dim) in shapes.iter().zip(max.iter()) {
                if shape.dims.iter().any(|&d| d > *max_dim) {
                    return false;
                }
            }
        }

        // Check alignment
        if let Some(alignment) = &self.alignment {
            for (shape, align) in shapes.iter().zip(alignment.iter()) {
                if shape.dims.iter().any(|&d| d % align != 0) {
                    return false;
                }
            }
        }

        // Custom check
        if let Some(check) = self.custom_check {
            return check(shapes);
        }

        true
    }
}

#[derive(Debug, Clone)]
pub struct PerformanceModel {
    /// Estimated latency (μs)
    pub latency_us: f64,

    /// Memory bandwidth (GB/s)
    pub bandwidth: f64,

    /// Compute throughput (TFLOPS)
    pub throughput: f64,

    /// Model function: estimate_time(shape) -> Duration
    pub estimate: Option<fn(&[TensorShape]) -> Duration>,
}
```

---

## 3. CUDA Backend Specifications (`rullur-cuda`)

### 3.1 CUDA Backend Structure

```rust
pub struct CudaBackend {
    device_id: i32,
    device_properties: CudaDeviceProperties,
    context: CudaContext,
    streams: Vec<CudaStream>,
    micro_op_kernels: HashMap<MicroOpType, Box<dyn CudaKernel>>,
    buffer_allocator: CudaAllocator,
}

impl CudaBackend {
    pub fn new(device_id: i32) -> Result<Self> {
        // Initialize CUDA
        unsafe {
            cuda_check(cudaSetDevice(device_id))?;
        }

        let device_properties = Self::get_device_properties(device_id)?;
        let context = CudaContext::create(device_id)?;
        let streams = (0..4)
            .map(|_| CudaStream::create())
            .collect::<Result<Vec<_>>>()?;

        let mut backend = Self {
            device_id,
            device_properties,
            context,
            streams,
            micro_op_kernels: HashMap::new(),
            buffer_allocator: CudaAllocator::new(),
        };

        // Register kernels
        backend.register_kernels()?;

        Ok(backend)
    }

    fn register_kernels(&mut self) -> Result<()> {
        // GEMM kernels
        self.micro_op_kernels.insert(
            std::mem::discriminant(&MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: 0,
                n: 0,
                k: 0,
                alpha: 1.0,
                beta: 0.0,
            }),
            Box::new(CudaGemmKernel::new(self.device_properties.compute_capability)?),
        );

        // FlashAttention
        self.micro_op_kernels.insert(
            std::mem::discriminant(&MicroOpType::FlashAttention {
                num_heads: 0,
                head_dim: 0,
                seq_len: 0,
                causal: false,
            }),
            Box::new(FlashAttentionKernel::new()?),
        );

        // RmsNorm
        self.micro_op_kernels.insert(
            std::mem::discriminant(&MicroOpType::RmsNorm {
                eps: 0.0,
                hidden_size: 0,
            }),
            Box::new(RmsNormKernel::new()?),
        );

        // RoPE
        self.micro_op_kernels.insert(
            std::mem::discriminant(&MicroOpType::RoPE {
                theta: 0.0,
                max_seq_len: 0,
                rotary_dim: 0,
            }),
            Box::new(RoPEKernel::new()?),
        );

        // Swiglu
        self.micro_op_kernels.insert(
            std::mem::discriminant(&MicroOpType::Swiglu),
            Box::new(SwigluKernel::new()?),
        );

        Ok(())
    }

    fn get_device_properties(device_id: i32) -> Result<CudaDeviceProperties> {
        unsafe {
            let mut props: cudaDeviceProp = std::mem::zeroed();
            cuda_check(cudaGetDeviceProperties(&mut props, device_id))?;

            Ok(CudaDeviceProperties {
                name: std::ffi::CStr::from_ptr(props.name.as_ptr())
                    .to_string_lossy()
                    .to_string(),
                total_memory: props.totalGlobalMem,
                compute_capability: (props.major, props.minor),
                multiprocessor_count: props.multiProcessorCount,
                max_threads_per_block: props.maxThreadsPerBlock,
                max_threads_per_multiprocessor: props.maxThreadsPerMultiProcessor,
                warp_size: props.warpSize,
            })
        }
    }
}

impl Backend for CudaBackend {
    fn execute_micro_op(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
    ) -> Result<()> {
        let kernel = self.micro_op_kernels
            .get(&std::mem::discriminant(&op.op_type))
            .ok_or_else(|| RullurError::UnsupportedOp(
                format!("No CUDA kernel for {:?}", op.op_type)
            ))?;

        // Get input/output buffer pointers
        let input_ptrs: Vec<*const u8> = op.inputs
            .iter()
            .map(|tid| self.buffer_allocator.get_ptr(buffers[tid]))
            .collect::<Result<Vec<_>>>()?;

        let output_ptrs: Vec<*mut u8> = op.outputs
            .iter()
            .map(|tid| self.buffer_allocator.get_mut_ptr(buffers[tid]))
            .collect::<Result<Vec<_>>>()?;

        // Execute kernel
        unsafe {
            kernel.execute(
                &input_ptrs,
                &output_ptrs,
                op,
                self.streams[0].handle,
            )?;
        }

        Ok(())
    }

    fn allocate_buffer(&self, shape: &TensorShape) -> Result<BufferId> {
        self.buffer_allocator.allocate(shape.size_bytes())
    }

    fn free_buffer(&self, buffer_id: BufferId) -> Result<()> {
        self.buffer_allocator.free(buffer_id)
    }

    fn synchronize(&self) -> Result<()> {
        unsafe {
            cuda_check(cudaDeviceSynchronize())?;
        }
        Ok(())
    }

    fn backend_type(&self) -> BackendType {
        match self.device_properties.compute_capability {
            (8, _) => BackendType::CudaAmpere,
            (9, _) => BackendType::CudaHopper,
            _ => BackendType::CudaAmpere, // fallback
        }
    }

    fn total_memory(&self) -> usize {
        self.device_properties.total_memory
    }

    fn free_memory(&self) -> usize {
        self.buffer_allocator.free_memory()
    }

    // ... other methods
}

#[derive(Debug, Clone)]
pub struct CudaDeviceProperties {
    pub name: String,
    pub total_memory: usize,
    pub compute_capability: (i32, i32),
    pub multiprocessor_count: i32,
    pub max_threads_per_block: i32,
    pub max_threads_per_multiprocessor: i32,
    pub warp_size: i32,
}
```

---

### 3.2 CUDA Kernel Trait

```rust
pub trait CudaKernel: Send + Sync {
    unsafe fn execute(
        &self,
        inputs: &[*const u8],
        outputs: &[*mut u8],
        op: &MicroOp,
        stream: cudaStream_t,
    ) -> Result<()>;

    fn get_launch_config(
        &self,
        op: &MicroOp,
        device_props: &CudaDeviceProperties,
    ) -> LaunchConfig;
}

#[derive(Debug, Clone)]
pub struct LaunchConfig {
    pub grid_dim: (u32, u32, u32),
    pub block_dim: (u32, u32, u32),
    pub shared_mem_bytes: usize,
}

impl LaunchConfig {
    pub fn new_1d(num_elements: usize, threads_per_block: u32) -> Self {
        let num_blocks = (num_elements as u32 + threads_per_block - 1) / threads_per_block;
        Self {
            grid_dim: (num_blocks, 1, 1),
            block_dim: (threads_per_block, 1, 1),
            shared_mem_bytes: 0,
        }
    }

    pub fn new_2d(
        dim_x: usize,
        dim_y: usize,
        threads_x: u32,
        threads_y: u32,
    ) -> Self {
        let blocks_x = (dim_x as u32 + threads_x - 1) / threads_x;
        let blocks_y = (dim_y as u32 + threads_y - 1) / threads_y;
        Self {
            grid_dim: (blocks_x, blocks_y, 1),
            block_dim: (threads_x, threads_y, 1),
            shared_mem_bytes: 0,
        }
    }
}
```

---

### 3.3 Memory Allocator

```rust
pub struct CudaAllocator {
    allocations: HashMap<BufferId, CudaAllocation>,
    next_id: AtomicU64,
    total_allocated: AtomicUsize,
}

struct CudaAllocation {
    ptr: *mut u8,
    size: usize,
}

impl CudaAllocator {
    pub fn new() -> Self {
        Self {
            allocations: HashMap::new(),
            next_id: AtomicU64::new(0),
            total_allocated: AtomicUsize::new(0),
        }
    }

    pub fn allocate(&mut self, size: usize) -> Result<BufferId> {
        let mut ptr: *mut u8 = std::ptr::null_mut();

        unsafe {
            cuda_check(cudaMalloc(
                &mut ptr as *mut *mut u8 as *mut *mut c_void,
                size,
            ))?;
        }

        let id = BufferId(self.next_id.fetch_add(1, Ordering::SeqCst));
        self.allocations.insert(id, CudaAllocation { ptr, size });
        self.total_allocated.fetch_add(size, Ordering::SeqCst);

        Ok(id)
    }

    pub fn free(&mut self, buffer_id: BufferId) -> Result<()> {
        let allocation = self.allocations
            .remove(&buffer_id)
            .ok_or_else(|| RullurError::AllocationError(
                format!("Buffer {:?} not found", buffer_id)
            ))?;

        unsafe {
            cuda_check(cudaFree(allocation.ptr as *mut c_void))?;
        }

        self.total_allocated.fetch_sub(allocation.size, Ordering::SeqCst);

        Ok(())
    }

    pub fn get_ptr(&self, buffer_id: BufferId) -> Result<*const u8> {
        self.allocations
            .get(&buffer_id)
            .map(|a| a.ptr as *const u8)
            .ok_or_else(|| RullurError::AllocationError(
                format!("Buffer {:?} not found", buffer_id)
            ))
    }

    pub fn get_mut_ptr(&self, buffer_id: BufferId) -> Result<*mut u8> {
        self.allocations
            .get(&buffer_id)
            .map(|a| a.ptr)
            .ok_or_else(|| RullurError::AllocationError(
                format!("Buffer {:?} not found", buffer_id)
            ))
    }

    pub fn free_memory(&self) -> usize {
        unsafe {
            let mut free: usize = 0;
            let mut total: usize = 0;
            cudaMemGetInfo(&mut free, &mut total);
            free
        }
    }
}
```

---

## 4. Model Loader Specifications (`rullur-model-loader`)

### 4.1 Model Metadata

```rust
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMetadata {
    pub architecture: ModelArchitecture,
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
}

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
pub enum ModelArchitecture {
    Llama,
    Mistral,
    Mixtral,
    Phi,
    Gemma,
    Qwen,
}
```

---

### 4.2 Weight Store

```rust
pub struct WeightStore {
    tensors: HashMap<String, TensorStorage>,
    layout_optimizer: LayoutOptimizer,
    mmap_mode: bool,
    mmap_file: Option<memmap2::Mmap>,
}

impl WeightStore {
    pub fn load_from_safetensors(path: &Path) -> Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { memmap2::Mmap::map(&file)? };

        // Parse SafeTensors header
        let header_size = u64::from_le_bytes(mmap[0..8].try_into().unwrap()) as usize;
        let header_bytes = &mmap[8..8 + header_size];
        let header: SafeTensorsHeader = serde_json::from_slice(header_bytes)?;

        let mut tensors = HashMap::new();

        for (name, info) in header.tensors {
            let tensor_storage = TensorStorage {
                buffer_id: BufferId(0), // Will be set when loaded to GPU
                shape: TensorShape::new(info.shape, info.dtype),
                offset: info.data_offsets[0] + 8 + header_size,
                strides: compute_strides(&info.shape),
            };
            tensors.insert(name, tensor_storage);
        }

        Ok(Self {
            tensors,
            layout_optimizer: LayoutOptimizer::new(),
            mmap_mode: true,
            mmap_file: Some(mmap),
        })
    }

    pub fn get_weight(&self, name: &str) -> Result<&TensorStorage> {
        self.tensors
            .get(name)
            .ok_or_else(|| RullurError::ModelLoadError(
                format!("Weight '{}' not found", name)
            ))
    }

    pub fn optimize_for_backend(&mut self, backend: BackendType) {
        self.layout_optimizer.optimize(backend, &mut self.tensors);
    }

    pub fn upload_to_gpu(&mut self, backend: &dyn Backend) -> Result<()> {
        for (name, storage) in &mut self.tensors {
            // Allocate GPU buffer
            let buffer_id = backend.allocate_buffer(&storage.shape)?;

            // Copy from mmap to GPU
            if let Some(mmap) = &self.mmap_file {
                let data = &mmap[storage.offset..storage.offset + storage.shape.size_bytes()];
                backend.copy_host_to_device(data, buffer_id)?;
            }

            storage.buffer_id = buffer_id;
        }

        Ok(())
    }
}

#[derive(Deserialize)]
struct SafeTensorsHeader {
    tensors: HashMap<String, TensorInfo>,
}

#[derive(Deserialize)]
struct TensorInfo {
    dtype: String,
    shape: Vec<usize>,
    data_offsets: Vec<usize>,
}
```

---

## 5. Executor Specifications (`rullur-executor`)

### 5.1 Executor API

```rust
pub struct Executor {
    backend: Box<dyn Backend>,
    micro_op_sequence: Vec<MicroOp>,
    buffer_manager: BufferManager,
    kv_cache_manager: KVCacheManager,
    micro_op_library: Arc<MicroOpLibrary>,
}

impl Executor {
    pub fn new(
        backend: Box<dyn Backend>,
        ops: Vec<MicroOp>,
        library: Arc<MicroOpLibrary>,
    ) -> Result<Self> {
        Ok(Self {
            backend,
            micro_op_sequence: ops,
            buffer_manager: BufferManager::new(),
            kv_cache_manager: KVCacheManager::new(),
            micro_op_library: library,
        })
    }

    /// Execute prefill phase
    pub fn execute_prefill(
        &mut self,
        tokens: &[Token],
    ) -> Result<KVCacheHandle> {
        let batch_size = 1;
        let seq_len = tokens.len();

        // Allocate buffers
        let buffers = self.buffer_manager
            .allocate_for_prefill(batch_size, seq_len)?;

        // Allocate KV cache
        let kv_handle = self.kv_cache_manager.allocate(seq_len)?;

        // Execute micro-ops
        for op in &self.micro_op_sequence {
            self.execute_micro_op(op, batch_size, seq_len, &buffers)?;
        }

        Ok(kv_handle)
    }

    /// Execute single decode step
    pub fn execute_decode(
        &mut self,
        kv_handle: KVCacheHandle,
    ) -> Result<Token> {
        let batch_size = 1;
        let seq_len = 1;

        // Get buffers for decode
        let buffers = self.buffer_manager
            .allocate_for_decode(batch_size, seq_len)?;

        // Execute micro-ops (with KV cache)
        for op in &self.micro_op_sequence {
            self.execute_micro_op(op, batch_size, seq_len, &buffers)?;
        }

        // Sample next token
        let logits = self.buffer_manager.get_logits(&buffers)?;
        let next_token = self.sample_token(logits)?;

        Ok(next_token)
    }

    fn execute_micro_op(
        &mut self,
        op_template: &MicroOp,
        batch_size: usize,
        seq_len: usize,
        buffers: &BufferMap,
    ) -> Result<()> {
        // Specialize op for current shapes
        let specialized = self.specialize_op(op_template, batch_size, seq_len)?;

        // Execute via backend
        self.backend.execute_micro_op(&specialized, buffers)?;

        Ok(())
    }

    fn specialize_op(
        &self,
        template: &MicroOp,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<MicroOp> {
        let mut specialized = template.clone();

        match &mut specialized.op_type {
            MicroOpType::Gemm { m, .. } => {
                *m = batch_size;
            }
            MicroOpType::FlashAttention { seq_len: s, .. } => {
                *s = seq_len;
            }
            _ => {}
        }

        Ok(specialized)
    }

    fn sample_token(&self, logits: &[f32]) -> Result<Token> {
        // Simple greedy sampling for now
        let max_idx = logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(idx, _)| idx)
            .unwrap();

        Ok(Token(max_idx as u32))
    }
}

pub type Token = u32;

#[derive(Debug, Copy, Clone)]
pub struct KVCacheHandle(usize);
```

---

### 5.2 Buffer Manager

```rust
pub struct BufferManager {
    activation_buffers: HashMap<TensorId, BufferId>,
    backend: Option<Box<dyn Backend>>,
}

impl BufferManager {
    pub fn new() -> Self {
        Self {
            activation_buffers: HashMap::new(),
            backend: None,
        }
    }

    pub fn allocate_for_prefill(
        &mut self,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<BufferMap> {
        // Allocate buffers for all intermediate activations
        let mut buffer_map = HashMap::new();

        // TODO: Implement actual allocation logic

        Ok(buffer_map)
    }

    pub fn allocate_for_decode(
        &mut self,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<BufferMap> {
        // Reuse buffers from prefill if possible
        let mut buffer_map = HashMap::new();

        // TODO: Implement actual allocation logic

        Ok(buffer_map)
    }

    pub fn get_logits(&self, buffers: &BufferMap) -> Result<Vec<f32>> {
        // TODO: Copy logits from GPU to CPU
        Ok(vec![])
    }
}
```

---

### 5.3 KV Cache Manager

```rust
pub struct KVCacheManager {
    blocks: Vec<KVCacheBlock>,
    free_blocks: Vec<usize>,
    block_size: usize, // tokens per block
}

impl KVCacheManager {
    pub fn new() -> Self {
        Self {
            blocks: Vec::new(),
            free_blocks: Vec::new(),
            block_size: 16,
        }
    }

    pub fn allocate(&mut self, num_tokens: usize) -> Result<KVCacheHandle> {
        let num_blocks = (num_tokens + self.block_size - 1) / self.block_size;

        // TODO: Implement allocation logic

        Ok(KVCacheHandle(0))
    }

    pub fn free(&mut self, handle: KVCacheHandle) -> Result<()> {
        // TODO: Implement deallocation logic
        Ok(())
    }
}

struct KVCacheBlock {
    buffer_id: BufferId,
    capacity: usize,
    used: usize,
}
```

---

## 6. API Server Specifications (`rullur-api`)

### 6.1 Request/Response Types

```rust
#[derive(Debug, Clone, Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
    pub model: Option<String>,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub top_k: Option<usize>,
    pub stop: Option<Vec<String>>,
    pub stream: Option<bool>,
}

#[derive(Debug, Clone, Serialize)]
pub struct GenerateResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<Choice>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize)]
pub struct Choice {
    pub index: usize,
    pub text: String,
    pub finish_reason: String,
    pub logprobs: Option<Logprobs>,
}

#[derive(Debug, Clone, Serialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

#[derive(Debug, Clone, Serialize)]
pub struct Logprobs {
    pub tokens: Vec<String>,
    pub token_logprobs: Vec<f32>,
    pub top_logprobs: Vec<HashMap<String, f32>>,
}
```

---

### 6.2 API Server

```rust
pub struct ApiServer {
    executor: Arc<Mutex<Executor>>,
    model_metadata: ModelMetadata,
    tokenizer: Arc<Tokenizer>,
}

impl ApiServer {
    pub fn new(
        executor: Executor,
        metadata: ModelMetadata,
        tokenizer: Tokenizer,
    ) -> Self {
        Self {
            executor: Arc::new(Mutex::new(executor)),
            model_metadata: metadata,
            tokenizer: Arc::new(tokenizer),
        }
    }

    pub async fn generate(
        &self,
        request: GenerateRequest,
    ) -> Result<GenerateResponse> {
        // Tokenize
        let tokens = self.tokenizer.encode(&request.prompt)?;

        // Execute
        let mut executor = self.executor.lock().await;
        let kv_handle = executor.execute_prefill(&tokens)?;

        // Decode loop
        let mut generated_tokens = Vec::new();
        let max_tokens = request.max_tokens.unwrap_or(100);

        for _ in 0..max_tokens {
            let next_token = executor.execute_decode(kv_handle)?;

            // Check for stop token
            if next_token.0 == self.tokenizer.eos_token_id() {
                break;
            }

            generated_tokens.push(next_token);
        }

        // Detokenize
        let text = self.tokenizer.decode(&generated_tokens)?;

        // Build response
        Ok(GenerateResponse {
            id: uuid::Uuid::new_v4().to_string(),
            object: "text_completion".to_string(),
            created: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_secs(),
            model: request.model.unwrap_or_else(|| "unknown".to_string()),
            choices: vec![Choice {
                index: 0,
                text,
                finish_reason: "stop".to_string(),
                logprobs: None,
            }],
            usage: Usage {
                prompt_tokens: tokens.len(),
                completion_tokens: generated_tokens.len(),
                total_tokens: tokens.len() + generated_tokens.len(),
            },
        })
    }

    pub fn router() -> Router {
        Router::new()
            .route("/v1/completions", post(Self::handle_completion))
            .route("/health", get(Self::health_check))
    }

    async fn handle_completion(
        State(server): State<Arc<ApiServer>>,
        Json(request): Json<GenerateRequest>,
    ) -> Result<Json<GenerateResponse>, StatusCode> {
        server
            .generate(request)
            .await
            .map(Json)
            .map_err(|_| StatusCode::INTERNAL_SERVER_ERROR)
    }

    async fn health_check() -> &'static str {
        "OK"
    }
}
```

---

## 7. Testing Specifications

### 7.1 Unit Test Requirements

Every crate must have unit tests covering:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic_functionality() {
        // Basic functionality test
    }

    #[test]
    fn test_error_handling() {
        // Error cases
    }

    #[test]
    fn test_edge_cases() {
        // Edge cases (empty input, max size, etc.)
    }

    #[test]
    fn test_thread_safety() {
        // Concurrent access if applicable
    }
}
```

### 7.2 Integration Test Requirements

```rust
#[cfg(test)]
mod integration_tests {
    #[test]
    fn test_end_to_end_inference() {
        // Full inference pipeline
    }

    #[test]
    fn test_correctness_vs_reference() {
        // Compare outputs with HuggingFace/PyTorch
    }

    #[test]
    fn test_memory_leaks() {
        // Run many iterations, check memory growth
    }
}
```

### 7.3 Benchmark Requirements

```rust
use criterion::{black_box, criterion_group, criterion_main, Criterion};

fn bench_micro_op_dispatch(c: &mut Criterion) {
    c.bench_function("micro_op_dispatch", |b| {
        b.iter(|| {
            // Benchmark dispatch overhead
        });
    });
}

fn bench_inference(c: &mut Criterion) {
    c.bench_function("llama_inference", |b| {
        b.iter(|| {
            // Benchmark full inference
        });
    });
}

criterion_group!(benches, bench_micro_op_dispatch, bench_inference);
criterion_main!(benches);
```

---

This specification provides the detailed API contracts and data structures needed to begin implementation.
