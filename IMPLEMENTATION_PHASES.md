# Rullur Implementation Phases

## Phase 1: Core Engine & Proof of Concept (Months 1-3)

### Objective
Prove the micro-op hypothesis: demonstrate that zero-compilation micro-op dispatch is faster than JIT-compiled approaches for LLM inference.

### Crates to Build

#### 1.1 `rullur-core` (Week 1)
**Deliverables:**
```rust
// Core type system
pub struct TensorShape { dims: Vec<usize>, dtype: DataType, layout: TensorLayout }
pub enum DataType { F32, F16, BF16, INT8, INT4, NF4, FP8E4M3, FP8E5M2 }
pub struct MicroOp { id, op_type, inputs, outputs, attributes, hardware_hint }
pub trait Backend: Send + Sync {
    fn execute_micro_op(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()>;
    fn allocate_buffer(&self, shape: &TensorShape) -> Result<BufferId>;
    fn synchronize(&self) -> Result<()>;
}
pub enum RullurError { Backend, OutOfMemory, UnsupportedOp, CacheMiss }
```

**Testing:**
- [ ] Type serialization/deserialization (bincode, serde)
- [ ] Property-based testing for tensor shape validation
- [ ] Error type conversions
- [ ] Trait object safety tests

**Success Criteria:**
- All core types compile with zero unsafe code outside Backend trait
- Comprehensive test coverage (>90%)
- Documentation with examples

---

#### 1.2 `rullur-micro-ops` (Weeks 2-3)
**Deliverables - Minimal Op Set:**
```rust
pub enum MicroOpType {
    // Matrix operations (CRITICAL PATH)
    Gemm { trans_a: bool, trans_b: bool, m: usize, n: usize, k: usize },

    // Attention (CRITICAL PATH)
    FlashAttention {
        num_heads: usize,
        head_dim: usize,
        seq_len: usize,
        causal: bool
    },

    // Normalization
    RmsNorm { eps: f32, hidden_size: usize },

    // Positional encoding
    RoPE { theta: f32, max_seq_len: usize, rotary_dim: usize },

    // Activations
    Swiglu,

    // Sampling
    TopPTopKSample { top_p: f32, top_k: usize, temperature: f32 },
}

pub struct MicroOpLibrary {
    ops: HashMap<MicroOpSignature, MicroOpImplementation>,
    fallback_chain: Vec<FallbackStrategy>,
}

impl MicroOpLibrary {
    pub fn lookup(&self, signature: &MicroOpSignature) -> Result<&MicroOpImpl>;
    pub fn register_op(&mut self, sig: MicroOpSignature, impl: MicroOpImpl);

    // CRITICAL: Measure this overhead
    pub fn dispatch_overhead(&self) -> Duration;
}
```

**Testing:**
- [ ] Micro-op signature matching (exact + compatible variants)
- [ ] Fallback chain execution
- [ ] **BENCHMARK: Dispatch overhead** (target: <100ns per lookup)
- [ ] Registry thread-safety tests

**Success Criteria:**
- Op registry supports 6 core operations
- Dispatch overhead measured and documented
- Fallback mechanism works correctly

---

#### 1.3 `rullur-cuda` (Weeks 3-5)
**Deliverables - NVIDIA Ampere/Hopper Only:**
```rust
pub struct CudaBackend {
    device: CudaDevice,
    stream: CudaStream,
    micro_op_kernels: HashMap<MicroOpType, CudaKernel>,
    kernel_cache: KernelCache,
}

impl Backend for CudaBackend {
    fn execute_micro_op(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        let kernel = self.micro_op_kernels.get(&op.op_type)?;
        let config = self.compute_launch_config(op)?;

        // CRITICAL: Measure kernel launch overhead
        let start = Instant::now();
        unsafe { kernel.launch(config.grid, config.block, config.shmem, buffers)?; }
        let launch_time = start.elapsed();

        metrics::record_kernel_launch(launch_time);
        Ok(())
    }
}

// Pre-compiled kernels (link against cuBLAS, FlashAttention-2)
extern "C" {
    fn gemm_f16_ampere(M: i32, N: i32, K: i32, A: *const f16, B: *const f16, C: *mut f16);
    fn gemm_f16_hopper(M: i32, N: i32, K: i32, A: *const f16, B: *const f16, C: *mut f16);
    fn flash_attention_v2_fwd(/* FlashAttention-2 params */);
    fn rms_norm_f16(/* params */);
    fn rope_f16(/* params */);
    fn swiglu_f16(/* params */);
}
```

**Kernel Implementation Strategy:**
- **Week 3:** GEMM wrapper around cuBLASLt (Ampere + Hopper)
- **Week 4:** FlashAttention-2 integration (use existing lib), RmsNorm, RoPE kernels
- **Week 5:** Swiglu, TopP/TopK sampling kernels

**Testing:**
- [ ] GEMM correctness vs NumPy (float16, bfloat16)
- [ ] FlashAttention vs reference implementation
- [ ] **BENCHMARK: Kernel performance vs cuBLAS directly** (target: <5% overhead)
- [ ] Memory allocation/deallocation stress tests
- [ ] Multi-stream execution tests

**Success Criteria:**
- All 6 micro-ops execute correctly on A100/H100
- Performance within 5% of direct cuBLAS/FA2 calls
- Zero memory leaks under stress testing

---

#### 1.4 `rullur-model-loader` (Week 6)
**Deliverables - SafeTensors Only:**
```rust
pub struct ModelLoader {
    format_handlers: HashMap<ModelFormat, Box<dyn FormatHandler>>,
}

pub enum ModelFormat {
    SafeTensors,  // ONLY THIS IN PHASE 1
}

pub struct ModelMetadata {
    pub architecture: ModelArchitecture,  // Only Llama for now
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

pub struct WeightStore {
    tensors: HashMap<String, TensorStorage>,
    layout_optimizer: LayoutOptimizer,
    mmap_mode: bool,  // Memory-map weights for large models
}

impl WeightStore {
    pub fn load_from_safetensors(path: &Path) -> Result<Self>;

    pub fn optimize_for_backend(&mut self, backend: BackendType) {
        match backend {
            BackendType::CudaAmpere | BackendType::CudaHopper => {
                // Reorder for tensor core access patterns
                self.layout_optimizer.transpose_for_tensor_cores();
            }
            _ => {}
        }
    }

    pub fn get_weight(&self, name: &str) -> Result<&TensorStorage>;
}
```

**Testing:**
- [ ] Load Llama-2-7B, Llama-2-13B, Llama-2-70B from SafeTensors
- [ ] Validate metadata parsing
- [ ] Memory-mapped loading for >40GB models
- [ ] Weight tensor correctness (checksum validation)

**Success Criteria:**
- Loads all Llama-2 variants successfully
- Memory usage reasonable (mmap for large models)
- Weight access latency <1ms

---

#### 1.5 `rullur-decomposer` (Week 7)
**Deliverables - Llama Architecture Only:**
```rust
pub struct Decomposer {
    strategies: HashMap<ModelArchitecture, Box<dyn DecompositionStrategy>>,
}

pub struct LlamaDecomposer {
    metadata: ModelMetadata,
}

impl DecompositionStrategy for LlamaDecomposer {
    fn decompose_layer(&self, layer_idx: usize) -> Result<Vec<MicroOp>> {
        let mut ops = Vec::new();

        // Input LayerNorm
        ops.push(MicroOp {
            op_type: MicroOpType::RmsNorm {
                eps: self.metadata.rms_norm_eps,
                hidden_size: self.metadata.hidden_size,
            },
            inputs: vec![TensorId::activation(layer_idx, "input")],
            outputs: vec![TensorId::activation(layer_idx, "norm1")],
            ..Default::default()
        });

        // Attention QKV projection
        ops.push(MicroOp {
            op_type: MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: 1, // will be batch size
                n: (self.metadata.num_heads + 2 * self.metadata.num_kv_heads)
                    * (self.metadata.hidden_size / self.metadata.num_heads),
                k: self.metadata.hidden_size,
            },
            // ... rest of GEMM params
        });

        // RoPE
        ops.push(MicroOp {
            op_type: MicroOpType::RoPE {
                theta: self.metadata.rope_theta,
                max_seq_len: self.metadata.max_seq_len,
                rotary_dim: self.metadata.hidden_size / self.metadata.num_heads,
            },
            // ...
        });

        // FlashAttention
        ops.push(MicroOp {
            op_type: MicroOpType::FlashAttention {
                num_heads: self.metadata.num_heads,
                head_dim: self.metadata.hidden_size / self.metadata.num_heads,
                seq_len: 0,  // Dynamic, filled at runtime
                causal: true,
            },
            // ...
        });

        // Attention output projection
        // Post-attention norm
        // MLP gate projection
        // Swiglu
        // MLP down projection
        // Residual add

        Ok(ops)
    }

    fn decompose_full_model(&self) -> Result<Vec<MicroOp>> {
        let mut all_ops = Vec::new();

        // Embedding (CPU operation for now)
        all_ops.push(MicroOp::embedding());

        // All transformer layers
        for layer_idx in 0..self.metadata.num_layers {
            all_ops.extend(self.decompose_layer(layer_idx)?);
        }

        // Final norm + LM head
        all_ops.push(MicroOp::rms_norm_final());
        all_ops.push(MicroOp::gemm_lm_head());

        Ok(all_ops)
    }
}
```

**Testing:**
- [ ] Decompose Llama-2-7B (verify op count matches architecture)
- [ ] Validate micro-op sequence produces correct tensor shapes
- [ ] **CRITICAL: Compare decomposed execution vs PyTorch** (numerical accuracy)

**Success Criteria:**
- Correct decomposition for all Llama variants
- Micro-op count reasonable (~200-300 ops per layer)
- Numerical validation passes (max error <1e-3)

---

#### 1.6 `rullur-executor` (Weeks 8-9)
**Deliverables:**
```rust
pub struct Executor {
    backend: Box<dyn Backend>,
    micro_op_sequence: Vec<MicroOp>,
    buffer_manager: BufferManager,
    kv_cache: KVCacheManager,
}

pub struct BufferManager {
    buffers: HashMap<TensorId, Buffer>,
    allocator: BumpAllocator,  // Simple for Phase 1
}

pub struct KVCacheManager {
    cache_blocks: Vec<CacheBlock>,
    free_blocks: Vec<BlockId>,
    block_size: usize,  // e.g., 16 tokens per block
}

impl Executor {
    pub fn new(backend: Box<dyn Backend>, ops: Vec<MicroOp>) -> Result<Self>;

    pub fn execute_prefill(
        &mut self,
        tokens: &[Token],
    ) -> Result<KVCacheHandle> {
        // Allocate buffers for all activations
        let buffers = self.buffer_manager.allocate_for_prefill(tokens.len())?;

        // Allocate KV cache
        let kv_handle = self.kv_cache.allocate(tokens.len())?;

        // Execute micro-ops sequentially
        for op in &self.micro_op_sequence {
            let start = Instant::now();
            self.backend.execute_micro_op(op, &buffers)?;
            metrics::record_micro_op_time(&op.op_type, start.elapsed());
        }

        Ok(kv_handle)
    }

    pub fn execute_decode(
        &mut self,
        kv_handle: KVCacheHandle,
    ) -> Result<Token> {
        // Execute one token generation
        // ...
    }
}
```

**Testing:**
- [ ] End-to-end Llama inference (prefill + decode)
- [ ] Compare output tokens with HuggingFace Transformers
- [ ] Memory usage validation
- [ ] **BENCHMARK: Prefill throughput** (tokens/sec)
- [ ] **BENCHMARK: Decode latency** (ms/token)
- [ ] **BENCHMARK: Compare vs vLLM on same hardware**

**Success Criteria:**
- Generates identical tokens as HuggingFace (greedy decoding)
- No memory leaks
- **CRITICAL: Comparable or better performance than vLLM**

---

#### 1.7 `rullur-api` (Week 10)
**Deliverables - Basic HTTP API:**
```rust
use axum::{Router, Json};

pub struct ApiServer {
    executor: Arc<Mutex<Executor>>,
    model_metadata: ModelMetadata,
}

#[derive(Deserialize)]
pub struct GenerateRequest {
    pub prompt: String,
    pub max_tokens: Option<usize>,
    pub temperature: Option<f32>,
    pub top_p: Option<f32>,
    pub stream: Option<bool>,
}

#[derive(Serialize)]
pub struct GenerateResponse {
    pub text: String,
    pub tokens: Vec<String>,
    pub finish_reason: String,
}

impl ApiServer {
    pub async fn generate(
        &self,
        Json(request): Json<GenerateRequest>
    ) -> Result<Json<GenerateResponse>> {
        // Tokenize (use tokenizers crate)
        let tokens = self.tokenize(&request.prompt)?;

        // Prefill
        let mut executor = self.executor.lock().await;
        let kv_handle = executor.execute_prefill(&tokens)?;

        // Decode loop
        let mut generated_tokens = Vec::new();
        let max_tokens = request.max_tokens.unwrap_or(100);

        for _ in 0..max_tokens {
            let next_token = executor.execute_decode(kv_handle)?;
            if next_token == EOS_TOKEN {
                break;
            }
            generated_tokens.push(next_token);
        }

        // Detokenize
        let text = self.detokenize(&generated_tokens)?;

        Ok(Json(GenerateResponse {
            text,
            tokens: generated_tokens.iter().map(|t| t.to_string()).collect(),
            finish_reason: "stop".to_string(),
        }))
    }
}
```

**Testing:**
- [ ] Basic /generate endpoint
- [ ] Streaming response (SSE)
- [ ] Error handling (invalid requests, OOM)
- [ ] Concurrent request handling (simple mutex for Phase 1)

**Success Criteria:**
- Functional HTTP API
- Compatible with basic OpenAI-style requests
- Can generate coherent text from Llama-2-7B

---

### Phase 1 Milestones

**Week 6 Checkpoint:**
- [ ] Core types defined
- [ ] Micro-op registry functional
- [ ] CUDA backend executes basic GEMM
- [ ] **DECISION POINT: Is micro-op dispatch overhead acceptable?**

**Week 10 Checkpoint:**
- [ ] Full Llama-2-7B inference working
- [ ] **BENCHMARK: Compare vs vLLM (single batch, greedy decoding)**
- [ ] **DECISION POINT: Are we competitive? Continue or pivot?**

**Week 12 Deliverable:**
- [ ] Working demo: HTTP API serving Llama-2-7B
- [ ] Performance report comparing to vLLM
- [ ] Documentation for all Phase 1 crates

---

## Phase 2: Production Features (Months 4-6)

### Objective
Build production-grade single-node serving with continuous batching, quantization, and multi-GPU support.

### Crates to Build

#### 2.1 `rullur-scheduler` (Weeks 13-15)
**Deliverables:**
```rust
pub struct Scheduler {
    continuous_batcher: ContinuousBatcher,
    memory_manager: MemoryManager,
    running_requests: Vec<RunningRequest>,
    waiting_queue: PriorityQueue<InferenceRequest>,
}

pub struct ContinuousBatcher {
    max_batch_size: usize,
    max_batch_tokens: usize,
}

impl ContinuousBatcher {
    pub fn schedule_iteration(&mut self) -> ScheduledBatch {
        let mut batch = ScheduledBatch::new();

        // Add decode requests (priority)
        for req in &self.running_requests {
            if batch.can_add(req) {
                batch.add_decode(req);
            }
        }

        // Fill with prefill requests
        while let Some(req) = self.waiting_queue.peek() {
            if batch.can_add(req) {
                batch.add_prefill(self.waiting_queue.pop().unwrap());
            } else {
                break;
            }
        }

        batch
    }
}

// CRITICAL: Define "Speculative Memory Management"
pub struct MemoryManager {
    total_memory: usize,

    // Predictive allocation based on request patterns
    predictor: AllocationPredictor,

    // Pool of pre-allocated blocks
    block_pools: HashMap<BlockSize, BlockPool>,

    // Active allocations
    allocations: HashMap<RequestId, Allocation>,
}

impl MemoryManager {
    pub fn can_allocate(&self, request: &InferenceRequest) -> bool {
        let predicted_usage = self.predictor.predict_memory_usage(request);
        self.get_available_memory() >= predicted_usage
    }

    pub fn allocate(&mut self, request: &InferenceRequest) -> Result<Allocation> {
        // Speculative: Pre-allocate based on max_tokens prediction
        let max_tokens = self.predictor.predict_max_tokens(request);
        let blocks = self.allocate_blocks(max_tokens)?;

        Ok(Allocation {
            request_id: request.id,
            blocks,
            committed_tokens: 0,
            reserved_tokens: max_tokens,
        })
    }

    // If prediction was wrong, reallocate
    pub fn adjust_allocation(&mut self, req_id: RequestId, actual_tokens: usize) -> Result<()> {
        // This is where "speculative" pays off or gets corrected
    }
}

pub struct AllocationPredictor {
    // ML model or heuristics to predict memory needs
    historical_patterns: HashMap<String, MemoryPattern>,
}
```

**Testing:**
- [ ] Continuous batching correctness (mixed prefill/decode)
- [ ] Memory manager stress tests
- [ ] **BENCHMARK: Throughput with continuous batching vs Phase 1**
- [ ] **BENCHMARK: Compare scheduling efficiency vs vLLM**

**Success Criteria:**
- 3-5x throughput improvement over Phase 1 (single request at a time)
- Memory utilization >80% under load
- No request starvation

**Documentation Required:**
- [ ] **White paper: Speculative Memory vs PagedAttention**
  - Mathematical comparison
  - Benchmark results
  - Tradeoff analysis

---

#### 2.2 `rullur-quantization` (Weeks 16-18)
**Deliverables - GPTQ Only:**
```rust
pub struct QuantizationEngine {
    handlers: HashMap<QuantMethod, Box<dyn QuantHandler>>,
}

pub enum QuantMethod {
    GPTQ { bits: u8, group_size: usize },
    // AWQ, SqueezeLLM, NF4 in Phase 3
}

pub trait QuantHandler {
    // For fallback: dequantize then compute
    fn dequantize(&self, data: &[u8], scale: &[f16], zero: &[i32]) -> Vec<f16>;

    // CRITICAL: Compute in quantized space (4-bit)
    fn gemm_int4(
        &self,
        weight_q: &QuantizedTensor,  // 4-bit
        input: &Tensor,               // f16
        output: &mut Tensor,          // f16
    ) -> Result<()>;
}

pub struct QuantizedTensor {
    pub data: Vec<u8>,       // Packed 4-bit weights
    pub scale: Vec<f16>,     // Per-group scales
    pub zero: Vec<i32>,      // Per-group zero points
    pub group_size: usize,
    pub shape: TensorShape,
}

impl QuantHandler for GPTQHandler {
    fn gemm_int4(&self, weight_q: &QuantizedTensor, input: &Tensor, output: &mut Tensor) -> Result<()> {
        // Call CUDA kernel that computes directly in INT4
        // Uses INT32 accumulation, converts to F16 at end
        unsafe {
            cuda_gemm_int4_gptq(
                weight_q.data.as_ptr(),
                weight_q.scale.as_ptr(),
                weight_q.zero.as_ptr(),
                input.data_ptr(),
                output.data_ptr_mut(),
                weight_q.shape.dims[0],
                weight_q.shape.dims[1],
                weight_q.group_size,
            )?;
        }
        Ok(())
    }
}
```

**CUDA Kernels Needed:**
- GPTQ INT4 GEMM (using CUTLASS or custom)
- Dequantization kernels (fallback)

**Testing:**
- [ ] Load GPTQ Llama-2-7B model
- [ ] Numerical accuracy vs FP16 (within tolerance)
- [ ] **BENCHMARK: INT4 GEMM throughput vs FP16**
- [ ] Memory usage (should be ~4x lower)

**Success Criteria:**
- GPTQ models load and generate correctly
- 3-4x memory reduction
- Performance within 20% of FP16 (acceptable tradeoff)

---

#### 2.3 `rullur-multi-gpu` (Weeks 19-21)
**Deliverables - Tensor Parallelism Only:**
```rust
pub struct MultiGpuExecutor {
    topology: GpuTopology,
    devices: Vec<Box<dyn Backend>>,
    parallelism: ParallelismStrategy,
    communication: NcclCommunicator,
}

pub enum ParallelismStrategy {
    TensorParallel { tp_size: usize },
    // Pipeline, Data, Hybrid in Phase 3
}

pub struct GpuTopology {
    pub num_gpus: usize,
    pub interconnect: InterconnectType,  // NVLink, PCIe
    pub bandwidth_matrix: Vec<Vec<f32>>,
}

impl MultiGpuExecutor {
    pub fn partition_micro_ops(&self, ops: Vec<MicroOp>) -> Vec<Vec<MicroOp>> {
        match self.parallelism {
            ParallelismStrategy::TensorParallel { tp_size } => {
                self.partition_tensor_parallel(ops, tp_size)
            }
        }
    }

    fn partition_tensor_parallel(&self, ops: Vec<MicroOp>, tp_size: usize) -> Vec<Vec<MicroOp>> {
        // Split operations across GPUs
        // - Column-parallel for QKV, Gate projections
        // - Row-parallel for output projections
        // - Replicate norms, activations

        let mut gpu_ops = vec![Vec::new(); tp_size];

        for op in ops {
            match &op.op_type {
                MicroOpType::Gemm { .. } if self.is_column_parallel(op) => {
                    // Split weight matrix along columns
                    for gpu_id in 0..tp_size {
                        gpu_ops[gpu_id].push(self.slice_column(op, gpu_id, tp_size));
                    }
                }
                MicroOpType::Gemm { .. } if self.is_row_parallel(op) => {
                    // Split weight matrix along rows
                    for gpu_id in 0..tp_size {
                        gpu_ops[gpu_id].push(self.slice_row(op, gpu_id, tp_size));
                    }
                    // Add AllReduce after
                    for gpu_id in 0..tp_size {
                        gpu_ops[gpu_id].push(MicroOp::allreduce());
                    }
                }
                _ => {
                    // Replicate on all GPUs
                    for gpu_id in 0..tp_size {
                        gpu_ops[gpu_id].push(op.clone());
                    }
                }
            }
        }

        gpu_ops
    }

    pub async fn execute_parallel(&mut self, inputs: &[Token]) -> Result<Vec<Token>> {
        // Distribute inputs to all GPUs
        // Execute partitioned ops in parallel
        // Gather results
    }
}
```

**Testing:**
- [ ] 2-GPU, 4-GPU, 8-GPU tensor parallelism
- [ ] Correctness vs single GPU
- [ ] **BENCHMARK: Scaling efficiency** (2x GPUs → 1.8x throughput acceptable)
- [ ] NVLink bandwidth utilization

**Success Criteria:**
- Llama-2-70B runs on 4x A100 (tensor parallel)
- Scaling efficiency >85% for 2 GPUs, >70% for 8 GPUs
- Communication overhead <15%

---

#### 2.4 `rullur-cache` (Week 22)
**Deliverables - Local Prefix Caching:**
```rust
pub struct PrefixCache {
    cache: HashMap<PrefixHash, CachedPrefix>,
    radix_tree: RadixTree<CachedPrefix>,
    eviction_policy: LRUEviction,
}

pub struct CachedPrefix {
    pub tokens: Vec<Token>,
    pub kv_cache: KVCacheBlock,
    pub last_accessed: Instant,
    pub hit_count: usize,
}

impl PrefixCache {
    pub fn lookup(&self, tokens: &[Token]) -> Option<(usize, &CachedPrefix)> {
        // Find longest matching prefix using radix tree
        self.radix_tree.longest_prefix_match(tokens)
    }

    pub fn insert(&mut self, tokens: Vec<Token>, kv_cache: KVCacheBlock) {
        let hash = self.hash_prefix(&tokens);

        if self.is_full() {
            self.eviction_policy.evict_one(&mut self.cache);
        }

        self.cache.insert(hash, CachedPrefix {
            tokens,
            kv_cache,
            last_accessed: Instant::now(),
            hit_count: 0,
        });
    }
}
```

**Testing:**
- [ ] Prefix cache hit/miss correctness
- [ ] LRU eviction works correctly
- [ ] **BENCHMARK: Throughput improvement for repeated prefixes**

**Success Criteria:**
- Cache hit rate >80% for workloads with common prefixes
- 2-10x speedup for cached prefill

---

### Phase 2 Milestones

**Month 4 End:**
- [ ] Continuous batching working
- [ ] 5x throughput improvement over Phase 1

**Month 5 End:**
- [ ] GPTQ quantization working
- [ ] Multi-GPU tensor parallelism working

**Month 6 Deliverable:**
- [ ] Production-ready single-node serving
- [ ] **BENCHMARK: Match or exceed vLLM on standard benchmarks**
- [ ] Documentation and deployment guides

---

## Phase 3: Advanced Features (Months 7-12)

### Objective
Achieve feature parity with vLLM/SGLang advanced capabilities.

### Crates to Build

#### 3.1 `rullur-lora` (Weeks 25-26)
**Deliverables:**
```rust
pub struct LoraManager {
    base_model: ModelId,
    adapters: HashMap<AdapterId, LoraAdapter>,
    adapter_cache: AdapterCache,
}

pub struct LoraAdapter {
    pub rank: usize,
    pub alpha: f32,
    pub target_modules: Vec<String>,
    pub weights: HashMap<String, LoraWeight>,
}

impl LoraManager {
    // CRITICAL: Fused LoRA computation
    pub fn create_fused_gemm(
        &self,
        base_gemm: &MicroOp,
        adapter_id: AdapterId
    ) -> MicroOp {
        MicroOp {
            op_type: MicroOpType::FusedLoraGemm {
                base_weight: base_gemm.weight_id,
                lora_a: adapter.lora_a,
                lora_b: adapter.lora_b,
                scale: adapter.alpha / adapter.rank as f32,
            },
            // Single kernel computes: Y = (W + (LoRA_B @ LoRA_A) * scale) @ X
        }
    }

    // Multi-LoRA batching (serve 10 adapters simultaneously)
    pub fn batch_lora_compute(
        &self,
        requests: Vec<(InferenceRequest, AdapterId)>
    ) -> Result<Vec<MicroOp>> {
        // Use batched GEMM for multiple LoRAs
    }
}
```

**CUDA Kernels:**
- Fused LoRA GEMM kernel
- Batched multi-LoRA kernel

**Testing:**
- [ ] Single LoRA adapter correctness
- [ ] Multi-adapter switching (serve 10+ adapters)
- [ ] **BENCHMARK: LoRA overhead vs base model**

**Success Criteria:**
- LoRA adds <5% overhead
- Can serve 100+ adapters with adapter caching

---

#### 3.2 `rullur-speculative` (Weeks 27-29)
**Deliverables:**
```rust
pub struct SpeculativeEngine {
    draft_model: Arc<Executor>,
    target_model: Arc<Executor>,
    speculation_length: usize,  // e.g., 4-8 tokens
}

impl SpeculativeEngine {
    pub async fn speculative_decode(
        &mut self,
        context: &[Token],
        kv_handle: KVCacheHandle,
    ) -> Result<Vec<Token>> {
        // 1. Draft: Generate K tokens with small model
        let draft_tokens = self.draft_model
            .generate_n(context, self.speculation_length)
            .await?;

        // 2. Verify: Run target model on all draft tokens in parallel
        let logits = self.target_model
            .compute_logits_batch(context, &draft_tokens)
            .await?;

        // 3. Accept/reject based on probability ratios
        let accepted = self.accept_reject(&draft_tokens, &logits);

        Ok(accepted)
    }
}
```

**Testing:**
- [ ] Correctness (same distribution as non-speculative)
- [ ] **BENCHMARK: Speedup ratio** (target: 2-3x for memory-bound)

**Success Criteria:**
- 2x+ speedup for appropriate workloads
- No quality degradation

---

#### 3.3 `rullur-moe` (Weeks 30-32)
**Deliverables - Mixtral Support:**
```rust
pub enum MicroOpType {
    // ... existing ops ...

    MoeRouting {
        num_experts: usize,
        top_k: usize,
        router_weights: TensorId,
    },

    MoeExpertCompute {
        expert_weights: Vec<TensorId>,
        routing_mask: TensorId,
        top_k: usize,
    },
}

pub struct MoeDecomposer;
impl DecompositionStrategy for MoeDecomposer {
    fn decompose_layer(&self, layer: &MoeLayer) -> Result<Vec<MicroOp>> {
        vec![
            MicroOp::rms_norm(),
            MicroOp::moe_routing(layer.num_experts, layer.top_k),
            MicroOp::moe_expert_compute(layer.expert_weights),
            MicroOp::moe_combine(),
        ]
    }
}
```

**CUDA Kernels:**
- MoE routing kernel
- Conditional expert execution (only compute selected experts)

**Testing:**
- [ ] Mixtral-8x7B inference
- [ ] Correctness vs HuggingFace
- [ ] **BENCHMARK: MoE efficiency** (compare to vLLM)

**Success Criteria:**
- Mixtral works correctly
- Expert utilization tracked
- Competitive performance

---

#### 3.4 `rullur-constrained` (Weeks 33-35)
**Deliverables - JSON Schema, Regex:**
```rust
pub struct ConstrainedGenerator {
    constraint: Constraint,
}

pub enum Constraint {
    JsonSchema(JsonSchema),
    Regex(Regex),
    Grammar(CFG),
}

impl ConstrainedGenerator {
    pub fn get_valid_token_mask(&self, context: &[Token]) -> TokenMask {
        match &self.constraint {
            Constraint::JsonSchema(schema) => {
                self.json_valid_tokens(context, schema)
            }
            Constraint::Regex(regex) => {
                self.regex_valid_tokens(context, regex)
            }
            _ => TokenMask::all(),
        }
    }

    // SGLang's jump-forward optimization
    pub fn jump_forward(&self, context: &[Token]) -> Option<Vec<Token>> {
        // If next tokens are deterministic (e.g., closing brace in JSON),
        // add them without running LLM
        self.get_deterministic_suffix(context)
    }
}
```

**Testing:**
- [ ] JSON schema compliance
- [ ] Regex pattern compliance
- [ ] Jump-forward correctness

**Success Criteria:**
- 100% compliance with constraints
- Jump-forward provides speedup for structured output

---

#### 3.5 `rullur-chunked-prefill` (Week 36)
**Deliverables:**
```rust
pub struct ChunkedPrefillScheduler {
    chunk_size: usize,  // e.g., 512 tokens
    scheduler: Scheduler,
}

impl ChunkedPrefillScheduler {
    pub fn schedule_iteration(&mut self) -> ScheduledBatch {
        let mut batch = ScheduledBatch::new();

        // Priority 1: Decode requests (low latency)
        for req in &self.running_decodes {
            batch.add_decode(req);
        }

        // Priority 2: Chunked prefills (interleaved)
        let remaining_capacity = batch.remaining_tokens();
        for prefill in &mut self.chunked_prefills {
            let chunk = prefill.next_chunk(min(self.chunk_size, remaining_capacity));
            batch.add_prefill_chunk(chunk);

            if batch.is_full() {
                break;
            }
        }

        batch
    }
}
```

**Testing:**
- [ ] Long prefill doesn't block decode
- [ ] TTFT (time to first token) remains low

**Success Criteria:**
- Decode latency stays low even with long prefills
- No throughput degradation

---

#### 3.6 `rullur-cuda-graphs` (Weeks 37-38)
**Deliverables:**
```rust
pub struct CudaGraphExecutor {
    graphs: HashMap<GraphKey, CudaGraph>,
}

pub struct GraphKey {
    batch_size: usize,
    seq_len: usize,
    model_id: ModelId,
}

impl CudaGraphExecutor {
    pub fn execute_with_graph(&mut self, ops: &[MicroOp], key: GraphKey) -> Result<()> {
        if let Some(graph) = self.graphs.get(&key) {
            // Replay captured graph (~1μs overhead)
            unsafe { cudaGraphLaunch(graph.handle, self.stream)?; }
            return Ok(());
        }

        // Capture new graph
        unsafe {
            cudaStreamBeginCapture(self.stream, cudaStreamCaptureModeGlobal)?;

            for op in ops {
                self.backend.execute_micro_op(op, &buffers)?;
            }

            let graph = cudaStreamEndCapture(self.stream)?;
            self.graphs.insert(key, CudaGraph { handle: graph });
        }

        Ok(())
    }
}
```

**Testing:**
- [ ] Graph capture for common shapes
- [ ] **BENCHMARK: Launch overhead** (raw vs graph)

**Success Criteria:**
- 5-10x reduction in kernel launch overhead
- Works with dynamic batching

---

### Phase 3 Milestones

**Month 9:**
- [ ] LoRA, speculative decoding, MoE working

**Month 10:**
- [ ] Constrained generation working
- [ ] Chunked prefill implemented

**Month 12 Deliverable:**
- [ ] **Feature parity with vLLM/SGLang**
- [ ] Comprehensive benchmark suite
- [ ] Performance exceeds or matches competitors on all metrics

---

## Phase 4: Cluster Scale (Year 2)

### Objective
Build production-grade distributed cluster for multi-datacenter, multi-region deployments.

### Crates to Build

#### 4.1 `rullur-cluster` (Months 13-14)
**Deliverables:**
```rust
pub struct ClusterManager {
    topology: ClusterTopology,
    nodes: HashMap<NodeId, NodeInfo>,
    discovery: ServiceDiscovery,
    health_monitor: HealthMonitor,
}

pub struct ClusterTopology {
    regions: HashMap<RegionId, Region>,
    zones: HashMap<ZoneId, Vec<NodeId>>,
}

impl ClusterManager {
    pub async fn join_cluster(&mut self, node: NodeInfo) -> Result<()> {
        // Announce via nng PUB/SUB
        self.discovery.announce(node).await?;

        // Register with cluster
        self.topology.add_node(node.clone())?;

        // Start health monitoring
        self.health_monitor.start_monitoring(node.id).await;

        Ok(())
    }

    pub async fn handle_node_failure(&mut self, node_id: NodeId) {
        // Redistribute work
        let orphaned = self.get_node_requests(node_id);

        for req in orphaned {
            let new_node = self.find_alternative_node(&req);
            self.migrate_request(req, new_node).await;
        }
    }
}
```

**nng Communication Patterns:**
- SURVEYOR/RESPONDENT for discovery
- BUS for cluster-wide broadcasts
- REQ/REP for point-to-point RPC
- PUSH/PULL for work distribution

**Testing:**
- [ ] Node join/leave
- [ ] Failure detection and recovery
- [ ] **BENCHMARK: Discovery latency** (<100ms for 100 node cluster)

**Success Criteria:**
- Cluster forms automatically
- Nodes can join/leave without downtime
- Failure recovery <5 seconds

---

#### 4.2 `rullur-discovery` (Weeks 15-16)
**Deliverables:**
```rust
pub struct ServiceDiscovery {
    surveyor: Socket,
    pub_socket: Socket,
    sub_socket: Socket,
}

impl ServiceDiscovery {
    pub async fn discover_nodes(&self, timeout: Duration) -> Vec<NodeInfo> {
        // Send survey
        self.surveyor.send(b"DISCOVER").await?;

        // Collect responses
        let mut nodes = Vec::new();
        let deadline = Instant::now() + timeout;

        while Instant::now() < deadline {
            if let Ok(response) = self.surveyor.recv_timeout(deadline - Instant::now()).await {
                nodes.push(deserialize(&response)?);
            }
        }

        nodes
    }

    pub async fn leader_election(&self) -> Result<NodeId> {
        // Simplified Raft-like election
        // Highest node_id wins (or earliest timestamp)
    }
}
```

**Testing:**
- [ ] Multi-node discovery
- [ ] Leader election correctness
- [ ] Partition tolerance

**Success Criteria:**
- Discovery works in <1 second for 100 nodes
- Leader election converges in <2 seconds

---

#### 4.3 `rullur-load-balancer` (Weeks 17-18)
**Deliverables:**
```rust
pub struct LoadBalancer {
    strategies: Vec<Box<dyn BalancingStrategy>>,
    node_metrics: Arc<RwLock<HashMap<NodeId, NodeMetrics>>>,
}

pub struct LatencyAwareBalancer;
impl BalancingStrategy for LatencyAwareBalancer {
    fn select_node(&self, request: &Request, nodes: &[NodeInfo]) -> NodeId {
        nodes.iter()
            .filter(|n| n.has_model(&request.model))
            .min_by_key(|n| self.compute_score(n, request))
            .unwrap()
            .id
    }

    fn compute_score(&self, node: &NodeInfo, req: &Request) -> u64 {
        let queue_penalty = node.queue_depth * 100;
        let latency_penalty = node.p99_latency.as_millis() as u64;
        let cache_bonus = if node.has_kv_cache(&req.session) { 0 } else { 500 };

        queue_penalty + latency_penalty + cache_bonus
    }
}

pub struct GeographicBalancer;
pub struct CostAwareBalancer;  // Route to cheapest available GPU
pub struct SessionAffinityBalancer;
```

**Testing:**
- [ ] Load distribution fairness
- [ ] Session affinity correctness
- [ ] **BENCHMARK: Balancer overhead** (<1ms)

**Success Criteria:**
- Even load distribution (±10%)
- Session affinity works 99%+ of time
- Geographic routing reduces latency by 20%+

---

#### 4.4 `rullur-model-registry` (Weeks 19-20)
**Deliverables:**
```rust
pub struct ModelRegistry {
    models: HashMap<ModelId, ModelMetadata>,
    locations: HashMap<ModelId, Vec<NodeId>>,
    versions: HashMap<ModelId, Vec<Version>>,
}

impl ModelRegistry {
    pub async fn deploy_model(
        &mut self,
        model: ModelId,
        target_nodes: Vec<NodeId>,
        strategy: DeploymentStrategy,
    ) -> Result<()> {
        match strategy {
            DeploymentStrategy::Replicate => {
                // Deploy full model to each node
                for node in target_nodes {
                    self.transfer_model(&model, &node).await?;
                }
            }
            DeploymentStrategy::Shard { shards } => {
                // Distribute model shards across nodes
                for (shard, node) in shards.zip(target_nodes) {
                    self.transfer_shard(&model, shard, &node).await?;
                }
            }
        }

        Ok(())
    }

    pub async fn auto_scale(&mut self, model: ModelId, load: f64) {
        let target_replicas = self.calculate_target_replicas(load);
        let current = self.locations[&model].len();

        if target_replicas > current {
            self.scale_up(model, target_replicas - current).await;
        } else if target_replicas < current {
            self.scale_down(model, current - target_replicas).await;
        }
    }
}
```

**Testing:**
- [ ] Model deployment across cluster
- [ ] Auto-scaling triggers correctly
- [ ] **BENCHMARK: Deployment time** (<5 min for 70B model to 10 nodes)

**Success Criteria:**
- Automated model distribution
- Auto-scaling works based on load
- Model versioning and rollback

---

#### 4.5 `rullur-distributed-cache` (Weeks 21-23)
**Deliverables:**
```rust
pub struct DistributedKVCache {
    local_cache: LocalCache,
    cache_network: CacheNetwork,
    coherence: CacheCoherence,
}

pub struct CacheNetwork {
    bus: Socket,  // nng BUS for cache invalidation
    peers: HashMap<NodeId, Socket>,  // Direct P2P
}

impl DistributedKVCache {
    pub async fn get_or_fetch(&mut self, key: &CacheKey) -> Option<KVCacheBlock> {
        // L1: Local cache
        if let Some(block) = self.local_cache.get(key) {
            return Some(block);
        }

        // L2: Query cluster via nng
        let owner = self.coherence.find_owner(key)?;

        // Use RDMA if available, else nng
        let block = if self.has_rdma(&owner) {
            self.rdma_fetch(key, &owner).await?
        } else {
            self.nng_fetch(key, &owner).await?
        };

        self.local_cache.insert(key.clone(), block.clone());
        Some(block)
    }

    pub async fn migrate_session(
        &mut self,
        session: SessionId,
        from: NodeId,
        to: NodeId,
    ) -> Result<()> {
        // Efficient KV cache transfer
        let blocks = self.get_session_blocks(session);

        // Parallel transfer using multiple nng sockets
        let num_streams = 4;
        let chunks: Vec<_> = blocks.chunks(blocks.len() / num_streams).collect();

        let futures: Vec<_> = chunks.iter()
            .map(|chunk| self.transfer_chunk(chunk, &to))
            .collect();

        futures::future::join_all(futures).await;

        Ok(())
    }
}
```

**Testing:**
- [ ] Cross-node cache sharing
- [ ] Cache coherence under concurrent access
- [ ] **BENCHMARK: Cache migration time** (target: <100ms for 10K tokens)

**Success Criteria:**
- Cache hit rate >70% cross-node
- Migration doesn't impact serving latency
- Coherence maintained under load

---

#### 4.6 `rullur-gateway` (Weeks 24-25)
**Deliverables:**
```rust
pub struct Gateway {
    router: RequestRouter,
    rate_limiter: RateLimiter,
    auth: Authenticator,
    circuit_breaker: CircuitBreaker,
    metrics: PrometheusExporter,
}

impl Gateway {
    pub async fn handle_request(&self, req: HttpRequest) -> HttpResponse {
        // 1. Authentication
        let client = self.auth.authenticate(&req)?;

        // 2. Rate limiting
        self.rate_limiter.check(&client)?;

        // 3. Route to best node
        let node = self.router.route(&req, &client).await?;

        // 4. Circuit breaker check
        if self.circuit_breaker.is_open(&node) {
            node = self.router.find_alternative(&node)?;
        }

        // 5. Forward and stream response
        let response = self.forward_with_retry(req, node, max_retries=3).await?;

        // 6. Record metrics
        self.metrics.record_request(&client, &node, response.latency);

        Ok(response)
    }
}
```

**Testing:**
- [ ] Rate limiting correctness
- [ ] Circuit breaker triggers
- [ ] Failover and retry logic

**Success Criteria:**
- Gateway handles 10K req/sec
- Automatic failover <1 second
- Metrics exported to Prometheus

---

### Phase 4 Milestones

**Month 15:**
- [ ] Cluster management working
- [ ] 10-node cluster operational

**Month 18:**
- [ ] Distributed cache working
- [ ] Load balancing across regions

**Month 24 Deliverable:**
- [ ] Production cluster deployment (100+ nodes)
- [ ] Multi-region serving operational
- [ ] Full observability (metrics, tracing, logging)
- [ ] **BENCHMARK: Cost per token vs managed services** (target: 50% reduction)

---

## Cross-Phase Requirements

### Benchmarking Suite (Continuous)
```bash
# Performance benchmarks
cargo bench --workspace

# Correctness tests
./scripts/validate_outputs.sh

# Comparison benchmarks
./scripts/benchmark_vs_vllm.sh
./scripts/benchmark_vs_sglang.sh

# Scaling tests
./scripts/test_scaling.sh --gpus 1,2,4,8
```

**Metrics to Track:**
- Prefill throughput (tokens/sec)
- Decode latency (ms/token)
- TTFT (time to first token)
- Total throughput (req/sec)
- Memory utilization
- Cost per 1M tokens

### Documentation (Continuous)
- [ ] API documentation (rustdoc)
- [ ] Architecture diagrams (updated each phase)
- [ ] Deployment guides
- [ ] Performance tuning guides
- [ ] White papers:
  - [ ] Micro-op architecture
  - [ ] Speculative memory management
  - [ ] Cluster architecture
  - [ ] Benchmark comparisons

### Testing Standards (All Phases)
- Minimum 80% code coverage
- Property-based testing for core algorithms
- Integration tests for all crate interfaces
- Benchmark regression tests (CI/CD)
- Correctness validation against reference implementations

---

## Risk Mitigation Strategy

### Technical Risks

**Risk 1: Micro-op dispatch overhead too high**
- **Mitigation:** Week 6 checkpoint validates this assumption
- **Pivot plan:** Fallback to JIT compilation if overhead >500ns

**Risk 2: Speculative memory doesn't outperform PagedAttention**
- **Mitigation:** Detailed design and simulation in Phase 2 Week 1
- **Pivot plan:** Implement PagedAttention compatibility

**Risk 3: nng doesn't scale for cluster communication**
- **Mitigation:** Prototype and benchmark in Phase 4 Month 1
- **Pivot plan:** Fallback to gRPC or Ray

**Risk 4: CUDA kernel development takes longer than estimated**
- **Mitigation:** Use existing libraries (cuBLAS, FlashAttention-2, CUTLASS)
- **Pivot plan:** Start with library wrappers, optimize custom kernels later

### Timeline Risks

**Aggressive Schedule:**
- **Mitigation:** Clear phase gates with go/no-go decisions
- **Buffer:** Each phase has 10-15% time buffer
- **Priority:** Core performance > Feature completeness

### Market Risks

**Competition:**
- **Monitor:** Track vLLM/SGLang releases monthly
- **Adapt:** Prioritize features that competitors add
- **Differentiate:** Focus on unique advantages (cluster, micro-ops)

---

## Success Criteria Summary

### Phase 1 (Month 3)
✅ Llama-2-7B inference working
✅ Performance competitive with vLLM (±20%)
✅ Micro-op architecture validated

### Phase 2 (Month 6)
✅ 5x throughput improvement (continuous batching)
✅ GPTQ quantization working
✅ Multi-GPU tensor parallelism working
✅ Match or exceed vLLM on benchmarks

### Phase 3 (Month 12)
✅ Feature parity with vLLM/SGLang
✅ 2x performance advantage in at least 3 benchmarks
✅ Production deployments by early adopters

### Phase 4 (Month 24)
✅ 100+ node cluster operational
✅ Multi-region deployment
✅ 50% cost reduction vs managed services
✅ Enterprise customers in production

---

This phased approach provides clear milestones, decision points, and pivot strategies while maintaining your vision for cluster-scale deployment. Each phase builds on the previous one with concrete deliverables and success criteria.
