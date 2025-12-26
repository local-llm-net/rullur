# Learnings from Aegaeon (SOSP 2025)

**Paper:** "Aegaeon: Effective GPU Pooling for Concurrent LLM Serving on the Market"
**Authors:** Peking University & Alibaba Cloud
**Conference:** SOSP 2025
**Date:** October 2025
**Link:** https://dl.acm.org/doi/10.1145/3731569.3764815

---

## 📊 Paper Summary

### Problem Statement

**Challenge:** Serving multiple LLM models efficiently on limited GPU resources

Traditional approaches:
- Dedicate GPUs to specific models → Poor utilization (idle time)
- Static batching → Can't adapt to dynamic workloads
- Model-level scheduling → Coarse-grained, wastes resources

**Real-world impact:** Alibaba Cloud needed 1,192 GPUs to serve dozens of models (up to 72B parameters)

### Aegaeon's Solution

**Core Innovation:** Token-level auto-scaling

Instead of dedicating GPUs to models, dynamically switch between models at **token granularity** during generation.

**Key Result:** 82% GPU reduction (1,192 → 213 GPUs)

---

## 🔑 Key Innovations

### 1. Token-Level Auto-Scaling ⭐⭐⭐

**What It Is:**
```
Traditional (model-level scheduling):
GPU 1: [Model A ..................] (finish all requests)
GPU 2: [Model B ..................] (then switch)

Aegaeon (token-level scheduling):
GPU 1: [A token] [B token] [A token] [C token] [A token] ...
       ↑ Switch models between EACH token generation
```

**Why It Works:**
- LLM inference generates one token at a time (autoregressive)
- Between tokens, GPU is mostly idle during memory transfers
- Can switch models in this gap with minimal overhead

**Performance:**
- 2-2.5× higher request arrival rate
- 1.5-9× more goodput vs existing solutions
- Single GPU serves **7 models** (vs 2-3 in traditional systems)

**Implementation Complexity:** High - requires careful orchestration

---

### 2. Component Reuse (97% Overhead Reduction) ⭐⭐⭐

**What It Is:**

Modern LLMs share many components across models:
- Same tokenizer (e.g., SentencePiece)
- Same architecture (e.g., all LLaMA-based)
- Same attention mechanism
- Same activation functions

**Aegaeon's Approach:**
```rust
// Instead of:
GPU: Load Model A (full) → Serve → Unload
     Load Model B (full) → Serve → Unload
     // Reload everything each time

// Aegaeon does:
GPU: Load shared components (once)
     Load Model A weights → Serve
     Swap Model A weights → Load Model B weights → Serve
     // Keep shared code, swap only weights
```

**Three Levels of Reuse:**

1. **Kernel Reuse** - Same CUDA kernels for all models
   ```cuda
   // One optimized GEMM kernel
   // Works for LLaMA-7B, LLaMA-13B, Mistral-7B, etc.
   ```

2. **Graph Reuse** - Same computation graph structure
   ```
   All decoder-only transformers:
   Embedding → N × [Attention + FFN] → Output

   Only difference: weights and dimensions
   ```

3. **Memory Reuse** - Reuse buffers across models
   ```rust
   // Allocate once, reuse for all models
   let activation_buffer = allocate_buffer(max_size);

   // Model A uses it
   // Model B reuses same buffer (different shape OK)
   ```

**Performance Impact:** 97% reduction in auto-scaling overhead

---

### 3. Fine-Grained KV Cache Synchronization ⭐⭐⭐

**The KV Cache Problem:**

When switching models mid-generation:
```
Request 1 (Model A): "Once upon a time..." (generating token 10)
  → Has KV cache for tokens 1-9

Switch to Model B for another request
  → Need to preserve Model A's KV cache
  → But also need memory for Model B's cache

Switch back to Model A
  → Need to restore exact KV cache state
```

**Aegaeon's Solution:** Fine-grained synchronization

```rust
// Traditional: Swap entire KV cache (slow)
swap_kv_cache(model_a_cache, model_b_cache);
// Copy all keys and values (GBs of data)

// Aegaeon: Incremental updates
update_kv_cache_delta(model_a, new_token_kv);
// Only update changed portions
// Keep rest in shared memory pool
```

**Techniques:**

1. **Lazy Synchronization**
   - Don't sync until absolutely necessary
   - Batch updates when possible

2. **Block-Level Management**
   - Divide KV cache into blocks (like PagedAttention)
   - Only swap needed blocks

3. **Prefetching**
   - Predict next model to serve
   - Preload KV cache in background

**Performance:** Switching overhead reduced to 3% of generation time

---

### 4. Explicit Memory Management ⭐⭐

**Problem:** GPU memory is the bottleneck for multi-model serving

**Aegaeon's Approach:**

```rust
// Explicit memory pools instead of dynamic allocation

pub struct MemoryPool {
    // Separate pools for different purposes
    weight_pool: Pool,       // Model weights
    kv_cache_pool: Pool,     // KV caches
    activation_pool: Pool,   // Activations
}

impl MemoryPool {
    fn allocate_for_model(&mut self, model_id: ModelId) -> Allocation {
        // Deterministic allocation
        // No fragmentation
        // Fast switching
    }
}
```

**Benefits:**
- No memory fragmentation
- Predictable performance
- Fast model switching
- Can pack more models in same memory

---

## 💡 Key Insights for Rullur

### 1. Multi-Model Serving is Critical for Production

**Insight:** Real-world deployments serve many models, not just one

Alibaba serves:
- Dozens of models
- 7B to 72B parameters
- Different architectures
- Different use cases

**Rullur Implication:**
- Phase 4 (Production) should prioritize multi-model serving
- Don't optimize for single-model case only
- Design memory management for model switching

**Priority:** HIGH - Add to Phase 4 roadmap

---

### 2. Token-Level Scheduling > Request-Level Batching

**Insight:** Finest granularity = best GPU utilization

**Traditional (vLLM-style):**
```
Continuous batching at request level
- Add/remove entire requests
- Batch size changes slowly
```

**Aegaeon:**
```
Token-level scheduling
- Switch models between tokens
- Optimal GPU packing
```

**Rullur Implication:**
- Consider token-level scheduler (Phase 4)
- More complex than request-level batching
- But significantly better utilization

**Priority:** MEDIUM - Advanced optimization for Phase 5

---

### 3. Component Reuse is Massive Win

**Insight:** 97% overhead reduction from reuse alone

**What to reuse in Rullur:**

```rust
// 1. CUDA kernels (already doing this)
// All models use same optimized kernels

// 2. Computation graphs
pub struct ReusableGraph {
    template: ComputeGraph,
    weight_slots: Vec<TensorId>,
}

// Load once:
let llama_graph = ReusableGraph::new(llama_architecture);

// Reuse for:
// - LLaMA-7B (weights: set 1)
// - LLaMA-13B (weights: set 2)
// - CodeLlama-7B (weights: set 3)

// 3. Memory buffers
pub struct SharedBufferPool {
    activations: Vec<Buffer>,
    // Reuse across models
}
```

**Rullur Implication:**
- Design for reuse from the start
- Separate graph structure from weights
- Shared buffer pools

**Priority:** HIGH - Add to Phase 3/4

---

### 4. Memory Management is Performance-Critical

**Insight:** Explicit > Implicit for serving systems

**Aegaeon does:**
- No dynamic allocation during serving
- Preallocated pools
- Deterministic performance
- No fragmentation

**Rullur should:**
```rust
// Phase 4: Inference Server

pub struct InferenceServer {
    memory_manager: ExplicitMemoryManager,
}

pub struct ExplicitMemoryManager {
    weight_pool: PreallocatedPool,
    kv_cache_pool: BlockedPool,  // Like PagedAttention
    activation_pool: PreallocatedPool,
}

// No malloc during inference!
// All allocations at startup
```

**Priority:** HIGH - Critical for Phase 4

---

### 5. KV Cache Management is the Bottleneck

**Insight:** KV cache is largest memory consumer and slowest to transfer

**Aegaeon techniques:**
1. Block-level management (PagedAttention-style)
2. Lazy synchronization
3. Delta updates only
4. Prefetching

**Rullur should implement:**
```rust
// Phase 4: KV Cache Manager

pub struct KvCacheManager {
    blocks: Vec<KvBlock>,
    block_size: usize,  // e.g., 16 tokens
}

impl KvCacheManager {
    fn allocate_for_sequence(&mut self, seq_id: SeqId) -> Vec<BlockId> {
        // Allocate blocks on demand
        // Free blocks when sequence completes
    }

    fn swap_model(&mut self, from: ModelId, to: ModelId) {
        // Only swap necessary blocks
        // Keep common blocks in place
    }

    fn prefetch(&mut self, likely_next_model: ModelId) {
        // Async prefetch in background
    }
}
```

**Priority:** HIGH - Add to Phase 4 (week 28)

---

## 🎯 Specific Recommendations for Rullur

### Immediate (Phase 2-3)

**1. Design for Component Reuse**
```rust
// Separate graph template from weights

pub struct GraphTemplate {
    ops: Vec<MicroOpType>,
    topology: GraphTopology,
}

pub struct ModelInstance {
    template: Arc<GraphTemplate>,  // Shared
    weights: WeightSet,             // Unique per model
}

// Many models share same template
let llama_template = Arc::new(GraphTemplate::llama());
let model_7b = ModelInstance::new(llama_template.clone(), weights_7b);
let model_13b = ModelInstance::new(llama_template.clone(), weights_13b);
```

**Benefit:** Foundation for multi-model serving

---

**2. Explicit Memory Pools**
```rust
// Add to Phase 3

pub struct MemoryPlanner {
    weight_pool: PoolAllocator,
    activation_pool: PoolAllocator,
    kv_cache_pool: BlockAllocator,
}

impl MemoryPlanner {
    fn allocate_for_model(&mut self, model: &Model) -> MemoryPlan {
        // Deterministic allocation
        // No fragmentation
    }
}
```

**Benefit:** Predictable performance, easier model switching

---

### Medium-Term (Phase 4)

**3. Block-Based KV Cache**
```rust
// Week 28 (KV Cache Management)

pub struct BlockedKvCache {
    block_size: usize,  // 16 or 32 tokens
    blocks: Vec<KvBlock>,
    free_list: VecDeque<BlockId>,
}

// Benefits:
// - PagedAttention-style management
// - Easy to swap partial caches
// - Reduced fragmentation
```

**Benefit:** 2-3× better memory efficiency (proven by vLLM)

---

**4. Multi-Model Scheduler**
```rust
// Week 29-30 (Advanced Scheduling)

pub struct MultiModelScheduler {
    models: HashMap<ModelId, Model>,
    request_queue: PriorityQueue<Request>,
}

impl MultiModelScheduler {
    fn schedule_next_token(&mut self) -> (ModelId, Batch) {
        // Token-level scheduling
        // Pack requests from different models
        // Maximize GPU utilization
    }
}
```

**Benefit:** Serve multiple models on one GPU (like Aegaeon)

---

### Long-Term (Phase 5)

**5. Token-Level Auto-Scaling**
```rust
// Week 40-42 (Advanced Features)

pub struct TokenLevelScheduler {
    active_requests: HashMap<ModelId, Vec<Request>>,
}

impl TokenLevelScheduler {
    fn generate_next_batch(&mut self) -> Batch {
        // Mix tokens from different models
        // Switch models mid-generation
        // Aegaeon-style scheduling
    }
}
```

**Benefit:** 2-5× better GPU utilization (Aegaeon's result)

---

**6. Prefetching & Prediction**
```rust
// Week 46-47 (Research Features)

pub struct ModelPredictor {
    usage_patterns: UsageStats,
}

impl ModelPredictor {
    fn predict_next_model(&self) -> ModelId {
        // Predict which model will be needed
        // Preload KV cache
        // Warm up kernels
    }
}
```

**Benefit:** Reduce switching latency by 50%+

---

## 📋 Updated Roadmap Integration

### Phase 3 Additions (Apr-Jul 2025)

**Week 22-24: Memory Management** (NEW)
- [ ] Explicit memory pools
- [ ] Separate weight/activation/KV pools
- [ ] No dynamic allocation during inference
- [ ] Benchmark: Measure fragmentation reduction

**Expected Impact:** 10-20% performance improvement, foundation for multi-model

---

### Phase 4 Additions (Jul-Oct 2025)

**Week 28: Blocked KV Cache** (UPDATED)
```diff
- Basic KV cache
+ PagedAttention-style blocked cache
+ Lazy synchronization
+ Delta updates
+ Prefetching support
```

**Week 29-30: Multi-Model Support** (NEW)
- [ ] Multi-model scheduler
- [ ] Model switching infrastructure
- [ ] Component reuse system
- [ ] Benchmark: Multiple models on single GPU

**Expected Impact:** Serve 3-5 models on one GPU (vs 1 currently)

---

### Phase 5 Additions (Oct 2025-Jan 2026)

**Week 43-44: Token-Level Scheduling** (NEW)
- [ ] Implement Aegaeon-style scheduler
- [ ] Token-level model switching
- [ ] Advanced batching strategies
- [ ] Benchmark: GPU utilization with mixed workloads

**Expected Impact:** 2-3× better multi-model throughput

---

## 🔬 Technical Deep Dives

### 1. How Token-Level Switching Works

**The Generation Loop:**
```rust
// Traditional (single model):
loop {
    let logits = model.forward(input);
    let token = sample(logits);
    input = append(input, token);
    // Repeat until done
}

// Aegaeon (multi-model):
loop {
    // Pick next request (possibly different model)
    let request = scheduler.next();

    // Switch model if needed
    if request.model_id != current_model {
        switch_model(request.model_id);  // ← Key innovation
    }

    // Generate one token
    let logits = model.forward(request.input);
    let token = sample(logits);

    // Update request
    request.append(token);

    // Put back in queue if not done
    if !request.is_complete() {
        scheduler.enqueue(request);
    }
}
```

**The Critical Insight:**
- LLM generation is token-by-token
- Each token takes ~10-50ms
- Model switching can be done in <1ms with proper caching
- Net overhead: ~3% (Aegaeon's result)

---

### 2. Component Reuse Implementation

**Example: Shared CUDA Kernels**

```cuda
// One optimized attention kernel

__global__ void attention_kernel(
    const float* Q,
    const float* K,
    const float* V,
    float* output,
    int batch,
    int seq_len,
    int num_heads,
    int head_dim
) {
    // Works for ANY model with these dimensions
    // LLaMA-7B: num_heads=32, head_dim=128
    // Mistral-7B: num_heads=32, head_dim=128 (GQA handled separately)
    // LLaMA-13B: num_heads=40, head_dim=128
    // Same kernel, different parameters!
}
```

**Benefit:** Write once, use for all models

**Rullur Already Does This!** ✅
- Our CUDA kernels are parameterized
- Can work with any model dimensions
- Just need to ensure we're not specializing unnecessarily

---

### 3. Memory Pool Design

**Aegaeon's Approach:**

```rust
pub struct MemoryPool {
    total_size: usize,
    allocated: Vec<Allocation>,
    free_blocks: BTreeMap<usize, Vec<Block>>,  // Size → Blocks
}

impl MemoryPool {
    fn allocate(&mut self, size: usize) -> Block {
        // Find best-fit block
        // Split if necessary
        // No external fragmentation
    }

    fn free(&mut self, block: Block) {
        // Return to pool
        // Merge adjacent blocks
    }
}

// Pre-allocated at startup
pub struct ServerMemory {
    weights: MemoryPool,      // 40GB (multiple models)
    kv_cache: MemoryPool,     // 20GB (all requests)
    activations: MemoryPool,  // 10GB (reused)
}

// Zero malloc during serving
```

**Rullur Implementation:**
```rust
// Phase 3, Week 22-24

// crates/rullur-server/src/memory.rs
pub struct ExplicitMemoryManager {
    gpu_memory: CudaMemoryPool,
    cpu_memory: SystemMemoryPool,
}

impl ExplicitMemoryManager {
    fn new(config: MemoryConfig) -> Self {
        // Allocate all memory upfront
        let gpu_memory = CudaMemoryPool::preallocate(config.gpu_size);
        let cpu_memory = SystemMemoryPool::preallocate(config.cpu_size);

        Self { gpu_memory, cpu_memory }
    }

    // No allocations after initialization!
}
```

---

### 4. KV Cache Block Management

**PagedAttention + Aegaeon Insights:**

```rust
pub struct KvCacheManager {
    block_size: usize,  // 16 tokens
    blocks: Vec<KvBlock>,

    // Map: sequence_id → list of blocks
    sequence_blocks: HashMap<SequenceId, Vec<BlockId>>,

    // Free list
    free_blocks: VecDeque<BlockId>,
}

impl KvCacheManager {
    fn allocate_sequence(&mut self, seq_id: SequenceId) -> Result<()> {
        // Allocate first block
        let block = self.free_blocks.pop_front()
            .ok_or(OutOfMemory)?;

        self.sequence_blocks.insert(seq_id, vec![block]);
        Ok(())
    }

    fn append_token(&mut self, seq_id: SequenceId, kv: TokenKv) -> Result<()> {
        let blocks = self.sequence_blocks.get_mut(&seq_id).unwrap();
        let last_block = blocks.last().unwrap();

        if self.blocks[*last_block].is_full() {
            // Need new block
            let new_block = self.free_blocks.pop_front()
                .ok_or(OutOfMemory)?;
            blocks.push(new_block);
        }

        self.blocks[*last_block].append(kv);
        Ok(())
    }

    // Aegaeon addition: Swap partial caches
    fn swap_cache(&mut self, from_seq: SequenceId, to_seq: SequenceId) {
        // Only swap pointers, not data!
        // Blocks stay in place
        // Just update mapping

        let from_blocks = self.sequence_blocks.remove(&from_seq).unwrap();
        let to_blocks = self.sequence_blocks.remove(&to_seq).unwrap();

        self.sequence_blocks.insert(from_seq, to_blocks);
        self.sequence_blocks.insert(to_seq, from_blocks);

        // O(1) swap!
    }
}
```

---

## 🎓 Key Lessons Learned

### 1. Granularity Matters

**Aegaeon's Hierarchy:**
```
Coarse → Fine (in terms of scheduling granularity)

Model-level:     Switch every N requests       (vLLM v0.1)
Request-level:   Switch when request completes (vLLM continuous batching)
Token-level:     Switch between tokens         (Aegaeon)
```

**Performance improvement:** ~2× from request-level → token-level

**Lesson:** Finer granularity = better packing = higher utilization

---

### 2. Reuse > Optimization

**Aegaeon's 97% overhead reduction:**
- Component reuse: 80%
- Memory reuse: 15%
- Kernel optimization: 2%

**Lesson:** Reusing existing work is more impactful than optimizing new work

**Rullur Application:**
- Graph template reuse (Phase 3)
- Memory pool reuse (Phase 3)
- Kernel reuse (already doing!)

---

### 3. Memory Management is Critical

**Why it matters:**
- LLMs are memory-bound, not compute-bound
- KV cache is the largest memory consumer
- Memory allocation is slow
- Fragmentation kills performance

**Aegaeon's solution:**
- Explicit pools
- Block-based management
- Zero allocation during serving

**Rullur must do the same** (Phase 4)

---

### 4. Production ≠ Research

**Research systems optimize for:**
- Single model performance
- Best-case scenarios
- Isolated benchmarks

**Production systems need:**
- Multi-model serving
- Worst-case guarantees
- Resource efficiency
- Operational simplicity

**Aegaeon is production-first** (3 months in Alibaba Cloud)

**Rullur should be too** (Phase 4 focus)

---

## 📊 Performance Targets Inspired by Aegaeon

### Updated Phase 4 Goals

**Multi-Model Serving:**
```
Current: 1 model per GPU
Phase 4 Target: 3-5 models per GPU
Aegaeon: 7 models per GPU
Stretch: Match Aegaeon (7 models)
```

**GPU Utilization:**
```
Current: Unknown (likely 60-70%)
Phase 4 Target: 85% (with continuous batching)
Aegaeon: 90%+ (with token-level scheduling)
Stretch: 90%+ (Phase 5)
```

**Switching Overhead:**
```
Naive: 20-30% (full model reload)
Phase 4 Target: 10% (component reuse)
Aegaeon: 3% (fine-grained everything)
Stretch: 5% (Phase 5)
```

---

## 🚀 Action Items

### Immediate (Phase 2-3)

**1. Graph Template Abstraction** (Week 16)
- [ ] Separate graph structure from weights
- [ ] Enable template sharing across models
- [ ] Benchmark: Memory savings

**2. Memory Pool Design** (Week 22-24)
- [ ] Design explicit memory pools
- [ ] Implement weight/activation/KV pools
- [ ] Benchmark: Fragmentation reduction

---

### Medium-Term (Phase 4)

**3. Blocked KV Cache** (Week 28)
- [ ] Implement PagedAttention-style blocks
- [ ] Add lazy synchronization
- [ ] Add prefetching support
- [ ] Benchmark: Memory efficiency

**4. Multi-Model Infrastructure** (Week 29-30)
- [ ] Model registry/loader
- [ ] Component reuse system
- [ ] Multi-model scheduler
- [ ] Benchmark: 3+ models on one GPU

---

### Long-Term (Phase 5)

**5. Token-Level Scheduler** (Week 43-44)
- [ ] Implement Aegaeon-style scheduling
- [ ] Token-level model switching
- [ ] Advanced batching
- [ ] Benchmark: Match Aegaeon's 2-5× improvement

---

## 📝 Summary

**What Aegaeon Teaches Us:**

1. **Token-level granularity** is the key to GPU efficiency
2. **Component reuse** reduces overhead by 97%
3. **Explicit memory management** is mandatory for production
4. **Multi-model serving** is the real-world use case
5. **Fine-grained KV cache** management is critical

**How Rullur Should Respond:**

1. **Phase 3:** Add memory pools and graph templates
2. **Phase 4:** Implement multi-model serving with blocked KV cache
3. **Phase 5:** Add token-level scheduling (Aegaeon-style)

**Expected Impact:**

Following Aegaeon's approach could give Rullur:
- 3-5× better GPU utilization
- 2-3× more models per GPU
- 80%+ reduction in resource needs
- Production-grade serving capability

**This aligns perfectly with our roadmap!** 🎯

---

## 🔗 References

- **Paper:** ACM DL - https://dl.acm.org/doi/10.1145/3731569.3764815
- **Related:** PagedAttention (vLLM) - Block-based KV cache
- **Related:** TensorRT-LLM KV cache reuse - NVIDIA's approach
- **Deployment:** Alibaba Cloud production (3+ months, dozens of models)

---

**Next Steps:**
1. Review roadmap updates
2. Prioritize memory management (Phase 3)
3. Design multi-model architecture (Phase 4)
4. Benchmark current multi-model capability (baseline)

**Aegaeon proves that dramatic efficiency gains are possible with smart system design. Let's incorporate these learnings into Rullur!** 🚀
