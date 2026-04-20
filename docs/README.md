# Rullur Documentation

Welcome to the Rullur documentation. This guide will help you navigate the documentation for this high-performance LLM inference engine.

## Quick Links

- [Single-Node CUDA Production Plan](roadmap/PRODUCTION_PLAN_SINGLE_NODE_CUDA.md) - Active execution plan and source of truth
- [Production Status](roadmap/PRODUCTION_STATUS.md) - Living status for weekly review and daily updates
- [Project Status](CURRENT_STATUS.md) - Current implementation status
- [Roadmap](roadmap/ROADMAP.md) - Project roadmap and future plans
- [Quick Start](guides/QUICK_START.md) - Get started in 5 minutes

---

## Documentation Structure

### [Guides](guides/)

Getting started and how-to documentation.

| Document | Description |
|----------|-------------|
| [Quick Start](guides/QUICK_START.md) | Get Rullur running quickly |
| [Architecture Addition Guide](guides/ARCHITECTURE_ADDITION_GUIDE.md) | How to add new model architectures |
| [Architecture Quick Reference](guides/ARCHITECTURE_QUICK_REFERENCE.md) | 5-minute reference card |
| [Model Loading](guides/MODEL_LOADING_COMPLETE.md) | Model loading pipeline |
| [LoRA](guides/LORA.md) | LoRA adapter support |
| [Mistral Architecture](guides/MISTRAL_ARCHITECTURE_COMPLETE.md) | Mistral model support |
| [Structured Generation](guides/STRUCTURED_GENERATION_COMPLETE.md) | Constrained decoding |
| [Migration Guide](guides/MIGRATION_GUIDE.md) | Migrating from other systems |

### [API](api/)

HTTP API documentation.

| Document | Description |
|----------|-------------|
| [HTTP API](api/HTTP_API.md) | Full HTTP API reference |

### [Architecture](architecture/)

System design and technical architecture.

| Document | Description |
|----------|-------------|
| [Technical Specifications](architecture/TECHNICAL_SPECIFICATIONS.md) | Core technical specs |
| [Micro-Op Architecture](architecture/MICRO_OP_ARCHITECTURE.md) | Micro-operation system |
| [Micro-Op Analysis](architecture/MICRO_OPS_ANALYSIS.md) | Operation analysis |
| [Micro-Op Implementation Gap](architecture/MICRO_OP_IMPLEMENTATION_GAP.md) | Implementation status |
| [PagedAttention & GPTQ](architecture/PAGED_ATTENTION_GPTQ_COMPLETE.md) | KV cache and quantization |
| [Distributed Architecture](architecture/DISTRIBUTED_INFERENCE_ARCHITECTURE.md) | Multi-node inference |
| [Distributed Topology](architecture/DISTRIBUTED_TOPOLOGY.md) | Network topology |
| [Tensor Parallelism](architecture/TENSOR_PARALLELISM_COMPLETE.md) | Multi-GPU support |
| [Speculative Decoding](architecture/SPECULATIVE_DECODING.md) | Speculative decoding |
| [Streaming Infrastructure](architecture/STREAMING_INFRASTRUCTURE.md) | Streaming generation |
| [Dispatch System](architecture/DISPATCH_SYSTEM.md) | Operation dispatch |
| [.rullur Format](architecture/RULLUR_FORMAT.md) | Native model format |
| [Feature Parity](architecture/FEATURE_PARITY.md) | Feature comparison |
| [vLLM/SGLang Parity](architecture/VLLM_SGLANG_PARITY.md) | Compatibility analysis |
| [Rullur vs Modular MAX](architecture/RULLUR_VS_MODULAR_MAX.md) | Competitive analysis |
| [Learnings from Aegaeon](architecture/LEARNINGS_FROM_AEGAEON.md) | Research insights |

### [Backends](backends/)

Backend implementation documentation.

| Document | Description |
|----------|-------------|
| [Backend Roadmap](backends/BACKEND_ROADMAP.md) | Backend development status |
| [Multi-Backend](backends/MULTI_BACKEND_COMPLETE.md) | Multi-backend architecture |
| [CUDA Implementation](backends/CUDA_IMPLEMENTATION_COMPLETE.md) | NVIDIA CUDA backend |
| [ROCm Implementation](backends/ROCM_IMPLEMENTATION_COMPLETE.md) | AMD ROCm backend |
| [Flash Attention](backends/FLASH_ATTENTION_INTEGRATION.md) | Flash Attention integration |

### [Performance](performance/)

Performance optimization and benchmarking.

| Document | Description |
|----------|-------------|
| [Benchmarking Complete](performance/BENCHMARKING_COMPLETE.md) | Benchmark infrastructure |
| [Benchmark Results](performance/BENCHMARK_RESULTS.md) | Performance results |
| [Performance Gap Analysis](performance/PERFORMANCE_GAP_ANALYSIS.md) | vs competitors |
| [Hot Path Analysis](performance/HOT_PATH_ANALYSIS.md) | Critical path optimization |
| [Memory Allocators](performance/MEMORY_ALLOCATORS.md) | Allocator guide (jemalloc default) |
| [Kernel Fusion](performance/KERNEL_FUSION.md) | Operation fusion |
| [SIMD Results](performance/SIMD_RESULTS.md) | SIMD optimization results |

### [Roadmap](roadmap/)

Project planning and milestones.

| Document | Description |
|----------|-------------|
| [Single-Node CUDA Production Plan](roadmap/PRODUCTION_PLAN_SINGLE_NODE_CUDA.md) | **Active execution plan** (source of truth) |
| [Production Status](roadmap/PRODUCTION_STATUS.md) | Living status for weekly review |
| [Roadmap](roadmap/ROADMAP.md) | **Current roadmap** (start here) |
| [Integrated Roadmap](roadmap/ROADMAP_INTEGRATED.md) | MAX + Aegaeon strategy |
| [Phase 1-2 Complete](roadmap/PHASE_1_2_COMPLETE.md) | Phase 1-2 summary |

---

## Getting Started

1. **New to Rullur?** Start with [Quick Start](guides/QUICK_START.md)
2. **Want to understand the architecture?** Read [Technical Specifications](architecture/TECHNICAL_SPECIFICATIONS.md)
3. **Looking for API docs?** See [HTTP API](api/HTTP_API.md)
4. **Interested in performance?** Check [Benchmarking Complete](performance/BENCHMARKING_COMPLETE.md)
5. **Planning contributions?** Review [Single-Node CUDA Production Plan](roadmap/PRODUCTION_PLAN_SINGLE_NODE_CUDA.md)

---

## Key Concepts

### Micro-Operations
Rullur decomposes model operations into fine-grained micro-ops that can be executed across different backends. See [Micro-Op Architecture](architecture/MICRO_OP_ARCHITECTURE.md).

### Multi-Backend
Rullur supports 5 backends: CPU, CUDA, ROCm, Metal, and Vulkan. See [Multi-Backend](backends/MULTI_BACKEND_COMPLETE.md).

### PagedAttention
vLLM-style paged KV cache for memory-efficient inference. See [PagedAttention & GPTQ](architecture/PAGED_ATTENTION_GPTQ_COMPLETE.md).

### Kernel Fusion
Automatic operation fusion for reduced memory bandwidth. See [Kernel Fusion](performance/KERNEL_FUSION.md).

---

## Status

See [CURRENT_STATUS.md](CURRENT_STATUS.md) for the complete project status.

For active execution and weekly review, use [Single-Node CUDA Production Plan](roadmap/PRODUCTION_PLAN_SINGLE_NODE_CUDA.md) and [Production Status](roadmap/PRODUCTION_STATUS.md).

**Summary:**
- Phase 1 (Foundation): ✅ Complete
- Phase 2 (Performance): ✅ Complete
- Phase 3 (Optimization): ✅ Complete
- Phase 4 (MoE): ✅ Complete - Dbrx
- Phase 5 (State-Space): ✅ Complete - Mamba, Mamba2
- Phase 6 (Multimodal): ✅ Complete - InternVL, Phi3Vision
- Phase 7 (Embedding): ✅ Complete - E5Mistral, GteQwen, Bge

**32 model architectures supported across 7 phases**
- 287+ tests passing
- 5 backends implemented
