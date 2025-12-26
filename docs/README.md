# Rullur Documentation

Welcome to the Rullur documentation. This guide will help you navigate the documentation for this high-performance LLM inference engine.

## Quick Links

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
| [Quick Start Guide](guides/QUICK_START_GUIDE.md) | Extended getting started |
| [Architecture Addition Guide](guides/ARCHITECTURE_ADDITION_GUIDE.md) | How to add new model architectures |
| [Architecture Quick Reference](guides/ARCHITECTURE_QUICK_REFERENCE.md) | 5-minute reference card |
| [Model Loading](guides/MODEL_LOADING_COMPLETE.md) | Model loading pipeline |
| [LoRA Implementation](guides/LORA_IMPLEMENTATION.md) | LoRA adapter support |
| [LoRA Integration Guide](guides/LORA_INTEGRATION_GUIDE.md) | How to use LoRA adapters |
| [Mistral Architecture](guides/MISTRAL_ARCHITECTURE_COMPLETE.md) | Mistral model support |
| [Structured Generation](guides/STRUCTURED_GENERATION_COMPLETE.md) | Constrained decoding |
| [Migration Guide](guides/MIGRATION_GUIDE.md) | Migrating from other systems |

### [API](api/)

HTTP API documentation.

| Document | Description |
|----------|-------------|
| [HTTP API Complete](api/HTTP_API_COMPLETE.md) | Full HTTP API reference |
| [HTTP API Integration](api/HTTP_API_INTEGRATION_COMPLETE.md) | API integration details |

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
| [Speculative Decoding Design](architecture/SPECULATIVE_DECODING_DESIGN.md) | Speculative decoding |
| [Speculative Decoding Status](architecture/SPECULATIVE_DECODING_STATUS.md) | Implementation status |
| [Streaming Infrastructure](architecture/STREAMING_INFRASTRUCTURE.md) | Streaming generation |
| [Feature Parity](architecture/FEATURE_PARITY.md) | Feature comparison |
| [vLLM/SGLang Parity](architecture/VLLM_SGLANG_PARITY.md) | Compatibility analysis |
| [Rullur vs Modular MAX](architecture/RULLUR_VS_MODULAR_MAX.md) | Competitive analysis |
| [Learnings from Aegaeon](architecture/LEARNINGS_FROM_AEGAEON.md) | Research insights |

#### .rullur Format

| Document | Description |
|----------|-------------|
| [Format Specification](architecture/RULLUR_FORMAT_SPEC.md) | .rullur file format |
| [Format Summary](architecture/RULLUR_FORMAT_SUMMARY.md) | Format overview |
| [Format Comparison](architecture/RULLUR_FORMAT_COMPARISON.md) | vs other formats |
| [Implementation Plan](architecture/RULLUR_IMPLEMENTATION_PLAN.md) | Format implementation |

#### Dispatch System

| Document | Description |
|----------|-------------|
| [Dispatch Summary](architecture/DISPATCH_SUMMARY.md) | Dispatch system overview |
| [Dispatch vs JIT](architecture/DISPATCH_VS_JIT_ANALYSIS.md) | Architecture analysis |
| [Speculative Memory](architecture/SPECULATIVE_MEMORY.md) | Memory management |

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

#### Memory & Allocators

| Document | Description |
|----------|-------------|
| [Allocator Benchmark Results](performance/ALLOCATOR_BENCHMARK_RESULTS.md) | Allocator comparison |
| [Allocator Performance](performance/ALLOCATOR_PERFORMANCE.md) | Memory allocator guide |
| [jemalloc Default](performance/JEMALLOC_DEFAULT.md) | Why jemalloc is default |

#### Kernel Fusion

| Document | Description |
|----------|-------------|
| [Kernel Fusion Design](performance/KERNEL_FUSION_DESIGN.md) | Fusion architecture |
| [Kernel Fusion Results](performance/KERNEL_FUSION_RESULTS.md) | Performance results |
| [Kernel Fusion Status](performance/KERNEL_FUSION_FINAL_STATUS.md) | Implementation status |
| [SIMD Results](performance/SIMD_RESULTS.md) | SIMD optimization results |

### [Roadmap](roadmap/)

Project planning and milestones.

| Document | Description |
|----------|-------------|
| [Roadmap](roadmap/ROADMAP.md) | **Current roadmap** (start here) |
| [Roadmap 2025](roadmap/ROADMAP_2025.md) | 2025 planning |
| [Integrated Roadmap](roadmap/ROADMAP_INTEGRATED.md) | MAX + Aegaeon strategy |
| [Project Roadmap](roadmap/PROJECT_ROADMAP.md) | Detailed project phases |
| [Phase 1-2 Complete](roadmap/PHASE_1_2_COMPLETE.md) | Phase 1-2 summary |
| [Phase 1-2 Summary](roadmap/PHASE_1_2_SUMMARY.md) | What was delivered |

---

## Getting Started

1. **New to Rullur?** Start with [Quick Start](guides/QUICK_START.md)
2. **Want to understand the architecture?** Read [Technical Specifications](architecture/TECHNICAL_SPECIFICATIONS.md)
3. **Looking for API docs?** See [HTTP API Complete](api/HTTP_API_COMPLETE.md)
4. **Interested in performance?** Check [Benchmarking Complete](performance/BENCHMARKING_COMPLETE.md)
5. **Planning contributions?** Review [Roadmap](roadmap/ROADMAP.md)

---

## Key Concepts

### Micro-Operations
Rullur decomposes model operations into fine-grained micro-ops that can be executed across different backends. See [Micro-Op Architecture](architecture/MICRO_OP_ARCHITECTURE.md).

### Multi-Backend
Rullur supports 5 backends: CPU, CUDA, ROCm, Metal, and Vulkan. See [Multi-Backend](backends/MULTI_BACKEND_COMPLETE.md).

### PagedAttention
vLLM-style paged KV cache for memory-efficient inference. See [PagedAttention & GPTQ](architecture/PAGED_ATTENTION_GPTQ_COMPLETE.md).

### Kernel Fusion
Automatic operation fusion for reduced memory bandwidth. See [Kernel Fusion Design](performance/KERNEL_FUSION_DESIGN.md).

---

## Status

See [CURRENT_STATUS.md](CURRENT_STATUS.md) for the complete project status.

**Summary:**
- Phase 1 (Foundation): Complete
- Phase 2 (Performance): Complete
- Phase 3 (Optimization): In Progress
- 84+ tests passing
- 5 backends implemented
