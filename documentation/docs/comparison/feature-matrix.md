# Feature Matrix

A comprehensive feature-by-feature comparison across Rullur, vLLM, SGLang, and Modular MAX.

**Legend:**

- **Yes** -- Supported and production-ready
- **Partial** -- Implemented but limited or not fully mature
- **Planned** -- On the roadmap but not yet available
- **No** -- Not supported and not planned

---

## Inference Capabilities

| Feature | Rullur | vLLM | SGLang | Modular MAX |
|---------|--------|------|--------|-------------|
| Text generation | Yes | Yes | Yes | Yes |
| Chat / multi-turn | Yes | Yes | Yes | Yes |
| Streaming output | Yes | Yes | Yes | Yes |
| Structured generation (JSON) | Yes | Yes | Yes (fastest) | Yes |
| Structured generation (regex) | Yes | Yes | Yes (fastest) | Yes |
| Context-free grammar | Partial | Partial | Yes | Partial |
| Function calling | Yes | Yes | Yes | Yes |
| Speculative decoding | Partial | Yes | Yes | Yes |
| Beam search | Partial | Yes | Yes | Yes |
| Logprobs | Yes | Yes | Yes | Yes |
| Stop sequences | Yes | Yes | Yes | Yes |
| Token healing | Partial | Yes | Yes | Partial |

---

## Quantization

| Feature | Rullur | vLLM | SGLang | Modular MAX |
|---------|--------|------|--------|-------------|
| FP16 | Yes | Yes | Yes | Yes |
| BF16 | Yes | Yes | Yes | Yes |
| INT8 (weight-only) | Yes | Yes | Yes | Yes |
| INT4 (weight-only) | Yes | Yes | Yes | Yes |
| GPTQ | Yes | Yes | Yes | Yes |
| AWQ | Yes | Yes | Yes | Yes |
| FP8 (E4M3) | Yes | Yes | Yes | Yes |
| GGUF | Partial | Partial | No | No |
| SmoothQuant | No | Yes | Partial | Yes |
| Activation quantization | Partial | Yes | Partial | Yes |

---

## Attention and KV Cache

| Feature | Rullur | vLLM | SGLang | Modular MAX |
|---------|--------|------|--------|-------------|
| PagedAttention | Yes | Yes (inventor) | Yes | No |
| FlashAttention v2 | Yes | Yes | Yes | Yes |
| RadixAttention | No | No | Yes (inventor) | No |
| Prefix caching | Partial | Yes | Yes (automatic) | Yes |
| Sliding window attention | Yes | Yes | Yes | Yes |
| Multi-query attention (MQA) | Yes | Yes | Yes | Yes |
| Grouped-query attention (GQA) | Yes | Yes | Yes | Yes |
| KV cache offloading (CPU) | Planned | Partial | Partial | No |
| Chunked prefill | Partial | Yes | Yes | Yes |
| Automatic prefix sharing | No | Partial | Yes | No |

---

## Batching and Scheduling

| Feature | Rullur | vLLM | SGLang | Modular MAX |
|---------|--------|------|--------|-------------|
| Continuous batching | Yes | Yes | Yes | Yes |
| Dynamic batching | Yes | Yes | Yes | Yes |
| Priority scheduling | Partial | Yes | Yes | Yes |
| Preemption | Planned | Yes | Yes | Yes |
| Rate limiting | Partial | Yes | Yes | Yes |
| Cluster scheduling | No | No | No | Yes (Mammoth) |
| Multi-model serving | Planned | Yes | Partial | Yes |

---

## Parallelism and Scaling

| Feature | Rullur | vLLM | SGLang | Modular MAX |
|---------|--------|------|--------|-------------|
| Tensor parallelism | Yes | Yes | Yes | Yes |
| Pipeline parallelism | Partial | Yes | Partial | Yes |
| Multi-GPU (single node) | Partial | Yes | Yes | Yes |
| Multi-node | Partial | Yes | Partial | Yes |
| Expert parallelism (MoE) | Partial | Yes | Yes | Yes |
| Automatic parallelism | No | Partial | No | Yes |

---

## Model Adapters

| Feature | Rullur | vLLM | SGLang | Modular MAX |
|---------|--------|------|--------|-------------|
| LoRA | Yes | Yes | Yes | Yes |
| QLoRA | Partial | Yes | Partial | Yes |
| Multi-LoRA serving | Planned | Yes | Partial | Partial |
| Adapter hot-swapping | Planned | Yes | Partial | Partial |

---

## API and Compatibility

| Feature | Rullur | vLLM | SGLang | Modular MAX |
|---------|--------|------|--------|-------------|
| OpenAI-compatible API | Yes | Yes | Yes | Yes |
| `/v1/completions` | Yes | Yes | Yes | Yes |
| `/v1/chat/completions` | Yes | Yes | Yes | Yes |
| `/v1/embeddings` | Partial | Yes | Yes | Yes |
| SSE streaming | Yes | Yes | Yes | Yes |
| vLLM API compatibility | Partial | Yes (native) | Partial | Partial |
| Python client SDK | No | Yes | Yes | Yes |
| Rust client SDK | Yes | No | No | No |
| gRPC | No | Partial | No | Partial |

---

## Hardware Backends

| Backend | Rullur | vLLM | SGLang | Modular MAX |
|---------|--------|------|--------|-------------|
| CPU (x86 AVX2/AVX-512) | Yes | Partial | Partial | Yes |
| CPU (ARM NEON) | Yes | Partial | No | Yes |
| NVIDIA CUDA | Yes | Yes | Yes | Yes |
| NVIDIA Tensor Cores | Yes | Yes | Yes | Yes |
| AMD ROCm | Yes | Yes | Yes | Yes |
| AMD Matrix Cores | Yes | Partial | Partial | Partial |
| Apple Metal | Yes | No | No | No |
| Vulkan (SPIR-V) | Yes | No | No | No |
| Intel oneAPI | Partial | No | No | Partial |
| Custom accelerators | No | No | No | Partial |

---

## Model Architecture Support

| Category | Rullur (32) | vLLM (150+) | SGLang (50+) | Modular MAX (500+) |
|----------|-------------|-------------|--------------|---------------------|
| Llama / Llama 2 / Llama 3 | Yes | Yes | Yes | Yes |
| Mistral | Yes | Yes | Yes | Yes |
| Mixtral (MoE) | Yes | Yes | Yes | Yes |
| Qwen / Qwen2 | Yes | Yes | Yes | Yes |
| Falcon | Yes | Yes | Yes | Yes |
| GPT-J / GPT-NeoX | Yes | Yes | Yes | Yes |
| StarCoder | Yes | Yes | Yes | Yes |
| Phi-2 / Phi-3 | Yes | Yes | Yes | Yes |
| Gemma / Gemma 2 | Partial | Yes | Yes | Yes |
| Mamba (state-space) | Yes | Yes | Partial | Yes |
| Dbrx (MoE) | Yes | Yes | Yes | Yes |
| LLaVA (multimodal) | Yes | Yes | Yes | Yes |
| Qwen2VL (multimodal) | Yes | Yes | Yes | Yes |
| InternVL (multimodal) | Yes | Yes | Partial | Yes |
| Embedding models | Partial | Yes | Yes | Yes |
| Reward models | No | Yes | Partial | Yes |

---

## Production and Deployment

| Feature | Rullur | vLLM | SGLang | Modular MAX |
|---------|--------|------|--------|-------------|
| Docker images | Partial | Yes | Yes | Yes |
| Docker Compose | Partial | Yes | Partial | Yes |
| Kubernetes (Helm) | Partial | Yes | Partial | Yes |
| Health checks | Yes | Yes | Yes | Yes |
| Prometheus metrics | Partial | Yes | Partial | Yes |
| Request logging | Yes | Yes | Yes | Yes |
| Graceful shutdown | Yes | Yes | Yes | Yes |
| Auto-scaling | No | Partial | No | Yes |
| Enterprise support | No | Community | Community | Yes (commercial) |
| SLA guarantees | No | No | No | Yes |
| Container size | -- | ~7 GB | ~5 GB | <700 MB |

---

## Developer Experience

| Feature | Rullur | vLLM | SGLang | Modular MAX |
|---------|--------|------|--------|-------------|
| Primary language | Rust | Python | Python | Mojo / Python |
| Custom op authoring | Rust traits | CUDA / Triton | Triton | Mojo |
| Type safety | Compile-time (Rust) | Runtime (Python) | Runtime (Python) | Compile-time (Mojo) |
| Memory safety | Ownership system | Manual (C++) | Manual (C++) | Manual (Mojo) |
| Package manager | Cargo | pip | pip | Modular CLI |
| CLI tool | `rullur` (7 commands) | `vllm serve` | `python -m sglang` | `max` / `magic` |
| REPL / notebook | No | Yes (Jupyter) | Yes (Jupyter) | Partial |
| Documentation | Growing | Extensive | Good | Extensive |
| Community size | Small | Large | Medium | Medium |

---

## Summary

**Strongest in each category:**

| Category | Leader | Why |
|----------|--------|-----|
| Throughput | MAX / SGLang | Compiler optimization, RadixAttention |
| Model count | MAX | 500+ via graph compiler |
| Structured generation | SGLang | Compressed FSM, 3x faster |
| Hardware breadth | Rullur | 5 backends (only one with Metal + Vulkan) |
| Transparency | Rullur | Explicit micro-ops, no compilation |
| Memory safety | Rullur | Rust ownership system |
| Production maturity | vLLM | Years of battle-testing |
| Enterprise deployment | MAX | Commercial support, Mammoth scheduler |
| Multi-turn optimization | SGLang | RadixAttention prefix sharing |
| Cold-start latency | Rullur | <100ns dispatch, zero JIT |
| Educational value | Rullur | Readable, traceable architecture |
| Open-source license | Rullur / vLLM / SGLang | Apache 2.0 (MAX is commercial) |

---

## Notes on This Matrix

- Feature support levels are based on publicly available documentation and source code as of early 2025.
- "Partial" means the feature exists but may be incomplete, experimental, or not fully documented.
- "Planned" means the feature is on a public roadmap or has been discussed by maintainers.
- Performance claims for vLLM, SGLang, and MAX come from their published benchmarks. Rullur's numbers come from internal testing on CPU only.
- This matrix will be updated as Rullur and the other engines evolve.

---

## Further Reading

- [How Rullur Compares](index.md) -- overview and positioning
- [Rullur vs vLLM](vs-vllm.md) -- detailed comparison
- [Rullur vs SGLang](vs-sglang.md) -- detailed comparison
- [Rullur vs Modular MAX](vs-modular-max.md) -- detailed comparison
