# CUDA Runtime Status

**Date:** 2026-04-20
**Critical Path:** LLaMA-family single-node CUDA serving

## Native CUDA Dispatch Coverage

### LLaMA Hot Path (ALL COVERED)

| MicroOp | Native CUDA | Kernel | Notes |
|---------|:-----------:|--------|-------|
| `EmbeddingLookup` | YES | `launch_embedding_lookup_u32_f32` | U32 token IDs, F32 embeddings |
| `RmsNorm` | YES | `launch_rmsnorm_unweighted_fp32` | Unweighted; weight multiply via separate `ElementwiseBinary(Mul)` |
| `ElementwiseBinary(Mul)` | YES | `launch_elementwise_binary_fp32` | Used for RmsNorm weight scale |
| `ElementwiseBinary(Add)` | YES | `launch_elementwise_binary_fp32` | Residual connections |
| `Gemm` | YES | cuBLAS `cublasSgemm_v2` | F32 only |
| `RoPE` | YES | `launch_rope_fp32` | Only `rotary_dim == head_dim`; cached cos/sin |
| `FlashAttention` | YES | `launch_flattened_attention_gqa_fp32` | GQA-aware, correctness-first, F32 only |
| `Swiglu` | YES | `launch_swiglu_fp32` | Gate * sigmoid(gate) * up |

**All LLaMA hot-path ops have native CUDA dispatch. No LLaMA micro-ops fall back to CPU.**

### Per-Layer Op Count (LLaMA)

Each LLaMA layer emits 16 micro-ops:
- 1x EmbeddingLookup (first layer only) / 1x ElementwiseBinary(Add) (residual from embedding norm)
- 2x RmsNorm (attention norm + FFN norm)
- 2x ElementwiseBinary(Mul) (RmsNorm weight multiply)
- 2x ElementwiseBinary(Add) (residual connections)
- 7x Gemm (Q, K, V, O projections + gate, up, down)
- 1x RoPE
- 1x FlashAttention
- 1x Swiglu

Plus: 1x RmsNorm (final norm), 1x Gemm (lm_head)

Total for TinyLlama (22 layers): ~356 ops
Total for Llama-3.1-8B (32 layers): ~516 ops

## Missing Native CUDA Ops (Warm-Path for Other Models)

| Op | Used By | Existing Kernel? | Implementation Complexity |
|----|----------|-------------------|-------------------------|
| `LayerNorm` | Gemma, GPT-J, BLOOM, Falcon, ViT, Phi3, InternVL | YES - `launch_layernorm_fp32` in fused_kernels.cu | **Low** - just wiring |
| `Silu` | Mamba, Mamba2 | NO | **Low** - simple elementwise kernel |
| `Gelu` | GPT-J, StarCoder, Falcon, BLOOM, InternVL, ViT | NO | **Low** - simple elementwise kernel |
| `Geglu` | Gemma, Gemma2 | NO | **Low** - same pattern as Swiglu |
| `BiasAdd` | Qwen2-VL, StarCoder, BLOOM, GPT-NeoX, InternVL, ViT | NO | **Low** - broadcasting kernel |
| `ElementwiseBinary(Sub/Div)` | General utility | NO (only Add/Mul) | **Low** - extend existing kernel |

## Known Limitations

1. **F32 only** - All native CUDA kernels are F32. Production needs FP16/BF16 for throughput.
2. **Unfused RmsNorm** - Requires 2N+1 extra kernel launches per forward pass (norm + scale are separate).
3. **FlashAttention correctness-first** - Not yet validated on real CUDA hardware.
4. **RoPE limited** - Only supports `rotary_dim == head_dim` (no partial rotation).
5. **Fallback counting incomplete** - `micro_op_type_name()` only recognizes 7 native ops + "Attention"; unknown ops become "Other".

## Recommended Implementation Order

1. **LayerNorm wiring** (trivial, unlocks Gemma/GPT-J/BLOOM)
2. **Silu kernel** (simple, unlocks Mamba)
3. **Gelu kernel** (simple, unlocks GPT-J/StarCoder)
4. **Geglu kernel** (same pattern as Swiglu, unlocks Gemma)
5. **BiasAdd kernel** (simple broadcast, unlocks Qwen2-VL)
6. **FP16/BF16 Gemm** (critical for production throughput)
7. **Fused RmsNorm** (reduce kernel launch overhead)