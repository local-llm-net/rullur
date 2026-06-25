# CUDA Runtime Status

**Date:** 2026-05-11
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
| `RoPE` | YES | `launch_rope_fp32` | Supports `rotary_dim <= head_dim`; cached cos/sin |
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

## Warm-Path Native CUDA Ops (Other Models)

| MicroOp | Native CUDA | Kernel | Used By |
|---------|:-----------:|--------|---------|
| `LayerNorm` | YES | `launch_layernorm_fp32` | Gemma, GPT-J, BLOOM, Falcon, ViT, Phi3, InternVL |
| `Geglu` | YES | `launch_geglu_fp32` | Gemma, Gemma2 |
| `Silu` | YES | `launch_silu_fp32` | Mamba, Mamba2 |
| `Gelu` | YES | `launch_gelu_fp32` | GPT-J, StarCoder, Falcon, BLOOM, InternVL, ViT |
| `Relu` | YES | `launch_relu_fp32` | Generic |
| `BiasAdd` | YES | `launch_bias_add_fp32` | Qwen2/2.5 (q/k/v bias, `428ac99` — first GPU use on a serving hot path; correctness pending re-verify), Qwen2-VL, StarCoder, BLOOM, GPT-NeoX, InternVL, ViT |
| `ElementwiseBinary(Sub)` | YES | `launch_elementwise_binary_fp32` (op_type=2) | Generic |
| `ElementwiseBinary(Div)` | YES | `launch_elementwise_binary_fp32` (op_type=3) | Generic |
| `RmsNormWeighted` | YES | `launch_rmsnorm_fp32` (F32), `launch_bf16_rmsnorm` (BF16) | Fused via compiler pass for LLaMA-family |
| `RoPE` (BF16) | YES | `launch_bf16_rope` + `precompute_rope_cache_bf16_launch` | Dtype-dispatched; supports `rotary_dim <= head_dim` |
| `RoPE` (F16) | YES | `launch_rope_fp16` + `precompute_rope_cache_fp16_launch` | Dtype-dispatched; supports `rotary_dim <= head_dim` |
| `RmsNormWeighted` (F16) | YES | `launch_fp16_rmsnorm` | Dtype-dispatched from existing RmsNormWeighted micro-op; Turing+ (SM75+) |
| `Silu` (F16/BF16) | YES | `launch_silu_fp16/bf16` | Dtype-dispatched; Turing+/Ampere+ |
| `Gelu` (F16/BF16) | YES | `launch_gelu_fp16/bf16` | Dtype-dispatched; Turing+/Ampere+ |
| `Relu` (F16/BF16) | YES | `launch_relu_fp16/bf16` | Dtype-dispatched; Turing+/Ampere+ |
| `BiasAdd` (F16/BF16) | YES | `launch_bias_add_fp16/bf16` | Dtype-dispatched; Turing+/Ampere+ |
| `Swiglu` (F16/BF16) | YES | `launch_swiglu_fp16/bf16` | Dtype-dispatched; Turing+/Ampere+ |
| `Geglu` (F16/BF16) | YES | `launch_geglu_fp16/bf16` | Dtype-dispatched; Turing+/Ampere+ |
| `ElementwiseBinary` (F16/BF16) | YES | `launch_elementwise_binary_fp16/bf16` | Dtype-dispatched; Turing+/Ampere+ |
| `LayerNorm` (F16/BF16) | YES | `launch_layernorm_fp16/bf16` | Dtype-dispatched; Turing+/Ampere+ |

## Still Missing

(none of the previously-tracked warm-path or fusion gaps remain unwired on F32 or F16)

## Known Limitations

1. **F32 default; broad F16/BF16 coverage** — Gemm covers F16/BF16 (cuBLAS); `RmsNormWeighted`, `RoPE`, `Swiglu`, `Geglu`, `Silu`, `Gelu`, `Relu`, `BiasAdd`, `ElementwiseBinary`, and `LayerNorm` all dtype-dispatch to F16 (Turing+) and BF16 (Ampere+) kernels. FlashAttention has a separate `Bf16FlashAttention` micro-op variant. Only `EmbeddingLookup` remains F32-only (U32 token IDs with F32 embeddings).
2. ~~Unfused RmsNorm~~ — RESOLVED: `RmsNormWeighted` micro-op + fusion pass collapses RmsNorm + ElementwiseBinary(Mul) into a single kernel launch on backends with the weighted RmsNorm kernel (CUDA dispatches via `launch_rmsnorm_fp32`/`launch_bf16_rmsnorm`).
3. **FlashAttention correctness-first** - Not yet validated on real CUDA hardware.
4. ~~**RoPE limited**~~ — RESOLVED: `rope_forward_fp32/fp16` and `bf16_rope_kernel` now accept `rotary_dim` and handle partial rotation (`rotary_dim < head_dim`).
5. **Fallback counting** - `micro_op_type_name()` recognizes the LLaMA hot path ops plus LayerNorm, Geglu, Silu, Gelu, Relu, BiasAdd, RmsNormWeighted, and all four ElementwiseBinary variants; remaining unknown ops still bucket to "Other".

## Recommended Implementation Order

1. ~~LayerNorm wiring~~ — DONE
2. ~~Silu kernel~~ — DONE
3. ~~Gelu kernel~~ — DONE
4. ~~Geglu kernel~~ — DONE
5. ~~BiasAdd kernel~~ — DONE
6. **FP16/BF16 Gemm** (critical for production throughput) — DONE per PRODUCTION_STATUS
7. **GPU KV cache lifecycle wiring** (per-pass + per-request reset hooks) — DONE
8. ~~Fused RmsNorm~~ — DONE: `RmsNormWeighted` micro-op + fusion pass + CUDA + CPU dispatch
9. ~~Extend ElementwiseBinary to Sub/Div~~ — DONE
10. **Per-session GPU KV cache slot allocation** — gates continuous batching beyond v1's single-active-request constraint
11. ~~BF16 RmsNorm/RoPE wiring~~ — DONE: `RmsNormWeighted` and `RoPE` dtype-dispatch to `launch_bf16_rmsnorm` / `launch_bf16_rope`; new `precompute_rope_cache_bf16_launch` for the BF16 cos/sin cache.
12. ~~**F16 RmsNorm wiring**~~ — DONE: `launch_fp16_rmsnorm` kernel + FFI + dispatch; Turing+ (SM75+). F16 RoPE already wired.
13. ~~**BF16/F16 for activation kernels**~~ — DONE: Swiglu, Geglu, Silu, Gelu, Relu, BiasAdd all dtype-dispatch to F16 (Turing+) and BF16 (Ampere+). 
14. ~~**BF16/F16 for ElementwiseBinary and LayerNorm**~~ — DONE: both ops now dtype-dispatch to F16 (Turing+) and BF16 (Ampere+). All warm-path native ops except EmbeddingLookup have half-precision dispatch.
15. ~~**Partial-rotation RoPE**~~ — DONE: `rope_forward_fp32/fp16` and `bf16_rope_kernel` now accept `rotary_dim` and handle partial rotation (`rotary_dim < head_dim`). Enables GPT-NeoX, Phi, and others.
16. **Per-session GPU KV cache slot allocation** — DONE: implemented in CudaBackend + step loop.