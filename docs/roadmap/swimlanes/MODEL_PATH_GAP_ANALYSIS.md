# Model Path Gap Analysis: LLaMA-Family Production Slice

**Owner:** Agent E
**Date:** 2026-04-20
**Scope:** LLaMA-family forward path from tokenizer through graph execution

## 1. LLaMA Forward Path: Complete Micro-Op Inventory

The LLaMA decomposer (`rullur-decomposer/src/llama.rs`) produces the following micro-ops per transformer layer, plus top-level ops for embedding and LM head projection.

### Per-Layer Micro-Ops (16 ops per layer)

| # | Micro-Op | Inputs | Outputs | Notes |
|---|----------|--------|---------|-------|
| 1 | `RmsNorm` | input, norm_weight | norm_out | Pre-attention normalization |
| 2 | `ElementwiseBinary(Mul)` | norm_out, attn_norm_weight | weighted_norm | RMS norm weight multiplication |
| 3 | `Gemm` (Q proj) | weighted_norm, q_weight | q_proj | trans_b=true, [bs*seq, hidden] |
| 4 | `Gemm` (K proj) | weighted_norm, k_weight | k_proj | trans_b=true, [bs*seq, kv_hidden] |
| 5 | `Gemm` (V proj) | weighted_norm, v_weight | v_proj | trans_b=true, [bs*seq, kv_hidden] |
| 6 | `RoPE` | q_proj, k_proj | q_rope, k_rope | Dual output (Q and K) |
| 7 | `FlashAttention` | q_rope, k_rope, v_proj | attn_output | GQA via num_kv_heads param |
| 8 | `Gemm` (O proj) | attn_output, o_weight | o_proj | trans_b=true |
| 9 | `ElementwiseBinary(Add)` | input, o_proj | residual1 | Residual connection 1 |
| 10 | `RmsNorm` | residual1, mlp_norm_weight | norm2_out | Pre-MLP normalization |
| 11 | `ElementwiseBinary(Mul)` | norm2_out, mlp_norm_weight | weighted_norm2 | RMS norm weight multiplication |
| 12 | `Gemm` (gate proj) | weighted_norm2, gate_weight | gate | trans_b=true |
| 13 | `Gemm` (up proj) | weighted_norm2, up_weight | up | trans_b=true |
| 14 | `Swiglu` | gate, up | swiglu_out | SiLU(gate) * up |
| 15 | `Gemm` (down proj) | swiglu_out, down_weight | mlp_out | trans_b=true |
| 16 | `ElementwiseBinary(Add)` | residual1, mlp_out | layer_out | Residual connection 2 |

### Top-Level Micro-Ops (3 ops, plus per-layer)

| # | Micro-Op | Inputs | Outputs | Notes |
|---|----------|--------|---------|-------|
| T1 | `EmbeddingLookup` | token_ids, token_embeddings | embeddings | U32 token IDs, F32 table |
| T2 | *[per-layer 16 ops]* x num_layers | | | |
| T3 | `RmsNorm` | last_layer_out, final_norm | norm_out | Final normalization |
| T4 | `ElementwiseBinary(Mul)` | norm_out, final_norm_weight | weighted_final | Final norm weight multiply |
| T5 | `Gemm` (LM head) | weighted_final, lm_weight | logits | trans_b=true, [bs*seq, vocab] |

### Total Op Counts

For a model with N layers:
- **Total ops:** 1 + (16 * N) + 3 = 16N + 4
- TinyLlama (N=22): 356 ops
- Llama-3.1-8B (N=32): 516 ops

## 2. CUDA Backend Coverage per Micro-Op

| Micro-Op | CUDA Native | CPU Fallback | F32 Only | Notes |
|----------|:-----------:|:------------:|:--------:|-------|
| `Gemm` | YES | -- | YES | Via cuBLAS `cublasSgemm_v2` |
| `RmsNorm` | YES | -- | YES | Custom kernel `launch_rmsnorm_unweighted_fp32` |
| `RoPE` | YES | -- | YES | Custom kernel `launch_rope_fp32`, uses RoPECache |
| `FlashAttention` | YES | -- | YES | Custom kernel `launch_flattened_attention_gqa_fp32`, supports GQA |
| `EmbeddingLookup` | YES | -- | YES | Custom kernel `launch_embedding_lookup_u32_f32` |
| `ElementwiseBinary(Add)` | YES | -- | YES | Custom kernel `launch_elementwise_binary_fp32` |
| `ElementwiseBinary(Mul)` | YES | -- | YES | Custom kernel `launch_elementwise_binary_fp32` |
| `Swiglu` | YES | -- | YES | Custom kernel `launch_swiglu_fp32` |

### Key CUDA Gaps

1. **FP16/BF16 not supported:** All native CUDA ops are F32 only. Production inference requires FP16 or BF16 for memory bandwidth and throughput.
2. **RmsNorm is "unweighted":** The CUDA kernel `launch_rmsnorm_unweighted_fp32` only computes the normalized output. The subsequent `ElementwiseBinary(Mul)` with the norm weight is a separate kernel launch. A fused RmsNorm kernel (norm + scale) would eliminate one kernel launch per norm site (2 per layer + 1 final = 2N+1 opportunities).
3. **No KV cache integration in attention:** The FlashAttention kernel computes full attention on the provided Q/K/V tensors. It does not integrate with the PagedAttention/KV cache system. This means the current path cannot serve multi-step autoregressive generation efficiently.
4. **CPU bridge fallback path:** Any micro-op not natively supported falls back to a CPU bridge that copies GPU buffers to host, runs on CpuBackend, and copies results back. This is correct but extremely slow. The `warned_cpu_bridge` flag warns once, and `fallback_counts` tracks which ops fall back.
5. **Llama3RoPE not used:** Llama-3.1 supports RoPE frequency scaling for context extension (8x, 16x). The `MicroOpType::Llama3RoPE` variant exists but is not used by the current LlamaDecomposer. Extended context beyond 8K/128K would need this.

## 3. Weight Mapping Coverage

### Mapped Weights (LlamaWeightNames)

All weights for LLaMA-family models are mapped via `LlamaWeightNames::new(num_layers, tie_word_embeddings)`:

| Weight Name Pattern | Graph Role | Shape Convention |
|---------------------|------------|------------------|
| `model.embed_tokens.weight` | Token embeddings | [vocab_size, hidden_size] |
| `model.layers.{i}.input_layernorm.weight` | Pre-attention norm | [hidden_size] |
| `model.layers.{i}.self_attn.q_proj.weight` | Q projection | [hidden_size, hidden_size] |
| `model.layers.{i}.self_attn.k_proj.weight` | K projection | [kv_hidden, hidden_size] |
| `model.layers.{i}.self_attn.v_proj.weight` | V projection | [kv_hidden, hidden_size] |
| `model.layers.{i}.self_attn.o_proj.weight` | O projection | [hidden_size, hidden_size] |
| `model.layers.{i}.post_attention_layernorm.weight` | Pre-MLP norm | [hidden_size] |
| `model.layers.{i}.mlp.gate_proj.weight` | Gate projection | [intermediate_size, hidden_size] |
| `model.layers.{i}.mlp.up_proj.weight` | Up projection | [intermediate_size, hidden_size] |
| `model.layers.{i}.mlp.down_proj.weight` | Down projection | [hidden_size, intermediate_size] |
| `model.norm.weight` | Final norm | [hidden_size] |
| `lm_head.weight` | LM head (if not tied) | [vocab_size, hidden_size] |

### Missing / Unmapped Weights

| Weight | Status | Impact |
|--------|--------|--------|
| Bias terms (any) | Not present in LLaMA-family | No impact; LLaMA models have no biases |
| `model.layers.{i}.self_attn.rotary_emb.inv_freq` | Not mapped | No impact; RoPE is computed from theta, not loaded |
| Attention bias tensors | Not mapped | No impact for LLaMA; not used |

### Weight Shape Validation

The loader validates byte sizes between the graph's expected tensor shapes and actual weight data. Any mismatch causes a hard error with the weight name, expected bytes, and actual bytes.

### Llama3Model Decomposer Bug (Non-Blocking)

The `Llama3Model` in `llama3_model.rs` allocates `lm_head` as `[hidden_size, vocab_size]` and uses `trans_b: false`. However, HuggingFace safetensors store `lm_head.weight` as `[vocab_size, hidden_size]`. This causes a shape mismatch at weight-load time.

This bug does NOT affect Llama-3.1-8B-Instruct because its `LlamaForCausalLM` architecture name maps to `ModelArchitecture::Llama`, routing it through the correct `LlamaModel` path (which uses `trans_b: true` and `[vocab_size, hidden_size]` shape).

## 4. Architecture Detection Gap

### Current Mapping

| HuggingFace `architectures` Value | Maps To | Actual Model |
|-----------------------------------|---------|---------------|
| `LlamaForCausalLM` | `ModelArchitecture::Llama` | Llama-2, TinyLlama, **Llama-3.1** |
| `Llama3ForCausalLM` | `ModelArchitecture::Llama3` | Non-standard/custom |
| `CodeLlamaForCausalLM` | `ModelArchitecture::CodeLlama` | CodeLlama |
| `YiForCausalLM` | `ModelArchitecture::Yi` | Yi |

### Key Finding: Llama-3.1 Maps to `Llama`, Not `Llama3`

`meta-llama/Llama-3.1-8B-Instruct` uses `LlamaForCausalLM` in its config.json. This maps to `ModelArchitecture::Llama`. This works correctly because:

- `build_graph_for_metadata` handles both `Llama` and `Llama3` identically (both use `LlamaModel`)
- `load_weights_for_metadata` handles both with `LlamaWeightNames`
- The metadata from `from_hf_config` correctly parses `vocab_size=128256`, `rope_theta=500000`, etc.
- `tie_word_embeddings=false` is correctly parsed from Llama-3.1 config

However, this means the `ModelArchitecture::Llama3` enum variant is effectively dead code for standard HuggingFace Llama-3 models. Only models with a non-standard `Llama3ForCausalLM` architecture string would hit it.

### TinyLlama Detection

`TinyLlama/TinyLlama-1.1B-Chat-v1.0` uses `LlamaForCausalLM` and maps to `ModelArchitecture::Llama`. It has `tie_word_embeddings=true`, which is correctly handled by `LlamaWeightNames::new(22, true)` (lm_head is omitted from weight names, graph uses tied embedding tensor).

## 5. Tokenizer Assumptions and Compatibility

### TinyLlama/TinyLlama-1.1B-Chat-v1.0

| Property | Value | Compatibility |
|----------|-------|----------------|
| Tokenizer type | BPE (SentencePiece-derived) | Supported via HuggingFace `tokenizers` crate |
| Vocab size | 32,000 | Matches `vocab_size` in config.json |
| EOS token | `</s>` (id=2) | Correctly found via `token_to_id("</s>")` fallback |
| BOS token | `<s>` (id=1) | Not explicitly checked in current code |
| Chat template | Llama-2 style (`[INST]...[/INST]`) | NOT applied by engine; caller must format |
| tie_word_embeddings | true | Correctly parsed; lm_head omitted from weight loading |

### meta-llama/Llama-3.1-8B-Instruct

| Property | Value | Compatibility |
|----------|-------|----------------|
| Tokenizer type | BPE (Tiktoken-derived) | Supported via HuggingFace `tokenizers` crate |
| Vocab size | 128,256 | Matches `vocab_size` in config.json |
| EOS token | `<\|eot_id\|>` (id=128009) | **NOT found by `token_to_id("</s>")` fallback** |
| EOS token (config) | `eos_token_id: [128001, 128009]` | Correctly parsed by `from_hf_config` (takes first) |
| BOS token | `<\|begin_of_text\|>` (id=128000) | Not explicitly checked in current code |
| Chat template | Llama-3 style (`<\|start_header_id\|>...`) | NOT applied by engine; caller must format |
| tie_word_embeddings | false | Correctly parsed; separate lm_head loaded |
| Special tokens | 128K+ vocab with many special tokens | Handled by tokenizer crate |

### Tokenizer Gaps

1. **EOS token fallback is wrong for Llama-3.1:** The engine's fallback `token_to_id("</s>")` returns 2 (the Llama-2 EOS). For Llama-3.1, EOS is 128009. The `eos_token_id_override` from config.json takes priority, so the current code path through `from_hf_directory` is safe. But the manual config path (`ModelConfig`) may not set `eos_token_id` correctly.

2. **Multiple EOS tokens not handled:** Llama-3.1 config has `eos_token_id: [128001, 128009]`. The current code takes only the first element. 128001 is `<\|end_of_text\|>` and 128009 is `<\|eot_id\|>`. The serving engine should stop on either, but currently only checks against a single `eos_token_id`.

3. **Chat templates not applied:** The engine expects pre-tokenized input. The caller must format the prompt with the correct chat template before passing it to the engine. This is correct for a raw inference engine, but the API layer should document this.

4. **BOS token not automatically prepended:** Some LLaMA models expect a BOS token at the start. The current path does not automatically prepend BOS. The tokenizer's `encode` method with `add_special_tokens=true` handles this, but the serving engine calls `encode(prompt, false)` (no special tokens).

## 6. Recommended Correctness Checks

### A. Tokenization Checks

| Check ID | Description | TinyLlama | Llama-3.1-8B |
|----------|-------------|:---------:|:------------:|
| T1 | EOS token ID extracted correctly from config.json | eos=2 | eos=128001 |
| T2 | BOS token ID present and correct | bos=1 | bos=128000 |
| T3 | Vocab size matches between tokenizer.json and config.json | 32000 | 128256 |
| T4 | Special tokens roundtrip: encode then decode produces original text | Yes | Yes |
| T5 | Multi-byte tokens handled correctly | Yes | Yes |
| T6 | Chat template tokens tokenize to expected IDs | `[INST]`=id, `[/INST]`=id | `<\|start_header_id\|>`=id |

### B. Generation Checks

| Check ID | Description | Pass Criteria |
|----------|-------------|---------------|
| G1 | Greedy decode matches reference (temperature=0) | Top-1 token matches HuggingFace reference for 5+ steps |
| G2 | Temperature sampling produces valid token IDs | All sampled IDs in range [0, vocab_size) |
| G3 | Repetition: same input produces same output with temperature=0 | Deterministic across 3 runs |
| G4 | Short prompt produces non-degenerate output | No all-same-token loops in first 20 tokens |
| G5 | Logits shape is [1, 1, vocab_size] for decode step | Shape validation |
| G6 | Logits are finite (no NaN/Inf) | All logits are finite floats |

### C. Stop Behavior Checks

| Check ID | Description | Pass Criteria |
|----------|-------------|---------------|
| S1 | EOS token stops generation | Generation halts when EOS is produced |
| S2 | Max tokens limit respected | Generation stops at max_tokens even without EOS |
| S3 | Single EOS check works for Llama-2/TinyLlama | token==2 triggers stop |
| S4 | EOS from config.json works for Llama-3.1 | token==128001 triggers stop |
| S5 | No premature stop on non-EOS token | Generation continues past non-EOS tokens |
| S6 | Empty prompt produces at least one token | Even empty input generates output |

### D. Weight Loading Checks

| Check ID | Description | Pass Criteria |
|----------|-------------|---------------|
| W1 | All expected weights present in safetensors | No "missing weights" error |
| W2 | Weight shapes match graph allocation | No shape mismatch errors |
| W3 | Tied embeddings: lm_head shares embed_tokens | TinyLlama: weight IDs match |
| W4 | Non-tied: lm_head loaded separately | Llama-3.1: separate tensor |
| W5 | KV head dimensions correct for GQA | K/V weight dims match num_kv_heads |
| W6 | Byte-level weight validation | expected_bytes == actual_bytes for all weights |

### E. End-to-End Checks

| Check ID | Description | Pass Criteria |
|----------|-------------|---------------|
| E1 | Known prompt produces known output (golden test) | Exact token-for-token match with reference |
| E2 | Perplexity on small corpus within expected range | PPL within 10% of HuggingFace reference |
| E3 | CPU and CUDA paths produce same output | Token IDs match between backends |
| E4 | Memory usage within expected bounds | No OOM, allocation counts reasonable |
| E5 | Latency within expected bounds (per-model) | TinyLlama <100ms/token, Llama-3.1 <200ms/token on GPU |

## 7. Summary of Blocking Gaps

| Gap | Severity | Blocks | Mitigation |
|-----|----------|--------|------------|
| No KV cache in FlashAttention | CRITICAL | Autoregressive serving | Integrate PagedFlashAttention micro-op |
| F32-only CUDA kernels | HIGH | Production throughput | Add FP16/BF16 native kernels |
| Unfused RmsNorm (2 kernel launches per norm) | MEDIUM | Throughput | Fuse RmsNorm+scale into single kernel |
| Llama3Model lm_head shape bug | LOW | Llama3Model path only | Fix shape to [vocab, hidden] + trans_b=true |
| Multiple EOS tokens not handled | MEDIUM | Llama-3.1 stop behavior | Change eos_token_id to Vec<u32> |
| No BOS auto-prepend in serving engine | LOW | Generation quality | Add BOS prepending in tokenizer encode call |
| Chat template not applied by engine | LOW | API usability | Document that caller must format prompts |
| Llama3RoPE not used for context extension | LOW | Extended context | Add Llama3RoPE op to decomposer |
| `ModelArchitecture::Llama3` effectively dead code | LOW | Code clarity | Map `LlamaForCausalLM` with versioned detection |