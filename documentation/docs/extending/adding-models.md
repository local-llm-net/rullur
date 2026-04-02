# Adding a Model Architecture

This guide walks through the full process of adding a new model architecture to Rullur. It is the most common extension task and involves three phases: decomposition, backend verification, and end-to-end validation.

## Overview

Adding a model architecture means teaching Rullur how to break the model's forward pass into micro-ops. The result is a *decomposer* -- a Rust struct that builds a `ComputeGraph` of `MicroOp` nodes.

The three phases are:

1. **Decomposition** -- Create a decomposer that emits the right micro-ops for your architecture.
2. **Backend verification** -- Confirm that every micro-op your decomposer uses is implemented in the target backend(s).
3. **Validation** -- Run end-to-end tests to verify correctness.

### The Golden Rule

> If a micro-op appears in your decomposer, it **must** have a matching arm in the backend's `execute_micro_op` match statement.

A decomposer that builds a valid graph but uses an op the backend does not support will fail at runtime with `UnsupportedOp`. The workflow below is designed to catch this before it happens.

## Pre-Implementation Checklist

Before writing code, answer these questions:

- [ ] What architecture family does this model belong to? (transformer, SSM, MoE, multimodal, embedding)
- [ ] Which existing decomposer is closest? (This will be your starting template.)
- [ ] What attention mechanism does it use? (MHA, GQA, MQA, MLA, sliding window, ALiBi)
- [ ] What activation function does the FFN use? (SwiGLU, GeGLU, GELU, ReLU, SiLU)
- [ ] What normalization does it use? (RMSNorm, LayerNorm)
- [ ] What positional encoding does it use? (RoPE, ALiBi, PartialRoPE, DynamicNTKRoPE, none)
- [ ] Does it have any unique ops? (MoE routing, selective scan, vision encoder, pooling)

## Phase 1: Decomposition

### 1.1 Update ModelMetadata

Add your architecture to the `ModelArchitecture` enum in `crates/rullur-model-loader/src/metadata.rs`:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelArchitecture {
    // ... existing variants ...

    /// YourModel (brief description)
    YourModel,
}
```

Then add a constructor method on `ModelMetadata` with the model's configuration:

```rust
impl ModelMetadata {
    /// Create metadata for YourModel
    ///
    /// YourModel features:
    /// - Key feature 1
    /// - Key feature 2
    pub fn your_model() -> Self {
        Self {
            architecture: ModelArchitecture::YourModel,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 11008,
            num_heads: 32,
            num_kv_heads: 8,          // GQA ratio
            vocab_size: 32000,
            max_seq_len: 4096,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: None,     // or Some(4096)
            num_experts: None,        // or Some(8) for MoE
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
        }
    }
}
```

If the model needs metadata fields that do not exist yet (e.g., a novel attention parameter), add them to the `ModelMetadata` struct with `#[serde(default)]` so existing serialized configs remain compatible.

### 1.2 Create the Decomposer

Create two files in `crates/rullur-decomposer/src/`:

- `your_model.rs` -- the decomposer (micro-op graph construction)
- `your_model_model.rs` -- the full-model wrapper (layer loop, embedding, output head)

Start from the closest existing decomposer. For a standard transformer, start from `llama.rs`. For MoE, start from `mixtral.rs` or `dbrx.rs`. For SSM, start from `mamba.rs`.

Here is a decomposer template for a standard transformer:

```rust
//! YourModel decomposer

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::MicroOpType;
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// YourModel decomposer
pub struct YourModelDecomposer {
    metadata: ModelMetadata,
}

impl YourModelDecomposer {
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Decompose a single attention layer
    pub fn decompose_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        q_weight: TensorId,
        k_weight: TensorId,
        v_weight: TensorId,
        o_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let num_heads = self.metadata.num_heads;
        let num_kv_heads = self.metadata.num_kv_heads;
        let head_dim = hidden / num_heads;
        let kv_hidden = num_kv_heads * head_dim;

        // Q projection
        let q_proj_shape = TensorShape::new(
            vec![batch_size, seq_len, hidden], DataType::F32,
        );
        let q_proj = builder.alloc_tensor(q_proj_shape.clone());
        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false, trans_b: false,
                m: batch_size * seq_len, n: hidden, k: hidden,
                alpha: 1.0, beta: 0.0,
            },
            vec![input, q_weight],
            vec![q_proj],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        // K projection
        let k_proj_shape = TensorShape::new(
            vec![batch_size, seq_len, kv_hidden], DataType::F32,
        );
        let k_proj = builder.alloc_tensor(k_proj_shape.clone());
        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false, trans_b: false,
                m: batch_size * seq_len, n: kv_hidden, k: hidden,
                alpha: 1.0, beta: 0.0,
            },
            vec![input, k_weight],
            vec![k_proj],
            (2 * batch_size * seq_len * hidden * kv_hidden) as u64,
        )?;

        // V projection
        let v_proj = builder.alloc_tensor(k_proj_shape.clone());
        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false, trans_b: false,
                m: batch_size * seq_len, n: kv_hidden, k: hidden,
                alpha: 1.0, beta: 0.0,
            },
            vec![input, v_weight],
            vec![v_proj],
            (2 * batch_size * seq_len * hidden * kv_hidden) as u64,
        )?;

        // Positional encoding (RoPE for most models)
        let q_rope = builder.alloc_tensor(q_proj_shape.clone());
        let k_rope = builder.alloc_tensor(k_proj_shape.clone());
        builder.add_op(
            MicroOpType::RoPE {
                theta: self.metadata.rope_theta,
                max_seq_len: self.metadata.max_seq_len,
                rotary_dim: head_dim,
            },
            vec![q_proj, k_proj],
            vec![q_rope, k_rope],
            (batch_size * seq_len * hidden) as u64,
        )?;

        // Attention
        let attn_shape = TensorShape::new(
            vec![batch_size, seq_len, hidden], DataType::F32,
        );
        let attn_output = builder.alloc_tensor(attn_shape);
        builder.add_op(
            MicroOpType::FlashAttention {
                num_heads,
                head_dim,
                seq_len,
                causal: true,
            },
            vec![q_rope, k_rope, v_proj],
            vec![attn_output],
            (4 * batch_size * num_heads * seq_len * seq_len * head_dim) as u64,
        )?;

        // Output projection
        let output_shape = TensorShape::new(
            vec![batch_size, seq_len, hidden], DataType::F32,
        );
        let output = builder.alloc_tensor(output_shape);
        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false, trans_b: false,
                m: batch_size * seq_len, n: hidden, k: hidden,
                alpha: 1.0, beta: 0.0,
            },
            vec![attn_output, o_weight],
            vec![output],
            (2 * batch_size * seq_len * hidden * hidden) as u64,
        )?;

        Ok(output)
    }

    /// Decompose MLP (Feed-Forward) layer
    pub fn decompose_mlp(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        gate_weight: TensorId,
        up_weight: TensorId,
        down_weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let hidden = self.metadata.hidden_size;
        let intermediate = self.metadata.intermediate_size;

        // Gate projection
        let gate_shape = TensorShape::new(
            vec![batch_size, seq_len, intermediate], DataType::F32,
        );
        let gate = builder.alloc_tensor(gate_shape.clone());
        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false, trans_b: false,
                m: batch_size * seq_len, n: intermediate, k: hidden,
                alpha: 1.0, beta: 0.0,
            },
            vec![input, gate_weight],
            vec![gate],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        // Up projection
        let up = builder.alloc_tensor(gate_shape.clone());
        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false, trans_b: false,
                m: batch_size * seq_len, n: intermediate, k: hidden,
                alpha: 1.0, beta: 0.0,
            },
            vec![input, up_weight],
            vec![up],
            (2 * batch_size * seq_len * hidden * intermediate) as u64,
        )?;

        // Activation (change this for your model)
        let activated = builder.alloc_tensor(gate_shape);
        builder.add_op(
            MicroOpType::Swiglu,  // or Geglu, Gelu, etc.
            vec![gate, up],
            vec![activated],
            (batch_size * seq_len * intermediate * 10) as u64,
        )?;

        // Down projection
        let output_shape = TensorShape::new(
            vec![batch_size, seq_len, hidden], DataType::F32,
        );
        let output = builder.alloc_tensor(output_shape);
        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false, trans_b: false,
                m: batch_size * seq_len, n: hidden, k: intermediate,
                alpha: 1.0, beta: 0.0,
            },
            vec![activated, down_weight],
            vec![output],
            (2 * batch_size * seq_len * intermediate * hidden) as u64,
        )?;

        Ok(output)
    }
}
```

Adapt the template based on your model's needs:

- **ALiBi models (Falcon, BLOOM):** Replace `RoPE` with `ALiBi` and use `FusedQKVProj` / `FusedQKVAttention` if the model uses fused QKV.
- **MoE models:** After the attention block, route tokens through experts using `MoeRouting`, `ConditionalExpertCompute`, and `MoeCombine`.
- **SSM models (Mamba):** Replace the entire attention + MLP block with `CausalConv1D`, `SSMDiscretize`, `SelectiveScan`, and `MambaGate`.
- **Multimodal models:** Add a vision encoder path using `PatchEmbed`, `ViTAttention`, and a projection layer before the LLM backbone.
- **Embedding models:** Add pooling at the end using `LastTokenPooling`, `MeanPooling`, or `CLSPooling`, followed by `L2Normalize`.

### 1.3 Register in lib.rs

Add your decomposer modules and re-exports in `crates/rullur-decomposer/src/lib.rs`:

```rust
pub mod your_model;
pub mod your_model_model;

pub use your_model::{YourModelDecomposer, YourModelLayerWeights};
pub use your_model_model::{YourModelModel, YourModelModelWeights};
```

### 1.4 Add Tests

Add unit tests in your decomposer file to verify the graph structure:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelMetadata;

    #[test]
    fn test_attention_decomposition() {
        let metadata = ModelMetadata::your_model();
        let decomposer = YourModelDecomposer::new(metadata.clone());
        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 128;
        let hidden = metadata.hidden_size;

        let input_shape = TensorShape::new(
            vec![batch_size, seq_len, hidden], DataType::F32,
        );
        let weight_shape = TensorShape::new(
            vec![hidden, hidden], DataType::F32,
        );

        let input = builder.alloc_tensor(input_shape);
        let q_w = builder.alloc_tensor(weight_shape.clone());
        let k_w = builder.alloc_tensor(weight_shape.clone());
        let v_w = builder.alloc_tensor(weight_shape.clone());
        let o_w = builder.alloc_tensor(weight_shape);

        let _output = decomposer
            .decompose_attention(
                &mut builder, input, q_w, k_w, v_w, o_w,
                batch_size, seq_len,
            )
            .unwrap();

        // Verify expected op count:
        // 4 GEMMs (Q/K/V/O proj) + 1 RoPE + 1 FlashAttention = 6
        assert_eq!(builder.graph_mut().num_ops(), 6);
    }

    #[test]
    fn test_mlp_decomposition() {
        let metadata = ModelMetadata::your_model();
        let decomposer = YourModelDecomposer::new(metadata.clone());
        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 128;
        let hidden = metadata.hidden_size;
        let intermediate = metadata.intermediate_size;

        let input = builder.alloc_tensor(
            TensorShape::new(vec![batch_size, seq_len, hidden], DataType::F32),
        );
        let gate_w = builder.alloc_tensor(
            TensorShape::new(vec![hidden, intermediate], DataType::F32),
        );
        let up_w = builder.alloc_tensor(
            TensorShape::new(vec![hidden, intermediate], DataType::F32),
        );
        let down_w = builder.alloc_tensor(
            TensorShape::new(vec![intermediate, hidden], DataType::F32),
        );

        let _output = decomposer
            .decompose_mlp(
                &mut builder, input, gate_w, up_w, down_w,
                batch_size, seq_len,
            )
            .unwrap();

        // 3 GEMMs + 1 activation = 4 ops
        assert_eq!(builder.graph_mut().num_ops(), 4);
    }
}
```

## Phase 2: Verify Backend Coverage

### 2.1 List All Micro-Ops

Inventory every `MicroOpType` variant your decomposer emits. For a standard transformer like LLaMA, the list is:

- `Gemm`
- `RoPE`
- `FlashAttention`
- `RmsNorm`
- `Swiglu`
- `ElementwiseBinary` (Add, Mul)
- `EmbeddingLookup`

### 2.2 Check the CPU Backend Match Statement

The CPU backend's dispatch is in `crates/rullur-cpu/src/backend.rs` inside the `execute_micro_op` method. Search for each op in the match statement:

```bash
# Check if an op is handled
grep "MicroOpType::YourOp" crates/rullur-cpu/src/backend.rs
```

The match statement (around line 1142) maps every supported `MicroOpType` variant to an executor method. Any variant not listed falls through to the catch-all:

```rust
_ => Err(RullurError::UnsupportedOp(format!(
    "CPU backend does not support {:?} yet",
    std::mem::discriminant(&op.op_type)
))),
```

### 2.3 Create a Support Matrix

Build a table of every op your decomposer needs and whether each backend supports it:

| Micro-Op | CPU | CUDA | Metal | ROCm |
|----------|-----|------|-------|------|
| Gemm | Yes | Yes | Yes | Yes |
| RoPE | Yes | -- | -- | -- |
| FlashAttention | Yes | Yes | Yes | -- |
| RmsNorm | Yes | -- | -- | -- |
| Swiglu | Yes | -- | -- | -- |
| ElementwiseBinary | Yes | -- | -- | -- |
| EmbeddingLookup | Yes | -- | -- | -- |
| **YourNewOp** | **No** | **No** | **No** | **No** |

Any "No" in the CPU column is a blocker -- the CPU backend is the reference implementation and must support all ops.

### 2.4 Implement Missing Ops

For each missing op, you have three options:

**Option A: Full implementation.** Write the op from scratch in `crates/rullur-cpu/src/ops.rs`, add an executor method in `backend.rs`, and add the match arm. This is required for correctness-critical ops.

**Option B: Fallback to an existing op.** If the new op is a specialization of an existing one, delegate to it. For example, `SlidingWindowAttention` falls back to `FlashAttention` in the CPU backend (correct but not optimal):

```rust
MicroOpType::SlidingWindowAttention { .. } => {
    self.execute_sliding_window_attention(op, buffers)
}
```

**Option C: Return `UnsupportedOp`.** If the op is GPU-only and not needed for CPU testing, leave it out of the match statement. The catch-all will produce a clear error message.

See the [Adding Backend Operations](adding-backend-ops.md) guide for the step-by-step process.

## Phase 3: Validate

### 3.1 End-to-End Test

Create an integration test that decomposes the model, allocates buffers, fills them with test data, and executes the graph:

```rust
#[test]
fn test_your_model_end_to_end() {
    use rullur_cpu::CpuBackend;
    use rullur_core::Backend;

    let metadata = ModelMetadata::your_model();
    let decomposer = YourModelDecomposer::new(metadata.clone());
    let backend = CpuBackend::new();

    let mut builder = GraphBuilder::new();

    // Build the graph (single layer for testing)
    let batch_size = 1;
    let seq_len = 16;
    // ... allocate tensors, build graph ...

    let graph = builder.build();

    // Execute -- this should not return UnsupportedOp
    for op in graph.ops() {
        let buffers = graph.buffer_map_for(op);
        backend.execute_micro_op(op, &buffers)
            .expect("Op execution failed");
    }
}
```

### 3.2 Verification Commands

Run these commands to verify your changes:

```bash
# Build the decomposer crate
cargo build -p rullur-decomposer

# Run decomposer tests
cargo test -p rullur-decomposer -- your_model

# Run CPU backend tests
cargo test -p rullur-cpu

# Run the full test suite (optional, slower)
cargo test --workspace
```

## Architecture Pattern Reference

Different model families use different sets of micro-ops. Here is a reference table:

| Phase | Models | Key Micro-Ops |
|-------|--------|---------------|
| 1-3: Standard Transformer | LLaMA, Mistral, Phi, Qwen, Gemma, Yi, CodeLlama, Llama3, CommandR | `Gemm`, `FlashAttention`, `RoPE`, `RmsNorm`, `Swiglu`/`Geglu`/`Gelu`, `ElementwiseBinary`, `EmbeddingLookup` |
| 3: ALiBi Models | Falcon, BLOOM, MPT | `Gemm`, `FusedQKVProj`, `FusedQKVAttention`, `ALiBi`, `LayerNorm`, `Gelu`, `BiasAdd` |
| 3: Partial RoPE | GPT-NeoX, StableLM, GPT-J | `Gemm`, `PartialRoPE`, `FlashAttention`, `LayerNorm`, `Gelu` |
| 4: MoE | Mixtral, DBRX, DeepSeek-V2/V3 | All standard ops + `MoeRouting`, `ConditionalExpertCompute`, `MoeCombine` (DeepSeek also adds `MLA`, `DeepSeekMoeRouting`, `SharedExpertCompute`) |
| 5: State-Space | Mamba | `EmbeddingLookup`, `Gemm`, `CausalConv1D`, `SSMDiscretize`, `SelectiveScan`, `MambaGate`, `RmsNorm` |
| 5: State-Space | Mamba2 | `EmbeddingLookup`, `Gemm`, `SSD`, `ChunkedScan`, `RmsNorm` |
| 6: Multimodal | InternVL, Phi3Vision, LLaVA, Qwen2-VL | Standard transformer ops + `PatchEmbed`, `ViTAttention`, `Im2Col`, `LayerNorm` |
| 7: Embedding | E5-Mistral, GTE-Qwen, BGE | Standard transformer ops + `LastTokenPooling`/`MeanPooling`/`CLSPooling`, `L2Normalize`, `MatryoshkaSlice` |

## Common Pitfalls

### 1. Tests pass but execution fails

**Cause:** Your decomposer unit tests verify graph structure (op count, tensor shapes) but never actually *execute* the ops. The CPU backend's match statement is missing your op.

**Fix:** Always include an end-to-end test that calls `backend.execute_micro_op()`.

### 2. Forgot to update the match statement

**Cause:** You implemented the op in `ops.rs` and added an executor method in `backend.rs`, but did not add the `MicroOpType::YourOp { .. } =>` arm to the match in `execute_micro_op`.

**Fix:** The match statement is in `crates/rullur-cpu/src/backend.rs` around line 1142. Every new op needs an arm there.

### 3. Wrong enum variant name

**Cause:** Typo or wrong variant. The `MicroOpType` enum is defined in `crates/rullur-micro-ops/src/micro_op.rs`. If you add a new variant there, make sure the decomposer uses the exact same name.

**Fix:** Use your IDE's go-to-definition or grep for the variant name across all crates.

### 4. Small-input-only tests

**Cause:** Tests use tiny dimensions (e.g., `seq_len=4`, `hidden=8`) that happen to work with naive implementations but fail at realistic sizes due to integer overflow in FLOPs calculation or shape mismatches.

**Fix:** Include at least one test with realistic dimensions (e.g., `batch_size=1, seq_len=128, hidden=4096`).

### 5. Missing weight tensors in the model wrapper

**Cause:** The decomposer works fine, but the `_model.rs` wrapper that loops over layers does not load or pass all required weight tensors.

**Fix:** Cross-reference the model's HuggingFace config with your weight struct. Every `weight` key in the safetensors file should map to a field.

## Complete Checklist

- [ ] Added variant to `ModelArchitecture` enum
- [ ] Added `ModelMetadata` constructor with correct hyperparameters
- [ ] Created `your_model.rs` decomposer with attention, MLP, and normalization methods
- [ ] Created `your_model_model.rs` with full-model layer loop
- [ ] Registered both modules in `lib.rs` with `pub mod` and `pub use`
- [ ] Listed all micro-ops the decomposer emits
- [ ] Verified all micro-ops have match arms in CPU backend
- [ ] Implemented any missing ops in `ops.rs` and `backend.rs`
- [ ] Added decomposer unit tests (graph structure)
- [ ] Added end-to-end integration test (actual execution)
- [ ] Ran `cargo test -p rullur-decomposer` with no failures
- [ ] Ran `cargo test -p rullur-cpu` with no failures

## Time Estimates

- **Architecture using only existing ops** (e.g., another LLaMA variant): 2-3 hours. Most time is spent understanding the model config and writing tests.
- **Architecture requiring 1-3 new ops** (e.g., a model with a novel attention mechanism): 5-8 hours. The new ops need implementation in at least the CPU backend plus testing.
- **Architecture requiring a new category of ops** (e.g., the first SSM model, the first vision encoder): 2-3 days. You are defining new micro-op types, implementing them, and establishing patterns for future models in that category.
