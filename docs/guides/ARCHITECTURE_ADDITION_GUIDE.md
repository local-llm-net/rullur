# Architecture Addition Guide

**Purpose:** Step-by-step guide for adding new model architectures to Rullur
**Goal:** Prevent runtime failures and ensure complete implementation
**Date:** February 2026

---

## 🎯 Overview

Adding a new architecture to Rullur involves **three distinct phases**:

1. **Decomposition** - Define how the architecture breaks down into micro-ops
2. **Backend Implementation** - Ensure all micro-ops are executable
3. **Validation** - Test end-to-end execution

**Critical Insight:** The decomposer will always succeed in building a graph, but **execution will fail** if any micro-op is not implemented in the backend.

---

## 📋 Pre-Implementation Checklist

Before starting, answer these questions:

- [ ] What operations does this architecture use? (attention variant, activation, normalization)
- [ ] Are there architecture-specific operations? (e.g., sliding window attention, MoE routing)
- [ ] What are the differences from existing architectures? (LLaMA, Mistral, etc.)
- [ ] What micro-ops will I need that might not exist?

---

## 🔧 Phase 1: Decomposition

### Step 1.1: Update Model Metadata

**File:** `crates/rullur-model-loader/src/metadata.rs`

Add any new architecture-specific fields:

```rust
pub struct ModelMetadata {
    // Existing fields...

    /// New architecture-specific field (example)
    #[serde(default)]
    pub sliding_window: Option<usize>,  // Mistral

    #[serde(default)]
    pub num_experts: Option<usize>,  // Mixtral MoE
}
```

Add factory method:

```rust
impl ModelMetadata {
    pub fn your_architecture_7b() -> Self {
        ModelMetadata {
            architecture: ModelArchitecture::YourArchitecture,
            num_layers: 32,
            hidden_size: 4096,
            // ... all required fields
        }
    }
}
```

**✅ Checkpoint:** Can you create a `ModelMetadata` instance for your architecture?

### Step 1.2: Create Decomposer

**File:** `crates/rullur-decomposer/src/your_architecture.rs`

Follow this template:

```rust
use crate::graph::GraphBuilder;
use rullur_core::{Result, TensorId};
use rullur_model_loader::ModelMetadata;
use rullur_micro_ops::{MicroOpType, BinaryOp};

pub struct YourArchitectureDecomposer {
    metadata: ModelMetadata,
}

impl YourArchitectureDecomposer {
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Decompose attention block
    pub fn decompose_attention(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        // ... weights
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        // 1. Check what micro-ops you're using here
        // 2. For each micro-op, verify it exists in MicroOpType enum
        // 3. IMPORTANT: Check backend support (see Phase 2)

        builder.add_op(
            MicroOpType::YourOperation { /* params */ },
            vec![/* inputs */],
            vec![/* outputs */],
            flops,
        )?;

        Ok(output)
    }
}
```

**⚠️ CRITICAL: Check Backend Support**

Before using ANY micro-op, verify it's implemented:

```bash
# Check CPU backend
grep -A 5 "match op.op_type" crates/rullur-cpu/src/backend.rs

# Look for your operation in the match arms
# If NOT found → you must implement it (Phase 2)
```

### Step 1.3: Add Tests

**File:** `crates/rullur-decomposer/src/your_architecture.rs`

Minimum tests required:

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_decomposer_creation() {
        let metadata = ModelMetadata::your_architecture_7b();
        let decomposer = YourArchitectureDecomposer::new(metadata);
        // Basic sanity check
    }

    #[test]
    fn test_attention_decomposition() {
        // Test that attention block decomposes without panicking
        // This will succeed even if backend doesn't support ops!
    }
}
```

**✅ Checkpoint:** Do your tests pass? `cargo test --package rullur-decomposer`

---

## 🚨 Phase 2: Backend Implementation (CRITICAL)

**This is where the Mistral bug occurred!** The decomposer worked fine, but execution failed.

### Step 2.1: Identify Required Micro-Ops

Create a list of ALL micro-ops your architecture uses:

```bash
# Search your decomposer for all MicroOpType usage
grep -r "MicroOpType::" crates/rullur-decomposer/src/your_architecture.rs
```

Example output:
```
MicroOpType::Gemm
MicroOpType::RmsNorm
MicroOpType::SlidingWindowAttention  ⚠️ NEW!
MicroOpType::ElementwiseBinary { op: BinaryOp::Add }  ⚠️ NEW!
```

### Step 2.2: Check Backend Support Matrix

**File:** `crates/rullur-cpu/src/backend.rs` (lines 311-328)

Compare your micro-ops against the match statement:

```rust
match op.op_type {
    MicroOpType::Gemm { .. } => self.execute_gemm(op, buffers),
    MicroOpType::RmsNorm { .. } => self.execute_rms_norm(op, buffers),
    MicroOpType::RoPE { .. } => self.execute_rope(op, buffers),
    MicroOpType::Swiglu => self.execute_swiglu(op, buffers),
    MicroOpType::EmbeddingLookup { .. } => self.execute_embedding_lookup(op, buffers),
    MicroOpType::FlashAttention { .. } | MicroOpType::Attention { .. } => {
        self.execute_attention(op, buffers)
    }
    MicroOpType::ElementwiseBinary { .. } => self.execute_elementwise_binary(op, buffers),
    MicroOpType::SlidingWindowAttention { .. } => {
        self.execute_sliding_window_attention(op, buffers)
    }
    _ => Err(RullurError::UnsupportedOp(...))  // ⚠️ YOUR OP WILL HIT THIS!
}
```

**✅ Create Support Matrix:**

| Micro-Op | Defined? | CPU Impl? | Action Required |
|----------|----------|-----------|-----------------|
| Gemm | ✅ | ✅ | None |
| YourNewOp | ✅ | ❌ | **MUST IMPLEMENT** |

### Step 2.3: Implement Missing Ops

For each missing op, you have **three options**:

#### Option A: Full Implementation (Best)

**Files:**
1. `crates/rullur-cpu/src/ops.rs` - Add operation logic
2. `crates/rullur-cpu/src/backend.rs` - Add execution method

Example:
```rust
// 1. In ops.rs
pub fn your_operation_f32(
    input: ArrayView2<f32>,
    // ... params
) -> Result<Array2<f32>> {
    // Implement the operation
    Ok(output)
}

// 2. In backend.rs
fn execute_your_operation(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
    if let MicroOpType::YourOperation { param1, param2 } = op.op_type {
        let input_id = buffers[&op.inputs[0]];
        let output_id = buffers[&op.outputs[0]];

        let input = self.get_tensor_f32(input_id)?;
        let output = ops::your_operation_f32(input.view(), param1, param2)?;
        self.set_tensor_f32(output_id, output)?;

        Ok(())
    } else {
        Err(RullurError::Backend("Expected YourOperation".to_string()))
    }
}

// 3. Update match statement
match op.op_type {
    // ... existing ops
    MicroOpType::YourOperation { .. } => self.execute_your_operation(op, buffers),
    _ => Err(RullurError::UnsupportedOp(...))
}
```

#### Option B: Fallback Implementation (Quick)

Map to an existing similar operation:

```rust
fn execute_your_operation(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
    eprintln!("Warning: Using fallback for YourOperation (not optimized)");

    // Use existing operation that's similar
    self.execute_similar_operation(op, buffers)
}
```

**Example:** `SlidingWindowAttention` → `FlashAttention`

#### Option C: Throw Clear Error (Temporary)

If implementation is complex and needs time:

```rust
fn execute_your_operation(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
    Err(RullurError::UnsupportedOp(
        "YourOperation is not yet implemented. \
         Track progress at: github.com/local-llm-net/rullur/issues/123".to_string()
    ))
}
```

### Step 2.4: Add Backend Tests

**File:** `crates/rullur-cpu/src/ops.rs` (in tests module)

```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_your_operation() {
        let input = Array2::from_shape_vec((2, 4), vec![
            1.0, 2.0, 3.0, 4.0,
            5.0, 6.0, 7.0, 8.0,
        ]).unwrap();

        let result = your_operation_f32(input.view(), /* params */).unwrap();

        // Verify output shape and values
        assert_eq!(result.dim(), (2, 4));
    }
}
```

**✅ Checkpoint:** Do backend tests pass? `cargo test --package rullur-cpu`

---

## ✅ Phase 3: Validation

### Step 3.1: End-to-End Test

**File:** `crates/rullur-decomposer/tests/integration_test.rs` (create if needed)

```rust
#[test]
fn test_your_architecture_execution() {
    use rullur_cpu::CpuBackend;
    use rullur_decomposer::{YourArchitectureModel, GraphBuilder};
    use rullur_model_loader::ModelMetadata;
    use rullur_core::Backend;

    // 1. Create model
    let metadata = ModelMetadata::your_architecture_7b();
    let model = YourArchitectureModel::new(metadata);

    // 2. Build graph
    let mut builder = GraphBuilder::new();
    let weights = model.allocate_weights(&mut builder);

    let token_ids_shape = TensorShape::new(vec![1, 4], DataType::F32);
    let token_ids = builder.alloc_tensor(token_ids_shape);

    let logits = model.decompose_model(
        &mut builder,
        token_ids,
        &weights,
        batch_size: 1,
        seq_len: 4,
    ).unwrap();

    let graph = builder.build().unwrap();

    // 3. Execute on backend (THIS IS WHERE IT WOULD FAIL!)
    let backend = CpuBackend::new();

    // Allocate buffers
    let mut buffer_map = BufferMap::new();
    for (tensor_id, shape) in graph.get_all_tensors() {
        let buffer_id = backend.allocate_buffer(&shape).unwrap();
        buffer_map.insert(tensor_id, buffer_id);
    }

    // Execute all ops
    for op in graph.ops {
        // ⚠️ If any op is not implemented, this will fail
        backend.execute_micro_op(&op, &buffer_map)
            .expect("Execution should succeed");
    }

    // If we reach here, all ops are implemented!
}
```

**✅ Checkpoint:** Does end-to-end test pass?

### Step 3.2: Runtime Verification Tool

Create a simple verification script:

```rust
// tools/verify_backend_support.rs
fn verify_architecture_support(
    metadata: ModelMetadata,
    backend: &dyn Backend,
) -> Result<Vec<String>> {
    let model = YourArchitectureModel::new(metadata);
    let mut builder = GraphBuilder::new();
    let weights = model.allocate_weights(&mut builder);

    // Build minimal graph
    let graph = /* ... */;

    // Check each op
    let mut unsupported = Vec::new();
    for op in &graph.ops {
        if !backend_supports_op(backend, &op.op_type) {
            unsupported.push(format!("{:?}", op.op_type));
        }
    }

    Ok(unsupported)
}
```

---

## 📊 Complete Checklist

Before declaring an architecture "complete", verify:

### Decomposition
- [ ] Metadata includes all architecture-specific fields
- [ ] Decomposer handles all layer types
- [ ] Weight allocation is correct
- [ ] All micro-ops used are documented
- [ ] Decomposer tests pass

### Backend Implementation
- [ ] Created support matrix (all micro-ops listed)
- [ ] All micro-ops have CPU implementation (or fallback)
- [ ] Backend match statement updated
- [ ] Operation tests pass
- [ ] No `UnsupportedOp` errors possible

### Integration
- [ ] End-to-end test passes (decompose + execute)
- [ ] Model loads correctly
- [ ] Inference produces valid output
- [ ] Performance benchmarks run
- [ ] Documentation complete

### Documentation
- [ ] Architecture overview written
- [ ] Differences from similar architectures documented
- [ ] Known limitations listed
- [ ] Example usage provided

---

## 🎓 Common Pitfalls

### 1. "Tests pass but execution fails"

**Symptom:** Decomposer tests pass, but runtime crashes with `UnsupportedOp`

**Cause:** Decomposer tests only verify graph building, not execution

**Fix:** Always add end-to-end test that executes on a backend

### 2. "Forgot to update match statement"

**Symptom:** Implemented operation but still get `UnsupportedOp`

**Cause:** Implemented `execute_your_op()` but didn't add it to `match op.op_type`

**Fix:** Always update the match statement in `backend.rs`

### 3. "Operation works for small inputs, fails for large"

**Symptom:** Tests pass with tiny tensors but real models crash

**Cause:** Shape mismatches or memory issues not caught in unit tests

**Fix:** Add tests with realistic sizes (e.g., batch=1, seq=2048)

### 4. "Used wrong micro-op variant"

**Symptom:** Compilation error or runtime panic

**Cause:** Used `MicroOpType::Add` instead of `MicroOpType::ElementwiseBinary { op: BinaryOp::Add }`

**Fix:** Always check the actual enum definition in `micro_op.rs`

---

## 📚 Architecture Examples

### Minimal Example: LLaMA-style Architecture

**What you need:**
- Gemm (Q/K/V projections, MLP)
- RmsNorm (pre-normalization)
- RoPE (positional encoding)
- Swiglu (activation)
- Attention (or FlashAttention)
- ElementwiseBinary::Add (residuals)

**All implemented:** ✅ Can add immediately

### Complex Example: Mistral

**Additional needs:**
- SlidingWindowAttention (architecture-specific)
- GQA support (different KV head count)

**Status:**
- SlidingWindowAttention: Fallback implemented ⚠️
- GQA: Supported via metadata ✅

### Advanced Example: Mixtral (MoE)

**Additional needs:**
- MoE routing operation
- Expert selection
- Load balancing loss

**Status:** ✅ COMPLETE (Phase 4)

### Phase 4-7 Architecture Patterns

#### MoE Pattern (Dbrx - Phase 4)
- MoeRouting: Top-k expert selection
- ConditionalExpertCompute: Per-expert compute
- MoeCombine: Weighted expert combination
- **Status:** ✅ COMPLETE

#### State-Space Pattern (Mamba/Mamba2 - Phase 5)
- CausalConv1D: Causal convolution
- SSMDiscretize: State discretization
- SelectiveScan: Selective state-space scan
- SSD/ChunkedScan: Chunked parallel scan
- **Status:** ✅ COMPLETE

#### Multimodal Pattern (InternVL/Phi3Vision - Phase 6)
- PatchEmbed: Image to patches
- VisionEncoder: ViT-style encoder (bidirectional attention)
- Projection: Vision→Language projection
- **Status:** ✅ COMPLETE

#### Embedding Pattern (E5Mistral/GteQwen/Bge - Phase 7)
- LastTokenPooling/MeanPooling/CLSPooling: Sequence pooling
- L2Normalize: Unit vector normalization
- Note: Bge uses bidirectional attention (causal=false)
- **Status:** ✅ COMPLETE

---

## 🔍 Quick Reference: Where to Look

| Question | File | What to Check |
|----------|------|---------------|
| What micro-ops exist? | `crates/rullur-micro-ops/src/micro_op.rs` | `MicroOpType` enum |
| What's implemented in CPU? | `crates/rullur-cpu/src/backend.rs` | Lines 311-328 (match statement) |
| How to implement an op? | `crates/rullur-cpu/src/ops.rs` | Existing implementations |
| How did LLaMA do it? | `crates/rullur-decomposer/src/llama.rs` | Reference implementation |
| How did Mistral do it? | `crates/rullur-decomposer/src/mistral.rs` | Recent example |

---

## 🚀 Step-by-Step Example: Adding Mixtral

Let's walk through adding Mixtral (Mixture of Experts):

### Step 1: Identify New Operations
```
Mixtral = Mistral + MoE
New ops needed:
1. MoeRouting (select top-k experts)
2. MoeGemm (sparse expert GEMM)
```

### Step 2: Check Backend Support
```bash
grep "MoeRouting" crates/rullur-cpu/src/backend.rs
# Result: Not found ❌
```

### Step 3: Define Micro-Op
```rust
// In crates/rullur-micro-ops/src/micro_op.rs
pub enum MicroOpType {
    // ... existing ops

    /// Mixture of Experts Routing
    MoeRouting {
        num_experts: usize,
        top_k: usize,
    },
}
```

### Step 4: Implement in Backend
```rust
// In crates/rullur-cpu/src/ops.rs
pub fn moe_routing_f32(
    hidden_states: ArrayView2<f32>,
    router_weights: ArrayView2<f32>,
    top_k: usize,
) -> Result<(Array2<usize>, Array2<f32>)> {
    // Compute router logits
    // Select top-k experts
    // Return expert indices and weights
}

// In crates/rullur-cpu/src/backend.rs
fn execute_moe_routing(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
    // Implementation
}

// Update match statement
match op.op_type {
    // ... existing
    MicroOpType::MoeRouting { .. } => self.execute_moe_routing(op, buffers),
}
```

### Step 5: Test End-to-End
```rust
#[test]
fn test_mixtral_execution() {
    // Create Mixtral model
    // Execute on CPU backend
    // Verify no UnsupportedOp errors
}
```

---

## ✅ Final Verification Script

Run this before committing:

```bash
#!/bin/bash

echo "=== Architecture Addition Verification ==="

# 1. Decomposer tests
echo "1. Testing decomposer..."
cargo test --package rullur-decomposer your_architecture || exit 1

# 2. Backend tests
echo "2. Testing backend ops..."
cargo test --package rullur-cpu your_operation || exit 1

# 3. Check for UnsupportedOp possibility
echo "3. Checking for unsupported ops..."
ops=$(grep -r "MicroOpType::" crates/rullur-decomposer/src/your_architecture.rs | \
      sed 's/.*MicroOpType:://' | sed 's/[{ ].*//' | sort -u)

echo "Ops used by your architecture:"
echo "$ops"

echo ""
echo "Checking backend support..."
for op in $ops; do
    if grep -q "MicroOpType::$op" crates/rullur-cpu/src/backend.rs; then
        echo "  ✅ $op - implemented"
    else
        echo "  ❌ $op - NOT IMPLEMENTED (will cause runtime failure!)"
        exit 1
    fi
done

echo ""
echo "✅ All checks passed! Architecture is ready."
```

---

## 📖 Summary

**Golden Rule:** If a micro-op appears in your decomposer, it **must** appear in the backend's match statement.

**Remember:**
1. Decomposition success ≠ Execution success
2. Always check backend support before using a micro-op
3. Write end-to-end tests that actually execute
4. Document fallbacks and limitations

**The Mistral Bug:**
- Decomposer used `SlidingWindowAttention`
- Backend didn't implement it
- Tests passed (they only tested decomposition)
- Would have failed at runtime

**Never again!** Follow this guide and verify backend support at every step.

---

**Last Updated:** January 2025
**Maintainer:** Rullur Core Team
**Questions?** See `MICRO_OP_IMPLEMENTATION_GAP.md` for current support matrix
