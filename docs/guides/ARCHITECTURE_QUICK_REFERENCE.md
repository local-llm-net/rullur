# Architecture Addition - Quick Reference Card

**5-Minute Guide:** Add a new architecture without runtime failures

**32 architectures currently implemented across 7 phases**

---

## Architecture Types Supported

| Phase | Category | Models | Key Ops |
|-------|----------|--------|---------|
| 1-3 | Standard Transformers | Llama, Mistral, Mixtral, Phi, Gemma, Qwen, DeepSeek, CommandR, Falcon, Bloom, GptNeoX, Yi, CodeLlama, LLaVA, Qwen2VL, Llama3, Aquila, Baichuan, InternLM, StableLM, GptJ, Mpt, StarCoder, ChatGLM | Gemm, FlashAttention, RoPE, RmsNorm, Swiglu |
| 4 | MoE | Dbrx | MoeRouting, ConditionalExpertCompute, MoeCombine |
| 5 | State-Space | Mamba, Mamba2 | SelectiveScan, SSMDiscretize, CausalConv1D, SSD, ChunkedScan |
| 6 | Multimodal | InternVL, Phi3Vision | PatchEmbed, VisionEncoder, FlashAttention |
| 7 | Embedding | E5Mistral, GteQwen, Bge | LastTokenPooling, MeanPooling, CLSPooling, L2Normalize |

---

## ⚡ Before You Start

```bash
# Check existing architectures for examples
ls crates/rullur-decomposer/src/
# → llama.rs, mistral.rs (use as templates)

# Verify backend support tool works
./tools/verify_backend_support.sh crates/rullur-decomposer/src/mistral.rs
```

---

## ✅ Checklist (Don't Skip!)

### 1. Decomposition (30 min)
- [ ] Add metadata fields (`crates/rullur-model-loader/src/metadata.rs`)
- [ ] Create decomposer (`crates/rullur-decomposer/src/your_arch.rs`)
- [ ] Add 2-3 basic tests
- [ ] Run: `cargo test --package rullur-decomposer`

### 2. Backend Verification (5 min) ⚠️ **CRITICAL**
- [ ] List all micro-ops your decomposer uses
- [ ] Run: `./tools/verify_backend_support.sh crates/rullur-decomposer/src/your_arch.rs`
- [ ] If **ANY** ops are unsupported → Go to step 3
- [ ] If **ALL** ops are supported → Skip to step 4

### 3. Implement Missing Ops (1-3 hours per op)
- [ ] Add operation in `crates/rullur-cpu/src/ops.rs`
- [ ] Add executor in `crates/rullur-cpu/src/backend.rs`
- [ ] Update match statement in `execute_micro_op()`
- [ ] Add tests in `ops.rs`
- [ ] Run: `cargo test --package rullur-cpu`

### 4. Validation (10 min)
- [ ] Re-run: `./tools/verify_backend_support.sh` (must be 100% supported)
- [ ] Run full test suite: `cargo test`
- [ ] Write example/doc

---

## 🚨 Common Mistakes

| Mistake | Symptom | Fix |
|---------|---------|-----|
| Forgot to verify backend | Tests pass, runtime crashes | Run `verify_backend_support.sh` |
| Implemented op but didn't update match | Still get `UnsupportedOp` | Add to `backend.rs:execute_micro_op()` |
| Only tested decomposition | Graph builds but execution fails | Add end-to-end test |
| Wrong enum variant | Compilation error | Check `micro_op.rs` for exact syntax |

---

## 📋 File Checklist

When adding an architecture, you'll typically modify:

**Must Modify:**
- [ ] `crates/rullur-model-loader/src/metadata.rs` - Add config
- [ ] `crates/rullur-decomposer/src/lib.rs` - Export new module
- [ ] `crates/rullur-decomposer/src/your_arch.rs` - **Create** decomposer

**Might Modify (if new ops needed):**
- [ ] `crates/rullur-micro-ops/src/micro_op.rs` - Add new MicroOpType variant
- [ ] `crates/rullur-cpu/src/ops.rs` - Implement operation
- [ ] `crates/rullur-cpu/src/backend.rs` - Add executor + match arm

**Should Create:**
- [ ] `YOUR_ARCHITECTURE_COMPLETE.md` - Document what you built

---

## 🔍 Quick Commands

```bash
# 1. Check what micro-ops exist
grep "pub enum MicroOpType" crates/rullur-micro-ops/src/micro_op.rs -A 100

# 2. Check what's implemented in CPU backend
grep "match op.op_type" crates/rullur-cpu/src/backend.rs -A 30

# 3. Verify your architecture
./tools/verify_backend_support.sh crates/rullur-decomposer/src/your_arch.rs

# 4. Test everything
cargo test --package rullur-decomposer your_arch
cargo test --package rullur-cpu

# 5. Check for UnsupportedOp errors
cargo test 2>&1 | grep -i "unsupported"
```

---

## 🎯 Example: Minimum Working Architecture

```rust
// crates/rullur-decomposer/src/simple_arch.rs
use crate::graph::GraphBuilder;
use rullur_core::{Result, TensorId};
use rullur_model_loader::ModelMetadata;
use rullur_micro_ops::MicroOpType;

pub struct SimpleArchDecomposer {
    metadata: ModelMetadata,
}

impl SimpleArchDecomposer {
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    pub fn decompose_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weight: TensorId,
        batch_size: usize,
    ) -> Result<TensorId> {
        // Always use EXISTING ops when possible!
        let output_shape = /* ... */;
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::Gemm {  // ✅ Already implemented
                trans_a: false,
                trans_b: false,
                m: batch_size,
                n: self.metadata.hidden_size,
                k: self.metadata.hidden_size,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, weight],
            vec![output],
            flops,
        )?;

        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_basic() {
        let metadata = ModelMetadata { /* ... */ };
        let decomposer = SimpleArchDecomposer::new(metadata);
        // Test passes = decomposition works
    }
}
```

**Verify:**
```bash
./tools/verify_backend_support.sh crates/rullur-decomposer/src/simple_arch.rs
# Should show: ✅ Gemm (already implemented)
```

---

## 🎓 Learning Path

1. **First time?** Read `ARCHITECTURE_ADDITION_GUIDE.md` (full guide)
2. **Know the basics?** Use this quick reference
3. **Found a bug?** Check `MICRO_OP_IMPLEMENTATION_GAP.md`
4. **Need an example?** See `CRITICAL_OPS_IMPLEMENTATION.md`

---

## 📞 Quick Help

**Q: Tests pass but execution fails?**
→ Run `./tools/verify_backend_support.sh` on your architecture file

**Q: How do I implement a new micro-op?**
→ See `ARCHITECTURE_ADDITION_GUIDE.md` Phase 2, Step 2.3

**Q: What micro-ops are already available?**
→ Check `crates/rullur-cpu/src/backend.rs` lines 311-328

**Q: Can I use a fallback implementation?**
→ Yes! See how `SlidingWindowAttention` falls back to `FlashAttention`

---

## ⏱️ Time Estimates

| Task | Time (First Time) | Time (Experienced) |
|------|-------------------|-------------------|
| Add metadata | 10 min | 5 min |
| Write decomposer | 1-2 hours | 30 min |
| Verify backend support | 5 min | 2 min |
| Implement 1 new micro-op | 2-3 hours | 1 hour |
| Add tests | 30 min | 15 min |
| **Total (no new ops)** | **2-3 hours** | **1 hour** |
| **Total (with new ops)** | **5-8 hours** | **2-3 hours** |

---

## ✅ Success Criteria

Your architecture is complete when:

1. ✅ `./tools/verify_backend_support.sh` shows 100% supported
2. ✅ `cargo test --package rullur-decomposer` passes
3. ✅ `cargo test --package rullur-cpu` passes (if you added ops)
4. ✅ No `UnsupportedOp` errors anywhere
5. ✅ Documentation written

---

**Remember:** If an op is in your decomposer, it MUST be in the backend!

**Tool:** `./tools/verify_backend_support.sh` - Run it early, run it often!

---

**Last Updated:** February 2026
