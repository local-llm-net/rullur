# Rullur Development Tools

This directory contains scripts and tools for Rullur development.

---

## 🔍 verify_backend_support.sh

**Purpose:** Verify that all micro-ops used by an architecture are implemented in the backend.

**Usage:**
```bash
./tools/verify_backend_support.sh <architecture_file>
```

**Examples:**
```bash
# Check Mistral architecture
./tools/verify_backend_support.sh crates/rullur-decomposer/src/mistral.rs

# Check LLaMA architecture
./tools/verify_backend_support.sh crates/rullur-decomposer/src/llama.rs

# Check your new architecture
./tools/verify_backend_support.sh crates/rullur-decomposer/src/your_architecture.rs
```

**Output:**
```
================================================
  Backend Support Verification
================================================

Architecture file: crates/rullur-decomposer/src/mistral.rs
Backend file:      crates/rullur-cpu/src/backend.rs

Extracting micro-ops used by architecture...
Found 6 unique micro-ops

Checking backend support:

  ✅ ElementwiseBinary
  ✅ Gemm
  ✅ RmsNorm
  ✅ RoPE
  ✅ SlidingWindowAttention
  ✅ Swiglu

================================================
  Results
================================================

Supported:     6 / 6
Unsupported:   0 / 6

✅ All operations are supported!
```

**When to use:**
- Before committing a new architecture
- After implementing new micro-ops
- When debugging runtime `UnsupportedOp` errors
- As part of CI/CD pipeline

**Exit codes:**
- `0` - All operations supported
- `1` - Unsupported operations found (will cause runtime failures)

---

## 🛠️ Adding More Tools

Future tools to add:
- `benchmark_architecture.sh` - Performance testing
- `generate_micro_op_graph.py` - Visualize decomposition
- `check_weight_shapes.sh` - Verify tensor shapes
- `profile_inference.sh` - Memory and compute profiling

---

## 📚 Related Documentation

- `../ARCHITECTURE_ADDITION_GUIDE.md` - Complete guide for adding architectures
- `../MICRO_OP_IMPLEMENTATION_GAP.md` - Current support matrix
- `../CRITICAL_OPS_IMPLEMENTATION.md` - Example implementation

---

**Last Updated:** January 2025
