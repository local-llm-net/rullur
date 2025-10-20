# Rullur Documentation Index

**Last Updated:** January 2025

This document provides an overview of all documentation and guides you to the right resources.

---

## 📚 Architecture Implementation

### For Developers Adding New Architectures

**Start here:** Choose based on your experience level

| If you are... | Read this | Time |
|---------------|-----------|------|
| 🆕 Adding your first architecture | [ARCHITECTURE_ADDITION_GUIDE.md](ARCHITECTURE_ADDITION_GUIDE.md) | 20 min |
| ⚡ Experienced, need quick reference | [ARCHITECTURE_QUICK_REFERENCE.md](ARCHITECTURE_QUICK_REFERENCE.md) | 5 min |
| 🔧 Implementing a new micro-op | [ARCHITECTURE_ADDITION_GUIDE.md](ARCHITECTURE_ADDITION_GUIDE.md) - Phase 2 | 10 min |
| 🐛 Debugging runtime failures | [MICRO_OP_IMPLEMENTATION_GAP.md](MICRO_OP_IMPLEMENTATION_GAP.md) | 5 min |

### Verification Tool

**Before committing any new architecture:**
```bash
./tools/verify_backend_support.sh crates/rullur-decomposer/src/your_architecture.rs
```

See [tools/README.md](tools/README.md) for usage.

---

## 📖 Complete Guides

### 1. [ARCHITECTURE_ADDITION_GUIDE.md](ARCHITECTURE_ADDITION_GUIDE.md)
**Complete step-by-step guide for adding new model architectures**

**Covers:**
- Pre-implementation checklist
- Phase 1: Decomposition (metadata, decomposer, tests)
- Phase 2: Backend implementation (critical!)
- Phase 3: Validation (end-to-end testing)
- Common pitfalls and how to avoid them
- Detailed examples (LLaMA, Mistral, Mixtral)

**When to read:**
- Adding your first architecture
- Need to implement a new micro-op
- Want to understand the full architecture lifecycle

**Length:** ~15 pages, 20 min read

---

### 2. [ARCHITECTURE_QUICK_REFERENCE.md](ARCHITECTURE_QUICK_REFERENCE.md)
**5-minute quick reference card**

**Covers:**
- Condensed checklist
- Quick commands
- Common mistakes table
- Time estimates
- Success criteria

**When to read:**
- You've added architectures before
- Need a reminder of the steps
- Quick lookup during development

**Length:** 2 pages, 5 min read

---

### 3. [MICRO_OP_IMPLEMENTATION_GAP.md](MICRO_OP_IMPLEMENTATION_GAP.md)
**Current micro-op support matrix and implementation status**

**Covers:**
- Complete matrix: which ops are implemented in which backends
- Known gaps (GemmInt4, GemmInt8, etc.)
- Impact analysis
- Implementation roadmap
- Recent updates (ElementwiseBinary, SlidingWindowAttention)

**When to read:**
- Checking which ops are available
- Planning a new architecture
- Debugging `UnsupportedOp` errors

**Length:** 8 pages, browseable

---

## 🎓 Examples & Case Studies

### 1. [MISTRAL_ARCHITECTURE_COMPLETE.md](MISTRAL_ARCHITECTURE_COMPLETE.md)
**Complete Mistral 7B implementation example**

**Covers:**
- Mistral vs LLaMA differences
- Sliding window attention concept
- GQA implementation
- Performance characteristics
- Full code examples

**When to read:**
- Adding a Mistral-like architecture
- Need a real-world example
- Want to understand sliding window attention

**Length:** 10 pages

---

### 2. [CRITICAL_OPS_IMPLEMENTATION.md](CRITICAL_OPS_IMPLEMENTATION.md)
**Case study: How we fixed the micro-op gap**

**Covers:**
- Problem: ops defined but not implemented
- Solution: ElementwiseBinary and SlidingWindowAttention
- Full implementation code
- Test results
- Before/after comparison

**When to read:**
- Need to implement a new micro-op
- Want to see real implementation example
- Debugging similar issues

**Length:** 6 pages

---

## 🛠️ Tools

### [tools/verify_backend_support.sh](tools/verify_backend_support.sh)
**Automated verification of backend support**

**Usage:**
```bash
./tools/verify_backend_support.sh crates/rullur-decomposer/src/your_arch.rs
```

**Output:**
- ✅ Lists all supported ops
- ❌ Lists unsupported ops (will cause runtime failures)
- Exit code 0 = safe, exit code 1 = missing implementations

**When to use:**
- Before every commit
- After implementing new ops
- Debugging runtime errors
- As part of CI/CD

See [tools/README.md](tools/README.md) for details.

---

## 🚀 Quick Start Guide

**Adding a new architecture? Follow this workflow:**

1. **Plan** (5 min)
   - Read [ARCHITECTURE_QUICK_REFERENCE.md](ARCHITECTURE_QUICK_REFERENCE.md)
   - List operations your architecture needs

2. **Implement** (1-3 hours)
   - Add metadata
   - Create decomposer
   - Write tests

3. **Verify** (5 min)
   ```bash
   ./tools/verify_backend_support.sh crates/rullur-decomposer/src/your_arch.rs
   ```

4. **Implement Missing Ops** (if needed, 1-3 hours per op)
   - Follow [ARCHITECTURE_ADDITION_GUIDE.md](ARCHITECTURE_ADDITION_GUIDE.md) Phase 2
   - Add operation logic
   - Update backend match statement

5. **Test** (10 min)
   ```bash
   cargo test --package rullur-decomposer your_arch
   cargo test --package rullur-cpu
   ```

6. **Document** (15 min)
   - Create `YOUR_ARCHITECTURE_COMPLETE.md`
   - Update this index if needed

---

## 📊 Current Architecture Support

| Architecture | Status | Decomposer | CPU Backend | Docs |
|--------------|--------|------------|-------------|------|
| **LLaMA-2** | ✅ Complete | ✅ | ✅ | Basic |
| **Mistral** | ✅ Complete | ✅ | ✅ (fallback) | [MISTRAL_ARCHITECTURE_COMPLETE.md](MISTRAL_ARCHITECTURE_COMPLETE.md) |
| **Mixtral** | ❌ Not started | ❌ | ❌ | - |

**Backend Support Matrix:** See [MICRO_OP_IMPLEMENTATION_GAP.md](MICRO_OP_IMPLEMENTATION_GAP.md)

---

## 🎯 Common Tasks

| I want to... | Read this | Use this tool |
|--------------|-----------|---------------|
| Add a new architecture | [ARCHITECTURE_ADDITION_GUIDE.md](ARCHITECTURE_ADDITION_GUIDE.md) | `verify_backend_support.sh` |
| Check backend support | [MICRO_OP_IMPLEMENTATION_GAP.md](MICRO_OP_IMPLEMENTATION_GAP.md) | `verify_backend_support.sh` |
| Implement a micro-op | [ARCHITECTURE_ADDITION_GUIDE.md](ARCHITECTURE_ADDITION_GUIDE.md) Phase 2 | - |
| See a working example | [MISTRAL_ARCHITECTURE_COMPLETE.md](MISTRAL_ARCHITECTURE_COMPLETE.md) | - |
| Debug runtime errors | [ARCHITECTURE_QUICK_REFERENCE.md](ARCHITECTURE_QUICK_REFERENCE.md) | `verify_backend_support.sh` |
| Quick reference | [ARCHITECTURE_QUICK_REFERENCE.md](ARCHITECTURE_QUICK_REFERENCE.md) | - |

---

## 🐛 Troubleshooting

### "UnsupportedOp error at runtime"
1. Run `./tools/verify_backend_support.sh crates/rullur-decomposer/src/your_arch.rs`
2. Implement missing ops (see [ARCHITECTURE_ADDITION_GUIDE.md](ARCHITECTURE_ADDITION_GUIDE.md) Phase 2)
3. Re-verify

### "Tests pass but execution fails"
- Your decomposer tests only verify graph building, not execution
- Run verification script to check backend support
- Add end-to-end test that actually executes

### "Which micro-ops are available?"
- Check `crates/rullur-cpu/src/backend.rs` lines 311-328
- Or run verification script on an existing architecture to see examples

### "How do I implement operation X?"
- See [CRITICAL_OPS_IMPLEMENTATION.md](CRITICAL_OPS_IMPLEMENTATION.md) for examples
- Follow [ARCHITECTURE_ADDITION_GUIDE.md](ARCHITECTURE_ADDITION_GUIDE.md) Phase 2

---

## 📈 Documentation Roadmap

**Completed:**
- ✅ Architecture addition guide
- ✅ Quick reference card
- ✅ Backend verification tool
- ✅ Mistral case study
- ✅ Micro-op gap analysis

**Planned:**
- [ ] Performance optimization guide
- [ ] CUDA backend implementation guide
- [ ] Quantization guide
- [ ] Kernel fusion guide
- [ ] Video tutorials

---

## 🤝 Contributing

When adding documentation:

1. Update this index
2. Follow the same format (clear headings, examples, when to read)
3. Add to the appropriate section
4. Include code examples where relevant
5. Link to related docs

---

## 📞 Getting Help

**Found an issue with the docs?**
- Open an issue with label `documentation`
- Include: which doc, what's unclear, suggested improvement

**Have a question?**
- Check troubleshooting section above
- Search existing issues
- Create new issue with `question` label

---

**Last Updated:** January 2025
**Maintainers:** Rullur Core Team
