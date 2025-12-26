# Rullur Implementation - Quick Start Guide

**For developers starting work on the .rullur format**

## 🎯 What We're Building

A new `.rullur` model weight format that loads **25x faster** than SafeTensors through zero-copy deserialization and memory-mapped access.

## 📋 Prerequisites

```bash
# Ensure you have Rust 1.70+
rustc --version

# Clone and build current Rullur
git clone <repo>
cd rullur
cargo build --workspace
cargo test --workspace

# All tests should pass (84 tests currently)
```

## 🚀 Week 1: Getting Started

### Day 1-2: Setup & RKYV Structures

**1. Create the crate:**
```bash
mkdir -p crates/rullur-format/src/converters
cd crates/rullur-format
```

**2. Create Cargo.toml:**
```toml
[package]
name = "rullur-format"
version.workspace = true
edition.workspace = true

[dependencies]
rkyv = { version = "0.7", features = ["validation"] }
memmap2 = "0.9"
xxhash-rust = { version = "0.8", features = ["xxh3"] }
byteorder = "1.5"
rullur-core = { path = "../rullur-core" }
rullur-model-loader = { path = "../rullur-model-loader" }
thiserror = { workspace = true }
```

**3. Update workspace root Cargo.toml:**
```toml
[workspace]
members = [
    # ... existing members
    "crates/rullur-format",
]
```

**4. Create src/lib.rs:**
```rust
//! Rullur Format - Ultra-fast model weight format

pub mod format;
pub mod writer;
pub mod reader;
pub mod mmap_reader;
pub mod converters;

pub use format::*;
pub use writer::RullurWriter;
pub use reader::RullurReader;
pub use mmap_reader::MmapRullurReader;
```

**5. Implement format.rs (see NEXT_TASKS.md Task 1.2)**

**Expected outcome:** Crate compiles, RKYV structures defined

---

### Day 3-4: RullurWriter

**6. Implement writer.rs:**
```rust
use std::fs::File;
use std::io::{Write, Seek};
use crate::format::*;

pub struct RullurWriter {
    file: File,
    metadata: Option<RullurMetadata>,
    tensors: Vec<TensorMetadata>,
    current_offset: u64,
}

impl RullurWriter {
    pub fn new<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::create(path)?;
        Ok(Self {
            file,
            metadata: None,
            tensors: Vec::new(),
            current_offset: 0,
        })
    }

    pub fn add_tensor(&mut self, name: &str, data: &[u8], ...) -> Result<()> {
        // 1. Calculate alignment padding
        // 2. Write tensor data
        // 3. Store metadata
        // 4. Update offset
    }

    pub fn finalize(self) -> Result<()> {
        // 1. Write magic header
        // 2. Serialize metadata with RKYV
        // 3. Write tensor index
        // 4. Calculate SHA256 checksum
        // 5. Write checksum
    }
}
```

**7. Test with example:**
```rust
// examples/create_rullur.rs
let mut writer = RullurWriter::new("test.rullur")?;
writer.set_metadata(metadata)?;
writer.add_tensor("test", &data, &[10, 10], DataType::F32)?;
writer.finalize()?;
```

**Expected outcome:** Can create valid .rullur files

---

### Day 5-7: MmapRullurReader

**8. Implement mmap_reader.rs:**
```rust
use memmap2::Mmap;
use rkyv::archived_root;

pub struct MmapRullurReader {
    mmap: Mmap,
}

impl MmapRullurReader {
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };

        // Validate magic header
        // Validate RKYV archive

        Ok(Self { mmap })
    }

    pub fn get_tensor(&self, name: &str) -> Result<TensorView> {
        // 1. Hash the name
        // 2. Lookup in index
        // 3. Return zero-copy view
    }
}
```

**9. Benchmark:**
```rust
// benches/loading_benchmark.rs
use criterion::{black_box, criterion_group, criterion_main, Criterion};

fn benchmark_loading(c: &mut Criterion) {
    c.bench_function("rullur_mmap_load", |b| {
        b.iter(|| {
            let reader = MmapRullurReader::open("test.rullur").unwrap();
            black_box(reader);
        });
    });
}
```

**Expected outcome:** Loading in <100ms

---

## 📚 Key Resources

### Documentation to Read
1. **RULLUR_FORMAT_SPEC.md** - Complete format specification
2. **RULLUR_IMPLEMENTATION_PLAN.md** - Detailed 4-week plan
3. **NEXT_TASKS.md** - Task breakdown
4. **RKYV Book:** https://rkyv.org/

### Code Examples
- SafeTensors implementation: For reference on binary formats
- `rullur-model-loader`: Integration point
- Examples in `examples/`: Usage patterns

### Testing Strategy
```rust
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_roundtrip() {
        // Write .rullur
        let mut writer = RullurWriter::new("test.rullur").unwrap();
        writer.add_tensor(...).unwrap();
        writer.finalize().unwrap();

        // Read back
        let reader = MmapRullurReader::open("test.rullur").unwrap();
        let tensor = reader.get_tensor("test").unwrap();

        // Verify
        assert_eq!(tensor.shape(), &[10, 10]);
    }
}
```

---

## 🐛 Common Issues

### Issue 1: RKYV Alignment Errors
```
Error: misaligned pointer dereference
```
**Fix:** Ensure tensors are aligned to 64-byte boundaries:
```rust
let padding = (64 - (offset % 64)) % 64;
offset += padding;
```

### Issue 2: Memory Map Failed
```
Error: memory map failed
```
**Fix:** File must exist and have correct permissions:
```rust
let file = File::open(path)?;
assert!(file.metadata()?.len() > 0);
```

### Issue 3: Validation Failed
```
Error: archive validation failed
```
**Fix:** Check magic bytes and version:
```rust
assert_eq!(&mmap[0..8], MAGIC);
```

---

## ✅ Checkpoints

### Week 1 Checkpoint
- [ ] `rullur-format` crate created
- [ ] RKYV structures compile
- [ ] RullurWriter can create files
- [ ] MmapRullurReader can read files
- [ ] Roundtrip test passes
- [ ] Load benchmark <100ms

**If all checked:** Ready for Week 2 (SafeTensors converter)

---

## 🤝 Getting Help

### Before Asking
1. Check the planning docs
2. Search for similar issues
3. Try debugging with `RUST_LOG=debug`

### Where to Ask
- GitHub Issues for bugs
- Discussions for questions
- Code review for feedback

### What to Include
- Code snippet
- Error message
- What you tried
- Rust version

---

## 🎯 Success Criteria

Your implementation is ready when:
1. ✅ All tests pass
2. ✅ No compiler warnings
3. ✅ Benchmark shows <100ms load
4. ✅ Code reviewed and approved
5. ✅ Documentation complete

---

## 📈 Performance Targets

| Metric | Target | How to Measure |
|--------|--------|----------------|
| Load time | <100ms | `cargo bench` |
| Memory usage | 1x file size | `ps aux` or Valgrind |
| File size | <+5% | Compare with SafeTensors |

**Run benchmarks:**
```bash
cargo bench --bench loading_benchmark
```

---

## 🚀 Next Steps After Week 1

Once Week 1 is complete:
1. **Week 2:** SafeTensors converter
2. **Week 3:** GGUF converter + integration
3. **Week 4:** Optimization + release

See **NEXT_TASKS.md** for detailed breakdown.

---

## 📝 Daily Checklist

### Each Day
- [ ] Pull latest changes
- [ ] Run tests: `cargo test`
- [ ] Make progress on current task
- [ ] Write tests for new code
- [ ] Update documentation
- [ ] Commit with clear message
- [ ] (Optional) Update progress in NEXT_TASKS.md

### Each Week
- [ ] Review week's progress
- [ ] Run full benchmark suite
- [ ] Update roadmap if needed
- [ ] Plan next week's tasks

---

**Good luck! 🚀**

Questions? Check NEXT_TASKS.md or reach out to maintainers.
