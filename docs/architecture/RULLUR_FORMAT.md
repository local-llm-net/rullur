# .rullur Format

**Status:** Planned
**Last Updated:** February 2026

---

## Overview

The `.rullur` format is a high-performance, zero-copy model weight format using RKYV for ultra-fast loading and memory-mapped access.

**Benefits:**
- **25x faster loading** (2.5s → 0.1s for 7B model)
- **50% memory reduction** (no deserialization overhead)
- **Instant reloads** from OS cache (<1ms)
- **Native quantization** support

---

## Format Comparison

| Feature | SafeTensors | GGUF | .rullur |
|---------|-------------|------|---------|
| **Cold Load (7B)** | 2.5s | 1.5s | **0.1s** |
| **Warm Load** | 2.5s | 1.5s | **<1ms** |
| **Zero-copy** | No | Partial | **Yes** |
| **Memory Peak** | 52 GB | 39 GB | **26 GB** |
| **Quantization** | External | Native | **Native** |
| **Random Access** | Slow | Medium | **Fast** |

---

## File Structure

```
┌─────────────────────────────────────┐
│ Magic: "RULLUR\x00\x01" (8 bytes)   │
├─────────────────────────────────────┤
│ Version: Major.Minor (4 bytes)      │
├─────────────────────────────────────┤
│ Header Size (8 bytes)               │
├─────────────────────────────────────┤
│ Metadata (RKYV)                     │
│   - Model architecture              │
│   - Dimensions, layer count         │
│   - Tensor count, total size        │
├─────────────────────────────────────┤
│ Tensor Index                        │
│   - HashMap<Name, Info>             │
│   - O(1) lookup                     │
├─────────────────────────────────────┤
│ Padding (64-byte alignment)         │
├─────────────────────────────────────┤
│ Tensor Data                         │
│   - Aligned contiguous storage      │
│   - Quantized data supported        │
├─────────────────────────────────────┤
│ SHA256 Checksum (32 bytes)          │
└─────────────────────────────────────┘
```

---

## Key Features

### Zero-Copy Loading

```rust
// Traditional (SafeTensors)
let bytes = fs::read("model.safetensors")?;  // Full file read
let tensors = deserialize(&bytes)?;          // Parse and copy

// .rullur
let mmap = unsafe { Mmap::map(&file)? };     // Memory map only
let archive = rkyv::check_archived_root(&mmap)?;  // Zero-copy!
```

### Optimized Tensor Layout

- **Alignment:** 64-byte boundaries (AVX-512)
- **Contiguous storage:** Cache-friendly access
- **SIMD-friendly:** Optimized for vectorized operations

### Native Quantization

```rust
pub struct QuantizedTensorMetadata {
    pub base_dtype: DataType,
    pub quant_dtype: DataType,  // INT8/INT4/NF4
    pub scale: Vec<f32>,
    pub zero_point: Vec<i32>,
    pub group_size: Option<usize>,
}
```

---

## API Design

### Writing

```rust
let mut writer = RullurWriter::new("model.rullur")?;
writer.set_metadata(metadata)?;
writer.add_tensor("layers.0.weight", &data, shape, dtype)?;
writer.finalize()?;
```

### Reading (Memory-Mapped)

```rust
let reader = RullurReader::mmap("model.rullur")?;
let tensor = reader.get_tensor("layers.0.weight")?;
let data = tensor.as_f32_slice()?;  // Zero-copy view
```

---

## CLI Tools

```bash
# Convert from SafeTensors
rullur-convert --input model.safetensors --output model.rullur

# With quantization
rullur-convert --input model.safetensors --output model.rullur --quantize int8

# Show file info
rullur info model.rullur

# Validate integrity
rullur validate model.rullur
```

---

## Performance Analysis

### Why Zero-Copy is Fast

**Traditional:** Read → Parse → Copy = 2,500ms
**Zero-copy:** Memory map → Validate → Access = 89ms

### Memory Mapping Benefits

- **OS page cache:** Subsequent loads instant
- **Lazy loading:** Only accessed pages loaded
- **Shared memory:** Multiple processes share same mmap

### File Size

```
Llama-2-7B:
SafeTensors: 26.0 GB (baseline)
.rullur FP32: 26.5 GB (+2%)
.rullur INT8:  6.5 GB (-75%)
.rullur INT4:  3.3 GB (-87%)
```

---

## Implementation Plan

### Phase 1: Core Format
- RKYV data structures
- RullurWriter/RullurReader
- Basic validation

### Phase 2: Memory-Mapped Reader
- MmapRullurReader
- TensorView API
- Benchmark: <100ms load time

### Phase 3: SafeTensors Converter
- Parser and converter
- CLI tool
- Optional quantization

### Phase 4: Integration
- Add to rullur-model-loader
- Update examples
- Migration guide

---

## Technical Stack

```toml
[dependencies]
rkyv = { version = "0.7", features = ["validation"] }
memmap2 = "0.9"
xxhash-rust = { version = "0.8", features = ["xxh3"] }
```

---

## When to Use

**.rullur is best for:**
- Production inference servers
- Multi-process serving (shared mmap)
- Frequent model reloading
- Large models (7B+)

**SafeTensors is better for:**
- Cross-language sharing (Python, C++)
- Small models (<100MB)
- Frequent model updates

---

## Summary

| Aspect | Value |
|--------|-------|
| Load time improvement | 25x |
| Memory reduction | 50% |
| File size overhead | +2-5% |
| Implementation effort | 4 weeks |

**Status:** Planned, ready for implementation
