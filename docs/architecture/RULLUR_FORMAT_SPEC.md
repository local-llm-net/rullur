# .rullur Format Specification

**Version:** 1.0
**Status:** Draft
**Author:** Rullur Team

## Overview

The `.rullur` format is a high-performance, zero-copy model weight format designed for ultra-fast loading and optimal inference performance. It uses RKYV (archive) for zero-copy deserialization and memory-mapped access.

## Design Goals

1. **Ultra-fast loading** - Zero-copy deserialization, memory-mapped access
2. **Optimal tensor layout** - Aligned for SIMD/tensor operations
3. **Quantization support** - Native INT8/INT4/NF4 storage
4. **Metadata rich** - Complete model architecture information
5. **Integrity checking** - CRC32/SHA256 checksums
6. **Version control** - Forward/backward compatibility
7. **Easy conversion** - Tools for SafeTensors, GGUF, PyTorch

## Format Structure

```
┌─────────────────────────────────────────────────────┐
│ Magic Header (8 bytes)                              │
│ "RULLUR\x00\x01"                                    │
├─────────────────────────────────────────────────────┤
│ Format Version (4 bytes)                            │
│ Major: u16, Minor: u16                              │
├─────────────────────────────────────────────────────┤
│ Header Size (8 bytes)                               │
│ Total header + metadata size                        │
├─────────────────────────────────────────────────────┤
│ Metadata Section (variable)                         │
│ - Model architecture (enum)                         │
│ - Model parameters (JSON or bincode)                │
│ - Tensor count (u32)                                │
│ - Total data size (u64)                             │
│ - Creation timestamp (u64)                          │
│ - Checksum type (enum)                              │
├─────────────────────────────────────────────────────┤
│ Tensor Index (variable)                             │
│ For each tensor:                                    │
│   - Name hash (u64)                                 │
│   - Name (String)                                   │
│   - Shape (Vec<usize>)                              │
│   - Data type (enum)                                │
│   - Offset in data section (u64)                    │
│   - Size in bytes (u64)                             │
│   - Alignment (u32)                                 │
│   - Quantization params (optional)                  │
│   - Checksum (u64)                                  │
├─────────────────────────────────────────────────────┤
│ Padding for Alignment (variable)                    │
│ Align to 64-byte boundary for SIMD                  │
├─────────────────────────────────────────────────────┤
│ Tensor Data Section (variable)                      │
│ - All tensors stored contiguously                   │
│ - Each tensor aligned to specified boundary         │
│ - Layout: row-major by default                      │
│ - Quantized data stored in packed format            │
├─────────────────────────────────────────────────────┤
│ Footer (32 bytes)                                   │
│ - File checksum (SHA256: 32 bytes)                  │
└─────────────────────────────────────────────────────┘
```

## Key Features

### 1. Zero-Copy Loading with RKYV

```rust
// Traditional format (SafeTensors)
let bytes = fs::read("model.safetensors")?;  // Full file read
let tensors = deserialize(&bytes)?;          // Parse and copy

// .rullur format
let file = File::open("model.rullur")?;
let mmap = unsafe { Mmap::map(&file)? };     // Memory map
let archive = rkyv::check_archived_root::<RullurArchive>(&mmap)?;  // Zero-copy!
// Tensors are directly accessible without deserialization
```

### 2. Optimized Tensor Layout

- **Alignment**: All tensors aligned to 64-byte boundaries (AVX-512)
- **Contiguous storage**: Tensors stored sequentially for cache locality
- **SIMD-friendly**: Data layout optimized for vectorized operations
- **Quantization-aware**: Packed INT4/INT8 stored efficiently

### 3. Fast Tensor Lookup

```rust
// Index stored as HashMap<u64, TensorInfo>
// Name hash for O(1) lookup
let tensor = archive.get_tensor_by_hash(hash("layers.0.weight"))?;
let data = &archive.data[tensor.offset..tensor.offset + tensor.size];
```

### 4. Quantization Support

```rust
pub struct QuantizedTensorMetadata {
    pub base_dtype: DataType,      // Original type
    pub quant_dtype: DataType,      // INT8/INT4/NF4
    pub scale: Vec<f32>,            // Per-tensor or per-channel
    pub zero_point: Vec<i32>,       // Asymmetric quantization
    pub group_size: Option<usize>,  // For group-wise
}
```

## File Format Details

### Magic Header
- Bytes 0-7: `"RULLUR\x00\x01"`
- Easy identification, version 1

### Version
- Bytes 8-11: Major (u16) + Minor (u16)
- Allows format evolution

### Metadata Section
```rust
pub struct RullurMetadata {
    pub architecture: ModelArchitecture,
    pub hidden_size: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    // ... other model-specific params
    pub tensor_count: u32,
    pub total_size: u64,
    pub creation_time: u64,
    pub source_format: String,  // e.g., "safetensors", "pytorch"
}
```

### Tensor Index
```rust
pub struct TensorMetadata {
    pub name: String,
    pub name_hash: u64,
    pub shape: Vec<usize>,
    pub dtype: DataType,
    pub offset: u64,
    pub size: u64,
    pub alignment: u32,
    pub quantization: Option<QuantizedTensorMetadata>,
    pub checksum: u64,  // CRC32 or xxHash
}
```

### Tensor Data
- Stored in offset order
- Each tensor aligned to `alignment` bytes
- Padding inserted between tensors if needed

## Performance Characteristics

### Loading Speed Comparison (estimated)

| Format | Load Time (Llama-2-7B) | Memory Usage | Notes |
|--------|------------------------|--------------|-------|
| SafeTensors | ~2.5s | 26GB + copy | Full deserialization |
| PyTorch | ~4.0s | 26GB + copy | Pickle overhead |
| GGUF | ~1.5s | 26GB + copy | Binary format |
| **.rullur** | **~0.1s** | **26GB mmap** | **Zero-copy mmap** |

### Memory Mapping Benefits
- **No deserialization overhead**: Direct access to tensor data
- **OS page cache**: Subsequent loads are instant
- **Lazy loading**: Only accessed pages loaded into RAM
- **Shared memory**: Multiple processes can share same mmap

## Conversion Tools

### SafeTensors → .rullur
```bash
rullur-convert --input model.safetensors --output model.rullur
```

### GGUF → .rullur
```bash
rullur-convert --input model.gguf --output model.rullur
```

### PyTorch → .rullur
```bash
rullur-convert --input model.pt --output model.rullur --architecture llama2
```

### With Quantization
```bash
rullur-convert --input model.safetensors \
               --output model.rullur \
               --quantize int8
```

## API Design

### Writing
```rust
use rullur_format::{RullurWriter, RullurMetadata};

let mut writer = RullurWriter::new("model.rullur")?;
writer.set_metadata(metadata)?;
writer.add_tensor("layers.0.weight", &tensor_data, shape, dtype)?;
writer.add_quantized_tensor("layers.1.weight", &quant_data, params)?;
writer.finalize()?;
```

### Reading
```rust
use rullur_format::RullurReader;

let reader = RullurReader::open("model.rullur")?;
let metadata = reader.metadata();
let tensor = reader.get_tensor("layers.0.weight")?;
let data = tensor.as_f32_slice()?;  // Zero-copy view
```

### Memory-Mapped Reading
```rust
let reader = RullurReader::mmap("model.rullur")?;
// Instant load, no deserialization
let tensor = reader.get_tensor("layers.0.weight")?;
// Data accessed directly from mmap
```

## Advantages Over Existing Formats

### vs SafeTensors
- ✅ **10-25x faster loading** (mmap vs deserialization)
- ✅ **Zero-copy access** (no memory duplication)
- ✅ **Native quantization support**
- ✅ **Optimized alignment** for SIMD
- ⚠️ Slightly larger file size (padding for alignment)

### vs GGUF
- ✅ **Simpler format** (easier to implement)
- ✅ **Better metadata structure**
- ✅ **Rust-native** (RKYV validation)
- ✅ **More quantization options**
- ⚠️ Less mature ecosystem

### vs PyTorch (.pt)
- ✅ **100x faster loading** (no pickle)
- ✅ **Cross-platform** (no Python dependency)
- ✅ **Deterministic** (no code execution)
- ✅ **Smaller size** (no pickle overhead)

## Implementation Phases

### Phase 1: Core Format ✅ (Planned)
- [ ] Define data structures with RKYV
- [ ] Implement writer
- [ ] Implement reader with mmap
- [ ] Basic validation

### Phase 2: Conversion Tools
- [ ] SafeTensors converter
- [ ] GGUF converter
- [ ] PyTorch converter
- [ ] Quantization during conversion

### Phase 3: Optimizations
- [ ] Tensor alignment optimization
- [ ] Compression (zstd for less-used tensors)
- [ ] Lazy tensor loading
- [ ] Multi-file support (sharded models)

### Phase 4: Advanced Features
- [ ] Incremental loading (streaming)
- [ ] Delta updates (fine-tuning)
- [ ] Encryption support
- [ ] Cloud-optimized layout (S3 range requests)

## Security Considerations

1. **Validation**: RKYV provides built-in validation
2. **Checksums**: Per-tensor and file-level checksums
3. **No code execution**: Pure data format
4. **Memory safety**: Bounds checking on access
5. **Size limits**: Max file size validation

## Compatibility

- **Endianness**: Little-endian (x86/ARM)
- **Alignment**: 64-byte for AVX-512
- **Version handling**: Forward/backward compatibility
- **Platform**: Linux, macOS, Windows

## Example File Layout (Llama-2-7B)

```
Offset    | Size      | Content
----------|-----------|----------------------------------
0x0000    | 8 bytes   | Magic: "RULLUR\x00\x01"
0x0008    | 4 bytes   | Version: 1.0
0x000C    | 8 bytes   | Header size: 4096
0x0014    | 4076 bytes| Metadata (JSON/bincode)
0x1000    | ~200KB    | Tensor index (291 tensors)
0x33000   | ~padding~ | Alignment padding
0x34000   | 26GB      | Tensor data
0x68E340000 | 32 bytes| SHA256 checksum
```

## Future Extensions

1. **Compression**: Optional zstd/lz4 for cold weights
2. **Sharding**: Multi-file format for >100GB models
3. **Streaming**: Progressive loading over network
4. **Sparse tensors**: Efficient storage for MoE
5. **Graph metadata**: Store computation graph
6. **Profiling data**: Embedded performance hints

## Benchmarks (Planned)

| Operation | SafeTensors | .rullur | Speedup |
|-----------|-------------|---------|---------|
| Full load (7B) | 2.5s | 0.1s | **25x** |
| Single tensor | 0.05s | 0.001s | **50x** |
| Mmap reopen | 2.5s | <0.001s | **>1000x** |
| Memory usage | 52GB | 26GB | **2x** |

## References

- RKYV: https://rkyv.org/
- SafeTensors: https://github.com/huggingface/safetensors
- GGUF: https://github.com/ggerganov/ggml/blob/master/docs/gguf.md
- Memory mapping: https://en.wikipedia.org/wiki/Memory-mapped_file
