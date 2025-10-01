# .rullur Format Implementation Plan

## Executive Summary

Implementing a custom `.rullur` format for ultra-fast model weight loading using zero-copy deserialization with RKYV. Expected benefits:
- **25x faster loading** compared to SafeTensors
- **2x memory reduction** (no deserialization overhead)
- **Instant reopening** with memory-mapped files
- **Native quantization** support

## Technical Architecture

### Technology Stack

1. **RKYV** - Zero-copy deserialization framework
   - Pros: Zero-copy, validation, fast random access
   - Cons: Requires serialization schema changes for updates
   - Alternative considered: Cap'n Proto (rejected - less Rust-native)

2. **memmap2** - Memory-mapped file access
   - Safe wrapper for mmap
   - Cross-platform support
   - Efficient lazy loading

3. **xxhash-rust** - Fast checksums
   - Faster than CRC32
   - Good collision resistance
   - Per-tensor validation

4. **bincode** or **rkyv** - Metadata serialization
   - Compact binary encoding
   - Fast serialization

### Crate Structure

```
rullur-format/
├── src/
│   ├── lib.rs                 # Public API
│   ├── format.rs              # Format specification types
│   ├── writer.rs              # RullurWriter implementation
│   ├── reader.rs              # RullurReader implementation
│   ├── mmap_reader.rs         # Memory-mapped reader
│   ├── validator.rs           # Integrity checking
│   ├── converters/
│   │   ├── mod.rs
│   │   ├── safetensors.rs     # SafeTensors → .rullur
│   │   ├── gguf.rs            # GGUF → .rullur
│   │   └── pytorch.rs         # PyTorch → .rullur
│   └── benchmarks/
│       └── loading_bench.rs   # Performance benchmarks
├── benches/
│   └── format_comparison.rs   # Compare vs other formats
├── examples/
│   ├── create_rullur.rs       # Create .rullur from scratch
│   ├── convert_safetensors.rs # Conversion example
│   └── mmap_loading.rs        # Fast loading example
└── tests/
    ├── roundtrip_tests.rs
    └── validation_tests.rs
```

### CLI Tool Structure

```
rullur-cli/
├── src/
│   ├── main.rs
│   ├── commands/
│   │   ├── convert.rs         # Convert between formats
│   │   ├── info.rs            # Show .rullur file info
│   │   ├── validate.rs        # Validate integrity
│   │   └── benchmark.rs       # Benchmark loading
│   └── utils.rs
└── Cargo.toml
```

## Implementation Phases

### Phase 1: Core Format (Week 1)

**Goal:** Basic .rullur read/write capability

**Tasks:**
1. Add dependencies to Cargo.toml:
   ```toml
   [dependencies]
   rkyv = "0.7"
   memmap2 = "0.9"
   xxhash-rust = { version = "0.8", features = ["xxh3"] }
   byteorder = "1.5"
   ```

2. Define core data structures with RKYV derives:
   ```rust
   #[derive(Archive, Deserialize, Serialize)]
   pub struct RullurArchive {
       pub metadata: RullurMetadata,
       pub tensors: Vec<TensorMetadata>,
       pub tensor_index: HashMap<u64, usize>,
   }
   ```

3. Implement RullurWriter:
   - Write magic header
   - Serialize metadata
   - Write tensor index
   - Write aligned tensor data
   - Calculate checksums

4. Implement RullurReader:
   - Read and validate header
   - Deserialize metadata
   - Build tensor index
   - Provide zero-copy tensor access

**Deliverables:**
- `rullur-format` crate with basic read/write
- Unit tests for roundtrip
- Example creating .rullur from scratch

**Success Criteria:**
- Can write and read .rullur files
- Zero-copy tensor access works
- Checksums validate correctly

### Phase 2: Memory-Mapped Reader (Week 1-2)

**Goal:** Ultra-fast loading with mmap

**Tasks:**
1. Implement MmapRullurReader:
   ```rust
   pub struct MmapRullurReader {
       mmap: Mmap,
       archive: &'static ArchivedRullurArchive,
       tensors: HashMap<String, TensorView>,
   }
   ```

2. Add safe tensor view API:
   ```rust
   pub struct TensorView<'a> {
       data: &'a [u8],
       shape: &'a [usize],
       dtype: DataType,
   }

   impl TensorView<'_> {
       pub fn as_f32_slice(&self) -> Result<&[f32]>;
       pub fn as_quantized(&self) -> Result<QuantizedView>;
   }
   ```

3. Implement lazy loading:
   - Only mmap the file
   - Parse header/index on demand
   - Tensor data accessed directly from mmap

**Deliverables:**
- Memory-mapped reader
- Zero-copy tensor views
- Benchmark showing <100ms load time

**Success Criteria:**
- Llama-2-7B loads in <100ms
- Memory usage = file size (no duplication)
- Subsequent loads are <1ms (OS page cache)

### Phase 3: SafeTensors Converter (Week 2)

**Goal:** Convert existing SafeTensors to .rullur

**Tasks:**
1. Implement SafeTensors parser:
   - Read SafeTensors format
   - Extract metadata
   - Extract tensors

2. Implement converter:
   ```rust
   pub fn convert_safetensors_to_rullur(
       input: &Path,
       output: &Path,
       options: ConvertOptions,
   ) -> Result<ConversionStats>
   ```

3. Add quantization during conversion:
   - Optional INT8/INT4/NF4 quantization
   - Progress reporting
   - Validation after conversion

**Deliverables:**
- SafeTensors → .rullur converter
- CLI tool: `rullur-convert`
- Conversion benchmark

**Success Criteria:**
- Can convert Llama-2-7B SafeTensors
- Optional quantization works
- Conversion completes in <1 minute

### Phase 4: GGUF & PyTorch Converters (Week 3)

**Goal:** Support multiple source formats

**Tasks:**
1. GGUF converter:
   - Parse GGUF format
   - Handle GGUF quantization
   - Map to .rullur quantization

2. PyTorch converter:
   - Use safetensors Python bridge OR
   - Use torch::jit::pickle for .pt files
   - Extract state dict
   - Map to .rullur format

**Deliverables:**
- GGUF converter
- PyTorch converter (if feasible)
- Documentation for each

**Success Criteria:**
- Can convert GGUF models
- Quantization preserved
- File size comparable or smaller

### Phase 5: Integration with Rullur (Week 3-4)

**Goal:** Make .rullur the preferred format in Rullur

**Tasks:**
1. Add RullurLoader to model-loader:
   ```rust
   impl ModelWeights {
       pub fn from_rullur(path: &Path) -> Result<Self>;
       pub fn from_rullur_mmap(path: &Path) -> Result<MmapWeights>;
   }
   ```

2. Update WeightLoader for .rullur:
   - Direct tensor access
   - No intermediate copies
   - Use mmap views

3. Update examples:
   - Prefer .rullur when available
   - Show conversion workflow

**Deliverables:**
- .rullur support in core Rullur
- Updated inference_demo
- New rullur_format_demo example

**Success Criteria:**
- Can run inference with .rullur weights
- Loading is 10x+ faster than SafeTensors
- Memory usage reduced

### Phase 6: Optimization & Polish (Week 4)

**Goal:** Production-ready format

**Tasks:**
1. Performance optimization:
   - Optimal tensor alignment (benchmark 32/64/128 byte)
   - Minimize padding overhead
   - Optimize index lookup

2. Advanced features:
   - Multi-file support (sharded models)
   - Compression for infrequently-used tensors
   - Streaming support

3. Tooling:
   - `rullur info model.rullur` - Show metadata
   - `rullur validate model.rullur` - Check integrity
   - `rullur benchmark model.rullur` - Measure load time

**Deliverables:**
- Optimized implementation
- Complete CLI toolset
- Comprehensive benchmarks

**Success Criteria:**
- Beats SafeTensors in all benchmarks
- Tools are user-friendly
- Documentation complete

## Dependency Analysis

### Required Crates

```toml
[dependencies]
# Zero-copy serialization
rkyv = { version = "0.7", features = ["validation"] }

# Memory mapping
memmap2 = "0.9"

# Fast hashing
xxhash-rust = { version = "0.8", features = ["xxh3"] }

# Existing Rullur crates
rullur-core = { path = "../rullur-core" }
rullur-model-loader = { path = "../rullur-model-loader" }

# Utilities
byteorder = "1.5"
anyhow = "1.0"
thiserror = "1.0"

# CLI (optional)
clap = { version = "4.0", features = ["derive"] }
indicatif = "0.17"  # Progress bars

[dev-dependencies]
criterion = "0.5"
tempfile = "3.0"
```

### Compatibility Notes

- **RKYV version**: Use 0.7.x (latest stable)
- **memmap2**: Cross-platform mmap support
- **Alignment**: 64-byte for AVX-512, fallback to 32

## Risk Analysis

### Technical Risks

1. **RKYV complexity**
   - Risk: Steep learning curve
   - Mitigation: Start simple, iterate
   - Fallback: Use bincode for metadata, custom for data

2. **Memory mapping portability**
   - Risk: Platform-specific issues
   - Mitigation: Use memmap2 (battle-tested)
   - Fallback: Regular file I/O mode

3. **Quantization compatibility**
   - Risk: Different quantization schemes
   - Mitigation: Support multiple formats
   - Fallback: Store FP32, quantize on load

4. **File size increase**
   - Risk: Alignment padding increases size
   - Mitigation: Configurable alignment
   - Fallback: Optional compression

### Project Risks

1. **Scope creep**
   - Risk: Too many features delay v1
   - Mitigation: MVP first, then iterate
   - Timeline: 4 weeks for MVP

2. **Adoption**
   - Risk: Users prefer existing formats
   - Mitigation: Show clear benchmarks
   - Strategy: Make conversion trivial

## Success Metrics

### Performance Targets

| Metric | Target | Stretch Goal |
|--------|--------|--------------|
| Load time (7B model) | <500ms | <100ms |
| Memory overhead | 0% | 0% |
| File size increase | <5% | <2% |
| Conversion time | <60s | <30s |

### Quality Targets

- **Test coverage**: >90%
- **Documentation**: All public APIs
- **Examples**: 3+ working examples
- **Benchmarks**: vs SafeTensors, GGUF

## Timeline

```
Week 1: Core format + mmap reader
Week 2: SafeTensors converter + mmap optimization
Week 3: GGUF converter + Rullur integration
Week 4: Optimization + tooling + documentation
```

## Alternative Approaches Considered

### 1. Custom Binary Format (No RKYV)
- **Pros**: Full control, simpler
- **Cons**: No validation, manual alignment
- **Decision**: RKYV provides safety + speed

### 2. HDF5
- **Pros**: Mature, widely supported
- **Cons**: C dependency, complex, slower
- **Decision**: Too heavy for our needs

### 3. FlatBuffers
- **Pros**: Zero-copy, Google-backed
- **Cons**: Less Rust-native than RKYV
- **Decision**: RKYV is more idiomatic

### 4. Cap'n Proto
- **Pros**: Zero-copy, RPC support
- **Cons**: Complex schema evolution
- **Decision**: RKYV simpler for our use case

## Open Questions

1. **Quantization storage**: Store scales separately or interleaved?
   - **Proposal**: Separate tensor for scales (better alignment)

2. **Tensor ordering**: Store by layer or by type?
   - **Proposal**: By layer (better cache locality during inference)

3. **Compression**: Which tensors to compress?
   - **Proposal**: Only embedding layer (rarely accessed)

4. **Multi-file support**: When to shard?
   - **Proposal**: >50GB models, shard by layer

5. **Version strategy**: How to handle format changes?
   - **Proposal**: Major version for breaking changes, minor for additions

## Next Steps

1. **Review this plan** with team
2. **Prototype** Phase 1 (core format)
3. **Benchmark** early prototype vs SafeTensors
4. **Iterate** based on results
5. **Document** as we go

## Conclusion

The .rullur format will provide significant performance improvements for model loading while maintaining simplicity and safety. The phased approach allows us to deliver value incrementally while managing risk.

**Estimated effort**: 4 weeks for MVP, 2-4 weeks for production polish
**Expected outcome**: 10-25x faster loading, 2x memory reduction
**Risk level**: Medium (RKYV learning curve, but well-mitigated)

**Recommendation**: Proceed with implementation, starting with Phase 1 prototype.
