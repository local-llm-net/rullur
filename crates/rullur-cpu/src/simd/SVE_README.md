# ARM SVE (Scalable Vector Extension) Backend

This module provides optimized implementations using ARM SVE and SVE2 instructions.

## Supported Hardware

- **AWS Graviton 3** (Neoverse-V1): 256-bit SVE (8x f32)
- **AWS Graviton 4** (Neoverse-V2): 512-bit SVE (16x f32)
- **Fujitsu A64FX**: 512-bit SVE (16x f32)
- **Future ARM processors**: Scalable from 128 to 2048 bits

## Compiling with SVE Support

### Prerequisites

1. **Nightly Rust**: SVE intrinsics require nightly compiler
   ```bash
   rustup install nightly
   ```

2. **ARM64 target with SVE**: Ensure you're on an ARM processor with SVE support

### Build Configuration

Create or modify `.cargo/config.toml`:

```toml
[build]
rustflags = ["-C", "target-cpu=native", "-C", "target-feature=+sve"]
```

Or for cross-compilation to Graviton 3:

```toml
[build]
rustflags = ["-C", "target-cpu=neoverse-v1", "-C", "target-feature=+sve"]
```

For Graviton 4 (SVE2):

```toml
[build]
rustflags = ["-C", "target-cpu=neoverse-v2", "-C", "target-feature=+sve,+sve2"]
```

### Building

```bash
# Build with nightly + SVE feature
cargo +nightly build --release --package rullur-cpu --features sve

# Run tests
cargo +nightly test --package rullur-cpu --features sve

# Run benchmarks
cargo +nightly bench --package rullur-cpu --features sve
```

## Runtime Detection

SVE availability is detected automatically at runtime:

```rust
use rullur_cpu::simd::sve;

fn main() {
    if sve::is_sve_available() {
        let vl = sve::get_vector_length_f32();
        println!("SVE available: {}x f32 ({} bits)", vl, vl * 32);

        let speedup = sve::expected_speedup_vs_neon();
        println!("Expected speedup vs NEON: {:.1}x", speedup);
    }

    if sve::is_sve2_available() {
        println!("SVE2 available (additional instructions)");
    }
}
```

## Performance Characteristics

### Vector Widths

| Processor      | Vector Width | f32 Elements | Expected Speedup |
|----------------|--------------|--------------|------------------|
| NEON (baseline)| 128 bits     | 4x           | 1.0x             |
| Graviton 3     | 256 bits     | 8x           | 2.0x             |
| Graviton 4     | 512 bits     | 16x          | 4.0x             |
| A64FX          | 512 bits     | 16x          | 4.0x             |

### Operations

- **GEMM (Matrix Multiply)**: Uses predicated vector loads, FMA, and horizontal reduction
- **RMSNorm**: Vectorized sum-of-squares with horizontal reduction
- **Blocked GEMM**: Cache-optimized with 64x64 tiles

### Key SVE Features

1. **Scalable Vectors**: Vector length determined at runtime, not compile time
2. **Predication**: Eliminates scalar cleanup loops (no edge case handling)
3. **Gather/Scatter**: Efficient non-contiguous memory access
4. **Horizontal Reduction**: Hardware-accelerated `svaddv_f32()`

## Implementation Details

### SVE Intrinsics Used

```rust
// Query vector length at runtime
let vl = svcntw();  // Count of 32-bit words

// Create predicates
let pg = svptrue_b32();  // All-true predicate
let pg = svwhilelt_b32_u64(start, end);  // Range predicate

// Vector operations
let v = svld1_f32(predicate, ptr);  // Predicated load
svst1_f32(predicate, ptr, v);       // Predicated store
let result = svmla_f32_m(pg, sum, a, b);  // FMA: sum += a * b
let scalar = svaddv_f32(pg, v);     // Horizontal sum reduction
```

### Fallback Behavior

If compiled without `--features sve` or on non-SVE hardware, operations automatically fall back to scalar implementations. No runtime penalty.

## Limitations

1. **Nightly Rust Required**: SVE intrinsics are unstable
2. **ARM64 Only**: No x86_64 emulation
3. **Linux Recommended**: Detection uses `/proc/cpuinfo`
4. **B-matrix Gather**: GEMM uses temporary buffer for column access (could be optimized with SVE2 gather loads)

## Future Improvements

- [ ] SVE2 optimizations (native gather/scatter)
- [ ] FP16 GEMM using `bfloat16_t`
- [ ] INT8 quantized operations
- [ ] Flash Attention with SVE
- [ ] Automatic tuning for block sizes

## References

- [ARM SVE Specification](https://developer.arm.com/architectures/instruction-sets/simd-isas/sve)
- [AWS Graviton3 SVE Guide](https://github.com/aws/aws-graviton-getting-started/blob/main/c-c%2B%2B.md#scalable-vector-extension-sve)
- [Rust SVE Intrinsics](https://doc.rust-lang.org/core/arch/aarch64/)
