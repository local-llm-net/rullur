# Adding Quantization Support

This guide covers how to add a new quantization scheme to Rullur. Quantization reduces model memory footprint by representing weights (and sometimes activations) in lower-precision formats. Adding support involves defining micro-ops, implementing kernels, and wiring them into decomposers.

## Current Support

Rullur supports four quantization families:

| Scheme | Precision | Micro-Ops | Description |
|--------|-----------|-----------|-------------|
| GPTQ | INT4 | `GemmInt4` | Group-wise INT4 with asymmetric quantization. Uses a single fused dequantize+GEMM kernel. |
| AWQ | INT4 | `AwqDequantize`, `AwqGemm` | Activation-aware INT4. Protects salient weight channels with per-group scales and zero-points. |
| INT8 | INT8 | `Quantize`, `Dequantize`, `GemmInt8` | Symmetric INT8 quantization. Separate quantize/dequantize ops plus a fused INT8 GEMM. |
| FP8 | E4M3/E5M2 | `Fp8Quantize`, `Fp8Dequantize`, `GemmFp8` | Block-wise FP8 with two format options: E4M3 (higher precision) and E5M2 (larger dynamic range). |

## Quantization Pipeline

Quantized inference in Rullur follows this pipeline:

```
Load quantized weights from safetensors/GGUF
    |
    v
Store in quantized format in backend buffers
    |
    v
At inference time, either:
    (a) Dequantize + standard Gemm  (two ops, simpler, slower)
    (b) Fused quantized Gemm        (one op, faster, more complex)
    |
    v
Rest of the computation in FP32/FP16/BF16
```

**Path (a)** is easier to implement and good for initial support. **Path (b)** is what production deployments use because it avoids materializing the full-precision weight matrix.

For example, AWQ supports both paths:

- Path (a): `AwqDequantize` to get FP16 weights, then standard `Gemm`
- Path (b): `AwqGemm` does dequantize + matrix multiply in a single kernel

## Step-by-Step: Adding a New Scheme

### Step 1: Define Micro-Ops

Add variants to `MicroOpType` in `crates/rullur-micro-ops/src/micro_op.rs`. You typically need two or three ops:

```rust
// In the QUANTIZATION OPS section of MicroOpType

/// YourScheme Dequantization
/// Converts from quantized format to FP32
/// Input: quantized_weights [...], scales [...], zeros [...] (optional)
/// Output: dequantized_weights [out_features, in_features]
YourSchemeDequantize {
    size: usize,
    bits: u8,           // e.g., 4, 8
    group_size: usize,  // e.g., 128
},

/// Fused YourScheme GEMM (dequantize + matmul in one kernel)
/// C = A @ dequant(B_quantized)
YourSchemeGemm {
    m: usize,
    n: usize,
    k: usize,
    bits: u8,
    group_size: usize,
},
```

Follow the conventions:

- The `Dequantize` variant takes quantized weights + scales (+ optional zeros) and produces full-precision weights.
- The fused `Gemm` variant takes an activation tensor + quantized weights + scales and produces the matmul output directly.
- Include `bits` and `group_size` (or equivalent) as parameters since they affect the computation.

### Step 2: Implement Dequantization

Add the dequantization function in `crates/rullur-cpu/src/ops.rs` (or a dedicated file like `crates/rullur-cpu/src/quantized_ops.rs`):

```rust
/// YourScheme dequantization
/// Unpacks quantized weights and applies scale/zero-point correction
pub fn your_scheme_dequantize(
    quantized: &[u8],
    scales: &[f32],
    zeros: Option<&[f32]>,
    out_features: usize,
    in_features: usize,
    group_size: usize,
    bits: u8,
) -> Vec<f32> {
    let mut output = vec![0.0f32; out_features * in_features];

    // Unpack quantized values and apply scales
    // Implementation depends on the specific quantization format
    for i in 0..out_features {
        for j in 0..in_features {
            let group_idx = j / group_size;
            let scale = scales[i * (in_features / group_size) + group_idx];
            let zero = zeros.map_or(0.0, |z| {
                z[i * (in_features / group_size) + group_idx]
            });

            let quantized_val = unpack_value(quantized, i, j, bits);
            output[i * in_features + j] =
                (quantized_val as f32 - zero) * scale;
        }
    }

    output
}
```

### Step 3: Implement Fused Quantized GEMM

The fused GEMM avoids materializing the full dequantized weight matrix:

```rust
/// Fused YourScheme GEMM
/// C = A @ dequant(B)
/// Dequantizes on-the-fly during matrix multiplication
pub fn your_scheme_gemm(
    a: &[f32],          // [m, k] activation matrix
    b_quantized: &[u8], // quantized weights
    scales: &[f32],
    zeros: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    group_size: usize,
    bits: u8,
) -> Vec<f32> {
    let mut c = vec![0.0f32; m * n];

    for i in 0..m {
        for j in 0..n {
            let mut sum = 0.0f32;
            for l in 0..k {
                let group_idx = l / group_size;
                let scale = scales[j * (k / group_size) + group_idx];
                let zero = zeros.map_or(0.0, |z| {
                    z[j * (k / group_size) + group_idx]
                });

                let w_q = unpack_value(b_quantized, j, l, bits);
                let w = (w_q as f32 - zero) * scale;
                sum += a[i * k + l] * w;
            }
            c[i * n + j] = sum;
        }
    }

    c
}
```

On GPU backends, this is where the real performance gains come from. CUDA kernels can use tensor cores with INT4/INT8 inputs, and the dequantization overhead is hidden by memory bandwidth.

### Step 4: Update Decomposers

Modify the relevant decomposer to use quantized ops when the model is loaded with your quantization format. Typically this means replacing `Gemm` with `YourSchemeGemm` in the linear projection ops:

```rust
// In the decomposer, check if weights are quantized
if self.is_quantized {
    builder.add_op(
        MicroOpType::YourSchemeGemm {
            m: batch_size * seq_len,
            n: hidden,
            k: hidden,
            bits: 4,
            group_size: 128,
        },
        vec![input, quantized_weight, scales, zeros],
        vec![output],
        flops,
    )?;
} else {
    builder.add_op(
        MicroOpType::Gemm { /* ... */ },
        vec![input, weight],
        vec![output],
        flops,
    )?;
}
```

### Step 5: Test

Write tests that verify:

1. **Dequantization accuracy.** Quantize a known weight matrix, dequantize it, and check that the error is within acceptable bounds.
2. **Fused GEMM correctness.** Compare the fused quantized GEMM output against `dequantize` + standard `Gemm`.
3. **End-to-end model execution.** Load a quantized model and run inference.

```rust
#[test]
fn test_your_scheme_roundtrip() {
    // Original weights
    let weights: Vec<f32> = (0..256)
        .map(|i| (i as f32 - 128.0) / 128.0)
        .collect();

    // Quantize
    let (quantized, scales, zeros) = quantize_your_scheme(
        &weights, 16, 16, 128, 4,
    );

    // Dequantize
    let recovered = your_scheme_dequantize(
        &quantized, &scales, Some(&zeros), 16, 16, 128, 4,
    );

    // Check max error
    let max_error: f32 = weights.iter()
        .zip(recovered.iter())
        .map(|(a, b)| (a - b).abs())
        .fold(0.0, f32::max);

    assert!(max_error < 0.1, "Quantization error too large: {}", max_error);
}
```

## Example: FP8

FP8 quantization in Rullur illustrates the full pipeline. It uses three micro-ops:

### Fp8Quantize

Converts FP32/FP16 tensors to FP8 format with block-wise scaling:

```rust
Fp8Quantize {
    size: usize,       // Total elements
    block_size: usize,  // Elements per scaling block (32-128)
    is_e4m3: bool,      // true = E4M3, false = E5M2
}
```

- **E4M3** (4-bit exponent, 3-bit mantissa): Higher precision, smaller range. Best for weights and forward-pass activations.
- **E5M2** (5-bit exponent, 2-bit mantissa): Lower precision, larger range. Best for gradients.

The implementation computes a per-block scaling factor as `max(abs(block)) / max_representable_value`, then scales and rounds each element.

### Fp8Dequantize

Reverses the process: multiplies FP8 values by their block scaling factors to recover approximate FP32 values.

```rust
Fp8Dequantize {
    size: usize,
    block_size: usize,
    is_e4m3: bool,
}
```

### GemmFp8

Fused FP8 GEMM with block-wise scaling. Dequantizes on-the-fly during matrix multiplication:

```rust
GemmFp8 {
    trans_a: bool,
    trans_b: bool,
    m: usize,
    n: usize,
    k: usize,
    block_size: usize,
    is_e4m3: bool,
}
```

The CPU implementation dequantizes and computes in FP32. GPU implementations (when available) can use hardware FP8 tensor cores (NVIDIA Hopper/Ada) for significant speedups.

## Memory Requirements

This table shows approximate GPU memory needed for different model sizes and quantization levels. Use it to determine which quantization scheme to support for your target deployment.

| Model Size | FP32 | FP16/BF16 | INT8 | INT4 (GPTQ/AWQ) | FP8 |
|------------|------|-----------|------|------------------|-----|
| 7B | 28 GB | 14 GB | 7 GB | 3.5 GB | 7 GB |
| 13B | 52 GB | 26 GB | 13 GB | 6.5 GB | 13 GB |
| 34B | 136 GB | 68 GB | 34 GB | 17 GB | 34 GB |
| 70B | 280 GB | 140 GB | 70 GB | 35 GB | 70 GB |

Notes:

- These numbers are for weights only. Activations, KV cache, and CUDA context add overhead (typically 1-4 GB for 7B models).
- INT4 is the most memory-efficient but has higher quantization error. AWQ mitigates this by protecting salient channels.
- FP8 has the same memory footprint as INT8 but generally better accuracy because the floating-point format better matches the weight distribution.
- For MoE models, multiply by `total_experts / active_experts`. For example, Mixtral 8x7B has ~47B total parameters but only ~13B active, so INT4 needs about 24 GB for all expert weights but only routes through ~6.5 GB per token.
