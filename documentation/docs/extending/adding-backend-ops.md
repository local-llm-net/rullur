# Adding Backend Operations

This guide covers how to add new micro-op implementations to Rullur's backends. The CPU backend is the reference implementation -- every op must work there first. GPU backends (CUDA, Metal, ROCm) can then add optimized implementations.

## When You Need a New Op

You need to add a backend op when:

1. **A decomposer emits an op the backend does not handle.** The backend's `execute_micro_op` match statement has a catch-all that returns `UnsupportedOp` for unrecognized ops.
2. **You want a GPU-optimized version of a CPU-only op.** The CPU backend has it, but you want CUDA tensor core or Metal compute shader performance.
3. **You are adding an entirely new micro-op type.** This requires changes to `rullur-micro-ops` first, then implementations across backends.

## CPU Backend Walkthrough

The CPU backend is the simplest and serves as the reference. Adding an op involves four files:

| Step | File | What to do |
|------|------|------------|
| 1 | `crates/rullur-micro-ops/src/micro_op.rs` | Define the op variant (if new) |
| 2 | `crates/rullur-cpu/src/ops.rs` | Implement the computation |
| 3 | `crates/rullur-cpu/src/backend.rs` | Add the executor method |
| 4 | `crates/rullur-cpu/src/backend.rs` | Add the match arm |

### Step 1: Define the Op (if new)

If the micro-op does not exist yet, add a variant to `MicroOpType` in `crates/rullur-micro-ops/src/micro_op.rs`:

```rust
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub enum MicroOpType {
    // ... existing variants ...

    /// Your new operation
    /// Brief description of what it computes
    /// Input: [shape description]
    /// Output: [shape description]
    YourNewOp {
        param_a: usize,
        param_b: f32,
    },
}
```

Follow the conventions established by existing variants:

- Add a doc comment explaining the mathematical operation.
- Document input and output tensor shapes.
- Place the variant in the appropriate category section (Compute, Activation, Normalization, etc.).
- Only include parameters that affect the *computation*, not tensor data. Tensor data flows through `inputs` and `outputs` on the `MicroOp` struct.

### Step 2: Implement the Computation

Add the pure computation function in `crates/rullur-cpu/src/ops.rs`:

```rust
/// Your new operation: brief description
/// Input: [batch_seq, dim] (reshaped from [batch, seq, dim])
/// Output: [batch_seq, dim]
pub fn your_new_op_f32(
    input: ArrayView2<f32>,
    param_a: usize,
    param_b: f32,
) -> Array2<f32> {
    let (rows, cols) = input.dim();
    let mut output = Array2::zeros((rows, cols));

    for i in 0..rows {
        for j in 0..cols {
            // Your computation here
            output[[i, j]] = input[[i, j]] * param_b;
        }
    }

    output
}
```

Guidelines for op implementations:

- Functions in `ops.rs` are pure -- they take `ndarray` views and return `ndarray` arrays. They do not touch buffer IDs or the allocator.
- Use `ArrayView2<f32>` for inputs (borrowed, read-only) and return `Array2<f32>` for outputs (owned).
- The CPU backend reshapes 3D tensors `[batch, seq, hidden]` to 2D `[batch*seq, hidden]` before passing them to ops. Design your function accordingly.
- For SIMD-optimized versions, add them in `crates/rullur-cpu/src/simd/` and call them from `ops.rs`.

### Step 3: Add the Executor Method

Add a method on `CpuBackend` in `crates/rullur-cpu/src/backend.rs` that bridges between the `MicroOp` struct (with buffer IDs) and the pure computation function:

```rust
impl CpuBackend {
    /// Execute YourNewOp
    fn execute_your_new_op(
        &self,
        op: &MicroOp,
        buffers: &BufferMap,
    ) -> Result<()> {
        if let MicroOpType::YourNewOp { param_a, param_b } = op.op_type {
            let input_id = buffers[&op.inputs[0]];
            let out_id = buffers[&op.outputs[0]];

            let input = self.get_tensor_f32(input_id)?;

            let result = ops::your_new_op_f32(
                input.view(),
                param_a,
                param_b,
            );

            self.set_tensor_f32(out_id, result)?;

            Ok(())
        } else {
            Err(RullurError::Backend(
                "Expected YourNewOp".to_string(),
            ))
        }
    }
}
```

The pattern is always the same:

1. Destructure the `MicroOpType` variant to get parameters.
2. Look up input buffer IDs from `buffers` map.
3. Read input tensors with `self.get_tensor_f32()`.
4. Call the pure computation function from `ops.rs`.
5. Write the output tensor with `self.set_tensor_f32()`.

### Step 4: Add the Match Arm

Add an arm to the `execute_micro_op` match statement in the `Backend` impl:

```rust
impl Backend for CpuBackend {
    fn execute_micro_op(
        &self,
        op: &dyn MicroOpTrait,
        buffers: &BufferMap,
    ) -> Result<()> {
        let op = op.as_any().downcast_ref::<MicroOp>()
            .ok_or_else(|| RullurError::Backend(
                "Failed to downcast MicroOp".to_string(),
            ))?;

        match op.op_type {
            // ... existing arms ...
            MicroOpType::YourNewOp { .. } => {
                self.execute_your_new_op(op, buffers)
            }
            _ => Err(RullurError::UnsupportedOp(format!(
                "CPU backend does not support {:?} yet",
                std::mem::discriminant(&op.op_type)
            ))),
        }
    }
}
```

The match arm must appear before the `_ =>` catch-all. Place it in the appropriate section (the match statement is organized by category with comments).

## GPU Backend Patterns

GPU backends follow a similar structure but with hardware-specific details.

### CUDA Backend

CUDA ops typically use FFI to call C/C++ CUDA kernels. The pattern is:

1. Define the kernel in a `.cu` file.
2. Create a C wrapper function with `extern "C"` linkage.
3. Declare the FFI binding in `crates/rullur-cuda/src/ffi.rs`.
4. Call the FFI function from the Rust executor method.

The CUDA crate is feature-gated behind the `cuda` feature flag. Kernel compilation happens in `build.rs`.

### Metal Backend

Metal ops use compute shaders written in the Metal Shading Language (MSL). The pattern is:

1. Write the compute kernel in a `.metal` file.
2. Compile it to a Metal library in `build.rs`.
3. Create a compute pipeline state from the library function.
4. Dispatch the kernel with appropriate threadgroup sizes.

The Metal crate uses `#[cfg(target_os = "macos")]` guards and requires Xcode Command Line Tools.

### ROCm Backend

ROCm follows a similar pattern to CUDA but uses HIP instead of CUDA APIs. Kernels are written in HIP C++ and compiled with `hipcc`.

## The Backend Trait

All backends implement the `Backend` trait from `rullur-core`:

```rust
pub trait Backend {
    /// Execute a single micro-op
    fn execute_micro_op(
        &self,
        op: &dyn MicroOpTrait,
        buffers: &BufferMap,
    ) -> Result<()>;

    /// Allocate a buffer for a tensor
    fn allocate_buffer(&self, shape: &TensorShape) -> Result<BufferId>;

    /// Free a buffer
    fn free_buffer(&self, buffer_id: BufferId) -> Result<()>;

    /// Copy data into a buffer
    fn copy_to_buffer(
        &self,
        buffer_id: BufferId,
        data: &[u8],
    ) -> Result<()>;

    /// Copy data from a buffer
    fn copy_from_buffer(
        &self,
        buffer_id: BufferId,
    ) -> Result<Vec<u8>>;

    /// Get backend type
    fn backend_type(&self) -> BackendType;
}
```

The only method you modify when adding an op is `execute_micro_op`. The rest handle memory management and are already implemented.

## Testing Strategy

### Unit Tests (ops.rs)

Test the pure computation function with known inputs and expected outputs:

```rust
#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::array;

    #[test]
    fn test_your_new_op() {
        let input = array![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]];
        let result = your_new_op_f32(input.view(), 3, 2.0);

        // Check against expected values
        assert!((result[[0, 0]] - 2.0).abs() < 1e-6);
        assert!((result[[0, 1]] - 4.0).abs() < 1e-6);
    }
}
```

### Integration Tests (backend execution)

Test through the full backend pipeline: allocate buffers, fill data, execute op, read output:

```rust
#[test]
fn test_your_new_op_backend() {
    let backend = CpuBackend::new();

    // Allocate buffers
    let input_shape = TensorShape::new(vec![2, 3], DataType::F32);
    let output_shape = TensorShape::new(vec![2, 3], DataType::F32);

    let input_buf = backend.allocate_buffer(&input_shape).unwrap();
    let output_buf = backend.allocate_buffer(&output_shape).unwrap();

    // Fill input with test data
    let input_data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let input_bytes: Vec<u8> = input_data.iter()
        .flat_map(|f| f.to_le_bytes())
        .collect();
    backend.copy_to_buffer(input_buf, &input_bytes).unwrap();

    // Create the micro-op
    let op = MicroOp::new(
        0,
        MicroOpType::YourNewOp { param_a: 3, param_b: 2.0 },
    );

    // Execute
    let mut buffers = BufferMap::new();
    buffers.insert(op.inputs[0], input_buf);
    buffers.insert(op.outputs[0], output_buf);

    backend.execute_micro_op(&op, &buffers).unwrap();

    // Read and verify output
    let output_bytes = backend.copy_from_buffer(output_buf).unwrap();
    let output: Vec<f32> = output_bytes.chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    assert!((output[0] - 2.0).abs() < 1e-6);
}
```

### Graph Execution Tests

Test that a decomposer graph using your op executes end-to-end without `UnsupportedOp` errors. These are the most important tests -- they verify the full pipeline from decomposition through execution.

## Example: Adding a Pooling Op

Here is a concrete example showing how `MeanPooling` was added. This op averages hidden states across the sequence dimension.

**Micro-op definition** (`micro_op.rs`):

```rust
MeanPooling {
    seq_len: usize,
    hidden_dim: usize,
},
```

**Pure computation** (`ops.rs` -- conceptual):

```rust
pub fn mean_pooling_f32(
    input: ArrayView2<f32>,   // [seq_len, hidden_dim]
    seq_len: usize,
    hidden_dim: usize,
) -> Array2<f32> {
    let mut output = Array2::zeros((1, hidden_dim));
    for j in 0..hidden_dim {
        let sum: f32 = (0..seq_len).map(|i| input[[i, j]]).sum();
        output[[0, j]] = sum / seq_len as f32;
    }
    output
}
```

**Executor method** (`backend.rs`):

```rust
fn execute_mean_pooling(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
    if let MicroOpType::MeanPooling { seq_len, hidden_dim } = op.op_type {
        let input_id = buffers[&op.inputs[0]];
        let out_id = buffers[&op.outputs[0]];
        let input = self.get_tensor_f32(input_id)?;
        let result = ops::mean_pooling_f32(input.view(), seq_len, hidden_dim);
        self.set_tensor_f32(out_id, result)?;
        Ok(())
    } else {
        Err(RullurError::Backend("Expected MeanPooling op".to_string()))
    }
}
```

**Match arm** (`backend.rs`):

```rust
MicroOpType::MeanPooling { .. } => self.execute_mean_pooling(op, buffers),
```

The entire addition touches three locations in two files (plus the micro-op definition if the variant is new). The pattern is mechanical once you have done it once.
