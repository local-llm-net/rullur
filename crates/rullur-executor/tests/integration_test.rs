//! End-to-end integration tests

use rullur_core::{DataType, TensorShape};
use rullur_decomposer::GraphBuilder;
use rullur_executor::InferenceSession;
use rullur_micro_ops::MicroOpType;
use std::sync::Arc;

#[test]
fn test_cpu_matrix_multiply() {
    // Create CPU backend
    let backend = Arc::new(rullur_cpu::CpuBackend::new());

    // Build a simple GEMM graph: C = A @ B
    // A: [2, 3], B: [3, 2], C: [2, 2]
    let mut builder = GraphBuilder::new();

    let a_shape = TensorShape::new(vec![2, 3], DataType::F32);
    let b_shape = TensorShape::new(vec![3, 2], DataType::F32);
    let c_shape = TensorShape::new(vec![2, 2], DataType::F32);

    let a_id = builder.alloc_tensor(a_shape);
    let b_id = builder.alloc_tensor(b_shape);
    let c_id = builder.alloc_tensor(c_shape);

    builder
        .add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: 2,
                n: 2,
                k: 3,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![a_id, b_id],
            vec![c_id],
            24, // 2 * 2 * 3 * 2
        )
        .unwrap();

    builder.mark_inputs(vec![a_id, b_id]);
    builder.mark_outputs(vec![c_id]);

    let graph = builder.build().unwrap();

    // Create session
    let session = InferenceSession::new(backend, graph).unwrap();

    // Prepare input data
    // A = [[1, 2, 3],
    //      [4, 5, 6]]
    let a_data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let a_bytes: Vec<u8> = a_data.iter().flat_map(|&f| f.to_le_bytes()).collect();

    // B = [[1, 2],
    //      [3, 4],
    //      [5, 6]]
    let b_data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
    let b_bytes: Vec<u8> = b_data.iter().flat_map(|&f| f.to_le_bytes()).collect();

    // Set inputs
    session.set_input(0, &a_bytes).unwrap();
    session.set_input(1, &b_bytes).unwrap();

    // Run inference
    session.run().unwrap();

    // Get output
    let mut c_bytes = vec![0u8; 16]; // 2x2 f32 = 16 bytes
    session.get_output(0, &mut c_bytes).unwrap();

    // Convert bytes back to f32
    let c_result: Vec<f32> = c_bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();

    // Expected: C = A @ B
    // [[1*1 + 2*3 + 3*5, 1*2 + 2*4 + 3*6],
    //  [4*1 + 5*3 + 6*5, 4*2 + 5*4 + 6*6]]
    // = [[22, 28],
    //    [49, 64]]
    assert!(
        (c_result[0] - 22.0).abs() < 1e-4,
        "C[0,0] = {}",
        c_result[0]
    );
    assert!(
        (c_result[1] - 28.0).abs() < 1e-4,
        "C[0,1] = {}",
        c_result[1]
    );
    assert!(
        (c_result[2] - 49.0).abs() < 1e-4,
        "C[1,0] = {}",
        c_result[2]
    );
    assert!(
        (c_result[3] - 64.0).abs() < 1e-4,
        "C[1,1] = {}",
        c_result[3]
    );

    println!("✓ CPU matrix multiply test passed!");
    println!("  Result: {:?}", c_result);
}

#[test]
fn test_cpu_rms_norm() {
    // Create CPU backend
    let backend = Arc::new(rullur_cpu::CpuBackend::new());

    // Build RMSNorm graph
    let mut builder = GraphBuilder::new();

    let input_shape = TensorShape::new(vec![2, 4], DataType::F32);
    let output_shape = TensorShape::new(vec![2, 4], DataType::F32);

    let input_id = builder.alloc_tensor(input_shape);
    let output_id = builder.alloc_tensor(output_shape);

    builder
        .add_op(
            MicroOpType::RmsNorm {
                eps: 1e-5,
                hidden_size: 4,
            },
            vec![input_id],
            vec![output_id],
            40, // approximate
        )
        .unwrap();

    builder.mark_inputs(vec![input_id]);
    builder.mark_outputs(vec![output_id]);

    let graph = builder.build().unwrap();

    // Create session
    let session = InferenceSession::new(backend, graph).unwrap();

    // Input: [[1, 2, 3, 4],
    //         [2, 4, 6, 8]]
    let input_data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0];
    let input_bytes: Vec<u8> = input_data.iter().flat_map(|&f| f.to_le_bytes()).collect();

    session.set_input(0, &input_bytes).unwrap();

    // Run inference
    session.run().unwrap();

    // Get output
    let mut output_bytes = vec![0u8; 32]; // 2x4 f32 = 32 bytes
    session.get_output(0, &mut output_bytes).unwrap();

    let output: Vec<f32> = output_bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();

    // Check that RMS is approximately 1 for each row
    for row_idx in 0..2 {
        let row = &output[row_idx * 4..(row_idx + 1) * 4];
        let rms_squared: f32 = row.iter().map(|&v| v * v).sum::<f32>() / 4.0;
        let rms = rms_squared.sqrt();
        assert!(
            (rms - 1.0).abs() < 1e-3,
            "RMS of row {} should be ~1.0, got {}",
            row_idx,
            rms
        );
    }

    println!("✓ CPU RMS norm test passed!");
    println!("  Output: {:?}", output);
}

#[test]
fn test_cpu_swiglu() {
    // Create CPU backend
    let backend = Arc::new(rullur_cpu::CpuBackend::new());

    // Build SwiGLU graph
    let mut builder = GraphBuilder::new();

    let shape = TensorShape::new(vec![2, 3], DataType::F32);

    let gate_id = builder.alloc_tensor(shape.clone());
    let up_id = builder.alloc_tensor(shape.clone());
    let output_id = builder.alloc_tensor(shape);

    builder
        .add_op(
            MicroOpType::Swiglu,
            vec![gate_id, up_id],
            vec![output_id],
            60, // approximate
        )
        .unwrap();

    builder.mark_inputs(vec![gate_id, up_id]);
    builder.mark_outputs(vec![output_id]);

    let graph = builder.build().unwrap();

    // Create session
    let session = InferenceSession::new(backend, graph).unwrap();

    // Gate: [[0, 1, 2],
    //        [3, 4, 5]]
    let gate_data: Vec<f32> = vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    let gate_bytes: Vec<u8> = gate_data.iter().flat_map(|&f| f.to_le_bytes()).collect();

    // Up: [[1, 1, 1],
    //      [1, 1, 1]]
    let up_data: Vec<f32> = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let up_bytes: Vec<u8> = up_data.iter().flat_map(|&f| f.to_le_bytes()).collect();

    session.set_input(0, &gate_bytes).unwrap();
    session.set_input(1, &up_bytes).unwrap();

    // Run inference
    session.run().unwrap();

    // Get output
    let mut output_bytes = vec![0u8; 24]; // 2x3 f32 = 24 bytes
    session.get_output(0, &mut output_bytes).unwrap();

    let output: Vec<f32> = output_bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();

    // SwiGLU(x) = swish(gate) * up
    // swish(x) = x * sigmoid(x)
    // All values should be reasonable (between 0 and up values)
    for &val in &output {
        assert!(
            val >= 0.0 && val <= 6.0,
            "Output value {} out of range",
            val
        );
    }

    println!("✓ CPU SwiGLU test passed!");
    println!("  Output: {:?}", output);
}
