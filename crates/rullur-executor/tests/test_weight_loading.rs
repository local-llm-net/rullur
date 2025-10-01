//! Test weight loading and simple inference

use rullur_core::{DataType, TensorShape};
use rullur_decomposer::GraphBuilder;
use rullur_executor::InferenceSession;
use rullur_micro_ops::MicroOpType;
use rullur_model_loader::ModelWeights;
use std::sync::Arc;

#[test]
fn test_weight_loading_simple() {
    // This test validates that we can:
    // 1. Set up a simple graph with weight inputs
    // 2. Load weight data
    // 3. Set weights as inputs
    // 4. Run inference

    let backend = Arc::new(rullur_cpu::CpuBackend::new());

    // Build a simple graph: C = A @ B where B is a "weight" tensor
    let mut builder = GraphBuilder::new();

    let a_shape = TensorShape::new(vec![2, 3], DataType::F32);
    let b_shape = TensorShape::new(vec![3, 2], DataType::F32); // This will be our "weight"
    let c_shape = TensorShape::new(vec![2, 2], DataType::F32);

    let a_id = builder.alloc_tensor(a_shape);
    let b_id = builder.alloc_tensor(b_shape); // Weight tensor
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
            24,
        )
        .unwrap();

    builder.mark_inputs(vec![a_id, b_id]);
    builder.mark_outputs(vec![c_id]);

    let graph = builder.build().unwrap();
    let session = InferenceSession::new(backend, graph).unwrap();

    // Simulate loading weights (in real case, would come from ModelWeights)
    let weight_data: Vec<f32> = vec![0.1, 0.2, 0.3, 0.4, 0.5, 0.6];
    let weight_bytes: Vec<u8> = weight_data
        .iter()
        .flat_map(|&f| f.to_le_bytes())
        .collect();

    // Input data
    let input_data: Vec<f32> = vec![1.0, 1.0, 1.0, 1.0, 1.0, 1.0];
    let input_bytes: Vec<u8> = input_data
        .iter()
        .flat_map(|&f| f.to_le_bytes())
        .collect();

    // Set inputs (input + weight)
    session.set_input(0, &input_bytes).unwrap();
    session.set_input(1, &weight_bytes).unwrap(); // This is the "weight" being loaded

    // Run inference
    session.run().unwrap();

    // Get output
    let mut output_bytes = vec![0u8; 16];
    session.get_output(0, &mut output_bytes).unwrap();

    let output: Vec<f32> = output_bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();

    // Verify output is reasonable
    assert_eq!(output.len(), 4);
    for &val in &output {
        assert!(val.is_finite(), "Output should be finite");
    }

    println!("✓ Weight loading test passed!");
    println!("  Output: {:?}", output);
}
