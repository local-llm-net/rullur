//! Comprehensive tests for tensor parallelism
//!
//! Tests column-parallel, row-parallel, and embedding layers with different scenarios.

use approx::assert_relative_eq;
use ndarray::Array2;
use std::sync::Arc;
use tokio;

use rullur_distributed::{
    BackendConfig, CollectiveOp, ColumnParallelLinear, Device, DistributedBackend,
    DistributedTensor, NngBackend, ParallelEmbedding, ProcessGroup, RowParallelLinear,
    TensorShape,
};
use rullur_core::DataType;

/// Helper to create test backend
async fn create_test_backend(rank: usize, world_size: usize) -> NngBackend {
    let config = BackendConfig {
        rank,
        world_size,
        ..Default::default()
    };

    let mut backend = NngBackend::new(config).await.unwrap();
    backend.initialize().await.unwrap();
    backend
}

#[tokio::test]
async fn test_column_parallel_forward() {
    // Test column-parallel linear layer forward pass
    let backend = Arc::new(create_test_backend(0, 1).await);
    let group = ProcessGroup::world();

    let layer = ColumnParallelLinear::new(
        128,  // in_features
        256,  // out_features (will be split)
        true, // bias
        backend.clone(),
        group,
    )
    .unwrap();

    // Create input tensor [batch=2, in_features=128]
    let input_data = vec![1.0f32; 2 * 128];
    let input_shape = TensorShape::new(vec![2, 128], DataType::F32);
    let input = DistributedTensor::from_f32(&input_data, input_shape, Device::Cpu);

    // Forward pass
    let output = layer.forward(&input).await.unwrap();

    // Check output shape [batch=2, out_features_per_gpu=256] (world_size=1)
    assert_eq!(output.shape().dims, vec![2, 256]);
}

#[tokio::test]
async fn test_column_parallel_all_gather() {
    let backend = Arc::new(create_test_backend(0, 1).await);
    let group = ProcessGroup::world();

    let layer = ColumnParallelLinear::new(64, 128, false, backend.clone(), group)
        .unwrap();

    let input_data = vec![0.5f32; 4 * 64];
    let input_shape = TensorShape::new(vec![4, 64], DataType::F32);
    let input = DistributedTensor::from_f32(&input_data, input_shape, Device::Cpu);

    let sharded_output = layer.forward(&input).await.unwrap();

    // All-gather to get full output
    let full_output = layer.all_gather_output(&sharded_output).await.unwrap();

    // With world_size=1, should be same as sharded output
    assert_eq!(full_output.shape().dims, vec![4, 128]);
}

#[tokio::test]
async fn test_row_parallel_forward() {
    let backend = Arc::new(create_test_backend(0, 1).await);
    let group = ProcessGroup::world();

    let layer = RowParallelLinear::new(
        256,  // in_features (will be split)
        128,  // out_features
        true, // bias
        backend.clone(),
        group,
    )
    .unwrap();

    // Create input tensor [batch=2, in_features_per_gpu=256] (world_size=1)
    let input_data = vec![1.0f32; 2 * 256];
    let input_shape = TensorShape::new(vec![2, 256], DataType::F32);
    let input = DistributedTensor::from_f32(&input_data, input_shape, Device::Cpu);

    // Forward pass (includes all-reduce)
    let output = layer.forward(&input).await.unwrap();

    // Check output shape [batch=2, out_features=128]
    assert_eq!(output.shape().dims, vec![2, 128]);
}

#[tokio::test]
async fn test_row_parallel_all_reduce() {
    // Row-parallel layer includes all-reduce in forward pass
    // This test verifies it completes successfully
    let backend = Arc::new(create_test_backend(0, 1).await);
    let group = ProcessGroup::world();

    let layer = RowParallelLinear::new(128, 64, false, backend.clone(), group)
        .unwrap();

    let input_data = vec![2.0f32; 3 * 128];
    let input_shape = TensorShape::new(vec![3, 128], DataType::F32);
    let input = DistributedTensor::from_f32(&input_data, input_shape, Device::Cpu);

    let output = layer.forward(&input).await.unwrap();

    assert_eq!(output.shape().dims, vec![3, 64]);
}

#[tokio::test]
async fn test_parallel_embedding_forward() {
    let backend = Arc::new(create_test_backend(0, 1).await);
    let group = ProcessGroup::world();

    let embedding = ParallelEmbedding::new(
        1000, // vocab_size (will be split)
        128,  // hidden_size
        backend.clone(),
        group,
    )
    .unwrap();

    // Create input token IDs [batch=2, seq_len=4]
    let input_ids_data = vec![5, 10, 15, 20, 100, 200, 300, 400];
    let input_shape = TensorShape::new(vec![2, 4], DataType::F32);

    // Convert to f32 for distributed tensor (would be integers in real usage)
    let input_ids_f32: Vec<f32> = input_ids_data.iter().map(|&x| x as f32).collect();
    let input_ids = DistributedTensor::from_f32(&input_ids_f32, input_shape, Device::Cpu);

    // Forward pass (includes all-reduce)
    let embeddings = embedding.forward(&input_ids).await.unwrap();

    // Check output shape [batch=2, seq_len=4, hidden_size=128]
    assert_eq!(embeddings.shape().dims, vec![2, 4, 128]);
}

#[tokio::test]
async fn test_column_row_pipeline() {
    // Test column-parallel followed by row-parallel (typical MLP pattern)
    let backend = Arc::new(create_test_backend(0, 1).await);
    let group = ProcessGroup::world();

    // First layer: column-parallel (expand)
    let col_layer = ColumnParallelLinear::new(
        64,   // in
        256,  // out (expand)
        true,
        backend.clone(),
        group.clone(),
    )
    .unwrap();

    // Second layer: row-parallel (reduce)
    let row_layer = RowParallelLinear::new(
        256, // in (split from col_layer output)
        64,  // out (back to original size)
        true,
        backend.clone(),
        group,
    )
    .unwrap();

    // Input
    let input_data = vec![1.0f32; 2 * 64];
    let input_shape = TensorShape::new(vec![2, 64], DataType::F32);
    let input = DistributedTensor::from_f32(&input_data, input_shape, Device::Cpu);

    // Forward through both layers
    let col_output = col_layer.forward(&input).await.unwrap();
    let final_output = row_layer.forward(&col_output).await.unwrap();

    // Output should match input dimensions
    assert_eq!(final_output.shape().dims, vec![2, 64]);
}

#[tokio::test]
async fn test_different_batch_sizes() {
    let backend = Arc::new(create_test_backend(0, 1).await);
    let group = ProcessGroup::world();

    let layer = ColumnParallelLinear::new(32, 64, false, backend.clone(), group)
        .unwrap();

    // Test with different batch sizes
    for batch_size in [1, 4, 8, 16] {
        let input_data = vec![1.0f32; batch_size * 32];
        let input_shape = TensorShape::new(vec![batch_size, 32], DataType::F32);
        let input = DistributedTensor::from_f32(&input_data, input_shape, Device::Cpu);

        let output = layer.forward(&input).await.unwrap();

        assert_eq!(output.shape().dims, vec![batch_size, 64]);
    }
}

#[tokio::test]
async fn test_layer_dimension_validation() {
    let backend = Arc::new(create_test_backend(0, 1).await);
    let group = ProcessGroup::world();

    let layer = ColumnParallelLinear::new(128, 256, false, backend.clone(), group)
        .unwrap();

    // Test with incorrect input dimensions (should fail)
    let wrong_input_data = vec![1.0f32; 2 * 64]; // Wrong feature size
    let wrong_input_shape = TensorShape::new(vec![2, 64], DataType::F32);
    let wrong_input = DistributedTensor::from_f32(&wrong_input_data, wrong_input_shape, Device::Cpu);

    let result = layer.forward(&wrong_input).await;
    assert!(result.is_err());
}

#[tokio::test]
async fn test_embedding_lookup_range() {
    let backend = Arc::new(create_test_backend(0, 1).await);
    let group = ProcessGroup::world();

    let embedding = ParallelEmbedding::new(100, 32, backend.clone(), group)
        .unwrap();

    // Test with token IDs at boundaries
    let input_ids = vec![0.0, 50.0, 99.0]; // Min, mid, max token IDs
    let input_shape = TensorShape::new(vec![1, 3], DataType::F32);
    let input = DistributedTensor::from_f32(&input_ids, input_shape, Device::Cpu);

    let embeddings = embedding.forward(&input).await.unwrap();

    assert_eq!(embeddings.shape().dims, vec![1, 3, 32]);
}

#[tokio::test]
async fn test_bias_inclusion() {
    let backend = Arc::new(create_test_backend(0, 1).await);
    let group = ProcessGroup::world();

    // Layer with bias
    let layer_with_bias = ColumnParallelLinear::new(
        32,
        64,
        true, // bias
        backend.clone(),
        group.clone(),
    )
    .unwrap();

    // Layer without bias
    let layer_without_bias = ColumnParallelLinear::new(
        32,
        64,
        false, // no bias
        backend.clone(),
        group,
    )
    .unwrap();

    let input_data = vec![1.0f32; 2 * 32];
    let input_shape = TensorShape::new(vec![2, 32], DataType::F32);
    let input = DistributedTensor::from_f32(&input_data, input_shape, Device::Cpu);

    // Both should succeed (bias is optional)
    let output1 = layer_with_bias.forward(&input).await.unwrap();
    let output2 = layer_without_bias.forward(&input).await.unwrap();

    assert_eq!(output1.shape().dims, vec![2, 64]);
    assert_eq!(output2.shape().dims, vec![2, 64]);
}

#[tokio::test]
async fn test_process_group_world() {
    let backend = Arc::new(create_test_backend(0, 1).await);

    // Test using world group
    let world_group = ProcessGroup::world();

    let layer = ColumnParallelLinear::new(16, 32, false, backend.clone(), world_group)
        .unwrap();

    let input_data = vec![1.0f32; 16];
    let input_shape = TensorShape::new(vec![1, 16], DataType::F32);
    let input = DistributedTensor::from_f32(&input_data, input_shape, Device::Cpu);

    let output = layer.forward(&input).await.unwrap();
    assert_eq!(output.shape().dims, vec![1, 32]);
}

#[tokio::test]
async fn test_zero_initialization() {
    // Verify layers are initialized with zeros (can be loaded with actual weights later)
    let backend = Arc::new(create_test_backend(0, 1).await);
    let group = ProcessGroup::world();

    let layer = ColumnParallelLinear::new(8, 16, true, backend.clone(), group)
        .unwrap();

    // Input of ones
    let input_data = vec![1.0f32; 1 * 8];
    let input_shape = TensorShape::new(vec![1, 8], DataType::F32);
    let input = DistributedTensor::from_f32(&input_data, input_shape, Device::Cpu);

    let output = layer.forward(&input).await.unwrap();

    // With zero-initialized weights, output should be zero (plus zero bias)
    let output_data = output.as_f32().unwrap();
    for &val in output_data.iter() {
        assert_relative_eq!(val, 0.0, epsilon = 1e-6);
    }
}

#[tokio::test]
async fn test_collective_operations() {
    // Test that collective operations work through tensor-parallel layers
    let backend = Arc::new(create_test_backend(0, 1).await);

    // Create tensor
    let data = vec![1.0f32, 2.0, 3.0, 4.0];
    let shape = TensorShape::new(vec![2, 2], DataType::F32);
    let mut tensor = DistributedTensor::from_f32(&data, shape, Device::Cpu);

    // All-reduce (single rank is identity)
    backend
        .all_reduce(&mut tensor, CollectiveOp::Sum)
        .await
        .unwrap();

    let result = tensor.as_f32().unwrap();
    assert_eq!(result, vec![1.0, 2.0, 3.0, 4.0]);

    // Broadcast
    backend.broadcast(&mut tensor, 0).await.unwrap();
    let result2 = tensor.as_f32().unwrap();
    assert_eq!(result2, vec![1.0, 2.0, 3.0, 4.0]);
}

#[tokio::test]
async fn test_backend_name() {
    let backend = create_test_backend(0, 1).await;
    assert_eq!(backend.name(), "NNG");
}

#[tokio::test]
async fn test_rank_and_world_size() {
    let backend = create_test_backend(0, 1).await;
    assert_eq!(backend.rank(), 0);
    assert_eq!(backend.world_size(), 1);
    assert!(backend.is_master());
}

#[tokio::test]
async fn test_barrier_synchronization() {
    let backend = Arc::new(create_test_backend(0, 1).await);

    // Barrier should succeed with single rank
    backend.barrier().await.unwrap();

    // Multiple barriers
    for _ in 0..5 {
        backend.barrier().await.unwrap();
    }
}
