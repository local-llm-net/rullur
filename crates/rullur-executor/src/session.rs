//! Inference session management

use rullur_core::{Backend, Result, TensorId};
use rullur_decomposer::ComputeGraph;
use std::sync::Arc;

use crate::executor::Executor;

/// Inference session for stateful execution
pub struct InferenceSession {
    /// Executor
    executor: Executor,

    /// Compute graph
    graph: ComputeGraph,

    /// Input tensor IDs
    input_ids: Vec<TensorId>,

    /// Output tensor IDs
    output_ids: Vec<TensorId>,
}

impl InferenceSession {
    /// Create a new inference session
    pub fn new(backend: Arc<dyn Backend>, graph: ComputeGraph) -> Result<Self> {
        let executor = Executor::new(backend);

        // Allocate buffers upfront
        executor.allocate_buffers(&graph)?;

        let input_ids = graph.inputs.clone();
        let output_ids = graph.outputs.clone();

        Ok(Self {
            executor,
            graph,
            input_ids,
            output_ids,
        })
    }

    /// Set input data
    pub fn set_input(&self, index: usize, data: &[u8]) -> Result<()> {
        let tensor_id = self.input_ids.get(index).ok_or_else(|| {
            rullur_core::RullurError::InvalidRequest(format!("Input index {} out of bounds", index))
        })?;

        self.executor.copy_to_device(*tensor_id, data)
    }

    /// Get output data
    pub fn get_output(&self, index: usize, data: &mut [u8]) -> Result<()> {
        let tensor_id = self.output_ids.get(index).ok_or_else(|| {
            rullur_core::RullurError::InvalidRequest(format!(
                "Output index {} out of bounds",
                index
            ))
        })?;

        self.executor.copy_from_device(*tensor_id, data)
    }

    /// Run inference
    pub fn run(&self) -> Result<()> {
        self.executor.execute(&self.graph)
    }

    /// Get input tensor IDs
    pub fn input_ids(&self) -> &[TensorId] {
        &self.input_ids
    }

    /// Get output tensor IDs
    pub fn output_ids(&self) -> &[TensorId] {
        &self.output_ids
    }

    /// Get the compute graph
    pub fn graph(&self) -> &ComputeGraph {
        &self.graph
    }

    /// Set tensor data for a specific tensor ID
    /// This is primarily used for loading model weights
    pub fn set_tensor_data(&self, tensor_id: TensorId, data: &[u8]) -> Result<()> {
        self.executor.copy_to_device(tensor_id, data)
    }

    /// Get tensor data for a specific tensor ID
    pub fn get_tensor_data(&self, tensor_id: TensorId, data: &mut [u8]) -> Result<()> {
        self.executor.copy_from_device(tensor_id, data)
    }
}

impl Drop for InferenceSession {
    fn drop(&mut self) {
        // Free all buffers when session is dropped
        let _ = self.executor.free_buffers();
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use parking_lot::RwLock;
    use rullur_core::{
        BackendType, BufferId, BufferMap, DataType, MicroOpTrait, RullurError, TensorShape,
    };
    use rullur_decomposer::GraphBuilder;
    use rullur_micro_ops::MicroOpType;
    use std::collections::HashMap;

    // Mock backend for testing
    struct MockBackend {
        buffers: RwLock<HashMap<BufferId, Vec<u8>>>,
        next_id: RwLock<u64>,
    }

    impl MockBackend {
        fn new() -> Self {
            Self {
                buffers: RwLock::new(HashMap::new()),
                next_id: RwLock::new(0),
            }
        }
    }

    impl Backend for MockBackend {
        fn execute_micro_op(
            &self,
            _op: &dyn MicroOpTrait,
            _buffers: &BufferMap,
        ) -> Result<()> {
            Ok(())
        }

        fn allocate_buffer(&self, shape: &TensorShape) -> Result<BufferId> {
            let mut next_id = self.next_id.write();
            let id = BufferId(*next_id);
            *next_id += 1;

            let mut buffers = self.buffers.write();
            buffers.insert(id, vec![0u8; shape.size_bytes()]);

            Ok(id)
        }

        fn free_buffer(&self, buffer_id: BufferId) -> Result<()> {
            self.buffers.write().remove(&buffer_id);
            Ok(())
        }

        fn synchronize(&self) -> Result<()> {
            Ok(())
        }

        fn copy_buffer(&self, _src: BufferId, _dst: BufferId, _size: usize) -> Result<()> {
            Ok(())
        }

        fn copy_host_to_device(&self, src: &[u8], dst: BufferId) -> Result<()> {
            let mut buffers = self.buffers.write();
            let buffer = buffers
                .get_mut(&dst)
                .ok_or_else(|| RullurError::Backend("Buffer not found".to_string()))?;

            if src.len() > buffer.len() {
                return Err(RullurError::Backend("Data too large for buffer".to_string()));
            }

            buffer[..src.len()].copy_from_slice(src);
            Ok(())
        }

        fn copy_device_to_host(&self, src: BufferId, dst: &mut [u8]) -> Result<()> {
            let buffers = self.buffers.read();
            let buffer = buffers
                .get(&src)
                .ok_or_else(|| RullurError::Backend("Buffer not found".to_string()))?;

            if dst.len() < buffer.len() {
                return Err(RullurError::Backend(
                    "Destination buffer too small".to_string(),
                ));
            }

            dst[..buffer.len()].copy_from_slice(buffer);
            Ok(())
        }

        fn backend_type(&self) -> BackendType {
            BackendType::Cpu
        }

        fn total_memory(&self) -> usize {
            1024 * 1024 * 1024
        }

        fn free_memory(&self) -> usize {
            self.total_memory()
        }
    }

    #[test]
    fn test_session_creation() {
        let backend = Arc::new(MockBackend::new());

        let mut builder = GraphBuilder::new();
        let input_shape = TensorShape::new(vec![1, 10], DataType::F32);
        let output_shape = TensorShape::new(vec![1, 10], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let output = builder.alloc_tensor(output_shape);

        builder.mark_inputs(vec![input]);
        builder.mark_outputs(vec![output]);

        let graph = builder.build().unwrap();

        let session = InferenceSession::new(backend, graph).unwrap();

        assert_eq!(session.input_ids().len(), 1);
        assert_eq!(session.output_ids().len(), 1);
    }

    #[test]
    fn test_session_execution() {
        let backend = Arc::new(MockBackend::new());

        let mut builder = GraphBuilder::new();

        let input_shape = TensorShape::new(vec![1, 10], DataType::F32);
        let weight_shape = TensorShape::new(vec![10, 20], DataType::F32);
        let output_shape = TensorShape::new(vec![1, 20], DataType::F32);

        let input = builder.alloc_tensor(input_shape);
        let weight = builder.alloc_tensor(weight_shape);
        let output = builder.alloc_tensor(output_shape);

        builder
            .add_op(
                MicroOpType::Gemm {
                    trans_a: false,
                    trans_b: false,
                    m: 1,
                    n: 20,
                    k: 10,
                    alpha: 1.0,
                    beta: 0.0,
                },
                vec![input, weight],
                vec![output],
                400,
            )
            .unwrap();

        builder.mark_inputs(vec![input, weight]);
        builder.mark_outputs(vec![output]);

        let graph = builder.build().unwrap();

        let session = InferenceSession::new(backend, graph).unwrap();

        // Set inputs
        let input_data = vec![0u8; 40]; // 1x10 f32
        let weight_data = vec![0u8; 800]; // 10x20 f32

        session.set_input(0, &input_data).unwrap();
        session.set_input(1, &weight_data).unwrap();

        // Run inference
        session.run().unwrap();

        // Get output
        let mut output_data = vec![0u8; 80]; // 1x20 f32
        session.get_output(0, &mut output_data).unwrap();
    }
}
