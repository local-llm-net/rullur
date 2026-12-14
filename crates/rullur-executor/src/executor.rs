//! Graph executor

use parking_lot::RwLock;
use rullur_core::{Backend, BufferId, BufferMap, MicroOpTrait, Result, RullurError, TensorId};
use rullur_decomposer::ComputeGraph;
use std::collections::HashMap;
use std::sync::atomic::AtomicBool;
use std::sync::Arc;

/// One-shot guard so the RULLUR_DUMP_ACTIVATIONS diagnostic dumps only the
/// FIRST forward (the prefill we compare against the numpy reference), not every
/// subsequent decode step. See execute_range.
static DUMP_DONE: AtomicBool = AtomicBool::new(false);

/// Executor for compute graphs
pub struct Executor {
    /// Backend for execution
    backend: Arc<dyn Backend>,

    /// Buffer allocations (TensorId -> BufferId)
    buffers: RwLock<HashMap<TensorId, BufferId>>,
}

impl Executor {
    /// Create a new executor with the given backend
    pub fn new(backend: Arc<dyn Backend>) -> Self {
        Self {
            backend,
            buffers: RwLock::new(HashMap::new()),
        }
    }

    /// Allocate buffers for all tensors in the graph
    pub fn allocate_buffers(&self, graph: &ComputeGraph) -> Result<()> {
        let mut buffers = self.buffers.write();

        for (tensor_id, shape) in &graph.tensor_shapes {
            if !buffers.contains_key(tensor_id) {
                let buffer_id = self.backend.allocate_buffer(shape)?;
                buffers.insert(*tensor_id, buffer_id);
            }
        }

        Ok(())
    }

    /// Free all allocated buffers
    pub fn free_buffers(&self) -> Result<()> {
        let mut buffers = self.buffers.write();

        for buffer_id in buffers.values() {
            self.backend.free_buffer(*buffer_id)?;
        }

        buffers.clear();
        Ok(())
    }

    /// Get buffer ID for a tensor
    pub fn get_buffer(&self, tensor_id: TensorId) -> Result<BufferId> {
        self.buffers.read().get(&tensor_id).copied().ok_or_else(|| {
            RullurError::Backend(format!("No buffer allocated for tensor {:?}", tensor_id))
        })
    }

    /// Resize a buffer to accommodate a new shape
    ///
    /// Allocates a new buffer with the required size and replaces the existing one.
    /// This is used for KV caching where decode steps need to inject larger
    /// K/V tensors into the attention computation.
    ///
    /// Any backend-level cached forward-pass artifacts that reference the old
    /// buffer's GPU address (notably, CUDA graph captures) get evicted via
    /// `backend.clear_graph_cache()` so subsequent runs recapture against the
    /// live buffer table. Without this, a prefill that resizes input_ids
    /// from [1,1] -> [1,N] would silently leave the previously-captured
    /// decode graph referencing freed GPU memory, causing the
    /// "Host copy size mismatch" / "cudaMemcpy failed" class of bugs
    /// documented in docs/findings/KV_CACHE_AND_GRAPH_CAPTURE.md.
    pub fn resize_buffer(
        &self,
        tensor_id: TensorId,
        new_shape: &rullur_core::TensorShape,
    ) -> Result<()> {
        let new_buffer_id = self.backend.allocate_buffer(new_shape)?;

        let mut buffers = self.buffers.write();
        if let Some(old_buffer_id) = buffers.insert(tensor_id, new_buffer_id) {
            // Free the old buffer
            self.backend.free_buffer(old_buffer_id)?;
        }
        drop(buffers);

        // Drop any captured graphs that may reference the old GPU address.
        self.backend.clear_graph_cache();

        Ok(())
    }

    /// Copy data from host to device
    pub fn copy_to_device(&self, tensor_id: TensorId, data: &[u8]) -> Result<()> {
        let buffer_id = self.get_buffer(tensor_id)?;
        self.backend.copy_host_to_device(data, buffer_id)
    }

    /// Copy data from device to host
    pub fn copy_from_device(&self, tensor_id: TensorId, data: &mut [u8]) -> Result<()> {
        let buffer_id = self.get_buffer(tensor_id)?;
        self.backend.copy_device_to_host(buffer_id, data)
    }

    /// Execute a compute graph
    pub fn execute(&self, graph: &ComputeGraph) -> Result<()> {
        self.execute_range(graph, 0, graph.ops.len())
    }

    /// Execute a range of ops in the compute graph
    ///
    /// Executes ops from `start` to `end` (exclusive).
    /// Used for layer-by-layer execution with KV cache.
    pub fn execute_range(&self, graph: &ComputeGraph, start: usize, end: usize) -> Result<()> {
        if start > end || end > graph.ops.len() {
            return Err(RullurError::Backend(format!(
                "Invalid op range: {}..{} (total ops: {})",
                start,
                end,
                graph.ops.len()
            )));
        }

        // Ensure buffers are allocated
        self.allocate_buffers(graph)?;

        // Build buffer map for micro-op execution
        let buffers = self.buffers.read();
        let mut buffer_map = BufferMap::new();

        for (tensor_id, buffer_id) in buffers.iter() {
            buffer_map.insert(*tensor_id, *buffer_id);
        }

        // Activation-dump diagnostic (RULLUR_DUMP_ACTIVATIONS=1, first call only).
        // After each op, read its first output buffer back to host and log the
        // op type + L2 norm + first 6 values. Diff this op-by-op against the
        // numpy reference (gpuemu/diff_qwen_forward.py prints L0 norms) to find
        // the FIRST live op that diverges from the coherent reference forward —
        // i.e. the 3rd Qwen bug. See DECISIONS D035 / QWEN_FORWARD_NUMERICS.md.
        let dump = std::env::var("RULLUR_DUMP_ACTIVATIONS").is_ok()
            && !DUMP_DONE.swap(true, std::sync::atomic::Ordering::SeqCst);
        if dump {
            // Startup confirmation so we can verify the env reached this process.
            eprintln!(
                "DUMP_ACT armed: dumping first {} ops of the first forward",
                40.min(end - start)
            );
        }

        // Execute only the specified range of micro-ops
        for (i, micro_op) in graph.ops[start..end].iter().enumerate() {
            let op_trait: &dyn MicroOpTrait = micro_op;
            self.backend.execute_micro_op(op_trait, &buffer_map)?;

            if dump && (start + i) < 40 {
                self.backend.synchronize().ok();
                if let Some(&out_tid) = micro_op.outputs.first() {
                    if let (Some(&buf), Some(shape)) =
                        (buffer_map.get(&out_tid), graph.tensor_shapes.get(&out_tid))
                    {
                        let n = shape.size_bytes();
                        let mut bytes = vec![0u8; n];
                        if self.backend.copy_device_to_host(buf, &mut bytes).is_ok() {
                            // Interpret as f32 (the serving forward is F32).
                            let floats: Vec<f32> = bytes
                                .as_chunks::<4>()
                                .0
                                .iter()
                                .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
                                .collect();
                            let norm: f64 = floats
                                .iter()
                                .map(|&v| (v as f64) * (v as f64))
                                .sum::<f64>()
                                .sqrt();
                            let head: Vec<f32> = floats.iter().take(6).copied().collect();
                            // Short op name: the Debug variant up to the first
                            // '{'/'(' (drops the field payload).
                            let dbg = format!("{:?}", micro_op.op_type);
                            let op_name = dbg.split([' ', '{', '(']).next().unwrap_or(&dbg);
                            // eprintln! (not tracing) so the line ALWAYS reaches
                            // stderr regardless of the serving log-level filter
                            // (the executor crate's tracing INFO was filtered out
                            // in the first dump cell). The payload captures stderr.
                            eprintln!(
                                "DUMP_ACT op={} idx={} out_tid={:?} dims={:?} norm={:.6} head={:?}",
                                op_name,
                                start + i,
                                out_tid,
                                shape.dims,
                                norm,
                                head
                            );
                        }
                    }
                }
            }
        }

        // Synchronize backend
        self.backend.synchronize()?;

        Ok(())
    }

    /// Get the backend
    pub fn backend(&self) -> &Arc<dyn Backend> {
        &self.backend
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_core::{BackendType, DataType, TensorShape};
    use rullur_decomposer::GraphBuilder;
    use rullur_micro_ops::MicroOpType;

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
        fn as_any(&self) -> &dyn std::any::Any {
            self
        }

        fn execute_micro_op(&self, _op: &dyn MicroOpTrait, _buffers: &BufferMap) -> Result<()> {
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

        fn copy_buffer(&self, src: BufferId, dst: BufferId, size: usize) -> Result<()> {
            let buffers = self.buffers.read();
            let src_data = buffers
                .get(&src)
                .ok_or_else(|| RullurError::Backend("Source buffer not found".to_string()))?;

            if size > src_data.len() {
                return Err(RullurError::Backend("Copy size too large".to_string()));
            }

            drop(buffers);

            let data = self.buffers.read()[&src][..size].to_vec();
            self.buffers.write().get_mut(&dst).unwrap()[..size].copy_from_slice(&data);

            Ok(())
        }

        fn copy_host_to_device(&self, src: &[u8], dst: BufferId) -> Result<()> {
            let mut buffers = self.buffers.write();
            let buffer = buffers
                .get_mut(&dst)
                .ok_or_else(|| RullurError::Backend("Buffer not found".to_string()))?;

            if src.len() > buffer.len() {
                return Err(RullurError::Backend(
                    "Data too large for buffer".to_string(),
                ));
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
            1024 * 1024 * 1024 // 1GB
        }

        fn free_memory(&self) -> usize {
            self.total_memory()
        }
    }

    #[test]
    fn test_executor_creation() {
        let backend = Arc::new(MockBackend::new());
        let executor = Executor::new(backend);

        assert_eq!(executor.backend().backend_type(), BackendType::Cpu);
    }

    #[test]
    fn test_buffer_allocation() {
        let backend = Arc::new(MockBackend::new());
        let executor = Executor::new(backend);

        let mut builder = GraphBuilder::new();
        let shape = TensorShape::new(vec![10, 10], DataType::F32);
        let tensor_id = builder.alloc_tensor(shape);

        executor.allocate_buffers(builder.graph_mut()).unwrap();

        // Should be able to get buffer
        let buffer_id = executor.get_buffer(tensor_id);
        assert!(buffer_id.is_ok());

        // Cleanup
        executor.free_buffers().unwrap();
    }

    #[test]
    fn test_simple_graph_execution() {
        let backend = Arc::new(MockBackend::new());
        let executor = Executor::new(backend);

        let mut builder = GraphBuilder::new();

        // Create a simple GEMM operation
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

        // Execute the graph
        executor.execute(&graph).unwrap();

        // Cleanup
        executor.free_buffers().unwrap();
    }

    #[test]
    fn test_data_transfer() {
        let backend = Arc::new(MockBackend::new());
        let executor = Executor::new(backend);

        let mut builder = GraphBuilder::new();
        let shape = TensorShape::new(vec![4], DataType::F32);
        let tensor_id = builder.alloc_tensor(shape);

        executor.allocate_buffers(builder.graph_mut()).unwrap();

        // Copy data to device
        let data = vec![1u8, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16];
        executor.copy_to_device(tensor_id, &data).unwrap();

        // Copy data back
        let mut result = vec![0u8; 16];
        executor.copy_from_device(tensor_id, &mut result).unwrap();

        assert_eq!(data, result);

        // Cleanup
        executor.free_buffers().unwrap();
    }
}
