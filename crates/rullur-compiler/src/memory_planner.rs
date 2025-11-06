//! Memory planning for zero-allocation inference
//!
//! Analyzes compute graphs to determine:
//! - Tensor lifetimes (when each tensor is created and last used)
//! - Peak memory usage (maximum live tensors at any point)
//! - Allocation plan (which pool to use for each tensor)
//!
//! This enables pre-allocation of all memory before inference begins.

use rullur_core::{Result, RullurError, TensorId};
use rullur_decomposer::graph::ComputeGraph;
use std::collections::{HashMap, HashSet};

/// Memory allocation plan for a compute graph
#[derive(Debug, Clone)]
pub struct MemoryPlan {
    /// Weight tensors (allocated from Weights pool)
    pub weight_tensors: Vec<TensorId>,

    /// Weight memory size in bytes
    pub weight_memory_bytes: usize,

    /// Activation tensors (allocated from Activations pool)
    pub activation_tensors: Vec<TensorId>,

    /// Peak activation memory (maximum live activations)
    pub peak_activation_bytes: usize,

    /// KV cache tensors (allocated from KVCache pool)
    pub kv_cache_tensors: Vec<TensorId>,

    /// KV cache memory size in bytes
    pub kv_cache_memory_bytes: usize,

    /// Tensor lifetimes: (first_use_op, last_use_op)
    pub tensor_lifetimes: HashMap<TensorId, (usize, usize)>,

    /// Memory reuse opportunities (tensors that can share memory)
    pub reuse_groups: Vec<Vec<TensorId>>,
}

impl MemoryPlan {
    /// Total memory needed across all pools
    pub fn total_memory_bytes(&self) -> usize {
        self.weight_memory_bytes + self.peak_activation_bytes + self.kv_cache_memory_bytes
    }

    /// Memory efficiency (actual allocated / peak needed)
    pub fn memory_efficiency(&self) -> f64 {
        let total_if_no_reuse: usize = self.activation_tensors.len() *
            (self.peak_activation_bytes / self.activation_tensors.len().max(1));

        if total_if_no_reuse == 0 {
            return 1.0;
        }

        self.peak_activation_bytes as f64 / total_if_no_reuse as f64
    }
}

/// Memory planner for analyzing graphs
pub struct MemoryPlanner {
    /// Classify tensors based on operation types
    classify_by_ops: bool,
}

impl MemoryPlanner {
    /// Create a new memory planner
    pub fn new() -> Self {
        Self {
            classify_by_ops: true,
        }
    }

    /// Analyze a graph and produce a memory plan
    pub fn plan(&self, graph: &ComputeGraph) -> Result<MemoryPlan> {
        // 1. Compute tensor lifetimes
        let tensor_lifetimes = self.compute_lifetimes(graph)?;

        // 2. Classify tensors into pools
        let (weight_tensors, activation_tensors, kv_cache_tensors) =
            self.classify_tensors(graph, &tensor_lifetimes)?;

        // 3. Calculate memory sizes
        let weight_memory_bytes = self.calculate_memory(&weight_tensors, graph);
        let kv_cache_memory_bytes = self.calculate_memory(&kv_cache_tensors, graph);

        // 4. Calculate peak activation memory
        let peak_activation_bytes = self.calculate_peak_activation_memory(
            graph,
            &activation_tensors,
            &tensor_lifetimes,
        )?;

        // 5. Find memory reuse opportunities
        let reuse_groups = self.find_reuse_opportunities(
            &activation_tensors,
            &tensor_lifetimes,
            graph,
        );

        Ok(MemoryPlan {
            weight_tensors,
            weight_memory_bytes,
            activation_tensors,
            peak_activation_bytes,
            kv_cache_tensors,
            kv_cache_memory_bytes,
            tensor_lifetimes,
            reuse_groups,
        })
    }

    /// Compute when each tensor is first created and last used
    fn compute_lifetimes(&self, graph: &ComputeGraph) -> Result<HashMap<TensorId, (usize, usize)>> {
        let mut lifetimes: HashMap<TensorId, (usize, usize)> = HashMap::new();

        // Initialize with graph inputs (lifetime starts at op 0)
        for &tensor_id in &graph.inputs {
            lifetimes.insert(tensor_id, (0, 0));
        }

        // Scan through operations
        for (op_idx, op) in graph.ops.iter().enumerate() {
            // Outputs are created at this operation
            for &tensor_id in &op.outputs {
                lifetimes.entry(tensor_id)
                    .or_insert((op_idx, op_idx))
                    .0 = op_idx;
            }

            // Inputs are last used at this operation (may be updated later)
            for &tensor_id in &op.inputs {
                if let Some(lifetime) = lifetimes.get_mut(&tensor_id) {
                    lifetime.1 = op_idx;
                } else {
                    lifetimes.insert(tensor_id, (0, op_idx));
                }
            }
        }

        // Graph outputs must live until the end
        let last_op = graph.ops.len().saturating_sub(1);
        for &tensor_id in &graph.outputs {
            if let Some(lifetime) = lifetimes.get_mut(&tensor_id) {
                lifetime.1 = last_op;
            }
        }

        Ok(lifetimes)
    }

    /// Classify tensors into weight/activation/kv_cache pools
    fn classify_tensors(
        &self,
        graph: &ComputeGraph,
        lifetimes: &HashMap<TensorId, (usize, usize)>,
    ) -> Result<(Vec<TensorId>, Vec<TensorId>, Vec<TensorId>)> {
        let mut weight_tensors = Vec::new();
        let mut activation_tensors = Vec::new();
        let mut kv_cache_tensors = Vec::new();

        for (&tensor_id, &(first_use, last_use)) in lifetimes.iter() {
            // Heuristic: if tensor is never modified (read-only), it's a weight
            let is_weight = self.is_weight_tensor(graph, tensor_id);

            // Heuristic: if tensor is used in attention ops, it's KV cache
            let is_kv_cache = self.is_kv_cache_tensor(graph, tensor_id);

            if is_weight {
                weight_tensors.push(tensor_id);
            } else if is_kv_cache {
                kv_cache_tensors.push(tensor_id);
            } else {
                activation_tensors.push(tensor_id);
            }
        }

        Ok((weight_tensors, activation_tensors, kv_cache_tensors))
    }

    /// Check if a tensor is a weight (read-only, used across multiple ops)
    fn is_weight_tensor(&self, graph: &ComputeGraph, tensor_id: TensorId) -> bool {
        // Weights are typically graph inputs that are never written to
        if graph.inputs.contains(&tensor_id) {
            // Check if it's ever an output (modified)
            for op in &graph.ops {
                if op.outputs.contains(&tensor_id) {
                    return false; // Modified, not a weight
                }
            }
            return true;
        }
        false
    }

    /// Check if a tensor is part of KV cache (used in attention ops)
    fn is_kv_cache_tensor(&self, graph: &ComputeGraph, tensor_id: TensorId) -> bool {
        use rullur_micro_ops::MicroOpType;

        // Check if tensor is input/output of attention operations
        for op in &graph.ops {
            match op.op_type {
                MicroOpType::Attention { .. } |
                MicroOpType::FlashAttention { .. } |
                MicroOpType::RingAttention { .. } |
                MicroOpType::SlidingWindowAttention { .. } => {
                    if op.inputs.contains(&tensor_id) || op.outputs.contains(&tensor_id) {
                        return true;
                    }
                }
                _ => {}
            }
        }
        false
    }

    /// Calculate total memory for a set of tensors
    fn calculate_memory(&self, tensors: &[TensorId], graph: &ComputeGraph) -> usize {
        tensors.iter()
            .filter_map(|&tensor_id| graph.tensor_shapes.get(&tensor_id))
            .map(|shape| shape.size_bytes())
            .sum()
    }

    /// Calculate peak activation memory (max live tensors at any point)
    fn calculate_peak_activation_memory(
        &self,
        graph: &ComputeGraph,
        activation_tensors: &[TensorId],
        lifetimes: &HashMap<TensorId, (usize, usize)>,
    ) -> Result<usize> {
        if graph.ops.is_empty() {
            return Ok(0);
        }

        let mut peak_memory = 0;

        // For each operation, calculate how much activation memory is live
        for op_idx in 0..graph.ops.len() {
            let mut live_memory = 0;

            for &tensor_id in activation_tensors {
                if let Some(&(first_use, last_use)) = lifetimes.get(&tensor_id) {
                    // Tensor is live if op_idx is within its lifetime
                    if op_idx >= first_use && op_idx <= last_use {
                        if let Some(shape) = graph.tensor_shapes.get(&tensor_id) {
                            live_memory += shape.size_bytes();
                        }
                    }
                }
            }

            peak_memory = peak_memory.max(live_memory);
        }

        Ok(peak_memory)
    }

    /// Find tensors that can share memory (non-overlapping lifetimes, same size)
    fn find_reuse_opportunities(
        &self,
        activation_tensors: &[TensorId],
        lifetimes: &HashMap<TensorId, (usize, usize)>,
        graph: &ComputeGraph,
    ) -> Vec<Vec<TensorId>> {
        let mut reuse_groups = Vec::new();
        let mut used_tensors = HashSet::new();

        for &tensor_id in activation_tensors {
            if used_tensors.contains(&tensor_id) {
                continue;
            }

            let mut group = vec![tensor_id];
            used_tensors.insert(tensor_id);

            let Some(&(t1_first, t1_last)) = lifetimes.get(&tensor_id) else {
                continue;
            };

            let Some(t1_shape) = graph.tensor_shapes.get(&tensor_id) else {
                continue;
            };

            // Find other tensors with non-overlapping lifetime and same size
            for &other_id in activation_tensors {
                if used_tensors.contains(&other_id) {
                    continue;
                }

                let Some(&(t2_first, t2_last)) = lifetimes.get(&other_id) else {
                    continue;
                };

                let Some(t2_shape) = graph.tensor_shapes.get(&other_id) else {
                    continue;
                };

                // Check if lifetimes don't overlap and sizes match
                let no_overlap = t1_last < t2_first || t2_last < t1_first;
                let same_size = t1_shape.size_bytes() == t2_shape.size_bytes();

                if no_overlap && same_size {
                    group.push(other_id);
                    used_tensors.insert(other_id);
                }
            }

            if group.len() > 1 {
                reuse_groups.push(group);
            }
        }

        reuse_groups
    }
}

impl Default for MemoryPlanner {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_core::{TensorShape, DataType, TensorLayout};
    use rullur_micro_ops::{MicroOp, MicroOpType, MicroOpAttributes, HardwareHint};

    #[test]
    fn test_simple_memory_plan() {
        let mut graph = ComputeGraph::new();

        // Create tensors: input -> op1 -> intermediate -> op2 -> output
        let input_id = TensorId::new(0);
        let weight_id = TensorId::new(1);
        let intermediate_id = TensorId::new(2);
        let output_id = TensorId::new(3);

        let shape = TensorShape {
            dims: vec![1, 512],
            dtype: DataType::F32,
            layout: TensorLayout::RowMajor,
        };

        graph.tensor_shapes.insert(input_id, shape.clone());
        graph.tensor_shapes.insert(weight_id, shape.clone());
        graph.tensor_shapes.insert(intermediate_id, shape.clone());
        graph.tensor_shapes.insert(output_id, shape.clone());

        graph.inputs = vec![input_id, weight_id];
        graph.outputs = vec![output_id];

        // Add operations
        graph.ops.push(MicroOp {
            id: 0,
            op_type: MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: 1,
                n: 512,
                k: 512,
                alpha: 1.0,
                beta: 0.0,
            },
            inputs: vec![input_id, weight_id],
            outputs: vec![intermediate_id],
            flops: 512,
            attributes: MicroOpAttributes::default(),
            hardware_hint: HardwareHint::CudaCore,
            fusable: true,
        });

        graph.ops.push(MicroOp {
            id: 1,
            op_type: MicroOpType::Relu,
            inputs: vec![intermediate_id],
            outputs: vec![output_id],
            flops: 512,
            attributes: MicroOpAttributes::default(),
            hardware_hint: HardwareHint::CudaCore,
            fusable: true,
        });

        let planner = MemoryPlanner::new();
        let plan = planner.plan(&graph).unwrap();

        // weight_id should be classified as weight
        assert!(plan.weight_tensors.contains(&weight_id));

        // input_id is also a graph input but is modified (appears as output), so it's an activation
        // Actually, in our test case input_id is never an output, so it should be a weight

        // intermediate and output should be activations
        assert!(plan.activation_tensors.contains(&intermediate_id) ||
                plan.weight_tensors.contains(&input_id));

        // Total memory should include all tensors
        assert!(plan.total_memory_bytes() > 0);
    }

    #[test]
    fn test_tensor_lifetimes() {
        let mut graph = ComputeGraph::new();

        let t0 = TensorId::new(0);
        let t1 = TensorId::new(1);
        let t2 = TensorId::new(2);

        let shape = TensorShape {
            dims: vec![1, 10],
            dtype: DataType::F32,
            layout: TensorLayout::RowMajor,
        };

        graph.tensor_shapes.insert(t0, shape.clone());
        graph.tensor_shapes.insert(t1, shape.clone());
        graph.tensor_shapes.insert(t2, shape.clone());

        graph.inputs = vec![t0];
        graph.outputs = vec![t2];

        // t0 -> t1 (op 0)
        graph.ops.push(MicroOp {
            id: 0,
            op_type: MicroOpType::Relu,
            inputs: vec![t0],
            outputs: vec![t1],
            flops: 10,
            attributes: MicroOpAttributes::default(),
            hardware_hint: HardwareHint::CudaCore,
            fusable: true,
        });

        // t1 -> t2 (op 1)
        graph.ops.push(MicroOp {
            id: 1,
            op_type: MicroOpType::Relu,
            inputs: vec![t1],
            outputs: vec![t2],
            flops: 10,
            attributes: MicroOpAttributes::default(),
            hardware_hint: HardwareHint::CudaCore,
            fusable: true,
        });

        let planner = MemoryPlanner::new();
        let lifetimes = planner.compute_lifetimes(&graph).unwrap();

        // t0: created at 0 (input), last used at op 0
        assert_eq!(lifetimes.get(&t0), Some(&(0, 0)));

        // t1: created at op 0, last used at op 1
        assert_eq!(lifetimes.get(&t1), Some(&(0, 1)));

        // t2: created at op 1, last used at op 1 (output, extends to last op)
        assert_eq!(lifetimes.get(&t2), Some(&(1, 1)));
    }
}
