//! Graph analysis utilities

use rullur_core::TensorId;
use rullur_decomposer::graph::ComputeGraph;
use std::collections::{HashMap, HashSet};

/// Analyze a computation graph
pub struct GraphAnalyzer;

impl GraphAnalyzer {
    /// Count total FLOPs in the graph
    pub fn count_flops(graph: &ComputeGraph) -> u64 {
        graph.ops.iter().map(|op| op.flops).sum()
    }

    /// Count number of operations by type
    pub fn count_op_types(graph: &ComputeGraph) -> HashMap<String, usize> {
        let mut counts = HashMap::new();

        for op in &graph.ops {
            let op_name = format!("{:?}", op.op_type);
            *counts.entry(op_name).or_insert(0) += 1;
        }

        counts
    }

    /// Find the critical path (longest dependency chain)
    pub fn find_critical_path(graph: &ComputeGraph) -> Vec<usize> {
        let deps = Self::build_dependency_graph(graph);

        let mut longest_path = Vec::new();
        let mut max_length = 0;

        // Try starting from each operation
        for i in 0..graph.ops.len() {
            let path = Self::find_longest_path_from(i, &deps);
            if path.len() > max_length {
                max_length = path.len();
                longest_path = path;
            }
        }

        longest_path
    }

    fn build_dependency_graph(graph: &ComputeGraph) -> HashMap<usize, Vec<usize>> {
        let mut deps = HashMap::new();

        // Build tensor producer map
        let mut producers: HashMap<TensorId, usize> = HashMap::new();
        for (i, op) in graph.ops.iter().enumerate() {
            for &output_id in &op.outputs {
                producers.insert(output_id, i);
            }
        }

        // Build dependency edges
        for (i, op) in graph.ops.iter().enumerate() {
            let mut op_deps = Vec::new();
            for &input_id in &op.inputs {
                if let Some(&producer_idx) = producers.get(&input_id) {
                    if producer_idx < i {
                        op_deps.push(producer_idx);
                    }
                }
            }
            deps.insert(i, op_deps);
        }

        deps
    }

    fn find_longest_path_from(
        start: usize,
        deps: &HashMap<usize, Vec<usize>>,
    ) -> Vec<usize> {
        let mut path = vec![start];
        let mut current = start;

        loop {
            if let Some(dep_list) = deps.get(&current) {
                if dep_list.is_empty() {
                    break;
                }
                // Follow the first dependency (simple heuristic)
                current = dep_list[0];
                path.push(current);
            } else {
                break;
            }
        }

        path.reverse();
        path
    }

    /// Estimate memory usage
    pub fn estimate_memory_usage(graph: &ComputeGraph) -> MemoryUsage {
        // Simple estimation: assume all tensors are f32
        let bytes_per_tensor = 4; // f32

        // Rough estimate: 1KB per tensor (will be overridden by actual sizes)
        let estimated_size = 1024;

        MemoryUsage {
            total_tensors: graph.tensor_shapes.len(),
            estimated_bytes: graph.tensor_shapes.len() * estimated_size * bytes_per_tensor,
            peak_tensors: graph.tensor_shapes.len(), // Conservative estimate
        }
    }

    /// Find parallelization opportunities
    pub fn find_parallel_ops(graph: &ComputeGraph) -> Vec<Vec<usize>> {
        let deps = Self::build_dependency_graph(graph);
        let mut parallel_groups = Vec::new();

        // Find operations with no dependencies on each other
        let mut processed = HashSet::new();

        for i in 0..graph.ops.len() {
            if processed.contains(&i) {
                continue;
            }

            let mut group = vec![i];

            for j in (i + 1)..graph.ops.len() {
                if processed.contains(&j) {
                    continue;
                }

                // Check if i and j are independent
                if !Self::has_dependency(&deps, i, j) && !Self::has_dependency(&deps, j, i) {
                    group.push(j);
                }
            }

            if group.len() > 1 {
                for &op_idx in &group {
                    processed.insert(op_idx);
                }
                parallel_groups.push(group);
            }
        }

        parallel_groups
    }

    fn has_dependency(deps: &HashMap<usize, Vec<usize>>, from: usize, to: usize) -> bool {
        if let Some(dep_list) = deps.get(&to) {
            dep_list.contains(&from)
        } else {
            false
        }
    }
}

/// Memory usage statistics
#[derive(Debug, Clone)]
pub struct MemoryUsage {
    pub total_tensors: usize,
    pub estimated_bytes: usize,
    pub peak_tensors: usize,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_micro_ops::{MicroOp, MicroOpType, BinaryOp};

    #[test]
    fn test_count_flops() {
        let graph = ComputeGraph {
            ops: vec![
                MicroOp {
                    id: 0,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                    flops: 100,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
                MicroOp {
                    id: 1,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Mul },
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                    flops: 200,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
            ],
            tensor_shapes: std::collections::HashMap::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        };

        assert_eq!(GraphAnalyzer::count_flops(&graph), 300);
    }

    #[test]
    fn test_count_op_types() {
        let graph = ComputeGraph {
            ops: vec![
                MicroOp {
                    id: 0,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                    flops: 1,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
                MicroOp {
                    id: 1,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
                    inputs: vec![TensorId(1)],
                    outputs: vec![TensorId(2)],
                    flops: 1,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
            ],
            tensor_shapes: std::collections::HashMap::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        };

        let counts = GraphAnalyzer::count_op_types(&graph);
        assert!(counts.values().sum::<usize>() == 2);
    }
}
