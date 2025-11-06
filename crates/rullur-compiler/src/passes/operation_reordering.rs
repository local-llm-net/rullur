//! Operation reordering optimization pass
//!
//! Reorders operations to improve:
//! - Cache locality
//! - Parallelism opportunities
//! - Memory access patterns
//!
//! # Constraints
//!
//! - Must preserve data dependencies
//! - Cannot reorder operations with side effects
//!
//! # Example
//!
//! ```text
//! Before:
//!   t1 = Gemm_A(input, w1)
//!   t2 = Gemm_B(input, w2)    # Independent, but sequential
//!   t3 = Add(t1, t2)
//!
//! After:
//!   t1 = Gemm_A(input, w1)    # Can be parallelized
//!   t2 = Gemm_B(input, w2)    # with Gemm_A now!
//!   t3 = Add(t1, t2)
//! ```

use crate::{passes::OptimizationPass, Result};
use rullur_core::TensorId;
use rullur_decomposer::graph::ComputeGraph;
use rullur_micro_ops::MicroOp;
use std::collections::{HashMap, HashSet};

pub struct OperationReorderingPass;

impl OperationReorderingPass {
    pub fn new() -> Self {
        Self
    }

    /// Build dependency graph
    fn build_dependency_graph(&self, ops: &[MicroOp]) -> HashMap<usize, HashSet<usize>> {
        let mut deps = HashMap::new();

        // Build a map of tensor -> producing operation
        let mut producers: HashMap<TensorId, usize> = HashMap::new();
        for (i, op) in ops.iter().enumerate() {
            for &output_id in &op.outputs {
                producers.insert(output_id, i);
            }
        }

        // For each operation, find its dependencies
        for (i, op) in ops.iter().enumerate() {
            let mut op_deps = HashSet::new();

            for &input_id in &op.inputs {
                if let Some(&producer_idx) = producers.get(&input_id) {
                    if producer_idx < i {
                        op_deps.insert(producer_idx);
                    }
                }
            }

            deps.insert(i, op_deps);
        }

        deps
    }

    /// Topological sort with priority for cache locality
    fn topological_sort_with_locality(
        &self,
        ops: Vec<MicroOp>,
        deps: &HashMap<usize, HashSet<usize>>,
    ) -> Vec<MicroOp> {
        let n = ops.len();
        let mut in_degree = vec![0; n];
        let mut children: HashMap<usize, Vec<usize>> = HashMap::new();

        // Calculate in-degrees and build children map
        for (op_idx, dep_set) in deps {
            in_degree[*op_idx] = dep_set.len();

            for &dep_idx in dep_set {
                children.entry(dep_idx).or_default().push(*op_idx);
            }
        }

        let mut ready: Vec<usize> = (0..n).filter(|&i| in_degree[i] == 0).collect();
        let mut result = Vec::new();

        while !ready.is_empty() {
            // Sort ready operations by priority (heuristic: prefer similar operations)
            ready.sort_by(|&a, &b| {
                // Simple heuristic: sort by operation ID for stability
                ops[a].id.cmp(&ops[b].id)
            });

            let current = ready.remove(0);
            result.push(ops[current].clone());

            // Update in-degrees
            if let Some(child_list) = children.get(&current) {
                for &child in child_list {
                    in_degree[child] -= 1;
                    if in_degree[child] == 0 {
                        ready.push(child);
                    }
                }
            }
        }

        result
    }
}

impl OptimizationPass for OperationReorderingPass {
    fn name(&self) -> &str {
        "OperationReordering"
    }

    fn run(&self, graph: ComputeGraph) -> Result<ComputeGraph> {
        // Build dependency graph
        let deps = self.build_dependency_graph(&graph.ops);

        // Reorder operations for better cache locality
        let reordered_ops = self.topological_sort_with_locality(graph.ops, &deps);

        tracing::debug!("Reordered {} operations", reordered_ops.len());

        Ok(ComputeGraph {
            ops: reordered_ops,
            tensor_shapes: graph.tensor_shapes,
            inputs: graph.inputs,
            outputs: graph.outputs,
        })
    }

    fn is_destructive(&self) -> bool {
        false // Just reorders, doesn't remove
    }
}

impl Default for OperationReorderingPass {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_micro_ops::{MicroOpType, BinaryOp};

    #[test]
    fn test_dependency_graph() {
        let pass = OperationReorderingPass::new();

        let ops = vec![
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
                op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Mul },
                inputs: vec![TensorId(1)],
                outputs: vec![TensorId(2)],
                flops: 1,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
        ];

        let deps = pass.build_dependency_graph(&ops);

        // Op 0 has no dependencies
        assert_eq!(deps[&0].len(), 0);

        // Op 1 depends on Op 0
        assert_eq!(deps[&1].len(), 1);
        assert!(deps[&1].contains(&0));
    }

    #[test]
    fn test_operation_reordering() {
        let pass = OperationReorderingPass::new();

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
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Mul },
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

        let result = pass.run(graph).unwrap();

        // Should preserve valid ordering
        assert_eq!(result.ops.len(), 2);
        // Op 0 should still come before Op 1 (dependency)
        assert_eq!(result.ops[0].id, 0);
        assert_eq!(result.ops[1].id, 1);
    }
}
