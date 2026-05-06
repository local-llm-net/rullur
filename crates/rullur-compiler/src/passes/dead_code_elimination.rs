//! Dead code elimination optimization pass
//!
//! Removes operations whose outputs are never used.
//!
//! # Algorithm
//!
//! 1. Start with graph outputs (roots)
//! 2. Traverse backwards, marking all operations needed to compute outputs
//! 3. Remove unmarked operations
//!
//! # Example
//!
//! ```text
//! Before:
//!   t1 = Gemm(input, w1)      # Used
//!   t2 = RmsNorm(t1)          # Used
//!   t3 = Gemm(input, w2)      # DEAD - never used!
//!   output = Add(t2, bias)    # Used
//!
//! After:
//!   t1 = Gemm(input, w1)
//!   t2 = RmsNorm(t1)
//!   output = Add(t2, bias)
//! ```

use crate::{passes::OptimizationPass, Result};
use rullur_core::TensorId;
use rullur_decomposer::graph::ComputeGraph;
use std::collections::HashSet;

pub struct DeadCodeEliminationPass;

impl DeadCodeEliminationPass {
    pub fn new() -> Self {
        Self
    }

    /// Find all tensors that are actually used (live)
    fn find_live_tensors(&self, graph: &ComputeGraph) -> HashSet<TensorId> {
        let mut live = HashSet::new();
        let mut worklist = Vec::new();

        // Find output tensors (graph sinks)
        // For now, assume the last operation's outputs are the final outputs
        if let Some(last_op) = graph.ops.last() {
            for output_id in &last_op.outputs {
                live.insert(*output_id);
                worklist.push(*output_id);
            }
        }

        // Traverse backwards to find all tensors needed to compute outputs
        while let Some(tensor_id) = worklist.pop() {
            // Find operations that produce this tensor
            for op in &graph.ops {
                if op.outputs.contains(&tensor_id) {
                    // This operation is needed, mark all its inputs as live
                    for input_id in &op.inputs {
                        if !live.contains(input_id) {
                            live.insert(*input_id);
                            worklist.push(*input_id);
                        }
                    }
                }
            }
        }

        live
    }

    /// Check if an operation is live (produces at least one live tensor)
    fn is_live_operation(
        &self,
        op: &rullur_micro_ops::MicroOp,
        live_tensors: &HashSet<TensorId>,
    ) -> bool {
        op.outputs.iter().any(|id| live_tensors.contains(id))
    }
}

impl OptimizationPass for DeadCodeEliminationPass {
    fn name(&self) -> &str {
        "DeadCodeElimination"
    }

    fn run(&self, graph: ComputeGraph) -> Result<ComputeGraph> {
        // Find all live tensors
        let live_tensors = self.find_live_tensors(&graph);

        // Filter operations: keep only those that produce live tensors
        let mut removed_count = 0;
        let new_ops: Vec<_> = graph
            .ops
            .into_iter()
            .filter(|op| {
                let is_live = self.is_live_operation(op, &live_tensors);
                if !is_live {
                    tracing::debug!("Removing dead operation: {:?}", op.op_type);
                    removed_count += 1;
                }
                is_live
            })
            .collect();

        if removed_count > 0 {
            tracing::info!("Dead code elimination removed {} operations", removed_count);
        }

        Ok(ComputeGraph {
            ops: new_ops,
            tensor_shapes: graph.tensor_shapes,
            inputs: graph.inputs,
            outputs: graph.outputs,
        })
    }

    fn is_destructive(&self) -> bool {
        true
    }
}

impl Default for DeadCodeEliminationPass {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_micro_ops::{BinaryOp, MicroOp, MicroOpType};

    #[test]
    fn test_dead_code_elimination() {
        let pass = DeadCodeEliminationPass::new();

        // Create a graph with dead code
        let graph = ComputeGraph {
            ops: vec![
                // Live: t1 = Add(t0, t0)
                MicroOp {
                    id: 0,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
                    inputs: vec![TensorId(0), TensorId(0)],
                    outputs: vec![TensorId(1)],
                    flops: 1,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
                // Dead: t2 = Mul(t0, t0) - never used
                MicroOp {
                    id: 1,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Mul },
                    inputs: vec![TensorId(0), TensorId(0)],
                    outputs: vec![TensorId(2)],
                    flops: 1,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
                // Live: t3 = Sub(t1, t0) - uses t1 (output)
                MicroOp {
                    id: 2,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Sub },
                    inputs: vec![TensorId(1), TensorId(0)],
                    outputs: vec![TensorId(3)],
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

        // Should remove the dead Mul operation
        assert_eq!(result.ops.len(), 2);

        // Verify the remaining operations are the Add and Sub
        assert!(matches!(
            result.ops[0].op_type,
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add }
        ));
        assert!(matches!(
            result.ops[1].op_type,
            MicroOpType::ElementwiseBinary { op: BinaryOp::Sub }
        ));
    }

    #[test]
    fn test_no_dead_code() {
        let pass = DeadCodeEliminationPass::new();

        // Create a graph where all operations are used
        let graph = ComputeGraph {
            ops: vec![
                MicroOp {
                    id: 0,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
                    inputs: vec![TensorId(0), TensorId(0)],
                    outputs: vec![TensorId(1)],
                    flops: 1,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
                MicroOp {
                    id: 1,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Mul },
                    inputs: vec![TensorId(1), TensorId(0)],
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

        let original_len = graph.ops.len();
        let result = pass.run(graph).unwrap();

        // No operations should be removed
        assert_eq!(result.ops.len(), original_len);
    }
}
