//! Memory layout optimization pass
//!
//! Optimizes memory layout to:
//! - Minimize data movement
//! - Improve cache locality
//! - Enable in-place operations
//! - Reduce memory allocations
//!
//! # Techniques
//!
//! 1. **In-Place Operations**: Reuse memory when safe
//! 2. **Memory Coalescing**: Group tensors with similar lifetimes
//! 3. **Layout Transformation**: Convert between row/column major as needed
//!
//! # Example
//!
//! ```text
//! Before:
//!   t1 = RmsNorm(input)     # Allocates new memory
//!   t2 = Add(t1, bias)      # Allocates new memory
//!   # input no longer needed after RmsNorm
//!
//! After:
//!   t1 = RmsNorm(input)     # Reuses input's memory
//!   t2 = Add(t1, bias)      # Reuses t1's memory
//! ```

use crate::{passes::OptimizationPass, Result};
use rullur_core::TensorId;
use rullur_decomposer::graph::ComputeGraph;
use std::collections::HashMap;

pub struct MemoryOptimizationPass {
    /// Track tensor lifetimes
    lifetimes: HashMap<TensorId, TensorLifetime>,
}

/// Represents the lifetime of a tensor
#[derive(Debug, Clone)]
struct TensorLifetime {
    /// Operation where tensor is first created
    birth: usize,

    /// Last operation that uses this tensor
    death: usize,

    /// Whether this tensor can be reused (in-place)
    can_reuse: bool,
}

impl MemoryOptimizationPass {
    pub fn new() -> Self {
        Self {
            lifetimes: HashMap::new(),
        }
    }

    /// Analyze tensor lifetimes in the graph
    fn analyze_lifetimes(&mut self, graph: &ComputeGraph) {
        let mut lifetimes = HashMap::new();

        // Track when tensors are created (born)
        for (i, op) in graph.ops.iter().enumerate() {
            for &output_id in &op.outputs {
                lifetimes.entry(output_id).or_insert(TensorLifetime {
                    birth: i,
                    death: i,
                    can_reuse: true,
                });
            }
        }

        // Track when tensors are last used (death)
        for (i, op) in graph.ops.iter().enumerate() {
            for &input_id in &op.inputs {
                if let Some(lifetime) = lifetimes.get_mut(&input_id) {
                    lifetime.death = i;
                }
            }
        }

        self.lifetimes = lifetimes;
    }

    /// Find tensors that don't overlap in lifetime (can share memory)
    fn find_non_overlapping(&self) -> Vec<(TensorId, TensorId)> {
        let mut pairs = Vec::new();

        let tensor_ids: Vec<TensorId> = self.lifetimes.keys().copied().collect();

        for i in 0..tensor_ids.len() {
            for j in (i + 1)..tensor_ids.len() {
                let id1 = tensor_ids[i];
                let id2 = tensor_ids[j];

                let lt1 = &self.lifetimes[&id1];
                let lt2 = &self.lifetimes[&id2];

                // Check if lifetimes don't overlap
                let no_overlap = lt1.death < lt2.birth || lt2.death < lt1.birth;

                if no_overlap && lt1.can_reuse && lt2.can_reuse {
                    pairs.push((id1, id2));
                }
            }
        }

        pairs
    }
}

impl OptimizationPass for MemoryOptimizationPass {
    fn name(&self) -> &str {
        "MemoryOptimization"
    }

    fn run(&self, graph: ComputeGraph) -> Result<ComputeGraph> {
        let mut pass = Self::new();

        // Analyze tensor lifetimes
        pass.analyze_lifetimes(&graph);

        // Find memory sharing opportunities
        let sharing_opportunities = pass.find_non_overlapping();

        if !sharing_opportunities.is_empty() {
            tracing::info!(
                "Found {} memory sharing opportunities",
                sharing_opportunities.len()
            );

            for (id1, id2) in &sharing_opportunities {
                tracing::debug!("Can share memory: {:?} and {:?}", id1, id2);
            }
        }

        // TODO: Actually apply memory optimizations
        // For now, just return the original graph
        // In a full implementation, we would:
        // 1. Mark tensors for memory reuse
        // 2. Update tensor IDs to reflect sharing
        // 3. Add memory layout hints for backends

        Ok(graph)
    }

    fn is_destructive(&self) -> bool {
        false // Doesn't change graph structure
    }
}

impl Default for MemoryOptimizationPass {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_micro_ops::{BinaryOp, MicroOp, MicroOpType};

    #[test]
    fn test_lifetime_analysis() {
        let mut pass = MemoryOptimizationPass::new();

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

        pass.analyze_lifetimes(&graph);

        // t1 born at op 0, dies at op 1
        let t1_lifetime = &pass.lifetimes[&TensorId(1)];
        assert_eq!(t1_lifetime.birth, 0);
        assert_eq!(t1_lifetime.death, 1);
    }

    #[test]
    fn test_non_overlapping_detection() {
        let mut pass = MemoryOptimizationPass::new();

        let graph = ComputeGraph {
            ops: vec![
                // t1 = Add(t0)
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
                // t2 = Mul(t1)  <- t1 dies here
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
                // t3 = Sub(t2)  <- t2 dies here, t1 already dead
                MicroOp {
                    id: 2,
                    op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Sub },
                    inputs: vec![TensorId(2)],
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

        pass.analyze_lifetimes(&graph);
        let pairs = pass.find_non_overlapping();

        // t1 and t3 don't overlap (t1 dies at op 1, t3 born at op 2)
        assert!(!pairs.is_empty());
    }
}
