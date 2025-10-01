//! Compute graph representation

use rullur_core::{Result, RullurError, TensorId, TensorShape};
use rullur_micro_ops::{HardwareHint, MicroOp, MicroOpType};
use std::collections::HashMap;

/// Compute graph containing decomposed micro-ops
#[derive(Debug, Clone)]
pub struct ComputeGraph {
    /// All micro-ops in execution order
    pub ops: Vec<MicroOp>,

    /// Tensor shapes
    pub tensor_shapes: HashMap<TensorId, TensorShape>,

    /// Input tensor IDs
    pub inputs: Vec<TensorId>,

    /// Output tensor IDs
    pub outputs: Vec<TensorId>,
}

impl ComputeGraph {
    /// Create an empty graph
    pub fn new() -> Self {
        Self {
            ops: Vec::new(),
            tensor_shapes: HashMap::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        }
    }

    /// Get total number of operations
    pub fn num_ops(&self) -> usize {
        self.ops.len()
    }

    /// Get total estimated FLOPs
    pub fn total_flops(&self) -> u64 {
        self.ops.iter().map(|op| op.flops).sum()
    }

    /// Validate the graph
    pub fn validate(&self) -> Result<()> {
        // Check all tensor IDs are defined
        for op in &self.ops {
            for &tensor_id in &op.inputs {
                if !self.tensor_shapes.contains_key(&tensor_id) {
                    return Err(RullurError::DecompositionError(format!(
                        "Undefined input tensor {:?} in op {:?}",
                        tensor_id, op.id
                    )));
                }
            }
            for &tensor_id in &op.outputs {
                if !self.tensor_shapes.contains_key(&tensor_id) {
                    return Err(RullurError::DecompositionError(format!(
                        "Undefined output tensor {:?} in op {:?}",
                        tensor_id, op.id
                    )));
                }
            }
        }

        Ok(())
    }
}

impl Default for ComputeGraph {
    fn default() -> Self {
        Self::new()
    }
}

/// Builder for constructing compute graphs
pub struct GraphBuilder {
    graph: ComputeGraph,
    next_op_id: u64,
    next_tensor_id: u64,
}

impl GraphBuilder {
    /// Create a new graph builder
    pub fn new() -> Self {
        Self {
            graph: ComputeGraph::new(),
            next_op_id: 0,
            next_tensor_id: 0,
        }
    }

    /// Allocate a new tensor ID
    pub fn alloc_tensor(&mut self, shape: TensorShape) -> TensorId {
        let id = TensorId::new(self.next_tensor_id);
        self.next_tensor_id += 1;
        self.graph.tensor_shapes.insert(id, shape);
        id
    }

    /// Add a micro-op to the graph
    pub fn add_op(
        &mut self,
        op_type: MicroOpType,
        inputs: Vec<TensorId>,
        outputs: Vec<TensorId>,
        flops: u64,
    ) -> Result<TensorId> {
        let op_id = self.next_op_id;
        self.next_op_id += 1;

        // Determine hardware hint based on op type
        let hardware_hint = match op_type {
            MicroOpType::Gemm { .. } | MicroOpType::GemmInt4 { .. } => HardwareHint::TensorCore,
            MicroOpType::FlashAttention { .. } => HardwareHint::TensorCore,
            _ => HardwareHint::ComputeBound,
        };

        let op = MicroOp {
            id: op_id,
            op_type,
            inputs: inputs.clone(),
            outputs: outputs.clone(),
            attributes: rullur_micro_ops::MicroOpAttributes::new(),
            hardware_hint,
            flops,
            fusable: false,
        };

        self.graph.ops.push(op);

        // Return first output tensor ID
        outputs
            .first()
            .copied()
            .ok_or_else(|| RullurError::DecompositionError("Op has no outputs".to_string()))
    }

    /// Mark tensors as graph inputs
    pub fn mark_inputs(&mut self, inputs: Vec<TensorId>) {
        self.graph.inputs = inputs;
    }

    /// Mark tensors as graph outputs
    pub fn mark_outputs(&mut self, outputs: Vec<TensorId>) {
        self.graph.outputs = outputs;
    }

    /// Build and validate the final graph
    pub fn build(self) -> Result<ComputeGraph> {
        self.graph.validate()?;
        Ok(self.graph)
    }

    /// Get mutable reference to the graph
    pub fn graph_mut(&mut self) -> &mut ComputeGraph {
        &mut self.graph
    }
}

impl Default for GraphBuilder {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_core::DataType;

    #[test]
    fn test_graph_builder() {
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
                400, // 1 * 20 * 10 * 2
            )
            .unwrap();

        builder.mark_inputs(vec![input, weight]);
        builder.mark_outputs(vec![output]);

        let graph = builder.build().unwrap();

        assert_eq!(graph.num_ops(), 1);
        assert_eq!(graph.total_flops(), 400);
        assert_eq!(graph.inputs.len(), 2);
        assert_eq!(graph.outputs.len(), 1);
    }

    #[test]
    fn test_graph_validation() {
        let mut builder = GraphBuilder::new();

        let input_shape = TensorShape::new(vec![1, 10], DataType::F32);
        let input = builder.alloc_tensor(input_shape);

        // Try to use undefined tensor
        let undefined = TensorId::new(999);

        let result = builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: 1,
                n: 20,
                k: 10,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, undefined],
            vec![TensorId::new(1000)],
            400,
        );

        // Should fail validation when building
        assert!(result.is_err() || builder.build().is_err());
    }
}
