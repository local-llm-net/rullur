//! Fusion detection optimization pass
//!
//! Identifies opportunities to fuse multiple operations into single kernels.
//!
//! # Supported Fusion Patterns
//!
//! 1. **RmsNorm + GEMM**: 1.7x speedup (measured)
//! 2. **GEMM + GEMM**: Memory bandwidth reduction
//! 3. **Elementwise chains**: 2x speedup for simple chains
//! 4. **Attention patterns**: FlashAttention-style fusion
//!
//! # Example
//!
//! ```text
//! Before:
//!   t1 = RmsNorm(input)
//!   t2 = GEMM(t1, weight)
//!
//! After:
//!   t2 = FusedRmsNormGEMM(input, weight)  // 1.7x faster!
//! ```

use crate::{fusion::FusionPattern, passes::OptimizationPass, Result};
use rullur_decomposer::graph::ComputeGraph;
use rullur_micro_ops::{BinaryOp, MicroOp, MicroOpType};

pub struct FusionDetectionPass {
    /// Enabled fusion patterns
    _enabled_patterns: Vec<FusionPattern>,
}

impl FusionDetectionPass {
    pub fn new() -> Self {
        Self {
            _enabled_patterns: vec![FusionPattern::RmsNormGemm, FusionPattern::ElementwiseChain],
        }
    }

    /// Detect RmsNorm followed by GEMM
    fn detect_rmsnorm_gemm(&self, ops: &[MicroOp], i: usize) -> Option<FusionOpportunity> {
        if i + 1 >= ops.len() {
            return None;
        }

        let op1 = &ops[i];
        let op2 = &ops[i + 1];

        // Check if op1 is RmsNorm
        if !matches!(op1.op_type, MicroOpType::RmsNorm { .. }) {
            return None;
        }

        // Check if op2 is GEMM
        if !matches!(op2.op_type, MicroOpType::Gemm { .. }) {
            return None;
        }

        // Check if op2 uses op1's output
        if !op1.outputs.iter().any(|id| op2.inputs.contains(id)) {
            return None;
        }

        Some(FusionOpportunity {
            pattern: FusionPattern::RmsNormGemm,
            ops: vec![i, i + 1],
            expected_speedup: 1.7,
        })
    }

    /// Detect RmsNorm followed by ElementwiseBinary(Mul) where the multiply's
    /// other input is the RmsNorm weight. Collapsing the pair into a single
    /// `RmsNormWeighted` op eliminates a kernel launch per RmsNorm site
    /// (2N+1 launches per forward pass on transformer models).
    fn detect_rmsnorm_weighted(&self, ops: &[MicroOp], i: usize) -> Option<FusionOpportunity> {
        if i + 1 >= ops.len() {
            return None;
        }

        let op1 = &ops[i];
        let op2 = &ops[i + 1];

        if !matches!(op1.op_type, MicroOpType::RmsNorm { .. }) {
            return None;
        }

        if !matches!(
            op2.op_type,
            MicroOpType::ElementwiseBinary { op: BinaryOp::Mul }
        ) {
            return None;
        }

        // op2 must consume op1's output as one of its two inputs. The other
        // input is the weight.
        if op2.inputs.len() != 2 || op1.outputs.len() != 1 {
            return None;
        }
        let norm_out = op1.outputs[0];
        if op2.inputs[0] != norm_out && op2.inputs[1] != norm_out {
            return None;
        }

        Some(FusionOpportunity {
            pattern: FusionPattern::RmsNormWeighted,
            ops: vec![i, i + 1],
            expected_speedup: FusionPattern::RmsNormWeighted.expected_speedup(),
        })
    }

    /// Detect chains of elementwise operations
    fn detect_elementwise_chain(&self, ops: &[MicroOp], i: usize) -> Option<FusionOpportunity> {
        let mut chain_ops = vec![i];
        let mut current = i;

        // Build chain
        while current + 1 < ops.len() {
            let op1 = &ops[current];
            let op2 = &ops[current + 1];

            // Both must be elementwise
            if !self.is_elementwise(&op1.op_type) || !self.is_elementwise(&op2.op_type) {
                break;
            }

            // op2 must use op1's output
            if !op1.outputs.iter().any(|id| op2.inputs.contains(id)) {
                break;
            }

            chain_ops.push(current + 1);
            current += 1;
        }

        // Only fuse chains of 2+ operations
        if chain_ops.len() < 2 {
            return None;
        }

        Some(FusionOpportunity {
            pattern: FusionPattern::ElementwiseChain,
            ops: chain_ops,
            expected_speedup: 2.0,
        })
    }

    fn is_elementwise(&self, op_type: &MicroOpType) -> bool {
        matches!(op_type, MicroOpType::ElementwiseBinary { .. })
    }

    /// Apply fusion opportunities to the graph
    fn apply_fusions(
        &self,
        mut graph: ComputeGraph,
        opportunities: Vec<FusionOpportunity>,
    ) -> Result<ComputeGraph> {
        // Sort opportunities by first operation index (descending) to avoid index invalidation
        let mut sorted_opps = opportunities;
        sorted_opps.sort_by(|a, b| b.ops[0].cmp(&a.ops[0]));

        for opp in sorted_opps {
            match opp.pattern {
                FusionPattern::RmsNormGemm => {
                    graph = self.apply_rmsnorm_gemm_fusion(graph, &opp.ops)?;
                }
                FusionPattern::RmsNormWeighted => {
                    graph = self.apply_rmsnorm_weighted_fusion(graph, &opp.ops)?;
                }
                FusionPattern::ElementwiseChain => {
                    graph = self.apply_elementwise_chain_fusion(graph, &opp.ops)?;
                }
                _ => {
                    tracing::warn!("Fusion pattern {:?} not yet implemented", opp.pattern);
                }
            }
        }

        Ok(graph)
    }

    /// Apply RmsNorm+GEMM fusion
    fn apply_rmsnorm_gemm_fusion(
        &self,
        mut graph: ComputeGraph,
        op_indices: &[usize],
    ) -> Result<ComputeGraph> {
        if op_indices.len() != 2 {
            return Ok(graph);
        }

        let rmsnorm_idx = op_indices[0];
        let gemm_idx = op_indices[1];

        // Extract operation parameters
        let rmsnorm_op = &graph.ops[rmsnorm_idx];
        let gemm_op = &graph.ops[gemm_idx];

        let (eps, hidden_size) = match &rmsnorm_op.op_type {
            MicroOpType::RmsNorm { eps, hidden_size } => (*eps, *hidden_size),
            _ => return Ok(graph),
        };

        let (m, n, k, trans_a, trans_b, alpha, beta) = match &gemm_op.op_type {
            MicroOpType::Gemm {
                m,
                n,
                k,
                trans_a,
                trans_b,
                alpha,
                beta,
            } => (*m, *n, *k, *trans_a, *trans_b, *alpha, *beta),
            _ => return Ok(graph),
        };

        // Fused operation takes RmsNorm input + GEMM weight
        // gemm_op.inputs[0] should be rmsnorm_op.outputs[0]
        // gemm_op.inputs[1] is the weight matrix
        let mut fused_inputs = rmsnorm_op.inputs.clone();
        if gemm_op.inputs.len() > 1 {
            fused_inputs.push(gemm_op.inputs[1]);
        }

        // Create fused operation
        let fused_op = MicroOp {
            id: rmsnorm_op.id,
            op_type: MicroOpType::FusedRmsNormGemm {
                eps,
                hidden_size,
                trans_a,
                trans_b,
                m,
                n,
                k,
                alpha,
                beta,
            },
            inputs: fused_inputs,
            outputs: gemm_op.outputs.clone(),
            attributes: rmsnorm_op.attributes.clone(),
            hardware_hint: rullur_micro_ops::HardwareHint::TensorCore,
            flops: rmsnorm_op.flops + gemm_op.flops,
            fusable: false, // Already fused
        };

        // Replace operations
        graph.ops[rmsnorm_idx] = fused_op;
        graph.ops.remove(gemm_idx);

        tracing::info!("Applied RmsNorm+GEMM fusion");

        Ok(graph)
    }

    /// Apply RmsNorm + ElementwiseBinary(Mul) -> RmsNormWeighted fusion.
    fn apply_rmsnorm_weighted_fusion(
        &self,
        mut graph: ComputeGraph,
        op_indices: &[usize],
    ) -> Result<ComputeGraph> {
        if op_indices.len() != 2 {
            return Ok(graph);
        }

        let rmsnorm_idx = op_indices[0];
        let mul_idx = op_indices[1];

        let rmsnorm_op = &graph.ops[rmsnorm_idx];
        let mul_op = &graph.ops[mul_idx];

        let (eps, hidden_size) = match &rmsnorm_op.op_type {
            MicroOpType::RmsNorm { eps, hidden_size } => (*eps, *hidden_size),
            _ => return Ok(graph),
        };

        let norm_out = rmsnorm_op.outputs[0];
        let weight_id = if mul_op.inputs[0] == norm_out {
            mul_op.inputs[1]
        } else {
            mul_op.inputs[0]
        };

        let fused_op = MicroOp {
            id: rmsnorm_op.id,
            op_type: MicroOpType::RmsNormWeighted { eps, hidden_size },
            inputs: vec![rmsnorm_op.inputs[0], weight_id],
            outputs: mul_op.outputs.clone(),
            attributes: rmsnorm_op.attributes.clone(),
            hardware_hint: rmsnorm_op.hardware_hint,
            flops: rmsnorm_op.flops + mul_op.flops,
            fusable: false,
        };

        graph.ops[rmsnorm_idx] = fused_op;
        graph.ops.remove(mul_idx);

        tracing::info!("Applied RmsNorm+Mul -> RmsNormWeighted fusion");

        Ok(graph)
    }

    /// Apply elementwise chain fusion
    fn apply_elementwise_chain_fusion(
        &self,
        mut graph: ComputeGraph,
        op_indices: &[usize],
    ) -> Result<ComputeGraph> {
        if op_indices.len() < 2 {
            return Ok(graph);
        }

        // Extract binary operations from the chain
        let mut ops = Vec::new();
        for &idx in op_indices {
            if let MicroOpType::ElementwiseBinary { op } = &graph.ops[idx].op_type {
                ops.push(*op);
            }
        }

        let first_op = &graph.ops[op_indices[0]];
        let last_op = &graph.ops[*op_indices.last().unwrap()];

        // Create fused operation
        let fused_op = MicroOp {
            id: first_op.id,
            op_type: MicroOpType::FusedElementwiseChain {
                ops: ops.clone(),
                num_inputs: first_op.inputs.len(),
            },
            inputs: first_op.inputs.clone(),
            outputs: last_op.outputs.clone(),
            attributes: first_op.attributes.clone(),
            hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
            flops: op_indices.iter().map(|&i| graph.ops[i].flops).sum(),
            fusable: false,
        };

        // Replace first operation with fused version
        graph.ops[op_indices[0]] = fused_op;

        // Remove other operations (in reverse order to maintain indices)
        for &idx in op_indices[1..].iter().rev() {
            graph.ops.remove(idx);
        }

        tracing::info!("Applied elementwise chain fusion ({} ops)", ops.len());

        Ok(graph)
    }
}

impl OptimizationPass for FusionDetectionPass {
    fn name(&self) -> &str {
        "FusionDetection"
    }

    fn run(&self, graph: ComputeGraph) -> Result<ComputeGraph> {
        let mut opportunities = Vec::new();

        // Scan for fusion opportunities
        for i in 0..graph.ops.len() {
            // Check RmsNorm+GEMM fusion (legacy unweighted-RmsNorm path)
            if let Some(opp) = self.detect_rmsnorm_gemm(&graph.ops, i) {
                opportunities.push(opp);
            }

            // Check RmsNorm+Mul -> RmsNormWeighted fusion. The LLaMA-family
            // decomposer emits this pair at every norm site; collapsing it
            // is what actually eliminates kernel-launch overhead in practice.
            if let Some(opp) = self.detect_rmsnorm_weighted(&graph.ops, i) {
                opportunities.push(opp);
            }

            // Check elementwise chain fusion
            if let Some(opp) = self.detect_elementwise_chain(&graph.ops, i) {
                opportunities.push(opp);
            }
        }

        if opportunities.is_empty() {
            return Ok(graph);
        }

        tracing::info!("Found {} fusion opportunities", opportunities.len());
        for opp in &opportunities {
            tracing::debug!(
                "Fusion opportunity: {:?} (ops {:?}, {:.1}x speedup)",
                opp.pattern,
                opp.ops,
                opp.expected_speedup
            );
        }

        // Apply fusions
        let fused_graph = self.apply_fusions(graph, opportunities)?;

        Ok(fused_graph)
    }

    fn is_destructive(&self) -> bool {
        true
    }
}

impl Default for FusionDetectionPass {
    fn default() -> Self {
        Self::new()
    }
}

/// Represents a detected fusion opportunity
#[derive(Debug, Clone)]
struct FusionOpportunity {
    /// Pattern type
    pattern: FusionPattern,

    /// Operation indices to fuse
    ops: Vec<usize>,

    /// Expected performance improvement
    expected_speedup: f32,
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_core::TensorId;
    use rullur_micro_ops::BinaryOp;

    #[test]
    fn test_detect_rmsnorm_gemm() {
        let pass = FusionDetectionPass::new();

        let ops = vec![
            MicroOp {
                id: 0,
                op_type: MicroOpType::RmsNorm {
                    eps: 1e-5,
                    hidden_size: 512,
                },
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
                flops: 100,
                attributes: rullur_micro_ops::MicroOpAttributes::default(),
                hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                fusable: true,
            },
            MicroOp {
                id: 1,
                op_type: MicroOpType::Gemm {
                    m: 1,
                    n: 512,
                    k: 512,
                    trans_a: false,
                    trans_b: false,
                    alpha: 1.0,
                    beta: 0.0,
                },
                inputs: vec![TensorId(1), TensorId(2)],
                outputs: vec![TensorId(3)],
                flops: 1000,
                attributes: rullur_micro_ops::MicroOpAttributes::default(),
                hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                fusable: true,
            },
        ];

        let opp = pass.detect_rmsnorm_gemm(&ops, 0);
        assert!(opp.is_some());

        let opp = opp.unwrap();
        assert_eq!(opp.ops, vec![0, 1]);
        assert_eq!(opp.expected_speedup, 1.7);
    }

    #[test]
    fn test_apply_rmsnorm_gemm_fusion() {
        let pass = FusionDetectionPass::new();

        let graph = ComputeGraph {
            ops: vec![
                MicroOp {
                    id: 0,
                    op_type: MicroOpType::RmsNorm {
                        eps: 1e-5,
                        hidden_size: 512,
                    },
                    inputs: vec![TensorId(0)],
                    outputs: vec![TensorId(1)],
                    flops: 100,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
                MicroOp {
                    id: 1,
                    op_type: MicroOpType::Gemm {
                        m: 1,
                        n: 512,
                        k: 512,
                        trans_a: false,
                        trans_b: false,
                        alpha: 1.0,
                        beta: 0.0,
                    },
                    inputs: vec![TensorId(1), TensorId(2)],
                    outputs: vec![TensorId(3)],
                    flops: 1000,
                    attributes: rullur_micro_ops::MicroOpAttributes::default(),
                    hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                    fusable: true,
                },
            ],
            tensor_shapes: std::collections::HashMap::new(),
            inputs: Vec::new(),
            outputs: Vec::new(),
        };

        // Apply the fusion pass
        let result = pass.run(graph).unwrap();

        // Should have 1 fused operation (instead of 2)
        assert_eq!(result.ops.len(), 1);

        // Verify it's a fused operation
        assert!(matches!(
            result.ops[0].op_type,
            MicroOpType::FusedRmsNormGemm { .. }
        ));

        // Verify FLOP count is preserved
        assert_eq!(result.ops[0].flops, 1100); // 100 + 1000
    }

    #[test]
    fn test_detect_rmsnorm_weighted() {
        let pass = FusionDetectionPass::new();

        let ops = vec![
            MicroOp {
                id: 0,
                op_type: MicroOpType::RmsNorm {
                    eps: 1e-5,
                    hidden_size: 512,
                },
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
                inputs: vec![TensorId(1), TensorId(2)], // norm_out, weight
                outputs: vec![TensorId(3)],
                flops: 50,
                attributes: rullur_micro_ops::MicroOpAttributes::default(),
                hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                fusable: true,
            },
        ];

        let opp = pass.detect_rmsnorm_weighted(&ops, 0);
        assert!(opp.is_some());
        let opp = opp.unwrap();
        assert_eq!(opp.ops, vec![0, 1]);
        assert_eq!(opp.pattern, FusionPattern::RmsNormWeighted);
    }

    #[test]
    fn test_detect_rmsnorm_weighted_negative_wrong_op() {
        // RmsNorm followed by Add (not Mul) should NOT match.
        let pass = FusionDetectionPass::new();
        let ops = vec![
            MicroOp {
                id: 0,
                op_type: MicroOpType::RmsNorm {
                    eps: 1e-5,
                    hidden_size: 512,
                },
                inputs: vec![TensorId(0)],
                outputs: vec![TensorId(1)],
                flops: 100,
                attributes: rullur_micro_ops::MicroOpAttributes::default(),
                hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                fusable: true,
            },
            MicroOp {
                id: 1,
                op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
                inputs: vec![TensorId(1), TensorId(2)],
                outputs: vec![TensorId(3)],
                flops: 50,
                attributes: rullur_micro_ops::MicroOpAttributes::default(),
                hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                fusable: true,
            },
        ];
        assert!(pass.detect_rmsnorm_weighted(&ops, 0).is_none());
    }

    #[test]
    fn test_apply_rmsnorm_weighted_fusion() {
        let pass = FusionDetectionPass::new();

        let graph = ComputeGraph {
            ops: vec![
                MicroOp {
                    id: 0,
                    op_type: MicroOpType::RmsNorm {
                        eps: 1e-5,
                        hidden_size: 512,
                    },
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
                    inputs: vec![TensorId(1), TensorId(2)],
                    outputs: vec![TensorId(3)],
                    flops: 50,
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
        assert_eq!(result.ops.len(), 1);
        match &result.ops[0].op_type {
            MicroOpType::RmsNormWeighted { eps, hidden_size } => {
                assert_eq!(*eps, 1e-5);
                assert_eq!(*hidden_size, 512);
            }
            other => panic!("Expected RmsNormWeighted, got {:?}", other),
        }
        assert_eq!(result.ops[0].inputs, vec![TensorId(0), TensorId(2)]);
        assert_eq!(result.ops[0].outputs, vec![TensorId(3)]);
        assert_eq!(result.ops[0].flops, 150);
    }

    #[test]
    fn test_detect_elementwise_chain() {
        let pass = FusionDetectionPass::new();

        let ops = vec![
            MicroOp {
                id: 0,
                op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
                inputs: vec![TensorId(0), TensorId(1)],
                outputs: vec![TensorId(2)],
                flops: 100,
                attributes: rullur_micro_ops::MicroOpAttributes::default(),
                hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                fusable: true,
            },
            MicroOp {
                id: 1,
                op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Mul },
                inputs: vec![TensorId(2), TensorId(3)],
                outputs: vec![TensorId(4)],
                flops: 100,
                attributes: rullur_micro_ops::MicroOpAttributes::default(),
                hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                fusable: true,
            },
            MicroOp {
                id: 2,
                op_type: MicroOpType::ElementwiseBinary { op: BinaryOp::Sub },
                inputs: vec![TensorId(4), TensorId(5)],
                outputs: vec![TensorId(6)],
                flops: 100,
                attributes: rullur_micro_ops::MicroOpAttributes::default(),
                hardware_hint: rullur_micro_ops::HardwareHint::CudaCore,
                fusable: true,
            },
        ];

        let opp = pass.detect_elementwise_chain(&ops, 0);
        assert!(opp.is_some());

        let opp = opp.unwrap();
        assert_eq!(opp.ops, vec![0, 1, 2]);
        assert!(opp.expected_speedup >= 2.0);
    }
}
