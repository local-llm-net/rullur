//! Fusion pattern definitions
//!
//! Defines various fusion patterns that can be applied to improve performance.

use serde::{Deserialize, Serialize};

/// Types of fusion patterns supported
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum FusionPattern {
    /// RmsNorm followed by GEMM (1.7x speedup measured)
    RmsNormGemm,

    /// RmsNorm followed by ElementwiseBinary(Mul) collapsed into a single
    /// weighted RmsNorm op (eliminates 2N+1 kernel launches per forward pass
    /// on backends that have a weighted RmsNorm kernel).
    RmsNormWeighted,

    /// GEMM followed by GEMM
    GemmGemm,

    /// Chain of elementwise operations (2x speedup for simple chains)
    ElementwiseChain,

    /// Attention pattern fusion (FlashAttention-style)
    AttentionFusion,

    /// Activation function fusion (e.g., GELU, Swiglu)
    ActivationFusion,
}

impl FusionPattern {
    /// Get the expected speedup for this fusion pattern
    pub fn expected_speedup(&self) -> f32 {
        match self {
            FusionPattern::RmsNormGemm => 1.7,
            FusionPattern::RmsNormWeighted => 1.5,
            FusionPattern::GemmGemm => 1.3,
            FusionPattern::ElementwiseChain => 2.0,
            FusionPattern::AttentionFusion => 2.5,
            FusionPattern::ActivationFusion => 1.5,
        }
    }

    /// Get a human-readable name for this pattern
    pub fn name(&self) -> &str {
        match self {
            FusionPattern::RmsNormGemm => "RmsNorm+GEMM",
            FusionPattern::RmsNormWeighted => "RmsNorm+Mul→WeightedRmsNorm",
            FusionPattern::GemmGemm => "GEMM+GEMM",
            FusionPattern::ElementwiseChain => "ElementwiseChain",
            FusionPattern::AttentionFusion => "AttentionFusion",
            FusionPattern::ActivationFusion => "ActivationFusion",
        }
    }
}

/// Represents a detected fusion opportunity
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct FusionOpportunity {
    /// The fusion pattern
    pub pattern: FusionPattern,

    /// Operation indices involved
    pub operation_indices: Vec<usize>,

    /// Expected performance improvement
    pub expected_speedup: f32,

    /// Estimated FLOP reduction
    pub flop_reduction: Option<usize>,

    /// Estimated memory bandwidth reduction
    pub memory_bandwidth_reduction: Option<f32>,
}

impl FusionOpportunity {
    pub fn new(pattern: FusionPattern, operation_indices: Vec<usize>) -> Self {
        Self {
            expected_speedup: pattern.expected_speedup(),
            pattern,
            operation_indices,
            flop_reduction: None,
            memory_bandwidth_reduction: None,
        }
    }

    /// Calculate the benefit score for this fusion
    pub fn benefit_score(&self) -> f32 {
        let mut score = self.expected_speedup;

        // Bonus for more operations fused
        score += (self.operation_indices.len() as f32 - 1.0) * 0.1;

        // Bonus for memory bandwidth reduction
        if let Some(bw_reduction) = self.memory_bandwidth_reduction {
            score += bw_reduction;
        }

        score
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_fusion_pattern_speedups() {
        assert_eq!(FusionPattern::RmsNormGemm.expected_speedup(), 1.7);
        assert_eq!(FusionPattern::ElementwiseChain.expected_speedup(), 2.0);
    }

    #[test]
    fn test_fusion_opportunity() {
        let opp = FusionOpportunity::new(FusionPattern::RmsNormGemm, vec![0, 1]);
        assert_eq!(opp.pattern, FusionPattern::RmsNormGemm);
        assert_eq!(opp.operation_indices, vec![0, 1]);
        assert!(opp.benefit_score() >= 1.7);
    }
}
