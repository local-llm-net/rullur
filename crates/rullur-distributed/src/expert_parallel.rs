//! Expert Parallelism for Mixture-of-Experts (MoE)
//!
//! Implements DeepSeek/Megatron-style expert parallelism where different experts
//! reside on different GPUs and tokens are routed via `all_to_all`.
//!
//! # Architecture
//! ```text
//! Tokens ──► Router ──► All-to-All dispatch ──► Local experts ──► All-to-All combine
//! ```

use ndarray::{Array2, ArrayView2, Axis};
use std::sync::Arc;

use crate::backend::CollectiveOp;
use crate::{Device, DistributedBackend, DistributedTensor, ProcessGroup, Result, RullurError};

/// Token routing decisions produced by the gating network.
#[derive(Debug, Clone)]
pub struct TokenRouting {
    /// For each token, the top-k expert indices.
    pub expert_indices: Vec<Vec<usize>>,

    /// For each token, the top-k expert weights (gate logits after softmax).
    pub expert_weights: Vec<Vec<f32>>,

    /// Number of experts per token (top-k).
    pub top_k: usize,
}

impl TokenRouting {
    /// Create routing from flat arrays.
    pub fn from_arrays(
        expert_indices: Vec<Vec<usize>>,
        expert_weights: Vec<Vec<f32>>,
    ) -> Result<Self> {
        let top_k = expert_indices.first().map(|v| v.len()).unwrap_or(0);
        if expert_weights.first().map(|v| v.len()).unwrap_or(0) != top_k {
            return Err(RullurError::Backend(
                "expert_indices and expert_weights top-k mismatch".to_string(),
            ));
        }
        Ok(Self {
            expert_indices,
            expert_weights,
            top_k,
        })
    }

    /// Number of tokens.
    pub fn num_tokens(&self) -> usize {
        self.expert_indices.len()
    }
}

/// All-to-all token exchange across ranks.
///
/// Uses `all_gather_group` to exchange tensors across all ranks in the group.
/// In a real distributed setting this would use `send`/`recv` or
/// `all_gather` + `reduce_scatter`. For single-process testing it is a no-op.
pub async fn all_to_all_tokens(
    tokens: &DistributedTensor,
    backend: &Arc<dyn DistributedBackend>,
    group: &ProcessGroup,
) -> Result<Vec<DistributedTensor>> {
    if backend.world_size() == 1 {
        return Ok(vec![tokens.clone()]);
    }

    backend.all_gather_group(tokens, group).await
}

/// Expert parallel MoE layer.
///
/// Each rank hosts a subset of experts.  Tokens are routed to the correct
/// rank, processed by the local experts, and the results are combined.
pub struct ExpertParallelMoELayer {
    /// Local expert weights: one MLP per local expert.
    /// Shape per expert: [intermediate_dim, hidden_size] for gate/up,
    ///                    [hidden_size, intermediate_dim] for down.
    pub local_experts: Vec<ExpertWeights>,

    /// Global expert index range on this rank.
    pub expert_start: usize,
    pub expert_end: usize,

    /// Hidden size.
    pub hidden_size: usize,

    /// Intermediate size (FFN dim).
    pub intermediate_size: usize,

    /// Top-k routing.
    pub top_k: usize,

    /// Distributed backend.
    pub backend: Arc<dyn DistributedBackend>,

    /// Tensor-parallel group (experts are sharded within this group).
    pub tp_group: ProcessGroup,
}

/// Weights for a single expert MLP.
#[derive(Debug, Clone)]
pub struct ExpertWeights {
    /// Gate projection [intermediate_size, hidden_size]
    pub gate: Vec<f32>,
    /// Up projection [intermediate_size, hidden_size]
    pub up: Vec<f32>,
    /// Down projection [hidden_size, intermediate_size]
    pub down: Vec<f32>,
}

impl ExpertWeights {
    /// Create dummy weights for testing.
    pub fn dummy(hidden_size: usize, intermediate_size: usize) -> Self {
        Self {
            gate: vec![0.01; hidden_size * intermediate_size],
            up: vec![0.01; hidden_size * intermediate_size],
            down: vec![0.01; intermediate_size * hidden_size],
        }
    }
}

impl ExpertParallelMoELayer {
    /// Create a new expert-parallel MoE layer.
    ///
    /// # Arguments
    /// * `num_experts` - Total number of experts in the MoE layer.
    /// * `hidden_size` - Hidden dimension.
    /// * `intermediate_size` - FFN intermediate dimension.
    /// * `top_k` - Number of experts per token.
    /// * `backend` - Distributed backend.
    /// * `tp_group` - Tensor-parallel process group.
    pub fn new(
        num_experts: usize,
        hidden_size: usize,
        intermediate_size: usize,
        top_k: usize,
        backend: Arc<dyn DistributedBackend>,
        tp_group: ProcessGroup,
    ) -> Result<Self> {
        let world_size = if tp_group.ranks.is_empty() {
            backend.world_size()
        } else {
            tp_group.ranks.len()
        };

        if num_experts % world_size != 0 {
            return Err(RullurError::Backend(format!(
                "num_experts ({}) must be divisible by world_size ({})",
                num_experts, world_size
            )));
        }

        let experts_per_rank = num_experts / world_size;
        let rank = backend.rank();
        let local_rank = if tp_group.ranks.is_empty() {
            rank
        } else {
            tp_group.ranks.iter().position(|&r| r == rank).unwrap_or(0)
        };

        let expert_start = local_rank * experts_per_rank;
        let expert_end = expert_start + experts_per_rank;

        let local_experts: Vec<ExpertWeights> = (expert_start..expert_end)
            .map(|_| ExpertWeights::dummy(hidden_size, intermediate_size))
            .collect();

        Ok(Self {
            local_experts,
            expert_start,
            expert_end,
            hidden_size,
            intermediate_size,
            top_k,
            backend,
            tp_group,
        })
    }

    /// Forward pass.
    ///
    /// 1. Route tokens to experts.
    /// 2. All-to-all dispatch tokens to expert ranks.
    /// 3. Run local experts.
    /// 4. All-to-all combine results.
    /// 5. Weighted sum of expert outputs.
    pub async fn forward(
        &self,
        hidden_states: &DistributedTensor,
        routing: &TokenRouting,
    ) -> Result<DistributedTensor> {
        let num_tokens = routing.num_tokens();
        let device = hidden_states.device();

        // Step 1: all-to-all dispatch tokens to the ranks that host the target experts.
        let dispatched = all_to_all_tokens(hidden_states, &self.backend, &self.tp_group).await?;

        // Step 2: each rank processes tokens destined for its local experts.
        let local_output = self.run_local_experts(&dispatched[self.backend.rank()],
            routing,
        )?;

        // Step 3: all-to-all combine results back to token rank.
        let combined = all_to_all_tokens(&local_output, &self.backend, &self.tp_group
        ).await?;

        // Step 4: weighted sum.
        let mut output = self.combine_expert_outputs(&combined,
            routing,
            num_tokens,
            device,
        )?;

        // Step 5: all-reduce across TP group.
        self.backend
            .all_reduce_group(&mut output,
                CollectiveOp::Sum,
                &self.tp_group,
            )
            .await?;

        Ok(output)
    }

    /// Run the local experts on the dispatched tokens.
    fn run_local_experts(
        &self,
        tokens: &DistributedTensor,
        routing: &TokenRouting,
    ) -> Result<DistributedTensor> {
        let token_array = tokens.to_array2_f32()?;
        let num_tokens = token_array.nrows();

        // For simplicity, process all tokens with every local expert and then select.
        // In production this would use grouped GEMM or batched execution.
        let mut output = Array2::zeros((num_tokens, self.hidden_size));

        for (local_idx, expert) in self.local_experts.iter().enumerate() {
            let global_expert_idx = self.expert_start + local_idx;

            // Find which tokens route to this expert.
            let token_mask: Vec<bool> = routing
                .expert_indices
                .iter()
                .map(|indices| indices.contains(&global_expert_idx))
                .collect();

            if !token_mask.iter().any(|&m| m) {
                continue;
            }

            // Extract tokens for this expert.
            let mut expert_tokens: Vec<f32> = Vec::new();
            for (row, &m) in token_array.rows().into_iter().zip(token_mask.iter()) {
                if m {
                    expert_tokens.extend(row.iter().copied());
                }
            }

            let num_expert_tokens = expert_tokens.len() / self.hidden_size;
            if num_expert_tokens == 0 {
                continue;
            }

            // Run MLP: down(gate(x) * up(x))
            let mlp_out = self.run_mlp(&expert_tokens,
                num_expert_tokens,
                expert,
            )?;

            // Scatter back to output, applying gate weights.
            let mut expert_token_idx = 0;
            for (token_idx, &mask) in token_mask.iter().enumerate() {
                if mask {
                    // Find the weight for this expert in this token's routing
                    let weight = routing.expert_indices[token_idx]
                        .iter()
                        .position(|&idx| idx == global_expert_idx)
                        .map(|pos| routing.expert_weights[token_idx][pos])
                        .unwrap_or(1.0);

                    for d in 0..self.hidden_size {
                        output[[token_idx, d]] += mlp_out[expert_token_idx * self.hidden_size + d] * weight;
                    }
                    expert_token_idx += 1;
                }
            }
        }

        Ok(DistributedTensor::from_array2_f32(&output,
            tokens.device(),
        ))
    }

    /// Run a single expert MLP on a flat token buffer.
    fn run_mlp(
        &self,
        tokens: &[f32],
        num_tokens: usize,
        expert: &ExpertWeights,
    ) -> Result<Vec<f32>> {
        let h = self.hidden_size;
        let i = self.intermediate_size;

        // Gate projection
        let mut gate = vec![0.0f32; num_tokens * i];
        Self::matmul(tokens, &expert.gate, &mut gate, num_tokens, i, h, false, false)?;

        // Up projection
        let mut up = vec![0.0f32; num_tokens * i];
        Self::matmul(tokens, &expert.up, &mut up, num_tokens, i, h, false, false)?;

        // SwiGLU: gate * sigmoid(gate) * up
        for j in 0..(num_tokens * i) {
            let g = gate[j];
            let silu = g / (1.0 + (-g).exp());
            gate[j] = silu * up[j];
        }

        // Down projection
        let mut down = vec![0.0f32; num_tokens * h];
        Self::matmul(&gate, &expert.down, &mut down, num_tokens, h, i, false, false,
        )?;

        Ok(down)
    }

    /// Simple row-major GEMM: C = op(A) * op(B)
    fn matmul(
        a: &[f32],
        b: &[f32],
        c: &mut [f32],
        m: usize,
        n: usize,
        k: usize,
        trans_a: bool,
        trans_b: bool,
    ) -> Result<()> {
        if trans_a || trans_b {
            // Not needed for our usage, but keep for completeness.
            return Err(RullurError::Backend(
                "Transpose not supported in expert MLP matmul".to_string(),
            ));
        }
        for i in 0..m {
            for j in 0..n {
                let mut sum = 0.0f32;
                for p in 0..k {
                    sum += a[i * k + p] * b[p * n + j];
                }
                c[i * n + j] = sum;
            }
        }
        Ok(())
    }

    /// Combine expert outputs from all ranks using the routing weights.
    fn combine_expert_outputs(
        &self,
        combined: &[DistributedTensor],
        _routing: &TokenRouting,
        num_tokens: usize,
        device: Device,
    ) -> Result<DistributedTensor> {
        // Sum outputs from all ranks. Each rank contributed its local experts'
        // outputs (already weighted in run_local_experts).
        let mut output = Array2::zeros((num_tokens, self.hidden_size));
        for tensor in combined {
            let arr = tensor.to_array2_f32()?;
            let n_rows = arr.nrows().min(num_tokens);
            let n_cols = arr.ncols().min(self.hidden_size);
            for r in 0..n_rows {
                for c in 0..n_cols {
                    output[[r, c]] += arr[[r, c]];
                }
            }
        }

        Ok(DistributedTensor::from_array2_f32(&output,
            device,
        ))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::BackendConfig;
    use crate::nng_backend::NngBackend;

    #[tokio::test]
    async fn test_expert_parallel_creation() {
        let config = BackendConfig::default();
        let backend: Arc<dyn DistributedBackend> = Arc::new(NngBackend::new(config).await.unwrap());
        let group = ProcessGroup::world();

        let layer = ExpertParallelMoELayer::new(
            8,   // num_experts
            64,  // hidden_size
            128, // intermediate_size
            2,   // top_k
            backend,
            group,
        )
        .unwrap();

        assert_eq!(layer.local_experts.len(), 8);
        assert_eq!(layer.hidden_size, 64);
    }

    #[tokio::test]
    async fn test_token_routing() {
        let indices = vec![
            vec![0, 1],
            vec![2, 3],
        ];
        let weights = vec![
            vec![0.6, 0.4],
            vec![0.5, 0.5],
        ];
        let routing = TokenRouting::from_arrays(indices, weights).unwrap();
        assert_eq!(routing.num_tokens(), 2);
        assert_eq!(routing.top_k, 2);
    }

    #[tokio::test]
    async fn test_all_to_all_single_rank() {
        let config = BackendConfig::default();
        let backend: Arc<dyn DistributedBackend> = Arc::new(NngBackend::new(config).await.unwrap());
        let group = ProcessGroup::world();

        let data = vec![1.0f32; 64];
        let shape = rullur_core::TensorShape::new(vec![2, 32], rullur_core::DataType::F32);
        let tensor = DistributedTensor::from_f32(&data, shape, Device::Cpu);

        let result = all_to_all_tokens(&tensor, &backend, &group).await.unwrap();
        assert_eq!(result.len(), 1);
    }
}
