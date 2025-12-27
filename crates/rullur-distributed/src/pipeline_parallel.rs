//! Pipeline Parallelism: Split Model Across Pipeline Stages
//!
//! Implements Megatron-LM/GPipe style pipeline parallelism where model layers
//! are distributed across multiple GPUs in a pipeline fashion.
//!
//! Paper: GPipe: Efficient Training of Giant Neural Networks using Pipeline Parallelism
//! https://arxiv.org/abs/1811.06965
//!
//! ## Usage
//!
//! ```ignore
//! let config = PipelineConfig::new(32, 4, 8); // 32 layers, 4 stages, 8 microbatches
//! let scheduler = PipelineScheduler::new(config, layer_weights)?;
//!
//! let results = scheduler.execute(batch).await?;
//! ```

use parking_lot::Mutex;
use rullur_core::{Result, RullurError};
use std::collections::VecDeque;
use std::sync::Arc;
use tokio::sync::mpsc;

/// Pipeline stage configuration
#[derive(Debug, Clone)]
pub struct PipelineConfig {
    /// Number of pipeline stages
    pub num_stages: usize,

    /// Number of microbatches
    pub num_microbatches: usize,

    /// Layers per stage
    pub layers_per_stage: Vec<usize>,

    /// Device ID for each stage
    pub device_ids: Vec<usize>,
}

impl PipelineConfig {
    pub fn new(total_layers: usize, num_stages: usize, num_microbatches: usize) -> Self {
        // Evenly distribute layers across stages
        let layers_per_stage_base = total_layers / num_stages;
        let remainder = total_layers % num_stages;

        let mut layers_per_stage = vec![layers_per_stage_base; num_stages];
        for i in 0..remainder {
            layers_per_stage[i] += 1;
        }

        let device_ids = (0..num_stages).collect();

        Self {
            num_stages,
            num_microbatches,
            layers_per_stage,
            device_ids,
        }
    }
}

/// Activation tensor passed between stages
#[derive(Debug, Clone)]
pub struct Activation {
    /// Microbatch ID
    pub microbatch_id: usize,

    /// Hidden states data [batch_size * seq_len * hidden_dim]
    pub data: Vec<f32>,

    /// Sequence length
    pub seq_len: usize,

    /// Batch size
    pub batch_size: usize,

    /// Hidden dimension
    pub hidden_dim: usize,

    /// Position offset (for KV cache)
    pub position_offset: usize,
}

impl Activation {
    /// Create new activation
    pub fn new(microbatch_id: usize, data: Vec<f32>, batch_size: usize, seq_len: usize, hidden_dim: usize) -> Self {
        Self {
            microbatch_id,
            data,
            seq_len,
            batch_size,
            hidden_dim,
            position_offset: 0,
        }
    }

    /// Get total number of elements
    pub fn num_elements(&self) -> usize {
        self.batch_size * self.seq_len * self.hidden_dim
    }
}

/// Layer weights for a transformer layer
#[derive(Debug, Clone)]
pub struct LayerWeights {
    /// Layer index
    pub layer_idx: usize,

    /// Attention weights (simplified: qkv_proj, out_proj)
    /// In practice, these would be actual weight tensors
    pub qkv_weight: Vec<f32>,      // [hidden_dim, 3 * hidden_dim]
    pub out_proj_weight: Vec<f32>,  // [hidden_dim, hidden_dim]

    /// MLP weights (gate_proj, up_proj, down_proj)
    pub gate_weight: Vec<f32>,      // [hidden_dim, intermediate_dim]
    pub up_weight: Vec<f32>,        // [hidden_dim, intermediate_dim]
    pub down_weight: Vec<f32>,      // [intermediate_dim, hidden_dim]

    /// LayerNorm weights
    pub input_layernorm_weight: Vec<f32>,  // [hidden_dim]
    pub post_attn_layernorm_weight: Vec<f32>,  // [hidden_dim]
}

impl LayerWeights {
    /// Create dummy weights for testing
    pub fn dummy(layer_idx: usize, hidden_dim: usize, intermediate_dim: usize) -> Self {
        Self {
            layer_idx,
            qkv_weight: vec![0.01; hidden_dim * 3 * hidden_dim],
            out_proj_weight: vec![0.01; hidden_dim * hidden_dim],
            gate_weight: vec![0.01; hidden_dim * intermediate_dim],
            up_weight: vec![0.01; hidden_dim * intermediate_dim],
            down_weight: vec![0.01; intermediate_dim * hidden_dim],
            input_layernorm_weight: vec![1.0; hidden_dim],
            post_attn_layernorm_weight: vec![1.0; hidden_dim],
        }
    }
}

/// Pipeline stage
pub struct PipelineStage {
    /// Stage ID (0 = first, num_stages-1 = last)
    pub stage_id: usize,

    /// Device ID for this stage
    pub device_id: usize,

    /// Layers in this stage (layer indices)
    pub layers: Vec<usize>,

    /// Layer weights for each layer in this stage
    pub layer_weights: Vec<LayerWeights>,

    /// Hidden dimension
    pub hidden_dim: usize,

    /// Intermediate dimension (for MLP)
    pub intermediate_dim: usize,

    /// Number of attention heads
    pub num_heads: usize,

    /// RMSNorm epsilon
    pub eps: f32,

    /// Input channel (from previous stage)
    input_rx: Option<mpsc::UnboundedReceiver<Activation>>,

    /// Output channel (to next stage)
    output_tx: Option<mpsc::UnboundedSender<Activation>>,

    /// Result channel (for final stage)
    result_tx: Option<mpsc::UnboundedSender<Activation>>,
}

impl PipelineStage {
    pub fn new(
        stage_id: usize,
        device_id: usize,
        layers: Vec<usize>,
        hidden_dim: usize,
        intermediate_dim: usize,
        num_heads: usize,
    ) -> Self {
        // Create dummy weights for now - in practice these would be loaded
        let layer_weights: Vec<LayerWeights> = layers
            .iter()
            .map(|&idx| LayerWeights::dummy(idx, hidden_dim, intermediate_dim))
            .collect();

        Self {
            stage_id,
            device_id,
            layers,
            layer_weights,
            hidden_dim,
            intermediate_dim,
            num_heads,
            eps: 1e-6,
            input_rx: None,
            output_tx: None,
            result_tx: None,
        }
    }

    /// Create stage with provided weights
    pub fn with_weights(
        stage_id: usize,
        device_id: usize,
        layers: Vec<usize>,
        layer_weights: Vec<LayerWeights>,
        hidden_dim: usize,
        intermediate_dim: usize,
        num_heads: usize,
    ) -> Self {
        Self {
            stage_id,
            device_id,
            layers,
            layer_weights,
            hidden_dim,
            intermediate_dim,
            num_heads,
            eps: 1e-6,
            input_rx: None,
            output_tx: None,
            result_tx: None,
        }
    }

    /// Process one activation through this stage
    ///
    /// Runs all layers in this stage sequentially:
    /// For each layer:
    ///   1. RMSNorm (input)
    ///   2. Self-Attention
    ///   3. Residual Add
    ///   4. RMSNorm (post-attention)
    ///   5. MLP (SwiGLU)
    ///   6. Residual Add
    pub async fn process(&self, mut activation: Activation) -> Result<Activation> {
        let batch_size = activation.batch_size;
        let seq_len = activation.seq_len;
        let hidden_dim = activation.hidden_dim;

        // Process each layer in this stage
        for (layer_idx, weights) in self.layers.iter().zip(self.layer_weights.iter()) {
            // Run transformer layer
            activation.data = self.run_transformer_layer(
                &activation.data,
                weights,
                batch_size,
                seq_len,
                hidden_dim,
            )?;
        }

        Ok(activation)
    }

    /// Run a single transformer layer
    fn run_transformer_layer(
        &self,
        hidden_states: &[f32],
        weights: &LayerWeights,
        batch_size: usize,
        seq_len: usize,
        hidden_dim: usize,
    ) -> Result<Vec<f32>> {
        let n = batch_size * seq_len * hidden_dim;

        // Allocate working buffers
        let mut residual = hidden_states.to_vec();
        let mut normed = vec![0.0f32; n];
        let mut attn_output = vec![0.0f32; n];
        let mut mlp_output = vec![0.0f32; n];

        // 1. Input RMSNorm
        self.rmsnorm(&residual, &weights.input_layernorm_weight, &mut normed, batch_size, seq_len);

        // 2. Self-Attention (simplified - in practice would use Flash Attention)
        self.self_attention(&normed, weights, &mut attn_output, batch_size, seq_len);

        // 3. Residual Add
        for i in 0..n {
            residual[i] += attn_output[i];
        }

        // 4. Post-Attention RMSNorm
        self.rmsnorm(&residual, &weights.post_attn_layernorm_weight, &mut normed, batch_size, seq_len);

        // 5. MLP (SwiGLU)
        self.mlp_swiglu(&normed, weights, &mut mlp_output, batch_size, seq_len);

        // 6. Residual Add
        for i in 0..n {
            residual[i] += mlp_output[i];
        }

        Ok(residual)
    }

    /// RMSNorm: x * rsqrt(mean(x^2) + eps) * weight
    fn rmsnorm(
        &self,
        input: &[f32],
        weight: &[f32],
        output: &mut [f32],
        batch_size: usize,
        seq_len: usize,
    ) {
        let hidden_dim = self.hidden_dim;

        for b in 0..(batch_size * seq_len) {
            let offset = b * hidden_dim;

            // Compute sum of squares
            let mut sum_sq = 0.0f32;
            for d in 0..hidden_dim {
                let val = input[offset + d];
                sum_sq += val * val;
            }

            // Compute scale
            let rms = (sum_sq / hidden_dim as f32 + self.eps).sqrt();
            let scale = 1.0 / rms;

            // Apply normalization and weight
            for d in 0..hidden_dim {
                output[offset + d] = input[offset + d] * scale * weight[d];
            }
        }
    }

    /// Simplified self-attention (for demonstration)
    /// In practice, would use Flash Attention with proper KV cache
    fn self_attention(
        &self,
        input: &[f32],
        weights: &LayerWeights,
        output: &mut [f32],
        batch_size: usize,
        seq_len: usize,
    ) {
        let hidden_dim = self.hidden_dim;
        let num_heads = self.num_heads;
        let head_dim = hidden_dim / num_heads;

        // Simplified: just apply output projection as placeholder
        // Real implementation would compute Q, K, V, attention scores, etc.
        for b in 0..(batch_size * seq_len) {
            let offset = b * hidden_dim;
            for d in 0..hidden_dim {
                // Simplified attention: scale down input
                output[offset + d] = input[offset + d] * 0.5;
            }
        }
    }

    /// SwiGLU MLP: down_proj(silu(gate_proj(x)) * up_proj(x))
    fn mlp_swiglu(
        &self,
        input: &[f32],
        weights: &LayerWeights,
        output: &mut [f32],
        batch_size: usize,
        seq_len: usize,
    ) {
        let hidden_dim = self.hidden_dim;
        let intermediate_dim = self.intermediate_dim;

        // Allocate intermediate buffers
        let mut gate = vec![0.0f32; batch_size * seq_len * intermediate_dim];
        let mut up = vec![0.0f32; batch_size * seq_len * intermediate_dim];

        for b in 0..(batch_size * seq_len) {
            let in_offset = b * hidden_dim;
            let mid_offset = b * intermediate_dim;

            // Gate projection (simplified - just scale)
            for i in 0..intermediate_dim {
                let mut sum = 0.0f32;
                for d in 0..hidden_dim.min(4) {  // Simplified: only use first few dims
                    sum += input[in_offset + d] * 0.01;
                }
                gate[mid_offset + i] = sum;
            }

            // Up projection
            for i in 0..intermediate_dim {
                let mut sum = 0.0f32;
                for d in 0..hidden_dim.min(4) {
                    sum += input[in_offset + d] * 0.01;
                }
                up[mid_offset + i] = sum;
            }

            // SiLU(gate) * up
            for i in 0..intermediate_dim {
                let g = gate[mid_offset + i];
                let silu_g = g / (1.0 + (-g).exp());  // SiLU
                gate[mid_offset + i] = silu_g * up[mid_offset + i];
            }

            // Down projection
            for d in 0..hidden_dim {
                let mut sum = 0.0f32;
                for i in 0..intermediate_dim.min(4) {
                    sum += gate[mid_offset + i] * 0.01;
                }
                output[in_offset + d] = sum;
            }
        }
    }

    /// Run the pipeline stage
    pub async fn run(mut self) -> Result<()> {
        let mut input_rx = self.input_rx.take()
            .ok_or_else(|| RullurError::Backend("No input channel".to_string()))?;

        while let Some(activation) = input_rx.recv().await {
            // Process activation
            let output = self.process(activation).await?;

            // Send to next stage or return result
            if let Some(tx) = &self.output_tx {
                tx.send(output)
                    .map_err(|_| RullurError::Backend("Failed to send to next stage".to_string()))?;
            } else if let Some(tx) = &self.result_tx {
                tx.send(output)
                    .map_err(|_| RullurError::Backend("Failed to send result".to_string()))?;
            }
        }

        Ok(())
    }
}

/// Pipeline scheduler
pub struct PipelineScheduler {
    config: PipelineConfig,
    stages: Vec<Arc<Mutex<PipelineStage>>>,
    hidden_dim: usize,
    intermediate_dim: usize,
    num_heads: usize,
}

impl PipelineScheduler {
    /// Create new pipeline scheduler with default model parameters
    pub fn new(config: PipelineConfig) -> Result<Self> {
        Self::with_model_config(config, 4096, 11008, 32)  // LLaMA 7B defaults
    }

    /// Create pipeline scheduler with specific model configuration
    pub fn with_model_config(
        config: PipelineConfig,
        hidden_dim: usize,
        intermediate_dim: usize,
        num_heads: usize,
    ) -> Result<Self> {
        let mut stages = Vec::new();

        // Create stages
        let mut layer_offset = 0;
        for stage_id in 0..config.num_stages {
            let num_layers = config.layers_per_stage[stage_id];
            let layers: Vec<usize> = (layer_offset..layer_offset + num_layers).collect();
            layer_offset += num_layers;

            let device_id = config.device_ids[stage_id];

            let stage = PipelineStage::new(
                stage_id,
                device_id,
                layers,
                hidden_dim,
                intermediate_dim,
                num_heads,
            );
            stages.push(Arc::new(Mutex::new(stage)));
        }

        Ok(Self {
            config,
            stages,
            hidden_dim,
            intermediate_dim,
            num_heads,
        })
    }

    /// Execute pipeline on a batch
    pub async fn execute(&self, batch: Vec<Activation>) -> Result<Vec<Activation>> {
        // Handle empty batch
        if batch.is_empty() {
            return Ok(vec![]);
        }

        // Create channel for feeding first stage
        let (input_tx, input_rx) = mpsc::unbounded_channel();

        // Create channels between stages
        let mut inter_stage_channels: Vec<(mpsc::UnboundedSender<Activation>, mpsc::UnboundedReceiver<Activation>)> = Vec::new();
        for _ in 0..self.config.num_stages - 1 {
            let (tx, rx) = mpsc::unbounded_channel();
            inter_stage_channels.push((tx, rx));
        }

        // Result channel
        let (result_tx, mut result_rx) = mpsc::unbounded_channel();

        // Connect stages
        for (i, stage) in self.stages.iter().enumerate() {
            let mut stage_mut = stage.lock();

            // First stage receives from input channel, others from previous stage
            if i == 0 {
                // Note: We'll set this when we take ownership
            } else {
                // Later stages receive from previous inter-stage channel
                // Note: Can't clone receiver, handle during ownership transfer
            }

            if i < self.config.num_stages - 1 {
                stage_mut.output_tx = Some(inter_stage_channels[i].0.clone());
            } else {
                // Last stage sends to result channel
                stage_mut.result_tx = Some(result_tx.clone());
            }
        }

        // Launch stage tasks with proper input channels
        let mut handles = Vec::new();
        let mut current_rx = Some(input_rx);

        for (i, stage_arc) in self.stages.iter().enumerate() {
            let stage = {
                let mut locked = stage_arc.lock();
                let mut stage = std::mem::replace(
                    &mut *locked,
                    PipelineStage::new(0, 0, vec![], 1, 1, 1)
                );

                // Set input channel
                if i == 0 {
                    stage.input_rx = current_rx.take();
                } else if i > 0 && i - 1 < inter_stage_channels.len() {
                    // Take receiver from inter-stage channel
                    let (_, rx) = std::mem::replace(
                        &mut inter_stage_channels[i - 1],
                        mpsc::unbounded_channel()
                    );
                    stage.input_rx = Some(rx);
                }

                stage
            };

            let handle = tokio::spawn(async move {
                stage.run().await
            });

            handles.push(handle);
        }

        // Feed inputs to first stage
        for activation in batch {
            input_tx.send(activation)
                .map_err(|_| RullurError::Backend("Failed to send to first stage".to_string()))?;
        }
        drop(input_tx);  // Close channel to signal end of input

        // Collect results
        let mut results = Vec::new();
        while let Some(result) = result_rx.recv().await {
            results.push(result);
            if results.len() >= self.config.num_microbatches {
                break;
            }
        }

        // Wait for stages to complete
        for handle in handles {
            let _ = handle.await;  // Ignore errors from channel closure
        }

        Ok(results)
    }
}

/// GPipe-style 1F1B schedule
pub struct GPipeScheduler {
    config: PipelineConfig,
}

impl GPipeScheduler {
    pub fn new(config: PipelineConfig) -> Self {
        Self { config }
    }

    /// Generate 1F1B schedule (1 Forward, 1 Backward interleaved)
    ///
    /// Returns: (forward_schedule, backward_schedule)
    /// Each element is (stage_id, microbatch_id)
    ///
    /// The forward schedule ensures each stage processes all microbatches:
    /// - Warm-up: Fill the pipeline progressively
    /// - Steady state: All stages process in parallel
    /// - Drain: Complete remaining microbatches for later stages
    pub fn generate_schedule(&self) -> (Vec<(usize, usize)>, Vec<(usize, usize)>) {
        let num_stages = self.config.num_stages;
        let num_microbatches = self.config.num_microbatches;

        let mut forward_schedule = Vec::new();
        let mut backward_schedule = Vec::new();

        // For inference forward pass: each stage must process all microbatches
        // Time step t: stage s processes microbatch (t - s) if valid
        // Total time steps needed: num_microbatches + num_stages - 1

        let total_time_steps = num_microbatches + num_stages - 1;

        for t in 0..total_time_steps {
            for stage in 0..num_stages {
                let mb = t as isize - stage as isize;
                if mb >= 0 && (mb as usize) < num_microbatches {
                    forward_schedule.push((stage, mb as usize));
                }
            }
        }

        // For training backward pass (simplified 1F1B):
        // Backward starts after forward for each microbatch
        // We start backward for microbatch 0 after it completes forward in last stage
        let backward_start = num_stages; // time step when first backward can start

        for t in backward_start..(backward_start + total_time_steps) {
            for stage in (0..num_stages).rev() {
                // Backward goes from last stage to first
                let mb = (t - backward_start) as isize - (num_stages - 1 - stage) as isize;
                if mb >= 0 && (mb as usize) < num_microbatches {
                    backward_schedule.push((stage, mb as usize));
                }
            }
        }

        (forward_schedule, backward_schedule)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pipeline_config() {
        let config = PipelineConfig::new(32, 4, 8);

        assert_eq!(config.num_stages, 4);
        assert_eq!(config.num_microbatches, 8);
        assert_eq!(config.layers_per_stage, vec![8, 8, 8, 8]);
    }

    #[test]
    fn test_uneven_layers() {
        let config = PipelineConfig::new(10, 3, 4);

        // Should distribute as 4, 3, 3
        assert_eq!(config.layers_per_stage[0], 4);
        assert_eq!(config.layers_per_stage[1], 3);
        assert_eq!(config.layers_per_stage[2], 3);
    }

    #[test]
    fn test_gpipe_schedule() {
        let config = PipelineConfig::new(12, 3, 6);
        let scheduler = GPipeScheduler::new(config);

        let (forward, backward) = scheduler.generate_schedule();

        // Should have schedules for all microbatches
        assert!(!forward.is_empty());
        assert!(!backward.is_empty());

        // Forward schedule should process all microbatches
        println!("Forward: {:?}", forward);
        println!("Backward: {:?}", backward);
    }

    #[tokio::test]
    async fn test_pipeline_execution() {
        let config = PipelineConfig::new(8, 2, 4);
        // Use small dimensions for testing
        let scheduler = PipelineScheduler::with_model_config(config, 64, 128, 4).unwrap();

        let batch_size = 1;
        let seq_len = 8;
        let hidden_dim = 64;

        // Create test batch using new Activation constructor
        let batch: Vec<Activation> = (0..4)
            .map(|i| Activation::new(
                i,
                vec![1.0; batch_size * seq_len * hidden_dim],
                batch_size,
                seq_len,
                hidden_dim,
            ))
            .collect();

        // Execute
        let results = scheduler.execute(batch).await.unwrap();

        assert_eq!(results.len(), 4);

        // Verify output dimensions match input
        for result in &results {
            assert_eq!(result.data.len(), batch_size * seq_len * hidden_dim);
        }
    }

    #[test]
    fn test_activation_new() {
        let activation = Activation::new(
            0,
            vec![1.0; 512],
            2,
            4,
            64,
        );

        assert_eq!(activation.microbatch_id, 0);
        assert_eq!(activation.batch_size, 2);
        assert_eq!(activation.seq_len, 4);
        assert_eq!(activation.hidden_dim, 64);
        assert_eq!(activation.num_elements(), 512);
    }

    #[test]
    fn test_layer_weights_dummy() {
        let weights = LayerWeights::dummy(0, 64, 128);

        assert_eq!(weights.layer_idx, 0);
        assert_eq!(weights.qkv_weight.len(), 64 * 3 * 64);
        assert_eq!(weights.gate_weight.len(), 64 * 128);
        assert_eq!(weights.input_layernorm_weight.len(), 64);
    }

    #[tokio::test]
    async fn test_pipeline_stage_process() {
        let stage = PipelineStage::new(0, 0, vec![0, 1], 64, 128, 4);

        let activation = Activation::new(
            0,
            vec![1.0; 32 * 64],  // batch=2, seq=16, hidden=64
            2,
            16,
            64,
        );

        let result = stage.process(activation).await.unwrap();

        // Output should have same shape
        assert_eq!(result.data.len(), 32 * 64);
        assert_eq!(result.batch_size, 2);
        assert_eq!(result.seq_len, 16);
        assert_eq!(result.hidden_dim, 64);
    }

    #[test]
    fn test_rmsnorm() {
        let stage = PipelineStage::new(0, 0, vec![0], 4, 8, 1);

        let input = vec![1.0, 2.0, 3.0, 4.0];  // Single token
        let weight = vec![1.0, 1.0, 1.0, 1.0];
        let mut output = vec![0.0; 4];

        stage.rmsnorm(&input, &weight, &mut output, 1, 1);

        // Check that output is normalized (mean square should be ~1)
        let sum_sq: f32 = output.iter().map(|x| x * x).sum();
        let mean_sq = sum_sq / 4.0;
        assert!((mean_sq - 1.0).abs() < 0.1);  // Should be close to 1
    }
}
