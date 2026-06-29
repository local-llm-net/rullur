//! Mamba model decomposer
//!
//! Mamba is a state-space model with:
//! - Selective Scan (input-dependent state transitions)
//! - Causal 1D convolution
//! - No attention mechanism
//! - Linear time complexity
//!
//! Architecture flow:
//! input -> in_proj -> split(x, z) -> conv1d(x) -> x_proj -> SSM -> gate(z) -> out_proj

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Weights for a single Mamba layer
#[derive(Clone)]
pub struct MambaLayerWeights {
    /// Input projection weight [d_model, 2*d_inner]
    pub in_proj: TensorId,
    /// Causal conv1d weight [d_inner, 1, d_conv]
    pub conv1d_weight: TensorId,
    /// Causal conv1d bias [d_inner]
    pub conv1d_bias: TensorId,
    /// x projection (dt/B/C) weight [d_inner, dt_rank + 2*d_state]
    pub x_proj: TensorId,
    /// Delta projection weight [dt_rank, d_inner]
    pub dt_proj_weight: TensorId,
    /// Delta projection bias [d_inner]
    pub dt_proj_bias: TensorId,
    /// A log (learned log of A matrix) [d_inner, d_state]
    pub a_log: TensorId,
    /// D (skip connection) [d_inner]
    pub d: TensorId,
    /// Output projection weight [d_inner, d_model]
    pub out_proj: TensorId,
    /// Layer norm weight [d_model]
    pub norm: TensorId,
}

/// Mamba configuration parameters
#[derive(Clone)]
pub struct MambaConfig {
    /// Model dimension
    pub d_model: usize,
    /// State dimension (typically 16)
    pub d_state: usize,
    /// Inner dimension (d_model * expand)
    pub d_inner: usize,
    /// Conv kernel size (typically 4)
    pub d_conv: usize,
    /// Expansion factor (typically 2)
    pub expand: usize,
    /// Delta rank (typically d_model / 16)
    pub dt_rank: usize,
}

impl MambaConfig {
    /// Create default Mamba config from metadata
    pub fn from_metadata(metadata: &ModelMetadata) -> Self {
        let d_model = metadata.hidden_size;
        let expand = 2;
        let d_inner = d_model * expand;
        Self {
            d_model,
            d_state: 16,
            d_inner,
            d_conv: 4,
            expand,
            dt_rank: d_model / 16,
        }
    }
}

/// Mamba decomposer
pub struct MambaDecomposer {
    metadata: ModelMetadata,
    config: MambaConfig,
}

impl MambaDecomposer {
    /// Create a new Mamba decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        let config = MambaConfig::from_metadata(&metadata);
        Self { metadata, config }
    }

    /// Create with custom config
    pub fn with_config(metadata: ModelMetadata, config: MambaConfig) -> Self {
        Self { metadata, config }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Get config
    pub fn config(&self) -> &MambaConfig {
        &self.config
    }

    /// Decompose the Mamba mixer block
    pub fn decompose_mamba_block(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &MambaLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let d_model = self.config.d_model;
        let d_inner = self.config.d_inner;
        let d_state = self.config.d_state;
        let d_conv = self.config.d_conv;
        let dt_rank = self.config.dt_rank;

        // 1. Input projection: [batch, seq, d_model] -> [batch, seq, 2*d_inner]
        let in_proj_shape = TensorShape::new(vec![batch_size, seq_len, 2 * d_inner], DataType::F32);
        let in_proj_out = builder.alloc_tensor(in_proj_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: 2 * d_inner,
                k: d_model,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, weights.in_proj],
            vec![in_proj_out],
            (2 * batch_size * seq_len * d_model * 2 * d_inner) as u64,
        )?;

        // 2. Split into x and z: [batch, seq, 2*d_inner] -> [batch, seq, d_inner] x 2
        let x_shape = TensorShape::new(vec![batch_size, seq_len, d_inner], DataType::F32);
        let z_shape = x_shape.clone();
        let x = builder.alloc_tensor(x_shape.clone());
        let z = builder.alloc_tensor(z_shape);

        builder.add_op(
            MicroOpType::Split {
                axis: 2,
                num_splits: 2,
            },
            vec![in_proj_out],
            vec![x, z],
            (batch_size * seq_len * 2 * d_inner) as u64,
        )?;

        // 3. Causal Conv1D on x
        let conv_out_shape = TensorShape::new(vec![batch_size, seq_len, d_inner], DataType::F32);
        let conv_out = builder.alloc_tensor(conv_out_shape);

        builder.add_op(
            MicroOpType::CausalConv1D {
                in_channels: d_inner,
                kernel_size: d_conv,
                groups: d_inner, // depthwise
            },
            vec![x, weights.conv1d_weight, weights.conv1d_bias],
            vec![conv_out],
            (batch_size * seq_len * d_inner * d_conv) as u64,
        )?;

        // 4. SiLU activation on conv output
        let silu_out = builder.alloc_tensor(x_shape.clone());

        builder.add_op(
            MicroOpType::Silu,
            vec![conv_out],
            vec![silu_out],
            (batch_size * seq_len * d_inner) as u64,
        )?;

        // 5. x_proj: [batch, seq, d_inner] -> [batch, seq, dt_rank + 2*d_state]
        let x_proj_dim = dt_rank + 2 * d_state;
        let x_proj_shape = TensorShape::new(vec![batch_size, seq_len, x_proj_dim], DataType::F32);
        let x_proj_out = builder.alloc_tensor(x_proj_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: x_proj_dim,
                k: d_inner,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![silu_out, weights.x_proj],
            vec![x_proj_out],
            (2 * batch_size * seq_len * d_inner * x_proj_dim) as u64,
        )?;

        // 6. SSM Discretize: compute A_bar, B_bar from continuous params
        let a_bar_shape =
            TensorShape::new(vec![batch_size, seq_len, d_inner, d_state], DataType::F32);
        let b_bar_shape = a_bar_shape.clone();
        let a_bar = builder.alloc_tensor(a_bar_shape);
        let b_bar = builder.alloc_tensor(b_bar_shape);

        builder.add_op(
            MicroOpType::SSMDiscretize {
                d_state,
                d_inner,
                dt_rank,
            },
            vec![
                x_proj_out,
                weights.a_log,
                weights.dt_proj_weight,
                weights.dt_proj_bias,
            ],
            vec![a_bar, b_bar],
            (batch_size * seq_len * d_inner * d_state * 2) as u64,
        )?;

        // 7. Selective Scan
        let ssm_out_shape = TensorShape::new(vec![batch_size, seq_len, d_inner], DataType::F32);
        let ssm_out = builder.alloc_tensor(ssm_out_shape);

        builder.add_op(
            MicroOpType::SelectiveScan {
                d_model,
                d_state,
                d_inner,
                d_conv,
                expand: self.config.expand,
            },
            vec![silu_out, a_bar, b_bar, weights.d],
            vec![ssm_out],
            (batch_size * seq_len * d_inner * d_state * 4) as u64,
        )?;

        // 8. Mamba Gate: output = ssm_output * silu(z)
        let gated_out = builder.alloc_tensor(x_shape);

        builder.add_op(
            MicroOpType::MambaGate { d_inner },
            vec![ssm_out, z],
            vec![gated_out],
            (batch_size * seq_len * d_inner * 2) as u64,
        )?;

        // 9. Output projection: [batch, seq, d_inner] -> [batch, seq, d_model]
        let out_proj_shape = TensorShape::new(vec![batch_size, seq_len, d_model], DataType::F32);
        let output = builder.alloc_tensor(out_proj_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: d_model,
                k: d_inner,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![gated_out, weights.out_proj],
            vec![output],
            (2 * batch_size * seq_len * d_inner * d_model) as u64,
        )?;

        Ok(output)
    }

    /// Decompose RMS normalization
    pub fn decompose_rms_norm(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weight: TensorId,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let d_model = self.config.d_model;
        let output_shape = TensorShape::new(vec![batch_size, seq_len, d_model], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::RmsNormWeighted {
                hidden_size: d_model,
                eps: self.metadata.rms_norm_eps,
            },
            vec![input, weight],
            vec![output],
            (batch_size * seq_len * d_model) as u64,
        )?;

        Ok(output)
    }

    /// Decompose a full Mamba layer (norm + mixer + residual)
    pub fn decompose_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &MambaLayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let d_model = self.config.d_model;

        // 1. Pre-norm
        let normed = self.decompose_rms_norm(builder, input, weights.norm, batch_size, seq_len)?;

        // 2. Mamba block
        let mamba_out =
            self.decompose_mamba_block(builder, normed, weights, batch_size, seq_len)?;

        // 3. Residual connection
        let output_shape = TensorShape::new(vec![batch_size, seq_len, d_model], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::ElementwiseBinary { op: BinaryOp::Add },
            vec![input, mamba_out],
            vec![output],
            (batch_size * seq_len * d_model) as u64,
        )?;

        Ok(output)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_model_loader::ModelArchitecture;

    fn mamba_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::Mamba,
            num_layers: 48,
            hidden_size: 768,
            intermediate_size: 1536,
            num_heads: 1, // Not used in Mamba
            num_kv_heads: 1,
            vocab_size: 50280,
            max_seq_len: 2048,
            rope_theta: 10000.0, // Not used
            rms_norm_eps: 1e-5,
            sliding_window: None,
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            has_attention_bias: false,
            eos_token_id: None,
        }
    }

    #[test]
    fn test_mamba_block_decomposition() {
        let metadata = mamba_metadata();
        let decomposer = MambaDecomposer::new(metadata.clone());
        let config = decomposer.config();

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 128;
        let d_model = config.d_model;
        let d_inner = config.d_inner;
        let d_state = config.d_state;
        let d_conv = config.d_conv;
        let dt_rank = config.dt_rank;
        let x_proj_dim = dt_rank + 2 * d_state;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, d_model], DataType::F32);
        let input = builder.alloc_tensor(input_shape);

        let weights = MambaLayerWeights {
            in_proj: builder
                .alloc_tensor(TensorShape::new(vec![d_model, 2 * d_inner], DataType::F32)),
            conv1d_weight: builder
                .alloc_tensor(TensorShape::new(vec![d_inner, 1, d_conv], DataType::F32)),
            conv1d_bias: builder.alloc_tensor(TensorShape::new(vec![d_inner], DataType::F32)),
            x_proj: builder
                .alloc_tensor(TensorShape::new(vec![d_inner, x_proj_dim], DataType::F32)),
            dt_proj_weight: builder
                .alloc_tensor(TensorShape::new(vec![dt_rank, d_inner], DataType::F32)),
            dt_proj_bias: builder.alloc_tensor(TensorShape::new(vec![d_inner], DataType::F32)),
            a_log: builder.alloc_tensor(TensorShape::new(vec![d_inner, d_state], DataType::F32)),
            d: builder.alloc_tensor(TensorShape::new(vec![d_inner], DataType::F32)),
            out_proj: builder.alloc_tensor(TensorShape::new(vec![d_inner, d_model], DataType::F32)),
            norm: builder.alloc_tensor(TensorShape::new(vec![d_model], DataType::F32)),
        };

        let _output = decomposer
            .decompose_mamba_block(&mut builder, input, &weights, batch_size, seq_len)
            .unwrap();

        // Operations: in_proj + split + conv1d + silu + x_proj + discretize + scan + gate + out_proj = 9
        assert_eq!(builder.graph_mut().num_ops(), 9);
    }

    #[test]
    fn test_mamba_layer_decomposition() {
        let metadata = mamba_metadata();
        let decomposer = MambaDecomposer::new(metadata.clone());
        let config = decomposer.config();

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 64;
        let d_model = config.d_model;
        let d_inner = config.d_inner;
        let d_state = config.d_state;
        let d_conv = config.d_conv;
        let dt_rank = config.dt_rank;
        let x_proj_dim = dt_rank + 2 * d_state;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, d_model], DataType::F32);
        let input = builder.alloc_tensor(input_shape);

        let weights = MambaLayerWeights {
            in_proj: builder
                .alloc_tensor(TensorShape::new(vec![d_model, 2 * d_inner], DataType::F32)),
            conv1d_weight: builder
                .alloc_tensor(TensorShape::new(vec![d_inner, 1, d_conv], DataType::F32)),
            conv1d_bias: builder.alloc_tensor(TensorShape::new(vec![d_inner], DataType::F32)),
            x_proj: builder
                .alloc_tensor(TensorShape::new(vec![d_inner, x_proj_dim], DataType::F32)),
            dt_proj_weight: builder
                .alloc_tensor(TensorShape::new(vec![dt_rank, d_inner], DataType::F32)),
            dt_proj_bias: builder.alloc_tensor(TensorShape::new(vec![d_inner], DataType::F32)),
            a_log: builder.alloc_tensor(TensorShape::new(vec![d_inner, d_state], DataType::F32)),
            d: builder.alloc_tensor(TensorShape::new(vec![d_inner], DataType::F32)),
            out_proj: builder.alloc_tensor(TensorShape::new(vec![d_inner, d_model], DataType::F32)),
            norm: builder.alloc_tensor(TensorShape::new(vec![d_model], DataType::F32)),
        };

        let _output = decomposer
            .decompose_layer(&mut builder, input, &weights, batch_size, seq_len)
            .unwrap();

        // Operations: norm + mamba_block (9) + residual = 11
        assert_eq!(builder.graph_mut().num_ops(), 11);
    }
}
