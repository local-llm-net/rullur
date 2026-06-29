//! Mamba2 model decomposer
//!
//! Mamba2 uses Structured State-Space Duality (SSD) with:
//! - Head structure for GPU parallelism
//! - Chunked parallel scan for efficiency
//! - Larger state dimension than Mamba-1

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::{BinaryOp, MicroOpType};
use rullur_model_loader::ModelMetadata;

use crate::graph::GraphBuilder;

/// Weights for a single Mamba2 layer
#[derive(Clone)]
pub struct Mamba2LayerWeights {
    /// Input projection weight
    pub in_proj: TensorId,
    /// Causal conv1d weight
    pub conv1d_weight: TensorId,
    /// Causal conv1d bias
    pub conv1d_bias: TensorId,
    /// A log (learned log of A matrix)
    pub a_log: TensorId,
    /// D (skip connection)
    pub d: TensorId,
    /// dt bias
    pub dt_bias: TensorId,
    /// Output norm weight
    pub norm: TensorId,
    /// Output projection weight
    pub out_proj: TensorId,
    /// Layer norm weight
    pub layer_norm: TensorId,
}

/// Mamba2 configuration parameters
#[derive(Clone)]
pub struct Mamba2Config {
    /// Model dimension
    pub d_model: usize,
    /// State dimension per head (typically 64-128)
    pub d_state: usize,
    /// Number of heads
    pub nheads: usize,
    /// Dimension per head
    pub headdim: usize,
    /// Chunk size for parallel scan (typically 256)
    pub chunk_size: usize,
    /// Conv kernel size
    pub d_conv: usize,
    /// Expansion factor
    pub expand: usize,
}

impl Mamba2Config {
    /// Create default Mamba2 config from metadata
    pub fn from_metadata(metadata: &ModelMetadata) -> Self {
        let d_model = metadata.hidden_size;
        let nheads = 8;
        let headdim = d_model / nheads;
        Self {
            d_model,
            d_state: 64,
            nheads,
            headdim,
            chunk_size: 256,
            d_conv: 4,
            expand: 2,
        }
    }
}

/// Mamba2 decomposer
pub struct Mamba2Decomposer {
    metadata: ModelMetadata,
    config: Mamba2Config,
}

impl Mamba2Decomposer {
    /// Create a new Mamba2 decomposer
    pub fn new(metadata: ModelMetadata) -> Self {
        let config = Mamba2Config::from_metadata(&metadata);
        Self { metadata, config }
    }

    /// Create with custom config
    pub fn with_config(metadata: ModelMetadata, config: Mamba2Config) -> Self {
        Self { metadata, config }
    }

    /// Get metadata
    pub fn metadata(&self) -> &ModelMetadata {
        &self.metadata
    }

    /// Get config
    pub fn config(&self) -> &Mamba2Config {
        &self.config
    }

    /// Decompose the Mamba2 mixer block using SSD
    pub fn decompose_mamba2_block(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Mamba2LayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let d_model = self.config.d_model;
        let d_state = self.config.d_state;
        let nheads = self.config.nheads;
        let headdim = self.config.headdim;
        let chunk_size = self.config.chunk_size;
        let d_conv = self.config.d_conv;
        let d_inner = d_model * self.config.expand;

        // 1. Input projection
        let in_proj_dim = d_inner + 2 * nheads * d_state + nheads;
        let in_proj_shape = TensorShape::new(vec![batch_size, seq_len, in_proj_dim], DataType::F32);
        let in_proj_out = builder.alloc_tensor(in_proj_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: in_proj_dim,
                k: d_model,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![input, weights.in_proj],
            vec![in_proj_out],
            (2 * batch_size * seq_len * d_model * in_proj_dim) as u64,
        )?;

        // 2. Split projections
        let xz_shape = TensorShape::new(vec![batch_size, seq_len, d_inner], DataType::F32);
        let bc_shape = TensorShape::new(
            vec![batch_size, seq_len, 2 * nheads * d_state],
            DataType::F32,
        );
        let dt_shape = TensorShape::new(vec![batch_size, seq_len, nheads], DataType::F32);
        let xz = builder.alloc_tensor(xz_shape.clone());
        let bc = builder.alloc_tensor(bc_shape);
        let dt = builder.alloc_tensor(dt_shape);

        builder.add_op(
            MicroOpType::Split {
                axis: 2,
                num_splits: 3,
            },
            vec![in_proj_out],
            vec![xz, bc, dt],
            (batch_size * seq_len * in_proj_dim) as u64,
        )?;

        // 3. Split x and z
        let x_shape = TensorShape::new(vec![batch_size, seq_len, d_inner / 2], DataType::F32);
        let z_shape = x_shape.clone();
        let x = builder.alloc_tensor(x_shape.clone());
        let z = builder.alloc_tensor(z_shape);

        builder.add_op(
            MicroOpType::Split {
                axis: 2,
                num_splits: 2,
            },
            vec![xz],
            vec![x, z],
            (batch_size * seq_len * d_inner) as u64,
        )?;

        // 4. Causal Conv1D
        let conv_out = builder.alloc_tensor(x_shape.clone());

        builder.add_op(
            MicroOpType::CausalConv1D {
                in_channels: d_inner / 2,
                kernel_size: d_conv,
                groups: d_inner / 2,
            },
            vec![x, weights.conv1d_weight, weights.conv1d_bias],
            vec![conv_out],
            (batch_size * seq_len * d_inner / 2 * d_conv) as u64,
        )?;

        // 5. SiLU activation
        let silu_out = builder.alloc_tensor(x_shape.clone());

        builder.add_op(
            MicroOpType::Silu,
            vec![conv_out],
            vec![silu_out],
            (batch_size * seq_len * d_inner / 2) as u64,
        )?;

        // 6. Structured State-Space Duality (SSD)
        let ssd_out_shape = TensorShape::new(vec![batch_size, seq_len, d_model], DataType::F32);
        let ssd_out = builder.alloc_tensor(ssd_out_shape);

        builder.add_op(
            MicroOpType::SSD {
                d_model,
                d_state,
                nheads,
                headdim,
                chunk_size,
            },
            vec![silu_out, bc, dt, weights.a_log, weights.d, weights.dt_bias],
            vec![ssd_out],
            (batch_size * seq_len * d_model * d_state) as u64,
        )?;

        // 7. RMSNorm on SSD output
        let norm_out_shape = TensorShape::new(vec![batch_size, seq_len, d_model], DataType::F32);
        let norm_out = builder.alloc_tensor(norm_out_shape);

        builder.add_op(
            MicroOpType::RmsNormWeighted {
                hidden_size: d_model,
                eps: self.metadata.rms_norm_eps,
            },
            vec![ssd_out, weights.norm],
            vec![norm_out],
            (batch_size * seq_len * d_model) as u64,
        )?;

        // 8. Gate with z (SiLU activation)
        let gated_shape = TensorShape::new(vec![batch_size, seq_len, d_model], DataType::F32);
        let gated_out = builder.alloc_tensor(gated_shape);

        builder.add_op(
            MicroOpType::MambaGate { d_inner: d_model },
            vec![norm_out, z],
            vec![gated_out],
            (batch_size * seq_len * d_model * 2) as u64,
        )?;

        // 9. Output projection
        let output_shape = TensorShape::new(vec![batch_size, seq_len, d_model], DataType::F32);
        let output = builder.alloc_tensor(output_shape);

        builder.add_op(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size * seq_len,
                n: d_model,
                k: d_model,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![gated_out, weights.out_proj],
            vec![output],
            (2 * batch_size * seq_len * d_model * d_model) as u64,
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

    /// Decompose a full Mamba2 layer
    pub fn decompose_layer(
        &self,
        builder: &mut GraphBuilder,
        input: TensorId,
        weights: &Mamba2LayerWeights,
        batch_size: usize,
        seq_len: usize,
    ) -> Result<TensorId> {
        let d_model = self.config.d_model;

        // 1. Pre-norm
        let normed =
            self.decompose_rms_norm(builder, input, weights.layer_norm, batch_size, seq_len)?;

        // 2. Mamba2 block
        let mamba_out =
            self.decompose_mamba2_block(builder, normed, weights, batch_size, seq_len)?;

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

    fn mamba2_metadata() -> ModelMetadata {
        ModelMetadata {
            architecture: ModelArchitecture::Mamba2,
            num_layers: 64,
            hidden_size: 768,
            intermediate_size: 1536,
            num_heads: 8,
            num_kv_heads: 8,
            vocab_size: 50280,
            max_seq_len: 4096,
            rope_theta: 10000.0,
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
    fn test_mamba2_block_decomposition() {
        let metadata = mamba2_metadata();
        let decomposer = Mamba2Decomposer::new(metadata.clone());
        let config = decomposer.config();

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 128;
        let d_model = config.d_model;
        let d_inner = d_model * config.expand;
        let d_state = config.d_state;
        let nheads = config.nheads;
        let d_conv = config.d_conv;
        let in_proj_dim = d_inner + 2 * nheads * d_state + nheads;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, d_model], DataType::F32);
        let input = builder.alloc_tensor(input_shape);

        let weights = Mamba2LayerWeights {
            in_proj: builder
                .alloc_tensor(TensorShape::new(vec![d_model, in_proj_dim], DataType::F32)),
            conv1d_weight: builder.alloc_tensor(TensorShape::new(
                vec![d_inner / 2, 1, d_conv],
                DataType::F32,
            )),
            conv1d_bias: builder.alloc_tensor(TensorShape::new(vec![d_inner / 2], DataType::F32)),
            a_log: builder.alloc_tensor(TensorShape::new(vec![nheads], DataType::F32)),
            d: builder.alloc_tensor(TensorShape::new(vec![nheads], DataType::F32)),
            dt_bias: builder.alloc_tensor(TensorShape::new(vec![nheads], DataType::F32)),
            norm: builder.alloc_tensor(TensorShape::new(vec![d_model], DataType::F32)),
            out_proj: builder.alloc_tensor(TensorShape::new(vec![d_model, d_model], DataType::F32)),
            layer_norm: builder.alloc_tensor(TensorShape::new(vec![d_model], DataType::F32)),
        };

        let _output = decomposer
            .decompose_mamba2_block(&mut builder, input, &weights, batch_size, seq_len)
            .unwrap();

        // Operations: in_proj + split1 + split2 + conv1d + silu + ssd + norm + gate + out_proj = 9
        assert_eq!(builder.graph_mut().num_ops(), 9);
    }

    #[test]
    fn test_mamba2_layer_decomposition() {
        let metadata = mamba2_metadata();
        let decomposer = Mamba2Decomposer::new(metadata.clone());
        let config = decomposer.config();

        let mut builder = GraphBuilder::new();

        let batch_size = 1;
        let seq_len = 64;
        let d_model = config.d_model;
        let d_inner = d_model * config.expand;
        let d_state = config.d_state;
        let nheads = config.nheads;
        let d_conv = config.d_conv;
        let in_proj_dim = d_inner + 2 * nheads * d_state + nheads;

        let input_shape = TensorShape::new(vec![batch_size, seq_len, d_model], DataType::F32);
        let input = builder.alloc_tensor(input_shape);

        let weights = Mamba2LayerWeights {
            in_proj: builder
                .alloc_tensor(TensorShape::new(vec![d_model, in_proj_dim], DataType::F32)),
            conv1d_weight: builder.alloc_tensor(TensorShape::new(
                vec![d_inner / 2, 1, d_conv],
                DataType::F32,
            )),
            conv1d_bias: builder.alloc_tensor(TensorShape::new(vec![d_inner / 2], DataType::F32)),
            a_log: builder.alloc_tensor(TensorShape::new(vec![nheads], DataType::F32)),
            d: builder.alloc_tensor(TensorShape::new(vec![nheads], DataType::F32)),
            dt_bias: builder.alloc_tensor(TensorShape::new(vec![nheads], DataType::F32)),
            norm: builder.alloc_tensor(TensorShape::new(vec![d_model], DataType::F32)),
            out_proj: builder.alloc_tensor(TensorShape::new(vec![d_model, d_model], DataType::F32)),
            layer_norm: builder.alloc_tensor(TensorShape::new(vec![d_model], DataType::F32)),
        };

        let _output = decomposer
            .decompose_layer(&mut builder, input, &weights, batch_size, seq_len)
            .unwrap();

        // Operations: layer_norm + mamba2_block (9) + residual = 11
        assert_eq!(builder.graph_mut().num_ops(), 11);
    }
}
