//! Weight quantization utilities for model compression

use crate::{ModelMetadata, ModelWeights};
use rullur_core::{
    quantize_tensor, quantize_to_int4_packed, quantize_to_nf4, DataType, QuantizationParams,
    QuantizationStrategy, Result, RullurError, TurboQuantBits, TurboQuantCache, TurboQuantConfig,
};
use std::collections::HashMap;

/// Configuration for weight quantization
#[derive(Debug, Clone)]
pub struct QuantizationConfig {
    /// Target data type (INT4, INT8, NF4)
    pub target_dtype: DataType,

    /// Quantization strategy
    pub strategy: QuantizationStrategy,

    /// Layers to skip quantization (e.g., first/last layers)
    pub skip_layers: Vec<String>,

    /// Use symmetric vs asymmetric quantization
    pub symmetric: bool,
}

impl Default for QuantizationConfig {
    fn default() -> Self {
        Self {
            target_dtype: DataType::INT8,
            strategy: QuantizationStrategy::PerTensor,
            skip_layers: vec![
                "model.embed_tokens.weight".to_string(),
                "lm_head.weight".to_string(),
            ],
            symmetric: true,
        }
    }
}

impl QuantizationConfig {
    /// Create INT8 quantization config
    pub fn int8() -> Self {
        Self {
            target_dtype: DataType::INT8,
            ..Default::default()
        }
    }

    /// Create INT4 quantization config with group-wise quantization
    pub fn int4_grouped(group_size: usize) -> Self {
        Self {
            target_dtype: DataType::INT4,
            strategy: QuantizationStrategy::GroupWise { group_size },
            ..Default::default()
        }
    }

    /// Create NF4 quantization config (QLoRA-style)
    pub fn nf4() -> Self {
        Self {
            target_dtype: DataType::NF4,
            strategy: QuantizationStrategy::PerTensor,
            ..Default::default()
        }
    }

    /// Create TurboQuant 4-bit config (near-lossless KV cache compression)
    pub fn tq4(dim: usize) -> Self {
        Self {
            target_dtype: DataType::TQ4,
            strategy: QuantizationStrategy::GroupWise { group_size: dim },
            skip_layers: vec![
                "model.embed_tokens.weight".to_string(),
                "lm_head.weight".to_string(),
            ],
            symmetric: true,
        }
    }

    /// Create TurboQuant 3-bit config (higher compression, minor quality impact)
    pub fn tq3(dim: usize) -> Self {
        Self {
            target_dtype: DataType::TQ3,
            strategy: QuantizationStrategy::GroupWise { group_size: dim },
            skip_layers: vec![
                "model.embed_tokens.weight".to_string(),
                "lm_head.weight".to_string(),
            ],
            symmetric: true,
        }
    }
}

/// Quantized model weights
pub struct QuantizedWeights {
    /// Quantized weight tensors (packed format)
    pub tensors: HashMap<String, Vec<u8>>,

    /// Quantization parameters for each tensor
    pub params: HashMap<String, QuantizationParams>,

    /// Original metadata
    pub metadata: ModelMetadata,

    /// Quantization configuration used
    pub config: QuantizationConfig,
}

impl QuantizedWeights {
    /// Get the compression ratio
    pub fn compression_ratio(&self, original: &ModelWeights) -> f32 {
        let original_size: usize = original.tensors.values().map(|v| v.len()).sum();
        let quantized_size: usize = self.tensors.values().map(|v| v.len()).sum();

        original_size as f32 / quantized_size as f32
    }

    /// Get total size in bytes
    pub fn total_size_bytes(&self) -> usize {
        self.tensors.values().map(|v| v.len()).sum()
    }

    /// Get total size in MB
    pub fn total_size_mb(&self) -> f32 {
        self.total_size_bytes() as f32 / (1024.0 * 1024.0)
    }
}

/// Quantize model weights
pub fn quantize_model_weights(
    weights: &ModelWeights,
    config: QuantizationConfig,
) -> Result<QuantizedWeights> {
    let mut quantized_tensors = HashMap::new();
    let mut quantization_params = HashMap::new();

    for (name, tensor_bytes) in &weights.tensors {
        // Skip layers that shouldn't be quantized
        if config.skip_layers.iter().any(|skip| name.contains(skip)) {
            // Keep in FP32
            quantized_tensors.insert(name.clone(), tensor_bytes.clone());
            continue;
        }

        // Convert bytes to f32 values
        let float_values: Vec<f32> = tensor_bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        // Compute quantization parameters
        let params = compute_quantization_params(&float_values, &config)?;

        // Quantize based on target dtype
        let quantized_bytes = match config.target_dtype {
            DataType::INT8 => {
                let quantized = quantize_tensor(&float_values, &params)?;
                quantized.iter().map(|&v| v as u8).collect()
            }
            DataType::INT4 => quantize_to_int4_packed(&float_values, &params)?,
            DataType::NF4 => {
                let scale = compute_scale(&float_values);
                quantize_to_nf4(&float_values, scale)
            }
            DataType::TQ4 | DataType::TQ3 => {
                let bits = if config.target_dtype == DataType::TQ4 {
                    4
                } else {
                    3
                };
                let dim = match &config.strategy {
                    QuantizationStrategy::GroupWise { group_size } => *group_size,
                    _ => 128,
                };
                let tq_config = TurboQuantConfig {
                    bits: if bits == 4 {
                        TurboQuantBits::Bits4
                    } else {
                        TurboQuantBits::Bits3
                    },
                    dim,
                    residual_window: 128,
                    seed: Some(42),
                    mse_optimal: true,
                };
                let mut cache = TurboQuantCache::new(tq_config);
                let num_vectors = float_values.len().div_ceil(dim);
                let padded_len = num_vectors * dim;
                let mut padded = float_values.clone();
                padded.resize(padded_len, 0.0);
                let (indices, _norms) = cache
                    .quantize(&padded, num_vectors)
                    .map_err(|e| RullurError::Backend(format!("TurboQuant failed: {}", e)))?;
                indices
            }
            _ => {
                return Err(RullurError::Backend(format!(
                    "Unsupported quantization dtype: {:?}",
                    config.target_dtype
                )));
            }
        };

        quantized_tensors.insert(name.clone(), quantized_bytes);
        quantization_params.insert(name.clone(), params);

        // Log progress for large models
        if quantized_tensors.len() % 50 == 0 {
            println!(
                "Quantized {} / {} tensors",
                quantized_tensors.len(),
                weights.tensors.len()
            );
        }
    }

    Ok(QuantizedWeights {
        tensors: quantized_tensors,
        params: quantization_params,
        metadata: weights.metadata.clone(),
        config,
    })
}

/// Compute quantization parameters from tensor values
fn compute_quantization_params(
    values: &[f32],
    config: &QuantizationConfig,
) -> Result<QuantizationParams> {
    let min = values.iter().cloned().fold(f32::INFINITY, f32::min);
    let max = values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);

    QuantizationParams::from_range(min, max, config.target_dtype)
}

/// Compute scale factor for symmetric quantization
fn compute_scale(values: &[f32]) -> f32 {
    let max_abs = values.iter().map(|v| v.abs()).fold(0.0f32, f32::max);

    max_abs / 127.0 // For INT8 range
}

/// Per-channel quantization for weight matrices
pub fn quantize_per_channel(
    weight_matrix: &[f32],
    rows: usize,
    cols: usize,
    target_dtype: DataType,
) -> Result<(Vec<u8>, Vec<QuantizationParams>)> {
    let mut quantized = Vec::new();
    let mut params_per_channel = Vec::new();

    // Quantize each row (output channel) separately
    for row_idx in 0..rows {
        let row_start = row_idx * cols;
        let row_end = row_start + cols;
        let row_values = &weight_matrix[row_start..row_end];

        // Compute per-channel parameters
        let min = row_values.iter().cloned().fold(f32::INFINITY, f32::min);
        let max = row_values.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
        let params = QuantizationParams::from_range(min, max, target_dtype)?;

        // Quantize this channel
        let row_quantized = quantize_tensor(row_values, &params)?;
        quantized.extend(row_quantized.iter().map(|&v| v as u8));
        params_per_channel.push(params);
    }

    Ok((quantized, params_per_channel))
}

/// Group-wise quantization (used in GPTQ)
pub fn quantize_group_wise(
    values: &[f32],
    group_size: usize,
    target_dtype: DataType,
) -> Result<(Vec<u8>, Vec<QuantizationParams>)> {
    let num_groups = values.len().div_ceil(group_size);
    let mut quantized = Vec::new();
    let mut params_per_group = Vec::new();

    for group_idx in 0..num_groups {
        let group_start = group_idx * group_size;
        let group_end = (group_start + group_size).min(values.len());
        let group_values = &values[group_start..group_end];

        // Compute per-group parameters
        let min = group_values.iter().cloned().fold(f32::INFINITY, f32::min);
        let max = group_values
            .iter()
            .cloned()
            .fold(f32::NEG_INFINITY, f32::max);
        let params = QuantizationParams::from_range(min, max, target_dtype)?;

        // Quantize this group
        let group_quantized = quantize_tensor(group_values, &params)?;
        quantized.extend(group_quantized.iter().map(|&v| v as u8));
        params_per_group.push(params);
    }

    Ok((quantized, params_per_group))
}

/// Estimate model size after quantization (without actually quantizing)
pub fn estimate_quantized_size(weights: &ModelWeights, config: &QuantizationConfig) -> usize {
    let bits_per_value = match config.target_dtype {
        DataType::INT8 => 8,
        DataType::INT4 | DataType::NF4 => 4,
        DataType::TQ4 => 4,
        DataType::TQ3 => 3,
        _ => 32,
    };

    let mut total_bits = 0;

    for (name, tensor_bytes) in &weights.tensors {
        if config.skip_layers.iter().any(|skip| name.contains(skip)) {
            // Keep in FP32 (32 bits per value)
            total_bits += tensor_bytes.len() * 8;
        } else {
            // Quantized
            let num_values = tensor_bytes.len() / 4; // FP32 = 4 bytes
            total_bits += num_values * bits_per_value;
        }
    }

    total_bits / 8 // Convert to bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_quantization_config() {
        let config = QuantizationConfig::int8();
        assert_eq!(config.target_dtype, DataType::INT8);
        assert!(config.symmetric);

        let config_int4 = QuantizationConfig::int4_grouped(128);
        assert_eq!(config_int4.target_dtype, DataType::INT4);
        match config_int4.strategy {
            QuantizationStrategy::GroupWise { group_size } => assert_eq!(group_size, 128),
            _ => panic!("Wrong strategy"),
        }
    }

    #[test]
    fn test_compute_scale() {
        let values = vec![-10.0, -5.0, 0.0, 5.0, 10.0];
        let scale = compute_scale(&values);
        assert!((scale - 10.0 / 127.0).abs() < 1e-6);
    }

    #[test]
    fn test_group_wise_quantization() {
        let values: Vec<f32> = (0..100).map(|i| i as f32).collect();
        let (quantized, params) = quantize_group_wise(&values, 25, DataType::INT8).unwrap();

        assert_eq!(params.len(), 4); // 100 / 25 = 4 groups
        assert_eq!(quantized.len(), 100);
    }
}
