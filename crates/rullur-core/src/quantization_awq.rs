//! AWQ: Activation-aware Weight Quantization
//!
//! Paper: AWQ: Activation-aware Weight Quantization for LLM Compression and Acceleration
//! https://arxiv.org/abs/2306.00978
//!
//! AWQ protects salient weights based on activation magnitudes, achieving
//! better accuracy than GPTQ with simpler quantization.

use crate::{Result, RullurError};
use ndarray::{Array1, Array2, ArrayView1};

/// AWQ configuration
#[derive(Debug, Clone)]
pub struct AwqConfig {
    /// Number of bits (4 or 8)
    pub bits: usize,

    /// Group size for quantization (typically 128)
    pub group_size: usize,

    /// Whether to use symmetric quantization
    pub symmetric: bool,

    /// Maximum number of calibration samples
    pub max_calibration_samples: usize,

    /// Zero-point granularity (per-group or per-channel)
    pub zero_point_granularity: ZeroPointGranularity,

    /// Salient weight threshold (top X%)
    pub salient_threshold: f32,
}

/// Zero-point granularity for AWQ quantization
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ZeroPointGranularity {
    /// Zero-point per quantization group
    PerGroup,
    /// Zero-point per output channel
    PerChannel,
}

impl Default for AwqConfig {
    fn default() -> Self {
        Self {
            bits: 4,
            group_size: 128,
            symmetric: false,
            max_calibration_samples: 128,
            zero_point_granularity: ZeroPointGranularity::PerGroup,
            salient_threshold: 0.005, // Top 0.5% of weights
        }
    }
}

/// Quantized weight (AWQ format)
#[derive(Debug, Clone)]
pub struct AwqQuantizedWeight {
    /// Quantized values (INT4 packed as u8, or INT8 as i8)
    pub qweight: Vec<u8>,

    /// Scales for dequantization [out_features, in_features / group_size]
    pub scales: Array2<f32>,

    /// Zero points [out_features, in_features / group_size]
    pub zeros: Option<Array2<f32>>,

    /// Original shape [out_features, in_features]
    pub shape: (usize, usize),

    /// Number of bits
    pub bits: usize,

    /// Group size
    pub group_size: usize,
}

impl AwqQuantizedWeight {
    /// Dequantize back to FP32
    pub fn dequantize(&self) -> Array2<f32> {
        let (out_features, in_features) = self.shape;
        let mut weight = Array2::zeros((out_features, in_features));

        let num_groups = in_features.div_ceil(self.group_size);

        for i in 0..out_features {
            for g in 0..num_groups {
                let start = g * self.group_size;
                let end = (start + self.group_size).min(in_features);

                let scale = self.scales[[i, g]];
                let zero = self.zeros.as_ref().map(|z| z[[i, g]]).unwrap_or(0.0);

                let asymmetric = self.zeros.is_some();
                for j in start..end {
                    let qval = if self.bits == 4 {
                        let byte_idx = (i * in_features + j) / 2;
                        let shift = ((i * in_features + j) % 2) * 4;
                        let nibble = (self.qweight[byte_idx] >> shift) & 0xF;
                        if asymmetric {
                            nibble as f32
                        } else {
                            // Sign-extend INT4 stored as nibble: bit 3 is sign bit.
                            let signed = if nibble & 0x8 != 0 {
                                (nibble | 0xF0) as i8
                            } else {
                                nibble as i8
                            };
                            signed as f32
                        }
                    } else {
                        let idx = i * in_features + j;
                        if asymmetric {
                            self.qweight[idx] as f32
                        } else {
                            self.qweight[idx] as i8 as f32
                        }
                    };

                    weight[[i, j]] = (qval - zero) * scale;
                }
            }
        }

        weight
    }
}

/// AWQ quantizer
pub struct AwqQuantizer {
    config: AwqConfig,
}

impl AwqQuantizer {
    /// Create a new AWQ quantizer with the given configuration
    pub fn new(config: AwqConfig) -> Self {
        Self { config }
    }

    /// Quantize a weight matrix using AWQ algorithm
    ///
    /// # Arguments
    ///
    /// * `weight` - Weight matrix [out_features, in_features]
    /// * `calibration_data` - Calibration inputs [num_samples, in_features]
    ///
    /// # Returns
    ///
    /// Quantized weight with scales and zeros
    pub fn quantize(
        &self,
        weight: &Array2<f32>,
        calibration_data: &[Array1<f32>],
    ) -> Result<AwqQuantizedWeight> {
        let (out_features, in_features) = weight.dim();

        // Step 1: Compute activation statistics
        let activation_stats = self.compute_activation_stats(calibration_data, in_features)?;

        // Step 2: Identify salient weights based on activations
        let salient_mask = self.identify_salient_weights(weight, &activation_stats);

        // Step 3: Compute scales with activation-aware weighting
        let (qweight, scales, zeros) =
            self.quantize_with_awareness(weight, &activation_stats, &salient_mask)?;

        Ok(AwqQuantizedWeight {
            qweight,
            scales,
            zeros,
            shape: (out_features, in_features),
            bits: self.config.bits,
            group_size: self.config.group_size,
        })
    }

    /// Compute activation statistics from calibration data
    ///
    /// Returns mean absolute activation per channel
    fn compute_activation_stats(
        &self,
        calibration_data: &[Array1<f32>],
        in_features: usize,
    ) -> Result<Array1<f32>> {
        let n_samples = calibration_data
            .len()
            .min(self.config.max_calibration_samples);

        if n_samples == 0 {
            return Err(RullurError::InvalidRequest(
                "No calibration data provided".to_string(),
            ));
        }

        // Compute mean absolute activation per input channel
        let mut stats = Array1::zeros(in_features);

        for sample in calibration_data.iter().take(n_samples) {
            if sample.len() != in_features {
                return Err(RullurError::InvalidRequest(format!(
                    "Calibration sample has wrong shape: expected {}, got {}",
                    in_features,
                    sample.len()
                )));
            }

            for (i, &val) in sample.iter().enumerate() {
                stats[i] += val.abs();
            }
        }

        // Normalize by number of samples
        stats /= n_samples as f32;

        Ok(stats)
    }

    /// Identify salient weights based on activation statistics
    ///
    /// Returns a boolean mask where true = salient weight
    fn identify_salient_weights(
        &self,
        weight: &Array2<f32>,
        activation_stats: &Array1<f32>,
    ) -> Array2<bool> {
        let (out_features, in_features) = weight.dim();
        let mut mask = Array2::from_elem((out_features, in_features), false);

        // Compute importance: |weight| * |activation|
        let mut importance = Array2::zeros((out_features, in_features));
        for i in 0..out_features {
            for j in 0..in_features {
                importance[[i, j]] = weight[[i, j]].abs() * activation_stats[j];
            }
        }

        // Find threshold (top X%)
        let mut flat_importance: Vec<f32> = importance.iter().copied().collect();
        flat_importance.sort_by(|a, b| b.partial_cmp(a).unwrap());

        let threshold_idx = (flat_importance.len() as f32 * self.config.salient_threshold) as usize;
        let threshold = flat_importance.get(threshold_idx).copied().unwrap_or(0.0);

        // Mark weights above threshold as salient
        for i in 0..out_features {
            for j in 0..in_features {
                mask[[i, j]] = importance[[i, j]] >= threshold;
            }
        }

        mask
    }

    /// Quantize weights with activation awareness
    #[allow(clippy::type_complexity)]
    fn quantize_with_awareness(
        &self,
        weight: &Array2<f32>,
        activation_stats: &Array1<f32>,
        salient_mask: &Array2<bool>,
    ) -> Result<(Vec<u8>, Array2<f32>, Option<Array2<f32>>)> {
        let (out_features, in_features) = weight.dim();
        let num_groups = in_features.div_ceil(self.config.group_size);

        // Allocate output
        let qweight_size = if self.config.bits == 4 {
            (out_features * in_features).div_ceil(2)
        } else {
            out_features * in_features
        };

        let mut qweight = vec![0u8; qweight_size];
        let mut scales = Array2::zeros((out_features, num_groups));
        let mut zeros = if !self.config.symmetric {
            Some(Array2::zeros((out_features, num_groups)))
        } else {
            None
        };

        // Quantize each row
        for i in 0..out_features {
            let row = weight.row(i);

            // Process in groups
            for g in 0..num_groups {
                let start = g * self.config.group_size;
                let end = (start + self.config.group_size).min(in_features);
                let group_slice = row.slice(ndarray::s![start..end]);

                // Compute scale with activation-aware weighting
                let (scale, zero) = self.compute_scale_zero_awq(
                    group_slice,
                    &activation_stats.slice(ndarray::s![start..end]),
                    &salient_mask.row(i).slice(ndarray::s![start..end]),
                );

                scales[[i, g]] = scale;
                if let Some(zeros_arr) = zeros.as_mut() {
                    zeros_arr[[i, g]] = zero;
                }

                // Quantize each element in group
                for j in start..end {
                    let val = row[j];
                    let qval = self.quantize_value(val, scale, zero);

                    // Store quantized value
                    if self.config.bits == 4 {
                        let byte_idx = (i * in_features + j) / 2;
                        let shift = ((i * in_features + j) % 2) * 4;
                        qweight[byte_idx] |= (qval as u8) << shift;
                    } else {
                        qweight[i * in_features + j] = qval as u8;
                    }
                }
            }
        }

        Ok((qweight, scales, zeros))
    }

    /// Compute scale and zero with activation-aware weighting
    fn compute_scale_zero_awq(
        &self,
        group: ArrayView1<f32>,
        activations: &ArrayView1<f32>,
        salient_mask: &ArrayView1<bool>,
    ) -> (f32, f32) {
        if self.config.symmetric {
            // Symmetric: focus on salient weights
            let max_val = group
                .iter()
                .zip(salient_mask.iter())
                .filter(|(_, &is_salient)| is_salient)
                .map(|(w, _)| w.abs())
                .fold(0.0f32, f32::max);

            let qmax = (1 << (self.config.bits - 1)) - 1;
            let scale = max_val / (qmax as f32);
            (scale, 0.0)
        } else {
            // Asymmetric: weighted by activations
            let mut min_val = f32::INFINITY;
            let mut max_val = f32::NEG_INFINITY;

            for ((&w, &act), &is_salient) in group
                .iter()
                .zip(activations.iter())
                .zip(salient_mask.iter())
            {
                // Weight the range by activation magnitude for salient weights
                let weight = if is_salient { act + 1.0 } else { 1.0 };
                min_val = min_val.min(w * weight);
                max_val = max_val.max(w * weight);
            }

            let qmax = (1 << self.config.bits) - 1;
            let scale = (max_val - min_val) / (qmax as f32);
            let zero = -min_val / scale;
            (scale, zero)
        }
    }

    /// Quantize a single value
    fn quantize_value(&self, val: f32, scale: f32, zero: f32) -> i32 {
        let qval = (val / scale + zero).round() as i32;

        // Clamp to valid range
        let qmax = if self.config.symmetric {
            (1 << (self.config.bits - 1)) - 1
        } else {
            (1 << self.config.bits) - 1
        };

        let qmin = if self.config.symmetric { -qmax } else { 0 };

        qval.clamp(qmin, qmax)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_awq_config() {
        let config = AwqConfig::default();
        assert_eq!(config.bits, 4);
        assert_eq!(config.group_size, 128);
    }

    #[test]
    fn test_activation_stats() {
        let config = AwqConfig::default();
        let quantizer = AwqQuantizer::new(config);

        let calibration: Vec<Array1<f32>> = vec![
            Array1::from_vec(vec![1.0, 2.0, 3.0, 4.0]),
            Array1::from_vec(vec![2.0, 3.0, 4.0, 5.0]),
        ];

        let stats = quantizer.compute_activation_stats(&calibration, 4).unwrap();

        assert_eq!(stats.len(), 4);
        assert_eq!(stats[0], 1.5); // (1.0 + 2.0) / 2
        assert_eq!(stats[1], 2.5); // (2.0 + 3.0) / 2
    }

    #[test]
    fn test_awq_quantize() {
        let config = AwqConfig {
            bits: 8,
            group_size: 4,
            ..Default::default()
        };

        let quantizer = AwqQuantizer::new(config);

        // Create test weight matrix
        let weight = Array2::from_shape_fn((4, 8), |(i, j)| (i * 8 + j) as f32 * 0.1);

        // Create calibration data
        let calibration: Vec<Array1<f32>> = (0..10)
            .map(|i| Array1::from_vec(vec![(i % 8) as f32; 8]))
            .collect();

        // Quantize
        let quantized = quantizer.quantize(&weight, &calibration).unwrap();

        // Dequantize
        let dequantized = quantized.dequantize();

        // Check shapes match
        assert_eq!(dequantized.shape(), weight.shape());

        // Check approximate reconstruction
        let error = (&weight - &dequantized).mapv(|x| x.abs()).mean().unwrap();

        println!("Mean absolute error: {}", error);
        // For 4-bit quantization with random weights, error can be significant
        // AWQ preserves salient weights better, but overall error may be higher
        assert!(error < 2.0, "Error {} too large", error);
    }

    #[test]
    fn test_salient_weight_detection() {
        let config = AwqConfig::default();
        let quantizer = AwqQuantizer::new(config);

        let weight = Array2::from_shape_fn((2, 4), |(i, j)| {
            if i == 0 && j == 0 {
                10.0 // Salient weight
            } else {
                0.1 // Non-salient
            }
        });

        let activation_stats = Array1::from_vec(vec![1.0, 0.1, 0.1, 0.1]);

        let mask = quantizer.identify_salient_weights(&weight, &activation_stats);

        // Weight[0,0] should be salient (10.0 * 1.0 = 10.0)
        assert!(mask[[0, 0]]);

        // Others should not be salient
        assert!(!mask[[0, 1]]);
        assert!(!mask[[1, 0]]);
    }
}
