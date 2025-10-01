//! Helper for loading model weights into inference sessions

use crate::InferenceSession;
use rullur_core::{Result, RullurError};
use rullur_model_loader::{LlamaWeightNames, ModelMetadata, ModelWeights};
use std::sync::Arc;

/// Weight loader for Llama models
pub struct WeightLoader {
    metadata: ModelMetadata,
}

impl WeightLoader {
    /// Create a new weight loader
    pub fn new(metadata: ModelMetadata) -> Self {
        Self { metadata }
    }

    /// Load weights into an inference session
    ///
    /// Maps SafeTensors weights to session input indices
    pub fn load_into_session(
        &self,
        session: &Arc<InferenceSession>,
        weights: &ModelWeights,
    ) -> Result<LoadStats> {
        let weight_names = LlamaWeightNames::new(self.metadata.num_layers);
        let weight_data = weight_names.extract_weights(weights);

        let mut loaded_count = 0;
        let mut missing_count = 0;
        let mut error_count = 0;

        // Input index 0 is token_ids, weights start at index 1
        for (idx, weight_bytes_opt) in weight_data.iter().enumerate() {
            match weight_bytes_opt {
                Some(weight_bytes) => {
                    match session.set_input(idx + 1, weight_bytes) {
                        Ok(_) => loaded_count += 1,
                        Err(e) => {
                            eprintln!("Warning: Failed to set weight {}: {}", idx, e);
                            error_count += 1;
                        }
                    }
                }
                None => {
                    missing_count += 1;
                    if missing_count <= 5 {
                        // Only show first few missing weights
                        let weight_name = weight_names.all_names()[idx];
                        eprintln!("Warning: Weight '{}' not found in SafeTensors", weight_name);
                    }
                }
            }
        }

        if missing_count > 5 {
            eprintln!("... and {} more missing weights", missing_count - 5);
        }

        let total = weight_data.len();
        let stats = LoadStats {
            total_weights: total,
            loaded: loaded_count,
            missing: missing_count,
            errors: error_count,
        };

        if loaded_count == 0 {
            return Err(RullurError::ModelLoadError(
                "No weights were loaded successfully".to_string(),
            ));
        }

        Ok(stats)
    }

    /// Create dummy weights for testing (small random values)
    pub fn create_dummy_weights(
        &self,
        session: &Arc<InferenceSession>,
    ) -> Result<LoadStats> {
        let weight_names = LlamaWeightNames::new(self.metadata.num_layers);
        let total = weight_names.all_names().len();

        let mut loaded_count = 0;

        // Create small dummy weights for each tensor
        for idx in 0..total {
            // Use small values for stability
            let size = 1024; // Dummy size, real would be from shapes
            let dummy_data: Vec<f32> = (0..size)
                .map(|i| ((i as f32 * 0.01) % 1.0) * 0.1)
                .collect();
            let bytes: Vec<u8> = dummy_data
                .iter()
                .flat_map(|&f| f.to_le_bytes())
                .collect();

            match session.set_input(idx + 1, &bytes) {
                Ok(_) => loaded_count += 1,
                Err(_) => {
                    // Some inputs might not match size, that's ok for dummy data
                }
            }
        }

        Ok(LoadStats {
            total_weights: total,
            loaded: loaded_count,
            missing: 0,
            errors: total - loaded_count,
        })
    }
}

/// Statistics from weight loading
#[derive(Debug, Clone)]
pub struct LoadStats {
    pub total_weights: usize,
    pub loaded: usize,
    pub missing: usize,
    pub errors: usize,
}

impl LoadStats {
    /// Check if loading was successful
    pub fn is_success(&self) -> bool {
        self.loaded > 0 && self.missing == 0 && self.errors == 0
    }

    /// Get success rate as percentage
    pub fn success_rate(&self) -> f64 {
        if self.total_weights == 0 {
            0.0
        } else {
            (self.loaded as f64 / self.total_weights as f64) * 100.0
        }
    }

    /// Format as human-readable string
    pub fn format(&self) -> String {
        format!(
            "{}/{} weights loaded ({:.1}%)",
            self.loaded,
            self.total_weights,
            self.success_rate()
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_load_stats() {
        let stats = LoadStats {
            total_weights: 100,
            loaded: 95,
            missing: 3,
            errors: 2,
        };

        assert_eq!(stats.success_rate(), 95.0);
        assert!(!stats.is_success()); // Not success because of missing/errors

        let perfect = LoadStats {
            total_weights: 100,
            loaded: 100,
            missing: 0,
            errors: 0,
        };

        assert!(perfect.is_success());
        assert_eq!(perfect.success_rate(), 100.0);
    }

    #[test]
    fn test_format() {
        let stats = LoadStats {
            total_weights: 291,
            loaded: 280,
            missing: 11,
            errors: 0,
        };

        let formatted = stats.format();
        assert!(formatted.contains("280/291"));
        assert!(formatted.contains("96.2%"));
    }
}
