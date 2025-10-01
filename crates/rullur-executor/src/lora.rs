//! LoRA (Low-Rank Adaptation) adapter support
//!
//! LoRA enables efficient fine-tuning by training low-rank decomposition matrices
//! that can be merged with pre-trained weights during inference.
//!
//! # Overview
//!
//! LoRA decomposes weight updates as: ΔW = BA where:
//! - B is a down-projection matrix (d × r)
//! - A is an up-projection matrix (r × k)
//! - r << min(d, k) (typically r = 8, 16, or 32)
//!
//! This allows 100x-1000x fewer parameters for fine-tuning.

use rullur_core::{Result, RullurError};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;
use parking_lot::RwLock;

/// LoRA adapter configuration
#[derive(Debug, Clone)]
pub struct LoRAConfig {
    /// Rank of the low-rank decomposition (typically 8, 16, or 32)
    pub r: usize,

    /// Scaling factor (alpha / r)
    pub alpha: f32,

    /// Dropout probability during training (not used during inference)
    pub dropout: f32,

    /// Target modules (e.g., ["q_proj", "v_proj"])
    pub target_modules: Vec<String>,
}

impl Default for LoRAConfig {
    fn default() -> Self {
        Self {
            r: 16,
            alpha: 32.0,
            dropout: 0.0,
            target_modules: vec![
                "q_proj".to_string(),
                "v_proj".to_string(),
                "k_proj".to_string(),
                "o_proj".to_string(),
            ],
        }
    }
}

/// LoRA adapter weights for a single layer
#[derive(Debug, Clone)]
pub struct LoRAWeights {
    /// Down-projection matrix A (r × k)
    pub lora_a: Vec<f32>,

    /// Up-projection matrix B (d × r)
    pub lora_b: Vec<f32>,

    /// Dimensions (d, k, r)
    pub d: usize,
    pub k: usize,
    pub r: usize,

    /// Scaling factor
    pub scaling: f32,
}

impl LoRAWeights {
    /// Create new LoRA weights
    pub fn new(d: usize, k: usize, r: usize, alpha: f32) -> Self {
        Self {
            lora_a: vec![0.0; r * k],
            lora_b: vec![0.0; d * r],
            d,
            k,
            r,
            scaling: alpha / r as f32,
        }
    }

    /// Load LoRA weights from bytes
    pub fn from_bytes(data: &[u8], d: usize, k: usize, r: usize, alpha: f32) -> Result<Self> {
        let expected_size = (r * k + d * r) * 4; // f32 = 4 bytes
        if data.len() != expected_size {
            return Err(RullurError::InvalidRequest(format!(
                "Expected {} bytes, got {}",
                expected_size,
                data.len()
            )));
        }

        let mut lora_a = vec![0.0f32; r * k];
        let mut lora_b = vec![0.0f32; d * r];

        // Parse lora_a
        for (i, chunk) in data[..r * k * 4].chunks_exact(4).enumerate() {
            lora_a[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }

        // Parse lora_b
        for (i, chunk) in data[r * k * 4..].chunks_exact(4).enumerate() {
            lora_b[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }

        Ok(Self {
            lora_a,
            lora_b,
            d,
            k,
            r,
            scaling: alpha / r as f32,
        })
    }

    /// Apply LoRA to input: output = input @ W + scaling * (input @ A @ B)
    ///
    /// # Arguments
    /// * `input` - Input matrix (batch, k)
    /// * `output` - Output matrix to add LoRA contribution (batch, d)
    pub fn apply(&self, input: &[f32], output: &mut [f32], batch_size: usize) {
        // Validate dimensions
        assert_eq!(input.len(), batch_size * self.k);
        assert_eq!(output.len(), batch_size * self.d);

        // For each batch element
        for b in 0..batch_size {
            let input_row = &input[b * self.k..(b + 1) * self.k];
            let output_row = &mut output[b * self.d..(b + 1) * self.d];

            // Compute: tmp = input @ A (1 × k) @ (k × r) = (1 × r)
            let mut tmp = vec![0.0f32; self.r];
            for i in 0..self.r {
                let mut sum = 0.0;
                for j in 0..self.k {
                    sum += input_row[j] * self.lora_a[i * self.k + j];
                }
                tmp[i] = sum;
            }

            // Compute: output += scaling * tmp @ B (1 × r) @ (r × d) = (1 × d)
            for i in 0..self.d {
                let mut sum = 0.0;
                for j in 0..self.r {
                    sum += tmp[j] * self.lora_b[i * self.r + j];
                }
                output_row[i] += self.scaling * sum;
            }
        }
    }

    /// Merge LoRA weights into base weights: W_new = W + scaling * B @ A
    ///
    /// This allows offline merging for faster inference without LoRA overhead.
    pub fn merge_into_base(&self, base_weights: &mut [f32]) -> Result<()> {
        // Validate dimensions
        if base_weights.len() != self.d * self.k {
            return Err(RullurError::InvalidRequest(format!(
                "Base weights size mismatch: expected {}, got {}",
                self.d * self.k,
                base_weights.len()
            )));
        }

        // Compute: W += scaling * B @ A
        for i in 0..self.d {
            for j in 0..self.k {
                let mut delta = 0.0;
                for r in 0..self.r {
                    delta += self.lora_b[i * self.r + r] * self.lora_a[r * self.k + j];
                }
                base_weights[i * self.k + j] += self.scaling * delta;
            }
        }

        Ok(())
    }
}

/// LoRA adapter that can be applied to a model
#[derive(Clone)]
pub struct LoRAAdapter {
    /// Adapter name/ID
    pub name: String,

    /// Configuration
    pub config: LoRAConfig,

    /// Weights for each module (module_name -> layer_idx -> weights)
    weights: Arc<RwLock<HashMap<String, HashMap<usize, LoRAWeights>>>>,
}

impl LoRAAdapter {
    /// Create a new empty LoRA adapter
    pub fn new(name: String, config: LoRAConfig) -> Self {
        Self {
            name,
            config,
            weights: Arc::new(RwLock::new(HashMap::new())),
        }
    }

    /// Load LoRA adapter from directory
    ///
    /// Expected structure:
    /// ```text
    /// adapter_dir/
    ///   config.json
    ///   layer_0_q_proj.bin
    ///   layer_0_v_proj.bin
    ///   layer_1_q_proj.bin
    ///   ...
    /// ```
    pub fn load_from_directory(_path: &Path) -> Result<Self> {
        // TODO: Implement actual loading from safetensors/bin files
        // For now, return a placeholder

        let config = LoRAConfig::default();
        Ok(Self::new("loaded_adapter".to_string(), config))
    }

    /// Add weights for a specific module and layer
    pub fn add_weights(&mut self, module: &str, layer: usize, weights: LoRAWeights) {
        let mut weights_map = self.weights.write();
        weights_map
            .entry(module.to_string())
            .or_insert_with(HashMap::new)
            .insert(layer, weights);
    }

    /// Get weights for a specific module and layer
    pub fn get_weights(&self, module: &str, layer: usize) -> Option<LoRAWeights> {
        let weights_map = self.weights.read();
        weights_map
            .get(module)
            .and_then(|layers| layers.get(&layer))
            .cloned()
    }

    /// Check if this adapter has weights for a module/layer
    pub fn has_weights(&self, module: &str, layer: usize) -> bool {
        let weights_map = self.weights.read();
        weights_map
            .get(module)
            .map(|layers| layers.contains_key(&layer))
            .unwrap_or(false)
    }

    /// Get all module names
    pub fn module_names(&self) -> Vec<String> {
        let weights_map = self.weights.read();
        weights_map.keys().cloned().collect()
    }

    /// Get number of layers for a module
    pub fn num_layers(&self, module: &str) -> usize {
        let weights_map = self.weights.read();
        weights_map
            .get(module)
            .map(|layers| layers.len())
            .unwrap_or(0)
    }
}

/// LoRA adapter manager for handling multiple adapters
pub struct LoRAManager {
    /// Currently active adapters (can have multiple for multi-adapter inference)
    active_adapters: Vec<LoRAAdapter>,

    /// Adapter registry (name -> adapter)
    registry: HashMap<String, LoRAAdapter>,
}

impl LoRAManager {
    /// Create a new LoRA manager
    pub fn new() -> Self {
        Self {
            active_adapters: Vec::new(),
            registry: HashMap::new(),
        }
    }

    /// Register an adapter
    pub fn register(&mut self, adapter: LoRAAdapter) {
        self.registry.insert(adapter.name.clone(), adapter);
    }

    /// Activate an adapter by name
    pub fn activate(&mut self, name: &str) -> Result<()> {
        let adapter = self
            .registry
            .get(name)
            .ok_or_else(|| RullurError::InvalidRequest(format!("Adapter {} not found", name)))?
            .clone();

        // Add to active adapters if not already present
        if !self
            .active_adapters
            .iter()
            .any(|a| a.name == adapter.name)
        {
            self.active_adapters.push(adapter);
        }

        Ok(())
    }

    /// Deactivate an adapter by name
    pub fn deactivate(&mut self, name: &str) {
        self.active_adapters.retain(|a| a.name != name);
    }

    /// Clear all active adapters
    pub fn clear_active(&mut self) {
        self.active_adapters.clear();
    }

    /// Get active adapters
    pub fn active_adapters(&self) -> &[LoRAAdapter] {
        &self.active_adapters
    }

    /// Apply all active adapters to output
    ///
    /// This is called during inference to add LoRA contributions.
    pub fn apply_adapters(
        &self,
        module: &str,
        layer: usize,
        input: &[f32],
        output: &mut [f32],
        batch_size: usize,
    ) {
        for adapter in &self.active_adapters {
            if let Some(weights) = adapter.get_weights(module, layer) {
                weights.apply(input, output, batch_size);
            }
        }
    }
}

impl Default for LoRAManager {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_lora_config_default() {
        let config = LoRAConfig::default();
        assert_eq!(config.r, 16);
        assert_eq!(config.alpha, 32.0);
        assert!(config.target_modules.contains(&"q_proj".to_string()));
    }

    #[test]
    fn test_lora_weights_creation() {
        let weights = LoRAWeights::new(128, 64, 8, 16.0);
        assert_eq!(weights.d, 128);
        assert_eq!(weights.k, 64);
        assert_eq!(weights.r, 8);
        assert_eq!(weights.scaling, 16.0 / 8.0);
        assert_eq!(weights.lora_a.len(), 8 * 64);
        assert_eq!(weights.lora_b.len(), 128 * 8);
    }

    #[test]
    fn test_lora_weights_apply() {
        let mut weights = LoRAWeights::new(4, 4, 2, 2.0);

        // Set some test values
        weights.lora_a = vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]; // 2x4
        weights.lora_b = vec![1.0, 0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 1.0]; // 4x2

        let input = vec![1.0, 2.0, 3.0, 4.0]; // 1x4
        let mut output = vec![0.0; 4]; // 1x4

        weights.apply(&input, &mut output, 1);

        // Verify output is not all zeros
        assert!(output.iter().any(|&x| x != 0.0));
    }

    #[test]
    fn test_lora_adapter() {
        let config = LoRAConfig::default();
        let mut adapter = LoRAAdapter::new("test".to_string(), config);

        let weights = LoRAWeights::new(128, 64, 8, 16.0);
        adapter.add_weights("q_proj", 0, weights);

        assert!(adapter.has_weights("q_proj", 0));
        assert!(!adapter.has_weights("q_proj", 1));
        assert!(!adapter.has_weights("k_proj", 0));

        let retrieved = adapter.get_weights("q_proj", 0).unwrap();
        assert_eq!(retrieved.d, 128);
        assert_eq!(retrieved.r, 8);
    }

    #[test]
    fn test_lora_manager() {
        let mut manager = LoRAManager::new();

        let config = LoRAConfig::default();
        let adapter = LoRAAdapter::new("adapter1".to_string(), config);

        manager.register(adapter);
        assert!(manager.active_adapters().is_empty());

        manager.activate("adapter1").unwrap();
        assert_eq!(manager.active_adapters().len(), 1);

        manager.deactivate("adapter1");
        assert!(manager.active_adapters().is_empty());
    }

    #[test]
    fn test_lora_manager_multiple_adapters() {
        let mut manager = LoRAManager::new();

        let adapter1 = LoRAAdapter::new("adapter1".to_string(), LoRAConfig::default());
        let adapter2 = LoRAAdapter::new("adapter2".to_string(), LoRAConfig::default());

        manager.register(adapter1);
        manager.register(adapter2);

        manager.activate("adapter1").unwrap();
        manager.activate("adapter2").unwrap();
        assert_eq!(manager.active_adapters().len(), 2);

        manager.clear_active();
        assert!(manager.active_adapters().is_empty());
    }
}
