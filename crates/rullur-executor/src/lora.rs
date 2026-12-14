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

use parking_lot::RwLock;
use rullur_core::{Result, RullurError};
use std::collections::HashMap;
use std::path::Path;
use std::sync::Arc;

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
        for (i, chunk) in data[..r * k * 4].as_chunks::<4>().0.iter().enumerate() {
            lora_a[i] = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        }

        // Parse lora_b
        for (i, chunk) in data[r * k * 4..].as_chunks::<4>().0.iter().enumerate() {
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
            for (i, tmp_val) in tmp.iter_mut().enumerate().take(self.r) {
                let mut sum = 0.0;
                for (j, &input_val) in input_row.iter().enumerate().take(self.k) {
                    sum += input_val * self.lora_a[i * self.k + j];
                }
                *tmp_val = sum;
            }

            // Compute: output += scaling * tmp @ B (1 × r) @ (r × d) = (1 × d)
            for (i, out_val) in output_row.iter_mut().enumerate().take(self.d) {
                let mut sum = 0.0;
                for (j, &tmp_val) in tmp.iter().enumerate().take(self.r) {
                    sum += tmp_val * self.lora_b[i * self.r + j];
                }
                *out_val += self.scaling * sum;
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
#[derive(Debug, Clone)]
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
    ///   adapter_config.json (or config.json)
    ///   adapter_model.safetensors
    /// ```
    ///
    /// Supports PEFT-style LoRA adapters with standard HuggingFace format.
    pub fn load_from_directory(path: &Path) -> Result<Self> {
        use regex::Regex;
        use rullur_model_loader::SafeTensorsLoader;

        // Find config file
        let config_path = if path.join("adapter_config.json").exists() {
            path.join("adapter_config.json")
        } else if path.join("config.json").exists() {
            path.join("config.json")
        } else {
            return Err(RullurError::ModelLoadError(
                "No adapter_config.json or config.json found in adapter directory".into(),
            ));
        };

        let config_content = std::fs::read_to_string(&config_path).map_err(|e| {
            RullurError::ModelLoadError(format!("Failed to read config file: {}", e))
        })?;

        let config_json: serde_json::Value =
            serde_json::from_str(&config_content).map_err(|e| {
                RullurError::ModelLoadError(format!("Failed to parse config JSON: {}", e))
            })?;

        let r = config_json["r"].as_u64().unwrap_or(16) as usize;
        let alpha = config_json["lora_alpha"].as_f64().unwrap_or(32.0) as f32;
        let dropout = config_json["lora_dropout"].as_f64().unwrap_or(0.0) as f32;
        let target_modules = config_json["target_modules"]
            .as_array()
            .map(|arr| {
                arr.iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect()
            })
            .unwrap_or_else(|| {
                vec![
                    "q_proj".to_string(),
                    "v_proj".to_string(),
                    "k_proj".to_string(),
                    "o_proj".to_string(),
                ]
            });

        let config = LoRAConfig {
            r,
            alpha,
            dropout,
            target_modules,
        };

        // Find weight file
        let safetensors_path = path.join("adapter_model.safetensors");

        if !safetensors_path.exists() {
            return Err(RullurError::ModelLoadError(format!(
                "No adapter_model.safetensors found in {:?}",
                path
            )));
        }

        let loader = SafeTensorsLoader::from_file(&safetensors_path)?;

        // Temporary storage for parsed weights:
        // (module_name, layer_idx) -> (Option<lora_a>, Option<lora_b>, Option<shape_a>, Option<shape_b>)
        #[allow(clippy::type_complexity)]
        let mut pending: HashMap<
            (String, usize),
            (
                Option<Vec<f32>>,
                Option<Vec<f32>>,
                Option<Vec<usize>>,
                Option<Vec<usize>>,
            ),
        > = HashMap::new();

        let re = Regex::new(r".*layers\.(\d+)\.(?:[^.]+\.)*([^.]+)\.lora_(A|B)\.weight")
            .map_err(|e| RullurError::ModelLoadError(format!("Regex error: {}", e)))?;

        for name in loader.tensor_names() {
            if let Some(caps) = re.captures(&name) {
                let layer_idx = caps[1].parse::<usize>().map_err(|e| {
                    RullurError::ModelLoadError(format!("Failed to parse layer index: {}", e))
                })?;
                let module_name = caps[2].to_string();
                let is_a = &caps[3] == "A";

                let shape = loader.tensor_shape(&name).map_err(|e| {
                    RullurError::ModelLoadError(format!(
                        "Failed to get shape for '{}': {}",
                        name, e
                    ))
                })?;
                let data = loader.tensor_f32(&name).map_err(|e| {
                    RullurError::ModelLoadError(format!("Failed to load tensor '{}': {}", name, e))
                })?;

                let entry = pending.entry((module_name, layer_idx)).or_default();
                if is_a {
                    entry.0 = Some(data);
                    entry.2 = Some(shape);
                } else {
                    entry.1 = Some(data);
                    entry.3 = Some(shape);
                }
            }
        }

        if pending.is_empty() {
            return Err(RullurError::ModelLoadError(
                "No LoRA tensors found in adapter file".into(),
            ));
        }

        let mut weights_map: HashMap<String, HashMap<usize, LoRAWeights>> = HashMap::new();

        for ((module_name, layer_idx), (lora_a, lora_b, shape_a, shape_b)) in pending {
            let lora_a = lora_a.ok_or_else(|| {
                RullurError::ModelLoadError(format!(
                    "Missing lora_A for {} layer {}",
                    module_name, layer_idx
                ))
            })?;
            let lora_b = lora_b.ok_or_else(|| {
                RullurError::ModelLoadError(format!(
                    "Missing lora_B for {} layer {}",
                    module_name, layer_idx
                ))
            })?;
            let shape_a = shape_a.unwrap();
            let shape_b = shape_b.unwrap();

            if shape_a.len() != 2 || shape_b.len() != 2 {
                return Err(RullurError::ModelLoadError(format!(
                    "LoRA tensors must be 2D for {} layer {}: A={:?}, B={:?}",
                    module_name, layer_idx, shape_a, shape_b
                )));
            }

            // Standard PEFT format: A=[r, k], B=[d, r]
            let r_actual = shape_a[0];
            let k = shape_a[1];
            let d = shape_b[0];
            let r_b = shape_b[1];

            if r_actual != r_b {
                return Err(RullurError::ModelLoadError(format!(
                    "Rank mismatch for {} layer {}: lora_A has r={}, lora_B has r={}",
                    module_name, layer_idx, r_actual, r_b
                )));
            }

            let weights = LoRAWeights {
                lora_a,
                lora_b,
                d,
                k,
                r: r_actual,
                scaling: alpha / r_actual as f32,
            };

            weights_map
                .entry(module_name)
                .or_default()
                .insert(layer_idx, weights);
        }

        let name = path
            .file_name()
            .and_then(|n| n.to_str())
            .unwrap_or("adapter")
            .to_string();

        Ok(LoRAAdapter {
            name,
            config,
            weights: Arc::new(RwLock::new(weights_map)),
        })
    }

    /// Add weights for a specific module and layer
    pub fn add_weights(&mut self, module: &str, layer: usize, weights: LoRAWeights) {
        let mut weights_map = self.weights.write();
        weights_map
            .entry(module.to_string())
            .or_default()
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
        if !self.active_adapters.iter().any(|a| a.name == adapter.name) {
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

    /// List all registered adapter names
    pub fn list_adapters(&self) -> Vec<String> {
        self.registry.keys().cloned().collect()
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

    #[test]
    fn test_load_from_directory() {
        use safetensors::tensor::{serialize_to_file, TensorView};
        use safetensors::Dtype;

        let tmp_dir = tempfile::tempdir().unwrap();
        let adapter_dir = tmp_dir.path().join("test_adapter");
        std::fs::create_dir(&adapter_dir).unwrap();

        // Write adapter_config.json
        let config = r#"{
            "r": 8,
            "lora_alpha": 16.0,
            "lora_dropout": 0.0,
            "target_modules": ["q_proj", "v_proj"],
            "peft_type": "LORA"
        }"#;
        std::fs::write(adapter_dir.join("adapter_config.json"), config).unwrap();

        // Create fake lora_A and lora_B tensors
        // lora_A: shape [8, 64] (r=8, k=64)
        let lora_a_data: Vec<u8> = vec![0.5f32; 8 * 64]
            .into_iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let lora_a = TensorView::new(Dtype::F32, vec![8, 64], &lora_a_data).unwrap();

        // lora_B: shape [128, 8] (d=128, r=8)
        let lora_b_data: Vec<u8> = vec![0.25f32; 128 * 8]
            .into_iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();
        let lora_b = TensorView::new(Dtype::F32, vec![128, 8], &lora_b_data).unwrap();

        let tensors = vec![
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
                lora_a,
            ),
            (
                "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
                lora_b,
            ),
        ];

        let model_path = adapter_dir.join("adapter_model.safetensors");
        serialize_to_file(tensors, &None, &model_path).unwrap();

        // Load the adapter
        let adapter = LoRAAdapter::load_from_directory(&adapter_dir).unwrap();

        assert_eq!(adapter.name, "test_adapter");
        assert_eq!(adapter.config.r, 8);
        assert_eq!(adapter.config.alpha, 16.0);
        assert!(adapter
            .config
            .target_modules
            .contains(&"q_proj".to_string()));

        // Check loaded weights
        let weights = adapter.get_weights("q_proj", 0).unwrap();
        assert_eq!(weights.r, 8);
        assert_eq!(weights.k, 64);
        assert_eq!(weights.d, 128);
        assert_eq!(weights.lora_a.len(), 8 * 64);
        assert_eq!(weights.lora_b.len(), 128 * 8);
        assert!((weights.scaling - 2.0).abs() < 1e-6); // alpha/r = 16/8 = 2.0
    }

    #[test]
    fn test_load_from_directory_no_config() {
        let tmp_dir = tempfile::tempdir().unwrap();
        let adapter_dir = tmp_dir.path().join("no_config");
        std::fs::create_dir(&adapter_dir).unwrap();

        let result = LoRAAdapter::load_from_directory(&adapter_dir);
        assert!(result.is_err());
        let err_msg = format!("{}", result.unwrap_err());
        assert!(err_msg.contains("adapter_config.json") || err_msg.contains("config.json"));
    }
}
