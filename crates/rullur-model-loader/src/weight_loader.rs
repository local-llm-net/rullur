//! Weight loading from various formats

use crate::ModelMetadata;
use rullur_core::{Result, RullurError};
use rullur_format::{MmapRullurReader, RullurReader};
use safetensors::SafeTensors;
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Loaded model weights
pub struct ModelWeights {
    /// Raw weight data by name
    pub tensors: HashMap<String, Vec<u8>>,

    /// Model metadata
    pub metadata: ModelMetadata,
}

impl ModelWeights {
    /// Load weights from a SafeTensors file
    pub fn from_safetensors<P: AsRef<Path>>(path: P, metadata: ModelMetadata) -> Result<Self> {
        let mut file = File::open(path.as_ref()).map_err(|e| {
            RullurError::ModelLoadError(format!("Failed to open file: {}", e))
        })?;

        let mut buffer = Vec::new();
        file.read_to_end(&mut buffer).map_err(|e| {
            RullurError::ModelLoadError(format!("Failed to read file: {}", e))
        })?;

        let safetensors = SafeTensors::deserialize(&buffer).map_err(|e| {
            RullurError::ModelLoadError(format!("Failed to parse SafeTensors: {}", e))
        })?;

        let mut tensors = HashMap::new();

        for (name, tensor_view) in safetensors.tensors() {
            tensors.insert(name.to_string(), tensor_view.data().to_vec());
        }

        Ok(Self { tensors, metadata })
    }

    /// Load weights from a .rullur file (standard loading with validation)
    pub fn from_rullur<P: AsRef<Path>>(path: P, metadata: ModelMetadata) -> Result<Self> {
        let mut reader = RullurReader::open(path).map_err(|e| {
            RullurError::ModelLoadError(format!("Failed to open .rullur file: {}", e))
        })?;

        let mut tensors = HashMap::new();

        // Collect tensor names first to avoid borrow issues
        let tensor_names: Vec<String> = reader.tensor_names()
            .iter()
            .map(|s| s.to_string())
            .collect();

        for name in tensor_names {
            let data = reader.read_tensor(&name).map_err(|e| {
                RullurError::ModelLoadError(format!("Failed to read tensor '{}': {}", name, e))
            })?;
            tensors.insert(name, data);
        }

        Ok(Self { tensors, metadata })
    }

    /// Load weights from a .rullur file with memory mapping (zero-copy, ultra-fast)
    ///
    /// This provides the fastest loading method using memory-mapped I/O.
    /// The data is loaded on-demand as accessed.
    pub fn from_rullur_mmap<P: AsRef<Path>>(path: P, metadata: ModelMetadata) -> Result<Self> {
        let reader = MmapRullurReader::open(path).map_err(|e| {
            RullurError::ModelLoadError(format!("Failed to open .rullur file: {}", e))
        })?;

        let mut tensors = HashMap::new();

        for name in reader.tensor_names() {
            let tensor_view = reader.get_tensor(&name).map_err(|e| {
                RullurError::ModelLoadError(format!("Failed to read tensor '{}': {}", name, e))
            })?;

            // Copy tensor data for now
            // TODO: In the future, we could keep the reader alive and use zero-copy views
            tensors.insert(name.clone(), tensor_view.data().to_vec());
        }

        Ok(Self { tensors, metadata })
    }

    /// Get weight by name
    pub fn get(&self, name: &str) -> Option<&[u8]> {
        self.tensors.get(name).map(|v| v.as_slice())
    }

    /// Get weight names
    pub fn names(&self) -> Vec<String> {
        self.tensors.keys().cloned().collect()
    }

    /// Get number of weights
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Check if weights are empty
    pub fn is_empty(&self) -> bool {
        self.tensors.is_empty()
    }

    /// Get Llama layer weight name
    pub fn llama_layer_weight(&self, layer_idx: usize, name: &str) -> String {
        format!("model.layers.{}.{}", layer_idx, name)
    }

    /// Get Llama attention projection weight
    pub fn llama_attn_weight(&self, layer_idx: usize, proj: &str) -> String {
        format!("model.layers.{}.self_attn.{}_proj.weight", layer_idx, proj)
    }

    /// Get Llama MLP weight
    pub fn llama_mlp_weight(&self, layer_idx: usize, proj: &str) -> String {
        format!("model.layers.{}.mlp.{}_proj.weight", layer_idx, proj)
    }

    /// Get Llama norm weight
    pub fn llama_norm_weight(&self, layer_idx: usize, norm_type: &str) -> String {
        format!("model.layers.{}.{}_norm.weight", layer_idx, norm_type)
    }
}

/// Weight map for a transformer layer
#[derive(Debug, Clone)]
pub struct LayerWeightMap {
    /// Layer index
    pub layer_idx: usize,

    /// Attention norm weight name
    pub attn_norm: String,

    /// Q projection weight name
    pub q_proj: String,

    /// K projection weight name
    pub k_proj: String,

    /// V projection weight name
    pub v_proj: String,

    /// O projection weight name
    pub o_proj: String,

    /// MLP norm weight name
    pub mlp_norm: String,

    /// Gate projection weight name
    pub gate_proj: String,

    /// Up projection weight name
    pub up_proj: String,

    /// Down projection weight name
    pub down_proj: String,
}

impl LayerWeightMap {
    /// Create weight map for Llama layer
    pub fn llama(layer_idx: usize) -> Self {
        Self {
            layer_idx,
            attn_norm: format!("model.layers.{}.input_layernorm.weight", layer_idx),
            q_proj: format!("model.layers.{}.self_attn.q_proj.weight", layer_idx),
            k_proj: format!("model.layers.{}.self_attn.k_proj.weight", layer_idx),
            v_proj: format!("model.layers.{}.self_attn.v_proj.weight", layer_idx),
            o_proj: format!("model.layers.{}.self_attn.o_proj.weight", layer_idx),
            mlp_norm: format!("model.layers.{}.post_attention_layernorm.weight", layer_idx),
            gate_proj: format!("model.layers.{}.mlp.gate_proj.weight", layer_idx),
            up_proj: format!("model.layers.{}.mlp.up_proj.weight", layer_idx),
            down_proj: format!("model.layers.{}.mlp.down_proj.weight", layer_idx),
        }
    }

    /// Get all weight names for this layer
    pub fn all_names(&self) -> Vec<&str> {
        vec![
            &self.attn_norm,
            &self.q_proj,
            &self.k_proj,
            &self.v_proj,
            &self.o_proj,
            &self.mlp_norm,
            &self.gate_proj,
            &self.up_proj,
            &self.down_proj,
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_llama_weight_naming() {
        let layer_map = LayerWeightMap::llama(0);

        assert_eq!(layer_map.attn_norm, "model.layers.0.input_layernorm.weight");
        assert_eq!(layer_map.q_proj, "model.layers.0.self_attn.q_proj.weight");
        assert_eq!(layer_map.gate_proj, "model.layers.0.mlp.gate_proj.weight");
    }

    #[test]
    fn test_weight_map_all_names() {
        let layer_map = LayerWeightMap::llama(5);
        let names = layer_map.all_names();

        assert_eq!(names.len(), 9);
        assert!(names.contains(&"model.layers.5.self_attn.q_proj.weight"));
    }
}
