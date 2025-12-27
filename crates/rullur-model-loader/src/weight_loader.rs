//! Weight loading from various formats

use crate::ModelMetadata;
use half::{bf16, f16};
use rullur_core::{Result, RullurError};
use rullur_format::{MmapRullurReader, RullurReader};
use safetensors::{Dtype, SafeTensors};
use std::collections::HashMap;
use std::fs::File;
use std::io::Read;
use std::path::Path;

/// Convert tensor data from various dtypes to F32
///
/// SafeTensors files often store weights in BF16 or F16 for efficiency.
/// This function converts them to F32 for uniform processing.
fn convert_to_f32(data: &[u8], dtype: Dtype) -> std::result::Result<Vec<u8>, String> {
    match dtype {
        Dtype::F32 => Ok(data.to_vec()),
        Dtype::F16 => {
            // F16 is 2 bytes per element
            if data.len() % 2 != 0 {
                return Err("F16 data length must be even".to_string());
            }
            let num_elements = data.len() / 2;
            let mut result = Vec::with_capacity(num_elements * 4);

            for i in 0..num_elements {
                let bytes = [data[i * 2], data[i * 2 + 1]];
                let f16_val = f16::from_le_bytes(bytes);
                let f32_val = f16_val.to_f32();
                result.extend_from_slice(&f32_val.to_le_bytes());
            }

            Ok(result)
        }
        Dtype::BF16 => {
            // BF16 is 2 bytes per element
            if data.len() % 2 != 0 {
                return Err("BF16 data length must be even".to_string());
            }
            let num_elements = data.len() / 2;
            let mut result = Vec::with_capacity(num_elements * 4);

            for i in 0..num_elements {
                let bytes = [data[i * 2], data[i * 2 + 1]];
                let bf16_val = bf16::from_le_bytes(bytes);
                let f32_val = bf16_val.to_f32();
                result.extend_from_slice(&f32_val.to_le_bytes());
            }

            Ok(result)
        }
        Dtype::F64 => {
            // F64 is 8 bytes per element, convert to F32
            if data.len() % 8 != 0 {
                return Err("F64 data length must be multiple of 8".to_string());
            }
            let num_elements = data.len() / 8;
            let mut result = Vec::with_capacity(num_elements * 4);

            for i in 0..num_elements {
                let bytes: [u8; 8] = data[i * 8..i * 8 + 8].try_into().unwrap();
                let f64_val = f64::from_le_bytes(bytes);
                let f32_val = f64_val as f32;
                result.extend_from_slice(&f32_val.to_le_bytes());
            }

            Ok(result)
        }
        other => Err(format!("Unsupported dtype for F32 conversion: {:?}", other)),
    }
}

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
            let dtype = tensor_view.dtype();
            let raw_data = tensor_view.data();

            // Convert to F32 if needed
            let converted_data = convert_to_f32(raw_data, dtype).map_err(|e| {
                RullurError::ModelLoadError(format!(
                    "Failed to convert tensor '{}' from {:?} to F32: {}",
                    name, dtype, e
                ))
            })?;

            tracing::debug!(
                "Loaded tensor '{}': {:?} {:?} -> F32 ({} -> {} bytes)",
                name,
                tensor_view.shape(),
                dtype,
                raw_data.len(),
                converted_data.len()
            );

            tensors.insert(name.to_string(), converted_data);
        }

        tracing::info!(
            "Loaded {} tensors from SafeTensors file",
            tensors.len()
        );

        Ok(Self { tensors, metadata })
    }

    /// Load weights from a directory containing sharded SafeTensors files
    ///
    /// This handles models split across multiple files (e.g., model-00001-of-00002.safetensors).
    /// It reads the model.safetensors.index.json to discover all shards.
    pub fn from_safetensors_dir<P: AsRef<Path>>(dir: P, metadata: ModelMetadata) -> Result<Self> {
        let dir_path = dir.as_ref();
        let index_path = dir_path.join("model.safetensors.index.json");

        // Check if this is a sharded model (has index file)
        if index_path.exists() {
            Self::load_sharded_safetensors(dir_path, &index_path, metadata)
        } else {
            // Try single file
            let single_file = dir_path.join("model.safetensors");
            if single_file.exists() {
                Self::from_safetensors(single_file, metadata)
            } else {
                Err(RullurError::ModelLoadError(format!(
                    "No model.safetensors or model.safetensors.index.json found in {:?}",
                    dir_path
                )))
            }
        }
    }

    /// Load sharded SafeTensors files
    fn load_sharded_safetensors(
        dir_path: &Path,
        index_path: &Path,
        metadata: ModelMetadata,
    ) -> Result<Self> {
        // Read the index file
        let index_content = std::fs::read_to_string(index_path).map_err(|e| {
            RullurError::ModelLoadError(format!("Failed to read index file: {}", e))
        })?;

        let index: serde_json::Value = serde_json::from_str(&index_content).map_err(|e| {
            RullurError::ModelLoadError(format!("Failed to parse index JSON: {}", e))
        })?;

        // Get unique shard files from weight_map
        let weight_map = index["weight_map"]
            .as_object()
            .ok_or_else(|| RullurError::ModelLoadError("Invalid index: missing weight_map".into()))?;

        let mut shard_files: std::collections::HashSet<String> = std::collections::HashSet::new();
        for file in weight_map.values() {
            if let Some(f) = file.as_str() {
                shard_files.insert(f.to_string());
            }
        }

        tracing::info!("Loading {} shards from {:?}", shard_files.len(), dir_path);

        let mut tensors = HashMap::new();

        // Load each shard
        for shard_file in &shard_files {
            let shard_path = dir_path.join(shard_file);
            tracing::info!("Loading shard: {:?}", shard_path);

            let mut file = File::open(&shard_path).map_err(|e| {
                RullurError::ModelLoadError(format!("Failed to open shard {:?}: {}", shard_path, e))
            })?;

            let mut buffer = Vec::new();
            file.read_to_end(&mut buffer).map_err(|e| {
                RullurError::ModelLoadError(format!("Failed to read shard {:?}: {}", shard_path, e))
            })?;

            let safetensors = SafeTensors::deserialize(&buffer).map_err(|e| {
                RullurError::ModelLoadError(format!(
                    "Failed to parse SafeTensors {:?}: {}",
                    shard_path, e
                ))
            })?;

            for (name, tensor_view) in safetensors.tensors() {
                let dtype = tensor_view.dtype();
                let raw_data = tensor_view.data();

                let converted_data = convert_to_f32(raw_data, dtype).map_err(|e| {
                    RullurError::ModelLoadError(format!(
                        "Failed to convert tensor '{}' from {:?} to F32: {}",
                        name, dtype, e
                    ))
                })?;

                tracing::debug!(
                    "Loaded tensor '{}': {:?} {:?} -> F32 ({} -> {} bytes)",
                    name,
                    tensor_view.shape(),
                    dtype,
                    raw_data.len(),
                    converted_data.len()
                );

                tensors.insert(name.to_string(), converted_data);
            }
        }

        tracing::info!(
            "Loaded {} tensors from {} shards",
            tensors.len(),
            shard_files.len()
        );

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

    #[test]
    fn test_convert_f32_passthrough() {
        // F32 data should pass through unchanged
        let f32_data: Vec<u8> = vec![1.0f32, 2.0f32, 3.0f32]
            .iter()
            .flat_map(|f| f.to_le_bytes())
            .collect();

        let result = convert_to_f32(&f32_data, Dtype::F32).unwrap();
        assert_eq!(result, f32_data);
    }

    #[test]
    fn test_convert_f16_to_f32() {
        // Convert F16 [1.0, 2.0] to F32
        let f16_vals = [f16::from_f32(1.0), f16::from_f32(2.0)];
        let f16_data: Vec<u8> = f16_vals.iter().flat_map(|f| f.to_le_bytes()).collect();

        let result = convert_to_f32(&f16_data, Dtype::F16).unwrap();

        // Should be 8 bytes (2 f32 values)
        assert_eq!(result.len(), 8);

        // Parse back and verify
        let f32_1 = f32::from_le_bytes(result[0..4].try_into().unwrap());
        let f32_2 = f32::from_le_bytes(result[4..8].try_into().unwrap());

        assert!((f32_1 - 1.0).abs() < 0.01);
        assert!((f32_2 - 2.0).abs() < 0.01);
    }

    #[test]
    fn test_convert_bf16_to_f32() {
        // Convert BF16 [1.0, 2.0] to F32
        let bf16_vals = [bf16::from_f32(1.0), bf16::from_f32(2.0)];
        let bf16_data: Vec<u8> = bf16_vals.iter().flat_map(|f| f.to_le_bytes()).collect();

        let result = convert_to_f32(&bf16_data, Dtype::BF16).unwrap();

        // Should be 8 bytes (2 f32 values)
        assert_eq!(result.len(), 8);

        // Parse back and verify
        let f32_1 = f32::from_le_bytes(result[0..4].try_into().unwrap());
        let f32_2 = f32::from_le_bytes(result[4..8].try_into().unwrap());

        assert!((f32_1 - 1.0).abs() < 0.01);
        assert!((f32_2 - 2.0).abs() < 0.01);
    }

    #[test]
    fn test_convert_invalid_length() {
        // Odd number of bytes should fail for F16
        let invalid_data = vec![0u8, 1, 2];
        let result = convert_to_f32(&invalid_data, Dtype::F16);
        assert!(result.is_err());
    }
}
