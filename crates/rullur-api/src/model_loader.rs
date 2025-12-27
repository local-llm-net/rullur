//! Model loading and initialization
//!
//! This module handles loading model weights, building compute graphs,
//! and creating inference sessions.

use crate::engine::{BackendSelection, InferenceEngine};
use crate::errors::{ApiError, ApiResult};
use rullur_core::{Backend, DataType, TensorId, TensorShape};
use rullur_cpu::CpuBackend;
use rullur_decomposer::{ComputeGraph, GraphBuilder, LlamaModel, LlamaModelWeights};
use rullur_executor::InferenceSession;
use rullur_model_loader::{ModelMetadata, ModelWeights, ModelArchitecture};
use serde::{Deserialize, Serialize};
use std::path::Path;
use std::sync::Arc;
use std::fs;

/// Model configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub model: ModelInfo,
    pub weights: WeightsConfig,
    pub tokenizer: TokenizerConfig,
    pub runtime: RuntimeConfig,
    pub server: ServerConfig,
    pub generation: GenerationConfig,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub architecture: String,
    pub size: String,
    #[serde(default)]
    pub params: Option<CustomModelParams>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CustomModelParams {
    pub num_layers: usize,
    pub hidden_size: usize,
    pub intermediate_size: usize,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub vocab_size: usize,
    pub max_seq_len: usize,
    pub rope_theta: f32,
    pub rms_norm_eps: f32,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightsConfig {
    pub path: String,
    pub format: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TokenizerConfig {
    pub path: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RuntimeConfig {
    pub backend: String,
    pub max_batch_size: usize,
    pub max_seq_len: usize,
    pub use_kv_cache: bool,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ServerConfig {
    pub host: String,
    pub port: u16,
    pub enable_cors: bool,
    pub log_level: String,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerationConfig {
    pub default_max_tokens: usize,
    pub default_temperature: f32,
    pub default_top_p: f32,
    pub default_top_k: usize,
    pub stop_token_ids: Vec<u32>,
}

impl ModelConfig {
    /// Load configuration from TOML file
    pub fn from_file<P: AsRef<Path>>(path: P) -> ApiResult<Self> {
        let content = fs::read_to_string(path.as_ref())
            .map_err(|e| ApiError::Internal(format!("Failed to read config file: {}", e)))?;

        toml::from_str(&content)
            .map_err(|e| ApiError::Internal(format!("Failed to parse config: {}", e)))
    }

    /// Get model metadata from configuration
    pub fn get_metadata(&self) -> ApiResult<ModelMetadata> {
        // If custom params are provided, use them
        if let Some(ref params) = self.model.params {
            let architecture = self.parse_architecture()?;
            return Ok(ModelMetadata {
                architecture,
                num_layers: params.num_layers,
                hidden_size: params.hidden_size,
                intermediate_size: params.intermediate_size,
                num_heads: params.num_heads,
                num_kv_heads: params.num_kv_heads,
                vocab_size: params.vocab_size,
                max_seq_len: params.max_seq_len,
                rope_theta: params.rope_theta,
                rms_norm_eps: params.rms_norm_eps,
                sliding_window: None,
                num_experts: None,
                num_experts_per_token: None,
            });
        }

        // Otherwise use preset based on architecture and size
        let metadata = match (self.model.architecture.as_str(), self.model.size.as_str()) {
            ("llama", "7b") => ModelMetadata::llama2_7b(),
            ("llama", "13b") => ModelMetadata::llama2_13b(),
            ("llama", "70b") => ModelMetadata::llama2_70b(),
            _ => {
                return Err(ApiError::Internal(format!(
                    "Unknown model preset: {} {}. Use 'custom' size and provide params.",
                    self.model.architecture, self.model.size
                )))
            }
        };

        Ok(metadata)
    }

    /// Parse architecture string to enum
    fn parse_architecture(&self) -> ApiResult<ModelArchitecture> {
        match self.model.architecture.to_lowercase().as_str() {
            "llama" => Ok(ModelArchitecture::Llama),
            "mistral" => Ok(ModelArchitecture::Mistral),
            "mixtral" => Ok(ModelArchitecture::Mixtral),
            "phi" => Ok(ModelArchitecture::Phi),
            "gemma" => Ok(ModelArchitecture::Gemma),
            "qwen" => Ok(ModelArchitecture::Qwen),
            _ => Err(ApiError::Internal(format!(
                "Unknown architecture: {}",
                self.model.architecture
            ))),
        }
    }

    /// Parse backend string to BackendSelection
    pub fn parse_backend(&self) -> BackendSelection {
        match self.runtime.backend.to_lowercase().as_str() {
            "cpu" => BackendSelection::Cpu,
            #[cfg(feature = "cuda")]
            "cuda" => BackendSelection::Cuda,
            "auto" => BackendSelection::Auto,
            _ => {
                tracing::warn!(
                    "Unknown backend '{}', using auto",
                    self.runtime.backend
                );
                BackendSelection::Auto
            }
        }
    }
}

/// Model loader that orchestrates the full loading process
pub struct ModelLoader {
    config: ModelConfig,
}

impl ModelLoader {
    /// Create a new model loader from configuration
    pub fn new(config: ModelConfig) -> Self {
        Self { config }
    }

    /// Load the model and create an inference engine
    ///
    /// This performs the full loading pipeline:
    /// 1. Load model weights from disk
    /// 2. Build compute graph
    /// 3. Create inference session
    /// 4. Initialize inference engine
    pub async fn load(&self) -> ApiResult<InferenceEngine> {
        tracing::info!("Loading model: {}", self.config.model.name);

        // Step 1: Get model metadata
        let metadata = self.config.get_metadata()?;
        tracing::info!(
            "Model metadata: {} architecture, {} layers, {} hidden size",
            format!("{:?}", metadata.architecture),
            metadata.num_layers,
            metadata.hidden_size
        );

        // Step 2: Load weights
        tracing::info!("Loading weights from: {}", self.config.weights.path);
        let model_weights = self.load_weights(&metadata)?;
        tracing::info!("Loaded {} weight tensors", model_weights.len());

        // Step 3: Create backend
        let backend_type = self.config.parse_backend();
        tracing::info!("Initializing backend: {:?}", backend_type);
        let backend = self.create_backend(backend_type)?;

        // Step 4: Build compute graph
        tracing::info!("Building compute graph...");
        let (graph, weight_tensor_ids) = self.build_graph(&metadata)?;
        tracing::info!(
            "Built graph with {} ops, {} tensors",
            graph.ops.len(),
            graph.tensor_shapes.len()
        );

        // Step 5: Create inference session
        tracing::info!("Creating inference session...");
        let session = Arc::new(
            InferenceSession::new(backend, graph)
                .map_err(|e| ApiError::Internal(format!("Failed to create session: {}", e)))?
        );

        // Step 6: Load weights into session
        tracing::info!("Loading weights into session...");
        self.load_weights_into_session(&session, &model_weights, &weight_tensor_ids)?;

        // Step 7: Create inference engine with session
        tracing::info!("Creating inference engine...");
        let engine = InferenceEngine::with_session(
            self.config.model.name.clone(),
            &self.config.tokenizer.path,
            session,
            self.config.runtime.max_seq_len,
        )?;

        tracing::info!("✓ Model loaded successfully!");
        Ok(engine)
    }

    /// Load model weights from disk
    fn load_weights(&self, metadata: &ModelMetadata) -> ApiResult<ModelWeights> {
        let path = &self.config.weights.path;

        match self.config.weights.format.as_str() {
            "safetensors" => {
                ModelWeights::from_safetensors(path, metadata.clone())
                    .map_err(|e| ApiError::Internal(format!("Failed to load SafeTensors: {}", e)))
            }
            "rullur" => {
                ModelWeights::from_rullur(path, metadata.clone())
                    .map_err(|e| ApiError::Internal(format!("Failed to load Rullur: {}", e)))
            }
            "rullur_mmap" => {
                ModelWeights::from_rullur_mmap(path, metadata.clone())
                    .map_err(|e| ApiError::Internal(format!("Failed to load Rullur (mmap): {}", e)))
            }
            _ => Err(ApiError::Internal(format!(
                "Unknown weight format: {}",
                self.config.weights.format
            ))),
        }
    }

    /// Create backend based on configuration
    fn create_backend(&self, backend_type: BackendSelection) -> ApiResult<Arc<dyn Backend>> {
        match backend_type {
            BackendSelection::Cpu => {
                Ok(Arc::new(CpuBackend::new()) as Arc<dyn Backend>)
            }
            #[cfg(feature = "cuda")]
            BackendSelection::Cuda => {
                use rullur_cuda::CudaBackend;
                CudaBackend::new()
                    .map(|b| Arc::new(b) as Arc<dyn Backend>)
                    .map_err(|e| ApiError::Internal(format!("Failed to create CUDA backend: {}", e)))
            }
            BackendSelection::Auto => {
                #[cfg(feature = "cuda")]
                {
                    use rullur_cuda::CudaBackend;
                    if let Ok(cuda_backend) = CudaBackend::new() {
                        tracing::info!("Using CUDA backend");
                        return Ok(Arc::new(cuda_backend) as Arc<dyn Backend>);
                    }
                }
                tracing::info!("Using CPU backend");
                Ok(Arc::new(CpuBackend::new()) as Arc<dyn Backend>)
            }
            #[allow(unreachable_patterns)]
            _ => Err(ApiError::Internal(format!(
                "Backend {:?} not supported in this build",
                backend_type
            ))),
        }
    }

    /// Build compute graph for the model
    fn build_graph(&self, metadata: &ModelMetadata) -> ApiResult<(ComputeGraph, Vec<TensorId>)> {
        // Currently only supports LLaMA architecture
        if metadata.architecture != ModelArchitecture::Llama {
            return Err(ApiError::Internal(format!(
                "Currently only LLaMA architecture is supported, got {:?}",
                metadata.architecture
            )));
        }

        let mut builder = GraphBuilder::new();
        let llama_model = LlamaModel::new(metadata.clone());

        // Allocate weight tensors
        let weight_ids = llama_model.allocate_weights(&mut builder);

        // Create input tensor for token IDs [batch_size, seq_len]
        // For simplicity, we'll use batch_size=1, seq_len=1 for autoregressive generation
        let input_shape = TensorShape::new(vec![1, 1], DataType::F32);
        let input_token = builder.alloc_tensor(input_shape);

        // Decompose the model to build the full graph
        let logits = llama_model
            .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
            .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;

        // Mark input and output
        builder.mark_inputs(vec![input_token]);
        builder.mark_outputs(vec![logits]);

        // Get all weight tensor IDs in the correct order
        let weight_tensor_ids = llama_model.get_weight_tensor_ids(&weight_ids);

        // Build the graph
        let graph = builder
            .build()
            .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;

        Ok((graph, weight_tensor_ids))
    }

    /// Load weights from ModelWeights into the inference session
    fn load_weights_into_session(
        &self,
        session: &InferenceSession,
        model_weights: &ModelWeights,
        weight_tensor_ids: &[TensorId],
    ) -> ApiResult<()> {
        use rullur_model_loader::LlamaWeightNames;

        let metadata = self.config.get_metadata()?;

        // Currently only supports LLaMA architecture
        if metadata.architecture != ModelArchitecture::Llama {
            return Err(ApiError::Internal(format!(
                "Weight loading currently only supports LLaMA architecture, got {:?}",
                metadata.architecture
            )));
        }

        // Create LLaMA weight names in the correct order
        let weight_names = LlamaWeightNames::new(metadata.num_layers);
        let all_names = weight_names.all_names();

        // Verify we have the expected number of weights
        if weight_tensor_ids.len() != all_names.len() {
            return Err(ApiError::Internal(format!(
                "Weight tensor count mismatch: graph has {} tensor IDs, expected {} weights",
                weight_tensor_ids.len(),
                all_names.len()
            )));
        }

        tracing::info!("Loading {} weights into session...", all_names.len());

        // Get tensor shapes from graph for validation
        let graph = session.graph();

        // Load each weight into its corresponding tensor
        let mut loaded_count = 0;
        let mut missing_weights = Vec::new();

        for (tensor_id, weight_name) in weight_tensor_ids.iter().zip(all_names.iter()) {
            if let Some(weight_data) = model_weights.get(weight_name) {
                // Validate shape before loading
                if let Some(expected_shape) = graph.tensor_shapes.get(tensor_id) {
                    let expected_bytes = expected_shape.size_bytes();
                    let actual_bytes = weight_data.len();

                    if actual_bytes != expected_bytes {
                        return Err(ApiError::Internal(format!(
                            "Shape mismatch for '{}': expected {} bytes ({:?}), got {} bytes",
                            weight_name, expected_bytes, expected_shape, actual_bytes
                        )));
                    }
                }

                session
                    .set_tensor_data(*tensor_id, weight_data)
                    .map_err(|e| {
                        ApiError::Internal(format!(
                            "Failed to load weight '{}': {}",
                            weight_name, e
                        ))
                    })?;
                loaded_count += 1;

                if loaded_count % 50 == 0 {
                    tracing::debug!("Loaded {}/{} weights", loaded_count, all_names.len());
                }
            } else {
                missing_weights.push(weight_name.to_string());
            }
        }

        if !missing_weights.is_empty() {
            tracing::warn!(
                "Missing {} weights: {:?}",
                missing_weights.len(),
                &missing_weights[..missing_weights.len().min(5)]
            );
            return Err(ApiError::Internal(format!(
                "Missing {} required weights from model file",
                missing_weights.len()
            )));
        }

        tracing::info!("Successfully loaded all {} weights", loaded_count);
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_parse_backend() {
        let mut config = ModelConfig {
            model: ModelInfo {
                name: "test".to_string(),
                architecture: "llama".to_string(),
                size: "7b".to_string(),
                params: None,
            },
            weights: WeightsConfig {
                path: "test.safetensors".to_string(),
                format: "safetensors".to_string(),
            },
            tokenizer: TokenizerConfig {
                path: "tokenizer.json".to_string(),
            },
            runtime: RuntimeConfig {
                backend: "cpu".to_string(),
                max_batch_size: 8,
                max_seq_len: 2048,
                use_kv_cache: true,
            },
            server: ServerConfig {
                host: "0.0.0.0".to_string(),
                port: 8000,
                enable_cors: true,
                log_level: "info".to_string(),
            },
            generation: GenerationConfig {
                default_max_tokens: 512,
                default_temperature: 0.7,
                default_top_p: 0.9,
                default_top_k: 50,
                stop_token_ids: vec![2],
            },
        };

        assert_eq!(config.parse_backend(), BackendSelection::Cpu);

        config.runtime.backend = "auto".to_string();
        assert_eq!(config.parse_backend(), BackendSelection::Auto);
    }

    #[test]
    fn test_metadata_presets() {
        let config = ModelConfig {
            model: ModelInfo {
                name: "llama-2-7b".to_string(),
                architecture: "llama".to_string(),
                size: "7b".to_string(),
                params: None,
            },
            weights: WeightsConfig {
                path: "test.safetensors".to_string(),
                format: "safetensors".to_string(),
            },
            tokenizer: TokenizerConfig {
                path: "tokenizer.json".to_string(),
            },
            runtime: RuntimeConfig {
                backend: "cpu".to_string(),
                max_batch_size: 8,
                max_seq_len: 2048,
                use_kv_cache: true,
            },
            server: ServerConfig {
                host: "0.0.0.0".to_string(),
                port: 8000,
                enable_cors: true,
                log_level: "info".to_string(),
            },
            generation: GenerationConfig {
                default_max_tokens: 512,
                default_temperature: 0.7,
                default_top_p: 0.9,
                default_top_k: 50,
                stop_token_ids: vec![2],
            },
        };

        let metadata = config.get_metadata().unwrap();
        assert_eq!(metadata.architecture, ModelArchitecture::Llama);
        assert_eq!(metadata.num_layers, 32);
        assert_eq!(metadata.hidden_size, 4096);
    }
}
