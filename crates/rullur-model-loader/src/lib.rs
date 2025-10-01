//! Rullur Model Loader
//!
//! This crate handles loading models from various formats (SafeTensors, GGUF, etc.)
//! and provides model metadata and weight storage.

pub mod metadata;
pub mod weight_store;
pub mod safetensors_loader;
pub mod weight_loader;
pub mod llama_loader;
pub mod tokenizer;
pub mod quantize_weights;

pub use metadata::{ModelMetadata, ModelArchitecture};
pub use weight_store::WeightStore;
pub use safetensors_loader::SafeTensorsLoader;
pub use weight_loader::{LayerWeightMap, ModelWeights};
pub use llama_loader::{LlamaWeightNames, LlamaLayerWeightNames};
pub use tokenizer::LlamaTokenizer;
pub use quantize_weights::{
    QuantizationConfig, QuantizedWeights, quantize_model_weights,
    quantize_per_channel, quantize_group_wise, estimate_quantized_size,
};
