//! Rullur Model Loader
//!
//! This crate handles loading models from various formats (SafeTensors, GGUF, etc.)
//! and provides model metadata and weight storage.

pub mod metadata;
pub mod weight_store;
pub mod safetensors_loader;
pub mod weight_loader;
pub mod llama_loader;
pub mod mistral_loader;
pub mod mixtral_loader;
pub mod phi_loader;
pub mod gemma_loader;
pub mod qwen_loader;
pub mod deepseek_loader;
pub mod command_r_loader;
pub mod falcon_loader;
pub mod bloom_loader;
pub mod gpt_neox_loader;
pub mod tokenizer;
pub mod quantize_weights;

pub use metadata::{ModelMetadata, ModelArchitecture};
pub use weight_store::WeightStore;
pub use safetensors_loader::SafeTensorsLoader;
pub use weight_loader::{LayerWeightMap, ModelWeights};
pub use llama_loader::{LlamaWeightNames, LlamaLayerWeightNames};
pub use mistral_loader::{MistralWeightNames, MistralLayerWeightNames};
pub use mixtral_loader::{MixtralWeightNames, MixtralLayerWeightNames, MixtralExpertWeightNames};
pub use phi_loader::{PhiWeightNames, PhiLayerWeightNames};
pub use gemma_loader::{GemmaWeightNames, GemmaLayerWeightNames};
pub use qwen_loader::{QwenWeightNames, QwenLayerWeightNames};
pub use deepseek_loader::{DeepSeekWeightNames, DeepSeekLayerWeightNames, DeepSeekExpertWeightNames};
pub use command_r_loader::{CommandRWeightNames, CommandRLayerWeightNames};
pub use falcon_loader::{FalconWeightNames, FalconLayerWeightNames};
pub use bloom_loader::{BloomWeightNames, BloomLayerWeightNames};
pub use gpt_neox_loader::{GptNeoXWeightNames, GptNeoXLayerWeightNames};
pub use tokenizer::LlamaTokenizer;
pub use quantize_weights::{
    QuantizationConfig, QuantizedWeights, quantize_model_weights,
    quantize_per_channel, quantize_group_wise, estimate_quantized_size,
};
