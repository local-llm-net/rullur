//! Model loading and initialization
//!
//! This module handles loading model weights, building compute graphs,
//! and creating inference sessions.

use crate::engine::{BackendSelection, InferenceEngine};
use crate::errors::{ApiError, ApiResult};
use rullur_core::{Backend, DataType, TensorId, TensorShape};
use rullur_cpu::CpuBackend;
use rullur_decomposer::{
    AquilaModel, BaichuanModel, BgeModel, BloomModel, ChatGLMModel, CommandRModel, ComputeGraph,
    DbrxModel, DeepSeekModel, E5MistralModel, FalconModel, Gemma2Model, GemmaModel, GptJModel,
    GptNeoXModel, GraniteModel, GraphBuilder, GteQwenModel, InternLMModel, Llama4Model, LlamaModel,
    Mamba2Model, MambaModel, MistralModel, MixtralModel, MptModel, Phi4Model, PhiModel,
    Qwen25Model, QwenModel, StableLMModel, StarCoderModel, WhisperModel,
};
use rullur_executor::InferenceSession;
use rullur_model_loader::{
    AquilaWeightNames, BaichuanWeightNames, BgeWeightNames, BloomWeightNames, ChatGLMWeightNames,
    CommandRWeightNames, DbrxWeightNames, DeepSeekWeightNames, E5MistralWeightNames,
    FalconWeightNames, Gemma2WeightNames, GemmaWeightNames, GptJWeightNames, GptNeoXWeightNames,
    GraniteWeightNames, GteQwenWeightNames, InternLMWeightNames, InternVLWeightNames,
    LLaVAWeightNames, Llama4WeightNames, Mamba2WeightNames, MambaWeightNames, MistralWeightNames,
    MixtralWeightNames, ModelArchitecture, ModelMetadata, ModelWeights, MptWeightNames,
    Phi3VisionWeightNames, Phi4WeightNames, Qwen25WeightNames, Qwen2VLWeightNames, QwenWeightNames,
    StableLMWeightNames, StarCoderWeightNames, WhisperWeightNames,
};
use serde::{Deserialize, Serialize};
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

/// Validate and canonicalize a path, optionally ensuring it's within a base directory
///
/// # Security
/// This function prevents path traversal attacks by:
/// 1. Canonicalizing the path to resolve symlinks and `..` components
/// 2. Optionally checking that the path is within a base directory
///
/// # Arguments
/// * `path` - The path to validate
/// * `base_dir` - Optional base directory that the path must be within
///
/// # Returns
/// The canonicalized path if valid, or an error if:
/// - The path cannot be canonicalized (doesn't exist or permission denied)
/// - The path is outside the base directory (if base_dir is provided)
pub fn validate_path(path: &str, base_dir: Option<&Path>) -> ApiResult<PathBuf> {
    let path = PathBuf::from(path);

    // Check if the path exists before canonicalizing
    if !path.exists() {
        return Err(ApiError::Internal(format!(
            "Path does not exist: {}",
            path.display()
        )));
    }

    // Canonicalize to resolve symlinks and ..
    let canonical = path.canonicalize().map_err(|e| {
        ApiError::Internal(format!(
            "Failed to resolve path '{}': {}",
            path.display(),
            e
        ))
    })?;

    // If base_dir is provided, ensure the path is within it
    if let Some(base) = base_dir {
        let base_canonical = base.canonicalize().map_err(|e| {
            ApiError::Internal(format!(
                "Failed to resolve base directory '{}': {}",
                base.display(),
                e
            ))
        })?;

        if !canonical.starts_with(&base_canonical) {
            return Err(ApiError::Internal(format!(
                "Path traversal detected: '{}' is outside allowed directory",
                path.display()
            )));
        }
    }

    Ok(canonical)
}

/// Validate that a path string doesn't contain obvious traversal attempts
/// This is a quick check before attempting to access the filesystem
pub fn validate_path_string(path: &str) -> ApiResult<()> {
    // Check for null bytes (could be used to truncate paths in some contexts)
    if path.contains('\0') {
        return Err(ApiError::Internal(
            "Invalid path: contains null byte".to_string(),
        ));
    }

    // Check for excessive path traversal attempts
    let traversal_count = path.matches("..").count();
    if traversal_count > 10 {
        return Err(ApiError::Internal(
            "Invalid path: too many parent directory references".to_string(),
        ));
    }

    // Check path length (prevent DoS via extremely long paths)
    if path.len() > 4096 {
        return Err(ApiError::Internal(
            "Invalid path: exceeds maximum length".to_string(),
        ));
    }

    Ok(())
}

/// Model configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelConfig {
    pub model: ModelInfo,
    pub weights: WeightsConfig,
    pub tokenizer: TokenizerConfig,
    pub runtime: RuntimeConfig,
    pub server: ServerConfig,
    pub generation: GenerationConfig,
    /// Optional path to a draft model for speculative decoding
    #[serde(default)]
    pub draft_model: Option<String>,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub name: String,
    pub architecture: String,
    pub size: String,
    #[serde(default)]
    pub params: Option<CustomModelParams>,
}

fn default_tie_word_embeddings() -> bool {
    false
}

/// Default for `RuntimeConfig::gpu_max_batch`. Keeps runtime behavior identical
/// to HEAD: the GPU KV cache is allocated with 1 slot and the continuous
/// batcher is gated to ≤1 decode request. Operators raise this knob only when
/// the per-batch decode kernels (Step 3 of D011) ship.
fn default_gpu_max_batch() -> usize {
    1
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
    /// Whether the language-model head shares weights with the input
    /// embedding (llama-family default for small models like SmolLM2, Phi-3,
    /// etc.). When true, the model file ships no `lm_head.weight` tensor —
    /// the loader reuses `embed_tokens.weight` instead. Defaults to false
    /// to preserve the prior TOML schema.
    #[serde(default = "default_tie_word_embeddings")]
    pub tie_word_embeddings: bool,
}

/// Quantization format for model weights
#[derive(Debug, Clone, Serialize, Deserialize, Default, PartialEq)]
#[serde(rename_all = "lowercase")]
pub enum QuantizationFormat {
    #[default]
    None,
    Awq,
    Gptq,
    Fp8,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct WeightsConfig {
    pub path: String,
    pub format: String,

    /// Quantization format (awq, gptq, fp8, or none)
    #[serde(default)]
    pub quantization: QuantizationFormat,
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
    /// Maximum number of concurrent decode requests the GPU KV cache is
    /// allocated for. Defaults to 1 (identical to HEAD's single-active-request
    /// behavior). This is the knob Step 3 of D011 raises once the per-batch
    /// decode-attention kernels land; with the default it gates both the KV
    /// cache allocation and the continuous batcher to a single slot/request.
    #[serde(default = "default_gpu_max_batch")]
    pub gpu_max_batch: usize,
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
    ///
    /// # Security
    /// This method validates the config file path before reading.
    /// The paths within the config (weights, tokenizer) are validated when accessed.
    pub fn from_file<P: AsRef<Path>>(path: P) -> ApiResult<Self> {
        let path_str = path.as_ref().to_string_lossy();

        // Validate path string first
        validate_path_string(&path_str)?;

        let content = fs::read_to_string(path.as_ref())
            .map_err(|e| ApiError::Internal(format!("Failed to read config file: {}", e)))?;

        let config: Self = toml::from_str(&content)
            .map_err(|e| ApiError::Internal(format!("Failed to parse config: {}", e)))?;

        // Validate paths within the config
        validate_path_string(&config.weights.path)?;
        validate_path_string(&config.tokenizer.path)?;

        Ok(config)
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
                // DeepSeek-specific fields (not used for basic models)
                kv_lora_rank: None,
                q_lora_rank: None,
                num_shared_experts: None,
                first_moe_layer: None,
                routed_scaling_factor: None,
                rope_head_dim: None,
                tie_word_embeddings: params.tie_word_embeddings,
                has_attention_bias: false,
                eos_token_id: None,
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
            "llama" | "llama2" | "llama3" | "llama3.1" | "llama3.2" | "llama3.3" | "codellama"
            | "yi" => Ok(ModelArchitecture::Llama),
            "mistral" | "mistral-nemo" | "mistral-small" | "mistral-large" => {
                Ok(ModelArchitecture::Mistral)
            }
            "mixtral" => Ok(ModelArchitecture::Mixtral),
            "phi" | "phi3" | "phi3.5" | "phi4" => Ok(ModelArchitecture::Phi),
            "gemma" | "gemma2" | "gemma3" | "gemma4" | "codegemma" => Ok(ModelArchitecture::Gemma),
            "qwen" | "qwen2" | "qwen2.5" | "qwen3" | "qwen3.5" | "qwen2.5-coder"
            | "qwen3-coder" => Ok(ModelArchitecture::Qwen),
            "deepseek-v2" | "deepseek-r1" | "deepseek-coder" => Ok(ModelArchitecture::DeepSeekV2),
            "deepseek-v3" => Ok(ModelArchitecture::DeepSeekV3),
            "falcon" | "falcon2" | "falcon3" => Ok(ModelArchitecture::Falcon),
            "bloom" => Ok(ModelArchitecture::Bloom),
            "gpt-neox" | "gptneox" | "gpt_neox" => Ok(ModelArchitecture::GptNeoX),
            "command-r" | "command-r-plus" | "command-r7b" | "command-a" => {
                Ok(ModelArchitecture::CommandR)
            }
            "stablelm" | "stablelm2" | "stable-code" => Ok(ModelArchitecture::StableLM),
            "dbrx" => Ok(ModelArchitecture::Dbrx),
            "e5-mistral" | "e5mistral" => Ok(ModelArchitecture::E5Mistral),
            "gte-qwen" | "gteqwen" => Ok(ModelArchitecture::GteQwen),
            "bge" | "bge-m3" | "bge-large" => Ok(ModelArchitecture::Bge),
            "mamba" => Ok(ModelArchitecture::Mamba),
            "mamba2" => Ok(ModelArchitecture::Mamba2),
            "internlm" | "internlm2" => Ok(ModelArchitecture::InternLM),
            "chatglm" | "glm4" => Ok(ModelArchitecture::ChatGLM),
            "aquila" => Ok(ModelArchitecture::Aquila),
            "baichuan" | "baichuan2" => Ok(ModelArchitecture::Baichuan),
            "gpt-j" | "gptj" => Ok(ModelArchitecture::GptJ),
            "mpt" => Ok(ModelArchitecture::Mpt),
            "starcoder" | "starcoder2" => Ok(ModelArchitecture::StarCoder),
            "qwen25" => Ok(ModelArchitecture::Qwen25),
            "llama4" => Ok(ModelArchitecture::Llama4),
            "llava" | "llava-1.5" | "llava-next" | "llava-v1.5" | "llava-v1.6" | "llava-1.6"
            | "llava-7b" | "llava-13b" | "llava-34b" => Ok(ModelArchitecture::Llava),
            "qwen2-vl" | "qwen2vl" | "qwen-vl" | "qwen2_vl" => Ok(ModelArchitecture::Qwen2VL),
            "internvl" | "internvl-chat" | "internvl2" | "internvl2.5" | "internvl2_5" => {
                Ok(ModelArchitecture::InternVL)
            }
            "phi3-vision" | "phi3vision" | "phi-vision" | "phi4-vision" | "phi4vision" => {
                Ok(ModelArchitecture::Phi3Vision)
            }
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
            #[cfg(feature = "rocm")]
            "rocm" => BackendSelection::Rocm,
            #[cfg(feature = "metal")]
            "metal" => BackendSelection::Metal,
            "auto" => BackendSelection::Auto,
            _ => {
                tracing::warn!("Unknown backend '{}', using auto", self.runtime.backend);
                BackendSelection::Auto
            }
        }
    }
}

/// Detect quantization format from a model path (auto-detect)
pub fn detect_quantization_from_path(path: &str) -> QuantizationFormat {
    let path_lower = path.to_lowercase();

    if path_lower.contains("awq") || path_lower.ends_with(".awq") {
        QuantizationFormat::Awq
    } else if path_lower.contains("gptq") || path_lower.ends_with(".gptq") {
        QuantizationFormat::Gptq
    } else if path_lower.contains("fp8") {
        QuantizationFormat::Fp8
    } else {
        // Check for quant_config.json alongside the weights
        let quant_config_path = std::path::Path::new(path)
            .parent()
            .map(|p| p.join("quant_config.json"));
        if let Some(p) = quant_config_path {
            if p.exists() {
                if let Ok(contents) = std::fs::read_to_string(&p) {
                    let lower = contents.to_lowercase();
                    if lower.contains("awq") {
                        return QuantizationFormat::Awq;
                    } else if lower.contains("gptq") {
                        return QuantizationFormat::Gptq;
                    } else if lower.contains("fp8") {
                        return QuantizationFormat::Fp8;
                    }
                }
            }
        }
        QuantizationFormat::None
    }
}

/// Map quantization format to inference data type
pub fn quantization_to_dtype(qf: &QuantizationFormat) -> DataType {
    match qf {
        QuantizationFormat::None => DataType::F16,
        QuantizationFormat::Awq => DataType::F16,
        QuantizationFormat::Gptq => DataType::F16,
        QuantizationFormat::Fp8 => DataType::F16,
    }
}

/// Model loader that orchestrates the full loading process
pub struct ModelLoader {
    config: ModelConfig,
}

// ---------------------------------------------------------------------------
// Phi-3 fused-weight split plan (module-level, pure, unit-tested)
// ---------------------------------------------------------------------------

/// Phi-3 fused-weight split element size, in bytes.
///
/// **F32-only landmine.** `ModelWeights::from_safetensors` forces F32
/// (`weight_loader.rs::convert_to_f32`), so every on-disk element is 4
/// bytes when it reaches the split arithmetic. If bf16/fp16 weight loading
/// is ever wired in, this constant becomes a silent half-size-budget
/// landmine — the byte offsets below would slice past the end of the
/// (now 2-byte) fused buffer. `test_phi_weight_srcs` pins the F32 byte
/// budget; add a dtype assert there before changing this.
const PHI_ELEM_BYTES: usize = 4;

/// One source descriptor in the Phi-3 fused-weight split plan.
///
/// `Direct` names a tensor that is already separate on disk (loaded
/// verbatim). `Slice` names a sub-range of a fused tensor (`qkv_proj` or
/// `gate_up_proj`) that must be split out into a separate graph slot.
#[derive(Clone, Debug, PartialEq, Eq)]
enum PhiSrc {
    Direct(String),
    Slice {
        fused: String,
        offset: usize,
        len: usize,
    },
}

/// Build the per-graph-tensor-ID source descriptor list for Phi-3, in the
/// exact order `PhiModel::get_weight_tensor_ids` returns.
///
/// HF Phi-3 ships `model.layers.{i}.self_attn.qkv_proj.weight` (fused Q+K+V,
/// laid out `[hidden+2*kv_hidden, hidden]`) and
/// `model.layers.{i}.mlp.gate_up_proj.weight` (fused gate+up, laid out
/// `[2*intermediate, hidden]`) as contiguous tensors; the rullur graph
/// allocates separate q / k / v and gate / up slots. This returns, per
/// graph tensor ID, where to find its bytes — a direct name lookup for the
/// already-separate tensors, or a `[offset, offset+len)` sub-slice into the
/// fused buffer for the rest.
///
/// Pure function of `metadata` — extracted so the byte arithmetic is
/// unit-testable without a session/backend. The element size is
/// `PHI_ELEM_BYTES` (4, F32) — see the landmine note on that constant.
fn phi_weight_srcs(metadata: &ModelMetadata) -> Vec<PhiSrc> {
    let hidden = metadata.hidden_size;
    let head_dim = hidden / metadata.num_heads;
    let kv_hidden = metadata.num_kv_heads * head_dim;
    let intermediate = metadata.intermediate_size;

    let q_bytes = hidden * hidden * PHI_ELEM_BYTES;
    let kv_bytes = kv_hidden * hidden * PHI_ELEM_BYTES;
    let gate_bytes = intermediate * hidden * PHI_ELEM_BYTES;

    let mut srcs: Vec<PhiSrc> = Vec::with_capacity(2 + metadata.num_layers * 9);
    srcs.push(PhiSrc::Direct("model.embed_tokens.weight".to_string()));

    for layer in 0..metadata.num_layers {
        srcs.push(PhiSrc::Direct(format!(
            "model.layers.{}.input_layernorm.weight",
            layer
        )));

        let qkv = format!("model.layers.{}.self_attn.qkv_proj.weight", layer);
        srcs.push(PhiSrc::Slice {
            fused: qkv.clone(),
            offset: 0,
            len: q_bytes,
        });
        srcs.push(PhiSrc::Slice {
            fused: qkv.clone(),
            offset: q_bytes,
            len: kv_bytes,
        });
        srcs.push(PhiSrc::Slice {
            fused: qkv,
            offset: q_bytes + kv_bytes,
            len: kv_bytes,
        });

        srcs.push(PhiSrc::Direct(format!(
            "model.layers.{}.self_attn.o_proj.weight",
            layer
        )));
        srcs.push(PhiSrc::Direct(format!(
            "model.layers.{}.post_attention_layernorm.weight",
            layer
        )));

        let gu = format!("model.layers.{}.mlp.gate_up_proj.weight", layer);
        srcs.push(PhiSrc::Slice {
            fused: gu.clone(),
            offset: 0,
            len: gate_bytes,
        });
        srcs.push(PhiSrc::Slice {
            fused: gu,
            offset: gate_bytes,
            len: gate_bytes,
        });

        srcs.push(PhiSrc::Direct(format!(
            "model.layers.{}.mlp.down_proj.weight",
            layer
        )));
    }

    srcs.push(PhiSrc::Direct("model.norm.weight".to_string()));
    srcs.push(PhiSrc::Direct("lm_head.weight".to_string()));
    srcs
}

/// One source descriptor in the LLaMA **fused-QKV** weight-concat plan
/// (`RULLUR_FUSED_QKV=1`).
///
/// The inverse of Phi-3's split: LLaMA ships **separate** q/k/v (and gate/up)
/// on disk, but a fused graph allocates ONE `qkv_weight` and/or ONE
/// `gate_up_weight` slot per layer, so the loader must **concatenate** the
/// on-disk tensors into each fused slot. `Direct` names a tensor loaded
/// verbatim (attn_norm, o_proj, norms, embed, lm_head, and any non-fused
/// proj). `QkvConcat` names the three on-disk q/k/v tensors to concatenate
/// row-wise into the fused `qkv_weight` `[q_dim+k_dim+v_dim, hidden]`.
/// `GateUpConcat` names the two on-disk gate/up tensors to concatenate row-wise
/// into the fused `gate_up_weight` `[2*intermediate, hidden]` (gate rows then
/// up rows). Both are row-stacks — valid because all source tensors are
/// `[out_i, hidden]` row-major sharing the `hidden` in-dim, so stacking along
/// dim 0 is pure byte concatenation.
#[derive(Clone, Debug, PartialEq, Eq)]
enum LlamaFusedSrc {
    Direct(String),
    QkvConcat { q: String, k: String, v: String },
    GateUpConcat { gate: String, up: String },
}

/// Build the per-graph-tensor-ID source descriptor list for the LLaMA
/// fused path, in the exact order `LlamaModel::get_weight_tensor_ids`
/// returns: `[embed, (attn_norm, qkv|q,k,v, o, mlp_norm, gate_up|gate,up,
/// down)×L, final_norm, lm_head?]`. Per-layer count is 9 minus (2 if
/// `fused_qkv`) minus (1 if `fused_mlp`) — so 9 / 7 / 8 / 6 across the four
/// flag combinations.
///
/// Pure function of `metadata` + the two flags — extracted so the layout is
/// unit-testable without a session/backend (mirrors `phi_weight_srcs`). The
/// element size is `PHI_ELEM_BYTES` (4, F32) — the same `convert_to_f32`-forced
/// F32 landmine applies; see `PHI_ELEM_BYTES`. Respects `tie_word_embeddings`
/// (no `lm_head` slot when tied, e.g. TinyLlama).
fn llama_fused_srcs(
    metadata: &ModelMetadata,
    fused_qkv: bool,
    fused_mlp: bool,
) -> Vec<LlamaFusedSrc> {
    let per_layer = 9 - (if fused_qkv { 2 } else { 0 }) - (if fused_mlp { 1 } else { 0 });
    let mut srcs: Vec<LlamaFusedSrc> = Vec::with_capacity(2 + metadata.num_layers * per_layer);
    srcs.push(LlamaFusedSrc::Direct(
        "model.embed_tokens.weight".to_string(),
    ));

    for layer in 0..metadata.num_layers {
        srcs.push(LlamaFusedSrc::Direct(format!(
            "model.layers.{}.input_layernorm.weight",
            layer
        )));
        if fused_qkv {
            // Concatenate the three separate on-disk QKV weights into the fused
            // qkv_weight slot (row-stack: Q rows, then K rows, then V rows).
            srcs.push(LlamaFusedSrc::QkvConcat {
                q: format!("model.layers.{}.self_attn.q_proj.weight", layer),
                k: format!("model.layers.{}.self_attn.k_proj.weight", layer),
                v: format!("model.layers.{}.self_attn.v_proj.weight", layer),
            });
        } else {
            srcs.push(LlamaFusedSrc::Direct(format!(
                "model.layers.{}.self_attn.q_proj.weight",
                layer
            )));
            srcs.push(LlamaFusedSrc::Direct(format!(
                "model.layers.{}.self_attn.k_proj.weight",
                layer
            )));
            srcs.push(LlamaFusedSrc::Direct(format!(
                "model.layers.{}.self_attn.v_proj.weight",
                layer
            )));
        }
        srcs.push(LlamaFusedSrc::Direct(format!(
            "model.layers.{}.self_attn.o_proj.weight",
            layer
        )));
        srcs.push(LlamaFusedSrc::Direct(format!(
            "model.layers.{}.post_attention_layernorm.weight",
            layer
        )));
        if fused_mlp {
            // Concatenate the two separate on-disk MLP weights into the fused
            // gate_up_weight slot (row-stack: gate rows, then up rows).
            srcs.push(LlamaFusedSrc::GateUpConcat {
                gate: format!("model.layers.{}.mlp.gate_proj.weight", layer),
                up: format!("model.layers.{}.mlp.up_proj.weight", layer),
            });
        } else {
            srcs.push(LlamaFusedSrc::Direct(format!(
                "model.layers.{}.mlp.gate_proj.weight",
                layer
            )));
            srcs.push(LlamaFusedSrc::Direct(format!(
                "model.layers.{}.mlp.up_proj.weight",
                layer
            )));
        }
        srcs.push(LlamaFusedSrc::Direct(format!(
            "model.layers.{}.mlp.down_proj.weight",
            layer
        )));
    }

    srcs.push(LlamaFusedSrc::Direct("model.norm.weight".to_string()));
    if !metadata.tie_word_embeddings {
        srcs.push(LlamaFusedSrc::Direct("lm_head.weight".to_string()));
    }
    srcs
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
        let mut metadata = self.config.get_metadata()?;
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
        Self::probe_attention_bias(&mut metadata, &model_weights);

        // Step 3: Create backend
        let backend_type = self.config.parse_backend();
        tracing::info!("Initializing backend: {:?}", backend_type);
        let backend = self.create_backend(backend_type)?;

        // Step 3b: Initialize GPU KV cache if backend supports it.
        //
        // v1 GPU KV cache is single-active-request only (see SWIMLANE_CUDA_RUNTIME);
        // continuous batching with the GPU cache is intentionally out of v1 scope.
        // We honor the configured `max_batch_size` but clamp to `gpu_max_batch`
        // (default 1, identical to HEAD) with a warning so misconfigured
        // deployments fail loud rather than silently behind a fallback. Step 3 of
        // D011 raises the default once the per-batch decode kernels land.
        let configured_batch = self.config.runtime.max_batch_size.max(1);
        let gpu_max_batch = self.config.runtime.gpu_max_batch.max(1);
        let kv_batch = configured_batch.min(gpu_max_batch);
        if kv_batch < configured_batch {
            tracing::warn!(
                configured = configured_batch,
                gpu_max_batch,
                effective = kv_batch,
                "max_batch_size exceeds gpu_max_batch (GPU KV cache slot budget); clamping"
            );
        }
        // KV cache dtype defaults to BF16 on Ada+ (sm_80+) for the
        // memory-bandwidth halving win — see
        // `docs/findings/KV_CACHE_AND_GRAPH_CAPTURE.md`. F32 elsewhere
        // because lower compute caps don't ship the bf16 attention path.
        let kv_dtype = crate::engine::construction::choose_kv_cache_dtype(backend.as_ref());
        backend
            .init_kv_cache(
                metadata.num_layers,
                kv_batch,
                self.config.runtime.max_seq_len,
                metadata.num_kv_heads,
                metadata.hidden_size / metadata.num_heads,
                kv_dtype,
            )
            .map_err(|e| ApiError::Internal(format!("Failed to initialize KV cache: {}", e)))?;
        tracing::info!(batch = kv_batch, dtype = ?kv_dtype, "KV cache initialized");

        // Step 4: Build compute graph
        // build_graph_for_metadata dispatches on metadata.architecture across
        // llama/phi/gemma/qwen/mistral/etc, while the older self.build_graph
        // hardcoded Llama and errored with "Currently only LLaMA architecture
        // is supported" for everything else. Use the dispatcher so phi-3,
        // gemma-2, qwen2.5 etc. all work from the [model] config-file path.
        tracing::info!("Building compute graph...");
        let (graph, weight_tensor_ids) = Self::build_graph_for_metadata(&metadata, gpu_max_batch)?;
        tracing::info!(
            "Built graph with {} ops, {} tensors",
            graph.ops.len(),
            graph.tensor_shapes.len()
        );

        // Step 5: Create inference session
        tracing::info!("Creating inference session...");
        let session = Arc::new(
            InferenceSession::new(backend, graph)
                .map_err(|e| ApiError::Internal(format!("Failed to create session: {}", e)))?,
        );

        // Step 6: Load weights into session.
        // load_weights_for_metadata dispatches per-architecture (llama, phi,
        // gemma, qwen, mistral, ...) the same way build_graph_for_metadata does.
        tracing::info!("Loading weights into session...");
        Self::load_weights_for_metadata(&session, &model_weights, &weight_tensor_ids, &metadata)?;

        // Step 6b: Load draft model for speculative decoding (optional)
        let draft_session = if let Some(ref draft_path) = self.config.draft_model {
            tracing::info!("Loading draft model from: {}", draft_path);
            match Self::load_draft_session(draft_path, backend_type).await {
                Ok(ds) => {
                    tracing::info!("✓ Draft model loaded for speculative decoding");
                    Some(ds)
                }
                Err(e) => {
                    tracing::warn!(
                        "Failed to load draft model: {}. Continuing without speculative decoding.",
                        e
                    );
                    None
                }
            }
        } else {
            None
        };

        // Step 7: Determine inference dtype from detected quantization
        let quant = self.detect_quantization();
        let dtype = quantization_to_dtype(&quant);
        if quant != QuantizationFormat::None {
            tracing::info!("Using dtype {:?} for {:?} quantization", dtype, quant);
        }

        // Step 8: Create inference engine with session
        tracing::info!("Creating inference engine...");
        let engine = InferenceEngine::with_draft_session(
            self.config.model.name.clone(),
            &self.config.tokenizer.path,
            session,
            draft_session,
            self.config.runtime.max_seq_len,
            self.config.runtime.max_batch_size,
            self.config.runtime.gpu_max_batch,
            metadata.eos_token_id,
            dtype,
        )?;

        tracing::info!("✓ Model loaded successfully!");
        Ok(engine)
    }

    /// Load a draft model from a directory and return its inference session.
    ///
    /// The draft model should be in HuggingFace format (config.json + safetensors).
    async fn load_draft_session(
        draft_path: &str,
        backend_type: BackendSelection,
    ) -> ApiResult<Arc<InferenceSession>> {
        let dir = PathBuf::from(draft_path);
        if !dir.is_dir() {
            return Err(ApiError::Internal(format!(
                "Draft model path is not a directory: {}",
                draft_path
            )));
        }

        let config_path = dir.join("config.json");
        if !config_path.exists() {
            return Err(ApiError::Internal(format!(
                "Draft model config.json not found in {:?}",
                dir
            )));
        }

        let config_content = fs::read_to_string(&config_path)
            .map_err(|e| ApiError::Internal(format!("Failed to read draft config.json: {}", e)))?;

        let config_value: serde_json::Value = serde_json::from_str(&config_content)
            .map_err(|e| ApiError::Internal(format!("Failed to parse draft config.json: {}", e)))?;

        let metadata = ModelMetadata::from_hf_config(&config_value).map_err(|e| {
            ApiError::Internal(format!("Failed to parse draft model config: {}", e))
        })?;
        let mut metadata = metadata;

        tracing::info!(
            "Draft model: {:?} architecture, {} layers, {} hidden size",
            metadata.architecture,
            metadata.num_layers,
            metadata.hidden_size
        );

        let weights = ModelWeights::from_safetensors_dir(&dir, metadata.clone()).map_err(|e| {
            ApiError::Internal(format!("Failed to load draft model weights: {}", e))
        })?;
        Self::probe_attention_bias(&mut metadata, &weights);

        let backend = create_backend_from_type(backend_type)?;
        let (graph, weight_tensor_ids) = Self::build_graph_for_metadata(&metadata, 1)?;

        let session =
            Arc::new(InferenceSession::new(backend, graph).map_err(|e| {
                ApiError::Internal(format!("Failed to create draft session: {}", e))
            })?);

        Self::load_weights_for_metadata(&session, &weights, &weight_tensor_ids, &metadata)?;

        Ok(session)
    }

    /// Detect quantization format from model path and config
    fn detect_quantization(&self) -> QuantizationFormat {
        // If explicitly set in config, use it
        if self.config.weights.quantization != QuantizationFormat::None {
            return self.config.weights.quantization.clone();
        }

        // Auto-detect from path
        detect_quantization_from_path(&self.config.weights.path)
    }

    /// Load model weights from disk
    fn load_weights(&self, metadata: &ModelMetadata) -> ApiResult<ModelWeights> {
        let path = &self.config.weights.path;
        let quant = self.detect_quantization();

        if quant != QuantizationFormat::None {
            tracing::info!("Detected quantization format: {:?}", quant);
        }

        match self.config.weights.format.as_str() {
            "safetensors" => {
                // Sharded HF layout (e.g. Phi-3, gemma-2b) ships
                // `model-XXXX-of-YYYY.safetensors` shards alongside a
                // `model.safetensors.index.json`. The single-file loader only
                // reads one shard; when an index is present next to `path` (path
                // is a shard file, or a directory holding the shards), dispatch to
                // the directory loader that follows the index across all shards.
                // Single-file models (e.g. TinyLlama) have no index and keep the
                // single-file path unchanged.
                let p = std::path::Path::new(path);
                let sharded_dir: Option<&std::path::Path> =
                    if p.is_dir() && p.join("model.safetensors.index.json").exists() {
                        Some(p)
                    } else {
                        p.parent()
                            .filter(|d| d.join("model.safetensors.index.json").exists())
                    };
                let result = match sharded_dir {
                    Some(dir) => ModelWeights::from_safetensors_dir(dir, metadata.clone()),
                    None => ModelWeights::from_safetensors(path, metadata.clone()),
                };
                result.map_err(|e| ApiError::Internal(format!("Failed to load SafeTensors: {}", e)))
            }
            "rullur" => ModelWeights::from_rullur(path, metadata.clone())
                .map_err(|e| ApiError::Internal(format!("Failed to load Rullur: {}", e))),
            "rullur_mmap" => ModelWeights::from_rullur_mmap(path, metadata.clone())
                .map_err(|e| ApiError::Internal(format!("Failed to load Rullur (mmap): {}", e))),
            _ => Err(ApiError::Internal(format!(
                "Unknown weight format: {}",
                self.config.weights.format
            ))),
        }
    }

    /// Create backend based on configuration
    fn create_backend(&self, backend_type: BackendSelection) -> ApiResult<Arc<dyn Backend>> {
        create_backend_from_type(backend_type)
    }

    /// Build compute graph for the model — DEPRECATED, kept for reference.
    /// Replaced by Self::build_graph_for_metadata which dispatches across
    /// architectures (llama/phi/gemma/qwen/mistral/...). This method only
    /// builds the llama graph and errored with "Currently only LLaMA
    /// architecture is supported" for everything else.
    #[allow(dead_code)]
    fn build_graph(&self, metadata: &ModelMetadata) -> ApiResult<(ComputeGraph, Vec<TensorId>)> {
        // Currently only supports LLaMA architecture
        if metadata.architecture != ModelArchitecture::Llama {
            return Err(ApiError::Internal(format!(
                "Currently only LLaMA architecture is supported, got {:?}",
                metadata.architecture
            )))?;
        }

        let mut builder = GraphBuilder::new();
        // Thread the runtime `gpu_max_batch` (TOML `RuntimeConfig`) into the
        // decomposer so the 4D paged-KV pool is sized from the SAME source the
        // scheduler clamps to (`min(max_batch_size, gpu_max_batch) <=
        // gpu_max_batch <= pool`). Only consulted when `RULLUR_PAGED_KV=1`;
        // for the default-OFF path `allocate_paged_state` is never called, so
        // `max_batch` is irrelevant and the graph is byte-identical to HEAD.
        let llama_model =
            LlamaModel::with_max_batch(metadata.clone(), self.config.runtime.gpu_max_batch.max(1));

        // Allocate weight tensors
        let weight_ids = llama_model.allocate_weights(&mut builder);

        // Create input tensor for token IDs [1, 1] for decode
        // Token IDs use U32 for proper integer semantics
        let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
        let input_token = builder.alloc_tensor(input_shape.clone());
        let position_ids = builder.alloc_tensor(input_shape);

        // Decompose the model to build the full graph
        let logits = llama_model
            .decompose_model(&mut builder, input_token, position_ids, &weight_ids, 1, 1)
            .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;

        // Mark both token_ids and position_ids as graph inputs
        builder.mark_inputs(vec![input_token, position_ids]);
        builder.mark_outputs(vec![logits]);

        // Get all weight tensor IDs in the correct order
        let weight_tensor_ids = llama_model.get_weight_tensor_ids(&weight_ids);

        // Build the graph
        let graph = builder
            .build()
            .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;

        Ok((graph, weight_tensor_ids))
    }

    /// Load a model from a HuggingFace model directory
    ///
    /// The directory should contain:
    /// - `config.json` - Model configuration
    /// - `tokenizer.json` - Tokenizer configuration  
    /// - `model.safetensors` (single file) or sharded safetensors
    ///
    /// This method auto-detects the model architecture from config.json
    /// and builds the appropriate compute graph.
    pub async fn from_hf_directory(
        dir: impl AsRef<Path>,
        backend_type: BackendSelection,
        max_seq_len: Option<usize>,
        draft_model_path: Option<&str>,
    ) -> ApiResult<InferenceEngine> {
        let dir = dir.as_ref();

        // Validate the directory path
        validate_path(&dir.to_string_lossy(), None)?;

        // Step 1: Read and parse config.json
        let config_path = dir.join("config.json");
        if !config_path.exists() {
            return Err(ApiError::Internal(format!(
                "config.json not found in {:?}",
                dir
            )));
        }

        let config_content = fs::read_to_string(&config_path)
            .map_err(|e| ApiError::Internal(format!("Failed to read config.json: {}", e)))?;

        let config_value: serde_json::Value = serde_json::from_str(&config_content)
            .map_err(|e| ApiError::Internal(format!("Failed to parse config.json: {}", e)))?;

        let metadata = ModelMetadata::from_hf_config(&config_value)
            .map_err(|e| ApiError::Internal(format!("Failed to parse model config: {}", e)))?;
        let mut metadata = metadata;

        tracing::info!(
            "Detected model: {:?} architecture, {} layers, {} hidden size, {} heads",
            metadata.architecture,
            metadata.num_layers,
            metadata.hidden_size,
            metadata.num_heads
        );

        let effective_max_seq_len = max_seq_len.unwrap_or(metadata.max_seq_len);

        // Step 2: Verify tokenizer.json exists
        let tokenizer_path = dir.join("tokenizer.json");
        if !tokenizer_path.exists() {
            return Err(ApiError::Internal(format!(
                "tokenizer.json not found in {:?}",
                dir
            )));
        }

        // Step 3: Load weights from safetensors
        let weights = ModelWeights::from_safetensors_dir(dir, metadata.clone())
            .map_err(|e| ApiError::Internal(format!("Failed to load model weights: {}", e)))?;

        tracing::info!("Loaded {} weight tensors", weights.len());
        Self::probe_attention_bias(&mut metadata, &weights);

        // Step 4: Create backend
        let backend = create_backend_from_type(backend_type)?;
        tracing::info!("Initialized backend: {:?}", backend_type);

        // Step 5: Build compute graph
        tracing::info!("Building compute graph for {:?}...", metadata.architecture);
        let (graph, weight_tensor_ids) = Self::build_graph_for_metadata(&metadata, 1)?;
        tracing::info!(
            "Built graph with {} ops, {} tensors",
            graph.ops.len(),
            graph.tensor_shapes.len()
        );

        // Step 6: Create inference session
        tracing::info!("Creating inference session...");
        let session = Arc::new(
            InferenceSession::new(backend, graph)
                .map_err(|e| ApiError::Internal(format!("Failed to create session: {}", e)))?,
        );

        // Step 7: Load weights into session
        tracing::info!("Loading weights into session...");
        Self::load_weights_for_metadata(&session, &weights, &weight_tensor_ids, &metadata)?;

        // Step 7b: Load draft model for speculative decoding (optional)
        let draft_session = if let Some(draft_path) = draft_model_path {
            match Self::load_draft_session(draft_path, backend_type).await {
                Ok(ds) => {
                    tracing::info!("✓ Draft model loaded for speculative decoding");
                    Some(ds)
                }
                Err(e) => {
                    tracing::warn!(
                        "Failed to load draft model: {}. Continuing without speculative decoding.",
                        e
                    );
                    None
                }
            }
        } else {
            None
        };

        // Step 8: Create inference engine
        tracing::info!("Creating inference engine...");
        let model_name = config_value
            .get("model_type")
            .and_then(|v| v.as_str())
            .unwrap_or("unknown")
            .to_string();

        // Detect quantization and map to dtype
        let dir_str = dir.to_string_lossy().to_string();
        let quant = detect_quantization_from_path(&dir_str);
        let dtype = quantization_to_dtype(&quant);
        if quant != QuantizationFormat::None {
            tracing::info!("Using dtype {:?} for {:?} quantization", dtype, quant);
        }

        let engine = InferenceEngine::with_draft_session(
            model_name,
            tokenizer_path
                .to_str()
                .ok_or_else(|| ApiError::Internal("Invalid tokenizer path".to_string()))?,
            session,
            draft_session,
            effective_max_seq_len,
            // HF-directory load path: no runtime config available, default
            // to batch=1 (matches the v1 GPU KV cache cap).
            1,
            // Likewise, gpu_max_batch=1 (single GPU KV slot, identical to HEAD).
            1,
            metadata.eos_token_id,
            dtype,
        )?;

        tracing::info!("Model loaded successfully from HuggingFace directory!");
        Ok(engine)
    }

    /// Build compute graph for a given ModelMetadata
    fn build_graph_for_metadata(
        metadata: &ModelMetadata,
        gpu_max_batch: usize,
    ) -> ApiResult<(ComputeGraph, Vec<TensorId>)> {
        match metadata.architecture {
            ModelArchitecture::Llama
            | ModelArchitecture::Llama3
            | ModelArchitecture::CodeLlama
            | ModelArchitecture::Yi => {
                let mut builder = GraphBuilder::new();
                // Thread the runtime `gpu_max_batch` into the decomposer so the
                // paged state (4D K/V cache pool, `block_tables`, `seq_lens`,
                // `num_blocks`) is sized for the actual decode batch budget, not
                // the default `max_batch=1`. Only the LLaMA-family branch emits a
                // paged path today; the field is inert (`PagedState` is not built)
                // when `RULLUR_PAGED_KV` is off, so the default path stays
                // byte-identical. See `docs/findings/PAGED_KV_EXECUTION_DISCONNECT.md`.
                let llama_model = LlamaModel::with_max_batch(metadata.clone(), gpu_max_batch.max(1));
                let weight_ids = llama_model.allocate_weights(&mut builder);

                // Create input tensors: token_ids and position_ids [1, 1] for decode
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape.clone());
                let position_ids = builder.alloc_tensor(input_shape);

                // Decompose model with both inputs
                let logits = llama_model
                    .decompose_model(&mut builder, input_token, position_ids, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;

                // Mark graph inputs: [input_token, position_ids, <paged state>].
                // When `RULLUR_PAGED_KV=1`, the paged state (block_tables,
                // seq_lens, k_cache_4d, v_cache_4d) is appended at indices 2..6
                // — fixing the `set_input` indices consumed by
                // `SessionBackedModel::forward`. The paged tensors are graph
                // inputs but NOT weights (`get_weight_tensor_ids` excludes
                // them); `allocate_buffers` allocates persistent device buffers
                // for them and the scatter kernel writes K/V in place.
                let mut graph_inputs = vec![input_token, position_ids];
                graph_inputs.extend(llama_model.paged_state_inputs(&weight_ids));
                builder.mark_inputs(graph_inputs);
                builder.mark_outputs(vec![logits]);

                let weight_tensor_ids = llama_model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;

                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Mistral => {
                let mut builder = GraphBuilder::new();
                let model = MistralModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Qwen => {
                let mut builder = GraphBuilder::new();
                let model = QwenModel::new(metadata.clone(), metadata.has_attention_bias);
                let weight_ids = model.allocate_weights(&mut builder, metadata.tie_word_embeddings);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Gemma => {
                let mut builder = GraphBuilder::new();
                let model = GemmaModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder, metadata.tie_word_embeddings);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Phi => {
                let mut builder = GraphBuilder::new();
                let model = PhiModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Qwen25 => {
                let mut builder = GraphBuilder::new();
                let model = Qwen25Model::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Llama4 => {
                let mut builder = GraphBuilder::new();
                let model = Llama4Model::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Phi4 => {
                let mut builder = GraphBuilder::new();
                let model = Phi4Model::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Gemma2 => {
                let mut builder = GraphBuilder::new();
                let model = Gemma2Model::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Mixtral => {
                let mut builder = GraphBuilder::new();
                let model = MixtralModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::DeepSeekV2 | ModelArchitecture::DeepSeekV3 => {
                let mut builder = GraphBuilder::new();
                let model = DeepSeekModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Falcon => {
                let mut builder = GraphBuilder::new();
                let new_decoder_arch = metadata.num_layers >= 60; // Falcon-40B/180B
                let model = FalconModel::new(metadata.clone(), new_decoder_arch);
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Bloom => {
                let mut builder = GraphBuilder::new();
                let model = BloomModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::GptNeoX => {
                let mut builder = GraphBuilder::new();
                let model = GptNeoXModel::new(metadata.clone(), 0.25);
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::E5Mistral => {
                let mut builder = GraphBuilder::new();
                let model = E5MistralModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let embeddings = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![embeddings]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::GteQwen => {
                let mut builder = GraphBuilder::new();
                let model = GteQwenModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let embeddings = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![embeddings]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::CommandR => {
                let mut builder = GraphBuilder::new();
                let model = CommandRModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::StableLM => {
                let mut builder = GraphBuilder::new();
                let model = StableLMModel::new(metadata.clone(), 0.25);
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Dbrx => {
                let mut builder = GraphBuilder::new();
                let model = DbrxModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Bge => {
                let mut builder = GraphBuilder::new();
                let model = BgeModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let embeddings = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![embeddings]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Mamba => {
                let mut builder = GraphBuilder::new();
                let model = MambaModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Mamba2 => {
                let mut builder = GraphBuilder::new();
                let model = Mamba2Model::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::InternLM => {
                let mut builder = GraphBuilder::new();
                let model = InternLMModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::ChatGLM => {
                let mut builder = GraphBuilder::new();
                let model = ChatGLMModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Aquila => {
                let mut builder = GraphBuilder::new();
                let model = AquilaModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Baichuan => {
                let mut builder = GraphBuilder::new();
                let use_alibi = metadata.uses_alibi();
                let model = BaichuanModel::new(metadata.clone(), use_alibi);
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::GptJ => {
                let mut builder = GraphBuilder::new();
                let model = GptJModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Mpt => {
                let mut builder = GraphBuilder::new();
                let model = MptModel::new(metadata.clone(), metadata.tie_word_embeddings);
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::StarCoder => {
                let mut builder = GraphBuilder::new();
                let model = StarCoderModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Granite => {
                let mut builder = GraphBuilder::new();
                let model = GraniteModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Whisper => {
                let mut builder = GraphBuilder::new();
                let model = WhisperModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            // Vision models: delegate to text backbone for now.
            // Full multimodal pipeline (image encoder + projector + LLM) requires additional API support.
            ModelArchitecture::Llava => {
                tracing::warn!("Vision model LLaVA detected. Using LLaMA text backbone for graph build. Full multimodal pipeline not yet implemented.");
                let mut builder = GraphBuilder::new();
                let llama_model = LlamaModel::new(metadata.clone());
                let weight_ids = llama_model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape.clone());
                let position_ids = builder.alloc_tensor(input_shape);
                let logits = llama_model
                    .decompose_model(&mut builder, input_token, position_ids, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token, position_ids]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = llama_model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Qwen2VL => {
                tracing::warn!("Vision model Qwen2-VL detected. Using Qwen text backbone for graph build. Full multimodal pipeline not yet implemented.");
                let mut builder = GraphBuilder::new();
                let model = QwenModel::new(metadata.clone(), false);
                let weight_ids = model.allocate_weights(&mut builder, metadata.tie_word_embeddings);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::InternVL => {
                tracing::warn!("Vision model InternVL detected. Using InternLM text backbone for graph build. Full multimodal pipeline not yet implemented.");
                let mut builder = GraphBuilder::new();
                let model = InternLMModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            ModelArchitecture::Phi3Vision => {
                tracing::warn!("Vision model Phi-3-Vision detected. Using Phi text backbone for graph build. Full multimodal pipeline not yet implemented.");
                let mut builder = GraphBuilder::new();
                let model = PhiModel::new(metadata.clone());
                let weight_ids = model.allocate_weights(&mut builder);
                let input_shape = TensorShape::new(vec![1, 1], DataType::U32);
                let input_token = builder.alloc_tensor(input_shape);
                let logits = model
                    .decompose_model(&mut builder, input_token, &weight_ids, 1, 1)
                    .map_err(|e| ApiError::Internal(format!("Failed to build graph: {}", e)))?;
                builder.mark_inputs(vec![input_token]);
                builder.mark_outputs(vec![logits]);
                let weight_tensor_ids = model.get_weight_tensor_ids(&weight_ids);
                let graph = builder
                    .build()
                    .map_err(|e| ApiError::Internal(format!("Failed to finalize graph: {}", e)))?;
                Ok((graph, weight_tensor_ids))
            }
            other => Err(ApiError::Internal(format!(
                "Graph building not yet implemented for architecture {:?}. \
                 Currently supported: Llama, Llama3, Llama4, CodeLlama, Yi, Mistral, Qwen, Qwen25, Gemma, Gemma2, Phi, Phi4, Mixtral, DeepSeekV2/V3, E5Mistral, GteQwen, Falcon, Bloom, GptNeoX, CommandR, StableLM, Dbrx, Bge, Mamba, Mamba2, InternLM, ChatGLM, Aquila, Baichuan, GptJ, Mpt, StarCoder, Granite, Whisper, Llava, Qwen2VL, InternVL, Phi3Vision",
                other
            ))),
        }
    }

    /// Load weights into session based on model architecture
    /// Bridge between Phi-3's on-disk fused-projection layout and the
    /// rullur graph's split-projection topology.
    ///
    /// HF Phi-3 ships `model.layers.{i}.self_attn.qkv_proj.weight` and
    /// `model.layers.{i}.mlp.gate_up_proj.weight` as contiguous fused
    /// tensors; the graph allocates separate q/k/v and gate/up slots.
    /// This loader walks the 291-entry tensor-ID list in graph order
    /// and resolves each entry to a byte slice — direct lookup for the
    /// already-separate tensors, sub-slice into the fused buffer for
    /// the rest.
    fn load_phi_weights(
        session: &InferenceSession,
        model_weights: &ModelWeights,
        weight_tensor_ids: &[TensorId],
        metadata: &ModelMetadata,
    ) -> ApiResult<()> {
        // Build the per-graph-tensor-ID source descriptors in graph order.
        // The byte arithmetic (4-byte F32 elements) lives in `phi_weight_srcs`
        // so it is unit-testable without a session/backend — see
        // `test_phi_weight_srcs` and the `PHI_ELEM_BYTES` landmine note.
        let srcs = phi_weight_srcs(metadata);

        if weight_tensor_ids.len() != srcs.len() {
            let head_dim = metadata.hidden_size / metadata.num_heads;
            let kv_hidden = metadata.num_kv_heads * head_dim;
            return Err(ApiError::Internal(format!(
                "Phi weight loader: graph has {} tensor IDs but split layout \
                 expected {} (hidden={}, kv_hidden={}, intermediate={}, layers={})",
                weight_tensor_ids.len(),
                srcs.len(),
                metadata.hidden_size,
                kv_hidden,
                metadata.intermediate_size,
                metadata.num_layers,
            )));
        }

        tracing::info!(
            "Loading {} Phi-3 weight tensors ({} from disk, splitting fused QKV + gate_up)...",
            srcs.len(),
            srcs.len().saturating_sub(2 * metadata.num_layers) // each layer contributes 2 splits (3+2 splits from 2 fused tensors)
        );

        let graph = session.graph();
        let mut loaded = 0;
        let mut missing: Vec<String> = Vec::new();

        for (tensor_id, src) in weight_tensor_ids.iter().zip(srcs.iter()) {
            let (label, bytes): (&str, &[u8]) = match src {
                PhiSrc::Direct(name) => match model_weights.get(name) {
                    Some(b) => (name.as_str(), b),
                    None => {
                        missing.push(name.clone());
                        continue;
                    }
                },
                PhiSrc::Slice { fused, offset, len } => match model_weights.get(fused) {
                    Some(buf) => {
                        let end = offset.checked_add(*len).ok_or_else(|| {
                            ApiError::Internal(format!(
                                "Phi split overflow on '{}': offset={} len={}",
                                fused, offset, len
                            ))
                        })?;
                        if end > buf.len() {
                            return Err(ApiError::Internal(format!(
                                "Phi split out of range on '{}': need bytes \
                                 [{}..{}) but tensor is {} bytes — check \
                                 hidden/kv_hidden/intermediate vs fused shape",
                                fused,
                                offset,
                                end,
                                buf.len()
                            )));
                        }
                        (fused.as_str(), &buf[*offset..end])
                    }
                    None => {
                        missing.push(fused.clone());
                        continue;
                    }
                },
            };

            if let Some(expected_shape) = graph.tensor_shapes.get(tensor_id) {
                let expected_bytes = expected_shape.size_bytes();
                if bytes.len() != expected_bytes {
                    return Err(ApiError::Internal(format!(
                        "Phi weight shape mismatch for '{}' (slot {:?}): expected {} bytes ({:?}), got {} bytes",
                        label, tensor_id, expected_bytes, expected_shape, bytes.len()
                    )));
                }
            }

            session.set_tensor_data(*tensor_id, bytes).map_err(|e| {
                ApiError::Internal(format!(
                    "Phi: failed to set tensor data for '{}': {}",
                    label, e
                ))
            })?;
            loaded += 1;

            if loaded % 50 == 0 {
                tracing::debug!("Loaded {}/{} Phi weights", loaded, srcs.len());
            }
        }

        if !missing.is_empty() {
            tracing::warn!(
                "Phi: missing {} weights: {:?}",
                missing.len(),
                &missing[..missing.len().min(5)]
            );
            return Err(ApiError::Internal(format!(
                "Phi: missing {} required weights from model file",
                missing.len()
            )));
        }

        tracing::info!("Successfully loaded all {} Phi-3 weights", loaded);
        Ok(())
    }

    /// Load LLaMA-family weights into the **fused** graph (`RULLUR_FUSED_QKV=1`
    /// and/or `RULLUR_FUSED_MLP=1`; #18 + follow-on).
    ///
    /// The fused graph allocates ONE `qkv_weight` slot per layer (row-stack of
    /// q/k/v) when `RULLUR_FUSED_QKV=1`, and/or ONE `gate_up_weight` slot per
    /// layer (row-stack of gate then up) when `RULLUR_FUSED_MLP=1`, instead of
    /// the separate q/k/v and gate/up slots, so the generic 1:1 name↔tensor-ID
    /// zip in `load_weights_for_metadata` does not apply. This loader walks
    /// `llama_fused_srcs` (which matches `get_weight_tensor_ids` fused order
    /// exactly) and, for each `QkvConcat` slot, concatenates the three on-disk
    /// `q_proj`/`k_proj`/`v_proj` `[out_i, hidden]` F32 buffers into one
    /// `[q_dim+k_dim+v_dim, hidden]` buffer; for each `GateUpConcat` slot, it
    /// concatenates the two on-disk `gate_proj`/`up_proj` buffers into one
    /// `[2*intermediate, hidden]` buffer (pure byte concatenation — all sources
    /// share the `hidden` in-dim, so stacking rows is contiguous). `Direct`
    /// slots fill verbatim. The two flags are independent (four combinations).
    fn load_llama_fused_weights(
        session: &InferenceSession,
        model_weights: &ModelWeights,
        weight_tensor_ids: &[TensorId],
        metadata: &ModelMetadata,
    ) -> ApiResult<()> {
        use rullur_decomposer::llama_model::{fused_mlp_enabled, fused_qkv_enabled};

        let fused_qkv = fused_qkv_enabled();
        let fused_mlp = fused_mlp_enabled();
        let srcs = llama_fused_srcs(metadata, fused_qkv, fused_mlp);

        if weight_tensor_ids.len() != srcs.len() {
            let head_dim = metadata.hidden_size / metadata.num_heads;
            let kv_hidden = metadata.num_kv_heads * head_dim;
            return Err(ApiError::Internal(format!(
                "LLaMA fused loader: graph has {} tensor IDs but fused layout \
                 expected {} (hidden={}, kv_hidden={}, layers={}, tied={}, \
                 fused_qkv={}, fused_mlp={}) — are RULLUR_FUSED_QKV / \
                 RULLUR_FUSED_MLP set consistently at graph-build and load time?",
                weight_tensor_ids.len(),
                srcs.len(),
                metadata.hidden_size,
                kv_hidden,
                metadata.num_layers,
                metadata.tie_word_embeddings,
                fused_qkv,
                fused_mlp,
            )));
        }

        tracing::info!(
            "Loading {} LLaMA-fused weight tensors (fused_qkv={}, fused_mlp={}; \
             concatenating q/k/v and/or gate/up into fused slots)...",
            srcs.len(),
            fused_qkv,
            fused_mlp,
        );

        let graph = session.graph();
        let mut loaded = 0;
        let mut missing: Vec<String> = Vec::new();

        for (tensor_id, src) in weight_tensor_ids.iter().zip(srcs.iter()) {
            let bytes: Vec<u8> = match src {
                LlamaFusedSrc::Direct(name) => match model_weights.get(name) {
                    Some(b) => b.to_vec(),
                    None => {
                        missing.push(name.clone());
                        continue;
                    }
                },
                LlamaFusedSrc::QkvConcat { q, k, v } => {
                    let (qkqb, kb, vb) = match (
                        model_weights.get(q),
                        model_weights.get(k),
                        model_weights.get(v),
                    ) {
                        (Some(qb), Some(kb), Some(vb)) => (qb, kb, vb),
                        _ => {
                            for n in [q, k, v] {
                                if model_weights.get(n).is_none() {
                                    missing.push(n.clone());
                                }
                            }
                            continue;
                        }
                    };
                    // Row-stack: Q rows, then K rows, then V rows. Each is
                    // `[out_i, hidden]` row-major sharing the `hidden` in-dim,
                    // so concatenating the byte slices stacks rows contiguously
                    // (no rearrangement). The fused GEMM (trans_b) then yields
                    // [m, q_dim+k_dim+v_dim] and FusedQKVProj splits it back.
                    let mut fused = Vec::with_capacity(qkqb.len() + kb.len() + vb.len());
                    fused.extend_from_slice(qkqb);
                    fused.extend_from_slice(kb);
                    fused.extend_from_slice(vb);
                    fused
                }
                LlamaFusedSrc::GateUpConcat { gate, up } => {
                    let (gb, ub) = match (model_weights.get(gate), model_weights.get(up)) {
                        (Some(g), Some(u)) => (g, u),
                        _ => {
                            for n in [gate, up] {
                                if model_weights.get(n).is_none() {
                                    missing.push(n.clone());
                                }
                            }
                            continue;
                        }
                    };
                    // Row-stack: gate rows, then up rows. Each is
                    // `[intermediate, hidden]` row-major sharing the `hidden`
                    // in-dim, so concatenating the byte slices stacks rows
                    // contiguously (no rearrangement). The fused GEMM (trans_b)
                    // then yields [m, 2*intermediate] and FusedGateUpProj splits
                    // it back into the two equal-sized halves.
                    let mut fused = Vec::with_capacity(gb.len() + ub.len());
                    fused.extend_from_slice(gb);
                    fused.extend_from_slice(ub);
                    fused
                }
            };

            if let Some(expected_shape) = graph.tensor_shapes.get(tensor_id) {
                let expected_bytes = expected_shape.size_bytes();
                if bytes.len() != expected_bytes {
                    let label = match src {
                        LlamaFusedSrc::Direct(n) => n.as_str(),
                        LlamaFusedSrc::QkvConcat { q, .. } => q.as_str(),
                        LlamaFusedSrc::GateUpConcat { gate, .. } => gate.as_str(),
                    };
                    return Err(ApiError::Internal(format!(
                        "LLaMA fused shape mismatch for '{}' (slot {:?}): \
                         expected {} bytes ({:?}), got {} bytes",
                        label,
                        tensor_id,
                        expected_bytes,
                        expected_shape,
                        bytes.len()
                    )));
                }
            }

            session.set_tensor_data(*tensor_id, &bytes).map_err(|e| {
                let label = match src {
                    LlamaFusedSrc::Direct(n) => n.as_str(),
                    LlamaFusedSrc::QkvConcat { q, .. } => q.as_str(),
                    LlamaFusedSrc::GateUpConcat { gate, .. } => gate.as_str(),
                };
                ApiError::Internal(format!(
                    "LLaMA fused: failed to set tensor data for '{}': {}",
                    label, e
                ))
            })?;
            loaded += 1;

            if loaded % 50 == 0 {
                tracing::debug!("Loaded {}/{} LLaMA-fused weights", loaded, srcs.len());
            }
        }

        if !missing.is_empty() {
            tracing::warn!(
                "LLaMA fused: missing {} weights: {:?}",
                missing.len(),
                &missing[..missing.len().min(5)]
            );
            return Err(ApiError::Internal(format!(
                "LLaMA fused: missing {} required weights from model file",
                missing.len()
            )));
        }

        tracing::info!("Successfully loaded all {} LLaMA-fused weights", loaded);
        Ok(())
    }

    /// Derive `has_attention_bias` from the checkpoint for Qwen-family models.
    ///
    /// Qwen2/Qwen2.5 ship q/k/v bias in the checkpoint regardless of the
    /// config `attention_bias` field (HF Qwen2Attention creates q/k/v with
    /// `bias=True` unconditionally; that field only gates `o_proj`). Qwen3 has
    /// no bias. The graph build + weight-name generation MUST agree on this
    /// flag or the tensor/name counts diverge, so probe the actual checkpoint
    /// rather than hardcoding. No-op for non-Qwen arches. See
    /// `docs/findings/QWEN_SERVING_BLOCKERS.md` bug 1.
    fn probe_attention_bias(metadata: &mut ModelMetadata, weights: &ModelWeights) {
        if matches!(metadata.architecture, ModelArchitecture::Qwen)
            && weights
                .get("model.layers.0.self_attn.q_proj.bias")
                .is_some()
        {
            metadata.has_attention_bias = true;
        }
    }

    fn load_weights_for_metadata(
        session: &InferenceSession,
        model_weights: &ModelWeights,
        weight_tensor_ids: &[TensorId],
        metadata: &ModelMetadata,
    ) -> ApiResult<()> {
        // TODO: When tensor parallelism size > 1, weights must be sharded per TP rank
        // before being loaded into the session.
        use rullur_decomposer::llama_model::{fused_mlp_enabled, fused_qkv_enabled};
        use rullur_model_loader::LlamaWeightNames;

        // Phi-3 ships fused `qkv_proj` and `gate_up_proj` tensors on disk
        // (195 names) but the rullur graph allocates them split (291
        // tensor IDs: q/k/v and gate/up are separate). Route through a
        // dedicated loader that slices the fused bytes on the fly instead
        // of trying to reconcile the counts after the fact.
        if matches!(metadata.architecture, ModelArchitecture::Phi) {
            return Self::load_phi_weights(session, model_weights, weight_tensor_ids, metadata);
        }

        // #18 + follow-on: LLaMA-family fused path (env-gated,
        // `RULLUR_FUSED_QKV=1` and/or `RULLUR_FUSED_MLP=1`). The fused graph
        // allocates ONE qkv_weight slot per layer when fused_qkv (7 weights/
        // layer vs 9 unfused) and/or ONE gate_up_weight slot per layer when
        // fused_mlp (8 weights/layer; 6 when both), so the generic 1:1
        // name↔tensor zip below does not apply — the loader must concatenate
        // the on-disk q/k/v and/or gate/up weights into each fused slot. Only
        // LLaMA-family is verified; both flags are off by default
        // (byte-identical to HEAD).
        let llama_family = matches!(
            metadata.architecture,
            ModelArchitecture::Llama
                | ModelArchitecture::Llama3
                | ModelArchitecture::CodeLlama
                | ModelArchitecture::Yi
        );
        if llama_family && (fused_qkv_enabled() || fused_mlp_enabled()) {
            return Self::load_llama_fused_weights(
                session,
                model_weights,
                weight_tensor_ids,
                metadata,
            );
        }

        let all_names: Vec<String> = match metadata.architecture {
            ModelArchitecture::Llama
            | ModelArchitecture::Llama3
            | ModelArchitecture::CodeLlama
            | ModelArchitecture::Yi => {
                let weight_names =
                    LlamaWeightNames::new(metadata.num_layers, metadata.tie_word_embeddings);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Mistral => {
                let weight_names = MistralWeightNames::new(metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Qwen => {
                let weight_names = QwenWeightNames::new(
                    metadata.num_layers,
                    metadata.has_attention_bias,
                    metadata.tie_word_embeddings,
                );
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Gemma => {
                let weight_names =
                    GemmaWeightNames::new(metadata.num_layers, metadata.tie_word_embeddings);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Qwen25 => {
                let num_experts = metadata.num_experts.unwrap_or(0);
                let weight_names = Qwen25WeightNames::new(
                    metadata.num_layers,
                    metadata.tie_word_embeddings,
                    num_experts,
                );
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Llama4 => {
                let num_experts = metadata.num_experts.unwrap_or(128);
                let num_shared = metadata.num_shared_experts.unwrap_or(1);
                let weight_names =
                    Llama4WeightNames::new(metadata.num_layers, num_experts, num_shared);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Phi4 => {
                let weight_names = Phi4WeightNames::new(metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Gemma2 => {
                let weight_names =
                    Gemma2WeightNames::new(metadata.num_layers, metadata.tie_word_embeddings);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Mixtral => {
                let num_experts = metadata.num_experts.unwrap_or(8);
                let weight_names = MixtralWeightNames::new(metadata.num_layers, num_experts);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::DeepSeekV2 | ModelArchitecture::DeepSeekV3 => {
                let num_experts = metadata.num_experts.unwrap_or(64);
                let num_shared = metadata.num_shared_experts.unwrap_or(2);
                let first_moe = metadata.first_moe_layer.unwrap_or(1);
                let weight_names = DeepSeekWeightNames::new(
                    metadata.num_layers,
                    num_experts,
                    num_shared,
                    first_moe,
                );
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::E5Mistral => {
                let weight_names = E5MistralWeightNames::new(metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::GteQwen => {
                let weight_names = GteQwenWeightNames::new(
                    metadata.num_layers,
                    metadata.has_attention_bias,
                    metadata.tie_word_embeddings,
                );
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Falcon => {
                let new_decoder_arch = metadata.num_layers >= 60;
                let weight_names = FalconWeightNames::new(metadata.num_layers, new_decoder_arch);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Bloom => {
                let weight_names = BloomWeightNames::new(metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::GptNeoX => {
                let weight_names = GptNeoXWeightNames::new(metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::CommandR => {
                let sliding_window_pattern = metadata.sliding_window.unwrap_or(4096);
                let weight_names =
                    CommandRWeightNames::new(metadata.num_layers, sliding_window_pattern);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::StableLM => {
                let weight_names = StableLMWeightNames::new(metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Dbrx => {
                let num_experts = metadata.num_experts.unwrap_or(16);
                let weight_names = DbrxWeightNames::new(metadata.num_layers, num_experts);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Bge => {
                let weight_names = BgeWeightNames::new(metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Mamba => {
                let weight_names = MambaWeightNames::new(metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Mamba2 => {
                let weight_names = Mamba2WeightNames::new(metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::InternLM => {
                let weight_names = InternLMWeightNames::internlm_2(metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::ChatGLM => {
                let weight_names = ChatGLMWeightNames::new(metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Aquila => {
                let weight_names = AquilaWeightNames::new(metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Baichuan => {
                let weight_names = BaichuanWeightNames::baichuan_2(metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::GptJ => {
                let weight_names = GptJWeightNames::new(metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Mpt => {
                let weight_names =
                    MptWeightNames::new(metadata.num_layers, metadata.tie_word_embeddings);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::StarCoder => {
                let weight_names = StarCoderWeightNames::new(metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Granite => {
                let weight_names = GraniteWeightNames::new(metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Whisper => {
                let weight_names =
                    WhisperWeightNames::new(metadata.num_layers, metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            // Vision models: load text backbone weights plus vision encoder weights
            ModelArchitecture::Llava => {
                let num_vit_layers = metadata.num_layers.saturating_sub(8).min(24);
                let weight_names = LLaVAWeightNames::new(num_vit_layers, metadata.num_layers, true);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Qwen2VL => {
                let num_vit_layers = metadata.num_layers.saturating_sub(8).min(32);
                let weight_names = Qwen2VLWeightNames::new(num_vit_layers, metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::InternVL => {
                let num_vit_layers = metadata.num_layers.saturating_sub(8).min(24);
                let weight_names = InternVLWeightNames::new(num_vit_layers, metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            ModelArchitecture::Phi3Vision => {
                let num_vit_layers = metadata.num_layers.saturating_sub(8).min(16);
                let weight_names = Phi3VisionWeightNames::new(num_vit_layers, metadata.num_layers);
                weight_names
                    .all_names()
                    .into_iter()
                    .map(|s| s.to_string())
                    .collect()
            }
            other => {
                return Err(ApiError::Internal(format!(
                    "Weight name mapping not yet implemented for architecture {:?}. \
                     Currently supported: Llama, Llama3, Llama4, CodeLlama, Yi, Mistral, Qwen, Qwen25, Gemma, Gemma2, Phi, Phi4, Mixtral, DeepSeekV2/V3, E5Mistral, GteQwen, Falcon, Bloom, GptNeoX, CommandR, StableLM, Dbrx, Bge, Mamba, Mamba2, InternLM, ChatGLM, Aquila, Baichuan, GptJ, Mpt, StarCoder, Granite, Whisper, Llava, Qwen2VL, InternVL, Phi3Vision",
                    other
                )));
            }
        };

        if weight_tensor_ids.len() != all_names.len() {
            return Err(ApiError::Internal(format!(
                "Weight tensor count mismatch: graph has {} tensor IDs, expected {} weights",
                weight_tensor_ids.len(),
                all_names.len()
            )));
        }

        tracing::info!("Loading {} weights into session...", all_names.len());

        let graph = session.graph();
        let mut loaded_count = 0;
        let mut missing_weights = Vec::new();

        for (tensor_id, weight_name) in weight_tensor_ids.iter().zip(all_names.iter()) {
            if let Some(weight_data) = model_weights.get(weight_name) {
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
                missing_weights.push(weight_name.clone());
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

/// Create a backend based on the selected backend type
///
/// This is a standalone function that can be used without a ModelLoader instance.
pub fn create_backend_from_type(backend_type: BackendSelection) -> ApiResult<Arc<dyn Backend>> {
    match backend_type {
        BackendSelection::Cpu => Ok(Arc::new(CpuBackend::new()) as Arc<dyn Backend>),
        #[cfg(feature = "cuda")]
        BackendSelection::Cuda => {
            use rullur_cuda::CudaBackend;
            CudaBackend::new(0)
                .map(|b| Arc::new(b) as Arc<dyn Backend>)
                .map_err(|e| ApiError::Internal(format!("Failed to create CUDA backend: {}", e)))
        }
        #[cfg(feature = "rocm")]
        BackendSelection::Rocm => {
            use rullur_rocm::RocmBackend;
            RocmBackend::new(0)
                .map(|b| Arc::new(b) as Arc<dyn Backend>)
                .map_err(|e| ApiError::Internal(format!("Failed to create ROCm backend: {}", e)))
        }
        #[cfg(feature = "metal")]
        BackendSelection::Metal => {
            tracing::info!("Metal backend selected, using CPU backend (Metal integration pending)");
            Ok(Arc::new(CpuBackend::new()) as Arc<dyn Backend>)
        }
        BackendSelection::Auto => {
            #[cfg(feature = "cuda")]
            {
                use rullur_cuda::CudaBackend;
                if let Ok(cuda_backend) = CudaBackend::new(0) {
                    tracing::info!("Using CUDA backend with temporary CPU execution bridge");
                    return Ok(Arc::new(cuda_backend) as Arc<dyn Backend>);
                }
            }
            #[cfg(feature = "rocm")]
            {
                use rullur_rocm::RocmBackend;
                if let Ok(rocm_backend) = RocmBackend::new(0) {
                    tracing::info!("Using ROCm backend with temporary CPU execution bridge");
                    return Ok(Arc::new(rocm_backend) as Arc<dyn Backend>);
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
                quantization: QuantizationFormat::None,
            },
            tokenizer: TokenizerConfig {
                path: "tokenizer.json".to_string(),
            },
            runtime: RuntimeConfig {
                backend: "cpu".to_string(),
                max_batch_size: 8,
                gpu_max_batch: 1,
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
            draft_model: None,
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
                quantization: QuantizationFormat::None,
            },
            tokenizer: TokenizerConfig {
                path: "tokenizer.json".to_string(),
            },
            runtime: RuntimeConfig {
                backend: "cpu".to_string(),
                max_batch_size: 8,
                gpu_max_batch: 1,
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
            draft_model: None,
        };

        let metadata = config.get_metadata().unwrap();
        assert_eq!(metadata.architecture, ModelArchitecture::Llama);
        assert_eq!(metadata.num_layers, 32);
        assert_eq!(metadata.hidden_size, 4096);
    }

    /// Pin the Phi-3 fused-weight split arithmetic: the source descriptor
    /// list `phi_weight_srcs` produces must match the 291 graph tensor IDs
    /// (`PhiModel::get_weight_tensor_ids`) and the byte offsets must align
    /// with HF Phi-3's on-disk fused-projection shapes. This is the test that
    /// the `PHI_ELEM_BYTES = 4` (F32) landmine is documented against — if
    /// bf16/fp16 weight loading is ever wired, the byte budgets here go
    /// half-size and the offsets slice past the fused buffer; add a dtype
    /// assert in `phi_weight_srcs` before changing `PHI_ELEM_BYTES`.
    #[test]
    fn test_phi_weight_srcs() {
        let metadata = ModelMetadata::phi3_mini();
        // Phi-3-mini-4k-instruct geometry.
        assert_eq!(metadata.num_layers, 32);
        assert_eq!(metadata.hidden_size, 3072);
        assert_eq!(metadata.intermediate_size, 8192);
        assert_eq!(metadata.num_heads, 32);
        assert_eq!(metadata.num_kv_heads, 32);
        let head_dim = metadata.hidden_size / metadata.num_heads; // 96
        let kv_hidden = metadata.num_kv_heads * head_dim; // 3072 (== hidden, MHA)
        assert_eq!(head_dim, 96);
        assert_eq!(kv_hidden, 3072);

        // The split loader assumes 4-byte F32 elements (see PHI_ELEM_BYTES).
        // Pin it: if this ever changes, the offsets below silently break.
        assert_eq!(super::PHI_ELEM_BYTES, 4);

        let srcs = super::phi_weight_srcs(&metadata);

        // 1 embed + 32 layers × (ln, q, k, v, o, ln, gate, up, down) + norm + lm_head
        // = 1 + 32×9 + 2 = 291 — matches the graph's 291 tensor IDs.
        assert_eq!(
            srcs.len(),
            291,
            "phi split count must match graph tensor IDs"
        );

        // Bookends.
        assert_eq!(
            srcs[0],
            PhiSrc::Direct("model.embed_tokens.weight".to_string())
        );
        assert_eq!(
            srcs[srcs.len() - 2],
            PhiSrc::Direct("model.norm.weight".to_string())
        );
        assert_eq!(
            srcs[srcs.len() - 1],
            PhiSrc::Direct("lm_head.weight".to_string())
        );

        // Byte budgets for layer 0 (identical for every layer).
        let q_bytes = metadata.hidden_size * metadata.hidden_size * super::PHI_ELEM_BYTES;
        let kv_bytes = kv_hidden * metadata.hidden_size * super::PHI_ELEM_BYTES;
        let gate_bytes = metadata.intermediate_size * metadata.hidden_size * super::PHI_ELEM_BYTES;
        // Phi-3 is MHA at 32/32, so the Q and K/V projections are the same size.
        assert_eq!(q_bytes, kv_bytes);
        assert_eq!(q_bytes, 3072 * 3072 * 4);
        assert_eq!(gate_bytes, 8192 * 3072 * 4);

        // HF Phi-3 fused shapes the split must consume exactly:
        //   qkv_proj  [hidden + 2*kv_hidden, hidden] = [9216, 3072]
        //   gate_up_proj [2*intermediate, hidden]    = [16384, 3072]
        assert_eq!(q_bytes + 2 * kv_bytes, 9216 * 3072 * 4);
        assert_eq!(2 * gate_bytes, 16384 * 3072 * 4);

        // Layer 0 starts at index 1 (after the embed) and is 9 entries.
        let l0 = &srcs[1..10];
        // [input_layernorm, q, k, v, o_proj, post_attn_layernorm, gate, up, down_proj]
        assert_eq!(
            l0[0],
            PhiSrc::Direct("model.layers.0.input_layernorm.weight".to_string())
        );
        assert_eq!(
            l0[1],
            PhiSrc::Slice {
                fused: "model.layers.0.self_attn.qkv_proj.weight".to_string(),
                offset: 0,
                len: q_bytes
            }
        );
        assert_eq!(
            l0[2],
            PhiSrc::Slice {
                fused: "model.layers.0.self_attn.qkv_proj.weight".to_string(),
                offset: q_bytes,
                len: kv_bytes
            }
        );
        assert_eq!(
            l0[3],
            PhiSrc::Slice {
                fused: "model.layers.0.self_attn.qkv_proj.weight".to_string(),
                offset: q_bytes + kv_bytes,
                len: kv_bytes
            }
        );
        assert_eq!(
            l0[4],
            PhiSrc::Direct("model.layers.0.self_attn.o_proj.weight".to_string())
        );
        assert_eq!(
            l0[5],
            PhiSrc::Direct("model.layers.0.post_attention_layernorm.weight".to_string())
        );
        assert_eq!(
            l0[6],
            PhiSrc::Slice {
                fused: "model.layers.0.mlp.gate_up_proj.weight".to_string(),
                offset: 0,
                len: gate_bytes
            }
        );
        assert_eq!(
            l0[7],
            PhiSrc::Slice {
                fused: "model.layers.0.mlp.gate_up_proj.weight".to_string(),
                offset: gate_bytes,
                len: gate_bytes
            }
        );
        assert_eq!(
            l0[8],
            PhiSrc::Direct("model.layers.0.mlp.down_proj.weight".to_string())
        );

        // The qkv slices are contiguous and exactly cover the fused buffer
        // (no gaps, no overlap) — a precondition for the range check in
        // `load_phi_weights` to accept the fused tensor.
        let s = |i: usize| match &l0[i] {
            PhiSrc::Slice { offset, len, .. } => (*offset, *len),
            _ => panic!("expected Slice"),
        };
        let (o1, n1) = s(1);
        let (o2, n2) = s(2);
        let (o3, n3) = s(3);
        assert_eq!(n1, q_bytes);
        assert_eq!(o2, o1 + n1);
        assert_eq!(o3, o2 + n2);
        assert_eq!(o1 + n1 + n2 + n3, q_bytes + 2 * kv_bytes);

        // Layer 1 must start at index 10 and reference `layers.1.*`.
        assert_eq!(
            srcs[10],
            PhiSrc::Direct("model.layers.1.input_layernorm.weight".to_string())
        );
    }

    /// `llama_fused_srcs` must produce one source per fused-graph weight tensor
    /// ID, in the exact order `LlamaModel::get_weight_tensor_ids` emits. This
    /// test pins the **fused-QKV-only** layout (`fused_qkv=true, fused_mlp=false`):
    /// `[embed, (attn_norm, qkv, o, mlp_norm, gate, up, down)×L, final_norm,
    /// lm_head?]` — 7 per layer (vs 9 unfused). The QkvConcat slot is the fiddly
    /// one: it names the three on-disk q/k/v tensors the loader row-concatenates
    /// into the fused `qkv_weight`. This pins the count, bookends, layer-0
    /// layout, and the tied-vs-untied `lm_head` tail. The four-combination
    /// matrix (QKV × MLP) is covered by `test_llama_fused_srcs_four_combos`.
    #[test]
    fn test_llama_fused_srcs() {
        // --- Untied, GQA: LLaMA-3 8B (32 layers, num_kv_heads=8). ---
        let untied = ModelMetadata::llama3_8b();
        assert_eq!(untied.num_layers, 32);
        assert_eq!(untied.num_heads, 32);
        assert_eq!(untied.num_kv_heads, 8); // GQA — k_dim != q_dim
        assert!(!untied.tie_word_embeddings);

        let srcs = super::llama_fused_srcs(&untied, true, false);
        // 1 embed + 32×7 + 1 final_norm + 1 lm_head = 228
        assert_eq!(
            srcs.len(),
            2 + untied.num_layers * 7 + 1,
            "untied: 1 + 7*L + 2 = 228"
        );

        // Bookends.
        assert_eq!(
            srcs[0],
            LlamaFusedSrc::Direct("model.embed_tokens.weight".to_string())
        );
        assert_eq!(
            srcs[srcs.len() - 2],
            LlamaFusedSrc::Direct("model.norm.weight".to_string())
        );
        assert_eq!(
            srcs[srcs.len() - 1],
            LlamaFusedSrc::Direct("lm_head.weight".to_string())
        );

        // Layer 0 starts at index 1 and is 7 entries, in fused-ID order:
        // [attn_norm, qkv(concat), o, mlp_norm, gate, up, down].
        let l0 = &srcs[1..8];
        assert_eq!(
            l0[0],
            LlamaFusedSrc::Direct("model.layers.0.input_layernorm.weight".to_string())
        );
        assert_eq!(
            l0[1],
            LlamaFusedSrc::QkvConcat {
                q: "model.layers.0.self_attn.q_proj.weight".to_string(),
                k: "model.layers.0.self_attn.k_proj.weight".to_string(),
                v: "model.layers.0.self_attn.v_proj.weight".to_string(),
            }
        );
        assert_eq!(
            l0[2],
            LlamaFusedSrc::Direct("model.layers.0.self_attn.o_proj.weight".to_string())
        );
        assert_eq!(
            l0[3],
            LlamaFusedSrc::Direct("model.layers.0.post_attention_layernorm.weight".to_string())
        );
        assert_eq!(
            l0[4],
            LlamaFusedSrc::Direct("model.layers.0.mlp.gate_proj.weight".to_string())
        );
        assert_eq!(
            l0[5],
            LlamaFusedSrc::Direct("model.layers.0.mlp.up_proj.weight".to_string())
        );
        assert_eq!(
            l0[6],
            LlamaFusedSrc::Direct("model.layers.0.mlp.down_proj.weight".to_string())
        );

        // Layer 1 starts at index 8 and references `layers.1.*`.
        assert_eq!(
            srcs[8],
            LlamaFusedSrc::Direct("model.layers.1.input_layernorm.weight".to_string())
        );
        assert!(matches!(
            &srcs[9],
            LlamaFusedSrc::QkvConcat { q, .. } if q == "model.layers.1.self_attn.q_proj.weight"
        ));

        // --- Tied, GQA: TinyLlama-1.1B-style (22 layers, tie_word_embeddings=true). ---
        // No preset exists, so build it inline — geometry matches the verified
        // TinyLlama-1.1B fixture (hidden=2048, 32 heads, 4 kv heads, 22 layers).
        let tied = ModelMetadata {
            architecture: ModelArchitecture::Llama,
            num_layers: 22,
            hidden_size: 2048,
            intermediate_size: 5632,
            num_heads: 32,
            num_kv_heads: 4,
            vocab_size: 32000,
            max_seq_len: 2048,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: None,
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: true,
            has_attention_bias: false,
            eos_token_id: None,
        };
        let srcs = super::llama_fused_srcs(&tied, true, false);
        // 1 embed + 22×7 + 1 final_norm (NO lm_head — tied) = 156
        assert_eq!(
            srcs.len(),
            2 + tied.num_layers * 7,
            "tied: 1 + 7*L + 1 = 156 (no lm_head)"
        );
        // Final entry is model.norm.weight (no lm_head tail).
        assert_eq!(
            *srcs.last().unwrap(),
            LlamaFusedSrc::Direct("model.norm.weight".to_string())
        );
        // GQA: per-layer QkvConcat still references distinct q/k/v names.
        assert!(matches!(
            &srcs[2],
            LlamaFusedSrc::QkvConcat { q, k, v }
                if q == "model.layers.0.self_attn.q_proj.weight"
                    && k == "model.layers.0.self_attn.k_proj.weight"
                    && v == "model.layers.0.self_attn.v_proj.weight"
        ));
    }

    /// `llama_fused_srcs` across all four `RULLUR_FUSED_QKV × RULLUR_FUSED_MLP`
    /// combinations. Per-layer count is 9 - 2*fused_qkv - 1*fused_mlp, so:
    /// (off,off)=9, (on,off)=7, (off,on)=8, (on,on)=6. Pins the per-layer slot
    /// *kind* (Direct/QkvConcat/GateUpConcat) for each combination so a
    /// reorder between `llama_fused_srcs` and `get_weight_tensor_ids` is
    /// caught before a GPU cell. Uses a fixed 2-layer GQA metadata for stable
    /// arithmetic.
    #[test]
    fn test_llama_fused_srcs_four_combos() {
        let m = ModelMetadata {
            architecture: ModelArchitecture::Llama,
            num_layers: 2,
            hidden_size: 64,
            num_heads: 4,
            num_kv_heads: 2,
            intermediate_size: 128,
            vocab_size: 100,
            max_seq_len: 128,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: None,
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            has_attention_bias: false,
            eos_token_id: None,
        };
        // total = 1 embed + per_layer*L + 1 final_norm + 1 lm_head (untied).
        for (fqkv, fmlp, per_layer) in [
            (false, false, 9),
            (true, false, 7),
            (false, true, 8),
            (true, true, 6),
        ] {
            let srcs = super::llama_fused_srcs(&m, fqkv, fmlp);
            let expected = 1 + per_layer * m.num_layers + 1 + 1;
            assert_eq!(
                srcs.len(),
                expected,
                "combo (qkv={}, mlp={}): expected {} total, got {}",
                fqkv,
                fmlp,
                expected,
                srcs.len()
            );

            // Per-layer slot kinds for layer 0 (starts at index 1):
            //   [attn_norm(D), qkv-or-q/k/v, o(D), mlp_norm(D), gate_up-or-gate/up, down(D)]
            // The attn/qkv/mlp halves are where the two flags bite.
            let l0_start = 1usize;
            let mut idx = l0_start;
            assert!(matches!(
                &srcs[idx],
                LlamaFusedSrc::Direct(n) if n == "model.layers.0.input_layernorm.weight"
            ));
            idx += 1;
            if fqkv {
                assert!(matches!(
                    &srcs[idx],
                    LlamaFusedSrc::QkvConcat { q, k, v }
                        if q == "model.layers.0.self_attn.q_proj.weight"
                            && k == "model.layers.0.self_attn.k_proj.weight"
                            && v == "model.layers.0.self_attn.v_proj.weight"
                ));
                idx += 1;
            } else {
                for (off, suffix) in [
                    ("q_proj", "q_proj"),
                    ("k_proj", "k_proj"),
                    ("v_proj", "v_proj"),
                ] {
                    let _ = off;
                    assert!(matches!(
                        &srcs[idx],
                        LlamaFusedSrc::Direct(n) if n == &format!("model.layers.0.self_attn.{}.weight", suffix)
                    ));
                    idx += 1;
                }
            }
            assert!(matches!(
                &srcs[idx],
                LlamaFusedSrc::Direct(n) if n == "model.layers.0.self_attn.o_proj.weight"
            ));
            idx += 1;
            assert!(matches!(
                &srcs[idx],
                LlamaFusedSrc::Direct(n) if n == "model.layers.0.post_attention_layernorm.weight"
            ));
            idx += 1;
            if fmlp {
                assert!(matches!(
                    &srcs[idx],
                    LlamaFusedSrc::GateUpConcat { gate, up }
                        if gate == "model.layers.0.mlp.gate_proj.weight"
                            && up == "model.layers.0.mlp.up_proj.weight"
                ));
                idx += 1;
            } else {
                assert!(matches!(
                    &srcs[idx],
                    LlamaFusedSrc::Direct(n) if n == "model.layers.0.mlp.gate_proj.weight"
                ));
                idx += 1;
                assert!(matches!(
                    &srcs[idx],
                    LlamaFusedSrc::Direct(n) if n == "model.layers.0.mlp.up_proj.weight"
                ));
                idx += 1;
            }
            assert!(matches!(
                &srcs[idx],
                LlamaFusedSrc::Direct(n) if n == "model.layers.0.mlp.down_proj.weight"
            ));
            // idx now points at the last layer-0 slot (down); next is layer 1.
            assert_eq!(
                idx - l0_start + 1,
                per_layer,
                "combo (qkv={}, mlp={}): layer-0 slot count mismatch",
                fqkv,
                fmlp
            );
        }
    }
}
