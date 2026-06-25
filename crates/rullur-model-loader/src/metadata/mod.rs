//! Model metadata definitions

use serde::{Deserialize, Serialize};

/// Model metadata containing architecture and configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMetadata {
    /// Model architecture type
    pub architecture: ModelArchitecture,

    /// Number of transformer layers
    pub num_layers: usize,

    /// Hidden dimension size
    pub hidden_size: usize,

    /// Intermediate/FFN dimension size
    pub intermediate_size: usize,

    /// Number of attention heads
    pub num_heads: usize,

    /// Number of key-value heads (for GQA)
    pub num_kv_heads: usize,

    /// Vocabulary size
    pub vocab_size: usize,

    /// Maximum sequence length
    pub max_seq_len: usize,

    /// RoPE theta parameter
    pub rope_theta: f32,

    /// RMS norm epsilon
    pub rms_norm_eps: f32,

    /// Sliding window size for local attention (Mistral-specific)
    /// None means full attention
    #[serde(default)]
    pub sliding_window: Option<usize>,

    /// Number of experts for MoE models (Mixtral-specific)
    /// None means dense model (not MoE)
    #[serde(default)]
    pub num_experts: Option<usize>,

    /// Number of experts activated per token (top-k routing)
    /// Defaults to 2 for Mixtral
    #[serde(default)]
    pub num_experts_per_token: Option<usize>,

    // ==========================================
    // DEEPSEEK-SPECIFIC FIELDS (MLA + Fine-grained MoE)
    // ==========================================
    /// KV LoRA rank for MLA (Multi-head Latent Attention)
    /// Used in DeepSeek-V2/V3 for KV cache compression
    #[serde(default)]
    pub kv_lora_rank: Option<usize>,

    /// Query LoRA rank for MLA
    #[serde(default)]
    pub q_lora_rank: Option<usize>,

    /// Number of shared experts (always active, not routed)
    /// DeepSeek uses 1-2 shared experts alongside routed experts
    #[serde(default)]
    pub num_shared_experts: Option<usize>,

    /// First layer to use MoE (earlier layers are dense)
    #[serde(default)]
    pub first_moe_layer: Option<usize>,

    /// Routed expert scaling factor
    #[serde(default)]
    pub routed_scaling_factor: Option<f32>,

    /// RoPE head dimension (decoupled from regular head_dim in MLA)
    #[serde(default)]
    pub rope_head_dim: Option<usize>,

    /// Whether lm_head weights are tied to embedding weights
    #[serde(default)]
    pub tie_word_embeddings: bool,

    /// Whether the attention q/k/v projections have bias terms.
    /// Qwen2/Qwen2.5 ship q/k/v bias in the checkpoint regardless of the
    /// config `attention_bias` field (HF Qwen2Attention creates q/k/v with
    /// `bias=True` unconditionally; that field only gates `o_proj`). Qwen3 has
    /// no bias. Derived from the checkpoint at load time (probe for
    /// `model.layers.0.self_attn.q_proj.bias`), NOT hardcoded — see
    /// `docs/findings/QWEN_SERVING_BLOCKERS.md` bug 1.
    #[serde(default)]
    pub has_attention_bias: bool,

    /// End-of-sequence token ID (from config.json eos_token_id)
    #[serde(default)]
    pub eos_token_id: Option<u32>,
}

/// Supported model architectures
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelArchitecture {
    // ==========================================
    // EXISTING ARCHITECTURES
    // ==========================================
    /// LLaMA and LLaMA-2
    Llama,
    /// Mistral
    Mistral,
    /// Mixtral (MoE)
    Mixtral,
    /// Phi
    Phi,
    /// Gemma
    Gemma,
    /// Qwen
    Qwen,

    // ==========================================
    // NEW TEXT LLM ARCHITECTURES
    // ==========================================
    /// LLaMA-3 family (3, 3.1, 3.2)
    Llama3,
    /// DeepSeek-V2 (MLA + MoE)
    DeepSeekV2,
    /// DeepSeek-V3/R1 (improved MLA + MoE)
    DeepSeekV3,
    /// Command-R (Cohere)
    CommandR,
    /// Falcon (ALiBi, MQA)
    Falcon,
    /// BLOOM (ALiBi, LayerNorm)
    Bloom,
    /// GPT-NeoX (Partial RoPE)
    GptNeoX,
    /// GPT-J
    GptJ,
    /// Yi (LLaMA-like)
    Yi,
    /// Baichuan (Chinese-English)
    Baichuan,
    /// InternLM (Dynamic NTK RoPE)
    InternLM,
    /// ChatGLM (Bilingual)
    ChatGLM,
    /// DBRX (MoE)
    Dbrx,
    /// Aquila
    Aquila,
    /// StableLM
    StableLM,
    /// CodeLlama (LLaMA fine-tuned for code)
    CodeLlama,
    /// StarCoder (code generation)
    StarCoder,
    /// MPT (MosaicML Pretrained Transformer)
    Mpt,

    // ==========================================
    // STATE-SPACE MODEL ARCHITECTURES
    // ==========================================
    /// Mamba (Selective State-Space Model)
    Mamba,
    /// Mamba-2 (Structured State-Space Duality)
    Mamba2,

    // ==========================================
    // MULTIMODAL ARCHITECTURES
    // ==========================================
    /// LLaVA (CLIP + LLaMA)
    Llava,
    /// Qwen2-VL (Vision-Language)
    Qwen2VL,
    /// InternVL (Vision-Language)
    InternVL,
    /// Phi-3-Vision / Phi-4
    Phi3Vision,

    // ==========================================
    // EMBEDDING ARCHITECTURES
    // ==========================================
    /// E5-Mistral (embeddings)
    E5Mistral,
    /// GTE-Qwen (embeddings)
    GteQwen,
    /// BGE (embeddings)
    Bge,

    // ==========================================
    // MODERN ARCHITECTURES (2024-2025)
    // ==========================================
    /// Qwen-2.5 / Qwen-3 (GQA, SwiGLU, RoPE)
    Qwen25,
    /// Llama-4 (MoE, 128 experts, 16 active)
    Llama4,
    /// Granite (IBM, dense + code variants)
    Granite,
    /// Cohere Command-R08 (upgraded Command-R)
    CommandR08,
    /// Mistral Small/Medium v0.3
    MistralV03,
    /// Pixtral (Mistral multimodal)
    Pixtral,
    /// Phi-4 (Microsoft, dense)
    Phi4,
    /// Gemma-2 (sliding window + global attention, GeGLU)
    Gemma2,
    /// Whisper (OpenAI audio encoder-decoder)
    Whisper,
}

// ==========================================
// PER-ARCHITECTURE PRESET CONSTRUCTORS
// ==========================================
// Split into sub-modules for organization. Each adds `impl ModelMetadata`
// blocks containing the preset `pub fn <model>() -> Self` constructors.
mod baichuan;
mod bloom;
mod command;
mod deepseek;
mod falcon;
mod gemma;
mod gpt;
mod llama;
mod mamba;
mod mistral;
mod mpt;
mod other;
mod phi;
mod qwen;
mod starcoder;
mod yi;

impl ModelMetadata {
    // ==========================================
    // LLAMA-3 FAMILY
    // ==========================================

    // ==========================================
    // FALCON FAMILY (ALiBi-based)
    // ==========================================

    // ==========================================
    // BLOOM (ALiBi + LayerNorm)
    // ==========================================

    // ==========================================
    // GPT-NeoX (Partial RoPE)
    // ==========================================

    // ==========================================
    // DEEPSEEK FAMILY (MLA + Fine-grained MoE)
    // ==========================================

    // ==========================================
    // COMMAND-R FAMILY (Cohere)
    // ==========================================

    // ==========================================
    // CODELLAMA FAMILY (Code-specialized LLaMA)
    // ==========================================

    // ==========================================
    // YI FAMILY (High-performance Chinese-English)
    // ==========================================

    // ==========================================
    // STARCODER FAMILY (Code generation)
    // ==========================================

    // ==========================================
    // MPT FAMILY (MosaicML)
    // ==========================================

    // ==========================================
    // STABLELM FAMILY
    // ==========================================

    // ==========================================
    // BAICHUAN FAMILY (Chinese-English)
    // ==========================================

    // ==========================================
    // MAMBA FAMILY (State-Space Models)
    // ==========================================

    // ==========================================
    // MODERN MODEL METADATA (2024-2025)
    // ==========================================

    /// Parse a HuggingFace config.json and create ModelMetadata
    ///
    /// Auto-detects the model architecture from the `architectures` field
    /// and maps common HuggingFace config keys to our fields.
    pub fn from_hf_config(value: &serde_json::Value) -> Result<Self, String> {
        let architectures = value
            .get("architectures")
            .and_then(|v| v.as_array())
            .ok_or_else(|| "Missing or invalid 'architectures' field in config.json".to_string())?;

        let architecture = Self::detect_architecture(architectures)?;

        let num_layers = value
            .get("num_hidden_layers")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| "Missing 'num_hidden_layers'".to_string())?
            as usize;

        let hidden_size = value
            .get("hidden_size")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| "Missing 'hidden_size'".to_string())? as usize;

        let intermediate_size = value
            .get("intermediate_size")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| "Missing 'intermediate_size'".to_string())?
            as usize;

        let num_heads = value
            .get("num_attention_heads")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| "Missing 'num_attention_heads'".to_string())?
            as usize;

        let num_kv_heads = value
            .get("num_key_value_heads")
            .and_then(|v| v.as_u64())
            .unwrap_or(num_heads as u64) as usize;

        let vocab_size = value
            .get("vocab_size")
            .and_then(|v| v.as_u64())
            .ok_or_else(|| "Missing 'vocab_size'".to_string())? as usize;

        let max_seq_len = value
            .get("max_position_embeddings")
            .and_then(|v| v.as_u64())
            .unwrap_or(2048) as usize;

        let rope_theta = value
            .get("rope_theta")
            .and_then(|v| v.as_f64())
            .unwrap_or(10000.0) as f32;

        let rms_norm_eps = value
            .get("rms_norm_eps")
            .and_then(|v| v.as_f64())
            .unwrap_or(1e-5) as f32;

        let sliding_window = value
            .get("sliding_window")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        let num_experts = value
            .get("num_local_experts")
            .or_else(|| value.get("num_experts"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        let num_experts_per_token = value
            .get("num_experts_per_tok")
            .or_else(|| value.get("num_experts_per_token"))
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        let kv_lora_rank = value
            .get("kv_lora_rank")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        let q_lora_rank = value
            .get("q_lora_rank")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        let num_shared_experts = value
            .get("num_shared_experts")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        let first_moe_layer = value
            .get("first_moe_layer")
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        let routed_scaling_factor = value
            .get("routed_scaling_factor")
            .and_then(|v| v.as_f64())
            .map(|v| v as f32);

        let rope_head_dim = value
            .get("rope_head_dim")
            .or_else(|| {
                value
                    .get("rope_scaling")
                    .and_then(|rs| rs.get("rope_head_dim"))
            })
            .and_then(|v| v.as_u64())
            .map(|v| v as usize);

        let tie_word_embeddings = value
            .get("tie_word_embeddings")
            .and_then(|v| v.as_bool())
            .unwrap_or(false);

        let eos_token_id = value
            .get("eos_token_id")
            .and_then(|v| {
                v.as_u64().or_else(|| {
                    v.as_array()
                        .and_then(|arr| arr.first())
                        .and_then(|item| item.as_u64())
                })
            })
            .map(|v| v as u32);

        Ok(Self {
            architecture,
            num_layers,
            hidden_size,
            intermediate_size,
            num_heads,
            num_kv_heads,
            vocab_size,
            max_seq_len,
            rope_theta,
            rms_norm_eps,
            sliding_window,
            num_experts,
            num_experts_per_token,
            kv_lora_rank,
            q_lora_rank,
            num_shared_experts,
            first_moe_layer,
            routed_scaling_factor,
            rope_head_dim,
            tie_word_embeddings,
            has_attention_bias: false,
            eos_token_id,
        })
    }

    /// Detect ModelArchitecture from HuggingFace config's `architectures` array
    fn detect_architecture(
        architectures: &[serde_json::Value],
    ) -> Result<ModelArchitecture, String> {
        let arch_str = architectures
            .first()
            .and_then(|v| v.as_str())
            .ok_or_else(|| "Empty architectures array in config.json".to_string())?;

        match arch_str {
            "LlamaForCausalLM"
            | "LlamaModel"
            | "LlamaForSequenceClassification"
            | "SmolLM2ForCausalLM"
            | "SmolLM2Model" => Ok(ModelArchitecture::Llama),
            "MistralForCausalLM" | "MistralModel" => Ok(ModelArchitecture::Mistral),
            "MixtralForCausalLM" | "MixtralModel" => Ok(ModelArchitecture::Mixtral),
            "PhiForCausalLM" | "Phi3ForCausalLM" | "Phi3Model" => Ok(ModelArchitecture::Phi),
            "GemmaForCausalLM" | "GemmaModel" => Ok(ModelArchitecture::Gemma),
            "Gemma2ForCausalLM" | "Gemma2Model" => Ok(ModelArchitecture::Gemma2),
            "Qwen2ForCausalLM" | "Qwen2MoeForCausalLM" | "Qwen2Model" => {
                Ok(ModelArchitecture::Qwen25)
            }
            "FalconForCausalLM" | "FalconModel" | "RWForCausalLM" => Ok(ModelArchitecture::Falcon),
            "BloomForCausalLM" | "BloomModel" => Ok(ModelArchitecture::Bloom),
            "GPTNeoXForCausalLM" | "GPTNeoXModel" => Ok(ModelArchitecture::GptNeoX),
            "GPTJForCausalLM" | "GPTJModel" => Ok(ModelArchitecture::GptJ),
            "YiForCausalLM" | "YiModel" => Ok(ModelArchitecture::Yi),
            "BaichuanForCausalLM" | "BaichuanModel" => Ok(ModelArchitecture::Baichuan),
            "InternLMForCausalLM" | "InternLMModel" => Ok(ModelArchitecture::InternLM),
            "ChatGLMModel" | "ChatGLMForConditionalGeneration" => Ok(ModelArchitecture::ChatGLM),
            "DbrxForCausalLM" | "DbrxModel" => Ok(ModelArchitecture::Dbrx),
            "AquilaForCausalLM" | "AquilaModel" => Ok(ModelArchitecture::Aquila),
            "StableLmForCausalLM" | "StableLMEpochForCausalLM" | "StableLmModel" => {
                Ok(ModelArchitecture::StableLM)
            }
            "CodeLlamaForCausalLM" => Ok(ModelArchitecture::CodeLlama),
            "StarCoderForCausalLM" | "Starcoder2ForCausalLM" | "StarCoder2Model" => {
                Ok(ModelArchitecture::StarCoder)
            }
            "MPTForCausalLM" | "MptModel" => Ok(ModelArchitecture::Mpt),
            "MambaForCausalLM" | "MambaModel" => Ok(ModelArchitecture::Mamba),
            "Mamba2ForCausalLM" | "Mamba2Model" => Ok(ModelArchitecture::Mamba2),
            "LlavaForConditionalGeneration" => Ok(ModelArchitecture::Llava),
            "Qwen2VLForConditionalGeneration" => Ok(ModelArchitecture::Qwen2VL),
            "InternVLForConditionalGeneration" => Ok(ModelArchitecture::InternVL),
            "Phi3VForCausalLM" => Ok(ModelArchitecture::Phi3Vision),
            "CommandRForCausalLM" | "CohereForCausalLM" | "CohereModel" => {
                Ok(ModelArchitecture::CommandR)
            }
            "DeepseekV2ForCausalLM" | "DeepseekV2Model" => Ok(ModelArchitecture::DeepSeekV2),
            "DeepseekV3ForCausalLM" | "DeepseekV3Model" => Ok(ModelArchitecture::DeepSeekV3),
            "Llama3ForCausalLM" | "Llama3Model" => Ok(ModelArchitecture::Llama3),
            "GraniteForCausalLM" | "GraniteModel" => Ok(ModelArchitecture::Granite),
            "Phi4ForCausalLM" | "Phi4Model" => Ok(ModelArchitecture::Phi4),
            "PixtralForConditionalGeneration" | "PixtralForCausalLM" => {
                Ok(ModelArchitecture::Pixtral)
            }
            "MistralSmallForCausalLM" | "MistralSmallModel" => Ok(ModelArchitecture::MistralV03),
            "WhisperForConditionalGeneration" => Ok(ModelArchitecture::Whisper),
            other => Err(format!(
                "Unknown HuggingFace architecture: '{}'. \
                 Supported: LlamaForCausalLM, MistralForCausalLM, MixtralForCausalLM, \
                 PhiForCausalLM, GemmaForCausalLM, Gemma2ForCausalLM, \
                 Qwen2ForCausalLM, FalconForCausalLM, BloomForCausalLM, \
                 GPTNeoXForCausalLM, GPTJForCausalLM, YiForCausalLM, \
                 BaichuanForCausalLM, InternLMForCausalLM, ChatGLMModel, \
                 DbrxForCausalLM, AquilaForCausalLM, StableLmForCausalLM, \
                 CodeLlamaForCausalLM, StarCoderForCausalLM, MPTForCausalLM, \
                 CommandRForCausalLM, DeepseekV2ForCausalLM, DeepseekV3ForCausalLM, \
                 Llama3ForCausalLM, GraniteForCausalLM, Phi4ForCausalLM, SmolLM2ForCausalLM",
                other
            )),
        }
    }

    /// Get the head dimension
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Check if this model uses Grouped Query Attention
    pub fn uses_gqa(&self) -> bool {
        self.num_kv_heads < self.num_heads
    }

    /// Get KV head dimension for GQA
    pub fn kv_head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Check if this model uses sliding window attention
    pub fn uses_sliding_window(&self) -> bool {
        self.sliding_window.is_some()
    }

    /// Get sliding window size (returns max_seq_len if no sliding window)
    pub fn get_attention_window(&self) -> usize {
        self.sliding_window.unwrap_or(self.max_seq_len)
    }

    /// Check if this model is a Mixture of Experts (MoE) model
    pub fn is_moe(&self) -> bool {
        self.num_experts.is_some() && self.num_experts.unwrap() > 1
    }

    /// Get number of experts (returns 1 for dense models)
    pub fn get_num_experts(&self) -> usize {
        self.num_experts.unwrap_or(1)
    }

    /// Get number of experts activated per token (top-k)
    pub fn get_experts_per_token(&self) -> usize {
        self.num_experts_per_token.unwrap_or(1)
    }

    // ==========================================
    // DEEPSEEK-SPECIFIC HELPERS
    // ==========================================

    /// Check if this model uses Multi-head Latent Attention (MLA)
    pub fn uses_mla(&self) -> bool {
        self.kv_lora_rank.is_some()
    }

    /// Get KV LoRA rank for MLA
    pub fn get_kv_lora_rank(&self) -> usize {
        self.kv_lora_rank.unwrap_or(self.hidden_size)
    }

    /// Get query LoRA rank for MLA
    pub fn get_q_lora_rank(&self) -> usize {
        self.q_lora_rank.unwrap_or(self.hidden_size)
    }

    /// Get number of shared experts (always active)
    pub fn get_num_shared_experts(&self) -> usize {
        self.num_shared_experts.unwrap_or(0)
    }

    /// Get the first MoE layer index
    pub fn get_first_moe_layer(&self) -> usize {
        self.first_moe_layer.unwrap_or(0)
    }

    /// Check if a layer is an MoE layer
    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        self.is_moe() && layer_idx >= self.get_first_moe_layer()
    }

    /// Get routed expert scaling factor
    pub fn get_routed_scaling_factor(&self) -> f32 {
        self.routed_scaling_factor.unwrap_or(1.0)
    }

    /// Get RoPE head dimension (for MLA models with decoupled RoPE)
    pub fn get_rope_head_dim(&self) -> usize {
        self.rope_head_dim.unwrap_or(self.head_dim())
    }

    /// Check if this is a DeepSeek architecture
    pub fn is_deepseek(&self) -> bool {
        matches!(
            self.architecture,
            ModelArchitecture::DeepSeekV2 | ModelArchitecture::DeepSeekV3
        )
    }

    /// Check if this model uses ALiBi positional encoding
    pub fn uses_alibi(&self) -> bool {
        matches!(
            self.architecture,
            ModelArchitecture::Falcon | ModelArchitecture::Bloom
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_llama2_7b_metadata() {
        let meta = ModelMetadata::llama2_7b();
        assert_eq!(meta.architecture, ModelArchitecture::Llama);
        assert_eq!(meta.num_layers, 32);
        assert_eq!(meta.hidden_size, 4096);
        assert_eq!(meta.head_dim(), 128);
        assert!(!meta.uses_gqa());
    }

    #[test]
    fn test_llama2_70b_metadata() {
        let meta = ModelMetadata::llama2_70b();
        assert_eq!(meta.num_layers, 80);
        assert_eq!(meta.hidden_size, 8192);
        assert_eq!(meta.num_kv_heads, 8);
        assert!(meta.uses_gqa());
        assert_eq!(meta.head_dim(), 128);
    }

    #[test]
    fn test_serialization() {
        let meta = ModelMetadata::llama2_7b();
        let json = serde_json::to_string(&meta).unwrap();
        let deserialized: ModelMetadata = serde_json::from_str(&json).unwrap();
        assert_eq!(meta.architecture, deserialized.architecture);
        assert_eq!(meta.num_layers, deserialized.num_layers);
    }

    #[test]
    fn test_from_hf_config_tinyllama() {
        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "num_hidden_layers": 22,
            "hidden_size": 2048,
            "intermediate_size": 5632,
            "num_attention_heads": 32,
            "num_key_value_heads": 4,
            "vocab_size": 32000,
            "max_position_embeddings": 2048,
            "rope_theta": 10000.0,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": true,
            "eos_token_id": 2
        });
        let meta = ModelMetadata::from_hf_config(&config).unwrap();
        assert_eq!(meta.architecture, ModelArchitecture::Llama);
        assert_eq!(meta.num_layers, 22);
        assert_eq!(meta.hidden_size, 2048);
        assert_eq!(meta.vocab_size, 32000);
        assert_eq!(meta.eos_token_id, Some(2));
        assert!(meta.tie_word_embeddings);
    }

    #[test]
    fn test_from_hf_config_llama3_1() {
        let config = serde_json::json!({
            "architectures": ["LlamaForCausalLM"],
            "num_hidden_layers": 32,
            "hidden_size": 4096,
            "intermediate_size": 14336,
            "num_attention_heads": 32,
            "num_key_value_heads": 8,
            "vocab_size": 128256,
            "max_position_embeddings": 131072,
            "rope_theta": 500000.0,
            "rms_norm_eps": 1e-5,
            "tie_word_embeddings": false,
            "eos_token_id": [128001, 128009]
        });
        let meta = ModelMetadata::from_hf_config(&config).unwrap();
        assert_eq!(meta.architecture, ModelArchitecture::Llama);
        assert_eq!(meta.num_layers, 32);
        assert_eq!(meta.hidden_size, 4096);
        assert_eq!(meta.vocab_size, 128256);
        assert_eq!(meta.eos_token_id, Some(128001));
        assert!(!meta.tie_word_embeddings);
    }

    #[test]
    fn test_from_hf_config_missing_architectures_fails() {
        let config = serde_json::json!({
            "num_hidden_layers": 2,
            "hidden_size": 128,
            "intermediate_size": 256,
            "num_attention_heads": 4,
            "vocab_size": 1000
        });
        assert!(ModelMetadata::from_hf_config(&config).is_err());
    }

    #[test]
    fn test_detect_architecture_llama_variants() {
        assert_eq!(
            ModelMetadata::detect_architecture(&[serde_json::json!("LlamaForCausalLM")]).unwrap(),
            ModelArchitecture::Llama
        );
        assert_eq!(
            ModelMetadata::detect_architecture(&[serde_json::json!("SmolLM2ForCausalLM")]).unwrap(),
            ModelArchitecture::Llama
        );
    }

    #[test]
    fn test_detect_architecture_unsupported_fails() {
        assert!(
            ModelMetadata::detect_architecture(&[serde_json::json!("UnknownForCausalLM")]).is_err()
        );
    }
}
