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

impl ModelMetadata {
    /// Create metadata for Llama-2 7B
    pub fn llama2_7b() -> Self {
        Self {
            architecture: ModelArchitecture::Llama,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 11008,
            num_heads: 32,
            num_kv_heads: 32, // MHA
            vocab_size: 32000,
            max_seq_len: 4096,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Llama-2 13B
    pub fn llama2_13b() -> Self {
        Self {
            architecture: ModelArchitecture::Llama,
            num_layers: 40,
            hidden_size: 5120,
            intermediate_size: 13824,
            num_heads: 40,
            num_kv_heads: 40,
            vocab_size: 32000,
            max_seq_len: 4096,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Llama-2 70B
    pub fn llama2_70b() -> Self {
        Self {
            architecture: ModelArchitecture::Llama,
            num_layers: 80,
            hidden_size: 8192,
            intermediate_size: 28672,
            num_heads: 64,
            num_kv_heads: 8, // GQA
            vocab_size: 32000,
            max_seq_len: 4096,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Mistral 7B v0.1
    pub fn mistral_7b() -> Self {
        Self {
            architecture: ModelArchitecture::Mistral,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 14336,
            num_heads: 32,
            num_kv_heads: 8, // GQA
            vocab_size: 32000,
            max_seq_len: 32768, // Extended context
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: Some(4096), // 4k sliding window
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for Mistral 7B v0.3 (updated version)
    pub fn mistral_7b_v0_3() -> Self {
        Self {
            architecture: ModelArchitecture::Mistral,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 14336,
            num_heads: 32,
            num_kv_heads: 8,   // GQA
            vocab_size: 32768, // Extended vocab
            max_seq_len: 32768,
            rope_theta: 1000000.0, // Extended RoPE theta
            rms_norm_eps: 1e-5,
            sliding_window: Some(4096),
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for Mixtral 8x7B
    ///
    /// Mixtral is a Sparse Mixture of Experts (SMoE) model with:
    /// - 8 experts per layer (each expert is ~7B parameters)
    /// - Top-2 routing (2 experts active per token)
    /// - Total ~47B parameters, but only ~13B active per token
    pub fn mixtral_8x7b() -> Self {
        Self {
            architecture: ModelArchitecture::Mixtral,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 14336, // Per expert
            num_heads: 32,
            num_kv_heads: 8, // GQA
            vocab_size: 32000,
            max_seq_len: 32768,
            rope_theta: 1000000.0,
            rms_norm_eps: 1e-5,
            sliding_window: Some(4096),
            num_experts: Some(8),
            num_experts_per_token: Some(2),
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for Mixtral 8x22B
    ///
    /// Larger MoE model with:
    /// - 8 experts per layer (each expert is ~22B parameters)
    /// - Top-2 routing
    /// - Total ~176B parameters, but only ~44B active per token
    pub fn mixtral_8x22b() -> Self {
        Self {
            architecture: ModelArchitecture::Mixtral,
            num_layers: 56,
            hidden_size: 6144,
            intermediate_size: 16384, // Per expert
            num_heads: 48,
            num_kv_heads: 8, // GQA
            vocab_size: 32768,
            max_seq_len: 65536,
            rope_theta: 1000000.0,
            rms_norm_eps: 1e-5,
            sliding_window: None, // No sliding window in 8x22B
            num_experts: Some(8),
            num_experts_per_token: Some(2),
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for Phi-3 Mini (3.8B)
    ///
    /// Phi-3 uses:
    /// - SiLU activation (same as LLaMA)
    /// - Fused QKV and gate_up projections
    /// - Standard RoPE (theta=10K)
    /// - Sliding window attention (2047)
    pub fn phi3_mini() -> Self {
        Self {
            architecture: ModelArchitecture::Phi,
            num_layers: 32,
            hidden_size: 3072,
            intermediate_size: 8192,
            num_heads: 32,
            num_kv_heads: 32, // MHA (not GQA)
            vocab_size: 32064,
            max_seq_len: 4096,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: Some(2047),
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for Gemma 2B
    ///
    /// Gemma uses:
    /// - GELU activation (not SwiGLU)
    /// - Multi-Query Attention (1 KV head)
    /// - Large vocabulary (256K)
    pub fn gemma_2b() -> Self {
        Self {
            architecture: ModelArchitecture::Gemma,
            num_layers: 18,
            hidden_size: 2048,
            intermediate_size: 16384, // 8x hidden (larger FFN)
            num_heads: 8,
            num_kv_heads: 1,    // Multi-Query Attention (MQA)
            vocab_size: 256000, // Large vocab
            max_seq_len: 8192,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Qwen2.5 0.5B (smallest)
    ///
    /// Qwen uses:
    /// - SwiGLU activation
    /// - GQA (7:1 ratio)
    /// - Extended RoPE theta (1M)
    /// - Optional attention biases
    pub fn qwen2_5_0_5b() -> Self {
        Self {
            architecture: ModelArchitecture::Qwen,
            num_layers: 24,
            hidden_size: 896,
            intermediate_size: 4864,
            num_heads: 14,
            num_kv_heads: 2, // GQA 7:1
            vocab_size: 151936,
            max_seq_len: 32768,
            rope_theta: 1000000.0, // 1M base (extended)
            rms_norm_eps: 1e-6,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Qwen2.5 1.5B
    pub fn qwen2_5_1_5b() -> Self {
        Self {
            architecture: ModelArchitecture::Qwen,
            num_layers: 28,
            hidden_size: 1536,
            intermediate_size: 8960,
            num_heads: 12,
            num_kv_heads: 2, // GQA 6:1
            vocab_size: 151936,
            max_seq_len: 32768,
            rope_theta: 1000000.0,
            rms_norm_eps: 1e-6,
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
            eos_token_id: None,
        }
    }

    // ==========================================
    // LLAMA-3 FAMILY
    // ==========================================

    /// Create metadata for LLaMA-3 8B
    ///
    /// LLaMA-3 features:
    /// - Extended vocabulary (128K tokens)
    /// - Extended RoPE theta (500K)
    /// - GQA for all sizes
    /// - 8K default context (extendable to 128K)
    pub fn llama3_8b() -> Self {
        Self {
            architecture: ModelArchitecture::Llama3,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 14336,
            num_heads: 32,
            num_kv_heads: 8,    // GQA
            vocab_size: 128256, // Extended vocab
            max_seq_len: 8192,
            rope_theta: 500000.0, // Extended RoPE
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
            eos_token_id: None,
        }
    }

    /// Create metadata for LLaMA-3 70B
    pub fn llama3_70b() -> Self {
        Self {
            architecture: ModelArchitecture::Llama3,
            num_layers: 80,
            hidden_size: 8192,
            intermediate_size: 28672,
            num_heads: 64,
            num_kv_heads: 8, // GQA
            vocab_size: 128256,
            max_seq_len: 8192,
            rope_theta: 500000.0,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for LLaMA-3.1 8B (extended context)
    pub fn llama3_1_8b() -> Self {
        Self {
            architecture: ModelArchitecture::Llama3,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 14336,
            num_heads: 32,
            num_kv_heads: 8,
            vocab_size: 128256,
            max_seq_len: 131072, // 128K context
            rope_theta: 500000.0,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for LLaMA-3.1 70B
    pub fn llama3_1_70b() -> Self {
        Self {
            architecture: ModelArchitecture::Llama3,
            num_layers: 80,
            hidden_size: 8192,
            intermediate_size: 28672,
            num_heads: 64,
            num_kv_heads: 8,
            vocab_size: 128256,
            max_seq_len: 131072,
            rope_theta: 500000.0,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for LLaMA-3.1 405B
    pub fn llama3_1_405b() -> Self {
        Self {
            architecture: ModelArchitecture::Llama3,
            num_layers: 126,
            hidden_size: 16384,
            intermediate_size: 53248,
            num_heads: 128,
            num_kv_heads: 8,
            vocab_size: 128256,
            max_seq_len: 131072,
            rope_theta: 500000.0,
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
            eos_token_id: None,
        }
    }

    // ==========================================
    // FALCON FAMILY (ALiBi-based)
    // ==========================================

    /// Create metadata for Falcon 7B
    ///
    /// Falcon features:
    /// - ALiBi positional encoding (not RoPE)
    /// - Multi-Query Attention (1 KV head)
    /// - Parallel attention/MLP computation
    pub fn falcon_7b() -> Self {
        Self {
            architecture: ModelArchitecture::Falcon,
            num_layers: 32,
            hidden_size: 4544,
            intermediate_size: 18176, // 4x hidden
            num_heads: 71,
            num_kv_heads: 1, // MQA
            vocab_size: 65024,
            max_seq_len: 2048,
            rope_theta: 0.0, // Not used (ALiBi)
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Falcon 40B
    pub fn falcon_40b() -> Self {
        Self {
            architecture: ModelArchitecture::Falcon,
            num_layers: 60,
            hidden_size: 8192,
            intermediate_size: 32768,
            num_heads: 128,
            num_kv_heads: 8, // GQA (not MQA)
            vocab_size: 65024,
            max_seq_len: 2048,
            rope_theta: 0.0,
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
            eos_token_id: None,
        }
    }

    // ==========================================
    // BLOOM (ALiBi + LayerNorm)
    // ==========================================

    /// Create metadata for BLOOM 7B
    ///
    /// BLOOM features:
    /// - ALiBi positional encoding
    /// - LayerNorm (not RMSNorm)
    /// - Large vocabulary (250K)
    pub fn bloom_7b() -> Self {
        Self {
            architecture: ModelArchitecture::Bloom,
            num_layers: 30,
            hidden_size: 4096,
            intermediate_size: 16384,
            num_heads: 32,
            num_kv_heads: 32, // MHA
            vocab_size: 250880,
            max_seq_len: 2048,
            rope_theta: 0.0,    // Not used (ALiBi)
            rms_norm_eps: 1e-5, // LayerNorm eps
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
            eos_token_id: None,
        }
    }

    /// Create metadata for BLOOM 176B
    ///
    /// The largest BLOOM model with 176 billion parameters
    pub fn bloom_176b() -> Self {
        Self {
            architecture: ModelArchitecture::Bloom,
            num_layers: 70,
            hidden_size: 14336,
            intermediate_size: 57344, // 4x hidden
            num_heads: 112,
            num_kv_heads: 112, // MHA
            vocab_size: 250880,
            max_seq_len: 2048,
            rope_theta: 0.0,    // Not used (ALiBi)
            rms_norm_eps: 1e-5, // LayerNorm eps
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
            eos_token_id: None,
        }
    }

    // ==========================================
    // GPT-NeoX (Partial RoPE)
    // ==========================================

    /// Create metadata for GPT-NeoX 20B
    ///
    /// GPT-NeoX features:
    /// - Partial RoPE (25% of dimensions)
    /// - Parallel attention/MLP computation
    /// - Fused QKV projection
    pub fn gpt_neox_20b() -> Self {
        Self {
            architecture: ModelArchitecture::GptNeoX,
            num_layers: 44,
            hidden_size: 6144,
            intermediate_size: 24576,
            num_heads: 64,
            num_kv_heads: 64, // MHA
            vocab_size: 50432,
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
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for GPT-J 6B
    pub fn gpt_j_6b() -> Self {
        Self {
            architecture: ModelArchitecture::GptJ,
            num_layers: 28,
            hidden_size: 4096,
            intermediate_size: 16384,
            num_heads: 16,
            num_kv_heads: 16,
            vocab_size: 50400,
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
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    // ==========================================
    // DEEPSEEK FAMILY (MLA + Fine-grained MoE)
    // ==========================================

    /// Create metadata for DeepSeek-V2-Lite (16B active, 236B total)
    ///
    /// DeepSeek-V2 features:
    /// - Multi-head Latent Attention (MLA) for KV cache compression
    /// - Fine-grained MoE with 64 experts + 2 shared experts
    /// - First layer is dense, rest are MoE
    pub fn deepseek_v2_lite() -> Self {
        Self {
            architecture: ModelArchitecture::DeepSeekV2,
            num_layers: 27,
            hidden_size: 2048,
            intermediate_size: 10944, // Per expert
            num_heads: 16,
            num_kv_heads: 16, // Before MLA compression
            vocab_size: 102400,
            max_seq_len: 163840, // 160K context
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            sliding_window: None,
            num_experts: Some(64),
            num_experts_per_token: Some(6),
            kv_lora_rank: Some(512),
            q_lora_rank: Some(1536),
            num_shared_experts: Some(2),
            first_moe_layer: Some(1),
            routed_scaling_factor: Some(1.0),
            rope_head_dim: Some(64),
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for DeepSeek-V2 (21B active, 236B total)
    ///
    /// Note: num_heads is set such that head_dim (hidden/num_heads) = 128,
    /// which must be > rope_head_dim for MLA to work correctly.
    pub fn deepseek_v2() -> Self {
        Self {
            architecture: ModelArchitecture::DeepSeekV2,
            num_layers: 60,
            hidden_size: 5120,
            intermediate_size: 12288, // Per expert
            num_heads: 40,            // 5120/40 = 128 head_dim > 64 rope_head_dim
            num_kv_heads: 40,
            vocab_size: 102400,
            max_seq_len: 163840,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            sliding_window: None,
            num_experts: Some(160),
            num_experts_per_token: Some(6),
            kv_lora_rank: Some(512),
            q_lora_rank: Some(1536),
            num_shared_experts: Some(2),
            first_moe_layer: Some(1),
            routed_scaling_factor: Some(1.0),
            rope_head_dim: Some(64),
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for DeepSeek-V3 (37B active, 671B total)
    ///
    /// DeepSeek-V3 improvements:
    /// - Auxiliary-loss-free load balancing
    /// - Multi-token prediction
    /// - 256 routed experts + 1 shared expert
    ///
    /// Note: num_heads is set such that head_dim (hidden/num_heads) = 128,
    /// which must be > rope_head_dim for MLA to work correctly.
    pub fn deepseek_v3() -> Self {
        Self {
            architecture: ModelArchitecture::DeepSeekV3,
            num_layers: 61,
            hidden_size: 7168,
            intermediate_size: 18432, // Per expert
            num_heads: 56,            // 7168/56 = 128 head_dim > 64 rope_head_dim
            num_kv_heads: 56,
            vocab_size: 129280,
            max_seq_len: 163840,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            sliding_window: None,
            num_experts: Some(256),
            num_experts_per_token: Some(8),
            kv_lora_rank: Some(512),
            q_lora_rank: Some(1536),
            num_shared_experts: Some(1),
            first_moe_layer: Some(1),
            routed_scaling_factor: Some(2.5), // V3 uses higher scaling
            rope_head_dim: Some(64),
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    // ==========================================
    // COMMAND-R FAMILY (Cohere)
    // ==========================================

    /// Create metadata for Command-R (35B)
    ///
    /// Command-R features:
    /// - Sliding window attention interleaved with global attention
    /// - Global attention every 4th layer
    /// - 128K context length
    /// - 256K vocabulary
    pub fn command_r() -> Self {
        Self {
            architecture: ModelArchitecture::CommandR,
            num_layers: 40,
            hidden_size: 8192,
            intermediate_size: 22528,
            num_heads: 64,
            num_kv_heads: 8, // GQA
            vocab_size: 256000,
            max_seq_len: 131072, // 128K context
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: Some(4096), // Sliding window for non-global layers
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for Command-R+ (104B)
    pub fn command_r_plus() -> Self {
        Self {
            architecture: ModelArchitecture::CommandR,
            num_layers: 64,
            hidden_size: 12288,
            intermediate_size: 33792,
            num_heads: 96,
            num_kv_heads: 8, // GQA
            vocab_size: 256000,
            max_seq_len: 131072, // 128K context
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: Some(4096),
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    // ==========================================
    // CODELLAMA FAMILY (Code-specialized LLaMA)
    // ==========================================

    /// Create metadata for CodeLlama 7B
    ///
    /// CodeLlama features:
    /// - Based on LLaMA-2 with extended context (16K)
    /// - High RoPE theta (1M) for long context
    /// - Infilling capability
    pub fn codellama_7b() -> Self {
        Self {
            architecture: ModelArchitecture::CodeLlama,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 11008,
            num_heads: 32,
            num_kv_heads: 32,
            vocab_size: 32016,     // Slightly extended for code tokens
            max_seq_len: 16384,    // 16K context
            rope_theta: 1000000.0, // 1M for extended context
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
            eos_token_id: None,
        }
    }

    /// Create metadata for CodeLlama 13B
    pub fn codellama_13b() -> Self {
        Self {
            architecture: ModelArchitecture::CodeLlama,
            num_layers: 40,
            hidden_size: 5120,
            intermediate_size: 13824,
            num_heads: 40,
            num_kv_heads: 40,
            vocab_size: 32016,
            max_seq_len: 16384,
            rope_theta: 1000000.0,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for CodeLlama 34B
    pub fn codellama_34b() -> Self {
        Self {
            architecture: ModelArchitecture::CodeLlama,
            num_layers: 48,
            hidden_size: 8192,
            intermediate_size: 22016,
            num_heads: 64,
            num_kv_heads: 8, // GQA
            vocab_size: 32016,
            max_seq_len: 16384,
            rope_theta: 1000000.0,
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
            eos_token_id: None,
        }
    }

    // ==========================================
    // YI FAMILY (High-performance Chinese-English)
    // ==========================================

    /// Create metadata for Yi 6B
    ///
    /// Yi features:
    /// - Very high RoPE theta (5M)
    /// - GQA for efficiency
    /// - Long context (200K possible)
    pub fn yi_6b() -> Self {
        Self {
            architecture: ModelArchitecture::Yi,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 11008,
            num_heads: 32,
            num_kv_heads: 4, // GQA 8:1
            vocab_size: 64000,
            max_seq_len: 4096,
            rope_theta: 5000000.0, // 5M for very long context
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Yi 34B
    pub fn yi_34b() -> Self {
        Self {
            architecture: ModelArchitecture::Yi,
            num_layers: 60,
            hidden_size: 7168,
            intermediate_size: 20480,
            num_heads: 56,
            num_kv_heads: 8, // GQA 7:1
            vocab_size: 64000,
            max_seq_len: 4096,
            rope_theta: 5000000.0,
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
            eos_token_id: None,
        }
    }

    // ==========================================
    // STARCODER FAMILY (Code generation)
    // ==========================================

    /// Create metadata for StarCoder 15.5B
    ///
    /// StarCoder features:
    /// - Multi-Query Attention (1 KV head)
    /// - GELU activation
    /// - 8K context length
    pub fn starcoder_15b() -> Self {
        Self {
            architecture: ModelArchitecture::StarCoder,
            num_layers: 40,
            hidden_size: 6144,
            intermediate_size: 24576, // 4x hidden
            num_heads: 48,
            num_kv_heads: 1, // MQA
            vocab_size: 49152,
            max_seq_len: 8192,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for StarCoder2 3B
    pub fn starcoder2_3b() -> Self {
        Self {
            architecture: ModelArchitecture::StarCoder,
            num_layers: 30,
            hidden_size: 2560,
            intermediate_size: 10240,
            num_heads: 32,
            num_kv_heads: 2, // GQA 16:1
            vocab_size: 49152,
            max_seq_len: 16384, // Extended context
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: Some(4096),
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for StarCoder2 7B
    pub fn starcoder2_7b() -> Self {
        Self {
            architecture: ModelArchitecture::StarCoder,
            num_layers: 32,
            hidden_size: 4608,
            intermediate_size: 18432,
            num_heads: 36,
            num_kv_heads: 4, // GQA 9:1
            vocab_size: 49152,
            max_seq_len: 16384,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: Some(4096),
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    // ==========================================
    // MPT FAMILY (MosaicML)
    // ==========================================

    /// Create metadata for MPT 7B
    ///
    /// MPT features:
    /// - ALiBi positional encoding
    /// - No attention biases
    /// - Optional prefix LM mode
    pub fn mpt_7b() -> Self {
        Self {
            architecture: ModelArchitecture::Mpt,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 16384, // 4x hidden
            num_heads: 32,
            num_kv_heads: 32, // MHA
            vocab_size: 50432,
            max_seq_len: 2048,
            rope_theta: 0.0, // Not used (ALiBi)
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
            eos_token_id: None,
        }
    }

    /// Create metadata for MPT 30B
    pub fn mpt_30b() -> Self {
        Self {
            architecture: ModelArchitecture::Mpt,
            num_layers: 48,
            hidden_size: 7168,
            intermediate_size: 28672,
            num_heads: 64,
            num_kv_heads: 8, // GQA
            vocab_size: 50432,
            max_seq_len: 8192,
            rope_theta: 0.0, // ALiBi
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
            eos_token_id: None,
        }
    }

    // ==========================================
    // STABLELM FAMILY
    // ==========================================

    /// Create metadata for StableLM 3B
    ///
    /// StableLM features:
    /// - Partial RoPE (like GPT-NeoX)
    /// - Can use parallel or sequential attention/MLP
    pub fn stablelm_3b() -> Self {
        Self {
            architecture: ModelArchitecture::StableLM,
            num_layers: 32,
            hidden_size: 2560,
            intermediate_size: 6912,
            num_heads: 32,
            num_kv_heads: 32,
            vocab_size: 50304,
            max_seq_len: 4096,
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
            eos_token_id: None,
        }
    }

    // ==========================================
    // BAICHUAN FAMILY (Chinese-English)
    // ==========================================

    /// Create metadata for Baichuan 7B
    ///
    /// Baichuan-1 uses RoPE (like LLaMA)
    pub fn baichuan_7b() -> Self {
        Self {
            architecture: ModelArchitecture::Baichuan,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 11008,
            num_heads: 32,
            num_kv_heads: 32,
            vocab_size: 64000,
            max_seq_len: 4096,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Baichuan2 13B
    ///
    /// Baichuan-2 uses ALiBi (like BLOOM)
    pub fn baichuan2_13b() -> Self {
        Self {
            architecture: ModelArchitecture::Baichuan,
            num_layers: 40,
            hidden_size: 5120,
            intermediate_size: 13696,
            num_heads: 40,
            num_kv_heads: 40,
            vocab_size: 125696,
            max_seq_len: 4096,
            rope_theta: 0.0, // ALiBi
            rms_norm_eps: 1e-6,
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
            eos_token_id: None,
        }
    }

    // ==========================================
    // MAMBA FAMILY (State-Space Models)
    // ==========================================

    /// Create metadata for Mamba 130M
    ///
    /// Mamba features:
    /// - Selective State-Space Model (S6)
    /// - O(L) complexity vs O(L^2) for transformers
    /// - No attention mechanism
    pub fn mamba_130m() -> Self {
        Self {
            architecture: ModelArchitecture::Mamba,
            num_layers: 24,
            hidden_size: 768,
            intermediate_size: 1536, // d_inner = 2 * d_model
            num_heads: 1,            // Not used (no attention)
            num_kv_heads: 1,
            vocab_size: 50280,
            max_seq_len: 2048,
            rope_theta: 0.0, // Not used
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Mamba 1.4B
    pub fn mamba_1_4b() -> Self {
        Self {
            architecture: ModelArchitecture::Mamba,
            num_layers: 48,
            hidden_size: 2048,
            intermediate_size: 4096, // d_inner = 2 * d_model
            num_heads: 1,
            num_kv_heads: 1,
            vocab_size: 50280,
            max_seq_len: 2048,
            rope_theta: 0.0,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Mamba 2.8B
    pub fn mamba_2_8b() -> Self {
        Self {
            architecture: ModelArchitecture::Mamba,
            num_layers: 64,
            hidden_size: 2560,
            intermediate_size: 5120,
            num_heads: 1,
            num_kv_heads: 1,
            vocab_size: 50280,
            max_seq_len: 2048,
            rope_theta: 0.0,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Mamba-2 2.7B
    ///
    /// Mamba-2 features:
    /// - Structured State-Space Duality (SSD)
    /// - Head structure for GPU parallelism
    /// - Chunked scan algorithm
    pub fn mamba2_2_7b() -> Self {
        Self {
            architecture: ModelArchitecture::Mamba2,
            num_layers: 64,
            hidden_size: 2560,
            intermediate_size: 5120,
            num_heads: 64, // Used for SSD head structure
            num_kv_heads: 64,
            vocab_size: 50280,
            max_seq_len: 4096,
            rope_theta: 0.0,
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
            eos_token_id: None,
        }
    }

    // ==========================================
    // MODERN MODEL METADATA (2024-2025)
    // ==========================================

    /// Create metadata for Qwen-2.5 7B
    pub fn qwen25_7b() -> Self {
        Self {
            architecture: ModelArchitecture::Qwen25,
            num_layers: 28,
            hidden_size: 3584,
            intermediate_size: 18944,
            num_heads: 28,
            num_kv_heads: 4,
            vocab_size: 152064,
            max_seq_len: 131072,
            rope_theta: 1000000.0,
            rms_norm_eps: 1e-6,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Qwen-2.5 72B
    pub fn qwen25_72b() -> Self {
        Self {
            architecture: ModelArchitecture::Qwen25,
            num_layers: 80,
            hidden_size: 8192,
            intermediate_size: 29568,
            num_heads: 64,
            num_kv_heads: 8,
            vocab_size: 152064,
            max_seq_len: 131072,
            rope_theta: 1000000.0,
            rms_norm_eps: 1e-6,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Qwen-2.5-MoE 57B (A14B)
    ///
    /// Qwen-2.5 MoE: 57B total, ~14B active per token
    pub fn qwen25_moe_57b_a14b() -> Self {
        Self {
            architecture: ModelArchitecture::Qwen25,
            num_layers: 28,
            hidden_size: 3584,
            intermediate_size: 2560,
            num_heads: 28,
            num_kv_heads: 4,
            vocab_size: 151936,
            max_seq_len: 131072,
            rope_theta: 1000000.0,
            rms_norm_eps: 1e-6,
            sliding_window: None,
            num_experts: Some(64),
            num_experts_per_token: Some(8),
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for Llama-4 Scout (109B total, 17B active)
    ///
    /// Llama-4 uses MoE with 128 experts, 16 active per token
    pub fn llama4_scout() -> Self {
        Self {
            architecture: ModelArchitecture::Llama4,
            num_layers: 48,
            hidden_size: 5120,
            intermediate_size: 17408,
            num_heads: 40,
            num_kv_heads: 8,
            vocab_size: 202048,
            max_seq_len: 1048576,
            rope_theta: 500000.0,
            rms_norm_eps: 1e-5,
            sliding_window: None,
            num_experts: Some(128),
            num_experts_per_token: Some(16),
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: Some(1),
            first_moe_layer: Some(0),
            routed_scaling_factor: Some(0.5),
            rope_head_dim: None,
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for Granite-3.0 8B (IBM)
    ///
    /// Dense transformer with GQA, SwiGLU
    pub fn granite_8b() -> Self {
        Self {
            architecture: ModelArchitecture::Granite,
            num_layers: 40,
            hidden_size: 4096,
            intermediate_size: 14336,
            num_heads: 32,
            num_kv_heads: 8,
            vocab_size: 49152,
            max_seq_len: 8192,
            rope_theta: 500000.0,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Gemma-2 9B
    ///
    /// Gemma-2 alternates sliding window and global attention per layer
    /// Uses GeGLU and knowledge distillation
    pub fn gemma2_9b() -> Self {
        Self {
            architecture: ModelArchitecture::Gemma2,
            num_layers: 42,
            hidden_size: 3584,
            intermediate_size: 14336,
            num_heads: 16,
            num_kv_heads: 2,
            vocab_size: 256000,
            max_seq_len: 8192,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            sliding_window: Some(4096),
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for Gemma-2 27B
    pub fn gemma2_27b() -> Self {
        Self {
            architecture: ModelArchitecture::Gemma2,
            num_layers: 46,
            hidden_size: 4608,
            intermediate_size: 36864,
            num_heads: 32,
            num_kv_heads: 4,
            vocab_size: 256000,
            max_seq_len: 8192,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            sliding_window: Some(4096),
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for Phi-4 (14B)
    pub fn phi4_14b() -> Self {
        Self {
            architecture: ModelArchitecture::Phi4,
            num_layers: 40,
            hidden_size: 5120,
            intermediate_size: 17920,
            num_heads: 40,
            num_kv_heads: 10,
            vocab_size: 100352,
            max_seq_len: 16384,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Whisper-base (audio)
    pub fn whisper_base() -> Self {
        Self {
            architecture: ModelArchitecture::Whisper,
            num_layers: 6,
            hidden_size: 512,
            intermediate_size: 2048,
            num_heads: 8,
            num_kv_heads: 8,
            vocab_size: 51865,
            max_seq_len: 1500,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Mistral Small v0.3 (24B)
    pub fn mistral_small_v03_24b() -> Self {
        Self {
            architecture: ModelArchitecture::MistralV03,
            num_layers: 40,
            hidden_size: 5120,
            intermediate_size: 32768,
            num_heads: 32,
            num_kv_heads: 8,
            vocab_size: 32768,
            max_seq_len: 131072,
            rope_theta: 100000000.0,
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
            eos_token_id: None,
        }
    }

    /// Create metadata for Pixtral 12B (multimodal)
    pub fn pixtral_12b() -> Self {
        Self {
            architecture: ModelArchitecture::Pixtral,
            num_layers: 40,
            hidden_size: 5120,
            intermediate_size: 14336,
            num_heads: 32,
            num_kv_heads: 8,
            vocab_size: 32000,
            max_seq_len: 131072,
            rope_theta: 100000000.0,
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
            eos_token_id: None,
        }
    }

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
}
