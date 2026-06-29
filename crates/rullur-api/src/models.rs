//! API request and response models
//!
//! Compatible with OpenAI, vLLM, and SGLang APIs.

use serde::{Deserialize, Serialize};

/// Maximum prompt length in characters
pub const MAX_PROMPT_LENGTH: usize = 128_000;

/// Maximum number of tokens to generate
pub const MAX_TOKENS_LIMIT: usize = 16_384;

/// Maximum number of completions to generate
pub const MAX_N_COMPLETIONS: usize = 10;

/// Maximum number of messages in a chat request
pub const MAX_MESSAGES: usize = 100;

/// Maximum number of stop sequences
pub const MAX_STOP_SEQUENCES: usize = 10;

/// Validation error for request parameters
#[derive(Debug, Clone)]
pub struct ValidationError {
    pub field: String,
    pub message: String,
}

impl std::fmt::Display for ValidationError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}: {}", self.field, self.message)
    }
}

impl std::error::Error for ValidationError {}

/// OpenAI-compatible completion request
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct CompletionRequest {
    /// Model name
    pub model: String,

    /// Prompt(s)
    #[serde(default)]
    pub prompt: PromptInput,

    /// Maximum tokens to generate
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,

    /// Sampling temperature
    #[serde(default = "default_temperature")]
    pub temperature: f32,

    /// Top-p sampling
    #[serde(default = "default_top_p")]
    pub top_p: f32,

    /// Top-k sampling
    #[serde(default)]
    pub top_k: Option<usize>,

    /// Number of completions
    #[serde(default = "default_n")]
    pub n: usize,

    /// Stream responses
    #[serde(default)]
    pub stream: bool,

    /// Stop sequences
    #[serde(default)]
    pub stop: Option<Vec<String>>,

    /// Presence penalty
    #[serde(default)]
    pub presence_penalty: f32,

    /// Frequency penalty
    #[serde(default)]
    pub frequency_penalty: f32,

    /// User identifier
    #[serde(default)]
    pub user: Option<String>,

    /// Regex constraint for structured generation (SGLang-style)
    #[serde(default)]
    pub regex: Option<String>,

    /// JSON schema constraint for structured generation
    #[serde(default)]
    pub json_schema: Option<serde_json::Value>,

    /// Number of top logprobs to return per token (0 = disabled)
    #[serde(default)]
    pub logprobs: Option<usize>,

    /// Stream options (e.g. include_usage)
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,

    /// LoRA adapter name to use for this generation
    #[serde(default)]
    pub lora_adapter: Option<String>,
}

/// Prompt input (can be string or list of strings)
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum PromptInput {
    Single(String),
    Multiple(Vec<String>),
}

impl Default for PromptInput {
    fn default() -> Self {
        PromptInput::Single(String::new())
    }
}

impl CompletionRequest {
    /// Validate the request parameters
    pub fn validate(&self) -> Result<(), ValidationError> {
        // Validate prompt is not empty
        match &self.prompt {
            PromptInput::Single(p) if p.is_empty() => {
                return Err(ValidationError {
                    field: "prompt".to_string(),
                    message: "Prompt is required and must not be empty".to_string(),
                });
            }
            PromptInput::Multiple(prompts) if prompts.is_empty() => {
                return Err(ValidationError {
                    field: "prompt".to_string(),
                    message: "Prompt list must not be empty".to_string(),
                });
            }
            _ => {}
        }
        // Validate prompt length
        match &self.prompt {
            PromptInput::Single(p) if p.len() > MAX_PROMPT_LENGTH => {
                return Err(ValidationError {
                    field: "prompt".to_string(),
                    message: format!(
                        "Prompt exceeds maximum length of {} characters",
                        MAX_PROMPT_LENGTH
                    ),
                });
            }
            PromptInput::Multiple(prompts) => {
                for (i, p) in prompts.iter().enumerate() {
                    if p.len() > MAX_PROMPT_LENGTH {
                        return Err(ValidationError {
                            field: format!("prompt[{}]", i),
                            message: format!(
                                "Prompt exceeds maximum length of {} characters",
                                MAX_PROMPT_LENGTH
                            ),
                        });
                    }
                }
            }
            _ => {}
        }

        // Validate max_tokens
        if self.max_tokens > MAX_TOKENS_LIMIT {
            return Err(ValidationError {
                field: "max_tokens".to_string(),
                message: format!("max_tokens exceeds limit of {}", MAX_TOKENS_LIMIT),
            });
        }

        // Validate n
        if self.n > MAX_N_COMPLETIONS {
            return Err(ValidationError {
                field: "n".to_string(),
                message: format!("n exceeds limit of {}", MAX_N_COMPLETIONS),
            });
        }

        // Validate stop sequences
        if let Some(ref stops) = self.stop {
            if stops.len() > MAX_STOP_SEQUENCES {
                return Err(ValidationError {
                    field: "stop".to_string(),
                    message: format!(
                        "Number of stop sequences exceeds limit of {}",
                        MAX_STOP_SEQUENCES
                    ),
                });
            }
        }

        // Validate temperature
        if self.temperature < 0.0 || self.temperature > 2.0 {
            return Err(ValidationError {
                field: "temperature".to_string(),
                message: "temperature must be between 0.0 and 2.0".to_string(),
            });
        }

        // Validate top_p
        if self.top_p < 0.0 || self.top_p > 1.0 {
            return Err(ValidationError {
                field: "top_p".to_string(),
                message: "top_p must be between 0.0 and 1.0".to_string(),
            });
        }

        Ok(())
    }

    /// Build a constraint from the request's regex/json_schema fields
    pub fn build_constraint(
        &self,
        _vocab: &rullur_executor::Vocabulary,
    ) -> Option<rullur_executor::ConstraintType> {
        if let Some(ref regex_pattern) = self.regex {
            if let Ok(regex) = regex::Regex::new(regex_pattern) {
                return Some(rullur_executor::ConstraintType::Regex(std::sync::Arc::new(
                    regex,
                )));
            }
        }
        if let Some(ref schema) = self.json_schema {
            return Some(rullur_executor::ConstraintType::JsonSchema(schema.clone()));
        }
        None
    }
}

/// OpenAI-compatible completion response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<CompletionChoice>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct CompletionChoice {
    pub text: String,
    pub index: usize,
    pub logprobs: Option<serde_json::Value>,
    pub finish_reason: Option<String>,
}

/// Chat completion request (OpenAI format)
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct ChatCompletionRequest {
    pub model: String,
    pub messages: Vec<ChatMessage>,

    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,

    #[serde(default = "default_temperature")]
    pub temperature: f32,

    #[serde(default = "default_top_p")]
    pub top_p: f32,

    #[serde(default)]
    pub top_k: Option<usize>,

    #[serde(default = "default_n")]
    pub n: usize,

    #[serde(default)]
    pub stream: bool,

    #[serde(default)]
    pub stop: Option<Vec<String>>,

    #[serde(default)]
    pub presence_penalty: f32,

    #[serde(default)]
    pub frequency_penalty: f32,

    #[serde(default)]
    pub user: Option<String>,

    /// Regex constraint for structured generation (SGLang-style)
    #[serde(default)]
    pub regex: Option<String>,

    /// JSON schema constraint for structured generation
    #[serde(default)]
    pub json_schema: Option<serde_json::Value>,

    /// Functions available for the model to call (OpenAI-compatible)
    #[serde(default)]
    pub functions: Option<Vec<crate::function_calling::FunctionDefinition>>,

    /// Controls how functions are called
    #[serde(default)]
    pub function_call: Option<crate::function_calling::FunctionCallMode>,

    /// Number of top logprobs to return per token (0 = disabled)
    #[serde(default)]
    pub logprobs: Option<usize>,

    /// Stream options (e.g. include_usage)
    #[serde(default)]
    pub stream_options: Option<StreamOptions>,

    /// LoRA adapter name to use for this generation
    #[serde(default)]
    pub lora_adapter: Option<String>,
}

impl ChatCompletionRequest {
    /// Validate the request parameters
    pub fn validate(&self) -> Result<(), ValidationError> {
        // Validate messages count
        if self.messages.is_empty() {
            return Err(ValidationError {
                field: "messages".to_string(),
                message: "Messages list cannot be empty".to_string(),
            });
        }

        if self.messages.len() > MAX_MESSAGES {
            return Err(ValidationError {
                field: "messages".to_string(),
                message: format!("Number of messages exceeds limit of {}", MAX_MESSAGES),
            });
        }

        // Validate each message content length
        for (i, msg) in self.messages.iter().enumerate() {
            if msg.content.len() > MAX_PROMPT_LENGTH {
                return Err(ValidationError {
                    field: format!("messages[{}].content", i),
                    message: format!(
                        "Message content exceeds maximum length of {} characters",
                        MAX_PROMPT_LENGTH
                    ),
                });
            }
        }

        // Validate max_tokens
        if self.max_tokens > MAX_TOKENS_LIMIT {
            return Err(ValidationError {
                field: "max_tokens".to_string(),
                message: format!("max_tokens exceeds limit of {}", MAX_TOKENS_LIMIT),
            });
        }

        // Validate n
        if self.n > MAX_N_COMPLETIONS {
            return Err(ValidationError {
                field: "n".to_string(),
                message: format!("n exceeds limit of {}", MAX_N_COMPLETIONS),
            });
        }

        // Validate stop sequences
        if let Some(ref stops) = self.stop {
            if stops.len() > MAX_STOP_SEQUENCES {
                return Err(ValidationError {
                    field: "stop".to_string(),
                    message: format!(
                        "Number of stop sequences exceeds limit of {}",
                        MAX_STOP_SEQUENCES
                    ),
                });
            }
        }

        // Validate temperature
        if self.temperature < 0.0 || self.temperature > 2.0 {
            return Err(ValidationError {
                field: "temperature".to_string(),
                message: "temperature must be between 0.0 and 2.0".to_string(),
            });
        }

        // Validate top_p
        if self.top_p < 0.0 || self.top_p > 1.0 {
            return Err(ValidationError {
                field: "top_p".to_string(),
                message: "top_p must be between 0.0 and 1.0".to_string(),
            });
        }

        Ok(())
    }

    /// Build a constraint from the request's regex/json_schema fields
    pub fn build_constraint(
        &self,
        _vocab: &rullur_executor::Vocabulary,
    ) -> Option<rullur_executor::ConstraintType> {
        if let Some(ref regex_pattern) = self.regex {
            if let Ok(regex) = regex::Regex::new(regex_pattern) {
                return Some(rullur_executor::ConstraintType::Regex(std::sync::Arc::new(
                    regex,
                )));
            }
        }
        if let Some(ref schema) = self.json_schema {
            return Some(rullur_executor::ConstraintType::JsonSchema(schema.clone()));
        }
        None
    }
}

#[derive(Debug, Clone, Deserialize, Serialize, PartialEq)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,

    #[serde(skip_serializing_if = "Option::is_none")]
    pub name: Option<String>,

    /// Function call (for function calling support)
    #[serde(skip_serializing_if = "Option::is_none")]
    pub function_call: Option<FunctionCall>,
}

/// Function call in a chat message
#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
pub struct FunctionCall {
    pub name: String,
    pub arguments: String, // JSON string
}

/// Chat completion response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionResponse {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub model: String,
    pub choices: Vec<ChatCompletionChoice>,
    pub usage: Usage,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ChatCompletionChoice {
    pub index: usize,
    pub message: ChatMessage,
    pub logprobs: Option<serde_json::Value>,
    pub finish_reason: Option<String>,
}

/// Token usage statistics
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct Usage {
    pub prompt_tokens: usize,
    pub completion_tokens: usize,
    pub total_tokens: usize,
}

/// vLLM-style generate request
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct GenerateRequest {
    /// Prompt text
    pub prompt: String,

    /// Sampling parameters
    #[serde(flatten)]
    pub sampling_params: SamplingParams,

    /// Request ID
    #[serde(default)]
    pub request_id: Option<String>,
}

#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SamplingParams {
    #[serde(default = "default_max_tokens")]
    pub max_tokens: usize,

    #[serde(default = "default_temperature")]
    pub temperature: f32,

    #[serde(default = "default_top_p")]
    pub top_p: f32,

    #[serde(default)]
    pub top_k: Option<usize>,

    #[serde(default = "default_n")]
    pub n: usize,

    #[serde(default)]
    pub best_of: Option<usize>,

    #[serde(default)]
    pub use_beam_search: bool,

    #[serde(default)]
    pub stop: Option<Vec<String>>,

    #[serde(default)]
    pub ignore_eos: bool,

    #[serde(default)]
    pub logprobs: Option<usize>,

    /// Constraint for structured generation (derived from regex/json_schema fields)
    #[serde(skip)]
    pub constraint: Option<rullur_executor::ConstraintType>,

    /// LoRA adapter name to use for this generation
    #[serde(default)]
    pub lora_adapter: Option<String>,
}

impl Default for SamplingParams {
    fn default() -> Self {
        Self {
            max_tokens: default_max_tokens(),
            temperature: default_temperature(),
            top_p: default_top_p(),
            top_k: None,
            n: default_n(),
            best_of: None,
            use_beam_search: false,
            stop: None,
            ignore_eos: false,
            logprobs: None,
            constraint: None,
            lora_adapter: None,
        }
    }
}

/// LoRA adapter load request
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LoRALoadRequest {
    /// Path to the LoRA adapter directory
    pub path: String,
}

/// LoRA adapter load response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoRALoadResponse {
    /// Name of the loaded adapter
    pub adapter_name: String,
    /// Whether the load succeeded
    pub success: bool,
    /// Error message if load failed
    pub error: Option<String>,
}

/// LoRA adapter unload request
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LoRAUnloadRequest {
    /// Name of the adapter to unload
    pub adapter_name: String,
}

/// LoRA adapter unload response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoRAUnloadResponse {
    /// Whether the unload succeeded
    pub success: bool,
}

/// LoRA adapter activation request
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct LoRAActivateRequest {
    /// Name of the adapter to activate
    pub adapter_name: String,
}

/// LoRA adapter activation response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoRAActivateResponse {
    /// Whether the activation succeeded
    pub success: bool,
    /// Error message if activation failed
    pub error: Option<String>,
}

/// LoRA adapter list response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LoRAListResponse {
    /// Names of all registered adapters
    pub adapters: Vec<String>,
    /// Currently active adapter (if any)
    pub active_adapter: Option<String>,
}

/// vLLM-style generate response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateResponse {
    pub request_id: String,
    pub outputs: Vec<GenerateOutput>,
    pub prompt_tokens: usize,
    pub generation_time: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize, Default)]
pub struct GenerateOutput {
    pub text: String,
    pub tokens: Vec<u32>,
    pub finish_reason: Option<String>,
    pub logprobs: Option<Vec<f32>>,
}

/// Model information
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelInfo {
    pub id: String,
    pub object: String,
    pub created: u64,
    pub owned_by: String,
}

/// Embedding request (OpenAI /v1/embeddings compatible)
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct EmbeddingRequest {
    /// Model name
    pub model: String,

    /// Input text(s) to embed
    pub input: EmbeddingInput,

    /// Encoding format: "float" or "base64"
    #[serde(default = "default_embedding_encoding_format")]
    pub encoding_format: String,

    /// Dimensions for Matryoshka embeddings (optional)
    #[serde(default)]
    pub dimensions: Option<usize>,
}

/// Input for embedding requests (string or list of strings)
#[derive(Debug, Clone, Deserialize, Serialize)]
#[serde(untagged)]
pub enum EmbeddingInput {
    Single(String),
    Multiple(Vec<String>),
}

/// Embedding response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingResponse {
    pub object: String,
    pub data: Vec<EmbeddingData>,
    pub model: String,
    pub usage: EmbeddingUsage,
}

/// Single embedding data
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingData {
    pub object: String,
    pub embedding: Vec<f32>,
    pub index: usize,
}

/// Embedding token usage
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct EmbeddingUsage {
    pub prompt_tokens: usize,
    pub total_tokens: usize,
}

fn default_embedding_encoding_format() -> String {
    "float".to_string()
}

/// Health check response (liveness).
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub version: String,
    pub model_loaded: bool,
}

/// Readiness response — richer than liveness; carries the signals an
/// orchestrator (vast.ai bench runner, k8s probe, etc.) needs to decide
/// whether to start sending real traffic. The "fallback_count" field is
/// the v1 production-gate observable: a non-zero value means CUDA serving
/// silently fell back to a host bridge.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ReadyResponse {
    pub ready: bool,
    pub status: String,
    pub version: String,
    pub model_loaded: bool,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub backend: Option<String>,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub model: Option<String>,
    /// Free GPU memory in MB at the time of the probe.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_memory_available_mb: Option<u64>,
    /// Total GPU memory in MB.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub gpu_memory_total_mb: Option<u64>,
    /// Aggregate CUDA fallback count. Must stay at 0 for v1 production.
    pub fallback_count: u64,
    /// Per-op fallback breakdown (only included when non-zero).
    #[serde(skip_serializing_if = "std::collections::HashMap::is_empty")]
    pub fallbacks_by_op: std::collections::HashMap<String, u64>,
}

/// Stream options for SSE streaming
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct StreamOptions {
    /// Include usage statistics in the final stream chunk
    #[serde(default)]
    pub include_usage: bool,
}

/// Metrics response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MetricsResponse {
    pub num_requests_running: usize,
    pub num_requests_waiting: usize,
    pub num_requests_completed: u64,
    pub num_requests_failed: u64,
    pub avg_generation_time: f64,
    pub avg_tokens_per_second: f64,
    pub gpu_cache_usage: f32,
}

// Default values
fn default_max_tokens() -> usize {
    16
}

fn default_temperature() -> f32 {
    1.0
}

fn default_top_p() -> f32 {
    1.0
}

fn default_n() -> usize {
    1
}

#[cfg(test)]
mod tests {
    use super::*;
    use rullur_executor::Vocabulary;
    use serde_json::json;

    fn test_vocab() -> Vocabulary {
        Vocabulary::new(vec![
            "<unk>".to_string(),
            "<s>".to_string(),
            "</s>".to_string(),
            "a".to_string(),
            "b".to_string(),
            "c".to_string(),
            "{".to_string(),
            "}".to_string(),
            "\"".to_string(),
            ":".to_string(),
            ",".to_string(),
            "0".to_string(),
            "1".to_string(),
            " ".to_string(),
        ])
    }

    #[test]
    fn test_build_constraint_regex() {
        let vocab = test_vocab();
        let req = CompletionRequest {
            model: "test".to_string(),
            prompt: PromptInput::Single("hello".to_string()),
            max_tokens: 10,
            temperature: 1.0,
            top_p: 1.0,
            top_k: None,
            n: 1,
            stream: false,
            stop: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            user: None,
            regex: Some(r"^[a-z]+$".to_string()),
            json_schema: None,
            logprobs: None,
            stream_options: None,
            lora_adapter: None,
        };

        let constraint = req.build_constraint(&vocab);
        assert!(
            constraint.is_some(),
            "build_constraint should return Some for valid regex"
        );
        assert!(
            matches!(constraint, Some(rullur_executor::ConstraintType::Regex(_))),
            "constraint should be Regex variant"
        );
    }

    #[test]
    fn test_build_constraint_json_schema() {
        let vocab = test_vocab();
        let req = CompletionRequest {
            model: "test".to_string(),
            prompt: PromptInput::Single("hello".to_string()),
            max_tokens: 10,
            temperature: 1.0,
            top_p: 1.0,
            top_k: None,
            n: 1,
            stream: false,
            stop: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            user: None,
            regex: None,
            json_schema: Some(json!({"type": "object"})),
            logprobs: None,
            stream_options: None,
            lora_adapter: None,
        };

        let constraint = req.build_constraint(&vocab);
        assert!(
            constraint.is_some(),
            "build_constraint should return Some for json_schema"
        );
        assert!(
            matches!(
                constraint,
                Some(rullur_executor::ConstraintType::JsonSchema(_))
            ),
            "constraint should be JsonSchema variant"
        );
    }

    #[test]
    fn test_build_constraint_none() {
        let vocab = test_vocab();
        let req = CompletionRequest {
            model: "test".to_string(),
            prompt: PromptInput::Single("hello".to_string()),
            max_tokens: 10,
            temperature: 1.0,
            top_p: 1.0,
            top_k: None,
            n: 1,
            stream: false,
            stop: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            user: None,
            regex: None,
            json_schema: None,
            logprobs: None,
            stream_options: None,
            lora_adapter: None,
        };

        let constraint = req.build_constraint(&vocab);
        assert!(
            constraint.is_none(),
            "build_constraint should return None when no constraint fields are set"
        );
    }

    #[test]
    fn test_build_constraint_invalid_regex_returns_none() {
        let vocab = test_vocab();
        let req = CompletionRequest {
            model: "test".to_string(),
            prompt: PromptInput::Single("hello".to_string()),
            max_tokens: 10,
            temperature: 1.0,
            top_p: 1.0,
            top_k: None,
            n: 1,
            stream: false,
            stop: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            user: None,
            regex: Some(r"[invalid".to_string()),
            json_schema: None,
            logprobs: None,
            stream_options: None,
            lora_adapter: None,
        };

        let constraint = req.build_constraint(&vocab);
        assert!(
            constraint.is_none(),
            "build_constraint should return None for invalid regex"
        );
    }

    #[test]
    fn test_build_constraint_regex_takes_precedence_over_json() {
        let vocab = test_vocab();
        let req = CompletionRequest {
            model: "test".to_string(),
            prompt: PromptInput::Single("hello".to_string()),
            max_tokens: 10,
            temperature: 1.0,
            top_p: 1.0,
            top_k: None,
            n: 1,
            stream: false,
            stop: None,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            user: None,
            regex: Some(r"^abc$".to_string()),
            json_schema: Some(json!({"type": "string"})),
            logprobs: None,
            stream_options: None,
            lora_adapter: None,
        };

        let constraint = req.build_constraint(&vocab);
        assert!(
            matches!(constraint, Some(rullur_executor::ConstraintType::Regex(_))),
            "regex should take precedence over json_schema"
        );
    }
}
