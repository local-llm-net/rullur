//! API request and response models
//!
//! Compatible with OpenAI, vLLM, and SGLang APIs.

use serde::{Deserialize, Serialize};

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
}

/// vLLM-style generate response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GenerateResponse {
    pub request_id: String,
    pub outputs: Vec<GenerateOutput>,
    pub prompt_tokens: usize,
    pub generation_time: f64,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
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

/// Health check response
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct HealthResponse {
    pub status: String,
    pub version: String,
    pub model_loaded: bool,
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
