//! Rullur HTTP API
//!
//! Provides vLLM and SGLang compatible HTTP API for LLM inference.
//!
//! Supports:
//! - OpenAI-compatible API (/v1/completions, /v1/chat/completions)
//! - vLLM-specific endpoints (/generate, /health, /metrics)
//! - Streaming (SSE)
//! - Request batching
//! - Token usage tracking

pub mod auth;
pub mod chat_template;
pub mod engine;
pub mod errors;
pub mod function_calling;
pub mod handlers;
pub mod metrics_registry;
pub mod model_loader;
pub mod models;
pub mod rate_limit;
pub mod security_headers;
pub mod server;

pub use auth::{AuthConfig, AuthState};
pub use chat_template::{ChatTemplate, ChatTemplateType};
pub use engine::{BackendSelection, ExecutorStreamEvent, InferenceEngine};
pub use errors::{ApiError, ApiResult};
pub use function_calling::{FunctionCallMode, FunctionDefinition, FunctionPromptBuilder};
pub use model_loader::{ModelConfig, ModelLoader};
pub use models::{
    ChatCompletionRequest, ChatCompletionResponse, ChatMessage, CompletionRequest,
    CompletionResponse, FunctionCall, GenerateRequest, GenerateResponse,
};
pub use rate_limit::{RateLimitConfig, RateLimitState};
pub use security_headers::SecurityHeadersConfig;
pub use server::{ApiServer, ApiServerConfig, CorsConfig, SecurityConfig};

/// API version
pub const API_VERSION: &str = "0.1.0";
