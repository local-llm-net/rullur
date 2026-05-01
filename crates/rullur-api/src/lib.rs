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

pub mod models;
pub mod server;
pub mod handlers;
pub mod engine;
pub mod errors;
pub mod model_loader;
pub mod chat_template;
pub mod function_calling;
pub mod auth;
pub mod rate_limit;
pub mod security_headers;
pub mod metrics_registry;

pub use models::{
    CompletionRequest, CompletionResponse, ChatCompletionRequest, ChatCompletionResponse,
    GenerateRequest, GenerateResponse, ChatMessage, FunctionCall,
};
pub use server::{ApiServer, ApiServerConfig, SecurityConfig, CorsConfig};
pub use engine::{InferenceEngine, BackendSelection, ExecutorStreamEvent};
pub use errors::{ApiError, ApiResult};
pub use model_loader::{ModelConfig, ModelLoader};
pub use chat_template::{ChatTemplate, ChatTemplateType};
pub use function_calling::{FunctionDefinition, FunctionCallMode, FunctionPromptBuilder};
pub use auth::{AuthConfig, AuthState};
pub use rate_limit::{RateLimitConfig, RateLimitState};
pub use security_headers::SecurityHeadersConfig;

/// API version
pub const API_VERSION: &str = "0.1.0";
