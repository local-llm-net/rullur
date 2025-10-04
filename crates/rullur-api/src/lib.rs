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

pub use models::{
    CompletionRequest, CompletionResponse, ChatCompletionRequest, ChatCompletionResponse,
    GenerateRequest, GenerateResponse,
};
pub use server::ApiServer;
pub use engine::{InferenceEngine, BackendSelection, StreamToken};
pub use errors::{ApiError, ApiResult};
pub use model_loader::{ModelConfig, ModelLoader};

/// API version
pub const API_VERSION: &str = "0.1.0";
