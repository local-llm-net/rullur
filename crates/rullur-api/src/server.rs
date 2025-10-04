//! HTTP API server

use crate::engine::InferenceEngine;
use crate::handlers::*;
use axum::{
    routing::{get, post},
    Router,
};
use std::net::SocketAddr;
use std::sync::Arc;
use tower_http::cors::{Any, CorsLayer};
use tower_http::trace::TraceLayer;
use tracing::info;

use crate::engine::BackendSelection;

/// API server configuration
pub struct ApiServerConfig {
    /// Host to bind to
    pub host: String,

    /// Port to bind to
    pub port: u16,

    /// Model name
    pub model_name: String,

    /// Path to tokenizer file
    pub tokenizer_path: String,

    /// Enable CORS
    pub enable_cors: bool,

    /// Backend to use for inference
    pub backend: BackendSelection,
}

impl Default for ApiServerConfig {
    fn default() -> Self {
        Self {
            host: "0.0.0.0".to_string(),
            port: 8000,
            model_name: "rullur".to_string(),
            tokenizer_path: "tokenizer.json".to_string(),
            enable_cors: true,
            backend: BackendSelection::Auto,
        }
    }
}

/// API server
pub struct ApiServer {
    config: ApiServerConfig,
    engine: Arc<InferenceEngine>,
}

impl ApiServer {
    /// Create new API server with placeholder engine (no model loaded)
    pub fn new(config: ApiServerConfig) -> Result<Self, Box<dyn std::error::Error>> {
        let engine = InferenceEngine::new(
            config.model_name.clone(),
            &config.tokenizer_path,
            config.backend,
        )?;

        Ok(Self {
            config,
            engine: Arc::new(engine),
        })
    }

    /// Create new API server with a loaded model engine
    pub fn with_engine(config: ApiServerConfig, engine: InferenceEngine) -> Self {
        Self {
            config,
            engine: Arc::new(engine),
        }
    }

    /// Build router with all endpoints
    fn build_router(&self) -> Router {
        let state = AppState {
            engine: self.engine.clone(),
        };

        // OpenAI-compatible routes
        let openai_routes = Router::new()
            .route("/v1/models", get(list_models))
            .route("/v1/completions", post(create_completion))
            .route("/v1/chat/completions", post(create_chat_completion));

        // vLLM-compatible routes
        let vllm_routes = Router::new()
            .route("/generate", post(generate))
            .route("/health", get(health))
            .route("/metrics", get(metrics));

        // Combine all routes
        let mut app = Router::new()
            .merge(openai_routes)
            .merge(vllm_routes)
            .with_state(state);

        // Add CORS if enabled
        if self.config.enable_cors {
            let cors = CorsLayer::new()
                .allow_origin(Any)
                .allow_methods(Any)
                .allow_headers(Any);
            app = app.layer(cors);
        }

        // Add tracing
        app = app.layer(TraceLayer::new_for_http());

        app
    }

    /// Run the server
    pub async fn run(self) -> Result<(), Box<dyn std::error::Error>> {
        let addr: SocketAddr = format!("{}:{}", self.config.host, self.config.port)
            .parse()
            .expect("Invalid address");

        info!("🚀 Rullur API server starting on {}", addr);
        info!("📝 Model: {}", self.config.model_name);
        info!("📚 Endpoints:");
        info!("   OpenAI-compatible:");
        info!("     POST /v1/completions");
        info!("     POST /v1/chat/completions");
        info!("     GET  /v1/models");
        info!("   vLLM-compatible:");
        info!("     POST /generate");
        info!("     GET  /health");
        info!("     GET  /metrics");

        let app = self.build_router();

        let listener = tokio::net::TcpListener::bind(addr).await?;
        axum::serve(listener, app).await?;

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_default() {
        let config = ApiServerConfig::default();
        assert_eq!(config.host, "0.0.0.0");
        assert_eq!(config.port, 8000);
        assert_eq!(config.model_name, "rullur");
    }
}
