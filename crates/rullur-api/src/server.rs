//! HTTP API server

use crate::auth::{auth_middleware, AuthConfig, AuthState};
use crate::engine::InferenceEngine;
use crate::handlers::*;
use crate::rate_limit::{RateLimitConfig, RateLimitState};
use crate::security_headers::security_headers_middleware;
use axum::{
    extract::DefaultBodyLimit,
    middleware,
    routing::{get, post},
    Router,
};
use http::{header, Method, StatusCode};
use std::net::SocketAddr;
use std::sync::Arc;
use tower_http::cors::CorsLayer;
use tower_http::trace::TraceLayer;
use tracing::info;

use crate::engine::BackendSelection;
use rullur_core::DataType;

/// CORS configuration
#[derive(Debug, Clone)]
pub struct CorsConfig {
    /// Allowed origins (empty = no CORS, ["*"] = any origin)
    pub allowed_origins: Vec<String>,
    /// Allowed HTTP methods
    pub allowed_methods: Vec<String>,
    /// Allowed headers
    pub allowed_headers: Vec<String>,
    /// Max age for preflight cache (seconds)
    pub max_age_secs: u64,
}

impl Default for CorsConfig {
    fn default() -> Self {
        Self {
            // Default to localhost only - explicit config required for production
            allowed_origins: vec![
                "http://localhost:3000".to_string(),
                "http://localhost:8080".to_string(),
                "http://127.0.0.1:3000".to_string(),
                "http://127.0.0.1:8080".to_string(),
            ],
            allowed_methods: vec!["GET".to_string(), "POST".to_string(), "OPTIONS".to_string()],
            allowed_headers: vec![
                "Content-Type".to_string(),
                "Authorization".to_string(),
                "Accept".to_string(),
            ],
            max_age_secs: 3600,
        }
    }
}

impl CorsConfig {
    /// Create a permissive CORS config (use only for development)
    pub fn permissive() -> Self {
        Self {
            allowed_origins: vec!["*".to_string()],
            allowed_methods: vec![
                "GET".to_string(),
                "POST".to_string(),
                "PUT".to_string(),
                "DELETE".to_string(),
                "OPTIONS".to_string(),
            ],
            allowed_headers: vec!["*".to_string()],
            max_age_secs: 3600,
        }
    }
}

/// Security configuration
#[derive(Debug, Clone, Default)]
pub struct SecurityConfig {
    /// Authentication configuration
    pub auth: AuthConfig,
    /// Rate limiting configuration
    pub rate_limit: RateLimitConfig,
    /// CORS configuration
    pub cors: CorsConfig,
    /// Enable security headers
    pub enable_security_headers: bool,
    /// Maximum request body size in bytes (default: 10MB)
    pub max_body_size: usize,
}

impl SecurityConfig {
    pub fn new() -> Self {
        Self {
            auth: AuthConfig::default(),
            rate_limit: RateLimitConfig::default(),
            cors: CorsConfig::default(),
            enable_security_headers: true,
            max_body_size: 10 * 1024 * 1024, // 10MB
        }
    }
}

/// API server configuration
pub struct ApiServerConfig {
    /// Host to bind to (default: 127.0.0.1 for security)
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

    /// Allow explicit placeholder responses when no model is loaded
    pub allow_placeholder: bool,

    /// Security configuration
    pub security: SecurityConfig,
}

impl Default for ApiServerConfig {
    fn default() -> Self {
        Self {
            // SECURITY: Default to localhost only
            host: "127.0.0.1".to_string(),
            port: 8000,
            model_name: "rullur".to_string(),
            tokenizer_path: "tokenizer.json".to_string(),
            enable_cors: true,
            backend: BackendSelection::Auto,
            allow_placeholder: false,
            security: SecurityConfig::new(),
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
            config.allow_placeholder,
            DataType::F32,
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

    /// Build CORS layer from config
    fn build_cors_layer(&self) -> CorsLayer {
        let cors_config = &self.config.security.cors;

        let mut cors = CorsLayer::new();

        // Configure origins
        if cors_config.allowed_origins.iter().any(|o| o == "*") {
            cors = cors.allow_origin(tower_http::cors::Any);
        } else {
            let origins: Vec<_> = cors_config
                .allowed_origins
                .iter()
                .filter_map(|o| o.parse().ok())
                .collect();
            cors = cors.allow_origin(origins);
        }

        // Configure methods
        let methods: Vec<Method> = cors_config
            .allowed_methods
            .iter()
            .filter_map(|m| m.parse().ok())
            .collect();
        cors = cors.allow_methods(methods);

        // Configure headers
        if cors_config.allowed_headers.iter().any(|h| h == "*") {
            cors = cors.allow_headers(tower_http::cors::Any);
        } else {
            let headers: Vec<header::HeaderName> = cors_config
                .allowed_headers
                .iter()
                .filter_map(|h| h.parse().ok())
                .collect();
            cors = cors.allow_headers(headers);
        }

        // Max age
        cors = cors.max_age(std::time::Duration::from_secs(cors_config.max_age_secs));

        cors
    }

    /// Build router with all endpoints
    fn build_router(&self) -> Router {
        let state = AppState {
            engine: self.engine.clone(),
            metrics: crate::metrics_registry::MetricsRegistry::new(),
        };

        // Auth state
        let auth_state = AuthState {
            config: Arc::new(self.config.security.auth.clone()),
        };

        // Rate limit state
        let rate_limit_state = RateLimitState::new(&self.config.security.rate_limit);

        // OpenAI-compatible routes. /v1/completions and /v1/chat/completions
        // dispatch internally on the request's `stream` flag so a single
        // endpoint serves both SSE-streaming and full-body JSON consumers,
        // matching OpenAI's behavior. The explicit `/stream` routes remain
        // for clients that want to bypass the dispatch.
        let openai_routes = Router::new()
            .route("/v1/models", get(list_models))
            .route("/v1/completions", post(create_completion_dispatch))
            .route(
                "/v1/chat/completions",
                post(create_chat_completion_dispatch),
            )
            .route("/v1/embeddings", post(create_embedding))
            .route("/v1/completions/stream", post(create_completion_stream))
            .route(
                "/v1/chat/completions/stream",
                post(create_chat_completion_stream),
            );

        // vLLM-compatible routes
        let vllm_routes = Router::new()
            .route("/generate", post(generate))
            .route("/health", get(health))
            .route("/health/ready", get(health_ready))
            .route("/metrics", get(prometheus_metrics))
            .route("/lora/load", post(load_lora_adapter))
            .route("/lora/unload", post(unload_lora_adapter))
            .route("/lora/activate", post(activate_lora_adapter))
            .route("/lora/list", get(list_lora_adapters));

        // Combine all routes
        let mut app = Router::new()
            .merge(openai_routes)
            .merge(vllm_routes)
            .with_state(state);

        // Apply security middleware in order (outermost first)

        // 1. Request body size limit
        app = app.layer(DefaultBodyLimit::max(self.config.security.max_body_size));

        // 2. Security headers
        if self.config.security.enable_security_headers {
            app = app.layer(middleware::from_fn(security_headers_middleware));
        }

        // 3. Rate limiting
        if let Some(limiter) = &rate_limit_state.limiter {
            let limiter = limiter.clone();
            app = app.layer(middleware::from_fn(
                move |req, next: axum::middleware::Next| {
                    let limiter = limiter.clone();
                    async move {
                        match limiter.check() {
                            Ok(_) => next.run(req).await,
                            Err(_) => {
                                let body = serde_json::json!({
                                    "error": {
                                        "message": "Rate limit exceeded. Please slow down.",
                                        "type": "rate_limit_error",
                                        "code": "rate_limit_exceeded"
                                    }
                                });
                                (StatusCode::TOO_MANY_REQUESTS, axum::Json(body)).into_response()
                            }
                        }
                    }
                },
            ));
        }

        // 4. Authentication
        app = app.layer(middleware::from_fn_with_state(auth_state, auth_middleware));

        // 5. CORS (if enabled)
        if self.config.enable_cors {
            app = app.layer(self.build_cors_layer());
        }

        // 6. Tracing
        app = app.layer(TraceLayer::new_for_http());

        app
    }

    /// Run the server
    pub async fn run(self) -> Result<(), Box<dyn std::error::Error>> {
        let addr: SocketAddr = format!("{}:{}", self.config.host, self.config.port)
            .parse()
            .map_err(|e| {
                format!(
                    "Invalid address '{}:{}': {}",
                    self.config.host, self.config.port, e
                )
            })?;

        info!("Rullur API server starting on {}", addr);
        info!("Model: {}", self.config.model_name);
        info!("Security:");
        info!(
            "  Authentication: {}",
            if self.config.security.auth.enabled {
                "enabled"
            } else {
                "disabled"
            }
        );
        info!(
            "  Rate limiting: {}",
            if self.config.security.rate_limit.enabled {
                "enabled"
            } else {
                "disabled"
            }
        );
        info!(
            "  CORS: {}",
            if self.config.enable_cors {
                "enabled"
            } else {
                "disabled"
            }
        );
        info!(
            "  Security headers: {}",
            if self.config.security.enable_security_headers {
                "enabled"
            } else {
                "disabled"
            }
        );
        info!("Endpoints:");
        info!("  OpenAI-compatible:");
        info!("    POST /v1/completions");
        info!("    POST /v1/completions/stream (SSE)");
        info!("    POST /v1/chat/completions");
        info!("    POST /v1/chat/completions/stream (SSE)");
        info!("    GET  /v1/models");
        info!("    POST /v1/embeddings");
        info!("  vLLM-compatible:");
        info!("    POST /generate");
        info!("    GET  /health");
        info!("    GET  /health/ready");
        info!("    GET  /metrics");

        let app = self.build_router();
        let engine = self.engine.clone();

        let listener = tokio::net::TcpListener::bind(addr).await?;
        let server = axum::serve(listener, app);

        // Graceful shutdown handler
        let shutdown_signal = async move {
            let ctrl_c = async {
                tokio::signal::ctrl_c()
                    .await
                    .expect("failed to install Ctrl+C handler");
            };

            #[cfg(unix)]
            let terminate = async {
                tokio::signal::unix::signal(tokio::signal::unix::SignalKind::terminate())
                    .expect("failed to install SIGTERM handler")
                    .recv()
                    .await;
            };

            #[cfg(not(unix))]
            let terminate = std::future::pending::<()>();

            tokio::select! {
                _ = ctrl_c => {
                    info!("Received Ctrl+C, initiating graceful shutdown");
                }
                _ = terminate => {
                    info!("Received SIGTERM, initiating graceful shutdown");
                }
            }

            // Shutdown the inference engine
            engine.shutdown().await;
            info!("Engine shut down complete");
        };

        server.with_graceful_shutdown(shutdown_signal).await?;

        Ok(())
    }
}

use axum::response::IntoResponse;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_config_default() {
        let config = ApiServerConfig::default();
        // SECURITY: Default should be localhost
        assert_eq!(config.host, "127.0.0.1");
        assert_eq!(config.port, 8000);
        assert_eq!(config.model_name, "rullur");
    }

    #[test]
    fn test_cors_config_default() {
        let config = CorsConfig::default();
        // Should not allow any origin by default
        assert!(!config.allowed_origins.contains(&"*".to_string()));
        // Should only allow safe methods
        assert!(config.allowed_methods.contains(&"GET".to_string()));
        assert!(config.allowed_methods.contains(&"POST".to_string()));
        assert!(!config.allowed_methods.contains(&"DELETE".to_string()));
    }

    #[test]
    fn test_security_config_default() {
        let config = SecurityConfig::new();
        assert!(config.enable_security_headers);
        assert_eq!(config.max_body_size, 10 * 1024 * 1024);
    }
}
