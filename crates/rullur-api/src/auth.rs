//! Authentication middleware for API security

use axum::{
    body::Body,
    extract::State,
    http::{header, Request, StatusCode},
    middleware::Next,
    response::{IntoResponse, Response},
    Json,
};
use std::sync::Arc;

/// Authentication configuration
#[derive(Debug, Clone)]
pub struct AuthConfig {
    /// Whether authentication is enabled
    pub enabled: bool,
    /// Valid API keys
    pub api_keys: Vec<String>,
}

impl Default for AuthConfig {
    fn default() -> Self {
        Self {
            enabled: false,
            api_keys: Vec::new(),
        }
    }
}

impl AuthConfig {
    /// Create auth config from environment variable
    pub fn from_env(env_var: &str) -> Self {
        let api_keys: Vec<String> = std::env::var(env_var)
            .ok()
            .map(|keys| {
                keys.split(',')
                    .map(|s| s.trim().to_string())
                    .filter(|s| !s.is_empty())
                    .collect()
            })
            .unwrap_or_default();

        Self {
            enabled: !api_keys.is_empty(),
            api_keys,
        }
    }

    /// Create auth config with explicit keys
    pub fn with_keys(api_keys: Vec<String>) -> Self {
        Self {
            enabled: !api_keys.is_empty(),
            api_keys,
        }
    }
}

/// Shared authentication state
#[derive(Clone)]
pub struct AuthState {
    pub config: Arc<AuthConfig>,
}

/// Authentication error response
#[derive(serde::Serialize)]
struct AuthError {
    error: AuthErrorDetail,
}

#[derive(serde::Serialize)]
struct AuthErrorDetail {
    message: String,
    r#type: String,
    code: String,
}

impl AuthError {
    fn unauthorized() -> Self {
        Self {
            error: AuthErrorDetail {
                message: "Invalid or missing API key".to_string(),
                r#type: "authentication_error".to_string(),
                code: "invalid_api_key".to_string(),
            },
        }
    }
}

/// Authentication middleware
pub async fn auth_middleware(
    State(auth): State<AuthState>,
    request: Request<Body>,
    next: Next,
) -> Response {
    // Skip auth if disabled
    if !auth.config.enabled {
        return next.run(request).await;
    }

    // Extract Authorization header
    let auth_header = request
        .headers()
        .get(header::AUTHORIZATION)
        .and_then(|h| h.to_str().ok());

    match auth_header {
        Some(value) if value.starts_with("Bearer ") => {
            let token = &value[7..];
            if auth.config.api_keys.contains(&token.to_string()) {
                next.run(request).await
            } else {
                (StatusCode::UNAUTHORIZED, Json(AuthError::unauthorized())).into_response()
            }
        }
        _ => (StatusCode::UNAUTHORIZED, Json(AuthError::unauthorized())).into_response(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_auth_config_default() {
        let config = AuthConfig::default();
        assert!(!config.enabled);
        assert!(config.api_keys.is_empty());
    }

    #[test]
    fn test_auth_config_with_keys() {
        let config = AuthConfig::with_keys(vec!["test-key".to_string()]);
        assert!(config.enabled);
        assert_eq!(config.api_keys.len(), 1);
    }
}
