//! API error types

use axum::{
    http::StatusCode,
    response::{IntoResponse, Response},
    Json,
};
use serde::{Deserialize, Serialize};
use thiserror::Error;

/// API error type
#[derive(Error, Debug)]
pub enum ApiError {
    #[error("Invalid request: {0}")]
    InvalidRequest(String),

    #[error("Model not found: {0}")]
    ModelNotFound(String),

    #[error("Invalid model: {0}")]
    InvalidModel(String),

    #[error("Inference error: {0}")]
    InferenceError(String),

    #[error("Internal server error: {0}")]
    Internal(String),

    #[error("Service unavailable: {0}")]
    ServiceUnavailable(String),

    #[error("Rate limit exceeded")]
    RateLimitExceeded,

    #[error("Tokenization error: {0}")]
    TokenizationError(String),
}

pub type ApiResult<T> = Result<T, ApiError>;

/// Error response format
#[derive(Debug, Serialize, Deserialize)]
pub struct ErrorResponse {
    pub error: ErrorDetail,
}

#[derive(Debug, Serialize, Deserialize)]
pub struct ErrorDetail {
    pub message: String,
    #[serde(rename = "type")]
    pub error_type: String,
    #[serde(skip_serializing_if = "Option::is_none")]
    pub code: Option<String>,
}

impl IntoResponse for ApiError {
    fn into_response(self) -> Response {
        let (status, error_type) = match &self {
            ApiError::InvalidRequest(_) => (StatusCode::BAD_REQUEST, "invalid_request_error"),
            ApiError::ModelNotFound(_) => (StatusCode::NOT_FOUND, "model_not_found_error"),
            ApiError::InvalidModel(_) => (StatusCode::BAD_REQUEST, "invalid_model_error"),
            ApiError::InferenceError(_) => (StatusCode::INTERNAL_SERVER_ERROR, "inference_error"),
            ApiError::Internal(_) => (StatusCode::INTERNAL_SERVER_ERROR, "internal_error"),
            ApiError::ServiceUnavailable(_) => {
                (StatusCode::SERVICE_UNAVAILABLE, "service_unavailable")
            }
            ApiError::RateLimitExceeded => (StatusCode::TOO_MANY_REQUESTS, "rate_limit_exceeded"),
            ApiError::TokenizationError(_) => {
                (StatusCode::BAD_REQUEST, "tokenization_error")
            }
        };

        let error_response = ErrorResponse {
            error: ErrorDetail {
                message: self.to_string(),
                error_type: error_type.to_string(),
                code: None,
            },
        };

        (status, Json(error_response)).into_response()
    }
}

// Implement From for various error types
impl From<rullur_core::RullurError> for ApiError {
    fn from(err: rullur_core::RullurError) -> Self {
        ApiError::InferenceError(err.to_string())
    }
}
