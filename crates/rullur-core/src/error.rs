//! Error types for Rullur

use thiserror::Error;

/// Rullur error types
#[derive(Error, Debug)]
pub enum RullurError {
    /// Backend execution error
    #[error("Backend error: {0}")]
    Backend(String),

    /// Out of memory error
    #[error("Out of memory: needed {needed} bytes, available {available} bytes")]
    OutOfMemory {
        /// Bytes needed
        needed: usize,
        /// Bytes available
        available: usize,
    },

    /// Unsupported operation
    #[error("Unsupported operation: {0}")]
    UnsupportedOp(String),

    /// Cache miss
    #[error("Cache miss: {0}")]
    CacheMiss(String),

    /// Invalid tensor shape
    #[error("Invalid shape: {0}")]
    InvalidShape(String),

    /// Model loading error
    #[error("Model loading error: {0}")]
    ModelLoadError(String),

    /// Decomposition error
    #[error("Decomposition error: {0}")]
    DecompositionError(String),

    /// Allocation error
    #[error("Allocation error: {0}")]
    AllocationError(String),

    /// IO error
    #[error("IO error: {0}")]
    Io(#[from] std::io::Error),

    /// Serialization error
    #[error("Serialization error: {0}")]
    Serialization(#[from] bincode::Error),

    /// CUDA error
    #[error("CUDA error: {0}")]
    Cuda(String),

    /// Invalid request
    #[error("Invalid request: {0}")]
    InvalidRequest(String),
}

/// Result type for Rullur operations
pub type Result<T> = std::result::Result<T, RullurError>;
