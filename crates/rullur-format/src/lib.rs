//! Rullur Format - Ultra-fast model weight format
//!
//! This crate provides the `.rullur` format for storing and loading model weights
//! with zero-copy deserialization and memory-mapped access for maximum performance.
//!
//! # Key Features
//!
//! - **Zero-copy deserialization** using RKYV for instant loading
//! - **Memory-mapped access** for efficient memory usage
//! - **Native quantization support** (INT8, INT4, NF4)
//! - **O(1) tensor lookup** using xxHash-based indexing
//! - **Strong validation** with checksums and RKYV validation
//! - **SIMD-optimized alignment** (64-byte boundaries)
//!
//! # Performance
//!
//! Expected performance improvements over SafeTensors:
//! - 25x faster initial loading (2.5s → 0.1s for Llama-2-7B)
//! - 50% memory reduction during loading
//! - >1000x faster cached loads (<1ms)
//! - 65x faster random tensor access
//!
//! # Usage
//!
//! ```ignore
//! use rullur_format::{RullurWriter, MmapRullurReader};
//!
//! // Create a .rullur file
//! let mut writer = RullurWriter::new("model.rullur")?;
//! writer.set_metadata(metadata)?;
//! writer.add_tensor("weight", &data, &shape, dtype)?;
//! writer.finalize()?;
//!
//! // Load with memory mapping
//! let reader = MmapRullurReader::open("model.rullur")?;
//! let tensor = reader.get_tensor("weight")?;
//! ```

#![deny(missing_docs)]

/// Core format structures and constants
pub mod format;

/// Writer for creating .rullur files
pub mod writer;

/// Standard reader with validation
pub mod reader;

/// Memory-mapped reader for zero-copy access
pub mod mmap_reader;

/// Format converters (SafeTensors, GGUF, PyTorch)
pub mod converters;

// Re-export main types
pub use format::{
    RullurArchive, RullurMetadata, TensorMetadata,
    DataType, QuantizationMetadata, Version, MAGIC,
};
pub use writer::RullurWriter;
pub use reader::RullurReader;
pub use mmap_reader::MmapRullurReader;

/// Result type for rullur-format operations
pub type Result<T> = std::result::Result<T, Error>;

/// Error types for rullur-format
#[derive(Debug, thiserror::Error)]
pub enum Error {
    /// I/O error
    #[error("I/O error: {0}")]
    Io(#[from] std::io::Error),

    /// Invalid magic bytes
    #[error("Invalid magic bytes: expected RULLUR, got {0:?}")]
    InvalidMagic([u8; 8]),

    /// Unsupported version
    #[error("Unsupported version: {major}.{minor}")]
    UnsupportedVersion {
        /// Major version
        major: u16,
        /// Minor version
        minor: u16
    },

    /// RKYV validation error
    #[error("Archive validation failed: {0}")]
    ValidationError(String),

    /// Tensor not found
    #[error("Tensor not found: {0}")]
    TensorNotFound(String),

    /// Invalid alignment
    #[error("Invalid alignment: {0}")]
    InvalidAlignment(String),

    /// Checksum mismatch
    #[error("Checksum mismatch: expected {expected:x}, got {actual:x}")]
    ChecksumMismatch {
        /// Expected checksum
        expected: u64,
        /// Actual checksum
        actual: u64
    },

    /// Serialization error
    #[error("Serialization error: {0}")]
    Serialization(String),

    /// Other error
    #[error("{0}")]
    Other(String),
}
