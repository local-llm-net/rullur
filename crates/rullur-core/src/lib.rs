//! Rullur Core: Foundational types and traits
//!
//! This crate provides the core type definitions, traits, and error types
//! used across all Rullur crates.

#![deny(missing_docs)]

pub mod backend;
pub mod error;
pub mod quantization;
pub mod tensor;
pub mod types;

pub use backend::{Backend, BackendType, MicroOpTrait};
pub use error::{Result, RullurError};
pub use quantization::{
    quantize_tensor, dequantize_tensor, quantize_to_int4_packed,
    quantize_to_nf4, dequantize_nf4, unpack_int4,
    QuantizationParams, QuantizationStrategy
};
pub use tensor::{DataType, TensorId, TensorLayout, TensorShape, TensorStorage};
pub use types::{BufferId, BufferMap, MicroOpId};
