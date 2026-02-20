//! Rullur Core: Foundational types and traits
//!
//! This crate provides the core type definitions, traits, and error types
//! used across all Rullur crates.

#![deny(missing_docs)]

pub mod backend;
pub mod error;
pub mod fp16_ops;
pub mod fp8_ops;
pub mod quantization;
pub mod quantization_gptq;
pub mod quantization_awq;
pub mod tensor;
pub mod types;

pub use backend::{Backend, BackendType, MicroOpTrait};
pub use error::{Result, RullurError};
pub use fp16_ops::{f32_to_f16, f16_to_f32, f32_to_bf16, bf16_to_f32};
pub use fp8_ops::{
    Fp8Format, f32_to_fp8_e4m3, fp8_e4m3_to_f32, f32_to_fp8_e5m2, fp8_e5m2_to_f32,
    quantize_block_fp8_e4m3, dequantize_block_fp8_e4m3,
    quantize_block_fp8_e5m2, dequantize_block_fp8_e5m2,
};
pub use quantization::{
    quantize_tensor, dequantize_tensor, quantize_to_int4_packed,
    quantize_to_nf4, dequantize_nf4, unpack_int4,
    QuantizationParams, QuantizationStrategy
};
pub use tensor::{DataType, TensorId, TensorLayout, TensorShape, TensorStorage};
pub use types::{BufferId, BufferMap, MicroOpId};
