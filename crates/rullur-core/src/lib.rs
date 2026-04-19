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
pub mod quantization_awq;
pub mod quantization_gptq;
pub mod quantization_turboquant;
pub mod tensor;
pub mod types;

pub use backend::{Backend, BackendType, MicroOpTrait};
pub use error::{Result, RullurError};
pub use fp16_ops::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16};
pub use fp8_ops::{
    dequantize_block_fp8_e4m3, dequantize_block_fp8_e5m2, f32_to_fp8_e4m3, f32_to_fp8_e5m2,
    fp8_e4m3_to_f32, fp8_e5m2_to_f32, quantize_block_fp8_e4m3, quantize_block_fp8_e5m2, Fp8Format,
};
pub use quantization::{
    dequantize_nf4, dequantize_tensor, quantize_tensor, quantize_to_int4_packed, quantize_to_nf4,
    unpack_int4, QuantizationParams, QuantizationStrategy,
};
pub use quantization_turboquant::{
    F16Compat, TurboQuantBits, TurboQuantCache, TurboQuantCodebook, TurboQuantConfig,
    TurboQuantMSE, TurboQuantRotation,
};
pub use tensor::{DataType, TensorId, TensorLayout, TensorShape, TensorStorage};
pub use types::{BufferId, BufferMap, MicroOpId};
