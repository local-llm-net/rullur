//! Format converters for .rullur
//!
//! This module provides converters from various model formats to .rullur:
//! - SafeTensors → .rullur
//! - GGUF → .rullur
//! - PyTorch → .rullur (coming soon)

/// SafeTensors converter
pub mod safetensors;

/// GGUF converter
pub mod gguf;

// Re-export commonly used types
pub use safetensors::{
    convert_safetensors_to_rullur, ConversionStats, ConvertOptions, QuantizeOption, SafeTensorInfo,
    SafeTensorsParser,
};

pub use gguf::{convert_gguf_to_rullur, GgufParser, GgufTensorInfo, GgufValue};
