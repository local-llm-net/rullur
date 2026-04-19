//! Core data structures for the .rullur format
//!
//! This module defines the RKYV-based zero-copy data structures used in the .rullur format.

use rkyv::{Archive, Deserialize, Serialize};
use std::collections::HashMap;

/// Magic bytes for .rullur format: "RULLUR\x00\x01"
pub const MAGIC: [u8; 8] = [b'R', b'U', b'L', b'L', b'U', b'R', 0x00, 0x01];

/// Current format version
pub const CURRENT_VERSION: Version = Version { major: 1, minor: 0 };

/// Tensor alignment boundary (64 bytes for AVX-512 SIMD)
pub const TENSOR_ALIGNMENT: usize = 64;

/// Format version
#[derive(Debug, Clone, Copy, PartialEq, Eq, Archive, Deserialize, Serialize)]
#[archive(check_bytes)]
pub struct Version {
    /// Major version number
    pub major: u16,
    /// Minor version number
    pub minor: u16,
}

/// Complete .rullur archive
#[derive(Archive, Deserialize, Serialize)]
#[archive(check_bytes)]
pub struct RullurArchive {
    /// Model metadata
    pub metadata: RullurMetadata,
    /// List of tensor metadata
    pub tensors: Vec<TensorMetadata>,
    /// HashMap for O(1) tensor lookup by name hash
    pub tensor_index: HashMap<u64, usize>,
}

/// Model metadata
#[derive(Archive, Deserialize, Serialize, Debug, Clone)]
#[archive(check_bytes)]
pub struct RullurMetadata {
    /// Model architecture name (e.g., "Llama-2-7B")
    pub architecture: String,
    /// Hidden dimension size
    pub hidden_size: usize,
    /// Number of transformer layers
    pub num_layers: usize,
    /// Number of attention heads
    pub num_heads: usize,
    /// Number of key-value heads (for GQA)
    pub num_kv_heads: usize,
    /// Vocabulary size
    pub vocab_size: usize,
    /// Maximum sequence length
    pub max_seq_len: usize,
    /// Total number of tensors
    pub tensor_count: u32,
    /// Total size of all tensors in bytes
    pub total_size: u64,
    /// Creation timestamp (Unix epoch)
    pub creation_time: u64,
    /// Source format (e.g., "safetensors", "gguf")
    pub source_format: String,
}

/// Individual tensor metadata
#[derive(Archive, Deserialize, Serialize, Debug, Clone)]
#[archive(check_bytes)]
pub struct TensorMetadata {
    /// Tensor name (e.g., "model.layers.0.self_attn.q_proj.weight")
    pub name: String,
    /// xxHash of the tensor name for fast lookup
    pub name_hash: u64,
    /// Tensor shape dimensions
    pub shape: Vec<usize>,
    /// Data type
    pub dtype: DataType,
    /// Byte offset in the file
    pub offset: u64,
    /// Size in bytes
    pub size: u64,
    /// Alignment used (should be TENSOR_ALIGNMENT)
    pub alignment: u32,
    /// Optional quantization metadata
    pub quantization: Option<QuantizationMetadata>,
    /// xxHash checksum of tensor data
    pub checksum: u64,
}

/// Data type enumeration
#[derive(Archive, Deserialize, Serialize, Debug, Clone, Copy, PartialEq, Eq)]
#[archive(check_bytes)]
pub enum DataType {
    /// 32-bit floating point
    F32,
    /// 16-bit floating point
    F16,
    /// BFloat16
    BF16,
    /// 8-bit signed integer (quantized)
    INT8,
    /// 4-bit signed integer (quantized, packed)
    INT4,
    /// NormalFloat 4-bit (QLoRA-style quantization)
    NF4,
    /// TurboQuant 4-bit (KV cache compression)
    TQ4,
    /// TurboQuant 3-bit (KV cache compression)
    TQ3,
}

impl DataType {
    /// Get the size in bytes of a single element
    pub fn element_size(&self) -> usize {
        match self {
            DataType::F32 => 4,
            DataType::F16 => 2,
            DataType::BF16 => 2,
            DataType::INT8 => 1,
            DataType::INT4 => 1, // Packed, so 2 elements per byte
            DataType::NF4 => 1,  // Packed, so 2 elements per byte
            DataType::TQ4 => 1,  // uint8 indices (codebook lookup)
            DataType::TQ3 => 1,  // uint8 indices (codebook lookup)
        }
    }

    /// Check if this data type represents quantized data
    pub fn is_quantized(&self) -> bool {
        matches!(
            self,
            DataType::INT8 | DataType::INT4 | DataType::NF4 | DataType::TQ4 | DataType::TQ3
        )
    }

    /// Check if data is packed (2 elements per byte)
    pub fn is_packed(&self) -> bool {
        matches!(self, DataType::INT4 | DataType::NF4)
    }

    /// Check if this is a TurboQuant compressed type
    pub fn is_turboquant(&self) -> bool {
        matches!(self, DataType::TQ4 | DataType::TQ3)
    }
}

/// Quantization metadata for quantized tensors
#[derive(Archive, Deserialize, Serialize, Debug, Clone)]
#[archive(check_bytes)]
pub struct QuantizationMetadata {
    /// Quantization scales
    pub scale: Vec<f32>,
    /// Zero points for asymmetric quantization
    pub zero_point: Vec<i32>,
    /// Group size for group-wise quantization (None for per-tensor)
    pub group_size: Option<usize>,
}

/// Calculate xxHash3 of a byte slice
pub fn hash_name(name: &str) -> u64 {
    use xxhash_rust::xxh3::xxh3_64;
    xxh3_64(name.as_bytes())
}

/// Calculate alignment padding needed
pub fn calculate_padding(offset: u64, alignment: usize) -> u64 {
    let remainder = offset % alignment as u64;
    if remainder == 0 {
        0
    } else {
        alignment as u64 - remainder
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_version() {
        assert_eq!(CURRENT_VERSION.major, 1);
        assert_eq!(CURRENT_VERSION.minor, 0);
    }

    #[test]
    fn test_magic_bytes() {
        assert_eq!(&MAGIC[0..6], b"RULLUR");
        assert_eq!(MAGIC[6], 0x00);
        assert_eq!(MAGIC[7], 0x01);
    }

    #[test]
    fn test_data_type_sizes() {
        assert_eq!(DataType::F32.element_size(), 4);
        assert_eq!(DataType::F16.element_size(), 2);
        assert_eq!(DataType::BF16.element_size(), 2);
        assert_eq!(DataType::INT8.element_size(), 1);
        assert_eq!(DataType::INT4.element_size(), 1);
        assert_eq!(DataType::NF4.element_size(), 1);
    }

    #[test]
    fn test_data_type_quantized() {
        assert!(!DataType::F32.is_quantized());
        assert!(!DataType::F16.is_quantized());
        assert!(!DataType::BF16.is_quantized());
        assert!(DataType::INT8.is_quantized());
        assert!(DataType::INT4.is_quantized());
        assert!(DataType::NF4.is_quantized());
    }

    #[test]
    fn test_data_type_packed() {
        assert!(!DataType::F32.is_packed());
        assert!(!DataType::INT8.is_packed());
        assert!(DataType::INT4.is_packed());
        assert!(DataType::NF4.is_packed());
    }

    #[test]
    fn test_hash_name() {
        let hash1 = hash_name("model.layers.0.weight");
        let hash2 = hash_name("model.layers.1.weight");
        assert_ne!(hash1, hash2);

        // Same name should give same hash
        let hash3 = hash_name("model.layers.0.weight");
        assert_eq!(hash1, hash3);
    }

    #[test]
    fn test_calculate_padding() {
        assert_eq!(calculate_padding(0, 64), 0);
        assert_eq!(calculate_padding(1, 64), 63);
        assert_eq!(calculate_padding(64, 64), 0);
        assert_eq!(calculate_padding(65, 64), 63);
        assert_eq!(calculate_padding(100, 64), 28);
    }

    #[test]
    fn test_rkyv_roundtrip() {
        let metadata = RullurMetadata {
            architecture: "Llama-2-7B".to_string(),
            hidden_size: 4096,
            num_layers: 32,
            num_heads: 32,
            num_kv_heads: 32,
            vocab_size: 32000,
            max_seq_len: 2048,
            tensor_count: 291,
            total_size: 26_000_000_000,
            creation_time: 1234567890,
            source_format: "safetensors".to_string(),
        };

        // Serialize with RKYV
        let bytes = rkyv::to_bytes::<_, 256>(&metadata).unwrap();

        // Deserialize
        let archived = rkyv::check_archived_root::<RullurMetadata>(&bytes).unwrap();

        // Verify
        assert_eq!(archived.architecture.as_str(), "Llama-2-7B");
        assert_eq!(archived.hidden_size, 4096);
        assert_eq!(archived.num_layers, 32);
    }
}
