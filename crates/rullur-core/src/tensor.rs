//! Tensor type definitions

use serde::{Deserialize, Serialize};
use std::collections::hash_map::DefaultHasher;
use std::hash::{Hash, Hasher};

use crate::types::BufferId;

/// Tensor shape with layout information
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorShape {
    /// Dimensions [batch, seq_len, hidden_dim, ...]
    pub dims: Vec<usize>,

    /// Data type
    pub dtype: DataType,

    /// Memory layout
    pub layout: TensorLayout,
}

impl TensorShape {
    /// Create a new tensor shape
    pub fn new(dims: Vec<usize>, dtype: DataType) -> Self {
        Self {
            dims,
            dtype,
            layout: TensorLayout::RowMajor,
        }
    }

    /// Get the total number of elements
    pub fn num_elements(&self) -> usize {
        self.dims.iter().product()
    }

    /// Get the size in bytes
    pub fn size_bytes(&self) -> usize {
        if self.dtype.is_packed() {
            self.dtype.packed_size_bytes(self.num_elements())
        } else {
            self.num_elements() * self.dtype.size_bytes()
        }
    }

    /// Get the rank (number of dimensions)
    pub fn rank(&self) -> usize {
        self.dims.len()
    }

    /// Compute a bucketed hash for dispatch caching
    pub fn bucketed_hash(&self) -> u64 {
        let mut hasher = DefaultHasher::new();

        for &dim in &self.dims {
            // Bucket dimensions to nearest power of 2 for cache efficiency
            let bucketed = Self::bucket_dimension(dim);
            bucketed.hash(&mut hasher);
        }

        self.dtype.hash(&mut hasher);
        hasher.finish()
    }

    fn bucket_dimension(dim: usize) -> usize {
        match dim {
            0..=64 => dim,
            65..=128 => 128,
            129..=256 => 256,
            257..=512 => 512,
            513..=1024 => 1024,
            1025..=2048 => 2048,
            2049..=4096 => 4096,
            _ => 8192,
        }
    }
}

/// Data types supported by Rullur
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum DataType {
    /// 32-bit float
    F32,
    /// 16-bit float
    F16,
    /// Brain float 16
    BF16,
    /// 32-bit unsigned integer (for index/ID tensors like token IDs)
    U32,
    /// 8-bit integer
    INT8,
    /// 4-bit integer (packed)
    INT4,
    /// NormalFloat 4-bit (packed)
    NF4,
    /// 8-bit float (E4M3)
    FP8E4M3,
    /// 8-bit float (E5M2)
    FP8E5M2,
    /// TurboQuant 4-bit (compressed indices + per-vector norms)
    TQ4,
    /// TurboQuant 3-bit (compressed indices + per-vector norms)
    TQ3,
}

impl DataType {
    /// Get size in bytes for non-packed types
    pub fn size_bytes(&self) -> usize {
        match self {
            DataType::F32 | DataType::U32 => 4,
            DataType::F16 | DataType::BF16 => 2,
            DataType::INT8 | DataType::FP8E4M3 | DataType::FP8E5M2 => 1,
            DataType::TQ4 => 1, // uint8 indices (4-bit packed into uint8 during storage)
            DataType::TQ3 => 1, // uint8 indices (3-bit stored in uint8 with padding)
            DataType::INT4 | DataType::NF4 => {
                panic!("Packed types, use packed_size_bytes")
            }
        }
    }

    /// Get size in bytes for packed types
    pub fn packed_size_bytes(&self, num_elements: usize) -> usize {
        match self {
            DataType::INT4 | DataType::NF4 => num_elements.div_ceil(2),
            DataType::TQ4 | DataType::TQ3 => num_elements, // uint8 indices
            _ => num_elements * self.size_bytes(),
        }
    }

    /// Check if this is a quantized type
    pub fn is_quantized(&self) -> bool {
        matches!(
            self,
            DataType::INT8 | DataType::INT4 | DataType::NF4 | DataType::TQ4 | DataType::TQ3
        )
    }

    /// Check if this is a floating point type
    pub fn is_float(&self) -> bool {
        matches!(
            self,
            DataType::F32 | DataType::F16 | DataType::BF16 | DataType::FP8E4M3 | DataType::FP8E5M2
        )
    }

    /// Check if this is an integer type (not quantized/packed)
    pub fn is_integer(&self) -> bool {
        matches!(self, DataType::U32 | DataType::INT8)
    }

    /// Check if this is a TurboQuant compressed type
    pub fn is_turboquant(&self) -> bool {
        matches!(self, DataType::TQ4 | DataType::TQ3)
    }

    /// Get the bit width for TurboQuant types
    pub fn turboquant_bits(&self) -> Option<usize> {
        match self {
            DataType::TQ4 => Some(4),
            DataType::TQ3 => Some(3),
            _ => None,
        }
    }

    /// Check if this type uses packed storage
    pub fn is_packed(&self) -> bool {
        matches!(
            self,
            DataType::INT4 | DataType::NF4 | DataType::TQ4 | DataType::TQ3
        )
    }
}

/// Memory layout for tensors
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum TensorLayout {
    /// C-style row-major (default)
    RowMajor,
    /// Fortran-style column-major
    ColumnMajor,
    /// Optimized for tensor cores (NVIDIA)
    TensorCoreOptimized,
    /// Packed format (for quantized weights)
    Packed,
}

/// Unique identifier for tensors
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub struct TensorId(pub u64);

impl TensorId {
    /// Create a new tensor ID
    pub fn new(id: u64) -> Self {
        Self(id)
    }

    /// Create an input tensor ID
    pub fn input() -> Self {
        Self(u64::MAX - 1)
    }

    /// Create an output tensor ID
    pub fn output() -> Self {
        Self(u64::MAX)
    }

    /// Create a tensor ID for an activation
    pub fn activation(layer: usize, name: &str) -> Self {
        let mut hasher = DefaultHasher::new();
        layer.hash(&mut hasher);
        name.hash(&mut hasher);
        Self(hasher.finish())
    }
}

/// Tensor storage handle
#[derive(Debug, Clone)]
pub struct TensorStorage {
    /// Buffer ID for actual memory
    pub buffer_id: BufferId,
    /// Tensor shape
    pub shape: TensorShape,
    /// Offset in buffer
    pub offset: usize,
    /// Strides for each dimension
    pub strides: Vec<usize>,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tensor_shape_size() {
        let shape = TensorShape::new(vec![2, 3, 4], DataType::F32);
        assert_eq!(shape.num_elements(), 24);
        assert_eq!(shape.size_bytes(), 96);
    }

    #[test]
    fn test_packed_types() {
        let shape = TensorShape::new(vec![100], DataType::INT4);
        assert_eq!(shape.size_bytes(), 50); // 100 elements / 2
    }

    #[test]
    fn test_bucketing() {
        let shape1 = TensorShape::new(vec![1024], DataType::F16);
        let shape2 = TensorShape::new(vec![1000], DataType::F16);

        // Both should bucket to 1024
        assert_eq!(shape1.bucketed_hash(), shape2.bucketed_hash());
    }
}
