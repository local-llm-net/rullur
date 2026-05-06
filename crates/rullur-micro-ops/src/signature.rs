//! Micro-operation signature for dispatch

use rullur_core::{BackendType, DataType, TensorShape};
use std::hash::{Hash, Hasher};

use crate::MicroOpType;

/// Micro-operation signature for lookup
#[derive(Debug, Clone, PartialEq)]
pub struct MicroOpSignature {
    /// Operation type
    pub op_type: MicroOpType,

    /// Input shapes (for shape-specific kernels)
    pub input_shapes: Vec<TensorShape>,

    /// Backend target
    pub backend: BackendType,

    /// Data type
    pub dtype: DataType,
}

impl Eq for MicroOpSignature {}

impl Hash for MicroOpSignature {
    fn hash<H: Hasher>(&self, state: &mut H) {
        // Hash op type discriminant
        std::mem::discriminant(&self.op_type).hash(state);

        // Hash backend
        self.backend.hash(state);

        // Hash dtype
        self.dtype.hash(state);

        // Hash bucketed shapes for cache efficiency
        for shape in &self.input_shapes {
            shape.bucketed_hash().hash(state);
        }
    }
}

impl MicroOpSignature {
    /// Create a new signature
    pub fn new(
        op_type: MicroOpType,
        input_shapes: Vec<TensorShape>,
        backend: BackendType,
        dtype: DataType,
    ) -> Self {
        Self {
            op_type,
            input_shapes,
            backend,
            dtype,
        }
    }

    /// Check if two signatures are compatible
    pub fn is_compatible(&self, other: &Self) -> bool {
        // Same op type (by discriminant)
        if std::mem::discriminant(&self.op_type) != std::mem::discriminant(&other.op_type) {
            return false;
        }

        // Same backend
        if self.backend != other.backend {
            return false;
        }

        // Compatible dtype (exact match for now)
        if self.dtype != other.dtype {
            return false;
        }

        // Shape compatibility checked by bucketing
        true
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_signature_hash() {
        let sig1 = MicroOpSignature::new(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: 1,
                n: 4096,
                k: 4096,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![
                TensorShape::new(vec![1, 4096], DataType::F16),
                TensorShape::new(vec![4096, 4096], DataType::F16),
            ],
            BackendType::CudaAmpere,
            DataType::F16,
        );

        let sig2 = MicroOpSignature::new(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: 1,
                n: 4000, // Different but will bucket similarly
                k: 4000,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![
                TensorShape::new(vec![1, 4000], DataType::F16),
                TensorShape::new(vec![4000, 4000], DataType::F16),
            ],
            BackendType::CudaAmpere,
            DataType::F16,
        );

        // Should have same hash due to bucketing
        use std::collections::hash_map::DefaultHasher;
        use std::hash::Hasher;

        let mut hasher1 = DefaultHasher::new();
        sig1.hash(&mut hasher1);
        let hash1 = hasher1.finish();

        let mut hasher2 = DefaultHasher::new();
        sig2.hash(&mut hasher2);
        let hash2 = hasher2.finish();

        assert_eq!(hash1, hash2, "Bucketing should produce same hash");
    }

    #[test]
    fn test_signature_compatibility() {
        let sig1 = MicroOpSignature::new(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: 1,
                n: 4096,
                k: 4096,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![],
            BackendType::CudaAmpere,
            DataType::F16,
        );

        let sig2 = MicroOpSignature::new(
            MicroOpType::Gemm {
                trans_a: true, // Different params but same type
                trans_b: true,
                m: 2,
                n: 2048,
                k: 2048,
                alpha: 2.0,
                beta: 1.0,
            },
            vec![],
            BackendType::CudaAmpere,
            DataType::F16,
        );

        let sig3 = MicroOpSignature::new(
            MicroOpType::Swiglu,
            vec![],
            BackendType::CudaAmpere,
            DataType::F16,
        );

        assert!(
            sig1.is_compatible(&sig2),
            "Same GEMM type should be compatible"
        );
        assert!(
            !sig1.is_compatible(&sig3),
            "Different types should not be compatible"
        );
    }
}
