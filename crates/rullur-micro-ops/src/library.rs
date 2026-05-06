//! Micro-operation library and dispatch

use dashmap::DashMap;
use parking_lot::RwLock;
use rullur_core::{Result, RullurError};
use std::sync::Arc;

use crate::MicroOpSignature;

/// Kernel executor function pointer
pub type KernelExecutor = unsafe fn(
    inputs: &[*const u8],
    outputs: &[*mut u8],
    params: *const u8,
    stream: *mut std::ffi::c_void,
) -> Result<()>;

/// Implementation ID
pub type ImplId = u64;

/// Micro-operation library
pub struct MicroOpLibrary {
    /// Registry of implementations
    ops: DashMap<MicroOpSignature, MicroOpImplementation>,

    /// Performance cache (signature -> best implementation)
    perf_cache: DashMap<u64, ImplId>, // Using hash instead of full signature

    /// Next implementation ID
    next_id: Arc<RwLock<ImplId>>,
}

/// Micro-operation implementation
#[derive(Clone)]
pub struct MicroOpImplementation {
    /// Implementation ID
    pub id: ImplId,

    /// Kernel executor function
    pub execute: KernelExecutor,

    /// Priority (higher = preferred)
    pub priority: u32,

    /// Performance estimate (microseconds)
    pub estimated_latency_us: f64,
}

impl MicroOpLibrary {
    /// Create a new micro-op library
    pub fn new() -> Self {
        Self {
            ops: DashMap::new(),
            perf_cache: DashMap::new(),
            next_id: Arc::new(RwLock::new(0)),
        }
    }

    /// Register a micro-op implementation
    pub fn register(
        &self,
        signature: MicroOpSignature,
        execute: KernelExecutor,
        priority: u32,
        estimated_latency_us: f64,
    ) -> ImplId {
        let id = {
            let mut next = self.next_id.write();
            let id = *next;
            *next += 1;
            id
        };

        let implementation = MicroOpImplementation {
            id,
            execute,
            priority,
            estimated_latency_us,
        };

        self.ops.insert(signature, implementation);
        id
    }

    /// Lookup implementation by signature (fast path)
    pub fn lookup(&self, signature: &MicroOpSignature) -> Result<MicroOpImplementation> {
        // Compute hash for perf cache
        use std::collections::hash_map::DefaultHasher;
        use std::hash::{Hash, Hasher};

        let mut hasher = DefaultHasher::new();
        signature.hash(&mut hasher);
        let hash = hasher.finish();

        // Check perf cache
        if let Some(entry) = self.perf_cache.get(&hash) {
            let impl_id = *entry;
            // Find implementation by ID
            for entry in self.ops.iter() {
                if entry.value().id == impl_id {
                    return Ok(entry.value().clone());
                }
            }
        }

        // Exact match
        if let Some(entry) = self.ops.get(signature) {
            let impl_ = entry.value().clone();
            self.perf_cache.insert(hash, impl_.id);
            return Ok(impl_);
        }

        // Compatible variant
        self.find_compatible_variant(signature, hash)
    }

    /// Find a compatible variant
    fn find_compatible_variant(
        &self,
        signature: &MicroOpSignature,
        hash: u64,
    ) -> Result<MicroOpImplementation> {
        let mut candidates = Vec::new();

        for entry in self.ops.iter() {
            if signature.is_compatible(entry.key()) {
                candidates.push(entry.value().clone());
            }
        }

        if candidates.is_empty() {
            return Err(RullurError::UnsupportedOp(format!(
                "No implementation found for {:?}",
                signature.op_type
            )));
        }

        // Select best by priority
        let best = candidates
            .into_iter()
            .max_by_key(|impl_| impl_.priority)
            .unwrap();

        // Cache for next time
        self.perf_cache.insert(hash, best.id);

        Ok(best)
    }

    /// Clear performance cache
    pub fn clear_cache(&self) {
        self.perf_cache.clear();
    }

    /// Get number of registered implementations
    pub fn num_implementations(&self) -> usize {
        self.ops.len()
    }

    /// Get cache hit rate (for monitoring)
    pub fn cache_size(&self) -> usize {
        self.perf_cache.len()
    }
}

impl Default for MicroOpLibrary {
    fn default() -> Self {
        Self::new()
    }
}

// Dummy kernel for testing
#[allow(dead_code)]
unsafe fn dummy_kernel(
    _inputs: &[*const u8],
    _outputs: &[*mut u8],
    _params: *const u8,
    _stream: *mut std::ffi::c_void,
) -> Result<()> {
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::MicroOpType;
    use rullur_core::{BackendType, DataType};

    #[test]
    fn test_library_registration() {
        let library = MicroOpLibrary::new();

        let sig = MicroOpSignature::new(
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

        let id = library.register(sig.clone(), dummy_kernel, 100, 10.0);
        assert_eq!(id, 0);

        let impl_ = library.lookup(&sig).unwrap();
        assert_eq!(impl_.id, 0);
        assert_eq!(impl_.priority, 100);
    }

    #[test]
    fn test_library_cache() {
        let library = MicroOpLibrary::new();

        let sig = MicroOpSignature::new(
            MicroOpType::Swiglu,
            vec![],
            BackendType::CudaAmpere,
            DataType::F16,
        );

        library.register(sig.clone(), dummy_kernel, 100, 5.0);

        // First lookup (miss)
        assert_eq!(library.cache_size(), 0);
        library.lookup(&sig).unwrap();

        // Second lookup (hit)
        assert_eq!(library.cache_size(), 1);
        library.lookup(&sig).unwrap();
        assert_eq!(library.cache_size(), 1);
    }

    #[test]
    fn test_compatible_variant() {
        let library = MicroOpLibrary::new();

        // Register one GEMM implementation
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

        library.register(sig1, dummy_kernel, 100, 10.0);

        // Lookup with slightly different params
        let sig2 = MicroOpSignature::new(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: 1,
                n: 2048, // Different size
                k: 2048,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![],
            BackendType::CudaAmpere,
            DataType::F16,
        );

        // Should find compatible variant
        let impl_ = library.lookup(&sig2).unwrap();
        assert_eq!(impl_.id, 0);
    }

    #[test]
    fn test_unsupported_op() {
        let library = MicroOpLibrary::new();

        let sig = MicroOpSignature::new(
            MicroOpType::Swiglu,
            vec![],
            BackendType::CudaAmpere,
            DataType::F16,
        );

        let result = library.lookup(&sig);
        assert!(result.is_err());
    }

    #[test]
    fn test_priority_selection() {
        let library = MicroOpLibrary::new();

        // Create two different op types so they require compatible variant lookup
        let sig_low = MicroOpSignature::new(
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

        // Register low priority implementation
        library.register(sig_low.clone(), dummy_kernel, 50, 20.0);

        // Register high priority implementation with same signature type
        let sig_high = MicroOpSignature::new(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: true, // Different transpose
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

        let high_id = library.register(sig_high, dummy_kernel, 200, 5.0);

        // Lookup with a third signature that needs compatible variant
        let sig_query = MicroOpSignature::new(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: 2,    // Different M
                n: 2048, // Different size
                k: 2048,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![],
            BackendType::CudaAmpere,
            DataType::F16,
        );

        // Should find compatible variant and select high priority
        let impl_ = library.lookup(&sig_query).unwrap();
        assert_eq!(impl_.id, high_id);
        assert_eq!(impl_.priority, 200);
    }
}
