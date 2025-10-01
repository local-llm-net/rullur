//! Rullur CPU Backend
//!
//! CPU implementation of the Rullur backend using BLAS/LAPACK for optimized
//! linear algebra operations.

pub mod backend;
pub mod allocator;
pub mod ops;
pub mod quantized_ops;

pub use backend::CpuBackend;
pub use allocator::CpuAllocator;
