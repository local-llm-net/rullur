//! Rullur - High-Performance LLM Inference Engine
//!
//! This crate re-exports all core functionality and optionally
//! configures high-performance memory allocators.

// Global allocator configuration
#[cfg(feature = "mimalloc")]
#[global_allocator]
static GLOBAL: mimalloc::MiMalloc = mimalloc::MiMalloc;

#[cfg(feature = "jemalloc")]
#[global_allocator]
static GLOBAL: jemallocator::Jemalloc = jemallocator::Jemalloc;

// Re-export all crates
pub use rullur_core as core;
pub use rullur_cpu as cpu;
pub use rullur_decomposer as decomposer;
pub use rullur_executor as executor;
pub use rullur_format as format;
pub use rullur_micro_ops as micro_ops;
pub use rullur_model_loader as model_loader;

/// Get information about the configured allocator
pub fn allocator_info() -> &'static str {
    #[cfg(feature = "mimalloc")]
    {
        "mimalloc (high-performance allocator from Microsoft)"
    }
    #[cfg(feature = "jemalloc")]
    {
        "jemalloc (high-performance allocator from FreeBSD)"
    }
    #[cfg(not(any(feature = "mimalloc", feature = "jemalloc")))]
    {
        "system (default Rust allocator)"
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_allocator_info() {
        let info = allocator_info();
        assert!(!info.is_empty());
        println!("Using allocator: {}", info);
    }
}
