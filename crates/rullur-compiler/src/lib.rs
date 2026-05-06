//! Graph Compiler for Rullur
//!
//! This crate implements a graph compiler that optimizes computation graphs
//! for better performance. It combines techniques from:
//! - **Modular MAX**: Graph optimization passes (constant folding, fusion, etc.)
//! - **Aegaeon**: Component reuse via graph templates (97% overhead reduction)
//!
//! # Architecture
//!
//! ```text
//! Input Graph → Template Cache Check → Optimization Passes → Optimized Graph
//!                      ↓
//!              Reuse if available
//!              (97% overhead savings)
//! ```
//!
//! # Optimization Passes
//!
//! 1. **Constant Folding**: Evaluate compile-time constants
//! 2. **Dead Code Elimination**: Remove unused operations
//! 3. **Fusion Detection**: Identify fusion opportunities (RmsNorm+GEMM, etc.)
//! 4. **Memory Layout Optimization**: Minimize data movement
//! 5. **Operation Reordering**: Improve cache locality
//!
//! # Expected Performance Impact
//!
//! - Graph compiler passes: **+25-35% speedup**
//! - Template reuse: **97% overhead reduction** for multi-model
//! - Combined: **Target 70-80% of MAX performance**

pub mod analysis;
pub mod compiler;
pub mod flop_counter;
pub mod fusion;
pub mod memory_planner;
pub mod passes;
pub mod statistics;
pub mod template;

pub use compiler::{CompilerConfig, GraphCompiler, OptimizationLevel};
pub use flop_counter::{FlopCount, FlopCounter, GraphAnalysis};
pub use fusion::{FusionOpportunity, FusionPattern};
pub use memory_planner::{MemoryPlan, MemoryPlanner};
pub use passes::{OptimizationPass, PassManager};
pub use statistics::{
    BottleneckType, CompilerStatistics, FusionStatistics, GraphMetrics, PassStatistics,
    PatternStats,
};
pub use template::{GraphTemplate, TemplateCache, TemplateRegistry};

use rullur_core::RullurError;

/// Result type for compiler operations
pub type Result<T> = std::result::Result<T, RullurError>;

/// Statistics about a compilation pass
#[derive(Debug, Clone)]
pub struct CompilationStats {
    /// Number of operations before optimization
    pub ops_before: usize,

    /// Number of operations after optimization
    pub ops_after: usize,

    /// Number of operations removed
    pub ops_removed: usize,

    /// Number of operations fused
    pub ops_fused: usize,

    /// Number of constants folded
    pub constants_folded: usize,

    /// Time spent in compilation (microseconds)
    pub compile_time_us: u64,

    /// Whether a cached template was used
    pub template_cache_hit: bool,

    /// Memory plan (if computed)
    pub memory_plan: Option<MemoryPlan>,
}

impl CompilationStats {
    pub fn new(ops_before: usize) -> Self {
        Self {
            ops_before,
            ops_after: ops_before,
            ops_removed: 0,
            ops_fused: 0,
            constants_folded: 0,
            compile_time_us: 0,
            template_cache_hit: false,
            memory_plan: None,
        }
    }

    /// Calculate the reduction ratio
    pub fn reduction_ratio(&self) -> f64 {
        if self.ops_before == 0 {
            return 0.0;
        }
        (self.ops_before - self.ops_after) as f64 / self.ops_before as f64
    }

    /// Print a summary of compilation statistics
    pub fn print_summary(&self) {
        println!("Compilation Statistics:");
        println!(
            "  Operations: {} → {} ({:.1}% reduction)",
            self.ops_before,
            self.ops_after,
            self.reduction_ratio() * 100.0
        );
        println!("  Removed: {}", self.ops_removed);
        println!("  Fused: {}", self.ops_fused);
        println!("  Constants folded: {}", self.constants_folded);
        println!(
            "  Compile time: {:.2} ms",
            self.compile_time_us as f64 / 1000.0
        );
        println!(
            "  Template cache: {}",
            if self.template_cache_hit {
                "HIT ✓"
            } else {
                "MISS"
            }
        );

        if let Some(ref plan) = self.memory_plan {
            println!("\nMemory Plan:");
            println!(
                "  Weights: {:.2} MB ({} tensors)",
                plan.weight_memory_bytes as f64 / 1024.0 / 1024.0,
                plan.weight_tensors.len()
            );
            println!(
                "  Peak Activations: {:.2} MB ({} tensors)",
                plan.peak_activation_bytes as f64 / 1024.0 / 1024.0,
                plan.activation_tensors.len()
            );
            println!(
                "  KV Cache: {:.2} MB ({} tensors)",
                plan.kv_cache_memory_bytes as f64 / 1024.0 / 1024.0,
                plan.kv_cache_tensors.len()
            );
            println!(
                "  Total: {:.2} MB",
                plan.total_memory_bytes() as f64 / 1024.0 / 1024.0
            );
            println!("  Memory reuse groups: {}", plan.reuse_groups.len());
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compilation_stats() {
        let mut stats = CompilationStats::new(100);
        stats.ops_after = 75;
        stats.ops_removed = 15;
        stats.ops_fused = 10;

        assert_eq!(stats.reduction_ratio(), 0.25);
    }
}
