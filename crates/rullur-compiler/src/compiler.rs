//! Main graph compiler implementation

use crate::{
    passes::PassManager,
    template::{GraphTemplate, TemplateCache},
    CompilationStats, Result,
};
use rullur_decomposer::graph::ComputeGraph;
use rullur_model_loader::metadata::ModelArchitecture;
use std::sync::Arc;
use std::time::Instant;

/// Optimization level for compilation
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OptimizationLevel {
    /// No optimization (O0) - for debugging
    None,

    /// Basic optimization (O1) - fast compile, some optimizations
    Basic,

    /// Standard optimization (O2) - balanced compile time and performance
    Standard,

    /// Aggressive optimization (O3) - slow compile, maximum performance
    Aggressive,
}

impl Default for OptimizationLevel {
    fn default() -> Self {
        Self::Standard
    }
}

/// Configuration for the graph compiler
#[derive(Debug, Clone)]
pub struct CompilerConfig {
    /// Optimization level
    pub optimization_level: OptimizationLevel,

    /// Enable template caching (Aegaeon-style component reuse)
    pub enable_template_cache: bool,

    /// Enable fusion detection
    pub enable_fusion: bool,

    /// Enable constant folding
    pub enable_constant_folding: bool,

    /// Enable dead code elimination
    pub enable_dead_code_elimination: bool,

    /// Enable memory layout optimization
    pub enable_memory_optimization: bool,

    /// Enable operation reordering
    pub enable_operation_reordering: bool,

    /// Print compilation statistics
    pub print_stats: bool,
}

impl Default for CompilerConfig {
    fn default() -> Self {
        Self {
            optimization_level: OptimizationLevel::Standard,
            enable_template_cache: true,
            enable_fusion: true,
            enable_constant_folding: true,
            enable_dead_code_elimination: true,
            enable_memory_optimization: true,
            enable_operation_reordering: true,
            print_stats: false,
        }
    }
}

impl CompilerConfig {
    /// Create configuration for a specific optimization level
    pub fn with_level(level: OptimizationLevel) -> Self {
        let mut config = Self::default();
        config.optimization_level = level;

        match level {
            OptimizationLevel::None => {
                config.enable_fusion = false;
                config.enable_constant_folding = false;
                config.enable_dead_code_elimination = false;
                config.enable_memory_optimization = false;
                config.enable_operation_reordering = false;
            }
            OptimizationLevel::Basic => {
                config.enable_fusion = false;
                config.enable_memory_optimization = false;
                config.enable_operation_reordering = false;
            }
            OptimizationLevel::Standard => {
                // All enabled (default)
            }
            OptimizationLevel::Aggressive => {
                // All enabled with multiple passes
            }
        }

        config
    }

    /// Disable all optimizations
    pub fn none() -> Self {
        Self::with_level(OptimizationLevel::None)
    }

    /// Enable verbose output
    pub fn with_stats(mut self) -> Self {
        self.print_stats = true;
        self
    }
}

/// Graph compiler that applies optimization passes
pub struct GraphCompiler {
    config: CompilerConfig,
    pass_manager: PassManager,
    template_cache: Arc<TemplateCache>,
}

impl GraphCompiler {
    /// Create a new graph compiler with the given configuration
    pub fn new(config: CompilerConfig) -> Self {
        let pass_manager = PassManager::new();
        let template_cache = Arc::new(TemplateCache::new());

        Self {
            config,
            pass_manager,
            template_cache,
        }
    }

    /// Create a compiler with default configuration
    pub fn default() -> Self {
        Self::new(CompilerConfig::default())
    }

    /// Compile a computation graph, applying all enabled optimization passes
    pub fn compile(&mut self, mut graph: ComputeGraph) -> Result<(ComputeGraph, CompilationStats)> {
        let start_time = Instant::now();
        let mut stats = CompilationStats::new(graph.ops.len());

        // Check template cache first (Aegaeon-inspired)
        if self.config.enable_template_cache {
            if let Some(architecture) = self.detect_architecture(&graph) {
                if let Some(template) = self.template_cache.get(&architecture) {
                    tracing::info!("Template cache HIT for {:?}", architecture);
                    stats.template_cache_hit = true;

                    // Apply cached template optimizations
                    graph = self.apply_template(&graph, &template)?;
                    stats.ops_after = graph.ops.len();
                    stats.compile_time_us = start_time.elapsed().as_micros() as u64;

                    // Generate memory plan even for cached templates
                    let planner = crate::memory_planner::MemoryPlanner::new();
                    if let Ok(memory_plan) = planner.plan(&graph) {
                        stats.memory_plan = Some(memory_plan);
                    }

                    if self.config.print_stats {
                        stats.print_summary();
                    }

                    return Ok((graph, stats));
                }
            }
        }

        // Apply optimization passes in order
        if self.config.enable_constant_folding {
            let before = graph.ops.len();
            graph = self.pass_manager.run_constant_folding(graph)?;
            stats.constants_folded = before - graph.ops.len();
        }

        if self.config.enable_dead_code_elimination {
            let before = graph.ops.len();
            graph = self.pass_manager.run_dead_code_elimination(graph)?;
            stats.ops_removed += before - graph.ops.len();
        }

        if self.config.enable_fusion {
            let before = graph.ops.len();
            graph = self.pass_manager.run_fusion_detection(graph)?;
            stats.ops_fused = before - graph.ops.len();
        }

        if self.config.enable_memory_optimization {
            graph = self.pass_manager.run_memory_optimization(graph)?;
        }

        if self.config.enable_operation_reordering {
            graph = self.pass_manager.run_operation_reordering(graph)?;
        }

        // For aggressive optimization, run multiple passes
        if self.config.optimization_level == OptimizationLevel::Aggressive {
            // Second pass of DCE after fusion
            if self.config.enable_dead_code_elimination {
                let before = graph.ops.len();
                graph = self.pass_manager.run_dead_code_elimination(graph)?;
                stats.ops_removed += before - graph.ops.len();
            }
        }

        stats.ops_after = graph.ops.len();
        stats.compile_time_us = start_time.elapsed().as_micros() as u64;

        // Cache the compiled template if enabled
        if self.config.enable_template_cache {
            if let Some(architecture) = self.detect_architecture(&graph) {
                let template = GraphTemplate::from_graph(&graph);
                self.template_cache.insert(architecture, template);
                tracing::info!("Cached template for {:?}", architecture);
            }
        }

        // Generate memory plan for zero-allocation inference
        let planner = crate::memory_planner::MemoryPlanner::new();
        if let Ok(memory_plan) = planner.plan(&graph) {
            stats.memory_plan = Some(memory_plan);
        }

        if self.config.print_stats {
            stats.print_summary();
        }

        Ok((graph, stats))
    }

    /// Detect the model architecture from the graph structure
    fn detect_architecture(&self, graph: &ComputeGraph) -> Option<ModelArchitecture> {
        // Simple heuristic: check for sliding window attention
        let has_sliding_window = graph.ops.iter().any(|op| {
            matches!(
                op.op_type,
                rullur_micro_ops::MicroOpType::SlidingWindowAttention { .. }
            )
        });

        if has_sliding_window {
            return Some(ModelArchitecture::Mistral);
        }

        // Check for standard attention (likely LLaMA)
        let has_attention = graph
            .ops
            .iter()
            .any(|op| matches!(op.op_type, rullur_micro_ops::MicroOpType::Attention { .. }));

        if has_attention {
            return Some(ModelArchitecture::Llama);
        }

        None
    }

    /// Apply a cached template to a graph
    fn apply_template(
        &self,
        graph: &ComputeGraph,
        template: &GraphTemplate,
    ) -> Result<ComputeGraph> {
        // For now, just return the original graph
        // In a full implementation, this would:
        // 1. Map the template structure to the new graph
        // 2. Apply pre-computed fusion patterns
        // 3. Reuse optimized memory layouts
        Ok(graph.clone())
    }

    /// Get compilation statistics summary
    pub fn get_cache_stats(&self) -> (usize, usize) {
        let hits = self.template_cache.hits();
        let misses = self.template_cache.misses();
        (hits, misses)
    }

    /// Clear the template cache
    pub fn clear_cache(&mut self) {
        self.template_cache.clear();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_compiler_config_levels() {
        let none = CompilerConfig::none();
        assert_eq!(none.optimization_level, OptimizationLevel::None);
        assert!(!none.enable_fusion);

        let basic = CompilerConfig::with_level(OptimizationLevel::Basic);
        assert!(basic.enable_constant_folding);
        assert!(!basic.enable_fusion);

        let standard = CompilerConfig::with_level(OptimizationLevel::Standard);
        assert!(standard.enable_fusion);
        assert!(standard.enable_memory_optimization);
    }

    #[test]
    fn test_compiler_creation() {
        let compiler = GraphCompiler::new(CompilerConfig::default());
        assert_eq!(
            compiler.config.optimization_level,
            OptimizationLevel::Standard
        );
    }
}
