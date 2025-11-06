//! Optimization passes for the graph compiler
//!
//! Implements 5 core optimization passes inspired by Modular MAX:
//! 1. Constant Folding
//! 2. Dead Code Elimination
//! 3. Fusion Detection
//! 4. Memory Layout Optimization
//! 5. Operation Reordering

pub mod constant_folding;
pub mod dead_code_elimination;
pub mod fusion_detection;
pub mod memory_optimization;
pub mod operation_reordering;

use crate::Result;
use rullur_decomposer::graph::ComputeGraph;

/// Trait for optimization passes
pub trait OptimizationPass: Send + Sync {
    /// Name of this pass
    fn name(&self) -> &str;

    /// Run the optimization pass on a graph
    fn run(&self, graph: ComputeGraph) -> Result<ComputeGraph>;

    /// Whether this pass modifies the graph structure
    fn is_destructive(&self) -> bool {
        true
    }
}

/// Manager for running optimization passes
pub struct PassManager {
    passes: Vec<Box<dyn OptimizationPass>>,
}

impl PassManager {
    pub fn new() -> Self {
        Self {
            passes: Vec::new(),
        }
    }

    /// Register an optimization pass
    pub fn register(&mut self, pass: Box<dyn OptimizationPass>) {
        self.passes.push(pass);
    }

    /// Run all registered passes in order
    pub fn run_all(&self, mut graph: ComputeGraph) -> Result<ComputeGraph> {
        for pass in &self.passes {
            tracing::debug!("Running pass: {}", pass.name());
            graph = pass.run(graph)?;
        }
        Ok(graph)
    }

    /// Run constant folding pass
    pub fn run_constant_folding(&self, graph: ComputeGraph) -> Result<ComputeGraph> {
        let pass = constant_folding::ConstantFoldingPass::new();
        pass.run(graph)
    }

    /// Run dead code elimination pass
    pub fn run_dead_code_elimination(&self, graph: ComputeGraph) -> Result<ComputeGraph> {
        let pass = dead_code_elimination::DeadCodeEliminationPass::new();
        pass.run(graph)
    }

    /// Run fusion detection pass
    pub fn run_fusion_detection(&self, graph: ComputeGraph) -> Result<ComputeGraph> {
        let pass = fusion_detection::FusionDetectionPass::new();
        pass.run(graph)
    }

    /// Run memory optimization pass
    pub fn run_memory_optimization(&self, graph: ComputeGraph) -> Result<ComputeGraph> {
        let pass = memory_optimization::MemoryOptimizationPass::new();
        pass.run(graph)
    }

    /// Run operation reordering pass
    pub fn run_operation_reordering(&self, graph: ComputeGraph) -> Result<ComputeGraph> {
        let pass = operation_reordering::OperationReorderingPass::new();
        pass.run(graph)
    }
}

impl Default for PassManager {
    fn default() -> Self {
        Self::new()
    }
}
