//! Detailed compilation statistics
//!
//! Provides fine-grained statistics for:
//! - Per-pass timing and measurements
//! - Fusion pattern detection results
//! - Memory bandwidth estimation
//! - FLOP counting integration

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Statistics for a single optimization pass
#[derive(Debug, Clone, Default)]
pub struct PassStatistics {
    /// Name of the pass
    pub name: String,

    /// Time spent in this pass
    pub duration: Duration,

    /// Number of operations before the pass
    pub ops_before: usize,

    /// Number of operations after the pass
    pub ops_after: usize,

    /// Number of graph nodes modified
    pub nodes_modified: usize,

    /// Number of graph edges modified
    pub edges_modified: usize,

    /// Additional pass-specific metrics
    pub metrics: HashMap<String, f64>,
}

impl PassStatistics {
    /// Create new pass statistics
    pub fn new(name: impl Into<String>) -> Self {
        Self {
            name: name.into(),
            ..Default::default()
        }
    }

    /// Calculate the reduction ratio for this pass
    pub fn reduction_ratio(&self) -> f64 {
        if self.ops_before == 0 {
            return 0.0;
        }
        (self.ops_before - self.ops_after) as f64 / self.ops_before as f64
    }

    /// Record a custom metric
    pub fn record_metric(&mut self, name: impl Into<String>, value: f64) {
        self.metrics.insert(name.into(), value);
    }
}

/// Statistics for fusion pattern detection
#[derive(Debug, Clone, Default)]
pub struct FusionStatistics {
    /// Total fusion opportunities detected
    pub opportunities_detected: usize,

    /// Opportunities successfully applied
    pub opportunities_applied: usize,

    /// Breakdown by pattern type
    pub patterns: HashMap<String, PatternStats>,

    /// Estimated speedup from fusions
    pub estimated_speedup: f64,

    /// Memory bandwidth saved (bytes)
    pub memory_bandwidth_saved: u64,
}

/// Statistics for a specific fusion pattern
#[derive(Debug, Clone, Default)]
pub struct PatternStats {
    /// Number of times this pattern was detected
    pub detected: usize,

    /// Number of times this pattern was applied
    pub applied: usize,

    /// Estimated speedup for this pattern
    pub estimated_speedup: f64,

    /// Memory bandwidth saved by this pattern
    pub bandwidth_saved: u64,
}

impl FusionStatistics {
    /// Create new fusion statistics
    pub fn new() -> Self {
        Self::default()
    }

    /// Record a pattern detection
    pub fn record_detection(&mut self, pattern: impl Into<String>) {
        self.opportunities_detected += 1;
        let pattern = pattern.into();
        self.patterns.entry(pattern).or_default().detected += 1;
    }

    /// Record a pattern application
    pub fn record_application(
        &mut self,
        pattern: impl Into<String>,
        speedup: f64,
        bandwidth_saved: u64,
    ) {
        self.opportunities_applied += 1;
        let pattern = pattern.into();
        let stats = self.patterns.entry(pattern).or_default();
        stats.applied += 1;
        stats.estimated_speedup = speedup;
        stats.bandwidth_saved = bandwidth_saved;

        // Update totals
        self.estimated_speedup += speedup;
        self.memory_bandwidth_saved += bandwidth_saved;
    }

    /// Get success rate (applied / detected)
    pub fn success_rate(&self) -> f64 {
        if self.opportunities_detected == 0 {
            return 0.0;
        }
        self.opportunities_applied as f64 / self.opportunities_detected as f64
    }
}

/// Comprehensive compiler statistics
#[derive(Debug, Clone, Default)]
pub struct CompilerStatistics {
    /// Total compilation time
    pub total_time: Duration,

    /// Time breakdown by phase
    pub phase_times: HashMap<String, Duration>,

    /// Per-pass statistics
    pub pass_stats: Vec<PassStatistics>,

    /// Fusion statistics
    pub fusion_stats: FusionStatistics,

    /// Graph statistics before optimization
    pub graph_before: GraphMetrics,

    /// Graph statistics after optimization
    pub graph_after: GraphMetrics,

    /// Total FLOPs in the graph
    pub total_flops: u64,

    /// Theoretical peak FLOPS (if known)
    pub peak_flops: Option<f64>,

    /// Estimated arithmetic intensity (FLOPs / byte)
    pub arithmetic_intensity: f64,

    /// Memory-bound vs compute-bound classification
    pub bottleneck: BottleneckType,
}

/// Graph-level metrics
#[derive(Debug, Clone, Default)]
pub struct GraphMetrics {
    /// Number of operations
    pub num_ops: usize,

    /// Number of tensors
    pub num_tensors: usize,

    /// Total memory footprint (bytes)
    pub memory_bytes: u64,

    /// Graph depth (longest path)
    pub depth: usize,

    /// Average operation fanout
    pub avg_fanout: f64,

    /// Operation type breakdown
    pub op_counts: HashMap<String, usize>,
}

/// Classification of computational bottleneck
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum BottleneckType {
    /// Compute-bound: limited by arithmetic throughput
    ComputeBound,

    /// Memory-bound: limited by memory bandwidth
    MemoryBound,

    /// Balanced or unknown
    #[default]
    Balanced,
}

impl CompilerStatistics {
    /// Create new compiler statistics
    pub fn new() -> Self {
        Self::default()
    }

    /// Start timing a phase
    pub fn start_phase(&mut self, phase: impl Into<String>) -> PhaseTimer {
        PhaseTimer {
            phase: phase.into(),
            start: Instant::now(),
        }
    }

    /// Record phase completion
    pub fn record_phase(&mut self, timer: PhaseTimer) {
        let duration = timer.start.elapsed();
        self.phase_times.insert(timer.phase, duration);
        self.total_time += duration;
    }

    /// Add pass statistics
    pub fn add_pass_stats(&mut self, stats: PassStatistics) {
        self.total_time += stats.duration;
        self.pass_stats.push(stats);
    }

    /// Calculate overall reduction ratio
    pub fn overall_reduction(&self) -> f64 {
        if self.graph_before.num_ops == 0 {
            return 0.0;
        }
        (self.graph_before.num_ops - self.graph_after.num_ops) as f64
            / self.graph_before.num_ops as f64
    }

    /// Estimate the arithmetic intensity
    pub fn compute_arithmetic_intensity(&mut self) {
        if self.graph_after.memory_bytes == 0 {
            self.arithmetic_intensity = 0.0;
            return;
        }
        self.arithmetic_intensity = self.total_flops as f64 / self.graph_after.memory_bytes as f64;

        // Classify bottleneck based on roofline model
        // Typical GPU has ~10-20 FLOP/byte ridge point
        if self.arithmetic_intensity > 20.0 {
            self.bottleneck = BottleneckType::ComputeBound;
        } else if self.arithmetic_intensity < 5.0 {
            self.bottleneck = BottleneckType::MemoryBound;
        } else {
            self.bottleneck = BottleneckType::Balanced;
        }
    }

    /// Print a detailed summary
    pub fn print_summary(&self) {
        println!("═══════════════════════════════════════════════════════");
        println!("                COMPILATION STATISTICS                  ");
        println!("═══════════════════════════════════════════════════════");

        println!("\n📊 Graph Transformation:");
        println!(
            "   Operations: {} → {} ({:.1}% reduction)",
            self.graph_before.num_ops,
            self.graph_after.num_ops,
            self.overall_reduction() * 100.0
        );
        println!(
            "   Tensors: {} → {}",
            self.graph_before.num_tensors, self.graph_after.num_tensors
        );

        println!("\n⏱️  Timing Breakdown:");
        println!("   Total: {:.2} ms", self.total_time.as_secs_f64() * 1000.0);
        for (phase, duration) in &self.phase_times {
            let pct = duration.as_secs_f64() / self.total_time.as_secs_f64() * 100.0;
            println!(
                "   {} {}: {:.2} ms ({:.1}%)",
                "├─",
                phase,
                duration.as_secs_f64() * 1000.0,
                pct
            );
        }

        println!("\n🔗 Fusion Statistics:");
        println!("   Detected: {}", self.fusion_stats.opportunities_detected);
        println!(
            "   Applied: {} ({:.1}% success rate)",
            self.fusion_stats.opportunities_applied,
            self.fusion_stats.success_rate() * 100.0
        );
        if !self.fusion_stats.patterns.is_empty() {
            println!("   Patterns:");
            for (pattern, stats) in &self.fusion_stats.patterns {
                println!(
                    "     {}: {} detected, {} applied",
                    pattern, stats.detected, stats.applied
                );
            }
        }

        println!("\n💻 Performance Characteristics:");
        println!("   Total FLOPs: {:.2}G", self.total_flops as f64 / 1e9);
        println!(
            "   Memory: {:.2} MB",
            self.graph_after.memory_bytes as f64 / 1024.0 / 1024.0
        );
        println!(
            "   Arithmetic Intensity: {:.2} FLOP/byte",
            self.arithmetic_intensity
        );
        println!("   Bottleneck: {:?}", self.bottleneck);

        if !self.pass_stats.is_empty() {
            println!("\n📋 Per-Pass Details:");
            for stats in &self.pass_stats {
                println!(
                    "   {} {}: {} → {} ops ({:.2} ms)",
                    "├─",
                    stats.name,
                    stats.ops_before,
                    stats.ops_after,
                    stats.duration.as_secs_f64() * 1000.0
                );
            }
        }

        println!("═══════════════════════════════════════════════════════");
    }
}

/// Timer for a compilation phase
pub struct PhaseTimer {
    phase: String,
    start: Instant,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_pass_statistics() {
        let mut stats = PassStatistics::new("test_pass");
        stats.ops_before = 100;
        stats.ops_after = 80;

        assert_eq!(stats.reduction_ratio(), 0.2);

        stats.record_metric("custom", 42.0);
        assert_eq!(stats.metrics.get("custom"), Some(&42.0));
    }

    #[test]
    fn test_fusion_statistics() {
        let mut stats = FusionStatistics::new();

        stats.record_detection("RmsNormGemm");
        stats.record_detection("RmsNormGemm");
        stats.record_application("RmsNormGemm", 1.7, 1000);

        assert_eq!(stats.opportunities_detected, 2);
        assert_eq!(stats.opportunities_applied, 1);
        assert_eq!(stats.success_rate(), 0.5);
    }

    #[test]
    fn test_compiler_statistics() {
        let mut stats = CompilerStatistics::new();

        stats.graph_before.num_ops = 100;
        stats.graph_after.num_ops = 75;

        assert_eq!(stats.overall_reduction(), 0.25);

        stats.total_flops = 1_000_000_000; // 1 GFLOP
        stats.graph_after.memory_bytes = 50_000_000; // 50 MB
        stats.compute_arithmetic_intensity();

        assert_eq!(stats.arithmetic_intensity, 20.0);
    }

    #[test]
    fn test_bottleneck_classification() {
        let mut stats = CompilerStatistics::new();

        // High arithmetic intensity -> compute bound
        stats.total_flops = 1_000_000_000;
        stats.graph_after.memory_bytes = 10_000_000;
        stats.compute_arithmetic_intensity();
        assert_eq!(stats.bottleneck, BottleneckType::ComputeBound);

        // Low arithmetic intensity -> memory bound
        stats.total_flops = 10_000_000;
        stats.graph_after.memory_bytes = 100_000_000;
        stats.compute_arithmetic_intensity();
        assert_eq!(stats.bottleneck, BottleneckType::MemoryBound);
    }
}
