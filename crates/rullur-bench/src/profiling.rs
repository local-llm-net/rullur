//! Profiling utilities for identifying bottlenecks
//!
//! Provides tools to:
//! - Profile individual operations
//! - Track memory usage
//! - Identify hotspots
//! - Measure backend performance

use std::collections::HashMap;
use std::time::{Duration, Instant};

/// Profile data for a single operation
#[derive(Debug, Clone)]
pub struct OperationProfile {
    pub name: String,
    pub count: usize,
    pub total_time: Duration,
    pub min_time: Duration,
    pub max_time: Duration,
    pub avg_time: Duration,
}

impl OperationProfile {
    pub fn new(name: String) -> Self {
        Self {
            name,
            count: 0,
            total_time: Duration::ZERO,
            min_time: Duration::MAX,
            max_time: Duration::ZERO,
            avg_time: Duration::ZERO,
        }
    }

    pub fn record(&mut self, duration: Duration) {
        self.count += 1;
        self.total_time += duration;
        self.min_time = self.min_time.min(duration);
        self.max_time = self.max_time.max(duration);
        self.avg_time = self.total_time / self.count as u32;
    }
}

/// Profiler for tracking operation performance
pub struct Profiler {
    profiles: HashMap<String, OperationProfile>,
    enabled: bool,
}

impl Profiler {
    pub fn new() -> Self {
        Self {
            profiles: HashMap::new(),
            enabled: true,
        }
    }

    pub fn enable(&mut self) {
        self.enabled = true;
    }

    pub fn disable(&mut self) {
        self.enabled = false;
    }

    /// Start profiling an operation
    pub fn start(&self, name: &str) -> ProfilingScope {
        ProfilingScope {
            name: name.to_string(),
            start_time: if self.enabled {
                Some(Instant::now())
            } else {
                None
            },
        }
    }

    /// Record a completed operation
    pub fn record(&mut self, name: String, duration: Duration) {
        if !self.enabled {
            return;
        }

        self.profiles
            .entry(name.clone())
            .or_insert_with(|| OperationProfile::new(name))
            .record(duration);
    }

    /// Get profile for an operation
    pub fn get_profile(&self, name: &str) -> Option<&OperationProfile> {
        self.profiles.get(name)
    }

    /// Get all profiles
    pub fn get_all_profiles(&self) -> Vec<&OperationProfile> {
        let mut profiles: Vec<_> = self.profiles.values().collect();
        profiles.sort_by(|a, b| b.total_time.cmp(&a.total_time));
        profiles
    }

    /// Print a summary of all profiles
    pub fn print_summary(&self) {
        println!("\n╔═══════════════════════════════════════════════════════════╗");
        println!("║                PROFILING SUMMARY                          ║");
        println!("╚═══════════════════════════════════════════════════════════╝\n");

        let profiles = self.get_all_profiles();

        if profiles.is_empty() {
            println!("No profile data collected.");
            return;
        }

        println!(
            "{:<30} {:>10} {:>12} {:>12} {:>12}",
            "Operation", "Count", "Total (ms)", "Avg (ms)", "Max (ms)"
        );
        println!("{}", "─".repeat(80));

        for profile in &profiles {
            println!(
                "{:<30} {:>10} {:>12.2} {:>12.2} {:>12.2}",
                truncate(&profile.name, 28),
                profile.count,
                profile.total_time.as_secs_f64() * 1000.0,
                profile.avg_time.as_secs_f64() * 1000.0,
                profile.max_time.as_secs_f64() * 1000.0
            );
        }

        println!();

        // Print hotspots (top 5 by total time)
        println!("🔥 Top Hotspots:");
        for (i, profile) in profiles.iter().take(5).enumerate() {
            let pct = profile.total_time.as_secs_f64()
                / profiles
                    .iter()
                    .map(|p| p.total_time.as_secs_f64())
                    .sum::<f64>()
                * 100.0;
            println!(
                "   {}. {} - {:.2}ms ({:.1}% of total)",
                i + 1,
                profile.name,
                profile.total_time.as_secs_f64() * 1000.0,
                pct
            );
        }
        println!();
    }

    /// Reset all profile data
    pub fn reset(&mut self) {
        self.profiles.clear();
    }
}

impl Default for Profiler {
    fn default() -> Self {
        Self::new()
    }
}

/// RAII scope for profiling
pub struct ProfilingScope {
    name: String,
    start_time: Option<Instant>,
}

impl ProfilingScope {
    /// Complete the profiling scope and return the duration
    pub fn finish(self) -> Option<(String, Duration)> {
        self.start_time.map(|start| {
            let duration = start.elapsed();
            (self.name.clone(), duration)
        })
    }
}

impl Drop for ProfilingScope {
    fn drop(&mut self) {
        // Scope ended without explicit finish()
        // Could log a warning here if needed
    }
}

/// Memory profiler for tracking allocations
pub struct MemoryProfiler {
    snapshots: Vec<MemorySnapshot>,
    peak_usage: usize,
}

#[derive(Debug, Clone)]
pub struct MemorySnapshot {
    pub timestamp: Instant,
    pub allocated_bytes: usize,
    pub in_use_bytes: usize,
    pub pool_type: String,
}

impl MemoryProfiler {
    pub fn new() -> Self {
        Self {
            snapshots: Vec::new(),
            peak_usage: 0,
        }
    }

    /// Record a memory snapshot
    pub fn snapshot(&mut self, pool_type: &str, allocated: usize, in_use: usize) {
        self.snapshots.push(MemorySnapshot {
            timestamp: Instant::now(),
            allocated_bytes: allocated,
            in_use_bytes: in_use,
            pool_type: pool_type.to_string(),
        });

        self.peak_usage = self.peak_usage.max(in_use);
    }

    /// Get peak memory usage in MB
    pub fn peak_usage_mb(&self) -> f64 {
        self.peak_usage as f64 / (1024.0 * 1024.0)
    }

    /// Get average memory usage in MB
    pub fn avg_usage_mb(&self) -> f64 {
        if self.snapshots.is_empty() {
            return 0.0;
        }

        let sum: usize = self.snapshots.iter().map(|s| s.in_use_bytes).sum();
        (sum as f64 / self.snapshots.len() as f64) / (1024.0 * 1024.0)
    }

    /// Print memory usage summary
    pub fn print_summary(&self) {
        println!("\n╔═══════════════════════════════════════════════════════════╗");
        println!("║             MEMORY PROFILING SUMMARY                      ║");
        println!("╚═══════════════════════════════════════════════════════════╝\n");

        println!("Peak Memory Usage: {:.2} MB", self.peak_usage_mb());
        println!("Average Memory Usage: {:.2} MB", self.avg_usage_mb());
        println!("Snapshots: {}\n", self.snapshots.len());

        // Group by pool type
        let mut by_pool: HashMap<String, Vec<&MemorySnapshot>> = HashMap::new();
        for snapshot in &self.snapshots {
            by_pool
                .entry(snapshot.pool_type.clone())
                .or_insert_with(Vec::new)
                .push(snapshot);
        }

        if !by_pool.is_empty() {
            println!("By Pool Type:");
            for (pool_type, snapshots) in by_pool {
                let peak = snapshots.iter().map(|s| s.in_use_bytes).max().unwrap_or(0) as f64
                    / (1024.0 * 1024.0);
                println!("  {}: {:.2} MB peak", pool_type, peak);
            }
            println!();
        }
    }

    /// Reset profiler
    pub fn reset(&mut self) {
        self.snapshots.clear();
        self.peak_usage = 0;
    }
}

impl Default for MemoryProfiler {
    fn default() -> Self {
        Self::new()
    }
}

/// Bottleneck analyzer
pub struct BottleneckAnalyzer {
    profiler: Profiler,
    memory_profiler: MemoryProfiler,
}

impl BottleneckAnalyzer {
    pub fn new() -> Self {
        Self {
            profiler: Profiler::new(),
            memory_profiler: MemoryProfiler::new(),
        }
    }

    pub fn profiler_mut(&mut self) -> &mut Profiler {
        &mut self.profiler
    }

    pub fn memory_profiler_mut(&mut self) -> &mut MemoryProfiler {
        &mut self.memory_profiler
    }

    /// Analyze and print bottlenecks
    pub fn analyze(&self) {
        self.profiler.print_summary();
        self.memory_profiler.print_summary();

        println!("╔═══════════════════════════════════════════════════════════╗");
        println!("║                BOTTLENECK ANALYSIS                        ║");
        println!("╚═══════════════════════════════════════════════════════════╝\n");

        let profiles = self.profiler.get_all_profiles();
        if profiles.is_empty() {
            println!("No bottlenecks detected (no profile data).");
            return;
        }

        // Identify top bottlenecks
        let total_time: f64 = profiles.iter().map(|p| p.total_time.as_secs_f64()).sum();

        println!("Recommendations:");
        for (i, profile) in profiles.iter().take(3).enumerate() {
            let pct = profile.total_time.as_secs_f64() / total_time * 100.0;
            if pct > 20.0 {
                println!(
                    " {}. Optimize '{}' ({:.1}% of total time)",
                    i + 1,
                    profile.name,
                    pct
                );
            }
        }

        println!();
    }
}

impl Default for BottleneckAnalyzer {
    fn default() -> Self {
        Self::new()
    }
}

fn truncate(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        format!("{}...", &s[..max_len - 3])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::thread;

    #[test]
    fn test_profiler() {
        let mut profiler = Profiler::new();

        // Simulate some operations
        for _ in 0..10 {
            let scope = profiler.start("test_op");
            thread::sleep(Duration::from_millis(10));
            if let Some((name, duration)) = scope.finish() {
                profiler.record(name, duration);
            }
        }

        let profile = profiler.get_profile("test_op").unwrap();
        assert_eq!(profile.count, 10);
        assert!(profile.avg_time.as_millis() >= 10);
    }

    #[test]
    fn test_memory_profiler() {
        let mut mem_profiler = MemoryProfiler::new();

        mem_profiler.snapshot("weights", 1000000, 800000);
        mem_profiler.snapshot("weights", 1000000, 900000);
        mem_profiler.snapshot("weights", 1000000, 700000);

        assert!(mem_profiler.peak_usage_mb() > 0.0);
        assert!(mem_profiler.avg_usage_mb() > 0.0);
    }

    #[test]
    fn test_bottleneck_analyzer() {
        let analyzer = BottleneckAnalyzer::new();
        // Should not crash even with no data
        analyzer.analyze();
    }
}
