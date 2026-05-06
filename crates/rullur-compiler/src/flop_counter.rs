//! FLOP (Floating Point Operations) counter
//!
//! Counts FLOPs for individual operations and entire computation graphs.
//! Used for:
//! - Performance modeling
//! - Roofline analysis
//! - Comparing graph optimization effectiveness

use rullur_decomposer::graph::ComputeGraph;
use rullur_micro_ops::MicroOpType;
use std::collections::HashMap;

/// FLOP count result for a graph or operation
#[derive(Debug, Clone, Default)]
pub struct FlopCount {
    /// Total floating-point operations
    pub total_flops: u64,

    /// FLOPs from GEMM operations
    pub gemm_flops: u64,

    /// FLOPs from attention operations
    pub attention_flops: u64,

    /// FLOPs from normalization operations
    pub norm_flops: u64,

    /// FLOPs from activation functions
    pub activation_flops: u64,

    /// FLOPs from elementwise operations
    pub elementwise_flops: u64,

    /// FLOPs from other operations
    pub other_flops: u64,

    /// Breakdown by operation type
    pub per_op_type: HashMap<String, u64>,
}

impl FlopCount {
    /// Create new FLOP count
    pub fn new() -> Self {
        Self::default()
    }

    /// Add FLOPs from another count
    pub fn add(&mut self, other: &FlopCount) {
        self.total_flops += other.total_flops;
        self.gemm_flops += other.gemm_flops;
        self.attention_flops += other.attention_flops;
        self.norm_flops += other.norm_flops;
        self.activation_flops += other.activation_flops;
        self.elementwise_flops += other.elementwise_flops;
        self.other_flops += other.other_flops;

        for (op_type, flops) in &other.per_op_type {
            *self.per_op_type.entry(op_type.clone()).or_default() += flops;
        }
    }

    /// Get FLOPs in GigaFLOPs
    pub fn gflops(&self) -> f64 {
        self.total_flops as f64 / 1e9
    }

    /// Get FLOPs in TeraFLOPs
    pub fn tflops(&self) -> f64 {
        self.total_flops as f64 / 1e12
    }

    /// Calculate percentage of compute from GEMM
    pub fn gemm_percentage(&self) -> f64 {
        if self.total_flops == 0 {
            return 0.0;
        }
        self.gemm_flops as f64 / self.total_flops as f64 * 100.0
    }

    /// Calculate percentage of compute from attention
    pub fn attention_percentage(&self) -> f64 {
        if self.total_flops == 0 {
            return 0.0;
        }
        self.attention_flops as f64 / self.total_flops as f64 * 100.0
    }
}

/// FLOP counter for computation graphs
pub struct FlopCounter;

impl FlopCounter {
    /// Count FLOPs for a single operation
    pub fn count_op(op_type: &MicroOpType) -> FlopCount {
        let mut count = FlopCount::new();

        let (flops, category) = match op_type {
            // GEMM: 2*M*N*K FLOPs (multiply-accumulate)
            MicroOpType::Gemm { m, n, k, .. } => {
                let flops = 2 * (*m as u64) * (*n as u64) * (*k as u64);
                count.gemm_flops = flops;
                (flops, "gemm")
            }

            // INT8 GEMM (same FLOP count, different hardware)
            MicroOpType::GemmInt8 { m, n, k, .. } => {
                let flops = 2 * (*m as u64) * (*n as u64) * (*k as u64);
                count.gemm_flops = flops;
                (flops, "gemm_int8")
            }

            // INT4 GEMM
            MicroOpType::GemmInt4 { m, n, k, .. } => {
                let flops = 2 * (*m as u64) * (*n as u64) * (*k as u64);
                count.gemm_flops = flops;
                (flops, "gemm_int4")
            }

            // FP8 GEMM
            MicroOpType::GemmFp8 { m, n, k, .. } => {
                let flops = 2 * (*m as u64) * (*n as u64) * (*k as u64);
                count.gemm_flops = flops;
                (flops, "gemm_fp8")
            }

            // AWQ GEMM
            MicroOpType::AwqGemm { m, n, k, .. } => {
                let flops = 2 * (*m as u64) * (*n as u64) * (*k as u64);
                count.gemm_flops = flops;
                (flops, "awq_gemm")
            }

            // Standard attention: Q*K^T (b*h*s*s*d) + softmax (b*h*s*s) + score*V (b*h*s*s*d)
            MicroOpType::Attention {
                num_heads,
                head_dim,
                seq_len,
                ..
            } => {
                let b = 1u64; // Assume batch=1 for per-op counting
                let h = *num_heads as u64;
                let s = *seq_len as u64;
                let d = *head_dim as u64;
                // QK^T: 2*b*h*s*s*d, softmax: 5*b*h*s*s, score*V: 2*b*h*s*s*d
                let flops = 4 * b * h * s * s * d + 5 * b * h * s * s;
                count.attention_flops = flops;
                (flops, "attention")
            }

            // FlashAttention (same FLOPs, better memory efficiency)
            MicroOpType::FlashAttention {
                num_heads,
                head_dim,
                seq_len,
                num_kv_heads,
                ..
            } => {
                let b = 1u64;
                let h = *num_heads as u64;
                let s = *seq_len as u64;
                let d = *head_dim as u64;
                let _kv_h = num_kv_heads.unwrap_or(*num_heads) as u64;
                let flops = 4 * b * h * s * s * d + 5 * b * h * s * s;
                count.attention_flops = flops;
                (flops, "flash_attention")
            }

            // Sliding window attention (reduced FLOPs due to window)
            MicroOpType::SlidingWindowAttention {
                num_heads,
                head_dim,
                seq_len,
                window_size,
                num_kv_heads,
                ..
            } => {
                let b = 1u64;
                let h = *num_heads as u64;
                let s = *seq_len as u64;
                let w = (*window_size).min(*seq_len) as u64;
                let d = *head_dim as u64;
                let kv_h = num_kv_heads.unwrap_or(*num_heads) as u64;
                // Attention within window only
                let flops = 4 * b * (h + kv_h) * s * w * d + 5 * b * h * s * w;
                count.attention_flops = flops;
                (flops, "sliding_window_attention")
            }

            // MLA: compressed KV reduces compute
            MicroOpType::MLA {
                num_heads,
                head_dim,
                kv_compression_dim,
                seq_len,
                ..
            } => {
                let b = 1u64;
                let h = *num_heads as u64;
                let s = *seq_len as u64;
                let d = *head_dim as u64;
                let c = *kv_compression_dim as u64;
                // Compression reduces KV compute
                let flops = 2 * b * h * s * s * c + 2 * b * h * s * s * d;
                count.attention_flops = flops;
                (flops, "mla")
            }

            // RMSNorm: ~5 FLOPs per element (square, sum, rsqrt, mul, mul)
            MicroOpType::RmsNorm { hidden_size, .. } => {
                let flops = 5 * (*hidden_size as u64);
                count.norm_flops = flops;
                (flops, "rms_norm")
            }

            // LayerNorm: ~8 FLOPs per element (mean, var, normalize, scale, shift)
            MicroOpType::LayerNorm { hidden_size, .. } => {
                let flops = 8 * (*hidden_size as u64);
                count.norm_flops = flops;
                (flops, "layer_norm")
            }

            // Fused RMSNorm+GEMM
            MicroOpType::FusedRmsNormGemm {
                hidden_size,
                m,
                n,
                k,
                ..
            } => {
                let norm_flops = 5 * (*hidden_size as u64);
                let gemm_flops = 2 * (*m as u64) * (*n as u64) * (*k as u64);
                count.norm_flops = norm_flops;
                count.gemm_flops = gemm_flops;
                (norm_flops + gemm_flops, "fused_rmsnorm_gemm")
            }

            // Fused GEMM+GEMM
            MicroOpType::FusedGemmGemm { m, n, k, p, .. } => {
                let flops = 2 * (*m as u64) * (*n as u64) * (*k as u64)
                    + 2 * (*m as u64) * (*p as u64) * (*n as u64);
                count.gemm_flops = flops;
                (flops, "fused_gemm_gemm")
            }

            // SwiGLU: silu(gate) * up = sigmoid(gate) * gate * up
            // Per element: ~10 FLOPs (exp, add, div, mul, mul)
            MicroOpType::Swiglu => {
                // Size not in type, estimate from graph context
                let flops = 10; // Per element, need tensor size
                count.activation_flops = flops;
                (flops, "swiglu")
            }

            // GELU: ~10 FLOPs per element
            MicroOpType::Gelu => {
                let flops = 10;
                count.activation_flops = flops;
                (flops, "gelu")
            }

            // GeGLU
            MicroOpType::Geglu => {
                let flops = 12;
                count.activation_flops = flops;
                (flops, "geglu")
            }

            // ReLU: 1 FLOP per element (max(0, x))
            MicroOpType::Relu => {
                let flops = 1;
                count.activation_flops = flops;
                (flops, "relu")
            }

            // SiLU: ~5 FLOPs per element
            MicroOpType::Silu => {
                let flops = 5;
                count.activation_flops = flops;
                (flops, "silu")
            }

            // Elementwise binary: 1 FLOP per element
            MicroOpType::ElementwiseBinary { .. } => {
                let flops = 1;
                count.elementwise_flops = flops;
                (flops, "elementwise_binary")
            }

            // BiasAdd: 1 FLOP per element
            MicroOpType::BiasAdd { size } => {
                let flops = *size as u64;
                count.elementwise_flops = flops;
                (flops, "bias_add")
            }

            // RoPE: ~6 FLOPs per element (sin, cos, mul, add)
            MicroOpType::RoPE {
                rotary_dim,
                num_q_heads,
                num_kv_heads,
                ..
            } => {
                let flops = 6 * (*rotary_dim as u64) * (*num_q_heads as u64 + *num_kv_heads as u64);
                count.other_flops = flops;
                (flops, "rope")
            }

            // Embedding lookup: 0 FLOPs (just memory access)
            MicroOpType::EmbeddingLookup { .. } => (0, "embedding_lookup"),

            // Selective scan (Mamba): O(L * D * N) where L=seq, D=inner, N=state
            MicroOpType::SelectiveScan {
                d_inner, d_state, ..
            } => {
                // Rough estimate: 10 ops per state element per position
                let flops = 10 * (*d_inner as u64) * (*d_state as u64);
                count.other_flops = flops;
                (flops, "selective_scan")
            }

            // SSM Discretize: ~5 ops per element
            MicroOpType::SSMDiscretize {
                d_inner, d_state, ..
            } => {
                let flops = 5 * (*d_inner as u64) * (*d_state as u64);
                count.other_flops = flops;
                (flops, "ssm_discretize")
            }

            // Causal Conv1D
            MicroOpType::CausalConv1D {
                in_channels,
                kernel_size,
                ..
            } => {
                let flops = 2 * (*in_channels as u64) * (*kernel_size as u64);
                count.other_flops = flops;
                (flops, "causal_conv1d")
            }

            // SSD (Mamba-2)
            MicroOpType::SSD {
                d_model,
                d_state,
                nheads,
                ..
            } => {
                let flops = 10 * (*d_model as u64) * (*d_state as u64) * (*nheads as u64);
                count.other_flops = flops;
                (flops, "ssd")
            }

            // Default for operations without explicit FLOP counting
            _ => (0, "other"),
        };

        count.total_flops = flops;
        count.per_op_type.insert(category.to_string(), flops);

        count
    }

    /// Count total FLOPs for a computation graph
    pub fn count_graph(graph: &ComputeGraph) -> FlopCount {
        let mut total = FlopCount::new();

        for op in &graph.ops {
            let op_count = Self::count_op(&op.op_type);
            total.add(&op_count);
        }

        total
    }

    /// Count FLOPs and estimate memory bandwidth
    pub fn analyze_graph(graph: &ComputeGraph) -> GraphAnalysis {
        let flop_count = Self::count_graph(graph);

        // Estimate memory bytes from tensor sizes
        let mut memory_bytes = 0u64;
        for shape in graph.tensor_shapes.values() {
            memory_bytes += shape.size_bytes() as u64;
        }

        let arithmetic_intensity = if memory_bytes > 0 {
            flop_count.total_flops as f64 / memory_bytes as f64
        } else {
            0.0
        };

        GraphAnalysis {
            flop_count,
            memory_bytes,
            arithmetic_intensity,
            num_ops: graph.ops.len(),
            num_tensors: graph.tensor_shapes.len(),
        }
    }
}

/// Complete analysis of a computation graph
#[derive(Debug, Clone)]
pub struct GraphAnalysis {
    /// FLOP breakdown
    pub flop_count: FlopCount,

    /// Total memory footprint (bytes)
    pub memory_bytes: u64,

    /// Arithmetic intensity (FLOPs per byte)
    pub arithmetic_intensity: f64,

    /// Number of operations
    pub num_ops: usize,

    /// Number of tensors
    pub num_tensors: usize,
}

impl GraphAnalysis {
    /// Estimate execution time given hardware capabilities
    pub fn estimate_time_ms(&self, peak_tflops: f64, memory_bandwidth_gbps: f64) -> f64 {
        // Roofline model
        let compute_time_ms = self.flop_count.tflops() / peak_tflops * 1000.0;
        let memory_time_ms = self.memory_bytes as f64 / (memory_bandwidth_gbps * 1e6);

        compute_time_ms.max(memory_time_ms)
    }

    /// Classify whether the workload is compute or memory bound
    pub fn is_memory_bound(&self, ridge_point: f64) -> bool {
        self.arithmetic_intensity < ridge_point
    }

    /// Print analysis summary
    pub fn print_summary(&self) {
        println!("Graph Analysis:");
        println!("  Operations: {}", self.num_ops);
        println!("  Tensors: {}", self.num_tensors);
        println!("  Total FLOPs: {:.2}G", self.flop_count.gflops());
        println!(
            "  Memory: {:.2} MB",
            self.memory_bytes as f64 / 1024.0 / 1024.0
        );
        println!(
            "  Arithmetic Intensity: {:.2} FLOP/byte",
            self.arithmetic_intensity
        );
        println!(
            "  GEMM: {:.1}% of compute",
            self.flop_count.gemm_percentage()
        );
        println!(
            "  Attention: {:.1}% of compute",
            self.flop_count.attention_percentage()
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gemm_flops() {
        let op = MicroOpType::Gemm {
            trans_a: false,
            trans_b: false,
            m: 100,
            n: 200,
            k: 300,
            alpha: 1.0,
            beta: 0.0,
        };

        let count = FlopCounter::count_op(&op);

        // 2 * 100 * 200 * 300 = 12,000,000
        assert_eq!(count.total_flops, 12_000_000);
        assert_eq!(count.gemm_flops, 12_000_000);
    }

    #[test]
    fn test_attention_flops() {
        let op = MicroOpType::FlashAttention {
            num_heads: 32,
            head_dim: 128,
            seq_len: 512,
            causal: true,
            num_kv_heads: None,
        };

        let count = FlopCounter::count_op(&op);

        // Should have significant attention FLOPs
        assert!(count.attention_flops > 0);
        assert_eq!(count.gemm_flops, 0);
    }

    #[test]
    fn test_flop_count_add() {
        let mut count1 = FlopCount::new();
        count1.total_flops = 100;
        count1.gemm_flops = 80;

        let mut count2 = FlopCount::new();
        count2.total_flops = 50;
        count2.attention_flops = 50;

        count1.add(&count2);

        assert_eq!(count1.total_flops, 150);
        assert_eq!(count1.gemm_flops, 80);
        assert_eq!(count1.attention_flops, 50);
    }

    #[test]
    fn test_gemm_percentage() {
        let mut count = FlopCount::new();
        count.total_flops = 100;
        count.gemm_flops = 80;

        assert_eq!(count.gemm_percentage(), 80.0);
    }
}
