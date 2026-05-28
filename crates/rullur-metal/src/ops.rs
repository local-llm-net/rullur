//! Metal Operations
//!
//! Rust wrappers around Metal Shading Language kernels.

use crate::{MetalBuffer, MetalContext, MetalError, MetalResult};
use metal::{ComputePipelineState, MTLSize};

/// RMSNorm operation (Metal)
pub struct RmsNormMetal {
    pipeline: ComputePipelineState,
    eps: f32,
}

impl RmsNormMetal {
    /// Create new RMSNorm operator
    pub fn new(context: &MetalContext, eps: f32) -> MetalResult<Self> {
        let library = context
            .library()
            .ok_or(MetalError::Kernel("Library not loaded".to_string()))?;

        let function = library
            .raw_library()
            .get_function("rmsnorm_fp32", None)
            .map_err(|e| MetalError::Kernel(format!("Failed to get function: {}", e)))?;

        let pipeline = context
            .device()
            .raw_device()
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|e| MetalError::Kernel(format!("Failed to create pipeline: {}", e)))?;

        Ok(Self { pipeline, eps })
    }

    /// Forward pass
    pub fn forward(
        &self,
        context: &MetalContext,
        input: &MetalBuffer,
        weight: &MetalBuffer,
        output: &mut MetalBuffer,
        batch_size: usize,
        hidden_dim: usize,
    ) -> MetalResult<()> {
        let queue = context.queue();
        let command_buffer = queue.raw_queue().new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(&self.pipeline);
        encoder.set_buffer(0, Some(input.raw_buffer()), 0);
        encoder.set_buffer(1, Some(weight.raw_buffer()), 0);
        encoder.set_buffer(2, Some(output.raw_buffer()), 0);

        let hidden_dim_u32 = hidden_dim as u32;
        encoder.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &hidden_dim_u32 as *const u32 as *const _,
        );
        encoder.set_bytes(
            4,
            std::mem::size_of::<f32>() as u64,
            &self.eps as *const f32 as *const _,
        );

        let grid_size = MTLSize::new(batch_size as u64, 1, 1);
        let threadgroup_size = MTLSize::new(1, 1, 1);

        encoder.dispatch_threads(grid_size, threadgroup_size);
        encoder.end_encoding();

        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(())
    }
}

/// AWQ Dequantization (Metal)
pub struct AwqDequantizeMetal {
    pipeline: ComputePipelineState,
    group_size: usize,
}

impl AwqDequantizeMetal {
    /// Create new AWQ dequantization operator
    pub fn new(context: &MetalContext, group_size: usize) -> MetalResult<Self> {
        let library = context
            .library()
            .ok_or(MetalError::Kernel("Library not loaded".to_string()))?;

        let function = library
            .raw_library()
            .get_function("awq_dequantize_int4", None)
            .map_err(|e| MetalError::Kernel(format!("Failed to get function: {}", e)))?;

        let pipeline = context
            .device()
            .raw_device()
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|e| MetalError::Kernel(format!("Failed to create pipeline: {}", e)))?;

        Ok(Self {
            pipeline,
            group_size,
        })
    }

    /// Dequantize INT4 weights to FP32
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        context: &MetalContext,
        qweight: &MetalBuffer,
        scales: &MetalBuffer,
        zeros: Option<&MetalBuffer>,
        output: &mut MetalBuffer,
        out_features: usize,
        in_features: usize,
    ) -> MetalResult<()> {
        let queue = context.queue();
        let command_buffer = queue.raw_queue().new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(&self.pipeline);
        encoder.set_buffer(0, Some(qweight.raw_buffer()), 0);
        encoder.set_buffer(1, Some(scales.raw_buffer()), 0);

        if let Some(z) = zeros {
            encoder.set_buffer(2, Some(z.raw_buffer()), 0);
        }

        encoder.set_buffer(3, Some(output.raw_buffer()), 0);

        let out_features_u32 = out_features as u32;
        let in_features_u32 = in_features as u32;
        let group_size_u32 = self.group_size as u32;

        encoder.set_bytes(
            4,
            std::mem::size_of::<u32>() as u64,
            &out_features_u32 as *const u32 as *const _,
        );
        encoder.set_bytes(
            5,
            std::mem::size_of::<u32>() as u64,
            &in_features_u32 as *const u32 as *const _,
        );
        encoder.set_bytes(
            6,
            std::mem::size_of::<u32>() as u64,
            &group_size_u32 as *const u32 as *const _,
        );

        let total = (out_features * in_features) as u64;
        let grid_size = MTLSize::new(total, 1, 1);
        let threadgroup_size = MTLSize::new(256, 1, 1);

        encoder.dispatch_threads(grid_size, threadgroup_size);
        encoder.end_encoding();

        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(())
    }
}

/// Fused AWQ GEMM (Metal): dequantizes INT4 weights on the fly inside the
/// GEMM kernel, avoiding the round-trip through an intermediate FP32 buffer.
pub struct AwqGemmMetal {
    pipeline: ComputePipelineState,
    group_size: usize,
}

impl AwqGemmMetal {
    /// Create a new fused AWQ GEMM op, compiling the `awq_gemm_int4` kernel.
    pub fn new(context: &MetalContext, group_size: usize) -> MetalResult<Self> {
        let library = context
            .library()
            .ok_or(MetalError::Kernel("Library not loaded".to_string()))?;
        let function = library
            .raw_library()
            .get_function("awq_gemm_int4", None)
            .map_err(|e| MetalError::Kernel(format!("Failed to get function: {}", e)))?;
        let pipeline = context
            .device()
            .raw_device()
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|e| MetalError::Kernel(format!("Failed to create pipeline: {}", e)))?;
        Ok(Self {
            pipeline,
            group_size,
        })
    }

    /// Fused dequantize + GEMM: `output = input @ dequant(qweight)^T`.
    ///
    /// Shapes:
    /// - `input`: `[m, k]` FP32 (k = in_features)
    /// - `qweight`: packed INT4, logical shape `[n, k]` (n = out_features)
    /// - `scales`: `[n, ceil(k / group_size)]` FP32
    /// - `zeros`: optional `[n, ceil(k / group_size)]` FP32 (asymmetric)
    /// - `output`: `[m, n]` FP32
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        context: &MetalContext,
        input: &MetalBuffer,
        qweight: &MetalBuffer,
        scales: &MetalBuffer,
        zeros: Option<&MetalBuffer>,
        output: &mut MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
    ) -> MetalResult<()> {
        let queue = context.queue();
        let command_buffer = queue.raw_queue().new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(&self.pipeline);
        encoder.set_buffer(0, Some(input.raw_buffer()), 0);
        encoder.set_buffer(1, Some(qweight.raw_buffer()), 0);
        encoder.set_buffer(2, Some(scales.raw_buffer()), 0);
        // Buffer slot 3 always carries something so the shader can read it
        // unconditionally; we gate the actual read with `has_zeros`.
        if let Some(z) = zeros {
            encoder.set_buffer(3, Some(z.raw_buffer()), 0);
        } else {
            // Re-bind scales as a benign placeholder for slot 3 — the kernel
            // will ignore it because `has_zeros` is 0.
            encoder.set_buffer(3, Some(scales.raw_buffer()), 0);
        }
        encoder.set_buffer(4, Some(output.raw_buffer()), 0);

        let m_u32 = m as u32;
        let n_u32 = n as u32;
        let k_u32 = k as u32;
        let gs_u32 = self.group_size as u32;
        let has_zeros_u32: u32 = if zeros.is_some() { 1 } else { 0 };

        encoder.set_bytes(
            5,
            std::mem::size_of::<u32>() as u64,
            &m_u32 as *const u32 as *const _,
        );
        encoder.set_bytes(
            6,
            std::mem::size_of::<u32>() as u64,
            &n_u32 as *const u32 as *const _,
        );
        encoder.set_bytes(
            7,
            std::mem::size_of::<u32>() as u64,
            &k_u32 as *const u32 as *const _,
        );
        encoder.set_bytes(
            8,
            std::mem::size_of::<u32>() as u64,
            &gs_u32 as *const u32 as *const _,
        );
        encoder.set_bytes(
            9,
            std::mem::size_of::<u32>() as u64,
            &has_zeros_u32 as *const u32 as *const _,
        );

        // One thread per output element; M is the y-axis, N is the x-axis.
        let grid_size = MTLSize::new(n as u64, m as u64, 1);
        let threadgroup_size = MTLSize::new(16, 16, 1);
        encoder.dispatch_threads(grid_size, threadgroup_size);
        encoder.end_encoding();

        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(())
    }
}

/// Tensor Core GEMM (actually uses Metal GPU cores, not "tensor cores")
pub struct TensorCoreGemmMetal;

impl TensorCoreGemmMetal {
    pub fn new() -> Self {
        Self
    }
}

impl Default for TensorCoreGemmMetal {
    fn default() -> Self {
        Self::new()
    }
}
