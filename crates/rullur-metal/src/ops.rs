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

/// Fused AWQ GEMM (Metal)
pub struct AwqGemmMetal {
    _group_size: usize,
}

impl AwqGemmMetal {
    pub fn new(group_size: usize) -> Self {
        Self {
            _group_size: group_size,
        }
    }

    /// Fused dequantize + GEMM
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        _context: &MetalContext,
        _input: &MetalBuffer,
        _qweight: &MetalBuffer,
        _scales: &MetalBuffer,
        _zeros: Option<&MetalBuffer>,
        _output: &mut MetalBuffer,
        _m: usize,
        _n: usize,
        _k: usize,
    ) -> MetalResult<()> {
        // TODO: Implement fused kernel
        Err(MetalError::Kernel(
            "Fused AWQ GEMM not yet implemented for Metal".to_string(),
        ))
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
