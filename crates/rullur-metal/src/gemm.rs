//! GEMM Operations for Metal

use crate::{MetalBuffer, MetalContext, MetalError, MetalResult};
use metal::{ComputePipelineState, MTLSize};

/// Metal GEMM operator
pub struct GemmMetal {
    pipeline_simple: ComputePipelineState,
    pipeline_tiled: ComputePipelineState,
    use_tiled: bool,
}

impl GemmMetal {
    /// Create new GEMM operator
    pub fn new(context: &MetalContext, use_tiled: bool) -> MetalResult<Self> {
        let library = context
            .library()
            .ok_or(MetalError::Kernel("Library not loaded".to_string()))?;

        let func_simple = library
            .raw_library()
            .get_function("gemm_fp32", None)
            .map_err(|e| MetalError::Kernel(format!("Failed to get gemm_fp32: {}", e)))?;

        let func_tiled = library
            .raw_library()
            .get_function("gemm_fp32_tiled", None)
            .map_err(|e| MetalError::Kernel(format!("Failed to get gemm_fp32_tiled: {}", e)))?;

        let pipeline_simple = context
            .device()
            .raw_device()
            .new_compute_pipeline_state_with_function(&func_simple)
            .map_err(|e| MetalError::Kernel(format!("Failed to create simple pipeline: {}", e)))?;

        let pipeline_tiled = context
            .device()
            .raw_device()
            .new_compute_pipeline_state_with_function(&func_tiled)
            .map_err(|e| MetalError::Kernel(format!("Failed to create tiled pipeline: {}", e)))?;

        Ok(Self {
            pipeline_simple,
            pipeline_tiled,
            use_tiled,
        })
    }

    /// Perform GEMM: C = alpha * A @ B + beta * C
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        context: &MetalContext,
        a: &MetalBuffer,
        b: &MetalBuffer,
        c: &mut MetalBuffer,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> MetalResult<()> {
        let queue = context.queue();
        let command_buffer = queue.raw_queue().new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        let pipeline = if self.use_tiled {
            &self.pipeline_tiled
        } else {
            &self.pipeline_simple
        };

        encoder.set_compute_pipeline_state(pipeline);
        encoder.set_buffer(0, Some(a.raw_buffer()), 0);
        encoder.set_buffer(1, Some(b.raw_buffer()), 0);
        encoder.set_buffer(2, Some(c.raw_buffer()), 0);

        let m_u32 = m as u32;
        let n_u32 = n as u32;
        let k_u32 = k as u32;

        encoder.set_bytes(
            3,
            std::mem::size_of::<u32>() as u64,
            &m_u32 as *const u32 as *const _,
        );
        encoder.set_bytes(
            4,
            std::mem::size_of::<u32>() as u64,
            &n_u32 as *const u32 as *const _,
        );
        encoder.set_bytes(
            5,
            std::mem::size_of::<u32>() as u64,
            &k_u32 as *const u32 as *const _,
        );
        encoder.set_bytes(
            6,
            std::mem::size_of::<f32>() as u64,
            &alpha as *const f32 as *const _,
        );
        encoder.set_bytes(
            7,
            std::mem::size_of::<f32>() as u64,
            &beta as *const f32 as *const _,
        );

        if self.use_tiled {
            // Tiled version: dispatch threadgroups
            const TILE_SIZE: u64 = 16;
            let grid_size = MTLSize::new(
                (n as u64).div_ceil(TILE_SIZE),
                (m as u64).div_ceil(TILE_SIZE),
                1,
            );
            let threadgroup_size = MTLSize::new(TILE_SIZE, TILE_SIZE, 1);
            encoder.dispatch_thread_groups(grid_size, threadgroup_size);
        } else {
            // Simple version: dispatch threads
            let grid_size = MTLSize::new(n as u64, m as u64, 1);
            let threadgroup_size = MTLSize::new(16, 16, 1);
            encoder.dispatch_threads(grid_size, threadgroup_size);
        }

        encoder.end_encoding();
        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(())
    }
}
