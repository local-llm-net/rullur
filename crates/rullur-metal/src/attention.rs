//! Flash Attention for Metal

use crate::{MetalBuffer, MetalContext, MetalError, MetalResult};
use metal::{ComputePipelineState, MTLSize};

/// Flash Attention operator for Metal
pub struct FlashAttentionMetal {
    pipeline: ComputePipelineState,
    scale: f32,
    causal: bool,
}

impl FlashAttentionMetal {
    /// Create new Flash Attention operator
    pub fn new(context: &MetalContext, scale: f32, causal: bool) -> MetalResult<Self> {
        let library = context
            .library()
            .ok_or(MetalError::Kernel("Library not loaded".to_string()))?;

        let function = library
            .raw_library()
            .get_function("flash_attention_forward", None)
            .map_err(|e| MetalError::Kernel(format!("Failed to get function: {}", e)))?;

        let pipeline = context
            .device()
            .raw_device()
            .new_compute_pipeline_state_with_function(&function)
            .map_err(|e| MetalError::Kernel(format!("Failed to create pipeline: {}", e)))?;

        Ok(Self {
            pipeline,
            scale,
            causal,
        })
    }

    /// Forward pass: O = softmax(Q @ K^T / scale) @ V
    #[allow(clippy::too_many_arguments)]
    pub fn forward(
        &self,
        context: &MetalContext,
        q: &MetalBuffer,
        k: &MetalBuffer,
        v: &MetalBuffer,
        o: &mut MetalBuffer,
        seq_len: usize,
        head_dim: usize,
    ) -> MetalResult<()> {
        let queue = context.queue();
        let command_buffer = queue.raw_queue().new_command_buffer();
        let encoder = command_buffer.new_compute_command_encoder();

        encoder.set_compute_pipeline_state(&self.pipeline);
        encoder.set_buffer(0, Some(q.raw_buffer()), 0);
        encoder.set_buffer(1, Some(k.raw_buffer()), 0);
        encoder.set_buffer(2, Some(v.raw_buffer()), 0);
        encoder.set_buffer(3, Some(o.raw_buffer()), 0);

        let seq_len_u32 = seq_len as u32;
        let head_dim_u32 = head_dim as u32;
        let causal_u8 = self.causal as u8;

        encoder.set_bytes(
            4,
            std::mem::size_of::<u32>() as u64,
            &seq_len_u32 as *const u32 as *const _,
        );
        encoder.set_bytes(
            5,
            std::mem::size_of::<u32>() as u64,
            &head_dim_u32 as *const u32 as *const _,
        );
        encoder.set_bytes(
            6,
            std::mem::size_of::<f32>() as u64,
            &self.scale as *const f32 as *const _,
        );
        encoder.set_bytes(
            7,
            std::mem::size_of::<u8>() as u64,
            &causal_u8 as *const u8 as *const _,
        );

        // Grid: seq_len x head_dim
        let grid_size = MTLSize::new(seq_len as u64, head_dim as u64, 1);
        let threadgroup_size = MTLSize::new(16, 16, 1);

        encoder.dispatch_threads(grid_size, threadgroup_size);
        encoder.end_encoding();

        command_buffer.commit();
        command_buffer.wait_until_completed();

        Ok(())
    }
}
