//! Vulkan Operations
//!
//! Each op compiles its SPIR-V kernel into a `ComputePipeline` at construction
//! time, then records a single command buffer per `forward()` call that:
//!   1. Allocates a transient descriptor pool sized for one set.
//!   2. Writes the input/weight/output storage-buffer bindings.
//!   3. Pushes the op-specific scalar arguments.
//!   4. Dispatches a single workgroup grid.
//!   5. Submits, fences, and waits.
//!
//! Per-call descriptor pools are deliberately simple — they avoid global
//! state and play nicely with one-shot test fixtures. A pooled allocator
//! sits behind a TODO for the production hot path.

use crate::{ComputePipeline, VulkanBuffer, VulkanContext, VulkanError, VulkanResult};
use ash::vk;

/// Push-constant block for GEMM: [M, N, K, alpha, beta]. Matches the
/// `layout(push_constant)` declaration in `shaders/gemm.comp`.
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct GemmPushConstants {
    m: u32,
    n: u32,
    k: u32,
    alpha: f32,
    beta: f32,
}

/// Push-constant block for RMSNorm: [batch_size, hidden_dim, eps].
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct RmsNormPushConstants {
    batch_size: u32,
    hidden_dim: u32,
    eps: f32,
}

/// Push-constant block for FlashAttention: [seq_len, head_dim, scale, causal].
#[repr(C)]
#[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
struct AttentionPushConstants {
    seq_len: u32,
    head_dim: u32,
    scale: f32,
    causal: u32,
}

/// Allocate a one-shot descriptor pool large enough for `n_buffers` storage
/// bindings in a single descriptor set. The pool is returned to the caller
/// to destroy after the command buffer completes.
fn alloc_descriptor_pool(
    context: &VulkanContext,
    n_buffers: u32,
) -> VulkanResult<vk::DescriptorPool> {
    unsafe {
        let pool_sizes = [vk::DescriptorPoolSize::builder()
            .ty(vk::DescriptorType::STORAGE_BUFFER)
            .descriptor_count(n_buffers)
            .build()];
        let info = vk::DescriptorPoolCreateInfo::builder()
            .max_sets(1)
            .pool_sizes(&pool_sizes);
        context
            .raw_device()
            .create_descriptor_pool(&info, None)
            .map_err(|e| {
                VulkanError::Pipeline(format!("Failed to create descriptor pool: {:?}", e))
            })
    }
}

/// Record + submit a compute dispatch with three storage-buffer bindings and
/// a typed push-constant payload. Synchronous (waits on a fence).
#[allow(clippy::too_many_arguments)]
fn dispatch_three_buffers<P: bytemuck::Pod>(
    context: &VulkanContext,
    pipeline: &ComputePipeline,
    buf0: vk::Buffer,
    buf0_range: u64,
    buf1: vk::Buffer,
    buf1_range: u64,
    buf2: vk::Buffer,
    buf2_range: u64,
    push: P,
    workgroups: (u32, u32, u32),
) -> VulkanResult<()> {
    unsafe {
        let device = context.raw_device();
        let pool = alloc_descriptor_pool(context, 3)?;

        // 1. Allocate descriptor set.
        let layouts = [pipeline.descriptor_layout()];
        let alloc_info = vk::DescriptorSetAllocateInfo::builder()
            .descriptor_pool(pool)
            .set_layouts(&layouts);
        let descriptor_sets = device.allocate_descriptor_sets(&alloc_info).map_err(|e| {
            VulkanError::Pipeline(format!("Failed to allocate descriptor set: {:?}", e))
        })?;
        let descriptor_set = descriptor_sets[0];

        // 2. Update descriptor set with the three storage-buffer bindings.
        let buf_infos = [
            vk::DescriptorBufferInfo::builder()
                .buffer(buf0)
                .offset(0)
                .range(buf0_range)
                .build(),
            vk::DescriptorBufferInfo::builder()
                .buffer(buf1)
                .offset(0)
                .range(buf1_range)
                .build(),
            vk::DescriptorBufferInfo::builder()
                .buffer(buf2)
                .offset(0)
                .range(buf2_range)
                .build(),
        ];
        let writes: Vec<vk::WriteDescriptorSet> = (0..3u32)
            .map(|i| {
                vk::WriteDescriptorSet::builder()
                    .dst_set(descriptor_set)
                    .dst_binding(i)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(std::slice::from_ref(&buf_infos[i as usize]))
                    .build()
            })
            .collect();
        device.update_descriptor_sets(&writes, &[]);

        // 3. Allocate command buffer.
        let cmd_alloc = vk::CommandBufferAllocateInfo::builder()
            .command_pool(context.command_pool())
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        let cmd_buffers = device.allocate_command_buffers(&cmd_alloc).map_err(|e| {
            VulkanError::Pipeline(format!("Failed to allocate command buffer: {:?}", e))
        })?;
        let cmd_buffer = cmd_buffers[0];

        // 4. Record commands.
        let begin = vk::CommandBufferBeginInfo::builder()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        device
            .begin_command_buffer(cmd_buffer, &begin)
            .map_err(|e| VulkanError::Pipeline(format!("begin_command_buffer: {:?}", e)))?;

        device.cmd_bind_pipeline(
            cmd_buffer,
            vk::PipelineBindPoint::COMPUTE,
            pipeline.raw_pipeline(),
        );
        device.cmd_bind_descriptor_sets(
            cmd_buffer,
            vk::PipelineBindPoint::COMPUTE,
            pipeline.layout(),
            0,
            &[descriptor_set],
            &[],
        );
        let push_bytes = bytemuck::bytes_of(&push);
        device.cmd_push_constants(
            cmd_buffer,
            pipeline.layout(),
            vk::ShaderStageFlags::COMPUTE,
            0,
            push_bytes,
        );
        device.cmd_dispatch(cmd_buffer, workgroups.0, workgroups.1, workgroups.2);

        device
            .end_command_buffer(cmd_buffer)
            .map_err(|e| VulkanError::Pipeline(format!("end_command_buffer: {:?}", e)))?;

        // 5. Submit and fence.
        let fence_info = vk::FenceCreateInfo::builder();
        let fence = device
            .create_fence(&fence_info, None)
            .map_err(|e| VulkanError::Pipeline(format!("create_fence: {:?}", e)))?;

        let submit = vk::SubmitInfo::builder().command_buffers(&cmd_buffers);
        device
            .queue_submit(
                context.queue().raw_queue(),
                std::slice::from_ref(&submit),
                fence,
            )
            .map_err(|e| VulkanError::Pipeline(format!("queue_submit: {:?}", e)))?;

        device
            .wait_for_fences(&[fence], true, u64::MAX)
            .map_err(|e| VulkanError::Pipeline(format!("wait_for_fences: {:?}", e)))?;

        // 6. Cleanup.
        device.destroy_fence(fence, None);
        device.free_command_buffers(context.command_pool(), &cmd_buffers);
        device.destroy_descriptor_pool(pool, None);

        Ok(())
    }
}

/// GEMM operation (Vulkan).
pub struct GemmVulkan {
    pipeline: ComputePipeline,
}

impl GemmVulkan {
    /// Create new GEMM operator (compiles SPIR-V once and caches the pipeline).
    pub fn new(context: &VulkanContext) -> VulkanResult<Self> {
        let spirv = include_bytes!(concat!(env!("OUT_DIR"), "/gemm.spv"));
        let spirv_u32: &[u32] = bytemuck::cast_slice(spirv);
        let pipeline = ComputePipeline::new(context, spirv_u32)?;
        Ok(Self { pipeline })
    }

    /// Forward pass: `C = alpha * A @ B + beta * C`.
    /// Shapes: A `[m,k]`, B `[k,n]`, C `[m,n]`, all FP32.
    #[allow(clippy::too_many_arguments, non_snake_case)]
    pub fn forward(
        &self,
        context: &VulkanContext,
        A: &VulkanBuffer,
        B: &VulkanBuffer,
        C: &mut VulkanBuffer,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> VulkanResult<()> {
        let push = GemmPushConstants {
            m: m as u32,
            n: n as u32,
            k: k as u32,
            alpha,
            beta,
        };
        // Tiles of 16x16 from the GLSL: ceil(n/16) × ceil(m/16) workgroups.
        let groups_x = (n as u32).div_ceil(16);
        let groups_y = (m as u32).div_ceil(16);
        dispatch_three_buffers(
            context,
            &self.pipeline,
            A.raw_buffer(),
            A.size() as u64,
            B.raw_buffer(),
            B.size() as u64,
            C.raw_buffer(),
            C.size() as u64,
            push,
            (groups_x, groups_y, 1),
        )
    }
}

/// RMSNorm operation (Vulkan).
pub struct RmsNormVulkan {
    pipeline: ComputePipeline,
    eps: f32,
}

impl RmsNormVulkan {
    /// Create new RMSNorm operator.
    pub fn new(context: &VulkanContext, eps: f32) -> VulkanResult<Self> {
        let spirv = include_bytes!(concat!(env!("OUT_DIR"), "/rmsnorm.spv"));
        let spirv_u32: &[u32] = bytemuck::cast_slice(spirv);
        let pipeline = ComputePipeline::new(context, spirv_u32)?;
        Ok(Self { pipeline, eps })
    }

    /// Forward pass. Shapes: input `[batch_size, hidden_dim]` FP32, weight
    /// `[hidden_dim]` FP32, output `[batch_size, hidden_dim]` FP32.
    pub fn forward(
        &self,
        context: &VulkanContext,
        input: &VulkanBuffer,
        weight: &VulkanBuffer,
        output: &mut VulkanBuffer,
        batch_size: usize,
        hidden_dim: usize,
    ) -> VulkanResult<()> {
        let push = RmsNormPushConstants {
            batch_size: batch_size as u32,
            hidden_dim: hidden_dim as u32,
            eps: self.eps,
        };
        // One workgroup per row — the shader reduces across hidden_dim with
        // subgroup ops, mirroring the CUDA RmsNorm layout.
        dispatch_three_buffers(
            context,
            &self.pipeline,
            input.raw_buffer(),
            input.size() as u64,
            weight.raw_buffer(),
            weight.size() as u64,
            output.raw_buffer(),
            output.size() as u64,
            push,
            (batch_size as u32, 1, 1),
        )
    }
}

/// Flash Attention operation (Vulkan).
pub struct FlashAttentionVulkan {
    pipeline: ComputePipeline,
    scale: f32,
    causal: bool,
}

impl FlashAttentionVulkan {
    /// Create new Flash Attention operator.
    pub fn new(context: &VulkanContext, scale: f32, causal: bool) -> VulkanResult<Self> {
        let spirv = include_bytes!(concat!(env!("OUT_DIR"), "/attention.spv"));
        let spirv_u32: &[u32] = bytemuck::cast_slice(spirv);
        let pipeline = ComputePipeline::new(context, spirv_u32)?;
        Ok(Self {
            pipeline,
            scale,
            causal,
        })
    }

    /// Forward pass. The descriptor layout exposes three storage buffers,
    /// so K and V must be concatenated into a single buffer (`kv`) ahead
    /// of time — the shader interprets the second half of `kv` as V.
    #[allow(non_snake_case)]
    pub fn forward(
        &self,
        context: &VulkanContext,
        Q: &VulkanBuffer,
        KV: &VulkanBuffer,
        O: &mut VulkanBuffer,
        seq_len: usize,
        head_dim: usize,
    ) -> VulkanResult<()> {
        let push = AttentionPushConstants {
            seq_len: seq_len as u32,
            head_dim: head_dim as u32,
            scale: self.scale,
            causal: if self.causal { 1 } else { 0 },
        };
        // One workgroup per query row. The kernel walks K/V along the
        // sequence axis internally; this matches the correctness-first
        // CUDA layout the v1 plan targets.
        dispatch_three_buffers(
            context,
            &self.pipeline,
            Q.raw_buffer(),
            Q.size() as u64,
            KV.raw_buffer(),
            KV.size() as u64,
            O.raw_buffer(),
            O.size() as u64,
            push,
            (seq_len as u32, 1, 1),
        )
    }
}

#[cfg(test)]
mod tests {
    //! Unit-level tests for push-constant struct layout — kept tiny because
    //! the device-bound forward path requires a Vulkan-capable host and
    //! lives in `tests/correctness_test.rs`.
    use super::*;

    #[test]
    fn gemm_push_constants_pack_to_20_bytes() {
        assert_eq!(std::mem::size_of::<GemmPushConstants>(), 20);
    }

    #[test]
    fn rmsnorm_push_constants_pack_to_12_bytes() {
        assert_eq!(std::mem::size_of::<RmsNormPushConstants>(), 12);
    }

    #[test]
    fn attention_push_constants_pack_to_16_bytes() {
        assert_eq!(std::mem::size_of::<AttentionPushConstants>(), 16);
    }
}
