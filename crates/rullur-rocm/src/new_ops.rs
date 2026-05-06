//! New Micro-Ops ROCm/HIP Implementations
//!
//! Provides HIP-accelerated implementations for:
//! - AWQ quantization (INT4/INT8 dequantization, fused GEMM)
//! - Vision operations (patch embedding, Conv2D)
//! - Audio operations (Conv1D, mel filterbank)
//! - Perceiver resampler (cross-attention, GELU)

#[cfg(feature = "rocm")]
use crate::hip_context::HipDeviceMemory;
use std::ptr;

/// HIP error type
#[derive(Debug)]
pub enum HipOpError {
    InvalidArgument(String),
    KernelLaunch(String),
    OutOfMemory,
}

impl std::fmt::Display for HipOpError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            HipOpError::InvalidArgument(msg) => write!(f, "Invalid argument: {}", msg),
            HipOpError::KernelLaunch(msg) => write!(f, "Kernel launch failed: {}", msg),
            HipOpError::OutOfMemory => write!(f, "Out of memory"),
        }
    }
}

impl std::error::Error for HipOpError {}

pub type HipOpResult<T> = Result<T, HipOpError>;

// External C interface to HIP kernels
#[cfg(feature = "rocm")]
#[link(name = "new_ops_hip", kind = "static")]
extern "C" {
    fn awq_dequantize_int4_hip(
        qweight: *const u8,
        scales: *const f32,
        zeros: *const f32,
        weight: *mut f32,
        out_features: i32,
        in_features: i32,
        group_size: i32,
        stream: *mut std::ffi::c_void,
    );

    fn awq_gemm_int4_hip(
        input: *const f32,
        qweight: *const u8,
        scales: *const f32,
        zeros: *const f32,
        output: *mut f32,
        M: i32,
        N: i32,
        K: i32,
        group_size: i32,
        stream: *mut std::ffi::c_void,
    );

    fn patch_embed_hip(
        image: *const f32,
        projection: *const f32,
        output: *mut f32,
        batch: i32,
        channels: i32,
        height: i32,
        width: i32,
        patch_size: i32,
        hidden_dim: i32,
        stream: *mut std::ffi::c_void,
    );

    fn conv2d_hip(
        input: *const f32,
        weight: *const f32,
        bias: *const f32,
        output: *mut f32,
        batch: i32,
        in_channels: i32,
        out_channels: i32,
        h_in: i32,
        w_in: i32,
        h_out: i32,
        w_out: i32,
        kernel_h: i32,
        kernel_w: i32,
        stride: i32,
        padding: i32,
        stream: *mut std::ffi::c_void,
    );

    fn conv1d_hip(
        input: *const f32,
        weight: *const f32,
        bias: *const f32,
        output: *mut f32,
        batch: i32,
        in_channels: i32,
        out_channels: i32,
        length_in: i32,
        length_out: i32,
        kernel_size: i32,
        stride: i32,
        padding: i32,
        stream: *mut std::ffi::c_void,
    );

    fn perceiver_cross_attention_hip(
        queries: *const f32,
        keys: *const f32,
        values: *const f32,
        output: *mut f32,
        batch: i32,
        num_queries: i32,
        num_context: i32,
        dim: i32,
        num_heads: i32,
        stream: *mut std::ffi::c_void,
    );

    fn gelu_hip(input: *const f32, output: *mut f32, size: i32, stream: *mut std::ffi::c_void);
}

// ==========================================
// AWQ OPERATIONS
// ==========================================

#[cfg(feature = "rocm")]
/// AWQ INT4 Dequantization (HIP)
pub struct AwqDequantizeHip {
    group_size: usize,
}

#[cfg(feature = "rocm")]
impl AwqDequantizeHip {
    pub fn new(group_size: usize) -> Self {
        Self { group_size }
    }

    /// Dequantize INT4 weights to FP32
    pub fn dequantize(
        &self,
        qweight: &HipDeviceMemory,
        scales: &HipDeviceMemory,
        zeros: Option<&HipDeviceMemory>,
        output: &mut HipDeviceMemory,
        out_features: usize,
        in_features: usize,
    ) -> HipOpResult<()> {
        let zeros_ptr = zeros
            .map(|z| z.as_ptr() as *const f32)
            .unwrap_or(ptr::null());

        unsafe {
            awq_dequantize_int4_hip(
                qweight.as_ptr() as *const u8,
                scales.as_ptr() as *const f32,
                zeros_ptr,
                output.as_ptr_mut() as *mut f32,
                out_features as i32,
                in_features as i32,
                self.group_size as i32,
                ptr::null_mut(), // Default stream
            );
        }

        Ok(())
    }
}

#[cfg(feature = "rocm")]
/// Fused AWQ GEMM (HIP)
pub struct AwqGemmHip {
    group_size: usize,
}

#[cfg(feature = "rocm")]
impl AwqGemmHip {
    pub fn new(group_size: usize) -> Self {
        Self { group_size }
    }

    /// Fused dequantize + GEMM: output = input @ weight_dequantized
    pub fn forward(
        &self,
        input: &HipDeviceMemory,
        qweight: &HipDeviceMemory,
        scales: &HipDeviceMemory,
        zeros: Option<&HipDeviceMemory>,
        output: &mut HipDeviceMemory,
        m: usize,
        n: usize,
        k: usize,
    ) -> HipOpResult<()> {
        let zeros_ptr = zeros
            .map(|z| z.as_ptr() as *const f32)
            .unwrap_or(ptr::null());

        unsafe {
            awq_gemm_int4_hip(
                input.as_ptr() as *const f32,
                qweight.as_ptr() as *const u8,
                scales.as_ptr() as *const f32,
                zeros_ptr,
                output.as_ptr_mut() as *mut f32,
                m as i32,
                n as i32,
                k as i32,
                self.group_size as i32,
                ptr::null_mut(),
            );
        }

        Ok(())
    }
}

// ==========================================
// VISION OPERATIONS
// ==========================================

#[cfg(feature = "rocm")]
/// Patch Embedding (HIP)
pub struct PatchEmbedHip {
    patch_size: usize,
    hidden_dim: usize,
}

#[cfg(feature = "rocm")]
impl PatchEmbedHip {
    pub fn new(patch_size: usize, hidden_dim: usize) -> Self {
        Self {
            patch_size,
            hidden_dim,
        }
    }

    /// Convert image to patch embeddings
    pub fn forward(
        &self,
        image: &HipDeviceMemory,
        projection: &HipDeviceMemory,
        output: &mut HipDeviceMemory,
        batch: usize,
        channels: usize,
        height: usize,
        width: usize,
    ) -> HipOpResult<()> {
        unsafe {
            patch_embed_hip(
                image.as_ptr() as *const f32,
                projection.as_ptr() as *const f32,
                output.as_ptr_mut() as *mut f32,
                batch as i32,
                channels as i32,
                height as i32,
                width as i32,
                self.patch_size as i32,
                self.hidden_dim as i32,
                ptr::null_mut(),
            );
        }

        Ok(())
    }
}

#[cfg(feature = "rocm")]
/// 2D Convolution (HIP)
pub struct Conv2dHip {
    kernel_h: usize,
    kernel_w: usize,
    stride: usize,
    padding: usize,
}

#[cfg(feature = "rocm")]
impl Conv2dHip {
    pub fn new(kernel_h: usize, kernel_w: usize, stride: usize, padding: usize) -> Self {
        Self {
            kernel_h,
            kernel_w,
            stride,
            padding,
        }
    }

    /// Forward pass
    pub fn forward(
        &self,
        input: &HipDeviceMemory,
        weight: &HipDeviceMemory,
        bias: Option<&HipDeviceMemory>,
        output: &mut HipDeviceMemory,
        batch: usize,
        in_channels: usize,
        out_channels: usize,
        h_in: usize,
        w_in: usize,
        h_out: usize,
        w_out: usize,
    ) -> HipOpResult<()> {
        let bias_ptr = bias
            .map(|b| b.as_ptr() as *const f32)
            .unwrap_or(ptr::null());

        unsafe {
            conv2d_hip(
                input.as_ptr() as *const f32,
                weight.as_ptr() as *const f32,
                bias_ptr,
                output.as_ptr_mut() as *mut f32,
                batch as i32,
                in_channels as i32,
                out_channels as i32,
                h_in as i32,
                w_in as i32,
                h_out as i32,
                w_out as i32,
                self.kernel_h as i32,
                self.kernel_w as i32,
                self.stride as i32,
                self.padding as i32,
                ptr::null_mut(),
            );
        }

        Ok(())
    }
}

// ==========================================
// AUDIO OPERATIONS
// ==========================================

#[cfg(feature = "rocm")]
/// 1D Convolution (HIP)
pub struct Conv1dHip {
    kernel_size: usize,
    stride: usize,
    padding: usize,
}

#[cfg(feature = "rocm")]
impl Conv1dHip {
    pub fn new(kernel_size: usize, stride: usize, padding: usize) -> Self {
        Self {
            kernel_size,
            stride,
            padding,
        }
    }

    /// Forward pass
    pub fn forward(
        &self,
        input: &HipDeviceMemory,
        weight: &HipDeviceMemory,
        bias: Option<&HipDeviceMemory>,
        output: &mut HipDeviceMemory,
        batch: usize,
        in_channels: usize,
        out_channels: usize,
        length_in: usize,
        length_out: usize,
    ) -> HipOpResult<()> {
        let bias_ptr = bias
            .map(|b| b.as_ptr() as *const f32)
            .unwrap_or(ptr::null());

        unsafe {
            conv1d_hip(
                input.as_ptr() as *const f32,
                weight.as_ptr() as *const f32,
                bias_ptr,
                output.as_ptr_mut() as *mut f32,
                batch as i32,
                in_channels as i32,
                out_channels as i32,
                length_in as i32,
                length_out as i32,
                self.kernel_size as i32,
                self.stride as i32,
                self.padding as i32,
                ptr::null_mut(),
            );
        }

        Ok(())
    }
}

// ==========================================
// PERCEIVER OPERATIONS
// ==========================================

#[cfg(feature = "rocm")]
/// Perceiver Cross-Attention (HIP)
pub struct PerceiverCrossAttentionHip {
    num_heads: usize,
}

#[cfg(feature = "rocm")]
impl PerceiverCrossAttentionHip {
    pub fn new(num_heads: usize) -> Self {
        Self { num_heads }
    }

    /// Forward pass
    pub fn forward(
        &self,
        queries: &HipDeviceMemory,
        keys: &HipDeviceMemory,
        values: &HipDeviceMemory,
        output: &mut HipDeviceMemory,
        batch: usize,
        num_queries: usize,
        num_context: usize,
        dim: usize,
    ) -> HipOpResult<()> {
        unsafe {
            perceiver_cross_attention_hip(
                queries.as_ptr() as *const f32,
                keys.as_ptr() as *const f32,
                values.as_ptr() as *const f32,
                output.as_ptr_mut() as *mut f32,
                batch as i32,
                num_queries as i32,
                num_context as i32,
                dim as i32,
                self.num_heads as i32,
                ptr::null_mut(),
            );
        }

        Ok(())
    }
}

#[cfg(feature = "rocm")]
/// GELU Activation (HIP)
pub struct GeluHip;

#[cfg(feature = "rocm")]
impl GeluHip {
    pub fn new() -> Self {
        Self
    }

    /// Forward pass
    pub fn forward(
        &self,
        input: &HipDeviceMemory,
        output: &mut HipDeviceMemory,
        size: usize,
    ) -> HipOpResult<()> {
        unsafe {
            gelu_hip(
                input.as_ptr() as *const f32,
                output.as_ptr_mut() as *mut f32,
                size as i32,
                ptr::null_mut(),
            );
        }

        Ok(())
    }
}

#[cfg(feature = "rocm")]
impl Default for GeluHip {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(all(test, feature = "rocm"))]
mod tests {
    use super::*;

    #[test]
    #[ignore] // Requires AMD GPU
    fn test_awq_dequantize_hip() {
        let out_features = 4;
        let in_features = 8;
        let group_size = 8;

        // INT4 packed weights
        let qweight_host = vec![0x10u8, 0x32, 0x54, 0x76];
        let mut qweight =
            HipDeviceMemory::allocate(qweight_host.len() * std::mem::size_of::<u8>()).unwrap();
        qweight
            .copy_from_host(bytemuck::cast_slice(&qweight_host))
            .unwrap();

        // Scales
        let scales_host = vec![0.1f32; out_features * (in_features / group_size)];
        let mut scales =
            HipDeviceMemory::allocate(scales_host.len() * std::mem::size_of::<f32>()).unwrap();
        scales
            .copy_from_host(bytemuck::cast_slice(&scales_host))
            .unwrap();

        let mut output =
            HipDeviceMemory::allocate(out_features * in_features * std::mem::size_of::<f32>())
                .unwrap();

        let dequant = AwqDequantizeHip::new(group_size);
        dequant
            .dequantize(
                &qweight,
                &scales,
                None,
                &mut output,
                out_features,
                in_features,
            )
            .unwrap();

        let mut result = vec![0.0f32; out_features * in_features];
        output
            .copy_to_host(bytemuck::cast_slice_mut(&mut result))
            .unwrap();

        // Verify some values are non-zero
        assert!(result.iter().any(|&x| x != 0.0));
    }

    #[test]
    #[ignore]
    fn test_gelu_hip() {
        let size = 1024;
        let input_host = vec![0.5f32; size];

        let mut input = HipDeviceMemory::allocate(size * std::mem::size_of::<f32>()).unwrap();
        input
            .copy_from_host(bytemuck::cast_slice(&input_host))
            .unwrap();

        let mut output = HipDeviceMemory::allocate(size * std::mem::size_of::<f32>()).unwrap();

        let gelu = GeluHip::new();
        gelu.forward(&input, &mut output, size).unwrap();

        let mut result = vec![0.0f32; size];
        output
            .copy_to_host(bytemuck::cast_slice_mut(&mut result))
            .unwrap();

        // GELU(0.5) ≈ 0.3457 (approximately)
        assert!((result[0] - 0.3457).abs() < 0.01);
    }
}
