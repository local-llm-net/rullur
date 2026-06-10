//! NVIDIA Tensor Core Acceleration
//!
//! Provides FP16 GEMM using WMMA (Warp Matrix Multiply-Accumulate) API.
//! Requires compute capability 7.0+ (Volta, Turing, Ampere, Hopper).
//!
//! Performance: 8-16x faster than regular CUDA cores for matrix operations.

#[cfg(not(feature = "cuda"))]
use crate::CudaError;
#[cfg(feature = "cuda")]
use crate::{check_cuda_error, CudaBuffer, CudaError, CudaResult};
#[cfg(feature = "cuda")]
use std::ptr;

// Symbols ship in the combined `rullur_cuda_kernels` static lib (build.rs:203).
#[cfg(feature = "cuda")]
extern "C" {
    fn tensor_core_gemm_fp16(
        A: *const std::ffi::c_void,
        B: *const std::ffi::c_void,
        C: *mut f32,
        M: i32,
        N: i32,
        K: i32,
        alpha: f32,
        beta: f32,
        use_tiled: bool,
        stream: *mut std::ffi::c_void,
    );

    fn tensor_core_gemm_bias_gelu(
        A: *const std::ffi::c_void,
        B: *const std::ffi::c_void,
        bias: *const f32,
        C: *mut f32,
        M: i32,
        N: i32,
        K: i32,
        alpha: f32,
        stream: *mut std::ffi::c_void,
    );

    fn check_tensor_core_support() -> i32;
}

/// Tensor Core compute capability
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TensorCoreCapability {
    /// SM 7.0 - Volta (V100)
    Volta,
    /// SM 7.5 - Turing (RTX 20xx, T4)
    Turing,
    /// SM 8.0 - Ampere (A100)
    Ampere,
    /// SM 8.6 - Ampere (RTX 30xx, A10)
    AmpereRTX,
    /// SM 8.9 - Ada Lovelace (RTX 40xx, L4)
    Ada,
    /// SM 9.0 - Hopper (H100)
    Hopper,
    /// No tensor cores available
    None,
}

impl TensorCoreCapability {
    /// Detect tensor core capability
    #[cfg(feature = "cuda")]
    pub fn detect() -> Self {
        unsafe {
            let cc = check_tensor_core_support();
            match cc {
                90.. => Self::Hopper,
                89 => Self::Ada,
                86 => Self::AmpereRTX,
                80 => Self::Ampere,
                75 => Self::Turing,
                70 => Self::Volta,
                _ => Self::None,
            }
        }
    }

    /// Detect tensor core capability (no CUDA)
    #[cfg(not(feature = "cuda"))]
    pub fn detect() -> Self {
        Self::None
    }

    /// Check if tensor cores are available
    pub fn is_available(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// Get human-readable name
    pub fn name(&self) -> &'static str {
        match self {
            Self::Volta => "Volta (SM 7.0)",
            Self::Turing => "Turing (SM 7.5)",
            Self::Ampere => "Ampere (SM 8.0)",
            Self::AmpereRTX => "Ampere RTX (SM 8.6)",
            Self::Ada => "Ada Lovelace (SM 8.9)",
            Self::Hopper => "Hopper (SM 9.0)",
            Self::None => "Not Available",
        }
    }

    /// Expected speedup vs CUDA cores (approximate)
    pub fn expected_speedup(&self) -> f32 {
        match self {
            Self::Hopper => 16.0,
            Self::Ada => 14.0,
            Self::AmpereRTX => 12.0,
            Self::Ampere => 12.0,
            Self::Turing => 10.0,
            Self::Volta => 8.0,
            Self::None => 1.0,
        }
    }
}

/// Tensor Core GEMM operator
///
/// Computes: C = alpha * A @ B + beta * C
///
/// Uses FP16 inputs with FP32 accumulation for numerical stability.
#[cfg(feature = "cuda")]
pub struct TensorCoreGemm {
    capability: TensorCoreCapability,
    use_tiled: bool,
}

#[cfg(feature = "cuda")]
impl TensorCoreGemm {
    /// Create new Tensor Core GEMM operator
    ///
    /// # Arguments
    /// * `use_tiled` - Use shared memory tiling for better performance (recommended for large matrices)
    pub fn new(use_tiled: bool) -> CudaResult<Self> {
        let capability = TensorCoreCapability::detect();

        if !capability.is_available() {
            return Err(CudaError::UnsupportedDataType(
                "Tensor Cores not available (requires compute capability 7.0+)".to_string(),
            ));
        }

        println!(
            "🚀 Tensor Cores detected: {} (~{}x speedup)",
            capability.name(),
            capability.expected_speedup()
        );

        Ok(Self {
            capability,
            use_tiled,
        })
    }

    /// Check if tensor cores are available
    pub fn is_available() -> bool {
        TensorCoreCapability::detect().is_available()
    }

    /// Get tensor core capability
    pub fn capability(&self) -> TensorCoreCapability {
        self.capability
    }

    /// Perform GEMM: C = alpha * A @ B + beta * C
    ///
    /// # Arguments
    /// * `A` - Matrix A [M, K] in FP16
    /// * `B` - Matrix B [K, N] in FP16
    /// * `C` - Matrix C [M, N] in FP32 (input/output)
    /// * `alpha` - Scale factor for A @ B
    /// * `beta` - Scale factor for existing C (0.0 to overwrite)
    pub fn forward(
        &self,
        A: &CudaBuffer<u16>, // FP16 stored as u16
        B: &CudaBuffer<u16>,
        C: &mut CudaBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> CudaResult<()> {
        unsafe {
            tensor_core_gemm_fp16(
                A.as_ptr() as *const std::ffi::c_void,
                B.as_ptr() as *const std::ffi::c_void,
                C.as_mut_ptr(),
                m as i32,
                n as i32,
                k as i32,
                alpha,
                beta,
                self.use_tiled,
                ptr::null_mut(), // Default stream
            );
        }

        check_cuda_error()
    }
}

/// Fused Tensor Core GEMM + Bias + GELU
///
/// Computes: C = GELU(alpha * A @ B + bias)
///
/// Fuses three operations into one kernel for better performance.
#[cfg(feature = "cuda")]
pub struct TensorCoreGemmBiasGelu {
    capability: TensorCoreCapability,
}

#[cfg(feature = "cuda")]
impl TensorCoreGemmBiasGelu {
    /// Create new fused operator
    pub fn new() -> CudaResult<Self> {
        let capability = TensorCoreCapability::detect();

        if !capability.is_available() {
            return Err(CudaError::UnsupportedDataType(
                "Tensor Cores not available".to_string(),
            ));
        }

        Ok(Self { capability })
    }

    /// Perform fused GEMM + Bias + GELU
    ///
    /// # Arguments
    /// * `A` - Matrix A [M, K] in FP16
    /// * `B` - Matrix B [K, N] in FP16
    /// * `bias` - Bias vector [N] in FP32 (optional)
    /// * `C` - Output [M, N] in FP32
    /// * `alpha` - Scale factor for A @ B
    pub fn forward(
        &self,
        A: &CudaBuffer<u16>,
        B: &CudaBuffer<u16>,
        bias: Option<&CudaBuffer<f32>>,
        C: &mut CudaBuffer<f32>,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
    ) -> CudaResult<()> {
        let bias_ptr = bias.map(|b| b.as_ptr()).unwrap_or(ptr::null());

        unsafe {
            tensor_core_gemm_bias_gelu(
                A.as_ptr() as *const std::ffi::c_void,
                B.as_ptr() as *const std::ffi::c_void,
                bias_ptr,
                C.as_mut_ptr(),
                m as i32,
                n as i32,
                k as i32,
                alpha,
                ptr::null_mut(),
            );
        }

        check_cuda_error()
    }

    /// Get tensor core capability
    pub fn capability(&self) -> TensorCoreCapability {
        self.capability
    }
}

#[cfg(feature = "cuda")]
impl Default for TensorCoreGemmBiasGelu {
    fn default() -> Self {
        Self::new().expect("Tensor Cores not available")
    }
}

/// Initialize and detect tensor cores
#[cfg(feature = "cuda")]
pub fn init_tensor_cores() {
    let capability = TensorCoreCapability::detect();

    if capability.is_available() {
        println!(
            "✅ Tensor Cores: {} (~{}x speedup vs CUDA cores)",
            capability.name(),
            capability.expected_speedup()
        );
    } else {
        println!("❌ Tensor Cores: Not available (requires compute capability 7.0+)");
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    #[test]
    #[ignore] // Requires NVIDIA GPU with Tensor Cores
    fn test_tensor_core_detection() {
        let capability = TensorCoreCapability::detect();
        println!("Detected: {:?}", capability);

        if capability.is_available() {
            assert!(capability.expected_speedup() >= 8.0);
        }
    }

    #[test]
    #[ignore]
    fn test_tensor_core_gemm() {
        if !TensorCoreGemm::is_available() {
            println!("Skipping: Tensor Cores not available");
            return;
        }

        let m = 128;
        let n = 128;
        let k = 128;

        // Create FP16 inputs (stored as u16)
        let a_f32 = vec![0.5f32; m * k];
        let b_f32 = vec![0.5f32; k * n];

        // Convert to FP16 (simplified - in practice use proper FP16 conversion)
        let a_fp16: Vec<u16> = a_f32
            .iter()
            .map(|&x| half::f16::from_f32(x).to_bits())
            .collect();
        let b_fp16: Vec<u16> = b_f32
            .iter()
            .map(|&x| half::f16::from_f32(x).to_bits())
            .collect();

        let mut a_dev = CudaBuffer::new(m * k).unwrap();
        let mut b_dev = CudaBuffer::new(k * n).unwrap();
        let mut c_dev = CudaBuffer::new(m * n).unwrap();

        a_dev.copy_from_host(&a_fp16).unwrap();
        b_dev.copy_from_host(&b_fp16).unwrap();

        let gemm = TensorCoreGemm::new(true).unwrap();
        gemm.forward(&a_dev, &b_dev, &mut c_dev, m, n, k, 1.0, 0.0)
            .unwrap();

        let mut c_host = vec![0.0f32; m * n];
        c_dev.copy_to_host(&mut c_host).unwrap();

        // Expected: 0.5 * 0.5 * k = 0.25 * 128 = 32.0
        let expected = 32.0;
        assert!(
            (c_host[0] - expected).abs() < 1.0,
            "Got {}, expected {}",
            c_host[0],
            expected
        );
    }
}
