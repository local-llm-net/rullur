//! AMD Matrix Core (MFMA) Acceleration
//!
//! Provides FP16 GEMM using MFMA (Matrix Fused Multiply-Add) instructions.
//! Requires CDNA/CDNA2/CDNA3 architecture (MI100, MI200, MI300 series).
//!
//! Performance: 8-12x faster than regular compute units for matrix operations.

#[cfg(feature = "rocm")]
use crate::hip_context::HipDeviceMemory;
use std::ptr;

/// Matrix Core error type
#[derive(Debug)]
pub enum MfmaError {
    NotAvailable(String),
    InvalidArgument(String),
    KernelLaunch(String),
}

impl std::fmt::Display for MfmaError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            MfmaError::NotAvailable(msg) => write!(f, "MFMA not available: {}", msg),
            MfmaError::InvalidArgument(msg) => write!(f, "Invalid argument: {}", msg),
            MfmaError::KernelLaunch(msg) => write!(f, "Kernel launch failed: {}", msg),
        }
    }
}

impl std::error::Error for MfmaError {}

pub type MfmaResult<T> = Result<T, MfmaError>;

#[cfg(feature = "rocm")]
#[link(name = "matrix_cores_hip", kind = "static")]
extern "C" {
    fn mfma_gemm_fp16_hip(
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

    fn mfma_gemm_bias_gelu_hip(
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

    fn check_mfma_support() -> i32;
}

/// AMD Matrix Core capability
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MfmaCapability {
    /// gfx908 - CDNA (MI100)
    MI100,
    /// gfx90a - CDNA2 (MI200 series)
    MI200,
    /// gfx940 - CDNA3 (MI300X)
    MI300X,
    /// gfx941 - CDNA3 (MI300A)
    MI300A,
    /// gfx942 - CDNA3 (MI300)
    MI300,
    /// No matrix cores available
    None,
}

impl MfmaCapability {
    /// Detect MFMA capability
    pub fn detect() -> Self {
        #[cfg(feature = "rocm")]
        unsafe {
            let arch = check_mfma_support();
            return match arch {
                942 => Self::MI300,
                941 => Self::MI300A,
                940 => Self::MI300X,
                90 => Self::MI200,
                908 => Self::MI100,
                _ => Self::None,
            };
        }
        #[cfg(not(feature = "rocm"))]
        Self::None
    }

    /// Check if MFMA is available
    pub fn is_available(&self) -> bool {
        !matches!(self, Self::None)
    }

    /// Get human-readable name
    pub fn name(&self) -> &'static str {
        match self {
            Self::MI100 => "MI100 (gfx908)",
            Self::MI200 => "MI200 (gfx90a)",
            Self::MI300X => "MI300X (gfx940)",
            Self::MI300A => "MI300A (gfx941)",
            Self::MI300 => "MI300 (gfx942)",
            Self::None => "Not Available",
        }
    }

    /// Expected speedup vs regular compute (approximate)
    pub fn expected_speedup(&self) -> f32 {
        match self {
            Self::MI300 | Self::MI300A | Self::MI300X => 12.0,
            Self::MI200 => 10.0,
            Self::MI100 => 8.0,
            Self::None => 1.0,
        }
    }

    /// TFLOPS for FP16 matrix ops (approximate)
    pub fn peak_tflops_fp16(&self) -> f32 {
        match self {
            Self::MI300X => 1300.0,  // MI300X
            Self::MI300A => 1000.0,  // MI300A
            Self::MI300 => 1300.0,   // MI300
            Self::MI200 => 362.0,    // MI250X
            Self::MI100 => 184.6,    // MI100
            Self::None => 0.0,
        }
    }
}

#[cfg(feature = "rocm")]
/// AMD Matrix Core GEMM operator
///
/// Computes: C = alpha * A @ B + beta * C
///
/// Uses FP16 inputs with FP32 accumulation.
pub struct MfmaGemm {
    capability: MfmaCapability,
    use_tiled: bool,
}

#[cfg(feature = "rocm")]
impl MfmaGemm {
    /// Create new MFMA GEMM operator
    ///
    /// # Arguments
    /// * `use_tiled` - Use LDS (Local Data Share) tiling for better performance
    pub fn new(use_tiled: bool) -> MfmaResult<Self> {
        let capability = MfmaCapability::detect();

        if !capability.is_available() {
            return Err(MfmaError::NotAvailable(
                "Matrix Cores not available (requires CDNA architecture)".to_string(),
            ));
        }

        println!(
            "🚀 AMD Matrix Cores detected: {} (~{}x speedup, {:.1} TFLOPS FP16)",
            capability.name(),
            capability.expected_speedup(),
            capability.peak_tflops_fp16()
        );

        Ok(Self {
            capability,
            use_tiled,
        })
    }

    /// Check if MFMA is available
    pub fn is_available() -> bool {
        MfmaCapability::detect().is_available()
    }

    /// Get MFMA capability
    pub fn capability(&self) -> MfmaCapability {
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
        A: &HipDeviceMemory,
        B: &HipDeviceMemory,
        C: &mut HipDeviceMemory,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        beta: f32,
    ) -> MfmaResult<()> {
        unsafe {
            mfma_gemm_fp16_hip(
                A.as_ptr(),
                B.as_ptr(),
                C.as_ptr_mut() as *mut f32,
                m as i32,
                n as i32,
                k as i32,
                alpha,
                beta,
                self.use_tiled,
                ptr::null_mut(), // Default stream
            );
        }

        Ok(())
    }
}

#[cfg(feature = "rocm")]
/// Fused MFMA GEMM + Bias + GELU
///
/// Computes: C = GELU(alpha * A @ B + bias)
pub struct MfmaGemmBiasGelu {
    capability: MfmaCapability,
}

#[cfg(feature = "rocm")]
impl MfmaGemmBiasGelu {
    /// Create new fused operator
    pub fn new() -> MfmaResult<Self> {
        let capability = MfmaCapability::detect();

        if !capability.is_available() {
            return Err(MfmaError::NotAvailable(
                "Matrix Cores not available".to_string(),
            ));
        }

        Ok(Self { capability })
    }

    /// Perform fused GEMM + Bias + GELU
    pub fn forward(
        &self,
        A: &HipDeviceMemory,
        B: &HipDeviceMemory,
        bias: Option<&HipDeviceMemory>,
        C: &mut HipDeviceMemory,
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
    ) -> MfmaResult<()> {
        let bias_ptr = bias
            .map(|b| b.as_ptr() as *const f32)
            .unwrap_or(ptr::null());

        unsafe {
            mfma_gemm_bias_gelu_hip(
                A.as_ptr(),
                B.as_ptr(),
                bias_ptr,
                C.as_ptr_mut() as *mut f32,
                m as i32,
                n as i32,
                k as i32,
                alpha,
                ptr::null_mut(),
            );
        }

        Ok(())
    }

    /// Get MFMA capability
    pub fn capability(&self) -> MfmaCapability {
        self.capability
    }
}

#[cfg(feature = "rocm")]
impl Default for MfmaGemmBiasGelu {
    fn default() -> Self {
        Self::new().expect("Matrix Cores not available")
    }
}

#[cfg(feature = "rocm")]
/// Initialize and detect matrix cores
pub fn init_matrix_cores() {
    let capability = MfmaCapability::detect();

    if capability.is_available() {
        println!(
            "✅ AMD Matrix Cores: {} (~{}x speedup, {:.1} TFLOPS FP16)",
            capability.name(),
            capability.expected_speedup(),
            capability.peak_tflops_fp16()
        );
    } else {
        println!("❌ AMD Matrix Cores: Not available (requires CDNA architecture)");
    }
}

#[cfg(all(test, feature = "rocm"))]
mod tests {
    use super::*;

    #[test]
    #[ignore] // Requires AMD GPU with MFMA
    fn test_mfma_detection() {
        let capability = MfmaCapability::detect();
        println!("Detected: {:?}", capability);

        if capability.is_available() {
            assert!(capability.expected_speedup() >= 8.0);
            assert!(capability.peak_tflops_fp16() > 100.0);
        }
    }

    #[test]
    #[ignore]
    fn test_mfma_gemm() {
        if !MfmaGemm::is_available() {
            println!("Skipping: MFMA not available");
            return;
        }

        let m = 128;
        let n = 128;
        let k = 128;

        // Create FP16 inputs
        let a_f32 = vec![0.5f32; m * k];
        let b_f32 = vec![0.5f32; k * n];

        // Convert to FP16 (stored as bytes)
        let a_bytes: Vec<u8> = a_f32
            .iter()
            .flat_map(|&x| half::f16::from_f32(x).to_bits().to_le_bytes())
            .collect();

        let b_bytes: Vec<u8> = b_f32
            .iter()
            .flat_map(|&x| half::f16::from_f32(x).to_bits().to_le_bytes())
            .collect();

        let mut a_dev = HipDeviceMemory::allocate(a_bytes.len()).unwrap();
        let mut b_dev = HipDeviceMemory::allocate(b_bytes.len()).unwrap();
        let mut c_dev = HipDeviceMemory::allocate(m * n * std::mem::size_of::<f32>()).unwrap();

        a_dev.copy_from_host(&a_bytes).unwrap();
        b_dev.copy_from_host(&b_bytes).unwrap();

        let gemm = MfmaGemm::new(true).unwrap();
        gemm.forward(&a_dev, &b_dev, &mut c_dev, m, n, k, 1.0, 0.0)
            .unwrap();

        let mut c_bytes = vec![0u8; m * n * std::mem::size_of::<f32>()];
        c_dev.copy_to_host(&mut c_bytes).unwrap();

        // Convert bytes to f32
        let c_host: Vec<f32> = c_bytes
            .chunks_exact(4)
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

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
