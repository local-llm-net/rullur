//! SIMD-optimized operations for CPU backend
//!
//! This module provides platform-specific SIMD implementations with automatic
//! fallback to scalar operations when SIMD is not available.

use std::fmt;

/// SIMD capability level detected at runtime
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SimdLevel {
    /// AVX-512 (512-bit registers, 16x f32)
    Avx512,
    /// AVX2 (256-bit registers, 8x f32)
    Avx2,
    /// ARM SVE2 (scalable vectors, 2-16x f32)
    ArmSve2,
    /// ARM SVE (scalable vectors, 2-16x f32)
    ArmSve,
    /// ARM NEON (128-bit registers, 4x f32)
    Neon,
    /// Scalar fallback (no SIMD)
    Fallback,
}

impl fmt::Display for SimdLevel {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            SimdLevel::Avx512 => write!(f, "AVX-512 (16x f32)"),
            SimdLevel::Avx2 => write!(f, "AVX2 (8x f32)"),
            SimdLevel::ArmSve2 => write!(f, "ARM SVE2 (scalable)"),
            SimdLevel::ArmSve => write!(f, "ARM SVE (scalable)"),
            SimdLevel::Neon => write!(f, "NEON (4x f32)"),
            SimdLevel::Fallback => write!(f, "Scalar (1x f32)"),
        }
    }
}

impl SimdLevel {
    /// Get the vector width in number of f32 elements
    pub fn width(&self) -> usize {
        match self {
            SimdLevel::Avx512 => 16,
            SimdLevel::Avx2 => 8,
            SimdLevel::ArmSve2 | SimdLevel::ArmSve => {
                // SVE has runtime-determined width
                // Query actual width on ARM platforms
                #[cfg(target_arch = "aarch64")]
                {
                    sve::get_vector_length_f32()
                }
                #[cfg(not(target_arch = "aarch64"))]
                {
                    4 // Fallback to NEON width
                }
            }
            SimdLevel::Neon => 4,
            SimdLevel::Fallback => 1,
        }
    }

    /// Get the vector width in bytes
    pub fn width_bytes(&self) -> usize {
        self.width() * std::mem::size_of::<f32>()
    }
}

/// Detect SIMD capabilities at runtime
pub fn detect_simd_level() -> SimdLevel {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return SimdLevel::Avx512;
        }
        if is_x86_feature_detected!("avx2") {
            return SimdLevel::Avx2;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        // Check for SVE2 (requires runtime detection on Linux)
        if sve::is_sve2_available() {
            return SimdLevel::ArmSve2;
        }

        // Check for SVE
        if sve::is_sve_available() {
            return SimdLevel::ArmSve;
        }

        // NEON is always available on aarch64
        SimdLevel::Neon
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        SimdLevel::Fallback
    }
}

/// Global SIMD level (detected once at program start)
static SIMD_LEVEL: std::sync::OnceLock<SimdLevel> = std::sync::OnceLock::new();

/// Get the detected SIMD level (cached)
pub fn simd_level() -> SimdLevel {
    *SIMD_LEVEL.get_or_init(detect_simd_level)
}

/// Initialize SIMD detection and print capabilities
pub fn init_simd() {
    let level = simd_level();
    println!("🚀 SIMD: {} detected", level);
}

// Platform-specific implementations
#[cfg(target_arch = "x86_64")]
pub mod avx512;

#[cfg(target_arch = "x86_64")]
pub mod avx2;

#[cfg(target_arch = "aarch64")]
pub mod sve;

#[cfg(target_arch = "aarch64")]
pub mod neon;

pub mod fallback;

// Public GEMM interface with automatic dispatch
pub mod gemm;

// INT8 quantized GEMM
pub mod int8_gemm;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_simd_detection() {
        let level = detect_simd_level();
        println!("Detected SIMD level: {}", level);

        // Should always detect something
        assert!(matches!(
            level,
            SimdLevel::Avx512
                | SimdLevel::Avx2
                | SimdLevel::ArmSve2
                | SimdLevel::ArmSve
                | SimdLevel::Neon
                | SimdLevel::Fallback
        ));
    }

    #[test]
    fn test_simd_width() {
        assert_eq!(SimdLevel::Avx512.width(), 16);
        assert_eq!(SimdLevel::Avx2.width(), 8);
        assert_eq!(SimdLevel::Neon.width(), 4);
        assert_eq!(SimdLevel::Fallback.width(), 1);
    }

    #[test]
    fn test_simd_caching() {
        let level1 = simd_level();
        let level2 = simd_level();
        assert_eq!(level1, level2);
    }
}
