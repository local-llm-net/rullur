//! Backend capability detection
//!
//! Automatically detects available hardware backends and their capabilities.

use crate::backend_manager::BackendCapabilities;
use rullur_core::{BackendType, Result, RullurError};

/// Detect CPU capabilities
pub fn detect_cpu_capabilities() -> BackendCapabilities {
    #[cfg(target_arch = "x86_64")]
    {
        detect_x86_cpu_capabilities()
    }

    #[cfg(target_arch = "aarch64")]
    {
        detect_arm_cpu_capabilities()
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        // Generic CPU
        BackendCapabilities {
            backend_type: BackendType::Cpu,
            total_memory: estimate_system_memory(),
            has_tensor_cores: false,
            has_fp16: false,
            has_int8: true,
            has_int4: true,
            max_compute_units: num_cpus::get(),
            peak_tflops_fp32: estimate_cpu_tflops(),
            peak_tflops_fp16_tensor: None,
            memory_bandwidth_gbs: 40.0, // Typical DDR4
        }
    }
}

#[cfg(target_arch = "x86_64")]
fn detect_x86_cpu_capabilities() -> BackendCapabilities {
    use std::arch::is_x86_feature_detected;

    // Detect SIMD features
    let has_avx512 = is_x86_feature_detected!("avx512f");
    let has_avx2 = is_x86_feature_detected!("avx2");
    let has_avx = is_x86_feature_detected!("avx");
    let has_fma = is_x86_feature_detected!("fma");
    let has_avx512_vnni = is_x86_feature_detected!("avx512vnni");
    let has_avx512_bf16 = is_x86_feature_detected!("avx512bf16");

    // Estimate performance based on features
    let mut tflops = 0.1; // Base

    if has_avx512 {
        tflops += 0.8; // ~0.9 TFLOPS for AVX-512
    } else if has_avx2 {
        tflops += 0.3; // ~0.4 TFLOPS for AVX2
    } else if has_avx {
        tflops += 0.15; // ~0.25 TFLOPS for AVX
    }

    if has_fma {
        tflops *= 2.0; // FMA doubles throughput
    }

    // FP16 support (approximation with AVX-512 BF16 or VNNI)
    let has_fp16 = has_avx512_bf16;

    BackendCapabilities {
        backend_type: BackendType::Cpu,
        total_memory: estimate_system_memory(),
        has_tensor_cores: false,
        has_fp16,
        has_int8: has_avx512_vnni || has_avx2, // INT8 with VNNI or AVX2
        has_int4: has_avx512_vnni,             // INT4 with VNNI
        max_compute_units: num_cpus::get(),
        peak_tflops_fp32: tflops,
        peak_tflops_fp16_tensor: if has_fp16 {
            Some(tflops * 2.0) // ~2x with lower precision
        } else {
            None
        },
        memory_bandwidth_gbs: estimate_memory_bandwidth(),
    }
}

#[cfg(target_arch = "aarch64")]
fn detect_arm_cpu_capabilities() -> BackendCapabilities {
    // Detect ARM features
    #[cfg(target_feature = "neon")]
    let has_neon = true;

    #[cfg(not(target_feature = "neon"))]
    let has_neon = false;

    #[cfg(target_feature = "sve")]
    let has_sve = true;

    #[cfg(not(target_feature = "sve"))]
    let has_sve = false;

    let mut tflops = 0.1;

    if has_sve {
        tflops += 0.6; // SVE is powerful
    } else if has_neon {
        tflops += 0.3; // NEON is decent
    }

    // ARM typically supports FP16 natively
    let has_fp16 = true;

    BackendCapabilities {
        backend_type: BackendType::Cpu,
        total_memory: estimate_system_memory(),
        has_tensor_cores: false,
        has_fp16,
        has_int8: has_neon,
        has_int4: has_sve, // INT4 with SVE
        max_compute_units: num_cpus::get(),
        peak_tflops_fp32: tflops,
        peak_tflops_fp16_tensor: if has_fp16 { Some(tflops * 2.0) } else { None },
        memory_bandwidth_gbs: estimate_memory_bandwidth(),
    }
}

/// Detect CUDA capabilities (if available)
#[cfg(feature = "cuda")]
pub fn detect_cuda_capabilities() -> Result<BackendCapabilities> {
    let backend_type = match std::env::var("RULLUR_CUDA_BACKEND_TYPE")
        .ok()
        .or_else(|| std::env::var("CUDA_ARCH").ok())
        .unwrap_or_else(|| "cuda-ada".to_string())
        .to_ascii_lowercase()
        .as_str()
    {
        "sm_80" | "sm80" | "cuda-ampere" | "ampere" | "a100" | "a30" | "a40" => {
            BackendType::CudaAmpere
        }
        "sm_90" | "sm90" | "cuda-hopper" | "hopper" | "h100" | "h200" => BackendType::CudaHopper,
        "sm_100" | "sm100" | "cuda-blackwell" | "blackwell" | "b100" | "b200" => {
            BackendType::CudaBlackwell
        }
        _ => BackendType::CudaAda,
    };

    let total_memory = std::env::var("RULLUR_CUDA_TOTAL_MEMORY_BYTES")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(0);

    let max_compute_units = std::env::var("RULLUR_CUDA_COMPUTE_UNITS")
        .ok()
        .and_then(|value| value.parse::<usize>().ok())
        .unwrap_or(1);

    let peak_tflops_fp32 = std::env::var("RULLUR_CUDA_PEAK_TFLOPS_FP32")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.0);

    let peak_tflops_fp16_tensor = std::env::var("RULLUR_CUDA_PEAK_TFLOPS_FP16")
        .ok()
        .and_then(|value| value.parse::<f64>().ok());

    let memory_bandwidth_gbs = std::env::var("RULLUR_CUDA_MEMORY_BANDWIDTH_GBS")
        .ok()
        .and_then(|value| value.parse::<f64>().ok())
        .unwrap_or(0.0);

    Ok(BackendCapabilities {
        backend_type,
        total_memory,
        has_tensor_cores: true,
        has_fp16: true,
        has_int8: true,
        has_int4: true,
        max_compute_units,
        peak_tflops_fp32,
        peak_tflops_fp16_tensor,
        memory_bandwidth_gbs,
    })
}

#[cfg(not(feature = "cuda"))]
pub fn detect_cuda_capabilities() -> Result<BackendCapabilities> {
    Err(RullurError::Backend(
        "CUDA support not compiled".to_string(),
    ))
}

/// Detect ROCm capabilities (if available)
#[cfg(feature = "rocm")]
pub fn detect_rocm_capabilities() -> Result<BackendCapabilities> {
    Err(RullurError::Backend(
        "ROCm detection not yet implemented".to_string(),
    ))
}

#[cfg(not(feature = "rocm"))]
pub fn detect_rocm_capabilities() -> Result<BackendCapabilities> {
    Err(RullurError::Backend(
        "ROCm support not compiled".to_string(),
    ))
}

/// Detect Metal capabilities (macOS)
#[cfg(all(target_os = "macos", feature = "metal"))]
pub fn detect_metal_capabilities() -> Result<BackendCapabilities> {
    Err(RullurError::Backend(
        "Metal detection not yet implemented".to_string(),
    ))
}

#[cfg(not(all(target_os = "macos", feature = "metal")))]
pub fn detect_metal_capabilities() -> Result<BackendCapabilities> {
    Err(RullurError::Backend(
        "Metal support not available on this platform".to_string(),
    ))
}

/// Detect all available backends
pub fn detect_all_backends() -> Vec<BackendCapabilities> {
    let mut backends = Vec::new();

    // CPU is always available
    backends.push(detect_cpu_capabilities());

    // Try CUDA
    if let Ok(cuda_caps) = detect_cuda_capabilities() {
        backends.push(cuda_caps);
    }

    // Try ROCm
    if let Ok(rocm_caps) = detect_rocm_capabilities() {
        backends.push(rocm_caps);
    }

    // Try Metal
    if let Ok(metal_caps) = detect_metal_capabilities() {
        backends.push(metal_caps);
    }

    backends
}

/// Estimate system memory
fn estimate_system_memory() -> usize {
    #[cfg(target_os = "linux")]
    {
        // Read from /proc/meminfo
        if let Ok(meminfo) = std::fs::read_to_string("/proc/meminfo") {
            for line in meminfo.lines() {
                if line.starts_with("MemTotal:") {
                    if let Some(kb_str) = line.split_whitespace().nth(1) {
                        if let Ok(kb) = kb_str.parse::<usize>() {
                            return kb * 1024; // Convert to bytes
                        }
                    }
                }
            }
        }
    }

    #[cfg(target_os = "macos")]
    {
        // Use sysctl on macOS
        use std::process::Command;

        if let Ok(output) = Command::new("sysctl").arg("hw.memsize").output() {
            if let Ok(output_str) = String::from_utf8(output.stdout) {
                if let Some(bytes_str) = output_str.split(':').nth(1) {
                    if let Ok(bytes) = bytes_str.trim().parse::<usize>() {
                        return bytes;
                    }
                }
            }
        }
    }

    #[cfg(target_os = "windows")]
    {
        // Use GlobalMemoryStatusEx on Windows
        // This would need unsafe Windows API calls
        // For now, return a default
    }

    // Default: 16GB
    16_000_000_000
}

/// Estimate CPU TFLOPS
#[allow(dead_code)]
fn estimate_cpu_tflops() -> f64 {
    // Very rough estimate based on cores
    let cores = num_cpus::get() as f64;

    // Assume ~4 GHz, 16 FLOPS/cycle with AVX2 (8 floats × 2 with FMA)
    // = 4 billion cycles/sec × 16 FLOPS/cycle × cores
    // = 64 GFLOPS/core
    (cores * 64.0) / 1000.0 // Convert to TFLOPS
}

/// Estimate memory bandwidth
fn estimate_memory_bandwidth() -> f64 {
    // Typical values:
    // DDR4-3200: 25.6 GB/s per channel, usually 2 channels = 51.2 GB/s
    // DDR5-4800: 38.4 GB/s per channel, usually 2 channels = 76.8 GB/s

    #[cfg(target_arch = "x86_64")]
    {
        // Assume DDR4 for x86
        51.2
    }

    #[cfg(target_arch = "aarch64")]
    {
        // Apple Silicon has much higher bandwidth (200+ GB/s)
        // But let's use a conservative estimate
        100.0
    }

    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    {
        40.0 // Generic
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_detect_cpu_capabilities() {
        let caps = detect_cpu_capabilities();

        assert_eq!(caps.backend_type, BackendType::Cpu);
        assert!(caps.total_memory > 0);
        assert!(caps.max_compute_units > 0);
        assert!(caps.peak_tflops_fp32 > 0.0);

        println!("Detected CPU capabilities:");
        println!("  Memory: {} GB", caps.total_memory / 1_000_000_000);
        println!("  Cores: {}", caps.max_compute_units);
        println!("  FP32 TFLOPS: {:.2}", caps.peak_tflops_fp32);
        println!("  FP16: {}", caps.has_fp16);
        println!("  INT8: {}", caps.has_int8);
        println!("  INT4: {}", caps.has_int4);
        println!("  Memory bandwidth: {:.1} GB/s", caps.memory_bandwidth_gbs);
    }

    #[test]
    fn test_detect_all_backends() {
        let backends = detect_all_backends();

        assert!(!backends.is_empty(), "Should detect at least CPU");

        println!("Detected {} backend(s):", backends.len());
        for caps in backends {
            println!(
                "  - {:?}: {:.2} TFLOPS",
                caps.backend_type, caps.peak_tflops_fp32
            );
        }
    }
}
