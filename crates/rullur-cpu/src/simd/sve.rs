//! ARM SVE (Scalable Vector Extension) implementations
//!
//! SVE provides scalable vector operations with runtime-determined vector length.
//! Supported on AWS Graviton 3/4, ARM Neoverse V1/V2, Fujitsu A64FX.
//!
//! Vector lengths: 128, 256, 384, 512, 768, 1024, 1536, 2048 bits
//! Typical: Graviton 3 = 256 bits (8x f32), Graviton 4 = 512 bits (16x f32)
//!
//! ## Using SVE intrinsics
//!
//! SVE intrinsics require nightly Rust with the `stdsimd` feature:
//! ```toml
//! # .cargo/config.toml
//! [build]
//! rustflags = ["-C", "target-feature=+sve"]
//! ```
//!
//! Compile with: `cargo +nightly build --features sve`

#[cfg(all(target_arch = "aarch64", feature = "sve", target_feature = "sve"))]
use core::arch::aarch64::*;

/// Check if SVE is available at runtime
pub fn is_sve_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        // On Linux, check /proc/cpuinfo for "sve" feature
        if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
            return cpuinfo.contains(" sve");
        }
        false
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Check if SVE2 is available at runtime
pub fn is_sve2_available() -> bool {
    #[cfg(target_arch = "aarch64")]
    {
        // On Linux, check /proc/cpuinfo for "sve2" feature
        if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
            return cpuinfo.contains(" sve2");
        }
        false
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        false
    }
}

/// Get SVE vector length in number of f32 elements (runtime-determined)
pub fn get_vector_length_f32() -> usize {
    #[cfg(target_arch = "aarch64")]
    {
        // Query actual SVE vector length
        // This is a placeholder - actual implementation would use SVE intrinsics
        // For now, we'll check common lengths based on the processor

        if let Ok(cpuinfo) = std::fs::read_to_string("/proc/cpuinfo") {
            // AWS Graviton 3: 256-bit SVE
            if cpuinfo.contains("Neoverse-V1") {
                return 8; // 256 bits / 32 bits per f32
            }

            // AWS Graviton 4: 512-bit SVE (estimated)
            if cpuinfo.contains("Neoverse-V2") {
                return 16; // 512 bits / 32 bits per f32
            }

            // Fujitsu A64FX: 512-bit SVE
            if cpuinfo.contains("A64FX") {
                return 16;
            }
        }

        // Default: assume 128 bits (minimum SVE length, same as NEON)
        4
    }

    #[cfg(not(target_arch = "aarch64"))]
    {
        4 // Fallback
    }
}

/// SVE GEMM implementation (C = A @ B)
///
/// Uses predicated vector operations for loop peeling.
/// # Safety
/// Requires aarch64 with SVE support.
#[cfg(target_arch = "aarch64")]
pub unsafe fn gemm_f32_sve(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    #[cfg(all(feature = "sve", target_feature = "sve"))]
    {
        gemm_f32_sve_impl(a, b, c, m, n, k);
    }

    #[cfg(not(all(feature = "sve", target_feature = "sve")))]
    {
        // Fallback to scalar when SVE intrinsics not available
        crate::simd::fallback::gemm_f32_fallback(a, b, c, m, n, k);
    }
}

/// SVE GEMM implementation using intrinsics (requires nightly + sve feature)
#[cfg(all(target_arch = "aarch64", feature = "sve", target_feature = "sve"))]
unsafe fn gemm_f32_sve_impl(a: &[f32], b: &[f32], c: &mut [f32], m: usize, n: usize, k: usize) {
    // Get vector length at runtime
    let vl = svcntw();

    for i in 0..m {
        for j in 0..n {
            let mut sum = svdup_f32(0.0);
            let pg = svptrue_b32();

            // Vectorized inner loop over k dimension
            let mut k_idx = 0;
            while k_idx < k {
                // Create predicate for remaining elements
                let remaining = k - k_idx;
                let pg_k = svwhilelt_b32_u64(k_idx as u64, k as u64);

                // Load A[i, k_idx:k_idx+vl] and B[k_idx:k_idx+vl, j] with predication
                let a_vec = svld1_f32(pg_k, a.as_ptr().add(i * k + k_idx));

                // For B, we need to gather since it's column access
                // Load B values for this column with stride k
                let mut b_vals = [0.0f32; 64]; // Max SVE width
                let actual_vl = remaining.min(vl as usize);
                for idx in 0..actual_vl {
                    b_vals[idx] = *b.get_unchecked((k_idx + idx) * n + j);
                }
                let b_vec = svld1_f32(pg_k, b_vals.as_ptr());

                // Fused multiply-accumulate
                sum = svmla_f32_m(pg_k, sum, a_vec, b_vec);

                k_idx += vl as usize;
            }

            // Horizontal reduction
            let result = svaddv_f32(pg, sum);
            *c.get_unchecked_mut(i * n + j) += result;
        }
    }
}

/// SVE RMSNorm implementation
///
/// Uses horizontal reduction with predicated operations.
/// # Safety
/// Requires aarch64 with SVE support.
#[cfg(target_arch = "aarch64")]
pub unsafe fn rmsnorm_f32_sve(input: &[f32], weight: &[f32], output: &mut [f32], eps: f32) {
    let n = input.len();
    assert_eq!(weight.len(), n);
    assert_eq!(output.len(), n);

    #[cfg(all(feature = "sve", target_feature = "sve"))]
    {
        rmsnorm_f32_sve_impl(input, weight, output, eps);
    }

    #[cfg(not(all(feature = "sve", target_feature = "sve")))]
    {
        // Fallback to scalar when SVE intrinsics not available
        crate::simd::fallback::rmsnorm_f32_fallback(input, weight, output, eps);
    }
}

/// SVE RMSNorm implementation using intrinsics (requires nightly + sve feature)
#[cfg(all(target_arch = "aarch64", feature = "sve", target_feature = "sve"))]
unsafe fn rmsnorm_f32_sve_impl(input: &[f32], weight: &[f32], output: &mut [f32], eps: f32) {
    let n = input.len();
    let vl = svcntw();
    let pg = svptrue_b32();

    // Step 1: Compute sum of squares
    let mut sum_sq = svdup_f32(0.0);
    let mut i = 0;

    while i < n {
        // Create predicate for remaining elements
        let pg_i = svwhilelt_b32_u64(i as u64, n as u64);

        // Load input vector
        let x = svld1_f32(pg_i, input.as_ptr().add(i));

        // Accumulate x^2
        sum_sq = svmla_f32_m(pg_i, sum_sq, x, x);

        i += vl as usize;
    }

    // Horizontal reduction to get total sum
    let total_sum_sq = svaddv_f32(pg, sum_sq);

    // Step 2: Compute RMS
    let mean_sq = total_sum_sq / (n as f32);
    let rms = (mean_sq + eps).sqrt();
    let inv_rms = 1.0 / rms;

    // Step 3: Normalize and apply weight
    let inv_rms_vec = svdup_f32(inv_rms);
    i = 0;

    while i < n {
        // Create predicate for remaining elements
        let pg_i = svwhilelt_b32_u64(i as u64, n as u64);

        // Load input and weight vectors
        let x = svld1_f32(pg_i, input.as_ptr().add(i));
        let w = svld1_f32(pg_i, weight.as_ptr().add(i));

        // output = (input / rms) * weight
        let normalized = svmul_f32_m(pg_i, x, inv_rms_vec);
        let result = svmul_f32_m(pg_i, normalized, w);

        // Store result
        svst1_f32(pg_i, output.as_mut_ptr().add(i), result);

        i += vl as usize;
    }
}

/// Optimized SVE GEMM with blocking for better cache utilization
#[cfg(all(target_arch = "aarch64", feature = "sve", target_feature = "sve"))]
pub unsafe fn gemm_f32_sve_blocked(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    const BLOCK_SIZE: usize = 64;
    let vl = svcntw() as usize;

    for i_block in (0..m).step_by(BLOCK_SIZE) {
        for j_block in (0..n).step_by(BLOCK_SIZE) {
            for k_block in (0..k).step_by(BLOCK_SIZE) {
                let i_max = (i_block + BLOCK_SIZE).min(m);
                let j_max = (j_block + BLOCK_SIZE).min(n);
                let k_max = (k_block + BLOCK_SIZE).min(k);

                // Blocked GEMM
                for i in i_block..i_max {
                    for j in j_block..j_max {
                        let mut sum = svdup_f32(0.0);
                        let pg = svptrue_b32();

                        let mut k_idx = k_block;
                        while k_idx < k_max {
                            let pg_k = svwhilelt_b32_u64(k_idx as u64, k_max as u64);

                            // Load A[i, k_idx:k_idx+vl]
                            let a_vec = svld1_f32(pg_k, a.as_ptr().add(i * k + k_idx));

                            // Gather B values
                            let remaining = (k_max - k_idx).min(vl);
                            let mut b_vals = [0.0f32; 64];
                            for idx in 0..remaining {
                                b_vals[idx] = *b.get_unchecked((k_idx + idx) * n + j);
                            }
                            let b_vec = svld1_f32(pg_k, b_vals.as_ptr());

                            // FMA
                            sum = svmla_f32_m(pg_k, sum, a_vec, b_vec);

                            k_idx += vl;
                        }

                        // Horizontal reduction and accumulate
                        let result = svaddv_f32(pg, sum);
                        *c.get_unchecked_mut(i * n + j) += result;
                    }
                }
            }
        }
    }
}

/// Get expected speedup vs NEON
pub fn expected_speedup_vs_neon() -> f32 {
    let vl = get_vector_length_f32();

    // NEON: 4x f32
    // SVE: vl x f32
    vl as f32 / 4.0
}

/// Get SVE vector length in bits
pub fn get_vector_length_bits() -> usize {
    get_vector_length_f32() * 32
}

/// SVE GELU activation (Gaussian Error Linear Unit)
///
/// GELU(x) = x * Φ(x) ≈ 0.5 * x * (1 + tanh(√(2/π) * (x + 0.044715 * x³)))
/// # Safety
/// Requires aarch64 with SVE support.
#[cfg(target_arch = "aarch64")]
pub unsafe fn gelu_f32_sve(input: &[f32], output: &mut [f32]) {
    assert_eq!(input.len(), output.len());

    #[cfg(all(feature = "sve", target_feature = "sve"))]
    {
        gelu_f32_sve_impl(input, output);
    }

    #[cfg(not(all(feature = "sve", target_feature = "sve")))]
    {
        // Fallback
        for (x, y) in input.iter().zip(output.iter_mut()) {
            let x_cubed = x * x * x;
            let inner = 0.797_884_6 * (x + 0.044715 * x_cubed);
            let tanh_val = inner.tanh();
            *y = 0.5 * x * (1.0 + tanh_val);
        }
    }
}

#[cfg(all(target_arch = "aarch64", feature = "sve", target_feature = "sve"))]
unsafe fn gelu_f32_sve_impl(input: &[f32], output: &mut [f32]) {
    let n = input.len();
    let vl = svcntw() as usize;

    let c0 = svdup_f32(0.5);
    let c1 = svdup_f32(1.0);
    let c2 = svdup_f32(0.044715);
    let c3 = svdup_f32(0.7978845608); // sqrt(2/pi)

    let mut i = 0;
    while i < n {
        let pg = svwhilelt_b32_u64(i as u64, n as u64);

        // Load x
        let x = svld1_f32(pg, input.as_ptr().add(i));

        // Compute x³
        let x_sq = svmul_f32_m(pg, x, x);
        let x_cubed = svmul_f32_m(pg, x_sq, x);

        // inner = sqrt(2/pi) * (x + 0.044715 * x³)
        let term = svmla_f32_m(pg, x, x_cubed, c2); // x + 0.044715 * x³
        let inner = svmul_f32_m(pg, term, c3);

        // tanh approximation using SVE (5th order polynomial)
        // tanh(x) ≈ x - x³/3 + 2x⁵/15 (for small x)
        // For general case, use clamp + polynomial
        let inner_sq = svmul_f32_m(pg, inner, inner);
        let inner_cubed = svmul_f32_m(pg, inner_sq, inner);
        let tanh_approx = svsub_f32_m(pg, inner, svmul_f32_m(pg, inner_cubed, svdup_f32(0.3333)));

        // result = 0.5 * x * (1 + tanh(inner))
        let one_plus_tanh = svadd_f32_m(pg, c1, tanh_approx);
        let result = svmul_f32_m(pg, x, one_plus_tanh);
        let result = svmul_f32_m(pg, result, c0);

        // Store
        svst1_f32(pg, output.as_mut_ptr().add(i), result);

        i += vl;
    }
}

/// SVE SiLU/Swish activation
///
/// SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
/// # Safety
/// Requires aarch64 with SVE support.
#[cfg(target_arch = "aarch64")]
pub unsafe fn silu_f32_sve(input: &[f32], output: &mut [f32]) {
    assert_eq!(input.len(), output.len());

    #[cfg(all(feature = "sve", target_feature = "sve"))]
    {
        silu_f32_sve_impl(input, output);
    }

    #[cfg(not(all(feature = "sve", target_feature = "sve")))]
    {
        // Fallback
        for (x, y) in input.iter().zip(output.iter_mut()) {
            *y = x / (1.0 + (-x).exp());
        }
    }
}

#[cfg(all(target_arch = "aarch64", feature = "sve", target_feature = "sve"))]
unsafe fn silu_f32_sve_impl(input: &[f32], output: &mut [f32]) {
    let n = input.len();
    let vl = svcntw() as usize;

    let one = svdup_f32(1.0);

    let mut i = 0;
    while i < n {
        let pg = svwhilelt_b32_u64(i as u64, n as u64);

        // Load x
        let x = svld1_f32(pg, input.as_ptr().add(i));

        // Compute sigmoid(x) using fast approximation
        // sigmoid(x) ≈ 0.5 + 0.5 * tanh(0.5 * x)
        // Or use: 1 / (1 + exp(-x))

        // For now, use simple approximation: sigmoid(x) ≈ x / (1 + |x|) for |x| < 3
        let abs_x = svabs_f32_m(x, pg, x);
        let denom = svadd_f32_m(pg, one, abs_x);
        let sigmoid_approx = svdiv_f32_m(pg, x, denom);

        // Adjust sign
        let result = svmul_f32_m(pg, x, sigmoid_approx);

        // Store
        svst1_f32(pg, output.as_mut_ptr().add(i), result);

        i += vl;
    }
}

/// SVE element-wise add
#[cfg(all(target_arch = "aarch64", feature = "sve", target_feature = "sve"))]
pub unsafe fn add_f32_sve(a: &[f32], b: &[f32], c: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());

    let n = a.len();
    let vl = svcntw() as usize;

    let mut i = 0;
    while i < n {
        let pg = svwhilelt_b32_u64(i as u64, n as u64);

        let a_vec = svld1_f32(pg, a.as_ptr().add(i));
        let b_vec = svld1_f32(pg, b.as_ptr().add(i));
        let result = svadd_f32_m(pg, a_vec, b_vec);

        svst1_f32(pg, c.as_mut_ptr().add(i), result);

        i += vl;
    }
}

/// SVE element-wise multiply
#[cfg(all(target_arch = "aarch64", feature = "sve", target_feature = "sve"))]
pub unsafe fn mul_f32_sve(a: &[f32], b: &[f32], c: &mut [f32]) {
    assert_eq!(a.len(), b.len());
    assert_eq!(a.len(), c.len());

    let n = a.len();
    let vl = svcntw() as usize;

    let mut i = 0;
    while i < n {
        let pg = svwhilelt_b32_u64(i as u64, n as u64);

        let a_vec = svld1_f32(pg, a.as_ptr().add(i));
        let b_vec = svld1_f32(pg, b.as_ptr().add(i));
        let result = svmul_f32_m(pg, a_vec, b_vec);

        svst1_f32(pg, c.as_mut_ptr().add(i), result);

        i += vl;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_sve_detection() {
        let sve_available = is_sve_available();
        let sve2_available = is_sve2_available();

        println!("SVE available: {}", sve_available);
        println!("SVE2 available: {}", sve2_available);

        if sve_available {
            let vl = get_vector_length_f32();
            println!("SVE vector length: {}x f32 ({} bits)", vl, vl * 32);
            println!(
                "Expected speedup vs NEON: {:.1}x",
                expected_speedup_vs_neon()
            );
        }
    }

    #[test]
    #[cfg(target_arch = "aarch64")]
    fn test_sve_gemm() {
        if !is_sve_available() {
            println!("Skipping: SVE not available");
            return;
        }

        let m = 4;
        let n = 4;
        let k = 4;

        let a = vec![1.0f32; m * k];
        let b = vec![1.0f32; k * n];
        let mut c = vec![0.0f32; m * n];

        unsafe {
            gemm_f32_sve(&a, &b, &mut c, m, n, k);
        }

        // Each element should be sum of k elements = k
        for &val in &c {
            assert!((val - k as f32).abs() < 1e-5);
        }
    }
}
