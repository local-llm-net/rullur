//! Fused SwiGLU Activation
//!
//! SwiGLU (Swish-Gated Linear Unit) is used in many modern LLMs:
//! - LLaMA, Llama 2, Llama 3
//! - Qwen, Qwen 2.5
//! - Mixtral
//! - Phi-3 (SiLU variant)
//!
//! Formula: output = silu(gate) * up = gate * sigmoid(gate) * up
//!
//! This fusion combines the SiLU (sigmoid linear unit) and element-wise multiply
//! into a single kernel, avoiding the intermediate SiLU result tensor.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use ndarray::{ArrayView2, ArrayViewMut2};

/// Fused SwiGLU: output = silu(gate) * up
///
/// This is a common activation pattern in modern LLMs.
/// SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
///
/// # Arguments
/// * `gate` - Gate projection output [batch, intermediate_size]
/// * `up` - Up projection output [batch, intermediate_size]
/// * `output` - Output tensor [batch, intermediate_size]
pub fn swiglu_f32(
    gate: ArrayView2<f32>,
    up: ArrayView2<f32>,
    mut output: ArrayViewMut2<f32>,
) {
    let (batch, hidden) = gate.dim();
    assert_eq!(up.dim(), (batch, hidden));
    assert_eq!(output.dim(), (batch, hidden));

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                swiglu_avx2(gate, up, output);
            }
            return;
        }
    }

    // Scalar fallback
    swiglu_scalar(gate, up, output);
}

/// SiLU (Sigmoid Linear Unit) activation
///
/// SiLU(x) = x * sigmoid(x) = x / (1 + exp(-x))
///
/// Also known as Swish-1.
#[inline]
fn silu(x: f32) -> f32 {
    x / (1.0 + (-x).exp())
}

/// Scalar SwiGLU implementation
fn swiglu_scalar(
    gate: ArrayView2<f32>,
    up: ArrayView2<f32>,
    mut output: ArrayViewMut2<f32>,
) {
    let (batch, hidden) = gate.dim();

    for i in 0..batch {
        for j in 0..hidden {
            output[[i, j]] = silu(gate[[i, j]]) * up[[i, j]];
        }
    }
}

/// AVX2 optimized SwiGLU
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn swiglu_avx2(
    gate: ArrayView2<f32>,
    up: ArrayView2<f32>,
    mut output: ArrayViewMut2<f32>,
) {
    let (batch, hidden) = gate.dim();

    for i in 0..batch {
        let mut j = 0;

        // Process 8 elements at a time
        while j + 8 <= hidden {
            let g = _mm256_loadu_ps(&gate[[i, j]] as *const f32);
            let u = _mm256_loadu_ps(&up[[i, j]] as *const f32);

            // Compute silu(g) = g * sigmoid(g) = g / (1 + exp(-g))
            let silu_g = silu_avx2(g);

            // output = silu(g) * u
            let result = _mm256_mul_ps(silu_g, u);
            _mm256_storeu_ps(&mut output[[i, j]] as *mut f32, result);

            j += 8;
        }

        // Handle remaining elements
        while j < hidden {
            output[[i, j]] = silu(gate[[i, j]]) * up[[i, j]];
            j += 1;
        }
    }
}

/// SIMD SiLU using fast exp approximation
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn silu_avx2(x: __m256) -> __m256 {
    // silu(x) = x / (1 + exp(-x))

    // Negate x
    let neg_x = _mm256_xor_ps(x, _mm256_set1_ps(-0.0));

    // Compute exp(-x) using fast approximation
    let exp_neg_x = exp_avx2(neg_x);

    // 1 + exp(-x)
    let one = _mm256_set1_ps(1.0);
    let denom = _mm256_add_ps(one, exp_neg_x);

    // x / (1 + exp(-x))
    _mm256_div_ps(x, denom)
}

/// Fast exp approximation using Schraudolph's method
/// This is accurate to about 2% relative error for most inputs.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn exp_avx2(x: __m256) -> __m256 {
    // Based on Schraudolph's method with improved accuracy
    // exp(x) ≈ 2^(x / ln(2))
    // Using polynomial approximation

    let ln2 = _mm256_set1_ps(std::f32::consts::LN_2);
    let inv_ln2 = _mm256_set1_ps(1.0 / std::f32::consts::LN_2);

    // t = x / ln(2)
    let t = _mm256_mul_ps(x, inv_ln2);

    // Split into integer and fractional parts
    let t_floor = _mm256_floor_ps(t);
    let t_frac = _mm256_sub_ps(t, t_floor);

    // Convert floor to int for 2^n calculation
    let t_int = _mm256_cvtps_epi32(t_floor);

    // 2^frac using polynomial approximation (order 4)
    // p(x) ≈ 2^x for x in [0, 1]
    let c0 = _mm256_set1_ps(1.0);
    let c1 = _mm256_set1_ps(0.6931472);      // ln(2)
    let c2 = _mm256_set1_ps(0.24022651);     // ln(2)^2 / 2
    let c3 = _mm256_set1_ps(0.05550411);     // ln(2)^3 / 6
    let c4 = _mm256_set1_ps(0.009618129);    // ln(2)^4 / 24

    // Horner's method: c0 + x*(c1 + x*(c2 + x*(c3 + x*c4)))
    let mut poly = _mm256_fmadd_ps(t_frac, c4, c3);
    poly = _mm256_fmadd_ps(t_frac, poly, c2);
    poly = _mm256_fmadd_ps(t_frac, poly, c1);
    poly = _mm256_fmadd_ps(t_frac, poly, c0);

    // 2^floor(t) by manipulating IEEE float exponent
    // Add 127 (exponent bias) to integer part and shift left by 23
    let exp_bias = _mm256_set1_epi32(127);
    let shifted = _mm256_slli_epi32(_mm256_add_epi32(t_int, exp_bias), 23);
    let pow2_int = _mm256_castsi256_ps(shifted);

    // exp(x) = 2^floor(t) * 2^frac(t)
    _mm256_mul_ps(pow2_int, poly)
}

/// GELU activation (for completeness, used in BERT-style models)
///
/// GELU(x) = x * Φ(x) where Φ is the standard normal CDF
/// Fast approximation: GELU(x) ≈ 0.5 * x * (1 + tanh(sqrt(2/π) * (x + 0.044715 * x^3)))
pub fn gelu_f32(
    input: ArrayView2<f32>,
    mut output: ArrayViewMut2<f32>,
) {
    let (batch, hidden) = input.dim();
    assert_eq!(output.dim(), (batch, hidden));

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                gelu_avx2(input, output);
            }
            return;
        }
    }

    // Scalar fallback
    gelu_scalar(input, output);
}

#[inline]
fn gelu_scalar_val(x: f32) -> f32 {
    // Fast GELU approximation
    let sqrt_2_over_pi: f32 = 0.7978845608;
    let coef = 0.044715;
    let inner = sqrt_2_over_pi * (x + coef * x * x * x);
    0.5 * x * (1.0 + inner.tanh())
}

fn gelu_scalar(
    input: ArrayView2<f32>,
    mut output: ArrayViewMut2<f32>,
) {
    let (batch, hidden) = input.dim();
    for i in 0..batch {
        for j in 0..hidden {
            output[[i, j]] = gelu_scalar_val(input[[i, j]]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn gelu_avx2(
    input: ArrayView2<f32>,
    mut output: ArrayViewMut2<f32>,
) {
    let (batch, hidden) = input.dim();

    let sqrt_2_over_pi = _mm256_set1_ps(0.7978845608);
    let coef = _mm256_set1_ps(0.044715);
    let half = _mm256_set1_ps(0.5);
    let one = _mm256_set1_ps(1.0);

    for i in 0..batch {
        let mut j = 0;
        while j + 8 <= hidden {
            let x = _mm256_loadu_ps(&input[[i, j]] as *const f32);

            // x^3
            let x2 = _mm256_mul_ps(x, x);
            let x3 = _mm256_mul_ps(x2, x);

            // inner = sqrt(2/π) * (x + 0.044715 * x^3)
            let inner = _mm256_mul_ps(sqrt_2_over_pi,
                _mm256_fmadd_ps(coef, x3, x));

            // tanh approximation using exp
            let tanh_inner = tanh_avx2(inner);

            // 0.5 * x * (1 + tanh(inner))
            let result = _mm256_mul_ps(half,
                _mm256_mul_ps(x, _mm256_add_ps(one, tanh_inner)));

            _mm256_storeu_ps(&mut output[[i, j]] as *mut f32, result);
            j += 8;
        }

        while j < hidden {
            output[[i, j]] = gelu_scalar_val(input[[i, j]]);
            j += 1;
        }
    }
}

/// Fast tanh approximation
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
#[inline]
unsafe fn tanh_avx2(x: __m256) -> __m256 {
    // tanh(x) = (exp(2x) - 1) / (exp(2x) + 1)
    let two = _mm256_set1_ps(2.0);
    let one = _mm256_set1_ps(1.0);

    let two_x = _mm256_mul_ps(x, two);
    let exp_2x = exp_avx2(two_x);

    let numer = _mm256_sub_ps(exp_2x, one);
    let denom = _mm256_add_ps(exp_2x, one);

    _mm256_div_ps(numer, denom)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;
    use approx::assert_relative_eq;

    #[test]
    fn test_silu_basic() {
        // Test basic SiLU values
        assert_relative_eq!(silu(0.0), 0.0, epsilon = 1e-6);
        assert_relative_eq!(silu(1.0), 1.0 / (1.0 + (-1.0_f32).exp()), epsilon = 1e-6);
        assert!(silu(2.0) > silu(1.0)); // Monotonically increasing for positive x
    }

    #[test]
    fn test_swiglu_basic() {
        let gate = Array2::from_shape_vec((2, 4), vec![
            0.0, 1.0, 2.0, -1.0,
            0.5, -0.5, 1.5, -1.5,
        ]).unwrap();

        let up = Array2::from_shape_vec((2, 4), vec![
            1.0, 1.0, 1.0, 1.0,
            2.0, 2.0, 2.0, 2.0,
        ]).unwrap();

        let mut output = Array2::zeros((2, 4));

        swiglu_f32(gate.view(), up.view(), output.view_mut());

        // Verify against reference
        for i in 0..2 {
            for j in 0..4 {
                let expected = silu(gate[[i, j]]) * up[[i, j]];
                assert_relative_eq!(output[[i, j]], expected, epsilon = 1e-5);
            }
        }
    }

    #[test]
    fn test_swiglu_larger() {
        // Test with larger arrays to exercise SIMD paths
        let hidden = 128;
        let gate = Array2::from_shape_fn((4, hidden), |(i, j)| {
            ((i * 7 + j * 11) % 17) as f32 / 8.5 - 1.0
        });
        let up = Array2::from_shape_fn((4, hidden), |(i, j)| {
            ((i * 13 + j * 5) % 19) as f32 / 9.5 - 1.0
        });
        let mut output = Array2::zeros((4, hidden));

        swiglu_f32(gate.view(), up.view(), output.view_mut());

        // Verify first row
        for j in 0..hidden {
            let expected = silu(gate[[0, j]]) * up[[0, j]];
            assert_relative_eq!(output[[0, j]], expected, epsilon = 0.02);
        }
    }

    #[test]
    fn test_gelu_basic() {
        let input = Array2::from_shape_vec((1, 4), vec![0.0, 1.0, -1.0, 2.0]).unwrap();
        let mut output = Array2::zeros((1, 4));

        gelu_f32(input.view(), output.view_mut());

        // GELU(0) = 0
        assert_relative_eq!(output[[0, 0]], 0.0, epsilon = 1e-5);

        // GELU is monotonic and GELU(x) ≈ x for large positive x
        assert!(output[[0, 3]] > output[[0, 1]]); // GELU(2) > GELU(1)
    }

    #[test]
    fn test_gelu_larger() {
        let hidden = 64;
        let input = Array2::from_shape_fn((2, hidden), |(i, j)| {
            ((i + j) % 7) as f32 / 3.5 - 1.0
        });
        let mut output = Array2::zeros((2, hidden));

        gelu_f32(input.view(), output.view_mut());

        // Verify against scalar
        for i in 0..2 {
            for j in 0..hidden {
                let expected = gelu_scalar_val(input[[i, j]]);
                assert_relative_eq!(output[[i, j]], expected, epsilon = 0.02);
            }
        }
    }
}
