//! Activation functions: GELU, ReLU, SiLU, SwiGLU.

use ndarray::{Array2, ArrayView2};

/// SwiGLU activation: swish(gate) * up (SIMD-optimized)
pub fn swiglu_f32(gate: ArrayView2<f32>, up: ArrayView2<f32>) -> Array2<f32> {
    crate::simd::gemm::swiglu_f32(gate, up)
}

/// GELU activation function (SIMD-optimized)
/// Uses the approximation: 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
pub fn gelu_f32(x: ArrayView2<f32>) -> Array2<f32> {
    crate::simd::gemm::gelu_f32(x)
}

/// ReLU activation function: max(0, x)
pub fn relu_f32(x: ArrayView2<f32>) -> Array2<f32> {
    x.mapv(|v| v.max(0.0))
}

/// SiLU (Swish) activation function (SIMD-optimized)
pub fn silu_f32(x: ArrayView2<f32>) -> Array2<f32> {
    crate::simd::gemm::silu_f32(x)
}
