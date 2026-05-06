//! Mamba State-Space Model (SSM) CUDA Operations
//!
//! Implements selective scan and discrete parameter conversion for
//! Mamba / State-Space Models.
//!
//! # Architecture
//!
//! Mamba replaces attention with a selective state space model:
//! - h_t = A_bar * h_{t-1} + B_bar * x_t
//! - y_t = C * h_t + D * x_t
//!
//! where A_bar = exp(delta * A) and B_bar = delta * B.

use crate::ffi::CudaStreamT;
use crate::{CudaError, CudaResult};
use half::f16;

/// Mamba SSM configuration
#[derive(Debug, Clone, Copy)]
pub struct MambaConfig {
    /// Model dimension (D)
    pub dim: usize,
    /// State dimension (N), typically 16
    pub state_dim: usize,
    /// Sequence length (L)
    pub seq_len: usize,
    /// Batch size (B)
    pub batch_size: usize,
    /// Data type
    pub use_fp16: bool,
}

impl Default for MambaConfig {
    fn default() -> Self {
        Self {
            dim: 768,
            state_dim: 16,
            seq_len: 2048,
            batch_size: 1,
            use_fp16: false,
        }
    }
}

/// Mamba selective scan operation
///
/// Computes the forward pass of the selective state space model.
pub struct SelectiveScan {
    config: MambaConfig,
}

impl SelectiveScan {
    /// Create a new selective scan operation
    pub fn new(config: MambaConfig) -> Self {
        Self { config }
    }

    /// Launch selective scan forward pass (FP32)
    ///
    /// # Arguments
    /// * `x` - Input tensor [batch, seq_len, dim]
    /// * `delta` - Time step [batch, seq_len, dim]
    /// * `A` - SSM parameter [dim, state_dim]
    /// * `B` - SSM input [batch, seq_len, state_dim]
    /// * `C` - SSM output [batch, seq_len, state_dim]
    /// * `D` - Skip connection [dim] (optional)
    /// * `y` - Output [batch, seq_len, dim]
    /// * `stream` - CUDA stream
    ///
    /// # Safety
    /// All pointers must be valid device pointers.
    pub unsafe fn forward_fp32(
        &self,
        x: *const f32,
        delta: *const f32,
        A: *const f32,
        B: *const f32,
        C: *const f32,
        D: *const f32,
        y: *mut f32,
        stream: CudaStreamT,
    ) -> CudaResult<()> {
        launch_selective_scan_fp32(
            x,
            delta,
            A,
            B,
            C,
            D,
            y,
            self.config.batch_size as i32,
            self.config.seq_len as i32,
            self.config.dim as i32,
            self.config.state_dim as i32,
            stream,
        );
        Ok(())
    }

    /// Launch selective scan forward pass (FP16)
    ///
    /// # Safety
    /// All pointers must be valid device pointers.
    pub unsafe fn forward_fp16(
        &self,
        x: *const f16,
        delta: *const f16,
        A: *const f16,
        B: *const f16,
        C: *const f16,
        D: *const f16,
        y: *mut f16,
        stream: CudaStreamT,
    ) -> CudaResult<()> {
        launch_selective_scan_fp16(
            x as *const libc::c_void,
            delta as *const libc::c_void,
            A as *const libc::c_void,
            B as *const libc::c_void,
            C as *const libc::c_void,
            if D.is_null() {
                std::ptr::null()
            } else {
                D as *const libc::c_void
            },
            y as *mut libc::c_void,
            self.config.batch_size as i32,
            self.config.seq_len as i32,
            self.config.dim as i32,
            self.config.state_dim as i32,
            stream,
        );
        Ok(())
    }
}

/// Discretize continuous SSM parameters using zero-order hold
///
/// A_bar = exp(delta * A)
/// B_bar = delta * B
pub struct DiscretizeDelta;

impl DiscretizeDelta {
    /// Launch discretization kernel
    ///
    /// # Arguments
    /// * `A` - Continuous A [dim, state_dim]
    /// * `B` - Continuous B [batch, seq_len, state_dim]
    /// * `delta` - Time step [batch, seq_len, dim]
    /// * `A_bar` - Output discrete A [batch, seq_len, dim, state_dim]
    /// * `B_bar` - Output discrete B [batch, seq_len, dim, state_dim]
    /// * `stream` - CUDA stream
    ///
    /// # Safety
    /// All pointers must be valid device pointers.
    pub unsafe fn forward(
        _config: &MambaConfig,
        A: *const f32,
        B: *const f32,
        delta: *const f32,
        A_bar: *mut f32,
        B_bar: *mut f32,
        batch_size: i32,
        seq_len: i32,
        dim: i32,
        state_dim: i32,
        stream: CudaStreamT,
    ) -> CudaResult<()> {
        launch_discretize_delta(
            A, B, delta, A_bar, B_bar, batch_size, seq_len, dim, state_dim, stream,
        );
        Ok(())
    }
}

// FFI declarations
extern "C" {
    fn launch_selective_scan_fp32(
        x: *const f32,
        delta: *const f32,
        A: *const f32,
        B: *const f32,
        C: *const f32,
        D: *const f32,
        y: *mut f32,
        batch_size: i32,
        seq_len: i32,
        dim: i32,
        state_dim: i32,
        stream: CudaStreamT,
    );

    fn launch_selective_scan_fp16(
        x: *const libc::c_void,
        delta: *const libc::c_void,
        A: *const libc::c_void,
        B: *const libc::c_void,
        C: *const libc::c_void,
        D: *const libc::c_void,
        y: *mut libc::c_void,
        batch_size: i32,
        seq_len: i32,
        dim: i32,
        state_dim: i32,
        stream: CudaStreamT,
    );

    fn launch_discretize_delta(
        A: *const f32,
        B: *const f32,
        delta: *const f32,
        A_bar: *mut f32,
        B_bar: *mut f32,
        batch_size: i32,
        seq_len: i32,
        dim: i32,
        state_dim: i32,
        stream: CudaStreamT,
    );
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mamba_config_default() {
        let config = MambaConfig::default();
        assert_eq!(config.dim, 768);
        assert_eq!(config.state_dim, 16);
        assert!(!config.use_fp16);
    }

    #[test]
    fn test_selective_scan_creation() {
        let config = MambaConfig {
            dim: 512,
            state_dim: 16,
            seq_len: 1024,
            batch_size: 2,
            use_fp16: false,
        };
        let scan = SelectiveScan::new(config);
        assert_eq!(scan.config.dim, 512);
    }
}
