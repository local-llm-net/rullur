//! Mamba State-Space Model (SSM) CPU Implementation
//!
//! Reference implementation of selective scan for CPU backends.
//!
//! # Algorithm
//!
//! For each (batch, dim) pair:
//!   h = 0
//!   for each token t:
//!     A_bar = exp(delta_t * A)
//!     h = A_bar * h + B_t * x_t
//!     y_t = C_t * h + D * x_t

use rullur_core::{Result, RullurError};

/// Mamba SSM configuration
#[derive(Debug, Clone, Copy)]
pub struct MambaConfig {
    /// Model dimension
    pub dim: usize,
    /// State dimension (typically 16)
    pub state_dim: usize,
    /// Sequence length
    pub seq_len: usize,
    /// Batch size
    pub batch_size: usize,
}

impl Default for MambaConfig {
    fn default() -> Self {
        Self {
            dim: 768,
            state_dim: 16,
            seq_len: 2048,
            batch_size: 1,
        }
    }
}

/// Selective scan forward pass (CPU reference)
///
/// # Arguments
/// * `x` - Input [batch, seq_len, dim]
/// * `delta` - Time step [batch, seq_len, dim]
/// * `A` - SSM parameter [dim, state_dim]
/// * `B` - SSM input [batch, seq_len, state_dim]
/// * `C` - SSM output [batch, seq_len, state_dim]
/// * `D` - Skip connection [dim] (optional, pass empty for no skip)
/// * `y` - Output [batch, seq_len, dim]
pub fn selective_scan(
    config: &MambaConfig,
    x: &[f32],
    delta: &[f32],
    A: &[f32],
    B: &[f32],
    C: &[f32],
    D: &[f32],
    y: &mut [f32],
) -> Result<()> {
    let MambaConfig {
        batch_size,
        seq_len,
        dim,
        state_dim,
    } = *config;

    // Validate sizes
    let expected_x = batch_size * seq_len * dim;
    if x.len() != expected_x {
        return Err(RullurError::InvalidRequest(format!(
            "x size mismatch: expected {}, got {}",
            expected_x,
            x.len()
        )));
    }
    if delta.len() != expected_x {
        return Err(RullurError::InvalidRequest(format!(
            "delta size mismatch: expected {}, got {}",
            expected_x,
            delta.len()
        )));
    }
    if A.len() != dim * state_dim {
        return Err(RullurError::InvalidRequest(format!(
            "A size mismatch: expected {}, got {}",
            dim * state_dim,
            A.len()
        )));
    }
    let expected_b = batch_size * seq_len * state_dim;
    if B.len() != expected_b {
        return Err(RullurError::InvalidRequest(format!(
            "B size mismatch: expected {}, got {}",
            expected_b,
            B.len()
        )));
    }
    if C.len() != expected_b {
        return Err(RullurError::InvalidRequest(format!(
            "C size mismatch: expected {}, got {}",
            expected_b,
            C.len()
        )));
    }
    let has_d = !D.is_empty();
    if has_d && D.len() != dim {
        return Err(RullurError::InvalidRequest(format!(
            "D size mismatch: expected {}, got {}",
            dim,
            D.len()
        )));
    }

    // Selective scan per (batch, dim)
    for b in 0..batch_size {
        for d in 0..dim {
            let mut h = vec![0.0f32; state_dim];

            for l in 0..seq_len {
                let x_idx = (b * seq_len + l) * dim + d;
                let x_val = x[x_idx];
                let delta_val = delta[x_idx];

                let mut sum = 0.0f32;
                for n in 0..state_dim {
                    let A_val = A[d * state_dim + n];
                    let B_val = B[(b * seq_len + l) * state_dim + n];
                    let C_val = C[(b * seq_len + l) * state_dim + n];

                    let A_bar = (delta_val * A_val).exp();
                    h[n] = A_bar * h[n] + B_val * x_val;
                    sum += C_val * h[n];
                }

                if has_d {
                    sum += D[d] * x_val;
                }

                y[x_idx] = sum;
            }
        }
    }

    Ok(())
}

/// Discretize continuous SSM parameters
///
/// A_bar = exp(delta * A)
/// B_bar = delta * B
pub fn discretize_delta(
    config: &MambaConfig,
    A: &[f32],
    B: &[f32],
    delta: &[f32],
    A_bar: &mut [f32],
    B_bar: &mut [f32],
) -> Result<()> {
    let MambaConfig {
        batch_size,
        seq_len,
        dim,
        state_dim,
    } = *config;

    if A.len() != dim * state_dim {
        return Err(RullurError::InvalidRequest(format!(
            "A size mismatch: expected {}, got {}",
            dim * state_dim,
            A.len()
        )));
    }
    let expected_b = batch_size * seq_len * state_dim;
    if B.len() != expected_b {
        return Err(RullurError::InvalidRequest(format!(
            "B size mismatch: expected {}, got {}",
            expected_b,
            B.len()
        )));
    }
    if delta.len() != batch_size * seq_len * dim {
        return Err(RullurError::InvalidRequest(format!(
            "delta size mismatch: expected {}, got {}",
            batch_size * seq_len * dim,
            delta.len()
        )));
    }

    for b in 0..batch_size {
        for l in 0..seq_len {
            for d in 0..dim {
                let delta_val = delta[(b * seq_len + l) * dim + d];
                for n in 0..state_dim {
                    let A_val = A[d * state_dim + n];
                    let B_val = B[(b * seq_len + l) * state_dim + n];

                    let out_idx = ((b * seq_len + l) * dim + d) * state_dim + n;
                    A_bar[out_idx] = (delta_val * A_val).exp();
                    B_bar[out_idx] = delta_val * B_val;
                }
            }
        }
    }

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_selective_scan_basic() {
        let config = MambaConfig {
            batch_size: 1,
            seq_len: 4,
            dim: 2,
            state_dim: 2,
        };

        let x = vec![1.0f32; 1 * 4 * 2];
        let delta = vec![0.1f32; 1 * 4 * 2];
        let A = vec![-0.5f32; 2 * 2];
        let B = vec![0.2f32; 1 * 4 * 2];
        let C = vec![0.3f32; 1 * 4 * 2];
        let D = vec![0.0f32; 2];
        let mut y = vec![0.0f32; 1 * 4 * 2];

        selective_scan(&config, &x, &delta, &A, &B, &C, &D, &mut y,
        )
        .unwrap();

        // y should not be all zeros
        assert!(y.iter().any(|&v| v != 0.0));
    }

    #[test]
    fn test_selective_scan_with_skip() {
        let config = MambaConfig {
            batch_size: 1,
            seq_len: 2,
            dim: 2,
            state_dim: 2,
        };

        let x = vec![1.0f32; 4];
        let delta = vec![0.1f32; 4];
        let A = vec![-0.5f32; 4];
        let B = vec![0.2f32; 4];
        let C = vec![0.3f32; 4];
        let D = vec![1.0f32; 2]; // Skip connection
        let mut y = vec![0.0f32; 4];

        selective_scan(&config, &x, &delta, &A, &B, &C, &D, &mut y,
        )
        .unwrap();

        // With D=1, y should include x directly
        assert!(y.iter().any(|&v| v > 1.0));
    }

    #[test]
    fn test_discretize_delta() {
        let config = MambaConfig {
            batch_size: 1,
            seq_len: 2,
            dim: 2,
            state_dim: 2,
        };

        let A = vec![-0.5f32; 4];
        let B = vec![0.2f32; 4];
        let delta = vec![0.1f32; 4];
        let mut A_bar = vec![0.0f32; 1 * 2 * 2 * 2];
        let mut B_bar = vec![0.0f32; 1 * 2 * 2 * 2];

        discretize_delta(&config, &A, &B, &delta, &mut A_bar, &mut B_bar,
        )
        .unwrap();

        // A_bar should be exp(delta * A) = exp(0.1 * -0.5) = exp(-0.05) ≈ 0.951
        assert!((A_bar[0] - 0.951).abs() < 0.01);
        // B_bar should be delta * B = 0.1 * 0.2 = 0.02
        assert!((B_bar[0] - 0.02).abs() < 0.001);
    }

    #[test]
    fn test_selective_scan_size_mismatch() {
        let config = MambaConfig {
            batch_size: 1,
            seq_len: 2,
            dim: 2,
            state_dim: 2,
        };

        let x = vec![1.0f32; 3]; // Wrong size
        let delta = vec![0.1f32; 4];
        let A = vec![-0.5f32; 4];
        let B = vec![0.2f32; 4];
        let C = vec![0.3f32; 4];
        let D = vec![];
        let mut y = vec![0.0f32; 4];

        assert!(
            selective_scan(&config, &x, &delta, &A, &B, &C, &D, &mut y,
            )
            .is_err()
        );
    }
}
