//! Metal correctness tests against a CPU reference.
//!
//! These tests construct a small Metal context, run a kernel, and compare
//! the output against a hand-rolled CPU implementation. They gate on
//! `MetalContext::new()` succeeding — on CI hosts without a Metal-capable
//! GPU the tests skip with a printed reason rather than failing.

#![cfg(target_os = "macos")]

use rullur_metal::{AwqGemmMetal, MetalBuffer, MetalContext, RmsNormMetal};
use std::sync::Arc;

/// Try to bring up a Metal context with the embedded shader library loaded.
/// Returns `None` if the host has no Metal-capable GPU or the runtime
/// shader compiler isn't available (so tests are skippable on minimal CI).
fn try_context() -> Option<MetalContext> {
    let mut ctx = MetalContext::new().ok()?;
    ctx.load_default_library().ok()?;
    Some(ctx)
}

// CPU reference: RMSNorm with weight scale.
//
// For each row r: scale = sqrt(mean(input[r]^2) + eps); output[r,i] = input[r,i] * weight[i] / scale.
fn rmsnorm_cpu(input: &[f32], weight: &[f32], batch: usize, hidden: usize, eps: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; batch * hidden];
    for r in 0..batch {
        let mut sumsq = 0.0f64;
        for c in 0..hidden {
            let v = input[r * hidden + c] as f64;
            sumsq += v * v;
        }
        let rms = ((sumsq / hidden as f64) + eps as f64).sqrt();
        for c in 0..hidden {
            out[r * hidden + c] = (input[r * hidden + c] as f64 / rms * weight[c] as f64) as f32;
        }
    }
    out
}

#[test]
fn rmsnorm_metal_matches_cpu() {
    let ctx = match try_context() {
        Some(ctx) => ctx,
        None => {
            eprintln!("skipping: Metal context unavailable (no GPU or shader compiler missing)");
            return;
        }
    };

    let batch = 4;
    let hidden = 16;
    let eps = 1e-5;

    let input: Vec<f32> = (0..batch * hidden)
        .map(|i| (i as f32) * 0.1 - 1.0)
        .collect();
    let weight: Vec<f32> = (0..hidden).map(|i| 1.0 + (i as f32) * 0.05).collect();

    let device = ctx.device();
    let in_buf = MetalBuffer::from_slice(device.clone(), &input).unwrap();
    let w_buf = MetalBuffer::from_slice(device.clone(), &weight).unwrap();
    let mut out_buf =
        MetalBuffer::new(device, batch * hidden * std::mem::size_of::<f32>()).unwrap();

    let op = RmsNormMetal::new(&ctx, eps).expect("RmsNormMetal::new");
    op.forward(&ctx, &in_buf, &w_buf, &mut out_buf, batch, hidden)
        .expect("rmsnorm forward");

    let mut got_bytes = vec![0u8; batch * hidden * std::mem::size_of::<f32>()];
    out_buf.copy_to_host(&mut got_bytes).unwrap();
    let got: Vec<f32> = got_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let expected = rmsnorm_cpu(&input, &weight, batch, hidden, eps);
    for (g, e) in got.iter().zip(expected.iter()) {
        assert!(
            (*g - *e).abs() < 1e-4,
            "Metal RMSNorm diverged from CPU: got {} expected {}",
            g,
            e
        );
    }
}

// CPU reference for fused AWQ INT4 GEMM: matches the Metal kernel byte-for-byte.
// qweight layout: [N rows × K cols], packed two int4 nibbles per byte, low nibble first.
// scales layout:  [N × num_groups]
// zeros  layout:  [N × num_groups] (None for symmetric)
fn awq_gemm_cpu(
    input: &[f32],
    qweight: &[u8],
    scales: &[f32],
    zeros: Option<&[f32]>,
    m: usize,
    n: usize,
    k: usize,
    group_size: usize,
) -> Vec<f32> {
    let num_groups = k.div_ceil(group_size);
    let mut out = vec![0.0f32; m * n];
    for row in 0..m {
        for col in 0..n {
            let mut sum = 0.0f64;
            for kk in 0..k {
                let g = kk / group_size;
                let scale = scales[col * num_groups + g] as f64;
                let zero = zeros.map(|z| z[col * num_groups + g] as f64).unwrap_or(0.0);
                let idx = col * k + kk;
                let byte_idx = idx / 2;
                let shift = (idx % 2) * 4;
                let nibble = ((qweight[byte_idx] >> shift) & 0xF) as f64;
                let w = (nibble - zero) * scale;
                sum += input[row * k + kk] as f64 * w;
            }
            out[row * n + col] = sum as f32;
        }
    }
    out
}

#[test]
fn awq_gemm_metal_matches_cpu_asymmetric() {
    let ctx = match try_context() {
        Some(ctx) => ctx,
        None => {
            eprintln!("skipping: Metal context unavailable");
            return;
        }
    };

    let m = 2usize;
    let n = 4usize; // out_features
    let k = 8usize; // in_features
    let group_size = 4usize;
    let num_groups = k.div_ceil(group_size);

    let input: Vec<f32> = (0..m * k).map(|i| (i as f32) * 0.1).collect();
    // Pack int4 nibbles deterministically: nibble at (row=col, col=kk) is (col*k+kk) % 16.
    let total_vals = n * k;
    let mut qweight = vec![0u8; total_vals.div_ceil(2)];
    for idx in 0..total_vals {
        let nibble = (idx % 16) as u8;
        let byte_idx = idx / 2;
        let shift = (idx % 2) * 4;
        qweight[byte_idx] |= nibble << shift;
    }
    let scales: Vec<f32> = (0..n * num_groups)
        .map(|i| 0.1 + (i as f32) * 0.01)
        .collect();
    let zeros: Vec<f32> = (0..n * num_groups).map(|i| (i as f32) % 3.0).collect();

    let device = ctx.device();
    let input_buf = MetalBuffer::from_slice(device.clone(), &input).unwrap();
    let qw_buf = MetalBuffer::from_slice(device.clone(), &qweight).unwrap();
    let sc_buf = MetalBuffer::from_slice(device.clone(), &scales).unwrap();
    let zr_buf = MetalBuffer::from_slice(device.clone(), &zeros).unwrap();
    let mut out_buf = MetalBuffer::new(device, m * n * std::mem::size_of::<f32>()).unwrap();

    let op = AwqGemmMetal::new(&ctx, group_size).expect("AwqGemmMetal::new");
    op.forward(
        &ctx,
        &input_buf,
        &qw_buf,
        &sc_buf,
        Some(&zr_buf),
        &mut out_buf,
        m,
        n,
        k,
    )
    .expect("awq gemm forward");

    let mut got_bytes = vec![0u8; m * n * std::mem::size_of::<f32>()];
    out_buf.copy_to_host(&mut got_bytes).unwrap();
    let got: Vec<f32> = got_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let expected = awq_gemm_cpu(&input, &qweight, &scales, Some(&zeros), m, n, k, group_size);
    for (g, e) in got.iter().zip(expected.iter()) {
        assert!(
            (*g - *e).abs() < 1e-3,
            "Metal AWQ GEMM diverged from CPU reference: got {} expected {}",
            g,
            e
        );
    }
}

#[test]
fn awq_gemm_metal_matches_cpu_symmetric() {
    let ctx = match try_context() {
        Some(ctx) => ctx,
        None => {
            eprintln!("skipping: Metal context unavailable");
            return;
        }
    };

    let m = 1usize;
    let n = 4usize;
    let k = 4usize;
    let group_size = 4usize;
    let num_groups = k.div_ceil(group_size);

    let input = vec![1.0f32, 2.0, 3.0, 4.0];
    // Pack nibbles 0..16 cycling through n*k = 16 positions.
    let total_vals = n * k;
    let mut qweight = vec![0u8; total_vals.div_ceil(2)];
    for idx in 0..total_vals {
        let nibble = ((idx * 3 + 1) % 16) as u8;
        let byte_idx = idx / 2;
        let shift = (idx % 2) * 4;
        qweight[byte_idx] |= nibble << shift;
    }
    let scales: Vec<f32> = (0..n * num_groups)
        .map(|i| 0.5 + (i as f32) * 0.1)
        .collect();

    let device = ctx.device();
    let input_buf = MetalBuffer::from_slice(device.clone(), &input).unwrap();
    let qw_buf = MetalBuffer::from_slice(device.clone(), &qweight).unwrap();
    let sc_buf = MetalBuffer::from_slice(device.clone(), &scales).unwrap();
    let mut out_buf = MetalBuffer::new(device, m * n * std::mem::size_of::<f32>()).unwrap();

    let op = AwqGemmMetal::new(&ctx, group_size).expect("AwqGemmMetal::new");
    op.forward(
        &ctx,
        &input_buf,
        &qw_buf,
        &sc_buf,
        None,
        &mut out_buf,
        m,
        n,
        k,
    )
    .expect("awq gemm forward");

    let mut got_bytes = vec![0u8; m * n * std::mem::size_of::<f32>()];
    out_buf.copy_to_host(&mut got_bytes).unwrap();
    let got: Vec<f32> = got_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    let expected = awq_gemm_cpu(&input, &qweight, &scales, None, m, n, k, group_size);
    for (g, e) in got.iter().zip(expected.iter()) {
        assert!(
            (*g - *e).abs() < 1e-3,
            "Metal AWQ GEMM (symmetric) diverged from CPU: got {} expected {}",
            g,
            e
        );
    }
    // Keep Arc<MetalDevice> alive to silence unused warnings
    let _ = device;
}

#[allow(dead_code)]
fn _device_keepalive() -> Arc<rullur_metal::MetalDevice> {
    rullur_metal::MetalContext::new().unwrap().device()
}
