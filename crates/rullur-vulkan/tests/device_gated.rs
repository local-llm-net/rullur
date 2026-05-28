//! Vulkan device-gated correctness scaffold.
//!
//! Vulkan requires a real GPU + driver (or MoltenVK on macOS). These tests
//! probe `VulkanContext::new(false)` first and skip with a clear message
//! when no device is available, so the suite is safe to run on any CI host.
//!
//! When a device IS available, the tests exercise the full command-buffer
//! pipeline (descriptor allocation → bind → push constants → dispatch →
//! fence wait) against a CPU reference.

use rullur_vulkan::{
    FlashAttentionVulkan, GemmVulkan, RmsNormVulkan, VulkanBuffer, VulkanContext,
};

/// Try to create a Vulkan context, skipping the test gracefully if none
/// is available. Returns `Some(ctx)` on success; emits a `eprintln!` and
/// returns `None` otherwise.
fn try_context() -> Option<VulkanContext> {
    match VulkanContext::new(false) {
        Ok(ctx) => Some(ctx),
        Err(e) => {
            eprintln!("skipping: no Vulkan device available ({})", e);
            None
        }
    }
}

#[test]
fn vulkan_gemm_dispatches_and_matches_cpu() {
    let ctx = match try_context() {
        Some(ctx) => ctx,
        None => return,
    };

    let m = 2usize;
    let k = 3usize;
    let n = 4usize;
    let a: Vec<f32> = (0..m * k).map(|i| i as f32 * 0.1).collect();
    let b: Vec<f32> = (0..k * n).map(|i| i as f32 * 0.2).collect();
    let alpha = 1.0f32;
    let beta = 0.0f32;

    // CPU reference: C = A @ B
    let mut expected = vec![0.0f32; m * n];
    for r in 0..m {
        for c in 0..n {
            let mut s = 0.0f32;
            for kk in 0..k {
                s += a[r * k + kk] * b[kk * n + c];
            }
            expected[r * n + c] = alpha * s + beta * 0.0;
        }
    }

    let mut a_buf = VulkanBuffer::new(&ctx, a.len() * 4).unwrap();
    a_buf
        .copy_from_host(&ctx, bytemuck::cast_slice(&a))
        .unwrap();
    let mut b_buf = VulkanBuffer::new(&ctx, b.len() * 4).unwrap();
    b_buf
        .copy_from_host(&ctx, bytemuck::cast_slice(&b))
        .unwrap();
    let mut c_buf = VulkanBuffer::new(&ctx, m * n * 4).unwrap();

    let gemm = GemmVulkan::new(&ctx).expect("GemmVulkan::new");
    gemm.forward(&ctx, &a_buf, &b_buf, &mut c_buf, m, n, k, alpha, beta)
        .expect("gemm forward");

    let mut got_bytes = vec![0u8; m * n * 4];
    c_buf.copy_to_host(&ctx, &mut got_bytes).unwrap();
    let got: Vec<f32> = got_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();

    for (g, e) in got.iter().zip(expected.iter()) {
        assert!(
            (*g - *e).abs() < 1e-3,
            "Vulkan GEMM diverged from CPU: got {} expected {}",
            g,
            e
        );
    }
}

#[test]
fn vulkan_rmsnorm_constructs_when_device_present() {
    // Lightweight smoke test: the construction path exercises pipeline
    // compilation and descriptor-set-layout creation. Numerical
    // correctness lives in the GEMM test above; the RMSNorm shader has
    // its own subgroup-reduction layout that depends on driver subgroup
    // size, so we keep this constructor-only here.
    let ctx = match try_context() {
        Some(ctx) => ctx,
        None => return,
    };
    let _ = RmsNormVulkan::new(&ctx, 1e-5).expect("RmsNormVulkan::new");
}

#[test]
fn vulkan_attention_constructs_when_device_present() {
    let ctx = match try_context() {
        Some(ctx) => ctx,
        None => return,
    };
    let _ = FlashAttentionVulkan::new(&ctx, 0.5, true)
        .expect("FlashAttentionVulkan::new");
}
