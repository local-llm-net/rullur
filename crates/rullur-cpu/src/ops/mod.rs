//! CPU implementations of micro-operations.
//!
//! Organized by op family. The crate-level `use rullur_cpu::ops::*` API is unchanged:
//! every function is re-exported from its sub-module here.

pub mod activation;
pub mod attention;
pub mod binary;
pub mod embedding;
pub mod gemm;
pub mod misc;
pub mod norm;
pub mod pooling;
pub mod rope;
pub mod shape;

pub use activation::{gelu_f32, relu_f32, silu_f32, swiglu_f32};
pub use attention::{alibi_bias_f32, apply_alibi_f32, gqa_f32, mha_f32};
pub use binary::elementwise_binary_f32;
pub use embedding::{embedding_lookup_f32, embedding_lookup_u32};
pub use gemm::{fused_gate_up_split_f32, fused_qkv_split_f32, gemm_f32};
pub use misc::matryoshka_slice_f32;
pub use norm::{
    l2_normalize_f32, layer_norm_affine_f32, layer_norm_f32, rms_norm_f32, rms_norm_weighted_f32,
};
pub use pooling::{cls_pooling_f32, last_token_pooling_f32, mean_pooling_f32};
pub use rope::{partial_rope_f32, rope_f32};
pub use shape::{bias_add_f32, concat_f32, im2col_f32, reshape_f32, split_f32, transpose_f32};

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array2;

    #[test]
    fn test_gemm_identity() {
        // Test C = A @ I
        let a = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Array2::eye(3); // Identity matrix
        let mut c = Array2::zeros((2, 3));

        gemm_f32(a.view(), b.view(), c.view_mut(), 1.0, 0.0, false, false).unwrap();

        // C should equal A
        for i in 0..a.nrows() {
            for j in 0..a.ncols() {
                assert!((c[[i, j]] - a[[i, j]]).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn test_gemm_simple() {
        // Test simple 2x2 matrix multiplication
        let a = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap();
        let mut c = Array2::zeros((2, 2));

        gemm_f32(a.view(), b.view(), c.view_mut(), 1.0, 0.0, false, false).unwrap();

        // Expected: [[19, 22], [43, 50]]
        assert!((c[[0, 0]] - 19.0).abs() < 1e-5);
        assert!((c[[0, 1]] - 22.0).abs() < 1e-5);
        assert!((c[[1, 0]] - 43.0).abs() < 1e-5);
        assert!((c[[1, 1]] - 50.0).abs() < 1e-5);
    }

    #[test]
    fn test_rms_norm() {
        let x =
            Array2::from_shape_vec((2, 4), vec![1.0, 2.0, 3.0, 4.0, 2.0, 4.0, 6.0, 8.0]).unwrap();

        let output = rms_norm_f32(x.view(), 1e-5);

        // Check that RMS is approximately 1
        for row in output.outer_iter() {
            let rms_squared: f32 = row.iter().map(|&v| v * v).sum::<f32>() / row.len() as f32;
            assert!((rms_squared.sqrt() - 1.0).abs() < 1e-3);
        }
    }

    #[test]
    fn test_swiglu() {
        let gate = Array2::from_shape_vec((2, 2), vec![0.0, 1.0, -1.0, 2.0]).unwrap();
        let up = Array2::ones((2, 2));

        let output = swiglu_f32(gate.view(), up.view());

        // Check shapes match
        assert_eq!(output.dim(), gate.dim());

        // Check values are reasonable (between 0 and up values)
        for &val in output.iter() {
            assert!(val >= -1.0 && val <= 3.0);
        }
    }

    #[test]
    fn test_mha_shape() {
        let seq_len = 4;
        let num_heads = 2;
        let head_dim = 8;
        let hidden = num_heads * head_dim;

        // Q, K, V all [seq_len, hidden] (all heads concatenated)
        let q = Array2::ones((seq_len, hidden));
        let k = Array2::ones((seq_len, hidden));
        let v = Array2::ones((seq_len, hidden));

        let output = mha_f32(q.view(), k.view(), v.view(), num_heads, head_dim, false);

        assert_eq!(output.dim(), (seq_len, hidden));
    }

    #[test]
    fn test_gqa_shape() {
        let seq_len = 4;
        let num_q_heads = 4;
        let num_kv_heads = 2;
        let head_dim = 8;
        let q_dim = num_q_heads * head_dim;
        let kv_dim = num_kv_heads * head_dim;

        let q = Array2::ones((seq_len, q_dim));
        let k = Array2::ones((seq_len, kv_dim));
        let v = Array2::ones((seq_len, kv_dim));

        let output = gqa_f32(
            q.view(),
            k.view(),
            v.view(),
            num_q_heads,
            num_kv_heads,
            head_dim,
            true,
        );

        assert_eq!(output.dim(), (seq_len, q_dim));
    }

    #[test]
    fn test_elementwise_add() {
        use rullur_micro_ops::BinaryOp;

        let a = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = Array2::from_shape_vec((2, 2), vec![5.0, 6.0, 7.0, 8.0]).unwrap();

        let result = elementwise_binary_f32(a.view(), b.view(), BinaryOp::Add).unwrap();

        // Expected: [[6, 8], [10, 12]]
        assert_eq!(result[[0, 0]], 6.0);
        assert_eq!(result[[0, 1]], 8.0);
        assert_eq!(result[[1, 0]], 10.0);
        assert_eq!(result[[1, 1]], 12.0);
    }

    #[test]
    fn test_elementwise_mul() {
        use rullur_micro_ops::BinaryOp;

        let a = Array2::from_shape_vec((2, 2), vec![2.0, 3.0, 4.0, 5.0]).unwrap();
        let b = Array2::from_shape_vec((2, 2), vec![2.0, 2.0, 2.0, 2.0]).unwrap();

        let result = elementwise_binary_f32(a.view(), b.view(), BinaryOp::Mul).unwrap();

        // Expected: [[4, 6], [8, 10]]
        assert_eq!(result[[0, 0]], 4.0);
        assert_eq!(result[[0, 1]], 6.0);
        assert_eq!(result[[1, 0]], 8.0);
        assert_eq!(result[[1, 1]], 10.0);
    }

    #[test]
    fn test_gelu() {
        let x = Array2::from_shape_vec((2, 2), vec![0.0, 1.0, -1.0, 2.0]).unwrap();
        let output = gelu_f32(x.view());

        // GELU(0) ≈ 0
        assert!(output[[0, 0]].abs() < 1e-5);
        // GELU(1) ≈ 0.841
        assert!((output[[0, 1]] - 0.841).abs() < 0.01);
        // GELU(-1) ≈ -0.159
        assert!((output[[1, 0]] - (-0.159)).abs() < 0.01);
    }

    #[test]
    fn test_relu() {
        let x = Array2::from_shape_vec((2, 2), vec![0.0, 1.0, -1.0, 2.0]).unwrap();
        let output = relu_f32(x.view());

        assert_eq!(output[[0, 0]], 0.0);
        assert_eq!(output[[0, 1]], 1.0);
        assert_eq!(output[[1, 0]], 0.0);
        assert_eq!(output[[1, 1]], 2.0);
    }

    #[test]
    fn test_silu() {
        let x = Array2::from_shape_vec((2, 2), vec![0.0, 1.0, -1.0, 2.0]).unwrap();
        let output = silu_f32(x.view());

        // SiLU(0) = 0 * sigmoid(0) = 0 * 0.5 = 0
        assert!(output[[0, 0]].abs() < 1e-5);
        // SiLU(1) = 1 * sigmoid(1) ≈ 0.731
        assert!((output[[0, 1]] - 0.731).abs() < 0.01);
    }

    #[test]
    fn test_bias_add() {
        let input = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let bias = Array2::from_shape_vec((1, 3), vec![0.1, 0.2, 0.3]).unwrap();

        let output = bias_add_f32(input.view(), bias.view()).unwrap();

        assert!((output[[0, 0]] - 1.1).abs() < 1e-5);
        assert!((output[[0, 1]] - 2.2).abs() < 1e-5);
        assert!((output[[1, 2]] - 6.3).abs() < 1e-5);
    }

    #[test]
    fn test_concat_axis1() {
        let a = Array2::from_shape_vec((2, 2), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let b = Array2::from_shape_vec((2, 3), vec![5.0, 6.0, 7.0, 8.0, 9.0, 10.0]).unwrap();

        let output = concat_f32(a.view(), b.view(), 1).unwrap();

        assert_eq!(output.dim(), (2, 5));
        assert_eq!(output[[0, 0]], 1.0);
        assert_eq!(output[[0, 2]], 5.0);
        assert_eq!(output[[1, 4]], 10.0);
    }

    #[test]
    fn test_concat_axis0() {
        let a = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();
        let b = Array2::from_shape_vec((1, 3), vec![7.0, 8.0, 9.0]).unwrap();

        let output = concat_f32(a.view(), b.view(), 0).unwrap();

        assert_eq!(output.dim(), (3, 3));
        assert_eq!(output[[2, 0]], 7.0);
    }

    #[test]
    fn test_reshape() {
        let input = Array2::from_shape_vec(
            (2, 6),
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
        )
        .unwrap();

        let output = reshape_f32(input.view(), 3, 4).unwrap();

        assert_eq!(output.dim(), (3, 4));
        assert_eq!(output[[0, 0]], 1.0);
        assert_eq!(output[[2, 3]], 12.0);
    }

    #[test]
    fn test_transpose() {
        let input = Array2::from_shape_vec((2, 3), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]).unwrap();

        let output = transpose_f32(input.view());

        assert_eq!(output.dim(), (3, 2));
        assert_eq!(output[[0, 0]], 1.0);
        assert_eq!(output[[0, 1]], 4.0);
        assert_eq!(output[[2, 0]], 3.0);
    }

    #[test]
    fn test_split_axis1() {
        let input = Array2::from_shape_vec(
            (2, 6),
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
        )
        .unwrap();

        let splits = split_f32(input.view(), 1, 3).unwrap();

        assert_eq!(splits.len(), 3);
        assert_eq!(splits[0].dim(), (2, 2));
        assert_eq!(splits[0][[0, 0]], 1.0);
        assert_eq!(splits[1][[0, 0]], 3.0);
        assert_eq!(splits[2][[1, 1]], 12.0);
    }

    #[test]
    fn test_mean_pooling() {
        // 2 batches, 3 tokens each, 4 hidden dims
        let input = Array2::from_shape_vec(
            (6, 4),
            vec![
                1.0, 2.0, 3.0, 4.0, // batch 0, token 0
                2.0, 4.0, 6.0, 8.0, // batch 0, token 1
                3.0, 6.0, 9.0, 12.0, // batch 0, token 2
                10.0, 20.0, 30.0, 40.0, // batch 1, token 0
                20.0, 40.0, 60.0, 80.0, // batch 1, token 1
                30.0, 60.0, 90.0, 120.0, // batch 1, token 2
            ],
        )
        .unwrap();

        let output = mean_pooling_f32(input.view(), 3, 4).unwrap();

        assert_eq!(output.dim(), (2, 4));
        // Batch 0: mean of [1,2,3], [2,4,6], [3,6,9], [4,8,12] = [2, 4, 6, 8]
        assert_eq!(output[[0, 0]], 2.0);
        assert_eq!(output[[0, 1]], 4.0);
    }

    #[test]
    fn test_cls_pooling() {
        // 2 batches, 3 tokens each, 4 hidden dims
        let input = Array2::from_shape_vec(
            (6, 4),
            vec![
                1.0, 2.0, 3.0, 4.0, // batch 0, token 0 (CLS)
                2.0, 4.0, 6.0, 8.0, // batch 0, token 1
                3.0, 6.0, 9.0, 12.0, // batch 0, token 2
                10.0, 20.0, 30.0, 40.0, // batch 1, token 0 (CLS)
                20.0, 40.0, 60.0, 80.0, // batch 1, token 1
                30.0, 60.0, 90.0, 120.0, // batch 1, token 2
            ],
        )
        .unwrap();

        let output = cls_pooling_f32(input.view(), 3, 4).unwrap();

        assert_eq!(output.dim(), (2, 4));
        // Should be first token of each batch
        assert_eq!(output[[0, 0]], 1.0);
        assert_eq!(output[[1, 0]], 10.0);
    }

    #[test]
    fn test_last_token_pooling() {
        // 2 batches, 3 tokens each, 4 hidden dims
        let input = Array2::from_shape_vec(
            (6, 4),
            vec![
                1.0, 2.0, 3.0, 4.0, // batch 0, token 0
                2.0, 4.0, 6.0, 8.0, // batch 0, token 1
                3.0, 6.0, 9.0, 12.0, // batch 0, token 2 (last)
                10.0, 20.0, 30.0, 40.0, // batch 1, token 0
                20.0, 40.0, 60.0, 80.0, // batch 1, token 1
                30.0, 60.0, 90.0, 120.0, // batch 1, token 2 (last)
            ],
        )
        .unwrap();

        let output = last_token_pooling_f32(input.view(), 3, 4).unwrap();

        assert_eq!(output.dim(), (2, 4));
        // Should be last token of each batch
        assert_eq!(output[[0, 0]], 3.0);
        assert_eq!(output[[1, 0]], 30.0);
    }

    #[test]
    fn test_l2_normalize() {
        let input = Array2::from_shape_vec(
            (2, 3),
            vec![
                3.0, 4.0, 0.0, // norm = 5
                1.0, 0.0, 0.0, // norm = 1
            ],
        )
        .unwrap();

        let output = l2_normalize_f32(input.view(), 1e-6);

        assert_eq!(output.dim(), (2, 3));
        // First row: [3/5, 4/5, 0] = [0.6, 0.8, 0]
        assert!((output[[0, 0]] - 0.6).abs() < 1e-5);
        assert!((output[[0, 1]] - 0.8).abs() < 1e-5);
        // Second row: [1, 0, 0]
        assert!((output[[1, 0]] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn test_matryoshka_slice() {
        let input = Array2::from_shape_vec(
            (2, 6),
            vec![
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0,
            ],
        )
        .unwrap();

        let output = matryoshka_slice_f32(input.view(), 4).unwrap();

        assert_eq!(output.dim(), (2, 4));
        assert_eq!(output[[0, 0]], 1.0);
        assert_eq!(output[[0, 3]], 4.0);
        assert_eq!(output[[1, 0]], 7.0);
    }

    #[test]
    fn test_partial_rope() {
        let num_heads = 2;
        let head_dim = 4;
        let q = Array2::from_shape_vec((4, 8), (0..32).map(|i| i as f32).collect()).unwrap();
        let k = Array2::from_shape_vec((4, 8), (0..32).map(|i| i as f32 + 0.5).collect()).unwrap();

        let (q_out, k_out) = partial_rope_f32(
            q.view(),
            k.view(),
            10000.0,
            8,
            0.25,
            num_heads,
            num_heads,
            head_dim,
            0,
        );

        assert_eq!(q_out.dim(), (4, 8));
        assert_eq!(k_out.dim(), (4, 8));
    }

    #[test]
    fn test_rope_head_aware() {
        let num_heads = 2;
        let num_kv_heads = 1;
        let head_dim = 4;
        let seq_len = 2;
        let q = Array2::zeros((seq_len, num_heads * head_dim));
        let k = Array2::zeros((seq_len, num_kv_heads * head_dim));

        let (q_out, k_out) = rope_f32(
            q.view(),
            k.view(),
            10000.0,
            head_dim,
            num_heads,
            num_kv_heads,
            head_dim,
            0,
        );

        assert_eq!(q_out.dim(), (seq_len, num_heads * head_dim));
        assert_eq!(k_out.dim(), (seq_len, num_kv_heads * head_dim));
    }

    #[test]
    fn test_rope_is_rotate_half_not_interleaved() {
        // Lock the HF rotate_half convention (Qwen2/LLaMA): element j pairs with
        // j+head_dim/2, NOT adjacent (2j,2j+1). Regression guard for D034 /
        // QWEN_FORWARD_NUMERICS.md. head_dim=4, pos=1, theta=10000, x=[1,2,3,4].
        let head_dim = 4;
        let q = Array2::from_shape_vec((1, head_dim), vec![1.0, 2.0, 3.0, 4.0]).unwrap();
        let k = q.clone();
        let (q_out, _) = rope_f32(q.view(), k.view(), 10000.0, head_dim, 1, 1, head_dim, 1);

        // rotate_half: half=2; pairs (0,2) and (1,3).
        // freq[0]=1, freq[1]=1/10000^(2/4)=0.01; pos=1.
        let (c0, s0) = (1.0f32.cos(), 1.0f32.sin());
        let (c1, s1) = (0.01f32.cos(), 0.01f32.sin());
        let expect = [
            1.0 * c0 - 3.0 * s0, // out[0] = x0*cos - x2*sin
            2.0 * c1 - 4.0 * s1, // out[1] = x1*cos - x3*sin
            3.0 * c0 + 1.0 * s0, // out[2] = x2*cos + x0*sin
            4.0 * c1 + 2.0 * s1, // out[3] = x3*cos + x1*sin
        ];
        for (i, e) in expect.iter().enumerate() {
            assert!(
                (q_out[[0, i]] - e).abs() < 1e-5,
                "rope[{i}] = {} expected {} (rotate_half) — kernel may have regressed to interleaved",
                q_out[[0, i]],
                e
            );
        }
    }

    #[test]
    fn test_fused_qkv_split() {
        // MHA: batch*seq = 2, q=k=v=4, so QKV cols = 12
        let qkv = Array2::from_shape_vec(
            (2, 12),
            vec![
                1.0, 2.0, 3.0, 4.0, // Q
                5.0, 6.0, 7.0, 8.0, // K
                9.0, 10.0, 11.0, 12.0, // V
                13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0, 22.0, 23.0, 24.0,
            ],
        )
        .unwrap();

        let (q, k, v) = fused_qkv_split_f32(qkv.view(), 4, 4, 4).unwrap();

        assert_eq!(q.dim(), (2, 4));
        assert_eq!(k.dim(), (2, 4));
        assert_eq!(v.dim(), (2, 4));
        assert_eq!(q[[0, 0]], 1.0);
        assert_eq!(k[[0, 0]], 5.0);
        assert_eq!(v[[0, 0]], 9.0);
    }

    #[test]
    fn test_fused_qkv_split_gqa() {
        // GQA (LLaMA-style): q_dim=4, k_dim=v_dim=2, fused=8.
        // Row layout matches the fused-weight row-stack (Q rows, K rows, V
        // rows) consumed by split_qkv_kernel_fp32.
        let qkv = Array2::from_shape_vec(
            (2, 8),
            vec![
                // row 0: Q[0..4], K[4..6], V[6..8]
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                // row 1
                9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
            ],
        )
        .unwrap();

        let (q, k, v) = fused_qkv_split_f32(qkv.view(), 4, 2, 2).unwrap();

        assert_eq!(q.dim(), (2, 4));
        assert_eq!(k.dim(), (2, 2));
        assert_eq!(v.dim(), (2, 2));
        assert_eq!(q[[0, 0]], 1.0);
        assert_eq!(q[[1, 3]], 12.0);
        assert_eq!(k[[0, 0]], 5.0);
        assert_eq!(k[[1, 1]], 14.0);
        assert_eq!(v[[0, 0]], 7.0);
        assert_eq!(v[[1, 1]], 16.0);
    }

    #[test]
    fn test_fused_gate_up_split() {
        // gate/up are equal-sized halves: intermediate=4, fused cols=8.
        // Column layout matches the fused-weight row-stack (gate rows then up
        // rows) consumed by split_gate_up_kernel_fp32: gate=cols[0..4],
        // up=cols[4..8].
        let gate_up = Array2::from_shape_vec(
            (2, 8),
            vec![
                // row 0: gate[0..4], up[4..8]
                1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0,
                // row 1
                9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0,
            ],
        )
        .unwrap();

        let (gate, up) = fused_gate_up_split_f32(gate_up.view(), 4).unwrap();

        assert_eq!(gate.dim(), (2, 4));
        assert_eq!(up.dim(), (2, 4));
        assert_eq!(gate[[0, 0]], 1.0);
        assert_eq!(gate[[0, 3]], 4.0);
        assert_eq!(gate[[1, 3]], 12.0);
        assert_eq!(up[[0, 0]], 5.0);
        assert_eq!(up[[0, 3]], 8.0);
        assert_eq!(up[[1, 0]], 13.0);
        assert_eq!(up[[1, 3]], 16.0);
    }

    #[test]
    fn test_fused_gate_up_split_dim_mismatch() {
        // Wrong col count (7 vs expected 2*4=8) must error, not silently slice.
        let bad = Array2::from_shape_vec((1, 7), vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]).unwrap();
        assert!(fused_gate_up_split_f32(bad.view(), 4).is_err());
    }
}
