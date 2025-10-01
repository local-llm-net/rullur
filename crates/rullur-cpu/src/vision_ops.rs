//! Vision Encoder Operations (CPU implementation)

use ndarray::{Array2, Array3, Array4, ArrayView3, ArrayView4, s};
use rullur_core::{Result, RullurError};

/// Patch Embedding: Convert image patches to embeddings
///
/// Divides image into non-overlapping patches and projects each to hidden_dim
///
/// # Arguments
/// * `image` - Input image [batch, channels, height, width]
/// * `patch_size` - Size of each patch (e.g., 16 for 16x16 patches)
/// * `hidden_dim` - Output embedding dimension
///
/// # Returns
/// Patch embeddings [batch, num_patches, hidden_dim]
pub fn patch_embed(
    image: ArrayView4<f32>,
    patch_size: usize,
    hidden_dim: usize,
) -> Result<Array3<f32>> {
    let (batch, channels, height, width) = image.dim();

    // Validate image dimensions
    if height % patch_size != 0 || width % patch_size != 0 {
        return Err(RullurError::InvalidRequest(format!(
            "Image size {}x{} not divisible by patch size {}",
            height, width, patch_size
        )));
    }

    let num_patches_h = height / patch_size;
    let num_patches_w = width / patch_size;
    let num_patches = num_patches_h * num_patches_w;

    // Flatten patch: channels * patch_size * patch_size
    let patch_dim = channels * patch_size * patch_size;

    // Output: [batch, num_patches, hidden_dim]
    let mut output = Array3::zeros((batch, num_patches, hidden_dim));

    // Projection weight (randomly initialized for now, should be loaded)
    // In real implementation, this would be a learned weight matrix
    let projection = Array2::from_shape_fn((patch_dim, hidden_dim), |(i, j)| {
        // Simple initialization for demo
        ((i + j) as f32 * 0.01).sin()
    });

    for b in 0..batch {
        for ph in 0..num_patches_h {
            for pw in 0..num_patches_w {
                let patch_idx = ph * num_patches_w + pw;

                // Extract patch
                let h_start = ph * patch_size;
                let w_start = pw * patch_size;

                let patch = image.slice(s![
                    b,
                    ..,
                    h_start..h_start + patch_size,
                    w_start..w_start + patch_size
                ]);

                // Flatten patch
                let mut patch_flat = Vec::with_capacity(patch_dim);
                for c in 0..channels {
                    for h in 0..patch_size {
                        for w in 0..patch_size {
                            patch_flat.push(patch[[c, h, w]]);
                        }
                    }
                }

                // Project to hidden_dim
                for d in 0..hidden_dim {
                    let mut sum = 0.0;
                    for i in 0..patch_dim {
                        sum += patch_flat[i] * projection[[i, d]];
                    }
                    output[[b, patch_idx, d]] = sum;
                }
            }
        }
    }

    Ok(output)
}

/// 2D Convolution (for CNNs/hybrid vision models)
///
/// # Arguments
/// * `input` - Input tensor [batch, in_channels, height, width]
/// * `weight` - Conv weights [out_channels, in_channels, kernel_size, kernel_size]
/// * `bias` - Optional bias [out_channels]
/// * `stride` - Stride
/// * `padding` - Padding
///
/// # Returns
/// Output tensor [batch, out_channels, out_height, out_width]
pub fn conv2d(
    input: ArrayView4<f32>,
    weight: ArrayView4<f32>,
    bias: Option<&[f32]>,
    stride: usize,
    padding: usize,
) -> Result<Array4<f32>> {
    let (batch, in_channels, h_in, w_in) = input.dim();
    let (out_channels, weight_in_channels, kernel_h, kernel_w) = weight.dim();

    if in_channels != weight_in_channels {
        return Err(RullurError::InvalidRequest(format!(
            "Input channels {} doesn't match weight channels {}",
            in_channels, weight_in_channels
        )));
    }

    if let Some(b) = bias {
        if b.len() != out_channels {
            return Err(RullurError::InvalidRequest(format!(
                "Bias length {} doesn't match out_channels {}",
                b.len(),
                out_channels
            )));
        }
    }

    // Calculate output dimensions
    let h_out = (h_in + 2 * padding - kernel_h) / stride + 1;
    let w_out = (w_in + 2 * padding - kernel_w) / stride + 1;

    let mut output = Array4::zeros((batch, out_channels, h_out, w_out));

    // Pad input if needed
    let padded_input = if padding > 0 {
        let mut padded = Array4::zeros((
            batch,
            in_channels,
            h_in + 2 * padding,
            w_in + 2 * padding,
        ));

        for b in 0..batch {
            for c in 0..in_channels {
                for h in 0..h_in {
                    for w in 0..w_in {
                        padded[[b, c, h + padding, w + padding]] = input[[b, c, h, w]];
                    }
                }
            }
        }
        padded
    } else {
        input.to_owned()
    };

    // Perform convolution
    for b in 0..batch {
        for oc in 0..out_channels {
            for oh in 0..h_out {
                for ow in 0..w_out {
                    let mut sum = 0.0;

                    // Convolve over input channels and kernel
                    for ic in 0..in_channels {
                        for kh in 0..kernel_h {
                            for kw in 0..kernel_w {
                                let h_idx = oh * stride + kh;
                                let w_idx = ow * stride + kw;
                                sum += padded_input[[b, ic, h_idx, w_idx]]
                                    * weight[[oc, ic, kh, kw]];
                            }
                        }
                    }

                    // Add bias if present
                    if let Some(b_arr) = bias {
                        sum += b_arr[oc];
                    }

                    output[[b, oc, oh, ow]] = sum;
                }
            }
        }
    }

    Ok(output)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ndarray::Array4;

    #[test]
    fn test_patch_embed_shape() {
        let batch = 2;
        let channels = 3;
        let image_size = 224;
        let patch_size = 16;
        let hidden_dim = 768;

        let image = Array4::zeros((batch, channels, image_size, image_size));

        let embeddings = patch_embed(image.view(), patch_size, hidden_dim).unwrap();

        let num_patches = (image_size / patch_size) * (image_size / patch_size);
        assert_eq!(embeddings.shape(), &[batch, num_patches, hidden_dim]);
    }

    #[test]
    fn test_patch_embed_divisibility() {
        let image = Array4::zeros((1, 3, 225, 225)); // Not divisible by 16
        let result = patch_embed(image.view(), 16, 768);

        assert!(result.is_err());
    }

    #[test]
    fn test_conv2d_shape() {
        let batch = 2;
        let in_channels = 3;
        let out_channels = 64;
        let h_in = 32;
        let w_in = 32;
        let kernel_size = 3;

        let input = Array4::zeros((batch, in_channels, h_in, w_in));
        let weight = Array4::zeros((out_channels, in_channels, kernel_size, kernel_size));

        let output = conv2d(input.view(), weight.view(), None, 1, 0).unwrap();

        let h_out = h_in - kernel_size + 1;
        let w_out = w_in - kernel_size + 1;

        assert_eq!(output.shape(), &[batch, out_channels, h_out, w_out]);
    }

    #[test]
    fn test_conv2d_with_padding() {
        let batch = 1;
        let in_channels = 1;
        let out_channels = 1;
        let h_in = 3;
        let w_in = 3;

        let input = Array4::from_shape_fn((batch, in_channels, h_in, w_in), |(_, _, h, w)| {
            (h * w_in + w) as f32
        });

        let weight = Array4::ones((out_channels, in_channels, 3, 3));

        let output = conv2d(input.view(), weight.view(), None, 1, 1).unwrap();

        // With padding=1, output should have same size as input
        assert_eq!(output.shape(), &[batch, out_channels, h_in, w_in]);
    }

    #[test]
    fn test_conv2d_with_stride() {
        let batch = 1;
        let in_channels = 1;
        let out_channels = 1;
        let h_in = 32;
        let w_in = 32;

        let input = Array4::zeros((batch, in_channels, h_in, w_in));
        let weight = Array4::zeros((out_channels, in_channels, 3, 3));

        let output = conv2d(input.view(), weight.view(), None, 2, 0).unwrap();

        // With stride=2, output should be roughly half the size
        let h_out = (h_in - 3) / 2 + 1;
        let w_out = (w_in - 3) / 2 + 1;

        assert_eq!(output.shape(), &[batch, out_channels, h_out, w_out]);
    }
}
