//! Multi-modal Support: Vision, Audio, and Cross-modal Processing
//!
//! Implements multi-modal LLM capabilities for:
//! - Vision-Language Models (VLMs): LLaVA, CLIP-style
//! - Audio-Language Models
//! - Multi-modal fusion
//!
//! Based on LLaVA, Flamingo, and similar architectures

use ndarray::{Array1, Array2, Array3, Array4, Axis};
use rullur_core::{Result, RullurError};

/// Modality type
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Modality {
    Text,
    Image,
    Audio,
    Video,
}

/// Multi-modal input
#[derive(Debug, Clone)]
pub enum MultiModalInput {
    /// Text tokens
    Text(Vec<u32>),

    /// Image tensor [channels, height, width]
    Image(Array3<f32>),

    /// Audio waveform [channels, samples]
    Audio(Array2<f32>),

    /// Video frames [frames, channels, height, width]
    Video(Array4<f32>),

    /// Combined inputs (e.g., image + text)
    Combined(Vec<MultiModalInput>),
}

/// Vision encoder configuration
#[derive(Debug, Clone)]
pub struct VisionEncoderConfig {
    /// Image size
    pub image_size: usize,

    /// Patch size
    pub patch_size: usize,

    /// Hidden dimension
    pub hidden_dim: usize,

    /// Number of layers
    pub num_layers: usize,

    /// Number of attention heads
    pub num_heads: usize,
}

impl Default for VisionEncoderConfig {
    fn default() -> Self {
        Self {
            image_size: 224,
            patch_size: 16,
            hidden_dim: 768,
            num_layers: 12,
            num_heads: 12,
        }
    }
}

/// Weights for a single ViT transformer layer
#[derive(Debug, Clone)]
pub struct ViTLayerWeights {
    /// Pre-attention layer norm weight [hidden_dim]
    pub norm1_weight: Array1<f32>,
    /// Pre-attention layer norm bias [hidden_dim]
    pub norm1_bias: Option<Array1<f32>>,

    /// Fused QKV projection weight [hidden_dim * 3, hidden_dim]
    pub qkv_weight: Array2<f32>,
    /// Fused QKV projection bias [hidden_dim * 3]
    pub qkv_bias: Option<Array1<f32>>,

    /// Output projection weight [hidden_dim, hidden_dim]
    pub o_weight: Array2<f32>,
    /// Output projection bias [hidden_dim]
    pub o_bias: Option<Array1<f32>>,

    /// Pre-MLP layer norm weight [hidden_dim]
    pub norm2_weight: Array1<f32>,
    /// Pre-MLP layer norm bias [hidden_dim]
    pub norm2_bias: Option<Array1<f32>>,

    /// MLP fc1 weight [hidden_dim * 4, hidden_dim] (standard ViT uses 4x expansion)
    pub mlp_fc1_weight: Array2<f32>,
    /// MLP fc1 bias [hidden_dim * 4]
    pub mlp_fc1_bias: Option<Array1<f32>>,

    /// MLP fc2 weight [hidden_dim, hidden_dim * 4]
    pub mlp_fc2_weight: Array2<f32>,
    /// MLP fc2 bias [hidden_dim]
    pub mlp_fc2_bias: Option<Array1<f32>>,
}

/// Vision encoder weights
#[derive(Debug, Clone)]
pub struct VisionEncoderWeights {
    /// Patch embedding weight [hidden_dim, channels * patch_size * patch_size]
    pub patch_embed: Array2<f32>,
    /// Patch embedding bias [hidden_dim]
    pub patch_embed_bias: Option<Array1<f32>>,
    /// Positional embeddings [num_patches, hidden_dim]
    pub pos_embed: Array2<f32>,
    /// Transformer layer weights
    pub layers: Vec<ViTLayerWeights>,
    /// Post-encoder layer norm weight [hidden_dim]
    pub post_norm_weight: Array1<f32>,
    /// Post-encoder layer norm bias [hidden_dim]
    pub post_norm_bias: Option<Array1<f32>>,
}

/// Vision encoder (CLIP-style ViT)
pub struct VisionEncoder {
    config: VisionEncoderConfig,
    weights: Option<VisionEncoderWeights>,
}

impl VisionEncoder {
    pub fn new(config: VisionEncoderConfig) -> Self {
        Self {
            config,
            weights: None,
        }
    }

    /// Load weights into the encoder
    pub fn load_weights(&mut self, weights: VisionEncoderWeights) -> Result<()> {
        let expected_patches = self.num_output_tokens();
        if weights.pos_embed.shape()[0] != expected_patches {
            return Err(RullurError::InvalidRequest(format!(
                "Pos embed patch count mismatch: expected {}, got {}",
                expected_patches,
                weights.pos_embed.shape()[0]
            )));
        }
        if weights.layers.len() != self.config.num_layers {
            return Err(RullurError::InvalidRequest(format!(
                "Layer count mismatch: expected {}, got {}",
                self.config.num_layers,
                weights.layers.len()
            )));
        }
        self.weights = Some(weights);
        Ok(())
    }

    /// Encode image to embeddings
    ///
    /// Returns: [num_patches, hidden_dim]
    pub fn encode(&self, image: &Array3<f32>) -> Result<Array2<f32>> {
        let weights = self
            .weights
            .as_ref()
            .ok_or_else(|| RullurError::Backend("VisionEncoder weights not loaded".to_string()))?;

        let (channels, height, width) = image.dim();

        if height != self.config.image_size || width != self.config.image_size {
            return Err(RullurError::InvalidRequest(format!(
                "Expected image size {}x{}, got {}x{}",
                self.config.image_size, self.config.image_size, height, width
            )));
        }

        let num_patches_per_side = self.config.image_size / self.config.patch_size;
        let num_patches = num_patches_per_side * num_patches_per_side;
        let patch_pixels = channels * self.config.patch_size * self.config.patch_size;

        // Extract patches and flatten: [num_patches, patch_pixels]
        let mut patches = Array2::zeros((num_patches, patch_pixels));
        let mut patch_idx = 0;
        for py in 0..num_patches_per_side {
            for px in 0..num_patches_per_side {
                let y0 = py * self.config.patch_size;
                let x0 = px * self.config.patch_size;
                let mut flat_idx = 0;
                for c in 0..channels {
                    for dy in 0..self.config.patch_size {
                        for dx in 0..self.config.patch_size {
                            patches[[patch_idx, flat_idx]] = image[[c, y0 + dy, x0 + dx]];
                            flat_idx += 1;
                        }
                    }
                }
                patch_idx += 1;
            }
        }

        // Patch embedding: [num_patches, patch_pixels] @ [patch_pixels, hidden_dim]^T
        let mut embeddings = patches.dot(&weights.patch_embed.t());
        if let Some(ref bias) = weights.patch_embed_bias {
            for mut row in embeddings.axis_iter_mut(Axis(0)) {
                row += bias;
            }
        }

        // Add positional embeddings
        embeddings += &weights.pos_embed;

        // Transformer blocks
        let head_dim = self.config.hidden_dim / self.config.num_heads;
        for layer_weights in &weights.layers {
            embeddings = Self::vit_block_forward(
                &embeddings,
                layer_weights,
                self.config.num_heads,
                head_dim,
            )?;
        }

        // Final layer norm
        for mut row in embeddings.axis_iter_mut(Axis(0)) {
            let mean = row.sum() / self.config.hidden_dim as f32;
            let var = row.iter().map(|&x| (x - mean).powi(2)).sum::<f32>()
                / self.config.hidden_dim as f32;
            let std = (var + 1e-6).sqrt();
            for (i, x) in row.iter_mut().enumerate() {
                *x = (*x - mean) / std * weights.post_norm_weight[i];
                if let Some(ref bias) = weights.post_norm_bias {
                    *x += bias[i];
                }
            }
        }

        Ok(embeddings)
    }

    fn vit_block_forward(
        x: &Array2<f32>,
        w: &ViTLayerWeights,
        num_heads: usize,
        head_dim: usize,
    ) -> Result<Array2<f32>> {
        let (seq_len, hidden_dim) = x.dim();

        // Layer norm 1
        let mut norm_x = Array2::zeros((seq_len, hidden_dim));
        for (i, mut row) in norm_x.axis_iter_mut(Axis(0)).enumerate() {
            let mean = x.row(i).sum() / hidden_dim as f32;
            let var = x.row(i).iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / hidden_dim as f32;
            let std = (var + 1e-6).sqrt();
            for j in 0..hidden_dim {
                row[j] = (x[[i, j]] - mean) / std * w.norm1_weight[j];
                if let Some(ref bias) = w.norm1_bias {
                    row[j] += bias[j];
                }
            }
        }

        // Self-attention
        let qkv = norm_x.dot(&w.qkv_weight.t());
        let qkv = if let Some(ref bias) = w.qkv_bias {
            let mut qkv = qkv;
            for mut row in qkv.axis_iter_mut(Axis(0)) {
                for j in 0..hidden_dim * 3 {
                    row[j] += bias[j];
                }
            }
            qkv
        } else {
            qkv
        };

        let mut attn_out = Array2::zeros((seq_len, hidden_dim));
        for b in 0..seq_len {
            let qkv_row = qkv.row(b);
            let mut head_outputs = Vec::with_capacity(num_heads);
            for h in 0..num_heads {
                let q_start = h * head_dim;
                let k_start = hidden_dim + h * head_dim;
                let v_start = hidden_dim * 2 + h * head_dim;

                // Compute attention scores for this head
                let mut scores = vec![0.0f32; seq_len];
                for t in 0..seq_len {
                    let mut score = 0.0;
                    for d in 0..head_dim {
                        score += qkv_row[q_start + d] * qkv[[t, k_start + d]];
                    }
                    scores[t] = score / (head_dim as f32).sqrt();
                }

                // Softmax
                let max_score = scores.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
                let exp_sum: f32 = scores.iter().map(|&s| (s - max_score).exp()).sum();

                // Weighted sum of values
                let mut head_out = vec![0.0f32; head_dim];
                for t in 0..seq_len {
                    let weight = (scores[t] - max_score).exp() / exp_sum;
                    for d in 0..head_dim {
                        head_out[d] += weight * qkv[[t, v_start + d]];
                    }
                }
                head_outputs.push(head_out);
            }

            // Concatenate heads
            for h in 0..num_heads {
                for d in 0..head_dim {
                    attn_out[[b, h * head_dim + d]] = head_outputs[h][d];
                }
            }
        }

        // Output projection
        let mut attn_out = attn_out.dot(&w.o_weight.t());
        if let Some(ref bias) = w.o_bias {
            for mut row in attn_out.axis_iter_mut(Axis(0)) {
                for j in 0..hidden_dim {
                    row[j] += bias[j];
                }
            }
        }

        // Residual connection
        let mut x = x.clone();
        x += &attn_out;

        // Layer norm 2
        let mut norm_x2 = Array2::zeros((seq_len, hidden_dim));
        for (i, mut row) in norm_x2.axis_iter_mut(Axis(0)).enumerate() {
            let mean = x.row(i).sum() / hidden_dim as f32;
            let var = x.row(i).iter().map(|&v| (v - mean).powi(2)).sum::<f32>() / hidden_dim as f32;
            let std = (var + 1e-6).sqrt();
            for j in 0..hidden_dim {
                row[j] = (x[[i, j]] - mean) / std * w.norm2_weight[j];
                if let Some(ref bias) = w.norm2_bias {
                    row[j] += bias[j];
                }
            }
        }

        // MLP: fc1 -> gelu -> fc2
        let mut mlp_out = norm_x2.dot(&w.mlp_fc1_weight.t());
        let mlp_out_cols = mlp_out.shape()[1];
        if let Some(ref bias) = w.mlp_fc1_bias {
            for mut row in mlp_out.axis_iter_mut(Axis(0)) {
                for j in 0..mlp_out_cols {
                    row[j] += bias[j];
                }
            }
        }

        // GELU activation
        for x in mlp_out.iter_mut() {
            *x = gelu(*x);
        }

        let mut mlp_out = mlp_out.dot(&w.mlp_fc2_weight.t());
        if let Some(ref bias) = w.mlp_fc2_bias {
            for mut row in mlp_out.axis_iter_mut(Axis(0)) {
                for j in 0..hidden_dim {
                    row[j] += bias[j];
                }
            }
        }

        // Residual connection
        x += &mlp_out;

        Ok(x)
    }

    /// Number of output tokens
    pub fn num_output_tokens(&self) -> usize {
        let num_patches_per_side = self.config.image_size / self.config.patch_size;
        num_patches_per_side * num_patches_per_side
    }
}

/// GELU activation: x * 0.5 * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x^3)))
fn gelu(x: f32) -> f32 {
    let c = 0.044715;
    let sqrt_2_over_pi = (2.0f32 / std::f32::consts::PI).sqrt();
    x * 0.5 * (1.0 + (sqrt_2_over_pi * (x + c * x.powi(3))).tanh())
}

/// Audio encoder configuration
#[derive(Debug, Clone)]
pub struct AudioEncoderConfig {
    /// Sample rate
    pub sample_rate: usize,

    /// Hidden dimension
    pub hidden_dim: usize,

    /// Number of layers
    pub num_layers: usize,
}

impl Default for AudioEncoderConfig {
    fn default() -> Self {
        Self {
            sample_rate: 16000,
            hidden_dim: 768,
            num_layers: 12,
        }
    }
}

/// Audio encoder weights
#[derive(Debug, Clone)]
pub struct AudioEncoderWeights {
    /// Conv1D weights for initial feature extraction [hidden_dim, kernel_size]
    pub conv_weight: Array2<f32>,
    /// Conv1D bias [hidden_dim]
    pub conv_bias: Option<Array1<f32>>,
    /// Positional embeddings [max_frames, hidden_dim]
    pub pos_embed: Array2<f32>,
    /// Transformer layer weights
    pub layers: Vec<ViTLayerWeights>,
    /// Final layer norm weight [hidden_dim]
    pub post_norm_weight: Array1<f32>,
    /// Final layer norm bias [hidden_dim]
    pub post_norm_bias: Option<Array1<f32>>,
}

/// Audio encoder (Whisper-style)
pub struct AudioEncoder {
    config: AudioEncoderConfig,
    weights: Option<AudioEncoderWeights>,
    frame_size: usize,
    kernel_size: usize,
}

impl AudioEncoder {
    pub fn new(config: AudioEncoderConfig) -> Self {
        let frame_size = 400; // 25ms at 16kHz
        let kernel_size = 3;
        Self {
            config,
            weights: None,
            frame_size,
            kernel_size,
        }
    }

    /// Load weights into the encoder
    pub fn load_weights(&mut self, weights: AudioEncoderWeights) -> Result<()> {
        if weights.layers.len() != self.config.num_layers {
            return Err(RullurError::InvalidRequest(format!(
                "Layer count mismatch: expected {}, got {}",
                self.config.num_layers,
                weights.layers.len()
            )));
        }
        self.weights = Some(weights);
        Ok(())
    }

    /// Encode audio to embeddings
    ///
    /// Returns: [num_frames, hidden_dim]
    pub fn encode(&self, audio: &Array2<f32>) -> Result<Array2<f32>> {
        let weights = self
            .weights
            .as_ref()
            .ok_or_else(|| RullurError::Backend("AudioEncoder weights not loaded".to_string()))?;

        let (_channels, samples) = audio.dim();
        let num_frames = samples / self.frame_size;

        // Average channels to mono if multi-channel
        let mono: Vec<f32> = if _channels > 1 {
            (0..samples)
                .map(|s| {
                    let sum: f32 = (0.._channels).map(|c| audio[[c, s]]).sum();
                    sum / _channels as f32
                })
                .collect()
        } else {
            audio.row(0).to_vec()
        };

        // Simple frame extraction: each frame is a window of samples
        // Then apply conv1d
        let frame_stride = self.frame_size / 2; // 50% overlap
        let effective_frames = if num_frames > 0 {
            ((samples - self.frame_size) / frame_stride + 1).max(1)
        } else {
            1
        };

        let mut frame_features = Array2::zeros((effective_frames, self.config.hidden_dim));
        for f in 0..effective_frames {
            let start = f * frame_stride;
            let end = (start + self.kernel_size).min(samples);
            let frame_len = end - start;
            if frame_len == 0 {
                continue;
            }

            // Simple average pooling + linear projection for each frame
            let frame_sum: f32 = mono[start..end].iter().sum();
            let frame_avg = frame_sum / frame_len as f32;

            for d in 0..self.config.hidden_dim {
                frame_features[[f, d]] = frame_avg * weights.conv_weight[[d, 0]];
                if let Some(ref bias) = weights.conv_bias {
                    frame_features[[f, d]] += bias[d];
                }
            }
        }

        // Add positional embeddings (truncate or pad to match)
        let pos_len = weights.pos_embed.shape()[0].min(effective_frames);
        for f in 0..pos_len {
            for d in 0..self.config.hidden_dim {
                frame_features[[f, d]] += weights.pos_embed[[f, d]];
            }
        }

        // Transformer blocks
        let head_dim = self.config.hidden_dim / 8; // Assume 8 heads for audio
        for layer_weights in &weights.layers {
            frame_features =
                VisionEncoder::vit_block_forward(&frame_features, layer_weights, 8, head_dim)?;
        }

        // Final layer norm
        for mut row in frame_features.axis_iter_mut(Axis(0)) {
            let mean = row.sum() / self.config.hidden_dim as f32;
            let var = row.iter().map(|&x| (x - mean).powi(2)).sum::<f32>()
                / self.config.hidden_dim as f32;
            let std = (var + 1e-6).sqrt();
            for (i, x) in row.iter_mut().enumerate() {
                *x = (*x - mean) / std * weights.post_norm_weight[i];
                if let Some(ref bias) = weights.post_norm_bias {
                    *x += bias[i];
                }
            }
        }

        Ok(frame_features)
    }
}

/// Multi-modal projector weights
#[derive(Debug, Clone)]
pub struct MultiModalProjectorWeights {
    /// First layer weight [output_dim, input_dim] or [hidden_dim, input_dim]
    pub weight1: Array2<f32>,
    /// First layer bias [output_dim] or [hidden_dim]
    pub bias1: Option<Array1<f32>>,
    /// Second layer weight [output_dim, hidden_dim] (MLP only)
    pub weight2: Option<Array2<f32>>,
    /// Second layer bias [output_dim] (MLP only)
    pub bias2: Option<Array1<f32>>,
}

/// Multi-modal projector
///
/// Projects encoded features from vision/audio to LLM embedding space
pub struct MultiModalProjector {
    /// Input dimension (from vision/audio encoder)
    pub input_dim: usize,

    /// Output dimension (LLM embedding space)
    pub output_dim: usize,

    /// Projection type
    pub projection_type: ProjectionType,

    weights: Option<MultiModalProjectorWeights>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProjectionType {
    /// Linear projection
    Linear,

    /// MLP with one hidden layer
    Mlp,

    /// Perceiver resampler (Flamingo-style)
    Resampler,
}

impl MultiModalProjector {
    pub fn new(input_dim: usize, output_dim: usize, projection_type: ProjectionType) -> Self {
        Self {
            input_dim,
            output_dim,
            projection_type,
            weights: None,
        }
    }

    /// Load projection weights
    pub fn load_weights(&mut self, weights: MultiModalProjectorWeights) -> Result<()> {
        if weights.weight1.shape()[1] != self.input_dim {
            return Err(RullurError::InvalidRequest(format!(
                "Projector weight1 input dim mismatch: expected {}, got {}",
                self.input_dim,
                weights.weight1.shape()[1]
            )));
        }
        match self.projection_type {
            ProjectionType::Linear => {
                if weights.weight1.shape()[0] != self.output_dim {
                    return Err(RullurError::InvalidRequest(format!(
                        "Linear projector weight1 output dim mismatch: expected {}, got {}",
                        self.output_dim,
                        weights.weight1.shape()[0]
                    )));
                }
            }
            ProjectionType::Mlp | ProjectionType::Resampler => {
                if let Some(ref w2) = weights.weight2 {
                    if w2.shape()[0] != self.output_dim {
                        return Err(RullurError::InvalidRequest(format!(
                            "MLP projector weight2 output dim mismatch: expected {}, got {}",
                            self.output_dim,
                            w2.shape()[0]
                        )));
                    }
                }
            }
        }
        self.weights = Some(weights);
        Ok(())
    }

    /// Project features to LLM embedding space
    ///
    /// Input: [num_tokens, input_dim]
    /// Output: [num_tokens, output_dim]
    pub fn project(&self, features: &Array2<f32>) -> Result<Array2<f32>> {
        let weights = self.weights.as_ref().ok_or_else(|| {
            RullurError::Backend("MultiModalProjector weights not loaded".to_string())
        })?;

        let (num_tokens, input_dim) = features.dim();

        if input_dim != self.input_dim {
            return Err(RullurError::InvalidRequest(format!(
                "Expected input dim {}, got {}",
                self.input_dim, input_dim
            )));
        }

        match self.projection_type {
            ProjectionType::Linear => {
                // Linear projection: features @ W^T + b
                let mut projected = features.dot(&weights.weight1.t());
                if let Some(ref bias) = weights.bias1 {
                    for mut row in projected.axis_iter_mut(Axis(0)) {
                        for j in 0..self.output_dim {
                            row[j] += bias[j];
                        }
                    }
                }
                Ok(projected)
            }

            ProjectionType::Mlp => {
                // MLP: linear1 -> gelu -> linear2
                let w2 = weights.weight2.as_ref().ok_or_else(|| {
                    RullurError::Backend("MLP projector requires weight2".to_string())
                })?;
                let b2 = weights.bias2.as_ref();

                let mut hidden = features.dot(&weights.weight1.t());
                let hidden_cols = hidden.shape()[1];
                if let Some(ref bias) = weights.bias1 {
                    for mut row in hidden.axis_iter_mut(Axis(0)) {
                        for j in 0..hidden_cols {
                            row[j] += bias[j];
                        }
                    }
                }

                // GELU
                for x in hidden.iter_mut() {
                    *x = gelu(*x);
                }

                let mut projected = hidden.dot(&w2.t());
                if let Some(ref bias) = b2 {
                    for mut row in projected.axis_iter_mut(Axis(0)) {
                        for j in 0..self.output_dim {
                            row[j] += bias[j];
                        }
                    }
                }
                Ok(projected)
            }

            ProjectionType::Resampler => {
                // Simplified Perceiver resampler: use MLP if weights provided,
                // otherwise just average-pool to fixed number of tokens
                if let Some(ref w2) = weights.weight2 {
                    let b2 = weights.bias2.as_ref();
                    let mut hidden = features.dot(&weights.weight1.t());
                    let hidden_cols2 = hidden.shape()[1];
                    if let Some(ref bias) = weights.bias1 {
                        for mut row in hidden.axis_iter_mut(Axis(0)) {
                            for j in 0..hidden_cols2 {
                                row[j] += bias[j];
                            }
                        }
                    }
                    for x in hidden.iter_mut() {
                        *x = gelu(*x);
                    }
                    let mut projected = hidden.dot(&w2.t());
                    if let Some(ref bias) = b2 {
                        for mut row in projected.axis_iter_mut(Axis(0)) {
                            for j in 0..self.output_dim {
                                row[j] += bias[j];
                            }
                        }
                    }
                    Ok(projected)
                } else {
                    // Fallback: just return linear projection
                    let mut projected = features.dot(&weights.weight1.t());
                    if let Some(ref bias) = weights.bias1 {
                        for mut row in projected.axis_iter_mut(Axis(0)) {
                            for j in 0..self.output_dim {
                                row[j] += bias[j];
                            }
                        }
                    }
                    Ok(projected)
                }
            }
        }
    }
}

/// Multi-modal LLM
pub struct MultiModalLLM {
    /// Vision encoder (optional)
    vision_encoder: Option<VisionEncoder>,

    /// Audio encoder (optional)
    audio_encoder: Option<AudioEncoder>,

    /// Vision projector
    vision_projector: Option<MultiModalProjector>,

    /// Audio projector
    audio_projector: Option<MultiModalProjector>,

    /// LLM embedding dimension
    llm_dim: usize,
}

impl MultiModalLLM {
    pub fn new(llm_dim: usize) -> Self {
        Self {
            vision_encoder: None,
            audio_encoder: None,
            vision_projector: None,
            audio_projector: None,
            llm_dim,
        }
    }

    /// Add vision capabilities
    pub fn with_vision(
        mut self,
        encoder_config: VisionEncoderConfig,
        projection_type: ProjectionType,
    ) -> Self {
        let encoder = VisionEncoder::new(encoder_config.clone());
        let projector =
            MultiModalProjector::new(encoder_config.hidden_dim, self.llm_dim, projection_type);

        self.vision_encoder = Some(encoder);
        self.vision_projector = Some(projector);
        self
    }

    /// Add audio capabilities
    pub fn with_audio(
        mut self,
        encoder_config: AudioEncoderConfig,
        projection_type: ProjectionType,
    ) -> Self {
        let encoder = AudioEncoder::new(encoder_config.clone());
        let projector =
            MultiModalProjector::new(encoder_config.hidden_dim, self.llm_dim, projection_type);

        self.audio_encoder = Some(encoder);
        self.audio_projector = Some(projector);
        self
    }

    /// Access vision encoder mutable reference
    pub fn vision_encoder_mut(&mut self) -> Option<&mut VisionEncoder> {
        self.vision_encoder.as_mut()
    }

    /// Access audio encoder mutable reference
    pub fn audio_encoder_mut(&mut self) -> Option<&mut AudioEncoder> {
        self.audio_encoder.as_mut()
    }

    /// Access vision projector mutable reference
    pub fn vision_projector_mut(&mut self) -> Option<&mut MultiModalProjector> {
        self.vision_projector.as_mut()
    }

    /// Access audio projector mutable reference
    pub fn audio_projector_mut(&mut self) -> Option<&mut MultiModalProjector> {
        self.audio_projector.as_mut()
    }

    /// Process multi-modal input
    ///
    /// Returns: Embeddings in LLM space [num_tokens, llm_dim]
    pub fn process_input(&self, input: &MultiModalInput) -> Result<Array2<f32>> {
        match input {
            MultiModalInput::Text(tokens) => {
                // Text tokens are already in LLM space (via embedding layer)
                let embeddings = Array2::zeros((tokens.len(), self.llm_dim));
                Ok(embeddings)
            }

            MultiModalInput::Image(image) => {
                let encoder = self.vision_encoder.as_ref().ok_or_else(|| {
                    RullurError::Backend("Vision encoder not configured".to_string())
                })?;

                let projector = self.vision_projector.as_ref().ok_or_else(|| {
                    RullurError::Backend("Vision projector not configured".to_string())
                })?;

                let features = encoder.encode(image)?;
                let embeddings = projector.project(&features)?;
                Ok(embeddings)
            }

            MultiModalInput::Audio(audio) => {
                let encoder = self.audio_encoder.as_ref().ok_or_else(|| {
                    RullurError::Backend("Audio encoder not configured".to_string())
                })?;

                let projector = self.audio_projector.as_ref().ok_or_else(|| {
                    RullurError::Backend("Audio projector not configured".to_string())
                })?;

                let features = encoder.encode(audio)?;
                let embeddings = projector.project(&features)?;
                Ok(embeddings)
            }

            MultiModalInput::Video(video) => {
                let (_frames, channels, height, width) = video.dim();

                // Process each frame as an image and average
                if let Some(ref encoder) = self.vision_encoder {
                    if let Some(ref projector) = self.vision_projector {
                        let mut all_features = Vec::new();
                        for f in 0.._frames {
                            let frame = video.slice_axis(Axis(0), ndarray::Slice::from(f..f + 1));
                            let frame_3d = frame
                                .into_shape((channels, height, width))
                                .map_err(|_| {
                                    RullurError::Backend(
                                        "Failed to reshape video frame".to_string(),
                                    )
                                })?
                                .to_owned();
                            let features = encoder.encode(&frame_3d)?;
                            let projected = projector.project(&features)?;
                            all_features.push(projected);
                        }

                        // Average across frames
                        if let Some(first) = all_features.first() {
                            let mut avg = first.clone();
                            for emb in &all_features[1..] {
                                avg += emb;
                            }
                            avg /= all_features.len() as f32;
                            Ok(avg)
                        } else {
                            Err(RullurError::Backend("Empty video".to_string()))
                        }
                    } else {
                        Err(RullurError::Backend(
                            "Vision projector not configured".to_string(),
                        ))
                    }
                } else {
                    Err(RullurError::Backend(
                        "Vision encoder not configured".to_string(),
                    ))
                }
            }

            MultiModalInput::Combined(inputs) => {
                if inputs.is_empty() {
                    return Err(RullurError::Backend("No inputs provided".to_string()));
                }

                let mut all_embeddings = Vec::new();
                for input in inputs {
                    let embeddings = self.process_input(input)?;
                    all_embeddings.push(embeddings);
                }

                // Concatenate along token dimension (axis 0)
                let total_tokens: usize = all_embeddings.iter().map(|e| e.shape()[0]).sum();
                let first = &all_embeddings[0];
                let mut combined = Array2::zeros((total_tokens, first.shape()[1]));

                let mut offset = 0;
                for emb in &all_embeddings {
                    let n = emb.shape()[0];
                    for i in 0..n {
                        for j in 0..emb.shape()[1] {
                            combined[[offset + i, j]] = emb[[i, j]];
                        }
                    }
                    offset += n;
                }

                Ok(combined)
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_vision_weights(config: &VisionEncoderConfig) -> VisionEncoderWeights {
        let num_patches = (config.image_size / config.patch_size).pow(2);
        let patch_pixels = 3 * config.patch_size * config.patch_size;

        let mut layers = Vec::new();
        for _ in 0..config.num_layers {
            layers.push(ViTLayerWeights {
                norm1_weight: Array1::ones(config.hidden_dim),
                norm1_bias: None,
                qkv_weight: Array2::zeros((config.hidden_dim * 3, config.hidden_dim)),
                qkv_bias: None,
                o_weight: Array2::zeros((config.hidden_dim, config.hidden_dim)),
                o_bias: None,
                norm2_weight: Array1::ones(config.hidden_dim),
                norm2_bias: None,
                mlp_fc1_weight: Array2::zeros((config.hidden_dim * 4, config.hidden_dim)),
                mlp_fc1_bias: None,
                mlp_fc2_weight: Array2::zeros((config.hidden_dim, config.hidden_dim * 4)),
                mlp_fc2_bias: None,
            });
        }

        VisionEncoderWeights {
            patch_embed: Array2::zeros((config.hidden_dim, patch_pixels)),
            patch_embed_bias: Some(Array1::zeros(config.hidden_dim)),
            pos_embed: Array2::zeros((num_patches, config.hidden_dim)),
            layers,
            post_norm_weight: Array1::ones(config.hidden_dim),
            post_norm_bias: None,
        }
    }

    #[test]
    fn test_vision_encoder_no_weights() {
        let config = VisionEncoderConfig::default();
        let encoder = VisionEncoder::new(config.clone());
        let image = Array3::zeros((3, 224, 224));
        assert!(encoder.encode(&image).is_err());
    }

    #[test]
    fn test_vision_encoder() {
        let config = VisionEncoderConfig::default();
        let mut encoder = VisionEncoder::new(config.clone());
        let weights = create_test_vision_weights(&config);
        encoder.load_weights(weights).unwrap();

        let image = Array3::zeros((3, config.image_size, config.image_size));
        let embeddings = encoder.encode(&image).unwrap();

        let num_patches_per_side = config.image_size / config.patch_size;
        let expected_patches = num_patches_per_side * num_patches_per_side;

        assert_eq!(embeddings.shape(), &[expected_patches, config.hidden_dim]);
    }

    #[test]
    fn test_vision_encoder_wrong_size() {
        let config = VisionEncoderConfig::default();
        let mut encoder = VisionEncoder::new(config.clone());
        let weights = create_test_vision_weights(&config);
        encoder.load_weights(weights).unwrap();

        let image = Array3::zeros((3, 100, 100));
        assert!(encoder.encode(&image).is_err());
    }

    #[test]
    fn test_projector_linear() {
        let mut projector = MultiModalProjector::new(4, 8, ProjectionType::Linear);
        let weights = MultiModalProjectorWeights {
            weight1: Array2::zeros((8, 4)),
            bias1: Some(Array1::zeros(8)),
            weight2: None,
            bias2: None,
        };
        projector.load_weights(weights).unwrap();

        let features = Array2::zeros((3, 4));
        let projected = projector.project(&features).unwrap();
        assert_eq!(projected.shape(), &[3, 8]);
    }

    #[test]
    fn test_projector_mlp() {
        let mut projector = MultiModalProjector::new(4, 8, ProjectionType::Mlp);
        let weights = MultiModalProjectorWeights {
            weight1: Array2::zeros((16, 4)),
            bias1: Some(Array1::zeros(16)),
            weight2: Some(Array2::zeros((8, 16))),
            bias2: Some(Array1::zeros(8)),
        };
        projector.load_weights(weights).unwrap();

        let features = Array2::zeros((3, 4));
        let projected = projector.project(&features).unwrap();
        assert_eq!(projected.shape(), &[3, 8]);
    }

    #[test]
    fn test_multimodal_llm_with_weights() {
        let mut llm = MultiModalLLM::new(4096)
            .with_vision(VisionEncoderConfig::default(), ProjectionType::Linear);

        let vision_config = VisionEncoderConfig::default();
        let vision_weights = create_test_vision_weights(&vision_config);
        llm.vision_encoder_mut()
            .unwrap()
            .load_weights(vision_weights)
            .unwrap();

        let projector_weights = MultiModalProjectorWeights {
            weight1: Array2::zeros((4096, vision_config.hidden_dim)),
            bias1: Some(Array1::zeros(4096)),
            weight2: None,
            bias2: None,
        };
        llm.vision_projector_mut()
            .unwrap()
            .load_weights(projector_weights)
            .unwrap();

        let image = Array3::zeros((3, 224, 224));
        let input = MultiModalInput::Image(image);
        let embeddings = llm.process_input(&input).unwrap();

        assert_eq!(embeddings.shape()[1], 4096);
    }

    #[test]
    fn test_combined_input() {
        let mut llm = MultiModalLLM::new(4096)
            .with_vision(VisionEncoderConfig::default(), ProjectionType::Linear);

        let vision_config = VisionEncoderConfig::default();
        let vision_weights = create_test_vision_weights(&vision_config);
        llm.vision_encoder_mut()
            .unwrap()
            .load_weights(vision_weights)
            .unwrap();

        let projector_weights = MultiModalProjectorWeights {
            weight1: Array2::zeros((4096, vision_config.hidden_dim)),
            bias1: Some(Array1::zeros(4096)),
            weight2: None,
            bias2: None,
        };
        llm.vision_projector_mut()
            .unwrap()
            .load_weights(projector_weights)
            .unwrap();

        let combined = MultiModalInput::Combined(vec![
            MultiModalInput::Text(vec![1, 2, 3]),
            MultiModalInput::Image(Array3::zeros((3, 224, 224))),
        ]);

        let embeddings = llm.process_input(&combined).unwrap();
        assert_eq!(embeddings.shape()[1], 4096);

        // Should have 3 text tokens + 196 image patches = 199 tokens
        let num_patches = (vision_config.image_size / vision_config.patch_size).pow(2);
        assert_eq!(embeddings.shape()[0], 3 + num_patches);
    }

    #[test]
    fn test_combined_input_empty() {
        let llm = MultiModalLLM::new(4096);
        let combined = MultiModalInput::Combined(vec![]);
        assert!(llm.process_input(&combined).is_err());
    }

    #[test]
    fn test_video_input() {
        let mut llm = MultiModalLLM::new(4096)
            .with_vision(VisionEncoderConfig::default(), ProjectionType::Linear);

        let vision_config = VisionEncoderConfig::default();
        let vision_weights = create_test_vision_weights(&vision_config);
        llm.vision_encoder_mut()
            .unwrap()
            .load_weights(vision_weights)
            .unwrap();

        let projector_weights = MultiModalProjectorWeights {
            weight1: Array2::zeros((4096, vision_config.hidden_dim)),
            bias1: Some(Array1::zeros(4096)),
            weight2: None,
            bias2: None,
        };
        llm.vision_projector_mut()
            .unwrap()
            .load_weights(projector_weights)
            .unwrap();

        let video = Array4::zeros((2, 3, 224, 224));
        let input = MultiModalInput::Video(video);
        let embeddings = llm.process_input(&input).unwrap();
        assert_eq!(embeddings.shape()[1], 4096);
    }
}
