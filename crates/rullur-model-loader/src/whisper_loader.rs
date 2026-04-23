//! Whisper weight loading utilities (stub)
//!
//! Whisper is an encoder-decoder model. Weight names follow HF convention:
//! - model.encoder.layers.{i}.self_attn.{q,k,v,out}_proj.weight
//! - model.encoder.layers.{i}.self_attn_layer_norm.weight
//! - model.encoder.layers.{i}.fc1.weight
//! - model.encoder.layers.{i}.fc2.weight
//! - model.encoder.layers.{i}.final_layer_norm.weight
//! - model.decoder.embed_tokens.weight
//! - model.decoder.layers.{i}.self_attn.{q,k,v,out}_proj.weight
//! - model.decoder.layers.{i}.self_attn_layer_norm.weight
//! - model.decoder.layers.{i}.encoder_attn.{q,k,v,out}_proj.weight
//! - model.decoder.layers.{i}.encoder_attn_layer_norm.weight
//! - model.decoder.layers.{i}.fc1.weight
//! - model.decoder.layers.{i}.fc2.weight
//! - model.decoder.layers.{i}.final_layer_norm.weight
//! - model.decoder.layer_norm.weight
//! - proj_out.weight

use crate::ModelWeights;

/// Get weight names for the full Whisper model
pub struct WhisperWeightNames {
    /// Encoder layer weight names
    pub encoder_layers: Vec<WhisperEncoderLayerWeightNames>,

    /// Decoder token embedding weight name
    pub decoder_embed_tokens: String,

    /// Decoder layer weight names
    pub decoder_layers: Vec<WhisperDecoderLayerWeightNames>,

    /// Decoder final layer norm weight name
    pub decoder_layer_norm: String,

    /// Output projection weight name
    pub proj_out: String,
}

/// Weight names for a single Whisper encoder layer
#[derive(Clone)]
pub struct WhisperEncoderLayerWeightNames {
    pub self_attn_q: String,
    pub self_attn_k: String,
    pub self_attn_v: String,
    pub self_attn_out: String,
    pub self_attn_layer_norm: String,
    pub fc1: String,
    pub fc2: String,
    pub final_layer_norm: String,
}

/// Weight names for a single Whisper decoder layer
#[derive(Clone)]
pub struct WhisperDecoderLayerWeightNames {
    pub self_attn_q: String,
    pub self_attn_k: String,
    pub self_attn_v: String,
    pub self_attn_out: String,
    pub self_attn_layer_norm: String,
    pub encoder_attn_q: String,
    pub encoder_attn_k: String,
    pub encoder_attn_v: String,
    pub encoder_attn_out: String,
    pub encoder_attn_layer_norm: String,
    pub fc1: String,
    pub fc2: String,
    pub final_layer_norm: String,
}

impl WhisperWeightNames {
    /// Create weight names for Whisper model
    pub fn new(encoder_layers: usize, decoder_layers: usize) -> Self {
        let mut enc_layers = Vec::with_capacity(encoder_layers);
        for layer_idx in 0..encoder_layers {
            enc_layers.push(WhisperEncoderLayerWeightNames {
                self_attn_q: format!(
                    "model.encoder.layers.{}.self_attn.q_proj.weight",
                    layer_idx
                ),
                self_attn_k: format!(
                    "model.encoder.layers.{}.self_attn.k_proj.weight",
                    layer_idx
                ),
                self_attn_v: format!(
                    "model.encoder.layers.{}.self_attn.v_proj.weight",
                    layer_idx
                ),
                self_attn_out: format!(
                    "model.encoder.layers.{}.self_attn.out_proj.weight",
                    layer_idx
                ),
                self_attn_layer_norm: format!(
                    "model.encoder.layers.{}.self_attn_layer_norm.weight",
                    layer_idx
                ),
                fc1: format!("model.encoder.layers.{}.fc1.weight", layer_idx),
                fc2: format!("model.encoder.layers.{}.fc2.weight", layer_idx),
                final_layer_norm: format!(
                    "model.encoder.layers.{}.final_layer_norm.weight",
                    layer_idx
                ),
            });
        }

        let mut dec_layers = Vec::with_capacity(decoder_layers);
        for layer_idx in 0..decoder_layers {
            dec_layers.push(WhisperDecoderLayerWeightNames {
                self_attn_q: format!(
                    "model.decoder.layers.{}.self_attn.q_proj.weight",
                    layer_idx
                ),
                self_attn_k: format!(
                    "model.decoder.layers.{}.self_attn.k_proj.weight",
                    layer_idx
                ),
                self_attn_v: format!(
                    "model.decoder.layers.{}.self_attn.v_proj.weight",
                    layer_idx
                ),
                self_attn_out: format!(
                    "model.decoder.layers.{}.self_attn.out_proj.weight",
                    layer_idx
                ),
                self_attn_layer_norm: format!(
                    "model.decoder.layers.{}.self_attn_layer_norm.weight",
                    layer_idx
                ),
                encoder_attn_q: format!(
                    "model.decoder.layers.{}.encoder_attn.q_proj.weight",
                    layer_idx
                ),
                encoder_attn_k: format!(
                    "model.decoder.layers.{}.encoder_attn.k_proj.weight",
                    layer_idx
                ),
                encoder_attn_v: format!(
                    "model.decoder.layers.{}.encoder_attn.v_proj.weight",
                    layer_idx
                ),
                encoder_attn_out: format!(
                    "model.decoder.layers.{}.encoder_attn.out_proj.weight",
                    layer_idx
                ),
                encoder_attn_layer_norm: format!(
                    "model.decoder.layers.{}.encoder_attn_layer_norm.weight",
                    layer_idx
                ),
                fc1: format!("model.decoder.layers.{}.fc1.weight", layer_idx),
                fc2: format!("model.decoder.layers.{}.fc2.weight", layer_idx),
                final_layer_norm: format!(
                    "model.decoder.layers.{}.final_layer_norm.weight",
                    layer_idx
                ),
            });
        }

        Self {
            encoder_layers: enc_layers,
            decoder_embed_tokens: "model.decoder.embed_tokens.weight".to_string(),
            decoder_layers: dec_layers,
            decoder_layer_norm: "model.decoder.layer_norm.weight".to_string(),
            proj_out: "proj_out.weight".to_string(),
        }
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        // Encoder layers
        for layer in &self.encoder_layers {
            names.push(layer.self_attn_q.as_str());
            names.push(layer.self_attn_k.as_str());
            names.push(layer.self_attn_v.as_str());
            names.push(layer.self_attn_out.as_str());
            names.push(layer.self_attn_layer_norm.as_str());
            names.push(layer.fc1.as_str());
            names.push(layer.fc2.as_str());
            names.push(layer.final_layer_norm.as_str());
        }

        // Decoder embed tokens
        names.push(self.decoder_embed_tokens.as_str());

        // Decoder layers
        for layer in &self.decoder_layers {
            names.push(layer.self_attn_q.as_str());
            names.push(layer.self_attn_k.as_str());
            names.push(layer.self_attn_v.as_str());
            names.push(layer.self_attn_out.as_str());
            names.push(layer.self_attn_layer_norm.as_str());
            names.push(layer.encoder_attn_q.as_str());
            names.push(layer.encoder_attn_k.as_str());
            names.push(layer.encoder_attn_v.as_str());
            names.push(layer.encoder_attn_out.as_str());
            names.push(layer.encoder_attn_layer_norm.as_str());
            names.push(layer.fc1.as_str());
            names.push(layer.fc2.as_str());
            names.push(layer.final_layer_norm.as_str());
        }

        // Decoder layer norm
        names.push(self.decoder_layer_norm.as_str());

        // Output projection
        names.push(self.proj_out.as_str());

        names
    }

    /// Extract weights from ModelWeights in order
    pub fn extract_weights<'a>(&self, weights: &'a ModelWeights) -> Vec<Option<&'a [u8]>> {
        self.all_names()
            .iter()
            .map(|name| weights.get(name))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_weight_names() {
        let names = WhisperWeightNames::new(2, 2);

        assert_eq!(
            names.encoder_layers[0].self_attn_q,
            "model.encoder.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(
            names.decoder_layers[0].self_attn_q,
            "model.decoder.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(
            names.decoder_layers[0].encoder_attn_q,
            "model.decoder.layers.0.encoder_attn.q_proj.weight"
        );
        assert_eq!(names.decoder_embed_tokens, "model.decoder.embed_tokens.weight");
        assert_eq!(names.decoder_layer_norm, "model.decoder.layer_norm.weight");
        assert_eq!(names.proj_out, "proj_out.weight");
    }

    #[test]
    fn test_all_names_count() {
        // Whisper base: 6 encoder + 6 decoder layers
        let names = WhisperWeightNames::new(6, 6);
        let all = names.all_names();

        // Encoder: 8 per layer * 6 = 48
        // Decoder embed: 1
        // Decoder: 13 per layer * 6 = 78
        // Decoder layer norm: 1
        // Proj out: 1
        // Total: 48 + 1 + 78 + 1 + 1 = 129
        assert_eq!(all.len(), 129);
    }
}
