//! Mamba weight loading utilities
//!
//! Mamba is a state-space model with:
//! - Selective Scan (input-dependent state transitions)
//! - Causal 1D convolution
//! - No attention mechanism
//! - Linear time complexity

/// Weight names for Mamba model
pub struct MambaWeightNames {
    /// Token embedding weights
    pub embedding: String,
    /// Per-layer weights
    pub layers: Vec<MambaLayerWeightNames>,
    /// Final norm weight
    pub final_norm: String,
    /// LM head weights
    pub lm_head: String,
}

/// Weight names for a single Mamba layer
#[derive(Clone)]
pub struct MambaLayerWeightNames {
    /// Input projection weight [d_model -> 2*d_inner]
    pub in_proj: String,
    /// Causal conv1d weight [d_inner, 1, d_conv]
    pub conv1d_weight: String,
    /// Causal conv1d bias [d_inner]
    pub conv1d_bias: String,
    /// x projection (dt/B/C) weight
    pub x_proj: String,
    /// Delta projection weight
    pub dt_proj_weight: String,
    /// Delta projection bias
    pub dt_proj_bias: String,
    /// A log (learned log of A matrix)
    pub a_log: String,
    /// D (skip connection)
    pub d: String,
    /// Output projection weight
    pub out_proj: String,
    /// Layer norm weight
    pub norm: String,
}

impl MambaWeightNames {
    /// Create weight names for Mamba model
    pub fn new(num_layers: usize) -> Self {
        let layers = (0..num_layers)
            .map(|i| MambaLayerWeightNames::new(i))
            .collect();

        Self {
            embedding: "backbone.embedding.weight".to_string(),
            layers,
            final_norm: "backbone.norm_f.weight".to_string(),
            lm_head: "lm_head.weight".to_string(),
        }
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();
        names.push(self.embedding.as_str());

        for layer in &self.layers {
            names.extend(layer.all_names());
        }

        names.push(self.final_norm.as_str());
        names.push(self.lm_head.as_str());
        names
    }
}

impl MambaLayerWeightNames {
    /// Create weight names for a Mamba layer
    pub fn new(layer_idx: usize) -> Self {
        let mixer_prefix = format!("backbone.layers.{}.mixer", layer_idx);

        Self {
            in_proj: format!("{}.in_proj.weight", mixer_prefix),
            conv1d_weight: format!("{}.conv1d.weight", mixer_prefix),
            conv1d_bias: format!("{}.conv1d.bias", mixer_prefix),
            x_proj: format!("{}.x_proj.weight", mixer_prefix),
            dt_proj_weight: format!("{}.dt_proj.weight", mixer_prefix),
            dt_proj_bias: format!("{}.dt_proj.bias", mixer_prefix),
            a_log: format!("{}.A_log", mixer_prefix),
            d: format!("{}.D", mixer_prefix),
            out_proj: format!("{}.out_proj.weight", mixer_prefix),
            norm: format!("backbone.layers.{}.norm.weight", layer_idx),
        }
    }

    /// Get all weight names for this layer
    pub fn all_names(&self) -> Vec<&str> {
        vec![
            self.in_proj.as_str(),
            self.conv1d_weight.as_str(),
            self.conv1d_bias.as_str(),
            self.x_proj.as_str(),
            self.dt_proj_weight.as_str(),
            self.dt_proj_bias.as_str(),
            self.a_log.as_str(),
            self.d.as_str(),
            self.out_proj.as_str(),
            self.norm.as_str(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mamba_weight_names() {
        let names = MambaWeightNames::new(48);

        assert_eq!(names.embedding, "backbone.embedding.weight");
        assert_eq!(names.final_norm, "backbone.norm_f.weight");
        assert_eq!(names.lm_head, "lm_head.weight");
        assert_eq!(names.layers.len(), 48);
    }

    #[test]
    fn test_mamba_layer_weight_names() {
        let layer = MambaLayerWeightNames::new(0);

        assert_eq!(layer.in_proj, "backbone.layers.0.mixer.in_proj.weight");
        assert_eq!(layer.conv1d_weight, "backbone.layers.0.mixer.conv1d.weight");
        assert_eq!(layer.conv1d_bias, "backbone.layers.0.mixer.conv1d.bias");
        assert_eq!(layer.x_proj, "backbone.layers.0.mixer.x_proj.weight");
        assert_eq!(
            layer.dt_proj_weight,
            "backbone.layers.0.mixer.dt_proj.weight"
        );
        assert_eq!(layer.dt_proj_bias, "backbone.layers.0.mixer.dt_proj.bias");
        assert_eq!(layer.a_log, "backbone.layers.0.mixer.A_log");
        assert_eq!(layer.d, "backbone.layers.0.mixer.D");
        assert_eq!(layer.out_proj, "backbone.layers.0.mixer.out_proj.weight");
        assert_eq!(layer.norm, "backbone.layers.0.norm.weight");
    }

    #[test]
    fn test_mamba_all_names_count() {
        let names = MambaWeightNames::new(48);
        let all_names = names.all_names();

        // embedding + (10 per layer * 48) + final_norm + lm_head
        // = 1 + 480 + 1 + 1 = 483
        assert_eq!(all_names.len(), 483);
    }
}
