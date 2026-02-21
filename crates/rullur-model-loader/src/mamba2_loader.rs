//! Mamba2 weight loading utilities
//!
//! Mamba2 uses Structured State-Space Duality (SSD) with:
//! - Head structure for GPU parallelism
//! - Chunked parallel scan
//! - Larger state dimension than Mamba-1

/// Weight names for Mamba2 model
pub struct Mamba2WeightNames {
    /// Token embedding weights
    pub embedding: String,
    /// Per-layer weights
    pub layers: Vec<Mamba2LayerWeightNames>,
    /// Final norm weight
    pub final_norm: String,
    /// LM head weights
    pub lm_head: String,
}

/// Weight names for a single Mamba2 layer
#[derive(Clone)]
pub struct Mamba2LayerWeightNames {
    /// Input projection weight [d_model -> d_inner + 2*n_groups*d_state + nheads]
    pub in_proj: String,
    /// Causal conv1d weight
    pub conv1d_weight: String,
    /// Causal conv1d bias
    pub conv1d_bias: String,
    /// A log (learned)
    pub a_log: String,
    /// D (skip connection)
    pub d: String,
    /// dt bias
    pub dt_bias: String,
    /// Output norm weight
    pub norm: String,
    /// Output projection weight
    pub out_proj: String,
    /// Layer norm weight
    pub layer_norm: String,
}

impl Mamba2WeightNames {
    /// Create weight names for Mamba2 model
    pub fn new(num_layers: usize) -> Self {
        let layers = (0..num_layers)
            .map(|i| Mamba2LayerWeightNames::new(i))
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

impl Mamba2LayerWeightNames {
    /// Create weight names for a Mamba2 layer
    pub fn new(layer_idx: usize) -> Self {
        let mixer_prefix = format!("backbone.layers.{}.mixer", layer_idx);

        Self {
            in_proj: format!("{}.in_proj.weight", mixer_prefix),
            conv1d_weight: format!("{}.conv1d.weight", mixer_prefix),
            conv1d_bias: format!("{}.conv1d.bias", mixer_prefix),
            a_log: format!("{}.A_log", mixer_prefix),
            d: format!("{}.D", mixer_prefix),
            dt_bias: format!("{}.dt_bias", mixer_prefix),
            norm: format!("{}.norm.weight", mixer_prefix),
            out_proj: format!("{}.out_proj.weight", mixer_prefix),
            layer_norm: format!("backbone.layers.{}.norm.weight", layer_idx),
        }
    }

    /// Get all weight names for this layer
    pub fn all_names(&self) -> Vec<&str> {
        vec![
            self.in_proj.as_str(),
            self.conv1d_weight.as_str(),
            self.conv1d_bias.as_str(),
            self.a_log.as_str(),
            self.d.as_str(),
            self.dt_bias.as_str(),
            self.norm.as_str(),
            self.out_proj.as_str(),
            self.layer_norm.as_str(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_mamba2_weight_names() {
        let names = Mamba2WeightNames::new(64);

        assert_eq!(names.embedding, "backbone.embedding.weight");
        assert_eq!(names.final_norm, "backbone.norm_f.weight");
        assert_eq!(names.lm_head, "lm_head.weight");
        assert_eq!(names.layers.len(), 64);
    }

    #[test]
    fn test_mamba2_layer_weight_names() {
        let layer = Mamba2LayerWeightNames::new(0);

        assert_eq!(layer.in_proj, "backbone.layers.0.mixer.in_proj.weight");
        assert_eq!(layer.conv1d_weight, "backbone.layers.0.mixer.conv1d.weight");
        assert_eq!(layer.conv1d_bias, "backbone.layers.0.mixer.conv1d.bias");
        assert_eq!(layer.a_log, "backbone.layers.0.mixer.A_log");
        assert_eq!(layer.d, "backbone.layers.0.mixer.D");
        assert_eq!(layer.dt_bias, "backbone.layers.0.mixer.dt_bias");
        assert_eq!(layer.norm, "backbone.layers.0.mixer.norm.weight");
        assert_eq!(layer.out_proj, "backbone.layers.0.mixer.out_proj.weight");
        assert_eq!(layer.layer_norm, "backbone.layers.0.norm.weight");
    }

    #[test]
    fn test_mamba2_all_names_count() {
        let names = Mamba2WeightNames::new(64);
        let all_names = names.all_names();

        // embedding + (9 per layer * 64) + final_norm + lm_head
        // = 1 + 576 + 1 + 1 = 579
        assert_eq!(all_names.len(), 579);
    }
}
