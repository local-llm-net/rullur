//! SafeTensors format loader

use rullur_core::{DataType, Result, RullurError};
use std::path::Path;

use crate::WeightStore;

/// SafeTensors format loader
pub struct SafeTensorsLoader;

impl SafeTensorsLoader {
    /// Load weights from a SafeTensors file
    pub fn load_from_file(_path: &Path) -> Result<WeightStore> {
        // TODO: Implement actual SafeTensors loading in Phase 1 Week 6
        // For now, return empty store
        Ok(WeightStore::new())
    }

    /// Parse SafeTensors metadata
    pub fn parse_metadata(_data: &[u8]) -> Result<serde_json::Value> {
        // TODO: Implement metadata parsing
        Err(RullurError::ModelLoadError(
            "SafeTensors loading not yet implemented".to_string(),
        ))
    }
}

/// Convert SafeTensors dtype string to our DataType
pub fn parse_dtype(dtype_str: &str) -> Result<DataType> {
    match dtype_str {
        "F32" => Ok(DataType::F32),
        "F16" => Ok(DataType::F16),
        "BF16" => Ok(DataType::BF16),
        "I8" => Ok(DataType::INT8),
        "I4" => Ok(DataType::INT4),
        _ => Err(RullurError::ModelLoadError(format!(
            "Unsupported dtype: {}",
            dtype_str
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dtype_parsing() {
        assert_eq!(parse_dtype("F32").unwrap(), DataType::F32);
        assert_eq!(parse_dtype("F16").unwrap(), DataType::F16);
        assert_eq!(parse_dtype("BF16").unwrap(), DataType::BF16);
        assert!(parse_dtype("UNKNOWN").is_err());
    }
}
