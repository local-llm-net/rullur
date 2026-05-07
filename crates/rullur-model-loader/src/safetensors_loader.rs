//! SafeTensors format loader

use half::{bf16, f16};
use memmap2::Mmap;
use rullur_core::{DataType, Result, RullurError};
use safetensors::SafeTensors;
use std::fs::File;
use std::path::Path;

/// SafeTensors format loader with memory-mapped access
pub struct SafeTensorsLoader {
    /// Memory-mapped file data
    _mmap: Mmap,
    /// Parsed SafeTensors view
    tensors: SafeTensors<'static>,
}

impl SafeTensorsLoader {
    /// Load from a SafeTensors file
    pub fn from_file<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path.as_ref())
            .map_err(|e| RullurError::ModelLoadError(format!("Failed to open file: {}", e)))?;

        // Memory-map the file for efficient access
        let mmap = unsafe { Mmap::map(&file) }
            .map_err(|e| RullurError::ModelLoadError(format!("Failed to mmap file: {}", e)))?;

        // Parse SafeTensors - we need to extend lifetime
        // Safety: mmap is stored alongside tensors, so data remains valid
        let tensors = unsafe {
            let data: &'static [u8] = std::mem::transmute(mmap.as_ref());
            SafeTensors::deserialize(data).map_err(|e| {
                RullurError::ModelLoadError(format!("Failed to parse SafeTensors: {}", e))
            })?
        };

        Ok(Self {
            _mmap: mmap,
            tensors,
        })
    }

    /// Get iterator over tensor names
    pub fn tensor_names(&self) -> impl Iterator<Item = String> + '_ {
        self.tensors.names().into_iter().map(|s| s.to_string())
    }

    /// Get tensor shape by name
    pub fn tensor_shape(&self, name: &str) -> Result<Vec<usize>> {
        let view = self.tensors.tensor(name).map_err(|e| {
            RullurError::ModelLoadError(format!("Tensor '{}' not found: {}", name, e))
        })?;
        Ok(view.shape().to_vec())
    }

    /// Get tensor data type
    pub fn tensor_dtype(&self, name: &str) -> Result<DataType> {
        let view = self.tensors.tensor(name).map_err(|e| {
            RullurError::ModelLoadError(format!("Tensor '{}' not found: {}", name, e))
        })?;
        parse_dtype_safetensors(view.dtype())
    }

    /// Get tensor as f32 slice (with conversion if needed)
    pub fn tensor_f32(&self, name: &str) -> Result<Vec<f32>> {
        let view = self.tensors.tensor(name).map_err(|e| {
            RullurError::ModelLoadError(format!("Tensor '{}' not found: {}", name, e))
        })?;

        let data = view.data();

        match view.dtype() {
            safetensors::Dtype::F32 => {
                // Direct reinterpret
                let floats: &[f32] = bytemuck::cast_slice(data);
                Ok(floats.to_vec())
            }
            safetensors::Dtype::F16 => {
                // Convert F16 to F32
                let f16s: &[u16] = bytemuck::cast_slice(data);
                Ok(f16s
                    .iter()
                    .map(|&bits| f16::from_bits(bits).to_f32())
                    .collect())
            }
            safetensors::Dtype::BF16 => {
                // Convert BF16 to F32
                let bf16s: &[u16] = bytemuck::cast_slice(data);
                Ok(bf16s
                    .iter()
                    .map(|&bits| bf16::from_bits(bits).to_f32())
                    .collect())
            }
            dtype => Err(RullurError::ModelLoadError(format!(
                "Cannot convert {:?} to f32",
                dtype
            ))),
        }
    }

    /// Get raw tensor bytes
    pub fn tensor_bytes(&self, name: &str) -> Result<&[u8]> {
        let view = self.tensors.tensor(name).map_err(|e| {
            RullurError::ModelLoadError(format!("Tensor '{}' not found: {}", name, e))
        })?;
        Ok(view.data())
    }

    /// Get number of tensors
    pub fn len(&self) -> usize {
        self.tensors.len()
    }

    /// Check if empty
    pub fn is_empty(&self) -> bool {
        self.tensors.len() == 0
    }
}

/// Convert SafeTensors dtype to our DataType
fn parse_dtype_safetensors(dtype: safetensors::Dtype) -> Result<DataType> {
    match dtype {
        safetensors::Dtype::F32 => Ok(DataType::F32),
        safetensors::Dtype::F16 => Ok(DataType::F16),
        safetensors::Dtype::BF16 => Ok(DataType::BF16),
        safetensors::Dtype::I8 => Ok(DataType::INT8),
        dtype => Err(RullurError::ModelLoadError(format!(
            "Unsupported dtype: {:?}",
            dtype
        ))),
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
