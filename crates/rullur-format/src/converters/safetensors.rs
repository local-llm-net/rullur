//! SafeTensors to .rullur converter

use crate::{DataType, Error, Result, RullurMetadata, RullurWriter};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// SafeTensors tensor information from JSON header
#[derive(Debug, Clone, Deserialize, Serialize)]
pub struct SafeTensorInfo {
    /// Data type (e.g., "F32", "F16")
    pub dtype: String,
    /// Tensor shape
    pub shape: Vec<usize>,
    /// Byte offsets in the file [start, end)
    pub data_offsets: [usize; 2],
}

/// SafeTensors file parser
pub struct SafeTensorsParser {
    file: File,
    header_size: usize,
    tensors: HashMap<String, SafeTensorInfo>,
    metadata: HashMap<String, serde_json::Value>,
}

impl SafeTensorsParser {
    /// Open a SafeTensors file
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut file = File::open(path)?;

        // Read 8-byte header (size of JSON metadata)
        let mut header_size_bytes = [0u8; 8];
        file.read_exact(&mut header_size_bytes)?;
        let header_size = u64::from_le_bytes(header_size_bytes) as usize;

        // Read JSON metadata
        let mut json_bytes = vec![0u8; header_size];
        file.read_exact(&mut json_bytes)?;

        // Parse JSON
        let json: serde_json::Value = serde_json::from_slice(&json_bytes)
            .map_err(|e| Error::Other(format!("Failed to parse SafeTensors JSON: {}", e)))?;

        let obj = json
            .as_object()
            .ok_or_else(|| Error::Other("SafeTensors JSON is not an object".to_string()))?;

        let mut tensors = HashMap::new();
        let mut metadata = HashMap::new();

        for (key, value) in obj {
            if key == "__metadata__" {
                // Store metadata
                if let Some(meta_obj) = value.as_object() {
                    for (k, v) in meta_obj {
                        metadata.insert(k.clone(), v.clone());
                    }
                }
            } else {
                // Parse tensor info
                let info: SafeTensorInfo = serde_json::from_value(value.clone())
                    .map_err(|e| Error::Other(format!("Failed to parse tensor info: {}", e)))?;
                tensors.insert(key.clone(), info);
            }
        }

        Ok(Self {
            file,
            header_size,
            tensors,
            metadata,
        })
    }

    /// Get tensor metadata
    pub fn tensors(&self) -> &HashMap<String, SafeTensorInfo> {
        &self.tensors
    }

    /// Get metadata
    pub fn metadata(&self) -> &HashMap<String, serde_json::Value> {
        &self.metadata
    }

    /// Read tensor data by name
    pub fn read_tensor(&mut self, name: &str) -> Result<Vec<u8>> {
        let info = self
            .tensors
            .get(name)
            .ok_or_else(|| Error::TensorNotFound(name.to_string()))?;

        let start = info.data_offsets[0];
        let end = info.data_offsets[1];
        let size = end - start;

        // Seek to tensor data (offset from start of data section)
        // Data section starts after 8-byte header + JSON
        let data_offset = 8 + self.header_size + start;
        self.file.seek(SeekFrom::Start(data_offset as u64))?;

        // Read tensor data
        let mut data = vec![0u8; size];
        self.file.read_exact(&mut data)?;

        Ok(data)
    }

    /// Get total number of tensors
    pub fn tensor_count(&self) -> usize {
        self.tensors.len()
    }
}

/// Convert SafeTensors dtype string to DataType
fn parse_dtype(dtype: &str) -> Result<DataType> {
    match dtype {
        "F32" => Ok(DataType::F32),
        "F16" => Ok(DataType::F16),
        "BF16" => Ok(DataType::BF16),
        "I8" => Ok(DataType::INT8),
        _ => Err(Error::Other(format!("Unsupported dtype: {}", dtype))),
    }
}

/// Options for SafeTensors to .rullur conversion
#[derive(Debug, Clone)]
pub struct ConvertOptions {
    /// Whether to show progress
    pub verbose: bool,
    /// Optional quantization to apply during conversion
    pub quantize: Option<QuantizeOption>,
}

/// Quantization options for conversion
#[derive(Debug, Clone)]
pub enum QuantizeOption {
    /// INT8 quantization
    INT8,
    /// INT4 quantization with group size
    INT4 {
        /// Number of elements per quantization group
        group_size: usize,
    },
    /// NF4 quantization
    NF4,
    /// TurboQuant 4-bit KV cache compression
    TQ4 {
        /// Vector dimension (typically head_dim, e.g. 128)
        dim: usize,
    },
    /// TurboQuant 3-bit KV cache compression
    TQ3 {
        /// Vector dimension (typically head_dim, e.g. 128)
        dim: usize,
    },
}

impl Default for ConvertOptions {
    fn default() -> Self {
        Self {
            verbose: false,
            quantize: None,
        }
    }
}

/// Statistics from conversion
#[derive(Debug, Clone)]
pub struct ConversionStats {
    /// Number of tensors converted
    pub tensors_converted: usize,
    /// Original size in bytes
    pub original_size: u64,
    /// Output size in bytes
    pub output_size: u64,
    /// Conversion time in seconds
    pub conversion_time: f64,
    /// Padding overhead in bytes
    pub padding_bytes: u64,
    /// Padding overhead percentage
    pub padding_percentage: f64,
}

impl ConversionStats {
    /// Get compression ratio
    pub fn compression_ratio(&self) -> f64 {
        self.original_size as f64 / self.output_size as f64
    }

    /// Get size reduction percentage
    pub fn size_reduction(&self) -> f64 {
        100.0 * (1.0 - (self.output_size as f64 / self.original_size as f64))
    }
}

/// Convert a SafeTensors file to .rullur format
pub fn convert_safetensors_to_rullur<P: AsRef<Path>>(
    input: P,
    output: P,
    options: ConvertOptions,
) -> Result<ConversionStats> {
    let start_time = std::time::Instant::now();

    if options.verbose {
        println!("Opening SafeTensors file...");
    }

    let mut parser = SafeTensorsParser::open(&input)?;

    if options.verbose {
        println!("Found {} tensors", parser.tensor_count());
    }

    // Extract or create metadata
    let architecture = parser
        .metadata()
        .get("architecture")
        .and_then(|v| v.as_str())
        .unwrap_or("unknown")
        .to_string();

    let hidden_size = parser
        .metadata()
        .get("hidden_size")
        .and_then(|v| v.as_u64())
        .unwrap_or(4096) as usize;

    let num_layers = parser
        .metadata()
        .get("num_hidden_layers")
        .or_else(|| parser.metadata().get("num_layers"))
        .and_then(|v| v.as_u64())
        .unwrap_or(32) as usize;

    let num_heads = parser
        .metadata()
        .get("num_attention_heads")
        .and_then(|v| v.as_u64())
        .unwrap_or(32) as usize;

    let num_kv_heads = parser
        .metadata()
        .get("num_key_value_heads")
        .and_then(|v| v.as_u64())
        .unwrap_or(num_heads as u64) as usize;

    let vocab_size = parser
        .metadata()
        .get("vocab_size")
        .and_then(|v| v.as_u64())
        .unwrap_or(32000) as usize;

    let max_seq_len = parser
        .metadata()
        .get("max_position_embeddings")
        .or_else(|| parser.metadata().get("max_seq_len"))
        .and_then(|v| v.as_u64())
        .unwrap_or(2048) as usize;

    // Calculate total size
    let total_size: u64 = parser
        .tensors()
        .values()
        .map(|t| (t.data_offsets[1] - t.data_offsets[0]) as u64)
        .sum();

    let metadata = RullurMetadata {
        architecture,
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        vocab_size,
        max_seq_len,
        tensor_count: parser.tensor_count() as u32,
        total_size,
        creation_time: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs(),
        source_format: "safetensors".to_string(),
    };

    // Create writer
    let mut writer = RullurWriter::new(&output)?;
    writer.set_metadata(metadata)?;

    if options.verbose {
        println!("Converting tensors...");
    }

    // Convert each tensor
    let mut tensors_converted = 0;

    // Collect tensor names and info to avoid borrow issues
    let tensor_list: Vec<(String, SafeTensorInfo)> = parser
        .tensors()
        .iter()
        .map(|(name, info)| (name.clone(), info.clone()))
        .collect();

    for (name, info) in tensor_list {
        if options.verbose && tensors_converted % 10 == 0 {
            println!(
                "  [{}/{}] {}",
                tensors_converted + 1,
                parser.tensor_count(),
                name
            );
        }

        let data = parser.read_tensor(&name)?;
        let dtype = parse_dtype(&info.dtype)?;

        // TODO: Apply quantization if requested
        // For now, just copy as-is
        writer.add_tensor(&name, &data, &info.shape, dtype)?;

        tensors_converted += 1;
    }

    if options.verbose {
        println!("Finalizing .rullur file...");
    }

    let write_stats = writer.finalize()?;
    let conversion_time = start_time.elapsed().as_secs_f64();

    if options.verbose {
        println!("✓ Conversion complete!");
    }

    Ok(ConversionStats {
        tensors_converted,
        original_size: total_size,
        output_size: write_stats.total_size,
        conversion_time,
        padding_bytes: write_stats.padding_bytes,
        padding_percentage: write_stats.padding_percentage,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;

    fn create_test_safetensors() -> NamedTempFile {
        use std::io::Write;

        let temp = NamedTempFile::new().unwrap();
        let mut file = temp.as_file();

        // Create minimal SafeTensors file
        let json = r#"{
            "test_tensor": {
                "dtype": "F32",
                "shape": [2, 3],
                "data_offsets": [0, 24]
            }
        }"#;

        // Write header
        let header_size = json.len() as u64;
        file.write_all(&header_size.to_le_bytes()).unwrap();

        // Write JSON
        file.write_all(json.as_bytes()).unwrap();

        // Write tensor data (2x3 f32 = 24 bytes)
        let data: Vec<f32> = vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0];
        for &f in &data {
            file.write_all(&f.to_le_bytes()).unwrap();
        }

        temp
    }

    #[test]
    fn test_parse_safetensors() {
        let file = create_test_safetensors();
        let parser = SafeTensorsParser::open(file.path()).unwrap();

        assert_eq!(parser.tensor_count(), 1);
        assert!(parser.tensors().contains_key("test_tensor"));

        let info = &parser.tensors()["test_tensor"];
        assert_eq!(info.dtype, "F32");
        assert_eq!(info.shape, vec![2, 3]);
        assert_eq!(info.data_offsets, [0, 24]);
    }

    #[test]
    fn test_convert_safetensors() {
        let input = create_test_safetensors();
        let output = NamedTempFile::new().unwrap();

        let options = ConvertOptions::default();
        let stats = convert_safetensors_to_rullur(input.path(), output.path(), options).unwrap();

        assert_eq!(stats.tensors_converted, 1);
        assert_eq!(stats.original_size, 24);
    }
}
