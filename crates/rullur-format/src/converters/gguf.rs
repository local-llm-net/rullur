//! GGUF to .rullur converter
//!
//! GGUF (GGML Universal Format) is a binary format used by llama.cpp and other tools.
//! This module provides conversion from GGUF to .rullur format.

use crate::{DataType, Error, Result, RullurMetadata, RullurWriter};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// GGUF magic number: "GGUF"
const GGUF_MAGIC: u32 = 0x46554747;

/// GGUF version (currently supports version 3)
const GGUF_VERSION: u32 = 3;

/// GGUF value types
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufValueType {
    /// 8-bit unsigned integer
    UInt8 = 0,
    /// 8-bit signed integer
    Int8 = 1,
    /// 16-bit unsigned integer
    UInt16 = 2,
    /// 16-bit signed integer
    Int16 = 3,
    /// 32-bit unsigned integer
    UInt32 = 4,
    /// 32-bit signed integer
    Int32 = 5,
    /// 32-bit float
    Float32 = 6,
    /// Boolean
    Bool = 7,
    /// String
    String = 8,
    /// Array
    Array = 9,
    /// 64-bit unsigned integer
    UInt64 = 10,
    /// 64-bit signed integer
    Int64 = 11,
    /// 64-bit float
    Float64 = 12,
}

/// GGUF tensor type (quantization)
#[repr(u32)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GgufTensorType {
    /// 32-bit float
    F32 = 0,
    /// 16-bit float
    F16 = 1,
    /// 4-bit quantization (type 0)
    Q4_0 = 2,
    /// 4-bit quantization (type 1)
    Q4_1 = 3,
    /// 5-bit quantization (type 0)
    Q5_0 = 6,
    /// 5-bit quantization (type 1)
    Q5_1 = 7,
    /// 8-bit quantization (type 0)
    Q8_0 = 8,
    /// 8-bit quantization (type 1)
    Q8_1 = 9,
    /// 8-bit signed integer
    I8 = 24,
    /// 16-bit signed integer
    I16 = 25,
    /// 32-bit signed integer
    I32 = 26,
}

/// GGUF metadata value
#[derive(Debug, Clone)]
pub enum GgufValue {
    /// 32-bit unsigned integer
    UInt32(u32),
    /// 32-bit signed integer
    Int32(i32),
    /// 64-bit unsigned integer
    UInt64(u64),
    /// 64-bit signed integer
    Int64(i64),
    /// 32-bit float
    Float32(f32),
    /// 64-bit float
    Float64(f64),
    /// String value
    String(String),
    /// Boolean value
    Bool(bool),
    /// Array of values
    Array(Vec<GgufValue>),
}

/// GGUF tensor information
#[derive(Debug, Clone)]
pub struct GgufTensorInfo {
    /// Tensor name
    pub name: String,
    /// Number of dimensions
    pub n_dims: u32,
    /// Dimensions
    pub dims: Vec<u64>,
    /// Tensor type
    pub tensor_type: GgufTensorType,
    /// Offset in file
    pub offset: u64,
}

/// GGUF file parser
pub struct GgufParser {
    file: File,
    metadata: HashMap<String, GgufValue>,
    tensors: Vec<GgufTensorInfo>,
    tensor_data_offset: u64,
}

impl GgufParser {
    /// Open a GGUF file
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut file = File::open(path)?;

        // Read magic
        let mut magic_bytes = [0u8; 4];
        file.read_exact(&mut magic_bytes)?;
        let magic = u32::from_le_bytes(magic_bytes);

        if magic != GGUF_MAGIC {
            return Err(Error::Other(format!(
                "Invalid GGUF magic: expected 0x{:08X}, got 0x{:08X}",
                GGUF_MAGIC, magic
            )));
        }

        // Read version
        let mut version_bytes = [0u8; 4];
        file.read_exact(&mut version_bytes)?;
        let version = u32::from_le_bytes(version_bytes);

        if version != GGUF_VERSION {
            return Err(Error::Other(format!(
                "Unsupported GGUF version: {}. Only version {} is supported.",
                version, GGUF_VERSION
            )));
        }

        // Read tensor count
        let mut tensor_count_bytes = [0u8; 8];
        file.read_exact(&mut tensor_count_bytes)?;
        let tensor_count = u64::from_le_bytes(tensor_count_bytes);

        // Read metadata count
        let mut metadata_count_bytes = [0u8; 8];
        file.read_exact(&mut metadata_count_bytes)?;
        let metadata_count = u64::from_le_bytes(metadata_count_bytes);

        // Read metadata
        let mut metadata = HashMap::new();
        for _ in 0..metadata_count {
            let key = Self::read_string(&mut file)?;
            let value = Self::read_value(&mut file)?;
            metadata.insert(key, value);
        }

        // Read tensor info
        let mut tensors = Vec::new();
        for _ in 0..tensor_count {
            let name = Self::read_string(&mut file)?;

            let mut n_dims_bytes = [0u8; 4];
            file.read_exact(&mut n_dims_bytes)?;
            let n_dims = u32::from_le_bytes(n_dims_bytes);

            let mut dims = Vec::new();
            for _ in 0..n_dims {
                let mut dim_bytes = [0u8; 8];
                file.read_exact(&mut dim_bytes)?;
                dims.push(u64::from_le_bytes(dim_bytes));
            }

            let mut type_bytes = [0u8; 4];
            file.read_exact(&mut type_bytes)?;
            let tensor_type_id = u32::from_le_bytes(type_bytes);
            let tensor_type = Self::parse_tensor_type(tensor_type_id)?;

            let mut offset_bytes = [0u8; 8];
            file.read_exact(&mut offset_bytes)?;
            let offset = u64::from_le_bytes(offset_bytes);

            tensors.push(GgufTensorInfo {
                name,
                n_dims,
                dims,
                tensor_type,
                offset,
            });
        }

        // Calculate tensor data offset (aligned to 32 bytes)
        let current_pos = file.stream_position()?;
        let alignment = 32;
        let tensor_data_offset = ((current_pos + alignment - 1) / alignment) * alignment;

        Ok(Self {
            file,
            metadata,
            tensors,
            tensor_data_offset,
        })
    }

    /// Read a string from the file
    fn read_string(file: &mut File) -> Result<String> {
        let mut len_bytes = [0u8; 8];
        file.read_exact(&mut len_bytes)?;
        let len = u64::from_le_bytes(len_bytes);

        let mut bytes = vec![0u8; len as usize];
        file.read_exact(&mut bytes)?;

        String::from_utf8(bytes)
            .map_err(|e| Error::Other(format!("Invalid UTF-8 in string: {}", e)))
    }

    /// Read a value from the file
    fn read_value(file: &mut File) -> Result<GgufValue> {
        let mut type_bytes = [0u8; 4];
        file.read_exact(&mut type_bytes)?;
        let value_type = u32::from_le_bytes(type_bytes);

        match value_type {
            4 => {
                // UInt32
                let mut bytes = [0u8; 4];
                file.read_exact(&mut bytes)?;
                Ok(GgufValue::UInt32(u32::from_le_bytes(bytes)))
            }
            5 => {
                // Int32
                let mut bytes = [0u8; 4];
                file.read_exact(&mut bytes)?;
                Ok(GgufValue::Int32(i32::from_le_bytes(bytes)))
            }
            6 => {
                // Float32
                let mut bytes = [0u8; 4];
                file.read_exact(&mut bytes)?;
                Ok(GgufValue::Float32(f32::from_le_bytes(bytes)))
            }
            7 => {
                // Bool
                let mut byte = [0u8; 1];
                file.read_exact(&mut byte)?;
                Ok(GgufValue::Bool(byte[0] != 0))
            }
            8 => {
                // String
                Ok(GgufValue::String(Self::read_string(file)?))
            }
            10 => {
                // UInt64
                let mut bytes = [0u8; 8];
                file.read_exact(&mut bytes)?;
                Ok(GgufValue::UInt64(u64::from_le_bytes(bytes)))
            }
            11 => {
                // Int64
                let mut bytes = [0u8; 8];
                file.read_exact(&mut bytes)?;
                Ok(GgufValue::Int64(i64::from_le_bytes(bytes)))
            }
            _ => Err(Error::Other(format!(
                "Unsupported GGUF value type: {}",
                value_type
            ))),
        }
    }

    /// Parse tensor type
    fn parse_tensor_type(id: u32) -> Result<GgufTensorType> {
        match id {
            0 => Ok(GgufTensorType::F32),
            1 => Ok(GgufTensorType::F16),
            2 => Ok(GgufTensorType::Q4_0),
            8 => Ok(GgufTensorType::Q8_0),
            24 => Ok(GgufTensorType::I8),
            _ => Err(Error::Other(format!(
                "Unsupported GGUF tensor type: {}",
                id
            ))),
        }
    }

    /// Get metadata
    pub fn metadata(&self) -> &HashMap<String, GgufValue> {
        &self.metadata
    }

    /// Get tensors
    pub fn tensors(&self) -> &[GgufTensorInfo] {
        &self.tensors
    }

    /// Read tensor data
    pub fn read_tensor(&mut self, info: &GgufTensorInfo) -> Result<Vec<u8>> {
        // Calculate size based on tensor type and dimensions
        let element_count: u64 = info.dims.iter().product();
        let size = self.calculate_tensor_size(info.tensor_type, element_count);

        // Seek to tensor data
        let offset = self.tensor_data_offset + info.offset;
        self.file.seek(SeekFrom::Start(offset))?;

        // Read data
        let mut data = vec![0u8; size as usize];
        self.file.read_exact(&mut data)?;

        Ok(data)
    }

    /// Calculate tensor size in bytes
    fn calculate_tensor_size(&self, tensor_type: GgufTensorType, element_count: u64) -> u64 {
        match tensor_type {
            GgufTensorType::F32 => element_count * 4,
            GgufTensorType::F16 => element_count * 2,
            GgufTensorType::I8 => element_count,
            GgufTensorType::Q8_0 => element_count, // Simplified
            GgufTensorType::Q4_0 => element_count / 2, // Simplified
            _ => element_count * 4,                // Default to F32 size
        }
    }
}

/// Convert GGUF tensor type to Rullur DataType
fn gguf_to_rullur_dtype(gguf_type: GgufTensorType) -> DataType {
    match gguf_type {
        GgufTensorType::F32 => DataType::F32,
        GgufTensorType::F16 => DataType::F16,
        GgufTensorType::I8 | GgufTensorType::Q8_0 => DataType::INT8,
        GgufTensorType::Q4_0 => DataType::INT4,
        _ => DataType::F32,
    }
}

/// Convert GGUF file to .rullur format
pub fn convert_gguf_to_rullur<P: AsRef<Path>>(
    input: P,
    output: P,
    verbose: bool,
) -> Result<crate::converters::safetensors::ConversionStats> {
    let start_time = std::time::Instant::now();

    if verbose {
        println!("Opening GGUF file...");
    }

    let mut parser = GgufParser::open(&input)?;

    if verbose {
        println!("Found {} tensors", parser.tensors().len());
    }

    // Extract metadata
    let get_string = |key: &str| -> String {
        parser
            .metadata()
            .get(key)
            .and_then(|v| match v {
                GgufValue::String(s) => Some(s.clone()),
                _ => None,
            })
            .unwrap_or_else(|| "unknown".to_string())
    };

    let get_u64 = |key: &str| -> u64 {
        parser
            .metadata()
            .get(key)
            .and_then(|v| match v {
                GgufValue::UInt32(n) => Some(*n as u64),
                GgufValue::UInt64(n) => Some(*n),
                _ => None,
            })
            .unwrap_or(0)
    };

    let architecture = get_string("general.architecture");
    let hidden_size = get_u64("llama.embedding_length").max(4096) as usize;
    let num_layers = get_u64("llama.block_count").max(32) as usize;
    let num_heads = get_u64("llama.attention.head_count").max(32) as usize;
    let num_kv_heads = get_u64("llama.attention.head_count_kv").max(num_heads as u64) as usize;
    let vocab_size = get_u64("llama.vocab_size").max(32000) as usize;
    let max_seq_len = get_u64("llama.context_length").max(2048) as usize;

    let total_size: u64 = parser
        .tensors()
        .iter()
        .map(|t| {
            let elem_count: u64 = t.dims.iter().product();
            parser.calculate_tensor_size(t.tensor_type, elem_count)
        })
        .sum();

    let metadata = RullurMetadata {
        architecture,
        hidden_size,
        num_layers,
        num_heads,
        num_kv_heads,
        vocab_size,
        max_seq_len,
        tensor_count: parser.tensors().len() as u32,
        total_size,
        creation_time: std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_secs(),
        source_format: "gguf".to_string(),
    };

    let mut writer = RullurWriter::new(&output)?;
    writer.set_metadata(metadata)?;

    if verbose {
        println!("Converting tensors...");
    }

    let mut tensors_converted = 0;
    let tensor_infos: Vec<_> = parser.tensors().to_vec();

    for info in &tensor_infos {
        if verbose && tensors_converted % 10 == 0 {
            println!(
                "  [{}/{}] {}",
                tensors_converted + 1,
                tensor_infos.len(),
                info.name
            );
        }

        let data = parser.read_tensor(info)?;
        let dtype = gguf_to_rullur_dtype(info.tensor_type);
        let shape: Vec<usize> = info.dims.iter().map(|&d| d as usize).collect();

        writer.add_tensor(&info.name, &data, &shape, dtype)?;
        tensors_converted += 1;
    }

    if verbose {
        println!("Finalizing .rullur file...");
    }

    let write_stats = writer.finalize()?;
    let conversion_time = start_time.elapsed().as_secs_f64();

    if verbose {
        println!("✓ Conversion complete!");
    }

    Ok(crate::converters::safetensors::ConversionStats {
        tensors_converted,
        original_size: total_size,
        output_size: write_stats.total_size,
        conversion_time,
        padding_bytes: write_stats.padding_bytes,
        padding_percentage: write_stats.padding_percentage,
    })
}
