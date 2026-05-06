//! Writer for creating .rullur files

use crate::format::*;
use crate::{Error, Result};
use std::collections::HashMap;
use std::fs::File;
use std::io::{Seek, SeekFrom, Write};
use std::path::Path;

/// Writer for creating .rullur files
pub struct RullurWriter {
    file: File,
    metadata: Option<RullurMetadata>,
    tensors: Vec<TensorMetadata>,
    current_offset: u64,
    padding_bytes: u64,
    header_reserve: u64,
}

impl RullurWriter {
    /// Create a new RullurWriter with estimated header size
    pub fn new<P: AsRef<Path>>(path: P) -> Result<Self> {
        Self::with_estimated_tensors(path, 300) // Default estimate for typical models
    }

    /// Create writer with estimated tensor count for optimal header reservation
    pub fn with_estimated_tensors<P: AsRef<Path>>(
        path: P,
        estimated_tensors: usize,
    ) -> Result<Self> {
        let mut file = File::create(path)?;

        // Estimate header size based on tensor count
        // Base: 20 bytes (magic + version + size)
        // Per tensor: ~200 bytes average (name + metadata)
        // Index: ~16 bytes per tensor (hash + index)
        // Safety margin: 25%
        let estimated_header = ((20 + estimated_tensors * 216) as f64 * 1.25) as u64;

        // Align to TENSOR_ALIGNMENT
        let header_reserve =
            estimated_header + calculate_padding(estimated_header, TENSOR_ALIGNMENT);

        // Reserve space for header
        file.write_all(&vec![0u8; header_reserve as usize])?;

        Ok(Self {
            file,
            metadata: None,
            tensors: Vec::new(),
            current_offset: header_reserve,
            padding_bytes: 0,
            header_reserve,
        })
    }

    /// Set the model metadata
    pub fn set_metadata(&mut self, metadata: RullurMetadata) -> Result<()> {
        self.metadata = Some(metadata);
        Ok(())
    }

    /// Add a tensor to the archive
    pub fn add_tensor(
        &mut self,
        name: &str,
        data: &[u8],
        shape: &[usize],
        dtype: DataType,
    ) -> Result<()> {
        self.add_tensor_with_quantization(name, data, shape, dtype, None)
    }

    /// Add a quantized tensor to the archive
    pub fn add_tensor_with_quantization(
        &mut self,
        name: &str,
        data: &[u8],
        shape: &[usize],
        dtype: DataType,
        quantization: Option<QuantizationMetadata>,
    ) -> Result<()> {
        // Calculate alignment padding
        let padding = calculate_padding(self.current_offset, TENSOR_ALIGNMENT);

        // Write padding if needed
        if padding > 0 {
            self.file.write_all(&vec![0u8; padding as usize])?;
            self.current_offset += padding;
            self.padding_bytes += padding;
        }

        // Store offset before writing
        let tensor_offset = self.current_offset;

        // Write tensor data
        self.file.write_all(data)?;

        // Calculate checksum
        let checksum = xxhash_rust::xxh3::xxh3_64(data);

        // Store metadata
        let metadata = TensorMetadata {
            name: name.to_string(),
            name_hash: hash_name(name),
            shape: shape.to_vec(),
            dtype,
            offset: tensor_offset,
            size: data.len() as u64,
            alignment: TENSOR_ALIGNMENT as u32,
            quantization,
            checksum,
        };

        self.tensors.push(metadata);
        self.current_offset += data.len() as u64;

        Ok(())
    }

    /// Finalize and write the archive
    pub fn finalize(mut self) -> Result<WriteStats> {
        let metadata = self
            .metadata
            .ok_or_else(|| Error::Other("Metadata not set".to_string()))?;

        // Build tensor index
        let mut tensor_index = HashMap::new();
        for (i, tensor) in self.tensors.iter().enumerate() {
            tensor_index.insert(tensor.name_hash, i);
        }

        // Create archive
        let archive = RullurArchive {
            metadata,
            tensors: self.tensors.clone(),
            tensor_index,
        };

        // Serialize archive
        let archive_bytes =
            rkyv::to_bytes::<_, 256>(&archive).map_err(|e| Error::Serialization(e.to_string()))?;
        let archive_size = archive_bytes.len() as u64;

        // Calculate header components
        let base_header_size = 8 + 4 + 8; // magic + version + archive_size
        let align_padding = calculate_padding(base_header_size, 8);
        let header_padding = calculate_padding(
            base_header_size + align_padding + archive_size,
            TENSOR_ALIGNMENT,
        );
        let actual_header_size = base_header_size + align_padding + archive_size + header_padding;

        // Check if our estimate was good
        let header_waste = if actual_header_size <= self.header_reserve {
            self.header_reserve - actual_header_size
        } else {
            // Header larger than expected - will need to move tensor data
            // For now, return error (this should be rare with good estimation)
            return Err(Error::Other(format!(
                "Header size {} exceeds reservation {}. Please use with_estimated_tensors() with higher count.",
                actual_header_size, self.header_reserve
            )));
        };

        // Write header at the beginning
        self.file.seek(SeekFrom::Start(0))?;
        self.file.write_all(&MAGIC)?;
        self.file.write_all(&CURRENT_VERSION.major.to_le_bytes())?;
        self.file.write_all(&CURRENT_VERSION.minor.to_le_bytes())?;
        self.file.write_all(&archive_size.to_le_bytes())?;

        if align_padding > 0 {
            self.file.write_all(&vec![0u8; align_padding as usize])?;
        }

        self.file.write_all(&archive_bytes)?;

        if header_padding > 0 {
            self.file.write_all(&vec![0u8; header_padding as usize])?;
        }

        // Seek to end for checksum
        self.file.seek(SeekFrom::End(0))?;
        let final_checksum = xxhash_rust::xxh3::xxh3_64(&archive_bytes);
        self.file.write_all(&final_checksum.to_le_bytes())?;

        self.file.flush()?;

        // Calculate statistics
        let total_padding = self.padding_bytes + align_padding + header_padding + header_waste;
        let total_size = self.current_offset;

        Ok(WriteStats {
            total_tensors: self.tensors.len(),
            total_size,
            header_size: archive_size,
            padding_bytes: total_padding,
            padding_percentage: if total_size > 0 {
                (total_padding as f64 / total_size as f64) * 100.0
            } else {
                0.0
            },
        })
    }
}

/// Statistics from writing a .rullur file
#[derive(Debug, Clone)]
pub struct WriteStats {
    /// Total number of tensors written
    pub total_tensors: usize,
    /// Total size of tensor data in bytes
    pub total_size: u64,
    /// Size of the header/metadata in bytes
    pub header_size: u64,
    /// Total padding bytes used for alignment
    pub padding_bytes: u64,
    /// Percentage of file that is padding overhead
    pub padding_percentage: f64,
}

#[cfg(test)]
mod tests {
    use super::*;
    use tempfile::NamedTempFile;

    #[test]
    fn test_writer_creation() {
        let temp_file = NamedTempFile::new().unwrap();
        let writer = RullurWriter::new(temp_file.path());
        assert!(writer.is_ok());
    }

    #[test]
    fn test_write_simple_tensor() {
        let temp_file = NamedTempFile::new().unwrap();
        let mut writer = RullurWriter::new(temp_file.path()).unwrap();

        let metadata = RullurMetadata {
            architecture: "test".to_string(),
            hidden_size: 128,
            num_layers: 1,
            num_heads: 1,
            num_kv_heads: 1,
            vocab_size: 100,
            max_seq_len: 512,
            tensor_count: 1,
            total_size: 40,
            creation_time: 0,
            source_format: "test".to_string(),
        };

        writer.set_metadata(metadata).unwrap();

        let data = vec![0u8; 40]; // 10 floats
        writer
            .add_tensor("test_tensor", &data, &[10], DataType::F32)
            .unwrap();

        let stats = writer.finalize().unwrap();
        assert_eq!(stats.total_tensors, 1);
    }
}
