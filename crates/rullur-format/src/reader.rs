//! Standard reader for .rullur files with validation

use crate::format::*;
use crate::{Error, Result};
use rkyv::Deserialize;
use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// Standard reader for .rullur files
pub struct RullurReader {
    file: File,
    archive: RullurArchive,
}

impl RullurReader {
    /// Open a .rullur file for reading
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let mut file = File::open(path)?;

        // Read and validate magic
        let mut magic = [0u8; 8];
        file.read_exact(&mut magic)?;
        if magic != MAGIC {
            return Err(Error::InvalidMagic(magic));
        }

        // Read version
        let mut version_bytes = [0u8; 4];
        file.read_exact(&mut version_bytes)?;
        let major = u16::from_le_bytes([version_bytes[0], version_bytes[1]]);
        let minor = u16::from_le_bytes([version_bytes[2], version_bytes[3]]);

        // Check version compatibility
        if major != CURRENT_VERSION.major {
            return Err(Error::UnsupportedVersion { major, minor });
        }

        // Read archive size
        let mut size_bytes = [0u8; 8];
        file.read_exact(&mut size_bytes)?;
        let archive_size = u64::from_le_bytes(size_bytes);

        // Skip alignment padding (file offset is 20, need to align to 8)
        let current_offset = 20u64;
        let align_padding = calculate_padding(current_offset, 8);
        if align_padding > 0 {
            let mut padding = vec![0u8; align_padding as usize];
            file.read_exact(&mut padding)?;
        }

        // Read archive bytes
        let mut archive_bytes = vec![0u8; archive_size as usize];
        file.read_exact(&mut archive_bytes)?;

        // Deserialize and validate with RKYV
        let archive = rkyv::check_archived_root::<RullurArchive>(&archive_bytes)
            .map_err(|e| Error::ValidationError(e.to_string()))?;

        // Deserialize to owned
        let archive: RullurArchive = archive.deserialize(&mut rkyv::Infallible).unwrap();

        Ok(Self { file, archive })
    }

    /// Get the model metadata
    pub fn metadata(&self) -> &RullurMetadata {
        &self.archive.metadata
    }

    /// Get tensor metadata by name
    pub fn get_tensor_metadata(&self, name: &str) -> Result<&TensorMetadata> {
        let hash = hash_name(name);
        let idx = self
            .archive
            .tensor_index
            .get(&hash)
            .ok_or_else(|| Error::TensorNotFound(name.to_string()))?;
        Ok(&self.archive.tensors[*idx])
    }

    /// Read tensor data by name
    pub fn read_tensor(&mut self, name: &str) -> Result<Vec<u8>> {
        let metadata = self.get_tensor_metadata(name)?;

        // Copy values we need before mutable operations
        let offset = metadata.offset;
        let size = metadata.size as usize;
        let expected_checksum = metadata.checksum;

        // Seek to tensor data
        self.file.seek(SeekFrom::Start(offset))?;

        // Read tensor data
        let mut data = vec![0u8; size];
        self.file.read_exact(&mut data)?;

        // Verify checksum
        let checksum = xxhash_rust::xxh3::xxh3_64(&data);
        if checksum != expected_checksum {
            return Err(Error::ChecksumMismatch {
                expected: expected_checksum,
                actual: checksum,
            });
        }

        Ok(data)
    }

    /// Get the number of tensors
    pub fn tensor_count(&self) -> usize {
        self.archive.tensors.len()
    }

    /// List all tensor names
    pub fn tensor_names(&self) -> Vec<&str> {
        self.archive
            .tensors
            .iter()
            .map(|t| t.name.as_str())
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::writer::RullurWriter;
    use tempfile::NamedTempFile;

    #[test]
    fn test_roundtrip() {
        let temp_file = NamedTempFile::new().unwrap();

        // Write
        {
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
            let data = vec![1u8; 40];
            writer
                .add_tensor("test", &data, &[10], DataType::F32)
                .unwrap();
            writer.finalize().unwrap();
        }

        // Read
        let mut reader = RullurReader::open(temp_file.path()).unwrap();
        assert_eq!(reader.metadata().architecture, "test");
        assert_eq!(reader.tensor_count(), 1);

        let data = reader.read_tensor("test").unwrap();
        assert_eq!(data.len(), 40);
        assert_eq!(data[0], 1);
    }
}
