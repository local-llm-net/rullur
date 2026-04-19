//! Memory-mapped reader for zero-copy .rullur access

use crate::format::*;
use crate::{Error, Result};
use memmap2::Mmap;
use std::fs::File;
use std::marker::PhantomData;
use std::path::Path;

/// Memory-mapped reader for zero-copy access to .rullur files
pub struct MmapRullurReader {
    mmap: Mmap,
    archive_offset: usize,
    archive_size: usize,
    _phantom: PhantomData<RullurArchive>,
}

impl MmapRullurReader {
    /// Open a .rullur file with memory mapping
    pub fn open<P: AsRef<Path>>(path: P) -> Result<Self> {
        let file = File::open(path)?;
        let mmap = unsafe { Mmap::map(&file)? };

        // Validate magic
        if mmap.len() < 8 {
            return Err(Error::Other("File too small".to_string()));
        }
        let magic: [u8; 8] = mmap[0..8].try_into().unwrap();
        if magic != MAGIC {
            return Err(Error::InvalidMagic(magic));
        }

        // Read version
        let major = u16::from_le_bytes([mmap[8], mmap[9]]);
        let minor = u16::from_le_bytes([mmap[10], mmap[11]]);
        if major != CURRENT_VERSION.major {
            return Err(Error::UnsupportedVersion { major, minor });
        }

        // Read archive size
        let archive_size = u64::from_le_bytes([
            mmap[12], mmap[13], mmap[14], mmap[15], mmap[16], mmap[17], mmap[18], mmap[19],
        ]) as usize;

        // Calculate archive offset with alignment padding
        let base_offset = 20u64; // After magic (8) + version (4) + size (8)
        let align_padding = calculate_padding(base_offset, 8);
        let archive_offset = (base_offset + align_padding) as usize;

        // Validate archive
        let archive_bytes = &mmap[archive_offset..archive_offset + archive_size];
        rkyv::check_archived_root::<RullurArchive>(archive_bytes)
            .map_err(|e| Error::ValidationError(e.to_string()))?;

        Ok(Self {
            mmap,
            archive_offset,
            archive_size,
            _phantom: PhantomData,
        })
    }

    /// Get the archived metadata (zero-copy)
    pub fn metadata(&self) -> &rkyv::Archived<RullurMetadata> {
        let archive_bytes =
            &self.mmap[self.archive_offset..self.archive_offset + self.archive_size];
        let archive = unsafe { rkyv::archived_root::<RullurArchive>(archive_bytes) };
        &archive.metadata
    }

    /// Get a zero-copy view of a tensor by name
    pub fn get_tensor(&self, name: &str) -> Result<TensorView<'_>> {
        let hash = hash_name(name);
        let archive_bytes =
            &self.mmap[self.archive_offset..self.archive_offset + self.archive_size];
        let archive = unsafe { rkyv::archived_root::<RullurArchive>(archive_bytes) };

        let idx = archive
            .tensor_index
            .get(&hash)
            .ok_or_else(|| Error::TensorNotFound(name.to_string()))?;

        let tensor_metadata = &archive.tensors[*idx as usize];

        let offset = tensor_metadata.offset as usize;
        let size = tensor_metadata.size as usize;

        let data = &self.mmap[offset..offset + size];

        // Verify checksum
        let checksum = xxhash_rust::xxh3::xxh3_64(data);
        if checksum != tensor_metadata.checksum {
            return Err(Error::ChecksumMismatch {
                expected: tensor_metadata.checksum,
                actual: checksum,
            });
        }

        Ok(TensorView {
            data,
            metadata: tensor_metadata,
        })
    }

    /// Get a tensor by hash (faster if hash is precomputed)
    pub fn get_tensor_by_hash(&self, hash: u64) -> Result<TensorView<'_>> {
        let archive_bytes =
            &self.mmap[self.archive_offset..self.archive_offset + self.archive_size];
        let archive = unsafe { rkyv::archived_root::<RullurArchive>(archive_bytes) };

        let idx = archive
            .tensor_index
            .get(&hash)
            .ok_or_else(|| Error::TensorNotFound(format!("{:x}", hash)))?;

        let tensor_metadata = &archive.tensors[*idx as usize];

        let offset = tensor_metadata.offset as usize;
        let size = tensor_metadata.size as usize;
        let data = &self.mmap[offset..offset + size];

        Ok(TensorView {
            data,
            metadata: tensor_metadata,
        })
    }

    /// Get the number of tensors
    pub fn tensor_count(&self) -> usize {
        let archive_bytes =
            &self.mmap[self.archive_offset..self.archive_offset + self.archive_size];
        let archive = unsafe { rkyv::archived_root::<RullurArchive>(archive_bytes) };
        archive.tensors.len()
    }

    /// Get all tensor names
    pub fn tensor_names(&self) -> Vec<String> {
        let archive_bytes =
            &self.mmap[self.archive_offset..self.archive_offset + self.archive_size];
        let archive = unsafe { rkyv::archived_root::<RullurArchive>(archive_bytes) };
        archive
            .tensors
            .iter()
            .map(|t| t.name.as_str().to_string())
            .collect()
    }
}

/// Zero-copy view of a tensor
pub struct TensorView<'a> {
    data: &'a [u8],
    metadata: &'a rkyv::Archived<TensorMetadata>,
}

impl<'a> TensorView<'a> {
    /// Get the raw tensor data bytes
    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    /// Get the tensor shape
    pub fn shape(&self) -> Vec<usize> {
        self.metadata.shape.iter().map(|&x| x as usize).collect()
    }

    /// Get the data type
    pub fn dtype(&self) -> DataType {
        // RKYV archived enums can be converted
        match self.metadata.dtype {
            rkyv::Archived::<DataType>::F32 => DataType::F32,
            rkyv::Archived::<DataType>::F16 => DataType::F16,
            rkyv::Archived::<DataType>::BF16 => DataType::BF16,
            rkyv::Archived::<DataType>::INT8 => DataType::INT8,
            rkyv::Archived::<DataType>::INT4 => DataType::INT4,
            rkyv::Archived::<DataType>::NF4 => DataType::NF4,
            rkyv::Archived::<DataType>::TQ4 => DataType::TQ4,
            rkyv::Archived::<DataType>::TQ3 => DataType::TQ3,
        }
    }

    /// Cast data to f32 slice (unsafe, caller must ensure dtype is F32)
    pub fn as_f32_slice(&self) -> Result<&'a [f32]> {
        if self.dtype() != DataType::F32 {
            return Err(Error::Other("Tensor is not F32".to_string()));
        }
        Ok(unsafe {
            std::slice::from_raw_parts(self.data.as_ptr() as *const f32, self.data.len() / 4)
        })
    }

    /// Cast data to i8 slice (unsafe, caller must ensure dtype is INT8)
    pub fn as_i8_slice(&self) -> Result<&'a [i8]> {
        if self.dtype() != DataType::INT8 {
            return Err(Error::Other("Tensor is not INT8".to_string()));
        }
        Ok(unsafe { std::slice::from_raw_parts(self.data.as_ptr() as *const i8, self.data.len()) })
    }

    /// Get size in bytes
    pub fn size_bytes(&self) -> usize {
        self.data.len()
    }

    /// Get tensor name
    pub fn name(&self) -> &str {
        self.metadata.name.as_str()
    }

    /// Get quantization metadata if present
    pub fn quantization(&self) -> Option<&rkyv::Archived<QuantizationMetadata>> {
        self.metadata.quantization.as_ref()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::writer::RullurWriter;
    use tempfile::NamedTempFile;

    #[test]
    fn test_mmap_reader() {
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

            let data: Vec<u8> = (0..40).map(|i| i as u8).collect();
            writer
                .add_tensor("test", &data, &[10], DataType::F32)
                .unwrap();
            writer.finalize().unwrap();
        }

        // Memory-map and read
        let reader = MmapRullurReader::open(temp_file.path()).unwrap();
        assert_eq!(reader.metadata().architecture.as_str(), "test");
        assert_eq!(reader.tensor_count(), 1);

        let tensor = reader.get_tensor("test").unwrap();
        assert_eq!(tensor.shape(), vec![10]);
        assert_eq!(tensor.dtype(), DataType::F32);
        assert_eq!(tensor.size_bytes(), 40);
        assert_eq!(tensor.data()[0], 0);
        assert_eq!(tensor.data()[39], 39);
    }

    #[test]
    fn test_zero_copy_access() {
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

            // Create float data
            let floats: Vec<f32> = (0..10).map(|i| i as f32).collect();
            let bytes: Vec<u8> = floats.iter().flat_map(|&f| f.to_le_bytes()).collect();

            writer
                .add_tensor("floats", &bytes, &[10], DataType::F32)
                .unwrap();
            writer.finalize().unwrap();
        }

        // Memory-map and read as f32 slice
        let reader = MmapRullurReader::open(temp_file.path()).unwrap();
        let tensor = reader.get_tensor("floats").unwrap();
        let floats = tensor.as_f32_slice().unwrap();

        assert_eq!(floats.len(), 10);
        assert_eq!(floats[0], 0.0);
        assert_eq!(floats[5], 5.0);
        assert_eq!(floats[9], 9.0);
    }
}
