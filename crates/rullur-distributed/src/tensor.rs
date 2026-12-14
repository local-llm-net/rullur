//! Distributed tensor wrapper for collective operations

use ndarray::Array2;
use rullur_core::{DataType, Result, RullurError, TensorShape};
use serde::{Deserialize, Serialize};
use std::sync::Arc;

#[cfg(feature = "cuda")]
use cudarc::driver::CudaSlice;

/// Distributed tensor wrapper
///
/// Wraps raw tensor data with metadata needed for distributed operations.
/// This is a lightweight wrapper - the actual data can be on CPU or GPU.
#[derive(Debug, Clone)]
pub struct DistributedTensor {
    /// Tensor data (raw bytes)
    data: Arc<Vec<u8>>,

    /// Tensor shape
    shape: TensorShape,

    /// Device location (for optimization hints)
    device: Device,

    /// Optional GPU-resident buffer (CUDA only).
    /// When present and `device` is `Cuda`, collective ops skip H<->D copies.
    #[cfg(feature = "cuda")]
    cuda_slice: Option<CudaSlice<f32>>,
}

/// Device location for tensor
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Device {
    /// CPU memory
    Cpu,

    /// GPU memory (device ID)
    Cuda(usize),

    /// Metal GPU (device ID)
    Metal(usize),
}

impl DistributedTensor {
    /// Create a new distributed tensor from raw data
    pub fn new(data: Vec<u8>, shape: TensorShape, device: Device) -> Self {
        Self {
            data: Arc::new(data),
            shape,
            device,
            #[cfg(feature = "cuda")]
            cuda_slice: None,
        }
    }

    /// Create from f32 slice
    pub fn from_f32(data: &[f32], shape: TensorShape, device: Device) -> Self {
        let bytes = data.iter().flat_map(|&x| x.to_le_bytes()).collect();

        Self::new(bytes, shape, device)
    }

    /// Create empty tensor with given shape
    pub fn zeros(shape: TensorShape, device: Device) -> Self {
        let size_bytes = shape.size_bytes();
        let data = vec![0u8; size_bytes];
        Self::new(data, shape, device)
    }

    /// Get raw data as bytes
    pub fn as_bytes(&self) -> &[u8] {
        &self.data
    }

    /// Get mutable raw data (creates a copy if shared)
    pub fn as_bytes_mut(&mut self) -> &mut Vec<u8> {
        Arc::make_mut(&mut self.data)
    }

    /// Get tensor shape
    pub fn shape(&self) -> &TensorShape {
        &self.shape
    }

    /// Get device location
    pub fn device(&self) -> Device {
        self.device
    }

    /// Take the CUDA slice buffer (if present).
    #[cfg(feature = "cuda")]
    pub fn take_cuda_slice(&mut self) -> Option<CudaSlice<f32>> {
        self.cuda_slice.take()
    }

    /// Set the CUDA slice buffer.
    #[cfg(feature = "cuda")]
    pub fn set_cuda_slice(&mut self, slice: CudaSlice<f32>) {
        self.cuda_slice = Some(slice);
    }

    /// Get a reference to the CUDA slice buffer.
    #[cfg(feature = "cuda")]
    pub fn cuda_slice(&self) -> Option<&CudaSlice<f32>> {
        self.cuda_slice.as_ref()
    }

    /// Get data type
    pub fn dtype(&self) -> DataType {
        self.shape.dtype
    }

    /// Get number of elements
    pub fn numel(&self) -> usize {
        self.shape.dims.iter().product()
    }

    /// Get size in bytes
    pub fn size_bytes(&self) -> usize {
        self.data.len()
    }

    /// Convert to f32 slice
    pub fn as_f32(&self) -> Result<Vec<f32>> {
        if self.shape.dtype != DataType::F32 {
            return Err(RullurError::Backend(format!(
                "Expected F32 tensor, got {:?}",
                self.shape.dtype
            )));
        }

        let values = self
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        Ok(values)
    }

    /// Convert to mutable f32 slice
    pub fn as_f32_mut(&mut self) -> Result<&mut [f32]> {
        if self.shape.dtype != DataType::F32 {
            return Err(RullurError::Backend(format!(
                "Expected F32 tensor, got {:?}",
                self.shape.dtype
            )));
        }

        let bytes = Arc::make_mut(&mut self.data);
        let num_f32s = bytes.len() / 4;
        if !bytes.len().is_multiple_of(4) {
            return Err(RullurError::Backend(
                "Tensor data size is not a multiple of 4 bytes".to_string(),
            ));
        }

        let ptr = bytes.as_mut_ptr() as *mut f32;
        Ok(unsafe { std::slice::from_raw_parts_mut(ptr, num_f32s) })
    }

    /// Convert to usize slice (for token IDs)
    pub fn as_usize(&self) -> Result<Vec<usize>> {
        // Support both INT8 and F32 for token IDs
        match self.shape.dtype {
            DataType::INT8 => {
                let values = self.data.iter().map(|&b| b as usize).collect();
                Ok(values)
            }
            DataType::F32 => {
                // Treat F32 as token IDs (cast to usize)
                let values = self
                    .data
                    .as_chunks::<4>()
                    .0
                    .iter()
                    .map(|chunk| {
                        let f = f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
                        f as usize
                    })
                    .collect();
                Ok(values)
            }
            _ => Err(RullurError::Backend(format!(
                "Cannot convert {:?} to usize",
                self.shape.dtype
            ))),
        }
    }

    /// Clone data (deep copy)
    pub fn clone_data(&self) -> Vec<u8> {
        (*self.data).clone()
    }

    /// Reshape tensor (must preserve total size)
    pub fn reshape(&self, new_shape: TensorShape) -> Result<Self> {
        if new_shape.size_bytes() != self.size_bytes() {
            return Err(RullurError::Backend(format!(
                "Cannot reshape: size mismatch ({} vs {} bytes)",
                new_shape.size_bytes(),
                self.size_bytes()
            )));
        }

        Ok(Self {
            data: Arc::clone(&self.data),
            shape: new_shape,
            device: self.device,
            #[cfg(feature = "cuda")]
            cuda_slice: None,
        })
    }

    /// Move tensor to different device (conceptual, actual impl would copy)
    pub fn to_device(&self, device: Device) -> Self {
        Self {
            data: Arc::clone(&self.data),
            shape: self.shape.clone(),
            device,
            #[cfg(feature = "cuda")]
            cuda_slice: None,
        }
    }

    /// Check if two tensors have compatible shapes for element-wise operations
    pub fn is_compatible(&self, other: &DistributedTensor) -> bool {
        self.shape.dims == other.shape.dims && self.shape.dtype == other.shape.dtype
    }

    /// Convert to ndarray Array2 (only for 2D F32 tensors)
    pub fn to_array2_f32(&self) -> Result<Array2<f32>> {
        if self.shape.dtype != DataType::F32 {
            return Err(RullurError::Backend(format!(
                "Expected F32 tensor, got {:?}",
                self.shape.dtype
            )));
        }

        if self.shape.dims.len() != 2 {
            return Err(RullurError::Backend(format!(
                "Expected 2D tensor, got {:?}D",
                self.shape.dims.len()
            )));
        }

        let rows = self.shape.dims[0];
        let cols = self.shape.dims[1];

        let values: Vec<f32> = self
            .data
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
            .collect();

        Array2::from_shape_vec((rows, cols), values)
            .map_err(|e| RullurError::Backend(format!("Failed to create Array2: {}", e)))
    }

    /// Create from ndarray Array2
    pub fn from_array2_f32(array: &Array2<f32>, device: Device) -> Self {
        let shape = TensorShape::new(vec![array.nrows(), array.ncols()], DataType::F32);

        let bytes: Vec<u8> = array.iter().flat_map(|&x| x.to_le_bytes()).collect();

        Self::new(bytes, shape, device)
    }

    /// Get as ndarray view (zero-copy for 2D F32 tensors)
    ///
    /// Note: This creates a view but requires proper alignment and lifetime management.
    /// For simplicity, we use to_array2_f32() which copies data.
    pub fn view_array2_f32(&self) -> Result<Array2<f32>> {
        // For now, just delegate to to_array2_f32
        // A true zero-copy view would require careful lifetime management
        self.to_array2_f32()
    }

    /// Serialize to bytes (for network transmission)
    pub fn serialize(&self) -> Result<Vec<u8>> {
        let mut buffer = Vec::new();

        // Serialize shape info
        let shape_bytes = bincode::serialize(&self.shape)
            .map_err(|e| RullurError::Backend(format!("Serialization error: {}", e)))?;

        // Write shape length (u32)
        buffer.extend_from_slice(&(shape_bytes.len() as u32).to_le_bytes());

        // Write shape data
        buffer.extend_from_slice(&shape_bytes);

        // Write tensor data
        buffer.extend_from_slice(&self.data);

        Ok(buffer)
    }

    /// Deserialize from bytes
    pub fn deserialize(bytes: &[u8], device: Device) -> Result<Self> {
        if bytes.len() < 4 {
            return Err(RullurError::Backend(
                "Invalid serialized tensor".to_string(),
            ));
        }

        // Read shape length
        let shape_len = u32::from_le_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;

        if bytes.len() < 4 + shape_len {
            return Err(RullurError::Backend(
                "Invalid serialized tensor".to_string(),
            ));
        }

        // Deserialize shape
        let shape: TensorShape = bincode::deserialize(&bytes[4..4 + shape_len])
            .map_err(|e| RullurError::Backend(format!("Deserialization error: {}", e)))?;

        // Extract tensor data
        let data = bytes[4 + shape_len..].to_vec();

        Ok(Self {
            data: Arc::new(data),
            shape,
            device,
            #[cfg(feature = "cuda")]
            cuda_slice: None,
        })
    }
}

impl Device {
    /// Check if device is GPU
    pub fn is_gpu(&self) -> bool {
        matches!(self, Device::Cuda(_) | Device::Metal(_))
    }

    /// Check if device is CPU
    pub fn is_cpu(&self) -> bool {
        matches!(self, Device::Cpu)
    }

    /// Check if device is CUDA
    pub fn is_cuda(&self) -> bool {
        matches!(self, Device::Cuda(_))
    }

    /// Get device ID (for GPUs)
    pub fn id(&self) -> Option<usize> {
        match self {
            Device::Cuda(id) | Device::Metal(id) => Some(*id),
            Device::Cpu => None,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_tensor_creation() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0];
        let shape = TensorShape::new(vec![2, 2], DataType::F32);
        let tensor = DistributedTensor::from_f32(&data, shape, Device::Cpu);

        assert_eq!(tensor.numel(), 4);
        assert_eq!(tensor.size_bytes(), 16);
        assert_eq!(tensor.device(), Device::Cpu);
    }

    #[test]
    fn test_tensor_zeros() {
        let shape = TensorShape::new(vec![3, 4], DataType::F32);
        let tensor = DistributedTensor::zeros(shape, Device::Cpu);

        assert_eq!(tensor.numel(), 12);
        assert_eq!(tensor.size_bytes(), 48);
        assert!(tensor.as_bytes().iter().all(|&b| b == 0));
    }

    #[test]
    fn test_tensor_conversion() {
        let data = vec![1.0f32, 2.0, 3.0];
        let shape = TensorShape::new(vec![3], DataType::F32);
        let tensor = DistributedTensor::from_f32(&data, shape, Device::Cpu);

        let recovered = tensor.as_f32().unwrap();
        assert_eq!(recovered, vec![1.0, 2.0, 3.0]);
    }

    #[test]
    fn test_tensor_reshape() {
        let data = vec![1.0f32, 2.0, 3.0, 4.0, 5.0, 6.0];
        let shape = TensorShape::new(vec![2, 3], DataType::F32);
        let tensor = DistributedTensor::from_f32(&data, shape, Device::Cpu);

        let reshaped = tensor
            .reshape(TensorShape::new(vec![3, 2], DataType::F32))
            .unwrap();

        assert_eq!(reshaped.shape().dims, vec![3, 2]);
        assert_eq!(reshaped.numel(), 6);
    }

    #[test]
    fn test_tensor_serialization() {
        let data = vec![1.0f32, 2.0, 3.0];
        let shape = TensorShape::new(vec![3], DataType::F32);
        let tensor = DistributedTensor::from_f32(&data, shape.clone(), Device::Cpu);

        let serialized = tensor.serialize().unwrap();
        let deserialized = DistributedTensor::deserialize(&serialized, Device::Cpu).unwrap();

        assert_eq!(deserialized.shape().dims, tensor.shape().dims);
        assert_eq!(deserialized.as_f32().unwrap(), tensor.as_f32().unwrap());
    }

    #[test]
    fn test_device_methods() {
        assert!(Device::Cpu.is_cpu());
        assert!(!Device::Cpu.is_gpu());

        assert!(Device::Cuda(0).is_gpu());
        assert!(!Device::Cuda(0).is_cpu());

        assert_eq!(Device::Cuda(2).id(), Some(2));
        assert_eq!(Device::Cpu.id(), None);
    }

    #[test]
    fn test_compatibility() {
        let shape1 = TensorShape::new(vec![2, 3], DataType::F32);
        let shape2 = TensorShape::new(vec![2, 3], DataType::F32);
        let shape3 = TensorShape::new(vec![3, 2], DataType::F32);

        let tensor1 = DistributedTensor::zeros(shape1, Device::Cpu);
        let tensor2 = DistributedTensor::zeros(shape2, Device::Cpu);
        let tensor3 = DistributedTensor::zeros(shape3, Device::Cpu);

        assert!(tensor1.is_compatible(&tensor2));
        assert!(!tensor1.is_compatible(&tensor3));
    }
}
