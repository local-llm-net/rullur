//! Vulkan Buffer Management

use crate::{VulkanContext, VulkanError, VulkanResult};
use ash::vk;

/// Vulkan buffer
pub struct VulkanBuffer {
    buffer: vk::Buffer,
    memory: vk::DeviceMemory,
    size: usize,
}

impl VulkanBuffer {
    /// Allocate new buffer
    pub fn new(context: &VulkanContext, size: usize) -> VulkanResult<Self> {
        unsafe {
            let device = context.raw_device();

            // Create buffer
            let buffer_info = vk::BufferCreateInfo::builder()
                .size(size as u64)
                .usage(vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::TRANSFER_DST)
                .sharing_mode(vk::SharingMode::EXCLUSIVE);

            let buffer = device
                .create_buffer(&buffer_info, None)
                .map_err(|e| VulkanError::Buffer(format!("Failed to create buffer: {:?}", e)))?;

            // Get memory requirements
            let mem_requirements = device.get_buffer_memory_requirements(buffer);

            // Find memory type
            let mem_type_index = Self::find_memory_type(
                context,
                mem_requirements.memory_type_bits,
                vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
            )?;

            // Allocate memory
            let alloc_info = vk::MemoryAllocateInfo::builder()
                .allocation_size(mem_requirements.size)
                .memory_type_index(mem_type_index);

            let memory = device
                .allocate_memory(&alloc_info, None)
                .map_err(|e| VulkanError::Buffer(format!("Failed to allocate memory: {:?}", e)))?;

            // Bind buffer to memory
            device
                .bind_buffer_memory(buffer, memory, 0)
                .map_err(|e| VulkanError::Buffer(format!("Failed to bind buffer memory: {:?}", e)))?;

            Ok(Self { buffer, memory, size })
        }
    }

    /// Find suitable memory type
    fn find_memory_type(
        context: &VulkanContext,
        type_filter: u32,
        properties: vk::MemoryPropertyFlags,
    ) -> VulkanResult<u32> {
        unsafe {
            let mem_properties = context
                .raw_instance()
                .get_physical_device_memory_properties(context.physical_device());

            for i in 0..mem_properties.memory_type_count {
                if (type_filter & (1 << i)) != 0
                    && mem_properties.memory_types[i as usize]
                        .property_flags
                        .contains(properties)
                {
                    return Ok(i);
                }
            }

            Err(VulkanError::Buffer(
                "Failed to find suitable memory type".to_string(),
            ))
        }
    }

    /// Copy from host to device
    pub fn copy_from_host(&mut self, context: &VulkanContext, data: &[u8]) -> VulkanResult<()> {
        if data.len() > self.size {
            return Err(VulkanError::InvalidArgument(format!(
                "Data size {} exceeds buffer size {}",
                data.len(),
                self.size
            )));
        }

        unsafe {
            let device = context.raw_device();

            // Map memory
            let ptr = device
                .map_memory(self.memory, 0, self.size as u64, vk::MemoryMapFlags::empty())
                .map_err(|e| VulkanError::Buffer(format!("Failed to map memory: {:?}", e)))?;

            // Copy data
            std::ptr::copy_nonoverlapping(data.as_ptr(), ptr as *mut u8, data.len());

            // Unmap memory
            device.unmap_memory(self.memory);
        }

        Ok(())
    }

    /// Copy from device to host
    pub fn copy_to_host(&self, context: &VulkanContext, data: &mut [u8]) -> VulkanResult<()> {
        if data.len() > self.size {
            return Err(VulkanError::InvalidArgument(format!(
                "Destination size {} exceeds buffer size {}",
                data.len(),
                self.size
            )));
        }

        unsafe {
            let device = context.raw_device();

            // Map memory
            let ptr = device
                .map_memory(self.memory, 0, self.size as u64, vk::MemoryMapFlags::empty())
                .map_err(|e| VulkanError::Buffer(format!("Failed to map memory: {:?}", e)))?;

            // Copy data
            std::ptr::copy_nonoverlapping(ptr as *const u8, data.as_mut_ptr(), data.len());

            // Unmap memory
            device.unmap_memory(self.memory);
        }

        Ok(())
    }

    /// Get buffer size
    pub fn size(&self) -> usize {
        self.size
    }

    /// Get raw Vulkan buffer
    pub(crate) fn raw_buffer(&self) -> vk::Buffer {
        self.buffer
    }

    /// Destroy buffer (called in Drop)
    fn destroy(&mut self, device: &ash::Device) {
        unsafe {
            device.destroy_buffer(self.buffer, None);
            device.free_memory(self.memory, None);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore] // Requires Vulkan
    fn test_buffer_creation() {
        let ctx = VulkanContext::new(false).unwrap();
        let buffer = VulkanBuffer::new(&ctx, 1024);

        assert!(buffer.is_ok());
        assert_eq!(buffer.unwrap().size(), 1024);
    }

    #[test]
    #[ignore]
    fn test_buffer_copy() {
        let ctx = VulkanContext::new(false).unwrap();
        let mut buffer = VulkanBuffer::new(&ctx, 1024).unwrap();

        let data = vec![42u8; 1024];
        buffer.copy_from_host(&ctx, &data).unwrap();

        let mut result = vec![0u8; 1024];
        buffer.copy_to_host(&ctx, &mut result).unwrap();

        assert_eq!(data, result);
    }
}
