//! Vulkan Context and Device Management

use crate::{VulkanError, VulkanResult};
use ash::{vk, Entry, Device, Instance};
use std::ffi::CStr;
use std::sync::Arc;

/// Vulkan physical device info
#[derive(Clone)]
pub struct VulkanDevice {
    physical_device: vk::PhysicalDevice,
    properties: vk::PhysicalDeviceProperties,
    compute_queue_family: u32,
}

impl VulkanDevice {
    /// Get device name
    pub fn name(&self) -> String {
        unsafe {
            CStr::from_ptr(self.properties.device_name.as_ptr())
                .to_string_lossy()
                .into_owned()
        }
    }

    /// Get vendor name
    pub fn vendor_name(&self) -> String {
        match self.properties.vendor_id {
            0x1002 => "AMD".to_string(),
            0x10DE => "NVIDIA".to_string(),
            0x8086 => "Intel".to_string(),
            0x13B5 => "ARM".to_string(),
            0x5143 => "Qualcomm".to_string(),
            id => format!("Unknown (0x{:X})", id),
        }
    }

    /// Get API version
    pub fn api_version(&self) -> String {
        let major = vk::api_version_major(self.properties.api_version);
        let minor = vk::api_version_minor(self.properties.api_version);
        let patch = vk::api_version_patch(self.properties.api_version);
        format!("{}.{}.{}", major, minor, patch)
    }

    /// Get compute queue family index
    pub fn compute_queue_family(&self) -> u32 {
        self.compute_queue_family
    }
}

/// Vulkan command queue
pub struct VulkanQueue {
    queue: vk::Queue,
    family_index: u32,
}

impl VulkanQueue {
    /// Get raw Vulkan queue
    pub(crate) fn raw_queue(&self) -> vk::Queue {
        self.queue
    }

    /// Get queue family index
    pub fn family_index(&self) -> u32 {
        self.family_index
    }
}

/// Vulkan context
pub struct VulkanContext {
    entry: Entry,
    instance: Instance,
    physical_device_info: VulkanDevice,
    device: Device,
    queue: VulkanQueue,
    command_pool: vk::CommandPool,
}

impl VulkanContext {
    /// Create new Vulkan context
    pub fn new(enable_validation: bool) -> VulkanResult<Self> {
        unsafe {
            // Dynamically load Vulkan entry points. On hosts without a Vulkan
            // loader (most macOS dev boxes that lack MoltenVK), this returns
            // an error that propagates up as `VulkanError::Initialization`,
            // letting tests gate cleanly on device availability.
            let entry = Entry::load().map_err(|e| {
                VulkanError::Initialization(format!("Failed to load Vulkan: {:?}", e))
            })?;

            // Create instance
            let app_info = vk::ApplicationInfo::builder()
                .application_name(CStr::from_bytes_with_nul_unchecked(b"Rullur\0"))
                .application_version(vk::make_api_version(0, 1, 0, 0))
                .engine_name(CStr::from_bytes_with_nul_unchecked(b"Rullur\0"))
                .engine_version(vk::make_api_version(0, 1, 0, 0))
                .api_version(vk::API_VERSION_1_2);

            let mut enabled_layers = Vec::new();
            if enable_validation {
                enabled_layers.push(CStr::from_bytes_with_nul_unchecked(
                    b"VK_LAYER_KHRONOS_validation\0",
                ).as_ptr());
            }

            let instance_create_info = vk::InstanceCreateInfo::builder()
                .application_info(&app_info)
                .enabled_layer_names(&enabled_layers);

            let instance = entry
                .create_instance(&instance_create_info, None)
                .map_err(|e| VulkanError::Initialization(format!("Failed to create instance: {:?}", e)))?;

            // Select physical device (prefer discrete GPU)
            let physical_devices = instance
                .enumerate_physical_devices()
                .map_err(|e| VulkanError::Initialization(format!("Failed to enumerate devices: {:?}", e)))?;

            if physical_devices.is_empty() {
                return Err(VulkanError::NotAvailable);
            }

            let (physical_device, compute_queue_family) = Self::select_device(&instance, &physical_devices)?;

            let properties = instance.get_physical_device_properties(physical_device);

            let physical_device_info = VulkanDevice {
                physical_device,
                properties,
                compute_queue_family,
            };

            // Create logical device
            let queue_priorities = [1.0f32];
            let queue_create_info = vk::DeviceQueueCreateInfo::builder()
                .queue_family_index(compute_queue_family)
                .queue_priorities(&queue_priorities);

            let device_create_info = vk::DeviceCreateInfo::builder()
                .queue_create_infos(std::slice::from_ref(&queue_create_info));

            let device = instance
                .create_device(physical_device, &device_create_info, None)
                .map_err(|e| VulkanError::Device(format!("Failed to create device: {:?}", e)))?;

            // Get compute queue
            let queue = device.get_device_queue(compute_queue_family, 0);

            let queue_wrapper = VulkanQueue {
                queue,
                family_index: compute_queue_family,
            };

            // Create command pool
            let pool_create_info = vk::CommandPoolCreateInfo::builder()
                .queue_family_index(compute_queue_family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER);

            let command_pool = device
                .create_command_pool(&pool_create_info, None)
                .map_err(|e| VulkanError::Device(format!("Failed to create command pool: {:?}", e)))?;

            Ok(Self {
                entry,
                instance,
                physical_device_info,
                device,
                queue: queue_wrapper,
                command_pool,
            })
        }
    }

    /// Select best physical device for compute
    fn select_device(
        instance: &Instance,
        devices: &[vk::PhysicalDevice],
    ) -> VulkanResult<(vk::PhysicalDevice, u32)> {
        for &device in devices {
            unsafe {
                let properties = instance.get_physical_device_properties(device);
                let queue_families = instance.get_physical_device_queue_family_properties(device);

                // Find compute queue
                for (index, family) in queue_families.iter().enumerate() {
                    if family.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                        // Prefer discrete GPUs
                        if properties.device_type == vk::PhysicalDeviceType::DISCRETE_GPU {
                            return Ok((device, index as u32));
                        }
                    }
                }
            }
        }

        // Fallback: any device with compute queue
        for &device in devices {
            unsafe {
                let queue_families = instance.get_physical_device_queue_family_properties(device);

                for (index, family) in queue_families.iter().enumerate() {
                    if family.queue_flags.contains(vk::QueueFlags::COMPUTE) {
                        return Ok((device, index as u32));
                    }
                }
            }
        }

        Err(VulkanError::Device("No compute-capable device found".to_string()))
    }

    /// Get device name
    pub fn device_name(&self) -> String {
        self.physical_device_info.name()
    }

    /// Get vendor name
    pub fn vendor_name(&self) -> String {
        self.physical_device_info.vendor_name()
    }

    /// Get API version
    pub fn api_version(&self) -> String {
        self.physical_device_info.api_version()
    }

    /// Get compute queue count
    pub fn compute_queue_count(&self) -> u32 {
        1  // We currently use single compute queue
    }

    /// Get raw Vulkan device
    pub(crate) fn raw_device(&self) -> &Device {
        &self.device
    }

    /// Get raw instance
    pub(crate) fn raw_instance(&self) -> &Instance {
        &self.instance
    }

    /// Get physical device
    pub(crate) fn physical_device(&self) -> vk::PhysicalDevice {
        self.physical_device_info.physical_device
    }

    /// Get command pool
    pub(crate) fn command_pool(&self) -> vk::CommandPool {
        self.command_pool
    }

    /// Get queue
    pub fn queue(&self) -> &VulkanQueue {
        &self.queue
    }

    /// Get device info
    pub fn device_info(&self) -> &VulkanDevice {
        &self.physical_device_info
    }
}

impl Drop for VulkanContext {
    fn drop(&mut self) {
        unsafe {
            self.device.destroy_command_pool(self.command_pool, None);
            self.device.destroy_device(None);
            self.instance.destroy_instance(None);
        }
    }
}

unsafe impl Send for VulkanContext {}
unsafe impl Sync for VulkanContext {}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore] // Requires Vulkan
    fn test_vulkan_context_creation() {
        let ctx = VulkanContext::new(false);
        assert!(ctx.is_ok());

        if let Ok(context) = ctx {
            println!("Device: {}", context.device_name());
            println!("Vendor: {}", context.vendor_name());
            println!("API Version: {}", context.api_version());
        }
    }
}
