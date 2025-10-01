//! Metal Context and Device Management

use crate::{MetalError, MetalResult};
use metal::{Device, MTLResourceOptions, CommandQueue, Library, CompileOptions};
use std::sync::Arc;

/// Metal device wrapper
#[derive(Clone)]
pub struct MetalDevice {
    device: Device,
}

impl MetalDevice {
    /// Get the default Metal device (Apple Silicon GPU)
    pub fn new() -> MetalResult<Self> {
        let device = Device::system_default()
            .ok_or(MetalError::NotAvailable)?;

        Ok(Self { device })
    }

    /// Get device name
    pub fn name(&self) -> String {
        self.device.name().to_string()
    }

    /// Check if device supports family (Apple Silicon features)
    pub fn supports_family(&self, family: metal::MTLGPUFamily) -> bool {
        self.device.supports_family(family)
    }

    /// Get max buffer size
    pub fn max_buffer_length(&self) -> u64 {
        self.device.max_buffer_length()
    }

    /// Get recommended max working set size
    pub fn recommended_max_working_set_size(&self) -> u64 {
        self.device.recommended_max_working_set_size()
    }

    /// Check if unified memory is supported (always true on Apple Silicon)
    pub fn has_unified_memory(&self) -> bool {
        self.device.has_unified_memory()
    }

    /// Get raw Metal device
    pub(crate) fn raw_device(&self) -> &Device {
        &self.device
    }
}

impl Default for MetalDevice {
    fn default() -> Self {
        Self::new().expect("Metal not available")
    }
}

/// Metal command queue
#[derive(Clone)]
pub struct MetalQueue {
    queue: CommandQueue,
}

impl MetalQueue {
    /// Create new command queue
    pub fn new(device: &MetalDevice) -> Self {
        let queue = device.device.new_command_queue();
        Self { queue }
    }

    /// Get raw Metal command queue
    pub(crate) fn raw_queue(&self) -> &CommandQueue {
        &self.queue
    }
}

/// Metal library (compiled shaders)
pub struct MetalLibrary {
    library: Library,
}

impl MetalLibrary {
    /// Load library from source code
    pub fn from_source(device: &MetalDevice, source: &str) -> MetalResult<Self> {
        let options = CompileOptions::new();

        let library = device
            .device
            .new_library_with_source(source, &options)
            .map_err(|e| MetalError::Kernel(format!("Failed to compile shader: {}", e)))?;

        Ok(Self { library })
    }

    /// Load library from file
    pub fn from_file(device: &MetalDevice, path: &str) -> MetalResult<Self> {
        let library = device
            .device
            .new_library_with_file(path)
            .map_err(|e| MetalError::Kernel(format!("Failed to load library: {}", e)))?;

        Ok(Self { library })
    }

    /// Get raw Metal library
    pub(crate) fn raw_library(&self) -> &Library {
        &self.library
    }
}

/// Metal context with device, queue, and shader library
pub struct MetalContext {
    device: Arc<MetalDevice>,
    queue: Arc<MetalQueue>,
    library: Option<Arc<MetalLibrary>>,
}

impl MetalContext {
    /// Create new Metal context
    pub fn new() -> MetalResult<Self> {
        let device = Arc::new(MetalDevice::new()?);
        let queue = Arc::new(MetalQueue::new(&device));

        Ok(Self {
            device,
            queue,
            library: None,
        })
    }

    /// Load shader library from source
    pub fn load_library_from_source(&mut self, source: &str) -> MetalResult<()> {
        let library = MetalLibrary::from_source(&self.device, source)?;
        self.library = Some(Arc::new(library));
        Ok(())
    }

    /// Load shader library from embedded default
    pub fn load_default_library(&mut self) -> MetalResult<()> {
        // Include compiled Metal library (generated at build time)
        let source = include_str!("../shaders/kernels.metal");
        self.load_library_from_source(source)
    }

    /// Get device
    pub fn device(&self) -> Arc<MetalDevice> {
        self.device.clone()
    }

    /// Get command queue
    pub fn queue(&self) -> Arc<MetalQueue> {
        self.queue.clone()
    }

    /// Get shader library
    pub fn library(&self) -> Option<Arc<MetalLibrary>> {
        self.library.clone()
    }

    /// Get device name
    pub fn device_name(&self) -> String {
        self.device.name()
    }

    /// Get max buffer size
    pub fn max_buffer_size(&self) -> u64 {
        self.device.max_buffer_length()
    }

    /// Check Apple Silicon generation
    pub fn chip_generation(&self) -> ChipGeneration {
        let name = self.device_name();

        if name.contains("M4") {
            ChipGeneration::M4
        } else if name.contains("M3") {
            ChipGeneration::M3
        } else if name.contains("M2") {
            ChipGeneration::M2
        } else if name.contains("M1") {
            ChipGeneration::M1
        } else if name.contains("A17") {
            ChipGeneration::A17
        } else if name.contains("A16") {
            ChipGeneration::A16
        } else {
            ChipGeneration::Unknown
        }
    }

    /// Get expected performance tier
    pub fn performance_tier(&self) -> PerformanceTier {
        match self.chip_generation() {
            ChipGeneration::M4 => PerformanceTier::UltraHigh,
            ChipGeneration::M3 => PerformanceTier::High,
            ChipGeneration::M2 => PerformanceTier::Medium,
            ChipGeneration::M1 => PerformanceTier::Medium,
            ChipGeneration::A17 => PerformanceTier::Medium,
            ChipGeneration::A16 => PerformanceTier::Low,
            ChipGeneration::Unknown => PerformanceTier::Unknown,
        }
    }
}

impl Default for MetalContext {
    fn default() -> Self {
        Self::new().expect("Metal not available")
    }
}

/// Apple Silicon chip generation
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ChipGeneration {
    M1,
    M2,
    M3,
    M4,
    A16,
    A17,
    Unknown,
}

impl ChipGeneration {
    /// Get peak TFLOPS for FP16
    pub fn peak_tflops_fp16(&self) -> f32 {
        match self {
            ChipGeneration::M4 => 28.0,      // M4 Max estimate
            ChipGeneration::M3 => 24.0,      // M3 Max
            ChipGeneration::M2 => 15.0,      // M2 Max
            ChipGeneration::M1 => 11.0,      // M1 Max
            ChipGeneration::A17 => 3.5,      // A17 Pro
            ChipGeneration::A16 => 2.5,      // A16
            ChipGeneration::Unknown => 1.0,
        }
    }

    /// Get GPU core count (max variant)
    pub fn gpu_cores(&self) -> usize {
        match self {
            ChipGeneration::M4 => 40,  // M4 Max
            ChipGeneration::M3 => 40,  // M3 Max
            ChipGeneration::M2 => 38,  // M2 Max
            ChipGeneration::M1 => 32,  // M1 Max
            ChipGeneration::A17 => 6,  // A17 Pro
            ChipGeneration::A16 => 5,  // A16
            ChipGeneration::Unknown => 0,
        }
    }
}

/// Performance tier for Metal devices
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PerformanceTier {
    UltraHigh,  // M4 series
    High,       // M3 series
    Medium,     // M1/M2, A17
    Low,        // A16 and below
    Unknown,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_metal_device_creation() {
        let device = MetalDevice::new();
        assert!(device.is_ok());

        if let Ok(dev) = device {
            println!("Metal Device: {}", dev.name());
            assert!(dev.has_unified_memory());
        }
    }

    #[test]
    fn test_metal_context() {
        let ctx = MetalContext::new();
        assert!(ctx.is_ok());

        if let Ok(context) = ctx {
            println!("Chip Generation: {:?}", context.chip_generation());
            println!("Performance Tier: {:?}", context.performance_tier());
            println!("Max Buffer: {} bytes", context.max_buffer_size());
        }
    }
}
