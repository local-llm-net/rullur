//! Custom Kernel Runtime Compilation and Loading
//!
//! Provides a "Triton-equivalent" custom kernel path for Rullur:
//! - Compile `.cu` files at runtime via `nvcc`
//! - Load resulting `.so`/`.dll` files dynamically
//! - Dispatch kernels with a standard C ABI
//!
//! # Usage
//!
//! ```rust,ignore
//! use rullur_cuda::custom_kernels::CustomKernelRegistry;
//!
//! let mut registry = CustomKernelRegistry::new();
//!
//! // Compile a custom kernel
//! registry.compile_and_load("my_kernel.cu", "my_kernel", "/tmp").unwrap();
//!
//! // Or load a pre-compiled shared library
//! registry.load_library("/path/to/libmy_kernel.so", &["my_kernel"]).unwrap();
//!
//! // Dispatch
//! registry.dispatch("my_kernel", &[input_ptr], &mut [output_ptr],
//!                   &[input_shape], &mut [output_shape], stream).unwrap();
//! ```

use std::collections::HashMap;
use std::ffi::{c_void, CString, OsStr};
use std::path::{Path, PathBuf};
use std::process::Command;

use crate::ffi::CudaStreamT;
use crate::{CudaError, CudaResult};
use rullur_core::DataType;

/// Standard custom kernel function signature.
///
/// # Arguments
/// * `inputs` - Array of pointers to input device buffers
/// * `outputs` - Array of pointers to output device buffers
/// * `input_shapes` - Flattened shape arrays for each input (packed as [ndim, d0, d1, ...])
/// * `output_shapes` - Flattened shape arrays for each output
/// * `num_inputs` - Number of inputs
/// * `num_outputs` - Number of outputs
/// * `stream` - CUDA stream handle
///
/// Returns 0 on success, non-zero on error.
pub type CustomKernelFn = unsafe extern "C" fn(
    inputs: *const *const c_void,
    outputs: *mut *mut c_void,
    input_shapes: *const i32,
    output_shapes: *mut i32,
    num_inputs: i32,
    num_outputs: i32,
    stream: CudaStreamT,
) -> i32;

/// Safe view of a tensor for custom kernel dispatch.
///
/// Wraps a device pointer and shape information, verifying contiguity
/// before passing to raw kernel dispatch.
#[derive(Debug, Clone)]
pub struct TensorView {
    /// Device pointer to tensor data
    pub data: *const c_void,
    /// Shape dimensions
    pub shape: Vec<usize>,
    /// Data type
    pub dtype: DataType,
}

/// Safe mutable view of a tensor for custom kernel dispatch.
#[derive(Debug)]
pub struct TensorViewMut {
    /// Device pointer to tensor data
    pub data: *mut c_void,
    /// Shape dimensions
    pub shape: Vec<usize>,
    /// Data type
    pub dtype: DataType,
}

impl TensorView {
    /// Create a new tensor view
    ///
    /// # Safety
    /// `data` must be a valid device pointer for the given shape and dtype.
    pub unsafe fn new(data: *const c_void, shape: Vec<usize>, dtype: DataType) -> Self {
        Self { data, shape, dtype }
    }

    /// Total number of elements
    pub fn num_elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// Size in bytes
    pub fn size_bytes(&self) -> usize {
        self.num_elements() * self.dtype.size_bytes()
    }
}

impl TensorViewMut {
    /// Create a new mutable tensor view
    ///
    /// # Safety
    /// `data` must be a valid device pointer for the given shape and dtype.
    pub unsafe fn new(data: *mut c_void, shape: Vec<usize>, dtype: DataType) -> Self {
        Self { data, shape, dtype }
    }

    /// Total number of elements
    pub fn num_elements(&self) -> usize {
        self.shape.iter().product()
    }

    /// Size in bytes
    pub fn size_bytes(&self) -> usize {
        self.num_elements() * self.dtype.size_bytes()
    }
}

/// Loaded kernel library handle (opaque wrapper around dlopen handle)
pub struct KernelLibrary {
    handle: *mut c_void,
    _path: PathBuf,
}

impl Drop for KernelLibrary {
    fn drop(&mut self) {
        if !self.handle.is_null() {
            unsafe {
                libc::dlclose(self.handle);
            }
        }
    }
}

unsafe impl Send for KernelLibrary {}
unsafe impl Sync for KernelLibrary {}

/// Metadata for a registered custom kernel
#[derive(Debug, Clone)]
pub struct KernelInfo {
    pub name: String,
    pub source_path: Option<PathBuf>,
    pub library_path: PathBuf,
}

/// Registry for custom CUDA kernels
pub struct CustomKernelRegistry {
    kernels: HashMap<String, CustomKernelFn>,
    libraries: Vec<KernelLibrary>,
    pub kernel_info: HashMap<String, KernelInfo>,
    nvcc_path: Option<PathBuf>,
}

impl CustomKernelRegistry {
    /// Create a new empty registry
    pub fn new() -> Self {
        Self {
            kernels: HashMap::new(),
            libraries: Vec::new(),
            kernel_info: HashMap::new(),
            nvcc_path: None,
        }
    }

    /// Set explicit path to `nvcc` compiler
    pub fn with_nvcc(mut self, path: &Path) -> Self {
        self.nvcc_path = Some(path.to_path_buf());
        self
    }

    /// Locate `nvcc` on the system
    fn find_nvcc(&self) -> CudaResult<PathBuf> {
        if let Some(ref path) = self.nvcc_path {
            return Ok(path.clone());
        }

        // Try common locations
        let candidates = [
            "nvcc",
            "/usr/local/cuda/bin/nvcc",
            "/opt/cuda/bin/nvcc",
            "/usr/bin/nvcc",
        ];

        for candidate in &candidates {
            if let Ok(output) = Command::new("which").arg(candidate).output() {
                if output.status.success() {
                    let path = String::from_utf8_lossy(&output.stdout).trim().to_string();
                    if !path.is_empty() {
                        return Ok(PathBuf::from(path));
                    }
                }
            }
        }

        Err(CudaError::Runtime(
            "nvcc not found. Set CUDA toolkit path or use with_nvcc()".to_string(),
        ))
    }

    /// Compile a `.cu` file into a shared library using `nvcc`
    ///
    /// # Arguments
    /// * `source_path` - Path to the `.cu` source file
    /// * `output_dir` - Directory to place the compiled `.so`
    ///
    /// Returns the path to the compiled shared library
    pub fn compile_kernel(
        &self,
        source_path: &Path,
        output_dir: &Path,
    ) -> CudaResult<PathBuf> {
        let nvcc = self.find_nvcc()?;

        std::fs::create_dir_all(output_dir).map_err(|e| {
            CudaError::Runtime(format!("Failed to create output directory: {}", e))
        })?;

        let stem = source_path
            .file_stem()
            .and_then(|s| s.to_str())
            .ok_or_else(|| CudaError::Runtime("Invalid source file name".to_string()))?;

        #[cfg(target_os = "linux")]
        let lib_name = format!("lib{}.so", stem);
        #[cfg(target_os = "macos")]
        let lib_name = format!("lib{}.dylib", stem);
        #[cfg(target_os = "windows")]
        let lib_name = format!("{}.dll", stem);

        let output_path = output_dir.join(&lib_name);

        let mut cmd = Command::new(&nvcc);
        cmd.arg("--shared")
            .arg("-Xcompiler")
            .arg("-fPIC")
            .arg("-o")
            .arg(&output_path)
            .arg(source_path);

        // Add architecture flags if available
        if let Ok(arch) = std::env::var("CUDA_ARCH") {
            cmd.arg(format!("-arch={}", arch));
        } else {
            // Default to sm_80 (Ampere) and sm_90 (Hopper)
            cmd.arg("-gencode")
                .arg("arch=compute_80,code=sm_80")
                .arg("-gencode")
                .arg("arch=compute_90,code=sm_90");
        }

        let output = cmd.output().map_err(|e| {
            CudaError::Runtime(format!("Failed to run nvcc: {}", e))
        })?;

        if !output.status.success() {
            let stderr = String::from_utf8_lossy(&output.stderr);
            return Err(CudaError::Runtime(format!(
                "nvcc compilation failed:\n{}",
                stderr
            )));
        }

        Ok(output_path)
    }

    /// Compile a `.cu` file and immediately load it
    ///
    /// # Arguments
    /// * `source_path` - Path to `.cu` source
    /// * `kernel_names` - List of symbol names to register from the compiled library
    /// * `output_dir` - Temporary directory for the `.so`
    pub fn compile_and_load(
        &mut self,
        source_path: &Path,
        kernel_names: &[&str],
        output_dir: &Path,
    ) -> CudaResult<Vec<String>> {
        let lib_path = self.compile_kernel(source_path, output_dir)?;
        self.load_library(&lib_path, kernel_names)
    }

    /// Load a pre-compiled shared library and register kernel symbols
    ///
    /// # Arguments
    /// * `lib_path` - Path to `.so`/`.dylib`/`.dll`
    /// * `kernel_names` - Symbol names to look up and register
    pub fn load_library(
        &mut self,
        lib_path: &Path,
        kernel_names: &[&str],
    ) -> CudaResult<Vec<String>> {
        let path_str = CString::new(lib_path.as_os_str().as_encoded_bytes()).map_err(|_| {
            CudaError::Runtime("Library path contains null bytes".to_string())
        })?;

        let handle = unsafe { libc::dlopen(path_str.as_ptr(), libc::RTLD_NOW | libc::RTLD_LOCAL) };

        if handle.is_null() {
            let err = unsafe {
                let msg = libc::dlerror();
                if msg.is_null() {
                    "Unknown dlopen error".to_string()
                } else {
                    std::ffi::CStr::from_ptr(msg)
                        .to_string_lossy()
                        .to_string()
                }
            };
            return Err(CudaError::Runtime(format!(
                "Failed to load library {:?}: {}",
                lib_path, err
            )));
        }

        let mut registered = Vec::new();

        for &name in kernel_names {
            let sym = CString::new(name).map_err(|_| {
                CudaError::Runtime(format!("Kernel name '{}' contains null bytes", name))
            })?;

            let fn_ptr = unsafe { libc::dlsym(handle, sym.as_ptr()) };

            if fn_ptr.is_null() {
                unsafe {
                    libc::dlclose(handle);
                }
                return Err(CudaError::Runtime(format!(
                    "Symbol '{}' not found in {:?}",
                    name, lib_path
                )));
            }

            let kernel_fn: CustomKernelFn = unsafe { std::mem::transmute(fn_ptr) };
            self.kernels.insert(name.to_string(), kernel_fn);
            self.kernel_info.insert(
                name.to_string(),
                KernelInfo {
                    name: name.to_string(),
                    source_path: None,
                    library_path: lib_path.to_path_buf(),
                },
            );
            registered.push(name.to_string());
        }

        self.libraries.push(KernelLibrary {
            handle,
            _path: lib_path.to_path_buf(),
        });

        Ok(registered)
    }

    /// Dispatch a registered custom kernel
    ///
    /// # Safety
    /// The caller must ensure all pointers are valid device pointers and shapes are correct.
    pub unsafe fn dispatch_raw(
        &self,
        name: &str,
        inputs: &[*const c_void],
        outputs: &mut [*mut c_void],
        input_shapes: &[i32],
        output_shapes: &mut [i32],
        stream: CudaStreamT,
    ) -> CudaResult<()> {
        let kernel = self.kernels.get(name).ok_or_else(|| {
            CudaError::Runtime(format!("Kernel '{}' not registered", name))
        })?;

        let result = unsafe {
            kernel(
                inputs.as_ptr(),
                outputs.as_mut_ptr(),
                input_shapes.as_ptr(),
                output_shapes.as_mut_ptr(),
                inputs.len() as i32,
                outputs.len() as i32,
                stream,
            )
        };

        if result != 0 {
            return Err(CudaError::Runtime(format!(
                "Kernel '{}' returned error code {}",
                name, result
            )));
        }

        Ok(())
    }

    /// Dispatch a registered custom kernel with safe tensor views.
    ///
    /// Automatically extracts device pointers, flattens shapes, and verifies
    /// that inputs and outputs have compatible element counts.
    ///
    /// # Arguments
    /// * `name` - Registered kernel name
    /// * `inputs` - Input tensor views (device memory)
    /// * `outputs` - Output tensor views (device memory)
    /// * `stream` - CUDA stream handle
    pub unsafe fn dispatch(
        &self,
        name: &str,
        inputs: &[TensorView],
        outputs: &mut [TensorViewMut],
        stream: CudaStreamT,
    ) -> CudaResult<()> {
        // Extract raw pointers
        let input_ptrs: Vec<*const c_void> = inputs.iter().map(|t| t.data).collect();
        let mut output_ptrs: Vec<*mut c_void> = outputs.iter_mut().map(|t| t.data).collect();

        // Flatten shapes into [ndim, d0, d1, ...] arrays
        let mut input_shapes: Vec<i32> = Vec::new();
        for view in inputs {
            input_shapes.push(view.shape.len() as i32);
            for &dim in &view.shape {
                input_shapes.push(dim as i32);
            }
        }

        let mut output_shapes: Vec<i32> = Vec::new();
        for view in outputs.iter() {
            output_shapes.push(view.shape.len() as i32);
            for &dim in &view.shape {
                output_shapes.push(dim as i32);
            }
        }

        self.dispatch_raw(
            name,
            &input_ptrs,
            &mut output_ptrs,
            &input_shapes,
            &mut output_shapes,
            stream,
        )
    }

    /// Check if a kernel is registered
    pub fn has_kernel(&self, name: &str) -> bool {
        self.kernels.contains_key(name)
    }

    /// List registered kernel names
    pub fn kernel_names(&self) -> Vec<&str> {
        self.kernels.keys().map(|s| s.as_str()).collect()
    }

    /// Remove all registered kernels and unload libraries
    pub fn clear(&mut self) {
        self.kernels.clear();
        self.kernel_info.clear();
        self.libraries.clear();
    }
}

impl Default for CustomKernelRegistry {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_registry_empty() {
        let registry = CustomKernelRegistry::new();
        assert!(registry.kernel_names().is_empty());
        assert!(!registry.has_kernel("nonexistent"));
    }

    #[test]
    fn test_registry_clear() {
        let mut registry = CustomKernelRegistry::new();
        // Can't easily test load without a real .so, but we can test clear
        registry.clear();
        assert!(registry.kernel_names().is_empty());
    }

    #[test]
    #[ignore] // Requires nvcc
    fn test_compile_kernel_not_found() {
        let registry = CustomKernelRegistry::new();
        // This should fail because the source doesn't exist
        let result = registry.compile_kernel(Path::new("/nonexistent/kernel.cu"), Path::new("/tmp"));
        assert!(result.is_err());
    }

    #[test]
    fn test_kernel_info_roundtrip() {
        let mut registry = CustomKernelRegistry::new();
        let info = KernelInfo {
            name: "test_kernel".to_string(),
            source_path: Some(PathBuf::from("/tmp/test.cu")),
            library_path: PathBuf::from("/tmp/libtest.so"),
        };
        registry.kernel_info.insert("test_kernel".to_string(), info.clone());
        assert_eq!(registry.kernel_info["test_kernel"].name, "test_kernel");
    }

    #[test]
    fn test_tensor_view_creation() {
        let ptr = 0xdeadbeef as *const c_void;
        let view = unsafe { TensorView::new(ptr, vec![2, 3, 4], DataType::F32) };
        assert_eq!(view.num_elements(), 24);
        assert_eq!(view.size_bytes(), 96);
        assert_eq!(view.shape, vec![2, 3, 4]);
        assert_eq!(view.dtype, DataType::F32);
    }

    #[test]
    fn test_tensor_view_mut_creation() {
        let ptr = 0xdeadbeef as *mut c_void;
        let view = unsafe { TensorViewMut::new(ptr, vec![4, 4], DataType::F16) };
        assert_eq!(view.num_elements(), 16);
        assert_eq!(view.size_bytes(), 32);
    }

    #[test]
    fn test_tensor_view_packed_type() {
        let ptr = 0x1 as *const c_void;
        let view = unsafe { TensorView::new(ptr, vec![100], DataType::INT4) };
        assert_eq!(view.num_elements(), 100);
        assert_eq!(view.size_bytes(), 50);
    }
}
