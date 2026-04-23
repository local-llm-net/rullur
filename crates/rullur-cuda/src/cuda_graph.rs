//! CUDA Graph Capture and Replay
//!
//! Provides `CudaGraph` for recording a sequence of CUDA kernel launches
//! into a replayable graph. Ideal for static-shape decode steps where the
//! same sequence of kernels is executed repeatedly.
//!
//! # Example
//! ```rust,ignore
//! use rullur_cuda::{CudaGraph, CudaBackend};
//!
//! let backend = CudaBackend::new(0)?;
//! let mut graph = CudaGraph::new();
//!
//! graph.capture_begin(backend.stream().as_ptr())?;
//! // ... launch kernels ...
//! graph.capture_end()?;
//!
//! graph.launch(backend.stream().as_ptr())?;
//! ```

use crate::ffi;
use crate::{CudaError, CudaResult};

/// A captured CUDA execution graph.
///
/// Use `capture_begin` / `capture_end` to record, then `launch` to replay.
#[cfg(feature = "cuda")]
pub struct CudaGraph {
    graph: ffi::CudaGraphT,
    exec: ffi::CudaGraphExecT,
    capturing: bool,
}

#[cfg(feature = "cuda")]
impl CudaGraph {
    /// Create a new empty graph container.
    pub fn new() -> Self {
        Self {
            graph: std::ptr::null_mut(),
            exec: std::ptr::null_mut(),
            capturing: false,
        }
    }

    /// Start capturing on the given stream.
    pub fn capture_begin(&mut self, stream: ffi::CudaStreamT) -> CudaResult<()> {
        if self.capturing {
            return Err(CudaError::InvalidArgument(
                "Already capturing on this graph".to_string(),
            ));
        }
        unsafe {
            let result = ffi::cudaStreamBeginCapture(stream, ffi::CUDA_STREAM_CAPTURE_MODE_GLOBAL);
            if result != ffi::CUDA_SUCCESS {
                return Err(CudaError::Runtime(format!(
                    "cudaStreamBeginCapture failed with error {}",
                    result
                )));
            }
        }
        self.capturing = true;
        Ok(())
    }

    /// Finish capturing and instantiate an executable graph.
    pub fn capture_end(&mut self, stream: ffi::CudaStreamT) -> CudaResult<()> {
        if !self.capturing {
            return Err(CudaError::InvalidArgument(
                "Not currently capturing".to_string(),
            ));
        }
        unsafe {
            let result = ffi::cudaStreamEndCapture(stream, &mut self.graph);
            if result != ffi::CUDA_SUCCESS {
                self.capturing = false;
                return Err(CudaError::Runtime(format!(
                    "cudaStreamEndCapture failed with error {}",
                    result
                )));
            }

            let result = ffi::cudaGraphInstantiate(
                &mut self.exec,
                self.graph,
                std::ptr::null_mut(),
                std::ptr::null_mut(),
                0,
            );
            if result != ffi::CUDA_SUCCESS {
                ffi::cudaGraphDestroy(self.graph);
                self.graph = std::ptr::null_mut();
                self.capturing = false;
                return Err(CudaError::Runtime(format!(
                    "cudaGraphInstantiate failed with error {}",
                    result
                )));
            }
        }
        self.capturing = false;
        Ok(())
    }

    /// Replay the captured graph on the given stream.
    pub fn launch(&self, stream: ffi::CudaStreamT) -> CudaResult<()> {
        if self.exec.is_null() {
            return Err(CudaError::InvalidArgument(
                "Graph has not been instantiated".to_string(),
            ));
        }
        unsafe {
            let result = ffi::cudaGraphLaunch(self.exec, stream);
            if result != ffi::CUDA_SUCCESS {
                return Err(CudaError::Runtime(format!(
                    "cudaGraphLaunch failed with error {}",
                    result
                )));
            }
        }
        Ok(())
    }

    /// Check if this graph has a valid executable instance.
    pub fn is_ready(&self) -> bool {
        !self.exec.is_null()
    }

    /// Check if currently capturing.
    pub fn is_capturing(&self) -> bool {
        self.capturing
    }
}

#[cfg(feature = "cuda")]
impl Drop for CudaGraph {
    fn drop(&mut self) {
        unsafe {
            if !self.exec.is_null() {
                ffi::cudaGraphExecDestroy(self.exec);
            }
            if !self.graph.is_null() {
                ffi::cudaGraphDestroy(self.graph);
            }
        }
    }
}

#[cfg(feature = "cuda")]
impl Default for CudaGraph {
    fn default() -> Self {
        Self::new()
    }
}
