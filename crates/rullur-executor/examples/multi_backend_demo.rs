//! Multi-backend demonstration
//!
//! Shows how to:
//! 1. Detect available backends
//! 2. Register backends with capability-aware selection
//! 3. Allocate memory across backends
//! 4. Switch between backends at runtime

use rullur_core::{Backend, BackendType, DataType, TensorLayout, TensorShape};
use rullur_executor::{BackendRegistry, PoolType};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Rullur Multi-Backend Demo ===\n");

    // Step 1: Detect available backends
    println!("1. Detecting available backends...");
    let available_backends = rullur_executor::backend_detection::detect_all_backends();

    println!("Found {} backend(s):\n", available_backends.len());
    for caps in &available_backends {
        println!("  Backend: {:?}", caps.backend_type);
        println!("    Memory: {:.2} GB", caps.total_memory as f64 / 1e9);
        println!("    Compute Units: {}", caps.max_compute_units);
        println!("    FP32 TFLOPS: {:.2}", caps.peak_tflops_fp32);

        if let Some(fp16_tflops) = caps.peak_tflops_fp16_tensor {
            println!("    FP16 TFLOPS (Tensor): {:.2}", fp16_tflops);
        }

        println!("    Tensor Cores: {}", caps.has_tensor_cores);
        println!("    FP16 Support: {}", caps.has_fp16);
        println!("    INT8 Support: {}", caps.has_int8);
        println!("    INT4 Support: {}", caps.has_int4);
        println!(
            "    Memory Bandwidth: {:.1} GB/s",
            caps.memory_bandwidth_gbs
        );
        println!();
    }

    // Step 2: Create backend registry
    println!("2. Creating backend registry...");
    let registry = BackendRegistry::new();

    // Register CPU backend
    let cpu_backend = Box::new(rullur_cpu::CpuBackend::new());
    let cpu_caps = rullur_executor::backend_detection::detect_cpu_capabilities();
    registry.register_backend(cpu_backend, cpu_caps)?;

    println!("  Registered CPU backend");

    // Try to register CUDA backend (if available)
    #[cfg(feature = "cuda")]
    {
        if let Ok(cuda_caps) = rullur_executor::backend_detection::detect_cuda_capabilities() {
            let cuda_backend = Box::new(rullur_cuda::CudaBackend::new());
            registry.register_backend(cuda_backend, cuda_caps)?;
            println!("  Registered CUDA backend");
        }
    }

    println!();

    // Step 3: Auto-select best backend
    println!("3. Auto-selecting best backend...");

    let best_backend_type = registry.auto_select_backend(true)?;
    println!(
        "  Best backend (prefer tensor cores): {:?}",
        best_backend_type
    );

    registry.set_default_backend(best_backend_type)?;
    println!("  Set as default");
    println!();

    // Step 4: Allocate memory on default backend
    println!("4. Testing memory allocation...");

    let backend = registry.get_default_backend()?;

    // Allocate a weight tensor
    let weight_shape = TensorShape {
        dims: vec![4096, 4096],
        dtype: DataType::F32,
        layout: TensorLayout::RowMajor,
    };

    let weight_buffer = backend.allocate_buffer(&weight_shape, PoolType::Weights)?;
    println!("  Allocated weight buffer: {:?}", weight_buffer);
    println!("    Size: {:.2} MB", weight_shape.size_bytes() as f64 / 1e6);

    // Allocate an activation tensor
    let activation_shape = TensorShape {
        dims: vec![1, 512, 4096],
        dtype: DataType::F32,
        layout: TensorLayout::RowMajor,
    };

    let activation_buffer = backend.allocate_buffer(&activation_shape, PoolType::Activations)?;
    println!("  Allocated activation buffer: {:?}", activation_buffer);
    println!(
        "    Size: {:.2} MB",
        activation_shape.size_bytes() as f64 / 1e6
    );

    println!();

    // Step 5: Check memory stats
    println!("5. Memory statistics:");
    let stats = backend.memory_stats();
    println!(
        "  Total allocated: {:.2} MB",
        stats.total_allocated as f64 / 1e6
    );
    println!("  Total in use: {:.2} MB", stats.total_in_use as f64 / 1e6);
    println!("  Number of buffers: {}", stats.num_buffers);
    println!(
        "  Backend total: {:.2} GB",
        stats.backend_total as f64 / 1e9
    );
    println!("  Backend free: {:.2} GB", stats.backend_free as f64 / 1e9);
    println!();

    // Step 6: Clean up
    println!("6. Cleaning up...");
    backend.free_buffer(weight_buffer)?;
    backend.free_buffer(activation_buffer)?;

    let stats = backend.memory_stats();
    println!("  Freed all buffers");
    println!("  Buffers remaining: {}", stats.num_buffers);
    println!();

    // Step 7: List all registered backends
    println!("7. Registered backends:");
    for backend_type in registry.list_backends() {
        let caps = registry.get_capabilities(backend_type)?;
        println!(
            "  - {:?}: {:.2} TFLOPS (FP32)",
            backend_type, caps.peak_tflops_fp32
        );
    }
    println!();

    println!("=== Demo Complete ===");

    Ok(())
}
