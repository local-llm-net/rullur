#![cfg(feature = "rocm")]
//! Integration tests for ROCm kernels
//!
//! Run with: cargo test --package rullur-rocm --features rocm -- --ignored

use rullur_rocm::{HipContext, HipDeviceMemory};

#[test]
#[ignore] // Requires AMD GPU with ROCm
fn test_hip_context() {
    let ctx = HipContext::new(4).expect("Failed to create HIP context");

    // Test stream creation
    let stream = ctx.get_stream();
    assert!(!stream.as_ptr().is_null());

    // Test stream sync
    stream.synchronize().expect("Failed to sync stream");

    // Test device sync
    ctx.device_synchronize()
        .expect("Failed to sync device");
}

#[test]
#[ignore]
fn test_device_memory_allocation() {
    let size = 1024 * 1024; // 1MB
    let mem = HipDeviceMemory::allocate(size).expect("Failed to allocate memory");

    assert!(!mem.as_ptr().is_null());
    assert_eq!(mem.size(), size);
}

#[test]
#[ignore]
fn test_host_device_copy() {
    let size = 4096;
    let mut mem = HipDeviceMemory::allocate(size).expect("Failed to allocate");

    // Create test data
    let host_data: Vec<u8> = (0..size as u8).collect();

    // Copy to device
    mem.copy_from_host(&host_data)
        .expect("Failed to copy to device");

    // Copy back
    let mut result = vec![0u8; size];
    mem.copy_to_host(&mut result)
        .expect("Failed to copy from device");

    // Verify
    assert_eq!(host_data, result, "Data mismatch after round-trip");
}

#[test]
#[ignore]
fn test_async_copy() {
    let ctx = HipContext::new(1).expect("Failed to create context");
    let stream = ctx.get_stream();

    let size = 4096;
    let mut mem = HipDeviceMemory::allocate(size).expect("Failed to allocate");

    let host_data = vec![42u8; size];

    // Async copy
    mem.copy_from_host_async(&host_data, &stream)
        .expect("Failed to copy async");

    // Sync
    stream.synchronize().expect("Failed to sync");

    // Verify
    let mut result = vec![0u8; size];
    mem.copy_to_host(&mut result)
        .expect("Failed to copy from device");

    assert_eq!(host_data, result);
}

#[test]
#[ignore]
fn test_multi_stream() {
    let ctx = HipContext::new(4).expect("Failed to create context");

    // Test all streams
    for i in 0..4 {
        let stream = ctx.get_stream_by_index(i);
        stream.synchronize().expect("Failed to sync stream");
    }

    // Test round-robin
    for _ in 0..10 {
        let stream = ctx.get_stream();
        stream.synchronize().expect("Failed to sync");
        ctx.next_stream();
    }
}

#[test]
#[ignore]
fn test_rocblas_handle() {
    let ctx = HipContext::new(1).expect("Failed to create context");

    let handle = ctx.get_rocblas_handle();
    assert!(!handle.as_ptr().is_null());

    let stream = ctx.get_stream();
    handle
        .set_stream(&stream)
        .expect("Failed to set stream");
}

#[test]
#[ignore]
fn test_memory_stress() {
    // Allocate many buffers
    let mut buffers = Vec::new();

    for i in 0..100 {
        let size = (i + 1) * 1024;
        let mem = HipDeviceMemory::allocate(size).expect(&format!("Failed to allocate buffer {}", i));
        buffers.push(mem);
    }

    // All buffers should be valid
    for (i, buf) in buffers.iter().enumerate() {
        assert!(!buf.as_ptr().is_null(), "Buffer {} is null", i);
    }

    // Buffers are automatically freed when dropped
}
