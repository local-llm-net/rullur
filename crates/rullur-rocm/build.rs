use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    // Only build if rocm feature is enabled
    #[cfg(feature = "rocm")]
    {
        build_hip_kernels();
    }

    println!("cargo:rerun-if-changed=src/flash_attention.hip");
    println!("cargo:rerun-if-changed=src/fused_kernels.hip");
    println!("cargo:rerun-if-changed=src/rope_kernel.hip");
    println!("cargo:rerun-if-changed=src/int8_gemm.hip");
}

#[cfg(feature = "rocm")]
fn build_hip_kernels() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    // Check if hipcc is available
    let hipcc_check = Command::new("hipcc").arg("--version").output();

    if hipcc_check.is_err() {
        eprintln!("WARNING: hipcc not found. ROCm kernels will not be compiled.");
        eprintln!("Install ROCm from: https://rocm.docs.amd.com/");
        eprintln!("Make sure hipcc is in your PATH");
        return;
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=rullur_hip_kernels");

    // ROCm libraries
    println!("cargo:rustc-link-lib=dylib=amdhip64");
    println!("cargo:rustc-link-lib=dylib=rocblas");

    // Try to find ROCm installation
    let rocm_path = env::var("ROCM_PATH").unwrap_or_else(|_| "/opt/rocm".to_string());

    println!("cargo:rustc-link-search=native={}/lib", rocm_path);
    println!("cargo:rustc-link-search=native={}/lib64", rocm_path);

    // Detect GPU architecture
    let gpu_arch = detect_gpu_architecture().unwrap_or_else(|| "gfx900".to_string());
    println!("cargo:warning=Building for GPU architecture: {}", gpu_arch);

    // Compile HIP kernels
    let kernels = vec![
        "src/flash_attention.hip",
        "src/fused_kernels.hip",
        "src/rope_kernel.hip",
        "src/int8_gemm.hip",
    ];

    let mut objects = Vec::new();

    for kernel in kernels {
        let kernel_path = PathBuf::from(kernel);
        let obj_name = kernel_path
            .file_stem()
            .unwrap()
            .to_str()
            .unwrap();
        let obj_path = out_dir.join(format!("{}.o", obj_name));

        println!("cargo:rerun-if-changed={}", kernel);

        // Compile with hipcc
        let status = Command::new("hipcc")
            .arg("-c")
            .arg(kernel)
            .arg("-o")
            .arg(&obj_path)
            .arg(format!("--offload-arch={}", gpu_arch))
            .arg("-O3")
            .arg("-fPIC")
            .arg("--std=c++14")
            .arg("-I")
            .arg(format!("{}/include", rocm_path))
            .status()
            .expect("Failed to compile HIP kernel");

        if !status.success() {
            panic!("Failed to compile {}", kernel);
        }

        objects.push(obj_path);
    }

    // Create static library
    let lib_path = out_dir.join("librullur_hip_kernels.a");

    let status = Command::new("ar")
        .arg("rcs")
        .arg(&lib_path)
        .args(&objects)
        .status()
        .expect("Failed to create static library");

    if !status.success() {
        panic!("Failed to create static library");
    }

    println!("cargo:warning=Successfully built ROCm kernels at {}", lib_path.display());
}

#[cfg(feature = "rocm")]
fn detect_gpu_architecture() -> Option<String> {
    // Try to detect AMD GPU architecture using rocminfo
    let output = Command::new("rocminfo")
        .output()
        .ok()?;

    let stdout = String::from_utf8_lossy(&output.stdout);

    // Parse rocminfo output to find GPU architecture
    for line in stdout.lines() {
        if line.contains("Name:") && line.contains("gfx") {
            // Extract gfx architecture (e.g., gfx900, gfx906, gfx90a, gfx1030, etc.)
            if let Some(arch) = line.split_whitespace().find(|s| s.starts_with("gfx")) {
                return Some(arch.to_string());
            }
        }
    }

    // Check for specific AMD GPUs
    if stdout.contains("Vega 6") || stdout.contains("Vega 8") || stdout.contains("Vega 10") {
        return Some("gfx902".to_string());
    }

    if stdout.contains("Vega 56") || stdout.contains("Vega 64") {
        return Some("gfx900".to_string());
    }

    if stdout.contains("Radeon VII") {
        return Some("gfx906".to_string());
    }

    if stdout.contains("MI100") {
        return Some("gfx908".to_string());
    }

    if stdout.contains("MI200") || stdout.contains("MI210") || stdout.contains("MI250") {
        return Some("gfx90a".to_string());
    }

    if stdout.contains("MI300") {
        return Some("gfx940".to_string() );
    }

    // Try environment variable
    env::var("AMDGPU_TARGETS").ok()
        .or_else(|| env::var("HIP_PLATFORM").ok())
}

#[cfg(not(feature = "rocm"))]
fn build_hip_kernels() {
    // No-op when rocm feature is disabled
}
