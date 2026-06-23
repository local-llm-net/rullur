use std::env;
use std::path::{Path, PathBuf};

fn main() {
    // Only build CUDA code if cuda feature is enabled
    if cfg!(not(feature = "cuda")) {
        return;
    }

    // Only build CUDA code if CUDA is available
    if !has_cuda() {
        println!("cargo:warning=CUDA not found, skipping CUDA build");
        return;
    }

    // Find CUDA installation
    let cuda_path = find_cuda_path();
    println!("cargo:warning=Found CUDA at: {}", cuda_path.display());

    // Add CUDA library path
    println!(
        "cargo:rustc-link-search=native={}/lib64",
        cuda_path.display()
    );
    println!("cargo:rustc-link-lib=cudart");
    println!("cargo:rustc-link-lib=cublas");
    println!("cargo:rustc-link-lib=cublasLt");

    // Compile CUDA kernels
    compile_cuda_kernels(&cuda_path);

    // Rerun if CUDA files change
    println!("cargo:rerun-if-changed=src/flash_attention_v2.cu");
    println!("cargo:rerun-if-changed=src/fused_kernels.cu");
    println!("cargo:rerun-if-changed=src/fused_rmsnorm_gemm.cu");
    println!("cargo:rerun-if-changed=src/fused_qkv.cu");
    println!("cargo:rerun-if-changed=src/fused_mlp.cu");
    println!("cargo:rerun-if-changed=src/rope_kernel.cu");
    println!("cargo:rerun-if-changed=src/int8_gemm.cu");
    println!("cargo:rerun-if-changed=src/awq_kernels.cu");
    println!("cargo:rerun-if-changed=src/vision_kernels.cu");
    println!("cargo:rerun-if-changed=src/multimodal_kernels.cu");
    println!("cargo:rerun-if-changed=src/tensor_cores.cu");
    println!("cargo:rerun-if-changed=src/paged_attention.cu");
    // NOTE: paged_attention_v2.cu is intentionally excluded from compilation
    // to avoid duplicate symbol conflicts with paged_attention.cu
    println!("cargo:rerun-if-changed=src/gptq_kernels.cu");
    println!("cargo:rerun-if-changed=src/fp8_gemm.cu");
    println!("cargo:rerun-if-changed=src/fp8_flash_attention.cu");
    println!("cargo:rerun-if-changed=src/fp8_kernels.cu");
    println!("cargo:rerun-if-changed=src/bf16_flash_attention.cu");
    println!("cargo:rerun-if-changed=src/bf16_rmsnorm.cu");
    println!("cargo:rerun-if-changed=src/fp16_rmsnorm.cu");
    println!("cargo:rerun-if-changed=src/bf16_rope.cu");
    println!("cargo:rerun-if-changed=src/fused_rope_flash_attention.cu");
    println!("cargo:rerun-if-changed=src/marlin.cu");
    println!("cargo:rerun-if-changed=src/moe_kernels.cu");
    println!("cargo:rerun-if-changed=src/partial_rope_kernels.cu");
    println!("cargo:rerun-if-changed=src/turboquant_kernels.cu");
    println!("cargo:rerun-if-changed=src/mamba_kernels.cu");
}

fn has_cuda() -> bool {
    // Check if nvcc is available
    std::process::Command::new("nvcc")
        .arg("--version")
        .output()
        .is_ok()
}

fn find_cuda_path() -> PathBuf {
    // Try environment variable first
    if let Ok(path) = env::var("CUDA_PATH") {
        return PathBuf::from(path);
    }

    // Try common CUDA installation paths
    let common_paths = [
        "/usr/local/cuda",
        "/usr/local/cuda-12.2",
        "/usr/local/cuda-12.1",
        "/usr/local/cuda-12.0",
        "/usr/local/cuda-11.8",
        "/opt/cuda",
    ];

    for path in &common_paths {
        let p = PathBuf::from(path);
        if p.exists() {
            return p;
        }
    }

    // Default to /usr/local/cuda
    PathBuf::from("/usr/local/cuda")
}

fn compile_cuda_kernels(cuda_path: &Path) {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let nvcc = cuda_path.join("bin/nvcc");

    // Architecture targets. `CUDA_ARCH` accepts either a single sm name
    // ("sm_86") for a tight binary, or a semicolon-separated list
    // ("sm_80;sm_86;sm_89;sm_90") to emit a multi-arch fatbin that loads on
    // any of them. The latter is what shipping snapshots use so a single
    // binary covers Ampere/Ada/Hopper grid cells.
    let archs: Vec<String> = detect_gpu_arch()
        .split(';')
        .filter_map(|s| {
            let s = s.trim();
            if s.is_empty() {
                None
            } else {
                Some(s.to_string())
            }
        })
        .collect();
    println!(
        "cargo:warning=Compiling for GPU architectures: {}",
        archs.join(",")
    );

    // Common NVCC flags. For each requested sm we emit
    // `-gencode arch=compute_XX,code=sm_XX`. Embedding the matching
    // `compute_XX` PTX would also enable JIT to newer archs, but we keep
    // the binary lean and rely on explicit gencode for each grid tier.
    let mut common_flags = vec![
        "-O3".to_string(),
        "--compiler-options".to_string(),
        "-fPIC".to_string(),
        "-Xcompiler".to_string(),
        "-Wall".to_string(),
        "--use_fast_math".to_string(),
        "-lineinfo".to_string(), // For profiling
    ];
    for arch in &archs {
        let num = arch.trim_start_matches("sm_").trim_start_matches("sm");
        common_flags.push("-gencode".to_string());
        common_flags.push(format!("arch=compute_{num},code=sm_{num}"));
    }

    // Compile each CUDA file
    let kernels = vec![
        // NOTE: flash_attention.cu (v1) is intentionally NOT compiled.
        // Its FA1 forward kernels statically allocate 256 KB of shared memory
        // per block, which only fits sm_90 (H100). Use flash_attention_v2 for
        // attention. The reachable helper kernels that used to share that TU
        // (flattened_attention_gqa/decode_gqa + kv_cache_append) were moved
        // into attention_helpers.cu so they keep linking.
        "attention_helpers",
        "flash_attention_v2",
        "fused_kernels",
        "fused_rmsnorm_gemm",
        "fused_qkv",
        "fused_mlp",
        "rope_kernel",
        "int8_gemm",
        "awq_kernels",
        "vision_kernels",
        "multimodal_kernels",
        "tensor_cores",
        "paged_attention",
        // NOTE: paged_attention_v2.cu is NOT compiled here because paged_attention.cu
        // already contains the complete PagedAttention v2 implementation with split-KV
        // and BF16 support. Compiling both would cause duplicate symbol linker errors.
        "gptq_kernels",
        "fp8_gemm",
        "fp8_flash_attention",
        "fp8_kernels",
        "bf16_flash_attention",
        "bf16_rmsnorm",
        "fp16_rmsnorm",
        "bf16_rope",
        "fused_rope_flash_attention",
        "marlin",
        "moe_kernels",
        "partial_rope_kernels",
        "turboquant_kernels",
        "mamba_kernels",
    ];

    let mut object_files = Vec::new();

    for kernel in &kernels {
        let source = format!("src/{}.cu", kernel);
        let output = out_dir.join(format!("{}.o", kernel));

        compile_cuda_file(&nvcc, &source, &output, &common_flags);
        object_files.push(output);
    }

    // Link all object files into a static library
    link_cuda_library(&out_dir, &object_files);
}

fn compile_cuda_file(nvcc: &PathBuf, source: &str, output: &PathBuf, flags: &[String]) {
    println!("cargo:warning=Compiling {}", source);

    let mut cmd = std::process::Command::new(nvcc);
    cmd.arg("-c").arg(source).arg("-o").arg(output).args(flags);

    let status = cmd.status().expect("Failed to run nvcc");

    if !status.success() {
        panic!("Failed to compile {}", source);
    }
}

fn link_cuda_library(out_dir: &Path, object_files: &[PathBuf]) {
    println!("cargo:warning=Linking CUDA library");

    // Use ar to create static library
    let lib_path = out_dir.join("librullur_cuda_kernels.a");

    let mut cmd = std::process::Command::new("ar");
    cmd.arg("rcs").arg(&lib_path);

    for obj in object_files {
        cmd.arg(obj);
    }

    let status = cmd.status().expect("Failed to run ar");

    if !status.success() {
        panic!("Failed to link CUDA library");
    }

    // Tell cargo to link our library
    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=rullur_cuda_kernels");
}

fn detect_gpu_arch() -> String {
    // Try to detect GPU compute capability
    // This is a simple version; production code would use nvidia-smi or compile-time detection

    // Check environment variable first
    if let Ok(arch) = env::var("CUDA_ARCH") {
        return arch;
    }

    // Try to detect with nvidia-smi
    if let Ok(output) = std::process::Command::new("nvidia-smi")
        .arg("--query-gpu=compute_cap")
        .arg("--format=csv,noheader")
        .output()
    {
        if let Ok(cap) = String::from_utf8(output.stdout) {
            let cap = cap.trim();
            if !cap.is_empty() {
                // Convert "8.0" to "sm_80"
                let parts: Vec<&str> = cap.split('.').collect();
                if parts.len() == 2 {
                    return format!("sm_{}{}", parts[0], parts[1]);
                }
            }
        }
    }

    // Common defaults by priority
    // A100 (sm_80), V100 (sm_70), T4 (sm_75), RTX 3090 (sm_86)
    let default_archs = [
        "sm_80", // A100 (most common in cloud)
        "sm_86", // RTX 3090, A6000
        "sm_75", // T4, RTX 2080
        "sm_70", // V100
    ];

    // For now, default to sm_80 (A100) which is most common in cloud deployments
    // Users can override with CUDA_ARCH environment variable
    println!(
        "cargo:warning=GPU architecture not detected, defaulting to sm_80 (A100). \
         Set CUDA_ARCH to override."
    );

    default_archs[0].to_string()
}
