use std::env;
use std::path::PathBuf;
use std::process::Command;

fn main() {
    #[cfg(target_os = "macos")]
    {
        compile_metal_shaders();
    }

    #[cfg(not(target_os = "macos"))]
    {
        println!("cargo:warning=Metal is only available on macOS");
    }

    println!("cargo:rerun-if-changed=shaders/kernels.metal");
}

#[cfg(target_os = "macos")]
fn compile_metal_shaders() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    // Compile Metal shader library
    let metal_file = "shaders/kernels.metal";
    let air_file = out_dir.join("kernels.air");
    let metallib_file = out_dir.join("kernels.metallib");

    println!("cargo:warning=Compiling Metal shaders...");

    // Step 1: Compile .metal to .air
    let status = Command::new("xcrun")
        .args(&[
            "-sdk",
            "macosx",
            "metal",
            "-c",
            metal_file,
            "-o",
            air_file.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to compile Metal shaders");

    if !status.success() {
        panic!("Metal shader compilation failed");
    }

    // Step 2: Link .air to .metallib
    let status = Command::new("xcrun")
        .args(&[
            "-sdk",
            "macosx",
            "metallib",
            air_file.to_str().unwrap(),
            "-o",
            metallib_file.to_str().unwrap(),
        ])
        .status()
        .expect("Failed to link Metal library");

    if !status.success() {
        panic!("Metal library linking failed");
    }

    println!("cargo:warning=Metal shaders compiled successfully");
    println!(
        "cargo:warning=Library at: {}",
        metallib_file.display()
    );
}
