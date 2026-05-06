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
        .status();

    match status {
        Ok(s) if s.success() => {}
        Ok(_) => {
            println!("cargo:warning=Metal shader compilation failed (Metal Toolchain may not be installed)");
            println!("cargo:warning=Install with: xcodebuild -downloadComponent MetalToolchain");
            println!(
                "cargo:warning=Skipping shader compilation - runtime shader loading will be used"
            );
            return;
        }
        Err(e) => {
            println!("cargo:warning=Could not run xcrun metal: {}", e);
            println!(
                "cargo:warning=Skipping shader compilation - runtime shader loading will be used"
            );
            return;
        }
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
        .status();

    match status {
        Ok(s) if s.success() => {
            println!("cargo:warning=Metal shaders compiled successfully");
            println!("cargo:warning=Library at: {}", metallib_file.display());
        }
        _ => {
            println!("cargo:warning=Metal library linking failed, skipping");
        }
    }
}
