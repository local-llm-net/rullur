use std::env;
use std::path::PathBuf;
use shaderc;

fn main() {
    compile_shaders();

    println!("cargo:rerun-if-changed=shaders/gemm.comp");
    println!("cargo:rerun-if-changed=shaders/rmsnorm.comp");
    println!("cargo:rerun-if-changed=shaders/attention.comp");
}

fn compile_shaders() {
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());

    let mut compiler = shaderc::Compiler::new().expect("Failed to create shader compiler");
    let options = shaderc::CompileOptions::new().expect("Failed to create compile options");

    // Shaders to compile
    let shaders = vec![
        ("shaders/gemm.comp", "gemm.spv"),
        ("shaders/rmsnorm.comp", "rmsnorm.spv"),
        ("shaders/attention.comp", "attention.spv"),
    ];

    for (source_file, output_file) in shaders {
        println!("cargo:warning=Compiling shader: {}", source_file);

        let source_code = std::fs::read_to_string(source_file)
            .expect(&format!("Failed to read shader file: {}", source_file));

        let binary_result = compiler
            .compile_into_spirv(
                &source_code,
                shaderc::ShaderKind::Compute,
                source_file,
                "main",
                Some(&options),
            )
            .expect(&format!("Failed to compile shader: {}", source_file));

        let output_path = out_dir.join(output_file);
        std::fs::write(&output_path, binary_result.as_binary_u8())
            .expect(&format!("Failed to write SPIR-V: {}", output_file));

        println!(
            "cargo:warning=  Compiled {} -> {}",
            source_file,
            output_path.display()
        );
    }

    println!("cargo:warning=All shaders compiled successfully");
}
