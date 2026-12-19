//! Rullur CLI - Command-line tools for LLM inference

use clap::{Parser, Subcommand};
use std::path::PathBuf;

mod commands;
pub mod llama;

#[derive(Parser)]
#[command(name = "rullur")]
#[command(about = "Rullur - High-performance LLM inference engine", long_about = None)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Download models from HuggingFace Hub
    Download {
        /// Model ID (e.g., "HuggingFaceTB/SmolLM2-135M")
        #[arg(default_value = "")]
        model_id: String,

        /// Output directory (default: ~/.cache/rullur/models/<model_name>)
        #[arg(short, long)]
        output: Option<PathBuf>,

        /// List recommended small models for testing
        #[arg(short, long)]
        list: bool,
    },

    /// Run text generation inference
    Run {
        /// Path to model directory
        #[arg(short, long)]
        model: PathBuf,

        /// Input prompt
        #[arg(short, long, default_value = "Hello, I am")]
        prompt: String,

        /// Maximum tokens to generate
        #[arg(short = 'n', long, default_value = "50")]
        max_tokens: usize,

        /// Sampling temperature (0 = greedy)
        #[arg(short, long, default_value = "0.7")]
        temperature: f32,

        /// Top-p (nucleus) sampling
        #[arg(long, default_value = "0.9")]
        top_p: f32,

        /// Show verbose output
        #[arg(short, long)]
        verbose: bool,
    },

    /// Convert model formats to .rullur
    Convert {
        /// Input file path (SafeTensors, GGUF, etc.)
        #[arg(short, long)]
        input: PathBuf,

        /// Output .rullur file path
        #[arg(short, long)]
        output: PathBuf,

        #[arg(short, long, help = format!("Quantization (not yet supported): {}", commands::convert::QUANTIZE_VALUES))]
        quantize: Option<String>,

        /// Show detailed progress
        #[arg(short, long)]
        verbose: bool,
    },

    /// Show .rullur file information
    Info {
        /// .rullur file path
        file: PathBuf,
    },

    /// Validate .rullur file integrity
    Validate {
        /// .rullur file path
        file: PathBuf,
    },

    /// Benchmark loading performance
    Benchmark {
        /// .rullur file path
        file: PathBuf,

        /// Number of iterations
        #[arg(short, long, default_value = "100")]
        iterations: usize,
    },

    /// Start the HTTP API server (OpenAI/vLLM compatible)
    Serve {
        /// Host to bind to
        #[arg(long, default_value = "0.0.0.0")]
        host: String,

        /// Port to bind to
        #[arg(long, default_value_t = 8000)]
        port: u16,

        /// Backend to use (cpu, cuda, metal, auto)
        #[arg(long, default_value = "auto")]
        backend: String,

        /// Path to model configuration file
        #[arg(long, short = 'c')]
        config: Option<String>,

        /// Log level
        #[arg(long, default_value = "info")]
        log_level: String,

        /// Model name
        #[arg(long, default_value = "rullur")]
        model: String,

        /// Disable CORS
        #[arg(long)]
        no_cors: bool,

        /// Explicitly allow placeholder responses when no model config is provided
        #[arg(long)]
        allow_placeholder: bool,
    },
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Download {
            model_id,
            output,
            list,
        } => commands::download::run(model_id, output, list),
        Commands::Run {
            model,
            prompt,
            max_tokens,
            temperature,
            top_p,
            verbose,
        } => commands::run::run(model, prompt, max_tokens, temperature, top_p, verbose),
        Commands::Convert {
            input,
            output,
            quantize,
            verbose,
        } => commands::convert::run(input, output, quantize, verbose),
        Commands::Info { file } => commands::info::run(file),
        Commands::Validate { file } => commands::validate::run(file),
        Commands::Benchmark { file, iterations } => commands::benchmark::run(file, iterations),
        Commands::Serve {
            host,
            port,
            backend,
            config,
            log_level,
            model,
            no_cors,
            allow_placeholder,
        } => commands::serve::run(
            host,
            port,
            backend,
            config,
            log_level,
            model,
            no_cors,
            allow_placeholder,
        ),
    }
}
