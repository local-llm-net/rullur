//! Rullur CLI - Command-line tools for .rullur format

use clap::{Parser, Subcommand};
use std::path::PathBuf;

mod commands;

#[derive(Parser)]
#[command(name = "rullur")]
#[command(about = "Rullur model format utilities", long_about = None)]
#[command(version)]
struct Cli {
    #[command(subcommand)]
    command: Commands,
}

#[derive(Subcommand)]
enum Commands {
    /// Convert model formats to .rullur
    Convert {
        /// Input file path (SafeTensors, GGUF, etc.)
        #[arg(short, long)]
        input: PathBuf,

        /// Output .rullur file path
        #[arg(short, long)]
        output: PathBuf,

        /// Optional quantization (int8, int4, nf4)
        #[arg(short, long)]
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
}

fn main() -> anyhow::Result<()> {
    let cli = Cli::parse();

    match cli.command {
        Commands::Convert { input, output, quantize, verbose } => {
            commands::convert::run(input, output, quantize, verbose)
        }
        Commands::Info { file } => {
            commands::info::run(file)
        }
        Commands::Validate { file } => {
            commands::validate::run(file)
        }
        Commands::Benchmark { file, iterations } => {
            commands::benchmark::run(file, iterations)
        }
    }
}
