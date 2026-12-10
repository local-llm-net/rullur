# Installation

This guide covers installing Rullur from source on different platforms.

## Prerequisites

### Required

- **Rust 1.70+**
  ```bash
  curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
  rustup update stable
  ```

- **Git**
  ```bash
  # Ubuntu/Debian
  sudo apt install git

  # macOS
  xcode-select --install

  # Windows (use Git Bash or WSL)
  ```

- **Build essentials**
  ```bash
  # Ubuntu/Debian
  sudo apt install build-essential pkg-config

  # macOS (included with Xcode Command Line Tools)
  xcode-select --install

  # Fedora/RHEL
  sudo dnf groupinstall "Development Tools"
  ```

- **cmake** (required for the `rullur-distributed` crate)
  ```bash
  # Ubuntu/Debian
  sudo apt install cmake

  # Fedora/RHEL
  sudo dnf install cmake

  # macOS
  brew install cmake
  ```

### Optional (for GPU support)

=== "NVIDIA CUDA"

    ```bash
    # Install CUDA Toolkit 11.8+
    # https://developer.nvidia.com/cuda-downloads

    # Verify installation
    nvcc --version
    nvidia-smi
    ```

=== "AMD ROCm"

    ```bash
    # Install ROCm 5.0+
    # https://rocm.docs.amd.com/

    # Verify installation
    rocm-smi
    ```

=== "Apple Metal"

    No additional installation needed. Metal is included with macOS.
    Ensure Xcode Command Line Tools are installed (`xcode-select --install`).

=== "Vulkan"

    ```bash
    # Install the Vulkan SDK
    # https://vulkan.lunarg.com/sdk/home

    # Verify installation
    vulkaninfo
    ```

---

## Build from Source

### Clone the Repository

```bash
git clone https://github.com/local-llm-net/rullur/rullur.git
cd rullur
```

### Build the CLI (recommended)

The unified CLI binary provides all Rullur commands (`download`, `run`, `serve`, `convert`, `info`, `validate`, `benchmark`):

```bash
cargo build --release --package rullur-cli
```

The compiled binary is at `./target/release/rullur`. To make it available system-wide:

```bash
# Option A: copy to a directory on your PATH
cp ./target/release/rullur /usr/local/bin/

# Option B: add the target directory to your PATH
export PATH="$PWD/target/release:$PATH"
```

### Build the full workspace (CPU only)

To build all crates in the workspace:

```bash
cargo build --release
```

### Build with GPU Support

GPU backends are feature-gated. Enable the backend you need:

=== "NVIDIA CUDA"

    ```bash
    cargo build --release --package rullur-cli --features cuda
    ```

=== "AMD ROCm"

    ```bash
    cargo build --release --package rullur-cli --features rocm
    ```

=== "Apple Metal"

    ```bash
    cargo build --release --package rullur-cli --features metal
    ```

=== "Vulkan"

    ```bash
    cargo build --release --package rullur-cli --features vulkan
    ```

!!! note "Feature-gated compilation"
    GPU backends are feature-gated so you only compile what your hardware supports. You do not need CUDA or ROCm SDKs installed unless you enable those features.

---

## Platform-Specific Instructions

### Linux (Ubuntu/Debian)

```bash
# Install dependencies
sudo apt update
sudo apt install -y build-essential pkg-config libssl-dev cmake

# Install Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source $HOME/.cargo/env

# Clone and build
git clone https://github.com/local-llm-net/rullur/rullur.git
cd rullur
cargo build --release --package rullur-cli
```

### Linux (Fedora/RHEL)

```bash
# Install dependencies
sudo dnf groupinstall "Development Tools"
sudo dnf install openssl-devel cmake

# Install Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source $HOME/.cargo/env

# Clone and build
git clone https://github.com/local-llm-net/rullur/rullur.git
cd rullur
cargo build --release --package rullur-cli
```

### macOS

```bash
# Install Xcode command line tools
xcode-select --install

# Install cmake (required for rullur-distributed)
brew install cmake

# Install Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source $HOME/.cargo/env

# Clone and build (with Metal support)
git clone https://github.com/local-llm-net/rullur/rullur.git
cd rullur
cargo build --release --package rullur-cli --features metal
```

### Windows (WSL2)

```bash
# Install WSL2 with Ubuntu
wsl --install

# Inside WSL, follow Linux instructions
sudo apt update
sudo apt install -y build-essential pkg-config libssl-dev cmake

# Install Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source $HOME/.cargo/env

# Clone and build
git clone https://github.com/local-llm-net/rullur/rullur.git
cd rullur
cargo build --release --package rullur-cli
```

---

## Verify Installation

```bash
# Check the build
./target/release/rullur --help

# Expected output:
# Rullur - High-performance LLM inference engine
#
# Usage: rullur <COMMAND>
#
# Commands:
#   download   Download models from HuggingFace Hub
#   run        Run text generation inference
#   serve      Start the HTTP API server (OpenAI/vLLM compatible)
#   convert    Convert model formats to .rullur
#   info       Show .rullur file information
#   validate   Validate .rullur file integrity
#   benchmark  Benchmark loading performance
#   help       Print this message or the help of the given subcommand(s)
```

You can also verify with a quick download-and-run test:

```bash
./target/release/rullur download HuggingFaceTB/SmolLM2-135M
./target/release/rullur run \
    --model ~/.cache/rullur/models/SmolLM2-135M \
    --prompt "Hello, world!" \
    --max-tokens 20
```

---

## Troubleshooting

### Common Issues

!!! warning "Error: linker not found"
    Install build essentials:
    ```bash
    sudo apt install build-essential  # Ubuntu/Debian
    sudo dnf groupinstall "Development Tools"  # Fedora
    ```

!!! warning "Error: cmake not found / Could not find toolchain for nng"
    The `rullur-distributed` crate requires cmake:
    ```bash
    brew install cmake        # macOS
    sudo apt install cmake    # Ubuntu/Debian
    sudo dnf install cmake    # Fedora
    ```

!!! warning "Error: CUDA not found"
    Ensure CUDA is installed and `nvcc` is in your PATH:
    ```bash
    export PATH=/usr/local/cuda/bin:$PATH
    ```
    This error only occurs when building with `--features cuda`.

!!! warning "Error: out of memory during compilation"
    Large workspaces can use significant RAM during compilation. Try limiting parallel jobs:
    ```bash
    cargo build --release --package rullur-cli -j 2
    ```

!!! warning "Error: Metal shader compilation failed"
    Ensure Xcode Command Line Tools are installed and up to date:
    ```bash
    xcode-select --install
    sudo xcode-select --reset
    ```

---

## Next Steps

Once installed, proceed to the [Quick Start](quick-start.md) guide to download a model and run your first inference.
