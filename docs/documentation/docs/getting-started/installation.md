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

  # macOS (included with Xcode)

  # Fedora/RHEL
  sudo dnf groupinstall "Development Tools"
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

---

## Build from Source

### Clone the Repository

```bash
git clone https://github.com/rullur/rullur.git
cd rullur
```

### Build (CPU only)

```bash
cargo build --release
```

### Build with GPU Support

=== "NVIDIA CUDA"

    ```bash
    cargo build --release --features cuda
    ```

=== "AMD ROCm"

    ```bash
    cargo build --release --features rocm
    ```

=== "Apple Metal"

    ```bash
    cargo build --release --features metal
    ```

=== "Vulkan"

    ```bash
    cargo build --release --features vulkan
    ```

### Build the Server

```bash
cargo build --release --package rullur-api
```

---

## Platform-Specific Instructions

### Linux (Ubuntu/Debian)

```bash
# Install dependencies
sudo apt update
sudo apt install -y build-essential pkg-config libssl-dev

# Clone and build
git clone https://github.com/rullur/rullur.git
cd rullur
cargo build --release
```

### Linux (Fedora/RHEL)

```bash
# Install dependencies
sudo dnf groupinstall "Development Tools"
sudo dnf install openssl-devel

# Clone and build
git clone https://github.com/rullur/rullur.git
cd rullur
cargo build --release
```

### macOS

```bash
# Install Xcode command line tools
xcode-select --install

# Install Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Clone and build
git clone https://github.com/rullur/rullur.git
cd rullur
cargo build --release --features metal
```

### Windows (WSL2)

```bash
# Install WSL2 with Ubuntu
wsl --install

# Inside WSL, follow Linux instructions
sudo apt update
sudo apt install -y build-essential pkg-config libssl-dev

# Install Rust
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh

# Clone and build
git clone https://github.com/rullur/rullur.git
cd rullur
cargo build --release
```

---

## Verify Installation

```bash
# Check the build
./target/release/rullur-server --help

# Expected output:
# Rullur inference server
# Usage: rullur-server [OPTIONS]
# ...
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

!!! warning "Error: CUDA not found"
    Ensure CUDA is installed and `nvcc` is in your PATH:
    ```bash
    export PATH=/usr/local/cuda/bin:$PATH
    ```

!!! warning "Error: out of memory"
    Large models require significant RAM. Try:
    ```bash
    cargo build --release -j 2  # Limit parallel jobs
    ```

---

## Next Steps

Once installed, proceed to the [Quick Start](quick-start.md) guide.
