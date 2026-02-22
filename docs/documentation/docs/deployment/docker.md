# Docker Deployment

Deploy Rullur using Docker containers.

## Prerequisites

- Docker 20.10+
- NVIDIA Container Toolkit (for GPU support)
- Model weights downloaded locally

## Dockerfile

Create a `Dockerfile` in your project root:

```dockerfile
# Build stage
FROM rust:1.75-bookworm AS builder

WORKDIR /app

# Install dependencies
RUN apt-get update && apt-get install -y \
    pkg-config \
    libssl-dev \
    && rm -rf /var/lib/apt/lists/*

# Copy source
COPY . .

# Build release binary
RUN cargo build --release --package rullur-api

# Runtime stage
FROM debian:bookworm-slim

# Install runtime dependencies
RUN apt-get update && apt-get install -y \
    ca-certificates \
    libssl3 \
    && rm -rf /var/lib/apt/lists/*

# Create non-root user
RUN useradd -m -u 1000 rullur
USER rullur

WORKDIR /app

# Copy binary
COPY --from=builder /app/target/release/rullur-server /app/

# Default port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=60s \
    CMD curl -f http://localhost:8000/health || exit 1

# Run server
ENTRYPOINT ["/app/rullur-server"]
CMD ["--config", "/config/config.toml"]
```

---

## Building the Image

### CPU Build

```bash
# Standard build
docker build -t rullur:latest .

# With specific tag
docker build -t rullur:v1.0.0 .
```

### GPU Build (CUDA)

```dockerfile
# GPU Dockerfile (Dockerfile.cuda)
FROM nvidia/cuda:12.1-devel-ubuntu22.04 AS builder

# Install Rust
RUN curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh -s -- -y
ENV PATH="/root/.cargo/bin:${PATH}"

WORKDIR /app
COPY . .

# Build with CUDA feature
RUN cargo build --release --package rullur-api --features cuda

# Runtime stage
FROM nvidia/cuda:12.1-runtime-ubuntu22.04

RUN apt-get update && apt-get install -y \
    ca-certificates \
    && rm -rf /var/lib/apt/lists/*

RUN useradd -m -u 1000 rullur
USER rullur

WORKDIR /app
COPY --from=builder /app/target/release/rullur-server /app/

EXPOSE 8000

HEALTHCHECK --interval=30s --timeout=10s --start-period=120s \
    CMD curl -f http://localhost:8000/health || exit 1

ENTRYPOINT ["/app/rullur-server"]
CMD ["--config", "/config/config.toml"]
```

```bash
# Build GPU image
docker build -f Dockerfile.cuda -t rullur:cuda .
```

---

## Running Containers

### Basic Run

```bash
docker run -p 8000:8000 \
  -v /path/to/models:/models:ro \
  -v /path/to/config.toml:/config/config.toml:ro \
  rullur:latest
```

### With Volume Mounts

```bash
docker run -d \
  --name rullur \
  -p 8000:8000 \
  -v ./models:/models:ro \
  -v ./config.toml:/config/config.toml:ro \
  -v ./logs:/app/logs \
  rullur:latest
```

### With Environment Variables

```bash
docker run -d \
  --name rullur \
  -p 8000:8000 \
  -e RULLUR_LOG_LEVEL=debug \
  -e RULLUR_PORT=8000 \
  -v ./models:/models:ro \
  -v ./config.toml:/config/config.toml:ro \
  rullur:latest
```

### With GPU

```bash
docker run -d \
  --name rullur \
  --gpus all \
  -p 8000:8000 \
  -v ./models:/models:ro \
  -v ./config.toml:/config/config.toml:ro \
  rullur:cuda
```

### Specific GPU

```bash
# Use GPU 0 only
docker run -d \
  --gpus '"device=0"' \
  -p 8000:8000 \
  -v ./models:/models:ro \
  -v ./config.toml:/config/config.toml:ro \
  rullur:cuda

# Use GPUs 0 and 1
docker run -d \
  --gpus '"device=0,1"' \
  -p 8000:8000 \
  -v ./models:/models:ro \
  -v ./config.toml:/config/config.toml:ro \
  rullur:cuda
```

---

## Configuration

### Config File for Docker

```toml
# config.toml
[model]
name = "llama-2-7b"
architecture = "llama"

[weights]
path = "/models/llama-2-7b"  # Docker path
format = "safetensors"

[tokenizer]
path = "/models/llama-2-7b/tokenizer.json"

[runtime]
backend = "auto"
max_batch_size = 8
max_seq_len = 2048

[server]
host = "0.0.0.0"  # Bind to all interfaces
port = 8000
```

---

## Container Management

### View Logs

```bash
# Follow logs
docker logs -f rullur

# Last 100 lines
docker logs --tail 100 rullur
```

### Check Status

```bash
# Container status
docker ps -a

# Health check status
docker inspect --format='{{.State.Health.Status}}' rullur
```

### Stop and Remove

```bash
# Stop container
docker stop rullur

# Remove container
docker rm rullur

# Remove image
docker rmi rullur:latest
```

### Restart

```bash
# Restart container
docker restart rullur

# With auto-restart policy
docker run -d \
  --name rullur \
  --restart unless-stopped \
  -p 8000:8000 \
  -v ./models:/models:ro \
  -v ./config.toml:/config/config.toml:ro \
  rullur:latest
```

---

## Resource Limits

### Memory Limits

```bash
docker run -d \
  --name rullur \
  --memory=16g \
  --memory-swap=16g \
  -p 8000:8000 \
  -v ./models:/models:ro \
  -v ./config.toml:/config/config.toml:ro \
  rullur:latest
```

### CPU Limits

```bash
docker run -d \
  --name rullur \
  --cpus=4 \
  -p 8000:8000 \
  -v ./models:/models:ro \
  -v ./config.toml:/config/config.toml:ro \
  rullur:latest
```

---

## Multi-Stage Optimization

### Minimal Image

```dockerfile
# Ultra-minimal runtime
FROM gcr.io/distroless/cc-debian12

COPY --from=builder /app/target/release/rullur-server /

EXPOSE 8000

ENTRYPOINT ["/rullur-server"]
CMD ["--config", "/config/config.toml"]
```

### Image Size Comparison

| Base Image | Size |
|------------|------|
| rust:1.75 | ~1.5 GB |
| debian:bookworm-slim | ~150 MB |
| distroless/cc | ~50 MB |
| Alpine | ~100 MB |

---

## Security

### Non-Root User

Always run as non-root (included in Dockerfile above):

```dockerfile
RUN useradd -m -u 1000 rullur
USER rullur
```

### Read-Only Volumes

Mount model volumes as read-only:

```bash
-v ./models:/models:ro
```

### Security Options

```bash
docker run -d \
  --name rullur \
  --security-opt no-new-privileges \
  --read-only \
  --tmpfs /tmp \
  -p 8000:8000 \
  -v ./models:/models:ro \
  -v ./config.toml:/config/config.toml:ro \
  rullur:latest
```

---

## Troubleshooting

### Container Won't Start

```bash
# Check logs
docker logs rullur

# Check config
docker run --rm \
  -v ./config.toml:/config/config.toml:ro \
  rullur:latest cat /config/config.toml
```

### Model Not Found

```bash
# Verify mount
docker run --rm \
  -v ./models:/models:ro \
  rullur:latest ls -la /models/
```

### GPU Not Detected

```bash
# Verify NVIDIA runtime
docker run --rm --gpus all nvidia/cuda:12.1-base-ubuntu22.04 nvidia-smi

# Check container GPU access
docker run --rm --gpus all rullur:cuda nvidia-smi
```

### Out of Memory

- Reduce `max_batch_size`
- Use quantized model
- Increase container memory limit

---

## Next Steps

- [Docker Compose](docker-compose.md) - Multi-service setup
- [Kubernetes](kubernetes.md) - Orchestration
- [Monitoring](monitoring.md) - Health checks
