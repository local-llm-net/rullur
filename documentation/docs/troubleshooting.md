# Troubleshooting

Common issues and solutions for Rullur.

## Installation Issues

### Rust Not Found

```
error: rustc not found
```

**Solution:**
```bash
curl --proto '=https' --tlsv1.2 -sSf https://sh.rustup.rs | sh
source ~/.cargo/env
```

### Build Fails - Missing Dependencies

```
error: failed to run custom build command for `openssl-sys`
```

**Solution (Ubuntu/Debian):**
```bash
sudo apt install pkg-config libssl-dev
```

**Solution (macOS):**
```bash
brew install openssl
```

### CUDA Not Found During Build

```
error: CUDA not found
```

**Solution:**
```bash
# Verify CUDA installation
nvcc --version

# Set CUDA_HOME
export CUDA_HOME=/usr/local/cuda
export PATH=$CUDA_HOME/bin:$PATH
export LD_LIBRARY_PATH=$CUDA_HOME/lib64:$LD_LIBRARY_PATH
```

### ROCm Not Found During Build

```
error: ROCm not found
```

**Solution:**
```bash
# Verify ROCm installation
hipcc --version

# Set ROCm path
export ROCM_PATH=/opt/rocm
```

---

## Server Startup Issues

### Config File Not Found

```
error: Config file not found: config.toml
```

**Solution:**
- Check file path is correct
- Use absolute path: `--config /path/to/config.toml`

### Invalid Configuration

```
error: Invalid configuration: unknown field 'backend'
```

**Solution:**
- Check TOML syntax
- Verify field names match documentation
- Check for typos

### Model Not Found

```
error: Model weights not found at path: ./models/llama-2-7b
```

**Solution:**
1. Verify path exists: `ls ./models/llama-2-7b/`
2. Check for SafeTensors files: `ls ./models/llama-2-7b/*.safetensors`
3. Download model if missing

### Tokenizer Not Found

```
error: Tokenizer not found: ./models/llama-2-7b/tokenizer.json
```

**Solution:**
1. Check tokenizer file exists
2. Download tokenizer from HuggingFace:
   ```bash
   huggingface-cli download model-name --include tokenizer.json
   ```

### Port Already in Use

```
error: Address already in use: 0.0.0.0:8000
```

**Solution:**
```bash
# Find process using port
lsof -i :8000

# Use different port
rullur-server --config config.toml --port 9000
```

---

## GPU Issues

### CUDA Out of Memory

```
CUDA error: out of memory
```

**Solutions:**

1. **Use quantization:**
   ```toml
   [quantization]
   type = "gptq"
   bits = 4
   ```

2. **Reduce batch size:**
   ```toml
   [runtime]
   max_batch_size = 4
   ```

3. **Reduce sequence length:**
   ```toml
   [runtime]
   max_seq_len = 1024
   ```

4. **Use smaller model**

### GPU Not Detected

```
No CUDA devices found
```

**Solutions:**

1. Check GPU visibility:
   ```bash
   nvidia-smi
   ```

2. Check CUDA_VISIBLE_DEVICES:
   ```bash
   echo $CUDA_VISIBLE_DEVICES
   unset CUDA_VISIBLE_DEVICES
   ```

3. Verify driver version:
   ```bash
   nvidia-smi --query-gpu=driver_version --format=csv
   ```

### CUDA Driver Mismatch

```
CUDA driver version is insufficient for CUDA runtime version
```

**Solution:**
```bash
# Update NVIDIA driver
sudo apt update
sudo apt install nvidia-driver-535
sudo reboot
```

### ROCm GPU Not Detected

```
No AMD GPUs found
```

**Solutions:**

1. Check hardware detection:
   ```bash
   rocminfo
   rocm-smi
   ```

2. Check user permissions:
   ```bash
   groups | grep -E "render|video"
   sudo usermod -a -G render,video $USER
   # Log out and back in
   ```

3. Load kernel module:
   ```bash
   sudo modprobe amdgpu
   ```

---

## Runtime Issues

### Slow Performance

**Possible causes and solutions:**

1. **Wrong backend:**
   ```toml
   [runtime]
   backend = "cuda"  # Use GPU if available
   ```

2. **Low batch size:**
   ```toml
   [runtime]
   max_batch_size = 16  # Increase for throughput
   ```

3. **No quantization:**
   ```toml
   [quantization]
   type = "gptq"
   bits = 4
   ```

4. **Debug build:**
   ```bash
   cargo build --release  # Always use release
   ```

### High Latency

**Solutions:**

1. Use streaming for long outputs
2. Reduce batch size for lower latency
3. Use faster GPU
4. Check for thermal throttling

### Memory Growing Over Time

**Possible memory leak. Solutions:**

1. Update to latest version
2. Report issue with reproduction steps
3. Restart server periodically (workaround)

### Connection Refused

```
Connection refused: http://localhost:8000
```

**Solutions:**

1. Check server is running:
   ```bash
   ps aux | grep rullur
   ```

2. Check binding address:
   ```toml
   [server]
   host = "0.0.0.0"  # Not "127.0.0.1"
   ```

3. Check firewall:
   ```bash
   sudo ufw allow 8000
   ```

---

## API Issues

### Invalid Request

```json
{"error": {"type": "invalid_request_error", "message": "..."}}
```

**Solutions:**

1. Validate JSON syntax
2. Check required fields present
3. Verify parameter types

### Model Not Found (API)

```json
{"error": {"type": "model_not_found", "message": "Model 'xyz' not found"}}
```

**Solutions:**

1. Check model name matches config:
   ```bash
   curl http://localhost:8000/v1/models
   ```

2. Verify model name in request matches exactly

### Timeout

```
Request timed out after 30s
```

**Solutions:**

1. Increase client timeout
2. Reduce max_tokens
3. Use streaming for long outputs
4. Check server health

---

## Docker Issues

### Container Won't Start

```bash
# Check logs
docker logs rullur

# Check container status
docker ps -a
```

### GPU Not Available in Container

```bash
# Verify GPU access
docker run --rm --gpus all nvidia/cuda:12.1-base-ubuntu22.04 nvidia-smi

# Check Docker GPU runtime
docker info | grep -i runtime
```

### Volume Mount Issues

```bash
# Verify paths
docker run --rm \
  -v $(pwd)/models:/models:ro \
  rullur:latest ls -la /models/
```

---

## Common Error Messages

| Error | Cause | Solution |
|-------|-------|----------|
| `Connection refused` | Server not running | Start server |
| `Model not found` | Wrong model name | Check model name |
| `Out of memory` | Insufficient VRAM | Use quantization |
| `Invalid JSON` | Malformed request | Fix JSON syntax |
| `Tokenizer error` | Missing tokenizer | Download tokenizer |
| `CUDA error` | GPU issue | Check GPU status |
| `Permission denied` | File permissions | Check file access |

---

## Getting Help

### Debug Logging

```bash
RULLUR_LOG_LEVEL=debug rullur-server --config config.toml
```

### Full Backtrace

```bash
RUST_BACKTRACE=full rullur-server --config config.toml
```

### Report Issue

Include:
1. Rullur version
2. Configuration (sanitized)
3. Error message
4. Steps to reproduce
5. Hardware info

Report at: https://github.com/local-llm-net/rullur/rullur/issues

---

## Next Steps

- [FAQ](faq.md) - Frequently asked questions
- [Support](https://github.com/local-llm-net/rullur/rullur/issues) - Get help
