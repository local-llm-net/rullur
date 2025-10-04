# Weight Loading Validation Guide

This guide helps you validate that the LLaMA weight loading implementation works correctly with real models.

---

## 🎯 Quick Start

### Option 1: Test with TinyLlama (Recommended - Fast Download)

TinyLlama is a small 1.1B parameter model that's perfect for testing:

```bash
# 1. Install HuggingFace CLI
pip install huggingface-hub

# 2. Download TinyLlama
huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
  --local-dir /tmp/tinyllama \
  --include '*.safetensors' 'tokenizer.json'

# 3. Update test_model_config.toml
# Edit the file to point to the downloaded model:
# weights.path = "/tmp/tinyllama/model.safetensors"
# tokenizer.path = "/tmp/tinyllama/tokenizer.json"

# Note: TinyLlama has different architecture params than LLaMA-2
# You'll need to use custom params in the config
```

**Important**: TinyLlama has different model dimensions than standard LLaMA-2, so you'll need to add custom parameters to `test_model_config.toml`:

```toml
[model]
name = "tinyllama-1.1b"
architecture = "llama"
size = "custom"  # Use custom instead of preset

[model.params]
# TinyLlama-1.1B parameters
num_layers = 22
hidden_size = 2048
intermediate_size = 5632
num_heads = 32
num_kv_heads = 4
vocab_size = 32000
max_seq_len = 2048
rope_theta = 10000.0
rms_norm_eps = 1e-5
```

### Option 2: Test with LLaMA-2 7B (Requires HF Access)

```bash
# 1. Request access at: https://huggingface.co/meta-llama/Llama-2-7b-hf
# 2. Login to HuggingFace
huggingface-cli login

# 3. Download LLaMA-2 7B
huggingface-cli download meta-llama/Llama-2-7b-hf \
  --local-dir /tmp/llama2-7b \
  --include '*.safetensors' 'tokenizer.json'

# 4. Update test_model_config.toml
# weights.path = "/tmp/llama2-7b/model.safetensors"
# tokenizer.path = "/tmp/llama2-7b/tokenizer.json"
```

---

## 🧪 Validation Methods

### Method 1: Validation Script (Recommended)

Run the dedicated validation script:

```bash
cargo run --example validate_weight_loading -- --config test_model_config.toml
```

This script will:
- ✅ Load configuration
- ✅ Verify files exist
- ✅ Load model metadata
- ✅ Load weights from SafeTensors
- ✅ Build compute graph
- ✅ Create inference session
- ✅ Load all 291 weights (for LLaMA-2 7B)
- ✅ Report success/failure with detailed logs

Expected output:
```
🔍 Rullur Weight Loading Validation
============================================================

📋 Step 1: Loading configuration from test_model_config.toml
✓ Configuration loaded successfully
  - Model: llama-2-7b
  - Architecture: llama
  - Size: 7b
  - Weights: /tmp/llama2-7b/model.safetensors
  - Format: safetensors

📁 Step 2: Validating file paths
✓ Weight file exists: /tmp/llama2-7b/model.safetensors
✓ Tokenizer file exists: /tmp/llama2-7b/tokenizer.json

🔧 Step 3: Loading model metadata
✓ Model metadata loaded:
  - Architecture: Llama
  - Layers: 32
  - Hidden size: 4096
  - Vocab size: 32000
  - Expected weights: 291

⚙️  Step 4: Creating model loader
✓ Model loader created

🚀 Step 5: Loading model (this may take a few minutes)...
   Loading weights from: /tmp/llama2-7b/model.safetensors
   Loaded 291 weight tensors
   Building compute graph...
   Built graph with 1248 ops, 582 tensors
   Creating inference session...
   Loading weights into session...
   Loaded 50/291 weights
   Loaded 100/291 weights
   Loaded 150/291 weights
   Loaded 200/291 weights
   Loaded 250/291 weights
   Successfully loaded all 291 weights
✓ Model loaded successfully in 45.32s

✅ VALIDATION SUCCESSFUL!
```

### Method 2: Run HTTP Server

Start the server and test via API:

```bash
# 1. Start the server
RUST_LOG=debug cargo run --bin rullur-server -- --config test_model_config.toml

# Expected output:
# Loading model from config: test_model_config.toml
# Model metadata: Llama architecture, 32 layers, 4096 hidden size
# Loading weights from: /tmp/llama2-7b/model.safetensors
# Loaded 291 weight tensors
# Building compute graph...
# Built graph with 1248 ops, 582 tensors
# Creating inference session...
# Loading weights into session...
# Successfully loaded all 291 weights
# Creating inference engine...
# ✓ Model loaded successfully!
# 🚀 Rullur API server starting on 127.0.0.1:8001

# 2. Test with curl (in another terminal)
curl -X POST http://localhost:8001/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-2-7b",
    "prompt": "The capital of France is",
    "max_tokens": 20
  }'

# Expected: Real completion from the model
# {"id":"cmpl-...","object":"text_completion","created":1234567890,
#  "model":"llama-2-7b","choices":[{"text":" Paris...","index":0,
#  "finish_reason":"length"}],"usage":{"prompt_tokens":6,"completion_tokens":20}}
```

### Method 3: Unit Test (Minimal)

Create a minimal unit test:

```bash
# Create test in crates/rullur-api/tests/weight_loading_test.rs
cargo test --package rullur-api test_weight_loading
```

---

## 🔍 What to Look For

### ✅ Success Indicators

1. **All weights loaded:**
   ```
   Successfully loaded all 291 weights
   ```

2. **No missing weights:**
   - Should NOT see: "Missing N required weights from model file"

3. **Graph built correctly:**
   ```
   Built graph with 1248 ops, 582 tensors
   ```

4. **Server starts without errors:**
   ```
   ✓ Model loaded successfully!
   🚀 Rullur API server starting on 127.0.0.1:8001
   ```

5. **Inference produces output:**
   - API returns real completions (not placeholders)
   - Output looks reasonable (coherent text)

### ❌ Failure Indicators

1. **Weight count mismatch:**
   ```
   ERROR: Weight tensor count mismatch: graph has 291 tensor IDs, expected 291 weights
   ```
   **Fix:** Check that model architecture matches configuration

2. **Missing weights:**
   ```
   ERROR: Missing 291 required weights from model file
   ```
   **Fix:** Check SafeTensors file has correct weight names

3. **Shape mismatch:**
   ```
   ERROR: Failed to load weight 'model.embed_tokens.weight': Shape mismatch
   ```
   **Fix:** Verify model parameters match actual model dimensions

4. **File not found:**
   ```
   ERROR: Weight file not found: /tmp/model.safetensors
   ```
   **Fix:** Download model first (see instructions above)

---

## 🐛 Troubleshooting

### Issue: "Weight tensor count mismatch"

**Cause:** Model architecture doesn't match configuration

**Fix:**
```bash
# 1. Check actual model dimensions
python3 << EOF
from safetensors import safe_open
with safe_open("/tmp/llama2-7b/model.safetensors", framework="pt") as f:
    for key in f.keys():
        print(f"{key}: {f.get_tensor(key).shape}")
EOF

# 2. Count layers (should be 32 for LLaMA-2 7B)
# 3. Update config with correct dimensions
```

### Issue: "Missing weights from model file"

**Cause:** SafeTensors file uses different weight naming convention

**Fix:**
```bash
# 1. List all weights in the file
python3 << EOF
from safetensors import safe_open
with safe_open("/tmp/llama2-7b/model.safetensors", framework="pt") as f:
    for i, key in enumerate(sorted(f.keys())):
        print(f"{i}: {key}")
EOF

# 2. Check if names match expected format:
#    - model.embed_tokens.weight
#    - model.layers.0.self_attn.q_proj.weight
#    - model.norm.weight
#    - lm_head.weight
```

### Issue: "Out of memory"

**Cause:** Model too large for available RAM

**Fix:**
1. Use smaller model (TinyLlama instead of LLaMA-2)
2. Use CPU backend with swap
3. Enable memory mapping: `format = "rullur_mmap"`
4. Close other applications

### Issue: "Failed to parse SafeTensors"

**Cause:** Corrupted or incomplete download

**Fix:**
```bash
# Re-download the model
rm -rf /tmp/llama2-7b
huggingface-cli download meta-llama/Llama-2-7b-hf \
  --local-dir /tmp/llama2-7b \
  --include '*.safetensors' 'tokenizer.json'
```

---

## 📊 Expected Performance

### Loading Times (Approximate)

| Model | Size | CPU Load Time | CUDA Load Time |
|-------|------|---------------|----------------|
| TinyLlama 1.1B | ~2.2GB | 15-30s | 10-20s |
| LLaMA-2 7B | ~13GB | 45-90s | 30-60s |
| LLaMA-2 13B | ~26GB | 90-180s | 60-120s |

### Memory Usage

| Model | RAM Required | VRAM Required (CUDA) |
|-------|--------------|----------------------|
| TinyLlama 1.1B | ~4GB | ~3GB |
| LLaMA-2 7B | ~16GB | ~14GB |
| LLaMA-2 13B | ~30GB | ~28GB |

---

## 🎉 Success Criteria

You've successfully validated weight loading when:

1. ✅ Validation script completes without errors
2. ✅ All 291 weights loaded (for LLaMA-2 7B)
3. ✅ HTTP server starts successfully
4. ✅ API returns real completions (not placeholder text)
5. ✅ Output quality looks reasonable

---

## 📝 Reporting Issues

If validation fails, please report with:

1. **Configuration used** (test_model_config.toml)
2. **Model source** (TinyLlama, LLaMA-2, etc.)
3. **Full error output** (with RUST_LOG=debug)
4. **System info:**
   ```bash
   uname -a
   rustc --version
   cargo --version
   ```

---

## 🚀 Next Steps After Validation

Once validation passes:

1. **Test inference quality:**
   - Compare outputs to reference implementation (transformers)
   - Test with various prompts
   - Check for hallucinations or errors

2. **Benchmark performance:**
   - Measure tokens/second
   - Compare to vLLM/SGLang

3. **Test other architectures:**
   - Mistral, Mixtral, Phi, Gemma

4. **Production deployment:**
   - Add request batching
   - Enable authentication
   - Set up monitoring
