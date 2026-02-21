# LoRA (Low-Rank Adaptation)

**Status:** Production Ready (Offline Merging)
**Last Updated:** February 2026

---

## Overview

LoRA enables efficient fine-tuning by decomposing weight updates into low-rank matrices:

```
W_new = W + ΔW, where ΔW = B @ A

W: Original weight (d × k)
B: Down-projection (d × r)
A: Up-projection (r × k)
r: Rank (8, 16, or 32)
```

**Benefits:**
- 100-1000x fewer parameters to train
- Minimal memory overhead during inference
- Multiple adapters can be switched/combined
- No quality loss when properly trained

---

## Two Approaches

### 1. Offline Merging (Recommended)

Merge LoRA weights into base model before inference.

```rust
// Load base weights and adapter
let mut base_q_proj = load_weights("model/q_proj.bin");
let adapter = LoRAAdapter::load_from_directory("adapters/my_lora")?;
let lora_weights = adapter.get_weights("q_proj", 0).unwrap();

// Merge: W_new = W_base + scaling * B @ A
lora_weights.merge_into_base(&mut base_q_proj)?;

// Use normally - zero runtime overhead!
let session = InferenceSession::new(backend, merged_model)?;
```

**Benefits:** Zero runtime overhead, simple deployment.
**Limitations:** Cannot switch adapters dynamically.

### 2. Online Application (Advanced)

Apply LoRA during inference for dynamic adapter switching.

```rust
let mut lora_manager = LoRAManager::new();
lora_manager.register(adapter);
lora_manager.activate("my_adapter")?;

// During forward pass
manager.apply_adapters("q_proj", layer_idx, &input, &mut output, batch_size);
```

**Benefits:** Dynamic switching, multi-adapter support.
**Status:** Infrastructure complete, model integration pending.

---

## API Reference

### Core Types

```rust
pub struct LoRAConfig {
    pub r: usize,                    // Rank (8, 16, 32)
    pub alpha: f32,                  // Scaling factor
    pub dropout: f32,                // Training dropout
    pub target_modules: Vec<String>, // Modules to adapt
}

pub struct LoRAWeights {
    pub lora_a: Vec<f32>,  // Up-projection (r × k)
    pub lora_b: Vec<f32>,  // Down-projection (d × r)
    pub d: usize,          // Output dimension
    pub k: usize,          // Input dimension
    pub r: usize,          // Rank
    pub scaling: f32,      // alpha / r
}

pub struct LoRAAdapter {
    pub name: String,
    pub config: LoRAConfig,
    weights: HashMap<String, HashMap<usize, LoRAWeights>>,
}

pub struct LoRAManager {
    active_adapters: Vec<LoRAAdapter>,
    registry: HashMap<String, LoRAAdapter>,
}
```

### Key Methods

```rust
impl LoRAWeights {
    // Apply LoRA: output += scaling * (input @ A @ B)
    pub fn apply(&self, input: &[f32], output: &mut [f32], batch_size: usize);

    // Merge into base weights: W_new = W + scaling * B @ A
    pub fn merge_into_base(&self, base_weights: &mut [f32]) -> Result<()>;
}

impl LoRAAdapter {
    pub fn new(name: String, config: LoRAConfig) -> Self;
    pub fn load_from_directory(path: &Path) -> Result<Self>;
    pub fn add_weights(&mut self, module: &str, layer: usize, weights: LoRAWeights);
    pub fn get_weights(&self, module: &str, layer: usize) -> Option<LoRAWeights>;
}

impl LoRAManager {
    pub fn register(&mut self, adapter: LoRAAdapter);
    pub fn activate(&mut self, name: &str) -> Result<()>;
    pub fn deactivate(&mut self, name: &str);
    pub fn apply_adapters(&self, module: &str, layer: usize, input: &[f32], output: &mut [f32], batch_size: usize);
}
```

---

## Usage Examples

### Basic Usage

```rust
use rullur_executor::{LoRAAdapter, LoRAConfig, LoRAWeights};

let config = LoRAConfig {
    r: 16,
    alpha: 32.0,
    dropout: 0.0,
    target_modules: vec!["q_proj".into(), "v_proj".into()],
};

let mut adapter = LoRAAdapter::new("my_adapter".to_string(), config);
let weights = LoRAWeights::new(4096, 4096, 16, 32.0);
adapter.add_weights("q_proj", 0, weights);
```

### Multi-Adapter Inference

```rust
let mut manager = LoRAManager::new();
manager.register(adapter1);
manager.register(adapter2);

// Activate both
manager.activate("adapter1")?;
manager.activate("adapter2")?;

// Both applied: output = base + adapter1_delta + adapter2_delta
```

---

## Performance

### Memory Overhead

```
Base model: 7B parameters = 28 GB (FP32)
LoRA r=16:  ~84M parameters = 336 MB (FP32)
Overhead: 336 MB / 28 GB = 1.2%

5 adapters @ r=16: ~1.7 GB (6% overhead)
10 adapters @ r=16: ~3.4 GB (12% overhead)
```

### Compute Overhead

| Mode | Overhead |
|------|----------|
| Offline merging | 0% |
| Online (r=16, d=4096) | ~0.8% per adapter |

---

## File Format

```
adapter_directory/
├── config.json          # LoRA configuration
├── layer_0_q_proj.bin   # Layer 0, Q projection
├── layer_0_v_proj.bin   # Layer 0, V projection
├── ...
└── layer_31_v_proj.bin
```

**Binary format:**
```
[lora_a: r×k floats] [lora_b: d×r floats]
Little-endian f32 format
```

---

## Architecture

```
┌────────────────────────────────────┐
│       Application Layer            │
│  TextGenerator + LoRAManager       │
└──────────────┬─────────────────────┘
               │
┌──────────────▼─────────────────────┐
│         LoRA Manager               │
│  - Multiple adapter management     │
│  - Activation/deactivation         │
│  - Applies deltas to activations   │
└──────────────┬─────────────────────┘
               │
┌──────────────▼─────────────────────┐
│       Inference Session            │
│  - Runs compute graph              │
│  - Uses merged weights OR receives │
│    LoRA-modified activations       │
└────────────────────────────────────┘
```

---

## Implementation Status

### Complete
- LoRA core types and operations
- Offline merging (`merge_into_base`)
- Multi-adapter manager
- Generator integration
- 8/8 tests passing

### Pending (for full online support)
- Model architecture integration
- SafeTensors/PEFT format loading
- SIMD optimization

---

## Recommendations

**For Production:** Use offline merging with `merge_into_base()` for zero overhead.

**For Research/Multi-task:** Use online application when model integration is complete.

---

## Future Enhancements

1. **File Loading** - SafeTensors/PEFT format support
2. **Optimizations** - SIMD-optimized LoRA application
3. **Advanced Features** - QLoRA, adapter composition, interpolation
