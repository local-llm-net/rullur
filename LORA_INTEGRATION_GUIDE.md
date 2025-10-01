# LoRA Integration Guide

## Overview

LoRA (Low-Rank Adaptation) integration in Rullur supports two approaches:
1. **Offline Merging** - Merge LoRA weights into base model before inference (zero runtime overhead)
2. **Online Application** - Apply LoRA during inference (requires model architecture awareness)

## Architecture

```
┌────────────────────────────────────────────────────────────┐
│                    Application Layer                        │
│  ┌──────────────┐  ┌───────────────┐  ┌─────────────────┐ │
│  │TextGenerator │  │StreaminGen    │  │SpeculativeGen   │ │
│  │+ LoRAManager │  │               │  │                 │ │
│  └──────┬───────┘  └───────────────┘  └─────────────────┘ │
└─────────┼──────────────────────────────────────────────────┘
          │ uses
          ▼
┌────────────────────────────────────────────────────────────┐
│                   LoRA Manager                             │
│  - Manages multiple adapters                               │
│  - Activation/deactivation                                 │
│  - Applies LoRA deltas to activations                      │
└────────────────────────────────────────────────────────────┘
          │
          ▼
┌────────────────────────────────────────────────────────────┐
│                   Inference Session                        │
│  - Runs compute graph                                      │
│  - No LoRA awareness (uses merged weights OR receives      │
│    LoRA-modified activations from higher layer)            │
└────────────────────────────────────────────────────────────┘
```

## Approach 1: Offline Merging (Recommended)

**Best for:** Production inference, single adapter, maximum performance

### Process

```rust
use rullur_executor::{LoRAAdapter, LoRAWeights};

// 1. Load base model weights
let mut base_q_proj = load_weights("model/q_proj_layer_0.bin");

// 2. Load LoRA adapter
let adapter = LoRAAdapter::load_from_directory("adapters/my_lora")?;

// 3. Get LoRA weights for specific layer
let lora_weights = adapter.get_weights("q_proj", 0).unwrap();

// 4. Merge offline: W_new = W_base + scaling * B @ A
lora_weights.merge_into_base(&mut base_q_proj)?;

// 5. Save merged weights
save_weights("model/q_proj_layer_0_merged.bin", &base_q_proj);

// 6. Load model with merged weights - zero runtime overhead!
let session = InferenceSession::new(backend, load_merged_model())?;
```

### Benefits
- **Zero runtime overhead** - LoRA is baked into weights
- **Simple deployment** - no special runtime support needed
- **Maximum performance** - same as base model inference

### Limitations
- Cannot switch adapters dynamically
- Requires separate merged weights for each adapter
- Need to re-merge if adapter changes

## Approach 2: Online Application (Advanced)

**Best for:** Multi-adapter inference, dynamic adapter switching, research

### Current Status

✅ **Infrastructure Complete**
- `LoRAManager` for managing multiple adapters
- `LoRAWeights.apply()` for applying LoRA deltas
- `TextGenerator` has `lora_manager` field
- Multi-adapter support

⚠️ **Integration Pending**
- Requires model architecture awareness
- Needs intermediate activation access
- Not yet integrated with InferenceSession

### How It Would Work

```rust
use rullur_executor::{TextGenerator, GenerationConfig, LoRAManager, LoRAAdapter};

// 1. Create LoRA manager
let mut lora_manager = LoRAManager::new();

// 2. Register adapters
let adapter1 = LoRAAdapter::load_from_directory("adapters/task_a")?;
let adapter2 = LoRAAdapter::load_from_directory("adapters/task_b")?;
lora_manager.register(adapter1);
lora_manager.register(adapter2);

// 3. Activate adapters
lora_manager.activate("task_a")?;

// 4. Create generator with LoRA
let session = Arc::new(InferenceSession::new(backend, graph)?);
let config = GenerationConfig::default();
let mut generator = TextGenerator::with_lora(session, config, lora_manager);

// 5. Generate with LoRA applied
let tokens = generator.generate(&prompt)?;

// 6. Switch adapters dynamically
generator.lora_manager_mut().unwrap().deactivate("task_a");
generator.lora_manager_mut().unwrap().activate("task_b")?;

// 7. Generate with different adapter
let tokens2 = generator.generate(&prompt)?;
```

### Integration Points

For online LoRA application, integration happens at each GEMM operation:

```rust
// Pseudo-code for how it would work inside model forward pass:

// 1. Standard GEMM
let mut hidden = input @ q_proj_weights;  // (batch, seq, hidden)

// 2. Apply LoRA (if adapters active)
if let Some(lora_manager) = &self.lora_manager {
    let input_flat = flatten_to_2d(input);  // (batch*seq, hidden)
    let mut hidden_flat = flatten_to_2d(hidden);  // (batch*seq, hidden)

    // Apply all active adapters
    lora_manager.apply_adapters(
        "q_proj",           // module name
        layer_idx,          // layer index
        &input_flat,        // input activations
        &mut hidden_flat,   // output to modify
        batch_size * seq_len,
    );

    hidden = reshape(hidden_flat);
}

// 3. Continue with next operations
let output = attention(hidden, ...);
```

## Performance Comparison

### Offline Merging
```
Memory Overhead:  0 bytes (merged into base)
Compute Overhead: 0% (no additional operations)
Flexibility:      Low (fixed adapter)
Best For:         Production deployment
```

### Online Application
```
Memory Overhead:  ~1-2% per adapter (e.g., 336MB for r=16 on 7B model)
Compute Overhead: ~0.8% per adapter (O(2*r/d) where r=16, d=4096)
Flexibility:      High (dynamic switching)
Best For:         Research, multi-task serving
```

## Usage Examples

### Example 1: Fine-tuned Chat Model (Offline)

```rust
// Merge LoRA into base weights
let adapter = LoRAAdapter::load_from_directory("chat_adapter")?;
merge_all_layers(&mut base_model, &adapter)?;

// Use normally - LoRA is invisible at runtime
let session = create_session(base_model)?;
let mut generator = TextGenerator::new(session, config);
let response = generator.generate(&prompt)?;
```

### Example 2: Multi-Domain Assistant (Online - Future)

```rust
// Setup
let mut lora_manager = LoRAManager::new();
lora_manager.register(load_adapter("medical")?);
lora_manager.register(load_adapter("legal")?);
lora_manager.register(load_adapter("code")?);

let mut generator = TextGenerator::with_lora(session, config, lora_manager);

// Medical query
generator.lora_manager_mut().unwrap().activate("medical")?;
let medical_response = generator.generate(&medical_prompt)?;

// Legal query (switch adapter)
generator.lora_manager_mut().unwrap().deactivate("medical");
generator.lora_manager_mut().unwrap().activate("legal")?;
let legal_response = generator.generate(&legal_prompt)?;

// Multi-adapter (combine multiple)
generator.lora_manager_mut().unwrap().activate("medical")?;
generator.lora_manager_mut().unwrap().activate("code")?;
let combined_response = generator.generate(&complex_prompt)?;
```

## Implementation Status

### ✅ Complete

1. **LoRA Core** (`rullur-executor/src/lora.rs`)
   - LoRAConfig, LoRAWeights, LoRAAdapter
   - Offline merging (`merge_into_base`)
   - Online application (`apply`)
   - Multi-adapter manager

2. **Generator Integration** (`rullur-executor/src/generator.rs`)
   - TextGenerator has `lora_manager` field
   - `with_lora()` constructor
   - Accessor methods

3. **Testing**
   - 8 tests for LoRA functionality
   - All tests passing

### 🚧 Pending (For Full Online Support)

1. **Model Architecture Layer**
   - Expose intermediate activations from InferenceSession
   - OR build models with LoRA-aware forward passes
   - OR add LoRA micro-ops to compute graph

2. **Backend Integration**
   - Option A: Modify backends to apply LoRA after GEMM
   - Option B: Add LoRA as separate micro-op type
   - Option C: Application-level activation modification

3. **Tokenizer Integration**
   - Detokenization for StreamToken.text
   - Required for full end-to-end generation

## Recommendations

**For Production (Now):**
- Use offline merging with `merge_into_base()`
- Zero overhead, maximum performance
- Simple deployment

**For Research/Multi-task (Future):**
- Use online application when model integration complete
- Dynamic adapter switching
- Multi-adapter composition

## File Format

LoRA adapters should follow this structure:

```
adapter_directory/
├── config.json           # LoRA configuration
├── layer_0_q_proj.bin    # Layer 0 Q projection LoRA weights
├── layer_0_k_proj.bin    # Layer 0 K projection LoRA weights
├── layer_0_v_proj.bin    # Layer 0 V projection LoRA weights
├── layer_0_o_proj.bin    # Layer 0 O projection LoRA weights
├── ...
└── layer_N_*.bin         # Layer N LoRA weights
```

**Binary Format:**
```
[lora_a: r×k floats] [lora_b: d×r floats]
All values in little-endian f32 format
```

## API Reference

See [`LORA_IMPLEMENTATION.md`](./LORA_IMPLEMENTATION.md) for complete API documentation.

## Future Enhancements

1. **Model Integration** (1 week)
   - Expose intermediate activations
   - Integrate LoRA application into forward passes

2. **Advanced Features** (2 weeks)
   - QLoRA (quantized LoRA) support
   - Adapter composition/interpolation
   - Cached merged computations

3. **Optimizations** (1 week)
   - SIMD-optimized LoRA application
   - Batched adapter operations
   - Sparse adapter support

---

**Date:** 2025-10-01
**Status:** ✅ Offline merging ready, 🚧 Online application infrastructure complete
