# Distributed Inference Topology

## Scenario 1: Single Machine, Multiple GPUs (Tensor Parallelism)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                            Machine: 192.168.1.10                             │
│                                                                               │
│  ┌─────────────────────────────────────────────────────────────────────┐   │
│  │                        Model Layer (e.g., FFN)                       │   │
│  │                     Total params: 4096 → 11008                       │   │
│  └─────────────────────────────────────────────────────────────────────┘   │
│                                    │                                          │
│                          Split across 4 GPUs                                 │
│                                    │                                          │
│  ┌──────────────┬──────────────┬──────────────┬──────────────┐             │
│  │              │              │              │              │             │
│  │   Rank 0     │   Rank 1     │   Rank 2     │   Rank 3     │             │
│  │   GPU 0      │   GPU 1      │   GPU 2      │   GPU 3      │             │
│  │   (CUDA:0)   │   (CUDA:1)   │   (CUDA:2)   │   (CUDA:3)   │             │
│  │              │              │              │              │             │
│  │  Weight:     │  Weight:     │  Weight:     │  Weight:     │             │
│  │  4096→2752   │  4096→2752   │  4096→2752   │  4096→2752   │             │
│  │              │              │              │              │             │
│  └──────┬───────┴──────┬───────┴──────┬───────┴──────┬───────┘             │
│         │              │              │              │                       │
│         └──────────────┼──────────────┼──────────────┘                       │
│                        │              │                                      │
│              ┌─────────▼──────────────▼─────────┐                           │
│              │      NCCL All-Reduce             │                           │
│              │   (GPU-to-GPU via PCIe/NVLink)   │                           │
│              │   • Bandwidth: 600 GB/s          │                           │
│              │   • Latency: ~10 μs              │                           │
│              └──────────────────────────────────┘                           │
│                                                                               │
└───────────────────────────────────────────────────────────────────────────────┘

Flow for Column-Parallel Layer:
═══════════════════════════════════

Input: [batch=1, seq=128, hidden=4096]
  │
  ├─► GPU 0: matmul with [4096, 2752] → [1, 128, 2752]
  ├─► GPU 1: matmul with [4096, 2752] → [1, 128, 2752]
  ├─► GPU 2: matmul with [4096, 2752] → [1, 128, 2752]
  └─► GPU 3: matmul with [4096, 2752] → [1, 128, 2752]
       │
       └─► All-Gather (NCCL) → [1, 128, 11008]

Flow for Row-Parallel Layer:
════════════════════════════

Input: [1, 128, 11008] (already sharded across GPUs)
  │
  ├─► GPU 0: [1, 128, 2752] @ [4096, 2752].T → [1, 128, 4096]
  ├─► GPU 1: [1, 128, 2752] @ [4096, 2752].T → [1, 128, 4096]
  ├─► GPU 2: [1, 128, 2752] @ [4096, 2752].T → [1, 128, 4096]
  └─► GPU 3: [1, 128, 2752] @ [4096, 2752].T → [1, 128, 4096]
       │
       └─► All-Reduce (NCCL) → Sum → [1, 128, 4096]
```

---

## Scenario 2: Multiple Machines, Multiple GPUs (Hybrid Parallelism)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                         Node 0: 192.168.1.10                                 │
│                    NNG Receiver: tcp://0.0.0.0:9000                          │
│                                                                               │
│  ┌──────────────────────────────────────────────────────────────┐           │
│  │  Tensor Parallel Group 0 (TP=4)                              │           │
│  │                                                               │           │
│  │  ┌─────────┬─────────┬─────────┬─────────┐                  │           │
│  │  │ Rank 0  │ Rank 1  │ Rank 2  │ Rank 3  │                  │           │
│  │  │ GPU 0   │ GPU 1   │ GPU 2   │ GPU 3   │                  │           │
│  │  │ Layer   │ Layer   │ Layer   │ Layer   │                  │           │
│  │  │ 0-7     │ 0-7     │ 0-7     │ 0-7     │                  │           │
│  │  └────┬────┴────┬────┴────┬────┴────┬────┘                  │           │
│  │       │         │         │         │                        │           │
│  │       └─────────┴────┬────┴─────────┘                        │           │
│  │                      │                                        │           │
│  │            ┌─────────▼─────────┐                             │           │
│  │            │  NCCL All-Reduce  │                             │           │
│  │            │  (Intra-Node)     │                             │           │
│  │            │  600 GB/s         │                             │           │
│  │            └───────────────────┘                             │           │
│  └──────────────────────────────────────────────────────────────┘           │
└────────────────────────────────┬──────────────────────────────────────────────┘
                                 │
                         NNG Socket (TCP)
                    Inter-Node Communication
                      • 10-100 Gb/s Ethernet
                      • ~100 μs latency
                                 │
┌────────────────────────────────▼──────────────────────────────────────────────┐
│                         Node 1: 192.168.1.11                                 │
│                    NNG Receiver: tcp://0.0.0.0:9001                          │
│                                                                               │
│  ┌──────────────────────────────────────────────────────────────┐           │
│  │  Tensor Parallel Group 1 (TP=4)                              │           │
│  │                                                               │           │
│  │  ┌─────────┬─────────┬─────────┬─────────┐                  │           │
│  │  │ Rank 4  │ Rank 5  │ Rank 6  │ Rank 7  │                  │           │
│  │  │ GPU 0   │ GPU 1   │ GPU 2   │ GPU 3   │                  │           │
│  │  │ Layer   │ Layer   │ Layer   │ Layer   │                  │           │
│  │  │ 8-15    │ 8-15    │ 8-15    │ 8-15    │                  │           │
│  │  └────┬────┴────┬────┴────┬────┴────┬────┘                  │           │
│  │       │         │         │         │                        │           │
│  │       └─────────┴────┬────┴─────────┘                        │           │
│  │                      │                                        │           │
│  │            ┌─────────▼─────────┐                             │           │
│  │            │  NCCL All-Reduce  │                             │           │
│  │            │  (Intra-Node)     │                             │           │
│  │            │  600 GB/s         │                             │           │
│  │            └───────────────────┘                             │           │
│  └──────────────────────────────────────────────────────────────┘           │
└────────────────────────────────┬──────────────────────────────────────────────┘
                                 │
                         NNG Socket (TCP)
                                 │
┌────────────────────────────────▼──────────────────────────────────────────────┐
│                         Node 2: 192.168.1.12                                 │
│                    NNG Receiver: tcp://0.0.0.0:9002                          │
│                                                                               │
│  ┌──────────────────────────────────────────────────────────────┐           │
│  │  Tensor Parallel Group 2 (TP=4)                              │           │
│  │                                                               │           │
│  │  ┌─────────┬─────────┬─────────┬─────────┐                  │           │
│  │  │ Rank 8  │ Rank 9  │ Rank 10 │ Rank 11 │                  │           │
│  │  │ GPU 0   │ GPU 1   │ GPU 2   │ GPU 3   │                  │           │
│  │  │ Layer   │ Layer   │ Layer   │ Layer   │                  │           │
│  │  │ 16-23   │ 16-23   │ 16-23   │ 16-23   │                  │           │
│  │  └────┬────┴────┬────┴────┬────┴────┬────┘                  │           │
│  │       │         │         │         │                        │           │
│  │       └─────────┴────┬────┴─────────┘                        │           │
│  │                      │                                        │           │
│  │            ┌─────────▼─────────┐                             │           │
│  │            │  NCCL All-Reduce  │                             │           │
│  │            │  (Intra-Node)     │                             │           │
│  │            │  600 GB/s         │                             │           │
│  │            └───────────────────┘                             │           │
│  └──────────────────────────────────────────────────────────────┘           │
└───────────────────────────────────────────────────────────────────────────────┘
```

---

## Communication Pattern Details

### Intra-Node (Same Machine)
```
┌──────────────────────────────────────────────────────────┐
│  Use NCCL for GPU-to-GPU communication                   │
│                                                           │
│  GPU 0 ◄──────────────────────► GPU 1                   │
│    ▲                                ▲                     │
│    │          PCIe/NVLink           │                     │
│    │       (600 GB/s bandwidth)     │                     │
│    │                                │                     │
│    ▼                                ▼                     │
│  GPU 2 ◄──────────────────────► GPU 3                   │
│                                                           │
│  Operations:                                              │
│  • All-Reduce (sum partial results)                      │
│  • All-Gather (concatenate sharded outputs)              │
│  • Broadcast (distribute full tensor)                    │
│                                                           │
│  Latency: ~10 μs                                         │
│  Bandwidth: 300-600 GB/s (depending on topology)         │
└──────────────────────────────────────────────────────────┘
```

### Inter-Node (Different Machines)
```
┌──────────────────────────────────────────────────────────┐
│  Use NNG for machine-to-machine communication            │
│                                                           │
│  Node 0 (192.168.1.10)                                   │
│    ├─► NNG Push Socket                                   │
│    │   tcp://192.168.1.11:9001 ────┐                    │
│    │   tcp://192.168.1.12:9002 ──┐ │                    │
│    │                              │ │                     │
│    └─► NNG Pull Socket            │ │                     │
│        tcp://0.0.0.0:9000         │ │                     │
│                                   │ │                     │
│  Node 1 (192.168.1.11)            │ │                     │
│    ├─► NNG Push Socket            │ │                     │
│    │   tcp://192.168.1.10:9000 ◄─┘ │                    │
│    │   tcp://192.168.1.12:9002 ──┐ │                    │
│    │                              │ │                     │
│    └─► NNG Pull Socket            │ │                     │
│        tcp://0.0.0.0:9001 ◄───────┘ │                    │
│                                     │                     │
│  Node 2 (192.168.1.12)              │                     │
│    ├─► NNG Push Socket              │                     │
│    │   tcp://192.168.1.10:9000 ◄───┤                    │
│    │   tcp://192.168.1.11:9001 ◄───┘                    │
│    │                                                      │
│    └─► NNG Pull Socket                                   │
│        tcp://0.0.0.0:9002                                │
│                                                           │
│  Operations:                                              │
│  • Send/Recv (point-to-point)                            │
│  • Pipeline stage boundaries                             │
│  • Activation passing between layers                     │
│                                                           │
│  Latency: ~100 μs                                        │
│  Bandwidth: 10-100 Gb/s (network dependent)              │
└──────────────────────────────────────────────────────────┘
```

---

## Example: LLaMA-70B Inference (8 GPUs across 2 Nodes)

```
┌─────────────────────────────────────────────────────────────────────────────┐
│                              REQUEST FLOW                                    │
└─────────────────────────────────────────────────────────────────────────────┘

Input: "The quick brown fox" → Token IDs: [464, 4996, 17354, 1701, 29916]

┌──────────────────────────────────────────────────────────────────┐
│ Node 0 - Ranks 0-3 (Layers 0-39)                                │
├──────────────────────────────────────────────────────────────────┤
│                                                                   │
│ 1. ParallelEmbedding (Vocab split 4-ways)                       │
│    ┌────────┬────────┬────────┬────────┐                        │
│    │Rank 0  │Rank 1  │Rank 2  │Rank 3  │                        │
│    │Vocab   │Vocab   │Vocab   │Vocab   │                        │
│    │0-8K    │8-16K   │16-24K  │24-32K  │                        │
│    └───┬────┴───┬────┴───┬────┴───┬────┘                        │
│        │        │        │        │                              │
│        └────────┴───┬────┴────────┘                              │
│                     │ NCCL All-Reduce                            │
│                     ▼                                             │
│              [1, 5, 4096]                                        │
│                                                                   │
│ 2. Attention Block (Tensor Parallel)                            │
│    Q,K,V: ColumnParallel(4096 → 4096)                           │
│    ┌────────┬────────┬────────┬────────┐                        │
│    │Q: 1024 │Q: 1024 │Q: 1024 │Q: 1024 │                        │
│    │K: 1024 │K: 1024 │K: 1024 │K: 1024 │                        │
│    │V: 1024 │V: 1024 │V: 1024 │V: 1024 │                        │
│    └───┬────┴───┬────┴───┬────┴───┬────┘                        │
│        │        │        │        │                              │
│        └────────┴───┬────┴────────┘                              │
│                     │ NCCL All-Gather                            │
│                     ▼                                             │
│         Attention([1,5,4096]) → [1,5,4096]                       │
│                                                                   │
│    O: RowParallel(4096 → 4096)                                   │
│    ┌────────┬────────┬────────┬────────┐                        │
│    │O: 1024 │O: 1024 │O: 1024 │O: 1024 │                        │
│    └───┬────┴───┬────┴───┬────┴───┬────┘                        │
│        │        │        │        │                              │
│        └────────┴───┬────┴────────┘                              │
│                     │ NCCL All-Reduce (Sum)                      │
│                     ▼                                             │
│              [1, 5, 4096]                                        │
│                                                                   │
│ 3. FFN Block (Tensor Parallel)                                  │
│    Gate & Up: ColumnParallel(4096 → 11008)                      │
│    ┌────────┬────────┬────────┬────────┐                        │
│    │2752    │2752    │2752    │2752    │                        │
│    └───┬────┴───┬────┴───┬────┴───┬────┘                        │
│        │SwiGLU  │SwiGLU  │SwiGLU  │SwiGLU │                     │
│        │        │        │        │                              │
│    Down: RowParallel(11008 → 4096)                              │
│    ┌────────┬────────┬────────┬────────┐                        │
│    │2752    │2752    │2752    │2752    │                        │
│    └───┬────┴───┬────┴───┬────┴───┬────┘                        │
│        │        │        │        │                              │
│        └────────┴───┬────┴────────┘                              │
│                     │ NCCL All-Reduce (Sum)                      │
│                     ▼                                             │
│              [1, 5, 4096]                                        │
│                                                                   │
│    ... Repeat for layers 0-39 ...                               │
│                     │                                             │
│                     ▼                                             │
│              [1, 5, 4096]                                        │
└─────────────────────┬─────────────────────────────────────────────┘
                      │
                      │ NNG Send (Pipeline Parallel)
                      │ Node 0 Rank 0 → Node 1 Rank 4
                      │ tcp://192.168.1.11:9004
                      │
┌─────────────────────▼─────────────────────────────────────────────┐
│ Node 1 - Ranks 4-7 (Layers 40-79)                                │
├──────────────────────────────────────────────────────────────────┤
│                                                                   │
│    Same structure as Node 0...                                   │
│    Process through layers 40-79                                  │
│                     │                                             │
│                     ▼                                             │
│              [1, 5, 4096]                                        │
│                                                                   │
│ 4. Output Head (Tensor Parallel)                                │
│    LM Head: ColumnParallel(4096 → 32000)                        │
│    ┌────────┬────────┬────────┬────────┐                        │
│    │Vocab   │Vocab   │Vocab   │Vocab   │                        │
│    │0-8K    │8-16K   │16-24K  │24-32K  │                        │
│    └───┬────┴───┬────┴───┬────┴───┬────┘                        │
│        │        │        │        │                              │
│        └────────┴───┬────┴────────┘                              │
│                     │ NCCL All-Gather                            │
│                     ▼                                             │
│         Logits: [1, 5, 32000]                                    │
│                     │                                             │
│                     │ Argmax (on Rank 4)                         │
│                     ▼                                             │
│           Next Token: 338 ("jumps")                              │
└──────────────────────────────────────────────────────────────────┘
```

---

## Performance Characteristics

### Single Node (4 GPUs)
```
┌──────────────────────────────────────────────────────┐
│ Configuration: 4x A100 GPUs, NVLink                  │
├──────────────────────────────────────────────────────┤
│ Model: LLaMA-13B                                     │
│ Batch Size: 1                                        │
│ Sequence Length: 2048                                │
├──────────────────────────────────────────────────────┤
│ Without TP:                                          │
│   • Memory per GPU: OOM (>80GB)                      │
│   • Throughput: N/A                                  │
│                                                       │
│ With TP=4:                                           │
│   • Memory per GPU: ~18GB                            │
│   • Throughput: 120 tokens/sec                       │
│   • Communication overhead: 5%                       │
│   • Scaling efficiency: 95%                          │
│                                                       │
│ Breakdown:                                           │
│   Compute: 19ms per token                           │
│   NCCL All-Reduce: 1ms per token                    │
│   NCCL All-Gather: 0.5ms per token                  │
└──────────────────────────────────────────────────────┘
```

### Multi-Node (2 Nodes, 8 GPUs)
```
┌──────────────────────────────────────────────────────┐
│ Configuration: 2 nodes × 4 A100 GPUs                 │
│                100 Gb/s Ethernet                     │
├──────────────────────────────────────────────────────┤
│ Model: LLaMA-70B                                     │
│ Strategy: Pipeline Parallel (PP=2) + Tensor (TP=4)  │
│ Batch Size: 1                                        │
├──────────────────────────────────────────────────────┤
│ Memory per GPU: ~28GB                                │
│ Throughput: 45 tokens/sec                            │
│ Communication overhead: 15%                          │
│ Scaling efficiency: 85%                              │
│                                                       │
│ Breakdown:                                           │
│   Compute: 20ms per token                           │
│   NCCL (intra-node): 1ms per token                  │
│   NNG (inter-node): 2ms per token                   │
│   Pipeline bubble: 1ms per token                    │
└──────────────────────────────────────────────────────┘
```

---

## Configuration Example

### Single Node (4 GPUs)
```bash
# Node 0
export MASTER_ADDR=192.168.1.10
export MASTER_PORT=9000
export WORLD_SIZE=4
export LOCAL_WORLD_SIZE=4

# Start ranks
RANK=0 CUDA_VISIBLE_DEVICES=0 ./rullur-serve &
RANK=1 CUDA_VISIBLE_DEVICES=1 ./rullur-serve &
RANK=2 CUDA_VISIBLE_DEVICES=2 ./rullur-serve &
RANK=3 CUDA_VISIBLE_DEVICES=3 ./rullur-serve &
```

### Multi-Node (2 Nodes, 8 GPUs Total)
```bash
# Node 0 (192.168.1.10)
export MASTER_ADDR=192.168.1.10
export MASTER_PORT=9000
export WORLD_SIZE=8
export LOCAL_WORLD_SIZE=4

RANK=0 CUDA_VISIBLE_DEVICES=0 ./rullur-serve &
RANK=1 CUDA_VISIBLE_DEVICES=1 ./rullur-serve &
RANK=2 CUDA_VISIBLE_DEVICES=2 ./rullur-serve &
RANK=3 CUDA_VISIBLE_DEVICES=3 ./rullur-serve &

# Node 1 (192.168.1.11)
export MASTER_ADDR=192.168.1.10
export MASTER_PORT=9000
export WORLD_SIZE=8
export LOCAL_WORLD_SIZE=4

RANK=4 CUDA_VISIBLE_DEVICES=0 ./rullur-serve &
RANK=5 CUDA_VISIBLE_DEVICES=1 ./rullur-serve &
RANK=6 CUDA_VISIBLE_DEVICES=2 ./rullur-serve &
RANK=7 CUDA_VISIBLE_DEVICES=3 ./rullur-serve &
```

---

## Communication Protocol Details

### NCCL (Intra-Node)
```
Used for: GPU-to-GPU within same machine
Protocols: PCIe, NVLink, NVSwitch
Benefits:
  • Zero-copy between GPU memory
  • Hardware-accelerated operations
  • Minimal CPU involvement
  • Optimal for frequent, small messages
```

### NNG (Inter-Node)
```
Used for: Machine-to-machine communication
Protocol: TCP/IP over Ethernet/InfiniBand
Benefits:
  • Simple, reliable transport
  • Works across any network
  • Easy to debug and monitor
  • Good for infrequent, large messages
```
