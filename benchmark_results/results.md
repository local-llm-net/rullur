# Rullur Benchmark Results

| Benchmark | TTFT (ms) | TPOT (ms) | Latency (ms) | Throughput (tok/s) | Memory (MB) |
|-----------|-----------|-----------|--------------|-------------------|-------------|
| prefill_seq128_batch1 | 0.16 | 0.00 | 0.16 | 778575.59 | 100.00 |
| decode_seq128_batch1 | 0.00 | 0.11 | 14.40 | 8886.72 | 100.00 |
| e2e_in128_out128_batch1 | 0.16 | 0.12 | 14.77 | 8664.32 | 100.00 |
| multi_model_n2_batch1 | 6.45 | 0.05 | 12.90 | 20.00 | 170.00 |
| multi_model_n4_batch1 | 6.43 | 0.05 | 25.71 | 20.00 | 310.00 |
| multi_model_n8_batch1 | 6.41 | 0.05 | 51.30 | 20.00 | 590.00 |
| model_switching_overhead | 0.01 | 0.00 | 0.01 | 0.00 | 0.00 |
| gemm_128x128_batch1 | 0.04 | 0.00 | 0.04 | 26431.52 | 0.00 |
| rmsnorm_1x128_batch128 | 0.00 | 0.00 | 0.00 | 214537.49 | 0.00 |
| memory_pool_100_allocs | 0.01 | 0.00 | 0.01 | 16142284.55 | 0.00 |

## Configuration

- Input Length: 128
- Output Length: 128
- Batch Size: 1
- Backend: cpu
- Iterations: 100
