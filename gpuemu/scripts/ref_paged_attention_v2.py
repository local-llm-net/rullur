#!/usr/bin/env python3
"""gpuemu reference for paged_attention_v2 (fp64).

gpuemu protocol (stdin JSON -> stdout JSON):
  stdin:  {"inputs": {name: tensor_dict, ...}, "kwargs": {...}}
  stdout: tensor_dict  (single output = attention output [batch, num_heads, head_dim])

Computes the CORRECT GQA paged decode attention (no .cu bugs) and returns the
output. Independent of the V2 kernel's warp-reduce scheme.
"""
import sys
import os
import json
import base64
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paged_kernels_ref import ref_paged_attention_fp64


def decode_tensor(tensor_dict):
    shape = tensor_dict["shape"]
    dtype = np.dtype(tensor_dict["dtype"])
    data = base64.b64decode(tensor_dict["data"])
    return np.frombuffer(data, dtype=dtype).reshape(shape).copy()


def encode_tensor(arr):
    arr = np.ascontiguousarray(arr)
    return {
        "shape": list(arr.shape),
        "dtype": str(arr.dtype),
        "data": base64.b64encode(arr.tobytes()).decode("utf-8"),
    }


def main():
    req = json.load(sys.stdin)
    inputs = {name: decode_tensor(t) for name, t in req["inputs"].items()}
    kw = req.get("kwargs", {})

    query = inputs["query"].astype(np.float32)
    k_cache = inputs["k_cache"].astype(np.float32)
    v_cache = inputs["v_cache"].astype(np.float32)
    block_tables = inputs["block_tables"].astype(np.int32)
    seq_lens = inputs["seq_lens"].astype(np.int32)

    layer_idx = int(kw["layer_idx"])
    num_heads = int(kw["num_heads"])
    num_kv_heads = int(kw["num_kv_heads"])
    head_dim = int(kw["head_dim"])
    block_size = int(kw["block_size"])
    num_blocks = int(kw["num_blocks"])
    max_num_blocks_per_seq = int(kw["max_num_blocks_per_seq"])

    out = ref_paged_attention_fp64(query, k_cache, v_cache, block_tables,
                                   seq_lens, layer_idx, num_heads, num_kv_heads,
                                   head_dim, block_size, num_blocks,
                                   max_num_blocks_per_seq)
    json.dump(encode_tensor(out.astype(np.float64)), sys.stdout)


if __name__ == "__main__":
    main()