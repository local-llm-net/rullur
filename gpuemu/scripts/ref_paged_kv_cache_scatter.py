#!/usr/bin/env python3
"""gpuemu reference for paged_kv_cache_scatter (fp64).

gpuemu protocol (stdin JSON -> stdout JSON):
  stdin:  {"inputs": {name: tensor_dict, ...}, "kwargs": {...}}
  stdout: tensor_dict  (single output = stacked [k_cache_out, v_cache_out])

tensor_dict = {"shape": [...], "dtype": "float64", "data": <base64 bytes>}

The reference computes the CORRECT scatter math (no .cu bugs) and returns the
updated KV cache stacked as output[0]=K, output[1]=V.
"""
import sys
import os
import json
import base64
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from paged_kernels_ref import ref_scatter_fp64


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

    new_k = inputs["new_k"].astype(np.float32)
    new_v = inputs["new_v"].astype(np.float32)
    k_cache = inputs["k_cache"].astype(np.float32)
    v_cache = inputs["v_cache"].astype(np.float32)
    block_tables = inputs["block_tables"].astype(np.int32)
    seq_lens = inputs["seq_lens"].astype(np.int32)

    layer_idx = int(kw["layer_idx"])
    num_kv_heads = int(kw["num_kv_heads"])
    head_dim = int(kw["head_dim"])
    block_size = int(kw["block_size"])
    num_blocks = int(kw["num_blocks"])
    max_num_blocks_per_seq = int(kw["max_num_blocks_per_seq"])

    k_out, v_out = ref_scatter_fp64(new_k, new_v, k_cache, v_cache, block_tables,
                                    seq_lens, layer_idx, num_kv_heads, head_dim,
                                    block_size, num_blocks,
                                    max_num_blocks_per_seq)
    # Stack so gpuemu compares one tensor: [2, layers, blocks, block_size, kv_hidden]
    stacked = np.stack([k_out, v_out]).astype(np.float64)
    json.dump(encode_tensor(stacked), sys.stdout)


if __name__ == "__main__":
    main()