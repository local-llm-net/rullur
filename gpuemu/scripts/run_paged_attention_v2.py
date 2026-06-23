#!/usr/bin/env python3
"""gpuemu op_script for paged_attention_v2 (runs the REAL CUDA kernel).

gpuemu protocol (stdin JSON -> stdout JSON):
  stdin:  {"inputs": {name: tensor_dict, ...}, "kwargs": {...}}
  stdout: tensor_dict  (single output = attention output [batch, num_heads, head_dim])

Compiles paged_attention.cu (extern-C launch_paged_attention_v2_fp32) into a
.so, calls it via ctypes with device pointers (torch-managed), and returns the
attention output.

FFI arg order (crates/rullur-cuda/src/ffi.rs:1007-1024 / paged_attention.cu:895):
  launch_paged_attention_v2_fp32(
    output, query, key_cache, value_cache, block_tables, seq_lens,
    batch_size, layer_idx, num_heads, num_kv_heads, head_dim,
    num_blocks, max_num_blocks_per_seq, scale, block_size, stream)

query (decode): [batch, num_heads, head_dim]  (flat [batch, num_heads*head_dim]
read as [batch, num_heads, head_dim] via q_offset = (b*num_heads + h)*head_dim).
"""
import sys
import os
import json
import base64
import ctypes
import math
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cuda_harness  # noqa: E402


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

    batch_size = query.shape[0]
    num_heads = int(kw["num_heads"])
    num_kv_heads = int(kw["num_kv_heads"])
    head_dim = int(kw["head_dim"])
    block_size = int(kw["block_size"])
    num_blocks = int(kw["num_blocks"])
    max_num_blocks_per_seq = int(kw["max_num_blocks_per_seq"])
    layer_idx = int(kw["layer_idx"])
    scale = 1.0 / math.sqrt(head_dim)

    out = np.zeros((batch_size, num_heads, head_dim), dtype=np.float32)

    lib = cuda_harness.load_lib()
    fn = lib.launch_paged_attention_v2_fp32
    fn.argtypes = [
        ctypes.c_void_p,  # output
        ctypes.c_void_p,  # query
        ctypes.c_void_p, ctypes.c_void_p,  # key_cache, value_cache
        ctypes.c_void_p, ctypes.c_void_p,  # block_tables, seq_lens
        ctypes.c_int,  # batch_size
        ctypes.c_int,  # layer_idx
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # num_heads, num_kv_heads, head_dim
        ctypes.c_int, ctypes.c_int,  # num_blocks, max_num_blocks_per_seq
        ctypes.c_float,  # scale
        ctypes.c_int,  # block_size
        ctypes.c_void_p,  # stream (0 = default)
    ]
    fn.restype = None

    d_q = cuda_harness.to_device(query, np.float32)
    d_kc = cuda_harness.to_device(k_cache, np.float32)
    d_vc = cuda_harness.to_device(v_cache, np.float32)
    d_bt = cuda_harness.to_device(block_tables, np.int32)
    d_sl = cuda_harness.to_device(seq_lens, np.int32)
    d_out = cuda_harness.to_device(out, np.float32)

    fn(cuda_harness.as_ptr(d_out), cuda_harness.as_ptr(d_q),
       cuda_harness.as_ptr(d_kc), cuda_harness.as_ptr(d_vc),
       cuda_harness.as_ptr(d_bt), cuda_harness.as_ptr(d_sl),
       batch_size, layer_idx, num_heads, num_kv_heads, head_dim,
       num_blocks, max_num_blocks_per_seq,
       ctypes.c_float(scale), block_size, ctypes.c_void_p(0))

    import torch
    torch.cuda.synchronize()
    out_np = cuda_harness.to_host(d_out)
    json.dump(encode_tensor(out_np.astype(np.float32)), sys.stdout)


if __name__ == "__main__":
    main()