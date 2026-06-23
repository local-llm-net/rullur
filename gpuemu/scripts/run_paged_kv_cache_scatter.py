#!/usr/bin/env python3
"""gpuemu op_script for paged_kv_cache_scatter (runs the REAL CUDA kernel).

gpuemu protocol (stdin JSON -> stdout JSON):
  stdin:  {"inputs": {name: tensor_dict, ...}, "kwargs": {...}}
  stdout: tensor_dict  (single output = stacked [k_cache_out, v_cache_out])

Compiles attention_helpers.cu (extern-C launch_paged_kv_cache_scatter_fp32)
into a .so, calls it via ctypes with device pointers (torch-managed), and
returns the updated KV cache stacked.

FFI arg order (crates/rullur-cuda/src/ffi.rs:169-185 / attention_helpers.cu:556):
  launch_paged_kv_cache_scatter_fp32(
    new_k, new_v, key_cache, value_cache, block_tables, seq_lens,
    batch_size, seq_len, layer_idx, num_kv_heads, head_dim,
    block_size, num_blocks, max_num_blocks_per_seq, stream)
"""
import sys
import os
import json
import base64
import ctypes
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

    new_k = inputs["new_k"].astype(np.float32)
    new_v = inputs["new_v"].astype(np.float32)
    k_cache = inputs["k_cache"].astype(np.float32)
    v_cache = inputs["v_cache"].astype(np.float32)
    block_tables = inputs["block_tables"].astype(np.int32)
    seq_lens = inputs["seq_lens"].astype(np.int32)

    batch_size, seq_len, kv_hidden = new_k.shape
    layer_idx = int(kw["layer_idx"])
    num_kv_heads = int(kw["num_kv_heads"])
    head_dim = int(kw["head_dim"])
    block_size = int(kw["block_size"])
    num_blocks = int(kw["num_blocks"])
    max_num_blocks_per_seq = int(kw["max_num_blocks_per_seq"])

    lib = cuda_harness.load_lib()
    fn = lib.launch_paged_kv_cache_scatter_fp32
    fn.argtypes = [
        ctypes.c_void_p, ctypes.c_void_p,  # new_k, new_v
        ctypes.c_void_p, ctypes.c_void_p,  # key_cache, value_cache (mutated)
        ctypes.c_void_p, ctypes.c_void_p,  # block_tables, seq_lens
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # batch, seq_len, layer_idx
        ctypes.c_int, ctypes.c_int, ctypes.c_int,  # num_kv_heads, head_dim, block_size
        ctypes.c_int, ctypes.c_int,  # num_blocks, max_num_blocks_per_seq
        ctypes.c_void_p,  # stream (0 = default)
    ]
    fn.restype = None

    d_nk = cuda_harness.to_device(new_k, np.float32)
    d_nv = cuda_harness.to_device(new_v, np.float32)
    d_kc = cuda_harness.to_device(k_cache, np.float32)
    d_vc = cuda_harness.to_device(v_cache, np.float32)
    d_bt = cuda_harness.to_device(block_tables, np.int32)
    d_sl = cuda_harness.to_device(seq_lens, np.int32)

    fn(cuda_harness.as_ptr(d_nk), cuda_harness.as_ptr(d_nv),
       cuda_harness.as_ptr(d_kc), cuda_harness.as_ptr(d_vc),
       cuda_harness.as_ptr(d_bt), cuda_harness.as_ptr(d_sl),
       batch_size, seq_len, layer_idx, num_kv_heads, head_dim,
       block_size, num_blocks, max_num_blocks_per_seq,
       ctypes.c_void_p(0))

    import torch
    torch.cuda.synchronize()
    k_out = cuda_harness.to_host(d_kc)
    v_out = cuda_harness.to_host(d_vc)
    stacked = np.stack([k_out, v_out]).astype(np.float32)
    json.dump(encode_tensor(stacked), sys.stdout)


if __name__ == "__main__":
    main()