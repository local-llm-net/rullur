#!/usr/bin/env python3
"""Build + load the rullur paged-KV CUDA kernels as a .so for ctypes.

Compiles attention_helpers.cu + paged_attention.cu (self-contained) with nvcc
into a shared library, cached by source mtime. Exposes the extern-C launchers
via ctypes. Device buffers are managed with torch (the cell pytorch image has
torch + a GPU).

Used by:
  gpuemu/scripts/run_paged_kv_cache_scatter.py
  gpuemu/scripts/run_paged_attention_v2.py
"""
import ctypes
import os
import subprocess
import glob

# Candidate source dirs (the onstart extracts source to /root/rullur-src; the
# dev host has the repo at the path below).
_CANDIDATES = [
    os.environ.get("RULLUR_CUDA_SRC", ""),
    "/root/rullur-src/crates/rullur-cuda/src",
    "/root/rullur/crates/rullur-cuda/src",
    os.path.expanduser("~/rullur/crates/rullur-cuda/src"),
    os.path.expanduser("~/Github/rullur/crates/rullur-cuda/src"),
    "crates/rullur-cuda/src",
]


def find_src_dir():
    for c in _CANDIDATES:
        if c and os.path.isfile(os.path.join(c, "attention_helpers.cu")) \
           and os.path.isfile(os.path.join(c, "paged_attention.cu")):
            return c
    raise FileNotFoundError(
        "Could not find attention_helpers.cu + paged_attention.cu in: "
        + ", ".join(_CANDIDATES))


_so_cache = {}


def get_so(src_dir):
    """Compile (once, cached) and return the .so path."""
    if src_dir in _so_cache:
        return _so_cache[src_dir]
    out = "/tmp/paged_kernels.so"
    srcs = [os.path.join(src_dir, "attention_helpers.cu"),
            os.path.join(src_dir, "paged_attention.cu")]
    # Recompile if any source is newer than the .so.
    need = (not os.path.isfile(out)
            or any(os.path.getmtime(s) > os.path.getmtime(out) for s in srcs))
    if need:
        cmd = ["nvcc", "-shared", "-Xcompiler", "-fPIC", "-O2",
               "-arch=sm_89", "-o", out] + srcs + ["-lcudart"]
        print("[cuda_harness] compiling:", " ".join(cmd), flush=True)
        subprocess.check_call(cmd)
    _so_cache[src_dir] = out
    return out


def load_lib():
    src_dir = find_src_dir()
    so = get_so(src_dir)
    lib = ctypes.CDLL(so)
    return lib


def as_ptr(tensor):
    """Raw device pointer for a torch tensor (must be on cuda + contiguous)."""
    import torch  # local import; torch only on the cell
    if not tensor.is_contiguous():
        tensor = tensor.contiguous()
    return ctypes.c_void_p(tensor.data_ptr())


def to_device(np_arr, dtype):
    """numpy -> contiguous torch tensor of dtype on cuda."""
    import torch
    arr = np_arr
    if arr.dtype != dtype:
        arr = arr.astype(dtype)
    t = torch.from_numpy(np.ascontiguousarray(arr))
    return t.cuda() if not t.is_cuda else t


def to_host(tensor):
    import torch
    return tensor.detach().cpu().numpy()