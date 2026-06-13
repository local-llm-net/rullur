# sglang venv on RTX 4090 (sm89): two blockers

## Status

Engine blocked on the latest `sglang[all]` wheel. Both fixes are
out-of-scope for the immediate grid push.

## Observed (cell `20260613-101900-tl-sglang`)

vllm side worked fine (310 t/s, 10 ms TTFT on TinyLlama). sglang's
server failed to import:

```
[sgl_kernel] CRITICAL: Could not load any common_ops library!

Attempted locations:
1. /root/venvs/sglang/lib/python3.11/site-packages/sgl_kernel/sm100/common_ops.* - found files: ['sm100/common_ops.abi3.so']
2. /root/venvs/sglang/lib/python3.11/site-packages/sgl_kernel/common_ops.*    - found files: []

GPU Info:
- Compute capability: 89
- Expected variant: SM89 (precise math for compatibility)

Error details from previous import attempts:
- ImportError: libnuma.so.1: cannot open shared object file: No such file or directory
- ModuleNotFoundError: No module named 'common_ops'
```

Two distinct problems:

### 1. `libnuma.so.1` missing in container

The pytorch:2.4.0-cuda12.4-cudnn9-devel image doesn't ship libnuma.
Easy fix:

```bash
apt-get install -y libnuma1
```

Patched into `scripts/run_cell.py`'s onstart apt list. Will land on
the next cell launch.

### 2. sgl_kernel wheel only ships sm100 ops

The latest sgl_kernel wheel (1.0.x) packages
`sgl_kernel/sm100/common_ops.abi3.so` but no `sm89/common_ops.abi3.so`.
sm100 = Blackwell B100/B200. On sm89 (RTX 4090 / L40S) the dynamic
loader expects an `sm89/` directory that the wheel doesn't ship, and
the fallback (loose `common_ops.*` at the package root) is also
empty.

This is a sglang/sgl_kernel packaging decision — they assume sm89
users build from source or pull a flavor wheel. Options:

* Pin sglang to a version that pre-built sm89 wheels — `sglang==0.4.6.post5`
  was the last release that bundled sm89 (per sglang/sgl_kernel CHANGELOG).
  Requires a snapshot venv rebuild (`build_snapshot.py --engines sglang --phases venvs`).
* Build sgl_kernel from source inside the venv (~10 min during builder).
* Stick to vllm and rullur for the 4090 grid; bring sglang in only on
  H100 (which the grid plans to do anyway via the a100/h100 tiers).

Out of scope for the immediate streaming push.

## Cost so far

cell `20260613-101900-tl-sglang` billed $0.113 — got vllm data, no
sglang data. Effectively a vllm re-run.
