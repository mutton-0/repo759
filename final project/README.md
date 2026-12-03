# ece759-attention

ECE 759 final project: attention kernel optimization (OpenMP and CUDA).

One attention head, float32, row-major:

    O = softmax(Q K^T / sqrt(d)) V,   Q, O: Nq x d,   K, V: Nk x d

Prefill is `Nq == Nk`; decoding is `Nq = 1` against a KV cache of `Nk` tokens.

## Folders

| Folder | Contents | Details |
|---|---|---|
| `baseline/` | CPU versions (serial, OpenMP, reordered and blocked), PyTorch reference, common comparison and figures | [baseline/README.md](baseline/README.md) |
| `PartB/` | CUDA: naive, shared-memory tiled, tiled with warp-shuffle softmax | comments in the sources |
| `memopt/` | CUDA memory-access optimizations v0 to v6, Nsight and roofline | [memopt/README.md](memopt/README.md) |

## Run the comparison (Euler)

    cd baseline
    sbatch run_compare.sh
    python plot.py compare-*.out --out compare
    python plot_threads.py compare-*.out --out compare

## Main results

RTX 4000 SFF Ada and 8 CPU threads on the same node, d = 64, time in ms (full tables in `baseline/README.md`):

| version | N = 4096 | N = 8192 |
|---|---|---|
| CPU serial | 564 | 2268 |
| CPU reordered + blocked, 8 threads | 52.2 | 209 |
| PyTorch sdpa (CPU) | 11.1 | 46.8 |
| CUDA naive (memopt v0) | 24.3 | 104 |
| CUDA tiled + warp softmax (part B) | 4.32 | 18.3 |
| CUDA best memory-access version (v4m at 4096, v6 at 8192) | 1.29 | 5.33 |

In decoding the gain does not carry over: with one query the CPU is competitive with the GPU up to Nk = 65536.

## Not covered yet

- A fused kernel that never writes the N x N score matrix.
- Multi-head attention: all versions compute one head.
