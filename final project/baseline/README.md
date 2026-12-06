# baseline: CPU versions, PyTorch reference and benchmark harness (parts A + E)

Attention for one head, float32, row-major (same as `../memopt`):

    O = softmax(Q K^T / sqrt(d)) V,   Q, O: Nq x d,   K, V: Nk x d

Prefill is `Nq == Nk`; the decoding case is `Nq = 1` against a KV cache of `Nk` tokens.

## Files

| File | What it is |
|---|---|
| `attention_cpu.h/.cpp` | `attention_serial` and `attention_omp` (query rows split over OpenMP threads). No N x N score matrix: each row uses one temporary row of Nk scores. |
| `attention_cpu_blocked.cpp` | `attention_blocked` and `attention_blocked_omp`: K is transposed once so the score loop vectorizes (loop reordering), 4 query rows share tiles of 256 keys (cache blocking). With fewer than 4 query rows (decoding) they call `attention_serial`. |
| `bench.cpp` | CPU driver: `./bench <version> Nk d [Nq] [--reps R] [--dump DIR]`. Min of R runs (default 5) after one warmup, checks 16 rows against a double-precision reference (limit 1e-4). Same seed (759), order and range as `../memopt/main.cu`. |
| `bench_b.cu` | Driver for the kernels of `../PartB` with the same inputs, timing rule (300 ms warm-up, min of 10, CUDA events) and csv line as `../memopt`: `./bench_b <b_naive\|b_tiled\|b_tiled_warp> Nk d [Nq]`. |
| `torch_ref.py` | Reads the `--dump` files, checks PyTorch (fp32) against the C++ output and times `torch_naive` and `torch_sdpa`. |
| `run_compare.sh` | All CPU, PyTorch, part B and memopt versions in one Slurm job, then OpenMP thread scaling. `sbatch run_compare.sh` (needs a CPU PyTorch in `~/venv-torch`). |
| `plot.py` | Time vs N (prefill) and vs Nk (decoding) from the csv lines; `--versions a,b,c` selects lines. |
| `plot_threads.py` | OpenMP thread scaling figure from the output of `run_compare.sh`. |
| `run_euler.sh` | CPU-only sweep (older, serial/OpenMP). |
| `results/` | Raw outputs and figures. `all_run1.txt`, `all_run2.txt` are the runs below. |

The csv line has the columns of `../memopt/main.cu`:
`csv,version,Nq,Nk,d,qk_ms,softmax_ms,pv_ms,total_ms,gflops,max_err,status`
(CPU, PyTorch and part B have no per-stage times, shown as `-`).

## Results (Euler, d = 64)

Two jobs, both on the same node (euler04, **RTX 4000 SFF Ada**, 8 CPU threads); best of the two. All 174 result lines of each job pass (limit 1e-4). The numbers in `../memopt/README.md` are mostly from the faster RTX 4000 Ada, so do not mix the two. PyTorch here is the CPU build. CUDA times are kernel time only, without copies.

### How times are compared

| item | rule |
|---|---|
| what is timed | the computation only (QK^T, softmax, PV); input generation and the error check are outside |
| CPU and PyTorch (CPU) | one warm-up run, then the minimum of 5 runs |
| CUDA | 300 ms of warm-up, then the minimum of 10 runs, CUDA events; data already on the GPU, copies not timed |
| PyTorch (GPU) | 300 ms of warm-up, then the minimum of at least 10 runs, `perf_counter` with `torch.cuda.synchronize` (host timing) |
| across jobs | the best of the two jobs |
| speedup | over `cpu_serial` at the same size, unless another reference is named |

Prefill, total time in ms:

| version | N = 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|
| cpu_serial | 35.0 | 142 | 564 | 2268 |
| cpu_blocked (1 thread) | 14.1 | 56.8 | 231 | 963 |
| cpu_omp | 6.40 | 25.5 | 103 | 414 |
| cpu_blocked_omp | 3.44 | 13.0 | 52.2 | 209 |
| torch_naive (CPU) | 3.75 | 11.2 | 26.4 | 89.5 |
| torch_sdpa (CPU) | 0.840 | 2.72 | 11.1 | 46.8 |
| memopt v0 | 1.71 | 5.82 | 24.3 | 104 |
| b_naive | 0.784 | 2.48 | 10.3 | 39.9 |
| b_tiled | 0.524 | 1.46 | 6.21 | 24.1 |
| b_tiled_warp | 0.208 | 0.886 | 4.32 | 18.3 |
| memopt v1 | 0.238 | 0.907 | 4.32 | 17.4 |
| memopt v3 | 0.169 | 0.570 | 2.92 | 11.5 |
| memopt v4b | 0.095 | 0.257 | 1.41 | 5.43 |
| memopt v4m | 0.084 | 0.258 | 1.29 | 5.43 |
| memopt v6 | 0.074 | 0.244 | 1.35 | 5.33 |

Decoding (Nq = 1), total time in ms:

| version | Nk = 1024 | 4096 | 16384 | 65536 |
|---|---|---|---|---|
| cpu_serial | 0.033 | 0.134 | 0.535 | 2.26 |
| torch_naive (CPU) | 0.018 | 0.053 | 0.180 | 5.79 |
| torch_sdpa (CPU) | 0.021 | 0.061 | 0.198 | 1.42 |
| memopt v0 | 0.098 | 0.366 | 1.44 | 7.28 |
| b_tiled_warp | 0.032 | 0.106 | 0.473 | 2.00 |
| memopt v1 | 0.032 | 0.094 | 0.343 | 3.15 |
| memopt v3 | 0.054 | 0.189 | 0.730 | 2.91 |
| memopt v4b | 0.060 | 0.206 | 0.789 | 3.14 |
| memopt v6 | 0.043 | 0.126 | 0.470 | 1.86 |

OpenMP thread scaling, N = 4096 (`results/compare_threads.pdf`):

| threads | 1 | 2 | 4 | 8 |
|---|---|---|---|---|
| cpu_omp (ms) | 562 | 282 | 198 | 103 |
| cpu_blocked_omp (ms) | 235 | 118 | 94.1 | 52.4 |

Notes:

1. Prefill, before and after at N = 4096: serial CPU 564 ms, best CUDA version (v4m) 1.29 ms, about 440x. Naive CUDA (memopt v0, 24.3 ms) to v4m is 19x.
2. Reordering and blocking make one CPU thread 2.4x faster at N = 4096, and 2.0x with 8 threads.
3. From 2 to 4 threads both OpenMP versions gain less than from 1 to 2 or 4 to 8. We did not look into why.
4. For small problems the OpenMP versions have a floor of a few ms (for example cpu_omp takes 6 ms at N = 256, where cpu_serial takes 2.2 ms). We did not look into it.
5. `b_naive` and `memopt v0` are both three-kernel naive versions but v0 is about 2.4x slower at N = 4096. v0 deliberately walks the row dimension with the thread index; choose which one is "naive" before quoting a speedup.
6. Decoding is different: the work is small and the CPU (PyTorch) is as fast as or faster than the CUDA versions at every size here. The best CUDA version at Nk = 65536 is v6 (1.86 ms).
7. `../PartB/naive.cu` uses `CUDART_INF_F` without including `math_constants.h`; the Makefile adds `-include math_constants.h` so it compiles.

## Euler with part D (fused) and PyTorch on the GPU

`run_compare.sh` now also runs `../fused` (f2, f3b, f3c and `fused`) and
`torch_ref.py --device cuda` (PyTorch from `~/venv-torch-cuda`, CUDA build) in
the same job as everything else. Two jobs on the same node (euler04, RTX 4000 SFF Ada),
raw outputs in `results/compare_fused_run1.txt` and `results/compare_fused_run2.txt`;
the run of `../fused/run_euler.sh` on the same node is in `results/fused_euler_sweep.txt`.
All points PASS (error limit 1e-4). `fused` is f3b for Nq >= 64 and f2s
(keys split over blocks) for decoding.

Timing: kernels with CUDA events; PyTorch (GPU) with `time.perf_counter` around the call
and `torch.cuda.synchronize` (300 ms warm-up, minimum of at least 10 runs), so its times
include the launch overhead of Python and are less comparable below about 0.05 ms.

The GPU times of the two jobs differ by up to about 30% (v4m at N = 4096: 1.29 ms in the
first job, 0.98 ms in the second), so only the versions of the same job are compared;
the tables take the best of the two jobs for each point. The tables above come from
earlier jobs, so numbers can differ from them.

Prefill, total time in ms:

| version | N = 256 | 512 | 1024 | 2048 | 4096 | 8192 |
|---|---|---|---|---|---|---|
| CPU serial | 2.12 | 8.56 | 34.2 | 139 | 553 | 2211 |
| CPU reordered + blocked, 8 threads | 0.25 | 6.00 | 11.9 | 12.7 | 49.3 | 199 |
| PyTorch sdpa (CPU) | 0.12 | 0.21 | 1.36 | 2.78 | 10.5 | 44.0 |
| CUDA naive (memopt v0) | 0.20 | 0.53 | 1.72 | 5.86 | 23.7 | 91.7 |
| CUDA part B tiled + warp softmax | 0.021 | 0.056 | 0.20 | 0.73 | 3.48 | 14.6 |
| memopt v4m | 0.028 | 0.041 | 0.082 | 0.22 | 0.98 | 3.97 |
| memopt v6 | 0.025 | 0.035 | 0.070 | 0.20 | 0.96 | 3.79 |
| fused (f2s) | 0.029 | 0.054 | 0.11 | 0.22 | 0.71 | 2.22 |
| PyTorch (GPU), faster of matmul + softmax and sdpa | 0.035 | 0.038 | 0.056 | 0.18 | 0.69 | 2.20 |

Decoding (Nq = 1), total time in ms:

| version | Nk = 1024 | 4096 | 16384 | 65536 |
|---|---|---|---|---|
| CPU serial | 0.033 | 0.13 | 0.52 | 2.16 |
| CPU reordered + blocked, 8 threads | 0.032 | 0.13 | 0.52 | 2.14 |
| PyTorch sdpa (CPU) | 0.021 | 0.059 | 0.20 | 1.00 |
| CUDA naive (memopt v0) | 0.098 | 0.37 | 1.45 | 7.44 |
| CUDA part B tiled + warp softmax | 0.032 | 0.11 | 0.48 | 2.04 |
| memopt v4m | 0.053 | 0.17 | 0.64 | 2.54 |
| memopt v6 | 0.043 | 0.13 | 0.47 | 1.88 |
| fused f3b (`fused` at Nq = Nk) | 0.016 | 0.016 | 0.024 | 0.053 |
| PyTorch (GPU), faster of matmul + softmax and sdpa | 0.030 | 0.032 | 0.034 | 0.061 |

- Prefill, N = 4096: fused 0.71 ms, PyTorch (GPU) 0.69 ms, v6 0.96 ms. At N = 512 and 1024 PyTorch is 1.4x
  and 1.9x faster than fused, and v6 is faster than fused up to N = 2048.
- Decoding, Nk = 65536: fused 0.053 ms, PyTorch (GPU) 0.061 ms, v6 1.88 ms (35x), PyTorch (CPU) 1.00 ms.
  K and V together are 33.5 MB here, less than the 40 MB L2 of this GPU, so repeated runs
  probably read them from L2 (an estimate from the sizes, not measured).
- The OpenMP times at N = 512 to 2048 (about 6 and 12 ms) are in the earlier runs too; the cause was not checked.

## Results on the RTX 5090 machine

`run_5090.sh` runs the full comparison on one machine without Slurm (CPU: Intel Core Ultra 9 275HX, 24 threads; GPU: RTX 5090 Laptop, `sm_120`; d = 64). Two runs, best of both is shown; raw output and plots are in `results/5090/`. This GPU and the Euler RTX 4000 Ada are different machines, so the numbers above and below are not mixed.

Prefill, total time in ms:

| N | cpu_serial | cpu_omp (24 thr) | torch_sdpa (CPU) | memopt v0 | v1 | v2b | v3 | torch_cuda_sdpa |
|---|---|---|---|---|---|---|---|---|
| 1024 | 18.0 | 2.30 | 1.63 | 1.03 | 0.116 | 0.102 | 0.081 | 0.116 |
| 4096 | 298 | 44.8 | 10.9 | 11.3 | 1.85 | 1.63 | 1.24 | 0.426 |
| 8192 | 1304 | 199 | 36.4 | 67.9 | 7.31 | 5.97 | 5.36 | 1.42 |

Decoding (Nq = 1), total time in ms:

| Nk | cpu_serial | cpu_omp | memopt v0 | v3 | torch_cuda_naive | torch_cuda_sdpa |
|---|---|---|---|---|---|---|
| 4096 | 0.086 | 0.315 | 0.440 | 0.161 | 0.029 | 0.413 |
| 65536 | 1.80 | 3.10 | 11.7 | 2.39 | 0.044 | 6.39 |

Notes:

1. All versions pass (max error about 1e-7, limit 1e-4).
2. OpenMP thread scaling at N = 4096 (1/2/4/8/16/24 threads): 293 / 178 / 106 / 69 / 51 / 48 ms. That is 6.1x with 24 threads; the gain flattens after 8 to 16 threads.
3. The memopt versions get faster with every step in prefill (v0 -> v3 is 9.1x at N = 4096), but at N = 4096 and 8192 `torch_cuda_sdpa` is still faster than v3 (0.43 and 1.42 ms vs 1.24 and 5.36 ms). PyTorch's numbers are the library's own kernels, so this is the gap the fused kernel (part D) is meant to close.
4. In decoding the memopt kernels are slower than `torch_cuda_naive` (0.044 ms at Nk = 65536 vs 2.39 ms for v3). `torch_cuda_sdpa` in fp32 is slow in this case, we have not checked why.
5. `cpu_omp` is slower than `cpu_serial` for decoding (one query row, 24 threads to start for no work to share).
6. `torch_naive` on the CPU with 24 threads is erratic: 24 ms at N = 256 in both runs and 3 to 20 ms at some decoding sizes where the serial C++ takes 0.1 to 0.4 ms. We did not look into it; use `torch_sdpa` (CPU) as the PyTorch CPU number.
