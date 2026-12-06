# fused: fused attention kernels (part D)

Attention for one head, float32, row-major:

    O = softmax(Q K^T / sqrt(d)) V,   Q, O: Nq x d,   K, V: Nk x d

The versions of `../PartB` and `../memopt` are three kernels (QK^T, softmax,
PV) with the Nq x Nk score matrix S in global memory between them. Here the
three steps are in **one kernel** and S is never written to global memory:
at most one row (f1), one chunk (f2) or one tile (f3) of it exists at a
time, in shared memory.

> **Status.** All results are from a laptop **NVIDIA GeForce RTX 4060
> Laptop GPU**, not from Euler's RTX 4000 SFF Ada: **this part was not run
> on Euler** (`run_euler.sh` and `ncu_euler.sh` are there but were not
> submitted). On the laptop: `run_local.sh` (timing sweep,
> `results/run1.txt`), `torch_check.sh` (`results/torch_check.txt`) and
> `ncu_local.sh` (Nsight Compute, `results/ncu_local.txt`). Every version
> passes `test.sh`, every point of the sweep (max error 1.43e-7) and the
> PyTorch comparison (max difference 1.19e-7).

Contents: [Versions](#versions), [Interface](#interface),
[Build and run](#build-and-run), [Method](#method),
[Memory](#memory), [Results](#results), [Notes per version](#notes-per-version),
[Relation to the other parts](#relation-to-the-other-parts),
[Limitations](#limitations), [Files](#files).

## Versions

| Version | File | What it does |
|---|---|---|
| f1 | `fused.cu` | simple fusion: one block per query row, the whole row of Nk scores in shared memory; scores, softmax and the product with V in one kernel |
| f2 | `fused_online.cu` | online softmax: the keys are scanned once in chunks of 256, with a running max and a running denominator; only one chunk of scores is kept |
| f2s | `fused_online.cu` | f2 with the keys of one row split over several blocks and merged by a second small kernel (for decoding, Nq = 1) |
| f3a / f3b / f3c | `fused_tiled.cu` | tiled fusion close to FlashAttention: 32 / 64 / 128 query rows per block share K and V tiles in shared memory; float4 loads, register blocking, online softmax with warp shuffles |
| fused | `fused_tiled.cu` | picks f3b, or f2s when there are fewer than 64 query rows |

The two required items of part D are f1 (simple fusion) and f2 (online
softmax); f2s and f3 are the optional ones (decoding shape, and tiled fusion
for long sequences).

## Interface

`fused.cuh` declares, for every version `X`:

```cpp
// Q, K, V, O: N x d
void attention_fused_X(const float* Q, const float* K, const float* V,
                       float* O, int N, int d);
// decode shape: Q, O: Nq x d (e.g. Nq = 1); K, V: Nk x d (the KV cache)
void attention_fused_X_decode(const float* Q, const float* K, const float* V,
                              float* O, int Nq, int Nk, int d);
// false if the version would fall back to f2 for this shape
bool fused_X_native(int Nq, int Nk, int d);
```

- The first one is the team's signature `attention_xxx(Q, K, V, O, N, d)`.
- All pointers are **device** pointers, 16-byte aligned (`cudaMalloc`
  pointers are). The functions only launch kernels.
- No Nq x Nk buffer is allocated. f2s keeps Nq G (d + 2) floats of partial
  results (G segments per row, at most a few hundred KB), allocated on the
  first call and reused.
- `attention_fused` / `attention_fused_decode` is the entry for the common
  comparison: one name for "the fused version".

## Build and run

```bash
make                 # Euler, RTX 4000 Ada (sm_89)
make ARCH=sm_120     # another GPU: set its compute capability
./fused list                 # names of all versions
./fused info                 # GPU, shared memory per block (default, opt-in)
./fused <version> N d [Nq]   # Nq query rows (default N), N key/value rows
./fused <version> N d [Nq] --dump DIR   # also write Q, K, V, O (float32)
bash test.sh                 # every version on awkward shapes
bash torch_check.sh [python] # every version vs PyTorch (needs ../baseline)
```

On Euler (compute nodes only), from this folder:

- `sbatch run_euler.sh`: builds this folder and `../memopt`, then runs
  `sweep.sh`: `test.sh`, then every fused version and the three-kernel
  versions v0, v1, v4m, v6 of `../memopt` on the sizes of
  `../memopt/run_euler.sh` (prefill N = 256 ... 8192, decoding Nq = 1 with
  Nk = 1024 ... 65536, d = 64 and 128), then long sequences N = 16384 ...
  131072 where the score matrix of a three-kernel version no longer fits.
  One job, so all numbers come from the same GPU.
- `sbatch ncu_euler.sh [versions]`: Nsight Compute counters (N = 2048,
  d = 64): global sectors per request, DRAM bytes, L2 hit rate, bank
  conflicts, shared-load wavefronts, FFMA count, stall reasons, registers,
  shared memory and occupancy; without arguments also v6 for reference.

On another machine with an NVIDIA GPU (no Slurm), from this folder inside
the team repo:

```bash
bash run_local.sh 2>&1 | tee results/<name>.txt
bash ncu_local.sh 2>&1 | tee results/<name>.txt   # Nsight, as ncu_euler.sh
```

It takes the GPU architecture from `nvidia-smi`, builds this folder and
`../memopt` for it and runs the same `sweep.sh`. Such an output is a
different GPU from Euler: compare ratios inside one output, not
milliseconds across outputs.

**Windows** (how `results/run1.txt` was made): Git Bash, with `nvcc`
(CUDA 13.3), the MSVC compiler of Visual Studio Build Tools 2022
(`vcvars64.bat`) and `make` (here `mingw32-make`) on `PATH`, MSVC's
directory before Git's `usr/bin` (Git has its own `link.exe`). Three
things differ from Linux:

- The host compiler is `cl`, so the Makefile passes `/O2 /W3` instead of
  `-O3 -Wall` (`run_local.sh` does the same for `../memopt`); the device
  code is compiled with the same flags.
- `mingw32-make` cannot read a directory whose path has non-ASCII
  characters; build from an ASCII path (a junction to the repo works).
- A kernel that runs longer than about 2 s on a GPU that also drives a
  display is killed by the driver (TDR). On Windows `sweep.sh` skips a
  long-sequence run when the time of the previous N, times 4, is above
  1.5 s, and says so in the output.

Output of one run:

```
version f3b  Nq 4096  Nk 4096  d 64
time_ms  total ...
gflops ...
mem_mb  qkvo ...  workspace ...  device_used ...  score_matrix ...
max_err ... (256 rows checked)  PASS
mem,f3b,4096,4096,64,...
csv,f3b,4096,4096,64,-,-,-,...
```

The `csv` line has the columns of `../memopt/main.cu` and
`../baseline/bench_b.cu` (`csv,version,Nq,Nk,d,qk_ms,softmax_ms,pv_ms,total_ms,gflops,max_err,status`;
a fused kernel has no stages, so those three are `-`), so
`../baseline/plot.py` reads it as is. To add the fused versions to the
common comparison, `../baseline/run_compare.sh` needs one more line in
`run_point`:

```bash
for v in f1 f2 f3b fused; do ../fused/fused $v $NK $D $NQ; done
```

## Method

Same rules as `../memopt` and `../baseline`, so the numbers can be compared:

- **Inputs:** uniform random in [-1, 1], seed 759, generated in the order
  Q, K, V.
- **Correctness:** up to 256 output rows spread evenly (all rows if
  Nq <= 256) against a CPU reference in double precision; pass if the max
  absolute error is below 1e-4. `test.sh` runs every version on shapes that
  are not multiples of the tile, chunk or block sizes (one key, one query
  row, d = 17 and 100, d = 300 > one block, Nk at and past the limit of
  f1). `torch_check.sh` compares the full output with PyTorch through part
  A's `torch_ref.py`.
- **Timing:** CUDA events around the call, data already on the GPU, 300 ms
  of untimed warm-up runs, then the minimum of 10 runs. f2s is two kernel
  launches; both are inside the timed call.
- **GFLOP/s:** `4 Nq Nk d / time`, as in the other parts.
- **Memory:** `mem_mb` prints the bytes of Q, K, V, O, the workspace the
  version allocated, the device memory the process took between its first
  allocation and the end of the timed runs (`cudaMemGetInfo`), and for
  reference the size of one Nq x Nk score matrix.

**Emulation before the first GPU run.** The machine the code was written on
has no CUDA compiler, so the kernels were first emulated phase by phase
(one phase = the code between two barriers, executed for all threads of a
block) in double precision: same thread-to-row/key/column maps, same shared
memory offsets, same shuffle partners, same updates. 33 shapes (tails in
Nq, Nk; d = 4, 17, 32, 64, 96, 128, 300; 1 to 20 segments in f2s) agree
with the direct computation to 1e-16. The emulation also checks that no
shared cell is written by one thread and read by another inside one phase
(a missing barrier), that no shared cell is read before it is written, that
every index is in range, and that every output is written exactly once. A
second script counts the bank-conflict degree of every shared access of f3
(1 for all of them, for all d and tile sizes). This checks the algorithm
and the indexing, not the CUDA code itself; that is what `test.sh` is for.
The first GPU run (RTX 4060 Laptop, see [Results](#results)) compiled
without changes to the kernels and passed `test.sh`. The bank-conflict
count, however, did not fully hold on the GPU: Nsight shows a small number
of conflicts in f3a and f3b (none in f3c), see Results, Table 5.

## Memory

Bytes on top of the caller's Q, K, V and O, for d = 64 (exact, from the
allocation sizes; S is float32):

| N (prefill) | Q, K, V, O | three kernels, one S (`../memopt`) | three kernels, S and P (`../PartB`) | fused f1, f2, f3 |
|---|---|---|---|---|
| 4096 | 4 MB | 64 MB | 128 MB | 0 |
| 8192 | 8 MB | 256 MB | 512 MB | 0 |
| 16384 | 16 MB | 1 GB | 2 GB | 0 |
| 65536 | 64 MB | 16 GB | 32 GB | 0 |
| 131072 | 128 MB | 64 GB | 128 GB | 0 |

Euler's GPU has 20 GB, so with three kernels the largest power of two that fits
is N = 65536 (one S) or N = 32768 (S and P). The fused versions keep the
scores in shared memory, per block:

| Version | Shared memory per block (floats) | d = 64 | Limit |
|---|---|---|---|
| f1 | Nk + d + 256 + 32 | 33.4 KB at Nk = 8192 | Nk + d + 288 floats must fit in the opt-in limit of a block (`./fused info` prints the largest Nk) |
| f2, f2s | d + 2 x 256 + 32 | 2.4 KB | none |
| f3a | 32 (d + 4) + 32 (d + 4) + 32 d + 40 x 32 | 30.0 KB | d = 32, 64, 96, 128 |
| f3b | 64 (d + 4) + 32 (d + 4) + 32 d + 40 x 64 | 43.5 KB (75.5 KB for d = 128) | same |
| f3c | 128 (d + 4) + 32 (d + 4) + 32 d + 40 x 128 | 70.5 KB | same, and d = 128 does not fit |

More than 48 KB per block needs
`cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes)`;
the limit after that is read from the device
(`cudaDevAttrMaxSharedMemoryPerBlockOptin`, printed by `./fused info`).

## Results

**Machine: not Euler.** All numbers below are from one laptop. The
timings (Tables 1 to 4) are from one run of `bash run_local.sh`, raw
output in [`results/run1.txt`](results/run1.txt); the PyTorch check and
the Nsight counters (Table 5) are separate runs on the same machine:

- GPU: NVIDIA GeForce RTX 4060 Laptop GPU, compute capability 8.9, 24 SMs,
  8 GB, 99 KB opt-in shared memory per block, 80 W power limit; driver
  610.91 (Windows 11, WDDM, the GPU also drives the display); CUDA 13.3,
  MSVC 2022 host compiler.
- Euler's GPU is an RTX 4000 SFF Ada (48 SMs, 20 GB), so the milliseconds
  here say nothing about Euler. Only the ratios inside the one timing
  output are compared, and the best tile size or the crossover points can
  be different on Euler.
- The SM clock was not fixed: over the samples with the GPU busy it was
  between 1935 and 2550 MHz (average 2417), with up to 80.4 W and 87 °C
  (the laptop is at its power and thermal limit). The versions of one size
  run one after the other, so their ratios see about the same clock.
- Times below about 0.05 ms are noisy on this machine: `fused` and `f2s`
  are the same kernels for Nq = 1, yet they measured 0.018 and 0.033 ms at
  Nk = 1024, d = 64.

**Not run on Euler.** There is no Euler output for this part.

### Correctness

- `test.sh`: 99 pass, 0 fail, 13 skip. The skips are the shapes a version
  has no kernel for: f3 with d = 17, 100, 300; f3c with d = 128; f1 with
  Nk = 25000 and 65536 (past its shared-memory limit of 24992 keys at
  d = 64 on this GPU).
- Sweep: all 223 timed points PASS. Largest error over all of them,
  against the double-precision CPU reference: 1.43e-7 (limit 1e-4).
- PyTorch (`torch_check.sh`, output in
  [`results/torch_check.txt`](results/torch_check.txt)): the full output of
  every version on the four shapes of the script (1024 x 64, 1000 x 128,
  Nq = 1 with Nk = 16384, Nq = 7 with Nk = 1001) against PyTorch fp32,
  both the matmul + softmax version and `scaled_dot_product_attention`:
  54 comparisons PASS, 1 skip (f3c at d = 128), largest difference
  1.19e-7 (limit 1e-4). PyTorch 2.15.0 (CPU build) in a separate Python
  3.12 environment.

### 1. N = 4096, d = 64

Time is the minimum of 10 runs; speedup is time(v6) / time and
time(v0) / time.

| version | ms | GFLOP/s | speedup over v6 | over v0 | memory on top of Q, K, V, O |
|---|---|---|---|---|---|
| v0 (three kernels) | 40.985 | 105 | 0.04 | 1.0 | one S, 64 MB |
| v1 | 5.565 | 772 | 0.28 | 7.4 | one S, 64 MB |
| v4m | 1.599 | 2687 | 0.97 | 25.6 | one S, 64 MB |
| v6 | 1.551 | 2768 | 1.00 | 26.4 | one S, 64 MB |
| f1 | 9.727 | 442 | 0.16 | 4.2 | 0 |
| f2 | 9.373 | 458 | 0.17 | 4.4 | 0 |
| f3a | 1.659 | 2589 | 0.94 | 24.7 | 0 |
| f3b | 1.053 | 4077 | **1.47** | 38.9 | 0 |
| f3c | 1.056 | 4065 | **1.47** | 38.8 | 0 |
| fused (= f3b) | 1.060 | 4052 | 1.46 | 38.7 | 0 |

The 64 MB of the three-kernel versions is the allocation size of S
(`../memopt` does not print its memory). For the fused versions it is
measured: all 91 prefill `mem` lines of the output (sweep and long
sequences) show `workspace 0.00`, and `device_used` is the size of Q, K,
V, O, at most 1.75 MB more for the small sizes (e.g. 2.00 MB taken for
0.25 MB of Q, K, V, O at N = 256, which looks like the 2 MB allocation
granularity).

In v6 the softmax stage (S read and written in global memory) is 36% of
the time at N = 4096 and 38% at N = 8192 in this output.

### 2. Prefill, N = Nq = Nk

Time in ms. The last two columns: the fastest f3 and time(v6) / its time
(above 1: f3 is faster than v6).

d = 64:

| N | v1 | v6 | f1 | f2 | f3a | f3b | f3c | best f3 | v6 / best f3 |
|---|---|---|---|---|---|---|---|---|---|
| 256 | 0.040 | 0.043 | 0.056 | 0.054 | 0.029 | 0.030 | 0.040 | f3a | 1.51 |
| 512 | 0.102 | 0.058 | 0.166 | 0.171 | 0.054 | 0.054 | 0.071 | f3b | 1.08 |
| 1024 | 0.335 | 0.103 | 0.586 | 0.613 | 0.140 | 0.104 | 0.141 | f3b | 0.99 |
| 2048 | 1.284 | 0.304 | 2.267 | 2.379 | 0.416 | 0.323 | 0.270 | f3c | 1.13 |
| 4096 | 5.565 | 1.551 | 9.727 | 9.373 | 1.659 | 1.053 | 1.056 | f3b | 1.47 |
| 8192 | 22.443 | 6.040 | 57.845 | 37.216 | 6.146 | 4.325 | 3.333 | f3c | 1.81 |

d = 128 (f3c has no kernel for d = 128):

| N | v1 | v6 | f1 | f2 | f3a | f3b | f3c | best f3 | v6 / best f3 |
|---|---|---|---|---|---|---|---|---|---|
| 256 | 0.061 | 0.043 | 0.101 | 0.101 | 0.044 | 0.054 | - | f3a | 0.98 |
| 512 | 0.173 | 0.060 | 0.320 | 0.328 | 0.081 | 0.095 | - | f3a | 0.75 |
| 1024 | 0.625 | 0.143 | 1.150 | 1.177 | 0.298 | 0.184 | - | f3b | 0.78 |
| 2048 | 2.444 | 0.521 | 4.517 | 4.566 | 0.889 | 0.716 | - | f3b | 0.73 |
| 4096 | 10.375 | 2.339 | 19.591 | 17.972 | 3.508 | 2.189 | - | f3b | 1.07 |
| 8192 | 41.510 | 9.415 | 116.145 | 71.425 | 13.094 | 8.774 | - | f3b | 1.07 |

### 3. Decoding, Nq = 1

Time in ms; the last column is time(v6) / time(f2s). f1 has no kernel for
Nk = 65536 (shared memory).

d = 64:

| Nk | v1 | v6 | f1 | f2 | f2s | f3b | fused | v6 / f2s |
|---|---|---|---|---|---|---|---|---|
| 1024 | 0.141 | 0.077 | 0.045 | 0.050 | 0.033 | 0.102 | 0.018 | 2.4 |
| 4096 | 0.141 | 0.131 | 0.159 | 0.170 | 0.021 | 0.389 | 0.021 | 6.1 |
| 16384 | 0.340 | 0.464 | 0.619 | 0.660 | 0.035 | 1.540 | 0.035 | 13.3 |
| 65536 | 2.854 | 1.857 | - | 2.643 | 0.084 | 6.145 | 0.096 | 22.1 |

d = 128:

| Nk | v1 | v6 | f1 | f2 | f2s | f3b | fused | v6 / f2s |
|---|---|---|---|---|---|---|---|---|
| 1024 | 0.089 | 0.123 | 0.085 | 0.085 | 0.028 | 0.195 | 0.032 | 4.4 |
| 4096 | 0.104 | 0.149 | 0.312 | 0.324 | 0.029 | 0.705 | 0.030 | 5.1 |
| 16384 | 0.366 | 0.504 | 1.228 | 1.280 | 0.059 | 2.802 | 0.059 | 8.5 |
| 65536 | 3.015 | 2.309 | - | 10.165 | 0.357 | 11.827 | 0.357 | 6.5 |

The workspace of f2s (the partial results of the segments) is at most
0.02 MB in these runs.

### 4. Long sequences, d = 64

Time in ms, 3 runs instead of 10. The last column is time(v6) / time(f3c).

| N | S (one score matrix) | v6 | f2 | f3a | f3b | f3c | v6 / f3c |
|---|---|---|---|---|---|---|---|
| 16384 | 1 GB | 24.1 | 148.4 | 24.4 | 15.1 | 13.4 | 1.80 |
| 32768 | 4 GB | 96.8 | 593.6 | 96.6 | 63.5 | 52.5 | 1.84 |
| 65536 | 16 GB | out of memory | not run (TDR) | 386.1 | 244.9 | 209.0 | - |
| 131072 | 64 GB | out of memory | not run (TDR) | not run (TDR) | 1018.4 | 881.2 | - |

- v6 stops at N = 65536 because S (16 GB) does not fit in the 8 GB of
  this GPU (`CUDA error out of memory`). The fused versions ran up to
  N = 131072 with only Q, K, V, O on the GPU (128 MB).
- "not run (TDR)" is the Windows guard of `sweep.sh`: from the previous N,
  one call was predicted at 2374 ms (f2, 65536), 9497 ms (f2, 131072) and
  1544 ms (f3a, 131072), above the 1.5 s limit. These are predictions, not
  measurements. On Linux without a display (e.g. Euler) they would run.

### 5. Nsight Compute, N = 2048, d = 64

`bash ncu_local.sh` (the counters of `ncu_euler.sh`), Nsight Compute
2026.4.0, first launch of each fused version and the three kernels of v6.
Raw output in [`results/ncu_local.txt`](results/ncu_local.txt). Kernel
times are under the profiler (which by default fixes the clocks to base),
so they are not the times of the sweep.

| kernel | time (µs) | DRAM read / write (MB) | L2 hit % | global ld: sectors per request, bytes used per sector | shared bank conflicts ld / st | FFMA (M) | regs | grid | occupancy theor. / achieved % | long-scoreboard stall per issue |
|---|---|---|---|---|---|---|---|---|---|---|
| f1 | 2460 | 16.92 / 0 | 100 | 9.6, 67% | 0 / 0 | 554.3 | 48 | 2048 | 83.3 / 82.2 | 27.9 |
| f2 | 2720 | 7.99 / 0 | 97.5 | 9.6, 67% | 0 / 0 | 579.5 | 44 | 2048 | 83.3 / 83.2 | 19.0 |
| f3a | 458.2 | 9.24 / 0 | 91.3 | 16.0, 100% | 1,769 / 66,007 | 558.9 | 48 | 64 | 50.0 / 41.7 | 0.93 |
| f3b | 354.3 | 2.18 / 0 | 86.7 | 16.0, 100% | 1,180 / 25,758 | 558.9 | 64 | 32 | 33.3 / 23.2 | 0.71 |
| f3c | 315.3 | 5.18 / 0 | 89.2 | 16.0, 100% | 0 / 0 | 558.9 | 96 | 16 | 16.7 / 16.7 | 0.51 |
| v6: qk_v4 | 99.0 | 1.93 / 1.04 | 96.7 | 16.0, 100% | 0 / 0 | 268.4 | 168 | 256 | 16.7 / 16.8 | 0.42 |
| v6: softmax_v3 | 74.7 | 16.86 / 1.49 | 70.0 | 16.0, 100% | 5,098 / 3,632 | 17.8 | 26 | 2048 | 100 / 96.7 | 19.5 |
| v6: pv_v6 | 150.6 | 18.79 / 0 | 65.0 | 16.0, 100% | 1,037 / 12,015 | 268.4 | 67 | 64 | 50.0 / 38.4 | 2.06 |
| v6, sum of 3 | 324.3 | 37.58 / 2.53 | | | | 554.6 | | | | |

(The profiler printed an L2 hit rate of 100.05% for f1.)

- **DRAM traffic.** The three kernels of v6 read 37.6 MB from DRAM (S is
  16 MB here); f3b reads 2.2 MB, about 1/17 of that, and f3a and f3c 9.2
  and 5.2 MB. At this size v6 writes only 2.5 MB of its 16 MB S back to
  DRAM, so most of S stays in L2 between its kernels. The profile is only
  at N = 2048; in the sweep (`results/run1.txt`) the softmax stage is 36%
  of v6's time at N = 4096 and 41% at N = 32768.
- **f1 and f2 wait on memory.** Their global loads use 9.6 sectors per
  request with two thirds of each sector used (f3 and v6: 16 sectors per
  request of 128-bit loads, all bytes used), and the long-scoreboard
  stall ratio (warps waiting on a global load, per issued instruction) is
  27.9 (f1) and 19.0 (f2) against below 1 in f3. This fits the score step
  of f1 and f2, where the 32 threads of a warp read 32 different rows of
  K. The FFMA count is about the same as f3 (554 to 580 M), so the
  slowdown is not extra arithmetic.
- **Occupancy of f3.** f3c has 16 blocks for 24 SMs at N = 2048 (8 SMs
  idle) and is still the fastest kernel; f3b has 32 blocks, 2 per SM at
  most (shared memory), so the grid is 0.67 waves.
- **Bank conflicts.** The emulation (`emu/banks.rb`) predicted no bank
  conflict in f3. The counter shows none for f3c, but some for f3a (1,769
  on loads, 66,007 on stores) and f3b (1,180 / 25,758). The load conflicts
  are small next to the shared-load wavefronts (18.4 M in f3a, 10.0 M in
  f3b). Where they come from was not investigated.
- **d = 128** (extra run, [`results/ncu_f3b_d128.txt`](results/ncu_f3b_d128.txt)):
  f3b at N = 2048 needs 77.3 kB (75.5 KiB; ncu counts 1000 bytes per kB)
  of shared memory per block, so 1 block per SM (2 at d = 64), 16.7% theoretical occupancy (33.3% at d = 64) and 1.33
  waves for 32 blocks on 24 SMs; it took 816 µs against 355 µs at d = 64
  for twice the work.

### What the numbers say (on this GPU)

- **f3 against v6 (the goal of f3).** At d = 64 the best f3 is faster than
  v6 from N = 2048 up (1.13x at 2048, 1.47x at 4096, 1.81x at 8192,
  1.84x at 32768), also at N = 256 and 512, and the same speed at N = 1024
  (0.99). At d = 128 f3 is faster only at N = 4096 and 8192, by 1.07x;
  at N = 256 it is about the same (0.98) and at N = 512 to 2048 it is
  0.73x to 0.78x of v6, i.e. **slower**. Nsight shows what limits f3b at
  d = 128 (Table 5): 75.5 KiB of shared memory per block, so one block per
  SM and 16.7% theoretical occupancy, and at N = 2048 its 32 blocks are
  1.33 waves on 24 SMs. Splitting the keys of a block's rows over several
  blocks (as f2s does for one row) would give more, smaller blocks; that
  was not tried.
- **The best tile depends on the size.** At d = 64, f3a is fastest at
  N = 256, f3b at 512, 1024 and 4096, f3c at 2048 and 8192 and in all the
  long sequences (at 4096 f3b and f3c are within 0.3%). `fused` uses f3b;
  at N = 8192 f3c is 1.30x faster than f3b. The rule was left as it was:
  these crossovers come from one laptop GPU with 24 SMs.
- **f1 and f2 are slower than v1.** At N = 4096, d = 64: f1 9.73 ms, f2
  9.37 ms, v1 5.57 ms. Keeping the score row in shared memory does not make
  up for every block reading all of K and V. Online softmax (f2) is about
  as fast as f1 up to N = 4096 and faster at N = 8192 (37.2 against
  57.8 ms at d = 64), and has no limit on Nk.
- **Decoding: f2s.** With one query row, f1, f2 and f3 use one block (or
  one mostly empty block) and are slower than v6 from Nk = 4096 on. f2s
  splits the keys over blocks and is 2.4x to 22.1x faster than v6 at
  d = 64 and 4.4x to 8.5x at d = 128. `fused` picks f2s here.
- **Memory.** No fused version allocates anything for prefill; f2s
  allocates at most 0.02 MB. This is what lets N = 65536 and 131072 run on
  an 8 GB GPU.

## Notes per version

What each version changes and what to look for in the measurements. These
are the reasons for the design; the numbers decide whether they hold.

### f1: simple fusion (`fused.cu`)

One block (256 threads) per query row i. The row of Nk scores lives in
shared memory, and the three stages follow each other inside the block:
scores (thread t takes keys t, t + 256, ...), block max, exp and block sum,
then the product with V. For the product there are only d outputs for 256
threads, so the keys are dealt to 256 / d parts; thread t = p d + c sums
part p for column c (a warp reads `V[j][c .. c + 31]`, coalesced) and the
parts are added at the end.

- S never goes to DRAM. In `../memopt` v6 softmax alone is 43% of the time
  at N = 4096 because S (64 MB) does not fit in the 40 MB L2; here the row
  is in shared memory.
- No reuse: every block reads all of K and all of V again, Nq times in
  total. K and V are small (1 MB each at N = 4096, d = 64), so this is L2
  traffic, not DRAM, but it is one global load per multiply-add, as in
  `../memopt` v1. f1 should be compared with v1, not with v6.
- Limit: Nk + d + 288 floats of shared memory per block.

### f2: online softmax (`fused_online.cu`)

Same layout, but one pass over the keys in chunks of 256 with a running max
m, a running denominator l and a running output:

    m_new = max(m, max_j s_j)      alpha = exp(m - m_new)
    l     = l alpha + sum_j exp(s_j - m_new)
    acc_c = acc_c alpha + sum_j exp(s_j - m_new) V[j][c]

and O = acc / l at the end. Shared memory no longer depends on Nk, so the
limit of f1 is gone (Nk = 65536 in decoding runs). The price is two block
reductions and one extra exp per thread for every chunk of 256 keys, where
f1 has two reductions per row. The block reduction is a warp-shuffle
reduction, one shared store per warp, and a second shuffle reduction (two
barriers), instead of an 8-level tree in shared memory.

### f2s: keys split over blocks (`fused_online.cu`)

The update of f2 is associative: two partial results (m, l, acc) of
disjoint key ranges merge to (M, l1 e^(m1 - M) + l2 e^(m2 - M), ...) with
M = max(m1, m2). f2s gives every query row G blocks, each reducing its own
segment of the keys, and a second small kernel merges the G partial
results. G is chosen so that the grid has about two blocks per SM; with
many query rows G = 1 and f2s is f2. It is meant for decoding: with Nq = 1
f1 and f2 are a single block on one of the 48 SMs, and `../memopt` found
that the best prefill kernels are the worst there.

### f3: tiled fusion (`fused_tiled.cu`)

The structure of FlashAttention on one GPU block: a block owns R = 32, 64
or 128 query rows (f3a, f3b, f3c) and loops over tiles of 32 keys. Per
tile: load the K and V tiles into shared memory once for all R rows,
compute the R x 32 scores in registers, update m, l per row (online
softmax), write the R x 32 tile of exp(s - m) to shared memory, and add
P V to the R x d outputs, which stay in registers until the end.

- **Reuse.** A K or V element is loaded from global memory once per block
  and used by R rows (f1, f2: by one).
- **Thread layout.** In a warp, lane = 8 rg + x. A thread owns rows
  `4 TR w + rg + 4 m`, keys `x + 8 n` of the tile and columns
  `4 x + 32 g .. + 3`, for TR = R / 32 rows, 4 keys and d / 8 columns. The
  8 lanes with the same rg hold all 32 scores of their rows, so the row max
  and the row sum are three `__shfl_xor_sync` steps inside the group, and
  because the same threads own the same rows in the output step, m, l and
  alpha never leave the registers.
- **Memory access.** The patterns of `../memopt` v3 and v4: float4 loads,
  tile rows padded (d + 4 floats for Q and K, 40 for P) so that no shared
  access has a bank conflict, and register blocking (TR + 4 float4 loads
  for 16 TR multiply-adds in the score step).
- **R.** More rows per block means more reuse per load but fewer, larger
  blocks (N = 4096: 128, 64 or 32 blocks for 48 SMs) and more shared
  memory per block. `../memopt` found the best tile to depend on the
  kernel and the size; f3a/b/c are there to measure it.
- With Nq = 1 a block still computes R rows, so f3 is not the kernel for
  decoding; `attention_fused_decode` uses f2s there.

## Relation to the other parts

- **Part C (`../memopt`).** Its README ends with the roofline of the
  unfused design: S goes through DRAM four times, v6 reaches 78% of that
  bound and softmax is 43% of the time. f3 is that step: the same access
  patterns applied to the two inner products, with S kept on chip.
  `run_euler.sh` runs v0, v1, v4m and v6 in the same job as the fused
  versions.
- **Part B (`../PartB`).** Its warp-shuffle softmax reduces a row of S that
  is in global memory; here the same shuffles reduce scores that are still
  in registers.
- **Part A / E (`../baseline`).** Same inputs, timing rule, check and csv
  line; `torch_check.sh` uses `torch_ref.py`. Part A's CPU versions also
  avoid the score matrix (one temporary row per query), which is what f1
  does on the GPU.

## Limitations

- One head, no mask, float32.
- f1: Nk limited by the shared memory of a block. f3: d = 32, 64, 96 or
  128. f1 and f2: d <= 1024. Outside these a version falls back to f2 (the
  driver then reports it as not available instead of timing f2 under
  another name).
- f3 is written for prefill; with few query rows its blocks are mostly
  empty.
- At d = 128, f3 is slower than v6 for N = 512 to 2048 on the RTX 4060
  Laptop (one block per SM, see Results).
- Measured on one laptop GPU only (RTX 4060 Laptop, 24 SMs, 8 GB); not run
  on Euler. Long sequences past the Windows TDR limit (f2 at N >= 65536,
  f3a at 131072) were not run.

## Files

| File | Contents |
|---|---|
| `fused.cuh` | interface of all versions |
| `fused_common.cuh` | error check, shared-memory limits, `dot_row`, block reduction with warp shuffles |
| `fused.cu` | f1 |
| `fused_online.cu` | f2, f2s and the merge kernel |
| `fused_tiled.cu` | f3a, f3b, f3c and `attention_fused` |
| `main.cu` | driver: inputs, timing, check, memory, csv line |
| `test.sh` | correctness on awkward shapes |
| `torch_check.sh` | every version against PyTorch |
| `sweep.sh` | the measurements: test, sweep with the three-kernel reference, long sequences |
| `run_euler.sh` | Slurm job: build, then `sweep.sh` |
| `run_local.sh` | the same on a machine without Slurm |
| `ncu_euler.sh` | Slurm job: Nsight Compute counters |
| `ncu_local.sh` | the same counters on a machine without Slurm |
| `emu/` | the emulation of the kernels (`emu.rb`) and the bank-conflict count of f3 (`banks.rb`), Ruby |
| `results/run1.txt` | output of `run_local.sh` on the RTX 4060 Laptop GPU (the tables in Results); the machine name and the local path in two error lines were replaced by `(removed)` and `<repo>`, nothing else was changed |
| `results/torch_check.txt` | output of `torch_check.sh` (PyTorch 2.15.0, CPU) |
| `results/ncu_local.txt` | output of `ncu_local.sh` (Table 5); the local path of the profiled programs was replaced by `<repo>` |
| `results/ncu_f3b_d128.txt` | occupancy of f3b at d = 64 and 128 (the command and the kept lines are in the file) |
