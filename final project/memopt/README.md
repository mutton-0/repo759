# memopt: memory-access optimizations for attention (part C)

Attention for one head, float32, row-major:

    O = softmax(Q K^T / sqrt(d)) V,   Q, K, V, O: N x d,   S = Q K^T: N x N

This folder starts from a naive three-kernel CUDA version (QK^T, softmax, PV)
and adds one memory-access optimization per version, so every version can be
compared with the one before it. Each version is its own `.cu` file.

## Summary (updated with every version)

Euler, RTX 4000 Ada, N = 4096, d = 64, best of two jobs (138759, 138760),
all versions pass (max error about 1e-7, limit 1e-4). Details and profiler
evidence are in the notes per version below.

| Version | Optimization | Total (ms) | vs previous | vs v0 |
|---|---|---|---|---|
| v0 | naive baseline | 23.103 | - | 1.0x |
| v1 | coalesced access | 3.076 | 7.51x | 7.5x |
| v2a | shared-memory tiles (no padding) | 4.429 | 0.69x | 5.2x |
| v2b | + padding of the qk tiles | 3.112 | 1.42x | 7.4x |
| v3 | float4 (128-bit) loads | 2.384 | 1.31x | 9.7x |
| v4a | register blocking, 2 x 2 per thread | 1.129 | 2.11x (vs v3) | 20.5x |
| v4b | register blocking, 4 x 4 per thread | **1.021** | 2.34x (vs v3) | **22.6x** |
| v4c | register blocking, 8 x 8 per thread | 1.051 | 2.27x (vs v3) | 22.0x |

With d = 128 the best version is v4c: 42.60 -> 1.32 ms, 32x faster than v0.

Main findings so far:

1. **Coalescing (v0 -> v1, 7.5x).** Mapping `threadIdx.x` to the contiguous
   dimension cuts global sectors per request from 32 to 4; the measured
   gain (7.3-7.8x in all jobs) is close to the predicted 8x.
2. **Bank conflicts (v2a -> v2b, 1.42x).** Reading a K tile by column
   gives a 32-way conflict (17 wavefronts per shared load instead of 1).
   One float of padding per row removes all conflicts; qk gets 1.9x
   faster.
3. **Padding is not free.** Padding a tile that has no conflict (pv) breaks
   16-byte alignment, the compiler loses `LDS.128`, and pv gets slower.
4. **Tiling alone did not beat v1 for qk.** L1 and shared memory are the
   same hardware on Ada; v1 and v2b both issue 16.78 M load instructions
   in the inner loop. The real cost is load instructions per
   multiply-add, which v3 (float4) and v4 (register blocking) reduce.
5. **float4 (v2b -> v3, 1.31x).** qk issues 4x fewer shared-load
   instructions (16.78 M -> 4.19 M, still no conflicts with 36-float rows)
   and gets 1.9x faster.
6. **Register blocking (v3 -> v4, 2.3x at d = 64, 3.0x at d = 128).** Each
   thread computes T x T outputs, so shared loads per FMA drop from 0.5 to
   1 / (2T) in qk and from 1.25 to (T + 4) / 16T in pv, exactly as counted
   by Nsight. **The best T differs per kernel** (TA comment on competing
   resources): qk is fastest with T = 8 (3.7x vs v3) although only one
   block fits per SM (168 registers per thread, 17% occupancy); pv is
   fastest with T = 2 (3.4x), because pv has only N x d outputs and a
   larger T leaves SMs without work (32 blocks for 48 SMs at T = 8).
7. **After v4 the unfused design is near its limit.** S (N x N) must go
   through DRAM four times; on the roofline of this design v4b reaches
   74% (d = 64). softmax, already at DRAM speed since v1, is now 40% of
   the time. The next big step is not to write S at all (fused kernel,
   part D).
8. **The cache size decides the limit.** S fits in the 40 MB L2 up to
   N = 2048 (16.8 MB) and not at N = 4096 (64 MB): softmax takes 11x
   longer for 4x the data, and GFLOP/s drops for all versions.
9. **Decoding (Nq = 1) is a different problem.** With one query row pv
   takes over 90% of the time and runs on 2 of the 48 SMs; the simple v1
   is the fastest version up to Nk = 16384. The memory optimizations fix
   how each thread accesses memory, not how many threads there are.

**Note on the GPUs.** The Euler `instruction` partition has two GPU models
with the same chip (cc 8.9): RTX 4000 SFF Ada (70 W, 280 GB/s) and RTX 4000
Ada (130 W, 360 GB/s). Slurm picks one per job, and the run script prints
which. Times are only compared within one GPU model. The summary and the
sweep are from the RTX 4000 Ada; the notes for v0-v2 were measured on the
SFF card. Since step 7 the driver warms the GPU up for 300 ms before
timing, which makes repeated jobs agree within 3.4% (see
"Reproducibility").

## Plan

| Version | File | Change (on top of the previous version) | Status |
|---|---|---|---|
| v0 | `v0_naive.cu` | naive: one thread per output, thread index walks the row dimension | done |
| v1 | `v1_coalesced.cu` | coalescing: thread index walks the contiguous dimension | done |
| v2a / v2b | `v2_smem_pad.cu` | shared-memory tiles without / with padding (bank conflicts) | done |
| v3 | `v3_float4.cu` | `float4` vectorized loads | done |
| v4a / v4b / v4c | `v4_regblock.cu` | register blocking: each thread computes 2 x 2 / 4 x 4 / 8 x 8 outputs | done |
| v4m | `v4_regblock.cu` | qk of v4c + pv of v4a (best stage of each), base of v6 | done |
| v6 | `v6_double_buffer.cu` | v4m + double buffering of the shared tiles in pv | done |

Loop unrolling (planned as v5) is not a separate version: the inner loops
of v2-v3 have compile-time trip counts and are already unrolled by the
compiler, and in v4 full unrolling is required anyway (`#pragma unroll`
over the register arrays, see the v4 notes).

Shared-memory tiling itself is part B's topic (`../PartB/tiled.cu`). It
appears here only because padding needs a tiled kernel; the gain claimed by
part C for v2 is v2a -> v2b.

## Interface (for the benchmark and the other parts)

`memopt.cuh` declares, for every version `vX`:

```cpp
// Q, K, V, O: N x d
void attention_memopt_vX(const float* Q, const float* K, const float* V,
                         float* O, int N, int d);
// decode shape: Q, O: Nq x d (e.g. Nq = 1); K, V: Nk x d (the KV cache)
void attention_memopt_vX_decode(const float* Q, const float* K,
                                const float* V, float* O, int Nq, int Nk,
                                int d);
```

- All pointers are **device** pointers; the functions only launch kernels,
  there are no host/device copies inside.
- The N x N score matrix is kept in a scratch buffer that is allocated on
  the first call and reused (`get_workspace` in `common.cuh`), so a timed
  call does not include `cudaMalloc`.
- Inside, every version is three stages (`AttentionStages` in `common.cuh`):
  `qk` (S = Q K^T / sqrt(d)), `softmax` (row-wise, in place) and `pv`
  (O = S V). The driver times each stage separately.

## Build and run

```bash
make                 # Euler, RTX 4000 Ada (sm_89)
make ARCH=sm_120     # another GPU: set its compute capability
./memopt list                 # names of all versions
./memopt info                 # GPU, peak FP32 GFLOP/s, DRAM GB/s, L2 size
./memopt <version> N d [Nq]   # Nq query rows (default N), N key/value rows
```

On Euler (compute nodes only), from this folder:

- `sbatch run_euler.sh`: every version on every size in one job (prefill
  N = 256 ... 8192 and decoding Nq = 1, Nk = 1024 ... 65536, for d = 64
  and 128), about 2 minutes. It prints the node, `./memopt info`, one csv
  line per run, and at the end the SM clock range, max power and max
  temperature while the GPU was busy.
- `sbatch ncu_euler.sh v3 v4a v4b v4c`: Nsight Compute counters for the
  given versions (N = 2048, d = 64), including registers per thread,
  shared memory per block and theoretical / achieved occupancy.
- `sbatch ncu_pv.sh`: Nsight Compute on the pv kernel in steady state
  (warm L2, `--cache-control none`) for the decoding shape and for v4m vs
  v6 (DRAM bytes, L2 hit rate, achieved occupancy, stall reasons).

Figures and tables from the output (Python with matplotlib):

```bash
python plot.py results/<file>.txt --out figures
```

writes `figures/ladder.png` (time per stage per version at N = 4096,
d = 64), `figures/prefill.png` (GFLOP/s vs N), `figures/decode.png` (time
vs Nk), `figures/roofline.png` and `figures/regblock.png` (the register
tiles of v4), and prints the markdown tables of the
results section. Several outputs of the same GPU model can be given; the
best time per point is used. The raw
Euler outputs are kept in `results/`.

Output of one run:

```
version v1  Nq 4096  Nk 4096  d 64
time_ms  qk ...  softmax ...  pv ...  total ...
gflops ...  softmax_gbs ...
max_err ... (256 rows checked)  PASS
csv,v1,4096,4096,64,...
```

## Method

- **Inputs:** uniform random in [-1, 1] with a fixed seed, so every version
  gets the same data.
- **Correctness:** each output row is compared with a CPU reference in double
  precision. Up to 256 rows spread evenly over the output are checked (all
  rows if Nq <= 256, the first and last row always). Pass if the max absolute
  error is below 1e-4, the team's criterion against PyTorch fp32.
- **Timing:** CUDA events around each stage; untimed warm-up runs until
  300 ms of GPU time have passed (so the GPU clock has boosted, see
  "Reproducibility"), then the minimum over 10 runs, for each stage and for
  the total. Before step 7 the warm-up was 3 runs.
- **GFLOP/s:** `4 N^2 d / time` (2 N^2 d for QK^T and 2 N^2 d for PV;
  softmax not counted).
- **softmax_gbs:** `8 N^2 / softmax time`, i.e. the bandwidth if S were read
  once and written once (the minimum traffic of the softmax stage).
- **Sizes:** main table N = 4096, d = 64; prefill sweep N = 256 ... 8192
  for d = 64 and d = 128; decoding Nq = 1 with Nk = 1024, 4096, 16384,
  65536 (the same sizes as `../baseline/run_compare.sh`).

## Results (Euler, cc 8.9)

### Main size, N = 4096

Each row is "before -> after" for one optimization; the speedup is against
the row above (for v4a/b/c: against v3). Best of jobs 138759 and 138760
(`results/ada_run1.txt`, `ada_run2.txt`), RTX 4000 Ada.

d = 64:

| Version | qk (ms) | softmax (ms) | pv (ms) | total (ms) | GFLOP/s | speedup vs previous | max err |
|---|---|---|---|---|---|---|---|
| v0 | 10.126 | 2.791 | 10.147 | 23.103 | 185.9 | - | 1.2e-07 |
| v1 | 1.309 | 0.415 | 1.353 | 3.076 | 1396.3 | 7.51x | 9.0e-08 |
| v2a | 2.803 | 0.415 | 1.204 | 4.429 | 969.8 | 0.69x | 9.0e-08 |
| v2b | 1.487 | 0.414 | 1.202 | 3.112 | 1380.2 | 1.42x | 9.0e-08 |
| v3 | 0.772 | 0.408 | 1.196 | 2.384 | 1801.7 | 1.31x | 7.9e-08 |
| v4a | 0.361 | 0.406 | 0.355 | 1.129 | 3802.6 | 2.11x | 7.9e-08 |
| v4b | 0.234 | 0.410 | 0.374 | 1.021 | 4206.9 | 2.34x | 7.9e-08 |
| v4c | 0.211 | 0.412 | 0.426 | 1.051 | 4088.1 | 2.27x | 7.9e-08 |

d = 128:

| Version | qk (ms) | softmax (ms) | pv (ms) | total (ms) | GFLOP/s | speedup vs previous | max err |
|---|---|---|---|---|---|---|---|
| v0 | 19.988 | 2.760 | 19.800 | 42.596 | 201.7 | - | 1.2e-07 |
| v1 | 2.551 | 0.411 | 2.569 | 5.539 | 1550.9 | 7.69x | 8.5e-08 |
| v2a | 5.483 | 0.409 | 2.192 | 8.100 | 1060.5 | 0.68x | 8.5e-08 |
| v2b | 2.853 | 0.412 | 2.186 | 5.455 | 1574.5 | 1.48x | 8.5e-08 |
| v3 | 1.429 | 0.405 | 2.192 | 4.034 | 2129.3 | 1.35x | 8.5e-08 |
| v4a | 0.697 | 0.406 | 0.680 | 1.783 | 4818.3 | 2.26x | 8.5e-08 |
| v4b | 0.474 | 0.408 | 0.511 | 1.397 | 6150.6 | 2.89x | 8.5e-08 |
| v4c | 0.393 | 0.410 | 0.518 | 1.323 | 6492.7 | 3.05x | 8.5e-08 |

Earlier record on the RTX 4000 SFF Ada (280 GB/s), job 121247, v0-v2b
(old 3-run warm-up):

| Version | qk (ms) | softmax (ms) | pv (ms) | total (ms) | GFLOP/s | speedup vs previous | max err |
|---|---|---|---|---|---|---|---|
| v0 | 10.685 | 3.104 | 10.587 | 24.376 | 176.2 | - | 1.2e-07 |
| v1 | 1.364 | 0.520 | 1.446 | 3.338 | 1286.6 | 7.30x | 9.0e-08 |
| v2a | 2.842 | 0.523 | 1.238 | 4.606 | 932.5 | 0.72x | 9.0e-08 |
| v2b | 1.507 | 0.520 | 1.240 | 3.270 | 1313.6 | 1.41x | 9.0e-08 |

The speedups agree between the two cards; the faster card mainly helps the
memory-bound softmax (360 vs 280 GB/s).

### Sweep over N, d and the decoding shape

Best of jobs 138759 (euler04) and 138760 (euler03), both RTX 4000 Ada: 48
SMs, 360 GB/s DRAM, 40 MB L2; `./memopt info` reports 2175 MHz and 26.7
TFLOP/s FP32, the clock log shows up to 2385 MHz (29.3 TFLOP/s). All 160
runs of each job pass. The earlier sweeps on the SFF card (v0-v3) are in
`results/sff_run*.txt`. Figures from `plot.py`:

![time per stage](figures/ladder.png)
![prefill GFLOP/s](figures/prefill.png)
![decoding time](figures/decode.png)
![roofline](figures/roofline.png)

Prefill (Nq = Nk = N), total time in ms, d = 64:

| N | v0 | v1 | v2a | v2b | v3 | v4a | v4b | v4c |
|---|---|---|---|---|---|---|---|---|
| 256 | 0.206 | 0.026 | 0.039 | 0.031 | 0.027 | **0.024** | 0.028 | 0.039 |
| 512 | 0.534 | 0.059 | 0.086 | 0.062 | 0.050 | **0.040** | 0.047 | 0.062 |
| 1024 | 1.717 | 0.199 | 0.294 | 0.208 | 0.163 | **0.083** | 0.092 | 0.120 |
| 2048 | 5.862 | 0.694 | 1.022 | 0.690 | 0.508 | 0.241 | **0.205** | 0.257 |
| 4096 | 23.103 | 3.076 | 4.429 | 3.112 | 2.384 | 1.129 | **1.021** | 1.051 |
| 8192 | 89.812 | 12.108 | 17.183 | 11.946 | 9.047 | 4.602 | 3.716 | **3.685** |

d = 128:

| N | v0 | v1 | v2a | v2b | v3 | v4a | v4b | v4c |
|---|---|---|---|---|---|---|---|---|
| 256 | 0.279 | 0.037 | 0.055 | 0.040 | 0.032 | **0.026** | 0.032 | 0.046 |
| 512 | 0.867 | 0.103 | 0.156 | 0.110 | 0.085 | **0.046** | 0.051 | 0.069 |
| 1024 | 2.918 | 0.346 | 0.512 | 0.340 | 0.252 | 0.120 | **0.106** | 0.134 |
| 2048 | 10.875 | 1.323 | 1.959 | 1.306 | 0.950 | 0.369 | 0.303 | **0.299** |
| 4096 | 42.596 | 5.539 | 8.100 | 5.455 | 4.034 | 1.783 | 1.397 | **1.323** |
| 8192 | 168.607 | 22.171 | 32.140 | 21.630 | 15.995 | 6.811 | 5.417 | **4.828** |

Decoding (Nq = 1), total time in ms, d = 64:

| Nk | v0 | v1 | v2a | v2b | v3 | v4a | v4b | v4c |
|---|---|---|---|---|---|---|---|---|
| 1024 | 0.099 | **0.033** | 0.061 | 0.057 | 0.055 | 0.048 | 0.060 | 0.087 |
| 4096 | 0.369 | **0.094** | 0.210 | 0.198 | 0.191 | 0.163 | 0.208 | 0.301 |
| 16384 | 1.447 | **0.347** | 0.806 | 0.764 | 0.737 | 0.622 | 0.799 | 1.171 |
| 65536 | 7.366 | 2.937 | 3.238 | 3.073 | 2.922 | **2.469** | 3.158 | 4.669 |

d = 128:

| Nk | v0 | v1 | v2a | v2b | v3 | v4a | v4b | v4c |
|---|---|---|---|---|---|---|---|---|
| 1024 | 0.102 | **0.035** | 0.069 | 0.061 | 0.057 | 0.049 | 0.064 | 0.094 |
| 4096 | 0.379 | **0.101** | 0.235 | 0.213 | 0.198 | 0.166 | 0.213 | 0.310 |
| 16384 | 1.482 | **0.371** | 0.893 | 0.810 | 0.759 | 0.631 | 0.811 | 1.192 |
| 65536 | 8.992 | **3.089** | 3.956 | 3.626 | 3.349 | 3.236 | 3.964 | 5.474 |

What the sweep shows:

- **The best register tile grows with the problem.** v4a (2 x 2) is the
  fastest for small N (up to 1024 at d = 64, 512 at d = 128), v4b (4 x 4)
  at N = 2048-4096 for d = 64, and v4c (8 x 8) at N = 8192 and for d = 128
  from N = 2048 on. A larger tile does fewer loads
  per FMA but makes fewer, larger blocks; that only pays off when there
  are enough blocks to fill the 48 SMs.
- **Distance to the peak.** The best points are 5.2 TFLOP/s (d = 64, v4b,
  N = 2048) and 7.2 TFLOP/s (d = 128, v4c, N = 2048), 18% and 25% of the
  29.3 TFLOP/s FP32 peak (v3: 7%).
- **Roofline of the unfused design.** With three kernels, S is written by
  qk, read and written by softmax and read by pv: at least 16 N^2 bytes of
  DRAM traffic for 4 N^2 d flops, i.e. an arithmetic intensity of about
  d / 4 (15.8 FLOP/byte at d = 64, N = 4096). The roof there is
  360 GB/s x 15.8 = 5.7 TFLOP/s. v4b reaches 74% of it at d = 64 and v4c
  58% at d = 128 (v3: 32% and 19%). A fused kernel that never writes S
  (part D) has an intensity of about N / 4 = 1024 and would be limited by
  compute instead.
- **The L2 cliff.** S is 16.8 MB at N = 2048 (fits in the 40 MB L2) and
  64 MB at N = 4096 (does not). The softmax of v4b takes 0.036 ms at
  N = 2048 and 0.410 ms at N = 4096: 11.5x longer for 4x the data, now at
  DRAM speed. GFLOP/s of every version drops after N = 2048.
- **softmax becomes the largest single cost.** At N = 4096, d = 64 it is
  12% of the time in v0, 17% in v3 and 40% in v4b. It runs at about 90%
  of DRAM bandwidth since v1, so only fusion can remove it.
- **Decoding (Nq = 1) does not follow the prefill ranking.** pv takes
  over 90% of the time. v1 is the fastest up to Nk = 16384 (0.35 ms vs
  0.62 ms for v4a at d = 64): its threads outside the single query row
  return at once, while the tiled versions compute a whole tile of 16T
  or 32 rows of which one is real, on d / 64 or d / 32 blocks (1-4 SMs).
  v4c, with 128-row tiles, is the slowest tiled version. At Nk = 65536
  v1's pv gets 8.8x slower for 4x the keys; we have not explained this
  yet (step 8).

### Reproducibility and the GPU clock

The sweep was run three times on the same node and GPU model (euler01,
RTX 4000 SFF Ada): `results/sff_run1.txt`, `sff_run2.txt` (job 136787) and
`sff_run3.txt` (job 136788). N = 4096, d = 64, ms:

| Version | stage | run 1 | run 2 | run 3 |
|---|---|---|---|---|
| v0 | total | 24.05 | 24.57 | 24.13 |
| v1 | qk / softmax / pv | 1.368 / 0.519 / 1.447 | 1.848 / 0.519 / 1.912 | 1.849 / 0.518 / 1.913 |
| v2b | qk / softmax / pv | 1.789 / 0.521 / 1.451 | 2.239 / 0.518 / 1.742 | 2.239 / 0.520 / 1.746 |
| v3 | qk / softmax / pv | 0.889 / 0.513 / 1.410 | 1.137 / 0.513 / 1.751 | 1.140 / 0.511 / 1.753 |

Over all prefill points with N >= 1024, the max/min ratio between the runs
has a median of 1.25 for qk and 1.20 for pv, but at most 1.011 for the
softmax at N >= 4096. Runs 2 and 3 log the SM clock while the GPU is busy
(last line of their output): it moves between 1785 and 2370 MHz, with at
most 66 W (limit 70 W) and 44 C. So the card is not throttled by power or
heat; its boost clock simply varies by up to 1.33x, and:

- the kernels limited by on-chip work (qk and pv of v1-v3: load
  instructions, shared memory, L1) scale with the SM clock, 1.25-1.35x
  between runs;
- the kernels limited by DRAM (softmax at N >= 4096) and v0 (mostly
  memory stalls) do not, within 1-2%.

On the SFF card `./memopt info` reports 1560 MHz (`cudaDevAttrClockRate`),
but the card runs above it, so the roofline uses the highest clock
measured in the job.

A likely part of the cause: each `./memopt` call is a new process that
starts on an idle GPU, and the old warm-up (3 runs, a few ms at N = 4096)
is shorter than the time the clock needs to boost. Since step 7 the driver
warms up for 300 ms of GPU time before timing.

**After the change** (step 7), two jobs on different nodes (138759 on
euler04, 138760 on euler03, both RTX 4000 Ada) agree closely: over all
prefill points with N >= 1024 the max/min ratio of the total time has a
median of 1.025 and a maximum of 1.034. Their clock logs show 190-200 busy
samples (25-30 before, as the GPU now spends most of the job working)
with an average of 2307 and 2361 MHz. These two jobs ran on the other GPU
model than the three SFF runs, so this is not a strict before/after test
on the same card, but the clock is now steady during timing and the jobs
agree. Comparisons are still made within one GPU model, and `plot.py`
combines repeated jobs of the same model by taking the best time per
point.

## Notes per optimization

One section per version: what was slow, what changed, why it is faster, the
measured before/after, and the profiler evidence. Added with each version.

### v0: naive baseline (`v0_naive.cu`)

Three kernels, written straight from the formula, one thread per output
element:

| Kernel | Thread mapping | Launch |
|---|---|---|
| `qk_v0` | x -> row i of S, y -> column j | 32 x 8 threads per block |
| `softmax_v0` | one thread per row (max, exp + sum, divide) | 128 threads per block |
| `pv_v0` | x -> row i of O, y -> column c | 32 x 8 threads per block |

The problem is the mapping x -> row. A warp is 32 threads with consecutive
`threadIdx.x`, and the hardware serves one warp-wide load in 32-byte
sectors. If the 32 threads read 32 consecutive floats (128 bytes) that is
4 sectors; here they read one float from each of 32 different rows:

| Access (per warp, per loop step) | Addresses of the 32 threads | Sectors | Useful bytes |
|---|---|---|---|
| `Q[i*d + k]` in qk | 32 rows, stride d | 32 | 12.5 % |
| `K[j*d + k]` in qk | same address | 1 (broadcast) | - |
| `S[i*Nk + j]` store in qk | 32 rows, stride Nk | 32 | 12.5 % |
| `row[j]` in softmax | 32 rows, stride Nk | 32 | 12.5 % |
| `S[i*Nk + j]` in pv | 32 rows, stride Nk | 32 | 12.5 % |
| `V[j*d + c]` in pv | same address | 1 (broadcast) | - |
| `O[i*d + c]` store in pv | 32 rows, stride d | 32 | 12.5 % |

So most memory instructions move 8x more sectors than needed. Part of this is
hidden by the L1/L2 caches (a thread reads `Q[i*d + k]` for k = 0, 1, 2, ...,
so the rest of a sector is often still in cache for the next step), which
is why the measured gain of v1 can be smaller than 8x.

The softmax kernel has a second problem: only Nq threads in total. For
N = 4096 that is 128 warps for the whole GPU, and in the decode shape
(Nq = 1) a single thread walks the whole row of length Nk.

Measured on Euler (N = 4096, d = 64): 24.27 ms in total, of which QK^T
10.62 ms (44 %), softmax 3.07 ms (13 %) and PV 10.58 ms (44 %). The two
matrix products take almost 90 % of the time, so they are where the later
optimizations (tiling, float4, register blocking) matter most.

### v1: coalesced access (`v1_coalesced.cu`)

Same arithmetic as v0; only the mapping of threads to data changes, so that
`threadIdx.x` walks the dimension that is contiguous in memory:

| Kernel | v0 mapping | v1 mapping |
|---|---|---|
| qk | x -> row i | x -> column j; K is first transposed to Kt (d x Nk) |
| softmax | one thread per row | one block (256 threads) per row, threads stride over j |
| pv | x -> row i | x -> column c |

Accesses of one warp after the change:

| Access | Addresses of the 32 threads | Sectors |
|---|---|---|
| `Q[i*d + k]` in qk | same address | 1 (broadcast) |
| `Kt[k*Nk + j]` in qk | 32 consecutive floats | 4 |
| `S[i*Nk + j]` store in qk | 32 consecutive floats | 4 |
| `row[j]` in softmax | 32 consecutive floats | 4 |
| `S[i*Nk + j]` in pv | same address | 1 (broadcast) |
| `V[j*d + c]` in pv | 32 consecutive floats | 4 |
| `O[i*d + c]` store in pv | 32 consecutive floats | 4 |

Why K is transposed: with x -> j, reading `K[j*d + k]` directly would put
neighboring threads d floats apart, the same problem as before. The
transpose kernel costs one pass over K (Nk x d floats, 1 MB for N = 4096,
d = 64) and is included in the qk time, while the qk kernel goes over all
of Kt once for every query row, so the extra pass is small (its own time is
in the profiler output).

The softmax change also fixes the parallelism problem of v0: there are now
Nq blocks of 256 threads instead of Nq threads, and the decode shape
(Nq = 1) uses a whole block instead of one thread. The max and the sum of a
row are combined with a shared-memory tree reduction (`block_reduce`); a
warp-shuffle reduction is part B's topic.

Measured on Euler (N = 4096, d = 64, job 118707), v0 -> v1:

| Stage | v0 (ms) | v1 (ms) | Speedup |
|---|---|---|---|
| qk (incl. transpose) | 10.621 | 1.352 | 7.9x |
| softmax | 3.071 | 0.518 | 5.9x |
| pv | 10.577 | 1.428 | 7.4x |
| total | 24.275 | 3.306 | 7.3x |

The gain is close to the 8x predicted by the sector count. The softmax now
moves S at 259 GB/s counting one read and one write, close to the 280 GB/s
peak bandwidth on the card's spec sheet (the kernel passes over a row three
times, but only the first pass comes from DRAM, see below). So after v1 the
softmax stage is memory-bound and the remaining time is in the two matrix
products (84 % of the total).

Profiler evidence (`sbatch ncu_euler.sh v0 v1`, N = 2048, d = 64, first
call of each kernel). Sectors per request = sectors / requests of the
global loads (ld) and stores (st):

| Kernel | ld sectors/request | st sectors/request | ld bytes used per sector | ld sectors in total |
|---|---|---|---|---|
| qk | 16.5 -> 2.5 | 32 -> 4 | 12.5 % -> 82.5 % | 276.8 M -> 41.9 M |
| softmax | 32 -> 4 | 32 -> 4 | 12.5 % -> 100 % | 12.6 M -> 1.6 M |
| pv | 16.5 -> 2.5 | 32 -> 4 | 12.5 % -> 82.5 % | 276.8 M -> 41.9 M |

These match the tables above exactly. In qk and pv every loop step has two
loads, one per operand: in v0 that is 32 + 1 (broadcast) sectors, so
(32 + 1) / 2 = 16.5 per request; in v1 it is 1 (broadcast) + 4, so 2.5. The
broadcast load uses only 4 of the 32 bytes of its sector, which is why v1
reaches 82.5 % and not 100 % ((4 + 4 x 32) / (5 x 32) = 82.5 %).

What the DRAM counters add:

- qk reads only 1.05 MB from DRAM in both v0 and v1, i.e. Q and K once.
  At this size the data stays in the L2 cache, so the 8x waste of v0 was
  traffic between L1 and L2, not DRAM traffic. Coalescing fixes it anyway
  because every sector still costs a transaction.
- softmax reads 16.78 MB from DRAM, which is exactly S (2048 x 2048 x 4 B)
  once, although it passes over each row three times: the second and
  third pass hit in cache.
- The transpose in v1 takes 8.9 us next to 1.00 ms for the qk kernel
  (under 1 %); its loads are 12.5 % efficient, as expected, but it does
  not matter.
- softmax_v1 has a few shared-memory bank conflicts (4,046 in total, about
  2 per block), which is negligible.

Note: ncu fixes the clocks and flushes the caches before each kernel, so its
`gpu__time_duration` is longer than the event timings; it is only used to
compare kernels with each other, not as the reported time.

The same run also gives the event timings at N = 2048, where S is only
16.8 MB: there the v1 softmax reaches 683 GB/s, above the DRAM peak, because
S written by qk is still in L2. At N = 4096 (S = 64 MB) it falls to
259 GB/s, close to DRAM peak. The size of the problem relative to the L2
cache therefore changes which limit a kernel hits.

### v2: shared-memory tiles and padding (`v2_smem_pad.cu`)

**Tiling (v1 -> v2a, part B's topic, listed for completeness).** qk and pv
are matrix products. A block of 32 x 32 threads computes a 32 x 32 tile of
the output; in steps of 32 along the inner dimension it loads one 32 x 32
tile of each operand into shared memory (coalesced, one float per thread)
and then every thread reads 32 values of each tile from shared memory. Each
float loaded from global memory is now used by 32 threads. qk loads both Q
and K tiles along k, so the transpose kernel of v1 is no longer needed.
softmax is unchanged (v1's kernel).

**Bank conflicts (v2a).** Shared memory has 32 banks, 4 bytes wide; the
float at index `a` sits in bank `a % 32`. A warp's shared load takes one
pass if the 32 threads hit 32 different banks (or the same address, a
broadcast); threads that hit different addresses in the same bank are
served one after the other. In qk a warp has fixed `ty` and `tx` = 0..31:

| Read in qk | Index in v2a (row = 32 floats) | Bank | Passes |
|---|---|---|---|
| `Qs[ty][kk]` | `ty*32 + kk` | same address for all | 1 (broadcast) |
| `Ks[tx][kk]` | `tx*32 + kk` | `kk` for all 32 threads | **32** |

So the inner loop of qk in v2a is serialized 32 ways. The tile of K has to
be read along a column because S = Q K^T needs row j of K for column j of S.

**Padding (v2a -> v2b, part C's gain).** Declaring the qk tiles as
`[32][33]` moves every row one bank further:

| Read in qk | Index in v2b (row = 33 floats) | Bank | Passes |
|---|---|---|---|
| `Ks[tx][kk]` | `tx*33 + kk` | `(tx + kk) % 32`, all different | 1 |

The cost is 32 unused floats per tile (4 % more shared memory).

**Why pv is not padded.** In pv a warp reads `Ps[ty][jj]` (broadcast) and
`Vs[jj][tx]` (32 consecutive floats, 32 banks), which is already conflict
free. We first padded both kernels and pv got slower. The SASS
(`cuobjdump -sass`, sm_89) shows why: with 32-float rows, `Ps[ty][jj..jj+3]`
is 16-byte aligned and the compiler reads it with one 128-bit `LDS.128`;
with 33-float rows the alignment is lost and every read is a scalar `LDS`.
Shared-load instructions per 32-wide tile:

| Kernel | rows of 32 floats | rows of 33 floats |
|---|---|---|
| qk | 16 `LDS.128` (Ks with 32-way conflicts) | 64 `LDS` (no conflicts) |
| pv | 8 `LDS.128` + 32 `LDS` = 40 | 64 `LDS` |

For qk, four times more load instructions is a good trade for removing the
32-way conflict; for pv it is pure cost. So v2b pads only the qk tiles, and
pv is the same in v2a and v2b. Padding is a fix for a specific access
pattern, not a free improvement.

Measured on Euler (N = 4096, d = 64, job 121247):

| Stage | v1 (ms) | v2a (ms) | v2b (ms) | v2a -> v2b |
|---|---|---|---|---|
| qk | 1.364 | 2.842 | 1.507 | 1.89x |
| softmax | 0.520 | 0.523 | 0.520 | - |
| pv | 1.446 | 1.238 | 1.240 | same kernel |
| total | 3.338 | 4.606 | 3.270 | 1.41x |

- Padding (part C's gain) makes qk 1.89x faster and the whole attention
  1.41x faster.
- Without padding, tiling makes qk 2.1x **slower** than v1: the 32-way
  conflicts cost more than the reuse gains.
- Even with padding, the tiled qk (1.507 ms) is not faster than the simple
  coalesced qk of v1 (1.364 ms); the tiled pv is 1.17x faster than v1's.

Profiler evidence (`sbatch ncu_euler.sh v1 v2a v2b`, job 121248, N = 2048,
d = 64). A *wavefront* is one pass of the shared-memory pipeline; a
conflict-free 32-bit warp load needs exactly one.

| qk kernel | shared-load instructions | wavefronts | wavefronts / instruction | bank conflicts | ncu time |
|---|---|---|---|---|---|
| v2a (rows of 32) | 4.19 M (`LDS.128`) | 71.3 M | 17.0 | 58.7 M | 2.31 ms |
| v2b (rows of 33) | 16.78 M (`LDS`) | 16.78 M | 1.0 | 0 | 1.21 ms |

The counts match the code exactly. v2a: 64 x 64 blocks x 32 warps x 2
k-tiles x 16 `LDS.128` = 4.19 M instructions; half of them read `Ks` with a
32-way conflict (32 wavefronts each) and half read `Qs` as a broadcast (2
wavefronts each), (32 + 2) / 2 = 17. v2b issues 4x more instructions
(scalar instead of 128-bit), but each takes one wavefront, so the total
work of the shared-memory pipeline drops 4.25x (71.3 M -> 16.8 M
wavefronts) and qk gets 1.9x faster.

**Why the tiled qk is not faster than v1.** Tiling did what it should for
global memory: global load requests of qk drop 32x (16.78 M in v1 ->
0.52 M in v2). But the inner loop still needs two loads per multiply-add,
now from shared memory instead of L1:

| Kernel | load instructions in the inner loop | where they are served |
|---|---|---|
| qk v1 | 16.78 M global loads | mostly L1 hits |
| qk v2b | 16.78 M shared loads | shared memory |
| pv v1 | 16.78 M global loads | mostly L1 hits |
| pv v2 | 10.49 M shared loads (8 `LDS.128` + 32 `LDS` per tile) | shared memory |

On Ada, L1 and shared memory are the same on-chip memory, so the same
number of load instructions takes about the same time, and v2 adds a
`__syncthreads()` pair per tile. qk v2b therefore ends up level with v1
(slightly slower), while pv v2 needs 1.6x fewer load instructions (thanks
to `LDS.128`) and is 1.17x faster. A padded pv would have needed 16.78 M
scalar loads, the same as v1, which is why padding it did not pay off.

The quantity to reduce from here on is **load instructions per
multiply-add**: wider loads (`float4`, v3) and reusing each loaded value
for several outputs held in registers (register blocking, v4).

### v3: float4 loads (`v3_float4.cu`)

v2 showed that the inner loops are limited by the number of load
instructions, two per multiply-add. A `float4` load moves 16 bytes in one
instruction, so v3 uses it wherever a thread needs 4 consecutive floats.

| Where | v2b | v3 |
|---|---|---|
| qk inner loop | `Qs[ty][kk]`, `Ks[tx][kk]`: 64 scalar `LDS` per tile | `Qs[ty][kk..kk+3]`, `Ks[tx][kk..kk+3]`: 16 `LDS.128` per tile |
| qk / pv tile loads (global -> shared) | 1 float per thread, 1024 threads | 1 float4 per thread, first 256 threads (8 warps) |
| pv inner loop | 8 `LDS.128` + 32 `LDS` (compiler already vectorized `Ps`) | same |
| softmax | scalar loads/stores | float4 loads/stores |

**Padding for float4.** A float4 must be 16-byte aligned, so a 33-float
row (v2b) cannot be used. Rows of 36 floats are aligned (144 bytes), and
they are also conflict-free for 128-bit loads: the hardware serves a
128-bit warp load 8 threads at a time; thread `tx` reads banks
`(4*tx + kk) % 32 ... +3`, so the 8 threads of one pass cover banks 0-31
exactly once.

| Rows of | `Ks[tx][kk]` read | Instructions per tile | Conflict |
|---|---|---|---|
| 32 floats (v2a) | `LDS.128` | 16 | 32-way |
| 33 floats (v2b) | scalar `LDS` | 64 | none |
| 36 floats (v3) | `LDS.128` | 16 | none |

So v3 combines the instruction count of v2a with the conflict-free access
of v2b. pv's inner loop is unchanged (each thread needs a different column
of `Vs`, which is not 4 consecutive floats for one thread; that needs
register blocking, v4), so only its tile loads change.

**Limits.** float4 needs 16-byte aligned addresses: `d % 4 == 0` (rows of
Q, K, V) and `Nk % 4 == 0` (rows of S). For other sizes the affected stages
fall back to the v2b / v1 kernels; all sizes used in this project satisfy
both.

**Measured** on Euler (RTX 4000 Ada, N = 4096, d = 64, same job as the
results table), v2b -> v3:

| Stage | v2b (ms) | v3 (ms) | Speedup |
|---|---|---|---|
| qk | 1.521 | 0.785 | 1.94x |
| softmax | 0.414 | 0.409 | 1.01x |
| pv | 1.223 | 1.221 | 1.00x |
| total | 3.162 | 2.421 | 1.31x |

**Nsight Compute** (`sbatch ncu_euler.sh v2b v3`, N = 2048, d = 64, first
call of each kernel):

| Kernel | Metric | v2b | v3 |
|---|---|---|---|
| qk | time (us) | 590.1 | 302.1 |
| qk | all instructions | 36.57 M | 22.87 M |
| qk | shared-load instructions | 16.78 M | 4.19 M |
| qk | shared-load wavefronts | 16.78 M | 12.58 M |
| qk | bank conflicts | 0 | 0 |
| qk | global load requests / sectors | 524,288 / 2.10 M | 131,072 / 2.10 M |
| softmax | time (us) | 69.8 | 57.6 |
| softmax | all instructions | 8.65 M | 5.73 M |
| softmax | global load / store requests | 393,216 / 262,144 | 98,304 / 65,536 |
| pv | time (us) | 446.0 | 450.9 |
| pv | shared-load instructions | 10.49 M | 10.49 M |
| pv | global load requests / sectors | 524,288 / 2.10 M | 131,072 / 2.10 M |

What the numbers show:

- **qk:** 4x fewer shared-load instructions, as planned, and still 0 bank
  conflicts with 36-float rows. Each `LDS.128` takes 3 wavefronts on
  average: 4 for `Ks` (512 bytes, 128 bytes per wavefront, the minimum) and
  2 for the broadcast `Qs`. So the wavefronts drop only 25%, but the time
  halves: the kernel was limited by the number of load instructions, not by
  the bytes moved through shared memory.
- **Global loads:** 4x fewer requests for the same sectors, i.e. the same
  bytes in fewer, wider instructions (100% of each sector used before and
  after).
- **softmax:** float4 cuts its instructions by 1.5x. At N = 2048 S is in
  L2 and softmax gets 1.21x faster; at N = 4096 S (64 MB) is read from DRAM
  at about 90% of peak in both versions (325 -> 329 GB/s), so it cannot get
  faster.
- **pv:** the shared-load count of the inner loop is unchanged (10.49 M),
  and so is the time. Reducing it needs each thread to compute several
  outputs (register blocking, v4).

### v4: register blocking (`v4_regblock.cu`)

After v3 the whole attention runs at about 7% of the FP32 peak, and the
notes above show why: every multiply-add needs a load from shared memory
(v3 qk: 2 `LDS.128` per 4 FMAs). Register blocking makes each thread
compute T x T outputs instead of one. For every step along the inner
dimension it loads T values of the Q tile and T values of the K tile into
registers and does all T^2 products, so every loaded value is used T times.

| Kernel | v3 | v4, T x T outputs per thread |
|---|---|---|
| qk | 1 output, 2 `LDS.128` per 4 FMA (0.5 loads/FMA) | rows `ty + 16 m`, columns `tx + 16 n`; 2T `LDS.128` per 4T^2 FMA (1 / 2T) |
| pv | 1 output, 1 `LDS.128` + 4 `LDS` per 4 FMA (1.25) | rows `ty + 16 m`, 4 consecutive columns; T + 4 `LDS.128` per 16 T FMA |

A block is always 16 x 16 threads; the tile of S is 16T x 16T, the tile of
O is 16T x 64.

Design points:

- **Which rows a thread owns.** In qk the thread owns rows 16 apart
  (`ty, ty + 16, ...`), not T neighboring rows. Then the 8 threads that
  share one 128-bit shared-memory pass read `Ks[tx + 16 n][kk]` from 8
  neighboring rows, which start in banks 0, 4, ..., 28 with the 36-float
  rows of v3: no bank conflict. With T neighboring rows per thread the row
  distance would be 4 T and every row stride that keeps 16-byte alignment
  gives a conflict.
- **pv owns columns, not rows of V.** In pv thread `tx` owns the 4
  consecutive columns `4 tx .. 4 tx + 3` of O, so it reads `Vs[j][4 tx]`
  and writes O with one `float4` each; the 16 threads of a half warp read
  256 consecutive bytes.
- **Unrolling is required.** `acc[T][T]` only lives in registers if every
  index is known at compile time, so all loops over m and n are
  `#pragma unroll`; otherwise the array goes to local memory (DRAM). The
  compiler reports 0 bytes of spill and stack frame for all three T.

**Resources and measured time (TA comment: registers, shared memory and
parallelism compete).** Nsight Compute on Euler (`sbatch ncu_euler.sh v3
v4a v4b v4c`, job 138761, `results/ncu_v3_v4.txt`), N = 2048, d = 64,
first call of each kernel. Loads / FMA = shared-load warp instructions /
FFMA warp instructions; every kernel executes the same 268.4 M FFMAs
(2048 x 2048 x 64), only the loads change.

| Kernel | Version | Registers / thread | Shared mem / block | Theoretical occupancy | Achieved occupancy | Blocks | Shared-load instr. | Loads / FMA | ncu time (us) |
|---|---|---|---|---|---|---|---|---|---|
| qk | v3 | 42 | 9.2 KB | 67% | 66% | 4096 | 4.19 M | 0.5 | 302 |
| qk | v4a (T = 2) | 44 | 9.2 KB | 83% | 80% | 4096 | 2.10 M | 0.25 | 122 |
| qk | v4b (T = 4) | 56 | 18.4 KB | 67% | 62% | 1024 | 1.05 M | 0.125 | **77** |
| qk | v4c (T = 8) | 168 | 36.9 KB | 17% | 17% | 256 | 0.52 M | 0.0625 | 83 |
| pv | v3 | 38 | 8.2 KB | 67% | 67% | 128 | 10.49 M | 1.25 | 451 |
| pv | v4a (T = 2) | 48 | 12.8 KB | 83% | 23% | 64 | 1.57 M | 0.19 | **192** |
| pv | v4b (T = 4) | 56 | 17.4 KB | 67% | 17% | 32 | 1.05 M | 0.125 | 215 |
| pv | v4c (T = 8) | 75 | 26.6 KB | 50% | 17% | 16 | 0.79 M | 0.094 | 294 |

- The load counts match the design exactly (1 / 2T in qk, (T + 4) / 16T in
  pv), there are no spills, and the wavefronts per shared load stay at
  about 3 as in v3 (v4b's qk shows 2% bank conflicts, negligible).
- **qk:** each step of T roughly halves the loads, and the time follows
  until T = 8: there 168 registers per thread allow only one block of 8
  warps per SM (17% occupancy), too few warps to hide the latency, and at
  N = 2048 T = 4 is faster. At N = 4096 (4x more blocks) T = 8 wins
  (0.211 vs 0.234 ms).
- **pv:** the theoretical occupancy is fine, but the achieved one is only
  17-23%: pv has N x d outputs, so at N = 2048 there are only 64 / 32 /
  16 blocks for 48 SMs. With T = 8 two thirds of the SMs have nothing to
  do. A smaller T is faster even though it needs more loads per FMA.

Measured with events (N = 4096, d = 64, results table above):

| Stage | v3 | v4a | v4b | v4c |
|---|---|---|---|---|
| qk (ms) | 0.772 | 0.361 | 0.234 | **0.211** (3.7x) |
| pv (ms) | 1.196 | **0.355** (3.4x) | 0.374 | 0.426 |
| total (ms) | 2.384 | 1.129 | **1.021** (2.3x) | 1.051 |

So the best tile is a property of the kernel and of the problem size, not
of the GPU alone: qk (N^2 outputs) wants the largest tile its registers
allow, pv (N d outputs) wants many small blocks. Taking the best stage of
each version (qk T = 8, pv T = 2) would give about 0.98 ms, 4% better
than v4b; v6 starts from that combination.

Correctness: all three pass at every size of the sweep and at sizes that
are not multiples of the tiles (N = 1000, 1001, 333; d = 60; Nq = 3, 7);
for d = 62 or Nk % 4 != 0 the stages fall back to v3 as in v3.

### v6: double buffering (`v6_double_buffer.cu`)

**Base: v4m.** v4 showed that the best register tile differs per kernel,
so v4m takes the qk of v4c (8 x 8 per thread) and the pv of v4a (2 x 4).
v6 changes only the pv of v4m, so v4m -> v6 is the gain of double
buffering alone.

**Why pv.** Every tile step of v4's pv is: load the next 32 keys of P and
V from global into shared memory, `__syncthreads()`, compute, sync. While
the loads are in flight the block has nothing to do, and pv has few warps
to switch to: only N x d outputs, 128 blocks at N = 4096 (d = 64) and an
achieved occupancy of about 20% (v4 notes). v6 keeps two shared buffers:

    load tile 0 -> registers -> buffer 0, sync
    for each tile t:
        issue the global loads of tile t + 1 into registers
        compute on buffer t % 2          (the loads complete meanwhile)
        store the registers into buffer (t + 1) % 2
        sync                              (one sync per tile instead of two)

Buffer (t + 1) % 2 was last read in step t - 1, before that step's sync,
so one barrier per tile is enough. The cost: 25.6 KB of shared memory per
block instead of 12.8 KB, and 67 registers per thread instead of 48 (the
prefetched tile lives in registers). Both still allow 3 blocks per SM,
more than pv's grid can use.

**Why not qk.** qk's loop over d has only d / 32 = 2 steps (d = 64), so
there is almost nothing to overlap, and two buffers of the 8 x 8 tiles
(2 x 36.9 KB) would exceed the 48 KB of static shared memory per block.

Correctness: v6 passes at all sizes of the sweep and at N = 32, 36, 333,
1000, 1001, d = 60, Nq = 1, 7; d = 62 and Nk % 4 != 0 fall back to v3.

### Prefill vs decoding (TA comment)

The decoding shape (one query row against a long KV cache) reacts to the
optimizations differently from prefill (sweep tables above):

- pv takes over 90% of the time, and it runs on d / 64 or d / 32 blocks,
  i.e. 1-4 of the 48 SMs. The tiled versions also compute a whole tile of
  16 T or 32 rows of which only one is real.
- v1, the simplest coalesced version, is the fastest up to Nk = 16384,
  because its threads outside the query row return at once.
- At Nk = 65536 v1's pv gets 8.8x slower for 4x the keys. Hypothesis: v1
  transposes K into a second buffer, so K, its transpose and V (16 MB
  each at d = 64) no longer fit in the 40 MB L2 together, and V is read
  from DRAM by only two warps, which exposes the full DRAM latency. The
  tiled versions do not transpose (K + V = 32 MB fit in L2) and grow
  linearly. `ncu_pv.sh` checks this with the DRAM bytes and L2 hit rate
  of pv in steady state (results below).
