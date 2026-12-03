# memopt: memory-access optimizations for attention (part C)

Attention for one head, float32, row-major:

    O = softmax(Q K^T / sqrt(d)) V,   Q, K, V, O: N x d,   S = Q K^T: N x N

This folder starts from a naive three-kernel CUDA version (QK^T, softmax, PV)
and adds one memory-access optimization per version, so every version can be
compared with the one before it. Each version is its own `.cu` file.

## Summary (updated with every version)

Euler, RTX 4000 Ada, N = 4096, d = 64, all versions in one Slurm job, all
pass (max error about 1e-7, limit 1e-4). Details and profiler evidence are
in the notes per version below.

| Version | Optimization | Total (ms) | vs previous | vs v0 |
|---|---|---|---|---|
| v0 | naive baseline | 23.524 | - | 1.0x |
| v1 | coalesced access | 3.003 | 7.83x | 7.8x |
| v2a | shared-memory tiles (no padding) | 4.510 | 0.67x | 5.2x |
| v2b | + padding of the qk tiles | 3.162 | 1.43x | 7.4x |
| v3 | float4 (128-bit) loads | 2.421 | 1.31x | 9.7x |
| v4a/b/c | register blocking (2x2 / 4x4 / 8x8 per thread) | pending | | |

Main findings so far:

1. **Coalescing (v0 -> v1, 7.8x).** Mapping `threadIdx.x` to the contiguous
   dimension cuts global sectors per request from 32 to 4; the measured
   gain is close to the predicted 8x.
2. **Bank conflicts (v2a -> v2b, 1.43x).** Reading a K tile by column
   gives a 32-way conflict (17 wavefronts per shared load instead of 1).
   One float of padding per row removes all conflicts; qk gets 1.88x
   faster.
3. **Padding is not free.** Padding a tile that has no conflict (pv) breaks
   16-byte alignment, the compiler loses `LDS.128`, and pv gets slower.
4. **Tiling alone did not beat v1 for qk.** L1 and shared memory are the
   same hardware on Ada; v1 and v2b both issue 16.78 M load instructions
   in the inner loop. The real cost is load instructions per
   multiply-add, which v3 (float4) and v4 (register blocking) reduce.
5. **float4 (v2b -> v3, 1.31x).** qk issues 4x fewer shared-load
   instructions (16.78 M -> 4.19 M, still no conflicts with 36-float rows)
   and gets 1.94x faster. softmax and pv barely change at N = 4096 (see 6
   and v4).
6. **softmax is memory-bound after v1** (about 90% of the DRAM peak at
   N = 4096); whether S fits in L2 (16.8 MB at N = 2048, 64 MB at
   N = 4096) decides which limit it hits. float4 only helps softmax when S
   is in L2 (1.21x at N = 2048, 1.01x at N = 4096).
7. **Decoding (Nq = 1) is a different problem.** With one query row, pv
   runs on 2 of the 48 SMs and takes 95% of the time; v2 and v3 do not
   help there (sweep in the results section). The memory optimizations
   fix how each thread accesses memory, not how many threads there are.

**Note on the GPUs.** The Euler `instruction` partition has two GPU models
with the same chip (cc 8.9): RTX 4000 SFF Ada (70 W, 280 GB/s) and RTX 4000
Ada (130 W, 360 GB/s). Slurm picks one per job, and the run script prints
which. Times are only compared inside one job. The summary above is the
latest job with all versions; the notes for v0-v2 and the full sweep
(figures) were measured on the SFF card.

## Plan

| Version | File | Change (on top of the previous version) | Status |
|---|---|---|---|
| v0 | `v0_naive.cu` | naive: one thread per output, thread index walks the row dimension | done |
| v1 | `v1_coalesced.cu` | coalescing: thread index walks the contiguous dimension | done |
| v2a / v2b | `v2_smem_pad.cu` | shared-memory tiles without / with padding (bank conflicts) | done |
| v3 | `v3_float4.cu` | `float4` vectorized loads | done |
| v4a / v4b / v4c | `v4_regblock.cu` | register blocking: each thread computes 2 x 2 / 4 x 4 / 8 x 8 outputs | done |
| v6 | `v6_double_buffer.cu` | double buffering of the shared-memory tiles | todo |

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

Figures and tables from the output (Python with matplotlib):

```bash
python plot.py results/<file>.txt --out figures
```

writes `figures/ladder.png` (time per stage per version at N = 4096,
d = 64), `figures/prefill.png` (GFLOP/s vs N), `figures/decode.png` (time
vs Nk) and `figures/roofline.png`, and prints the markdown tables of the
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

### Main size, N = 4096, d = 64

Each row is "before -> after" for one optimization; the
speedup is against the row above. All rows of a table come from the same
Slurm job, so they can be compared directly.

RTX 4000 Ada (360 GB/s), job with v0-v3:

| Version | qk (ms) | softmax (ms) | pv (ms) | total (ms) | GFLOP/s | speedup vs previous | max err |
|---|---|---|---|---|---|---|---|
| v0 | 10.362 | 2.818 | 10.316 | 23.524 | 182.6 | - | 1.2e-07 |
| v1 | 1.267 | 0.413 | 1.314 | 3.003 | 1430.0 | 7.83x | 9.0e-08 |
| v2a | 2.865 | 0.413 | 1.227 | 4.510 | 952.4 | 0.67x | 9.0e-08 |
| v2b | 1.521 | 0.414 | 1.223 | 3.162 | 1358.3 | 1.43x | 9.0e-08 |
| v3 | 0.785 | 0.409 | 1.221 | 2.421 | 1774.2 | 1.31x | 7.9e-08 |

RTX 4000 SFF Ada (280 GB/s), job 121247 with v0-v2b:

| Version | qk (ms) | softmax (ms) | pv (ms) | total (ms) | GFLOP/s | speedup vs previous | max err |
|---|---|---|---|---|---|---|---|
| v0 | 10.685 | 3.104 | 10.587 | 24.376 | 176.2 | - | 1.2e-07 |
| v1 | 1.364 | 0.520 | 1.446 | 3.338 | 1286.6 | 7.30x | 9.0e-08 |
| v2a | 2.842 | 0.523 | 1.238 | 4.606 | 932.5 | 0.72x | 9.0e-08 |
| v2b | 1.507 | 0.520 | 1.240 | 3.270 | 1313.6 | 1.41x | 9.0e-08 |

The speedups agree between the two cards; the faster card mainly helps the
memory-bound softmax (360 vs 280 GB/s).

### Sweep over N, d and the decoding shape

`results/sff_run1.txt`: one job on euler01, RTX 4000 SFF Ada (48 SMs,
1560 MHz, peak 19.2 TFLOP/s FP32, 280 GB/s DRAM, 40 MB L2, from
`./memopt info`). All 100 runs pass. Figures from `plot.py`:

![time per stage](figures/ladder.png)
![prefill GFLOP/s](figures/prefill.png)
![decoding time](figures/decode.png)

Prefill (Nq = Nk = N), total time in ms:

| N | d = 64: v0 | v1 | v2a | v2b | v3 | d = 128: v0 | v1 | v2a | v2b | v3 |
|---|---|---|---|---|---|---|---|---|---|---|
| 256 | 0.309 | 0.026 | 0.042 | 0.031 | 0.027 | 0.280 | 0.037 | 0.054 | 0.039 | 0.031 |
| 512 | 0.808 | 0.058 | 0.094 | 0.062 | 0.049 | 0.872 | 0.103 | 0.156 | 0.146 | 0.084 |
| 1024 | 2.607 | 0.199 | 0.322 | 0.206 | 0.162 | 2.936 | 0.412 | 0.569 | 0.470 | 0.250 |
| 2048 | 8.883 | 0.717 | 1.175 | 0.788 | 0.571 | 12.722 | 1.607 | 2.268 | 1.814 | 0.950 |
| 4096 | 24.052 | 3.345 | 5.393 | 3.762 | 2.816 | 45.770 | 6.994 | 8.923 | 7.970 | 4.406 |
| 8192 | 103.117 | 16.619 | 18.768 | 14.607 | 12.288 | 194.467 | 30.966 | 33.467 | 24.944 | 19.586 |

Decoding (Nq = 1), total time in ms:

| Nk | d = 64: v0 | v1 | v2a | v2b | v3 | d = 128: v0 | v1 | v2a | v2b | v3 |
|---|---|---|---|---|---|---|---|---|---|---|
| 1024 | 0.099 | 0.036 | 0.061 | 0.057 | 0.055 | 0.102 | 0.035 | 0.069 | 0.061 | 0.058 |
| 4096 | 0.372 | 0.106 | 0.211 | 0.200 | 0.193 | 0.382 | 0.101 | 0.235 | 0.212 | 0.206 |
| 16384 | 1.464 | 0.392 | 0.811 | 0.769 | 0.741 | 1.500 | 0.371 | 0.899 | 0.814 | 0.793 |
| 65536 | 7.492 | 3.389 | 3.269 | 3.103 | 2.953 | 9.366 | 3.509 | 4.052 | 3.722 | 3.562 |

What the sweep shows:

- **v3 is the fastest prefill version at every size from N = 512 on**, for
  both d. Against v0 it is 8.5x (d = 64) and 10.4x (d = 128) faster at
  N = 4096. The gain of v3 over v1 is larger for d = 128 (1.59x vs 1.19x
  at N = 4096): qk does twice the work per element of S, so the part that
  v3 speeds up is a larger share.
- **Still far from the peak.** The best v3 point is 1880 GFLOP/s (d = 64)
  and 2260 GFLOP/s (d = 128) at N = 2048, about 10-12% of the 19.2
  TFLOP/s FP32 peak. The matrix products are limited by load instructions,
  not by arithmetic (v2 and v3 notes), which is what v4 addresses.
- **GFLOP/s drops after N = 2048 for every version: S leaves the L2.**
  S is 16.8 MB at N = 2048 (fits in the 40 MB L2) and 64 MB at N = 4096
  (does not). The softmax of v3 takes 0.035 ms at N = 2048 and 0.513 ms
  at N = 4096: 14.7x longer for 4x the data, because it now runs at DRAM
  speed (262 GB/s counting one read and one write, 93% of 280 GB/s).
- **softmax becomes a larger share as the products get faster:** 13% of
  the time in v0, 18% in v3 at N = 4096. It is already at the DRAM limit,
  so the only way to remove it is not to write S to memory at all (the
  fused kernel of part D).
- **Decoding (Nq = 1) does not benefit from v2 and v3.** At Nk = 65536,
  d = 64, pv takes 2.82 of v3's 2.95 ms (95%), and the GPU reaches about
  6 GFLOP/s. pv launches d / 32 = 2 blocks, so only 2 of the 48 SMs work;
  each block also computes all 32 query rows of its tile although only
  one is real (one 32-key tile takes about 1.4 us, ~2150 cycles, on one
  SM). For v0 the problem is the softmax instead (5.70 of 7.49 ms), with
  one thread walking the whole row.
- **In decoding v1 is the fastest version up to Nk = 16384** (1.9x faster
  than v3), because its pv threads outside the single query row return
  at once instead of computing a zero tile. At Nk = 65536 v1's pv
  suddenly gets 8.9x slower for 4x the keys; we have not explained this
  yet (step 9, prefill vs decoding).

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

`./memopt info` reports 1560 MHz (`cudaDevAttrClockRate`), but the card
runs above it, so the roofline uses the highest clock measured in the job.

A likely part of the cause: each `./memopt` call is a new process that
starts on an idle GPU, and the old warm-up (3 runs, a few ms at N = 4096)
is shorter than the time the clock needs to boost. Since step 7 the driver
warms up for 300 ms of GPU time before timing; the next runs show whether
this makes the jobs agree. Comparisons are still only made inside one job, and
`plot.py` combines repeated jobs of the same GPU model by taking the best
time per point.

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

After v3 the matrix products still run at 10-12% of the FP32 peak, and the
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

**Resources (TA comment: registers, shared memory and parallelism
compete).** From `nvcc -Xptxas -v` for sm_89; occupancy is the theoretical
one for Ada (64 K registers, 48 warps, 100 KB shared memory per SM) with
256-thread blocks; grid for N = 4096, d = 64:

| Kernel | T | Registers / thread | Shared memory / block | Blocks / SM | Occupancy | Blocks in grid | Loads / FMA |
|---|---|---|---|---|---|---|---|
| qk | 2 (v4a) | 52 | 9.0 KB | 4 | 67% | 16384 | 0.25 |
| qk | 4 (v4b) | 56 | 18.0 KB | 4 | 67% | 4096 | 0.125 |
| qk | 8 (v4c) | 168 | 36.0 KB | 1 | 17% | 1024 | 0.0625 |
| pv | 2 (v4a) | 48 | 12.5 KB | 5 | 83% | 128 | 0.19 |
| pv | 4 (v4b) | 56 | 17.0 KB | 4 | 67% | 64 | 0.125 |
| pv | 8 (v4c) | 75 | 26.0 KB | 3 | 50% | 32 | 0.094 |

The trade-off differs between the two kernels:

- qk produces N^2 outputs, so even with 8 x 8 per thread there are 1024
  blocks (21 per SM). Larger T means fewer loads per FMA, but at T = 8 the
  168 registers leave room for only one block (8 warps) per SM.
- pv produces only N x d outputs (d = 64). With T = 4 there are 64 blocks
  for 48 SMs, with T = 8 only 32, so 16 SMs get no work at all. For pv a
  small T keeps the GPU busy, at the cost of more loads per FMA.

So we expect a large T to win in qk and a small T in pv; the Euler results
decide.

Correctness: all three pass at every size of the sweep and at sizes that
are not multiples of the tiles (N = 1000, 1001, 333; d = 60; Nq = 3, 7);
for d = 62 or Nk % 4 != 0 the stages fall back to v3 as in v3.
