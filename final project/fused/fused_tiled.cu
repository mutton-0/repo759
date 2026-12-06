// f3: tiled fusion, close to FlashAttention (Dao et al., 2022). f1 and f2
// give every query row its own block, so every block reads all of K and V
// again. Here one block of 256 threads owns R = 32 TR query rows and loops
// over tiles of BK = 32 keys. For every tile:
//   1. load:   the K and V tiles (32 x d each) go from global to shared
//              memory once and are used by all R rows of the block
//   2. scores: the R x 32 scores S = Q K^T / sqrt(d) of the tile, in
//              registers (TR x 4 per thread)
//   3. online softmax, per row (as in f2): m_new = max(m, row max of the
//              tile), alpha = exp(m - m_new), p = exp(s - m_new),
//              l = l alpha + sum p. The R x 32 tile of p goes to shared
//              memory; that tile is all that ever exists of the Nq x Nk
//              score matrix.
//   4. output: acc = acc alpha + P V for the R x d outputs, in registers
//              (TR x d / 8 per thread)
// and after the last tile O = acc / l.
//
// Thread layout, the same in steps 2 to 4. In a warp, lane = 8 rg + x:
//   rows: 4 TR w + rg + 4 m   (w = warp, m < TR)       -> TR rows
//   keys: x + 8 n             (n < 4)                  -> 4 keys of a tile
//   cols: 4 x + 32 g .. + 3   (g < d / 32)             -> d / 8 columns
// so the 8 lanes with the same rg hold the 32 scores of their TR rows, and
// the row max and row sum of step 3 are three __shfl_xor_sync steps (1, 2,
// 4) inside that group of 8 lanes. The same threads own the same rows in
// step 4, so m, l and alpha never leave the registers. All 8 lanes of a
// group get the same bits from the shuffles, so their copies of m and l
// stay equal.
//
// Memory access (the patterns of ../memopt v3 and v4):
//   - float4 loads from global and from shared memory
//   - the Q and K tiles have rows of d + 4 floats and the P tile rows of 40
//     floats, so the float4 the 8 lanes x read from 8 consecutive K rows
//     start in banks 0, 4, ..., 28, and the 4 Q or P rows a warp reads start
//     in different banks too: no bank conflicts. V is read along its rows
//     (columns 4 x), which has no conflict without padding.
//   - register blocking: per 4 steps of the inner dimension a thread loads
//     TR + 4 float4 for 16 TR multiply-adds in step 2, and TR + d / 8 float4
//     for 2 TR d multiply-adds in step 4
//
// Shared memory per block (floats): R (d + 4) + 32 (d + 4) + 32 d + 40 R,
// e.g. 43.5 KB for d = 64 with R = 64 (f3b), 75.5 KB for d = 128. More than
// 48 KB needs the opt-in with cudaFuncSetAttribute.
// f3a / f3b / f3c are TR = 1 / 2 / 4, i.e. 32 / 64 / 128 rows per block:
// more reuse of each shared load, but fewer and larger blocks.
// Needs d = 32, 64, 96 or 128 (d is a template parameter, so the register
// arrays have a fixed size); other d falls back to f2.
// Rows past Nq and keys past Nk are loaded as zeros; such keys get
// s = -inf, so p = 0.
#include <cmath>

#include "fused.cuh"
#include "fused_common.cuh"

static const int kThreads = 256;
static const int kBK = 32;  // keys per tile

template <int D, int TR>
__global__ void fused_tiled_kernel(const float* Q, const float* K,
                                   const float* V, float* O, int Nq, int Nk,
                                   float scale) {
  constexpr int R = 32 * TR;   // query rows per block
  constexpr int TK = kBK / 8;  // keys of a tile per thread
  constexpr int G = D / 32;    // float4 of output columns per thread
  constexpr int LQ = D + 4;    // row length of the Q and K tiles
  constexpr int LP = kBK + 8;  // row length of the P tile
  constexpr int D4 = D / 4;
  extern __shared__ float4 smem[];  // float4: 16-byte aligned
  float* Qs = reinterpret_cast<float*>(smem);  // R x LQ
  float* Ks = Qs + R * LQ;                     // kBK x LQ
  float* Vs = Ks + kBK * LQ;                   // kBK x D
  float* Ps = Vs + kBK * D;                    // R x LP

  const int tid = threadIdx.x, lane = tid & 31;
  const int rg = lane >> 3, x = lane & 7;
  const int rbase = 4 * TR * (tid >> 5) + rg;  // rows rbase + 4 m of the tile
  const int i0 = blockIdx.x * R;
  const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  // the Q tile is loaded once
  for (int f = tid; f < R * D4; f += kThreads) {
    const int r = f / D4, c = 4 * (f % D4);
    float4 q = zero;
    if (i0 + r < Nq)
      q = *reinterpret_cast<const float4*>(&Q[(size_t)(i0 + r) * D + c]);
    *reinterpret_cast<float4*>(&Qs[r * LQ + c]) = q;
  }

  float m_run[TR], l_run[TR];
  float4 acc[TR][G];
#pragma unroll
  for (int m = 0; m < TR; ++m) {
    m_run[m] = -INFINITY;
    l_run[m] = 0.0f;
#pragma unroll
    for (int g = 0; g < G; ++g) acc[m][g] = zero;
  }

  for (int j0 = 0; j0 < Nk; j0 += kBK) {
    // 1. K and V tiles -> shared memory
    for (int f = tid; f < kBK * D4; f += kThreads) {
      const int r = f / D4, c = 4 * (f % D4);
      float4 k = zero, v = zero;
      if (j0 + r < Nk) {
        k = *reinterpret_cast<const float4*>(&K[(size_t)(j0 + r) * D + c]);
        v = *reinterpret_cast<const float4*>(&V[(size_t)(j0 + r) * D + c]);
      }
      *reinterpret_cast<float4*>(&Ks[r * LQ + c]) = k;
      *reinterpret_cast<float4*>(&Vs[r * D + c]) = v;
    }
    __syncthreads();  // in the first pass also for the Q tile

    // 2. scores of rows rbase + 4 m and keys x + 8 n
    float s[TR][TK];
#pragma unroll
    for (int m = 0; m < TR; ++m) {
#pragma unroll
      for (int n = 0; n < TK; ++n) s[m][n] = 0.0f;
    }
    for (int kk = 0; kk < D; kk += 4) {
      float4 a[TR], b[TK];
#pragma unroll
      for (int m = 0; m < TR; ++m)
        a[m] = *reinterpret_cast<const float4*>(&Qs[(rbase + 4 * m) * LQ + kk]);
#pragma unroll
      for (int n = 0; n < TK; ++n)
        b[n] = *reinterpret_cast<const float4*>(&Ks[(x + 8 * n) * LQ + kk]);
#pragma unroll
      for (int m = 0; m < TR; ++m) {
#pragma unroll
        for (int n = 0; n < TK; ++n) {
          s[m][n] += a[m].x * b[n].x;
          s[m][n] += a[m].y * b[n].y;
          s[m][n] += a[m].z * b[n].z;
          s[m][n] += a[m].w * b[n].w;
        }
      }
    }

    // 3. online softmax of every row; the 8 lanes of a group reduce with
    //    shuffles, and the tile of p goes to shared memory
    float alpha[TR];
#pragma unroll
    for (int m = 0; m < TR; ++m) {
      float mx = -INFINITY;
#pragma unroll
      for (int n = 0; n < TK; ++n) {
        s[m][n] = j0 + x + 8 * n < Nk ? s[m][n] * scale : -INFINITY;
        mx = fmaxf(mx, s[m][n]);
      }
#pragma unroll
      for (int o = 1; o < 8; o *= 2)
        mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, o));
      mx = fmaxf(mx, m_run[m]);
      alpha[m] = expf(m_run[m] - mx);
      m_run[m] = mx;
      float sum = 0.0f;
#pragma unroll
      for (int n = 0; n < TK; ++n) {
        const float p = expf(s[m][n] - mx);
        Ps[(rbase + 4 * m) * LP + x + 8 * n] = p;
        sum += p;
      }
#pragma unroll
      for (int o = 1; o < 8; o *= 2)
        sum += __shfl_xor_sync(0xffffffffu, sum, o);
      l_run[m] = l_run[m] * alpha[m] + sum;
    }
    __syncthreads();

    // 4. acc = acc alpha + P V, columns 4 x + 32 g .. + 3
#pragma unroll
    for (int m = 0; m < TR; ++m) {
#pragma unroll
      for (int g = 0; g < G; ++g) {
        acc[m][g].x *= alpha[m];
        acc[m][g].y *= alpha[m];
        acc[m][g].z *= alpha[m];
        acc[m][g].w *= alpha[m];
      }
    }
    for (int jj = 0; jj < kBK; jj += 4) {
      float4 pr[TR];
#pragma unroll
      for (int m = 0; m < TR; ++m)
        pr[m] = *reinterpret_cast<const float4*>(&Ps[(rbase + 4 * m) * LP + jj]);
#pragma unroll
      for (int e = 0; e < 4; ++e) {
#pragma unroll
        for (int g = 0; g < G; ++g) {
          const float4 v = *reinterpret_cast<const float4*>(
              &Vs[(jj + e) * D + 4 * x + 32 * g]);
#pragma unroll
          for (int m = 0; m < TR; ++m) {
            const float pe[4] = {pr[m].x, pr[m].y, pr[m].z, pr[m].w};
            acc[m][g].x += pe[e] * v.x;
            acc[m][g].y += pe[e] * v.y;
            acc[m][g].z += pe[e] * v.z;
            acc[m][g].w += pe[e] * v.w;
          }
        }
      }
    }
    __syncthreads();  // the next tile overwrites Ks, Vs and Ps
  }

#pragma unroll
  for (int m = 0; m < TR; ++m) {
    const int i = i0 + rbase + 4 * m;
    if (i < Nq) {
      const float inv = 1.0f / l_run[m];
#pragma unroll
      for (int g = 0; g < G; ++g) {
        float4 o = acc[m][g];
        o.x *= inv;
        o.y *= inv;
        o.z *= inv;
        o.w *= inv;
        *reinterpret_cast<float4*>(&O[(size_t)i * D + 4 * x + 32 * g]) = o;
      }
    }
  }
}

static int shared_bytes(int d, int tr) {
  const int R = 32 * tr;
  return 4 * (R * (d + 4) + kBK * (d + 4) + kBK * d + R * (kBK + 8));
}

static bool native(int d, int tr) {
  return (d == 32 || d == 64 || d == 96 || d == 128) &&
         shared_bytes(d, tr) <= max_shared_bytes();
}

template <int D, int TR>
static void launch(const float* Q, const float* K, const float* V, float* O,
                   int Nq, int Nk) {
  const int bytes = shared_bytes(D, TR);
  static bool allowed = false;  // more than 48 KB needs this opt-in
  if (!allowed) {
    CUDA_CHECK(cudaFuncSetAttribute(
        fused_tiled_kernel<D, TR>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        bytes));
    allowed = true;
  }
  const int R = 32 * TR;
  fused_tiled_kernel<D, TR><<<(Nq + R - 1) / R, kThreads, bytes>>>(
      Q, K, V, O, Nq, Nk, 1.0f / std::sqrt((float)D));
}

template <int TR>
static void run(const float* Q, const float* K, const float* V, float* O,
                int Nq, int Nk, int d) {
  if (!native(d, TR)) {
    attention_fused_f2_decode(Q, K, V, O, Nq, Nk, d);
    return;
  }
  switch (d) {
    case 32: launch<32, TR>(Q, K, V, O, Nq, Nk); break;
    case 64: launch<64, TR>(Q, K, V, O, Nq, Nk); break;
    case 96: launch<96, TR>(Q, K, V, O, Nq, Nk); break;
    default: launch<128, TR>(Q, K, V, O, Nq, Nk); break;
  }
}

bool fused_f3a_native(int Nq, int Nk, int d) {
  (void)Nq;
  (void)Nk;
  return native(d, 1);
}

bool fused_f3b_native(int Nq, int Nk, int d) {
  (void)Nq;
  (void)Nk;
  return native(d, 2);
}

bool fused_f3c_native(int Nq, int Nk, int d) {
  (void)Nq;
  (void)Nk;
  return native(d, 4);
}

void attention_fused_f3a_decode(const float* Q, const float* K,
                                const float* V, float* O, int Nq, int Nk,
                                int d) {
  run<1>(Q, K, V, O, Nq, Nk, d);
}

void attention_fused_f3a(const float* Q, const float* K, const float* V,
                         float* O, int N, int d) {
  run<1>(Q, K, V, O, N, N, d);
}

void attention_fused_f3b_decode(const float* Q, const float* K,
                                const float* V, float* O, int Nq, int Nk,
                                int d) {
  run<2>(Q, K, V, O, Nq, Nk, d);
}

void attention_fused_f3b(const float* Q, const float* K, const float* V,
                         float* O, int N, int d) {
  run<2>(Q, K, V, O, N, N, d);
}

void attention_fused_f3c_decode(const float* Q, const float* K,
                                const float* V, float* O, int Nq, int Nk,
                                int d) {
  run<4>(Q, K, V, O, Nq, Nk, d);
}

void attention_fused_f3c(const float* Q, const float* K, const float* V,
                         float* O, int N, int d) {
  run<4>(Q, K, V, O, N, N, d);
}

// The version to use when the caller does not care which: the tiled kernel
// when there are enough query rows to fill its blocks, otherwise (decoding)
// the split online-softmax kernel. See README.md for the measurements.
void attention_fused_decode(const float* Q, const float* K, const float* V,
                            float* O, int Nq, int Nk, int d) {
  if (Nq >= 64 && native(d, 2))
    run<2>(Q, K, V, O, Nq, Nk, d);
  else
    attention_fused_f2s_decode(Q, K, V, O, Nq, Nk, d);
}

void attention_fused(const float* Q, const float* K, const float* V, float* O,
                     int N, int d) {
  attention_fused_decode(Q, K, V, O, N, N, d);
}
