// v6: v4m (qk with 8 x 8 outputs per thread, pv with 2 x 4) plus double
// buffering in pv. In v4 every tile step of pv is
//   load tile from global -> shared, sync, compute, sync
// so while the tile loads, the block waits; with few warps per SM (pv has
// only N x d outputs, achieved occupancy about 20%) nothing hides that
// latency. v6 keeps two shared buffers: while the block computes on tile t
// from one buffer, the global loads of tile t + 1 are already in flight
// into registers, and they are stored to the other buffer after the
// compute. One __syncthreads() per tile instead of two.
// qk is not double buffered: its loop over d has only d / 32 = 2 (d = 64)
// or 4 steps, so there is little to overlap, and two buffers of the 8 x 8
// tiles would need more than the 48 KB of static shared memory.
// Same limits as v3 / v4 (d % 4 == 0, Nk % 4 == 0), else falls back to v3.
#include "common.cuh"
#include "memopt.cuh"

extern const AttentionStages kV3;
extern const AttentionStages kV4m;

static const int kBK = 32;
static const int kPad = 4;
static const int kVN = 64;
static const int kT = 2;          // pv rows per thread, as in v4m
static const int kB = 16 * kT;    // rows of the O tile
static const int kPLoads = kB * kBK / 4 / 256;   // float4 of P per thread
static const int kVLoads = kBK * kVN / 4 / 256;  // float4 of V per thread

// tile (j0..j0+31) of P and V from global memory into registers
__device__ void load_tile(const float* S, const float* V, int Nq, int Nk,
                          int d, int i0, int j0, int c0, int tid,
                          float4* p, float4* v) {
  const float4 zero = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (int l = 0; l < kPLoads; ++l) {
    const int f = tid + 256 * l, r = f / 8, c = (f % 8) * 4;
    p[l] = (i0 + r < Nq && j0 + c < Nk)
               ? *reinterpret_cast<const float4*>(
                     &S[(size_t)(i0 + r) * Nk + j0 + c])
               : zero;
  }
#pragma unroll
  for (int l = 0; l < kVLoads; ++l) {
    const int f = tid + 256 * l, r = f / 16, c = (f % 16) * 4;
    v[l] = (j0 + r < Nk && c0 + c < d)
               ? *reinterpret_cast<const float4*>(&V[(j0 + r) * d + c0 + c])
               : zero;
  }
}

__global__ void pv_v6(const float* S, const float* V, float* O, int Nq, int Nk,
                      int d) {
  __shared__ __align__(16) float Ps[2][kB][kBK + kPad];
  __shared__ __align__(16) float Vs[2][kBK][kVN];
  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
  const int i0 = blockIdx.y * kB, c0 = blockIdx.x * kVN;
  float4 p[kPLoads], v[kVLoads], acc[kT];
#pragma unroll
  for (int m = 0; m < kT; ++m) acc[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);

  // registers -> shared buffer b
  auto store = [&](int b) {
#pragma unroll
    for (int l = 0; l < kPLoads; ++l) {
      const int f = tid + 256 * l;
      *reinterpret_cast<float4*>(&Ps[b][f / 8][(f % 8) * 4]) = p[l];
    }
#pragma unroll
    for (int l = 0; l < kVLoads; ++l) {
      const int f = tid + 256 * l;
      *reinterpret_cast<float4*>(&Vs[b][f / 16][(f % 16) * 4]) = v[l];
    }
  };

  load_tile(S, V, Nq, Nk, d, i0, 0, c0, tid, p, v);
  store(0);
  __syncthreads();
  for (int j0 = 0, b = 0; j0 < Nk; j0 += kBK, b ^= 1) {
    const bool more = j0 + kBK < Nk;
    // issue the loads of the next tile; they complete during the compute
    if (more) load_tile(S, V, Nq, Nk, d, i0, j0 + kBK, c0, tid, p, v);
    for (int jj = 0; jj < kBK; jj += 4) {
      float4 a[kT], w[4];
#pragma unroll
      for (int m = 0; m < kT; ++m)
        a[m] = *reinterpret_cast<const float4*>(&Ps[b][ty + 16 * m][jj]);
#pragma unroll
      for (int e = 0; e < 4; ++e)
        w[e] = *reinterpret_cast<const float4*>(&Vs[b][jj + e][4 * tx]);
#pragma unroll
      for (int m = 0; m < kT; ++m) {
        const float q[4] = {a[m].x, a[m].y, a[m].z, a[m].w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          acc[m].x += q[e] * w[e].x;
          acc[m].y += q[e] * w[e].y;
          acc[m].z += q[e] * w[e].z;
          acc[m].w += q[e] * w[e].w;
        }
      }
    }
    // buffer b ^ 1 was last read in the previous step, before its sync
    if (more) store(b ^ 1);
    __syncthreads();
  }
#pragma unroll
  for (int m = 0; m < kT; ++m) {
    const int i = i0 + ty + 16 * m, c = c0 + 4 * tx;
    if (i < Nq && c < d) *reinterpret_cast<float4*>(&O[i * d + c]) = acc[m];
  }
}

static void qk(const float* Q, const float* K, float* S, int Nq, int Nk,
               int d) {
  kV4m.qk(Q, K, S, Nq, Nk, d);
}

static void softmax(float* S, int Nq, int Nk) { kV3.softmax(S, Nq, Nk); }

static void pv(const float* S, const float* V, float* O, int Nq, int Nk,
               int d) {
  if (d % 4 != 0 || Nk % 4 != 0) {
    kV3.pv(S, V, O, Nq, Nk, d);
    return;
  }
  const dim3 grid((d + kVN - 1) / kVN, (Nq + kB - 1) / kB);
  pv_v6<<<grid, dim3(16, 16)>>>(S, V, O, Nq, Nk, d);
}

extern const AttentionStages kV6 = {qk, softmax, pv};

void attention_memopt_v6(const float* Q, const float* K, const float* V,
                         float* O, int N, int d) {
  run_attention(kV6, Q, K, V, O, N, N, d);
}

void attention_memopt_v6_decode(const float* Q, const float* K,
                                const float* V, float* O, int Nq, int Nk,
                                int d) {
  run_attention(kV6, Q, K, V, O, Nq, Nk, d);
}
