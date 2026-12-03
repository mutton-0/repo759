// v4: v3 with register blocking. A block of 16 x 16 threads computes a
// (16 T) x (16 T) tile of S (qk) or a (16 T) x 64 tile of O (pv), so every
// thread keeps several outputs in registers and every value it reads from
// shared memory is used T times (v3: once).
//   qk: thread (tx, ty) owns rows ty + 16 m and columns tx + 16 n of the S
//       tile (m, n < T). Rows 16 apart, not T consecutive rows, so that the
//       float4 reads of Ks[tx + 16 n][kk] by 8 neighboring threads still
//       start in banks 0, 4, ..., 28 (36-float rows, as in v3).
//   pv: thread owns rows ty + 16 m and the 4 consecutive columns 4 tx ..
//       4 tx + 3, so it reads Vs and writes O with float4.
// Load instructions per multiply-add in the inner loops (v3: 1/2 in qk):
//   qk: 2 T float4 loads for 4 T^2 FMAs -> 1 / (2 T)
//   pv: T + 4 float4 loads for 16 T FMAs
// v4a / v4b / v4c are T = 2 / 4 / 8: more reuse per thread, but more
// registers per thread and fewer blocks. v4m mixes the best T of each
// kernel on Euler (qk T = 8, pv T = 2) and is the base of v6. The loops
// over the register arrays must be fully unrolled, otherwise the arrays go
// to local memory.
// softmax is v3's. Needs d % 4 == 0 and Nk % 4 == 0 like v3, else falls back.
#include <cmath>

#include "common.cuh"
#include "memopt.cuh"

extern const AttentionStages kV3;

static const int kBK = 32;  // inner-dimension tile
static const int kPad = 4;
static const int kVN = 64;  // columns of the O tile in pv

template <int T>
__global__ void qk_v4(const float* Q, const float* K, float* S, int Nq, int Nk,
                      int d, float scale) {
  constexpr int B = 16 * T;
  __shared__ __align__(16) float Qs[B][kBK + kPad];
  __shared__ __align__(16) float Ks[B][kBK + kPad];
  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
  const int i0 = blockIdx.y * B, j0 = blockIdx.x * B;
  float acc[T][T] = {};
  for (int k0 = 0; k0 < d; k0 += kBK) {
    for (int f = tid; f < B * kBK / 4; f += 256) {
      const int r = f / 8, c = (f % 8) * 4;
      float4 q = make_float4(0.0f, 0.0f, 0.0f, 0.0f), k = q;
      if (i0 + r < Nq && k0 + c < d)
        q = *reinterpret_cast<const float4*>(&Q[(i0 + r) * d + k0 + c]);
      if (j0 + r < Nk && k0 + c < d)
        k = *reinterpret_cast<const float4*>(&K[(j0 + r) * d + k0 + c]);
      *reinterpret_cast<float4*>(&Qs[r][c]) = q;
      *reinterpret_cast<float4*>(&Ks[r][c]) = k;
    }
    __syncthreads();
    for (int kk = 0; kk < kBK; kk += 4) {
      float4 a[T], b[T];
#pragma unroll
      for (int m = 0; m < T; ++m)
        a[m] = *reinterpret_cast<const float4*>(&Qs[ty + 16 * m][kk]);
#pragma unroll
      for (int n = 0; n < T; ++n)
        b[n] = *reinterpret_cast<const float4*>(&Ks[tx + 16 * n][kk]);
#pragma unroll
      for (int m = 0; m < T; ++m) {
#pragma unroll
        for (int n = 0; n < T; ++n) {
          acc[m][n] += a[m].x * b[n].x;
          acc[m][n] += a[m].y * b[n].y;
          acc[m][n] += a[m].z * b[n].z;
          acc[m][n] += a[m].w * b[n].w;
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int m = 0; m < T; ++m) {
#pragma unroll
    for (int n = 0; n < T; ++n) {
      const int i = i0 + ty + 16 * m, j = j0 + tx + 16 * n;
      if (i < Nq && j < Nk) S[(size_t)i * Nk + j] = acc[m][n] * scale;
    }
  }
}

template <int T>
__global__ void pv_v4(const float* S, const float* V, float* O, int Nq, int Nk,
                      int d) {
  constexpr int B = 16 * T;
  __shared__ __align__(16) float Ps[B][kBK + kPad];
  __shared__ __align__(16) float Vs[kBK][kVN];
  const int tx = threadIdx.x, ty = threadIdx.y, tid = ty * 16 + tx;
  const int i0 = blockIdx.y * B, c0 = blockIdx.x * kVN;
  float4 acc[T];
#pragma unroll
  for (int m = 0; m < T; ++m) acc[m] = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
  for (int j0 = 0; j0 < Nk; j0 += kBK) {
    for (int f = tid; f < B * kBK / 4; f += 256) {
      const int r = f / 8, c = (f % 8) * 4;
      float4 p = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (i0 + r < Nq && j0 + c < Nk)
        p = *reinterpret_cast<const float4*>(
            &S[(size_t)(i0 + r) * Nk + j0 + c]);
      *reinterpret_cast<float4*>(&Ps[r][c]) = p;
    }
    for (int f = tid; f < kBK * kVN / 4; f += 256) {
      const int r = f / 16, c = (f % 16) * 4;
      float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
      if (j0 + r < Nk && c0 + c < d)
        v = *reinterpret_cast<const float4*>(&V[(j0 + r) * d + c0 + c]);
      *reinterpret_cast<float4*>(&Vs[r][c]) = v;
    }
    __syncthreads();
    for (int jj = 0; jj < kBK; jj += 4) {
      float4 a[T], b[4];
#pragma unroll
      for (int m = 0; m < T; ++m)
        a[m] = *reinterpret_cast<const float4*>(&Ps[ty + 16 * m][jj]);
#pragma unroll
      for (int e = 0; e < 4; ++e)
        b[e] = *reinterpret_cast<const float4*>(&Vs[jj + e][4 * tx]);
#pragma unroll
      for (int m = 0; m < T; ++m) {
        const float p[4] = {a[m].x, a[m].y, a[m].z, a[m].w};
#pragma unroll
        for (int e = 0; e < 4; ++e) {
          acc[m].x += p[e] * b[e].x;
          acc[m].y += p[e] * b[e].y;
          acc[m].z += p[e] * b[e].z;
          acc[m].w += p[e] * b[e].w;
        }
      }
    }
    __syncthreads();
  }
#pragma unroll
  for (int m = 0; m < T; ++m) {
    const int i = i0 + ty + 16 * m, c = c0 + 4 * tx;
    if (i < Nq && c < d) *reinterpret_cast<float4*>(&O[i * d + c]) = acc[m];
  }
}

template <int T>
static void qk(const float* Q, const float* K, float* S, int Nq, int Nk,
               int d) {
  if (d % 4 != 0) {
    kV3.qk(Q, K, S, Nq, Nk, d);
    return;
  }
  const int b = 16 * T;
  const dim3 grid((Nk + b - 1) / b, (Nq + b - 1) / b);
  qk_v4<T><<<grid, dim3(16, 16)>>>(Q, K, S, Nq, Nk, d,
                                   1.0f / std::sqrt((float)d));
}

static void softmax(float* S, int Nq, int Nk) { kV3.softmax(S, Nq, Nk); }

template <int T>
static void pv(const float* S, const float* V, float* O, int Nq, int Nk,
               int d) {
  if (d % 4 != 0 || Nk % 4 != 0) {
    kV3.pv(S, V, O, Nq, Nk, d);
    return;
  }
  const int b = 16 * T;
  const dim3 grid((d + kVN - 1) / kVN, (Nq + b - 1) / b);
  pv_v4<T><<<grid, dim3(16, 16)>>>(S, V, O, Nq, Nk, d);
}

extern const AttentionStages kV4a = {qk<2>, softmax, pv<2>};
extern const AttentionStages kV4b = {qk<4>, softmax, pv<4>};
extern const AttentionStages kV4c = {qk<8>, softmax, pv<8>};
extern const AttentionStages kV4m = {qk<8>, softmax, pv<2>};

void attention_memopt_v4a(const float* Q, const float* K, const float* V,
                          float* O, int N, int d) {
  run_attention(kV4a, Q, K, V, O, N, N, d);
}

void attention_memopt_v4a_decode(const float* Q, const float* K,
                                 const float* V, float* O, int Nq, int Nk,
                                 int d) {
  run_attention(kV4a, Q, K, V, O, Nq, Nk, d);
}

void attention_memopt_v4b(const float* Q, const float* K, const float* V,
                          float* O, int N, int d) {
  run_attention(kV4b, Q, K, V, O, N, N, d);
}

void attention_memopt_v4b_decode(const float* Q, const float* K,
                                 const float* V, float* O, int Nq, int Nk,
                                 int d) {
  run_attention(kV4b, Q, K, V, O, Nq, Nk, d);
}

void attention_memopt_v4c(const float* Q, const float* K, const float* V,
                          float* O, int N, int d) {
  run_attention(kV4c, Q, K, V, O, N, N, d);
}

void attention_memopt_v4c_decode(const float* Q, const float* K,
                                 const float* V, float* O, int Nq, int Nk,
                                 int d) {
  run_attention(kV4c, Q, K, V, O, Nq, Nk, d);
}

void attention_memopt_v4m(const float* Q, const float* K, const float* V,
                          float* O, int N, int d) {
  run_attention(kV4m, Q, K, V, O, N, N, d);
}

void attention_memopt_v4m_decode(const float* Q, const float* K,
                                 const float* V, float* O, int Nq, int Nk,
                                 int d) {
  run_attention(kV4m, Q, K, V, O, Nq, Nk, d);
}
