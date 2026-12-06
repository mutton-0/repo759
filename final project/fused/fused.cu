// f1: simple fusion. One block per query row i, and the whole row of Nk
// scores stays in shared memory, so nothing of size Nq x Nk is ever written
// to global memory. Inside the block the three stages of the unfused
// versions follow each other:
//   1. scores:  s[j] = dot(Q[i], K[j]) / sqrt(d), thread t takes the keys
//               j = t, t + T, ... (T threads), and keeps its local max
//   2. softmax: block max, then s[j] = exp(s[j] - max) and the block sum
//   3. product: O[i][c] = sum_j s[j] V[j][c] / sum. There are only d
//               outputs for T threads, so the keys are dealt to P = T / d
//               parts: thread t = p d + c sums the keys j = p, p + P, ...
//               for column c, and the P partial sums are added at the end.
//               A warp reads V[j][c .. c + 31]: coalesced.
// Shared memory per block: Nk + d + T + 32 floats. That is the limit of
// this version: the row has to fit in what one block can get (more than
// 48 KB needs the opt-in with cudaFuncSetAttribute; the limit after that is
// read from the device, see fused_f1_max_keys). f2 removes the limit.
// Larger Nk falls back to f2.
// K and V are read again by every block (no reuse between query rows); f3
// fixes that with tiles.
#include <cmath>

#include "fused.cuh"
#include "fused_common.cuh"

__global__ void fused_row_kernel(const float* Q, const float* K,
                                 const float* V, float* O, int Nk, int d,
                                 float scale) {
  extern __shared__ float4 smem[];  // float4: 16-byte aligned
  const int T = blockDim.x, t = threadIdx.x, i = blockIdx.x;
  float* q = reinterpret_cast<float*>(smem);  // d floats, padded to 4
  float* red = q + ((d + 3) & ~3);            // 32 floats, for block_reduce
  float* part = red + 32;                     // T partial sums of stage 3
  float* s = part + T;                        // Nk scores

  for (int c = t; c < d; c += T) q[c] = Q[(size_t)i * d + c];
  __syncthreads();

  // 1. scores of this row
  float m = -INFINITY;
  for (int j = t; j < Nk; j += T) {
    const float v = scale * dot_row(q, K + (size_t)j * d, d);
    s[j] = v;
    m = fmaxf(m, v);
  }
  m = block_reduce<true>(m, red);

  // 2. exp and sum
  float sum = 0.0f;
  for (int j = t; j < Nk; j += T) {
    const float e = expf(s[j] - m);
    s[j] = e;
    sum += e;
  }
  sum = block_reduce<false>(sum, red);  // its last sync also completes s

  // 3. product with V
  const int P = T / d;  // T >= d
  if (t < P * d) {
    const int p = t / d, c = t - p * d;
    float acc = 0.0f;
    for (int j = p; j < Nk; j += P) acc += s[j] * V[(size_t)j * d + c];
    part[t] = acc;
  }
  __syncthreads();
  if (t < d) {
    float total = 0.0f;
    for (int p = 0; p < P; ++p) total += part[p * d + t];
    O[(size_t)i * d + t] = total / sum;
  }
}

static int shared_floats(int Nk, int d) {
  return ((d + 3) & ~3) + 32 + row_block_threads(d) + ((Nk + 3) & ~3);
}

int fused_f1_max_keys(int d) {
  if (row_block_threads(d) == 0) return 0;
  const int n = max_shared_bytes() / 4 - shared_floats(0, d);
  return n > 0 ? n & ~3 : 0;
}

bool fused_f1_native(int Nq, int Nk, int d) {
  (void)Nq;
  return Nk <= fused_f1_max_keys(d);
}

void attention_fused_f1_decode(const float* Q, const float* K, const float* V,
                               float* O, int Nq, int Nk, int d) {
  if (!fused_f1_native(Nq, Nk, d)) {
    attention_fused_f2_decode(Q, K, V, O, Nq, Nk, d);
    return;
  }
  const int bytes = 4 * shared_floats(Nk, d);
  static int allowed = 0;  // more than 48 KB needs this opt-in
  if (bytes > allowed) {
    CUDA_CHECK(cudaFuncSetAttribute(
        fused_row_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes));
    allowed = bytes;
  }
  fused_row_kernel<<<Nq, row_block_threads(d), bytes>>>(
      Q, K, V, O, Nk, d, 1.0f / std::sqrt((float)d));
}

void attention_fused_f1(const float* Q, const float* K, const float* V,
                        float* O, int N, int d) {
  attention_fused_f1_decode(Q, K, V, O, N, N, d);
}
