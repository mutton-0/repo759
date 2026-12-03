// CPU attention with loop reordering and cache blocking.
//
// attention_cpu.cpp walks one key at a time and sums over c for each score.
// A float reduction like that is not vectorized at -O3. Here:
//   * K is transposed once (d x Nk), so the innermost loop of Q K^T runs over
//     keys and the compiler can vectorize it (loop reordering);
//   * BQ query rows are handled together and the keys are visited in tiles of
//     BK, so a tile of K (and later of V) is loaded once and reused by BQ rows
//     while it is still in cache (cache blocking).
// With fewer than BQ query rows (decoding) both functions call attention_serial.
#include <algorithm>
#include <cmath>
#include <vector>

#include "attention_cpu.h"

static const int BQ = 4;    // query rows per block
static const int BK = 256;  // keys per tile

static std::vector<float> transpose(const float* K, int Nk, int d) {
  std::vector<float> Kt((size_t)Nk * d);
  for (int j = 0; j < Nk; ++j)
    for (int c = 0; c < d; ++c) Kt[(size_t)c * Nk + j] = K[(size_t)j * d + c];
  return Kt;
}

// query rows [i0, i0 + nq), nq <= BQ; s holds BQ * Nk floats
static void attention_block(const float* Q, const float* Kt, const float* V,
                            float* O, float* s, int i0, int nq, int Nk, int d) {
  const float scale = 1.0f / std::sqrt((float)d);

  // scores
  std::fill(s, s + (size_t)nq * Nk, 0.0f);
  for (int j0 = 0; j0 < Nk; j0 += BK) {
    const int j1 = std::min(j0 + BK, Nk);
    for (int r = 0; r < nq; ++r) {
      const float* q = Q + (size_t)(i0 + r) * d;
      float* __restrict__ sr = s + (size_t)r * Nk;
      for (int c = 0; c < d; ++c) {
        const float qc = q[c] * scale;
        const float* __restrict__ k = Kt + (size_t)c * Nk;
        for (int j = j0; j < j1; ++j) sr[j] += qc * k[j];
      }
    }
  }

  // softmax weights (not yet divided by the row sum)
  float sum[BQ];
  for (int r = 0; r < nq; ++r) {
    float* sr = s + (size_t)r * Nk;
    const float m = *std::max_element(sr, sr + Nk);
    float total = 0.0f;
    for (int j = 0; j < Nk; ++j) {
      sr[j] = std::exp(sr[j] - m);
      total += sr[j];
    }
    sum[r] = total;
  }

  // weighted sum of V
  float* out = O + (size_t)i0 * d;
  std::fill(out, out + (size_t)nq * d, 0.0f);
  for (int j0 = 0; j0 < Nk; j0 += BK) {
    const int j1 = std::min(j0 + BK, Nk);
    for (int r = 0; r < nq; ++r) {
      float* __restrict__ o = out + (size_t)r * d;
      const float* sr = s + (size_t)r * Nk;
      for (int j = j0; j < j1; ++j) {
        const float p = sr[j];
        const float* __restrict__ v = V + (size_t)j * d;
        for (int c = 0; c < d; ++c) o[c] += p * v[c];
      }
    }
  }
  for (int r = 0; r < nq; ++r) {
    const float inv = 1.0f / sum[r];
    for (int c = 0; c < d; ++c) out[(size_t)r * d + c] *= inv;
  }
}

void attention_blocked(const float* Q, const float* K, const float* V, float* O,
                       int Nq, int Nk, int d) {
  if (Nq < BQ) {  // e.g. decoding: transposing K would not pay off
    attention_serial(Q, K, V, O, Nq, Nk, d);
    return;
  }
  const std::vector<float> Kt = transpose(K, Nk, d);
  std::vector<float> s((size_t)BQ * Nk);
  for (int i = 0; i < Nq; i += BQ)
    attention_block(Q, Kt.data(), V, O, s.data(), i, std::min(BQ, Nq - i), Nk, d);
}

void attention_blocked_omp(const float* Q, const float* K, const float* V,
                           float* O, int Nq, int Nk, int d) {
  if (Nq < BQ) {  // e.g. decoding: transposing K would not pay off
    attention_serial(Q, K, V, O, Nq, Nk, d);
    return;
  }
  const std::vector<float> Kt = transpose(K, Nk, d);
#pragma omp parallel
  {
    std::vector<float> s((size_t)BQ * Nk);
#pragma omp for schedule(static)
    for (int i = 0; i < Nq; i += BQ)
      attention_block(Q, Kt.data(), V, O, s.data(), i, std::min(BQ, Nq - i), Nk, d);
  }
}
