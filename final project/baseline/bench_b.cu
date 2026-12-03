// Driver for the part B kernels (../PartB) inside the common comparison.
//   ./bench_b list
//   ./bench_b <b_naive|b_tiled|b_tiled_warp> Nk d [Nq]
// Inputs use the same seed, order and range as bench.cpp and ../memopt/main.cu,
// and the timing follows ../memopt/main.cu (300 ms warm-up, minimum of 10 runs,
// CUDA events, kernels only). The N x N buffers are allocated before timing.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "../PartB/attention_b.cuh"

typedef void (*Fn)(const float*, const float*, const float*, float*, float*,
                   float*, int, int, int);
struct Version {
  const char* name;
  Fn fn;
};
static const Version kVersions[] = {{"b_naive", attention_naive},
                                    {"b_tiled", attention_tiled},
                                    {"b_tiled_warp", attention_tiled_warp}};

static const float kWarmupMs = 300.0f;
static const int kRepeat = 10;
static const double kTolerance = 1e-4;
static const int kMaxCheckRows = 256;

// O[i, :] for one query row, in double precision
static void reference_row(const std::vector<float>& Q,
                          const std::vector<float>& K,
                          const std::vector<float>& V, int i, int Nk, int d,
                          std::vector<double>& out) {
  std::vector<double> s(Nk);
  double m = -INFINITY;
  for (int j = 0; j < Nk; ++j) {
    double dot = 0.0;
    for (int c = 0; c < d; ++c)
      dot += (double)Q[(size_t)i * d + c] * (double)K[(size_t)j * d + c];
    s[j] = dot / std::sqrt((double)d);
    m = std::max(m, s[j]);
  }
  double sum = 0.0;
  for (int j = 0; j < Nk; ++j) {
    s[j] = std::exp(s[j] - m);
    sum += s[j];
  }
  out.assign(d, 0.0);
  for (int j = 0; j < Nk; ++j)
    for (int c = 0; c < d; ++c) out[c] += s[j] * (double)V[(size_t)j * d + c];
  for (int c = 0; c < d; ++c) out[c] /= sum;
}

int main(int argc, char** argv) {
  if (argc == 2 && std::strcmp(argv[1], "list") == 0) {
    for (const Version& v : kVersions) std::printf("%s\n", v.name);
    return 0;
  }
  if (argc < 4) {
    std::printf("usage: %s list | <version> Nk d [Nq]\n", argv[0]);
    return 1;
  }
  const Version* ver = nullptr;
  for (const Version& v : kVersions)
    if (std::strcmp(v.name, argv[1]) == 0) ver = &v;
  if (!ver) {
    std::printf("unknown version %s\n", argv[1]);
    return 1;
  }
  const int Nk = std::atoi(argv[2]);
  const int d = std::atoi(argv[3]);
  const int Nq = argc > 4 ? std::atoi(argv[4]) : Nk;

  std::vector<float> Q((size_t)Nq * d), K((size_t)Nk * d), V((size_t)Nk * d);
  std::mt19937 gen(759);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (float& x : Q) x = dist(gen);
  for (float& x : K) x = dist(gen);
  for (float& x : V) x = dist(gen);

  const size_t q_bytes = Q.size() * sizeof(float);
  const size_t k_bytes = K.size() * sizeof(float);
  const size_t s_bytes = (size_t)Nq * Nk * sizeof(float);
  float *dQ, *dK, *dV, *dO, *dS, *dP;
  CUDA_CHECK(cudaMalloc(&dQ, q_bytes));
  CUDA_CHECK(cudaMalloc(&dK, k_bytes));
  CUDA_CHECK(cudaMalloc(&dV, k_bytes));
  CUDA_CHECK(cudaMalloc(&dO, q_bytes));
  CUDA_CHECK(cudaMalloc(&dS, s_bytes));
  CUDA_CHECK(cudaMalloc(&dP, s_bytes));
  CUDA_CHECK(cudaMemcpy(dQ, Q.data(), q_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dK, K.data(), k_bytes, cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dV, V.data(), k_bytes, cudaMemcpyHostToDevice));

  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  float best = 1e30f, warm = 0.0f;
  for (int r = 0; r < kRepeat;) {
    CUDA_CHECK(cudaEventRecord(start));
    ver->fn(dQ, dK, dV, dO, dS, dP, Nq, Nk, d);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    if (warm < kWarmupMs) {
      warm += ms;
      continue;
    }
    best = std::min(best, ms);
    ++r;
  }

  std::vector<float> O(Q.size());
  CUDA_CHECK(cudaMemcpy(O.data(), dO, q_bytes, cudaMemcpyDeviceToHost));
  const int rows = std::min(Nq, kMaxCheckRows);
  double max_err = 0.0;
  std::vector<double> ref;
  for (int r = 0; r < rows; ++r) {
    const int i = rows == 1 ? 0 : (int)((long long)r * (Nq - 1) / (rows - 1));
    reference_row(Q, K, V, i, Nk, d, ref);
    for (int c = 0; c < d; ++c) {
      const double err = std::fabs(ref[c] - (double)O[(size_t)i * d + c]);
      if (!(err <= max_err)) max_err = err;  // also catches NaN
    }
  }
  const bool pass = max_err < kTolerance;
  const double gflops = 4.0 * Nq * Nk * d / (best * 1e6);
  std::printf("csv,%s,%d,%d,%d,-,-,-,%.4f,%.1f,%.3e,%s\n", ver->name, Nq, Nk, d,
              best, gflops, max_err, pass ? "PASS" : "FAIL");

  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  cudaFree(dQ);
  cudaFree(dK);
  cudaFree(dV);
  cudaFree(dO);
  cudaFree(dS);
  cudaFree(dP);
  return pass ? 0 : 2;
}
