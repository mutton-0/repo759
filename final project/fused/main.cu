// Driver for the fused versions.
//   ./fused list               print the names of all versions
//   ./fused info               print the GPU and its shared-memory limits
//   ./fused <version> N d [Nq] [--dump DIR] [--reps R]
//                              run one version, Nq query rows (default N)
//                              against N key/value rows
// Same inputs (seed 759, uniform in [-1, 1]), timing rule (300 ms of
// warm-up, minimum of 10 runs, CUDA events, kernels only), check (double
// precision CPU reference, limit 1e-4) and csv line as ../memopt/main.cu
// and ../baseline/bench_b.cu, so the lines can be mixed in one plot. A
// fused kernel has no separate stages, so the three stage columns are "-".
// --dump writes Q, K, V and O as raw float32 files, the format of
// ../baseline/torch_ref.py.
// Exit code: 0 pass, 2 wrong result, 3 the version has no kernel of its own
// for this shape (it would fall back to f2), nothing is timed.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <vector>
#ifdef _WIN32
#include <fcntl.h>
#include <io.h>
#endif

#include "fused.cuh"
#include "fused_common.cuh"

struct Version {
  const char* name;
  FusedFn fn;
  bool (*native)(int Nq, int Nk, int d);
  const char* what;
};

static bool always(int, int, int) { return true; }

static const Version kVersions[] = {
    {"f1", attention_fused_f1_decode, fused_f1_native,
     "simple fusion, score row in shared memory"},
    {"f2", attention_fused_f2_decode, fused_f2_native,
     "online softmax, one pass over the keys"},
    {"f2s", attention_fused_f2s_decode, fused_f2s_native,
     "f2, keys of a row split over several blocks"},
    {"f3a", attention_fused_f3a_decode, fused_f3a_native,
     "tiled fusion, 32 query rows per block"},
    {"f3b", attention_fused_f3b_decode, fused_f3b_native,
     "tiled fusion, 64 query rows per block"},
    {"f3c", attention_fused_f3c_decode, fused_f3c_native,
     "tiled fusion, 128 query rows per block"},
    {"fused", attention_fused_decode, always,
     "f3b, or f2s when there are few query rows"},
};

static const float kWarmupMs = 300.0f;
static const double kTolerance = 1e-4;
static const int kMaxCheckRows = 256;

// O[i, :] for a single query row i, in double precision.
static void reference_row(const std::vector<float>& Q,
                          const std::vector<float>& K,
                          const std::vector<float>& V, int i, int Nk, int d,
                          std::vector<double>& out) {
  std::vector<double> s(Nk);
  const double scale = 1.0 / std::sqrt((double)d);
  double m = -INFINITY;
  for (int j = 0; j < Nk; ++j) {
    double dot = 0.0;
    for (int k = 0; k < d; ++k)
      dot += (double)Q[(size_t)i * d + k] * (double)K[(size_t)j * d + k];
    s[j] = dot * scale;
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

static void print_info() {
  int dev, sms, clock_khz, smem, smem_optin, smem_sm;
  cudaDeviceProp prop;
  CUDA_CHECK(cudaGetDevice(&dev));
  CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&clock_khz, cudaDevAttrClockRate, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(&smem, cudaDevAttrMaxSharedMemoryPerBlock,
                                    dev));
  CUDA_CHECK(cudaDeviceGetAttribute(
      &smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  CUDA_CHECK(cudaDeviceGetAttribute(
      &smem_sm, cudaDevAttrMaxSharedMemoryPerMultiprocessor, dev));
  size_t free_b, total_b;
  CUDA_CHECK(cudaMemGetInfo(&free_b, &total_b));
  std::printf("gpu %s  cc %d.%d  SMs %d  clock %d MHz  memory %.1f GB\n",
              prop.name, prop.major, prop.minor, sms, clock_khz / 1000,
              total_b / 1073741824.0);
  std::printf("shared_bytes  per_block %d  per_block_optin %d  per_sm %d\n",
              smem, smem_optin, smem_sm);
  std::printf("f1_max_keys  d64 %d  d128 %d\n", fused_f1_max_keys(64),
              fused_f1_max_keys(128));
}

static void dump(const std::string& dir, const char* name,
                 const std::vector<float>& v) {
  const std::string path = dir + "/" + name;
  FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    std::exit(1);
  }
  std::fwrite(v.data(), sizeof(float), v.size(), f);
  std::fclose(f);
}

int main(int argc, char** argv) {
#ifdef _WIN32
  // "\n" stays "\n" (not "\r\n"), so the scripts read the same output as on
  // Linux (e.g. the names from `./fused list`)
  _setmode(_fileno(stdout), _O_BINARY);
#endif
  if (argc == 2 && std::strcmp(argv[1], "list") == 0) {
    for (const Version& v : kVersions) std::printf("%s\n", v.name);
    return 0;
  }
  if (argc == 2 && std::strcmp(argv[1], "info") == 0) {
    print_info();
    return 0;
  }
  if (argc < 4) {
    std::printf(
        "usage: %s list | info | <version> N d [Nq] [--dump DIR] [--reps R]\n",
        argv[0]);
    for (const Version& v : kVersions)
      std::printf("  %-6s %s\n", v.name, v.what);
    return 1;
  }
  const Version* ver = nullptr;
  for (const Version& v : kVersions)
    if (std::strcmp(v.name, argv[1]) == 0) ver = &v;
  if (ver == nullptr) {
    std::printf("unknown version %s\n", argv[1]);
    return 1;
  }
  const int Nk = std::atoi(argv[2]);
  const int d = std::atoi(argv[3]);
  int Nq = Nk;
  int repeat = 10;
  std::string dump_dir;
  for (int a = 4; a < argc; ++a) {
    if (std::strcmp(argv[a], "--dump") == 0 && a + 1 < argc)
      dump_dir = argv[++a];
    else if (std::strcmp(argv[a], "--reps") == 0 && a + 1 < argc)
      repeat = std::atoi(argv[++a]);
    else
      Nq = std::atoi(argv[a]);
  }
  if (Nk <= 0 || d <= 0 || Nq <= 0 || repeat <= 0) {
    std::printf("N, d, Nq and R must be positive\n");
    return 1;
  }
  if (!ver->native(Nq, Nk, d)) {
    std::printf("%s has no kernel for Nq %d  Nk %d  d %d (it would fall back "
                "to f2): not timed\n",
                ver->name, Nq, Nk, d);
    return 3;
  }

  // random inputs in [-1, 1], fixed seed so every version sees the same data
  std::vector<float> Q((size_t)Nq * d), K((size_t)Nk * d), V((size_t)Nk * d);
  std::mt19937 gen(759);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (float& x : Q) x = dist(gen);
  for (float& x : K) x = dist(gen);
  for (float& x : V) x = dist(gen);

  size_t free_before, free_after, total_bytes;
  CUDA_CHECK(cudaMemGetInfo(&free_before, &total_bytes));
  float *dQ, *dK, *dV, *dO;
  CUDA_CHECK(cudaMalloc(&dQ, Q.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dK, K.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dV, V.size() * sizeof(float)));
  CUDA_CHECK(cudaMalloc(&dO, Q.size() * sizeof(float)));
  CUDA_CHECK(cudaMemcpy(dQ, Q.data(), Q.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dK, K.data(), K.size() * sizeof(float),
                        cudaMemcpyHostToDevice));
  CUDA_CHECK(cudaMemcpy(dV, V.data(), V.size() * sizeof(float),
                        cudaMemcpyHostToDevice));

  // minimum over `repeat` runs, after kWarmupMs of untimed runs (the first
  // of them also allocates the workspace of f2s)
  cudaEvent_t start, stop;
  CUDA_CHECK(cudaEventCreate(&start));
  CUDA_CHECK(cudaEventCreate(&stop));
  float best = 1e30f, warm_ms = 0.0f;
  for (int r = 0; r < repeat;) {
    CUDA_CHECK(cudaEventRecord(start));
    ver->fn(dQ, dK, dV, dO, Nq, Nk, d);
    CUDA_CHECK(cudaEventRecord(stop));
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaEventSynchronize(stop));
    float ms;
    CUDA_CHECK(cudaEventElapsedTime(&ms, start, stop));
    if (warm_ms < kWarmupMs) {
      warm_ms += ms;
      continue;
    }
    best = std::min(best, ms);
    ++r;
  }
  CUDA_CHECK(cudaMemGetInfo(&free_after, &total_bytes));

  std::vector<float> O(Q.size());
  CUDA_CHECK(cudaMemcpy(O.data(), dO, O.size() * sizeof(float),
                        cudaMemcpyDeviceToHost));
  if (!dump_dir.empty()) {
    dump(dump_dir, "Q.bin", Q);
    dump(dump_dir, "K.bin", K);
    dump(dump_dir, "V.bin", V);
    dump(dump_dir, "O.bin", O);
  }

  // check up to kMaxCheckRows rows spread evenly over [0, Nq), last row
  // included; a full CPU reference for N = 8192 would take too long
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

  // 2*Nq*Nk*d flops for QK^T and 2*Nq*Nk*d for PV; softmax is not counted
  const double gflops = 4.0 * Nq * Nk * d / (best * 1e6);
  // device memory: what the caller holds (Q, K, V, O), what the version
  // allocated on top, and what an unfused version needs on top (one
  // Nq x Nk score matrix; ../PartB keeps two)
  const double mb = 1.0 / 1048576.0;
  const double qkvo_mb = 4.0 * (2.0 * Nq + 2.0 * Nk) * d * mb;
  const double work_mb = fused_workspace_bytes() * mb;
  const double score_mb = 4.0 * Nq * Nk * mb;
  const double used_mb = ((double)free_before - (double)free_after) * mb;

  std::printf("version %s  Nq %d  Nk %d  d %d\n", ver->name, Nq, Nk, d);
  if (std::strcmp(ver->name, "f2s") == 0)
    std::printf("segments_per_row %d\n", fused_f2s_segments(Nq, Nk, d));
  std::printf("time_ms  total %.4f\n", best);
  std::printf("gflops %.1f\n", gflops);
  std::printf("mem_mb  qkvo %.2f  workspace %.2f  device_used %.2f  "
              "score_matrix %.2f\n",
              qkvo_mb, work_mb, used_mb, score_mb);
  std::printf("max_err %.3e (%d rows checked)  %s\n", max_err, rows,
              pass ? "PASS" : "FAIL");
  // machine-readable lines for the scripts
  std::printf("mem,%s,%d,%d,%d,%.2f,%.2f,%.2f,%.2f\n", ver->name, Nq, Nk, d,
              qkvo_mb, work_mb, used_mb, score_mb);
  std::printf("csv,%s,%d,%d,%d,-,-,-,%.4f,%.1f,%.3e,%s\n", ver->name, Nq, Nk,
              d, best, gflops, max_err, pass ? "PASS" : "FAIL");

  CUDA_CHECK(cudaEventDestroy(start));
  CUDA_CHECK(cudaEventDestroy(stop));
  CUDA_CHECK(cudaFree(dQ));
  CUDA_CHECK(cudaFree(dK));
  CUDA_CHECK(cudaFree(dV));
  CUDA_CHECK(cudaFree(dO));
  return pass ? 0 : 2;
}
