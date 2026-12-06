// f2: fusion with online softmax (Milakov and Gimelshein, 2018). One block
// per query row as in f1, but the keys are scanned ONCE, in chunks of T keys
// (T threads), and the row of scores is never stored. The block keeps a
// running max m, a running denominator l and the running, unnormalized
// output acc[c]. For every chunk:
//   s_j   = dot(Q[i], K[j]) / sqrt(d)        thread t takes key j0 + t
//   m_new = max(m, max_j s_j)                block reduction
//   alpha = exp(m - m_new)                   rescales what was summed so far
//   e_j   = exp(s_j - m_new)                 T floats in shared memory
//   l     = l alpha + sum_j e_j              block reduction
//   acc_c = acc_c alpha + sum_j e_j V[j][c]
// and at the end O[i][c] = acc_c / l. With m = -inf and l = acc = 0 at the
// start the first chunk gives alpha = exp(-inf) = 0. Keys past the end get
// s = -inf, so e = 0.
// Every thread keeps its own copy of m and l (block_reduce gives all
// threads the same bits). The product with V is split as in f1: thread
// t = p d + c sums the keys of the chunk with index p, p + P, ... for
// column c (P = T / d), the P parts are added at the end.
// Shared memory per block: d + 2 T + 32 floats, whatever Nk is.
//
// f2s: the same kernel, but the keys of one row are split over G blocks
// (G segments of the key range). The update above is associative, so each
// block can reduce its own segment to (m_g, l_g, acc_g) and a second, small
// kernel merges them:
//   M = max_g m_g,  w_g = exp(m_g - M),
//   O[i][c] = sum_g w_g acc_g[c] / sum_g w_g l_g
// The partial results (Nq G (d + 2) floats) are the only extra memory. With
// many query rows G is 1 and f2s is f2; in decoding (Nq = 1) f2 runs one
// block on one SM, f2s spreads the keys over all SMs.
#include <algorithm>
#include <cmath>

#include "fused.cuh"
#include "fused_common.cuh"

// f2s aims at this many blocks per SM in total
static const int kSplitBlocksPerSm = 2;

// Block (i, g) = (blockIdx.x, blockIdx.y) reduces the keys
// [g seg, min(Nk, (g + 1) seg)) of query row i. With W == nullptr (one
// segment) it writes O[i]; otherwise its partial result goes to
// W[(i G + g) (d + 2) ...] = m, l, acc[0 .. d).
__global__ void fused_online_kernel(const float* Q, const float* K,
                                    const float* V, float* O, float* W,
                                    int Nk, int d, float scale, int seg,
                                    int G) {
  extern __shared__ float4 smem[];  // float4: 16-byte aligned
  const int T = blockDim.x, t = threadIdx.x;
  const int i = blockIdx.x, g = blockIdx.y;
  float* q = reinterpret_cast<float*>(smem);  // d floats, padded to 4
  float* red = q + ((d + 3) & ~3);            // 32 floats, for block_reduce
  float* part = red + 32;                     // T partial sums, at the end
  float* e = part + T;                        // exp(s - m) of one chunk

  for (int c = t; c < d; c += T) q[c] = Q[(size_t)i * d + c];
  __syncthreads();

  const int P = T / d;  // T >= d
  const bool worker = t < P * d;
  const int p = t / d, c = t - p * d;
  const int jb = g * seg, je = min(Nk, jb + seg);
  float m_run = -INFINITY, l_run = 0.0f, acc = 0.0f;
  for (int j0 = jb; j0 < je; j0 += T) {
    const int j = j0 + t;
    float sc = -INFINITY;
    if (j < je) sc = scale * dot_row(q, K + (size_t)j * d, d);
    const float m_new = fmaxf(m_run, block_reduce<true>(sc, red));
    const float alpha = expf(m_run - m_new);
    const float ej = expf(sc - m_new);
    e[t] = ej;
    l_run = l_run * alpha + block_reduce<false>(ej, red);  // syncs: e is set
    if (worker) {
      const int n = min(T, je - j0);
      float a = 0.0f;
      for (int jj = p; jj < n; jj += P)
        a += e[jj] * V[(size_t)(j0 + jj) * d + c];
      acc = acc * alpha + a;
    }
    m_run = m_new;
    // no sync here: e is next written after the two barriers of the first
    // block_reduce of the next chunk, which no thread passes before all
    // threads have finished reading e above
  }

  if (worker) part[t] = acc;
  __syncthreads();
  if (t < d) {
    float total = 0.0f;
    for (int pp = 0; pp < P; ++pp) total += part[pp * d + t];
    if (W == nullptr) {
      O[(size_t)i * d + t] = total / l_run;
    } else {
      float* w = W + ((size_t)i * G + g) * (d + 2);
      w[2 + t] = total;
      if (t == 0) {
        w[0] = m_run;
        w[1] = l_run;
      }
    }
  }
}

// One block per query row, thread c merges the G partial results of
// column c.
__global__ void fused_merge_kernel(const float* W, float* O, int d, int G) {
  const int i = blockIdx.x, c = threadIdx.x;
  if (c >= d) return;
  const float* w = W + (size_t)i * G * (d + 2);
  float M = -INFINITY;
  for (int g = 0; g < G; ++g) M = fmaxf(M, w[(size_t)g * (d + 2)]);
  float num = 0.0f, den = 0.0f;
  for (int g = 0; g < G; ++g) {
    const float* pg = w + (size_t)g * (d + 2);
    const float a = expf(pg[0] - M);
    num += a * pg[2 + c];
    den += a * pg[1];
  }
  O[(size_t)i * d + c] = num / den;
}

// Device buffer for the partial results of f2s. It only grows, so after
// the first call with a shape there is no cudaMalloc in a timed call.
static float* g_work = nullptr;
static size_t g_work_floats = 0;

static float* workspace(size_t floats) {
  if (floats > g_work_floats) {
    if (g_work != nullptr) CUDA_CHECK(cudaFree(g_work));
    CUDA_CHECK(cudaMalloc(&g_work, floats * sizeof(float)));
    g_work_floats = floats;
  }
  return g_work;
}

size_t fused_workspace_bytes() { return g_work_floats * sizeof(float); }

static void check_d(int d) {
  if (row_block_threads(d) == 0) {
    std::fprintf(stderr, "fused: d = %d is not supported (d <= 1024)\n", d);
    std::exit(1);
  }
}

// Segments per query row and keys per segment (a multiple of T, so only the
// last chunk of a segment can be partial).
static int split(int Nq, int Nk, int d, int* seg) {
  const int T = row_block_threads(d);
  const int chunks = (Nk + T - 1) / T;
  int G = std::min(kSplitBlocksPerSm * sm_count() / Nq, chunks);
  G = std::max(G, 1);
  *seg = ((Nk + G - 1) / G + T - 1) / T * T;
  return (Nk + *seg - 1) / *seg;  // no empty segment
}

static int shared_bytes(int d) {
  return 4 * (((d + 3) & ~3) + 32 + 2 * row_block_threads(d));
}

bool fused_f2_native(int Nq, int Nk, int d) {
  (void)Nq;
  (void)Nk;
  return row_block_threads(d) != 0;
}

bool fused_f2s_native(int Nq, int Nk, int d) {
  return fused_f2_native(Nq, Nk, d);
}

int fused_f2s_segments(int Nq, int Nk, int d) {
  if (row_block_threads(d) == 0) return 1;
  int seg;
  return split(Nq, Nk, d, &seg);
}

void attention_fused_f2_decode(const float* Q, const float* K, const float* V,
                               float* O, int Nq, int Nk, int d) {
  check_d(d);
  fused_online_kernel<<<Nq, row_block_threads(d), shared_bytes(d)>>>(
      Q, K, V, O, nullptr, Nk, d, 1.0f / std::sqrt((float)d), Nk, 1);
}

void attention_fused_f2(const float* Q, const float* K, const float* V,
                        float* O, int N, int d) {
  attention_fused_f2_decode(Q, K, V, O, N, N, d);
}

void attention_fused_f2s_decode(const float* Q, const float* K,
                                const float* V, float* O, int Nq, int Nk,
                                int d) {
  check_d(d);
  int seg;
  const int G = split(Nq, Nk, d, &seg);
  if (G == 1) {
    attention_fused_f2_decode(Q, K, V, O, Nq, Nk, d);
    return;
  }
  float* W = workspace((size_t)Nq * G * (d + 2));
  fused_online_kernel<<<dim3(Nq, G), row_block_threads(d), shared_bytes(d)>>>(
      Q, K, V, O, W, Nk, d, 1.0f / std::sqrt((float)d), seg, G);
  fused_merge_kernel<<<Nq, (d + 31) / 32 * 32>>>(W, O, d, G);
}

void attention_fused_f2s(const float* Q, const float* K, const float* V,
                         float* O, int N, int d) {
  attention_fused_f2s_decode(Q, K, V, O, N, N, d);
}
