#ifndef MEMOPT_CUH
#define MEMOPT_CUH

// Attention O = softmax(Q K^T / sqrt(d)) V, one head, float32, row-major.
// All pointers are DEVICE pointers. The functions only launch kernels
// (no host<->device copies); the N x N score matrix lives in a scratch
// buffer that is allocated once and reused. Not thread-safe: calls must
// not run concurrently on different streams (they share that buffer).
//
//   attention_memopt_vX(Q, K, V, O, N, d)              Q, K, V, O: N x d
//   attention_memopt_vX_decode(Q, K, V, O, Nq, Nk, d)
//                                  Q, O: Nq x d; K, V: Nk x d
//
// The _decode entry is the same kernels with a different number of query
// rows, e.g. Nq = 1 for one new token against a KV cache of Nk tokens.
//
// Versions (each one adds one memory optimization on top of the previous).
// Fastest on Euler: v6 for d = 64, v4c for d = 128 and the largest N; v1
// for decoding with Nk <= 16384 (see README.md).
//   v0  naive, three kernels, threadIdx.x walks the row dimension
//   v1  coalesced: threadIdx.x walks the contiguous dimension
//   v2a 32 x 32 shared-memory tiles in qk and pv, no padding
//   v2b same tiles, qk tile rows padded to 33 floats (no bank conflicts)
//   v3  float4 loads/stores; needs d % 4 == 0 (and Nk % 4 == 0 for softmax
//       and pv), otherwise those stages fall back to v2b / v1. Pointers
//       must be 16-byte aligned (cudaMalloc pointers are).
//   v4a v3 + register blocking, 2 x 2 outputs per thread (same limits as v3)
//   v4b                         4 x 4
//   v4c                         8 x 8
//   v4m qk of v4c and pv of v4a (the best stage of each on Euler)
//   v6  v4m + double-buffered shared tiles in pv

void attention_memopt_v0(const float* Q, const float* K, const float* V,
                         float* O, int N, int d);
void attention_memopt_v0_decode(const float* Q, const float* K,
                                const float* V, float* O, int Nq, int Nk,
                                int d);

void attention_memopt_v1(const float* Q, const float* K, const float* V,
                         float* O, int N, int d);
void attention_memopt_v1_decode(const float* Q, const float* K,
                                const float* V, float* O, int Nq, int Nk,
                                int d);

void attention_memopt_v2a(const float* Q, const float* K, const float* V,
                          float* O, int N, int d);
void attention_memopt_v2a_decode(const float* Q, const float* K,
                                 const float* V, float* O, int Nq, int Nk,
                                 int d);
void attention_memopt_v2b(const float* Q, const float* K, const float* V,
                          float* O, int N, int d);
void attention_memopt_v2b_decode(const float* Q, const float* K,
                                 const float* V, float* O, int Nq, int Nk,
                                 int d);

void attention_memopt_v3(const float* Q, const float* K, const float* V,
                         float* O, int N, int d);
void attention_memopt_v3_decode(const float* Q, const float* K,
                                const float* V, float* O, int Nq, int Nk,
                                int d);

void attention_memopt_v4a(const float* Q, const float* K, const float* V,
                          float* O, int N, int d);
void attention_memopt_v4a_decode(const float* Q, const float* K,
                                 const float* V, float* O, int Nq, int Nk,
                                 int d);
void attention_memopt_v4b(const float* Q, const float* K, const float* V,
                          float* O, int N, int d);
void attention_memopt_v4b_decode(const float* Q, const float* K,
                                 const float* V, float* O, int Nq, int Nk,
                                 int d);
void attention_memopt_v4c(const float* Q, const float* K, const float* V,
                          float* O, int N, int d);
void attention_memopt_v4c_decode(const float* Q, const float* K,
                                 const float* V, float* O, int Nq, int Nk,
                                 int d);
void attention_memopt_v4m(const float* Q, const float* K, const float* V,
                          float* O, int N, int d);
void attention_memopt_v4m_decode(const float* Q, const float* K,
                                 const float* V, float* O, int Nq, int Nk,
                                 int d);

void attention_memopt_v6(const float* Q, const float* K, const float* V,
                         float* O, int N, int d);
void attention_memopt_v6_decode(const float* Q, const float* K,
                                const float* V, float* O, int Nq, int Nk,
                                int d);

#endif
