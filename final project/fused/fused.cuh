#ifndef FUSED_CUH
#define FUSED_CUH

#include <cstddef>

// Fused attention O = softmax(Q K^T / sqrt(d)) V, one head, float32,
// row-major. Scores, softmax and the product with V are done in ONE kernel,
// so the Nq x Nk score matrix is never written to global memory.
//
// All pointers are DEVICE pointers and must be 16-byte aligned (cudaMalloc
// pointers are). The functions only launch kernels: no host<->device copies.
//
//   attention_fused_X(Q, K, V, O, N, d)               Q, K, V, O: N x d
//   attention_fused_X_decode(Q, K, V, O, Nq, Nk, d)   Q, O: Nq x d
//                                                     K, V: Nk x d
//
// Versions:
//   f1   simple fusion (fused.cu). One block per query row; the whole row
//        of Nk scores is kept in shared memory: scores, max, exp and sum,
//        then the product with V. Limited by the shared memory of a block:
//        Nk <= fused_f1_max_keys(d).
//   f2   online softmax (fused_online.cu). One block per query row; the
//        keys are scanned once in chunks of 256 with a running max and a
//        running denominator. Only one chunk of scores is in shared memory,
//        so Nk is not limited.
//   f2s  f2 with the keys of a row split over several blocks, the partial
//        results merged by a second small kernel. Same as f2 when Nq is
//        large; meant for decoding (Nq = 1), where f2 has a single block.
//   f3a  tiled fusion (fused_tiled.cu), close to FlashAttention: a block
//   f3b  owns 32 / 64 / 128 query rows (a / b / c) and loops over tiles of
//   f3c  32 keys; the K and V tiles are in shared memory and shared by all
//        rows of the block, float4 loads, several outputs per thread in
//        registers, online softmax with warp shuffles. Needs d = 32, 64, 96
//        or 128.
//
// A version that cannot run a shape (f1: Nk too large, f3: other d or not
// enough shared memory) falls back to f2 instead of failing;
// fused_X_native() tells whether it runs its own kernel.
//
// attention_fused / attention_fused_decode pick the version that was
// fastest on Euler for the shape (see README.md).

typedef void (*FusedFn)(const float* Q, const float* K, const float* V,
                        float* O, int Nq, int Nk, int d);

void attention_fused_f1(const float* Q, const float* K, const float* V,
                        float* O, int N, int d);
void attention_fused_f1_decode(const float* Q, const float* K, const float* V,
                               float* O, int Nq, int Nk, int d);
bool fused_f1_native(int Nq, int Nk, int d);
int fused_f1_max_keys(int d);

void attention_fused_f2(const float* Q, const float* K, const float* V,
                        float* O, int N, int d);
void attention_fused_f2_decode(const float* Q, const float* K, const float* V,
                               float* O, int Nq, int Nk, int d);
bool fused_f2_native(int Nq, int Nk, int d);

void attention_fused_f2s(const float* Q, const float* K, const float* V,
                         float* O, int N, int d);
void attention_fused_f2s_decode(const float* Q, const float* K,
                                const float* V, float* O, int Nq, int Nk,
                                int d);
bool fused_f2s_native(int Nq, int Nk, int d);
// blocks one query row is split into by f2s (1 = same as f2)
int fused_f2s_segments(int Nq, int Nk, int d);

void attention_fused_f3a(const float* Q, const float* K, const float* V,
                         float* O, int N, int d);
void attention_fused_f3a_decode(const float* Q, const float* K,
                                const float* V, float* O, int Nq, int Nk,
                                int d);
bool fused_f3a_native(int Nq, int Nk, int d);

void attention_fused_f3b(const float* Q, const float* K, const float* V,
                         float* O, int N, int d);
void attention_fused_f3b_decode(const float* Q, const float* K,
                                const float* V, float* O, int Nq, int Nk,
                                int d);
bool fused_f3b_native(int Nq, int Nk, int d);

void attention_fused_f3c(const float* Q, const float* K, const float* V,
                         float* O, int N, int d);
void attention_fused_f3c_decode(const float* Q, const float* K,
                                const float* V, float* O, int Nq, int Nk,
                                int d);
bool fused_f3c_native(int Nq, int Nk, int d);

void attention_fused(const float* Q, const float* K, const float* V, float* O,
                     int N, int d);
void attention_fused_decode(const float* Q, const float* K, const float* V,
                            float* O, int Nq, int Nk, int d);

// Bytes of device memory the fused versions have allocated besides the
// caller's Q, K, V and O (only f2s uses any: the partial results).
size_t fused_workspace_bytes();

#endif
