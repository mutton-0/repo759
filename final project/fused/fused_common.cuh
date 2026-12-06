#ifndef FUSED_COMMON_CUH
#define FUSED_COMMON_CUH

// Helpers shared by the fused kernels: error check, shared-memory limits,
// the dot product of one query row with one key row, and a block-wide
// max / sum reduction.

#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstdlib>

#include <cuda_runtime.h>

#define CUDA_CHECK(call)                                              \
  do {                                                                \
    cudaError_t err_ = (call);                                        \
    if (err_ != cudaSuccess) {                                        \
      std::fprintf(stderr, "CUDA error %s at %s:%d\n",                \
                   cudaGetErrorString(err_), __FILE__, __LINE__);     \
      std::exit(1);                                                   \
    }                                                                 \
  } while (0)

// Largest shared memory one block may ask for on this GPU after the opt-in
// with cudaFuncSetAttribute (48 KB without it); ./fused info prints both.
inline int max_shared_bytes() {
  static int bytes = 0;
  if (bytes == 0) {
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(cudaDeviceGetAttribute(
        &bytes, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev));
  }
  return bytes;
}

inline int sm_count() {
  static int sms = 0;
  if (sms == 0) {
    int dev;
    CUDA_CHECK(cudaGetDevice(&dev));
    CUDA_CHECK(
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev));
  }
  return sms;
}

// Threads per block of the one-row-per-block kernels (f1, f2): 256, or more
// when d is larger, so that every output column has its own thread.
// Returns 0 if d does not fit in one block.
inline int row_block_threads(int d) {
  if (d <= 256) return 256;
  if (d <= 1024) return (d + 31) / 32 * 32;
  return 0;
}

// dot(q, k) over d floats. q is in shared memory, k is one row of K in
// global memory. With d % 4 == 0 both rows start on a 16-byte boundary and
// are read as float4, with four partial sums.
__device__ __forceinline__ float dot_row(const float* q, const float* k,
                                         int d) {
  if ((d & 3) == 0) {
    float4 a = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    for (int c = 0; c < d; c += 4) {
      const float4 x = *reinterpret_cast<const float4*>(q + c);
      const float4 y = *reinterpret_cast<const float4*>(k + c);
      a.x += x.x * y.x;
      a.y += x.y * y.y;
      a.z += x.z * y.z;
      a.w += x.w * y.w;
    }
    return (a.x + a.y) + (a.z + a.w);
  }
  float acc = 0.0f;
  for (int c = 0; c < d; ++c) acc += q[c] * k[c];
  return acc;
}

// max or sum over the 32 lanes of a warp; every lane gets the result. The
// two lanes of a pair add the same two numbers, so all lanes end with the
// same bits.
template <bool kIsMax>
__device__ __forceinline__ float warp_reduce(float v) {
  for (int o = 16; o > 0; o >>= 1) {
    const float u = __shfl_xor_sync(0xffffffffu, v, o);
    v = kIsMax ? fmaxf(v, u) : v + u;
  }
  return v;
}

// max or sum over the block; every thread gets the result. blockDim.x must
// be a multiple of 32 (at most 1024), buf has 32 floats of shared memory.
// Each warp reduces with shuffles, lane 0 writes the warp result to buf,
// then every warp reduces those values again. Ends with a __syncthreads().
template <bool kIsMax>
__device__ float block_reduce(float v, float* buf) {
  const int lane = threadIdx.x & 31;
  const int warp = threadIdx.x >> 5;
  const int warps = blockDim.x >> 5;
  v = warp_reduce<kIsMax>(v);
  if (lane == 0) buf[warp] = v;
  __syncthreads();
  v = kIsMax ? -INFINITY : 0.0f;
  if (lane < warps) v = buf[lane];
  v = warp_reduce<kIsMax>(v);
  __syncthreads();  // buf is free for the next reduction
  return v;
}

#endif
