#include <cuda_runtime.h>

#include <algorithm>
#include <iomanip>
#include <ostream>
#include <vector>

namespace {

constexpr int kTile = 32;

// Exp 4a: Global memory coalesced vs strided read
__global__ void CopyCoalescedKernel(const float* __restrict__ in, float* __restrict__ out, int n) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx < n) {
    out[idx] = in[idx] * 1.001f;
  }
}

__global__ void CopyStridedKernel(const float* __restrict__ in, float* __restrict__ out, int n,
                                  int stride) {
  const int tid = blockIdx.x * blockDim.x + threadIdx.x;
  if (tid < n) {
    // Bijective strided permutation so every element is touched once, but adjacent threads
    // in a warp jump by `stride` floats across memory.
    const int num_groups = n / stride;
    const int idx = (tid % num_groups) * stride + (tid / num_groups);
    out[idx] = in[idx] * 1.001f;
  }
}

// Exp 4b: Shared Memory Bank Conflict (32x32 naive vs 32x33 padded transpose)
template <int kPad>
__global__ void TransposeSharedKernel(const float* __restrict__ in, float* __restrict__ out,
                                      int width, int height) {
  __shared__ float tile[kTile][kTile + kPad];

  int x = blockIdx.x * kTile + threadIdx.x;
  int y = blockIdx.y * kTile + threadIdx.y;
  if (x < width && y < height) {
    tile[threadIdx.y][threadIdx.x] = in[y * width + x];
  }
  __syncthreads();

  x = blockIdx.y * kTile + threadIdx.x;
  y = blockIdx.x * kTile + threadIdx.y;
  if (x < height && y < width) {
    // Column read tile[threadIdx.x][threadIdx.y]: 32-way bank conflict when kPad==0,
    // zero bank conflict when kPad==1!
    out[y * height + x] = tile[threadIdx.x][threadIdx.y];
  }
}

template <typename LaunchFn>
float MeasureKernelMs(LaunchFn&& launch, int warmup = 5, int iters = 20) {
  for (int i = 0; i < warmup; ++i) launch();
  cudaDeviceSynchronize();

  cudaEvent_t start = nullptr;
  cudaEvent_t stop = nullptr;
  cudaEventCreate(&start);
  cudaEventCreate(&stop);

  cudaEventRecord(start);
  for (int i = 0; i < iters; ++i) launch();
  cudaEventRecord(stop);
  cudaEventSynchronize(stop);

  float ms = 0.0f;
  cudaEventElapsedTime(&ms, start, stop);
  cudaEventDestroy(start);
  cudaEventDestroy(stop);
  return ms / static_cast<float>(iters);
}

}  // namespace

void RunCudaFoundationBenchmarks(std::ostream& out, std::ostream& csv) {
  int count = 0;
  if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0) {
    out << "[Exp 4-5] No CUDA device detected.\n\n";
    return;
  }

  // ---- 4a) Global Memory Coalescing ----
  constexpr int kN = 16 * 1024 * 1024;  // 64 MB FP32
  constexpr size_t kBytes = static_cast<size_t>(kN) * sizeof(float);
  float* d_in = nullptr;
  float* d_out = nullptr;
  cudaMalloc(&d_in, kBytes);
  cudaMalloc(&d_out, kBytes);
  cudaMemset(d_in, 0, kBytes);

  const int block = 256;
  const int grid = (kN + block - 1) / block;

  const float strided_ms =
      MeasureKernelMs([&] { CopyStridedKernel<<<grid, block>>>(d_in, d_out, kN, 32); });
  const float coalesced_ms =
      MeasureKernelMs([&] { CopyCoalescedKernel<<<grid, block>>>(d_in, d_out, kN); });

  const double total_gb = (2.0 * static_cast<double>(kBytes)) / 1e9;
  const double strided_bw = total_gb / (strided_ms * 1e-3);
  const double coalesced_bw = total_gb / (coalesced_ms * 1e-3);
  const double coal_speedup = strided_ms / std::max(coalesced_ms, 1e-6f);

  out << std::fixed << std::setprecision(2);
  out << "[Exp 4] CUDA Global Memory Coalescing (64MB Read + 64MB Write)\n"
      << "  Strided (stride=32)      : " << strided_ms << " ms (" << strided_bw << " GB/s)\n"
      << "  Coalesced (stride=1)     : " << coalesced_ms << " ms (" << coalesced_bw << " GB/s)\n"
      << "  Speedup                  : " << coal_speedup << "x\n\n";

  csv << "04_gpu,cuda_strided_bw," << strided_bw << ",GB/s,1.00\n";
  csv << "04_gpu,cuda_coalesced_bw," << coalesced_bw << ",GB/s," << coal_speedup << "\n";

  // ---- 4b) Shared Memory Bank Conflict (4096x4096 Transpose) ----
  constexpr int kDim = 4096;
  const dim3 t_block(kTile, kTile);
  const dim3 t_grid(kDim / kTile, kDim / kTile);

  const float conflict_ms = MeasureKernelMs(
      [&] { TransposeSharedKernel<0><<<t_grid, t_block>>>(d_in, d_out, kDim, kDim); });
  const float padded_ms = MeasureKernelMs(
      [&] { TransposeSharedKernel<1><<<t_grid, t_block>>>(d_in, d_out, kDim, kDim); });
  const double bank_speedup = conflict_ms / std::max(padded_ms, 1e-6f);

  out << "[Exp 5] CUDA Shared Memory Bank Conflict (4096x4096 Matrix Transpose)\n"
      << "  tile[32][32] (32-way)    : " << conflict_ms << " ms\n"
      << "  tile[32][33] (+1 Pad)    : " << padded_ms << " ms\n"
      << "  Speedup                  : " << bank_speedup << "x\n\n";

  csv << "04_gpu,cuda_bank_conflict," << conflict_ms << ",ms,1.00\n";
  csv << "04_gpu,cuda_bank_padded," << padded_ms << ",ms," << bank_speedup << "\n";

  cudaFree(d_in);
  cudaFree(d_out);
}
