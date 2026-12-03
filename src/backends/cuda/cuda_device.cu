#include "backends/cuda/cuda_device.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <stdexcept>
#include <string>

namespace hrl {

namespace {

constexpr int kTile = 16;

__global__ void TiledGemmFp32Kernel(const float* __restrict__ a, const float* __restrict__ b,
                                    float* __restrict__ c, int m, int n, int k) {
  __shared__ float tile_a[kTile][kTile];
  __shared__ float tile_b[kTile][kTile];

  const int row = blockIdx.y * kTile + threadIdx.y;
  const int col = blockIdx.x * kTile + threadIdx.x;

  float acc = 0.0f;
  const int num_tiles = (k + kTile - 1) / kTile;
  for (int t = 0; t < num_tiles; ++t) {
    const int a_col = t * kTile + threadIdx.x;
    const int b_row = t * kTile + threadIdx.y;
    tile_a[threadIdx.y][threadIdx.x] = (row < m && a_col < k) ? a[row * k + a_col] : 0.0f;
    tile_b[threadIdx.y][threadIdx.x] = (b_row < k && col < n) ? b[b_row * n + col] : 0.0f;
    __syncthreads();

#pragma unroll
    for (int i = 0; i < kTile; ++i) {
      acc += tile_a[threadIdx.y][i] * tile_b[i][threadIdx.x];
    }
    __syncthreads();
  }

  if (row < m && col < n) {
    c[row * n + col] = acc;
  }
}

Status CheckCuda(cudaError_t err, const char* context) {
  if (err == cudaSuccess) {
    return Status::Success();
  }
  return Status::Error(StatusCode::kBackendError,
                       std::string(context) + ": " + cudaGetErrorString(err));
}

}  // namespace

bool CudaDevice::IsAvailable() noexcept {
  int count = 0;
  return (cudaGetDeviceCount(&count) == cudaSuccess) && (count > 0);
}

CudaDevice::CudaDevice(int device_id) : device_id_(device_id) {
  cudaError_t err = cudaSetDevice(device_id_);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaSetDevice failed: ") + cudaGetErrorString(err));
  }

  cudaDeviceProp prop{};
  err = cudaGetDeviceProperties(&prop, device_id_);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaGetDeviceProperties failed: ") +
                             cudaGetErrorString(err));
  }

  caps_.name = prop.name;
  caps_.device_type = DeviceType::kCUDA;
  // Estimate memory bandwidth: memoryClockRate(kHz) * 2(DDR) * busWidth(bits) / 8 / 1e6 -> GB/s
  caps_.hbm_bandwidth_gbps =
      (static_cast<double>(prop.memoryClockRate) * 1e3 * 2.0 *
       (static_cast<double>(prop.memoryBusWidth) / 8.0)) /
      1e9;
  // Rough FP32 peak estimate for modern SM_8x/9x (128 FP32 cores/SM * 2 FLOPs/cycle/core).
  const double sm_clock_ghz = static_cast<double>(prop.clockRate) / 1e6;
  caps_.peak_fp32_gflops = static_cast<double>(prop.multiProcessorCount) * 128.0 * 2.0 * sm_clock_ghz;
  caps_.peak_fp16_gflops = caps_.peak_fp32_gflops * 4.0;
  caps_.sram_size_bytes = prop.sharedMemPerBlock;
  caps_.dma_alignment_bytes = 256;
  caps_.matrix_unit_m = 16;
  caps_.matrix_unit_n = 16;
  caps_.matrix_unit_k = 16;
}

std::shared_ptr<Buffer> CudaDevice::Allocate(size_t bytes, size_t alignment, MemorySpace /*space*/) {
  void* ptr = nullptr;
  const size_t alloc_bytes = std::max<size_t>(bytes, 1U);
  cudaError_t err = cudaMalloc(&ptr, alloc_bytes);
  if (err != cudaSuccess) {
    throw std::runtime_error(std::string("cudaMalloc failed: ") + cudaGetErrorString(err));
  }
  return std::make_shared<Buffer>(ptr, bytes, std::max<size_t>(alignment, 256U),
                                  DeviceType::kCUDA, MemorySpace::kDeviceHBM,
                                  [](void* p) { cudaFree(p); });
}

Status CudaDevice::CopyH2D(void* dst_device, const void* src_host, size_t bytes) {
  return CheckCuda(cudaMemcpy(dst_device, src_host, bytes, cudaMemcpyHostToDevice),
                   "CudaDevice::CopyH2D");
}

Status CudaDevice::CopyD2H(void* dst_host, const void* src_device, size_t bytes) {
  return CheckCuda(cudaMemcpy(dst_host, src_device, bytes, cudaMemcpyDeviceToHost),
                   "CudaDevice::CopyD2H");
}

Status CudaDevice::Gemm(const Tensor& a, const Tensor& b, Tensor& c, ExecutionStats* stats) {
  if (a.Rank() != 2 || b.Rank() != 2 || c.Rank() != 2) {
    return Status::Error(StatusCode::kInvalidArgument, "CudaDevice::Gemm expects 2D tensors");
  }
  if (a.GetDType() != DType::kFP32 || b.GetDType() != DType::kFP32 ||
      c.GetDType() != DType::kFP32) {
    return Status::Error(StatusCode::kUnsupported, "CudaDevice::Gemm v0.1 only supports FP32");
  }
  const int m = static_cast<int>(a.Dim(0));
  const int k = static_cast<int>(a.Dim(1));
  const int n = static_cast<int>(b.Dim(1));
  if (static_cast<int>(b.Dim(0)) != k || static_cast<int>(c.Dim(0)) != m ||
      static_cast<int>(c.Dim(1)) != n) {
    return Status::Error(StatusCode::kInvalidArgument, "CudaDevice::Gemm shape mismatch");
  }

  cudaEvent_t start_evt = nullptr;
  cudaEvent_t stop_evt = nullptr;
  cudaEventCreate(&start_evt);
  cudaEventCreate(&stop_evt);

  const dim3 block(kTile, kTile);
  const dim3 grid(static_cast<unsigned int>((n + kTile - 1) / kTile),
                  static_cast<unsigned int>((m + kTile - 1) / kTile));

  cudaEventRecord(start_evt);
  TiledGemmFp32Kernel<<<grid, block>>>(a.Data<float>(), b.Data<float>(), c.Data<float>(), m, n, k);
  cudaEventRecord(stop_evt);

  cudaError_t launch_err = cudaGetLastError();
  cudaError_t sync_err = cudaEventSynchronize(stop_evt);
  float elapsed_ms = 0.0f;
  cudaEventElapsedTime(&elapsed_ms, start_evt, stop_evt);
  cudaEventDestroy(start_evt);
  cudaEventDestroy(stop_evt);

  if (launch_err != cudaSuccess) {
    return CheckCuda(launch_err, "TiledGemmFp32Kernel launch");
  }
  if (sync_err != cudaSuccess) {
    return CheckCuda(sync_err, "TiledGemmFp32Kernel sync");
  }

  const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
  const size_t bytes = a.NBytes() + b.NBytes() + c.NBytes();

  CommandPacket pkt;
  pkt.cmd_id = next_cmd_id_++;
  pkt.op = CommandOp::kGemm;
  pkt.engine = "CUDA_SM";
  pkt.m = m;
  pkt.n = n;
  pkt.k = k;
  pkt.bytes_moved = bytes;
  pkt.flops = flops;
  pkt.note = "16x16 Shared-Memory Tiled GEMM";
  cmd_log_.push_back(pkt);

  if (stats != nullptr) {
    const double wall_us = static_cast<double>(elapsed_ms) * 1e3;
    const double wall_s = std::max(static_cast<double>(elapsed_ms) * 1e-3, 1e-12);
    stats->op_name = "GEMM";
    stats->device = DeviceType::kCUDA;
    stats->wall_time_us = wall_us;
    stats->flops = flops;
    stats->bytes_accessed = bytes;
    stats->achieved_gflops = (flops / wall_s) / 1e9;
    stats->achieved_bw_gbps = (static_cast<double>(bytes) / wall_s) / 1e9;
    stats->arithmetic_intensity = flops / static_cast<double>(std::max<size_t>(bytes, 1));
    const double ridge = caps_.peak_fp32_gflops / std::max(caps_.hbm_bandwidth_gbps, 1e-6);
    stats->bottleneck =
        (stats->arithmetic_intensity >= ridge) ? "Compute-Bound" : "Memory-Bound";
  }

  return Status::Success();
}

Status CudaDevice::Synchronize() {
  return CheckCuda(cudaDeviceSynchronize(), "CudaDevice::Synchronize");
}

}  // namespace hrl
