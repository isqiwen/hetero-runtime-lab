#include "backends/cpu/cpu_device.hpp"

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>

namespace hrl {

namespace {

void* AlignedMalloc(size_t bytes, size_t alignment) {
  const size_t safe_align = std::max<size_t>(alignment, alignof(void*));
  const size_t safe_bytes = std::max<size_t>(AlignUp(bytes, safe_align), safe_align);
  void* ptr = nullptr;
  if (posix_memalign(&ptr, safe_align, safe_bytes) != 0) {
    return nullptr;
  }
  return ptr;
}

}  // namespace

CpuDevice::CpuDevice() {
  caps_.name = "Host CPU (Reference Golden)";
  caps_.device_type = DeviceType::kCPU;
  caps_.peak_fp32_gflops = 800.0;   // Rough desktop AVX2 multi-core reference ceiling
  caps_.peak_fp16_gflops = 1600.0;
  caps_.hbm_bandwidth_gbps = 80.0;  // Typical dual-channel DDR5 host memory bandwidth
  caps_.sram_size_bytes = 2U * 1024U * 1024U;
  caps_.dma_alignment_bytes = 64;
  caps_.matrix_unit_m = 1;
  caps_.matrix_unit_n = 8;  // AVX2 FP32 vector width
  caps_.matrix_unit_k = 1;
}

std::shared_ptr<Buffer> CpuDevice::Allocate(size_t bytes, size_t alignment, MemorySpace /*space*/) {
  void* ptr = AlignedMalloc(bytes, alignment);
  if (!ptr) {
    throw std::bad_alloc();
  }
  return std::make_shared<Buffer>(ptr, bytes, alignment, DeviceType::kCPU, MemorySpace::kHost,
                                  [](void* p) { std::free(p); });
}

Status CpuDevice::CopyH2D(void* dst_device, const void* src_host, size_t bytes) {
  if (!dst_device || !src_host) {
    return Status::Error(StatusCode::kInvalidArgument, "CpuDevice::CopyH2D null pointer");
  }
  std::memcpy(dst_device, src_host, bytes);
  return Status::Success();
}

Status CpuDevice::CopyD2H(void* dst_host, const void* src_device, size_t bytes) {
  if (!dst_host || !src_device) {
    return Status::Error(StatusCode::kInvalidArgument, "CpuDevice::CopyD2H null pointer");
  }
  std::memcpy(dst_host, src_device, bytes);
  return Status::Success();
}

Status CpuDevice::Gemm(const Tensor& a, const Tensor& b, Tensor& c, ExecutionStats* stats) {
  if (a.Rank() != 2 || b.Rank() != 2 || c.Rank() != 2) {
    return Status::Error(StatusCode::kInvalidArgument, "CpuDevice::Gemm expects 2D tensors");
  }
  if (a.GetDType() != DType::kFP32 || b.GetDType() != DType::kFP32 ||
      c.GetDType() != DType::kFP32) {
    return Status::Error(StatusCode::kUnsupported, "CpuDevice::Gemm v0.1 only supports FP32");
  }
  const int64_t m = a.Dim(0);
  const int64_t k = a.Dim(1);
  const int64_t b_k = b.Dim(0);
  const int64_t n = b.Dim(1);
  if (k != b_k || c.Dim(0) != m || c.Dim(1) != n) {
    return Status::Error(StatusCode::kInvalidArgument, "CpuDevice::Gemm shape mismatch");
  }

  const float* a_ptr = a.Data<float>();
  const float* b_ptr = b.Data<float>();
  float* c_ptr = c.Data<float>();

  const auto t0 = std::chrono::steady_clock::now();

  std::fill_n(c_ptr, static_cast<size_t>(m * n), 0.0f);

  // Cache-friendly i-k-j loop order so B[k, j] and C[i, j] stream sequentially.
#ifdef HRL_HAS_OPENMP
#pragma omp parallel for schedule(static)
#endif
  for (int64_t i = 0; i < m; ++i) {
    float* c_row = c_ptr + i * n;
    const float* a_row = a_ptr + i * k;
    for (int64_t p = 0; p < k; ++p) {
      const float a_val = a_row[p];
      const float* b_row = b_ptr + p * n;
      for (int64_t j = 0; j < n; ++j) {
        c_row[j] += a_val * b_row[j];
      }
    }
  }

  const auto t1 = std::chrono::steady_clock::now();
  const double wall_us =
      std::chrono::duration_cast<std::chrono::duration<double, std::micro>>(t1 - t0).count();
  const double flops = 2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
  const size_t bytes = a.NBytes() + b.NBytes() + c.NBytes();

  CommandPacket pkt;
  pkt.cmd_id = next_cmd_id_++;
  pkt.op = CommandOp::kGemm;
  pkt.engine = "HOST_CPU";
  pkt.m = m;
  pkt.n = n;
  pkt.k = k;
  pkt.bytes_moved = bytes;
  pkt.flops = flops;
  pkt.note = "Reference i-k-j FP32 GEMM";
  cmd_log_.push_back(pkt);

  if (stats != nullptr) {
    stats->op_name = "GEMM";
    stats->device = DeviceType::kCPU;
    stats->wall_time_us = wall_us;
    stats->flops = flops;
    stats->bytes_accessed = bytes;
    const double wall_s = std::max(wall_us * 1e-6, 1e-12);
    stats->achieved_gflops = (flops / wall_s) / 1e9;
    stats->achieved_bw_gbps = (static_cast<double>(bytes) / wall_s) / 1e9;
    stats->arithmetic_intensity = flops / static_cast<double>(std::max<size_t>(bytes, 1));
    const double ridge = caps_.peak_fp32_gflops / std::max(caps_.hbm_bandwidth_gbps, 1e-6);
    stats->bottleneck =
        (stats->arithmetic_intensity >= ridge) ? "Compute-Bound" : "Memory-Bound";
  }

  return Status::Success();
}

}  // namespace hrl
