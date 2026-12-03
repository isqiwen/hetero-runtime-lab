#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "hrl/core/tensor.hpp"
#include "hrl/core/types.hpp"

namespace hrl {

struct DeviceCapabilities {
  std::string name;
  DeviceType device_type = DeviceType::kCPU;
  double peak_fp32_gflops = 0.0;
  double peak_fp16_gflops = 0.0;
  double hbm_bandwidth_gbps = 0.0;
  size_t sram_size_bytes = 0;
  size_t dma_alignment_bytes = 64;
  int32_t matrix_unit_m = 1;
  int32_t matrix_unit_n = 1;
  int32_t matrix_unit_k = 1;
};

enum class CommandOp : uint8_t {
  kNop = 0,
  kDmaH2D,
  kDmaD2H,
  kDmaSramLoad,
  kDmaSramStore,
  kGemm,
  kRmsNorm,
  kAdd,
  kSiluMul,
  kFenceSignal,
  kFenceWait,
};

[[nodiscard]] std::string_view CommandOpName(CommandOp op) noexcept;

// Represents an explicit hardware/runtime command packet (used for NPU RingBuffer & co-debug dump).
struct CommandPacket {
  uint64_t cmd_id = 0;
  uint32_t stream_id = 0;
  CommandOp op = CommandOp::kNop;
  std::string engine;  // e.g. "DMA", "CUBE", "VECTOR", "HOST"
  int64_t m = 0;
  int64_t n = 0;
  int64_t k = 0;
  size_t bytes_moved = 0;
  double flops = 0.0;
  uint64_t start_cycle = 0;
  uint64_t duration_cycles = 0;
  std::string note;
};

struct ExecutionStats {
  std::string op_name;
  DeviceType device = DeviceType::kCPU;
  double wall_time_us = 0.0;
  uint64_t simulated_cycles = 0;
  uint64_t compute_cycles = 0;
  uint64_t memory_cycles = 0;
  double dma_overlap_ratio = 0.0;
  double flops = 0.0;
  size_t bytes_accessed = 0;
  double achieved_gflops = 0.0;
  double achieved_bw_gbps = 0.0;
  double arithmetic_intensity = 0.0;  // FLOPs / Byte
  std::string bottleneck;             // "Compute-Bound" or "Memory-Bound"
};

class IDevice {
 public:
  virtual ~IDevice() = default;

  [[nodiscard]] virtual DeviceType Type() const noexcept = 0;
  [[nodiscard]] virtual const DeviceCapabilities& Capabilities() const noexcept = 0;

  [[nodiscard]] virtual std::shared_ptr<Buffer> Allocate(
      size_t bytes, size_t alignment = 64, MemorySpace space = MemorySpace::kDeviceHBM) = 0;

  [[nodiscard]] virtual Tensor AllocateTensor(const Shape& shape, DType dtype,
                                              Layout layout = Layout::kRowMajor,
                                              MemorySpace space = MemorySpace::kDeviceHBM);

  virtual Status CopyH2D(void* dst_device, const void* src_host, size_t bytes) = 0;
  virtual Status CopyD2H(void* dst_host, const void* src_device, size_t bytes) = 0;

  // Core v0.1 operator: C[M, N] = A[M, K] * B[K, N] (FP32 row-major).
  virtual Status Gemm(const Tensor& a, const Tensor& b, Tensor& c,
                      ExecutionStats* stats = nullptr) = 0;

  virtual Status Synchronize() = 0;

  // Co-debug interface: inspect submitted hardware commands.
  [[nodiscard]] virtual const std::vector<CommandPacket>& CommandLog() const noexcept = 0;
  virtual void ClearCommandLog() noexcept = 0;
};

// Factory to instantiate available backends.
[[nodiscard]] std::unique_ptr<IDevice> CreateDevice(DeviceType type);
[[nodiscard]] std::vector<DeviceType> AvailableDevices();

}  // namespace hrl
