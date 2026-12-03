#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include "hrl/hal/device.hpp"

namespace hrl {

struct SimNpuConfig {
  std::string name = "SimNPU-v1 (16T FP32 / 512GB/s HBM / 2MB SRAM)";
  double clock_ghz = 1.0;
  double peak_fp32_gflops = 16384.0;   // 16 TFLOPS FP32
  double peak_fp16_gflops = 65536.0;   // 64 TFLOPS FP16
  double hbm_bandwidth_gbps = 512.0;   // 512 GB/s off-chip HBM
  size_t sram_size_bytes = 2U * 1024U * 1024U;  // 2 MB on-chip scratchpad SRAM
  size_t dma_alignment_bytes = 256;    // 256B DMA burst alignment
  int32_t cube_m = 16;
  int32_t cube_n = 16;
  int32_t cube_k = 16;
  bool enable_double_buffer = true;
};

// Virtual NPU functional + analytical cycle-approximate simulator.
// Models: Host <-> HBM DMA, HBM <-> SRAM tiling, Cube/DMA double-buffered pipeline,
// and an explicit CommandPacket ring-buffer log for co-debug & Perfetto tracing.
class SimNpuDevice final : public IDevice {
 public:
  explicit SimNpuDevice(SimNpuConfig config = {});

  [[nodiscard]] DeviceType Type() const noexcept override { return DeviceType::kSimNPU; }
  [[nodiscard]] const DeviceCapabilities& Capabilities() const noexcept override { return caps_; }
  [[nodiscard]] const SimNpuConfig& Config() const noexcept { return config_; }

  [[nodiscard]] std::shared_ptr<Buffer> Allocate(
      size_t bytes, size_t alignment = 256,
      MemorySpace space = MemorySpace::kDeviceHBM) override;

  Status CopyH2D(void* dst_device, const void* src_host, size_t bytes) override;
  Status CopyD2H(void* dst_host, const void* src_device, size_t bytes) override;

  Status Gemm(const Tensor& a, const Tensor& b, Tensor& c,
              ExecutionStats* stats = nullptr) override;

  Status Synchronize() override;

  [[nodiscard]] const std::vector<CommandPacket>& CommandLog() const noexcept override {
    return cmd_log_;
  }
  void ClearCommandLog() noexcept override {
    cmd_log_.clear();
    sim_cursor_cycle_ = 0;
  }

 private:
  [[nodiscard]] uint64_t BytesToDmaCycles(size_t bytes) const noexcept;
  [[nodiscard]] uint64_t FlopsToCubeCycles(double flops) const noexcept;

  SimNpuConfig config_;
  DeviceCapabilities caps_;
  std::vector<CommandPacket> cmd_log_;
  uint64_t next_cmd_id_ = 1;
  uint64_t sim_cursor_cycle_ = 0;
};

}  // namespace hrl
