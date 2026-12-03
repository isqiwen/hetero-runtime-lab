#pragma once

#include <cstdint>
#include <vector>

#include "hrl/hal/device.hpp"

namespace hrl {

class CpuDevice final : public IDevice {
 public:
  CpuDevice();

  [[nodiscard]] DeviceType Type() const noexcept override { return DeviceType::kCPU; }
  [[nodiscard]] const DeviceCapabilities& Capabilities() const noexcept override { return caps_; }

  [[nodiscard]] std::shared_ptr<Buffer> Allocate(
      size_t bytes, size_t alignment = 64,
      MemorySpace space = MemorySpace::kHost) override;

  Status CopyH2D(void* dst_device, const void* src_host, size_t bytes) override;
  Status CopyD2H(void* dst_host, const void* src_device, size_t bytes) override;

  Status Gemm(const Tensor& a, const Tensor& b, Tensor& c,
              ExecutionStats* stats = nullptr) override;

  Status Synchronize() override { return Status::Success(); }

  [[nodiscard]] const std::vector<CommandPacket>& CommandLog() const noexcept override {
    return cmd_log_;
  }
  void ClearCommandLog() noexcept override { cmd_log_.clear(); }

 private:
  DeviceCapabilities caps_;
  std::vector<CommandPacket> cmd_log_;
  uint64_t next_cmd_id_ = 1;
};

}  // namespace hrl
