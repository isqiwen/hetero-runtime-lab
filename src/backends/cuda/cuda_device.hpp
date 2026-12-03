#pragma once

#include <cstdint>
#include <vector>

#include "hrl/hal/device.hpp"

namespace hrl {

class CudaDevice final : public IDevice {
 public:
  explicit CudaDevice(int device_id = 0);

  [[nodiscard]] static bool IsAvailable() noexcept;

  [[nodiscard]] DeviceType Type() const noexcept override { return DeviceType::kCUDA; }
  [[nodiscard]] const DeviceCapabilities& Capabilities() const noexcept override { return caps_; }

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
  void ClearCommandLog() noexcept override { cmd_log_.clear(); }

 private:
  int device_id_ = 0;
  DeviceCapabilities caps_;
  std::vector<CommandPacket> cmd_log_;
  uint64_t next_cmd_id_ = 1;
};

}  // namespace hrl
