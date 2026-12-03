#include "hrl/hal/device.hpp"

#include <stdexcept>

#include "backends/cpu/cpu_device.hpp"
#include "backends/sim_npu/sim_npu_device.hpp"

#ifdef HRL_HAS_CUDA
#include "backends/cuda/cuda_device.hpp"
#endif

namespace hrl {

std::string_view CommandOpName(CommandOp op) noexcept {
  switch (op) {
    case CommandOp::kNop:
      return "NOP";
    case CommandOp::kDmaH2D:
      return "DMA_H2D";
    case CommandOp::kDmaD2H:
      return "DMA_D2H";
    case CommandOp::kDmaSramLoad:
      return "DMA_SRAM_LOAD";
    case CommandOp::kDmaSramStore:
      return "DMA_SRAM_STORE";
    case CommandOp::kGemm:
      return "GEMM";
    case CommandOp::kRmsNorm:
      return "RMS_NORM";
    case CommandOp::kAdd:
      return "ADD";
    case CommandOp::kSiluMul:
      return "SILU_MUL";
    case CommandOp::kFenceSignal:
      return "FENCE_SIGNAL";
    case CommandOp::kFenceWait:
      return "FENCE_WAIT";
  }
  return "UNKNOWN";
}

Tensor IDevice::AllocateTensor(const Shape& shape, DType dtype, Layout layout, MemorySpace space) {
  const size_t bytes = CalcTensorBytes(shape, dtype);
  const size_t align = Capabilities().dma_alignment_bytes;
  auto buf = Allocate(bytes, align, space);
  return Tensor(std::move(buf), shape, dtype, layout, 0);
}

std::unique_ptr<IDevice> CreateDevice(DeviceType type) {
  switch (type) {
    case DeviceType::kCPU:
      return std::make_unique<CpuDevice>();
    case DeviceType::kSimNPU:
      return std::make_unique<SimNpuDevice>();
    case DeviceType::kCUDA:
#ifdef HRL_HAS_CUDA
      return std::make_unique<CudaDevice>();
#else
      throw std::runtime_error(
          "CUDA backend is not enabled in this build (configure with -DHRL_ENABLE_CUDA=ON)");
#endif
  }
  throw std::invalid_argument("Unknown DeviceType");
}

std::vector<DeviceType> AvailableDevices() {
  std::vector<DeviceType> devices = {DeviceType::kCPU, DeviceType::kSimNPU};
#ifdef HRL_HAS_CUDA
  if (CudaDevice::IsAvailable()) {
    devices.push_back(DeviceType::kCUDA);
  }
#endif
  return devices;
}

}  // namespace hrl
