#include "hrl/core/types.hpp"

#include <numeric>

namespace hrl {

size_t DTypeSizeBits(DType dtype) noexcept {
  switch (dtype) {
    case DType::kFP32:
    case DType::kINT32:
      return 32;
    case DType::kFP16:
    case DType::kBF16:
      return 16;
    case DType::kINT8:
      return 8;
    case DType::kINT4:
      return 4;
  }
  return 0;
}

std::string_view DTypeName(DType dtype) noexcept {
  switch (dtype) {
    case DType::kFP32:
      return "fp32";
    case DType::kFP16:
      return "fp16";
    case DType::kBF16:
      return "bf16";
    case DType::kINT8:
      return "int8";
    case DType::kINT4:
      return "int4";
    case DType::kINT32:
      return "int32";
  }
  return "unknown";
}

std::string_view LayoutName(Layout layout) noexcept {
  switch (layout) {
    case Layout::kRowMajor:
      return "RowMajor";
    case Layout::kColMajor:
      return "ColMajor";
    case Layout::kNCHW:
      return "NCHW";
    case Layout::kNHWC:
      return "NHWC";
    case Layout::kFractalNZ:
      return "FractalNZ";
  }
  return "unknown";
}

std::string_view DeviceTypeName(DeviceType type) noexcept {
  switch (type) {
    case DeviceType::kCPU:
      return "CPU";
    case DeviceType::kCUDA:
      return "CUDA";
    case DeviceType::kSimNPU:
      return "SimNPU";
  }
  return "unknown";
}

std::string_view MemorySpaceName(MemorySpace space) noexcept {
  switch (space) {
    case MemorySpace::kHost:
      return "Host";
    case MemorySpace::kDeviceHBM:
      return "DeviceHBM";
    case MemorySpace::kDeviceSRAM:
      return "DeviceSRAM";
  }
  return "unknown";
}

int64_t NumElements(const Shape& shape) noexcept {
  if (shape.empty()) {
    return 0;
  }
  int64_t total = 1;
  for (int64_t dim : shape) {
    if (dim <= 0) {
      return 0;
    }
    total *= dim;
  }
  return total;
}

size_t CalcTensorBytes(const Shape& shape, DType dtype) noexcept {
  const int64_t elems = NumElements(shape);
  if (elems <= 0) {
    return 0;
  }
  const size_t bits = static_cast<size_t>(elems) * DTypeSizeBits(dtype);
  return (bits + 7U) / 8U;
}

Strides ComputeRowMajorStrides(const Shape& shape) {
  Strides strides(shape.size(), 1);
  for (size_t i = shape.size(); i > 1; --i) {
    strides[i - 2] = strides[i - 1] * shape[i - 1];
  }
  return strides;
}

size_t AlignUp(size_t value, size_t alignment) noexcept {
  if (alignment <= 1) {
    return value;
  }
  return ((value + alignment - 1U) / alignment) * alignment;
}

}  // namespace hrl
