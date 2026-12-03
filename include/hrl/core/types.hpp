#pragma once

#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace hrl {

enum class DType : uint8_t {
  kFP32 = 0,
  kFP16,
  kBF16,
  kINT8,
  kINT4,
  kINT32,
};

enum class Layout : uint8_t {
  kRowMajor = 0,
  kColMajor,
  kNCHW,
  kNHWC,
  kFractalNZ,  // Typical NPU tiled/fractal matrix layout (e.g. 16x16 blocks)
};

enum class MemorySpace : uint8_t {
  kHost = 0,
  kDeviceHBM,
  kDeviceSRAM,
};

enum class DeviceType : uint8_t {
  kCPU = 0,
  kCUDA,
  kSimNPU,
};

enum class StatusCode : uint8_t {
  kOk = 0,
  kInvalidArgument,
  kOutOfMemory,
  kUnsupported,
  kBackendError,
  kVerificationFailed,
};

struct Status {
  StatusCode code = StatusCode::kOk;
  std::string message;

  [[nodiscard]] bool Ok() const noexcept { return code == StatusCode::kOk; }

  static Status Success() { return Status{StatusCode::kOk, ""}; }
  static Status Error(StatusCode c, std::string msg) { return Status{c, std::move(msg)}; }
};

using Shape = std::vector<int64_t>;
using Strides = std::vector<int64_t>;

[[nodiscard]] size_t DTypeSizeBits(DType dtype) noexcept;
[[nodiscard]] std::string_view DTypeName(DType dtype) noexcept;
[[nodiscard]] std::string_view LayoutName(Layout layout) noexcept;
[[nodiscard]] std::string_view DeviceTypeName(DeviceType type) noexcept;
[[nodiscard]] std::string_view MemorySpaceName(MemorySpace space) noexcept;

[[nodiscard]] int64_t NumElements(const Shape& shape) noexcept;
[[nodiscard]] size_t CalcTensorBytes(const Shape& shape, DType dtype) noexcept;
[[nodiscard]] Strides ComputeRowMajorStrides(const Shape& shape);
[[nodiscard]] size_t AlignUp(size_t value, size_t alignment) noexcept;

}  // namespace hrl
