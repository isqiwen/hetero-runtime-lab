#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

#include "hrl/core/types.hpp"

namespace hrl {

class Buffer {
 public:
  using Deleter = std::function<void(void*)>;

  Buffer(void* ptr, size_t size_bytes, size_t alignment, DeviceType device, MemorySpace space,
         Deleter deleter);
  ~Buffer();

  Buffer(const Buffer&) = delete;
  Buffer& operator=(const Buffer&) = delete;
  Buffer(Buffer&& other) noexcept;
  Buffer& operator=(Buffer&& other) noexcept;

  [[nodiscard]] void* Data() noexcept { return ptr_; }
  [[nodiscard]] const void* Data() const noexcept { return ptr_; }
  [[nodiscard]] size_t SizeBytes() const noexcept { return size_bytes_; }
  [[nodiscard]] size_t Alignment() const noexcept { return alignment_; }
  [[nodiscard]] DeviceType Device() const noexcept { return device_; }
  [[nodiscard]] MemorySpace Space() const noexcept { return space_; }

 private:
  void Reset() noexcept;

  void* ptr_ = nullptr;
  size_t size_bytes_ = 0;
  size_t alignment_ = 64;
  DeviceType device_ = DeviceType::kCPU;
  MemorySpace space_ = MemorySpace::kHost;
  Deleter deleter_;
};

class Tensor {
 public:
  Tensor() = default;
  Tensor(std::shared_ptr<Buffer> buffer, Shape shape, DType dtype,
         Layout layout = Layout::kRowMajor, size_t byte_offset = 0);

  [[nodiscard]] bool IsValid() const noexcept { return buffer_ != nullptr; }
  [[nodiscard]] const Shape& GetShape() const noexcept { return shape_; }
  [[nodiscard]] const Strides& GetStrides() const noexcept { return strides_; }
  [[nodiscard]] DType GetDType() const noexcept { return dtype_; }
  [[nodiscard]] Layout GetLayout() const noexcept { return layout_; }
  [[nodiscard]] DeviceType Device() const noexcept {
    return buffer_ ? buffer_->Device() : DeviceType::kCPU;
  }
  [[nodiscard]] MemorySpace Space() const noexcept {
    return buffer_ ? buffer_->Space() : MemorySpace::kHost;
  }

  [[nodiscard]] int64_t Numel() const noexcept { return NumElements(shape_); }
  [[nodiscard]] size_t NBytes() const noexcept { return CalcTensorBytes(shape_, dtype_); }
  [[nodiscard]] size_t Rank() const noexcept { return shape_.size(); }
  [[nodiscard]] int64_t Dim(size_t idx) const { return shape_.at(idx); }
  [[nodiscard]] bool IsContiguous() const noexcept;

  [[nodiscard]] void* RawData() noexcept;
  [[nodiscard]] const void* RawData() const noexcept;

  template <typename T>
  [[nodiscard]] T* Data() noexcept {
    return static_cast<T*>(RawData());
  }

  template <typename T>
  [[nodiscard]] const T* Data() const noexcept {
    return static_cast<const T*>(RawData());
  }

  // Zero-copy view with a new compatible shape.
  [[nodiscard]] Tensor View(Shape new_shape) const;
  [[nodiscard]] std::string Summary() const;

 private:
  std::shared_ptr<Buffer> buffer_;
  Shape shape_;
  Strides strides_;
  DType dtype_ = DType::kFP32;
  Layout layout_ = Layout::kRowMajor;
  size_t byte_offset_ = 0;
};

}  // namespace hrl
