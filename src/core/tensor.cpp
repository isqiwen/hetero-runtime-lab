#include "hrl/core/tensor.hpp"

#include <sstream>
#include <stdexcept>
#include <utility>

namespace hrl {

Buffer::Buffer(void* ptr, size_t size_bytes, size_t alignment, DeviceType device, MemorySpace space,
               Deleter deleter)
    : ptr_(ptr),
      size_bytes_(size_bytes),
      alignment_(alignment),
      device_(device),
      space_(space),
      deleter_(std::move(deleter)) {}

Buffer::~Buffer() { Reset(); }

Buffer::Buffer(Buffer&& other) noexcept
    : ptr_(other.ptr_),
      size_bytes_(other.size_bytes_),
      alignment_(other.alignment_),
      device_(other.device_),
      space_(other.space_),
      deleter_(std::move(other.deleter_)) {
  other.ptr_ = nullptr;
  other.size_bytes_ = 0;
}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
  if (this != &other) {
    Reset();
    ptr_ = other.ptr_;
    size_bytes_ = other.size_bytes_;
    alignment_ = other.alignment_;
    device_ = other.device_;
    space_ = other.space_;
    deleter_ = std::move(other.deleter_);
    other.ptr_ = nullptr;
    other.size_bytes_ = 0;
  }
  return *this;
}

void Buffer::Reset() noexcept {
  if (ptr_ != nullptr && deleter_) {
    deleter_(ptr_);
  }
  ptr_ = nullptr;
  size_bytes_ = 0;
}

Tensor::Tensor(std::shared_ptr<Buffer> buffer, Shape shape, DType dtype, Layout layout,
               size_t byte_offset)
    : buffer_(std::move(buffer)),
      shape_(std::move(shape)),
      strides_(ComputeRowMajorStrides(shape_)),
      dtype_(dtype),
      layout_(layout),
      byte_offset_(byte_offset) {}

bool Tensor::IsContiguous() const noexcept {
  if (shape_.empty()) {
    return true;
  }
  const Strides expected = ComputeRowMajorStrides(shape_);
  return strides_ == expected;
}

void* Tensor::RawData() noexcept {
  if (!buffer_ || buffer_->Data() == nullptr) {
    return nullptr;
  }
  return static_cast<uint8_t*>(buffer_->Data()) + byte_offset_;
}

const void* Tensor::RawData() const noexcept {
  if (!buffer_ || buffer_->Data() == nullptr) {
    return nullptr;
  }
  return static_cast<const uint8_t*>(buffer_->Data()) + byte_offset_;
}

Tensor Tensor::View(Shape new_shape) const {
  if (!IsContiguous()) {
    throw std::invalid_argument("Tensor::View requires a contiguous tensor");
  }
  if (NumElements(new_shape) != Numel()) {
    throw std::invalid_argument("Tensor::View element count mismatch");
  }
  return Tensor(buffer_, std::move(new_shape), dtype_, layout_, byte_offset_);
}

std::string Tensor::Summary() const {
  std::ostringstream oss;
  oss << "Tensor(shape=[";
  for (size_t i = 0; i < shape_.size(); ++i) {
    if (i > 0) oss << ",";
    oss << shape_[i];
  }
  oss << "], dtype=" << DTypeName(dtype_) << ", layout=" << LayoutName(layout_)
      << ", device=" << DeviceTypeName(Device()) << ", space=" << MemorySpaceName(Space()) << ")";
  return oss.str();
}

}  // namespace hrl
