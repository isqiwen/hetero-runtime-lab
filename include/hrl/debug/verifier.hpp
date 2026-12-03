#pragma once

#include <cstddef>
#include <string>

#include "hrl/core/tensor.hpp"

namespace hrl {

struct VerifyConfig {
  double atol = 1e-4;
  double rtol = 1e-4;
  double min_cosine_similarity = 0.9999;
};

struct VerifyReport {
  bool passed = false;
  size_t num_elements = 0;
  size_t num_mismatches = 0;
  size_t worst_index = 0;
  double worst_ref_value = 0.0;
  double worst_actual_value = 0.0;
  double max_abs_error = 0.0;
  double max_rel_error = 0.0;
  double cosine_similarity = 0.0;
  double snr_db = 0.0;
  std::string summary;
};

// Golden numerical verifier for hardware-software co-debug (CPU reference vs NPU/GPU actual).
[[nodiscard]] VerifyReport VerifyFp32Arrays(const float* ref, const float* actual, size_t count,
                                            VerifyConfig cfg = {});

[[nodiscard]] VerifyReport VerifyHostTensors(const Tensor& ref, const Tensor& actual,
                                             VerifyConfig cfg = {});

}  // namespace hrl
