#include "hrl/debug/verifier.hpp"

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <sstream>

namespace hrl {

VerifyReport VerifyFp32Arrays(const float* ref, const float* actual, size_t count,
                              VerifyConfig cfg) {
  VerifyReport report;
  report.num_elements = count;
  if (!ref || !actual || count == 0) {
    report.passed = false;
    report.summary = "FAIL: null pointer or empty array";
    return report;
  }

  double dot = 0.0;
  double norm_ref_sq = 0.0;
  double norm_act_sq = 0.0;
  double err_sq_sum = 0.0;
  bool has_nan_or_inf = false;

  for (size_t i = 0; i < count; ++i) {
    const double r = static_cast<double>(ref[i]);
    const double a = static_cast<double>(actual[i]);
    if (!std::isfinite(r) || !std::isfinite(a)) {
      has_nan_or_inf = true;
      ++report.num_mismatches;
      continue;
    }

    const double diff = std::abs(r - a);
    const double rel = diff / std::max(std::abs(r), 1e-12);

    if (diff > report.max_abs_error) {
      report.max_abs_error = diff;
      report.worst_index = i;
      report.worst_ref_value = r;
      report.worst_actual_value = a;
    }
    report.max_rel_error = std::max(report.max_rel_error, rel);

    if (diff > (cfg.atol + cfg.rtol * std::abs(r))) {
      ++report.num_mismatches;
    }

    dot += r * a;
    norm_ref_sq += r * r;
    norm_act_sq += a * a;
    err_sq_sum += diff * diff;
  }

  const double denom = std::sqrt(norm_ref_sq) * std::sqrt(norm_act_sq);
  report.cosine_similarity = (denom > 0.0) ? (dot / denom) : 1.0;

  if (err_sq_sum == 0.0) {
    report.snr_db = 120.0;  // Exact match cap
  } else if (norm_ref_sq == 0.0) {
    report.snr_db = 0.0;
  } else {
    report.snr_db = 10.0 * std::log10(norm_ref_sq / err_sq_sum);
  }

  report.passed = (!has_nan_or_inf) && (report.num_mismatches == 0) &&
                  (report.cosine_similarity >= cfg.min_cosine_similarity);

  std::ostringstream oss;
  oss << (report.passed ? "PASS" : "FAIL") << " | max_abs=" << std::scientific
      << std::setprecision(3) << report.max_abs_error << " max_rel=" << report.max_rel_error
      << " cos_sim=" << std::fixed << std::setprecision(6) << report.cosine_similarity
      << " snr=" << std::setprecision(2) << report.snr_db << "dB"
      << " mismatches=" << report.num_mismatches << "/" << report.num_elements;
  if (!report.passed) {
    oss << " (worst@" << report.worst_index << ": ref=" << report.worst_ref_value
        << " actual=" << report.worst_actual_value << ")";
  }
  report.summary = oss.str();
  return report;
}

VerifyReport VerifyHostTensors(const Tensor& ref, const Tensor& actual, VerifyConfig cfg) {
  VerifyReport report;
  if (ref.GetShape() != actual.GetShape()) {
    report.summary = "FAIL: tensor shape mismatch";
    return report;
  }
  if (ref.GetDType() != DType::kFP32 || actual.GetDType() != DType::kFP32) {
    report.summary = "FAIL: VerifyHostTensors v0.1 only supports FP32";
    return report;
  }
  return VerifyFp32Arrays(ref.Data<float>(), actual.Data<float>(),
                          static_cast<size_t>(ref.Numel()), cfg);
}

}  // namespace hrl
