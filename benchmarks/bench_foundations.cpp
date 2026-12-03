#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#ifdef HRL_HAS_CUDA
void RunCudaFoundationBenchmarks(std::ostream& out, std::ostream& csv);
#endif

namespace {

using Clock = std::chrono::steady_clock;

double ElapsedMs(Clock::time_point t0, Clock::time_point t1) {
  return std::chrono::duration_cast<std::chrono::duration<double, std::milli>>(t1 - t0).count();
}

// ---- Exp 1 (01_cpp): False Sharing ----
struct PackedCounters {
  std::atomic<uint64_t> a{0};
  std::atomic<uint64_t> b{0};
};

struct PaddedCounters {
  alignas(64) std::atomic<uint64_t> a{0};
  alignas(64) std::atomic<uint64_t> b{0};
};

void RunFalseSharingExp(std::ostream& out, std::ostream& csv) {
  constexpr uint64_t kIters = 30'000'000ULL;

  PackedCounters packed;
  auto t0 = Clock::now();
  {
    std::thread th1([&] {
      for (uint64_t i = 0; i < kIters; ++i) packed.a.fetch_add(1, std::memory_order_relaxed);
    });
    std::thread th2([&] {
      for (uint64_t i = 0; i < kIters; ++i) packed.b.fetch_add(1, std::memory_order_relaxed);
    });
    th1.join();
    th2.join();
  }
  const double packed_ms = ElapsedMs(t0, Clock::now());

  PaddedCounters padded;
  auto t1 = Clock::now();
  {
    std::thread th1([&] {
      for (uint64_t i = 0; i < kIters; ++i) padded.a.fetch_add(1, std::memory_order_relaxed);
    });
    std::thread th2([&] {
      for (uint64_t i = 0; i < kIters; ++i) padded.b.fetch_add(1, std::memory_order_relaxed);
    });
    th1.join();
    th2.join();
  }
  const double padded_ms = ElapsedMs(t1, Clock::now());
  const double speedup = packed_ms / std::max(padded_ms, 1e-6);

  out << "[Exp 1] False Sharing (2 threads x 30M atomic adds)\n"
      << "  Same Cache Line (Packed) : " << packed_ms << " ms\n"
      << "  alignas(64) Separated    : " << padded_ms << " ms\n"
      << "  Speedup                  : " << speedup << "x\n\n";

  csv << "01_cpp,false_sharing_packed," << packed_ms << ",ms,1.00\n";
  csv << "01_cpp,false_sharing_padded," << padded_ms << ",ms," << speedup << "\n";
}

// ---- Exp 2 (02_arch): CPU Cache Spatial Locality (i-j-k vs i-k-j) ----
void RunCacheLocalityExp(std::ostream& out, std::ostream& csv) {
  constexpr int kN = 384;
  std::vector<float> a(kN * kN, 1.0f);
  std::vector<float> b(kN * kN, 0.5f);
  std::vector<float> c(kN * kN, 0.0f);

  // Bad: i-j-k (column-wise strided read of B)
  std::fill(c.begin(), c.end(), 0.0f);
  auto t0 = Clock::now();
  for (int i = 0; i < kN; ++i) {
    for (int j = 0; j < kN; ++j) {
      float sum = 0.0f;
      for (int p = 0; p < kN; ++p) {
        sum += a[i * kN + p] * b[p * kN + j];
      }
      c[i * kN + j] = sum;
    }
  }
  const double ijk_ms = ElapsedMs(t0, Clock::now());
  const volatile float sink1 = c[0];
  (void)sink1;

  // Good: i-k-j (row-wise contiguous read of B and C)
  std::fill(c.begin(), c.end(), 0.0f);
  auto t1 = Clock::now();
  for (int i = 0; i < kN; ++i) {
    float* c_row = c.data() + i * kN;
    const float* a_row = a.data() + i * kN;
    for (int p = 0; p < kN; ++p) {
      const float av = a_row[p];
      const float* b_row = b.data() + p * kN;
      for (int j = 0; j < kN; ++j) {
        c_row[j] += av * b_row[j];
      }
    }
  }
  const double ikj_ms = ElapsedMs(t1, Clock::now());
  const volatile float sink2 = c[0];
  (void)sink2;

  const double speedup = ijk_ms / std::max(ikj_ms, 1e-6);
  out << "[Exp 2] CPU Cache Locality (Single-Thread 384x384 FP32 GEMM)\n"
      << "  Naive i-j-k (Strided B)  : " << ijk_ms << " ms\n"
      << "  Cache i-k-j (Contiguous) : " << ikj_ms << " ms\n"
      << "  Speedup                  : " << speedup << "x\n\n";

  csv << "02_arch,gemm_ijk_strided," << ijk_ms << ",ms,1.00\n";
  csv << "02_arch,gemm_ikj_contiguous," << ikj_ms << ",ms," << speedup << "\n";
}

// ---- Exp 3 (03_fp): Floating-Point Traps (Overflow & Precision Loss) ----
void RunFloatingPointExp(std::ostream& out, std::ostream& csv) {
  // 1) FP16 max is 65504.0; exp(12.0) = 162754.8 -> overflows FP16 to +Inf!
  const float x_large = 12.0f;
  const float exp_raw = std::exp(x_large);
  const bool fp16_overflow = exp_raw > 65504.0f;
  const float exp_safe = std::exp(x_large - x_large);  // subtract max -> 1.0

  // 2) FP32 "large number swallows small numbers" (1e8 + 1.0 repeated 100,000 times)
  constexpr int kSteps = 100'000;
  float fp32_acc = 1.0e8f;
  double fp64_acc = 1.0e8;
  for (int i = 0; i < kSteps; ++i) {
    fp32_acc += 1.0f;
    fp64_acc += 1.0;
  }
  const double lost_sum = fp64_acc - static_cast<double>(fp32_acc);

  out << "[Exp 3] Floating-Point Precision & Overflow Traps\n"
      << "  Softmax exp(12.0) raw    : " << exp_raw
      << (fp16_overflow ? " (> 65504 -> FP16 Inf/NaN!)" : " (ok)") << "\n"
      << "  Softmax exp(x - max)     : " << exp_safe << " (numerically safe)\n"
      << "  1e8 + 100000*1.0 (FP32)  : " << std::fixed << std::setprecision(1) << fp32_acc
      << " (lost=" << lost_sum << " vs exact FP64=" << fp64_acc << ")\n\n";

  csv << std::fixed << std::setprecision(3);
  csv << "03_fp,fp32_swallow_error," << lost_sum << ",abs_err,1.00\n";
}

}  // namespace

int main(int argc, char** argv) {
  std::string out_path = "outputs/benchmarks/foundations.csv";
  bool write_file = true;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--out" && i + 1 < argc) {
      out_path = argv[++i];
      write_file = true;
    } else if (arg == "--stdout-only") {
      write_file = false;
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: bench_foundations [--out PATH] [--stdout-only]\n"
                << "Runs L0 hardware foundation experiments (False Sharing, Cache Locality, FP "
                   "Traps, CUDA Coalescing & Bank Conflicts).\n";
      return 0;
    }
  }

  std::cout << std::fixed << std::setprecision(2);
  std::cout << "=== hetero-runtime-lab | Hardware Foundations Micro-Benchmarks ===\n\n";

  std::ostringstream csv;
  csv << std::fixed << std::setprecision(3);
  csv << "topic,experiment,value,unit,speedup\n";

  RunFalseSharingExp(std::cout, csv);
  RunCacheLocalityExp(std::cout, csv);
  RunFloatingPointExp(std::cout, csv);

#ifdef HRL_HAS_CUDA
  RunCudaFoundationBenchmarks(std::cout, csv);
#else
  std::cout << "[Exp 4-5] CUDA Coalescing & Bank Conflict skipped (build with --preset cuda-release)\n\n";
#endif

  if (write_file && !out_path.empty()) {
    const std::filesystem::path fs_path(out_path);
    if (fs_path.has_parent_path()) {
      std::error_code ec;
      std::filesystem::create_directories(fs_path.parent_path(), ec);
    }
    std::ofstream ofs(fs_path);
    if (ofs.is_open()) {
      ofs << csv.str();
      std::cout << "Saved foundations benchmark CSV -> " << out_path << "\n";
    }
  }

  return 0;
}
