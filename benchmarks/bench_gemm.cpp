#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include "hrl/hal/device.hpp"

int main(int argc, char** argv) {
  std::string out_path = "outputs/benchmarks/gemm.csv";
  bool write_file = true;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--out" && i + 1 < argc) {
      out_path = argv[++i];
      write_file = true;
    } else if (arg == "--stdout-only") {
      write_file = false;
    } else if (arg == "--help" || arg == "-h") {
      std::cout << "Usage: bench_gemm [--out PATH] [--stdout-only]\n"
                << "Default: writes CSV to outputs/benchmarks/gemm.csv and prints to stdout.\n";
      return 0;
    }
  }

  struct GemmCase {
    std::string label;
    int64_t m;
    int64_t n;
    int64_t k;
  };

  // Typical LLM shapes: Decode (M=1, memory-bound) vs Prefill (M=128/512, compute-bound).
  const std::vector<GemmCase> cases = {
      {"LLM-Decode-QKV (M=1)", 1, 1024, 1024},
      {"LLM-Decode-Batch8 (M=8)", 8, 1024, 1024},
      {"LLM-Prefill-Short (M=128)", 128, 1024, 1024},
      {"LLM-Prefill-Med (M=512)", 512, 1024, 1024},
  };

  auto cpu = hrl::CreateDevice(hrl::DeviceType::kCPU);
  std::ostringstream csv;
  csv << "case,device,m,n,k,wall_us,sim_cycles,gflops,bw_gbps,ai_flops_per_byte,overlap_pct,bottleneck\n";

  for (const auto& c : cases) {
    hrl::Tensor host_a = cpu->AllocateTensor({c.m, c.k}, hrl::DType::kFP32);
    hrl::Tensor host_b = cpu->AllocateTensor({c.k, c.n}, hrl::DType::kFP32);
    std::mt19937 rng(7);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (int64_t i = 0; i < host_a.Numel(); ++i) host_a.Data<float>()[i] = dist(rng);
    for (int64_t i = 0; i < host_b.Numel(); ++i) host_b.Data<float>()[i] = dist(rng);

    for (hrl::DeviceType dev_type : hrl::AvailableDevices()) {
      auto dev = hrl::CreateDevice(dev_type);
      hrl::Tensor da = dev->AllocateTensor({c.m, c.k}, hrl::DType::kFP32);
      hrl::Tensor db = dev->AllocateTensor({c.k, c.n}, hrl::DType::kFP32);
      hrl::Tensor dc = dev->AllocateTensor({c.m, c.n}, hrl::DType::kFP32);
      dev->CopyH2D(da.RawData(), host_a.RawData(), host_a.NBytes());
      dev->CopyH2D(db.RawData(), host_b.RawData(), host_b.NBytes());

      // Warmup
      dev->Gemm(da, db, dc);
      dev->Synchronize();

      hrl::ExecutionStats st;
      dev->Gemm(da, db, dc, &st);
      dev->Synchronize();

      csv << std::fixed << std::setprecision(3) << c.label << ","
          << hrl::DeviceTypeName(dev_type) << "," << c.m << "," << c.n << "," << c.k << ","
          << st.wall_time_us << "," << st.simulated_cycles << "," << st.achieved_gflops << ","
          << st.achieved_bw_gbps << "," << st.arithmetic_intensity << ","
          << (st.dma_overlap_ratio * 100.0) << "," << st.bottleneck << "\n";
    }
  }

  const std::string output = csv.str();
  std::cout << output;

  if (write_file && !out_path.empty()) {
    const std::filesystem::path fs_path(out_path);
    if (fs_path.has_parent_path()) {
      std::error_code ec;
      std::filesystem::create_directories(fs_path.parent_path(), ec);
      if (ec) {
        std::cerr << "Failed to create benchmark output dir: " << ec.message() << "\n";
        return 1;
      }
    }
    std::ofstream ofs(fs_path);
    if (!ofs.is_open()) {
      std::cerr << "Failed to open benchmark output file: " << out_path << "\n";
      return 1;
    }
    ofs << output;
    std::cerr << "Saved benchmark CSV -> " << out_path << "\n";
  }

  return 0;
}
