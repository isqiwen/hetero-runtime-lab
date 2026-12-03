#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <string>
#include <vector>

#include "hrl/debug/verifier.hpp"
#include "hrl/hal/device.hpp"
#include "hrl/profiler/tracer.hpp"

namespace {

void PrintUsage() {
  std::cout << "Usage: hrl_cli [--m M] [--n N] [--k K]\n"
            << "               [--trace PATH] [--no-trace]\n"
            << "               [--cmd-dump PATH]\n"
            << "Defaults:\n"
            << "  --trace    outputs/traces/simnpu_gemm.trace.json\n"
            << "  --cmd-dump outputs/dumps/commands/simnpu_gemm.cmd.txt (optional)\n";
}

void PrintStats(const hrl::IDevice& dev, const hrl::ExecutionStats& st) {
  std::cout << std::fixed << std::setprecision(2) << "[" << hrl::DeviceTypeName(dev.Type()) << "] "
            << dev.Capabilities().name << "\n"
            << "  Wall Time       : " << st.wall_time_us << " us\n";
  if (st.simulated_cycles > 0) {
    std::cout << "  Sim Cycles      : " << st.simulated_cycles
              << " (Cube=" << st.compute_cycles << ", DMA=" << st.memory_cycles
              << ", Overlap=" << (st.dma_overlap_ratio * 100.0) << "%)\n";
  }
  std::cout << "  Achieved Perf   : " << st.achieved_gflops << " GFLOPS | "
            << st.achieved_bw_gbps << " GB/s\n"
            << "  Roofline        : AI=" << st.arithmetic_intensity << " FLOPs/B -> "
            << st.bottleneck << "\n";
}

hrl::Status DumpCommandLogToFile(const std::string& path,
                                 const std::vector<hrl::CommandPacket>& packets) {
  const std::filesystem::path fs_path(path);
  if (fs_path.has_parent_path()) {
    std::error_code ec;
    std::filesystem::create_directories(fs_path.parent_path(), ec);
    if (ec) {
      return hrl::Status::Error(hrl::StatusCode::kInvalidArgument,
                                "Failed to create cmd dump directory: " + ec.message());
    }
  }
  std::ofstream ofs(fs_path);
  if (!ofs.is_open()) {
    return hrl::Status::Error(hrl::StatusCode::kInvalidArgument,
                              "Failed to open cmd dump file: " + path);
  }
  ofs << "cmd_id\tengine\top\tstart_cycle\tduration_cycles\tm\tn\tk\tbytes\tnote\n";
  for (const auto& pkt : packets) {
    ofs << pkt.cmd_id << "\t" << pkt.engine << "\t" << hrl::CommandOpName(pkt.op) << "\t"
        << pkt.start_cycle << "\t" << pkt.duration_cycles << "\t" << pkt.m << "\t" << pkt.n << "\t"
        << pkt.k << "\t" << pkt.bytes_moved << "\t" << pkt.note << "\n";
  }
  return hrl::Status::Success();
}

}  // namespace

int main(int argc, char** argv) {
  int64_t m = 256;
  int64_t n = 256;
  int64_t k = 256;
  std::string trace_path = "outputs/traces/simnpu_gemm.trace.json";
  std::string cmd_dump_path;
  bool write_trace = true;

  for (int i = 1; i < argc; ++i) {
    const std::string arg = argv[i];
    if (arg == "--m" && i + 1 < argc) {
      m = std::stoll(argv[++i]);
    } else if (arg == "--n" && i + 1 < argc) {
      n = std::stoll(argv[++i]);
    } else if (arg == "--k" && i + 1 < argc) {
      k = std::stoll(argv[++i]);
    } else if (arg == "--trace" && i + 1 < argc) {
      trace_path = argv[++i];
      write_trace = true;
    } else if (arg == "--no-trace") {
      write_trace = false;
    } else if (arg == "--cmd-dump") {
      if (i + 1 < argc && argv[i + 1][0] != '-') {
        cmd_dump_path = argv[++i];
      } else {
        cmd_dump_path = "outputs/dumps/commands/simnpu_gemm.cmd.txt";
      }
    } else if (arg == "--help" || arg == "-h") {
      PrintUsage();
      return 0;
    }
  }

  std::cout << "=== hetero-runtime-lab v0.1 | Cross-Backend GEMM & Co-Debug Demo ===\n";
  std::cout << "Problem Shape: C[" << m << "x" << n << "] = A[" << m << "x" << k << "] * B["
            << k << "x" << n << "] (FP32)\n\n";

  // 1) Prepare deterministic random inputs on Host CPU.
  auto cpu = hrl::CreateDevice(hrl::DeviceType::kCPU);
  hrl::Tensor host_a = cpu->AllocateTensor({m, k}, hrl::DType::kFP32);
  hrl::Tensor host_b = cpu->AllocateTensor({k, n}, hrl::DType::kFP32);
  hrl::Tensor ref_c = cpu->AllocateTensor({m, n}, hrl::DType::kFP32);

  std::mt19937 rng(42);
  std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
  for (int64_t i = 0; i < host_a.Numel(); ++i) host_a.Data<float>()[i] = dist(rng);
  for (int64_t i = 0; i < host_b.Numel(); ++i) host_b.Data<float>()[i] = dist(rng);

  hrl::ExecutionStats cpu_stats;
  auto st = cpu->Gemm(host_a, host_b, ref_c, &cpu_stats);
  if (!st.Ok()) {
    std::cerr << "CPU GEMM failed: " << st.message << "\n";
    return 1;
  }
  PrintStats(*cpu, cpu_stats);
  std::cout << "\n";

  hrl::ChromeTraceWriter tracer;
  std::vector<hrl::CommandPacket> simnpu_cmds;
  int exit_code = 0;

  // 2) Run & verify against every other available backend (SimNPU, and CUDA if enabled).
  uint32_t trace_pid = 2;
  for (hrl::DeviceType dev_type : hrl::AvailableDevices()) {
    if (dev_type == hrl::DeviceType::kCPU) continue;

    auto dev = hrl::CreateDevice(dev_type);
    hrl::Tensor dev_a = dev->AllocateTensor({m, k}, hrl::DType::kFP32);
    hrl::Tensor dev_b = dev->AllocateTensor({k, n}, hrl::DType::kFP32);
    hrl::Tensor dev_c = dev->AllocateTensor({m, n}, hrl::DType::kFP32);

    dev->CopyH2D(dev_a.RawData(), host_a.RawData(), host_a.NBytes());
    dev->CopyH2D(dev_b.RawData(), host_b.RawData(), host_b.NBytes());

    hrl::ExecutionStats dev_stats;
    st = dev->Gemm(dev_a, dev_b, dev_c, &dev_stats);
    if (!st.Ok()) {
      std::cerr << hrl::DeviceTypeName(dev_type) << " GEMM failed: " << st.message << "\n";
      exit_code = 1;
      continue;
    }
    dev->Synchronize();

    hrl::Tensor actual_c = cpu->AllocateTensor({m, n}, hrl::DType::kFP32);
    dev->CopyD2H(actual_c.RawData(), dev_c.RawData(), actual_c.NBytes());

    PrintStats(*dev, dev_stats);
    auto report = hrl::VerifyHostTensors(ref_c, actual_c);
    std::cout << "  Golden Verify   : " << report.summary << "\n";
    std::cout << "  Command Packets : " << dev->CommandLog().size() << " cmds logged\n\n";
    if (!report.passed) {
      exit_code = 1;
    }

    if (dev_type == hrl::DeviceType::kSimNPU) {
      simnpu_cmds = dev->CommandLog();
      tracer.AddDeviceCommandLog(dev->Capabilities().name, simnpu_cmds, 1.0, trace_pid++);
    }
  }

  if (write_trace && !trace_path.empty()) {
    auto write_st = tracer.WriteToFile(trace_path);
    if (!write_st.Ok()) {
      std::cerr << "Failed to write trace: " << write_st.message << "\n";
      return 1;
    }
    std::cout << "Wrote Perfetto trace (" << tracer.EventCount() << " events) -> " << trace_path
              << "\n";
  }

  if (!cmd_dump_path.empty() && !simnpu_cmds.empty()) {
    auto dump_st = DumpCommandLogToFile(cmd_dump_path, simnpu_cmds);
    if (!dump_st.Ok()) {
      std::cerr << "Failed to dump commands: " << dump_st.message << "\n";
      return 1;
    }
    std::cout << "Wrote CommandLog (" << simnpu_cmds.size() << " cmds) -> " << cmd_dump_path
              << "\n";
  }

  return exit_code;
}
