#include "backends/sim_npu/sim_npu_device.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <sstream>
#include <stdexcept>

namespace hrl {

namespace {

void* AlignedMalloc(size_t bytes, size_t alignment) {
  const size_t safe_align = std::max<size_t>(alignment, alignof(void*));
  const size_t safe_bytes = std::max<size_t>(AlignUp(bytes, safe_align), safe_align);
  void* ptr = nullptr;
  if (posix_memalign(&ptr, safe_align, safe_bytes) != 0) {
    return nullptr;
  }
  return ptr;
}

}  // namespace

SimNpuDevice::SimNpuDevice(SimNpuConfig config) : config_(std::move(config)) {
  caps_.name = config_.name;
  caps_.device_type = DeviceType::kSimNPU;
  caps_.peak_fp32_gflops = config_.peak_fp32_gflops;
  caps_.peak_fp16_gflops = config_.peak_fp16_gflops;
  caps_.hbm_bandwidth_gbps = config_.hbm_bandwidth_gbps;
  caps_.sram_size_bytes = config_.sram_size_bytes;
  caps_.dma_alignment_bytes = config_.dma_alignment_bytes;
  caps_.matrix_unit_m = config_.cube_m;
  caps_.matrix_unit_n = config_.cube_n;
  caps_.matrix_unit_k = config_.cube_k;
}

uint64_t SimNpuDevice::BytesToDmaCycles(size_t bytes) const noexcept {
  // bytes / (GB/s) = ns; cycles = ns * clock_ghz
  const double ns = static_cast<double>(bytes) / std::max(config_.hbm_bandwidth_gbps, 1e-6);
  const double cycles = std::ceil(ns * config_.clock_ghz);
  return std::max<uint64_t>(static_cast<uint64_t>(cycles), 1ULL);
}

uint64_t SimNpuDevice::FlopsToCubeCycles(double flops) const noexcept {
  // flops / (GFLOP/s) = ns; cycles = ns * clock_ghz
  const double ns = flops / std::max(config_.peak_fp32_gflops, 1e-6);
  const double cycles = std::ceil(ns * config_.clock_ghz);
  return std::max<uint64_t>(static_cast<uint64_t>(cycles), 1ULL);
}

std::shared_ptr<Buffer> SimNpuDevice::Allocate(size_t bytes, size_t alignment, MemorySpace space) {
  const size_t eff_align = std::max(alignment, config_.dma_alignment_bytes);
  void* ptr = AlignedMalloc(bytes, eff_align);
  if (!ptr) {
    throw std::bad_alloc();
  }
  return std::make_shared<Buffer>(ptr, bytes, eff_align, DeviceType::kSimNPU, space,
                                  [](void* p) { std::free(p); });
}

Status SimNpuDevice::CopyH2D(void* dst_device, const void* src_host, size_t bytes) {
  if (!dst_device || !src_host) {
    return Status::Error(StatusCode::kInvalidArgument, "SimNpuDevice::CopyH2D null pointer");
  }
  std::memcpy(dst_device, src_host, bytes);

  // Model PCIe Gen4 x16 (~25 GB/s effective) for Host <-> Device HBM transfer.
  const uint64_t cycles = std::max<uint64_t>(
      static_cast<uint64_t>(std::ceil((static_cast<double>(bytes) / 25.0) * config_.clock_ghz)),
      1ULL);
  CommandPacket pkt;
  pkt.cmd_id = next_cmd_id_++;
  pkt.op = CommandOp::kDmaH2D;
  pkt.engine = "PCIE_DMA";
  pkt.bytes_moved = bytes;
  pkt.start_cycle = sim_cursor_cycle_;
  pkt.duration_cycles = cycles;
  pkt.note = "Host -> SimNPU HBM";
  cmd_log_.push_back(pkt);
  sim_cursor_cycle_ += cycles;
  return Status::Success();
}

Status SimNpuDevice::CopyD2H(void* dst_host, const void* src_device, size_t bytes) {
  if (!dst_host || !src_device) {
    return Status::Error(StatusCode::kInvalidArgument, "SimNpuDevice::CopyD2H null pointer");
  }
  std::memcpy(dst_host, src_device, bytes);

  const uint64_t cycles = std::max<uint64_t>(
      static_cast<uint64_t>(std::ceil((static_cast<double>(bytes) / 25.0) * config_.clock_ghz)),
      1ULL);
  CommandPacket pkt;
  pkt.cmd_id = next_cmd_id_++;
  pkt.op = CommandOp::kDmaD2H;
  pkt.engine = "PCIE_DMA";
  pkt.bytes_moved = bytes;
  pkt.start_cycle = sim_cursor_cycle_;
  pkt.duration_cycles = cycles;
  pkt.note = "SimNPU HBM -> Host";
  cmd_log_.push_back(pkt);
  sim_cursor_cycle_ += cycles;
  return Status::Success();
}

Status SimNpuDevice::Gemm(const Tensor& a, const Tensor& b, Tensor& c, ExecutionStats* stats) {
  if (a.Rank() != 2 || b.Rank() != 2 || c.Rank() != 2) {
    return Status::Error(StatusCode::kInvalidArgument, "SimNpuDevice::Gemm expects 2D tensors");
  }
  if (a.GetDType() != DType::kFP32 || b.GetDType() != DType::kFP32 ||
      c.GetDType() != DType::kFP32) {
    return Status::Error(StatusCode::kUnsupported, "SimNpuDevice::Gemm v0.1 only supports FP32");
  }
  const int64_t m = a.Dim(0);
  const int64_t k = a.Dim(1);
  const int64_t n = b.Dim(1);
  if (b.Dim(0) != k || c.Dim(0) != m || c.Dim(1) != n) {
    return Status::Error(StatusCode::kInvalidArgument, "SimNpuDevice::Gemm shape mismatch");
  }

  // Choose SRAM-fitting tiles aligned to Cube unit dimensions.
  int64_t tile_m = std::min<int64_t>(m, 128);
  int64_t tile_n = std::min<int64_t>(n, 128);
  int64_t tile_k = std::min<int64_t>(k, 128);

  const size_t elem_bytes = sizeof(float);
  auto sram_footprint = [&](int64_t tm, int64_t tn, int64_t tk) -> size_t {
    const size_t double_mult = config_.enable_double_buffer ? 2U : 1U;
    return elem_bytes *
           (double_mult * static_cast<size_t>(tm * tk + tk * tn) + static_cast<size_t>(tm * tn));
  };
  while (sram_footprint(tile_m, tile_n, tile_k) > config_.sram_size_bytes &&
         (tile_m > config_.cube_m || tile_n > config_.cube_n || tile_k > config_.cube_k)) {
    if (tile_k > config_.cube_k) {
      tile_k = std::max<int64_t>(tile_k / 2, config_.cube_k);
    } else if (tile_m > config_.cube_m) {
      tile_m = std::max<int64_t>(tile_m / 2, config_.cube_m);
    } else {
      tile_n = std::max<int64_t>(tile_n / 2, config_.cube_n);
    }
  }

  const auto wall_t0 = std::chrono::steady_clock::now();

  const float* a_ptr = a.Data<float>();
  const float* b_ptr = b.Data<float>();
  float* c_ptr = c.Data<float>();
  std::fill_n(c_ptr, static_cast<size_t>(m * n), 0.0f);

  const uint64_t op_start_cycle = sim_cursor_cycle_;
  uint64_t dma_engine_free = op_start_cycle;
  uint64_t cube_engine_free = op_start_cycle;
  uint64_t total_dma_cycles = 0;
  uint64_t total_cube_cycles = 0;
  size_t total_hbm_bytes = 0;

  // Tiled execution simulating HBM -> SRAM DMA load -> Cube MMA -> SRAM -> HBM DMA store.
  for (int64_t mi = 0; mi < m; mi += tile_m) {
    const int64_t cur_m = std::min(tile_m, m - mi);
    for (int64_t ni = 0; ni < n; ni += tile_n) {
      const int64_t cur_n = std::min(tile_n, n - ni);

      for (int64_t ki = 0; ki < k; ki += tile_k) {
        const int64_t cur_k = std::min(tile_k, k - ki);

        // 1) Functional tiled accumulation (matches hardware SRAM tile math).
        for (int64_t i = mi; i < mi + cur_m; ++i) {
          float* c_row = c_ptr + i * n;
          const float* a_row = a_ptr + i * k;
          for (int64_t p = ki; p < ki + cur_k; ++p) {
            const float a_val = a_row[p];
            const float* b_row = b_ptr + p * n;
            for (int64_t j = ni; j < ni + cur_n; ++j) {
              c_row[j] += a_val * b_row[j];
            }
          }
        }

        // 2) Analytical double-buffered DMA + Cube cycle scheduling.
        const size_t load_bytes =
            static_cast<size_t>(cur_m * cur_k + cur_k * cur_n) * elem_bytes;
        const double tile_flops =
            2.0 * static_cast<double>(cur_m) * static_cast<double>(cur_n) *
            static_cast<double>(cur_k);
        const uint64_t load_cycles = BytesToDmaCycles(load_bytes);
        const uint64_t compute_cycles = FlopsToCubeCycles(tile_flops);

        const uint64_t dma_start =
            config_.enable_double_buffer ? dma_engine_free : std::max(dma_engine_free, cube_engine_free);
        const uint64_t dma_end = dma_start + load_cycles;
        dma_engine_free = dma_end;

        const uint64_t cube_start = std::max(cube_engine_free, dma_end);
        const uint64_t cube_end = cube_start + compute_cycles;
        cube_engine_free = cube_end;

        total_dma_cycles += load_cycles;
        total_cube_cycles += compute_cycles;
        total_hbm_bytes += load_bytes;

        CommandPacket load_pkt;
        load_pkt.cmd_id = next_cmd_id_++;
        load_pkt.stream_id = 0;
        load_pkt.op = CommandOp::kDmaSramLoad;
        load_pkt.engine = "DMA";
        load_pkt.m = cur_m;
        load_pkt.n = cur_n;
        load_pkt.k = cur_k;
        load_pkt.bytes_moved = load_bytes;
        load_pkt.start_cycle = dma_start;
        load_pkt.duration_cycles = load_cycles;
        load_pkt.note = "Tile HBM->SRAM";
        cmd_log_.push_back(load_pkt);

        CommandPacket cube_pkt;
        cube_pkt.cmd_id = next_cmd_id_++;
        cube_pkt.stream_id = 1;
        cube_pkt.op = CommandOp::kGemm;
        cube_pkt.engine = "CUBE";
        cube_pkt.m = cur_m;
        cube_pkt.n = cur_n;
        cube_pkt.k = cur_k;
        cube_pkt.flops = tile_flops;
        cube_pkt.start_cycle = cube_start;
        cube_pkt.duration_cycles = compute_cycles;
        cube_pkt.note = "Cube Tiled MMA";
        cmd_log_.push_back(cube_pkt);
      }

      // 3) DMA Store accumulated C tile from SRAM back to HBM.
      const size_t store_bytes = static_cast<size_t>(cur_m * cur_n) * elem_bytes;
      const uint64_t store_cycles = BytesToDmaCycles(store_bytes);
      const uint64_t store_start = std::max(dma_engine_free, cube_engine_free);
      const uint64_t store_end = store_start + store_cycles;
      dma_engine_free = store_end;
      total_dma_cycles += store_cycles;
      total_hbm_bytes += store_bytes;

      CommandPacket store_pkt;
      store_pkt.cmd_id = next_cmd_id_++;
      store_pkt.stream_id = 0;
      store_pkt.op = CommandOp::kDmaSramStore;
      store_pkt.engine = "DMA";
      store_pkt.m = cur_m;
      store_pkt.n = cur_n;
      store_pkt.bytes_moved = store_bytes;
      store_pkt.start_cycle = store_start;
      store_pkt.duration_cycles = store_cycles;
      store_pkt.note = "Tile SRAM->HBM";
      cmd_log_.push_back(store_pkt);
    }
  }

  sim_cursor_cycle_ = std::max(dma_engine_free, cube_engine_free);
  const uint64_t total_cycles = std::max<uint64_t>(sim_cursor_cycle_ - op_start_cycle, 1ULL);

  const auto wall_t1 = std::chrono::steady_clock::now();
  const double wall_us =
      std::chrono::duration_cast<std::chrono::duration<double, std::micro>>(wall_t1 - wall_t0)
          .count();

  if (stats != nullptr) {
    const double total_flops =
        2.0 * static_cast<double>(m) * static_cast<double>(n) * static_cast<double>(k);
    const double sim_time_s =
        (static_cast<double>(total_cycles) / std::max(config_.clock_ghz, 1e-6)) * 1e-9;
    const uint64_t serial_cycles = total_dma_cycles + total_cube_cycles;
    const uint64_t overlapped_cycles =
        (serial_cycles > total_cycles) ? (serial_cycles - total_cycles) : 0ULL;
    const uint64_t min_engine = std::min(total_dma_cycles, total_cube_cycles);

    stats->op_name = "GEMM";
    stats->device = DeviceType::kSimNPU;
    stats->wall_time_us = wall_us;
    stats->simulated_cycles = total_cycles;
    stats->compute_cycles = total_cube_cycles;
    stats->memory_cycles = total_dma_cycles;
    stats->dma_overlap_ratio =
        (min_engine > 0) ? (static_cast<double>(overlapped_cycles) / static_cast<double>(min_engine))
                         : 0.0;
    stats->flops = total_flops;
    stats->bytes_accessed = total_hbm_bytes;
    stats->achieved_gflops = (total_flops / std::max(sim_time_s, 1e-12)) / 1e9;
    stats->achieved_bw_gbps =
        (static_cast<double>(total_hbm_bytes) / std::max(sim_time_s, 1e-12)) / 1e9;
    stats->arithmetic_intensity =
        total_flops / static_cast<double>(std::max<size_t>(total_hbm_bytes, 1));
    stats->bottleneck =
        (total_cube_cycles >= total_dma_cycles) ? "Compute-Bound" : "Memory-Bound";
  }

  return Status::Success();
}

Status SimNpuDevice::Synchronize() {
  CommandPacket fence;
  fence.cmd_id = next_cmd_id_++;
  fence.op = CommandOp::kFenceSignal;
  fence.engine = "SYNC";
  fence.start_cycle = sim_cursor_cycle_;
  fence.duration_cycles = 1;
  fence.note = "Device Synchronize Fence";
  cmd_log_.push_back(fence);
  return Status::Success();
}

}  // namespace hrl
