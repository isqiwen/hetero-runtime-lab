#include <random>
#include <vector>

#include "hrl/debug/verifier.hpp"
#include "hrl/hal/device.hpp"
#include "hrl/profiler/tracer.hpp"
#include "test_framework.hpp"

HRL_TEST(CrossBackendGemmParityAndCommandLog) {
  const int64_t m = 96;
  const int64_t k = 160;
  const int64_t n = 112;

  auto cpu = hrl::CreateDevice(hrl::DeviceType::kCPU);
  hrl::Tensor host_a = cpu->AllocateTensor({m, k}, hrl::DType::kFP32);
  hrl::Tensor host_b = cpu->AllocateTensor({k, n}, hrl::DType::kFP32);
  hrl::Tensor ref_c = cpu->AllocateTensor({m, n}, hrl::DType::kFP32);

  std::mt19937 rng(12345);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  for (int64_t i = 0; i < host_a.Numel(); ++i) host_a.Data<float>()[i] = dist(rng);
  for (int64_t i = 0; i < host_b.Numel(); ++i) host_b.Data<float>()[i] = dist(rng);

  HRL_EXPECT_TRUE(cpu->Gemm(host_a, host_b, ref_c).Ok());

  for (hrl::DeviceType dev_type : hrl::AvailableDevices()) {
    if (dev_type == hrl::DeviceType::kCPU) continue;

    auto dev = hrl::CreateDevice(dev_type);
    hrl::Tensor dev_a = dev->AllocateTensor({m, k}, hrl::DType::kFP32);
    hrl::Tensor dev_b = dev->AllocateTensor({k, n}, hrl::DType::kFP32);
    hrl::Tensor dev_c = dev->AllocateTensor({m, n}, hrl::DType::kFP32);

    HRL_EXPECT_TRUE(dev->CopyH2D(dev_a.RawData(), host_a.RawData(), host_a.NBytes()).Ok());
    HRL_EXPECT_TRUE(dev->CopyH2D(dev_b.RawData(), host_b.RawData(), host_b.NBytes()).Ok());

    hrl::ExecutionStats stats;
    HRL_EXPECT_TRUE(dev->Gemm(dev_a, dev_b, dev_c, &stats).Ok());
    HRL_EXPECT_TRUE(dev->Synchronize().Ok());

    hrl::Tensor out_c = cpu->AllocateTensor({m, n}, hrl::DType::kFP32);
    HRL_EXPECT_TRUE(dev->CopyD2H(out_c.RawData(), dev_c.RawData(), out_c.NBytes()).Ok());

    auto rep = hrl::VerifyHostTensors(ref_c, out_c);
    HRL_EXPECT_TRUE(rep.passed);
    HRL_EXPECT_TRUE(!dev->CommandLog().empty());

    if (dev_type == hrl::DeviceType::kSimNPU) {
      HRL_EXPECT_TRUE(stats.simulated_cycles > 0);
      HRL_EXPECT_TRUE(stats.achieved_gflops > 0.0);
    }
  }
}

int main() { return hrl::test::RunAllTests(); }
