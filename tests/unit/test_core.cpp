#include "hrl/core/tensor.hpp"
#include "hrl/core/types.hpp"
#include "hrl/debug/verifier.hpp"
#include "hrl/hal/device.hpp"
#include "test_framework.hpp"

HRL_TEST(DTypeAndAlignmentHelpers) {
  HRL_EXPECT_EQ(hrl::DTypeSizeBits(hrl::DType::kFP32), 32U);
  HRL_EXPECT_EQ(hrl::DTypeSizeBits(hrl::DType::kFP16), 16U);
  HRL_EXPECT_EQ(hrl::DTypeSizeBits(hrl::DType::kINT8), 8U);
  HRL_EXPECT_EQ(hrl::DTypeSizeBits(hrl::DType::kINT4), 4U);

  HRL_EXPECT_EQ(hrl::CalcTensorBytes({4, 8}, hrl::DType::kINT4), 16U);
  HRL_EXPECT_EQ(hrl::AlignUp(257, 256), 512U);
  HRL_EXPECT_EQ(hrl::AlignUp(256, 256), 256U);
}

HRL_TEST(TensorZeroCopyViewAndContiguity) {
  auto cpu = hrl::CreateDevice(hrl::DeviceType::kCPU);
  hrl::Tensor t = cpu->AllocateTensor({2, 3, 4}, hrl::DType::kFP32);
  HRL_EXPECT_TRUE(t.IsValid());
  HRL_EXPECT_TRUE(t.IsContiguous());
  HRL_EXPECT_EQ(t.Numel(), 24);
  HRL_EXPECT_EQ(t.NBytes(), 96U);

  hrl::Tensor v = t.View({6, 4});
  HRL_EXPECT_EQ(v.RawData(), t.RawData());
  HRL_EXPECT_EQ(v.Dim(0), 6);
  HRL_EXPECT_EQ(v.Dim(1), 4);
}

HRL_TEST(GoldenVerifierDetectsMismatch) {
  const float ref[4] = {1.0f, 2.0f, 3.0f, 4.0f};
  const float ok[4] = {1.0f, 2.00001f, 3.0f, 4.0f};
  const float bad[4] = {1.0f, 2.0f, 9.0f, 4.0f};

  auto rep_ok = hrl::VerifyFp32Arrays(ref, ok, 4);
  HRL_EXPECT_TRUE(rep_ok.passed);

  auto rep_bad = hrl::VerifyFp32Arrays(ref, bad, 4);
  HRL_EXPECT_TRUE(!rep_bad.passed);
  HRL_EXPECT_EQ(rep_bad.worst_index, 2U);
  HRL_EXPECT_EQ(rep_bad.num_mismatches, 1U);
}

int main() { return hrl::test::RunAllTests(); }
