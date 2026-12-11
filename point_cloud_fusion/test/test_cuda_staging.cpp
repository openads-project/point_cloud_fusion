// Copyright Institute for Automotive Engineering (ika), RWTH Aachen University
// SPDX-License-Identifier: Apache-2.0

#include <array>
#include <cstring>
#include <limits>
#include <vector>

#include <cuda_runtime_api.h>
#include <gtest/gtest.h>

#include <point_cloud_fusion/point_cloud_fusion_cuda.hpp>

namespace point_cloud_fusion::cuda {
namespace {

class CudaStaging : public testing::Test {
 protected:
  /** @brief Require an actual CUDA device instead of silently testing CPU fallback. */
  void SetUp() override {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) GTEST_SKIP() << "CUDA device unavailable";
  }

  /** @brief Reset a two-slot XYZ/time context without filtering or subsampling. */
  bool reset(CudaTransformContext& context, size_t points) {
    const size_t capacity = std::max(points, size_t{1});
    const float limit = std::numeric_limits<float>::infinity();
    return context.resetBatch(2 * capacity, capacity, 16, 16, 0, 4, 8, 0, 4, 8, 12, {{0, 0, 16}}, -limit, limit, -limit, limit,
                              -limit, limit, false);
  }

  const std::array<float, 9> rotation_{1, 0, 0, 0, 1, 0, 0, 0, 1};
  const std::array<float, 3> translation_{};
};

TEST_F(CudaStaging, ExactMaximaIncludeInvalidPointsAndSurviveBufferGrowthAndReuse) {
  CudaTransformContext context;
  CudaPackingPlan packing{24, std::vector<uint8_t>(16, 0), {{4, 0, 12}, {19, 12, 4}}, {}};
  for (const size_t count : {0, 1, 257, 131073, 2, 255, 256, 1, 0}) {
    SCOPED_TRACE(count);
    ASSERT_TRUE(reset(context, count));
    std::vector<uint8_t> packed_source(count * 24, 0);
    std::vector<uint8_t> native_source(count * 16, 0);
    for (size_t i = 0; i < count; ++i) {
      const std::array<float, 3> xyz{static_cast<float>(i + 1), 2.0F, 3.0F};
      const uint32_t packed_time = i == count / 2 ? std::numeric_limits<uint32_t>::max() : static_cast<uint32_t>(i);
      const uint32_t native_time = 0x80000001U + static_cast<uint32_t>(i);
      std::memcpy(packed_source.data() + i * 24 + 4, xyz.data(), sizeof(xyz));
      std::memcpy(packed_source.data() + i * 24 + 19, &packed_time, sizeof(packed_time));
      std::memcpy(native_source.data() + i * 16, xyz.data(), sizeof(xyz));
      std::memcpy(native_source.data() + i * 16 + 12, &native_time, sizeof(native_time));
    }
    if (count) {
      const float invalid = std::numeric_limits<float>::quiet_NaN();
      std::memcpy(packed_source.data() + (count / 2) * 24 + 4, &invalid, sizeof(invalid));
    }
    std::vector<uint32_t> maxima;
    ASSERT_TRUE(context.prepareInputs(
        {{packed_source.data(), count, 0, &packing, 12}, {native_source.data(), count, 1, nullptr, 12}}, maxima));
    ASSERT_EQ(maxima.size(), 2U);
    EXPECT_EQ(maxima[0], count ? std::numeric_limits<uint32_t>::max() : 0U);
    EXPECT_EQ(maxima[1], count ? 0x80000000U + count : 0U);
    ASSERT_TRUE(context.addCloud(packed_source.data(), count, rotation_.data(), translation_.data(), false, 0, 0, false, 12, 0, 0,
                                 nullptr, nullptr, nullptr, nullptr, -1, -1, 0, 0, 0, nullptr, nullptr, ObjectMotion{},
                                 &packing));
    ASSERT_TRUE(context.addCloud(native_source.data(), count, rotation_.data(), translation_.data(), false, 1, 0, false, 12));
    std::vector<uint8_t> output;
    size_t valid = 0;
    ASSERT_TRUE(context.getBatchOutput(output, valid));
    EXPECT_EQ(valid, count ? 2 * count - 1 : 0U);
    EXPECT_EQ(output.size(), valid * 16);
  }
}

TEST_F(CudaStaging, OmittedTrailingMetadataNeverReusesPreviousBatch) {
  CudaTransformContext context;
  const std::array<float, 4> first{1, 2, 3, 0};
  const std::array<float, 4> second{9, 8, 7, 0};
  const auto* first_data = reinterpret_cast<const uint8_t*>(first.data());
  const auto* second_data = reinterpret_cast<const uint8_t*>(second.data());
  for (int batch = 0; batch < 2; ++batch) {
    ASSERT_TRUE(reset(context, 1));
    std::vector<uint32_t> maxima;
    ASSERT_TRUE(context.prepareInputs({{first_data, 1, 0, nullptr, 12}, {second_data, 1, 1, nullptr, 12}}, maxima));
    ASSERT_TRUE(context.addCloud(first_data, 1, rotation_.data(), translation_.data(), false, 0));
    if (batch == 0) {
      ASSERT_TRUE(context.addCloud(second_data, 1, rotation_.data(), translation_.data(), false, 1));
    }
    std::vector<uint8_t> output;
    size_t valid = 0;
    ASSERT_TRUE(context.getBatchOutput(output, valid));
    EXPECT_EQ(valid, batch == 0 ? 2U : 1U);
    if (batch == 1) {
      std::array<float, 3> xyz{};
      std::memcpy(xyz.data(), output.data(), sizeof(xyz));
      EXPECT_EQ(xyz, (std::array<float, 3>{1, 2, 3}));
    }
  }
}

TEST_F(CudaStaging, InvalidDescriptorsAreRejectedWithoutPollutingPreparedMetadata) {
  CudaTransformContext context;
  ASSERT_TRUE(reset(context, 1));
  std::array<float, 4> point{1, 2, 3, 0};
  const auto* data = reinterpret_cast<const uint8_t*>(point.data());
  std::vector<uint32_t> maxima;
  EXPECT_FALSE(context.prepareInputs({{data, 1, 2, nullptr, 12}}, maxima));
  EXPECT_FALSE(context.prepareInputs({{data, 1, 0, nullptr, 15}}, maxima));
  EXPECT_FALSE(context.prepareInputs({{nullptr, 1, 0, nullptr, 12}}, maxima));
  EXPECT_FALSE(context.prepareInputs({{data, 2, 0, nullptr, 12}}, maxima));
  EXPECT_FALSE(context.prepareInputs({{data, 1, 0, nullptr, 12}, {data, 1, 0, nullptr, 12}}, maxima));
  ASSERT_TRUE(context.prepareInputs({{data, 1, 0, nullptr, -1}}, maxima));
  EXPECT_EQ(maxima, (std::vector<uint32_t>{0, 0}));
  EXPECT_FALSE(context.prepareInputs({{data, 1, 0, nullptr, 12}}, maxima));
  const std::array<float, 4> other{9, 8, 7, 0};
  EXPECT_FALSE(
      context.addCloud(reinterpret_cast<const uint8_t*>(other.data()), 1, rotation_.data(), translation_.data(), false, 0));
  std::vector<uint8_t> output;
  size_t valid = 99;
  ASSERT_TRUE(context.getBatchOutput(output, valid));
  EXPECT_EQ(valid, 0U);
  ASSERT_TRUE(context.addCloud(data, 1, rotation_.data(), translation_.data(), false, 0));
  ASSERT_TRUE(context.getBatchOutput(output, valid));
  EXPECT_EQ(valid, 1U);
  std::array<float, 3> xyz{};
  std::memcpy(xyz.data(), output.data(), sizeof(xyz));
  EXPECT_EQ(xyz, (std::array<float, 3>{1, 2, 3}));
}

}  // namespace
}  // namespace point_cloud_fusion::cuda
