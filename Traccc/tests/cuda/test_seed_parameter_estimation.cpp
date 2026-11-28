// This file is part of the ACTS project.
//
// Copyright (C) 2016 CERN for the benefit of the ACTS project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

// Project include(s).
#include "traccc/bfield/construct_const_bfield.hpp"
#include "traccc/cuda/seeding/seed_parameter_estimation_algorithm.hpp"
#include "traccc/definitions/common.hpp"
#include "traccc/edm/measurement_collection.hpp"
#include "traccc/edm/seed_collection.hpp"
#include "traccc/edm/spacepoint_collection.hpp"
#include "traccc/edm/track_parameters.hpp"
#include "traccc/seeding/detail/track_params_estimation_config.hpp"

// VecMem include(s).
#include <vecmem/memory/cuda/device_memory_resource.hpp>
#include <vecmem/memory/cuda/host_memory_resource.hpp>
#include <vecmem/memory/cuda/managed_memory_resource.hpp>
#include <vecmem/memory/memory_resource.hpp>
#include <vecmem/utils/cuda/async_copy.hpp>
#include <vecmem/utils/cuda/stream_wrapper.hpp>

// CUDA include(s).
#include <cuda_runtime_api.h>

// GTest include(s).
#include <gtest/gtest.h>

// System include(s).
#include <cstddef>
#include <stdexcept>

using namespace traccc;

namespace {

/// Memory resource that fills every block it hands out with one byte value
///
/// It stands in for a caching memory resource (like
/// @c vecmem::binary_page_memory_resource) that returns recycled memory still
/// holding the data of an earlier event. Algorithms must not depend on the
/// content of the memory they receive.
class filling_memory_resource final : public vecmem::memory_resource {
 public:
  filling_memory_resource(vecmem::memory_resource& upstream, int value)
      : m_upstream(upstream), m_value(value) {}

 private:
  void* do_allocate(std::size_t size, std::size_t alignment) override {
    void* ptr = m_upstream.allocate(size, alignment);
    if (cudaMemset(ptr, m_value, size) != cudaSuccess ||
        cudaDeviceSynchronize() != cudaSuccess) {
      throw std::runtime_error("Failed to fill the allocated memory");
    }
    return ptr;
  }
  void do_deallocate(void* ptr, std::size_t size,
                     std::size_t alignment) override {
    m_upstream.deallocate(ptr, size, alignment);
  }
  bool do_is_equal(
      const vecmem::memory_resource& other) const noexcept override {
    return this == &other;
  }

  vecmem::memory_resource& m_upstream;
  int m_value;
};

}  // namespace

// The estimated seed parameters must not depend on the content of the device
// memory that the output buffer is allocated in.
TEST(CUDASeedParameterEstimation, IndependentOfRecycledMemory) {
  // Memory resources.
  vecmem::cuda::managed_memory_resource mng_mr;
  vecmem::cuda::host_memory_resource host_mr;
  vecmem::cuda::device_memory_resource device_mr;

  // CUDA stream and copy object.
  vecmem::cuda::stream_wrapper vecmem_stream;
  traccc::cuda::stream_wrapper stream{vecmem_stream.stream()};
  vecmem::cuda::async_copy copy{stream.cudaStream()};

  // One measurement per spacepoint, on three different surfaces.
  edm::measurement_collection::host measurements{mng_mr};
  for (unsigned int i = 0; i < 3u; ++i) {
    detray::geometry::identifier link{0u};
    link.set_index(i);
    measurements.push_back({{1.f + static_cast<float>(i), 2.f},
                            {0.01f, 0.01f},
                            2u,
                            0.f,
                            0.f,
                            0u,
                            link,
                            {1u, 1u},
                            i,
                            {0.f, 0.f}});
  }

  // Three spacepoints along a curved track, and one seed made of them.
  edm::spacepoint_collection::host spacepoints{mng_mr};
  spacepoints.push_back(
      {0u,
       edm::spacepoint_collection::device::INVALID_MEASUREMENT_INDEX,
       {30.f, 1.f, 10.f},
       0.f,
       0.f});
  spacepoints.push_back(
      {1u,
       edm::spacepoint_collection::device::INVALID_MEASUREMENT_INDEX,
       {70.f, 5.f, 23.f},
       0.f,
       0.f});
  spacepoints.push_back(
      {2u,
       edm::spacepoint_collection::device::INVALID_MEASUREMENT_INDEX,
       {110.f, 12.f, 36.f},
       0.f,
       0.f});
  edm::seed_collection::host seeds{mng_mr};
  seeds.push_back({0u, 1u, 2u, 0.f});

  const magnetic_field field =
      construct_const_bfield(0.f, 0.f, 2.f * unit<scalar>::T);

  // Estimate the parameters once in memory filled with zeros, and once in
  // memory filled with 0xff bytes (NaN for every floating point field).
  bound_track_parameters_collection_types::host result_zero{&host_mr};
  bound_track_parameters_collection_types::host result_ff{&host_mr};
  for (auto [value, result] :
       {std::pair{0x00, &result_zero}, std::pair{0xff, &result_ff}}) {
    filling_memory_resource filled_mr{device_mr, value};
    traccc::cuda::seed_parameter_estimation_algorithm estimation(
        track_params_estimation_config{}, {filled_mr, &host_mr}, copy, stream);
    auto params_buffer =
        estimation(field, vecmem::get_data(measurements),
                   vecmem::get_data(spacepoints), vecmem::get_data(seeds));
    copy(params_buffer, *result)->wait();
  }

  // Compare the two results, field by field.
  ASSERT_EQ(result_zero.size(), 1u);
  ASSERT_EQ(result_ff.size(), 1u);
  const bound_track_parameters<>& par_zero = result_zero.at(0);
  const bound_track_parameters<>& par_ff = result_ff.at(0);
  EXPECT_EQ(par_zero.surface_link(), par_ff.surface_link());
  for (unsigned int i = 0; i < e_bound_size; ++i) {
    EXPECT_EQ(getter::element(par_zero.vector(), i, 0u),
              getter::element(par_ff.vector(), i, 0u))
        << "parameter " << i;
    for (unsigned int j = 0; j < e_bound_size; ++j) {
      EXPECT_EQ(getter::element(par_zero.covariance(), i, j),
                getter::element(par_ff.covariance(), i, j))
          << "covariance (" << i << ", " << j << ")";
    }
  }
}
