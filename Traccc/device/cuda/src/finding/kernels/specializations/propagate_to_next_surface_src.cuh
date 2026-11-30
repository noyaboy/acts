// This file is part of the ACTS project.
//
// Copyright (C) 2016 CERN for the benefit of the ACTS project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

// Local include(s).
#include "../../../utils/global_index.hpp"
#include "../../../utils/hints.hpp"
#include "../propagate_to_next_surface.hpp"

// Project include(s).
#include "traccc/finding/device/propagate_to_next_surface.hpp"

// System include(s).
#include <cstdio>
#include <cstdlib>
#include <vector>

namespace traccc::cuda {
namespace kernels {

// Profiling instrumentation (traccc-profile #80): every thread of every
// propagation launch writes its accepted Runge-Kutta steps and step trials
// here, indexed by global thread index. One copy per specialization unit.
// A thread that propagates nothing (index past the input, or a dead
// parameter) writes 0 steps; index past the input is flagged in the dump by
// n_in_params.
inline constexpr unsigned int stepcount_capacity = 1u << 20;
static __device__ unsigned int stepcount_steps[stepcount_capacity];
static __device__ unsigned int stepcount_trials[stepcount_capacity];

template <typename propagator_t, typename bfield_t>
__global__ __launch_bounds__(128, 5) void propagate_to_next_surface(
    const __grid_constant__ finding_config cfg,
    const typename propagator_t::detector_type* __restrict__ const det_data_ptr,
    const __grid_constant__ bfield_t field_data,
    const __grid_constant__ device::propagate_to_next_surface_payload payload) {
  // TODO: Re-enable this this additional checks for compilation with the ABI
  // enabled.
  // TRACCC_CUDA_SPILL_TO_SHARED_MEMORY;

  const auto gi = details::global_index1();
  unsigned int n_steps = 0u;
  unsigned int n_trials = 0u;
  device::propagate_to_next_surface<propagator_t>(
      gi, cfg, det_data_ptr, field_data, payload, &n_steps, &n_trials);
  if (gi < stepcount_capacity) {
    stepcount_steps[gi] = n_steps;
    stepcount_trials[gi] = n_trials;
  }
}

}  // namespace kernels

template <typename propagator_t, typename bfield_t>
void propagate_to_next_surface(
    const dim3& grid_size, const dim3& block_size, std::size_t shared_mem_size,
    const cudaStream_t& stream, const finding_config& cfg,
    const typename propagator_t::detector_type* det_data_ptr,
    const bfield_t& field_data,
    const device::propagate_to_next_surface_payload& payload) {
  kernels::propagate_to_next_surface<propagator_t>
      <<<grid_size, block_size, shared_mem_size, stream>>>(cfg, det_data_ptr,
                                                           field_data, payload);

  // Profiling instrumentation (traccc-profile #80): with TRACCC_STEPCOUNT_FILE
  // set, append one record per launch: a header of six uint32 (magic
  // 0x53544550, launch ordinal, CKF step, n_in_params, block size, threads
  // launched), then the steps and the trials of every launched thread. This
  // synchronizes the stream after every launch, so timings of an instrumented
  // run are not representative.
  static const char* const stepcount_file = std::getenv("TRACCC_STEPCOUNT_FILE");
  if (stepcount_file == nullptr) {
    return;
  }
  static unsigned int launch_ordinal = 0u;
  const unsigned int n_threads = grid_size.x * block_size.x;
  const unsigned int n_dump =
      n_threads < kernels::stepcount_capacity ? n_threads
                                               : kernels::stepcount_capacity;
  std::vector<unsigned int> steps(n_dump), trials(n_dump);
  if (cudaStreamSynchronize(stream) != cudaSuccess ||
      cudaMemcpyFromSymbol(steps.data(), kernels::stepcount_steps,
                           n_dump * sizeof(unsigned int)) != cudaSuccess ||
      cudaMemcpyFromSymbol(trials.data(), kernels::stepcount_trials,
                           n_dump * sizeof(unsigned int)) != cudaSuccess) {
    std::fprintf(stderr, "stepcount: CUDA error, launch %u not dumped\n",
                 launch_ordinal);
    ++launch_ordinal;
    return;
  }
  const unsigned int header[6] = {0x53544550u, launch_ordinal, payload.step,
                                  payload.n_in_params, block_size.x, n_dump};
  if (std::FILE* f = std::fopen(stepcount_file, "ab")) {
    std::fwrite(header, sizeof(unsigned int), 6, f);
    std::fwrite(steps.data(), sizeof(unsigned int), n_dump, f);
    std::fwrite(trials.data(), sizeof(unsigned int), n_dump, f);
    std::fclose(f);
  }
  ++launch_ordinal;
}
}  // namespace traccc::cuda
