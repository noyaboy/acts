// This file is part of the ACTS project.
//
// Copyright (C) 2016 CERN for the benefit of the ACTS project
//
// This Source Code Form is subject to the terms of the Mozilla Public
// License, v. 2.0. If a copy of the MPL was not distributed with this
// file, You can obtain one at https://mozilla.org/MPL/2.0/.

#pragma once

// System include(s).
#include <concepts>
#include <cstddef>

namespace traccc::details {

/// Get the number of tracks in the result of a full-chain algorithm
///
/// @param tracks Track collection, either a host container or a buffer
/// @return The number of tracks in the collection
///
template <typename TRACKS>
std::size_t number_of_tracks(const TRACKS& tracks) {
  if constexpr (std::convertible_to<decltype(tracks.size()), std::size_t>) {
    return tracks.size();
  } else {
    // Only the constituent links of a track buffer can be resizable, the
    // number of its tracks is always its capacity.
    return tracks.capacity();
  }
}

}  // namespace traccc::details
