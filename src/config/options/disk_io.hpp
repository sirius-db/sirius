// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "config/block.hpp"
#include "config/option.hpp"
#include "sirius_config.hpp"

#include <cstddef>

namespace sirius::config {

/// The `io` block of `sirius.memory.disk` and of a `sirius.space.disk[]` entry: how the space's
/// spill files are written and read back.
struct disk_io_options : block_base<disk_io_options> {
  /// Unset: cuFile reactors where cuCascade was built with cuFile, else cuCascade's choice.
  config_option<disk_io_backend> backend = option<disk_io_backend>("backend")
                                             .describe(
                                               "I/O stack of the spill files; valid values: "
                                               "automatic, uring, cufile")
                                             .build();
  config_option<bool> direct_io = option<bool>("direct_io")
                                    .fallback(disk_io_config{}.direct_io)
                                    .describe("open spill files with O_DIRECT")
                                    .build();
  /// 0 keeps cuCascade's own count.
  config_option<std::size_t> reactors = option<std::size_t>("reactors")
                                          .fallback(disk_io_config{}.reactors)
                                          .describe("reactor threads of the spill I/O")
                                          .build();

  auto fields() { return field_list(backend, direct_io, reactors); }

  [[nodiscard]] disk_io_config to_config() const
  {
    disk_io_config out;
    if (auto const* named = backend.get_if()) { out.backend = *named; }
    out.direct_io = direct_io.get();
    out.reactors  = reactors.get();
    return out;
  }
};

}  // namespace sirius::config
