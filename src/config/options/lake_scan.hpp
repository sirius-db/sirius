// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "config/block.hpp"
#include "config/option.hpp"
#include "sirius_config.hpp"

namespace sirius::config {

/// `sirius.lake_scan`: scans a host declares on a Fragment.
struct lake_scan_options : block_base<lake_scan_options> {
  /// Off: every declaring call is refused and no plan may read a reserved name.
  config_option<bool> enabled = option<bool>("enabled")
                                  .fallback(lake_scan_config{}.enabled)
                                  .describe("accept lake scans declared on a Fragment")
                                  .build();

  auto fields() { return field_list(enabled); }
};

}  // namespace sirius::config
