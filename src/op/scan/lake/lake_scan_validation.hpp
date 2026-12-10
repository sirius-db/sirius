/*
 * Copyright 2026, Sirius Contributors.
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#pragma once

#include "op/scan/lake/lake_scan_limits.hpp"
#include "op/scan/lake/lake_scan_request.hpp"

#include <cstdint>
#include <limits>
#include <span>

namespace sirius::op::scan::lake {

namespace detail {

/// A sum of counts that remembers when it no longer fits: it is then beyond every limit.
struct checked_total {
  std::uint64_t value = 0;
  bool overflowed     = false;

  void add(std::uint64_t n) noexcept
  {
    if (n > std::numeric_limits<std::uint64_t>::max() - value) {
      overflowed = true;
    } else {
      value += n;
    }
  }

  [[nodiscard]] bool exceeds(std::uint64_t limit) const noexcept
  {
    return overflowed || value > limit;
  }
};

}  // namespace detail

/// Checks one request against what this build serves and against the per-request limits.
/// Throws lake_scan_error in phase validation. A version or profile refusal is reported first.
void validate(request const& request, lake_limits const& limits, lake_capabilities const& serves);

/// Checks the totals of the requests of one statement against the per-statement limits. It
/// does not repeat validate(). The requests are borrowed for the call; no pointer is null.
void validate_statement(std::span<request const* const> requests, lake_limits const& limits);

}  // namespace sirius::op::scan::lake
