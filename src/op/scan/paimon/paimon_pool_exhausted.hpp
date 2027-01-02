// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <new>

namespace sirius::op::scan {
// Split descriptors retain the planning pool for later deletion-vector I/O.
// The pinned Avro reader translates bad_alloc into Invalid with only what().
// Require both the local refusal flag and this marker before reclassifying it.
struct paimon_pool_exhausted final : std::bad_alloc {
  static constexpr auto marker = "[sirius-paimon-planning-pool]";
  char const* what() const noexcept override { return marker; }
};

}  // namespace sirius::op::scan
