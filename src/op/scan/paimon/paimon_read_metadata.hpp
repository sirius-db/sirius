// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <cstdint>
#include <map>
#include <optional>
#include <string>

namespace sirius::op::scan {
struct paimon_read_metadata {
  std::string path, branch, schema_json;
  // Bound schema identity for the caller. Kept even for an empty binding.
  int64_t schema_id;
  std::optional<int64_t> snapshot_id;
  std::map<std::string, std::string> options;
};
}  // namespace sirius::op::scan
