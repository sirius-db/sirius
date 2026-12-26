// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include "op/scan/paimon/paimon_split.hpp"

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
  // Conjunctive BIGINT partition equalities keyed by logical field ID.
  // The caller retains the complete residual predicate.
  std::map<int32_t, int64_t> partition_equals{};
  // Optional conservative predicate tree for SDK bucket/manifest/file-index
  // pruning. The caller retains the complete residual filter above the scan.
  std::optional<paimon_parquet::filter_node> filter{};
};
}  // namespace sirius::op::scan
