// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "catch.hpp"
#include "sirius_context.hpp"

#include <duckdb/planner/operator/logical_get.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <memory>
#include <vector>

namespace sirius::transparent::paimon_policy_test {

inline duckdb::LogicalGet* find_policy_get(duckdb::LogicalOperator& node)
{
  if (node.type == duckdb::LogicalOperatorType::LOGICAL_GET)
    return &node.Cast<duckdb::LogicalGet>();
  for (auto& child : node.children)
    if (auto* get = find_policy_get(*child)) return get;
  return nullptr;
}

inline void write_small_host_config(std::filesystem::path const& path)
{
  std::ofstream yaml(path);
  yaml << "sirius:\n"
          "  topology:\n"
          "    num_gpus: 1\n"
          "  space:\n"
          "    gpu:\n"
          "      - device_id: 0\n"
          "        memory_capacity: 536870912\n"
          "        reservation_limit_fraction: 1.0\n"
          "    host:\n"
          "      - numa_id: 0\n"
          "        memory_capacity: 536870912\n"
          "        reservation_limit_fraction: 1.0\n"
          "        downgrade_stop_fraction: 0.75\n"
          "        downgrade_trigger_fraction: 0.85\n"
          "        block_size: 1048576\n"
          "        pool_size: 512\n"
          "        initial_number_pools: 1\n"
          "  executor:\n"
          "    pipeline:\n"
          "      num_threads: 4\n"
          "    task_creator:\n"
          "      num_threads: 2\n"
          "    downgrade:\n"
          "      num_threads: 1\n"
          "      monitor_period: 10ms\n";
  REQUIRE(yaml.good());
}

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
struct paimon_envelopes {
  std::shared_ptr<sirius::op::scan::physical_check_counters> counters;
  bool tracking, drop_backing = false;
  size_t calls{};
  std::vector<uint64_t> requests;

  explicit paimon_envelopes(duckdb::SiriusContext& context) : counters(context.physical_counters())
  {
    REQUIRE(counters);
    REQUIRE_FALSE(counters->preparation_envelope_for_testing);
    counters->preparation_envelope_for_testing = [this](auto& envelope) {
      ++calls;
      requests.insert(requests.end(), envelope.retained.begin(), envelope.retained.end());
      if (drop_backing) envelope.retained.clear();
    };
    tracking = counters->track_units.exchange(true);
  }
  ~paimon_envelopes()
  {
    counters->preparation_envelope_for_testing = {};
    counters->track_units                      = tracking;
  }
};
#endif

}  // namespace sirius::transparent::paimon_policy_test
