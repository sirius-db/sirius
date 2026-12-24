// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <atomic>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

namespace duckdb_yyjson {
struct yyjson_mut_doc;
struct yyjson_mut_val;
}  // namespace duckdb_yyjson

namespace sirius::op {
class sirius_physical_operator;
namespace scan {
class gpu_ingestible;
class scan_info;
}  // namespace scan
}  // namespace sirius::op
namespace sirius::transparent {
// Exists only for an instrumented statement. Scan tasks publish their own
// actual input kind, after which the settled result supplies the output count.
struct paimon_trace {
  static void append(char const* path, char const* line);
  uint64_t query{}, execution{};
  std::atomic<uint64_t> raw{}, other{}, native{}, arrow{};
  // Installed before execution. Observers retain counters, never a plan or grant.
  std::vector<std::function<bool(duckdb_yyjson::yyjson_mut_doc*, duckdb_yyjson::yyjson_mut_val*)>>
    budgets;
  std::vector<std::string> pending_binds;
  std::atomic<std::size_t> lowered{0};
  void flush_binds();
  void consume(op::scan::gpu_ingestible const&,
               op::scan::scan_info const*,
               uint64_t rows,
               uint64_t batch_id);
  void complete(std::string const&, uint64_t, bool) const;
};
std::shared_ptr<paimon_trace> trace_of(op::sirius_physical_operator const&);
}  // namespace sirius::transparent
