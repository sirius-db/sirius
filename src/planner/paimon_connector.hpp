// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <duckdb/planner/logical_operator.hpp>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>

namespace duckdb {
class Binder;
class BoundTableFunction;
struct FunctionData;
}  // namespace duckdb
namespace sirius::op::scan {
struct paimon_append_plan;
struct paimon_read_metadata;
enum class paimon_split_decision;
}  // namespace sirius::op::scan
namespace sirius::planner {
struct connector;
struct paimon_sql_request;
namespace testing {
using paimon_plan_hook =
  std::function<std::shared_ptr<op::scan::paimon_append_plan const>(std::size_t slot)>;
using paimon_limit_hook =
  std::function<void(std::size_t slot, uint64_t& handle_share, uint64_t& compressed_bytes)>;
using paimon_make_scan_hook = std::function<void(std::size_t slot)>;
using paimon_floor_observer =
  std::function<void(op::scan::paimon_split_decision, uint64_t device, uint64_t resident)>;
using paimon_read_observer =
  std::function<void(op::scan::paimon_read_metadata const&, op::scan::paimon_append_plan const&)>;
struct prepare_test_hooks;
// The connection and callback captures must outlive any submitted work using this scope.
struct scoped_paimon_prepare_hooks {
  explicit scoped_paimon_prepare_hooks(duckdb::ClientContext& context,
                                       paimon_plan_hook plan           = {},
                                       paimon_limit_hook limits        = {},
                                       paimon_make_scan_hook make_scan = {},
                                       uint64_t strict_device_bytes    = UINT64_MAX,
                                       paimon_floor_observer observe   = {},
                                       paimon_read_observer read       = {});
  ~scoped_paimon_prepare_hooks();
  scoped_paimon_prepare_hooks(scoped_paimon_prepare_hooks const&)            = delete;
  scoped_paimon_prepare_hooks& operator=(scoped_paimon_prepare_hooks const&) = delete;

 private:
  std::shared_ptr<prepare_test_hooks const> frame_;
};
}  // namespace testing
void admit_paimon_query(duckdb::LogicalOperator&,
                        size_t,
                        duckdb::ClientContext&,
                        bool buffered,
                        std::shared_ptr<void>,
                        std::shared_ptr<void>);
connector const* lookup_paimon(duckdb::BoundTableFunction const&,
                               duckdb::FunctionData const*,
                               duckdb::ClientContext&);
duckdb::unique_ptr<duckdb::LogicalOperator> copy_paimon_query(
  duckdb::unique_ptr<duckdb::LogicalOperator>&,
  paimon_sql_request&,
  duckdb::ClientContext&,
  duckdb::Binder&);
}  // namespace sirius::planner
