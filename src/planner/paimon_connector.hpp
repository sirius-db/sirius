// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include <duckdb/planner/logical_operator.hpp>

#include <memory>

namespace duckdb {
class Binder;
class BoundTableFunction;
struct FunctionData;
}  // namespace duckdb
namespace sirius::planner {
struct connector;
struct paimon_sql_request;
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
