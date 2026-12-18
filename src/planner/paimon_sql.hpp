// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "planner/paimon_metadata_provider.hpp"

#include <vector>

namespace duckdb {
struct DBConfig;
class LogicalOperator;
}  // namespace duckdb

namespace sirius::planner {
void register_paimon_option(duckdb::DBConfig&);

// A request only. No source can be authorized by a setting or table function name.
struct paimon_sql_request {
  struct field {
    int32_t id;
    std::string name;
    enum class kind { bigint, decimal, unsupported } type;
  };
  struct input {
    uint64_t table_index;
    std::optional<paimon_binding> binding;
    std::vector<field> schema;
    std::vector<int32_t> field_ids;
    char const* refusal;
  };
  std::vector<input> inputs;

  static bool enabled(duckdb::ClientContext&);
  void capture(duckdb::LogicalOperator&,
               duckdb::ClientContext&,
               std::unique_ptr<paimon_metadata_provider const>&);
  void check_optimized(duckdb::LogicalOperator const&,
                       duckdb::ClientContext&,
                       paimon_metadata_provider const*);
  [[nodiscard]] std::string diagnostic() const;
};
}  // namespace sirius::planner
