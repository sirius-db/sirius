// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "planner/paimon_metadata_provider.hpp"
#include "sirius/exception.hpp"

#include <map>
#include <vector>

namespace duckdb {
struct DBConfig;
class LogicalOperator;
}  // namespace duckdb

namespace sirius::planner {
// Only a physical capability refusal before dispatch may select the original
// bound CPU plan after preparation starts. Never catch SDK or execution errors.
struct paimon_read_plan_declined final : not_implemented_exception {
  using not_implemented_exception::not_implemented_exception;
};

void register_paimon_option(duckdb::DBConfig&);

// A request only. No source can be authorized by a setting or table function name.
struct paimon_sql_request {
  // Bound native projection matching independently of the provider's byte limit.
  static constexpr size_t max_native_columns = 64;
  struct field {
    int32_t id;
    std::string name;
    bool nullable;
    enum class kind { bigint, decimal12, decimal15, unsupported } type;
    bool partition = false;
  };
  struct filter_literal {
    field::kind type{field::kind::bigint};
    int64_t unscaled{0};
    bool operator==(filter_literal const&) const = default;
  };
  struct filter_node {
    enum class op : uint8_t {
      and_op,
      or_op,
      equal,
      not_equal,
      less_than,
      less_or_equal,
      greater_than,
      greater_or_equal,
      in_list,
      not_in_list,
      is_null,
      is_not_null
    };
    op operation{op::and_op};
    int32_t field_id{-1};
    std::vector<filter_literal> literals{};
    std::vector<filter_node> children{};
    bool operator==(filter_node const&) const = default;
  };
  struct input {
    uint64_t table_index;
    std::optional<paimon_binding> binding;
    std::vector<field> schema;
    std::vector<int32_t> field_ids;
    char const* refusal;
    // Opaque inputs cannot be re-authenticated. Compare the original handle
    // within this planning attempt, without retaining or dereferencing it.
    uintptr_t opaque_bind = 0;
    std::map<int32_t, int64_t> partition_equals(duckdb::LogicalOperator const* parent) const;
    std::optional<filter_node> filter_predicate(duckdb::LogicalOperator const* parent) const;
  };
  std::vector<input> inputs;
  // Only adapter-owned diagnostics. Never expose SQL, paths or SDK errors.
  std::string copy_refusal;
  [[noreturn]] void decline_copy(char const* reason);
  // Set on the planner thread before the first native preparation request.
  bool preparation_started = false;

  static bool enabled(duckdb::ClientContext&);
  void capture(duckdb::LogicalOperator&,
               duckdb::ClientContext&,
               std::unique_ptr<paimon_metadata_provider const>&);
  void check_optimized(duckdb::LogicalOperator&,
                       duckdb::ClientContext&,
                       paimon_metadata_provider const*);
  [[nodiscard]] std::string diagnostic() const;
};
}  // namespace sirius::planner
