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

#include "helper/logical_type.hpp"
#include "op/scan/lake/lake_scan_catalog.hpp"
#include "op/scan/table_scan/scan_contract.hpp"
#include "op/sirius_physical_operator.hpp"
#include "planner/substrait_scan_ranges.hpp"

#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace sirius::transparent {
class read_view_registry;
}  // namespace sirius::transparent

namespace sirius::planner {

/// The name of the table a plan reads to consume declared scan @p scan_id. The names that begin
/// with the marker function's name are reserved for it.
[[nodiscard]] std::string lake_scan_table_name(std::uint64_t scan_id);

/// How a named-table read of a plan relates to the reserved names.
enum class lake_read_form : std::uint8_t {
  ordinary,  ///< No part of the name is reserved.
  exact,     ///< The reserved name of one scan, unqualified, spelled as lake_scan_table_name().
  forbidden  ///< A reserved name in any other form: beside another part, in another letter
             ///< case, the marker function's own name, or with an id that no plan can name.
};

struct lake_named_read {
  lake_read_form form   = lake_read_form::ordinary;
  std::uint64_t scan_id = 0;  ///< Of an exact read.
};

/// Classifies the name of one named-table read. A part is reserved when it is the marker
/// function's name, or that name followed by an underscore, in any letter case. The plan's
/// consumer resolves a table by the first part of its name alone, so a name of several parts is
/// forbidden when any of them is reserved: its first part would be read as the reserved name,
/// and a later one reads as a qualified reserved name.
[[nodiscard]] lake_named_read classify_lake_read(std::span<std::string const> names) noexcept;

/// Whether @p stated is how a plan states a column of the type @p declared: the Substrait type
/// that the plan's consumer reads as that type. No Substrait type states an unsigned column.
[[nodiscard]] bool states_declared_type(named_column_type stated,
                                        sirius::logical_type const& declared) noexcept;

/// A source of a finished plan that stands for a declared scan.
struct lake_occurrence {
  std::shared_ptr<op::scan::lake::bound_declaration const> declaration;
  std::shared_ptr<transparent::read_view_registry> read_views;
  op::scan::scan_contract_id contract_id = 0;
  bool typed_empty                       = false;  ///< The source of a declaration without files.
};

/// Every source of @p plan that stands for a declared scan, in plan order.
[[nodiscard]] std::vector<lake_occurrence> collect_lake_occurrences(
  op::sirius_physical_operator const& plan);

/// For tests: replaces the first source of @p plan that stands for scan @p scan_id of
/// @p generation by a source of the same types that has no rows and stands for no scan.
/// Returns whether a source was replaced.
bool replace_lake_occurrence(duckdb::unique_ptr<op::sirius_physical_operator>& plan,
                             std::uint64_t generation,
                             std::int64_t scan_id);

}  // namespace sirius::planner
