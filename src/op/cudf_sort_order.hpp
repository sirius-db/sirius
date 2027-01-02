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

#include "duckdb/common/enums/order_type.hpp"
#include "op/cudf_order_modifier.hpp"

#include <cudf/types.hpp>

namespace sirius {
namespace op {

/// Map a DuckDB ORDER BY direction to a cuDF sort order.
inline cudf::order to_cudf_order(duckdb::OrderType order_type)
{
  return order_type == duckdb::OrderType::DESCENDING ? cudf::order::DESCENDING
                                                     : cudf::order::ASCENDING;
}

/// Map a DuckDB NULLS FIRST/LAST to a cuDF null_order, honoring SQL semantics for both directions.
inline cudf::null_order to_cudf_null_order(duckdb::OrderType order_type,
                                           duckdb::OrderByNullType null_type)
{
  auto const nulls = null_type == duckdb::OrderByNullType::NULLS_FIRST ? ast::null_placement::first
                                                                       : ast::null_placement::last;
  return to_cudf_null_order(to_cudf_order(order_type), nulls);
}

/// A DuckDB ORDER BY direction and NULL placement.
struct duckdb_sort_order {
  duckdb::OrderType type;
  duckdb::OrderByNullType null_order;
};

/// The inverse of to_cudf_order() and to_cudf_null_order(): the DuckDB direction and absolute
/// NULLS FIRST/LAST that map to @p order and @p nulls.
inline duckdb_sort_order to_duckdb_order(cudf::order order, cudf::null_order nulls)
{
  bool const descending = order == cudf::order::DESCENDING;
  // cuDF's null_order is reversed for a descending column; undo the flip of to_cudf_null_order.
  bool const nulls_first = (nulls == cudf::null_order::BEFORE) != descending;
  return {descending ? duckdb::OrderType::DESCENDING : duckdb::OrderType::ASCENDING,
          nulls_first ? duckdb::OrderByNullType::NULLS_FIRST : duckdb::OrderByNullType::NULLS_LAST};
}

}  // namespace op
}  // namespace sirius
