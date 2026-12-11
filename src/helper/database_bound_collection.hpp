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

#include "duckdb/common/types/column/column_data_collection.hpp"
#include "duckdb/main/client_context.hpp"

namespace sirius {

/**
 * @brief A buffer-managed collection whose blocks the database releases when it closes.
 *
 * A plan retained after unconfirmed GPU completion can outlive the database: Sirius is destroyed
 * only after DuckDB has reset its buffer manager. With this lifetime DuckDB's result set manager
 * owns the blocks and releases them before the buffer manager, so destroying the collection after
 * the database has closed is safe. Reading it after close is not supported. The collection still
 * spills through the buffer manager while the database is open.
 *
 * Use it for every collection a plan owns, including task-local collections whose segments are
 * later moved into a retained one by Combine().
 */
inline duckdb::unique_ptr<duckdb::ColumnDataCollection> make_database_bound_collection(
  duckdb::ClientContext& context, duckdb::vector<duckdb::LogicalType> types)
{
  return duckdb::make_uniq<duckdb::ColumnDataCollection>(
    context,
    std::move(types),
    duckdb::ColumnDataAllocatorType::BUFFER_MANAGER_ALLOCATOR,
    duckdb::ColumnDataCollectionLifetime::THROW_ERROR_AFTER_DATABASE_CLOSES);
}

}  // namespace sirius
