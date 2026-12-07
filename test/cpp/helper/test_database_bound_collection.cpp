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

#include "catch.hpp"
#include "helper/database_bound_collection.hpp"

#include <duckdb.hpp>
#include <duckdb/common/exception.hpp>
#include <duckdb/common/types/column/column_data_collection.hpp>

#include <memory>
#include <optional>

TEST_CASE("database-bound collections release their blocks when the database closes",
          "[database_bound_collection][unsafe_completion]")
{
  duckdb::vector<duckdb::LogicalType> types{duckdb::LogicalType::BIGINT};
  duckdb::unique_ptr<duckdb::ColumnDataCollection> collection;
  {
    std::optional<duckdb::DuckDB> db;
    db.emplace(nullptr);
    std::optional<duckdb::Connection> con;
    con.emplace(*db);
    collection = sirius::make_database_bound_collection(*con->context, types);
    {
      // Append and scan states pin blocks; release them before the database closes.
      duckdb::DataChunk chunk;
      chunk.Initialize(duckdb::Allocator::DefaultAllocator(), types);
      duckdb::ColumnDataAppendState append;
      collection->InitializeAppend(append);
      for (int batch = 0; batch < 4; ++batch) {
        for (duckdb::idx_t row = 0; row < STANDARD_VECTOR_SIZE; ++row) {
          chunk.SetValue(0, row, duckdb::Value::BIGINT(batch * STANDARD_VECTOR_SIZE + row));
        }
        chunk.SetCardinality(STANDARD_VECTOR_SIZE);
        collection->Append(append, chunk);
        chunk.Reset();
      }
      REQUIRE(collection->Count() == 4 * STANDARD_VECTOR_SIZE);
      // Still readable while the database is open.
      duckdb::ColumnDataScanState scan;
      collection->InitializeScan(scan);
      duckdb::DataChunk read;
      collection->InitializeScanChunk(read);
      REQUIRE(collection->Scan(scan, read));
      CHECK(read.GetValue(0, 0) == duckdb::Value::BIGINT(0));
    }
    // Close the database, buffer manager included, while the collection is still alive.
    con.reset();
    db.reset();
  }
  // The result set manager released the blocks before the buffer manager went away. This read
  // path checks for that and throws; it shows the collection no longer holds the blocks, not that
  // every read entry point is safe after close.
  auto read_after_close = [&] {
    duckdb::ColumnDataScanState scan;
    collection->InitializeScan(scan);
    duckdb::DataChunk read;
    collection->InitializeScanChunk(read);
    collection->Scan(scan, read);
  };
  CHECK_THROWS_AS(read_after_close(), duckdb::ConnectionException);
  // Destroying it after the database closed is safe as well.
  collection.reset();
}
