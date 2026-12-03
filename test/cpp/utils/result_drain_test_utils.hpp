// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "utils/parquet_fixture_utils.hpp"
#include "utils/scoped_sirius_setting.hpp"

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/main/buffered_data/buffered_data.hpp>
#include <duckdb/main/query_result_stream.hpp>
#include <duckdb/storage/buffer/block_handle.hpp>
#include <duckdb/storage/buffer_manager.hpp>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace sirius::test {

inline void require_result_drain_parked(duckdb::QueryResult& result)
{
  auto const deadline = std::chrono::steady_clock::now() + std::chrono::seconds(30);
  while (true) {
    auto const state = result.ExecuteTask();
    INFO((result.HasError() ? result.GetError() : "success"));
    REQUIRE(state != duckdb::QueryResultState::EXECUTION_ERROR);
    REQUIRE(state != duckdb::QueryResultState::FINISHED);
    if (state == duckdb::QueryResultState::READY) break;
    REQUIRE(std::chrono::steady_clock::now() < deadline);
    if (state == duckdb::QueryResultState::BLOCKED ||
        state == duckdb::QueryResultState::NO_TASKS_AVAILABLE) {
      result.WaitForTask();
    }
  }
  // UNDECIDED parks the first source chunk before the sink copies it. A full
  // streaming buffer instead parks a unit that the sink has already copied.
  auto& buffer = result.GetBufferedData();
  REQUIRE(buffer.Lifetime() == duckdb::ResultLifetime::UNDECIDED);
  REQUIRE(buffer.WaitsOnConsumer());
  REQUIRE_FALSE(buffer.HasObservableUnit());
}

// Evicts every unpinned block, then returns the bytes of column-data blocks
// that are still loaded: those are pinned.
inline duckdb::idx_t pinned_column_data_after_eviction(duckdb::Connection& connection)
{
  auto& manager = duckdb::BufferManager::GetBufferManager(*connection.context);
  // Buffer-managed result blocks must be spillable for the eviction sweep to
  // expose missing scan pins; the probe alone is discardable without spilling.
  REQUIRE(manager.HasTemporaryDirectory());
  auto const block_size = manager.GetBlockSize();
  auto pinned           = manager.Allocate(duckdb::MemoryTag::EXTENSION, block_size);
  auto probe_pin        = manager.Allocate(duckdb::MemoryTag::EXTENSION, block_size);
  auto probe            = probe_pin.GetBlockHandle();
  probe_pin.Destroy();
  REQUIRE_FALSE(probe->GetMemory().IsUnloaded());

  // Reserving the full budget while a block is pinned must exhaust every
  // eviction queue and fail. This reserves accounting bytes, not physical
  // memory, and the failed reservation leaves the configured limit unchanged.
  auto const budget = manager.GetMaxMemory();
  bool exhausted    = false;
  try {
    manager.ReserveMemory(budget);
    manager.FreeReservedMemory(budget);
  } catch (duckdb::OutOfMemoryException const&) {
    exhausted = true;
  }
  REQUIRE(exhausted);
  REQUIRE(probe->GetMemory().IsUnloaded());

  auto const usage       = manager.GetMemoryUsageInfo();
  auto const column_data = std::find_if(usage.begin(), usage.end(), [](auto const& info) {
    return info.tag == duckdb::MemoryTag::COLUMN_DATA;
  });
  REQUIRE(column_data != usage.end());
  return column_data->size;
}

// Shared by the loadable-extension host and the ordinary integration fixture,
// so debug runs exercise the same source scans without SIRIUS_EXTENSION_PATH.
inline void check_result_drain_ownership(duckdb::Connection& connection,
                                         std::string const& mode,
                                         bool replay)
{
  CAPTURE(mode, replay);
  scoped_sirius_setting gpu(connection, "gpu_execution", false);
  scoped_sirius_setting fallback(connection, "enable_duckdb_fallback", false);
  scoped_sirius_setting injection(connection, "sirius_test_inject_transparent_gpu_error", "");
  scoped_sirius_setting threads(connection, "threads", std::uint64_t{2});
  scoped_sirius_setting buffer_size(connection, "max_streaming_buffer_size", "64KB");
  auto query = [&](std::string const& sql) {
    auto result = connection.Query(sql);
    INFO((result->HasError() ? result->GetError() : "success"));
    REQUIRE_FALSE(result->HasError());
    return result;
  };
  // Include multiple storage blocks, a partial final vector, nulls, heap
  // strings and nested data.
  scratch_dir files("result_drain");
  auto const path = files.file_literal("input.parquet");
  query(
    "COPY (SELECT i AS id, CASE WHEN i%7=0 THEN NULL ELSE "
    "repeat('payload-',64)||i::VARCHAR END AS text, [i,NULL,i+1] AS items, "
    "{'id': i, 'label': 'nested-'||i::VARCHAR} AS record "
    "FROM range(16385) t(i)) TO " +
    path + " (FORMAT PARQUET, ROW_GROUP_SIZE 2048)");
  auto const sql       = "SELECT * FROM read_parquet(" + path + ") ORDER BY id";
  auto expected_result = query(sql);
  auto expected        = expected_result->Collection().GetRows();
  REQUIRE(expected.size() == 16385);
  query("SET gpu_execution=true");
  if (replay) {
    query("SET sirius_test_inject_transparent_gpu_error='result-drain'");
    // Prove this exact query reaches the injected runtime failure. Otherwise a
    // lost injection or plan-time bypass could silently turn replay into a
    // second successful execution of a different path.
    auto rejected = connection.Query(sql);
    REQUIRE(rejected->HasError());
    REQUIRE(rejected->GetError().find("injected transparent GPU failure: result-drain") !=
            std::string::npos);
    query("SET enable_duckdb_fallback=true");
  }

  auto const idle = pinned_column_data_after_eviction(connection);
  std::vector<duckdb::unique_ptr<duckdb::DataChunk>> held;
  {
    auto submitted = connection.Submit(sql);
    REQUIRE_FALSE(submitted->HasError());
    require_result_drain_parked(*submitted);
    // The scan must pin the blocks of the parked chunk. Only the GPU result is
    // buffer-managed: CPU replay collects in memory and has nothing to pin, so
    // its cases cover the source state's lifetime and the public chunks.
    auto const parked = pinned_column_data_after_eviction(connection);
    if (replay) {
      REQUIRE(parked == idle);
    } else {
      REQUIRE(parked > idle);
    }
    if (mode == "retain") {
      submitted->Complete();
      REQUIRE_FALSE(submitted->HasError());
      while (auto chunk = submitted->Fetch())
        held.push_back(std::move(chunk));
      REQUIRE(submitted->RowCount() == expected.size());
    } else {
      duckdb::QueryResultStream<> stream(std::move(submitted));
      auto first = stream.Fetch();
      INFO((stream.HasError() ? stream.GetError() : "success"));
      REQUIRE(first);
      held.push_back(std::move(first));
      if (mode == "drain") {
        while (auto chunk = stream.Fetch())
          held.push_back(std::move(chunk));
        REQUIRE_FALSE(stream.HasError());
        REQUIRE_FALSE(stream.Fetch());
      } else if (mode == "close") {
        stream.Close();
      } else if (mode == "interrupt") {
        connection.Interrupt();
        duckdb::unique_ptr<duckdb::DataChunk> ignored;
        CHECK(stream.TryFetch(ignored) == duckdb::QueryResultState::EXECUTION_ERROR);
        CHECK(stream.HasError());
      }
      // The abandon case deliberately destroys a partially consumed stream.
    }
  }

  // Reuse the connection and overwrite source/buffer allocations before reading
  // the held chunks. Public result chunks must outlive source cleanup.
  if (replay) query("SET sirius_test_inject_transparent_gpu_error=''");
  auto next = query(sql);
  REQUIRE(next->RowCount() == expected.size());
  duckdb::idx_t row = 0;
  for (auto& chunk : held) {
    REQUIRE(chunk->ColumnCount() == expected_result->ColumnCount());
    for (duckdb::idx_t r = 0; r < chunk->size(); ++r, ++row) {
      REQUIRE(row < expected.size());
      for (duckdb::idx_t c = 0; c < chunk->ColumnCount(); ++c) {
        REQUIRE(
          duckdb::Value::DefaultValuesAreEqual(chunk->GetValue(c, r), expected[row].GetValue(c)));
      }
    }
  }
  if (mode == "drain" || mode == "retain") REQUIRE(row == expected.size());
}

}  // namespace sirius::test
