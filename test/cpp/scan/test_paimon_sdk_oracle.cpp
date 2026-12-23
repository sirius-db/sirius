// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "scan/paimon_test_inputs.hpp"

#include <duckdb/common/arrow/arrow.hpp>
#include <paimon/memory/memory_pool.h>
#include <paimon/read_context.h>
#include <paimon/reader/batch_reader.h>
#include <paimon/scan_context.h>
#include <paimon/table/source/plan.h>
#include <paimon/table/source/table_read.h>
#include <paimon/table/source/table_scan.h>

#include <algorithm>
#include <cstring>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

namespace sirius::test {
namespace {
template <class T>
T checked(paimon::Result<T> result)
{
  if (!result.ok()) throw std::runtime_error(result.status().ToString());
  return std::move(result).value();
}

struct sdk_roots {
  paimon::BatchReader::ReadBatch pair;
  ~sdk_roots()
  {
    auto& [array, schema] = pair;
    if (array && array->release) array->release(array.get());
    if (schema && schema->release) schema->release(schema.get());
  }
};

using row = std::pair<int64_t, std::optional<__int128>>;

void append_rows(ArrowSchema const& schema, ArrowArray const& array, std::vector<row>& rows)
{
  REQUIRE(schema.format);
  REQUIRE(std::string_view(schema.format) == "+s");
  REQUIRE(schema.n_children == 3);
  REQUIRE(array.n_children == 3);
  REQUIRE(schema.children);
  REQUIRE(array.children);
  REQUIRE(array.offset == 0);
  REQUIRE(array.null_count == 0);
  REQUIRE(array.length >= 0);
  REQUIRE(array.length <= 2);
  auto column = [&](int i, std::string_view name, std::string_view format) -> ArrowArray const& {
    auto field = schema.children[i];
    auto child = array.children[i];
    REQUIRE(field);
    REQUIRE(child);
    REQUIRE(field->name);
    REQUIRE(field->format);
    REQUIRE(name == field->name);
    REQUIRE(format == field->format);
    REQUIRE_FALSE(field->dictionary);
    REQUIRE_FALSE(child->dictionary);
    REQUIRE(child->offset == 0);
    REQUIRE(child->length == array.length);
    REQUIRE(child->n_buffers == 2);
    REQUIRE(child->buffers);
    if (array.length) REQUIRE(child->buffers[1]);
    return *child;
  };
  auto const& kind   = column(0, "_VALUE_KIND", "c");
  auto const& id     = column(1, "id", "l");
  auto const& amount = column(2, "amount", "d:12,2");
  REQUIRE(kind.null_count == 0);
  REQUIRE(id.null_count == 0);
  auto bits = static_cast<uint8_t const*>(amount.buffers[0]);
  int nulls = 0;
  for (int i = 0; i < array.length; ++i) {
    REQUIRE(static_cast<int8_t const*>(kind.buffers[1])[i] == 0);
    auto& [key, value] = rows.emplace_back();
    std::memcpy(
      &key, static_cast<uint8_t const*>(id.buffers[1]) + i * sizeof(int64_t), sizeof(int64_t));
    if (!bits || (bits[i / 8] & (1u << (i % 8)))) {
      std::memcpy(&value.emplace(),
                  static_cast<uint8_t const*>(amount.buffers[1]) + i * sizeof(__int128),
                  sizeof(__int128));
    } else {
      ++nulls;
    }
  }
  REQUIRE(nulls == amount.null_count);
}

std::vector<row> read_fixture(std::string const& table,
                              int snapshot,
                              std::map<std::string, std::string> scan_options)
{
  load_paimon_modules();
  auto root = (paimon_reference_db() / table).string();
  std::ifstream schema(root + "/schema/schema-0");
  REQUIRE(schema.good());
  std::string json((std::istreambuf_iterator<char>(schema)), {});
  std::shared_ptr<paimon::MemoryPool> pool = paimon::GetMemoryPool();
  scan_options.emplace("scan.mode", "from-snapshot-full");
  scan_options.emplace("scan.snapshot-id", std::to_string(snapshot));
  auto scan = checked(paimon::TableScan::Create(checked(paimon::ScanContextBuilder(root)
                                                          .SetTableSchema(json)
                                                          .SetOptions(scan_options)
                                                          .WithMemoryPool(pool)
                                                          .Finish())));
  auto plan = checked(scan->CreatePlan());
  REQUIRE(plan->SnapshotId() == snapshot);
  if (plan->Splits().empty()) return {};
  auto read   = checked(paimon::TableRead::Create(checked(paimon::ReadContextBuilder(root)
                                                          .SetTableSchema(json)
                                                          .SetOptions({{"read.batch-size", "2"}})
                                                          .SetReadFieldIds({0, 1})
                                                          .WithMemoryPool(pool)
                                                          .EnablePrefetch(false)
                                                          .EnableMultiThreadRowToBatch(false)
                                                          .EnableLateMaterializing(false)
                                                          .SetReadAheadCacheEnabled(false)
                                                          .Finish())));
  auto reader = checked(read->CreateReader(plan->Splits()));
  struct close_reader {
    paimon::BatchReader& reader;
    ~close_reader() { reader.Close(); }
  } close{*reader};

  std::vector<row> rows;
  for (int batches = 0;; ++batches) {
    sdk_roots roots{checked(reader->NextBatch())};
    auto const& [array, schema] = roots.pair;
    if (paimon::BatchReader::IsEofBatch(roots.pair)) {
      REQUIRE_FALSE(array);
      REQUIRE_FALSE(schema);
      return rows;
    }
    REQUIRE(array);
    REQUIRE(schema);
    REQUIRE(array->release);
    REQUIRE(schema->release);
    // Bound a broken reader returning live batches forever, including zero-row batches.
    REQUIRE(batches < 8);
    append_rows(*schema, *array, rows);
  }
}
}  // namespace

TEST_CASE("Paimon SDK copies append rows at the bound snapshot before closing the reader",
          "[paimon_sdk_oracle]")
{
  int snapshot = GENERATE(1, 2);
  auto actual  = read_fixture("append_basic", snapshot, {});
  std::sort(actual.begin(), actual.end());
  std::vector<row> expected{{1, 1000}, {1, 1000}, {2, std::nullopt}};
  if (snapshot == 2) expected.emplace_back(3, 500);
  REQUIRE(actual == expected);
}

TEST_CASE("Paimon SDK optimized PK planning omits a live row at the same snapshot",
          "[paimon_sdk_oracle]")
{
  // Negative control only. Matching snapshot IDs alone cannot authorize a physical read.
  bool optimized = GENERATE(false, true);
  auto actual    = read_fixture(
    "pk_filter_history",
    2,
    {{"num-levels", "3"}, {"__paimon.internal.read-optimized", optimized ? "true" : "false"}});
  std::vector<row> expected;
  if (!optimized) expected.emplace_back(201, 5000);
  REQUIRE(actual == expected);
}
}  // namespace sirius::test
