// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "scan/paimon_test_inputs.hpp"

#include <duckdb/common/arrow/arrow.hpp>
#include <paimon/memory/memory_pool.h>
#include <paimon/read_context.h>
#include <paimon/reader/batch_reader.h>
#include <paimon/scan_context.h>
#include <paimon/table/source/data_split.h>
#include <paimon/table/source/plan.h>
#include <paimon/table/source/split_read_descriptor.h>
#include <paimon/table/source/table_read.h>
#include <paimon/table/source/table_scan.h>

#include <algorithm>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <string_view>
#include <utility>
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

struct deduplicate final : paimon::FileReaderCapabilities {
  bool SupportsMerge(paimon::MergeSpec const& spec) const override
  {
    return spec.GetMergeEngine() == paimon::MergeEngine::DEDUPLICATE;
  }
};

std::string fixture_schema(std::string const& root)
{
  load_paimon_modules();
  std::ifstream schema(root + "/schema/schema-0");
  REQUIRE(schema.good());
  return std::string((std::istreambuf_iterator<char>(schema)), {});
}

// Split metadata owns Bytes that free through a borrowed MemoryPool*. Keep the
// pool and scan in the caller until after the plan and all readers are gone.
auto fixture_scan(std::shared_ptr<paimon::MemoryPool> const& pool,
                  std::string const& root,
                  std::string const& json,
                  std::optional<int> snapshot,
                  std::map<std::string, std::string> options = {})
{
  if (snapshot) {
    options.emplace("scan.mode", "from-snapshot-full");
    options.emplace("scan.snapshot-id", std::to_string(*snapshot));
  }
  return checked(paimon::TableScan::Create(checked(paimon::ScanContextBuilder(root)
                                                     .SetTableSchema(json)
                                                     .SetOptions(options)
                                                     .WithMemoryPool(pool)
                                                     .Finish())));
}

void check_file(paimon::SimpleDataFileMeta const& meta,
                std::filesystem::path const& directory,
                std::set<std::string>& seen)
{
  auto const path = std::filesystem::path(meta.file_path);
  REQUIRE(path.parent_path() == directory);
  REQUIRE(path.filename() == meta.file_name);
  REQUIRE(std::filesystem::is_regular_file(path));
  REQUIRE(meta.file_size > 0);
  REQUIRE(std::filesystem::file_size(path) == static_cast<std::uintmax_t>(meta.file_size));
  REQUIRE(seen.insert(meta.file_path).second);
}

std::vector<row> read_fixture(std::string const& table,
                              int snapshot,
                              std::map<std::string, std::string> scan_options)
{
  auto root                                = (paimon_reference_db() / table).string();
  auto json                                = fixture_schema(root);
  std::shared_ptr<paimon::MemoryPool> pool = paimon::GetMemoryPool();
  auto scan = fixture_scan(pool, root, json, snapshot, std::move(scan_options));
  auto plan = checked(scan->CreatePlan());
  REQUIRE(plan->SnapshotId() == snapshot);
  if (plan->Splits().empty() && table != "append_basic") return {};
  if (table == "append_basic") {
    // Reverse the projection to distinguish logical positions from writer order.
    auto builder = checked(paimon::SplitReadDescriptorBuilder::Create(checked(
      paimon::ReadContextBuilder(root).SetTableSchema(json).SetReadFieldIds({1, 0}).Finish())));
    REQUIRE(builder);
    std::set<std::string> seen;
    std::vector<int64_t> counts;
    for (auto const& split : plan->Splits()) {
      auto descriptor = checked(builder->Build(split, paimon::FileReaderCapabilities{}));
      REQUIRE(descriptor.GetReadType() == paimon::SplitReadDescriptor::ReadType::RAW_FILE);
      REQUIRE_FALSE(descriptor.GetMergeReadInfo());
      for (auto const& file : descriptor.Files()) {
        check_file(file.FileMeta(), std::filesystem::path(root) / "bucket-0", seen);
        auto const& mapping = file.FieldMapping();
        REQUIRE(mapping.size() == 2);
        for (int i = 0; i < 2; ++i) {
          REQUIRE(mapping[i].source == paimon::FieldReadInfo::Source::FILE);
          REQUIRE(mapping[i].source_index == 1 - i);
        }
        REQUIRE(checked(file.ReadRowSelection()).type == paimon::RowSelection::Type::ALL);
        counts.push_back(file.FileMeta().row_count);
      }
    }
    std::sort(counts.begin(), counts.end());
    std::vector<int64_t> const expected =
      snapshot == 1 ? std::vector<int64_t>{3} : std::vector<int64_t>{1, 3};
    REQUIRE(counts == expected);
  }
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
TEST_CASE("Paimon SDK distinguishes a table without snapshots from an unknown snapshot",
          "[paimon_sdk_oracle]")
{
  auto root                                = (paimon_reference_db() / "empty_table").string();
  std::shared_ptr<paimon::MemoryPool> pool = paimon::GetMemoryPool();
  auto empty_scan = fixture_scan(pool, root, fixture_schema(root), std::nullopt);
  auto empty      = checked(empty_scan->CreatePlan());
  REQUIRE_FALSE(empty->SnapshotId());
  REQUIRE(empty->Splits().empty());

  root              = (paimon_reference_db() / "append_basic").string();
  auto missing_scan = fixture_scan(pool, root, fixture_schema(root), 999);
  auto missing      = missing_scan->CreatePlan();
  REQUIRE_FALSE(missing.ok());
  REQUIRE(missing.status().IsInvalid());
  REQUIRE(missing.status().ToString().find(
            "snapshotId 999 is out of available snapshotId range [1, 2]") != std::string::npos);
}

namespace {
void check_keyed_descriptors(
  std::string const& table, int snapshot, int buckets, int64_t expected_rows, auto check)
{
  auto root = test_project_root() / "test/cpp/integration/data/paimon_keyed/tpch.db" / table;
  auto json = fixture_schema(root.string());
  std::shared_ptr<paimon::MemoryPool> pool = paimon::GetMemoryPool();
  auto scan                                = fixture_scan(pool, root.string(), json, snapshot);
  auto plan                                = checked(scan->CreatePlan());
  REQUIRE(plan->SnapshotId() == snapshot);
  REQUIRE(plan->Splits().size() == static_cast<std::size_t>(buckets));
  auto builder = checked(
    paimon::SplitReadDescriptorBuilder::Create(checked(paimon::ReadContextBuilder(root.string())
                                                         .SetTableSchema(json)
                                                         .SetReadFieldIds({0, 1})
                                                         .Finish())));
  REQUIRE(builder);
  std::set<int> seen_buckets;
  std::set<std::string> seen_files;
  int64_t rows = 0;
  for (auto const& split : plan->Splits()) {
    auto data = dynamic_cast<paimon::DataSplit const*>(split.get());
    REQUIRE(data);
    auto const bucket = data->Bucket();
    REQUIRE(bucket >= 0);
    REQUIRE(bucket < buckets);
    REQUIRE(seen_buckets.insert(bucket).second);
    auto descriptor = checked(builder->Build(split, deduplicate{}));
    for (auto const& file : descriptor.Files()) {
      auto const& meta = file.FileMeta();
      check_file(meta, root / ("bucket-" + std::to_string(bucket)), seen_files);
      REQUIRE(meta.row_count > 0);
      REQUIRE(meta.row_count <= expected_rows - rows);
      rows += meta.row_count;
    }
    check(descriptor, *builder, split);
  }
  REQUIRE(rows == expected_rows);
}
}  // namespace

TEST_CASE("Paimon SDK exposes deletion masks at snapshot four", "[paimon_sdk_oracle]")
{
  using selection = paimon::RowSelection::Type;
  check_keyed_descriptors("history", 4, 1, 7, [](auto const& descriptor, auto&, auto const&) {
    auto const& files = descriptor.Files();
    REQUIRE(descriptor.GetReadType() == paimon::SplitReadDescriptor::ReadType::RAW_FILE);
    REQUIRE_FALSE(descriptor.GetMergeReadInfo());
    REQUIRE(files.size() == 2);
    for (auto const& file : files) {
      auto mask = checked(file.ReadRowSelection());
      REQUIRE_FALSE(mask.bitmap);
      REQUIRE((file.FileMeta().row_count == 4 || file.FileMeta().row_count == 3));
      REQUIRE(mask.type == (file.FileMeta().row_count == 4 ? selection::NONE : selection::ALL));
    }
  });
}

TEST_CASE("Paimon SDK exposes complete merge runs at snapshot three", "[paimon_sdk_oracle]")
{
  using type = paimon::SplitReadDescriptor::ReadType;
  check_keyed_descriptors(
    "mor", 3, 16, 3070, [](auto const& descriptor, auto& builder, auto const& split) {
      auto const& files = descriptor.Files();
      auto const* merge = descriptor.GetMergeReadInfo();
      REQUIRE(checked(builder.Build(split, paimon::FileReaderCapabilities{})).GetReadType() ==
              type::TABLE_READ);
      REQUIRE(descriptor.GetReadType() == type::MERGE_FILE);
      REQUIRE(merge);
      REQUIRE(merge->merge_spec.GetSequenceFieldSortOrder() == paimon::SortOrder::ASCENDING);
      REQUIRE(files.size() == 3);
      REQUIRE(merge->sections.size() == 1);
      auto const& runs = merge->sections.front().sorted_runs;
      REQUIRE(runs.size() == 3);
      std::vector<std::size_t> indices;
      for (auto const& run : runs) {
        REQUIRE(run.file_indices.size() == 1);
        indices.push_back(run.file_indices.front());
      }
      std::sort(indices.begin(), indices.end());
      REQUIRE(indices == std::vector<std::size_t>{0, 1, 2});
    });
}
}  // namespace sirius::test
