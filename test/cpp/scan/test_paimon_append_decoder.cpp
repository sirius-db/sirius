// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "io/bulk_read.hpp"
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/paimon/append_packed_source.hpp"
#include "op/scan/paimon/append_packing.hpp"
#include "op/scan/parquet_metadata.hpp"
#include "op/scan/sirius_gpu_scan_operator_data.hpp"
#include "scan_manager/preparation_fixture.hpp"
#include "util/env_guard.hpp"

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#ifdef SIRIUS_PAIMON_MOR
#include "op/scan/paimon/merge_admission.hpp"
#endif
#include "memory/device_transfer.hpp"
#include "op/scan/paimon/append_scan.hpp"
#include "pipeline/gpu_pipeline_task.hpp"
#include "pipeline/oom_reschedule_exception.hpp"
#include "pipeline/repository_wiring.hpp"
#include "pipeline/sirius_pipeline.hpp"
#include "scan/paimon_test_inputs.hpp"
#include "sirius/exception.hpp"
#include "utils/telemetry_utils.hpp"

#include <thrust/system/system_error.h>

#include <paimon/fs/file_system_factory.h>

#include <fstream>
#include <map>
#endif

#include <cudf/column/column_factories.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <catch.hpp>
#include <core_functions_extension.hpp>
#include <cucascade/io/cache/metadata_store.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <duckdb.hpp>
#include <parquet_extension.hpp>
#include <utils/local_ioctx.hpp>
#include <utils/tracking_local_ioctx.hpp>

#include <atomic>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <semaphore>
#include <sstream>
#include <stop_token>

namespace {
using namespace sirius::op::scan::paimon_parquet;
namespace fs = std::filesystem;
struct fixture {
  duckdb::DuckDB db{nullptr};
  duckdb::Connection con{db};
  std::string dir;
  std::shared_ptr<append_split> split =
    std::make_shared<append_split>(append_split{17,
                                                4,
                                                8,
                                                {{11, "v", 15, 2, true}, {41, "k", 0, 0, true}},
                                                {},
                                                append_split::eligibility::independent_append});
  group_limits limits{0, 1 << 20, 4 << 20, 128 << 20, 1 << 20, 64 << 20, 0, 1, 1, 4};
  std::weak_ptr<void const> lease;
  std::stop_source cancel;
  int opened{};
  int stop_on{};
  bool pressure{};
  std::optional<append_range> range;
  auto open(std::size_t first                         = 0,
            std::shared_ptr<cucascade::io::ioctx> ctx = sirius::test::make_test_local_ioctx())
  {
    return testing::prepare(
      split,
      first,
      42,
      limits,
      [&](group_size const& g) -> std::shared_ptr<void const> {
        if (pressure || !lease.expired()) return {};
        auto token = std::make_shared<group_size>(g);
        lease      = token;
        return token;
      },
      [&](std::string_view) {
        if (++opened == stop_on) cancel.request_stop();
        return ctx;
      },
      sirius::scan_manager::preparation_stop_token{cancel.get_token()},
      range);
  }

  fixture()
  {
    db.LoadStaticExtension<duckdb::CoreFunctionsExtension>();
    db.LoadStaticExtension<duckdb::ParquetExtension>();
    dir       = (fs::temp_directory_path() / "sirius-append-XXXXXX").string();
    auto name = ::mkdtemp(dir.data());
    REQUIRE(name != nullptr);
  }
  ~fixture()
  {
    std::error_code ec;
    fs::remove_all(dir, ec);
  }
  void write(int rows, std::string codec = "ZSTD", std::string key = "i%13")
  {
    auto index     = std::to_string(split->files.size());
    auto path      = (fs::path(dir) / (index + ".parquet")).string();
    auto precision = std::to_string(split->fields.front().precision);
    auto res       = con.Query(
      "COPY (SELECT " + key + " AS k, i AS unused, CASE WHEN i%5!=0 THEN (i%17-7+" + index +
      ")::DECIMAL(" + precision + ",2) END AS v FROM range(" + std::to_string(rows) +
      ") t(i)) TO " + duckdb::Value(path).ToSQLString() + " (FORMAT PARQUET, COMPRESSION " + codec +
      ", ROW_GROUP_SIZE 2048, FIELD_IDS {k:41,unused:5,v:11})");
    if (res->HasError()) { FAIL(res->GetError()); }
    split->files.push_back({path, static_cast<int64_t>(fs::file_size(path)), rows, 4});
  }
};

template <class T>
std::vector<T> download(void const* ptr, std::size_t count)
{
  std::vector<T> values(count);
  REQUIRE(cudaMemcpy(values.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
  return values;
}

void check_output(decoded_group const& batch, append_split const& split, std::size_t first)
{
  auto const& input = batch.source();
  auto view         = batch.view();
  auto v            = download<int64_t>(view.column(0).head(), view.num_rows());
  auto k            = download<int64_t>(view.column(1).head(), view.num_rows());
  REQUIRE(view.column(0).nullable());
  auto mask = download<cudf::bitmask_type>(view.column(0).null_mask(), (view.num_rows() + 31) / 32);
  int64_t pos = 0;
  for (std::size_t j = 0; j < input.charge.files; ++j) {
    auto const& file = split.files.at(first + j);
    REQUIRE(input.positions.domain()->files.at(j).identity == file.path);
    for (int64_t i = 0; i < file.row_count; ++i, ++pos) {
      bool valid = (mask.at(pos / 32) >> (pos % 32)) & 1;
      if (input.positions.resolve(pos) != std::pair{j, i} || k.at(pos) != i % 13 ||
          valid != (i % 5 != 0) ||
          (valid && v.at(pos) != (i % 17 - 7 + static_cast<int64_t>(first + j)) * 100))
        FAIL("Incorrect Paimon value or position at file " << first + j << " row " << i);
    }
  }
  REQUIRE(pos == view.num_rows());
}

TEST_CASE("Paimon append prunes physical row groups without applying the residual",
          "[scan][paimon_append][paimon_append_range]")
{
  fixture f;
  f.write(5000, "ZSTD", "NULLIF(i + 100, 2150)");
  f.range = append_range{41, 2148, 2148};
  SECTION("closed boundaries keep both neighbours")
  {
    f.range->min = 2147;
    auto group   = f.open();
    REQUIRE(group->sources.at(0).row_group_indices == std::vector<int>{0, 1});
    CHECK(group->selected_rows == 4096);
  }
  SECTION("missing, decimal, reversed and full hints do not remove groups")
  {
    f.range    = GENERATE(append_range{55, 0, 1},
                       append_range{11, 100000, 100001},
                       append_range{41, 1, 0},
                       append_range{41, 100, 5099});
    auto group = f.open();
    CHECK(group->selected_rows == 5000);
  }
  SECTION("renamed physical key and reordered projection keep source positions and NULLs")
  {
    auto& split = *f.split;
    auto writer = split.fields;
    // The retired "unused" column has values i, not i + 100.
    split.fields[1].name = "unused";
    auto& file           = split.files.front();
    file.schema_id       = 2;
    file.mapping         = {{writer[0], writer[0]}, {split.fields[1], writer[1]}};
    f.range              = append_range{41, 4100, 4100};
    auto group           = f.open();
    REQUIRE(group->sources.at(0).row_group_indices == std::vector<int>{1});
    REQUIRE(group->positions.resolve(0) == std::pair{size_t{0}, int64_t{2048}});
    rmm::cuda_stream stream;
    auto batch = decode(std::move(group), stream, cudf::get_current_device_resource_ref(), {});
    auto view  = batch->view();
    REQUIRE(view.num_rows() == 2048);
    CHECK(view.column(1).null_count() == 1);
    CHECK(download<int64_t>(view.column(1).head(), 1).front() == 2148);
  }
  SECTION("unrelated groups and files do not issue data reads")
  {
    auto bulk = GENERATE(false, true);
    f.write(5000, "ZSTD", "i+10000");
    auto ctx = std::make_shared<sirius::test::tracking_local_ioctx>(bulk);
    rmm::cuda_stream stream;
    auto mr   = cudf::get_current_device_resource_ref();
    auto read = [&](std::optional<append_range> hint, int rows, size_t groups) {
      f.range    = hint;
      auto group = f.open(0, ctx);
      REQUIRE(group->charge.rows == 10000);
      REQUIRE(group->row_groups == groups);
      auto before = ctx->counts->bytes.load();
      auto batch  = decode(std::move(group), stream, mr, {});
      REQUIRE(batch->view().num_rows() == rows);
      if (groups == 1) {
        CHECK(batch->source().positions.resolve(0) == std::pair{size_t{1}, int64_t{2048}});
        CHECK(download<int64_t>(batch->view().column(1).head(), 1).front() == 12048);
      }
      if (!groups) {
        CHECK(batch->source().projected_chunks == 0);
        CHECK(batch->view().column(0).type() == cudf::data_type{cudf::type_id::DECIMAL64, -2});
      }
      return ctx->counts->bytes.load() - before;
    };
    auto full = read(std::nullopt, 10000, 6);
    auto some = read(append_range{41, 12048, 12048}, 2048, 1);
    CHECK(some > 0);
    CHECK(some < full);
    CHECK(read(append_range{41, -5, -1}, 0, 0) == 0);
    CHECK(f.lease.expired());
  }
  SECTION("uncached footer preparation reuses the validated trailer extent without double-reading")
  {
    auto ctx   = std::make_shared<sirius::test::tracking_local_ioctx>(false);
    auto group = f.open(0, ctx);
    CHECK(ctx->counts->calls.load() == 2);
    CHECK(ctx->counts->bytes.load() == 8 + group->footer_bytes);
    group.reset();
    REQUIRE(f.lease.expired());
    auto cached = f.open(0, ctx);
    CHECK(ctx->counts->calls.load() == 3);
    CHECK(ctx->counts->bytes.load() == 16 + cached->footer_bytes);
  }
  SECTION("DV trace formatter caps large deleted_positions arrays while preserving small fixtures")
  {
    auto render = [](std::vector<uint8_t> const* bits) {
      std::ostringstream out;
      format_dv_trace_fields(out, bits);
      return out.str();
    };
    CHECK(render(nullptr) == R"(,"has_dv":false,"deleted_positions":[],"deleted_rows":0)");
    std::vector<uint8_t> small{0b10000101u};
    CHECK(render(&small) == R"(,"has_dv":true,"deleted_positions":[0,2,7],"deleted_rows":3)");
    std::vector<uint8_t> boundary(max_traced_deleted_positions / 8, 0xFFu);
    auto const exact = render(&boundary);
    CHECK(exact.find(R"("deleted_positions_truncated")") == std::string::npos);
    CHECK(exact.find(R"(,"deleted_rows":1024)") != std::string::npos);
    // 1,000,000 rows with 500,000 deletions (every even row) must stay bounded in RAM.
    std::vector<uint8_t> huge(125000, 0x55u);
    auto const capped = render(&huge);
    CHECK(capped.size() < 12000);
    CHECK(capped.find(R"(,"deleted_positions_truncated":true,"deleted_rows":500000)") !=
          std::string::npos);
  }
}

TEST_CASE("Paimon mapped append decodes writer names and synthesizes only explicit constants",
          "[scan][paimon_append][paimon_field_mapping]")
{
  sirius::util::env_guard trace{"SIRIUS_PAIMON_TRACE", "/dev/null"};
  fixture f;
  f.write(2051);
  auto& split    = *f.split;
  auto& file     = split.files.front();
  file.schema_id = 2;
  auto writer    = split.fields;
  field renamed{11, "amount", 15, 2, true}, added{17, "unused", 12, 2, true},
    dt{18, "dt", 0, 0, true};
  split.fields    = {renamed, writer[1], added, dt};
  split.partition = {{18, -42}};
  file.mapping    = {{renamed, writer[0]},
                     {writer[1], writer[1]},
                     {added, null_value{}},
                     {dt, split.partition.front()}};
  SECTION("footer order is restored before delivery")
  {
    auto group = f.open();
    REQUIRE(group->order == std::vector<size_t>{1, 0});
    rmm::cuda_stream stream;
    auto batch = decode(std::move(group), stream, cudf::get_current_device_resource_ref(), {});
    check_output(*batch, split, 0);
    auto table = batch->view();
    REQUIRE(table.num_columns() == 4);
    CHECK(table.column(2).type() == cudf::data_type{cudf::type_id::DECIMAL64, -2});
    CHECK(table.column(2).null_count() == 2051);
    CHECK(download<int64_t>(table.column(3).head(), 2051) == std::vector<int64_t>(2051, -42));
  }
  SECTION("no physical columns still verifies the footer and reads no chunks")
  {
    split.fields = {added, dt};
    file.mapping.erase(file.mapping.begin(), file.mapping.begin() + 2);
    auto group = f.open();
    CHECK(group->order.empty());
    CHECK(group->projected_chunks == 0);
    REQUIRE(group->positions.resolve(2050) == std::pair{size_t{0}, int64_t{2050}});
    rmm::cuda_stream stream;
    auto batch = decode(std::move(group), stream, cudf::get_current_device_resource_ref(), {});
    auto const& metrics = batch->source().metrics;
    CHECK(metrics.device_read_bytes == 0);
    CHECK(metrics.decode_begin.time_since_epoch().count() > 0);
    CHECK(metrics.retired >= metrics.decode_begin);
    auto table = batch->view();
    REQUIRE(table.num_columns() == 2);
    REQUIRE(table.num_rows() == 2051);
    CHECK(table.column(0).null_count() == 2051);
    CHECK(download<int64_t>(table.column(1).head(), 2051) == std::vector<int64_t>(2051, -42));
    batch.reset();
    file.row_count++;
    REQUIRE_THROWS_WITH(f.open(), "Paimon row count mismatch");
  }
  SECTION("a missing writer field must fail")
  {
    std::get<field>(file.mapping[0].from).name = "missing";
    REQUIRE_THROWS_WITH(f.open(), "Missing Paimon column");
  }
  SECTION("a late broadcast failure retires all columns and the grant")
  {
    rmm::cuda_stream stream;
    sirius::op::scan::detail::read_retirement_test_hooks hooks(
      sirius::op::scan::detail::read_checkpoint::BATCH);
    REQUIRE_THROWS_AS(decode(f.open(), stream, cudf::get_current_device_resource_ref(), {}),
                      rmm::out_of_memory);
    CHECK(hooks.checkpoint_reached);
    CHECK(f.lease.expired());
  }
}

TEST_CASE("Paimon append projects the requested order and retains file ordinals through decode",
          "[scan][paimon_append]")
{
  fixture f;
  f.write(5000);
  f.write(5017);
  f.write(2099);
  rmm::cuda_stream stream;
  for (std::size_t first = 0; first < f.split->files.size();) {
    auto batch = decode(f.open(first), stream, cudf::get_current_device_resource_ref(), {});
    REQUIRE_FALSE(f.lease.expired());
    auto const& input = batch->source();
    REQUIRE(input.charge.files == (first == 0 ? 2 : 1));
    REQUIRE(input.first_file == first);
    REQUIRE(input.split->split_index == 8);
    REQUIRE(input.positions.domain()->file_runs.size() == (first == 0 ? 6 : 2));
    check_output(*batch, *f.split, first);
    first += input.charge.files;
    batch.reset();
    REQUIRE(f.lease.expired());
  }
}

TEST_CASE("Paimon append prunes Parquet row groups and applies reader pushdown filters safely",
          "[scan][paimon_append]")
{
  fixture f;
  // 5000 monotone keys across 3 row groups ([0..2047], [2048..4095], [4096..4999]).
  f.write(5000, "ZSTD", "i");
  auto& target_file   = f.split->files.front();
  target_file.mapping = {
    {f.split->fields[0], f.split->fields[0]},
    {f.split->fields[1], f.split->fields[1]},
  };
  rmm::cuda_stream stream;

  SECTION("point equality prunes non-matching row groups and filters remaining rows via cuDF")
  {
    target_file.pushdown_filter =
      filter_node{filter_node::op::equal, 41, {{filter_literal::kind::bigint, 4200}}, {}};
    auto prepared = f.open(0);
    REQUIRE(prepared->row_groups == 1);
    REQUIRE(prepared->selected_rows == 904);
    REQUIRE(prepared->sources.front().row_group_indices == std::vector<cudf::size_type>{2});
    REQUIRE(prepared->positions.domain()->file_runs.size() == 1);
    CHECK(prepared->positions.domain()->file_runs.front().first == 4096);
    CHECK(prepared->positions.domain()->file_runs.front().count == 904);

    auto batch = decode(std::move(prepared), stream, cudf::get_current_device_resource_ref(), {});
    stream.synchronize();
    REQUIRE(batch->view().num_rows() == 1);
    auto keys = download<int64_t>(batch->view().column(1).head(), 1);
    CHECK(keys == std::vector<int64_t>{4200});
    batch.reset();
    REQUIRE(f.lease.expired());
  }

  SECTION("out-of-range filter prunes all row groups without data-page decode")
  {
    target_file.pushdown_filter =
      filter_node{filter_node::op::greater_than, 41, {{filter_literal::kind::bigint, 99999}}, {}};
    auto prepared = f.open(0);
    CHECK(prepared->row_groups == 0);
    CHECK(prepared->selected_rows == 0);
    auto batch = decode(std::move(prepared), stream, cudf::get_current_device_resource_ref(), {});
    stream.synchronize();
    CHECK(batch->view().num_rows() == 0);
    CHECK(batch->view().num_columns() == 2);
    batch.reset();
    REQUIRE(f.lease.expired());
  }

  SECTION("compound DECIMAL64 + IS NULL filter skips cuDF null-stats hazard without crashing")
  {
    target_file.pushdown_filter = filter_node{
      filter_node::op::and_op,
      -1,
      {},
      {
        filter_node{
          filter_node::op::greater_or_equal, 41, {{filter_literal::kind::bigint, 4990}}, {}},
        filter_node{filter_node::op::is_null, 11, {}, {}},
      }};
    auto prepared = f.open(0);
    REQUIRE(prepared->row_groups == 1);
    auto batch = decode(std::move(prepared), stream, cudf::get_current_device_resource_ref(), {});
    stream.synchronize();
    // Reader filter keeps k >= 4990 (10 rows: 4990..4999) while leaving IS NULL for residual.
    CHECK(batch->view().num_rows() == 10);
    batch.reset();
    REQUIRE(f.lease.expired());
  }
}

TEST_CASE("Paimon append reads the name-bound fixed decimal fixture only with explicit mapping",
          "[scan][paimon_append]")
{
  fixture f;
  f.split->fields = {{0, "id", 0, 0, false}, {1, "amount", 12, 2, true}};
  auto dir        = fs::path(__FILE__).parent_path().parent_path() /
             "integration/data/paimon_conformance/warehouse/reference.db/append_basic/bucket-0";
  for (auto const& [name, rows] : std::vector<std::pair<std::string, int>>{
         {"data-d4e61164-1465-4a7e-9d93-a24709c43615-0.parquet", 3},
         {"data-0e37a213-7502-41ca-a735-1ce737074985-0.parquet", 1}}) {
    auto path = fs::absolute(dir / name);
    f.split->files.push_back({path.string(), static_cast<int64_t>(fs::file_size(path)), rows, 4});
  }
  REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  f.split->binding = append_split::mapping::same_schema_names;
  rmm::cuda_stream stream;
  auto ctx = sirius::test::make_test_local_ioctx();
  sirius::io::bulk_read_registration registration;
  bool const prepare_bulk = GENERATE(false, true);
  bool const decode_bulk  = GENERATE(false, true);
  CAPTURE(prepare_bulk, decode_bulk);
  if (prepare_bulk) registration = sirius::io::bulk_read_registration(*ctx);
  auto group = f.open(0, ctx);
  REQUIRE(prefers_bulk_materialize(group->sources, group->options) == prepare_bulk);
  if (!decode_bulk)
    registration.reset();
  else if (!prepare_bulk)
    registration = sirius::io::bulk_read_registration(*ctx);
  REQUIRE(prefers_bulk_materialize(group->sources, group->options) == decode_bulk);
  auto batch = decode(std::move(group), stream, cudf::get_current_device_resource_ref(), {});
  auto view  = batch->view();
  auto ids   = download<int64_t>(view.column(0).head(), 4);
  REQUIRE(ids == std::vector<int64_t>({1, 1, 2, 3}));
  auto amount = download<int64_t>(view.column(1).head(), 4);
  REQUIRE(amount[0] == 1000);
  REQUIRE(amount[1] == 1000);
  REQUIRE(amount[3] == 500);
  REQUIRE(view.column(1).nullable());
  REQUIRE((download<cudf::bitmask_type>(view.column(1).null_mask(), 1)[0] & 15) == 11);
}

TEST_CASE("Paimon append reads decimal precision endpoints with nullable BIGINT",
          "[scan][paimon_append]")
{
  fixture f;
  f.split->fields.front().precision = GENERATE(10, 18);
  CAPTURE(f.split->fields.front().precision);
  f.write(3, "ZSTD", "NULLIF(i, 1)");
  rmm::cuda_stream stream;
  auto batch = decode(f.open(), stream, cudf::get_current_device_resource_ref(), {});
  auto view  = batch->view();
  REQUIRE(view.num_rows() == 3);
  auto k = view.column(1);
  REQUIRE(k.null_count() == 1);
  REQUIRE((download<cudf::bitmask_type>(k.null_mask(), 1)[0] & 7) == 5);
  REQUIRE(download<int64_t>(k.head(), 3)[2] == 2);
  auto cents = download<int64_t>(view.column(0).head(), 3);
  REQUIRE(cents[1] == -600);
  REQUIRE(cents[2] == -500);
}

TEST_CASE("Paimon append bounds projected workspace across files and row groups",
          "[scan][paimon_append]")
{
  fixture f;
  f.write(5000);
  f.write(5017);
  f.split->projection_count = 1;
  uint64_t projected        = 0;
  {
    auto group = f.open();
    for (auto const& src : group->sources) {
      REQUIRE(src.metadata->row_groups.size() > 1);
      for (auto const& rg : src.metadata->row_groups) {
        // DuckDB wrote k, unused, v. Only v was requested.
        auto const& v = rg.columns.at(2).meta_data;
        REQUIRE(v.path_in_schema.at(0) == "v");
        projected += v.total_uncompressed_size;
      }
    }
  }
  REQUIRE(f.lease.expired());
  f.limits.workspace_bytes = projected - 1;
  REQUIRE_THROWS_AS(f.open(), std::length_error);
  REQUIRE(f.lease.expired());
  f.limits.workspace_bytes = projected;
  auto exact               = f.open();
  REQUIRE(exact->charge.files == 2);
  REQUIRE(exact->buffer_limit + projected == exact->charge.decode_bytes());
}

TEST_CASE(
  "Paimon uring checks projected chunk bounds even when it drops "
  "prefetch hints",
  "[scan][paimon_append][paimon_chunk_bounds]")
{
  using sirius::op::scan::parquet_metadata;
  fixture f;
  f.write(5000);
  f.split->projection_count = 1;
  auto ctx                  = sirius::test::make_test_local_ioctx();
  auto const bytes          = f.split->files.front().file_size;
  auto seed                 = f.open(0, ctx);
  auto const& source        = seed->sources.at(0).datasource;
  REQUIRE(ctx->type() == cucascade::io::io_context_type::uring);
  auto proof = std::dynamic_pointer_cast<parquet_metadata>(source->metadata());
  REQUIRE(proof);
  auto meta = std::make_shared<cudf::io::parquet::FileMetaData>(*proof->file_metadata());
  REQUIRE(meta->row_groups.size() >= 2);
  auto& first = meta->row_groups.front().columns.at(2).meta_data;
  auto& last  = meta->row_groups.back().columns.at(2).meta_data;
  REQUIRE(last.path_in_schema.at(0) == "v");
  auto publish = [&] {
    REQUIRE(ctx->metadata_store().invalidate(source->get_io_object().object_path()));
    REQUIRE(
      source->store_metadata(std::make_shared<parquet_metadata>(meta,
                                                                proof->footer_byte_len(),
                                                                proof->encryption_evidence,
                                                                proof->original_schema,
                                                                proof->arrow_schema,
                                                                proof->original_logical_annotations,
                                                                proof->built_for_identity,
                                                                proof->original_required_fields)));
    seed.reset();
    REQUIRE(f.lease.expired());
  };
  SECTION("missing statistics keep only the uncertain group for a disjoint interval")
  {
    f.split->projection_count.reset();
    f.range                                                   = append_range{41, -10, -1};
    meta->row_groups.at(1).columns.at(0).meta_data.statistics = {};
    publish();
    auto input = f.open(0, ctx);
    REQUIRE(input->sources.at(0).metadata.get() == meta.get());
    CHECK(input->sources.at(0).row_group_indices == std::vector<int>{1});
  }
  SECTION("unordered groups that each contain a match all survive")
  {
    f.split->projection_count.reset();
    f.range = append_range{41, 5, 5};
    publish();
    CHECK(f.open(0, ctx)->selected_rows == 5000);
  }
  SECTION("pruning cannot hide a malformed column chunk")
  {
    f.split->projection_count.reset();
    f.range                      = append_range{41, -10, -1};
    last.total_uncompressed_size = 0;
    publish();
    REQUIRE_THROWS_AS(f.open(0, ctx), std::invalid_argument);
    CHECK(f.lease.expired());
  }
  SECTION("dictionary starts the range and unused columns are not charged")
  {
    last.data_page_offset                                                 = bytes - 1;
    last.dictionary_page_offset                                           = bytes - 16;
    last.total_compressed_size                                            = 16;
    meta->row_groups.back().columns.at(1).meta_data.total_compressed_size = bytes;
    publish();
    auto input = f.open(0, ctx);
    REQUIRE(input->sources.at(0).metadata.get() == meta.get());
    REQUIRE(input->fadvise_hints().size() == 1);
    REQUIRE(input->fadvise_hints().front().ranges.empty());
  }
  SECTION("chunk overlapping leading PAR1 magic falls back to full range check")
  {
    first.dictionary_page_offset = 0;
    first.data_page_offset       = 2;
    first.total_compressed_size  = bytes;
    publish();
    REQUIRE_THROWS_WITH(f.open(0, ctx), "Paimon byte range outside file");
  }
  SECTION("missing projection links must not bypass the reader")
  {
    meta->schema.front().children_idx.clear();
    publish();
    REQUIRE_THROWS_WITH(f.open(0, ctx), Catch::Matchers::ContainsSubstring("No columns selected"));
  }
  SECTION("last chunk extends past EOF without a dictionary")
  {
    enum class selection { full, none, first_only };
    auto read = GENERATE(selection::full, selection::none, selection::first_only);
    if (read != selection::full) {
      f.split->projection_count.reset();
      f.range = append_range{41, -10, -1};
      if (read == selection::first_only)
        meta->row_groups.front().columns.at(0).meta_data.statistics = {};
    }
    last.dictionary_page_offset = 0;
    last.data_page_offset       = bytes - 1;
    last.total_compressed_size  = 2;
    publish();
    REQUIRE_THROWS_WITH(f.open(0, ctx), "Paimon byte range outside file");
  }
  SECTION("individually valid ranges exceed the file budget together")
  {
    first.dictionary_page_offset = last.dictionary_page_offset = 0;
    first.data_page_offset = last.data_page_offset = 4;
    first.total_compressed_size = last.total_compressed_size = bytes / 2 + 1;
    publish();
    REQUIRE_THROWS_WITH(f.open(0, ctx), "Paimon byte range outside file");
  }
  REQUIRE(f.lease.expired());
}

TEST_CASE("Paimon append measures decode allocations and enforces the output grant",
          "[scan][paimon_append]")
{
  fixture f;
  f.write(5000);
  f.write(5017);
  rmm::cuda_stream stream;
  using clock           = std::chrono::steady_clock;
  auto const start      = clock::now();
  auto group            = f.open();
  auto const ready      = clock::now();
  auto const grant      = group->buffer_limit;
  auto const budget     = group->charge.decode_bytes();
  auto const full_grant = group->granted_device;
  uint64_t chunks       = 0;
  for (auto const& src : group->sources)
    for (auto const& rg : src.metadata->row_groups)
      for (auto const i : {0, 2})
        chunks += rg.columns.at(i).meta_data.total_compressed_size;
  REQUIRE(chunks > 0);
  REQUIRE(chunks <= group->charge.compressed_bytes);
  REQUIRE(grant < budget);
  auto mr = cudf::get_current_device_resource_ref();
  SECTION("insufficient output space cannot borrow workspace")
  {
    namespace detail = sirius::op::scan::detail;
    detail::read_retirement_test_hooks hooks(detail::read_checkpoint::BATCH);
    group->buffer_limit = 1;
    REQUIRE_THROWS_AS(decode(std::move(group), stream, mr, {}), rmm::out_of_memory);
    REQUIRE_FALSE(hooks.checkpoint_reached);
    REQUIRE(f.lease.expired());
  }
  SECTION("retained output cannot borrow compressed space")
  {
    // Leave enough transient room to read but only one byte for the result.
    group->charge.compressed_bytes = grant - 1;
    REQUIRE_THROWS_WITH(decode(std::move(group), stream, mr, {}),
                        Catch::Matchers::ContainsSubstring("Paimon output exceeds group grant"));
    REQUIRE(f.lease.expired());
  }
  SECTION("successful read")
  {
    // Test only. Count both allocations routed through the explicit
    // resource and cuDF scratch on the current device, without double counting.
    cuda::mr::any_resource<cuda::mr::device_accessible> const upstream{mr};
    rmm::mr::statistics_resource_adaptor total{upstream};
    rmm::mr::statistics_resource_adaptor handed{
      cuda::mr::any_resource<cuda::mr::device_accessible>{::cuda::mr::device_resource_ref{total}}};
    struct restore_device {
      cuda::mr::any_resource<cuda::mr::device_accessible> previous;
      ~restore_device() { cudf::set_current_device_resource(std::move(previous)); }
    } restore{cudf::set_current_device_resource(::cuda::mr::device_resource_ref{total})};
    auto const begin = clock::now();
    auto batch      = decode(std::move(group), stream, ::cuda::mr::device_resource_ref{handed}, {});
    auto const end  = clock::now();
    auto const peak = total.get_bytes_counter().peak;
    auto const supplied = handed.get_bytes_counter().peak;
    std::cout << "paimon_append prepare_ns="
              << std::chrono::duration_cast<std::chrono::nanoseconds>(ready - start).count()
              << " read_decode_join_ns="
              << std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count()
              << " projected_compressed_bytes=" << chunks << " explicit_mr_peak=" << supplied
              << " observed_device_peak=" << peak << " decode_budget=" << budget
              << " device_grant=" << full_grant << '\n';
    REQUIRE(supplied > 0);
    REQUIRE(static_cast<uint64_t>(supplied) <= grant);
    REQUIRE(peak >= supplied);
    REQUIRE(static_cast<uint64_t>(peak) <= budget);
    check_output(*batch, *f.split, 0);
    batch.reset();
    REQUIRE(handed.get_bytes_counter().value == 0);
    REQUIRE(f.lease.expired());
  }
}

TEST_CASE("Paimon append rejects mismatched footer evidence and returns its grant",
          "[scan][paimon_append]")
{
  fixture f;
  f.write(5000);
  auto& field = f.split->fields.front();
  auto& file  = f.split->files.front();
  SECTION("missing")
  {
    field.name = "absent";
    REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  }
  SECTION("wrong ID")
  {
    field.id = 7;
    REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  }
  SECTION("scale")
  {
    field.scale = 1;
    REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  }
  SECTION("required")
  {
    field.nullable = false;
    REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  }
  SECTION("rows")
  {
    --file.row_count;
    REQUIRE_THROWS_AS(f.open(), std::runtime_error);
  }
  SECTION("size")
  {
    --file.file_size;
    REQUIRE_THROWS_AS(f.open(), std::runtime_error);
  }
  SECTION("codec")
  {
    f.write(2048, "GZIP");
    REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  }
  SECTION("timestamp annotation")
  {
    f.write(100, "ZSTD", "TIMESTAMP '2024-01-01'");
    REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  }
  SECTION("unsigned annotation")
  {
    f.write(100, "ZSTD", "i::UBIGINT");
    REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  }
  SECTION("footer")
  {
    f.limits.footer_bytes_per_file = 1;
    REQUIRE_THROWS_AS(f.open(), std::length_error);
  }
  SECTION("pressure")
  {
    f.pressure = true;
    REQUIRE_THROWS_AS(f.open(), std::system_error);
    REQUIRE(f.opened == 0);
  }
  SECTION("cancel between files")
  {
    f.write(2111);
    f.write(2150);
    f.limits.handle_share = 6;
    f.stop_on             = 2;
    REQUIRE_THROWS_AS(f.open(), std::system_error);
    REQUIRE(f.opened == 2);
  }
  REQUIRE(f.lease.expired());
}

TEST_CASE("Paimon append releases file handles with a shared uring cache",
          "[scan][paimon_append][paimon_cached_files]")
{
  fixture f;
  f.write(64);
  auto const seed = f.split->files.front();
  // More distinct opens than a 1024-FD process can retain, even for one FD per file.
  for (int i = 1; i < 1024; ++i) {
    auto copy = seed;
    copy.path = (fs::path(f.dir) / (std::to_string(i) + ".parquet")).string();
    fs::copy_file(seed.path, copy.path);
    f.split->files.push_back(std::move(copy));
  }

  cucascade::memory::reservation_manager_configurator builder;
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(2ULL << 30)
    .set_reservation_fraction_per_gpu(0.75)
    .set_per_numa_region_capacity(256ULL << 20)
    .set_host_pool_features(1ULL << 20, 16, 1)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(1.0);
  cucascade::memory::memory_reservation_manager memory(builder.build());
  auto ctx = sirius::test::make_test_local_ioctx();
  cucascade::io::cache::config config;
  config.mode = cucascade::io::cache::cache_mode::cucs;
  config.apply_mode();
  ctx->initialize_cache(memory, config, nullptr);
  REQUIRE(ctx->uses_fs_cache());

  // A generation can outlive the datasource and keep the underlying file open.
  std::vector<std::weak_ptr<cucascade::io::io_object const>> opened;
  for (std::size_t i = 0; i < f.split->files.size(); i += 2) {
    INFO(i);
    std::shared_ptr<prepared_group> group = f.open(i, ctx);
    REQUIRE(group->sources.size() == 2);
    for (auto const& source : group->sources) {
      opened.push_back(source.datasource->get_io_object().weak_from_this());
      REQUIRE_FALSE(opened.back().expired());
    }
    sirius::op::scan::scan_operator_input input(std::move(group), nullptr, 0, 0);
  }
  // Join reactor completions before checking, but keep the cache alive.
  ctx->shutdown();
  REQUIRE(ctx->uses_fs_cache());
  REQUIRE(f.lease.expired());
  REQUIRE(opened.size() == 1024);
  for (auto const& handle : opened)
    REQUIRE(handle.expired());
}

TEST_CASE("Paimon append waits for the previous output and reopens after a later file fails",
          "[scan][paimon_append]")
{
  fixture f;
  f.write(5000);
  f.write(2111);
  f.limits.handle_share = 2;
  auto ctx              = sirius::test::make_test_local_ioctx();
  rmm::cuda_stream stream;
  auto read = [&](size_t first) {
    return decode(f.open(first, ctx), stream, cudf::get_current_device_resource_ref(), {});
  };
  auto output = read(0);
  check_output(*output, *f.split, 0);
  try {
    read(1);
    FAIL("Second group bypassed the single live grant");
  } catch (std::system_error const& e) {
    REQUIRE(e.code() == std::errc::resource_unavailable_try_again);
  }
  REQUIRE(f.opened == 1);
  output.reset();
  REQUIRE(f.lease.expired());

  auto const& path = f.split->files[1].path;
  fs::copy_file(path, path + ".original");
  fs::resize_file(path, 12);
  REQUIRE_THROWS_WITH(read(1), "Paimon file size or trailer mismatch");
  REQUIRE(f.lease.expired());

  fs::rename(path + ".original", path);
  for (size_t i = 0; i < f.split->files.size(); ++i) {
    auto reopened = read(i);
    REQUIRE(reopened->source().first_file == i);
    REQUIRE(reopened->source().charge.files == 1);
    check_output(*reopened, *f.split, i);
  }
  REQUIRE(f.lease.expired());
}

// Request cancellation from inside cuDF materialization, after decode's entry checks.
struct cancel_on_allocation {
  ::cuda::mr::device_resource_ref upstream;
  std::stop_source stop;

  void* allocate(::cuda::stream_ref stream, std::size_t bytes, std::size_t alignment)
  {
    auto* ptr = upstream.allocate(stream, bytes, alignment);
    stop.request_stop();
    return ptr;
  }
  void deallocate(::cuda::stream_ref stream,
                  void* p,
                  std::size_t bytes,
                  std::size_t alignment) noexcept
  {
    upstream.deallocate(stream, p, bytes, alignment);
  }
  void* allocate_sync(std::size_t bytes, std::size_t alignment)
  {
    auto* ptr = upstream.allocate_sync(bytes, alignment);
    stop.request_stop();
    return ptr;
  }
  void deallocate_sync(void* p, std::size_t bytes, std::size_t alignment) noexcept
  {
    upstream.deallocate_sync(p, bytes, alignment);
  }
  friend void get_property(cancel_on_allocation const&, ::cuda::mr::device_accessible) noexcept {}
  bool operator==(cancel_on_allocation const& other) const noexcept { return stop == other.stop; }
};

TEST_CASE("Paimon append reads uring files on demand and retires cancelled groups",
          "[scan][paimon_append]")
{
  fixture f;
  f.write(5000);
  f.write(2111);
  rmm::cuda_stream stream;
  auto group = f.open();
  REQUIRE(group->charge.files == 2);
  REQUIRE(group->fadvise_hints().size() == 2);
  REQUIRE(group->datasources().size() == 2);
  for (size_t i = 0; i < 2; ++i) {
    auto const& source = group->sources.at(i).datasource;
    REQUIRE(source != nullptr);
    REQUIRE(group->datasources()[i] == source);
    REQUIRE(group->fadvise_hints()[i].datasource == source);
    REQUIRE(group->fadvise_hints()[i].ranges.empty());
  }
  std::weak_ptr<cucascade::io::datasource> file = group->sources.front().datasource;
  cancel_on_allocation mr{cudf::get_current_device_resource_ref(), {}};
  auto read = [&] {
    return decode(std::move(group),
                  stream,
                  ::cuda::mr::device_resource_ref{mr},
                  sirius::scan_manager::preparation_stop_token{mr.stop.get_token()});
  };
  SECTION("joined")
  {
    try {
      read();
      FAIL("Cancelled group reached the consumer");
    } catch (std::system_error const& e) {
      REQUIRE(e.code() == std::errc::operation_canceled);
    }
  }
  SECTION("failed join retains the files and grant despite cancellation")
  {
    namespace detail = sirius::op::scan::detail;
    detail::read_retirement_test_hooks hooks(std::nullopt, true);
    REQUIRE_THROWS_AS(read(), sirius::unjoined_gpu_work);
    REQUIRE(hooks.retained.get<decoded_group>() != nullptr);
    REQUIRE_FALSE(file.expired());
    REQUIRE_FALSE(f.lease.expired());
  }
  REQUIRE(mr.stop.stop_requested());
  REQUIRE(file.expired());
  REQUIRE(f.lease.expired());
  auto batch = decode(f.open(), stream, mr.upstream, {});
  REQUIRE(batch->view().num_rows() == 7111);
}

TEST_CASE("Paimon append drains late failure before returning capacity and reopening",
          "[scan][paimon_append]")
{
  fixture f;
  f.write(5000);
  rmm::cuda_stream stream;
  auto read = [&] { return decode(f.open(), stream, cudf::get_current_device_resource_ref(), {}); };
  {
    namespace detail = sirius::op::scan::detail;
    detail::read_retirement_test_hooks hooks(detail::read_checkpoint::BATCH);
    REQUIRE_THROWS_AS(read(), rmm::out_of_memory);
    REQUIRE(hooks.checkpoint_reached);
    REQUIRE(f.lease.expired());
  }
  {
    namespace detail = sirius::op::scan::detail;
    detail::read_retirement_test_hooks hooks(detail::read_checkpoint::BATCH, true);
    REQUIRE_THROWS_AS(read(), sirius::unjoined_gpu_work);
    REQUIRE(hooks.retained.get<decoded_group>() != nullptr);
    REQUIRE_FALSE(f.lease.expired());
  }
  REQUIRE(f.lease.expired());
  REQUIRE(read()->view().num_rows() == 5000);
}
}  // namespace

TEST_CASE("Paimon append checks all field IDs against the complete same-schema mapping",
          "[scan][paimon_append]")
{
  fixture f;
  auto& s            = *f.split;
  s.binding          = append_split::mapping::same_schema_names;
  s.fields           = {{1, "amount", 0, 0, true}, {0, "id", 0, 0, true}};
  s.projection_count = 1;
  auto write         = [&](std::string const& ids) {
    auto path = (fs::path(f.dir) / "numbered.parquet").string();
    auto res  = f.con.Query(
      "COPY (SELECT * FROM (VALUES (8::BIGINT, 2::BIGINT), (NULL, NULL)) t(id, amount)) TO " +
      duckdb::Value(path).ToSQLString() + " (FORMAT PARQUET, FIELD_IDS " + ids + ")");
    if (res->HasError()) { FAIL(res->GetError()); }
    s.files.push_back({path, static_cast<int64_t>(fs::file_size(path)), 2, s.schema_id});
  };
  SECTION("reverse projection")
  {
    s.projection_count = 2;
    write("{id:0, amount:1}");
    rmm::cuda_stream stream;
    auto batch = decode(f.open(), stream, cudf::get_current_device_resource_ref(), {});
    auto view  = batch->view();
    REQUIRE(view.num_rows() == 2);
    REQUIRE(view.num_columns() == 2);
    REQUIRE(download<int64_t>(view.column(0).head(), 1)[0] == 2);
    REQUIRE(download<int64_t>(view.column(1).head(), 1)[0] == 8);
  }
  SECTION("only amount")
  {
    write("{id:0, amount:1}");
    REQUIRE(f.open()->estimated_working_set_bytes() == 2 * sizeof(int64_t));
  }
  auto reject = [&](char const* reason, std::string const& ids) {
    DYNAMIC_SECTION(reason)
    {
      write(ids);
      REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
      REQUIRE(f.lease.expired());
    }
  };
  reject("wrong unselected ID", "{id:2, amount:1}");
  reject("swapped IDs", "{id:1, amount:0}");
  reject("missing unselected ID", "{amount:1}");
  reject("missing selected ID", "{id:0}");
}

TEST_CASE("Partition columns may be stored or omitted but never decoded as data",
          "[scan][paimon_append]")
{
  fixture f;
  f.write(4);
  auto& split            = *f.split;
  split.projection_count = 2;
  split.fields.push_back({5, "unused", 0, 0, true});
  auto check_data_only = [&] {
    auto group          = f.open(0);
    auto const& columns = group->sources.at(0).metadata->row_groups.at(0).columns;
    REQUIRE(group->projected_chunks == uint64_t(columns.at(0).meta_data.total_uncompressed_size +
                                                columns.at(2).meta_data.total_uncompressed_size));
  };
  SECTION("stored")
  {
    split.partition = {{5, 10}};
    check_data_only();
  }
  SECTION("omitted")
  {
    split.fields.push_back({6, "p", 0, 0, true});
    split.partition = {{6, std::nullopt}};
    check_data_only();
  }
  SECTION("stored with wrong ID")
  {
    split.fields.back().id = 6;
    split.partition        = {{6, 10}};
    REQUIRE_THROWS_AS(f.open(0), std::invalid_argument);
  }
  SECTION("physical projection includes a partition")
  {
    split.partition        = {{5, 10}};
    split.projection_count = 3;
    REQUIRE_THROWS_AS(f.open(0), std::invalid_argument);
  }
}

TEST_CASE("Paimon append verifies every unnumbered column before decoding a projection",
          "[scan][paimon_append]")
{
  fixture f;
  auto& s            = *f.split;
  s.snapshot_id      = 1;
  s.schema_id        = 0;
  s.split_index      = 0;
  s.fields           = {{1, "amount", 12, 2, true}, {0, "id", 0, 0, false}};
  s.binding          = append_split::mapping::same_schema_names;
  s.projection_count = 1;
  auto path =
    fs::absolute(fs::path(__FILE__).parent_path().parent_path() /
                 "integration/data/paimon_conformance/warehouse/reference.db/append_basic/bucket-0/"
                 "data-d4e61164-1465-4a7e-9d93-a24709c43615-0.parquet");
  s.files.push_back({path.string(), static_cast<int64_t>(fs::file_size(path)), 3, s.schema_id});
  auto require_rejection = [&] {
    REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
    REQUIRE(f.lease.expired());
  };
  SECTION("omitted metadata")
  {
    s.fields.pop_back();
    require_rejection();
  }
  SECTION("unselected required column")
  {
    s.fields.back().nullable = true;
    require_rejection();
  }
  SECTION("selected optional column")
  {
    s.fields.front().nullable = false;
    require_rejection();
  }
  SECTION("unselected spelling")
  {
    s.fields.back().name = "ID";
    require_rejection();
  }
  SECTION("only amount reaches the output")
  {
    rmm::cuda_stream stream;
    auto group = f.open();
    REQUIRE(group->estimated_working_set_bytes() == 3 * sizeof(int64_t));
    REQUIRE(group->charge.device_bytes > group->estimated_working_set_bytes());
    auto result = decode(std::move(group), stream, cudf::get_current_device_resource_ref(), {});
    auto v      = result->view();
    REQUIRE(v.num_columns() == 1);
    REQUIRE(v.num_rows() == 3);
    auto c = v.column(0);
    REQUIRE(c.type() == cudf::data_type(cudf::type_id::DECIMAL64, -2));
    REQUIRE(c.nullable());
    REQUIRE((download<cudf::bitmask_type>(c.null_mask(), 1)[0] & 7) == 3);
    auto cents = download<int64_t>(c.head(), 3);
    REQUIRE(cents[0] == 1000);
    REQUIRE(cents[1] == 1000);
  }
}

namespace {
namespace prep = sirius::test::preparation;
namespace sm   = sirius::scan_manager;
using namespace std::chrono_literals;

// Model only the external query budget. Jobs, publication, file I/O and
// materialization use the actual coordinator, connector and decoder.
struct scheduled_scan {
  std::atomic<int> capacity{1}, live{}, opened{}, denied{};
  std::counting_semaphore<> published{0};
  std::binary_semaphore pressure{0};
  bool relabel = false;
  std::function<void(std::string_view)> before_open;
  std::function<void(size_t)> before_settle;
  std::atomic<size_t> starts{}, finishes{};
  uint64_t max_h{}, max_g{}, window_host{};
  std::exception_ptr reserve_error;
  std::atomic<int> claims{};
  std::atomic<uint64_t> requested_device{};
  std::atomic<size_t> requested_files{};
  std::optional<sm::stop_reason> first_stop;
  sm::preparation_wakeup wake;
  std::shared_ptr<prep::sink> out = std::make_shared<prep::sink>();
  prep::fixture runner;
  struct grant {
    scheduled_scan& scan;
    explicit grant(scheduled_scan& s) : scan(s) { ++scan.live; }
    ~grant()
    {
      --scan.live;
      scan.wake();
    }
  };

  void start(group_limits limits,
             std::vector<std::shared_ptr<append_split const>> splits,
             std::function<void(int)> on_open = {},
             bool observe_stop                = false,
             keyed_read keyed                 = {},
             bool packed                      = false)
  {
    auto reserve = [this](group_size const& g) -> std::shared_ptr<void const> {
      ++claims;
      requested_device = g.device_bytes;
      requested_files  = g.files;
      if (reserve_error) std::rethrow_exception(reserve_error);
      if (!g.host_bytes || !g.device_bytes) throw std::logic_error("Missing charge");
      if (live >= capacity) {
        if (++denied == 1) pressure.release();
        return {};
      }
      return std::make_shared<grant>(*this);
    };
    auto bind = [this](auto w) { wake = std::move(w); };
    auto resolve =
      [this, ctx = sirius::test::make_test_local_ioctx(), on_open](std::string_view path) {
        if (before_open) before_open(path);
        auto i = ++opened;
        if (on_open) on_open(i);
        return ctx;
      };
    group_hooks hooks{2,
                      [this](uint64_t h, uint64_t g, uint64_t w, uint64_t) {
                        max_h       = h;
                        max_g       = g;
                        window_host = w;
                      },
                      [this](auto const& lease) {
                        if (!lease || &static_cast<grant const*>(lease.get())->scan != this)
                          throw std::logic_error("wrong startup lease");
                        ++starts;
                      },
                      [this](auto const&) { ++finishes; },
                      [](uint64_t n) { return std::make_shared<uint64_t>(n); }};
    std::shared_ptr<read_layout> layout;
    if (before_settle) {
      layout          = std::make_shared<read_layout>();
      layout->ends    = {splits.front()->files.size()};
      hooks.available = [limits] {
        return group_capacity{limits.host_bytes, limits.device_bytes, 2};
      };
    }
    auto source =
      packed
        ? make_packed_append_source(
            std::move(splits), 42, 17, limits, reserve, bind, resolve, hooks, {}, layout)
        : make_append_source(
            std::move(splits), 42, 17, limits, reserve, bind, resolve, std::move(keyed), hooks);
    if (before_settle) {
      source.try_claim = [this, claim = std::move(source.try_claim), n = size_t{}]() mutable {
        auto result = claim();
        if (auto* job = std::get_if<sm::preparation_job>(&result)) {
          *job = std::move(*job).map_output([this, i = n++](auto input) {
            before_settle(i);
            return input;
          });
        }
        return result;
      };
    }
    if (observe_stop) {
      // Observe the first notification before cleanup can upgrade the reason.
      // Frontends may translate cancellation to different exception types.
      source.try_claim = [this, claim = std::move(source.try_claim)] {
        auto result = claim();
        if (auto* job = std::get_if<sm::preparation_job>(&result)) {
          *job = sm::preparation_job{
            [this, work = std::move(*job)](sm::preparation_stop_token stop) mutable {
              std::stop_callback observe(stop.token(), [&] { first_stop = stop.reason(); });
              return work.run(stop);
            }};
        }
        return result;
      };
    }
    runner.coordinator.after_publication_for_testing(
      [this](size_t, auto const&, size_t) { published.release(); });
    runner.register_source({std::move(source.coalescer),
                            std::move(source.try_claim),
                            [this](auto batch) {
                              if (relabel) batch->set_contract_payload(43, {}, {});
                              auto bytes = batch->estimated_bytes();
                              return prep::make_publication(std::move(batch), bytes);
                            },
                            out->connector,
                            std::move(source.close),
                            std::move(source.bind_wakeup),
                            source.execution},
                           out);
    runner.start();
  }

  auto next()
  {
    REQUIRE(published.try_acquire_for(10s));
    auto result = out->connector->get_next_split();
    REQUIRE(result.has_value());
    return std::move(*result);
  }
};
auto const& metadata(sirius::op::operator_data& input)
{
  return dynamic_cast<sirius::op::scan::scan_operator_input&>(input).get_scan_info();
}

TEST_CASE("Paimon append fails before publication on claim errors",
          "[scan][paimon_append][paimon_append_schedule]")
{
  fixture f;
  f.write(10);
  scheduled_scan run;
  SECTION("late impossible file is rejected before scheduling")
  {
    f.limits.handle_share = 2;
    f.write(20);
    f.split->files.back().file_size = f.limits.compressed_bytes + 1;
    REQUIRE_THROWS_AS(run.start(f.limits, {f.split}), std::length_error);
    REQUIRE(run.claims.load() == 0);
    REQUIRE_FALSE(run.runner.owner.joinable());
  }
  auto check_claim_error = [&](std::exception_ptr error) {
    run.reserve_error = error;
    int notifications = 0;
    std::stop_callback observe(run.runner.completion.execution_stop_token(),
                               [&] { ++notifications; });
    run.start(f.limits, {f.split});
    run.runner.finish();
    REQUIRE(notifications == 1);
    REQUIRE(run.runner.completion.terminal_error() == error);
    REQUIRE(run.runner.completion.failure().cause ==
            sirius::transparent::late_failure_cause::other);
    REQUIRE(run.claims.load() == 1);
    REQUIRE(run.opened.load() == 0);
    REQUIRE(run.live.load() == 0);
    REQUIRE_FALSE(run.published.try_acquire());
    REQUIRE(run.out->connector->is_closed());
  };
  SECTION("limit")
  {
    check_claim_error(std::make_exception_ptr(std::length_error("query grant limit")));
  }
  SECTION("cancellation")
  {
    check_claim_error(std::make_exception_ptr(
      std::system_error(std::make_error_code(std::errc::operation_canceled))));
  }
}

TEST_CASE("Paimon append rejects a relabeled publication under either contract",
          "[scan][paimon_append][paimon_append_schedule]")
{
  fixture f;
  f.write(10);
  scheduled_scan run;
  run.relabel = true;
  run.start(f.limits, {f.split});
  auto input       = run.next();
  auto const& info = metadata(*input);
  REQUIRE(info.contract_id() == 43);
  rmm::cuda_stream stream;
  for (auto contract : {42, 43}) {
    REQUIRE_THROWS_AS(
      decode_scheduled(info, contract, 17, stream, cudf::get_current_device_resource_ref(), {}),
      std::invalid_argument);
  }
  input.reset();
  run.runner.finish();
  REQUIRE(run.live.load() == 0);
}

TEST_CASE("Paimon append resumes bounded groups without skipping files under pressure",
          "[scan][paimon_append][paimon_append_schedule]")
{
  fixture f;
  for (int rows : {4021, 21, 2120, 202, 317})
    f.write(rows);
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  scheduled_scan run;
  auto left  = std::make_shared<append_split>(*f.split);
  auto right = std::make_shared<append_split>(*f.split);
  left->files.resize(3);
  right->files.erase(right->files.begin(), right->files.begin() + 3);
  ++right->split_index;
  run.start(f.limits, {left, right});
  size_t unit = 0;
  for (size_t first : {0, 2, 3}) {
    auto input       = run.next();
    auto const& info = metadata(*input);
    REQUIRE(info.contract_id() == 42);
    REQUIRE_THROWS_AS(decode_scheduled(info, 42, 18, stream, mr, {}), std::invalid_argument);
    REQUIRE_THROWS_AS(decode_scheduled(info, 43, 17, stream, mr, {}), std::invalid_argument);
    auto batch = decode_scheduled(info, 42, 17, stream, mr, {});
    REQUIRE_THROWS_AS(decode_scheduled(info, 42, 17, stream, mr, {}), std::logic_error);
    input.reset();
    if (!first) REQUIRE(run.pressure.try_acquire_for(10s));
    REQUIRE(run.live.load() == 1);
    const size_t count = first == 2 ? 1 : 2;
    REQUIRE(run.opened.load() == static_cast<int>(first + count));
    REQUIRE(batch->source().unit == unit);
    ++unit;
    REQUIRE(batch->source().split == (first == 3 ? right : left));
    REQUIRE(batch->source().first_file == (first == 3 ? 0 : first));
    REQUIRE(batch->source().charge.files == count);
    check_output(*batch, *f.split, first);
  }
  run.runner.finish();
  REQUIRE_FALSE(run.runner.completion.has_error());
  REQUIRE(run.out->connector->is_closed());
  REQUIRE(run.live.load() == 0);
}

TEST_CASE("Paimon publishes only settled claims and releases held work on stop",
          "[scan][paimon_append][paimon_append_schedule]")
{
  auto cancel = GENERATE(true, false);
  fixture f;
  f.write(50);
  f.write(60);
  f.limits.preparation_depth = 2;
  f.limits.execution_slots   = 2;
  scheduled_scan run;
  run.capacity      = 2;
  auto held         = run.runner.make_hold();
  run.before_settle = [held](size_t i) {
    if (i == 1)
      held->wait(10s);
    else if (!held->await(10s))
      throw std::runtime_error("Missing second Paimon ticket");
  };
  run.start(f.limits, {f.split}, {}, false, {}, true);
  auto guard = run.runner.shutdown_guard();
  auto a     = run.next();
  REQUIRE(append_identity(metadata(*a))->first_file == 0);
  REQUIRE(append_identity(metadata(*a))->files == 1);
  a.reset();
  if (cancel) run.runner.coordinator.request_stop(sm::stop_reason::user_cancel);
  held->release();
  if (!cancel) {
    auto b = run.next();
    REQUIRE(append_identity(metadata(*b))->first_file == 1);
    REQUIRE(append_identity(metadata(*b))->files == 1);
  }
  run.runner.finish();
  REQUIRE(run.runner.completion.has_error() == cancel);
  REQUIRE(run.live.load() == 0);
  REQUIRE_FALSE(run.published.try_acquire());
}

TEST_CASE("Paimon adaptive source retries a smaller group before the minimum or waiting",
          "[scan][paimon_append][paimon_append_schedule]")
{
  enum class race { narrower, minimum, pending };
  auto mode            = GENERATE(race::narrower, race::minimum, race::pending);
  const bool park      = mode == race::pending;
  const size_t denials = park ? 3 : (mode == race::minimum ? 2 : 1);
  CAPTURE(denials);
  fixture f;
  for (int i = 0; i < 36; ++i)
    f.write(100);
  // Two preparation lanes feed two executors. The first share can
  // fill the 16-file descriptor budget, not just a quarter of the files.
  f.limits.execution_slots   = 2;
  f.limits.preparation_depth = 2;
  f.limits.handle_share      = 32;
  auto layout                = std::make_shared<read_layout>();
  for (size_t i = 1; i <= f.split->files.size(); ++i)
    layout->ends.push_back(i);
  std::vector<size_t> attempts;
  std::weak_ptr<int> live;
  group_hooks hooks{};
  hooks.window   = 2;
  uint64_t floor = 0, sum = 0;
  for (auto const& file : f.split->files) {
    auto cost = file.file_size + footer_allowance(file, f.limits);
    floor     = std::max(floor, cost);
    sum += cost;
  }
  bool registered       = false;
  hooks.register_bounds = [&](uint64_t h, uint64_t, uint64_t, uint64_t) {
    REQUIRE(h == floor);
    registered = true;
  };
  hooks.start_group = hooks.finish_group = [](auto const&) {};
  auto four =
    next_group(std::span{f.split->files}.first(4), f.split->projection().size(), f.limits);
  hooks.available = [&] {
    return group_capacity{attempts.size() == 1 ? four.host_bytes : f.limits.host_bytes,
                          f.limits.device_bytes,
                          hooks.window};
  };
  auto source = make_packed_append_source(
    {f.split},
    42,
    17,
    f.limits,
    [&](group_size const& g) -> std::shared_ptr<void const> {
      attempts.push_back(g.files);
      if (attempts.size() <= denials || !live.expired()) return {};
      auto token = std::make_shared<int>(1);
      live       = token;
      return token;
    },
    [](auto) {},
    [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
    hooks,
    {},
    layout);
  REQUIRE(registered);
  REQUIRE(source.coalescer->target_batch_bytes() == (sum + 3) / 4);
  if (park) REQUIRE(std::holds_alternative<sm::preparation_pending>(source.try_claim()));
  size_t first = 0, unit = 0;
  do {
    auto claim = source.try_claim();
    if (!first) {
      REQUIRE(attempts.size() == denials + 1);
      REQUIRE(attempts.front() == 16);
      REQUIRE(attempts[1] == 4);
      if (denials >= 2) REQUIRE(attempts[2] == 1);
      if (park) REQUIRE(attempts.back() == attempts.front());
    }
    auto prepared = std::get<sm::preparation_job>(claim).run({});
    size_t cursor = 0;
    auto step     = source.coalescer->advance(*prepared, cursor, 1);
    REQUIRE(step.finished);
    REQUIRE(step.batch);
    auto identity = append_identity(*step.batch).value();
    REQUIRE(identity.first_file == first);
    REQUIRE(identity.files == attempts.back());
    REQUIRE(identity.files > 0);
    REQUIRE(identity.unit == unit);
    ++unit;
    first += identity.files;
    REQUIRE_FALSE(live.expired());
    step.batch.reset();
    REQUIRE(live.expired());
  } while (!park && first < f.split->files.size());
  if (!park) {
    REQUIRE(first == f.split->files.size());
    REQUIRE(std::holds_alternative<sm::preparation_exhausted>(source.try_claim()));
    return;
  }
  auto next = source.try_claim();
  std::stop_source stop;
  stop.request_stop();
  REQUIRE_THROWS_AS(
    std::get<sm::preparation_job>(next).run(sm::preparation_stop_token{stop.get_token()}),
    std::system_error);
  REQUIRE(live.expired());
}

TEST_CASE("Paimon append retries the unconsumed packed file after a workspace split",
          "[scan][paimon_append][paimon_append_schedule]")
{
  SECTION("workspace split rolls back unconsumed footer bytes")
  {
    fixture f;
    f.write(5000);
    f.write(5017);
    uint64_t workspace     = 0;
    uint64_t total_footers = 0;
    {
      auto group    = f.open();
      total_footers = group->footer_bytes;
      for (auto const& src : group->sources) {
        REQUIRE(src.row_group_indices.size() > 1);
        for (auto const& rg : src.metadata->row_groups)
          for (auto const& c : rg.columns)
            if (c.meta_data.path_in_schema.front() != "unused")
              workspace += c.meta_data.total_uncompressed_size;
      }
    }
    f.limits.workspace_bytes = workspace - 1;
    scheduled_scan run;
    run.start(f.limits, {f.split}, {}, false, {}, true);
    rmm::cuda_stream stream;
    uint64_t retained_footers = 0;
    for (size_t first = 0; first < 2; ++first) {
      auto input = run.next();
      auto batch = decode_scheduled(metadata(*input),
                                    42,
                                    17,
                                    stream,
                                    cudf::get_current_device_resource_ref(),
                                    {},
                                    f.split.get());
      REQUIRE(batch->source().charge.files == 1);
      REQUIRE(batch->source().first_file == first);
      REQUIRE(batch->source().unit == first);
      REQUIRE(std::string_view{batch->source().shrink} == (first == 0 ? "workspace" : "none"));
      REQUIRE(batch->source().footer_bytes > 0);
      REQUIRE(batch->source().footer_bytes < total_footers);
      retained_footers += batch->source().footer_bytes;
      check_output(*batch, *f.split, first);
      if (!first) REQUIRE(run.pressure.try_acquire_for(10s));
    }
    REQUIRE(retained_footers == total_footers);
    run.runner.finish();
    REQUIRE_FALSE(run.runner.completion.has_error());
    REQUIRE(run.opened.load() == 3);
    REQUIRE(run.live.load() == 0);
  }
  SECTION("schema split shortens before row-group pruning and rolls back footer bytes")
  {
    fixture f;
    f.write(5000);
    auto const& fields = f.split->fields;
    auto const same_mapping =
      std::vector<mapped_field>{{fields[0], fields[0]}, {fields[1], fields[1]}};
    f.split->files[0].schema_id = 2;
    f.split->files[0].mapping   = same_mapping;
    auto const first_footer     = f.open(0)->footer_bytes;
    auto const path             = (fs::path(f.dir) / "1_reordered.parquet").string();
    auto res                    = f.con.Query(
      "COPY (SELECT CASE WHEN i%5!=0 THEN (i%17-6)::DECIMAL(15,2) END AS v, i%13 AS k "
                         "FROM range(2051) t(i)) TO " +
      duckdb::Value(path).ToSQLString() +
      " (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 2048, FIELD_IDS {v:11,k:41})");
    if (res->HasError()) { FAIL(res->GetError()); }
    f.split->files.push_back(
      {path, static_cast<int64_t>(fs::file_size(path)), 2051, 2, same_mapping});
    auto const second_footer = f.open(1)->footer_bytes;
    auto layout              = std::make_shared<read_layout>();
    layout->ends             = {1, 2};
    group_hooks hooks{};
    hooks.window    = 2;
    hooks.range     = append_range{41, 0, 12};
    hooks.available = [&] { return group_capacity{f.limits.host_bytes, f.limits.device_bytes, 2}; };
    hooks.register_bounds = [](uint64_t, uint64_t, uint64_t, uint64_t) {};
    hooks.start_group = hooks.finish_group = [](auto const&) {};
    auto source                            = make_packed_append_source(
      {f.split},
      42,
      17,
      f.limits,
      [](auto const&) { return std::make_shared<int>(1); },
      [](auto) {},
      [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
      hooks,
      {},
      layout);
    rmm::cuda_stream stream;
    for (size_t first = 0; first < 2; ++first) {
      auto prepared = std::get<sm::preparation_job>(source.try_claim()).run({});
      size_t cursor = 0;
      auto step     = source.coalescer->advance(*prepared, cursor, 1);
      REQUIRE(step.batch);
      auto batch = decode_scheduled(
        *step.batch, 42, 17, stream, cudf::get_current_device_resource_ref(), {}, f.split.get());
      REQUIRE(batch->source().first_file == first);
      REQUIRE(batch->source().charge.files == 1);
      REQUIRE(std::string_view{batch->source().shrink} == (first == 0 ? "schema" : "none"));
      REQUIRE(batch->source().footer_bytes == (first == 0 ? first_footer : second_footer));
      check_output(*batch, *f.split, first);
    }
    REQUIRE(std::holds_alternative<sm::preparation_exhausted>(source.try_claim()));

    // Pack the reordered ZSTD file ahead of a schema-A GZIP file: if preparation entered the
    // GZIP file's row-group loop before breaking on `!fits`, batch 0 would fail early instead
    // of rolling back file 2's footer bytes and isolating `"Unsupported Paimon column chunk"`
    // to file 2's own group.
    f.write(100, "GZIP");
    f.split->files[2].schema_id = 2;
    f.split->files[2].mapping   = same_mapping;
    auto gzip_split             = std::make_shared<append_split>(*f.split);
    gzip_split->files           = {f.split->files[1], f.split->files[2]};
    auto gzip_layout            = std::make_shared<read_layout>();
    gzip_layout->ends           = {1, 2};
    group_hooks gzip_hooks      = hooks;
    gzip_hooks.window           = 1;
    gzip_hooks.available        = [&] {
      return group_capacity{f.limits.host_bytes, f.limits.device_bytes, 1};
    };
    std::weak_ptr<int> live;
    auto gzip_source = make_packed_append_source(
      {gzip_split},
      42,
      17,
      f.limits,
      [&](auto const&) {
        auto grant = std::make_shared<int>(1);
        live       = grant;
        return grant;
      },
      [](auto) {},
      [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
      gzip_hooks,
      {},
      gzip_layout);
    auto first_prepared = std::get<sm::preparation_job>(gzip_source.try_claim()).run({});
    size_t cursor       = 0;
    auto first_step     = gzip_source.coalescer->advance(*first_prepared, cursor, 1);
    REQUIRE(first_step.batch);
    auto first_batch = decode_scheduled(*first_step.batch,
                                        42,
                                        17,
                                        stream,
                                        cudf::get_current_device_resource_ref(),
                                        {},
                                        gzip_split.get());
    REQUIRE(first_batch->source().first_file == 0);
    REQUIRE(first_batch->source().charge.files == 1);
    REQUIRE(std::string_view{first_batch->source().shrink} == "schema");
    REQUIRE(first_batch->source().footer_bytes == second_footer);
    check_output(*first_batch, *f.split, 1);

    auto second_job = std::get<sm::preparation_job>(gzip_source.try_claim());
    REQUIRE_THROWS_WITH(second_job.run({}), "Unsupported Paimon column chunk");
    REQUIRE(live.expired());
  }
}

TEST_CASE("Paimon independent reads finish in reverse order without losing a shortened tail",
          "[scan][paimon_append][paimon_append_schedule]")
{
  bool const packed = GENERATE(false, true);
  bool const cancel = GENERATE(false, true);
  CAPTURE(packed, cancel);
  fixture f;
  f.write(5000);
  f.write(5017);
  uint64_t chunks = 0;
  {
    auto group = f.open();
    for (auto const& src : group->sources)
      for (auto const& rg : src.metadata->row_groups)
        for (auto const& c : rg.columns)
          if (c.meta_data.path_in_schema.front() != "unused")
            chunks += c.meta_data.total_uncompressed_size;
  }
  auto left = std::make_shared<append_split>(*f.split);
  if (packed) f.limits.workspace_bytes = chunks - 1;
  f.write(12);
  auto right = std::make_shared<append_split>(*f.split);
  right->split_index += 2;
  right->files     = {f.split->files.back()};
  auto const grant = next_group(left->files, 2, f.limits);
  scheduled_scan run;
  run.capacity    = 2;
  auto held       = run.runner.make_hold();
  run.before_open = [held, left](std::string_view path) {
    if (path == left->files.front().path) held->wait(10s);
  };
  run.start(f.limits, {left, right}, {}, false, {}, packed);
  auto guard = run.runner.shutdown_guard();
  REQUIRE(run.max_g == grant.device_bytes);
  REQUIRE(run.max_h == grant.host_bytes);
  REQUIRE(run.window_host == 2 * grant.host_bytes);
  REQUIRE(held->await(10s));
  auto other = run.next();
  REQUIRE(append_identity(metadata(*other))->unit == 1);
  REQUIRE(run.starts.load() == 0);
  if (cancel) {
    run.runner.coordinator.request_stop(sm::stop_reason::user_cancel);
    held->release();
    other.reset();
    run.runner.finish();
    REQUIRE(run.runner.completion.has_error());
    REQUIRE(run.live.load() == 0);
    REQUIRE_FALSE(run.published.try_acquire());
    return;
  }
  held->release();
  auto first       = run.next();
  auto const& info = metadata(*first);
  REQUIRE(append_identity(info)->unit == 0);
  REQUIRE(info.preparation_bytes() == grant.host_bytes);
  REQUIRE(append_identity(info)->execution_bytes <= grant.device_bytes);
  if (packed) REQUIRE(run.pressure.try_acquire_for(10s));
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  {
    auto b = decode_scheduled(metadata(*other), 42, 17, stream, mr, {}, right.get());
    check_output(*b, *f.split, 2);
    auto a = decode_scheduled(info, 42, 17, stream, mr, {}, left.get());
    REQUIRE(a->source().charge.files == (packed ? 1 : 2));
    REQUIRE(a->source().granted_device == grant.device_bytes);
    REQUIRE(append_identity(info)->execution_bytes == a->source().charge.device_bytes);
    REQUIRE((append_identity(info)->execution_bytes < grant.device_bytes) == packed);
    REQUIRE(a->source().charge.decode_bytes() >= f.limits.workspace_bytes);
    check_output(*a, *f.split, 0);
  }
  if (packed) {
    auto tail = run.next();
    auto c    = decode_scheduled(metadata(*tail), 42, 17, stream, mr, {}, left.get());
    REQUIRE(c->source().first_file == 1);
    REQUIRE(c->source().unit == 2);
    check_output(*c, *f.split, 1);
  }
  run.runner.finish();
  REQUIRE_FALSE(run.runner.completion.has_error());
  REQUIRE_FALSE(run.published.try_acquire());
  REQUIRE(run.live.load() == 0);
  REQUIRE(run.starts.load() == (packed ? 3 : 2));
  REQUIRE(run.finishes.load() == run.starts.load());
  REQUIRE(run.opened.load() == (packed ? 4 : 3));
}

TEST_CASE("Paimon append prepares the next footer during device materialization",
          "[scan][paimon_append][paimon_append_schedule]")
{
  fixture f;
  f.limits.handle_share = 2;
  f.write(5000);
  f.write(3111);
  rmm::cuda_stream stream;
  scheduled_scan run;
  using clock = std::chrono::steady_clock;
  clock::time_point allocation, footer, ready;
  std::thread::id worker, consumer;
  run.start(f.limits, {f.split}, [&](int i) {
    if (i == 2) {
      worker = std::this_thread::get_id();
      footer = clock::now();
    }
  });
  auto guard = run.runner.shutdown_guard();
  auto first = run.next();
  REQUIRE(run.pressure.try_acquire_for(10s));
  // The allocator's first notification is inside actual cuDF work. Only
  // then may group two enter prepare. Bound this test barrier independently.
  cancel_on_allocation mr{cudf::get_current_device_resource_ref(), {}};
  std::stop_callback pulse(mr.stop.get_token(), [&] {
    consumer     = std::this_thread::get_id();
    allocation   = clock::now();
    run.capacity = 2;
    run.wake();
    if (run.published.try_acquire_for(10s)) ready = clock::now();
  });
  auto a =
    decode_scheduled(metadata(*first), 42, 17, stream, ::cuda::mr::device_resource_ref{mr}, {});
  auto done = clock::now();
  REQUIRE(ready != clock::time_point{});
  REQUIRE(worker != consumer);
  REQUIRE(allocation < footer);
  REQUIRE(footer < ready);
  REQUIRE(ready <= done);
  std::cout << "paimon_append next_footer_to_publication_ns="
            << std::chrono::duration_cast<std::chrono::nanoseconds>(ready - footer).count()
            << " allocation_to_decode_return_ns="
            << std::chrono::duration_cast<std::chrono::nanoseconds>(done - allocation).count()
            << '\n';
  REQUIRE(run.live.load() == 2);
  auto second = run.out->connector->get_next_split();
  REQUIRE(second.has_value());
  auto b = decode_scheduled(metadata(**second), 42, 17, stream, mr.upstream, {});
  check_output(*a, *f.split, 0);
  check_output(*b, *f.split, 1);
  a.reset();
  b.reset();
  run.runner.finish();
  REQUIRE_FALSE(run.runner.completion.has_error());
  REQUIRE(run.live.load() == 0);
}

TEST_CASE("Paimon append retires a stopped job and late device failure before reopening",
          "[scan][paimon_append][paimon_append_schedule]")
{
  fixture f;
  f.write(4097);
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  {
    scheduled_scan run;
    SECTION("stop while opening the file")
    {
      f.write(279);
      auto held = run.runner.make_hold();
      run.start(f.limits, {f.split}, [held](int) { held->wait(10s); }, true);
      REQUIRE(held->await(10s));
      run.runner.coordinator.request_stop(sm::stop_reason::user_cancel);
      // The worker cannot have supplied its later I/O error while held.
      auto cancellation = run.runner.completion.terminal_error();
      held->release();
      run.runner.finish();
      REQUIRE(run.opened.load() == 1);
      REQUIRE_FALSE(run.published.try_acquire());
      REQUIRE(cancellation != nullptr);
      REQUIRE(run.runner.completion.terminal_error() == cancellation);
      REQUIRE(run.first_stop == sm::stop_reason::user_cancel);
    }
    SECTION("later metadata fails while the first output is borrowed")
    {
      f.write(279);
      f.limits.handle_share = 2;
      auto held             = run.runner.make_hold();
      run.capacity          = 2;
      run.before_open       = [held, second = f.split->files.back().path](std::string_view path) {
        if (path == second) {
          held->wait(10s);
          throw std::runtime_error("second Paimon footer");
        }
      };
      run.start(f.limits, {f.split});
      auto input = run.next();
      auto batch = decode_scheduled(metadata(*input), 42, 17, stream, mr, {});
      REQUIRE(held->await(10s));
      held->release();
      run.runner.finish();
      REQUIRE(run.runner.completion.has_error());
      REQUIRE(run.runner.completion.failure().detail == "second Paimon footer");
      REQUIRE_FALSE(run.published.try_acquire());
      REQUIRE(run.live.load() == 1);
      check_output(*batch, *f.split, 0);
      f.limits.handle_share = 4;
    }
    SECTION("throw after the device read")
    {
      run.start(f.limits, {f.split});
      auto input       = run.next();
      namespace detail = sirius::op::scan::detail;
      detail::read_retirement_test_hooks hooks(detail::read_checkpoint::BATCH);
      REQUIRE_THROWS_AS(decode_scheduled(metadata(*input), 42, 17, stream, mr, {}),
                        rmm::out_of_memory);
      REQUIRE(hooks.checkpoint_reached);
      run.runner.finish();
    }
    REQUIRE(run.live.load() == 0);
  }
  scheduled_scan retry;
  retry.start(f.limits, {f.split});
  auto input = retry.next();
  auto batch = decode_scheduled(metadata(*input), 42, 17, stream, mr, {});
  check_output(*batch, *f.split, 0);
  retry.runner.finish();
  REQUIRE_FALSE(retry.runner.completion.has_error());
}

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
void check_native_append_snapshot(fs::path const& root, bool require_multiple_groups)
{
  namespace scan = sirius::op::scan;
  sirius::test::load_paimon_modules();
  std::ifstream schema(root / "schema/schema-0");
  REQUIRE(schema.good());
  std::ostringstream json;
  json << schema.rdbuf();
  scan::paimon_read_metadata metadata{root.string(), "main", json.str(), 0, 2, {}};
  auto local = paimon::FileSystemFactory::Get("local", metadata.path, {});
  REQUIRE(local.ok());
  scan::paimon_planning_environment environment{
    std::make_shared<int>(1),
    std::move(local).value(),
    {16, 16, 16384, 4096, 4096, 1024, 8 << 20},
    [](uint64_t bytes) { return std::make_shared<uint64_t>(bytes); }};
  auto plan = scan::plan_paimon_append(metadata, {0, 1}, environment, {});
  REQUIRE(plan->admission == scan::paimon_append_plan::decision::raw);
  REQUIRE(plan->snapshot_id == 2);
  REQUIRE(plan->raw_splits.size() == 1);
  REQUIRE(plan->descriptor(0));
  REQUIRE(plan->raw_splits.front()->files.size() == 2);

  if (require_multiple_groups) {
    // Inspect exactly the files selected by the SDK, without reading data batches.
    duckdb::DuckDB db{nullptr};
    db.LoadStaticExtension<duckdb::CoreFunctionsExtension>();
    db.LoadStaticExtension<duckdb::ParquetExtension>();
    duckdb::Connection con{db};
    bool multiple = false;
    for (auto const& file : plan->raw_splits.front()->files) {
      auto info = con.Query("SELECT count(DISTINCT row_group_id) FROM parquet_metadata(" +
                            duckdb::Value(file.path).ToSQLString() + ")");
      REQUIRE(info != nullptr);
      REQUIRE_FALSE(info->HasError());
      auto chunk = info->Fetch();
      REQUIRE_FALSE(info->HasError());
      REQUIRE(chunk != nullptr);
      REQUIRE(chunk->ColumnCount() == 1);
      REQUIRE(chunk->size() == 1);
      auto const value = chunk->GetValue(0, 0);
      REQUIRE_FALSE(value.IsNull());
      auto const count = value.GetValue<int64_t>();
      auto tail        = info->Fetch();
      REQUIRE_FALSE(info->HasError());
      REQUIRE((!tail || tail->size() == 0));
      REQUIRE(count > 0);
      multiple |= count > 1;
    }
    REQUIRE(multiple);
  }

  cucascade::memory::reservation_manager_configurator builder;
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(2ULL << 30)
    .set_reservation_fraction_per_gpu(0.75)
    .set_per_numa_region_capacity(256ULL << 20)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(1.0);
  cucascade::memory::memory_reservation_manager memory(builder.build());
  auto const* space = memory.get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);
  rmm::cuda_stream stream;
  auto ctx = sirius::test::make_test_local_ioctx();
  sirius::io::bulk_read_registration registration;
  bool const bulk = GENERATE(false, true);
  if (bulk) registration = sirius::io::bulk_read_registration(*ctx);
  for (uint64_t generation : {17, 18}) {
    std::weak_ptr<void const> live;
    int starts = 0, ends = 0;
    bool registered = false;
    {
      auto reader = make_append_scan(
        plan,
        42,
        {2, 1 << 20, 4 << 20, 128 << 20, 1 << 20, 64 << 20},
        [&](group_size const& g) {
          REQUIRE(registered);
          REQUIRE(g.files == 2);
          auto lease = std::make_shared<group_size>(g);
          live       = lease;
          return lease;
        },
        generation,
        [](auto) {},
        2,
        [&](uint64_t h, uint64_t g, uint64_t window, uint64_t resident) {
          REQUIRE(h > 0);
          REQUIRE(g > 0);
          REQUIRE(window == 2 * h);
          REQUIRE(resident == 0);
          registered = true;
        },
        [&](auto const& lease) {
          REQUIRE(lease == live.lock());
          ++starts;
        },
        [&](auto const& lease) {
          if (lease == live.lock()) ++ends;
        },
        {});
      auto source = reader->make_preparation_source([ctx](std::string_view) { return ctx; });
      auto claim  = source.try_claim();
      auto input  = std::get<sm::preparation_job>(claim).run({});
      REQUIRE(std::holds_alternative<sm::preparation_exhausted>(source.try_claim()));
      size_t cursor = 0;
      auto step     = source.coalescer->advance(*input, cursor, 1);
      REQUIRE(step.finished);
      REQUIRE(step.batch);
      REQUIRE(append_identity(*step.batch).value().scan_id == generation);
      REQUIRE(starts == 0);
      if (generation == 17) {
        std::stop_source cancel;
        cancel.request_stop();
        REQUIRE_THROWS_AS(
          reader->materialize_metadata_to_table(
            *step.batch, *space, stream, false, nullptr, {}, {1, 0, cancel.get_token()}),
          std::system_error);
        REQUIRE(starts == 0);
        REQUIRE(ends == 0);
      } else {
        auto output = reader->materialize_metadata_to_table(*step.batch, *space, stream);
        REQUIRE(starts == 1);
        REQUIRE(ends == 1);
        REQUIRE_FALSE(live.expired());
        auto table = reader->post_filter_and_project(std::move(output), *space, stream);
        stream.synchronize();
        auto view = table->view();
        REQUIRE(view.num_rows() == 4);
        REQUIRE(view.num_columns() == 2);
        auto keys  = download<int64_t>(view.column(0).head(), 4);
        auto cents = download<int64_t>(view.column(1).head(), 4);
        REQUIRE(view.column(1).nullable());
        auto valid = download<cudf::bitmask_type>(view.column(1).null_mask(), 1)[0];
        std::vector<std::pair<int64_t, std::optional<int64_t>>> rows;
        for (size_t i = 0; i != 4; ++i)
          rows.emplace_back(keys[i], valid & (1u << i) ? std::optional{cents[i]} : std::nullopt);
        std::sort(rows.begin(), rows.end());
        auto const expected = decltype(rows){{1, 1000}, {1, 1000}, {2, std::nullopt}, {3, 500}};
        REQUIRE(rows == expected);
        REQUIRE_THROWS_AS(reader->materialize_metadata_to_table(*step.batch, *space, stream),
                          std::logic_error);
        REQUIRE(starts == 1);
        REQUIRE(ends == 1);
      }
    }
    REQUIRE(live.expired());
  }
}

TEST_CASE("Native Append delivers the bound SDK snapshot after cancellation",
          "[scan][paimon_append][paimon_native_append]")
{
  check_native_append_snapshot(sirius::test::paimon_reference_db() / "append_basic", false);
}

// External qualification fixture: same schema and four rows as append_basic,
// snapshot 2, two files in one split, at least one file with multiple row groups.
TEST_CASE("Native Append delivers multiple row groups from an SDK plan",
          "[.][paimon_native_multi_rg]")
{
  auto const* root = std::getenv("SIRIUS_TEST_PAIMON_MULTI_RG_ROOT");
  REQUIRE(root != nullptr);
  REQUIRE(fs::path(root).is_absolute());
  check_native_append_snapshot(root, true);
}

// External Paimon 1.3.1 fixture. Both partitions use bucket zero and key 7.
// Compare all visible values after the real preparation and release paths.
#if defined(SIRIUS_PAIMON_DV) && defined(SIRIUS_PAIMON_MOR)
using partition_row   = std::vector<std::optional<int64_t>>;
using partition_route = sirius::op::scan::paimon_append_plan::decision;

void check_native_partition(std::string const& name,
                            std::vector<int32_t> const& ids,
                            std::vector<partition_row> expected,
                            std::map<int32_t, int64_t> const& filters = {},
                            partition_route route                     = partition_route::raw,
                            int64_t snapshot                          = 2)
{
  namespace scan   = sirius::op::scan;
  auto const* root = std::getenv("SIRIUS_TEST_PAIMON_PARTITION_ROOT");
  REQUIRE(root != nullptr);
  REQUIRE(fs::path(root).is_absolute());
  sirius::test::load_paimon_modules();
  auto path = fs::path(root) / name;
  std::ifstream schema(path / "schema/schema-0");
  REQUIRE(schema.good());
  std::ostringstream json;
  json << schema.rdbuf();
  scan::paimon_read_metadata binding{path.string(), "main", json.str(), 0, snapshot, {}, filters};
  auto local = paimon::FileSystemFactory::Get("local", binding.path, {});
  REQUIRE(local.ok());
  auto plan =
    scan::plan_paimon_append(binding,
                             ids,
                             {std::make_shared<int>(1),
                              std::move(local).value(),
                              {256, 256, 4 << 20, 1 << 20, 1 << 20, 1 << 20, 32 << 20},
                              [](uint64_t bytes) { return std::make_shared<uint64_t>(bytes); }},
                             {});
  REQUIRE(plan->admission == route);
  REQUIRE(plan->snapshot_id == snapshot);
  size_t grants = 0, registrations = 0, opens = 0;
  auto bind = [&](uint64_t capacity) {
    return make_append_scan(
      plan,
      42,
      {16, 1 << 20, 4 << 20, 128 << 20, 1 << 20, 64 << 20},
      [&](group_size const& g) {
        ++grants;
        return std::make_shared<group_size>(g);
      },
      17,
      [](auto) {},
      2,
      [&](auto...) { ++registrations; },
      [](auto const&) {},
      [](auto const&) {},
      [](uint64_t bytes) { return std::make_shared<uint64_t>(bytes); },
      [capacity] { return group_capacity{4 << 20, 128 << 20, 1, 1, capacity}; },
      {},
      capacity);
  };
  if (name == "dv") {
    // This fixture must mask both stale versions of key 7. A compacted
    // replacement with the same visible rows cannot exercise this guard.
    try {
      bind(0);
      FAIL("expected a DV scratch refusal before registration");
    } catch (scan::paimon_planning_error const& e) {
      CHECK(e.reason == scan::paimon_refusal::limit);
    }
    REQUIRE(registrations == 0);
    REQUIRE(grants == 0);
  }
  auto reader = bind(plan->dv_capacity_bytes());
  REQUIRE(reader->materialized_column_order() == std::vector<size_t>(ids.begin(), ids.end()));
  auto ctx    = sirius::test::make_test_local_ioctx();
  auto source = reader->make_preparation_source([&](std::string_view) {
    ++opens;
    return ctx;
  });
  if (route == partition_route::empty) {
    REQUIRE(plan->partition_pruned_empty);
    REQUIRE(std::holds_alternative<sm::preparation_exhausted>(source.try_claim()));
    REQUIRE(registrations == 0);
    REQUIRE(grants == 0);
    REQUIRE(opens == 0);
    return;
  }
  REQUIRE(registrations == 1);
  cucascade::memory::reservation_manager_configurator builder;
  builder.set_number_of_gpus(1)
    .set_gpu_usage_limit(2ULL << 30)
    .set_reservation_fraction_per_gpu(0.75)
    .set_per_numa_region_capacity(256ULL << 20)
    .use_gpu_id_as_host_id()
    .set_reservation_fraction_per_numa_region(1.0);
  cucascade::memory::memory_reservation_manager memory(builder.build());
  auto const* space = memory.get_memory_space(cucascade::memory::Tier::GPU, 0);
  REQUIRE(space);
  rmm::cuda_stream stream;
  std::vector<partition_row> rows;
  for (;;) {
    auto claim = source.try_claim();
    if (std::holds_alternative<sm::preparation_exhausted>(claim)) break;
    REQUIRE(grants <= 4);
    auto input    = std::get<sm::preparation_job>(claim).run({});
    size_t cursor = 0;
    auto step     = source.coalescer->advance(*input, cursor, 1);
    REQUIRE(step.batch);
    auto output = reader->materialize_metadata_to_table(*step.batch, *space, stream);
    auto table  = reader->post_filter_and_project(std::move(output), *space, stream);
    stream.synchronize();
    auto view = table->view();
    REQUIRE(size_t(view.num_columns()) == ids.size());
    REQUIRE(view.num_rows() > 0);
    auto base = rows.size();
    rows.resize(base + view.num_rows(), partition_row(ids.size()));
    for (size_t i = 0; i < ids.size(); ++i) {
      auto column = view.column(i);
      REQUIRE(column.type().id() == cudf::type_id::INT64);
      if (column.null_count() == column.size()) continue;
      REQUIRE(column.null_count() == 0);
      auto values = download<int64_t>(column.head(), column.size());
      for (size_t j = 0; j < values.size(); ++j)
        rows[base + j][i] = values[j];
    }
  }
  std::sort(rows.begin(), rows.end());
  std::sort(expected.begin(), expected.end());
  REQUIRE(rows == expected);
}

TEST_CASE("Native Paimon preserves partitions through RAW, masks and merge",
          "[.][paimon_native_partitions]")
{
  SECTION("two constants, reordered, NULL distinct from zero")
  {
    check_native_partition("append_multi",
                           {3, 1, 2, 0},
                           {{10, 101, {}, 7},
                            {10, 108, {}, 8},
                            {10, 102, {}, 7},
                            {10, 111, {}, 11},
                            {20, 201, 0, 7},
                            {20, 209, 0, 9},
                            {20, 202, 0, 7},
                            {20, 212, 0, 12}});
  }
  SECTION("partition only")
  {
    check_native_partition("append_multi", {3}, {{10}, {10}, {10}, {10}, {20}, {20}, {20}, {20}});
  }
  SECTION("filter with no projected partition")
  {
    check_native_partition("append", {1, 0}, {{101, 7}, {102, 7}, {108, 8}, {111, 11}}, {{2, 10}});
  }
  SECTION("empty SDK filter")
  {
    check_native_partition("append", {2}, {}, {{2, 999}}, partition_route::empty);
  }
  SECTION("First Row, DV and MOR have different winners")
  {
    std::string const name = GENERATE("first", "dv", "mor");
    check_native_partition(name,
                           {0, 1, 2},
                           {{7, name == "first" ? 101 : 102, 10},
                            {8, 108, 10},
                            {11, 111, 10},
                            {7, name == "first" ? 201 : 202, 20},
                            {9, 209, 20},
                            {12, 212, 20}},
                           {},
                           name == "mor" ? partition_route::merge : partition_route::raw_dv,
                           name == "mor" ? 2 : 4);
  }
}
#endif

// Exercise compute_task itself. Before take the executor must get the very
// same input back. After take it must get the original error instead.
struct failing_append_reader final : sirius::op::sirius_physical_operator {
  append_split const* expected;
  bool launch;
  bool staging{};
  int calls{};
  std::weak_ptr<cucascade::io::datasource> file;
  failing_append_reader(append_split const* expected, bool launch)
    : sirius_physical_operator(sirius::op::SiriusPhysicalOperatorType::FILTER, {}, 0),
      expected(expected),
      launch(launch)
  {
  }
  sirius::OrderPreservationType output_order_preservation() const override
  {
    return sirius::OrderPreservationType::NO_ORDER;
  }
  std::string get_name() const override { return "append_fault"; }
  std::unique_ptr<sirius::op::operator_data> execute(sirius::op::operator_data const& input,
                                                     ::cuda::stream_ref stream) override
  {
    auto const& info =
      dynamic_cast<sirius::op::scan::scan_operator_input const&>(input).get_scan_info();
    auto fail_launch = [] {
      throw thrust::system_error(static_cast<int>(cudaErrorLaunchOutOfResources),
                                 thrust::cuda_category(),
                                 "append launch fault");
    };
    if (++calls == 1) {
      if (staging) throw sirius::memory::host_staging_out_of_memory("before append take");
      if (launch) fail_launch();
      throw rmm::out_of_memory("before append take");
    }
    auto mr    = cudf::get_current_device_resource_ref();
    auto batch = decode_scheduled(info, 42, 17, stream, mr, {}, expected);
    file       = batch->source().sources.front().datasource;
    if (staging) throw sirius::memory::host_staging_out_of_memory("after append take");
    if (launch) fail_launch();
    auto view = batch->view();
    sirius::op::scan::owning_table_view owned{std::move(batch), view};
    (void)owned.release(stream, mr);
    throw std::logic_error("missed append copy fault");
  }
};

TEST_CASE("Paimon admission follows producer wiring to a join source",
          "[scan][paimon_append][paimon_append_schedule]")
{
  namespace pl = sirius::pipeline;
  using type   = sirius::op::SiriusPhysicalOperatorType;
  failing_append_reader input(nullptr, false), concat(nullptr, false), join(nullptr, false);
  input.type    = type::PARTITION;
  concat.type   = type::CONCAT;
  join.type     = GENERATE(type::HASH_JOIN, type::NESTED_LOOP_JOIN);
  auto pipeline = [](auto& op) {
    auto p = std::make_shared<pl::sirius_pipeline>(pl::pipeline_build_context{nullptr});
    pl::sirius_pipeline_build_state build;
    build.add_pipeline_operator(*p, op);
    p->is_ready();
    return p;
  };
  auto scan   = pipeline(input);
  auto bridge = pipeline(concat);
  bridge->add_dependency(scan);
  CHECK_FALSE(scan->feeds_join());
  {
    auto consumer = pipeline(input);
    pl::sirius_pipeline_build_state build;
    build.set_pipeline_source(*consumer, join);
    REQUIRE(consumer->get_sink()->type != join.type);
    consumer->add_dependency(bridge);
    CHECK(scan->feeds_join());
    failing_append_reader probe_input(nullptr, false), probe_concat(nullptr, false);
    probe_input.type  = type::PARTITION;
    probe_concat.type = type::CONCAT;
    auto probe_scan   = pipeline(probe_input);
    auto probe_bridge = pipeline(probe_concat);
    probe_bridge->add_dependency(probe_scan);
    consumer->add_dependency(probe_bridge);
    CHECK(scan->feeds_join());
    CHECK_FALSE(probe_scan->feeds_join());
  }
  CHECK_FALSE(scan->feeds_join());
}

void check_retry(bool launch,
                 group_limits limits,
                 std::shared_ptr<append_split> const& split,
                 keyed_read keyed,
                 auto verify,
                 bool staging = false)
{
  namespace pipe   = sirius::pipeline;
  namespace detail = sirius::op::scan::detail;
  rmm::cuda_stream stream;
  failing_append_reader reader(split.get(), launch);
  reader.staging = staging;
  auto pipeline  = std::make_shared<pipe::sirius_pipeline>(pipe::pipeline_build_context{nullptr});
  pipeline->set_pipeline_id(1);
  pipe::sirius_pipeline_build_state build;
  build.set_pipeline_source(*pipeline, reader);
  build.add_pipeline_operator(*pipeline, reader);
  pipe::assign_operator_ids({pipeline});
  auto global = std::make_shared<pipe::gpu_pipeline_task_global_state>(
    pipeline, sirius::test::make_test_telemetry_context());
  auto compute = [&](pipe::gpu_pipeline_task& task) {
    task.telemetry_fsm().queued(
      {.queue = {.target = quent::task_queue::TaskQueueId{quent::nil_uuid()},
                 .data   = {.entries = 1}}});
    task.telemetry_fsm().reserving(
      {.requested_bytes      = 0,
       .input_basis          = 0,
       .peak_estimate        = 0,
       .bytes_to_materialize = 0,
       .manager_thread       = {
               .target = quent::task_manager_loop_thread::TaskManagerLoopThreadId{quent::nil_uuid()},
               .data   = {}}});
    task.telemetry_fsm().preparing(
      {.origin_tier     = {},
       .target_tier     = "GPU",
       .input_bytes     = 0,
       .executor_thread = {.target = quent::executor_thread::ExecutorThreadId{quent::nil_uuid()},
                           .data   = {}},
       .reservation     = {.target = quent::memory_space::MemorySpaceId{quent::nil_uuid()},
                           .data   = {.bytes = 0}}});

    auto output = task.compute_task(stream);
    REQUIRE_FALSE(output);
  };
  scheduled_scan run;
  run.start(limits, {split}, {}, false, keyed);
  auto input     = run.next();
  auto* original = input.get();
  std::unique_ptr<pipe::gpu_pipeline_task> retry_task;
  {
    auto local  = std::make_unique<pipe::gpu_pipeline_task_local_state>(std::move(input));
    auto* prior = local.get();
    // Mirror the metadata worker and task creator's soft round-robin stamp.
    original->set_preferred_device_id(0);
    prior->set_preferred_device_id(0);
    pipe::gpu_pipeline_task first(1, {}, std::move(local), global);
    CHECK_FALSE(first.redirect_append_scan(0, {0}));
    CHECK_FALSE(first.redirect_append_scan(0, {1, 3}));
    REQUIRE(first.redirect_append_scan(0, {3, 0}));
    CHECK(first.get_preferred_device_id() == 3);
    CHECK_FALSE(first.redirect_append_scan(3, {3, 0}));
    prior->paimon_tried_devices = 0;
    prior->set_preferred_device_id(0);
    REQUIRE(first.redirect_append_scan(0, {0, 2, 3}));
    CHECK(first.get_preferred_device_id() == 2);
    REQUIRE(first.redirect_append_scan(2, {0, 2, 3}));
    CHECK(first.get_preferred_device_id() == 3);
    CHECK_FALSE(first.redirect_append_scan(3, {0, 2, 3}));
    // These are logical device IDs only. Exercise the retry on the fixture device.
    prior->paimon_tried_devices = 0;
    prior->set_preferred_device_id(0);
    auto cold = first.get_estimated_reservation_size_info(nullptr);
    REQUIRE(cold.paimon_scan_floor == run.requested_device.load());
    REQUIRE(cold.reservation_size >= cold.paimon_scan_floor);
    REQUIRE(cold.input_basis == metadata(*original).estimated_bytes());
    global->get_memory_history().record({cold.input_basis, 1, cold.input_basis});
    auto warm = first.get_estimated_reservation_size_info(nullptr);
    REQUIRE(warm.had_history);
    REQUIRE(warm.reservation_size >= cold.paimon_scan_floor);
    REQUIRE(run.starts.load() == 0);
    prior->set_reservation(nullptr, {.exclude_from_history = true});
    try {
      compute(first);
      FAIL("missing pre-take retry");
    } catch (pipe::task_reschedule_exception& error) {
      if (launch) {
        auto const& retry = dynamic_cast<pipe::cuda_launch_reschedule_exception const&>(error);
        REQUIRE(retry.get_cuda_error_code() == static_cast<int>(cudaErrorLaunchOutOfResources));
      } else {
        REQUIRE(dynamic_cast<pipe::oom_reschedule_exception*>(&error) != nullptr);
        REQUIRE((dynamic_cast<pipe::host_staging_reschedule_exception*>(&error) != nullptr) ==
                staging);
        if (staging) REQUIRE(prior->get_retry_reservation_floor() == 0);
      }
      REQUIRE(error.get_resume_operator_index() == 0);
      input = error.release_intermediate_data();
      REQUIRE(input.get() == original);
      // As in the executor, register the successor before retiring the first task.
      auto next = std::make_unique<pipe::gpu_pipeline_task_local_state>(
        std::move(input), error.get_resume_operator_index());
      next->retry_count      = prior->retry_count + 1;
      next->original_task_id = first.get_task_id();
      next->inherit_retry_reservation_floor(*prior);
      next->set_reservation(nullptr, {.exclude_from_history = true});
      retry_task = first.create_rescheduled_task(2, std::move(next));
    }
  }
  REQUIRE(retry_task);
  REQUIRE_FALSE(reader.finalized.load());
  REQUIRE_FALSE(pipeline->is_pipeline_finished());
  REQUIRE(run.live.load() == 1);
  {
    detail::read_retirement_test_hooks hooks(detail::read_checkpoint::COPY);
    try {
      compute(*retry_task);
      FAIL("missing terminal failure");
    } catch (sirius::memory::host_staging_out_of_memory const& error) {
      REQUIRE(staging);
      REQUIRE(std::string_view(error.what()).find("after append take") != std::string_view::npos);
    } catch (rmm::out_of_memory const& error) {
      REQUIRE_FALSE(staging);
      REQUIRE_FALSE(launch);
      REQUIRE(hooks.checkpoint_reached);
      REQUIRE(std::string_view(error.what()).find("injected scan read failure") !=
              std::string_view::npos);
    } catch (thrust::system_error const& error) {
      REQUIRE(launch);
      REQUIRE(error.code().value() == static_cast<int>(cudaErrorLaunchOutOfResources));
      REQUIRE(std::string_view(error.what()).find("append launch fault") != std::string_view::npos);
    }
  }
  retry_task.reset();
  run.runner.finish();
  REQUIRE_FALSE(run.runner.completion.has_error());
  REQUIRE(run.out->connector->is_closed());
  REQUIRE(reader.calls == 2);
  REQUIRE(run.starts.load() == 1);
  REQUIRE(reader.file.expired());
  REQUIRE(run.opened.load() == split->files.size());
  REQUIRE(run.live.load() == 0);
  REQUIRE(run.claims.load() == 1);
  REQUIRE(run.requested_files.load() == split->files.size());
  REQUIRE(run.finishes.load() == 1);
  if (split->admission != append_split::eligibility::independent_append) {
    group_size expected;
#ifdef SIRIUS_PAIMON_MOR
    if (keyed.merge)
      expected = whole_merge_group(split->files, keyed.merge(0), limits);
    else
#endif
      expected = next_group(split->files, 2, limits, true);
    REQUIRE(expected.device_bytes < limits.device_bytes);
    REQUIRE(run.requested_device.load() == expected.device_bytes);
  }
  scheduled_scan fresh;
  fresh.start(limits, {split}, {}, false, keyed);
  auto reopened = fresh.next();
  auto result   = decode_scheduled(
    metadata(*reopened), 42, 17, stream, cudf::get_current_device_resource_ref(), {}, split.get());
  auto const& source = result->source();
  REQUIRE(source.buffer_limit + limits.workspace_bytes == source.charge.decode_bytes());
  REQUIRE(source.charge.device_bytes == fresh.requested_device.load());
  verify(*result);
  result.reset();
  fresh.runner.finish();
  REQUIRE_FALSE(fresh.runner.completion.has_error());
  REQUIRE(fresh.out->connector->is_closed());
  REQUIRE(fresh.opened.load() == split->files.size());
  REQUIRE(fresh.claims.load() == 1);
  REQUIRE(fresh.live.load() == 0);
}

TEST_CASE("Paimon retries only before the scheduled append take",
          "[scan][paimon_append][paimon_append_retry]")
{
  enum class fault { gpu, launch, staging };
  auto const mode = GENERATE(fault::gpu, fault::launch, fault::staging);
  CAPTURE(mode);
  bool const launch = mode == fault::launch;
  fixture f;
  f.write(4097);
  check_retry(
    launch,
    f.limits,
    f.split,
    {},
    [&](decoded_group const& result) { check_output(result, *f.split, 0); },
    mode == fault::staging);
}

#ifdef SIRIUS_PAIMON_MOR
TEST_CASE("Paimon retries only before taking the scheduled MOR input",
          "[scan][paimon_append][paimon_keyed_retry]")
{
  auto dir = fs::canonical(fs::path(__FILE__).parent_path() / "data/paimon");
  group_limits limits{8, 32 << 20, 64 << 20, 256 << 20, 2 << 20, 64 << 20};
  auto split =
    std::make_shared<append_split>(append_split{2,
                                                0,
                                                0,
                                                {{0, "o_orderkey", 0, 0, false},
                                                 {2147483646, "_SEQUENCE_NUMBER", 0, 0, false},
                                                 {2147483645, "_VALUE_KIND", 0, 0, false, true},
                                                 {1, "o_custkey", 0, 0, true},
                                                 {1073741823, "_KEY_o_orderkey", 0, 0, false}},
                                                {{(dir / "mor-a.parquet").string(), 1717, 51, 0},
                                                 {(dir / "mor-b.parquet").string(), 1698, 51, 0}},
                                                append_split::eligibility::merge,
                                                append_split::mapping::field_ids,
                                                4});
  auto layout = [split](size_t i) {
    if (i) throw std::logic_error("unexpected split");
    return merge_layout{{{split->files[0].path, 51, 2, 994}, {split->files[1].path, 51, 2, 994}},
                        {{{{0}, {1}}}}};
  };

  group_hooks budget;
  std::weak_ptr<uint64_t> storage;
  budget.reserve_resident = [&](uint64_t bytes) {
    auto token = std::make_shared<uint64_t>(bytes);
    storage    = token;
    return token;
  };
  SECTION("resident denial precedes descriptor access and failure returns backing")
  {
    size_t calls = 0;
    auto bind    = [&](group_hooks hooks) {
      return make_append_source(
        {split},
        42,
        17,
        limits,
        [](group_size const&) { return std::make_shared<int>(); },
        [](auto) {},
        [](std::string_view) { return sirius::test::make_test_local_ioctx(); },
        {.merge = [&](size_t) -> merge_layout {
          ++calls;
          throw std::runtime_error("layout conversion");
        }},
        std::move(hooks));
    };
    group_hooks denied;
    denied.reserve_resident = [](uint64_t) { return std::shared_ptr<void const>{}; };
    REQUIRE_THROWS_AS(bind(denied), std::length_error);
    REQUIRE(calls == 0);
    REQUIRE_THROWS_WITH(bind(budget), "layout conversion");
    REQUIRE(calls == 1);
    REQUIRE(storage.expired());
  }
  SECTION("two complete MOR groups can be claimed before either worker finishes")
  {
    auto second = std::make_shared<append_split>(*split);
    ++second->split_index;
    for (auto& file : second->files)
      file.path += ".other";
    size_t layout_calls = 0;
    std::vector<std::weak_ptr<void const>> leases;
    auto source = make_append_source(
      {split, second},
      42,
      17,
      limits,
      [&](group_size const& g) -> std::shared_ptr<void const> {
        REQUIRE(g.files == 2);
        REQUIRE(g.reduction_bytes > 0);
        auto grant = std::make_shared<int>();
        leases.emplace_back(grant);
        return grant;
      },
      [](auto) {},
      [](std::string_view) { return sirius::test::make_test_local_ioctx(); },
      {.merge =
         [split, second, &layout_calls](size_t i) {
           ++layout_calls;
           auto const& files = (i == 0 ? split : second)->files;
           return merge_layout{{{files[0].path, 51, 2, 994}, {files[1].path, 51, 2, 994}},
                               {{{{0}, {1}}}}};
         }},
      budget);
    REQUIRE(layout_calls == 2);
    REQUIRE_FALSE(storage.expired());
    {
      auto a = source.try_claim();
      auto b = source.try_claim();
      REQUIRE(std::holds_alternative<sm::preparation_job>(a));
      REQUIRE(std::holds_alternative<sm::preparation_job>(b));
      REQUIRE(std::holds_alternative<sm::preparation_exhausted>(source.try_claim()));
      REQUIRE(leases.size() == 2);
      REQUIRE_FALSE(leases[0].expired());
      REQUIRE_FALSE(leases[1].expired());
    }
    REQUIRE(layout_calls == 2);
    REQUIRE(leases[0].expired());
    REQUIRE(leases[1].expired());
  }
  SECTION("a denied whole group retries in place and a discarded job returns the grant")
  {
    size_t requests = 0;
    std::weak_ptr<void const> live;
    auto make_source = [&] {
      return make_append_source(
        {split},
        42,
        17,
        limits,
        [&](group_size const& g) -> std::shared_ptr<void const> {
          REQUIRE(g.files == split->files.size());
          REQUIRE(g.device_bytes == limits.device_bytes);
          if (++requests == 1) return {};
          auto grant = std::make_shared<int>();
          live       = grant;
          return grant;
        },
        [](auto) {},
        [](std::string_view) { return sirius::test::make_test_local_ioctx(); },
        {.merge = layout},
        budget);
    };
    auto const decode   = next_group(split->files, 4, limits, false, true);
    limits.device_bytes = decode.device_bytes + 2 * decoded_column_bytes(decode.rows) +
                          deduplicate_workspace(layout(0), limits.files) - 1;
    REQUIRE_THROWS_AS(make_source(), std::length_error);
    REQUIRE(requests == 0);
    ++limits.device_bytes;
    auto source = make_source();
    REQUIRE(std::holds_alternative<sm::preparation_pending>(source.try_claim()));
    REQUIRE(live.expired());
    {
      auto job = source.try_claim();
      REQUIRE(std::holds_alternative<sm::preparation_job>(job));
      REQUIRE_FALSE(live.expired());
    }
    REQUIRE(live.expired());
    REQUIRE(requests == 2);
  }
  SECTION("retry only before take")
  {
    bool const launch = GENERATE(false, true);
    CAPTURE(launch);
    check_retry(launch, limits, split, {.merge = layout}, [](decoded_group const& result) {
      REQUIRE(result.source().merge_plan);
      REQUIRE(result.view().num_rows() == 102);
      auto keys = download<int64_t>(result.view().column(0).head(), 102);
      REQUIRE(keys.front() == 2);
      REQUIRE(keys.back() == 994);
      REQUIRE(std::equal(keys.begin(), keys.begin() + 51, keys.begin() + 51));
      REQUIRE(std::adjacent_find(keys.begin(), keys.begin() + 51, std::greater_equal<>{}) ==
              keys.begin() + 51);
      REQUIRE(result.view().column(2).type().id() == cudf::type_id::INT8);
    });
  }
}

#endif
#ifdef SIRIUS_PAIMON_DV
TEST_CASE("Paimon retries only before taking the scheduled DV input",
          "[scan][paimon_append][paimon_keyed_retry]")
{
  auto dir = fs::canonical(fs::path(__FILE__).parent_path() / "data/paimon");
  group_limits limits{8, 32 << 20, 64 << 20, 256 << 20, 2 << 20, 64 << 20};
  auto split = std::make_shared<append_split>(append_split{
    4,
    0,
    0,
    {{0, "o_orderkey", 0, 0, false},
     {1, "o_custkey", 0, 0, true},
     {2147483646, "_SEQUENCE_NUMBER", 0, 0, false},
     {2147483645, "_VALUE_KIND", 0, 0, false, true},
     {1073741823, "_KEY_o_orderkey", 0, 0, false}},
    {{(dir / "dv-a.parquet").string(), 1366, 4, 0}, {(dir / "dv-b.parquet").string(), 1281, 3, 0}},
    append_split::eligibility::raw_dv,
    append_split::mapping::field_ids,
    2});

  SECTION("out-of-order raw DV tasks retain their own descriptor offsets, masks and grants")
  {
    limits.execution_slots   = 2;
    limits.preparation_depth = 2;
    auto layout              = std::make_shared<read_layout>();
    layout->ends             = {1, 2};
    std::vector<uint64_t> reserved, returned;
    group_hooks hooks{};
    hooks.dv_capacity_bytes = 22;
    hooks.available         = [&] {
      return group_capacity{limits.host_bytes, limits.device_bytes, 2, 2, 22};
    };
    hooks.notify_prepared = [&](auto const& lease) {
      returned.push_back(*std::static_pointer_cast<uint64_t const>(lease));
    };
    keyed_read keyed{};
    keyed.scratch = [](size_t i, size_t offset) {
      REQUIRE(offset == 0);
      return 21 + i;
    };
    keyed.read = [](prepared_group const& g, sm::preparation_stop_token) {
      REQUIRE(g.charge.files == 1);
      return std::vector<file_deletions>{
        {g.positions.domain()->files.at(0),
         std::vector<uint8_t>{static_cast<uint8_t>(1 << g.first_file)}}};
    };
    auto source = make_packed_append_source(
      {split},
      42,
      17,
      limits,
      [&](group_size const& g) -> std::shared_ptr<void const> {
        reserved.push_back(g.dv_bytes);
        if (reserved.size() == 1) return {};
        return std::make_shared<uint64_t>(g.dv_bytes);
      },
      [](auto) {},
      [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
      hooks,
      keyed,
      layout);
    REQUIRE(std::holds_alternative<sm::preparation_pending>(source.try_claim()));
    auto a     = std::get<sm::preparation_job>(source.try_claim());
    auto b     = std::get<sm::preparation_job>(source.try_claim()).run({});
    auto first = a.run({});
    REQUIRE(reserved == std::vector<uint64_t>{21, 21, 22});
    REQUIRE(returned == std::vector<uint64_t>{22, 21});
    rmm::cuda_stream stream;
    for (size_t i : {1, 0}) {
      size_t cursor = 0;
      auto batch    = source.coalescer->advance(i ? *b : *first, cursor, 1).batch;
      REQUIRE(batch);
      REQUIRE(append_identity(*batch)->files == 1);
      auto result = decode_scheduled(
        *batch, 42, 17, stream, cudf::get_current_device_resource_ref(), {}, split.get());
      auto const& data = result->source();
      REQUIRE(data.first_file == i);
      REQUIRE(data.positions.resolve(0) == std::pair<size_t, int64_t>{0, 0});
      REQUIRE(data.deletions.at(0).source.identity == split->files.at(i).path);
      REQUIRE(std::get<std::vector<uint8_t>>(data.deletions.at(0).mask).at(0) == (1 << i));
    }
    REQUIRE(std::holds_alternative<sm::preparation_exhausted>(source.try_claim()));
  }

  SECTION("a packed DV read can shorten inside its first descriptor and resume the tail")
  {
    fixture tmp;
    auto seed = split->files.front();
    split->files.resize(1);
    for (int i = 1; i <= 2; ++i) {
      auto copy = seed;
      copy.path = (fs::path(tmp.dir) / std::to_string(i)).string();
      fs::copy_file(seed.path, copy.path);
      split->files.push_back(copy);
    }
    auto layout     = std::make_shared<read_layout>();
    layout->ends    = {2, 3};
    uint64_t chunks = 0;
    uint64_t footer = 0;
    std::vector<size_t> seen;
    auto build = [&] {
      return make_packed_append_source(
        {split},
        42,
        17,
        limits,
        [](auto const&) { return std::make_shared<int>(1); },
        [](auto) {},
        [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
        {.available = [&] { return group_capacity{limits.host_bytes, limits.device_bytes, 1, 1}; }},
        {.read =
           [&](prepared_group const& g, sm::preparation_stop_token) {
             REQUIRE(g.charge.files == 1);
             if (limits.handle_share == 6 && !g.first_file) {
               REQUIRE(g.attempted_files == 3);
               REQUIRE(std::string_view{g.shrink} == "workspace");
               REQUIRE(g.footer_bytes == footer);
             }
             seen.push_back(g.first_file);
             chunks = g.projected_chunks;
             footer = g.footer_bytes;
             return std::vector<file_deletions>{
               {g.positions.domain()->files.at(0), no_deletions{}}};
           }},
        layout);
    };
    auto advance = [](auto& source) {
      auto claim    = source.try_claim();
      auto prepared = std::get<sm::preparation_job>(claim).run({});
      size_t cursor = 0;
      auto step     = source.coalescer->advance(*prepared, cursor, 1);
      REQUIRE(step.batch);
    };
    limits.handle_share = 2;
    {
      auto single = build();
      advance(single);
    }
    REQUIRE(chunks > 0);
    seen.clear();
    limits.workspace_bytes = chunks;
    limits.handle_share    = 6;
    auto source            = build();
    for (int i = 0; i < 3; ++i)
      advance(source);
    REQUIRE(seen == std::vector<size_t>{0, 1, 2});
    REQUIRE(std::holds_alternative<sm::preparation_exhausted>(source.try_claim()));
  }
  SECTION("reserve_prefix recheck refreshes DV scratch snapshot before re-claiming")
  {
    fixture tmp;
    auto third = split->files.back();
    third.path = (fs::path(tmp.dir) / "dv-c.parquet").string();
    fs::copy_file(split->files.back().path, third.path);
    split->files.push_back(std::move(third));
    limits.execution_slots   = 1;
    limits.preparation_depth = 1;
    auto layout              = std::make_shared<read_layout>();
    layout->ends             = {1, 2, 3};
    uint64_t live_dv         = 30;
    std::vector<uint64_t> tried_dv;
    group_hooks hooks{};
    hooks.dv_capacity_bytes = 30;
    hooks.available         = [&] {
      return group_capacity{limits.host_bytes, limits.device_bytes, 1, 1, live_dv};
    };
    keyed_read keyed{};
    keyed.scratch = [](size_t segment, size_t offset) -> uint64_t {
      REQUIRE(offset == 0);
      return segment == 0 ? 10 : (segment == 1 ? 12 : 25);
    };
    keyed.read = [](prepared_group const& g, sm::preparation_stop_token) {
      REQUIRE(g.charge.files == 1);
      REQUIRE(g.reserve_attempts == 2);
      REQUIRE(g.available.dv_bytes == 11);
      return std::vector<file_deletions>{{g.positions.domain()->files.at(0), no_deletions{}}};
    };
    auto source = make_packed_append_source(
      {split},
      42,
      17,
      limits,
      [&](group_size const& g) -> std::shared_ptr<void const> {
        tried_dv.push_back(g.dv_bytes);
        if (tried_dv.size() == 1) {
          // Concurrent DV contention reduces available scratch before recheck runs.
          live_dv = 11;
          return {};
        }
        if (g.dv_bytes > live_dv) return {};
        return std::make_shared<uint64_t>(g.dv_bytes);
      },
      [](auto) {},
      [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
      hooks,
      keyed,
      layout);
    auto claim    = source.try_claim();
    auto prepared = std::get<sm::preparation_job>(claim).run({});
    size_t cursor = 0;
    auto step     = source.coalescer->advance(*prepared, cursor, 1);
    REQUIRE(step.batch);
    REQUIRE(tried_dv == std::vector<uint64_t>{25, 10});
  }
  SECTION("high-survival DV mask fits within tight reduction_bytes and capped default resource")
  {
    limits.workspace_bytes = 1 << 20;
    auto const charge      = next_group(split->files, 2, limits, true);
    limits.device_bytes    = charge.device_bytes;
    auto layout            = std::make_shared<read_layout>();
    layout->ends           = {2};
    group_hooks hooks{};
    hooks.available = [&] { return group_capacity{limits.host_bytes, limits.device_bytes, 1, 1}; };
    keyed_read keyed{};
    keyed.read = [](prepared_group const& g, sm::preparation_stop_token) {
      REQUIRE(g.charge.files == 2);
      // Mark 1 row deleted in every file's byte window while retaining the majority (5/7 rows).
      return std::vector<file_deletions>{
        {g.positions.domain()->files.at(0), std::vector<uint8_t>{1}},
        {g.positions.domain()->files.at(1), std::vector<uint8_t>{1}}};
    };
    auto source = make_packed_append_source(
      {split},
      42,
      17,
      limits,
      [](group_size const& g) { return std::make_shared<group_size>(g); },
      [](auto) {},
      [ctx = sirius::test::make_test_local_ioctx()](auto) { return ctx; },
      hooks,
      keyed,
      layout);
    auto prepared = std::get<sm::preparation_job>(source.try_claim()).run({});
    size_t cursor = 0;
    auto step     = source.coalescer->advance(*prepared, cursor, 1);
    REQUIRE(step.batch);

    rmm::cuda_stream stream;
    auto const upstream_ref = cudf::get_current_device_resource_ref();
    cuda::mr::any_resource<cuda::mr::device_accessible> const upstream{upstream_ref};
    rmm::mr::limiting_resource_adaptor total_cap{upstream, charge.device_bytes};
    auto total_ref = ::cuda::mr::device_resource_ref{total_cap};
    struct stream_sync_guard {
      rmm::cuda_stream& s;
      ~stream_sync_guard() noexcept { s.synchronize(); }
    } sync_before_mr_teardown{stream};
    struct restore_device {
      cuda::mr::any_resource<cuda::mr::device_accessible> previous;
      ~restore_device() { cudf::set_current_device_resource(std::move(previous)); }
    } restore{cudf::set_current_device_resource(total_ref)};

    auto decoded  = decode_scheduled(*step.batch, 42, 17, stream, total_ref, {}, split.get());
    auto const& g = decoded->source();
    REQUIRE(g.charge.device_bytes == charge.device_bytes);
    rmm::mr::limiting_resource_adaptor dv_cap{
      cuda::mr::any_resource<cuda::mr::device_accessible>{total_ref}, g.charge.reduction_bytes};
    stream_sync_guard sync_before_dv_cap{stream};
    auto const raw_view  = decoded->view();
    auto masks           = decoded->take_deletions();
    auto const positions = g.positions;
    auto const mask_cap  = deletion_mask_bytes{g.charge.bitmap_bytes,
                                              g.charge.reduction_bytes - g.charge.delivery_bytes};
    auto visible_out =
      apply_deletion_vectors(sirius::op::scan::owning_table_view{std::move(decoded), raw_view},
                             positions,
                             std::move(masks),
                             mask_cap,
                             stream,
                             ::cuda::mr::device_resource_ref{dv_cap});
    REQUIRE(dv_cap.get_allocated_bytes() <= g.charge.reduction_bytes);
    auto delivered = visible_out.release(stream, total_ref);
    stream.synchronize();
    REQUIRE(delivered->num_rows() == 5);
    visible_out = {};
    delivered.reset();
    stream.synchronize();
    CHECK(dv_cap.get_allocated_bytes() == 0);
    CHECK(total_cap.get_allocated_bytes() == 0);

    // Also stress O(rows) default-resource stream-compaction scratch at 65,536 rows
    // (8,192 active byte windows, 87.5% survival = 57,344 surviving rows) against the
    // exact `dv_compaction_scratch_bytes(rows)` bound and `next_group` `reduction_bytes`.
    constexpr int64_t rows_64k = 65536;
    file const synthetic_64k{"/dv-64k", 64 << 10, rows_64k, 0};
    auto limits_64k         = limits;
    limits_64k.device_bytes = 64 << 20;
    auto const charge_64k   = next_group({&synthetic_64k, 1}, 2, limits_64k, true);
    auto const scratch_max  = dv_compaction_scratch_bytes(rows_64k);
    std::vector<std::unique_ptr<cudf::column>> cols_64k;
    cols_64k.push_back(cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT64},
                                                     rows_64k,
                                                     cudf::mask_state::UNALLOCATED,
                                                     stream,
                                                     upstream_ref));
    cols_64k.push_back(cudf::make_fixed_width_column(cudf::data_type{cudf::type_id::INT64},
                                                     rows_64k,
                                                     cudf::mask_state::ALL_VALID,
                                                     stream,
                                                     upstream_ref));
    REQUIRE(cudaMemsetAsync(
              cols_64k[0]->mutable_view().head(), 0, rows_64k * sizeof(int64_t), stream.value()) ==
            cudaSuccess);
    REQUIRE(cudaMemsetAsync(
              cols_64k[1]->mutable_view().head(), 0, rows_64k * sizeof(int64_t), stream.value()) ==
            cudaSuccess);
    stream.synchronize();

    auto domain_64k = std::make_shared<sirius::op::scan::lineage_domain>();
    domain_64k->files.push_back({synthetic_64k.path, rows_64k});
    domain_64k->file_runs.push_back({0, 0, rows_64k});
    sirius::op::scan::row_lineage lineage_64k{sirius::op::scan::row_position_state::identity,
                                              domain_64k};
    std::vector<file_deletions> masks_64k{
      {domain_64k->files.front(), std::vector<uint8_t>(rows_64k / 8, uint8_t{0x01})}};

    rmm::mr::limiting_resource_adaptor dv_cap_64k{upstream, charge_64k.reduction_bytes};
    rmm::mr::limiting_resource_adaptor scratch_cap_64k{upstream, scratch_max};
    rmm::mr::statistics_resource_adaptor scratch_stats_64k{
      cuda::mr::any_resource<cuda::mr::device_accessible>{
        ::cuda::mr::device_resource_ref{scratch_cap_64k}}};
    stream_sync_guard sync_64k{stream};
    {
      restore_device guard_64k{
        cudf::set_current_device_resource(::cuda::mr::device_resource_ref{scratch_stats_64k})};
      auto compacted_64k = apply_deletion_vectors(
        sirius::op::scan::owning_table_view{std::make_unique<cudf::table>(std::move(cols_64k))},
        lineage_64k,
        std::move(masks_64k),
        {charge_64k.bitmap_bytes, charge_64k.reduction_bytes - charge_64k.delivery_bytes},
        stream,
        ::cuda::mr::device_resource_ref{dv_cap_64k});
      REQUIRE(compacted_64k.num_rows() == (rows_64k / 8) * 7);
      CHECK(dv_cap_64k.get_allocated_bytes() <= charge_64k.reduction_bytes);
      CHECK(scratch_cap_64k.get_allocated_bytes() == 0);
      auto const peak = scratch_stats_64k.get_bytes_counter().peak;
      CHECK(peak > 0);
      CHECK(static_cast<uint64_t>(peak) <= scratch_max);
    }
    stream.synchronize();
    CHECK(dv_cap_64k.get_allocated_bytes() == 0);
    CHECK(scratch_cap_64k.get_allocated_bytes() == 0);
  }
  SECTION("fixed DV files have independent jobs and physical coordinates")
  {
    limits.handle_share = 2;
    scheduled_scan run;
    run.capacity = 2;
    auto held    = run.runner.make_hold();
    run.start(
      limits,
      {split},
      {},
      false,
      {.read = [held](prepared_group const& g, sm::preparation_stop_token) {
        if (!g.first_file) held->wait(10s);
        return std::vector<file_deletions>{{g.positions.domain()->files.at(0), no_deletions{}}};
      }});
    auto guard = run.runner.shutdown_guard();
    REQUIRE(held->await(10s));
    auto later = run.next();
    REQUIRE(append_identity(metadata(*later))->first_file == 1);
    held->release();
    auto earlier = run.next();
    REQUIRE(append_identity(metadata(*earlier))->first_file == 0);
    REQUIRE(run.live.load() == 2);
    later.reset();
    earlier.reset();
    run.runner.finish();
    REQUIRE_FALSE(run.runner.completion.has_error());
    REQUIRE(run.live.load() == 0);
    REQUIRE(run.claims.load() == 2);
  }

  SECTION("a stopped DV reader distinguishes normal EOS, cancellation and read errors")
  {
    enum class outcome { eos, cancel, failure };
    auto const mode = GENERATE(outcome::eos, outcome::cancel, outcome::failure);
    CAPTURE(mode);
    scheduled_scan run;
    auto held  = run.runner.make_hold();
    auto error = std::make_exception_ptr(std::runtime_error("DV read failed"));
    auto reason =
      mode == outcome::cancel ? sm::stop_reason::user_cancel : sm::stop_reason::normal_eos;
    run.start(
      limits,
      {split},
      {},
      true,
      {.read = [held, mode, error](prepared_group const&,
                                   sm::preparation_stop_token stop) -> std::vector<file_deletions> {
        held->wait(10s);
        if (!stop.stop_requested()) throw std::logic_error("expected stopped DV reader");
        if (mode == outcome::failure) std::rethrow_exception(error);
        throw sirius::query_interrupted{};
      }});
    REQUIRE(held->await(10s));
    REQUIRE(run.requested_device.load() == next_group(split->files, 2, limits, true).device_bytes);
    run.runner.coordinator.request_stop(reason);
    held->release();
    run.runner.finish();
    REQUIRE(run.first_stop == reason);
    REQUIRE_FALSE(run.published.try_acquire());
    REQUIRE(run.out->connector->is_closed());
    REQUIRE(run.live.load() == 0);
    auto terminal = run.runner.completion.terminal_error();
    if (mode == outcome::eos) {
      REQUIRE_FALSE(terminal);
    } else if (mode == outcome::failure) {
      REQUIRE(terminal == error);
    } else {
      REQUIRE(terminal);
      REQUIRE_THROWS_AS(std::rethrow_exception(terminal), sirius::query_interrupted);
    }
  }
  SECTION("retry only before take")
  {
    bool const launch = GENERATE(false, true);
    CAPTURE(launch);
    auto read = [](prepared_group const& group, sm::preparation_stop_token) {
      auto const& files = group.positions.domain()->files;
      return std::vector<file_deletions>{{files.at(0), std::vector<uint8_t>{15}},
                                         {files.at(1), no_deletions{}}};
    };
    check_retry(launch, limits, split, {.read = read}, [](decoded_group const& result) {
      REQUIRE(result.view().num_rows() == 7);
      auto keys = download<int64_t>(result.view().column(0).head(), 7);
      std::vector<int64_t> expected{2, 6789, 186789, 3552389, 6789, 186789, 3552389};
      REQUIRE(keys == expected);
      REQUIRE(result.source().positions.domain()->file_runs.size() == 2);
    });
  }
}
#endif
#endif
}  // namespace
