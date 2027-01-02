// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "io/bulk_read.hpp"
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/paimon/append_packed_source.hpp"
#include "op/scan/paimon/append_packing.hpp"
#include "op/scan/parquet_metadata.hpp"
#include "op/scan/sirius_gpu_scan_operator_data.hpp"
#include "scan/paimon_append_test_fixture.hpp"
#include "sirius/exception.hpp"
#include "util/env_guard.hpp"
#include "utils/test_paths.hpp"

#include <cudf/utilities/memory_resource.hpp>

#include <rmm/cuda_stream.hpp>
#include <rmm/mr/statistics_resource_adaptor.hpp>

#include <catch.hpp>
#include <cucascade/io/cache/metadata_store.hpp>
#include <cucascade/memory/memory_reservation_manager.hpp>
#include <cucascade/memory/reservation_manager_configurator.hpp>
#include <utils/local_ioctx.hpp>
#include <utils/tracking_local_ioctx.hpp>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <functional>
#include <iostream>
#include <memory>
#include <span>
#include <sstream>
#include <stop_token>
#include <system_error>
#include <utility>
#include <vector>

namespace {
using namespace sirius::op::scan::paimon_parquet;
using namespace sirius::op::scan::paimon_parquet::append_test;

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
    auto& split          = *f.split;
    auto writer          = split.fields;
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
  f.write(5000, "ZSTD", "i");
  auto& target_file   = f.split->files.front();
  target_file.mapping = {{f.split->fields[0], f.split->fields[0]},
                         {f.split->fields[1], f.split->fields[1]}};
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
    CHECK(download<int64_t>(batch->view().column(1).head(), 1) == std::vector<int64_t>{4200});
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
      {filter_node{
         filter_node::op::greater_or_equal, 41, {{filter_literal::kind::bigint, 4990}}, {}},
       filter_node{filter_node::op::is_null, 11, {}, {}}}};
    auto prepared = f.open(0);
    REQUIRE(prepared->row_groups == 1);
    auto batch = decode(std::move(prepared), stream, cudf::get_current_device_resource_ref(), {});
    stream.synchronize();
    CHECK(batch->view().num_rows() == 10);
    batch.reset();
    REQUIRE(f.lease.expired());
  }
}

TEST_CASE("Paimon filters physical INT64 decimals and retains residual NULL rows",
          "[scan][paimon_append][paimon_decimal_filter]")
{
  using op   = filter_node::op;
  using kind = filter_literal::kind;
  fixture f;
  auto const precision = GENERATE(12, 15);
  auto const bulk      = GENERATE(false, true);
  CAPTURE(precision, bulk);
  f.split->fields.front().precision = precision;
  auto path                         = (fs::path(f.dir) / "decimal.parquet").string();
  // One all-NULL group, one constant group, and four rows straddling zero.
  auto result = f.con.Query(
    "COPY (SELECT i::BIGINT AS k, (CASE WHEN i<2048 THEN NULL WHEN i<4096 THEN -1.25 "
    "WHEN i=4096 THEN NULL WHEN i=4097 THEN -1.25 WHEN i=4098 THEN 0.00 ELSE 9.99 END)::DECIMAL(" +
    std::to_string(precision) + ",2) AS v FROM range(4100) t(i)) TO " +
    duckdb::Value(path).ToSQLString() +
    " (FORMAT PARQUET, ROW_GROUP_SIZE 2048, FIELD_IDS {k:41,v:11})");
  if (result->HasError()) FAIL(result->GetError());
  f.split->files.push_back({path, static_cast<int64_t>(fs::file_size(path)), 4100, 4});
  auto ctx = sirius::test::make_test_local_ioctx();
  sirius::io::bulk_read_registration registration;
  if (bulk) registration = sirius::io::bulk_read_registration(*ctx);
  rmm::cuda_stream stream;
  auto check = [&](
                 filter_node hint, std::vector<cudf::size_type> groups, std::vector<int64_t> tail) {
    CAPTURE(hint.operation);
    f.split->files.front().pushdown_filter = std::move(hint);
    auto prepared                          = f.open(0, ctx);
    REQUIRE(prefers_bulk_materialize(prepared->sources, prepared->options) == bulk);
    auto const& src = prepared->sources.front();
    REQUIRE(src.metadata->schema.at(2).type == cudf::io::parquet::Type::INT64);
    REQUIRE(src.row_group_indices == groups);
    std::vector<int64_t> keys;
    for (auto g : groups) {
      if (g == 2) continue;
      for (int i = 0; i < 2048; ++i)
        keys.push_back(g * 2048 + i);
    }
    REQUIRE(prepared->selected_rows == keys.size() + 4);
    keys.insert(keys.end(), tail.begin(), tail.end());
    auto batch = decode(std::move(prepared), stream, cudf::get_current_device_resource_ref(), {});
    auto view  = batch->view();
    REQUIRE(download_required_int64(view.column(1)) == keys);
    auto col = view.column(0);
    REQUIRE(col.type() == cudf::data_type(cudf::type_id::DECIMAL64, -2));
    auto cents = download<int64_t>(col.head(), keys.size());
    std::vector<cudf::bitmask_type> mask;
    if (col.nullable())
      mask = download<cudf::bitmask_type>(col.null_mask(), (keys.size() + 31) / 32);
    for (size_t i = 0; i < keys.size(); ++i) {
      auto k     = keys[i];
      bool valid = mask.empty() || ((mask[i / 32] >> (i % 32)) & 1);
      if (valid != (k >= 2048 && k != 4096)) FAIL("Incorrect decimal validity at " << k);
      if (valid && cents[i] != (k == 4099 ? 999 : k == 4098 ? 0 : -125))
        FAIL("Incorrect unscaled decimal at " << k);
    }
  };
  auto type = precision == 12 ? kind::decimal12 : kind::decimal15;
  filter_literal lo{type, -125}, hi{type, 999};
  check({op::equal, 11, {lo}, {}}, {1, 2}, {4097});
  check({op::not_equal, 11, {lo}, {}}, {2}, {4098, 4099});
  check({op::less_than, 11, {{type, 0}}, {}}, {1, 2}, {4097});
  check({op::less_or_equal, 11, {lo}, {}}, {1, 2}, {4097});
  check({op::greater_or_equal, 11, {hi}, {}}, {2}, {4099});
  check({op::in_list, 11, {lo, hi}, {}}, {1, 2}, {4097, 4099});
  check({op::not_in_list, 11, {lo, hi}, {}}, {2}, {4098});
  // NULL tests are footer-only. The SQL residual must still see the entire mixed group.
  filter_node nulls{op::is_null, 11, {}, {}};
  check(nulls, {0, 2}, {4096, 4097, 4098, 4099});
  check({op::is_not_null, 11, {}, {}}, {1, 2}, {4096, 4097, 4098, 4099});
  check(
    {op::or_op, -1, {}, {{op::not_equal, 11, {lo}, {}}, nulls}}, {0, 2}, {4096, 4097, 4098, 4099});
  CHECK(f.lease.expired());
}

TEST_CASE("Paimon reader preserves SQL truth for nullable cross-column OR",
          "[scan][paimon_append][paimon_nullable_or]")
{
  fixture f;
  f.split->fields = {{0, "pos", 0, 0, true}, {1, "a", 0, 0, true}, {2, "b", 0, 0, true}};
  auto path       = (fs::path(f.dir) / "nullable.parquet").string();
  // Physical INT64 is required for both predicate columns. Duplicate payloads
  // and a separate ordinal expose both dropped matches and extra rows.
  auto result = f.con.Query(
    "COPY (SELECT i::BIGINT AS pos, x::BIGINT AS a, y::BIGINT AS b FROM (VALUES "
    "(0,1,NULL),(1,NULL,2),(2,NULL,NULL),(3,0,NULL),(4,NULL,0),(5,1,2),"
    "(6,0,0),(7,1,NULL)) t(i,x,y) ORDER BY i) TO " +
    duckdb::Value(path).ToSQLString() + " (FORMAT PARQUET, FIELD_IDS {pos:0,a:1,b:2})");
  if (result->HasError()) FAIL(result->GetError());
  f.split->files.push_back({path, static_cast<int64_t>(fs::file_size(path)), 8, 4});
  auto ctx        = sirius::test::make_test_local_ioctx();
  auto const bulk = GENERATE(false, true);
  CAPTURE(bulk);
  sirius::io::bulk_read_registration registration;
  if (bulk) registration = sirius::io::bulk_read_registration(*ctx);
  rmm::cuda_stream stream;
  auto read = [&](std::optional<filter_node> hint) {
    f.split->files.front().pushdown_filter = std::move(hint);
    auto group                             = f.open(0, ctx);
    REQUIRE(prefers_bulk_materialize(group->sources, group->options) == bulk);
    REQUIRE(group->selected_rows == 8);
    uint64_t aligned = 0;
    for (auto const& rg : group->sources.front().metadata->row_groups)
      for (auto const& c : rg.columns)
        aligned += rounded_device_bytes(c.meta_data.total_compressed_size);
    REQUIRE(group->aligned_chunks == aligned);
    auto const output = group->buffer_limit - group->charge.compressed_bytes;
    REQUIRE(group->read_buffer_limit() ==
            output + std::max(aligned, group->charge.compressed_bytes));
    REQUIRE(group->read_buffer_limit() + group->projected_chunks <= group->charge.decode_bytes());
    auto batch = decode(std::move(group), stream, cudf::get_current_device_resource_ref(), {});
    auto view  = batch->view();
    REQUIRE(view.num_rows() > 0);
    return download<int64_t>(view.column(0).head(), view.num_rows());
  };
  using op = filter_node::op;
  filter_node a{op::equal, 1, {{filter_literal::kind::bigint, 1}}, {}};
  filter_node b{op::equal, 2, {{filter_literal::kind::bigint, 2}}, {}};
  CHECK(read(std::nullopt) == std::vector<int64_t>{0, 1, 2, 3, 4, 5, 6, 7});
  CHECK(read(a) == std::vector<int64_t>{0, 5, 7});
  filter_node either{op::or_op, -1, {}, {a, b}};
  CHECK(read(either) == std::vector<int64_t>{0, 1, 5, 7});
  CHECK(read(filter_node{op::or_op, -1, {}, {b, a}}) == std::vector<int64_t>{0, 1, 5, 7});
  a.operation = op::in_list;
  a.literals.push_back({filter_literal::kind::bigint, 99});
  CHECK(read(filter_node{op::or_op, -1, {}, {a, b}}) == std::vector<int64_t>{0, 1, 5, 7});
  filter_node tail{op::greater_than, 0, {{filter_literal::kind::bigint, 0}}, {}};
  CHECK(read(filter_node{op::and_op, -1, {}, {tail, either}}) == std::vector<int64_t>{1, 5, 7});
  CHECK(f.lease.expired());
}

TEST_CASE("Paimon append reads the name-bound fixed decimal fixture only with explicit mapping",
          "[scan][paimon_append]")
{
  fixture f;
  f.split->fields = {{0, "id", 0, 0, false}, {1, "amount", 12, 2, true}};
  auto dir        = sirius::test::test_project_root() / "test/cpp" /
             "integration/data/paimon_conformance/warehouse/reference.db/append_basic/bucket-0";
  for (auto const& [name, rows] : std::vector<std::pair<std::string, int>>{
         {"data-d4e61164-1465-4a7e-9d93-a24709c43615-0.parquet", 3},
         {"data-0e37a213-7502-41ca-a735-1ce737074985-0.parquet", 1}}) {
    auto path = fs::absolute(dir / name);
    f.split->files.push_back({path.string(), static_cast<int64_t>(fs::file_size(path)), rows, 4});
  }
  REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
  f.split->binding = append_split::mapping::same_schema_names;
  // FLBA statistics and reader literals cannot be interpreted as signed INT64.
  // Even a nonmatching file must reach the SQL residual.
  if (GENERATE(false, true))
    for (auto& file : f.split->files)
      file.pushdown_filter =
        filter_node{filter_node::op::equal, 1, {{filter_literal::kind::decimal12, 1000}}, {}};
  rmm::cuda_stream stream;
  auto ctx = sirius::test::make_test_local_ioctx();
  sirius::io::bulk_read_registration registration;
  bool const prepare_bulk = GENERATE(false, true);
  bool const decode_bulk  = GENERATE(false, true);
  CAPTURE(prepare_bulk, decode_bulk);
  if (prepare_bulk) registration = sirius::io::bulk_read_registration(*ctx);
  auto group = f.open(0, ctx);
  for (auto const& src : group->sources) {
    REQUIRE(src.metadata->schema.at(2).type == cudf::io::parquet::Type::FIXED_LEN_BYTE_ARRAY);
    REQUIRE(src.row_group_indices == std::vector<cudf::size_type>{0});
  }
  REQUIRE(prefers_bulk_materialize(group->sources, group->options) == prepare_bulk);
  if (!decode_bulk)
    registration.reset();
  else if (!prepare_bulk)
    registration = sirius::io::bulk_read_registration(*ctx);
  REQUIRE(prefers_bulk_materialize(group->sources, group->options) == decode_bulk);
  auto batch = decode(std::move(group), stream, cudf::get_current_device_resource_ref(), {});
  auto view  = batch->view();
  REQUIRE(view.num_columns() == 2);
  REQUIRE(view.num_rows() == 4);
  REQUIRE(view.column(1).type() == cudf::data_type(cudf::type_id::DECIMAL64, -2));
  REQUIRE(download_required_int64(view.column(0)) == std::vector<int64_t>({1, 1, 2, 3}));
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
  uint64_t projected = 0, aligned = 0;
  {
    auto group = f.open();
    for (auto const& src : group->sources) {
      REQUIRE(src.metadata->row_groups.size() > 1);
      for (auto const& rg : src.metadata->row_groups) {
        auto const& v = rg.columns.at(2).meta_data;
        REQUIRE(v.path_in_schema.at(0) == "v");
        projected += v.total_uncompressed_size;
        aligned += rounded_device_bytes(v.total_compressed_size);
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
  REQUIRE(exact->aligned_chunks == aligned);
  // No slack at the admission boundary, even if the aligned reads need more.
  exact->aligned_chunks = exact->charge.compressed_bytes + 1;
  REQUIRE(exact->read_buffer_limit() == exact->buffer_limit);
}

// Preserve the verified file identity and schema while varying only cached chunk metadata.
void publish_chunk_metadata(cucascade::io::datasource& source,
                            sirius::op::scan::parquet_metadata const& proof,
                            std::shared_ptr<cudf::io::parquet::FileMetaData> const& meta)
{
  REQUIRE(source.io_ctx()->metadata_store().invalidate(source.get_io_object().object_path()));
  REQUIRE(source.store_metadata(
    std::make_shared<sirius::op::scan::parquet_metadata>(meta,
                                                         proof.footer_byte_len(),
                                                         proof.encryption_evidence,
                                                         proof.original_schema,
                                                         proof.arrow_schema,
                                                         proof.original_logical_annotations,
                                                         proof.built_for_identity,
                                                         proof.original_required_fields)));
}

TEST_CASE("Paimon predicates only trust current INT64 statistics with type order",
          "[scan][paimon_append][paimon_chunk_bounds]")
{
  namespace pq = cudf::io::parquet;
  fixture f;
  f.write(5000, "ZSTD", "i");
  auto ctx    = sirius::test::make_test_local_ioctx();
  auto seed   = f.open(0, ctx);
  auto source = seed->sources.front().datasource;
  auto proof  = std::dynamic_pointer_cast<sirius::op::scan::parquet_metadata>(source->metadata());
  REQUIRE(proof);
  auto meta   = std::make_shared<pq::FileMetaData>(*proof->file_metadata());
  auto& stats = meta->row_groups.front().columns.front().meta_data.statistics;
  REQUIRE(stats.max.has_value());
  REQUIRE(stats.min.has_value());
  REQUIRE(stats.min_value.has_value());
  stats.max_value = stats.min_value;
  REQUIRE(meta->column_orders.has_value());
  REQUIRE(meta->column_orders->at(0).type == pq::ColumnOrder::TYPE_ORDER);
  std::vector<cudf::size_type> expected{0};
  SECTION("type order") { expected.clear(); }
  SECTION("no order") { meta->column_orders.reset(); }
  SECTION("undefined order") { meta->column_orders->at(0).type = pq::ColumnOrder::UNDEFINED; }
  publish_chunk_metadata(*source, *proof, meta);
  seed.reset();
  f.split->files.front().pushdown_filter =
    filter_node{filter_node::op::equal, 41, {{filter_literal::kind::bigint, 1000}}, {}};
  auto prepared = f.open(0, ctx);
  REQUIRE(prepared->sources.at(0).metadata.get() == meta.get());
  CHECK(prepared->sources.at(0).row_group_indices == expected);
}

TEST_CASE("Paimon projected chunks stay between the leading magic and the serialized footer",
          "[scan][paimon_append][paimon_chunk_envelope]")
{
  // Use real local files on both paths. Reporting a non-uring type forces
  // the ordinary cuDF ranges even for a flat, fully linked schema.
  struct ordinary_io final : sirius::test::tracking_local_ioctx {
    cucascade::io::io_context_type type() const noexcept override
    {
      return cucascade::io::io_context_type::restful;
    }
  };
  enum class edge { exact, leading_magic, footer, trailer };
  auto const boundary = GENERATE(edge::exact, edge::leading_magic, edge::footer, edge::trailer);
  bool const uring    = GENERATE(true, false);
  bool const prune    = GENERATE(false, true);
  CAPTURE(boundary, uring, prune);
  fixture f;
  f.write(5000, "ZSTD", "i");
  auto ctx    = uring ? sirius::test::make_test_local_ioctx() : std::make_shared<ordinary_io>();
  auto seed   = f.open(0, ctx);
  auto source = seed->sources.at(0).datasource;
  REQUIRE((source->io_ctx()->type() == cucascade::io::io_context_type::uring) == uring);
  auto proof = std::dynamic_pointer_cast<sirius::op::scan::parquet_metadata>(source->metadata());
  REQUIRE(proof);
  auto meta = std::make_shared<cudf::io::parquet::FileMetaData>(*proof->file_metadata());
  REQUIRE(meta->row_groups.size() >= 3);
  if (prune) {
    // Keep only the middle group. Neither mutated group is to be decoded.
    auto const key = meta->row_groups.front().num_rows;
    f.range        = append_range{41, key, key};
  }
  auto const trailer = f.split->files.front().file_size - 8;
  auto const footer  = trailer - static_cast<int64_t>(proof->footer_byte_len());
  auto& first        = meta->row_groups.front().columns.at(0).meta_data;
  auto& last         = meta->row_groups.back().columns.at(2).meta_data;
  REQUIRE(first.path_in_schema.front() == "k");
  REQUIRE(last.path_in_schema.front() == "v");
  first.dictionary_page_offset = boundary == edge::leading_magic ? 3 : 4;
  first.data_page_offset       = 5;
  last.dictionary_page_offset  = 0;
  auto const end = boundary == edge::trailer ? trailer + 1 : footer + (boundary == edge::footer);
  last.data_page_offset = end - last.total_compressed_size;
  REQUIRE(last.data_page_offset >= 4);
  publish_chunk_metadata(*source, *proof, meta);
  seed.reset();
  REQUIRE(f.lease.expired());
  if (boundary == edge::exact) {
    auto input = f.open(0, ctx);
    REQUIRE(input->sources.at(0).metadata.get() == meta.get());
    CHECK(input->fadvise_hints().front().ranges.empty() == uring);
    if (prune) {
      CHECK(input->sources.at(0).row_group_indices == std::vector<int>{1});
    } else {
      CHECK(input->row_groups == meta->row_groups.size());
    }
  } else {
    REQUIRE_THROWS_WITH(f.open(0, ctx), "Paimon byte range outside file");
  }
  CHECK(f.lease.expired());
}

TEST_CASE("Paimon uring checks projected chunk bounds even when it drops prefetch hints",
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
  auto const footer = bytes - 8 - static_cast<int64_t>(proof->footer_byte_len());
  auto& first       = meta->row_groups.front().columns.at(2).meta_data;
  auto& last        = meta->row_groups.back().columns.at(2).meta_data;
  REQUIRE(last.path_in_schema.at(0) == "v");
  auto publish = [&] {
    publish_chunk_metadata(*source, *proof, meta);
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
    last.data_page_offset                                                 = footer - 1;
    last.dictionary_page_offset                                           = footer - 16;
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
    first.total_compressed_size = last.total_compressed_size = (footer - 4) / 2 + 1;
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
    group->charge.compressed_bytes = grant - 1;
    REQUIRE_THROWS_WITH(decode(std::move(group), stream, mr, {}),
                        Catch::Matchers::ContainsSubstring("Paimon output exceeds group grant"));
    REQUIRE(f.lease.expired());
  }
  SECTION("successful read")
  {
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
  auto& fld  = f.split->fields.front();
  auto& file = f.split->files.front();
  for (auto const& [name, mutate] : std::vector<std::pair<char const*, std::function<void()>>>{
         {"missing", [&] { fld.name = "absent"; }},
         {"wrong ID", [&] { fld.id = 7; }},
         {"scale", [&] { fld.scale = 1; }},
         {"required", [&] { fld.nullable = false; }},
         {"codec", [&] { f.write(2048, "GZIP"); }},
         {"timestamp annotation", [&] { f.write(100, "ZSTD", "TIMESTAMP '2024-01-01'"); }},
         {"unsigned annotation", [&] { f.write(100, "ZSTD", "i::UBIGINT"); }}}) {
    DYNAMIC_SECTION(name)
    {
      mutate();
      REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
    }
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

TEST_CASE("Paimon cancels the general Parquet route before submitting to cuDF",
          "[scan][paimon_append][paimon_append_retirement]")
{
  struct stopping_io final : sirius::test::tracking_local_ioctx {
    mutable std::stop_source stop;
    bool armed{};
    bool prefers_bulk_io() const noexcept override
    {
      if (armed) stop.request_stop();
      return false;
    }
  };
  fixture f;
  f.write(2);
  auto ctx                                      = std::make_shared<stopping_io>();
  auto group                                    = f.open(0, ctx);
  std::weak_ptr<cucascade::io::datasource> file = group->sources.front().datasource;
  auto const reads                              = ctx->counts->calls.load();
  rmm::cuda_stream stream;
  auto mr = cudf::get_current_device_resource_ref();
  sirius::op::scan::parquet_read_metrics metrics;
  // Route selection happens after the initial cancellation check.
  ctx->armed = true;
  try {
    auto table = materialize_parquet_profiled(
      group->sources, group->options, {}, stream, mr, &metrics, ctx->stop.get_token());
    stream.synchronize();
    FAIL("Cancelled general read reached cuDF");
  } catch (std::system_error const& e) {
    REQUIRE(e.code() == std::errc::operation_canceled);
  }
  REQUIRE(ctx->stop.stop_requested());
  CHECK(metrics.decode_begin == decltype(metrics.decode_begin){});
  CHECK(ctx->counts->calls.load() == reads);
  group.reset();
  REQUIRE(file.expired());
  REQUIRE(f.lease.expired());
  ctx->armed    = false;
  auto reopened = decode(f.open(0, ctx), stream, mr, {});
  check_output(*reopened, *f.split, 0);
}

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
    if (res->HasError()) FAIL(res->GetError());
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
  for (auto const& [reason, ids] : {std::pair{"wrong unselected ID", "{id:2, amount:1}"},
                                    std::pair{"swapped IDs", "{id:1, amount:0}"},
                                    std::pair{"missing unselected ID", "{amount:1}"},
                                    std::pair{"missing selected ID", "{id:0}"}}) {
    DYNAMIC_SECTION(reason)
    {
      write(ids);
      REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
      REQUIRE(f.lease.expired());
    }
  }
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
    auto group = f.open(0);
    REQUIRE(group->selected_rows == 4);
    auto const& columns = group->sources.at(0).metadata->row_groups.at(0).columns;
    REQUIRE(group->projected_chunks == uint64_t(columns.at(0).meta_data.total_uncompressed_size +
                                                columns.at(2).meta_data.total_uncompressed_size));
  };
  using op   = filter_node::op;
  auto& hint = split.files.front().pushdown_filter;
  SECTION("stored values are not the partition constant")
  {
    // The file stores 0..3 in unused, but the descriptor supplies 10.
    split.partition = {{5, 10}};
    hint            = filter_node{op::equal, 5, {{filter_literal::kind::bigint, 10}}, {}};
    check_data_only();
  }
  SECTION("a stored non-null column cannot rule out a NULL partition in OR")
  {
    split.partition = {{5, std::nullopt}};
    filter_node null_partition{op::is_null, 5, {}, {}};
    filter_node absent_key{op::equal, 41, {{filter_literal::kind::bigint, 10}}, {}};
    hint = filter_node{op::or_op, -1, {}, {null_partition, absent_key}};
    check_data_only();
  }
  SECTION("omitted")
  {
    split.fields.push_back({6, "p", 0, 0, true});
    split.partition = {{6, std::nullopt}};
    hint            = filter_node{op::is_null, 6, {}, {}};
    check_data_only();
  }
  SECTION("unprojected data columns still prune")
  {
    split.fields.push_back({6, "p", 0, 0, true});
    split.partition = {{6, std::nullopt}};
    hint            = filter_node{op::equal, 5, {{filter_literal::kind::bigint, 10}}, {}};
    REQUIRE(f.open(0)->selected_rows == 0);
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
    fs::absolute(sirius::test::test_project_root() / "test/cpp" /
                 "integration/data/paimon_conformance/warehouse/reference.db/append_basic/bucket-0/"
                 "data-d4e61164-1465-4a7e-9d93-a24709c43615-0.parquet");
  s.files.push_back({path.string(), static_cast<int64_t>(fs::file_size(path)), 3, s.schema_id});
  for (auto const& [name, mutate] : std::vector<std::pair<char const*, std::function<void()>>>{
         {"omitted metadata", [&] { s.fields.pop_back(); }},
         {"unselected required column", [&] { s.fields.back().nullable = true; }},
         {"selected optional column", [&] { s.fields.front().nullable = false; }},
         {"unselected spelling", [&] { s.fields.back().name = "ID"; }}}) {
    DYNAMIC_SECTION(name)
    {
      mutate();
      REQUIRE_THROWS_AS(f.open(), std::invalid_argument);
      REQUIRE(f.lease.expired());
    }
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

TEST_CASE("Paimon append stops bulk submissions and drains issued reads on cancellation",
          "[scan][paimon_append][paimon_append_retirement]")
{
  struct stopping_io final : sirius::test::tracking_local_ioctx {
    explicit stopping_io(size_t n) : tracking_local_ioctx(true), stop_at(n) {}
    size_t const stop_at;
    size_t submitted{};
    std::atomic<size_t> completed_with_lease{};
    std::weak_ptr<void const> lease;
    std::stop_source stop;
    size_t fail_at{};
    bool cancel{true};

    cucascade::exec::semi_future<size_t> device_readv_async_io(
      cucascade::io::io_object const& obj,
      std::span<cucascade::io::slice const> slices,
      ::cuda::stream_ref stream,
      cucascade::io::io_priority priority) noexcept override
    {
      auto const ordinal = ++submitted;
      auto read = tracking_local_ioctx::device_readv_async_io(obj, slices, stream, priority);
      // The actual read has been issued, but its result cannot reach the caller until
      // the datasource installs the completion callback after this method returns.
      if (cancel && ordinal == stop_at) stop.request_stop();
      return std::move(read).defer_value([this, ordinal](size_t bytes) {
        if (!lease.expired()) ++completed_with_lease;
        if (ordinal == fail_at) throw std::system_error(std::make_error_code(std::errc::io_error));
        return bytes;
      });
    }
  };

  // Exercise the single-file reader, the initial issue loop, and the first refill
  // after a full window (max_pending_fetches in parquet_materialize.cpp).
  auto const files   = GENERATE(1u, 2u, 32u + 1);
  auto const stop_at = files == 1 ? 1 : files - 1;
  CAPTURE(files, stop_at);
  fixture f;
  // One null and one distinct value per file.
  for (size_t i = 0; i < files; ++i)
    f.write(2);
  f.limits.handle_share = 2 * files;  // Buffered and direct descriptors.
  auto ctx              = std::make_shared<stopping_io>(stop_at);
  auto group            = f.open(0, ctx);
  REQUIRE(group->charge.files == files);
  REQUIRE(prefers_bulk_materialize(group->sources, group->options));
  ctx->lease = f.lease;
  rmm::cuda_stream stream;
  auto mr   = cudf::get_current_device_resource_ref();
  auto read = [&] {
    return decode(std::move(group), stream, mr, sm::preparation_stop_token{ctx->stop.get_token()});
  };
  SECTION("an error from the last issued read takes precedence over cancellation")
  {
    ctx->fail_at = GENERATE(false, true) ? stop_at : 0;
    CAPTURE(ctx->fail_at);
    try {
      read();
      FAIL("Cancelled bulk read reached the consumer");
    } catch (std::system_error const& e) {
      CHECK(e.code() == (ctx->fail_at ? std::errc::io_error : std::errc::operation_canceled));
    }
  }
  if (stop_at > 1) {
    SECTION("the first asynchronous error alone prevents refill while siblings drain")
    {
      ctx->cancel  = false;
      ctx->fail_at = 1;
      try {
        read();
        FAIL("Failed bulk read reached the consumer");
      } catch (std::system_error const& e) {
        REQUIRE(e.code() == std::errc::io_error);
      }
    }
  }
  SECTION("a failed stream join retains the grant without starting decode")
  {
    namespace detail = sirius::op::scan::detail;
    sirius::util::env_guard trace{"SIRIUS_PAIMON_TRACE", "/dev/null"};
    detail::read_retirement_test_hooks hooks(std::nullopt, true);
    REQUIRE_THROWS_AS(read(), sirius::unjoined_gpu_work);
    auto retained = hooks.retained.get<decoded_group>();
    REQUIRE(retained != nullptr);
    CHECK(retained->source().metrics.device_read_bytes > 0);
    CHECK(retained->source().metrics.decode_begin.time_since_epoch().count() == 0);
    CHECK_FALSE(f.lease.expired());
  }
  CHECK(ctx->stop.stop_requested() == ctx->cancel);
  CHECK(ctx->submitted == stop_at);
  CHECK(ctx->completed_with_lease.load() == stop_at);
  REQUIRE(f.lease.expired());
  group         = f.open(0, ctx);
  ctx->lease    = f.lease;
  auto reopened = decode(std::move(group), stream, mr, {});
  REQUIRE(reopened->source().charge.files == files);
  CHECK(ctx->submitted == stop_at + files);
  CHECK(ctx->completed_with_lease.load() == ctx->submitted);
  check_output(*reopened, *f.split, 0);
}
}  // namespace
