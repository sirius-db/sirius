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

// Scans a distributed plan cannot split are refused while lowering, before the plan is
// distributed: no exchange is connected, so none of this needs NIXL or a second process.

#include <cudf/types.hpp>

#include <catch.hpp>
#include <duckdb.hpp>
#include <duckdb/common/multi_file/multi_file_reader.hpp>
#include <duckdb/common/string_util.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/planner/logical_operator.hpp>
#include <helper/type_conversions.hpp>
#include <op/scan/parquet_scan_types.hpp>
#include <planner/distributed_plan.hpp>
#include <planner/key_range_split.hpp>
#include <planner/sirius_physical_plan_generator.hpp>
#include <planner/substrait_scan_ranges.hpp>
#include <sirius/exception.hpp>
#include <sirius_context.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/sirius_test_env.hpp>

#include <cstdint>
#include <filesystem>
#include <fstream>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

void write_parquet(fs::path const& path)
{
  sirius::test::scoped_sirius_disable disable_sirius;
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto r = con.Query("COPY (SELECT range AS k FROM range(1000)) TO " +
                     sirius::test::sql_literal(path.string()) + " (FORMAT PARQUET);");
  REQUIRE_FALSE(r->HasError());
}

void write_config(fs::path const& yaml_path)
{
  std::ofstream f(yaml_path);
  f << "sirius:\n"
       "  topology:\n"
       "    num_gpus: 1\n"
       "  memory:\n"
       "    gpu:\n"
       "      usage_limit_fraction: 0.2\n"
       "      reservation_limit_fraction: 1.0\n"
       "    host:\n"
       "      capacity_bytes: 4000000000\n"
       "      initial_number_pools: 2\n"
       "      pool_size: 512\n"
       "      block_size: 1048576\n"
       "  executor:\n"
       "    pipeline:\n"
       "      num_threads: 2\n"
       "    task_creator:\n"
       "      num_threads: 1\n"
       "    downgrade:\n"
       "      num_threads: 1\n";
}

void pause_shared_envs()
{
  for (auto* env : {sirius::test::g_shared_env,
                    sirius::test::g_integration_env,
                    sirius::test::g_integration_env_2gpu}) {
    if (env && env->is_active()) { env->pause(); }
  }
}

class physical_planner : public sirius::planner::sirius_physical_plan_generator {
 public:
  using sirius_physical_plan_generator::sirius_physical_plan_generator;

  duckdb::unique_ptr<sirius::op::sirius_physical_operator> plan(
    duckdb::unique_ptr<duckdb::LogicalOperator> logical)
  {
    logical->ResolveOperatorTypes();
    duckdb::ColumnBindingResolver resolver;
    resolver.VisitOperator(*logical);
    return create_plan(*logical);
  }
};

/// Plans @p sql, as worker 1 of 2 when @p distributed, and lowers its scans; returns what lowering
/// threw, or "".
std::string lowering_error(duckdb::Connection& con, std::string const& sql, bool distributed = true)
{
  REQUIRE_FALSE(con.Query("SET gpu_execution = false")->HasError());
  if (distributed) {
    // Worker first: with the peers already set, SET sirius_exchange_worker would connect.
    REQUIRE_FALSE(con.Query("SET sirius_exchange_worker = 1")->HasError());
    REQUIRE_FALSE(con.Query("SET sirius_exchange_peers = '127.0.0.1:1,127.0.0.1:2'")->HasError());
  }
  REQUIRE_FALSE(con.Query("BEGIN TRANSACTION READ ONLY")->HasError());
  physical_planner planner(*con.context);
  auto plan = planner.plan(con.ExtractPlan(sql));
  std::string error;
  try {
    planner.insert_gpu_pipeline_operators(plan);
  } catch (sirius::not_implemented_exception const& e) {
    error = e.what();
  }
  REQUIRE_FALSE(con.Query("ROLLBACK")->HasError());
  return error;
}

}  // namespace

TEST_CASE("a distributed plan refuses scans it cannot split", "[planner][distributed]")
{
  pause_shared_envs();
  sirius::test::scratch_dir scratch{"distributed_scan_refusals"};
  auto const parquet = scratch.path() / "t.parquet";
  write_parquet(parquet);
  auto const config = scratch.path() / "sirius.yaml";
  write_config(config);
  sirius::test::shared_test_env env(config);
  auto con = env.make_connection();

  SECTION("a DuckDB table")
  {
    // A file-backed database: Sirius scans DuckDB storage from one.
    REQUIRE_FALSE(
      con
        .Query("ATTACH " + sirius::test::sql_literal((scratch.path() / "t.db").string()) + " AS f")
        ->HasError());
    REQUIRE_FALSE(con.Query("CREATE TABLE f.t AS SELECT range AS a FROM range(10)")->HasError());
    CHECK_THAT(lowering_error(con, "SELECT sum(a) FROM f.t"),
               Catch::Matchers::ContainsSubstring("distributed execution: a DuckDB table"));
  }

  SECTION("sirius_read_parquet of one URI")
  {
    CHECK_THAT(lowering_error(con,
                              "SELECT sum(k) FROM sirius_read_parquet(" +
                                sirius::test::sql_literal(parquet.string()) + ")"),
               Catch::Matchers::ContainsSubstring("read_parquet of one remote URI"));
  }

  SECTION("file_index or filename of a split table")
  {
    auto const source = "read_parquet(" + sirius::test::sql_literal(parquet.string()) + ")";
    auto const sql    = GENERATE(as<std::string>{},
                              "SELECT file_index, count(*) FROM {} GROUP BY 1",
                              "SELECT count(*) FROM {} WHERE filename <> ''");
    CHECK_THAT(
      lowering_error(con, duckdb::StringUtil::Replace(sql, "{}", source)),
      Catch::Matchers::ContainsSubstring("filename or file_index of a table split across workers"));
  }

  SECTION("a plan that carries its own byte ranges")
  {
    std::map<std::string, std::vector<sirius::planner::scan_byte_range>> ranges;
    ranges[parquet.string()] = {{0, 100}};
    con.context->registered_state->Insert(
      sirius::planner::scan_byte_ranges_state::kStateKey,
      duckdb::make_shared_ptr<sirius::planner::scan_byte_ranges_state>(std::move(ranges)));
    CHECK_THAT(lowering_error(con,
                              "SELECT sum(k) FROM read_parquet(" +
                                sirius::test::sql_literal(parquet.string()) + ")"),
               Catch::Matchers::ContainsSubstring("a plan that carries its own byte ranges"));
    con.context->registered_state->Remove(sirius::planner::scan_byte_ranges_state::kStateKey);
  }

  SECTION("without sirius_exchange_peers, the same scans lower as on one process")
  {
    REQUIRE_FALSE(
      con
        .Query("ATTACH " + sirius::test::sql_literal((scratch.path() / "t.db").string()) + " AS f")
        ->HasError());
    REQUIRE_FALSE(con.Query("CREATE TABLE f.t AS SELECT range AS a FROM range(10)")->HasError());
    CHECK(lowering_error(con, "SELECT sum(a) FROM f.t", false).empty());
    CHECK(lowering_error(con,
                         "SELECT sum(k) FROM sirius_read_parquet(" +
                           sirius::test::sql_literal(parquet.string()) + ")",
                         false)
            .empty());
    CHECK(lowering_error(con,
                         "SELECT file_index, count(*) FROM read_parquet(" +
                           sirius::test::sql_literal(parquet.string()) + ") GROUP BY 1",
                         false)
            .empty());
    std::map<std::string, std::vector<sirius::planner::scan_byte_range>> ranges;
    ranges[parquet.string()] = {{0, 100}};
    con.context->registered_state->Insert(
      sirius::planner::scan_byte_ranges_state::kStateKey,
      duckdb::make_shared_ptr<sirius::planner::scan_byte_ranges_state>(std::move(ranges)));
    CHECK(lowering_error(
            con,
            "SELECT sum(k) FROM read_parquet(" + sirius::test::sql_literal(parquet.string()) + ")",
            false)
            .empty());
    con.context->registered_state->Remove(sirius::planner::scan_byte_ranges_state::kStateKey);
    // Nothing distributed ran, so this process has no distributed session to pay for.
    auto ctx = con.context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
    REQUIRE(ctx);
    CHECK(ctx->distributed() == nullptr);
  }
}

TEST_CASE("a plan description is the same after its bytes", "[planner][distributed]")
{
  using sirius::op::exchange_spec;
  using sirius::planner::decode;
  using sirius::planner::encode;
  using sirius::planner::plan_description;

  plan_description description;
  description.fingerprint = 0xfedcba9876543210ULL;
  exchange_spec hashed;
  hashed.key_columns               = {2, 0};
  hashed.key_cast_types            = {cudf::data_type{cudf::type_id::INT64},
                                      cudf::data_type{cudf::type_id::DECIMAL64, -2}};
  hashed.hash_seed                 = 7;
  hashed.null_keys_to_every_worker = true;
  exchange_spec ranged;
  ranged.routing         = exchange_spec::mode::range;
  ranged.key_columns     = {1, 4};
  ranged.column_order    = {cudf::order::DESCENDING, cudf::order::ASCENDING};
  ranged.null_precedence = {cudf::null_order::AFTER, cudf::null_order::BEFORE};
  exchange_spec key_ranged;
  key_ranged.routing        = exchange_spec::mode::key_range;
  key_ranged.key_columns    = {3};
  key_ranged.key_boundaries = {-5, 1'000'000'000'000};
  exchange_spec gathered;
  gathered.routing      = exchange_spec::mode::gather;
  gathered.target       = 3;
  gathered.ordered      = true;
  description.exchanges = {{hashed, false},
                           {exchange_spec{.routing = exchange_spec::mode::broadcast}, false},
                           {ranged, false},
                           {key_ranged, false},
                           {gathered, true}};
  description.joins     = {{.broadcast = true},
                           {.key_range = plan_description::join::key_range_join::both},
                           {.key_range      = plan_description::join::key_range_join::build,
                            .filters        = plan_description::join::filter_publication::merged,
                            .bloom_keys     = 1024,
                            .filter_streams = 1},
                           {.filters = plan_description::join::filter_publication::cancelled},
                           {.filters        = plan_description::join::filter_publication::merged,
                            .bloom_keys     = std::uint64_t{1} << 20,
                            .filter_streams = 2}};
  description.sorts     = {{.sample_bytes = 201 << 20}};
  description.scans     = {{.files  = {"/data/t/part.0.parquet", "/data/t/part.1.parquet"},
                            .bytes  = {7, 0},
                            .shards = {{{0, 0, 4}}, {{0, 4, 3}}}},
                           {.files          = {"/data/k/part.0.parquet"},
                            .bytes          = {9},
                            .shards         = {{{0, 4, 1}}, {{0, 4, 1}, {0, 6, 1}}},
                            .key_column     = "k",
                            .key_boundaries = {-8, 1'000'000'000'000}},
                           {.files = {"s3://bucket/a", ""}, .bytes = {}, .shards = {{{1, 0, 0}}}}};

  auto const bytes = encode(description);
  CHECK(decode(bytes) == description);
  // An empty description has bytes too: a plan of one scan gathered to worker 0 has few records.
  CHECK(decode(encode(plan_description{})) == plan_description{});
  // What differs in one record differs in the bytes: the workers compare them.
  auto other = description;
  other.joins[4].bloom_keys += 1;
  CHECK(encode(other) != bytes);
  other = description;
  other.scans[1].key_boundaries[0] += 1;
  CHECK(encode(other) != bytes);

  SECTION("bytes that are not a whole description are refused")
  {
    // Every prefix, the empty one too: cut within a number, within a text, or after a record.
    for (std::size_t size = 0; size < bytes.size(); ++size) {
      CAPTURE(size);
      CHECK_THROWS_AS(decode(std::string_view{bytes}.substr(0, size)),
                      sirius::invalid_input_exception);
    }
    CHECK_THROWS_AS(decode(bytes + std::string(8, '\0')), sirius::invalid_input_exception);
    // A count of records that the bytes cannot hold.
    auto many = encode(plan_description{});
    many[16]  = '\x7f';
    many[23]  = '\x7f';
    CHECK_THROWS_AS(decode(many), sirius::invalid_input_exception);
    // Another layout.
    auto later = bytes;
    later[0]   = '\x04';
    CHECK_THROWS_WITH(decode(later), Catch::Matchers::ContainsSubstring("layout 4"));
  }

  SECTION("decode refuses invalid enum values and inconsistent scan records")
  {
    // Numbers of 8 bytes: the layout, the fingerprint and the count of exchanges come first.
    auto const refused = [](plan_description const& of, std::size_t number, char value) {
      auto altered           = encode(of);
      altered.at(8 * number) = value;
      CHECK_THROWS_WITH(decode(altered),
                        Catch::Matchers::ContainsSubstring("where the largest value is"));
    };
    exchange_spec one_key;
    one_key.routing         = exchange_spec::mode::range;
    one_key.key_columns     = {0};
    one_key.column_order    = {cudf::order::ASCENDING};
    one_key.null_precedence = {cudf::null_order::AFTER};
    plan_description one_exchange;
    one_exchange.exchanges = {{one_key, false}};
    REQUIRE(decode(encode(one_exchange)) == one_exchange);
    refused(one_exchange, 3, 5);   // the routing
    refused(one_exchange, 11, 2);  // the key's order
    refused(one_exchange, 13, 2);  // its NULL order
    plan_description one_join;
    one_join.joins.emplace_back();
    refused(one_join, 4, 4);  // which side stays by key range
    refused(one_join, 6, 3);  // what becomes of the join's filters
    // A scan has the size of each of its files, or of none.
    plan_description one_scan;
    one_scan.scans = {{.files = {"/data/a", "/data/b"}, .bytes = {7}}};
    CHECK_THROWS_WITH(decode(encode(one_scan)),
                      Catch::Matchers::ContainsSubstring("1 sizes for a scan of 2 files"));
    // A split names one of the scan's files.
    one_scan.scans = {{.files = {"/data/a"}, .bytes = {7}, .shards = {{{1, 0, 7}}}}};
    CHECK_THROWS_WITH(decode(encode(one_scan)),
                      Catch::Matchers::ContainsSubstring("a split of file 1 of a scan of 1 files"));
  }
}

TEST_CASE("a scan's record holds every worker's shard, and a follower must make the same record",
          "[planner][distributed]")
{
  using sirius::planner::build_shards;
  using sirius::planner::file_byte_range;
  using sirius::planner::plan_description;
  using sirius::planner::plan_scans;
  std::vector<std::string> const files{"/t/a", "/t/b"};
  auto const record = build_shards(files, {{4}, {8}}, 2);
  // The 12 bytes, cut once for both workers: the first 6, then the last 6.
  CHECK(record.bytes == std::vector<std::uint64_t>{4, 8});
  REQUIRE(record.shards.size() == 2);
  CHECK(record.shards[0] == std::vector<file_byte_range>{{0, 0, 4}, {1, 0, 2}});
  CHECK(record.shards[1] == std::vector<file_byte_range>{{1, 2, 6}});
  // A file of no bytes is in the record with its size, and in no worker's shard.
  auto const hollow = build_shards(files, {{0}, {8}}, 2);
  CHECK(hollow.bytes == std::vector<std::uint64_t>{0, 8});
  CHECK(hollow.shards[0] == std::vector<file_byte_range>{{1, 0, 4}});
  CHECK(hollow.shards[1] == std::vector<file_byte_range>{{1, 4, 4}});
  // Remote files are sized by no worker and dealt whole: file i to worker i mod 2.
  auto const remote = build_shards({"s3://b/0", "s3://b/1", "s3://b/2"}, {}, 2);
  CHECK(remote.bytes.empty());
  CHECK(remote.shards[0] == std::vector<file_byte_range>{{0, 0, 0}, {2, 0, 0}});
  CHECK(remote.shards[1] == std::vector<file_byte_range>{{1, 0, 0}});

  SECTION("without a description, the record joins this worker's own")
  {
    plan_scans scans;
    CHECK(scans.bind(record) == record);
    CHECK(scans.made == std::vector<plan_description::scan>{record});
  }

  SECTION("with one, a scan takes the record of its own place, which its own must equal")
  {
    std::vector<plan_description::scan> const given{record, remote};
    auto const follow = [&](plan_description::scan own) {
      plan_scans scans;
      scans.given = &given;
      return scans.bind(std::move(own));
    };
    CHECK(follow(record) == record);
    // Before: a worker cut its own /t/b at the offsets of the described one, and the query
    // returned a wrong answer with no error.
    CHECK_THROWS_WITH(follow(build_shards(files, {{4}, {9}}, 2)),
                      Catch::Matchers::ContainsSubstring(
                        "/t/b has 9 bytes on this worker and 8 bytes in the plan's description"));
    // The first record is not the one of these files, though the second is.
    CHECK_THROWS_WITH(follow(remote),
                      Catch::Matchers::ContainsSubstring(
                        "lists other files for a scan than the plan's description"));
    // A description made for another number of workers gives other shards.
    CHECK_THROWS_WITH(follow(build_shards(files, {{4}, {8}}, 3)),
                      Catch::Matchers::ContainsSubstring("gives 2 workers their shards"));
    // Each record is taken once, in order, and a scan after the last has none.
    plan_scans scans;
    scans.given = &given;
    CHECK(scans.bind(record) == record);
    CHECK(scans.bind(remote) == remote);
    CHECK(scans.bound == 2);
    CHECK(scans.made.empty());
    CHECK_THROWS_WITH(scans.bind(record),
                      Catch::Matchers::ContainsSubstring("more scans than the 2"));
  }

  SECTION("a key-range split must be the description's, though its shards are the same")
  {
    // Row groups at offsets 4 and 500: k in [0, 10] and [15, 20]. A boundary of 8 or 9 gives both
    // the same shares, and a FILTER above the scan keeps other keys.
    plan_description::scan split{.files          = {"/t/k"},
                                 .bytes          = {600},
                                 .shards         = {{{0, 4, 1}}, {{0, 4, 1}, {0, 500, 1}}},
                                 .key_column     = "k",
                                 .key_boundaries = {8}};
    std::vector<plan_description::scan> const given{split};
    auto const follow = [&](plan_description::scan own) {
      plan_scans scans;
      scans.given = &given;
      return scans.bind(std::move(own));
    };
    CHECK(follow(split) == split);
    auto other_boundary           = split;
    other_boundary.key_boundaries = {9};
    CHECK_THROWS_WITH(follow(other_boundary),
                      Catch::Matchers::ContainsSubstring(
                        "splits a scan of 1 files on k at 8, and this worker splits it on k at 9"));
    auto other_column       = split;
    other_column.key_column = "b";
    CHECK_THROWS_WITH(follow(other_column), Catch::Matchers::ContainsSubstring("on b at 8"));
    auto by_bytes = split;
    by_bytes.key_column.clear();
    by_bytes.key_boundaries.clear();
    CHECK_THROWS_WITH(follow(by_bytes),
                      Catch::Matchers::ContainsSubstring("splits it by byte range"));
  }
}

TEST_CASE("assign_files_to_worker takes this worker's share of a table's files",
          "[planner][distributed]")
{
  using sirius::planner::assign_files_to_worker;
  sirius::operator_params params;
  auto const as_worker = [&](std::uint32_t worker, std::size_t world) {
    params.exchange_peers  = std::vector<std::string>(world, "127.0.0.1:1");
    params.exchange_worker = worker;
  };

  SECTION("one worker reads every file whole")
  {
    sirius::op::scan::parquet_ingestible_table_info info;
    assign_files_to_worker(info, {"/a", "/b"}, params);
    CHECK(info.resolved_file_paths == std::vector<std::string>{"/a", "/b"});
    CHECK(info.resolved_file_ranges.empty());
  }

  SECTION("remote files are dealt whole, worker, worker + world, ...")
  {
    as_worker(1, 2);
    sirius::op::scan::parquet_ingestible_table_info info;
    assign_files_to_worker(info, {"s3://b/0", "s3://b/1", "s3://b/2", "s3://b/3"}, params);
    CHECK(info.resolved_file_paths == std::vector<std::string>{"s3://b/1", "s3://b/3"});
    CHECK(info.resolved_file_ranges.empty());
  }

  SECTION("a remote table needs a file per worker")
  {
    as_worker(0, 3);
    sirius::op::scan::parquet_ingestible_table_info info;
    CHECK_THROWS_AS(assign_files_to_worker(info, {"s3://b/0", "s3://b/1"}, params),
                    sirius::not_implemented_exception);
  }

  SECTION("a listed size is used in place of a call to the file system")
  {
    // Neither file exists: only the listed sizes can have cut the ranges.
    as_worker(1, 2);
    sirius::op::scan::parquet_ingestible_table_info info;
    assign_files_to_worker(info, {"/no/such/a", "/no/such/b"}, params, {{4}, {8}});
    CHECK(info.resolved_file_paths == std::vector<std::string>{"/no/such/b"});
    REQUIRE(info.resolved_file_ranges.size() == 1);
    CHECK(info.resolved_file_ranges[0] ==
          std::vector<std::pair<std::uint64_t, std::uint64_t>>{{2, 6}});
    // The scan gets the size the range was cut from, to refuse another file at read time.
    CHECK(info.resolved_file_bytes == std::vector<std::uint64_t>{8});
  }

  SECTION("a scan reads the shard of the record that its plan's scans bind")
  {
    using sirius::planner::build_shards;
    using sirius::planner::plan_scans;
    as_worker(1, 2);
    std::vector<std::string> const files{"/no/such/a", "/no/such/b"};
    plan_scans own;
    sirius::op::scan::parquet_ingestible_table_info info;
    assign_files_to_worker(info, files, params, {{4}, {8}}, &own);
    CHECK(info.resolved_file_paths == std::vector<std::string>{"/no/such/b"});
    // The record joins this worker's own description, and another worker follows it.
    REQUIRE(own.made == std::vector{build_shards(files, {{4}, {8}}, 2)});
    plan_scans follower;
    follower.given = &own.made;
    sirius::op::scan::parquet_ingestible_table_info same;
    assign_files_to_worker(same, files, params, {{4}, {8}}, &follower);
    CHECK(same.resolved_file_ranges == info.resolved_file_ranges);
    CHECK(follower.bound == 1);
    CHECK(follower.made.empty());
  }

  SECTION(
    "a scan split by key range reads its share's row groups, and the record holds every share")
  {
    using sirius::planner::file_byte_range;
    using sirius::planner::plan_scans;
    as_worker(1, 2);
    // A byte at each row group's start: worker 1 reads two row groups of /a and one of /b.
    sirius::planner::key_range_split split;
    split.worker = 1;
    split.shares = {{{0, {{4, 1}}}}, {{0, {{4, 1}, {40, 1}}}, {1, {{4, 1}}}}};
    std::vector<std::string> const files{"/no/such/a", "/no/such/b"};
    plan_scans own;
    sirius::op::scan::parquet_ingestible_table_info info;
    assign_files_to_worker(info, files, params, {{64}, {32}}, &own, &split);
    CHECK(info.resolved_file_paths == files);
    using ranges = std::vector<std::pair<std::uint64_t, std::uint64_t>>;
    CHECK(info.resolved_file_ranges == std::vector<ranges>{{{4, 1}, {40, 1}}, {{4, 1}}});
    CHECK(info.resolved_file_bytes == std::vector<std::uint64_t>{64, 32});
    REQUIRE(own.made.size() == 1);
    CHECK(own.made[0].shards == std::vector<std::vector<file_byte_range>>{
                                  {{0, 4, 1}}, {{0, 4, 1}, {0, 40, 1}, {1, 4, 1}}});
    // A follower that split its table on other boundaries made another record, which is refused.
    plan_scans follower;
    follower.given = &own.made;
    auto other     = split;
    other.shares[0].push_back({1, {{4, 1}}});
    sirius::op::scan::parquet_ingestible_table_info theirs;
    CHECK_THROWS_AS(assign_files_to_worker(theirs, files, params, {{64}, {32}}, &follower, &other),
                    sirius::invalid_input_exception);
  }

  SECTION("a remote table split by key range needs no file per worker, and reads its row groups")
  {
    as_worker(2, 3);
    sirius::planner::key_range_split split;
    split.worker = 2;
    split.shares = {{{0, {{4, 1}}}}, {{0, {{8, 1}}}}, {{1, {{4, 1}}}}};
    sirius::op::scan::parquet_ingestible_table_info info;
    assign_files_to_worker(info, {"s3://b/0", "s3://b/1"}, params, {}, nullptr, &split);
    CHECK(info.resolved_file_paths == std::vector<std::string>{"s3://b/1"});
    CHECK(info.resolved_file_ranges ==
          std::vector<std::vector<std::pair<std::uint64_t, std::uint64_t>>>{{{4, 1}}});
    CHECK(info.resolved_file_bytes.empty());
  }

  SECTION("a file that the file system cannot size is refused as a list of other files is")
  {
    // That kind of error is what tells the other workers; before, this was a filesystem_error.
    as_worker(1, 2);
    sirius::op::scan::parquet_ingestible_table_info info;
    CHECK_THROWS_WITH(assign_files_to_worker(info, {"/no/such/a", "/no/such/b"}, params),
                      Catch::Matchers::ContainsSubstring("cannot size /no/such/a"));
  }

  SECTION("local files are split by byte range, and a worker may get none")
  {
    sirius::test::scratch_dir scratch{"assign_files_to_worker"};
    auto const file = (scratch.path() / "two_bytes").string();
    std::ofstream(file) << "xy";
    // 2 bytes over 3 workers: worker 0's span is empty, workers 1 and 2 get a byte each.
    for (std::uint32_t worker = 0; worker < 3; ++worker) {
      as_worker(worker, 3);
      sirius::op::scan::parquet_ingestible_table_info info;
      assign_files_to_worker(info, {file}, params);
      if (worker == 0) {
        CHECK(info.resolved_file_paths.empty());
      } else {
        CHECK(info.resolved_file_paths == std::vector<std::string>{file});
        REQUIRE(info.resolved_file_ranges.size() == 1);
        CHECK(info.resolved_file_ranges[0] ==
              std::vector<std::pair<std::uint64_t, std::uint64_t>>{{worker - 1, 1}});
      }
    }
  }

  SECTION("a scan that reads file_index is refused")
  {
    as_worker(0, 2);
    sirius::op::scan::parquet_ingestible_table_info info;
    info.virtual_columns.push_back(sirius::op::scan::bound_virtual_column{
      duckdb::MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX,
      "file_index",
      sirius::from_duckdb(duckdb::LogicalType::UBIGINT),
      sirius::op::scan::scan_plan::parquet_virtual_column_kind::FILE_INDEX});
    info.column_ids.emplace_back(duckdb::MultiFileReader::COLUMN_IDENTIFIER_FILE_INDEX);
    CHECK_THROWS_AS(assign_files_to_worker(info, {"s3://b/0", "s3://b/1"}, params),
                    sirius::not_implemented_exception);
  }
}
