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

// GPU-vs-CPU correctness for RIGHT_SEMI / RIGHT_ANTI joins built on the small kept side while the
// large side streams through. DuckDB flips SEMI / ANTI to RIGHT_SEMI / RIGHT_ANTI when the kept
// side is the smaller one, which is the shape these cases produce.

#include "op/sirius_physical_hash_join.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "transparent/sirius_optimizer_extension.hpp"

#include <catch.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/main/settings.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/planner.hpp>
#include <utils/dynamic_filter_test_utils.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/log_test_utils.hpp>
#include <utils/parquet_fixture_utils.hpp>

#include <algorithm>
#include <optional>
#include <string>
#include <vector>

namespace {

/// Plans @p sql with the Sirius plan generator on @p con 's context, without running it.
duckdb::unique_ptr<sirius::op::sirius_physical_operator> sirius_plan(duckdb::Connection& con,
                                                                     std::string const& sql,
                                                                     bool copy_plan = false)
{
  auto& context = *con.context;
  con.Query("BEGIN TRANSACTION");
  duckdb::unique_ptr<sirius::op::sirius_physical_operator> result;
  try {
    duckdb::Parser parser(context);
    parser.ParseQuery(sql);
    REQUIRE(!parser.statements.empty());
    duckdb::Planner planner(context);
    planner.CreatePlan(std::move(parser.statements[0]));
    REQUIRE(planner.plan);
    auto plan = std::move(planner.plan);
    if (duckdb::Settings::Get<duckdb::EnableOptimizerSetting>(context)) {
      duckdb::Optimizer optimizer(*planner.binder, context);
      plan = optimizer.Optimize(std::move(plan));
    }
    if (copy_plan) { plan = sirius::transparent::copy_logical_plan(*plan, context); }
    plan->ResolveOperatorTypes();
    duckdb::ColumnBindingResolver resolver;
    resolver.VisitOperator(*plan);
    sirius::planner::sirius_physical_plan_generator generator(context);
    result = generator.create_plan(std::move(plan));
  } catch (...) {
    con.Query("ROLLBACK");
    throw;
  }
  con.Query("COMMIT");
  return result;
}

void collect_hash_joins(sirius::op::sirius_physical_operator* root,
                        std::vector<sirius::op::sirius_physical_hash_join*>& out)
{
  if (root == nullptr) { return; }
  if (root->type == sirius::op::SiriusPhysicalOperatorType::HASH_JOIN) {
    out.push_back(&root->Cast<sirius::op::sirius_physical_hash_join>());
  }
  for (auto& child : root->children) {
    collect_hash_joins(child.get(), out);
  }
}

/// Number of RIGHT_SEMI / RIGHT_ANTI hash joins in the plan of @p sql that build on the kept side.
int kept_build_joins(duckdb::Connection& con, std::string const& sql, bool copy_plan = false)
{
  auto plan = sirius_plan(con, sql, copy_plan);
  REQUIRE(plan);
  std::vector<sirius::op::sirius_physical_hash_join*> joins;
  collect_hash_joins(plan.get(), joins);
  int kept = 0;
  for (auto* j : joins) {
    if (j->kept_build_streaming()) { ++kept; }
  }
  return kept;
}

// `big` (60000 rows, the streamed side) repeats keys 0..2999 twenty times, plus NULL keys. For keys
// below 500 every `big` row carries s = k % 7, which equals the kept row's s, so a residual
// `small.s <> big.s` rejects all of their equality matches. `small` (2000 rows, the kept side)
// holds even keys 0..3998, so keys at or above 3000 never match, plus NULL keys.
class SemiBuildLeftFixture : public sirius::test::GpuExecutionFixture {
 public:
  SemiBuildLeftFixture()
  {
    run_ok(
      "COPY (SELECT CASE WHEN i % 1009 = 0 THEN NULL ELSE (i % 3000)::INTEGER END AS k, "
      "(CASE WHEN i % 3000 < 500 THEN (i % 3000) % 7 ELSE i % 7 END)::INTEGER AS s, "
      "i::BIGINT AS v FROM range(60000) t(i)) TO " +
      dir.file_literal("big.parquet") + " (FORMAT PARQUET, ROW_GROUP_SIZE 4096);");
    run_ok(
      "COPY (SELECT CASE WHEN i % 97 = 0 THEN NULL ELSE (2 * i)::INTEGER END AS k, "
      "((2 * i) % 7)::INTEGER AS s, i::BIGINT AS id FROM range(2000) t(i)) TO " +
      dir.file_literal("small.parquet") + " (FORMAT PARQUET, ROW_GROUP_SIZE 512);");
    run_ok("CREATE VIEW big AS SELECT * FROM read_parquet(" + dir.file_literal("big.parquet") +
           ");");
    run_ok("CREATE VIEW small AS SELECT * FROM read_parquet(" + dir.file_literal("small.parquet") +
           ");");
  }

  sirius::test::scratch_dir const dir{"semi_build_left"};
};

std::vector<std::string> const kept_queries = {
  // Equality only.
  "SELECT count(*), sum(id) FROM small SEMI JOIN big ON small.k = big.k",
  "SELECT count(*), sum(id) FROM small ANTI JOIN big ON small.k = big.k",
  // Equality plus a residual on another column.
  "SELECT count(*), sum(id) FROM small SEMI JOIN big ON small.k = big.k AND small.s <> big.s",
  "SELECT count(*), sum(id) FROM small ANTI JOIN big ON small.k = big.k AND small.s <> big.s",
  // Kept rows themselves, not just aggregates.
  "SELECT id, k, s FROM small SEMI JOIN big ON small.k = big.k AND small.s <> big.s",
  "SELECT id, k, s FROM small ANTI JOIN big ON small.k = big.k AND small.s <> big.s",
};

}  // namespace

TEST_CASE_METHOD(SemiBuildLeftFixture,
                 "semi_build_left - planner builds RIGHT_SEMI / RIGHT_ANTI on the kept side",
                 "[integration][gpu_execution][join][semi_build_left]")
{
  for (auto const& q : kept_queries) {
    INFO(q);
    REQUIRE(kept_build_joins(*con, q) == 1);
  }
  // A kept side over the residency budget keeps the STANDARD build.
  sirius::test::scoped_setting const over_budget{*con, "max_build_probe_resident_bytes", 1};
  for (auto const& q : kept_queries) {
    INFO(q);
    REQUIRE(kept_build_joins(*con, q) == 0);
  }
}

TEST_CASE_METHOD(SemiBuildLeftFixture,
                 "semi_build_left - a fixed-size ARRAY on the kept side counts at its real width",
                 "[integration][gpu_execution][join][semi_build_left]")
{
  // 1,000 kept rows of (k INTEGER, id BIGINT, e FLOAT[768]). The array is 4 + 768 * 4 = 3,076
  // bytes a row, so the kept side is about 3 MB when the query reads `e` and 12 KB when it does
  // not. At the 32-byte variable-width average `e` used to be charged, it was 44 KB.
  run_ok(
    "CREATE TABLE kept_vec AS SELECT (2 * i)::INTEGER AS k, i::BIGINT AS id, "
    "repeat([i::FLOAT], 768)::FLOAT[768] AS e FROM range(1000) t(i);");
  run_ok("CHECKPOINT;");
  std::string const without_array = "SELECT id FROM kept_vec SEMI JOIN big ON kept_vec.k = big.k";
  std::string const with_array = "SELECT id, e FROM kept_vec SEMI JOIN big ON kept_vec.k = big.k";

  // Under the default budget both build on the kept side, so the array does not stop the join
  // from being planned that way.
  REQUIRE(kept_build_joins(*con, without_array) == 1);
  REQUIRE(kept_build_joins(*con, with_array) == 1);

  // 100 KB per GPU is above 44 KB on any host and below 3 MB on a host of up to 30 GPUs: only
  // the array's real width puts the kept side over it.
  sirius::test::scoped_setting const budget{*con, "max_build_probe_resident_bytes", 100'000};
  CHECK(kept_build_joins(*con, without_array) == 1);
  CHECK(kept_build_joins(*con, with_array) == 0);
}

TEST_CASE_METHOD(SemiBuildLeftFixture,
                 "semi_build_left - a range on the kept side is estimated from footers or from "
                 "supplied column_statistics",
                 "[integration][gpu_execution][join][semi_build_left]")
{
  // Two files of 1000 rows; id covers [0, 2000) and the query keeps two of them.
  run_ok("COPY (SELECT (2 * i)::INTEGER AS k, i::BIGINT AS id FROM range(1000) t(i)) TO " +
         dir.file_literal("kept0.parquet") + " (FORMAT PARQUET);");
  run_ok("COPY (SELECT (2 * i)::INTEGER AS k, i::BIGINT AS id FROM range(1000, 2000) t(i)) TO " +
         dir.file_literal("kept1.parquet") + " (FORMAT PARQUET);");
  auto const query = [&](std::string const& options, std::string const& files = "kept*.parquet") {
    return "SELECT count(*), sum(id) FROM (SELECT * FROM read_parquet(" + dir.file_literal(files) +
           options + ") WHERE id >= 100 AND id < 102) s SEMI JOIN big ON s.k = big.k";
  };
  std::string const supplied = ", column_statistics := MAP {'id': MAP {'min': '0', 'max': '1999'}}";
  // Two rows fit this budget; DuckDB's estimate of the range does not.
  sirius::test::scoped_setting const budget{*con, "max_build_probe_resident_bytes", 64};

  REQUIRE(kept_build_joins(*con, query("")) == 1);
  REQUIRE(kept_build_joins(*con, query(supplied)) == 1);
  compare_gpu_vs_cpu(query(supplied));
  // One file: its bounds are the ones DuckDB's reader holds, not column_statistics.
  REQUIRE(kept_build_joins(*con, query("", "kept0.parquet")) == 1);
  // Transparent execution plans a copy whose bind no longer has an open reader.
  REQUIRE(kept_build_joins(*con, query("", "kept0.parquet"), true) == 1);
  // Supplying facts for k leaves id's endpoints with the reader and its cached copy.
  auto const partial =
    query(", column_statistics := MAP {'k': MAP {'null_count': '0'}}", "kept0.parquet");
  REQUIRE(kept_build_joins(*con, partial) == 1);
  REQUIRE(kept_build_joins(*con, partial, true) == 1);
  // Facts supplied for id itself still take precedence, even without min and max.
  auto const no_bounds =
    query(", column_statistics := MAP {'id': MAP {'null_count': '0'}}", "kept0.parquet");
  REQUIRE(kept_build_joins(*con, no_bounds, true) == 0);
  // Without the footers only the supplied statistics give the range's share.
  run_ok("SET parquet_footer_statistics=false");
  REQUIRE(kept_build_joins(*con, query("")) == 0);
  REQUIRE(kept_build_joins(*con, query("", "kept0.parquet"), true) == 0);
  REQUIRE(kept_build_joins(*con, query(supplied)) == 1);
}

TEST_CASE_METHOD(SemiBuildLeftFixture,
                 "semi_build_left - a kept-side range is estimated only from exact integer bounds",
                 "[integration][gpu_execution][join][semi_build_left]")
{
  // Two files of 4000 rows. id holds the eight values from 2^53, which a double cannot tell
  // apart. name holds no NULL, so the footers give it a null count and no numeric bounds.
  for (auto const* part : {"0", "1"}) {
    run_ok(
      "COPY (SELECT (2 * i)::INTEGER AS k, (9007199254740992 + i % 8)::BIGINT AS id, "
      "'n' || (i % 8)::VARCHAR AS name FROM range(4000) t(i)) TO " +
      dir.file_literal(std::string("wide") + part + ".parquet") + " (FORMAT PARQUET);");
  }
  auto const query = [&](std::string const& filter, std::string const& options = "") {
    return "SELECT count(*), sum(k) FROM (SELECT * FROM read_parquet(" +
           dir.file_literal("wide*.parquet") + options + ") WHERE " + filter +
           ") s SEMI JOIN big ON s.k = big.k";
  };
  // No estimate below fits this budget.
  sirius::test::scoped_setting const budget{*con, "max_build_probe_resident_bytes", 64};

  // One of the eight values keeps an eighth of the rows, not the empty range a double gives.
  REQUIRE(kept_build_joins(*con, query("id < 9007199254740993")) == 0);
  // A string range keeps DuckDB's estimate, under the footers' statistics and under supplied ones.
  std::string const by_name = "name >= 'n0' AND name < 'n1'";
  REQUIRE(kept_build_joins(*con, query(by_name)) == 0);
  REQUIRE(kept_build_joins(
            *con, query(by_name, ", column_statistics := MAP {'name': MAP {'null_count': '0'}}")) ==
          0);
  compare_gpu_vs_cpu(query(by_name));
}

TEST_CASE_METHOD(SemiBuildLeftFixture,
                 "semi_build_left - a DATE range with an infinite bound keeps DuckDB's estimate",
                 "[integration][gpu_execution][join][semi_build_left]")
{
  // 7,999 rows spread over eight days and one 'infinity': a range estimated from that maximum
  // would keep almost nothing, where a day keeps an eighth of the rows.
  run_ok(
    "COPY (SELECT (2 * i)::INTEGER AS k, CASE WHEN i = 7999 THEN DATE 'infinity' ELSE "
    "DATE '2026-01-01' + (i % 8)::INTEGER END AS d FROM range(8000) t(i)) TO " +
    dir.file_literal("dates.parquet") + " (FORMAT PARQUET);");
  auto const query = "SELECT count(*), sum(k) FROM (SELECT * FROM read_parquet(" +
                     dir.file_literal("dates.parquet") +
                     ") WHERE d < DATE '2026-01-02') s SEMI JOIN big ON s.k = big.k";
  // No estimate of the 1,000 rows the range keeps fits this budget.
  sirius::test::scoped_setting const budget{*con, "max_build_probe_resident_bytes", 64};

  REQUIRE(kept_build_joins(*con, query) == 0);
  compare_gpu_vs_cpu(query);
}

TEST_CASE_METHOD(SemiBuildLeftFixture,
                 "semi_build_left - a finite DATE outlier triggers measured local fallback",
                 "[integration][gpu_execution][join][semi_build_left]")
{
  // One far-future date makes the first day look like one row. Its 1,000 rows exceed
  // the budget even after the join's dynamic filters prune the kept input.
  run_ok(
    "COPY (SELECT (2 * i)::INTEGER AS k, CASE WHEN i = 7999 THEN DATE '9999-12-31' ELSE "
    "DATE '2026-01-01' + (i % 8)::INTEGER END AS d FROM range(8000) t(i)) TO " +
    dir.file_literal("skew.parquet") + " (FORMAT PARQUET);");
  sirius::test::scoped_setting const budget{*con, "max_build_probe_resident_bytes", 64};
  for (auto const* kind : {"SEMI", "ANTI"}) {
    auto const query = "SELECT count(*), sum(k) FROM (SELECT * FROM read_parquet(" +
                       dir.file_literal("skew.parquet") + ") WHERE d < DATE '2026-01-02') s " +
                       kind + " JOIN big ON s.k = big.k";
    INFO(query);
    sirius::test::scoped_recording_log_sink logs("debug");
    compare_gpu_vs_cpu(query);
    // Either join mode returns the same rows. Check the plan and the runtime choice
    // from this execution to prove the measurement overrode the estimate.
    auto const records = logs.records();
    CHECK(std::any_of(records.begin(), records.end(), [](auto const& record) {
      return record.message.find("builds on its kept side and streams the probe") !=
             std::string::npos;
    }));
    CHECK(std::any_of(records.begin(), records.end(), [](auto const& record) {
      return record.message.find("Join Mode: STANDARD") != std::string::npos;
    }));
  }
}

TEST_CASE_METHOD(SemiBuildLeftFixture,
                 "semi_build_left - a range on an integer wider than 64 bits keeps DuckDB's "
                 "estimate",
                 "[integration][gpu_execution][join][semi_build_left]")
{
  // A Parquet file holds no 128-bit integer, so the scan's schema option gives id its type. The
  // file, the supplied bounds and the two-row range are the same for every type.
  run_ok("COPY (SELECT (2 * i)::INTEGER AS k, i::BIGINT AS id FROM range(2000) t(i)) TO " +
         dir.file_literal("typed.parquet") + " (FORMAT PARQUET, FIELD_IDS {k: 1, id: 2});");
  auto const query = [&](std::string const& id_type) {
    return "SELECT count(*), sum(k) FROM (SELECT * FROM read_parquet(" +
           dir.file_literal("typed.parquet") +
           ", schema = MAP {1: {name: 'k', type: 'INTEGER', default_value: NULL}, "
           "2: {name: 'id', type: '" +
           id_type +
           "', default_value: NULL}}, "
           "column_statistics := MAP {'id': MAP {'min': '0', 'max': '1999'}}) "
           "WHERE id >= 100 AND id < 102) s SEMI JOIN big ON s.k = big.k";
  };
  // Two rows fit this budget; DuckDB's estimate of the range does not.
  sirius::test::scoped_setting const budget{*con, "max_build_probe_resident_bytes", 64};

  REQUIRE(kept_build_joins(*con, query("UBIGINT")) == 1);
  // rows_in_value_range() multiplies in 128 bits, which holds the product only for 64-bit bounds.
  REQUIRE(kept_build_joins(*con, query("HUGEINT")) == 0);
  REQUIRE(kept_build_joins(*con, query("UHUGEINT")) == 0);
}

TEST_CASE_METHOD(SemiBuildLeftFixture,
                 "semi_build_left - semi / anti with and without residual match the CPU",
                 "[integration][gpu_execution][join][semi_build_left]")
{
  auto const kept_build = GENERATE(true, false);
  INFO("kept_build = " << kept_build);
  std::optional<sirius::test::scoped_setting> over_budget;
  if (!kept_build) {
    over_budget.emplace(*con, "max_build_probe_resident_bytes", std::uint64_t{1});
  }
  for (auto const& q : kept_queries) {
    INFO(q);
    REQUIRE(kept_build_joins(*con, q) == (kept_build ? 1 : 0));
    compare_gpu_vs_cpu(q);
  }
}

TEST_CASE_METHOD(SemiBuildLeftFixture,
                 "semi_build_left - many probe batches and partitions match the CPU",
                 "[integration][gpu_execution][join][semi_build_left]")
{
  // 16 KiB scan and CONCAT targets split `big` into many probe batches; tiny partition and
  // hash-table budgets spread the kept build over several BUILD_PROBE slots.
  sirius::test::scoped_setting const scan_batch{*con, "scan_task_batch_size", 16384};
  sirius::test::scoped_setting const concat_batch{*con, "concat_batch_bytes", 16384};
  auto const partition_bytes = GENERATE(std::uint64_t{1} << 30, std::uint64_t{4096});
  INFO("hash_partition_bytes = " << partition_bytes);
  sirius::test::scoped_setting const partition{*con, "hash_partition_bytes", partition_bytes};
  sirius::test::scoped_setting const table_budget{*con, "max_build_hash_table_bytes", 1024};
  for (auto const& q : kept_queries) {
    INFO(q);
    REQUIRE(kept_build_joins(*con, q) == 1);
    compare_gpu_vs_cpu(q);
  }
}

TEST_CASE_METHOD(SemiBuildLeftFixture,
                 "semi_build_left - residual over duplicate kept keys matches the CPU",
                 "[integration][gpu_execution][join][semi_build_left]")
{
  // About 80 kept rows per key give each probe row more equality pairs than the kept build
  // filters, so the residual runs as a mixed semi join.
  for (auto const* kind : {"SEMI", "ANTI"}) {
    std::string const q = std::string(
                            "SELECT count(*), sum(id) FROM (SELECT k % 50 AS k, s, id FROM "
                            "small) d ") +
                          kind +
                          " JOIN (SELECT k % 50 AS k, s FROM big) b ON d.k = b.k AND d.s <> b.s";
    INFO(q);
    REQUIRE(kept_build_joins(*con, q) == 1);
    compare_gpu_vs_cpu(q);
  }
}

TEST_CASE_METHOD(SemiBuildLeftFixture,
                 "semi_build_left - empty kept or streamed side matches the CPU",
                 "[integration][gpu_execution][join][semi_build_left]")
{
  sirius::test::scoped_setting const scan_batch{*con, "scan_task_batch_size", 16384};
  for (auto const* kind : {"SEMI", "ANTI"}) {
    std::string const k = kind;
    INFO(k);
    // Empty streamed side: SEMI keeps nothing, ANTI keeps every kept row.
    compare_gpu_vs_cpu("SELECT count(*), sum(id) FROM small " + k +
                       " JOIN (SELECT * FROM big WHERE v < 0) b ON small.k = b.k");
    compare_gpu_vs_cpu("SELECT count(*), sum(id) FROM small " + k +
                       " JOIN (SELECT * FROM big WHERE v < 0) b ON small.k = b.k AND small.s <> "
                       "b.s");
    // Empty kept side.
    compare_gpu_vs_cpu("SELECT count(*), sum(id) FROM (SELECT * FROM small WHERE id < 0) s " + k +
                       " JOIN big ON s.k = big.k");
    // Streamed side with only NULL keys.
    compare_gpu_vs_cpu("SELECT count(*), sum(id) FROM small " + k +
                       " JOIN (SELECT * FROM big WHERE k IS NULL) b ON small.k = b.k");
  }
}

TEST_CASE_METHOD(SemiBuildLeftFixture,
                 "semi_build_left - correlated EXISTS / NOT EXISTS with a residual match the CPU",
                 "[integration][gpu_execution][join][semi_build_left]")
{
  // The TPC-H Q21 shape: a correlated (NOT) EXISTS on an equal key and a different second column.
  // Only under DuckDB's default `delim_join_as_cte`: with it off these plans keep a delim join,
  // which Sirius leaves to DuckDB.
  sirius::test::scoped_setting const scan_batch{*con, "scan_task_batch_size", 16384};
  compare_gpu_vs_cpu(
    "SELECT count(*), sum(id) FROM small WHERE EXISTS (SELECT 1 FROM big WHERE big.k = small.k AND "
    "big.s <> small.s)");
  compare_gpu_vs_cpu(
    "SELECT count(*), sum(id) FROM small WHERE NOT EXISTS (SELECT 1 FROM big WHERE big.k = "
    "small.k AND big.s <> small.s)");
  compare_gpu_vs_cpu(
    "SELECT count(*), sum(id) FROM small WHERE EXISTS (SELECT 1 FROM big WHERE big.k = small.k AND "
    "big.s <> small.s) AND NOT EXISTS (SELECT 1 FROM big WHERE big.k = small.k AND big.s <> "
    "small.s AND big.v > 50000)");
}
