/*
 * Copyright 2025, Sirius Contributors.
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

/**
 * @file test_gpu_execution_vector_join_cagra.cpp
 * @brief End-to-end tests for the approximate sirius_knn_join() that searches a CAGRA index
 *        over the pinned corpus (search_mode => 'approx' without a clustering).
 */

#include <catch.hpp>
#include <duckdb.hpp>
#include <utils/gpu_execution_fixture.hpp>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <string>
#include <vector>

using CagraJoinFixture = sirius::test::GpuExecutionFixture;

namespace {

using rows_t = std::vector<std::vector<std::string>>;

// Sorted rows from a query that must succeed.
rows_t ok_rows(duckdb::Connection& con, const std::string& sql)
{
  auto r = con.Query(sql);
  REQUIRE(r);
  if (r->HasError()) { UNSCOPED_INFO("query error: " << r->GetError()); }
  REQUIRE_FALSE(r->HasError());
  auto& mat = r->Cast<duckdb::MaterializedQueryResult>();
  return sirius::test::GpuExecutionFixture::collect_rows(mat, /*sort=*/true);
}

// Assert a query fails, and that its error mentions `needle`.
void expect_error(duckdb::Connection& con, const std::string& sql, const std::string& needle)
{
  auto r = con.Query(sql);
  REQUIRE(r);
  REQUIRE(r->HasError());
  UNSCOPED_INFO("error was: " << r->GetError());
  REQUIRE(r->GetError().find(needle) != std::string::npos);
}

// How many of @p exact's rows @p approx also holds; both sorted.
std::size_t common_rows(rows_t const& approx, rows_t const& exact)
{
  rows_t both;
  std::set_intersection(
    approx.begin(), approx.end(), exact.begin(), exact.end(), std::back_inserter(both));
  return both.size();
}

// Corpus and probe directions spread over the sphere; no probe row is a corpus row. FLOAT[3]
// is not a multiple of four floats, so the index stores the corpus rows padded.
void create_tables(CagraJoinFixture& f)
{
  f.run_ok("CREATE TABLE cg_corpus (id INTEGER, vec FLOAT[3]);");
  f.run_ok(
    "INSERT INTO cg_corpus SELECT i, "
    "[sin(i)::float, cos(i*1.3)::float, sin(i*0.7)::float] FROM range(20000) t(i);");
  f.run_ok("CREATE TABLE cg_probe (id INTEGER, vec FLOAT[3]);");
  f.run_ok(
    "INSERT INTO cg_probe SELECT i, "
    "[sin(i+0.5)::float, cos(i*1.3+0.5)::float, sin(i*0.7+0.5)::float] FROM range(200) t(i);");
  f.run_ok("CHECKPOINT;");
  f.run_ok("SELECT * FROM pin_table(name => 'cg_corpus', tier => 'gpu', format => 'duckdb');");
  f.run_ok("SELECT * FROM pin_table(name => 'cg_probe', tier => 'gpu', format => 'duckdb');");
}

void drop_tables(CagraJoinFixture& f)
{
  f.run_ok("SELECT * FROM sirius_drop_ann_index('cg_corpus', 'vec');");
  f.run_ok("SELECT * FROM unpin_table('cg_probe');");
  f.run_ok("SELECT * FROM unpin_table('cg_corpus');");
}

std::string join_ids(const std::string& args)
{
  return "SELECT left_id, right_id FROM sirius_knn_join('cg_probe','vec','cg_corpus','vec', " +
         args + ");";
}

}  // namespace

TEST_CASE_METHOD(CagraJoinFixture,
                 "sirius_knn_join - CAGRA join finds the exact join's neighbours",
                 "[integration][gpu_execution][array][vss][vector_join][cagra]")
{
  create_tables(*this);

  auto const metric = GENERATE(std::string{"l2"}, std::string{"cosine"});
  INFO("metric = " << metric);
  run_ok(
    "SELECT * FROM sirius_create_ann_index('cg_corpus', 'vec', index_type => 'cagra', "
    "metric => '" +
    metric + "');");

  SECTION("per-row top-k")
  {
    auto const exact = ok_rows(*con, join_ids("metric => '" + metric + "', k => 10"));
    REQUIRE(exact.size() == 200 * 10);
    for (std::string const knob : {"", ", itopk_size => 128"}) {
      INFO("knob = " << knob);
      auto const approx = ok_rows(
        *con, join_ids("search_mode => 'approx', metric => '" + metric + "', k => 10" + knob));
      // Every probe row gets its k neighbours, and nearly all of them are the exact ones.
      REQUIRE(approx.size() == exact.size());
      REQUIRE(common_rows(approx, exact) >= exact.size() * 95 / 100);
    }
  }

  SECTION("global top-k")
  {
    auto const args  = "metric => '" + metric + "', join_mode => 'global', k => 20";
    auto const exact = ok_rows(*con, join_ids(args));
    REQUIRE(exact.size() == 20);
    auto const approx = ok_rows(*con, join_ids("search_mode => 'approx', " + args));
    REQUIRE(approx.size() == exact.size());
    REQUIRE(common_rows(approx, exact) >= 18);
  }

  drop_tables(*this);
}

TEST_CASE_METHOD(CagraJoinFixture,
                 "sirius_knn_join - CAGRA join reports each pair's own score",
                 "[integration][gpu_execution][array][vss][vector_join][cagra]")
{
  create_tables(*this);

  // Whichever neighbours the graph search returns, the score beside a pair has to be that
  // pair's: an "l2" index ranks on squared L2 while the join reports the root, and cosine comes
  // back as a distance or a similarity. Each is recomputed on the CPU from the pair's two rows.
  struct variant {
    std::string metric, args, column, cpu;
  };
  for (auto const& v :
       {variant{"l2", "", "distance", "array_distance"},
        variant{"cosine", ", output_type => 'distance'", "distance", "array_cosine_distance"},
        variant{"cosine", "", "similarity", "array_cosine_similarity"}}) {
    INFO("metric = " << v.metric << ", column = " << v.column);
    run_ok(
      "SELECT * FROM sirius_create_ann_index('cg_corpus', 'vec', index_type => 'cagra', "
      "metric => '" +
      v.metric + "');");
    run_ok("CREATE OR REPLACE TEMP TABLE cg_pairs AS SELECT left_id, right_id, " + v.column +
           " AS score FROM sirius_knn_join('cg_probe','vec','cg_corpus','vec', "
           "search_mode => 'approx', metric => '" +
           v.metric + "', k => 5" + v.args + ");");
    con->Query("SET gpu_execution = false;");
    auto r = con->Query("SELECT count(*), max(abs(a.score - " + v.cpu +
                        "(p.vec, c.vec))) FROM cg_pairs a JOIN cg_probe p ON a.left_id = p.id "
                        "JOIN cg_corpus c ON a.right_id = c.id;");
    con->Query("SET gpu_execution = true;");
    REQUIRE(r);
    if (r->HasError()) { UNSCOPED_INFO("query error: " << r->GetError()); }
    REQUIRE_FALSE(r->HasError());
    REQUIRE(r->GetValue(0, 0).GetValue<std::int64_t>() == 200 * 5);
    REQUIRE(r->GetValue(1, 0).GetValue<double>() < 1e-4);
  }

  drop_tables(*this);
}

TEST_CASE_METHOD(CagraJoinFixture,
                 "sirius_knn_join - CAGRA join bind errors",
                 "[integration][gpu_execution][array][vss][vector_join][cagra]")
{
  create_tables(*this);

  // No index, or one under another metric: nothing would prune.
  expect_error(*con, join_ids("search_mode => 'approx', k => 5"), "CAGRA index");
  run_ok(
    "SELECT * FROM sirius_create_ann_index('cg_corpus', 'vec', index_type => 'cagra', "
    "metric => 'cosine');");
  expect_error(*con, join_ids("search_mode => 'approx', k => 5"), "CAGRA index");
  // An IVF-Flat index serves sirius_knn_search, not the join.
  run_ok("SELECT * FROM sirius_create_ann_index('cg_corpus', 'vec', n_lists => 16);");
  expect_error(*con, join_ids("search_mode => 'approx', k => 5"), "CAGRA index");

  run_ok("SELECT * FROM sirius_create_ann_index('cg_corpus', 'vec', index_type => 'cagra');");
  // A graph index answers top-k joins only.
  expect_error(*con, join_ids("search_mode => 'approx', eps => 0.1"), "top-k join");
  // The index covers the pin, not a scan of the table.
  expect_error(
    *con, join_ids("search_mode => 'approx', k => 5, build_source => 'scan'"), "CAGRA index");
  // itopk_size is the CAGRA join's knob alone.
  expect_error(*con, join_ids("k => 5, itopk_size => 128"), "itopk_size only applies");
  expect_error(*con, join_ids("search_mode => 'approx', k => 5, itopk_size => -1"), "itopk_size");

  drop_tables(*this);
}
