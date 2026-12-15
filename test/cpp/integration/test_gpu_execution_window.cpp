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

#include "op/sirius_physical_window.hpp"
#include "op/sirius_physical_window_endpoint.hpp"
#include "op/sirius_physical_window_ghost_slice.hpp"
#include "op/sirius_physical_window_index.hpp"
#include "op/window/range_index.hpp"
#include "sirius_engine.hpp"

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>
#include <unistd.h>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/pipeline_conversion_test_utils.hpp>
#include <utils/sirius_test_env.hpp>
#include <utils/transparent_execution_test_utils.hpp>

#include <array>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <map>
#include <sstream>
#include <utility>

namespace {
bool has_window(std::string const& plan)
{
  return plan.find("WINDOW") != std::string::npos || plan.find("Window") != std::string::npos;
}

class WindowFixture : public sirius::test::GpuExecutionFixture {
 public:
  WindowFixture()
  {
    run_ok(
      "CREATE TABLE w AS SELECT i::INTEGER id, (i%7)::INTEGER p, "
      "CASE WHEN i%11=0 THEN NULL ELSE (i%3)::INTEGER END q, "
      "CASE WHEN i%5=0 OR i%7=3 THEN NULL ELSE (i%17)::INTEGER END v, "
      "CASE WHEN i%5=0 THEN NULL ELSE (i%13*0.25)::DECIMAL(18,2) END d, "
      "(i%19*0.5)::DOUBLE f, (CASE WHEN i%3=0 THEN NULL ELSE 'key' END)::VARCHAR s "
      "FROM range(3000) r(i)");
    run_ok("CHECKPOINT");
    // Keep a real WINDOW in these regression plans. Production optimizer behavior is probed
    // separately below using the original TPC-DS queries and its default settings.
    auto original = con->Query("SELECT current_setting('disabled_optimizers')");
    REQUIRE_FALSE(original->HasError());
    original_optimizers = original->Collection().GetValue(0, 0).ToString();
    window_optimizers =
      original_optimizers.empty() ? "window_self_join" : original_optimizers + ",window_self_join";
    run_ok("SET disabled_optimizers='" + window_optimizers + "'");
    run_ok("SET hash_partition_bytes=1024");
  }
  ~WindowFixture() { con->Query("SET disabled_optimizers='" + original_optimizers + "'"); }
  std::string original_optimizers;
  std::string window_optimizers;
  sirius::test::scratch_dir files{"window_sql"};

  void compare_window(std::string const& sql, std::set<size_t> const& approximate = {})
  {
    INFO(sql);
    run_ok("SET gpu_execution=false");
    auto plan = con->Query("EXPLAIN " + sql);
    REQUIRE_FALSE(plan->HasError());
    REQUIRE(has_window(plan->ToString()));
    run_ok("SET gpu_execution=true");
    if (approximate.empty()) {
      compare_gpu_vs_cpu(sql);
    } else {
      compare_gpu_vs_cpu_approx(sql, approximate);
    }
  }
};
}  // namespace

TEST_CASE_METHOD(WindowFixture,
                 "whole-partition SQL windows retain row association and nulls",
                 "[integration][gpu_execution][window_sql]")
{
  compare_window(
    "SELECT id,p,q,v,sum(v) OVER (PARTITION BY p,q), "
    "avg(v) OVER (PARTITION BY q,p),sum(d) OVER (PARTITION BY p,q) FROM w",
    {5});
  compare_window("SELECT id,sum(v) OVER (),avg(d) OVER (),sum(f) OVER () FROM w", {2, 3});
  compare_window(
    "SELECT id,sum(v+1) OVER (PARTITION BY p+1), "
    "avg(v+1) OVER (PARTITION BY p+1) FROM w",
    {2});
  compare_window("SELECT id,sum(v) OVER (PARTITION BY s,q) FROM w");
  compare_window(
    "SELECT id,sum(v) OVER (ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING) "
    "FROM w");
}

TEST_CASE_METHOD(WindowFixture,
                 "whole-partition count and extrema execute on GPU",
                 "[integration][gpu_execution][window_sql]")
{
  compare_window(
    "SELECT id,p,q,count(*) OVER (PARTITION BY p,q),count(v) OVER (PARTITION BY q,p),"
    "min(v) OVER (PARTITION BY p,q),max(v) OVER (PARTITION BY p,q),"
    "sum(v) OVER (PARTITION BY p,q),avg(v) OVER (PARTITION BY p,q) FROM w",
    {8});
  compare_window(
    "SELECT id,count(s) OVER (PARTITION BY p),min(s) OVER (PARTITION BY p),"
    "max(s) OVER (PARTITION BY p),min(d) OVER (PARTITION BY p),"
    "max(f) OVER (PARTITION BY p) FROM w");
  compare_window(
    "SELECT id,count(*) OVER (),count(v) OVER (),min(v) OVER (),max(v) OVER () FROM w");
  compare_window(
    "SELECT id,min(x) OVER (PARTITION BY p),max(x) OVER (PARTITION BY p),"
    "min(x) OVER (PARTITION BY p) FROM "
    "(SELECT id,p,CASE WHEN p=0 THEN 'NaN'::DOUBLE WHEN p=1 THEN NULL::DOUBLE "
    "WHEN id%5=0 THEN 'NaN'::DOUBLE ELSE f END x FROM w) t");
  compare_window(
    "SELECT id,min(x) OVER (),max(x) OVER (),count(x) OVER () FROM "
    "(SELECT id,CASE WHEN id%5=0 THEN 'NaN'::FLOAT ELSE f::FLOAT END x FROM w) t");
  compare_window("SELECT id,count(s) OVER (),min(s) OVER (),max(s) OVER () FROM w");
  // No payload columns remain, and COUNT(*) must still count the complete input.
  compare_window("SELECT count(*) OVER () FROM w");
  compare_window("SELECT count(*) OVER (PARTITION BY p) FROM w");
  compare_window(
    "SELECT id,count(NULL::INTEGER) OVER (PARTITION BY p),"
    "min(NULL::INTEGER) OVER (PARTITION BY p),max(NULL::INTEGER) OVER (PARTITION BY p) FROM w");
  compare_window(
    "SELECT id,count(v) OVER (PARTITION BY p,q),min(v) OVER (PARTITION BY p,q),"
    "max(v) OVER (PARTITION BY p,q) FROM (SELECT * FROM w UNION ALL SELECT * FROM w) t");
  run_ok("CREATE TABLE window_types(id INTEGER,q INTEGER,d DATE,b BOOLEAN)");
  run_ok(
    "INSERT INTO window_types VALUES (0,0,DATE '2000-01-01',true),"
    "(1,0,DATE '1999-01-01',false),(2,NULL,NULL,NULL),(3,NULL,DATE '2001-01-01',NULL)");
  run_ok("CHECKPOINT");
  compare_window(
    "SELECT id,q,min(d) OVER (PARTITION BY q),max(d) OVER (PARTITION BY q),"
    "min(b) OVER (PARTITION BY q),max(b) OVER (PARTITION BY q),"
    "count(d) OVER (PARTITION BY q) FROM window_types");
  compare_gpu_vs_cpu(
    "SELECT count(*) OVER (),count(v) OVER (),min(v) OVER (),max(v) OVER () FROM w WHERE id<0");
}

TEST_CASE_METHOD(WindowFixture,
                 "whole-partition SQL windows assemble fragmented input and buckets",
                 "[integration][gpu_execution][window_sql]")
{
  compare_window(
    "SELECT id,p,sum(v) OVER (PARTITION BY p),avg(d) OVER (PARTITION BY p) "
    "FROM (SELECT * FROM w UNION ALL SELECT * FROM w) t",
    {3});
  compare_window(
    "SELECT id,sum(v) OVER (),avg(d) OVER () "
    "FROM (SELECT * FROM w UNION ALL SELECT * FROM w) t",
    {2});
}

TEST_CASE_METHOD(WindowFixture,
                 "SQL windows with DECIMAL and HUGEINT keys",
                 "[integration][gpu_execution][window_sql]")
{
  compare_window("SELECT id,sum(v) OVER (PARTITION BY d),count(*) OVER (PARTITION BY d) FROM w");
  compare_window("SELECT id,rank() OVER (PARTITION BY d ORDER BY id) FROM w");
  // Native DuckDB scans do not decode DECIMAL128 yet, so read the wide key through Parquet.
  run_ok("COPY (SELECT id,(p*1000000000000000000000.01)::DECIMAL(38,2) k FROM w) TO " +
         files.file_literal("wide_keys.parquet") + " (FORMAT PARQUET)");
  run_ok("CREATE VIEW wide_keys AS SELECT * FROM read_parquet(" +
         files.file_literal("wide_keys.parquet") + ")");
  compare_window("SELECT id,count(*) OVER (PARTITION BY k) FROM wide_keys");
  compare_window("SELECT id,rank() OVER (PARTITION BY k ORDER BY id) FROM wide_keys");
  compare_window("SELECT id,count(*) OVER (PARTITION BY p::HUGEINT) FROM w");
  compare_window("SELECT id,rank() OVER (PARTITION BY p ORDER BY v::HUGEINT, id) FROM w");
  compare_window("SELECT id,min(v::HUGEINT) OVER (PARTITION BY p) FROM w");
}

TEST_CASE_METHOD(WindowFixture,
                 "whole-partition SQL windows preserve wide integer and decimal sums",
                 "[integration][gpu_execution][window_sql]")
{
  run_ok("CREATE TABLE wide(v BIGINT, d DECIMAL(38,2))");
  run_ok(
    "INSERT INTO wide VALUES (9223372036854775807,123456789012345678901234567890.12), "
    "(9223372036854775807,0.03), (NULL,NULL)");
  run_ok("CHECKPOINT");
  // Native DuckDB scans do not decode DECIMAL128 yet. Exercise this admitted evaluator input
  // through Parquet, as well as through a grouped SUM below.
  run_ok("COPY wide TO " + files.file_literal("wide.parquet") + " (FORMAT PARQUET)");
  run_ok("CREATE VIEW wide_p AS SELECT * FROM read_parquet(" + files.file_literal("wide.parquet") +
         ")");
  compare_window("SELECT v,d,sum(v) OVER (),sum(d) OVER (),avg(d) OVER () FROM wide_p", {4});
  compare_window(
    "SELECT p,q,sum(sum(d)) OVER (PARTITION BY p), "
    "avg(sum(d)) OVER (PARTITION BY p) FROM w GROUP BY p,q",
    {3});
}

TEST_CASE_METHOD(WindowFixture,
                 "decimal window SUM rejects precision overflow",
                 "[integration][gpu_execution][window_sql]")
{
  run_ok("CREATE TABLE overflow_values(v DECIMAL(38,0))");
  run_ok(
    "INSERT INTO overflow_values VALUES (60000000000000000000000000000000000000), "
    "(60000000000000000000000000000000000000)");
  run_ok("CHECKPOINT");
  run_ok("COPY overflow_values TO " + files.file_literal("overflow.parquet") + " (FORMAT PARQUET)");
  run_ok("CREATE VIEW overflow_p AS SELECT * FROM read_parquet(" +
         files.file_literal("overflow.parquet") + ")");
  compare_window("SELECT v,count(v) OVER (),min(v) OVER (),max(v) OVER () FROM overflow_p");
  // AVG may use a sum beyond DECIMAL(38), provided its 128-bit accumulator still fits.
  compare_window("SELECT v,avg(v) OVER () FROM overflow_p", {1});
  auto const sql = "SELECT sum(v) OVER () FROM overflow_p";
  run_ok("SET gpu_execution=false");
  auto cpu = con->Query(sql);
  REQUIRE(cpu->HasError());
  run_ok("SET gpu_execution=true");
  auto const before = sirius::test::get_transparent_execution_stats(*con);
  auto gpu          = con->Query(sql);
  REQUIRE(gpu->HasError());
  CHECK(gpu->GetError().find("DECIMAL(38)") != std::string::npos);
  auto const after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.fallbacks == before.fallbacks);
  // The existing read-only replay policy retries the terminal execution error on CPU,
  // which also raises precision overflow.
  CHECK(after.runtime_fallbacks == before.runtime_fallbacks + 1);
}

TEST_CASE_METHOD(WindowFixture,
                 "whole-partition DECIMAL AVG of equal values is one value",
                 "[integration][gpu_execution][window_sql]")
{
  // Partition g holds g copies of one value, so every partition's average is that value. The
  // DISTINCT catches a last-bit difference that the tolerant comparison would accept.
  run_ok(
    "CREATE TABLE eq AS SELECT g::INTEGER g, 626554.3479::DECIMAL(18,4) v "
    "FROM range(1, 21) a(g), range(20) b(i) WHERE i < g");
  run_ok("CHECKPOINT");
  auto const before = sirius::test::get_transparent_execution_stats(*con);
  compare_window("SELECT DISTINCT a FROM (SELECT avg(v) OVER (PARTITION BY g) a FROM eq)");
  auto const after = sirius::test::get_transparent_execution_stats(*con);
  CHECK(after.fallbacks == before.fallbacks);
}

TEST_CASE_METHOD(WindowFixture,
                 "empty whole-partition SQL windows return zero rows",
                 "[integration][gpu_execution][window_sql]")
{
  // DuckDB may eliminate this window entirely, so no task-deployment claim is made here.
  compare_gpu_vs_cpu("SELECT id,sum(v) OVER (),avg(d) OVER () FROM w WHERE id<0");
}

TEST_CASE_METHOD(WindowFixture,
                 "whole-partition SQL windows compose with downstream expressions",
                 "[integration][gpu_execution][window_sql]")
{
  compare_window(
    "SELECT id,d/total AS ratio FROM "
    "(SELECT id,d,sum(d) OVER (PARTITION BY p) total FROM w) t WHERE total>0");
  compare_window(
    "SELECT id,total FROM (SELECT id,sum(v) OVER (PARTITION BY p) total FROM w) t "
    "ORDER BY total,id LIMIT 25");
  compare_window("SELECT id,sum(v) OVER () + 1 FROM w");
  compare_window("SELECT s,count(*) FROM (SELECT sum(v) OVER () s FROM w) t GROUP BY s");
  compare_window("SELECT id FROM (SELECT id,sum(v) OVER () s FROM w) t WHERE s>0");
}

TEST_CASE_METHOD(WindowFixture,
                 "ranking SQL windows execute on GPU",
                 "[integration][gpu_execution][window_sql]")
{
  compare_window(
    "SELECT id,rank() OVER (PARTITION BY p ORDER BY v),"
    "dense_rank() OVER (PARTITION BY p ORDER BY v) FROM w");
  compare_window(
    "SELECT id,rank() OVER (PARTITION BY p ORDER BY v DESC NULLS LAST),"
    "dense_rank() OVER (PARTITION BY p ORDER BY v DESC NULLS LAST) FROM w");
  compare_window(
    "SELECT id,rank() OVER (PARTITION BY p ORDER BY v ASC NULLS FIRST),"
    "dense_rank() OVER (PARTITION BY p ORDER BY v ASC NULLS FIRST) FROM w");
  compare_window(
    "SELECT id,rank() OVER (PARTITION BY p ORDER BY v DESC NULLS FIRST),"
    "dense_rank() OVER (PARTITION BY p ORDER BY v DESC NULLS FIRST) FROM w");
  // Peers are numbered in a determined order only when id breaks the ties.
  compare_window(
    "SELECT id,rank() OVER (PARTITION BY p ORDER BY v,q DESC),"
    "dense_rank() OVER (PARTITION BY p ORDER BY v,q DESC) FROM w");
  compare_window(
    "SELECT id,rank() OVER (PARTITION BY p ORDER BY v DESC NULLS LAST,q ASC NULLS FIRST),"
    "dense_rank() OVER (PARTITION BY p ORDER BY v DESC NULLS LAST,q ASC NULLS FIRST) FROM w");
  compare_window("SELECT id,rank() OVER (ORDER BY v),dense_rank() OVER (ORDER BY v) FROM w");
  compare_window(
    "SELECT id,rank() OVER (ORDER BY v DESC NULLS LAST,q ASC NULLS FIRST),"
    "dense_rank() OVER (ORDER BY v DESC NULLS LAST,q ASC NULLS FIRST) FROM w");
  compare_window("SELECT id,row_number() OVER (ORDER BY v,id) FROM w");
  compare_window("SELECT id,rank() OVER (ORDER BY s,d,id) FROM w");
  compare_window(
    "SELECT p,total,rnk FROM (SELECT p,total,rank() OVER (ORDER BY total DESC) rnk FROM "
    "(SELECT p,sum(v) total FROM w GROUP BY p) t) u WHERE rnk<4");
  compare_gpu_vs_cpu("SELECT id,rank() OVER (ORDER BY v) FROM w WHERE id<0");
  compare_window("SELECT id,row_number() OVER (PARTITION BY p ORDER BY v,id) FROM w");
  compare_window("SELECT id,row_number() OVER (PARTITION BY p,q ORDER BY d DESC,id DESC) FROM w");
  compare_window(
    "SELECT id,rank() OVER (PARTITION BY p,q ORDER BY v,d),"
    "dense_rank() OVER (PARTITION BY p,q ORDER BY v,d) FROM w");
  compare_window(
    "SELECT id,rank() OVER (PARTITION BY p+1 ORDER BY v*2),"
    "dense_rank() OVER (PARTITION BY p+1 ORDER BY v*2) FROM w");
  compare_window("SELECT id,row_number() OVER (PARTITION BY p+1 ORDER BY v*2,id) FROM w");
  compare_window("SELECT id,rank() OVER (PARTITION BY s ORDER BY d DESC) FROM w");
  compare_window("SELECT id,rank() OVER (PARTITION BY p ORDER BY s,id) FROM w");
  compare_window("SELECT id,dense_rank() OVER (PARTITION BY p ORDER BY f DESC) FROM w");
  compare_window(
    "SELECT id,rank() OVER (PARTITION BY p ORDER BY x),dense_rank() OVER (PARTITION BY p ORDER BY "
    "x) "
    "FROM (SELECT id,p,CASE WHEN id%5=0 THEN 'NaN'::DOUBLE WHEN id%7=0 THEN NULL "
    "WHEN id%11=0 THEN '-inf'::DOUBLE WHEN id%13=0 THEN -0.0 WHEN id%17=0 THEN 0.0 ELSE f END x "
    "FROM w) t");
  compare_window(
    "SELECT id,rank() OVER (PARTITION BY p ORDER BY v),"
    "dense_rank() OVER (PARTITION BY p ORDER BY v) FROM (SELECT * FROM w UNION ALL SELECT * "
    "FROM w) t");
  // The filter may become a per-partition top-N, so only the result is compared.
  compare_gpu_vs_cpu(
    "SELECT id,p,rk FROM (SELECT id,p,rank() OVER (PARTITION BY p ORDER BY v DESC) rk FROM w) t "
    "WHERE rk<=3");
  compare_gpu_vs_cpu(
    "SELECT p,q,rank() OVER (PARTITION BY p ORDER BY sum(d) DESC) FROM w GROUP BY p,q");
  compare_gpu_vs_cpu(
    "SELECT p,q,rank() OVER (PARTITION BY p ORDER BY sum(v) DESC) FROM w GROUP BY p,q");
  compare_gpu_vs_cpu("SELECT id,rank() OVER (PARTITION BY p ORDER BY v) FROM w WHERE id<0");
}

TEST_CASE_METHOD(WindowFixture,
                 "several window stages execute on GPU",
                 "[integration][gpu_execution][window_sql]")
{
  // An aggregate and a ranking function of one window node run as two stacked stages. The middle
  // expression is an aggregate, so the stages append their results in a different order.
  compare_window(
    "SELECT id,rank() OVER (PARTITION BY p ORDER BY v),sum(v) OVER (PARTITION BY p),"
    "dense_rank() OVER (PARTITION BY p ORDER BY v) FROM w");
  compare_window(
    "SELECT id,avg(d) OVER (PARTITION BY p,q),rank() OVER (PARTITION BY p ORDER BY v) FROM w", {1});
  compare_window(
    "SELECT id,rank() OVER (PARTITION BY p ORDER BY v),rank() OVER (PARTITION BY p ORDER BY q) "
    "FROM w");
  // Aggregates that differ only in their partitions, and hidden key columns in two stages.
  compare_window("SELECT id,sum(v) OVER (PARTITION BY p),sum(v) OVER (PARTITION BY q) FROM w");
  compare_window(
    "SELECT id,sum(v) OVER (PARTITION BY p+1),rank() OVER (PARTITION BY q%2 ORDER BY v*2) FROM w");
  // Three stages, with the results restored to the order of the expressions.
  compare_window(
    "SELECT id,rank() OVER (PARTITION BY p ORDER BY v),rank() OVER (PARTITION BY p ORDER BY q),"
    "sum(v) OVER (PARTITION BY p) FROM w");
  compare_window(
    "SELECT sum(s) OVER (PARTITION BY p) FROM "
    "(SELECT p,sum(d) OVER (PARTITION BY q) s FROM w) t");
  compare_window(
    "SELECT id,rank() OVER (PARTITION BY p ORDER BY r) FROM "
    "(SELECT id,p,rank() OVER (PARTITION BY q ORDER BY v) r FROM w) t");
  // Ranking without PARTITION BY next to an aggregate or another ORDER BY.
  compare_window("SELECT id,rank() OVER (ORDER BY v),sum(v) OVER () FROM w");
  compare_window("SELECT id,rank() OVER (ORDER BY v),rank() OVER (ORDER BY q) FROM w");
}

TEST_CASE_METHOD(WindowFixture,
                 "running window aggregates execute on GPU",
                 "[integration][gpu_execution][window_sql]")
{
  // Every ORDER BY identifies a row within its partition, so the result does not depend on the
  // order of peers.
  std::string const frame = " ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW";
  for (std::string const window : {"ORDER BY id" + frame,
                                   "PARTITION BY p ORDER BY id" + frame,
                                   "PARTITION BY p,q ORDER BY id DESC" + frame,
                                   "PARTITION BY s ORDER BY q NULLS FIRST,id" + frame,
                                   "PARTITION BY p ORDER BY q DESC NULLS LAST,id DESC" + frame,
                                   "PARTITION BY p+1 ORDER BY v*2,id" + frame}) {
    compare_window("SELECT id,sum(v) OVER (" + window + "),min(v) OVER (" + window +
                   "),max(v) OVER (" + window + "),count(v) OVER (" + window + "),count(*) OVER (" +
                   window + ") FROM w");
  }
  // Decimal, floating point and date arguments.
  compare_window("SELECT id,sum(d) OVER (PARTITION BY p ORDER BY id" + frame +
                 "),min(d) OVER (PARTITION BY p ORDER BY id" + frame +
                 "),max(d) OVER (PARTITION BY p ORDER BY id" + frame + ") FROM w");
  compare_window("SELECT id,sum(f) OVER (PARTITION BY p ORDER BY id" + frame + ") FROM w");
  compare_window("SELECT id,min(f) OVER (PARTITION BY p ORDER BY id" + frame +
                 "),max(f::FLOAT) OVER (PARTITION BY p ORDER BY id" + frame + ") FROM w");
  // NaN orders above every other value, and NULL rows keep the running value.
  compare_window("SELECT id,min(x) OVER (PARTITION BY p ORDER BY id" + frame +
                 "),max(x) OVER (PARTITION BY p ORDER BY id" + frame +
                 ") FROM (SELECT id,p,CASE WHEN id%11=0 THEN 'nan'::DOUBLE WHEN id%13=0 THEN NULL "
                 "ELSE f END x FROM w)");
  // Q51 over floating point sales: a running max of a running sum.
  compare_window("SELECT p,q,max(r) OVER (PARTITION BY p ORDER BY q" + frame +
                 ") FROM (SELECT p,q,sum(sum(f)) OVER (PARTITION BY p ORDER BY q" + frame +
                 ") r FROM w WHERE q IS NOT NULL GROUP BY p,q)");
  compare_window("SELECT id,min(DATE '2020-01-01'+v) OVER (PARTITION BY p ORDER BY id" + frame +
                 "),max(DATE '2020-01-01'+v) OVER (PARTITION BY p ORDER BY id" + frame +
                 ") FROM w");
  compare_window("SELECT id,sum(v::BIGINT) OVER (PARTITION BY p ORDER BY id" + frame +
                 "),sum(v::SMALLINT) OVER (PARTITION BY p ORDER BY id" + frame + ") FROM w");
  compare_window("SELECT id,count(s) OVER (PARTITION BY p ORDER BY id" + frame + ") FROM w");
  // Several stages: a running aggregate next to a ranking function and a whole partition aggregate.
  compare_window("SELECT id,sum(v) OVER (PARTITION BY p ORDER BY id" + frame +
                 "),rank() OVER (PARTITION BY p ORDER BY id),sum(v) OVER (PARTITION BY p) FROM w");
  compare_window("SELECT id,sum(v) OVER (PARTITION BY p ORDER BY id" + frame +
                 "),max(v) OVER (PARTITION BY q ORDER BY id" + frame + ") FROM w");
  // A running aggregate of an aggregate, over a join, the shape of TPC-DS Q51.
  compare_window("SELECT p,q,sum(sum(d)) OVER (PARTITION BY p ORDER BY q" + frame +
                 ") FROM (SELECT p,q,d FROM w WHERE q IS NOT NULL) GROUP BY p,q");
  compare_window(
    "SELECT p,q,max(a) OVER (PARTITION BY p ORDER BY q" + frame +
    "),max(b) OVER (PARTITION BY p ORDER BY q" + frame +
    ") FROM (SELECT coalesce(x.p,y.p) p,coalesce(x.q,y.q) q,x.s a,y.s b FROM "
    "(SELECT p,q,sum(d) s FROM w WHERE q IS NOT NULL AND id%2=0 GROUP BY p,q) x FULL OUTER JOIN "
    "(SELECT p,q,sum(d) s FROM w WHERE q IS NOT NULL AND id%3=0 GROUP BY p,q) y "
    "ON x.p=y.p AND x.q=y.q)");
}

TEST_CASE_METHOD(WindowFixture,
                 "framed SQL windows execute on GPU",
                 "[integration][gpu_execution][window_sql][window_framed]")
{
  // ROWS frames order by id, which is unique, so every frame is determined. RANGE frames are
  // determined by their peers, so they may order by keys with ties. ROWS BETWEEN UNBOUNDED
  // PRECEDING AND CURRENT ROW is a running aggregate and is tested with those.
  compare_window(
    "SELECT id,p,sum(v) OVER (PARTITION BY p ORDER BY id "
    "ROWS BETWEEN UNBOUNDED PRECEDING AND 1 FOLLOWING) FROM w");
  compare_window(
    "SELECT id,sum(d) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 2 PRECEDING AND 3 FOLLOWING),"
    "count(v) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 2 PRECEDING AND 3 FOLLOWING),"
    "min(v) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 2 PRECEDING AND 3 FOLLOWING),"
    "max(d) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 2 PRECEDING AND 3 FOLLOWING) FROM w");
  compare_window(
    "SELECT id,sum(v) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN CURRENT ROW AND "
    "UNBOUNDED FOLLOWING),count(*) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 5 FOLLOWING AND "
    "7 FOLLOWING) FROM w");
  // The default frame, RANGE BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW, over keys with ties.
  compare_window(
    "SELECT id,sum(v) OVER (PARTITION BY p ORDER BY q),sum(d) OVER (PARTITION BY p ORDER BY q),"
    "count(*) OVER (PARTITION BY p ORDER BY q),min(v) OVER (PARTITION BY p ORDER BY q),"
    "max(s) OVER (PARTITION BY p ORDER BY q) FROM w");
  compare_window(
    "SELECT id,count(v) OVER (PARTITION BY p ORDER BY q,v RANGE BETWEEN CURRENT ROW AND "
    "UNBOUNDED FOLLOWING) FROM w");
  compare_window("SELECT id,avg(v) OVER (PARTITION BY p ORDER BY id ROWS 4 PRECEDING) FROM w", {1});
  compare_window(
    "SELECT id,avg(d) OVER (PARTITION BY p ORDER BY q),avg(f) OVER (PARTITION BY p ORDER BY q) "
    "FROM w",
    {1, 2});
}

TEST_CASE_METHOD(WindowFixture,
                 "framed SQL windows order NULLs and descending keys like DuckDB",
                 "[integration][gpu_execution][window_sql][window_framed]")
{
  // NULL partition keys form one partition.
  compare_window(
    "SELECT id,sum(v) OVER (PARTITION BY q ORDER BY id ROWS BETWEEN 1 PRECEDING AND CURRENT ROW) "
    "FROM w");
  for (std::string const order :
       {"v ASC NULLS FIRST", "v ASC NULLS LAST", "v DESC NULLS FIRST", "v DESC NULLS LAST"}) {
    compare_window("SELECT id,sum(d) OVER (PARTITION BY p ORDER BY " + order +
                   "),count(*) OVER (PARTITION BY p ORDER BY " + order + ") FROM w");
    compare_window("SELECT id,sum(v) OVER (PARTITION BY p ORDER BY " + order +
                   ",id ROWS BETWEEN 3 PRECEDING AND CURRENT ROW) FROM w");
  }
  compare_window(
    "SELECT id,sum(v) OVER (PARTITION BY q,s ORDER BY id DESC ROWS BETWEEN UNBOUNDED PRECEDING "
    "AND 1 FOLLOWING) FROM w");
}

TEST_CASE_METHOD(WindowFixture,
                 "framed SQL windows stack with other window stages",
                 "[integration][gpu_execution][window_sql][window_framed]")
{
  // Expression keys and arguments become hidden columns of the prepared input.
  compare_window(
    "SELECT id,sum(v+1) OVER (PARTITION BY p+1 ORDER BY id*2 ROWS 2 PRECEDING),"
    "max(v+1) OVER (PARTITION BY p+1 ORDER BY id*2) FROM w");
  // Several frames over one ORDER BY share a stage.
  compare_window(
    "SELECT id,sum(v) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 1 FOLLOWING AND UNBOUNDED "
    "FOLLOWING),sum(v) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 1 PRECEDING AND 1 FOLLOWING),"
    "min(v) OVER (PARTITION BY p ORDER BY id) FROM w");
  // Framed, whole-partition, ranking and running stages, with the results restored to the SELECT
  // order.
  compare_window(
    "SELECT id,rank() OVER (PARTITION BY p ORDER BY v),"
    "sum(v) OVER (PARTITION BY p ORDER BY id ROWS 3 PRECEDING),sum(v) OVER (PARTITION BY p),"
    "max(v) OVER (PARTITION BY q ORDER BY id ROWS UNBOUNDED PRECEDING) FROM w");
  // A frame over a framed result, the shape of TPC-DS Q51 with framed instead of running windows.
  // The argument is a DOUBLE: a framed SUM over the DECIMAL(38) a DECIMAL sum gives is declined.
  // Its values are multiples of 0.5, so the sums are exact in any order.
  compare_window(
    "SELECT p,q,c,max(c) OVER (PARTITION BY p ORDER BY q ROWS 2 PRECEDING) FROM "
    "(SELECT p,q,sum(sum(f)) OVER (PARTITION BY p ORDER BY q " +
    std::string("ROWS BETWEEN UNBOUNDED PRECEDING AND 1 FOLLOWING") +
    ") c "
    "FROM w GROUP BY p,q) t");
  // ORDER BY with a frame over the whole partition needs no sort.
  compare_window(
    "SELECT id,sum(v) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND "
    "UNBOUNDED FOLLOWING) FROM w");
}

TEST_CASE_METHOD(WindowFixture,
                 "current-row windows use sorted range carries",
                 "[integration][gpu_execution][window_sql][window_carry]")
{
  run_ok("SET max_sort_partition_bytes=1024");
  run_ok("SET sort_sample_bytes=1024");
  compare_window(
    "SELECT id,avg(v) OVER (PARTITION BY p ORDER BY id ROWS UNBOUNDED PRECEDING),"
    "sum(v) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING),"
    "count(v) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING),"
    "max(s) OVER (PARTITION BY p ORDER BY id ROWS UNBOUNDED PRECEDING),"
    "min(f) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING)"
    " FROM w",
    {1});
  compare_window(
    "SELECT id,count(*) OVER (ORDER BY q NULLS FIRST),"
    "max(s) OVER (ORDER BY q NULLS FIRST RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING),"
    "sum(v) OVER (ORDER BY q NULLS FIRST ROWS BETWEEN UNBOUNDED PRECEDING AND UNBOUNDED FOLLOWING)"
    " FROM w");
}

TEST_CASE_METHOD(
  WindowFixture,
  "framed SQL windows span sort ranges across straddled groups, peers and unpartitioned inputs",
  "[integration][gpu_execution][window_sql][window_framed]")
{
  // Tiny sort ranges force partitions and peer runs across range cuts.
  run_ok("SET max_sort_partition_bytes=1024");
  run_ok("SET sort_sample_bytes=1024");
  compare_window(
    "SELECT id,sum(v) OVER (PARTITION BY id%101 ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 "
    "FOLLOWING),"
    "count(*) OVER (PARTITION BY id%101 ORDER BY id) FROM w");
  compare_window(
    "SELECT id,sum(v) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 "
    "FOLLOWING) "
    "FROM (SELECT * FROM w UNION ALL SELECT id+3000,p,q,v,d,f,s FROM w) t");
  compare_window(
    "SELECT id,sum(v) OVER (PARTITION BY id<10 ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 "
    "FOLLOWING) FROM w");
  compare_window(
    "SELECT id,sum(v) OVER (PARTITION BY id<10 ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND 1 "
    "FOLLOWING) FROM w ORDER BY id<10,id");

  // Unpartitioned framed windows, displaced frames, overlapping siblings, and NULL peers.
  compare_window(
    "SELECT id,sum(v) OVER (ORDER BY id),"
    "sum(v) OVER (ORDER BY id ROWS BETWEEN 3 PRECEDING AND 1 PRECEDING),"
    "sum(v) OVER (ORDER BY id ROWS BETWEEN 1 FOLLOWING AND 3 FOLLOWING),"
    "avg(v) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW),"
    "max(s) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) FROM w",
    {4});
  compare_window(
    "SELECT id,sum(v) OVER (PARTITION BY p ORDER BY q NULLS FIRST),"
    "count(*) OVER (PARTITION BY p ORDER BY q DESC NULLS LAST),"
    "min(v) OVER (ORDER BY q NULLS LAST RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) FROM w");

  // Verify directly on the executed engine's range index that both a partition group and a peer
  // run actually straddled a range cut under max_sort_partition_bytes=1024.
  auto check_straddle = [&](std::string const& sql, bool expect_peer_straddle) {
    auto sirius_ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
    REQUIRE(sirius_ctx != nullptr);
    duckdb::SiriusContext::StandaloneQueryScope scope(
      *sirius_ctx, *con->context, "window_straddle");
    sirius::test::with_initialized_engine(
      *con,
      sql,
      [&](sirius::sirius_engine& engine) {
        sirius::op::sirius_physical_window const* found              = nullptr;
        sirius::op::sirius_physical_window_ghost_slice const* slicer = nullptr;
        sirius::op::sirius_physical_window_index const* index        = nullptr;
        for (auto const& pipe : engine.new_scheduled) {
          for (auto const& op_ref : pipe->get_operators()) {
            if (op_ref.get().type == sirius::op::SiriusPhysicalOperatorType::WINDOW) {
              found = &op_ref.get().Cast<sirius::op::sirius_physical_window>();
            } else if (op_ref.get().type ==
                       sirius::op::SiriusPhysicalOperatorType::WINDOW_GHOST_SLICE) {
              slicer = &op_ref.get().Cast<sirius::op::sirius_physical_window_ghost_slice>();
            } else if (op_ref.get().type == sirius::op::SiriusPhysicalOperatorType::WINDOW_INDEX) {
              index = &op_ref.get().Cast<sirius::op::sirius_physical_window_index>();
            }
          }
        }
        REQUIRE(found != nullptr);
        REQUIRE(slicer == nullptr);
        REQUIRE(index != nullptr);
        engine.execute();
        auto const descs = index->range_index()->descriptors();
        REQUIRE(descs.size() > 1);
        sirius::op::window_key_spec const spec{found->partition_columns(), found->order()};
        bool group_straddled = false;
        bool peer_straddled  = false;
        for (std::size_t i = 0; i + 1 < descs.size(); ++i) {
          group_straddled |=
            sirius::op::same_window_group(spec, descs[i].last_key, descs[i + 1].first_key);
          peer_straddled |=
            (sirius::op::compare_window_keys(spec, descs[i].last_key, descs[i + 1].first_key) ==
             std::strong_ordering::equal);
        }
        CHECK(group_straddled);
        if (expect_peer_straddle) { CHECK(peer_straddled); }
      },
      scope.query_id());
    std::move(scope).finish();
  };
  check_straddle("SELECT id,sum(v) OVER (PARTITION BY p ORDER BY q NULLS FIRST) FROM w",
                 /*expect_peer_straddle=*/true);

  // Constant-offset RANGE and detached ROWS across tiny sort ranges (integers, decimals including
  // scale mismatches, dates, timestamps, 0 offsets, reversed bounds, ASC/DESC, NULLS FIRST/LAST,
  // and sibling frames partially filling gaps).
  compare_window(
    "SELECT id,"
    "sum(v) OVER (PARTITION BY p ORDER BY q ASC NULLS FIRST RANGE BETWEEN 3 PRECEDING AND 2 "
    "FOLLOWING),"
    "sum(v) OVER (PARTITION BY p ORDER BY q DESC NULLS LAST RANGE BETWEEN 5 PRECEDING AND 2 "
    "PRECEDING),"
    "count(*) OVER (PARTITION BY p ORDER BY q ASC NULLS LAST RANGE BETWEEN 0 PRECEDING AND 0 "
    "FOLLOWING),"
    "sum(v) OVER (PARTITION BY p ORDER BY q ASC NULLS FIRST RANGE BETWEEN 1 PRECEDING AND 4 "
    "PRECEDING) FROM w");
  compare_window(
    "SELECT id,"
    "sum(v) OVER (ORDER BY d ASC NULLS FIRST RANGE BETWEEN 1.50 PRECEDING AND 0.75 FOLLOWING),"
    "avg(v) OVER (ORDER BY d DESC NULLS LAST RANGE BETWEEN 0.5 PRECEDING AND 0.125 FOLLOWING) "
    "FROM w",
    {2});
  run_ok(
    "CREATE TABLE wt AS SELECT id, p, v, "
    "CASE WHEN q IS NULL THEN NULL WHEN id%11=0 THEN DATE 'infinity' "
    "WHEN id%13=0 THEN DATE '-infinity' ELSE DATE '2000-01-01' + q END dt, "
    "CASE WHEN id%9=0 THEN NULL WHEN id%11=0 THEN TIMESTAMP 'infinity' "
    "WHEN id%13=0 THEN TIMESTAMP '-infinity' "
    "ELSE TIMESTAMP '2020-01-01 00:00:00' + to_seconds(id * 10) END ts "
    "FROM w");
  run_ok("CHECKPOINT");
  compare_window(
    "SELECT id,"
    "sum(v) OVER (PARTITION BY p ORDER BY dt RANGE BETWEEN 3 PRECEDING AND 2 FOLLOWING),"
    "sum(v) OVER (PARTITION BY p ORDER BY dt DESC RANGE BETWEEN INTERVAL 4 DAY PRECEDING AND "
    "INTERVAL 1 DAY PRECEDING),"
    "count(*) OVER (ORDER BY dt RANGE BETWEEN 1 FOLLOWING AND 2 FOLLOWING),"
    "count(*) OVER (ORDER BY dt ASC NULLS FIRST RANGE BETWEEN UNBOUNDED PRECEDING AND 2 "
    "PRECEDING),"
    "sum(v) OVER (ORDER BY dt DESC NULLS LAST RANGE BETWEEN 2 FOLLOWING AND 1 FOLLOWING),"
    "count(v) OVER (ORDER BY ts RANGE BETWEEN INTERVAL 50 SECOND PRECEDING AND INTERVAL 20 SECOND "
    "PRECEDING),"
    "count(*) OVER (ORDER BY ts RANGE BETWEEN INTERVAL 10 SECOND FOLLOWING AND INTERVAL 20 SECOND "
    "FOLLOWING) FROM wt");
  // Detached ROWS paired with a closer sibling that partially fills the gap.
  compare_window(
    "SELECT id,"
    "sum(v) OVER (ORDER BY id ROWS BETWEEN 40 PRECEDING AND 30 PRECEDING),"
    "sum(v) OVER (ORDER BY id ROWS BETWEEN 3 PRECEDING AND CURRENT ROW),"
    "sum(v) OVER (ORDER BY id ROWS BETWEEN 30 FOLLOWING AND 40 FOLLOWING) FROM w");

  run_ok("RESET max_sort_partition_bytes");
  run_ok("RESET sort_sample_bytes");
}

TEST_CASE_METHOD(WindowFixture,
                 "displaced RANGE uses positioned request and reply stages",
                 "[integration][gpu_execution][window_sql][displaced_window]")
{
  run_ok("SET max_sort_partition_bytes=1024");
  run_ok("SET sort_sample_bytes=1024");
  std::string const prefix =
    "SELECT id, count(*) OVER w1, count(v) OVER w1, sum(v) OVER w1, avg(v) OVER w1, "
    "min(v) OVER w1, max(v) OVER w1 FROM w WHERE q IS NOT NULL "
    "WINDOW w1 AS (PARTITION BY p ORDER BY q RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)";
  compare_window(prefix, {4});
  compare_window(
    "SELECT id, count(*) OVER w1, sum(v) OVER w1 FROM w WHERE q IS NOT NULL "
    "WINDOW w1 AS (PARTITION BY p ORDER BY q DESC RANGE BETWEEN 1 FOLLOWING AND UNBOUNDED "
    "FOLLOWING)");
  compare_window(
    "SELECT id, count(*) OVER (PARTITION BY p ORDER BY q NULLS FIRST RANGE BETWEEN UNBOUNDED "
    "PRECEDING AND 1 PRECEDING), sum(v) OVER (PARTITION BY p ORDER BY q DESC NULLS LAST "
    "RANGE BETWEEN 1 FOLLOWING AND UNBOUNDED FOLLOWING) FROM w");
  compare_window(
    "SELECT id, count(v) OVER w1, min(v) OVER w1, max(f) OVER w1 "
    "FROM w WHERE q IS NOT NULL "
    "WINDOW w1 AS (ORDER BY q DESC RANGE BETWEEN 2 FOLLOWING AND UNBOUNDED FOLLOWING)");
  compare_window(
    "SELECT id, sum(v) OVER (ORDER BY q NULLS FIRST "
    "RANGE BETWEEN UNBOUNDED PRECEDING AND 2 PRECEDING) FROM w");
  run_ok(
    "CREATE TABLE grouped_range AS SELECT id, q, v, CASE WHEN id < 2100 THEN NULL "
    "ELSE 'group_' || (id // 5)::VARCHAR END AS p FROM w");
  run_ok("CHECKPOINT");
  compare_window(
    "SELECT id, count(*) OVER wf, sum(v) OVER wf, max(v) OVER wf FROM grouped_range "
    "WINDOW wf AS (PARTITION BY p ORDER BY q DESC NULLS LAST "
    "RANGE BETWEEN 2 FOLLOWING AND UNBOUNDED FOLLOWING)");
  compare_window(
    "SELECT id, count(v) OVER wf, min(v) OVER wf FROM grouped_range "
    "WINDOW wf AS (PARTITION BY p ORDER BY q NULLS FIRST "
    "RANGE BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)");
  std::string const mixed =
    "SELECT id, count(*) OVER (PARTITION BY p ORDER BY q RANGE BETWEEN UNBOUNDED PRECEDING "
    "AND 1 PRECEDING), sum(v) OVER (PARTITION BY p ORDER BY q RANGE BETWEEN 1 PRECEDING AND "
    "CURRENT ROW) FROM w WHERE q IS NOT NULL";
  compare_window(mixed);

  auto const context = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(context);
  auto const verify_endpoint_execution = [&](bool single_range) {
    duckdb::SiriusContext::StandaloneQueryScope scope(
      *context, *con->context, "displaced_range_plan");
    sirius::test::with_initialized_engine(
      *con,
      mixed,
      [&](sirius::sirius_engine& engine) {
        using enum sirius::op::SiriusPhysicalOperatorType;
        std::map<sirius::op::SiriusPhysicalOperatorType, std::size_t> counts;
        sirius::op::sirius_physical_window_index const* index    = nullptr;
        sirius::op::sirius_physical_window_endpoint const* route = nullptr;
        sirius::op::sirius_physical_window_endpoint const* reply = nullptr;
        for (auto const& pipe : engine.new_scheduled) {
          for (auto const& ref : pipe->get_operators()) {
            ++counts[ref.get().type];
            if (ref.get().type == WINDOW_ENDPOINT_ROUTE) {
              route = &ref.get().Cast<sirius::op::sirius_physical_window_endpoint>();
            }
            if (ref.get().type == WINDOW_ENDPOINT_REPLY) {
              reply = &ref.get().Cast<sirius::op::sirius_physical_window_endpoint>();
            }
            if (ref.get().type == WINDOW_INDEX) {
              index = &ref.get().Cast<sirius::op::sirius_physical_window_index>();
            }
          }
        }
        REQUIRE(counts[WINDOW_ENDPOINT_ROUTE] == 1);
        REQUIRE(counts[WINDOW_ENDPOINT_REPLY] == 1);
        REQUIRE(counts[WINDOW_GHOST_SLICE] == 0);
        REQUIRE(counts[MERGE_SORT] == 1);
        REQUIRE(index != nullptr);
        engine.execute();
        auto const ranges = index->range_index()->descriptors();
        REQUIRE(route);
        REQUIRE(reply);
        if (single_range) {
          REQUIRE(ranges.size() == 1);
          CHECK(route->transfers().payloads == 0);
          CHECK(reply->transfers().payloads == 0);
          return;
        }
        REQUIRE(ranges.size() > 1);
        sirius::op::window_key_spec const spec{
          {0}, {{1}, {cudf::order::ASCENDING}, {cudf::null_order::AFTER}}};
        bool split_peer = false;
        for (std::size_t i = 1; i < ranges.size(); ++i) {
          split_peer |= compare_window_keys(spec, ranges[i - 1].last_key, ranges[i].first_key) == 0;
        }
        CHECK(split_peer);
        CHECK(route->transfers().remote_payloads > 0);
        CHECK(reply->transfers().remote_payloads > 0);
      },
      scope.query_id());
    std::move(scope).finish();
  };
  verify_endpoint_execution(false);
  run_ok("SET max_sort_partition_bytes=1073741824");
  compare_window(mixed);
  verify_endpoint_execution(true);
  run_ok("RESET max_sort_partition_bytes");
  run_ok("RESET sort_sample_bytes");
}

TEST_CASE_METHOD(WindowFixture,
                 "timestamp RANGE uses finite cuts at infinity encodings",
                 "[integration][gpu_execution][window_sql][displaced_window][ordered_cuts_gpu]")
{
  run_ok("SET gpu_execution=false");
  run_ok(
    "CREATE TABLE temporal_cuts AS "
    "SELECT id::INTEGER id, CASE id%6 WHEN 0 THEN make_timestamp(9223372036854775787) "
    "WHEN 1 THEN make_timestamp(9223372036854775797) "
    "WHEN 2 THEN make_timestamp(9223372036854775802) "
    "WHEN 3 THEN TIMESTAMP 'infinity' WHEN 4 THEN TIMESTAMP 'infinity' END k, "
    "CASE id%6 WHEN 0 THEN 1 WHEN 2 THEN 3 WHEN 3 THEN 4 WHEN 5 THEN 6 END v "
    "FROM range(3000) t(id)");
  run_ok("CHECKPOINT");
  std::string const sql =
    "SELECT id, count(*) OVER suffix, sum(v) OVER suffix, count(*) OVER bounded "
    "FROM temporal_cuts "
    "WINDOW suffix AS (ORDER BY k NULLS LAST RANGE BETWEEN INTERVAL '10 microseconds' "
    "FOLLOWING AND UNBOUNDED FOLLOWING), "
    "bounded AS (ORDER BY k NULLS LAST RANGE BETWEEN CURRENT ROW AND INTERVAL '10 microseconds' "
    "FOLLOWING)";
  auto const cpu = con->Query(sql);
  REQUIRE(cpu->HasError());
  CHECK(cpu->GetError().find("timestamp range") != std::string::npos);

  run_ok("SET gpu_execution=true");
  run_ok("SET enable_duckdb_fallback=false");
  run_ok("SET sort_sample_bytes=1024");
  auto const context = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(context);
  for (bool const single_batch : {true, false}) {
    run_ok(single_batch ? "SET max_sort_partition_bytes=1073741824"
                        : "SET max_sort_partition_bytes=1024");
    {
      duckdb::SiriusContext::StandaloneQueryScope scope(
        *context, *con->context, "ordered_timestamp_range_plan");
      sirius::test::with_initialized_engine(
        *con,
        sql,
        [&](sirius::sirius_engine& engine) {
          using enum sirius::op::SiriusPhysicalOperatorType;
          sirius::op::sirius_physical_window_index const* index    = nullptr;
          sirius::op::sirius_physical_window_endpoint const* route = nullptr;
          for (auto const& pipe : engine.new_scheduled) {
            for (auto const& ref : pipe->get_operators()) {
              if (ref.get().type == WINDOW_INDEX) {
                index = &ref.get().Cast<sirius::op::sirius_physical_window_index>();
              }
              if (ref.get().type == WINDOW_ENDPOINT_ROUTE) {
                route = &ref.get().Cast<sirius::op::sirius_physical_window_endpoint>();
              }
            }
          }
          REQUIRE(index);
          REQUIRE(route);
          engine.execute();
          auto const batches = index->range_index()->descriptors().size();
          REQUIRE(batches > 0);
          CHECK((batches == 1) == single_batch);
          CHECK(route->transfers().owner_bounds_uploaded <= 2 * batches - 1);
          CHECK((route->transfers().remote_payloads == 0) == single_batch);
        },
        scope.query_id());
      std::move(scope).finish();
    }
    auto const result = con->Query(sql);
    if (result->HasError()) { FAIL(result->GetError()); }
    REQUIRE(result->RowCount() == 3000);
    constexpr std::array<std::int64_t, 6> suffix_counts{2500, 1500, 1500, 1500, 1500, 500};
    constexpr std::array<std::int64_t, 6> sums{6500, 5000, 5000, 5000, 5000, 3000};
    constexpr std::array<std::int64_t, 6> bounded_counts{1000, 1000, 500, 1000, 1000, 500};
    std::vector<bool> seen(result->RowCount());
    for (std::size_t r = 0; r < result->RowCount(); ++r) {
      auto const id = result->Collection().GetValue(0, r).GetValue<int>();
      REQUIRE(id >= 0);
      REQUIRE(static_cast<std::size_t>(id) < seen.size());
      REQUIRE_FALSE(seen[id]);
      seen[id] = true;
      CHECK(result->Collection().GetValue(1, r).GetValue<std::int64_t>() == suffix_counts[id % 6]);
      CHECK(result->Collection().GetValue(2, r).GetValue<std::int64_t>() == sums[id % 6]);
      CHECK(result->Collection().GetValue(3, r).GetValue<std::int64_t>() == bounded_counts[id % 6]);
    }
  }
}

TEST_CASE_METHOD(WindowFixture,
                 "timestamp RANGE orders its finite minimum after negative infinity",
                 "[integration][gpu_execution][window_sql][displaced_window][ordered_cuts_gpu]")
{
  run_ok("SET gpu_execution=false");
  run_ok(
    "CREATE TABLE minimum_ticks AS "
    "SELECT id::INTEGER id, CASE id%5 WHEN 0 THEN make_timestamp('-9223372036854775808'::BIGINT) "
    "WHEN 1 THEN TIMESTAMP '-infinity' WHEN 2 THEN make_timestamp(-9223372036854775806) "
    "WHEN 3 THEN make_timestamp(-9223372036854775805) END k FROM range(2500) t(id)");
  run_ok("CHECKPOINT");
  run_ok("SET gpu_execution=true");
  run_ok("SET enable_duckdb_fallback=false");
  run_ok("SET sort_sample_bytes=1024");
  std::string const sql =
    "SELECT id, k, count(*) OVER (ORDER BY k NULLS LAST RANGE BETWEEN UNBOUNDED PRECEDING "
    "AND INTERVAL '1 microsecond' FOLLOWING) FROM minimum_ticks";
  for (auto const size : {1024, 1073741824}) {
    run_ok("SET max_sort_partition_bytes=" + std::to_string(size));
    auto const result = con->Query(sql);
    if (result->HasError()) { FAIL(result->GetError()); }
    REQUIRE(result->RowCount() == 2500);
    constexpr auto minimum = std::numeric_limits<std::int64_t>::min();
    constexpr std::array<std::int64_t, 4> original_ticks{minimum, minimum + 1, minimum + 2, minimum + 3};
    constexpr std::array<std::int64_t, 5> counts{1000, 500, 2000, 2000, 2500};
    for (std::size_t r = 0; r < result->RowCount(); ++r) {
      auto const key = result->Collection().GetValue(0, r).GetValue<int>() % 5;
      auto const timestamp = result->Collection().GetValue(1, r);
      if (key == 4) {
        CHECK(timestamp.IsNull());
      } else {
        CHECK(duckdb::TimestampValue::Get(timestamp).value == original_ticks[key]);
      }
      CHECK(result->Collection().GetValue(2, r).GetValue<std::int64_t>() == counts[key]);
    }
  }
}

TEST_CASE_METHOD(WindowFixture,
                 "displaced RANGE retains constant partition keys in public SQL",
                 "[integration][gpu_execution][window_sql][displaced_window][range_control]")
{
  run_ok("SET max_sort_partition_bytes=1024");
  run_ok("SET sort_sample_bytes=1024");
  run_ok(
    "CREATE TABLE range_control AS SELECT i::INTEGER id, (i // 9)::INTEGER x, "
    "CASE WHEN i%13=0 THEN NULL ELSE (1 + ((17*i + 3)%97))::INTEGER END v, "
    "7::INTEGER gi, 'constant'::VARCHAR gs, NULL::INTEGER gn FROM range(2048) r(i)");
  run_ok("CHECKPOINT");
  auto const context = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(context);
  for (std::string const key : {"", "gi", "gs", "gn"}) {
    CAPTURE(key);
    auto const partition = key.empty() ? "" : "PARTITION BY " + key + " ";
    auto const sql =
      "SELECT id, count(*) OVER wf, sum(v) OVER wf FROM range_control WINDOW wf AS (" + partition +
      "ORDER BY x RANGE BETWEEN 2 FOLLOWING AND UNBOUNDED FOLLOWING)";
    compare_window(sql);
    duckdb::SiriusContext::StandaloneQueryScope scope(
      *context, *con->context, "displaced_range_constant_key");
    sirius::test::with_initialized_engine(
      *con,
      sql,
      [&](sirius::sirius_engine& engine) {
        using enum sirius::op::SiriusPhysicalOperatorType;
        sirius::op::sirius_physical_window_index const* index    = nullptr;
        sirius::op::sirius_physical_window_endpoint const* route = nullptr;
        sirius::op::sirius_physical_window_endpoint const* reply = nullptr;
        for (auto const& pipe : engine.new_scheduled) {
          for (auto const& ref : pipe->get_operators()) {
            auto const& op = ref.get();
            if (op.type == WINDOW_INDEX) {
              index = &op.Cast<sirius::op::sirius_physical_window_index>();
            }
            if (op.type == WINDOW_ENDPOINT_ROUTE) {
              route = &op.Cast<sirius::op::sirius_physical_window_endpoint>();
            }
            if (op.type == WINDOW_ENDPOINT_REPLY) {
              reply = &op.Cast<sirius::op::sirius_physical_window_endpoint>();
            }
          }
        }
        REQUIRE(index);
        REQUIRE(route);
        REQUIRE(reply);
        engine.execute();
        auto const ranges = index->range_index()->descriptors();
        REQUIRE(ranges.size() > 1);
        for (auto const& range : ranges) {
          REQUIRE(range.first_key.size() == (key.empty() ? 1 : 2));
          if (key == "gi") { CHECK(std::get<__int128_t>(range.first_key[0].value) == 7); }
          if (key == "gs") { CHECK(std::get<std::string>(range.first_key[0].value) == "constant"); }
          if (key == "gn") { CHECK(range.first_key[0].is_null()); }
        }
        CHECK(route->transfers().remote_payloads > 0);
        CHECK(reply->transfers().remote_payloads > 0);
      },
      scope.query_id());
    std::move(scope).finish();
  }
  run_ok("RESET max_sort_partition_bytes");
  run_ok("RESET sort_sample_bytes");
}

TEST_CASE_METHOD(WindowFixture,
                 "displaced ROWS sends clipped and remote ordinal intervals",
                 "[integration][gpu_execution][window_sql][displaced_window]")
{
  run_ok("SET max_sort_partition_bytes=1024");
  run_ok("SET sort_sample_bytes=1024");
  for (auto const* bounds : {"UNBOUNDED PRECEDING AND 100 PRECEDING",
                             "UNBOUNDED PRECEDING AND 100 FOLLOWING",
                             "100 PRECEDING AND UNBOUNDED FOLLOWING",
                             "100 FOLLOWING AND UNBOUNDED FOLLOWING"}) {
    compare_window(
      "SELECT id, count(*) OVER w1, count(v) OVER w1, sum(v) OVER w1, avg(v) OVER w1 "
      "FROM w WINDOW w1 AS (PARTITION BY p, id % 2 ORDER BY id DESC ROWS BETWEEN " +
        std::string(bounds) + ")",
      {4});
  }
  compare_window(
    "SELECT id, count(*) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND "
    "10000 FOLLOWING) FROM w");
  auto const context = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(context);
  duckdb::SiriusContext::StandaloneQueryScope scope(*context, *con->context, "displaced_rows_plan");
  sirius::test::with_initialized_engine(
    *con,
    "SELECT count(*) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND 100 PRECEDING) FROM w",
    [](sirius::sirius_engine& engine) {
      using enum sirius::op::SiriusPhysicalOperatorType;
      std::map<sirius::op::SiriusPhysicalOperatorType, std::size_t> counts;
      for (auto const& pipe : engine.new_scheduled) {
        for (auto const& ref : pipe->get_operators()) {
          ++counts[ref.get().type];
        }
      }
      CHECK(counts[WINDOW_ENDPOINT_ROUTE] == 1);
      CHECK(counts[WINDOW_ENDPOINT_REPLY] == 1);
      CHECK(counts[WINDOW_GHOST_SLICE] == 0);
    },
    scope.query_id());
  std::move(scope).finish();
  run_ok("RESET max_sort_partition_bytes");
  run_ok("RESET sort_sample_bytes");
}

TEST_CASE_METHOD(WindowFixture,
                 "unsupported SQL window semantics retain CPU fallback",
                 "[integration][gpu_execution][window_sql]")
{
  expect_plan_fallback_matches_cpu(
    "SELECT id,sum(v) OVER (PARTITION BY p ORDER BY id RANGE BETWEEN v PRECEDING AND CURRENT ROW) "
    "FROM w");
  expect_plan_fallback_matches_cpu(
    "SELECT id,sum(v) OVER (PARTITION BY p ORDER BY TIMESTAMP '2020-01-01' + to_days(q) RANGE "
    "BETWEEN INTERVAL '1 month' PRECEDING AND CURRENT ROW) FROM w");
  expect_plan_fallback_matches_cpu(
    "SELECT id,sum(v) OVER (PARTITION BY p ORDER BY f RANGE BETWEEN 1.5 PRECEDING AND CURRENT ROW) "
    "FROM w");
  expect_plan_fallback_matches_cpu(
    "SELECT id,sum(v) OVER (PARTITION BY p ORDER BY id GROUPS BETWEEN 1 PRECEDING AND CURRENT "
    "ROW) FROM w");
  expect_plan_fallback_matches_cpu(
    "SELECT id,percent_rank() OVER (PARTITION BY p ORDER BY v) FROM w");
  expect_plan_fallback_matches_cpu("SELECT id,sum(DISTINCT v) OVER () FROM w");
  expect_plan_fallback_matches_cpu("SELECT sum(v::DECIMAL(4,0)) OVER () FROM w");
}

TEST_CASE_METHOD(WindowFixture,
                 "original TPC-DS window query probes",
                 "[integration][gpu_execution][window_tpcds]")
{
  auto const number         = GENERATE(12, 20, 36, 47, 51, 53, 57, 63, 67, 70, 86, 89, 98);
  auto const root           = std::filesystem::path(__FILE__).parent_path();
  auto const* override_path = std::getenv("SIRIUS_TPCDS_TEST_DB_PATH");
  auto const database =
    override_path ? std::filesystem::path(override_path) : root / "data/duckdb/tpcds.duckdb";
  REQUIRE(std::filesystem::exists(database));
  run_ok("ATTACH IF NOT EXISTS '" + database.string() + "' AS tpcds (READ_ONLY)");
  run_ok("USE tpcds");
  // The fixture cuts the hash partitions of its small table to 1 KiB. A hash join also cuts its
  // output to that size, so these queries would run on batches of a few rows.
  run_ok("RESET hash_partition_bytes");

  std::ifstream file(root / "data/tpcds_queries" / (std::to_string(number) + ".sql"));
  REQUIRE(file.good());
  std::ostringstream text;
  text << file.rdbuf();
  auto sql = text.str();

  // Q47 and Q57 keep the first 100 rows of an order by the difference of two aggregates. The probe
  // compares all of their rows, ordered by the columns that identify a row, so that neither the
  // order nor the cutoff depends on a rounding difference.
  bool const compare_all = number == 47 || number == 57;
  if (compare_all) {
    std::string const limit = "LIMIT 100";
    auto const position     = sql.rfind(limit);
    REQUIRE(position != std::string::npos);
    sql.erase(position, limit.size());
  }
  INFO("TPC-DS Q" << number);

  // Run once as DuckDB plans it, and once with the window kept in the plan.
  auto const preserve_window = GENERATE(false, true);
  run_ok("SET disabled_optimizers='" + (preserve_window ? window_optimizers : original_optimizers) +
         "'");

  // The CPU result is the reference.
  run_ok("SET gpu_execution=false");
  auto explain = con->Query("EXPLAIN " + sql);
  REQUIRE_FALSE(explain->HasError());
  auto const retains_window = has_window(explain->ToString());
  if (preserve_window) { REQUIRE(retains_window); }
  auto expected = con->Query(sql);
  REQUIRE_FALSE(expected->HasError());

  // The GPU runs the whole query, with no fallback.
  run_ok("SET gpu_execution=true");
  auto const before = sirius::test::get_transparent_execution_stats(*con);
  auto actual       = con->Query(sql);
  REQUIRE(actual);
  if (actual->HasError()) { UNSCOPED_INFO(actual->GetError()); }
  REQUIRE_FALSE(actual->HasError());
  auto const after = sirius::test::get_transparent_execution_stats(*con);
  sirius::test::require_transparent_execution_delta(before, after, 1, 0, 1);
  REQUIRE(actual->GetTypes() == expected->GetTypes());

  auto gpu_rows = collect_rows(*actual);
  auto cpu_rows = collect_rows(*expected);
  REQUIRE(gpu_rows.size() == cpu_rows.size());

  // The cells of the floating point columns match within a relative tolerance of 1e-9. All other
  // cells, which include the columns that identify a row, match exactly.
  auto const types          = actual->GetTypes();
  auto const is_approximate = [&](size_t column) {
    auto const id = types[column].id();
    return id == duckdb::LogicalTypeId::DOUBLE || id == duckdb::LogicalTypeId::FLOAT;
  };

  if (compare_all) {
    // Order the rows by their exact columns. A floating point column must not decide the order.
    auto const by_exact_columns = [&](auto const& lhs, auto const& rhs) {
      for (size_t column = 0; column < lhs.size(); ++column) {
        if (is_approximate(column) || lhs[column] == rhs[column]) { continue; }
        return lhs[column] < rhs[column];
      }
      return false;
    };
    std::sort(gpu_rows.begin(), gpu_rows.end(), by_exact_columns);
    std::sort(cpu_rows.begin(), cpu_rows.end(), by_exact_columns);
  }

  for (size_t row = 0; row < gpu_rows.size(); ++row) {
    for (size_t column = 0; column < gpu_rows[row].size(); ++column) {
      REQUIRE(cells_equal(
        gpu_rows[row][column], cpu_rows[row][column], is_approximate(column) ? 1e-9 : 0.0));
    }
  }
}

TEST_CASE("SQL windows on two GPUs", "[integration][window_sql][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) { return; }
  auto* env = sirius::test::acquire_integration_env_for(2);
  REQUIRE(env != nullptr);
  REQUIRE(env->is_active());
  auto const database = std::filesystem::temp_directory_path() /
                        ("sirius_window_mgpu_" + std::to_string(::getpid()) + ".db");
  absl::Cleanup remove_database = [&database] {
    std::error_code ignored;
    std::filesystem::remove(database, ignored);
    std::filesystem::remove(database.string() + ".wal", ignored);
  };
  auto con    = std::make_unique<duckdb::Connection>(env->make_connection());
  auto run_ok = [&](std::string const& sql) {
    auto result = con->Query(sql);
    REQUIRE(result);
    if (result->HasError()) { UNSCOPED_INFO("query error: " << result->GetError()); }
    REQUIRE_FALSE(result->HasError());
    return result;
  };
  run_ok("ATTACH '" + database.string() + "' AS window_mgpu");
  run_ok("USE window_mgpu");
  run_ok("SET gpu_execution=false");
  run_ok(
    "CREATE TABLE w AS SELECT i::INTEGER id, (i%7)::INTEGER p, "
    "CASE WHEN i%5=0 THEN NULL ELSE (i%17)::INTEGER END v FROM range(30000) r(i)");
  run_ok("CHECKPOINT");
  run_ok("SET disabled_optimizers='window_self_join'");
  run_ok("SET hash_partition_bytes=1024");
  run_ok("SET max_sort_partition_bytes=2048");
  for (std::string const sql :
       {"SELECT id,count(*) OVER (PARTITION BY p),count(v) OVER (PARTITION BY p),"
        "min(v) OVER (PARTITION BY p),max(v) OVER (PARTITION BY p),sum(v) OVER (PARTITION BY p) "
        "FROM w",
        "SELECT id,count(v) OVER (),min(v) OVER (),max(v) OVER (),sum(v) OVER () FROM w",
        "SELECT id,rank() OVER (PARTITION BY p ORDER BY v),"
        "dense_rank() OVER (PARTITION BY p ORDER BY v) FROM w",
        "SELECT id,row_number() OVER (PARTITION BY p ORDER BY id DESC) FROM w",
        "SELECT id,rank() OVER (ORDER BY v),dense_rank() OVER (ORDER BY v) FROM w",
        "SELECT id,rank() OVER (PARTITION BY p ORDER BY v),sum(v) OVER (PARTITION BY id%5) FROM "
        "w",
        "SELECT id,sum(v) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND "
        "CURRENT ROW),max(v) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND "
        "CURRENT ROW) FROM w",
        "SELECT id,sum(v) OVER (ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) FROM "
        "w",
        "SELECT id,sum(v) OVER (PARTITION BY id%101 ORDER BY id ROWS BETWEEN UNBOUNDED PRECEDING "
        "AND 1 FOLLOWING),"
        "max(v) OVER (PARTITION BY p ORDER BY id ROWS BETWEEN 2 PRECEDING AND 2 FOLLOWING) FROM "
        "w",
        "SELECT id,sum(v) OVER (ORDER BY id),"
        "sum(v) OVER (ORDER BY id ROWS BETWEEN 5 PRECEDING AND 2 PRECEDING),"
        "count(*) OVER (ORDER BY v RANGE BETWEEN CURRENT ROW AND UNBOUNDED FOLLOWING) FROM w",
        "SELECT id,sum(v) OVER (PARTITION BY p ORDER BY v RANGE BETWEEN 3 PRECEDING AND 1 "
        "PRECEDING),"
        "sum(v) OVER (ORDER BY id ROWS BETWEEN 50 PRECEDING AND 40 PRECEDING),"
        "sum(v) OVER (ORDER BY id ROWS BETWEEN 2 PRECEDING AND CURRENT ROW) FROM w"}) {
    INFO(sql);
    run_ok("SET gpu_execution=false");
    auto cpu = sirius::test::collect_rows(*run_ok(sql));
    run_ok("SET gpu_execution=true");
    auto const before = sirius::test::get_transparent_execution_stats(*con);
    auto gpu          = run_ok(sql);
    sirius::test::require_transparent_execution_delta(
      before, sirius::test::get_transparent_execution_stats(*con), 1, 0, 1);
    REQUIRE(sirius::test::collect_rows(*gpu) == cpu);
  }
  con->Query("USE memory");
  con->Query("DETACH window_mgpu");
}
