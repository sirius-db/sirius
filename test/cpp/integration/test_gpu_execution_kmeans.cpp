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

/**
 * @file test_gpu_execution_kmeans.cpp
 * @brief End-to-end tests for sirius_kmeans_fit() / sirius_kmeans_assign(), the pair that
 *        clusters a pinned vector column and emits the assignment edge list that a
 *        cluster-ordered copy of the table is built from.
 */

#include <cudf/lists/lists_column_view.hpp>

#include <rmm/cuda_stream.hpp>

#include <cuda_runtime_api.h>

#include <catch.hpp>
#include <cucascade/memory/common.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <duckdb.hpp>
#include <scan_manager/sirius_scan_manager.hpp>
#include <telemetry/data_batch_probe.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/parquet_fixture_utils.hpp>
#include <utils/sirius_test_env.hpp>
#include <utils/transparent_execution_test_utils.hpp>
#include <vss/pinned_column.hpp>
#include <vss/vector_clustering.hpp>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <map>
#include <random>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

using KMeansFixture = sirius::test::GpuExecutionFixture;

namespace {

std::unique_ptr<duckdb::MaterializedQueryResult> query_ok(duckdb::Connection& con,
                                                          const std::string& sql)
{
  auto r = con.Query(sql);
  REQUIRE(r);
  if (r->HasError()) { UNSCOPED_INFO("query error: " << r->GetError()); }
  REQUIRE_FALSE(r->HasError());
  return std::unique_ptr<duckdb::MaterializedQueryResult>(
    static_cast<duckdb::MaterializedQueryResult*>(r.release()));
}

std::int64_t scalar_i64(duckdb::Connection& con, const std::string& sql)
{
  auto r = query_ok(con, sql);
  return r->GetValue(0, 0).GetValue<std::int64_t>();
}

// Sorted rows from a query that must succeed, so two result sets compare independent of the
// order rows happen to arrive in.
std::vector<std::vector<std::string>> ok_rows(duckdb::Connection& con, const std::string& sql)
{
  auto r = query_ok(con, sql);
  return sirius::test::GpuExecutionFixture::collect_rows(*r, /*sort=*/true);
}

// (probe id, distance rounded) pairs, sorted. Rounding happens here rather than in SQL because a
// projection over the join falls back to the CPU, which cannot execute the rewrite target.
std::vector<std::pair<std::string, long long>> distance_multiset(duckdb::Connection& con,
                                                                 const std::string& sql)
{
  auto const rows = ok_rows(con, sql);
  std::vector<std::pair<std::string, long long>> out;
  out.reserve(rows.size());
  for (auto const& r : rows) {
    out.emplace_back(r.at(0), std::llround(std::stod(r.at(1)) * 1000.0));
  }
  std::sort(out.begin(), out.end());
  return out;
}

void expect_error(duckdb::Connection& con, const std::string& sql, const std::string& needle)
{
  auto r = con.Query(sql);
  REQUIRE(r);
  REQUIRE(r->HasError());
  UNSCOPED_INFO("error was: " << r->GetError());
  REQUIRE(r->GetError().find(needle) != std::string::npos);
}

// Two tight, well-separated groups in 3-D: ids 0-199 near the origin, ids 200-399 near
// (100,100,100). Any sane 2-means splits them, so cluster membership is checkable without
// depending on which label each group happens to get.
void create_two_group_table(KMeansFixture& fixture, const std::string& table)
{
  fixture.run_ok("CREATE TABLE " + table + " (id INTEGER, vec FLOAT[3]);");
  fixture.run_ok("INSERT INTO " + table +
                 " SELECT i, [(i % 5)::float, (i % 3)::float, (i % 7)::float] "
                 "FROM range(200) t(i);");
  fixture.run_ok("INSERT INTO " + table +
                 " SELECT 200 + i, "
                 "[100.0 + (i % 5), 100.0 + (i % 3), 100.0 + (i % 7)]::FLOAT[3] "
                 "FROM range(200) t(i);");
  fixture.run_ok("CHECKPOINT;");
  fixture.run_ok("SELECT * FROM pin_table(name => '" + table +
                 "', tier => 'gpu', format => 'duckdb');");
}

}  // namespace

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_fit reports the knobs it resolved",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kmr_corpus");

  auto r = query_ok(*con,
                    "SELECT n_clusters, dim, train_rows, n_rows FROM sirius_kmeans_fit("
                    "'kmr_corpus','vec', name => 'kmr_c', n_clusters => 2);");
  REQUIRE(r->RowCount() == 1);
  CHECK(r->GetValue(0, 0).GetValue<std::int64_t>() == 2);
  CHECK(r->GetValue(1, 0).GetValue<std::int64_t>() == 3);
  CHECK(r->GetValue(3, 0).GetValue<std::int64_t>() == 400);
  // The default sample is 256 rows per cluster, which the 400-row table cannot supply.
  CHECK(r->GetValue(2, 0).GetValue<std::int64_t>() == 400);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_fit takes a table's rows as the centroids, row i as cluster i",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  // Centroids kept in a table come back exactly: on each pin tier, across more than one pinned
  // chunk, a fit with rows_are_centroids returns the rows in table order and trains nothing.
  auto const tier = GENERATE(std::string("gpu"), std::string("host"));
  run_ok(
    "CREATE TABLE kmr_rows AS SELECT i::INTEGER AS id, [i::FLOAT, (i * 7 % 13)::FLOAT, "
    "(i % 5)::FLOAT]::FLOAT[3] AS vec FROM range(150000) t(i) ORDER BY i;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'kmr_rows', tier => '" + tier +
         "', format => 'duckdb');");
  auto fit =
    query_ok(*con,
             "SELECT n_clusters, train_rows, n_rows FROM sirius_kmeans_fit('kmr_rows','vec', "
             "name => 'kmr_rows_c', rows_are_centroids => true);");
  CHECK(fit->GetValue(0, 0).GetValue<std::int64_t>() == 150000);
  CHECK(fit->GetValue(1, 0).GetValue<std::int64_t>() == 150000);
  auto const mismatched = query_ok(
    *con,
    "SELECT count(*) FROM sirius_kmeans_centroids('kmr_rows_c') c JOIN (SELECT id, "
    "unnest(vec) AS v, generate_subscripts(vec, 1) - 1 AS d FROM kmr_rows) r ON c.cluster_id = "
    "r.id AND c.dim_index = r.d WHERE c.value <> r.v;");
  CHECK(mismatched->GetValue(0, 0).GetValue<std::int64_t>() == 0);
  auto const values = query_ok(*con, "SELECT count(*) FROM sirius_kmeans_centroids('kmr_rows_c');");
  CHECK(values->GetValue(0, 0).GetValue<std::int64_t>() == 150000 * 3);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_fit defaults n_clusters to sqrt(n_rows)",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kma_corpus");

  auto const n = scalar_i64(*con,
                            "SELECT n_clusters FROM sirius_kmeans_fit("
                            "'kma_corpus','vec', name => 'kma_auto');");
  CHECK(n == 20);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_assign emits one edge per row and separates the two groups",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kmb_corpus");
  run_ok("SELECT * FROM sirius_kmeans_fit('kmb_corpus','vec', name => 'kmb_c', n_clusters => 2);");
  run_ok(
    "CREATE TABLE kmb_asg AS SELECT * FROM sirius_kmeans_assign('kmb_corpus','vec','kmb_c', "
    "n_probes => 1);");

  CHECK(scalar_i64(*con, "SELECT count(*) FROM kmb_asg;") == 400);
  CHECK(scalar_i64(*con, "SELECT count(DISTINCT row_id) FROM kmb_asg;") == 400);
  CHECK(scalar_i64(*con, "SELECT min(row_id) FROM kmb_asg;") == 0);
  CHECK(scalar_i64(*con, "SELECT max(row_id) FROM kmb_asg;") == 399);
  CHECK(scalar_i64(*con, "SELECT count(*) FROM kmb_asg WHERE cluster_id NOT IN (0,1);") == 0);
  CHECK(scalar_i64(*con, "SELECT count(*) FROM kmb_asg WHERE distance < 0;") == 0);

  // Each separated group lands wholly in one cluster, and the two land in different ones.
  CHECK(scalar_i64(*con, "SELECT count(DISTINCT cluster_id) FROM kmb_asg WHERE row_id < 200;") ==
        1);
  CHECK(scalar_i64(*con, "SELECT count(DISTINCT cluster_id) FROM kmb_asg WHERE row_id >= 200;") ==
        1);
  CHECK(scalar_i64(*con, "SELECT count(DISTINCT cluster_id) FROM kmb_asg;") == 2);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_assign repeats each row once per probe",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kmc_corpus");
  run_ok("SELECT * FROM sirius_kmeans_fit('kmc_corpus','vec', name => 'kmc_c', n_clusters => 4);");
  run_ok(
    "CREATE TABLE kmc_asg AS SELECT * FROM sirius_kmeans_assign('kmc_corpus','vec','kmc_c', "
    "n_probes => 3);");

  CHECK(scalar_i64(*con, "SELECT count(*) FROM kmc_asg;") == 1200);
  CHECK(scalar_i64(*con, "SELECT count(DISTINCT row_id) FROM kmc_asg;") == 400);
  // A row never takes the same cluster twice.
  CHECK(scalar_i64(*con,
                   "SELECT count(*) FROM (SELECT row_id, cluster_id FROM kmc_asg "
                   "GROUP BY row_id, cluster_id HAVING count(*) > 1);") == 0);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_assign caps probes at the cluster count",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kmd_corpus");
  run_ok("SELECT * FROM sirius_kmeans_fit('kmd_corpus','vec', name => 'kmd_c', n_clusters => 2);");
  run_ok(
    "CREATE TABLE kmd_asg AS SELECT * FROM sirius_kmeans_assign('kmd_corpus','vec','kmd_c', "
    "n_probes => 10);");

  CHECK(scalar_i64(*con, "SELECT count(*) FROM kmd_asg;") == 800);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_assign radius mode keeps every row and varies the edge count",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kme_corpus");
  run_ok("SELECT * FROM sirius_kmeans_fit('kme_corpus','vec', name => 'kme_c', n_clusters => 4);");
  run_ok(
    "CREATE TABLE kme_asg AS SELECT * FROM sirius_kmeans_assign('kme_corpus','vec','kme_c', "
    "radius_factor => 0.05, max_probes => 4);");

  // Every row keeps its nearest centroid, so no row can drop out...
  CHECK(scalar_i64(*con, "SELECT count(DISTINCT row_id) FROM kme_asg;") == 400);
  // ...and the two groups are far enough apart that a 5% radius admits nothing across them,
  // which is what makes this fewer edges than a fixed n_probes => 4 would produce.
  CHECK(scalar_i64(*con, "SELECT count(*) FROM kme_asg;") < 1600);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_assign row ids line up with the table's rowid",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kmf_corpus");
  run_ok("SELECT * FROM sirius_kmeans_fit('kmf_corpus','vec', name => 'kmf_c', n_clusters => 2);");
  run_ok(
    "CREATE TABLE kmf_asg AS SELECT * FROM sirius_kmeans_assign('kmf_corpus','vec','kmf_c', "
    "n_probes => 1);");

  // The whole cluster-ordering flow rests on the assignment's row_id addressing the same row
  // the table's rowid does; the ids were built to make that checkable.
  con->Query("SET gpu_execution = false;");
  auto const mismatches = scalar_i64(*con,
                                     "SELECT count(*) FROM kmf_corpus c JOIN kmf_asg a ON c.rowid "
                                     "= a.row_id WHERE c.id <> a.row_id;");
  con->Query("SET gpu_execution = true;");
  CHECK(mismatches == 0);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans functions reject bad arguments",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kmg_corpus");

  expect_error(*con,
               "SELECT * FROM sirius_kmeans_fit('kmg_corpus','id', name => 'x');",
               "must be a FLOAT[N] array column");
  expect_error(*con, "SELECT * FROM sirius_kmeans_fit('kmg_corpus','vec');", "'name'");
  expect_error(*con,
               "SELECT * FROM sirius_kmeans_fit('kmg_corpus','vec', name => 'x', n_iters => 0);",
               "n_iters must be >= 1");
  expect_error(*con,
               "SELECT * FROM sirius_kmeans_assign('kmg_corpus','vec','no_such_clustering');",
               "no clustering named");
  expect_error(*con,
               "SELECT * FROM sirius_kmeans_assign('kmg_corpus','vec','x', n_probes => 0);",
               "n_probes must be >= 1");
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_assign rejects a clustering trained on a different width",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kmh_corpus");
  run_ok("CREATE TABLE kmh_wide (id INTEGER, vec FLOAT[4]);");
  run_ok("INSERT INTO kmh_wide SELECT i, [i::float, 1, 2, 3] FROM range(100) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'kmh_wide', tier => 'gpu', format => 'duckdb');");

  run_ok("SELECT * FROM sirius_kmeans_fit('kmh_corpus','vec', name => 'kmh_c', n_clusters => 2);");
  expect_error(
    *con, "SELECT * FROM sirius_kmeans_assign('kmh_wide','vec','kmh_c');", "is over FLOAT[3]");
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_kmeans_assign matches a CPU-computed nearest centroid",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  create_two_group_table(*this, "kmo_corpus");
  run_ok("SELECT * FROM sirius_kmeans_fit('kmo_corpus','vec', name => 'kmo_c', n_clusters => 4);");
  run_ok("CREATE TABLE kmo_cent AS SELECT * FROM sirius_kmeans_centroids('kmo_c');");
  run_ok(
    "CREATE TABLE kmo_asg AS SELECT * FROM sirius_kmeans_assign('kmo_corpus','vec','kmo_c', "
    "n_probes => 1);");

  // The oracle is DuckDB on the CPU: pivot the centroids back to one row each, compute every
  // (row, centroid) distance in SQL, and keep each row's argmin. Nothing here shares code with
  // the GPU path, so agreement is evidence the assignment is right rather than self-consistent.
  con->Query("SET gpu_execution = false;");
  auto const disagreements =
    scalar_i64(*con,
               "WITH cent AS ("
               "  SELECT cluster_id,"
               "         max(CASE WHEN dim_index = 0 THEN value END) AS c0,"
               "         max(CASE WHEN dim_index = 1 THEN value END) AS c1,"
               "         max(CASE WHEN dim_index = 2 THEN value END) AS c2"
               "  FROM kmo_cent GROUP BY cluster_id),"
               "ranked AS ("
               "  SELECT t.rowid AS row_id, k.cluster_id,"
               "         row_number() OVER (PARTITION BY t.rowid ORDER BY"
               "           (t.vec[1]-k.c0)*(t.vec[1]-k.c0) + (t.vec[2]-k.c1)*(t.vec[2]-k.c1)"
               "         + (t.vec[3]-k.c2)*(t.vec[3]-k.c2), k.cluster_id) AS rn"
               "  FROM kmo_corpus t CROSS JOIN cent k),"
               "oracle AS (SELECT row_id, cluster_id FROM ranked WHERE rn = 1)"
               "SELECT count(*) FROM oracle o JOIN kmo_asg a USING (row_id)"
               "  WHERE o.cluster_id <> a.cluster_id;");
  con->Query("SET gpu_execution = true;");

  CHECK(disagreements == 0);
}

// -----------------------------------------------------------------------------
// The approximate join. Its first gate is not recall but exactness: probing every
// cluster skips nothing, so the answer must match the exhaustive join it is built on.
// -----------------------------------------------------------------------------

namespace {

// A corpus stored in cluster order, plus a probe table, plus a clustering over both.
//
// @p scan_batch_bytes, when non-zero, lowers `scan_task_batch_size` so the corpus pins as more
// than one chunk. That knob -- not the row count -- is what decides chunking: pinned chunks are
// coalesced to a byte budget that defaults to 512 MB, so a corpus of any plausible test size is
// a single chunk. Measured: 300,000 FLOAT[3] rows is 3.6 MB and one chunk at the default, and
// three chunks at 256 KB.
void create_clustered_join(KMeansFixture& fixture,
                           duckdb::Connection& con,
                           const std::string& prefix,
                           int n_clusters,
                           int corpus_rows                = 4000,
                           std::uint64_t scan_batch_bytes = 0)
{
  auto const corpus = prefix + "_corpus";
  auto const probe  = prefix + "_probe";
  auto const clust  = prefix + "_c";

  if (scan_batch_bytes != 0) {
    fixture.run_ok("SET scan_task_batch_size = " + std::to_string(scan_batch_bytes) + ";");
  }

  fixture.run_ok("CREATE TABLE " + prefix + "_raw (id INTEGER, vec FLOAT[3]);");
  fixture.run_ok("INSERT INTO " + prefix +
                 "_raw SELECT i, "
                 "[(i % 97)::float, ((i * 7) % 89)::float, ((i * 13) % 83)::float] "
                 "FROM range(" +
                 std::to_string(corpus_rows) + ") t(i);");
  fixture.run_ok("CREATE TABLE " + probe + " (id INTEGER, vec FLOAT[3]);");
  fixture.run_ok("INSERT INTO " + probe +
                 " SELECT i, "
                 "[((i * 3) % 97)::float, ((i * 11) % 89)::float, ((i * 5) % 83)::float] "
                 "FROM range(200) t(i);");
  fixture.run_ok("CHECKPOINT;");

  // Cluster the raw table, then materialize a copy ordered by cluster. The order is not an
  // optimization: the join reads each chunk's cluster runs, and a chunk whose labels are not
  // non-decreasing is refused rather than silently answered from a partial range.
  fixture.run_ok("SELECT * FROM pin_table(name => '" + prefix +
                 "_raw', tier => 'gpu', format => 'duckdb');");
  fixture.run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_raw','vec', name => '" + clust +
                 "', n_clusters => " + std::to_string(n_clusters) + ");");
  fixture.run_ok("CREATE TABLE " + prefix + "_asg AS SELECT * FROM sirius_kmeans_assign('" +
                 prefix + "_raw','vec','" + clust + "', n_probes => 1);");
  fixture.run_ok("CREATE TABLE " + corpus + " AS SELECT r.id, r.vec, a.cluster_id FROM " + prefix +
                 "_raw r JOIN " + prefix + "_asg a ON r.rowid = a.row_id ORDER BY a.cluster_id;");
  fixture.run_ok("CHECKPOINT;");
  fixture.run_ok("SELECT * FROM pin_table(name => '" + corpus +
                 "', tier => 'gpu', format => 'duckdb');");
  fixture.run_ok("SELECT * FROM pin_table(name => '" + probe +
                 "', tier => 'gpu', format => 'duckdb');");
}

}  // namespace

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join approx probing every cluster equals the exhaustive join",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  constexpr int n_clusters = 8;
  create_clustered_join(*this, *con, "apx", n_clusters);

  // Compared on DISTANCES, not neighbour ids. Equidistant corpus rows are interchangeable
  // answers, and the two paths visit clusters in different orders, so they break those ties
  // differently -- an id comparison reports that as a failure and undercuts by exactly the tie
  // multiplicity. The distance multiset is what "same answer" actually means here.
  auto const exhaustive =
    distance_multiset(*con,
                      "SELECT left_id, distance FROM sirius_knn_join("
                      "'apx_probe','vec','apx_corpus','vec', "
                      "search_mode => 'exact-gemm', metric => 'l2', k => 5);");

  // n_probes == n_clusters wants every cluster, so nothing is skipped and the approximate path
  // must reproduce the exhaustive answer. This is what catches a mistake in the neighbour-id
  // base, which pruning would otherwise hide as a plausible-looking wrong answer.
  auto const before    = sirius::test::get_vector_join_prune_stats(*con);
  auto const probe_all = distance_multiset(*con,
                                           "SELECT left_id, distance FROM sirius_knn_join("
                                           "'apx_probe','vec','apx_corpus','vec', "
                                           "search_mode => 'approx', metric => 'l2', k => 5, "
                                           "clustering => 'apx_c', cluster_column => 'cluster_id', "
                                           "n_probes => " +
                                             std::to_string(n_clusters) + ");");

  REQUIRE(probe_all == exhaustive);

  // The other half of the gate. Reproducing the exhaustive answer is only evidence of a correct
  // neighbour-id base if this run really did visit every cluster -- and it is the same counter
  // the pruning test asserts is small, so asserting it is maximal here is what stops that test
  // passing on a counter that is simply always zero.
  auto const after            = sirius::test::get_vector_join_prune_stats(*con);
  auto const scored           = after.pairs_scored - before.pairs_scored;
  auto const exhaustive_pairs = after.pairs_exhaustive - before.pairs_exhaustive;
  CHECK(exhaustive_pairs > 0);
  CHECK(scored == exhaustive_pairs);
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join approx returns fewer, still-valid neighbours when pruning",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  create_clustered_join(*this, *con, "apy", 8);

  // One cluster per probe row prunes hard. Recall is expected to drop -- that is the trade --
  // but every pair returned must still be a real corpus row, and every probe row must be
  // answered, which is what separates "approximate" from "broken".
  auto const before = sirius::test::get_vector_join_prune_stats(*con);
  auto const pruned = ok_rows(*con,
                              "SELECT left_id, right_id FROM sirius_knn_join("
                              "'apy_probe','vec','apy_corpus','vec', "
                              "search_mode => 'approx', metric => 'l2', k => 5, "
                              "clustering => 'apy_c', cluster_column => 'cluster_id', "
                              "n_probes => 1);");
  CHECK(pruned.size() == 200 * 5);

  // What "approximate" has to mean. Every assertion below this one holds just as well for a run
  // that scored the whole corpus and called itself pruned -- which is exactly what the
  // chunk-granularity version did while passing this test. One cluster of eight is ~12.5% of the
  // corpus; the bound is loose because k-means does not make clusters equal.
  auto const after      = sirius::test::get_vector_join_prune_stats(*con);
  auto const scored     = after.pairs_scored - before.pairs_scored;
  auto const exhaustive = after.pairs_exhaustive - before.pairs_exhaustive;
  CHECK(exhaustive > 0);
  CHECK(scored * 4 < exhaustive);

  // Counted here rather than in SQL: an aggregate directly over the join falls back to the CPU,
  // which cannot execute the rewrite target at all.
  std::set<std::string> answered;
  std::set<std::string> neighbours;
  for (auto const& row : pruned) {
    answered.insert(row.at(0));
    neighbours.insert(row.at(1));
  }
  // Every probe row is answered...
  CHECK(answered.size() == 200);

  // ...and every neighbour is a real corpus row, which is what a mis-based neighbour id would
  // break: pruning changes which rows come back, never whether they exist.
  auto const corpus_ids = ok_rows(*con, "SELECT id FROM apy_corpus;");
  std::set<std::string> valid;
  for (auto const& row : corpus_ids) {
    valid.insert(row.at(0));
  }
  for (auto const& n : neighbours) {
    CHECK(valid.count(n) == 1);
  }
}

// -----------------------------------------------------------------------------
// The same two gates against a corpus of more than one pinned chunk.
//
// Every clustered test above uses a corpus small enough to arrive as one chunk, and
// that is the one shape in which the clustered path cannot be wrong about chunks: it
// staged chunk 0 and treated a cluster's row range as an offset into it, which is
// correct for one chunk and a read past the end of it for two.
//
// Getting a second chunk takes the batch-size knob, not more rows. Pinned chunks are
// coalesced to `scan_task_batch_size`, which defaults to 512 MB -- so SIFT1M, at
// exactly 512 MB, is itself a single chunk, and no corpus a test can afford to build
// would ever have split on row count alone. That is why this was never covered.
// -----------------------------------------------------------------------------
TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join approx spans more than one corpus chunk",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  constexpr int n_clusters           = 8;
  constexpr int corpus_rows          = 300000;
  constexpr std::uint64_t scan_batch = 256 * 1024;  // measured: 3 chunks, 10 cluster runs
  create_clustered_join(*this, *con, "apm", n_clusters, corpus_rows, scan_batch);

  auto const exhaustive =
    distance_multiset(*con,
                      "SELECT left_id, distance FROM sirius_knn_join("
                      "'apm_probe','vec','apm_corpus','vec', "
                      "search_mode => 'exact-gemm', metric => 'l2', k => 5);");

  auto const before    = sirius::test::get_vector_join_prune_stats(*con);
  auto const probe_all = distance_multiset(*con,
                                           "SELECT left_id, distance FROM sirius_knn_join("
                                           "'apm_probe','vec','apm_corpus','vec', "
                                           "search_mode => 'approx', metric => 'l2', k => 5, "
                                           "clustering => 'apm_c', cluster_column => 'cluster_id', "
                                           "n_probes => " +
                                             std::to_string(n_clusters) + ");");

  REQUIRE(probe_all == exhaustive);

  // The premise of this test, asserted rather than assumed -- and it has already earned its
  // keep: the first version of this test set the row count and no batch size, so the corpus
  // arrived as one chunk and the test covered nothing. Only this assertion said so. The counter
  // accumulates one corpus-chunk count per probe batch, and 200 probe rows are a single batch,
  // so the delta is the corpus's chunk count.
  auto const after = sirius::test::get_vector_join_prune_stats(*con);
  CHECK(after.chunks_available - before.chunks_available > 1);

  // Pruning across chunks is where a neighbour id is most easily mis-based: an id is local to
  // the slice it came from, and turning it back into a corpus row now takes the chunk's base
  // as well as the slice's own start. A wrong base still returns k plausible ids per probe
  // row, so what catches it is that every id must name a real corpus row.
  auto const pruned = ok_rows(*con,
                              "SELECT left_id, right_id FROM sirius_knn_join("
                              "'apm_probe','vec','apm_corpus','vec', "
                              "search_mode => 'approx', metric => 'l2', k => 5, "
                              "clustering => 'apm_c', cluster_column => 'cluster_id', "
                              "n_probes => 1);");
  CHECK(pruned.size() == 200 * 5);

  std::set<std::string> answered;
  std::set<std::string> neighbours;
  for (auto const& row : pruned) {
    answered.insert(row.at(0));
    neighbours.insert(row.at(1));
  }
  CHECK(answered.size() == 200);

  auto const corpus_ids = ok_rows(*con, "SELECT id FROM apm_corpus;");
  std::set<std::string> valid;
  for (auto const& row : corpus_ids) {
    valid.insert(row.at(0));
  }
  for (auto const& n : neighbours) {
    CHECK(valid.count(n) == 1);
  }
}

// -----------------------------------------------------------------------------
// A corpus that is not stored in cluster order is refused, not answered.
//
// The join reads each chunk's labels as runs of one cluster. An unordered corpus is all runs
// of a few rows, which the search would visit a few rows at a time; a corpus whose chunks hold
// a few sorted spans back to back (what a build phase's coalescing produces) is answered.
//
// The refusal is thrown at execution, not at bind, because it needs the corpus labels
// on the device. If DuckDB turns that into a CPU fallback the query still fails, but
// with the GPU-only-TVF message instead of this one -- in which case it is the needle
// that is wrong here, not the refusal.
// -----------------------------------------------------------------------------
TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join approx refuses a corpus not in cluster order",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  create_clustered_join(*this, *con, "apu", 8);

  // Same rows, same clustering, only the storage order differs.
  run_ok("CREATE TABLE apu_shuffled AS SELECT * FROM apu_corpus ORDER BY id;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'apu_shuffled', tier => 'gpu', format => 'duckdb');");

  expect_error(*con,
               "SELECT left_id, distance FROM sirius_knn_join("
               "'apu_probe','vec','apu_shuffled','vec', "
               "search_mode => 'approx', metric => 'l2', k => 5, "
               "clustering => 'apu_c', cluster_column => 'cluster_id', n_probes => 2);",
               "not stored in cluster order");
}

// -----------------------------------------------------------------------------
// The approximate join no longer needs the corpus pinned.
//
// Clustering used to refuse build_source => 'scan' outright, so an approximate join
// meant materializing a cluster-ordered copy AND pinning it -- and a pin of a column
// subset makes that table's other columns unusable in the same query. The cluster ids
// now ride along as a column of the corpus scan, in the same batches the fold
// searches, which is the only way they can mean the same row order the neighbour ids
// are resolved against.
//
// Verified against the pin path rather than against a recomputed oracle: the two must
// answer identically, which is what isolates "where the bytes came from" from "what
// the search did". Compared on distances because the build side's batch order is a
// race -- any order is correct as long as every stage uses the same one, but two
// orders break ties between equidistant rows differently.
// -----------------------------------------------------------------------------
TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join approx takes the corpus from a child scan",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  create_clustered_join(*this, *con, "apb", 8);

  auto const pinned = distance_multiset(*con,
                                        "SELECT left_id, distance FROM sirius_knn_join("
                                        "'apb_probe','vec','apb_corpus','vec', "
                                        "search_mode => 'approx', metric => 'l2', k => 5, "
                                        "clustering => 'apb_c', cluster_column => 'cluster_id', "
                                        "n_probes => 2, right_output_columns => ['id']);");

  auto const before  = sirius::test::get_vector_join_prune_stats(*con);
  auto const scanned = distance_multiset(*con,
                                         "SELECT left_id, distance FROM sirius_knn_join("
                                         "'apb_probe','vec','apb_corpus','vec', "
                                         "search_mode => 'approx', metric => 'l2', k => 5, "
                                         "clustering => 'apb_c', cluster_column => 'cluster_id', "
                                         "n_probes => 2, right_output_columns => ['id'], "
                                         "build_source => 'scan');");
  auto const after   = sirius::test::get_vector_join_prune_stats(*con);

  REQUIRE(scanned == pinned);

  // Agreeing with the pin path is not enough on its own: an unpruned build-phase run would
  // agree too, and more of the time. Two clusters of eight is ~25% of the corpus.
  auto const scored     = after.pairs_scored - before.pairs_scored;
  auto const exhaustive = after.pairs_exhaustive - before.pairs_exhaustive;
  CHECK(exhaustive > 0);
  CHECK(scored * 2 < exhaustive);

  // The point of the change. Nothing above proves the pin was unused -- it was still there.
  run_ok("SELECT * FROM unpin_table('apb_corpus');");
  auto const unpinned = distance_multiset(*con,
                                          "SELECT left_id, distance FROM sirius_knn_join("
                                          "'apb_probe','vec','apb_corpus','vec', "
                                          "search_mode => 'approx', metric => 'l2', k => 5, "
                                          "clustering => 'apb_c', cluster_column => 'cluster_id', "
                                          "n_probes => 2, right_output_columns => ['id'], "
                                          "build_source => 'scan');");
  REQUIRE(unpinned == pinned);

  // The cluster ids are a column of that scan, so a cluster_column the catalog does not have
  // has to be caught at bind: the plan generator would throw instead, and a throw there reads
  // as "this query cannot run on the GPU" and is reported as something unrelated.
  expect_error(*con,
               "SELECT * FROM sirius_knn_join('apb_probe','vec','apb_corpus','vec', "
               "search_mode => 'approx', metric => 'l2', k => 5, clustering => 'apb_c', "
               "cluster_column => 'not_a_column', build_source => 'scan');",
               "not found in table");
}

TEST_CASE_METHOD(KMeansFixture,
                 "a corpus whose chunks hold sorted spans back to back answers as a sorted one",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  // A build phase's batches are ordered spans of an ORDER BY, and the stage that coalesces them
  // into chunks joins spans in the order they finish -- so a chunk can be two sorted runs, each
  // cluster appearing twice. Every run of a wanted cluster is searched, so the answer is the
  // one a fully sorted corpus gives.
  create_clustered_join(*this, *con, "aps", 8);
  run_ok("CREATE TABLE aps_halves AS SELECT * FROM aps_corpus ORDER BY id % 2, cluster_id;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'aps_halves', tier => 'gpu', format => 'duckdb');");
  auto const join = [&](std::string const& corpus) {
    return distance_multiset(*con,
                             "SELECT left_id, distance FROM sirius_knn_join('aps_probe','vec','" +
                               corpus +
                               "','vec', search_mode => 'approx', metric => 'l2', k => 5, "
                               "clustering => 'aps_c', cluster_column => 'cluster_id', n_probes "
                               "=> 2);");
  };
  REQUIRE(join("aps_halves") == join("aps_corpus"));
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join rejects approx without a usable clustering",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  create_two_group_table(*this, "apz_corpus");

  expect_error(*con,
               "SELECT * FROM sirius_knn_join('apz_corpus','vec','apz_corpus','vec', "
               "search_mode => 'approx', k => 2);",
               "needs clustering =>");
  expect_error(*con,
               "SELECT * FROM sirius_knn_join('apz_corpus','vec','apz_corpus','vec', "
               "search_mode => 'approx', k => 2, clustering => 'nope');",
               "requires cluster_column =>");
  expect_error(*con,
               "SELECT * FROM sirius_knn_join('apz_corpus','vec','apz_corpus','vec', "
               "k => 2, clustering => 'nope', cluster_column => 'c');",
               "only applies under search_mode");
  expect_error(*con,
               "SELECT * FROM sirius_knn_join('apz_corpus','vec','apz_corpus','vec', "
               "search_mode => 'approx', k => 2, clustering => 'nope', "
               "cluster_column => 'cluster_id');",
               "no clustering named");
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join approx routes each probe row by its own nearest centroids",
                 "[integration][gpu_execution][array][vss][kmeans][approx]")
{
  // Three groups: A near the origin, C near x=10, B spread over y=26..34. A probe at (0,14,0)
  // is nearer A's centroid (~14) than B's (~16), yet its nearest corpus row is in B (12 against
  // ~13.4). Routing the probe through its home cluster's nearest centroids visits A and C --
  // C's centroid is 10 from A's, B's is 30 -- and misses; routing the row by its own two nearest
  // centroids visits A and B and finds it. The groups carry spread in every axis because a
  // near-degenerate group let balanced k-means split A and C by parity instead of by position.
  run_ok("CREATE TABLE rt_raw (id INTEGER, vec FLOAT[3]);");
  run_ok(
    "INSERT INTO rt_raw SELECT i, [((i % 17) * 0.05)::float, ((i % 13) * 0.05)::float, "
    "((i % 7) * 0.05)::float] FROM range(300) t(i);");
  run_ok(
    "INSERT INTO rt_raw SELECT 300 + i, [(10 + (i % 17) * 0.05)::float, "
    "((i % 13) * 0.05)::float, ((i % 7) * 0.05)::float] FROM range(300) t(i);");
  run_ok(
    "INSERT INTO rt_raw SELECT 600 + i, [((i % 17) * 0.05)::float, (26 + (i % 9))::float, "
    "((i % 7) * 0.05)::float] FROM range(300) t(i);");
  run_ok("CREATE TABLE rt_probe (id INTEGER, vec FLOAT[3]);");
  run_ok(
    "INSERT INTO rt_probe SELECT i, [(i * 0.01)::float, 14::float, 0::float] "
    "FROM range(10) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'rt_raw', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('rt_raw','vec', name => 'rt_c', n_clusters => 3);");
  run_ok(
    "CREATE TABLE rt_asg AS SELECT * FROM sirius_kmeans_assign('rt_raw','vec','rt_c', "
    "n_probes => 1);");
  run_ok(
    "CREATE TABLE rt_corpus AS SELECT r.id, r.vec, a.cluster_id FROM rt_raw r "
    "JOIN rt_asg a ON r.rowid = a.row_id ORDER BY a.cluster_id;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'rt_corpus', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM pin_table(name => 'rt_probe', tier => 'gpu', format => 'duckdb');");

  // The oracle is per-row routing itself, computed on the CPU: each probe's nearest corpus row
  // among the clusters that sirius_kmeans_assign ranks as ITS OWN n nearest. That is what the
  // operator claims to do, and unlike the exact answer it holds for whatever clustering k-means
  // happened to converge to.
  auto const oracle = [&](int n_probes) {
    return distance_multiset(*con,
                             "SELECT q.id, min(array_distance(q.vec, c.vec)) FROM rt_probe q "
                             "JOIN sirius_kmeans_assign('rt_probe','vec','rt_c', n_probes => " +
                               std::to_string(n_probes) +
                               ") a ON a.row_id = q.rowid "
                               "JOIN rt_corpus c ON c.cluster_id = a.cluster_id GROUP BY q.id;");
  };
  auto const approx = [&](int n_probes) {
    return distance_multiset(*con,
                             "SELECT left_id, distance FROM sirius_knn_join("
                             "'rt_probe','vec','rt_corpus','vec', "
                             "search_mode => 'approx', metric => 'l2', k => 1, "
                             "clustering => 'rt_c', cluster_column => 'cluster_id', "
                             "n_probes => " +
                               std::to_string(n_probes) + ");");
  };
  REQUIRE(approx(1) == oracle(1));

  auto const before = sirius::test::get_vector_join_prune_stats(*con);
  auto const routed = approx(2);
  auto const after  = sirius::test::get_vector_join_prune_stats(*con);
  REQUIRE(routed == oracle(2));

  // The geometric claim on top: two probes are enough to reach the exact answer, and the home
  // cluster alone is not -- so the second probe is what found it.
  auto const exact = distance_multiset(*con,
                                       "SELECT left_id, distance FROM sirius_knn_join("
                                       "'rt_probe','vec','rt_corpus','vec', "
                                       "search_mode => 'exact-gemm', metric => 'l2', k => 1);");
  CHECK(routed == exact);
  CHECK(approx(1) != exact);

  // ...and it got there by visiting two of the three clusters, not all of them.
  auto const scored = after.pairs_scored - before.pairs_scored;
  auto const total  = after.pairs_exhaustive - before.pairs_exhaustive;
  CHECK(total > 0);
  CHECK(scored * 3 < total * 2 + total / 10);
}

// ---------------------------------------------------------------------------------------------
// The three planner gaps that blocked composing the join with the rest of a SQL plan.
// ---------------------------------------------------------------------------------------------

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join under CREATE TABLE AS, INSERT and COPY runs on the GPU",
                 "[integration][gpu_execution][array][vss][kmeans][approx][boundary]")
{
  create_clustered_join(*this, *con, "snk", 8);
  auto const q = std::string(
    "SELECT left_id, right_id, distance FROM sirius_knn_join('snk_probe','vec','snk_corpus','vec', "
    "search_mode => 'exact-gemm', metric => 'l2', k => 5)");
  auto const direct = ok_rows(*con, q + ";");
  REQUIRE(direct.size() == 200 * 5);

  // CREATE TABLE AS: DuckDB's sink stays, the GPU join feeds it.
  run_ok("CREATE TABLE snk_ctas AS " + q + ";");
  auto const via_ctas = ok_rows(*con, "SELECT left_id, right_id, distance FROM snk_ctas;");
  REQUIRE(via_ctas == direct);

  // INSERT ... SELECT into an existing table.
  run_ok("CREATE TABLE snk_ins (left_id INTEGER, right_id INTEGER, distance FLOAT);");
  run_ok("INSERT INTO snk_ins " + q + ";");
  auto const via_insert = ok_rows(*con, "SELECT left_id, right_id, distance FROM snk_ins;");
  REQUIRE(via_insert == direct);

  // COPY ... TO a file and read it back.
  run_ok("COPY (" + q + ") TO '/var/tmp/vj_test_snk_copy.csv' (FORMAT csv, HEADER);");
  auto const via_copy = ok_rows(
    *con, "SELECT left_id, right_id, distance FROM read_csv('/var/tmp/vj_test_snk_copy.csv');");
  REQUIRE(via_copy.size() == direct.size());
}

TEST_CASE_METHOD(KMeansFixture,
                 "named math functions over the join's output stay on the GPU",
                 "[integration][gpu_execution][array][vss][kmeans][approx][boundary]")
{
  create_clustered_join(*this, *con, "mth", 8);
  // A named function used to be refused by the plan generator, which re-ran the whole query on
  // the CPU where the join has no implementation. The CPU reference is DuckDB computing the
  // same functions over the join's stored output.
  run_ok(
    "CREATE TABLE mth_out AS SELECT left_id, right_id, distance FROM sirius_knn_join("
    "'mth_probe','vec','mth_corpus','vec', search_mode => 'exact-gemm', metric => 'l2', "
    "k => 3);");
  auto const gpu =
    ok_rows(*con,
            "SELECT left_id, right_id, round(distance, 2), round(sqrt(distance), 3), "
            "abs(distance - 10.0), floor(distance), ceil(distance) "
            "FROM sirius_knn_join('mth_probe','vec','mth_corpus','vec', "
            "search_mode => 'exact-gemm', metric => 'l2', k => 3);");
  auto const cpu =
    ok_rows(*con,
            "SELECT left_id, right_id, round(distance, 2), round(sqrt(distance), 3), "
            "abs(distance - 10.0), floor(distance), ceil(distance) FROM mth_out;");
  REQUIRE(gpu.size() == cpu.size());
  // Values compare after rounding to 3 decimals: cuDF rounds half to even and DuckDB half away
  // from zero, and the two float paths differ in the last ulp.
  auto norm = [](std::vector<std::vector<std::string>> rows) {
    for (auto& r : rows) {
      for (std::size_t i = 2; i < r.size(); ++i) {
        r[i] = std::to_string(std::llround(std::stod(r[i]) * 100.0));
      }
    }
    std::sort(rows.begin(), rows.end());
    return rows;
  };
  REQUIRE(norm(gpu) == norm(cpu));
}

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join takes the corpus from a VIEW through build_source => 'scan'",
                 "[integration][gpu_execution][array][vss][kmeans][approx][boundary]")
{
  create_clustered_join(*this, *con, "vw", 8);
  // A filtered corpus as a view: no CTAS, no pin. The reference is the same filter applied to
  // the pinned join's output, which is the answer a corpus-side subquery must reproduce.
  run_ok("CREATE VIEW vw_even AS SELECT id, vec, cluster_id FROM vw_corpus WHERE id % 2 = 0;");
  // The reference: the pinned join's full answer at a depth large enough that every probe's
  // three nearest even rows are inside it, written to a table (the GPU-under-sink splice) and
  // then filtered on the CPU with a window, which the GPU plan does not support.
  run_ok(
    "CREATE TABLE vw_full AS SELECT left_id, right_id, distance FROM sirius_knn_join("
    "'vw_probe','vec','vw_corpus','vec', search_mode => 'exact-gemm', metric => 'l2', "
    "k => 40, right_output_columns => ['id']);");
  auto const reference = distance_multiset(*con,
                                           "SELECT left_id, distance FROM vw_full "
                                           "WHERE right_id % 2 = 0 "
                                           "QUALIFY row_number() OVER (PARTITION BY left_id "
                                           "ORDER BY distance) <= 3;");
  auto const via_view  = distance_multiset(*con,
                                          "SELECT left_id, distance FROM sirius_knn_join("
                                           "'vw_probe','vec','vw_even','vec', "
                                           "search_mode => 'exact-gemm', metric => 'l2', k => 3, "
                                           "right_output_columns => ['id'], "
                                           "build_source => 'scan');");
  REQUIRE(via_view.size() == 200 * 3);
  REQUIRE(via_view == reference);

  // A view corpus on the approximate path, cluster column carried through the view.
  auto const via_view_approx =
    distance_multiset(*con,
                      "SELECT left_id, distance FROM sirius_knn_join("
                      "'vw_probe','vec','vw_even','vec', "
                      "search_mode => 'approx', metric => 'l2', k => 3, "
                      "clustering => 'vw_c', cluster_column => 'cluster_id', "
                      "n_probes => 8, build_source => 'scan');");
  REQUIRE(via_view_approx == via_view);

  // Without build_source => 'scan' a view is refused with a message that says what to pass.
  expect_error(*con,
               "SELECT * FROM sirius_knn_join('vw_probe','vec','vw_even','vec', "
               "search_mode => 'exact-gemm', metric => 'l2', k => 3);",
               "build_source => 'scan'");
}

// -----------------------------------------------------------------------------
// Cluster lists: sirius_kmeans_build_lists writes the pinned corpus in cluster order, and the
// join reads that copy when it is given a clustering without a cluster column.
//
// FLOAT[256] so that one host block holds only 1024 rows: 70,000 rows then span 69 blocks and
// two staged chunks on the HOST tier, and most lists cross a block boundary -- the shapes the
// copy-by-run scatter and the block-wise staging can get wrong. Probing every cluster must give
// back exactly what the exhaustive join gives, which is what makes this an oracle rather than a
// recall check: any row misplaced, duplicated or dropped by the lists changes some row's top-k.
// -----------------------------------------------------------------------------
namespace {

void create_lists_tables(KMeansFixture& fixture,
                         const std::string& prefix,
                         const std::string& tier,
                         bool bytes = false)
{
  // Hashed rather than modular so no two rows repeat: duplicate rows make every top-k a set of
  // exact ties, and the comparison below would then only be testing tie-breaking. With `bytes`
  // every component is an integer in [0, 255], which is what lets the lists store UINT8.
  auto const gen = [bytes](const std::string& seed) {
    return bytes ? "list_transform(range(256), lambda d: (hash(i * 1000 + d + " + seed +
                     ") % 256)::FLOAT)::FLOAT[256]"
                 : "list_transform(range(256), lambda d: ((hash(i * 1000 + d + " + seed +
                     ") % 1000)::FLOAT / 1000.0))::FLOAT[256]";
  };
  fixture.run_ok("CREATE TABLE " + prefix + "_corpus AS SELECT i::INTEGER AS id, " + gen("0") +
                 " AS vec FROM range(70000) t(i);");
  fixture.run_ok("CREATE TABLE " + prefix + "_probe AS SELECT i::INTEGER AS id, " +
                 gen("100000000") + " AS vec FROM range(50) t(i);");
  fixture.run_ok("CHECKPOINT;");
  fixture.run_ok("SELECT * FROM pin_table(name => '" + prefix + "_corpus', tier => '" + tier +
                 "', format => 'duckdb');");
  fixture.run_ok("SELECT * FROM pin_table(name => '" + prefix +
                 "_probe', tier => 'gpu', format => 'duckdb');");
}

}  // namespace

TEST_CASE_METHOD(KMeansFixture,
                 "sirius_knn_join over cluster lists probing every cluster equals the exact join",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // FP32 lists on each tier, and byte-valued data, which the lists store as UINT8 on the device
  // whatever tier the pin is on and widen back when a chunk is staged.
  auto const tier   = GENERATE(std::string("gpu"), std::string("host"));
  auto const bytes  = GENERATE(false, true);
  auto const prefix = std::string("kml_") + tier + (bytes ? "_u8" : "_f32");
  create_lists_tables(*this, prefix, tier, bytes);

  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  // FP32 lists are asked for: left to choose, the build would make FLOAT16 ones.
  auto built = query_ok(
    *con,
    "SELECT n_rows, n_clusters, tier, encoding FROM sirius_kmeans_build_lists('" + prefix +
      "_corpus','vec','" + prefix + "_c'" + (bytes ? "" : ", storage => 'float32'") + ");");
  CHECK(built->GetValue(0, 0).GetValue<std::int64_t>() == 70000);
  CHECK(built->GetValue(1, 0).GetValue<std::int64_t>() == 16);
  CHECK(built->GetValue(2, 0).ToString() == (bytes ? std::string("gpu") : tier));
  CHECK(built->GetValue(3, 0).ToString() == (bytes ? "uint8" : "float32"));

  auto const join = [&](const std::string& extra) {
    return "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
           "_corpus','vec', metric => 'l2', k => 5, " + extra + ");";
  };
  auto const exact = distance_multiset(*con, join("search_mode => 'exact-gemm'"));
  auto const lists = distance_multiset(
    *con, join("search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 16"));
  REQUIRE(exact.size() == 50 * 5);
  REQUIRE(lists.size() == exact.size());
  // Per probe row, the same k distances. Compared within 2e-3 rather than exactly: the two
  // searches tile the GEMM differently, so their float sums round differently.
  for (std::size_t i = 0; i < exact.size(); ++i) {
    CHECK(lists[i].first == exact[i].first);
    CHECK(std::llabs(lists[i].second - exact[i].second) <= 2);
  }

  // And the ids are pin rows: every neighbour is a corpus id at its reported distance.
  auto const rows    = ok_rows(*con,
                            "SELECT left_id, right_id FROM sirius_knn_join('" + prefix +
                              "_probe','vec','" + prefix +
                              "_corpus','vec', metric => 'l2', k => 5, search_mode => 'approx', "
                                 "clustering => '" +
                              prefix + "_c', n_probes => 16);");
  auto const ex_rows = ok_rows(*con,
                               "SELECT left_id, right_id FROM sirius_knn_join('" + prefix +
                                 "_probe','vec','" + prefix +
                                 "_corpus','vec', metric => 'l2', k => 5, "
                                 "search_mode => 'exact-gemm');");
  std::size_t same   = 0;
  std::set<std::vector<std::string>> ex_set(ex_rows.begin(), ex_rows.end());
  for (auto const& r : rows) {
    same += ex_set.count(r);
  }
  // Equal distance multisets already rule out a misplaced row; ties can still swap which of two
  // equidistant corpus rows is reported, so the pairs are only required to mostly agree.
  CHECK(same * 10 >= rows.size() * 9);
}

TEST_CASE_METHOD(KMeansFixture,
                 "one list searched whole, its bound lowered as it goes, equals the exact join",
                 "[integration][gpu_execution][array][vss][kmeans][lists][running_bound]")
{
  // The exact join's compact layout: one list, no partitioning, whose bounded sweep lowers each
  // probe row's bound as it goes -- from the seed's sample with the lists on the device, from an
  // unbounded first piece in host memory. INT8 and FLOAT16 codes are re-scored in FP32, so the
  // k distances are the exact join's whatever the bound let through.
  auto const tier    = GENERATE(std::string("gpu"), std::string("host"));
  auto const storage = GENERATE(std::string("uint8"), std::string("int8"), std::string("float16"));
  auto const k       = GENERATE(1, 5, 64);
  auto const prefix  = "kmr_" + tier + "_" + storage + "_k" + std::to_string(k);
  create_lists_tables(*this, prefix, "gpu", storage == "uint8");

  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 1);");
  auto built = query_ok(*con,
                        "SELECT n_clusters, tier, encoding FROM sirius_kmeans_build_lists('" +
                          prefix + "_corpus','vec','" + prefix + "_c', storage => '" + storage +
                          "', tier => '" + (tier == "gpu" ? "auto" : "host") + "');");
  CHECK(built->GetValue(0, 0).GetValue<std::int64_t>() == 1);
  CHECK(built->GetValue(1, 0).ToString() == tier);
  CHECK(built->GetValue(2, 0).ToString() == storage);

  auto const join = [&](const std::string& extra) {
    return "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
           "_corpus','vec', metric => 'l2', k => " + std::to_string(k) + ", " + extra + ");";
  };
  auto const exact = distance_multiset(*con, join("search_mode => 'exact-gemm'"));
  auto const one   = distance_multiset(
    *con, join("search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 1"));
  REQUIRE(exact.size() == static_cast<std::size_t>(50 * k));
  REQUIRE(one.size() == exact.size());
  for (std::size_t i = 0; i < exact.size(); ++i) {
    CHECK(one[i].first == exact[i].first);
    CHECK(std::llabs(one[i].second - exact[i].second) <= 2);
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "one list answers exactly below its first piece and over many probe batches",
                 "[integration][gpu_execution][array][vss][kmeans][lists][running_bound]")
{
  // 900 corpus rows, fewer than either first piece (10,000 rows on the device, 1,024 in host
  // memory), so the first piece is the whole list; and 140k probe rows, more than one probe chunk,
  // so each batch starts its bound afresh.
  auto const tier = GENERATE(std::string("gpu"), std::string("host"));
  auto const gen  = [](const std::string& seed) {
    return "list_transform(range(64), lambda d: ((hash(i * 1000 + d + " + seed +
           ") % 1000)::FLOAT / 1000.0))::FLOAT[64]";
  };
  auto const prefix = "kmr_small_" + tier;
  run_ok("CREATE TABLE " + prefix + "_corpus AS SELECT i::INTEGER AS id, " + gen("0") +
         " AS vec FROM range(900) t(i);");
  run_ok("CREATE TABLE " + prefix + "_probe AS SELECT i::INTEGER AS id, " + gen("7777777") +
         " AS vec FROM range(140000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_corpus', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_probe', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 1);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" + prefix +
         "_c', storage => 'int8', tier => '" + (tier == "gpu" ? "auto" : "host") + "');");
  auto const join = [&](const std::string& extra) {
    return "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
           "_corpus','vec', metric => 'l2', k => 10, " + extra + ");";
  };
  auto const exact = distance_multiset(*con, join("search_mode => 'exact-gemm'"));
  auto const one   = distance_multiset(
    *con, join("search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 1"));
  REQUIRE(exact.size() == 140000u * 10u);
  REQUIRE(one.size() == exact.size());
  std::size_t mismatched = 0;
  for (std::size_t i = 0; i < exact.size(); ++i) {
    mismatched += one[i].first != exact[i].first || std::llabs(one[i].second - exact[i].second) > 2;
  }
  CHECK(mismatched == 0);
}

TEST_CASE_METHOD(KMeansFixture,
                 "int8 lists over a component 300x wider than the rest give the exact answer",
                 "[integration][gpu_execution][array][vss][kmeans][lists][running_bound]")
{
  // One shared scale sized by component 0 leaves the other components a code or two: the codes
  // filter little, and the answer must still be exact, whether the rows were rotated before coding
  // (spreading component 0 over all of them) or not. Rotated rows of widths 48 (a dense rotation)
  // and 80 (fht_kac) are padded to 64 and 96 codes. Over host lists one task per probe chunk, so
  // chunks are searched concurrently.
  auto const rotate = GENERATE(std::string("1"), std::string("0"));
  auto const tier   = GENERATE(std::string("gpu"), std::string("host"));
  auto const width  = GENERATE(std::string("48"), std::string("64"), std::string("80"));
  auto const gen    = [&](const std::string& seed) {
    return "list_transform(range(" + width + "), lambda d: ((hash(i * 1000 + d + " + seed +
           ") % 1000)::FLOAT / 1000.0 * CASE WHEN d = 0 THEN 300 ELSE 1 END))::FLOAT[" + width +
           "]";
  };
  auto const prefix = "kmo_" + rotate + "_" + tier + "_" + width;
  run_ok("CREATE TABLE " + prefix + "_corpus AS SELECT i::INTEGER AS id, " + gen("0") +
         " AS vec FROM range(20000) t(i);");
  run_ok("CREATE TABLE " + prefix + "_probe AS SELECT i::INTEGER AS id, " + gen("5555555") +
         " AS vec FROM range(60000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_corpus', tier => 'gpu', format => 'duckdb');");
  run_ok("SET scan_task_batch_size = 4000000;");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_probe', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 1);");
  {
    struct unset_on_exit {
      ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_INT8_ROTATE"); }
    } unset_env;
    ::setenv("SIRIUS_VSS_INT8_ROTATE", rotate.c_str(), 1);
    run_ok("SELECT * FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" + prefix +
           "_c', storage => 'int8', tier => '" + (tier == "gpu" ? "auto" : "host") + "');");
  }
  // The oracle is DuckDB's own array_distance on the CPU, for every 300th probe row (each probe
  // chunk has some): exact-gemm cannot be one here, as |x|^2 + |y|^2 - 2 x.y loses ~1e-2 of a
  // distance near 3 to cancellation when component 0 makes the norms ~300.
  struct unset_blocks_on_exit {
    ~unset_blocks_on_exit() { ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS"); }
  } unset_blocks;
  if (tier == "host") { ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "0", 1); }
  auto const oracle = distance_multiset(
    *con,
    "SELECT left_id, distance FROM (SELECT p.id AS left_id, array_distance(p.vec, c.vec) AS "
    "distance, row_number() OVER (PARTITION BY p.id ORDER BY array_distance(p.vec, c.vec)) AS rk "
    "FROM " +
      prefix + "_probe p, " + prefix + "_corpus c WHERE p.id % 300 = 0) WHERE rk <= 10;");
  auto const lists =
    ok_rows(*con,
            "SELECT count(*), count(*) FILTER (WHERE left_id % 300 = 0) FROM sirius_knn_join('" +
              prefix + "_probe','vec','" + prefix +
              "_corpus','vec', metric => 'l2', k => 10, search_mode => "
              "'approx', clustering => '" +
              prefix + "_c', n_probes => 1);");
  CHECK(lists.at(0).at(0) == "600000");
  auto const sampled = distance_multiset(
    *con,
    "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
      "_corpus','vec', metric => 'l2', k => 10, search_mode => 'approx', clustering => '" + prefix +
      "_c', n_probes => 1) WHERE left_id % 300 = 0;");
  REQUIRE(oracle.size() == 200u * 10u);
  REQUIRE(sampled.size() == oracle.size());
  std::size_t mismatched = 0;
  for (std::size_t i = 0; i < oracle.size(); ++i) {
    mismatched +=
      sampled[i].first != oracle[i].first || std::llabs(sampled[i].second - oracle[i].second) > 1;
  }
  CHECK(mismatched == 0);
}

TEST_CASE_METHOD(KMeansFixture,
                 "cluster lists do not outlive a re-fit of their clustering",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  create_lists_tables(*this, "kmx", "gpu");
  run_ok("SELECT * FROM sirius_kmeans_fit('kmx_corpus','vec', name => 'kmx_c', n_clusters => 8);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('kmx_corpus','vec','kmx_c');");
  auto const join =
    "SELECT left_id FROM sirius_knn_join('kmx_probe','vec','kmx_corpus','vec', metric => 'l2', "
    "k => 5, search_mode => 'approx', clustering => 'kmx_c', n_probes => 2);";
  CHECK(ok_rows(*con, join).size() == 50 * 5);

  // Lists built under the old centroids would route rows to clusters the new ones do not have.
  run_ok("SELECT * FROM sirius_kmeans_fit('kmx_corpus','vec', name => 'kmx_c', n_clusters => 8);");
  expect_error(*con, join, "sirius_kmeans_build_lists");
}

TEST_CASE_METHOD(KMeansFixture,
                 "cluster lists store UINT8 only where it is lossless",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  create_lists_tables(*this, "kmu", "gpu");
  run_ok("SELECT * FROM sirius_kmeans_fit('kmu_corpus','vec', name => 'kmu_c', n_clusters => 8);");
  // Values in [0, 1) are not bytes: asking for UINT8 is refused rather than rounded...
  expect_error(*con,
               "SELECT * FROM sirius_kmeans_build_lists('kmu_corpus','vec','kmu_c', "
               "storage => 'uint8');",
               "integer in [0, 255]");
  // ...and left to choose, the build makes the planner's choice: FLOAT16, re-scored from the pin.
  auto built = query_ok(
    *con,
    "SELECT encoding, exact_rows FROM sirius_kmeans_build_lists('kmu_corpus','vec','kmu_c');");
  CHECK(built->GetValue(0, 0).ToString() == "float16");
  CHECK(built->GetValue(1, 0).ToString() == "pin");
}

TEST_CASE_METHOD(KMeansFixture,
                 "lists left to choose take the format a statement would build",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Bytes: UINT8, lossless and nothing to re-score.
  create_lists_tables(*this, "kma", "gpu", /*bytes=*/true);
  run_ok("SELECT * FROM sirius_kmeans_fit('kma_corpus','vec', name => 'kma_c', n_clusters => 8);");
  auto bytes = query_ok(
    *con,
    "SELECT encoding, exact_rows FROM sirius_kmeans_build_lists('kma_corpus','vec','kma_c');");
  CHECK(bytes->GetValue(0, 0).ToString() == "uint8");
  CHECK(bytes->GetValue(1, 0).ToString() == "none");
  // A width the FLOAT16 filter cannot take (not a multiple of 16): FP32 rather than a refusal.
  run_ok(
    "CREATE TABLE kma_odd AS SELECT i::INTEGER AS id, list_transform(range(20), lambda d: "
    "((hash(i * 1000 + d) % 1000)::FLOAT / 1000.0))::FLOAT[20] AS vec FROM range(4000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'kma_odd', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('kma_odd','vec', name => 'kma_o', n_clusters => 8);");
  auto odd =
    query_ok(*con, "SELECT encoding FROM sirius_kmeans_build_lists('kma_odd','vec','kma_o');");
  CHECK(odd->GetValue(0, 0).ToString() == "float32");
  // An explicit format is still a hint the build follows.
  auto f32 = query_ok(*con,
                      "SELECT encoding FROM sirius_kmeans_build_lists('kma_corpus','vec','kma_c', "
                      "storage => 'float32');");
  CHECK(f32->GetValue(0, 0).ToString() == "float32");
  run_ok("SELECT * FROM unpin_table('kma_odd');");
}

TEST_CASE_METHOD(KMeansFixture,
                 "lists that could not answer exactly are refused at build",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // FLOAT[3]: no width the bounded search re-checks in FP32, so INT8 lists could never be
  // searched and FLOAT16 lists would answer from rounded rows. Both are refused, and the
  // refusal leaves lists already built for the clustering in place.
  create_two_group_table(*this, "kmrb_corpus");
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kmrb_corpus','vec', name => 'kmrb_c', n_clusters => 2);");
  auto built =
    query_ok(*con, "SELECT encoding FROM sirius_kmeans_build_lists('kmrb_corpus','vec','kmrb_c');");
  CHECK(built->GetValue(0, 0).ToString() == "uint8");
  expect_error(*con,
               "SELECT * FROM sirius_kmeans_build_lists('kmrb_corpus','vec','kmrb_c', "
               "storage => 'int8');",
               "multiple of 16 and at most 256");
  expect_error(*con,
               "SELECT * FROM sirius_kmeans_build_lists('kmrb_corpus','vec','kmrb_c', "
               "storage => 'float16');",
               "multiple of 16");
  CHECK(ok_rows(*con,
                "SELECT left_id FROM sirius_knn_join('kmrb_corpus','vec','kmrb_corpus','vec', "
                "metric => 'l2', k => 3, search_mode => 'approx', clustering => 'kmrb_c', "
                "n_probes => 2);")
          .size() == 400 * 3);
}

TEST_CASE_METHOD(KMeansFixture,
                 "float16 cluster lists still give the exact join's answer",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Values in [0, 1) at 1/1000 steps, most of which half cannot represent: the lists hold rounded
  // rows, and probing every cluster must still give back the FP32 answer, because the search only
  // uses the half rows to filter and re-scores what passes against the FP32 ones.
  create_lists_tables(*this, "kmh", "host");
  run_ok("SELECT * FROM sirius_kmeans_fit('kmh_corpus','vec', name => 'kmh_c', n_clusters => 16);");
  auto built = query_ok(*con,
                        "SELECT tier, encoding FROM sirius_kmeans_build_lists('kmh_corpus','vec',"
                        "'kmh_c', storage => 'float16');");
  CHECK(built->GetValue(0, 0).ToString() == "gpu");
  CHECK(built->GetValue(1, 0).ToString() == "float16");

  for (auto const k : {5, 50}) {
    auto const join = [&](const std::string& extra) {
      return "SELECT left_id, right_id, distance FROM sirius_knn_join('kmh_probe','vec',"
             "'kmh_corpus','vec', metric => 'l2', k => " +
             std::to_string(k) + ", " + extra + ");";
    };
    // Distances to 1e-5 relative, which half rows are nowhere near (theirs are off by ~1e-4),
    // and the pairs themselves: the two FP32 searches round differently, so only a near-tie may
    // swap which of two rows is reported.
    auto const fetch = [&](const std::string& extra) {
      std::vector<std::tuple<std::string, double, std::string>> out;
      for (auto const& r : ok_rows(*con, join(extra))) {
        out.emplace_back(r.at(0), std::stod(r.at(2)), r.at(1));
      }
      std::sort(out.begin(), out.end());
      return out;
    };
    auto const exact = fetch("search_mode => 'exact-gemm'");
    auto const lists = fetch("search_mode => 'approx', clustering => 'kmh_c', n_probes => 16");
    REQUIRE(exact.size() == static_cast<std::size_t>(50 * k));
    REQUIRE(lists.size() == exact.size());
    std::set<std::pair<std::string, std::string>> exact_pairs;
    for (auto const& [left, d, right] : exact) {
      exact_pairs.emplace(left, right);
    }
    std::size_t same = 0;
    for (std::size_t i = 0; i < exact.size(); ++i) {
      CHECK(std::get<0>(lists[i]) == std::get<0>(exact[i]));
      CHECK(std::abs(std::get<1>(lists[i]) - std::get<1>(exact[i])) <=
            1e-5 * std::max(1.0, std::get<1>(exact[i])));
      same += exact_pairs.count({std::get<0>(lists[i]), std::get<2>(lists[i])});
    }
    CHECK(same * 100 >= exact.size() * 99);
  }
}

TEST_CASE_METHOD(
  KMeansFixture,
  "a threshold join over UINT8 and float16 cluster lists gives the exact join's pairs",
  "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // The lists search the radius with the bounded tensor-core GEMM: UINT8 rows are scored exactly,
  // float16 rows only filter and what passes is re-scored in FP32 and held to the radius again.
  // Probing every cluster must then return the exact join's pairs, and fewer probes a subset.
  auto const bytes  = GENERATE(true, false);
  auto const prefix = std::string(bytes ? "kmr_u8" : "kmr_f16");
  create_lists_tables(*this, prefix, bytes ? "gpu" : "host", bytes);
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  auto built =
    query_ok(*con,
             "SELECT encoding FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" +
               prefix + "_c', storage => '" + (bytes ? "uint8" : "float16") + "');");
  CHECK(built->GetValue(0, 0).ToString() == (bytes ? "uint8" : "float16"));

  // A radius around the median 10th-nearest distance: some rows have many pairs, some none.
  std::vector<double> tenth;
  for (auto const& r :
       ok_rows(*con,
               "SELECT max(distance) FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
                 "_corpus','vec', metric => 'l2', k => 10, "
                 "search_mode => 'exact-gemm') GROUP BY left_id;")) {
    tenth.push_back(std::stod(r.at(0)));
  }
  std::sort(tenth.begin(), tenth.end());
  auto const eps = tenth.at(tenth.size() / 2);

  auto const fetch = [&](const std::string& extra) {
    std::map<std::pair<std::string, std::string>, double> out;
    for (auto const& r : ok_rows(*con,
                                 "SELECT left_id, right_id, distance FROM sirius_knn_join('" +
                                   prefix + "_probe','vec','" + prefix +
                                   "_corpus','vec', metric => 'l2', join_mode => 'threshold', "
                                   "eps => " +
                                   std::to_string(eps) + ", " + extra + ");")) {
      out[{r.at(0), r.at(1)}] = std::stod(r.at(2));
    }
    return out;
  };
  auto const exact = fetch("search_mode => 'exact-gemm'");
  REQUIRE(exact.size() > 50);
  // A pair only one side keeps must sit on the radius, where the two searches' roundings differ.
  auto const on_radius = [&](double d) { return std::abs(d - eps) <= 1e-4 * eps; };
  for (auto const probes : {16, 2}) {
    auto const lists = fetch("search_mode => 'approx', clustering => '" + prefix +
                             "_c', n_probes => " + std::to_string(probes));
    for (auto const& [pair, d] : lists) {
      auto const it = exact.find(pair);
      if (it == exact.end()) {
        CHECK(on_radius(d));
        continue;
      }
      CHECK(std::abs(d - it->second) <= 1e-5 * std::max(1.0, it->second));
    }
    if (probes == 16) {
      for (auto const& [pair, d] : exact) {
        if (lists.count(pair) == 0) { CHECK(on_radius(d)); }
      }
    } else {
      CHECK(lists.size() < exact.size());
    }
  }

  // With the distance unread, a pair the float16 filter already proves inside the radius keeps
  // that verdict instead of being re-scored. The proof leaves a margin far wider than FP32
  // rounding, so the pairs are exactly the re-scored search's.
  auto const all_probes =
    "search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 16";
  std::set<std::pair<std::string, std::string>> scored, unread;
  for (auto const& [pair, d] : fetch(all_probes)) {
    scored.insert(pair);
  }
  for (auto const& r : ok_rows(*con,
                               "SELECT left_id, right_id FROM sirius_knn_join('" + prefix +
                                 "_probe','vec','" + prefix +
                                 "_corpus','vec', metric => 'l2', join_mode => 'threshold', "
                                 "eps => " +
                                 std::to_string(eps) + ", " + all_probes + ");")) {
    unread.emplace(r.at(0), r.at(1));
  }
  CHECK(unread == scored);
}

namespace {

/// A radius at the 1/@p at-th quantile of @p pairs' distances, set halfway between two distinct
/// ones: a pair sitting on the radius is in or out depending on how each search rounds it.
std::string radius_between(std::vector<std::pair<std::string, double>> const& pairs, double at)
{
  std::vector<double> d;
  for (auto const& p : pairs) {
    d.push_back(p.second);
  }
  std::sort(d.begin(), d.end());
  auto const i = static_cast<std::size_t>(static_cast<double>(d.size()) / at);
  auto j       = i + 1;
  while (j < d.size() && d[j] <= d[i] * (1 + 1e-4)) {
    ++j;
  }
  REQUIRE(j < d.size());
  std::ostringstream out;
  out << std::setprecision(17) << (d[i] + d[j]) / 2;
  return out.str();
}

}  // namespace

TEST_CASE_METHOD(
  KMeansFixture,
  "UINT8, float16 and INT8 cluster lists on the host tier give the exact join's answer",
  "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Lists that do not fit the device are copied in a chunk at a time, still compact, with their
  // rows' norms, and searched by the same bounded GEMMs as on the device. 70,000 rows span two
  // chunks either way.
  auto const storage = GENERATE(std::string{"uint8"}, std::string{"float16"}, std::string{"int8"});
  auto const bytes   = storage == "uint8";
  auto const prefix  = "kmh" + storage.substr(0, 1) + storage.substr(storage.size() - 1);
  create_lists_tables(*this, prefix, "host", bytes);
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  auto built =
    query_ok(*con,
             "SELECT tier, encoding FROM sirius_kmeans_build_lists('" + prefix +
               "_corpus','vec','" + prefix + "_c', storage => '" + storage + "', tier => 'host');");
  CHECK(built->GetValue(0, 0).ToString() == "host");
  CHECK(built->GetValue(1, 0).ToString() == storage);

  auto const fetch = [&](const std::string& mode) {
    std::vector<std::pair<std::string, double>> out;
    for (auto const& r :
         ok_rows(*con,
                 "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" +
                   prefix + "_corpus','vec', metric => 'l2', " + mode + ");")) {
      out.emplace_back(r.at(0), std::stod(r.at(1)));
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  auto const same = [](auto const& a, auto const& b) {
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      CHECK(a[i].first == b[i].first);
      CHECK(std::abs(a[i].second - b[i].second) <= 1e-5 * std::max(1.0, b[i].second));
    }
  };
  auto const approx = "search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 16";
  for (auto const k : {1, 20}) {
    auto const kk = "k => " + std::to_string(k) + ", ";
    same(fetch(kk + approx), fetch(kk + "search_mode => 'exact-gemm'"));
  }
  auto const eps = "join_mode => 'threshold', eps => " +
                   radius_between(fetch("k => 10, search_mode => 'exact-gemm'"), 10.0 / 9) + ", ";
  auto const exact = fetch(eps + "search_mode => 'exact-gemm'");
  REQUIRE(exact.size() > 50);
  same(fetch(eps + approx), exact);
}

TEST_CASE_METHOD(KMeansFixture,
                 "a probe block over host-tier lists that overflows its candidates stays exact",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Component 0 four times wider than the rest coarsens the INT8 codes, so many pairs pass the
  // filter and a 50,000-row block overflows its candidate buffer; the slices it replays must read
  // their own chunk's rows, staged from the host, not whatever was staged after it. Probing every
  // cluster makes the answer the exact one.
  auto const gen = [](const std::string& seed) {
    return "list_transform(range(64), lambda d: ((hash(i * 1000 + d + " + seed +
           ") % 1000)::FLOAT / 1000.0 * CASE WHEN d = 0 THEN 4 ELSE 1 END))::FLOAT[64]";
  };
  run_ok("CREATE TABLE kmov_corpus AS SELECT i::INTEGER AS id, " + gen("0") +
         " AS vec FROM range(70000) t(i);");
  run_ok("CREATE TABLE kmov_probe AS SELECT i::INTEGER AS id, " + gen("100000000") +
         " AS vec FROM range(130000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'kmov_corpus', tier => 'host', format => 'duckdb');");
  run_ok("SET scan_task_batch_size = 10000000;");
  run_ok("SELECT * FROM pin_table(name => 'kmov_probe', tier => 'gpu', format => 'duckdb');");
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kmov_corpus','vec', name => 'kmov_c', n_clusters => 16);");
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_INT8_ROTATE");
      ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS");
    }
  } unset_env;
  ::setenv("SIRIUS_VSS_INT8_ROTATE", "0", 1);
  run_ok(
    "SELECT * FROM sirius_kmeans_build_lists('kmov_corpus','vec','kmov_c', storage => 'int8', "
    "tier => 'host');");
  ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", "50000", 1);
  auto const join = [&](const std::string& extra) {
    return "SELECT left_id, distance FROM sirius_knn_join('kmov_probe','vec','kmov_corpus','vec', "
           "metric => 'l2', k => 10, " +
           extra + ");";
  };
  auto const exact = distance_multiset(*con, join("search_mode => 'exact-gemm'"));
  auto const lists = distance_multiset(
    *con, join("search_mode => 'approx', clustering => 'kmov_c', n_probes => 16"));
  REQUIRE(exact.size() == 130000u * 10u);
  REQUIRE(lists.size() == exact.size());
  std::size_t mismatched = 0;
  for (std::size_t i = 0; i < exact.size(); ++i) {
    mismatched +=
      lists[i].first != exact[i].first || std::llabs(lists[i].second - exact[i].second) > 2;
  }
  CHECK(mismatched == 0);
}

TEST_CASE_METHOD(KMeansFixture,
                 "probe blocks over host-tier lists answer as one task per probe chunk does",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Over lists in host memory a task searches a block of probe rows sized to the device rather than
  // one probe chunk. The probe rows are pinned in ~10 MB chunks (~40k rows each); 50,000-row blocks
  // cut chunks and join pieces of neighbouring ones, and the answer is split back by chunk.
  auto const gen = [](const std::string& seed) {
    return "list_transform(range(64), lambda d: ((hash(i * 1000 + d + " + seed +
           ") % 1000)::FLOAT / 1000.0))::FLOAT[64]";
  };
  run_ok("CREATE TABLE kmpb_corpus AS SELECT i::INTEGER AS id, " + gen("0") +
         " AS vec FROM range(70000) t(i);");
  run_ok("CREATE TABLE kmpb_probe AS SELECT i::INTEGER AS id, " + gen("100000000") +
         " AS vec FROM range(130000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'kmpb_corpus', tier => 'host', format => 'duckdb');");
  run_ok("SET scan_task_batch_size = 10000000;");
  run_ok("SELECT * FROM pin_table(name => 'kmpb_probe', tier => 'gpu', format => 'duckdb');");
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kmpb_corpus','vec', name => 'kmpb_c', n_clusters => 16);");
  run_ok(
    "SELECT * FROM sirius_kmeans_build_lists('kmpb_corpus','vec','kmpb_c', storage => 'int8', "
    "tier => 'host');");
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS"); }
  } unset_env;
  auto const count = [&](const std::string& sql) {
    return std::stoll(ok_rows(*con, sql).at(0).at(0));
  };
  for (auto const& [mode, rows] :
       {std::pair<std::string, long long>{"k => 10", 1300000},
        std::pair<std::string, long long>{"k => 100, join_mode => 'global'", 100}}) {
    auto const join =
      "SELECT left_id, right_id, distance FROM sirius_knn_join('kmpb_probe','vec','kmpb_corpus',"
      "'vec', metric => 'l2', search_mode => 'approx', clustering => 'kmpb_c', n_probes => 4, " +
      mode + ")";
    // One task per probe chunk, 50,000-row blocks, and blocks sized by the device.
    std::vector<std::string> const block_rows{"0", "50000", ""};
    for (std::size_t r = 0; r < block_rows.size(); ++r) {
      if (block_rows[r].empty()) {
        ::unsetenv("SIRIUS_VSS_PROBE_BLOCK_ROWS");
      } else {
        ::setenv("SIRIUS_VSS_PROBE_BLOCK_ROWS", block_rows[r].c_str(), 1);
      }
      run_ok("CREATE OR REPLACE TABLE kmpb_" + std::to_string(r) + " AS " + join + ";");
    }
    REQUIRE(count("SELECT count(*) FROM kmpb_0") == rows);
    for (std::size_t r = 1; r < block_rows.size(); ++r) {
      auto const other = "kmpb_" + std::to_string(r);
      CHECK(count("SELECT count(*) FROM " + other) == rows);
      CHECK(count("SELECT count(*) FROM (SELECT * FROM kmpb_0 EXCEPT SELECT * FROM " + other +
                  ")") == 0);
    }
  }
}

TEST_CASE_METHOD(
  KMeansFixture,
  "a few probe rows over UINT8 and float16 cluster lists give the exact join's answer",
  "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Every slice then serves at most three probe rows, which the bounded search scores one corpus
  // row per thread instead of in tensor-core tiles; the answers must not change.
  auto const bytes  = GENERATE(true, false);
  auto const prefix = std::string(bytes ? "kmsu" : "kmsh");
  create_lists_tables(*this, prefix, bytes ? "gpu" : "host", bytes);
  run_ok("CREATE TABLE " + prefix + "_few AS SELECT * FROM " + prefix + "_probe WHERE id < 3;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_few', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" + prefix +
         "_c', storage => '" + (bytes ? "uint8" : "float16") + "');");

  auto const fetch = [&](const std::string& mode) {
    std::vector<std::pair<std::string, double>> out;
    for (auto const& r :
         ok_rows(*con,
                 "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_few','vec','" +
                   prefix + "_corpus','vec', metric => 'l2', " + mode + ");")) {
      out.emplace_back(r.at(0), std::stod(r.at(1)));
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  auto const same = [](auto const& a, auto const& b) {
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      CHECK(a[i].first == b[i].first);
      CHECK(std::abs(a[i].second - b[i].second) <= 1e-5 * std::max(1.0, b[i].second));
    }
  };
  auto const approx = "search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 16";
  for (auto const k : {1, 10, 100}) {
    auto const kk = "k => " + std::to_string(k) + ", ";
    same(fetch(kk + approx), fetch(kk + "search_mode => 'exact-gemm'"));
  }
  auto const eps = "join_mode => 'threshold', eps => " +
                   radius_between(fetch("k => 50, search_mode => 'exact-gemm'"), 2) + ", ";
  auto const exact = fetch(eps + "search_mode => 'exact-gemm'");
  REQUIRE(exact.size() > 10);
  same(fetch(eps + approx), exact);
}

TEST_CASE_METHOD(KMeansFixture,
                 "corpus output columns are gathered from each neighbour's own row",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // The join reads a corpus output column only from the pin chunks its neighbours fall in. At
  // ~1 KB a row this corpus pins as more than one chunk, and the probes are copies of rows near
  // its end, so each one's nearest neighbour is itself and k => 1 touches the last chunk alone.
  // Every column must come from the neighbour's own row (tag is a function of id), and k => 5 must
  // be DuckDB's own top-k -- not another Sirius search, which would share this gather.
  auto const tier   = GENERATE(std::string("gpu"), std::string("host"));
  auto const prefix = "kmo_" + tier;
  run_ok("CREATE TABLE " + prefix + "_corpus AS SELECT i::INTEGER AS id, i * 7 + 3 AS tag, " +
         "list_transform(range(256), lambda d: ((hash(i * 1000 + d) % 1000)::FLOAT / 1000.0))" +
         "::FLOAT[256] AS vec FROM range(240000) t(i);");
  run_ok("CREATE TABLE " + prefix + "_probe AS SELECT id, vec FROM " + prefix +
         "_corpus WHERE id >= 220000 AND id % 2000 = 7;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => '" + prefix + "_corpus', tier => '" + tier +
         "', format => 'duckdb');");
  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_probe', tier => 'gpu', format => "
         "'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" + prefix +
         "_c');");

  auto const join = [&](int k) {
    return ok_rows(*con,
                   "SELECT left_id, right_id, right_tag FROM sirius_knn_join('" + prefix +
                     "_probe','vec','" + prefix + "_corpus','vec', metric => 'l2', k => " +
                     std::to_string(k) + ", search_mode => 'approx', clustering => '" + prefix +
                     "_c', n_probes => 16, left_output_columns => ['id'], "
                     "right_output_columns => ['id', 'tag']);");
  };
  auto const nearest = join(1);
  REQUIRE(nearest.size() == 10);
  for (auto const& r : nearest) {
    CHECK(r.at(1) == r.at(0));
    CHECK(std::stoll(r.at(2)) == std::stoll(r.at(1)) * 7 + 3);
  }

  auto const got = join(5);
  REQUIRE(got.size() == 10 * 5);
  std::set<std::pair<std::string, std::string>> got_pairs;
  for (auto const& r : got) {
    CHECK(std::stoll(r.at(2)) == std::stoll(r.at(1)) * 7 + 3);
    got_pairs.emplace(r.at(0), r.at(1));
  }
  con->Query("SET gpu_execution = false;");
  auto const want =
    ok_rows(*con,
            "SELECT p.id, n.id FROM " + prefix + "_probe p, LATERAL (SELECT c.id FROM " + prefix +
              "_corpus c ORDER BY array_distance(p.vec, c.vec) LIMIT 5) n;");
  con->Query("SET gpu_execution = true;");
  REQUIRE(want.size() == got.size());
  std::size_t same = 0;
  for (auto const& r : want) {
    same += got_pairs.count({r.at(0), r.at(1)});
  }
  // The GEMM and DuckDB round differently, so a near-tie may swap which row is k-th.
  CHECK(same * 100 >= want.size() * 98);
}

TEST_CASE_METHOD(KMeansFixture,
                 "int8 cluster lists still give the exact join's answer",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Values in [0, 1) at 1/1000 steps, which 8-bit codes cannot hold: the lists keep codes, and
  // probing every cluster must still give back the FP32 answer, because the search only filters
  // with the codes (under a bound covering both sides' coding error) and re-scores what passes
  // against the FP32 rows. On both tiers, for top-k and for a radius.
  auto const tier   = GENERATE(std::string("gpu"), std::string("host"));
  auto const prefix = "kmq_" + tier;
  create_lists_tables(*this, prefix, tier);
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  auto built = query_ok(*con,
                        "SELECT encoding FROM sirius_kmeans_build_lists('" + prefix +
                          "_corpus','vec','" + prefix + "_c', storage => 'int8');");
  CHECK(built->GetValue(0, 0).ToString() == "int8");

  auto const fetch = [&](const std::string& mode) {
    std::vector<std::pair<std::string, double>> out;
    for (auto const& r :
         ok_rows(*con,
                 "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" +
                   prefix + "_corpus','vec', metric => 'l2', " + mode + ");")) {
      out.emplace_back(r.at(0), std::stod(r.at(1)));
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  auto const same = [](auto const& a, auto const& b) {
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      CHECK(a[i].first == b[i].first);
      CHECK(std::abs(a[i].second - b[i].second) <= 1e-5 * std::max(1.0, b[i].second));
    }
  };
  auto const approx = "search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 16";
  for (auto const k : {5, 50}) {
    auto const kk = "k => " + std::to_string(k) + ", ";
    same(fetch(kk + approx), fetch(kk + "search_mode => 'exact-gemm'"));
  }
  auto const eps = "join_mode => 'threshold', eps => " +
                   radius_between(fetch("k => 10, search_mode => 'exact-gemm'"), 2) + ", ";
  auto const exact = fetch(eps + "search_mode => 'exact-gemm'");
  REQUIRE(exact.size() > 50);
  same(fetch(eps + approx), exact);
  // With the distance unread, pairs the codes already prove inside the radius skip the re-score.
  auto const pairs = [&](const std::string& columns) {
    std::set<std::pair<std::string, std::string>> out;
    for (auto const& r :
         ok_rows(*con,
                 "SELECT " + columns + " FROM sirius_knn_join('" + prefix + "_probe','vec','" +
                   prefix + "_corpus','vec', metric => 'l2', " + eps + approx + ");")) {
      out.emplace(r.at(0), r.at(1));
    }
    return out;
  };
  CHECK(pairs("left_id, right_id") == pairs("left_id, right_id, distance"));
  // One probe still re-scores: with a single cluster the answer is the exact one inside it.
  CHECK(fetch("k => 5, search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 1")
          .size() == 50 * 5);
}

TEST_CASE_METHOD(KMeansFixture,
                 "cosine lists of unit rows give the exact cosine join's answer",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // metric => 'cosine' keeps every row divided by its norm, so the bounded float16 search runs a
  // cosine join as L2 over unit vectors and re-scores in FP32. Probing every cluster must give
  // the exact cosine join's answer, top-k and threshold, on both tiers; an l2 join over those
  // lists would rank by the wrong distance and is refused.
  auto const tier   = GENERATE(std::string("gpu"), std::string("host"));
  auto const prefix = "kmcos_" + tier;
  create_lists_tables(*this, prefix, tier);
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  auto built =
    query_ok(*con,
             "SELECT encoding FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" +
               prefix + "_c', storage => 'float16', metric => 'cosine');");
  CHECK(built->GetValue(0, 0).ToString() == "float16");

  auto const fetch = [&](const std::string& mode) {
    std::vector<std::pair<std::string, double>> out;
    for (auto const& r :
         ok_rows(*con,
                 "SELECT left_id, similarity FROM sirius_knn_join('" + prefix + "_probe','vec','" +
                   prefix + "_corpus','vec', metric => 'cosine', " + mode + ");")) {
      out.emplace_back(r.at(0), std::stod(r.at(1)));
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  auto const same = [](auto const& a, auto const& b) {
    REQUIRE(a.size() == b.size());
    for (std::size_t i = 0; i < a.size(); ++i) {
      CHECK(a[i].first == b[i].first);
      CHECK(std::abs(a[i].second - b[i].second) <= 1e-5);
    }
  };
  auto const approx = "search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 16";
  for (auto const k : {5, 50}) {
    auto const kk = "k => " + std::to_string(k) + ", ";
    same(fetch(kk + approx), fetch(kk + "search_mode => 'exact-gemm'"));
  }
  auto const eps = "join_mode => 'threshold', eps => " +
                   radius_between(fetch("k => 10, search_mode => 'exact-gemm'"), 2) + ", ";
  auto const exact = fetch(eps + "search_mode => 'exact-gemm'");
  REQUIRE(exact.size() > 50);
  same(fetch(eps + approx), exact);
  expect_error(*con,
               "SELECT count(*) FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
                 "_corpus','vec', metric => 'l2', k => 5, " + approx + ");",
               "metric => 'cosine'");
}

TEST_CASE_METHOD(KMeansFixture,
                 "a seeded sweep over UINT8 lists gives what the GEMM sweep gives",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Device-resident UINT8 lists search each row's nearest cluster with the bounded kernel under a
  // bound taken from a sample of that cluster, even at one probe. SIRIUS_VSS_SEED=0 searches it
  // with a GEMM and a selection instead; the two must agree whatever the probe count and k.
  create_lists_tables(*this, "kmseed", "gpu", true);
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kmseed_corpus','vec', name => 'kmseed_c', n_clusters => "
    "16);");
  run_ok(
    "SELECT * FROM sirius_kmeans_build_lists('kmseed_corpus','vec','kmseed_c', storage => "
    "'uint8');");
  auto const fetch = [&](const std::string& args) {
    std::vector<std::pair<std::string, double>> out;
    for (auto const& r : ok_rows(
           *con,
           "SELECT left_id, distance FROM sirius_knn_join('kmseed_probe','vec','kmseed_corpus',"
           "'vec', metric => 'l2', search_mode => 'approx', clustering => 'kmseed_c', " +
             args + ");")) {
      out.emplace_back(r.at(0), std::stod(r.at(1)));
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  for (auto const probes : {1, 4}) {
    for (auto const k : {1, 10}) {
      auto const args   = "n_probes => " + std::to_string(probes) + ", k => " + std::to_string(k);
      auto const seeded = fetch(args);
      ::setenv("SIRIUS_VSS_SEED", "0", 1);
      auto const gemm = fetch(args);
      ::unsetenv("SIRIUS_VSS_SEED");
      REQUIRE(seeded.size() == gemm.size());
      REQUIRE(seeded.size() == static_cast<std::size_t>(50 * k));
      for (std::size_t i = 0; i < seeded.size(); ++i) {
        CHECK(seeded[i].first == gemm[i].first);
        CHECK(seeded[i].second == gemm[i].second);
      }
    }
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "an FP16 nearest-cluster sweep on the tensor cores gives what the FP32 GEMM gives",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Unseeded, sweep 0 over FLOAT16 lists ranks each row's nearest cluster from the stored half
  // rows; SIRIUS_VSS_F16_GEMM=0 widens them and ranks with the FP32 GEMM. Sweep 0 only sets the
  // bound, re-scored in FP32, so the answers -- re-scored too -- must be the same pairs at the same
  // distances on both tiers, for L2 and cosine lists.
  auto const tier   = GENERATE(std::string("gpu"), std::string("host"));
  auto const metric = GENERATE(std::string("l2"), std::string("cosine"));
  auto const prefix = "kmf16_" + tier + "_" + metric;
  create_lists_tables(*this, prefix, tier);
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('" + prefix + "_corpus','vec','" + prefix +
         "_c', storage => 'float16', metric => '" + metric + "');");
  auto const score = metric == "cosine" ? "similarity" : "distance";
  auto const fetch = [&](const std::string& args) {
    std::vector<std::tuple<std::string, std::string, double>> out;
    for (auto const& r : ok_rows(
           *con,
           std::string("SELECT left_id, right_id, ") + score + " FROM sirius_knn_join('" + prefix +
             "_probe','vec','" + prefix + "_corpus','vec', metric => '" + metric +
             "', search_mode => 'approx', clustering => '" + prefix + "_c', " + args + ");")) {
      out.emplace_back(r.at(0), r.at(1), std::stod(r.at(2)));
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  ::setenv("SIRIUS_VSS_SEED", "0", 1);
  struct unset_on_exit {
    ~unset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_SEED");
      ::unsetenv("SIRIUS_VSS_F16_GEMM");
    }
  } unset_env;
  for (auto const probes : {1, 4}) {
    for (auto const k : {2, 10}) {
      auto const args = "n_probes => " + std::to_string(probes) + ", k => " + std::to_string(k);
      auto const half = fetch(args);
      ::setenv("SIRIUS_VSS_F16_GEMM", "0", 1);
      auto const widened = fetch(args);
      ::unsetenv("SIRIUS_VSS_F16_GEMM");
      REQUIRE(half.size() == static_cast<std::size_t>(50 * k));
      REQUIRE(half.size() == widened.size());
      for (std::size_t i = 0; i < half.size(); ++i) {
        CHECK(std::get<0>(half[i]) == std::get<0>(widened[i]));
        CHECK(std::get<1>(half[i]) == std::get<1>(widened[i]));
        CHECK(std::get<2>(half[i]) == std::get<2>(widened[i]));
      }
    }
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "a seeded sweep over INT8 and float16 lists gives what the GEMM sweep gives",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Values at 1/1000 steps, which neither 8-bit codes nor halves hold exactly: the seed's sample
  // distance is raised by the coding or rounding error before it bounds anything, and every
  // survivor is re-scored in FP32, so the seeded search must return the unseeded one's rows and
  // FP32 distances, at one probe, at a few, and at every cluster.
  auto const storage = GENERATE(std::string("int8"), std::string("float16"));
  auto const prefix  = "kmsd_" + storage;
  create_lists_tables(*this, prefix, "gpu");
  run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_corpus','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  auto built = query_ok(*con,
                        "SELECT encoding FROM sirius_kmeans_build_lists('" + prefix +
                          "_corpus','vec','" + prefix + "_c', storage => '" + storage + "');");
  CHECK(built->GetValue(0, 0).ToString() == storage);
  auto const fetch = [&](const std::string& args) {
    std::vector<std::pair<std::string, double>> out;
    for (auto const& r :
         ok_rows(*con,
                 "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" +
                   prefix + "_corpus','vec', metric => 'l2', search_mode => 'approx', " +
                   "clustering => '" + prefix + "_c', " + args + ");")) {
      out.emplace_back(r.at(0), std::stod(r.at(1)));
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  for (auto const probes : {1, 4, 16}) {
    for (auto const k : {1, 10}) {
      auto const args   = "n_probes => " + std::to_string(probes) + ", k => " + std::to_string(k);
      auto const seeded = fetch(args);
      ::setenv("SIRIUS_VSS_SEED", "0", 1);
      auto const gemm = fetch(args);
      ::unsetenv("SIRIUS_VSS_SEED");
      REQUIRE(seeded.size() == gemm.size());
      REQUIRE(seeded.size() == static_cast<std::size_t>(50 * k));
      for (std::size_t i = 0; i < seeded.size(); ++i) {
        CHECK(seeded[i].first == gemm[i].first);
        CHECK(std::abs(seeded[i].second - gemm[i].second) <= 1e-5 * std::max(1.0, gemm[i].second));
      }
    }
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "a best-match threshold join keeps each row's nearest pair within the radius",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists][best_match]")
{
  // keep => 'best' folds a threshold join's pairs into one per probe row inside the operator, and
  // earlier_by / other_by restrict them to corpus rows with a smaller / a different key. Over
  // float16 lists only the pairs that can still be a row's nearest are re-scored. Whatever the
  // path, the answer must be what SQL computes from the plain threshold join's pairs: the same
  // rows, the same smallest distance, and a partner that is one of the row's pairs at it.
  auto const bytes   = GENERATE(true, false);
  auto const earlier = GENERATE(true, false);
  auto const prefix  = std::string(bytes ? "kmb_u8" : "kmb_f16") + (earlier ? "_lt" : "_ne");
  create_lists_tables(*this, prefix, bytes ? "gpu" : "host", bytes);
  auto const table = prefix + "_corpus";
  run_ok("SELECT * FROM sirius_kmeans_fit('" + table + "','vec', name => '" + prefix +
         "_c', n_clusters => 16);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('" + table + "','vec','" + prefix +
         "_c', storage => '" + (bytes ? "uint8" : "float16") + "');");

  // A self-join. A radius at the median distance to the 3rd nearest row (the row itself is the
  // 1st): about half the rows have a pair besides themselves, and a few have several.
  std::vector<double> third;
  for (auto const& r :
       ok_rows(*con,
               "SELECT max(distance) FROM sirius_knn_join('" + table + "','vec','" + table +
                 "','vec', metric => 'l2', k => 3, search_mode => 'exact-gemm') "
                 "GROUP BY left_id;")) {
    third.push_back(std::stod(r.at(0)));
  }
  std::sort(third.begin(), third.end());
  auto const eps  = third.at(third.size() / 2);
  auto const join = "sirius_knn_join('" + table + "','vec','" + table +
                    "','vec', metric => 'l2', join_mode => 'threshold', eps => " +
                    std::to_string(eps) + ", ";
  auto const on_radius = [&](double d) { return std::abs(d - eps) <= 1e-4 * eps; };
  auto const close = [](double a, double b) { return std::abs(a - b) <= 1e-5 * std::max(1.0, b); };

  auto const sql_filter =
    std::string(earlier ? "WHERE right_id < left_id" : "WHERE right_id <> left_id");
  auto const key = std::string(earlier ? "earlier_by => 'id'" : "other_by => 'id'");

  // The oracle: every pair of the exact threshold join that the filter keeps.
  std::map<std::pair<std::string, std::string>, double> pairs;
  std::map<std::string, double> nearest;
  for (auto const& r : ok_rows(*con,
                               "SELECT left_id, right_id, distance FROM " + join +
                                 "search_mode => 'exact-gemm') " + sql_filter + ";")) {
    auto const d              = std::stod(r.at(2));
    pairs[{r.at(0), r.at(1)}] = d;
    auto const it             = nearest.find(r.at(0));
    if (it == nearest.end() || d < it->second) { nearest[r.at(0)] = d; }
  }
  REQUIRE(nearest.size() > 1000);
  REQUIRE(pairs.size() > nearest.size());

  for (auto const& search :
       {std::string("search_mode => 'exact-gemm'"),
        "search_mode => 'approx', clustering => '" + prefix + "_c', n_probes => 16"}) {
    auto const best = ok_rows(*con,
                              "SELECT left_id, right_id, distance FROM " + join + search +
                                ", keep => 'best', " + key + ");");
    std::set<std::string> seen;
    for (auto const& r : best) {
      CHECK(seen.insert(r.at(0)).second);  // one pair per probe row
      auto const d  = std::stod(r.at(2));
      auto const it = nearest.find(r.at(0));
      if (it == nearest.end()) {
        CHECK(on_radius(d));
        continue;
      }
      CHECK(close(d, it->second));
      auto const pair = pairs.find({r.at(0), r.at(1)});
      if (pair == pairs.end()) {
        CHECK(on_radius(d));
      } else {
        CHECK(close(pair->second, it->second));
      }
    }
    for (auto const& [left, d] : nearest) {
      if (seen.count(left) == 0) { CHECK(on_radius(d)); }
    }
    // count(*) counts the rows this join emits, not the pairs it folded.
    CHECK(scalar_i64(*con,
                     "SELECT count(*) FROM " + join + search + ", keep => 'best', " + key + ");") ==
          static_cast<std::int64_t>(best.size()));

    // Without keep => 'best' the same keys keep every pair the SQL filter keeps: each pair of
    // the self-join once under earlier_by, every pair but a row with itself under other_by. The
    // table is stored in id order, so its row positions (`rowid`) order it the same way.
    for (auto const& by :
         {key, std::string(earlier ? "earlier_by => 'rowid'" : "other_by => 'rowid'")}) {
      std::size_t found = 0;
      auto const kept   = ok_rows(
        *con, "SELECT left_id, right_id, distance FROM " + join + search + ", " + by + ");");
      for (auto const& r : kept) {
        auto const d    = std::stod(r.at(2));
        auto const pair = pairs.find({r.at(0), r.at(1)});
        if (pair == pairs.end()) {
          CHECK(on_radius(d));
          continue;
        }
        ++found;
        CHECK(close(d, pair->second));
      }
      // Whatever the oracle has and this does not sits on the radius, a handful at most.
      CHECK(found + 10 >= pairs.size());
      CHECK(kept.size() <= pairs.size() + 10);
      // Counted inside the join, where the keys still apply.
      CHECK(scalar_i64(*con, "SELECT count(*) FROM " + join + search + ", " + by + ");") ==
            static_cast<std::int64_t>(kept.size()));
    }
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "a best-match join refuses what it cannot answer",
                 "[integration][gpu_execution][array][vss][kmeans][best_match]")
{
  create_two_group_table(*this, "kmb_err");
  auto const join = std::string("SELECT * FROM sirius_knn_join('kmb_err','vec','kmb_err','vec', ");
  expect_error(*con, join + "k => 2, keep => 'best');", "applies to a threshold join");
  expect_error(*con, join + "k => 2, earlier_by => 'id');", "apply to a threshold join");
  create_two_group_table(*this, "kmb_err2");
  expect_error(*con,
               "SELECT * FROM sirius_knn_join('kmb_err','vec','kmb_err2','vec', eps => 1.0, "
               "earlier_by => 'rowid');",
               "orders a self-join by row position");
  expect_error(
    *con, join + "eps => 1.0, keep => 'best', earlier_by => 'nope');", "is not a pinned column");
  expect_error(*con,
               join + "eps => 1.0, keep => 'best', earlier_by => 'id', other_by => 'id');",
               "give one of earlier_by and other_by");
  expect_error(*con, join + "eps => 1.0, keep => 'first');", "keep must be 'all' or 'best'");
}

TEST_CASE_METHOD(KMeansFixture,
                 "a keyed threshold self-join orders rows across the pin's chunks",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists][best_match]")
{
  // 260,000 rows are three chunks of a host-tier pin. A probe task's keys are its own chunk's:
  // the `id` column's chunk, or for `rowid` the chunk's first row, which has to be the pin's
  // exact count of the rows before it. Either way each pair of the self-join comes out once,
  // exactly the pairs SQL keeps with right_id < left_id.
  run_ok(
    "CREATE TABLE kmb_big AS SELECT i::BIGINT AS id, list_transform(range(32), lambda d: "
    "((hash(i * 1000 + d) % 1000)::FLOAT / 1000.0))::FLOAT[32] AS vec FROM range(260000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'kmb_big', tier => 'host', format => 'duckdb');");
  run_ok(
    "SELECT * FROM sirius_kmeans_fit('kmb_big','vec', name => 'kmb_big_c', n_clusters => 16);");
  run_ok(
    "SELECT * FROM sirius_kmeans_build_lists('kmb_big','vec','kmb_big_c', "
    "storage => 'float16');");

  // A radius that a tenth of the rows have another row within.
  std::vector<double> nearest_other;
  for (auto const& r :
       ok_rows(*con,
               "SELECT max(distance) FROM sirius_knn_join('kmb_big','vec','kmb_big','vec', "
               "metric => 'l2', k => 2, search_mode => 'approx', clustering => 'kmb_big_c', "
               "n_probes => 16) GROUP BY left_id;")) {
    nearest_other.push_back(std::stod(r.at(0)));
  }
  REQUIRE(nearest_other.size() == 260000);
  std::sort(nearest_other.begin(), nearest_other.end());
  auto const eps = nearest_other.at(nearest_other.size() / 10);
  auto const join =
    "sirius_knn_join('kmb_big','vec','kmb_big','vec', metric => 'l2', "
    "search_mode => 'approx', clustering => 'kmb_big_c', n_probes => 16, "
    "join_mode => 'threshold', eps => " +
    std::to_string(eps);
  auto const fetch = [&](const std::string& sql) {
    std::set<std::pair<std::string, std::string>> out;
    for (auto const& r : ok_rows(*con, sql)) {
      out.emplace(r.at(0), r.at(1));
    }
    return out;
  };
  auto const oracle =
    fetch("SELECT left_id, right_id FROM " + join + ") WHERE right_id < left_id;");
  REQUIRE(oracle.size() > 10000);
  for (auto const& by : {std::string("id"), std::string("rowid")}) {
    auto const once =
      fetch("SELECT left_id, right_id FROM " + join + ", earlier_by => '" + by + "');");
    CHECK(once == oracle);
    CHECK(scalar_i64(*con, "SELECT count(*) FROM " + join + ", earlier_by => '" + by + "');") ==
          static_cast<std::int64_t>(oracle.size()));
    // And the best of them per row is a row's pair with the smallest distance.
    auto const best = ok_rows(
      *con,
      "SELECT left_id, right_id FROM " + join + ", keep => 'best', earlier_by => '" + by + "');");
    std::set<std::string> lefts;
    for (auto const& pair : oracle) {
      lefts.insert(pair.first);
    }
    CHECK(best.size() == lefts.size());
    for (auto const& r : best) {
      CHECK(oracle.count({r.at(0), r.at(1)}) == 1);
    }
  }
}

TEST_CASE_METHOD(KMeansFixture,
                 "vector functions read a GPU pin made with compression requested",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  // Such a pin keeps its chunks apart from an ordinary GPU pin's, even where none of them ended
  // up compressed, and a vector column never does: no plan step takes a LIST.
  create_two_group_table(*this, "gpc_plain");
  run_ok("CREATE TABLE gpc_corpus AS SELECT * FROM gpc_plain;");
  run_ok("CREATE TABLE gpc_probe AS SELECT * FROM gpc_plain WHERE id % 40 = 0;");
  run_ok("CHECKPOINT;");

  // A random suffix, so concurrent runs of the suite do not share a plan directory.
  std::random_device entropy;
  auto const plan_dir =
    std::filesystem::temp_directory_path() /
    ("sirius-gpc-plan-" + std::to_string(entropy()) + "-" + std::to_string(entropy()));
  std::filesystem::create_directories(plan_dir);
  {
    std::ofstream plan(plan_dir / "gpc_corpus.txt");
    plan << "input -> identity\n---\ninput -> identity\n";
  }
  run_ok("SET pin_table_input_compression_plan_dir = '" + plan_dir.string() + "';");
  run_ok("SET pin_table_compression_min_batch_size_bytes = 0;");
  run_ok(
    "SELECT * FROM pin_table(name => 'gpc_corpus', tier => 'gpu', format => 'duckdb', "
    "compression => true);");
  run_ok("SELECT * FROM pin_table(name => 'gpc_probe', tier => 'gpu', format => 'duckdb');");
  std::filesystem::remove_all(plan_dir);

  CHECK(scalar_i64(*con,
                   "SELECT n_rows FROM sirius_kmeans_fit('gpc_corpus','vec', name => 'gpc_c', "
                   "n_clusters => 2);") == 400);
  auto const join = [&](const std::string& corpus) {
    return distance_multiset(*con,
                             "SELECT left_id, distance FROM sirius_knn_join('gpc_probe','vec','" +
                               corpus + "','vec', metric => 'l2', k => 3);");
  };
  auto const answer = join("gpc_corpus");
  CHECK(answer.size() == 30);
  CHECK(answer == join("gpc_plain"));
}

TEST_CASE_METHOD(KMeansFixture,
                 "a host-tier pin is read in place, row for row",
                 "[integration][gpu_execution][array][vss][kmeans]")
{
  // One row group per chunk: three chunks, the last one short.
  run_ok("SET scan_task_batch_size = 1048576;");
  run_ok(
    "CREATE TABLE khs AS SELECT i::BIGINT AS id, list_transform(range(32), lambda d: "
    "((hash(i * 1000 + d) % 1000)::FLOAT / 1000.0))::FLOAT[32] AS vec FROM range(260000) t(i);");
  run_ok(
    "CREATE TABLE khs_null AS SELECT * FROM khs WHERE id < 1000 UNION ALL "
    "SELECT 1000, NULL::FLOAT[32];");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'khs', tier => 'host', format => 'duckdb');");
  run_ok("SELECT * FROM pin_table(name => 'khs_null', tier => 'host', format => 'duckdb');");

  auto ctx = sirius::test::get_registered_sirius_context(*con);
  REQUIRE(ctx);
  auto const gpu_spaces =
    ctx->get_memory_manager().get_memory_spaces_for_tier(cucascade::memory::Tier::GPU);
  REQUIRE_FALSE(gpu_spaces.empty());
  auto& space   = *const_cast<cucascade::memory::memory_space*>(gpu_spaces.front());
  auto const mr = space.get_default_allocator();
  rmm::cuda_stream stream;
  sirius::telemetry::batch_telemetry_info const telemetry{};
  auto const values = [&](cudf::column const& vectors) {
    auto const child = cudf::lists_column_view{vectors.view()}.get_sliced_child(stream);
    std::vector<float> out(static_cast<std::size_t>(child.size()));
    REQUIRE(cudaMemcpy(out.data(),
                       child.data<float>(),
                       out.size() * sizeof(float),
                       cudaMemcpyDeviceToHost) == cudaSuccess);
    return out;
  };

  auto const* pin = ctx->get_scan_manager().find_pinned_entry("khs");
  REQUIRE(pin != nullptr);
  auto const n_chunks = sirius::vss::pinned_column_chunk_count(*pin, "vec");
  REQUIRE(n_chunks == 3);
  auto const map = sirius::vss::map_pinned_rows(*pin, "vec", 32, space, stream, mr);
  REQUIRE(map.has_value());
  REQUIRE(map->chunk_first_row.size() == n_chunks + 1);
  CHECK(map->n_rows() == 260000);
  for (std::size_t i = 0; i < n_chunks; ++i) {
    auto const first = map->chunk_first_row[i];
    auto const rows  = map->chunk_first_row[i + 1] - first;
    REQUIRE(rows > 0);
    // Rows of a chunk cross block boundaries, and the last chunk is short.
    for (auto const take : {rows / 37, rows - 1, rows}) {
      auto const pick     = sirius::vss::strided_row_sample(rows, take, 7);
      auto const in_place = sirius::vss::gather_pinned_rows(
        map->view(), first + pick.start, pick.stride, pick.count, 32, stream, mr);
      auto staged =
        sirius::vss::stage_pinned_column_chunk(*pin, "vec", i, space, stream, telemetry);
      auto const expected = sirius::vss::sample_vector_rows(staged.view, take, 7, stream, mr);
      CHECK(in_place->size() == expected->size());
      CHECK(values(*in_place) == values(*expected));
    }
  }

  // A null row leaves the column to staging.
  auto const* with_null = ctx->get_scan_manager().find_pinned_entry("khs_null");
  REQUIRE(with_null != nullptr);
  CHECK_FALSE(sirius::vss::map_pinned_rows(*with_null, "vec", 32, space, stream, mr).has_value());
}

TEST_CASE_METHOD(KMeansFixture,
                 "a join over lists built before the corpus was pinned again is refused",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  create_two_group_table(*this, "klr_corpus");
  run_ok("CREATE TABLE klr_probe AS SELECT * FROM klr_corpus WHERE id % 50 = 0;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'klr_probe', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_kmeans_fit('klr_corpus','vec', name => 'klr_c', n_clusters => 2);");
  run_ok("SELECT * FROM sirius_kmeans_build_lists('klr_corpus','vec','klr_c');");
  auto const join =
    "SELECT left_id, distance FROM sirius_knn_join('klr_probe','vec','klr_corpus','vec', "
    "search_mode => 'approx', metric => 'l2', k => 3, clustering => 'klr_c', n_probes => 2);";
  CHECK(distance_multiset(*con, join).size() == 24);

  // The lists still name the pin they were built from. This used to be noticed only while the
  // scheduler asked the join for work, where the exception ended the process. A row more, so the
  // new pin cannot pass for the old one.
  run_ok("SELECT * FROM unpin_table('klr_corpus');");
  run_ok("INSERT INTO klr_corpus VALUES (400, [50.0, 50.0, 50.0]);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'klr_corpus', tier => 'gpu', format => 'duckdb');");
  expect_error(*con, join, "has no lists over the current pin");
  CHECK(scalar_i64(*con, "SELECT count(*) FROM klr_probe;") == 8);

  run_ok("SELECT * FROM sirius_kmeans_build_lists('klr_corpus','vec','klr_c');");
  CHECK(distance_multiset(*con, join).size() == 24);
}

TEST_CASE_METHOD(KMeansFixture,
                 "lists re-scoring from the pin answer as lists keeping a copy do",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Two chunks of 1 MiB blocks, so rows the re-score reads cross block and chunk boundaries.
  run_ok("SET scan_task_batch_size = 1048576;");
  run_ok(
    "CREATE TABLE kxp_corpus AS SELECT i::BIGINT AS id, list_transform(range(32), lambda d: "
    "((hash(i * 1000 + d) % 1000)::FLOAT / 100.0))::FLOAT[32] AS vec FROM range(200000) t(i);");
  run_ok("CREATE TABLE kxp_probe AS SELECT id, vec FROM kxp_corpus WHERE id % 997 = 0;");
  run_ok("CHECKPOINT;");
  for (auto const* tier : {"host", "gpu"}) {
    run_ok(std::string("SELECT * FROM pin_table(name => 'kxp_corpus', tier => '") + tier +
           "', format => 'duckdb');");
    run_ok("SELECT * FROM pin_table(name => 'kxp_probe', tier => 'gpu', format => 'duckdb');");
    auto const pairs = [&](std::string const& sql) {
      std::set<std::pair<std::string, std::string>> out;
      for (auto const& r : ok_rows(*con, sql)) {
        out.emplace(r.at(0), r.at(1));
      }
      return out;
    };
    auto const join =
      "FROM sirius_knn_join('kxp_probe','vec','kxp_corpus','vec', metric => 'l2', "
      "k => 5, ";
    auto const exact =
      pairs(std::string("SELECT left_id, right_id ") + join + "search_mode => 'exact-gemm');");
    REQUIRE(exact.size() == 1005);
    for (auto const* storage : {"int8", "float16"}) {
      std::map<std::string, std::vector<std::vector<std::string>>> answers;
      for (auto const* copy : {"0", "1"}) {
        setenv("SIRIUS_VSS_EXACT_COPY", copy, 1);
        auto const name = std::string("kxp_") + storage + "_" + copy;
        run_ok("SELECT * FROM sirius_kmeans_fit('kxp_corpus','vec', name => '" + name +
               "', n_clusters => 16, seed => 3);");
        auto const built = ok_rows(*con,
                                   "SELECT exact_rows FROM sirius_kmeans_build_lists('kxp_corpus',"
                                   "'vec','" +
                                     name + "', storage => '" + storage + "');");
        unsetenv("SIRIUS_VSS_EXACT_COPY");
        REQUIRE(built.size() == 1);
        CHECK(built[0][0] == (std::string(copy) == "1" ? "copy" : "pin"));
        // Every cluster probed: the exact answer, whichever clustering.
        auto const sql = std::string("SELECT left_id, right_id, distance ") + join +
                         "search_mode => 'approx', clustering => '" + name + "', n_probes => 16);";
        answers[copy] = ok_rows(*con, sql);
        INFO("tier " << tier << ", storage " << storage << ", copy " << copy);
        CHECK(pairs(sql) == exact);
      }
      // The same FP32 rows, re-scored by the same kernel: the same distances to the bit.
      INFO("tier " << tier << ", storage " << storage);
      CHECK(answers["0"] == answers["1"]);
    }
    run_ok("SELECT * FROM unpin_table('kxp_corpus');");
    run_ok("SELECT * FROM unpin_table('kxp_probe');");
  }
}

TEST_CASE("lists stay off a device too small to also run a join over them",
          "[vss][kmeans][approx][lists][isolated_context]")
{
  // A 1.5 GB pool: the lists fit, but beside them less is left than a join needs. On the device,
  // a join's tasks ran out of memory nothing could free and waited on it for good.
  sirius::test::scratch_dir scratch{"kmeans_lists_headroom"};
  auto const yaml = scratch.path() / "small_pool.yaml";
  {
    std::ofstream f(yaml);
    f << "sirius:\n"
         "  topology:\n"
         "    num_gpus: 1\n"
         "  memory:\n"
         "    gpu:\n"
         "      usage_limit_bytes: 1500000000\n"
         "      reservation_limit_fraction: 1.0\n"
         "    host:\n"
         "      capacity_bytes: 4000000000\n"
         "      initial_number_pools: 4\n"
         "      pool_size: 512\n"
         "      block_size: 1048576\n"
         "  executor:\n"
         "    pipeline:\n"
         "      num_threads: 4\n"
         "    task_creator:\n"
         "      num_threads: 2\n"
         "    downgrade:\n"
         "      num_threads: 1\n"
         "      monitor_period: 10ms\n";
  }
  sirius::test::shared_test_env env(yaml);
  auto con = env.make_connection();
  ok_rows(con, "ATTACH " + scratch.file_literal("lists_headroom.db") + " AS lh;");
  ok_rows(con, "USE lh;");
  ok_rows(
    con,
    "CREATE TABLE lh_corpus AS SELECT i::BIGINT AS id, list_transform(range(32), lambda d: "
    "((hash(i * 1000 + d) % 1000)::FLOAT / 100.0))::FLOAT[32] AS vec FROM range(100000) t(i);");
  ok_rows(con, "CREATE TABLE lh_probe AS SELECT id, vec FROM lh_corpus WHERE id % 50 = 0;");
  ok_rows(con, "CHECKPOINT;");
  ok_rows(con, "SELECT * FROM pin_table(name => 'lh_corpus', tier => 'host', format => 'duckdb');");
  ok_rows(con, "SELECT * FROM pin_table(name => 'lh_probe', tier => 'host', format => 'duckdb');");
  ok_rows(con,
          "SELECT * FROM sirius_kmeans_fit('lh_corpus','vec', name => 'lh', n_clusters => 16);");
  auto const built = ok_rows(
    con, "SELECT tier FROM sirius_kmeans_build_lists('lh_corpus','vec','lh', storage => 'int8');");
  REQUIRE(built.size() == 1);
  CHECK(built[0][0] == "host");
  auto const pairs = ok_rows(con,
                             "SELECT left_id FROM sirius_knn_join('lh_probe','vec','lh_corpus',"
                             "'vec', metric => 'l2', k => 10, search_mode => 'approx', "
                             "clustering => 'lh', n_probes => 4);");
  std::set<std::string> probes;
  for (auto const& r : pairs) {
    probes.insert(r.at(0));
  }
  CHECK(pairs.size() == 20000);
  CHECK(probes.size() == 2000);
  ok_rows(con, "SELECT * FROM unpin_table('lh_corpus');");
  ok_rows(con, "SELECT * FROM unpin_table('lh_probe');");
}

TEST_CASE_METHOD(KMeansFixture,
                 "the grouped nearest-cluster pass answers as one call per cluster does",
                 "[integration][gpu_execution][array][vss][kmeans][approx][lists]")
{
  // Clusters of ~4,400 rows are too large to seed from a sample, so lossy lists search each probe
  // row's nearest cluster in full first: in one launch for every cluster, or one call per cluster.
  // 1 MiB scan batches cut the pin, and so the lists, into ~1,000-row chunks that clusters span.
  run_ok("SET scan_task_batch_size = 1048576;");
  create_lists_tables(*this, "kgs", "gpu");
  run_ok("CREATE TABLE kgs_many AS SELECT id, vec FROM kgs_corpus WHERE id % 7 = 0;");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'kgs_many', tier => 'gpu', format => 'duckdb');");
  for (auto const* storage : {"int8", "float16"}) {
    auto const name = std::string("kgs_") + storage;
    run_ok("SELECT * FROM sirius_kmeans_fit('kgs_corpus','vec', name => '" + name +
           "', n_clusters => 16, seed => 3);");
    run_ok("SELECT * FROM sirius_kmeans_build_lists('kgs_corpus','vec','" + name +
           "', storage => '" + storage + "');");
    for (auto const probes : {1, 4, 16}) {
      auto const sql =
        "SELECT left_id, right_id, distance FROM sirius_knn_join('kgs_many','vec','kgs_corpus',"
        "'vec', metric => 'l2', k => 10, search_mode => 'approx', clustering => '" +
        name + "', n_probes => " + std::to_string(probes) + ");";
      setenv("SIRIUS_VSS_GROUPED_SWEEP0", "0", 1);
      auto const per_cluster = ok_rows(*con, sql);
      unsetenv("SIRIUS_VSS_GROUPED_SWEEP0");
      auto const grouped = ok_rows(*con, sql);
      INFO("storage " << storage << ", n_probes " << probes);
      REQUIRE(grouped.size() == 10000 * 10);
      CHECK(grouped == per_cluster);
    }
  }
  run_ok("SELECT * FROM unpin_table('kgs_many');");
}

namespace {

// A clustered corpus of 32-wide rows (float in [0, 1), or bytes 0..255 as floats), stored in
// cluster order (or, with halves, as two cluster-ordered halves back to back, so a chunk holds a
// cluster as two runs), and a pinned probe table. The corpus is left unpinned for the join's own
// scan; pinned, its chunks are 256 KB batches, a chunk per row group (122,880 rows).
void create_wide_clustered_join(KMeansFixture& fixture,
                                const std::string& prefix,
                                bool bytes,
                                bool halves,
                                int n_clusters,
                                int corpus_rows,
                                int probe_rows)
{
  fixture.run_ok("SET scan_task_batch_size = 262144;");
  auto const gen = [&](const std::string& seed) {
    auto const value = "(hash(i * 1000 + d + " + seed + ") % " +
                       (bytes ? std::string("256)::FLOAT") : std::string("1000)::FLOAT / 1000.0"));
    return "list_transform(range(32), lambda d: " + value + ")::FLOAT[32]";
  };
  fixture.run_ok("CREATE TABLE " + prefix + "_raw AS SELECT i::INTEGER AS id, " + gen("0") +
                 " AS vec FROM range(" + std::to_string(corpus_rows) + ") t(i);");
  fixture.run_ok("CREATE TABLE " + prefix + "_probe AS SELECT i::INTEGER AS id, " + gen("7777777") +
                 " AS vec FROM range(" + std::to_string(probe_rows) + ") t(i);");
  fixture.run_ok("CHECKPOINT;");
  fixture.run_ok("SELECT * FROM pin_table(name => '" + prefix +
                 "_raw', tier => 'gpu', format => 'duckdb');");
  fixture.run_ok("SELECT * FROM sirius_kmeans_fit('" + prefix + "_raw','vec', name => '" + prefix +
                 "_c', n_clusters => " + std::to_string(n_clusters) + ");");
  fixture.run_ok("CREATE TABLE " + prefix + "_asg AS SELECT * FROM sirius_kmeans_assign('" +
                 prefix + "_raw','vec','" + prefix + "_c', n_probes => 1);");
  fixture.run_ok("CREATE TABLE " + prefix + "_corpus AS SELECT r.id, r.vec, a.cluster_id FROM " +
                 prefix + "_raw r JOIN " + prefix + "_asg a ON r.rowid = a.row_id ORDER BY " +
                 (halves ? "r.id % 2, a.cluster_id;" : "a.cluster_id;"));
  fixture.run_ok("CHECKPOINT;");
  fixture.run_ok("SELECT * FROM unpin_table('" + prefix + "_raw');");
  fixture.run_ok("SELECT * FROM pin_table(name => '" + prefix +
                 "_probe', tier => 'gpu', format => 'duckdb');");
}

// Probe id and k nearest distances by DuckDB's array_distance on the CPU, every stride-th probe.
std::vector<std::pair<std::string, long long>> cpu_top_k(duckdb::Connection& con,
                                                         const std::string& prefix,
                                                         int k,
                                                         int stride)
{
  return distance_multiset(
    con,
    "SELECT left_id, distance FROM (SELECT p.id AS left_id, array_distance(p.vec, c.vec) AS "
    "distance, row_number() OVER (PARTITION BY p.id ORDER BY array_distance(p.vec, c.vec)) AS rk "
    "FROM " +
      prefix + "_probe p, " + prefix + "_corpus c WHERE p.id % " + std::to_string(stride) +
      " = 0) WHERE rk <= " + std::to_string(k) + ";");
}

std::size_t distance_mismatches(std::vector<std::pair<std::string, long long>> const& a,
                                std::vector<std::pair<std::string, long long>> const& b)
{
  REQUIRE(a.size() == b.size());
  std::size_t mismatched = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    mismatched += a[i].first != b[i].first || std::llabs(a[i].second - b[i].second) > 1;
  }
  return mismatched;
}

}  // namespace

TEST_CASE_METHOD(KMeansFixture,
                 "an approximate join over a corpus without lists filters it in float16 exactly",
                 "[integration][gpu_execution][array][vss][kmeans][approx][scan_bounded]")
{
  // No cluster lists: each scanned chunk is coded to FLOAT16 on the device and filtered under each
  // row's bound, what passes re-scored from the chunk's FP32 rows. Probing every cluster the answer
  // is the exact one; probing four it is the FP32 ranked search's (SIRIUS_VSS_SCAN_BOUNDED=0) over
  // the same clusters, from the join's own scan and from a pin alike.
  auto const bytes  = GENERATE(false, true);
  auto const halves = GENERATE(false, true);
  auto const prefix =
    std::string("sbd_") + (bytes ? "byte" : "float") + (halves ? "_halves" : "_sorted");
  create_wide_clustered_join(*this, prefix, bytes, halves, 16, 250000, 200);
  auto const join = [&](int n_probes, bool scan) {
    return "SELECT left_id, distance FROM sirius_knn_join('" + prefix + "_probe','vec','" + prefix +
           "_corpus','vec', search_mode => 'approx', metric => 'l2', k => 10, clustering => '" +
           prefix + "_c', cluster_column => 'cluster_id', n_probes => " + std::to_string(n_probes) +
           (scan ? ", build_source => 'scan'" : "") + ");";
  };
  struct unset_on_exit {
    ~unset_on_exit() { ::unsetenv("SIRIUS_VSS_SCAN_BOUNDED"); }
  } unset_env;

  auto const oracle = cpu_top_k(*con, prefix, 10, 1);
  REQUIRE(oracle.size() == 200u * 10u);
  CHECK(distance_mismatches(distance_multiset(*con, join(16, true)), oracle) == 0);

  auto const bounded = distance_multiset(*con, join(4, true));
  ::setenv("SIRIUS_VSS_SCAN_BOUNDED", "0", 1);
  auto const ranked = distance_multiset(*con, join(4, true));
  ::unsetenv("SIRIUS_VSS_SCAN_BOUNDED");
  CHECK(distance_mismatches(bounded, ranked) == 0);

  run_ok("SELECT * FROM pin_table(name => '" + prefix +
         "_corpus', tier => 'gpu', format => 'duckdb');");
  // The pin holds the corpus in three chunks (the join's own scan gathers it into one), each coded,
  // filtered and re-scored while it is the staged one.
  auto const before = sirius::test::get_vector_join_prune_stats(*con);
  CHECK(distance_mismatches(distance_multiset(*con, join(4, false)), bounded) == 0);
  auto const after = sirius::test::get_vector_join_prune_stats(*con);
  CHECK(after.chunks_available - before.chunks_available > 1);
  run_ok("SELECT * FROM unpin_table('" + prefix + "_corpus');");
}

TEST_CASE_METHOD(KMeansFixture,
                 "a float16 filter over a scanned corpus that overflows its candidates stays exact",
                 "[integration][gpu_execution][array][vss][kmeans][approx][scan_bounded]")
{
  // 512 clusters of ~12 rows and k = 20: a row's nearest cluster cannot give it 20 distances, so
  // its bound stays infinite and every routed pair passes until merges lower it -- 2000 probe rows
  // over 6000 corpus rows overflow the 4M-pair candidate buffer, and the slices it replays read
  // their own staged chunk. Probing every cluster makes the answer the exact one.
  create_wide_clustered_join(*this, "sbo", false, false, 512, 6000, 2000);
  auto const oracle = cpu_top_k(*con, "sbo", 20, 10);
  REQUIRE(oracle.size() == 200u * 20u);
  auto const scanned = distance_multiset(
    *con,
    "SELECT left_id, distance FROM sirius_knn_join('sbo_probe','vec','sbo_corpus','vec', "
    "search_mode => 'approx', metric => 'l2', k => 20, clustering => 'sbo_c', cluster_column => "
    "'cluster_id', n_probes => 512, build_source => 'scan') WHERE left_id % 10 = 0;");
  CHECK(distance_mismatches(scanned, oracle) == 0);
}

TEST_CASE_METHOD(
  KMeansFixture,
  "a self-join over one scanned table reads it once and answers as two scans do",
  "[integration][gpu_execution][array][vss][kmeans][approx][scan_bounded][self_join]")
{
  // Both sides scan the same table's vector column, so the probe reads the corpus scan's batches
  // instead of a second scan and copy of its own (SIRIUS_VSS_SELF_JOIN_SHARE=0 scans twice). The
  // probe's output columns travel in the corpus batches: `tag` after the corpus's own columns and
  // the cluster column, `cluster_id` as the cluster column itself. Three row groups give the
  // corpus three chunks, each holding clusters as runs.
  create_wide_clustered_join(*this, "sjs", false, false, 16, 300000, 10);
  run_ok(
    "CREATE TABLE sjs_t AS SELECT id, vec, cluster_id, (id % 7)::INTEGER AS tag FROM sjs_corpus "
    "ORDER BY cluster_id;");
  run_ok("CHECKPOINT;");
  run_ok("SET concat_batch_bytes = 2000000;");
  struct reset_on_exit {
    KMeansFixture& fixture;
    ~reset_on_exit()
    {
      ::unsetenv("SIRIUS_VSS_SELF_JOIN_SHARE");
      fixture.con->Query("RESET concat_batch_bytes;");
    }
  } reset{*this};

  auto const join = [&](const std::string& search) {
    return "SELECT left_id, distance, left_tag, left_cluster_id, right_id FROM "
           "sirius_knn_join('sjs_t','vec','sjs_t','vec', metric => 'l2', k => 3, " +
           search +
           ", left_output_columns => ['id','tag','cluster_id'], right_output_columns => ['id'], "
           "probe_source => 'scan', build_source => 'scan');";
  };
  auto const approx = [&](int n_probes) {
    return join(
      "search_mode => 'approx', clustering => 'sjs_c', cluster_column => 'cluster_id', "
      "n_probes => " +
      std::to_string(n_probes));
  };
  std::map<std::string, std::string> cluster_of;
  for (auto const& r : ok_rows(*con, "SELECT id, cluster_id FROM sjs_t;")) {
    cluster_of[r.at(0)] = r.at(1);
  }
  // Every row's probe columns are its own row's, whichever batch they came from.
  auto const probe_columns_right = [&](std::vector<std::vector<std::string>> const& rows) {
    std::size_t wrong = 0;
    for (auto const& r : rows) {
      wrong += std::stoll(r.at(2)) != std::stoll(r.at(0)) % 7 || cluster_of.at(r.at(0)) != r.at(3);
    }
    return wrong;
  };
  auto const multiset_of = [](std::vector<std::vector<std::string>> const& rows, int stride) {
    std::vector<std::pair<std::string, long long>> out;
    for (auto const& r : rows) {
      if (std::stoll(r.at(0)) % stride == 0) {
        out.emplace_back(r.at(0), std::llround(std::stod(r.at(1)) * 1000.0));
      }
    }
    std::sort(out.begin(), out.end());
    return out;
  };
  // DuckDB's array_distance on the CPU over the whole table, every 3000th probe.
  auto const oracle = distance_multiset(
    *con,
    "SELECT left_id, distance FROM (SELECT p.id AS left_id, array_distance(p.vec, c.vec) AS "
    "distance, row_number() OVER (PARTITION BY p.id ORDER BY array_distance(p.vec, c.vec)) AS rk "
    "FROM sjs_t p, sjs_t c WHERE p.id % 3000 = 0) WHERE rk <= 3;");
  REQUIRE(oracle.size() == 100u * 3u);

  for (auto const& sql : {approx(4), approx(16), join("search_mode => 'exact'")}) {
    INFO(sql);
    auto const shared = ok_rows(*con, sql);
    REQUIRE(shared.size() == 300000u * 3u);
    CHECK(probe_columns_right(shared) == 0);
    ::setenv("SIRIUS_VSS_SELF_JOIN_SHARE", "0", 1);
    auto const separate = ok_rows(*con, sql);
    ::unsetenv("SIRIUS_VSS_SELF_JOIN_SHARE");
    CHECK(distance_mismatches(multiset_of(shared, 1), multiset_of(separate, 1)) == 0);
    if (sql != approx(4)) { CHECK(distance_mismatches(multiset_of(shared, 3000), oracle) == 0); }
  }
}
