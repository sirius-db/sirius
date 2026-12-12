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
 * @file test_gpu_execution_vector_search.cpp
 * @brief End-to-end tests for the sirius_knn_search() table function.
 *
 * sirius_knn_search is an explicit Sirius-owned surface that runs the GPU k-NN
 * search directly in its function body and exposes ANN knobs.
 *
 * Data is checkpointed before pinning: pin_table(format='duckdb') reads on-disk
 * blocks through the native scan path, so WAL-resident rows would be invisible.
 */

#include <catch.hpp>
#include <cuvs/distance/distance.hpp>
#include <duckdb/catalog/catalog.hpp>
#include <duckdb/catalog/catalog_entry/duck_table_entry.hpp>
#include <scan_manager/sirius_scan_manager.hpp>
#include <sirius_context.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <vss/cuvs_index_cache.hpp>

#include <numbers>
#include <set>
#include <string>
#include <vector>

using VectorSearchFixture = sirius::test::GpuExecutionFixture;

namespace {

// Sorted rows (each a single-column vector) from a query that must succeed. Both
// sides of a comparison sort identically, so the set equality holds regardless of
// the lexical string ordering of numeric ids.
std::vector<std::vector<std::string>> ok_col(duckdb::Connection& con, const std::string& sql)
{
  auto r = con.Query(sql);
  REQUIRE(r);
  if (r->HasError()) { UNSCOPED_INFO("query error: " << r->GetError()); }
  REQUIRE_FALSE(r->HasError());
  auto& mat = *r;
  return sirius::test::GpuExecutionFixture::collect_rows(mat, /*sort=*/true);
}

// Catalog/storage identity of catalog.main.`table`, read inside a transaction.
sirius::duckdb_table_identity table_identity(duckdb::Connection& con,
                                             const std::string& catalog,
                                             const std::string& table)
{
  sirius::duckdb_table_identity identity;
  con.BeginTransaction();
  try {
    auto& entry = duckdb::Catalog::GetEntry(*con.context,
                                            duckdb::CatalogType::TABLE_ENTRY,
                                            duckdb::Identifier(catalog),
                                            "main",
                                            duckdb::Identifier(table))
                    .Cast<duckdb::DuckTableEntry>();
    identity = {entry.oid, entry.GetStorage().GetRowGroupCollection()};
    con.Rollback();
  } catch (...) {
    con.Rollback();
    throw;
  }
  return identity;
}

// Assert a query fails, and (when given) that its error mentions `needle`.
void expect_error(duckdb::Connection& con, const std::string& sql, const std::string& needle = "")
{
  auto r = con.Query(sql);
  REQUIRE(r);
  REQUIRE(r->HasError());
  if (!needle.empty()) {
    UNSCOPED_INFO("error was: " << r->GetError());
    REQUIRE(r->GetError().find(needle) != std::string::npos);
  }
}

}  // namespace

TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - ANN (IVF-Flat) l2 matches exact top-k",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  run_ok("CREATE TABLE vs_l2 AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec FROM range(5000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_l2', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_create_ann_index('vs_l2', 'vec', metric => 'l2', n_lists => 16);");

  // Exact reference (gpu off) vs. sirius_knn_search (gpu on), id set, several k.
  auto exact_ids = [&](const std::string& q, int k) {
    con->Query("SET gpu_execution = false;");
    auto ids = ok_col(*con,
                      "SELECT id FROM vs_l2 ORDER BY array_distance(vec, " + q + ") LIMIT " +
                        std::to_string(k) + ";");
    con->Query("SET gpu_execution = true;");
    return ids;
  };
  auto search_ids = [&](const std::string& q, int k) {
    return ok_col(*con,
                  "SELECT id FROM sirius_knn_search('vs_l2', 'vec', " + q + ", k => " +
                    std::to_string(k) + ", output_columns => ['id']);");
  };

  const std::string origin = "[0.0, 0.0, 0.0]::FLOAT[3]";
  for (int k : {1, 5, 20, 100}) {
    INFO("k = " << k);
    REQUIRE(search_ids(origin, k) == exact_ids(origin, k));
  }

  // Query vector INSIDE the dataset: distance is symmetric around row 1000, so
  // an ODD k lands on complete tie-shells -> the top-k SET is unambiguous.
  const std::string interior = "[1000.0, 1000.0, 1000.0]::FLOAT[3]";
  for (int k : {1, 7, 21}) {
    INFO("interior k = " << k);
    REQUIRE(search_ids(interior, k) == exact_ids(interior, k));
  }

  run_ok("SELECT * FROM unpin_table('vs_l2');");
}

TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - ANN underfill drops padding (fused path, k <= 256)",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  // Many lists over few rows, so a single list holds far fewer than k vectors.
  // Probing few lists then underfills and cuVS pads the k slots. The result must
  // drop that padding: fewer than k rows, every id real and none repeated. A leaked
  // fused dummy maps to a list's first row, so it would show up as a repeated id.
  //
  // The lists nearest the query can be empty: on these points, which lie on one line, k-means
  // leaves some lists without vectors, and cuVS can rank such a list first even for a query that
  // is itself a data point (#1992). The search then probes more lists until it returns rows; the
  // nearest non-empty lists still hold far fewer than k vectors. vec is shifted so that the query
  // is in the middle of the data, away from its ends, where empty lists are more frequent.
  run_ok(
    "CREATE TABLE vs_uf AS SELECT i AS id, "
    "[i - 2500, i - 2500, i - 2500]::FLOAT[3] AS vec FROM range(5000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_uf', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_create_ann_index('vs_uf', 'vec', metric => 'l2', n_lists => 64);");

  constexpr int k = 200;  // <= 256 -> fused block-sort path
  std::vector<std::vector<std::string>> rows;
  int n_probes = 0;
  while (rows.empty() && n_probes < 8) {
    ++n_probes;
    rows = ok_col(*con,
                  "SELECT id FROM sirius_knn_search('vs_uf', 'vec', [0.0, 0.0, 0.0]::FLOAT[3], "
                  "k => " +
                    std::to_string(k) + ", n_probes => " + std::to_string(n_probes) +
                    ", output_columns => ['id']);");
  }
  INFO("n_probes = " << n_probes);

  REQUIRE_FALSE(rows.empty());
  REQUIRE(static_cast<int>(rows.size()) < k);  // underfill: padding was dropped

  std::set<long long> ids;
  for (auto const& row : rows) {
    long long const id = std::stoll(row[0]);
    REQUIRE(id >= 0);
    REQUIRE(id < 5000);
    ids.insert(id);
  }
  REQUIRE(ids.size() == rows.size());  // all unique: no repeated dummy id

  run_ok("SELECT * FROM unpin_table('vs_uf');");
}

TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - ANN underfill drops padding (k > 256)",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  // Two lists, probe one, ask for every row: k = n_rows > 256 takes the non-fused
  // path whose padding id is INT64_MAX. The result must drop it: fewer than k rows,
  // every id in range (an INT64_MAX would fail the range check).
  run_ok(
    "CREATE TABLE vs_uf2 AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec FROM range(5000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_uf2', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_create_ann_index('vs_uf2', 'vec', metric => 'l2', n_lists => 2);");

  constexpr int k = 5000;  // = n_rows, > 256 -> non-fused path
  auto rows       = ok_col(*con,
                     "SELECT id FROM sirius_knn_search('vs_uf2', 'vec', [0.0, 0.0, 0.0]::FLOAT[3], "
                           "k => " +
                       std::to_string(k) + ", n_probes => 1, output_columns => ['id']);");

  REQUIRE_FALSE(rows.empty());
  REQUIRE(static_cast<int>(rows.size()) < k);  // underfill: padding dropped

  for (auto const& row : rows) {
    long long const id = std::stoll(row[0]);
    REQUIRE(id >= 0);
    REQUIRE(id < 5000);
  }

  run_ok("SELECT * FROM unpin_table('vs_uf2');");
}

TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - rebuild after re-pin reflects a new nearest row",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  // The index is built from the pinned GPU snapshot, so a post-pin INSERT shows up
  // only after re-pinning and rebuilding. Insert a new nearest neighbor, re-pin,
  // rebuild, and confirm the search now returns it.
  run_ok(
    "CREATE TABLE vs_rb AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec FROM range(1000, 2000) "
    "t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_rb', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_create_ann_index('vs_rb', 'vec', metric => 'l2', n_lists => 8);");

  const std::string origin = "[0.0, 0.0, 0.0]::FLOAT[3]";
  auto search              = [&]() {
    return ok_col(*con,
                  "SELECT id FROM sirius_knn_search('vs_rb', 'vec', " + origin +
                    ", k => 1, output_columns => ['id']);");
  };

  // Data starts at id 1000, so the nearest to the origin is row 1000.
  auto before = search();
  REQUIRE(before.size() == 1);
  REQUIRE(before[0][0] == "1000");

  // A new row at the origin becomes the true nearest, but is invisible to the index
  // built from the old pin.
  run_ok("INSERT INTO vs_rb SELECT 0, [0.0, 0.0, 0.0]::FLOAT[3];");
  run_ok("CHECKPOINT;");

  // Re-pin to refresh the GPU snapshot, then rebuild the index over it.
  run_ok("SELECT * FROM unpin_table('vs_rb');");
  run_ok("SELECT * FROM pin_table(name => 'vs_rb', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_create_ann_index('vs_rb', 'vec', metric => 'l2', n_lists => 8);");

  // The rebuilt index now returns the new row as nearest.
  auto after = search();
  REQUIRE(after.size() == 1);
  REQUIRE(after[0][0] == "0");

  run_ok("SELECT * FROM unpin_table('vs_rb');");
}

TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - re-pin requires rebuilding the ANN index after DML",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  run_ok(
    "CREATE TABLE vs_repin_dml AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec "
    "FROM range(1000, 2000) t(i);");
  run_ok("CHECKPOINT;");
  std::string const pin_sql =
    "SELECT * FROM pin_table(name => 'vs_repin_dml', tier => 'gpu', format => 'duckdb');";
  std::string const build_sql =
    "SELECT * FROM sirius_create_ann_index('vs_repin_dml', 'vec', metric => 'l2', n_lists => 8);";
  std::string const args =
    "'vs_repin_dml', 'vec', [0.0, 0.0, 0.0]::FLOAT[3], k => 1, output_columns => ['id']";
  std::string const ann = "SELECT id FROM sirius_knn_search(" + args + ", n_probes => 8);";
  std::string const enn = "SELECT id FROM sirius_knn_search(" + args + ", use_index => false);";
  run_ok(pin_sql);
  run_ok(build_sql);
  REQUIRE(ok_col(*con, ann) == std::vector<std::vector<std::string>>{{"1000"}});
  run_ok("PREPARE vs_repin_search AS " + ann);
  auto const original = table_identity(*con, attach_alias, "vs_repin_dml");

  run_ok("SELECT * FROM unpin_table('vs_repin_dml');");
  std::string nearest;
  SECTION("INSERT adds a new nearest vector")
  {
    run_ok("INSERT INTO vs_repin_dml VALUES (0, [0, 0, 0]::FLOAT[3]);");
    nearest = "0";
  }
  SECTION("UPDATE changes vectors without changing the row count")
  {
    run_ok("UPDATE vs_repin_dml SET vec = [0, 0, 0]::FLOAT[3] WHERE id = 1999;");
    nearest = "1999";
  }
  run_ok("CHECKPOINT;");
  run_ok(pin_sql);
  // Even the composite catalog/storage identity is unchanged by this sequence.
  REQUIRE(original.matches(table_identity(*con, attach_alias, "vs_repin_dml")));
  // Confirm the stale index is still cached, so refusal is due to its pin snapshot.
  auto sirius_ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(sirius_ctx);
  REQUIRE(sirius_ctx->get_cuvs_index_cache().find_by_column(
            attach_alias,
            "main",
            "vs_repin_dml",
            original,
            "vec",
            cuvs::distance::DistanceType::L2SqrtExpanded) != nullptr);
  expect_error(*con, ann, "previous pin snapshot");
  expect_error(*con, "EXECUTE vs_repin_search;", "previous pin snapshot");
  REQUIRE(ok_col(*con, enn) == std::vector<std::vector<std::string>>{{nearest}});

  run_ok(build_sql);
  REQUIRE(ok_col(*con, ann) == std::vector<std::vector<std::string>>{{nearest}});
  REQUIRE(ok_col(*con, "EXECUTE vs_repin_search;") ==
          std::vector<std::vector<std::string>>{{nearest}});
  run_ok("DEALLOCATE vs_repin_search;");
  run_ok("SELECT * FROM unpin_table('vs_repin_dml');");
}

TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - explicit n_probes and distance column",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  run_ok(
    "CREATE TABLE vs_probe AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec FROM range(2000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_probe', tier => 'gpu', format => 'duckdb');");
  run_ok(
    "SELECT * FROM sirius_create_ann_index('vs_probe', 'vec', metric => 'l2', n_lists => 16);");

  const std::string origin = "[0.0, 0.0, 0.0]::FLOAT[3]";

  // n_probes == n_lists probes every list -> exact, matches the reference ids.
  con->Query("SET gpu_execution = false;");
  auto exact =
    ok_col(*con, "SELECT id FROM vs_probe ORDER BY array_distance(vec, " + origin + ") LIMIT 10;");
  con->Query("SET gpu_execution = true;");
  auto probed = ok_col(*con,
                       "SELECT id FROM sirius_knn_search('vs_probe', 'vec', " + origin +
                         ", k => 10, output_columns => ['id'], n_probes => 16);");
  REQUIRE(probed == exact);

  // The trailing distance column equals array_distance (Euclidean), within fp tol.
  // Row i=0..9 has vec=[i,i,i]; distance to origin is sqrt(3)*i.
  auto r = con->Query("SELECT distance FROM sirius_knn_search('vs_probe', 'vec', " + origin +
                      ", k => 10, output_columns => ['id']) ORDER BY distance;");
  REQUIRE(r);
  REQUIRE_FALSE(r->HasError());
  auto& mat = *r;
  REQUIRE(mat.RowCount() == 10);
  for (duckdb::idx_t i = 0; i < mat.RowCount(); i++) {
    double const d        = mat.Collection().GetValue(0, i).GetValue<double>();
    double const expected = std::numbers::sqrt3 * static_cast<double>(i);
    REQUIRE(d == Approx(expected).epsilon(1e-4).margin(1e-4));
  }

  run_ok("SELECT * FROM unpin_table('vs_probe');");
}

TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - ENN brute force over pinned table",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  run_ok(
    "CREATE TABLE vs_enn AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec FROM range(3000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_enn', tier => 'gpu', format => 'duckdb');");

  const std::string origin = "[0.0, 0.0, 0.0]::FLOAT[3]";
  con->Query("SET gpu_execution = false;");
  auto exact =
    ok_col(*con, "SELECT id FROM vs_enn ORDER BY array_distance(vec, " + origin + ") LIMIT 25;");
  con->Query("SET gpu_execution = true;");
  auto enn = ok_col(*con,
                    "SELECT id FROM sirius_knn_search('vs_enn', 'vec', " + origin +
                      ", k => 25, output_columns => ['id'], use_index => false);");
  REQUIRE(enn == exact);

  // Regression for float32 catastrophic cancellation in the L2 distance
  const std::string big_q = "[2990.0, 2990.0, 2990.0]::FLOAT[3]";
  con->Query("SET gpu_execution = false;");
  auto exact_d =
    con->Query("SELECT array_distance(vec, " + big_q + ") AS d FROM vs_enn ORDER BY d LIMIT 15;");
  REQUIRE(exact_d);
  REQUIRE_FALSE(exact_d->HasError());
  con->Query("SET gpu_execution = true;");
  auto enn_d = con->Query("SELECT distance FROM sirius_knn_search('vs_enn', 'vec', " + big_q +
                          ", k => 15, output_columns => ['id'], use_index => false) "
                          "ORDER BY distance;");
  REQUIRE(enn_d);
  REQUIRE_FALSE(enn_d->HasError());
  auto& enn_mat   = *enn_d;
  auto& exact_mat = *exact_d;
  REQUIRE(enn_mat.RowCount() == exact_mat.RowCount());
  for (duckdb::idx_t i = 0; i < enn_mat.RowCount(); i++) {
    double const got      = enn_mat.Collection().GetValue(0, i).GetValue<double>();
    double const expected = exact_mat.Collection().GetValue(0, i).GetValue<double>();
    INFO("rank " << i << " got=" << got << " expected=" << expected);
    REQUIRE(got == Approx(expected).epsilon(1e-4).margin(1e-3));
  }

  run_ok("SELECT * FROM unpin_table('vs_enn');");
}

// sirius_knn_search defaults output_columns to the pinned columns, not every
// catalog column. The search gathers straight from GPU-resident chunks, so a
// catalog-wide default is unsatisfiable on any subset pin.
TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - default output_columns on a subset-pinned table",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  run_ok(
    "CREATE TABLE vs_subset AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec, "
    "'row' || i AS payload FROM range(100) t(i);");
  run_ok("CHECKPOINT;");

  // Pin only [id, vec]: `payload` exists in the catalog but never reaches the GPU.
  run_ok(
    "SELECT * FROM pin_table(name => 'vs_subset', tier => 'gpu', format => 'duckdb', "
    "cols => ['id', 'vec']);");

  const std::string origin = "[0.0, 0.0, 0.0]::FLOAT[3]";

  // Baseline: naming only pinned columns works, so the pin itself is searchable.
  {
    auto r = con->Query("SELECT id FROM sirius_knn_search('vs_subset', 'vec', " + origin +
                        ", k => 5, output_columns => ['id'], use_index => false);");
    REQUIRE(r);
    if (r->HasError()) { UNSCOPED_INFO("explicit output_columns error: " << r->GetError()); }
    REQUIRE_FALSE(r->HasError());
    REQUIRE(r->RowCount() == 5);
  }

  // Same query with output_columns omitted: the default expands to the pinned
  // columns [id, vec] (not the catalog-wide [id, vec, payload]), so it succeeds.
  {
    auto r = con->Query("SELECT * FROM sirius_knn_search('vs_subset', 'vec', " + origin +
                        ", k => 5, use_index => false);");
    REQUIRE(r);
    if (r->HasError()) { UNSCOPED_INFO("default output_columns error: " << r->GetError()); }
    REQUIRE_FALSE(r->HasError());
  }

  run_ok("SELECT * FROM unpin_table('vs_subset');");
}

// A pinned table with zero rows has no data batches. The search must still return
// the advertised result schema (output columns + a distance column) with zero
// rows, rather than failing because there is no batch to read a column type from.
// The empty-result branch sits before the ANN/ENN dispatch, so both use_index
// modes reach it even with no ANN index built.
TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - empty pinned table returns the empty result schema",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  run_ok(
    "CREATE TABLE vs_empty AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec, "
    "'row' || i AS payload FROM range(0) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_empty', tier => 'gpu', format => 'duckdb');");

  const std::string origin = "[0.0, 0.0, 0.0]::FLOAT[3]";

  for (bool use_index : {false, true}) {
    INFO("use_index = " << use_index);
    auto r = con->Query("SELECT * FROM sirius_knn_search('vs_empty', 'vec', " + origin +
                        ", k => 5, output_columns => ['id', 'payload'], use_index => " +
                        std::string(use_index ? "true" : "false") + ");");
    REQUIRE(r);
    if (r->HasError()) { UNSCOPED_INFO("empty-table search error: " << r->GetError()); }
    REQUIRE_FALSE(r->HasError());
    // Schema is still the requested output columns plus the trailing distance.
    REQUIRE(r->GetNames().size() == 3);
    REQUIRE(r->GetNames()[0] == "id");
    REQUIRE(r->GetNames()[1] == "payload");
    REQUIRE(r->GetNames()[2] == "distance");
    REQUIRE(r->RowCount() == 0);
  }

  run_ok("SELECT * FROM unpin_table('vs_empty');");
}

// output_columns => [] is stored as an empty vector; it must be rejected as a user
// error, NOT treated like omitting the parameter (which defaults to the pinned
// columns). Probed against a fully-pinned table, where "rejected" and "expanded to
// all" actually differ.
TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - explicit empty output_columns is rejected",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  run_ok(
    "CREATE TABLE vs_empty_cols AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec, "
    "'row' || i AS payload FROM range(20) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_empty_cols', tier => 'gpu', format => 'duckdb');");

  const std::string origin = "[0.0, 0.0, 0.0]::FLOAT[3]";

  auto empty_list = con->Query("SELECT * FROM sirius_knn_search('vs_empty_cols', 'vec', " + origin +
                               ", k => 2, output_columns => []);");
  REQUIRE(empty_list);
  UNSCOPED_INFO("empty output_columns error: " << (empty_list->HasError() ? empty_list->GetError()
                                                                          : std::string("<none>")));
  // An explicitly empty list is a user error, not a request for everything: rejected
  // at bind with a typed BinderException rather than silently expanding to all columns.
  REQUIRE(empty_list->HasError());

  run_ok("SELECT * FROM unpin_table('vs_empty_cols');");
}

// An explicitly-requested column that exists in the catalog but was not pinned must
// fail at bind (typed BinderException), not deep in execution with an untyped
// internal_exception("VSS: pinned table missing column ...") after the pin is set up.
TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - explicit unpinned output column is rejected at bind",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  run_ok(
    "CREATE TABLE vs_unpinned_col AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec, "
    "'row' || i AS payload FROM range(50) t(i);");
  run_ok("CHECKPOINT;");
  // Pin only [id, vec]; 'payload' is catalog-visible but never pinned.
  run_ok(
    "SELECT * FROM pin_table(name => 'vs_unpinned_col', tier => 'gpu', format => 'duckdb', "
    "cols => ['id', 'vec']);");

  const std::string origin = "[0.0, 0.0, 0.0]::FLOAT[3]";
  auto r = con->Query("SELECT * FROM sirius_knn_search('vs_unpinned_col', 'vec', " + origin +
                      ", k => 5, output_columns => ['id', 'payload']);");
  REQUIRE(r);
  UNSCOPED_INFO(
    "unpinned output column error: " << (r->HasError() ? r->GetError() : std::string("<none>")));
  REQUIRE(r->HasError());

  run_ok("SELECT * FROM unpin_table('vs_unpinned_col');");
}

TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - cosine metric matches exact top-k",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  // theta in [0.3, ~2.9] rad (strictly < pi, so cos is 1:1 and distances are
  // distinct); phi advances by the golden angle (~137.5 deg) to spread directions.
  run_ok(
    "CREATE TABLE vs_cos AS SELECT i AS id, "
    "[sin(0.3 + i * 0.0013) * cos(i * 2.39996323), "
    " sin(0.3 + i * 0.0013) * sin(i * 2.39996323), "
    " cos(0.3 + i * 0.0013)]::FLOAT[3] AS vec "
    "FROM range(2000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_cos', tier => 'gpu', format => 'duckdb');");
  run_ok(
    "SELECT * FROM sirius_create_ann_index('vs_cos', 'vec', metric => 'cosine', n_lists => 16);");

  // Query is the +z axis: nearest by cosine is the smallest theta, i.e. ids 0,1,2,...
  // in order, tie-free -> the top-k SET is unambiguous at every k.
  const std::string q = "[0.0, 0.0, 1.0]::FLOAT[3]";
  auto exact_ids      = [&](int k) {
    con->Query("SET gpu_execution = false;");
    auto ids = ok_col(*con,
                      "SELECT id FROM vs_cos ORDER BY array_cosine_distance(vec, " + q +
                        ") LIMIT " + std::to_string(k) + ";");
    con->Query("SET gpu_execution = true;");
    return ids;
  };

  for (int k : {1, 5, 20, 100}) {
    INFO("cosine k = " << k);
    auto ann = ok_col(*con,
                      "SELECT id FROM sirius_knn_search('vs_cos', 'vec', " + q + ", k => " +
                        std::to_string(k) + ", output_columns => ['id'], metric => 'cosine');");
    REQUIRE(ann == exact_ids(k));
  }

  run_ok("SELECT * FROM unpin_table('vs_cos');");
}

TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - ENN cosine matches exact top-k",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  run_ok(
    "CREATE TABLE vs_enn_cos AS SELECT i AS id, [1.0, i, 0.0]::FLOAT[3] AS vec FROM range(2000) "
    "t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_enn_cos', tier => 'gpu', format => 'duckdb');");

  const std::string q = "[1.0, 0.0, 0.0]::FLOAT[3]";
  con->Query("SET gpu_execution = false;");
  auto exact = ok_col(
    *con, "SELECT id FROM vs_enn_cos ORDER BY array_cosine_distance(vec, " + q + ") LIMIT 5;");
  con->Query("SET gpu_execution = true;");
  auto enn =
    ok_col(*con,
           "SELECT id FROM sirius_knn_search('vs_enn_cos', 'vec', " + q +
             ", k => 5, output_columns => ['id'], metric => 'cosine', use_index => false);");
  REQUIRE(enn == exact);

  run_ok("SELECT * FROM unpin_table('vs_enn_cos');");
}

TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_create_ann_index - prepared statement rebuilds on every execution",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  run_ok(
    "CREATE TABLE vs_reexec AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec FROM range(1000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_reexec', tier => 'gpu', format => 'duckdb');");

  // Prepare once, execute twice. finished now lives in per-execution state, so each
  // execution rebuilds and returns its one success row. When the flag lived in bind
  // data (reused across executions of a prepared plan) the second execution returned
  // zero rows and skipped the rebuild.
  auto prep = con->Prepare(
    "SELECT * FROM sirius_create_ann_index('vs_reexec', 'vec', metric => 'l2', n_lists => 16);");
  REQUIRE(prep);
  if (prep->HasError()) { UNSCOPED_INFO("prepare error: " << prep->GetError()); }
  REQUIRE_FALSE(prep->HasError());

  for (int exec = 1; exec <= 2; ++exec) {
    INFO("execution #" << exec);
    // allow_stream_result = false so we get a materialized result to count rows.
    duckdb::vector<duckdb::Value> params;
    auto res = prep->Execute(params);
    REQUIRE(res);
    if (res->HasError()) { UNSCOPED_INFO("execute error: " << res->GetError()); }
    REQUIRE_FALSE(res->HasError());
    auto& mat = *res;
    REQUIRE(mat.RowCount() == 1);  // rebuilt and returned its success row
  }

  run_ok("SELECT * FROM unpin_table('vs_reexec');");
}

// A deterministic (non-OOM) failed rebuild must not destroy the existing index.
// The builder trains centroids on a single batch, so n_lists that exceeds the
// largest batch can never build even though it is within the total row count.
// We force a two-batch pin (one batch per storage row group) so the largest
// batch (122880 rows) sits strictly below a chosen n_lists that is still under
// the total, then assert the rejected rebuild left the prior index in place.
TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_create_ann_index - failed rebuild leaves the existing index in place",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  // One storage row group is 122880 rows; 200000 rows spans two. A tiny scan
  // batch target puts each row group in its own batch, so the largest batch is
  // 122880 < 150000 <= 200000 total. (scan_task_batch_size is a test-only option,
  // enabled for the C++ test binary.)
  run_ok("SET scan_task_batch_size = 1;");
  run_ok(
    "CREATE TABLE vs_badrebuild AS "
    "SELECT i AS id, [i, i, i]::FLOAT[3] AS vec FROM range(200000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_badrebuild', tier => 'gpu', format => 'duckdb');");

  // Build a valid index. Routing looks it up by identity, so we assert on that.
  run_ok(
    "SELECT * FROM sirius_create_ann_index('vs_badrebuild', 'vec', "
    "metric => 'l2', n_lists => 64);");

  // The identity's catalog is the attached database this fixture routed DDL into.
  auto catq = con->Query("SELECT current_database();");
  REQUIRE(catq);
  REQUIRE_FALSE(catq->HasError());
  auto const catalog = catq->Collection().GetValue(0, 0).ToString();
  using Metric       = cuvs::distance::DistanceType;

  auto sirius_ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(sirius_ctx);
  auto& index_cache = sirius_ctx->get_cuvs_index_cache();
  auto const oid    = table_identity(*con, catalog, "vs_badrebuild");
  {
    auto entry = index_cache.find_by_column(
      catalog, "main", "vs_badrebuild", oid, "vec", Metric::L2SqrtExpanded);
    REQUIRE(entry != nullptr);
    REQUIRE(entry->meta.n_lists == 64);
  }

  // Rebuild with n_lists above the largest batch but within the total row count.
  // This is deterministic: it cannot build regardless of free memory.
  auto bad = con->Query(
    "SELECT * FROM sirius_create_ann_index('vs_badrebuild', 'vec', "
    "metric => 'l2', n_lists => 150000);");
  REQUIRE(bad);
  REQUIRE(bad->HasError());
  INFO("rebuild error: " << bad->GetError());
  REQUIRE(bad->GetError().find("largest batch size") != std::string::npos);
  REQUIRE(bad->GetError().find("left in place") != std::string::npos);

  // The failure contract: the rebuild was rejected before any erase, so the
  // original index is unchanged, not removed.
  auto entry = index_cache.find_by_column(
    catalog, "main", "vs_badrebuild", oid, "vec", Metric::L2SqrtExpanded);
  REQUIRE(entry != nullptr);
  REQUIRE(entry->meta.n_lists == 64);

  run_ok("SELECT * FROM unpin_table('vs_badrebuild');");
  run_ok("SET scan_task_batch_size = 1048576;");
}

// A created index resolves two ways to the same entry: by its cache key (the
// routing identity, built by build_ann_index_cache_key) and by find_by_column.
// Rebuilding the same identity replaces the one entry on that key rather than
// appending a second.
TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_create_ann_index - findable by identity key",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  run_ok(
    "CREATE TABLE vs_lookup AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec FROM range(1000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_lookup', tier => 'gpu', format => 'duckdb');");

  auto catq = con->Query("SELECT current_database();");
  REQUIRE(catq);
  REQUIRE_FALSE(catq->HasError());
  auto const catalog = catq->Collection().GetValue(0, 0).ToString();
  using Metric       = cuvs::distance::DistanceType;

  auto sirius_ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(sirius_ctx);
  auto& index_cache = sirius_ctx->get_cuvs_index_cache();
  auto const oid    = table_identity(*con, catalog, "vs_lookup");

  // The cache key is the routing identity.
  auto const key =
    sirius::vss::build_ann_index_cache_key(catalog, "main", "vs_lookup", "vec", "l2");

  // The cache is shared across test cases in this process, so assert on the net
  // change this test makes rather than an absolute count.
  auto const baseline = index_cache.size();

  run_ok(
    "SELECT * FROM sirius_create_ann_index('vs_lookup', 'vec', metric => 'l2', n_lists => 16);");
  {
    auto by_key = index_cache.find(key);
    auto by_identity =
      index_cache.find_by_column(catalog, "main", "vs_lookup", oid, "vec", Metric::L2SqrtExpanded);
    REQUIRE(by_key != nullptr);
    REQUIRE(by_identity != nullptr);
    REQUIRE(by_key == by_identity);               // same entry, reached two ways
    REQUIRE(index_cache.size() == baseline + 1);  // one entry added
  }

  // Rebuilding the same identity replaces the entry on the same key (not appended).
  run_ok(
    "SELECT * FROM sirius_create_ann_index('vs_lookup', 'vec', metric => 'l2', n_lists => 16);");
  {
    auto by_key = index_cache.find(key);
    auto by_identity =
      index_cache.find_by_column(catalog, "main", "vs_lookup", oid, "vec", Metric::L2SqrtExpanded);
    REQUIRE(by_key != nullptr);
    REQUIRE(by_identity != nullptr);
    REQUIRE(by_key == by_identity);
    REQUIRE(index_cache.size() == baseline + 1);  // replaced, not appended
  }

  run_ok("SELECT * FROM unpin_table('vs_lookup');");
}

// sirius_drop_ann_index removes a built index by its (table, column, metric)
// identity: after the drop, routing can no longer find it, and a second drop is a
// no-op that reports nothing was dropped.
TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_drop_ann_index - drops a built index by metric",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  run_ok(
    "CREATE TABLE vs_drop AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec FROM range(1000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_drop', tier => 'gpu', format => 'duckdb');");

  auto catq = con->Query("SELECT current_database();");
  REQUIRE(catq);
  REQUIRE_FALSE(catq->HasError());
  auto const catalog = catq->Collection().GetValue(0, 0).ToString();
  using Metric       = cuvs::distance::DistanceType;

  auto sirius_ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(sirius_ctx);
  auto& index_cache = sirius_ctx->get_cuvs_index_cache();
  auto const oid    = table_identity(*con, catalog, "vs_drop");

  run_ok("SELECT * FROM sirius_create_ann_index('vs_drop', 'vec', metric => 'l2', n_lists => 16);");
  REQUIRE(index_cache.find_by_column(
            catalog, "main", "vs_drop", oid, "vec", Metric::L2SqrtExpanded) != nullptr);

  // Drop reports it removed one, and routing can no longer find it.
  {
    auto r = con->Query("SELECT * FROM sirius_drop_ann_index('vs_drop', 'vec', metric => 'l2');");
    REQUIRE(r);
    if (r->HasError()) { UNSCOPED_INFO("drop error: " << r->GetError()); }
    REQUIRE_FALSE(r->HasError());
    REQUIRE(r->Collection().GetValue(0, 0).GetValue<bool>());
  }
  REQUIRE(index_cache.find_by_column(
            catalog, "main", "vs_drop", oid, "vec", Metric::L2SqrtExpanded) == nullptr);

  // Dropping again is a no-op: nothing matched, so Dropped is false.
  {
    auto r = con->Query("SELECT * FROM sirius_drop_ann_index('vs_drop', 'vec', metric => 'l2');");
    REQUIRE(r);
    REQUIRE_FALSE(r->HasError());
    REQUIRE_FALSE(r->Collection().GetValue(0, 0).GetValue<bool>());
  }

  run_ok("SELECT * FROM unpin_table('vs_drop');");
}

// sirius_drop_ann_index with no metric removes every index on the column. Build an
// l2 and a cosine index on the same column, then a single metric-less drop clears
// both.
TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_drop_ann_index - no metric drops every index on the column",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  run_ok(
    "CREATE TABLE vs_drop_all AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec FROM range(1000) "
    "t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_drop_all', tier => 'gpu', format => 'duckdb');");

  auto catq = con->Query("SELECT current_database();");
  REQUIRE(catq);
  REQUIRE_FALSE(catq->HasError());
  auto const catalog = catq->Collection().GetValue(0, 0).ToString();
  using Metric       = cuvs::distance::DistanceType;

  auto sirius_ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(sirius_ctx);
  auto& index_cache = sirius_ctx->get_cuvs_index_cache();
  auto const oid    = table_identity(*con, catalog, "vs_drop_all");

  run_ok(
    "SELECT * FROM sirius_create_ann_index('vs_drop_all', 'vec', metric => 'l2', n_lists => 16);");
  run_ok(
    "SELECT * FROM sirius_create_ann_index('vs_drop_all', 'vec', metric => 'cosine', "
    "n_lists => 16);");
  REQUIRE(index_cache.find_by_column(
            catalog, "main", "vs_drop_all", oid, "vec", Metric::L2SqrtExpanded) != nullptr);
  REQUIRE(index_cache.find_by_column(
            catalog, "main", "vs_drop_all", oid, "vec", Metric::CosineExpanded) != nullptr);

  // One metric-less drop clears both indexes on the column.
  {
    auto r = con->Query("SELECT * FROM sirius_drop_ann_index('vs_drop_all', 'vec');");
    REQUIRE(r);
    if (r->HasError()) { UNSCOPED_INFO("drop-all error: " << r->GetError()); }
    REQUIRE_FALSE(r->HasError());
    REQUIRE(r->Collection().GetValue(0, 0).GetValue<bool>());
  }
  REQUIRE(index_cache.find_by_column(
            catalog, "main", "vs_drop_all", oid, "vec", Metric::L2SqrtExpanded) == nullptr);
  REQUIRE(index_cache.find_by_column(
            catalog, "main", "vs_drop_all", oid, "vec", Metric::CosineExpanded) == nullptr);

  run_ok("SELECT * FROM unpin_table('vs_drop_all');");
}

TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - output schema (default all, subset, order, k>rows)",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  run_ok(
    "CREATE TABLE vs_schema AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec FROM range(5) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_schema', tier => 'gpu', format => 'duckdb');");
  run_ok(
    "SELECT * FROM sirius_create_ann_index('vs_schema', 'vec', metric => 'l2', n_lists => 4);");

  const std::string origin = "[0.0, 0.0, 0.0]::FLOAT[3]";

  SECTION("omitted output_columns => all base columns + trailing distance")
  {
    auto r =
      con->Query("SELECT * FROM sirius_knn_search('vs_schema', 'vec', " + origin + ", k => 3);");
    REQUIRE(r);
    REQUIRE_FALSE(r->HasError());
    REQUIRE(r->GetNames().size() == 3);
    REQUIRE(r->GetNames()[0] == "id");
    REQUIRE(r->GetNames()[1] == "vec");
    REQUIRE(r->GetNames()[2] == "distance");
    REQUIRE(r->RowCount() == 3);
  }

  SECTION("subset + explicit order is honored, distance appended last")
  {
    auto r = con->Query("SELECT * FROM sirius_knn_search('vs_schema', 'vec', " + origin +
                        ", k => 3, output_columns => ['vec', 'id']);");
    REQUIRE(r);
    REQUIRE_FALSE(r->HasError());
    REQUIRE(r->GetNames().size() == 3);
    REQUIRE(r->GetNames()[0] == "vec");
    REQUIRE(r->GetNames()[1] == "id");
    REQUIRE(r->GetNames()[2] == "distance");
  }

  SECTION("k larger than the table clamps to the row count")
  {
    auto r = con->Query("SELECT id FROM sirius_knn_search('vs_schema', 'vec', " + origin +
                        ", k => 100, output_columns => ['id']);");
    REQUIRE(r);
    REQUIRE_FALSE(r->HasError());
    REQUIRE(r->RowCount() == 5);
  }

  run_ok("SELECT * FROM unpin_table('vs_schema');");
}

TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - error handling",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  run_ok("CREATE TABLE vs_err AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec FROM range(100) t(i);");
  run_ok("CHECKPOINT;");

  const std::string origin = "[0.0, 0.0, 0.0]::FLOAT[3]";

  SECTION("bind errors (raised before execution)")
  {
    // Search requires a GPU-pinned table, checked first at bind; pin so the
    // remaining bind validations below are reached.
    run_ok("SELECT * FROM pin_table(name => 'vs_err', tier => 'gpu', format => 'duckdb');");
    // Dimensionality mismatch: query is FLOAT[2] but the column is FLOAT[3].
    expect_error(*con,
                 "SELECT * FROM sirius_knn_search('vs_err', 'vec', [0.0, 0.0]::FLOAT[2], "
                 "output_columns => ['id']);",
                 "FLOAT[3]");
    // Unknown output column.
    expect_error(*con,
                 "SELECT * FROM sirius_knn_search('vs_err', 'vec', " + origin +
                   ", output_columns => ['nope']);",
                 "not found");
    // Vector column is not a FLOAT[N] array.
    expect_error(
      *con,
      "SELECT * FROM sirius_knn_search('vs_err', 'id', " + origin + ", output_columns => ['id']);",
      "FLOAT[N]");
    // k must be >= 1.
    expect_error(*con,
                 "SELECT * FROM sirius_knn_search('vs_err', 'vec', " + origin +
                   ", k => 0, output_columns => ['id']);",
                 "k must be");
    // n_probes must be >= 0.
    expect_error(*con,
                 "SELECT * FROM sirius_knn_search('vs_err', 'vec', " + origin +
                   ", n_probes => -1, output_columns => ['id']);",
                 "n_probes must be");
    // Invalid metric.
    expect_error(*con,
                 "SELECT * FROM sirius_knn_search('vs_err', 'vec', " + origin +
                   ", output_columns => ['id'], metric => 'bogus');",
                 "metric must be");
    // cuVS bug, remove this once it's fixed.
    expect_error(*con,
                 "SELECT * FROM sirius_knn_search('vs_err', 'vec', " + origin +
                   ", k => 300, output_columns => ['id'], metric => 'cosine');",
                 "k > 256");
    // Only ivf_flat is supported as an index type today.
    expect_error(*con,
                 "SELECT * FROM sirius_knn_search('vs_err', 'vec', " + origin +
                   ", output_columns => ['id'], index_type => 'bogus');",
                 "unsupported index_type");
    run_ok("SELECT * FROM unpin_table('vs_err');");
  }

  SECTION("execution errors")
  {
    // Table not pinned -> both ANN and ENN require a GPU-pinned table today.
    expect_error(*con,
                 "SELECT * FROM sirius_knn_search('vs_err', 'vec', " + origin +
                   ", output_columns => ['id'], use_index => false);",
                 "must be pinned");

    // Pinned but no ANN index built, use_index defaults true -> clear error.
    run_ok("SELECT * FROM pin_table(name => 'vs_err', tier => 'gpu', format => 'duckdb');");
    expect_error(
      *con,
      "SELECT * FROM sirius_knn_search('vs_err', 'vec', " + origin + ", output_columns => ['id']);",
      "no ANN index");
    run_ok("SELECT * FROM unpin_table('vs_err');");
  }
}

TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - multi-chunk pinned table (ANN + ENN)",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  // A pinned chunk == one coalesced DuckDB row group, and row groups are
  // hard-capped at 122880 rows, so >122880 rows guarantees >=2 row groups.
  //
  // The vector values are a permutation of the row order (v = 7*i mod N, a bijection
  // since gcd(7,N)==1), not [i,i,i]. That scatters the small-magnitude vectors
  // (v near 0) across every chunk, so an origin query's nearest neighbors land in
  // multiple chunks -> the ANN cross-chunk gather (gather_pinned_by_global_index's
  // base-offset null-coalesce) actually fires. With plain [i,i,i] the nearest rows
  // all sit in chunk 0, and an interior query at a high row id would hit float32
  // catastrophic cancellation in the ANN path's Expanded L2.
  constexpr int kRows = 200000;  // > 122880 => 2 row groups => 2 pinned chunks
  constexpr int kMod  = 200000;  // gcd(7, 200000) == 1, so v = 7*i mod kMod is a bijection
  run_ok(
    "CREATE TABLE vs_mc AS SELECT i AS id, [v, v, v]::FLOAT[3] AS vec FROM "
    "(SELECT i, (i * 7) % " +
    std::to_string(kMod) + " AS v FROM range(" + std::to_string(kRows) + ") t(i));");
  run_ok("CHECKPOINT;");

  // 4 KiB cap << one row group's decoded bytes, so every row group is its own chunk.
  // Restore the default (512 MiB) before searching, the chunk layout is baked into
  // the pinned entry at pin time; later reads don't re-batch.
  run_ok("SET scan_task_batch_size = 4096;");
  run_ok("SELECT * FROM pin_table(name => 'vs_mc', tier => 'gpu', format => 'duckdb');");
  run_ok("SET scan_task_batch_size = 536870912;");

  // Assert the pin really produced >1 chunk, so this test can never silently
  // degrade into the single-chunk case.
  {
    auto sirius_ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
    REQUIRE(sirius_ctx != nullptr);
    auto const& mgr = sirius_ctx->get_scan_manager();
    auto entry      = mgr.find_pinned_entry_for_duckdb_table(
      attach_alias, "main", "vs_mc", table_identity(*con, attach_alias, "vs_mc"));
    REQUIRE(entry != nullptr);
    auto it = entry->data_batches_by_column.find("vec");
    REQUIRE(it != entry->data_batches_by_column.end());
    INFO("vec chunk count = " << it->second.size());
    REQUIRE(it->second.size() > 1);
  }

  run_ok("SELECT * FROM sirius_create_ann_index('vs_mc', 'vec', metric => 'l2', n_lists => 16);");

  const std::string origin = "[0.0, 0.0, 0.0]::FLOAT[3]";
  auto exact_ids           = [&](int k) {
    con->Query("SET gpu_execution = false;");
    auto ids = ok_col(*con,
                      "SELECT id FROM vs_mc ORDER BY array_distance(vec, " + origin + ") LIMIT " +
                        std::to_string(k) + ";");
    con->Query("SET gpu_execution = true;");
    return ids;
  };

  // k >= 4 already pulls neighbors out of a later chunk (the permutation places the
  // 4th-nearest vector past the row-group boundary), so the cross-chunk gather runs.
  const std::vector<int> ks{1, 5, 50, 500};

  SECTION("ENN matches exact across chunks")
  {
    for (int k : ks) {
      INFO("ENN k=" << k);
      auto enn = ok_col(*con,
                        "SELECT id FROM sirius_knn_search('vs_mc', 'vec', " + origin + ", k => " +
                          std::to_string(k) + ", output_columns => ['id'], use_index => false);");
      REQUIRE(enn == exact_ids(k));
    }
  }

  SECTION("ANN (IVF-Flat, all lists probed) matches exact across chunks")
  {
    // n_probes == n_lists probes every list -> exact, so it must match the oracle;
    // this is the path that tags global ids at build and gathers them across chunks.
    for (int k : ks) {
      INFO("ANN k=" << k);
      auto ann = ok_col(*con,
                        "SELECT id FROM sirius_knn_search('vs_mc', 'vec', " + origin + ", k => " +
                          std::to_string(k) + ", output_columns => ['id'], n_probes => 16);");
      REQUIRE(ann == exact_ids(k));
    }
  }

  run_ok("SELECT * FROM unpin_table('vs_mc');");
}

TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_create_ann_index - error handling and default n_lists",
                 "[integration][gpu_execution][array][vss][vector_search]")
{
  run_ok(
    "CREATE TABLE idx_err AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec FROM range(400) t(i);");
  run_ok("CHECKPOINT;");

  SECTION("bind errors (raised before execution)")
  {
    // A NULL positional (arity is fixed at 2, so a short call is a bind error in
    // DuckDB itself; a NULL arg is what reaches our own check).
    expect_error(*con,
                 "SELECT * FROM sirius_create_ann_index(NULL, 'vec');",
                 "two non-NULL positional arguments");
    // Unsupported index_type.
    expect_error(*con,
                 "SELECT * FROM sirius_create_ann_index('idx_err', 'vec', index_type => 'hnsw');",
                 "only 'ivf_flat'");
    // Invalid metric.
    expect_error(*con,
                 "SELECT * FROM sirius_create_ann_index('idx_err', 'vec', metric => 'bogus');",
                 "metric must be");
    // Negative n_lists.
    expect_error(*con,
                 "SELECT * FROM sirius_create_ann_index('idx_err', 'vec', n_lists => -1);",
                 "n_lists must be");
  }

  SECTION("execution errors")
  {
    // Column resolution happens (from the catalog) before the pin check, so these
    // fire without pinning first.
    expect_error(*con, "SELECT * FROM sirius_create_ann_index('idx_err', 'nope');", "not found");
    // Column is not a FLOAT[N] array.
    expect_error(*con, "SELECT * FROM sirius_create_ann_index('idx_err', 'id');", "FLOAT[N]");
    // Table not pinned on the GPU tier.
    expect_error(
      *con, "SELECT * FROM sirius_create_ann_index('idx_err', 'vec');", "must be pinned");
  }

  SECTION("omitted n_lists picks a default and the index still serves a search")
  {
    run_ok("SELECT * FROM pin_table(name => 'idx_err', tier => 'gpu', format => 'duckdb');");
    // default_ivf_n_lists chooses the list count; the build must succeed.
    run_ok("SELECT * FROM sirius_create_ann_index('idx_err', 'vec', metric => 'l2');");

    // n_probes large enough to probe every default list -> exact top-k.
    con->Query("SET gpu_execution = false;");
    auto exact = ok_col(
      *con,
      "SELECT id FROM idx_err ORDER BY array_distance(vec, [0.0,0.0,0.0]::FLOAT[3]) LIMIT 5;");
    con->Query("SET gpu_execution = true;");
    auto got = ok_col(*con,
                      "SELECT id FROM sirius_knn_search('idx_err', 'vec', [0.0,0.0,0.0]::FLOAT[3],"
                      " k => 5, output_columns => ['id'], n_probes => 1000000);");
    REQUIRE(got == exact);

    run_ok("SELECT * FROM unpin_table('idx_err');");
  }
}

// A returned row (the neighbor) whose output column is NULL must come back NULL, not filled in with
// value gathered from the wrong row.
TEST_CASE_METHOD(VectorSearchFixture,
                 "ANN search returns NULL for a neighbor whose output column is NULL",
                 "[integration][gpu_execution][vss][vector_search]")
{
  run_ok(
    "CREATE TABLE vs_null AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec, "
    "CASE WHEN i = 50000 THEN NULL ELSE 'row' || i END AS payload FROM range(245760) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SET scan_task_batch_size = 4096;");
  run_ok("SELECT * FROM pin_table(name => 'vs_null', tier => 'gpu', format => 'duckdb');");
  run_ok("SET scan_task_batch_size = 536870912;");
  run_ok("SELECT * FROM sirius_create_ann_index('vs_null', 'vec', metric => 'l2', n_lists => 16);");

  // Row 50000 lives in chunk 0 and its payload is NULL. Chunk 1 must not contribute a
  // value for it (global 50000 - base 122880 = -72880 is NOT a row of chunk 1).
  auto r = con->Query(
    "SELECT id, payload FROM sirius_knn_search('vs_null', 'vec', "
    "[50000.0, 50000.0, 50000.0]::FLOAT[3], k => 1, output_columns => ['id', 'payload'], "
    "n_probes => 16);");
  REQUIRE(r);
  REQUIRE_FALSE(r->HasError());
  auto& mat = *r;
  REQUIRE(mat.RowCount() == 1);
  REQUIRE(mat.Collection().GetValue(0, 0).GetValue<int64_t>() == 50000);
  INFO("payload was: " << mat.Collection().GetValue(1, 0).ToString());
  REQUIRE(mat.Collection().GetValue(1, 0).IsNull());

  run_ok("SELECT * FROM unpin_table('vs_null');");
}

// Pinning narrows each batch to its own value range, so the same output column can end up stored
// at different widths across batches (here INT8 in batch 0, INT32 in batch 1 for a BIGINT column).
// The search must widen every batch back to the native type before batches meet, or the cross-batch
// combine (ANN copy_if_else, ENN merge) fails on the type mismatch.
TEST_CASE_METHOD(VectorSearchFixture,
                 "search widens output columns narrowed to different carriers per batch",
                 "[integration][gpu_execution][vss][vector_search]")
{
  // batch 0 (i < 122880): val in [0, 99]         -> narrowed to INT8
  // batch 1 (i >= 122880): val in [122880, ...]  -> narrowed to INT32
  run_ok(
    "CREATE TABLE vs_carrier AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec, "
    "(CASE WHEN i < 122880 THEN i % 100 ELSE i END)::BIGINT AS val FROM range(245760) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SET scan_task_batch_size = 4096;");
  run_ok("SELECT * FROM pin_table(name => 'vs_carrier', tier => 'gpu', format => 'duckdb');");
  run_ok("SET scan_task_batch_size = 536870912;");
  run_ok(
    "SELECT * FROM sirius_create_ann_index('vs_carrier', 'vec', metric => 'l2', n_lists => 16);");

  const std::string origin = "[0.0, 0.0, 0.0]::FLOAT[3]";
  // The three nearest rows are ids 0, 1, 2, all in batch 0, so val is 0, 1, 2.
  auto ann = ok_col(*con,
                    "SELECT val FROM sirius_knn_search('vs_carrier', 'vec', " + origin +
                      ", k => 3, output_columns => ['id', 'val'], n_probes => 16);");
  CHECK(ann == std::vector<std::vector<std::string>>{{"0"}, {"1"}, {"2"}});

  // Same root cause on the ENN path (cudf::merge across batches).
  auto enn = ok_col(*con,
                    "SELECT val FROM sirius_knn_search('vs_carrier', 'vec', " + origin +
                      ", k => 3, output_columns => ['id', 'val'], use_index => false);");
  CHECK(enn == std::vector<std::vector<std::string>>{{"0"}, {"1"}, {"2"}});

  run_ok("SELECT * FROM unpin_table('vs_carrier');");
}

// A DATE output column is stored narrowed to a small integer at pin time, even in a single batch.
// Without restoring it to the native type, the host reader asks for an unimplemented
// SMALLINT -> DATE cast and the query fails. The search must widen it back to DATE.
TEST_CASE_METHOD(VectorSearchFixture,
                 "search restores a DATE output column narrowed at pin time",
                 "[integration][gpu_execution][vss][vector_search]")
{
  // Dates close together, so their epoch days fit INT16 and pin narrows the column to it.
  run_ok(
    "CREATE TABLE vs_date AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec, "
    "DATE '2000-01-01' + i::INTEGER AS d FROM range(5000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_date', tier => 'gpu', format => 'duckdb');");
  run_ok("SELECT * FROM sirius_create_ann_index('vs_date', 'vec', metric => 'l2', n_lists => 16);");

  const std::string origin = "[0.0, 0.0, 0.0]::FLOAT[3]";
  // Nearest row is id 0, whose date is 2000-01-01.
  auto ann = ok_col(*con,
                    "SELECT d FROM sirius_knn_search('vs_date', 'vec', " + origin +
                      ", k => 1, output_columns => ['id', 'd'], n_probes => 16);");
  CHECK(ann == std::vector<std::vector<std::string>>{{"2000-01-01"}});

  auto enn = ok_col(*con,
                    "SELECT d FROM sirius_knn_search('vs_date', 'vec', " + origin +
                      ", k => 1, output_columns => ['id', 'd'], use_index => false);");
  CHECK(enn == std::vector<std::vector<std::string>>{{"2000-01-01"}});

  run_ok("SELECT * FROM unpin_table('vs_date');");
}

// Pin and unpin don't rebind a prepared query, so a pin can lose a column between PREPARE and
// EXECUTE. That is a user mistake and must surface as a user-facing error, not an internal one.
TEST_CASE_METHOD(VectorSearchFixture,
                 "search reports a pin that changed after bind as a user-facing error",
                 "[integration][gpu_execution][vss][vector_search]")
{
  run_ok(
    "CREATE TABLE vs_stale AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec, "
    "'row' || i AS payload FROM range(100) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_stale', tier => 'gpu', format => 'duckdb');");
  run_ok(
    "PREPARE s AS SELECT id, payload FROM sirius_knn_search('vs_stale', 'vec', "
    "[0.0, 0.0, 0.0]::FLOAT[3], k => 1, output_columns => ['id', 'payload'], use_index => false);");

  // Re-pin without payload, so the prepared query's output column is no longer in the pin.
  run_ok("SELECT * FROM unpin_table('vs_stale');");
  run_ok(
    "SELECT * FROM pin_table(name => 'vs_stale', tier => 'gpu', format => 'duckdb', "
    "cols => ['id', 'vec']);");

  auto r = con->Query("EXECUTE s;");
  REQUIRE(r);
  REQUIRE(r->HasError());
  INFO("error was: " << r->GetError());
  REQUIRE(r->GetErrorType() == duckdb::ExceptionType::INVALID_INPUT);

  run_ok("SELECT * FROM unpin_table('vs_stale');");
}

TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - prepared search rejects a replaced table",
                 "[integration][gpu_execution][vss][vector_search]")
{
  auto const use_index = GENERATE(false, true);
  INFO("use_index = " << use_index);
  run_ok(
    "CREATE TABLE vs_prepared_identity AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec "
    "FROM range(2000) t(i);");
  run_ok("CHECKPOINT;");
  auto pin_and_index = [&] {
    run_ok(
      "SELECT * FROM pin_table(name => 'vs_prepared_identity', tier => 'gpu', "
      "format => 'duckdb');");
    if (use_index) {
      run_ok(
        "SELECT * FROM sirius_create_ann_index('vs_prepared_identity', 'vec', "
        "metric => 'l2', n_lists => 16);");
    }
  };
  pin_and_index();
  std::string const search =
    "SELECT id FROM sirius_knn_search('vs_prepared_identity', 'vec', "
    "[0.0, 0.0, 0.0]::FLOAT[3], k => 1, output_columns => ['id'], n_probes => 16, "
    "use_index => " +
    std::string(use_index ? "true" : "false") + ");";
  run_ok("PREPARE vs_identity_search AS " + search);
  REQUIRE(ok_col(*con, "EXECUTE vs_identity_search;") ==
          std::vector<std::vector<std::string>>{{"0"}});
  REQUIRE(ok_col(*con, "EXECUTE vs_identity_search;") ==
          std::vector<std::vector<std::string>>{{"0"}});

  // Keep the old storage alive, as an older transaction can. An expired weak
  // reference must not accidentally hide the stale bind-data/cache-key bug.
  auto const original = table_identity(*con, attach_alias, "vs_prepared_identity");
  auto old_storage    = original.row_groups.lock();
  REQUIRE(old_storage);
  bool dropped_only = false;
  SECTION("PREPARE then DROP and CREATE then EXECUTE")
  {
    run_ok("DROP TABLE vs_prepared_identity;");
    run_ok(
      "CREATE TABLE vs_prepared_identity AS SELECT i AS id, "
      "[2000 - i, 0, 0]::FLOAT[3] AS vec FROM range(2000) t(i);");
  }
  SECTION("PREPARE then same-type ALTER then EXECUTE")
  {
    run_ok(
      "ALTER TABLE vs_prepared_identity ALTER COLUMN vec TYPE FLOAT[3] "
      "USING [2000 - id, 0, 0]::FLOAT[3];");
  }
  SECTION("PREPARE then DROP then EXECUTE")
  {
    run_ok("DROP TABLE vs_prepared_identity;");
    dropped_only = true;
  }

  // The old pin (and ANN index, when enabled) is deliberately still present
  // and still matches the prepared identity. Execution must consult the catalog.
  auto sirius_ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(sirius_ctx);
  REQUIRE(sirius_ctx->get_scan_manager().find_pinned_entry_for_duckdb_table(
            attach_alias, "main", "vs_prepared_identity", original) != nullptr);
  expect_error(*con,
               "EXECUTE vs_identity_search;",
               dropped_only ? "does not exist" : "changed since the query was bound");

  run_ok("SELECT * FROM unpin_table('vs_prepared_identity');");
  if (!dropped_only) {
    run_ok("CHECKPOINT;");
    pin_and_index();
    // Re-pinning cannot update a prepared query's bound schema/identity.
    expect_error(*con, "EXECUTE vs_identity_search;", "changed since the query was bound");
    run_ok("PREPARE vs_identity_search AS " + search);
    REQUIRE(ok_col(*con, "EXECUTE vs_identity_search;") ==
            std::vector<std::vector<std::string>>{{"1999"}});
    run_ok("SELECT * FROM unpin_table('vs_prepared_identity');");
  }
  run_ok("DEALLOCATE vs_identity_search;");
}

// Re-pinning a recreated table without rebuilding its ANN index leaves the index
// holding the dropped table's vectors and row positions. The search must refuse.
TEST_CASE_METHOD(VectorSearchFixture,
                 "sirius_knn_search - ANN refuses an index built before a recreate or ALTER",
                 "[integration][gpu_execution][vss][vector_search]")
{
  const std::string origin = "[0.0, 0.0, 0.0]::FLOAT[3]";
  const std::string knn = "SELECT id FROM sirius_knn_search('vs_idx_recreate', 'vec', " + origin +
                          ", k => 5, output_columns => ['id'], n_probes => 16);";
  // Exact top-5 over whatever the table currently holds, computed on the CPU.
  auto exact_ids = [&] {
    con->Query("SET gpu_execution = false;");
    auto ids = ok_col(
      *con, "SELECT id FROM vs_idx_recreate ORDER BY array_distance(vec, " + origin + ") LIMIT 5;");
    con->Query("SET gpu_execution = true;");
    return ids;
  };

  run_ok(
    "CREATE TABLE vs_idx_recreate AS SELECT i AS id, [i, i, i]::FLOAT[3] AS vec "
    "FROM range(2000) t(i);");
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_idx_recreate', tier => 'gpu', format => 'duckdb');");
  run_ok(
    "SELECT * FROM sirius_create_ann_index('vs_idx_recreate', 'vec', metric => 'l2', "
    "n_lists => 16);");
  // Baseline: the index serves the incarnation it was built on.
  REQUIRE(ok_col(*con, knn) == exact_ids());

  // Same row count and shape, different vectors: nothing but the table identity
  // separates the two. The index is deliberately left as it was.
  run_ok("SELECT * FROM unpin_table('vs_idx_recreate');");
  SECTION("DROP and CREATE changes the catalog identity")
  {
    run_ok("DROP TABLE vs_idx_recreate;");
    run_ok(
      "CREATE TABLE vs_idx_recreate AS SELECT i AS id, [2000 - i, 0, 0]::FLOAT[3] AS vec "
      "FROM range(2000) t(i);");
  }
  SECTION("same-type ALTER changes the storage identity")
  {
    run_ok(
      "ALTER TABLE vs_idx_recreate ALTER COLUMN vec TYPE FLOAT[3] "
      "USING [2000 - id, 0, 0]::FLOAT[3];");
  }
  run_ok("CHECKPOINT;");
  run_ok("SELECT * FROM pin_table(name => 'vs_idx_recreate', tier => 'gpu', format => 'duckdb');");

  expect_error(*con, knn, "previous incarnation");

  // Rebuilding the index restores the search, now over the new incarnation's vectors.
  run_ok(
    "SELECT * FROM sirius_create_ann_index('vs_idx_recreate', 'vec', metric => 'l2', "
    "n_lists => 16);");
  REQUIRE(ok_col(*con, knn) == exact_ids());

  run_ok("SELECT * FROM unpin_table('vs_idx_recreate');");
}
