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

// GPU-vs-CPU correctness for NULL keys in joins (issue #1095): equi-joins never
// match NULL keys (NULL != NULL), NULL-padding for LEFT/RIGHT/FULL OUTER, and
// NULL handling in SEMI/ANTI (EXISTS / NOT EXISTS) and MARK (IN) joins.
//
// Every query goes through the shared file-backed GpuExecutionFixture, which
// runs it once on the GPU (asserting a real GPU execution with no fallback) and
// once on DuckDB CPU, then compares the results (order-insensitive).

#include <catch.hpp>
#include <duckdb.hpp>
#include <operator/mgpu_test_utils.hpp>
#include <utils/gpu_execution_fixture.hpp>
#include <utils/log_test_utils.hpp>

#include <algorithm>
#include <cstdint>
#include <string>
#include <vector>

namespace {

// Two tables with NULL keys on both sides, plus duplicate keys (10 on the left,
// 20 on the right) so match multiplicity is exercised, and non-overlapping keys
// (left 30, right 40) so each side has an unmatched non-NULL row.
class JoinNullFixture : public sirius::test::GpuExecutionFixture {
 public:
  JoinNullFixture()
  {
    run_ok("CREATE TABLE l (id INTEGER, k INTEGER);");
    run_ok("CREATE TABLE r (id INTEGER, k INTEGER);");
    run_ok("INSERT INTO l VALUES (1, 10), (2, 20), (3, NULL), (4, 30), (5, 10);");
    run_ok("INSERT INTO r VALUES (1, 10), (2, 20), (3, 20), (4, NULL), (5, 40);");
    run_ok("CHECKPOINT;");
  }
};

}  // namespace

TEST_CASE_METHOD(JoinNullFixture,
                 "gpu_execution INNER join does not match NULL keys",
                 "[integration][gpu_execution][join][nulls]")
{
  // NULL = NULL is UNKNOWN, so rows with a NULL key (l.3, r.4) never join.
  compare_gpu_vs_cpu("SELECT l.id AS lid, r.id AS rid FROM l JOIN r ON l.k = r.k");
  // Explicit: a NULL-keyed left row joins nothing.
  compare_gpu_vs_cpu("SELECT l.id FROM l JOIN r ON l.k = r.k WHERE l.k IS NULL");
}

TEST_CASE_METHOD(JoinNullFixture,
                 "gpu_execution LEFT join NULL-pads unmatched (including NULL-key) rows",
                 "[integration][gpu_execution][join][nulls]")
{
  compare_gpu_vs_cpu("SELECT l.id AS lid, r.id AS rid FROM l LEFT JOIN r ON l.k = r.k");
}

TEST_CASE_METHOD(JoinNullFixture,
                 "gpu_execution RIGHT join NULL-pads unmatched (including NULL-key) rows",
                 "[integration][gpu_execution][join][nulls]")
{
  compare_gpu_vs_cpu("SELECT l.id AS lid, r.id AS rid FROM l RIGHT JOIN r ON l.k = r.k");
}

TEST_CASE_METHOD(JoinNullFixture,
                 "gpu_execution FULL OUTER join NULL-pads both sides",
                 "[integration][gpu_execution][join][nulls]")
{
  compare_gpu_vs_cpu("SELECT l.id AS lid, r.id AS rid FROM l FULL OUTER JOIN r ON l.k = r.k");
}

TEST_CASE_METHOD(JoinNullFixture,
                 "gpu_execution SEMI / ANTI join (EXISTS / NOT EXISTS) with NULL keys",
                 "[integration][gpu_execution][join][nulls]")
{
  // EXISTS/NOT EXISTS use the join key equality (NULL != NULL), so the NULL-key
  // left row is absent from SEMI and present in ANTI.
  compare_gpu_vs_cpu("SELECT l.id FROM l WHERE EXISTS (SELECT 1 FROM r WHERE r.k = l.k)");
  compare_gpu_vs_cpu("SELECT l.id FROM l WHERE NOT EXISTS (SELECT 1 FROM r WHERE r.k = l.k)");
}

TEST_CASE_METHOD(JoinNullFixture,
                 "gpu_execution MARK join (IN) emits TRUE/FALSE/NULL",
                 "[integration][gpu_execution][join][nulls]")
{
  // IN produces a three-valued mark: TRUE when a key matches, NULL when the probe
  // is NULL or no match exists while the build side contains a NULL, else FALSE.
  //
  // The full build side contains a NULL, so an unmatched non-NULL probe (l.k=30)
  // yields NULL, never FALSE -- this exercises TRUE and NULL.
  compare_gpu_vs_cpu("SELECT l.id, l.k IN (SELECT k FROM r) AS m FROM l");
  // A NULL-free build side lets an unmatched non-NULL probe produce FALSE: l.k=30
  // is absent from {10,20,40} with no NULL present, so the mark is FALSE (while
  // l.k=NULL is still NULL and matches are TRUE) -- this exercises FALSE.
  compare_gpu_vs_cpu("SELECT l.id, l.k IN (SELECT k FROM r WHERE k IS NOT NULL) AS m FROM l");
}

// ---- partition coalesce A/B ----
//
// End-to-end A/B for `enable_partition_coalesce`: every join type (plus an NLJ) runs once with the
// setting OFF and once ON. Both GPU results must equal each other exactly (sorted rows) and the
// DuckDB CPU reference. The data has duplicate keys, NULL keys on both sides, a heavily skewed key
// (7) and build tables with only a handful of distinct keys (so most hash partitions are empty).
// The STANDARD build tables (cr, ce) span several ~122,880-row groups, so build-side COALESCE
// groups can claim k > 1 scan batches, not only probe-side ones.
// A small `hash_partition_bytes` forces n >= 2; `max_build_hash_table_bytes` /
// `max_broadcast_join_size` force STANDARD hash routing, BUILD_PROBE or broadcast.
//
// Per-side modes are read from the partition debug log through a recording sink: the layout freeze
// logs `sirius_physical_partition <id> (<side> side) frozen mode=<M> n=<N> broadcast=<B>` once per
// join side, and finalize logs `PARTITION coalesce_stats op=<id> side=<..> mode=<..> ...`. Both are
// parsed by parse_partition_coalesce_log() (operator/mgpu_test_utils.hpp). The expected ON modes
// are listed on coalesce_expect; OFF is REGULAR on every side.

namespace {

/// RAII SET/RESET of `enable_partition_coalesce` (modelled on fusion_flag_guard).
class partition_coalesce_guard {
 public:
  partition_coalesce_guard(duckdb::Connection& con, bool enabled) : con_(con)
  {
    auto r =
      con_.Query(std::string("SET enable_partition_coalesce = ") + (enabled ? "true" : "false"));
    REQUIRE(r);
    REQUIRE_FALSE(r->HasError());
  }
  ~partition_coalesce_guard() { con_.Query("RESET enable_partition_coalesce;"); }

  partition_coalesce_guard(const partition_coalesce_guard&)            = delete;
  partition_coalesce_guard& operator=(const partition_coalesce_guard&) = delete;

 private:
  duckdb::Connection& con_;
};

/// RAII SET of the sizing knobs that force a join layout; RESET on exit (same convention as
/// partition_size_guard in test_gpu_execution_tpch.cpp).
class coalesce_layout_guard {
 public:
  coalesce_layout_guard(duckdb::Connection& con,
                        uint64_t max_build_hash_table_bytes,
                        uint64_t max_broadcast_join_size,
                        bool multi_batch_scan = true)
    : con_(con)
  {
    // Several scan batches per side so a COALESCE group can claim k > 1 inputs. A native-table scan
    // splits at row-group granularity (~122,880 rows), so any batch size below a row group gives
    // one batch per row group: cl (300k rows) scans as 3 batches of ~1-2 MB each.
    if (multi_batch_scan) { set("scan_task_batch_size", 100'000); }
    set("hash_partition_bytes", 100'000);
    // The COALESCE group bound starts at the following CONCAT's concat_batch_bytes. It must exceed
    // a row-group batch (cl is ~4.8 MB in total) or every group holds a single batch (k = 1).
    set("concat_batch_bytes", 8'000'000);
    set("max_build_hash_table_bytes", max_build_hash_table_bytes);
    set("max_broadcast_join_size", max_broadcast_join_size);
  }
  ~coalesce_layout_guard()
  {
    for (auto const& name : names_) {
      con_.Query("RESET " + name + ";");
    }
  }

  coalesce_layout_guard(const coalesce_layout_guard&)            = delete;
  coalesce_layout_guard& operator=(const coalesce_layout_guard&) = delete;

 private:
  void set(std::string const& name, uint64_t value)
  {
    auto r = con_.Query("SET " + name + " = " + std::to_string(value));
    REQUIRE(r);
    if (r->HasError()) { UNSCOPED_INFO("SET " << name << ": " << r->GetError()); }
    REQUIRE_FALSE(r->HasError());
    names_.push_back(name);
  }

  duckdb::Connection& con_;
  std::vector<std::string> names_;
};

using sirius::test::mgpu::frozen_partition_side;
using sirius::test::mgpu::parse_partition_coalesce_log;
using sirius::test::mgpu::partition_coalesce_log;

/// Expected per-side modes with the setting ON, for a hash join resolved with
/// n >= 2 and no broadcast. Sides that resolve to n < 2 or broadcast are REGULAR regardless.
enum class coalesce_expect {
  BOTH,        ///< INNER STANDARD/MIXED: build COALESCE, probe COALESCE
  PROBE_ONLY,  ///< LEFT / SEMI / ANTI (build concat_all), and BUILD_PROBE: probe COALESCE
  BUILD_ONLY,  ///< RIGHT / RIGHT_SEMI / RIGHT_ANTI (probe concat_all): build COALESCE
  NONE,        ///< FULL OUTER, NLJ: REGULAR on both sides
  OBSERVE,     ///< no fixed per-side expectation (STANDARD MARK): record only
};

std::string expected_mode(coalesce_expect expect, frozen_partition_side const& side)
{
  if (side.n < 2 || side.broadcast) { return "REGULAR"; }
  switch (expect) {
    case coalesce_expect::BOTH: return "COALESCE";
    case coalesce_expect::PROBE_ONLY: return side.side == "probe" ? "COALESCE" : "REGULAR";
    case coalesce_expect::BUILD_ONLY: return side.side == "build" ? "COALESCE" : "REGULAR";
    default: return "REGULAR";
  }
}

/// The single frozen side named `side` ("build" | "probe"); REQUIREs it to exist.
frozen_partition_side const& require_side(partition_coalesce_log const& log, char const* side)
{
  auto it = std::find_if(
    log.frozen.begin(), log.frozen.end(), [&](auto const& s) { return s.side == side; });
  INFO("frozen side " << side);
  REQUIRE(it != log.frozen.end());
  return *it;
}

/// BUILD_ONLY cases: the build side really resolved COALESCE over a multi-batch build scan, and at
/// least one of its tasks claimed more than one input (input_batches > tasks), so the build-side
/// `hash_partition_coalesce` with k > 1 was compared against OFF and the CPU.
void require_build_multi_input_coalesce(partition_coalesce_log const& log)
{
  auto const& build = require_side(log, "build");
  INFO("build op " << build.op_id << " n=" << build.n << " mode=" << build.mode);
  REQUIRE(build.n >= 2);
  REQUIRE(build.mode == "COALESCE");
  auto const* st = log.stats_for(build.op_id);
  REQUIRE(st != nullptr);
  INFO("build tasks=" << st->tasks << " input_batches=" << st->input_batches);
  CHECK(st->input_batches > st->tasks);
}

// MARK join over a build side that contains NULLs: a NULL probe key yields NULL. The CPU reference
// spells the NULL-probe case out explicitly (equivalent here because `cs` is non-empty): with the
// Sirius extension loaded and `gpu_execution = false`, the plain IN form has been observed to
// return FALSE for NULL probe keys at this table size, while stock DuckDB and the GPU both return
// NULL.
constexpr char const* kMarkInQuery = "SELECT cl.id, cl.k IN (SELECT k FROM cs) AS m FROM cl";
constexpr char const* kMarkInCpuReference =
  "SELECT cl.id, CASE WHEN cl.k IS NULL THEN NULL ELSE cl.k IN (SELECT k FROM cs) END AS m "
  "FROM cl";
// MARK EXISTS: the GPU MARK join returns NULL instead of FALSE for a NULL probe key (setting OFF
// and ON alike); the CPU returns FALSE, which is correct. The GPU-vs-CPU CHECK for it lives in the
// [!mayfail] test case "partition coalesce A/B - MARK EXISTS matches CPU".
constexpr char const* kMarkExistsQuery =
  "SELECT cl.id, EXISTS (SELECT 1 FROM cs WHERE cs.k = cl.k) AS m FROM cl";

class PartitionCoalesceABFixture : public sirius::test::GpuExecutionFixture {
 public:
  PartitionCoalesceABFixture()
  {
    // cl: 300k probe-sized rows (3 row groups). k: 10% NULL, ~30% the skewed key 7, else 0..49999
    // (duplicates).
    run_ok("CREATE TABLE cl (id INTEGER, k INTEGER, v BIGINT);");
    run_ok(
      "INSERT INTO cl SELECT i::INTEGER, CASE WHEN i % 10 = 0 THEN NULL WHEN i % 3 = 0 THEN 7 "
      "ELSE (i % 50000)::INTEGER END, (i * 3)::BIGINT FROM range(300000) t(i);");
    // cr: 250k build rows for the STANDARD sections: 3 row groups (122,880 + 122,880 + 4,240), so
    // the build side scans as several batches and a build-side COALESCE group can claim k > 1.
    // k: ~6% NULL, 0..199999 for i < 210000 (keys 0..9999 twice: duplicates), and keys 270000+
    // that never appear in cl (unmatched build rows; cl's keys stop at 49999, so 50000..199999 are
    // unmatched too). Kept below cl's row count so DuckDB still builds on cr for INNER / LEFT /
    // SEMI and keeps cl RIGHT JOIN cr a RIGHT join.
    run_ok("CREATE TABLE cr (id INTEGER, k INTEGER, w BIGINT);");
    run_ok(
      "INSERT INTO cr SELECT i::INTEGER, CASE WHEN i % 17 = 0 THEN NULL WHEN i < 210000 THEN "
      "(i % 200000)::INTEGER ELSE (60000 + i)::INTEGER END, (i % 97)::BIGINT FROM range(250000) "
      "t(i);");
    // cs: the 30k-row build (one row group) for MARK, BUILD_PROBE, broadcast and the NLJ. k: ~6%
    // NULL, 0..19999 with duplicates for i < 25000, and keys 60000+ that never appear in cl.
    run_ok("CREATE TABLE cs (id INTEGER, k INTEGER, w BIGINT);");
    run_ok(
      "INSERT INTO cs SELECT i::INTEGER, CASE WHEN i % 17 = 0 THEN NULL WHEN i < 25000 THEN "
      "(i % 20000)::INTEGER ELSE (60000 + i)::INTEGER END, (i % 97)::BIGINT FROM range(30000) "
      "t(i);");
    // ce: 250k rows (3 row groups) over only {7 (once), NULL, 60001..60003}: most hash partitions
    // are empty and the skewed key matches exactly one build row.
    run_ok("CREATE TABLE ce (id INTEGER, k INTEGER);");
    run_ok(
      "INSERT INTO ce SELECT i::INTEGER, CASE WHEN i = 0 THEN 7 WHEN i % 2 = 0 THEN NULL ELSE "
      "(60001 + i % 3)::INTEGER END FROM range(250000) t(i);");
    // cf: 50k rows over only {7 (once), NULL, 1001, 25001, 49001}. Unlike ce, every non-NULL key
    // lies inside cl's key range (0..49999), so join-key statistics cannot prune the build down
    // to a single row: the INNER build stays ~37.5k rows and sizes n >= 2.
    run_ok("CREATE TABLE cf (id INTEGER, k INTEGER);");
    run_ok(
      "INSERT INTO cf SELECT i::INTEGER, CASE WHEN i = 0 THEN 7 WHEN i % 4 = 0 THEN NULL ELSE "
      "([1001, 25001, 49001])[1 + i % 3]::INTEGER END FROM range(50000) t(i);");
    // ct: 40 rows for the NLJ (inequality join), one NULL key.
    run_ok("CREATE TABLE ct (id INTEGER, k INTEGER);");
    run_ok(
      "INSERT INTO ct SELECT i::INTEGER, CASE WHEN i = 5 THEN NULL ELSE (i * 500)::INTEGER END "
      "FROM range(40) t(i);");
    run_ok("CHECKPOINT;");
  }

  struct gpu_run {
    std::vector<std::vector<std::string>> rows;
    partition_coalesce_log log;
  };

  /// Run `query` on the GPU with the setting at `enabled`, asserting a real GPU execution (no
  /// fallback). Returns sorted rows and the parsed partition log.
  gpu_run run_gpu(std::string const& query, bool enabled)
  {
    partition_coalesce_guard guard(*con, enabled);
    gpu_run out;
    sirius::test::scoped_recording_log_sink sink("debug");
    con->Query("SET gpu_execution = true;");
    auto before = sirius::test::get_transparent_execution_stats(*con);
    auto result = con->Query(query);
    auto after  = sirius::test::get_transparent_execution_stats(*con);
    REQUIRE(result);
    if (result->HasError()) { UNSCOPED_INFO("GPU error: " << result->GetError()); }
    REQUIRE_FALSE(result->HasError());
    sirius::test::require_transparent_execution_delta(before, after, 1, 0, 1);
    out.rows = collect_rows(result->Cast<duckdb::MaterializedQueryResult>());
    out.log  = parse_partition_coalesce_log(sink.sink());
    return out;
  }

  /// OFF vs ON vs CPU, exact sorted-row equality; then per-side mode assertions. Returns the ON
  /// run's partition log (the row count and per-side summary are emitted as a WARN line).
  /// `cpu_query` (default: `query`) is the semantically equivalent query the CPU reference runs.
  /// `compare_to_cpu = false` skips only the OFF-vs-CPU row comparison (ON == OFF is still a hard
  /// CHECK); it is for a query whose CPU comparison is a hard CHECK in a [!mayfail] test case.
  partition_coalesce_log run_ab(std::string const& label,
                                std::string const& query,
                                coalesce_expect expect,
                                bool require_hash_join       = true,
                                std::string const& cpu_query = "",
                                bool compare_to_cpu          = true)
  {
    INFO("case " << label << ": " << query);
    auto off = run_gpu(query, false);
    auto on  = run_gpu(query, true);

    con->Query("SET gpu_execution = false;");
    auto cpu = con->Query(cpu_query.empty() ? query : cpu_query);
    con->Query("SET gpu_execution = true;");
    REQUIRE(cpu);
    REQUIRE_FALSE(cpu->HasError());
    auto cpu_rows = collect_rows(cpu->Cast<duckdb::MaterializedQueryResult>());

    REQUIRE(off.rows.size() == cpu_rows.size());
    REQUIRE(on.rows.size() == cpu_rows.size());
    if (compare_to_cpu) { CHECK(off.rows == cpu_rows); }
    CHECK(on.rows == off.rows);

    // OFF: every frozen side (if any) is REGULAR.
    for (auto const& s : off.log.frozen) {
      INFO("OFF op " << s.op_id << " " << s.side << " n=" << s.n);
      CHECK(s.mode == "REGULAR");
    }
    if (require_hash_join) {
      // A hash join freezes exactly one build and one probe side.
      REQUIRE(on.log.frozen.size() == 2);
    }
    std::string summary;
    for (auto const& s : on.log.frozen) {
      auto const* st   = on.log.stats_for(s.op_id);
      auto const tasks = st == nullptr ? 0 : st->tasks;
      auto const ins   = st == nullptr ? 0 : st->input_batches;
      auto const outs  = st == nullptr ? 0 : st->output_batches;
      summary += " " + s.side + "=" + s.mode + "(n=" + std::to_string(s.n) +
                 ",bcast=" + (s.broadcast ? "1" : "0") + ",tasks=" + std::to_string(tasks) +
                 ",in=" + std::to_string(ins) + ",out=" + std::to_string(outs) + ")";
      INFO("ON op " << s.op_id << " " << s.side << " n=" << s.n << " broadcast=" << s.broadcast);
      if (expect != coalesce_expect::OBSERVE) { CHECK(s.mode == expected_mode(expect, s)); }
      // A COALESCE side emits exactly n outputs per task, and never more tasks than inputs. Its
      // finalize stats line is required, so a dropped or reformatted line fails here loudly.
      if (s.mode == "COALESCE") {
        REQUIRE(st != nullptr);
        CHECK(st->output_batches % s.n == 0);
        CHECK(st->output_batches / s.n <= st->input_batches);
        CHECK(st->tasks <= st->input_batches);
      }
    }
    WARN("partition_coalesce A/B " << label << ": rows=" << cpu_rows.size() << " ON:" << summary);
    return std::move(on.log);
  }
};

}  // namespace

TEST_CASE_METHOD(PartitionCoalesceABFixture,
                 "partition coalesce A/B - STANDARD hash routing joins match OFF",
                 "[integration][gpu_execution][join][nulls][partition_coalesce]")
{
  // max_build_hash_table_bytes = 1 and max_broadcast_join_size = 0 force STANDARD hash routing.
  coalesce_layout_guard layout(*con, /*max_build_hash_table_bytes=*/1, /*max_broadcast=*/0);

  SECTION("INNER")
  {
    auto const log = run_ab("INNER",
                            "SELECT cl.id AS lid, cr.id AS rid FROM cl JOIN cr ON cl.k = cr.k",
                            coalesce_expect::BOTH);
    // The multi-input COALESCE path really ran end to end: some side resolved COALESCE and at least
    // one of its tasks claimed more than one input (input_batches > tasks). With ~1-2 MB
    // row-group batches and an 8 MB group bound a group holds several batches; if every task
    // claimed one batch, the run above would only have compared REGULAR execution under the
    // COALESCE label.
    REQUIRE(std::any_of(
      log.frozen.begin(), log.frozen.end(), [](auto const& s) { return s.mode == "COALESCE"; }));
    CHECK(log.any_multi_input_coalesce());
  }
  SECTION("INNER few distinct build keys")
  {
    // Build cf (~37.5k non-NULL rows over 4 distinct keys) sizes n >= 2, so most build partitions
    // are empty. (The INNER join over ce resolved n = 1: its keys 60001..60003 lie outside cl's key
    // range, so the build shrank to the single k = 7 row and both sides ran REGULAR.)
    auto const log = run_ab("INNER few distinct build keys",
                            "SELECT cl.id AS lid, cf.id AS fid FROM cl JOIN cf ON cl.k = cf.k",
                            coalesce_expect::BOTH);
    for (auto const& s : log.frozen) {
      INFO("side=" << s.side << " n=" << s.n << " broadcast=" << s.broadcast);
      REQUIRE(s.n >= 2);
      REQUIRE_FALSE(s.broadcast);
    }
    auto const& build = require_side(log, "build");
    REQUIRE(build.mode == "COALESCE");
  }
  SECTION("RIGHT empty partitions")
  {
    // Probe-sized n over a build with ~4 distinct keys: most build partitions are empty.
    require_build_multi_input_coalesce(
      run_ab("RIGHT empty partitions",
             "SELECT cl.id AS lid, ce.id AS eid FROM cl RIGHT JOIN ce ON cl.k = ce.k",
             coalesce_expect::BUILD_ONLY));
  }
  SECTION("LEFT")
  {
    run_ab("LEFT",
           "SELECT cl.id AS lid, cr.id AS rid FROM cl LEFT JOIN cr ON cl.k = cr.k",
           coalesce_expect::PROBE_ONLY);
  }
  SECTION("SEMI")
  {
    run_ab("SEMI",
           "SELECT cl.id FROM cl WHERE EXISTS (SELECT 1 FROM cr WHERE cr.k = cl.k)",
           coalesce_expect::PROBE_ONLY);
  }
  SECTION("ANTI")
  {
    run_ab("ANTI",
           "SELECT cl.id FROM cl WHERE NOT EXISTS (SELECT 1 FROM cr WHERE cr.k = cl.k)",
           coalesce_expect::PROBE_ONLY);
  }
  SECTION("RIGHT")
  {
    require_build_multi_input_coalesce(
      run_ab("RIGHT",
             "SELECT cl.id AS lid, cr.id AS rid FROM cl RIGHT JOIN cr ON cl.k = cr.k",
             coalesce_expect::BUILD_ONLY));
  }
  // RIGHT_SEMI / RIGHT_ANTI are written as SEMI / ANTI JOIN rather than (NOT) EXISTS: decorrelating
  // EXISTS adds a `cl.k IS NOT NULL` filter whose 20% default selectivity makes DuckDB keep cl as
  // the build (a plain SEMI / ANTI) once cr outgrows ~1/5 of cl. Same rows: `=` never matches NULL.
  SECTION("RIGHT_SEMI")
  {
    require_build_multi_input_coalesce(run_ab("RIGHT_SEMI",
                                              "SELECT cr.id FROM cr SEMI JOIN cl ON cr.k = cl.k",
                                              coalesce_expect::BUILD_ONLY));
  }
  SECTION("RIGHT_ANTI")
  {
    require_build_multi_input_coalesce(run_ab("RIGHT_ANTI",
                                              "SELECT cr.id FROM cr ANTI JOIN cl ON cr.k = cl.k",
                                              coalesce_expect::BUILD_ONLY));
  }
  SECTION("FULL OUTER")
  {
    run_ab("FULL OUTER",
           "SELECT cl.id AS lid, cr.id AS rid FROM cl FULL OUTER JOIN cr ON cl.k = cr.k",
           coalesce_expect::NONE);
  }
  SECTION("MARK IN")
  {
    // Single-batch scans for MARK: on one GPU MARK resolves to n = 1 (REGULAR in both modes), and
    // with multi-batch probe scans the GPU MARK query hangs with the setting OFF (pre-existing).
    run_ok("RESET scan_task_batch_size;");
    run_ab("MARK IN", kMarkInQuery, coalesce_expect::OBSERVE, true, kMarkInCpuReference);
  }
  SECTION("MARK EXISTS (ON == OFF)")
  {
    run_ok("RESET scan_task_batch_size;");  // see MARK IN
    // ON must equal OFF exactly; the OFF-vs-CPU CHECK is in the [!mayfail] test case below.
    run_ab("MARK EXISTS",
           kMarkExistsQuery,
           coalesce_expect::OBSERVE,
           true,
           "",
           /*compare_to_cpu=*/false);
  }
}

TEST_CASE_METHOD(PartitionCoalesceABFixture,
                 "partition coalesce A/B - MARK EXISTS matches CPU",
                 "[integration][gpu_execution][join][nulls][partition_coalesce][!mayfail]")
{
  // Hard GPU-vs-CPU CHECK for the known MARK EXISTS bug (NULL instead of FALSE for a NULL probe
  // key, with the setting OFF as well): tagged [!mayfail] so it reports the failure without failing
  // CI, and starts passing (visibly) once the MARK join is fixed.
  coalesce_layout_guard layout(*con, /*max_build_hash_table_bytes=*/1, /*max_broadcast=*/0);
  run_ok("RESET scan_task_batch_size;");  // see MARK IN
  run_ab("MARK EXISTS", kMarkExistsQuery, coalesce_expect::OBSERVE);
}

TEST_CASE_METHOD(PartitionCoalesceABFixture,
                 "partition coalesce A/B - BUILD_PROBE and broadcast routing match OFF",
                 "[integration][gpu_execution][join][nulls][partition_coalesce]")
{
  SECTION("BUILD_PROBE (no broadcast): build REGULAR (concat_all), probe COALESCE when hashed")
  {
    // Single-batch scans: see MARK IN.
    coalesce_layout_guard layout(*con,
                                 /*max_build_hash_table_bytes=*/1'000'000'000,
                                 /*max_broadcast=*/0,
                                 /*multi_batch_scan=*/false);
    // BUILD_PROBE needs the proposed partition count <= num_gpus
    // (compute_hash_join_partition_strategy), so on one GPU it always resolves to n = 1 and both
    // sides are REGULAR: the "build concat_all + probe COALESCE" row of the selector is only
    // reachable with >= 2 GPUs. Check the section really resolved BUILD_PROBE, and say visibly
    // when the hashed (n >= 2) layout it is named for did not resolve.
    bool hashed_build_probe_seen = false;
    auto check_build_probe       = [&](partition_coalesce_log const& log, char const* label) {
      INFO("case " << label);
      CHECK(std::find(log.hash_join_modes.begin(), log.hash_join_modes.end(), "BUILD_PROBE") !=
            log.hash_join_modes.end());
      for (auto const& s : log.frozen) {
        if (s.n >= 2 && !s.broadcast) { hashed_build_probe_seen = true; }
      }
    };
    check_build_probe(run_ab("BUILD_PROBE INNER",
                             "SELECT cl.id AS lid, cs.id AS sid FROM cl JOIN cs ON cl.k = cs.k",
                             coalesce_expect::PROBE_ONLY),
                      "BUILD_PROBE INNER");
    check_build_probe(
      run_ab("BUILD_PROBE LEFT",
             "SELECT cl.id AS lid, cs.id AS sid FROM cl LEFT JOIN cs ON cl.k = cs.k",
             coalesce_expect::PROBE_ONLY),
      "BUILD_PROBE LEFT");
    check_build_probe(
      run_ab(
        "BUILD_PROBE MARK", kMarkInQuery, coalesce_expect::PROBE_ONLY, true, kMarkInCpuReference),
      "BUILD_PROBE MARK");
    if (!hashed_build_probe_seen) {
      WARN(
        "BUILD_PROBE resolved to n = 1 or broadcast on every case (expected on one GPU): the "
        "'build concat_all + probe COALESCE' selector row was NOT exercised; only OFF == ON == "
        "CPU rows were checked");
    }
  }
  SECTION("broadcast-eligible BUILD_PROBE: both sides REGULAR when broadcast resolves")
  {
    coalesce_layout_guard layout(*con,
                                 /*max_build_hash_table_bytes=*/1'000'000'000,
                                 /*max_broadcast=*/1'000'000'000,
                                 /*multi_batch_scan=*/false);
    // Broadcast must actually resolve (on both frozen sides), and then rule 6 applies: both sides
    // REGULAR. A regression that stops broadcast from being chosen fails the broadcast check here
    // instead of silently testing a different selector row.
    auto require_broadcast = [](partition_coalesce_log const& log, char const* label) {
      INFO("case " << label);
      REQUIRE(log.frozen.size() == 2);
      for (auto const& s : log.frozen) {
        INFO("side=" << s.side << " n=" << s.n << " mode=" << s.mode);
        CHECK(s.broadcast);
        CHECK(s.mode == "REGULAR");
      }
    };
    require_broadcast(run_ab("BROADCAST INNER",
                             "SELECT cl.id AS lid, cs.id AS sid FROM cl JOIN cs ON cl.k = cs.k",
                             coalesce_expect::NONE),
                      "BROADCAST INNER");
    require_broadcast(
      run_ab("BROADCAST SEMI",
             "SELECT cl.id FROM cl WHERE EXISTS (SELECT 1 FROM cs WHERE cs.k = cl.k)",
             coalesce_expect::NONE),
      "BROADCAST SEMI");
  }
}

TEST_CASE_METHOD(PartitionCoalesceABFixture,
                 "partition coalesce A/B - nested loop join stays REGULAR and matches OFF",
                 "[integration][gpu_execution][join][nulls][partition_coalesce]")
{
  coalesce_layout_guard layout(*con, /*max_build_hash_table_bytes=*/1, /*max_broadcast=*/0);
  run_ab("NLJ",
         "SELECT ct.id AS tid, cs.id AS sid FROM ct JOIN cs ON ct.k < cs.k WHERE cs.id < 3000",
         coalesce_expect::NONE,
         /*require_hash_join=*/false);
}
