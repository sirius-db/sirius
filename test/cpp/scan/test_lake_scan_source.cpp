// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/lake/lake_scan_catalog.hpp"
#include "op/scan/parquet_gpu_ingestible.hpp"
#include "op/scan/parquet_metadata.hpp"

// Test fixtures.
#include "planner/connector_registry.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_context.hpp"
#include "sirius_extension.hpp"
#include "utils/host_allocation_fault.hpp"
#include "utils/lake_marker_fixture.hpp"
#include "utils/pipeline_conversion_test_utils.hpp"
#include "utils/scan_callback_replacements.hpp"
#include "utils/tracking_local_ioctx.hpp"

#include <rmm/error.hpp>

#include <duckdb/catalog/catalog_entry/table_function_catalog_entry.hpp>
#include <duckdb/main/extension/extension_loader.hpp>
#include <duckdb/parser/parsed_data/create_table_function_info.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/parser/statement/multi_statement.hpp>
#include <duckdb/planner/operator/logical_get.hpp>

#include <limits>

namespace {
using namespace sirius::test::lake_marker;
using sirius::test::sql_literal;
namespace fs    = std::filesystem;
using span_list = std::vector<lake::byte_range>;

TEST_CASE("G11: context selection preserves typed failures and attributes unknown ones by route",
          "[lake_route]")
{
  auto check =
    [](
      std::exception_ptr original, bool routed, std::optional<R> replacement, R reported, P phase) {
      scan::declared_read d;
      d.report = std::make_shared<lake::statement_report>();
      // A distinct sentinel for "not noted": the unlowered report defaults to internal/validation.
      std::exception_ptr escaped;
      try {
        scan::note_io_context_failure(d, routed, original);
        escaped = original;
      } catch (lake::lake_scan_error const& e) {
        REQUIRE(replacement);
        CHECK(e.reason() == *replacement);
        CHECK(e.phase() == P::execution);
        escaped = std::current_exception();
      }
      CHECK((escaped != original) == replacement.has_value());
      auto o = d.report->result();
      CHECK(o.reason == reported);
      CHECK(o.phase == phase);
    };
  auto exception = [](auto value) { return std::make_exception_ptr(value); };
  for (bool routed : {true, false}) {
    check(exception(lake::lake_scan_error(R::lake_object_version, P::execution, "version")),
          routed,
          {},
          R::lake_object_version,
          P::execution);
    check(exception(std::bad_alloc{}), routed, {}, R::lake_allocation, P::execution);
    check(exception(rmm::bad_alloc("device")), routed, {}, R::lake_internal, P::validation);
    check(exception(std::logic_error("route")),
          routed,
          R::lake_internal,
          R::lake_internal,
          P::execution);
  }
  check(exception(std::runtime_error("backend")), true, R::lake_io, R::lake_io, P::execution);
  check(exception(std::runtime_error("local")), false, {}, R::lake_internal, P::validation);
}

TEST_CASE_METHOD(fixture,
                 "G6: the local declared size refusal keeps its diagnostic",
                 "[integration][lake_scan]")
{
  auto f = local(write("local_text", "SELECT 3::BIGINT a"));
  ++f.size;
  install(request({f}));
  auto r = con->Query("SELECT * FROM " + marker());
  REQUIRE(r->HasError());
  CHECK(r->GetError().find("the file does not have its declared size") != std::string::npos);
  CHECK(seen->snapshot() ==
        std::vector{std::make_tuple(C::failed, R::lake_object_size, P::execution)});
}

std::vector<lake::column> abc()
{
  return {column("a", T::BIGINT), column("b", T::VARCHAR), column("c", T::BOOLEAN)};
}

TEST_CASE_METHOD(fixture,
                 "C01 C04: bind describes the declaration without opening it",
                 "[integration][lake_scan]")
{
  install(request({data(scratch.file("does-not-exist"), 127)}, abc()));
  auto desc  = ok("DESCRIBE SELECT * FROM " + marker());
  auto cells = desc->Collection().GetRows();
  rows expected{{"a", "BIGINT"}, {"b", "VARCHAR"}, {"c", "BOOLEAN"}};
  REQUIRE(desc->RowCount() == 3);
  for (std::size_t i = 0; i < 3; ++i) {
    CHECK(cells.GetValue(0, i).ToString() == expected[i][0]);
    CHECK(cells.GetValue(1, i).ToString() == expected[i][1]);
  }
  CHECK(obs->open_attempts.load() == 0);
  CHECK(obs->stat_attempts.load() == 0);
  auto path = write("control", "SELECT 8::BIGINT a");
  install(request({local(path)}), 8);
  CHECK(query("SELECT * FROM " + marker(8)) == rows{{"8"}});
  CHECK(obs->open_attempts.load() > 0);
}

TEST_CASE_METHOD(fixture,
                 "C02 C03 C15: declaration batches leave a live generation intact on refusal",
                 "[integration][lake_scan]")
{
  auto r      = request({data("/abs/p", 128)});
  auto lookup = [&](std::optional<std::int64_t> id) {
    return lake::find_declared_scan(*con->context, id);
  };
  auto reports = std::make_shared<std::vector<lake::outcome>>();
  lake::on_bind_refusal(*con->context, [reports](auto const& o) { reports->push_back(o); });
  for (auto id : std::array<std::optional<std::int64_t>, 3>{99, -1, std::nullopt}) {
    invalid([&] { (void)lookup(id); }, C::invalid, R::lake_scan_undeclared);
    auto const before = reports->size();
    auto arg          = id ? std::to_string(*id) : "NULL";
    REQUIRE(con->Query("SELECT * FROM sirius_lake_scan(" + arg + "::BIGINT)")->HasError());
    REQUIRE(reports->size() == before + 1);
    auto const& o = reports->back();
    CHECK(o.cls == C::invalid);
    CHECK(o.reason == R::lake_scan_undeclared);
    CHECK(o.phase == P::validation);
    CHECK(o.detail.empty());
  }
  lake::on_bind_refusal(*con->context, {});
  REQUIRE(con->Query("SELECT * FROM " + marker(99))->HasError());
  CHECK(reports->size() == 3);
  auto g = admit({{1, r}});
  auto reject =
    [&](std::vector<lake::declared_scan> batch, C cls, R reason, lake::lake_limits limits = {}) {
      invalid([&] { admit(batch, limits); }, cls, reason);
      for (int id : {2, 3, 4})
        invalid([&] { (void)lookup(id); }, C::invalid, R::lake_scan_undeclared);
      REQUIRE(lookup(1).generation == g);
      REQUIRE(lookup(1).value == r);
    };
  reject({{-1, r}}, C::invalid, R::lake_invalid_field);
  reject({{2, nullptr}}, C::invalid, R::lake_invalid_field);
  reject({{2, r}, {3, r}, {4, request({data("/abs/q", 128)}, {column("a", T::BIGINT)}, 2)}},
         C::unsupported,
         R::lake_profile_version);
  lake::lake_limits limits;
  limits.statement_files = 2;
  reject({{2, r}, {3, r}, {4, r}}, C::unsupported, R::lake_statement_limit, limits);
  reject({{2, r}, {3, r}, {2, r}}, C::invalid, R::lake_duplicate_scan);
  reject({{2, r}, {3, r}, {1, r}}, C::invalid, R::lake_duplicate_scan);
  constexpr auto max = std::numeric_limits<std::int64_t>::max();
  install(r, max);
  REQUIRE(ok("DESCRIBE SELECT * FROM " + marker(max))->RowCount() == 1);
  CHECK(lookup(max).scan_id == max);
  CHECK(lookup(1).generation == g);
  CHECK(obs->open_attempts.load() == 0);
}

TEST_CASE_METHOD(fixture,
                 "C05: twelve scalar types carry limits and nulls through the marker",
                 "[integration][lake_scan]")
{
  struct sample {
    T t;
    char const* sql;
    char const* lo;
    char const* hi;
  };
  sample const all[] = {{T::BOOLEAN, "BOOLEAN", "false", "true"},
                        {T::TINYINT, "TINYINT", "-128", "127"},
                        {T::SMALLINT, "SMALLINT", "-32768", "32767"},
                        {T::INTEGER, "INTEGER", "-2147483648", "2147483647"},
                        {T::BIGINT, "BIGINT", "-9223372036854775808", "9223372036854775807"},
                        {T::UTINYINT, "UTINYINT", "0", "255"},
                        {T::USMALLINT, "USMALLINT", "0", "65535"},
                        {T::UINTEGER, "UINTEGER", "0", "4294967295"},
                        {T::UBIGINT, "UBIGINT", "0", "18446744073709551615"},
                        {T::FLOAT, "FLOAT", "-1.25", "2.5"},
                        {T::DOUBLE, "DOUBLE", "-1.25", "2.5"},
                        {T::VARCHAR, "VARCHAR", "", "outside"}};
  std::int64_t id    = 1;
  for (auto const& s : all) {
    CAPTURE(s.sql);
    auto p = write(s.sql,
                   "SELECT v::" + std::string(s.sql) + " a FROM (VALUES (" + sql_literal(s.lo) +
                     "),(" + sql_literal(s.hi) + "),(NULL)) q(v)");
    install(request({local(p)}, {column("a", s.t)}), id);
    auto actual = ok("SELECT * FROM " + marker(id++));
    REQUIRE(actual->GetTypes().size() == 1);
    CHECK(actual->GetTypes()[0].ToString() == s.sql);
    rows expected{{s.lo}, {s.hi}, {"NULL"}};
    std::sort(expected.begin(), expected.end());
    CHECK(collect_rows(*actual) == expected);
  }
}

TEST_CASE_METHOD(fixture,
                 "C06: output permutation duplication and residual-only columns",
                 "[integration][lake_scan]")
{
  auto p =
    write("rows", "SELECT a::BIGINT a,b,c FROM (VALUES (4,'x',true),(7,'y',false)) t(a,b,c)");
  install(request({local(p)}, abc()));
  CHECK(query("SELECT c,a,a FROM " + marker()) == rows{{"false", "7", "7"}, {"true", "4", "4"}});
  CHECK(query("SELECT b FROM " + marker()) == rows{{"x"}, {"y"}});
  CHECK(query("SELECT a FROM " + marker() + " WHERE b='x'") == rows{{"4"}});
}

TEST_CASE_METHOD(fixture,
                 "C07: COUNT needs a readable data page including for a string-only schema",
                 "[integration][lake_scan]")
{
  auto path   = write("carrier", "SELECT range::BIGINT a FROM range(4096)");
  auto f      = local(path);
  f.row_count = 123;
  auto groups = footer(path);
  REQUIRE_FALSE(groups.empty());
  install(request({f}));
  CHECK(query("SELECT count(*) FROM " + marker()) == rows{{"4096"}});
  REQUIRE(obs->decodes.load() > 0);
  auto bad = scratch.file("broken-body.parquet");
  fs::copy_file(path, bad);
  REQUIRE(groups[0].start >= 4);
  REQUIRE(groups[0].start + 16 < f.size - 8);
  {
    std::fstream io(bad, std::ios::binary | std::ios::out | std::ios::in);
    REQUIRE(io.good());
    io.seekp(groups[0].start);
    std::string zeros(16, '\0');
    io.write(zeros.data(), zeros.size());
    REQUIRE(io.good());
  }
  auto intact = footer(bad);
  REQUIRE(intact.size() == groups.size());
  for (std::size_t i = 0; i < groups.size(); ++i) {
    CHECK(intact[i].start == groups[i].start);
    CHECK(intact[i].rows == groups[i].rows);
  }
  install(request({local(bad)}), 8);
  fails("SELECT count(*) FROM " + marker(8), C::failed, R::lake_data_corrupt, P::execution);
  auto text = write("text", "SELECT * FROM (VALUES ('yes'),(NULL),('no')) t(a)");
  install(request({local(text)}, {column("a", T::VARCHAR)}), 9);
  auto before = obs->decodes.load();
  CHECK(query("SELECT count(*) FROM " + marker(9)) == rows{{"3"}});
  CHECK(obs->decodes.load() > before);
}

TEST_CASE_METHOD(fixture,
                 "C08: ranges partition literal row ids and ignore intervals with no start",
                 "[integration][lake_scan]")
{
  auto path = write("groups", "SELECT range::BIGINT a FROM range(8192) ORDER BY a");
  auto gs   = footer(path);
  REQUIRE(gs.size() >= 4);
  auto f = local(path);
  std::vector<std::uint64_t> first{0};
  for (auto g : gs)
    first.push_back(first.back() + g.rows);
  REQUIRE(first.back() == 8192);
  REQUIRE(gs[0].start > 1);
  auto part = [&](std::vector<std::size_t> indices) {
    auto d   = f;
    d.ranges = span_list{{0, 1}};
    rows expected;
    for (auto i : indices) {
      d.ranges->push_back({gs.at(i).start, 1});
      for (auto n = first[i]; n < first[i + 1]; ++n)
        expected.push_back({std::to_string(n)});
    }
    std::sort(expected.begin(), expected.end());
    return std::pair{d, expected};
  };
  std::vector<std::size_t> even, odd;
  for (std::size_t i = 0; i < gs.size(); ++i)
    (i % 2 ? odd : even).push_back(i);
  auto [left, lrows]  = part(even);
  auto [right, rrows] = part(odd);
  auto [gap, grows]   = part({0, 2});
  auto [none, nrows]  = part({});
  install(request({left}), 1);
  install(request({right}), 2);
  install(request({gap}), 3);
  install(request({none}), 4);
  CHECK(query("SELECT * FROM " + marker(1)) == lrows);
  CHECK(query("SELECT * FROM " + marker(2)) == rrows);
  CHECK(query("SELECT * FROM " + marker(3)) == grows);
  CHECK(query("SELECT * FROM " + marker(4)) == nrows);
  install(request({f}), 5);
  auto whole = lrows;
  whole.insert(whole.end(), rrows.begin(), rrows.end());
  std::sort(whole.begin(), whole.end());
  CHECK(query("SELECT * FROM " + marker(5)) == whole);
  auto other = local(write("other", "SELECT 9001::BIGINT a"));
  install(request({gap, other}), 6);
  std::reverse(gap.ranges->begin(), gap.ranges->end());
  install(request({other, gap}), 7);
  grows.push_back({"9001"});
  std::sort(grows.begin(), grows.end());
  CHECK(query("SELECT * FROM " + marker(6)) == grows);
  CHECK(query("SELECT * FROM " + marker(7)) == grows);
}

TEST_CASE_METHOD(fixture,
                 "C09 C10 C16: certified provider bytes and materializer precede data I/O",
                 "[integration][lake_scan]")
{
  auto a = local(write("one", "SELECT 1::BIGINT a")), b = local(write("two", "SELECT 2::BIGINT a"));
  a.ranges   = span_list{{0, a.size}};
  auto first = request({a, b}), permuted = request({b, a});
  --a.ranges->front().length;
  auto changed = request({a, b});
  install(first, 1);
  install(permuted, 2);
  install(changed, 3);
  auto key = check_plan(1, first);
  CHECK(check_plan(2, permuted) == key);
  CHECK(check_plan(3, changed) != key);
  CHECK(obs->open_attempts.load() == 0);
  // Local opens do not stat separately. The stat/probe positive control belongs to the store route.
  CHECK(obs->stat_attempts.load() == 0);
  CHECK(obs->footers.load() == 0);
  CHECK(query("SELECT * FROM " + marker(1)) == rows{{"1"}, {"2"}});
  CHECK(obs->open_attempts.load() > 0);
  CHECK(obs->footers.load() > 0);
}

TEST_CASE_METHOD(fixture,
                 "C11 C12: a certified GPU failure is not replayed on the marker CPU body",
                 "[integration][lake_scan]")
{
  auto r = request({local(write("cpu", "SELECT range::BIGINT a FROM range(16)"))});
  install(r);
  run_ok("SET enable_duckdb_fallback=true");
  (void)check_plan(7, r);
  run_ok("SET sirius_test_gpu_task_retry_limit=1");
  run_ok("SET sirius_test_gpu_task_retry_backoff_ms=0");
  run_ok("SET sirius_test_inject_gpu_task_launch_error=1000");
  fails("SELECT sum(a) FROM " + marker(), C::failed, R::lake_executor, P::execution);
  CHECK(obs->cpu_attempts.load() == 0);
  run_ok("SET sirius_test_inject_gpu_task_launch_error=0");
  run_ok("SET gpu_execution=false");
  fails("SELECT * FROM " + marker(), C::failed, R::lake_executor, P::execution);
  CHECK(obs->cpu_attempts.load() == 1);
}

TEST_CASE_METHOD(fixture,
                 "G1: preparing a marker refuses before open while a direct read keeps its id",
                 "[integration][lake_scan]")
{
  auto old     = request({local(write("old", "SELECT 11::BIGINT a"))});
  auto next    = request({local(write("new", "SELECT 22::BIGINT a"))});
  auto gen     = admit({{7, old}});
  auto sql     = "SELECT a FROM " + marker();
  auto notices = std::make_shared<events>();
  lake::on_bind_refusal(*con->context, [notices](auto const& o) {
    notices->failures.emplace_back(o.cls, o.reason, o.phase);
  });
  auto refusal = std::make_tuple(C::unsupported, R::lake_prepared_statement, P::validation);
  REQUIRE(con->Query("PREPARE held AS " + sql)->HasError());
  REQUIRE(notices->snapshot() == std::vector{refusal});
  REQUIRE(con->Prepare(sql)->HasError());
  REQUIRE(notices->snapshot() == std::vector{refusal, refusal});
  CHECK(obs->open_attempts.load() == 0);
  REQUIRE(query(sql) == rows{{"11"}});
  {
    auto result = con->Submit(sql);
    REQUIRE_FALSE(result->HasError());
    REQUIRE(result->IsOpen());
    lake::retire_scans(*con->context, gen);
    invalid([&] { install(next); }, C::invalid, R::lake_duplicate_scan);
    result->Materialize();
    REQUIRE_FALSE(result->HasError());
    CHECK(sirius::test::collect_rows(*result) == rows{{"11"}});
  }
  install(next, 8);
  CHECK(query("SELECT a FROM " + marker(8)) == rows{{"22"}});
}

TEST_CASE_METHOD(fixture,
                 "G9: deferred prepared handles cannot read a replacement declaration",
                 "[integration][lake_scan]")
{
  auto gen     = admit({{7, request({local(write("old", "SELECT 11::BIGINT a"))})}});
  auto next    = request({local(write("next", "SELECT 22::BIGINT a"))});
  auto notices = std::make_shared<events>();
  lake::on_bind_refusal(*con->context, [notices](auto const& o) {
    notices->failures.emplace_back(o.cls, o.reason, o.phase);
  });
  duckdb::Parser parser(*con->context);
  parser.ParseQuery("CREATE TEMP TABLE IF NOT EXISTS guard_tmp(a INT); SELECT a FROM " + marker());
  auto batch        = duckdb::make_uniq<duckdb::MultiStatement>();
  batch->statements = std::move(parser.statements);
  auto handle       = con->Prepare(std::move(batch));
  REQUIRE_FALSE(handle->HasError());
  auto param = con->Prepare("SELECT a FROM sirius_lake_scan($1::BIGINT)");
  REQUIRE_FALSE(param->HasError());
  REQUIRE(notices->snapshot().empty());
  REQUIRE(obs->open_attempts.load() == 0);

  auto live = handle->Execute();
  REQUIRE_FALSE(live->HasError());
  CHECK(collect_rows(*live) == rows{{"11"}});
  REQUIRE(notices->snapshot().empty());
  auto const opens = obs->open_attempts.load();
  REQUIRE(opens > 0);
  auto prepared = std::make_tuple(C::unsupported, R::lake_prepared_statement, P::validation);
  REQUIRE(param->Execute(7)->HasError());
  REQUIRE(notices->snapshot() == std::vector{prepared});
  CHECK(obs->open_attempts.load() == opens);

  lake::retire_scans(*con->context, gen);
  invalid([&] { install(next); }, C::invalid, R::lake_duplicate_scan);
  install(next, 8);
  REQUIRE(handle->Execute()->HasError());
  auto missing = std::make_tuple(C::invalid, R::lake_scan_undeclared, P::validation);
  CHECK(notices->snapshot() == std::vector{prepared, missing});
  CHECK(obs->open_attempts.load() == opens);
  CHECK(query("SELECT a FROM " + marker(8)) == rows{{"22"}});
}

TEST_CASE_METHOD(fixture,
                 "G10: declaring an id depends on the connection maximum not plan lifetime",
                 "[integration][lake_scan]")
{
  bool empty = GENERATE(false, true);
  auto r     = empty ? request({}) : request({local(write("old", "SELECT 11::BIGINT a"))});
  auto gen   = admit({{7, r}});
  // Do not leave a second copy of the logical plan in transparent SQL capture.
  run_ok("SET gpu_execution=false");
  con->BeginTransaction();
  auto logical = con->ExtractPlan("SELECT a FROM " + marker());
  sirius::planner::sirius_physical_plan_generator planner(*con->context);
  auto physical = planner.create_plan(std::move(logical));
  REQUIRE(physical);
  using op = sirius::op::SiriusPhysicalOperatorType;
  REQUIRE(physical->type == (empty ? op::GPU_VALUES : op::GPU_SCAN));
  con->Commit();
  lake::retire_scans(*con->context, gen);
  invalid([&] { install(r); }, C::invalid, R::lake_duplicate_scan);
  physical.reset();
  invalid([&] { install(r); }, C::invalid, R::lake_duplicate_scan);

  auto batch = admit({{12, r}, {9, r}});
  for (int id : {9, 12})
    CHECK(lake::find_declared_scan(*con->context, id).generation == batch);
  // 11 was never used but is below 12. A rejected batch must not consume 15.
  invalid([&] { admit({{15, r}, {11, r}}); }, C::invalid, R::lake_duplicate_scan);
  invalid([&] { (void)lake::find_declared_scan(*con->context, 15); },
          C::invalid,
          R::lake_scan_undeclared);
  install(r, 15);
}

TEST_CASE_METHOD(fixture, "G2: only URI paths decode percent escapes", "[integration][lake_scan]")
{
  auto escaped = local(write("file%20a", "SELECT 22::BIGINT a"));
  auto space   = local(write("file a", "SELECT 11::BIGINT a"));
  REQUIRE(escaped.size == space.size);
  install(request({data("FILE://" + escaped.location, space.size)}), 1);
  install(request({escaped}), 2);
  CHECK(query("SELECT * FROM " + marker(1)) == rows{{"11"}});
  CHECK(query("SELECT * FROM " + marker(2)) == rows{{"22"}});
  for (auto suffix : {"%zz", "%", "%00", "%2F", "?x", "#x"}) {
    CAPTURE(suffix);
    invalid([&] { install(request({data(std::string("file:///a") + suffix, 1)})); },
            C::unsupported,
            R::lake_location_scheme);
  }
  invalid(
    [&] { install(request({data("S3://b/k", 1)})); }, C::unsupported, R::lake_store_unconfigured);
}

TEST_CASE_METHOD(fixture,
                 "G3: expanded statements report only the failing scan",
                 "[integration][lake_scan]")
{
  auto f = local(write("multi", "SELECT 11::BIGINT a"));
  ++f.size;
  install(request({f}));
  auto batch = [&](std::string sql) {
    duckdb::Parser parser(*con->context);
    parser.ParseQuery(sql);
    auto stmts        = duckdb::make_uniq<duckdb::MultiStatement>();
    stmts->statements = std::move(parser.statements);
    return con->Query(std::move(stmts));
  };
  // Creating a view binds the marker without opening its files. Both constituents
  // run in one DuckDB query lifecycle, unlike separately submitted SQL strings.
  auto result = batch("CREATE TEMP VIEW guard_v AS SELECT * FROM " + marker() +
                      "; SELECT guard_missing_column");
  REQUIRE(result->HasError());
  REQUIRE(result->GetError().find("guard_missing_column") != std::string::npos);
  CHECK(seen->snapshot().empty());
  REQUIRE(batch("CREATE TEMP TABLE guard_t(a INT); SELECT * FROM " + marker())->HasError());
  CHECK(seen->snapshot() ==
        std::vector{std::make_tuple(C::failed, R::lake_object_size, P::execution)});
}

TEST_CASE_METHOD(fixture,
                 "G4: a budget decline reports the final certification verdict",
                 "[integration][lake_scan]")
{
  install(request({data(scratch.file("not-opened"), 123)}));
  run_ok("SET sirius_test_budget_declines=true");
  run_ok("SET sirius_test_inject_certification_bytes=8388609");
  fails("SELECT * FROM " + marker(), C::unsupported, R::lake_missing_evidence, P::validation);
  CHECK(obs->open_attempts.load() == 0);
}

TEST_CASE_METHOD(fixture,
                 "G5: a reader device allocation exception is not host allocation failure",
                 "[integration][lake_scan]")
{
  auto f = local(write("reader", "SELECT 7::BIGINT a"));
  install(request({f}));
  auto ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);
  auto counters = ctx->physical_counters();
  auto& hook    = counters->parquet_phase_for_testing;
  struct restore_hook {
    decltype(hook) slot;
    decltype(counters->parquet_phase_for_testing) previous;
    ~restore_hook() { slot = std::move(previous); }
  } restore{hook, std::move(hook)};
  for (bool device : {false, true}) {
    std::atomic<unsigned> hits{0};
    hook = [&](auto const& name, bool footer) {
      if (!footer || name != f.location) return;
      ++hits;
      if (device) throw rmm::bad_alloc("injected non-OOM device allocation error");
      throw std::bad_alloc();
    };
    fails("SELECT * FROM " + marker(),
          C::failed,
          device ? R::lake_executor : R::lake_allocation,
          P::execution);
    CHECK(hits.load() > 0);
    hook = {};
  }
}

TEST_CASE_METHOD(fixture,
                 "G6: throwing observers preserve other deliveries and the SQL error",
                 "[integration][lake_scan]")
{
  auto calls    = std::make_shared<std::vector<int>>();
  auto sql      = "SELECT * FROM " + marker(99);
  auto baseline = con->Query(sql);
  REQUIRE(baseline->HasError());
  lake::on_bind_refusal(*con->context, [calls, count = 0](auto const&) mutable {
    calls->push_back(++count);
    throw std::runtime_error("bind reporter");
  });
  for (int i = 0; i < 2; ++i) {
    auto result = con->Query(sql);
    REQUIRE(result->HasError());
    CHECK(result->GetError() == baseline->GetError());
  }
  CHECK(*calls == std::vector<int>{1, 2});
  auto second = std::make_shared<lake::scan_observer>();
  auto r      = request({data("/abs/unused", 1)});
  install(r, 1);
  std::array ds{lake::declared_scan{2, r}};
  gens.push_back(lake::declare_scans(*con->context, ds, {}, {.observer = second}));
  run_ok("SET gpu_execution=false");
  sql      = "SELECT * FROM " + marker(1) + " UNION ALL SELECT * FROM " + marker(2);
  baseline = con->Query(sql);
  REQUIRE(baseline->HasError());
  // Whichever bind order DuckDB chooses, the first delivery throws.
  std::vector<int> order;
  std::vector<std::tuple<C, R, P>> failures;
  auto notify = [&](int id, lake::outcome const& o) {
    order.push_back(id);
    failures.emplace_back(o.cls, o.reason, o.phase);
    if (order.size() == 1) throw std::runtime_error("first observer");
  };
  obs->on_failure    = [&](auto const& o) { notify(1, o); };
  second->on_failure = [&](auto const& o) { notify(2, o); };
  auto result        = con->Query(sql);
  REQUIRE(result->HasError());
  CHECK(result->GetError() == baseline->GetError());
  std::sort(order.begin(), order.end());
  CHECK(order == std::vector<int>{1, 2});
  auto cause = std::make_tuple(C::failed, R::lake_executor, P::execution);
  CHECK(failures == std::vector{cause, cause});
}

TEST_CASE_METHOD(fixture,
                 "G7: a typed empty source retains its contract in the GPU dump",
                 "[integration][lake_scan]")
{
  install(request({}));
  auto dump = sirius::test::convert_query_to_dump(*con, "SELECT sum(a) FROM " + marker());
  INFO(dump);
  CHECK(dump.find("plan_cpu_replay=forbidden veto=declared_scan") != std::string::npos);
  auto pos = dump.find("contract: handle=");
  REQUIRE(pos != std::string::npos);
  auto line = dump.substr(pos, dump.find('\n', pos) - pos);
  CHECK(line.find("handle=0 ") == std::string::npos);
  CHECK(line.find(" source=sirius_lake_scan ") != std::string::npos);
  CHECK(line.find(" input=none ") != std::string::npos);
}

TEST_CASE_METHOD(fixture,
                 "G8: losing the size refusal text keeps its execution cause",
                 "[.][lake_allocation_witness]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  auto f = local(write("size", "SELECT 7::BIGINT a"));
  // Forward the opened file's real identity. Arm on the size check itself, on
  // the thread running the metadata task, not on the thread submitting SQL.
  struct sized_file : cucascade::io::io_object {
    std::shared_ptr<cucascade::io::io_object> file;
    std::size_t ordinal;
    mutable std::optional<fault> injection;
    std::string const& raw_file_cache_id() const noexcept override
    {
      return file->raw_file_cache_id();
    }
    std::string const& object_path() const noexcept override { return file->object_path(); }
    cucascade::io::object_identity identity() const override { return file->identity(); }
    std::size_t size() const noexcept override
    {
      auto bytes = file->size();
      injection.emplace(fault::every_allocation_scope, ordinal);
      return bytes;
    }
  };
  struct sized_io : sirius::test::tracking_local_ioctx {
    std::shared_ptr<sized_file> opened = std::make_shared<sized_file>();
    std::shared_ptr<cucascade::io::io_object> create_io_object(std::string path) override
    {
      opened->file = tracking_local_ioctx::create_io_object(std::move(path));
      return opened;
    }
  };
  for (std::size_t ordinal : {0, 1}) {
    auto io                      = std::make_shared<sized_io>();
    io->opened->ordinal          = ordinal;
    auto info                    = std::make_unique<scan::parquet_ingestible_table_info>();
    info->resolved_file_paths    = {f.location};
    info->names                  = {"a"};
    info->returned_types         = {sirius::logical_type::make(T::BIGINT)};
    info->column_ids             = {duckdb::ColumnIndex(0)};
    info->projected_output_count = 1;
    auto report                  = std::make_shared<lake::statement_report>();
    info->declared =
      std::make_shared<scan::declared_read>(scan::declared_read{{f.size + 1}, obs, report});
    auto reader = scan::make_ingestible(std::move(info));
    auto task   = reader->next_split_provider([io](std::string_view) { return io; });
    REQUIRE(task);
    try {
      (void)task({});
    } catch (lake::lake_scan_error const& e) {
      auto& injection = io->opened->injection;
      if (injection) (void)injection->stop();
      REQUIRE(injection);
      CHECK(injection->fired() == (ordinal == 1));
      REQUIRE(e.reason() == R::lake_object_size);
      if (ordinal == 0)
        CHECK(std::string_view(e.what()).find("declared file 0") != std::string_view::npos);
      else
        CHECK(std::string_view(e.what()) == "lake_object_size");
      auto cause = report->result();
      CHECK(std::make_tuple(cause.cls, cause.reason, cause.phase) ==
            std::make_tuple(C::failed, R::lake_object_size, P::execution));
      continue;
    }
    FAIL("no size refusal");
  }
}

TEST_CASE_METHOD(fixture,
                 "G11: losing a missing column diagnostic preserves the file schema failure",
                 "[.][lake_allocation_witness]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  REQUIRE(fault::supports_minimum());
  auto f = local(write("schema", "SELECT 7::BIGINT a"));
  std::string const missing(lake::lake_limits::max_name_bytes, 'z');
  std::size_t diagnostic_allocations = 0;
  for (std::size_t ordinal = 0; ordinal <= diagnostic_allocations; ++ordinal) {
    CAPTURE(ordinal);
    auto report                    = std::make_shared<lake::statement_report>();
    auto info                      = std::make_unique<scan::parquet_ingestible_table_info>();
    info->resolved_file_paths      = {f.location};
    info->names                    = {missing};
    info->returned_types           = {sirius::logical_type::make(T::BIGINT)};
    info->bound_types              = {duckdb::LogicalType::BIGINT};
    info->column_ids               = {duckdb::ColumnIndex(0)};
    info->projected_output_count   = 1;
    info->validate_declared_schema = true;
    info->declared =
      std::make_shared<scan::declared_read>(scan::declared_read{{f.size}, obs, report});
    // The footer has one short field. Only the refusal text needs to copy
    // the long absent name after the footer has been resolved.
    std::optional<fault> injection;
    auto counters                          = std::make_shared<scan::physical_check_counters>();
    counters->track_units                  = true;
    counters->parquet_metadata_for_testing = [&](auto const&, bool) {
      injection.emplace(fault::every_allocation_scope, ordinal);
      injection->at_least(missing.size());
    };
    info->profiles->counters = counters;
    auto io                  = sirius::test::make_test_local_ioctx();
    auto reader              = scan::make_ingestible(std::move(info));
    auto task                = reader->next_split_provider([io](std::string_view) { return io; });
    REQUIRE(task);
    bool escaped = false;
    try {
      (void)task({});
      FAIL("no schema refusal");
    } catch (lake::lake_scan_error const& e) {
      auto const attempts = injection ? injection->stop() : 0;
      CHECK(e.reason() == R::lake_file_schema);
      std::string_view text = e.what();
      if (ordinal == 0) {
        REQUIRE(injection);
        diagnostic_allocations = attempts;
        REQUIRE(diagnostic_allocations > 0);
        CHECK(text.find(missing) != text.npos);
      } else if (ordinal == 1) {
        CHECK(text.find(missing) == text.npos);
      }
    } catch (std::bad_alloc const&) {
      escaped = true;
    }
    REQUIRE(injection);
    (void)injection->stop();
    REQUIRE(injection->fired() == (ordinal != 0));
    auto cause = report->result();
    INFO("matching allocations: " << diagnostic_allocations
                                  << "; reported reason: " << lake::reason_name(cause.reason));
    CHECK_FALSE(escaped);
    CHECK(std::make_tuple(cause.cls, cause.reason, cause.phase) ==
          std::make_tuple(C::failed, R::lake_file_schema, P::execution));
  }
}

TEST_CASE_METHOD(fixture,
                 "G11: a row group without a recorded offset reports corrupt input",
                 "[integration][lake_scan]")
{
  auto f   = local(write("offset", "SELECT 7::BIGINT a"));
  auto ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);
  auto source = ctx->get_scan_manager().create_datasource(f.location);
  REQUIRE(source);
  auto original = scan::resolve_parquet_metadata(
    *source, 0, f.location, cudf::io::parquet_reader_options::builder().build());
  auto footer = std::make_shared<cudf::io::parquet::FileMetaData>(*original->file_metadata());
  REQUIRE(footer->row_groups.size() == 1);
  auto& group = footer->row_groups.front();
  REQUIRE(group.columns.size() == 1);
  auto& chunk = group.columns.front().meta_data;
  REQUIRE(chunk.data_page_offset > 0);
  group.file_offset      = 0;
  chunk.data_page_offset = chunk.dictionary_page_offset = chunk.index_page_offset = 0;
  auto altered = std::make_shared<scan::parquet_metadata>(footer,
                                                          original->footer_byte_len(),
                                                          original->encryption_evidence,
                                                          original->original_schema,
                                                          original->arrow_schema,
                                                          original->original_logical_annotations,
                                                          original->built_for_identity);
  // Registration keeps the first artifact for a given identity and write epoch.
  REQUIRE(source->io_ctx()->metadata_store().invalidate(source->get_io_object().object_path()));
  REQUIRE(source->store_metadata(altered));
  REQUIRE(source->metadata() == altered);
  f.ranges = span_list{{0, f.size}};
  install(request({f}));
  fails("SELECT a FROM " + marker(), C::failed, R::lake_data_corrupt, P::execution);
  CHECK(obs->footers.load() == 1);
  CHECK(obs->decodes.load() == 0);
}

TEST_CASE_METHOD(fixture,
                 "G1: a dotted collision reaches the marker as a file schema failure",
                 "[integration][lake_scan]")
{
  auto f = local(write("collision",
                       "SELECT 17::BIGINT AS \"a.b\", {'b': 701::BIGINT} AS a, "
                       "{'" +
                         std::string(768, 'z') + "': 1} AS tail"));
  install(request({f}, {column("a.b", T::BIGINT)}));
  fails("SELECT * FROM " + marker(), C::failed, R::lake_file_schema, P::execution);
  CHECK(obs->footers.load() == 1);
  CHECK(obs->decodes.load() == 0);
}

TEST_CASE_METHOD(fixture,
                 "G3 G4: a local lake open reports the local backend without a probe",
                 "[lake_route][integration]")
{
  auto f = local(write("local_backend", "SELECT 19::BIGINT a"));
  std::mutex mutex;
  std::vector<std::string> endpoints;
  obs->on_factory_request = [&](auto endpoint) {
    std::lock_guard lock(mutex);
    endpoints.emplace_back(endpoint);
  };
  install(request({f}));
  (void)ok("DESCRIBE SELECT * FROM " + marker());
  CHECK(obs->factory_requests.load() == 0);
  CHECK(obs->open_attempts.load() == 0);
  CHECK(obs->stat_attempts.load() == 0);
  CHECK(query("SELECT * FROM " + marker()) == rows{{"19"}});
  CHECK(obs->open_attempts.load() == 1);
  CHECK(obs->stat_attempts.load() == 0);
  std::lock_guard lock(mutex);
  REQUIRE_FALSE(endpoints.empty());
  CHECK(endpoints.size() == obs->factory_requests.load());
  for (auto const& endpoint : endpoints)
    CHECK(endpoint.empty());
}

TEST_CASE_METHOD(fixture,
                 "G4: before open reports the selected backend or none",
                 "[lake_route][integration]")
{
  auto f = local(write("selection", "SELECT 23::BIGINT a"));
  for (bool record : {true, false}) {
    auto declared        = std::make_shared<scan::declared_read>();
    declared->file_bytes = {f.size};
    declared->locations  = {"s3://fixture/file"};
    declared->endpoints  = {"http://declared.test"};
    declared->observer   = obs;
    declared->selected   = std::make_shared<scan::selected_backends>();
    if (record) declared->selected->record(f.location, "http://selected.test");
    std::vector<std::string> reported, locations;
    obs->before_open = [&](auto location, auto endpoint) {
      locations.emplace_back(location);
      reported.emplace_back(endpoint);
    };
    auto info                    = std::make_unique<scan::parquet_ingestible_table_info>();
    info->resolved_file_paths    = {f.location};
    info->names                  = {"a"};
    info->returned_types         = {sirius::logical_type::make(T::BIGINT)};
    info->column_ids             = {duckdb::ColumnIndex(0)};
    info->projected_output_count = 1;
    info->declared               = declared;
    auto io                      = sirius::test::make_test_local_ioctx();
    auto reader                  = scan::make_ingestible(std::move(info));
    auto task = reader->next_split_provider([io](std::string_view) { return io; });
    REQUIRE(task);
    REQUIRE(task({}));
    CHECK(locations == declared->locations);
    CHECK(reported == std::vector<std::string>{record ? "http://selected.test" : ""});
  }
}

TEST_CASE_METHOD(fixture,
                 "C13: every opened file satisfies its entire declaration before contributing",
                 "[integration][lake_scan]")
{
  auto schema = std::vector{column("a", T::BIGINT), column("flag", T::BOOLEAN)};
  auto good   = local(write("good", "SELECT 42::BIGINT a,true flag"));
  auto id     = 0;
  for (auto variant : {"missing", "type", "away", "no groups", "second", "healthy empty"}) {
    std::string_view v{variant};
    CAPTURE(v);
    std::string sql = "SELECT 99::BIGINT a";
    if (v != "missing") sql += v == "healthy empty" ? ", true flag" : ", 1::INTEGER flag";
    if (v == "no groups" || v == "healthy empty") sql += " WHERE false";
    auto f = local(write("file" + std::to_string(id), sql));
    if (v == "no groups" || v == "healthy empty") REQUIRE(footer(f.location).empty());
    std::vector<lake::data_file> files;
    if (v == "second") files.push_back(good);
    files.push_back(f);
    install(request(files, schema), ++id);
    std::string read = std::string("SELECT ") + (v == "away" ? "a" : "*") + " FROM " + marker(id);
    if (v == "healthy empty")
      CHECK(query(read).empty());
    else
      fails(read, C::failed, R::lake_file_schema, P::execution);
  }
}

TEST_CASE_METHOD(fixture,
                 "C14: a populated matching pin cannot substitute its stale rows",
                 "[integration][lake_scan]")
{
  auto path        = write("pin", "SELECT 111::BIGINT a");
  auto replacement = write("replacement", "SELECT 222::BIGINT a");
  REQUIRE(fs::file_size(path) == fs::file_size(replacement));
  std::string name = "lake_" + scratch.path().filename().string();
  struct cleanup {
    duckdb::Connection& con;
    std::string name;
    ~cleanup() { con.Query("CALL unpin_table(" + sql_literal(name) + ")"); }
  } guard{*con, name};
  run_ok("CALL pin_table(" + sql_literal(path) + ",tier='gpu',name=" + sql_literal(name) + ")");
  auto ctx = con->context->registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(ctx);
  std::vector<std::string> paths{path};
  auto pin = ctx->get_scan_manager().find_pinned_entry_for_parquet_files(paths);
  REQUIRE(pin);
  REQUIRE(pin->cache_info.matches_parquet_files(paths));
  REQUIRE(pin->num_rows == 1);
  REQUIRE_FALSE(pin->data_batches_by_column.at("a").empty());
  auto f = local(path);
  fs::rename(replacement, path);
  REQUIRE(fs::file_size(path) == f.size);
  install(request({f}));
  CHECK(query("SELECT * FROM " + marker()) == rows{{"222"}});
}

TEST_CASE_METHOD(fixture,
                 "C17: proven empty produces typed empty and SQL aggregate identities",
                 "[integration][lake_scan]")
{
  install(request({}));
  auto empty = ok("SELECT * FROM " + marker());
  REQUIRE(empty->GetTypes().size() == 1);
  CHECK(empty->GetTypes()[0] == duckdb::LogicalType::BIGINT);
  CHECK(empty->RowCount() == 0);
  CHECK(query("SELECT count(*) FROM " + marker()) == rows{{"0"}});
  auto agg = ok("SELECT count(*),sum(a) FROM " + marker());
  REQUIRE(agg->RowCount() == 1);
  CHECK(agg->Collection().GetValue(0, 0).ToString() == "0");
  CHECK(agg->Collection().GetValue(1, 0).IsNull());
  CHECK(obs->open_attempts.load() == 0);
}

TEST_CASE("C18: registry rejects changed callbacks against the genuine marker", "[lake_scan]")
{
  sirius::test::scoped_sirius_disable disable;
  duckdb::DuckDB db(nullptr);
  db.LoadStaticExtension<duckdb::SiriusExtension>();
  duckdb::Connection con(db);
  std::array batch{lake::declared_scan{7, request({data("/abs/p", 10)})}};
  (void)lake::declare_scans(*con.context, batch, {});
  auto lookup = [&] {
    auto plan  = con.ExtractPlan("SELECT * FROM sirius_lake_scan(7::BIGINT)");
    auto* node = plan.get();
    while (node->type != duckdb::LogicalOperatorType::LOGICAL_GET) {
      REQUIRE(node->children.size() == 1);
      node = node->children[0].get();
    }
    return sirius::planner::lookup_connector_classified(node->Cast<duckdb::LogicalGet>(),
                                                        *con.context);
  };
  con.BeginTransaction();
  REQUIRE(lookup().entry != nullptr);
  con.Commit();
  duckdb::ExtensionLoader loader(*db.instance, "lake_test");
  auto fake = *loader.GetTableFunction("sirius_lake_scan").functions.functions.front();
  sirius::test::replace_callback(fake, "scan");
  duckdb::CreateTableFunctionInfo change(fake);
  change.on_conflict = duckdb::OnCreateConflict::REPLACE_ON_CONFLICT;
  loader.RegisterFunction(std::move(change));
  con.BeginTransaction();
  auto rejected = lookup();
  CHECK(rejected.entry == nullptr);
  CHECK(rejected.decline == sirius::planner::lookup_decline::callback_mismatch);
  con.Commit();
}

TEST_CASE_METHOD(fixture,
                 "C19 C21: routing and opened size have distinct refusal boundaries",
                 "[integration][lake_scan]")
{
  auto f    = local(write("exact", "SELECT 5::BIGINT a"));
  auto v    = f;
  v.version = lake::object_version{lake::version_kind::strong_etag, "abc"};
  invalid([&] { install(request({v})); }, C::unsupported, R::lake_version_local);
  for (auto path : {"s3://b/k", "hdfs://x/y", "file://host/p", "rel/p"}) {
    CAPTURE(path);
    invalid(
      [&] { install(request({data(path, 1)})); },
      C::unsupported,
      std::string_view(path) == "s3://b/k" ? R::lake_store_unconfigured : R::lake_location_scheme);
  }
  install(request({data("/abs/p", 1)}), 1);
  install(request({data("file:///abs/p", 1)}), 2);
  CHECK(obs->open_attempts.load() == 0);
  install(request({f}), 3);
  CHECK(query("SELECT * FROM " + marker(3)) == rows{{"5"}});
  ++f.size;
  install(request({f}), 4);
  fails("SELECT * FROM " + marker(4), C::failed, R::lake_object_size, P::execution);
}

TEST_CASE_METHOD(fixture,
                 "C20: 64 groups and 4096 disjoint ranges have bounded ownership work",
                 "[integration][lake_scan]")
{
  auto f  = local(write("many", "SELECT range::BIGINT a FROM range(131072) ORDER BY a"));
  auto gs = footer(f.location);
  REQUIRE(gs.size() == 64);
  std::set<std::uint64_t> chosen{0};
  for (auto g : gs) {
    REQUIRE(g.rows == 2048);
    REQUIRE(chosen.insert(g.start).second);
  }
  for (std::uint64_t n = 2; chosen.size() < 4096 && n + 1 < f.size; n += 2) {
    if (!chosen.contains(n - 1) && !chosen.contains(n + 1)) chosen.insert(n);
  }
  REQUIRE(chosen.size() == 4096);
  f.ranges = span_list{};
  for (auto n : chosen) {
    REQUIRE_FALSE(chosen.contains(n + 1));
    f.ranges->push_back({n, 1});
  }
  install(request({f}));
  auto before = obs->ownership_comparisons.load();
  auto actual = query("SELECT count(*),sum(a) FROM " + marker());
  CHECK(actual == rows{{"131072", std::to_string(131072LL * 131071 / 2)}});
  auto comparisons = obs->ownership_comparisons.load() - before;
  CHECK(comparisons > 0);
  CHECK(comparisons <= 960);
}

TEST_CASE_METHOD(fixture,
                 "C22: corrupt footer unsupported codec and missing evidence stay distinct",
                 "[integration][lake_scan]")
{
  auto healthy = local(write("healthy", "SELECT 7::BIGINT a"));
  auto bad     = scratch.file("footer.parquet");
  fs::copy_file(healthy.location, bad);
  {
    std::fstream out(bad, std::ios::binary | std::ios::in | std::ios::out);
    REQUIRE(out.good());
    out.seekp(-4, std::ios::end);
    out.write("FAIL", 4);
    REQUIRE(out.good());
  }
  install(request({local(bad)}), 1);
  install(request({healthy}), 2);
  fails("SELECT * FROM " + marker(1), C::failed, R::lake_data_corrupt, P::execution);
  run_ok("SET sirius_test_synthetic_parquet_codec='LZO'");
  fails("SELECT * FROM " + marker(2), C::failed, R::lake_physical_encoding, P::execution);
  run_ok("SET sirius_test_synthetic_parquet_codec=''");
  run_ok("SET sirius_test_strip_encryption_evidence=true");
  fails("SELECT * FROM " + marker(2), C::unsupported, R::lake_missing_evidence, P::execution);
  run_ok("SET sirius_test_strip_encryption_evidence=false");
  auto opens = obs->open_attempts.load(), cpus = obs->cpu_attempts.load();
  run_ok("SET sirius_test_inject_scan_verdict='unsupported'");
  fails("SELECT * FROM " + marker(2), C::unsupported, R::lake_missing_evidence, P::validation);
  CHECK(obs->open_attempts.load() == opens);
  CHECK(obs->cpu_attempts.load() == cpus);
}
}  // namespace
