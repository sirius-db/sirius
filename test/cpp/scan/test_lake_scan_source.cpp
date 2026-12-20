// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "io/path_utils.hpp"
#include "op/scan/lake/lake_scan_catalog.hpp"
#include "op/scan/parquet_gpu_ingestible.hpp"
#include "op/scan/parquet_metadata.hpp"
#include "op/scan/table_scan/scan_contract.hpp"
#include "planner/connector_registry.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_context.hpp"
#include "sirius_extension.hpp"
#include "transparent/replay_admission.hpp"
#include "utils/host_allocation_fault.hpp"
#include "utils/lake_marker_fixture.hpp"
#include "utils/pipeline_conversion_test_utils.hpp"
#include "utils/scan_callback_replacements.hpp"
#include "utils/tracking_local_ioctx.hpp"

#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_schema.hpp>

#include <rmm/error.hpp>

#include <cucascade/io/cache/metadata_store.hpp>
#include <cucascade/io/io_context.hpp>
#include <duckdb/catalog/catalog_entry/table_function_catalog_entry.hpp>
#include <duckdb/main/extension/extension_loader.hpp>
#include <duckdb/parser/parsed_data/create_table_function_info.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/parser/statement/multi_statement.hpp>
#include <duckdb/planner/operator/logical_get.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace {
using namespace sirius::test::lake_marker;
using sirius::test::execution_path;
using sirius::test::get_registered_sirius_context;
using sirius::test::get_transparent_execution_stats;
using sirius::test::require_execution_path;
using sirius::test::scoped_sirius_setting;
using sirius::test::sql_literal;
namespace fs    = std::filesystem;
using span_list = std::vector<lake::byte_range>;

TEST_CASE_METHOD(
  fixture,
  "G11: context selection preserves typed failures and attributes unknown ones by route",
  "[lake_route]")
{
  auto check_note =
    [](
      std::exception_ptr original, bool routed, std::optional<R> replacement, R reported, P phase) {
      scan::declared_read d;
      d.report = std::make_shared<lake::statement_report>();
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
    check_note(exception(lake::lake_scan_error(R::lake_object_version, P::execution, "version")),
               routed,
               {},
               R::lake_object_version,
               P::execution);
    check_note(exception(std::bad_alloc{}), routed, {}, R::lake_allocation, P::execution);
    check_note(exception(rmm::bad_alloc("device")), routed, {}, R::lake_internal, P::validation);
    check_note(exception(std::logic_error("route")),
               routed,
               R::lake_internal,
               R::lake_internal,
               P::execution);
  }
  check_note(exception(std::runtime_error("backend")), true, R::lake_io, R::lake_io, P::execution);
  check_note(exception(std::runtime_error("local")), false, {}, R::lake_internal, P::validation);

  scan::prepare_remote_read_errors();
  {
    scan::declared_read d;
    d.report = std::make_shared<lake::statement_report>();
    try {
      scan::rethrow_io_context_failure(
        d,
        true,
        exception(lake::lake_scan_error(R::lake_credentials, P::execution, "secret-canary")));
      FAIL("expected routed lake_scan_error replacement");
    } catch (scan::declared_read_error const& e) {
      CHECK(e.reason() == R::lake_credentials);
      CHECK(std::string_view{e.what()}.find("secret-canary") == std::string_view::npos);
      CHECK(d.report->result().reason == R::lake_credentials);
    }
  }
  {
    scan::declared_read d;
    d.report = std::make_shared<lake::statement_report>();
    try {
      scan::rethrow_io_context_failure(d, true, exception(rmm::bad_alloc("secret-rmm-canary")));
      FAIL("expected routed rmm::bad_alloc escape");
    } catch (rmm::bad_alloc const& e) {
      CHECK(dynamic_cast<scan::remote_allocation const*>(&e) != nullptr);
      CHECK(std::string_view{e.what()}.find("secret-rmm-canary") == std::string_view::npos);
      CHECK(d.report->result().phase == P::validation);
    }
  }
  {
    scan::declared_read d;
    d.report = std::make_shared<lake::statement_report>();
    try {
      scan::rethrow_io_context_failure(d, true, exception(rmm::out_of_memory("secret-oom-canary")));
      FAIL("expected routed rmm::out_of_memory escape");
    } catch (rmm::out_of_memory const& e) {
      CHECK(dynamic_cast<scan::remote_allocation const*>(&e) != nullptr);
      CHECK(std::string_view{e.what()}.find("secret-oom-canary") == std::string_view::npos);
      CHECK(d.report->result().phase == P::validation);
    }
  }

  auto const f             = local(write("open_boundary", "SELECT 61::BIGINT a"));
  auto const local_io      = sirius::test::make_test_local_ioctx();
  std::string const loc    = "s3://open-canary-bucket/open-canary-key";
  std::string const ep     = "http://127.0.0.1:9";
  std::string const chosen = "http://127.0.0.1:10";
  auto make_remote_read    = [&](std::stop_token stop = {}) {
    scan::declared_read d;
    d.file_bytes = {f.size};
    d.locations  = {loc};
    d.endpoints  = {ep};
    d.strong_tags.resize(1);
    d.observer = std::make_shared<lake::scan_observer>();
    d.report   = std::make_shared<lake::statement_report>();
    d.selected = std::make_shared<scan::selected_backends>();
    d.selected->record(f.location, chosen);
    d.stop = std::move(stop);
    return d;
  };

  {
    std::stop_source stopped;
    stopped.request_stop();
    auto d            = make_remote_read(stopped.get_token());
    std::size_t calls = 0, issued = 0, verified = 0;
    d.observer->after_open_issued   = [&](auto) { ++issued; };
    d.observer->after_verified_open = [&](auto, auto) { ++verified; };
    REQUIRE_THROWS_AS(scan::open_declared_file(d,
                                               0,
                                               f.location,
                                               [&]() -> std::shared_ptr<cucascade::io::datasource> {
                                                 ++calls;
                                                 return nullptr;
                                               }),
                      lake::lake_scan_error);
    CHECK(calls == 0);
    CHECK(issued == 0);
    CHECK(verified == 0);
    CHECK(d.observer->open_attempts.load() == 0);
    CHECK(d.observer->stat_attempts.load() == 0);
    CHECK(d.report->result().reason == R::lake_cancelled);
  }
  {
    std::stop_source task_stopped;
    task_stopped.request_stop();
    auto d            = make_remote_read();
    std::size_t calls = 0, issued = 0;
    d.observer->after_open_issued = [&](auto) { ++issued; };
    REQUIRE_THROWS_AS(scan::open_declared_file(
                        d,
                        0,
                        f.location,
                        [&]() -> std::shared_ptr<cucascade::io::datasource> {
                          ++calls;
                          return nullptr;
                        },
                        task_stopped.get_token()),
                      std::system_error);
    CHECK(calls == 0);
    CHECK(issued == 0);
    CHECK(d.observer->open_attempts.load() == 0);
  }
  {
    auto d            = make_remote_read();
    std::size_t calls = 0, issued = 0, verified = 0;
    d.observer->before_open         = [&](auto, auto) { throw std::runtime_error("before-open"); };
    d.observer->after_open_issued   = [&](auto) { ++issued; };
    d.observer->after_verified_open = [&](auto, auto) { ++verified; };
    REQUIRE_THROWS_AS(scan::open_declared_file(d,
                                               0,
                                               f.location,
                                               [&]() -> std::shared_ptr<cucascade::io::datasource> {
                                                 ++calls;
                                                 return nullptr;
                                               }),
                      std::runtime_error);
    CHECK(calls == 0);
    CHECK(issued == 0);
    CHECK(verified == 0);
    CHECK(d.observer->open_attempts.load() == 0);
  }
  {
    auto d = make_remote_read();
    std::vector<std::string> sequence;
    d.observer->before_open = [&](auto l, auto e) {
      CHECK(l == loc);
      CHECK(e == chosen);
      sequence.emplace_back("before_open");
    };
    d.observer->after_open_issued = [&](auto l) {
      CHECK(l == loc);
      sequence.emplace_back("after_open_issued");
      throw std::runtime_error("diagnostic-observer-throw");
    };
    d.observer->after_verified_open = [&](auto l, auto h) {
      CHECK(l == loc);
      CHECK(h > 0);
      sequence.emplace_back("after_verified_open");
    };
    std::size_t calls = 0;
    auto ds           = scan::open_declared_file(
      d, 0, f.location, [&]() -> std::shared_ptr<cucascade::io::datasource> {
        ++calls;
        sequence.emplace_back("open");
        return sirius::io::open_datasource(
          local_io, f.location, cucascade::io::open_hint::parquet_footer_probe);
      });
    REQUIRE(ds != nullptr);
    CHECK(calls == 1);
    CHECK(d.observer->open_attempts.load() == 1);
    CHECK(d.observer->stat_attempts.load() == 1);
    CHECK(sequence == std::vector<std::string>{
                        "before_open", "open", "after_open_issued", "after_verified_open"});
  }
  {
    std::stop_source late_stop;
    auto d = make_remote_read(late_stop.get_token());
    d.report->watch(d.stop);
    std::size_t calls = 0, issued = 0;
    d.observer->after_open_issued = [&](auto) { ++issued; };
    REQUIRE_THROWS_AS(
      scan::open_declared_file(d,
                               0,
                               f.location,
                               [&]() -> std::shared_ptr<cucascade::io::datasource> {
                                 ++calls;
                                 throw std::runtime_error("primary-source-failure-canary");
                               }),
      scan::declared_read_error);
    CHECK(calls == 1);
    CHECK(issued == 1);
    CHECK_FALSE(d.report->stop_requested());
    CHECK(d.report->result().cls == C::failed);
    CHECK(d.report->result().reason == R::lake_io);
    CHECK(d.report->result().phase == P::execution);

    late_stop.request_stop();
    CHECK(d.report->stop_requested());
    REQUIRE_THROWS_AS(d.check_stop(), lake::lake_scan_error);
    auto const preserved = d.report->result();
    CHECK(preserved.cls == C::failed);
    CHECK(preserved.reason == R::lake_io);
    CHECK(preserved.phase == P::execution);
  }
  for (int mode : {0, 1, 2, 3, 4}) {
    CAPTURE(mode);
    auto d = make_remote_read();
    if (mode == 4) ++d.file_bytes[0];
    std::size_t calls = 0, issued = 0, verified = 0;
    d.observer->after_open_issued = [&](auto l) {
      CHECK(l == loc);
      ++issued;
      throw std::runtime_error("observer-cannot-mask");
    };
    d.observer->after_verified_open = [&](auto, auto) { ++verified; };
    auto invoke                     = [&] {
      return scan::open_declared_file(
        d, 0, f.location, [&]() -> std::shared_ptr<cucascade::io::datasource> {
          ++calls;
          if (mode == 0) throw std::runtime_error("secret-open-canary");
          if (mode == 1) throw std::bad_alloc{};
          if (mode == 2) throw rmm::bad_alloc("secret-open-canary");
          if (mode == 3) throw rmm::out_of_memory("secret-open-canary");
          return sirius::io::open_datasource(
            local_io, f.location, cucascade::io::open_hint::parquet_footer_probe);
        });
    };
    if (mode == 0) {
      try {
        (void)invoke();
        FAIL("expected ordinary remote open failure");
      } catch (scan::declared_read_error const& e) {
        CHECK(e.reason() == R::lake_io);
        CHECK(std::string_view{e.what()}.find("secret-open-canary") == std::string_view::npos);
        CHECK(d.report->result().reason == R::lake_io);
      }
    } else if (mode == 1) {
      REQUIRE_THROWS_AS(invoke(), std::bad_alloc);
      CHECK(d.report->result().reason == R::lake_allocation);
    } else if (mode == 2) {
      try {
        (void)invoke();
        FAIL("expected non-OOM RMM escape");
      } catch (rmm::bad_alloc const& e) {
        CHECK(dynamic_cast<scan::remote_allocation const*>(&e) != nullptr);
        CHECK(dynamic_cast<rmm::out_of_memory const*>(&e) == nullptr);
        CHECK(std::string_view{e.what()}.find("secret-open-canary") == std::string_view::npos);
        CHECK(d.report->result().phase == P::validation);
      }
    } else if (mode == 3) {
      try {
        (void)invoke();
        FAIL("expected RMM OOM escape");
      } catch (rmm::out_of_memory const& e) {
        CHECK(dynamic_cast<scan::remote_allocation const*>(&e) != nullptr);
        CHECK(std::string_view{e.what()}.find("secret-open-canary") == std::string_view::npos);
        CHECK(d.report->result().phase == P::validation);
      }
    } else {
      try {
        (void)invoke();
        FAIL("expected declared size refusal");
      } catch (lake::lake_scan_error const& e) {
        CHECK(e.reason() == R::lake_object_size);
      }
    }
    CHECK(calls == 1);
    CHECK(issued == 1);
    CHECK(verified == 0);
    CHECK(d.observer->open_attempts.load() == 1);
    CHECK(d.observer->stat_attempts.load() == 1);
  }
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

struct observer_snapshot {
  std::uint64_t opens;
  std::uint64_t footers;
  std::uint64_t decodes;
  std::uint64_t cpus;
  std::uint64_t comparisons;
};

observer_snapshot take_observer(lake::scan_observer const& obs)
{
  return {obs.open_attempts.load(),
          obs.footers.load(),
          obs.decodes.load(),
          obs.cpu_attempts.load(),
          obs.ownership_comparisons.load()};
}

struct scoped_lake_input_hook {
  std::shared_ptr<scan::physical_check_counters> counters;
  decltype(scan::physical_check_counters::lake_input_for_testing) previous;
  std::shared_ptr<std::atomic<std::uint64_t>> hits =
    std::make_shared<std::atomic<std::uint64_t>>(0);

  scoped_lake_input_hook(duckdb::Connection& con,
                         std::string target_path,
                         scan::lake_input_point target_point)
    : counters(get_registered_sirius_context(con)->physical_counters()),
      previous(std::move(counters->lake_input_for_testing))
  {
    REQUIRE(counters != nullptr);
    counters->lake_input_for_testing =
      [matched = hits, expected_path = std::move(target_path), target_point](
        std::string const& resolved_path, scan::lake_input_point point) {
        if (point != target_point || resolved_path != expected_path) { return false; }
        matched->fetch_add(1, std::memory_order_relaxed);
        return true;
      };
  }

  ~scoped_lake_input_hook()
  {
    if (counters) { counters->lake_input_for_testing = std::move(previous); }
  }

  scoped_lake_input_hook(scoped_lake_input_hook const&)            = delete;
  scoped_lake_input_hook& operator=(scoped_lake_input_hook const&) = delete;

  [[nodiscard]] std::uint64_t count() const noexcept
  {
    return hits->load(std::memory_order_relaxed);
  }
};

rows range_rows(std::int64_t begin, std::int64_t end)
{
  rows out;
  out.reserve(static_cast<std::size_t>(end - begin));
  for (std::int64_t v = begin; v < end; ++v) {
    out.push_back({std::to_string(v)});
  }
  std::sort(out.begin(), out.end());
  return out;
}

TEST_CASE_METHOD(fixture,
                 "LC1: malformed compact footer vs public source mismatch",
                 "[integration][lake_scan]")
{
  auto healthy           = local(write("lc1_healthy", "SELECT 19::BIGINT AS a"));
  auto const corrupt_loc = scratch.file("lc1_corrupt_compact.parquet");
  {
    constexpr char corrupt_bytes[] =
      "PAR1"
      "\x1d"
      "\x01\x00\x00\x00"
      "PAR1";
    std::ofstream out(corrupt_loc, std::ios::binary);
    out.write(corrupt_bytes, sizeof(corrupt_bytes) - 1);
    out.close();
    REQUIRE(out.good());
  }
  auto corrupt = local(corrupt_loc);
  REQUIRE(corrupt.size == 13);

  scoped_sirius_setting const fallback_on{*con, "enable_duckdb_fallback", true};
  install(request({corrupt}), 1);
  install(request({healthy}), 2);
  REQUIRE(take_observer(*obs).opens == 0);

  auto const obs_before_bad   = take_observer(*obs);
  auto const stats_before_bad = get_transparent_execution_stats(*con);
  fails("SELECT * FROM " + marker(1), C::failed, R::lake_data_corrupt, P::execution);
  auto const obs_after_bad   = take_observer(*obs);
  auto const stats_after_bad = get_transparent_execution_stats(*con);
  CHECK(obs_after_bad.opens == obs_before_bad.opens + 1);
  CHECK(obs_after_bad.footers == obs_before_bad.footers);
  CHECK(obs_after_bad.decodes == obs_before_bad.decodes);
  CHECK(obs_after_bad.cpus == obs_before_bad.cpus);
  CHECK(stats_after_bad.fallbacks == stats_before_bad.fallbacks);
  CHECK(stats_after_bad.runtime_fallbacks == stats_before_bad.runtime_fallbacks);

  auto const obs_before_ok   = take_observer(*obs);
  auto const stats_before_ok = get_transparent_execution_stats(*con);
  auto const failures_before = seen->snapshot().size();
  CHECK(query("SELECT * FROM " + marker(2)) == rows{{"19"}});
  auto const obs_after_ok   = take_observer(*obs);
  auto const stats_after_ok = get_transparent_execution_stats(*con);
  CHECK(seen->snapshot().size() == failures_before);
  CHECK(obs_after_ok.opens == obs_before_ok.opens + 1);
  CHECK(obs_after_ok.footers == obs_before_ok.footers + 1);
  CHECK(obs_after_ok.decodes == obs_before_ok.decodes + 1);
  CHECK(obs_after_ok.cpus == obs_before_ok.cpus);
  require_execution_path(stats_before_ok, stats_after_ok, execution_path::gpu);
}

TEST_CASE_METHOD(fixture,
                 "LC2: repaired foreign footer vs final opened identity",
                 "[integration][lake_scan]")
{
  auto f        = local(write("lc2_identity", "SELECT 23::BIGINT AS a, 29::BIGINT AS b"));
  auto& manager = get_registered_sirius_context(*con)->get_scan_manager();
  auto source   = manager.create_datasource(f.location);
  REQUIRE(source != nullptr);
  REQUIRE(source->io_ctx() != nullptr);
  (void)source->io_ctx()->metadata_store().invalidate(source->get_io_object().object_path());

  auto foreign = std::make_shared<scan::parquet_metadata>(nullptr,
                                                          64,
                                                          scan::parquet_encryption_evidence{},
                                                          std::vector<std::uint8_t>{},
                                                          std::string{},
                                                          std::vector<std::uint8_t>{},
                                                          "foreign-open",
                                                          std::vector<std::uint8_t>{});
  REQUIRE(source->store_metadata(foreign));
  REQUIRE(source->metadata() == foreign);

  scoped_sirius_setting const fallback_on{*con, "enable_duckdb_fallback", true};
  auto req = request({f}, {column("a", T::BIGINT), column("b", T::BIGINT)});
  install(req, 10);
  REQUIRE(take_observer(*obs).opens == 0);

  auto const obs_before_repair   = take_observer(*obs);
  auto const stats_before_repair = get_transparent_execution_stats(*con);
  auto const failures_before     = seen->snapshot().size();
  CHECK(query("SELECT a, b FROM " + marker(10)) == rows{{"23", "29"}});
  auto const obs_after_repair   = take_observer(*obs);
  auto const stats_after_repair = get_transparent_execution_stats(*con);
  CHECK(seen->snapshot().size() == failures_before);
  CHECK(obs_after_repair.opens == obs_before_repair.opens + 1);
  CHECK(obs_after_repair.footers == obs_before_repair.footers + 1);
  CHECK(obs_after_repair.decodes == obs_before_repair.decodes + 1);
  CHECK(obs_after_repair.cpus == obs_before_repair.cpus);
  require_execution_path(stats_before_repair, stats_after_repair, execution_path::gpu);

  auto repaired = std::dynamic_pointer_cast<scan::parquet_metadata>(source->metadata());
  REQUIRE(repaired != nullptr);
  CHECK(repaired != foreign);
  CHECK(repaired->built_for_identity == source->get_io_object().identity_cache_key());

  {
    scoped_lake_input_hook hook{*con, f.location, scan::lake_input_point::resolved_identity};
    CHECK(hook.counters->track_units.load(std::memory_order_relaxed));
    auto const obs_before_neg   = take_observer(*obs);
    auto const stats_before_neg = get_transparent_execution_stats(*con);
    fails("SELECT a, b FROM " + marker(10), C::failed, R::lake_opened_identity, P::execution);
    auto const obs_after_neg   = take_observer(*obs);
    auto const stats_after_neg = get_transparent_execution_stats(*con);
    CHECK(hook.count() == 1);
    CHECK(obs_after_neg.opens == obs_before_neg.opens + 1);
    CHECK(obs_after_neg.footers == obs_before_neg.footers);
    CHECK(obs_after_neg.decodes == obs_before_neg.decodes);
    CHECK(obs_after_neg.cpus == obs_before_neg.cpus);
    CHECK(stats_after_neg.fallbacks == stats_before_neg.fallbacks);
    CHECK(stats_after_neg.runtime_fallbacks == stats_before_neg.runtime_fallbacks);

    auto cached_after = std::dynamic_pointer_cast<scan::parquet_metadata>(source->metadata());
    REQUIRE(cached_after == repaired);
    CHECK(cached_after->built_for_identity == source->get_io_object().identity_cache_key());
  }
}

TEST_CASE_METHOD(fixture,
                 "LC3: missing and EOF starts vs valid half-open ownership",
                 "[integration][lake_scan]")
{
  auto f      = local(write("lc3_ranges", "SELECT i::BIGINT AS a FROM range(8192) t(i)"));
  auto groups = footer(f.location);
  REQUIRE(groups.size() == 4);
  for (std::size_t g = 0; g < groups.size(); ++g) {
    REQUIRE(groups[g].rows == 2048);
    REQUIRE(groups[g].start > 0);
    REQUIRE(groups[g].start < f.size);
    if (g > 0) { REQUIRE(groups[g].start > groups[g - 1].start + 1); }
  }

  auto& manager = get_registered_sirius_context(*con)->get_scan_manager();
  auto source   = manager.create_datasource(f.location);
  REQUIRE(source != nullptr);
  REQUIRE(source->io_ctx() != nullptr);
  auto original = scan::resolve_parquet_metadata(
    *source, 0, f.location, cudf::io::parquet_reader_options::builder().build());
  REQUIRE(original != nullptr);
  REQUIRE(original->file_metadata()->row_groups.size() == 4);

  scoped_sirius_setting const fallback_on{*con, "enable_duckdb_fallback", true};
  std::int64_t next_id = 20;
  auto read_ranges     = [&](span_list assigned) {
    auto ranged   = f;
    ranged.ranges = std::move(assigned);
    auto const id = next_id++;
    install(request({ranged}), id);
    auto const obs_before   = take_observer(*obs);
    auto const stats_before = get_transparent_execution_stats(*con);
    auto const out          = query("SELECT a FROM " + marker(id));
    auto const obs_after    = take_observer(*obs);
    auto const stats_after  = get_transparent_execution_stats(*con);
    CHECK(obs_after.opens == obs_before.opens + 1);
    CHECK(obs_after.footers == obs_before.footers + 1);
    CHECK(obs_after.comparisons > obs_before.comparisons);
    CHECK(obs_after.cpus == obs_before.cpus);
    require_execution_path(stats_before, stats_after, execution_path::gpu);
    return out;
  };

  CHECK(read_ranges({{groups[0].start + 1, groups[1].start - (groups[0].start + 1)}}).empty());
  CHECK(read_ranges({{groups[0].start, groups[1].start - groups[0].start}}) == range_rows(0, 2048));
  CHECK(read_ranges({{groups[1].start, groups[2].start - groups[1].start}}) ==
        range_rows(2048, 4096));
  auto expected_0_and_2 = range_rows(0, 2048);
  auto group_2_rows     = range_rows(4096, 6144);
  expected_0_and_2.insert(expected_0_and_2.end(), group_2_rows.begin(), group_2_rows.end());
  std::sort(expected_0_and_2.begin(), expected_0_and_2.end());
  CHECK(read_ranges({{groups[0].start, 1}, {groups[2].start, 1}}) == expected_0_and_2);

  struct offset_override {
    char const* label;
    std::size_t group_index;
    std::optional<std::int64_t> file_offset;
    std::int64_t data_page_offset;
    std::int64_t index_page_offset;
    std::int64_t dictionary_page_offset;
  };

  auto publish_override = [&](offset_override const& spec) {
    auto copy   = std::make_shared<cudf::io::parquet::FileMetaData>(*original->file_metadata());
    auto& group = copy->row_groups.at(spec.group_index);
    REQUIRE_FALSE(group.columns.empty());
    group.file_offset            = spec.file_offset;
    auto& chunk                  = group.columns.front().meta_data;
    chunk.data_page_offset       = spec.data_page_offset;
    chunk.index_page_offset      = spec.index_page_offset;
    chunk.dictionary_page_offset = spec.dictionary_page_offset;
    auto altered                 = std::make_shared<scan::parquet_metadata>(copy,
                                                            original->footer_byte_len(),
                                                            original->encryption_evidence,
                                                            original->original_schema,
                                                            original->arrow_schema,
                                                            original->original_logical_annotations,
                                                            original->built_for_identity,
                                                            original->original_required_fields);
    REQUIRE(source->io_ctx()->metadata_store().invalidate(source->get_io_object().object_path()));
    REQUIRE(source->store_metadata(altered));
    REQUIRE(source->metadata() == altered);
    return altered;
  };

  struct restore_cache {
    std::shared_ptr<cucascade::io::datasource> ds;
    ~restore_cache()
    {
      if (ds && ds->io_ctx()) {
        (void)ds->io_ctx()->metadata_store().invalidate(ds->get_io_object().object_path());
      }
    }
  } cleanup_cache{source};

  auto const eof      = static_cast<std::int64_t>(f.size);
  auto const rg2_real = static_cast<std::int64_t>(groups[2].start);

  (void)publish_override({"least positive on unowned group beats larger candidates",
                          2,
                          eof + 32,
                          0,
                          rg2_real,
                          eof + 64});
  CHECK(read_ranges({{groups[0].start, 1}}) == range_rows(0, 2048));

  offset_override const invalid_cases[] = {
    {"unowned group with all zero offsets", 2, 0, 0, 0, 0},
    {"owned group with absent file_offset and nonpositive page offsets", 0, std::nullopt, 0, -4, 0},
    {"file_offset at EOF as sole positive candidate on unowned group", 2, eof, 0, 0, 0},
    {"data_page_offset at EOF as least positive candidate", 0, eof + 9, eof, 0, eof + 15},
    {"index_page_offset at EOF as least positive candidate on unowned group",
     2,
     std::nullopt,
     0,
     eof,
     eof + 11},
    {"dictionary_page_offset at EOF as least positive candidate", 0, 0, eof + 7, 0, eof},
    {"beyond EOF on unowned group outside requested interval", 2, eof + 17, 0, eof + 33, 0},
    {"beyond EOF on owned group", 0, std::nullopt, eof + 1, 0, 0},
  };

  for (auto const& spec : invalid_cases) {
    CAPTURE(spec.label);
    (void)publish_override(spec);
    auto ranged   = f;
    ranged.ranges = span_list{{groups[0].start, 1}};
    auto const id = next_id++;
    install(request({ranged}), id);
    auto const obs_before   = take_observer(*obs);
    auto const stats_before = get_transparent_execution_stats(*con);
    fails("SELECT a FROM " + marker(id), C::failed, R::lake_data_corrupt, P::execution);
    auto const obs_after   = take_observer(*obs);
    auto const stats_after = get_transparent_execution_stats(*con);
    CHECK(obs_after.opens == obs_before.opens + 1);
    CHECK(obs_after.footers == obs_before.footers + 1);
    CHECK(obs_after.decodes == obs_before.decodes);
    CHECK(obs_after.cpus == obs_before.cpus);
    CHECK(stats_after.fallbacks == stats_before.fallbacks);
    CHECK(stats_after.runtime_fallbacks == stats_before.runtime_fallbacks);
  }
}

TEST_CASE_METHOD(fixture,
                 "LC4: Lake optional storage vs bound required storage",
                 "[integration][lake_scan]")
{
  auto write_encoded = [&](bool required_storage) {
    std::optional<scoped_sirius_setting> disable_propagation;
    if (!required_storage) {
      disable_propagation.emplace(
        *con, "disabled_optimizers", std::string_view{"statistics_propagation"});
    }
    auto const path = write(required_storage ? "lc4_required" : "lc4_optional",
                            "SELECT 17::BIGINT AS id, 31::BIGINT AS extra");
    run_ok("SET gpu_execution=false");
    auto schema_rows =
      collect_rows(*ok("SELECT name, repetition_type FROM parquet_schema(" + sql_literal(path) +
                       ") WHERE name IN ('id', 'extra') ORDER BY name"),
                   false);
    run_ok("SET gpu_execution=true");
    std::string const expected_rep = required_storage ? "REQUIRED" : "OPTIONAL";
    REQUIRE(schema_rows == rows{{"extra", expected_rep}, {"id", expected_rep}});
    return local(path);
  };

  auto const optional_file = write_encoded(false);
  auto const required_file = write_encoded(true);

  auto make_col = [](std::string name, bool nullable) {
    return lake::column{std::move(name),
                        sirius::logical_type::make(T::BIGINT),
                        nullable,
                        0,
                        lake::missing_policy::required};
  };

  scoped_sirius_setting const fallback_on{*con, "enable_duckdb_fallback", true};
  std::int64_t next_id = 40;
  for (auto const& file : {optional_file, required_file}) {
    CAPTURE(file.location);
    for (bool nullable : {false, true}) {
      CAPTURE(nullable);
      auto const full_id = next_id++;
      install(request({file}, {make_col("id", nullable), make_col("extra", nullable)}), full_id);

      auto const obs_before_full   = take_observer(*obs);
      auto const stats_before_full = get_transparent_execution_stats(*con);
      CHECK(query("SELECT id, extra FROM " + marker(full_id)) == rows{{"17", "31"}});
      auto const obs_after_full   = take_observer(*obs);
      auto const stats_after_full = get_transparent_execution_stats(*con);
      CHECK(obs_after_full.opens == obs_before_full.opens + 1);
      CHECK(obs_after_full.footers == obs_before_full.footers + 1);
      CHECK(obs_after_full.decodes == obs_before_full.decodes + 1);
      CHECK(obs_after_full.cpus == obs_before_full.cpus);
      require_execution_path(stats_before_full, stats_after_full, execution_path::gpu);

      auto const proj_id = next_id++;
      install(request({file}, {make_col("id", nullable), make_col("extra", false)}), proj_id);
      auto const obs_before_proj   = take_observer(*obs);
      auto const stats_before_proj = get_transparent_execution_stats(*con);
      CHECK(query("SELECT id FROM " + marker(proj_id)) == rows{{"17"}});
      auto const obs_after_proj   = take_observer(*obs);
      auto const stats_after_proj = get_transparent_execution_stats(*con);
      CHECK(obs_after_proj.opens == obs_before_proj.opens + 1);
      CHECK(obs_after_proj.footers == obs_before_proj.footers + 1);
      CHECK(obs_after_proj.decodes == obs_before_proj.decodes + 1);
      CHECK(obs_after_proj.cpus == obs_before_proj.cpus);
      require_execution_path(stats_before_proj, stats_after_proj, execution_path::gpu);
    }
  }

  auto const absent_id = next_id++;
  install(request({optional_file}, {make_col("id", false), make_col("absent_col", true)}),
          absent_id);
  auto const obs_before_abs   = take_observer(*obs);
  auto const stats_before_abs = get_transparent_execution_stats(*con);
  fails("SELECT id FROM " + marker(absent_id), C::failed, R::lake_file_schema, P::execution);
  auto const obs_after_abs   = take_observer(*obs);
  auto const stats_after_abs = get_transparent_execution_stats(*con);
  CHECK(obs_after_abs.opens == obs_before_abs.opens + 1);
  CHECK(obs_after_abs.footers == obs_before_abs.footers + 1);
  CHECK(obs_after_abs.decodes == obs_before_abs.decodes);
  CHECK(obs_after_abs.cpus == obs_before_abs.cpus);
  CHECK(stats_after_abs.fallbacks == stats_before_abs.fallbacks);
  CHECK(stats_after_abs.runtime_fallbacks == stats_before_abs.runtime_fallbacks);
}

TEST_CASE_METHOD(fixture,
                 "LC5: missing split schema bit vs valid consumption",
                 "[integration][lake_scan]")
{
  auto f_bad = local(write("lc5_bad", "SELECT 41::BIGINT AS a, 'alpha'::VARCHAR AS b"));
  auto f_ok  = local(write("lc5_twin", "SELECT 43::BIGINT AS a, 'twin'::VARCHAR AS b"));

  std::vector<lake::column> const cols{column("a", T::BIGINT), column("b", T::VARCHAR)};
  auto req_bad = request({f_bad}, cols);
  auto req_ok  = request({f_ok}, cols);
  install(req_bad, 51);
  install(req_ok, 52);

  (void)check_plan(51, req_bad);
  auto const after_plan = take_observer(*obs);
  CHECK(after_plan.opens == 0);
  CHECK(after_plan.footers == 0);
  CHECK(after_plan.decodes == 0);
  CHECK(after_plan.cpus == 0);

  scoped_sirius_setting const fallback_on{*con, "enable_duckdb_fallback", true};
  auto const cert_idx =
    static_cast<std::size_t>(sirius::transparent::late_failure_cause::certificate);

  {
    scoped_lake_input_hook hook{*con, f_bad.location, scan::lake_input_point::split_schema};
    CHECK(hook.counters->track_units.load(std::memory_order_relaxed));

    auto const obs_before_twin   = take_observer(*obs);
    auto const stats_before_twin = get_transparent_execution_stats(*con);
    auto const failures_before   = seen->snapshot().size();
    CHECK(query("SELECT a, b FROM " + marker(52)) == rows{{"43", "twin"}});
    auto const obs_after_twin   = take_observer(*obs);
    auto const stats_after_twin = get_transparent_execution_stats(*con);
    CHECK(hook.count() == 0);
    CHECK(seen->snapshot().size() == failures_before);
    CHECK(obs_after_twin.opens == obs_before_twin.opens + 1);
    CHECK(obs_after_twin.footers == obs_before_twin.footers + 1);
    CHECK(obs_after_twin.decodes == obs_before_twin.decodes + 1);
    CHECK(obs_after_twin.cpus == obs_before_twin.cpus);
    require_execution_path(stats_before_twin, stats_after_twin, execution_path::gpu);

    auto const obs_before_neg   = take_observer(*obs);
    auto const stats_before_neg = get_transparent_execution_stats(*con);
    fails("SELECT a, b FROM " + marker(51), C::failed, R::lake_certificate_mismatch, P::execution);
    auto const obs_after_neg   = take_observer(*obs);
    auto const stats_after_neg = get_transparent_execution_stats(*con);
    CHECK(hook.count() == 1);
    CHECK(obs_after_neg.opens == obs_before_neg.opens + 1);
    CHECK(obs_after_neg.footers == obs_before_neg.footers + 1);
    CHECK(obs_after_neg.decodes == obs_before_neg.decodes);
    CHECK(obs_after_neg.cpus == obs_before_neg.cpus);
    CHECK(stats_after_neg.certificate_incompletes == stats_before_neg.certificate_incompletes + 1);
    CHECK(stats_after_neg.certificate_mismatches == stats_before_neg.certificate_mismatches);
    CHECK(stats_after_neg.late_failures[cert_idx] == stats_before_neg.late_failures[cert_idx] + 1);
    CHECK(stats_after_neg.late_replays[cert_idx] == stats_before_neg.late_replays[cert_idx]);
    CHECK(stats_after_neg.fallbacks == stats_before_neg.fallbacks);
    CHECK(stats_after_neg.runtime_fallbacks == stats_before_neg.runtime_fallbacks);
  }

  auto const obs_before_restored   = take_observer(*obs);
  auto const stats_before_restored = get_transparent_execution_stats(*con);
  CHECK(query("SELECT a, b FROM " + marker(51)) == rows{{"41", "alpha"}});
  auto const obs_after_restored   = take_observer(*obs);
  auto const stats_after_restored = get_transparent_execution_stats(*con);
  CHECK(obs_after_restored.opens == obs_before_restored.opens + 1);
  CHECK(obs_after_restored.footers == obs_before_restored.footers + 1);
  CHECK(obs_after_restored.decodes == obs_before_restored.decodes + 1);
  CHECK(obs_after_restored.cpus == obs_before_restored.cpus);
  require_execution_path(stats_before_restored, stats_after_restored, execution_path::gpu);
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
  auto g               = admit({{1, r}});
  auto const installed = lookup(1).value;
  auto const expected  = lake::canonical_identity(*r);
  REQUIRE(installed != nullptr);
  REQUIRE(installed->files().size() == 1);
  CHECK(installed->files()[0].location == "/abs/p");
  CHECK(installed->files()[0].size == 128);
  CHECK(installed->identity_bytes() == r->identity_bytes());
  CHECK(lake::canonical_identity(*installed) == expected);
  auto reject =
    [&](std::vector<lake::declared_scan> batch, C cls, R reason, lake::lake_limits limits = {}) {
      invalid([&] { admit(batch, limits); }, cls, reason);
      for (int id : {2, 3, 4})
        invalid([&] { (void)lookup(id); }, C::invalid, R::lake_scan_undeclared);
      auto const current = lookup(1);
      REQUIRE(current.generation == g);
      REQUIRE(current.value == installed);
      CHECK(lake::canonical_identity(*current.value) == expected);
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
                                                          original->built_for_identity,
                                                          original->original_required_fields);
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
  auto f                            = local(write("selection", "SELECT 23::BIGINT a"));
  std::string const owned_location  = "s3://fixture/file";
  std::string const owned_endpoint  = "http://declared.test";
  std::string const chosen_endpoint = "http://selected.test";
  for (bool record : {true, false}) {
    auto declared        = std::make_shared<scan::declared_read>();
    declared->file_bytes = {f.size};
    declared->locations  = {owned_location};
    declared->endpoints  = {owned_endpoint};
    declared->observer   = obs;
    declared->selected   = std::make_shared<scan::selected_backends>();
    if (record) declared->selected->record(f.location, chosen_endpoint);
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
    REQUIRE(locations.size() == declared->locations.size());
    for (std::size_t i = 0; i < locations.size(); ++i)
      CHECK(locations[i] == declared->locations[i]);
    CHECK(reported == std::vector<std::string>{record ? chosen_endpoint : ""});
  }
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
                 "An installed lake scan keeps its request when the caller replaces it",
                 "[integration][lake_scan]")
{
  auto const a_file           = local(write("alias_a", "SELECT 11::BIGINT a"));
  auto const b_file           = local(write("alias_b", "SELECT 22::BIGINT a"));
  auto const expected_a       = request({a_file});
  auto const expected_b       = request({b_file});
  auto const expected_a_bytes = lake::canonical_identity(*expected_a);
  auto const expected_b_bytes = lake::canonical_identity(*expected_b);
  REQUIRE(a_file.location != b_file.location);
  REQUIRE_FALSE(a_file.version.has_value());
  REQUIRE_FALSE(b_file.version.has_value());
  REQUIRE(expected_a_bytes != expected_b_bytes);

  auto build_mutable = [](lake::data_file file) {
    lake::request_builder builder;
    lake::header h;
    h.profile_version = 1;
    builder.set_header(std::move(h));
    builder.add_column(column("a", T::BIGINT));
    builder.add_file(std::move(file));
    return std::move(builder).build();
  };
  auto check_describes_a = [&](lake::request const& actual) {
    REQUIRE(actual.files().size() == 1);
    CHECK(actual.files()[0].location == a_file.location);
    CHECK(actual.files()[0].size == a_file.size);
    CHECK_FALSE(actual.files()[0].version.has_value());
    CHECK(actual.identity_bytes() == expected_a->identity_bytes());
    CHECK(lake::canonical_identity(actual) == expected_a_bytes);
  };
  auto gpu_query = [&](std::int64_t id) {
    auto const cpus_before  = obs->cpu_attempts.load();
    auto const stats_before = get_transparent_execution_stats(*con);
    auto out                = query("SELECT * FROM " + marker(id));
    auto const stats_after  = get_transparent_execution_stats(*con);
    require_execution_path(stats_before, stats_after, execution_path::gpu);
    CHECK(obs->cpu_attempts.load() == cpus_before);
    return out;
  };

  SECTION("replacement after bind keeps bound request, SQL rows and retired handle")
  {
    auto caller      = std::make_shared<lake::request>(build_mutable(a_file));
    auto const gen   = admit({{1, caller}});
    auto const bound = lake::bind_declared_scan(*con->context, 1);
    REQUIRE(bound != nullptr);
    REQUIRE(bound->entry.value != nullptr);
    CHECK(bound->entry.generation == gen);
    CHECK(bound->entry.scan_id == 1);
    check_describes_a(*bound->entry.value);
    CHECK(obs->open_attempts.load() == 0);
    CHECK(obs->stat_attempts.load() == 0);

    auto b_versioned    = b_file;
    b_versioned.version = {lake::version_kind::strong_etag, "\"v1\""};
    *caller             = build_mutable(b_versioned);
    REQUIRE(caller->files().size() == 1);
    CHECK(caller->files()[0].location == b_file.location);
    CHECK(caller->files()[0].size == b_file.size);
    REQUIRE(caller->files()[0].version.has_value());
    CHECK(caller->files()[0].version->value == "\"v1\"");
    CHECK(lake::canonical_identity(*caller) != expected_a_bytes);

    invalid([&] { admit({{2, caller}}); }, C::unsupported, R::lake_version_local);
    invalid([&] { (void)lake::find_declared_scan(*con->context, 2); },
            C::invalid,
            R::lake_scan_undeclared);
    CHECK(obs->open_attempts.load() == 0);
    CHECK(obs->stat_attempts.load() == 0);

    CHECK(bound->entry.generation == gen);
    check_describes_a(*bound->entry.value);
    auto const live = lake::find_declared_scan(*con->context, 1);
    CHECK(live.generation == gen);
    CHECK(live.scan_id == 1);
    REQUIRE(live.value != nullptr);
    check_describes_a(*live.value);

    CHECK(gpu_query(1) == rows{{"11"}});
    install(expected_b, 3);
    CHECK(gpu_query(3) == rows{{"22"}});

    lake::retire_scans(*con->context, gen);
    invalid([&] { (void)lake::find_declared_scan(*con->context, 1); },
            C::invalid,
            R::lake_scan_undeclared);
    invalid([&] { (void)lake::bind_declared_scan(*con->context, 1); },
            C::invalid,
            R::lake_scan_undeclared);
    REQUIRE(con->Query("SELECT * FROM " + marker(1))->HasError());
    CHECK(bound->entry.generation == gen);
    REQUIRE(bound->entry.value != nullptr);
    check_describes_a(*bound->entry.value);
  }

  SECTION("replacement after bind keeps certified provider identity")
  {
    auto caller      = std::make_shared<lake::request>(build_mutable(a_file));
    auto const gen   = admit({{1, caller}});
    auto const bound = lake::bind_declared_scan(*con->context, 1);
    REQUIRE(bound != nullptr);
    CHECK(bound->entry.generation == gen);
    CHECK(obs->open_attempts.load() == 0);
    CHECK(obs->stat_attempts.load() == 0);

    auto b_versioned    = b_file;
    b_versioned.version = {lake::version_kind::strong_etag, "\"v1\""};
    *caller             = build_mutable(b_versioned);
    install(expected_b, 3);
    auto const b_key = check_plan(3, expected_b);
    auto const a_key = check_plan(1, expected_a);
    CHECK(a_key != b_key);
    CHECK(obs->open_attempts.load() == 0);
    CHECK(obs->stat_attempts.load() == 0);
  }

  SECTION("replacement before first lookup or bind keeps admitted request")
  {
    auto caller    = std::make_shared<lake::request>(build_mutable(a_file));
    auto const gen = admit({{1, caller}});
    CHECK(obs->open_attempts.load() == 0);
    CHECK(obs->stat_attempts.load() == 0);

    *caller = build_mutable(b_file);
    REQUIRE(caller->files().size() == 1);
    CHECK(caller->files()[0].location == b_file.location);
    CHECK(caller->files()[0].size == b_file.size);
    CHECK_FALSE(caller->files()[0].version.has_value());
    CHECK(lake::canonical_identity(*caller) == expected_b_bytes);

    CHECK(gpu_query(1) == rows{{"11"}});
    admit({{2, caller}});
    CHECK(gpu_query(2) == rows{{"22"}});
    auto const b_key = check_plan(2, expected_b);
    auto const a_key = check_plan(1, expected_a);
    CHECK(a_key != b_key);

    auto const live = lake::find_declared_scan(*con->context, 1);
    CHECK(live.generation == gen);
    REQUIRE(live.value != nullptr);
    check_describes_a(*live.value);

    lake::retire_scans(*con->context, gen);
    invalid([&] { (void)lake::find_declared_scan(*con->context, 1); },
            C::invalid,
            R::lake_scan_undeclared);
    CHECK(gpu_query(2) == rows{{"22"}});
  }
}

}  // namespace
