// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/lake/lake_scan_catalog.hpp"
#include "op/scan/parquet_metadata.hpp"
#include "op/scan/table_scan/scan_contract.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_context.hpp"
#include "transparent/replay_admission.hpp"
#include "utils/lake_marker_fixture.hpp"

#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_schema.hpp>

#include <cucascade/io/cache/metadata_store.hpp>
#include <cucascade/io/io_context.hpp>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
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
using span_list = std::vector<lake::byte_range>;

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

}  // namespace
