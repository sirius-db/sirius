// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "helper/logical_type.hpp"
#include "op/scan/lake/lake_scan_catalog.hpp"
#include "op/scan/lake/lake_scan_request.hpp"
#include "op/scan/lake/lake_scan_validation.hpp"
#include "planner/sirius_physical_plan_generator.hpp"
#include "transparent/read_view_registry.hpp"
#include "utils/gpu_execution_fixture.hpp"
#include "utils/parquet_fixture_utils.hpp"

#include <algorithm>
#include <array>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <variant>
#include <vector>

namespace sirius::test::lake_marker {
namespace lake    = sirius::op::scan::lake;
namespace scan    = sirius::op::scan;
using request_ptr = std::shared_ptr<lake::request const>;
using T           = sirius::type_id;
using R           = lake::reason;
using C           = lake::outcome_class;
using P           = lake::phase;
using rows        = std::vector<std::vector<std::string>>;

inline lake::column column(std::string name, T type)
{
  return {std::move(name), logical_type::make(type), true, 0, lake::missing_policy::required};
}
inline lake::data_file data(std::string path, std::uint64_t bytes)
{
  lake::data_file f;
  f.location = std::move(path);
  f.size     = bytes;
  return f;
}
inline lake::data_file local(std::string const& path)
{
  return data(path, std::filesystem::file_size(path));
}
inline request_ptr request(std::vector<lake::data_file> files,
                           std::vector<lake::column> columns = {column("a", T::BIGINT)},
                           unsigned profile_version          = 1)
{
  lake::request_builder b;
  lake::header h;
  h.profile_version = profile_version;
  b.set_header(std::move(h));
  for (auto& c : columns)
    b.add_column(std::move(c));
  for (auto& f : files)
    b.add_file(std::move(f));
  return std::make_shared<lake::request const>(std::move(b).build());
}

struct events {
  std::mutex mutex;
  std::vector<std::tuple<C, R, P>> failures;
  auto snapshot()
  {
    std::lock_guard lock(mutex);
    return failures;
  }
};

struct fixture : GpuExecutionFixture {
  scratch_dir scratch{"lake_marker"};
  std::shared_ptr<events> seen             = std::make_shared<events>();
  std::shared_ptr<lake::scan_observer> obs = std::make_shared<lake::scan_observer>();
  std::vector<std::uint64_t> gens;
  fixture()
  {
    obs->on_failure = [sink = seen](lake::outcome const& o) {
      std::lock_guard lock(sink->mutex);
      sink->failures.emplace_back(o.cls, o.reason, o.phase);
    };
    run_ok("SET threads=1");
    run_ok("SET gpu_execution=true");
  }
  ~fixture()
  {
    for (auto g : gens)
      lake::retire_scans(*con->context, g);
  }
  auto admit(std::vector<lake::declared_scan> ds, lake::lake_limits limits = {})
  {
    auto g = lake::declare_scans(*con->context, ds, limits, {.observer = obs});
    gens.push_back(g);
    return g;
  }
  void install(request_ptr r, std::int64_t id = 7) { (void)admit({{id, std::move(r)}}); }
  static std::string marker(std::int64_t id = 7)
  {
    return "sirius_lake_scan(" + std::to_string(id) + "::BIGINT)";
  }
  auto ok(std::string sql)
  {
    auto result = con->Query(sql);
    REQUIRE(result);
    if (result->HasError()) { UNSCOPED_INFO(result->GetError()); }
    REQUIRE_FALSE(result->HasError());
    return result;
  }
  rows query(std::string sql) { return collect_rows(*ok(std::move(sql))); }
  std::string write(std::string name, std::string sql)
  {
    auto path = scratch.file(name + ".parquet");
    run_ok("SET gpu_execution=false");
    run_ok("COPY (" + sql + ") TO " + sql_literal(path) +
           " (FORMAT PARQUET, COMPRESSION UNCOMPRESSED, ROW_GROUP_SIZE 2048)");
    run_ok("SET gpu_execution=true");
    return path;
  }
  void fails(std::string sql, C cls, R reason, P phase)
  {
    auto before = seen->snapshot().size();
    // Connection::Query materializes or returns an error; an internal batch is not host success.
    auto result = con->Query(sql);
    REQUIRE(result);
    REQUIRE(result->HasError());
    auto failures = seen->snapshot();
    REQUIRE(failures.size() == before + 1);
    CHECK(failures.back() == std::make_tuple(cls, reason, phase));
  }
  template <class F>
  void invalid(F&& f, C cls, R reason)
  {
    try {
      f();
    } catch (lake::lake_scan_error const& e) {
      CHECK(e.cls() == cls);
      CHECK(e.reason() == reason);
      CHECK(e.phase() == P::validation);
      return;
    }
    FAIL("accepted an invalid or unsupported declaration/lookup");
  }
  std::string check_plan(std::int64_t id, request_ptr const& r)
  {
    lake::validate(*r, {}, lake::engine_capabilities());
    std::array refs{r.get()};
    lake::validate_statement(refs, {});
    auto bytes = lake::canonical_identity(*r);
    auto zero  = std::find(bytes.begin(), bytes.end(), std::byte{0});
    REQUIRE(zero != bytes.end());
    REQUIRE(std::next(zero) != bytes.end());
    con->BeginTransaction();
    auto logical = con->ExtractPlan("SELECT * FROM " + marker(id));
    sirius::planner::scan_contract_provenance provenance;
    provenance.finalize_generation = 1;
    sirius::planner::sirius_physical_plan_generator gen(*con->context, provenance);
    auto physical = gen.create_plan(std::move(logical));
    REQUIRE(physical);
    REQUIRE(gen.read_views->entries().size() == 1);
    auto node         = gen.read_views->entries().front().contract.scan_node_id;
    auto const& entry = gen.read_views->entry_for_scan_node(node);
    CHECK(entry.eligibility.verdict == scan::eligibility_verdict::supported);
    for (auto bit : {scan::later_check::footer_per_file,
                     scan::later_check::profile_per_file,
                     scan::later_check::schema_per_file}) {
      CHECK(entry.eligibility.later_checks.test(static_cast<std::size_t>(bit)));
    }
    CHECK(entry.contract.materializer.kind == scan::materializer_kind::parquet);
    auto const& view = entry.contract.view->identity->data_view;
    REQUIRE(std::holds_alternative<scan::provider_read_identity>(view));
    auto key = std::get<scan::provider_read_identity>(view).key;
    REQUIRE(key.size() == bytes.size());
    CHECK(key == std::string(reinterpret_cast<char const*>(bytes.data()), bytes.size()));
    con->Commit();
    return key;
  }
  struct group {
    std::uint64_t start, rows;
  };
  std::vector<group> footer(std::string const& path)
  {
    run_ok("SET gpu_execution=false");
    auto result = ok(
      "SELECT min(CASE WHEN dictionary_page_offset>0 THEN least(dictionary_page_offset,"
      "data_page_offset) ELSE data_page_offset END),max(row_group_num_rows) FROM "
      "parquet_metadata(" +
      sql_literal(path) + ") GROUP BY row_group_id ORDER BY row_group_id");
    auto cells = result->Collection().GetRows();
    std::vector<group> groups;
    for (duckdb::idx_t i = 0; i < result->RowCount(); ++i) {
      groups.push_back({cells.GetValue(0, i).GetValue<std::uint64_t>(),
                        cells.GetValue(1, i).GetValue<std::uint64_t>()});
    }
    run_ok("SET gpu_execution=true");
    return groups;
  }
};
}  // namespace sirius::test::lake_marker
