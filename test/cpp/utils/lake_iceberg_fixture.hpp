// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "utils/lake_marker_fixture.hpp"
#include "utils/scoped_sirius_setting.hpp"
#include "utils/sirius_test_env.hpp"

#include <cstdint>
#include <cstdlib>

namespace sirius::test::lake_iceberg {
namespace lm   = sirius::test::lake_marker;
namespace lake = sirius::op::scan::lake;
using lm::C;
using lm::P;
using lm::R;
using lm::request_ptr;
using lm::rows;
using lm::T;
using M = lake::missing_policy;

inline lake::column field(std::string name, T type, int id, M policy = M::required)
{
  return {std::move(name), logical_type::make(type), true, id, policy};
}
inline lake::data_file visible(std::string const& path)
{
  auto f       = lm::local(path);
  f.visibility = lake::visibility::proved_empty;
  return f;
}
inline request_ptr ice(std::vector<lake::data_file> files,
                       std::vector<lake::column> fields,
                       std::vector<lake::delete_file> sidecars = {})
{
  lake::request_builder b;
  lake::header h;
  h.profile = lake::profile::iceberg;
  b.set_header(std::move(h));
  for (auto& c : fields)
    b.add_column(std::move(c));
  for (auto& d : sidecars)
    (void)b.add_delete_file(std::move(d));
  for (auto& f : files)
    b.add_file(std::move(f));
  return std::make_shared<lake::request const>(std::move(b).build());
}
struct fixture {
  scratch_dir scratch{"lake_ids"};
  std::unique_ptr<duckdb::DuckDB> db;
  std::unique_ptr<duckdb::Connection> con;
  std::shared_ptr<lm::events> events       = std::make_shared<lm::events>();
  std::shared_ptr<lake::scan_observer> obs = std::make_shared<lake::scan_observer>();
  std::vector<std::uint64_t> generations;

  fixture()
  {
    auto path = scratch.file("enabled.yaml");
    {
      std::ifstream base("test/cpp/scan/memory.yaml");
      REQUIRE(base.good());
      std::ofstream config(path);
      config << base.rdbuf() << "\n  lake_scan:\n    enabled: true\n";
      REQUIRE(config.good());
    }
    db  = open_sirius_db(nullptr, path);
    con = std::make_unique<duckdb::Connection>(*db);
    ok("SET threads=1");
    ok("SET gpu_execution=true");
    obs->on_failure = [s = events](auto const& e) {
      std::lock_guard guard(s->mutex);
      s->failures.emplace_back(e.cls, e.reason, e.phase);
    };
  }
  ~fixture()
  {
    for (auto g : generations)
      lake::retire_scans(*con->context, g);
  }
  duckdb::unique_ptr<duckdb::QueryResult> ok(std::string const& sql)
  {
    auto r = con->Query(sql);
    REQUIRE(r);
    if (r->HasError()) FAIL(r->GetError());
    return r;
  }
  rows query(std::string const& sql) { return collect_rows(*ok(sql)); }
  auto install(request_ptr const& r, std::int64_t id = 7)
  {
    std::array d{lake::declared_scan{id, r}};
    try {
      auto g = lake::declare_scans(*con->context, d, {}, {.observer = obs});
      generations.push_back(g);
    } catch (lake::lake_scan_error const& e) {
      UNSCOPED_INFO("declared scan refusal (class, reason, phase): "
                    << static_cast<int>(e.cls()) << ", " << static_cast<int>(e.reason()) << ", "
                    << static_cast<int>(e.phase())
                    << "; lake_profile=" << static_cast<int>(R::lake_profile)
                    << ", lake_position_deletes=" << static_cast<int>(R::lake_position_deletes));
      throw;
    }
    return lm::fixture::marker(id);
  }
  std::string write(std::string const& name, std::string const& sql, std::string ids)
  {
    scoped_sirius_setting cpu(*con, "gpu_execution", false);
    auto p = scratch.file(name + ".parquet");
    ok("COPY (" + sql + ") TO " + sql_literal(p) +
       " (FORMAT PARQUET, COMPRESSION UNCOMPRESSED, ROW_GROUP_SIZE 2048" +
       (ids.empty() ? "" : ", FIELD_IDS {" + ids + "}") + ")");
    return p;
  }
  using schema = std::vector<std::tuple<std::string, std::string, int>>;
  void verify(std::string const& path, schema const& expected)
  {
    scoped_sirius_setting cpu(*con, "gpu_execution", false);
    auto r     = ok("SELECT name, duckdb_type, coalesce(field_id,0) FROM parquet_schema(" +
                sql_literal(path) + ") WHERE type IS NOT NULL");
    auto cells = r->Collection().GetRows();
    schema actual;
    for (duckdb::idx_t i = 0; i < r->RowCount(); ++i)
      actual.emplace_back(cells.GetValue(0, i).ToString(),
                          cells.GetValue(1, i).ToString(),
                          cells.GetValue(2, i).GetValue<int>());
    REQUIRE(actual == expected);
  }
  void fails(std::string const& sql, R why)
  {
    auto before = events->snapshot().size();
    auto r      = con->Query(sql);
    REQUIRE(r);
    REQUIRE(r->HasError());
    auto ev = events->snapshot();
    REQUIRE(ev.size() == before + 1);
    CHECK(ev.back() == std::make_tuple(C::failed, why, P::execution));
  }
  template <class F>
  void validation(F call, R why)
  {
    try {
      call();
    } catch (lake::lake_scan_error const& e) {
      CHECK(e.cls() == C::unsupported);
      CHECK(e.reason() == why);
      CHECK(e.phase() == P::validation);
      return;
    }
    FAIL("expected a phase-2 refusal");
  }
  std::vector<std::pair<std::uint64_t, std::uint64_t>> groups(std::string const& p)
  {
    scoped_sirius_setting cpu(*con, "gpu_execution", false);
    auto r = ok(
      "SELECT min(CASE WHEN dictionary_page_offset>0 THEN least(dictionary_page_offset,"
      "data_page_offset) ELSE data_page_offset END), max(row_group_num_rows) FROM "
      "parquet_metadata(" +
      sql_literal(p) + ") GROUP BY row_group_id ORDER BY row_group_id");
    std::vector<std::pair<std::uint64_t, std::uint64_t>> result;
    auto cells = r->Collection().GetRows();
    for (duckdb::idx_t i = 0; i < r->RowCount(); ++i)
      result.emplace_back(cells.GetValue(0, i).GetValue<std::uint64_t>(),
                          cells.GetValue(1, i).GetValue<std::uint64_t>());
    return result;
  }
};
}  // namespace sirius::test::lake_iceberg
