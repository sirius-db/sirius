// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "helper/logical_type.hpp"
#include "op/scan/lake/lake_scan_outcome.hpp"
#include "op/scan/lake/lake_scan_request.hpp"
#include "op/scan/lake/lake_scan_validation.hpp"
#include "sirius/ffi.hpp"
#include "sirius_ffi_testing.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/scoped_sirius_setting.hpp"

#include <duckdb.hpp>
#include <duckdb/common/arrow/arrow.hpp>
#include <substrait/plan.pb.h>

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <memory>
#include <optional>
#include <set>
#include <string>
#include <string_view>
#include <tuple>
#include <type_traits>
#include <vector>

namespace {
namespace ffi  = sirius::ffi;
namespace lake = sirius::op::scan::lake;
namespace fs   = std::filesystem;
using sirius::test::sql_literal;
using ids                       = std::vector<std::int64_t>;
using ranges                    = std::vector<lake::byte_range>;
using schema                    = std::vector<std::tuple<std::string, std::string, int>>;
using side_row                  = std::pair<std::string, std::int64_t>;
using C                         = lake::outcome_class;
using P                         = lake::phase;
constexpr std::int32_t path_id  = 2147483546;
constexpr std::int32_t pos_id   = 2147483545;
constexpr std::uint64_t scan_id = 3;

struct target {
  std::string path;
  std::string key;
  std::vector<std::uint32_t> refs;
  ranges spans;  // Empty in this fixture means declare a whole file.
  std::optional<std::uint64_t> advisory    = std::nullopt;
  std::optional<std::uint64_t> object_size = std::nullopt;
};
struct sidecar {
  std::string path;
  std::uint64_t size;
  std::optional<std::string> tag = std::nullopt;
};

template <class E>
constexpr auto wire(E e)
{
  return static_cast<std::underlying_type_t<E>>(e);
}

std::string_view reason_name(std::uint16_t n)
{
  for (auto const& r : ffi::lake_reason_catalog())
    if (r.number == n) return r.name;
  return "<unrecognized>";
}

template <class F>
void success(char const* call, F&& action)
{
  ffi::LakeStatus s{};
  try {
    action(s);
  } catch (...) {
    UNSCOPED_INFO(call << " threw; typed=" << s.present << ", class=" << unsigned(s.cls)
                       << ", reason=" << reason_name(s.reason) << ", phase=" << unsigned(s.phase));
    throw;
  }
  REQUIRE_FALSE(s.present);
}

template <class F>
void refuses(F&& action, C kind, std::string_view reason, P phase)
{
  ffi::LakeStatus s{};
  REQUIRE_THROWS(action(s));
  REQUIRE(s.present);
  CHECK(s.cls == wire(kind));
  CHECK(reason_name(s.reason) == reason);
  CHECK(s.phase == wire(phase));
}

void selection(substrait::Expression& expr, int column)
{
  auto* sel = expr.mutable_selection();
  sel->mutable_root_reference();
  sel->mutable_direct_reference()->mutable_struct_field()->set_field(column);
}

std::string plan(bool filtered, std::uint64_t id = scan_id)
{
  std::unique_ptr<std::string> name;
  success("lake_scan_name", [&](auto& s) { name = ffi::lake_scan_name(id, s); });
  REQUIRE(name);
  substrait::Plan out;
  auto* root = out.add_relations()->mutable_root();
  auto* rel  = root->mutable_input();
  if (filtered) {
    // Three different per-row fields; not a bound/literal predicate on the row id.
    auto* filter = rel->mutable_filter();
    auto* cond   = filter->mutable_condition()->mutable_if_then();
    auto* arm    = cond->add_ifs();
    selection(*arm->mutable_if_(), 1);
    selection(*arm->mutable_then(), 2);
    selection(*cond->mutable_else_(), 3);
    rel = filter->mutable_input();
  }
  auto* read = rel->mutable_read();
  read->mutable_named_table()->add_names(*name);
  auto* schema = read->mutable_base_schema();
  schema->mutable_struct_()->set_nullability(substrait::Type_Nullability_NULLABILITY_REQUIRED);
  std::array<char const*, 4> names{"id", "choose_first", "first_ok", "other_ok"};
  for (int i = 0; i < (filtered ? 4 : 1); ++i) {
    root->add_names(names[i]);
    schema->add_names(names[i]);
    auto* t = schema->mutable_struct_()->add_types();
    if (!i)
      t->mutable_i64()->set_nullability(substrait::Type_Nullability_NULLABILITY_NULLABLE);
    else
      t->mutable_bool_()->set_nullability(substrait::Type_Nullability_NULLABILITY_NULLABLE);
  }
  return out.SerializeAsString();
}

substrait::Rel stream_read(std::uint64_t input)
{
  substrait::Rel rel;
  auto* read = rel.mutable_read();
  read->mutable_named_table()->add_names(*ffi::stream_view_name(input));
  auto* schema = read->mutable_base_schema();
  schema->add_names("id");
  auto* st = schema->mutable_struct_();
  st->set_nullability(substrait::Type_Nullability_NULLABILITY_REQUIRED);
  st->add_types()->mutable_i64()->set_nullability(substrait::Type_Nullability_NULLABILITY_NULLABLE);
  return rel;
}

std::string root_plan(substrait::Rel input, std::string const& output_name = "id")
{
  substrait::Plan out;
  auto* root = out.add_relations()->mutable_root();
  root->add_names(output_name);
  *root->mutable_input() = std::move(input);
  return out.SerializeAsString();
}

template <class A>
struct owner {
  A value{};
  ~owner()
  {
    if (value.release) value.release(&value);
  }
};

ids exported(ffi::Fragment& f, bool filtered, std::string_view output_name = "id")
{
  owner<ArrowArrayStream> stream;
  success("export",
          [&](auto& s) { f.result_to_arrow(reinterpret_cast<std::uintptr_t>(&stream.value), s); });
  REQUIRE(stream.value.get_schema);
  REQUIRE(stream.value.get_next);
  owner<ArrowSchema> schema;
  REQUIRE(stream.value.get_schema(&stream.value, &schema.value) == 0);
  auto width = filtered ? 4 : 1;
  REQUIRE(schema.value.n_children == width);
  REQUIRE(std::string_view(schema.value.children[0]->name) == output_name);
  REQUIRE(std::string(schema.value.children[0]->format) == "l");
  ids out;
  for (;;) {
    owner<ArrowArray> batch;
    REQUIRE(stream.value.get_next(&stream.value, &batch.value) == 0);
    if (!batch.value.release) break;
    REQUIRE(batch.value.n_children == width);
    auto const& col = *batch.value.children[0];
    REQUIRE(col.n_buffers >= 2);
    REQUIRE(col.length >= batch.value.offset + batch.value.length);
    auto const* data  = static_cast<std::int64_t const*>(col.buffers[1]);
    auto const* valid = static_cast<std::uint8_t const*>(col.buffers[0]);
    for (std::int64_t i = 0; i < batch.value.length; ++i) {
      auto j = batch.value.offset + col.offset + i;
      REQUIRE((!valid || (valid[j >> 3] & (1U << (j & 7))) != 0));
      REQUIRE(data);
      out.push_back(data[j]);
    }
  }
  std::sort(out.begin(), out.end());
  return out;
}

struct fixture {
  sirius::test::scratch_dir dir{"lake_positions"};
  std::unique_ptr<ffi::Context> ctx;
  fixture()
  {
    auto cfg = dir.file("enabled.yaml");
    {
      std::ifstream base("test/cpp/scan/memory.yaml");
      REQUIRE(base.good());
      std::ofstream out(cfg);
      out << base.rdbuf() << "\n  lake_scan:\n    enabled: true\n";
      REQUIRE(out.good());
    }
    ctx = ffi::make_context_from_config(cfg);
  }

  template <class F>
  void offline(std::string const& sql, F check)
  {
    ffi::testing::with_connection(*ctx, [&](duckdb::Connection& con) {
      sirius::test::scoped_sirius_setting cpu(con, "gpu_execution", false);
      auto r = con.Query(sql);
      REQUIRE(r);
      if (r->HasError()) FAIL(r->GetError());
      check(*r);
    });
  }
  std::string write(std::string const& basename, std::string const& source, std::string const& tags)
  {
    auto p = dir.file(basename + ".parquet");
    offline("COPY (" + source + ") TO " + sql_literal(p) +
              " (FORMAT PARQUET, COMPRESSION UNCOMPRESSED, ROW_GROUP_SIZE 2048, FIELD_IDS {" +
              tags + "})",
            [](auto&) {});
    return p;
  }
  void verify(std::string const& path, schema const& expected)
  {
    offline("SELECT name,duckdb_type,coalesce(field_id,0) FROM parquet_schema(" +
              sql_literal(path) + ") WHERE type IS NOT NULL",
            [&](auto& r) {
              schema got;
              for (duckdb::idx_t i = 0; i < r.RowCount(); ++i)
                got.emplace_back(r.Collection().GetRows().GetValue(0, i).ToString(),
                                 r.Collection().GetRows().GetValue(1, i).ToString(),
                                 r.Collection().GetRows().GetValue(2, i).template GetValue<int>());
              REQUIRE(got == expected);
            });
  }
  std::string data(std::string name, int base, int n, bool gates = false)
  {
    std::string sql = "SELECT (" + std::to_string(base) + "+13*i)::BIGINT id";
    if (gates) sql += ",i%2=0 choose_first,i%5<3 first_ok,i%3=0 other_ok";
    sql += " FROM range(" + std::to_string(n) + ") t(i) ORDER BY i";
    auto p = write(name, sql, gates ? "id:1,choose_first:2,first_ok:3,other_ok:4" : "id:1");
    schema fields{{"id", "BIGINT", 1}};
    if (gates)
      fields.insert(
        fields.end(),
        {{"choose_first", "BOOLEAN", 2}, {"first_ok", "BOOLEAN", 3}, {"other_ok", "BOOLEAN", 4}});
    verify(p, fields);
    return p;
  }
  sidecar body(std::string name, std::string sql, std::string tags, schema columns)
  {
    auto p = write(name, sql, tags);
    verify(p, columns);
    return {p, fs::file_size(p)};
  }
  sidecar side(std::string name, std::vector<side_row> const& input)
  {
    std::string values;
    for (auto const& [path, pos] : input) {
      if (!values.empty()) values += ",";
      values += "(" + sql_literal(path) + "," + std::to_string(pos) + ")";
    }
    return body(name,
                "SELECT k::VARCHAR file_path,p::BIGINT pos FROM (VALUES " + values + ") t(k,p)",
                "file_path:2147483546,pos:2147483545",
                {{"file_path", "VARCHAR", path_id}, {"pos", "BIGINT", pos_id}});
  }
  std::vector<std::pair<std::uint64_t, std::uint64_t>> groups(std::string const& p)
  {
    std::vector<std::pair<std::uint64_t, std::uint64_t>> gs;
    offline(
      "SELECT min(CASE WHEN dictionary_page_offset>0 THEN least(dictionary_page_offset,"
      "data_page_offset) ELSE data_page_offset END),max(row_group_num_rows) FROM "
      "parquet_metadata(" +
        sql_literal(p) + ") GROUP BY row_group_id ORDER BY row_group_id",
      [&](auto& r) {
        for (duckdb::idx_t i = 0; i < r.RowCount(); ++i)
          gs.emplace_back(
            r.Collection().GetRows().GetValue(0, i).template GetValue<std::uint64_t>(),
            r.Collection().GetRows().GetValue(1, i).template GetValue<std::uint64_t>());
      });
    return gs;
  }
  void declare_on(ffi::Fragment& f,
                  std::uint64_t id,
                  std::vector<target> const& files,
                  std::vector<sidecar> const& deletes,
                  bool filtered = false)
  {
    success("begin",
            [&](auto& s) { f.scan_begin(id, wire(lake::profile::iceberg), 1, "", "", s); });
    auto add = [&](char const* name, sirius::type_id type, int field_id) {
      success("column", [&](auto& s) {
        f.scan_add_column(
          id, name, wire(type), true, true, field_id, wire(lake::missing_policy::required), s);
      });
    };
    add("id", sirius::type_id::BIGINT, 1);
    if (filtered) {
      add("choose_first", sirius::type_id::BOOLEAN, 2);
      add("first_ok", sirius::type_id::BOOLEAN, 3);
      add("other_ok", sirius::type_id::BOOLEAN, 4);
    }
    std::vector<std::uint32_t> handles;
    for (auto const& d : deletes)
      success("sidecar", [&](auto& s) {
        handles.push_back(f.scan_add_delete_file(id,
                                                 wire(lake::delete_kind::position),
                                                 d.path,
                                                 d.size,
                                                 d.tag.has_value(),
                                                 d.tag ? wire(lake::version_kind::strong_etag) : 0,
                                                 d.tag.value_or(""),
                                                 s));
      });
    for (auto const& t : files) {
      std::vector<std::uint32_t> refs;
      std::vector<std::uint64_t> starts, lengths;
      for (auto ref : t.refs)
        refs.push_back(handles.at(ref));
      for (auto r : t.spans) {
        starts.push_back(r.start);
        lengths.push_back(r.length);
      }
      auto vis = refs.empty() ? lake::visibility::proved_empty : lake::visibility::listed;
      success("file", [&](auto& s) {
        f.scan_add_file(id,
                        t.path,
                        t.object_size ? *t.object_size : fs::file_size(t.path),
                        false,
                        0,
                        "",
                        !t.spans.empty(),
                        starts,
                        lengths,
                        t.advisory.has_value(),
                        t.advisory.value_or(0),
                        t.key,
                        wire(vis),
                        refs,
                        s);
      });
    }
    success("end", [&](auto& s) { f.scan_end(id, s); });
  }
  auto built(std::vector<target> const& files,
             std::vector<sidecar> const& deletes,
             bool filtered = false)
  {
    auto f = ffi::make_fragment(*ctx);
    declare_on(*f, scan_id, files, deletes, filtered);
    auto bytes = plan(filtered);
    success("build", [&](auto& s) { f->build(bytes, s); });
    return f;
  }
  ids run(std::vector<target> const& files,
          std::vector<sidecar> const& deletes,
          bool filtered = false)
  {
    auto f = built(files, deletes, filtered);
    success("prepare", [&](auto& s) { f->prepare(s); });
    success("run", [&](auto& s) { f->run(s); });
    return exported(*f, filtered);
  }
  void prep_failure(target t, sidecar d, std::string_view name)
  {
    auto f = built({t}, {d});
    refuses([&](auto& s) { f->prepare(s); }, C::failed, name, P::preparation);
    refuses([&](auto& s) { f->prepare(s); }, C::failed, name, P::preparation);
    refuses([&](auto& s) { f->run(s); }, C::failed, name, P::preparation);
    owner<ArrowArrayStream> stream;
    refuses(
      [&](auto& s) { f->result_to_arrow(reinterpret_cast<std::uintptr_t>(&stream.value), s); },
      C::failed,
      name,
      P::preparation);
  }
};

}  // namespace
