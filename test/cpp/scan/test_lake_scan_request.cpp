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

// Include the request header first to check that it is self-contained.
#include <op/scan/lake/lake_scan_request.hpp>

// Test dependencies.
#include <catch.hpp>
#include <helper/logical_type.hpp>
#include <op/scan/lake/lake_scan_limits.hpp>
#include <op/scan/lake/lake_scan_outcome.hpp>
#include <op/scan/lake/lake_scan_validation.hpp>
#include <utils/host_allocation_fault.hpp>

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <exception>
#include <iterator>
#include <limits>
#include <new>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <utility>
#include <vector>

namespace {

namespace lake = sirius::op::scan::lake;
using C        = lake::outcome_class;
using R        = lake::reason;
using P        = lake::phase;
using T        = sirius::type_id;
using ranges   = std::vector<lake::byte_range>;
using fault    = sirius::test::scoped_host_allocation_fault;

static_assert(!std::is_copy_constructible_v<lake::request>);
static_assert(!std::is_copy_constructible_v<lake::request_builder>);
static_assert(std::is_move_constructible_v<lake::request>);
static_assert(std::is_move_constructible_v<lake::request_builder>);
static_assert(std::is_same_v<decltype(std::declval<lake::request const&>().files()),
                             std::span<lake::data_file const>>);
static_assert(std::is_same_v<decltype(std::declval<lake::request const&>().columns()),
                             std::span<lake::column const>>);
static_assert(!std::is_constructible_v<lake::lake_scan_error, C, R, P, std::string const&>);
static_assert(noexcept(lake::classify(std::exception_ptr{}, P::execution)));

lake::column col(std::string name = "id", T type = T::BIGINT, std::int32_t id = 0)
{
  return {
    std::move(name), sirius::logical_type::make(type), true, id, lake::missing_policy::required};
}

lake::data_file file(std::string location)
{
  lake::data_file f;
  f.location = std::move(location);
  f.size     = 128;
  return f;
}

lake::delete_file sidecar(std::string name)
{
  return {lake::delete_kind::position, std::move(name), 256, std::nullopt};
}

struct input {
  lake::header header;
  std::vector<lake::column> columns{col()};
  std::vector<lake::data_file> files{file("data/a")};
  std::vector<lake::delete_file> deletes;
};

input ice(bool listed = false)
{
  input x;
  x.header.profile      = lake::profile::iceberg;
  x.columns[0].field_id = 1;
  x.files[0].visibility = listed ? lake::visibility::listed : lake::visibility::proved_empty;
  if (listed) {
    x.deletes.emplace_back(sidecar("delete/x"));
    x.files[0].deletes = {0};
  }
  return x;
}

lake::lake_capabilities enabled()
{
  return {.iceberg = true, .position_deletes = true, .ranged_position_deletes = true};
}

lake::request build(input x)
{
  lake::request_builder b;
  b.set_header(std::move(x.header));
  for (auto& c : x.columns)
    b.add_column(std::move(c));
  for (std::size_t i = 0; i < x.deletes.size(); ++i) {
    auto const slot = b.add_delete_file(std::move(x.deletes[i]));
    REQUIRE(slot == i);
  }
  for (auto& f : x.files)
    b.add_file(std::move(f));
  return std::move(b).build();
}

template <typename F>
void refused(F&& operation, C cls, R reason, P phase)
{
  try {
    operation();
  } catch (lake::lake_scan_error const& e) {
    CHECK(e.cls() == cls);
    CHECK(e.reason() == reason);
    CHECK(e.phase() == phase);
    return;
  }
  FAIL("expected a structured lake refusal");
}

void check_outcome(lake::outcome const& o, C cls, R reason, P phase)
{
  CHECK(o.cls == cls);
  CHECK(o.reason == reason);
  CHECK(o.phase == phase);
}

void supported(lake::request const& r, lake::lake_capabilities caps = enabled())
{
  lake::lake_limits limits;
  lake::validate(r, limits, caps);
  std::array views{&r};
  lake::validate_statement(views, limits);
}

auto identity(lake::request const& r)
{
  auto bytes = lake::canonical_identity(r);
  REQUIRE(bytes.size() == r.identity_bytes());
  return bytes;
}

auto identity(input x)
{
  auto r = build(std::move(x));
  supported(r);
  return identity(r);
}

input shared()
{
  auto x = ice(true);
  x.deletes.emplace_back(sidecar("delete/y"));
  x.files[0].deletes = {0, 1};
  for (auto const name : {"data/b", "data/c"}) {
    auto f       = file(name);
    f.visibility = lake::visibility::listed;
    f.deletes    = {static_cast<std::uint32_t>(x.files.size() - 1)};
    x.files.emplace_back(std::move(f));
  }
  return x;
}

}  // namespace

TEST_CASE("lake request retains its typed declaration and normalizes adjacent ranges",
          "[lake_request]")
{
  std::array types{T::BOOLEAN,
                   T::TINYINT,
                   T::SMALLINT,
                   T::INTEGER,
                   T::BIGINT,
                   T::UTINYINT,
                   T::USMALLINT,
                   T::UINTEGER,
                   T::UBIGINT,
                   T::FLOAT,
                   T::DOUBLE,
                   T::VARCHAR};
  for (bool iceberg : {false, true}) {
    CAPTURE(iceberg);
    auto x            = iceberg ? ice() : input{};
    x.header.selector = "snapshot";
    x.header.label    = "reader";
    x.columns.clear();
    for (std::size_t i = 0; i < types.size(); ++i) {
      auto c     = col("c" + std::to_string(i), types[i], iceberg ? static_cast<int>(i + 1) : 0);
      c.nullable = (i % 2 == 0);
      x.columns.emplace_back(std::move(c));
    }
    auto second      = x.files.front();
    second.location  = "s3://never-open/b";
    second.version   = lake::object_version{lake::version_kind::object_version_id, "v17"};
    second.row_count = 9;
    second.ranges    = ranges{{22, 3}, {1, 3}, {20, 2}};
    x.files.emplace_back(second);
    auto r = build(x);
    supported(r, iceberg ? enabled() : lake::lake_capabilities{});
    CHECK(r.header().profile == x.header.profile);
    CHECK(r.header().version == 1);
    CHECK(r.header().profile_version == 1);
    CHECK(r.header().format == lake::file_format::parquet);
    CHECK(r.header().selector == "snapshot");
    CHECK(r.header().label == "reader");
    REQUIRE(r.columns().size() == types.size());
    for (std::size_t i = 0; i < types.size(); ++i) {
      CHECK(r.columns()[i].type == x.columns[i].type);
      CHECK(r.columns()[i].name == x.columns[i].name);
      CHECK(r.columns()[i].field_id == x.columns[i].field_id);
      CHECK(r.columns()[i].nullable == x.columns[i].nullable);
      CHECK(r.columns()[i].missing == lake::missing_policy::required);
    }
    REQUIRE(r.files().size() == 2);
    CHECK(r.files()[0].location == x.files[0].location);
    CHECK_FALSE(r.files()[0].ranges.has_value());
    auto const& f = r.files()[1];
    CHECK(f.location == second.location);
    CHECK(f.size == second.size);
    CHECK(f.row_count == second.row_count);
    REQUIRE(f.version.has_value());
    CHECK(f.version->kind == second.version->kind);
    CHECK(f.version->value == "v17");
    REQUIRE(f.ranges.has_value());
    REQUIRE(f.ranges->size() == 2);
    CHECK(f.ranges->at(0).start == 1);
    CHECK(f.ranges->at(0).length == 3);
    CHECK(f.ranges->at(1).start == 20);
    CHECK(f.ranges->at(1).length == 5);
  }
}

TEST_CASE("lake request accepts an empty assignment without dropping its schema", "[lake_request]")
{
  input x;
  x.files.clear();
  auto r = build(x);
  supported(r, {});
  CHECK(r.files().empty());
  CHECK(r.delete_files().empty());
  REQUIRE(r.columns().size() == 1);
  CHECK(r.columns().front().type == x.columns.front().type);
}

TEST_CASE("lake request rejects malformed fields and enum tags in construction", "[lake_request]")
{
  using V = lake::version_kind;
  struct row {
    char const* name;
    void (*edit)(input&);
  };
  row const cases[] = {
    {"empty column name", [](input& x) { x.columns[0].name.clear(); }},
    {"empty data location", [](input& x) { x.files[0].location.clear(); }},
    {"empty delete location", [](input& x) { x.deletes[0].location.clear(); }},
    {"zero data size", [](input& x) { x.files[0].size = 0; }},
    {"zero delete size", [](input& x) { x.deletes[0].size = 0; }},
    {"NUL in name", [](input& x) { x.columns[0].name.push_back('\0'); }},
    {"NUL in label", [](input& x) { x.header.label.push_back('\0'); }},
    {"NUL in selector", [](input& x) { x.header.selector.push_back('\0'); }},
    {"NUL in data location", [](input& x) { x.files[0].location.push_back('\0'); }},
    {"NUL in delete key", [](input& x) { x.files[0].delete_key.push_back('\0'); }},
    {"NUL in delete location", [](input& x) { x.deletes[0].location.push_back('\0'); }},
    {"empty data version",
     [](input& x) { x.files[0].version = lake::object_version{V::strong_etag, ""}; }},
    {"empty delete version",
     [](input& x) { x.deletes[0].version = lake::object_version{V::object_version_id, ""}; }},
    {"NUL in data version",
     [](input& x) {
       x.files[0].version = lake::object_version{V::strong_etag, std::string(1, '\0')};
     }},
    {"NUL in delete version",
     [](input& x) {
       x.deletes[0].version = lake::object_version{V::object_version_id, std::string(1, '\0')};
     }},
    {"unknown profile", [](input& x) { x.header.profile = static_cast<lake::profile>(255); }},
    {"unknown format", [](input& x) { x.header.format = static_cast<lake::file_format>(255); }},
    {"unknown missing policy",
     [](input& x) { x.columns[0].missing = static_cast<lake::missing_policy>(255); }},
    {"unknown delete kind",
     [](input& x) { x.deletes[0].kind = static_cast<lake::delete_kind>(255); }},
    {"unknown visibility",
     [](input& x) { x.files[0].visibility = static_cast<lake::visibility>(255); }},
    {"unknown version kind",
     [](input& x) { x.files[0].version = lake::object_version{static_cast<V>(255), "v"}; }},
  };
  for (auto const& c : cases) {
    CAPTURE(c.name);
    auto x = ice(true);
    c.edit(x);
    refused([&] { (void)build(std::move(x)); }, C::invalid, R::lake_invalid_field, P::construction);
  }
}

TEST_CASE("lake request rejects invalid declared schemas and ranges separately", "[lake_request]")
{
  for (auto which : {"no columns",
                     "duplicate name",
                     "missing id",
                     "negative id",
                     "duplicate id",
                     "plain with id",
                     "nonnullable missing"}) {
    std::string_view what{which};
    CAPTURE(what);
    auto x = ice();
    if (what == "no columns") x.columns.clear();
    if (what == "duplicate name") x.columns.push_back(col("id", T::BIGINT, 2));
    if (what == "missing id") x.columns[0].field_id = 0;
    if (what == "negative id") x.columns[0].field_id = -1;
    if (what == "duplicate id") x.columns.push_back(col("other", T::INTEGER, 1));
    if (what == "plain with id") {
      x                     = input{};
      x.columns[0].field_id = 7;
    }
    if (what == "nonnullable missing") {
      x.columns[0].missing  = lake::missing_policy::null_if_absent;
      x.columns[0].nullable = false;
    }
    refused(
      [&] { (void)build(std::move(x)); }, C::invalid, R::lake_invalid_schema, P::construction);
  }
  for (auto bad : {ranges{},
                   ranges{{0, 0}},
                   ranges{{UINT64_MAX, 2}},
                   ranges{{127, 2}},
                   ranges{{10, 5}, {14, 3}}}) {
    input x;
    x.files[0].ranges = std::move(bad);
    refused([&] { (void)build(std::move(x)); }, C::invalid, R::lake_invalid_range, P::construction);
  }
}

TEST_CASE("lake request rejects duplicate identities invalid references and visibility",
          "[lake_request]")
{
  struct row {
    char const* name;
    R reason;
    void (*edit)(input&);
  };
  row const cases[] = {
    {"duplicate data location distinct keys",
     R::lake_duplicate_file,
     [](input& x) {
       x.files[1].delete_key = "distinct";
       x.files[1].location   = x.files[0].location;
     }},
    {"duplicate effective delete key",
     R::lake_duplicate_file,
     [](input& x) { x.files[1].delete_key = x.files[0].location; }},
    {"duplicate delete file",
     R::lake_duplicate_file,
     [](input& x) { x.deletes[1].location = x.deletes[0].location; }},
    {"index outside table",
     R::lake_invalid_reference,
     [](input& x) { x.files[0].deletes.push_back(2); }},
    {"orphan delete file",
     R::lake_invalid_reference,
     [](input& x) { x.deletes.push_back(sidecar("delete/orphan")); }},
    {"repeated association",
     R::lake_invalid_reference,
     [](input& x) { x.files[0].deletes.push_back(0); }},
    {"undeclared Iceberg visibility",
     R::lake_invalid_visibility,
     [](input& x) {
       x                     = ice();
       x.files[0].visibility = lake::visibility::not_declared;
     }},
    {"listed but empty",
     R::lake_invalid_visibility,
     [](input& x) {
       x                     = ice();
       x.files[0].visibility = lake::visibility::listed;
     }},
    {"proved empty with a reference",
     R::lake_invalid_visibility,
     [](input& x) { x.files[0].visibility = lake::visibility::proved_empty; }},
    {"plain declares visibility",
     R::lake_invalid_visibility,
     [](input& x) {
       x                     = input{};
       x.files[0].visibility = lake::visibility::proved_empty;
     }},
    {"plain supplies a referenced delete file",
     R::lake_invalid_visibility,
     [](input& x) {
       x = input{};
       x.deletes.push_back(sidecar("delete/x"));
       x.files[0].deletes = {0};
     }},
  };
  for (auto const& c : cases) {
    CAPTURE(c.name);
    auto x = shared();
    c.edit(x);
    refused([&] { (void)build(std::move(x)); }, C::invalid, c.reason, P::construction);
  }
}

TEST_CASE("lake builder checks individual grammar bounds at the mutator", "[lake_request]")
{
  using L = lake::lake_limits;
  static_assert(L::max_location_bytes == 8192 && L::max_name_bytes == 1024 &&
                L::max_label_bytes == 256);
  static_assert(L::max_columns == 65535 && L::max_ranges_per_file == 65536 &&
                L::max_references_per_file == 65536);
  static_assert(L::max_files == (1u << 24) && L::max_delete_files == (1u << 24));
  auto structural = [](auto&& f) {
    refused(f, C::invalid, R::lake_structural_limit, P::construction);
  };
  lake::request_builder b;
  lake::header h;
  h.label = std::string(L::max_label_bytes + 1, 'l');
  structural([&] { b.set_header(std::move(h)); });
  CHECK(h.label.size() == L::max_label_bytes + 1);
  h.label.clear();
  h.selector.assign(L::max_name_bytes + 1, 's');
  structural([&] { b.set_header(std::move(h)); });
  CHECK(h.selector.size() == L::max_name_bytes + 1);
  h.selector.clear();
  b.set_header(std::move(h));
  auto c = col(std::string(L::max_name_bytes + 1, 'c'));
  structural([&] { b.add_column(std::move(c)); });
  CHECK(c.name.size() == L::max_name_bytes + 1);
  for (auto which : {"location", "key", "version", "ranges", "references"}) {
    std::string_view what{which};
    CAPTURE(what);
    auto f = file("ok");
    if (what == "location") f.location.assign(L::max_location_bytes + 1, 'a');
    if (what == "key") f.delete_key.assign(L::max_location_bytes + 1, 'k');
    if (what == "version")
      f.version = lake::object_version{lake::version_kind::strong_etag,
                                       std::string(L::max_name_bytes + 1, 'v')};
    if (what == "ranges") f.ranges = ranges(L::max_ranges_per_file + 1, {0, 1});
    if (what == "references") f.deletes.resize(L::max_references_per_file + 1);
    structural([&] { b.add_file(std::move(f)); });
  }
  auto d = sidecar(std::string(L::max_location_bytes + 1, 'd'));
  structural([&] { (void)b.add_delete_file(std::move(d)); });
  CHECK(d.location.size() == L::max_location_bytes + 1);
  d = sidecar("ok");
  d.version =
    lake::object_version{lake::version_kind::strong_etag, std::string(L::max_name_bytes + 1, 'v')};
  structural([&] { (void)b.add_delete_file(std::move(d)); });
  REQUIRE(d.version.has_value());
  CHECK(d.version->value.size() == L::max_name_bytes + 1);
  b.add_column(col());
  auto r = std::move(b).build();
  REQUIRE(r.columns().size() == 1);
  CHECK(r.files().empty());
  CHECK(r.delete_files().empty());
}

TEST_CASE("lake builder retains exactly 65535 columns after refusing one more", "[lake_request]")
{
  lake::request_builder b;
  b.set_header(lake::header{});
  for (std::size_t i = 0; i < 65535; ++i)
    b.add_column(col("c" + std::to_string(i)));
  auto extra = col("last");
  refused(
    [&] { b.add_column(std::move(extra)); }, C::invalid, R::lake_structural_limit, P::construction);
  CHECK(extra.name == "last");
  auto r = std::move(b).build();
  REQUIRE(r.columns().size() == 65535);
  CHECK(r.columns().front().name == "c0");
  CHECK(r.columns().back().name == "c65534");
}

TEST_CASE("lake builder does not copy an oversized argument before refusing it",
          "[.][lake_request][lake_allocation_witness]")
{
  REQUIRE(fault::available());
  REQUIRE(fault::counts_bytes());
  lake::request_builder b;
  b.set_header(lake::header{});
  auto c               = col(std::string(1u << 20, 'm'));
  auto const* original = c.name.data();
  // Calibrate the actual scalar allocator, not just the exported measurement functions.
  {
    fault control{fault::every_allocation_scope, 0};
    auto* allocation = ::operator new(70000);
    (void)control.stop();
    auto const bytes = control.bytes();
    ::operator delete(allocation);
    REQUIRE(bytes >= 70000);
  }
  std::exception_ptr caught;
  fault watch{fault::every_allocation_scope, 0};
  try {
    b.add_column(std::move(c));
  } catch (...) {
    caught = std::current_exception();
  }
  (void)watch.stop();
  auto const bytes = watch.bytes();
  REQUIRE(caught);
  refused(
    [&] { std::rethrow_exception(caught); }, C::invalid, R::lake_structural_limit, P::construction);
  CHECK(bytes < 64u * 1024);
  CHECK(static_cast<void const*>(c.name.data()) == static_cast<void const*>(original));
  CHECK(c.name.size() == 1u << 20);
  b.add_column(col());
  auto r = std::move(b).build();
  REQUIRE(r.columns().size() == 1);
  CHECK(r.columns()[0].name == "id");
}

TEST_CASE("lake validation reports unsupported features and version precedence", "[lake_request]")
{
  for (auto which : {"request version",
                     "profile version",
                     "disabled profile",
                     "column type",
                     "plain missing policy",
                     "position",
                     "ranged position",
                     "equality",
                     "vector"}) {
    std::string_view what{which};
    CAPTURE(what);
    auto caps = enabled();
    auto x    = ice(true);
    R reason{};
    if (what == "request version" || what == "profile version") {
      // An unsupported column would otherwise fail validation; the version wins.
      x.columns[0].type = sirius::logical_type::make(T::DATE);
      if (what == "request version") {
        x.header.version = 2;
        reason           = R::lake_request_version;
      } else {
        x.header.profile_version = 2;
        reason                   = R::lake_profile_version;
      }
    } else if (what == "disabled profile") {
      caps.iceberg = false;
      reason       = R::lake_profile;
    } else if (what == "column type") {
      x.columns[0].type = sirius::logical_type::make_decimal(12, 2);
      reason            = R::lake_column_type;
    } else if (what == "plain missing policy") {
      x                    = input{};
      x.columns[0].missing = lake::missing_policy::null_if_absent;
      reason               = R::lake_missing_policy;
    } else if (what == "position") {
      caps.position_deletes = false;
      reason                = R::lake_position_deletes;
    } else if (what == "ranged position") {
      x.files[0].ranges            = ranges{{10, 7}};
      caps.ranged_position_deletes = false;
      reason                       = R::lake_range_with_positional_deletes;
    } else {
      x.deletes[0].kind =
        what == "equality" ? lake::delete_kind::equality : lake::delete_kind::deletion_vector;
      reason = what == "equality" ? R::lake_equality_deletes : R::lake_deletion_vectors;
    }
    auto r = build(x);
    refused([&] { lake::validate(r, {}, caps); }, C::unsupported, reason, P::validation);
  }
}

TEST_CASE("lake validation gates Iceberg position deletes and ranges independently",
          "[lake_request]")
{
  auto empty = build(ice());
  refused([&] { lake::validate(empty, {}, {}); }, C::unsupported, R::lake_profile, P::validation);
  lake::lake_capabilities caps;
  caps.iceberg = true;
  supported(empty, caps);
  auto x     = shared();
  auto whole = build(x);
  refused([&] { lake::validate(whole, {}, {}); }, C::unsupported, R::lake_profile, P::validation);
  refused([&] { lake::validate(whole, {}, caps); },
          C::unsupported,
          R::lake_position_deletes,
          P::validation);
  caps.position_deletes = true;
  supported(whole, caps);
  REQUIRE(whole.delete_files().size() == 2);
  CHECK(whole.delete_files()[1].location == "delete/y");
  CHECK(whole.files()[0].deletes.size() == 2);
  CHECK(whole.files()[1].deletes.at(0) == 0);
  x.files[0].ranges = ranges{{5, 10}};
  auto ranged       = build(x);
  refused([&] { lake::validate(ranged, {}, {}); }, C::unsupported, R::lake_profile, P::validation);
  refused([&] { lake::validate(ranged, {}, caps); },
          C::unsupported,
          R::lake_range_with_positional_deletes,
          P::validation);
  supported(ranged, enabled());
  caps         = enabled();
  caps.iceberg = false;
  refused(
    [&] { lake::validate(ranged, {}, caps); }, C::unsupported, R::lake_profile, P::validation);
}

TEST_CASE("lake limits check each request and statement dimension at its boundary",
          "[lake_request]")
{
  using L = lake::lake_limits;
  auto x  = shared();
  x.columns.emplace_back(col("flag", T::BOOLEAN, 2));
  x.files[0].ranges = ranges{{0, 1}, {10, 2}};
  x.files[1].ranges = ranges{{17, 2}};
  auto a            = build(x);
  x.header.selector = "another";
  auto b            = build(x);
  std::array<lake::request const*, 2> both{&a, &b};
  struct axis {
    char const* name;
    std::uint64_t L::* one;
    std::uint64_t L::* many;
    std::uint64_t n;
  };
  axis const axes[] = {{"files", &L::request_files, &L::statement_files, 3},
                       {"delete files", &L::request_delete_files, &L::statement_delete_files, 2},
                       {"ranges", &L::request_ranges, &L::statement_ranges, 3},
                       {"associations", &L::request_associations, &L::statement_associations, 4},
                       {"columns", &L::request_columns, &L::statement_columns, 2}};
  for (auto const& dim : axes) {
    CAPTURE(dim.name);
    L limits;
    limits.*dim.one  = dim.n;
    limits.*dim.many = 2 * dim.n;
    lake::validate(a, limits, enabled());
    lake::validate(b, limits, enabled());
    lake::validate_statement(both, limits);
    --(limits.*dim.many);
    refused([&] { lake::validate_statement(both, limits); },
            C::unsupported,
            R::lake_statement_limit,
            P::validation);
    ++(limits.*dim.many);
    --(limits.*dim.one);
    refused([&] { lake::validate(a, limits, enabled()); },
            C::unsupported,
            R::lake_request_limit,
            P::validation);
    lake::validate_statement(both, limits);  // This call does not repeat per-request validation.
  }
  L limits;
  limits.statement_bytes = a.charged_bytes() + b.charged_bytes();
  lake::validate_statement(both, limits);
  --limits.statement_bytes;
  refused([&] { lake::validate_statement(both, limits); },
          C::unsupported,
          R::lake_statement_limit,
          P::validation);
}

TEST_CASE("lake classification preserves origin and handles foreign or absent exceptions",
          "[lake_request]")
{
  for (auto const& detail : {std::string{}, std::string(1200, 'd')}) {
    auto ep = std::make_exception_ptr(
      lake::lake_scan_error(R::lake_invalid_schema, P::construction, detail));
    check_outcome(
      lake::classify(ep, P::execution), C::invalid, R::lake_invalid_schema, P::construction);
  }
  check_outcome(lake::classify(std::make_exception_ptr(std::bad_alloc{}), P::preparation),
                C::failed,
                R::lake_allocation,
                P::preparation);
  check_outcome(
    lake::classify(std::make_exception_ptr(std::runtime_error("foreign")), P::validation),
    C::failed,
    R::lake_internal,
    P::validation);
  check_outcome(lake::classify({}, P::execution), C::failed, R::lake_internal, P::execution);
}

TEST_CASE("lake allocation faults preserve an existing cause and never invent invalid input",
          "[.][lake_request][lake_allocation_witness]")
{
  REQUIRE(fault::available());
  auto ep = std::make_exception_ptr(
    lake::lake_scan_error(R::lake_profile, P::validation, std::string(4096, 'd')));
  {
    fault watch{fault::every_allocation_scope, 1};
    auto o = lake::classify(ep, P::execution);
    (void)watch.stop();
    check_outcome(o, C::unsupported, R::lake_profile, P::validation);
  }
  lake::request_builder b;
  b.set_header(lake::header{});
  auto c = col(std::string(lake::lake_limits::max_name_bytes + 1, 'x'));
  std::exception_ptr caught;
  fault watch{fault::every_allocation_scope, 1};
  try {
    b.add_column(std::move(c));
  } catch (...) {
    caught = std::current_exception();
  }
  (void)watch.stop();
  REQUIRE(caught);
  REQUIRE(watch.fired());
  check_outcome(
    lake::classify(caught, P::execution), C::invalid, R::lake_structural_limit, P::construction);
}

TEST_CASE("lake diagnostic allocation failure preserves the refusal at construction",
          "[.][lake_request][lake_allocation_witness]")
{
  REQUIRE(fault::available());
  std::string const detail(4096, 'd');
  fault watch{fault::every_allocation_scope, 1};
  lake::lake_scan_error error(R::lake_missing_policy, P::validation, detail);
  (void)watch.stop();
  REQUIRE(watch.fired());
  CHECK(error.cls() == C::unsupported);
  CHECK(error.reason() == R::lake_missing_policy);
  CHECK(error.phase() == P::validation);

  lake::request_builder b;
  auto valid = col(std::string(128, 'c'));
  std::exception_ptr caught;
  fault unrelated{fault::every_allocation_scope, 1};
  try {
    b.add_column(std::move(valid));
  } catch (...) {
    caught = std::current_exception();
  }
  (void)unrelated.stop();
  REQUIRE(unrelated.fired());
  REQUIRE(caught);
  check_outcome(
    lake::classify(caught, P::construction), C::failed, R::lake_allocation, P::construction);
}

TEST_CASE("lake request accounts for retained capacities after coalescing adjacent ranges",
          "[lake_request]")
{
  auto x            = ice(true);
  x.header.selector = "snapshot";
  x.header.selector.reserve(8192);
  x.files[0].location.reserve(8192);
  x.files[0].deletes.reserve(4096);
  constexpr std::uint64_t count = 65536;
  x.files[0].size               = count;
  auto& input_ranges            = x.files[0].ranges.emplace();
  input_ranges.reserve(count);
  for (std::uint64_t i = 0; i < count; ++i)
    input_ranges.push_back({i, 1});
  auto r = build(std::move(x));
  supported(r);
  auto const& f = r.files().front();
  REQUIRE(f.ranges.has_value());
  REQUIRE(f.ranges->size() == 1);
  CHECK(f.ranges->capacity() == 1);
  CHECK(f.ranges->front().start == 0);
  CHECK(f.ranges->front().length == count);

  // The spans reveal live outer slots, not spare capacity: this is an independent lower bound.
  std::uint64_t retained =
    sizeof(r) + r.files().size_bytes() + r.columns().size_bytes() + r.delete_files().size_bytes() +
    r.header().selector.capacity() + r.header().label.capacity() +
    r.columns().front().name.capacity() + r.delete_files().front().location.capacity() +
    f.location.capacity() + f.delete_key.capacity() +
    f.ranges->capacity() * sizeof(lake::byte_range) + f.deletes.capacity() * sizeof(std::uint32_t);
  REQUIRE(r.charged_bytes() >= r.identity_bytes());
  CHECK(r.charged_bytes() - r.identity_bytes() >= retained);
  lake::lake_limits limits;
  limits.statement_bytes = retained + identity(r).size() - 1;
  std::array views{&r};
  refused([&] { lake::validate_statement(views, limits); },
          C::unsupported,
          R::lake_statement_limit,
          P::validation);

  {
    static_assert(std::is_nothrow_move_assignable_v<lake::request>);
    input long_input;
    long_input.header.selector.assign(lake::lake_limits::max_name_bytes, 'L');
    long_input.header.label.assign(lake::lake_limits::max_label_bytes, 'M');
    auto dst = build(std::move(long_input));
    lake::validate(dst, {}, {});
    REQUIRE(dst.header().selector.size() == lake::lake_limits::max_name_bytes);
    REQUIRE(dst.header().label.size() == lake::lake_limits::max_label_bytes);

    std::string expected_selector;
    std::string expected_label;
    std::string expected_col_name;
    sirius::logical_type expected_col_type;
    std::string expected_location;
    std::uint64_t expected_size = 0;
    std::vector<std::byte> expected_identity;
    std::uint64_t expected_charge = 0;
    {
      input short_input;
      short_input.header.selector = "snap-short";
      short_input.header.label    = "lbl-short";
      short_input.columns         = {col("value", T::INTEGER)};
      short_input.files           = {file("data/b")};
      short_input.files[0].size   = 512;
      auto src                    = build(std::move(short_input));
      lake::validate(src, {}, {});
      REQUIRE(src.header().selector.size() <= 15);
      REQUIRE(src.header().label.size() <= 15);
      REQUIRE(dst.header().selector.capacity() > src.header().selector.capacity());
      REQUIRE(dst.header().label.capacity() > src.header().label.capacity());
      expected_selector = src.header().selector;
      expected_label    = src.header().label;
      expected_col_name = src.columns().front().name;
      expected_col_type = src.columns().front().type;
      expected_location = src.files().front().location;
      expected_size     = src.files().front().size;
      expected_identity = identity(src);
      expected_charge   = src.charged_bytes();
      dst               = std::move(src);
    }

    lake::validate(dst, {}, {});
    CHECK(dst.header().version == 1);
    CHECK(dst.header().profile == lake::profile::parquet_files);
    CHECK(dst.header().profile_version == 1);
    CHECK(dst.header().format == lake::file_format::parquet);
    CHECK(dst.header().selector == expected_selector);
    CHECK(dst.header().label == expected_label);
    REQUIRE(dst.columns().size() == 1);
    auto const& col0 = dst.columns().front();
    CHECK(col0.name == expected_col_name);
    CHECK(col0.type == expected_col_type);
    CHECK(col0.nullable);
    CHECK(col0.field_id == 0);
    CHECK(col0.missing == lake::missing_policy::required);
    REQUIRE(dst.files().size() == 1);
    auto const& df = dst.files().front();
    CHECK(df.location == expected_location);
    CHECK(df.size == expected_size);
    CHECK_FALSE(df.version.has_value());
    CHECK_FALSE(df.ranges.has_value());
    CHECK_FALSE(df.row_count.has_value());
    CHECK(df.delete_key.empty());
    CHECK(df.visibility == lake::visibility::not_declared);
    CHECK(df.deletes.empty());
    CHECK(dst.delete_files().empty());
    CHECK(dst.identity_bytes() == expected_identity.size());
    auto const post_identity = identity(dst);
    CHECK(post_identity == expected_identity);

    std::array texts{
      &dst.header().selector, &dst.header().label, &col0.name, &df.location, &df.delete_key};
    std::uint64_t post_retained = sizeof(dst);
    post_retained += dst.columns().size_bytes() + dst.files().size_bytes();
    post_retained += dst.delete_files().size_bytes();
    for (auto const* text : texts)
      post_retained += text->capacity() + 1;
    if (col0.type.has_child()) post_retained += sizeof(col0.type.array_child()) + 1;
    if (df.version) post_retained += df.version->value.capacity() + 1;
    if (df.ranges) post_retained += df.ranges->capacity() * sizeof(lake::byte_range);
    post_retained += df.deletes.capacity() * sizeof(std::uint32_t);

    REQUIRE(dst.charged_bytes() >= dst.identity_bytes());
    CHECK(dst.charged_bytes() >= expected_charge);
    CHECK(dst.charged_bytes() - dst.identity_bytes() >= post_retained);
    std::array post_views{&dst};
    lake::lake_limits post_limits;
    post_limits.statement_bytes = dst.charged_bytes();
    lake::validate_statement(post_views, post_limits);
    post_limits.statement_bytes = post_retained + post_identity.size() - 1;
    refused([&] { lake::validate_statement(post_views, post_limits); },
            C::unsupported,
            R::lake_statement_limit,
            P::validation);
  }
}

TEST_CASE("lake statement charge covers string terminators and retained type children",
          "[lake_request]")
{
  for (bool nested : {false, true}) {
    CAPTURE(nested);
    input x;
    x.header.selector.assign(64, 's');
    x.header.label.assign(64, 'l');
    auto& c = x.columns.front();
    c.name.assign(64, 'c');
    if (nested) c.type = sirius::logical_type::make_array(c.type, 2);
    auto& f = x.files.front();
    f.location.assign(64, 'f');
    f.delete_key.assign(64, 'k');
    f.version = lake::object_version{lake::version_kind::strong_etag, std::string(64, 'v')};

    auto r = build(std::move(x));
    if (!nested) lake::validate(r, {}, {});
    auto const& column = r.columns().front();
    auto const& data   = r.files().front();
    REQUIRE(data.version.has_value());
    std::array texts{&r.header().selector,
                     &r.header().label,
                     &column.name,
                     &data.location,
                     &data.delete_key,
                     &data.version->value};
    std::uint64_t retained = sizeof(r) + r.columns().size_bytes() + r.files().size_bytes();
    for (auto const* text : texts) {
      REQUIRE(text->size() > sizeof(*text));
      retained += text->capacity() + 1;
    }
    REQUIRE(column.type.has_child() == nested);
    if (nested) {
      // The child and its shared ownership state occupy distinct storage.
      retained += sizeof(column.type.array_child()) + 1;
    }
    REQUIRE(r.charged_bytes() >= r.identity_bytes());
    CHECK(r.charged_bytes() - r.identity_bytes() >= retained);
    std::array views{&r};
    lake::lake_limits limits;
    lake::validate_statement(views, limits);
    limits.statement_bytes = retained + identity(r).size() - 1;
    refused([&] { lake::validate_statement(views, limits); },
            C::unsupported,
            R::lake_statement_limit,
            P::validation);
  }
}

TEST_CASE("lake request isolates caller references kept across build", "[lake_request]")
{
  lake::request_builder b;
  auto x = shared();
  b.set_header(std::move(x.header));
  b.add_column(std::move(x.columns.front()));
  for (std::size_t i = 0; i < x.deletes.size(); ++i)
    REQUIRE(b.add_delete_file(std::move(x.deletes[i])) == i);
  auto& source = x.files[1];
  std::string const name(64, 'a');
  source.location   = name;
  auto& caller_char = source.location.front();
  auto& caller_ref  = source.deletes.front();
  for (auto& f : x.files)
    b.add_file(std::move(f));
  auto r = std::move(b).build();
  supported(r);
  auto before = identity(r);
  REQUIRE(source.location == name);
  REQUIRE(source.deletes.size() == 1);
  REQUIRE(&caller_char == source.location.data());
  REQUIRE(&caller_ref == source.deletes.data());
  caller_ref  = 1;
  caller_char = 'z';
  CHECK(source.deletes.front() == 1);
  CHECK(source.location != name);
  REQUIRE(r.files()[1].deletes.size() == 1);
  CHECK(r.files()[1].deletes.front() == 0);
  CHECK(r.files()[1].location == name);
  CHECK(identity(r) == before);
}

TEST_CASE("lake column types distinguish malformed tags from known unreadable types",
          "[lake_request]")
{
  using type = sirius::logical_type;
  auto bad   = type::make(static_cast<T>(255));
  for (auto const& t : {bad, type::make_array(type::make_array(bad, 2), 3)}) {
    input x;
    x.columns[0].type = t;
    refused([&] { (void)build(std::move(x)); }, C::invalid, R::lake_invalid_field, P::construction);
  }
  for (auto const& t : {type::make(T::DATE), type::make_decimal(12, 2)}) {
    input x;
    x.columns[0].type = t;
    auto r            = build(std::move(x));
    CHECK(r.columns().front().type == t);
    refused([&] { lake::validate(r, {}, {}); }, C::unsupported, R::lake_column_type, P::validation);
  }
}

TEST_CASE("lake totals distinguish an exact maximum from sticky overflow", "[lake_request]")
{
  constexpr auto max = std::numeric_limits<std::uint64_t>::max();
  lake::detail::checked_total total;
  total.add(max - 1);
  total.add(1);
  CHECK_FALSE(total.exceeds(max));
  CHECK(total.exceeds(max - 1));
  total.add(1);
  REQUIRE(total.exceeds(max));
  total.add(0);
  CHECK(total.exceeds(max));
  total.add(17);
  CHECK(total.exceeds(max));
}

TEST_CASE("lake reason catalog gives every stable name exactly one class", "[lake_request]")
{
  struct entry {
    R reason;
    C cls;
    std::string_view name;
  };
#define LAKE_REASON(r, c) entry{R::r, C::c, #r}
  entry const expected[] = {LAKE_REASON(lake_structural_limit, invalid),
                            LAKE_REASON(lake_invalid_field, invalid),
                            LAKE_REASON(lake_invalid_schema, invalid),
                            LAKE_REASON(lake_invalid_range, invalid),
                            LAKE_REASON(lake_duplicate_file, invalid),
                            LAKE_REASON(lake_invalid_reference, invalid),
                            LAKE_REASON(lake_invalid_visibility, invalid),
                            LAKE_REASON(lake_request_version, unsupported),
                            LAKE_REASON(lake_profile_version, unsupported),
                            LAKE_REASON(lake_profile, unsupported),
                            LAKE_REASON(lake_column_type, unsupported),
                            LAKE_REASON(lake_missing_policy, unsupported),
                            LAKE_REASON(lake_position_deletes, unsupported),
                            LAKE_REASON(lake_range_with_positional_deletes, unsupported),
                            LAKE_REASON(lake_equality_deletes, unsupported),
                            LAKE_REASON(lake_deletion_vectors, unsupported),
                            LAKE_REASON(lake_request_limit, unsupported),
                            LAKE_REASON(lake_statement_limit, unsupported),
                            LAKE_REASON(lake_allocation, failed),
                            LAKE_REASON(lake_internal, failed),
                            LAKE_REASON(lake_scan_undeclared, invalid),
                            LAKE_REASON(lake_duplicate_scan, invalid),
                            LAKE_REASON(lake_store_unconfigured, unsupported),
                            LAKE_REASON(lake_location_scheme, unsupported),
                            LAKE_REASON(lake_version_local, unsupported),
                            LAKE_REASON(lake_missing_evidence, unsupported),
                            LAKE_REASON(lake_object_size, failed),
                            LAKE_REASON(lake_file_schema, failed),
                            LAKE_REASON(lake_data_corrupt, failed),
                            LAKE_REASON(lake_physical_encoding, failed),
                            LAKE_REASON(lake_certificate_mismatch, failed),
                            LAKE_REASON(lake_opened_identity, failed),
                            LAKE_REASON(lake_executor, failed),
                            LAKE_REASON(lake_prepared_statement, unsupported),
                            LAKE_REASON(lake_location_out_of_scope, unsupported),
                            LAKE_REASON(lake_location_unmatchable, unsupported),
                            LAKE_REASON(lake_route_unavailable, unsupported),
                            LAKE_REASON(lake_version_weak_validator, unsupported),
                            LAKE_REASON(lake_version_id_unserved, unsupported),
                            LAKE_REASON(lake_object_version, failed),
                            LAKE_REASON(lake_object_changed, failed),
                            LAKE_REASON(lake_credentials, failed),
                            LAKE_REASON(lake_io, failed),
                            LAKE_REASON(lake_cancelled, cancelled),
                            LAKE_REASON(lake_disabled, unsupported),
                            LAKE_REASON(lake_reserved_read, invalid),
                            LAKE_REASON(lake_occurrence, invalid),
                            LAKE_REASON(lake_call_order, invalid),
                            LAKE_REASON(lake_namespace_collision, failed),
                            LAKE_REASON(lake_commit, failed),
                            LAKE_REASON(lake_export, failed),
                            LAKE_REASON(lake_arrow_import, failed),
                            LAKE_REASON(lake_arrow_drain, failed),
                            LAKE_REASON(lake_runtime_unavailable, failed)};
#undef LAKE_REASON
  auto catalog = lake::all_reasons();
  REQUIRE(catalog.size() == 54);
  REQUIRE(catalog.size() == std::size(expected));
  CHECK(catalog.back() == R::lake_runtime_unavailable);
  std::size_t invalid_n = 0, unsupported_n = 0, failed_n = 0, cancelled_n = 0;
  std::set<std::string_view> names;
  for (std::size_t i = 0; i < std::size(expected); ++i) {
    auto const& e = expected[i];
    CAPTURE(e.name);
    CHECK(catalog[i] == e.reason);
    CHECK(std::count(catalog.begin(), catalog.end(), e.reason) == 1);
    auto const cls = lake::class_of(e.reason);
    CHECK(cls == e.cls);
    invalid_n += cls == C::invalid;
    unsupported_n += cls == C::unsupported;
    failed_n += cls == C::failed;
    cancelled_n += cls == C::cancelled;
    auto name = lake::reason_name(e.reason);
    CHECK(name == e.name);
    CHECK(names.insert(name).second);
    lake::lake_scan_error error(e.reason, P::preparation);
    CHECK(error.cls() == e.cls);
    CHECK(error.reason() == e.reason);
    CHECK(error.phase() == P::preparation);
  }
  CHECK(invalid_n == 12);
  CHECK(unsupported_n == 22);
  CHECK(failed_n == 19);
  CHECK(cancelled_n == 1);
}

TEST_CASE("lake identity normalizes order adjacent ranges advisory fields and default keys",
          "[lake_request]")
{
  auto base            = shared();
  base.files[0].ranges = ranges{{5, 9}};
  auto const bytes     = identity(base);
  for (auto which : {"file order",
                     "adjacency",
                     "delete table",
                     "reference order",
                     "default key",
                     "label",
                     "row count"}) {
    std::string_view what{which};
    CAPTURE(what);
    auto x = base;
    if (what == "file order") std::reverse(x.files.begin(), x.files.end());
    if (what == "adjacency") x.files[0].ranges = ranges{{11, 3}, {5, 6}};
    if (what == "delete table") {
      std::swap(x.deletes[0], x.deletes[1]);
      for (auto& f : x.files)
        for (auto& ref : f.deletes)
          ref = 1 - ref;
    }
    if (what == "reference order")
      std::reverse(x.files[0].deletes.begin(), x.files[0].deletes.end());
    if (what == "default key") {
      CHECK(lake::effective_delete_key(x.files[0]) == x.files[0].location);
      x.files[0].delete_key = x.files[0].location;
    }
    if (what == "label") x.header.label = "not identity";
    if (what == "row count") x.files[0].row_count = 12345;
    CHECK(identity(std::move(x)) == bytes);
  }
}

TEST_CASE("lake identity distinguishes declared reads and length delimiter collisions",
          "[lake_request]")
{
  auto base = shared();
  base.columns.emplace_back(col("flag", T::BOOLEAN, 2));
  base.files[0].ranges  = ranges{{1, 9}};
  base.files[0].version = lake::object_version{lake::version_kind::strong_etag, "v1"};
  auto const bytes      = identity(base);
  struct row {
    char const* name;
    void (*edit)(input&);
  };
  row const cases[] = {
    {"gap", [](input& x) { x.files[0].ranges = ranges{{1, 3}, {5, 5}}; }},
    {"range", [](input& x) { x.files[0].ranges = ranges{{2, 9}}; }},
    {"file size", [](input& x) { ++x.files[0].size; }},
    {"version value", [](input& x) { x.files[0].version->value = "v2"; }},
    {"version kind",
     [](input& x) { x.files[0].version->kind = lake::version_kind::object_version_id; }},
    {"version presence", [](input& x) { x.files[0].version.reset(); }},
    {"delete key", [](input& x) { x.files[0].delete_key = "literal/key"; }},
    {"delete descriptor", [](input& x) { x.deletes[0].location = "delete/z"; }},
    {"delete size", [](input& x) { ++x.deletes[0].size; }},
    {"association", [](input& x) { x.files[1].deletes = {1}; }},
    {"visibility",
     [](input& x) {
       x.files[0].visibility = lake::visibility::proved_empty;
       x.files[0].deletes.clear();
     }},
    {"column type", [](input& x) { x.columns[0].type = sirius::logical_type::make(T::INTEGER); }},
    {"column id", [](input& x) { x.columns[0].field_id = 17; }},
    {"nullability", [](input& x) { x.columns[0].nullable = false; }},
    {"missing policy",
     [](input& x) { x.columns[0].missing = lake::missing_policy::null_if_absent; }},
    {"column order", [](input& x) { std::swap(x.columns[0], x.columns[1]); }},
    {"selector", [](input& x) { x.header.selector = "snap/2"; }},
  };
  for (auto const& c : cases) {
    CAPTURE(c.name);
    auto x = base;
    c.edit(x);
    CHECK(identity(std::move(x)) != bytes);
  }
  input a, b;
  a.columns = {col("ab"), col("c")};
  b.columns = {col("a"), col("bc")};
  CHECK(identity(a) != identity(b));
  a                     = input{};
  b                     = input{};
  a.files[0].location   = "a|b";
  a.files[0].delete_key = "c";
  b.files[0].location   = "a";
  b.files[0].delete_key = "b|c";
  CHECK(identity(a) != identity(b));
}

TEST_CASE("lake identity distinguishes the kind of a referenced delete file before validation",
          "[lake_request]")
{
  auto const bytes_for = [](lake::delete_kind kind) {
    auto x            = ice(true);
    x.deletes[0].kind = kind;
    return identity(build(std::move(x)));
  };
  auto const position        = bytes_for(lake::delete_kind::position);
  auto const equality        = bytes_for(lake::delete_kind::equality);
  auto const deletion_vector = bytes_for(lake::delete_kind::deletion_vector);
  CHECK(position != equality);
  CHECK(position != deletion_vector);
  CHECK(equality != deletion_vector);
}

TEST_CASE("lake identity preserves request and profile versions before validation",
          "[lake_request]")
{
  input base;
  auto request_version                   = base;
  auto profile_version                   = base;
  request_version.header.version         = 2;
  profile_version.header.profile_version = 2;
  auto const original                    = identity(build(base));
  auto const request_bytes               = identity(build(request_version));
  auto const profile_bytes               = identity(build(profile_version));
  CHECK(original != request_bytes);
  CHECK(original != profile_bytes);
  CHECK(request_bytes != profile_bytes);
}

TEST_CASE("lake identity preserves unserved column declarations before validation",
          "[lake_request]")
{
  input base;
  auto const required                 = identity(build(base));
  auto nullable_missing               = base;
  nullable_missing.columns[0].missing = lake::missing_policy::null_if_absent;
  CHECK(required != identity(build(nullable_missing)));

  auto decimal            = base;
  decimal.columns[0].type = sirius::logical_type::make_decimal(12, 2);
  auto const fixed        = identity(build(decimal));
  CHECK(required != fixed);
  decimal.columns[0].type = sirius::logical_type::make_decimal(13, 2);
  CHECK(fixed != identity(build(decimal)));
  decimal.columns[0].type = sirius::logical_type::make_decimal(12, 3);
  CHECK(fixed != identity(build(decimal)));
}

TEST_CASE("lake identity size does not multiply a shared descriptor by its fanout",
          "[lake_request]")
{
  auto x = ice(true);
  x.deletes[0].location.assign(8192, 'd');
  x.files.clear();
  constexpr std::size_t count   = 10000;
  std::size_t declaration_bytes = sizeof(lake::header) + sizeof(lake::column) +
                                  x.columns[0].name.size() + sizeof(lake::delete_file) + 8192;
  std::size_t retained_text = x.columns[0].name.size() + x.deletes[0].location.size();
  for (std::size_t i = 0; i < count; ++i) {
    auto f       = file("data/" + std::to_string(i));
    f.deletes    = {0};
    f.visibility = lake::visibility::listed;
    declaration_bytes += sizeof(f) + f.location.size() + sizeof(std::uint32_t);
    retained_text += f.location.size();
    x.files.emplace_back(std::move(f));
  }
  auto r = build(std::move(x));
  supported(r);
  CHECK(r.identity_bytes() < declaration_bytes + 64 * count);
  REQUIRE(r.charged_bytes() >= r.identity_bytes() + retained_text);
  CHECK(r.identity_bytes() < (r.charged_bytes() - r.identity_bytes()) + 64 * count);
}
