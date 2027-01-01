// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/lake/lake_store_route.hpp"

// Test dependencies.
#include "object_store_scope/settings.hpp"
#include "utils/lake_marker_fixture.hpp"

#include <type_traits>

namespace {
using namespace sirius::test::lake_marker;
namespace scope = sirius::object_store_scope;

scope::settings settings(std::string prefix = "s3://lake-test/inside/")
{
  scope::settings s;
  s.endpoint      = "http://127.0.0.1:10001";
  s.access_key    = "only-test-access";
  s.secret_key    = "only-test-secret";
  s.session_token = "only-test-token";
  s.region        = "us-east-2";
  s.uri_prefix    = std::move(prefix);
  return s;
}

auto factory(std::vector<scope::settings> const& entries) { return lake::make_store_set(entries); }
using set_ptr = std::shared_ptr<lake::store_set const>;

static_assert(!std::is_default_constructible_v<lake::store_set>);
static_assert(!std::is_copy_constructible_v<lake::store_set>);
static_assert(!std::is_move_constructible_v<lake::store_set>);
static_assert(!std::is_copy_assignable_v<lake::store_set>);
static_assert(!std::is_move_assignable_v<lake::store_set>);

TEST_CASE("G8 G9: only a complete object and one strong entity tag bind", "[lake_route]")
{
  auto stores = factory({settings("")});
  auto check  = [&](std::string path, std::string value, std::optional<R> expected) {
    auto file    = data(path, 1);
    file.version = lake::object_version{lake::version_kind::strong_etag, std::move(value)};
    auto r       = request({file});
    std::array refs{r.get()};
    try {
      auto table = lake::bind_routes(refs, stores);
      REQUIRE_FALSE(expected.has_value());
      CHECK_FALSE(table->binding_for(path).local);
    } catch (lake::lake_scan_error const& e) {
      REQUIRE(expected);
      CHECK(e.reason() == *expected);
      CHECK(e.phase() == P::validation);
      CHECK(e.cls() == C::unsupported);
    }
  };
  for (auto path : {"s3://bucket", "s3://bucket/", "s3:///key"})
    check(path, "\"\"", R::lake_location_unmatchable);
  check("s3://bucket/k", "\"\"", {});
  for (unsigned byte = 1; byte <= 255; ++byte) {
    CAPTURE(byte);
    auto value         = std::string{"\""} + static_cast<char>(byte) + '"';
    bool const allowed = byte == 0x21 || (byte >= 0x23 && byte != 0x7f);
    check("s3://bucket/k",
          value,
          allowed ? std::nullopt : std::optional{R::lake_version_weak_validator});
  }
}

TEST_CASE("R01: checked store factory collapses equal owners and reports fields not values",
          "[lake_route]")
{
  auto s = settings();
  CHECK(factory({s})->size() == 1);
  CHECK(factory({settings("")})->size() == 1);
  CHECK(factory({s, s})->size() == 1);

  sirius::test::scratch_dir dir("lake_ca");
  auto valid_ca = dir.file("present-ca-canary.pem");
  {
    std::ofstream out(valid_ca);
    out << "placeholder-pem";
  }
  auto with_ca           = s;
  with_ca.endpoint       = "https://127.0.0.1:10001";
  with_ca.ca_bundle_path = valid_ca;
  auto ca_set            = factory({with_ca});
  REQUIRE(ca_set->size() == 1);
  CHECK(ca_set->settings_of(0).ca_bundle_path == valid_ca);
  CHECK(ca_set->io_config_of(0)->ca_bundle_path == valid_ca);

  auto bad = [&](std::vector<scope::settings> v, std::string_view field) {
    try {
      (void)factory(v);
    } catch (std::invalid_argument const& e) {
      std::string_view msg = e.what();
      CHECK(msg.find(field) != msg.npos);
      for (auto const& needle : {s.access_key,
                                 s.secret_key,
                                 s.session_token,
                                 s.uri_prefix,
                                 s.endpoint,
                                 valid_ca,
                                 std::string("absent-ca-canary")})
        CHECK(msg.find(needle) == msg.npos);
      return;
    }
    FAIL("expected field-only settings rejection");
  };
  auto second     = s;
  second.endpoint = "http://127.0.0.1:10002";
  bad({s, second}, "uri_prefix");
  auto rdma      = s;
  rdma.transport = scope::transport_rdma;
  bad({rdma}, "transport");
  auto ca           = s;
  ca.endpoint       = "https://127.0.0.1:10001";
  ca.ca_bundle_path = dir.file("absent-ca-canary");
  bad({ca}, "ca_bundle_path");
  auto ca_dir           = ca;
  ca_dir.ca_bundle_path = dir.path().string();
  bad({ca_dir}, "ca_bundle_path");
  auto prefix       = s;
  prefix.uri_prefix = "s3://lake-test/../";
  bad({prefix}, "uri_prefix");
  auto invalid         = s;
  invalid.signing_mode = 999;
  bad({invalid}, "signing_mode");
}

TEST_CASE_METHOD(fixture,
                 "R02 R04 R05: binding refuses unsupported routes without factory attempts",
                 "[lake_route]")
{
  auto stores = factory({settings()});
  lake::scan_observer route_obs;
  auto reject =
    [&](lake::data_file f, set_ptr const& s, R reason, lake::route_capabilities caps = {}) {
      auto r = request({f});
      std::array refs{r.get()};
      try {
        (void)lake::bind_routes(refs, s, caps, &route_obs);
      } catch (lake::lake_scan_error const& e) {
        CHECK(e.cls() == C::unsupported);
        CHECK(e.reason() == reason);
        CHECK(e.phase() == P::validation);
        CHECK(route_obs.factory_requests.load() == 0);
        CHECK(route_obs.open_attempts.load() == 0);
        CHECK(route_obs.stat_attempts.load() == 0);
        std::string_view msg = e.what();
        for (auto v : {"sensitive-key",
                       "secret-tag",
                       "only-test-access",
                       "only-test-secret",
                       "only-test-token"})
          CHECK(msg.find(v) == msg.npos);
        return;
      }
      FAIL("unexpected successful route");
    };
  auto remote = data("s3://lake-test/inside/sensitive-key", 17);
  reject(remote, {}, R::lake_store_unconfigured);
  reject(remote, stores, R::lake_route_unavailable, {.http = false});
  for (auto path : {"s3://lake-test/",
                    "s3://lake-test/inside//x",
                    "s3://lake-test/inside/./x",
                    "s3://lake-test/inside/../x",
                    "s3://lake-test/inside/%78"})
    reject(data(path, 17), stores, R::lake_location_unmatchable);
  for (auto path : {"hdfs://h/key", "file://host/path", "relative/key"})
    reject(data(path, 17), stores, R::lake_location_scheme);
  for (auto tag : {"W/\"secret-tag\"", "\"unterminated-secret-tag"}) {
    auto d    = remote;
    d.version = lake::object_version{lake::version_kind::strong_etag, tag};
    reject(d, stores, R::lake_version_weak_validator);
  }
  auto versioned    = remote;
  versioned.version = lake::object_version{lake::version_kind::object_version_id, "secret-tag"};
  reject(versioned, stores, R::lake_version_id_unserved);
  sirius::test::scratch_dir dir("lake_route");
  auto path = dir.file("sensitive-key");
  {
    std::ofstream file(path);
    file << "local";
  }
  auto v    = local(path);
  v.version = lake::object_version{lake::version_kind::strong_etag, "\"secret-tag\""};
  reject(v, stores, R::lake_version_local);
  reject(data("s3://lake-test" + path, 5), stores, R::lake_location_out_of_scope);
  auto local_request = request({local(path)});
  std::array refs{local_request.get()};
  auto table = lake::bind_routes(refs, stores, {}, &route_obs);
  CHECK(table->binding_for(path).local);
  CHECK(route_obs.factory_requests.load() == 0);

  // Batch admission is atomic: a failing second route leaves ID 10 undeclared and the high-water
  // mark unadvanced, while retiring a valid generation still advances the monotone watermark.
  auto ok_req  = request({remote});
  auto bad_req = request({data("s3://lake-test/outside/sensitive-key", 17)});
  std::array bad_batch{lake::declared_scan{10, ok_req}, lake::declared_scan{11, bad_req}};
  invalid(
    [&] {
      (void)lake::declare_scans(*con->context, bad_batch, {}, {.observer = obs, .stores = stores});
    },
    C::unsupported,
    R::lake_location_out_of_scope);
  invalid([&] { (void)lake::find_declared_scan(*con->context, 10); },
          C::invalid,
          R::lake_scan_undeclared);
  CHECK(obs->factory_requests.load() == 0);
  CHECK(obs->open_attempts.load() == 0);
  CHECK(obs->stat_attempts.load() == 0);

  std::array good_batch{lake::declared_scan{10, ok_req}};
  auto gen =
    lake::declare_scans(*con->context, good_batch, {}, {.observer = obs, .stores = stores});
  gens.push_back(gen);
  auto bound = lake::bind_declared_scan(*con->context, 10);
  REQUIRE(bound != nullptr);
  REQUIRE(bound->routes != nullptr);
  CHECK_FALSE(bound->routes->binding_for(remote.location).local);
  lake::retire_scans(*con->context, gen);
  invalid(
    [&] {
      (void)lake::declare_scans(*con->context, good_batch, {}, {.observer = obs, .stores = stores});
    },
    C::invalid,
    R::lake_duplicate_scan);
}

TEST_CASE("R03: longest prefix and default select the actual owner including for delete files",
          "[lake_route]")
{
  auto sets =
    factory({settings("s3://lake-test/a/"), settings(""), settings("s3://lake-test/a/b/")});
  REQUIRE(sets->size() == 3);
  CHECK(sets->io_config_of(0) != sets->io_config_of(1));
  CHECK(sets->io_config_of(1) != sets->io_config_of(2));
  CHECK(sets->io_config_of(0) != sets->io_config_of(2));
  std::vector<lake::data_file> files;
  for (auto name : {"a/b/x", "a/z", "other/q"})
    files.push_back(data("s3://lake-test/" + std::string(name), 3));
  auto r = request(files);
  std::array refs{r.get()};
  auto table = lake::bind_routes(refs, sets);
  REQUIRE(table->size() == 3);
  std::array<std::string_view, 3> expected{"s3://lake-test/a/b/", "s3://lake-test/a/", ""};
  for (std::size_t j = 0; j < files.size(); ++j) {
    auto const& b = table->binding_for(files[j].location);
    CHECK_FALSE(b.local);
    CHECK(b.prefix == expected[j]);
    auto owner = sets->identity_of(b.store_index);
    CHECK(owner.prefix == expected[j]);
    CHECK(owner.generation == b.generation);
    CHECK(owner.namespace_id == b.namespace_id);
  }
  lake::request_builder builder;
  lake::header h;
  h.profile = lake::profile::iceberg;
  builder.set_header(std::move(h));
  auto c     = column("a", T::BIGINT);
  c.field_id = 7;
  builder.add_column(std::move(c));
  auto idx =
    builder.add_delete_file({lake::delete_kind::position, "s3://lake-test/outside/delete", 16, {}});
  auto f       = data("s3://lake-test/a/data", 17);
  f.deletes    = {idx};
  f.visibility = lake::visibility::listed;
  builder.add_file(std::move(f));
  auto side = std::move(builder).build();
  std::array<lake::request const*, 1> side_ref{&side};
  lake::scan_observer obs;
  auto with_default = lake::bind_routes(side_ref, sets, {}, &obs);
  CHECK(with_default->binding_for("s3://lake-test/a/data").prefix == "s3://lake-test/a/");
  CHECK(with_default->binding_for("s3://lake-test/outside/delete").prefix.empty());
  try {
    (void)lake::bind_routes(side_ref, factory({settings("s3://lake-test/a/")}), {}, &obs);
  } catch (lake::lake_scan_error const& e) {
    CHECK(e.reason() == R::lake_location_out_of_scope);
    CHECK(e.cls() == C::unsupported);
    CHECK(e.phase() == P::validation);
    CHECK(obs.factory_requests.load() == 0);
    return;
  }
  FAIL("out-of-scope delete object bound");
}
}  // namespace
