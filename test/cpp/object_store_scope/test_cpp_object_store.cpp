// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <sirius-c/object_store/config_builder.h>
#include <sirius-c/object_store/registry.h>
#include <sirius/object_store/config_builder.hpp>
#include <sirius/object_store/registry.hpp>

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <latch>
#include <memory>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace {
using Builder  = sirius::ObjectStoreConfigBuilder;
using Registry = sirius::ObjectStoreRegistry;
using Config   = sirius::ObjectStoreConfig;
using Code     = sirius::ErrorCode;
using Result   = std::expected<Builder, sirius::Error>;
using B        = sirius_object_store_config_builder;
using C        = sirius_object_store_config;
using R        = sirius_object_store_registry;
using namespace std::string_view_literals;
template <class T, auto Drop>
struct owner_deleter {
  void operator()(T* p) const noexcept { Drop(p); }
};
template <class T, auto Drop>
using owner        = std::unique_ptr<T, owner_deleter<T, Drop>>;
using builder_ptr  = owner<B, sirius_object_store_config_builder_release>;
using config_ptr   = owner<C, sirius_object_store_config_release>;
using registry_ptr = owner<R, sirius_object_store_registry_release>;
struct field {
  Result (Builder::*cpp)(std::string_view) const noexcept;
  sirius_status (*c)(B const*, char const*, std::size_t, B**, sirius_error**) noexcept;
  std::string_view value;
};
constexpr std::array fields{
  field{&Builder::with_endpoint,
        sirius_object_store_config_builder_with_endpoint,
        "https://native-endpoint.test"},
  field{&Builder::with_region, sirius_object_store_config_builder_with_region, "NATIVE-REGION"},
  field{
    &Builder::with_access_key, sirius_object_store_config_builder_with_access_key, "NATIVE-ACCESS"},
  field{
    &Builder::with_secret_key, sirius_object_store_config_builder_with_secret_key, "NATIVE-SECRET"},
  field{&Builder::with_session_token,
        sirius_object_store_config_builder_with_session_token,
        "NATIVE-TOKEN"},
  field{&Builder::with_ca_bundle_path,
        sirius_object_store_config_builder_with_ca_bundle_path,
        "/NATIVE-CA"}};

template <class Ptr, class F>
auto native(F invoke)
{
  typename Ptr::element_type* output = nullptr;
  sirius_error* error                = nullptr;
  auto status                        = invoke(&output, &error);
  Ptr owned(output);
  owner<sirius_error, sirius_error_destroy> diagnostic(error);
  std::string message(sirius_error_message(error), sirius_error_message_size(error));
  REQUIRE(bool(owned) == (status == SIRIUS_SUCCESS));
  if (owned) REQUIRE_FALSE(diagnostic);
  struct outcome {
    sirius_status status;
    std::string message;
    Ptr value;
  };
  return outcome{status, std::move(message), std::move(owned)};
}
void redacted(std::string_view message)
{
  for (auto token : {"native-endpoint.test",
                     "NATIVE-REGION",
                     "NATIVE-ACCESS",
                     "NATIVE-SECRET",
                     "NATIVE-TOKEN",
                     "NATIVE-CA",
                     "NATIVE-PREFIX",
                     "NATIVE-NUL",
                     "NATIVE-INVALID"})
    CHECK(message.find(token) == std::string_view::npos);
}
template <class T, class Raw>
void same(T const& cpp, Raw const& raw, sirius_status wanted)
{
  REQUIRE(raw.status == wanted);
  REQUIRE(cpp.has_value() == bool(raw.value));
  if (!cpp) {
    CHECK(cpp.error().code == (wanted == SIRIUS_INVALID_ARGUMENT ? Code::invalid_argument
                                                                 : Code::invalid_configuration));
    CHECK(cpp.error().message == raw.message);
    redacted(cpp.error().message);
  }
}
Builder ready(std::string_view key = "NATIVE-ACCESS")
{
  Builder b;
  for (auto field : fields) {
    auto next = (b.*field.cpp)(field.cpp == &Builder::with_access_key ? key : field.value);
    REQUIRE(next.has_value());
    b = *next;
  }
  return b;
}
builder_ptr c_builder()
{
  auto r = native<builder_ptr>(sirius_object_store_config_builder_create);
  REQUIRE(r.value);
  return std::move(r.value);
}
builder_ptr c_ready()
{
  auto b = c_builder();
  for (auto f : fields) {
    auto n = native<builder_ptr>(
      [&](auto out, auto err) { return f.c(b.get(), f.value.data(), f.value.size(), out, err); });
    REQUIRE(n.value);
    b = std::move(n.value);
  }
  return b;
}
void compare_build(Builder const& b, B* raw, sirius_status wanted)
{
  auto c = native<config_ptr>(
    [&](auto out, auto err) { return sirius_object_store_config_builder_build(raw, out, err); });
  same(b.build(), c, wanted);
}
}  // namespace

TEST_CASE("Object-store builder outcomes match direct C calls on the same bytes",
          "[object_store_cpp]")
{
  compare_build(Builder{}, c_builder().get(), SIRIUS_INVALID_CONFIGURATION);
  auto b = ready();
  auto c = c_ready();
  compare_build(b, c.get(), SIRIUS_SUCCESS);
  constexpr auto bad = "NATIVE-INVALID"sv;
  auto w             = b.with_endpoint(bad);
  auto n             = native<builder_ptr>([&](auto out, auto err) {
    return sirius_object_store_config_builder_with_endpoint(
      c.get(), bad.data(), bad.size(), out, err);
  });
  same(w, n, SIRIUS_SUCCESS);
  compare_build(*w, n.value.get(), SIRIUS_INVALID_CONFIGURATION);
  constexpr auto nul = "NATIVE-NUL\0trailing"sv;
  for (auto f : fields) {
    auto raw = native<builder_ptr>(
      [&](auto out, auto err) { return f.c(c.get(), nul.data(), nul.size(), out, err); });
    same((b.*f.cpp)(nul), raw, SIRIUS_INVALID_ARGUMENT);
  }
  for (std::uint32_t v : {0U, 1U, 2U, 3U, 256U, UINT32_MAX}) {
    auto transport = native<builder_ptr>([&](auto out, auto err) {
      return sirius_object_store_config_builder_with_transport(c.get(), v, out, err);
    });
    same(b.with_transport(static_cast<sirius::ObjectStoreTransport>(v)),
         transport,
         v <= 2 ? SIRIUS_SUCCESS : SIRIUS_INVALID_ARGUMENT);
    auto signing = native<builder_ptr>([&](auto out, auto err) {
      return sirius_object_store_config_builder_with_signing_mode(c.get(), v, out, err);
    });
    same(b.with_signing_mode(static_cast<sirius::ObjectStoreSigningMode>(v)),
         signing,
         v <= 1 ? SIRIUS_SUCCESS : SIRIUS_INVALID_ARGUMENT);
  }
}

TEST_CASE("Object-store registration refusals and redaction match C", "[object_store_cpp]")
{
  Registry r;
  auto b   = ready();
  auto cfg = b.build();
  REQUIRE(cfg.has_value());
  auto cb = c_ready();
  auto cr = native<registry_ptr>(sirius_object_store_registry_create);
  auto cc = native<config_ptr>([&](auto out, auto err) {
    return sirius_object_store_config_builder_build(cb.get(), out, err);
  });
  REQUIRE(cr.value);
  REQUIRE(cc.value);
  for (auto key : {""sv,
                   "S3://NATIVE-PREFIX/"sv,
                   "s3://b/NATIVE-PREFIX"sv,
                   "s3://b/?NATIVE-PREFIX/"sv,
                   "s3://b/#NATIVE-PREFIX/"sv,
                   "s3://bad NATIVE-PREFIX/"sv,
                   "s3://b/NATIVE-PREFIX/../"sv,
                   "s3://b/NATIVE-NUL\0/"sv}) {
    CAPTURE(key);
    auto result = native<registry_ptr>([&](auto out, auto err) {
      return sirius_object_store_registry_with_store(
        cr.value.get(), key.data(), key.size(), cc.value.get(), out, err);
    });
    same(r.with_store(key, *cfg),
         result,
         key.empty()                                ? SIRIUS_SUCCESS
         : key.find('\0') != std::string_view::npos ? SIRIUS_INVALID_ARGUMENT
                                                    : SIRIUS_INVALID_CONFIGURATION);
  }
}

TEST_CASE("Old and replacement object-store registries outlive their inputs", "[object_store_cpp]")
{
  auto versions = [] {
    Registry root;
    auto a = ready("FIRST").build();
    auto b = ready("SECOND").build();
    REQUIRE(a.has_value());
    REQUIRE(b.has_value());
    auto x = root.with_store("", *a);
    REQUIRE(x.has_value());
    auto y = x->with_store("s3://bucket/a/", *a);
    REQUIRE(y.has_value());
    auto z = y->with_store("s3://bucket/b/", *b);
    REQUIRE(z.has_value());
    auto replacement = z->with_store("s3://bucket/a/", *b);
    REQUIRE(replacement.has_value());
    return std::pair{*z, *replacement};
  }();
  auto another = ready().build();
  REQUIRE(another.has_value());
  for (auto const* r : {&versions.first, &versions.second})
    CHECK(r->with_store("", *another).has_value());
}

TEST_CASE("Object-store wrappers defer CA and RDMA checks independently", "[object_store_cpp]")
{
  auto check = [](Result const& derived) {
    REQUIRE(derived.has_value());
    auto c = derived->build();
    REQUIRE(c.has_value());
    CHECK(Registry{}.with_store({}, *c).has_value());
  };
  auto b = ready();
  REQUIRE(std::filesystem::is_directory("."));
  check(b.with_ca_bundle_path("."));
  auto no_ca = b.with_ca_bundle_path({});
  REQUIRE(no_ca.has_value());
  check(no_ca->with_transport(sirius::ObjectStoreTransport::rdma));
}

TEST_CASE("Workers use shared object-store values after the main owners are gone",
          "[object_store_cpp]")
{
  std::latch start(1);
  std::array<bool, 4> ok{};
  std::array<std::jthread, 4> workers;
  try {
    auto b = ready();
    auto c = b.build();
    REQUIRE(c.has_value());
    Registry r;
    for (std::size_t i = 0; i < workers.size(); ++i) {
      workers[i] = std::jthread([&, i, b, config = *c, r] {
        start.wait();
        auto next  = b.with_region("worker");
        auto child = r.with_store({}, config);
        ok[i]      = next && next->build() && child && child->with_store("s3://bucket/", config);
      });
    }
  } catch (...) {
    start.count_down();  // Unblock the workers before jthread destruction joins them.
    throw;
  }
  start.count_down();
  for (auto& t : workers)
    t.join();
  for (bool result : ok)
    CHECK(result);
}

TEST_CASE("Workers concurrently use the same const object-store wrappers", "[object_store_cpp]")
{
  auto const b     = ready();
  auto const built = b.build();
  REQUIRE(built.has_value());
  Config const& c = *built;
  Registry const r;
  std::array<bool, 4> ok{};
  std::latch start(static_cast<std::ptrdiff_t>(ok.size() + 1));
  std::array<std::jthread, 4> workers;
  std::size_t launched{};
  try {
    for (; launched < workers.size(); ++launched) {
      auto const i = launched;
      workers[i]   = std::jthread([&, i] {
        start.arrive_and_wait();
        try {
          bool valid = true;
          for (unsigned iteration = 0; iteration < 16; ++iteration) {
            auto builder_copy  = b;
            auto config_copy   = c;
            auto registry_copy = r;
            auto next          = b.with_region("shared-worker");
            auto config        = b.build();
            auto child         = r.with_store("s3://bucket/shared/", c);
            valid = valid && next && next->build() && config && child && builder_copy.build() &&
                    registry_copy.with_store({}, config_copy);
          }
          ok[i] = valid;
        } catch (...) {
          ok[i] = false;
        }
      });
    }
  } catch (...) {
    start.count_down(static_cast<std::ptrdiff_t>(workers.size() - launched + 1));
    throw;
  }
  start.arrive_and_wait();
  for (auto& worker : workers)
    worker.join();
  for (bool result : ok)
    CHECK(result);
}
