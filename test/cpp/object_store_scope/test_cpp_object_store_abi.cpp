// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include <catch2/catch_message.hpp>
#include <catch2/catch_test_macros.hpp>
#include <sirius/context/config_builder.hpp>
#include <sirius/object_store/config_builder.hpp>
#include <sirius/object_store/registry.hpp>
#include <sirius/plan/plan.hpp>

#include <array>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <new>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace allocation {
enum class mode { off, observe, fail };
struct trace {
  mode action{};
  unsigned calls{};
  std::size_t bytes{};
  void* storage{};
  bool fired{};
  void const* diagnostic{};
  unsigned reads{}, reads_at_allocation{};
  std::size_t first_bytes{};
  unsigned first_reads{};
};
thread_local trace current;
}  // namespace allocation

// This executable alone intercepts scalar string storage. Keep its sized and
// nothrow partners in the same allocation family, including under sanitizers.
void* operator new(std::size_t size)
{
  auto& t = allocation::current;
  if (t.action != allocation::mode::off) {
    ++t.calls;
    t.bytes               = size;
    t.reads_at_allocation = t.reads;
    if (t.calls == 1) {
      t.first_bytes = size;
      t.first_reads = t.reads;
    }
    if (t.action == allocation::mode::fail) {
      t.action = allocation::mode::off;
      t.fired  = true;
      throw std::bad_alloc{};
    }
  }
  if (auto* p = std::malloc(size ? size : 1)) {
    if (t.action == allocation::mode::observe) t.storage = p;
    return p;
  }
  throw std::bad_alloc{};
}
void* operator new(std::size_t size, std::nothrow_t const&) noexcept
{
  try {
    return ::operator new(size);
  } catch (std::bad_alloc const&) {
    return nullptr;
  }
}
void operator delete(void* p) noexcept { std::free(p); }
void operator delete(void* p, std::size_t) noexcept { std::free(p); }
void operator delete(void* p, std::nothrow_t const&) noexcept { std::free(p); }

struct sirius_object_store_config_builder {
  unsigned live{};
};
struct sirius_object_store_config {
  unsigned live{};
};
struct sirius_object_store_registry {
  unsigned live{};
};
struct sirius_context_config_builder {
  unsigned live{};
};
struct sirius_context_config {
  unsigned live{};
};
struct sirius_expression {
  unsigned live{};
};
struct sirius_error {
  unsigned live{};
  std::string_view message;
};

namespace {
using Builder        = sirius::ObjectStoreConfigBuilder;
using Config         = sirius::ObjectStoreConfig;
using Registry       = sirius::ObjectStoreRegistry;
using Transport      = sirius::ObjectStoreTransport;
using Signing        = sirius::ObjectStoreSigningMode;
using Code           = sirius::ErrorCode;
using B              = sirius_object_store_config_builder;
using C              = sirius_object_store_config;
using R              = sirius_object_store_registry;
using ContextBuilder = sirius::ContextConfigBuilder;
using CB             = sirius_context_config_builder;
using CC             = sirius_context_config;
using E              = sirius_expression;
using namespace std::string_view_literals;

enum class call {
  builder,
  registry,
  endpoint,
  region,
  access,
  secret,
  token,
  ca,
  transport,
  signing,
  build,
  store,
  retain_b,
  release_b,
  retain_c,
  release_c,
  retain_r,
  release_r,
  context_builder,
  context_build,
  literal,
  release_cb,
  retain_cc,
  release_cc,
  retain_e,
  release_e,
  message,
  size,
  destroy
};
struct event {
  call op;
  void const* input{};
  void const* config{};
  void const* text{};
  std::size_t length{};
  std::uint32_t selector{};
  void const* output{};
  sirius_status status{};
  sirius_error* diagnostic{};
};
struct token_object {
  B builder{};
  C config{};
  R registry{};
  CB context_builder{};
  CC context_config{};
  E expression{};
  sirius_error diagnostic{};
  B* get(B*) { return &builder; }
  C* get(C*) { return &config; }
  R* get(R*) { return &registry; }
  CB* get(CB*) { return &context_builder; }
  CC* get(CC*) { return &context_config; }
  E* get(E*) { return &expression; }
  sirius_error* get(sirius_error*) { return &diagnostic; }
};
struct script {
  sirius_status status{};
  std::optional<std::string_view> message;
  allocation::mode watch{};
};
struct recorder {
  std::array<token_object, 512> pool{};
  std::array<event, 4096> log{};
  std::size_t used{}, count{};
  bool valid{true};
  script next{};

  template <class T>
  T* make()
  {
    if (used == pool.size()) {
      valid = false;
      return nullptr;
    }
    auto* p = pool[used++].get(static_cast<T*>(nullptr));
    p->live = 1;
    return p;
  }
  void record(event e)
  {
    if (count < log.size())
      log[count++] = e;
    else
      valid = false;
  }
  template <class T>
  void reference(call op, T* p, bool retain)
  {
    if (!p) return;
    record({op, p});
    if (!p->live)
      valid = false;
    else if (retain)
      ++p->live;
    else
      --p->live;
  }
  template <class T>
  sirius_status finish(event e, T** out, sirius_error** err)
  {
    if (out) *out = nullptr;
    if (err) *err = nullptr;
    auto const request = std::exchange(next, {});
    if (!out || !err) valid = false;
    e.status = request.status;
    if (out && !e.status) e.output = *out = make<T>();
    if (err && e.status && request.message) {
      e.diagnostic = *err = make<sirius_error>();
      if (*err) (*err)->message = *request.message;
    }
    record(e);
    allocation::current = {.action = request.watch, .diagnostic = e.diagnostic};
    return e.status;
  }
  void balanced() const
  {
    REQUIRE(valid);
    for (std::size_t i = 0; i < used; ++i) {
      auto const& p = pool[i];
      CHECK(p.builder.live + p.config.live + p.registry.live + p.context_builder.live +
              p.context_config.live + p.expression.live + p.diagnostic.live ==
            0);
    }
  }
};
thread_local recorder* active{};
struct fixture : recorder {
  fixture() { active = this; }
  ~fixture()
  {
    active              = nullptr;
    allocation::current = {};
  }
};
template <class T>
T const* checked(T const* p)
{
  if (!p || !p->live) active->valid = false;
  return p;
}
}  // namespace

extern "C" {
sirius_status sirius_object_store_config_builder_create(B** out, sirius_error** err) noexcept
{
  return active->finish({call::builder}, out, err);
}
sirius_status sirius_object_store_registry_create(R** out, sirius_error** err) noexcept
{
  return active->finish({call::registry}, out, err);
}
sirius_status sirius_context_config_builder_create(CB** out, sirius_error** err) noexcept
{
  return active->finish({call::context_builder}, out, err);
}
sirius_status sirius_context_config_builder_build(CB const* b,
                                                  CC** out,
                                                  sirius_error** err) noexcept
{
  return active->finish({call::context_build, checked(b)}, out, err);
}
sirius_status sirius_expression_literal_int64(std::int64_t, E** out, sirius_error** err) noexcept
{
  return active->finish({call::literal}, out, err);
}
#define REFS(type, ctype, tag)                                                              \
  void type##_retain(ctype* p) noexcept { active->reference(call::retain_##tag, p, true); } \
  void type##_release(ctype* p) noexcept { active->reference(call::release_##tag, p, false); }
REFS(sirius_object_store_config_builder, B, b)
REFS(sirius_object_store_config, C, c)
REFS(sirius_object_store_registry, R, r)
REFS(sirius_context_config, CC, cc)
REFS(sirius_expression, E, e)
#undef REFS
void sirius_context_config_builder_release(CB* b) noexcept
{
  active->reference(call::release_cb, b, false);
}
#define TEXT(field, tag)                                                            \
  sirius_status sirius_object_store_config_builder_with_##field(                    \
    B const* b, char const* p, std::size_t n, B** out, sirius_error** err) noexcept \
  {                                                                                 \
    return active->finish({call::tag, checked(b), nullptr, p, n}, out, err);        \
  }
TEXT(endpoint, endpoint)
TEXT(region, region)
TEXT(access_key, access)
TEXT(secret_key, secret)
TEXT(session_token, token)
TEXT(ca_bundle_path, ca)
#undef TEXT
sirius_status sirius_object_store_config_builder_with_transport(B const* b,
                                                                sirius_object_store_transport v,
                                                                B** out,
                                                                sirius_error** err) noexcept
{
  return active->finish({call::transport, checked(b), nullptr, nullptr, 0, v}, out, err);
}
sirius_status sirius_object_store_config_builder_with_signing_mode(
  B const* b, sirius_object_store_signing_mode v, B** out, sirius_error** err) noexcept
{
  return active->finish({call::signing, checked(b), nullptr, nullptr, 0, v}, out, err);
}
sirius_status sirius_object_store_config_builder_build(B const* b,
                                                       C** out,
                                                       sirius_error** err) noexcept
{
  return active->finish({call::build, checked(b)}, out, err);
}
sirius_status sirius_object_store_registry_with_store(
  R const* r, char const* p, std::size_t n, C const* c, R** out, sirius_error** err) noexcept
{
  return active->finish({call::store, checked(r), checked(c), p, n}, out, err);
}
char const* sirius_error_message(sirius_error const* err) noexcept
{
  if (!err) return "";
  if (allocation::current.diagnostic == err) allocation::current.reads |= 1;
  active->record({call::message, checked(err)});
  return err->message.empty() ? "" : err->message.data();
}
std::size_t sirius_error_message_size(sirius_error const* err) noexcept
{
  if (!err) return 0;
  if (allocation::current.diagnostic == err) allocation::current.reads |= 2;
  active->record({call::size, checked(err)});
  return err->message.size();
}
void sirius_error_destroy(sirius_error* err) noexcept
{
  active->reference(call::destroy, err, false);
}
}  // extern "C"

namespace {
struct text_member {
  call op;
  std::expected<Builder, sirius::Error> (Builder::*member)(std::string_view) const noexcept;
};
constexpr std::array fields{text_member{call::endpoint, &Builder::with_endpoint},
                            text_member{call::region, &Builder::with_region},
                            text_member{call::access, &Builder::with_access_key},
                            text_member{call::secret, &Builder::with_secret_key},
                            text_member{call::token, &Builder::with_session_token},
                            text_member{call::ca, &Builder::with_ca_bundle_path}};
auto spans(std::string const& storage)
{
  constexpr auto middle = "xxs3://bucket/p/tail"sv.substr(2, "s3://bucket/p/"sv.size());
  return std::array<std::string_view, 5>{
    {{}, {storage.data(), 0}, middle, "left\0right"sv, storage}};
}
event single(recorder const& f, std::size_t mark, call op)
{
  REQUIRE(f.count == mark + 1);
  REQUIRE(f.log[mark].op == op);
  return f.log[mark];
}
void use(Builder const& b, void const* id)
{
  auto mark   = active->count;
  auto config = b.build();
  REQUIRE(config.has_value());
  CHECK(single(*active, mark, call::build).input == id);
}
constexpr std::array errors{
  std::pair<sirius_status, Code>{SIRIUS_INVALID_CONFIGURATION, Code::invalid_configuration},
  std::pair<sirius_status, Code>{SIRIUS_INVALID_ARGUMENT, Code::invalid_argument},
  std::pair<sirius_status, Code>{SIRIUS_ALLOCATION_FAILURE, Code::allocation_failure},
  std::pair<sirius_status, Code>{SIRIUS_INTERNAL_ERROR, Code::internal_error},
  std::pair<sirius_status, Code>{SIRIUS_CONFIGURATION_IO, Code::configuration_io},
  std::pair<sirius_status, Code>{SIRIUS_MALFORMED_YAML, Code::malformed_yaml},
  std::pair<sirius_status, Code>{SIRIUS_CONTEXT_INITIALIZATION, Code::context_initialization},
  std::pair<sirius_status, Code>{99, Code::internal_error}};

// Keep the optimized control's message storage observable across the call boundary.
[[gnu::noinline]] auto refusal(Builder const& b) noexcept { return b.build(); }
[[gnu::noinline]] auto refusal(ContextBuilder const& b) noexcept { return b.build(); }
[[gnu::noinline]] auto plan_refusal() noexcept { return sirius::Expression::literal_int64(7); }

void consumed(recorder const& f, std::size_t mark, call op, bool present = true)
{
  REQUIRE(f.count > mark);
  CHECK(f.log[mark].op == op);
  CHECK(f.log[mark].output == nullptr);
  auto* diagnostic = f.log[mark].diagnostic;
  REQUIRE((diagnostic != nullptr) == present);
  unsigned reads{}, destroys{};
  for (auto i = mark + 1; i < f.count; ++i) {
    auto const& e = f.log[i];
    CHECK(e.input == diagnostic);
    CHECK((e.op == call::message || e.op == call::size || e.op == call::destroy));
    if (e.op == call::message) reads |= 1;
    if (e.op == call::size) reads |= 2;
    if (e.op == call::destroy) ++destroys;
  }
  CHECK(destroys == (present ? 1 : 0));
  if (present) {
    CHECK(reads == 3);
    CHECK(diagnostic->live == 0);
  }
}
}  // namespace

TEST_CASE("Object-store creations adopt one reference or throw", "[object_store_cpp_abi]")
{
  fixture f;
  auto check = [&]<class T>(call op, call release) {
    auto mark = f.count;
    {
      T value;
      REQUIRE(single(f, mark, op).output != nullptr);
    }
    REQUIRE(f.log[mark + 1].op == release);
    CHECK(f.log[mark + 1].input == f.log[mark].output);
    for (auto [status, code] : errors) {
      for (bool present : {false, true}) {
        f.next = {status, present ? std::optional{"before\0after"sv} : std::nullopt};
        mark   = f.count;
        if (code == Code::allocation_failure) {
          REQUIRE_THROWS_AS(T{}, std::bad_alloc);
        } else {
          try {
            T unexpected;
            FAIL("create succeeded");
          } catch (std::runtime_error const& e) {
            CHECK(std::string_view(e.what()) == (present ? "before" : ""));
          }
        }
        REQUIRE(f.log[mark].op == op);
        CHECK(f.log[mark].output == nullptr);
        for (auto i = mark + 1; i < f.count; ++i) {
          auto kind = f.log[i].op;
          CHECK((kind == call::message || kind == call::size || kind == call::destroy));
        }
      }
    }
  };
  check.template operator()<Builder>(call::builder, call::release_b);
  check.template operator()<Registry>(call::registry, call::release_r);
  f.balanced();
}

TEST_CASE("Object-store copies and rvalues retain their source", "[object_store_cpp_abi]")
{
  fixture f;
  auto exercise = [&]<class T>(
                    T& a, T& b, void const* ai, void const* bi, call retain, call release) {
    CAPTURE(retain);
    auto const& self = a;
    a                = self;

    auto mark = f.count;
    {
      T copy(a);
      auto const retained = single(f, mark, retain);
      CHECK(retained.input == ai);
      REQUIRE(f.valid);
      mark = f.count;
      copy = std::move(b);
      REQUIRE(f.count == mark + 2);
      CHECK(f.log[mark].op == retain);
      CHECK(f.log[mark].input == bi);
      CHECK(f.log[mark + 1].op == release);
      CHECK(f.log[mark + 1].input == ai);
      auto const& alias = copy;
      copy              = alias;
      copy              = b;
      mark              = f.count;
      T rvalue(std::move(b));
      CHECK(single(f, mark, retain).input == bi);
      mark = f.count;
      T again(b);
      CHECK(single(f, mark, retain).input == bi);
      mark = f.count;
      a    = again;
      REQUIRE(f.count == mark + 2);
      CHECK(f.log[mark].op == retain);
      CHECK(f.log[mark].input == bi);
      CHECK(f.log[mark + 1].op == release);
      CHECK(f.log[mark + 1].input == ai);
      mark = f.count;
    }
    REQUIRE(f.count == mark + 3);
    for (auto i = mark; i < f.count; ++i) {
      CHECK(f.log[i].op == release);
      CHECK(f.log[i].input == bi);
    }
  };
  {
    Builder a, b;
    auto c = a.build();
    auto d = b.build();
    REQUIRE(c.has_value());
    REQUIRE(d.has_value());
    Registry x, y;
    REQUIRE(f.count == 6);
    exercise(a, b, f.log[0].output, f.log[1].output, call::retain_b, call::release_b);
    exercise(*c, *d, f.log[2].output, f.log[3].output, call::retain_c, call::release_c);
    exercise(x, y, f.log[4].output, f.log[5].output, call::retain_r, call::release_r);
  }
  f.balanced();
}

TEST_CASE("Object-store text methods forward bounded views and return the new builder",
          "[object_store_cpp_abi]")
{
  fixture f;
  std::string storage(317, 'x');
  {
    Builder original;
    auto id = single(f, 0, call::builder).output;
    for (auto field : fields)
      for (auto view : spans(storage)) {
        CAPTURE(field.op, view.size());
        auto mark    = f.count;
        bool invalid = view.find('\0') != view.npos;
        if (invalid) f.next = {SIRIUS_INVALID_ARGUMENT, std::nullopt};
        auto child = (original.*field.member)(view);
        REQUIRE(child.has_value() == !invalid);
        auto e = single(f, mark, field.op);
        CHECK(e.input == id);
        CHECK(e.text == view.data());
        CHECK(e.length == view.size());
        if (child) {
          REQUIRE(e.output != id);
          use(*child, e.output);
        }
        use(original, id);
      }
  }
  f.balanced();
}

TEST_CASE("Object-store selectors preserve all 32 bits and return their C output",
          "[object_store_cpp_abi]")
{
  fixture f;
  {
    Builder original;
    auto id = single(f, 0, call::builder).output;
    for (auto op : {call::transport, call::signing}) {
      for (std::uint32_t v : {0U, 1U, 2U, 3U, 256U, UINT32_MAX}) {
        CAPTURE(op, v);
        auto mark  = f.count;
        bool valid = v <= (op == call::transport ? 2U : 1U);
        if (!valid) f.next = {SIRIUS_INVALID_ARGUMENT, std::nullopt};
        auto child = op == call::transport ? original.with_transport(static_cast<Transport>(v))
                                           : original.with_signing_mode(static_cast<Signing>(v));
        REQUIRE(child.has_value() == valid);
        auto e = single(f, mark, op);
        CHECK(e.input == id);
        CHECK(e.selector == v);
        if (child) {
          REQUIRE(e.output != id);
          use(*child, e.output);
        }
        use(original, id);
      }
    }
  }
  f.balanced();
}

TEST_CASE("Object-store registration borrows the supplied configuration and chains registries",
          "[object_store_cpp_abi]")
{
  fixture f;
  std::string storage = "s3://bucket/" + std::string(313, 'p') + "/";
  {
    Builder b;
    auto one = b.build();
    auto two = b.build();
    REQUIRE(one.has_value());
    REQUIRE(two.has_value());
    CHECK(f.log[1].input == f.log[0].output);
    CHECK(f.log[2].input == f.log[0].output);
    CHECK(f.log[1].op == call::build);
    CHECK(f.log[2].op == call::build);
    Registry r;
    REQUIRE(f.count == 4);
    auto const root = f.log[3].output;
    for (auto v : spans(storage)) {
      auto mark    = f.count;
      bool invalid = v.find('\0') != v.npos;
      if (invalid) f.next = {SIRIUS_INVALID_ARGUMENT, std::nullopt};
      auto first = r.with_store(v, *one);
      REQUIRE(first.has_value() == !invalid);
      auto e = single(f, mark, call::store);
      CHECK(e.input == root);
      CHECK(e.config == f.log[1].output);
      CHECK(e.text == v.data());
      CHECK(e.length == v.size());
      if (!first) continue;
      mark        = f.count;
      auto second = first->with_store(v, *two);
      REQUIRE(second.has_value());
      auto next = single(f, mark, call::store);
      CHECK(next.input == e.output);
      CHECK(next.config == f.log[2].output);
      CHECK(next.text == v.data());
      CHECK(next.length == v.size());
      mark       = f.count;
      auto third = second->with_store({}, *one);
      REQUIRE(third.has_value());
      CHECK(single(f, mark, call::store).input == next.output);
    }
  }
  f.balanced();
}

TEST_CASE("Object-store failures preserve the native category and diagnostic bytes",
          "[object_store_cpp_abi]")
{
  fixture f;
  {
    Builder b;
    Registry r;
    auto config = b.build();
    REQUIRE(config.has_value());
    auto check = [&](call op, void const* id, auto invoke) {
      for (auto [status, code] : errors)
        for (bool present : {false, true}) {
          CAPTURE(op, status, present);
          constexpr auto text = "reason\0suffix"sv;
          auto mark           = f.count;
          f.next              = {status, present ? std::optional{text} : std::nullopt};
          auto result         = invoke();
          REQUIRE_FALSE(result.has_value());
          REQUIRE(f.log[mark].op == op);
          CHECK(f.log[mark].input == id);
          CHECK(result.error().code == code);
          CHECK(result.error().message == (present ? text : ""sv));
          CHECK(f.log[mark].output == nullptr);
          auto diag = f.log[mark].diagnostic;
          REQUIRE((diag != nullptr) == present);
          if (diag) CHECK(diag->live == 0);
          mark         = f.count;
          auto success = invoke();
          REQUIRE(success.has_value());
          CHECK(single(f, mark, op).input == id);
        }
    };
    for (auto field : fields)
      check(field.op, f.log[0].output, [&] { return (b.*field.member)("x"); });
    check(call::transport, f.log[0].output, [&] { return b.with_transport(Transport::rdma); });
    check(call::signing, f.log[0].output, [&] { return b.with_signing_mode(Signing::header); });
    check(call::build, f.log[0].output, [&] { return b.build(); });
    check(call::store, f.log[1].output, [&] { return r.with_store({}, *config); });
  }
  f.balanced();
}

TEST_CASE("Object-store message-copy allocation failure preserves the refusal",
          "[object_store_cpp_abi]")
{
  fixture f;
  std::string text(4096, 'q');
  text[129] = '\0';
  {
    Builder b;
    for (auto [status, code] : {errors[0], errors[1]}) {
      std::size_t observed{};
      unsigned control_reads{};
      for (bool fail : {false, true, false}) {
        f.next    = {status, text, fail ? allocation::mode::fail : allocation::mode::observe};
        auto mark = f.count;
        std::atomic_signal_fence(std::memory_order_seq_cst);
        auto result = refusal(b);
        std::atomic_signal_fence(std::memory_order_seq_cst);
        auto trace = std::exchange(allocation::current, {});
        REQUIRE_FALSE(result.has_value());
        REQUIRE(f.log[mark].diagnostic != nullptr);
        CHECK(trace.diagnostic == f.log[mark].diagnostic);
        CHECK(f.log[mark].diagnostic->live == 0);
        CHECK(result.error().code == code);
        REQUIRE(trace.calls == 1);
        if (fail) {
          CHECK(trace.fired);
          CHECK(trace.bytes == observed);
          CHECK(trace.reads_at_allocation == control_reads);
          CHECK(result.error().message.empty());
        } else {
          CHECK_FALSE(trace.fired);
          CHECK(result.error().message == text);
          REQUIRE(trace.bytes >= text.size());
          REQUIRE(trace.reads_at_allocation != 0);
          observed      = trace.bytes;
          control_reads = trace.reads_at_allocation;
        }
      }
    }
  }
  f.balanced();
}

TEST_CASE("Context and plan failures preserve categories when diagnostic copying fails",
          "[object_store_cpp_abi]")
{
  fixture f;
  std::string text(4096, 'q');
  text[129]  = '\0';
  auto check = [&](call op, auto invoke) {
    for (auto [status, code] : {errors[0], errors[3]}) {
      CAPTURE(op, status);
      std::size_t observed{};
      for (bool fail : {false, true, false}) {
        CAPTURE(fail);
        f.next    = {status, text, fail ? allocation::mode::fail : allocation::mode::observe};
        auto mark = f.count;
        std::atomic_signal_fence(std::memory_order_seq_cst);
        auto result = invoke();
        std::atomic_signal_fence(std::memory_order_seq_cst);
        auto trace = std::exchange(allocation::current, {});
        REQUIRE_FALSE(result.has_value());
        consumed(f, mark, op);
        CHECK(trace.diagnostic == f.log[mark].diagnostic);
        CHECK(result.error().code == code);
        REQUIRE(trace.calls == 1);
        CHECK(trace.reads_at_allocation == 3);
        if (fail) {
          CHECK(trace.fired);
          CHECK(trace.bytes == observed);
          CHECK(result.error().message.empty());
        } else {
          CHECK_FALSE(trace.fired);
          CHECK(result.error().message == text);
          REQUIRE(trace.bytes >= text.size());
          observed = trace.bytes;
        }
      }
    }
  };
  {
    ContextBuilder b;
    check(call::context_build, [&] { return refusal(b); });
    check(call::literal, [] { return plan_refusal(); });
  }
  f.balanced();
}

TEST_CASE("Throwing wrappers distinguish native allocation failure from diagnostic copy failure",
          "[object_store_cpp_abi]")
{
  fixture f;
  std::string text(4096, 'q');
  text[129]  = '\0';
  auto check = [&]<class T>(call op) {
    std::size_t observed{};
    for (unsigned scenario = 0; scenario < 4; ++scenario) {
      CAPTURE(op, scenario);
      bool const allocation_failure = scenario < 2;
      bool const present            = scenario != 0;
      bool const fail               = scenario == 3;
      sirius_status const status =
        allocation_failure ? SIRIUS_ALLOCATION_FAILURE : SIRIUS_INTERNAL_ERROR;
      auto const watch = allocation_failure ? allocation::mode::off
                         : fail             ? allocation::mode::fail
                                            : allocation::mode::observe;
      f.next    = {status, present ? std::optional<std::string_view>{text} : std::nullopt, watch};
      auto mark = f.count;
      bool bad_alloc{}, runtime_error{}, message_matches{};
      try {
        T unexpected;
      } catch (std::bad_alloc const&) {
        bad_alloc = true;
      } catch (std::runtime_error const& error) {
        runtime_error   = true;
        message_matches = std::string_view(error.what()) ==
                          (fail ? std::string_view{} : std::string_view(text).substr(0, 129));
      }
      auto trace = std::exchange(allocation::current, {});
      consumed(f, mark, op, present);
      CHECK(trace.diagnostic == f.log[mark].diagnostic);
      CHECK(bad_alloc == allocation_failure);
      CHECK(runtime_error == !allocation_failure);
      if (!allocation_failure) {
        CHECK(message_matches);
        CHECK(trace.first_reads == 3);
        if (fail) {
          CHECK(trace.fired);
          CHECK(trace.calls == 1);
          CHECK(trace.bytes == observed);
        } else {
          CHECK_FALSE(trace.fired);
          REQUIRE(trace.first_bytes >= text.size());
          observed = trace.first_bytes;
        }
      }
    }
  };
  check.template operator()<ContextBuilder>(call::context_builder);
  check.template operator()<Builder>(call::builder);
  check.template operator()<Registry>(call::registry);
  f.balanced();
}
