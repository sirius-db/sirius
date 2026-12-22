// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/parquet_scan_types.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "planner/lake_scan_occurrences.hpp"
#include "sirius/exception.hpp"
#include "sirius/ffi.hpp"
#include "sirius_ffi_testing.hpp"
#include "utils/ffi_object_store_fixture.hpp"
#include "utils/host_allocation_fault.hpp"
#include "utils/lake_marker_fixture.hpp"
#include "utils/lake_peer_process.hpp"
#include "utils/s3_backend.hpp"
#include "utils/s3_test_env.hpp"

#include <duckdb/common/arrow/arrow.hpp>
#include <duckdb/main/client_context_state.hpp>
#include <duckdb/parser/parser.hpp>
#include <duckdb/planner/planner.hpp>
#include <substrait/plan.pb.h>

#include <atomic>
#include <cctype>
#include <chrono>
#include <future>
#include <limits>

namespace {
using namespace sirius::test::lake_marker;
namespace ffi  = sirius::ffi;
namespace hook = ffi::testing;
namespace peer = sirius::test::lake_peer;
using sirius::test::sql_literal;
using ids    = std::vector<std::int64_t>;
using status = ffi::LakeStatus;

template <class E>
constexpr auto wire(E value)
{
  return static_cast<std::underlying_type_t<E>>(value);
}

std::string name(std::uint64_t id)
{
  status s;
  auto n = ffi::lake_scan_name(id, s);
  REQUIRE(n);
  REQUIRE_FALSE(s.present);
  return *n;
}

substrait::Rel named(std::vector<std::string> names)
{
  substrait::Rel rel;
  auto* read = rel.mutable_read();
  for (auto const& n : names)
    read->mutable_named_table()->add_names(n);
  auto* schema = read->mutable_base_schema();
  schema->add_names("a");
  auto* st = schema->mutable_struct_();
  st->set_nullability(substrait::Type_Nullability_NULLABILITY_REQUIRED);
  st->add_types()->mutable_i64()->set_nullability(substrait::Type_Nullability_NULLABILITY_NULLABLE);
  return rel;
}

substrait::Rel local_read(std::string const& path,
                          std::uint64_t start  = 0,
                          std::uint64_t length = 0)
{
  substrait::Rel r;
  auto* file = r.mutable_read()->mutable_local_files()->add_items();
  file->set_uri_file(path);
  file->set_start(start);
  file->set_length(length);
  file->mutable_parquet();
  return r;
}

substrait::Rel both(substrait::Rel a, substrait::Rel b)
{
  substrait::Rel r;
  auto* s = r.mutable_set();
  s->set_op(substrait::SetRel::SET_OP_UNION_ALL);
  *s->add_inputs() = std::move(a);
  *s->add_inputs() = std::move(b);
  return r;
}

std::string plan(substrait::Rel r,
                 std::vector<std::string> names = {"a"},
                 std::string function           = {})
{
  substrait::Plan p;
  if (!function.empty()) {
    auto* fn = p.add_extensions()->mutable_extension_function();
    fn->set_function_anchor(1);
    fn->set_name(function);
  }
  auto* root = p.add_relations()->mutable_root();
  for (auto const& n : names)
    root->add_names(n);
  *root->mutable_input() = std::move(r);
  return p.SerializeAsString();
}

void begin(ffi::Fragment& f, std::uint64_t id, status& s)
{
  f.scan_begin(id, wire(lake::profile::parquet_files), 1, "", "", s);
}

void col(ffi::Fragment& f, std::uint64_t id, status& s)
{
  f.scan_add_column(
    id, "a", wire(T::BIGINT), true, false, 0, wire(lake::missing_policy::required), s);
}

void file(
  ffi::Fragment& f, std::uint64_t id, std::string const& path, std::uint64_t size, status& s)
{
  f.scan_add_file(id,
                  path,
                  size,
                  false,
                  0,
                  "",
                  false,
                  {},
                  {},
                  false,
                  0,
                  "",
                  wire(lake::visibility::not_declared),
                  {},
                  s);
}

void declare(ffi::Fragment& f, std::uint64_t id, std::optional<lake::data_file> const& d, status& s)
{
  begin(f, id, s);
  col(f, id, s);
  if (d) file(f, id, d->location, d->size, s);
  f.scan_end(id, s);
  REQUIRE_FALSE(s.present);
}

template <class F>
void refusal(status& s, F&& action, C c, R r, P p)
{
  REQUIRE_THROWS(action());
  REQUIRE(s.present);
  CHECK(s.cls == wire(c));
  CHECK(s.reason == wire(r));
  CHECK(s.phase == wire(p));
}

template <class A>
struct released {
  A value{};
  ~released()
  {
    if (value.release) value.release(&value);
  }
};

ids take(ArrowArrayStream& stream, std::size_t width = 1)
{
  released<ArrowSchema> schema;
  REQUIRE(stream.get_schema(&stream, &schema.value) == 0);
  REQUIRE(schema.value.n_children == static_cast<std::int64_t>(width));
  for (std::size_t i = 0; i < width; ++i) {
    auto* ch = schema.value.children[i];
    REQUIRE(ch);
    CHECK(std::string(ch->format) == "l");
    CHECK(std::string(ch->name) == (i ? "b" : "a"));
  }
  ids out;
  for (;;) {
    released<ArrowArray> chunk;
    REQUIRE(stream.get_next(&stream, &chunk.value) == 0);
    if (!chunk.value.release) break;
    for (std::int64_t i = 0; i < chunk.value.length; ++i)
      for (std::size_t j = 0; j < width; ++j) {
        auto* a = chunk.value.children[j];
        REQUIRE(a->null_count == 0);
        REQUIRE(a->buffers[1]);
        out.push_back(static_cast<std::int64_t const*>(a->buffers[1])[a->offset + i]);
      }
  }
  return out;
}

ids drain(ffi::Fragment& f, status& s, std::size_t width = 1)
{
  f.run(s);
  REQUIRE_FALSE(s.present);
  released<ArrowArrayStream> out;
  f.result_to_arrow(reinterpret_cast<std::uintptr_t>(&out.value), s);
  REQUIRE_FALSE(s.present);
  return take(out.value, width);
}

struct environment {
  sirius::test::scratch_dir scratch{"ffi_lake"};
  std::unique_ptr<ffi::Context> ctx;
  status s;
  std::shared_ptr<lake::scan_observer> obs = std::make_shared<lake::scan_observer>();
  explicit environment(bool enabled = true)
  {
    auto base = std::filesystem::path(SIRIUS_PROJECT_ROOT) / "test/cpp/scan/memory.yaml";
    std::ifstream in(base);
    REQUIRE(in);
    auto cfg = scratch.file("engine.yaml");
    {
      std::ofstream out(cfg);
      out << in.rdbuf();
      if (enabled) out << "\n  lake_scan:\n    enabled: true\n";
      REQUIRE(out.good());
    }
    ctx = ffi::make_context_from_config(cfg);
  }
  auto frag()
  {
    auto f = ffi::make_fragment(*ctx);
    hook::set_lake_observer(*f, obs);
    return f;
  }
  std::string parquet(std::string n, std::string q)
  {
    auto path = scratch.file(n + ".parquet");
    hook::with_connection(*ctx, [&](duckdb::Connection& c) {
      auto res = c.Query("COPY (" + q + ") TO " + sql_literal(path) +
                         " (FORMAT PARQUET, COMPRESSION UNCOMPRESSED, ROW_GROUP_SIZE 2048)");
      REQUIRE_FALSE(res->HasError());
    });
    return path;
  }
  auto one(int v)
  {
    return local(parquet("file" + std::to_string(v), "SELECT " + std::to_string(v) + "::BIGINT a"));
  }
};

scan::sirius_gpu_scan_operator const* find_gpu_scan(sirius::op::sirius_physical_operator const& op)
{
  if (op.type == sirius::op::SiriusPhysicalOperatorType::GPU_SCAN) {
    return &op.Cast<scan::sirius_gpu_scan_operator>();
  }
  for (auto const& child : op.get_children()) {
    if (auto const* found = find_gpu_scan(child.get())) return found;
  }
  return nullptr;
}

class scoped_warmup_open_barrier {
 public:
  scoped_warmup_open_barrier(lake::scan_observer& obs,
                             peer::server const& srv,
                             std::string expected_location,
                             std::string expected_bucket_path,
                             std::uint64_t prev_cut_id,
                             std::size_t expected_warmups)
    : obs_(obs),
      previous_before_open_(std::move(obs.before_open)),
      prev_cut_id_(prev_cut_id),
      expected_warmups_(expected_warmups)
  {
    auto const base_snap = srv.snapshot();
    if (base_snap.synced_last_id != prev_cut_id_) {
      obs_.before_open = std::move(previous_before_open_);
      throw std::runtime_error("warmup barrier prev_cut_id mismatch against peer synced_last_id");
    }
    std::size_t prior_warmups = 0;
    for (auto const& ex : base_snap.exchanges) {
      if (ex.kind == "warmup") ++prior_warmups;
    }
    target_total_warmups_ = prior_warmups + expected_warmups_;
    armed_                = true;

    obs_.before_open =
      [this, &srv, loc = std::move(expected_location), bpath = std::move(expected_bucket_path)](
        std::string_view path, std::string_view ep) {
        if (path == loc) {
          auto const call_num = invocations_.fetch_add(1) + 1;
          if (call_num != 1) {
            std::lock_guard lk(mtx_);
            ok_             = false;
            duplicate_seen_ = true;
            if (error_.empty()) {
              error_ = "unexpected multiple before_open calls on single-object warmup barrier";
            }
          } else {
            bool call_ok           = false;
            std::uint64_t call_cut = 0;
            std::string call_error;
            try {
              auto const cut = srv.wait_for_warmups_since(
                prev_cut_id_, expected_warmups_, target_total_warmups_, bpath);
              call_cut = cut.synced_last_id;
              call_ok  = true;
            } catch (std::exception const& e) {
              call_error = e.what();
            } catch (...) {
              call_error = "unknown exception in warmup open barrier";
            }
            std::lock_guard lk(mtx_);
            warmup_cut_id_ = call_cut;
            if (!duplicate_seen_) {
              ok_    = call_ok;
              error_ = std::move(call_error);
            } else {
              ok_ = false;
              if (!call_ok && !call_error.empty()) error_ = std::move(call_error);
            }
          }
        }
        if (previous_before_open_) previous_before_open_(path, ep);
      };
  }

  ~scoped_warmup_open_barrier() noexcept { disarm(); }
  scoped_warmup_open_barrier(scoped_warmup_open_barrier const&)            = delete;
  scoped_warmup_open_barrier& operator=(scoped_warmup_open_barrier const&) = delete;

  void disarm() noexcept
  {
    if (!armed_) return;
    armed_ = false;
    try {
      obs_.before_open = std::move(previous_before_open_);
    } catch (...) {
    }
  }

  std::uint64_t verify_and_disarm()
  {
    disarm();
    std::lock_guard lk(mtx_);
    INFO("warmup open barrier diagnostic: " << error_);
    REQUIRE(invocations_.load() == 1);
    REQUIRE(ok_);
    CHECK(warmup_cut_id_ == prev_cut_id_ + expected_warmups_);
    return warmup_cut_id_;
  }

 private:
  lake::scan_observer& obs_;
  decltype(lake::scan_observer::before_open) previous_before_open_;
  std::uint64_t prev_cut_id_        = 0;
  std::size_t expected_warmups_     = 0;
  std::size_t target_total_warmups_ = 0;
  bool armed_                       = false;
  std::atomic<unsigned> invocations_{0};
  std::mutex mtx_;
  bool ok_                     = false;
  bool duplicate_seen_         = false;
  std::uint64_t warmup_cut_id_ = 0;
  std::string error_;
};

TEST_CASE("F01 F02: typed FFI and SQL register the same binary key and Arrow schema",
          "[ffi_lake][isolated_context]")
{
  environment e;
  auto f = e.frag();
  auto d = e.one(41);
  declare(*f, 7, d, e.s);
  f->build(plan(named({name(7)})), e.s);
  auto key = hook::lake_provider_key(*f, 7);
  CHECK(std::count(key.begin(), key.end(), '\0') > 0);
  CHECK(drain(*f, e.s) == ids{41});
  f.reset();
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    auto r = request({d});
    std::array ds{lake::declared_scan{8, r}};
    auto g = lake::declare_scans(*c.context, ds, {});
    c.BeginTransaction();
    auto logical = c.ExtractPlan("SELECT * FROM sirius_lake_scan(8::BIGINT)");
    sirius::planner::scan_contract_provenance pr;
    pr.finalize_generation = 1;
    sirius::planner::sirius_physical_plan_generator gen(*c.context, pr);
    auto physical = gen.create_plan(std::move(logical));
    REQUIRE(physical);
    REQUIRE(gen.read_views->entries().size() == 1);
    auto const& v =
      gen.read_views->entry_for_scan_node(gen.read_views->entries()[0].contract.scan_node_id);
    auto const& sql_key =
      std::get<scan::provider_read_identity>(v.contract.view->identity->data_view).key;
    REQUIRE(sql_key.size() == key.size());
    CHECK(key == sql_key);
    c.Commit();
    lake::retire_scans(*c.context, g);
  });
  auto empty = e.frag();
  declare(*empty, 7, {}, e.s);
  empty->build(plan(named({name(7)})), e.s);
  CHECK(drain(*empty, e.s).empty());
}

TEST_CASE(
  "F03 F04 F05 F07: refuse bad occurrences before opens then correct the build on the same "
  "fragment",
  "[ffi_lake][isolated_context]")
{
  auto recipe = GENERATE(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10);
  CAPTURE(recipe);
  environment e;
  auto d               = e.one(31);
  bool const empty_arm = (recipe == 10);
  auto f               = e.frag();
  declare(*f, 1, empty_arm ? std::nullopt : std::optional{d}, e.s);
  auto good    = named({name(1)});
  auto bad     = good;
  auto fixed   = good;
  ids expected = empty_arm ? ids{} : ids{31};
  std::uint64_t retired_shadow_gen{};
  if (recipe == 0) bad = named({"main", name(1)});
  if (recipe == 1) {
    auto n = name(1);
    for (char& ch : n)
      ch = static_cast<char>(std::toupper(static_cast<unsigned char>(ch)));
    bad = named({n});
  }
  if (recipe == 2) bad = named({"sirius_lake_scan"});
  if (recipe == 3) {
    bad      = both(good, named({name(2)}));
    fixed    = bad;
    expected = {31, 47};
  }
  if (recipe == 4) bad = local_read(d.location);
  if (recipe == 5) bad = both(good, good);
  if (recipe == 6) {
    hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
      std::array ds{lake::declared_scan{39, request({d})}};
      retired_shadow_gen = lake::declare_scans(*c.context, ds, {});
      REQUIRE_FALSE(
        c.Query("CREATE TEMP VIEW user_shadow AS SELECT * FROM sirius_lake_scan(39::BIGINT)")
          ->HasError());
    });
    bad = both(good, named({"user_shadow"}));
  }
  if (recipe == 7) {
    substrait::Rel filtered;
    auto* op             = filtered.mutable_filter();
    *op->mutable_input() = good;
    op->mutable_condition()->mutable_literal()->set_boolean(false);
    bad = std::move(filtered);
  }
  if (recipe == 8) hook::substitute_lake_source_once(*f, 1);
  if (recipe == 9 || recipe == 10) hook::substitute_lake_binding_once(*f, 1);
  refusal(
    e.s,
    [&] { f->build(plan(bad), e.s); },
    C::invalid,
    recipe < 3 ? R::lake_reserved_read : R::lake_occurrence,
    P::validation);
  CHECK(e.obs->open_attempts.load() == 0);
  if (recipe == 6) {
    hook::with_connection(
      *e.ctx, [&](duckdb::Connection& c) { lake::retire_scans(*c.context, retired_shadow_gen); });
  }
  if (recipe == 3) declare(*f, 2, e.one(47), e.s);
  f->build(plan(fixed), e.s);
  CHECK_FALSE(e.s.present);
  auto got = drain(*f, e.s);
  std::sort(got.begin(), got.end());
  CHECK(got == expected);
  if (empty_arm) {
    CHECK(e.obs->open_attempts.load() == 0);
  } else {
    CHECK(e.obs->open_attempts.load() > 0);
  }
}

TEST_CASE("F06 F17: occurrences are per live fragment and per scan id rather than per object",
          "[ffi_lake][isolated_context]")
{
  environment e;
  auto d = e.one(11), d2 = e.one(22);
  auto a = e.frag(), b = e.frag(), missing = e.frag();
  declare(*a, 1, d, e.s);
  declare(*a, 2, d, e.s);
  declare(*b, 1, d2, e.s);
  substrait::Rel joined;
  *joined.mutable_cross()->mutable_left()  = named({name(1)});
  *joined.mutable_cross()->mutable_right() = named({name(2)});
  a->build(plan(joined, {"a", "b"}), e.s);
  auto one = plan(named({name(1)}));
  b->build(one, e.s);
  refusal(e.s, [&] { missing->build(one, e.s); }, C::invalid, R::lake_occurrence, P::validation);
  CHECK(drain(*b, e.s) == ids{22});
  CHECK(drain(*a, e.s, 2) == ids{11, 11});
}

TEST_CASE("F08: protected view creation never replaces an existing table or temporary view",
          "[ffi_lake][isolated_context]")
{
  bool temp = GENERATE(false, true);
  environment e;
  auto n = name(1);
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    REQUIRE_FALSE(c.Query(std::string("CREATE ") + (temp ? "TEMP VIEW " : "TABLE main.") + n +
                          " AS SELECT 78::BIGINT a")
                    ->HasError());
  });
  auto f = e.frag();
  declare(*f, 1, {}, e.s);
  refusal(
    e.s,
    [&] { f->build(plan(named({n})), e.s); },
    C::failed,
    R::lake_namespace_collision,
    P::validation);
  CHECK(e.obs->open_attempts.load() == 0);
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    auto res = c.Query("SELECT * FROM " + n);
    REQUIRE_FALSE(res->HasError());
    CHECK(res->Collection().GetValue(0, 0).ToString() == "78");
  });
}

void check_clean_peer_exchange(peer::paired_exchange const& ex)
{
  CHECK(ex.kind != "get");
  CHECK(ex.kind != "invalid_range");
  CHECK(ex.kind != "unexpected");
  CHECK(ex.kind != "error");
  CHECK(ex.complete);
  CHECK(ex.bytes_exact);
  CHECK_FALSE(ex.disconnected);
  CHECK(ex.error.empty());
}

void check_valid_open_probe(peer::paired_exchange const& ex,
                            std::string_view expected_path,
                            std::string_view expected_tag,
                            std::size_t expected_object_bytes)
{
  REQUIRE(expected_object_bytes > 0);
  check_clean_peer_exchange(ex);
  CHECK(ex.kind == "probe");
  CHECK(ex.path == expected_path);
  CHECK(ex.object_bytes == expected_object_bytes);
  CHECK(ex.object_tag == expected_tag);
  CHECK(ex.response_tag == expected_tag);
  CHECK_FALSE(ex.tag_mutated);
  if (ex.method == "HEAD") {
    CHECK(ex.range.empty());
    CHECK(ex.content_range.empty());
    CHECK(ex.status == 200);
    CHECK(ex.expected_bytes == 0);
    CHECK(ex.sent_bytes == 0);
    CHECK(ex.content_length == expected_object_bytes);
    return;
  }
  CHECK(ex.method == "GET");
  REQUIRE(ex.range.starts_with("bytes=-"));
  auto const suffix_req = peer::detail::parse_exact_uint<std::size_t>(
    std::string_view(ex.range).substr(7), "suffix probe length");
  REQUIRE(suffix_req >= 1);
  auto const want_lo =
    suffix_req >= expected_object_bytes ? std::size_t{0} : expected_object_bytes - suffix_req;
  auto const want_hi  = expected_object_bytes - 1;
  auto const want_len = want_hi - want_lo + 1;
  CHECK(ex.status == 206);
  CHECK(ex.expected_bytes == want_len);
  CHECK(ex.content_length == want_len);
  CHECK(ex.sent_bytes == want_len);
  CHECK(ex.content_range == "bytes " + std::to_string(want_lo) + "-" + std::to_string(want_hi) +
                              "/" + std::to_string(expected_object_bytes));
}

void check_valid_conditional_data(peer::paired_exchange const& ex,
                                  std::string_view expected_path,
                                  std::string_view expected_tag,
                                  std::size_t expected_object_bytes)
{
  REQUIRE(expected_object_bytes > 0);
  check_clean_peer_exchange(ex);
  CHECK(ex.kind == "data");
  CHECK(ex.path == expected_path);
  CHECK(ex.method == "GET");
  CHECK(ex.if_match == expected_tag);
  CHECK(ex.object_tag == expected_tag);
  CHECK(ex.response_tag == expected_tag);
  CHECK_FALSE(ex.tag_mutated);
  REQUIRE(ex.range.starts_with("bytes="));
  CHECK_FALSE(ex.range.starts_with("bytes=-"));
  CHECK(ex.object_bytes == expected_object_bytes);
  CHECK(ex.status == 206);
  CHECK(ex.expected_bytes > 0);
  CHECK(ex.expected_bytes <= expected_object_bytes);
  CHECK(ex.content_length == ex.expected_bytes);
  CHECK(ex.sent_bytes == ex.expected_bytes);
  CHECK_FALSE(ex.content_range.empty());
}

TEST_CASE(
  "F09 F10 F11: failed commit releases the owner and live publication cannot reroute its retry",
  "[ffi_lake][isolated_context][s3]")
{
  using namespace sirius::test;
  if (s3::skip_or_fail_unless(ensure_s3_test_env(), "route retry needs the managed S3 service"))
    return;
  environment e;
  std::size_t expected_warmups = 0;
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    auto const sirius_ctx = get_registered_sirius_context(c);
    REQUIRE(sirius_ctx != nullptr);
    auto const& sm = sirius_ctx->get_config().get_scan_manager_config();
    REQUIRE(sm.rest_n_reactors > 0);
    REQUIRE(sm.rest.max_connections > 0);
    expected_warmups = sm.rest_n_reactors * sm.rest.max_connections;
    REQUIRE(expected_warmups / sm.rest_n_reactors == sm.rest.max_connections);
  });

  auto a = e.one(11), b = e.one(22);
  REQUIRE(a.size == b.size);
  auto bucket      = s3::require_env("SIRIUS_TEST_S3_BUCKET");
  auto bucket_path = "/" + bucket;
  auto key         = "reader-a/" + e.scratch.path().filename().string() + ".parquet";
  auto obj_path    = bucket_path + "/" + key;
  auto location    = "s3://" + bucket + "/" + key;
  std::ifstream input(b.location, std::ios::binary);
  std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(input), {}};
  REQUIRE(bytes.size() == b.size);
  REQUIRE(put_s3_test_object(key, bytes));
  peer::server first(a.location, "\"a\"", obj_path);

  sirius::test::object_store_inputs inputs;
  inputs.uri_prefix = "s3://" + bucket + "/reader-a/";
  inputs.session_token.clear();
  inputs.region       = s3::require_env("SIRIUS_TEST_S3_REGION");
  inputs.access_key   = s3_prefix_readers[0].access_key;
  inputs.secret_key   = s3_prefix_readers[0].secret_key;
  inputs.transport    = ffi::Transport::kHttp;
  inputs.signing_mode = ffi::SigningMode::kHeader;
  inputs.endpoint     = first.endpoint();
  auto config_a       = inputs.snapshot();
  inputs.endpoint     = s3::require_env("SIRIUS_TEST_S3_ENDPOINT");
  auto config_b       = inputs.snapshot();
  e.ctx->put_object_store(config_a);
  auto set = [&](auto config) {
    std::array configs{config};
    return ffi::make_object_store_set(configs);
  };
  auto ctx_obs = std::make_shared<lake::scan_observer>();
  hook::set_context_lake_observer(*e.ctx, ctx_obs);
  std::mutex obs_mutex;
  std::vector<std::string> selected_endpoints;
  std::vector<std::string> opened_endpoints;
  e.obs->on_factory_request = [&](std::string_view endpoint) {
    std::lock_guard lock(obs_mutex);
    selected_endpoints.emplace_back(endpoint);
  };
  e.obs->before_open = [&](std::string_view, std::string_view endpoint) {
    std::lock_guard lock(obs_mutex);
    opened_endpoints.emplace_back(endpoint);
  };
  struct observer_cleanup {
    ffi::Context& ctx;
    lake::scan_observer& frag_obs;
    ~observer_cleanup()
    {
      frag_obs.before_open        = {};
      frag_obs.on_factory_request = {};
      hook::set_context_lake_observer(ctx, nullptr);
    }
  } reset_observers{*e.ctx, *e.obs};

  auto f = e.frag();
  declare(*f, 1, data(location, a.size), e.s);
  auto sql          = plan(named({name(1)}));
  auto opens_before = e.obs->open_attempts.load();
  auto reqs_before  = e.obs->factory_requests.load();
  refusal(
    e.s, [&] { f->build(sql, e.s); }, C::unsupported, R::lake_store_unconfigured, P::validation);
  CHECK(e.obs->open_attempts.load() == opens_before);
  CHECK(e.obs->factory_requests.load() == reqs_before);
  CHECK(ctx_obs->factory_requests.load() == 0);
  CHECK(first.max_completed_id() == 0);

  std::uint64_t after_a_id = 0;
  {
    auto control        = e.frag();
    auto a_opens_before = e.obs->open_attempts.load();
    auto a_reqs_before  = e.obs->factory_requests.load();
    {
      std::lock_guard lock(obs_mutex);
      selected_endpoints.clear();
      opened_endpoints.clear();
    }
    declare(*control, 1, data(location, a.size), e.s);
    control->bind_object_stores(set(config_a), e.s);
    control->build(sql, e.s);
    CHECK(e.obs->open_attempts.load() == a_opens_before);
    std::uint64_t warmup_cut{};
    {
      scoped_warmup_open_barrier barrier(*e.obs, first, location, bucket_path, 0, expected_warmups);
      REQUIRE(drain(*control, e.s) == ids{11});
      warmup_cut = barrier.verify_and_disarm();
    }
    CHECK(e.obs->factory_requests.load() > a_reqs_before);
    CHECK(e.obs->open_attempts.load() > a_opens_before);
    CHECK(ctx_obs->factory_requests.load() == 0);
    {
      std::lock_guard lock(obs_mutex);
      REQUIRE_FALSE(selected_endpoints.empty());
      REQUIRE_FALSE(opened_endpoints.empty());
      for (auto const& ep : selected_endpoints)
        CHECK(ep == config_a->endpoint);
      for (auto const& ep : opened_endpoints)
        CHECK(ep == config_a->endpoint);
    }
    auto const snap = first.snapshot();
    after_a_id      = snap.synced_last_id;
    REQUIRE(after_a_id > warmup_cut);
    std::size_t a_probes = 0;
    for (std::size_t idx = static_cast<std::size_t>(warmup_cut); idx < snap.exchanges.size();
         ++idx) {
      auto const& ex = snap.exchanges[idx];
      if (ex.kind == "probe") {
        check_valid_open_probe(ex, obj_path, "\"a\"", a.size);
        ++a_probes;
      } else {
        REQUIRE(ex.kind == "data");
        check_valid_conditional_data(ex, obj_path, "\"a\"", a.size);
      }
    }
    CHECK(a_probes >= 1);
  }

  std::int64_t attempt_id{};
  hook::with_connection(
    *e.ctx, [&](duckdb::Connection& c) { attempt_id = lake::next_scan_id(*c.context); });
  auto owner_a                                  = set(config_a);
  std::weak_ptr<ffi::ObjectStoreSet const> weak = owner_a;
  f->bind_object_stores(owner_a, e.s);
  hook::fail_next_build_commit(*e.ctx);
  auto commit_opens_before = e.obs->open_attempts.load();
  auto commit_reqs_before  = e.obs->factory_requests.load();
  refusal(e.s, [&] { f->build(sql, e.s); }, C::failed, R::lake_commit, P::validation);
  CHECK(e.obs->open_attempts.load() == commit_opens_before);
  CHECK(e.obs->factory_requests.load() == commit_reqs_before);
  CHECK(ctx_obs->factory_requests.load() == 0);
  CHECK(first.max_completed_id() == after_a_id);
  owner_a.reset();
  CHECK(weak.expired());
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    auto views =
      c.Query("SELECT count(*) FROM duckdb_views() WHERE view_name=" + sql_literal(name(1)));
    REQUIRE_FALSE(views->HasError());
    CHECK(views->Collection().GetValue(0, 0).ToString() == "0");
    try {
      (void)lake::find_declared_scan(*c.context, attempt_id);
      FAIL("generation survived commit failure");
    } catch (lake::lake_scan_error const& ex) {
      CHECK(ex.reason() == R::lake_scan_undeclared);
    }
  });

  auto retry_opens_before = e.obs->open_attempts.load();
  auto retry_reqs_before  = e.obs->factory_requests.load();
  refusal(
    e.s, [&] { f->build(sql, e.s); }, C::unsupported, R::lake_store_unconfigured, P::validation);
  CHECK(e.obs->open_attempts.load() == retry_opens_before);
  CHECK(e.obs->factory_requests.load() == retry_reqs_before);
  CHECK(ctx_obs->factory_requests.load() == 0);
  CHECK(first.max_completed_id() == after_a_id);

  e.ctx->put_object_store(config_b);
  f->bind_object_stores(set(config_b), e.s);
  auto b_opens_before = e.obs->open_attempts.load();
  auto b_reqs_before  = e.obs->factory_requests.load();
  {
    std::lock_guard lock(obs_mutex);
    selected_endpoints.clear();
    opened_endpoints.clear();
  }
  peer::gate gate;
  {
    std::future<void> job;
    struct reset {
      ~reset() { hook::set_capture_pause_hook({}); }
    } cleanup;
    peer::release_guard release{gate};
    hook::set_capture_pause_hook([&] { gate.arrive(); });
    job = std::async(std::launch::async, [&] { f->build(sql, e.s); });
    REQUIRE(gate.wait());
    e.ctx->put_object_store(config_a);
    gate.release();
    REQUIRE(job.wait_for(std::chrono::seconds(15)) == std::future_status::ready);
    job.get();
  }
  CHECK(e.obs->open_attempts.load() == b_opens_before);
  CHECK(drain(*f, e.s) == ids{22});
  CHECK(e.obs->factory_requests.load() > b_reqs_before);
  CHECK(e.obs->open_attempts.load() > b_opens_before);
  CHECK(ctx_obs->factory_requests.load() == 0);
  {
    std::lock_guard lock(obs_mutex);
    REQUIRE_FALSE(selected_endpoints.empty());
    REQUIRE_FALSE(opened_endpoints.empty());
    for (auto const& ep : selected_endpoints)
      CHECK(ep == config_b->endpoint);
    for (auto const& ep : opened_endpoints)
      CHECK(ep == config_b->endpoint);
  }
  auto const final_snap = first.finalize();
  for (std::size_t idx = 0; idx < final_snap.exchanges.size(); ++idx) {
    auto const& ex = final_snap.exchanges[idx];
    check_clean_peer_exchange(ex);
    if (idx < static_cast<std::size_t>(after_a_id)) continue;
    CHECK(ex.kind == "warmup");
    CHECK(ex.path == bucket_path);
    CHECK(ex.status == 200);
  }
}

TEST_CASE("F14: a caller-owned status is cleared on success and on unrelated exceptions",
          "[ffi_lake][isolated_context]")
{
  environment e;
  auto f = e.frag();
  hook::fail_next_detail_allocation(*f);
  refusal(e.s, [&] { f->run(e.s); }, C::invalid, R::lake_call_order, P::execution);
  begin(*f, 1, e.s);
  CHECK_FALSE(e.s.present);
  col(*f, 1, e.s);
  f->scan_end(1, e.s);
  e.s.present = true;
  e.s.reason  = static_cast<std::uint16_t>(R::lake_call_order);
  REQUIRE_THROWS(f->build(std::string(1, static_cast<char>(0xff)), e.s));
  CHECK_FALSE(e.s.present);
}

TEST_CASE("F13: a second run never entered leaves the first committed result exportable",
          "[ffi_lake][isolated_context]")
{
  environment e;
  auto f = e.frag();
  declare(*f, 1, e.one(31), e.s);
  f->build(plan(named({name(1)})), e.s);
  f->run(e.s);
  REQUIRE_THROWS(f->run());
  refusal(e.s, [&] { f->run(e.s); }, C::invalid, R::lake_call_order, P::execution);
  released<ArrowArrayStream> out;
  f->result_to_arrow(reinterpret_cast<std::uintptr_t>(&out.value), e.s);
  CHECK(take(out.value) == ids{31});
}

TEST_CASE("F15 F16: default-off declarations and bytes-only reserved reads never open a file",
          "[ffi_lake][isolated_context]")
{
  REQUIRE(ffi::sirius_lake_abi_version_v1() == 1);
  auto enabled = GENERATE(false, true);
  environment e(enabled);
  auto f  = e.frag();
  auto d  = e.one(41);
  auto& s = e.s;
  hook::set_context_lake_observer(*e.ctx, e.obs);
  struct cleanup {
    ffi::Context& ctx;
    ~cleanup() { hook::set_context_lake_observer(ctx, nullptr); }
  } restore{*e.ctx};
  REQUIRE(e.obs->factory_requests.load() == 0);
  if (!enabled) {
    auto off = [&](auto call) {
      refusal(s, call, C::unsupported, R::lake_disabled, P::construction);
    };
    off([&] { begin(*f, 1, s); });
    off([&] { col(*f, 1, s); });
    off([&] { file(*f, 1, d.location, d.size, s); });
    off([&] { (void)f->scan_add_delete_file(1, 0, "/not-opened", 1, false, 0, "", s); });
    off([&] { f->scan_end(1, s); });
    auto empty = ffi::make_object_store_set({});
    off([&] { f->bind_object_stores(empty, s); });
    CHECK(e.obs->factory_requests.load() == 0);
  }
  for (auto const& n : {name(1), std::string("sirius_lake_scan")}) {
    released<ArrowArrayStream> out;
    REQUIRE_THROWS(
      e.ctx->execute_substrait(plan(named({n})), reinterpret_cast<std::uintptr_t>(&out.value)));
    CHECK(e.obs->factory_requests.load() == 0);
  }
  released<ArrowArrayStream> out;
  e.ctx->execute_substrait(plan(local_read(d.location)),
                           reinterpret_cast<std::uintptr_t>(&out.value));
  CHECK(take(out.value) == ids{41});
  CHECK(e.obs->factory_requests.load() > 0);
}

TEST_CASE("F18: rejected wire inputs cannot grow buffers or build an accepted prefix",
          "[ffi_lake][isolated_context]")
{
  environment e;
  auto id       = std::uint64_t(std::numeric_limits<std::int64_t>::max());
  auto& s       = e.s;
  auto accepted = name(id);
  REQUIRE_FALSE(accepted.empty());
  refusal(
    s,
    [&] { (void)ffi::lake_scan_name(id + 1, s); },
    C::invalid,
    R::lake_invalid_field,
    P::construction);
  auto at = e.frag();
  begin(*at, id, s);
  CHECK_FALSE(s.present);
  auto over = e.frag();
  refusal(s, [&] { begin(*over, id + 1, s); }, C::invalid, R::lake_invalid_field, P::construction);
  for (int v = 0; v < 15; ++v) {
    CAPTURE(v);
    auto f = e.frag();
    if (v != 5 && v != 6) begin(*f, 1, s);
    std::vector<std::uint64_t> starts{0}, lens{1};
    std::vector<std::uint32_t> refs;
    if (v == 0) lens.clear();
    if (v == 2) {
      starts.clear();
      lens.clear();
    }
    if (v == 3) {
      starts.resize(lake::lake_limits::max_ranges_per_file + 1);
      lens.resize(starts.size(), 1);
    }
    if (v == 11) {
      col(*f, 1, s);
      refs = {9};
    }
    auto copied = hook::declared_bytes_copied(*f);
    auto act    = [&] {
      if (v == 5)
        f->scan_begin(1, 255, 1, "", "", s);
      else if (v == 6)
        f->scan_end(1, s);
      else if (v == 7)
        begin(*f, 1, s);
      else if (v == 8)
        f->build(plan(named({name(1)})), s);
      else if (v == 4 || v == 9 || v == 10 || v == 12)
        f->scan_add_column(1,
                           "a",
                           v == 4 ? 255 : wire(T::BIGINT),
                           true,
                           v == 9 || v == 10,
                           v == 10 ? -1 : 0,
                           v == 12 ? 255 : 0,
                           s);
      else if (v == 13)
        (void)f->scan_add_delete_file(1, 255, "/d", 10, false, 0, "", s);
      else {
        f->scan_add_file(1,
                         "/a",
                         10,
                         false,
                         0,
                         "",
                         v != 1,
                         starts,
                         lens,
                         false,
                         0,
                         "",
                         v == 14 ? 255 : (v == 11 ? wire(lake::visibility::listed) : 0),
                         refs,
                         s);
        if (v == 11) f->scan_end(1, s);
      }
    };
    auto why = v <= 2              ? R::lake_invalid_range
               : v == 3            ? R::lake_structural_limit
               : v == 9 || v == 10 ? R::lake_invalid_schema
               : v == 11           ? R::lake_invalid_reference
                                   : R::lake_invalid_field;
    refusal(s, act, C::invalid, why, P::construction);
    if (v == 3) CHECK(hook::declared_bytes_copied(*f) == copied);
    if (v <= 4) {
      refusal(s, [&] { f->scan_end(1, s); }, C::invalid, R::lake_invalid_field, P::construction);
    }
  }
}

TEST_CASE("F18: a range past EOF is refused before copying even under allocation pressure",
          "[ffi_lake][isolated_context]")
{
  environment e;
  auto inject = GENERATE(false, true);
  auto f      = e.frag();
  begin(*f, 1, e.s);
  auto copied = hook::declared_bytes_copied(*f);
  if (inject) hook::fail_declaring_allocation_after(*f, 0);
  std::array<std::uint64_t, 1> starts{2}, lengths{2};
  refusal(
    e.s,
    [&] {
      f->scan_add_file(1,
                       "/a",
                       3,
                       false,
                       0,
                       "",
                       true,
                       starts,
                       lengths,
                       false,
                       0,
                       "",
                       wire(lake::visibility::not_declared),
                       {},
                       e.s);
    },
    C::invalid,
    R::lake_invalid_range,
    P::construction);
  CHECK(hook::declared_bytes_copied(*f) == copied);
}

TEST_CASE("F19 F20: optional preparation is idle and LocalFiles ranges stay on their own input",
          "[ffi_lake][isolated_context]")
{
  environment e;
  auto d = e.one(-1);
  auto q = e.parquet("grouped", "SELECT range::BIGINT a FROM range(4096) ORDER BY a");
  auto f = e.frag();
  refusal(e.s, [&] { f->run(e.s); }, C::invalid, R::lake_call_order, P::execution);
  refusal(e.s, [&] { f->prepare(e.s); }, C::invalid, R::lake_call_order, P::preparation);
  std::uint64_t start = 0;
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    auto tail = c.Query(
      "SELECT CASE WHEN dictionary_page_offset>0 THEN "
      "least(dictionary_page_offset,data_page_offset) ELSE data_page_offset END FROM "
      "parquet_metadata(" +
      sql_literal(q) + ") WHERE row_group_id=1");
    REQUIRE_FALSE(tail->HasError());
    REQUIRE(tail->RowCount() == 1);
    start = tail->Collection().GetValue(0, 0).GetValue<std::uint64_t>();
  });
  declare(*f, 1, d, e.s);
  f->build(plan(both(named({name(1)}), local_read(q, start, 1))), e.s);
  for (int i = 0; i < 2; ++i) {
    try {
      f->prepare(e.s);
    } catch (std::exception const&) {
    }
  }
  CHECK(e.obs->open_attempts.load() == 0);
  CHECK(e.obs->decodes.load() == 0);
  auto got = drain(*f, e.s);
  std::sort(got.begin(), got.end());
  ids expected{-1};
  for (int i = 2048; i < 4096; ++i)
    expected.push_back(i);
  CHECK(got == expected);

  auto old = e.frag();
  old->build(plan(local_read(d.location)));
  old->run();
  released<ArrowArrayStream> out;
  old->result_to_arrow(reinterpret_cast<std::uintptr_t>(&out.value));
  CHECK(take(out.value) == ids{-1});

  auto remote             = e.frag();
  auto opens_before_refus = e.obs->open_attempts.load();
  declare(*remote, 1, d, e.s);
  std::int64_t id_before{};
  hook::with_connection(*e.ctx,
                        [&](duckdb::Connection& c) { id_before = lake::next_scan_id(*c.context); });
  e.s.present = true;
  e.s.reason  = wire(R::lake_call_order);
  REQUIRE_THROWS(
    remote->build(plan(both(named({name(1)}), local_read("s3://no-store/ordinary"))), e.s));
  CHECK_FALSE(e.s.present);
  CHECK(e.obs->open_attempts.load() == opens_before_refus);
  std::int64_t id_after{};
  hook::with_connection(*e.ctx,
                        [&](duckdb::Connection& c) { id_after = lake::next_scan_id(*c.context); });
  CHECK(id_after == id_before);

  auto d2 = e.one(-2);
  remote->build(plan(both(named({name(1)}), local_read(d2.location))), e.s);
  CHECK_FALSE(e.s.present);
  auto retry_got = drain(*remote, e.s);
  std::sort(retry_got.begin(), retry_got.end());
  CHECK(retry_got == ids{-2, -1});
}

substrait::Rel two_slots()
{
  auto r       = named({name(1)});
  auto* schema = r.mutable_read()->mutable_base_schema();
  schema->add_names("b");
  schema->mutable_struct_()->add_types()->mutable_i64();
  return r;
}

void select_b_where_a_is_11(substrait::ReadRel& read)
{
  auto* eq = read.mutable_filter()->mutable_scalar_function();
  eq->set_function_reference(1);
  eq->mutable_output_type()->mutable_bool_();
  auto* field = eq->add_arguments()->mutable_value()->mutable_selection();
  field->mutable_root_reference();
  field->mutable_direct_reference()->mutable_struct_field()->set_field(0);
  eq->add_arguments()->mutable_value()->mutable_literal()->set_i64(11);
  read.mutable_projection()->mutable_select()->add_struct_items()->set_field(1);
}

TEST_CASE("a named read preserves ordered slots through filtering and pruning",
          "[ffi_lake][isolated_context]")
{
  environment e;
  auto d =
    local(e.parquet("slots", "SELECT * FROM (VALUES (22::BIGINT,11::BIGINT),(44,33)) t(b,a)"));
  auto make = [&] {
    auto f = e.frag();
    begin(*f, 1, e.s);
    for (auto n : {"a", "b"})
      f->scan_add_column(1, n, wire(T::BIGINT), true, false, 0, 0, e.s);
    file(*f, 1, d.location, d.size, e.s);
    f->scan_end(1, e.s);
    return f;
  };
  auto f = make();
  for (int n = 0; n < 9; ++n) {
    CAPTURE(n);
    auto r       = two_slots();
    auto* read   = r.mutable_read();
    auto* schema = read->mutable_base_schema();
    auto* types  = schema->mutable_struct_()->mutable_types();
    if (n < 2) {
      schema->set_names(0, "b");
      schema->set_names(1, "a");
      if (n == 1) select_b_where_a_is_11(*read);
    } else if (n == 2) {
      schema->mutable_names()->RemoveLast();
      types->RemoveLast();
    } else if (n == 3) {
      schema->add_names("c");
      types->Add()->mutable_i64();
    } else if (n == 4) {
      types->Mutable(0)->mutable_i32();
    } else if (n == 5) {
      read->clear_base_schema();
    } else if (n == 6) {
      types->Mutable(0)->mutable_i64()->set_type_variation_reference(1);
    } else if (n == 7) {
      types->Mutable(0)->mutable_struct_()->add_types()->mutable_i64();
      schema->add_names("child");
    } else {
      schema->set_names(1, "wrong");
    }
    refusal(
      e.s,
      [&] { f->build(plan(r, {"a", "b"}, "equal:any_any"), e.s); },
      C::invalid,
      R::lake_occurrence,
      P::validation);
    CHECK(e.obs->open_attempts.load() == 0);
  }
  f->build(plan(two_slots(), {"a", "b"}), e.s);
  CHECK(drain(*f, e.s, 2) == ids{11, 22, 33, 44});
  for (bool filter : {false, true}) {
    auto one = make();
    auto r   = two_slots();
    if (filter)
      select_b_where_a_is_11(*r.mutable_read());
    else
      r.mutable_read()->mutable_projection()->mutable_select()->add_struct_items()->set_field(1);
    one->build(plan(r, {"a"}, "equal:any_any"), e.s);
    CHECK(drain(*one, e.s) == (filter ? ids{22} : ids{22, 44}));
  }

  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    auto req = request({d}, {column("a", T::BIGINT), column("b", T::BIGINT)});
    std::array ds{lake::declared_scan{8, req}};
    auto g = lake::declare_scans(*c.context, ds, {});
    c.BeginTransaction();
    auto logical = c.ExtractPlan("SELECT a, b FROM sirius_lake_scan(8::BIGINT)");
    sirius::planner::scan_contract_provenance pr;
    pr.finalize_generation = 1;
    sirius::planner::sirius_physical_plan_generator gen(*c.context, pr);
    auto physical = gen.create_plan(std::move(logical));
    REQUIRE(physical);
    auto const* scan_op = find_gpu_scan(*physical);
    REQUIRE(scan_op != nullptr);
    auto const* info = dynamic_cast<scan::parquet_ingestible_table_info const*>(
      &scan_op->get_ingestible().table_info());
    REQUIRE(info != nullptr);
    REQUIRE(scan_op->read_views());
    auto const& live_contract = scan_op->read_views()->entry(scan_op->contract_id()).contract;
    REQUIRE(live_contract.output_types.size() == 2);
    REQUIRE(live_contract.columns.column_ids.size() == 2);
    CHECK(live_contract.columns.column_ids[0] != live_contract.columns.column_ids[1]);
    CHECK(sirius::planner::matches_lake_reader(live_contract, *info));

    auto swapped_cols = live_contract;
    std::swap(swapped_cols.columns.column_ids[0], swapped_cols.columns.column_ids[1]);
    CHECK(swapped_cols.output_types == live_contract.output_types);
    CHECK_FALSE(sirius::planner::matches_lake_reader(swapped_cols, *info));

    auto swapped_proj = live_contract;
    if (swapped_proj.columns.projection_ids.empty()) {
      swapped_proj.columns.projection_ids = {duckdb::idx_t{0}, duckdb::idx_t{1}};
      CHECK(sirius::planner::matches_lake_reader(swapped_proj, *info));
    }
    REQUIRE(swapped_proj.columns.projection_ids.size() == 2);
    std::swap(swapped_proj.columns.projection_ids[0], swapped_proj.columns.projection_ids[1]);
    CHECK(swapped_proj.output_types == live_contract.output_types);
    CHECK_FALSE(sirius::planner::matches_lake_reader(swapped_proj, *info));
    c.Commit();
    lake::retire_scans(*c.context, g);
  });
}

TEST_CASE("a declared read's emit does not silently swap equal-typed values",
          "[ffi_lake][isolated_context]")
{
  environment e;
  auto f = e.frag();
  auto d = local(e.parquet("slots", "SELECT 11::BIGINT a,22::BIGINT b"));
  begin(*f, 1, e.s);
  for (auto n : {"a", "b"})
    f->scan_add_column(1, n, wire(T::BIGINT), true, false, 0, 0, e.s);
  file(*f, 1, d.location, d.size, e.s);
  f->scan_end(1, e.s);
  auto read = two_slots();
  SECTION("emit")
  {
    auto* emit = read.mutable_read()->mutable_common()->mutable_emit();
    emit->add_output_mapping(1);
    emit->add_output_mapping(0);
  }
  SECTION("read enhancement")
  {
    read.mutable_read()->mutable_advanced_extension()->mutable_enhancement()->set_type_url(
      "test/read");
  }
  SECTION("common enhancement")
  {
    read.mutable_read()
      ->mutable_common()
      ->mutable_advanced_extension()
      ->mutable_enhancement()
      ->set_type_url("test/common");
  }
  SECTION("named table enhancement")
  {
    read.mutable_read()
      ->mutable_named_table()
      ->mutable_advanced_extension()
      ->mutable_enhancement()
      ->set_type_url("test/table");
  }
  refusal(
    e.s,
    [&] { f->build(plan(read, {"a", "b"}), e.s); },
    C::invalid,
    R::lake_occurrence,
    P::validation);
  CHECK(e.obs->open_attempts.load() == 0);
}

TEST_CASE("count of a declared scan needs no host-visible row id", "[ffi_lake][isolated_context]")
{
  environment e;
  for (bool empty : {false, true}) {
    CAPTURE(empty);
    auto f = e.frag();
    declare(*f, 1, empty ? std::nullopt : std::optional{e.one(12)}, e.s);
    substrait::Rel ag;
    *ag.mutable_aggregate()->mutable_input() = named({name(1)});
    auto* m = ag.mutable_aggregate()->add_measures()->mutable_measure();
    m->set_function_reference(1);
    m->mutable_output_type()->mutable_i64();
    f->build(plan(ag, {"a"}, "count"), e.s);
    CHECK(drain(*f, e.s) == ids{empty ? 0 : 1});
  }
}

TEST_CASE("optional read hints leave declared rows unchanged", "[ffi_lake][isolated_context]")
{
  environment e;
  auto d = e.one(43);
  for (int owner : {0, 1, 2}) {
    CAPTURE(owner);
    auto f = e.frag();
    declare(*f, 1, d, e.s);
    auto rel   = named({name(1)});
    auto* read = rel.mutable_read();
    auto* ext  = owner == 0   ? read->mutable_advanced_extension()
                 : owner == 1 ? read->mutable_common()->mutable_advanced_extension()
                              : read->mutable_named_table()->mutable_advanced_extension();
    ext->add_optimization()->set_type_url("test/optional");
    f->build(plan(rel), e.s);
    CHECK(drain(*f, e.s) == ids{43});
  }
}

template <typename F>
void throws_lake(F&& action, R reason, P phase)
{
  try {
    action();
    FAIL("expected a lake outcome");
  } catch (lake::lake_scan_error const& ex) {
    CHECK(ex.reason() == reason);
    CHECK(ex.phase() == phase);
    CHECK(ex.cls() == lake::class_of(reason));
  }
}

TEST_CASE("relay admission preserves every batch and transfer reports a post-pull failure",
          "[ffi_lake][isolated_context]")
{
  environment e;
  auto source = e.frag(), receiver = e.frag();
  source->declare_output(17);
  declare(*source, 1, e.one(71), e.s);
  auto source_plan = plan(named({name(1)}));
  auto stream_plan = plan(named({*ffi::stream_view_name(17)}));
  receiver->declare_input_column(17, "a", "BIGINT");
  receiver->build(stream_plan, e.s);
  auto reject = [&](ffi::Fragment& to,
                    ffi::Fragment& from,
                    unsigned out    = 17,
                    unsigned in     = 17,
                    unsigned sender = 0) {
    refusal(
      e.s,
      [&] { to.relay_from(from, out, in, sender, e.s); },
      C::invalid,
      R::lake_call_order,
      P::execution);
  };
  reject(*receiver, *source);
  source->build(source_plan, e.s);
  reject(*receiver, *source);
  source->run(e.s);
  auto before = source->output_batch_count(17);
  REQUIRE(before == 1);
  reject(*receiver, *source, 99);
  reject(*receiver, *source, 17, 99);
  reject(*receiver, *source, 17, 17, 99);
  auto unbuilt = e.frag();
  reject(*unbuilt, *source);
  auto mismatch = e.frag();
  mismatch->declare_input_column(17, "a", "INTEGER");
  mismatch->build(stream_plan, e.s);
  reject(*mismatch, *source);
  auto wide = e.frag();
  wide->declare_input_column(17, "a", "BIGINT");
  wide->declare_input_column(17, "b", "BIGINT");
  wide->build(stream_plan, e.s);
  reject(*wide, *source);
  auto result = e.frag();
  declare(*result, 1, e.one(73), e.s);
  result->build(source_plan, e.s);
  result->run(e.s);
  reject(*receiver, *result);
  reject(*result, *source);
  CHECK(source->output_batch_count(17) == before);
  receiver->close_input(17, 0);
  REQUIRE_THROWS(receiver->relay_from(*source, 17, 17, 0, e.s));
  CHECK_FALSE(e.s.present);
  CHECK(source->output_batch_count(17) == 0);
}

TEST_CASE("failed run commit retires data but preserves the output schema",
          "[ffi_lake][isolated_context]")
{
  environment e;
  auto f = e.frag(), receiver = e.frag();
  f->declare_output(17);
  declare(*f, 1, e.one(71), e.s);
  f->build(plan(named({name(1)})), e.s);
  receiver->declare_input_column(17, "a", "BIGINT");
  receiver->build(plan(named({*ffi::stream_view_name(17)})), e.s);
  hook::fail_next_run_commit(*f);
  refusal(e.s, [&] { f->run(e.s); }, C::failed, R::lake_commit, P::execution);
  throws_lake([&] { (void)f->output_batch_count(17); }, R::lake_commit, P::execution);
  throws_lake([&] { (void)f->output_row_count(17); }, R::lake_commit, P::execution);
  CHECK(*f->output_types() == std::vector<std::string>{"BIGINT"});
  refusal(
    e.s,
    [&] { receiver->relay_from(*f, 17, 17, 0, e.s); },
    C::failed,
    R::lake_commit,
    P::execution);
  refusal(
    e.s,
    [&] { f->relay_from(*receiver, 17, 17, 0, e.s); },
    C::failed,
    R::lake_commit,
    P::execution);
}

TEST_CASE("invalid file fields and a full column list are refused before copying",
          "[ffi_lake][isolated_context]")
{
  environment e;
  for (bool fault : {false, true})
    for (int arm = 0; arm < 5; ++arm) {
      CAPTURE(fault, arm);
      auto f = e.frag();
      begin(*f, 1, e.s);
      if (arm == 4)
        for (std::size_t i = 0; i < lake::lake_limits::max_columns; ++i)
          col(*f, 1, e.s);
      auto before = hook::declared_bytes_copied(*f);
      if (fault) hook::fail_declaring_allocation_after(*f, 0);
      auto call = [&] {
        if (arm == 4) {
          col(*f, 1, e.s);
          return;
        }
        std::string_view loc = arm == 1 ? "" : arm == 2 ? std::string_view("/a\0b", 4) : "/a";
        f->scan_add_file(
          1, loc, arm == 0 ? 0 : 4, arm == 3, 0, "", false, {}, {}, false, 0, "", 0, {}, e.s);
      };
      refusal(e.s,
              call,
              C::invalid,
              arm == 4 ? R::lake_structural_limit : R::lake_invalid_field,
              P::construction);
      CHECK(hook::declared_bytes_copied(*f) == before);
    }
}

TEST_CASE("reserved components are refused wherever they appear in a qualified name",
          "[ffi_lake][isolated_context]")
{
  environment e;
  auto f = e.frag();
  for (auto parts : std::vector<std::vector<std::string>>{
         {name(1), "x"}, {"x", "SIRIUS_LAKE_SCAN", "y"}, {"x", name(1)}}) {
    auto bytes = plan(named(parts));
    released<ArrowArrayStream> out;
    refusal(e.s, [&] { f->build(bytes, e.s); }, C::invalid, R::lake_reserved_read, P::validation);
    throws_lake(
      [&] { e.ctx->execute_substrait(bytes, reinterpret_cast<std::uintptr_t>(&out.value)); },
      R::lake_reserved_read,
      P::validation);
  }
  auto d = e.one(41);
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    REQUIRE_FALSE(c.Query("CREATE VIEW sirius_lake_scanner AS SELECT * FROM read_parquet(" +
                          sql_literal(d.location) + ")")
                    ->HasError());
  });
  f->build(plan(named({"sirius_lake_scanner"})), e.s);
  CHECK(drain(*f, e.s) == ids{41});
}

TEST_CASE("the last connection id builds exactly once", "[ffi_lake][isolated_context]")
{
  environment e;
  auto d = e.one(41);
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    std::array ds{lake::declared_scan{std::numeric_limits<std::int64_t>::max() - 1, request({d})}};
    lake::retire_scans(*c.context, lake::declare_scans(*c.context, ds, {}));
  });
  auto f = e.frag();
  declare(*f, 1, d, e.s);
  auto bytes = plan(named({name(1)}));
  f->build(bytes, e.s);
  CHECK(drain(*f, e.s) == ids{41});
  auto g = e.frag();
  declare(*g, 1, d, e.s);
  refusal(e.s, [&] { g->build(bytes, e.s); }, C::invalid, R::lake_duplicate_scan, P::validation);
}

void install_retired_view(duckdb::Connection& c)
{
  std::array ds{lake::declared_scan{41, request({})}};
  auto gen = lake::declare_scans(*c.context, ds, {});
  REQUIRE_FALSE(
    c.Query("CREATE VIEW retired_scan AS SELECT * FROM sirius_lake_scan(41::BIGINT)")->HasError());
  lake::retire_scans(*c.context, gen);
}

TEST_CASE("a retired marker reports its bind refusal without replacing the installed observer",
          "[ffi_lake][isolated_context]")
{
  environment e;
  int notifications = 0;
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    install_retired_view(c);
    lake::on_bind_refusal(*c.context, [&](auto const& o) {
      if (o.reason == R::lake_scan_undeclared && o.phase == P::validation) ++notifications;
    });
  });
  auto bad = named({"retired_scan"});
  for (bool declares : {false, true}) {
    auto f    = e.frag();
    auto read = bad;
    if (declares) {
      declare(*f, 1, {}, e.s);
      read = both(named({name(1)}), bad);
    }
    auto prior = notifications;
    refusal(
      e.s, [&] { f->build(plan(read), e.s); }, C::invalid, R::lake_scan_undeclared, P::validation);
    CHECK(notifications > prior);
    REQUIRE_THROWS(f->build("\xff", e.s));
    CHECK_FALSE(e.s.present);
    if (declares) {
      f->build(plan(named({name(1)})), e.s);
      CHECK(drain(*f, e.s).empty());
    }
  }
  released<ArrowArrayStream> out;
  auto prior = notifications;
  throws_lake(
    [&] { e.ctx->execute_substrait(plan(bad), reinterpret_cast<std::uintptr_t>(&out.value)); },
    R::lake_scan_undeclared,
    P::validation);
  CHECK(notifications > prior);

  struct retire_probe_state {
    std::atomic<unsigned> retirements{0};
    std::atomic<std::int64_t> observed_id{-2};
    std::int64_t expected_id        = -1;
    unsigned after_install_count    = 99;
    unsigned after_replace_count    = 99;
    bool live_sole_owner_on_install = false;
    bool expired_after_replace      = false;
  };
  auto probe_state  = std::make_shared<retire_probe_state>();
  auto retire_check = std::async(std::launch::async, [&e, probe_state] {
    hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
      probe_state->expected_id = lake::next_scan_id(*c.context);
      auto* ctx_ptr            = c.context.get();
      struct reentrant_owner {
        duckdb::ClientContext* ctx;
        std::shared_ptr<retire_probe_state> state;
        reentrant_owner(duckdb::ClientContext* c_ptr,
                        std::shared_ptr<retire_probe_state> st) noexcept
          : ctx(c_ptr), state(std::move(st))
        {
        }
        reentrant_owner(reentrant_owner const&)            = delete;
        reentrant_owner& operator=(reentrant_owner const&) = delete;
        ~reentrant_owner() noexcept
        {
          try {
            state->observed_id.store(lake::next_scan_id(*ctx), std::memory_order_relaxed);
            state->retirements.fetch_add(1, std::memory_order_acq_rel);
          } catch (...) {
          }
        }
      };
      auto owner                          = std::make_shared<reentrant_owner>(ctx_ptr, probe_state);
      std::weak_ptr<reentrant_owner> weak = owner;
      lake::on_bind_refusal(
        *ctx_ptr, [captured = std::move(owner)](lake::outcome const&) { (void)captured; });
      probe_state->after_install_count = probe_state->retirements.load(std::memory_order_acquire);
      probe_state->live_sole_owner_on_install = !weak.expired() && weak.use_count() == 1;
      lake::on_bind_refusal(*ctx_ptr, {});
      probe_state->after_replace_count   = probe_state->retirements.load(std::memory_order_acquire);
      probe_state->expired_after_replace = weak.expired();
    });
  });
  REQUIRE(retire_check.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
  retire_check.get();
  CHECK(probe_state->after_install_count == 0);
  CHECK(probe_state->live_sole_owner_on_install);
  CHECK(probe_state->after_replace_count == 1);
  CHECK(probe_state->expired_after_replace);
  CHECK(probe_state->observed_id.load(std::memory_order_relaxed) == probe_state->expected_id);
}

// Observe the first rollback itself, before another user can enter the connection.
struct rollback_witness : duckdb::ClientContextState {
  std::int64_t id  = -1;
  bool rolled_back = false, missing = false;
  std::atomic<bool> released_from_rollback{false};
  peer::gate paused;
  void TransactionRollback(duckdb::MetaTransaction&, duckdb::ClientContext& c) override
  {
    if (std::exchange(rolled_back, true)) return;
    try {
      (void)lake::find_declared_scan(c, id);
    } catch (lake::lake_scan_error const& ex) {
      missing = ex.reason() == R::lake_scan_undeclared;
    }
    paused.arrive();
    released_from_rollback.store(true, std::memory_order_release);
  }
};

TEST_CASE("a failed build detaches its live generation before rollback releases the connection",
          "[ffi_lake][isolated_context]")
{
  environment e;
  auto f = e.frag();
  declare(*f, 1, {}, e.s);
  auto guard = duckdb::make_shared_ptr<rollback_witness>();
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    guard->id = lake::next_scan_id(*c.context);
    c.context->registered_state->Insert("ffi_rollback_witness", guard);
  });
  struct witness_registration_guard {
    ffi::Context& ctx;
    bool active = true;
    void clear()
    {
      if (!std::exchange(active, false)) return;
      hook::with_connection(ctx, [](duckdb::Connection& c) {
        c.context->registered_state->Remove("ffi_rollback_witness");
      });
    }
    ~witness_registration_guard() noexcept
    {
      try {
        clear();
      } catch (...) {
      }
    }
  } remove_witness{*e.ctx};

  hook::substitute_lake_source_once(*f, 1);
  auto bytes = plan(named({name(1)}));
  std::atomic<bool> saw_released{false};
  bool failed_ok = false, next_missing = false;
  {
    std::promise<void> attempting;
    auto attempting_ready = attempting.get_future();
    std::future<bool> failed;
    std::future<bool> next;
    peer::release_guard cleanup{guard->paused};
    failed = std::async(std::launch::async, [&] {
      try {
        f->build(bytes, e.s);
        return false;
      } catch (lake::lake_scan_error const& ex) {
        return ex.reason() == R::lake_occurrence;
      }
    });
    REQUIRE(guard->paused.wait());
    next = std::async(std::launch::async, [&] {
      attempting.set_value();
      bool missing = false;
      hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
        saw_released.store(guard->released_from_rollback.load(std::memory_order_acquire),
                           std::memory_order_release);
        try {
          (void)lake::find_declared_scan(*c.context, guard->id);
        } catch (lake::lake_scan_error const& ex) {
          missing = ex.reason() == R::lake_scan_undeclared;
        }
      });
      return missing;
    });
    REQUIRE(attempting_ready.wait_for(std::chrono::seconds(5)) == std::future_status::ready);
    guard->paused.release();
    REQUIRE(failed.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    REQUIRE(next.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    failed_ok    = failed.get();
    next_missing = next.get();
  }
  CHECK(failed_ok);
  CHECK(next_missing);
  CHECK(guard->missing);
  CHECK(saw_released.load(std::memory_order_acquire));
  remove_witness.clear();
  f->build(bytes, e.s);
  CHECK(drain(*f, e.s).empty());
}

TEST_CASE("the FFI reason inventory needs no first-use allocation",
          "[.][lake_allocation_witness][ffi_catalog_first]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  fault arm(fault::every_allocation_scope, 1);
  auto rows     = ffi::lake_reason_catalog();
  auto attempts = arm.stop();
  CHECK(attempts == 0);
  CHECK_FALSE(arm.fired());
  CHECK(rows.size() == 54);
  CHECK(ffi::lake_reason_catalog().size() == 54);
}

TEST_CASE("a failed scan remains unbuildable when recording its failure also fails",
          "[.][lake_allocation_witness][isolated_context]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  REQUIRE(fault::supports_minimum());
  REQUIRE(fault::counts_bytes());
  environment e;
  auto f = e.frag();
  declare(*f, 1, e.one(41), e.s);
  bool caught = false;
  fault arm(fault::two_consecutive_allocations_scope, 1);
  try {
    begin(*f, 2, e.s);
  } catch (lake::lake_scan_error const&) {
    caught = true;
  }
  auto attempts = arm.stop();
  REQUIRE(caught);
  REQUIRE(arm.fired());
  REQUIRE(attempts == 2);
  CHECK(e.s.present);
  CHECK(e.s.cls == wire(C::failed));
  CHECK(e.s.reason == wire(R::lake_allocation));
  CHECK(e.s.phase == wire(P::construction));
  refusal(e.s, [&] { begin(*f, 3, e.s); }, C::invalid, R::lake_invalid_field, P::construction);
  refusal(
    e.s,
    [&] { f->build(plan(named({name(1)})), e.s); },
    C::invalid,
    R::lake_invalid_field,
    P::construction);
  auto stores = ffi::make_object_store_set({});
  refusal(
    e.s,
    [&] { f->bind_object_stores(stores, e.s); },
    C::invalid,
    R::lake_invalid_field,
    P::construction);

  auto raw_alloc = [](std::size_t n) -> bool {
    try {
      void* p = ::operator new(n);
      ::operator delete(p);
      return true;
    } catch (std::bad_alloc const&) {
      return false;
    }
  };

  bool hit1 = false, small_ok = false, hit2 = false, after_small_ok = false, after_large_ok = false;
  std::size_t floor_attempts = 0, floor_largest = 0, floor_bytes = 0;
  bool floor_fired = false;
  {
    fault two_floor(fault::two_consecutive_allocations_scope, 1);
    two_floor.at_least(512);
    hit1           = !raw_alloc(768);
    small_ok       = raw_alloc(64);
    hit2           = !raw_alloc(1024);
    after_small_ok = raw_alloc(64);
    after_large_ok = raw_alloc(1024);
    floor_attempts = two_floor.stop();
    floor_fired    = two_floor.fired();
    floor_largest  = two_floor.largest();
    floor_bytes    = two_floor.bytes();
  }
  CHECK(hit1);
  CHECK(small_ok);
  CHECK(hit2);
  CHECK(after_small_ok);
  CHECK(after_large_ok);
  CHECK(floor_fired);
  CHECK(floor_attempts == 2);
  CHECK(floor_largest == 1024);
  CHECK(floor_bytes == 0);

  bool pass1 = false, rearm_small_threw = false, early_fired = false, rearm_fired = false;
  std::size_t early_attempts = 0, early_bytes = 0, rearm_attempts = 0, rearm_bytes = 0;
  {
    fault early(fault::two_consecutive_allocations_scope, 2);
    early.at_least(512);
    pass1          = raw_alloc(600);
    early_attempts = early.stop();
    early_fired    = early.fired();
    early_bytes    = early.bytes();
  }
  {
    fault rearmed(fault::every_allocation_scope, 1);
    rearm_small_threw = !raw_alloc(32);
    rearm_attempts    = rearmed.stop();
    rearm_fired       = rearmed.fired();
    rearm_bytes       = rearmed.bytes();
  }
  CHECK(pass1);
  CHECK_FALSE(early_fired);
  CHECK(early_attempts == 1);
  CHECK(early_bytes == 600);
  CHECK(rearm_small_threw);
  CHECK(rearm_fired);
  CHECK(rearm_attempts == 1);
  CHECK(rearm_bytes == 0);
}

TEST_CASE("a queued duplicate run cannot retire a committed result", "[ffi_lake][isolated_context]")
{
  bool typed     = GENERATE(false, true);
  bool streaming = GENERATE(false, true);
  CAPTURE(typed, streaming);
  environment e;
  auto two_rows =
    local(e.parquet("dup_rows", "SELECT * FROM (VALUES (11::BIGINT),(29::BIGINT)) t(a)"));
  auto f        = e.frag();
  auto receiver = e.frag();
  if (streaming) {
    f->declare_output(17);
    receiver->declare_input_column(17, "a", "BIGINT");
    receiver->build(plan(named({*ffi::stream_view_name(17)})), e.s);
  }
  declare(*f, 1, two_rows, e.s);
  f->build(plan(named({name(1)})), e.s);
  if (streaming) {
    CHECK(f->output_batch_count(17) == 0);
    CHECK(f->output_row_count(17) == 0);
  }
  peer::gate waiting;
  std::atomic<bool> first{true};
  hook::set_transaction_entry_hook([&] {
    if (first.exchange(false)) waiting.arrive();
  });
  struct clear_hook {
    ~clear_hook() { hook::set_transaction_entry_hook({}); }
  } cleanup;
  status queued_status{};
  auto queued    = std::async(std::launch::async, [&] {
    try {
      if (typed)
        f->run(queued_status);
      else
        f->run();
    } catch (sirius::invalid_input_exception const&) {
      return !typed;
    } catch (lake::lake_scan_error const&) {
      return typed;
    }
    return false;
  });
  bool queued_ok = false;
  {
    peer::release_guard release{waiting};
    REQUIRE(waiting.wait());
    f->run(e.s);
    waiting.release();
    REQUIRE(queued.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    queued_ok = queued.get();
  }
  REQUIRE(queued_ok);
  if (typed) {
    REQUIRE(queued_status.present);
    CHECK(queued_status.cls == wire(C::invalid));
    CHECK(queued_status.reason == wire(R::lake_call_order));
    CHECK(queued_status.phase == wire(P::execution));
  }
  if (streaming) {
    CHECK(f->output_batch_count(17) == 1);
    CHECK(f->output_row_count(17) == 2);
    REQUIRE(receiver->relay_from(*f, 17, 17, 0, e.s) == 1);
    auto got = drain(*receiver, e.s);
    std::sort(got.begin(), got.end());
    CHECK(got == ids{11, 29});
  } else {
    released<ArrowArrayStream> out;
    f->result_to_arrow(reinterpret_cast<std::uintptr_t>(&out.value), e.s);
    auto got = take(out.value);
    std::sort(got.begin(), got.end());
    CHECK(got == ids{11, 29});
  }
}

struct commit_reader : duckdb::ClientContextState {
  std::function<void()> observe;
  peer::gate pause;
  void TransactionRollback(duckdb::MetaTransaction&, duckdb::ClientContext&) override
  {
    if (auto read = std::exchange(observe, nullptr)) {
      read();
      pause.arrive();
    }
  }
};

TEST_CASE("readers cannot obtain a result or relay parked rows before commit",
          "[ffi_lake][isolated_context]")
{
  bool streaming = GENERATE(false, true);
  environment e;
  auto two_rows =
    local(e.parquet("parked_rows", "SELECT * FROM (VALUES (83::BIGINT),(89::BIGINT)) t(a)"));
  auto f = e.frag(), receiver = e.frag();
  if (streaming) f->declare_output(17);
  declare(*f, 1, two_rows, e.s);
  f->build(plan(named({name(1)})), e.s);
  receiver->declare_input_column(17, "a", "BIGINT");
  receiver->build(plan(named({*ffi::stream_view_name(17)})), e.s);
  if (streaming) {
    CHECK_THROWS_AS(f->output_batch_count(99), sirius::invalid_input_exception);
    CHECK_THROWS_AS(f->output_row_count(99), sirius::invalid_input_exception);
  }
  // Take measurements without Catch assertions: the rollback callback runs on the worker.
  struct observation {
    status refused{};
    bool threw = false, has_stream = false;
    std::uint64_t batches = 0, rows = 0;
  };
  auto inspect = [&] {
    observation o;
    released<ArrowArrayStream> out;
    try {
      if (streaming)
        receiver->relay_from(*f, 17, 17, 0, o.refused);
      else
        f->result_to_arrow(reinterpret_cast<std::uintptr_t>(&out.value), o.refused);
    } catch (lake::lake_scan_error const&) {
      o.threw = true;
    }
    o.has_stream = out.value.release != nullptr;
    if (streaming) {
      o.batches = f->output_batch_count(17);
      o.rows    = f->output_row_count(17);
    }
    return o;
  };
  auto check = [](observation const& o) {
    CHECK(o.threw);
    REQUIRE(o.refused.present);
    CHECK(o.refused.cls == wire(C::invalid));
    CHECK(o.refused.reason == wire(R::lake_call_order));
    CHECK(o.refused.phase == wire(P::execution));
    CHECK_FALSE(o.has_stream);
    CHECK(o.batches == 0);
    CHECK(o.rows == 0);
  };
  check(inspect());
  auto witness = duckdb::make_shared_ptr<commit_reader>();
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    c.context->registered_state->Insert("ffi_commit_reader", witness);
  });
  observation callback, concurrent;
  witness->observe = [&] { callback = inspect(); };
  hook::fail_next_run_commit(*f);
  auto failed    = std::async(std::launch::async, [&] {
    try {
      f->run(e.s);
    } catch (lake::lake_scan_error const& ex) {
      return ex.reason() == R::lake_commit;
    }
    return false;
  });
  bool failed_ok = false;
  {
    peer::release_guard release{witness->pause};
    REQUIRE(witness->pause.wait());
    concurrent = inspect();
    witness->pause.release();
    REQUIRE(failed.wait_for(std::chrono::seconds(10)) == std::future_status::ready);
    failed_ok = failed.get();
  }
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    c.context->registered_state->Remove("ffi_commit_reader");
  });
  REQUIRE(failed_ok);
  check(callback);
  check(concurrent);
  if (streaming) {
    refusal(
      e.s,
      [&] { receiver->relay_from(*f, 17, 17, 0, e.s); },
      C::failed,
      R::lake_commit,
      P::execution);
    throws_lake([&] { (void)f->output_batch_count(17); }, R::lake_commit, P::execution);
    throws_lake([&] { (void)f->output_row_count(17); }, R::lake_commit, P::execution);
    // Both failed relays left the receiver empty.
    receiver->close_input(17, 0);
    CHECK(drain(*receiver, e.s).empty());

    auto committed = e.frag();
    committed->declare_output(17);
    declare(*committed, 1, two_rows, e.s);
    committed->build(plan(named({name(1)})), e.s);
    CHECK(committed->output_batch_count(17) == 0);
    CHECK(committed->output_row_count(17) == 0);
    committed->run(e.s);
    CHECK(committed->output_batch_count(17) == 1);
    CHECK(committed->output_row_count(17) == 2);
  } else {
    released<ArrowArrayStream> out;
    refusal(
      e.s,
      [&] { f->result_to_arrow(reinterpret_cast<std::uintptr_t>(&out.value), e.s); },
      C::failed,
      R::lake_commit,
      P::execution);
    CHECK_FALSE(out.value.release);
  }
}

struct handled_bind : duckdb::ClientContextState {
  bool handled = false;
  void QueryBegin(duckdb::ClientContext& c) override
  {
    if (handled) return;
    try {
      (void)lake::bind_declared_scan(c, std::nullopt);
    } catch (lake::lake_scan_error const& ex) {
      handled = ex.reason() == R::lake_scan_undeclared && ex.phase() == P::validation;
    }
  }
};

TEST_CASE("a handled bind refusal is not the cause of a later missing table",
          "[ffi_lake][isolated_context]")
{
  environment e;
  auto f = e.frag();
  declare(*f, 1, {}, e.s);
  auto participant = duckdb::make_shared_ptr<handled_bind>();
  int notified     = 0;
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    lake::on_bind_refusal(*c.context, [&](lake::outcome const& o) {
      if (o.reason == R::lake_scan_undeclared && o.phase == P::validation) ++notified;
    });
    c.context->registered_state->Insert("ffi_handled_bind", participant);
  });
  REQUIRE_THROWS(f->build(plan(both(named({name(1)}), named({"missing_relation"}))), e.s));
  CHECK(participant->handled);
  CHECK(notified == 1);
  CHECK_FALSE(e.s.present);
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    lake::on_bind_refusal(*c.context, {});
    c.context->registered_state->Remove("ffi_handled_bind");
  });
}

TEST_CASE("a capture keeps host statement failures inside the query API",
          "[ffi_lake][isolated_context]")
{
  environment e;
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    install_retired_view(c);
    c.BeginTransaction();
    {
      lake::bind_refusal_capture cap(*c.context);
      auto r = c.Query("SELECT * FROM retired_scan");
      REQUIRE(r->HasError());
    }
    c.Rollback();
    CHECK_FALSE(c.Query("SELECT 1")->HasError());
    {
      lake::bind_refusal_capture cap(*c.context);
      throws_lake([&] { (void)lake::bind_declared_scan(*c.context, 41); },
                  R::lake_scan_undeclared,
                  P::validation);
    }
  });
}

TEST_CASE("a statement participant sees an ordinary refusal even before statement notification",
          "[ffi_lake][isolated_context]")
{
  environment e;
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    c.BeginTransaction();
    auto participant = duckdb::make_shared_ptr<handled_bind>();
    c.context->registered_state->Insert("ffi_query_begin_probe", participant);
    {
      lake::bind_refusal_capture cap(*c.context);
      // Catch a leaked signal at this test's boundary, not at DuckDB's outer caller.
      try {
        auto result = c.Query("SELECT 1");
        CHECK_FALSE(result->HasError());
      } catch (lake::bind_refusal_signal const& signal) {
        CAPTURE(wire(signal.reason), wire(signal.phase));
        FAIL_CHECK("a bind refusal escaped a running host query");
      }
      CHECK(participant->handled);
    }
    c.context->registered_state->Remove("ffi_query_begin_probe");
    c.Rollback();
    CHECK_FALSE(c.Query("SELECT 1")->HasError());
  });
}

TEST_CASE("binding a retired view outside a statement signals the transaction owner",
          "[ffi_lake][isolated_context]")
{
  environment e;
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    install_retired_view(c);
    c.BeginTransaction();
    bool signaled = false;
    {
      lake::bind_refusal_capture cap(*c.context);
      try {
        (void)c.View("retired_scan");
      } catch (lake::bind_refusal_signal const& ex) {
        signaled = true;
        CHECK(ex.reason == R::lake_scan_undeclared);
        CHECK(ex.phase == P::validation);
      }
    }
    REQUIRE(signaled);
    c.Rollback();
    CHECK_FALSE(c.Query("SELECT 1")->HasError());
  });
}

TEST_CASE("generated lake and stream views ignore same-named search path macros",
          "[ffi_lake][isolated_context]")
{
  int notices = 0, retired = 0;
  environment e;
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    std::array ds{lake::declared_scan{41, request({})}};
    auto gen = lake::declare_scans(*c.context, ds, {});
    REQUIRE_FALSE(c.Query("CREATE SCHEMA view_fixture")->HasError());
    for (std::string fn : {"sirius_lake_scan", "sirius_stream_source"}) {
      REQUIRE_FALSE(c.Query("CREATE MACRO view_fixture." + fn +
                            "(i) AS TABLE SELECT * FROM system.main.sirius_lake_scan(41::BIGINT)")
                      ->HasError());
    }
    lake::retire_scans(*c.context, gen);
    REQUIRE_FALSE(c.Query("SET search_path='view_fixture,main'")->HasError());
    lake::on_bind_refusal(*c.context, [&](lake::outcome const& o) {
      ++notices;
      if (o.cls == C::invalid && o.reason == R::lake_scan_undeclared && o.phase == P::validation)
        ++retired;
    });
    for (std::string fn : {"sirius_lake_scan", "sirius_stream_source"}) {
      auto before = retired;
      REQUIRE(c.Query("SELECT * FROM " + fn + "(0)")->HasError());
      REQUIRE(retired > before);
    }
  });
  auto before = notices;
  auto source = e.frag(), receiver = e.frag();
  declare(*source, 1, e.one(61), e.s);
  source->declare_output(17);
  source->build(plan(named({name(1)})), e.s);
  receiver->declare_input_column(17, "a", "BIGINT");
  receiver->build(plan(named({*ffi::stream_view_name(17)})), e.s);
  source->run(e.s);
  REQUIRE(receiver->relay_from(*source, 17, 17, 0, e.s) == 1);
  CHECK(drain(*receiver, e.s) == ids{61});
  CHECK(notices == before);
  hook::with_connection(*e.ctx,
                        [&](duckdb::Connection& c) { lake::on_bind_refusal(*c.context, {}); });
}

enum class bind_result { none, ordinary, signal, unexpected };

bind_result refused_in(duckdb::ClientContext& c)
{
  try {
    (void)lake::bind_declared_scan(c, std::nullopt);
  } catch (lake::lake_scan_error const& e) {
    if (e.cls() == C::invalid && e.reason() == R::lake_scan_undeclared &&
        e.phase() == P::validation)
      return bind_result::ordinary;
  } catch (lake::bind_refusal_signal const& e) {
    if (e.reason == R::lake_scan_undeclared && e.phase == P::validation) return bind_result::signal;
  }
  return bind_result::unexpected;
}

enum class capture_at { outside, begin };
struct callback_capture : duckdb::ClientContextState {
  explicit callback_capture(capture_at at) : at(at) {}
  capture_at at;
  std::optional<lake::bind_refusal_capture> held;
  bind_result first = bind_result::none, last = bind_result::none;

  void QueryBegin(duckdb::ClientContext& c) override
  {
    if (at == capture_at::begin) held.emplace(c);
    first = refused_in(c);
  }
  void QueryEnd(duckdb::ClientContext& c) override { last = refused_in(c); }
};

TEST_CASE("a capture stays quiet through query callbacks and after the query",
          "[ffi_lake][isolated_context]")
{
  auto at = GENERATE(capture_at::outside, capture_at::begin);
  CAPTURE(static_cast<int>(at));
  environment e;
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    install_retired_view(c);
    c.BeginTransaction();
    auto participant = duckdb::make_shared_ptr<callback_capture>(at);
    if (at == capture_at::outside) participant->held.emplace(*c.context);
    c.context->registered_state->Insert("ffi_callback_capture", participant);
    auto result = c.Query("SELECT 1");
    c.context->registered_state->Remove("ffi_callback_capture");
    REQUIRE_FALSE(result->HasError());
    REQUIRE(participant->held.has_value());
    CHECK(participant->first == bind_result::ordinary);
    CHECK(participant->last == bind_result::ordinary);
    bool host_error = false;
    try {
      (void)c.View("retired_scan");
    } catch (duckdb::Exception const&) {
      host_error = true;
    } catch (lake::bind_refusal_signal const&) {
    }
    CHECK(host_error);
    participant->held.reset();
    {
      lake::bind_refusal_capture fresh(*c.context);
      CHECK(refused_in(*c.context) == bind_result::signal);
    }
    c.Rollback();
    REQUIRE_FALSE(c.Query("SELECT 1")->HasError());
  });
}

TEST_CASE("a notifier can quiet the refusal it receives before the bind returns",
          "[ffi_lake][isolated_context]")
{
  environment e;
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    c.BeginTransaction();
    for (bool run_query : {false, true}) {
      CAPTURE(run_query);
      lake::bind_refusal_capture capture(*c.context);
      int calls    = 0;
      bool correct = true, completed = false;
      lake::on_bind_refusal(*c.context, [&](lake::outcome const& o) {
        ++calls;
        correct &=
          o.cls == C::invalid && o.reason == R::lake_scan_undeclared && o.phase == P::validation;
        if (run_query && calls == 1) completed = !c.Query("SELECT 1")->HasError();
      });
      auto first = refused_in(*c.context);
      auto next  = refused_in(*c.context);
      lake::on_bind_refusal(*c.context, {});
      CHECK(correct);
      CHECK(calls == 2);
      CHECK(completed == run_query);
      auto expected = run_query ? bind_result::ordinary : bind_result::signal;
      CHECK(first == expected);
      CHECK(next == expected);
    }
    // Ending the capture without running a query changes its token, not its query count.
    std::optional<lake::bind_refusal_capture> ended(std::in_place, *c.context);
    lake::on_bind_refusal(*c.context, [&](lake::outcome const&) { ended.reset(); });
    auto result = refused_in(*c.context);
    lake::on_bind_refusal(*c.context, {});
    CHECK_FALSE(ended.has_value());
    CHECK(result == bind_result::ordinary);
    c.Rollback();
  });
}

struct participant_view_bind : duckdb::ClientContextState {
  std::string statement;
  void StatementBegin(duckdb::ClientContext& c) override
  {
    if (!statement.empty()) return;
    statement = c.GetCurrentQuery();
    duckdb::Parser parser(c);
    parser.ParseQuery("SELECT * FROM retired_scan");
    duckdb::Planner planner(c);
    planner.CreatePlan(std::move(parser.statements[0]));
  }
};

TEST_CASE("a participant's failed view bind leaves the fragment retryable without a lake status",
          "[ffi_lake][isolated_context]")
{
  int notices = 0;
  environment e;
  auto f = e.frag();
  declare(*f, 1, e.one(67), e.s);
  auto bytes = plan(named({name(1)}));
  auto p     = duckdb::make_shared_ptr<participant_view_bind>();
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    install_retired_view(c);
    lake::on_bind_refusal(*c.context, [&](lake::outcome const& o) {
      if (o.cls == C::invalid && o.reason == R::lake_scan_undeclared && o.phase == P::validation)
        ++notices;
    });
    c.context->registered_state->Insert("ffi_participant_view_bind", p);
  });
  e.s = {true, 1, 1, 1};
  CHECK_THROWS_AS(f->build(bytes, e.s), duckdb::Exception);
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    c.context->registered_state->Remove("ffi_participant_view_bind");
    lake::on_bind_refusal(*c.context, {});
  });
  CHECK(p->statement.starts_with("CREATE VIEW main." + name(1) + " AS "));
  CHECK(notices == 1);
  CHECK_FALSE(e.s.present);
  CHECK(e.s.cls == 0);
  CHECK(e.s.reason == 0);
  CHECK(e.s.phase == 0);
  f->build(bytes, e.s);
  CHECK(drain(*f, e.s) == ids{67});
}

TEST_CASE("inspecting an unrelated exception reads no diagnostic and allocates nothing",
          "[.][lake_allocation_witness][isolated_context]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  environment e;
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    lake::bind_refusal_capture cap(*c.context);
    std::runtime_error malformed("{source diagnostics: not JSON}");
    lake::lake_scan_error other(R::lake_scan_undeclared, P::validation, "same triple, unrelated");
    for (auto* ex : std::array<std::exception const*, 2>{&malformed, &other}) {
      static_assert(noexcept(cap.refusal_of(*ex)));
      fault arm(fault::every_allocation_scope, 1);
      auto match = cap.refusal_of(*ex);
      auto calls = arm.stop();
      CHECK_FALSE(match);
      CHECK(calls == 0);
      CHECK_FALSE(arm.fired());
    }
  });
}

TEST_CASE("a propagated marker refusal keeps its outcome through each diagnostic allocation",
          "[.][lake_allocation_witness][isolated_context]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  for (bool fragment : {true, false}) {
    auto bad             = named({"retired_scan"});
    auto bytes           = plan(fragment ? both(named({name(1)}), bad) : bad);
    std::size_t baseline = 0;
    for (std::size_t ordinal = 0; ordinal <= baseline + 1; ++ordinal) {
      CAPTURE(fragment, ordinal);
      environment e;
      auto f = e.frag();
      if (fragment) declare(*f, 1, {}, e.s);
      std::optional<fault> arm;
      bool notified = false;
      hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
        install_retired_view(c);
        lake::on_bind_refusal(*c.context, [&](lake::outcome const& o) {
          notified =
            o.cls == C::invalid && o.reason == R::lake_scan_undeclared && o.phase == P::validation;
          if (!arm) arm.emplace(fault::every_allocation_scope, ordinal);
        });
      });
      released<ArrowArrayStream> out;
      bool original = false;
      try {
        if (fragment)
          f->build(bytes, e.s);
        else
          e.ctx->execute_substrait(bytes, reinterpret_cast<std::uintptr_t>(&out.value));
      } catch (lake::lake_scan_error const& ex) {
        original = ex.cls() == C::invalid && ex.reason() == R::lake_scan_undeclared &&
                   ex.phase() == P::validation;
      } catch (...) {
      }
      auto calls = arm ? arm->stop() : 0;
      auto fired = arm && arm->fired();
      hook::with_connection(*e.ctx,
                            [&](duckdb::Connection& c) { lake::on_bind_refusal(*c.context, {}); });
      CAPTURE(calls, fired);
      REQUIRE(notified);
      REQUIRE(original);
      if (fragment) {
        REQUIRE(e.s.present);
        CHECK(e.s.cls == wire(C::invalid));
        CHECK(e.s.reason == wire(R::lake_scan_undeclared));
        CHECK(e.s.phase == wire(P::validation));
      }
      CHECK_FALSE(out.value.release);
      if (ordinal == 0) baseline = calls;
      REQUIRE(fired == (ordinal > 0 && ordinal <= baseline));
    }
  }
}

TEST_CASE("detaching an owned generation allocates nothing and keeps its declarations alive",
          "[.][lake_allocation_witness][isolated_context]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  environment e;
  std::weak_ptr<lake::bound_declaration const> a, b;
  {
    lake::scan_generation gen;
    hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
      std::array ds{lake::declared_scan{31, request({})}, lake::declared_scan{32, request({})}};
      gen = lake::declare_scan_generation(*c.context, ds, {});
      a   = lake::bind_declared_scan(*c.context, 31);
      b   = lake::bind_declared_scan(*c.context, 32);
      fault arm(fault::every_allocation_scope, 1);
      gen.detach();
      gen.detach();
      auto calls = arm.stop();
      CHECK(calls == 0);
      CHECK_FALSE(arm.fired());
      for (auto id : {31, 32})
        throws_lake([&] { (void)lake::find_declared_scan(*c.context, id); },
                    R::lake_scan_undeclared,
                    P::validation);
    });
    CHECK_FALSE(a.expired());
    CHECK_FALSE(b.expired());
  }
  CHECK(a.expired());
  CHECK(b.expired());
}

TEST_CASE("restoring a nested capture does not allocate or retain the inner token",
          "[.][lake_allocation_witness][isolated_context]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  environment e;
  hook::with_connection(*e.ctx, [&](duckdb::Connection& c) {
    lake::bind_refusal_capture outer(*c.context);
    auto inner  = std::make_unique<lake::bind_refusal_capture>(*c.context);
    auto marker = [&] {
      try {
        (void)lake::bind_declared_scan(*c.context, std::nullopt);
      } catch (...) {
        return std::current_exception();
      }
      return std::exception_ptr{};
    };
    auto earlier = marker();
    REQUIRE(earlier);
    try {
      std::rethrow_exception(earlier);
    } catch (std::exception const& ex) {
      REQUIRE(inner->refusal_of(ex));
      CHECK_FALSE(outer.refusal_of(ex));
    }
    fault arm(fault::every_allocation_scope, 1);
    inner.reset();
    auto calls = arm.stop();
    CHECK(calls == 0);
    CHECK_FALSE(arm.fired());
    auto later = marker();
    REQUIRE(later);
    try {
      std::rethrow_exception(later);
    } catch (std::exception const& ex) {
      auto seen = outer.refusal_of(ex);
      REQUIRE(seen);
      CHECK(seen->reason == R::lake_scan_undeclared);
      CHECK(seen->phase == P::validation);
    }
  });
}
}  // namespace
