// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/lake/lake_store_route.hpp"

// Test fixtures.
#include "log/duckdb_sink.hpp"
#include "log/logging.hpp"
#include "object_store_scope/settings.hpp"
#include "sirius_context.hpp"
#include "utils/host_allocation_fault.hpp"
#include "utils/lake_marker_fixture.hpp"
#include "utils/lake_peer_process.hpp"
#include "utils/s3_backend.hpp"
#include "utils/s3_test_env.hpp"

#include <cucascade/io/io_errors.hpp>

#include <future>
#include <stop_token>

namespace {
using namespace sirius::test::lake_marker;
namespace peer = sirius::test::lake_peer;
namespace sc   = sirius::object_store_scope;
using sirius::test::sql_literal;
constexpr char uri[] = "s3://lake-peer/object";
using late           = sirius::transparent::late_failure_cause;

struct phase_hook_guard {
  scan::physical_check_counters& c;
  decltype(c.parquet_phase_for_testing) previous = std::move(c.parquet_phase_for_testing);
  ~phase_hook_guard() { c.parquet_phase_for_testing = std::move(previous); }
};

struct route_fixture : fixture {
  auto store(std::string endpoint, std::string prefix = "s3://lake-peer/")
  {
    sc::settings s;
    s.endpoint     = std::move(endpoint);
    s.region       = "us-east-2";
    s.access_key   = "peer-test-key";
    s.secret_key   = "peer-test-secret";
    s.uri_prefix   = std::move(prefix);
    s.transport    = sc::transport_http;
    s.signing_mode = sc::signing_header;
    return s;
  }
  void bind(std::int64_t id,
            std::vector<lake::data_file> files,
            sc::settings s,
            std::stop_token stop = {})
  {
    std::array entries{s};
    lake::declare_options opts;
    opts.observer = obs;
    opts.stop     = stop;
    opts.stores   = lake::make_store_set(entries);
    std::array batch{lake::declared_scan{id, request(std::move(files))}};
    gens.push_back(lake::declare_scans(*con->context, batch, {}, opts));
  }
  auto start(std::int64_t id)
  {
    return std::async(std::launch::async,
                      [this, id] { return con->Query("SELECT * FROM " + marker(id)); });
  }
  static auto tag(std::string v)
  {
    return lake::object_version{lake::version_kind::strong_etag, std::move(v)};
  }
  void failed(duckdb::QueryResult& result, C cls, R reason, P phase)
  {
    REQUIRE(result.HasError());
    auto all = seen->snapshot();
    REQUIRE_FALSE(all.empty());
    CHECK(all.back() == std::make_tuple(cls, reason, phase));
  }
  void check_private_text(duckdb::QueryResult& result,
                          std::initializer_list<std::string_view> literals)
  {
    REQUIRE(result.HasError());
    auto text = result.GetError();
    for (auto literal : literals) {
      CAPTURE(literal);
      CHECK(text.find(literal) == text.npos);
    }
  }
};

TEST_CASE_METHOD(route_fixture,
                 "G14: explicit GPU execution honours empty and last-decode cancellation",
                 "[integration][lake_scan]")
{
  auto p     = write("explicit", "SELECT 41::BIGINT a");
  bool empty = GENERATE(false, true);
  std::stop_source stop;
  auto files =
    empty ? std::vector<lake::data_file>{} : std::vector{data(p, std::filesystem::file_size(p))};
  bind(1, files, store("http://127.0.0.1:1"), stop.get_token());
  run_ok("SET gpu_execution=false");
  auto sql =
    "CALL gpu_execution(" +
    sql_literal(std::string(empty ? "SELECT count(*) FROM " : "SELECT * FROM ") + marker(1)) + ")";
  REQUIRE(query(sql) == rows{{empty ? "0" : "41"}});
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  std::atomic<unsigned> hits{0};
  phase_hook_guard reset{*counters};
  counters->parquet_phase_for_testing = [&](auto const& path, bool footer) {
    if (!footer && path == p) {
      ++hits;
      stop.request_stop();
    }
  };
  if (empty) stop.request_stop();
  auto r = con->Query(sql);
  failed(*r, C::cancelled, R::lake_cancelled, P::execution);
  CHECK(r->RowCount() == 0);
  CHECK(seen->snapshot().size() == 1);
  CHECK(hits.load() == (empty ? 0 : 1));
  CHECK(obs->cpu_attempts.load() == 0);
}

TEST_CASE_METHOD(route_fixture,
                 "G15: cancelled lake COPY does not finalize its parts",
                 "[integration][lake_scan]")
{
  auto p = write("input", "SELECT 47::BIGINT a");
  std::stop_source stop;
  auto opts = store("http://127.0.0.1:1");
  bind(1, {data(p, std::filesystem::file_size(p))}, opts, stop.get_token());
  bind(2, {}, opts, stop.get_token());
  auto copy = [&](int id, std::string const& dir) {
    return "COPY (SELECT * FROM " + marker(id) + ") TO " + scratch.file_literal(dir) +
           " (FORMAT PARQUET, PER_THREAD_OUTPUT true)";
  };
  REQUIRE(query(copy(1, "control")) == rows{{"1"}});
  REQUIRE(query("SELECT a FROM read_parquet(" + scratch.file_literal("control/*.parquet") + ")") ==
          rows{{"47"}});
  auto target = std::filesystem::path(scratch.file("cancel"));
  std::filesystem::create_directory(target);
  auto keep     = target / "keep";
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  phase_hook_guard reset{*counters};
  int id = 1;
  SECTION("last decode")
  {
    counters->parquet_phase_for_testing = [&](auto const& name, bool footer) {
      if (name == p && !footer) {
        // prepare() requires an empty directory. This file belongs to a different writer.
        std::ofstream(keep) << "foreign";
        stop.request_stop();
      }
    };
  }
  SECTION("already stopped empty export")
  {
    id = 2;
    stop.request_stop();
  }
  auto r = con->Query(copy(id, "cancel"));
  failed(*r, C::cancelled, R::lake_cancelled, P::execution);
  CHECK(r->RowCount() == 0);
  CHECK(obs->cpu_attempts.load() == 0);
  if (id == 1) {
    std::string content;
    std::ifstream(keep) >> content;
    REQUIRE(content == "foreign");
  }
  CHECK(std::distance(std::filesystem::directory_iterator(target), {}) == (id == 1 ? 1 : 0));
  if (id == 1) {
    // Also exercise the pre-existing-file refusal before any decode.
    auto attempts = obs->decodes.load();
    auto occupied = con->Query(copy(1, "cancel"));
    REQUIRE(occupied->HasError());
    CHECK(occupied->GetError().find("not empty") != std::string::npos);
    CHECK(obs->decodes.load() == attempts);
    CHECK(std::filesystem::file_size(keep) == 7);
  }
}

TEST_CASE_METHOD(route_fixture,
                 "G16 G17: a conditional refusal is classified without logging its identity",
                 "[integration][lake_route][s3]")
{
  auto p             = write("log_input", "SELECT range::BIGINT a FROM range(262144)");
  std::string bucket = "bucket-g16-canary", key = "key-g16-canary", old = "\"tag-g16-old\"",
              fresh = "\"tag-g16-new\"";
  auto path         = "s3://" + bucket + "/" + key;
  peer::server server(p, old, "/" + bucket + "/" + key);
  auto f    = data(path, std::filesystem::file_size(p));
  f.version = tag(old);
  bind(1, {f}, store(server.endpoint(), "s3://" + bucket + "/"));
  auto sql = "SELECT sum(a) FROM " + marker(1);
  REQUIRE(query(sql) == rows{{"34359607296"}});
  obs->before_conditional_read = [&](auto, auto) { server.publish(p, fresh); };
  auto& database               = duckdb::DatabaseInstance::GetDatabase(*con->context);
  duckdb::Connection logs(database);
  REQUIRE_FALSE(logs.Query("SET gpu_execution=false")->HasError());
  REQUIRE_FALSE(logs.Query("CALL enable_logging()")->HasError());
  struct restore_sink {
    std::shared_ptr<sirius::log::sink> old = sirius::log::get_sink();
    ~restore_sink() { sirius::log::set_sink(old); }
  } restore;
  auto sink = sirius::log::make_duckdb_sink(database);
  sirius::log::set_sink(sink);
  auto ctx    = sirius::test::get_registered_sirius_context(*con);
  auto index  = static_cast<size_t>(late::object_changed);
  auto before = ctx->get_transparent_execution_stats().late_failures[index];
  auto r      = con->Query(sql);
  failed(*r, C::failed, R::lake_object_changed, P::execution);
  REQUIRE(server.body_get(old, fresh, 412));
  CHECK(ctx->get_transparent_execution_stats().late_failures[index] == before + 1);
  sink->flush();
  // Search in the test, not in SQL: the log inspection query must not log its own canaries.
  auto messages = logs.Query("SELECT message FROM duckdb_logs");
  REQUIRE_FALSE(messages->HasError());
  bool reason = false;
  for (auto const& row : collect_rows(*messages)) {
    auto const& msg = row.front();
    for (auto const& literal :
         {path, bucket, key, std::string("tag-g16-old"), std::string("tag-g16-new")}) {
      CAPTURE(literal, msg);
      CHECK(msg.find(literal) == msg.npos);
    }
    reason |= msg.find("store failed: lake_object_changed") != msg.npos;
  }
  CHECK(reason);
}

TEST_CASE("G17: a replaced failure carries its engine classification or inherits the fallback",
          "[lake_route]")
{
  using namespace sirius::transparent;
  auto error = [](std::optional<late> cause) {
    return std::make_exception_ptr(scan::declared_read_error(R::lake_io, "fixed", cause));
  };
  CHECK(classify_failure(error(late::reader_io), late::resource).cause == late::reader_io);
  CHECK(classify_failure(error({}), late::resource).cause == late::resource);
  CHECK_FALSE(typed_failure_cause(std::make_exception_ptr(std::runtime_error("untyped"))));
}

TEST_CASE_METHOD(route_fixture,
                 "G17: the engine records remote physical and descriptor failures",
                 "[integration][lake_route][s3]")
{
  bool descriptor = GENERATE(false, true);
  auto p          = write("physical", "SELECT 53::BIGINT a");
  peer::server server(p, "\"physical\"");
  bind(1, {data(uri, std::filesystem::file_size(p))}, store(server.endpoint()));
  auto sql = "SELECT * FROM " + marker(1);
  REQUIRE(query(sql) == rows{{"53"}});
  auto ctx      = sirius::test::get_registered_sirius_context(*con);
  auto counters = ctx->physical_counters();
  phase_hook_guard reset{*counters};
  auto index      = static_cast<size_t>(descriptor ? late::reader_io : late::physical_input);
  auto before     = ctx->get_transparent_execution_stats().late_failures[index];
  auto mismatches = counters->descriptor_mismatches.load();
  counters->parquet_phase_for_testing = [&](auto const& path, bool footer) {
    if (!footer || path != uri) return;
    if (descriptor) throw cucascade::io::descriptor_mismatch_error(uri);
    throw scan::unsupported_physical_input(0, uri, scan::verdict_reason::parquet_encrypted, uri);
  };
  auto r = con->Query(sql);
  failed(*r, C::failed, descriptor ? R::lake_executor : R::lake_physical_encoding, P::execution);
  check_private_text(*r, {uri});
  CHECK(ctx->get_transparent_execution_stats().late_failures[index] == before + 1);
  CHECK(counters->descriptor_mismatches.load() == mismatches + descriptor);
}

TEST_CASE_METHOD(route_fixture,
                 "G19: losing diagnostic storage preserves a remote object change",
                 "[.][lake_allocation_witness][integration]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  using sirius::transparent::classify_failure;
  using sirius::transparent::typed_late_failure_cause;
  REQUIRE(fault::available());
  REQUIRE(fault::supports_minimum());
  auto error    = cucascade::io::object_changed_error(std::string(8192, 'x'), "\"old\"", "\"new\"");
  auto original = std::make_exception_ptr(error);
  auto bytes    = std::string_view(error.what()).size();
  {
    fault no_new(fault::every_allocation_scope, 1);
    auto cause = typed_late_failure_cause(original);
    auto calls = no_new.stop();
    CHECK(calls == 0);
    REQUIRE(cause == late::object_changed);
  }
  {
    bool copy_failed = false;
    std::optional<late> cause;
    fault no_detail(fault::every_allocation_scope, 1);
    no_detail.at_least(bytes);
    try {
      cause = classify_failure(original, late::other).cause;
    } catch (std::bad_alloc const&) {
      copy_failed = true;
    }
    (void)no_detail.stop();
    REQUIRE(no_detail.fired());
    CHECK((copy_failed || cause == late::object_changed));
    CHECK(typed_late_failure_cause(original) == late::object_changed);
  }

  auto p = write("classification", "SELECT 67::BIGINT a");
  peer::server server(p, "\"v\"");
  bind(1, {data(uri, std::filesystem::file_size(p))}, store(server.endpoint()));
  auto sql = "SELECT * FROM " + marker(1);
  REQUIRE(query(sql) == rows{{"67"}});

  // The fixed read path never copies the long text. Give its best-effort log a buffer
  // of that size so the worker's armed fault actually fires before the failure leaves.
  static thread_local std::optional<fault> worker_fault;
  struct diagnostic_sink : sirius::log::sink {
    explicit diagnostic_sink(size_t bytes) : bytes(bytes) {}
    size_t bytes;
    std::atomic<unsigned> recorded{0}, refused{0};
    void set_level(sirius::log::level) override {}
    bool should_log(sirius::log::level level) const override
    {
      return level == sirius::log::level::error;
    }
    bool flush() override { return false; }
    void log(sirius::log::level, std::source_location const&, std::string_view message) override
    {
      if (!message.ends_with("store failed: lake_object_changed")) return;
      try {
        std::string buffer;
        buffer.reserve(bytes);
        buffer.assign(message);
        ++recorded;
      } catch (std::bad_alloc const&) {
        if (worker_fault && worker_fault->fired()) ++refused;
        worker_fault.reset();
        throw;
      }
      worker_fault.reset();
    }
  };
  struct restore_sink {
    std::shared_ptr<sirius::log::sink> old = sirius::log::get_sink();
    ~restore_sink() { sirius::log::set_sink(old); }
  } restore;
  auto sink = std::make_shared<diagnostic_sink>(bytes);
  sirius::log::set_sink(sink);
  auto ctx      = sirius::test::get_registered_sirius_context(*con);
  auto counters = ctx->physical_counters();
  phase_hook_guard reset{*counters};
  for (bool inject : {false, true}) {
    CAPTURE(inject);
    counters->parquet_phase_for_testing = [&, inject](auto const& path, bool footer) {
      if (!footer || path != uri) return;
      if (inject) {
        worker_fault.emplace(fault::every_allocation_scope, 1);
        worker_fault->at_least(bytes);
      }
      std::rethrow_exception(original);
    };
    auto before = ctx->get_transparent_execution_stats().late_failures;
    auto r      = con->Query(sql);
    failed(*r, C::failed, R::lake_object_changed, P::execution);
    auto after   = ctx->get_transparent_execution_stats().late_failures;
    auto changed = static_cast<size_t>(late::object_changed),
         other   = static_cast<size_t>(late::other);
    CHECK(after[changed] == before[changed] + 1);
    CHECK(after[other] == before[other]);
    CHECK(sink->recorded.load() == 1);
    CHECK(sink->refused.load() == static_cast<unsigned>(inject));
  }
}

TEST_CASE_METHOD(route_fixture,
                 "R02 R06 R12: warm endpoints keep separate settings for one URI",
                 "[lake_route][s3][integration]")
{
  auto a = write("a", "SELECT 111::BIGINT a"), b = write("b", "SELECT 222::BIGINT a");
  REQUIRE(std::filesystem::file_size(a) == std::filesystem::file_size(b));
  peer::server left(a, "\"stable\""), right(b, "\"stable\"");
  auto f = data(uri, std::filesystem::file_size(a));
  std::mutex mutex;
  std::vector<std::string> opens, attempts;
  obs->before_open = [&](auto, auto endpoint) {
    std::lock_guard lock(mutex);
    opens.emplace_back(endpoint);
  };
  obs->on_factory_request = [&](auto endpoint) {
    std::lock_guard lock(mutex);
    attempts.emplace_back(endpoint);
  };
  auto rr = request({f});
  std::array refs{rr.get()};
  std::array single{store(left.endpoint())};
  try {
    (void)lake::bind_routes(refs, lake::make_store_set(single), {.http = false}, obs.get());
    FAIL("unavailable HTTP route bound");
  } catch (lake::lake_scan_error const& e) {
    CHECK(e.reason() == R::lake_route_unavailable);
    CHECK(e.phase() == P::validation);
    CHECK(e.cls() == C::unsupported);
  }
  REQUIRE(obs->factory_requests.load() == 0);
  REQUIRE(obs->open_attempts.load() == 0);
  REQUIRE(left.probes() == 0);
  REQUIRE(right.probes() == 0);
  for (auto id : {1, 2, 3, 4}) {
    bool first    = id % 2;
    auto endpoint = first ? left.endpoint() : right.endpoint();
    bind(id, {f}, store(endpoint));
    std::size_t prev, prev_attempts;
    {
      std::lock_guard lock(mutex);
      prev          = opens.size();
      prev_attempts = attempts.size();
    }
    auto& selected = first ? left : right;
    auto& other    = first ? right : left;
    auto probes = selected.probes(), other_probes = other.probes();
    CHECK(query("SELECT * FROM " + marker(id)) == rows{{first ? "111" : "222"}});
    CHECK(selected.probes() > probes);
    CHECK(other.probes() == other_probes);
    std::lock_guard lock(mutex);
    REQUIRE(opens.size() > prev);
    for (auto i = prev; i < opens.size(); ++i)
      CHECK(opens[i] == endpoint);
    REQUIRE(attempts.size() > prev_attempts);
    for (auto i = prev_attempts; i < attempts.size(); ++i)
      CHECK(attempts[i] == endpoint);
  }
  std::lock_guard lock(mutex);
  CHECK_FALSE(attempts.empty());
  CHECK(attempts.size() == obs->factory_requests.load());
  CHECK(obs->open_attempts.load() >= 4);
}

TEST_CASE_METHOD(route_fixture,
                 "R14 C16: a real object probe moves the planning stat witness",
                 "[lake_route][s3][integration]")
{
  auto p = write("probe", "SELECT 47::BIGINT a");
  peer::server server(p, "\"probe\"");
  bind(1, {data(uri, std::filesystem::file_size(p))}, store(server.endpoint()));
  (void)ok("DESCRIBE SELECT * FROM " + marker(1));
  CHECK(server.probes() == 0);
  CHECK(obs->stat_attempts.load() == 0);
  CHECK(query("SELECT * FROM " + marker(1)) == rows{{"47"}});
  REQUIRE(server.probes() > 0);
  CHECK(obs->stat_attempts.load() > 0);
}

TEST_CASE_METHOD(route_fixture,
                 "R07: SQL credentials cannot rescue the wrong attempt credentials",
                 "[lake_route][s3][integration]")
{
  using namespace sirius::test;
  if (s3::skip_or_fail_unless(ensure_s3_test_env(), "R07 needs the managed S3 test service"))
    return;
  auto p = write("live", "SELECT 73::BIGINT a");
  std::ifstream in(p, std::ios::binary);
  std::vector<std::uint8_t> bytes{std::istreambuf_iterator<char>(in), {}};
  REQUIRE_FALSE(bytes.empty());
  auto key = "reader-a/" + scratch.path().filename().string() + ".parquet";
  REQUIRE(put_s3_test_object(key, bytes));
  auto prefix    = "s3://" + s3::require_env("SIRIUS_TEST_S3_BUCKET") + "/reader-a/";
  auto loc       = prefix + std::filesystem::path(key).filename().string();
  auto cfg       = store(s3::require_env("SIRIUS_TEST_S3_ENDPOINT"), prefix);
  auto const& a  = s3_prefix_readers[0];
  auto const& b  = s3_prefix_readers[1];
  cfg.access_key = a.access_key;
  cfg.secret_key = a.secret_key;
  bind(1, {data(loc, bytes.size())}, cfg);
  CHECK(query("SELECT * FROM " + marker(1)) == rows{{"73"}});
  auto name = "auth_" + scratch.path().filename().string();
  struct drop {
    duckdb::Connection& con;
    std::string name;
    ~drop() { con.Query("DROP SECRET IF EXISTS " + name); }
  } cleanup{*con, name};
  run_ok("CREATE SECRET " + name + " (TYPE SIRIUS_S3, SCOPE " + sql_literal(prefix) + ", KEY_ID " +
         sql_literal(cfg.access_key) + ", SECRET " + sql_literal(cfg.secret_key) +
         ", REGION 'us-east-2', ENDPOINT " + sql_literal(cfg.endpoint) + ", USE_SSL false)");
  CHECK(query("SELECT * FROM read_parquet(" + sql_literal(loc) + ")") == rows{{"73"}});
  cfg.access_key = b.access_key;
  cfg.secret_key = b.secret_key;
  std::mutex mutex;
  std::vector<std::string> events;
  obs->on_factory_request = [&](auto endpoint) {
    std::lock_guard lock(mutex);
    events.emplace_back(endpoint);
  };
  auto before    = obs->factory_requests.load();
  auto denied    = data(loc, bytes.size());
  denied.version = tag("\"private-open-tag\"");
  bind(2, {denied}, cfg);
  auto result = con->Query("SELECT * FROM " + marker(2));
  REQUIRE(result->HasError());
  CHECK(result->RowCount() == 0);
  auto failures = seen->snapshot();
  REQUIRE(failures.size() == 1);
  auto [cls, reason, phase] = failures.front();
  CHECK(cls == C::failed);
  CHECK(phase == P::execution);
  INFO("wrong scoped reader: " << lake::reason_name(reason));
  // NVIDIA/cuCascade#329: this pin does not expose the store's 403 as a typed status.
  CHECK(reason == R::lake_io);
  check_private_text(*result,
                     {loc, key, s3::require_env("SIRIUS_TEST_S3_BUCKET"), "private-open-tag"});
  std::lock_guard lock(mutex);
  REQUIRE_FALSE(events.empty());
  CHECK(events.size() == obs->factory_requests.load() - before);
  for (auto const& e : events)
    CHECK(e == cfg.endpoint);
}

TEST_CASE_METHOD(route_fixture,
                 "R08: a concurrent SQL publication cannot redirect a paused lake open",
                 "[lake_route][s3][integration]")
{
  auto a = write("bound", "SELECT 111::BIGINT a"), b = write("sql", "SELECT 222::BIGINT a");
  peer::server left(a, "\"a\""), right(b, "\"b\"");
  peer::gate hold;
  std::mutex mutex;
  std::vector<std::string> opened;
  obs->before_open = [&](auto, auto endpoint) {
    {
      std::lock_guard lock(mutex);
      opened.emplace_back(endpoint);
    }
    hold.arrive();
  };
  bind(7, {data(uri, std::filesystem::file_size(a))}, store(left.endpoint()));
  auto pub         = sirius::test::g_integration_env->make_connection();
  std::string name = "lake_pub_" + scratch.path().filename().string();
  auto publish     = [&](std::string const& endpoint) {
    auto r = pub.Query("CREATE OR REPLACE SECRET " + name +
                       " (TYPE SIRIUS_S3,SCOPE 's3://lake-peer/', KEY_ID 'reader',SECRET "
                           "'only-fixture',REGION 'us-east-2',ENDPOINT " +
                       sql_literal(endpoint) + ",USE_SSL false)");
    REQUIRE_FALSE(r->HasError());
  };
  struct drop {
    duckdb::Connection& con;
    std::string name;
    ~drop() { con.Query("DROP SECRET IF EXISTS " + name); }
  } cleanup{pub, name};
  auto counters = sirius::test::get_registered_sirius_context(pub)->physical_counters();
  std::atomic<bool> watch{false}, installed{false};
  struct reset_hook {
    scan::physical_check_counters& counters;
    ~reset_hook() { counters.s3_config_installed_for_testing = {}; }
  } reset{*counters};
  // Binding publishes before GPU admission. Waiting for the competing rows here would
  // deadlock on a single-window runtime; the publication itself is the boundary.
  counters->s3_config_installed_for_testing = [&](std::string const& path) {
    if (watch.load() && path == uri) {
      installed = true;
      hold.release();
    }
  };
  auto task = start(7);
  peer::release_guard release{hold};
  REQUIRE(hold.wait());
  publish(left.endpoint());
  publish(right.endpoint());
  REQUIRE_FALSE(pub.Query("DROP SECRET " + name)->HasError());
  publish(right.endpoint());
  REQUIRE_FALSE(pub.Query("SET gpu_execution=true")->HasError());
  REQUIRE_FALSE(pub.Query("SET enable_duckdb_fallback=false")->HasError());
  watch          = true;
  auto competing = pub.Query("SELECT * FROM read_parquet('s3://lake-peer/object')");
  REQUIRE(installed.load());
  REQUIRE_FALSE(competing->HasError());
  CHECK(collect_rows(*competing) == rows{{"222"}});
  auto actual = task.get();
  REQUIRE_FALSE(actual->HasError());
  CHECK(collect_rows(*actual) == rows{{"111"}});
  std::lock_guard lock(mutex);
  REQUIRE_FALSE(opened.empty());
  for (auto const& e : opened)
    CHECK(e == left.endpoint());
}

TEST_CASE_METHOD(route_fixture,
                 "R09 R10: size and strong validator are checked on the opened object",
                 "[lake_route][s3][integration]")
{
  auto p    = write("object", "SELECT 7::BIGINT a");
  auto f    = data(uri, std::filesystem::file_size(p));
  f.version = tag("\"a\"");
  auto id   = 0;
  for (auto const& observed : std::vector<std::string>{"\"a\"", "\"b\"", "W/\"a\"", ""}) {
    peer::server server(p, observed);
    auto opts = store(server.endpoint());
    bind(++id, {f}, opts);
    if (observed == "\"a\"") {
      CHECK(query("SELECT * FROM " + marker(id)) == rows{{"7"}});
      auto wrong = f;
      ++wrong.size;
      bind(++id, {wrong}, opts);
      fails("SELECT * FROM " + marker(id), C::failed, R::lake_object_size, P::execution);
    } else
      fails("SELECT * FROM " + marker(id), C::failed, R::lake_object_version, P::execution);
  }
}

TEST_CASE_METHOD(
  route_fixture,
  "R11: replacing bytes after verified open fails the conditional read on that handle",
  "[lake_route][s3][integration]")
{
  auto p = write("before", "SELECT range::BIGINT a FROM range(262144)"),
       q = write("after", "SELECT (range+1)::BIGINT a FROM range(262144)");
  REQUIRE(std::filesystem::file_size(p) == std::filesystem::file_size(q));
  peer::server server(p, "\"before\"");
  auto f    = data(uri, std::filesystem::file_size(p));
  f.version = tag("\"before\"");
  bind(6, {f}, store(server.endpoint()));
  CHECK(query("SELECT sum(a) FROM " + marker(6)) == rows{{"34359607296"}});
  REQUIRE(server.body_get("\"before\"", "\"before\"", 206));
  peer::gate hold;
  std::mutex mutex;
  std::vector<std::uint64_t> verified, reads;
  std::optional<std::uint64_t> conditional;
  obs->after_verified_open = [&](auto path, auto handle) {
    if (path == uri) {
      std::lock_guard lock(mutex);
      verified.push_back(handle);
    }
  };
  obs->before_conditional_read = [&](auto path, auto handle) {
    if (path == uri) {
      {
        std::lock_guard lock(mutex);
        conditional = handle;
        reads.push_back(handle);
      }
      hold.arrive();
    }
  };
  bind(7, {f}, store(server.endpoint()));
  auto task = start(7);
  peer::release_guard release{hold};
  REQUIRE(hold.wait());
  {
    std::lock_guard lock(mutex);
    REQUIRE(conditional);
    REQUIRE(verified == std::vector<std::uint64_t>{*conditional});
  }
  server.publish(q, "\"after\"");
  hold.release();
  auto result = task.get();
  failed(*result, C::failed, R::lake_object_changed, P::execution);
  check_private_text(*result, {uri, "lake-peer", "/object", "\"before\"", "\"after\""});
  CHECK(reads == verified);
  CHECK(server.body_get("\"before\"", "\"after\"", 412));
}

TEST_CASE_METHOD(route_fixture,
                 "R11: two scans of one path each open and verify their own handle",
                 "[lake_route][s3][integration]")
{
  auto p = write("two", "SELECT 31::BIGINT a");
  peer::server server(p, "\"v1\"");
  auto f    = data(uri, std::filesystem::file_size(p));
  f.version = tag("\"v1\"");
  auto cfg  = store(server.endpoint());
  bind(1, {f}, cfg);
  bind(2, {f}, cfg);
  std::mutex mutex;
  std::vector<std::uint64_t> verified, reads;
  obs->after_verified_open = [&](auto, auto handle) {
    std::lock_guard lock(mutex);
    verified.push_back(handle);
  };
  obs->before_conditional_read = [&](auto, auto handle) {
    std::lock_guard lock(mutex);
    reads.push_back(handle);
  };
  CHECK(query("SELECT * FROM " + marker(1) + " UNION ALL SELECT * FROM " + marker(2)) ==
        rows{{"31"}, {"31"}});
  std::sort(verified.begin(), verified.end());
  std::sort(reads.begin(), reads.end());
  REQUIRE(verified.size() == 2);
  CHECK(verified[0] != verified[1]);
  CHECK(reads == verified);
  // A matching scan cannot vouch for another declaration of the very same object.
  f.version = tag("\"old\"");
  bind(3, {f}, cfg);
  fails("SELECT * FROM " + marker(1) + " UNION ALL SELECT * FROM " + marker(3),
        C::failed,
        R::lake_object_version,
        P::execution);
}

TEST_CASE_METHOD(route_fixture,
                 "R13: stop vetoes the first or the next not-yet-issued data open",
                 "[lake_route][s3][integration]")
{
  auto p = write("stop", "SELECT range::BIGINT a FROM range(2048)");
  peer::server server(p, "\"a\"");
  auto size = std::filesystem::file_size(p);
  std::stop_source stop;
  auto first = data(uri, size), second = data("s3://lake-peer/second", size);
  std::mutex mutex;
  std::vector<std::string> issued;
  peer::gate hold;
  obs->after_open_issued = [&](auto location) {
    std::lock_guard lock(mutex);
    issued.emplace_back(location);
  };
  SECTION("before the first open")
  {
    bind(1, {first}, store(server.endpoint()), stop.get_token());
    stop.request_stop();
    auto r = con->Query("SELECT * FROM " + marker(1));
    REQUIRE(r->HasError());
    auto failures = seen->snapshot();
    REQUIRE(failures.size() == 1);
    CHECK(failures[0] == std::make_tuple(C::cancelled, R::lake_cancelled, P::execution));
    std::lock_guard lock(mutex);
    CHECK(issued.empty());
  }
  SECTION("between two opens")
  {
    std::condition_variable cv;
    obs->after_open_issued = [&](auto location) {
      std::lock_guard lock(mutex);
      issued.emplace_back(location);
      cv.notify_all();
    };
    obs->before_open = [&](auto location, auto) {
      if (location == second.location) {
        std::unique_lock lock(mutex);
        if (!cv.wait_for(lock, std::chrono::seconds(10), [&] {
              return std::find(issued.begin(), issued.end(), first.location) != issued.end();
            }))
          throw std::runtime_error("first data open was not issued");
        lock.unlock();
        hold.arrive();
      }
    };
    bind(1, {first, second}, store(server.endpoint()), stop.get_token());
    auto task = start(1);
    peer::release_guard release{hold};
    REQUIRE(hold.wait());
    stop.request_stop();
    hold.release();
    auto result = task.get();
    failed(*result, C::cancelled, R::lake_cancelled, P::execution);
    std::lock_guard lock(mutex);
    REQUIRE_FALSE(issued.empty());
    CHECK(std::find(issued.begin(), issued.end(), second.location) == issued.end());
  }
  {
    std::lock_guard lock(mutex);
    issued.clear();
  }
  obs->before_open       = {};
  obs->after_open_issued = [&](auto location) {
    std::lock_guard lock(mutex);
    issued.emplace_back(location);
  };
  bind(2, {first, second}, store(server.endpoint()));
  CHECK(query("SELECT sum(a) FROM " + marker(2)) == rows{{"4192256"}});
  std::sort(issued.begin(), issued.end());
  CHECK(issued == std::vector<std::string>{first.location, second.location});
}

TEST_CASE_METHOD(route_fixture,
                 "G5: a caller stop wins before the last result is published",
                 "[lake_route][s3][integration]")
{
  auto p = write("last", "SELECT 29::BIGINT a");
  auto f = data(uri, std::filesystem::file_size(p));
  peer::server server(p, "\"last\"");
  auto opts = store(server.endpoint());
  std::stop_source stop;
  std::atomic<unsigned> hits{0};
  auto counters = sirius::test::get_registered_sirius_context(*con)->physical_counters();
  struct reset_hook {
    scan::physical_check_counters& c;
    decltype(c.parquet_phase_for_testing) saved;
    ~reset_hook() { c.parquet_phase_for_testing = std::move(saved); }
  } reset{*counters, std::move(counters->parquet_phase_for_testing)};
  SECTION("last remote decode")
  {
    bind(1, {f}, opts);
    CHECK(query("SELECT * FROM " + marker(1)) == rows{{"29"}});
    counters->parquet_phase_for_testing = [&](auto const& name, bool footer) {
      if (!footer && name == uri) {
        ++hits;
        stop.request_stop();
      }
    };
    bind(2, {f}, opts, stop.get_token());
  }
  SECTION("no assigned files")
  {
    bind(1, {}, opts);
    CHECK(query("SELECT count(*) FROM " + marker(1)) == rows{{"0"}});
    stop.request_stop();
    bind(2, {}, opts, stop.get_token());
  }
  SECTION("issued open before size refusal")
  {
    bind(1, {f}, opts);
    CHECK(query("SELECT * FROM " + marker(1)) == rows{{"29"}});
    ++f.size;
    bind(2, {f}, opts, stop.get_token());
    obs->after_open_issued = [&](auto path) {
      if (path == uri) {
        ++hits;
        stop.request_stop();
      }
    };
  }
  auto r = con->Query("SELECT count(*) FROM " + marker(2));
  failed(*r, C::cancelled, R::lake_cancelled, P::execution);
  CHECK(r->RowCount() == 0);
  CHECK(seen->snapshot().size() == 1);
  CHECK(stop.stop_requested());
  CHECK(hits.load() == (obs->open_attempts.load() ? 1 : 0));
  CHECK(obs->cpu_attempts.load() == 0);
}

TEST_CASE_METHOD(route_fixture,
                 "G6: an untyped body failure does not expose the remote object",
                 "[lake_route][s3][integration]")
{
  auto p                = write("body", "SELECT range::BIGINT a FROM range(262144)");
  std::string path      = "s3://lake-peer/second";
  std::string validator = "\"private-body-tag\"";
  peer::server server(p, validator);
  auto f    = data(path, std::filesystem::file_size(p));
  f.version = tag(validator);
  bind(1, {f}, store(server.endpoint()));
  CHECK(query("SELECT sum(a) FROM " + marker(1)) == rows{{"34359607296"}});
  REQUIRE(server.body_get(validator, validator, 206));
  server.publish(p, validator, 404);
  auto result = con->Query("SELECT sum(a) FROM " + marker(1));
  failed(*result, C::failed, R::lake_executor, P::execution);
  CHECK(server.body_get(validator, validator, 404));
  check_private_text(*result, {path, "lake-peer", "second", "private-body-tag"});
}

TEST_CASE_METHOD(route_fixture,
                 "G11: a real route startup failure reaches the marker",
                 "[.][lake_allocation_witness][integration]")
{
  using fault = sirius::test::scoped_rest_start_fault;
  REQUIRE(fault::available());
  auto p = write("startup", "SELECT 53::BIGINT a");
  peer::server server(p, "\"startup\"");
  bind(1, {data(uri, std::filesystem::file_size(p))}, store(server.endpoint()));
  auto sql = "SELECT * FROM " + marker(1);
  REQUIRE(query(sql) == rows{{"53"}});
  auto probes = server.probes();
  fault injection;
  auto r = con->Query(sql);
  REQUIRE(injection.stop() == 1);
  failed(*r, C::failed, R::lake_io, P::execution);
  CHECK(r->RowCount() == 0);
  CHECK(r->GetError().find("no backend serves a declared file") != std::string::npos);
  CHECK(server.probes() == probes);
  CHECK(query(sql) == rows{{"53"}});
}
}  // namespace
