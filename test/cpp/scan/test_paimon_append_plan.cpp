// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "op/scan/paimon/paimon_append_plan.hpp"
#include "op/scan/paimon/paimon_query_budget.hpp"
#include "scan/paimon_test_inputs.hpp"
#include "scan_manager/preparation_fixture.hpp"
#include "utils/scoped_temp_directory.hpp"

#include <paimon/fs/file_system_factory.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <functional>
#include <sstream>
#include <stop_token>
#include <thread>
#include <utility>

namespace {
using namespace sirius::op::scan;
namespace fs = std::filesystem;
struct planner {
  fs::path root = sirius::test::paimon_reference_db() / "append_basic";
  paimon_read_metadata metadata{root.string(), "main", {}, 0, 2, {}};
  std::weak_ptr<void> retained;
  paimon_planning_environment env{std::make_shared<int>(1),
                                  {},
                                  {16, 16, 16384, 4096, 4096, 1024, 8 << 20},
                                  [this](uint64_t bytes) -> std::shared_ptr<void> {
                                    REQUIRE(bytes == env.limits.max_pool_bytes);
                                    if (!retained.expired()) return {};
                                    auto grant = std::make_shared<int>(1);
                                    retained   = grant;
                                    return grant;
                                  }};
  planner()
  {
    sirius::test::load_paimon_modules();
    std::ifstream file(root / "schema/schema-0");
    REQUIRE(file.good());
    std::ostringstream json;
    json << file.rdbuf();
    metadata.schema_json = json.str();
    auto local           = paimon::FileSystemFactory::Get("local", metadata.path, {});
    REQUIRE(local.ok());
    env.filesystem = std::move(local).value();
  }
  auto run(std::vector<int32_t> ids = {1, 0}) { return plan_paimon_append(metadata, ids, env, {}); }
};

TEST_CASE("Paimon plans bound and historical append snapshots without authorizing direct reads",
          "[paimon_append_plan]")
{
  planner p;
  for (int snapshot : {2, 1}) {
    p.metadata.snapshot_id = snapshot;
    auto plan              = p.run();
    REQUIRE(plan->snapshot_id == snapshot);
    REQUIRE(plan->schema_id == 0);
    REQUIRE(plan->admission == paimon_append_plan::decision::missing_split_eligibility);
    REQUIRE(plan->fields.size() == 2);
    REQUIRE(plan->fields[0].name == "amount");
    REQUIRE(plan->fields[0].nullable);
    REQUIRE(plan->fields[1].id == 0);
    REQUIRE_FALSE(plan->fields[1].nullable);
    REQUIRE(plan->splits.size() == 1);
    auto const& files = plan->splits[0].files;
    REQUIRE(files.size() == size_t(snapshot));
    for (auto const& f : files) {
      INFO(f.path);
      REQUIRE(fs::file_size(f.path) == uint64_t(f.file_size));
      REQUIRE(f.schema_id == 0);
      auto const first =
        f.path ==
        (p.root / "bucket-0/data-d4e61164-1465-4a7e-9d93-a24709c43615-0.parquet").string();
      if (!first)
        REQUIRE(f.path ==
                (p.root / "bucket-0/data-0e37a213-7502-41ca-a735-1ce737074985-0.parquet").string());
      REQUIRE(f.row_count == (first ? 3 : 1));
      if (snapshot == 1) REQUIRE(first);
    }
  }
}
template <class F>
void refuses(paimon_refusal expected, F call)
{
  try {
    call();
    FAIL("expected the planner to refuse");
  } catch (paimon_planning_error const& error) {
    INFO(error.what());
    REQUIRE(error.reason == expected);
  }
}

TEST_CASE("Paimon preserves an empty binding and never replaces an expired snapshot",
          "[paimon_append_plan]")
{
  planner p;
  p.metadata.snapshot_id.reset();
  auto empty = plan_paimon_append(p.metadata, {0, 1}, {{}, {}, p.env.limits, {}}, {});
  REQUIRE_FALSE(empty->snapshot_id);
  REQUIRE(empty->splits.empty());
  REQUIRE(empty->fields.at(0).name == "id");
  REQUIRE(empty->admission == paimon_append_plan::decision::empty);
  p.metadata.snapshot_id = 42;
  try {
    p.run();
    FAIL("missing snapshot accepted");
  } catch (paimon_planning_error const&) {
    FAIL("missing snapshot became a routing decision");
  } catch (std::runtime_error const& e) {
    REQUIRE(std::string(e.what()).find("snapshot") != std::string::npos);
  }
  REQUIRE(p.retained.expired());
  p.metadata.snapshot_id = 1;
  REQUIRE(p.run()->snapshot_id == 1);
}

TEST_CASE("Paimon rejects incompatible bindings and field maps before reading data",
          "[paimon_append_plan]")
{
  planner p;
  auto const valid = p.metadata;
  for (auto const& [key, value] :
       std::map<std::string, std::string>{{"merge-engine", "deduplicate"},
                                          {"deletion-vectors.enabled", "true"},
                                          {"data-evolution.enabled", "true"},
                                          {"file.format", "orc"},
                                          {"manifest.format", "parquet"},
                                          {"scan.snapshot-id", "1"},
                                          {"scan.fallback-branch", "other"}}) {
    p.metadata.options = {{key, value}};
    refuses(paimon_refusal::unsupported, [&] { p.run(); });
  }
  p.metadata = valid;
  for (auto ids : std::vector<std::vector<int32_t>>{{}, {1, 1}, {0, -1}, {2}})
    refuses(paimon_refusal::unsupported, [&] { p.run(ids); });
  p.metadata.schema_json.replace(p.metadata.schema_json.find("amount"), 6, "renamed");
  REQUIRE_THROWS_WITH(p.run(), Catch::Matchers::ContainsSubstring("schema mismatch"));
  p.metadata           = valid;
  p.metadata.schema_id = 1;
  refuses(paimon_refusal::unsupported, [&] { p.run(); });
  REQUIRE(p.retained.expired());
}

TEST_CASE("Paimon enforces cumulative manifest limits before decoding admitted bytes",
          "[paimon_append_plan]")
{
  planner p;
  // Snapshot 2 has two 897-byte manifest lists and two 2210-byte manifests.
  p.env.limits = {2, 2, 6214, 2210, 176, 459, 8 << 20};
  REQUIRE(p.run()->splits.size() == 1);
  auto& l = p.env.limits;
  for (auto limit : {&l.max_manifest_list_rows,
                     &l.max_manifest_entry_rows,
                     &l.max_manifest_bytes,
                     &l.max_manifest_file_bytes,
                     &l.max_block_decompressed_bytes,
                     &l.max_snapshot_bytes}) {
    --*limit;
    refuses(paimon_refusal::limit, [&] { p.run(); });
    REQUIRE(p.retained.expired());
    ++*limit;
  }
  l.max_pool_bytes = 4096;
  refuses(paimon_refusal::limit, [&] { p.run(); });
  REQUIRE(p.retained.expired());
  l.max_pool_bytes = 8 << 20;
  REQUIRE(p.run()->snapshot_id == 2);
}

TEST_CASE("Paimon retains the reservation through the last consumer and releases on stop",
          "[paimon_append_plan]")
{
  planner p;
  auto result  = p.run();
  auto delayed = result;
  result.reset();
  REQUIRE_FALSE(p.retained.expired());
  refuses(paimon_refusal::pressure, [&] { p.run(); });
  REQUIRE(delayed->splits.at(0).files.size() == 2);
  delayed.reset();
  REQUIRE(p.retained.expired());
  bool available = GENERATE(true, false);
  CAPTURE(available);
  std::stop_source stop;
  auto reserve       = p.env.reserve_pool;
  p.env.reserve_pool = [&](uint64_t bytes) {
    auto claim = available ? reserve(bytes) : std::shared_ptr<void>{};
    stop.request_stop();
    return claim;
  };
  for (int i = 0; i < 2; ++i) {
    try {
      plan_paimon_append(
        p.metadata, {0}, p.env, sirius::scan_manager::preparation_stop_token(stop.get_token()));
      FAIL("stop ignored");
    } catch (std::system_error const& e) {
      REQUIRE(e.code() == std::errc::operation_canceled);
    }
    REQUIRE(p.retained.expired());
  }
  p.env.reserve_pool = reserve;
  REQUIRE(p.run()->snapshot_id == 2);
}

TEST_CASE("Paimon checks empty bindings and rejects unsupported inputs before admission",
          "[paimon_append_plan]")
{
  planner p;
  auto const original = p.metadata;
  int requests        = 0;
  p.env.reserve_pool  = [&](uint64_t) -> std::shared_ptr<void> {
    ++requests;
    return {};
  };
  auto reject = [&](int32_t id = 0) {
    refuses(paimon_refusal::unsupported, [&] { p.run({id}); });
    REQUIRE(requests == 0);
    p.metadata = original;
  };
  p.metadata.snapshot_id.reset();
  reject(99);
  p.metadata.snapshot_id.reset();
  p.metadata.schema_json = "{}";
  reject();
  p.metadata.snapshot_id.reset();
  p.metadata.options["scan.snapshot-id"] = "2";
  reject();
  p.metadata.path += "$ro";
  reject();
  p.metadata.path = (p.root.parent_path() / "sys" / "snapshots").string();
  reject();
  p.metadata.branch = "other";
  reject();
  for (auto const* key : {"branch", "scan.timestamp-millis", "__paimon.internal.read-optimized"}) {
    CAPTURE(key);
    p.metadata.options[key] = "1";
    reject();
  }
  for (auto const& [key, value] :
       std::map<std::string, std::string>{{"__paimon.internal.read-optimized", "true"},
                                          {"scan.fallback-branch", "other"},
                                          {"scan.mode", "latest"},
                                          {"type", "format-table"},
                                          {"deletion-vectors.enabled", "1"},
                                          {"data-evolution.enabled", "true"}}) {
    CAPTURE(key);
    auto& schema = p.metadata.schema_json;
    auto at      = schema.find('{', schema.find("\"options\""));
    REQUIRE(at != std::string::npos);
    schema.insert(at + 1, "\"" + key + "\":\"" + value + "\",");
    reject();
  }
  auto& schema   = p.metadata.schema_json;
  auto first_key = schema.find('[', schema.find("\"primaryKeys\""));
  REQUIRE(first_key != std::string::npos);
  schema.insert(first_key + 1, "\"id\"");
  reject();
  schema.replace(schema.find("amount"), 6, "id");
  reject();
}

TEST_CASE("Paimon protects progress and shares spare capacity across two scans",
          "[paimon_append_plan]")
{
  constexpr uint64_t pool = 8 << 20;
  using budget            = paimon_query_budget;
  std::vector<budget::scan_limit> limits{{pool, 6, 8}, {pool, 6, 8}};
  refuses(paimon_refusal::limit, [&] { budget(2 * pool + 11, 16, limits); });
  refuses(paimon_refusal::limit, [&] { budget(2 * pool + 12, 15, limits); });
  refuses(paimon_refusal::limit, [&] { budget(UINT64_MAX, 16, {{UINT64_MAX, 1, 1}}); });

  budget query(2 * pool + 16, 20, limits);
  REQUIRE(query.host_request(0) == pool + 10);
  REQUIRE(query.host_request(1) == pool + 6);
  namespace sm = sirius::scan_manager;
  sm::test::test_reservation_provider provider;
  provider.grant_bytes = 2 * pool + 16;
  auto gate            = std::make_shared<sm::preparation_gate>();
  planner a, b;
  a.env.reserve_pool = [&query](uint64_t n) { return query.reserve_pool(0, n); };
  b.env.reserve_pool = [&query](uint64_t n) { return query.reserve_pool(1, n); };
  std::shared_ptr<sm::preparation_admission> admission;
  std::shared_ptr<paimon_append_plan const> probe, build;
  auto request = [&](size_t slot, planner& scan, auto& plan) -> sm::preparation_request {
    return {{{}, {query.host_request(slot)}, true},
            [&](sm::preparation_ledger& ledger) { query.prepare(ledger); },
            [&](auto grant) {
              admission = std::move(grant);
              plan      = scan.run();
            },
            [&]() noexcept {
              plan.reset();
              admission.reset();
            }};
  };
  std::array requests{request(0, a, probe), request(1, b, build)};
  auto const host = sm::memory_space_id(cucascade::memory::Tier::HOST, 0);
  sm::preparation_ledger unadmitted(provider);
  REQUIRE_THROWS_AS(query.prepare(unadmitted), std::logic_error);
  REQUIRE_THROWS_AS(query.reserve_pool(0, pool), std::logic_error);
  sm::test::test_reservation_provider second;
  sm::preparation_ledger unrelated(second);
  std::array envelope{sm::scan_envelope{{}, {64}, true}};
  REQUIRE(unrelated.admit(envelope, host).deferred);
  REQUIRE_THROWS_AS(query.prepare(unrelated), std::logic_error);
  auto reopen = [&] {
    REQUIRE(provider.outstanding() == 0);
    query = budget(provider.grant_bytes, 20, limits);
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    CHECK(provider.seen->requests == 2);
    REQUIRE(probe);
    REQUIRE(build);
    CHECK(provider.outstanding() == 1);
  };
  SECTION("A failed second binding releases the first plan and the statement grant")
  {
    bool rolled_back = false;
    auto bind        = [&] {
      return sm::prepare_statement_resources(provider, requests, host, 1, &rolled_back);
    };
    SECTION("Expired snapshot")
    {
      b.metadata.snapshot_id = 42;
      REQUIRE_THROWS_WITH(bind(), Catch::Matchers::ContainsSubstring("snapshot"));
      b.metadata.snapshot_id = 2;
    }
    SECTION("Permanent pool limit")
    {
      b.env.limits.max_pool_bytes = pool + 1;
      refuses(paimon_refusal::limit, bind);
      b.env.limits.max_pool_bytes = pool;
    }
    REQUIRE(rolled_back);
    CHECK_FALSE(probe);
    CHECK_FALSE(build);
    CHECK_FALSE(admission);
    reopen();
  }
  SECTION("The coordinator parks a pressured scan without starving its peer")
  {
    namespace pt      = sirius::test::preparation;
    using coordinator = sm::preparation_coordinator;
    auto cancel       = GENERATE(false, true);
    CAPTURE(cancel);
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    REQUIRE(admission);
    auto runtime = admission->consume();
    REQUIRE(probe);
    REQUIRE(build);
    REQUIRE(probe->admission == paimon_append_plan::decision::missing_split_eligibility);
    REQUIRE(build->admission == paimon_append_plan::decision::missing_split_eligibility);

    // Exercise scheduling with synthetic jobs only. Neither plan authorizes a file read.
    std::array outputs{std::make_shared<pt::sink>(), std::make_shared<pt::sink>()};
    bool parked = false;
    sm::preparation_stop_token peer_stop;
    std::shared_ptr<void const> held;
    pt::fixture f(1);
    for (size_t slot = 0; slot < outputs.size(); ++slot) {
      f.source(
        std::make_shared<pt::accumulator>(1),
        outputs[slot],
        [query, slot, &peer_stop, sent = false]() mutable -> coordinator::claim_result {
          if (sent) return sm::preparation_exhausted{};
          auto claim = query.reserve_group(slot, 6, 8);
          if (!claim) return sm::preparation_pending{};
          sent = true;
          return coordinator::job{
            [claim = std::move(claim), slot, &peer_stop](sm::preparation_stop_token stop) {
              if (slot == 1) peer_stop = stop;
              return std::make_unique<pt::tagged>(static_cast<int>(slot));
            }};
        },
        {},
        [query](auto wake) { query.bind_wakeup(std::move(wake)); });
    }
    held = query.reserve_group(0, 6, 8);
    REQUIRE(held);
    // Once the peer closes there is no other job, consumer notification or timer
    // to wake the driver. Release at the wait boundary to catch a lost wakeup.
    f.coordinator.before_control_wait_for_testing([&] {
      if (!outputs[1]->closed || std::exchange(parked, true)) return;
      if (cancel)
        f.coordinator.request_stop(sm::stop_reason::user_cancel);
      else
        held.reset();
    });
    f.start();
    REQUIRE(outputs[0]->await_closed());
    f.finish();
    CHECK(parked);
    CHECK(f.coordinator.snapshot().phase == coordinator::lifecycle::quiescent);
    CHECK(outputs[1]->published == std::vector<int>{1});
    if (cancel) {
      CHECK(f.completion.has_error());
      CHECK(peer_stop.stop_requested());
      CHECK(peer_stop.reason() == sm::stop_reason::user_cancel);
      CHECK(outputs[0]->published.empty());
    } else {
      CHECK_FALSE(f.completion.has_error());
      CHECK(outputs[0]->published == std::vector<int>{0});
    }
    CHECK(outputs[0]->close_calls == 1);
    CHECK(outputs[1]->close_calls == 1);
    CHECK(runtime->permits_in_flight() == 0);
    CHECK(runtime->tracked_units() == 0);
    runtime->close();
    runtime.reset();
    probe.reset();
    build.reset();
    CHECK(provider.outstanding() == (cancel ? 1 : 0));
    held.reset();
    if (cancel) reopen();
  }
  SECTION("Scans share spare capacity until final release")
  {
    auto decision = sm::prepare_statement_resources(provider, requests, host, 1);
    REQUIRE(decision.deferred);
    REQUIRE(decision.c_requested == provider.grant_bytes);
    REQUIRE(provider.seen->requests == 1);
    REQUIRE(admission);
    sm::test::test_reservation_provider replacement;
    replacement.grant_bytes = provider.grant_bytes;
    sm::preparation_ledger other_query(replacement);
    REQUIRE(other_query.admit(envelope, host).deferred);
    REQUIRE_THROWS_AS(query.prepare(other_query), std::logic_error);
    auto runtime = admission->consume();
    REQUIRE(runtime->permits_in_flight() == 0);
    REQUIRE(runtime->tracked_units() == 0);
    REQUIRE(probe);
    REQUIRE(build);
    REQUIRE(probe->snapshot_id == 2);
    REQUIRE(build->snapshot_id == 2);
    refuses(paimon_refusal::pressure, [&] { a.run(); });
    refuses(paimon_refusal::limit, [&] { query.reserve_pool(1, pool + 1); });
    REQUIRE_THROWS_AS(query.reserve_group(0, 1, 1), std::logic_error);
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto first = query.reserve_group(0, 6, 8);
    REQUIRE(first);
    // Failure on either axis must not debit the other one.
    REQUIRE_FALSE(query.reserve_group(0, 5, 4));
    REQUIRE_FALSE(query.reserve_group(0, 4, 5));
    auto spare = query.reserve_group(0, 4, 4);
    REQUIRE(spare);
    REQUIRE_FALSE(query.reserve_group(0, 1, 1));
    auto other = query.reserve_group(1, 6, 8);
    REQUIRE(other);
    refuses(paimon_refusal::limit, [&] { query.reserve_group(1, 7, 1); });
    refuses(paimon_refusal::limit, [&] { query.reserve_group(1, 1, 9); });

    std::stop_source stop;
    stop.request_stop();
    try {
      query.reserve_group(1, 1, 1, sirius::scan_manager::preparation_stop_token(stop.get_token()));
      FAIL("cancelled claim reported as pressure");
    } catch (std::system_error const& error) {
      REQUIRE(error.code() == std::errc::operation_canceled);
    }
    auto delayed = first;
    first.reset();
    REQUIRE_FALSE(query.reserve_group(1, 4, 4));
    CHECK(gate->wake_generation == 0);
    // Return the original group before the smaller group that borrowed the surplus.
    std::thread([held = std::move(delayed)]() mutable { held.reset(); }).join();
    CHECK(gate->wake_generation == 1);
    auto borrowed = query.reserve_group(1, 4, 4);
    REQUIRE(borrowed);
    REQUIRE_FALSE(query.reserve_group(0, 3, 1));
    borrowed.reset();
    CHECK(gate->wake_generation == 2);
    REQUIRE(query.reserve_group(0, 6, 8));
    spare.reset();
    probe.reset();
    REQUIRE(a.run()->snapshot_id == 2);

    build.reset();
    CHECK(runtime->permits_in_flight() == 0);
    CHECK(provider.seen->allocations == 0);
    runtime->close();
    REQUIRE_THROWS_AS(query.prepare(*runtime), std::logic_error);
    runtime.reset();
    gate.reset();
    CHECK(provider.outstanding() == 1);
    std::thread([last = std::move(other)]() mutable { last.reset(); }).join();
    CHECK(provider.outstanding() == 0);
    REQUIRE_THROWS_AS(query.reserve_pool(0, pool), std::logic_error);
  }
}

enum class stop_at {
  none,
  start,
  schema_probe,
  manifest_open,
  seek,
  position,
  short_read,
  read,
  failed_read
};
struct planning_observation {
  std::stop_source stop;
  std::function<void()> after_read;
  stop_at point             = stop_at::none;
  bool io_after_stop        = false;
  bool retired_with_modules = false;
};

// Forward the actual local stream and observe operations after cancellation. Close is cleanup.
struct observed_manifest final : paimon::InputStream {
  std::unique_ptr<paimon::InputStream> source;
  planning_observation& obs;

  observed_manifest(std::unique_ptr<paimon::InputStream> input, planning_observation& state)
    : source(std::move(input)), obs(state)
  {
  }
  paimon::Status Seek(int64_t offset, paimon::SeekOrigin origin) override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    auto status = source->Seek(offset, origin);
    if (status.ok() && obs.point == stop_at::seek) obs.stop.request_stop();
    return status;
  }
  paimon::Result<int64_t> GetPos() const override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    auto pos = source->GetPos();
    if (pos.ok() && obs.point == stop_at::position) obs.stop.request_stop();
    return pos;
  }
  paimon::Result<int64_t> Read(char* dst, int64_t size) override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    auto read = source->Read(dst, obs.point == stop_at::short_read ? 1 : size);
    if (read.ok() && obs.after_read) obs.after_read();
    if (read.ok() && (obs.point == stop_at::read || obs.point == stop_at::short_read ||
                      obs.point == stop_at::failed_read)) {
      obs.stop.request_stop();
      if (obs.point == stop_at::failed_read) return paimon::Status::IOError("manifest read failed");
    }
    return read;
  }
  paimon::Status Close() override { return source->Close(); }
  paimon::Result<int64_t> Length() const override { return source->Length(); }
  paimon::Result<std::string> GetUri() const override { return source->GetUri(); }
  paimon::Result<int64_t> Read(char* dst, int64_t size, int64_t offset) override
  {
    return source->Read(dst, size, offset);
  }
  void ReadAsync(char* dst,
                 int64_t size,
                 int64_t offset,
                 std::function<void(paimon::Status)>&& callback) override
  {
    source->ReadAsync(dst, size, offset, std::move(callback));
  }
};

struct observed_filesystem final : paimon::FileSystem {
  using Status = paimon::Status;
  std::shared_ptr<paimon::FileSystem> local;
  std::weak_ptr<void> modules;
  planning_observation& obs;

  observed_filesystem(paimon_planning_environment const& env, planning_observation& state)
    : local(env.filesystem), modules(env.modules), obs(state)
  {
  }
  ~observed_filesystem() override
  {
    local.reset();
    obs.retired_with_modules = !modules.expired();
  }
  paimon::Result<bool> Exists(std::string const& name) const override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    auto result = local->Exists(name);
    if (obs.point == stop_at::schema_probe && name.ends_with("/schema/schema-1"))
      obs.stop.request_stop();
    return result;
  }
  paimon::Result<paimon::FileStatus> GetFileStatus(std::string const& name) const override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    return local->GetFileStatus(name);
  }
  paimon::Result<std::unique_ptr<paimon::InputStream>> Open(std::string const& name) const override
  {
    obs.io_after_stop |= obs.stop.stop_requested();
    auto input = local->Open(name);
    if (!input.ok() || fs::path(name).parent_path().filename() != "manifest") return input;
    if (obs.point == stop_at::manifest_open) obs.stop.request_stop();
    return std::unique_ptr<paimon::InputStream>(
      std::make_unique<observed_manifest>(std::move(input).value(), obs));
  }
  Status ListDir(std::string const&, std::vector<paimon::BasicFileStatus>*) const override
  {
    return Status::NotImplemented("list");
  }
  Status ListFileStatus(std::string const&, std::vector<paimon::FileStatus>*) const override
  {
    return Status::NotImplemented("list");
  }
  paimon::Result<std::unique_ptr<paimon::OutputStream>> Create(std::string const&,
                                                               bool) const override
  {
    return Status::NotImplemented("write");
  }
  Status Mkdirs(std::string const&) const override { return Status::NotImplemented("write"); }
  Status Rename(std::string const&, std::string const&) const override
  {
    return Status::NotImplemented("write");
  }
  Status Delete(std::string const&, bool) const override { return Status::NotImplemented("write"); }
};

TEST_CASE("Paimon retires the filesystem before modules on every planning exit",
          "[paimon_append_plan]")
{
  planning_observation obs;
  planner p;
  auto modules     = std::weak_ptr<void>(p.env.modules);
  p.env.filesystem = std::make_shared<observed_filesystem>(p.env, obs);
  auto run         = [&] {
    sirius::scan_manager::preparation_stop_token token(obs.stop.get_token());
    return plan_paimon_append(p.metadata, {0}, std::move(p.env), token);
  };
  SECTION("empty")
  {
    p.metadata.snapshot_id.reset();
    REQUIRE(run()->admission == paimon_append_plan::decision::empty);
  }
  SECTION("expired")
  {
    p.metadata.snapshot_id = 42;
    REQUIRE_THROWS_WITH(run(), Catch::Matchers::ContainsSubstring("snapshot"));
  }
  SECTION("stop between storage calls")
  {
    obs.point = GENERATE(stop_at::start,
                         stop_at::schema_probe,
                         stop_at::manifest_open,
                         stop_at::seek,
                         stop_at::position,
                         stop_at::short_read,
                         stop_at::read);
    CAPTURE(static_cast<int>(obs.point));
    if (obs.point == stop_at::start) obs.stop.request_stop();
    // A later size check must not replace cancellation.
    if (obs.point == stop_at::position) p.env.limits.max_manifest_file_bytes = 0;
    try {
      run();
      FAIL("stop ignored");
    } catch (std::system_error const& e) {
      REQUIRE(e.code() == std::errc::operation_canceled);
    }
    REQUIRE(obs.stop.stop_requested());
    CHECK_FALSE(obs.io_after_stop);
    planner reopened;
    REQUIRE(reopened.run()->snapshot_id == 2);
  }
  SECTION("a failed read keeps its error even when it also requests stop")
  {
    obs.point = stop_at::failed_read;
    REQUIRE_THROWS_WITH(run(), Catch::Matchers::ContainsSubstring("manifest read failed"));
    CHECK(obs.stop.stop_requested());
    CHECK_FALSE(obs.io_after_stop);
  }
  SECTION("delayed consumer")
  {
    auto plan = run();
    REQUIRE_FALSE(modules.expired());
    REQUIRE_FALSE(obs.retired_with_modules);
    REQUIRE(plan->splits.at(0).files.size() == 2);
  }
  CHECK(obs.retired_with_modules);
  CHECK(modules.expired());
  CHECK(p.retained.expired());
}

}  // namespace

TEST_CASE("Paimon preserves corrupt input failures through later refusals and reopens",
          "[paimon_append_plan]")
{
  sirius::test::scoped_temp_directory temp;
  planning_observation obs;
  planner p;
  auto copy = fs::path(temp.directory) / "test.db" / "append_basic";
  fs::create_directories(copy);
  fs::copy(p.root, copy, fs::copy_options::recursive);
  p.metadata.path   = copy.string();
  auto hard_failure = [&]() -> std::string {
    try {
      p.run();
    } catch (paimon_planning_error const& e) {
      FAIL("routing refusal replaced I/O failure: " << e.what());
    } catch (std::runtime_error const& e) {
      REQUIRE(p.retained.expired());
      return e.what();
    }
    FAIL("invalid plan accepted");
  };
  SECTION("evolved table")
  {
    fs::copy_file(copy / "schema/schema-0", copy / "schema/schema-1");
    refuses(paimon_refusal::unsupported, [&] { p.run(); });
    REQUIRE(p.retained.expired());
  }
  SECTION("truncated snapshot")
  {
    std::ofstream(copy / "snapshot/snapshot-2") << "{";
    auto failure = hard_failure();
    REQUIRE_FALSE(failure.empty());
  }
  SECTION("repeated stored keys cannot mask missing field types or options")
  {
    using replacement = std::pair<std::string, std::string>;
    auto [from, to]   = GENERATE(replacement{R"("type": "BIGINT NOT NULL")", R"("id": 0)"},
                               replacement{R"("bucket": "-1")", R"("file.format": "parquet")"});
    CAPTURE(from);
    auto stored = p.metadata.schema_json;
    auto pos    = stored.find(from);
    REQUIRE(pos != std::string::npos);
    stored.replace(pos, from.size(), to);
    std::ofstream(copy / "schema/schema-0") << stored;
    auto failure = hard_failure();
    CHECK_THAT(failure, Catch::Matchers::ContainsSubstring("Duplicate Paimon key"));
  }
  SECTION("truncated stored schema")
  {
    std::ofstream(copy / "schema/schema-0") << "{";
    auto failure = hard_failure();
    REQUIRE_FALSE(failure.empty());
  }
  auto const list = copy / "manifest/manifest-list-5a10e6e2-e185-4a19-81c4-a73cd717c9e9-0";
  SECTION("a broken Avro sync marker is a read failure")
  {
    std::fstream file(list, std::ios::binary | std::ios::in | std::ios::out);
    file.seekg(-1, std::ios::end);
    auto last = file.get();
    REQUIRE(last != EOF);
    file.seekp(-1, std::ios::end);
    file.put(static_cast<char>(last ^ 1));
    file.close();
    REQUIRE(file.good());
    CHECK_THAT(hard_failure(), Catch::Matchers::ContainsSubstring("Avro sync marker"));
  }
  SECTION("a manifest that grows after the read cannot be decoded")
  {
    obs.after_read = [&] {
      std::ofstream out(list, std::ios::binary | std::ios::app);
      out.put('!');
      out.close();
      REQUIRE(out.good());
    };
    auto local       = p.env.filesystem;
    p.env.filesystem = std::make_shared<observed_filesystem>(p.env, obs);
    auto error       = hard_failure();
    p.env.filesystem = std::move(local);
    CHECK_THAT(error, Catch::Matchers::ContainsSubstring("metadata size changed"));
  }
  SECTION("a streaming Zstd frame is charged at its output bound")
  {
    std::ifstream in(list, std::ios::binary);
    std::string data{std::istreambuf_iterator<char>(in), {}};
    // Replace the single-segment descriptor and one-byte size with a
    // streaming descriptor and a 1 KiB window. The compressed bytes are unchanged.
    auto pos = data.find("\x28\xb5\x2f\xfd\x20\x54");
    REQUIRE(pos != std::string::npos);
    data[pos + 4] = data[pos + 5] = 0;
    std::ofstream(list, std::ios::binary) << data;
    p.env.limits.max_block_decompressed_bytes = 1023;
    refuses(paimon_refusal::limit, [&] { p.run(); });
    CHECK(p.retained.expired());
    p.env.limits.max_block_decompressed_bytes = 1024;
    REQUIRE(p.run()->snapshot_id == 2);
  }
  SECTION("a renamed list still consumes the list allowance")
  {
    auto snapshot = copy / "snapshot/snapshot-2";
    std::ifstream input(snapshot);
    std::string data{std::istreambuf_iterator<char>(input), {}};
    auto name = list.filename().string();
    auto pos  = data.find(name);
    REQUIRE(pos != std::string::npos);
    data.replace(pos, name.size(), "manifest-renamed");
    std::ofstream(snapshot) << data;
    fs::rename(list, list.parent_path() / "manifest-renamed");
    REQUIRE(p.run()->snapshot_id == 2);
    p.env.limits.max_manifest_list_rows = 1;
    refuses(paimon_refusal::limit, [&] { p.run(); });
    CHECK(p.retained.expired());
    p.env.limits.max_manifest_list_rows = 2;
  }
  SECTION("first list cannot decode and the second exceeds the byte limit")
  {
    std::ifstream in(list, std::ios::binary);
    std::string data{std::istreambuf_iterator<char>(in), {}};
    auto pos = data.find("ManifestFileMeta");
    REQUIRE(pos != std::string::npos);
    data[pos] = '!';  // Invalid Avro name. Container framing and counts remain intact.
    std::ofstream(list, std::ios::binary) << data;
    auto first                      = hard_failure();
    p.env.limits.max_manifest_bytes = data.size();
    auto second                     = hard_failure();
    REQUIRE(second == first);
  }
  p.metadata.path                 = p.root.string();
  p.env.limits.max_manifest_bytes = 16384;
  REQUIRE(p.run()->snapshot_id == 2);
}
