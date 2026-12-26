// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "catch.hpp"
#include "op/scan/paimon/paimon_append_plan.hpp"
#include "op/scan/paimon/paimon_query_budget.hpp"
#include "scan/paimon_plan_test_helpers.hpp"
#include "scan_manager/preparation_fixture.hpp"
#include "sirius/exception.hpp"

#include <algorithm>
#include <array>
#include <barrier>
#include <chrono>
#include <stop_token>
#include <system_error>
#include <thread>
#include <utility>
#include <vector>

namespace {
using namespace sirius::op::scan;
using namespace sirius::op::scan::paimon_plan_test;

TEST_CASE("Paimon budget coordinator parks and resumes pressured scans", "[paimon_append_plan]")
{
  constexpr uint64_t pool = 8 << 20;
  using budget            = paimon_query_budget;
  std::vector<budget::scan_limit> limits{{pool, 6, 8}, {pool, 6, 8}};
  budget::device_limits device{20, 20, 28, UINT64_MAX, 20};
  std::array<budget::plan_limit, 2> bounds{{{6, 8, 12, 2}, {6, 8, 12, 2}}};
  refuses(paimon_refusal::limit, [&] { budget(2 * pool - 1, device, limits); });
  refuses(paimon_refusal::limit,
          [&] { budget(UINT64_MAX, device, {{UINT64_MAX, 1, 1}, {1, 1, 1}}); });

  budget query(2 * pool + 16, device, limits);
  REQUIRE(query.host_request(0) == 2 * pool + 16);
  REQUIRE(query.host_request(1) == 0);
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
            [&, slot](auto grant) {
              admission = std::move(grant);
              plan      = scan.run();
              query.register_plan(slot, bounds[slot]);
            },
            [&]() noexcept {
              query.cancel();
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
    query = budget(provider.grant_bytes, device, limits);
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    CHECK(provider.seen->requests == 2);
    REQUIRE(probe);
    REQUIRE(build);
    CHECK(provider.outstanding() == 1);
  };
  auto admit_bound = [&] {
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    query.bind_wakeup(sm::preparation_wakeup{gate});
  };
  constexpr uint64_t scratch = 64;
  auto bind_parallel         = [&](size_t live = SIZE_MAX) {
    sm::preparation_ledger ledger(provider);
    std::array env{sm::scan_envelope{{}, {query.host_request(0)}, true}};
    REQUIRE(ledger.admit(env, host).deferred);
    query.prepare(ledger);
    auto left  = query.reserve_pool(0, pool);
    auto right = query.reserve_pool(1, pool);
    query.bind_wakeup(sm::preparation_wakeup{gate});
    for (size_t i : {0, 1})
      query.register_plan(i, {6, 8, 12, 2, 0, scratch, true, i == 0}, i == 0 ? live : SIZE_MAX);
    return std::pair{left, right};
  };
  SECTION("The consumer takes the first batch before execution unblocks the next claim")
  {
    namespace pt      = sirius::test::preparation;
    using coordinator = sm::preparation_coordinator;
    bounds[0].window  = 1;
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    auto out = std::make_shared<pt::sink>();
    std::array<std::shared_ptr<void const>, 2> live;
    int next   = 0;
    bool taken = false, parked = false, started = false;
    pt::fixture f(1, 4, sm::k_interrupt_check_interval, sm::preparation_options{1, 4, 4, 1});
    f.source(
      std::make_shared<pt::accumulator>(1),
      out,
      [&]() -> coordinator::claim_result {
        if (next == 2) return sm::preparation_exhausted{};
        live[next] = query.reserve_group(0, 4, 4);
        if (!live[next]) {
          if (taken) parked = true;
          return sm::preparation_pending{};
        }
        return coordinator::job{[id = next++] { return std::make_unique<pt::tagged>(id); }, {}};
      },
      {},
      [query](auto wake) { query.bind_wakeup(std::move(wake)); });
    f.coordinator.before_control_wait_for_testing([&] {
      if (!taken && out->count() == 1) {
        out->consume();
        taken = true;
      } else if (parked && !started) {
        started = true;
        budget::notify_started(live[0]);
      }
    });
    auto guard = f.shutdown_guard();
    f.start();
    REQUIRE(out->await_closed());
    f.finish();
    CHECK_FALSE(f.completion.has_error());
    CHECK(taken);
    CHECK(parked);
    CHECK(started);
    REQUIRE(live[0]);
    REQUIRE(live[1]);
    CHECK(out->published == std::vector<int>{0, 1});
    budget::notify_finished(live[0]);
  }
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
  SECTION("Normal early completion stops planning without interrupting the query")
  {
    namespace pt      = sirius::test::preparation;
    using coordinator = sm::preparation_coordinator;
    auto out          = std::make_shared<pt::sink>();
    pt::fixture f(1);
    auto entered = f.make_hold();
    f.source(std::make_shared<pt::accumulator>(1),
             out,
             [&, sent = false]() mutable -> coordinator::claim_result {
               if (std::exchange(sent, true)) return sm::preparation_exhausted{};
               return coordinator::job{
                 [&](sm::preparation_stop_token stop) -> std::unique_ptr<pt::tagged> {
                   entered->wait();
                   plan_paimon_append(a.metadata, {0}, a.env, stop);
                   throw std::logic_error("normal EOS did not stop planning");
                 }};
             });
    auto guard = f.shutdown_guard();
    f.start();
    REQUIRE(entered->await());
    f.coordinator.request_stop(sm::stop_reason::normal_eos);
    entered->release();
    f.finish();
    CHECK_FALSE(f.completion.has_error());
    CHECK(out->published.empty());
    CHECK(out->close_calls == 1);
    CHECK(f.coordinator.snapshot().phase == coordinator::lifecycle::quiescent);
    CHECK(provider.outstanding() == 0);
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    REQUIRE(probe);
    REQUIRE(build);
  }
  SECTION("The coordinator preserves actual split boundaries under count and byte pressure")
  {
    namespace pt      = sirius::test::preparation;
    using coordinator = sm::preparation_coordinator;
    bool count        = GENERATE(false, true);
    CAPTURE(count);
    a.metadata.options = {{"source.split.target-size", "1"}, {"source.split.open-file-cost", "1"}};
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    auto runtime = admission->consume();
    REQUIRE(probe->splits.size() == 2);
    CHECK(probe->admission == option_route);
    CHECK(probe->raw_splits.size() == (option_route == paimon_split_decision::raw ? 2u : 0u));
    CHECK(build->admission == planned);
    REQUIRE(build->splits.size() == 1);
    REQUIRE(build->splits.front().files.size() == 2);
    std::array names{"data-d4e61164-1465-4a7e-9d93-a24709c43615-0.parquet",
                     "data-0e37a213-7502-41ca-a735-1ce737074985-0.parquet"};
    for (size_t i = 0; i < 2; ++i) {
      auto const& split = probe->splits[i];
      REQUIRE(split.files.size() == 1);
      CHECK(split.admission == probe->admission);
      CHECK(bool(probe->descriptor(i)) == (option_route == paimon_split_decision::raw));
      CHECK(split.files[0].path == (a.root / "bucket-0" / names[i]).string());
      CHECK(split.files[0].path == build->splits[0].files[i].path);
    }
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto running = query.reserve_group(0, 1, 1);
    budget::notify_started(running);
    auto out       = std::make_shared<pt::sink>();
    size_t next    = 0;
    bool pressured = false, observed = false;
    pt::fixture f(
      2, 4, sm::k_interrupt_check_interval, sm::preparation_options{count ? 1u : 2u, 4, 2, 1});
    auto first = f.make_hold();
    f.source(
      std::make_shared<pt::accumulator>(1),
      out,
      [&, first]() -> coordinator::claim_result {
        if (next == probe->splits.size()) return sm::preparation_exhausted{};
        auto claim = query.reserve_group(0, count ? 3 : 6, count ? 4 : 8);
        if (!claim) {
          pressured = true;
          return sm::preparation_pending{};
        }
        return coordinator::job{
          [first, claim = std::move(claim), index = next++, plan = probe] {
            if (!index) first->wait();
            auto const& file = plan->splits.at(index).files.front();
            return std::make_unique<pt::tagged>(int(10 * index + file.row_count));
          },
          {}};
      },
      {},
      [query](auto wake) { query.bind_wakeup(std::move(wake)); });
    f.coordinator.before_control_wait_for_testing([&, first] {
      if (!next || observed || (!count && !pressured)) return;
      observed = next == 1;
      first->release();
    });
    f.start();
    REQUIRE(out->await_closed());
    f.finish();
    CHECK(observed);
    CHECK(pressured == !count);
    CHECK_FALSE(f.completion.has_error());
    CHECK(f.coordinator.snapshot().jobs_peak == (count ? 1 : 2));
    std::sort(out->published.begin(), out->published.end());
    CHECK(out->published == std::vector<int>{3, 11});
    CHECK(out->close_calls == 1);
    budget::notify_finished(running);
    running.reset();
    CHECK(runtime->permits_in_flight() == 0);
    runtime->close();
    runtime.reset();
    probe.reset();
    build.reset();
    CHECK(provider.outstanding() == 0);
  }
  SECTION("The coordinator parks a pressured scan without starving its peer")
  {
    namespace pt      = sirius::test::preparation;
    using coordinator = sm::preparation_coordinator;
    enum class outcome { success, cancel, fail };
    auto result = GENERATE(outcome::success, outcome::cancel, outcome::fail);
    bool cancel = result == outcome::cancel;
    bool fail   = result == outcome::fail;
    CAPTURE(cancel, fail);
    if (fail) requests[1].envelope.units.emplace_back();
    REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
    REQUIRE(admission);
    auto runtime = admission->consume();
    REQUIRE(probe);
    REQUIRE(build);
    std::weak_ptr<paimon_append_plan const> bound = probe;
    REQUIRE(probe->admission == planned);
    REQUIRE(build->admission == planned);

    std::array outputs{std::make_shared<pt::sink>(), std::make_shared<pt::sink>()};
    bool parked = false, blocked = false;
    sm::preparation_stop_token peer_stop;
    std::shared_ptr<void const> held;
    pt::fixture f(1);
    for (size_t slot = 0; slot < outputs.size(); ++slot) {
      f.source(
        std::make_shared<pt::accumulator>(1),
        outputs[slot],
        [query, slot, &peer_stop, &blocked, &runtime, fail, sent = false]() mutable
          -> coordinator::claim_result {
          if (sent) return sm::preparation_exhausted{};
          auto claim = query.reserve_group(slot, 6, 8);
          if (!claim) {
            if (slot == 0) blocked = true;
            return sm::preparation_pending{};
          }
          sent = true;
          return coordinator::job{[claim = std::move(claim), slot, &peer_stop, &runtime, fail](
                                    sm::preparation_stop_token stop) {
            if (!claim) throw std::logic_error("Missing Paimon group claim");
            if (slot == 1) peer_stop = stop;
            if (fail && slot == 1) {
              auto permit = runtime->try_acquire_unit({1, 0}, 0);
              if (!permit || runtime->permits_in_flight() != 1 || runtime->tracked_units() != 1)
                throw std::logic_error("Missing Paimon consumer permit");
              runtime->retire_unit({1, 0});
              throw std::runtime_error("Paimon consumer failed with live claim");
            }
            return std::make_unique<pt::tagged>(static_cast<int>(slot));
          }};
        },
        {},
        [query](auto wake) { query.bind_wakeup(std::move(wake)); });
    }
    held = query.reserve_group(0, 6, 8);
    REQUIRE(held);
    f.coordinator.before_control_wait_for_testing([&] {
      if (fail || !outputs[1]->closed || std::exchange(parked, true)) return;
      if (cancel)
        f.coordinator.request_stop(sm::stop_reason::user_cancel);
      else
        held.reset();
    });
    f.start();
    REQUIRE(outputs[0]->await_closed());
    f.finish();
    CHECK(blocked);
    CHECK(parked == !fail);
    CHECK(f.coordinator.snapshot().phase == coordinator::lifecycle::quiescent);
    if (!fail) CHECK(outputs[1]->published == std::vector<int>{1});
    if (fail) {
      auto error = f.completion.terminal_error();
      REQUIRE(error);
      REQUIRE_THROWS_WITH(std::rethrow_exception(error), "Paimon consumer failed with live claim");
      CHECK(outputs[0]->published.empty());
      CHECK(outputs[1]->published.empty());
      CHECK(peer_stop.stop_requested());
      CHECK(peer_stop.reason() == sm::stop_reason::failure_induced);
      CHECK_THROWS_AS(query.reserve_group(1, 1, 1, peer_stop), std::system_error);
      CHECK(query.reserve_group(1, 6, 8));
    } else if (cancel) {
      auto error = f.completion.terminal_error();
      REQUIRE(error);
      CHECK_THROWS_AS(std::rethrow_exception(error), sirius::query_interrupted);
      CHECK_THROWS_AS(query.reserve_group(1, 1, 1, peer_stop), sirius::query_interrupted);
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
    CHECK(bound.expired());
    CHECK(provider.outstanding() == (cancel || fail ? 1 : 0));
    held.reset();
    if (cancel || fail) reopen();
  }
}
}  // namespace
