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
#include <typeinfo>
#include <utility>
#include <vector>

namespace {
using namespace sirius::op::scan;
using namespace sirius::op::scan::paimon_plan_test;

TEST_CASE("Paimon distinguishes statement floors regardless of the last registered scan",
          "[paimon_append_plan]")
{
  namespace sm = sirius::scan_manager;
  using budget = paimon_query_budget;
  enum class outcome { exact, host, strict, unit, window, zero_live, cancelled };
  auto scenario   = GENERATE(outcome::exact,
                           outcome::host,
                           outcome::strict,
                           outcome::unit,
                           outcome::window,
                           outcome::zero_live,
                           outcome::cancelled);
  bool reverse    = GENERATE(false, true);
  bool empty_last = GENERATE(false, true);
  CAPTURE(static_cast<int>(scenario), reverse, empty_last);
  // Two live pools of 1, HOST floors of 4 + 6, device floors of 3 + 5.
  // Registration refunds the unused third pool even when it registers last.
  uint64_t const host   = 12 - (scenario == outcome::host);
  uint64_t const strict = 8 - (scenario == outcome::strict);
  sm::test::test_reservation_provider provider;
  provider.grant_bytes = host;
  {
    budget query(host, {8, 8, 8, strict, 8}, {{1, 4, 3}, {1, 6, 5}, {1, 1, 1}});
    sm::preparation_ledger ledger(provider);
    std::array envelope{sm::scan_envelope{{}, {host}, true}};
    REQUIRE(ledger.admit(envelope, sm::memory_space_id(cucascade::memory::Tier::HOST, 0)).deferred);
    query.prepare(ledger);
    auto a = query.reserve_pool(0, 1);
    auto b = query.reserve_pool(1, 1);
    std::array<budget::plan_limit, 2> limits{{{4, 3, 4, 1}, {6, 5, 6, 1}}};
    size_t const first = reverse ? 1 : 0;
    if (!empty_last) query.register_plan(2, {});
    query.register_plan(first, limits[first]);
    auto& last = limits[1 - first];
    if (scenario == outcome::unit) ++last.max_g;
    if (scenario == outcome::window) last.window = 0;
    if (scenario == outcome::cancelled) query.cancel();
    auto finish = [&] {
      query.register_plan(1 - first, last, scenario == outcome::zero_live ? 0 : SIZE_MAX);
      if (empty_last) query.register_plan(2, {});
    };
    if (scenario == outcome::exact) {
      finish();
      query.require_ready();
      CHECK(query.available(0).host_bytes == 4);
      CHECK(query.available(1).device_bytes == 5);
      try {
        query.reserve_group(0, 5, 3);
        FAIL("Expected an execution bound violation");
      } catch (paimon_planning_error const& e) {
        CHECK(typeid(e) == typeid(paimon_planning_error));
        CHECK(e.reason == paimon_refusal::limit);
      }
    } else {
      if (scenario == outcome::window) {
        REQUIRE_THROWS_AS(finish(), std::logic_error);
      } else if (scenario == outcome::cancelled) {
        REQUIRE_THROWS_AS(finish(), std::system_error);
      } else {
        try {
          finish();
          FAIL("Expected a limit refusal");
        } catch (paimon_query_floor_error const& e) {
          REQUIRE((scenario == outcome::host || scenario == outcome::strict));
          CHECK(e.reason == paimon_refusal::limit);
          auto const* diagnostic = scenario == outcome::strict
                                     ? "Paimon floors exceed query limit"
                                     : "Cannot protect Paimon scan progress: required_host_bytes=6 "
                                       "available_host_bytes=5";
          CHECK(std::string(e.what()) == diagnostic);
        } catch (paimon_capacity_error const& e) {
          REQUIRE(scenario == outcome::unit);
          CHECK(e.reason == paimon_refusal::limit);
          CHECK(std::string(e.what()) == "Paimon unit exceeds scan limit");
        } catch (paimon_planning_error const& e) {
          REQUIRE(scenario == outcome::zero_live);
          CHECK(typeid(e) == typeid(paimon_planning_error));
          CHECK(e.reason == paimon_refusal::limit);
          CHECK(std::string(e.what()) == "Zero Paimon live group limit");
        }
      }
      REQUIRE_THROWS_AS(query.require_ready(), std::system_error);
    }
  }
  CHECK(provider.outstanding() == 0);
}

TEST_CASE("Paimon protects unreturned scan pools during layout construction",
          "[paimon_append_plan]")
{
  namespace sm = sirius::scan_manager;
  using budget = paimon_query_budget;
  // Both pools shrink from 8 to 4. The larger layout can use 20 when
  // built first, or 22 after its peer returns 4 and retains 2. The
  // original zero-layout control leaves 24. Neither may borrow future refunds.
  bool const large_first = GENERATE(false, true);
  uint64_t const small   = GENERATE(0, 2);
  uint64_t const peak    = GENERATE(20, 21, 22, 23, 24, 25);
  CAPTURE(large_first, small, peak);
  bool const fits         = peak <= (large_first ? 20 : 24 - small);
  constexpr uint64_t host = 32;
  sm::test::test_reservation_provider provider;
  provider.grant_bytes = host;
  std::array<std::shared_ptr<void const>, 2> layouts;
  {
    sm::preparation_ledger ledger(provider);
    std::array envelope{sm::scan_envelope{{}, {host}, true}};
    REQUIRE(ledger.admit(envelope, sm::memory_space_id(cucascade::memory::Tier::HOST, 0)).deferred);
    budget query(host, {16, 16, 16, 16, 16}, {{8, 16, 16}, {8, 16, 16}});
    query.prepare(ledger);
    std::array<std::shared_ptr<void>, 2> pools;
    auto bind = [&](size_t slot) {
      pools[slot] = query.reserve_pool(slot, 8);
      query.shrink_pool(slot, 4);
      auto bytes = slot ? peak : small;
      if (bytes) layouts[slot] = query.reserve_resident(slot, bytes);
      query.register_plan(slot, {8, 1, 8, 1, slot ? 6 : small});
    };
    auto both = [&] {
      bind(large_first ? 1 : 0);
      bind(large_first ? 0 : 1);
    };
    if (fits) {
      both();
      query.require_ready();
      auto gate = std::make_shared<sm::preparation_gate>();
      query.bind_wakeup(sm::preparation_wakeup{gate});
      auto a = query.reserve_group(0, 8, 1);
      auto b = query.reserve_group(1, 8, 1);
      REQUIRE(a);
      REQUIRE(b);
      budget::notify_started(a);
      budget::notify_started(b);
      // Both groups are live. Only the layout's scratch has returned.
      auto const spare = host - 2 * 4 - 6 - small - 2 * 8;
      CHECK(query.available(0).host_bytes == spare);
      CHECK(query.available(1).host_bytes == spare);
      query.cancel();
      budget::notify_finished(a);
      budget::notify_finished(b);
    } else {
      try {
        both();
        FAIL("Expected a layout capacity refusal");
      } catch (paimon_capacity_error const& e) {
        CHECK(e.reason == paimon_refusal::limit);
        CHECK(std::string(e.what()) == "Paimon layout peak exceeds host grant");
      }
      query.cancel();
    }
    REQUIRE_THROWS_AS(query.require_ready(), std::system_error);
    REQUIRE_THROWS_AS(query.reserve_group(0, 1, 1), std::system_error);
  }
  CHECK(provider.outstanding() == ((!large_first && small) || fits ? 1 : 0));
  layouts = {};
  CHECK(provider.outstanding() == 0);
}

TEST_CASE("Paimon trims only unreachable HOST credit after the final binding",
          "[paimon_append_plan]")
{
  namespace sm       = sirius::scan_manager;
  using budget       = paimon_query_budget;
  auto const reverse = GENERATE(false, true);
  auto const proven  = GENERATE(false, true);
  CAPTURE(reverse, proven);
  sm::test::test_reservation_provider provider;
  provider.grant_bytes = 100;
  budget query(100, {80, 40, 80, 40, 40}, {{8, 60, 40}, {8, 60, 40}, {8, 60, 40}});
  sm::preparation_ledger ledger(provider);
  std::array envelope{sm::scan_envelope{{}, {100}, true}};
  REQUIRE(ledger.admit(envelope, sm::memory_space_id(cucascade::memory::Tier::HOST, 0)).deferred);
  query.prepare(ledger);
  auto a = query.reserve_pool(0, 8);
  query.shrink_pool(0, 2);
  auto layout = query.reserve_resident(0, 6);
  auto b      = query.reserve_pool(1, 8);
  budget::plan_limit raw{4, 10, 60, 2, 3};
  budget::plan_limit dv{2, 9, 60, 2, 0, 5};
  raw.device_per_host = 2;
  dv.device_per_host  = proven ? 4 : 0;
  if (reverse) query.register_plan(2, {});
  query.register_plan(1, dv);
  CHECK_FALSE(query.tighten_host_after_bind());
  query.register_plan(0, raw);
  if (!reverse) query.register_plan(2, {});
  auto target = query.tighten_host_after_bind();
  // Pools 2+8, layout 3, floors 4+2. Private excess 5-4 and 3-2,
  // plus ceil((40-10-9)/2) shared. An unknown ratio vetoes the trim.
  if (proven) {
    REQUIRE(target);
    CHECK(*target == 32);
  } else {
    CHECK_FALSE(target);
  }
  CHECK_FALSE(query.tighten_host_after_bind());
  CHECK(query.host_request(0) == 100);
  auto gate = std::make_shared<sm::preparation_gate>();
  query.bind_wakeup(sm::preparation_wakeup{gate});
  CHECK_THROWS_AS(query.reserve_group(0, 4, 7), std::logic_error);
  auto first = query.reserve_group(0, 4, 8);
  REQUIRE(first);
  budget::notify_started(first);
  CHECK(query.available(0).host_bytes == (proven ? 13 : 60));
  // A packed group larger than a singleton may borrow the shared device balance.
  // With proven ratios, 4 HOST bytes remain against a recomputed need of 3.
  // Only the live-group guard prevents a second trim before retirement.
  auto packed = query.reserve_group(0, 9, 22);
  REQUIRE(packed);
  auto peer = query.reserve_group(1, 2, 9, {}, 5);
  REQUIRE(peer);
  budget::notify_prepared(peer);
  budget::notify_started(packed);
  budget::notify_finished(packed);
  CHECK(query.available(0).device_bytes == 1);
  CHECK_FALSE(query.tighten_host_after_bind());
  packed.reset();
  CHECK(query.available(0).device_bytes == 23);
  CHECK(query.available(0).host_bytes == (proven ? 13 : 60));
  query.cancel();
  CHECK_THROWS_AS(query.tighten_host_after_bind(), std::system_error);
}

TEST_CASE("Paimon HOST trimming handles empty plans and overflowing device floor sums",
          "[paimon_append_plan]")
{
  namespace sm = sirius::scan_manager;
  using budget = paimon_query_budget;
  sm::test::test_reservation_provider provider;
  provider.grant_bytes = 8;
  sm::preparation_ledger ledger(provider);
  std::array envelope{sm::scan_envelope{{}, {8}, true}};
  REQUIRE(ledger.admit(envelope, sm::memory_space_id(cucascade::memory::Tier::HOST, 0)).deferred);
  constexpr auto top = UINT64_MAX;
  budget query(8, {top, top, top, top, top}, {{1, 8, top}, {1, 8, top}});
  query.prepare(ledger);
  auto a = query.reserve_pool(0, 1);
  SECTION("An opened empty plan still holds its pool")
  {
    query.register_plan(0, {});
    query.register_plan(1, {});
    CHECK(query.tighten_host_after_bind() == 1);
  }
  SECTION("Two independent device floors need not fit their sum in uint64_t")
  {
    auto b = query.reserve_pool(1, 1);
    budget::plan_limit bounds{1, top, 8, 1};
    bounds.device_per_host = GENERATE(uint64_t{1}, UINT64_MAX);
    query.register_plan(0, bounds);
    query.register_plan(1, bounds);
    auto target = query.tighten_host_after_bind();
    if (bounds.device_per_host == 1) {
      CHECK_FALSE(target);
    } else {
      CHECK(target == 4);
    }
  }
}

TEST_CASE("Paimon protects progress and shares spare capacity across two scans",
          "[paimon_append_plan]")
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
  SECTION("A plan may only tighten its own live limit through final retirement")
  {
    bool tighter_at_bind      = GENERATE(false, true);
    limits[0].max_live_groups = tighter_at_bind ? 2 : 1;
    query                     = budget(provider.grant_bytes, device, limits);
    auto pools                = bind_parallel(tighter_at_bind ? 1 : 2);
    auto first                = query.reserve_group(0, 1, 1);
    REQUIRE(first);
    budget::notify_started(first);
    CHECK(query.available(0).window == 0);
    REQUIRE_FALSE(query.reserve_group(0, 1, 1));
    auto peer = query.reserve_group(1, 1, 1);
    REQUIRE(peer);
    REQUIRE(query.reserve_group(1, 1, 1));
    budget::notify_finished(first);
    CHECK(query.available(0).window == 0);
    CHECK(gate->wake_generation == 0);
    first.reset();
    CHECK(gate->wake_generation == 1);
    REQUIRE(query.reserve_group(0, 1, 1));
  }
  SECTION("Zero live slots fail before publication, including empty plans")
  {
    refuses(paimon_refusal::limit, [&] { query.register_plan(0, {}, 0); });
    CHECK_THROWS_AS(query.require_ready(), std::system_error);
  }
  SECTION("A smaller retry consumes the pending registration without a wake")
  {
    auto pools = bind_parallel();
    auto first = query.reserve_group(0, 5, 8);
    REQUIRE(first);
    auto room = query.available(0);
    REQUIRE(room.device_bytes > 0);
    REQUIRE(room.device_bytes < 8);
    REQUIRE_FALSE(query.reserve_group(0, 1, 8));
    std::this_thread::sleep_for(std::chrono::milliseconds(1));
    auto wait = query.statistics(0).wait_ns;
    CHECK(wait > 0);
    CHECK(query.statistics(0).wait_ns >= wait);
    auto smaller = query.reserve_group(0, 1, room.device_bytes);
    REQUIRE(smaller);
    smaller.reset();
    CHECK(query.statistics(0).wait_ns >= wait);
    CHECK(query.statistics(0).wake_count == 0);
    CHECK(gate->wake_generation == 0);
  }
  SECTION("Simultaneous scans compete for a single query permit before GPU execution")
  {
    query      = budget(provider.grant_bytes, device, limits, 1);
    auto pools = bind_parallel();
    std::array<std::shared_ptr<void const>, 2> leases;
    std::barrier start(2);
    auto compete = [&](size_t i) {
      start.arrive_and_wait();
      leases[i] = query.reserve_group(i, 1, 1, {}, 1);
    };
    {
      std::jthread worker(compete, 0);
      compete(1);
    }
    REQUIRE(bool(leases[0]) != bool(leases[1]));
    auto winner = leases[0] ? 0u : 1u;
    CHECK(query.available(1 - winner).window == 1);
    CHECK(query.available(1 - winner).dv_bytes == 0);
    query.cancel();
    CHECK(gate->wake_generation == 1);
    budget::notify_prepared(leases[winner]);
    CHECK(gate->wake_generation == 1);
    CHECK_THROWS_AS(query.reserve_group(1 - winner, 1, 1, {}, 1), std::system_error);
  }
  SECTION("One query DV permit is shared across scans until preparation ends")
  {
    query      = budget(provider.grant_bytes, device, limits, 1);
    auto pools = bind_parallel();
    auto claim = [&](size_t i) { return query.reserve_group(i, 1, 1, {}, 1); };
    auto first = claim(0);
    REQUIRE(first);
    CHECK_FALSE(claim(1));
    CHECK(query.available(1).dv_bytes == 0);
    auto unmasked = query.reserve_group(1, 1, 1);
    REQUIRE(unmasked);
    CHECK(gate->wake_generation == 0);
    budget::notify_prepared(first);
    REQUIRE(gate->wake_generation == 1);
    auto second = claim(1);
    REQUIRE(second);
    REQUIRE_FALSE(claim(0));
    second.reset();
    CHECK(gate->wake_generation == 2);
    auto again = claim(0);
    REQUIRE(again);
    REQUIRE_FALSE(claim(1));
    budget::notify_started(again);
    CHECK(gate->wake_generation == 3);
    REQUIRE(claim(1));
    CHECK(query.statistics(0).peak_query_dv_jobs == 1);
  }
  SECTION("Parallel preparation reserves all axes or waits for the same gate")
  {
    auto [left, right] = bind_parallel();
    auto claim         = [&](size_t i) { return query.reserve_group(i, 4, 6, {}, scratch); };
    refuses(paimon_refusal::limit, [&] { query.reserve_group(0, 1, 1, {}, scratch + 1); });
    CHECK(query.statistics(0).pending_count == 0);
    auto first = claim(0);
    REQUIRE(first);
    auto room = query.available(0);
    REQUIRE(room.window == 1);
    REQUIRE(room.host_bytes >= 4);
    REQUIRE(room.device_bytes >= 6);
    CHECK(room.dv_bytes == 0);
    CHECK_FALSE(claim(0));
    CHECK(query.available(0).host_bytes == room.host_bytes);
    CHECK(query.available(0).device_bytes == room.device_bytes);
    auto peer = query.reserve_group(1, 6, 8, {}, scratch);
    REQUIRE(peer);
    CHECK(query.statistics(0).peak_query_dv_jobs == 2);
    CHECK(query.statistics(1).peak_live == 0);
    CHECK(gate->wake_generation == 0);
    budget::notify_prepared(first);
    CHECK(gate->wake_generation == 1);
    CHECK(query.available(0).dv_bytes == scratch);

    std::array<std::shared_ptr<void const>, 2> next;
    std::barrier start(2);
    auto compete = [&](size_t i) {
      start.arrive_and_wait();
      next[i] = claim(0);
    };
    {
      std::jthread worker(compete, 0);
      compete(1);
    }
    REQUIRE(bool(next[0]) != bool(next[1]));
    auto winner = std::move(next[next[0] ? 0 : 1]);
    budget::notify_prepared(first);
    CHECK(gate->wake_generation == 1);
    CHECK(query.available(0).window == 0);
    winner.reset();
    CHECK(gate->wake_generation == 2);
    CHECK(query.available(0).dv_bytes == scratch);
    auto retry = claim(0);
    REQUIRE(retry);
    budget::notify_started(retry);
    CHECK(query.available(0).dv_bytes == scratch);
    CHECK_FALSE(claim(0));
    CHECK(query.available(0).dv_bytes == scratch);
    budget::notify_finished(retry);
    CHECK(gate->wake_generation == 2);
    query.cancel();
    CHECK(gate->wake_generation == 3);
    CHECK_THROWS_AS(claim(0), std::system_error);
    auto stats = query.statistics(0);
    CHECK(stats.pending_count == 3);
    CHECK(stats.retry_count == 2);
    CHECK(stats.wake_count == 3);
    CHECK(stats.peak_live == 2);
    CHECK(stats.peak_host_bytes == 8);
    CHECK(stats.peak_device_bytes == 12);
    CHECK(stats.peak_dv_bytes == scratch);
    CHECK(query.statistics(1).pending_count == 0);
    CHECK(query.statistics(1).wait_ns == 0);
    left.reset();
    right.reset();
    peer.reset();
    first.reset();
    CHECK(provider.outstanding() == 1);
    retry.reset();
    CHECK(provider.outstanding() == 0);
  }
  SECTION("Only complete actual bounds can authorize publication")
  {
    REQUIRE_THROWS_AS(query.require_ready(), std::logic_error);
    query.register_plan(0, {});
    REQUIRE_THROWS_AS(query.available(0), std::logic_error);
    REQUIRE_THROWS_AS(query.require_ready(), std::logic_error);
    query.register_plan(1, {});
    query.require_ready();
    CHECK(query.available(0).window == 0);
    REQUIRE_THROWS_AS(query.register_plan(1, {}), std::logic_error);
    REQUIRE_THROWS_AS(query.require_ready(), std::system_error);
  }
  SECTION("Actual floors must fit the grant and strict limits before publication")
  {
    uint64_t room      = 12;
    auto check_refusal = [&](char const* detail = nullptr) {
      provider.grant_bytes          = 2 * pool + room;
      query                         = budget(provider.grant_bytes, device, limits);
      requests[0].envelope.retained = {query.host_request(0)};
      auto bind = [&] { sm::prepare_statement_resources(provider, requests, host, 1); };
      if (bounds[1].window_host_bytes < 6)
        REQUIRE_THROWS_AS(bind(), std::logic_error);
      else
        refuses(paimon_refusal::limit, bind, detail);
      REQUIRE_THROWS_AS(query.require_ready(), std::system_error);
      CHECK(provider.outstanding() == 0);
    };
    struct floor_case {
      char const* name;
      char const* detail;
      int mode;
    };
    for (auto const& c :
         {floor_case{"Retained host floors", "required_host_bytes=6 available_host_bytes=5", 0},
          floor_case{"Single physical group", "unit exceeds scan limit", 1},
          floor_case{"Strict statement cap", nullptr, 2},
          floor_case{"Inconsistent window", nullptr, 3}}) {
      DYNAMIC_SECTION(c.name)
      {
        if (c.mode == 0) room = 11;
        if (c.mode == 1) device.hard = 7;
        if (c.mode == 2) device.strict = 15;
        if (c.mode == 3) bounds[1].window_host_bytes = 5;
        check_refusal(c.detail);
      }
    }
  }
  SECTION("Layout construction reserves the whole scan before any groups are claimed")
  {
    provider.grant_bytes          = 2 * pool + 12 + 64 + 1;
    query                         = budget(provider.grant_bytes, device, limits);
    requests[0].envelope.retained = {query.host_request(0)};
    std::shared_ptr<void const> layouts;
    bounds[0].resident_bytes = 64;
    requests[0].bind         = [&](auto grant) {
      admission = std::move(grant);
      probe     = a.run();
      layouts   = query.reserve_resident(0, 68);
      query.register_plan(0, bounds[0]);
    };
    admit_bound();
    auto first = query.reserve_group(0, 6, 8);
    REQUIRE(first);
    budget::notify_started(first);
    CHECK_FALSE(query.reserve_group(0, 2, 1));
    auto extra = query.reserve_group(0, 1, 1);
    REQUIRE(extra);
    extra.reset();
    CHECK_FALSE(query.reserve_group(0, 2, 1));
    CHECK(query.reserve_group(0, 1, 1));
    CHECK(query.reserve_group(1, 6, 8));
    query.cancel();
    budget::notify_finished(first);
    first.reset();
    probe.reset();
    build.reset();
    admission.reset();
    CHECK(provider.outstanding() == 1);
    layouts.reset();
    CHECK(provider.outstanding() == 0);
  }
  SECTION("Overlapping layout reservations cannot reuse the same host allowance")
  {
    std::shared_ptr<void const> held;
    auto original    = requests[0].bind;
    requests[0].bind = [&](auto grant) {
      admission = std::move(grant);
      probe     = a.run();
      build     = b.run();
      held      = query.reserve_resident(0, 10);
      query.reserve_resident(1, 7);
    };
    refuses(paimon_refusal::limit,
            [&] { sm::prepare_statement_resources(provider, requests, host, 1); });
    CHECK(provider.outstanding() == 1);
    REQUIRE_THROWS_AS(query.require_ready(), std::system_error);
    held.reset();
    CHECK(provider.outstanding() == 0);
    requests[0].bind = std::move(original);
    reopen();
  }
  SECTION("Cancellation during layout construction retains backing but forbids publication")
  {
    std::shared_ptr<void const> held;
    requests[0].bind = [&](auto grant) {
      admission = std::move(grant);
      probe     = a.run();
      held      = query.reserve_resident(0, 16);
      query.cancel();
      query.register_plan(0, {6, 8, 12, 2, 1});
    };
    REQUIRE_THROWS_AS(sm::prepare_statement_resources(provider, requests, host, 1),
                      std::system_error);
    CHECK(provider.outstanding() == 1);
    held.reset();
    CHECK(provider.outstanding() == 0);
  }
  SECTION("An underestimated or missing construction reservation cannot publish")
  {
    bounds[0].resident_bytes = 3;
    bool precharge           = GENERATE(false, true);
    requests[0].bind         = [&](auto grant) {
      admission = std::move(grant);
      probe     = a.run();
      auto held = precharge ? query.reserve_resident(0, 2) : nullptr;
      query.register_plan(0, bounds[0]);
    };
    REQUIRE_THROWS_AS(sm::prepare_statement_resources(provider, requests, host, 1),
                      std::logic_error);
    REQUIRE_THROWS_AS(query.require_ready(), std::system_error);
    CHECK(provider.outstanding() == 0);
  }
  SECTION("Soft pressure preserves each actual floor without permitting extra device debt")
  {
    struct pressure_case {
      char const* name;
      uint64_t budget::device_limits::* field;
      uint64_t value;
    };
    for (auto const& c :
         {pressure_case{"Share below the sum", &budget::device_limits::limit_share, 7},
          pressure_case{"Trigger below one group", &budget::device_limits::trigger, 3},
          pressure_case{"Stop at the sum", &budget::device_limits::stop, 8},
          pressure_case{"Strict cap at the sum", &budget::device_limits::strict, 8}}) {
      DYNAMIC_SECTION(c.name)
      {
        device.*(c.field) = c.value;
        bounds.fill({3, 4, 6, 2});
        provider.grant_bytes          = 2 * pool + 9;
        query                         = budget(provider.grant_bytes, device, limits);
        requests[0].envelope.retained = {query.host_request(0)};
        REQUIRE(sm::prepare_statement_resources(provider, requests, host, 1).deferred);
        query.require_ready();
        query.bind_wakeup(sm::preparation_wakeup{gate});
        auto first = query.reserve_group(0, 3, 4);
        REQUIRE(first);
        budget::notify_started(first);
        CHECK_FALSE(query.reserve_group(0, 1, 1));
        CHECK(query.reserve_group(1, 3, 4));
        CHECK(query.available(0).device_bytes == 0);
        CHECK(query.available(0).positions == 0);
        CHECK(query.available(1).host_bytes == 3);
        CHECK_FALSE(query.reserve_group(1, 4, 4));
        refuses(paimon_refusal::limit, [&] { query.reserve_group(1, 7, 4); });
      }
    }
  }
  SECTION("A one-byte short statement grant cannot expose a packing window")
  {
    --provider.grant_bytes;
    auto decision = sm::prepare_statement_resources(provider, requests, host, 1);
    CHECK_FALSE(decision.deferred);
    CHECK(decision.reason == sm::admission_reason::short_grant);
    CHECK_FALSE(probe);
    CHECK_FALSE(build);
    CHECK(provider.outstanding() == 0);
    REQUIRE_THROWS_AS(query.available(0), std::logic_error);
    ++provider.grant_bytes;
    reopen();
    CHECK(query.available(1).window == 1);
  }
  SECTION("Handle capacity is released only by the last owner of a group")
  {
    limits[0].max_live_groups = 0;
    refuses(paimon_refusal::limit, [&] { budget(provider.grant_bytes, device, limits); });
    bounds.fill({3, 4, 16, 2});
    device.trigger            = 32;
    limits[0].max_live_groups = 2;
    query                     = budget(provider.grant_bytes, device, limits);
    admit_bound();
    auto first = query.reserve_group(0, 1, 1);
    REQUIRE(first);
    budget::notify_started(first);
    CHECK(query.available(0).window == 1);
    CHECK(query.available(0).positions == 1);
    auto next = query.reserve_group(0, 1, 1);
    REQUIRE(next);
    CHECK(query.available(0).window == 0);
    CHECK(query.available(0).positions == 0);
    budget::notify_started(next);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    budget::notify_finished(first);
    auto last = first;
    first.reset();
    CHECK(query.available(0).window == 0);
    CHECK(query.available(0).positions == 0);
    CHECK(gate->wake_generation == 0);
    CHECK(query.reserve_group(1, 3, 4));
    last.reset();
    CHECK(gate->wake_generation == 1);
    CHECK(query.available(0).window == 1);
    CHECK(query.available(0).positions == 1);
    REQUIRE(query.reserve_group(0, 1, 1));
  }
  SECTION("Packing borrows only live surplus and rechecks stale hints at reservation")
  {
    limits.assign(2, {pool, 10, 12});
    bounds.fill({3, 4, 16, 2});
    device.trigger = 32;
    query          = budget(provider.grant_bytes, device, limits);
    admit_bound();
    auto room = [&](size_t index, uint64_t h, uint64_t g, size_t window, size_t positions) {
      auto actual = query.available(index);
      CHECK(actual.host_bytes == h);
      CHECK(actual.device_bytes == g);
      CHECK(actual.window == window);
      CHECK(actual.positions == positions);
    };
    room(0, 3, 4, 1, 1);
    auto left = query.reserve_group(0, 3, 4);
    REQUIRE(left);
    room(0, 0, 0, 0, 0);
    budget::notify_started(left);
    room(0, 10, 12, 2, 3);
    auto hint  = query.available(0);
    auto right = query.reserve_group(1, 3, 4);
    REQUIRE(right);
    budget::notify_started(right);
    auto host_heavy = query.reserve_group(1, 5, 1);
    REQUIRE(host_heavy);
    room(0, 5, 11, 2, 1);
    host_heavy.reset();
    room(0, 10, 12, 2, 3);
    auto packed = query.reserve_group(1, 4, 5);
    REQUIRE(packed);
    room(0, 6, 7, 2, 1);
    CHECK_FALSE(query.reserve_group(0, hint.host_bytes, hint.device_bytes));
    room(0, 6, 7, 2, 1);
    auto smaller = query.reserve_group(0, 6, 7);
    REQUIRE(smaller);
    room(1, 0, 0, 1, 0);
    CHECK_FALSE(query.reserve_group(1, 3, 4));
    budget::notify_started(smaller);
    auto generation = gate->wake_generation;
    budget::notify_finished(smaller);
    auto delayed = smaller;
    smaller.reset();
    room(1, 0, 0, 1, 0);
    CHECK(gate->wake_generation == generation);
    std::thread([held = std::move(delayed)]() mutable { held.reset(); }).join();
    CHECK(gate->wake_generation == generation + 1);
    room(1, 6, 7, 1, 1);
    packed.reset();
    room(0, 10, 12, 2, 3);
    budget::notify_finished(left);
    CHECK_FALSE(query.reserve_group(0, 10, 12));
    left.reset();
    room(0, 3, 4, 1, 1);
    CHECK_FALSE(query.reserve_group(0, 10, 12));
    REQUIRE(query.reserve_group(0, 3, 4));
    query.cancel();
    REQUIRE_THROWS_AS(query.available(1), std::system_error);
    REQUIRE_THROWS_AS(query.reserve_group(1, 3, 4), std::system_error);
  }
  SECTION("Window and trigger cap packing without multiplying the grant by the slot count")
  {
    limits.assign(2, {pool, 16, 16});
    bounds.fill({3, 4, 7, 2});
    device.trigger = 26;
    query          = budget(provider.grant_bytes, device, limits);
    admit_bound();
    auto first = query.reserve_group(0, 1, 2);
    REQUIRE(first);
    budget::notify_started(first);
    CHECK(query.available(0).host_bytes == 7);
    CHECK(query.available(0).device_bytes == 6);
    CHECK(query.available(0).positions == 3);
    refuses(paimon_refusal::limit, [&] { query.reserve_group(0, 8, 1); });
    refuses(paimon_refusal::limit, [&] { query.reserve_group(0, 1, 7); });
    auto second = query.reserve_group(0, 5, 6);
    REQUIRE(second);
    CHECK(query.available(0).host_bytes == 2);
    CHECK(query.available(0).positions == 2);
    CHECK_FALSE(query.reserve_group(0, 3, 1));
    auto third = query.reserve_group(0, 2, 1);
    REQUIRE(third);
    CHECK(query.available(0).window == 0);
    CHECK(query.reserve_group(1, 3, 4));
    budget::notify_started(second);
    CHECK(query.available(0).window == 1);
    CHECK(query.available(0).host_bytes == 5);
  }
  SECTION("The trigger reserves the largest actual group across unequal plans")
  {
    device.trigger = 21;
    bounds[1]      = {3, 4, 6, 2};
    query          = budget(provider.grant_bytes, device, limits);
    admit_bound();
    auto first = query.reserve_group(1, 3, 4);
    REQUIRE(first);
    budget::notify_started(first);
    CHECK(query.available(1).positions == 1);
    CHECK_FALSE(query.reserve_group(1, 1, 2));
    auto last = query.reserve_group(1, 1, 1);
    REQUIRE(last);
    CHECK(query.reserve_group(0, 6, 8));
  }
  SECTION("Only first execution frees a queued slot and opens the independent window")
  {
    admit_bound();
    auto first = query.reserve_group(0, 1, 1);
    REQUIRE(first);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    REQUIRE_THROWS_AS(budget::notify_started(std::make_shared<int>(1)), std::logic_error);
    REQUIRE_THROWS_AS(budget::notify_started(std::shared_ptr<void const>(first, gate.get())),
                      std::logic_error);
    CHECK(gate->wake_generation == 0);
    budget::notify_started(first);
    CHECK(gate->wake_generation == 1);
    auto second = query.reserve_group(0, 1, 1);
    auto third  = query.reserve_group(0, 1, 1);
    REQUIRE(second);
    REQUIRE(third);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    budget::notify_started(first);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    budget::notify_started(third);
    CHECK(query.reserve_group(0, 1, 1));
    CHECK(query.reserve_group(1, 6, 8));
  }
  SECTION("Independent append groups share the statement host surplus with another active scan")
  {
    bounds.fill({6, 8, 18, 3});
    admit_bound();
    auto left  = query.reserve_group(0, 6, 1);
    auto right = query.reserve_group(1, 6, 1);
    REQUIRE(left);
    REQUIRE(right);
    budget::notify_started(left);
    budget::notify_started(right);
    auto one   = query.reserve_group(0, 1, 1);
    auto two   = query.reserve_group(0, 1, 1);
    auto three = query.reserve_group(0, 1, 1);
    REQUIRE(one);
    REQUIRE(two);
    REQUIRE(three);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    auto peer = query.reserve_group(1, 1, 1);
    REQUIRE(peer);
    budget::notify_started(two);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    peer.reset();
    CHECK(query.reserve_group(0, 1, 1));
  }
  SECTION("Execution ends before retirement and queued work can restart the scan")
  {
    bounds[0].window_host_bytes = 6;
    admit_bound();
    auto first = query.reserve_group(0, 1, 1);
    budget::notify_started(first);
    auto queued = query.reserve_group(0, 6, 1);
    REQUIRE(queued);
    CHECK(query.available(0).positions == 0);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    budget::notify_finished(first);
    budget::notify_finished(first);
    budget::notify_started(first);
    first.reset();
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    auto retry = std::exchange(queued, {});
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    budget::notify_started(retry);
    CHECK(query.reserve_group(0, 1, 1));
    budget::notify_finished(retry);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    retry.reset();
    auto next = query.reserve_group(0, 1, 1);
    REQUIRE(next);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    query.cancel();
    auto cancelled = gate->wake_generation;
    budget::notify_started(next);
    budget::notify_finished(next);
    REQUIRE_THROWS_AS(query.reserve_group(1, 1, 1), std::system_error);
    probe.reset();
    build.reset();
    admission.reset();
    CHECK(provider.outstanding() == 1);
    next.reset();
    CHECK(gate->wake_generation == cancelled);
    CHECK(provider.outstanding() == 0);
    reopen();
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto fresh = query.reserve_group(0, 1, 1);
    REQUIRE(fresh);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
  }
  SECTION("A full window refills on a later start without retirement")
  {
    bounds[0] = {6, 8, 48, 8};
    admit_bound();
    auto first = query.reserve_group(0, 1, 1);
    budget::notify_started(first);
    std::array<std::shared_ptr<void const>, 8> queued;
    for (auto& group : queued) {
      group = query.reserve_group(0, 1, 1);
      REQUIRE(group);
    }
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    auto retry = queued.back();
    CHECK(gate->wake_generation == 0);
    budget::notify_started(retry);
    CHECK(gate->wake_generation == 1);
    budget::notify_finished(first);
    auto replacement = query.reserve_group(0, 1, 1);
    REQUIRE(replacement);
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    budget::notify_started(retry);
    CHECK(gate->wake_generation == 1);
    budget::notify_finished(retry);
    replacement.reset();
    CHECK_FALSE(query.reserve_group(0, 1, 1));
    CHECK(query.reserve_group(1, 6, 8));
  }
  SECTION("An unstarted probe cannot borrow and shared credit wakes the waiting peer")
  {
    admit_bound();
    auto probe_group = query.reserve_group(0, 6, 8);
    auto build_group = query.reserve_group(1, 6, 8);
    REQUIRE(probe_group);
    REQUIRE(build_group);
    CHECK_FALSE(query.reserve_group(0, 4, 4));
    budget::notify_started(build_group);
    CHECK(gate->wake_generation == 0);
    auto extra = query.reserve_group(1, 4, 4);
    REQUIRE(extra);
    budget::notify_started(probe_group);
    CHECK(gate->wake_generation == 1);
    CHECK_FALSE(query.reserve_group(0, 4, 4));
    budget::notify_started(extra);
    budget::notify_finished(extra);
    CHECK(gate->wake_generation == 1);
    CHECK_FALSE(query.reserve_group(0, 4, 4));
    extra.reset();
    CHECK(gate->wake_generation == 2);
    CHECK(query.reserve_group(0, 4, 4));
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
    REQUIRE_THROWS_WITH(a.run(), "Paimon scan slot planned twice");
    refuses(paimon_refusal::limit, [&] { query.reserve_pool(1, pool + 1); });
    REQUIRE_THROWS_AS(query.reserve_group(0, 1, 1), std::logic_error);
    query.bind_wakeup(sm::preparation_wakeup{gate});
    auto first = query.reserve_group(0, 6, 8);
    REQUIRE(first);
    auto other = query.reserve_group(1, 6, 8);
    REQUIRE(other);
    budget::notify_started(first);
    budget::notify_started(other);
    auto used = probe->pool_usage();
    CHECK(used.peak_bytes >= used.current_bytes);
    CHECK(used.peak_bytes <= pool);
    // With the same files and projection, returning slack to the query
    // must recover exactly the headroom left by a non-shrinking reservation.
    planner control(a.root);
    uint64_t retained       = 0;
    control.env.shrink_pool = [&](uint64_t bytes) { retained = bytes; };
    {
      auto compact = control.run();
      REQUIRE(compact->pool_usage().current_bytes == used.current_bytes);
      REQUIRE(retained > used.current_bytes);
      CHECK(compact->dv_capacity_bytes() == 0);
      CHECK(probe->dv_capacity_bytes() + retained == pool);
    }
    CHECK(control.retained.expired());
    auto observe = probe->pool_observer();
    CHECK(observe().current_bytes == used.current_bytes);
    REQUIRE_FALSE(query.reserve_group(0, 5, 4));
    REQUIRE_FALSE(query.reserve_group(0, 4, 5));
    auto spare = query.reserve_group(0, 4, 4);
    REQUIRE(spare);
    REQUIRE_FALSE(query.reserve_group(0, 1, 1));
    refuses(paimon_refusal::limit, [&] { query.reserve_group(1, 7, 1); });
    refuses(paimon_refusal::limit, [&] { query.reserve_group(1, 1, 9); });

    std::stop_source stop;
    stop.request_stop();
    REQUIRE_THROWS_AS(
      query.reserve_group(1, 1, 1, sirius::scan_manager::preparation_stop_token(stop.get_token())),
      sirius::query_interrupted);
    budget::notify_finished(first);
    auto delayed = std::exchange(first, {});
    REQUIRE_FALSE(query.reserve_group(1, 4, 4));
    CHECK(gate->wake_generation == 0);
    std::thread([held = std::move(delayed)]() mutable { held.reset(); }).join();
    CHECK(gate->wake_generation == 1);
    auto borrowed = query.reserve_group(1, 4, 4);
    REQUIRE(borrowed);
    REQUIRE_FALSE(query.reserve_group(0, 1, 1));
    budget::notify_started(spare);
    CHECK(gate->wake_generation == 2);
    REQUIRE_FALSE(query.reserve_group(0, 3, 1));
    borrowed.reset();
    CHECK(gate->wake_generation == 3);
    REQUIRE(query.reserve_group(0, 6, 8));
    budget::notify_finished(spare);
    spare.reset();
    probe.reset();
    CHECK(observe().current_bytes == 0);
    CHECK(observe().peak_bytes == used.peak_bytes);
    REQUIRE_THROWS_WITH(a.run(), "Paimon scan slot planned twice");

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

}  // namespace
