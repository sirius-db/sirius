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

#include "catch.hpp"
#include "op/scan/iceberg_delete_set.hpp"
#include "pipeline/completion_handler.hpp"
#include "scan_manager/preparation.hpp"
#include "scan_manager/preparation_test_support.hpp"
#include "sirius/exception.hpp"
#include "utils/host_allocation_fault.hpp"

#include <cudf/io/parquet_schema.hpp>

#include <cucascade/cudf/datasource.hpp>

#include <array>
#include <barrier>
#include <future>
#include <thread>

using namespace sirius::scan_manager;
namespace {
struct test_visibility final : sirius::op::scan::prepared_visibility {};

required_input_set needs(required_input input)
{
  required_input_set set;
  set.set(static_cast<size_t>(input));
  return set;
}
struct live_unit_probe {
  explicit live_unit_probe(std::shared_ptr<preparation_unit> const& unit) : unit(unit) {}
  std::weak_ptr<preparation_unit> unit;
  std::shared_ptr<std::promise<void>> done = std::make_shared<std::promise<void>>();
  std::future<void> finished               = done->get_future();
  std::thread worker;
  bool observed = false;
  void observe()
  {
    auto live = unit.lock();
    if (!live) throw std::logic_error("cleanup probe needs a live unit");
    worker   = std::thread([live = std::move(live), done = done] {
      try {
        // Discard the snapshot before signalling; never retain the disposed payload.
        (void)live->record();
        done->set_value();
      } catch (...) {
        done->set_exception(std::current_exception());
      }
    });
    observed = finished.wait_for(test::cleanup_probe_timeout) == std::future_status::ready;
  }
  bool finish()
  {
    if (!worker.joinable()) return false;
    // Called after disposal returns, so a mutex-order mutant can now unblock.
    if (finished.wait_for(test::cleanup_probe_timeout) != std::future_status::ready) {
      worker.detach();  // Captured owners remain valid even on an unexpected failure.
      return false;
    }
    worker.join();
    finished.get();
    return true;
  }
  ~live_unit_probe()
  {
    if (worker.joinable()) {
      try {
        (void)finish();
      } catch (...) {
      }
    }
  }
};
}  // namespace
TEST_CASE("Terminal preparation releases partial dependencies outside both locks",
          "[scan_preparation][preparation_unit][preparation_cleanup]")
{
  sirius::pipeline::completion_handler completion;
  auto gate         = std::make_shared<preparation_gate>();
  auto seen         = std::make_shared<test::cleanup_observation>(gate);
  auto required     = needs(required_input::segments) | needs(required_input::checkpoint_iteration);
  auto unit         = std::make_shared<preparation_unit>(unit_key{1, 1}, required, gate);
  auto probe        = std::make_shared<live_unit_probe>(unit);
  seen->after_probe = [probe] { probe->observe(); };
  auto profile      = std::shared_ptr<sirius::op::scan::physical_profile_table>(
    new sirius::op::scan::physical_profile_table, [seen](auto* value) {
      seen->release();
      delete value;
    });
  REQUIRE(unit->complete_input(segments_input{std::move(profile)}));
  bool fail = false, throw_report = false;
  SECTION("cancel") {}
  SECTION("failure") { fail = true; }
  SECTION("throwing failure reporter") { fail = throw_report = true; }
  auto terminal = fail ? unit_state::failed : unit_state::cancelled;
  if (fail) {
    seen->after_probe = [probe, &completion] {
      probe->observe();
      completion.report_error("later sibling failure");
    };
    gate->report_failure = [&](preparation_failure const& failure) {
      CHECK(seen->releases == 0);
      completion.report_error(failure);
      if (throw_report) throw std::runtime_error("report injected");
    };
    preparation_failure failure{
      sirius::transparent::late_failure_cause::other, {}, "first terminal", {}};
    if (throw_report)
      CHECK_THROWS_WITH(unit->fail(failure), "report injected");
    else
      CHECK(unit->fail(failure));
    REQUIRE(unit->record().failure);
    CHECK(unit->record().failure->detail == "first terminal");
    CHECK(completion.failure().detail == "first terminal");
  } else {
    CHECK(unit->cancel());
  }
  CHECK(probe->finish());
  CHECK(probe->observed);
  CHECK(unit->record().state == terminal);
  CHECK_FALSE(unit->cancel());
  CHECK_FALSE(unit->fail({sirius::transparent::late_failure_cause::other, {}, "late", {}}));
  CHECK(seen->releases == 1);
  CHECK(seen->outside == 1);
  CHECK(seen->errors == 0);
  CHECK(seen->callbacks_seen > 0);
  std::lock_guard lock(gate->mutex);
  CHECK(gate->callbacks == 0);
}

TEST_CASE("Failure before reporter binding accounts for physical input disposal",
          "[scan_preparation][preparation_unit][preparation_cleanup]")
{
  auto gate     = std::make_shared<preparation_gate>();
  auto seen     = std::make_shared<test::cleanup_observation>(gate);
  auto required = needs(required_input::segments) | needs(required_input::checkpoint_iteration);
  preparation_unit unit({1, 2}, required, gate);
  auto profile = std::shared_ptr<sirius::op::scan::physical_profile_table>(
    new sirius::op::scan::physical_profile_table, [seen](auto* value) {
      seen->release();
      delete value;
    });
  REQUIRE(unit.complete_input(segments_input{std::move(profile)}));
  REQUIRE_FALSE(gate->report_failure);
  REQUIRE(unit.fail({sirius::transparent::late_failure_cause::other, {}, "before arm", {}}));
  CHECK(seen->releases == 1);
  CHECK(seen->outside == 1);
  CHECK(seen->callbacks_seen > 0);
  std::lock_guard lock(gate->mutex);
  CHECK(gate->callbacks == 0);
}

TEST_CASE("Failed ready snapshot retries release replaced dependency owners outside locks",
          "[.][host_allocation_fault][preparation_allocation_fault]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  auto family =
    GENERATE(required_input::footer, required_input::segments, required_input::visibility);
  CAPTURE(static_cast<int>(family));
  auto gate = std::make_shared<preparation_gate>();
  std::array<std::shared_ptr<test::cleanup_observation>, 3> seen;
  for (auto& owner : seen)
    owner = std::make_shared<test::cleanup_observation>(gate);
  auto unit = std::make_shared<preparation_unit>(unit_key{97, 1}, needs(family), gate);
  std::array<std::shared_ptr<live_unit_probe>, 3> probes;
  for (size_t index = 0; index < probes.size(); ++index) {
    probes[index]            = std::make_shared<live_unit_probe>(unit);
    seen[index]->after_probe = [probe = probes[index]] { probe->observe(); };
  }
  sirius::op::scan::split_dependencies old, replacement;
  size_t owners = 1;
  if (family == required_input::footer) {
    owners     = 3;
    old.footer = std::shared_ptr<cudf::io::parquet::FileMetaData const>(
      new cudf::io::parquet::FileMetaData, [observer = seen[0]](auto* value) {
        observer->release();
        delete value;
      });
    old.parquet_approval = std::shared_ptr<sirius::op::scan::parquet_input_approval const>(
      new sirius::op::scan::parquet_input_approval, [observer = seen[1]](auto* value) {
        observer->release();
        delete value;
      });
    // Real datasource shell, with no I/O context/object: only ownership is exercised.
    old.datasource = std::shared_ptr<cucascade::io::datasource>(
      new cucascade::io::datasource(nullptr, nullptr), [observer = seen[2]](auto* value) {
        observer->release();
        delete value;
      });
    replacement.footer           = std::make_shared<cudf::io::parquet::FileMetaData>();
    replacement.parquet_approval = std::make_shared<sirius::op::scan::parquet_input_approval>();
    replacement.datasource       = std::make_shared<cucascade::io::datasource>(nullptr, nullptr);
  } else if (family == required_input::segments) {
    old.profiles = std::shared_ptr<sirius::op::scan::physical_profile_table>(
      new sirius::op::scan::physical_profile_table, [observer = seen[0]](auto* value) {
        observer->release();
        delete value;
      });
    replacement.profiles = std::make_shared<sirius::op::scan::physical_profile_table>();
  } else {
    old.visibility = std::shared_ptr<sirius::op::scan::iceberg_delete_set const>(
      new sirius::op::scan::iceberg_delete_set("old"), [observer = seen[0]](auto* value) {
        observer->release();
        delete value;
      });
    replacement.visibility = std::make_shared<sirius::op::scan::iceberg_delete_set>("replacement");
  }
  auto expected = replacement;
  auto complete = [&](sirius::op::scan::split_dependencies& input) {
    if (family == required_input::footer)
      return unit->complete_input(footer_input{
        std::move(input.footer), std::move(input.parquet_approval), std::move(input.datasource)});
    if (family == required_input::segments)
      return unit->complete_input(segments_input{std::move(input.profiles)});
    return unit->complete_input(visibility_input{std::move(input.visibility)});
  };
  bool refused = false, fired = false;
  size_t allocations = 0;
  {
    fault injection{fault::every_allocation_scope, 1};
    try {
      (void)complete(old);
    } catch (std::bad_alloc const&) {
      refused = true;
    }
    allocations = injection.stop();
    fired       = injection.fired();
  }
  REQUIRE(refused);
  REQUIRE(fired);
  REQUIRE(allocations == 1);
  CHECK(unit->record().state == unit_state::pending);
  CHECK(unit->record().completed.none());
  CHECK_FALSE(unit->record().deps);
  for (size_t index = 0; index < owners; ++index)
    CHECK(seen[index]->releases == 0);
  REQUIRE(complete(replacement));
  auto ready = unit->record();
  REQUIRE(ready.state == unit_state::ready);
  REQUIRE(ready.deps);
  CHECK(ready.deps->footer == expected.footer);
  CHECK(ready.deps->parquet_approval == expected.parquet_approval);
  CHECK(ready.deps->datasource == expected.datasource);
  CHECK(ready.deps->profiles == expected.profiles);
  CHECK(ready.deps->visibility == expected.visibility);
  for (size_t index = 0; index < owners; ++index) {
    CHECK(probes[index]->finish());
    CHECK(probes[index]->observed);
    CHECK(seen[index]->releases == 1);
    CHECK(seen[index]->outside == 1);
    CHECK(seen[index]->errors == 0);
    CHECK(seen[index]->callbacks_seen > 0);
  }
  std::lock_guard lock(gate->mutex);
  CHECK(gate->callbacks == 0);
}

TEST_CASE("A pending delete set must not be interpreted as no deletes",
          "[scan_preparation][preparation_unit]")
{
  preparation_unit unit({3, 4}, needs(required_input::visibility));
  CHECK(unit.record().state == unit_state::pending);
  CHECK_FALSE(unit.record().deps);
  CHECK_THROWS_AS(unit.complete_input(visibility_input{}), std::invalid_argument);
  REQUIRE(unit.complete_input(
    visibility_input{std::make_shared<sirius::op::scan::iceberg_delete_set const>("file")}));
  auto ready = unit.record();
  CHECK(ready.state == unit_state::ready);
  REQUIRE(ready.deps->visibility);
  CHECK(
    std::dynamic_pointer_cast<sirius::op::scan::iceberg_delete_set const>(ready.deps->visibility)
      ->positions.empty());
  CHECK_FALSE(unit.cancel());
  CHECK_FALSE(unit.complete_input(visibility_input{}));  // late/duplicate ignored
  CHECK(unit.record().deps == ready.deps);
}

TEST_CASE("Shared preparation accepts connector-owned semantic visibility artifacts",
          "[scan_preparation][preparation_unit]")
{
  preparation_unit unit({9, 9}, needs(required_input::visibility));
  auto artifact = std::make_shared<test_visibility const>();
  REQUIRE(unit.complete_input(visibility_input{artifact}));
  CHECK(unit.record().deps->visibility == artifact);
}
TEST_CASE("Required inputs are derived from actual scan checks and arrive in any order",
          "[scan_preparation][preparation_unit]")
{
  sirius::op::scan::later_check_set checks;
  checks.set(static_cast<size_t>(sirius::op::scan::later_check::segments_per_range));
  checks.set(static_cast<size_t>(sirius::op::scan::later_check::key_held));
  auto required = required_inputs(checks, true);
  CHECK_FALSE(required[static_cast<size_t>(required_input::footer)]);
  preparation_unit unit({1, 2}, required);
  REQUIRE(unit.complete_input(checkpoint_input{7}));
  CHECK(unit.record().state == unit_state::pending);
  REQUIRE(unit.complete_input(
    visibility_input{std::make_shared<sirius::op::scan::iceberg_delete_set const>("file")}));
  CHECK(unit.record().state == unit_state::pending);
  REQUIRE(unit.complete_input(
    segments_input{std::make_shared<sirius::op::scan::physical_profile_table>()}));
  CHECK(unit.record().state == unit_state::ready);
  CHECK(unit.record().deps->checkpoint_iteration == 7);
  CHECK_FALSE(unit.complete_input(checkpoint_input{8}));
  CHECK(unit.record().deps->checkpoint_iteration == 7);
}
TEST_CASE("Preparation terminal races commit exactly once", "[scan_preparation][preparation_unit]")
{
  for (int iteration = 0; iteration < 50; ++iteration) {
    preparation_unit unit({1, 1}, needs(required_input::visibility));
    std::barrier rendezvous(3);
    bool completed = false, cancelled = false;
    std::jthread first([&] {
      rendezvous.arrive_and_wait();
      completed = unit.complete_input(
        visibility_input{std::make_shared<sirius::op::scan::iceberg_delete_set const>("file")});
    });
    std::jthread second([&] {
      rendezvous.arrive_and_wait();
      cancelled = unit.cancel();
    });
    rendezvous.arrive_and_wait();
    first.join();
    second.join();
    CHECK(completed != cancelled);
    CHECK(unit.record().state != unit_state::pending);
  }
}
TEST_CASE("Failure carriers preserve the original exception and reject invalid verdict reasons",
          "[scan_preparation][preparation_unit]")
{
  preparation_failure failure{sirius::transparent::late_failure_cause::resource,
                              {},
                              "HOST allocation",
                              std::make_exception_ptr(std::bad_alloc())};
  preparation_unit unit({1, 1}, needs(required_input::footer));
  REQUIRE(unit.fail(failure));
  CHECK(unit.record().failure->original == failure.original);
  CHECK_FALSE(unit.cancel());
  CHECK_FALSE(unit.complete_input(footer_input{}));
  failure.reason = sirius::op::scan::verdict_reason::iceberg_delete_corrupt;
  CHECK_THROWS_AS(failure.validate(), std::invalid_argument);
  CHECK_THROWS_AS(classify_failure(failure), std::invalid_argument);
  failure.cause = sirius::transparent::late_failure_cause::physical_input;
  CHECK_NOTHROW(failure.validate());
}
TEST_CASE("Typed preparation errors retain their cause and wake before GPU completion",
          "[scan_preparation][preparation_unit]")
{
  sirius::pipeline::completion_handler completion;
  auto future = completion.get_awaitable();
  completion.begin_preparation();
  auto original = std::make_exception_ptr(std::bad_alloc());
  completion.report_error(preparation_failure{
    sirius::transparent::late_failure_cause::resource, {}, "allocation inside bound", original});
  REQUIRE(future.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready);
  CHECK_THROWS_AS(future.get(), std::bad_alloc);
  CHECK(completion.failure().cause == sirius::transparent::late_failure_cause::resource);
  completion.mark_completed();
  completion.close_preparation_inputs();
  completion.preparation_quiescent();
  CHECK(completion.has_error());
}
TEST_CASE("Cancellation and failure wake independently of preparation closure",
          "[scan_preparation][preparation_unit]")
{
  for (int iteration = 0; iteration < 50; ++iteration) {
    sirius::pipeline::completion_handler completion;
    auto future = completion.get_awaitable();
    completion.begin_preparation();
    completion.mark_completed();
    std::barrier rendezvous(3);
    std::jthread cancel([&] {
      rendezvous.arrive_and_wait();
      completion.report_error("cancelled");
    });
    std::jthread fail([&] {
      rendezvous.arrive_and_wait();
      completion.report_error(
        preparation_failure{sirius::transparent::late_failure_cause::resource, {}, "resource", {}});
    });
    rendezvous.arrive_and_wait();
    cancel.join();
    fail.join();
    REQUIRE(future.wait_for(std::chrono::milliseconds(0)) == std::future_status::ready);
    CHECK_THROWS(future.get());
    CHECK(completion.has_error());
    auto winner = completion.failure();
    completion.close_preparation_inputs();
    completion.preparation_quiescent();
    CHECK(completion.failure().cause == winner.cause);
    CHECK(completion.failure().detail == winner.detail);
  }
}

TEST_CASE("Typed physical failure keeps the terminal winner's verdict reason",
          "[scan_preparation][preparation_unit]")
{
  sirius::pipeline::completion_handler completion;
  auto future = completion.get_awaitable();
  completion.begin_preparation();
  completion.report_error(preparation_failure{
    sirius::transparent::late_failure_cause::physical_input,
    sirius::op::scan::verdict_reason::iceberg_delete_corrupt,
    "corrupt DV",
    std::make_exception_ptr(std::logic_error("original footer contradiction"))});
  completion.report_error(
    preparation_failure{sirius::transparent::late_failure_cause::resource, {}, "later OOM", {}});
  CHECK_THROWS_WITH(future.get(), "original footer contradiction");
  CHECK(completion.failure_reason() == sirius::op::scan::verdict_reason::iceberg_delete_corrupt);
  CHECK(completion.failure().cause == sirius::transparent::late_failure_cause::physical_input);
}
TEST_CASE("Footer completion retains its independent metadata and approval owners",
          "[scan_preparation][preparation_unit]")
{
  unit_record snapshot;
  auto footer = std::make_shared<cudf::io::parquet::FileMetaData>();
  std::weak_ptr<cudf::io::parquet::FileMetaData> weak = footer;
  {
    preparation_unit unit({1, 1}, needs(required_input::footer));
    CHECK_THROWS_AS(unit.complete_input(footer_input{footer, {}, {}}), std::invalid_argument);
    REQUIRE(unit.complete_input(footer_input{
      std::move(footer), std::make_shared<sirius::op::scan::parquet_input_approval const>(), {}}));
    snapshot = unit.record();
    CHECK(snapshot.state == unit_state::ready);
    CHECK_FALSE(weak.expired());
    CHECK_FALSE(unit.complete_input(footer_input{}));
  }
  CHECK_FALSE(weak.expired());
  snapshot = {};
  CHECK(weak.expired());
}

TEST_CASE("Late preparation payloads are released and cannot replace a terminal result",
          "[scan_preparation][preparation_unit]")
{
  preparation_unit unit({4, 5}, needs(required_input::visibility));
  REQUIRE(unit.cancel());
  auto value = std::make_shared<sirius::op::scan::iceberg_delete_set const>("late file");
  std::weak_ptr<sirius::op::scan::iceberg_delete_set const> weak = value;
  CHECK_FALSE(unit.complete_input(visibility_input{std::move(value)}));
  CHECK(weak.expired());
  CHECK(unit.record().state == unit_state::cancelled);
  CHECK_FALSE(unit.record().deps);
}

TEST_CASE("Delete result validation rejects invalid positions and releases its real backing",
          "[scan_preparation][ledger][delete_set]")
{
  sirius::scan_manager::test::test_reservation_provider provider;
  preparation_ledger ledger(provider);
  std::array scans{scan_envelope{{{{8, 8, 16}, 20}}, {}, true}};
  REQUIRE(ledger.admit(scans, memory_space_id(cucascade::memory::Tier::HOST, 0)).deferred);
  ledger.register_unit({1, 1}, 20);
  auto permit    = ledger.acquire_permit({1, 1});
  auto block     = ledger.allocator(permit).allocate_retained_blocks(16);
  auto positions = reinterpret_cast<int64_t*>(block.blocks().front());
  SECTION("unsorted")
  {
    positions[0] = 2;
    positions[1] = 1;
  }
  SECTION("duplicate")
  {
    positions[0] = 2;
    positions[1] = 2;
  }
  SECTION("negative")
  {
    positions[0] = -1;
    positions[1] = 2;
  }
  CHECK_THROWS_AS(sirius::op::scan::iceberg_delete_set("file", std::move(block), 2, 1),
                  std::invalid_argument);
  CHECK(ledger.charged_bytes({1, 1}) == 0);
  CHECK(provider.seen->allocated_bytes == 0);
}

TEST_CASE("Preparation gate interruption closes publication with a Sirius exception",
          "[scan_preparation][preparation_unit][interrupt]")
{
  sirius::scan_manager::preparation_gate gate;
  gate.interrupted = [] { return true; };
  std::lock_guard lock(gate.mutex);
  CHECK_THROWS_AS(gate.check_interrupted(), sirius::query_interrupted);
  CHECK(gate.closed);
  CHECK(gate.wake_generation == 1);
}
