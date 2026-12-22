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

#include "exchange/exchange_background.hpp"
#include "utils/allocation_sweep.hpp"
#include "utils/isolated_checkpoint_test.hpp"

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>

#include <future>

namespace {
using namespace sirius::exchange;
using namespace std::chrono_literals;
namespace impl = sirius::exchange::detail;
constexpr stream_key a{{771, 1}, 1, 1, 2};

bool wait_until(auto predicate)
{
  auto until = std::chrono::steady_clock::now() + 3s;
  while (!predicate()) {
    if (std::chrono::steady_clock::now() >= until) return false;
    std::this_thread::sleep_for(1ms);
  }
  return true;
}

TEST_CASE("Retirement selection is read-only and protects admitted generations",
          "[exchange][local_runtime][capacity]")
{
  using policy = impl::retirement_policy;
  policy p{7};
  constexpr unsigned adapters = 1, gpu = 1u << policy::terminal, peer = gpu << 1;
  auto take = [&](unsigned ready, unsigned expected) {
    REQUIRE(p.next(ready) == expected);
    REQUIRE(p.next(ready) == expected);  // A scale probe cannot rotate or spend a turn.
    p.start(expected);
  };
  take(adapters | gpu, 0);
  take(adapters | gpu, policy::terminal);
  take(adapters | gpu, 0);
  CHECK(p.loans() == 0);
  take(gpu, policy::terminal);
  CHECK(p.next(adapters | gpu, false) == policy::none);
  CHECK(p.next(adapters | gpu | peer, false) == policy::terminal + 1);
  REQUIRE(p.loans(policy::terminal) == 1);
  take(gpu, policy::terminal);
  CHECK(p.loans() == 1);
  take(adapters, 0);
  CHECK(p.loans() == 2);
  p.finish(0);
  CHECK(p.loans() == 1);
  p.finish(policy::terminal);
  CHECK(p.loans() == 0);
  for (unsigned n = policy::terminal + 1; n < p.lanes; ++n) {
    REQUIRE(p.next(1u << n, false) == n);
    p.start(n);
  }
  CHECK(p.busy == policy::limit);
  CHECK(p.next(adapters | gpu) == policy::none);
  for (unsigned slots = 1; slots <= 7; ++slots) {
    CAPTURE(slots);
    policy single{slots};
    for (unsigned i = 0; i < 4; ++i) {
      REQUIRE(single.next(gpu) == policy::terminal);
      single.start(policy::terminal);
    }
    CHECK(single.next(gpu) == policy::none);
    CHECK(single.loans() == unsigned(slots >= 6));
    REQUIRE(single.next(adapters, false) == 0);
  }
}

TEST_CASE("Reader retries and fresh arrivals alternate within bounded rounds",
          "[exchange][local_runtime][ownership]")
{
  impl::retirement_queue queue;
  impl::retirement_queue::events selected;
  impl::budget_usage inbox, attempt, runtime;
  std::mutex mutex;
  auto add = [&](unsigned seq) {
    impl::budget_lease lease{{mutex, inbox, attempt, runtime}};
    queue.ready.emplace_back(impl::attempt_directory::attempt_guard{},
                             1u,
                             seq,
                             impl::retirement_capacity::permit{},
                             std::move(lease),
                             nullptr);
  };
  auto now  = impl::retirement_queue::clock::time_point{};
  auto take = [&](unsigned expected) {
    REQUIRE(queue.take(selected, now));
    REQUIRE(selected.front().sequence == expected);
  };
  for (unsigned i = 0; i < 8; ++i)
    add(i);
  take(0);
  queue.defer(selected, now);
  take(1);
  queue.defer(selected, now);
  now += 200us;
  take(0);
  queue.defer(selected, now);
  take(2);
  selected.clear();
  take(1);
  selected.clear();
  for (unsigned i = 3; i < 8; ++i) {
    take(i);
    selected.clear();
  }
  CHECK_FALSE(queue.take(selected, now));
  now += 200us;
  take(0);
  selected.clear();
  CHECK_FALSE(queue.take(selected, now));
}

TEST_CASE("Shutdown withdraws a late subscription from an already pinned sender",
          "[exchange][local_runtime][capacity]")
{
  auto service = make_exchange_background(1);
  impl::runtime_maintenance rt(local_runtime_options{}, *service);
  auto reg = rt.directory->register_attempt(a.execution);
  capacity_waiter waiter{reg.handle};
  impl::generation_slot peer;
  auto permit = rt.capacity->try_reserve(peer);
  REQUIRE(permit);
  std::future<void> shutdown;
  {
    auto pin      = rt.directory->acquire(reg.handle, a.execution);
    auto& attempt = *pin.attempt();
    // Pause shutdown between closing the directory and publishing its terminal state.
    std::unique_lock hold{attempt.mutex};
    shutdown   = std::async(std::launch::async, [&] { rt.shutdown(); });
    auto until = std::chrono::steady_clock::now() + 2s;
    while (rt.directory->stats().active_attempts && std::chrono::steady_clock::now() < until)
      std::this_thread::yield();
    REQUIRE(rt.directory->stats().active_attempts == 0);
    REQUIRE_FALSE(attempt.stopped());
    REQUIRE_FALSE(rt.capacity->try_reserve(attempt.slot, &waiter));
  }
  shutdown.get();
  CHECK((waiter.snapshot() & impl::cancellation_word::terminal) != 0);
  // A stale queue head would prevent even the incumbent from reusing its permit.
  CHECK(rt.capacity->try_reserve(peer));
}

TEST_CASE("A deep cancelled inbox only revisits unfinished slices",
          "[exchange][local_runtime][cancellation]")
{
  auto service = make_exchange_background();
  auto rt      = std::make_shared<impl::runtime_maintenance>(
    local_runtime_options{.expiry_poll_interval = 0ms}, *service);
  auto registration = rt->directory->register_attempt(a.execution);
  {
    auto pin      = rt->directory->acquire(registration.handle, a.execution);
    auto& attempt = *pin.attempt();
    for (unsigned i = 1; i <= 256; ++i) {
      inbox_key key{a.execution, i, 1};
      attempt.inboxes.emplace(key, std::make_shared<impl::bounded_inbox>(key));
    }
    auto& deep = *attempt.inboxes.begin()->second;
    for (unsigned i = 0; i < 1025; ++i) {
      impl::budget_lease charge{
        {rt->directory->accounting_mutex, deep.usage, attempt.usage, rt->directory->runtime_usage}};
      REQUIRE_FALSE(charge.reserve(rt->opts.limits, {.pending_events = 1}));
      deep.queue.emplace_back(impl::attempt_directory::attempt_guard{},
                              1u,
                              i,
                              impl::retirement_capacity::permit{},
                              std::move(charge),
                              nullptr);
    }
    // Drive the single consumer ourselves. There is no clock or wall-time threshold here.
    REQUIRE(attempt.gate->publish(impl::cancellation_word::cancelled));
    using progress = impl::runtime_maintenance::progress;
    unsigned turns = 0;
    for (;;) {
      auto state = rt->cleanup(*attempt.gate->ticket);
      if (!turns) {
        CHECK(deep.queue.size() == 961);
        CHECK(rt->directory->stats().pending_events == 961);
        CHECK(attempt.gate->ticket->cursor == std::next(attempt.inboxes.begin(), 15)->first);
      }
      REQUIRE(++turns <= 33);  // 16 directory slices, 16 extra queue slices and the end marker.
      if (state == progress::done) break;
      REQUIRE(state == progress::more);
    }
    CHECK(deep.queue.empty());
    CHECK(rt->directory->stats().pending_events == 0);
  }
  rt->shutdown();
  CHECK(rt->directory->stats().active_attempts == 0);
  CHECK(rt->directory->stats().draining_attempts == 0);
}

TEST_CASE("Expiry remembers an observed tighter deadline during contention",
          "[exchange][local_runtime][expiry]")
{
  for (int held : {1, 2}) {
    CAPTURE(held);
    auto now                   = std::chrono::steady_clock::now();
    auto opts                  = local_runtime_options{.expiry_poll_interval = 0ms};
    opts.now                   = [&] { return now; };
    auto service               = make_exchange_background();
    auto begin                 = now;
    auto host                  = begin + 1s;
    unsigned lookups           = 0;
    opts.host.attempt_deadline = [&](execution_id) -> std::optional<host_callbacks::time_point> {
      ++lookups;
      return host;
    };
    auto rt = std::make_shared<impl::runtime_maintenance>(std::move(opts), *service);

    execution_id id{12, 3};
    auto registration = rt->directory->register_attempt(id);
    {
      auto pin = rt->directory->acquire(registration.handle, id);
      auto& at = *pin.attempt();
      inbox_key key{id, 1, 1};
      auto in = std::make_shared<impl::bounded_inbox>(key);
      at.inboxes.emplace(key, in);
      rt->arm(pin.attempt(), in, begin);
      {
        std::unique_lock a{at.mutex, std::defer_lock}, i{in->mutex, std::defer_lock};
        if (held == 1) a.lock();
        if (held == 2) i.lock();
        auto tick = std::async(std::launch::async, [&] { return rt->poll_expiry(); });
        REQUIRE_FALSE(tick.get());
      }
      REQUIRE(lookups == 1);
      REQUIRE(at.deadline() == host);
      host = begin + 20s;
      now += 2s;
      rt->expire(now);
      CHECK(rt->directory->failure(id) != nullptr);
    }
    rt->shutdown();
    CHECK(rt->directory->stats().active_attempts == 0);
    CHECK(rt->directory->stats().draining_attempts == 0);
  }
}

TEST_CASE("New generations cannot indefinitely extend an expiry round",
          "[exchange][local_runtime][expiry]")
{
  using time_point = local_runtime_options::time_point;
  auto now         = time_point{};
  constexpr execution_id b{771, 2};
  unsigned visits = 0;
  std::atomic<unsigned> reports{}, unexpected{};
  local_runtime_options opts{.expiry_poll_interval = 0ms};
  opts.limits.attach_timeout = 30s;
  opts.now                   = [&] { return now; };
  opts.host.attempt_deadline = [&](execution_id) -> std::optional<time_point> {
    ++visits;
    return std::nullopt;
  };
  opts.host.on_attempt_error = [&](auto const& report) {
    if (report.execution == a.execution)
      ++reports;
    else
      ++unexpected;
  };
  auto service = make_exchange_background();
  auto rt      = std::make_shared<impl::runtime_maintenance>(std::move(opts), *service);
  service->subscribe(rt);
  auto& dir              = *rt->directory;
  absl::Cleanup shutdown = [&] { rt->shutdown(); };
  auto arrive            = [&](execution_id id, unsigned count) {
    auto pin      = dir.acquire(dir.register_attempt(id).handle, id);
    auto& attempt = *pin.attempt();
    for (unsigned i = 1; i <= count; ++i) {
      inbox_key key{id, i, 1};
      auto in = std::make_shared<impl::bounded_inbox>(key);
      attempt.inboxes.emplace(key, in);
      auto sender = in->check_sender(1, impl::bounded_inbox::numbering::end, 0);
      impl::budget_lease charge{
                   {dir.accounting_mutex, in->usage, attempt.usage, dir.runtime_usage}};
      REQUIRE_FALSE(charge.reserve(rt->opts.limits, {.pending_events = 1, .sender_metadata = 1}));
      impl::retirement_capacity::permit none;
      std::shared_ptr<cucascade::data_batch> eos;
      in->enqueue(sender, 1, 0, false, charge, none, eos);
      rt->arm(pin.attempt(), in, now);
    }
  };
  arrive(a.execution, 1);
  now += 1s;
  arrive(b, GENERATE(31u, 32u));
  rt->poll_expiry();
  REQUIRE(visits == 32);
  REQUIRE_FALSE(dir.failure(a.execution));
  // Replace the entire tail before each continuation, including one after A fails.
  for (int turn = 0; turn < 3; ++turn) {
    rt->stop_inboxes(dir.begin_draining(b).attempt());
    REQUIRE(dir.wait_drained(2s));
    now += 30s;
    arrive(b, 32);
    visits = 0;
    rt->poll_expiry();
    CHECK(visits <= 32);
  }
  REQUIRE(dir.failure(a.execution));
  REQUIRE(wait_until([&] { return reports == 1 && dir.stats().pending_events == 32; }));
  CHECK_FALSE(dir.failure(b));
  CHECK(unexpected == 0);
  std::move(shutdown).Invoke();
  CHECK(reports == 1);
  CHECK(dir.stats().pending_events == 0);
  CHECK(dir.stats().sender_metadata == 0);
}

TEST_CASE("Host executor startup rolls back every partially constructed worker on OOM",
          "[.][host_allocation_fault][exchange_allocation_fault][local_runtime_oom]")
{
  sirius::test::sweep_allocations([](auto inject, std::size_t ordinal) {
    std::shared_ptr<exchange_background> service;
    auto error = inject([&] { service = make_exchange_background(3); });
    if (ordinal) {
      REQUIRE(error);
      CHECK_THROWS_AS(std::rethrow_exception(error), std::bad_alloc);
      CHECK_FALSE(service);
    } else {
      REQUIRE_FALSE(error);
      REQUIRE(service->executor.size() == 2);
    }
  });
}

struct blocked_receiver final : local_inbound {
  std::function<void()> block;
  ~blocked_receiver() override { block(); }
  void on_batch(worker_t, std::uint64_t, batch_offer&) override {}
  void on_end(worker_t, end_offer& offer) override { (void)offer.commit(); }
};

void submit_adapter(impl::retirement_executor& executor,
                    impl::attempt_directory::attempt_guard pin,
                    std::function<void()> block)
{
  auto r   = std::make_shared<blocked_receiver>();
  r->block = std::move(block);
  impl::receiver_list receivers;
  receivers.emplace_back(std::move(pin), std::move(r));
  executor.submit(receivers);
}

// Drive scale() ourselves while the two warm workers cannot take the next job.
struct busy_pool {
  std::atomic<unsigned> entered{};
  std::atomic<bool> release{};
  impl::cancellation_queue wake;
  impl::retirement_capacity capacity{4};
  std::shared_ptr<impl::attempt_directory> dir = std::make_shared<impl::attempt_directory>();
  impl::attempt_directory::attempt_guard pin =
    dir->acquire(dir->register_attempt(a.execution).handle, a.execution);
  impl::retirement_executor pool{4, wake, capacity};

  void submit(std::function<void()> job)
  {
    submit_adapter(pool, dir->retain(pin.attempt()), std::move(job));
  }
  void occupy()
  {
    for (int i = 0; i < 2; ++i)
      submit([this] {
        ++entered;
        release.wait(false);
      });
    REQUIRE(wait_until([&] { return entered == 2; }));
  }
  ~busy_pool()
  {
    release = true;
    release.notify_all();
  }
};

TEST_CASE("Elastic workers survive persistent host OOM during growth and idle exit",
          "[.][host_allocation_fault][exchange_allocation_fault][local_runtime_oom]")
{
  if (sirius::test::run_isolated()) return;
  using fault = sirius::test::scoped_host_allocation_fault;
  REQUIRE(fault::available());
  REQUIRE(fault::supports_persistence());
  std::atomic<bool> failed{};
  std::atomic<unsigned> calls{}, armed{};
  busy_pool busy;
  busy.occupy();
  busy.submit([&] { ++calls; });
  // Sweep until the first ordinal past thread construction. No Catch allocations while armed.
  for (unsigned ordinal = 1;; ++ordinal) {
    CAPTURE(ordinal);
    failed = false;
    fault inject(fault::every_allocation_scope, ordinal);
    inject.persist(failed);
    auto retry = busy.pool.scale();
    (void)inject.stop();
    if (!failed) {
      REQUIRE(ordinal > 1);
      break;
    }
    REQUIRE(retry != impl::retirement_executor::clock::time_point::max());
    REQUIRE(busy.pool.size() == 2);
    REQUIRE(calls == 0);
  }
  REQUIRE(wait_until([&] { return calls == 1; }));
  // Arm the elastic worker itself. After each failed exit it must run the next job
  // without another scale() call. Successful exit ends the sweep.
  for (unsigned ordinal = 1;; ++ordinal) {
    CAPTURE(ordinal);
    busy.submit([&, ordinal] {
      thread_local std::optional<fault> inject;
      failed = false;
      inject.emplace(fault::every_allocation_scope, ordinal);
      inject->persist(failed);
      ++armed;
    });
    REQUIRE(wait_until([&] { return armed == ordinal; }));
    REQUIRE(wait_until([&] { return failed || busy.pool.size() == 2; }));
    if (!failed) {
      REQUIRE(ordinal > 1);
      break;
    }
    REQUIRE(busy.pool.size() == 3);
  }
  CHECK(calls == 1);
}

TEST_CASE("Elastic worker slots stay occupied until thread-local destruction finishes",
          "[exchange][local_runtime][retirement_stress]")
{
  if (sirius::test::run_isolated()) return;
  std::atomic<unsigned> exiting{}, calls{};
  std::atomic<bool> resume{};
  busy_pool busy;
  busy.occupy();
  absl::Cleanup unblock = [&] {
    resume = true;
    resume.notify_all();
  };
  for (unsigned i = 1; i <= impl::retirement_policy::limit - 2; ++i) {
    busy.submit([&] {
      struct barrier {
        std::atomic<unsigned>& exiting;
        std::atomic<bool>& resume;
        ~barrier()
        {
          ++exiting;
          resume.wait(false);
        }
      };
      thread_local barrier at_exit{exiting, resume};
      (void)at_exit;
    });
    busy.pool.scale();
    REQUIRE(wait_until([&] { return exiting == i; }));
  }
  busy.submit([&] { ++calls; });
  CHECK(busy.pool.scale() != impl::retirement_executor::clock::time_point::max());
  CHECK(busy.pool.size() == 2);
  CHECK(calls == 0);
  std::move(unblock).Invoke();
  REQUIRE(wait_until([&] {
    busy.pool.scale();
    return calls == 1;
  }));
}

TEST_CASE("The host keeps two warm workers and reserves independent release turns",
          "[exchange][local_runtime][capacity]")
{
  REQUIRE_THROWS_AS(make_exchange_background(8), std::invalid_argument);
  std::promise<void> done;
  auto release = done.get_future().share();
  std::atomic<unsigned> entered{};
  std::atomic<bool> timed_out{};
  auto block = [&]() noexcept {
    ++entered;
    if (release.wait_for(5s) != std::future_status::ready) timed_out = true;
  };
  bool delayed = GENERATE(false, true);
  auto service = make_exchange_background(delayed ? 7 : 4);
  CHECK(service->executor.size() == 2);
  auto dir = std::make_shared<impl::attempt_directory>();
  auto pin = dir->acquire(dir->register_attempt(a.execution).handle, a.execution);

  absl::Cleanup unblock = [&] { done.set_value(); };
  for (unsigned i = 0; i < 2; ++i)
    submit_adapter(service->executor, dir->retain(pin.attempt()), block);
  if (delayed) {
    std::array<impl::generation_slot, 7> slots;
    std::vector<impl::retirement_capacity::permit> permits;
    for (auto& slot : slots)
      permits.push_back(service->capacity->try_reserve(slot));
    submit_adapter(service->executor, dir->retain(pin.attempt()), block);
    REQUIRE(wait_until([&] { return entered == 3; }));
    auto peer     = dir->register_attempt({772, 1});
    auto released = std::make_shared<std::promise<void>>();
    auto finished = released->get_future();
    submit_adapter(service->executor,
                   dir->acquire(peer.handle, peer.handle.execution()),
                   [released] { released->set_value(); });
    REQUIRE(wait_until([&] { return service->executor.size() == 4; }));
    // Keep the fourth task queued for longer than the elastic idle timeout.
    REQUIRE(finished.wait_for(1200ms) == std::future_status::timeout);
    permits.pop_back();  // No other submission or timer may be needed for progress.
    REQUIRE(finished.wait_for(1s) == std::future_status::ready);
  } else {
    dir->dispose_error         = [&](auto& jobs) { service->executor.submit(jobs); };
    dir->host.on_attempt_error = [&](auto const&) { block(); };
    for (unsigned i = 0; i < 2; ++i) {
      auto guard     = dir->acquire(dir->register_attempt({94, i}).handle, {94, i});
      auto payload   = std::make_shared<blocked_receiver>();
      payload->block = block;
      REQUIRE(guard.attempt()->commit_failure_locked(std::make_exception_ptr(std::move(payload))));
      (void)dir->begin_draining(guard.attempt()->id);
    }
    auto& notice                     = pin.attempt()->notice;
    notice.front().owner             = dir;
    notice.front().report.generation = pin.attempt();
    service->executor.submit(notice);
    REQUIRE(wait_until([&] { return entered == 5; }));
    CHECK(service->executor.size() >= 5);
    CHECK(service->executor.size() <= 10);
  }
  std::move(unblock).Invoke();
  REQUIRE(dir->wait_drained(2s));
  REQUIRE(wait_until([&] { return service->executor.size() == 2; }));
  service.reset();
  CHECK_FALSE(timed_out.load());
}
}  // namespace
