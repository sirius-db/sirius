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

#include "exchange_gpu_test_utils.hpp"
#include "utils/sirius_test_env.hpp"

#include <cudf/column/column_factories.hpp>

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>

#include <future>
#include <utility>

namespace {
using namespace sirius::exchange;
using namespace sirius::exchange::testing;
using namespace std::chrono_literals;

TEST_CASE("Retirement reserves a slot even for zero-byte batches", "[exchange][local_runtime]")
{
  struct discard final : event_recorder {
    void on_batch(worker_t, std::uint64_t, batch_offer& offer) override
    {
      offer.borrow().to_read_only().record_reader_event(*stream);
    }
    rmm::cuda_stream* stream{};
  };
  isolated_gpu_space gpu;
  rmm::cuda_stream reader{rmm::cuda_stream::flags::non_blocking};
  auto opts               = manual_expiry_options();
  auto& limit             = opts.limits.per_runtime;
  limit.max_logical_bytes = limit.max_resident_gpu_bytes = 0;
  SECTION("default follows pending events") { limit.max_pending_events = 1; }
  SECTION("independent retirement cap") { limit.max_retained_batches = 1; }
  local_exchange_runtime rt(std::move(opts));
  stream_key const k{{11, 12}, 1, 1, 2};
  auto sink                                 = std::make_shared<discard>();
  sink->stream                              = &reader;
  auto reg                                  = rt.register_attempt(k.execution);
  auto binding                              = rt.attach(reg.handle, k.inbox(), {1}, sink);
  auto first                                = gpu.make_int32_batch({}, gpu.stream);
  std::weak_ptr<cucascade::data_batch> held = first;
  cuda_delay_gate gate{reader};
  REQUIRE(wait_atomic(gate.entered));
  REQUIRE(rt.accept_batch(reg.handle, k, 0, {std::move(first)}) == ingress_result::accepted);
  CHECK(rt.stats().pending_events == 0);
  CHECK(rt.stats().retained_batches == 1);
  CHECK(rt.stats().resident_gpu_bytes == 0);
  CHECK_FALSE(held.expired());
  CHECK(rt.accept_batch(reg.handle, k, 1, {gpu.make_int32_batch({}, gpu.stream)}) ==
        ingress_result::failed);
  CHECK_THAT(error_text(rt.failure(k.execution)),
             Catch::Matchers::ContainsSubstring("retained_batches"));
  rt.forget(k.execution);
  CHECK_FALSE(rt.wait_drained(1ms));
  gate.open();
  CHECK_FALSE(gate.timed_out.load());
  REQUIRE(rt.wait_drained(5s));
  CHECK(held.expired());
  check_all_counters_zero(rt.stats());
}

TEST_CASE_METHOD(exchange_gpu_test,
                 "Terminal delivery and GPU retirement under contention",
                 "[exchange][local_runtime][audit][lifetime]")
{
  bool const blocked_enqueue = GENERATE(false, true);
  test_gate enqueue;
  auto opts = manual_expiry_options();
  if (blocked_enqueue)
    opts.hooks.on_before_enqueue = [&](auto const& k, auto, bool) {
      if (k.edge == 1) enqueue.arrive_and_wait();
    };
  local_exchange_runtime rt(std::move(opts));
  execution_id const attempt{0x9e, blocked_enqueue ? 1u : 2u};
  auto [handle, cancel] = rt.register_attempt(attempt);
  auto a = handle.stream(1, 1, 10), b = handle.stream(2, 1, 10);
  std::optional<parked_reader> reader;
  std::future<ingress_result> delivery;
  std::future<bool> stop;
  absl::Cleanup unblock = [&] {
    enqueue.release();
    if (reader) reader->open();
  };
  if (!blocked_enqueue) {
    auto batch = rows({101, 202});
    stream.synchronize();
    reader.emplace(stream, batch);
    REQUIRE(rt.accept_batch(handle, a, 0, {std::move(batch)}) == ingress_result::accepted);
  }
  REQUIRE(rt.accept_end(handle, b) == ingress_result::accepted);
  if (blocked_enqueue) {
    delivery = std::async(std::launch::async, [&] { return rt.accept_end(handle, a); });
    REQUIRE(enqueue.wait_until_entered());
  }
  stop = std::async(std::launch::async, [&] { return cancel.request_cancel(); });
  REQUIRE(stop.wait_for(2s) == std::future_status::ready);
  REQUIRE(stop.get());
  REQUIRE(rt.failure(attempt) == cancel.cancellation_error());
  auto late = check_terminal_binding(rt, handle, b.inbox(), cancel.cancellation_error());
  if (delivery.valid()) {
    enqueue.release();
    delivery.get();
    CHECK(late->snapshot().empty());
    CHECK(late->signal().failure() == cancel.cancellation_error());
  }
  rt.forget(attempt);
  if (reader) {
    CHECK_FALSE(rt.wait_drained(0ms));
    reader->open();
  }
  REQUIRE(rt.wait_drained(5s));
  if (reader) CHECK_FALSE(reader->timed_out.load());
  check_all_counters_zero(rt.stats());
  check_released();
}

TEST_CASE_METHOD(exchange_gpu_test,
                 "Delivery unwind preserves the last reader pin",
                 "[exchange][local_runtime][audit][lifetime]")
{
  SECTION("exception unwind keeps in-flight delivery guard across GPU batch destruction")
  {
    execution_id const attempt{0x9e, 4};
    test_gate clock;
    auto opts = manual_expiry_options();
    opts.now  = [&]() -> steady_tp {
      clock.arrive_and_wait();
      throw std::bad_alloc{};
    };
    local_exchange_runtime rt(std::move(opts));
    check_delivery_unwind(rt, attempt, clock, gpu, [&](auto batch) {
      (void)rt.accept_batch(
        rt.register_attempt(attempt).handle, {attempt, 1, 1, 10}, 0, {std::move(batch)});
    });
  }

  check_released();
}

TEST_CASE_METHOD(exchange_gpu_test,
                 "Stop, forget and detach preserve GPU charges",
                 "[exchange][local_runtime][audit][lifetime]")
{
  SECTION("stop or forget a queued batch while its reader is parked")
  {
    bool stop = false;
    SECTION("stop notifies the sibling and late attach") { stop = true; }
    SECTION("forget without a prior stop") {}
    execution_id const attempt_a{0x9e, 5};
    execution_id const attempt_b{0x9e, 6};
    execution_id const attempt_c{0x9e, 7};

    auto opts                                      = manual_expiry_options();
    opts.limits.per_runtime.max_resident_gpu_bytes = 256;
    local_exchange_runtime rt(std::move(opts));

    stream_key const ch_a1{attempt_a, 1, 1, 10};
    stream_key const ch_a2{attempt_a, 2, 1, 10};
    auto rec_c  = std::make_shared<event_recorder>();
    auto reg    = rt.register_attempt(attempt_a);
    auto bind_c = rt.attach(reg.handle, {attempt_a, 3, 10}, {1}, rec_c);
    stream_key const ch_b{attempt_b, 1, 1, 10};
    stream_key const ch_c{attempt_c, 1, 1, 10};

    auto b_parked                                    = rows({12});
    auto b_other                                     = rows({23});
    auto b_after                                     = rows({34});
    std::weak_ptr<cucascade::data_batch> parked_weak = b_parked;
    stream.synchronize();

    parked_reader gate{stream, b_parked};

    REQUIRE(rt.accept_batch(reg.handle, ch_a1, 0, {std::move(b_parked)}) ==
            ingress_result::accepted);
    REQUIRE(rt.accept_end(reg.handle, ch_a2) == ingress_result::accepted);

    auto handle                  = reg.cancel;
    auto const abort_err         = handle.cancellation_error();
    auto cancel                  = std::async(std::launch::async, [&] {
      if (stop)
        handle.request_cancel();
      else
        rt.forget(attempt_a);
    });
    absl::Cleanup unblock_reader = [&] { gate.open(); };
    REQUIRE(cancel.wait_for(500ms) == std::future_status::ready);
    cancel.get();
    if (stop) {
      CHECK(rec_c->signal().failure());
      check_terminal_binding(rt, reg.handle, ch_a2.inbox(), abort_err);
    } else {
      CHECK_FALSE(rt.wait_drained(1ms));
    }
    REQUIRE(wait_until_ready([&] { return rt.stats().pending_events == 0; }));
    CHECK(rt.stats().resident_gpu_bytes == 256);
    CHECK_FALSE(parked_weak.expired());

    // Runtime resident cap is 256 B; while attempt_a's batch is still physically alive on
    // the GPU, attempt_b MUST NOT be allowed to reuse that 256 B budget.
    CHECK(
      rt.accept_batch(rt.register_attempt(ch_b.execution).handle, ch_b, 0, {std::move(b_other)}) ==
      ingress_result::failed);
    CHECK(rt.stats().resident_gpu_bytes == 256);

    // forget() must also keep draining_attempts non-empty until physical destruction finishes.
    bind_c.detach();
    rt.forget(attempt_a);
    rt.forget(attempt_b);
    REQUIRE_FALSE(rt.wait_drained(50ms));

    // Release the CUDA reader event: retiring worker reaps the batch, frees GPU memory, refunds
    // the 256 B resident charge, and allows attempt_c to enqueue within the 256 B runtime cap.
    gate.open();
    REQUIRE(rt.wait_drained(5s));
    CHECK(parked_weak.expired());
    CHECK(rt.stats().resident_gpu_bytes == 0);

    REQUIRE(
      rt.accept_batch(rt.register_attempt(ch_c.execution).handle, ch_c, 0, {std::move(b_after)}) ==
      ingress_result::accepted);
    CHECK(rt.stats().pending_events == 1);
    CHECK(rt.stats().resident_gpu_bytes == 256);

    rt.forget(attempt_c);
    REQUIRE(rt.wait_drained(5s));
    CHECK_FALSE(gate.timed_out.load(std::memory_order_acquire));
    check_all_counters_zero(rt.stats());
  }

  SECTION("detach with a callback in flight and a parked reader in the queue")
  {
    execution_id const attempt_d{0x9e, 10};
    execution_id const attempt_e{0x9e, 11};
    auto opts                                      = manual_expiry_options();
    opts.limits.per_runtime.max_resident_gpu_bytes = 512;
    local_exchange_runtime rt(std::move(opts));

    test_gate first;
    auto consumer     = std::make_shared<offer_receiver>();
    consumer->receive = [&](batch_offer&) { first.arrive_and_wait(); };
    auto reg          = rt.register_attempt(attempt_d);
    auto binding      = rt.attach(reg.handle, {attempt_d, 1, 10}, {1}, consumer);
    stream_key const ch_d{attempt_d, 1, 1, 10};
    stream_key const ch_e{attempt_e, 1, 1, 10};

    auto b0 = rows({1});
    auto b1 = rows({2});
    stream.synchronize();

    parked_reader gate{stream, b1};

    auto send0            = std::async(std::launch::async,
                            [&] { return rt.accept_batch(reg.handle, ch_d, 0, {std::move(b0)}); });
    absl::Cleanup unblock = [&] { first.release(); };
    REQUIRE(first.wait_until_entered());

    // While b0 is parked in consumer->on_batch(), b1 queues behind it (total charged = 512 B).
    REQUIRE(rt.accept_batch(reg.handle, ch_d, 1, {std::move(b1)}) == ingress_result::accepted);
    REQUIRE(rt.stats().resident_gpu_bytes == 512);

    // Detach drops queued b1 non-blockingly and keeps b1's 256 B charge active while its reader
    // event is still parked. Release b0 so b0's 256 B finishes, leaving exactly b1's 256 B.
    binding.detach();
    std::move(unblock).Invoke();
    REQUIRE(send0.get() == ingress_result::accepted);
    // The worker must release b0 independently while b1 is still parked.
    REQUIRE(wait_until_ready([&] { return rt.stats().resident_gpu_bytes == 256; }));
    REQUIRE_FALSE(gate.timed_out.load());
    CHECK(rt.stats().pending_events == 0);

    // With cap = 512 B and b1 still holding 256 B, a 512 B (two-column) batch MUST be rejected!
    std::vector<std::unique_ptr<cudf::column>> two_cols;
    auto mr = gpu.space.get_default_allocator();
    for (int i = 0; i < 2; ++i) {
      auto column = cudf::make_numeric_column(
        cudf::data_type{cudf::type_id::INT64}, 32, cudf::mask_state::UNALLOCATED, stream, mr);
      REQUIRE(cudaMemsetAsync(column->mutable_view().head<void>(), 0, 256, stream.value()) ==
              cudaSuccess);
      two_cols.push_back(std::move(column));
    }
    auto b_512 = sirius::make_data_batch(
      std::make_unique<cudf::table>(std::move(two_cols)), gpu.space, stream, {});
    // The rejected input also has a pending writer on the parked stream. Its last
    // owner may wait for that writer, but the budget decision must already be visible.
    auto rejection     = std::async(std::launch::async, [&] {
      return rt.accept_batch(
        rt.register_attempt(ch_e.execution).handle, ch_e, 0, {std::move(b_512)});
    });
    absl::Cleanup open = [&] { gate.open(); };
    REQUIRE(wait_until_ready([&] { return rt.failure(attempt_e) != nullptr; }));
    CHECK(rt.stats().resident_gpu_bytes == 256);
    gate.open();
    CHECK(rejection.get() == ingress_result::failed);
    rt.forget(attempt_d);
    rt.forget(attempt_e);
    REQUIRE(rt.wait_drained(5s));
    CHECK_FALSE(gate.timed_out.load(std::memory_order_acquire));
    check_all_counters_zero(rt.stats());
  }

  check_released();
}

namespace {
constexpr stream_key a{{771, 1}, 1, 1, 2}, b{{772, 1}, 1, 1, 2}, c{{773, 1}, 1, 1, 2};

void check_disappearing_alias(int reader_device)
{
  isolated_gpu_space gpu;
  bool same = false;
  SECTION("same runtime") { same = true; }
  SECTION("peer runtime") {}
  auto opts                                    = manual_expiry_options();
  opts.background                              = make_exchange_background();
  opts.limits.per_runtime.max_retained_batches = same ? 2 : 1;
  test_gate pause;
  std::atomic<bool> first_release{true};
  opts.hooks.on_before_batch_release = [&] {
    if (first_release.exchange(false)) pause.block_release();
  };
  local_exchange_runtime first(opts), other(opts);
  auto& target    = same ? first : other;
  auto held_reg   = first.register_attempt(a.execution);
  auto target_reg = target.register_attempt(b.execution);
  auto ca = held_reg.cancel, cb = target_reg.cancel;
  auto data = gpu.batch(), ready = gpu.batch(), replacement = gpu.batch();
  auto external                             = data;
  std::weak_ptr<cucascade::data_batch> weak = data;
  rmm::cuda_set_device_raii device{rmm::cuda_device_id{reader_device}};
  rmm::cuda_stream stream{rmm::cuda_stream::flags::non_blocking};
  gpu.stream.synchronize();
  parked_reader gate{stream, data};
  absl::Cleanup unblock = [&] {
    pause.release();
    gate.open();
  };
  REQUIRE(first.accept_batch(held_reg.handle, a, 0, {std::move(data)}) == ingress_result::accepted);
  REQUIRE(ca.request_cancel());
  REQUIRE(pause.wait_until_entered());
  REQUIRE(external.use_count() == 2);
  external.reset();
  pause.release();
  REQUIRE(wait_until_ready([&] { return weak.expired(); }, 2s));
  REQUIRE(first.stats().retained_batches == 1);
  REQUIRE(target.accept_batch(target_reg.handle, b, 0, {std::move(ready)}) ==
          ingress_result::accepted);
  REQUIRE(cb.request_cancel());
  REQUIRE(wait_until_ready([&] { return target.stats().retained_batches == (same ? 1 : 0); }, 2s));
  REQUIRE(target.accept_batch(
            target.register_attempt(c.execution).handle, c, 0, {std::move(replacement)}) ==
          ingress_result::accepted);
  CHECK(first.stats().retained_batches == (same ? 2 : 1));
  CHECK(cudaStreamQuery(stream.value()) == cudaErrorNotReady);
  CHECK_FALSE(gate.timed_out.load());
  std::move(unblock).Invoke();
  first.shutdown();
  other.shutdown();
  CHECK_FALSE(pause.timed_out.load());
  check_all_counters_zero(first.stats());
  check_all_counters_zero(other.stats());
  CHECK(gpu.bytes() == 0);
}

TEST_CASE("A disappearing GPU alias cannot monopolize retirement within or across runtimes",
          "[exchange][local_runtime][ownership][writer_ordering]")
{
  check_disappearing_alias(0);
}

TEST_CASE("A final release waiting for a foreign GPU cannot monopolize retirement",
          "[exchange][local_runtime][ownership][multi_gpu]")
{
  if (!sirius::test::has_gpus(2)) SKIP("Needs a second CUDA device");
  check_disappearing_alias(1);
}

TEST_CASE("A new runtime gets a turn before a deep ready queue drains",
          "[exchange][local_runtime][ownership]")
{
  isolated_gpu_space gpu;
  auto data = gpu.batch();
  test_gate gate;
  auto opts       = manual_expiry_options();
  opts.background = make_exchange_background();
  local_exchange_runtime peer(opts);
  opts.hooks.on_before_batch_release = [&] { gate.block_release(); };
  local_exchange_runtime deep(opts);
  absl::Cleanup release = [&] { gate.release(); };
  auto bulk             = deep.register_attempt(a.execution);
  for (unsigned i = 0; i < 128; ++i)
    REQUIRE(deep.accept_batch(bulk.handle, a, i, {data}) == ingress_result::accepted);
  REQUIRE(peer.accept_batch(peer.register_attempt(a.execution).handle, a, 0, {data}) ==
          ingress_result::accepted);
  deep.forget(a.execution);
  REQUIRE(gate.wait_until_entered());
  peer.forget(a.execution);
  // A peer has its own turn even with the entire deep lane parked.
  REQUIRE(peer.wait_drained(2s));
  CHECK(deep.stats().retained_batches == 128);
  std::move(release).Invoke();
  REQUIRE(deep.wait_drained(2s));
  CHECK_FALSE(gate.timed_out.load());
  check_all_counters_zero(deep.stats());
  check_all_counters_zero(peer.stats());
}

TEST_CASE("A second blocked finalizer still leaves a peer able to drain and reuse its ID",
          "[exchange][local_runtime][ownership][lifetime]")
{
  isolated_gpu_space gpu;
  test_gate one, two;
  auto opts                                    = manual_expiry_options();
  opts.background                              = make_exchange_background();
  opts.limits.per_runtime.max_retained_batches = 1;
  local_exchange_runtime peer(opts);
  opts.hooks.on_before_batch_release = [&] { one.block_release(); };
  local_exchange_runtime first(opts);
  opts.hooks.on_before_batch_release = [&] { two.block_release(); };
  local_exchange_runtime second(opts);
  absl::Cleanup release = [&] {
    one.release();
    two.release();
  };
  auto retire = [&](local_exchange_runtime& rt) { retire_batches(rt, a, gpu, 1); };
  retire(first);
  REQUIRE(one.wait_until_entered());
  retire(second);
  REQUIRE(two.wait_until_entered());
  for (int i = 0; i < 2; ++i) {
    retire(peer);
    REQUIRE(peer.wait_drained(2s));
    check_all_counters_zero(peer.stats());
  }
  peer.shutdown();
  CHECK(first.stats().retained_batches == 1);
  CHECK(second.stats().retained_batches == 1);
  std::move(release).Invoke();
  REQUIRE(first.wait_drained(2s));
  REQUIRE(second.wait_drained(2s));
  CHECK_FALSE(one.timed_out.load());
  CHECK_FALSE(two.timed_out.load());
  CHECK(gpu.bytes() == 0);
}

}  // namespace
TEST_CASE("Capacity follows a retired generation across ID reuse and retries preserve ownership",
          "[exchange][local_runtime][capacity]")
{
  isolated_gpu_space gpu;
  auto opts       = manual_expiry_options();
  opts.background = make_exchange_background(1);
  test_gate gate;
  opts.hooks.on_before_batch_release = [&] { gate.block_release(); };
  local_exchange_runtime rt(opts);
  stream_key key{{117, 1}, 2, 1, 2};
  auto reg = rt.register_attempt(key.execution);
  for (unsigned i = 0; i < 24; ++i)
    REQUIRE(rt.accept_batch(reg.handle, key, i, {gpu.batch()}) == ingress_result::accepted);
  rt.forget(key.execution);
  absl::Cleanup release = [&] { gate.release(); };
  REQUIRE(gate.wait_until_entered());
  CHECK(rt.stats().retained_batches == 24);
  auto new_reg = rt.register_attempt(key.execution);
  auto cancel  = new_reg.cancel;
  auto sink    = std::make_shared<event_recorder>();
  auto binding = rt.attach(new_reg.handle, key.inbox(), {1}, sink);
  REQUIRE(binding.bound());
  CHECK_FALSE(sink->signal().stopped());
  prepared_local_batch input{gpu.batch()};
  std::weak_ptr<cucascade::data_batch> original = input.batch;
  CHECK(rt.accept_batch(new_reg.handle, key, 42, std::move(input)) == ingress_result::would_block);
  REQUIRE(input.batch);
  check_same_owner(input.batch, original);
  auto validated = sirius::gpu_handoff::validated_local_batch::validate(std::move(input));
  CHECK(rt.accept_batch(new_reg.handle, key, 42, std::move(validated)) ==
        ingress_result::would_block);
  check_same_owner(validated.view().batch, original);
  CHECK_FALSE(rt.failure(key.execution));
  CHECK(rt.stats().inboxes == 2);
  CHECK(rt.stats().explicit_positions == 24);
  std::move(release).Invoke();
  REQUIRE(rt.wait_drained(2s));
  CHECK_FALSE(gate.timed_out.load());
  REQUIRE(rt.accept_batch(new_reg.handle, key, 42, std::move(validated)) ==
          ingress_result::accepted);
  auto event = sink->pop_expected(event_kind::batch);
  check_same_owner(event.data, original);
  CHECK(rt.stats().retained_batches == 0);
  CHECK(cancel.request_cancel());
  forget_and_require_empty(rt, key.execution);
}

// Hold real last-owner destructors. Release gates before destroying the runtime,
// including when setup or an assertion fails partway through the group.
struct held_adapters {
  std::array<test_gate, 4> gates;
  local_exchange_runtime slow;
  explicit held_adapters(local_runtime_options opts) : slow(std::move(opts)) {}
  ~held_adapters() { release(); }
  void release()
  {
    for (auto& gate : gates)
      gate.release();
  }
  void hold(unsigned count, bool backlog = false)
  {
    if (!count) return;
    auto reg = slow.register_attempt(a.execution);
    std::vector<consumer_binding> bindings;
    for (unsigned i = 0; i < count + backlog; ++i)
      bindings.push_back(slow.attach(
        reg.handle, reg.handle.inbox(i + 1, 2), {1}, std::make_shared<slow_receiver>(gates[i])));
    slow.forget(a.execution);
    for (unsigned i = 0; i < count; ++i)
      REQUIRE(gates[i].wait_until_entered());
    CHECK_FALSE(slow.wait_drained(0ms));
  }
  void drain()
  {
    release();
    REQUIRE(slow.wait_drained(2s));
    for (auto& gate : gates)
      CHECK_FALSE(gate.timed_out.load());
    check_all_counters_zero(slow.stats());
  }
};

TEST_CASE("Two blocked adapters cannot hold another runtime's last metadata slot",
          "[exchange][local_runtime][capacity]")
{
  bool same       = GENERATE(false, true);
  auto opts       = manual_expiry_options();
  opts.background = make_exchange_background(same ? 4 : 2);
  held_adapters first(opts), other(opts);
  opts.limits.per_runtime.max_inboxes = 1;
  local_exchange_runtime peer(opts);
  auto reg = peer.register_attempt(a.execution);
  recording_endpoint sink;
  sink.attach(peer, reg.handle, a);
  absl::Cleanup rescue = [&] {
    first.release();
    other.release();
  };
  first.hold(same ? 3 : 1, same);
  if (!same) other.hold(1);
  if (same) REQUIRE(reg.cancel.request_cancel());
  forget_and_require_empty(peer, a.execution);
  CHECK(first.slow.stats().inboxes == (same ? 4 : 1));
  CHECK_FALSE(first.slow.wait_drained(0ms));
  CHECK(peer.accept_end(reg.handle, a) == ingress_result::dropped_ended);
  auto next = peer.register_attempt(a.execution);
  REQUIRE(peer.accept_end(next.handle, a) == ingress_result::accepted);
  forget_and_require_empty(peer, a.execution);
  first.drain();
  other.drain();
}

TEST_CASE("A refused direct temporary cannot free storage ahead of its writer",
          "[exchange][local_runtime][capacity][writer_ordering]")
{
  isolated_gpu_space gpu;
  auto opts       = manual_expiry_options();
  opts.background = make_exchange_background(1);
  local_exchange_runtime rt(opts);
  occupied_capacity occupied(opts);
  stream_key key{{104, 2}, 1, 1, 2};
  auto reg = rt.register_attempt(key.execution);
  ingress_result outcome{};
  sirius::test::check_pending_writer_release(
    gpu, [&](auto batch) { outcome = rt.accept_batch(reg.handle, key, 7, {std::move(batch)}); });
  CHECK(outcome == ingress_result::would_block);
  CHECK_FALSE(rt.failure(key.execution));
  check_empty_registration(rt);
  CHECK(rt.stats().pending_events == 0);
}

}  // namespace

TEST_CASE("Ready GPU work can pass two stalled same-generation finalizers even at seven slots",
          "[exchange][local_runtime][capacity][retirement_stress]")
{
  unsigned slots    = GENERATE(1u, 2u, 3u, 4u, 5u, 6u, 7u);
  unsigned stalls   = GENERATE(1u, 2u, 3u);
  unsigned adapters = GENERATE(0u, 1u, 2u, 3u);
  CAPTURE(slots, stalls, adapters);
  isolated_gpu_space gpu;
  stalled_releases blocked;
  auto opts       = manual_expiry_options();
  opts.background = make_exchange_background(slots);
  held_adapters held(opts);
  held.hold(adapters);
  blocked.block_first(opts, stalls);
  local_exchange_runtime rt(opts);
  absl::Cleanup open = [&] { blocked.gate.release(); };
  auto reg           = rt.register_attempt(a.execution);
  auto cancel        = reg.cancel;
  for (unsigned i = 0; i <= stalls; ++i)
    REQUIRE(rt.accept_batch(reg.handle, a, i, {gpu.batch()}) == ingress_result::accepted);
  gpu.stream.synchronize();
  REQUIRE(cancel.request_cancel());
  REQUIRE(wait_until_ready(
    [&] { return blocked.started == stalls + 1 && rt.stats().retained_batches == stalls; }, 2s));
  CHECK(rt.stats().pending_events == 0);
  std::move(open).Invoke();
  forget_and_require_empty(rt, a.execution);
  CHECK_FALSE(blocked.gate.timed_out.load());
  held.drain();
  CHECK(gpu.bytes() == 0);
}

TEST_CASE("A surplus release borrows only unassigned capacity and refunds the FIFO head",
          "[exchange][local_runtime][capacity][retirement_stress]")
{
  isolated_gpu_space gpu;
  auto opts       = manual_expiry_options();
  opts.background = make_exchange_background(7);
  held_adapters adapters(opts);
  adapters.hold(3);
  stalled_releases blocked;
  blocked.block_first(opts, 2);
  local_exchange_runtime rt(opts);
  absl::Cleanup resume = [&] {
    blocked.gate.release();
    adapters.release();
  };
  retire_batches(rt, a, gpu, 2);
  REQUIRE(wait_until_ready([&] { return blocked.started == 2; }, 2s));
  // Three adapters and a second blocked GPU release share four turns.
  // One real generation and one borrowed turn now leave five slots.
  for (unsigned i = 0; i < 5; ++i) {
    auto reg = rt.register_attempt({83, i});
    REQUIRE(rt.accept_batch(reg.handle, reg.handle.stream(1, 1, 2), 0, {gpu.batch()}) ==
            ingress_result::accepted);
  }
  auto head = rt.register_attempt(b.execution), tail = rt.register_attempt(c.execution);
  capacity_waiter first{head.handle}, second{tail.handle};
  auto version = first.snapshot();
  prepared_local_batch data{gpu.batch()};
  auto send = [&](auto& reg, auto key, auto& waiter) {
    return rt.try_accept_batch(reg.handle, key, 0, data, &waiter);
  };
  REQUIRE(send(head, b, first) == ingress_result::would_block);
  REQUIRE(send(tail, c, second) == ingress_result::would_block);
  adapters.gates.front().release();
  REQUIRE(wait_until_ready([&] { return first.snapshot() != version; }, 2s));
  CHECK(send(tail, c, second) == ingress_result::would_block);
  REQUIRE(send(head, b, first) == ingress_result::accepted);
  CHECK_FALSE(data.batch);
  CHECK(blocked.started == 2);
  std::move(resume).Invoke();
  adapters.drain();
  rt.shutdown();
  CHECK_FALSE(blocked.gate.timed_out.load());
  check_all_counters_zero(rt.stats());
  CHECK(gpu.bytes() == 0);
}

TEST_CASE("Four GPU generations can refund a ready owner while seven releases are blocked",
          "[exchange][local_runtime][capacity][retirement_stress]")
{
  isolated_gpu_space gpu;
  auto opts       = manual_expiry_options();
  opts.background = make_exchange_background();
  stalled_releases blocked;
  blocked.block_first(opts, 7);
  local_exchange_runtime rt(opts);
  absl::Cleanup open = [&] { blocked.gate.release(); };
  for (unsigned n = 1; n <= 4; ++n) {
    retire_batches(rt, a, gpu, 2);
    REQUIRE(wait_until_ready([&] { return blocked.started == 2 * n; }, 2s));
  }
  REQUIRE(wait_until_ready([&] { return rt.stats().retained_batches == 7; }, 2s));
  CHECK_FALSE(rt.wait_drained(0ms));
  std::move(open).Invoke();
  REQUIRE(rt.wait_drained(2s));
  CHECK_FALSE(blocked.gate.timed_out.load());
  check_all_counters_zero(rt.stats());
}
