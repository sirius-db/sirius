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

#include "cudf/column_data_buffer.hpp"
#include "cudf/cudf_utils.hpp"
#include "exchange/local_channel.hpp"
#include "exchange_gpu_test_utils.hpp"
#include "utils/sirius_test_env.hpp"

#include <cudf/null_mask.hpp>

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>

#include <array>
#include <functional>
#include <future>
#include <utility>

namespace {
using namespace sirius::exchange;
using namespace sirius::exchange::testing;
using namespace std::chrono_literals;

class rebind_observer_repr : public cucascade::gpu_table_representation {
 public:
  using gpu_table_representation::gpu_table_representation;

  void rebind_stream(::cuda::stream_ref stream) override
  {
    last_rebound_stream       = stream.get();
    consumer_status_at_rebind = cudaStreamQuery(stream.get());
    gpu_table_representation::rebind_stream(stream);
  }

  cudaStream_t last_rebound_stream{nullptr};
  std::optional<cudaError_t> consumer_status_at_rebind;
};

enum class delivery { owned, copied, produce_on_admission };

void check_handoff(delivery mode)
{
  isolated_gpu_space gpu;
  auto const baseline = gpu.bytes();
  rmm::cuda_stream copy_stream, consumer_stream;
  std::atomic<bool> illegal{};
  local_exchange_runtime rt(manual_expiry_options());
  auto handle = rt.register_attempt({0x10, 0x10}).handle;
  auto ch     = rt.open_local(handle, handle.stream(1, 1, 2));
  std::vector<std::int64_t> const rows{7, 14, 21, 28};
  auto backing        = gpu.make_int64_batch(rows, gpu.stream);
  bool const borrowed = mode != delivery::owned;
  auto input =
    borrowed ? make_thread_bound_view_batch(backing, gpu.space, gpu.stream, illegal) : backing;
  auto const input_id   = input->get_batch_id();
  auto const* input_ptr = sirius::get_cudf_table_view(*input).column(0).head();
  if (borrowed) {
    REQUIRE(backing->get_state() == cucascade::batch_state::read_only);
    CHECK_THROWS_AS(ch->send(input), sirius::invalid_input_exception);
  }
  std::weak_ptr<cucascade::data_batch> original;
  std::uint64_t id{};
  auto produce = [&] {
    auto token = borrowed ? sirius::test::producer_copy(std::move(input), gpu.space, copy_stream)
                          : prepare_local_handoff(std::move(input));
    auto const& payload = token.view();
    id                  = payload.batch->get_batch_id();
    original            = payload.batch;
    CHECK((id == input_id) == !borrowed);
    CHECK(payload.logical_bytes == rows.size() * sizeof(std::int64_t));
    CHECK(payload.resident_gpu_bytes == 256);
    if (!borrowed) check_same_owner(payload.batch, backing);
    return token;
  };
  if (mode == delivery::produce_on_admission) {
    REQUIRE(ch->try_send_from(produce) == ingress_result::accepted);
  } else {
    ch->send_prepared(produce());
  }
  ch->finish();
  REQUIRE_FALSE(input);
  if (borrowed) CHECK(backing->get_state() == cucascade::batch_state::idle);
  backing.reset();
  REQUIRE_FALSE(illegal.load());
  REQUIRE_FALSE(original.expired());
  REQUIRE(rt.stats().resident_gpu_bytes == 256);

  // The receiver runs on a different CPU thread and CUDA stream. It sees
  // only the owned result after all producer-side aliases are gone.
  {
    auto receiver              = std::async(std::launch::async, [&] {
      rmm::cuda_set_device_raii dev{rmm::cuda_device_id{0}};
      auto rec     = std::make_shared<event_recorder>();
      auto binding = rt.attach(handle, handle.inbox(1, 2), {1}, rec);
      auto events  = rec->snapshot();
      if (events.size() != 2 || events[0].kind != event_kind::batch || !events[0].data ||
          events[1].kind != event_kind::end)
        throw std::runtime_error("expected one batch followed by EOS");
      auto batch = events[0].data;
      return std::pair{batch, read_int64_column(batch, &gpu.space, consumer_stream)};
    });
    auto const [batch, values] = receiver.get();
    check_same_owner(batch, original);
    CHECK(batch->get_batch_id() == id);
    if (!borrowed) CHECK(sirius::get_cudf_table_view(*batch).column(0).head() == input_ptr);
    CHECK(values == rows);
  }
  forget_and_require_empty(rt, ch->key().execution);
  CHECK(original.expired());
  CHECK_FALSE(illegal.load());
  gpu.stream.synchronize();
  copy_stream.synchronize();
  consumer_stream.synchronize();
  CHECK(gpu.bytes() == baseline);
}

TEST_CASE("L10: runtime-owned GPU batch hands off zero-copy across threads and streams",
          "[exchange][local_channel][lifetime]")
{
  check_handoff(delivery::owned);
}

TEST_CASE("L11: reject raw views and materialize on the legal producer thread",
          "[exchange][local_channel][lifetime]")
{
  check_handoff(GENERATE(delivery::copied, delivery::produce_on_admission));
}

TEST_CASE("L12: raw, prepared and direct paths reject invalid GPU ownership",
          "[exchange][local_channel][lifetime]")
{
  isolated_gpu_space gpu;
  local_exchange_runtime rt(manual_expiry_options());
  stream_key const key{{0x12, 0x12}, 1, 1, 2};
  auto reg           = rt.register_attempt(key.execution);
  auto ch            = rt.open_local(reg.handle, key);
  auto reject_forged = [&](auto const& batch) {
    prepared_local_batch forged{batch, 16, 256};
    CHECK_THROWS_AS(ch->send_prepared(forged), sirius::invalid_input_exception);
    CHECK_THROWS_AS(rt.accept_batch(reg.handle, {key.execution, 1, 2, 2}, 0, forged),
                    sirius::invalid_input_exception);
  };
  SECTION("missing writer event")
  {
    auto batch = gpu.without_writer_event();
    CHECK_THROWS_AS(ch->send(batch), sirius::invalid_input_exception);
    reject_forged(batch);
  }
  SECTION("unknown owner, null stream and forged view")
  {
    auto owned = gpu.make_int64_batch({1, 2}, gpu.stream);
    std::atomic<bool> illegal_destroy{false};
    auto view = make_thread_bound_view_batch(owned, gpu.space, gpu.stream, illegal_destroy);
    CHECK_THROWS_AS(ch->try_send(view), sirius::invalid_input_exception);
    CHECK_THROWS_AS(ch->try_send_from([&] { return prepare_local_handoff(view); }),
                    sirius::invalid_input_exception);
    CHECK_THROWS_AS(
      sirius::test::producer_copy(view, gpu.space, ::cuda::stream_ref{cudaStream_t{nullptr}}),
      sirius::invalid_input_exception);
    reject_forged(view);
    view.reset();
    CHECK(owned->get_state() == cucascade::batch_state::idle);
    CHECK_FALSE(illegal_destroy.load());
  }
  CHECK_FALSE(rt.failure(key.execution));
  CHECK(rt.stats().inboxes == 0);
  forget_and_require_empty(rt, key.execution);
  gpu.stream.synchronize();
  CHECK(gpu.bytes() == 0);
}

TEST_CASE("A synchronous consumer can discard a batch with an outstanding device read",
          "[exchange][local_channel][writer_ordering]")
{
  struct discard_consumer final : event_recorder {
    void on_batch(worker_t, std::uint64_t, batch_offer& offer) override
    {
      if (read) { offer.borrow().to_read_only().record_reader_event(*read); }
      if (remote_drop) {
        std::async(std::launch::async, [data = offer.borrow().shared_from_this()]() mutable {
          data.reset();
        }).get();
      }
    }
    rmm::cuda_stream* read{};
    bool remote_drop{};
  };
  isolated_gpu_space gpu;
  rmm::cuda_stream reader{rmm::cuda_stream::flags::non_blocking};
  local_exchange_runtime rt(manual_expiry_options());
  stream_key const key{{99, 1}, 1, 1, 2};
  auto sink    = std::make_shared<discard_consumer>();
  auto reg     = rt.register_attempt(key.execution);
  auto binding = rt.attach(reg.handle, key.inbox(), {1}, sink);
  auto ch      = rt.open_local(reg.handle, key);
  auto batch   = gpu.batch();
  gpu.stream.synchronize();
  cuda_delay_gate gate{reader};
  REQUIRE(wait_atomic(gate.entered));
  SECTION("earlier reader") { batch->to_read_only().record_reader_event(reader); }
  SECTION("consumer starts a read") { sink->read = &reader; }
  SECTION("a different thread drops the consumer reference before callback return")
  {
    sink->read        = &reader;
    sink->remote_drop = true;
  }
  auto task             = std::async(std::launch::async, [&, b = std::move(batch)]() mutable {
    ch->send(std::move(b));
    ch->finish();
    reg.cancel.request_cancel();
    rt.forget(key.execution);
  });
  absl::Cleanup unblock = [&] { gate.open(); };
  REQUIRE(task.wait_for(2s) == std::future_status::ready);
  task.get();
  CHECK(sink->count(event_kind::end) == 1);
  CHECK(sink->signal().failure());
  CHECK(rt.stats().pending_events == 0);
  CHECK(rt.stats().resident_gpu_bytes == 256);
  CHECK_FALSE(rt.wait_drained(1ms));
  std::move(unblock).Invoke();
  REQUIRE(rt.wait_drained(5s));
  CHECK_FALSE(gate.timed_out.load());
  check_all_counters_zero(rt.stats());
  CHECK(gpu.bytes() == 0);
}

TEST_CASE("L14c: cancel a local send while its writer is still pending",
          "[exchange][local_channel][writer_ordering]")
{
  isolated_gpu_space gpu;
  local_exchange_runtime rt(manual_expiry_options());
  execution_id const attempt{0x2968, 14};
  auto reg = rt.register_attempt(attempt);
  auto ch  = rt.open_local(reg.handle, reg.handle.stream(1, 1, 2));
  check_pending_cancellation(gpu, rt, reg, [&](auto batch) {
    ch->send(std::move(batch));
    ch->finish();
    return ingress_result::accepted;
  });
}

TEST_CASE("L13/L14: pending writer through real local_channel orders consumer read and reuse",
          "[exchange][local_channel][writer_ordering]")
{
  if (!sirius::test::has_gpus(1)) { SKIP("Requires a CUDA GPU"); }

  constexpr cudf::size_type kRows = 640;
  using values_t                  = std::array<std::int64_t, kRows>;
  values_t produced{};
  values_t sentinel{};
  produced.fill(42);
  sentinel.fill(7);

  bool pending_reader = false;
  bool check_reuse    = false;
  bool drop_early     = false;
  SECTION("L13: consumer lock_and_prepare_batch waits on pending writer without pre-sync") {}
  SECTION("L14a: pending reader skips rebind but still orders consumer read after writer")
  {
    pending_reader = true;
  }
  SECTION("L14b: releasing the last consumer before writer completion prevents early reuse")
  {
    drop_early = true;
  }
  SECTION("L14b: after completion the consumer can rebind and reuse the original address")
  {
    check_reuse = true;
  }

  isolated_gpu_space gpu;
  rmm::cuda_stream producer{rmm::cuda_stream::flags::non_blocking};
  rmm::cuda_stream consumer{rmm::cuda_stream::flags::non_blocking};
  auto const pool             = gpu.space.get_default_allocator();
  auto const default_resource = cudf::get_current_device_resource_ref();
  auto make_col               = [&](::cuda::stream_ref s, rmm::device_async_resource_ref mr) {
    return cudf::make_numeric_column(
      cudf::data_type{cudf::type_id::INT64}, kRows, cudf::mask_state::UNALLOCATED, s, mr);
  };

  auto source   = make_col(producer, default_resource);
  auto clean    = make_col(consumer, default_resource);
  auto readback = make_col(consumer, default_resource);
  REQUIRE(cudaMemcpyAsync(source->mutable_view().head<void>(),
                          produced.data(),
                          sizeof(produced),
                          cudaMemcpyHostToDevice,
                          producer.value()) == cudaSuccess);
  REQUIRE(cudaMemcpyAsync(clean->mutable_view().head<void>(),
                          sentinel.data(),
                          sizeof(sentinel),
                          cudaMemcpyHostToDevice,
                          consumer.value()) == cudaSuccess);
  producer.synchronize();
  consumer.synchronize();
  auto const pool_baseline = gpu.bytes();

  auto original                = make_col(producer, pool);
  auto* const original_address = original->mutable_view().head<void>();
  REQUIRE(cudaMemcpyAsync(original_address,
                          sentinel.data(),
                          sizeof(sentinel),
                          cudaMemcpyHostToDevice,
                          producer.value()) == cudaSuccess);
  producer.synchronize();

  local_exchange_runtime rt(manual_expiry_options());
  execution_id const attempt{0x2968, 13};
  auto rec = std::make_shared<event_recorder>();
  std::shared_ptr<cucascade::data_batch> delivered;
  std::future<void> dropping;
  cuda_delay_gate gate{producer};
  absl::Cleanup release_gate = [&] {
    gate.open();
    consumer.synchronize_no_throw();
  };

  REQUIRE(cudaMemcpyAsync(original_address,
                          source->view().head<void>(),
                          sizeof(produced),
                          cudaMemcpyDeviceToDevice,
                          producer.value()) == cudaSuccess);

  std::vector<std::unique_ptr<cudf::column>> cols;
  cols.push_back(std::move(original));
  auto repr = std::make_unique<rebind_observer_repr>(
    std::make_unique<cudf::table>(std::move(cols)), gpu.space, producer);
  auto const* probe = repr.get();
  auto batch        = cucascade::data_batch::make(sirius::get_next_batch_id(), std::move(repr));
  std::weak_ptr<cucascade::data_batch> batch_weak = batch;

  REQUIRE(wait_atomic(gate.entered));
  REQUIRE(cudaEventQuery(probe->get_writer_event()) == cudaErrorNotReady);
  REQUIRE(cudaStreamQuery(consumer.value()) == cudaSuccess);

  if (pending_reader) { batch->to_read_only().record_reader_event(producer); }

  // Deliver through the real channel into its attempt-owned inbox without syncing.
  auto reg = rt.register_attempt(attempt);
  auto ch  = rt.open_local(reg.handle, {attempt, 1, 1, 2});
  ch->send(std::move(batch));
  ch->finish();
  REQUIRE(cudaEventQuery(probe->get_writer_event()) == cudaErrorNotReady);

  auto binding = rt.attach(reg.handle, {attempt, 1, 2}, {1}, rec);
  auto events  = rec->snapshot();
  REQUIRE(events.size() == 2);
  REQUIRE(events[0].kind == event_kind::batch);
  // Writer MUST still be in-flight on arrival at consumer!
  REQUIRE(cudaEventQuery(probe->get_writer_event()) == cudaErrorNotReady);

  delivered = std::move(events[0].data);
  events.clear();
  rec->clear();

  auto prepared = sirius::pipeline::lock_and_prepare_batch(delivered, &gpu.space, consumer);
  REQUIRE(prepared.has_value());
  REQUIRE(std::holds_alternative<sirius::pipeline::lock_to_existing_batch>(*prepared));
  // The writer fence itself excludes a mutable rebind, even without a prior reader.
  CHECK_FALSE(probe->consumer_status_at_rebind.has_value());
  REQUIRE(cudaStreamQuery(consumer.value()) == cudaErrorNotReady);
  REQUIRE(cudaEventQuery(probe->get_writer_event()) == cudaErrorNotReady);

  auto& lock           = std::get<sirius::pipeline::lock_to_existing_batch>(*prepared).ro_lock;
  auto const& gpu_repr = lock.get_data()->cast<cucascade::gpu_table_representation>();
  REQUIRE(cudaMemcpyAsync(readback->mutable_view().head<void>(),
                          gpu_repr.get_table_view().column(0).head<void>(),
                          sizeof(produced),
                          cudaMemcpyDeviceToDevice,
                          consumer.value()) == cudaSuccess);
  lock.record_reader_event(consumer);
  prepared.reset();
  if (drop_early) {
    // Consumer owns the last reference as soon as delivery returns.
    CHECK(rt.stats().retained_batches == 0);
    CHECK(rt.stats().resident_gpu_bytes == 0);
    dropping = std::async(std::launch::async, [b = std::move(delivered)]() mutable { b.reset(); });
    REQUIRE(wait_until_ready([&] { return batch_weak.expired(); }));
    CHECK(dropping.wait_for(20ms) == std::future_status::timeout);
    CHECK(gpu.bytes() > pool_baseline);
    auto candidate = make_col(consumer, pool);
    CHECK(candidate->mutable_view().head<void>() != original_address);
  }
  std::move(release_gate).Invoke();
  if (drop_early) { dropping.get(); }
  REQUIRE_FALSE(gate.timed_out.load());

  values_t actual{};
  REQUIRE(cudaMemcpyAsync(actual.data(),
                          readback->view().head<void>(),
                          sizeof(actual),
                          cudaMemcpyDeviceToHost,
                          consumer.value()) == cudaSuccess);
  consumer.synchronize();
  CHECK(actual == produced);

  if (check_reuse) {
    // The reader fence may complete just after the producer and consumer streams do.
    REQUIRE(wait_until_ready([&] { return delivered->try_to_mutable().has_value(); }));
    auto rebound = sirius::pipeline::lock_and_prepare_batch(delivered, &gpu.space, consumer);
    REQUIRE(rebound.has_value());
    REQUIRE(probe->consumer_status_at_rebind.has_value());
    CHECK(probe->last_rebound_stream == consumer.value());
  }
  delivered.reset();
  binding.detach();
  forget_and_require_empty(rt, attempt);
  CHECK(batch_weak.expired());
  CHECK(gpu.bytes() == pool_baseline);

  if (check_reuse) {
    std::vector<std::unique_ptr<cudf::column>> candidates;
    void* replacement = nullptr;
    for (int i = 0; i < 8 && replacement != original_address; ++i) {
      candidates.push_back(make_col(consumer, pool));
      replacement = candidates.back()->mutable_view().head<void>();
    }
    REQUIRE(replacement == original_address);
    REQUIRE(cudaMemcpyAsync(replacement,
                            clean->view().head<void>(),
                            sizeof(sentinel),
                            cudaMemcpyDeviceToDevice,
                            consumer.value()) == cudaSuccess);
    REQUIRE(
      cudaMemcpyAsync(
        actual.data(), replacement, sizeof(actual), cudaMemcpyDeviceToHost, consumer.value()) ==
      cudaSuccess);
    consumer.synchronize();
    CHECK(actual == sentinel);
    candidates.clear();
    CHECK(gpu.bytes() == pool_baseline);
  }
}

TEST_CASE("L15: aligned charges isolate inbox, attempt and runtime limits",
          "[exchange][local_channel]")
{
  isolated_gpu_space gpu;
  test_attempt_host host;
  auto opts = manual_expiry_options(host);
  execution_id const a{0x15, 2}, b{0x15, 3};
  opts.limits.per_attempt.max_resident_gpu_bytes = 512;
  opts.limits.per_runtime.max_resident_gpu_bytes = 768;
  std::string tier;
  SECTION("two small batches fit the logical cap but exceed the aligned inbox cap")
  {
    opts.limits.per_inbox.max_logical_bytes      = 1024;
    opts.limits.per_inbox.max_resident_gpu_bytes = 300;
    tier                                         = "inbox";
  }
  SECTION("sibling inboxes share an attempt limit") { tier = "attempt"; }
  SECTION("separate attempts share the runtime limit") { tier = "runtime"; }
  local_exchange_runtime rt(std::move(opts));
  auto reg     = rt.register_attempt(a);
  auto first   = rt.open_local(reg.handle, {a, 1, 1, 10});
  auto sibling = rt.open_local(reg.handle, {a, 2, 1, 11});
  auto reg_b   = rt.register_attempt(b);
  auto other   = rt.open_local(reg_b.handle, {b, 1, 1, 10});
  first->send(gpu.make_int32_batch({1, 2, 3, 4}, gpu.stream));
  CHECK(rt.stats().logical_bytes == 16);
  CHECK(rt.stats().resident_gpu_bytes == 256);
  if (tier != "inbox") { sibling->send(gpu.batch()); }
  if (tier == "runtime") { other->send(gpu.batch()); }
  auto& rejected = tier == "runtime" ? other : first;
  CHECK_THROWS_WITH(rejected->send(gpu.batch()),
                    Catch::Matchers::ContainsSubstring(tier + " resident_gpu_bytes"));
  CHECK(host.require_single_report().execution == rejected->key().execution);
  if (tier == "runtime") {
    CHECK_FALSE(rt.failure(a));
    REQUIRE(wait_until_ready([&] { return rt.stats().resident_gpu_bytes == 512; }));
  } else {
    require_retired(rt);
    other->send(gpu.batch());
    rt.open_local(reg_b.handle, {b, 2, 1, 11})->send(gpu.batch());
    CHECK(rt.stats().resident_gpu_bytes == 512);
    CHECK_FALSE(rt.failure(b));
  }
  rt.forget(a);
  forget_and_require_empty(rt, b);
  CHECK(gpu.bytes() == 0);
}

TEST_CASE_METHOD(exchange_gpu_test,
                 "Receiver charges only validated owned storage",
                 "[exchange][local_channel][audit][exchange_producer]")
{
  SECTION("forged zero-byte prepared_local_batch cannot bypass byte budgets")
  {
    bool const direct                       = GENERATE(false, true);
    auto opts                               = manual_expiry_options();
    opts.limits.per_inbox.max_logical_bytes = 100;
    local_exchange_runtime rt(opts);
    auto handle = rt.register_attempt({0x9c, 1}).handle;
    auto key    = handle.stream(1, 1, 10);
    prepared_local_batch forged{gpu.make_int64_batch(std::vector<std::int64_t>(32, 7), stream)};
    if (direct) {
      CHECK(rt.accept_batch(handle, key, 0, std::move(forged)) == ingress_result::failed);
    } else {
      auto ch = rt.open_local(handle, key);
      CHECK_THROWS_AS(ch->send_prepared(std::move(forged)), sirius::internal_exception);
    }
    REQUIRE(rt.failure(key.execution));
    CHECK_THAT(error_text(rt.failure(key.execution)),
               Catch::Matchers::ContainsSubstring("logical_bytes"));
    forget_and_require_empty(rt, key.execution);
  }

  SECTION("only the owned result consumes the receiver budget")
  {
    bool fits                               = GENERATE(false, true);
    auto opts                               = manual_expiry_options();
    opts.limits.per_inbox.max_logical_bytes = fits ? 16 : 15;
    local_exchange_runtime rt(opts);
    execution_id const id{46, 2};
    auto ch = rt.open_local(rt.register_attempt(id).handle, {id, 1, 1, 2});
    std::atomic<bool> illegal{};
    auto view = make_thread_bound_view_batch(rows({4}), gpu.space, stream, illegal, true);
    auto result =
      ch->try_send_from([&] { return sirius::test::producer_copy(view, gpu.space, stream); });
    CHECK(result == (fits ? ingress_result::accepted : ingress_result::failed));
    CHECK(rt.stats().logical_bytes == (fits ? 16 : 0));
    CHECK(rt.stats().resident_gpu_bytes == (fits ? 512 : 0));
    view.reset();
    CHECK_FALSE(illegal);
    forget_and_require_empty(rt, id);
  }
  check_released();
}

TEST_CASE("Last-owner GPU writer safety across rejection, detach and terminal states",
          "[exchange][local_channel][writer_ordering][lifetime]")
{
  if (!sirius::test::has_gpus(1)) { SKIP("Requires a CUDA GPU"); }

  isolated_gpu_space gpu;

  enum class exit_kind {
    cancelled,
    forgotten,
    shutdown,
    budget_rejected,
    receiver_detached,
    sequence_rejected,
    undeclared_sender,
    post_eos_sender,
    enqueue_failed
  };
  using enum exit_kind;
  struct scenario {
    exit_kind kind;
    char const* name;
    char const* message = nullptr;
  };
  static constexpr scenario cases[]{{cancelled, "cancelled", "host cancelled attempt"},
                                    {forgotten, "forgotten", "already ended"},
                                    {shutdown, "shut down", "shut down"},
                                    {budget_rejected, "budget rejected", "resident_gpu_bytes"},
                                    {receiver_detached, "receiver detached"},
                                    {sequence_rejected, "sequence rejected"},
                                    {undeclared_sender, "undeclared sender"},
                                    {post_eos_sender, "post-EOS sender"},
                                    {enqueue_failed, "enqueue failed"}};
  for (auto [kind, name, message] : cases)
    DYNAMIC_SECTION(name)
    {
      execution_id const attempt{0x2988, 100};
      auto opts = manual_expiry_options();
      if (kind == budget_rejected) {
        opts.limits.per_inbox.max_resident_gpu_bytes = 1;
      } else if (kind == enqueue_failed) {
        opts.hooks.on_before_enqueue = [](inbox_key const&, worker_t, bool eos) {
          if (!eos) { throw std::bad_alloc{}; }
        };
      }
      local_exchange_runtime rt(std::move(opts));
      consumer_binding binding;
      worker_t const sender_id = (kind == undeclared_sender) ? worker_t{99} : worker_t{1};
      auto reg                 = rt.register_attempt(attempt);
      auto ch                  = rt.open_local(reg.handle, {attempt, 1, sender_id, 10});

      if (kind == cancelled) {
        REQUIRE(reg.cancel.request_cancel());
      } else if (kind == forgotten) {
        forget_and_require_empty(rt, attempt);
      } else if (kind == shutdown) {
        rt.shutdown();
      } else if (kind == receiver_detached) {
        rt.attach(reg.handle, {attempt, 1, 10}, {1}, std::make_shared<event_recorder>()).detach();
      } else if (kind == sequence_rejected) {
        auto rec  = std::make_shared<event_recorder>();
        binding   = rt.attach(reg.handle, {attempt, 1, 10}, {1}, rec);
        auto seed = gpu.batch(1);
        gpu.stream.synchronize();
        ch->send(std::move(seed));
        rec->clear();
        require_retired(rt);
        gpu.stream.synchronize();
        REQUIRE(gpu.bytes() == 0);
      } else if (kind == undeclared_sender || kind == post_eos_sender) {
        binding = rt.attach(reg.handle, {attempt, 1, 10}, {1}, std::make_shared<event_recorder>());
        if (kind == post_eos_sender) ch->finish();
      }
      auto const seq = kind == sequence_rejected ? std::optional<std::uint64_t>{7} : std::nullopt;
      auto send      = [&] {
        sirius::test::check_pending_writer_release(
          gpu, [&](auto input) { ch->send(std::move(input), seq); });
      };
      if (message)
        CHECK_THROWS_WITH(send(), Catch::Matchers::ContainsSubstring(message));
      else if (kind == receiver_detached)
        REQUIRE_NOTHROW(send());
      else if (kind == enqueue_failed)
        CHECK_THROWS_AS(send(), std::bad_alloc);
      else
        CHECK_THROWS_AS(send(), sirius::invalid_input_exception);
      binding.detach();
      forget_and_require_empty(rt, attempt);
    }
}

}  // namespace
