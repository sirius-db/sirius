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

#include "exchange/local_channel.hpp"
#include "exchange_gpu_test_utils.hpp"
#include "sirius_context.hpp"
#include "utils/sirius_test_env.hpp"

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>
#include <duckdb.hpp>
#include <unistd.h>

#include <array>
#include <filesystem>
#include <fstream>
#include <future>
#include <iterator>
#include <optional>
#include <utility>

namespace {
using namespace sirius::exchange;
using namespace sirius::exchange::testing;
using namespace std::chrono_literals;

/// Isolated real SiriusContext fixture with an explicit max_concurrent_queries limit.
struct isolated_sirius_runtime {
  std::filesystem::path work_dir;
  std::unique_ptr<duckdb::DuckDB> db;
  std::unique_ptr<duckdb::Connection> conn;
  duckdb::SiriusContext* ctx{nullptr};
  cucascade::memory::memory_space* gpu_space{nullptr};

  explicit isolated_sirius_runtime(int max_concurrent_queries)
  {
    static std::atomic<std::uint64_t> next_id{0};
    auto const base_cfg = sirius::test::integration_config_path();
    REQUIRE(std::filesystem::exists(base_cfg));
    work_dir =
      std::filesystem::temp_directory_path() / ("sirius_b2_local_rt_" + std::to_string(::getpid()) +
                                                "_" + std::to_string(next_id.fetch_add(1)));
    std::filesystem::remove_all(work_dir);
    std::filesystem::create_directories(work_dir);

    std::ifstream input(base_cfg);
    REQUIRE(input.good());
    std::string yaml((std::istreambuf_iterator<char>(input)), {});
    auto const pos = yaml.find("sirius:");
    REQUIRE(pos != std::string::npos);
    yaml.insert(pos + 7, "\n  max_concurrent_queries: " + std::to_string(max_concurrent_queries));

    auto const cfg_path = work_dir / "sirius.yaml";
    {
      std::ofstream out(cfg_path);
      out << yaml;
      REQUIRE(out.good());
    }

    db   = sirius::test::open_sirius_db(nullptr, cfg_path);
    conn = std::make_unique<duckdb::Connection>(*db);
    ctx  = conn->context->registered_state->Get<duckdb::SiriusContext>("sirius_state").get();
    REQUIRE(ctx != nullptr);
    REQUIRE(ctx->get_config().max_concurrent_queries() == max_concurrent_queries);
    gpu_space = ctx->get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, 0);
    REQUIRE(gpu_space != nullptr);
  }

  ~isolated_sirius_runtime()
  {
    conn.reset();
    db.reset();
    sirius::test::trim_cuda_memory_pools_for_testing();
    std::error_code ec;
    std::filesystem::remove_all(work_dir, ec);
  }
};

// Streams outlive the Exchange runtime on every exit, including a failed
// query. The database in turn owns the memory space used by both streams.
struct streaming_exchange : isolated_sirius_runtime {
  rmm::cuda_stream producer_stream{rmm::cuda_stream::flags::non_blocking};
  rmm::cuda_stream consumer_stream{rmm::cuda_stream::flags::non_blocking};
  std::optional<rmm::cuda_stream> second_producer;
  test_attempt_host host;
  local_exchange_runtime rt{manual_expiry_options(host)};
  attempt_registration reg = rt.register_attempt({0x9090, 0x09});
  streaming_exchange() : isolated_sirius_runtime(2) {}

  // Called on the owning thread, including the concurrent query workers.
  static void finish_query(auto&& active)
  {
    auto retired = std::move(active).finish();
    if (retired.failure().has_value()) throw std::runtime_error("streaming query failed");
  }

  void retire()
  {
    host.mark_ended(reg.handle.execution());
    REQUIRE(rt.forget_if_current(reg.handle));
    REQUIRE(rt.wait_drained(5s));
    check_all_counters_zero(rt.stats());
    producer_stream.synchronize();
    if (second_producer) second_producer->synchronize();
    consumer_stream.synchronize();
  }
};

TEST_CASE_METHOD(
  streaming_exchange,
  "L09 (Test A): retired producer ActiveQueries preserve multi-batch, multi-sender EOS & sibling "
  "inbox",
  "[exchange][local_channel][lifetime]")
{
  auto& producer1_stream = second_producer.emplace(rmm::cuda_stream::flags::non_blocking);
  std::vector<std::weak_ptr<cucascade::data_batch>> tracked_batches;

  auto send = [&](local_channel& channel,
                  ::cuda::stream_ref stream,
                  std::vector<std::int64_t> const& values) {
    auto data = sirius::test::make_handoff_batch(*gpu_space, values, stream);
    tracked_batches.push_back(data);
    channel.send(std::move(data));
  };

  // Producer 0 runs inside its own real ActiveQuery, delivers 2 batches + EOS to main inbox
  // (edge 1, receiver 20) and 2 batches + EOS to sibling inbox (edge 2, receiver 21), then drops
  // channels and retires completely before Producer 1 or the receiver starts.
  {
    auto active0 = duckdb::SiriusContext::AdmittedQuery::acquire(*ctx).open("b2_local_producer_0");
    auto ch_main = rt.open_local(reg.handle, reg.handle.stream(1, 10, 20));
    auto ch_sib  = rt.open_local(reg.handle, reg.handle.stream(2, 10, 21));

    send(*ch_main, producer_stream, {101, 202, 303, 404});
    send(*ch_main, producer_stream, {505, 606});
    ch_main->finish();
    send(*ch_sib, producer_stream, {901, 902});
    send(*ch_sib, producer_stream, {903});
    ch_sib->finish();

    ch_main.reset();
    ch_sib.reset();
    finish_query(std::move(active0));
  }

  // Producer 0 has retired; none of its batches or sibling inbox may have been discarded.
  for (auto const& w : tracked_batches) {
    REQUIRE_FALSE(w.expired());
  }
  CHECK(rt.stats().inboxes == 2);
  CHECK(rt.stats().pending_events == 6);

  // Producer 1 runs in a second independent ActiveQuery, delivers 2 batches + EOS for sender 11
  // to the same main inbox, drops its channel, and retires before the receiver attaches.
  {
    auto active1 = duckdb::SiriusContext::AdmittedQuery::acquire(*ctx).open("b2_local_producer_1");
    auto ch_main = rt.open_local(reg.handle, reg.handle.stream(1, 11, 20));

    send(*ch_main, producer1_stream, {701, 702});
    send(*ch_main, producer1_stream, {801, 802, 803});
    ch_main->finish();

    ch_main.reset();
    finish_query(std::move(active1));
  }

  // Both producer ActiveQueries are completely retired; all 6 GPU batches and 3 EOS remain owned
  // by the independent local_exchange_runtime.
  REQUIRE(tracked_batches.size() == 6);
  for (auto const& w : tracked_batches) {
    REQUIRE_FALSE(w.expired());
  }
  CHECK(rt.stats().inboxes == 2);
  CHECK(rt.stats().pending_events == 9);

  // Receiver attaches later in its own independent ActiveQuery and drains every batch + EOS.
  {
    auto active_rx = duckdb::SiriusContext::AdmittedQuery::acquire(*ctx).open("b2_local_consumer");
    auto rec_main  = std::make_shared<event_recorder>();
    auto rec_sib   = std::make_shared<event_recorder>();
    auto bind_main = rt.attach(reg.handle, reg.handle.inbox(1, 20), {10, 11}, rec_main);
    auto bind_sib  = rt.attach(reg.handle, reg.handle.inbox(2, 21), {10}, rec_sib);
    REQUIRE(bind_main.bound());
    REQUIRE(bind_sib.bound());

    auto check_sender = [&](event_recorder& sink,
                            worker_t sender,
                            std::vector<std::int64_t> first,
                            std::vector<std::int64_t> second) {
      std::uint64_t sequence = 0;
      for (auto const& rows : {first, second}) {
        auto event = sink.pop_expected(event_kind::batch);
        CHECK(event.from == sender);
        CHECK(event.sequence == sequence);
        ++sequence;
        CHECK(read_int64_column(event.data, gpu_space, consumer_stream) == rows);
      }
      CHECK(sink.pop_expected(event_kind::end).from == sender);
    };
    REQUIRE(rec_main->snapshot().size() == 6);
    REQUIRE(rec_sib->snapshot().size() == 3);
    check_sender(*rec_main, 10, {101, 202, 303, 404}, {505, 606});
    check_sender(*rec_main, 11, {701, 702}, {801, 802, 803});
    check_sender(*rec_sib, 10, {901, 902}, {903});
    rec_main->clear();
    rec_sib->clear();
    bind_main.detach();
    bind_sib.detach();
    finish_query(std::move(active_rx));
  }

  retire();
  for (auto const& w : tracked_batches)
    CHECK(w.expired());
}

// Proves channel-level streaming only (receiver thread reads real GPU batch 0 rows while the
// producer ActiveQuery is still running and before batch 1 or EOS is sent). Does NOT substitute
// for B3 dual-fragment real-operator validation, M0b single-slot admission progress, or D6a/D6b
// end-to-end tests.
TEST_CASE_METHOD(
  streaming_exchange,
  "L09b (Test B): channel-level streaming consumes first batch on receiver thread before producer "
  "finishes",
  "[exchange][local_channel][lifetime]")
{
  auto stream = reg.handle.stream(1, 10, 20);
  auto inbox  = stream.inbox();

  auto consumer = std::make_shared<event_recorder>();

  auto const& cancel = reg.cancel;
  test_signal receiver_attached, allow_batch1;
  std::atomic<bool> cancel_admission{false};
  enum class phase { starting, producing, second_batch, eos, finished };
  std::atomic<phase> progress{phase::starting};
  auto const deadline = std::chrono::steady_clock::now() + 10s;
  auto interrupted    = [&] {
    return cancel_admission.load() || std::chrono::steady_clock::now() >= deadline;
  };
  auto interrupt = [&] {
    cancel_admission = true;
    receiver_attached.signal();
    allow_batch1.signal();
    cancel.request_cancel();
  };
  auto worker = [&](auto action) {
    return [&, action] {
      try {
        rmm::cuda_set_device_raii dev{rmm::cuda_device_id{0}};
        action();
      } catch (...) {
        interrupt();
        throw;
      }
    };
  };
  std::thread::id receiver_tid, producer_tid;
  std::array<std::thread::id, 2> callback_threads;
  std::array<std::vector<std::int64_t>, 2> rows;
  phase when_read = phase::starting;
  bool early_eos  = true;
  worker_t eos_sender{};
  auto receive = worker([&] {
    receiver_tid = std::this_thread::get_id();
    auto active =
      duckdb::SiriusContext::AdmittedQuery::acquire(*ctx, interrupted).open("b2_stream_receiver");
    auto binding = rt.attach(reg.handle, inbox, {10}, consumer);
    if (!binding.bound()) throw std::runtime_error("receiver failed to attach");
    receiver_attached.signal();
    for (std::size_t i = 0; i < 2; ++i) {
      auto event = consumer->wait_expected(event_kind::batch);
      if (event.sequence != i || event.from != 10)
        throw std::runtime_error("wrong live sender or sequence");
      callback_threads[i] = event.thread;
      rows[i]             = read_int64_column(event.data, gpu_space, consumer_stream);
      event.data.reset();
      if (i == 0) {
        // Snapshot progress only after the GPU read, before allowing any subsequent send.
        when_read = progress.load();
        early_eos = consumer->count(event_kind::end) != 0;
        allow_batch1.signal();
      }
    }
    eos_sender = consumer->wait_expected(event_kind::end).from;
    binding.detach();
    finish_query(std::move(active));
  });
  auto produce = worker([&] {
    producer_tid = std::this_thread::get_id();
    if (!receiver_attached.wait()) throw std::runtime_error("receiver attach timed out");
    auto active =
      duckdb::SiriusContext::AdmittedQuery::acquire(*ctx, interrupted).open("b2_stream_producer");
    progress = phase::producing;
    auto ch  = rt.open_local(reg.handle, stream);
    ch->send(sirius::test::make_handoff_batch<std::int64_t>(
      *gpu_space, {11, 22, 33, 44}, producer_stream));
    if (!allow_batch1.wait()) throw std::runtime_error("receiver did not consume batch 0");
    progress = phase::second_batch;
    ch->send(
      sirius::test::make_handoff_batch<std::int64_t>(*gpu_space, {55, 66, 77}, producer_stream));
    progress = phase::eos;
    ch->finish();
    ch.reset();
    finish_query(std::move(active));
    progress = phase::finished;
  });
  // The query admission deadline cannot wake an observer waiting on the
  // final EOS. Keep an independent failure flag and always join both tasks.
  test_signal finished;
  auto watchdog = std::async(std::launch::async, [&] {
    if (finished.wait(10s)) return false;
    interrupt();
    (void)rt.forget_if_current(reg.handle);
    return true;
  });
  std::exception_ptr failure;
  try {
    run_together(receive, produce);
  } catch (...) {
    failure = std::current_exception();
  }
  finished.signal();
  REQUIRE_FALSE(watchdog.get());
  if (failure) std::rethrow_exception(failure);
  CHECK(receiver_tid != producer_tid);
  for (auto tid : callback_threads)
    CHECK(tid == producer_tid);
  CHECK(rows[0] == std::vector<std::int64_t>{11, 22, 33, 44});
  CHECK(when_read == phase::producing);
  CHECK_FALSE(early_eos);
  CHECK(rows[1] == std::vector<std::int64_t>{55, 66, 77});
  CHECK(eos_sender == 10);
  CHECK(progress.load() == phase::finished);
  CHECK(host.reports().empty());

  consumer->clear();
  retire();
}

TEST_CASE("L09c (Test C): failure after partial delivery propagates error rather than clean EOS",
          "[exchange][local_channel][lifetime]")
{
  isolated_gpu_space gpu;
  auto const baseline = gpu.bytes();
  rmm::cuda_stream producer_stream{rmm::cuda_stream::flags::non_blocking};

  rmm::cuda_stream rx_stream{rmm::cuda_stream::flags::non_blocking};
  test_attempt_host host;
  local_exchange_runtime rt(manual_expiry_options(host));

  execution_id const attempt{0x9090, 0x0C};
  auto reg = rt.register_attempt(attempt);

  SECTION(
    "live partial delivery on independent receiver thread then sender fail() wakes with error")
  {
    auto consumer = std::make_shared<event_recorder>();
    auto binding  = rt.attach(reg.handle, reg.handle.inbox(1, 20), {10}, consumer);
    REQUIRE(binding.bound());
    auto ch = rt.open_local(reg.handle, reg.handle.stream(1, 10, 20));

    auto cancel = reg.cancel;
    test_signal batch0_read;
    auto cause          = make_error("producer failed after batch 0");
    auto receiver       = std::async(std::launch::async, [&] {
      absl::Cleanup unblock = [&] { batch0_read.signal(); };
      rmm::cuda_set_device_raii dev{rmm::cuda_device_id{0}};
      auto batch = consumer->wait_expected(event_kind::batch);
      auto rows  = read_int64_column(batch.data, &gpu.space, rx_stream);
      batch.data.reset();
      auto error = await_failure(consumer->signal(), batch0_read);
      rx_stream.synchronize();
      return std::pair{std::move(rows), error};
    });
    absl::Cleanup abort = [&] {
      cancel.request_cancel();
      (void)rt.forget_if_current(reg.handle);
    };
    ch->send(gpu.make_int64_batch({10, 20, 30}, producer_stream));
    REQUIRE(batch0_read.wait());
    ch->fail(cause);
    require_observer_ready(receiver, rt, reg.handle);
    auto [rows, error] = receiver.get();
    std::move(abort).Cancel();
    CHECK(rows == std::vector<std::int64_t>{10, 20, 30});
    CHECK(error == cause);
    CHECK(consumer->count(event_kind::end) == 0);
    CHECK(rt.failure(attempt) == cause);
    CHECK(host.require_single_report().error == cause);
    consumer->clear();
    binding.detach();
  }

  SECTION("arrive-first partial delivery then fail() then late attach() delivers error, not EOS")
  {
    auto ch = rt.open_local(reg.handle, reg.handle.stream(2, 10, 20));
    auto b0 = gpu.make_int64_batch({42, 43}, producer_stream);
    std::weak_ptr<cucascade::data_batch> b0_weak = b0;
    ch->send(std::move(b0));
    CHECK(rt.stats().pending_events == 1);

    auto cause = make_error("buffered partial failure");
    ch->fail(cause);
    require_retired(rt);
    CHECK(b0_weak.expired());
    CHECK(rt.stats().pending_events == 0);

    check_terminal_binding(rt, reg.handle, reg.handle.inbox(2, 20), cause, {10});
  }

  SECTION("failure across two senders preserves only EOS already delivered")
  {
    bool finished = false;
    SECTION("sibling has already sent EOS") { finished = true; }
    SECTION("both senders finish after failure") {}
    auto rec     = std::make_shared<event_recorder>();
    auto binding = rt.attach(reg.handle, reg.handle.inbox(3, 20), {10, 11}, rec);
    REQUIRE(binding.bound());
    auto required = rt.open_local(reg.handle, reg.handle.stream(3, 10, 20));
    auto sibling  = rt.open_local(reg.handle, reg.handle.stream(3, 11, 20));
    if (finished) {
      sibling->send(gpu.make_int64_batch({100}, producer_stream));
      sibling->finish();
    }
    required->send(gpu.make_int64_batch({200}, producer_stream));
    auto const cause = make_error("required sender 10 failed");
    required->fail(cause);
    CHECK_NOTHROW(required->finish());
    CHECK_NOTHROW(sibling->finish());
    CHECK(rt.accept_end(reg.handle, sibling->key()) == ingress_result::failed);
    for (auto* ch : {required.get(), sibling.get()}) {
      CHECK_THROWS_WITH(ch->send(gpu.batch()),
                        Catch::Matchers::ContainsSubstring("required sender 10 failed"));
    }
    auto const events = rec->snapshot();
    auto const offset = finished ? 2u : 0u;
    REQUIRE(events.size() == offset + 1);
    if (finished) {
      CHECK(events[0].kind == event_kind::batch);
      CHECK(events[0].from == 11);
      CHECK(events[1].kind == event_kind::end);
      CHECK(events[1].from == 11);
    }
    CHECK(events[offset].kind == event_kind::batch);
    CHECK(events[offset].from == 10);
    CHECK(rec->signal().stopped());
    CHECK(rec->signal().failure() == cause);
    CHECK(rt.failure(attempt) == cause);
    CHECK(host.require_single_report().error == cause);
  }

  host.mark_ended(attempt);
  forget_and_require_empty(rt, attempt);
  producer_stream.synchronize();
  CHECK(gpu.bytes() == baseline);
}

}  // namespace
