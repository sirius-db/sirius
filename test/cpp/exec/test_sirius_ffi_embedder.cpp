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

// Public sirius::ffi Context and Fragment methods only.
// Builds Substrait in the test because the FFI has no SQL helper.
// Covers a result fragment, a relay_from chain, several fragments built before any runs (on one
// and on two threads), build() and run()/drop on different threads, drop after build(), a build()
// that fails after setup, execute_substrait, and fragments built and run at the same time. Spec
// errors and failed-build rollback live in test_streaming_fragment.cpp and
// test_sirius_ffi_fragment.cpp.

#include "sirius/ffi.hpp"
#include "sirius_ffi_testing.hpp"
#include "utils/free_port.hpp"
#include "utils/parquet_fixture_utils.hpp"
#include "utils/sirius_test_env.hpp"

#include <catch.hpp>
#include <duckdb.hpp>  // IWYU pragma: keep
#include <duckdb/common/arrow/arrow.hpp>
#include <substrait/plan.pb.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <filesystem>
#include <future>
#include <memory>
#include <mutex>
#include <source_location>
#include <string>
#include <thread>
#include <vector>

namespace fs = std::filesystem;

namespace {

fs::path isolated_memory_config_path()
{
  std::source_location loc = std::source_location::current();
  return fs::path(loc.file_name()).parent_path().parent_path() / "scan" / "memory.yaml";
}

/// The isolated config, admitting two queries at once: fragments that run at the same time each
/// hold an admission permit.
std::string two_query_config_path(sirius::test::scratch_dir const& scratch)
{
  return sirius::test::write_config_admitting(
           isolated_memory_config_path(), 2, scratch.file("two_queries.yaml"))
    .string();
}

std::string serialize_plan(substrait::Plan const& plan)
{
  std::string bytes;
  REQUIRE(plan.SerializeToString(&bytes));
  return bytes;
}

std::string local_files_plan(std::string const& path)
{
  substrait::Plan plan;
  auto* root = plan.add_relations()->mutable_root();
  root->add_names("a");
  auto* item = root->mutable_input()->mutable_read()->mutable_local_files()->add_items();
  item->set_uri_file(path);
  item->mutable_parquet();
  return serialize_plan(plan);
}

std::string stream_read_plan(std::uint64_t stream_id)
{
  substrait::Plan plan;
  auto* root = plan.add_relations()->mutable_root();
  root->add_names("a");
  auto* read = root->mutable_input()->mutable_read();
  read->mutable_named_table()->add_names(*sirius::ffi::stream_view_name(stream_id));
  auto* schema = read->mutable_base_schema();
  schema->add_names("a");
  auto* st = schema->mutable_struct_();
  st->set_nullability(::substrait::Type_Nullability_NULLABILITY_REQUIRED);
  st->add_types()->mutable_i64()->set_nullability(
    ::substrait::Type_Nullability_NULLABILITY_NULLABLE);
  return serialize_plan(plan);
}

// Writes `values` (a SQL VALUES list of BIGINTs) as a one-column parquet file with column a.
void write_i64_parquet(std::string const& path, std::string const& values)
{
  sirius::test::scoped_sirius_disable disable;
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto copied = con.Query("COPY (SELECT * FROM (VALUES " + values + ") t(a)) TO " +
                          sirius::test::sql_literal(path) + " (FORMAT PARQUET)");
  REQUIRE(copied);
  REQUIRE_FALSE(copied->HasError());
}

void write_ids_parquet(std::string const& path)
{
  write_i64_parquet(path, "(1::BIGINT), (2::BIGINT), (3::BIGINT), (4::BIGINT), (5::BIGINT)");
}

void release_if(ArrowArrayStream& stream)
{
  if (stream.release) { stream.release(&stream); }
}

const ArrowArray* first_column(ArrowArray const& batch)
{
  if (batch.n_children >= 1 && batch.children != nullptr && batch.children[0] != nullptr) {
    return batch.children[0];
  }
  return &batch;
}

std::vector<std::int64_t> collect_i64_column(ArrowArrayStream& stream)
{
  ArrowSchema schema{};
  REQUIRE(stream.get_schema != nullptr);
  REQUIRE(stream.get_schema(&stream, &schema) == 0);
  if (schema.release) { schema.release(&schema); }

  std::vector<std::int64_t> out;
  for (;;) {
    ArrowArray batch{};
    REQUIRE(stream.get_next(&stream, &batch) == 0);
    if (batch.release == nullptr) { break; }
    auto const* col = first_column(batch);
    REQUIRE(col->n_buffers >= 2);
    REQUIRE(col->buffers[1] != nullptr);
    auto const* data = static_cast<std::int64_t const*>(col->buffers[1]);
    for (std::int64_t i = 0; i < col->length; ++i) {
      out.push_back(data[i + col->offset]);
    }
    batch.release(&batch);
  }
  release_if(stream);
  return out;
}

std::vector<std::int64_t> result_i64s(sirius::ffi::Fragment& fragment)
{
  ArrowArrayStream stream{};
  fragment.result_to_arrow(reinterpret_cast<std::uintptr_t>(&stream));
  return collect_i64_column(stream);
}

}  // namespace

TEST_CASE("FFI leaf result_to_arrow returns parquet rows", "[isolated_context][sirius_ffi]")
{
  sirius::test::scratch_dir scratch("ffi_embedder_leaf");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);

  auto ctx    = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  auto result = sirius::ffi::make_fragment(*ctx);
  result->build(local_files_plan(path));
  result->run();
  REQUIRE(result_i64s(*result) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI a result stream outlives its Fragment", "[isolated_context][sirius_ffi]")
{
  sirius::test::scratch_dir scratch("ffi_embedder_stream_outlives_fragment");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);

  auto ctx    = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  auto result = sirius::ffi::make_fragment(*ctx);
  result->build(local_files_plan(path));
  result->run();
  ArrowArrayStream stream{};
  result->result_to_arrow(reinterpret_cast<std::uintptr_t>(&stream));
  // The Fragment's connection goes with it; the stream keeps what it reads from.
  result.reset();
  REQUIRE(collect_i64_column(stream) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI make_context_with_exchange checks the worker, and a world of one runs a fragment",
          "[isolated_context][sirius_ffi]")
{
  auto const config = isolated_memory_config_path().string();
  CHECK_THROWS_AS(sirius::ffi::make_context_with_exchange(config, "", 0), std::invalid_argument);
  CHECK_THROWS_AS(sirius::ffi::make_context_with_exchange(config, "127.0.0.1:27001", 1),
                  std::invalid_argument);

  sirius::test::scratch_dir scratch("ffi_embedder_world_of_one");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  auto ctx    = sirius::ffi::make_context_with_exchange(config, "127.0.0.1:27001", 0);
  auto result = sirius::ffi::make_fragment(*ctx);
  result->build(local_files_plan(path));
  result->run();
  REQUIRE(result_i64s(*result) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI fragments exchange rows through their exchange edges, and the host ends the query",
          "[isolated_context][sirius_ffi]")
{
  sirius::test::scratch_dir scratch("ffi_embedder_exchange_edges");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  // A world of one: the worker's exchange hands its own batches over, so one process covers both
  // ends of an edge.
  auto ctx = sirius::ffi::make_context_with_exchange(
    isolated_memory_config_path().string(),
    "127.0.0.1:" + std::to_string(sirius::test::free_port()),
    0);
  auto const reads_exchange = [&](std::uint64_t query) {
    auto fragment = sirius::ffi::make_fragment(*ctx);
    fragment->set_exchange_query(query);
    fragment->declare_input_column(0, "a", "BIGINT");
    fragment->declare_exchange_input(0, /*exchange_id=*/1, /*sender_count=*/1);
    fragment->build(stream_read_plan(0));
    return fragment;
  };

  auto receiver = reads_exchange(1);
  auto sender   = sirius::ffi::make_fragment(*ctx);
  sender->set_exchange_query(1);
  REQUIRE_THROWS_WITH(
    sender->declare_exchange_output(1, sirius::ffi::ExchangeMode::kGather, {}, {0, 0}),
    Catch::Matchers::ContainsSubstring("exactly one target worker"));
  sender->declare_exchange_output(1, sirius::ffi::ExchangeMode::kGather, {}, {0});
  REQUIRE_THROWS(sender->declare_exchange_output(2, sirius::ffi::ExchangeMode::kBroadcast, {}, {}));
  sender->build(local_files_plan(path));
  sender->run();
  receiver->run();
  REQUIRE(result_i64s(*receiver) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
  ctx->end_exchange_query(1);

  // A query the host aborts: its fragment fails instead of waiting for a sender.
  auto waiting = reads_exchange(2);
  ctx->abort_exchange_query(2, "the host gave up");
  REQUIRE_THROWS_WITH(waiting->run(), Catch::Matchers::ContainsSubstring("the host gave up"));
  ctx->end_exchange_query(2);

  auto unnumbered = sirius::ffi::make_fragment(*ctx);
  unnumbered->declare_exchange_output(1, sirius::ffi::ExchangeMode::kGather, {}, {0});
  REQUIRE_THROWS_WITH(unnumbered->build(local_files_plan(path)),
                      Catch::Matchers::ContainsSubstring("exchange edges"));
}

TEST_CASE("FFI a fragment waiting for its exchange input runs while its sender is built and run",
          "[isolated_context][sirius_ffi]")
{
  using namespace std::chrono_literals;
  sirius::test::scratch_dir scratch("ffi_embedder_exchange_receiver_first");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  auto ctx = sirius::ffi::make_context_with_exchange(
    two_query_config_path(scratch), "127.0.0.1:" + std::to_string(sirius::test::free_port()), 0);

  auto receiver = sirius::ffi::make_fragment(*ctx);
  receiver->set_exchange_query(1);
  receiver->declare_input_column(0, "a", "BIGINT");
  receiver->declare_exchange_input(0, /*exchange_id=*/1, /*sender_count=*/1);
  receiver->build(stream_read_plan(0));
  auto received = std::async(std::launch::async, [&] { receiver->run(); });

  // Aborts the query after 30 s, so a receiver and a sender that wait for each other fail the
  // test instead of hanging it.
  std::promise<void> finished;
  auto in_time = std::async(std::launch::async, [&ctx, done = finished.get_future()] {
    if (done.wait_for(30s) == std::future_status::ready) { return true; }
    ctx->abort_exchange_query(1, "the receiver and its sender did not finish in 30 s");
    return false;
  });
  // Long enough for the receiver to be inside run(), waiting for its sender.
  std::this_thread::sleep_for(500ms);

  std::exception_ptr error;
  try {
    auto sender = sirius::ffi::make_fragment(*ctx);
    sender->set_exchange_query(1);
    sender->declare_exchange_output(1, sirius::ffi::ExchangeMode::kGather, {}, {0});
    sender->build(local_files_plan(path));
    sender->run();
    received.get();
  } catch (...) {
    error = std::current_exception();
    // Releases a receiver that still waits for the sender.
    ctx->abort_exchange_query(1, "the sender failed");
  }
  finished.set_value();
  REQUIRE(in_time.get());
  if (error) { std::rethrow_exception(error); }
  REQUIRE(result_i64s(*receiver) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
  ctx->end_exchange_query(1);
}

TEST_CASE("FFI two fragments of one Context are made, built and run on two threads at once",
          "[isolated_context][sirius_ffi]")
{
  sirius::test::scratch_dir scratch("ffi_embedder_two_runs");
  auto const low  = scratch.file("low.parquet");
  auto const high = scratch.file("high.parquet");
  write_ids_parquet(low);
  write_i64_parquet(high, "(6::BIGINT), (7::BIGINT), (8::BIGINT)");

  auto ctx         = sirius::ffi::make_context_from_config(two_query_config_path(scratch));
  auto const scans = [&ctx](std::string plan) {
    return std::async(std::launch::async, [&ctx, plan = std::move(plan)] {
      auto fragment = sirius::ffi::make_fragment(*ctx);
      fragment->build(plan);
      fragment->run();
      return fragment;
    });
  };
  auto first_run  = scans(local_files_plan(low));
  auto second_run = scans(local_files_plan(high));
  auto first      = first_run.get();
  auto second     = second_run.get();
  REQUIRE(result_i64s(*first) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
  REQUIRE(result_i64s(*second) == std::vector<std::int64_t>{6, 7, 8});
}

TEST_CASE("FFI a sender that is not admitted while its receiver waits ends with the query",
          "[isolated_context][sirius_ffi]")
{
  using namespace std::chrono_literals;
  sirius::test::scratch_dir scratch("ffi_embedder_admission_limit");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  // One query at a time: the receiver holds the only permit while it waits for its sender.
  auto ctx = sirius::ffi::make_context_with_exchange(
    isolated_memory_config_path().string(),
    "127.0.0.1:" + std::to_string(sirius::test::free_port()),
    0);
  auto const error_of_run = [](sirius::ffi::Fragment& fragment) {
    return std::async(std::launch::async, [&fragment]() -> std::string {
      try {
        fragment.run();
      } catch (std::exception const& e) {
        return e.what();
      }
      return "the run returned";
    });
  };
  auto const running = [](std::future<std::string> const& run) {
    return run.wait_for(0s) != std::future_status::ready;
  };

  auto receiver = sirius::ffi::make_fragment(*ctx);
  receiver->set_exchange_query(1);
  receiver->declare_input_column(0, "a", "BIGINT");
  receiver->declare_exchange_input(0, /*exchange_id=*/1, /*sender_count=*/1);
  receiver->build(stream_read_plan(0));
  auto received = error_of_run(*receiver);
  // Long enough for the receiver to hold the permit.
  std::this_thread::sleep_for(500ms);

  // build() takes no permit, so it does not wait for the receiver.
  auto sender = sirius::ffi::make_fragment(*ctx);
  sender->set_exchange_query(1);
  sender->declare_exchange_output(1, sirius::ffi::ExchangeMode::kGather, {}, {0});
  sender->build(local_files_plan(path));
  auto sent = error_of_run(*sender);
  CHECK(sent.wait_for(2s) != std::future_status::ready);
  CHECK(running(received));

  SECTION("abort_exchange_query() fails the receiver, and the sender once it is admitted")
  {
    ctx->abort_exchange_query(1, "the host gave up");
    CHECK_THAT(received.get(), Catch::Matchers::ContainsSubstring("the host gave up"));
    CHECK_THAT(sent.get(), Catch::Matchers::ContainsSubstring("the host gave up"));
  }

  ctx->end_exchange_query(1);
  auto next = sirius::ffi::make_fragment(*ctx);
  next->build(local_files_plan(path));
  next->run();
  REQUIRE(result_i64s(*next) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI the fragments of a query group complete with one permit, the receiver first",
          "[isolated_context][sirius_ffi][query_group]")
{
  using namespace std::chrono_literals;
  sirius::test::scratch_dir scratch("ffi_embedder_query_group");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  // One query at a time, as in the case above, where the sender is never admitted.
  auto ctx = sirius::ffi::make_context_with_exchange(
    isolated_memory_config_path().string(),
    "127.0.0.1:" + std::to_string(sirius::test::free_port()),
    0);
  auto const receiver_of = [&](std::uint64_t query, std::uint64_t timeout_ms) {
    auto fragment = sirius::ffi::make_fragment(*ctx);
    fragment->set_exchange_query(query);
    fragment->set_query_group(/*expected_members=*/2, timeout_ms);
    fragment->declare_input_column(0, "a", "BIGINT");
    fragment->declare_exchange_input(0, /*exchange_id=*/1, /*sender_count=*/1);
    fragment->build(stream_read_plan(0));
    return fragment;
  };
  auto const sender_of = [&](std::uint64_t query, std::uint64_t timeout_ms) {
    auto fragment = sirius::ffi::make_fragment(*ctx);
    fragment->set_exchange_query(query);
    fragment->set_query_group(/*expected_members=*/2, timeout_ms);
    fragment->declare_exchange_output(1, sirius::ffi::ExchangeMode::kGather, {}, {0});
    fragment->build(local_files_plan(path));
    return fragment;
  };
  auto const error_of_wait = [](sirius::ffi::Fragment& fragment) -> std::string {
    try {
      return fragment.wait() ? "completed" : "cancelled";
    } catch (std::exception const& e) {
      return e.what();
    }
  };

  SECTION("the sender joins the group of a receiver that waits for it")
  {
    auto receiver = receiver_of(1, 60000);
    // Returns while the receiver waits for rows.
    receiver->start();
    std::this_thread::sleep_for(300ms);
    auto sender = sender_of(1, 60000);
    sender->start();
    REQUIRE(sender->wait());
    REQUIRE(receiver->wait());
    REQUIRE(result_i64s(*receiver) == std::vector<std::int64_t>{1, 2, 3, 4, 5});

    // Both members are over: the group has ended, and its number is refused.
    auto late = sender_of(1, 60000);
    REQUIRE_THROWS_WITH(late->start(), Catch::Matchers::ContainsSubstring("has ended"));
  }

  SECTION("a member with other options is refused")
  {
    auto receiver = receiver_of(2, 60000);
    receiver->start();
    auto sender = sender_of(2, 1000);
    REQUIRE_THROWS_WITH(sender->start(), Catch::Matchers::ContainsSubstring("other options"));
    // The refused member failed, and so did its group.
    CHECK_THAT(error_of_wait(*receiver), Catch::Matchers::ContainsSubstring("other options"));
  }

  SECTION("cancel_query() stops a receiver that waits for rows")
  {
    auto receiver = receiver_of(3, 60000);
    receiver->start();
    std::this_thread::sleep_for(300ms);
    ctx->cancel_query(3, "the host gave up", /*normal_end=*/false);
    CHECK_THAT(error_of_wait(*receiver), Catch::Matchers::ContainsSubstring("the host gave up"));
    auto late = sender_of(3, 60000);
    REQUIRE_THROWS_WITH(late->start(), Catch::Matchers::ContainsSubstring("has ended"));
  }

  SECTION("a normal end cancels a receiver without a failure")
  {
    auto receiver = receiver_of(4, 60000);
    receiver->start();
    std::this_thread::sleep_for(300ms);
    ctx->cancel_query(4, "QUERY_FINISHED", /*normal_end=*/true);
    CHECK(error_of_wait(*receiver) == "cancelled");
  }

  SECTION("the timeout stops a receiver whose sender never comes")
  {
    auto receiver = receiver_of(5, 500);
    receiver->start();
    CHECK_THAT(error_of_wait(*receiver),
               Catch::Matchers::ContainsSubstring("reached its deadline of 500 ms"));
  }

  SECTION("a cancel before the first fragment refuses the query")
  {
    ctx->cancel_query(6, "cancelled before it started", /*normal_end=*/false);
    auto receiver = receiver_of(6, 60000);
    REQUIRE_THROWS_WITH(receiver->start(), Catch::Matchers::ContainsSubstring("has ended"));
  }

  // Every group gave its permit back: the engine admits the next query.
  auto next = sirius::ffi::make_fragment(*ctx);
  next->build(local_files_plan(path));
  next->run();
  REQUIRE(result_i64s(*next) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI two fragments that read the same stream id are built at the same time",
          "[isolated_context][sirius_ffi]")
{
  using namespace std::chrono_literals;
  sirius::test::scratch_dir scratch("ffi_embedder_same_stream_id");
  auto const low  = scratch.file("low.parquet");
  auto const high = scratch.file("high.parquet");
  write_ids_parquet(low);
  write_i64_parquet(high, "(6::BIGINT), (7::BIGINT), (8::BIGINT)");

  auto ctx         = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  auto const scans = [&](std::string const& path) {
    auto fragment = sirius::ffi::make_fragment(*ctx);
    fragment->declare_output(0);
    fragment->build(local_files_plan(path));
    fragment->run();
    return fragment;
  };
  auto low_sender  = scans(low);
  auto high_sender = scans(high);

  // Holds each build inside its transaction, before it creates its stream view, until the other
  // is there too; a build that waits for the other one gives up after 10 s.
  struct {
    std::mutex mutex;
    std::condition_variable both;
    int arrived{0};
    bool met{true};
  } builds;
  struct clear_hook {
    ~clear_hook() { sirius::ffi::testing::set_capture_pause_hook({}); }
  } clear;
  sirius::ffi::testing::set_capture_pause_hook([&] {
    std::unique_lock lock(builds.mutex);
    ++builds.arrived;
    builds.both.notify_all();
    if (!builds.both.wait_for(lock, 10s, [&] { return builds.arrived >= 2; })) {
      builds.met = false;
    }
  });
  auto low_reader           = sirius::ffi::make_fragment(*ctx);
  auto high_reader          = sirius::ffi::make_fragment(*ctx);
  auto const reads_stream_0 = [plan = stream_read_plan(0)](sirius::ffi::Fragment& fragment) {
    return std::async(std::launch::async, [&fragment, plan] {
      fragment.declare_input_column(0, "a", "BIGINT");
      fragment.build(plan);
    });
  };
  auto low_built  = reads_stream_0(*low_reader);
  auto high_built = reads_stream_0(*high_reader);
  low_built.get();
  high_built.get();
  REQUIRE(builds.met);

  REQUIRE(low_reader->relay_from(*low_sender, 0, 0, 0) > 0);
  REQUIRE(high_reader->relay_from(*high_sender, 0, 0, 0) > 0);
  low_reader->run();
  high_reader->run();
  REQUIRE(result_i64s(*low_reader) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
  REQUIRE(result_i64s(*high_reader) == std::vector<std::int64_t>{6, 7, 8});
}

TEST_CASE("FFI relay_from chain matches a single-fragment parquet scan",
          "[isolated_context][sirius_ffi]")
{
  sirius::test::scratch_dir scratch("ffi_embedder_relay");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);

  auto ctx    = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  auto sender = sirius::ffi::make_fragment(*ctx);
  sender->declare_output(0);
  REQUIRE_THROWS(sender->output_row_count(0));
  sender->build(local_files_plan(path));
  sender->run();
  REQUIRE(sender->output_row_count(0) == 5);

  auto receiver = sirius::ffi::make_fragment(*ctx);
  receiver->declare_input_column(0, "a", "BIGINT");
  receiver->declare_input_cardinality(0, sender->output_row_count(0));
  receiver->build(stream_read_plan(0));
  REQUIRE(receiver->relay_from(*sender, 0, 0, 0) > 0);
  receiver->run();
  REQUIRE(result_i64s(*receiver) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI several fragments may be built before any of them runs",
          "[isolated_context][sirius_ffi]")
{
  sirius::test::scratch_dir scratch("ffi_embedder_build_before_run");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);

  auto ctx    = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  auto sender = sirius::ffi::make_fragment(*ctx);
  sender->declare_output(0);
  sender->build(local_files_plan(path));

  // build() holds no query window, so the receiver builds while the sender is still unrun.
  auto receiver = sirius::ffi::make_fragment(*ctx);
  receiver->declare_input_column(0, "a", "BIGINT");
  receiver->build(stream_read_plan(0));

  sender->run();
  REQUIRE(receiver->relay_from(*sender, 0, 0, 0) > 0);
  receiver->run();
  REQUIRE(result_i64s(*receiver) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI build() on another thread proceeds while a fragment is built but not run",
          "[isolated_context][sirius_ffi]")
{
  sirius::test::scratch_dir scratch("ffi_embedder_cross_thread_build");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);

  auto ctx    = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  auto sender = sirius::ffi::make_fragment(*ctx);
  sender->declare_output(0);
  sender->build(local_files_plan(path));

  std::unique_ptr<sirius::ffi::Fragment> receiver;
  std::thread([&] {
    receiver = sirius::ffi::make_fragment(*ctx);
    receiver->declare_input_column(0, "a", "BIGINT");
    receiver->build(stream_read_plan(0));
  }).join();

  sender->run();
  REQUIRE(receiver->relay_from(*sender, 0, 0, 0) > 0);
  receiver->run();
  REQUIRE(result_i64s(*receiver) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI build() and run() may happen on different threads", "[isolated_context][sirius_ffi]")
{
  sirius::test::scratch_dir scratch("ffi_embedder_run_other_thread");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  auto const plan = local_files_plan(path);

  auto ctx = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  auto ran = sirius::ffi::make_fragment(*ctx);
  ran->build(plan);
  std::thread([&] { ran->run(); }).join();
  REQUIRE(result_i64s(*ran) == std::vector<std::int64_t>{1, 2, 3, 4, 5});

  auto dropped = sirius::ffi::make_fragment(*ctx);
  dropped->build(plan);
  std::thread([&] { dropped.reset(); }).join();

  auto next = sirius::ffi::make_fragment(*ctx);
  next->build(plan);
  next->run();
  REQUIRE(result_i64s(*next) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI drop after build leaves the Context usable", "[isolated_context][sirius_ffi]")
{
  sirius::test::scratch_dir scratch("ffi_embedder_drop");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  auto const plan = local_files_plan(path);

  auto ctx = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  {
    auto abandoned = sirius::ffi::make_fragment(*ctx);
    abandoned->declare_output(0);
    abandoned->build(plan);
  }

  auto next = sirius::ffi::make_fragment(*ctx);
  next->declare_output(0);
  next->build(plan);
  next->run();
  REQUIRE(next->output_batch_count(0) > 0);
}

TEST_CASE("FFI a build() that fails after setup rolls back and leaves the Context usable",
          "[isolated_context][sirius_ffi]")
{
  sirius::test::scratch_dir scratch("ffi_embedder_failed_lowering");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);

  auto ctx = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());

  SECTION("malformed Substrait bytes")
  {
    auto failed = sirius::ffi::make_fragment(*ctx);
    failed->declare_input_column(0, "a", "BIGINT");
    REQUIRE_THROWS(failed->build("not a substrait plan"));
  }

  SECTION("a plan that does not read the declared stream")
  {
    auto failed = sirius::ffi::make_fragment(*ctx);
    failed->declare_input_column(0, "a", "BIGINT");
    REQUIRE_THROWS_WITH(failed->build(local_files_plan(path)),
                        Catch::Matchers::ContainsSubstring("the plan does not read it"));
  }

  auto next = sirius::ffi::make_fragment(*ctx);
  next->build(local_files_plan(path));
  next->run();
  REQUIRE(result_i64s(*next) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI execute_substrait returns parquet rows", "[isolated_context][sirius_ffi]")
{
  sirius::test::scratch_dir scratch("ffi_embedder_execute_substrait");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);

  auto ctx = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  ArrowArrayStream stream{};
  ctx->execute_substrait(local_files_plan(path), reinterpret_cast<std::uintptr_t>(&stream));
  REQUIRE(collect_i64_column(stream) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI a hash key on a single output is rejected at build()",
          "[isolated_context][sirius_ffi]")
{
  sirius::test::scratch_dir scratch("ffi_embedder_hash_one_output");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  auto const plan = local_files_plan(path);

  auto ctx    = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  auto routed = sirius::ffi::make_fragment(*ctx);
  routed->declare_output(0);
  routed->declare_output_hash_key(0);
  REQUIRE_THROWS_WITH(routed->build(plan), Catch::Matchers::ContainsSubstring("at least two"));

  auto next = sirius::ffi::make_fragment(*ctx);
  next->build(plan);
  next->run();
  REQUIRE(result_i64s(*next) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI concurrent run() and execute_substrait on one Context wait for each other",
          "[isolated_context][sirius_ffi]")
{
  sirius::test::scratch_dir scratch("ffi_embedder_concurrent_calls");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  auto const plan = local_files_plan(path);

  // The default configuration admits one query at a time, so the three runs wait for each other.
  auto ctx    = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  auto first  = sirius::ffi::make_fragment(*ctx);
  auto second = sirius::ffi::make_fragment(*ctx);
  first->build(plan);
  second->build(plan);

  ArrowArrayStream direct{};
  std::future<void> runs[] = {
    std::async(std::launch::async, [&] { first->run(); }),
    std::async(std::launch::async, [&] { second->run(); }),
    std::async(std::launch::async,
               [&] { ctx->execute_substrait(plan, reinterpret_cast<std::uintptr_t>(&direct)); }),
  };
  for (auto& run : runs) {
    run.get();  // rethrows that call's exception on the test thread
  }

  auto const expected = std::vector<std::int64_t>{1, 2, 3, 4, 5};
  REQUIRE(result_i64s(*first) == expected);
  REQUIRE(result_i64s(*second) == expected);
  REQUIRE(collect_i64_column(direct) == expected);
}
