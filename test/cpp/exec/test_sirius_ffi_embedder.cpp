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

// Exercise the embedder API. Async tests also inspect admission and worker transactions.
// Builds Substrait in the test because the FFI has no SQL helper.
// Covers a result fragment, a relay_from chain, several fragments built before any runs (on one
// and on two threads), build() and run()/drop on different threads, drop after build(), a build()
// that fails after setup, and execute_substrait. Spec errors and failed-build rollback live in
// test_streaming_fragment.cpp and test_sirius_ffi_fragment.cpp.

#include "op/scan/table_scan/scan_contract.hpp"
#include "pipeline/completion_handler.hpp"
#include "sirius/ffi.hpp"
#include "sirius_context.hpp"
#include "sirius_ffi_testing.hpp"
#include "transparent/replay_admission.hpp"
#include "utils/host_allocation_fault.hpp"
#include "utils/parquet_fixture_utils.hpp"

#include <absl/cleanup/cleanup.h>
#include <catch.hpp>
#include <cucascade/io/io_errors.hpp>
#include <duckdb.hpp>  // IWYU pragma: keep
#include <duckdb/common/arrow/arrow.hpp>
#include <duckdb/transaction/meta_transaction.hpp>
#include <substrait/plan.pb.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <memory>
#include <optional>
#include <source_location>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace fs = std::filesystem;

namespace {

fs::path isolated_memory_config_path()
{
  std::source_location loc = std::source_location::current();
  return fs::path(loc.file_name()).parent_path().parent_path() / "scan" / "memory.yaml";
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

void write_ids_parquet(std::string const& path)
{
  sirius::test::scoped_sirius_disable disable;
  duckdb::DuckDB db(nullptr);
  duckdb::Connection con(db);
  auto copied = con.Query(
    "COPY (SELECT * FROM (VALUES (1::BIGINT), (2::BIGINT), (3::BIGINT), "
    "(4::BIGINT), (5::BIGINT)) t(a)) TO " +
    sirius::test::sql_literal(path) + " (FORMAT PARQUET)");
  REQUIRE(copied);
  REQUIRE_FALSE(copied->HasError());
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

TEST_CASE("FFI concurrent run() and execute_substrait on one Context use isolated transactions",
          "[isolated_context][sirius_ffi]")
{
  sirius::test::scratch_dir scratch("ffi_embedder_concurrent_calls");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  auto const plan = local_files_plan(path);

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

TEST_CASE("FFI queued cancellation and drop retire only their own submissions",
          "[isolated_context][sirius_ffi][ffi_async]")
{
  using namespace std::chrono_literals;
  using sirius::ffi::ExecutionStatus;
  using sirius::ffi::testing::context_access;
  sirius::test::scratch_dir scratch("ffi_queued");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  auto const plan = local_files_plan(path);
  auto ctx        = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  auto first      = make_fragment(*ctx);
  auto& client    = context_access::client(*first);
  auto runtime    = client.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(runtime->get_config().max_concurrent_queries() == 1);
  auto& registry    = runtime->get_query_lifecycle_registry();
  auto const before = registry.completed_count();
  auto queued       = [&](std::size_t count) {
    auto const deadline = std::chrono::steady_clock::now() + 5s;
    while (runtime->admission_counts().queued_queries != count) {
      if (std::chrono::steady_clock::now() >= deadline) return false;
      std::this_thread::yield();
    }
    return true;
  };

  first->build(plan);
  auto sibling = make_fragment(*ctx);
  REQUIRE(&client != &context_access::client(*sibling));
  {
    std::optional holder{duckdb::SiriusContext::AdmittedQuery::acquire(*runtime)};
    auto submitted      = std::async(std::launch::async, [&] { return first->start(); });
    auto const accepted = submitted.wait_for(5s);
    if (accepted != std::future_status::ready) holder.reset();
    REQUIRE(accepted == std::future_status::ready);
    auto cancel = submitted.get();
    REQUIRE(queued(1));
    CHECK_THROWS(first->start());
    CHECK_THROWS(first->run());
    CHECK_THROWS(first->output_batch_count(0));
    CHECK_THROWS(result_i64s(*first));
    auto waiter = std::async(std::launch::async, [&] { return first->wait(); });

    absl::Cleanup release = [&] { holder.reset(); };
    // A waiting owner must not block another connection's build, start or drop.
    struct rollback_gate final : duckdb::ClientContextState {
      std::promise<void> entered, release;
      void TransactionRollback(duckdb::MetaTransaction&, duckdb::ClientContext&) override
      {
        entered.set_value();
        release.get_future().wait_for(std::chrono::seconds(10));
      }
    };
    auto gate          = duckdb::make_shared_ptr<rollback_gate>();
    auto submit_others = std::async(std::launch::async, [&] {
      sibling->build(plan);
      auto live  = sibling->start();
      auto other = make_fragment(*ctx);
      other->build(plan);
      context_access::client(*other).registered_state->Insert("ffi_drop", gate);
      auto stop = other->start();
      return std::make_pair(std::move(other), std::move(stop));
    });
    auto const ready   = submit_others.wait_for(5s);
    if (ready != std::future_status::ready) {
      holder.reset();
      cancel->cancel();
    }
    REQUIRE(ready == std::future_status::ready);
    auto [abandoned, stale] = submit_others.get();
    REQUIRE(queued(3));
    auto dropping                 = std::async(std::launch::async, [&] { abandoned.reset(); });
    auto const rolling_back       = gate->entered.get_future().wait_for(5s);
    auto const while_rolling_back = dropping.wait_for(0s);
    gate->release.set_value();
    if (rolling_back != std::future_status::ready) holder.reset();
    dropping.get();
    REQUIRE(rolling_back == std::future_status::ready);
    CHECK(while_rolling_back == std::future_status::timeout);
    stale->cancel();
    CHECK(queued(2));
    cancel->cancel();
    cancel->cancel();
    auto const stopped = waiter.wait_for(5s);
    if (stopped != std::future_status::ready) holder.reset();
    REQUIRE(stopped == std::future_status::ready);
    REQUIRE(waiter.get() == ExecutionStatus::kCancelled);
    CHECK_FALSE(client.transaction.HasActiveTransaction());
    CHECK_THROWS(first->wait());
    CHECK_THROWS(first->start());
    CHECK(queued(1));
    CHECK(runtime->admission_counts().active_queries == 1);
    CHECK(registry.size() == 0);
    CHECK(registry.completed_count() == before);
  }
  REQUIRE(sibling->wait() == ExecutionStatus::kSuccess);
  CHECK(result_i64s(*sibling) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
  CHECK(registry.completed_count() == before + 1);
  CHECK(registry.size() == 0);
  CHECK(runtime->admission_counts().active_queries == 0);
  CHECK(runtime->admission_counts().queued_queries == 0);
}

TEST_CASE("FFI asynchronous relay requires a join and supports retry after rejection",
          "[isolated_context][sirius_ffi][ffi_async]")
{
  using sirius::ffi::ExecutionStatus;
  sirius::test::scratch_dir scratch("ffi_async_relay");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  auto ctx      = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  auto sender   = make_fragment(*ctx);
  auto receiver = make_fragment(*ctx);
  sender->declare_output(0);
  sender->build(local_files_plan(path));
  receiver->declare_input_column(0, "a", "BIGINT");
  receiver->build(stream_read_plan(0));
  REQUIRE_THROWS(receiver->start());
  REQUIRE_THROWS(receiver->wait());

  auto handle = sender->start();
  REQUIRE_THROWS(receiver->relay_from(*sender, 0, 0, 0));
  REQUIRE(sender->wait() == ExecutionStatus::kSuccess);
  REQUIRE(receiver->relay_from(*sender, 0, 0, 0) > 0);
  sender.reset();
  handle->cancel();
  auto stop = receiver->start();
  REQUIRE(receiver->wait() == ExecutionStatus::kSuccess);
  ArrowArrayStream stream{};
  receiver->result_to_arrow(reinterpret_cast<std::uintptr_t>(&stream));
  receiver.reset();
  ctx.reset();
  stop->cancel();
  REQUIRE(collect_i64_column(stream) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI wait preserves the first error without relying on diagnostic text",
          "[isolated_context][sirius_ffi][ffi_async]")
{
  using sirius::ffi::ExecutionStatus;
  using sirius::ffi::testing::context_access;
  struct transaction_failure final : duckdb::ClientContextState {
    ExecutionStatus cause;
    std::thread::id began_on, rolled_back_on;
    std::promise<void> rolling_back;
    void TransactionBegin(duckdb::MetaTransaction&, duckdb::ClientContext&) override
    {
      began_on = std::this_thread::get_id();
      using namespace sirius::transparent;
      if (cause == ExecutionStatus::kAllocationFailure)
        throw classified_execution_error(late_failure_cause::allocation_failure, "");
      if (cause == ExecutionStatus::kSourceError)
        throw classified_execution_error(late_failure_cause::reader_io, "");
      throw std::runtime_error("Query interrupted");
    }
    void TransactionRollback(duckdb::MetaTransaction&, duckdb::ClientContext&) override
    {
      rolled_back_on = std::this_thread::get_id();
      rolling_back.set_value();
      throw std::runtime_error("secondary rollback failure");
    }
  };
  sirius::test::scratch_dir scratch("ffi_async_failure");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  auto const plan = local_files_plan(path);
  auto ctx        = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  for (auto status : {ExecutionStatus::kAllocationFailure,
                      ExecutionStatus::kSourceError,
                      ExecutionStatus::kFailed}) {
    auto fragment = make_fragment(*ctx);
    fragment->build(plan);
    auto probe   = duckdb::make_shared_ptr<transaction_failure>();
    probe->cause = status;
    auto& client = context_access::client(*fragment);
    client.registered_state->Insert("ffi_failure", probe);
    auto stop = fragment->start();
    REQUIRE(probe->rolling_back.get_future().wait_for(std::chrono::seconds(5)) ==
            std::future_status::ready);
    stop->cancel();
    CHECK(fragment->wait() == status);
    CHECK(probe->began_on == probe->rolled_back_on);
    CHECK(probe->began_on != std::this_thread::get_id());
    CHECK_FALSE(client.transaction.HasActiveTransaction());
    CHECK(fragment->execution_error() ==
          (status == ExecutionStatus::kFailed ? "Query interrupted" : ""));
  }
  auto next = make_fragment(*ctx);
  next->build(plan);
  next->run();
  CHECK(result_i64s(*next) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI can build and finish a sibling while an execution window is held",
          "[isolated_context][sirius_ffi][ffi_async]")
{
  using namespace std::chrono_literals;
  using sirius::ffi::ExecutionStatus;
  sirius::test::scratch_dir scratch("ffi_async_overlap");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  auto const plan   = local_files_plan(path);
  auto const config = scratch.file("two.yaml");
  {
    std::ifstream input(isolated_memory_config_path());
    std::string root;
    REQUIRE(std::getline(input, root));
    std::ofstream(config) << root << "\n  max_concurrent_queries: 2\n" << input.rdbuf();
  }
  auto ctx = sirius::ffi::make_context_from_config(config);
  using sirius::ffi::testing::context_access;
  std::promise<void> entered, release;
  std::atomic<int> opened{};
  auto first = make_fragment(*ctx);
  auto runtime =
    context_access::client(*first).registered_state->Get<duckdb::SiriusContext>("sirius_state");
  REQUIRE(runtime->get_config().max_concurrent_queries() == 2);
  auto& registry    = runtime->get_query_lifecycle_registry();
  auto const before = registry.completed_count();
  first->build(plan);
  runtime->window_repository_hook_for_testing = [&](auto) {
    if (++opened != 1) return;
    entered.set_value();
    if (release.get_future().wait_for(std::chrono::seconds(15)) != std::future_status::ready)
      throw std::runtime_error("window gate timed out");
  };
  auto stop = first->start();
  REQUIRE(entered.get_future().wait_for(5s) == std::future_status::ready);
  auto sibling = make_fragment(*ctx);
  sibling->build(plan);
  auto live           = sibling->start();
  auto pending        = std::async(std::launch::async, [&] { return sibling->wait(); });
  auto const finished = pending.wait_for(10s);
  auto const active   = runtime->admission_counts().active_queries;
  stop->cancel();
  release.set_value();
  CHECK(first->wait() == ExecutionStatus::kCancelled);
  REQUIRE(pending.get() == ExecutionStatus::kSuccess);
  runtime->window_repository_hook_for_testing = {};
  CHECK(finished == std::future_status::ready);
  CHECK(active == 1);
  CHECK(opened == 2);
  CHECK(registry.size() == 0);
  CHECK(registry.completed_count() == before + 2);
  CHECK(runtime->admission_counts().active_queries == 0);
  CHECK(result_i64s(*sibling) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI wait preserves the terminal cause through window retirement",
          "[isolated_context][sirius_ffi][ffi_async]")
{
  using sirius::ffi::ExecutionStatus;
  using sirius::ffi::testing::context_access;
  using enum sirius::transparent::late_failure_cause;
  using injections = sirius::op::scan::test_injections;
  sirius::test::scratch_dir scratch("ffi_window_failure");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  auto const plan = local_files_plan(path);
  auto ctx        = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());

  enum class fault { oom, launch, read, allocation, cancel, open_oom, open_io, changed };
  for (auto [mode, expected] : {std::pair{fault::oom, ExecutionStatus::kAllocationFailure},
                                std::pair{fault::launch, ExecutionStatus::kFailed},
                                std::pair{fault::read, ExecutionStatus::kSourceError},
                                std::pair{fault::allocation, ExecutionStatus::kAllocationFailure},
                                std::pair{fault::cancel, ExecutionStatus::kCancelled},
                                std::pair{fault::open_oom, ExecutionStatus::kAllocationFailure},
                                std::pair{fault::open_io, ExecutionStatus::kSourceError},
                                std::pair{fault::changed, ExecutionStatus::kSourceError}}) {
    CAPTURE(static_cast<int>(mode));
    auto fragment = make_fragment(*ctx);
    fragment->build(plan);
    auto& client = context_access::client(*fragment);
    auto runtime = client.registered_state->Get<duckdb::SiriusContext>("sirius_state");
    std::shared_ptr<sirius::pipeline::completion_handler> completion;
    absl::Cleanup reset = [&] { runtime->window_repository_hook_for_testing = {}; };
    runtime->window_repository_hook_for_testing = [&](auto id) {
      if (mode == fault::open_oom) throw std::bad_alloc();
      if (mode == fault::open_io) throw duckdb::IOException("reader");
      if (mode == fault::changed) throw cucascade::io::object_changed_error("object", "a", "b");
      completion = runtime->window_completion(id);
      if (mode == fault::oom || mode == fault::launch) {
        auto inject                   = std::make_shared<injections>();
        inject->gpu_task_oom          = mode == fault::oom;
        inject->gpu_task_launch_error = mode == fault::launch;
        inject->gpu_task_retry_limit  = 0;
        completion->injections        = inject;
      } else {
        // Same untyped exception, no diagnostic. Only the window knows which failure won.
        auto cause = mode == fault::read     ? reader_io
                     : mode == fault::cancel ? cancelled
                                             : allocation_failure;
        completion->report_error(sirius::scan_manager::preparation_failure{
          cause, std::nullopt, "", std::make_exception_ptr(std::runtime_error(""))});
      }
    };
    auto stop   = fragment->start();
    auto status = fragment->wait();
    stop->cancel();
    CHECK(status == expected);
    if (mode == fault::oom || mode == fault::launch) {
      REQUIRE(completion);
      CHECK(completion->failure().cause == (mode == fault::oom ? oom_exhausted : retry_exhausted));
      CHECK(completion->injected_oom_attempts + completion->injected_launch_attempts == 1);
    }
    CHECK_THROWS(result_i64s(*fragment));
    CHECK_FALSE(client.transaction.HasActiveTransaction());
    CHECK(runtime->admission_counts().active_queries == 0);
    CHECK(runtime->get_query_lifecycle_registry().size() == 0);
  }
  auto next = make_fragment(*ctx);
  next->build(plan);
  auto stop = next->start();
  REQUIRE(next->wait() == ExecutionStatus::kSuccess);
  CHECK(result_i64s(*next) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI preserves the opening cause when allocating its diagnostic fails",
          "[.][isolated_context][host_allocation_fault][ffi_open_fault]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  using sirius::ffi::testing::context_access;
  REQUIRE(fault::available());
  struct probe final : duckdb::ClientContextState {
    std::optional<fault> inject;
    bool fired = false;
    void TransactionRollback(duckdb::MetaTransaction&, duckdb::ClientContext&) override
    {
      fired = inject && inject->fired();
      inject.reset();
    }
  };
  sirius::test::scratch_dir scratch("ffi_open_failure");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  auto ctx      = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  auto fragment = make_fragment(*ctx);
  fragment->build(local_files_plan(path));
  auto& client = context_access::client(*fragment);
  auto runtime = client.registered_state->Get<duckdb::SiriusContext>("sirius_state");
  auto state   = duckdb::make_shared_ptr<probe>();
  client.registered_state->Insert("ffi_open_failure", state);
  auto error          = std::make_exception_ptr(duckdb::IOException("original source failure"));
  absl::Cleanup reset = [&] { runtime->window_repository_hook_for_testing = {}; };
  runtime->window_repository_hook_for_testing = [&](auto) {
    state->inject.emplace(fault::every_allocation_scope, 1);
    std::rethrow_exception(error);
  };
  auto stop   = fragment->start();
  auto status = fragment->wait();
  REQUIRE(state->fired);
  CHECK(status == sirius::ffi::ExecutionStatus::kSourceError);
  CHECK_FALSE(client.transaction.HasActiveTransaction());
  CHECK(runtime->admission_counts().active_queries == 0);
}

TEST_CASE("FFI failed commits make results and relays inaccessible",
          "[isolated_context][sirius_ffi][ffi_commit]")
{
  using sirius::ffi::ExecutionStatus;
  using sirius::ffi::testing::context_access;
  struct fail_commit final : duckdb::ClientContextState {
    void TransactionCommit(duckdb::MetaTransaction&, duckdb::ClientContext&) override
    {
      throw std::runtime_error("injected commit failure");
    }
  };
  sirius::test::scratch_dir scratch("ffi_failed_commit");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  auto const plan = local_files_plan(path);
  auto ctx        = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  for (bool async : {false, true}) {
    for (bool intermediate : {false, true}) {
      CAPTURE(async, intermediate);
      auto source = make_fragment(*ctx);
      if (intermediate) source->declare_output(0);
      source->build(plan);
      auto& client = context_access::client(*source);
      client.registered_state->Insert("ffi_commit", duckdb::make_shared_ptr<fail_commit>());
      if (async) {
        auto stop = source->start();
        REQUIRE(source->wait() == ExecutionStatus::kFailed);
        CHECK(source->execution_error().find("injected commit failure") != std::string::npos);
      } else {
        REQUIRE_THROWS_WITH(source->run(),
                            Catch::Matchers::ContainsSubstring("injected commit failure"));
      }
      CHECK_FALSE(client.transaction.HasActiveTransaction());
      if (intermediate) {
        auto receiver = make_fragment(*ctx);
        receiver->declare_input_column(0, "a", "BIGINT");
        receiver->build(stream_read_plan(0));
        CHECK_THROWS(receiver->relay_from(*source, 0, 0, 0));
        CHECK_THROWS(receiver->start());
      } else {
        CHECK_THROWS(result_i64s(*source));
      }
    }
  }
  auto next = make_fragment(*ctx);
  next->build(plan);
  next->run();
  CHECK(result_i64s(*next) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE("FFI transaction errors restore an idle connection",
          "[isolated_context][sirius_ffi][ffi_commit]")
{
  using sirius::ffi::testing::context_access;
  struct begin_failure final : duckdb::ClientContextState {
    void TransactionBegin(duckdb::MetaTransaction&, duckdb::ClientContext&) override
    {
      throw std::runtime_error("injected begin failure");
    }
  };
  sirius::test::scratch_dir scratch("ffi_failed_transaction");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  auto ctx      = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  auto fragment = make_fragment(*ctx);
  fragment->build(local_files_plan(path));
  auto& client = context_access::client(*fragment);
  SECTION("BEGIN failed after creating the transaction")
  {
    client.registered_state->Insert("ffi_begin", duckdb::make_shared_ptr<begin_failure>());
    CHECK_THROWS_WITH(fragment->run(),
                      Catch::Matchers::ContainsSubstring("injected begin failure"));
    CHECK_FALSE(client.transaction.HasActiveTransaction());
    CHECK(client.transaction.IsAutoCommit());
    client.registered_state->Remove("ffi_begin");
    fragment->run();
    CHECK(result_i64s(*fragment) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
  }
  SECTION("DuckDB would silently roll back an invalidated transaction")
  {
    auto runtime        = client.registered_state->Get<duckdb::SiriusContext>("sirius_state");
    absl::Cleanup reset = [&] { runtime->window_repository_hook_for_testing = {}; };
    runtime->window_repository_hook_for_testing = [&](auto) {
      client.ActiveTransaction().transaction_validity.Invalidate("invalidated before commit");
    };
    SECTION("synchronous")
    {
      CHECK_THROWS_WITH(fragment->run(),
                        Catch::Matchers::ContainsSubstring("invalidated before commit"));
    }
    SECTION("asynchronous")
    {
      auto stop = fragment->start();
      CHECK(fragment->wait() == sirius::ffi::ExecutionStatus::kFailed);
      CHECK(fragment->execution_error().find("invalidated before commit") != std::string::npos);
    }
    CHECK_THROWS(result_i64s(*fragment));
    CHECK_FALSE(client.transaction.HasActiveTransaction());
    CHECK(client.transaction.IsAutoCommit());
    CHECK(runtime->admission_counts().active_queries == 0);
    CHECK(runtime->get_query_lifecycle_registry().size() == 0);
    runtime->window_repository_hook_for_testing = {};
    auto next                                   = make_fragment(*ctx);
    next->build(local_files_plan(path));
    next->run();
    CHECK(result_i64s(*next) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
  }
}

TEST_CASE("FFI restores its connection when rollback also encounters an allocation failure",
          "[.][isolated_context][host_allocation_fault][ffi_rollback_fault]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  using sirius::ffi::testing::context_access;
  REQUIRE(fault::available());
  struct begin_failure final : duckdb::ClientContextState {
    std::exception_ptr error =
      std::make_exception_ptr(std::runtime_error("original begin failure"));
    std::optional<fault> inject;
    void TransactionBegin(duckdb::MetaTransaction&, duckdb::ClientContext&) override
    {
      inject.emplace(fault::every_allocation_scope, 1);
      std::rethrow_exception(error);
    }
  };
  sirius::test::scratch_dir scratch("ffi_rollback_fault");
  auto const path = scratch.file("ids.parquet");
  write_ids_parquet(path);
  auto ctx      = sirius::ffi::make_context_from_config(isolated_memory_config_path().string());
  auto fragment = make_fragment(*ctx);
  fragment->build(local_files_plan(path));
  auto& client = context_access::client(*fragment);
  auto state   = duckdb::make_shared_ptr<begin_failure>();
  client.registered_state->Insert("ffi_rollback_fault", state);
  std::exception_ptr caught;
  try {
    fragment->run();
  } catch (...) {
    caught = std::current_exception();
  }
  auto const fired = state->inject && state->inject->fired();
  state->inject.reset();
  client.registered_state->Remove("ffi_rollback_fault");
  CHECK(fired);
  CHECK(caught == state->error);
  CHECK_FALSE(client.transaction.HasActiveTransaction());
  CHECK(client.transaction.IsAutoCommit());
  REQUIRE_NOTHROW(fragment->run());
  CHECK(result_i64s(*fragment) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}
