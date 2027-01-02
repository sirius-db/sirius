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

#include "ffi_shared_admission.hpp"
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

namespace {
using namespace std::chrono_literals;
using namespace sirius::ffi;
using testing::context_access;

struct shared_ffi_fixture {
  sirius::test::scratch_dir scratch{"ffi_shared"};
  std::unique_ptr<Context> ctx = make_context_from_config(isolated_memory_config_path().string());
  std::unique_ptr<FragmentFactory> factory = ctx->fragment_factory();
  std::unique_ptr<Fragment> admin          = make_fragment(*ctx);
  duckdb::shared_ptr<duckdb::SiriusContext> runtime =
    context_access::client(*admin).registered_state->Get<duckdb::SiriusContext>("sirius_state");
  std::string plan;
  const AttemptKey key{0xf123456789abcdefULL, 23, 0xfedcba9876543210ULL};
  std::unique_ptr<SharedAttempt> attempt = factory->shared_attempt(key);

  shared_ffi_fixture()
  {
    REQUIRE(runtime->get_config().max_concurrent_queries() == 1);
    auto path = scratch.file("ids.parquet");
    write_ids_parquet(path);
    plan = local_files_plan(path);
  }

  bool until(auto condition)
  {
    auto end = std::chrono::steady_clock::now() + 5s;
    while (!condition()) {
      if (std::chrono::steady_clock::now() >= end) return false;
      std::this_thread::yield();
    }
    return true;
  }

  auto prepared(std::uint32_t worker)
  {
    auto f = attempt->fragment(worker);
    REQUIRE(f->prepare_shared(plan) == BuildState::kBuilt);
    return f;
  }
};

TEST_CASE_METHOD(shared_ffi_fixture,
                 "Queued shared submissions cancel and join before admission",
                 "[isolated_context][sirius_ffi][ffi_shared]")
{
  auto& registry        = runtime->get_query_lifecycle_registry();
  auto before           = registry.completed_count();
  auto holder           = duckdb::SiriusContext::AdmittedQuery::acquire(*runtime);
  auto pending          = std::async(std::launch::async, [&] { attempt->admit(); });
  absl::Cleanup unblock = [&] { attempt->cancel(); };
  REQUIRE(until([&] { return runtime->admission_counts().queued_queries == 1; }));
  auto f = prepared(4);
  auto g = prepared(5);
  CHECK(f->attempt_key() == key);
  CHECK(f->worker() == 4);
  CHECK(&context_access::client(*f) != &context_access::client(*g));
  auto control = f->execution_control();
  auto other   = g->execution_control();
  REQUIRE_THROWS(control->try_activate());
  f->submit_parked();
  g->submit_parked();
  REQUIRE(control->try_activate() == ActivateState::kPendingAdmission);
  CHECK_THROWS(attempt->finish());
  auto seen   = control->version();
  auto waiter = std::async(std::launch::async, [&] { return f->wait(); });
  control->cancel();
  control->wait_for_change(seen);
  CHECK(waiter.get() == ExecutionStatus::kCancelled);
  CHECK_THROWS(f->wait());
  CHECK(other->try_activate() == ActivateState::kPendingAdmission);
  auto abandoned = prepared(6);
  abandoned->submit_parked();
  abandoned.reset();
  CHECK(runtime->admission_counts().queued_queries == 1);
  attempt->cancel();
  REQUIRE_THROWS(pending.get());
  CHECK(g->wait() == ExecutionStatus::kCancelled);
  CHECK(runtime->admission_counts().queued_queries == 0);
  CHECK(registry.size() == 0);
  CHECK(registry.completed_count() == before);
  CHECK(runtime->admission_counts().active_queries == 1);
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "Planning resumes at maintenance exit while another owner holds the slot",
                 "[isolated_context][sirius_ffi][ffi_shared][ffi_planning_retry]")
{
  using access = sirius::exec::query_admission::access;
  using guard  = duckdb::SiriusContext::SlotGuard;
  auto& client = context_access::client(*admin);
  auto older   = factory->shared_attempt({1, 2, 3});
  auto f       = attempt->fragment(4);
  auto control = f->execution_control();
  std::unique_ptr<guard> exclusive;
  std::future<void> maintenance, admission, first, resumed;
  absl::Cleanup cleanup = [&] {
    client.Interrupt();
    attempt->cancel();
    older->cancel();
    exclusive.reset();
  };

  SECTION("the last waiter withdraws")
  {
    older->admit();
    maintenance =
      std::async(std::launch::async, [&] { guard hold(*runtime, client, access::maintenance); });
    REQUIRE(until([&] { return runtime->admission_counts().maintenance_waiters == 1; }));
  }
  SECTION("an older query gets the slot after maintenance")
  {
    exclusive = std::make_unique<guard>(*runtime, client, access::maintenance);
    first     = std::async(std::launch::async, [&] { older->admit(); });
    REQUIRE(until([&] { return runtime->admission_counts().queued_queries == 1; }));
  }
  admission = std::async(std::launch::async, [&] { attempt->admit(); });
  REQUIRE(until([&] { return runtime->admission_counts().queued_queries == (exclusive ? 2 : 1); }));
  auto seen = control->version();
  REQUIRE(f->prepare_shared(plan) == BuildState::kPendingMaintenance);
  REQUIRE_FALSE(context_access::client(*f).transaction.HasActiveTransaction());
  resumed = std::async(std::launch::async, [&, seen] { control->wait_for_change(seen); });
  if (exclusive) {
    exclusive.reset();
    first.get();
  } else {
    client.Interrupt();
    REQUIRE(maintenance.wait_for(5s) == std::future_status::ready);
    REQUIRE_THROWS_AS(maintenance.get(), duckdb::InterruptException);
  }
  REQUIRE(resumed.wait_for(5s) == std::future_status::ready);
  resumed.get();
  CHECK(control->version() != seen);
  CHECK(runtime->admission_counts().queued_queries == 1);
  CHECK(runtime->admission_counts().active_queries == 1);
  REQUIRE(f->prepare_shared(plan) == BuildState::kBuilt);
  f->submit_parked();
  CHECK(control->try_activate() == ActivateState::kPendingAdmission);
  older->finish();
  admission.get();
  REQUIRE(control->try_activate() == ActivateState::kActivated);
  CHECK(f->wait() == ExecutionStatus::kSuccess);
  attempt->finish();
  CHECK(runtime->admission_counts().active_queries == 0);
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "Queued route failure is delivered before a slot becomes available",
                 "[isolated_context][sirius_ffi][ffi_shared][ffi_queued_route]")
{
  auto holder = factory->shared_attempt({9, 4, 3});
  holder->admit();
  auto queued        = std::async(std::launch::async, [&] { attempt->admit(); });
  absl::Cleanup stop = [&] { attempt->cancel(); };
  REQUIRE(until([&] { return runtime->admission_counts().queued_queries == 1; }));
  auto before = runtime->get_query_lifecycle_registry().completed_count();
  auto bad    = prepared(1);
  auto other  = prepared(2);
  auto fault  = bad->execution_control();
  auto peer   = other->execution_control();
  auto failed = std::make_shared<std::atomic<bool>>(false);
  bad->require_route([failed] {
    if (failed->load()) throw duckdb::IOException("route withdrawn before grant");
    return false;
  });
  auto probes = std::make_shared<std::atomic<int>>(0);
  other->require_route([probes] {
    ++*probes;
    return true;
  });
  bad->submit_parked();
  other->submit_parked();
  CHECK(peer->try_activate() == ActivateState::kPendingAdmission);
  auto seen = fault->version();
  CHECK(fault->try_activate() == ActivateState::kPendingAdmission);
  failed->store(true);
  fault->routes_changed();
  fault->wait_for_change(seen);
  REQUIRE(fault->try_activate() == ActivateState::kStopped);
  fault->cancel();
  CHECK(bad->wait() == ExecutionStatus::kSourceError);
  CHECK(bad->execution_error().find("route withdrawn before grant") != std::string::npos);
  CHECK(runtime->admission_counts().queued_queries == 1);
  CHECK(runtime->get_query_lifecycle_registry().completed_count() == before);
  holder->finish();
  queued.get();
  REQUIRE(peer->try_activate() == ActivateState::kActivated);
  CHECK(probes->load() == 2);
  CHECK(other->wait() == ExecutionStatus::kSuccess);
  attempt->finish();
  CHECK(runtime->admission_counts().active_queries == 0);
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "Shared relay rejects a retired owner even when its key is reused",
                 "[isolated_context][sirius_ffi][ffi_shared][ffi_relay_owner]")
{
  auto run_source = [&](SharedAttempt& owner) {
    auto f = owner.fragment(1);
    f->declare_output(7);
    REQUIRE(f->prepare_shared(plan) == BuildState::kBuilt);
    f->submit_parked();
    REQUIRE(f->execution_control()->try_activate() == ActivateState::kActivated);
    REQUIRE(f->wait() == ExecutionStatus::kSuccess);
    return f;
  };
  auto ordinary = make_fragment(*ctx);
  ordinary->declare_output(7);
  ordinary->build(plan);
  ordinary->run();
  attempt->admit();
  auto old = run_source(*attempt);
  attempt->finish();
  auto next_key = key;
  SECTION("next generation") { ++next_key.attempt; }
  SECTION("distinct owner with the same key") { CHECK(old->attempt_key() == next_key); }
  auto next = factory->shared_attempt(next_key);
  next->admit();
  auto receiver = next->fragment(2);
  receiver->declare_input_column(7, "a", "BIGINT");
  REQUIRE(receiver->prepare_shared(stream_read_plan(7)) == BuildState::kBuilt);
  auto independent = make_fragment(*ctx);
  independent->declare_input_column(7, "a", "BIGINT");
  independent->build(stream_read_plan(7));
  CHECK_THROWS(receiver->relay_from(*old, 7, 7, 0));
  CHECK_THROWS(receiver->relay_from(*ordinary, 7, 7, 0));
  CHECK_THROWS(independent->relay_from(*old, 7, 7, 0));
  CHECK(old->output_row_count(7) == 5);
  CHECK(ordinary->output_row_count(7) == 5);
  CHECK_THROWS(receiver->submit_parked());
  CHECK_THROWS(independent->start());
  auto valid = run_source(*next);
  REQUIRE(receiver->relay_from(*valid, 7, 7, 0) > 0);
  receiver->submit_parked();
  REQUIRE(receiver->execution_control()->try_activate() == ActivateState::kActivated);
  CHECK(receiver->wait() == ExecutionStatus::kSuccess);
  next->finish();
  CHECK(result_i64s(*receiver) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
  REQUIRE(independent->relay_from(*ordinary, 7, 7, 0) > 0);
  independent->run();
  CHECK(result_i64s(*independent) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "Late shared builder bypasses a blocked binder at one slot",
                 "[isolated_context][sirius_ffi][ffi_shared]")
{
  using slot_access = sirius::exec::query_admission::access;
  auto& registry    = runtime->get_query_lifecycle_registry();
  const auto before = runtime->admission_counts().completed_queries;
  auto first        = prepared(0);
  auto control      = first->execution_control();
  first->submit_parked();
  auto seen = control->version();
  CHECK(control->try_activate() == ActivateState::kPendingAdmission);
  attempt->admit();
  control->wait_for_change(seen);
  CHECK_THROWS(attempt->admit());
  std::promise<sirius::query_id_t> opened;
  std::promise<void> release;
  auto gate = release.get_future();
  std::optional<sirius::query_id_t> second;
  std::atomic<int> windows{};
  std::atomic<bool> overlap{};
  runtime->window_repository_hook_for_testing = [&](auto id) {
    if (++windows == 1) {
      opened.set_value(id);
      if (gate.wait_for(20s) != std::future_status::ready) throw std::runtime_error("gate timeout");
    } else {
      second  = id;
      auto c  = runtime->admission_counts();
      overlap = registry.size() == 2 && c.active_queries == 1 && c.maintenance_waiters == 1 &&
                !c.maintenance_active;
    }
  };
  auto ordinary = make_fragment(*ctx);
  std::future<void> binder;
  std::future<sirius::exec::query_admission::counts> maintenance;
  std::promise<void> binding;
  std::atomic<bool> captured{};
  bool released         = false;
  absl::Cleanup cleanup = [&] {
    if (!released) release.set_value();
    attempt->cancel();
    first.reset();
    testing::set_capture_pause_hook({});
    runtime->window_repository_hook_for_testing = {};
  };
  REQUIRE(control->try_activate() == ActivateState::kActivated);
  auto id = opened.get_future();
  REQUIRE(id.wait_for(5s) == std::future_status::ready);
  REQUIRE(control->try_activate() == ActivateState::kAlreadyActivated);
  maintenance = std::async(std::launch::async, [&] {
    duckdb::SiriusContext::SlotGuard guard(
      *runtime, context_access::client(*admin), slot_access::maintenance);
    return runtime->admission_counts();
  });
  REQUIRE(until([&] { return runtime->admission_counts().maintenance_waiters == 1; }));

  // Observe a legacy builder inside conn_mutex. It cannot finish planning until
  // maintenance has run. A shared builder must never take that same lock.
  testing::set_capture_pause_hook([&] {
    if (!captured.exchange(true)) binding.set_value();
  });
  binder = std::async(std::launch::async, [&] { ordinary->build(plan); });
  REQUIRE(binding.get_future().wait_for(5s) == std::future_status::ready);
  testing::set_capture_pause_hook({});
  CHECK(binder.wait_for(0s) == std::future_status::timeout);
  auto unrelated = factory->shared_attempt({9, 8, 7});
  auto early     = unrelated->fragment(3);
  // Maintenance refusal must precede any host preparation (including a future
  // receiver attachment that cannot be repeated under the same registration).
  testing::set_capture_pause_hook([] { throw std::runtime_error("bound before planning"); });
  REQUIRE(early->prepare_shared(plan) == BuildState::kPendingMaintenance);
  testing::set_capture_pause_hook({});
  CHECK_THROWS(early->submit_parked());
  auto cancelled = factory->shared_attempt({9, 8, 6});
  auto queued    = std::async(std::launch::async, [&] { cancelled->admit(); });
  auto waiting   = until([&] { return runtime->admission_counts().queued_queries == 1; });
  cancelled->cancel();
  CHECK(waiting);
  CHECK_THROWS(queued.get());
  auto late  = prepared(1);
  auto other = late->execution_control();
  late->submit_parked();
  REQUIRE(other->try_activate() == ActivateState::kActivated);
  REQUIRE(late->wait() == ExecutionStatus::kSuccess);
  REQUIRE(overlap.load());
  REQUIRE(second);
  CHECK(*second != id.get());
  CHECK_THROWS(attempt->finish());
  control->cancel();
  release.set_value();
  released = true;
  REQUIRE(first->wait() == ExecutionStatus::kCancelled);
  gate.get();
  CHECK(runtime->admission_counts().active_queries == 1);
  attempt->finish();
  auto during = maintenance.get();
  CHECK(during.maintenance_active);
  CHECK(during.active_queries == 0);
  CHECK(during.planners == 0);
  binder.get();
  CHECK(registry.size() == 0);
  CHECK(runtime->admission_counts().completed_queries == before + 1);
  CHECK(result_i64s(*late) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
  REQUIRE(early->prepare_shared(plan) == BuildState::kBuilt);
  early.reset();
  unrelated->finish();
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "Parked activation arbitrates late readiness and local stop",
                 "[isolated_context][sirius_ffi][ffi_shared]")
{
  attempt->admit();
  auto& registry = runtime->get_query_lifecycle_registry();
  auto before    = registry.completed_count();
  auto f         = prepared(10);
  auto control   = f->execution_control();
  auto ready     = std::make_shared<std::atomic<bool>>(false);
  f->require_route([ready] { return ready->load(); });
  f->submit_parked();
  CHECK_THROWS(f->require_route([] { return true; }));
  CHECK(control->try_activate() == ActivateState::kPendingRoute);
  auto seen = control->version();
  ready->store(true);
  control->routes_changed();
  control->wait_for_change(seen);
  std::atomic<int> activations{};
  auto activate = [&] {
    if (control->try_activate() == ActivateState::kActivated) ++activations;
  };
  auto racing = std::async(std::launch::async, activate);
  activate();
  racing.get();
  CHECK(activations == 1);
  CHECK_THROWS(attempt->finish());
  REQUIRE(f->wait() == ExecutionStatus::kSuccess);
  control->cancel();
  CHECK(control->try_activate() == ActivateState::kCompleted);
  CHECK(result_i64s(*f) == std::vector<std::int64_t>{1, 2, 3, 4, 5});

  auto failed = prepared(11);
  auto fault  = failed->execution_control();
  failed->require_route([]() -> bool { throw duckdb::OutOfMemoryException("route allocation"); });
  failed->submit_parked();
  CHECK(fault->try_activate() == ActivateState::kStopped);
  CHECK(failed->wait() == ExecutionStatus::kAllocationFailure);
  CHECK(failed->execution_error().find("route allocation") != std::string::npos);

  auto stale   = prepared(12);
  auto stop    = stale->execution_control();
  auto entered = std::make_shared<std::promise<void>>();
  auto resume  = std::make_shared<std::promise<void>>();
  stale->require_route([entered, resume] {
    entered->set_value();
    return resume->get_future().wait_for(10s) == std::future_status::ready;
  });
  stale->submit_parked();
  auto probe = std::async(std::launch::async, [&] { return stop->try_activate(); });
  REQUIRE(entered->get_future().wait_for(5s) == std::future_status::ready);
  stop->cancel();
  REQUIRE(stale->wait() == ExecutionStatus::kCancelled);
  stale.reset();
  attempt->finish();
  auto next = factory->shared_attempt(key);
  next->admit();
  resume->set_value();
  CHECK(probe.get() == ActivateState::kCompleted);
  CHECK(registry.completed_count() == before + 1);
  CHECK(runtime->admission_counts().active_queries == 1);
  next->finish();
  CHECK(runtime->admission_counts().active_queries == 0);
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "Shared rejection, admission failure and deadline are distinct",
                 "[isolated_context][sirius_ffi][ffi_shared]")
{
  auto f = attempt->fragment(0);
  CHECK_THROWS(f->build(plan));
  CHECK_THROWS(f->prepare_shared("invalid"));
  auto stop = f->execution_control();
  REQUIRE(f->prepare_shared(plan) == BuildState::kBuilt);
  CHECK_THROWS(f->run());
  CHECK_THROWS(f->start());
  stop->cancel();
  CHECK_THROWS(f->submit_parked());
  CHECK_THROWS(f->wait());
  f.reset();
  attempt->admit();
  auto duplicate = factory->shared_attempt(key);
  auto g         = duplicate->fragment(1);
  REQUIRE(g->prepare_shared(plan) == BuildState::kBuilt);
  g->submit_parked();
  CHECK_THROWS(duplicate->admit());
  REQUIRE(g->wait() == ExecutionStatus::kFailed);
  CHECK(g->execution_error().find("duplicate") != std::string::npos);
  duplicate->finish();

  auto expired = factory->shared_attempt({3, 4, 5}, std::chrono::steady_clock::now() + 1s);
  auto idle    = expired->fragment(2);
  auto ctrl    = idle->execution_control();
  REQUIRE(idle->prepare_shared(plan) == BuildState::kBuilt);
  idle->submit_parked();
  ctrl->wait_for_change(ctrl->version());
  CHECK(idle->wait() == ExecutionStatus::kCancelled);
  CHECK_THROWS(expired->admit());
  expired->finish();
  attempt->finish();
  CHECK(runtime->admission_counts().active_queries == 0);
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "Shared submit and prepublished stop have one decision",
                 "[isolated_context][sirius_ffi][ffi_shared]")
{
  auto& registry = runtime->get_query_lifecycle_registry();
  auto before    = registry.completed_count();
  for (std::uint32_t i = 0; i < 12; ++i) {
    auto f      = prepared(i);
    auto signal = f->execution_control();
    std::promise<void> submit;
    auto concurrent = std::async(std::launch::async, [&] {
      submit.get_future().wait();
      signal->cancel();
    });
    submit.set_value();
    bool accepted = false;
    try {
      f->submit_parked();
      accepted = true;
    } catch (const duckdb::InterruptException&) {
    }
    concurrent.get();
    if (accepted) {
      CHECK(f->wait() == ExecutionStatus::kCancelled);
    } else {
      CHECK_THROWS(f->wait());
    }
    CHECK_THROWS(f->submit_parked());
  }
  REQUIRE(registry.completed_count() == before);
  auto abandoned = prepared(99);
  auto control   = abandoned->execution_control();
  abandoned->submit_parked();
  attempt.reset();
  CHECK(abandoned->wait() == ExecutionStatus::kCancelled);
  CHECK(control->try_activate() == ActivateState::kCompleted);
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "Shared preparation isolates stream names and guards failed commits",
                 "[isolated_context][sirius_ffi][ffi_shared]")
{
  struct fail_commit final : duckdb::ClientContextState {
    void TransactionCommit(duckdb::MetaTransaction&, duckdb::ClientContext&) override
    {
      throw std::runtime_error("shared commit failed");
    }
  };
  auto build = [&](std::uint32_t worker) {
    auto reader = attempt->fragment(worker);
    reader->declare_input_column(4, "a", "BIGINT");
    return reader->prepare_shared(stream_read_plan(4));
  };
  auto peer = std::async(std::launch::async, [&] { return build(1); });
  CHECK(build(2) == BuildState::kBuilt);
  CHECK(peer.get() == BuildState::kBuilt);
  attempt->admit();
  auto f       = prepared(3);
  auto& client = context_access::client(*f);
  client.registered_state->Insert("ffi_commit", duckdb::make_shared_ptr<fail_commit>());
  auto control = f->execution_control();
  f->submit_parked();
  REQUIRE(control->try_activate() == ActivateState::kActivated);
  REQUIRE(f->wait() == ExecutionStatus::kFailed);
  CHECK(f->execution_error().find("shared commit failed") != std::string::npos);
  CHECK_FALSE(client.transaction.HasActiveTransaction());
  CHECK_THROWS(result_i64s(*f));
  attempt->finish();
  REQUIRE(runtime->admission_counts().active_queries == 0);
  admin->build(plan);
  admin->run();
  CHECK(result_i64s(*admin) == std::vector<std::int64_t>{1, 2, 3, 4, 5});
}
TEST_CASE_METHOD(shared_ffi_fixture,
                 "Shared finish cannot pass preparation or an active window",
                 "[isolated_context][sirius_ffi][ffi_shared]")
{
  auto f       = attempt->fragment(0);
  auto control = f->execution_control();
  std::promise<void> binding, resume;
  testing::set_capture_pause_hook([&] {
    binding.set_value();
    resume.get_future().wait_for(10s);
  });
  absl::Cleanup reset = [] { testing::set_capture_pause_hook({}); };
  auto pending        = std::async(std::launch::async, [&] { return f->prepare_shared(plan); });
  REQUIRE(binding.get_future().wait_for(5s) == std::future_status::ready);
  CHECK(runtime->admission_counts().planners == 1);
  CHECK_THROWS(attempt->finish());
  attempt->admit();
  control->cancel();
  resume.set_value();
  CHECK_THROWS_AS(pending.get(), duckdb::InterruptException);
  CHECK(runtime->admission_counts().planners == 0);
  CHECK_FALSE(context_access::client(*f).transaction.HasActiveTransaction());
  CHECK_THROWS(f->submit_parked());
  testing::set_capture_pause_hook({});

  std::promise<void> opened, release;
  runtime->window_repository_hook_for_testing = [&](auto) {
    opened.set_value();
    release.get_future().wait_for(10s);
  };
  absl::Cleanup clear = [&] { runtime->window_repository_hook_for_testing = {}; };
  auto live           = prepared(1);
  auto signal         = live->execution_control();
  live->submit_parked();
  REQUIRE(signal->try_activate() == ActivateState::kActivated);
  REQUIRE(opened.get_future().wait_for(5s) == std::future_status::ready);
  attempt->cancel();
  CHECK_THROWS(attempt->finish());
  CHECK(runtime->admission_counts().active_queries == 1);
  release.set_value();
  REQUIRE(live->wait() == ExecutionStatus::kCancelled);
  CHECK(runtime->admission_counts().active_queries == 0);
  CHECK(runtime->get_query_lifecycle_registry().size() == 0);
  attempt->finish();
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "Late route exceptions release their diagnostics outside the control lock",
                 "[isolated_context][sirius_ffi][ffi_shared][ffi_route_cleanup]")
{
  attempt->admit();
  auto f                                   = prepared(0);
  std::shared_ptr<ExecutionControl> signal = f->execution_control();
  struct cleanup_observer {
    std::promise<void> destroying, observed;
    std::atomic<bool> responsive{};
  };
  auto observer = std::make_shared<cleanup_observer>();
  f->require_route([signal, observer]() -> bool {
    signal->cancel();
    // Losing the race discards the exception. Its last reference can release
    // external state that needs another control call to complete.
    throw std::shared_ptr<void>(nullptr, [observer](void*) {
      observer->destroying.set_value();
      observer->responsive =
        observer->observed.get_future().wait_for(2s) == std::future_status::ready;
    });
  });
  f->submit_parked();
  auto callback     = std::async(std::launch::async, [signal, observer] {
    if (observer->destroying.get_future().wait_for(5s) == std::future_status::ready) {
      (void)signal->version();
      observer->observed.set_value();
    }
  });
  const auto result = signal->try_activate();
  callback.get();
  CHECK((result == ActivateState::kStopped || result == ActivateState::kCompleted));
  CHECK(observer->responsive.load());
  CHECK(f->wait() == ExecutionStatus::kCancelled);
  attempt->finish();
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "A late member shortens the only queued grant without host assistance",
                 "[isolated_context][sirius_ffi][ffi_shared][ffi_deadline]")
{
  using clock = std::chrono::steady_clock;
  auto holder = factory->shared_attempt({1, 2, 3});
  holder->admit();
  attempt = factory->shared_attempt(key, clock::now() + 20s);
  auto f  = prepared(1);
  f->submit_parked();
  auto control          = f->execution_control();
  auto pending          = std::async(std::launch::async, [&] { attempt->admit(); });
  absl::Cleanup unblock = [&] { attempt->cancel(); };
  REQUIRE(until([&] { return runtime->admission_counts().queued_queries == 1; }));
  REQUIRE(control->try_activate() == ActivateState::kPendingAdmission);
  auto end  = clock::now() + 100ms;
  auto seen = control->version();
  attempt->tighten_deadline(end);
  CHECK(control->version() != seen);
  attempt->tighten_deadline(end + 1s);
  // No helper, host stop or second grant. The FIFO and worker each own a timed wait.
  CHECK(pending.wait_for(2s) == std::future_status::ready);
  CHECK(clock::now() >= end);
  CHECK(runtime->admission_counts().queued_queries == 0);
  CHECK(runtime->admission_counts().completed_queries == 0);
  holder->finish();
  REQUIRE_THROWS_AS(pending.get(), duckdb::InterruptException);
  CHECK_THROWS(attempt->admit());
  CHECK(control->try_activate() != ActivateState::kActivated);
  CHECK(f->wait() == ExecutionStatus::kCancelled);
  CHECK(f->wait_origin() == WaitOrigin::kActivationDeadline);
  attempt->finish();
  CHECK(runtime->get_query_lifecycle_registry().completed_count() == 0);
  CHECK(runtime->admission_counts().completed_queries == 1);
  auto next = factory->shared_attempt(key);
  next->admit();
  next->finish();
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "Deadline changes wake pending maintenance and parked route checks",
                 "[isolated_context][sirius_ffi][ffi_shared][ffi_deadline]")
{
  using clock  = std::chrono::steady_clock;
  using guard  = duckdb::SiriusContext::SlotGuard;
  auto f       = attempt->fragment(1);
  auto control = f->execution_control();
  SECTION("exclusive maintenance remains held")
  {
    guard maintenance(
      *runtime, context_access::client(*admin), sirius::exec::query_admission::access::maintenance);
    auto seen = control->version();
    REQUIRE(f->prepare_shared(plan) == BuildState::kPendingMaintenance);
    auto waiting = std::async(std::launch::async, [&] { control->wait_for_change(seen); });
    auto end     = clock::now() + 100ms;
    attempt->tighten_deadline(end);
    auto woke = waiting.wait_for(1s);
    if (woke != std::future_status::ready) attempt->cancel();
    REQUIRE(woke == std::future_status::ready);
    CHECK(control->version() != seen);
    CHECK(runtime->admission_counts().maintenance_active);
    std::this_thread::sleep_until(end);
    CHECK_THROWS_AS(f->prepare_shared(plan), duckdb::InterruptException);
    CHECK_THROWS(f->wait());
  }
  SECTION("no further route notification")
  {
    attempt->admit();
    REQUIRE(f->prepare_shared(plan) == BuildState::kBuilt);
    f->require_route([] { return false; });
    f->submit_parked();
    REQUIRE(control->try_activate() == ActivateState::kPendingRoute);
    auto waiter = std::async(std::launch::async, [&] { return f->wait(); });
    attempt->tighten_deadline(clock::now() + 60ms);
    auto ready = waiter.wait_for(2s);
    if (ready != std::future_status::ready) attempt->cancel();
    REQUIRE(ready == std::future_status::ready);
    CHECK(waiter.get() == ExecutionStatus::kCancelled);
    CHECK(f->wait_origin() == WaitOrigin::kActivationDeadline);
  }
  SECTION("a ready route returns after the new deadline")
  {
    attempt->admit();
    REQUIRE(f->prepare_shared(plan) == BuildState::kBuilt);
    std::promise<void> entered, release;
    f->require_route([&] {
      entered.set_value();
      return release.get_future().wait_for(5s) == std::future_status::ready;
    });
    f->submit_parked();
    auto probe = std::async(std::launch::async, [&] { return control->try_activate(); });
    REQUIRE(entered.get_future().wait_for(2s) == std::future_status::ready);
    attempt->tighten_deadline(clock::now());
    release.set_value();
    auto gate = probe.get();
    CHECK((gate == ActivateState::kCompleted || gate == ActivateState::kStopped));
    CHECK(f->wait() == ExecutionStatus::kCancelled);
    CHECK(f->wait_origin() == WaitOrigin::kActivationDeadline);
  }
  attempt->finish();
  CHECK(runtime->admission_counts().active_queries == 0);
  CHECK(runtime->get_query_lifecycle_registry().completed_count() == 0);
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "Only the effective exception determines the late wait origin",
                 "[isolated_context][sirius_ffi][ffi_shared][ffi_deadline]")
{
  using clock = std::chrono::steady_clock;
  enum class mode { before_open, control, attempt_stop, commit };
  struct hook final : duckdb::ClientContextState {
    mode fault{};
    std::promise<void> entered, release;
    void pause()
    {
      entered.set_value();
      if (release.get_future().wait_for(10s) != std::future_status::ready)
        throw std::runtime_error("transaction watchdog");
    }
    void TransactionBegin(duckdb::MetaTransaction&, duckdb::ClientContext&) override
    {
      if (fault != mode::commit) pause();
    }
    void TransactionCommit(duckdb::MetaTransaction&, duckdb::ClientContext&) override
    {
      if (fault == mode::commit) {
        pause();
        throw duckdb::InterruptException();
      }
    }
  };
  for (auto fault : {mode::before_open, mode::control, mode::attempt_stop, mode::commit}) {
    CAPTURE(fault);
    auto before     = runtime->get_query_lifecycle_registry().completed_count();
    auto observer   = duckdb::make_shared_ptr<hook>();
    observer->fault = fault;
    attempt         = factory->shared_attempt(key, clock::now() + 30s);
    attempt->admit();
    auto f       = prepared(4);
    auto& client = context_access::client(*f);
    client.registered_state->Insert("wait_origin", observer);
    auto control = f->execution_control();
    f->submit_parked();
    REQUIRE(control->try_activate() == ActivateState::kActivated);
    REQUIRE(observer->entered.get_future().wait_for(5s) == std::future_status::ready);
    if (fault == mode::control) control->cancel();
    if (fault == mode::attempt_stop) attempt->cancel();
    if (fault != mode::commit) attempt->tighten_deadline(clock::now());
    observer->release.set_value();
    REQUIRE(until([&] { return control->try_activate() == ActivateState::kCompleted; }));
    // Neither a late cancellation nor a late reader may relabel the worker's error.
    attempt->tighten_deadline(clock::now());
    attempt->cancel();
    REQUIRE(f->wait() == ExecutionStatus::kCancelled);
    auto expected = fault == mode::commit        ? WaitOrigin::kCommit
                    : fault == mode::before_open ? WaitOrigin::kExecutionDeadline
                                                 : WaitOrigin::kExecutionCancelled;
    CHECK(f->wait_origin() == expected);
    CHECK_FALSE(client.transaction.HasActiveTransaction());
    CHECK(runtime->get_query_lifecycle_registry().completed_count() ==
          before + (fault == mode::commit ? 1 : 0));
    CHECK(runtime->admission_counts().active_queries == 0);
  }
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "A delivered credential observes withdrawal without a callback or another wait",
                 "[isolated_context][sirius_ffi][ffi_shared][ffi_deadline][member_stop]")
{
  namespace bridge = sirius::ffi::detail;
  using clock      = std::chrono::steady_clock;
  auto owner       = std::make_shared<bridge::attempt_state>(
    key, runtime->make_shared_deadline(clock::time_point::max()));
  owner->admit(*runtime);
  bridge::execution_state member(owner, 1);
  member.submitted = member.activated = true;
  auto delivered                      = member.await_activation({});
  auto peer                           = *owner->credential;
  {
    std::lock_guard lock(owner->mutex);
    member.withdraw();
    REQUIRE(member.stopped());
    CHECK(delivered.stop_reason() == bridge::admission::shared_stop::cancelled);
    CHECK_FALSE(peer.interrupted());
    member.withdraw();
    CHECK(delivered.interrupted());
  }
  REQUIRE(owner->deadline->tighten(clock::now()));
  CHECK(delivered.stop_reason() == bridge::admission::shared_stop::cancelled);
  CHECK(peer.stop_reason() == bridge::admission::shared_stop::deadline);
  CHECK(runtime->admission_counts().active_queries == 0);
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "Two controls preserve the first stop before window publication",
                 "[isolated_context][sirius_ffi][ffi_shared][ffi_deadline_race][member_stop]")
{
  for (bool deadline_first : {false, true}) {
    CAPTURE(deadline_first);
    attempt        = factory->shared_attempt(key);
    auto& registry = runtime->get_query_lifecycle_registry();
    auto before    = registry.completed_count();
    attempt->admit();
    auto f      = prepared(1);
    auto first  = f->execution_control();
    auto second = f->execution_control();
    std::promise<void> entered, release;
    auto gate                                      = release.get_future();
    runtime->before_shared_publication_for_testing = [&] {
      entered.set_value();
      if (gate.wait_for(10s) != std::future_status::ready) throw std::runtime_error("gate timeout");
    };
    bool released         = false;
    absl::Cleanup cleanup = [&] {
      if (!released) release.set_value();
      f.reset();
      runtime->before_shared_publication_for_testing = {};
    };
    f->submit_parked();
    REQUIRE(first->try_activate() == ActivateState::kActivated);
    REQUIRE(entered.get_future().wait_for(5s) == std::future_status::ready);
    auto seen = second->version();
    if (deadline_first) attempt->tighten_deadline(std::chrono::steady_clock::now());
    auto cancel = std::async(std::launch::async, [&] { first->cancel(); });
    REQUIRE(until([&] { return second->version() != seen; }));
    second->cancel();
    REQUIRE(second->try_activate() == ActivateState::kStopped);
    if (!deadline_first) attempt->tighten_deadline(std::chrono::steady_clock::now());
    release.set_value();
    released = true;
    CHECK(f->wait() == ExecutionStatus::kCancelled);
    CHECK(f->wait_origin() ==
          (deadline_first ? WaitOrigin::kExecutionDeadline : WaitOrigin::kExecutionCancelled));
    cancel.get();
    attempt->finish();
    CHECK(registry.completed_count() == before);
    CHECK(registry.size() == 0);
    CHECK(runtime->admission_counts().active_queries == 0);
  }
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "A withdrawn member cannot open or inherit a later timeout",
                 "[isolated_context][sirius_ffi][ffi_shared][ffi_deadline]")
{
  auto& registry = runtime->get_query_lifecycle_registry();
  for (bool expire : {false, true}) {
    CAPTURE(expire);
    attempt = factory->shared_attempt(key);
    attempt->admit();
    auto before         = registry.completed_count();
    auto f              = prepared(1);
    auto control        = f->execution_control();
    bool reached        = false;
    absl::Cleanup reset = [&] { runtime->before_shared_publication_for_testing = {}; };
    runtime->before_shared_publication_for_testing = [&] {
      reached = true;
      control->cancel();
      if (expire) attempt->tighten_deadline(std::chrono::steady_clock::now());
    };
    f->submit_parked();
    REQUIRE(control->try_activate() == ActivateState::kActivated);
    REQUIRE(f->wait() == ExecutionStatus::kCancelled);
    REQUIRE(reached);
    CHECK(f->wait_origin() == WaitOrigin::kExecutionCancelled);
    CHECK(registry.completed_count() == before);
    CHECK(registry.size() == 0);
    std::move(reset).Invoke();
    if (!expire) {
      auto peer = prepared(2);
      auto next = peer->execution_control();
      peer->submit_parked();
      REQUIRE(next->try_activate() == ActivateState::kActivated);
      REQUIRE(peer->wait() == ExecutionStatus::kSuccess);
      CHECK(registry.completed_count() == before + 1);
    }
    attempt->finish();
    CHECK(runtime->admission_counts().active_queries == 0);
  }
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "An expired open window blocks maintenance through retirement",
                 "[isolated_context][sirius_ffi][ffi_shared][ffi_deadline]")
{
  auto f       = prepared(1);
  auto control = f->execution_control();
  std::promise<void> open, release;
  auto gate                                   = release.get_future();
  runtime->window_repository_hook_for_testing = [&](auto) {
    open.set_value();
    if (gate.wait_for(10s) != std::future_status::ready)
      throw std::runtime_error("window watchdog");
  };
  auto& client = context_access::client(*admin);
  std::future<bool> maintenance;
  bool released         = false;
  absl::Cleanup cleanup = [&] {
    if (!released) release.set_value();
    attempt->cancel();
    f.reset();
    runtime->window_repository_hook_for_testing = {};
  };
  attempt->admit();
  f->submit_parked();
  REQUIRE(control->try_activate() == ActivateState::kActivated);
  REQUIRE(open.get_future().wait_for(5s) == std::future_status::ready);
  maintenance = std::async(std::launch::async, [&] {
    duckdb::SiriusContext::SlotGuard hold(
      *runtime, client, sirius::exec::query_admission::access::maintenance);
    auto counts = runtime->admission_counts();
    return counts.maintenance_active && !counts.active_queries &&
           runtime->get_query_lifecycle_registry().size() == 0;
  });
  REQUIRE(until([&] { return runtime->admission_counts().maintenance_waiters == 1; }));
  attempt->tighten_deadline(std::chrono::steady_clock::now());
  CHECK(runtime->admission_counts().active_queries == 1);
  CHECK(maintenance.wait_for(0s) == std::future_status::timeout);
  attempt->cancel();
  release.set_value();
  released = true;
  REQUIRE(f->wait() == ExecutionStatus::kCancelled);
  CHECK(f->wait_origin() == WaitOrigin::kExecutionDeadline);
  CHECK(maintenance.get());
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "A delayed FIFO notification cannot replace the close decision",
                 "[isolated_context][sirius_ffi][ffi_shared][ffi_deadline][delayed_signal]")
{
  namespace bridge = sirius::ffi::detail;
  using clock      = std::chrono::steady_clock;
  auto holder      = factory->shared_attempt({9, 4, 3});
  holder->admit();
  auto state =
    std::make_shared<bridge::attempt_state>(key, runtime->make_shared_deadline(clock::now() + 1s));
  auto pending = std::async(std::launch::async, [&] {
    try {
      state->admit(*runtime);
    } catch (...) {
      return bridge::shared_wait_origin(std::current_exception());
    }
    return WaitOrigin::kOther;
  });
  REQUIRE(until([&] { return runtime->admission_counts().queued_queries == 1; }));
  // The waiter already copied its token. Delay delivery until after the
  // deadline, as if close were descheduled after unlocking and before stop.
  auto deferred = std::move(state->stop);
  state->close(true);
  REQUIRE(state->closed == bridge::admission::shared_stop::cancelled);
  auto outcome = pending.get();
  deferred.request_stop();
  CHECK(outcome == WaitOrigin::kActivationCancelled);
  CHECK(runtime->admission_counts().queued_queries == 0);
  CHECK(runtime->admission_counts().active_queries == 1);
  holder->finish();
  CHECK(runtime->admission_counts().active_queries == 0);
}

TEST_CASE_METHOD(shared_ffi_fixture,
                 "Tightening competes with close and cannot revive a retired attempt",
                 "[isolated_context][sirius_ffi][ffi_shared][ffi_deadline_race]")
{
  using clock = std::chrono::steady_clock;
  auto before = runtime->admission_counts().completed_queries;
  for (int i = 0; i < 24; ++i) {
    auto a = factory->shared_attempt(key);
    a->admit();
    std::promise<void> start;
    auto race = std::async(std::launch::async, [&] {
      start.get_future().wait();
      a->tighten_deadline(clock::now());
    });
    start.set_value();
    if (i % 2)
      a->cancel();
    else
      a->finish();
    race.get();
    a->tighten_deadline(clock::now() + 1h);
    REQUIRE_THROWS(a->admit());
    REQUIRE_THROWS(a->fragment(0));
    CHECK(runtime->admission_counts().active_queries == 0);
    ++before;
    CHECK(runtime->admission_counts().completed_queries == before);
  }
}
}  // namespace
