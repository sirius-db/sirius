// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/context_internal.hpp"
#include "c_api/execution_internal.hpp"
#include "c_api/plan_internal.hpp"
#include "c_api/prepare_internal.hpp"
#include "catch.hpp"
#include "data/data_batch_utils.hpp"
#include "sirius_context.hpp"
#include "utils/scoped_temp_directory.hpp"

#include <cuda_runtime_api.h>

#include <sirius-c/arrow.h>
#include <sirius-c/context/config_builder.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <new>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {

template <auto Destroy, class T>
auto own(T* handle)
{
  return std::unique_ptr<T, decltype(Destroy)>(handle, Destroy);
}

const auto parquet_fixture = std::filesystem::path(__FILE__).parent_path().parent_path() /
                             "integration/data/iceberg_eq_seq_number/data/data1.parquet";

auto make_c_context()
{
  sirius_context_config_builder* builder = nullptr;
  REQUIRE(sirius_context_config_builder_create(&builder, nullptr) == SIRIUS_SUCCESS);
  auto owned_builder            = own<sirius_context_config_builder_release>(builder);
  sirius_context_config* config = nullptr;
  REQUIRE(sirius_context_config_builder_build(builder, &config, nullptr) == SIRIUS_SUCCESS);
  auto owned_config       = own<sirius_context_config_release>(config);
  sirius_context* context = nullptr;
  REQUIRE(sirius_context_create(config, &context, nullptr) == SIRIUS_SUCCESS);
  return own<sirius_context_destroy>(context);
}

auto make_c_scan_plan(std::string_view path, bool filter_rows = false)
{
  const sirius_field field{"count", 5, SIRIUS_TYPE_INT64, 1};
  sirius_schema* schema = nullptr;
  REQUIRE(sirius_schema_create(&field, 1, &schema, nullptr) == SIRIUS_SUCCESS);
  auto owned_schema       = own<sirius_schema_release>(schema);
  sirius_plan_node* input = nullptr;
  REQUIRE(sirius_plan_scan_parquet(path.data(), path.size(), schema, &input, nullptr) ==
          SIRIUS_SUCCESS);
  auto root = own<sirius_plan_node_release>(input);
  if (filter_rows) {
    sirius_expression* column = nullptr;
    REQUIRE(sirius_expression_column(input, 0, &column, nullptr) == SIRIUS_SUCCESS);
    auto owned_column          = own<sirius_expression_release>(column);
    sirius_expression* literal = nullptr;
    REQUIRE(sirius_expression_literal_int64(1, &literal, nullptr) == SIRIUS_SUCCESS);
    auto owned_literal           = own<sirius_expression_release>(literal);
    sirius_expression* predicate = nullptr;
    REQUIRE(sirius_expression_compare(
              literal, SIRIUS_COMPARISON_LESS, column, &predicate, nullptr) == SIRIUS_SUCCESS);
    auto owned_predicate     = own<sirius_expression_release>(predicate);
    sirius_plan_node* filter = nullptr;
    REQUIRE(sirius_plan_filter(input, predicate, &filter, nullptr) == SIRIUS_SUCCESS);
    root.reset(filter);
  }
  sirius_plan* plan = nullptr;
  REQUIRE(sirius_plan_from_root(root.get(), &plan, nullptr) == SIRIUS_SUCCESS);
  return own<sirius_plan_release>(plan);
}

auto make_local_bindings()
{
  sirius_bindings* bindings = nullptr;
  REQUIRE(sirius_bindings_local(&bindings, nullptr) == SIRIUS_SUCCESS);
  return own<sirius_bindings_destroy>(bindings);
}

auto prepare_c_scan(const sirius_context& context, bool filter_rows = false)
{
  auto plan                      = make_c_scan_plan(parquet_fixture.native(), filter_rows);
  auto bindings                  = make_local_bindings();
  sirius_prepared_plan* prepared = nullptr;
  REQUIRE(sirius_context_prepare(&context, plan.get(), bindings.get(), &prepared, nullptr) ==
          SIRIUS_SUCCESS);
  return own<sirius_prepared_plan_destroy>(prepared);
}

}  // namespace

TEST_CASE("public prepare rejects a filter expression outside the engine AST range",
          "[public_context][isolated_context][prepare]")
{
  if constexpr (sizeof(size_t) <= sizeof(uint32_t)) { SKIP("requires a wider public index type"); }

  auto context                     = make_c_context();
  sirius_bindings* bindings_handle = nullptr;
  REQUIRE(sirius_bindings_local(&bindings_handle, nullptr) == SIRIUS_SUCCESS);
  const std::unique_ptr<sirius_bindings, decltype(&sirius_bindings_destroy)> bindings(
    bindings_handle, sirius_bindings_destroy);

  namespace plan = sirius::c_api::plan;
  const sirius_field field{"keep", 4, SIRIUS_TYPE_BOOLEAN, 1};
  sirius_schema* schema_handle = nullptr;
  REQUIRE(sirius_schema_create(&field, 1, &schema_handle, nullptr) == SIRIUS_SUCCESS);
  const plan::owner<sirius_schema> schema(schema_handle);
  constexpr std::string_view path = "unused.parquet";
  sirius_plan_node* scan_handle   = nullptr;
  REQUIRE(sirius_plan_scan_parquet(path.data(), path.size(), schema.get(), &scan_handle, nullptr) ==
          SIRIUS_SUCCESS);
  const plan::owner<sirius_plan_node> scan(scan_handle);
  // Construct the reference internally to exercise a size_t ordinal that the engine AST
  // cannot represent without building a schema with billions of fields.
  sirius_expression predicate(SIRIUS_TYPE_BOOLEAN,
                              true,
                              plan::acquire(scan.get()),
                              plan::column{std::numeric_limits<size_t>::max()},
                              1);
  sirius_plan_node* filter_handle = nullptr;
  REQUIRE(sirius_plan_filter(scan.get(), &predicate, &filter_handle, nullptr) == SIRIUS_SUCCESS);
  const plan::owner<sirius_plan_node> filter(filter_handle);
  sirius_plan* plan_handle = nullptr;
  REQUIRE(sirius_plan_from_root(filter.get(), &plan_handle, nullptr) == SIRIUS_SUCCESS);
  const plan::owner<sirius_plan> query(plan_handle);

  sirius_prepared_plan* prepared = nullptr;
  sirius_error* error            = nullptr;
  const auto status =
    sirius_context_prepare(context.get(), query.get(), bindings.get(), &prepared, &error);
  const std::unique_ptr<sirius_prepared_plan, decltype(&sirius_prepared_plan_destroy)>
    prepared_owner(prepared, sirius_prepared_plan_destroy);
  const std::unique_ptr<sirius_error, decltype(&sirius_error_destroy)> diagnostic(
    error, sirius_error_destroy);
  CHECK(status == SIRIUS_UNSUPPORTED);
  CHECK(prepared == nullptr);
  CHECK(std::string_view(sirius_error_message(error)).find("column index") !=
        std::string_view::npos);
}

TEST_CASE("public start consumes a prepared handle only after argument validation",
          "[public_context][isolated_context][start]")
{
  auto context                = make_c_context();
  auto prepared               = prepare_c_scan(*context);
  auto* slot                  = prepared.get();
  sirius_batch_reader* reader = nullptr;
  CHECK(sirius_prepared_plan_start(&slot, nullptr, &reader, nullptr) == SIRIUS_INVALID_ARGUMENT);
  REQUIRE(slot == prepared.get());

  // Simulate an operator-construction failure after argument validation.
  auto description = std::get<sirius::planner::bound_parquet_scan>(prepared->root->binding);
  description.output.front() = description.columns.size();
  prepared->root             = std::make_unique<sirius::planner::prepared_node>(
    sirius::planner::prepared_node{prepared->root->plan_node, std::move(description)});

  slot                        = prepared.release();
  sirius_execution* execution = nullptr;
  const auto status           = sirius_prepared_plan_start(&slot, &execution, &reader, nullptr);
  prepared.reset(slot);
  auto owned_execution = own<sirius_execution_destroy>(execution);
  CHECK(status == SIRIUS_INTERNAL_ERROR);
  CHECK(slot == nullptr);
  CHECK(execution == nullptr);
  CHECK(reader == nullptr);
}

TEST_CASE("public execution can be destroyed while queued for admission",
          "[public_context][isolated_context][start]")
{
  using namespace std::chrono_literals;
  auto context   = make_c_context();
  auto prepared  = prepare_c_scan(*context);
  auto execution = own<sirius_execution_destroy>(static_cast<sirius_execution*>(nullptr));
  auto& runtime  = *context->engine;
  std::optional permit(duckdb::SiriusContext::AdmittedQuery::acquire(runtime));

  auto* slot                  = prepared.release();
  sirius_execution* started   = nullptr;
  sirius_batch_reader* reader = nullptr;
  const auto status           = sirius_prepared_plan_start(&slot, &started, &reader, nullptr);
  prepared.reset(slot);
  execution.reset(started);
  auto owned_reader = own<sirius_batch_reader_destroy>(reader);
  REQUIRE(status == SIRIUS_SUCCESS);

  const auto deadline = std::chrono::steady_clock::now() + 10s;
  while (runtime.admission_counts().queued_queries == 0 &&
         std::chrono::steady_clock::now() < deadline) {
    std::this_thread::sleep_for(1ms);
  }
  REQUIRE(runtime.admission_counts().queued_queries == 1);
  auto destroyed =
    std::async(std::launch::async, [owned = std::move(execution)]() mutable { owned.reset(); });
  const auto while_permit_held = destroyed.wait_for(5s);
  if (while_permit_held == std::future_status::ready) {
    CHECK(runtime.admission_counts().queued_queries == 0);
    CHECK(runtime.admission_counts().active_queries == 1);
  }
  permit.reset();
  destroyed.get();
  CHECK(while_permit_held == std::future_status::ready);
  CHECK(runtime.admission_counts().active_queries == 0);
}

TEST_CASE("public execution cancels a running query when destroyed",
          "[public_context][isolated_context][start]")
{
  using namespace std::chrono_literals;
  auto context  = make_c_context();
  auto prepared = prepare_c_scan(*context);

  std::promise<void> entered;
  auto running = entered.get_future();
  std::once_flag first_batch;
  std::atomic<bool> saw_stop{false};
  auto observe = [&](const auto&, ::cuda::stream_ref, std::stop_token stop) {
    std::call_once(first_batch, [&] {
      entered.set_value();
      std::mutex mutex;
      std::unique_lock lock(mutex);
      std::condition_variable_any changed;
      changed.wait_for(lock, stop, 10s, [] { return false; });
      saw_stop.store(stop.stop_requested());
    });
  };
  auto* slot                  = prepared.release();
  sirius_execution* started   = nullptr;
  sirius_batch_reader* reader = nullptr;
  const auto status =
    sirius::c_api::start_observing_batches(&slot, &started, &reader, nullptr, observe);
  prepared.reset(slot);
  auto execution    = own<sirius_execution_destroy>(started);
  auto owned_reader = own<sirius_batch_reader_destroy>(reader);
  REQUIRE(status == SIRIUS_SUCCESS);
  REQUIRE(running.wait_for(10s) == std::future_status::ready);
  CHECK(context->engine->admission_counts().active_queries == 1);
  execution.reset();
  CHECK(saw_stop.load());
  CHECK(context->engine->admission_counts().active_queries == 0);
}

TEST_CASE("public execution filters the expected values",
          "[public_context][isolated_context][start]")
{
  auto context  = make_c_context();
  auto prepared = prepare_c_scan(*context, true);

  std::vector<int64_t> values;
  std::mutex mutex;
  auto observe =
    [&](const cucascade::read_only_data_batch& batch, ::cuda::stream_ref stream, std::stop_token) {
      const auto& gpu = batch.get_data()->cast<cucascade::gpu_table_representation>();
      gpu.wait_for_writer(stream);
      const auto table  = gpu.get_table_view();
      const auto column = table.column(0);
      std::vector<int64_t> local(column.size());
      if (!local.empty()) {
        if (cudaMemcpyAsync(local.data(),
                            column.data<int64_t>(),
                            local.size() * sizeof(int64_t),
                            cudaMemcpyDeviceToHost,
                            stream.get()) != cudaSuccess) {
          throw std::runtime_error("Could not read the observed output batch");
        }
        stream.sync();
      }
      std::lock_guard lock(mutex);
      values.insert(values.end(), local.begin(), local.end());
    };

  auto* slot                  = prepared.release();
  sirius_execution* started   = nullptr;
  sirius_batch_reader* reader = nullptr;
  const auto status =
    sirius::c_api::start_observing_batches(&slot, &started, &reader, nullptr, observe);
  prepared.reset(slot);
  auto execution    = own<sirius_execution_destroy>(started);
  auto owned_reader = own<sirius_batch_reader_destroy>(reader);
  REQUIRE(status == SIRIUS_SUCCESS);
  started = execution.release();
  sirius_execution_report report{};
  const auto outcome = sirius_execution_wait(&started, &report, nullptr);
  execution.reset(started);
  REQUIRE(outcome == SIRIUS_SUCCESS);
  CHECK(report.rows == 2);
  std::ranges::sort(values);
  CHECK(values == std::vector<int64_t>{2, 3});
}

TEST_CASE("public execution reports a malformed Parquet footer as a source mismatch",
          "[public_context][isolated_context][start]")
{
  sirius::test::scoped_temp_directory temporary;
  const auto path = std::filesystem::path(temporary.directory) / "corrupt.parquet";
  {
    // Valid magic and footer length surround an invalid Compact Protocol field.
    constexpr char corrupt[] =
      "PAR1"
      "\x1d"
      "\x01\x00\x00\x00"
      "PAR1";
    std::ofstream file(path, std::ios::binary);
    file.write(corrupt, sizeof(corrupt) - 1);
    file.close();
    REQUIRE(file.good());
  }

  auto context                    = make_c_context();
  auto plan                       = make_c_scan_plan(path.native());
  auto bindings                   = make_local_bindings();
  sirius_prepare_options* options = nullptr;
  REQUIRE(sirius_prepare_options_create(SIRIUS_SOURCE_CHECK_AT_PREPARE, &options, nullptr) ==
          SIRIUS_SUCCESS);
  auto owned_options             = own<sirius_prepare_options_destroy>(options);
  sirius_prepared_plan* prepared = nullptr;
  sirius_error* error            = nullptr;
  const auto checked             = sirius_context_prepare_with(
    context.get(), plan.get(), bindings.get(), options, &prepared, &error);
  auto owned_prepared = own<sirius_prepared_plan_destroy>(prepared);
  auto diagnostic     = own<sirius_error_destroy>(error);
  CHECK(checked == SIRIUS_SOURCE_MISMATCH);
  CHECK(prepared == nullptr);
  REQUIRE(diagnostic);
  CHECK(
    std::string_view(sirius_error_message(diagnostic.get())).find("invalid compact field type") !=
    std::string_view::npos);

  diagnostic.reset();
  error = nullptr;

  REQUIRE(sirius_context_prepare(context.get(), plan.get(), bindings.get(), &prepared, nullptr) ==
          SIRIUS_SUCCESS);
  owned_prepared.reset(prepared);
  auto* slot                  = owned_prepared.release();
  sirius_execution* started   = nullptr;
  sirius_batch_reader* reader = nullptr;
  const auto status           = sirius_prepared_plan_start(&slot, &started, &reader, nullptr);
  owned_prepared.reset(slot);
  auto execution = own<sirius_execution_destroy>(started);
  auto owned_reader = own<sirius_batch_reader_destroy>(reader);
  REQUIRE(status == SIRIUS_SUCCESS);

  started = execution.release();
  sirius_execution_report report{};
  const auto result = sirius_execution_wait(&started, &report, &error);
  execution.reset(started);
  diagnostic.reset(error);
  CHECK(result == SIRIUS_SOURCE_MISMATCH);
  REQUIRE(diagnostic);
  CHECK(
    std::string_view(sirius_error_message(diagnostic.get())).find("invalid compact field type") !=
    std::string_view::npos);
}

TEST_CASE("public host output reports allocation failure to the reader and execution",
          "[public_context][isolated_context][start]")
{
  auto context  = make_c_context();
  auto prepared = prepare_c_scan(*context);
  auto observe  = [](const auto&, ::cuda::stream_ref, std::stop_token) { throw std::bad_alloc{}; };

  auto* slot                  = prepared.release();
  sirius_execution* started   = nullptr;
  sirius_batch_reader* reader = nullptr;
  const auto status =
    sirius::c_api::start_observing_batches(&slot, &started, &reader, nullptr, observe);
  prepared.reset(slot);
  auto execution    = own<sirius_execution_destroy>(started);
  auto owned_reader = own<sirius_batch_reader_destroy>(reader);
  REQUIRE(status == SIRIUS_SUCCESS);

  ArrowArray batch{};
  sirius_error* reader_error = nullptr;
  const auto read_status     = sirius_batch_reader_next(reader, &batch, &reader_error);
  auto owned_reader_error    = own<sirius_error_destroy>(reader_error);
  if (batch.release) batch.release(&batch);
  CHECK(read_status == SIRIUS_ALLOCATION_FAILURE);

  started = execution.release();
  sirius_execution_report report{1, 1};
  sirius_error* wait_error = nullptr;
  const auto wait_status   = sirius_execution_wait(&started, &report, &wait_error);
  execution.reset(started);
  auto owned_wait_error = own<sirius_error_destroy>(wait_error);
  CHECK(wait_status == SIRIUS_ALLOCATION_FAILURE);
  CHECK(started == nullptr);
  CHECK(report.rows == 0);
  CHECK(report.batches == 0);
  REQUIRE(reader_error != nullptr);
  REQUIRE(wait_error != nullptr);
  CHECK(std::string_view(sirius_error_message(reader_error)) ==
        std::string_view(sirius_error_message(wait_error)));
}
