// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/context_internal.hpp"
#include "c_api/execution_internal.hpp"
#include "c_api/plan_internal.hpp"
#include "c_api/prepare_internal.hpp"
#include "catch.hpp"
#include "data/data_batch_utils.hpp"
#include "pipeline/completion_handler.hpp"
#include "sirius_context.hpp"
#include "utils/host_allocation_fault.hpp"
#include "utils/scoped_temp_directory.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>

#include <cuda_runtime_api.h>

#include <core_functions_extension.hpp>
#include <duckdb/common/arrow/arrow.hpp>
#include <parquet_extension.hpp>
#include <sirius-c/arrow.h>
#include <sirius-c/context/config_builder.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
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
#include <type_traits>
#include <vector>

extern "C" int sirius_test_read_arrow_batch(sirius_batch_reader** reader);

static_assert(std::string_view(ARROW_STATISTICS_KEY_NULL_COUNT_EXACT) == "ARROW:null_count:exact");
static_assert(sizeof(ArrowArrayStream::get_next) == sizeof(void*));

namespace {

void release_reader(ArrowArrayStream* stream)
{
  if (stream->release) stream->release(stream);
}

sirius_status start_stream(sirius_prepared_plan** plan,
                           sirius_execution** execution,
                           ArrowArrayStream* stream,
                           sirius_error** error,
                           sirius::op::arrow_batch_observer observe       = {},
                           sirius::output::host_buffer_allocator allocate = {})
{
  if (stream) *stream = {};
  sirius_batch_reader* reader = nullptr;
  const auto status           = sirius::c_api::start_observing_batches(
    plan, execution, stream ? &reader : nullptr, error, std::move(observe), std::move(allocate));
  if (status != SIRIUS_SUCCESS || !reader) return status;
  const auto converted = sirius_batch_reader_into_arrow_stream(&reader, stream, error);
  sirius_batch_reader_destroy(reader);
  return converted;
}

template <auto Destroy, class T>
auto own(T* handle)
{
  return std::unique_ptr<T, decltype(Destroy)>(handle, Destroy);
}

const auto parquet_fixture = std::filesystem::path(__FILE__).parent_path().parent_path() /
                             "integration/data/iceberg_eq_seq_number/data/data1.parquet";

auto make_c_context(std::string_view config_path = {})
{
  sirius_context_config_builder* builder = nullptr;
  if (config_path.empty()) {
    REQUIRE(sirius_context_config_builder_create(&builder, nullptr) == SIRIUS_SUCCESS);
  } else {
    REQUIRE(sirius_context_config_builder_from_yaml(
              config_path.data(), config_path.size(), &builder, nullptr) == SIRIUS_SUCCESS);
  }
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
  sirius_plan_node* terminal = nullptr;
  REQUIRE(sirius_plan_output(root.get(), "result", 6, &terminal, nullptr) == SIRIUS_SUCCESS);
  auto collector    = own<sirius_plan_node_release>(terminal);
  sirius_plan* plan = nullptr;
  REQUIRE(sirius_plan_from_root(collector.get(), &plan, nullptr) == SIRIUS_SUCCESS);
  return own<sirius_plan_release>(plan);
}

auto make_local_bindings()
{
  sirius_bindings* bindings = nullptr;
  REQUIRE(sirius_bindings_local(&bindings, nullptr) == SIRIUS_SUCCESS);
  return own<sirius_bindings_destroy>(bindings);
}

auto prepare_c_scan(const sirius_context& context,
                    bool filter_rows                  = false,
                    const std::filesystem::path& path = parquet_fixture,
                    sirius_output_delivery delivery   = SIRIUS_OUTPUT_MATERIALIZED_HOST_ARROW)
{
  auto plan                       = make_c_scan_plan(path.native(), filter_rows);
  auto bindings                   = make_local_bindings();
  sirius_prepared_plan* prepared  = nullptr;
  sirius_prepare_options* options = nullptr;
  REQUIRE(sirius_prepare_options_create_with_output_delivery(
            SIRIUS_SOURCE_CHECK_AT_OPEN, delivery, &options, nullptr) == SIRIUS_SUCCESS);
  auto owned_options = own<sirius_prepare_options_destroy>(options);
  REQUIRE(sirius_context_prepare_with(
            &context, plan.get(), bindings.get(), options, &prepared, nullptr) == SIRIUS_SUCCESS);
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
  sirius_plan_node* terminal = nullptr;
  REQUIRE(sirius_plan_output(filter.get(), "result", 6, &terminal, nullptr) == SIRIUS_SUCCESS);
  auto collector           = own<sirius_plan_node_release>(terminal);
  sirius_plan* plan_handle = nullptr;
  REQUIRE(sirius_plan_from_root(collector.get(), &plan_handle, nullptr) == SIRIUS_SUCCESS);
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
  auto context  = make_c_context();
  auto prepared = prepare_c_scan(*context);
  auto* slot    = prepared.get();
  ArrowArrayStream reader{};
  CHECK(start_stream(&slot, nullptr, &reader, nullptr) == SIRIUS_INVALID_ARGUMENT);
  REQUIRE(slot == prepared.get());
  sirius_execution* missing_reader = nullptr;
  CHECK(start_stream(&slot, &missing_reader, nullptr, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(missing_reader == nullptr);
  REQUIRE(slot == prepared.get());

  // Simulate an operator-construction failure after argument validation.
  using namespace sirius::planner;
  const auto& original       = *prepared->root.input;
  auto description           = std::get<bound_parquet_scan>(original.binding);
  description.output.front() = description.columns.size();
  prepared->root.input =
    std::make_unique<prepared_node>(prepared_node{original.plan_node, std::move(description)});

  slot                        = prepared.release();
  sirius_execution* execution = nullptr;
  const auto status           = start_stream(&slot, &execution, &reader, nullptr);
  prepared.reset(slot);
  auto owned_execution = own<sirius_execution_destroy>(execution);
  CHECK(status == SIRIUS_INTERNAL_ERROR);
  CHECK(slot == nullptr);
  CHECK(execution == nullptr);
  CHECK(reader.release == nullptr);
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

  auto* slot                = prepared.release();
  sirius_execution* started = nullptr;
  ArrowArrayStream reader{};
  const auto status = start_stream(&slot, &started, &reader, nullptr);
  prepared.reset(slot);
  execution.reset(started);
  auto owned_reader = own<release_reader>(&reader);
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
  ArrowArray batch{};
  CHECK(reader.get_next(&reader, &batch) == ECANCELED);
  CHECK(batch.release == nullptr);
  if (batch.release) batch.release(&batch);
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
  std::atomic<bool> allocated_after_stop{false};
  auto allocate = [&](std::size_t size) {
    allocated_after_stop.store(saw_stop.load());
    return std::malloc(size);
  };
  auto* slot                = prepared.release();
  sirius_execution* started = nullptr;
  ArrowArrayStream reader{};
  const auto status = start_stream(&slot, &started, &reader, nullptr, observe, allocate);
  prepared.reset(slot);
  auto execution    = own<sirius_execution_destroy>(started);
  auto owned_reader = own<release_reader>(&reader);
  REQUIRE(status == SIRIUS_SUCCESS);
  REQUIRE(running.wait_for(10s) == std::future_status::ready);
  CHECK(context->engine->admission_counts().active_queries == 1);
  execution.reset();
  CHECK(saw_stop.load());
  CHECK_FALSE(allocated_after_stop.load());
  CHECK(context->engine->admission_counts().active_queries == 0);
  ArrowArray batch{};
  CHECK(reader.get_next(&reader, &batch) == ECANCELED);
  CHECK(batch.release == nullptr);
  if (batch.release) batch.release(&batch);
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

  auto* slot                = prepared.release();
  sirius_execution* started = nullptr;
  ArrowArrayStream reader{};
  const auto status = start_stream(&slot, &started, &reader, nullptr, observe);
  prepared.reset(slot);
  auto execution    = own<sirius_execution_destroy>(started);
  auto owned_reader = own<release_reader>(&reader);
  REQUIRE(status == SIRIUS_SUCCESS);
  started                         = execution.release();
  sirius_execution_report* report = nullptr;
  const auto outcome              = sirius_execution_wait(&started, &report, nullptr);
  auto owned_report               = own<sirius_execution_report_destroy>(report);
  execution.reset(started);
  REQUIRE(outcome == SIRIUS_SUCCESS);
  CHECK(sirius_execution_report_rows(report) == 2);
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
  auto* slot                = owned_prepared.release();
  sirius_execution* started = nullptr;
  ArrowArrayStream reader{};
  const auto status = start_stream(&slot, &started, &reader, nullptr);
  owned_prepared.reset(slot);
  auto execution    = own<sirius_execution_destroy>(started);
  auto owned_reader = own<release_reader>(&reader);
  REQUIRE(status == SIRIUS_SUCCESS);

  started                         = execution.release();
  sirius_execution_report* report = nullptr;
  const auto result               = sirius_execution_wait(&started, &report, &error);
  auto owned_report               = own<sirius_execution_report_destroy>(report);
  execution.reset(started);
  diagnostic.reset(error);
  CHECK(result == SIRIUS_SOURCE_MISMATCH);
  CHECK(report == nullptr);
  REQUIRE(diagnostic);
  CHECK(
    std::string_view(sirius_error_message(diagnostic.get())).find("invalid compact field type") !=
    std::string_view::npos);
}

TEST_CASE("public host output reports allocation failure to the reader and execution",
          "[public_context][isolated_context][start]")
{
  auto context           = make_c_context();
  auto prepared          = prepare_c_scan(*context);
  const auto fail_buffer = GENERATE(false, true);
  std::atomic<bool> allocator_called{false};
  auto observe = [fail_buffer](const auto&, ::cuda::stream_ref, std::stop_token) {
    if (!fail_buffer) throw std::bad_alloc{};
  };
  auto allocate = [&](std::size_t bytes) -> void* {
    allocator_called.store(true);
    return fail_buffer ? nullptr : std::malloc(bytes);
  };

  auto* slot                = prepared.release();
  sirius_execution* started = nullptr;
  ArrowArrayStream reader{};
  const auto status = start_stream(&slot, &started, &reader, nullptr, observe, allocate);
  prepared.reset(slot);
  auto execution    = own<sirius_execution_destroy>(started);
  auto owned_reader = own<release_reader>(&reader);
  REQUIRE(status == SIRIUS_SUCCESS);

  ArrowArray batch{};
  REQUIRE(reader.get_next(&reader, &batch) == ENOMEM);
  CHECK(batch.release == nullptr);
  const char* reader_error = reader.get_last_error(&reader);
  CHECK(allocator_called.load() == fail_buffer);

  started                  = execution.release();
  auto* report             = reinterpret_cast<sirius_execution_report*>(&started);
  sirius_error* wait_error = nullptr;
  const auto wait_status   = sirius_execution_wait(&started, &report, &wait_error);
  auto owned_report        = own<sirius_execution_report_destroy>(report);
  execution.reset(started);
  auto owned_wait_error = own<sirius_error_destroy>(wait_error);
  CHECK(wait_status == SIRIUS_ALLOCATION_FAILURE);
  CHECK(started == nullptr);
  CHECK(report == nullptr);
  REQUIRE(reader_error != nullptr);
  REQUIRE(wait_error != nullptr);
  CHECK(std::string_view(reader_error) == std::string_view(sirius_error_message(wait_error)));
}

TEST_CASE("public execution counts without materializing host results",
          "[public_context][isolated_context][start]")
{
  const bool release_early = GENERATE(false, true);
  CAPTURE(release_early);
  auto context = make_c_context();
  auto prepared =
    prepare_c_scan(*context,
                   false,
                   parquet_fixture,
                   release_early ? SIRIUS_OUTPUT_MATERIALIZED_HOST_ARROW : SIRIUS_OUTPUT_DISCARD);
  std::atomic<bool> allocator_called{false};
  auto allocate = [&](std::size_t) -> void* {
    allocator_called.store(true);
    return nullptr;
  };
  auto* slot                = prepared.release();
  sirius_execution* started = nullptr;
  ArrowArrayStream stream{};
  std::promise<void> entered;
  std::promise<void> resume;
  auto gate = resume.get_future().share();
  std::once_flag first;
  auto observe = [&](const auto&, ::cuda::stream_ref, std::stop_token) {
    std::call_once(first, [&] { entered.set_value(); });
    gate.wait();
  };
  const auto status = start_stream(&slot, &started, &stream, nullptr, observe, allocate);
  prepared.reset(slot);
  auto execution = own<sirius_execution_destroy>(started);
  REQUIRE(status == SIRIUS_SUCCESS);
  const auto ready      = entered.get_future().wait_for(std::chrono::seconds(10));
  const bool had_stream = stream.release != nullptr;
  if (had_stream) stream.release(&stream);
  resume.set_value();
  CHECK(had_stream == release_early);
  REQUIRE(ready == std::future_status::ready);
  CHECK(stream.release == nullptr);
  started                         = execution.release();
  sirius_execution_report* report = nullptr;
  const auto result               = sirius_execution_wait(&started, &report, nullptr);
  auto owned_report               = own<sirius_execution_report_destroy>(report);
  execution.reset(started);
  CHECK(result == SIRIUS_SUCCESS);
  CHECK(sirius_execution_report_rows(report) == 3);
  CHECK(sirius_execution_report_batches(report) > 0);
  CHECK_FALSE(allocator_called.load());
}

TEST_CASE("public reader preserves a source failure during cancellation",
          "[public_context][isolated_context][start]")
{
  using namespace std::chrono_literals;
  auto context  = make_c_context();
  auto prepared = prepare_c_scan(*context);
  std::promise<void> entered;
  auto in_sink = entered.get_future();
  std::once_flag first_batch;
  auto observe = [&](const auto&, ::cuda::stream_ref, std::stop_token stop) {
    std::call_once(first_batch, [&] {
      entered.set_value();
      std::mutex mutex;
      std::unique_lock lock(mutex);
      std::condition_variable_any changed;
      changed.wait_for(lock, stop, 10s, [] { return false; });
    });
  };

  auto* slot                = prepared.release();
  sirius_execution* started = nullptr;
  ArrowArrayStream reader{};
  const auto status = start_stream(&slot, &started, &reader, nullptr, observe);
  prepared.reset(slot);
  auto execution    = own<sirius_execution_destroy>(started);
  auto owned_reader = own<release_reader>(&reader);
  REQUIRE(status == SIRIUS_SUCCESS);
  REQUIRE(in_sink.wait_for(10s) == std::future_status::ready);
  // This is the fresh context's first admission. The parked sink holds cleanup
  // until destroying the execution requests stop.
  auto completion = context->engine->window_completion(sirius::make_query_id(1));
  REQUIRE(completion);
  using namespace sirius::transparent;
  completion->report_error(std::make_exception_ptr(
    classified_execution_error(late_failure_cause::physical_input, "test source mismatch")));
  execution.reset();

  ArrowArray batch{};
  REQUIRE(reader.get_next(&reader, &batch) == EIO);
  REQUIRE(reader.get_last_error(&reader) != nullptr);
  CHECK(reader.get_next(&reader, &batch) == EIO);
  CHECK(batch.release == nullptr);
  if (batch.release) batch.release(&batch);
}

TEST_CASE("public host reader drains multiple batches and discards them after failure",
          "[public_context][isolated_context][start]")
{
  const auto fail_second = GENERATE(false, true);
  int devices            = 0;
  REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
  const int gpu_count = fail_second ? 1 : std::min(2, devices);
  sirius::test::scoped_temp_directory temporary;
  const auto path     = std::filesystem::path(temporary.directory) / "multi.parquet";
  const auto settings = std::filesystem::path(temporary.directory) / "scan.yaml";
  {
    duckdb::DuckDB db(nullptr);
    db.LoadStaticExtension<duckdb::CoreFunctionsExtension>();
    db.LoadStaticExtension<duckdb::ParquetExtension>();
    duckdb::Connection connection(db);
    sirius::test::query(connection,
                        "COPY (SELECT i AS count FROM range(8192) r(i)) TO '" + path.native() +
                          "' (FORMAT PARQUET, COMPRESSION UNCOMPRESSED, ROW_GROUP_SIZE 2048)");
    std::ofstream file(settings);
    file << "sirius:\n"
            "  topology: {num_gpus: "
         << gpu_count
         << "}\n"
            "  executor: {pipeline: {num_threads: 1}}\n"
            "  operator_params: {scan_task_batch_size: 1024}\n";
    file.close();
    REQUIRE(file.good());
  }

  auto context  = make_c_context(settings.native());
  auto prepared = prepare_c_scan(*context, false, path);
  std::atomic<int> allocations{0};
  auto allocate = [&](std::size_t bytes) -> void* {
    const auto number = allocations.fetch_add(1);
    return fail_second && number > 0 ? nullptr : std::malloc(bytes);
  };

  auto* slot                         = prepared.release();
  sirius_execution* started          = nullptr;
  sirius_batch_reader* native_reader = nullptr;
  const auto status =
    sirius::c_api::start_observing_batches(&slot, &started, &native_reader, nullptr, {}, allocate);
  prepared.reset(slot);
  auto execution    = own<sirius_execution_destroy>(started);
  auto owned_native = own<sirius_batch_reader_destroy>(native_reader);
  REQUIRE(status == SIRIUS_SUCCESS);

  ArrowArray batch{};
  if (fail_second) {
    CHECK(sirius_batch_reader_next(native_reader, &batch, nullptr) == SIRIUS_ALLOCATION_FAILURE);
    CHECK(batch.release == nullptr);
    if (batch.release) batch.release(&batch);
    CHECK(allocations.load() > 1);
    return;
  }

  std::vector<int64_t> values;
  size_t batches    = 0;
  auto append_batch = [&] {
    std::unique_ptr<ArrowArray, void (*)(ArrowArray*)> owned_batch(&batch, batch.release);
    REQUIRE(batch.n_children == 1);
    const auto& field = *batch.children[0];
    const auto* data  = static_cast<const int64_t*>(field.buffers[1]) + field.offset;
    values.insert(values.end(), data, data + field.length);
    ++batches;
  };

  REQUIRE(sirius_batch_reader_next(native_reader, &batch, nullptr) == SIRIUS_SUCCESS);
  REQUIRE(batch.release);
  append_batch();
  REQUIRE(sirius_batch_reader_into_arrow_stream(&native_reader, nullptr, nullptr) ==
          SIRIUS_INVALID_ARGUMENT);
  REQUIRE(native_reader == owned_native.get());
  ArrowArrayStream reader{};
  native_reader        = owned_native.release();
  const auto converted = sirius_batch_reader_into_arrow_stream(&native_reader, &reader, nullptr);
  owned_native.reset(native_reader);
  auto owned_reader = own<release_reader>(&reader);
  REQUIRE(converted == SIRIUS_SUCCESS);
  CHECK(native_reader == nullptr);
  while (true) {
    REQUIRE(reader.get_next(&reader, &batch) == 0);
    if (!batch.release) break;
    append_batch();
  }
  CHECK(batches > 1);
  CHECK(reader.get_next(&reader, &batch) == 0);
  CHECK(batch.release == nullptr);
  std::ranges::sort(values);
  REQUIRE(values.size() == 8192);
  for (size_t i = 0; i < values.size(); ++i)
    CHECK(values[i] == static_cast<int64_t>(i));

  started                         = execution.release();
  sirius_execution_report* report = nullptr;
  const auto outcome              = sirius_execution_wait(&started, &report, nullptr);
  auto owned_report               = own<sirius_execution_report_destroy>(report);
  execution.reset(started);
  REQUIRE(outcome == SIRIUS_SUCCESS);
  CHECK(sirius_execution_report_rows(report) == values.size());
  CHECK(sirius_execution_report_batches(report) == batches);
}

TEST_CASE("the C99 SDK can read an Arrow batch", "[public_context][isolated_context][start]")
{
  auto context                = make_c_context();
  auto prepared               = prepare_c_scan(*context);
  auto* slot                  = prepared.release();
  sirius_execution* started   = nullptr;
  sirius_batch_reader* reader = nullptr;
  const auto status           = sirius_prepared_plan_start(&slot, &started, &reader, nullptr);
  prepared.reset(slot);
  auto execution    = own<sirius_execution_destroy>(started);
  auto owned_reader = own<sirius_batch_reader_destroy>(reader);
  REQUIRE(status == SIRIUS_SUCCESS);
  reader = owned_reader.release();
  CHECK(sirius_test_read_arrow_batch(&reader));
  owned_reader.reset(reader);
  CHECK(reader == nullptr);
}

TEST_CASE("closing the public stream discards an in-flight host allocation failure",
          "[public_context][isolated_context][start]")
{
  using namespace std::chrono_literals;
  auto context  = make_c_context();
  auto prepared = prepare_c_scan(*context);
  std::promise<void> entered;
  std::promise<void> close_completed;
  auto allocation_started = entered.get_future();
  auto stream_closed      = close_completed.get_future();
  auto allocate           = [&](std::size_t) -> void* {
    entered.set_value();
    if (stream_closed.wait_for(10s) != std::future_status::ready) {
      throw std::runtime_error("timed out waiting for stream release");
    }
    return nullptr;
  };

  auto* slot                = prepared.release();
  sirius_execution* started = nullptr;
  ArrowArrayStream stream{};
  const auto status = start_stream(&slot, &started, &stream, nullptr, {}, allocate);
  prepared.reset(slot);
  auto execution    = own<sirius_execution_destroy>(started);
  auto owned_stream = own<release_reader>(&stream);
  REQUIRE(status == SIRIUS_SUCCESS);
  REQUIRE(allocation_started.wait_for(10s) == std::future_status::ready);
  owned_stream.reset();
  close_completed.set_value();

  started                         = execution.release();
  sirius_execution_report* report = nullptr;
  const auto outcome              = sirius_execution_wait(&started, &report, nullptr);
  auto owned_report               = own<sirius_execution_report_destroy>(report);
  execution.reset(started);
  REQUIRE(outcome == SIRIUS_SUCCESS);
  CHECK(sirius_execution_report_rows(report) == 3);
  CHECK(sirius_execution_report_batches(report) > 0);
}

TEST_CASE("a public stream preserves cancellation when diagnostic allocation fails",
          "[.][public_execution_allocation_fault][isolated_context]")
{
  using fault = sirius::test::scoped_host_allocation_fault;
  if (!fault::available()) SKIP("requires the host allocation fault helper");
  using namespace std::chrono_literals;
  const auto fail_on_report = GENERATE(false, true);
  auto context              = make_c_context();
  auto prepared             = prepare_c_scan(*context);
  auto interrupt            = std::make_exception_ptr(duckdb::InterruptException());
  std::promise<void> entered;
  auto in_sink = entered.get_future();
  std::once_flag first_batch;
  auto observe = [&](const auto&, ::cuda::stream_ref, std::stop_token stop) {
    std::call_once(first_batch, [&] {
      entered.set_value();
      std::mutex mutex;
      std::unique_lock lock(mutex);
      std::condition_variable_any changed;
      changed.wait_for(lock, stop, 10s, [] { return false; });
    });
  };

  auto* slot                = prepared.release();
  sirius_execution* started = nullptr;
  ArrowArrayStream stream{};
  const auto status = start_stream(&slot, &started, &stream, nullptr, observe);
  prepared.reset(slot);
  auto execution    = own<sirius_execution_destroy>(started);
  auto owned_stream = own<release_reader>(&stream);
  REQUIRE(status == SIRIUS_SUCCESS);
  REQUIRE(in_sink.wait_for(10s) == std::future_status::ready);
  auto completion = context->engine->window_completion(sirius::make_query_id(1));
  REQUIRE(completion);

  if (fail_on_report) {
    fault inject(fault::every_allocation_scope, 1);
    completion->report_error(interrupt);
    static_cast<void>(inject.stop());
    REQUIRE(inject.fired());
  } else {
    completion->report_error(interrupt);
    // ActiveQuery::finish takes this same snapshot of the terminal failure.
    fault inject(fault::every_allocation_scope, 1);
    const auto snapshot = completion->failure();
    static_cast<void>(inject.stop());
    REQUIRE(inject.fired());
    CHECK(snapshot.cause == sirius::transparent::late_failure_cause::cancelled);
    CHECK(snapshot.detail.empty());
  }
  execution.reset();
  ArrowArray batch{};
  for (int attempt = 0; attempt < 2; ++attempt) {
    CHECK(stream.get_next(&stream, &batch) == ECANCELED);
    CHECK(batch.release == nullptr);
    if (batch.release) batch.release(&batch);
  }
}

TEST_CASE("host Arrow export preserves sliced column values and validity",
          "[public_context][isolated_context][start]")
{
  const auto stream = cudf::get_default_stream();
  const std::array<int64_t, 6> values{10, 20, 30, 40, 50, 60};
  auto column = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT64}, values.size(), cudf::mask_state::ALL_VALID, stream);
  const cudf::bitmask_type mask = 0b101101;
  auto view                     = column->mutable_view();
  REQUIRE(
    cudaMemcpyAsync(
      view.data<int64_t>(), values.data(), sizeof(values), cudaMemcpyHostToDevice, stream.get()) ==
    cudaSuccess);
  REQUIRE(
    cudaMemcpyAsync(view.null_mask(), &mask, sizeof(mask), cudaMemcpyHostToDevice, stream.get()) ==
    cudaSuccess);
  column->set_null_count(2);

  auto slice = cudf::slice(column->view(), {1, 5}, stream).front();
  REQUIRE(slice.offset() == 1);
  auto batch = sirius::output::export_host_arrow(cudf::table_view{{slice}}, stream, {});
  REQUIRE(batch->n_children == 1);
  const auto& result = *batch->children[0];
  CHECK(result.offset == 0);
  CHECK(result.length == 4);
  CHECK(result.null_count == 2);
  REQUIRE(result.buffers[0]);
  CHECK((static_cast<const uint8_t*>(result.buffers[0])[0] & 0b1111) == 0b0110);
  const auto* data = static_cast<const int64_t*>(result.buffers[1]);
  CHECK(data[1] == 30);
  CHECK(data[2] == 40);
}

TEST_CASE("Public preparation and Arrow execution support numeric casts and Float32 fields",
          "[public_context][isolated_context][start][public_numeric_casts]")
{
  sirius::test::scoped_temp_directory temporary;
  const auto path = std::filesystem::path(temporary.directory) / "numeric.parquet";
  {
    duckdb::DuckDB db(nullptr);
    db.LoadStaticExtension<duckdb::CoreFunctionsExtension>();
    db.LoadStaticExtension<duckdb::ParquetExtension>();
    duckdb::Connection connection(db);
    sirius::test::query(
      connection,
      "COPY (SELECT i::INTEGER AS i, i::BIGINT AS l, v::FLOAT AS f, v::DOUBLE AS d, "
      "(v <> 0)::BOOLEAN AS b FROM (VALUES (0, 0.0), (1, -2.5), (2, 3.5), (3, NULL)) t(i,v)) TO '" +
        path.native() + "' (FORMAT PARQUET)");
  }
  auto context                = make_c_context();
  const sirius_field fields[] = {{"i", 1, SIRIUS_TYPE_INT32, 1},
                                 {"l", 1, SIRIUS_TYPE_INT64, 1},
                                 {"f", 1, SIRIUS_TYPE_FLOAT32, 1},
                                 {"d", 1, SIRIUS_TYPE_FLOAT64, 1},
                                 {"b", 1, SIRIUS_TYPE_BOOLEAN, 1}};
  sirius_schema* raw_schema   = nullptr;
  REQUIRE(sirius_schema_create(fields, 5, &raw_schema, nullptr) == SIRIUS_SUCCESS);
  const auto schema          = own<sirius_schema_release>(raw_schema);
  sirius_plan_node* raw_node = nullptr;
  REQUIRE(sirius_plan_scan_parquet(
            path.c_str(), path.native().size(), schema.get(), &raw_node, nullptr) ==
          SIRIUS_SUCCESS);
  auto node              = own<sirius_plan_node_release>(raw_node);
  sirius_expression* raw = nullptr;
  REQUIRE(sirius_expression_column(node.get(), 2, &raw, nullptr) == SIRIUS_SUCCESS);
  auto expression = own<sirius_expression_release>(raw);
  // Nonzero Float32 -> rounded Int32 -> Int64 -> Float64 -> Float32 -> Boolean,
  // then exercise Boolean -> numeric as part of the same publicly prepared expression.
  for (auto target : {SIRIUS_TYPE_INT32,
                      SIRIUS_TYPE_INT64,
                      SIRIUS_TYPE_FLOAT64,
                      SIRIUS_TYPE_FLOAT32,
                      SIRIUS_TYPE_BOOLEAN,
                      SIRIUS_TYPE_FLOAT32,
                      SIRIUS_TYPE_BOOLEAN}) {
    REQUIRE(sirius_expression_cast(expression.get(), target, &raw, nullptr) == SIRIUS_SUCCESS);
    expression.reset(raw);
  }
  REQUIRE(sirius_plan_filter(node.get(), expression.get(), &raw_node, nullptr) == SIRIUS_SUCCESS);
  node.reset(raw_node);
  REQUIRE(sirius_expression_column(node.get(), 2, &raw, nullptr) == SIRIUS_SUCCESS);
  const auto value = own<sirius_expression_release>(raw);
  REQUIRE(sirius_expression_literal_float32(0.0f, &raw, nullptr) == SIRIUS_SUCCESS);
  const auto zero = own<sirius_expression_release>(raw);
  REQUIRE(sirius_expression_compare(
            value.get(), SIRIUS_COMPARISON_GREATER, zero.get(), &raw, nullptr) == SIRIUS_SUCCESS);
  const auto positive = own<sirius_expression_release>(raw);
  REQUIRE(sirius_plan_filter(node.get(), positive.get(), &raw_node, nullptr) == SIRIUS_SUCCESS);
  node.reset(raw_node);
  REQUIRE(sirius_plan_output(node.get(), "numeric", 7, &raw_node, nullptr) == SIRIUS_SUCCESS);
  node.reset(raw_node);
  sirius_plan* raw_plan = nullptr;
  REQUIRE(sirius_plan_from_root(node.get(), &raw_plan, nullptr) == SIRIUS_SUCCESS);
  const auto plan                    = own<sirius_plan_release>(raw_plan);
  auto bindings                      = make_local_bindings();
  sirius_prepared_plan* raw_prepared = nullptr;
  REQUIRE(sirius_context_prepare(
            context.get(), plan.get(), bindings.get(), &raw_prepared, nullptr) == SIRIUS_SUCCESS);
  auto prepared                   = own<sirius_prepared_plan_destroy>(raw_prepared);
  auto* slot                      = prepared.release();
  sirius_execution* raw_execution = nullptr;
  ArrowArrayStream stream{};
  const auto status = start_stream(&slot, &raw_execution, &stream, nullptr);
  prepared.reset(slot);
  auto execution    = own<sirius_execution_destroy>(raw_execution);
  const auto reader = own<release_reader>(&stream);
  REQUIRE(status == SIRIUS_SUCCESS);
  ArrowSchema arrow{};
  REQUIRE(stream.get_schema(&stream, &arrow) == 0);
  const auto arrow_owner = own<[](ArrowSchema* value) {
    if (value->release) value->release(value);
  }>(&arrow);
  REQUIRE(arrow.n_children == 5);
  const char* formats[] = {"i", "l", "f", "g", "b"};
  for (int i = 0; i < 5; ++i)
    CHECK(std::string_view(arrow.children[i]->format) == formats[i]);
  int64_t rows = 0;
  for (;;) {
    ArrowArray array{};
    REQUIRE(stream.get_next(&stream, &array) == 0);
    if (!array.release) break;
    const auto array_owner = own<[](ArrowArray* value) {
      if (value->release) value->release(value);
    }>(&array);
    for (int64_t row = 0; row < array.length; ++row) {
      const auto* column = array.children[2];
      CHECK(static_cast<const float*>(column->buffers[1])[column->offset + row] == 3.5f);
      ++rows;
    }
  }
  CHECK(rows == 1);
  auto* running                       = execution.release();
  sirius_execution_report* raw_report = nullptr;
  const auto outcome                  = sirius_execution_wait(&running, &raw_report, nullptr);
  // wait consumes the handle, including on error.
  const auto report = own<sirius_execution_report_destroy>(raw_report);
  REQUIRE(outcome == SIRIUS_SUCCESS);
  CHECK(sirius_execution_report_rows(report.get()) == 1);
}

TEMPLATE_TEST_CASE("host Arrow numeric export preserves sliced values and validity",
                   "[public_context][isolated_context][start][public_numeric_casts]",
                   int32_t,
                   float,
                   double)
{
  const auto stream = cudf::get_default_stream();
  const std::array<TestType, 6> values{10, 20, 30, 40, 50, 60};
  const auto type = [] {
    if constexpr (std::is_same_v<TestType, int32_t>)
      return cudf::type_id::INT32;
    else if constexpr (std::is_same_v<TestType, float>)
      return cudf::type_id::FLOAT32;
    else
      return cudf::type_id::FLOAT64;
  }();
  auto column = cudf::make_numeric_column(
    cudf::data_type{type}, values.size(), cudf::mask_state::ALL_VALID, stream);
  const cudf::bitmask_type mask = 0b101101;
  auto view                     = column->mutable_view();
  REQUIRE(cudaMemcpyAsync(view.template data<TestType>(),
                          values.data(),
                          sizeof(values),
                          cudaMemcpyHostToDevice,
                          stream.get()) == cudaSuccess);
  REQUIRE(
    cudaMemcpyAsync(view.null_mask(), &mask, sizeof(mask), cudaMemcpyHostToDevice, stream.get()) ==
    cudaSuccess);
  column->set_null_count(2);
  auto slice         = cudf::slice(column->view(), {1, 5}, stream).front();
  auto batch         = sirius::output::export_host_arrow(cudf::table_view{{slice}}, stream, {});
  const auto& result = *batch->children[0];
  CHECK(result.offset == 0);
  CHECK(result.length == 4);
  CHECK(result.null_count == 2);
  REQUIRE(result.buffers[0]);
  CHECK((static_cast<const uint8_t*>(result.buffers[0])[0] & 0b1111) == 0b0110);
  const auto* data = static_cast<const TestType*>(result.buffers[1]);
  CHECK(data[1] == TestType{30});
  CHECK(data[2] == TestType{40});
}

namespace {
template <class T, class F, class... Args>
sirius::c_api::plan::owner<T> make_public_handle(F function, Args... args)
{
  T* result = nullptr;
  REQUIRE(function(args..., &result, nullptr) == SIRIUS_SUCCESS);
  return sirius::c_api::plan::owner<T>(result);
}

auto public_nodes_scan(const std::filesystem::path& path)
{
  const sirius_field fields[] = {{"a", 1, SIRIUS_TYPE_STRING, 1},
                                 {"b", 1, SIRIUS_TYPE_FLOAT32, 1},
                                 {"c", 1, SIRIUS_TYPE_DATE32, 1},
                                 {"d", 1, SIRIUS_TYPE_INT64, 1}};
  auto schema = make_public_handle<sirius_schema>(sirius_schema_create, fields, std::size(fields));
  return make_public_handle<sirius_plan_node>(
    sirius_plan_scan_parquet, path.c_str(), path.native().size(), schema.get());
}

using public_rows = std::vector<std::vector<std::string>>;
public_rows execute_public_node(sirius_context& context,
                                const sirius_plan_node& node,
                                bool expect_error = false)
{
  auto terminal =
    make_public_handle<sirius_plan_node>(sirius_plan_output, &node, "result", std::size_t{6});
  auto plan     = make_public_handle<sirius_plan>(sirius_plan_from_root, terminal.get());
  auto bindings = make_local_bindings();
  sirius_prepare_options* raw_options = nullptr;
  REQUIRE(sirius_prepare_options_create(SIRIUS_SOURCE_CHECK_AT_PREPARE, &raw_options, nullptr) ==
          SIRIUS_SUCCESS);
  auto options                   = own<sirius_prepare_options_destroy>(raw_options);
  sirius_prepared_plan* prepared = nullptr;
  sirius_error* diagnostic       = nullptr;
  auto status                    = sirius_context_prepare_with(
    &context, plan.get(), bindings.get(), options.get(), &prepared, &diagnostic);
  auto error = own<sirius_error_destroy>(diagnostic);
  INFO((diagnostic ? sirius_error_message(diagnostic) : "No preparation diagnostic"));
  REQUIRE(status == SIRIUS_SUCCESS);
  // Start must use the immutable binding and retained plan after the caller drops its handles.
  plan.reset();
  terminal.reset();
  auto owned_prepared             = own<sirius_prepared_plan_destroy>(prepared);
  auto* slot                      = owned_prepared.release();
  sirius_execution* raw_execution = nullptr;
  ArrowArrayStream stream{};
  status = start_stream(&slot, &raw_execution, &stream, nullptr);
  owned_prepared.reset(slot);
  auto execution = own<sirius_execution_destroy>(raw_execution);
  auto reader    = own<release_reader>(&stream);
  REQUIRE(status == SIRIUS_SUCCESS);
  ArrowSchema schema{};
  REQUIRE(stream.get_schema(&stream, &schema) == 0);
  auto schema_owner = own<[](ArrowSchema* value) {
    if (value->release) value->release(value);
  }>(&schema);
  public_rows result;
  bool read_error = false;
  for (;;) {
    ArrowArray batch{};
    int code = stream.get_next(&stream, &batch);
    if (code) {
      read_error = true;
      break;
    }
    if (!batch.release) break;
    auto batch_owner = own<[](ArrowArray* value) {
      if (value->release) value->release(value);
    }>(&batch);
    for (int64_t row = 0; row < batch.length; ++row) {
      std::vector<std::string> values;
      for (int64_t col = 0; col < batch.n_children; ++col) {
        const auto& field    = *batch.children[col];
        const auto index     = field.offset + row;
        const auto* validity = static_cast<const uint8_t*>(field.buffers[0]);
        if (validity && !(validity[index / 8] & (1u << (index % 8)))) {
          values.emplace_back("NULL");
          continue;
        }
        const std::string_view format(schema.children[col]->format);
        if (format == "u") {
          const auto* offsets = static_cast<const int32_t*>(field.buffers[1]);
          const auto length   = offsets[index + 1] - offsets[index];
          values.push_back(
            length
              ? std::string(static_cast<const char*>(field.buffers[2]) + offsets[index], length)
              : "");
        } else if (format == "g")
          values.push_back(
            duckdb::Value::DOUBLE(static_cast<const double*>(field.buffers[1])[index]).ToString());
        else if (format == "f")
          values.push_back(
            duckdb::Value::FLOAT(static_cast<const float*>(field.buffers[1])[index]).ToString());
        else if (format == "l")
          values.push_back(
            duckdb::Value::BIGINT(static_cast<const int64_t*>(field.buffers[1])[index]).ToString());
        else if (format == "i")
          values.push_back(
            duckdb::Value::INTEGER(static_cast<const int32_t*>(field.buffers[1])[index])
              .ToString());
        else if (format == "tdD")
          values.push_back(duckdb::Value::DATE(
                             duckdb::date_t{static_cast<const int32_t*>(field.buffers[1])[index]})
                             .ToString());
        else
          FAIL("Unexpected public result format: " << format);
      }
      result.push_back(std::move(values));
    }
  }
  auto* running                       = execution.release();
  sirius_execution_report* raw_report = nullptr;
  status                              = sirius_execution_wait(&running, &raw_report, nullptr);
  auto report                         = own<sirius_execution_report_destroy>(raw_report);
  if (expect_error) {
    CHECK(status != SIRIUS_SUCCESS);
    CHECK(read_error);
  } else {
    CHECK_FALSE(read_error);
    REQUIRE(status == SIRIUS_SUCCESS);
    CHECK(sirius_execution_report_rows(report.get()) == result.size());
  }
  return result;
}

public_rows cpu_rows(duckdb::Connection& connection, const std::string& sql)
{
  auto result = connection.Query(sql);
  REQUIRE_FALSE(result->HasError());
  public_rows rows;
  for (const auto& row : *result) {
    std::vector<std::string> values;
    for (std::size_t col = 0; col < result->ColumnCount(); ++col)
      values.push_back(row.GetBaseValue(col).ToString());
    rows.push_back(std::move(values));
  }
  return rows;
}
}  // namespace

TEST_CASE("public preparation executes project aggregate sort and top-N across batches",
          "[public_context][isolated_context][start][prepared_nodes]")
{
  sirius::test::scoped_temp_directory temporary;
  auto path     = std::filesystem::path(temporary.directory) / "nodes.parquet";
  auto settings = std::filesystem::path(temporary.directory) / "nodes.yaml";
  duckdb::DuckDB db(nullptr);
  db.LoadStaticExtension<duckdb::CoreFunctionsExtension>();
  db.LoadStaticExtension<duckdb::ParquetExtension>();
  duckdb::Connection connection(db);
  sirius::test::query(
    connection,
    "CREATE TABLE input AS SELECT CASE WHEN i%11=0 THEN NULL ELSE 'g'||(i%5)::VARCHAR END AS a, "
    "CASE WHEN i%13=0 THEN NULL ELSE (i%17-8)::FLOAT END AS b, "
    "CASE WHEN i%19=0 THEN NULL ELSE DATE '2020-01-01'+(i%23)::INTEGER END AS c, "
    "CASE WHEN i%17=0 THEN NULL ELSE i%31 END AS d FROM range(8192) t(i)");
  sirius::test::query(
    connection, "COPY input TO '" + path.native() + "' (FORMAT PARQUET, ROW_GROUP_SIZE 2048)");
  {
    std::ofstream file(settings);
    file << "sirius:\n  topology: {num_gpus: 1}\n  operator_params: {scan_task_batch_size: 1024}\n";
    REQUIRE(file.good());
  }
  auto context    = make_c_context(settings.native());
  const auto scan = public_nodes_scan(path);
  std::array<sirius::c_api::plan::owner<sirius_expression>, 4> columns;
  std::array<sirius_named_expression, 4> projected;
  const char* names[] = {"a", "b", "c", "d"};
  for (std::size_t i = 0; i < columns.size(); ++i) {
    columns[i]   = make_public_handle<sirius_expression>(sirius_expression_column, scan.get(), i);
    projected[i] = {columns[i].get(), names[i], 1};
  }
  auto one = make_public_handle<sirius_expression>(sirius_expression_literal_int64, int64_t{1});
  auto increment          = make_public_handle<sirius_expression>(sirius_expression_binary,
                                                         columns[3].get(),
                                                         sirius_binary_operator{SIRIUS_BINARY_ADD},
                                                         one.get());
  projected[3].expression = increment.get();
  auto project            = make_public_handle<sirius_plan_node>(
    sirius_plan_project, scan.get(), projected.data(), projected.size());
  auto d =
    make_public_handle<sirius_expression>(sirius_expression_column, project.get(), std::size_t{3});
  auto predicate = make_public_handle<sirius_expression>(
    sirius_expression_compare, d.get(), sirius_comparison{SIRIUS_COMPARISON_GREATER}, one.get());
  auto filter =
    make_public_handle<sirius_plan_node>(sirius_plan_filter, project.get(), predicate.get());
  const std::size_t keys[]        = {0};
  const sirius_measure measures[] = {{SIRIUS_AGGREGATE_AVG, 1, "mean", 4},
                                     {SIRIUS_AGGREGATE_MIN, 2, "first_day", 9},
                                     {SIRIUS_AGGREGATE_SUM, 1, "total", 5},
                                     {SIRIUS_AGGREGATE_SUM, 3, "units", 5},
                                     {SIRIUS_AGGREGATE_COUNT, 1, "count", 5},
                                     {SIRIUS_AGGREGATE_MAX, 2, "last_day", 8},
                                     {SIRIUS_AGGREGATE_COUNT_STAR, 0, "rows", 4}};
  auto aggregate =
    make_public_handle<sirius_plan_node>(sirius_plan_aggregate,
                                         filter.get(),
                                         sirius_aggregate_phase{SIRIUS_AGGREGATE_SINGLE},
                                         keys,
                                         std::size(keys),
                                         measures,
                                         std::size(measures));
  const sirius_sort_key order[] = {{0, SIRIUS_SORT_DESCENDING, SIRIUS_NULLS_FIRST}};
  auto sorted                   = make_public_handle<sirius_plan_node>(
    sirius_plan_sort, aggregate.get(), order, std::size(order));
  auto top = make_public_handle<sirius_plan_node>(
    sirius_plan_top_n, aggregate.get(), uint64_t{3}, order, std::size(order));
  const std::string sql =
    "SELECT a, AVG(b), MIN(c), SUM(b), SUM(d+1), COUNT(b), MAX(c), COUNT(*) "
    "FROM input WHERE d+1>1 GROUP BY a ORDER BY a DESC NULLS FIRST";
  for (auto strategy : {sirius::expression_evaluator_strategy::AST_JIT,
                        sirius::expression_evaluator_strategy::AST_INTERPRET,
                        sirius::expression_evaluator_strategy::NVRTC_JIT,
                        sirius::expression_evaluator_strategy::MATERIALIZE}) {
    context->engine->get_config().get_operator_params().expression_strategy = strategy;
    CHECK(execute_public_node(*context, *sorted) == cpu_rows(connection, sql));
    CHECK(execute_public_node(*context, *top) == cpu_rows(connection, sql + " LIMIT 3"));
  }
  // Early checks must traverse every added node to a source not already opened by execution.
  auto missing = public_nodes_scan(std::filesystem::path(temporary.directory) / "missing.parquet");
  auto missing_key =
    make_public_handle<sirius_expression>(sirius_expression_column, missing.get(), std::size_t{0});
  const sirius_named_expression missing_columns[] = {{missing_key.get(), "a", 1}};
  auto missing_project                            = make_public_handle<sirius_plan_node>(
    sirius_plan_project, missing.get(), missing_columns, std::size(missing_columns));
  const sirius_measure missing_count[] = {{SIRIUS_AGGREGATE_COUNT_STAR, 0, "rows", 4}};
  auto missing_aggregate =
    make_public_handle<sirius_plan_node>(sirius_plan_aggregate,
                                         missing_project.get(),
                                         sirius_aggregate_phase{SIRIUS_AGGREGATE_SINGLE},
                                         keys,
                                         std::size(keys),
                                         missing_count,
                                         std::size(missing_count));
  auto missing_sort = make_public_handle<sirius_plan_node>(
    sirius_plan_sort, missing_aggregate.get(), order, std::size(order));
  auto missing_top = make_public_handle<sirius_plan_node>(
    sirius_plan_top_n, missing_sort.get(), uint64_t{1}, order, std::size(order));
  auto terminal = make_public_handle<sirius_plan_node>(
    sirius_plan_output, missing_top.get(), "result", std::size_t{6});
  auto plan     = make_public_handle<sirius_plan>(sirius_plan_from_root, terminal.get());
  auto bindings = make_local_bindings();
  sirius_prepare_options* raw_options = nullptr;
  REQUIRE(sirius_prepare_options_create(SIRIUS_SOURCE_CHECK_AT_PREPARE, &raw_options, nullptr) ==
          SIRIUS_SUCCESS);
  auto options                   = own<sirius_prepare_options_destroy>(raw_options);
  sirius_prepared_plan* prepared = nullptr;
  CHECK(sirius_context_prepare_with(
          context.get(), plan.get(), bindings.get(), options.get(), &prepared, nullptr) ==
        SIRIUS_SOURCE_MISMATCH);
  CHECK(prepared == nullptr);
}

TEST_CASE("public SINGLE aggregates handle empty groups and reject an overflowing Int64 sum",
          "[public_context][isolated_context][start][prepared_nodes]")
{
  sirius::test::scoped_temp_directory temporary;
  auto path = std::filesystem::path(temporary.directory) / "empty.parquet";
  duckdb::DuckDB db(nullptr);
  db.LoadStaticExtension<duckdb::CoreFunctionsExtension>();
  db.LoadStaticExtension<duckdb::ParquetExtension>();
  duckdb::Connection connection(db);
  sirius::test::query(
    connection,
    "COPY (SELECT CASE WHEN i=3 THEN 'y' ELSE 'x' END a, "
    "(CASE i WHEN 0 THEN 16777216 WHEN 1 THEN 1 WHEN 2 THEN -16777216 ELSE NULL END)::FLOAT b, "
    "DATE '2020-01-01' c, 9223372036854775807::BIGINT d FROM range(4) t(i)) TO '" +
      path.native() + "' (FORMAT PARQUET)");
  auto context = make_c_context();
  auto scan    = public_nodes_scan(path);
  auto no = make_public_handle<sirius_expression>(sirius_expression_literal_boolean, uint32_t{0});
  auto empty = make_public_handle<sirius_plan_node>(sirius_plan_filter, scan.get(), no.get());
  const sirius_measure measures[] = {{SIRIUS_AGGREGATE_COUNT_STAR, 0, "rows", 4},
                                     {SIRIUS_AGGREGATE_COUNT, 1, "count", 5},
                                     {SIRIUS_AGGREGATE_AVG, 1, "mean", 4},
                                     {SIRIUS_AGGREGATE_SUM, 3, "sum", 3},
                                     {SIRIUS_AGGREGATE_MIN, 2, "day", 3}};
  auto global =
    make_public_handle<sirius_plan_node>(sirius_plan_aggregate,
                                         empty.get(),
                                         sirius_aggregate_phase{SIRIUS_AGGREGATE_SINGLE},
                                         static_cast<const std::size_t*>(nullptr),
                                         std::size_t{0},
                                         measures,
                                         std::size(measures));
  const std::size_t keys[] = {0};
  auto grouped =
    make_public_handle<sirius_plan_node>(sirius_plan_aggregate,
                                         empty.get(),
                                         sirius_aggregate_phase{SIRIUS_AGGREGATE_SINGLE},
                                         keys,
                                         std::size(keys),
                                         measures,
                                         std::size(measures));
  const sirius_measure sum[] = {{SIRIUS_AGGREGATE_SUM, 3, "sum", 3}};
  auto overflowing =
    make_public_handle<sirius_plan_node>(sirius_plan_aggregate,
                                         scan.get(),
                                         sirius_aggregate_phase{SIRIUS_AGGREGATE_SINGLE},
                                         static_cast<const std::size_t*>(nullptr),
                                         std::size_t{0},
                                         sum,
                                         std::size(sum));
  const sirius_measure precision[] = {{SIRIUS_AGGREGATE_SUM, 1, "sum", 3},
                                      {SIRIUS_AGGREGATE_AVG, 1, "mean", 4},
                                      {SIRIUS_AGGREGATE_COUNT, 1, "count", 5}};
  auto precise =
    make_public_handle<sirius_plan_node>(sirius_plan_aggregate,
                                         scan.get(),
                                         sirius_aggregate_phase{SIRIUS_AGGREGATE_SINGLE},
                                         keys,
                                         std::size(keys),
                                         precision,
                                         std::size(precision));
  const sirius_sort_key order[] = {{0, SIRIUS_SORT_ASCENDING, SIRIUS_NULLS_LAST}};
  auto precise_sorted =
    make_public_handle<sirius_plan_node>(sirius_plan_sort, precise.get(), order, std::size(order));
  const auto precise_expected = cpu_rows(connection,
                                         "SELECT a, SUM(b), AVG(b), COUNT(b) FROM read_parquet('" +
                                           path.native() + "') GROUP BY a ORDER BY a");
  const public_rows expected{{"0", "0", "NULL", "NULL", "NULL"}};
  for (auto strategy : {sirius::expression_evaluator_strategy::AST_JIT,
                        sirius::expression_evaluator_strategy::AST_INTERPRET,
                        sirius::expression_evaluator_strategy::NVRTC_JIT,
                        sirius::expression_evaluator_strategy::MATERIALIZE}) {
    context->engine->get_config().get_operator_params().expression_strategy = strategy;
    CHECK(execute_public_node(*context, *precise_sorted) == precise_expected);
    CHECK(execute_public_node(*context, *global) == expected);
    CHECK(execute_public_node(*context, *grouped).empty());
    execute_public_node(*context, *overflowing, true);
  }
}

TEST_CASE("host Arrow output rebases sliced String offsets and exports Date32 days",
          "[public_context][start][prepared_nodes]")
{
  auto stream = cudf::get_default_stream();
  const std::array<int32_t, 6> offsets{0, 6, 6, 6, 10, 16};
  auto device_offsets = cudf::make_numeric_column(
    cudf::data_type{cudf::type_id::INT32}, 6, cudf::mask_state::UNALLOCATED, stream);
  REQUIRE(cudaMemcpyAsync(device_offsets->mutable_view().data<int32_t>(),
                          offsets.data(),
                          sizeof(offsets),
                          cudaMemcpyHostToDevice,
                          stream.get()) == cudaSuccess);
  auto mask                     = cudf::create_null_mask(5, cudf::mask_state::ALL_VALID, stream);
  const cudf::bitmask_type bits = 0b11011;
  REQUIRE(cudaMemcpyAsync(mask.data(), &bits, sizeof(bits), cudaMemcpyHostToDevice, stream.get()) ==
          cudaSuccess);
  auto strings      = cudf::make_strings_column(5,
                                           std::move(device_offsets),
                                           rmm::device_buffer("prefixtailsuffix", 16, stream),
                                           1,
                                           std::move(mask));
  auto slice        = cudf::slice(strings->view(), {1, 4}, stream).front();
  auto batch        = sirius::output::export_host_arrow(cudf::table_view{{slice}}, stream, {});
  const auto& field = *batch->children[0];
  REQUIRE(field.n_buffers == 3);
  CHECK(field.offset == 0);
  CHECK(field.null_count == 1);
  auto* out = static_cast<const int32_t*>(field.buffers[1]);
  CHECK(std::vector<int32_t>(out, out + 4) == std::vector<int32_t>{0, 0, 0, 4});
  CHECK(std::string(static_cast<const char*>(field.buffers[2]), 4) == "tail");
  CHECK((static_cast<const uint8_t*>(field.buffers[0])[0] & 7) == 5);
  CHECK_THROWS_AS(
    sirius::output::export_host_arrow(
      cudf::table_view{{slice}}, stream, [](std::size_t) -> void* { return nullptr; }),
    std::bad_alloc);
  auto empty = cudf::make_empty_column(cudf::data_type{cudf::type_id::STRING});
  auto empty_batch =
    sirius::output::export_host_arrow(cudf::table_view{{empty->view()}}, stream, {});
  CHECK(empty_batch->children[0]->length == 0);
  CHECK(static_cast<const int32_t*>(empty_batch->children[0]->buffers[1])[0] == 0);
  const std::array<int32_t, 4> days{-10, 0, 123, 456};
  auto dates = cudf::make_timestamp_column(
    cudf::data_type{cudf::type_id::TIMESTAMP_DAYS}, 4, cudf::mask_state::UNALLOCATED, stream);
  REQUIRE(cudaMemcpyAsync(dates->mutable_view().data<cudf::timestamp_D>(),
                          days.data(),
                          sizeof(days),
                          cudaMemcpyHostToDevice,
                          stream.get()) == cudaSuccess);
  auto date_slice = cudf::slice(dates->view(), {1, 3}, stream).front();
  auto date_batch = sirius::output::export_host_arrow(cudf::table_view{{date_slice}}, stream, {});
  auto* exported  = static_cast<const int32_t*>(date_batch->children[0]->buffers[1]);
  CHECK(exported[0] == 0);
  CHECK(exported[1] == 123);
}
