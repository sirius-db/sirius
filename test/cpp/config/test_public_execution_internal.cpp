// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/context_internal.hpp"
#include "c_api/execution_internal.hpp"
#include "c_api/plan_internal.hpp"
#include "c_api/prepare_internal.hpp"
#include "catch.hpp"
#include "data/data_batch_utils.hpp"
#include "exec/streaming_fragment.hpp"
#include "from_substrait.hpp"
#include "pipeline/completion_handler.hpp"
#include "sirius_context.hpp"
#include "utils/host_allocation_fault.hpp"
#include "utils/scoped_temp_directory.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/copying.hpp>

#include <cuda_runtime_api.h>

#include <core_functions_extension.hpp>
#include <duckdb/common/arrow/arrow.hpp>
#include <duckdb/execution/column_binding_resolver.hpp>
#include <duckdb/main/relation.hpp>
#include <duckdb/optimizer/optimizer.hpp>
#include <duckdb/parser/statement/relation_statement.hpp>
#include <duckdb/planner/planner.hpp>
#include <parquet_extension.hpp>
#include <sirius-c/arrow.h>
#include <sirius-c/context/config_builder.h>
#include <substrait/plan.pb.h>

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
#include <utility>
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

auto make_c_scan_plan(std::string_view path, bool filter_rows = false, bool include_payload = false)
{
  const sirius_field fields[] = {{"count", 5, SIRIUS_TYPE_INT64, SIRIUS_FIELD_NULLABLE},
                                 {"payload", 7, SIRIUS_TYPE_INT64, SIRIUS_FIELD_NULLABLE}};
  sirius_schema* schema       = nullptr;
  REQUIRE(sirius_schema_create(fields, include_payload ? 2 : 1, &schema, nullptr) ==
          SIRIUS_SUCCESS);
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
                    sirius_output_delivery delivery   = SIRIUS_OUTPUT_MATERIALIZED_HOST_ARROW,
                    bool include_payload              = false)
{
  auto plan                       = make_c_scan_plan(path.native(), filter_rows, include_payload);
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

TEST_CASE("Native and both Fragment entry points agree on a local Parquet scan and filter",
          "[public_context][isolated_context][shared_execution_driver]")
{
  using row = std::pair<int64_t, std::optional<int64_t>>;
  const std::vector<row> expected{{2, std::nullopt}, {2, 5}, {2, 5}, {3, 6}};
  sirius::test::scoped_temp_directory temporary;
  auto path     = std::filesystem::path(temporary.directory) / "input.parquet";
  auto context  = make_c_context();
  auto& runtime = *context->engine;
  REQUIRE(runtime.get_config().max_concurrent_queries() == 1);
  duckdb::DuckDB db(nullptr);
  db.LoadStaticExtension<duckdb::CoreFunctionsExtension>();
  db.LoadStaticExtension<duckdb::ParquetExtension>();
  duckdb::Connection con(db);
  sirius::test::query(con,
                      "COPY (SELECT * FROM (VALUES (1::BIGINT,9::BIGINT), (2,NULL), "
                      "(2,5), (2,5), (NULL,7), (3,6)) t(count,payload)) TO '" +
                        path.native() + "' (FORMAT PARQUET)");

  auto prepared               = prepare_c_scan(*context,
                                 true,
                                 path,
                                 SIRIUS_OUTPUT_MATERIALIZED_HOST_ARROW,
                                 /*include_payload=*/true);
  auto* slot                  = prepared.release();
  sirius_execution* started   = nullptr;
  sirius_batch_reader* reader = nullptr;
  auto status                 = sirius_prepared_plan_start(&slot, &started, &reader, nullptr);
  prepared.reset(slot);
  auto execution    = own<sirius_execution_destroy>(started);
  auto owned_reader = own<sirius_batch_reader_destroy>(reader);
  REQUIRE(status == SIRIUS_SUCCESS);
  started                         = execution.release();
  sirius_execution_report* report = nullptr;
  status                          = sirius_execution_wait(&started, &report, nullptr);
  execution.reset(started);
  auto owned_report = own<sirius_execution_report_destroy>(report);
  REQUIRE(status == SIRIUS_SUCCESS);
  CHECK(sirius_execution_report_rows(report) == expected.size());
  std::vector<row> native;
  while (true) {
    ArrowArray batch{};
    REQUIRE(sirius_batch_reader_next(reader, &batch, nullptr) == SIRIUS_SUCCESS);
    if (!batch.release) break;
    std::unique_ptr<ArrowArray, void (*)(ArrowArray*)> guard(&batch, batch.release);
    REQUIRE(batch.n_children == 2);
    auto value = [&](int column, int64_t i) -> std::optional<int64_t> {
      const auto& field = *batch.children[column];
      i += field.offset + batch.offset;
      auto* valid = static_cast<const uint8_t*>(field.buffers[0]);
      if (valid && !(valid[i / 8] & (1u << (i % 8)))) return std::nullopt;
      return static_cast<const int64_t*>(field.buffers[1])[i];
    };
    for (int64_t i = 0; i < batch.length; ++i) {
      native.emplace_back(value(0, i).value(), value(1, i));
    }
  }
  std::ranges::sort(native);
  REQUIRE(native == expected);

  // Bind a Substrait Filter(1 < count) over exactly the same file and single-slot runtime.
  auto& client = *con.context;
  client.registered_state->Insert("sirius_state",
                                  duckdb::shared_ptr<duckdb::SiriusContext>(context->engine));
  client.registered_state->Insert("sirius_connection_state",
                                  duckdb::make_shared_ptr<duckdb::SiriusConnectionState>());
  client.registered_state->Insert(sirius::exec::stream_bind_catalog::kStateKey,
                                  duckdb::make_shared_ptr<sirius::exec::stream_bind_catalog>());
  substrait::Plan plan;
  auto* lt = plan.add_extensions()->mutable_extension_function();
  lt->set_function_anchor(1);
  lt->set_name("lt");
  auto* root = plan.add_relations()->mutable_root();
  root->add_names("count");
  root->add_names("payload");
  auto* filter = root->mutable_input()->mutable_filter();
  auto* file   = filter->mutable_input()->mutable_read()->mutable_local_files()->add_items();
  file->set_uri_file(path.native());
  file->mutable_parquet();
  auto* condition = filter->mutable_condition()->mutable_scalar_function();
  condition->set_function_reference(1);
  condition->add_arguments()->mutable_value()->mutable_literal()->set_i64(1);
  auto* column = condition->add_arguments()->mutable_value()->mutable_selection();
  column->mutable_root_reference();
  column->mutable_direct_reference()->mutable_struct_field()->set_field(0);

  for (bool async : {false, true}) {
    CAPTURE(async);
    sirius::exec::fragment_spec spec;
    spec.plan_source = [&](duckdb::ClientContext& ctx) {
      duckdb::SubstraitToDuckDB transformer(con.context, plan.SerializeAsString());
      auto relation = transformer.TransformPlan();
      duckdb::Planner planner(ctx);
      planner.CreatePlan(duckdb::make_uniq<duckdb::RelationStatement>(relation));
      duckdb::Optimizer optimizer(*planner.binder, ctx);
      auto logical = optimizer.Optimize(std::move(planner.plan));
      logical->ResolveOperatorTypes();
      duckdb::ColumnBindingResolver verifier(true);
      verifier.VisitOperator(*logical);
      return sirius::exec::bound_plan{std::move(logical), nullptr};
    };
    sirius::exec::streaming_fragment fragment(client, std::move(spec));
    // Relation binding takes the client lock itself. Match the embedder's transaction boundary.
    con.BeginTransaction();
    fragment.build();
    con.Commit();
    if (async) {
      fragment.start();
      fragment.wait();
    } else {
      con.BeginTransaction();
      fragment.run();
      con.Commit();
    }
    auto result = fragment.take_result();
    REQUIRE_FALSE(result->HasError());
    std::vector<row> rows;
    for (duckdb::idx_t i = 0; i < result->Collection().Count(); ++i) {
      auto payload = result->Collection().GetValue(1, i);
      rows.emplace_back(
        result->Collection().GetValue(0, i).GetValue<int64_t>(),
        payload.IsNull() ? std::nullopt : std::optional{payload.GetValue<int64_t>()});
    }
    std::ranges::sort(rows);
    CHECK(rows == native);
    CHECK(runtime.get_query_lifecycle_registry().size() == 0);
    CHECK(runtime.admission_counts().active_queries == 0);
    CHECK(runtime.get_scan_manager().num_active_queries() == 0);
  }
  CHECK(runtime.get_query_lifecycle_registry().completed_count() == 3);
}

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
  const sirius_field field{"keep", 4, SIRIUS_TYPE_BOOLEAN, SIRIUS_FIELD_NULLABLE};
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

TEST_CASE("public schema is ready before retirement but reading a batch waits for it",
          "[public_context][isolated_context][start]")
{
  using namespace std::chrono_literals;
  auto context      = make_c_context();
  auto& runtime     = *context->engine;
  auto& queries     = runtime.get_query_lifecycle_registry();
  auto const before = queries.completed_count();
  prepare_c_scan(*context).reset();
  CHECK(queries.completed_count() == before);
  CHECK(runtime.admission_counts().active_queries == 0);

  // Keep a borrower alive past the sink's final batch. The reader must wait for retirement.
  std::promise<sirius::query_id_t> opened;
  std::promise<void> resume;
  auto resumed                               = resume.get_future();
  auto opening                               = opened.get_future();
  runtime.window_repository_hook_for_testing = [&](auto id) {
    opened.set_value(id);
    if (resumed.wait_for(10s) != std::future_status::ready)
      throw std::runtime_error("no borrower registered");
  };
  auto prepared             = prepare_c_scan(*context, true);
  auto* slot                = prepared.release();
  sirius_execution* started = nullptr;
  ArrowArrayStream reader{};
  auto status = start_stream(&slot, &started, &reader, nullptr);
  prepared.reset(slot);
  auto execution = own<sirius_execution_destroy>(started);
  auto stream    = own<release_reader>(&reader);
  REQUIRE(status == SIRIUS_SUCCESS);
  REQUIRE(opening.wait_for(10s) == std::future_status::ready);
  auto const id = opening.get();
  auto lease    = queries.try_acquire_work(id);
  resume.set_value();
  REQUIRE(lease);
  auto const deadline = std::chrono::steady_clock::now() + 10s;
  while (queries.accepts_work(id) && std::chrono::steady_clock::now() < deadline) {
    std::this_thread::yield();
  }
  REQUIRE(queries.state(id) == sirius::exec::query_lifecycle_state::quiescing);

  std::promise<int> schema_status;
  auto schema_ready  = schema_status.get_future();
  auto read          = std::async(std::launch::async, [&] {
    ArrowSchema schema{};
    auto result = reader.get_schema(&reader, &schema);
    if (schema.release) schema.release(&schema);
    schema_status.set_value(result);
    ArrowArray batch{};
    auto code = reader.get_next(&reader, &batch);
    auto rows = batch.length;
    if (batch.release) batch.release(&batch);
    return std::pair{code, rows};
  });
  auto const ready   = schema_ready.wait_for(5s);
  auto const blocked = read.wait_for(20ms);
  lease.reset();
  REQUIRE(ready == std::future_status::ready);
  CHECK(schema_ready.get() == 0);
  CHECK(blocked == std::future_status::timeout);
  CHECK(read.get() == std::pair{0, int64_t{2}});
  CHECK_FALSE(runtime.window_completion(id));
  CHECK(runtime.admission_counts().active_queries == 0);
  CHECK(queries.completed_count() == before + 1);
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
