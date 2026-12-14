// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/context_internal.hpp"
#include "c_api/execution_internal.hpp"
#include "c_api/plan_internal.hpp"
#include "c_api/prepare_internal.hpp"
#include "catch.hpp"
#include "data/data_batch_utils.hpp"
#include "sirius_context.hpp"
#include "utils/log_test_utils.hpp"
#include "utils/scoped_temp_directory.hpp"

#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <sirius/context/config_builder.hpp>
#include <sirius/context/context.hpp>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <future>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>
#include <thread>
#include <vector>

namespace {

struct config_file {
  explicit config_file(const YAML::Node& root)
  {
    static std::atomic<unsigned> next{0};
    path = std::filesystem::temp_directory_path() /
           ("sirius_context_" + std::to_string(getpid()) + "_" + std::to_string(next++) + ".yaml");
    std::ofstream out(path);
    out << root;
    REQUIRE(out.good());
  }
  ~config_file()
  {
    std::error_code error;
    std::filesystem::remove(path, error);
  }
  std::filesystem::path path;
};

sirius::ContextConfig from_yaml(const YAML::Node& root)
{
  config_file file(root);
  auto builder = sirius::ContextConfigBuilder::from_yaml(file.path);
  REQUIRE(builder.has_value());
  auto config = builder->build();
  REQUIRE(config.has_value());
  return *config;
}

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

auto prepare_c_scan(const sirius_context& context, bool filter_rows = false)
{
  const sirius_field field{"count", 5, SIRIUS_TYPE_INT64, 1};
  sirius_schema* schema = nullptr;
  REQUIRE(sirius_schema_create(&field, 1, &schema, nullptr) == SIRIUS_SUCCESS);
  auto owned_schema       = own<sirius_schema_release>(schema);
  sirius_plan_node* input = nullptr;
  const auto& path        = parquet_fixture.native();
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
  auto owned_plan           = own<sirius_plan_release>(plan);
  sirius_bindings* bindings = nullptr;
  REQUIRE(sirius_bindings_local(&bindings, nullptr) == SIRIUS_SUCCESS);
  auto owned_bindings            = own<sirius_bindings_destroy>(bindings);
  sirius_prepared_plan* prepared = nullptr;
  REQUIRE(sirius_context_prepare(&context, plan, bindings, &prepared, nullptr) == SIRIUS_SUCCESS);
  return own<sirius_prepared_plan_destroy>(prepared);
}

void check_default_allocators()
{
  // A successful allocation after teardown catches dangling global resources.
  auto pinned = cudf::get_pinned_memory_resource();
  void* ptr   = pinned.allocate_sync(256, alignof(std::max_align_t));
  REQUIRE(ptr != nullptr);
  pinned.deallocate_sync(ptr, 256, alignof(std::max_align_t));
  int device_count = 0;
  REQUIRE(cudaGetDeviceCount(&device_count) == cudaSuccess);
  for (int device = 0; device < device_count; ++device) {
    rmm::cuda_set_device_raii guard{rmm::cuda_device_id{device}};
    ::cuda::stream_ref stream{cudaStream_t{nullptr}};
    rmm::device_buffer buffer(256, stream, cudf::get_current_device_resource_ref());
    REQUIRE(buffer.data() != nullptr);
    stream.sync();
  }
}

}  // namespace

TEST_CASE("public context creates and destroys defaults", "[public_context][isolated_context]")
{
  auto config = sirius::ContextConfigBuilder{}.build();
  REQUIRE(config.has_value());
  auto const threshold = cudf::get_allocate_host_as_pinned_threshold();
  {
    auto context = sirius::Context::create(*config);
    INFO((context ? "initialized" : context.error().message));
    INFO("error code: " << (context ? -1 : static_cast<int>(context.error().code)));
    REQUIRE(context.has_value());
    REQUIRE(*context != nullptr);
  }
  CHECK(cudf::get_allocate_host_as_pinned_threshold() == threshold);
  check_default_allocators();
}

TEST_CASE("public context can be recreated", "[public_context][isolated_context]")
{
  auto config = sirius::ContextConfigBuilder{}.build();
  REQUIRE(config.has_value());
  for (int iteration = 0; iteration < 2; ++iteration) {
    auto context = sirius::Context::create(*config);
    INFO((context ? "initialized" : context.error().message));
    INFO("error code: " << (context ? -1 : static_cast<int>(context.error().code)));
    REQUIRE(context.has_value());
  }
  check_default_allocators();
}

TEST_CASE("public context returns hardware resolution errors and permits retry",
          "[public_context][isolated_context]")
{
  YAML::Node root;
  root["sirius"]["memory"]["gpu"]["usage_limit_bytes"] = std::numeric_limits<std::uint64_t>::max();
  auto failed                                          = sirius::Context::create(from_yaml(root));
  REQUIRE_FALSE(failed.has_value());
  CHECK(failed.error().code == sirius::ErrorCode::context_initialization);

  auto config = sirius::ContextConfigBuilder{}.build();
  REQUIRE(config.has_value());
  auto retry = sirius::Context::create(*config);
  INFO((retry ? "initialized" : retry.error().message));
  INFO("error code: " << (retry ? -1 : static_cast<int>(retry.error().code)));
  REQUIRE(retry.has_value());
}

TEST_CASE("public context rolls back late initialization failures before retry",
          "[public_context][isolated_context]")
{
  auto root = YAML::LoadFile(
    (std::filesystem::path(__FILE__).parent_path() / "data" / "init_failure_pinned_rollback.yaml")
      .string());
  // Exercise telemetry as well as the pinned/device resources.
  root["sirius"]["telemetry"]["enable_quent"] = true;
  root["sirius"]["telemetry"]["enable_nvtx"]  = false;
  // The file's fixed output directory can belong to another user of the machine.
  struct scratch_dir {
    std::filesystem::path path;
    ~scratch_dir()
    {
      std::error_code ignored;
      std::filesystem::remove_all(path, ignored);
    }
  } const telemetry_dir{std::filesystem::temp_directory_path() /
                        ("sirius_public_context_telemetry_" + std::to_string(getpid()))};
  root["sirius"]["telemetry"]["output_directory"] = telemetry_dir.path.string();
  auto const threshold                            = cudf::get_allocate_host_as_pinned_threshold();
  auto failed                                     = sirius::Context::create(from_yaml(root));
  REQUIRE_FALSE(failed.has_value());
  CHECK(failed.error().code == sirius::ErrorCode::context_initialization);
  CHECK(cudf::get_allocate_host_as_pinned_threshold() == threshold);
  check_default_allocators();

  // One reactor fits the same host pool; all other settings remain the same.
  root["sirius"]["executor"]["scan_manager"]["uring_n_reactors"] = 1;
  {
    auto retry = sirius::Context::create(from_yaml(root));
    INFO((retry ? "initialized" : retry.error().message));
    INFO("error code: " << (retry ? -1 : static_cast<int>(retry.error().code)));
    REQUIRE(retry.has_value());
  }
  check_default_allocators();
}

TEST_CASE("public prepare retains and exposes an immutable filter plan",
          "[public_context][isolated_context][prepare]")
{
  auto config = sirius::ContextConfigBuilder{}.build();
  REQUIRE(config);
  auto context = sirius::Context::create(*config);
  REQUIRE(context);

  auto make_prepared = [&] {
    sirius::Field fields[] = {{"id", sirius::DataType::int64, true}};
    auto schema            = sirius::Schema::create(fields);
    REQUIRE(schema);
    auto scan = sirius::PlanNode::scan_parquet("/missing/sirius-data.parquet", *schema);
    REQUIRE(scan);
    auto column  = scan->column(0);
    auto literal = sirius::Expression::literal_int64(10);
    REQUIRE(column);
    REQUIRE(literal);
    auto predicate = column->compare(sirius::Comparison::greater, *literal);
    REQUIRE(predicate);
    auto filter = scan->filter(*predicate);
    REQUIRE(filter);
    auto plan = sirius::Plan::from_root(*filter);
    REQUIRE(plan);

    auto first  = (*context)->prepare(*plan, sirius::Bindings::local());
    auto second = plan->prepare(**context, sirius::Bindings::local());
    REQUIRE(first);
    REQUIRE(second);
    const auto description        = plan->describe();
    const auto first_description  = first->plan().describe();
    const auto second_description = second->plan().describe();
    REQUIRE(description);
    REQUIRE(first_description);
    REQUIRE(second_description);
    CHECK(*first_description == *description);
    CHECK(*second_description == *description);
    return std::move(*first);
  };

  auto retained = [&] {
    auto prepared = make_prepared();
    context->reset();
    auto plan = prepared.plan();
    // The prepared plan is the engine's last owner, so the engine shuts down on another thread.
    std::thread([owned = std::move(prepared)] {}).join();
    return plan;
  }();
  CHECK(retained.root().kind() == sirius::PlanNodeKind::filter);
  check_default_allocators();
  CHECK(sirius::Context::create(*config));
  check_default_allocators();
}

TEST_CASE("public prepare options reject unknown source checks", "[public_context][prepare]")
{
  for (sirius_source_check check : {sirius_source_check{SIRIUS_SOURCE_CHECK_AT_PREPARE + 1},
                                    std::numeric_limits<sirius_source_check>::max()}) {
    auto* options       = reinterpret_cast<sirius_prepare_options*>(&check);
    sirius_error* error = nullptr;
    CHECK(sirius_prepare_options_create(check, &options, &error) == SIRIUS_INVALID_ARGUMENT);
    CHECK(options == nullptr);
    CHECK(error != nullptr);
    sirius_error_destroy(error);
  }
}

TEST_CASE("public prepare optionally checks the Parquet footer",
          "[public_context][isolated_context][prepare]")
{
  auto config = sirius::ContextConfigBuilder{}.build();
  REQUIRE(config);
  auto context = sirius::Context::create(*config);
  REQUIRE(context);

  auto fixture = std::filesystem::path(__FILE__).parent_path().parent_path() /
                 "integration/data/iceberg_eq_seq_number/data/data2.parquet";
  REQUIRE(std::filesystem::is_regular_file(fixture));
  auto make_plan = [](std::string_view path, sirius::DataType type, bool nullable) {
    sirius::Field fields[] = {{"count", type, nullable}};
    auto schema            = sirius::Schema::create(fields);
    REQUIRE(schema);
    auto scan = sirius::PlanNode::scan_parquet(path, *schema);
    REQUIRE(scan);
    auto plan = sirius::Plan::from_root(*scan);
    REQUIRE(plan);
    return *plan;
  };
  auto local = sirius::Bindings::local();
  auto valid =
    make_plan(std::filesystem::relative(fixture).native(), sirius::DataType::int64, true);
  auto required   = make_plan(fixture.native(), sirius::DataType::int64, false);
  auto wrong_type = make_plan(fixture.native(), sirius::DataType::boolean, true);
  auto missing    = make_plan("/missing/sirius-data.parquet", sirius::DataType::int64, true);
  auto remote     = make_plan("s3://example/private", sirius::DataType::int64, true);

  auto options =
    sirius::PrepareOptions::defaults().with_source_check(sirius::SourceCheck::at_prepare);
  auto verified = (*context)->prepare_with(valid, local, options);
  INFO((verified ? "" : verified.error().message));
  REQUIRE(verified);
  CHECK(valid.prepare_with(**context, local, options));
  auto through_plan = missing.prepare_with(**context, local, options);
  REQUIRE_FALSE(through_plan);
  CHECK(through_plan.error().code == sirius::ErrorCode::source_mismatch);
  for (const auto* plan : {&required, &wrong_type, &missing}) {
    auto failure = (*context)->prepare_with(*plan, local, options);
    REQUIRE_FALSE(failure);
    CHECK(failure.error().code == sirius::ErrorCode::source_mismatch);
  }
  auto unsupported = (*context)->prepare(remote, local);
  REQUIRE_FALSE(unsupported);
  CHECK(unsupported.error().code == sirius::ErrorCode::unsupported);
  CHECK(unsupported.error().message.find("private") == std::string::npos);
  CHECK((*context)->prepare(missing, local));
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

TEST_CASE("public start and wait reject missing handles", "[public_context][start]")
{
  sirius_prepared_plan* prepared = nullptr;
  sirius_execution* execution    = nullptr;
  auto* reader                   = reinterpret_cast<sirius_batch_reader*>(&prepared);
  sirius_error* error            = nullptr;
  CHECK(sirius_prepared_plan_start(&prepared, &execution, &reader, &error) ==
        SIRIUS_INVALID_ARGUMENT);
  CHECK(execution == nullptr);
  CHECK(reader == nullptr);
  CHECK(error != nullptr);
  sirius_error_destroy(error);

  sirius_execution_report report{1, 1};
  CHECK(sirius_execution_wait(&execution, &report, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(report.rows == 0);
  CHECK(report.batches == 0);
  sirius_execution_destroy(nullptr);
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
  auto execution = own<sirius_execution_destroy>(started);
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
  auto execution = own<sirius_execution_destroy>(started);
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

TEST_CASE("public start executes a prepared Parquet scan and filters",
          "[public_context][isolated_context][start]")
{
  auto config = sirius::ContextConfigBuilder{}.build();
  REQUIRE(config);
  auto context = sirius::Context::create(*config);
  REQUIRE(context);

  const auto fixture = std::filesystem::path(__FILE__).parent_path().parent_path() /
                       "integration/data/iceberg_eq_seq_number/data/data1.parquet";
  REQUIRE(std::filesystem::is_regular_file(fixture));
  sirius::Field fields[] = {{"count", sirius::DataType::int64, true}};
  auto schema            = sirius::Schema::create(fields);
  REQUIRE(schema);

  auto prepare = [&](const std::filesystem::path& path, bool filter_rows) {
    auto scan = sirius::PlanNode::scan_parquet(path.native(), *schema);
    REQUIRE(scan);
    if (filter_rows) {
      auto count = scan->column(0);
      auto one   = sirius::Expression::literal_int64(1);
      REQUIRE(count);
      REQUIRE(one);
      // Preserve operand order for a non-commutative comparison.
      auto predicate = one->compare(sirius::Comparison::less, *count);
      REQUIRE(predicate);
      auto filter = scan->filter(*predicate);
      REQUIRE(filter);
      auto nested_count = filter->column(0);
      auto three        = sirius::Expression::literal_int64(3);
      REQUIRE(nested_count);
      REQUIRE(three);
      auto nested_predicate = nested_count->compare(sirius::Comparison::less, *three);
      REQUIRE(nested_predicate);
      auto nested = filter->filter(*nested_predicate);
      REQUIRE(nested);
      scan = std::move(nested);
    }
    auto plan = sirius::Plan::from_root(*scan);
    REQUIRE(plan);
    auto prepared = plan->prepare(**context, sirius::Bindings::local());
    REQUIRE(prepared);
    return std::move(*prepared);
  };

  SECTION("wait returns the rows that survived both filters after the context is released")
  {
    auto prepared = prepare(fixture, true);
    context->reset();
    auto started = std::move(prepared).start();
    INFO((started ? "" : started.error().message));
    REQUIRE(started);
    CHECK(started->outputs.empty());

    auto report = std::move(started->execution).wait();
    INFO((report ? "" : report.error().message));
    REQUIRE(report);
    CHECK(report->rows == 1);
    CHECK(report->batches > 0);
    auto reused = std::move(started->execution).wait();
    REQUIRE_FALSE(reused);
    CHECK(reused.error().code == sirius::ErrorCode::invalid_argument);
  }

  SECTION("missing source fails during wait and a new execution can still run")
  {
    auto missing   = prepare(fixture.parent_path() / "missing.parquet", false);
    auto execution = std::move(missing).start();
    REQUIRE(execution);
    auto result = std::move(execution->execution).wait();
    REQUIRE_FALSE(result);
    INFO(result.error().message);
    CHECK(result.error().code == sirius::ErrorCode::source_mismatch);

    auto scan    = prepare(fixture, false);
    auto started = std::move(scan).start();
    REQUIRE(started);
    auto report = std::move(started->execution).wait();
    INFO((report ? "" : report.error().message));
    REQUIRE(report);
    CHECK(report->rows == 3);
  }

  SECTION("starting reads a relative source from the directory where it was prepared")
  {
    sirius::test::scoped_temp_directory other;
    struct restore_directory {
      std::filesystem::path path = std::filesystem::current_path();
      ~restore_directory()
      {
        std::error_code error;
        std::filesystem::current_path(path, error);
      }
    } original;
    std::filesystem::current_path(fixture.parent_path());
    auto prepared = prepare(fixture.filename(), false);
    std::filesystem::current_path(other.directory);

    auto started = std::move(prepared).start();
    REQUIRE(started);
    auto report = std::move(started->execution).wait();
    INFO((report ? "" : report.error().message));
    REQUIRE(report);
    CHECK(report->rows == 3);
  }

  SECTION("dropping a transferred execution releases its engine")
  {
    auto prepared = prepare(fixture, false);
    auto started  = std::move(prepared).start();
    REQUIRE(started);
    context->reset();
    std::thread([execution = std::move(started->execution)] {}).join();
    CHECK(sirius::Context::create(*config));
  }
}

#if SIRIUS_ACTIVE_LOG_LEVEL <= SIRIUS_LOG_LEVEL_INFO
TEST_CASE("local execution honors the per-query GPU cap at admission",
          "[public_context][isolated_context][start][multi_gpu]")
{
  int devices = 0;
  REQUIRE(cudaGetDeviceCount(&devices) == cudaSuccess);
  if (devices < 2) SKIP("requires two GPUs");

  const auto cap = GENERATE(0, 1);
  CAPTURE(cap);
  YAML::Node root;
  root["sirius"]["topology"]["num_gpus"]                       = 2;
  root["sirius"]["topology"]["gpus_per_query"]                 = cap;
  root["sirius"]["operator_params"]["admission_bytes_per_gpu"] = 0;
  auto context = sirius::Context::create(from_yaml(root));
  REQUIRE(context);

  const auto fixture = std::filesystem::path(__FILE__).parent_path().parent_path() /
                       "integration/data/iceberg_eq_seq_number/data/data1.parquet";
  sirius::Field fields[] = {{"count", sirius::DataType::int64, true}};
  auto schema            = sirius::Schema::create(fields);
  REQUIRE(schema);
  auto scan = sirius::PlanNode::scan_parquet(fixture.native(), *schema);
  REQUIRE(scan);
  auto plan = sirius::Plan::from_root(*scan);
  REQUIRE(plan);

  sirius::test::scoped_recording_log_sink logs("info");
  auto prepared = plan->prepare(**context, sirius::Bindings::local());
  REQUIRE(prepared);
  auto allocation = [](const auto& record) {
    return record.message.starts_with("[gpu_alloc] query allocated ");
  };
  CHECK(std::ranges::none_of(logs.records(), allocation));
  auto started = std::move(*prepared).start();
  REQUIRE(started);
  auto report = std::move(started->execution).wait();
  REQUIRE(report);
  CHECK(report->rows == 3);

  const auto records = logs.records();
  REQUIRE(std::ranges::count_if(records, allocation) == 1);
  const auto& message = std::ranges::find_if(records, allocation)->message;
  CHECK(message.starts_with(cap == 1 ? "[gpu_alloc] query allocated 1 GPU(s)"
                                     : "[gpu_alloc] query allocated 2 GPU(s)"));
}
#endif
