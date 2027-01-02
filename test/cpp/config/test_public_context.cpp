// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "../plan/substrait_fixture.h"
#include "catch.hpp"
#include "utils/log_test_utils.hpp"

#include <cudf/utilities/memory_resource.hpp>
#include <cudf/utilities/pinned_memory.hpp>

#include <rmm/cuda_device.hpp>
#include <rmm/device_buffer.hpp>

#include <cuda/stream_ref>
#include <cuda_runtime_api.h>

#include <sirius/context/config_builder.hpp>
#include <sirius/context/context.hpp>
#include <sirius/ffi.hpp>
#include <unistd.h>
#include <yaml-cpp/yaml.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <barrier>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <optional>
#include <string_view>
#include <thread>
#include <utility>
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

TEST_CASE("public context rejects concurrent engines across entry points",
          "[public_context][isolated_context]")
{
  auto config = sirius::ContextConfigBuilder{}.build();
  REQUIRE(config);
  using result = decltype(sirius::Context::create(*config));
  std::array<std::optional<result>, 2> results;
  std::barrier start{3};
  std::array<std::thread, 2> threads;
  for (std::size_t i = 0; i < threads.size(); ++i) {
    threads[i] = std::thread([&, i] {
      start.arrive_and_wait();
      results[i].emplace(sirius::Context::create(*config));
    });
  }
  start.arrive_and_wait();
  for (auto& thread : threads) {
    thread.join();
  }
  REQUIRE(results[0]);
  REQUIRE(results[1]);
  CHECK(static_cast<int>(results[0]->has_value()) + static_cast<int>(results[1]->has_value()) == 1);
  for (auto const& outcome : results) {
    if (!outcome->has_value()) {
      CHECK(outcome->error().code == sirius::ErrorCode::context_initialization);
      CHECK(outcome->error().message.find("Another Sirius engine") != std::string::npos);
    }
  }
  // The older C++/Rust bridge must obey the same exclusion as the public C API.
  CHECK_THROWS_WITH(sirius::ffi::make_context(),
                    "Another Sirius engine is already active or initializing");
  results = {};
  {
    auto legacy = sirius::ffi::make_context();
    REQUIRE(legacy);
    auto public_context = sirius::Context::create(*config);
    REQUIRE_FALSE(public_context);
    CHECK(public_context.error().code == sirius::ErrorCode::context_initialization);
  }
  REQUIRE(sirius::Context::create(*config));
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
    auto scan = sirius::Relation::scan_parquet("/missing/sirius-data.parquet", *schema);
    REQUIRE(scan);
    auto column  = scan->column(0);
    auto literal = sirius::Expression::literal_int64(10);
    REQUIRE(column);
    REQUIRE(literal);
    auto predicate = column->compare(sirius::Comparison::greater, *literal);
    REQUIRE(predicate);
    auto filter = scan->filter(*predicate);
    REQUIRE(filter);
    auto incomplete = sirius::Plan::from_substrait(substrait_scan_bytes);
    REQUIRE(incomplete);
    auto missing_terminal = (*context)->prepare(*incomplete, sirius::Bindings::local());
    REQUIRE_FALSE(missing_terminal);
    CHECK(missing_terminal.error().code == sirius::ErrorCode::unsupported);
    CHECK(missing_terminal.error().message.find("output terminal") != std::string::npos);
    auto imported_relation = sirius::Relation::from_node(incomplete->root());
    REQUIRE(imported_relation);
    auto imported_output = imported_relation->output("imported");
    REQUIRE(imported_output);
    auto imported_plan = sirius::Plan::from_root(*imported_output);
    REQUIRE(imported_plan);
    CHECK((*context)->prepare(*imported_plan, sirius::Bindings::local()));

    auto collector = filter->output("result");
    REQUIRE(collector);
    auto plan = sirius::Plan::from_root(*collector);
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
  CHECK(retained.root().kind() == sirius::PlanNodeKind::output);
  const auto child = retained.root().input();
  REQUIRE(child);
  CHECK(child->kind() == sirius::PlanNodeKind::filter);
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
    auto scan = sirius::Relation::scan_parquet(path, *schema);
    REQUIRE(scan);
    auto collector = scan->output("result");
    REQUIRE(collector);
    auto plan = sirius::Plan::from_root(*collector);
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

TEST_CASE("public prepare bounds expanded filter expressions",
          "[public_context][isolated_context][prepare]")
{
  auto config = sirius::ContextConfigBuilder{}.build();
  REQUIRE(config);
  auto context = sirius::Context::create(*config);
  REQUIRE(context);

  const sirius::Field fields[] = {{"keep", sirius::DataType::boolean, false}};
  auto schema                  = sirius::Schema::create(fields);
  REQUIRE(schema);
  auto scan = sirius::Relation::scan_parquet("unused.parquet", *schema);
  REQUIRE(scan);
  auto literal = sirius::Expression::literal_boolean(true);
  REQUIRE(literal);

  // A full binary expression with n leaves expands to 2n - 1 nodes.
  auto expression = [&](auto&& self, size_t leaves) -> sirius::Expression {
    if (leaves == 1) return *literal;
    auto half = self(self, leaves / 2);
    auto pair = half.compare(sirius::Comparison::equal, half);
    REQUIRE(pair);
    if (leaves % 2 == 0) return *pair;
    auto with_leaf = pair->compare(sirius::Comparison::equal, *literal);
    REQUIRE(with_leaf);
    return *with_leaf;
  };

  const auto leaves = GENERATE(50'000u, 50'001u);
  auto filter       = scan->filter(expression(expression, leaves));
  REQUIRE(filter);
  auto collector = filter->output("result");
  REQUIRE(collector);
  auto plan = sirius::Plan::from_root(*collector);
  REQUIRE(plan);
  auto description = plan->describe();
  REQUIRE(description);
  CHECK(description->size() < 10'000);

  auto prepared = plan->prepare(**context, sirius::Bindings::local());
  if (leaves == 50'000) {
    INFO((prepared ? "" : prepared.error().message));
    CHECK(prepared);
  } else {
    REQUIRE_FALSE(prepared);
    CHECK(prepared.error().code == sirius::ErrorCode::unsupported);
    CHECK(prepared.error().message.find("100000") != std::string::npos);
  }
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

  auto* report = reinterpret_cast<sirius_execution_report*>(&execution);
  CHECK(sirius_execution_wait(&execution, &report, nullptr) == SIRIUS_INVALID_ARGUMENT);
  CHECK(report == nullptr);
  sirius_execution_destroy(nullptr);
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
  auto schema            = [&] {
    auto created = sirius::Schema::create(fields);
    REQUIRE(created);
    return std::optional<sirius::Schema>(std::move(*created));
  }();

  auto prepare = [&](const std::filesystem::path& path,
                     bool filter_rows,
                     sirius::PrepareOptions options = sirius::PrepareOptions::defaults()) {
    auto scan = sirius::Relation::scan_parquet(path.native(), *schema);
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
    auto collector = scan->output("orders");
    REQUIRE(collector);
    auto plan = sirius::Plan::from_root(*collector);
    REQUIRE(plan);
    auto prepared = plan->prepare_with(**context, sirius::Bindings::local(), options);
    REQUIRE(prepared);
    return std::move(*prepared);
  };

  SECTION("wait before reading and keep the exported batch after the handles are destroyed")
  {
    auto prepared = prepare(fixture, true);
    context->reset();
    auto started = std::move(prepared).start();
    INFO((started ? "" : started.error().message));
    REQUIRE(started);
    REQUIRE(started->output);
    auto& reader = *started->output;

    ArrowSchema output_schema{};
    REQUIRE(std::as_const(reader).get_schema(output_schema));
    auto release_schema = [](ArrowSchema* schema) {
      if (schema->release) schema->release(schema);
    };
    std::unique_ptr<ArrowSchema, decltype(release_schema)> schema_owner(&output_schema,
                                                                        release_schema);
    REQUIRE(output_schema.n_children == 1);
    CHECK(std::string_view(output_schema.format) == "+s");
    CHECK(std::string_view(output_schema.name) == "orders");
    CHECK(std::string_view(output_schema.children[0]->name) == "count");
    CHECK(std::string_view(output_schema.children[0]->format) == "l");
    CHECK((output_schema.children[0]->flags & ARROW_FLAG_NULLABLE) != 0);

    auto report = std::move(started->execution).wait();
    INFO((report ? "" : report.error().message));
    REQUIRE(report);
    CHECK(report->rows() == 1);
    CHECK(report->batches() > 0);
    auto reused = std::move(started->execution).wait();
    REQUIRE_FALSE(reused);
    CHECK(reused.error().code == sirius::ErrorCode::invalid_argument);

    auto next = reader.next();
    REQUIRE(next);
    REQUIRE(next->has_value());
    for (int i = 0; i < 2; ++i) {
      auto end = reader.next();
      REQUIRE(end);
      CHECK_FALSE(end->has_value());
    }
    started->output.reset();

    auto array = std::move(**next).release();
    REQUIRE(array.release);
    auto release_array = [](ArrowArray* value) {
      if (value->release) value->release(value);
    };
    std::unique_ptr<ArrowArray, decltype(release_array)> array_owner(&array, release_array);
    REQUIRE(array.n_children == 1);
    REQUIRE(array.length == 1);
    auto column                = *array.children[0];
    array.children[0]->release = nullptr;
    std::unique_ptr<ArrowArray, decltype(release_array)> column_owner(&column, release_array);
    array_owner.reset();

    auto field                         = *output_schema.children[0];
    output_schema.children[0]->release = nullptr;
    std::unique_ptr<ArrowSchema, decltype(release_schema)> field_owner(&field, release_schema);
    schema_owner.reset();
    schema.reset();

    // Moved-out children own what they need after parent release and engine shutdown.
    auto replacement = sirius::Context::create(*config);
    REQUIRE(replacement);
    CHECK(report->output_name() == "orders");
    CHECK(report->rows() == 1);
    CHECK(static_cast<const int64_t*>(column.buffers[1])[column.offset] == 2);
    CHECK(std::string_view(field.name) == "count");
  }

  SECTION("missing source fails with the same error in the reader and wait")
  {
    auto missing = prepare(fixture.parent_path() / "missing.parquet", false);
    auto started = std::move(missing).start();
    REQUIRE(started);
    REQUIRE(started->output);
    auto& reader = *started->output;
    auto read    = reader.next();
    REQUIRE_FALSE(read);
    auto result = std::move(started->execution).wait();
    REQUIRE_FALSE(result);
    INFO(result.error().message);
    CHECK(result.error().code == sirius::ErrorCode::source_mismatch);
    CHECK(read.error().code == result.error().code);
    CHECK(read.error().message == result.error().message);
    auto again = reader.next();
    REQUIRE_FALSE(again);
    CHECK(again.error().message == result.error().message);

    auto scan      = prepare(fixture, false);
    auto recovered = std::move(scan).start();
    REQUIRE(recovered);
    auto report = std::move(recovered->execution).wait();
    INFO((report ? "" : report.error().message));
    REQUIRE(report);
    CHECK(report->rows() == 3);
  }

  SECTION("transfer the result to an Arrow stream consumer")
  {
    auto scan    = prepare(fixture, false);
    auto started = std::move(scan).start();
    REQUIRE(started);
    REQUIRE(started->output);
    auto& reader     = *started->output;
    auto transferred = std::move(reader).into_arrow_stream();
    REQUIRE(transferred);
    auto stream = *transferred;
    REQUIRE(stream.release);
    std::unique_ptr<ArrowArrayStream, decltype(stream.release)> owner(&stream, stream.release);
    CHECK_FALSE(reader.next());
    ArrowSchema schema{};
    schema.private_data = &stream;
    CHECK_FALSE(std::as_const(reader).get_schema(schema));
    CHECK(schema.private_data == nullptr);
    started->output.reset();
    REQUIRE(std::move(started->execution).wait());
    ArrowArray array{};
    REQUIRE(stream.get_next(&stream, &array) == 0);
    REQUIRE(array.release);
    context->reset();
    ArrowArray end{};
    REQUIRE(stream.get_next(&stream, &end) == 0);
    CHECK(end.release == nullptr);
    // A transferred stream at EOF is still the engine's owner.
    auto rejected = sirius::Context::create(*config);
    REQUIRE_FALSE(rejected);
    CHECK(rejected.error().code == sirius::ErrorCode::context_initialization);
    owner.reset();
    CHECK(stream.release == nullptr);
    REQUIRE(sirius::Context::create(*config));
    CHECK(array.length > 0);
    array.release(&array);
  }

  SECTION("discard delivery returns counts without a reader")
  {
    auto options =
      sirius::PrepareOptions::defaults().with_output_delivery(sirius::OutputDelivery::discard);
    auto prepared = prepare(fixture, true, options);
    auto started  = std::move(prepared).start();
    REQUIRE(started);
    CHECK_FALSE(started->output);
    auto report = std::move(started->execution).wait();
    REQUIRE(report);
    CHECK(report->rows() == 1);
    CHECK(report->batches() == 1);
    CHECK(report->output_name() == "orders");
  }

  SECTION("dropping the reader still lets the query finish")
  {
    auto scan    = prepare(fixture, false);
    auto started = std::move(scan).start();
    REQUIRE(started);
    REQUIRE(started->output);
    started->output.reset();
    auto report = std::move(started->execution).wait();
    INFO((report ? "" : report.error().message));
    REQUIRE(report);
    CHECK(report->rows() == 3);
    CHECK(report->batches() > 0);
  }

  SECTION("starting reads a relative source from the directory where it was prepared")
  {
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
    std::filesystem::current_path(fixture.parent_path().parent_path());

    auto started = std::move(prepared).start();
    REQUIRE(started);
    auto report = std::move(started->execution).wait();
    INFO((report ? "" : report.error().message));
    REQUIRE(report);
    CHECK(report->rows() == 3);
  }

  SECTION("an empty result still exports a schema")
  {
    auto input   = sirius::Relation::scan_parquet(fixture.native(), *schema);
    auto no_rows = sirius::Expression::literal_boolean(false);
    REQUIRE(input);
    REQUIRE(no_rows);
    auto filter = input->filter(*no_rows);
    REQUIRE(filter);
    auto collector = filter->output("result");
    REQUIRE(collector);
    auto plan = sirius::Plan::from_root(*collector);
    REQUIRE(plan);
    auto prepared = plan->prepare(**context, sirius::Bindings::local());
    REQUIRE(prepared);
    auto started = std::move(*prepared).start();
    REQUIRE(started);
    REQUIRE(started->output);
    auto& reader = *started->output;
    ArrowSchema output_schema{};
    REQUIRE(reader.get_schema(output_schema));
    REQUIRE(output_schema.n_children == 1);
    CHECK(std::string_view(output_schema.children[0]->name) == "count");
    output_schema.release(&output_schema);
    auto read = reader.next();
    REQUIRE(read);
    CHECK_FALSE(read->has_value());
    auto report = std::move(started->execution).wait();
    REQUIRE(report);
    CHECK(report->rows() == 0);
    CHECK(report->batches() == 0);
  }

  SECTION("dropping the execution leaves the reader safe to use")
  {
    auto prepared = prepare(fixture, false);
    auto started  = std::move(prepared).start();
    REQUIRE(started);
    REQUIRE(started->output);
    auto reader = std::move(*started->output);
    context->reset();
    std::thread([execution = std::move(started->execution)] {}).join();
    // A cancellation can race with completion. Both a finished result and an error
    // are safe to observe after the execution handle has been destroyed.
    auto read = reader.next();
    if (read) {
      REQUIRE(read->has_value());
      CHECK((*read)->array().length > 0);
    } else {
      CHECK_FALSE(read.error().message.empty());
    }
  }
}

TEST_CASE("public host Arrow output preserves values and nulls",
          "[public_context][isolated_context][start]")
{
  // Fixture rows: (17::BIGINT, TRUE), (NULL, FALSE), (31, NULL).
  const auto fixture =
    std::filesystem::path(__FILE__).parent_path() / "data/host_arrow_result.parquet";
  REQUIRE(std::filesystem::is_regular_file(fixture));
  auto config = sirius::ContextConfigBuilder{}.build();
  REQUIRE(config);
  auto context = sirius::Context::create(*config);
  REQUIRE(context);

  sirius::Field fields[] = {{"id", sirius::DataType::int64, true},
                            {"flag", sirius::DataType::boolean, true}};
  auto schema            = sirius::Schema::create(fields);
  REQUIRE(schema);
  auto scan = sirius::Relation::scan_parquet(fixture.native(), *schema);
  REQUIRE(scan);
  auto collector = scan->output("result");
  REQUIRE(collector);
  auto plan = sirius::Plan::from_root(*collector);
  REQUIRE(plan);
  auto prepared = plan->prepare(**context, sirius::Bindings::local());
  REQUIRE(prepared);
  auto started = std::move(*prepared).start();
  REQUIRE(started);
  REQUIRE(started->output);
  auto& reader = *started->output;

  const auto bit = [](const void* buffer, int64_t index) {
    return (static_cast<const uint8_t*>(buffer)[index / 8] >> (index % 8)) & 1;
  };
  const auto valid = [&](const ArrowArray& column, int64_t index) {
    return column.buffers[0] == nullptr || bit(column.buffers[0], index);
  };
  using row = std::pair<std::optional<int64_t>, std::optional<bool>>;
  std::vector<row> actual;
  while (true) {
    auto next = reader.next();
    INFO((next ? "" : next.error().message));
    REQUIRE(next);
    if (!*next) break;
    const auto& batch = (**next).array();
    REQUIRE(batch.n_children == 2);
    const auto& ids   = *batch.children[0];
    const auto& flags = *batch.children[1];
    for (int64_t i = 0; i < batch.length; ++i) {
      const auto id_index   = ids.offset + i;
      const auto flag_index = flags.offset + i;
      std::optional<int64_t> id;
      std::optional<bool> flag;
      if (valid(ids, id_index)) id = static_cast<const int64_t*>(ids.buffers[1])[id_index];
      if (valid(flags, flag_index)) flag = bit(flags.buffers[1], flag_index) != 0;
      actual.emplace_back(id, flag);
    }
  }
  std::ranges::sort(actual);
  const std::vector<row> expected{{std::nullopt, false}, {17, true}, {31, std::nullopt}};
  CHECK(actual == expected);
  auto report = std::move(started->execution).wait();
  REQUIRE(report);
  CHECK(report->rows() == 3);
}

#if SIRIUS_ACTIVE_LOG_LEVEL <= SIRIUS_LOG_LEVEL_INFO
TEST_CASE("local execution honors the per-query GPU cap at admission",
          "[isolated_context][start][multi_gpu]")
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
  auto scan = sirius::Relation::scan_parquet(fixture.native(), *schema);
  REQUIRE(scan);
  auto collector = scan->output("result");
  REQUIRE(collector);
  auto plan = sirius::Plan::from_root(*collector);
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
  REQUIRE(started->output);
  auto report = std::move(started->execution).wait();
  REQUIRE(report);
  CHECK(report->rows() == 3);

  const auto records = logs.records();
  REQUIRE(std::ranges::count_if(records, allocation) == 1);
  const auto& message = std::ranges::find_if(records, allocation)->message;
  CHECK(message.starts_with(cap == 1 ? "[gpu_alloc] query allocated 1 GPU(s)"
                                     : "[gpu_alloc] query allocated 2 GPU(s)"));
}
#endif
