// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/context_internal.hpp"
#include "c_api/error_internal.hpp"
#include "c_api/plan_internal.hpp"
#include "c_api/prepare_internal.hpp"
#include "op/scan/parquet_metadata.hpp"
#include "op/scan/table_scan/parquet_physical_profile.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius_context.hpp"

#include <array>
#include <filesystem>
#include <stdexcept>
#include <variant>

struct sirius_bindings {};

struct sirius_prepare_options {
  sirius_source_check source_check;
};

namespace sirius::c_api {
namespace {

struct prepare_failure : std::runtime_error {
  prepare_failure(sirius_status status, std::string message)
    : std::runtime_error(std::move(message)), status(status)
  {
  }
  sirius_status status;
};

struct prepared_node;

struct prepared_scan_parquet {
  std::vector<std::string> paths;
};

struct prepared_filter {
  std::unique_ptr<const prepared_node> input;
};

struct prepared_node {
  const sirius_plan_node& plan_node;
  std::variant<prepared_scan_parquet, prepared_filter> binding;
};

std::string bind_local_path(const std::string& path)
{
  if (path.front() == '/') return path;
  std::error_code error;
  const auto working_directory = std::filesystem::current_path(error);
  if (error) {
    throw prepare_failure(SIRIUS_BINDING_MISMATCH,
                          "Parquet scan: cannot resolve the working directory: " + error.message());
  }
  // Do not fold ".." or follow links. The kernel resolves the bound path at open.
  return (working_directory / std::filesystem::path(path)).native();
}

std::unique_ptr<const prepared_node> bind_node(const sirius_plan_node& node)
{
  if (const auto* scan = std::get_if<plan::parquet_scan>(&node.value)) {
    const auto* local = std::get_if<plan::local_file>(&scan->source());
    if (!local) {
      throw prepare_failure(SIRIUS_UNSUPPORTED, "Parquet scan: S3 sources are unsupported");
    }
    return std::make_unique<prepared_node>(
      prepared_node{node, prepared_scan_parquet{{bind_local_path(local->path)}}});
  }
  // All filter expressions representable by the current builder are supported:
  // scoped columns, Boolean and INT64 literals, and typed comparisons.
  const auto& filter = std::get<plan::filter>(node.value);
  return std::make_unique<prepared_node>(
    prepared_node{node, prepared_filter{bind_node(*filter.input)}});
}

}  // namespace

void verify_parquet_files(std::span<const std::string> files,
                          const sirius_schema& schema,
                          scan_manager::sirius_scan_manager& manager,
                          sirius_source_check source_check)
{
  if (source_check == SIRIUS_SOURCE_CHECK_AT_OPEN || files.empty()) return;
  if (source_check == SIRIUS_SOURCE_CHECK_FIRST_FILE_AT_PREPARE) files = files.first(1);

  std::vector<std::string> names;
  std::vector<duckdb::LogicalType> types;
  std::vector<uint8_t> nullable;
  names.reserve(schema.fields.size());
  types.reserve(schema.fields.size());
  nullable.reserve(schema.fields.size());
  for (const auto& field : schema.fields) {
    names.push_back(field.name);
    types.push_back(field.type == SIRIUS_TYPE_INT64 ? duckdb::LogicalType::BIGINT
                                                    : duckdb::LogicalType::BOOLEAN);
    nullable.push_back(field.nullable);
  }

  const auto options = cudf::io::parquet_reader_options::builder().build();
  for (const auto& file : files) {
    std::shared_ptr<op::scan::parquet_metadata> metadata;
    try {
      auto source = manager.create_datasource(file);
      if (!source) throw std::runtime_error("no local backend could open the file");
      const auto identity = source->get_io_object().identity_cache_key();
      auto footer = op::scan::resolve_parquet_metadata_with_identity(*source, 0, file, options);
      if (footer.identity != identity) throw std::runtime_error("file identity changed");
      metadata = std::move(footer.artifact);
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const std::exception& error) {
      throw prepare_failure(SIRIUS_SOURCE_MISMATCH, "Parquet scan '" + file + "': " + error.what());
    }
    const auto check =
      op::scan::check_declared_parquet_schema(*metadata->file_metadata(),
                                              names,
                                              types,
                                              metadata->original_logical_annotations,
                                              nullable,
                                              metadata->original_required_fields);
    if (!check.approved) {
      throw prepare_failure(SIRIUS_SOURCE_MISMATCH, "Parquet scan '" + file + "': " + check.text);
    }
  }
}

namespace {

void verify_sources(const prepared_node& node,
                    scan_manager::sirius_scan_manager& manager,
                    sirius_source_check source_check)
{
  if (const auto* scan = std::get_if<prepared_scan_parquet>(&node.binding)) {
    verify_parquet_files(scan->paths, *node.plan_node.schema, manager, source_check);
    return;
  }
  verify_sources(*std::get<prepared_filter>(node.binding).input, manager, source_check);
}

int bind_device(const duckdb::SiriusContext& engine)
{
  for (const auto& space : engine.get_config().get_memory_space_configs()) {
    if (const auto* gpu = std::get_if<cucascade::memory::gpu_memory_space_config>(&space)) {
      return gpu->device_id;
    }
  }
  throw prepare_failure(SIRIUS_UNSUPPORTED, "No configured GPU endpoint for local#0");
}

}  // namespace
}  // namespace sirius::c_api

struct sirius_prepared_plan {
  std::shared_ptr<duckdb::SiriusContext> engine;
  sirius::c_api::plan::owner<sirius_plan> plan;
  std::unique_ptr<const sirius::c_api::prepared_node> root;
  int device_id;
  std::array<sirius_worker_ref, 1> workers{{{"local", 0}}};
};

sirius_status sirius_bindings_local(sirius_bindings** out, sirius_error** error) noexcept
{
  if (out) *out = nullptr;
  return sirius::c_api::invoke(error, [&] {
    if (!out) return sirius::c_api::fail(SIRIUS_INVALID_ARGUMENT, "Bindings output is NULL", error);
    *out = new sirius_bindings;
    return sirius_status{SIRIUS_SUCCESS};
  });
}

void sirius_bindings_destroy(sirius_bindings* bindings) noexcept { delete bindings; }

sirius_status sirius_prepare_options_create(sirius_source_check source_check,
                                            sirius_prepare_options** out,
                                            sirius_error** error) noexcept
{
  if (out) *out = nullptr;
  return sirius::c_api::invoke(error, [&] {
    if (!out || source_check > SIRIUS_SOURCE_CHECK_ALL_FILES_AT_PREPARE) {
      return sirius::c_api::fail(
        SIRIUS_INVALID_ARGUMENT, "Invalid source check or NULL options output", error);
    }
    *out = new sirius_prepare_options{source_check};
    return sirius_status{SIRIUS_SUCCESS};
  });
}

void sirius_prepare_options_destroy(sirius_prepare_options* options) noexcept { delete options; }

sirius_status sirius_context_prepare(const sirius_context* context,
                                     const sirius_plan* plan,
                                     const sirius_bindings* bindings,
                                     sirius_prepared_plan** out,
                                     sirius_error** error) noexcept
{
  constexpr sirius_prepare_options options{SIRIUS_SOURCE_CHECK_AT_OPEN};
  return sirius_context_prepare_with(context, plan, bindings, &options, out, error);
}

sirius_status sirius_context_prepare_with(const sirius_context* context,
                                          const sirius_plan* plan,
                                          const sirius_bindings* bindings,
                                          const sirius_prepare_options* options,
                                          sirius_prepared_plan** out,
                                          sirius_error** error) noexcept
{
  using namespace sirius::c_api;
  if (out) *out = nullptr;
  return invoke(error, [&] {
    if (!context || !plan || !bindings || !options || !out) {
      return fail(
        SIRIUS_INVALID_ARGUMENT, "Context, plan, bindings, options and output are required", error);
    }
    try {
      const auto& engine = context->engine;
      if (engine->get_runtime_health() == duckdb::SiriusContext::runtime_health::UNAVAILABLE) {
        engine->throw_runtime_unavailable();
      }
      const auto device = bind_device(*engine);
      auto root         = bind_node(*plan->root);
      if (options->source_check != SIRIUS_SOURCE_CHECK_AT_OPEN) {
        verify_sources(*root, engine->get_scan_manager(), options->source_check);
      }
      *out = new sirius_prepared_plan{
        engine, sirius::c_api::plan::acquire(plan), std::move(root), device};
      return sirius_status{SIRIUS_SUCCESS};
    } catch (const prepare_failure& failure) {
      return fail(failure.status, failure.what(), error);
    }
  });
}

sirius_plan* sirius_prepared_plan_plan(const sirius_prepared_plan* prepared) noexcept
{
  return prepared ? sirius::c_api::plan::acquire(prepared->plan.get()).release() : nullptr;
}

const sirius_worker_ref* sirius_prepared_plan_local_workers(const sirius_prepared_plan* prepared,
                                                            size_t* out_count) noexcept
{
  if (out_count) *out_count = prepared ? prepared->workers.size() : 0;
  return prepared ? prepared->workers.data() : nullptr;
}

void sirius_prepared_plan_destroy(sirius_prepared_plan* prepared) noexcept { delete prepared; }
