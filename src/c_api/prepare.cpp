// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "c_api/context_internal.hpp"
#include "c_api/engine_type.hpp"
#include "c_api/error_internal.hpp"
#include "c_api/prepare_internal.hpp"
#include "helper/type_conversions.hpp"
#include "op/scan/parquet_metadata.hpp"
#include "op/scan/table_scan/parquet_physical_profile.hpp"
#include "planner/prepared_expression_lowering.hpp"
#include "scan_manager/sirius_scan_manager.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"

#include <filesystem>
#include <stdexcept>

struct sirius_bindings {};

struct sirius_prepare_options {
  sirius_source_check source_check;
  sirius_output_delivery delivery;
};

namespace sirius::c_api {
using planner::prepared_filter;
using planner::prepared_node;
using planner::prepared_output;

namespace {

struct prepare_failure : std::runtime_error {
  prepare_failure(sirius_status status, std::string message)
    : std::runtime_error(std::move(message)), status(status)
  {
  }
  sirius_status status;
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
    planner::bound_parquet_scan description;
    description.files.push_back({bind_local_path(local->path), {}});
    description.columns.reserve(node.schema->fields.size());
    description.output.reserve(node.schema->fields.size());
    for (const auto& field : node.schema->fields) {
      description.output.push_back(description.columns.size());
      description.columns.push_back({field.name, engine_type(field.type), field.nullable});
    }
    planner::validate_bound_parquet_scan(description);
    return std::make_unique<prepared_node>(prepared_node{node, std::move(description)});
  }
  if (const auto* filter = std::get_if<plan::filter>(&node.value)) {
    return std::make_unique<prepared_node>(
      prepared_node{node,
                    prepared_filter{bind_node(*filter->input),
                                    planner::lower_prepared_expression(*filter->predicate)}});
  }
  throw prepare_failure(SIRIUS_UNSUPPORTED, "Preparation does not support this plan node");
}

prepared_output bind_root(const sirius_plan_node& root, sirius_output_delivery delivery)
{
  const auto* collector = std::get_if<plan::output>(&root.value);
  if (!collector) {
    throw prepare_failure(SIRIUS_UNSUPPORTED, "Plan root must be an output terminal");
  }
  for (const auto& field : root.schema->fields) {
    arrow_format(field.type);
  }
  const auto mode = delivery == SIRIUS_OUTPUT_DISCARD
                      ? planner::output_delivery::discard
                      : planner::output_delivery::materialized_host_arrow;
  return {mode, root, bind_node(*collector->input)};
}

}  // namespace

void verify_parquet_files(const planner::bound_parquet_scan& scan,
                          scan_manager::sirius_scan_manager& manager,
                          sirius_source_check source_check)
{
  if (source_check == SIRIUS_SOURCE_CHECK_AT_OPEN || scan.files.empty()) return;

  std::vector<std::string> names;
  std::vector<duckdb::LogicalType> types;
  std::vector<uint8_t> nullable;
  names.reserve(scan.columns.size());
  types.reserve(scan.columns.size());
  nullable.reserve(scan.columns.size());
  for (const auto& column : scan.columns) {
    names.push_back(column.name);
    types.push_back(to_duckdb(column.type));
    nullable.push_back(column.nullable);
  }

  const auto options = cudf::io::parquet_reader_options::builder().build();
  for (const auto& file : scan.files) {
    const auto& path = file.path;
    std::shared_ptr<op::scan::parquet_metadata> metadata;
    try {
      auto source = manager.create_datasource(path);
      if (!source) throw std::runtime_error("no local backend could open the file");
      const auto identity = source->get_io_object().identity_cache_key();
      auto footer = op::scan::resolve_parquet_metadata_with_identity(*source, 0, path, options);
      if (footer.identity != identity) throw std::runtime_error("file identity changed");
      metadata = std::move(footer.artifact);
    } catch (const std::bad_alloc&) {
      throw;
    } catch (const std::exception& error) {
      throw prepare_failure(SIRIUS_SOURCE_MISMATCH, "Parquet scan '" + path + "': " + error.what());
    }
    const auto check =
      op::scan::check_declared_parquet_schema(*metadata->file_metadata(),
                                              names,
                                              types,
                                              metadata->original_logical_annotations,
                                              nullable,
                                              metadata->original_required_fields);
    if (!check.approved) {
      throw prepare_failure(SIRIUS_SOURCE_MISMATCH, "Parquet scan '" + path + "': " + check.text);
    }
  }
}

namespace {

void verify_sources(const prepared_node& node,
                    scan_manager::sirius_scan_manager& manager,
                    sirius_source_check source_check)
{
  if (const auto* scan = std::get_if<planner::bound_parquet_scan>(&node.binding)) {
    verify_parquet_files(*scan, manager, source_check);
  } else if (const auto* filter = std::get_if<prepared_filter>(&node.binding)) {
    verify_sources(*filter->input, manager, source_check);
  }
}

}  // namespace
}  // namespace sirius::c_api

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
  return sirius_prepare_options_create_with_output_delivery(
    source_check, SIRIUS_OUTPUT_MATERIALIZED_HOST_ARROW, out, error);
}

sirius_status sirius_prepare_options_create_with_output_delivery(sirius_source_check source_check,
                                                                 sirius_output_delivery delivery,
                                                                 sirius_prepare_options** out,
                                                                 sirius_error** error) noexcept
{
  if (out) *out = nullptr;
  return sirius::c_api::invoke(error, [&] {
    if (!out || delivery > SIRIUS_OUTPUT_DISCARD || source_check > SIRIUS_SOURCE_CHECK_AT_PREPARE) {
      return sirius::c_api::fail(
        SIRIUS_INVALID_ARGUMENT, "Invalid source check, output delivery or options output", error);
    }
    *out = new sirius_prepare_options{source_check, delivery};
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
  constexpr sirius_prepare_options options{SIRIUS_SOURCE_CHECK_AT_OPEN,
                                           SIRIUS_OUTPUT_MATERIALIZED_HOST_ARROW};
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
      auto root = bind_root(*plan->root, options->delivery);
      if (options->source_check != SIRIUS_SOURCE_CHECK_AT_OPEN) {
        verify_sources(*root.input, engine->get_scan_manager(), options->source_check);
      }
      *out = new sirius_prepared_plan{engine, sirius::c_api::plan::acquire(plan), std::move(root)};
      return sirius_status{SIRIUS_SUCCESS};
    } catch (const prepare_failure& failure) {
      return fail(failure.status, failure.what(), error);
    } catch (const sirius::not_implemented_exception& failure) {
      return fail(SIRIUS_UNSUPPORTED, failure.what(), error);
    } catch (const sirius::invalid_input_exception& failure) {
      return fail(SIRIUS_BINDING_MISMATCH, failure.what(), error);
    }
  });
}

sirius_plan* sirius_prepared_plan_plan(const sirius_prepared_plan* prepared) noexcept
{
  return prepared ? sirius::c_api::plan::acquire(prepared->plan.get()).release() : nullptr;
}

void sirius_prepared_plan_destroy(sirius_prepared_plan* prepared) noexcept { delete prepared; }
