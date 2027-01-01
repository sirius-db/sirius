#include "op/scan/materialization_contract.hpp"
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

// sirius
#include "cuda/device_health.hpp"
#include "cudf/column_data_buffer.hpp"
#include "cudf/cudf_utils.hpp"
#include "helper/numeric_narrowing.hpp"
#include "io/bulk_read.hpp"
#include "io/path_utils.hpp"
#include "memory/device_transfer.hpp"
#include "op/scan/gpu_ingestible_types.hpp"
#include "op/scan/lake/lake_scan_catalog.hpp"
#include "op/scan/owning_table_view.hpp"
#include "sirius/exception.hpp"
#include "transparent/replay_admission.hpp"

#include <duckdb/planner/filter/expression_filter.hpp>
#include <expression/ast/from_duckdb.hpp>
#include <expression_evaluator/expression_evaluator.hpp>
#include <expression_evaluator/gpu_expression_translator_internal.hpp>
#include <helper/type_conversions.hpp>
#include <io/parquet_helpers.hpp>
#include <log/logging.hpp>
#include <memory/size_arithmetic.hpp>
#include <op/dynamic_filter/sirius_dynamic_filter.hpp>
#include <op/scan/detail/read_retirement.hpp>
#include <op/scan/dynamic_filter_merge.hpp>
#include <op/scan/key_range_pruning.hpp>
#include <op/scan/parquet_batch_layout.hpp>
#include <op/scan/parquet_byte_range.hpp>
#include <op/scan/parquet_dictionary_columns.hpp>
#include <op/scan/parquet_materialize.hpp>
#include <op/scan/parquet_metadata.hpp>
#include <op/scan/parquet_scan_core.hpp>
#include <op/scan/parquet_schema_mapping.hpp>
#include <op/scan/parquet_source_filter.hpp>
#include <op/scan/scan_utils.hpp>
#include <op/scan/sirius_gpu_scan_operator_data.hpp>
#include <op/scan/table_scan/field_mapper.hpp>
#include <op/scan/table_scan/parquet_physical_profile.hpp>
#include <scan_manager/sirius_scan_manager.hpp>
#include <transparent/read_view_registry.hpp>

// cudf
#include <cudf/ast/expressions.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column_factories.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/filling.hpp>
#include <cudf/io/datasource.hpp>
#include <cudf/io/parquet.hpp>
#include <cudf/io/parquet_schema.hpp>
#include <cudf/io/text/byte_range_info.hpp>
#include <cudf/null_mask.hpp>
#include <cudf/replace.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/strings/utilities.hpp>
#include <cudf/table/table.hpp>
#include <cudf/transform.hpp>
#include <cudf/unary.hpp>
#include <cudf/utilities/default_stream.hpp>
#include <cudf/utilities/error.hpp>
#include <cudf/utilities/memory_resource.hpp>

#include <cuda/memory_resource>
#include <cuda/std/utility>

// rmm
#include <rmm/device_buffer.hpp>
#include <rmm/error.hpp>

// cucascade
#include <cucascade/cudf/datasource.hpp>
#include <cucascade/io/io_context.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/uri_parser.hpp>
#include <cucascade/memory/error.hpp>
#include <cucascade/memory/memory_space.hpp>

// duckdb
#include <duckdb/common/exception.hpp>
#include <duckdb/common/hive_partitioning.hpp>
#include <duckdb/planner/expression/bound_conjunction_expression.hpp>
#include <duckdb/planner/expression/bound_operator_expression.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>
#include <duckdb/planner/expression_iterator.hpp>
#include <duckdb/planner/filter/conjunction_filter.hpp>

// standard library
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cstdint>
#include <exception>
#include <filesystem>
#include <iterator>
#include <memory>
#include <new>
#include <numeric>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <stop_token>
#include <string>
#include <string_view>
#include <system_error>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace sirius::op::scan {

namespace {

// Inspect the original reader exception before the task translates it for replay admission.
std::optional<lake::reason> note_declared_failure(declared_read const& declared,
                                                  std::exception_ptr error) noexcept
{
  std::optional<lake::reason> noted;
  auto const note = [&](lake::reason why) {
    if (declared.report) declared.report->note(why, lake::phase::execution);
    noted = why;
  };
  try {
    std::rethrow_exception(error);
  } catch (lake::lake_scan_error const& e) {
    if (declared.report) declared.report->note(e.reason(), e.phase());
    noted = e.reason();
  } catch (unsupported_physical_input const& e) {
    note(e.reason == verdict_reason::parquet_encryption_evidence_missing ||
             e.reason == verdict_reason::evidence_missing
           ? lake::reason::lake_missing_evidence
           : lake::reason::lake_physical_encoding);
  } catch (malformed_parquet_footer const&) {
    note(lake::reason::lake_data_corrupt);
  } catch (cucascade::io::object_changed_error const&) {
    note(lake::reason::lake_object_changed);
  } catch (cucascade::io::credential_error const&) {
    note(lake::reason::lake_credentials);
  } catch (rmm::bad_alloc const&) {
    // The executor may retry a device allocation.
  } catch (std::bad_alloc const&) {
    note(lake::reason::lake_allocation);
  } catch (cudf::logic_error const&) {
    note(lake::reason::lake_data_corrupt);
  } catch (sirius::internal_exception const&) {
    note(lake::reason::lake_internal);
  } catch (std::logic_error const&) {
    note(lake::reason::lake_internal);
  } catch (...) {
  }
  return noted;
}

template <class Base>
struct remote_allocation_error final : Base, remote_allocation {
  using Base::Base;
};

// Even a literal RMM diagnostic allocates. Construct before I/O and capture by throw:
// make_exception_ptr could save a failed copy's bad_alloc instead of the retry signal.
template <class Error, class... Args>
std::exception_ptr prepare_signal(Args&&... args)
{
  try {
    throw Error(std::forward<Args>(args)...);
  } catch (Error const&) {
    return std::current_exception();
  }
}

struct remote_read_errors {
  std::exception_ptr oom =
    prepare_signal<remote_allocation_error<rmm::out_of_memory>>("declared read out of memory");
  std::exception_ptr allocation =
    prepare_signal<remote_allocation_error<rmm::bad_alloc>>("declared read allocation failed");
  std::exception_ptr staging =
    prepare_signal<remote_allocation_error<memory::host_staging_out_of_memory>>(
      "declared read out of HOST staging memory");
  std::exception_ptr cuda_oom =
    prepare_signal<cudf::cuda_error>("declared read out of memory", cudaErrorMemoryAllocation);
  std::exception_ptr launch = prepare_signal<thrust::system_error>(
    static_cast<int>(cudaErrorLaunchOutOfResources), thrust::cuda_category(), "launch failed");
  std::exception_ptr invalid = prepare_signal<thrust::system_error>(
    static_cast<int>(cudaErrorInvalidValue), thrust::cuda_category(), "invalid launch");
  std::exception_ptr interrupt = prepare_signal<duckdb::InterruptException>();
  std::exception_ptr cancelled =
    prepare_signal<std::system_error>(std::make_error_code(std::errc::operation_canceled));
};

remote_read_errors const& remote_errors()
{
  static remote_read_errors const errors;
  return errors;
}

struct remote_device_error final : cucascade::cuda_status_error {
  explicit remote_device_error(cudaError_t status) : cuda_status_error(status, {}) {}
  char const* what() const noexcept override { return "CUDA context unavailable during a read"; }
};

// The executor can log what() before deciding whether to retry. Extract any CUDA status
// encoded in the original RMM diagnostic before dropping that diagnostic.
void propagate_remote_signal(declared_read const& declared, std::exception_ptr const& error)
{
  if (auto status = sirius::fatal_device_status(error)) throw remote_device_error(*status);
  try {
    std::rethrow_exception(error);
  } catch (declared_read_error const&) {
    throw;
  } catch (remote_allocation const&) {
    throw;
  } catch (cucascade::memory::cucascade_out_of_memory const&) {
    // The GPU reservation adaptor reports capacity or a CUDA allocation here, not an object.
    // The retry floor and pool policy need its byte counts, failure kind and pool handle.
    throw;
  } catch (memory::host_staging_out_of_memory const&) {
    std::rethrow_exception(remote_errors().staging);
  } catch (rmm::out_of_memory const&) {
    std::rethrow_exception(remote_errors().oom);
  } catch (rmm::bad_alloc const&) {
    std::rethrow_exception(remote_errors().allocation);
  } catch (std::bad_alloc const&) {
    if (declared.report)
      declared.report->note(lake::reason::lake_allocation, lake::phase::execution);
    throw std::bad_alloc{};
  } catch (sirius::unjoined_gpu_work const&) {
    throw;
  } catch (sirius::query_interrupted const&) {
    throw;
  } catch (duckdb::InterruptException const&) {
    std::rethrow_exception(remote_errors().interrupt);
  } catch (cudf::cuda_error const& e) {
    if (e.error_code() == cudaErrorMemoryAllocation)
      std::rethrow_exception(remote_errors().cuda_oom);
  } catch (thrust::system_error const& e) {
    if (e.code().category() == thrust::cuda_category()) {
      auto const status = static_cast<cudaError_t>(e.code().value());
      if (status == cudaErrorLaunchOutOfResources) std::rethrow_exception(remote_errors().launch);
      if (status == cudaErrorInvalidValue) std::rethrow_exception(remote_errors().invalid);
    }
  } catch (std::system_error const& e) {
    if (e.code() == std::errc::operation_canceled)
      std::rethrow_exception(remote_errors().cancelled);
  } catch (...) {
  }
}

[[noreturn]] void report_remote_failure(declared_read const& declared,
                                        std::exception_ptr const& error,
                                        lake::reason fallback,
                                        std::optional<transparent::late_failure_cause> cause = {})
{
  auto const noted = note_declared_failure(declared, error);
  if (!noted && declared.report) declared.report->note(fallback, lake::phase::execution);
  auto const reason = noted.value_or(fallback);
  if (!cause) cause = transparent::typed_late_failure_cause(error);
  log::log_noexcept([&] {
    SIRIUS_LOG_ERROR("[parquet_gpu_ingestible] a read of a declared file of a store failed: {}",
                     lake::reason_name(reason));
  });
  throw declared_read_error(reason, "a read of a declared file of a store failed", cause);
}

[[noreturn]] void leave_remote_read(declared_read const& declared,
                                    std::exception_ptr const& error,
                                    std::optional<transparent::late_failure_cause> cause = {})
{
  propagate_remote_signal(declared, error);
  report_remote_failure(declared, error, lake::reason::lake_executor, cause);
}

[[noreturn]] void refuse_declared_file(lake::reason why, std::size_t index, std::string_view what)
{
  std::string detail;
  try {
    detail.append("declared file ").append(std::to_string(index)).append(": ").append(what);
  } catch (...) {
    detail.clear();
  }
  throw lake::lake_scan_error(why, lake::phase::execution, detail);
}

class either_stop {
 public:
  either_stop(std::stop_token first, std::stop_token second)
    : _first(std::move(first), request{&_source}), _second(std::move(second), request{&_source})
  {
  }
  [[nodiscard]] std::stop_token token() const noexcept { return _source.get_token(); }

 private:
  struct request {
    std::stop_source* source;
    void operator()() const noexcept { source->request_stop(); }
  };
  std::stop_source _source;  // before the callbacks: a token that is stopped already calls at once
  std::stop_callback<request> _first;
  std::stop_callback<request> _second;
};

std::uint64_t next_verified_open() noexcept
{
  static std::atomic<std::uint64_t> next{1};
  return next.fetch_add(1, std::memory_order_relaxed);
}

}  // namespace

void prepare_remote_read_errors() { (void)remote_errors(); }

void declared_read::check_stop() const
{
  if (!stop.stop_requested()) return;
  if (report) report->note(lake::reason::lake_cancelled, lake::phase::execution);
  throw lake::lake_scan_error(
    lake::reason::lake_cancelled, lake::phase::execution, "the caller stopped the scan");
}

std::shared_ptr<cucascade::io::datasource> open_declared_file(
  declared_read const& declared,
  std::size_t index,
  std::string_view path,
  absl::FunctionRef<std::shared_ptr<cucascade::io::datasource>()> open,
  std::stop_token task_stop)
{
  auto const location   = declared.location_of(index);
  bool const remote     = !declared.endpoint_of(index).empty();
  auto* const observer  = declared.observer.get();
  auto const check_stop = [&] {
    if (task_stop.stop_requested())
      throw std::system_error(std::make_error_code(std::errc::operation_canceled));
    declared.check_stop();
  };
  check_stop();
  if (remote) prepare_remote_read_errors();
  if (observer && observer->before_open) {
    auto const selected = declared.selected ? declared.selected->of(path) : std::nullopt;
    observer->before_open(location, selected ? std::string_view(*selected) : std::string_view{});
  }
  std::shared_ptr<cucascade::io::datasource> source;
  std::exception_ptr failure;
  check_stop();
  if (observer) {
    observer->open_attempts.fetch_add(1, std::memory_order_relaxed);
    if (remote) observer->stat_attempts.fetch_add(1, std::memory_order_relaxed);
  }
  try {
    source = open();
  } catch (...) {
    if (!remote) throw;
    failure = std::current_exception();
  }
  if (observer && observer->after_open_issued) {
    try {
      observer->after_open_issued(location);
    } catch (...) {
      // A diagnostic cannot replace the result of an issued open.
    }
  }
  // A stop during the call can veto an ordinary result, not erase a device or retry signal.
  if (failure) propagate_remote_signal(declared, failure);
  check_stop();
  if (failure) report_remote_failure(declared, failure, lake::reason::lake_io);
  if (!source || source->size() != declared.file_bytes.at(index)) {
    refuse_declared_file(
      lake::reason::lake_object_size, index, "the file does not have its declared size");
  }
  auto const tag     = declared.strong_tag_of(index);
  auto const& object = source->get_io_object();
  if (!tag.empty() && (!object.validation_tag_is_strong() || object.validation_tag() != tag)) {
    refuse_declared_file(
      lake::reason::lake_object_version, index, "the object does not have its declared version");
  }
  if (observer) {
    auto const handle = next_verified_open();
    if (observer->after_verified_open) observer->after_verified_open(location, handle);
    if (remote && object.validation_tag_is_strong() && observer->before_conditional_read) {
      check_stop();
      observer->before_conditional_read(location, handle);
    }
  }
  check_stop();
  return source;
}

namespace {

/// True when @p expr contains an IS NULL / IS NOT NULL predicate anywhere.
///
/// cuDF's row-group statistics filter rewrites every column reference into that
/// row group's (min, max) pair. A null test has no min/max analogue — only
/// null_count answers it — and handing one to filter_row_groups_with_stats
/// faults rather than merely mis-pruning.
///
/// IS NOT NULL counts: it lowers to IS_NULL + NOT in the cuDF AST, and
/// convert_table_filters_to_expression only drops it when it is a column's
/// top-level filter, so one nested in a conjunction still reaches here.
bool expression_has_null_predicate(duckdb::Expression const& expr)
{
  auto const expr_type = expr.GetExpressionType();
  if (expr_type == duckdb::ExpressionType::OPERATOR_IS_NULL ||
      expr_type == duckdb::ExpressionType::OPERATOR_IS_NOT_NULL) {
    return true;
  }
  bool found = false;
  duckdb::ExpressionIterator::EnumerateChildren(expr, [&found](duckdb::Expression const& child) {
    if (!found) { found = expression_has_null_predicate(child); }
  });
  return found;
}

/// Null-count statistics are defined for a physical input column only.  Keep
/// computed operands (for example `lower(col) IS NULL`) on the residual path.
bool is_bare_input_column_null_predicate(duckdb::Expression const& expr)
{
  auto const type = expr.GetExpressionType();
  if (type != duckdb::ExpressionType::OPERATOR_IS_NULL &&
      type != duckdb::ExpressionType::OPERATOR_IS_NOT_NULL) {
    return false;
  }
  auto const& op       = expr.Cast<duckdb::BoundOperatorExpression>();
  auto const& children = op.GetChildren();
  return children.size() == 1 &&
         children.front()->GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF;
}

/// True when @p expr cannot be handed to cuDF's row-group statistics filter as
/// a predicate in its own right.
///
/// Two shapes fault there, both because the stats rewrite replaces each column
/// reference with that row group's (min, max) pair:
///
///   - a null test, which has no min/max analogue (only null_count answers it);
///   - a BARE column reference used directly as the predicate, e.g.
///     `WHERE flag` on a BOOLEAN column, where the rewrite leaves a pair of
///     stats columns with no comparison to evaluate over them.
///
/// The bare-reference case is only unsafe when the reference IS the predicate.
/// `WHERE flag AND v > 5000` prunes fine, as do `NOT flag`, IN and BETWEEN, so
/// this deliberately does not recurse — over-rejecting would forfeit pruning
/// that demonstrably works.
bool is_unsafe_for_stats_filter(duckdb::Expression const& expr)
{
  return expr.GetExpressionType() == duckdb::ExpressionType::BOUND_REF ||
         expression_has_null_predicate(expr);
}

// Virtual batch slots follow the physical columns and have no footer name or statistics.
// Drop a whole conjunct if any branch references one, including under OR.
bool references_virtual_batch_column(duckdb::Expression const& expr, std::size_t physical_columns)
{
  if (expr.GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF) {
    return expr.Cast<duckdb::BoundReferenceExpression>().Index() >= physical_columns;
  }
  bool found = false;
  duckdb::ExpressionIterator::EnumerateChildren(expr, [&](duckdb::Expression const& child) {
    if (!found) found = references_virtual_batch_column(child, physical_columns);
  });
  return found;
}

// Check the full static predicate: early selection must neither raise errors on
// deleted rows nor suppress errors from a residual on surviving rows it excludes.
bool safe_before_file_visibility(duckdb::Expression const& expression)
{
  using type = duckdb::ExpressionType;
  switch (expression.GetExpressionType()) {
    case type::BOUND_REF:
    case type::VALUE_CONSTANT: return true;
    case type::COMPARE_EQUAL:
    case type::COMPARE_NOTEQUAL:
    case type::COMPARE_LESSTHAN:
    case type::COMPARE_GREATERTHAN:
    case type::COMPARE_LESSTHANOREQUALTO:
    case type::COMPARE_GREATERTHANOREQUALTO:
    case type::OPERATOR_IS_NULL:
    case type::OPERATOR_IS_NOT_NULL:
    case type::CONJUNCTION_AND:
    case type::CONJUNCTION_OR: break;
    default: return false;
  }
  bool safe = true;
  duckdb::ExpressionIterator::EnumerateChildren(
    expression, [&](auto const& child) { safe &= safe_before_file_visibility(child); });
  return safe;
}

void top_level_conjuncts(duckdb::Expression const& expression,
                         std::vector<duckdb::Expression const*>& result)
{
  if (expression.GetExpressionType() == duckdb::ExpressionType::CONJUNCTION_AND) {
    for (auto const& child : expression.Cast<duckdb::BoundConjunctionExpression>().GetChildren())
      top_level_conjuncts(*child, result);
  } else {
    result.push_back(&expression);
  }
}

/// @p expr minus every top-level AND conjunct for which @p is_dropped holds;
/// nullptr when none survive. A non-AND @p expr is a single conjunct.
///
/// Sound because pruning on part of a conjunction can only keep extra row
/// groups, never drop wanted ones: nothing failing `id > 3000` can satisfy
/// `v IS NULL AND id > 3000`. The caller must still apply the full predicate
/// post-decode.
///
/// Only the top level is split: a compound conjunct (an OR, or a nested AND)
/// for which @p is_dropped holds is dropped whole. Conservative, not wrong.
template <typename Predicate>
duckdb::unique_ptr<duckdb::Expression> conjuncts_without(duckdb::Expression const& expr,
                                                         Predicate is_dropped)
{
  if (expr.GetExpressionType() != duckdb::ExpressionType::CONJUNCTION_AND) {
    return is_dropped(expr) ? nullptr : expr.Copy();
  }

  auto const& conjunction = expr.Cast<duckdb::BoundConjunctionExpression>();
  duckdb::vector<duckdb::unique_ptr<duckdb::Expression>> kept;
  for (auto const& child : conjunction.GetChildren()) {
    if (!is_dropped(*child)) { kept.push_back(child->Copy()); }
  }
  if (kept.empty()) { return nullptr; }
  if (kept.size() == 1) { return std::move(kept[0]); }

  auto out =
    duckdb::make_uniq<duckdb::BoundConjunctionExpression>(duckdb::ExpressionType::CONJUNCTION_AND);
  for (auto& child : kept) {
    out->GetChildrenMutable().push_back(std::move(child));
  }
  return out;
}

/// Every `<col> IS [NOT] NULL` filter usable for null_count row-group pruning.
///
/// Read from the TableFilterSet rather than from the converted expression,
/// because convert_table_filters_to_expression DROPS a column's top-level
/// IS_NOT_NULL before building the expression. Collecting downstream of that
/// would leave the ordinary `WHERE v IS NOT NULL` with no pruning at all, which
/// is the common form of the predicate.
///
/// Both a top-level filter and one nested in a conjunction qualify. A
/// conjunction is an AND of per-column filters, so each null test in it must
/// hold independently -- unlike an OR, where the other branch could still
/// match, so those are not collected.
std::vector<null_prune_predicate> collect_null_prune_predicates(
  duckdb::TableFilterSet const& filters,
  duckdb::vector<duckdb::ColumnIndex> const& column_ids,
  std::vector<std::optional<std::size_t>> const& batch_position_by_column_id,
  std::unordered_set<std::size_t> const& skip_primary_indices)
{
  std::vector<null_prune_predicate> out;

  auto classify = [](duckdb::TableFilterType type) -> std::optional<bool> {
    if (type == duckdb::TableFilterType::LEGACY_IS_NULL) { return true; }
    if (type == duckdb::TableFilterType::LEGACY_IS_NOT_NULL) { return false; }
    return std::nullopt;
  };

  for (auto const& entry : filters) {
    auto const column_index = entry.GetIndex();
    auto const& filter      = entry.Filter();
    if (column_index >= column_ids.size() || column_ids[column_index].IsVirtualColumn()) {
      continue;
    }
    // A partition column has no statistics in the file to prune on, and a
    // column that is not in the batch cannot be pruned by — both are simply
    // skipped here, unlike a conjunct that has to be evaluated.
    auto const column = sirius::op::resolve_filtered_column(
      column_index, column_ids, batch_position_by_column_id, skip_primary_indices);
    if (column.status != sirius::op::filter_column_status::usable) { continue; }
    auto const index = static_cast<duckdb::idx_t>(column.batch_position);

    std::optional<bool> expects_null = classify(filter.filter_type);
    if (!expects_null && filter.filter_type == duckdb::TableFilterType::EXPRESSION_FILTER) {
      auto const& expression_filter = filter.Cast<duckdb::ExpressionFilter>();
      switch (expression_filter.expr->GetExpressionType()) {
        case duckdb::ExpressionType::OPERATOR_IS_NULL:
          if (is_bare_input_column_null_predicate(*expression_filter.expr)) expects_null = true;
          break;
        case duckdb::ExpressionType::OPERATOR_IS_NOT_NULL:
          if (is_bare_input_column_null_predicate(*expression_filter.expr)) expects_null = false;
          break;
        default: break;
      }
    }
    if (expects_null) {
      out.push_back(null_prune_predicate{index, *expects_null});
    } else if (filter.filter_type == duckdb::TableFilterType::LEGACY_CONJUNCTION_AND) {
      for (auto const& child : filter.Cast<duckdb::LegacyConjunctionAndFilter>().child_filters) {
        if (auto nested = classify(child->filter_type)) {
          out.push_back(null_prune_predicate{index, *nested});
        }
      }
    }
  }
  return out;
}

bool has_uri_scheme(std::string const& p) { return p.find("://") != std::string::npos; }

// Strip a leading, case-insensitive "file://" scheme, if present.
std::string strip_file_uri(std::string const& p)
{
  static constexpr std::string_view kFile = "file://";
  if (p.size() > kFile.size()) {
    bool is_file_uri = true;
    for (std::size_t i = 0; i < kFile.size(); ++i) {
      if (std::tolower(static_cast<unsigned char>(p[i])) != static_cast<unsigned char>(kFile[i])) {
        is_file_uri = false;
        break;
      }
    }
    if (is_file_uri) { return p.substr(kFile.size()); }
  }
  return p;
}

std::vector<std::vector<cudf::io::text::byte_range_info>> slice_column_chunk_ranges(
  std::span<row_group_slice const> slices,
  std::shared_ptr<cudf::io::parquet_reader_options const> const& reader_options,
  column_chunk_range_cache& cache);
std::vector<scan_info::fadvise_entry> parquet_fadvise_entries(
  std::span<row_group_slice const> slices,
  std::span<std::vector<cudf::io::text::byte_range_info> const> per_slice_ranges);

/// The row groups of @p slice that the key ranges of @p columns leave (key_range_pruning.hpp). A
/// slice with no footer, no row group or no range to test is left whole. @p read_names and
/// @p column_count say how the read binds its columns: the reader's names, and how many columns
/// the scan's plan takes from it.
key_range_selection row_groups_left(row_group_slice const& slice,
                                    std::span<key_range_column const> columns,
                                    std::optional<std::vector<std::string>> const& read_names,
                                    std::size_t column_count)
{
  if (columns.empty() || slice.row_group_indices.empty() || !slice.file_metadata) {
    return {.row_groups = slice.row_group_indices};
  }
  return row_groups_within_key_ranges(
    *slice.file_metadata, slice.row_group_indices, columns, read_names, column_count);
}

/// What a plain read of a split takes once key ranges have ruled row groups out.
struct key_range_read {
  std::vector<parquet_source> sources;
  std::vector<std::size_t> slices;  ///< `sources[i]` reads `split.rg_slices[slices[i]]`
  std::size_t planned = 0;          ///< Row groups the split was planned with
  std::size_t tested  = 0;          ///< Those whose footer bounds were compared with a range
  std::size_t skipped = 0;          ///< Those a range ruled out

  /// Whether no row group is left to read. The read then only builds the empty table.
  [[nodiscard]] bool nothing_left() const noexcept
  {
    return !sources.empty() && std::ranges::all_of(sources, [](parquet_source const& source) {
      return source.row_group_indices.empty();
    });
  }
};

/// The files and row groups of @p split a plain read takes: all of them, less the row groups
/// that @p columns rule out. A file with none left is not read. When that leaves no file, the
/// first one stays with no row group, for the layout of the empty table (as in the coalescer's
/// all-pruned fallback).
key_range_read sources_left_by_key_ranges(parquet_split_info const& split,
                                          std::span<key_range_column const> columns,
                                          std::optional<std::vector<std::string>> const& read_names,
                                          std::size_t column_count)
{
  key_range_read read;
  for (std::size_t i = 0; i < split.rg_slices.size(); ++i) {
    auto const& slice  = split.rg_slices[i];
    auto const planned = slice.row_group_indices.size();
    auto selection     = row_groups_left(slice, columns, read_names, column_count);
    read.planned += planned;
    read.tested += selection.compared;
    read.skipped += planned - selection.row_groups.size();
    if (planned != 0 && selection.row_groups.empty()) { continue; }
    read.sources.push_back(
      {slice.datasource, slice.file_metadata, std::move(selection.row_groups)});
    read.slices.push_back(i);
  }
  if (read.sources.empty() && !split.rg_slices.empty()) {
    auto const& slice = split.rg_slices.front();
    read.sources.push_back({slice.datasource, slice.file_metadata, {}});
    read.slices.push_back(0);
  }
  return read;
}

//===----------------------------------------------------------------------===//
// parquet_batch_coalescer
//===----------------------------------------------------------------------===//
/**
 * @brief Coalesces per-file metadata units into data-batch splits.
 *
 * Receives one @c parquet_file_scan_info per file (each already pruned and
 * byte-accounted by the metadata-scan task) and accumulates their row groups
 * into @c parquet_split_info batches sized to @c approximate_batch_size. A
 * single large file spans multiple splits (each with its own row_group_slice),
 * and several small files bundle into one split. Bundling across files is only
 * safe when they share hive-partition values and the same pushdown decision, so
 * a mismatch on either forces a flush.
 */
class parquet_batch_coalescer : public batch_coalescer {
 public:
  bool asynchronous_preparation() const noexcept override { return true; }
  parquet_batch_coalescer(std::size_t cap,
                          std::shared_ptr<cudf::io::parquet_reader_options> reader_options,
                          std::shared_ptr<scan_plan const> plan,
                          scan_contract_id contract_id,
                          std::shared_ptr<physical_check_counters> counters,
                          parquet_source_kind source_kind,
                          parquet_read_mode read_mode,
                          std::shared_ptr<sirius::op::sirius_dynamic_filter_set> dynamic_filters,
                          bool skips_by_key_range,
                          std::vector<sirius::logical_type> returned_types,
                          std::stop_token caller_stop)
    : _cap(cap),
      _read_mode(read_mode),
      _source_kind(source_kind),
      _reader_options(std::move(reader_options)),
      _plan(std::move(plan)),
      _needs_assembly(needs_output_assembly(*_plan)),
      _contract_id(contract_id),
      _counters(std::move(counters)),
      _dynamic_filters(std::move(dynamic_filters)),
      _skips_by_key_range(skips_by_key_range),
      _returned_types(std::move(returned_types)),
      _caller_stop(std::move(caller_stop))
  {
  }

  std::size_t target_batch_bytes() const noexcept override { return _cap; }

  std::size_t retained_bytes() const noexcept override
  {
    // A no-delete split needs only its virtual columns, even if another split
    // of the same file needs hidden positions. Preparation accounting is kept
    // separately in the unchanged slice charges.
    return _contains_position_deletes ? _acc_working_bytes : _acc_unfiltered_working_bytes;
  }

  std::vector<std::unique_ptr<scan_info>> push(std::unique_ptr<scan_info> info) override
  {
    std::vector<std::unique_ptr<scan_info>> out;
    if (!info) return out;
    size_t cursor = 0;
    for (;;) {
      auto step = advance(*info, cursor, std::numeric_limits<size_t>::max());
      if (step.batch) out.push_back(std::move(step.batch));
      if (step.finished) return out;
    }
  }
  std::unique_ptr<scan_info> partial_emit() override
  {
    if (_slices.empty()) return {};
    return emit_current();
  }
  cursor_step advance(scan_info& input, size_t& cursor, size_t quantum) override
  {
    auto* file = dynamic_cast<parquet_file_scan_info*>(&input);
    if (file == nullptr) { return {nullptr, true}; }

    // Reject invalid ownership or coverage before recording a fallback or flushing pending work.
    if (file->contract_id() != _contract_id) {
      throw transparent::classified_execution_error(
        transparent::late_failure_cause::certificate,
        "parquet file contract does not match coalescer contract");
    }
    if (file->certificates().size() != 1 || file->dependencies().size() != 1) {
      throw transparent::classified_execution_error(
        transparent::late_failure_cause::certificate,
        "parquet file requires one certificate and dependency");
    }

    // Remember the first stats-pruned file. If every file has no surviving row
    // groups, flush() preserves its schema in a typed empty input for downstream
    // operators, including ungrouped aggregates that must emit their identities.
    if (file->row_groups.empty() && !_empty_split_fallback) {
      _empty_split_fallback = fallback_file{
        file->file_metadata,
        file->file_path,
        file->datasource ? std::shared_ptr<cucascade::io::datasource>(file->datasource->duplicate())
                         : std::shared_ptr<cucascade::io::datasource>{},
        file->partition_values,
        file->disable_filter_pushdown,
        file->requires_row_positions,
        file->reader_options,
        file->field_mapping,
        file->file_index,
        std::vector<split_materializer_certificate>(file->certificates().begin(),
                                                    file->certificates().end()),
        std::vector<split_dependencies>(file->dependencies().begin(), file->dependencies().end())};
    }

    // A pruned file supplies an EOS fallback, but cannot change a live batch or its deadline.
    if (file->row_groups.empty()) return {nullptr, true};

    bool const schema_changed =
      !file->row_groups.empty() && !_slices.empty() &&
      (_run_original_schema != file->original_schema || _run_arrow_schema != file->arrow_schema);
    bool const mapping_changed =
      !_slices.empty() &&
      ((_run_mapping && file->field_mapping) ? !_run_mapping->compatible_with(*file->field_mapping)
                                             : _run_mapping != file->field_mapping);
    // Plain virtual scans may choose the same replacement carrier independently
    // for several files. These options all copy the same plan-level defaults and
    // differ only in projection; pointer identity is not reader incompatibility.
    bool const same_virtual_projection =
      _source_kind == parquet_source_kind::PLAIN_PARQUET && _plan->has_user_virtual_columns() &&
      !_run_mapping && !file->field_mapping && _run_reader_options && file->reader_options &&
      _run_reader_options->get_column_names() == file->reader_options->get_column_names() &&
      _run_reader_options->get_column_indices() == file->reader_options->get_column_indices();
    if (!_slices.empty() &&
        (schema_changed || _partition_values != file->partition_values ||
         _disable_pushdown != file->disable_filter_pushdown ||
         _requires_row_positions != file->requires_row_positions ||
         _run_visibility_class != file->visibility_class ||
         // The reader takes a file that stores row lineage alone. A control quantum continues
         // the same file, so only a new input cuts here.
         (cursor == 0 && (_run_stores_row_lineage || file->stores_row_lineage)) ||
         (_run_reader_options != file->reader_options && !same_virtual_projection) ||
         mapping_changed)) {
      auto batch = emit_current();
      if (schema_changed && _counters)
        _counters->split_flushed_for_schema.fetch_add(1, std::memory_order_relaxed);
      return {std::move(batch), false};
    }
    if (!file->row_groups.empty()) {
      _run_original_schema = file->original_schema;
      _run_arrow_schema    = file->arrow_schema;
    }
    _run_reader_options     = file->reader_options;
    _run_mapping            = file->field_mapping;
    _partition_values       = file->partition_values;
    _disable_pushdown       = file->disable_filter_pushdown;
    _requires_row_positions = file->requires_row_positions;
    _run_visibility_class   = file->visibility_class;
    _run_stores_row_lineage = file->stores_row_lineage;

    std::vector<cudf::size_type> cur_rgs;
    std::size_t cur_output             = 0;
    std::size_t cur_working            = 0;
    std::size_t cur_comp               = 0;
    std::size_t cur_unfiltered_working = 0;
    int64_t cur_rows                   = 0;
    auto const continuing_input        = cursor != 0;
    auto seal_file                     = [&]() {
      if (cur_rgs.empty()) { return; }
      // A file's row groups can span multiple splits, each sealed into its own
      // slice. fadvise stores a per-scan prefetch handle on the datasource, so
      // each slice gets its own datasource (sharing the io_object) — otherwise
      // a later split's fadvise would stomp an earlier one's handle.
      // A control quantum is not a batch boundary. Extend this input's prior slice,
      // preserving the legacy reader/certificate shape until a real cap/deadline flush.
      bool const continuation = continuing_input && !_slices.empty() &&
                                _slices.back().file_index == file->file_index &&
                                _slices.back().file_path == file->file_path &&
                                _slices.back().file_metadata == file->file_metadata;
      if (continuation) {
        auto& slice = _slices.back();
        slice.row_group_indices.insert(
          slice.row_group_indices.end(), cur_rgs.begin(), cur_rgs.end());
        slice.estimated_output_bytes =
          memory::saturating_add(slice.estimated_output_bytes, cur_output);
        slice.estimated_decode_working_bytes =
          memory::saturating_add(slice.estimated_decode_working_bytes, cur_working);
        slice.reserved_compressed_bytes =
          memory::saturating_add(slice.reserved_compressed_bytes, cur_comp);
      } else {
        auto slice_ds =
          file->datasource
                                ? std::shared_ptr<cucascade::io::datasource>(file->datasource->duplicate())
                                : std::shared_ptr<cucascade::io::datasource>{};
        _slices.emplace_back(file->file_metadata,
                             file->file_path,
                             std::move(cur_rgs),
                             cur_output,
                             cur_working,
                             cur_comp,
                             std::move(slice_ds),
                             file->file_index);
        auto certificate     = file->certificates().front();
        certificate.split_id = _next_split_id++;
        _certificates.push_back(std::move(certificate));
        _dependencies.push_back(file->dependencies().front());
      }
      _produced_any      = true;
      _acc_working_bytes = memory::saturating_add(_acc_working_bytes, cur_working);
      _acc_unfiltered_working_bytes =
        memory::saturating_add(_acc_unfiltered_working_bytes, cur_unfiltered_working);
      _acc_rows += cur_rows;
      cur_rgs.clear();
      cur_output             = 0;
      cur_working            = 0;
      cur_comp               = 0;
      cur_unfiltered_working = 0;
      cur_rows               = 0;
    };

    // cuDF tables are limited to cudf::size_type (int32_t) rows per call.
    static constexpr int64_t cudf_max_rows = std::numeric_limits<cudf::size_type>::max();

    size_t processed = 0;
    for (; cursor < file->row_groups.size() && processed < quantum; ++cursor, ++processed) {
      auto const& rg = file->row_groups[cursor];
      bool const prospective_positions =
        _contains_position_deletes || (file->requires_row_positions && rg.requires_row_positions);
      auto const prospective_working =
        prospective_positions
          ? memory::saturating_add(memory::saturating_add(_acc_working_bytes, cur_working),
                                   rg.decode_working_bytes)
          : memory::saturating_add(
              memory::saturating_add(_acc_unfiltered_working_bytes, cur_unfiltered_working),
              rg.unfiltered_working_bytes.value_or(rg.decode_working_bytes));
      bool const byte_cap_hit =
        (!_slices.empty() || !cur_rgs.empty()) && _cap > 0 && prospective_working > _cap;
      bool const row_cap_hit = (!_slices.empty() || !cur_rgs.empty()) &&
                               _acc_rows + cur_rows + rg.num_rows > cudf_max_rows;
      if (byte_cap_hit || row_cap_hit) {
        seal_file();
        return {emit_current(), false};
      }
      note_retained();
      _contains_position_deletes = prospective_positions;
      cur_output                 = memory::saturating_add(cur_output, rg.output_bytes);
      cur_working                = memory::saturating_add(cur_working, rg.decode_working_bytes);
      cur_unfiltered_working     = memory::saturating_add(
        cur_unfiltered_working, rg.unfiltered_working_bytes.value_or(rg.decode_working_bytes));
      cur_comp = memory::saturating_add(cur_comp, rg.compressed_bytes);
      _static_reader_filter_ready &= file->static_reader_filter_ready;
      cur_rgs.push_back(rg.index);
      cur_rows += rg.num_rows;
    }
    seal_file();
    return {nullptr, cursor == file->row_groups.size()};
  }

  std::vector<std::unique_ptr<scan_info>> flush() override
  {
    std::vector<std::unique_ptr<scan_info>> out;
    if (!_slices.empty()) { out.push_back(emit_current()); }
    // Every file was stats-pruned to zero row groups: emit exactly one split
    // with a single zero-row-group slice so the scan still creates one task
    // (materialize_metadata_to_table short-circuits it to a schema-correct
    // empty table). Partial prunes never reach here — any surviving slice sets
    // _produced_any. File-level source pruning takes a separate path: it never
    // supplies a file here and the planner lowers it to a typed empty GPU_VALUES.
    if (!_produced_any && _empty_split_fallback) {
      _slices.emplace_back(_empty_split_fallback->file_metadata,
                           _empty_split_fallback->file_path,
                           std::vector<cudf::size_type>{},
                           /*estimated_output_bytes=*/0,
                           /*estimated_decode_working_bytes=*/0,
                           /*reserved_compressed_bytes=*/0,
                           _empty_split_fallback->datasource,
                           _empty_split_fallback->file_index);
      _partition_values       = _empty_split_fallback->partition_values;
      _disable_pushdown       = _empty_split_fallback->disable_filter_pushdown;
      _requires_row_positions = _empty_split_fallback->requires_row_positions;
      _run_reader_options     = _empty_split_fallback->reader_options;
      _run_mapping            = _empty_split_fallback->field_mapping;
      _certificates           = _empty_split_fallback->certificates;
      _dependencies           = _empty_split_fallback->dependencies;
      for (auto& certificate : _certificates) {
        certificate.split_id = _next_split_id++;
      }
      _produced_any = true;
      out.push_back(emit_current());
    }
    return out;
  }

 private:
  /// The byte ranges of the current slices less the row groups that a key range already published
  /// rules out, one vector per slice; nullopt when nothing is ruled out.
  ///
  /// Read-ahead fetches what a split's hints name, so hints made from @p planned alone have it
  /// read the very row groups the decode is about to skip. The decode makes the same choice again
  /// before it reads, with whatever was published since.
  std::optional<std::vector<std::vector<cudf::io::text::byte_range_info>>>
  ranges_left_by_key_ranges(std::shared_ptr<cudf::io::parquet_reader_options> const& reader_options,
                            std::span<std::vector<cudf::io::text::byte_range_info> const> planned)
  {
    std::optional<std::vector<std::vector<cudf::io::text::byte_range_info>>> left;
    if (!_skips_by_key_range || !_dynamic_filters || !_dynamic_filters->has_filters()) {
      return left;
    }
    auto const columns = key_range_columns(_dynamic_filters->snapshot(), *_plan, _returned_types);
    for (std::size_t i = 0; i < _slices.size(); ++i) {
      auto const& slice = _slices[i];
      auto const kept =
        row_groups_left(
          slice, columns, reader_options->get_column_names(), _plan->data_columns.size())
          .row_groups;
      if (kept.size() == slice.row_group_indices.size()) { continue; }
      if (!left.has_value()) { left.emplace(planned.begin(), planned.end()); }
      (*left)[i] = _ranges_cache.ranges(slice.file_metadata, reader_options, kept);
    }
    return left;
  }

  std::unique_ptr<scan_info> emit_current()
  {
    auto reader_options = _run_reader_options ? _run_reader_options : _reader_options;
    auto per_slice_ranges =
      _read_mode == parquet_read_mode::METADATA_ONLY
        ? std::vector<std::vector<cudf::io::text::byte_range_info>>(_slices.size())
        : slice_column_chunk_ranges(_slices, reader_options, _ranges_cache);
    auto const unskipped = ranges_left_by_key_ranges(reader_options, per_slice_ranges);
    auto hints =
      parquet_fadvise_entries(_slices, unskipped.has_value() ? *unskipped : per_slice_ranges);
    auto split            = std::make_unique<parquet_split_info>(std::move(hints), _caller_stop);
    split->rg_slices      = std::move(_slices);
    split->reader_options = std::move(reader_options);
    split->field_mapping  = _run_mapping;
    split->set_column_chunk_byte_ranges(std::move(per_slice_ranges));
    split->plan                       = _plan;
    split->source_kind                = _source_kind;
    split->read_mode                  = _read_mode;
    split->disable_filter_pushdown    = _disable_pushdown;
    split->requires_row_positions     = _contains_position_deletes;
    split->unfiltered_working_bytes   = _acc_unfiltered_working_bytes;
    split->static_reader_filter_ready = _static_reader_filter_ready;
    if (split->requires_row_positions && _dynamic_filters) {
      auto snapshot = _dynamic_filters->snapshot();
      if (!snapshot.empty())
        split->position_filter_snapshot =
          std::make_shared<sirius::op::dynamic_filter_snapshot const>(std::move(snapshot));
    }
    split->needs_assembly   = _needs_assembly;
    split->partition_values = _partition_values;
    split->set_contract_payload(_contract_id, std::move(_certificates), std::move(_dependencies));
    _slices.clear();
    _certificates.clear();
    _dependencies.clear();
    _acc_working_bytes            = 0;
    _acc_rows                     = 0;
    _acc_unfiltered_working_bytes = 0;
    _contains_position_deletes    = false;
    _static_reader_filter_ready   = true;
    clear_retained();
    return split;
  }

  const std::size_t _cap;
  const parquet_read_mode _read_mode;
  const parquet_source_kind _source_kind;
  std::shared_ptr<cudf::io::parquet_reader_options> _reader_options;
  std::shared_ptr<scan_plan const> _plan;
  const bool _needs_assembly;
  const scan_contract_id _contract_id;
  std::shared_ptr<physical_check_counters> _counters;
  std::shared_ptr<sirius::op::sirius_dynamic_filter_set> _dynamic_filters;
  /// Whether the scan's reads leave out row groups a key range rules out (see the scan core).
  const bool _skips_by_key_range;
  /// The scan's DuckDB schema, which says what type a filtered column is read as.
  std::vector<sirius::logical_type> _returned_types;
  // A split can still be queued for readahead after its metadata task has finished.
  std::stop_token _caller_stop;
  std::vector<uint8_t> _run_original_schema;
  std::string _run_arrow_schema;

  std::vector<row_group_slice> _slices;
  std::vector<split_materializer_certificate> _certificates;
  std::vector<split_dependencies> _dependencies;
  uint64_t _next_split_id                   = 1;
  std::size_t _acc_working_bytes            = 0;
  int64_t _acc_rows                         = 0;
  std::size_t _acc_unfiltered_working_bytes = 0;
  bool _static_reader_filter_ready          = true;
  std::vector<std::string> _partition_values;
  bool _disable_pushdown          = false;
  bool _requires_row_positions    = false;
  bool _contains_position_deletes = false;
  /// Visibility class of the current run; a file with another one starts a new batch.
  std::shared_ptr<void const> _run_visibility_class;
  bool _run_stores_row_lineage = false;
  /// Reader options of the current run. Projected and natural reads cannot share
  /// a split.
  std::shared_ptr<cudf::io::parquet_reader_options> _run_reader_options;
  std::shared_ptr<field_id_mapping const> _run_mapping;
  column_chunk_range_cache _ranges_cache;

  /// First fully-pruned file, kept as the source for flush()'s empty-split
  /// fallback when the whole scan produced no slice.
  struct fallback_file {
    std::shared_ptr<cudf::io::parquet::FileMetaData const> file_metadata;
    std::string file_path;
    std::shared_ptr<cucascade::io::datasource> datasource;
    std::vector<std::string> partition_values;
    bool disable_filter_pushdown;
    bool requires_row_positions;
    std::shared_ptr<cudf::io::parquet_reader_options> reader_options;
    std::shared_ptr<field_id_mapping const> field_mapping;
    std::size_t file_index;
    std::vector<split_materializer_certificate> certificates;
    std::vector<split_dependencies> dependencies;
  };
  std::optional<fallback_file> _empty_split_fallback;
  bool _produced_any = false;
};

/// @ref column_chunk_ranges for every slice of a batch, in slice order.
///
/// Kept parallel to the slices (rather than dropping the empties the way the
/// fadvise hints do) because materialization indexes it by slice: the hybrid
/// scan hands cuDF one chunk-data span per range, in exactly the order the
/// reader enumerated them.
std::vector<std::vector<cudf::io::text::byte_range_info>> slice_column_chunk_ranges(
  std::span<row_group_slice const> slices,
  std::shared_ptr<cudf::io::parquet_reader_options const> const& reader_options,
  column_chunk_range_cache& cache)
{
  std::vector<std::vector<cudf::io::text::byte_range_info>> per_slice(slices.size());
  for (std::size_t i = 0; i < slices.size(); ++i) {
    if (!slices[i].file_metadata) { continue; }
    per_slice[i] =
      cache.ranges(slices[i].file_metadata, reader_options, slices[i].row_group_indices);
  }
  return per_slice;
}

std::vector<scan_info::fadvise_entry> parquet_fadvise_entries(
  std::span<row_group_slice const> slices,
  std::span<std::vector<cudf::io::text::byte_range_info> const> per_slice_ranges)
{
  std::vector<scan_info::fadvise_entry> entries;
  entries.reserve(slices.size());
  for (std::size_t i = 0; i < slices.size(); ++i) {
    if (!slices[i].datasource || per_slice_ranges[i].empty()) { continue; }
    entries.push_back({slices[i].datasource, per_slice_ranges[i]});
  }
  return entries;
}

// Field ids the Iceberg spec reserves for the lineage a data file stores for its own rows.
constexpr int32_t stored_row_id_field          = 2147483540;
constexpr int32_t stored_sequence_number_field = 2147483539;

/// Top-level reader indices of the lineage columns a data file stores.
struct stored_lineage {
  std::optional<cudf::size_type> row_id;
  std::optional<cudf::size_type> sequence_number;
};

/// The stored columns of @p footer for the lineage kinds @p plan reads. Throws
/// std::invalid_argument for one that is not a top-level signed INT64.
stored_lineage find_stored_lineage(scan_plan const& plan,
                                   cudf::io::parquet::FileMetaData const& footer)
{
  namespace pq    = cudf::io::parquet;
  using kind      = scan_plan::parquet_virtual_column_kind;
  auto const find = [&](kind wanted, int32_t id) -> std::optional<cudf::size_type> {
    if (std::none_of(plan.virtual_columns.begin(),
                     plan.virtual_columns.end(),
                     [&](auto const& column) { return column.kind == wanted; }))
      return std::nullopt;
    auto const stored =
      std::find_if(footer.schema.begin(), footer.schema.end(), [&](auto const& column) {
        return column.field_id && *column.field_id == id;
      });
    if (stored == footer.schema.end()) return std::nullopt;
    auto const roots = io::parquet_helpers::top_level_schema_indices(footer);
    auto const root  = std::find(
      roots.begin(), roots.end(), static_cast<std::size_t>(stored - footer.schema.begin()));
    if (root == roots.end() || stored->num_children != 0 ||
        stored->repetition_type == pq::FieldRepetitionType::REPEATED ||
        !io::parquet_helpers::is_signed_int64(*stored))
      throw std::invalid_argument("stored row-lineage column '" + stored->name +
                                  "' is not a top-level signed 64-bit integer");
    return static_cast<cudf::size_type>(root - roots.begin());
  };
  return {find(kind::ROW_ID, stored_row_id_field),
          find(kind::LAST_UPDATED_SEQUENCE_NUMBER, stored_sequence_number_field)};
}
}  // namespace

bool parquet_split_info::position_reader_filter_available(std::optional<int> device) const noexcept
{
  return static_reader_filter_ready ||
         (position_filter_snapshot && plan &&
          has_reader_dynamic_filter(*position_filter_snapshot, *plan, device));
}

std::string canonical_scan_file_path(std::string const& raw)
{
  std::string p = strip_file_uri(raw);
  if (has_uri_scheme(p)) { return p; }  // s3://, gs://, http(s):// — local canon N/A
  std::error_code ec;
  auto c = std::filesystem::weakly_canonical(std::filesystem::path(p), ec);
  return ec ? std::filesystem::path(p).lexically_normal().string() : c.string();
}

void canonicalize_scan_file_paths(std::vector<std::string>& paths)
{
  for (auto& p : paths) {
    p = canonical_scan_file_path(p);
  }
}

filename_column_size_estimate estimate_filename_column_size(std::size_t rows,
                                                            std::size_t path_bytes)
{
  if (rows == 0) { return {0, 0}; }
  auto const chars = memory::saturating_mul(rows, path_bytes);
  auto const large_offsets =
    cudf::strings::is_large_strings_enabled() &&
    chars >= static_cast<std::size_t>(cudf::strings::get_offset64_threshold());
  auto const offset_width = large_offsets ? sizeof(std::int64_t) : sizeof(std::int32_t);
  auto const offsets      = memory::saturating_mul(memory::saturating_add(rows, 1), offset_width);
  auto const output       = memory::saturating_add(chars, offsets);
  // make_column_from_scalar keeps string_index_pair (pointer + size_type) entries alive
  // while constructing the offsets and character buffer. Match cuDF's pair type without
  // including its CUDA-only strings_column_factories.cuh in this host translation unit.
  auto const pairs =
    memory::saturating_mul(rows, sizeof(::cuda::std::pair<char const*, cudf::size_type>));
  // The scalar owns the path's device buffer throughout column construction.
  return {output, memory::saturating_add(memory::saturating_add(output, pairs), path_bytes)};
}

//===----------------------------------------------------------------------===//
// parquet_ingestible_table_info::has_requested_user_virtual_columns
//===----------------------------------------------------------------------===//
bool parquet_ingestible_table_info::has_requested_user_virtual_columns() const
{
  for (auto const& column : column_ids) {
    if (!column.HasPrimaryIndex()) { continue; }
    auto const id    = column.GetPrimaryIndex();
    auto const bound = std::find_if(
      virtual_columns.begin(), virtual_columns.end(), [id](auto const& virtual_column) {
        return virtual_column.column_id == id;
      });
    // The row-id column is a count marker unless the bind gave it a kind (Iceberg `_row_id`).
    bool const marker =
      id == duckdb::COLUMN_IDENTIFIER_EMPTY ||
      (id == duckdb::COLUMN_IDENTIFIER_ROW_ID && !(bound != virtual_columns.end() && bound->kind));
    if ((column.IsVirtualColumn() || bound != virtual_columns.end()) && !marker) { return true; }
  }
  return false;
}

//===----------------------------------------------------------------------===//
// parquet_ingestible_table_info::make_ingestible
//===----------------------------------------------------------------------===//
//===----------------------------------------------------------------------===//
// parquet_gpu_ingestible — construction
//===----------------------------------------------------------------------===//
parquet_scan_core::parquet_scan_core(std::unique_ptr<parquet_ingestible_table_info> info,
                                     parquet_source_kind source_kind)
  : _info(std::move(info)),
    _source_kind(_info->physical_schema || _info->field_mapping_requirements
                   ? parquet_source_kind::ICEBERG
                   : source_kind),
    _requires_file_visibility(source_kind == parquet_source_kind::ICEBERG)
{
  _catalogue = std::make_shared<static_predicate_catalogue const>(
    execution_contract(), 1, std::vector<table_filter_conjunct>{});
  auto const& bind = static_cast<parquet_ingestible_table_info const&>(table_info());

  // Any non-trivial scan shape — reader-side projection (incl. a pruned/reordered
  // column_ids with empty projection_ids, the no-pushdown sirius_read_parquet
  // case), filter pushdown, or hive-partition injection — needs column names.
  bool const needs_names = !bind.projection_ids.empty() ||
                           (bind.table_filters && (bind.table_filters->HasFilters() ||
                                                   bind.table_filters->HasMultiColumnFilters())) ||
                           !bind.partition_indices.empty() ||
                           column_ids_need_reader_projection(bind.column_ids, bind.names.size());
  if (needs_names && bind.names.empty()) {
    throw sirius::internal_exception(
      "[parquet_gpu_ingestible] Projection, filter pushdown, or hive partitions "
      "require column names to be provided.");
  }

  // The SQL planner removes channels without registered producers before creating us.
  // A direct caller may still register on a non-null channel later, so pointer presence
  // (not the current producer/filter count) must keep this reader conservative.
  bool const allow_metadata_only = _source_kind == parquet_source_kind::PLAIN_PARQUET &&
                                   bind.has_requested_user_virtual_columns() &&
                                   !bind.sirius_dynamic_filters && !bind.physical_schema &&
                                   !bind.field_mapping_requirements && !bind.declared;
  _plan = std::make_shared<scan_plan const>(build_scan_plan(bind.column_ids,
                                                            bind.projection_ids,
                                                            bind.names,
                                                            bind.returned_types,
                                                            bind.projected_output_count,
                                                            bind.partition_indices,
                                                            bind.virtual_columns,
                                                            allow_metadata_only,
                                                            bind.delete_key_primary_indices));
  if (allow_metadata_only && (_plan->carrier_batch_index || _plan->data_columns.empty())) {
    _read_mode = parquet_read_mode::METADATA_ONLY;
  }
  for (auto const& column : bind.virtual_columns) {
    _virtual_types.emplace(column.column_id, column.type);
  }

  // AST translation deferred to materialize_table so a task-local stream is used.
  // Filters on hive-partition columns are dropped — those columns aren't in the
  // parquet file (DuckDB prunes them at the file-list level already).
  if (bind.table_filters &&
      (bind.table_filters->HasFilters() || bind.table_filters->HasMultiColumnFilters())) {
    for (auto const& entry : *bind.table_filters) {
      auto const column_index = entry.GetIndex();
      if (column_index < bind.column_ids.size() &&
          _virtual_types.contains(bind.column_ids[column_index].GetPrimaryIndex())) {
        _has_virtual_filter = true;
      }
    }
    for (auto const& entry : bind.table_filters->GetMultiColumnFilters()) {
      auto const& filter =
        duckdb::ExpressionFilter::GetExpressionFilter(*entry, "Parquet virtual-reference guard");
      for (auto const column_index : filter.column_indexes) {
        if (column_index < bind.column_ids.size() &&
            _virtual_types.contains(bind.column_ids[column_index].GetPrimaryIndex())) {
          _has_virtual_filter = true;
        }
      }
    }
    // Collected from the filters themselves, not the expression built below --
    // see collect_null_prune_predicates. Independent of whether any part of the
    // predicate survives into reader-side pushdown.
    _null_prune_predicates = collect_null_prune_predicates(*bind.table_filters,
                                                           bind.column_ids,
                                                           _plan->batch_position_by_column_id,
                                                           _plan->partition_primary_indices);

    // Catalogue order is fixed from the complete bound filter, before exclusions.
    auto groups = sirius::op::decompose_table_filters(*bind.table_filters,
                                                      bind.column_ids,
                                                      bind.returned_types,
                                                      _plan->batch_position_by_column_id,
                                                      _plan->partition_primary_indices,
                                                      _virtual_types);
    std::vector<table_filter_conjunct> catalogue;
    for (auto const& group : groups) {
      std::vector<duckdb::Expression const*> conjuncts;
      top_level_conjuncts(*group.expr, conjuncts);
      for (auto const* expression : conjuncts)
        catalogue.push_back({group.primary_index, group.batch_position, expression->Copy()});
    }
    auto duckdb_expression =
      sirius::op::convert_table_filters_to_expression(*bind.table_filters,
                                                      bind.column_ids,
                                                      bind.returned_types,
                                                      _plan->batch_position_by_column_id,
                                                      _plan->partition_primary_indices,
                                                      _virtual_types);
    if (duckdb_expression) {
      // Validate before scan tasks retranslate and dereference the predicate.
      if (sirius::ast::from_duckdb(*duckdb_expression) == nullptr) {
        throw duckdb::InvalidInputException(
          "parquet scan: cannot evaluate pushed-down predicate on GPU: %s",
          duckdb_expression->ToString());
      }
      _duckdb_filter_expression = std::move(duckdb_expression);

      // Keep virtual predicates for the residual; prune only on physical conjuncts.
      std::shared_ptr<duckdb::Expression> stats_candidate = _duckdb_filter_expression;
      if (_has_virtual_filter) {
        // Filter the remapped expression, not a copied TableFilterSet: removing a
        // single-column entry there does not remove multi-column predicates.
        stats_candidate = conjuncts_without(
          *_duckdb_filter_expression,
          [physical_columns = _plan->data_columns.size()](duckdb::Expression const& conjunct) {
            return references_virtual_batch_column(conjunct, physical_columns);
          });
        _static_pushdown_is_complete = false;
      }

      if (stats_candidate && !is_unsafe_for_stats_filter(*stats_candidate)) {
        _static_pushdown_expression = std::move(stats_candidate);
      } else if (stats_candidate) {
        _static_pushdown_is_complete = false;
        _static_pushdown_expression  = conjuncts_without(
          *stats_candidate,
          [](duckdb::Expression const& conjunct) { return is_unsafe_for_stats_filter(conjunct); });
        // Whatever survives must itself be safe, or the crash returns.
        D_ASSERT(!_static_pushdown_expression ||
                 !is_unsafe_for_stats_filter(*_static_pushdown_expression));
        SIRIUS_LOG_DEBUG(
          "[parquet_gpu_ingestible] Predicate is unsupported by the row-group stats filter; "
          "pushing only the safe conjuncts ({}), full predicate applied post-decode: {}",
          _static_pushdown_expression ? _static_pushdown_expression->ToString() : "none",
          _duckdb_filter_expression->ToString());
      }
    }

    // Match complete catalogue items against the actual reader subset. In
    // particular, a safe child of a discarded compound item was NOT executed.
    if (_static_pushdown_expression) {
      std::vector<duckdb::Expression const*> reader_conjuncts;
      top_level_conjuncts(*_static_pushdown_expression, reader_conjuncts);
      for (std::size_t id = 0; id < catalogue.size(); ++id)
        if (std::any_of(
              reader_conjuncts.begin(), reader_conjuncts.end(), [&](auto const* expression) {
                return catalogue[id].expr->Equals(*expression);
              }))
          _reader_conjuncts.push_back(id);
    }

    // Digest the pushed-down filter once: which pure-filter string columns a
    // dictionary-compressed source could answer without decoding them, and
    // which conjuncts a decoder could use to drop rows. This records only what
    // the scan is WILLING to accept; whether a given batch actually took the
    // offer is decided per batch (post_filter_and_project).
    //
    // Pure-filter columns only for the equality answers: the answer REPLACES
    // the column's values, which a projected column could not survive.
    if (_duckdb_filter_expression) {
      std::unordered_set<std::size_t> filter_only;
      std::unordered_set<std::size_t> answerable_positions;
      for (auto const batch_pos : _plan->filter_only_batch_positions()) {
        auto const primary_idx = _plan->data_columns.at(batch_pos).primary_idx;
        if (_plan->partition_primary_indices.count(primary_idx)) { continue; }
        filter_only.insert(primary_idx);
      }
      _filter_analysis = sirius::op::analyze_scan_filters(*bind.table_filters,
                                                          bind.column_ids,
                                                          bind.returned_types,
                                                          _plan->partition_primary_indices,
                                                          filter_only);
      for (auto const batch_pos : _plan->filter_only_batch_positions()) {
        auto const primary_idx = _plan->data_columns.at(batch_pos).primary_idx;
        if (_filter_analysis.equality_sets.count(primary_idx)) {
          answerable_positions.insert(batch_pos);
        }
      }
      // The residual the scan evaluates after the decode, decomposed now so no
      // batch has to rebuild a filter expression: each conjunct is lowered to
      // Sirius AST once, and a conjunct whose column can arrive as the answer
      // records where to read it instead.
      _catalogue = std::make_shared<static_predicate_catalogue const>(
        execution_contract(), 1, std::move(catalogue), answerable_positions);
    }
  }

  // Shared reader options — column projection only. set_filter is never applied
  // here: it is a per-split decision (FLBA files disable it) made in
  // materialize_table on a copy of these options.
  // For a projected read, cuDF with pandas metadata enabled puts the columns that the file's
  // pandas metadata lists as its index in front of the selected ones.
  _natural_reader_options = std::make_shared<cudf::io::parquet_reader_options>(
    cudf::io::parquet_reader_options::builder().use_pandas_metadata(false).build());
  _reader_options = std::make_shared<cudf::io::parquet_reader_options>(*_natural_reader_options);
  // Never hand cuDF an empty column list — a zero-column read over live row groups
  // hangs. is_projected() already excludes it; this pins the invariant here.
  if (_plan->is_projected() && !_plan->data_columns.empty()) {
    _reader_options->set_column_names(_plan->data_column_names());
  }

  _sirius_dynamic_filters = bind.sirius_dynamic_filters;

  // A plain Parquet read of the file's own columns leaves out the row groups a dynamic filter's
  // key range rules out (key_range_pruning.hpp), so such a scan asks its producers for ranges.
  // An Iceberg scan reads its columns under other names and types, and a scan that returns
  // virtual columns goes through the provenance reader; neither is wired to the range. A scan
  // that asks may still be served from a pin later, and then the range goes unused.
  _skips_by_key_range =
    _source_kind == parquet_source_kind::PLAIN_PARQUET && !_plan->has_user_virtual_columns();
  if (_sirius_dynamic_filters && _skips_by_key_range) {
    _sirius_dynamic_filters->request_key_ranges();
  }

  // Hive-partition columns are path-derived constants, not decoded parquet columns, so they must
  // not receive post-decode dynamic filters.
  if (_sirius_dynamic_filters && _plan->has_partitions()) {
    std::vector<std::size_t> partition_cols;
    for (std::size_t i = 0; i < _plan->output_layout.size(); ++i) {
      if (_plan->output_layout[i].source == scan_plan::output_entry::PARTITION) {
        partition_cols.push_back(i);
      }
    }
    _sirius_dynamic_filters->ignore_columns(partition_cols);
  }

  _file_paths = bind.resolved_file_paths;
  if (!bind.resolved_file_ranges.empty() &&
      bind.resolved_file_ranges.size() != bind.resolved_file_paths.size()) {
    throw sirius::invalid_input_exception(
      "parquet scan carries {} byte ranges for {} files; a partial pairing would make "
      "row-group ownership ambiguous",
      bind.resolved_file_ranges.size(),
      bind.resolved_file_paths.size());
  }
  for (std::size_t i = 0; i < _file_paths.size(); ++i) {
    bool keep = true;
    if (_source_kind == parquet_source_kind::PLAIN_PARQUET && bind.table_filters) {
      for (auto const& entry : *bind.table_filters) {
        auto const position = entry.GetIndex();
        auto const* filter  = &entry.Filter();
        if (position >= bind.column_ids.size()) { continue; }
        auto const id     = bind.column_ids[position].GetPrimaryIndex();
        auto const column = std::find_if(_plan->virtual_columns.begin(),
                                         _plan->virtual_columns.end(),
                                         [id](auto const& entry) { return entry.column_id == id; });
        if (column == _plan->virtual_columns.end() ||
            column->kind == scan_plan::parquet_virtual_column_kind::FILE_ROW_NUMBER) {
          continue;
        }
        auto const value  = column->kind == scan_plan::parquet_virtual_column_kind::FILENAME
                              ? duckdb::Value(_file_paths[i])
                              : duckdb::Value::UBIGINT(i);
        auto const result = evaluate_parquet_source_filter(*filter, value);
        if (result == source_filter_result::NO_MATCH || result == source_filter_result::SQL_NULL) {
          keep = false;
          break;
        }
      }
    }
    if (keep) { _selected_file_indices.push_back(i); }
  }
  // The bound output schema is sufficient for an empty source. Never reintroduce
  // a pruned file just to obtain its footer; SQL lowering supplies a typed empty
  // GPU_VALUES input so downstream aggregates and joins retain their semantics.
  _source_selection_empty = _selected_file_indices.empty() && !_file_paths.empty();
}

parquet_scan_core::~parquet_scan_core() = default;

//===----------------------------------------------------------------------===//
// coalescer / post-filter factories
//===----------------------------------------------------------------------===//
std::unique_ptr<batch_coalescer> parquet_scan_core::create_batch_coalescer() const
{
  return std::make_unique<parquet_batch_coalescer>(
    _info->approximate_batch_size,
    _reader_options,
    _plan,
    _info->contract_id,
    _info->profiles->counters,
    _source_kind,
    _read_mode,
    _sirius_dynamic_filters,
    _skips_by_key_range,
    _info->returned_types,
    _info->declared ? _info->declared->stop : std::stop_token{});
}

//===----------------------------------------------------------------------===//
// split-provider interface
//===----------------------------------------------------------------------===//
bool parquet_scan_core::has_processed_all_metadata() const
{
  return _next_file_idx.load(std::memory_order_relaxed) >= _selected_file_indices.size();
}

parquet_scan_core::metadata_scan_task_t parquet_scan_core::next_split_provider(
  io::ioctx_resolver resolve)
{
  if (!resolve) { throw std::runtime_error("parquet_scan_core: no scan_manager is wired."); }
  auto const position = _next_file_idx.fetch_add(1, std::memory_order_relaxed);
  if (position >= _selected_file_indices.size()) { return nullptr; }
  auto const idx = _selected_file_indices[position];

  // Route each file to its own backend (s3:// -> rest, local -> uring) so a
  // mixed-scheme scan opens every file on the right ioctx.  One metadata-scan task
  // per file; row-group chunking and file bundling happen downstream in
  // parquet_batch_coalescer.
  auto const& file_path = _file_paths[idx];
  // The resolver returns a valid ioctx or throws if no backend supports the path.
  return [this, file_path, idx, resolve = std::move(resolve)](
           scan_manager::preparation_stop_token stop) -> std::unique_ptr<scan_info> {
    if (stop.stop_requested())
      throw std::system_error(std::make_error_code(std::errc::operation_canceled));
    auto const& declared = _info->declared;
    if (declared) declared->check_stop();
    bool const remote = declared && !declared->endpoint_of(idx).empty();
    std::shared_ptr<cucascade::io::ioctx> io_ctx;
    try {
      io_ctx = resolve(file_path);
      if (declared && !io_ctx) throw std::logic_error("a declared file has no route");
    } catch (...) {
      if (!declared) throw;
      rethrow_io_context_failure(*declared, remote, std::current_exception());
    }
    try {
      auto built = build_file_scan_info(file_path, idx, io_ctx, stop.token());
      if (declared) declared->check_stop();
      return built;
    } catch (declared_read_error const&) {
      throw;
    } catch (...) {
      auto const failure = std::current_exception();
      if (declared && !remote) note_declared_failure(*declared, failure);
      auto const reader_io = [&](std::exception const& e) {
        constexpr auto cause = transparent::late_failure_cause::reader_io;
        if (remote) leave_remote_read(*declared, failure, cause);
        throw transparent::classified_execution_error(cause, e.what());
      };
      try {
        throw;
      } catch (cucascade::io::descriptor_mismatch_error const& error) {
        if (_info->profiles && _info->profiles->counters) {
          _info->profiles->counters->descriptor_mismatches.fetch_add(1, std::memory_order_relaxed);
        }
        reader_io(error);
      } catch (duckdb::IOException const& error) {
        reader_io(error);
      } catch (cucascade::io::credential_error const& error) {
        reader_io(error);
      } catch (std::system_error const& error) {
        if (error.code() != std::errc::operation_canceled) reader_io(error);
        if (declared && !stop.stop_requested()) declared->check_stop();
        if (!remote) throw;
      } catch (cudf::logic_error const& error) {
        reader_io(error);
      } catch (...) {
        if (!remote) throw;
      }
      leave_remote_read(*declared, failure);
    }
  };
}

void note_io_context_failure(declared_read const& declared, bool routed, std::exception_ptr failure)
{
  if (!failure || sirius::fatal_device_status(failure)) return;
  auto const note = [&](lake::reason why) {
    if (declared.report) declared.report->note(why, lake::phase::execution);
  };
  try {
    std::rethrow_exception(failure);
  } catch (lake::lake_scan_error const& e) {
    if (declared.report) declared.report->note(e.reason(), e.phase());
  } catch (rmm::bad_alloc const&) {
    // A retry is not a terminal cause.
  } catch (std::bad_alloc const&) {
    note(lake::reason::lake_allocation);
  } catch (std::logic_error const&) {
    note(lake::reason::lake_internal);
    throw declared_read_error(lake::reason::lake_internal, "a declared file has no route", {});
  } catch (...) {
    if (!routed) return;
    auto const noted = note_declared_failure(declared, failure);
    if (!noted) note(lake::reason::lake_io);
    throw declared_read_error(noted.value_or(lake::reason::lake_io),
                              "no backend serves a declared file",
                              transparent::typed_late_failure_cause(failure));
  }
}

[[noreturn]] void rethrow_io_context_failure(declared_read const& declared,
                                             bool routed,
                                             std::exception_ptr failure)
{
  if (routed) propagate_remote_signal(declared, failure);
  note_io_context_failure(declared, routed, failure);
  try {
    std::rethrow_exception(failure);
  } catch (lake::lake_scan_error const& e) {
    // The cause was already recorded. Only the diagnostic still needs replacing.
    if (!routed) throw;
    throw declared_read_error(e.reason(), "no backend serves a declared file", {});
  }
}

//===----------------------------------------------------------------------===//
// build_file_scan_info — per-file footer read + row-group pruning
//===----------------------------------------------------------------------===//
std::unique_ptr<scan_info> parquet_scan_core::build_file_scan_info(
  std::string const& file_path,
  std::size_t file_index,
  std::shared_ptr<cucascade::io::ioctx> const& io_ctx,
  std::stop_token stop)
{
  if (stop.stop_requested())
    throw std::system_error(std::make_error_code(std::errc::operation_canceled));
  if (_info->declared) _info->declared->check_stop();
  if (_execution_completion && _execution_completion->injections &&
      _execution_completion->injections->hold_footer_index == file_index + 1) {
    _execution_completion->hold_footer_for_testing(file_index + 1);
    if (stop.stop_requested())
      throw std::system_error(std::make_error_code(std::errc::operation_canceled));
    if (_info->declared) _info->declared->check_stop();
  }
  auto stream = cudf::get_default_stream();
  if (_info->profiles->counters) _info->profiles->counters->parquet_phase(file_path, true);

  // Resolve the file to a sirius_datasource (own io backend, prefetch cache and
  // cached metadata). The parquet_footer_probe hint collapses the S3 footer read
  // to one suffix-range GET that resolves the size and stashes the footer, so
  // cuDF's footer reads are served locally (no HEAD, no separate trailer/body
  // GETs). Fall back to a plain cudf datasource only for local paths no sirius
  // backend claims.
  // Probe only when the footer will actually be read: once the metadata store
  // holds this file's parsed footer, a suffix GET would download bytes nothing
  // consumes, and the open only needs the size. Mirrors describe_parquet.
  // The store is keyed by the normalized path, so look up what the open uses.
  auto normalized          = sirius::io::strip_file_scheme(file_path);
  bool const footer_cached = io_ctx->metadata_store().has_path(normalized);
  std::shared_ptr<cucascade::io::datasource> sirius_ds;
  {
    if (stop.stop_requested())
      throw std::system_error(std::make_error_code(std::errc::operation_canceled));
    auto const hint = footer_cached ? cucascade::io::open_hint::generic
                                    : cucascade::io::open_hint::parquet_footer_probe;
    auto const open = [&]() -> std::shared_ptr<cucascade::io::datasource> {
      // No fallible argument copy between counting the attempt and entering the opener.
      return sirius::io::open_datasource(io_ctx, std::move(normalized), hint);
    };
    sirius_ds = _info->declared
                  ? open_declared_file(*_info->declared, file_index, file_path, open, stop)
                  : open();
  }
  if (!sirius_ds && has_uri_scheme(file_path)) {
    throw std::runtime_error("[parquet_gpu_ingestible] no backend supports path: " + file_path);
  }

  auto const& counters = _info->profiles->counters;
  bool const probe_lake_input =
    _info->declared && counters && counters->track_units && counters->lake_input_for_testing;
  std::optional<either_stop> caller_or_task;
  if (_info->declared && _info->declared->stop.stop_possible()) {
    caller_or_task.emplace(stop, _info->declared->stop);
    stop = caller_or_task->token();
  }

  // Local copy of the shared options; the per-file filter pushdown decision is
  // applied here, never on _reader_options.
  auto opts = *_reader_options;

  // Obtain footer metadata — from the datasource's cached parquet_metadata when
  // present, else by fetching and parsing the footer.
  std::shared_ptr<cudf::io::parquet::FileMetaData const> file_metadata;
  parquet_encryption_evidence encryption;
  std::shared_ptr<parquet_metadata> resolved_metadata;
  std::size_t footer_len = 0;
  try {
    // The carrier projection is only known to match after parsing this footer.
    bool cache_hit             = false;
    auto const opened_identity = sirius_ds->get_io_object().identity_cache_key();
    auto resolution            = resolve_parquet_metadata_with_identity(
      *sirius_ds,
      _info->contract_id,
      file_path,
      _plan->carrier_batch_index ? *_natural_reader_options : opts,
      &cache_hit,
      stop);
    if (_info->declared) _info->declared->check_stop();
    if (probe_lake_input && resolution.identity == opened_identity &&
        counters->lake_input_for_testing(file_path, lake_input_point::resolved_identity)) {
      resolution.identity.push_back('\0');
    }
    if (resolution.identity != opened_identity) {
      if (_info->declared) {
        refuse_declared_file(lake::reason::lake_opened_identity,
                             file_index,
                             "the footer does not belong to the opened file");
      }
      throw transparent::classified_execution_error(
        transparent::late_failure_cause::physical_input,
        "[scan] footer identity mismatch for " + file_path);
    }
    resolved_metadata = resolution.artifact;
    if (_info->declared && _info->declared->observer) {
      _info->declared->observer->footers.fetch_add(1, std::memory_order_relaxed);
    }
    if (counters) counters->parquet_metadata(file_path, cache_hit);
    file_metadata = resolved_metadata->file_metadata();
    encryption    = resolved_metadata->encryption_evidence;
    footer_len    = resolved_metadata->footer_byte_len();
  } catch (transparent::classified_execution_error const&) {
    throw;
  } catch (unsupported_physical_input const& error) {
    if (_info->profiles->counters && !_info->physical_schema)
      _info->profiles->counters->record(error.reason);
    throw;
  } catch (duckdb::IOException const&) {
    throw;
  } catch (cucascade::io::credential_error const&) {
    throw;
  } catch (std::system_error const&) {
    throw;
  } catch (duckdb::InterruptException const&) {
    throw;
  } catch (std::bad_alloc const&) {
    throw;
  } catch (std::logic_error const&) {
    throw;
  } catch (cucascade::io::descriptor_mismatch_error const&) {
    // The outer task handler records descriptor mismatches and preserves their I/O category.
    throw;
  } catch (cucascade::io::object_changed_error const&) {
    // Preserve the typed identity failure for the outer task handler.
    throw;
  } catch (std::exception const& error) {
    if (_info->physical_schema && !_info->physical_schema->fields.empty()) {
      if (_info->profiles->counters)
        _info->profiles->counters->record(verdict_reason::iceberg_schema_footers_unreadable);
      throw unsupported_physical_input(
        _info->contract_id,
        file_path,
        verdict_reason::iceberg_schema_footers_unreadable,
        "iceberg_scan declines the GPU scan path: the iceberg schema probe could not read this "
        "table's data-file footers (" +
          std::string(error.what()) +
          "), so the files could not be proven to carry the table's current schema");
    }
    if (_info->validate_declared_schema && !_info->declared) {
      throw transparent::classified_execution_error(
        transparent::late_failure_cause::physical_input,
        "Parquet scan '" + file_path + "': " + error.what());
    }
    throw;
  }
  // Mutate a private descriptor, never the published metadata store or file.
  if (!_info->injections.synthetic_parquet_codec.empty()) {
    auto copy = std::make_shared<cudf::io::parquet::FileMetaData>(*file_metadata);
    for (auto& group : copy->row_groups) {
      for (auto& column : group.columns)
        column.meta_data.codec = cudf::io::parquet::Compression::LZO;
      if (_info->injections.synthetic_parquet_codec == "LZO:first_row_group") break;
    }
    resolved_metadata =
      std::make_shared<parquet_metadata>(std::move(copy),
                                         footer_len,
                                         encryption,
                                         resolved_metadata->original_schema,
                                         resolved_metadata->arrow_schema,
                                         resolved_metadata->original_logical_annotations,
                                         resolved_metadata->built_for_identity,
                                         resolved_metadata->original_required_fields);
    file_metadata = resolved_metadata->file_metadata();
  }
  if (_info->injections.strip_encryption_evidence) encryption = {};
  auto const& metadata = *file_metadata;
  validation_set schema_validation;
  std::shared_ptr<field_id_mapping const> mapping;
  auto prepare_adapter_mapping = [&](std::vector<field_requirement> requirements,
                                     bool /*clear_missing*/) {
    materialization_program program;
    program.contract   = _info->contract_id;
    program.generation = 1;
    program.input_types.emplace();
    for (auto const& column : _plan->data_columns) {
      auto const& field = requirements.at(column.primary_idx);
      auto const type   = field_mapping_type(field.type);
      if (!type) {
        if (_info->physical_schema && _info->profiles->counters)
          _info->profiles->counters->record_mapper_refusal(rule_set_id::iceberg_flat_v1,
                                                           refusal_rule::unqualified_conversion);
        throw std::invalid_argument(
          "adapter field mapping does not support a required nested field");
      }
      program.input_types->push_back(*type);
    }
    if (!_info->physical_schema && _info->prepare_field_mapping) {
      // Preserve the independently certified adapter's acceptance rules.
      std::vector<field_requirement> fields;
      for (auto const& column : _plan->data_columns)
        fields.push_back(requirements.at(column.primary_idx));
      auto mapped = _info->prepare_field_mapping(
        resolved_metadata, resolved_metadata->built_for_identity, program, std::move(fields));
      if (!mapped || mapped->identity() != resolved_metadata->built_for_identity ||
          mapped->program().contract != program.contract ||
          mapped->program().generation != program.generation)
        throw std::invalid_argument("adapter-owned field mapping has mismatched identity");
      return mapped;
    }
    mapping_request request{
      rule_set_id::iceberg_flat_v1, resolved_metadata, file_path, *_plan, std::move(program)};
    request.requirements                   = requirements;
    request.bound_types                    = _info->bound_types;
    request.files_without_partition_values = &_info->files_without_partition_values;
    request.prepare                        = _info->prepare_field_mapping;
    auto outcome                           = map_file(request, _info->profiles->counters.get());
    if (auto* refused = std::get_if<mapping_refusal>(&outcome))
      throw std::invalid_argument(refused->text);
    return std::get<std::shared_ptr<mapping_result const>>(outcome)->compiled;
  };
  if (_info->physical_schema) {
    materialization_program schema_program;
    schema_program.contract   = execution_contract();
    schema_program.generation = 1;
    mapping_request schema_request{rule_set_id::iceberg_field_id_v1,
                                   resolved_metadata,
                                   file_path,
                                   *_plan,
                                   std::move(schema_program)};
    schema_request.bound_types    = _info->bound_types;
    schema_request.iceberg_schema = &*_info->physical_schema;
    auto schema_outcome           = map_file(schema_request, _info->profiles->counters.get());
    physical_profile_result checked;
    if (auto* accepted = std::get_if<std::shared_ptr<mapping_result const>>(&schema_outcome)) {
      checked = (*accepted)->evidence;
    } else {
      auto const& refused = std::get<mapping_refusal>(schema_outcome);
      checked             = refused.evidence;
      checked.reason      = refused.reason;
      checked.text        = refused.text;
    }
    if (!checked.approved && _info->field_mapping_requirements &&
        checked.reason != verdict_reason::iceberg_schema_no_field_ids &&
        checked.reason != verdict_reason::iceberg_schema_no_rows &&
        checked.reason != verdict_reason::iceberg_schema_invalid_field_id) {
      try {
        auto requirements = *_info->field_mapping_requirements;
        mapping           = prepare_adapter_mapping(std::move(requirements),
                                          !_info->files_without_partition_values.contains(
                                            sirius::io::strip_file_scheme(file_path)));
        opts              = *_natural_reader_options;
        if (!mapping->read_indices().empty()) opts.set_column_indices(mapping->read_indices());
        checked.approved   = true;
        checked.validation = check_bit(later_check::schema_per_file);
      } catch (std::invalid_argument const& error) {
        checked.text += "; iceberg_flat_v1: " + std::string(error.what());
      }
    }
    if (!checked.approved) {
      if (_info->profiles->counters) _info->profiles->counters->record(checked.reason);
      throw unsupported_physical_input(_info->contract_id, file_path, checked.reason, checked.text);
    }
    schema_validation = checked.validation;
  }
  // Non-Iceberg adapters can provide the same immutable per-file mapping seam
  // without manufacturing an Iceberg physical schema.  The adapter owns the
  // semantic proof; the shared core still verifies identity and contract and
  // applies the resulting reader projection.
  if (!mapping && !_info->physical_schema && _info->field_mapping_requirements &&
      _info->prepare_field_mapping) {
    try {
      mapping = prepare_adapter_mapping(*_info->field_mapping_requirements, false);
      opts    = *_natural_reader_options;
      if (!mapping->read_indices().empty()) opts.set_column_indices(mapping->read_indices());
      schema_validation = check_bit(later_check::schema_per_file);
    } catch (std::invalid_argument const& error) {
      if (_info->profiles->counters)
        _info->profiles->counters->record(verdict_reason::interface_unavailable);
      throw unsupported_physical_input(
        _info->contract_id,
        file_path,
        verdict_reason::interface_unavailable,
        "adapter-owned field mapping was not usable: " + std::string(error.what()));
    }
  }
  bool stores_row_lineage = false;
  if (!_info->resolved_file_lineage.empty()) {
    // A file without a first row id has no row lineage, whatever it stores. For any other the
    // decoder adds positions to the first row id, and reads a stored lineage column by index
    // beside the mapped ones.
    try {
      if (auto const& inherited = _info->resolved_file_lineage.at(file_index)) {
        auto const stored  = find_stored_lineage(*_plan, metadata);
        stores_row_lineage = stored.row_id || stored.sequence_number;
        if (stores_row_lineage && !mapping)
          throw std::invalid_argument("a file read by column name stores row lineage");
        // cuDF returns a column once however often it is selected, so a stored column the
        // mapping already reads, as its row-count carrier, cannot be taken beside it.
        for (auto const& index : {stored.row_id, stored.sequence_number})
          if (index && std::ranges::count(mapping->read_indices(), *index) != 0)
            throw std::invalid_argument(
              "a stored row-lineage column is the file's row-count carrier");
        if (metadata.num_rows > 0 &&
            inherited->first_row_id > std::numeric_limits<int64_t>::max() - (metadata.num_rows - 1))
          throw std::invalid_argument("the file's row ids exceed 64 bits");
      }
    } catch (std::invalid_argument const& error) {
      if (_info->profiles->counters)
        _info->profiles->counters->record(verdict_reason::iceberg_row_lineage);
      throw unsupported_physical_input(
        _info->contract_id, file_path, verdict_reason::iceberg_row_lineage, error.what());
    }
  }
  // An encrypted ColumnMetaData is opaque: names/statistics needed to resolve
  // the working set are absent. The store already retained the raw evidence;
  // refuse this prerequisite without misreporting an absent projection column.
  if (encryption.columns_encrypted &&
      std::any_of(metadata.row_groups.begin(), metadata.row_groups.end(), [](auto const& group) {
        return std::any_of(group.columns.begin(), group.columns.end(), [](auto const& column) {
          return column.meta_data.path_in_schema.empty();
        });
      })) {
    if (_info->profiles->counters)
      _info->profiles->counters->record(verdict_reason::parquet_encrypted);
    throw unsupported_physical_input(
      _info->contract_id,
      file_path,
      verdict_reason::parquet_encrypted,
      "Encrypted Parquet column metadata is not GPU-decodable: " + file_path);
  }
  // A plain Parquet scan without a declaration or a field-ID mapping looks the statistics of
  // its data columns up by name and, with a reader projection, names them to the reader: the
  // names DuckDB bound, or the file's own for a pin. Refuse a file in which a name can select
  // another field. A metadata-only scan makes its rows from the footer's counts: it reads no
  // column, and the planner's row-count placeholder is not a name it uses.
  bool const reads_names = !_info->validate_declared_schema && !mapping &&
                           _source_kind == parquet_source_kind::PLAIN_PARQUET &&
                           _read_mode != parquet_read_mode::METADATA_ONLY;
  auto require_read_names = [&](std::span<std::string const> names) {
    auto const named = check_parquet_read_names(metadata, names);
    if (named.approved) return;
    if (_info->profiles->counters) _info->profiles->counters->record(named.reason);
    throw unsupported_physical_input(
      _info->contract_id, file_path, named.reason, named.text + ": " + file_path);
  };
  if (_info->validate_declared_schema) {
    auto const declared =
      check_declared_parquet_schema(metadata,
                                    _info->names,
                                    _info->bound_types,
                                    resolved_metadata->original_logical_annotations,
                                    _info->declared_nullable,
                                    resolved_metadata->original_required_fields);
    if (!declared.approved) {
      if (_info->profiles->counters) _info->profiles->counters->record(declared.reason);
      if (_info->declared) {
        refuse_declared_file(lake::reason::lake_file_schema, file_index, declared.text);
      }
      throw unsupported_physical_input(
        _info->contract_id, file_path, declared.reason, declared.text + ": " + file_path);
    }
    schema_validation |= declared.validation;
  } else if (reads_names) {
    auto const names = _plan->data_column_names();
    require_read_names(names);
  }
  if (_source_kind == parquet_source_kind::PLAIN_PARQUET && _plan->has_user_virtual_columns()) {
    int64_t rows = 0;
    for (auto const& group : metadata.row_groups) {
      if (group.num_rows < 0 || group.num_rows > std::numeric_limits<int64_t>::max() - rows) {
        throw sirius::internal_exception("parquet footer has invalid or overflowing row counts");
      }
      rows += group.num_rows;
    }
    if (metadata.num_rows != rows) {
      throw sirius::internal_exception("parquet footer row count differs from its row groups");
    }
  }

  materialization_program name_program;
  name_program.contract   = execution_contract();
  name_program.generation = 1;
  mapping_request name_request{
    rule_set_id::parquet_name_v1, resolved_metadata, file_path, *_plan, std::move(name_program)};
  name_request.bound_types        = _info->bound_types;
  name_request.bound_names        = _info->names;
  name_request.metadata_only      = _read_mode == parquet_read_mode::METADATA_ONLY;
  name_request.allow_file_carrier = _source_kind == parquet_source_kind::PLAIN_PARQUET;
  auto name_mapping               = map_file(name_request);
  if (auto refused = std::get_if<mapping_refusal>(&name_mapping))
    throw std::invalid_argument(refused->text);
  auto const& name_result    = *std::get<std::shared_ptr<mapping_result const>>(name_mapping);
  auto const& leaves_by_name = name_result.physical_leaves;
  auto leaves_for            = [&](std::string const& name) -> std::vector<std::size_t> const& {
    static std::vector<std::size_t> const empty;
    auto found = leaves_by_name.find(name);
    return found == leaves_by_name.end() ? empty : found->second;
  };
  // Only plain virtual-column scans choose a carrier from each actual file
  // schema. Physical-only and Iceberg scans retain their existing reader path.
  bool const metadata_only       = _read_mode == parquet_read_mode::METADATA_ONLY;
  auto const& file_carrier       = name_result.file_carrier;
  auto const file_carrier_width  = name_result.file_carrier_width;
  bool const carrier_unavailable = !mapping && name_result.carrier_unavailable;
  auto file_options              = _reader_options;
  // The carrier is one of the file's own names and is selected by name.
  if (reads_names && file_carrier) {
    require_read_names(std::span<std::string const>(&*file_carrier, 1));
  }
  if (carrier_unavailable || metadata_only) {
    file_options = _natural_reader_options;
  } else if (file_carrier && _reader_options->get_column_names() !=
                               std::optional<std::vector<std::string>>{{*file_carrier}}) {
    file_options = std::make_shared<cudf::io::parquet_reader_options>(*_natural_reader_options);
    file_options->set_column_names({*file_carrier});
  }
  if (!mapping) { opts = *file_options; }

  bool const file_projected = mapping
                                ? !mapping->read_names().empty()
                                : _plan->is_projected() && !carrier_unavailable && !metadata_only;

  effective_reader_projection effective;
  if (mapping) {
    effective.names        = mapping->read_names();
    effective.bound_types  = mapping->read_types();
    effective.natural_read = effective.names.empty();
    for (std::size_t i = 0; i < effective.names.size(); ++i)
      effective.projected.push_back(i);
  } else {
    effective = name_result.reader_projection;
    if (!metadata_only && !file_carrier && effective.bound_types.empty())
      for (auto const& column : _plan->data_columns)
        effective.bound_types.push_back(
          sirius::to_duckdb(_info->returned_types.at(column.primary_idx)));
  }
  // Metadata-only reads validate footer evidence with an empty physical projection.
  auto physical_contract        = _info->physical_contract;
  physical_contract.contract_id = _info->contract_id;
  physical_contract.profiles    = _info->profiles;

  // Statistics are typed by the predicate's bound input. Check those types
  // before handing statistics to cuDF; checking only retained groups would let
  // a mismatched predicate incorrectly prune the very group that must refuse.
  std::set<std::size_t> pruning_columns;
  std::function<void(duckdb::Expression const&)> collect = [&](auto const& expression) {
    if (expression.GetExpressionClass() == duckdb::ExpressionClass::BOUND_REF) {
      pruning_columns.insert(expression.template Cast<duckdb::BoundReferenceExpression>().Index());
    }
    duckdb::ExpressionIterator::EnumerateChildren(expression, collect);
  };
  if (_static_pushdown_expression) collect(*_static_pushdown_expression);
  for (auto const& predicate : _null_prune_predicates)
    pruning_columns.insert(predicate.batch_index);
  if (!mapping && !pruning_columns.empty() && !metadata.row_groups.empty()) {
    auto schema = sirius::io::parquet_helpers::extract_schema(
      metadata, true, resolved_metadata->original_logical_annotations);
    for (auto d : pruning_columns) {
      if (d >= effective.names.size()) continue;  // virtual predicate, never footer-pruned
      auto found = std::find(schema.names.begin(), schema.names.end(), effective.names[d]);
      if (found == schema.names.end() ||
          schema.types[std::distance(schema.names.begin(), found)] != effective.bound_types[d]) {
        if (_info->profiles->counters)
          _info->profiles->counters->record(verdict_reason::parquet_type_unqualified, 1);
        throw unsupported_physical_input(
          _info->contract_id,
          file_path,
          verdict_reason::parquet_type_unqualified,
          "Parquet pruning column '" + effective.names[d] + "' has unqualified type drift");
      }
    }
  }

  // FLBA-decimal pushdown probe: cudf's row-group stats filter cannot compare a
  // fixed_point_scalar AST literal against FLBA / BYTE_ARRAY decimal stats, so
  // reader-side pushdown is disabled when such a decimal is among the columns
  // this scan reads (the filter still applies post-decode).
  bool const restrict_to_scanned = file_projected;
  std::unordered_set<std::string> scanned_column_names;
  if (restrict_to_scanned) {
    auto const names = _plan->data_column_names();
    scanned_column_names.insert(names.begin(), names.end());
  }
  auto statistics_name = [&](std::size_t batch_index) -> std::optional<std::string> {
    if (mapping) return mapping->statistics_name(batch_index);
    return _plan->batch_column_name(batch_index);
  };
  bool stats_filter_unsafe =
    mapping && std::any_of(pruning_columns.begin(), pruning_columns.end(), [&](auto column) {
      return !statistics_name(column);
    });
  for (auto const& elem : metadata.schema) {
    if (restrict_to_scanned && !scanned_column_names.contains(elem.name)) { continue; }
    bool const is_decimal = (elem.converted_type.has_value() &&
                             *elem.converted_type == cudf::io::parquet::ConvertedType::DECIMAL) ||
                            (elem.logical_type.has_value() &&
                             elem.logical_type->type == cudf::io::parquet::LogicalType::DECIMAL);
    if (!is_decimal) { continue; }
    if (elem.type == cudf::io::parquet::Type::FIXED_LEN_BYTE_ARRAY ||
        elem.type == cudf::io::parquet::Type::BYTE_ARRAY) {
      stats_filter_unsafe = true;
      break;
    }
  }
  // Iceberg virtual scans previously decoded unfiltered, even with empty delete
  // sets. Preserve unsafe residual errors and a common no-filter batching decision.
  bool const preserve_iceberg_virtual_flow =
    _source_kind == parquet_source_kind::ICEBERG && _plan->has_user_virtual_columns() &&
    ((!_static_pushdown_expression && !_sirius_dynamic_filters) ||
     (_duckdb_filter_expression && !safe_before_file_visibility(*_duckdb_filter_expression)));
  bool const disable_filter_pushdown =
    metadata_only || bool(mapping) || stats_filter_unsafe || preserve_iceberg_virtual_flow;

  // Published decoder options must never borrow the temporary statistics AST.
  auto mapped_reader_options =
    mapping ? std::make_shared<cudf::io::parquet_reader_options>(opts) : nullptr;

  // Translate the filter for reader-side row-group pruning unless disabled. The
  // translated cuDF AST must outlive filter_row_groups_with_stats below.
  // Pushes _static_pushdown_expression, not the full predicate.
  std::optional<gpu_expression_translator::translated_expression> ast_expression = std::nullopt;
  if (_static_pushdown_expression && !stats_filter_unsafe) {
    auto name_resolver = [&](duckdb::idx_t ref_index) -> std::string {
      return statistics_name(ref_index).value();
    };
    gpu_expression_translator translator(stream, cudf::get_current_device_resource_ref());
    auto sirius_filter_ast = sirius::ast::from_duckdb(*_static_pushdown_expression);
    D_ASSERT(sirius_filter_ast != nullptr);
    ast_expression = translator.translate_expression_with_names(*sirius_filter_ast, name_resolver);
    if (ast_expression) { opts.set_filter(ast_expression->back()); }
  }

  hybrid_scan_reader reader(metadata, opts);

  // Per-file leaf-column selection for byte accounting. Pure-filter columns are
  // part of the decode working set but not the projected-column estimate.

  // DuckDB schema types (P-space), indexed by scan_plan::data_column::primary_idx.
  // Used below to estimate the decoded (GPU-resident) byte size of each projected
  // column when partitioning row groups into batches — see rg_contribution.
  auto const& returned_types   = _info->returned_types;
  auto const data_column_names = mapping        ? mapping->read_names()
                                 : file_carrier ? std::vector<std::string>{*file_carrier}
                                                : _plan->data_column_names();
  // A file read without its carrier keeps every file column. rg_contribution
  // uses bind-type widths for known, non-partition top-level columns and
  // metadata estimates for the rest; a partition name's bind type is the
  // partition's, not the file column's.
  std::unordered_map<std::string, std::size_t> primary_by_name;
  if (carrier_unavailable) {
    for (std::size_t p = 0; p < _info->names.size() && p < returned_types.size(); ++p) {
      if (_plan->partition_primary_indices.count(p) > 0) { continue; }
      primary_by_name.emplace(_info->names[p], p);
    }
  }
  std::vector<std::size_t> selected_chunk_indices;
  // Parallel to selected_chunk_indices: the decoded (GPU) byte width of each
  // selected leaf chunk's column, or 0 for VARCHAR / nested / unknown types
  // (which fall back to the parquet encoded-uncompressed size in rg_contribution).
  std::vector<std::size_t> selected_chunk_decoded_width;
  std::unordered_set<std::size_t> pure_filter_chunk_indices;
  // A declared schema is already checked against the footer; a file without row groups has no
  // column chunk to resolve it by.
  bool const declared_without_groups =
    _info->validate_declared_schema && metadata.row_groups.empty();
  // Empty evolved files have a footer schema but no column chunks to account.
  if (file_projected && !declared_without_groups && (!mapping || !metadata.row_groups.empty())) {
    // Delete keys are read and dropped like pure-filter columns, so they are accounted alike.
    auto filter_only_positions = _plan->filter_only_batch_positions();
    filter_only_positions.merge(_plan->delete_key_batch_positions());
    bool const has_data_output = std::ranges::any_of(_plan->columns.data_roles, [](auto role) {
      return role == scan_column_layout::data_role::OUTPUT;
    });
    selected_chunk_indices.reserve(data_column_names.size());
    selected_chunk_decoded_width.reserve(data_column_names.size());
    for (std::size_t k = 0; k < data_column_names.size(); ++k) {
      auto const& leaves = leaves_for(data_column_names[k]);
      if (leaves.empty()) {
        if (_info->profiles->counters)
          _info->profiles->counters->record(verdict_reason::parquet_type_unqualified);
        throw unsupported_physical_input(_info->contract_id,
                                         file_path,
                                         verdict_reason::parquet_type_unqualified,
                                         "[parquet_gpu_ingestible] Projected column '" +
                                           data_column_names[k] +
                                           "' not found in parquet file: " + file_path);
      }
      // Decoded byte width for this data column: fixed-width types use their
      // cuDF decoded width; VARCHAR (fixed_width_byte_size()==0) and nested
      // types (which throw) get 0, signalling rg_contribution to fall back to
      // the encoded-uncompressed byte size.
      std::size_t decoded_width = 0;
      if (mapping) {
        auto type = field_mapping_type(mapping->read_types()[k]);
        if (type && type->id() != cudf::type_id::STRING) decoded_width = cudf::size_of(*type);
      } else if (file_carrier) {
        decoded_width =
          file_carrier_width == std::numeric_limits<std::size_t>::max() ? 0 : file_carrier_width;
      } else if (k < _plan->data_columns.size()) {
        auto const primary_idx = _plan->data_columns[k].primary_idx;
        if (primary_idx < returned_types.size()) {
          try {
            decoded_width = returned_types[primary_idx].fixed_width_byte_size();
          } catch (...) {
            decoded_width = 0;  // VARCHAR/LIST/STRUCT/etc — fall back to encoded size
          }
        }
      }
      // When no data column is projected, use the decoded columns as a nonzero
      // history basis. This covers count-style and partition-only outputs.
      bool const is_pure_filter = !mapping && has_data_output && filter_only_positions.count(k);
      for (auto const leaf : leaves) {
        selected_chunk_indices.push_back(leaf);
        selected_chunk_decoded_width.push_back(decoded_width);
        if (is_pure_filter) { pure_filter_chunk_indices.insert(leaf); }
      }
    }
  }

  // A declared object's key must not reach the log, even at DEBUG.
  auto const log_file = [&](auto emit) {
    if (_info->declared && !_info->declared->endpoint_of(file_index).empty())
      emit(file_index);
    else
      emit(file_path);
  };
  auto row_group_indices = reader.all_row_groups(opts);
  // Byte-range split: keep only the row groups this file's ranges own (start-offset
  // containment, parquet_byte_range.hpp), BEFORE stats pruning. Several ranges of one file
  // take the union. An empty selection is a valid empty split and flows through the
  // all-pruned fallback below — never a whole-file read.
  if (!_info->reads_whole_file(file_index)) {
    if (sirius_ds && !_info->declared) {
      // A distributed split cut this file's ranges from the size the file had when the query
      // was planned, the same on every worker. With another size now it is another file, and
      // its row groups are not where the workers' ranges expect them.
      if (file_index < _info->resolved_file_bytes.size() &&
          sirius_ds->size() != _info->resolved_file_bytes[file_index]) {
        throw sirius::invalid_input_exception(
          "'{}' has {} bytes, and had {} when the query's split was cut. Every worker must read "
          "the same files, and they must not change while a query runs",
          file_path,
          sirius_ds->size(),
          _info->resolved_file_bytes[file_index]);
      }
      detail::require_row_groups_in_file(metadata, sirius_ds->size());
    }
    std::vector<cudf::size_type> owned;
    auto const& ranges = _info->resolved_file_ranges[file_index];
    if (_info->declared) {
      std::uint64_t comparisons = 0;
      auto found =
        detail::row_groups_in_sorted_ranges(metadata, ranges, sirius_ds->size(), comparisons);
      if (!found) {
        refuse_declared_file(
          lake::reason::lake_data_corrupt, file_index, "a row group has no start within the file");
      }
      owned = std::move(*found);
      if (_info->declared->observer) {
        _info->declared->observer->ownership_comparisons.fetch_add(comparisons,
                                                                   std::memory_order_relaxed);
      }
    } else {
      for (auto const& [start, length] : ranges) {
        auto const in_range = detail::row_groups_in_byte_range(metadata, start, length);
        // A range past EOF means the producer sized the split against a different file. A
        // zero-length range owns nothing wherever it sits.
        if (length != 0 && sirius_ds && start + length > sirius_ds->size()) {
          throw sirius::invalid_input_exception(
            "byte range ({}, {}) of '{}' ends past the file's {} bytes",
            start,
            length,
            file_path,
            sirius_ds->size());
        }
        owned.insert(owned.end(), in_range.begin(), in_range.end());
      }
      std::sort(owned.begin(), owned.end());
      owned.erase(std::unique(owned.begin(), owned.end()), owned.end());
    }
    log_file([&](auto const& file) {
      SIRIUS_LOG_DEBUG("[parquet_gpu_ingestible] {} byte range(s) of {} own {} row group(s)",
                       ranges.size(),
                       file,
                       owned.size());
    });
    row_group_indices = std::move(owned);
  }
  // Virtual columns are not available to the reader, but physical footer pruning is.
  if (ast_expression && !row_group_indices.empty()) {
    auto const rgs_before = row_group_indices.size();
    row_group_indices     = reader.filter_row_groups_with_stats(row_group_indices, opts, stream);
    log_file([&](auto const& file) {
      SIRIUS_LOG_DEBUG("[parquet_gpu_ingestible] Row group pruning {}: {} -> {} row group(s)",
                       file,
                       rgs_before,
                       row_group_indices.size());
    });
  }

  // Prune from null_count for the conjuncts cuDF could not take. `IS NULL`
  // excludes a row group whose column has no nulls; `IS NOT NULL` excludes one
  // that is entirely null. Both are exact, so this loses no matching rows.
  //
  // null_count is optional in the parquet spec — an absent value means unknown,
  // never zero, so the row group is kept.
  if (!_null_prune_predicates.empty() && !row_group_indices.empty()) {
    struct resolved_predicate {
      std::size_t chunk_index;
      bool expects_null;
    };
    std::vector<resolved_predicate> resolved;
    resolved.reserve(_null_prune_predicates.size());
    for (auto const& pred : _null_prune_predicates) {
      // Only a scalar top-level column qualifies. For anything nested, the leaf
      // statistic counts repeated values or leaf-level nulls, neither of which
      // is the top-level column's nullness -- pruning on it can drop row groups
      // that do contain matching rows.
      //
      // The DECLARED type is what decides this, not the parquet encoding. A
      // single leaf does not imply scalar (a one-field struct has one), and
      // neither does a one-component path: legacy parquet allows a top-level
      // REPEATED primitive, whose path is just the column name, and DuckDB
      // surfaces that as a LIST.
      auto const batch_index = static_cast<std::size_t>(pred.batch_index);
      if (batch_index >= _plan->data_columns.size()) { continue; }
      auto const primary_idx = _plan->data_columns[batch_index].primary_idx;
      if (primary_idx >= _info->returned_types.size()) { continue; }
      auto const& column_type = _info->returned_types[primary_idx];
      // MAP is normalized to Sirius LIST by from_duckdb(). DuckDB UNION is not
      // supported by that conversion, so it cannot reach this scan path.
      if (column_type.id() == sirius::type_id::LIST || column_type.id() == sirius::type_id::ARRAY ||
          column_type.id() == sirius::type_id::STRUCT) {
        continue;
      }

      auto name = statistics_name(batch_index);
      if (!name) continue;
      auto const& leaves = leaves_for(*name);
      if (leaves.size() != 1) { continue; }
      auto const chunk_index = leaves.front();
      auto const& first_rg   = metadata.row_groups.front();
      if (chunk_index >= first_rg.columns.size() ||
          first_rg.columns[chunk_index].meta_data.path_in_schema.size() != 1) {
        continue;
      }
      resolved.push_back({chunk_index, pred.expects_null});
    }

    if (!resolved.empty()) {
      auto const rgs_before = row_group_indices.size();
      auto kept             = decltype(row_group_indices){};
      kept.reserve(row_group_indices.size());
      for (auto const rg_idx : row_group_indices) {
        auto const& rg_meta = metadata.row_groups[static_cast<std::size_t>(rg_idx)];
        bool keep           = true;
        for (auto const& pred : resolved) {
          if (pred.chunk_index >= rg_meta.columns.size()) { continue; }
          auto const& null_count =
            rg_meta.columns[pred.chunk_index].meta_data.statistics.null_count;
          if (!null_count.has_value()) { continue; }
          bool const provably_empty =
            pred.expects_null ? (*null_count == 0) : (*null_count == rg_meta.num_rows);
          if (provably_empty) {
            keep = false;
            break;
          }
        }
        if (keep) { kept.push_back(rg_idx); }
      }
      row_group_indices = std::move(kept);
      if (row_group_indices.size() != rgs_before) {
        log_file([&](auto const& file) {
          SIRIUS_LOG_DEBUG(
            "[parquet_gpu_ingestible] null_count row group pruning {}: {} -> {} row group(s)",
            file,
            rgs_before,
            row_group_indices.size());
        });
      }
    }
  }

  std::vector<std::size_t> retained(row_group_indices.begin(), row_group_indices.end());
  auto profile = check_parquet_split_profile(metadata,
                                             encryption,
                                             physical_contract,
                                             effective,
                                             retained,
                                             mapping ? leaf_set{} : _info->semantic_columns,
                                             resolved_metadata->original_logical_annotations);
  if (_info->profiles->counters)
    _info->profiles->counters->record(profile.reason, profile.type_mismatches);
  profile.validation |= schema_validation;
  if (!profile.approved)
    throw unsupported_physical_input(_info->contract_id, file_path, profile.reason, profile.text);

  // Hive partition values for this file, in scan_plan::partition_columns order.
  // Each split synthesizes one scalar-backed column per entry, so every row of
  // the file also pays their width on top of the decoded batch.
  std::vector<std::string> partition_values;
  std::size_t partition_row_bytes = 0;
  if (!_plan->partition_columns.empty()) {
    partition_values.reserve(_plan->partition_columns.size());
    auto parsed = duckdb::HivePartitioning::Parse(file_path);
    for (auto const& pc : _plan->partition_columns) {
      auto it = parsed.find(pc.name);
      partition_values.push_back(it != parsed.end() ? it->second : std::string{});
      partition_row_bytes +=
        pc.type.is_fixed_width()
          ? pc.type.fixed_width_byte_size()
          : duckdb::HivePartitioning::Unescape(partition_values.back()).size() +
              sizeof(cudf::size_type);
    }
  }

  struct row_group_size_estimate {
    std::size_t output_bytes         = 0;
    std::size_t decode_working_bytes = 0;
    std::size_t compressed_bytes     = 0;
  };

  // Estimate the decoded output and full decode working set for one row group.
  auto rg_contribution = [&](cudf::io::parquet::RowGroup const& row_group) {
    row_group_size_estimate estimate;
    auto const row_count = static_cast<std::size_t>(row_group.num_rows);
    auto add_chunk       = [&](cudf::io::parquet::ColumnChunk const& chunk,
                         bool is_pure_filter,
                         std::size_t decoded_width) {
      auto const& column_metadata = chunk.meta_data;
      std::size_t decoded_bytes   = 0;
      if (decoded_width > 0) {
        // Fixed-width column: row_count x decoded width, plus a validity mask.
        decoded_bytes = row_count * decoded_width + row_count / 8;
      } else {
        // VARCHAR / nested / unknown. Dictionary/RLE encoding can make the
        // encoded chunk many times smaller than its decoded char buffer, so
        // prefer SizeStatistics::unencoded_byte_array_data_bytes (the exact
        // decoded BYTE_ARRAY size) when the writer recorded it, else fall back
        // to the encoded-uncompressed size (under-counts dictionary data).
        std::size_t const char_bytes =
          (column_metadata.size_statistics &&
           column_metadata.size_statistics->unencoded_byte_array_data_bytes)
                  ? static_cast<std::size_t>(
                *column_metadata.size_statistics->unencoded_byte_array_data_bytes)
                  : static_cast<std::size_t>(column_metadata.total_uncompressed_size);
        // Plus the cuDF string column's offsets (one int32 per row) and validity.
        decoded_bytes = char_bytes + row_count * sizeof(std::uint32_t) + row_count / 8;
      }
      estimate.decode_working_bytes += decoded_bytes;
      if (!is_pure_filter) { estimate.output_bytes += decoded_bytes; }
      estimate.compressed_bytes += static_cast<std::size_t>(column_metadata.total_compressed_size);
    };
    if (metadata_only) {
      // One INT8 cardinality carrier when D has a carrier. No physical column
      // is decoded or prefetched by this virtual-column mode.
      auto const carrier            = _plan->carrier_batch_index.has_value();
      estimate.output_bytes         = carrier ? row_count : 0;
      estimate.decode_working_bytes = estimate.output_bytes;
    } else if (file_projected) {
      for (std::size_t i = 0; i < selected_chunk_indices.size(); ++i) {
        auto const chunk_idx = selected_chunk_indices[i];
        add_chunk(row_group.columns[chunk_idx],
                  pure_filter_chunk_indices.contains(chunk_idx),
                  selected_chunk_decoded_width[i]);
      }
    } else if (carrier_unavailable || mapping) {
      for (auto const& chunk : row_group.columns) {
        std::size_t decoded_width = 0;
        auto const& path          = chunk.meta_data.path_in_schema;
        if (path.size() == 1) {
          auto const it = primary_by_name.find(path.front());
          if (it != primary_by_name.end()) {
            try {
              decoded_width = returned_types[it->second].fixed_width_byte_size();
            } catch (...) {
              decoded_width = 0;
            }
          }
        }
        add_chunk(chunk, /*is_pure_filter=*/false, decoded_width);
      }
    } else if (returned_types.size() == row_group.columns.size()) {
      // Unprojected (identity) scan: the reader materializes every file column
      // in order, so column ci aligns 1:1 with returned_types[ci]. Estimate
      // decoded bytes per column the same way as the projected path — fixed
      // widths from the type, VARCHAR/nested falling back to encoded size.
      for (std::size_t ci = 0; ci < row_group.columns.size(); ++ci) {
        std::size_t decoded_width = 0;
        try {
          decoded_width = returned_types[ci].fixed_width_byte_size();
        } catch (...) {
          decoded_width = 0;
        }
        add_chunk(row_group.columns[ci], /*is_pure_filter=*/false, decoded_width);
      }
    } else {
      // Column count does not match returned_types (cannot safely align types to
      // chunks): keep the original parquet encoded-uncompressed sizing.
      for (auto const& chunk : row_group.columns) {
        auto const uncompressed = static_cast<std::size_t>(chunk.meta_data.total_uncompressed_size);
        estimate.output_bytes += uncompressed;
        estimate.decode_working_bytes += uncompressed;
        estimate.compressed_bytes +=
          static_cast<std::size_t>(chunk.meta_data.total_compressed_size);
      }
    }
    if (mapping) {
      auto extra                    = mapping->additional_bytes(row_count);
      estimate.output_bytes         = memory::saturating_add(estimate.output_bytes, extra);
      estimate.decode_working_bytes = memory::saturating_add(estimate.decode_working_bytes, extra);
    }
    auto const partition_bytes = row_count * partition_row_bytes;
    estimate.output_bytes += partition_bytes;
    estimate.decode_working_bytes += partition_bytes;
    for (auto const& virtual_column : _plan->virtual_columns) {
      std::size_t bytes         = 0;
      std::size_t working_bytes = 0;
      if (virtual_column.kind == scan_plan::parquet_virtual_column_kind::FILENAME) {
        auto const filename = estimate_filename_column_size(row_count, file_path.size());
        bytes               = filename.output_bytes;
        working_bytes       = filename.working_bytes;
      } else {
        bytes         = memory::saturating_mul(row_count, sizeof(std::uint64_t));
        working_bytes = bytes;
        // Per-row file value, INT64 positions, their sum and a stored column can coexist
        // with the output.
        if (scan_plan::is_row_lineage(virtual_column.kind))
          working_bytes = memory::saturating_mul(bytes, std::size_t{5});
      }
      estimate.decode_working_bytes =
        memory::saturating_add(estimate.decode_working_bytes, working_bytes);
      bool const appears_in_output = std::any_of(
        _plan->output_layout.begin(), _plan->output_layout.end(), [&](auto const& entry) {
          return entry.source == scan_plan::output_entry::DATA &&
                 entry.idx == virtual_column.materialized_idx;
        });
      if (appears_in_output) {
        estimate.output_bytes = memory::saturating_add(estimate.output_bytes, bytes);
      }
    }
    if (metadata_only) {
      // Row sequence pieces can coexist with their concatenated column. Identity
      // repetition and residual selection also need maps/scratch and output buffers.
      estimate.decode_working_bytes = memory::saturating_add(
        memory::saturating_mul(estimate.decode_working_bytes, std::size_t{2}),
        memory::saturating_mul(row_count, std::size_t{17}));
    } else if (_plan->has_user_virtual_columns()) {
      bool source_index = false;
      bool row_index    = false;
      bool filename     = false;
      for (auto const& column : _plan->virtual_columns) {
        row_index |= scan_plan::reads_row_position(column.kind);
        source_index |= column.kind != scan_plan::parquet_virtual_column_kind::FILE_ROW_NUMBER;
        filename |= column.kind == scan_plan::parquet_virtual_column_kind::FILENAME;
      }
      // Decode and filtered output may coexist; residual selection can likewise retain M
      // while copying it. This is a filter-copy budget, not the old row-group concat floor.
      estimate.decode_working_bytes =
        memory::saturating_mul(estimate.decode_working_bytes, std::size_t{2});
      // Reader provenance before/after filtering; selection map + BOOL mask; normalized
      // carrier. Virtual output (including the INT64 row cast) was charged above.
      std::size_t const per_row = 2 * (4 * source_index + 8 * row_index) + 8 + 1 +
                                  (_plan->carrier_batch_index ? 1 : 0) + (filename ? 8 : 0);
      estimate.decode_working_bytes = memory::saturating_add(
        estimate.decode_working_bytes, memory::saturating_mul(row_count, per_row));
      // Source lookup entries, concatenated dictionary, string scalar/pairs/offsets,
      // and reader offsets. Charge once per RG (conservative when
      // several RGs share one source); 64-bit filename offsets are covered above even
      // when only the combined split crosses the large-string threshold.
      auto const dictionary_bytes =
        filename
          ? memory::saturating_add(memory::saturating_mul(file_path.size(), std::size_t{3}), 128)
          : std::size_t{32};
      estimate.decode_working_bytes = memory::saturating_add(
        estimate.decode_working_bytes, memory::saturating_add(dictionary_bytes, 1024));
    }
    return estimate;
  };

  auto out             = std::make_unique<parquet_file_scan_info>();
  out->file_metadata   = file_metadata;
  out->original_schema = resolved_metadata->original_schema;
  out->arrow_schema    = resolved_metadata->arrow_schema;
  out->file_path       = file_path;
  out->file_index      = file_index;
  out->datasource      = std::move(sirius_ds);
  out->reader_options  = std::move(file_options);
  if (mapping) out->reader_options = std::move(mapped_reader_options);
  out->field_mapping           = mapping;
  out->stores_row_lineage      = stores_row_lineage;
  out->carrier_unavailable     = carrier_unavailable;
  out->disable_filter_pushdown = disable_filter_pushdown;
  // Only virtual-column scans use reader positions for deletion. Other Iceberg
  // scans retain interval deletion before query predicate evaluation.
  out->position_filter_eligible =
    _source_kind == parquet_source_kind::ICEBERG && _plan->has_user_virtual_columns() &&
    (_static_pushdown_expression || _sirius_dynamic_filters) && !stats_filter_unsafe && !mapping &&
    !metadata_only && !_plan->has_partitions() &&
    // Reader positions need cuDF's general reader: not on a bulk-route context (the same
    // decision prefers_bulk_materialize takes for the split).
    (!out->datasource || !sirius::io::prefers_bulk_read(*out->datasource)) &&
    (!_duckdb_filter_expression || safe_before_file_visibility(*_duckdb_filter_expression));
  if (out->position_filter_eligible && _static_pushdown_expression) {
    // The reader filter is the statistics expression; reuse its translation.
    out->static_reader_filter_ready = ast_expression.has_value();
  }
  out->row_groups.reserve(row_group_indices.size());
  for (auto const rg_idx : row_group_indices) {
    auto const estimate = rg_contribution(metadata.row_groups[rg_idx]);
    out->row_groups.push_back({rg_idx,
                               estimate.output_bytes,
                               estimate.decode_working_bytes,
                               estimate.compressed_bytes,
                               metadata.row_groups[rg_idx].num_rows});
  }

  out->partition_values = std::move(partition_values);
  auto input_identity   = file_path + "|footer=" + std::to_string(footer_len);
  if (_info->read_views && _info->contract_id != 0) {
    auto const& entry = _info->read_views->entry(_info->contract_id);
    if (auto const& evidence = entry.physical_evidence) {
      std::call_once(_evidence_index_once, [this] {
        _evidence_index_by_file = make_read_view_evidence_index(_file_paths);
      });
      auto const evidence_index =
        _evidence_index_by_file.empty() ? file_index : _evidence_index_by_file[file_index];
      if (evidence_index >= evidence->size.size() ||
          evidence_index >= evidence->last_modified.size() ||
          evidence_index >= evidence->size_present.size() ||
          evidence_index >= evidence->last_modified_present.size() ||
          evidence_index >= evidence->etag.size()) {
        throw std::logic_error(
          "physical read-view evidence does not match the bound file inventory");
      }
      if (evidence->size_present[evidence_index]) {
        input_identity += "|size=" + std::to_string(evidence->size[evidence_index]);
      }
      if (evidence->last_modified_present[evidence_index]) {
        input_identity +=
          "|last_modified=" + std::to_string(evidence->last_modified[evidence_index]);
      }
      if (!evidence->etag[evidence_index].empty()) {
        input_identity += "|etag=" + evidence->etag[evidence_index];
      }
    }
  }
  // A byte-range split holds only the row groups its ranges own, so it is a different input
  // from a whole-file read of the same file.
  if (!_info->reads_whole_file(file_index)) {
    for (auto const& [start, length] : _info->resolved_file_ranges[file_index]) {
      input_identity += "|range=" + std::to_string(start) + "+" + std::to_string(length);
    }
  }
  auto validation           = profile.validation;
  constexpr auto schema_bit = static_cast<std::size_t>(later_check::schema_per_file);
  if (probe_lake_input && validation.test(schema_bit) &&
      counters->lake_input_for_testing(file_path, lake_input_point::split_schema)) {
    validation.reset(schema_bit);
  }
  out->set_contract_payload(
    _info->contract_id,
    {{_info->contract_id, 0, std::move(input_identity), profile.profile, validation}},
    {{file_metadata,
      out->datasource,
      std::nullopt,
      _info->profiles,
      std::make_shared<parquet_input_approval const>(
        parquet_input_approval{footer_len,
                               std::move(retained),
                               resolved_metadata,
                               resolved_metadata->built_for_identity})}});

  return out;
}

//===----------------------------------------------------------------------===//
// materialize_table — ports read_table_from_metadata
//===----------------------------------------------------------------------===//
/// Whether gathering output DATA positions preserves the position contract expected by
/// assemble_scan_output. Virtual and duplicate layouts need the complete M-space table; a simple
/// layout is safe only when its gathered DATA columns retain the same leading positions.
bool parquet_scan_core::can_project_during_filter() const noexcept
{
  if (_plan->has_user_virtual_columns()) { return false; }
  std::size_t gathered_position = 0;
  for (auto const& entry : _plan->output_layout) {
    if (entry.source != scan_plan::output_entry::DATA) { continue; }
    if (entry.idx != gathered_position) { return false; }
    ++gathered_position;
  }
  return true;
}

namespace {

// Upload small CPU metadata arrays once; the host storage must remain alive until
// the copy completes. This wait protects staging lifetime, not a device-value check.
column_data_buffer upload_metadata(void const* data,
                                   std::size_t bytes,
                                   ::cuda::stream_ref stream,
                                   ::cuda::mr::device_resource_ref mr)
{
  auto buffer = copy_column_data_buffer(data, bytes, stream, mr);
  stream.sync();
  return buffer;
}

template <typename T>
std::unique_ptr<cudf::column> metadata_column(std::vector<T> const& values,
                                              cudf::type_id type,
                                              ::cuda::stream_ref stream,
                                              ::cuda::mr::device_resource_ref mr)
{
  return std::make_unique<cudf::column>(
    cudf::data_type{type},
    static_cast<cudf::size_type>(values.size()),
    upload_metadata(values.data(), values.size() * sizeof(T), stream, mr),
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr),
    0);
}

std::unique_ptr<cudf::column> source_dictionary(std::vector<row_group_slice const*> const& sources,
                                                scan_plan::parquet_virtual_column_kind kind,
                                                ::cuda::stream_ref stream,
                                                ::cuda::mr::device_resource_ref mr)
{
  if (kind == scan_plan::parquet_virtual_column_kind::FILE_INDEX) {
    std::vector<uint64_t> values;
    values.reserve(sources.size());
    for (auto const* source : sources) {
      values.push_back(source->file_index);
    }
    return metadata_column(values, cudf::type_id::UINT64, stream, mr);
  }
  std::vector<int64_t> offsets{0};
  std::string chars;
  for (auto const* source : sources) {
    chars.append(source->file_path);
    offsets.push_back(static_cast<int64_t>(chars.size()));
  }
  // Use wide offsets when the aggregate dictionary crosses cuDF's string threshold.
  auto offsets_column = [&]() {
    if (chars.size() >= static_cast<std::size_t>(cudf::strings::get_offset64_threshold())) {
      return metadata_column(offsets, cudf::type_id::INT64, stream, mr);
    }
    std::vector<int32_t> narrow(offsets.begin(), offsets.end());
    return metadata_column(narrow, cudf::type_id::INT32, stream, mr);
  }();
  return cudf::make_strings_column(
    static_cast<cudf::size_type>(sources.size()),
    std::move(offsets_column),
    strings_data_buffer(upload_metadata(chars.data(), chars.size(), stream, mr)),
    0,
    cudf::create_null_mask(0, cudf::mask_state::UNALLOCATED, stream, mr));
}

// No reader runs in this mode. Build constant identities for whole sources,
// and only build row sequences when the query actually needs original positions.
std::unique_ptr<cudf::table> synthesize_metadata_rows(scan_plan const& plan,
                                                      parquet_split_info const& split,
                                                      ::cuda::stream_ref stream,
                                                      ::cuda::mr::device_resource_ref mr)
{
  bool const needs_rows =
    std::any_of(plan.virtual_columns.begin(), plan.virtual_columns.end(), [](auto const& column) {
      return column.kind == scan_plan::parquet_virtual_column_kind::FILE_ROW_NUMBER;
    });
  std::vector<row_group_slice const*> sources;
  std::vector<cudf::size_type> counts;
  std::vector<std::pair<int64_t, int64_t>> row_runs;
  int64_t total_rows = 0;
  for (auto const& slice : split.rg_slices) {
    int64_t count            = 0;
    int64_t offset           = 0;
    std::size_t prefix_index = 0;
    auto const first_run     = row_runs.size();
    for (auto const index : slice.row_group_indices) {
      auto const rows = slice.file_metadata->row_groups.at(index).num_rows;
      count += rows;
      if (needs_rows) {
        // Only metadata synthesis needs host offsets. The file row counts have
        // already been validated; reader-mode uses cuDF's original row indices.
        while (prefix_index < static_cast<std::size_t>(index)) {
          offset += slice.file_metadata->row_groups[prefix_index++].num_rows;
        }
        if (rows > 0) {
          if (row_runs.size() > first_run &&
              row_runs.back().first + row_runs.back().second == offset) {
            row_runs.back().second += rows;
          } else {
            row_runs.emplace_back(offset, rows);
          }
        }
      }
    }
    if (count > std::numeric_limits<cudf::size_type>::max() - total_rows) {
      throw sirius::internal_exception("parquet metadata scan exceeds cuDF row capacity");
    }
    total_rows += count;
    if (count > 0) {
      sources.push_back(&slice);
      counts.push_back(static_cast<cudf::size_type>(count));
    }
  }
  auto const rows = static_cast<cudf::size_type>(total_rows);
  std::vector<std::unique_ptr<cudf::column>> columns;
  if (plan.carrier_batch_index) {
    if (rows == 0) {
      columns.push_back(cudf::make_empty_column(cudf::type_id::INT8));
    } else {
      cudf::numeric_scalar<int8_t> zero(0, true, stream, mr);
      columns.push_back(cudf::make_column_from_scalar(zero, rows, stream, mr));
    }
  }
  std::unique_ptr<cudf::column> repetitions;
  for (auto const& column : plan.virtual_columns) {
    if (scan_plan::is_row_lineage(column.kind))
      throw sirius::internal_exception("parquet metadata scan does not produce row lineage");
    auto const type = column.kind == scan_plan::parquet_virtual_column_kind::FILENAME
                        ? cudf::type_id::STRING
                      : column.kind == scan_plan::parquet_virtual_column_kind::FILE_ROW_NUMBER
                        ? cudf::type_id::INT64
                        : cudf::type_id::UINT64;
    if (rows == 0) {
      columns.push_back(cudf::make_empty_column(type));
    } else if (column.kind == scan_plan::parquet_virtual_column_kind::FILE_ROW_NUMBER) {
      std::vector<std::unique_ptr<cudf::column>> pieces;
      std::vector<cudf::column_view> views;
      cudf::numeric_scalar<int64_t> step(1, true, stream, mr);
      for (auto const& [offset, count] : row_runs) {
        cudf::numeric_scalar<int64_t> begin(offset, true, stream, mr);
        pieces.push_back(
          cudf::sequence(static_cast<cudf::size_type>(count), begin, step, stream, mr));
        views.push_back(pieces.back()->view());
      }
      columns.push_back(pieces.size() == 1 ? std::move(pieces.front())
                                           : cudf::concatenate(views, stream, mr));
    } else if (sources.size() == 1) {
      if (column.kind == scan_plan::parquet_virtual_column_kind::FILENAME) {
        cudf::string_scalar value(sources.front()->file_path, true, stream, mr);
        columns.push_back(cudf::make_column_from_scalar(value, rows, stream, mr));
      } else {
        cudf::numeric_scalar<uint64_t> value(sources.front()->file_index, true, stream, mr);
        columns.push_back(cudf::make_column_from_scalar(value, rows, stream, mr));
      }
    } else {
      if (!repetitions) { repetitions = metadata_column(counts, cudf::type_id::INT32, stream, mr); }
      auto dictionary = source_dictionary(sources, column.kind, stream, mr);
      auto repeated =
        cudf::repeat(cudf::table_view{{dictionary->view()}}, repetitions->view(), stream, mr);
      auto repeated_columns = repeated->release();
      columns.push_back(std::move(repeated_columns.front()));
    }
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

struct provenance_columns {
  bool source = false;
  bool row    = false;
};

provenance_columns requested_provenance(scan_plan const& plan)
{
  provenance_columns result;
  for (auto const& column : plan.virtual_columns) {
    result.row |= scan_plan::reads_row_position(column.kind);
    result.source |= column.kind != scan_plan::parquet_virtual_column_kind::FILE_ROW_NUMBER;
  }
  return result;
}

/// `_row_id` or `_last_updated_sequence_number` of each decoded row: the value its file stores
/// for it, else the one the file's manifest entry implies, NULL for a file without row ids.
std::unique_ptr<cudf::column> row_lineage_column(
  scan_plan::parquet_virtual_column_kind kind,
  std::vector<row_group_slice const*> const& sources,
  std::span<std::optional<file_row_lineage> const> lineage,
  cudf::column const* source,
  cudf::column const* row,
  std::unique_ptr<cudf::column> stored,
  cudf::size_type rows,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr)
{
  bool const row_id = kind == scan_plan::parquet_virtual_column_kind::ROW_ID;
  std::vector<int64_t> values;
  std::vector<uint8_t> known;
  for (auto const* slice : sources) {
    if (slice->file_index >= lineage.size())
      throw sirius::internal_exception("parquet provenance: source has no row lineage entry");
    auto const& file = lineage[slice->file_index];
    values.push_back(!file ? 0 : row_id ? file->first_row_id : file->sequence_number);
    known.push_back(file.has_value());
  }
  std::unique_ptr<cudf::column> inherited;
  if (!source) {
    if (sources.size() != 1) {
      throw sirius::internal_exception(
        "parquet provenance: missing source index for multiple sources");
    }
    cudf::numeric_scalar<int64_t> value(values.front(), known.front() != 0, stream, mr);
    inherited = cudf::make_column_from_scalar(value, rows, stream, mr);
  } else {
    auto dictionary = metadata_column(values, cudf::type_id::INT64, stream, mr);
    if (std::find(known.begin(), known.end(), 0) != known.end()) {
      auto valid         = metadata_column(known, cudf::type_id::BOOL8, stream, mr);
      auto [mask, nulls] = cudf::bools_to_mask(valid->view(), stream, mr);
      dictionary->set_null_mask(std::move(*mask), nulls);
    }
    auto gathered = cudf::gather(cudf::table_view{{dictionary->view()}},
                                 source->view(),
                                 cudf::out_of_bounds_policy::DONT_CHECK,
                                 stream,
                                 mr);
    inherited     = std::move(gathered->release().front());
  }
  if (row_id) {
    auto const position =
      cudf::cast(row->view(), cudf::data_type{cudf::type_id::INT64}, stream, mr);
    inherited = cudf::binary_operation(inherited->view(),
                                       position->view(),
                                       cudf::binary_operator::ADD,
                                       cudf::data_type{cudf::type_id::INT64},
                                       stream,
                                       mr);
  }
  if (!stored) return inherited;
  if (stored->type().id() != cudf::type_id::INT64)
    throw sirius::internal_exception("parquet provenance: stored row lineage is not INT64");
  return cudf::replace_nulls(stored->view(), inherited->view(), stream, mr);
}

/// R = [optional source, optional row, physical columns]. Move physical owners into M,
/// then append virtual columns in plan order. The reader-local source dictionary keeps
/// bound identity even when earlier files or row groups were pruned.
std::unique_ptr<cudf::table> normalize_provenance(
  std::unique_ptr<cudf::table> decoded,
  scan_plan const& plan,
  std::vector<row_group_slice const*> const& sources,
  provenance_columns flags,
  ::cuda::stream_ref stream,
  ::cuda::mr::device_resource_ref mr,
  gpu_row_positions* positions                             = nullptr,
  field_id_mapping const* mapping                          = nullptr,
  std::span<std::optional<file_row_lineage> const> lineage = {},
  stored_lineage stored                                    = {})
{
  using kind                 = scan_plan::parquet_virtual_column_kind;
  auto const rows            = decoded->num_rows();
  auto input                 = decoded->release();
  std::size_t physical_start = 0;
  std::unique_ptr<cudf::column> source;
  std::unique_ptr<cudf::column> row;
  auto take_index = [&](cudf::type_id type) {
    if (physical_start >= input.size() || input[physical_start]->type().id() != type ||
        input[physical_start]->null_count() != 0) {
      throw sirius::internal_exception("parquet provenance: unexpected reader index column");
    }
    return std::move(input[physical_start++]);
  };
  if (flags.source) { source = take_index(cudf::type_id::INT32); }
  if (flags.row) { row = take_index(cudf::type_id::UINT64); }
  input.erase(input.begin(), input.begin() + physical_start);
  // The reader appended the lineage columns the file stores, `_row_id` first.
  auto take_stored = [&](bool present) -> std::unique_ptr<cudf::column> {
    if (!present) return nullptr;
    if (input.empty())
      throw sirius::internal_exception("parquet provenance: stored row lineage was not decoded");
    auto column = std::move(input.back());
    input.pop_back();
    return column;
  };
  auto stored_sequence_number = take_stored(stored.sequence_number.has_value());
  auto stored_row_id          = take_stored(stored.row_id.has_value());
  if (mapping) {
    auto mapped = mapping->apply(
      owning_table_view{std::make_unique<cudf::table>(std::move(input))}, rows, stream, mr);
    input = mapped.table.release(stream, mr)->release();
  }
  std::vector<std::unique_ptr<cudf::column>> output;
  if (plan.carrier_batch_index) {
    // The unused carrier supplies only cardinality, never a user-visible type.
    input.clear();
    if (rows == 0) {
      output.push_back(cudf::make_empty_column(cudf::type_id::INT8));
    } else {
      cudf::numeric_scalar<int8_t> zero(0, true, stream, mr);
      output.push_back(cudf::make_column_from_scalar(zero, rows, stream, mr));
    }
  } else {
    if (input.size() != plan.data_columns.size()) {
      throw sirius::internal_exception("parquet provenance: physical width differs from scan plan");
    }
    output = std::move(input);
  }
  for (auto const& column : plan.virtual_columns) {
    if (rows == 0) {
      auto const type = column.kind == kind::FILENAME     ? cudf::type_id::STRING
                        : column.kind == kind::FILE_INDEX ? cudf::type_id::UINT64
                                                          : cudf::type_id::INT64;
      output.push_back(cudf::make_empty_column(type));
      continue;
    }
    if (column.kind == scan_plan::parquet_virtual_column_kind::FILE_ROW_NUMBER) {
      output.push_back(cudf::cast(row->view(), cudf::data_type{cudf::type_id::INT64}, stream, mr));
      continue;
    }
    if (scan_plan::is_row_lineage(column.kind)) {
      output.push_back(row_lineage_column(
        column.kind,
        sources,
        lineage,
        source.get(),
        row.get(),
        std::move(column.kind == kind::ROW_ID ? stored_row_id : stored_sequence_number),
        rows,
        stream,
        mr));
      continue;
    }
    if (!source) {
      if (sources.size() != 1) {
        throw sirius::internal_exception(
          "parquet provenance: missing source index for multiple sources");
      }
      if (column.kind == scan_plan::parquet_virtual_column_kind::FILENAME) {
        cudf::string_scalar value(sources.front()->file_path, true, stream, mr);
        output.push_back(cudf::make_column_from_scalar(value, rows, stream, mr));
      } else {
        cudf::numeric_scalar<uint64_t> value(sources.front()->file_index, true, stream, mr);
        output.push_back(cudf::make_column_from_scalar(value, rows, stream, mr));
      }
      continue;
    }
    auto dictionary = source_dictionary(sources, column.kind, stream, mr);
    auto gathered   = cudf::gather(cudf::table_view{{dictionary->view()}},
                                 source->view(),
                                 cudf::out_of_bounds_policy::DONT_CHECK,
                                 stream,
                                 mr);
    auto columns    = gathered->release();
    output.push_back(std::move(columns.front()));
  }
  if (positions) {
    positions->rows           = std::move(row);
    positions->source_indices = std::move(source);
    for (auto const* slice : sources) {
      gpu_row_positions::source binding;
      binding.file      = slice->file_path;
      binding.file_rows = slice->file_metadata->num_rows;
      uint64_t offset   = 0;
      std::size_t next  = 0;
      for (auto group : slice->row_group_indices) {
        if (group < 0 || static_cast<std::size_t>(group) < next ||
            static_cast<std::size_t>(group) >= slice->file_metadata->row_groups.size())
          throw sirius::internal_exception("parquet provenance: invalid input row groups");
        while (next < static_cast<std::size_t>(group))
          offset += slice->file_metadata->row_groups[next++].num_rows;
        auto const count = slice->file_metadata->row_groups[next++].num_rows;
        if (count > 0) binding.ranges.emplace_back(offset, offset + count);
        offset += count;
      }
      positions->sources.push_back(std::move(binding));
    }
  }
  return std::make_unique<cudf::table>(std::move(output));
}

/// Which reader columns (D order) the plan carries as DICTIONARY32, or empty when none is.
/// The column names @p expr references, or nullopt when it references a column by index.
std::optional<std::unordered_set<std::string>> filter_column_names(
  cudf::ast::expression const& expr)
{
  std::unordered_set<std::string> names;
  bool by_index      = false;
  auto const collect = [&](auto const& self, cudf::ast::expression const& node) -> void {
    if (auto const* operation = dynamic_cast<cudf::ast::operation const*>(&node)) {
      for (auto const& operand : operation->get_operands()) {
        self(self, operand.get());
      }
    } else if (auto const* named = dynamic_cast<cudf::ast::column_name_reference const*>(&node)) {
      names.insert(named->get_column_name());
    } else if (dynamic_cast<cudf::ast::column_reference const*>(&node) != nullptr) {
      by_index = true;
    }
  };
  collect(collect, expr);
  if (by_index) { return std::nullopt; }
  return names;
}

/// The data columns the reader returns as DICTIONARY32: those the plan carries that @p filter, the
/// reader's row filter, does not reference. A reader that names its dictionary columns still
/// transcodes those; an older one transcodes nothing under a row filter, so it is asked for none.
std::vector<bool> dictionary_reader_positions(scan_plan const& plan,
                                              std::vector<std::size_t> const& dictionary_outputs,
                                              cudf::ast::expression const* filter)
{
  std::unordered_set<std::string> filtered;
  if (filter != nullptr) {
    if constexpr (!parquet_reader_names_dictionary_columns) { return {}; }
    auto names = filter_column_names(*filter);
    if (!names) { return {}; }
    filtered = std::move(*names);
  }
  std::vector<bool> positions;
  for (auto const output_idx : dictionary_outputs) {
    if (output_idx >= plan.output_layout.size()) { continue; }
    auto const& entry = plan.output_layout[output_idx];
    if (entry.source != scan_plan::output_entry::DATA || entry.idx >= plan.data_columns.size() ||
        filtered.contains(plan.data_columns[entry.idx].name)) {
      continue;
    }
    if (positions.empty()) { positions.assign(plan.data_columns.size(), false); }
    positions[entry.idx] = true;
  }
  return positions;
}

/// An older reader returns every flat string column as a dictionary once asked for one; decode
/// those the plan does not carry, before the scan's filter or projection reads them as strings, and
/// those whose keys exceed the carrier cap.
std::unique_ptr<cudf::table> decode_uncarried_dictionaries(std::unique_ptr<cudf::table> table,
                                                           std::vector<bool> const& carried,
                                                           ::cuda::stream_ref stream,
                                                           ::cuda::mr::device_resource_ref mr)
{
  auto columns = table->release();
  for (std::size_t idx = 0; idx < columns.size(); ++idx) {
    if (columns[idx]->type().id() != cudf::type_id::DICTIONARY32 ||
        (idx < carried.size() && carried[idx] &&
         sirius::dictionary_keys_bytes(*columns[idx]) <=
           sirius::dictionary_carrier_max_keys_bytes)) {
      continue;
    }
    columns[idx] = sirius::decode_dictionary_carrier(columns[idx]->view(), stream, mr);
  }
  return std::make_unique<cudf::table>(std::move(columns));
}

}  // namespace

filtered_table parquet_scan_core::materialize_metadata_to_table(
  scan_info const& info,
  cucascade::memory::memory_space const& space,
  ::cuda::stream_ref stream,
  bool like,
  std::shared_ptr<expression_query_caches const> cache,
  expression_query_policy policy,
  std::shared_ptr<visibility_bindings const> visibility,
  std::vector<required_visibility_input> visibility_owners,
  scan_execution_context execution)
{
  auto const& physical = dynamic_cast<parquet_split_info const&>(info);
  if (physical.field_mapping) {
    auto const& mapping = *physical.field_mapping;
    if (mapping.program().contract != _info->contract_id)
      throw transparent::classified_execution_error(transparent::late_failure_cause::certificate,
                                                    "mapped split belongs to another scan");
    for (auto const& slice : physical.rg_slices)
      if (slice.file_metadata != mapping.metadata()->file_metadata() || !slice.datasource ||
          slice.datasource->get_io_object().identity_cache_key() != mapping.identity())
        throw transparent::classified_execution_error(
          transparent::late_failure_cause::certificate,
          "mapped split does not match its approved file");
  }
  // Preserve mapped-split diagnostics before the generic certificate check.
  // Both checks consume retained evidence before either decoder is dispatched.
  auto required_checks =
    check_bit(later_check::footer_per_file) | check_bit(later_check::profile_per_file);
  if (_info->physical_schema || physical.field_mapping || _info->validate_declared_schema)
    required_checks |= check_bit(later_check::schema_per_file);
  if (!execution.validation ||
      !execution.validation->consume(info, _info->contract_id, required_checks))
    validate_split_for_gpu(_info->contract_id, required_checks, std::nullopt, info);
  std::call_once(_materializer_once, [&] {
    auto program                    = std::make_shared<materialization_program>();
    program->contract               = execution_contract();
    program->generation             = 1;
    program->catalogue              = _catalogue;
    program->predicates             = _catalogue->size();
    program->input_layout           = execution_layout(false);
    program->output_layout          = execution_layout(true);
    program->validate_output_schema = false;
    _default_mapping = std::make_shared<certified_mapping const>(program, _plan, _plan);
    _coverage        = {_catalogue, _reader_conjuncts};
    _default_reader  = default_reader{
      [this](auto const& split, auto const& inputs, auto const& target, auto task_stream, auto)
        -> decode_result {
        try {
          if (!split.reader_input) throw std::invalid_argument("default reader input missing");
          if (_info->declared) _info->declared->check_stop();
          decode_result decoded{
            decode_metadata_to_table(*split.reader_input,
                                     target,
                                     task_stream,
                                     inputs.like_swar_fastpath,
                                     inputs.expression_caches,
                                     inputs.expression_policy,
                                      {split.attempt, split.logical_input, split.stop}),
             {}};
          if (_info->declared) _info->declared->check_stop();
          return decoded;
        } catch (...) {
          if (!_info->declared) throw;
          auto const error = std::current_exception();
          // A mixed split has one decoder and its failure need not identify the source.
          if (std::ranges::any_of(split.slices, [&](auto const& slice) {
                return !_info->declared->endpoint_of(slice.file_index).empty();
              })) {
            leave_remote_read(*_info->declared, error);
          }
          note_declared_failure(*_info->declared, error);
          throw;
        }
      }};
  });
  auto mapping = _default_mapping;
  if (_decode_override || physical.field_mapping || visibility || physical.plan != _plan) {
    auto program = std::make_shared<materialization_program>(*_default_mapping->program);
    program->required_visibility = visibility;
    if (_decode_override) {
      program->input_types.emplace();
      for (auto const& column : physical.plan->data_columns)
        program->input_types->push_back(
          sirius::require_cudf_type(_info->returned_types.at(column.primary_idx)));
      for (auto const& column : physical.plan->virtual_columns)
        program->input_types->push_back(sirius::require_cudf_type(column.type));
      for (auto const& output : physical.plan->output_layout)
        program->output_types.push_back(
          output.source == scan_plan::output_entry::DATA
            ? program->input_types->at(output.idx)
            : sirius::require_cudf_type(physical.plan->partition_columns.at(output.idx).type));
      program->validate_output_schema = true;
    }
    mapping = std::make_shared<certified_mapping const>(
      std::move(program),
      physical.plan,
      physical.field_mapping ? std::shared_ptr<void const>(physical.field_mapping)
                             : std::shared_ptr<void const>(_plan),
      physical.field_mapping);
  }
  prepared_split prepared;
  prepared.info         = info.weak_from_this().lock();
  prepared.reader_input = &info;
  prepared.plan         = physical.plan;
  prepared.slices       = physical.rg_slices;
  prepared.dependencies = info.dependencies();
  if (!prepared.info) {
    // Standalone callers can pass uniquely owned metadata. Retain one snapshot
    // for retirement; production shared scan_info needs no row-group copies.
    struct metadata_snapshot {
      std::vector<row_group_slice> slices;
      std::vector<split_dependencies> dependencies;
    };
    auto retained = std::make_shared<metadata_snapshot>(
      physical.rg_slices,
      std::vector<split_dependencies>(info.dependencies().begin(), info.dependencies().end()));
    prepared.slices         = retained->slices;
    prepared.dependencies   = retained->dependencies;
    prepared.metadata_owner = std::move(retained);
  }
  prepared.partition_values = physical.partition_values;
  prepared.logical_input =
    execution.logical_input ? execution.logical_input : reinterpret_cast<uintptr_t>(&info);
  prepared.attempt = execution.attempt;
  prepared.stop    = execution.stop;
  if (_decode_override) {
    auto domain = std::make_shared<lineage_domain>();
    std::unordered_map<std::string, std::size_t> files;
    bool unambiguous_indices = true;
    for (auto const& slice : physical.rg_slices) {
      auto [entry, inserted] = files.emplace(slice.file_path, domain->files.size());
      auto const index       = entry->second;
      if (inserted) {
        domain->files.push_back({slice.file_path, slice.file_metadata->num_rows});
        prepared.virtual_file_indices.push_back(slice.file_index);
      } else {
        if (domain->files[index].rows != slice.file_metadata->num_rows)
          throw std::invalid_argument("repeated input file has inconsistent row count");
        unambiguous_indices &= prepared.virtual_file_indices[index] == slice.file_index;
      }
      int64_t offset    = 0;
      std::size_t group = 0;
      for (auto selected : slice.row_group_indices) {
        if (selected < 0 || static_cast<std::size_t>(selected) < group ||
            static_cast<std::size_t>(selected) >= slice.file_metadata->row_groups.size())
          throw std::invalid_argument(
            "decoder input row groups must be ordered unique and in range");
        while (group < static_cast<std::size_t>(selected))
          offset += slice.file_metadata->row_groups[group++].num_rows;
        auto count = slice.file_metadata->row_groups[group++].num_rows;
        if (count) domain->file_runs.push_back({index, offset, count});
        offset += count;
      }
    }
    // A repeated file can have different query source indices. In that case a
    // decoder must supply FILE_INDEX itself; physical file identity cannot prove it.
    if (!unambiguous_indices) prepared.virtual_file_indices.clear();
    prepared.input_domain = std::move(domain);
  }
  materializer_inputs inputs;
  inputs.visibility          = std::move(visibility_owners);
  inputs.coverage            = _coverage;
  inputs.mapping             = std::move(mapping);
  inputs.expression_policy   = policy;
  inputs.like_swar_fastpath  = like;
  inputs.expression_caches   = cache;
  inputs.phase               = materialization_phase::decoded;
  inputs.validation          = (_decode_override || physical.requires_row_positions)
                                 ? validation_policy::qualified_lineage
                                 : validation_policy::legacy_iceberg;
  auto mr                    = ::cuda::mr::device_resource_ref(space.get_default_allocator());
  auto result                = _decode_override
                                 ? materialize_shared(prepared, inputs, _decode_override, space, stream, mr)
                                 : _default_reader->materialize(prepared, inputs, space, stream, mr);
  result.batch.attempt       = prepared.attempt;
  result.batch.logical_input = prepared.logical_input;
  if (_decode_override)
    result.batch.lineage_record = std::make_shared<row_lineage const>(std::move(result.lineage));
  if (_decode_override && _plan->has_partitions() &&
      (!result.batch.execution || !result.batch.execution->projection_complete))
    result.batch.partition_values =
      std::make_shared<std::vector<std::string> const>(physical.partition_values);
  return std::move(result.batch);
}

filtered_table parquet_scan_core::decode_metadata_to_table(
  op::scan::scan_info const& info,
  const cucascade::memory::memory_space& mem_space,
  ::cuda::stream_ref stream,
  bool like_swar_fastpath,
  std::shared_ptr<const expression_query_caches> expression_caches,
  expression_query_policy policy,
  scan_execution_context execution)
{
  auto const& split                = static_cast<parquet_split_info const&>(info);
  bool const disable_reader_filter = split.reader_filter_disabled(mem_space.get_device_id());

  // The channel's filters as of this decode. Only a split that allows pushdown gives them to the
  // reader as a row filter. A key range needs no pushdown (it reads the footer's integer bounds
  // itself), so a split whose pushdown is off still takes the snapshot for that.
  sirius::op::dynamic_filter_snapshot dynamic_snapshot;
  if (split.requires_row_positions) {
    if (!disable_reader_filter && split.position_filter_snapshot) {
      dynamic_snapshot = *split.position_filter_snapshot;
    }
  } else if (_sirius_dynamic_filters && _sirius_dynamic_filters->has_filters()) {
    dynamic_snapshot = _sirius_dynamic_filters->snapshot();
  }

  // What a plain read takes: the split's files, less the row groups a membership filter's key
  // range rules out (key_range_pruning.hpp). Only a split read as the file stores it is tested:
  // not one with a field mapping, which reads its columns under other names and types, nor one
  // that needs row positions. A scan that skips is a plain Parquet scan (see the constructor) and
  // gets neither, so the two tests only make that hold in every build.
  std::vector<key_range_column> range_columns;
  if (_skips_by_key_range && !split.field_mapping && !split.requires_row_positions &&
      !dynamic_snapshot.empty()) {
    range_columns = key_range_columns(dynamic_snapshot, *split.plan, _info->returned_types);
  }
  // The names the reader is given, and how many columns the plan takes from it, decide which
  // file column each range is about.
  auto read = sources_left_by_key_ranges(
    split, range_columns, split.reader_options->get_column_names(), _plan->data_columns.size());
  if (read.tested != 0 && _info->profiles->counters) {
    auto& counters = *_info->profiles->counters;
    counters.key_range_row_groups_tested.fetch_add(read.tested, std::memory_order_relaxed);
    counters.key_range_row_groups_skipped.fetch_add(read.skipped, std::memory_order_relaxed);
  }
  if (read.skipped != 0) {
    SIRIUS_LOG_DEBUG(
      "[parquet_gpu_ingestible] dynamic filter key range: {} -> {} row group(s) in {} file(s)",
      read.planned,
      read.planned - read.skipped,
      split.rg_slices.size());
  }

  // Nothing to read: the all-pruned fallback split (parquet_batch_coalescer::flush), whose
  // every slice carries zero row groups, or a split whose every row group a key range ruled
  // out. Don't express that via set_row_groups — the meaning of an empty per-source vector has
  // flipped between cudf versions ("all row groups" vs "none"). Instead bound the read to zero
  // rows against the footer metadata alone: cudf builds the schema-correct empty table without
  // touching data pages, and it flows through the normal filter / partition / projection
  // assembly below.
  bool const nothing_to_read = read.nothing_left();
  auto opts                  = *split.reader_options;
  if (nothing_to_read) { opts.set_num_rows(0); }

  // Per-task AST translation for reader-side row-group + row pushdown. set_filter
  // is gated on translation success AND on the per-batch disable_filter_pushdown
  // flag (set when the FLBA-decimal probe failed). When pushdown does not engage
  // — disabled, translation fails, or the split has nothing to read (zero rows
  // need no reader filter; skipping keeps GPU AST translation off that path) —
  // the row filter is left for post_filter_and_project to apply post-decode. The
  // translated cuDF AST (`ast_expression`) must outlive read_parquet; the
  // borrowed Sirius AST and the translator are only needed during translation.
  std::optional<gpu_expression_translator::translated_expression> ast_expression = std::nullopt;
  std::optional<gpu_expression_translator::translated_expression> dynamic_ast_expression =
    std::nullopt;
  cudf::ast::expression const* reader_filter_root = nullptr;

  // Null-free conjuncts only; the dynamic-filter block below is unaffected.
  if (_static_pushdown_expression && !disable_reader_filter && !nothing_to_read) {
    auto sirius_filter_ast = sirius::ast::from_duckdb(*_static_pushdown_expression);
    D_ASSERT(sirius_filter_ast != nullptr);
    auto name_resolver = [plan = split.plan](duckdb::idx_t ref_index) -> std::string {
      return plan->batch_column_name(ref_index);
    };
    gpu_expression_translator translator(stream, cudf::get_current_device_resource_ref());
    ast_expression = translator.translate_expression_with_names(*sirius_filter_ast, name_resolver);
    if (ast_expression) { reader_filter_root = &ast_expression->back(); }
  }

  if (!dynamic_snapshot.empty() && !disable_reader_filter && !nothing_to_read) {
    if (ast_expression) {
      reader_filter_root = merge_dynamic_filters_into_ast(ast_expression->tree,
                                                          reader_filter_root,
                                                          dynamic_snapshot,
                                                          *split.plan,
                                                          mem_space.get_device_id());
    } else {
      dynamic_ast_expression.emplace();
      reader_filter_root = merge_dynamic_filters_into_ast(dynamic_ast_expression->tree,
                                                          /*existing_root=*/nullptr,
                                                          dynamic_snapshot,
                                                          *split.plan,
                                                          mem_space.get_device_id());
      if (!reader_filter_root) { dynamic_ast_expression.reset(); }
    }
  }

  if (reader_filter_root) { opts.set_filter(*reader_filter_root); }

  ::cuda::mr::device_resource_ref mr_ref(mem_space.get_default_allocator());
  std::unique_ptr<cudf::table> table;
  std::unique_ptr<gpu_row_positions> positions;
  if (split.read_mode == parquet_read_mode::METADATA_ONLY) {
    if (split.source_kind != parquet_source_kind::PLAIN_PARQUET ||
        !_plan->has_user_virtual_columns() || _sirius_dynamic_filters ||
        (!_plan->carrier_batch_index && !_plan->data_columns.empty())) {
      throw sirius::internal_exception("parquet metadata scan: ineligible split");
    }
    table = synthesize_metadata_rows(*_plan, split, stream, mr_ref);
  } else if (_plan->has_user_virtual_columns()) {
    auto flags = requested_provenance(*_plan);
    // Unfiltered batches retain their cheaper interval mapping. Only actual reader
    // selection creates a new need for per-row positions at the delete boundary.
    if (split.requires_row_positions && reader_filter_root) {
      positions    = std::make_unique<gpu_row_positions>();
      flags.row    = true;
      flags.source = true;
    }
    std::vector<row_group_slice const*> bindings;
    std::vector<std::unique_ptr<cudf::io::datasource>> sources;
    std::vector<cudf::io::parquet::FileMetaData> metadatas;
    std::vector<std::vector<cudf::size_type>> row_groups;
    for (auto const& slice : split.rg_slices) {
      if (!nothing_to_read && slice.row_group_indices.empty()) { continue; }
      bindings.push_back(&slice);
      sources.push_back(slice.datasource ? cudf::io::datasource::create(slice.datasource.get())
                                         : cudf::io::datasource::create(slice.file_path));
      metadatas.push_back(*slice.file_metadata);
      row_groups.push_back(slice.row_group_indices);
    }
    // Source identity is constant for a single source, even after filtering.
    // Original row positions come directly from cuDF, including pruned/filtered reads.
    if (bindings.size() == 1) { flags.source = false; }
    // A file an UPDATE or a compaction wrote stores lineage for the rows it carried over.
    // Such a file is read through its field mapping, one file a batch, by column index.
    stored_lineage stored;
    auto const& lineage = _info->resolved_file_lineage;
    for (auto const* binding : bindings) {
      // A file without a first row id has no row lineage, whatever it stores.
      if (binding->file_index >= lineage.size() || !lineage[binding->file_index]) continue;
      auto const found = find_stored_lineage(*_plan, *binding->file_metadata);
      if (!found.row_id && !found.sequence_number) continue;
      if (bindings.size() != 1 || !split.field_mapping || !opts.get_column_indices())
        throw sirius::internal_exception(
          "parquet scan: a file that stores row lineage is not read alone by column index");
      stored       = found;
      auto indices = *opts.get_column_indices();
      for (auto const& index : {stored.row_id, stored.sequence_number})
        if (index) indices.push_back(*index);
      opts.set_column_indices(std::move(indices));
    }
    opts.enable_prepend_source_index_column(flags.source);
    opts.enable_prepend_row_index_column(flags.row);
    if (auto const& counters = _info->profiles->counters;
        counters && counters->track_units && counters->parquet_positions_for_testing)
      counters->parquet_positions_for_testing(flags.row, flags.source);
    if (!nothing_to_read) { opts.set_row_groups(std::move(row_groups)); }
    _reader_calls.fetch_add(1, std::memory_order_relaxed);
    if (_info->profiles->counters)
      for (auto const* slice : bindings)
        _info->profiles->counters->reader_call(slice->file_path);
    auto result =
      cudf::io::read_parquet(std::move(sources), std::move(metadatas), opts, stream, mr_ref);
    table = normalize_provenance(std::move(result.tbl),
                                 *_plan,
                                 bindings,
                                 flags,
                                 stream,
                                 mr_ref,
                                 positions.get(),
                                 split.field_mapping.get(),
                                 lineage,
                                 stored);
    if (_info->profiles->counters)
      for (auto const* slice : bindings)
        _info->profiles->counters->parquet_phase(slice->file_path, false);
  } else {
    // materialize_parquet picks the route: a bulk hybrid scan (hybrid_scan_reader
    // for one file, hybrid_scan_multifile for several) when every slice's backend
    // prefers it, otherwise read_parquet.  Both routes apply `opts`' row filter
    // identically, so `reader_applied_full_filter` below stays route-independent.
    // The all-pruned split is left to read_parquet: it has no row groups to
    // enumerate, and set_num_rows(0) already builds the schema-correct empty
    // table without touching a data page. `read` holds what is left to read after the key ranges.
    bool const bulk = !nothing_to_read && prefers_bulk_materialize(read.sources, opts);
    // Asked for dictionaries, the general route transcodes a column's dictionary pages without
    // building its strings. The hybrid readers of the bulk route build them and encode them, and a
    // field mapping reads by column index, so those reads stay on strings; a carrier's consumers
    // accept its STRING form.
    auto const dictionary_positions =
      bulk || split.field_mapping
        ? std::vector<bool>{}
        : dictionary_reader_positions(*split.plan, _info->dictionary_outputs, reader_filter_root);
    if (!dictionary_positions.empty()) {
      std::vector<std::string> names;
      for (std::size_t idx = 0; idx < dictionary_positions.size(); ++idx) {
        if (dictionary_positions[idx]) { names.push_back(split.plan->data_columns[idx].name); }
      }
      request_dictionary_columns(opts, std::move(names));
    }
    if (!nothing_to_read && _info->profiles->counters)
      for (auto const slice : read.slices)
        _info->profiles->counters->reader_call(split.rg_slices[slice].file_path);
    _reader_calls.fetch_add(1, std::memory_order_relaxed);
    if (bulk) {
      // The split's byte ranges were computed for the row groups it was planned with, one vector
      // per slice. After a skip a file keeps its vector only if it kept every row group; the
      // others get an empty one, which has the ranges derived for the row groups left.
      auto ranges = split.column_chunk_byte_ranges();
      std::vector<std::vector<cudf::io::text::byte_range_info>> left;
      if (read.skipped != 0) {
        left.resize(read.sources.size());
        for (std::size_t i = 0; i < read.sources.size(); ++i) {
          auto const slice = read.slices[i];
          if (slice < ranges.size() && read.sources[i].row_group_indices.size() ==
                                         split.rg_slices[slice].row_group_indices.size()) {
            left[i] = ranges[slice];
          }
        }
        ranges = left;
      }
      table = materialize_parquet(read.sources, opts, ranges, stream, mr_ref);
    } else {
      std::vector<std::unique_ptr<cudf::io::datasource>> cudf_sources;
      std::vector<cudf::io::parquet::FileMetaData> metadatas;
      std::vector<std::vector<cudf::size_type>> rg_per_src;
      cudf_sources.reserve(read.sources.size());
      metadatas.reserve(read.sources.size());
      rg_per_src.reserve(read.sources.size());
      for (std::size_t i = 0; i < read.sources.size(); ++i) {
        auto const& slice = split.rg_slices[read.slices[i]];
        cudf_sources.push_back(slice.datasource
                                 ? cudf::io::datasource::create(slice.datasource.get())
                                 : cudf::io::datasource::create(slice.file_path));
        metadatas.push_back(*slice.file_metadata);
        rg_per_src.push_back(std::move(read.sources[i].row_group_indices));
      }
      // The general route reads as it decodes, so it needs the row-group selection
      // on the options; the hybrid readers take it as a call argument instead.
      if (!nothing_to_read) { opts.set_row_groups(std::move(rg_per_src)); }
      table = std::move(
        cudf::io::read_parquet(std::move(cudf_sources), std::move(metadatas), opts, stream, mr_ref)
          .tbl);
    }
    if (!dictionary_positions.empty()) {
      table = decode_uncarried_dictionaries(std::move(table), dictionary_positions, stream, mr_ref);
    }
    if (split.field_mapping) {
      auto rows = table->num_rows();
      table = split.field_mapping->apply(owning_table_view(std::move(table)), rows, stream, mr_ref)
                .table.release(stream, mr_ref);
    }
    if (!nothing_to_read && _info->profiles->counters)
      for (auto const slice : read.slices)
        _info->profiles->counters->parquet_phase(split.rg_slices[slice].file_path, false);
  }
  if (_info->declared && _info->declared->observer && !nothing_to_read &&
      split.read_mode == parquet_read_mode::READER) {
    _info->declared->observer->decodes.fetch_add(1, std::memory_order_relaxed);
  }

  if (auto const& counters = _info->profiles->counters;
      counters && counters->track_units && counters->parquet_filter_for_testing) {
    counters->parquet_filter_for_testing(opts.get_filter().has_value(), table->num_rows());
  }

  // Hive-partition scans assemble inline here: partition_values are per-split
  // (carried on parquet_split_info) and do not travel to the pipeline-shared
  // post_filter info. Apply the row filter first when pushdown did not, then
  // inject the partition columns and project to the output layout, so the
  // result is fully ROW_FILTERED_AND_PROJECTED and the shared consumer skips
  // completed work. `sirius_filter_ast` must outlive `exec` — the evaluator borrows it.

  // The reader discharged the row filter only if it pushed the WHOLE predicate.
  // After a partial push the dropped conjuncts still have to be applied below.
  bool const reader_applied_full_filter =
    ast_expression.has_value() && _static_pushdown_is_complete;

  if (_plan->has_partitions()) {
    auto progress = decoded_execution(ast_expression.has_value(), false);
    materialization_program program;
    program.contract               = execution_contract();
    program.generation             = 1;
    program.catalogue              = _catalogue;
    program.predicates             = _catalogue->size();
    program.validate_output_schema = false;
    auto batch                     = std::make_unique<materialized_batch>();
    batch->contract                = program.contract;
    batch->generation              = program.generation;
    batch->table                   = owning_table_view{std::move(table)};
    batch->rows                    = batch->table.num_rows();
    batch->logical_schema_complete = true;
    batch->visibility_complete     = true;  // The adapter retains its visibility boundary.
    batch->whole_static_complete   = progress.whole_static_complete;
    batch->predicates              = std::move(progress.predicates);
    semantic_options options;
    options.policy             = policy;
    options.like_swar_fastpath = like_swar_fastpath;
    options.expression_caches  = expression_caches;
    options.logical_input =
      execution.logical_input ? execution.logical_input : reinterpret_cast<uintptr_t>(&info);
    options.attempt = execution.attempt;
    if (can_project_during_filter()) options.filter_projection = output_data_positions(*_plan);
    materialization_steps steps;
    steps.residual = [&](materialized_batch& b) {
      if (auto const& counters = _info->profiles->counters;
          counters && counters->track_units && counters->scan_residual_for_testing)
        (void)residual_against(b.predicates);
      apply_materialization_residual(b, program, options, stream, mr_ref);
    };
    steps.projection = [&](materialized_batch& b) {
      apply_materialization_projection(
        b, program, *_plan, split.partition_values, options, stream, mr_ref);
    };
    auto const unjoined = detail::prepare_unjoined_failure();
    try {
      finish_materialization_in_place(*batch, program, steps);
    } catch (...) {
      detail::retire_reads(batch, stream, unjoined);
      throw;
    }
    auto result = filtered_table{std::move(batch->table), filter_state::ROW_FILTERED_AND_PROJECTED};
    result.execution               = decoded_execution(ast_expression.has_value(), true);
    result.execution->layout_width = result.table.n_columns();
    return result;
  }

  auto const state = reader_applied_full_filter ? op::scan::filter_state::ROW_FILTERED
                                                : op::scan::filter_state::UNFILTERED;
  auto result      = op::scan::filtered_table{owning_table_view{std::move(table)}, state};
  result.execution = decoded_execution(ast_expression.has_value(), false);
  result.execution->layout_width = result.table.n_columns();
  result.execution->positions    = positions                   ? row_position_state::per_row
                                   : reader_filter_root        ? row_position_state::lost
                                   : _requires_file_visibility ? row_position_state::runs
                                                               : row_position_state::none;
  result.row_positions           = std::move(positions);
  return result;
}

//===----------------------------------------------------------------------===//
// post_filter_and_project — post-decode filter + non-partition projection
//===----------------------------------------------------------------------===//
// Hive-partition scans are fully assembled in materialize_table (it owns the
// per-split partition values) and return ROW_FILTERED_AND_PROJECTED, so they
// never reach here. This path therefore only applies a pending row filter and a
// non-partition projection; partition injection is unreachable.

void parquet_scan_core::record_resident_execution(filtered_table& batch) const
{
  auto translated =
    select_execution_record(nullptr,
                            {batch.state, batch.predicate_columns, batch.predicates_enforced},
                            _catalogue->residual(),
                            execution_contract(),
                            1);
  auto& record    = translated.facts;
  record.producer = execution_record_producer::resident;
  // Invalid legacy answers retain their established fallback. Qualified resident
  // facts otherwise drive the same shared decision as freshly decoded batches.
  record.authoritative       = !translated.shadow_mismatch;
  record.visibility_complete = true;
  record.layout              = execution_layout(record.projection_complete);
  record.layout_width        = batch.table.n_columns();
  record.positions =
    batch.state == filter_state::ROW_FILTERED ? row_position_state::lost : row_position_state::none;
  batch.execution = std::move(record);
}

uint64_t parquet_scan_core::execution_contract() const noexcept
{
  return _info->physical_contract.contract_id ? _info->physical_contract.contract_id
         : _info->contract_id                 ? _info->contract_id
                                              : reinterpret_cast<uintptr_t>(this);
}

std::shared_ptr<void const> parquet_scan_core::execution_layout(bool assembled) const
{
  return assembled ? std::shared_ptr<void const>(_plan, &_plan->output_layout)
                   : std::shared_ptr<void const>(_plan, &_plan->data_columns);
}

std::unique_ptr<sirius::ast::node> parquet_scan_core::residual_against(
  std::span<predicate_progress const> progress) const
{
  auto residual = _catalogue->residual().against_progress(progress);
  if (auto const& counters = _info->profiles->counters;
      counters && counters->track_units && counters->scan_residual_for_testing) {
    std::vector<std::size_t> pending;
    for (std::size_t id = 0; id < _catalogue->residual().size(); ++id)
      if (std::none_of(progress.begin(), progress.end(), [&](auto const& p) {
            return p.conjunct == id && p.stage == predicate_stage::enforced;
          }))
        pending.push_back(id);
    counters->scan_residual_for_testing(pending);
  }
  return residual;
}

scan_execution_record parquet_scan_core::decoded_execution(bool static_filter_applied,
                                                           bool assembled) const
{
  scan_execution_record record;
  record.contract                = execution_contract();
  record.generation              = 1;
  record.producer                = execution_record_producer::parquet;
  record.authoritative           = true;
  record.logical_schema_complete = true;
  record.visibility_complete     = !_requires_file_visibility;
  record.projection_complete     = assembled;
  record.layout                  = execution_layout(assembled);
  record.whole_static_complete   = assembled || _catalogue->residual().empty() ||
                                 (static_filter_applied && _static_pushdown_is_complete);
  // Whole completion needs no per-conjunct allocation. Partial coverage retains IDs.
  if (static_filter_applied && !record.whole_static_complete)
    for (auto id : _reader_conjuncts)
      record.predicates.push_back({id, predicate_stage::enforced, {}});
  return record;
}

std::unique_ptr<sirius::ast::node> parquet_scan_core::remaining_residual(
  filtered_table const& input) const
{
  auto const progress = execution_progress(input);
  return progress.whole_static_complete ? nullptr : residual_against(progress.predicates);
}

scan_execution_record parquet_scan_core::execution_progress(filtered_table const& input) const
{
  execution_requirements required;
  if (input.required_visibility) required.visibility = *input.required_visibility;
  required.layout = execution_layout(input.execution && input.execution->projection_complete);
  if (input.execution && input.execution->authoritative && _requires_file_visibility &&
      !input.required_visibility)
    throw std::invalid_argument("Iceberg result omitted certified visibility requirements");
  auto selected =
    select_execution_record(input.execution ? &*input.execution : nullptr,
                            {input.state, input.predicate_columns, input.predicates_enforced},
                            _catalogue->residual(),
                            execution_contract(),
                            1,
                            &required);
  if (selected.used_producer &&
      (!selected.facts.layout_width || *selected.facts.layout_width != input.table.n_columns()))
    throw std::invalid_argument("scan execution record layout mismatch");
  if (!selected.used_producer && input.execution && input.execution->layout_width &&
      *input.execution->layout_width != input.table.n_columns())
    selected.shadow_mismatch = true;
  if (auto const& counters = _info->profiles->counters) {
    if (selected.shadow_mismatch)
      counters->execution_record_shadow_mismatches.fetch_add(1, std::memory_order_relaxed);
    if (selected.shadow_coverage_added)
      counters->execution_record_shadow_coverage_added.fetch_add(1, std::memory_order_relaxed);
    if (counters->track_units && counters->scan_execution_for_testing)
      counters->scan_execution_for_testing(selected.used_producer, selected.facts);
  }
  return std::move(selected.facts);
}

bool parquet_scan_core::can_serve_cached_view() const noexcept
{
  return !_plan->has_partitions() && !_plan->has_user_virtual_columns() &&
         !_plan->output_layout.empty() &&
         std::ranges::all_of(_plan->output_layout, [](auto const& entry) {
           return entry.source == scan_plan::output_entry::DATA;
         });
}

std::optional<cached_view_layout> parquet_scan_core::view_layout(
  filtered_table const& input, std::span<std::size_t const> elided) const
{
  bool const assembled = input.execution && input.execution->authoritative
                           ? input.execution->projection_complete
                           : input.state == filter_state::ROW_FILTERED_AND_PROJECTED;
  if (!can_serve_cached_view() || assembled) { return std::nullopt; }
  auto const width  = input.table.n_columns();
  auto const prefix = output_prefix_width();
  if (width != _plan->data_columns.size() &&
      !(input.state == filter_state::ROW_FILTERED && prefix && width == *prefix)) {
    return std::nullopt;
  }
  cached_view_layout layout;
  layout.output_columns.reserve(_plan->output_layout.size());
  layout.projected_columns.reserve(_plan->output_layout.size());
  for (std::size_t ordinal = 0; ordinal < _plan->output_layout.size(); ++ordinal) {
    auto const& entry = _plan->output_layout[ordinal];
    if (entry.idx >= width ||
        std::ranges::find(input.predicate_columns, entry.idx) != input.predicate_columns.end()) {
      return std::nullopt;
    }
    auto const column = static_cast<cudf::size_type>(entry.idx);
    layout.output_columns.push_back(column);
    if (std::ranges::find(elided, ordinal) == elided.end()) {
      layout.projected_columns.push_back(column);
    }
  }
  // All-elided scans still need the existing row-count carrier for substitution.
  if (layout.projected_columns.empty()) { layout.projected_columns = layout.output_columns; }
  layout.residual = remaining_residual(input);
  return layout;
}

std::unique_ptr<cudf::table> parquet_scan_core::post_filter_and_project(
  filtered_table&& source,
  ::cucascade::memory::memory_space const& mem_space,
  ::cuda::stream_ref stream,
  bool like_swar_fastpath,
  std::shared_ptr<const expression_query_caches> expression_caches,
  std::unique_ptr<cudf::column>* survivors,
  std::span<std::size_t const> elided,
  expression_query_policy policy)
{
  // Consume every owner, including delete-set bindings, at the rvalue boundary.
  auto input = std::move(source);
  ::cuda::mr::device_resource_ref mr(mem_space.get_default_allocator());
  auto const progress = execution_progress(input);
  materialization_program program;
  program.contract               = execution_contract();
  program.generation             = 1;
  program.validate_output_schema = false;
  program.predicates             = _catalogue->size();
  program.catalogue              = _catalogue;
  auto batch                     = std::make_unique<materialized_batch>();
  batch->contract                = program.contract;
  batch->generation              = program.generation;
  batch->rows                    = input.table.num_rows();
  batch->logical_schema_complete = true;
  if (input.execution && input.execution->authoritative) {
    program.required_visibility = input.required_visibility;
    program.input_layout        = execution_layout(false);
    program.output_layout       = execution_layout(true);
    batch->layout               = progress.layout;
    batch->visibility_applied   = progress.visibility_applied;
    batch->visibility_complete  = progress.visibility_complete;
  } else {
    batch->visibility_complete = true;
  }
  batch->whole_static_complete = progress.whole_static_complete;
  batch->predicates            = progress.predicates;
  batch->projection_complete   = progress.projection_complete;
  batch->table                 = std::move(input.table);
  batch->lineage_record        = std::move(input.lineage_record);
  semantic_options options;
  options.policy             = policy;
  options.like_swar_fastpath = like_swar_fastpath;
  options.expression_caches  = std::move(expression_caches);
  options.survivors          = survivors;
  options.elided             = elided;
  options.attempt            = input.attempt;
  options.logical_input      = input.logical_input;
  if (can_project_during_filter()) options.filter_projection = output_data_positions(*_plan);
  materialization_steps steps;
  steps.residual = [&](materialized_batch& b) {
    if (auto const& counters = _info->profiles->counters;
        counters && counters->track_units && counters->scan_residual_for_testing)
      (void)residual_against(b.predicates);
    apply_materialization_residual(b, program, options, stream, mr);
  };
  steps.projection = [&](materialized_batch& b) {
    if (_plan->has_partitions() && !input.partition_values)
      throw sirius::internal_exception(
        "[parquet_scan_core::post_filter_and_project] a partitioned scan reached the "
        "post-decode projection");
    apply_materialization_projection(
      b,
      program,
      *_plan,
      input.partition_values ? *input.partition_values : std::vector<std::string>{},
      options,
      stream,
      mr);
  };
  auto const unjoined = detail::prepare_unjoined_failure();
  try {
    finish_materialization_in_place(*batch, program, steps);
  } catch (...) {
    detail::retire_reads(batch, stream, unjoined);
    throw;
  }
  return batch->table.release(stream, mr);
}

bool parquet_scan_core::output_assembly_is_leading_identity() const noexcept
{
  // output_is_leading_prefix means assemble_scan_output only keeps a leading prefix: no partition
  // columns to synthesize and output_layout reads data columns 0..N-1 in order, with any
  // pure-filter columns trailing. (Its other false case, the empty count(*) layout, can never reach
  // the transactional steal: such scans have no carrier targets.)
  return output_is_leading_prefix(*_plan);
}

std::optional<std::size_t> parquet_scan_core::output_prefix_width() const noexcept
{
  return scan::output_prefix_width(*_plan);
}

//===----------------------------------------------------------------------===//
// materialized_column_order
//===----------------------------------------------------------------------===//
std::vector<std::size_t> parquet_scan_core::materialized_column_order() const
{
  return _plan->columns.materialized_primary_indices;
}

}  // namespace sirius::op::scan
