// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/paimon/deduplicate.hpp"

#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/row_lineage.hpp"

#include <cudf/aggregation.hpp>
#include <cudf/binaryop.hpp>
#include <cudf/column/column.hpp>
#include <cudf/concatenate.hpp>
#include <cudf/copying.hpp>
#include <cudf/merge.hpp>
#include <cudf/reduction.hpp>
#include <cudf/scalar/scalar.hpp>
#include <cudf/stream_compaction.hpp>
#include <cudf/utilities/error.hpp>

#include <rmm/device_uvector.hpp>
#include <rmm/mr/limiting_resource_adaptor.hpp>

#include <cuda/memory_resource>

#include <optional>
#include <span>
#include <stdexcept>
#include <system_error>

namespace sirius::op::scan::paimon_parquet {
namespace {
// Owners of borrowed table views, scalars and transient predicates must survive
// unwinding into the stream retirement boundary. Normal phase transitions use
// ordered frees on stream.
struct reduction_state {
  std::vector<std::unique_ptr<cudf::table>> outputs;
  std::unique_ptr<cudf::table> packed, merged, winners;
  std::unique_ptr<cudf::column> lhs, rhs, mask;
  std::unique_ptr<cudf::scalar> flag;
  std::vector<cudf::numeric_scalar<int8_t>> kinds;
  std::vector<int64_t> endpoints;
  std::optional<rmm::device_uvector<int64_t>> keys;
};

void reduce_validated_groups(reduction_state& state,
                             auto join,
                             merge_layout const& plan,
                             std::vector<decoded_merge_file> const& files,
                             ::cuda::stream_ref stream,
                             rmm::device_async_resource_ref mr,
                             scan_manager::preparation_stop_token stop,
                             merge_stats* stats);

void require(bool ok, char const* reason)
{
  if (!ok) throw std::runtime_error(reason);
}

// Only fixed-width columns reach here. Adjacent slices can borrow the same
// storage only if every column (including its validity mask) is contiguous.
std::optional<cudf::table_view> borrow_run(std::span<cudf::table_view const> parts)
{
  auto const& first = parts.front();
  if (parts.size() == 1) return first;
  std::vector<cudf::column_view> columns;
  columns.reserve(first.num_columns());
  for (cudf::size_type i = 0; i < first.num_columns(); ++i) {
    auto const base      = first.column(i);
    cudf::size_type rows = 0, nulls = 0;
    for (auto const& part : parts) {
      auto const col = part.column(i);
      if (col.head() != base.head() || col.null_mask() != base.null_mask() ||
          col.offset() != int64_t{base.offset()} + rows)
        return std::nullopt;
      rows += col.size();
      // cudf::column_view::null_count() is an O(1) inline host read of _null_count (no stream
      // sync).
      nulls += col.null_count();
    }
    columns.emplace_back(base.type(), rows, base.head(), base.null_mask(), nulls, base.offset());
  }
  return cudf::table_view{columns};
}

// Pack the endpoints on the submitting stream. Read them back together
// instead of constructing and synchronizing a GPU scalar for each key.
void check_endpoints(reduction_state& state,
                     auto join,
                     merge_layout const& plan,
                     std::optional<int64_t>& previous_section,
                     merge_group const& group,
                     std::vector<decoded_merge_file> const& files,
                     std::vector<cudf::table_view> const& chunks,
                     ::cuda::stream_ref stream,
                     rmm::device_async_resource_ref mr)
{
  state.endpoints.resize(2 * chunks.size());
  auto& keys = state.keys.emplace(state.endpoints.size(), stream, mr);
  for (std::size_t i = 0; i < chunks.size(); ++i) {
    auto col   = chunks[i].column(0);
    auto first = col.data<int64_t>();
    auto last  = first + (col.size() - 1);
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      keys.data() + 2 * i, first, sizeof(int64_t), cudaMemcpyDeviceToDevice, stream.get()));
    CUDF_CUDA_TRY(cudaMemcpyAsync(
      keys.data() + 2 * i + 1, last, sizeof(int64_t), cudaMemcpyDeviceToDevice, stream.get()));
  }
  CUDF_CUDA_TRY(cudaMemcpyAsync(state.endpoints.data(),
                                keys.data(),
                                state.endpoints.size() * sizeof(int64_t),
                                cudaMemcpyDeviceToHost,
                                stream.get()));
  detail::check_read_checkpoint(detail::read_checkpoint::COUNTS_COPY);
  join();
  state.keys.reset();
  previous_section =
    merge_detail::validate_endpoints(plan, previous_section, group, state.endpoints, [&](size_t i) {
      return files[i].batches.size();
    });
}
}  // namespace

std::vector<decoded_merge_file> split_merge_input(merge_layout const& layout,
                                                  lineage_domain const& domain,
                                                  cudf::table_view decoded,
                                                  ::cuda::stream_ref stream)
{
  if (layout.files.empty() || domain.files.size() != layout.files.size())
    throw std::invalid_argument("Missing Paimon MERGE positions");

  // Identity lineage can still describe pruned, reordered or overlapping
  // physical ranges. Require every row exactly once before joining adjacent
  // row groups into a single zero-copy view per file.
  std::vector<cudf::size_type> ranges;
  ranges.reserve(2 * layout.files.size());
  auto run            = domain.file_runs.begin();
  cudf::size_type end = 0;
  for (std::size_t i = 0; i < layout.files.size(); ++i) {
    auto const& file = layout.files[i];
    if (domain.files[i].identity != file.path || domain.files[i].rows != file.row_count)
      throw std::invalid_argument("Paimon MERGE file identity mismatch");
    if (file.row_count <= 0 || file.row_count > decoded.num_rows() - end)
      throw std::invalid_argument("Incomplete Paimon MERGE input");
    int64_t offset = 0;
    for (; run != domain.file_runs.end() && run->file == i; ++run) {
      if (run->first != offset || run->count <= 0 || run->count > file.row_count - offset)
        throw std::invalid_argument("Invalid Paimon MERGE row range");
      offset += run->count;
    }
    if (offset != file.row_count) throw std::invalid_argument("Incomplete Paimon MERGE file");
    ranges.push_back(end);
    end += static_cast<cudf::size_type>(offset);
    ranges.push_back(end);
  }
  if (run != domain.file_runs.end() || end != decoded.num_rows())
    throw std::invalid_argument("Extra Paimon MERGE input");

  auto parts = cudf::slice(decoded, ranges, stream);
  std::vector<decoded_merge_file> files;
  files.reserve(layout.files.size());
  for (std::size_t i = 0; i < layout.files.size(); ++i)
    files.push_back({domain.files[i].identity, {parts.at(i)}});
  return files;
}

owning_table_view merge_owned(merge_layout const& layout,
                              lineage_domain const& domain,
                              owning_table_view decoded,
                              std::size_t max_runs,
                              uint64_t reserved_bytes,
                              uint64_t workspace_bytes,
                              ::cuda::stream_ref stream,
                              rmm::device_async_resource_ref mr,
                              scan_manager::preparation_stop_token stop,
                              merge_stats& stats)
{
  if (stop.stop_requested())
    throw std::system_error(std::make_error_code(std::errc::operation_canceled));
  if (!reserved_bytes || workspace_bytes != reserved_bytes)
    throw std::length_error("Paimon MERGE workspace does not match reservation");
  if (!layout.decoded_bounds && layout.groups.size() != 1)
    throw std::invalid_argument("Expected one Paimon merge group");
  if (deduplicate_workspace(layout, max_runs) > workspace_bytes)
    throw std::length_error("Paimon MERGE workspace limit");
  auto const rows = decoded.view().num_rows();
  struct pending {
    owning_table_view input;
    rmm::mr::limiting_resource_adaptor device;
    reduction_state reduction;
    std::unique_ptr<cudf::table> output;
    pending(owning_table_view owner, rmm::device_async_resource_ref upstream, uint64_t bytes)
      : input(std::move(owner)),
        device(::cuda::mr::any_resource<::cuda::mr::device_accessible>{upstream}, bytes)
    {
    }
  };
  auto work     = std::make_unique<pending>(std::move(decoded), mr, workspace_bytes);
  auto unjoined = detail::prepare_unjoined_failure();
  merge_stats completed{};
  try {
    auto files = split_merge_input(layout, domain, work->input.view(), stream);
    // Admission sized this complete group before decode. Consume that grant
    // directly, independently of completion order and other groups' lifetimes.
    auto& outputs = work->reduction.outputs;
    reduce_validated_groups(
      work->reduction,
      [&] { detail::retire_reads(work, stream, unjoined); },
      layout,
      files,
      stream,
      rmm::device_async_resource_ref{work->device},
      stop,
      &completed);
    if (outputs.size() == 1) {
      work->output = std::move(outputs.front());
    } else {
      std::vector<cudf::table_view> sections;
      for (auto const& output : outputs)
        sections.push_back(output->view());
      rmm::device_async_resource_ref resource{work->device};
      work->output =
        cudf::concatenate(sections, stream, cudf::memory_resources{resource, resource});
    }
    detail::check_read_checkpoint(detail::read_checkpoint::PAYLOAD);
  } catch (...) {
    if (work) detail::retire_reads(work, stream, unjoined);
    throw;
  }
  detail::retire_reads(work, stream, unjoined);
  work->reduction = {};
  if (stop.stop_requested())
    throw std::system_error(std::make_error_code(std::errc::operation_canceled));
  auto view   = work->output->view();
  size_t runs = 0;
  for (auto const& section : layout.groups)
    runs += section.runs.size();
  if (completed.groups != layout.groups.size() || completed.runs != runs ||
      completed.input_rows != static_cast<uint64_t>(rows) ||
      completed.output_rows != static_cast<uint64_t>(view.num_rows()) ||
      static_cast<std::size_t>(view.num_columns()) != layout.payload.size() + 1)
    throw std::logic_error("Paimon MERGE output does not match the reserved group");
  owning_table_view result{std::move(work), view};
  stats = completed;
  return result;
}

namespace {
void reduce_validated_groups(reduction_state& state,
                             auto join,
                             merge_layout const& plan,
                             std::vector<decoded_merge_file> const& files,
                             ::cuda::stream_ref stream,
                             rmm::device_async_resource_ref mr,
                             scan_manager::preparation_stop_token stop,
                             merge_stats* stats)
{
  using op   = cudf::binary_operator;
  using cv   = cudf::column_view;
  using tv   = cudf::table_view;
  auto check = [&] {
    if (stop.stop_requested())
      throw std::system_error(std::make_error_code(std::errc::operation_canceled));
  };
  check();
  require(files.size() == plan.files.size(), "Paimon MERGE file count");
  cudf::memory_resources resources{mr, mr};
  auto pred = [&](cv lhs, auto const& rhs, op operation) {
    return cudf::binary_operation(
      lhs, rhs, operation, cudf::data_type{cudf::type_id::BOOL8}, stream, resources);
  };
  auto adjacent = [&](cv c, op operation) {
    auto slices = cudf::slice(c, {0, c.size() - 1, 1, c.size()}, stream);
    return pred(slices[0], slices[1], operation);
  };
  auto any_agg = cudf::make_any_aggregation<cudf::reduce_aggregation>();
  auto any     = [&](cv c) {
    state.flag.reset();
    state.flag =
      cudf::reduce(c, *any_agg, cudf::data_type{cudf::type_id::BOOL8}, stream, resources);
    auto const hit = static_cast<cudf::numeric_scalar<bool> const&>(*state.flag).value(stream);
    state.flag.reset();
    return hit;
  };
  using id = cudf::type_id;
  std::vector<cudf::data_type> types{
    cudf::data_type{id::INT64}, cudf::data_type{id::INT64}, cudf::data_type{id::INT8}};
  for (auto field : plan.payload) {
    if (field.type == merge_field::decimal64)
      types.emplace_back(id::DECIMAL64, field.scale);
    else
      types.emplace_back(field.type == merge_field::date ? id::TIMESTAMP_DAYS : id::INT64);
  }
  state.kinds.clear();
  state.kinds.reserve(3);
  auto const& insert_kind       = state.kinds.emplace_back(int8_t{0}, true, stream, resources);
  auto const& max_kind          = state.kinds.emplace_back(int8_t{3}, true, stream, resources);
  auto const& update_after_kind = state.kinds.emplace_back(int8_t{2}, true, stream, resources);
  merge_stats completed;
  auto& outputs = state.outputs;
  outputs.reserve(plan.groups.size());
  std::optional<int64_t> previous_section;
  for (auto const& group : plan.groups) {
    std::vector<tv> chunks;
    std::vector<std::size_t> run_ends;
    run_ends.reserve(group.runs.size());
    int64_t rows = 0;
    for (auto const& run : group.runs) {
      for (auto index : run) {
        check();
        auto const& input = plan.files[index];
        require(files[index].path == input.path, "Paimon MERGE file identity");
        auto const& file = files[index].batches;
        auto remaining   = input.row_count;
        for (auto batch : file) {
          check();
          require(static_cast<size_t>(batch.num_columns()) == types.size() &&
                    batch.num_rows() > 0 && batch.num_rows() <= remaining,
                  "Paimon MERGE batch shape");
          for (cudf::size_type i = 0; i < batch.num_columns(); ++i) {
            auto col = batch.column(i);
            require(col.type() == types[i] && (i >= 3 || !col.has_nulls()),
                    "Paimon MERGE type or null");
          }
          remaining -= batch.num_rows();
          rows += batch.num_rows();
          chunks.push_back(batch);
        }
        require(remaining == 0, "Paimon MERGE incomplete file");
      }
      run_ends.push_back(chunks.size());
    }
    check();
    // Pack only fragmented runs. One allocation per column across all
    // such runs avoids paying alignment and mask padding per small run.
    // Borrowed runs can come first: sequence, never run order, breaks ties.
    std::vector<tv> inputs, fragments;
    inputs.reserve(run_ends.size());
    std::vector<cudf::size_type> splits;
    cudf::size_type packed_rows = 0;
    std::size_t begin           = 0;
    for (auto end : run_ends) {
      check();
      auto parts = std::span{chunks}.subspan(begin, end - begin);
      if (auto view = borrow_run(parts)) {
        inputs.push_back(std::move(*view));
      } else {
        if (packed_rows) splits.push_back(packed_rows);
        for (auto const& part : parts)
          packed_rows += part.num_rows();
        fragments.insert(fragments.end(), parts.begin(), parts.end());
      }
      begin = end;
    }
    auto& packed = state.packed;
    auto& merged = state.merged;
    packed.reset();
    merged.reset();
    if (!fragments.empty()) {
      packed = cudf::concatenate(fragments, stream, resources);
      check();
      auto runs = cudf::split(packed->view(), splits, stream);
      inputs.insert(inputs.end(), runs.begin(), runs.end());
      completed.packed_rows += packed->num_rows();
    }
    require(inputs.size() == group.runs.size(), "Paimon MERGE run count");
    check();
    // Validate once per assembled run, including its internal boundaries,
    // instead of synchronizing the device for every individual batch.
    for (auto const& input : inputs) {
      check();
      if (input.num_rows() > 1) {
        state.mask.reset();
        state.mask           = adjacent(input.column(0), op::GREATER_EQUAL);
        auto const unordered = any(state.mask->view());
        state.mask.reset();
        require(!unordered, "Paimon MERGE unordered run");
      }
    }
    if (!plan.decoded_bounds || plan.groups.size() > 1)
      check_endpoints(state, join, plan, previous_section, group, files, chunks, stream, mr);
    check();
    if (inputs.size() > 1) {
      merged = cudf::merge(
        inputs, {0, 1}, {cudf::order::ASCENDING, cudf::order::DESCENDING}, {}, stream, resources);
      completed.merge_inputs += inputs.size();
      packed.reset();
    }
    check();
    auto t = merged ? merged->view() : inputs.front();
    require(t.num_rows() == rows, "Paimon MERGE lost versions");
    // Check losing versions as well. One reduction covers every chunk.
    state.lhs.reset();
    state.lhs = pred(t.column(2), insert_kind, op::LESS);
    state.rhs.reset();
    state.rhs = pred(t.column(2), max_kind, op::GREATER);
    state.mask.reset();
    state.mask              = pred(state.lhs->view(), state.rhs->view(), op::LOGICAL_OR);
    auto const unknown_kind = any(state.mask->view());
    state.mask.reset();
    state.rhs.reset();
    state.lhs.reset();
    require(!unknown_kind, "Paimon MERGE unknown kind");
    if (merged) {
      state.lhs.reset();
      state.lhs = adjacent(t.column(0), op::EQUAL);
      state.rhs.reset();
      state.rhs = adjacent(t.column(1), op::EQUAL);
      state.mask.reset();
      state.mask           = pred(state.lhs->view(), state.rhs->view(), op::LOGICAL_AND);
      auto const ambiguous = any(state.mask->view());
      state.mask.reset();
      state.rhs.reset();
      state.lhs.reset();
      require(!ambiguous, "Paimon MERGE ambiguous sequence");
    }
    check();
    // Detect ties even among losers before collapsing a key. Suppress a
    // winning retraction only after the other versions have been discarded.
    std::vector<cv> selected{t.column(0)};
    selected.insert(selected.end(), t.begin() + 2, t.end());
    // A single validated run already has one version per key.
    auto& winners = state.winners;
    winners.reset();
    if (merged) {
      winners = cudf::unique(tv{selected},
                             {0},
                             cudf::duplicate_keep_option::KEEP_FIRST,
                             cudf::null_equality::EQUAL,
                             stream,
                             resources);
      merged.reset();
      check();
    }
    auto w = winners ? winners->view() : tv{selected};

    state.lhs.reset();
    state.lhs = pred(w.column(1), insert_kind, op::EQUAL);
    state.rhs.reset();
    state.rhs = pred(w.column(1), update_after_kind, op::EQUAL);
    state.mask.reset();
    state.mask = pred(state.lhs->view(), state.rhs->view(), op::LOGICAL_OR);
    state.lhs.reset();
    state.rhs.reset();
    check();
    std::vector<cv> values{w.column(0)};
    values.insert(values.end(), w.begin() + 2, w.end());
    outputs.push_back(
      cudf::apply_retention_mask(tv{values}, state.mask->view(), stream, resources));
    check();
    state.mask.reset();
    winners.reset();
    packed.reset();
    completed.runs += inputs.size();
    ++completed.groups;
    completed.input_rows += rows;
    completed.output_rows += outputs.back()->num_rows();
  }
  state.kinds.clear();
  if (stats) *stats = completed;
}
}  // namespace

std::vector<std::unique_ptr<cudf::table>> deduplicate_groups(
  merge_layout const& plan,
  std::vector<decoded_merge_file> const& files,
  std::size_t max_runs,
  uint64_t workspace_bytes,
  ::cuda::stream_ref stream,
  rmm::device_async_resource_ref mr,
  scan_manager::preparation_stop_token stop,
  merge_stats* stats)
{
  if (stop.stop_requested())
    throw std::system_error(std::make_error_code(std::errc::operation_canceled));
  if (deduplicate_workspace(plan, files, max_runs) > workspace_bytes)
    throw std::length_error("Paimon MERGE workspace limit");
  auto state    = std::make_unique<reduction_state>();
  auto unjoined = detail::prepare_unjoined_failure();
  merge_stats completed{};
  try {
    reduce_validated_groups(
      *state,
      [&] { detail::retire_reads(state, stream, unjoined); },
      plan,
      files,
      stream,
      mr,
      stop,
      &completed);
  } catch (...) {
    if (state) detail::retire_reads(state, stream, unjoined);
    throw;
  }
  detail::retire_reads(state, stream, unjoined);
  if (stop.stop_requested())
    throw std::system_error(std::make_error_code(std::errc::operation_canceled));
  if (stats) *stats = completed;
  return std::move(state->outputs);
}
}  // namespace sirius::op::scan::paimon_parquet
