// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/paimon/append_scan.hpp"

#include "compression/spill_compression.hpp"
#include "log/logging.hpp"
#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/paimon/append_packed_source.hpp"
#include "op/scan/paimon/append_packing.hpp"
#include "op/scan/sirius_gpu_scan_operator.hpp"
#include "op/sirius_physical_sort_key_sample.hpp"
#include "op/sirius_physical_sort_sample.hpp"
#include "pipeline/sirius_pipeline.hpp"
#ifdef SIRIUS_PAIMON_DV
#include "op/scan/paimon/sdk_deletion_vectors.hpp"
#include "sirius/exception.hpp"
#endif
#ifdef SIRIUS_PAIMON_MOR
#include "op/scan/paimon/sdk_merge_decode.hpp"
#include "op/scan/paimon/sdk_merge_plan.hpp"
#endif

#include <cudf/column/column_factories.hpp>
#include <cudf/scalar/scalar.hpp>

#include <rmm/cuda_device.hpp>

#include <cucascade/memory/memory_space.hpp>
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cerrno>
#include <cstdlib>
#include <mutex>
#include <sstream>
#include <system_error>

namespace sirius::op::scan::paimon_parquet {
namespace {
using plan_ptr = std::shared_ptr<paimon_append_plan const>;
struct scan_binding final : ingestible_table_info {
  std::vector<std::string> names, paths;
  bool allows_cached_rows() const override { return false; }
  std::span<std::string const> column_names() const override { return names; }
  std::span<std::string const> file_paths() const override { return paths; }
  std::string display_name() const override { return paths.empty() ? "Paimon" : paths.front(); }
};

struct validator final : split_validator {
  bool accepts(scan_info const& info) const noexcept override
  {
    return append_identity(info).has_value();
  }
  split_validation_evidence inspect(split_validation_context const& ctx,
                                    scan_info const& info) const override
  {
    // Rows are selected rows. RAW (including DV) may prune every row group.
    auto g = append_identity(info);
    if (!g || !ctx.contract || g->contract != ctx.contract || ctx.required.any() || !g->scan_id ||
        !g->files || (!g->rows && g->merge) || g->snapshot_id <= 0)
      throw std::invalid_argument("Invalid scheduled Paimon group");
    return {};
  }
};

void finish_event(std::ostringstream& line)
{
  line << R"(,"pid":)" << ::getpid() << "}\n";
  if (!line) throw std::runtime_error("Cannot format Paimon trace");
}

void write_records(char const* path, std::string_view remaining)
{
  if (remaining.empty()) return;
  // Other scan and SQL workers append to the same local file. Retry EINTR,
  // and only continue partial writes that ended cleanly on a record newline.
  int fd;
  do {
    fd = ::open(path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0600);
  } while (fd < 0 && errno == EINTR);
  if (fd < 0) throw std::system_error(errno, std::generic_category(), "Open Paimon trace");
  int write_errno  = 0;
  bool short_write = false;
  while (!remaining.empty()) {
    ssize_t bytes;
    do {
      bytes = ::write(fd, remaining.data(), remaining.size());
    } while (bytes < 0 && errno == EINTR);
    if (bytes < 0) {
      write_errno = errno;
      break;
    }
    auto const count = static_cast<size_t>(bytes);
    if (count == 0 || (count < remaining.size() && remaining[count - 1] != '\n')) {
      short_write = true;
      break;
    }
    remaining.remove_prefix(count);
  }
  int const closed      = ::close(fd);
  int const close_errno = closed < 0 ? errno : 0;
  if (write_errno)
    throw std::system_error(write_errno, std::generic_category(), "Write Paimon trace");
  if (short_write) throw std::runtime_error("Short Paimon trace write");
  if (closed < 0)
    throw std::system_error(close_errno, std::generic_category(), "Close Paimon trace");
}

void write_event(char const* path, std::ostringstream& line)
{
  finish_event(line);
  auto record = std::move(line).str();
  write_records(path, record);
}

void trace_path(std::ostringstream& line, std::string const& path)
{
  for (unsigned char ch : path) {
    if (ch < 32) throw std::invalid_argument("Control character in Paimon trace path");
    if (ch == '"' || ch == '\\') line << '\\';
    line << ch;
  }
}

void trace_decode(prepared_group const& g,
                  uint64_t scan_id,
                  read_layout const* layout,
                  group_limits const& limits,
                  append_split const& original,
                  uint64_t scan_to_join_ns)
{
  auto path = std::getenv("SIRIUS_PAIMON_TRACE");
  if (!path || !*path) return;
  auto const& split = *g.split;
  SIRIUS_LOG_DEBUG(
    "Paimon scan {} unit {} granted host {} device {} accepted host {} d {} r {} p {} partition {}",
    scan_id,
    g.unit,
    g.granted_host,
    g.granted_device,
    g.charge.host_bytes,
    g.charge.decode_bytes(),
    g.charge.reduction_bytes,
    g.charge.delivery_bytes,
    g.charge.partition_bytes);
  std::ostringstream batch;
  for (size_t i = 0; i < g.charge.files; ++i) {
    auto const& f = split.files.at(g.first_file + i);
    auto& line    = batch;
    line << R"({"event":"decode","backend":"cudf","scan_id":)" << scan_id << R"(,"snapshot_id":)"
         << split.snapshot_id << R"(,"split_index":)" << split.split_index << R"(,"file_index":)"
         << g.first_file + i << R"(,"rows":)" << g.file_rows(i) << R"(,"file_rows":)"
         << f.row_count;
    if (!i && !g.row_groups) line << R"(,"device_read_bytes":0)";
    // One group measurement, never multiply it by the number of files.
    if (!i && g.metrics.device_read_bytes) {
      auto const& m = g.metrics;
      using ns      = std::chrono::nanoseconds;
      line << R"(,"device_read_bytes":)" << m.device_read_bytes << R"(,"device_read_wall_ns":)"
           << std::chrono::duration_cast<ns>(m.joined - m.issued).count() << R"(,"decode_join_ns":)"
           << std::chrono::duration_cast<ns>(m.retired - m.decode_begin).count();
    }
    if (!g.timings.empty()) {
      auto const& t     = g.timings.at(i);
      auto const submit = std::chrono::duration_cast<std::chrono::nanoseconds>(
                            g.metrics.decode_begin.time_since_epoch())
                            .count();
      if (submit < t.ready) throw std::logic_error("Missing Paimon decode submission");
      line << R"(,"prepare_task":)" << g.unit << R"(,"prepare_begin_ns":)" << t.begin
           << R"(,"open_ns":)" << t.open << R"(,"trailer_ns":)" << t.trailer
           << R"(,"footer_loads":)" << t.loads << R"(,"footer_read_ns":)" << t.fetch
           << R"(,"footer_parse_ns":)" << t.parse << R"(,"schema_ns":)" << t.schema
           << R"(,"row_group_ns":)" << t.row_groups << R"(,"ready_ns":)" << t.ready
           << R"(,"gpu_submit_ns":)" << submit << R"(,"ready_to_submit_ns":)" << submit - t.ready
           << R"(,"dv_begin_ns":)" << t.dv_begin << R"(,"dv_read_ns":)" << t.dv_read
           << R"(,"dv_bitmap_ns":)" << t.dv_bitmap << R"(,"dv_release_ns":)" << t.dv_release
           << R"(,"dv_end_ns":)" << t.dv_end;
    }
    if (layout) {
      auto file    = g.first_file + i;
      auto segment = layout->segment(file);
      line << R"(,"source_split_index":)" << segment << R"(,"source_file_index":)"
           << file - layout->start(segment);
      if (!i && limits.handle_share) {
        line << R"(,"attempted_files":)" << g.attempted_files << R"(,"accepted_files":)"
             << g.charge.files << R"(,"granted_host":)" << g.granted_host << R"(,"granted_device":)"
             << g.granted_device << R"(,"retained_device":)" << g.granted_device
             << R"(,"workspace_bytes":)" << g.charge.decode_bytes() - g.buffer_limit
             << R"(,"available_host":)" << g.available.host_bytes << R"(,"available_device":)"
             << g.available.device_bytes << R"(,"open_sources":)" << g.open_sources
             << R"(,"open_fds":)" << g.open_fds << R"(,"handle_share":)" << limits.handle_share
             << R"(,"execution_slots":)" << limits.execution_slots << R"(,"available_positions":)"
             << g.available.positions << R"(,"available_window":)" << g.available.window
             << R"(,"requested_files":)" << g.requested_files << R"(,"reserve_attempts":)"
             << g.reserve_attempts << R"(,"fd_errno":)" << g.fd_errno << R"(,"fd_retries":)"
             << g.fd_retries << R"(,"footer_bytes":)" << g.footer_bytes << R"(,"shrink":")"
             << g.shrink << R"(","prepare_ns":)" << g.prepare_ns << R"(,"scan_to_join_ns":)"
             << scan_to_join_ns << R"(,"projected_chunks":)" << g.projected_chunks
             << R"(,"group_row_groups":)" << g.row_groups;
      }
    }
    if (!original.partition.empty()) {
      line << R"(,"partition":[)";
      for (size_t j = 0; j < original.partition.size(); ++j) {
        auto const& part = original.partition[j];
        line << (j ? "," : "") << R"({"field_id":)" << part.field_id << R"(,"value":)"
             << (part.value ? std::to_string(*part.value) : "null") << "}";
      }
      line << "]";
    }
    line << R"(,"path":")";
    trace_path(line, f.path);
    line << R"(","field_ids":[)";
    for (size_t j = 0; j < split.projection().size(); ++j)
      line << (j ? "," : "") << split.fields[j].id;
    line << R"(],"contract":)" << g.contract_id() << R"(,"unit":)" << g.unit << R"(,"first_file":)"
         << g.first_file << R"(,"files":)" << g.charge.files << R"(,"device":)"
         << rmm::get_current_cuda_device().value() << R"(,"stream_joined":true,"row_groups":[)";
    auto const& groups = g.sources.at(i).row_group_indices;
    for (size_t j = 0; j < groups.size(); ++j)
      line << (j ? "," : "") << groups[j];
    line << "]";
#ifdef SIRIUS_PAIMON_DV
    if (split.admission == append_split::eligibility::raw_dv) {
      auto bits = std::get_if<std::vector<uint8_t>>(&g.deletions.at(i).mask);
      format_dv_trace_fields(line, bits);
    }
#endif
    finish_event(line);
    // Stream out in 64 KiB whole-record chunks to bound host RAM; if a later
    // chunk write fails, earlier flushed prefix records remain in the audit file.
    if (batch.tellp() >= 65536) {
      auto chunk = std::move(batch).str();
      batch      = std::ostringstream{};
      write_records(path, chunk);
    }
  }
  auto records = std::move(batch).str();
  write_records(path, records);
}

#ifdef SIRIUS_PAIMON_DV
// Failed stream retirement can retain the input inside apply_deletion_vectors.
// Anchor its allocator there too, and keep it until the filtered table is gone.
// Explicit `mr` allocations (run-window descriptors, compacted bitmap windows,
// the BOOL8 keep mask, and compacted output columns) are bounded by
// `reduction_bytes`. cuDF's transient O(rows) stream-compaction scratch
// (`dv_compaction_scratch_bytes(rows)`) uses
// `cudf::get_current_device_resource_ref()`, backed in task execution by the
// stream-attached reservation (after Parquet decode's caller-supplied
// `limits.workspace_bytes` + `compressed_bytes` have retired; e.g. `#3150`
// `paimon_connector.cpp` provisions 160 MiB on `raw_dv` vs 64 MiB on `raw`).
struct visibility_input {
  std::unique_ptr<decoded_group> decoded;
  rmm::mr::limiting_resource_adaptor device;
  visibility_input(std::unique_ptr<decoded_group> data,
                   ::cuda::mr::device_resource_ref mr,
                   size_t bytes)
    : decoded(std::move(data)),
      device(cuda::mr::any_resource<cuda::mr::device_accessible>{mr}, bytes)
  {
  }
};
struct visible_group {
  std::shared_ptr<visibility_input> input;
  owning_table_view output;
};

owning_table_view visible(std::unique_ptr<decoded_group> data,
                          ::cuda::stream_ref stream,
                          ::cuda::mr::device_resource_ref mr,
                          std::stop_token stop)
{
  auto const& g = data->source();
  if (g.selected_rows > g.charge.rows)
    throw std::logic_error("Pruned Paimon DV group exceeds grant");
  auto const selected_rows = g.selected_rows;
  auto emit_trace          = [&](cudf::size_type vis_rows) {
    if (auto path = std::getenv("SIRIUS_PAIMON_TRACE"); path && *path) {
      std::ostringstream line;
      line << R"({"event":"visibility","scan_id":)" << g.generation << R"(,"contract":)"
           << g.contract_id() << R"(,"unit":)" << g.unit << R"(,"snapshot_id":)"
           << g.split->snapshot_id << R"(,"split_index":)" << g.split->split_index
           << R"(,"first_file":)" << g.first_file << R"(,"files":)" << g.charge.files
           << R"(,"rows":)" << selected_rows << R"(,"visible_rows":)" << vis_rows
           << R"(,"deleted_rows":)" << selected_rows - static_cast<uint64_t>(vis_rows);
      write_event(path, line);
    }
  };
  if (selected_rows == 0) {
    auto view = data->view();
    emit_trace(0);
    return owning_table_view{std::move(data), view};
  }
  auto const decode_total = g.charge.decode_bytes();
  auto const retired_scratch =
    (decode_total > g.buffer_limit ? decode_total - g.buffer_limit : uint64_t{0}) +
    g.charge.compressed_bytes;
  if (retired_scratch < dv_compaction_scratch_bytes(selected_rows))
    throw std::length_error("No Paimon DV compaction scratch budget");
  auto remaining = g.charge.reduction_bytes;
  if (remaining < g.charge.delivery_bytes) throw std::length_error("No Paimon DV output budget");
  visible_group work{std::make_shared<visibility_input>(std::move(data), mr, remaining), {}};
  auto& input = *work.input->decoded;
  work.output = apply_deletion_vectors(owning_table_view{work.input, input.view()},
                                       g.positions,
                                       input.take_deletions(),
                                       {g.charge.bitmap_bytes, remaining - g.charge.delivery_bytes},
                                       stream,
                                       ::cuda::mr::device_resource_ref{work.input->device},
                                       stop);
  auto view   = work.output.view();
  emit_trace(view.num_rows());
  return owning_table_view{std::move(work), view};
}

#endif
#ifdef SIRIUS_PAIMON_MOR
void trace_merge(append_group_identity const& g, merge_stats stats, cudf::size_type rows)
{
  auto path = std::getenv("SIRIUS_PAIMON_TRACE");
  if (!path || !*path) return;
  std::ostringstream line;
  line << R"({"event":"merge","scan_id":)" << g.scan_id << R"(,"contract":)" << g.contract
       << R"(,"unit":)" << g.unit << R"(,"snapshot_id":)" << g.snapshot_id << R"(,"split_index":)"
       << g.split_index << R"(,"first_file":)" << g.first_file << R"(,"files":)" << g.files
       << R"(,"runs":)" << stats.runs << R"(,"input_rows":)" << g.rows << R"(,"output_rows":)"
       << rows << R"(,"device":)" << rmm::get_current_cuda_device().value()
       << R"(,"stream_joined":true)";
  write_event(path, line);
}

#endif
// Keep the allocator at a stable address and retain the input lease through
// both the broadcast and the final pipeline copy.
struct partition_output {
  owning_table_view data;
  rmm::mr::limiting_resource_adaptor device;
  std::vector<cudf::numeric_scalar<int64_t>> scalars;
  std::vector<std::unique_ptr<cudf::column>> columns;

  partition_output(owning_table_view input, ::cuda::mr::device_resource_ref mr, size_t bytes)
    : data(std::move(input)), device(cuda::mr::any_resource<cuda::mr::device_accessible>{mr}, bytes)
  {
  }
};

owning_table_view restore_partition(owning_table_view data,
                                    append_split const& split,
                                    std::span<size_t const> slots,
                                    size_t count,
                                    size_t bytes,
                                    ::cuda::stream_ref stream,
                                    ::cuda::mr::device_resource_ref mr,
                                    std::stop_token stop)
{
  auto state = std::make_unique<partition_output>(std::move(data), mr, bytes);
  auto input = state->data.view();
  auto width = size_t(input.num_columns());
  state->scalars.reserve(count);
  state->columns.reserve(count);
  std::vector<cudf::column_view> views;
  views.reserve(slots.size());
  auto resource   = ::cuda::mr::device_resource_ref{state->device};
  auto unjoined   = detail::prepare_unjoined_failure();
  auto check_stop = [&] {
    if (stop.stop_requested())
      throw std::system_error(std::make_error_code(std::errc::operation_canceled));
  };
  try {
    for (auto slot : slots) {
      check_stop();
      if (slot < width) {
        views.push_back(input.column(slot));
        continue;
      }
      auto const& value = split.partition.at(slot - width).value;
      auto& scalar =
        state->scalars.emplace_back(value.value_or(0), value.has_value(), stream, resource);
      auto& column = state->columns.emplace_back(
        cudf::make_column_from_scalar(scalar, input.num_rows(), stream, resource));
      views.push_back(column->view());
    }
  } catch (...) {
    detail::retire_reads(state, stream, unjoined);
    throw;
  }
  detail::retire_reads(state, stream, unjoined);
  check_stop();
  return owning_table_view{std::move(state), cudf::table_view{views}};
}

// Charge only additional allocations in the scan. The planner already owns
// the original splits, mappings and hints. Bound copies by source capacities,
// then settle the capacities actually retained by the supported STL.
struct read_cost {
  uint64_t bytes{};

  void add(uint64_t size, size_t count = 1)
  {
    if (count && size > (UINT64_MAX - bytes) / count)
      throw std::length_error("Paimon read storage overflow");
    bytes += size * count;
  }

  void projection(append_split const& split)
  {
    add(sizeof(read_group));
    add(sizeof(field), split.fields.size());
    for (auto const& f : split.fields)
      add(field_copy_heap_bytes(f));
    add(sizeof(partition_value), split.partition.size());
  }

  void files(std::vector<file> const& values, size_t capacity)
  {
    add(sizeof(file), capacity);
    for (auto const& f : values)
      add(file_copy_heap_bytes(f));
  }
};

// Only this direct chain must retain every gathered column simultaneously.
// The PIPELINE edge alone says nothing about early consumption: a zero
// sample threshold waits for the producer to finish.
bool retains_full_input(pipeline::sirius_pipeline const& pipe,
                        sirius_gpu_scan_operator const& scan,
                        size_t columns)
{
  if (scan.consumer() || !scan.deferred_output().empty() || scan.types.size() != columns ||
      scan.has_physical_overrides())
    return false;
  auto const ops = pipe.get_operators();
  if (ops.size() != 3 || &ops.front().get() != &scan) return false;
  auto const* order = dynamic_cast<sirius_physical_order const*>(&ops[1].get());
  auto const* keys  = dynamic_cast<sirius_physical_sort_key_sample const*>(&ops[2].get());
  if (!order || !keys || order->projections.size() != columns || pipe.get_sink().get() != keys)
    return false;
  for (size_t i = 0; i < columns; ++i) {
    // The bound RAW reader admits BIGINT and DECIMAL64. Without overrides
    // or deferral their native carriers survive the gather unchanged.
    auto const& type = scan.types[i];
    if (order->projections[i] != i || (type.id() != type_id::BIGINT && !type.is_decimal()) ||
        type.fixed_width_byte_size() != sizeof(int64_t))
      return false;
  }
  auto const& ports = keys->get_next_ports_after_sink();
  if (ports.size() != 1) return false;
  auto const* sample =
    dynamic_cast<sirius_physical_sort_sample const*>(ports.front().next_operator);
  if (!sample || sample->sort_sample_bytes() || sample->key_sample() != keys->key_sample() ||
      sample->get_ports().size() != 1)
    return false;
  auto const* input = sample->try_get_port(ports.front().next_operator_port_name);
  return input && input->src_pipeline.get() == &pipe && input->repo;
}

class append_source final : public gpu_ingestible {
  std::shared_ptr<void const> backing_;
  scan_binding info_;
  std::vector<size_t> order_;
  // Output slots index the visible data followed by the ordered partition tuple.
  std::vector<size_t> slots_;
  plan_ptr plan_;
  physical_inputs reads_;
  std::shared_ptr<read_layout const> layout_;
  group_limits limits_;
  uint64_t scan_id_;
  preparation_source source_;
  size_t target_;
  uint64_t sort_capacity_{};
  std::once_flag sort_check_;
  bool sort_impossible_{};
  std::shared_ptr<io::ioctx_resolver> resolver_ = std::make_shared<io::ioctx_resolver>();

 public:
  append_source(plan_ptr plan,
                scan_contract_id contract,
                group_limits limits,
                reserve_group reserve,
                uint64_t scan_id,
                std::function<void(scan_manager::preparation_wakeup)> bind_wakeup,
                register_append_bounds register_bounds,
                group_hooks hooks)
    : plan_(std::move(plan)), limits_(limits), scan_id_(scan_id)
  {
    bool const dv    = plan_ && plan_->admission == paimon_append_plan::decision::raw_dv;
    bool const merge = plan_ && plan_->admission == paimon_append_plan::decision::merge;
#ifndef SIRIUS_PAIMON_DV
    if (dv) throw std::invalid_argument("Native Paimon DV disabled");
#endif
#ifndef SIRIUS_PAIMON_MOR
    if (merge) throw std::invalid_argument("Native Paimon MOR disabled");
#endif
    bool const empty = plan_ && plan_->admission == paimon_append_plan::decision::empty;
    if (!scan_id_ || !contract || !reserve || !bind_wakeup || !register_bounds || !plan_ ||
        !plan_->owner ||
        (!empty && !dv && !merge && plan_->admission != paimon_append_plan::decision::raw) ||
        !plan_->snapshot_id || *plan_->snapshot_id <= 0 || plan_->fields.empty() ||
        plan_->schema_id != 0 || empty != plan_->partition_pruned_empty)
      throw std::invalid_argument("Expected a bound Paimon scan plan");
    info_.contract_id  = contract;
    auto const& inputs = plan_->raw_splits;
    if (empty) {
      if (!inputs.empty() || !plan_->splits.empty())
        throw std::invalid_argument("Nonempty pruned Paimon plan");
      for (auto const& f : plan_->fields) {
        if (f.id < 0 || f.name.empty())
          throw std::invalid_argument("Invalid empty Paimon projection");
        if (size_t(f.id) >= info_.names.size()) info_.names.resize(size_t(f.id) + 1);
        if (!info_.names[f.id].empty()) throw std::invalid_argument("Duplicate Paimon field");
        info_.names[f.id] = f.name;
        order_.push_back(f.id);
      }
      // The caller already registered the empty plan. No reservation or I/O.
      target_             = limits_.host_bytes;
      source_.coalescer   = make_append_coalescer(target_);
      source_.bind_wakeup = std::move(bind_wakeup);
      source_.try_claim = []() -> metadata_claim { return scan_manager::preparation_exhausted{}; };
      return;
    }
    validate_input(inputs);
    auto const& first  = *inputs.front();
    auto const decoded = first.projection();
    if ((first.admission == append_split::eligibility::merge) != merge ||
        (first.admission == append_split::eligibility::raw_dv) != dv ||
        first.snapshot_id != *plan_->snapshot_id || first.schema_id != plan_->schema_id)
      throw std::invalid_argument("Paimon input does not match plan");
    auto width = merge ? 2 : decoded.size();
    // Mapped append inputs already contain the requested constants.
    auto parts = std::span{first.fields}.last(first.mapped_append() ? 0 : first.partition.size());
    info_.names.resize(dv || merge ? 2 + parts.size() : first.fields.size());
    for (auto const& f : first.fields)
      if ((!dv && !merge) || size_t(f.id) < info_.names.size()) info_.names.at(f.id) = f.name;
    for (auto const& f : parts)
      if (size_t(f.id) >= info_.names.size())
        throw std::invalid_argument("Invalid Paimon partition ID");

    size_t consumed           = 0;
    limits_.partition_columns = 0;
    for (auto const& requested : plan_->fields) {
      auto part = std::find_if(
        parts.begin(), parts.end(), [&](auto const& f) { return f.id == requested.id; });
      size_t slot;
      if (part != parts.end()) {
        slot = width + size_t(part - parts.begin());
        if (std::find(slots_.begin(), slots_.end(), slot) != slots_.end())
          throw std::invalid_argument("Duplicate Paimon partition field");
        ++limits_.partition_columns;
      } else {
        if (consumed >= width) throw std::invalid_argument("Missing Paimon data field");
        slot = consumed++;
      }
      auto const& f = part != parts.end() ? *part : decoded[merge && slot == 1 ? 3 : slot];
      if (requested.id != f.id || requested.name != f.name || requested.nullable != f.nullable ||
          !((requested.type == "BIGINT" && f.precision == 0 && f.scale == 0) ||
            (requested.type == "DECIMAL(12, 2)" && f.precision == 12 && f.scale == 2) ||
            (requested.type == "DECIMAL(15, 2)" && f.precision == 15 && f.scale == 2)))
        throw std::invalid_argument("Wrong Paimon projection");
      order_.push_back(f.id);
      slots_.push_back(slot);
    }
    // Only legacy partition-only reads need a physical anchor.
    if (width != std::max<size_t>(1, consumed) ||
        ((dv || merge) && limits_.partition_columns != parts.size()))
      throw std::invalid_argument("Paimon input does not match projection");
    keyed_read keyed;
#ifdef SIRIUS_PAIMON_DV
    if (dv) {
      auto const share = plan_->has_deletion_index()
                           ? dv::selection_share(hooks.dv_capacity_bytes, hooks.window)
                           : uint64_t{0};
      keyed.scratch    = [share](size_t, size_t) { return share; };
    }
#endif
    bool pack    = !merge && hooks.available;
    size_t count = 0;
    for (size_t i = 0; i < inputs.size(); ++i) {
      auto const& split = *inputs[i];
      bool const bound  = plan_->descriptor(i) != nullptr;
      if (split.split_index != i || ((dv || merge || !parts.empty()) && !bound) ||
          inputs[i].owner_before(plan_->owner) || plan_->owner.owner_before(inputs[i]))
        throw std::invalid_argument("Unbound Paimon split");
      pack &= bound;
      if (split.files.size() > SIZE_MAX - count)
        throw std::length_error("Paimon file count overflow");
      count += split.files.size();
    }

    read_cost peak;
    // The claim closure owns the split aliases. Packed scans also retain the
    // one-entry read vector for identity checks at materialization.
    peak.add(sizeof(inputs.front()), pack ? 2 : inputs.size());
    auto resident = peak;
    peak.add(sizeof(std::string), count);
    for (auto const& s : inputs)
      for (auto const& f : s->files)
        peak.add(string_copy_heap_bytes(f.path));
    if (pack) {
      peak.add(sizeof(read_layout));
      peak.add(sizeof(size_t), inputs.size());
      if (inputs.size() > 1) {
        peak.projection(first);
        for (size_t i = 0; i < inputs.size(); ++i) {
          if (i && inputs[i]->partition != inputs[i - 1]->partition) peak.add(sizeof(size_t));
          peak.files(inputs[i]->files, inputs[i]->files.size());
        }
      }
    }
    // Both hooks execute synchronously in build_source. MOR computes its own
    // layout peak there, so combine the claims before copying any paths.
    auto claim = std::move(hooks.reserve_resident);
    if (!claim) throw std::invalid_argument("Missing Paimon read budget");
    auto reserve_reads = [&](uint64_t layout_peak) {
      auto total = peak;
      total.add(layout_peak);
      backing_ = claim(total.bytes);
      if (!backing_) throw std::length_error("Paimon read budget denied");
      info_.paths.reserve(count);
      for (auto const& s : inputs) {
#ifdef SIRIUS_PAIMON_DV
        if (dv) {
          bind_dv_files(*s, keyed.scratch, hooks.dv_capacity_bytes, info_.paths, limits_);
          continue;
        }
#endif
        for (auto const& f : s->files)
          info_.paths.push_back(f.path);
      }
      resident.add(sizeof(std::string), info_.paths.capacity());
      for (auto const& path : info_.paths)
        resident.add(string_copy_heap_bytes(path));
      return backing_;
    };
    if (merge) {
      hooks.reserve_resident = reserve_reads;
    } else {
      reserve_reads(0);
      if (pack) {
        auto layout = std::make_shared<read_layout>();
        reads_      = pack_append_reads(inputs, *layout, backing_);
        resident.add(sizeof(read_layout));
        resident.add(sizeof(size_t), layout->ends.capacity());
        resident.add(sizeof(size_t), layout->partition_breaks.capacity());
        if (inputs.size() > 1) {
          resident.projection(*reads_.at(0));
          resident.files(reads_.front()->files, reads_.front()->files.capacity());
        }
        layout_ = std::move(layout);
      }
    }
    hooks.register_bounds =
      [&](uint64_t host, uint64_t device, uint64_t window, uint64_t layouts, packed_bounds bounds) {
        if (resident.bytes > peak.bytes)
          throw std::length_error("Paimon read storage exceeded bound");
        resident.add(layouts);
        auto const capacity =
          register_bounds(host, device, window, resident.bytes, bounds.device_per_host);
        if (bounds.exceeds_sort_capacity(order_.size(), capacity)) sort_capacity_ = capacity;
      };
    // Register all bounds before lowering. Only the IO context arrives later,
    // on the query thread before the coordinator can publish the first job.
    source_ =
      build_source(std::move(reserve), std::move(bind_wakeup), std::move(hooks), std::move(keyed));
    target_ = source_.coalescer->target_batch_bytes();
  }
  // The scan owns backing_ through the last gather. Check before any
  // dispatch, regardless of task order. Never reinterpret already spilled
  // batches after another session toggles compression.
  void check_sort(pipeline::sirius_pipeline const& pipe, sirius_gpu_scan_operator const& scan)
  {
    if (!sort_capacity_) return;
    std::call_once(sort_check_, [&] {
      sort_impossible_ = retains_full_input(pipe, scan, order_.size()) &&
                         !compression::get_spill_compression_settings().enabled;
    });
    if (sort_impossible_)
      throw std::length_error("Paimon full sort exceeds GPU and HOST capacity of " +
                              std::to_string(sort_capacity_) + " bytes");
  }

  std::pair<uint64_t, int64_t> identity() const noexcept { return {scan_id_, *plan_->snapshot_id}; }
  ingestible_table_info const& table_info() const noexcept override { return info_; }
  std::vector<size_t> materialized_column_order() const override { return order_; }
  bool has_processed_all_metadata() const override { return false; }
  metadata_scan_task_t next_split_provider(io::ioctx_resolver) override
  {
    throw std::logic_error("Paimon RAW requires scheduled preparation");
  }
  std::unique_ptr<batch_coalescer> create_batch_coalescer() const override
  {
    return make_append_coalescer(target_);
  }
  preparation_source make_preparation_source(io::ioctx_resolver resolve) override
  {
    if (!resolve || !source_.try_claim) throw std::logic_error("Invalid Paimon source binding");
    *resolver_ = std::move(resolve);
    return std::exchange(source_, preparation_source{});
  }

 private:
  preparation_source build_source(reserve_group reserve,
                                  std::function<void(scan_manager::preparation_wakeup)> bind_wakeup,
                                  group_hooks hooks,
                                  keyed_read keyed)
  {
    io::ioctx_resolver resolve = [slot = resolver_](std::string_view path) {
      return (*slot)(path);
    };
    // Each split aliases the SDK plan owner. The existing group_owner keeps
    // this alias and the budget lease through the last read of the device view.
#ifdef SIRIUS_PAIMON_DV
    if (plan_->admission == paimon_append_plan::decision::raw_dv) {
      keyed.read = [plan = plan_, layout = layout_](prepared_group& g,
                                                    scan_manager::preparation_stop_token stop) {
        size_t first = g.first_file;
        size_t index = g.split->split_index;
        std::vector<dv::read_timing> timings(g.timings.size());
        auto read = [&] {
          if (layout) {
            index     = layout->segment(first);
            auto last = layout->segment(first + g.charge.files - 1);
            if (index != last) {
              if (first != layout->start(index) || first + g.charge.files != layout->ends.at(last))
                throw std::logic_error("Incomplete Paimon DV batch");
              if (g.selected_rows == g.charge.rows) {
                std::vector<paimon::SplitReadDescriptor const*> descriptors;
                descriptors.reserve(last - index + 1);
                for (auto i = index; i <= last; ++i)
                  descriptors.push_back(plan->descriptor(i));
                return read_sdk_deletions(descriptors,
                                          g.positions,
                                          g.charge.bitmap_bytes,
                                          stop.token(),
                                          timings,
                                          &plan->selection_gate());
              }
              // Row-group pruning produced sub-file runs across multiple descriptors;
              // read each descriptor's masks against its slice of the domain.
              std::vector<file_deletions> combined;
              combined.reserve(g.charge.files);
              auto const& full_domain = *g.positions.domain();
              if (stop.stop_requested()) throw query_interrupted{};
              dv_run_cursor runs{full_domain.file_runs};
              size_t remaining_budget = g.charge.bitmap_bytes;
              size_t rel_offset       = 0;
              for (auto seg = index; seg <= last; ++seg) {
                auto const seg_files = layout->ends.at(seg) - layout->start(seg);
                auto sub_dom         = std::make_shared<lineage_domain>();
                sub_dom->files.assign(full_domain.files.begin() + rel_offset,
                                      full_domain.files.begin() + rel_offset + seg_files);
                sub_dom->file_runs = runs.take(rel_offset, seg_files);
                row_lineage sub_pos{row_position_state::identity, std::move(sub_dom)};
                auto seg_timings = timings.empty() ? std::span<dv::read_timing>{}
                                                   : std::span<dv::read_timing>{timings}.subspan(
                                                       rel_offset, seg_files);
                auto part        = read_sdk_deletions(plan->descriptor(seg),
                                               0,
                                               sub_pos,
                                               remaining_budget,
                                               stop.token(),
                                               seg_timings,
                                               &plan->selection_gate());
                for (auto& fd : part) {
                  if (auto const* bits = std::get_if<std::vector<uint8_t>>(&fd.mask)) {
                    remaining_budget -= bits->size();
                  }
                  combined.push_back(std::move(fd));
                }
                rel_offset += seg_files;
              }
              return combined;
            }
            first -= layout->start(index);
          }
          return read_sdk_deletions(plan->descriptor(index),
                                    first,
                                    g.positions,
                                    g.charge.bitmap_bytes,
                                    stop.token(),
                                    timings,
                                    &plan->selection_gate());
        };
        auto masks = read();
        for (size_t i = 0; i < timings.size(); ++i) {
          auto& t       = g.timings[i];
          auto const& d = timings[i];
          t.dv_begin    = d.begin_ns;
          t.dv_read     = d.read_ns;
          t.dv_bitmap   = d.bitmap_ns;
          t.dv_release  = d.release_ns;
          t.dv_end      = d.end_ns;
        }
        return masks;
      };
    }
#endif
#ifdef SIRIUS_PAIMON_MOR
    if (plan_->admission == paimon_append_plan::decision::merge) {
      keyed.merge = [plan = plan_, max_runs = limits_.files](size_t i) {
        return make_merge_layout(*plan->descriptor(i), max_runs, *plan->raw_splits.at(i));
      };
    }
#endif
    if (!reads_.empty())
      return make_packed_append_source(reads_,
                                       info_.contract_id,
                                       scan_id_,
                                       limits_,
                                       std::move(reserve),
                                       std::move(bind_wakeup),
                                       std::move(resolve),
                                       std::move(hooks),
                                       std::move(keyed),
                                       layout_);
    return make_append_source(plan_->raw_splits,
                              info_.contract_id,
                              scan_id_,
                              limits_,
                              std::move(reserve),
                              std::move(bind_wakeup),
                              std::move(resolve),
                              std::move(keyed),
                              std::move(hooks));
  }

  filtered_table materialize_metadata_to_table(
    scan_info const& input,
    cucascade::memory::memory_space const& space,
    ::cuda::stream_ref stream,
    bool,
    std::shared_ptr<sirius::expression_query_caches const>,
    expression_query_policy,
    scan_execution_context execution) override
  {
    auto group = append_identity(input);
    if (!group || group->split_index >= plan_->raw_splits.size())
      throw std::invalid_argument("Wrong Paimon scan input");
    auto expected = plan_->raw_splits[group->split_index].get();
    if (layout_) {
      if (group->split_index != 0) throw std::invalid_argument("Wrong Paimon physical read");
      expected = reads_.front().get();
    }
    // A packed split holds all files and only the first tuple. Recover the
    // original descriptor for this accepted range, including retried tails.
    if (layout_ && !layout_->accepts(group->first_file, group->files, expected->admission))
      throw std::invalid_argument("Paimon group crosses a partition or partial DV descriptor");
    auto const& original =
      *plan_->raw_splits.at(layout_ ? layout_->segment(group->first_file) : group->split_index);
    running_group running;
    auto begin  = std::chrono::steady_clock::now();
    auto result = decode_scheduled(input,
                                   info_.contract_id,
                                   scan_id_,
                                   stream,
                                   space.get_default_allocator(),
                                   scan_manager::preparation_stop_token{execution.stop},
                                   expected,
                                   &running);
    trace_decode(
      result->source(),
      scan_id_,
      layout_.get(),
      limits_,
      original,
      std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - begin)
        .count());
    auto const partition_bytes = result->source().charge.partition_bytes;
    filtered_table out;
    out.state = filter_state::ROW_FILTERED_AND_PROJECTED;
#ifdef SIRIUS_PAIMON_MOR
    if (group->merge) {
      auto workspace = result->source().charge.reduction_bytes;
      merge_stats stats{};
      out.table = merge_decoded(std::move(result),
                                limits_.files,
                                workspace,
                                stream,
                                space.get_default_allocator(),
                                scan_manager::preparation_stop_token{execution.stop},
                                stats);
      trace_merge(*group, stats, out.table.view().num_rows());
    } else
#endif
#ifdef SIRIUS_PAIMON_DV
      if (group->raw_dv) {
      // Original physical positions are invalid after compaction.
      out.table = visible(std::move(result), stream, space.get_default_allocator(), execution.stop);
    } else
#endif
    {
      auto view = result->view();
      if (static_cast<uint64_t>(view.num_rows()) == result->source().selected_rows) {
        out.lineage_record = std::make_shared<row_lineage const>(result->source().positions);
      }
      out.table = owning_table_view{std::move(result), view};
    }
    if (limits_.partition_columns) {
      auto width = group->merge ? 2 : original.projection().size();
      auto copy  = limits_.partition_columns * decoded_column_bytes(group->rows);
      if (partition_bytes <= copy || out.table.n_columns() != width ||
          uint64_t(out.table.num_rows()) > group->rows)
        throw std::length_error("Invalid Paimon partition grant or shape");
      out.table = restore_partition(std::move(out.table),
                                    original,
                                    slots_,
                                    limits_.partition_columns,
                                    partition_bytes - copy,
                                    stream,
                                    space.get_default_allocator(),
                                    execution.stop);
    }
    // The release copy uses the pipeline allocator, which outlives this
    // call. Every projected field is fixed-width and at most eight bytes.
    auto const delivered = out.table.view();
    if (uint64_t(delivered.num_rows()) > group->rows ||
        size_t(delivered.num_columns()) != order_.size())
      throw std::length_error("Paimon delivery exceeds the admitted shape");
    out.attempt       = execution.attempt;
    out.logical_input = execution.logical_input;
    return out;
  }
  std::unique_ptr<cudf::table> post_filter_and_project(
    filtered_table&& input,
    cucascade::memory::memory_space const& space,
    ::cuda::stream_ref stream,
    bool,
    std::shared_ptr<sirius::expression_query_caches const>,
    std::unique_ptr<cudf::column>*,
    std::span<size_t const> elided,
    expression_query_policy) override
  {
    if (!elided.empty()) throw std::invalid_argument("Deferred Paimon columns unsupported");
    return input.table.release(stream, space.get_default_allocator());
  }
};
}  // namespace
void check_append_sort_capacity(pipeline::sirius_pipeline const& pipe)
{
  auto const* scan = dynamic_cast<sirius_gpu_scan_operator const*>(pipe.get_source().get());
  if (!scan) return;
  if (auto* source = dynamic_cast<append_source*>(&scan->get_ingestible()))
    source->check_sort(pipe, *scan);
}

std::optional<std::pair<uint64_t, int64_t>> append_scan_identity(
  gpu_ingestible const& source) noexcept
{
  if (auto const* scan = dynamic_cast<append_source const*>(&source)) return scan->identity();
  return std::nullopt;
}
std::shared_ptr<split_validator const> append_split_validator()
{
  return std::make_shared<validator>();
}
std::shared_ptr<gpu_ingestible> make_append_scan(
  plan_ptr plan,
  scan_contract_id contract,
  group_limits limits,
  reserve_group reserve,
  uint64_t scan_id,
  std::function<void(scan_manager::preparation_wakeup)> bind_wakeup,
  size_t window,
  register_append_bounds register_bounds,
  std::function<void(std::shared_ptr<void const> const&)> start_group,
  std::function<void(std::shared_ptr<void const> const&)> finish_group,
  std::function<std::shared_ptr<void const>(uint64_t)> reserve_resident,
  std::function<group_capacity()> available,
  std::function<void(std::shared_ptr<void const> const&)> notify_prepared,
  uint64_t dv_capacity_bytes,
  std::optional<append_range> range)
{
  return std::make_shared<append_source>(std::move(plan),
                                         contract,
                                         limits,
                                         std::move(reserve),
                                         scan_id,
                                         std::move(bind_wakeup),
                                         std::move(register_bounds),
                                         group_hooks{window,
                                                     {},
                                                     std::move(start_group),
                                                     std::move(finish_group),
                                                     std::move(reserve_resident),
                                                     std::move(available),
                                                     std::move(notify_prepared),
                                                     dv_capacity_bytes,
                                                     range});
}
}  // namespace sirius::op::scan::paimon_parquet
