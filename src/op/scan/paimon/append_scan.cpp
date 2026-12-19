// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#include "op/scan/paimon/append_scan.hpp"

#include "op/scan/paimon/append_packed_source.hpp"
#include "op/scan/paimon/append_packing.hpp"
#include "op/scan/paimon/sdk_deletion_vectors.hpp"
#include "op/scan/paimon/sdk_merge_decode.hpp"

#include <rmm/cuda_device.hpp>

#include <cucascade/memory/memory_space.hpp>
#include <unistd.h>

#include <algorithm>
#include <bit>
#include <cstdlib>
#include <fstream>
#include <sstream>

namespace sirius::op::scan::paimon_parquet {
namespace {
using plan_ptr = std::shared_ptr<paimon_append_plan const>;
struct scan_binding final : ingestible_table_info {
  std::vector<std::string> names, paths;
  bool allows_cached_rows() const override { return false; }
  std::span<std::string const> column_names() const override { return names; }
  std::span<std::string const> file_paths() const override { return paths; }
  std::string display_name() const override { return paths.front(); }
};

struct validator final : split_validator {
  bool accepts(scan_info const& info) const noexcept override
  {
    return append_identity(info).has_value();
  }
  split_validation_evidence inspect(split_validation_context const& ctx,
                                    scan_info const& info) const override
  {
    auto g = append_identity(info);
    if (!g || !ctx.contract || g->contract != ctx.contract || ctx.required.any() || !g->scan_id ||
        !g->files || !g->rows || g->snapshot_id <= 0)
      throw std::invalid_argument("Invalid scheduled Paimon group");
    return {};
  }
};

void write_event(char const* path, std::ostringstream& line)
{
  line << R"(,"pid":)" << ::getpid() << "}\n";
  std::ofstream sink(path, std::ios::app);
  sink.exceptions(std::ios::failbit | std::ios::badbit);
  sink << line.str();
  sink.close();
}

void trace_path(std::ostringstream& line, std::string const& path)
{
  for (unsigned char ch : path) {
    if (ch < 32) throw std::invalid_argument("Control character in Paimon trace path");
    if (ch == '"' || ch == '\\') line << '\\';
    line << ch;
  }
}

void trace_decode(prepared_group const& g, uint64_t scan_id, bool packed)
{
  auto path = std::getenv("SIRIUS_PAIMON_TRACE");
  if (!path || !*path) return;
  auto const& split = *g.split;
  for (size_t i = 0; i < g.charge.files; ++i) {
    auto const& f = split.files.at(g.first_file + i);
    std::ostringstream line;
    line << R"({"event":"decode","backend":"cudf","scan_id":)" << scan_id << R"(,"snapshot_id":)"
         << split.snapshot_id << R"(,"split_index":)" << split.split_index << R"(,"file_index":)"
         << g.first_file + i << R"(,"rows":)" << f.row_count;
    // Physical indices join to consume. Each packed source has one file.
    if (packed)
      line << R"(,"source_split_index":)" << split.split_index + g.first_file + i
           << R"(,"source_file_index":0)";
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
    if (split.admission == append_split::eligibility::raw_dv) {
      auto bits = std::get_if<std::vector<uint8_t>>(&g.deletions.at(i).mask);
      line << R"(,"has_dv":)" << (bits ? "true" : "false") << R"(,"deleted_positions":[)";
      size_t count = 0;
      if (bits) {
        for (size_t j = 0; j < bits->size(); ++j)
          for (unsigned b = (*bits)[j]; b; b &= b - 1)
            line << (count++ ? "," : "") << j * 8 + std::countr_zero(b);
      }
      line << R"(],"deleted_rows":)" << count;
    }
    write_event(path, line);
  }
}

// Failed stream retirement can retain the input inside apply_deletion_vectors.
// Anchor its allocator there too, and keep it until the filtered table is gone.
struct visibility_input {
  std::unique_ptr<decoded_group> decoded;
  rmm::mr::limiting_resource_adaptor device;
  visibility_input(std::unique_ptr<decoded_group> data,
                   rmm::device_async_resource_ref mr,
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
                          size_t limit,
                          ::cuda::stream_ref stream,
                          rmm::device_async_resource_ref mr,
                          std::stop_token stop)
{
  auto const& g  = data->source();
  auto remaining = g.charge.post_decode_bytes(limit);
  if (remaining < g.charge.delivery_bytes) throw std::length_error("No Paimon DV output budget");
  visible_group work{std::make_shared<visibility_input>(std::move(data), mr, remaining), {}};
  auto& input = *work.input->decoded;
  work.output = apply_deletion_vectors(owning_table_view{work.input, input.view()},
                                       g.positions,
                                       input.take_deletions(),
                                       {g.charge.bitmap_bytes, remaining - g.charge.delivery_bytes},
                                       stream,
                                       rmm::device_async_resource_ref{work.input->device},
                                       stop);
  auto view   = work.output.view();
  if (auto path = std::getenv("SIRIUS_PAIMON_TRACE"); path && *path) {
    std::ostringstream line;
    line << R"({"event":"visibility","scan_id":)" << g.generation << R"(,"contract":)"
         << g.contract_id() << R"(,"unit":)" << g.unit << R"(,"snapshot_id":)"
         << g.split->snapshot_id << R"(,"split_index":)" << g.split->split_index
         << R"(,"first_file":)" << g.first_file << R"(,"files":)" << g.charge.files << R"(,"rows":)"
         << g.charge.rows << R"(,"visible_rows":)" << view.num_rows() << R"(,"deleted_rows":)"
         << g.charge.rows - view.num_rows();
    write_event(path, line);
  }
  return owning_table_view{std::move(work), view};
}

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

class append_source final : public gpu_ingestible {
  scan_binding info_;
  std::vector<size_t> order_;
  plan_ptr plan_;
  physical_inputs reads_;
  group_limits limits_;
  reserve_group reserve_;
  uint64_t scan_id_;
  std::function<void(scan_manager::preparation_wakeup)> bind_wakeup_;

 public:
  append_source(plan_ptr plan,
                scan_contract_id contract,
                group_limits limits,
                reserve_group reserve,
                uint64_t scan_id,
                std::function<void(scan_manager::preparation_wakeup)> bind_wakeup)
    : plan_(std::move(plan)),
      limits_(limits),
      reserve_(std::move(reserve)),
      scan_id_(scan_id),
      bind_wakeup_(std::move(bind_wakeup))
  {
    bool const dv    = plan_ && plan_->admission == paimon_append_plan::decision::raw_dv;
    bool const merge = plan_ && plan_->admission == paimon_append_plan::decision::merge;
    if (!scan_id_ || !contract || !reserve_ || !bind_wakeup_ || !plan_ || !plan_->owner ||
        (!dv && !merge && plan_->admission != paimon_append_plan::decision::raw) ||
        !plan_->snapshot_id || plan_->fields.empty() || plan_->schema_id != 0)
      throw std::invalid_argument("Expected a bound Paimon scan plan");
    auto const& inputs = plan_->raw_splits;
    validate_input(inputs);
    auto const& first  = *inputs.front();
    auto const decoded = first.projection();
    if ((first.admission == append_split::eligibility::merge) != merge ||
        (first.admission == append_split::eligibility::raw_dv) != dv ||
        first.snapshot_id != *plan_->snapshot_id || first.schema_id != plan_->schema_id ||
        (merge ? 2 : decoded.size()) != plan_->fields.size())
      throw std::invalid_argument("Paimon input does not match plan");
    info_.contract_id = contract;
    // MERGE consumes sequence and kind internally. Publish only key and value.
    info_.names.resize(dv || merge ? 2 : first.fields.size());
    if (!dv && !merge) {
      for (auto const& f : first.fields)
        info_.names.at(f.id) = f.name;
    }
    for (size_t i = 0; i < plan_->fields.size(); ++i) {
      auto const& f = decoded[merge && i == 1 ? 3 : i];
      if (dv || merge) info_.names.at(f.id) = f.name;
      auto const& requested = plan_->fields[i];
      if (requested.id != f.id || requested.name != f.name || requested.nullable != f.nullable ||
          !((requested.type == "BIGINT" && f.precision == 0 && f.scale == 0) ||
            (requested.type == "DECIMAL(12, 2)" && f.precision == 12 && f.scale == 2) ||
            (requested.type == "DECIMAL(15, 2)" && f.precision == 15 && f.scale == 2)))
        throw std::invalid_argument("Wrong Paimon projection");
      order_.push_back(f.id);
    }
    for (size_t i = 0; i < inputs.size(); ++i) {
      auto const& split = *inputs[i];
      if (split.split_index != i || ((dv || merge) && !plan_->descriptor(i)) ||
          inputs[i].owner_before(plan_->owner) || plan_->owner.owner_before(inputs[i]))
        throw std::invalid_argument("Unbound Paimon split");
      for (auto const& f : split.files)
        info_.paths.push_back(f.path);
    }
    if (!dv && !merge) {
      for (size_t i = 0; i < inputs.size(); ++i)
        if (!plan_->descriptor(i)) return;
      reads_ = pack_append_reads(inputs, limits_);
    }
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
    return make_append_coalescer(limits_.host_bytes);
  }
  preparation_source make_preparation_source(io::ioctx_resolver resolve) override
  {
    // Each split aliases the SDK plan owner. The existing group_owner keeps
    // this alias and the budget lease through the last read of the device view.
    keyed_read keyed;
    if (plan_->admission == paimon_append_plan::decision::raw_dv) {
      keyed.read = [plan = plan_](prepared_group const& g,
                                  scan_manager::preparation_stop_token stop) {
        return read_sdk_deletions(plan->descriptor(g.split->split_index),
                                  g.first_file,
                                  g.positions,
                                  g.charge.bitmap_bytes,
                                  stop.token());
      };
    } else if (plan_->admission == paimon_append_plan::decision::merge) {
      keyed.merge = [plan = plan_, max_runs = limits_.files](size_t i) {
        return make_merge_layout(*plan->descriptor(i), max_runs);
      };
    }
    if (!reads_.empty())
      return make_packed_append_source(reads_,
                                       info_.contract_id,
                                       scan_id_,
                                       limits_,
                                       std::exchange(reserve_, {}),
                                       std::exchange(bind_wakeup_, {}),
                                       std::move(resolve));
    return make_append_source(plan_->raw_splits,
                              info_.contract_id,
                              scan_id_,
                              limits_,
                              std::exchange(reserve_, {}),
                              std::exchange(bind_wakeup_, {}),
                              std::move(resolve),
                              std::move(keyed));
  }

 private:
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
    if (!reads_.empty()) {
      auto it = std::lower_bound(
        reads_.begin(), reads_.end(), group->split_index, [](auto const& s, auto index) {
          return s->split_index < index;
        });
      if (it == reads_.end() || (*it)->split_index != group->split_index)
        throw std::invalid_argument("Wrong Paimon physical read");
      expected = it->get();
    }
    auto result = decode_scheduled(input,
                                   info_.contract_id,
                                   scan_id_,
                                   stream,
                                   space.get_default_allocator(),
                                   scan_manager::preparation_stop_token{execution.stop},
                                   expected);
    trace_decode(result->source(), scan_id_, !reads_.empty());
    filtered_table out;
    out.state = filter_state::ROW_FILTERED_AND_PROJECTED;
    if (group->merge) {
      auto workspace = result->source().charge.post_decode_bytes(limits_.device_bytes);
      merge_stats stats{};
      out.table = merge_decoded(std::move(result),
                                *plan_->descriptor(group->split_index),
                                limits_.files,
                                workspace,
                                stream,
                                space.get_default_allocator(),
                                scan_manager::preparation_stop_token{execution.stop},
                                stats);
      trace_merge(*group, stats, out.table.view().num_rows());
    } else if (group->raw_dv) {
      // Original physical positions are invalid after compaction.
      out.table = visible(std::move(result),
                          limits_.device_bytes,
                          stream,
                          space.get_default_allocator(),
                          execution.stop);
    } else {
      auto view          = result->view();
      out.lineage_record = std::make_shared<row_lineage const>(result->source().positions);
      out.table          = owning_table_view{std::move(result), view};
    }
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
  std::function<void(scan_manager::preparation_wakeup)> bind_wakeup)
{
  return std::make_shared<append_source>(
    std::move(plan), contract, limits, std::move(reserve), scan_id, std::move(bind_wakeup));
}
}  // namespace sirius::op::scan::paimon_parquet
