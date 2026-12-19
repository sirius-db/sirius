// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/detail/read_retirement.hpp"
#include "op/scan/owning_table_view.hpp"
#include "op/scan/paimon/append_decoder.hpp"
#include "op/scan/paimon/deduplicate.hpp"
#include "op/scan/paimon/sdk_merge_plan.hpp"

#include <rmm/mr/limiting_resource_adaptor.hpp>

#include <cuda/memory_resource>

#include <system_error>

namespace sirius::op::scan::paimon_parquet {
// The decoder retains the whole split grant, including delivery. Cap the
// reduction and its live result at the remainder of that same grant.
inline owning_table_view merge_decoded(std::unique_ptr<decoded_group> decoded,
                                       ::paimon::SplitReadDescriptor const& descriptor,
                                       std::size_t max_runs,
                                       uint64_t workspace_bytes,
                                       ::cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr,
                                       scan_manager::preparation_stop_token stop,
                                       merge_stats& stats)
{
  auto check_stop = [&] {
    if (stop.stop_requested())
      throw std::system_error(std::make_error_code(std::errc::operation_canceled));
  };
  check_stop();
  if (!decoded) throw std::invalid_argument("Missing Paimon MERGE input");
  auto const& source = decoded->source();
  auto const layout  = make_merge_layout(descriptor, max_runs);
  auto const n       = layout.files.size();
  if (!source.split || source.split->admission != append_split::eligibility::merge ||
      !source.lease || source.first_file || source.charge.files != n ||
      source.split->files.size() != n || source.positions.state() != row_position_state::identity)
    throw std::invalid_argument("Paimon MERGE requires a whole unfiltered split");
  auto const& domain = source.positions.domain();
  if (!domain) throw std::invalid_argument("Missing Paimon MERGE positions");
  auto const fields = source.split->projection();
  auto const names  = descriptor.WriterSchema(0)->FieldNames();
  if (fields.size() != 4 || fields[0].name != names[0] || fields[0].id != 0 ||
      fields[1].name != "_SEQUENCE_NUMBER" || fields[1].id != 2147483646 ||
      fields[2].name != "_VALUE_KIND" || fields[2].id != 2147483645 || fields[3].name != names[1] ||
      fields[3].id != 1)
    throw std::invalid_argument("Paimon MERGE projection mismatch");
  for (std::size_t i = 0; i < n; ++i) {
    auto const& f     = source.split->files[i];
    auto const& input = descriptor.Files()[i];
    if (f.path != input.path || f.file_size != input.file_size || f.schema_id != input.schema_id ||
        f.row_count != input.row_count)
      throw std::invalid_argument("Paimon MERGE file identity mismatch");
  }
  auto const rows = decoded->view().num_rows();
  if (source.charge.rows != static_cast<uint64_t>(rows))
    throw std::invalid_argument("Incomplete Paimon MERGE input");
  source.positions.validate(rows);
  struct pending {
    std::unique_ptr<decoded_group> input;
    rmm::mr::limiting_resource_adaptor device;
    std::unique_ptr<cudf::table> output;
    pending(std::unique_ptr<decoded_group> owner,
            rmm::device_async_resource_ref upstream,
            uint64_t bytes)
      : input(std::move(owner)),
        device(cuda::mr::any_resource<cuda::mr::device_accessible>{upstream}, bytes)
    {
    }
  };
  auto work     = std::make_unique<pending>(std::move(decoded), mr, workspace_bytes);
  auto unjoined = detail::prepare_unjoined_failure();
  merge_stats completed{};
  try {
    auto files   = split_merge_input(layout, *domain, work->input->view(), stream);
    work->output = deduplicate(layout,
                               files,
                               max_runs,
                               workspace_bytes,
                               stream,
                               rmm::device_async_resource_ref{work->device},
                               stop,
                               &completed);
  } catch (...) {
    detail::retire_reads(work, stream, unjoined);
    throw;
  }
  detail::retire_reads(work, stream, unjoined);
  check_stop();
  auto view = work->output->view();
  if (completed.groups != 1 || completed.runs != layout.groups.front().runs.size() ||
      completed.input_rows != source.charge.rows ||
      completed.output_rows != static_cast<uint64_t>(view.num_rows()) || view.num_columns() != 2)
    throw std::logic_error("Paimon MERGE output does not match the reserved group");
  owning_table_view result{std::move(work), view};
  stats = completed;
  return result;
}
}  // namespace sirius::op::scan::paimon_parquet
