// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/owning_table_view.hpp"
#include "op/scan/paimon/append_decoder.hpp"
#include "op/scan/paimon/deduplicate.hpp"

#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
#include <paimon/utils/special_field_ids.h>
#endif

#include <system_error>

namespace sirius::op::scan::paimon_parquet {
inline constexpr int32_t sequence_number_field_id = 2147483646;
inline constexpr int32_t value_kind_field_id      = 2147483645;
#ifdef SIRIUS_PAIMON_SPLIT_DESCRIPTOR
static_assert(sequence_number_field_id == paimon::SpecialFieldIds::SEQUENCE_NUMBER);
static_assert(value_kind_field_id == paimon::SpecialFieldIds::VALUE_KIND);
#endif
// The decoder retains the whole split grant. Only the reduction partition
// travels with the winners. Delivery cannot lend it any unused bytes.
inline owning_table_view merge_decoded(std::unique_ptr<decoded_group> decoded,
                                       std::size_t max_runs,
                                       uint64_t workspace_bytes,
                                       ::cuda::stream_ref stream,
                                       rmm::device_async_resource_ref mr,
                                       scan_manager::preparation_stop_token stop,
                                       merge_stats& stats)
{
  if (stop.stop_requested())
    throw std::system_error(std::make_error_code(std::errc::operation_canceled));
  if (!decoded) throw std::invalid_argument("Missing Paimon MERGE input");
  auto const& source = decoded->source();
  // The scheduled input owns the exact layout used for admission. Nothing
  // on this path needs a descriptor, a schema or an SDK-backed view.
  if (!source.merge_plan) throw std::invalid_argument("Missing Paimon MERGE layout");
  auto const& layout = *source.merge_plan;
  auto const n       = layout.files.size();
  if (!source.split || source.split->admission != append_split::eligibility::merge ||
      !source.lease || source.first_file || source.charge.files != n ||
      source.split->files.size() != n || source.positions.state() != row_position_state::identity)
    throw std::invalid_argument("Paimon MERGE requires a whole unfiltered split");
  auto const& domain = source.positions.domain();
  if (!domain) throw std::invalid_argument("Missing Paimon MERGE positions");
  auto const fields = source.split->projection();
  auto const& names = layout.names;
  if (fields.size() != 4 || fields[0].name != names[0] || fields[0].id != 0 ||
      fields[1].name != "_SEQUENCE_NUMBER" || fields[1].id != sequence_number_field_id ||
      fields[2].name != "_VALUE_KIND" || fields[2].id != value_kind_field_id ||
      fields[3].name != names[1] || fields[3].id != 1)
    throw std::invalid_argument("Paimon MERGE projection mismatch");
  for (std::size_t i = 0; i < n; ++i) {
    auto const& f     = source.split->files[i];
    auto const& input = layout.files[i];
    if (f.path != input.path || f.file_size != input.file_size || f.schema_id != 0 ||
        f.row_count != input.row_count)
      throw std::invalid_argument("Paimon MERGE file identity mismatch");
  }
  auto view       = decoded->view();
  auto const rows = view.num_rows();
  if (source.charge.rows != static_cast<uint64_t>(rows))
    throw std::invalid_argument("Incomplete Paimon MERGE input");
  source.positions.validate(rows);
  // Unlike packed Append, a MERGE may never shorten its claimed range.
  if (source.granted_device != source.charge.device_bytes || !source.charge.delivery_bytes)
    throw std::invalid_argument("Incomplete Paimon MERGE reservation");
  auto const reserved = source.charge.reduction_bytes;
  return merge_owned(layout,
                     *domain,
                     owning_table_view{std::move(decoded), view},
                     max_runs,
                     reserved,
                     workspace_bytes,
                     stream,
                     mr,
                     stop,
                     stats);
}
}  // namespace sirius::op::scan::paimon_parquet
