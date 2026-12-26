// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include "op/scan/paimon/append_source.hpp"

#include <algorithm>
#include <span>

namespace sirius::op::scan::paimon_parquet {
#ifdef SIRIUS_PAIMON_DV
// Local to one prepared group. Preparation emits runs in file order, but
// row_lineage itself also permits interleaved files.
struct dv_run_cursor {
  using run = lineage_domain::file_run;
  std::span<run const> remaining;
  bool const ordered = std::ranges::is_sorted(remaining, {}, &run::file);

  // Consume consecutive descriptor slices in group-relative file order.
  // Preserve the decoder's order even for interleaved lineage.
  std::vector<run> take(size_t first, size_t count)
  {
    std::vector<run> result;
    auto it = remaining.begin();
    for (; it != remaining.end(); ++it) {
      if (it->file < first) continue;
      auto const local = it->file - first;
      if (local < count) {
        result.push_back({local, it->first, it->count});
      } else if (ordered) {
        break;
      }
    }
    if (ordered) remaining = {it, remaining.end()};
    return result;
  }
};
#endif

struct read_layout;
gpu_ingestible::preparation_source make_packed_append_source(
  std::vector<std::shared_ptr<append_split const>> const& splits,
  scan_contract_id contract,
  uint64_t generation,
  group_limits limits,
  reserve_group reserve,
  std::function<void(scan_manager::preparation_wakeup)> bind_wakeup,
  io::ioctx_resolver resolve,
  group_hooks hooks                         = {},
  keyed_read keyed                          = {},
  std::shared_ptr<read_layout const> layout = {});
}  // namespace sirius::op::scan::paimon_parquet
