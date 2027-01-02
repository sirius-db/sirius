// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/gpu_ingestible.hpp"
#include "op/scan/paimon/append_decoder.hpp"
#ifdef SIRIUS_PAIMON_MOR
#include "op/scan/paimon/merge_group.hpp"
#endif

namespace sirius::pipeline {
class sirius_pipeline;
}

namespace sirius::op::scan::paimon_parquet {
// Remains available to the GPU scan operator after the one-shot take.
struct append_group_identity {
  uint64_t scan_id, contract, split_index, first_file, files, unit, rows;
  int64_t snapshot_id;
  bool raw_dv{};
  bool merge{};
  // Final prefix including workspace, reduction, delivery and partitions.
  // The separate query lease still owns the original, possibly larger grant.
  uint64_t execution_bytes{};
};
std::optional<append_group_identity> append_identity(scan_info const&) noexcept;
// Independent RAW only. After successful scheduled decode, one delivery can
// claim the actual reader count (including zero). Identity rows stay pre-filter.
std::optional<uint64_t> take_raw_decoded_rows(scan_info const&) noexcept;
std::unique_ptr<batch_coalescer> make_append_coalescer(size_t bytes);

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
void check_append_sort_capacity(pipeline::sirius_pipeline const& pipe);

// A scheduled input cannot be replayed once its unique payload has moved.
std::optional<append_group_identity> append_input_identity(operator_data const*) noexcept;
bool append_input_consumed(operator_data const* input) noexcept;

#endif

struct packed_bounds {
  uint64_t device_per_host{};
  uint64_t sort_live_rows{};

  // Zero capacity means the caller cannot certify a closed set of tiers.
  bool exceeds_sort_capacity(size_t columns, uint64_t capacity) const noexcept
  {
    return capacity && columns && sort_live_rows > capacity / sizeof(int64_t) / columns;
  }
};

struct group_hooks {
  size_t window{};
  std::function<void(uint64_t, uint64_t, uint64_t, uint64_t, packed_bounds)> register_bounds;
  std::function<void(std::shared_ptr<void const> const&)> start_group, finish_group;
  std::function<std::shared_ptr<void const>(uint64_t)> reserve_resident;
  std::function<group_capacity()> available;
  std::function<void(std::shared_ptr<void const> const&)> notify_prepared{};
  uint64_t dv_capacity_bytes{};
  std::optional<append_range> range{};
};

// The metadata worker reads each DV against the admitted original file positions.
struct keyed_read {
#ifdef SIRIUS_PAIMON_MOR
  std::function<merge_layout(size_t)> merge;
#endif
#ifdef SIRIUS_PAIMON_DV
  std::function<std::vector<file_deletions>(prepared_group&, scan_manager::preparation_stop_token)>
    read;
  std::function<uint64_t(size_t, size_t)> scratch{};
#endif
};

// One ordered source per bound input and attempt. Supply immutable, already
// authorized splits. Bind the query budget wakeup to this coordinator. The
// caller must retain both the plan and budget claim in each returned lease.
gpu_ingestible::preparation_source make_append_source(
  std::vector<std::shared_ptr<append_split const>> const& splits,
  scan_contract_id contract,
  uint64_t generation,
  group_limits limits,
  reserve_group reserve,
  std::function<void(scan_manager::preparation_wakeup)> bind_wakeup,
  io::ioctx_resolver resolve,
  keyed_read keyed  = {},
  group_hooks hooks = {});

// End execution before handing the view downstream. Its buffers keep
// their own lease until the final device use, including on failed joins.
struct running_group {
  std::function<void(std::shared_ptr<void const> const&)> finish;
  std::shared_ptr<void const> lease;
  ~running_group()
  {
    if (lease) finish(lease);
  }
  running_group()                                = default;
  running_group(running_group const&)            = delete;
  running_group& operator=(running_group const&) = delete;
};

// Pass input.get_scan_info(). One task takes the group, including on failure.
// The task keeps the returned owner through stream completion, as for decode().
// A failed take/decode is terminal for this input. Never retry it in place.
std::unique_ptr<decoded_group> decode_scheduled(scan_info const& input,
                                                scan_contract_id contract,
                                                uint64_t generation,
                                                ::cuda::stream_ref stream,
                                                ::cuda::mr::device_resource_ref mr,
                                                scan_manager::preparation_stop_token stop,
                                                append_split const* expected = nullptr,
                                                running_group* running       = nullptr);
}  // namespace sirius::op::scan::paimon_parquet
