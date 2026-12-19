// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/gpu_ingestible.hpp"
#include "op/scan/paimon/append_decoder.hpp"
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
#include "op/scan/paimon/merge_group.hpp"
#endif

namespace sirius::op::scan::paimon_parquet {
// Remains available to the GPU scan operator after the one-shot take.
struct append_group_identity {
  uint64_t scan_id, contract, split_index, first_file, files, unit, rows;
  int64_t snapshot_id;
  bool raw_dv{};
  bool merge{};
};
std::optional<append_group_identity> append_identity(scan_info const&) noexcept;
std::unique_ptr<batch_coalescer> make_append_coalescer(size_t bytes);

#ifdef SIRIUS_PAIMON_NATIVE_SCAN
// A scheduled input cannot be replayed once its unique payload has moved.
bool append_input_consumed(operator_data const* input) noexcept;

#endif

// The metadata worker reads each DV against the admitted original file positions.
struct keyed_read {
#ifdef SIRIUS_PAIMON_NATIVE_SCAN
  std::function<merge_layout(size_t)> merge;
  std::function<std::vector<file_deletions>(prepared_group const&,
                                            scan_manager::preparation_stop_token)>
    read;
#endif
};

// One ordered source per bound input and attempt. Supply immutable, already
// authorized splits. Bind the query budget wakeup to this coordinator. The
// caller must retain both the plan and budget claim in each returned lease.
gpu_ingestible::preparation_source make_append_source(
  std::vector<std::shared_ptr<append_split const>> splits,
  scan_contract_id contract,
  uint64_t generation,
  group_limits limits,
  reserve_group reserve,
  std::function<void(scan_manager::preparation_wakeup)> bind_wakeup,
  io::ioctx_resolver resolve,
  keyed_read keyed = {});

// Pass input.get_scan_info(). One task takes the group, including on failure.
// The task keeps the returned owner through stream completion, as for decode().
// A failed take/decode is terminal for this input. Never retry it in place.
std::unique_ptr<decoded_group> decode_scheduled(scan_info const& input,
                                                scan_contract_id contract,
                                                uint64_t generation,
                                                ::cuda::stream_ref stream,
                                                rmm::device_async_resource_ref mr,
                                                scan_manager::preparation_stop_token stop,
                                                append_split const* expected = nullptr);
}  // namespace sirius::op::scan::paimon_parquet
