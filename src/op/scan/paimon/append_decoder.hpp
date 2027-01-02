// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once
#include "io/ioctx_resolver.hpp"
#include "op/scan/gpu_ingestible_types.hpp"
#include "op/scan/paimon/append_group.hpp"
#ifdef SIRIUS_PAIMON_DV
#include "op/scan/paimon/deletion_visibility.hpp"
#endif
#include "op/scan/parquet_materialize.hpp"
#include "op/scan/row_lineage.hpp"
#include "scan_manager/preparation_stop_token.hpp"

#include <rmm/mr/limiting_resource_adaptor.hpp>

#include <bit>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <ostream>
#include <vector>

namespace sirius::op::scan::paimon_parquet {
inline constexpr std::size_t max_traced_deleted_positions = 1024;

// Cap serialized DV position arrays so high-delete multi-million-row files
// cannot exhaust host memory when SIRIUS_PAIMON_TRACE is enabled, while
// preserving exact position lists for small conformance and unit fixtures.
inline void format_dv_trace_fields(std::ostream& line,
                                   std::vector<uint8_t> const* bits,
                                   std::size_t limit = max_traced_deleted_positions)
{
  std::size_t total = 0;
  if (bits) {
    for (uint8_t byte : *bits)
      total += static_cast<std::size_t>(std::popcount(byte));
  }
  line << R"(,"has_dv":)" << (bits ? "true" : "false") << R"(,"deleted_positions":[)";
  std::size_t emitted = 0;
  if (bits && limit > 0) {
    for (std::size_t j = 0; j < bits->size() && emitted < limit; ++j) {
      for (unsigned b = (*bits)[j]; b && emitted < limit; b &= b - 1)
        line << (emitted++ ? "," : "") << j * 8 + std::countr_zero(b);
    }
  }
  line << "]";
  if (total > emitted) line << R"(,"deleted_positions_truncated":true)";
  line << R"(,"deleted_rows":)" << total;
}
// Necessary closed BIGINT interval on a stable field ID. The caller still
// evaluates the entire predicate. Only independent Append may use the hint.
struct append_range {
  int32_t field_id;
  int64_t min, max;
};

// One grant from the execution budget. The caller retains its scan/plan owner
// in this lease. An empty result signals transient pressure, never EOF.
// Exceptions propagate unchanged. A budget abort (operation_canceled)
// alone is not a user interrupt. The query owner signals that separately.
using reserve_group = std::function<std::shared_ptr<void const>(group_size const&)>;

// Keep the grant until after scan_info releases its datasource references.
struct group_owner {
  std::shared_ptr<void const> lease;
  std::shared_ptr<append_split const> split;
};

#ifdef SIRIUS_PAIMON_MOR
struct merge_layout;
#endif
// Only allocated for diagnostic runs. Times are steady-clock nanoseconds.
struct file_timing {
  uint64_t loads{};
  int64_t begin{}, open{}, trailer{}, fetch{}, parse{}, schema{}, row_groups{}, ready{};
  int64_t dv_begin{}, dv_read{}, dv_bitmap{}, dv_release{}, dv_end{};
};

struct prepared_group final : group_owner, scan_info {
  prepared_group(group_owner owner, std::vector<fadvise_entry> hints);
  // Scheduled units are numbered in claim order within a contract and generation.
  uint64_t generation{}, unit{};
  std::size_t first_file{};
  group_size charge{};
  // Grants and retry boundaries cover whole files, including skipped rows.
  uint64_t selected_rows{};
  uint64_t file_rows(size_t i) const;
  // The packed footer may narrow charge, but the original claim stays live.
  uint64_t granted_host{}, granted_device{};
  group_capacity available{};
  size_t requested_files{}, reserve_attempts{};
  int fd_errno{};
  unsigned fd_retries{};
  size_t attempted_files{}, open_sources{}, open_fds{};
  uint64_t projected_chunks{}, row_groups{}, footer_bytes{}, prepare_ns{};
  char const* shrink{"none"};
  std::function<void(std::shared_ptr<void const> const&)> start_group, finish_group;
#ifdef SIRIUS_PAIMON_MOR
  std::shared_ptr<merge_layout const> merge_plan;
#endif
  std::function<void()> confirm_pack;
  // Explicit reader I/O and output allocations share this cap until the read
  // retires; cuDF's transient decompression scratch uses the stream-attached
  // task reservation (`workspace_bytes`). Only output remains charged afterwards.
  uint64_t buffer_limit{};
  uint64_t aligned_chunks{};
  uint64_t read_buffer_limit() const;
  row_lineage positions;
  parquet_read_metrics metrics;
  std::vector<file_timing> timings;
#ifdef SIRIUS_PAIMON_DV
  std::vector<file_deletions> deletions;
#endif
  // Footer-ordered decoder columns -> logical output slots.
  std::vector<size_t> order;
  std::vector<parquet_source> sources;
  cudf::io::parquet_reader_options options =
    cudf::io::parquet_reader_options::builder().use_pandas_metadata(false).build();

  std::size_t estimated_bytes() const noexcept override;
  std::size_t preparation_bytes() const noexcept override { return granted_host; }
};

// Direct fixture entry for tests of the worker and file lifetime. Production
// scans use make_append_source and decode_scheduled in append_source.hpp.
namespace testing {
std::unique_ptr<prepared_group> prepare(std::shared_ptr<append_split const> split,
                                        std::size_t first_file,
                                        scan_contract_id contract,
                                        group_limits limits,
                                        reserve_group const& reserve,
                                        io::ioctx_resolver const& resolve,
                                        scan_manager::preparation_stop_token stop,
                                        std::optional<append_range> range = std::nullopt);

}  // namespace testing

// The table's buffers retain a reference to device. Keep both at stable
// addresses and lend only a view to downstream operations.
class decoded_group {
 public:
  ~decoded_group();
  decoded_group(decoded_group const&)            = delete;
  decoded_group& operator=(decoded_group const&) = delete;
  prepared_group const& source() const { return *input; }
#ifdef SIRIUS_PAIMON_DV
  std::vector<file_deletions> take_deletions() { return std::move(input->deletions); }
#endif
  cudf::size_type num_rows() const { return columns->num_rows(); }
  cudf::table_view view() const { return columns->view(); }

 private:
  std::unique_ptr<prepared_group> input;
  rmm::mr::limiting_resource_adaptor device;
  std::unique_ptr<cudf::table> columns;
  struct assembly;
  std::unique_ptr<assembly> pending;
  decoded_group(std::unique_ptr<prepared_group> group, ::cuda::mr::device_resource_ref mr);
  friend std::unique_ptr<decoded_group> decode(std::unique_ptr<prepared_group>,
                                               ::cuda::stream_ref,
                                               ::cuda::mr::device_resource_ref,
                                               scan_manager::preparation_stop_token);
};

// Consumes the task exactly once. Keep the result through last device use and
// keep the borrowed stream and upstream resource alive through result destruction.
// Cancellation is checked around the synchronous materialization call. A stop
// request does not interrupt reads inside that call.
std::unique_ptr<decoded_group> decode(std::unique_ptr<prepared_group> group,
                                      ::cuda::stream_ref stream,
                                      ::cuda::mr::device_resource_ref mr,
                                      scan_manager::preparation_stop_token stop);
}  // namespace sirius::op::scan::paimon_parquet
