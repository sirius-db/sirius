/*
 * Copyright 2025, Sirius Contributors.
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

#pragma once

#include "compression/simpatico_codegen/src/codegen/selection/decompression_pushdown_policy.hpp"
#include "config.hpp"
#include "creator/config.hpp"
#include "exchange/host_staging.hpp"
#include "exec/config.hpp"
#include "expression_evaluator/query_policy.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/dynamic_filter/config.hpp"
#include "output/parquet_spec.hpp"
#include "scan_manager/config.hpp"

#include <cucascade/cudf/disk_io_context.hpp>
#include <cucascade/memory/config.hpp>
#include <cucascade/memory/net_topology.hpp>
#include <cucascade/memory/topology_discovery.hpp>

#include <cmath>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace YAML {
class Node;
}

namespace sirius {

namespace config {

/// Static fallback for operator batch/partition sizing, used when no GPU is
/// visible; the per-operator alias constants below keep it as their last-resort
/// value for unwired construction paths.
constexpr uint64_t DEFAULT_BATCH_SIZE = 800ULL * 1024 * 1024;  // 800 MiB

/// Shared operator batch default: 2.5% of the smallest visible GPU's total memory,
/// clamped to [512 MiB, 5 GiB]; DEFAULT_BATCH_SIZE when no GPU is visible. Queried
/// once per process (memoized). Hardware resolution derives operator batch sizes
/// from this value. When YAML explicitly configures an
/// effective GPU capacity, sirius_config narrows the shared defaults from the resolved
/// memory-space configs before applying explicit operator_params overrides.
uint64_t derived_default_batch_size();

constexpr uint64_t DEFAULT_SCAN_TASK_BATCH_SIZE = DEFAULT_BATCH_SIZE;
constexpr uint64_t DEFAULT_HASH_PARTITION_BYTES = DEFAULT_BATCH_SIZE;
constexpr uint64_t DEFAULT_CONCAT_BATCH_BYTES   = DEFAULT_BATCH_SIZE;
constexpr uint64_t DEFAULT_SORT_SAMPLE_BYTES    = DEFAULT_BATCH_SIZE;

/// Fallback BUILD_PROBE budgets with the default hash partition size equal to batch size.
/// Resolution derives the index budget from startup hash_partition_bytes; the resident budget
/// remains batch-derived. At >= 4 bytes per row, an 8x index budget covers the former 2x payload
/// threshold, subject to the cuDF row limit and the independent resident budget.
constexpr uint64_t DEFAULT_MAX_BUILD_HASH_TABLE_BYTES     = 8 * DEFAULT_BATCH_SIZE;
constexpr uint64_t DEFAULT_MAX_BUILD_PROBE_RESIDENT_BYTES = 8 * DEFAULT_BATCH_SIZE;
constexpr uint64_t DEFAULT_MAX_BROADCAST_JOIN_SIZE        = 256ULL * 1024 * 1024;  // 256 MiB

constexpr uint64_t DEFAULT_MAX_DISTRIBUTED_BROADCAST_BUILD_BYTES = 8ULL << 30;  // 8 GiB

/// Approximate cuco hash-table bytes per build row: 8-byte hash/index slots at 0.5 occupancy.
/// Capacity rounding and auxiliary allocations are excluded; this is an admission estimate.
constexpr uint64_t BUILD_PROBE_HASH_TABLE_BYTES_PER_ROW = 16;

/// Multi-GPU small-table threshold, charged per GPU. A partition-sizing consumer (hash join,
/// merge_group_by) keeps inputs below `num_gpus * this` on a single GPU (one partition) to avoid
/// cross-device overhead; above it, the multi-GPU floor of `num_gpus` partitions kicks in.
constexpr uint64_t PARTITION_SMALL_TABLE_BYTES_PER_GPU = 16ULL * 1024 * 1024;  // 16 MB

/// Fraction of a GPU's memory limit used per sort partition when max_sort_partition_bytes is 0.
/// (With sort_partition_auto_sizing off: of the GPU memory free when the boundaries are computed.)
constexpr double DEFAULT_MAX_SORT_PARTITION_MEMORY_FRACTION = 0.33;

/// Default for sort_partition_auto_sizing: SORT_SAMPLE derives the number of range partitions from
/// the GPU memory limit, the merge route, the number of GPUs and the cuDF row limit
/// (op::compute_sort_partition_sizing). Off restores the previous rule: the data size over
/// max_sort_partition_memory_fraction of the GPU memory free at that moment.
constexpr bool DEFAULT_SORT_PARTITION_AUTO_SIZING = true;

/// Default for sort_coalesce_memory_fraction: the share of one GPU's memory that the inputs of the
/// local sorts running at the same time may add up to. One sorted run is at most this fraction
/// of the GPU's memory divided by sort_coalesce_concurrent_runs.
///
/// Why 0.25: a coalesced sort task holds its input batches, their concatenation, the sort's
/// scratch and the sorted copy, about 3.3 times the run, so the sorts running at once stay near
/// 80% of the GPU at their peak only while each of them sorts a full run.
inline constexpr double DEFAULT_SORT_COALESCE_MEMORY_FRACTION = 0.25;

/// Default for sort_coalesce_concurrent_runs: how many full runs one GPU sorts at the same time.
/// One run is sort_coalesce_memory_fraction of the GPU divided by this, and a GPU starts another
/// sort only while the inputs of its running sorts stay within the fraction. 0 restores the
/// previous rule: a run is the fraction divided by the GPU executor thread count and every
/// thread may sort one.
///
/// Why 2: the sort is a small part of the work on the batches it reads, so two at a time keep up
/// with the scan, and a run of an eighth of the GPU covers several scan batches, which is what
/// lowers the number of runs per range partition and so the merge passes.
inline constexpr uint64_t DEFAULT_SORT_COALESCE_CONCURRENT_RUNS = 2;

/// Default for sort_merge_max_fan_in: the most runs one MERGE_SORT task reads. A partition with
/// more runs is merged in passes.
///
/// Why 8: the k-way tile merge's cost per row grows about linearly with the fan-in, while a
/// higher fan-in only saves a logarithmic number of passes, and a task's window budget is shared
/// by the runs it reads, so a higher fan-in also means smaller merge rounds. Measured, the extra
/// passes of a low fan-in (which rewrite a partition's rows and may spill them again) cost less
/// than merging many runs at once. It is only an upper bound: op::merge::derive_merge_config
/// lowers the fan-in further when the task budget cannot hold that many windows at the
/// window-row floor, and clamps it to the kernel's limit (op::merge::kMaxKwayMergeInputs).
inline constexpr uint64_t DEFAULT_SORT_MERGE_MAX_FAN_IN = 8;

/// Bits of sort_merge_disabled_rules: the sizing and planning rules of the MERGE_SORT merge that
/// can be switched off one by one (op::merge::merge_rule documents each). A set bit restores the
/// behaviour from before the rule; the setting exists to measure each rule's effect.
namespace sort_merge_rule {
inline constexpr uint64_t HUFFMAN_PLAN           = uint64_t{1} << 0;
inline constexpr uint64_t BUDGET_FLOOR           = uint64_t{1} << 1;
inline constexpr uint64_t PARTITION_BUDGET       = uint64_t{1} << 2;
inline constexpr uint64_t IN_PLACE_RESERVATION   = uint64_t{1} << 3;
inline constexpr uint64_t ROUND_ROWS             = uint64_t{1} << 4;
inline constexpr uint64_t ROW_COUNT_GUARD        = uint64_t{1} << 5;
inline constexpr uint64_t ONE_SHOT_ESTIMATE      = uint64_t{1} << 6;
inline constexpr uint64_t SINGLE_RUN_PASSTHROUGH = uint64_t{1} << 7;
inline constexpr uint64_t STRING_SLOT_ESTIMATE   = uint64_t{1} << 8;
inline constexpr uint64_t ONE_SHOT_FIT           = uint64_t{1} << 9;
/// Every rule bit.
inline constexpr uint64_t ALL = (uint64_t{1} << 10) - 1;
}  // namespace sort_merge_rule

/// Default for sort_merge_disabled_rules: every rule is in force but the one-shot cold-start
/// estimate, which measured slower (see op::merge::merge_rule::one_shot_estimate).
inline constexpr uint64_t DEFAULT_SORT_MERGE_DISABLED_RULES = sort_merge_rule::ONE_SHOT_ESTIMATE;

/// Row-count ratio gate for switching STANDARD-mode MARK joins to cudf::mark_join (build on the
/// left/output side) instead of cudf::filtered_join (build on the right side). mark_join only
/// wins when the left side is much smaller than the right (probe) side.
///
/// Provenance: a standalone microbenchmark (see issue #510) compared filtered_join (build right,
/// probe left) vs. mark_join (build left, probe right) — including the BOOL8 scatter that
/// resolve_mark_join_result performs — across many left/right size ratios on an NVIDIA L4. The
/// scatter cost was negligible and identical for both. filtered_join won at or near parity and
/// only lost once the right side was roughly >= 3-4x the left side, i.e. when mark_join's build
/// side (left) was substantially smaller. We default to 8.0 (well above the measured ~3-4x
/// crossover) so the switch only triggers when it is a clear win, leaving headroom for the fact
/// that the crossover is hardware- and workload-dependent. Recalibrate per GPU; set to 0 to
/// disable (always use filtered_join).
constexpr double DEFAULT_MARK_JOIN_BUILD_SWITCH_RATIO = 8.0;

struct valid_domain_coverage_threshold {
  [[nodiscard]] bool operator()(double value) const noexcept
  {
    return std::isfinite(value) && value > 0.0;
  }
  [[nodiscard]] static constexpr char const* description() noexcept
  {
    return "must be finite and greater than 0.0";
  }
};

/// Test build-key uniqueness at runtime when the planner could not prove it statically.
///
/// cudf's general hash join probes twice — a count pass to size the output, then a retrieve pass —
/// while cudf::distinct_hash_join probes once, because a distinct build bounds the output by the
/// probe row count. Sirius already implements both, but the distinct path is gated on a *proof* of
/// uniqueness, which only a declared PRIMARY KEY on a catalog table can supply. The runtime test is
/// one cudf::distinct_count pass over the build keys, taken only in BUILD_PROBE mode.
///
/// Temporarily off by default (issue #1600): cudf::distinct_count can hit a cuCollections bug
/// (NVIDIA/cuCollections#834) on some key distributions. Re-enable once the fix ships in libcudf.
constexpr bool DEFAULT_ENABLE_RUNTIME_DISTINCT_BUILD_PROBE = false;

constexpr bool DEFAULT_ENABLE_DENSE_COUNT_JOIN = true;

constexpr bool DEFAULT_ENABLE_DELIM_AGGREGATE_REUSE = true;

/// Merge sibling correlated `[NOT] EXISTS` with one `=` and one `<>` correlation over the same
/// table into one scan and a per-key MIN/MAX aggregate.
constexpr bool DEFAULT_ENABLE_EXISTS_MINMAX_REWRITE = true;

/// Aggregate below a join that only adds variable-width columns the aggregate groups by, and
/// combine the partial results above it. The join is an inner join, or an outer join that keeps
/// every row of the aggregated side.
constexpr bool DEFAULT_ENABLE_PARTIAL_AGGREGATE_BELOW_JOIN = true;

/// Restrict every table a delim subquery ties to its correlation column by an equality, before
/// DuckDB orders the joins.
constexpr bool DEFAULT_ENABLE_SUBQUERY_KEY_CARRY = true;

/// Answer a correlated `EXISTS` from a scalar aggregate subquery over the same rows.
constexpr bool DEFAULT_ENABLE_EXISTS_FROM_AGGREGATE = true;

/// 0 = auto: a share of GPU tier capacity, mirroring max_sort_partition_bytes. The
/// histogram is 2 * key_range * slot_bytes, so it tracks the key domain rather than
/// any fixed size, and a constant admits it at one data size and rejects it at the next.
constexpr uint64_t DEFAULT_DENSE_COUNT_JOIN_MAX_BYTES = 0;

/// Share of GPU tier capacity the histogram may occupy when the budget is auto. Tasks
/// plan a full-width histogram each rather than slicing a shared one, so a concurrent
/// pipeline can hold one per thread.
constexpr double DEFAULT_DENSE_COUNT_JOIN_MEMORY_FRACTION = 0.10;

/// Share of one GPU's memory a grouped aggregation's table may hold while its state cannot be
/// evicted.
constexpr double DEFAULT_AGG_TABLE_MEMORY_FRACTION = 0.25;

/// Budget when GPU tier capacity cannot be read at planning time.
constexpr uint64_t DENSE_COUNT_JOIN_FALLBACK_MAX_BYTES = 2ULL * 1024 * 1024 * 1024;  // 2 GiB

/// 0 = auto: a share of the pinning GPU memory space's capacity, below.
constexpr uint64_t DEFAULT_PIN_TABLE_UNIQUE_EXACT_MAX_BYTES = 0;

/// Share of the GPU memory space capacity that the values retained across all columns may occupy
/// in the pin-time exact uniqueness check when its cap is auto. The check's peak is about three
/// times the retained bytes, so this keeps it near 30% of the space.
constexpr double PIN_TABLE_UNIQUE_EXACT_MEMORY_FRACTION = 0.10;

}  // namespace config

/// Merge path for MERGE_SORT: the windowed k-way merge, or one_shot's concat-then-merge.
enum class sort_merge_mode : uint8_t {
  automatic,  ///< "auto": windowed under memory pressure or when any input is not on the GPU
  windowed,   ///< "windowed": always the windowed k-way merge
  one_shot,   ///< "one_shot": always concat-then-merge
};

/// Parse a sort_merge_mode setting value: "auto", "windowed" or "one_shot", case-insensitive.
/// Returns std::nullopt for anything else.
[[nodiscard]] inline std::optional<sort_merge_mode> parse_sort_merge_mode(
  std::string_view value) noexcept
{
  auto equals_ignore_case = [](std::string_view lhs, std::string_view rhs) noexcept {
    if (lhs.size() != rhs.size()) { return false; }
    for (std::size_t i = 0; i < lhs.size(); ++i) {
      const char c     = lhs[i];
      const char lower = (c >= 'A' && c <= 'Z') ? static_cast<char>(c - 'A' + 'a') : c;
      if (lower != rhs[i]) { return false; }
    }
    return true;
  };
  if (equals_ignore_case(value, "auto")) { return sort_merge_mode::automatic; }
  if (equals_ignore_case(value, "windowed")) { return sort_merge_mode::windowed; }
  if (equals_ignore_case(value, "one_shot")) { return sort_merge_mode::one_shot; }
  return std::nullopt;
}

/// The setting spelling of a sort_merge_mode: "auto", "windowed" or "one_shot".
[[nodiscard]] inline std::string_view to_string(sort_merge_mode mode) noexcept
{
  switch (mode) {
    case sort_merge_mode::automatic: return "auto";
    case sort_merge_mode::windowed: return "windowed";
    case sort_merge_mode::one_shot: return "one_shot";
  }
  return "auto";
}

/// Spelling converters for the typed configuration (see config/enum_concepts.hpp).
inline bool string_to_enum(std::string_view text, sort_merge_mode& out)
{
  auto const parsed = parse_sort_merge_mode(text);
  if (parsed) { out = *parsed; }
  return parsed.has_value();
}
inline bool enum_to_string(sort_merge_mode value, std::string& out)
{
  out = to_string(value);
  return true;
}

/// Parameters controlling operator-level resource sizing.
/// Fields are YAML-configurable unless documented as engine-owned; runtime test hooks require
/// `SIRIUS_ENABLE_TEST_OPTIONS=1`.
/// Hardware-independent defaults; resolution supplies capacity-derived batch sizes.
struct operator_params {
  /// Connection-local optimization policy, snapshotted before query execution.
  bool enable_late_materialization    = true;
  bool enable_fused_scan_filter       = true;
  bool enable_low_cardinality_groupby = true;

  /// Connection-local deferral thresholds, copied into each query's planning policy.
  int late_materialization_min_boundaries                  = 4;
  std::int64_t late_materialization_min_value_x_boundaries = 128;
  bool late_materialization_count_defer                    = false;
  std::int64_t late_materialization_min_value_compressed   = 1;
  codegen::fused_scan_policy fused_scan;

  /// Construct defaults with a shared batch size and 8x BUILD_PROBE budgets.
  static operator_params with_batch_size(uint64_t batch_size);

  /// Engine-owned query policy. The user-facing setting defaults to enabled, but an unwired
  /// execution context stays fail-closed until the engine snapshots the connection value.
  bool like_swar_fastpath                           = false;
  expression_evaluator_strategy expression_strategy = expression_query_policy{}.strategy;
  bool enable_regex_jit                             = expression_query_policy{}.regex_jit;

  [[nodiscard]] expression_query_policy expression_policy() const noexcept
  {
    return {expression_strategy, enable_regex_jit};
  }

  /// Target batch size (bytes) for DuckDB scan tasks.
  uint64_t scan_task_batch_size = config::DEFAULT_SCAN_TASK_BATCH_SIZE;

  /// Maximum bytes per sort partition (0 = auto based on max_sort_partition_memory_fraction).
  uint64_t max_sort_partition_bytes = 0;

  /// Fraction of a GPU's memory limit per sort partition when max_sort_partition_bytes is 0.
  double max_sort_partition_memory_fraction = config::DEFAULT_MAX_SORT_PARTITION_MEMORY_FRACTION;

  /// Automatic choice of the sort partition count (SET sort_partition_auto_sizing); false = the
  /// previous rule based on the GPU memory free when the boundaries are computed.
  bool sort_partition_auto_sizing = config::DEFAULT_SORT_PARTITION_AUTO_SIZING;

  /// Merge path for MERGE_SORT (SET sort_merge_mode): auto, windowed or one_shot.
  sort_merge_mode sort_merge_mode_setting = sort_merge_mode::automatic;

  /// Maximum rows per input window (n) of the windowed merge (0 = derive per device).
  uint64_t sort_merge_window_rows = 0;

  /// Output chunk target (bytes) per windowed merge task (0 = derive per device).
  uint64_t sort_merge_output_bytes = 0;

  /// In auto mode, the windowed path is taken when partition + output exceed this fraction of
  /// the GPU (0 = derive from the device's GPU memory size).
  double sort_merge_one_shot_max_fraction = 0;

  /// Most runs one merge task reads; a partition with more runs is merged in passes.
  uint64_t sort_merge_max_fan_in = config::DEFAULT_SORT_MERGE_MAX_FAN_IN;

  /// Bit set of config::sort_merge_rule values: the merge rules that are switched off (0 = all
  /// in force; the default switches off the one-shot cold-start estimate only).
  uint64_t sort_merge_disabled_rules = config::DEFAULT_SORT_MERGE_DISABLED_RULES;

  /// Whether the per-batch sort of ORDER BY orders string keys and multi-column keys by radix
  /// sorts over an encoding of the keys (SET sort_key_encoding) instead of cuDF's comparison sort.
  bool sort_key_encoding = true;

  /// Whether ORDER BY sorts groups of input batches as one run each, so a range partition
  /// receives few large runs instead of one per input batch (SET sort_coalesce_runs).
  bool sort_coalesce_runs = true;

  /// Share of one GPU's memory for the inputs of concurrently running local sorts; one run is at
  /// most this fraction of the GPU divided by sort_coalesce_concurrent_runs.
  double sort_coalesce_memory_fraction = config::DEFAULT_SORT_COALESCE_MEMORY_FRACTION;

  /// Full runs one GPU sorts at the same time (SET sort_coalesce_concurrent_runs). 0: one per GPU
  /// executor thread, with no bound on how many sorts run at once.
  uint64_t sort_coalesce_concurrent_runs = config::DEFAULT_SORT_COALESCE_CONCURRENT_RUNS;

  /// Whether the local sort and the range partitioning of ORDER BY are scheduled ahead of the
  /// tasks that produce their input, and the producer of a coalescing sort is held back while
  /// twice sort_coalesce_memory_fraction of every GPU is waiting unsorted (SET
  /// sort_input_backpressure). Off: plan order, and the producer is never held back.
  bool sort_input_backpressure = true;

  /// Whether runs are also coalesced when a sort key is a string. It applies only while
  /// sort_key_encoding is on: the encoded sort costs the same per row at any run size, while
  /// cuDF's comparison sort of string keys gets slower per row as a run grows, by more than the
  /// saved merge passes give back for keys with many distinct values.
  bool sort_coalesce_string_keys = true;

  /// Target size (bytes) per hash partition for joins and group-bys.
  uint64_t hash_partition_bytes = config::DEFAULT_HASH_PARTITION_BYTES;

  /// Target output batch size (bytes) for CONCAT and REPLICATE. REPLICATE may exceed the target by
  /// one row.
  uint64_t concat_batch_bytes = config::DEFAULT_CONCAT_BATCH_BYTES;

  /// Target output size (bytes) of each cross product task. A pair of input batches whose cross
  /// join is larger is split into tasks over row ranges of the left batch.
  uint64_t cross_join_task_bytes = config::DEFAULT_BATCH_SIZE;

  /// Target size (bytes) of data to sample before computing sort partition boundaries.
  uint64_t sort_sample_bytes = config::DEFAULT_SORT_SAMPLE_BYTES;

  /// Estimated per-GPU cuco hash-table byte budget for BUILD_PROBE, computed from measured rows.
  /// Defaults to 8x startup-resolved hash_partition_bytes unless explicitly configured.
  /// SET hash_partition_bytes does not re-derive it; 0 disables BUILD_PROBE including MARK.
  uint64_t max_build_hash_table_bytes = config::DEFAULT_MAX_BUILD_HASH_TABLE_BYTES;

  /// Per-GPU decoded build payload budget for BUILD_PROBE. The folded batch stays read-locked
  /// for the probe stream, and folding may temporarily hold both inputs and output. Admission
  /// uses a per-partition average for hash partitioning, so skew and concurrent joins can exceed
  /// available memory. Defaults to 8x batch size; 0 disables BUILD_PROBE including MARK.
  // SET/RESET overrides are connection-local and captured in the query options snapshot.
  uint64_t max_build_probe_resident_bytes = config::DEFAULT_MAX_BUILD_PROBE_RESIDENT_BYTES;

  /// Maximum build-side bytes for a broadcast join. A build below this size is eligible to be
  /// replicated to every GPU (instead of hash-partitioning across GPUs) when the probe side is
  /// large relative to the build side. See compute_hash_join_partition_strategy.
  uint64_t max_broadcast_join_size = config::DEFAULT_MAX_BROADCAST_JOIN_SIZE;

  /// For STANDARD-mode MARK joins: build the hash table on the left/output side via
  /// cudf::mark_join (instead of on the right side via filtered_join) when the right (probe)
  /// side has at least this many times more rows than the left side. mark_join only wins when
  /// the left side is substantially smaller; the crossover is hardware-dependent (~3-4x on an
  /// L4 in the issue #510 microbenchmark, defaulted higher to stay conservative). Set to 0 to
  /// disable (always use filtered_join).
  double mark_join_build_switch_ratio = config::DEFAULT_MARK_JOIN_BUILD_SWITCH_RATIO;

  /// Engine-owned policy: when enabled and the planner could not prove build-key uniqueness, test
  /// it at runtime (one cudf::distinct_count pass over the build keys) and take the single-pass
  /// cudf::distinct_hash_join when the keys are distinct. Temporarily disabled pending issue #1600.
  /// BUILD_PROBE mode only, INNER/LEFT equality joins with null-unequal semantics. Tests retain
  /// direct programmatic control of this field to exercise both implementations. See
  /// DEFAULT_ENABLE_RUNTIME_DISTINCT_BUILD_PROBE.
  bool enable_runtime_distinct_build_probe = config::DEFAULT_ENABLE_RUNTIME_DISTINCT_BUILD_PROBE;

  /// Enable dynamic filters for eligible hash joins.
  bool enable_dynamic_filter = true;

  /// Enable Bloom accumulation for non-broadcast hash builds with more than one partition.
  bool enable_dynamic_filter_multi_partition = true;

  /// Engine-owned per-GPU Bloom-array cap, always 4x this query's scan batch size.
  /// Saturate overflow; YAML and SQL cannot override the budget independently.
  [[nodiscard]] uint64_t max_dynamic_filter_bloom_bytes_per_gpu() const noexcept
  {
    return memory::saturating_mul(4, scan_task_batch_size);
  }

  /// Distributed execution: "host:port" of every rank's exchange listener, indexed by rank.
  /// Fewer than two run in one process. Every rank runs the same SQL over every file of each table
  /// and scans its own share of the files; rank 0 returns the result.
  std::vector<std::string> exchange_peers;
  /// This process's rank among exchange_peers.
  uint32_t exchange_rank = 0;
  /// Distributed execution: a hash join's build side goes to every rank, and its probe side stays
  /// where it is, when the build's estimated size is at most this and sending it to every rank
  /// moves fewer bytes than hashing both sides would. Every rank holds the whole build, so this
  /// bounds it per GPU. The same on every rank: ranks that choose differently fail the query.
  uint64_t max_distributed_broadcast_build_bytes =
    config::DEFAULT_MAX_DISTRIBUTED_BROADCAST_BUILD_BYTES;
  /// Distributed execution: "auto", "always", "never" or "remote" host-stage the exchange's writes
  /// to peers (sirius::exchange::host_staging).
  exchange::host_staging exchange_host_staging = exchange::host_staging::automatic;
  /// Distributed execution: "auto", "require" or "off" put the exchange's rings in fabric memory,
  /// so that GPUs on other nodes of the NVLink domain write them over NVLink.
  exchange::mnnvl_mode exchange_mnnvl = exchange::mnnvl_mode::automatic;
  /// Distributed execution: the exchange's frame size; a positive multiple of 256.
  uint64_t exchange_frame_bytes = 8ull << 20;
  /// Distributed execution: send frames, shared by all peers.
  uint32_t exchange_send_frames = 16;
  /// Distributed execution: receive frames (credits) each peer may fill; over TCP lanes, one per
  /// lane in flight.
  uint32_t exchange_recv_frames_per_peer = 8;
  /// Distributed execution: TCP lanes per rank to ranks on other hosts; 0 shares 16 among the
  /// ranks on this host.
  uint32_t exchange_tcp_lanes = 0;

  /// Nonzero: the number of the next distributed query, set by a gateway that numbers every
  /// rank's queries. Must increase; zero numbers queries per process.
  uint64_t distributed_query_id = 0;

  /// More than one rank: plans are split across processes and exchange rows.
  [[nodiscard]] bool distributed() const noexcept { return exchange_peers.size() > 1; }

  /// Emit build-key min/max filters in addition to membership filters.
  bool enable_dynamic_zone_map_filter = false;

  /// Skip an eligible key when its complete build meets this known row-domain coverage. A key is
  /// eligible when proven unique, or declared through `pin_table(..., unique_cols => [...])` on a
  /// matching materialized Parquet pin. Unknown or zero domains disable the gate, as do values
  /// above 1.
  double dynamic_filter_domain_coverage_threshold =
    sirius::op::default_dynamic_filter_domain_coverage_threshold;

  /// Hash-IN-list size limit as a fraction of the smallest known probe-GPU L2, in [0, 1]. Larger
  /// sets use Bloom; unknown L2 makes the hash IN-list ineligible.
  double dynamic_filter_inlist_max_l2_fraction = 0.125;

  /// Disable post-decode filtering above this measured keep ratio. Values are in [0, 1]; 1 keeps
  /// the scan-level gate active.
  double dynamic_filter_keep_threshold = 0.9;

  /// Let grouped-aggregation partitions size from projected input.
  bool enable_runtime_size_estimation = false;

  /// Fold a grouped aggregation's input into one hash table per GPU that lives across batches
  /// (`op::table_aggregate_state`) instead of aggregating every batch on its own. Applies to
  /// one fixed-width key with COUNT, SUM, MIN, MAX and AVG; every other aggregation, and every
  /// batch a table cannot take, keeps the per-batch path. Ignored while
  /// `enable_runtime_size_estimation` is on.
  bool agg_table_enabled = false;

  /// Share of one GPU's memory a table of `agg_table_enabled` may hold, in (0, 1]. The table
  /// cannot be spilled, so the share is what other operators lose while it lives.
  double agg_table_memory_fraction = config::DEFAULT_AGG_TABLE_MEMORY_FRACTION;

  /// Cap in bytes on one table of `agg_table_enabled`, below the share above; 0 = no cap.
  uint64_t agg_table_budget_bytes = 0;

  /// Test hook: the first N table folds of each grouped aggregate throw `rmm::out_of_memory`
  /// after the fold has been applied, so that the task is replayed with the same batch. The
  /// failures alternate between inside the table (rows applied, result not built) and after the
  /// table returned its result.
  uint64_t test_inject_agg_table_fold_oom = 0;

  /// Decide decimal and wide integer SUM widening from base-table statistics at plan time: an
  /// aggregate input with a proven magnitude bound skips the per-batch min/max scan and its stream
  /// synchronization (planner::resolve_sum_input_bounds). Off: every batch is measured.
  bool enable_decimal_sum_stats_bound = true;

  /// Zone-map pruning of pinned-table chunks at cache-serve time: skip cached chunks whose pin-time
  /// min/max statistics prove the scan's pushed-down filter matches no rows. Gates BOTH the
  /// pin-time statistics capture and the serve-side survivor plan: a table pinned while the flag is
  /// off carries no zone maps and cannot prune until re-pinned with the flag on.
  bool enable_pinned_zone_map_pruning = true;

  /// Enable cuDF hardware (on-GPU) decompression for compressed parquet scans. Off by default:
  /// opt-in because the driver-only support probe returns true on GPUs (e.g. Turing/T4) whose
  /// runtime path actually fails. When explicitly enabled, and every GPU reports support via
  /// cucascade topology's runtime_properties, SiriusContext exports LIBCUDF_HW_DECOMPRESSION=ON
  /// for the lifetime of the context so cuDF's parquet reader routes supported codecs through
  /// the hardware decompression engine.
  bool use_hw_decompression = false;

  /// Store eligible integer and fixed-point DECIMAL columns in carriers selected from exact
  /// per-chunk bounds during pinning. Matching pinned scans derive targets from recorded storage
  /// metadata; other scans use native carriers. Logical types remain unchanged, and type-sensitive
  /// boundaries restore native carriers.
  bool enable_compressed_materialization = true;

  /// Keep a VARCHAR column whose Simpatico pin is dictionary-encoded as a cuDF DICTIONARY32 carrier
  /// (keys plus codes) past the scan, so a grouped aggregate groups on its codes instead of decoded
  /// strings. Independent of `enable_compressed_materialization`. A column the scan filters on
  /// keeps its native carrier.
  bool enable_dictionary_carrier = false;

  /// Prove pinned parquet columns distinct at pin time and let the join planner treat a build key
  /// proven distinct like a PRIMARY KEY, so the join takes the single-pass distinct hash join.
  /// When on, pin_table observes every column of a parquet pin (and of a native table's pin when
  /// late materialization is on); an observed column must be an integer column without a repeated
  /// value in any chunk, or any column of a table under late_mat::small_table_max_rows rows, to
  /// stay a candidate. When off, the planner ignores pin-time facts and the pin observes nothing,
  /// so late materialization gets no proof either.
  bool prove_unique_keys{true};

  /// Cap, in bytes, on what a pin retains across all columns for the exact uniqueness check, which
  /// sorts a whole column when its chunks overlap in range. Integer columns take priority over the
  /// others when the cap is short, and earlier columns over later ones; the check's peak GPU use
  /// is about three times the cap. A column that no longer fits stays unproven. 0 = a share
  /// (config::PIN_TABLE_UNIQUE_EXACT_MEMORY_FRACTION) of the pinning GPU memory space's capacity.
  uint64_t unique_exact_max_bytes{config::DEFAULT_PIN_TABLE_UNIQUE_EXACT_MAX_BYTES};

  /// Enable DENSE_COUNT_JOIN planning for eligible aggregates.
  bool enable_dense_count_join = config::DEFAULT_ENABLE_DENSE_COUNT_JOIN;

  /// Compute a decorrelated subquery's MIN/MAX/AVG per key from the outer rows its delim CTE
  /// materializes rather than by rescanning the subquery's tables, when those rows are provably the
  /// same. See `reuse_delim_rows_for_subquery_aggregates`.
  bool enable_delim_aggregate_reuse = config::DEFAULT_ENABLE_DELIM_AGGREGATE_REUSE;

  /// Size RIGHT hash joins from their build side so a build that fits runs BUILD_PROBE, streaming
  /// the probe instead of folding each probe partition whole.
  bool stream_right_joins = true;

  /// Rewrite sibling correlated `[NOT] EXISTS (... t.k = outer.k AND t.x <> outer.x)` over the
  /// same table into one scan and `MIN(t.x), MAX(t.x) GROUP BY k`. See
  /// `rewrite_correlated_inequality_exists`.
  bool enable_exists_minmax_rewrite = config::DEFAULT_ENABLE_EXISTS_MINMAX_REWRITE;

  /// Compute `SUM`/`MIN`/`MAX` per join key below a join whose other side only adds
  /// variable-width group-by columns, so the join repeats them once per key instead of once per
  /// row. The join is an inner join, or an outer join that keeps every row of the aggregated
  /// side. See `push_partial_aggregates_below_joins`.
  bool enable_partial_aggregate_below_join = config::DEFAULT_ENABLE_PARTIAL_AGGREGATE_BELOW_JOIN;

  /// Under `delim_join_as_cte`, a subquery restricted to the outer rows' keys on one column also
  /// gets them on every column of another table an equality ties to it. See
  /// `carry_subquery_keys_across_equalities`.
  bool enable_subquery_key_carry = config::DEFAULT_ENABLE_SUBQUERY_KEY_CARRY;

  /// Drop a correlated `EXISTS` whose rows a scalar aggregate subquery of the same query also
  /// reads, and keep the outer rows that have a group. See `answer_exists_from_aggregate`.
  bool enable_exists_from_aggregate = config::DEFAULT_ENABLE_EXISTS_FROM_AGGREGATE;

  /// Distributed execution: apply a HAVING above a grouped aggregate's merge to the partial
  /// groups that the Parquet footers prove already whole (see op::complete_group_having).
  bool enable_complete_group_having = true;

  /// Join a lookup table whose columns are only GROUP BY keys after the aggregation. See
  /// `join_dimensions_after_aggregate`.
  bool enable_late_dimension_join = false;

  /// Compute a projection's expression below the inner join under it when that narrows the rows.
  /// See `push_narrowing_expressions`.
  bool enable_narrowing_expression_pushdown = true;

  /// Engine-owned histogram budget; 0 = derive from GPU tier capacity. A key range that
  /// does not fit declines the fusion, leaving the ordinary join + aggregate.
  uint64_t dense_count_join_max_bytes = config::DEFAULT_DENSE_COUNT_JOIN_MAX_BYTES;

  /// Share of GPU tier capacity for the histogram when the budget above is 0.
  double dense_count_join_memory_fraction = config::DEFAULT_DENSE_COUNT_JOIN_MEMORY_FRACTION;

  /// Admission-time GPU allocation: target bytes of projected scan output per GPU.
  /// At query start, the engine estimates total scan output bytes from the plan's
  /// estimated_cardinality × per-column width, then assigns
  /// ceil(total_bytes / admission_bytes_per_gpu) GPUs, clamped to [1, active_gpu_count].
  /// 0 disables dynamic estimation and falls back to topology.gpus_per_query.
  uint64_t admission_bytes_per_gpu = 0;

  /// Bytes assumed per variable-width column (VARCHAR, LIST, etc.) when computing
  /// per-row byte estimates for admission. Only used when admission_bytes_per_gpu > 0.
  uint64_t avg_variable_column_bytes = 32;

  /// Most uncached footers the footer-statistics pass reads for one scan, remote and local files
  /// apart: -1 no limit, 0 cached only. Explicit analysis and pin warming are exempt.
  std::int64_t parquet_footer_statistics_max_remote_reads = 1024;
  std::int64_t parquet_footer_statistics_max_local_reads  = 16384;
};

struct telemetry_config {
  /// Off in released extensions (SIRIUS_DISTRIBUTION_DEFAULTS), on otherwise.
  static bool const default_enable_quent;

  bool enable_quent{default_enable_quent};
  /// Capture NVTX ranges (Sirius and libcudf) into Quent; no-op when
  /// enable_quent is false.
  bool enable_nvtx{false};

  std::string output_directory{"telemetry_data"};
  std::string engine_name{"siriusDB"};
  /// Optional override naming an NVTX injection library. Normally Sirius uses
  /// its loadable DSO or the initializer embedded in a static DuckDB host. An
  /// NVTX_INJECTION64_PATH already in the environment takes precedence.
  std::string nvtx_injection_lib{};
};

/// Which cuCascade io stack reads and writes the spill files of a DISK memory space.
enum class disk_io_backend : uint8_t {
  AUTOMATIC,  ///< cuCascade's choice: cuFile when GPUDirect Storage works, else io_uring
  URING,      ///< io_uring reactors
  CUFILE,     ///< cuFile reactors; POSIX I/O where GPUDirect Storage is off or unavailable
};

[[nodiscard]] std::optional<disk_io_backend> parse_disk_io_backend(std::string_view name) noexcept;
[[nodiscard]] std::string_view to_string(disk_io_backend backend) noexcept;

/// Spelling converters for the typed configuration (see config/enum_concepts.hpp).
inline bool string_to_enum(std::string_view text, disk_io_backend& out)
{
  auto const parsed = parse_disk_io_backend(text);
  if (parsed) { out = *parsed; }
  return parsed.has_value();
}
inline bool enum_to_string(disk_io_backend value, std::string& out)
{
  out = to_string(value);
  return true;
}

/// Spill-file I/O of one DISK memory space (`sirius.memory.disk.io`, `sirius.space.disk[].io`).
struct disk_io_config {
  /// Unset selects the default: the cuFile reactors when this build has them, else AUTOMATIC.
  std::optional<disk_io_backend> backend;
  /// false: buffered I/O through the page cache. true: O_DIRECT, and GPUDirect Storage with the
  /// cuFile reactors.
  bool direct_io{false};
  /// Reactor threads serving the space's transfers; 0 keeps cuCascade's own count (4 io_uring
  /// reactors, a pinned group of cuFile reactors per GPU).
  std::size_t reactors{8};

  [[nodiscard]] bool operator==(const disk_io_config&) const = default;
};

/// The backend @p config resolves to in this build (see disk_io_config::backend).
[[nodiscard]] disk_io_backend effective_disk_io_backend(const disk_io_config& config) noexcept;

/// The cuCascade options that build the io context described by @p config.
[[nodiscard]] cucascade::disk_io_context_options to_disk_io_context_options(
  const disk_io_config& config);

/// Parameters controlling Simpatico compression. The unprefixed fields apply to
/// pin_table(tier=>'host' or 'gpu'); the spill_ fields apply to batches the downgrade
/// executor spills to the host or disk tier.
struct compression_config {
  /// Attempt Simpatico compression for host/GPU pins by default. Explicit table
  /// plans override automatic spill-policy selection; size/ratio gates and
  /// encoding failures may leave chunks uncompressed. A per-call opt-out wins.
  bool enable_pin_table_compression{true};

  /// Minimum chunk size (uncompressed bytes) below which compression is
  /// skipped and the chunk is stored uncompressed.  0 = no threshold.
  std::size_t min_batch_size_bytes{1ULL * 1024 * 1024};  // 1 MiB

  /// Maximum compressed footprint, as a fraction of the batch's original device
  /// size, for the compressed form to be kept.  When the compressed header +
  /// payload exceeds this fraction of the original (i.e. compression saved too
  /// little), the compressed data is discarded and the uncompressed batch is used.
  /// Must be finite and non-negative. Values above 1 deliberately allow compressed
  /// representations that expand relative to the original batch.
  //  Default 0.75 (that coincides with a 1.33x compression ratio).
  double max_compressed_fraction{0.75};

  /// Select plans automatically for a GPU-tier pin only when its uncompressed size (the first
  /// chunk's bytes per row times the table's rows) is at least this fraction of the memory of
  /// the GPUs it pins to. A smaller pin is stored uncompressed: it frees little GPU memory and
  /// its scans still pay for decoding. Host pins are not gated, as fewer bytes always shorten
  /// their host-to-device copies. Explicit table plans are not gated either. Finite and
  /// non-negative; 0 disables the gate.
  double min_table_device_fraction{0.05};

  /// Directory containing per-table Simpatico plan files for input-table
  /// compression.  Each file is named "<table_name>.<ext>" (any extension);
  /// its contents are the multi-column plan DSL (columns separated by "---"
  /// lines) passed to simpatico::compress_with_plan after column selection.
  /// An empty directory setting or no readable, nonempty matching file selects plans
  /// automatically. A matching plan that does not cover pinned columns leaves the pin raw.
  std::string input_plan_dir{};

  /// Store batches the downgrade executor spills to the host or disk tier
  /// Simpatico-compressed, with per-type default plans, and decode them on their way
  /// back to the GPU. A batch whose compressed form saves too little (see
  /// spill_max_compressed_fraction) or fails to encode spills uncompressed.
  bool enable_spill_compression{false};

  /// Batches smaller than this spill uncompressed.
  std::size_t spill_min_batch_bytes{64ULL * 1024 * 1024};  // 64 MiB

  /// Keep a spilled batch compressed only when its header + payload is at most this
  /// fraction of the batch's device size. Finite and non-negative; values above 1
  /// allow compressed forms that expand relative to the original batch.
  double spill_max_compressed_fraction{0.75};

  /// Encode a spilled batch only when this fraction of its size could be reserved in
  /// its GPU memory space (the encoder's headroom); otherwise it spills uncompressed.
  /// In [0, 1]; 0 skips the check.
  double spill_encode_reserve_fraction{0.5};

  /// A row-range reader (the windowed merge) copies the compressed payload of a spilled host
  /// or disk batch to the device once, whole, when it is at most this many bytes, and decodes
  /// every row range from that copy. A larger payload is read range by range. 0 disables the
  /// copy.
  std::size_t spill_read_cache_max_bytes{64ULL * 1024 * 1024};  // 64 MiB

  /// The windowed merge decodes a spilled compressed batch whole, instead of window by window,
  /// when it has at most two merge windows of rows and decodes to at most this many bytes. The
  /// run is then windowed by slices of the decoded batch. 0 always reads by row range.
  std::size_t spill_whole_decode_max_bytes{256ULL * 1024 * 1024};  // 256 MiB

  /// When the encoder's headroom is not grantable while other spill encodes run on the same
  /// GPU, wait up to this many milliseconds for one of them to end and try again, instead of
  /// spilling the batch uncompressed at once. 0 never waits.
  std::uint64_t spill_encode_wait_ms{1000};

  /// Spilled batches of the same column types that one set of sampled per-column plans
  /// encodes before the columns are sampled again. Plans are dropped early when a batch
  /// compresses clearly worse with them than the batch they were sampled on. 1 samples every
  /// batch. At least 1.
  std::uint64_t spill_plan_reuse_batches{8};
};

class configuration_input_error : public std::runtime_error {
 public:
  using std::runtime_error::runtime_error;
};

class parsed_sirius_config;

namespace config {
class node;
struct user_config;
}  // namespace config

/// The egress NIC a REST pool would use (the configured @c rest.interface, else the default
/// route's interface), as cuCascade discovers it; @c nullopt when there is none or it cannot be
/// read.  cuCascade's own discovery in production.
using egress_nic_probe = std::function<std::optional<cucascade::memory::nic_topology>(
  std::string_view configured_interface)>;

/// cuCascade's egress-NIC discovery, exactly as the REST pool planner runs it.  Never throws.
[[nodiscard]] std::optional<cucascade::memory::nic_topology> discover_egress_nic(
  std::string_view configured_interface);

/// Whether the REST reactor count may be sized from the egress NIC rather than from the CPU count:
/// kernel TLS is loaded and the NIC's queue IRQs are steered to a strict subset of its NUMA node's
/// cores.  When the NIC also has fewer than @c exec::rest_reactors_max IRQ CPUs, the default is one
/// reactor per IRQ CPU (at least @c exec::rest_reactors_min_kernel_tls); see
/// @c rest_reactor_irq_cpus and @c exec::derive_thread_defaults.
[[nodiscard]] bool rest_reactors_sized_from_nic(
  cucascade::memory::kernel_tls_info const& kernel_tls,
  std::optional<cucascade::memory::nic_topology> const& egress_nic) noexcept;

/// The IRQ CPU count the REST reactor default maps to: the egress NIC's IRQ CPU count when
/// @c rest_reactors_sized_from_nic, otherwise 0 (the CPU-count default applies).
[[nodiscard]] std::size_t rest_reactor_irq_cpus(
  cucascade::memory::kernel_tls_info const& kernel_tls,
  std::optional<cucascade::memory::nic_topology> const& egress_nic) noexcept;

/// The @c rest.max_connections default: 128 with kernel TLS loaded, 64 (cuCascade's default)
/// without.  Capped at half of @p queue_depth (each connection needs a primary and a cancel SQE),
/// so an explicit smaller @c rest.queue_depth stays valid.
[[nodiscard]] std::size_t default_rest_max_connections(
  cucascade::memory::kernel_tls_info const& kernel_tls, std::size_t queue_depth) noexcept;

/// The @c rest.min_mtu default for @p egress_nic: the NIC's MTU when the topology reports a
/// jumbo-frame interface (an MTU above the standard Ethernet 1500), so a connection that negotiated
/// smaller segments is rejected and retried on the next address; 0 (no check) otherwise, including
/// when there is no NIC information.
[[nodiscard]] std::size_t default_rest_min_mtu(
  std::optional<cucascade::memory::nic_topology> const& egress_nic) noexcept;

/// The CPUs a REST pool built from (@c rest_n_reactors, @c rest) would pin to, sorted:
/// cuCascade's @c planned_reactor_cpus in production.  May throw.
using rest_reactor_cpu_planner =
  std::function<std::vector<int>(std::size_t n_reactors, cucascade::io::rest::config const& rest)>;

/**
 * @brief Remove the CPUs the pinned REST reactors will take from each of @p pools.
 *
 * A pool without an affinity starts from @p allowed (the configuring thread's mask); a pool
 * whose affinity lies entirely on reactor CPUs keeps it rather than losing every CPU.
 *
 * @return The reserved CPUs, sorted; empty when nothing is reserved (the switch is off, planning
 * failed, the reactors run unpinned, or they would take every allowed CPU), and the pools are
 * then left untouched.
 */
[[nodiscard]] std::vector<int> reserve_cpus_for_rest_reactors(
  scan_manager::scan_manager_config const& scan_manager,
  rest_reactor_cpu_planner const& plan,
  std::vector<int> const& allowed,
  std::span<exec::thread_pool_config* const> pools);

struct sirius_config {
  sirius_config()  = default;
  ~sirius_config() = default;

  // Explicit hardware-resolving helpers for internal configuration consumers.
  // Runtime startup takes parsed_sirius_config instead.
  void load_from_file(const std::filesystem::path& config_path);
  /// Replace all settings with hardware-resolved defaults. Apply programmatic
  /// overrides afterwards; use parsed_sirius_config::resolve for a supplied topology.
  void apply_defaults();
  [[nodiscard]] int max_concurrent_queries() const noexcept { return _max_concurrent_queries; }

  [[nodiscard]] const cucascade::memory::system_topology_info& get_hw_topology() const noexcept
  {
    return _hw_topology;
  }

  [[nodiscard]] const std::vector<cucascade::memory::memory_space_config>&
  get_memory_space_configs() const noexcept;

  /// The smallest GPU's downgrade threshold: the bytes a GPU holds before Sirius starts moving
  /// data off it. 0 when no GPU capacity is configured.
  [[nodiscard]] std::uint64_t smallest_gpu_downgrade_threshold() const;
  /// Spill-file I/O settings of the DISK memory space @p disk_id; the defaults when the space
  /// has no `io` block.
  [[nodiscard]] disk_io_config get_disk_io_config(int disk_id) const;

  [[nodiscard]] const creator::task_creator_config& get_task_creator_config() const noexcept;

  [[nodiscard]] const scan_manager::scan_manager_config& get_scan_manager_config() const noexcept;

  /// The read path's caching configuration (the
  /// @c sirius.executor.scan_manager.cache YAML block).  Stored inside the
  /// scan_manager config, which is its only consumer, so the two can never
  /// disagree.
  [[nodiscard]] const cucascade::io::cache::config& get_cache_config() const noexcept
  {
    return _scan_manager_config.cache;
  }

  /// Overwrite the stored scan_manager_config. Allows callers (e.g.
  /// SiriusContext::initialize()) to persist runtime-derived wiring so a later
  /// get_scan_manager_config() reflects the actual scan_manager state.
  void set_scan_manager_config(scan_manager::scan_manager_config config) noexcept;

  /// Set the in-memory S3 fallback. Credentials are never loaded from YAML.
  /// Set this before initializing consumers of the scan-manager configuration.
  void set_object_store_config(cucascade::io::object_store_config config) noexcept;

  [[nodiscard]] const exec::thread_pool_config& get_gpu_pipeline_executor_config() const noexcept;

  /// Rank CPU boundary shared by pool startup, metadata placement and lazy I/O/exchange.
  [[nodiscard]] const std::vector<int>& get_startup_cpus() const noexcept
  {
    return _scan_manager_config.startup_cpus;
  }

  /// Startup CPUs for unconfigured worker/management and exchange threads, excluding
  /// reserved reactor CPUs when any were reserved. Explicit pool masks remain authoritative
  /// within the rank boundary.
  [[nodiscard]] std::vector<int> get_worker_startup_cpus() const;

  /// CPUs reserved for the pinned REST reactors and kept out of every Sirius
  /// thread pool's affinity; empty when nothing is reserved.
  [[nodiscard]] const std::vector<int>& get_rest_reactor_cpus() const noexcept
  {
    return _rest_reactor_cpus;
  }

  [[nodiscard]] const exec::downgrade_executor_config& get_downgrade_executor_config()
    const noexcept;

  /// How GPU pipeline executors wait for a reservation that is not granted at once
  /// (`sirius.executor.pipeline.wait_for_memory_on_worker`, `fail_fast_on_full_gpu_oom`).
  [[nodiscard]] const exec::reservation_wait_policy& get_reservation_wait_policy() const noexcept
  {
    return _reservation_wait_policy;
  }

  [[nodiscard]] const operator_params& get_operator_params() const noexcept
  {
    return _operator_params;
  }

  [[nodiscard]] operator_params& get_operator_params() noexcept { return _operator_params; }

  [[nodiscard]] const telemetry_config& get_telemetry_config() const noexcept
  {
    return _telemetry_config;
  }

  [[nodiscard]] const compression_config& get_compression_config() const noexcept
  {
    return _compression_config;
  }

  [[nodiscard]] compression_config& get_compression_config() noexcept
  {
    return _compression_config;
  }

  output::parquet_compression parquet_output_compression() const noexcept
  {
    return _parquet_output_compression;
  }

  /// How many GPUs to allocate per query. 0 = use all active GPUs (default).
  /// Limits each query to the first @c gpus_per_query entries of the sorted
  /// active-GPU list; the rest are left available for future concurrent queries.
  [[nodiscard]] int gpus_per_query() const noexcept { return _gpus_per_query; }

 private:
  friend class parsed_sirius_config;

  /// Apply the knobs derived from the rest of the configuration: the readahead
  /// scan budgets, the @c pipeline_width stamp and the uring prefetch
  /// reactors, in that order. Called by
  /// parsed_sirius_config::resolve after memory capacities and operator
  /// defaults are resolved.
  void finalize_derived_config();

  /// The gds scan backend reads for one GPU per process: fails when @c _memory_space_configs
  /// has more than one GPU memory space and the backend is gds. Called from
  /// @ref finalize_derived_config.
  void enforce_native_backend_for_multi_gpu();

  /// Re-default @c _scan_manager_config.rest.n_max_concurrent_scans to a
  /// multiple of the configured pipeline pool size. Object-store reads are
  /// latency-bound, so the readahead needs several splits in flight per pipeline
  /// thread to stay ahead of demand. Called from
  /// @ref finalize_derived_config; an explicit config value is left alone.
  void derive_rest_scan_budget();

  /// Re-default @c _scan_manager_config.uring.n_max_concurrent_scans to the
  /// configured pipeline pool size (one scan per pipeline thread), so the local
  /// readahead runs with the width the executor can actually use. Called from
  /// @ref finalize_derived_config; an explicit config value (an explicit 0
  /// included) is left alone.
  void derive_uring_scan_budget();

  /// Restrict the GPU pipeline, scan manager, task creator and downgrade pools
  /// to the CPUs the REST reactors will not pin to (see
  /// @c scan_manager_config::reserve_rest_reactor_cpus).  Called from
  /// @ref finalize_derived_config.
  void reserve_rest_reactor_cpus();

  cucascade::memory::system_topology_info _hw_topology{};
  int _gpus_per_query = 0;
  std::vector<cucascade::memory::memory_space_config> _memory_space_configs;
  /// `io` blocks of the DISK memory spaces, by disk id.
  std::map<int, disk_io_config> _disk_io_configs;
  creator::task_creator_config _task_creator_config;
  /// Query admission limit (`sirius.max_concurrent_queries`).
  int _max_concurrent_queries{1};
  scan_manager::scan_manager_config _scan_manager_config{};
  exec::thread_pool_config _gpu_pipeline_executor_config{
    .num_threads = exec::default_gpu_pipeline_num_threads, .thread_name_prefix = "gpu_pipeline"};
  exec::downgrade_executor_config _downgrade_executor_config;
  exec::reservation_wait_policy _reservation_wait_policy;
  operator_params _operator_params;
  telemetry_config _telemetry_config;
  compression_config _compression_config;
  /// CPUs the REST reactors will pin to, reserved from the thread pools (empty: none).
  std::vector<int> _rest_reactor_cpus;
  output::parquet_compression _parquet_output_compression{output::parquet_compression::snappy};
};

/// Checks that @p directory can take spill files: it is a directory (created if it is missing)
/// and a file can be created in it. Throws std::runtime_error naming the directory and the
/// reason otherwise. An empty path is not checked (no disk tier is built from it).
void validate_spill_directory(const std::string& directory);

/// Validated configuration intent. Construction and parsing never discover hardware.
/// Resolution produces a separate value and leaves the specification unchanged.
class parsed_sirius_config {
 public:
  parsed_sirius_config();
  /// The YAML file at @p path, which holds one document. @throws configuration_input_error naming
  /// @p path when it cannot be read, is not well-formed YAML, or a value or a rule fails.
  static parsed_sirius_config from_file(const std::filesystem::path& path);
  /// A document yaml-cpp has loaded; errors name @p source_path when given.
  static parsed_sirius_config from_node(const YAML::Node& root,
                                        const std::filesystem::path& source_path = {});
  /// A document config::parse_yaml has read; errors name @p source_path when given.
  /// @throws configuration_input_error when a value or a rule fails.
  static parsed_sirius_config from_document(const config::node& document,
                                            const std::filesystem::path& source_path = {});
  /// The same intent from the typed user configuration: its user-defined values are read back, so
  /// fallbacks fill in the rest and every block's rules hold, also for a configuration built in
  /// code. @throws configuration_input_error when a value or a rule fails.
  static parsed_sirius_config from_user_config(const config::user_config& user);
  /// What the user configured, read back: the values the user defined, fallbacks for the rest.
  [[nodiscard]] const config::user_config& get_user_config() const noexcept;
  [[nodiscard]] const telemetry_config& get_telemetry_config() const noexcept;
  [[nodiscard]] const operator_params& get_operator_params() const noexcept;
  [[nodiscard]] const compression_config& get_compression_config() const noexcept;
  [[nodiscard]] output::parquet_compression parquet_output_compression() const noexcept;
  /// The scan-manager settings as parsed (backend selection, REST tuning, cache). Lets an
  /// embedder check backend-dependent options before the engine is brought up.
  [[nodiscard]] const scan_manager::scan_manager_config& get_scan_manager_config() const noexcept;
  /// @p probe finds the egress NIC, once, when a value derived from it is unnamed (the REST reactor
  /// count, which also needs loaded kernel TLS, or @c rest.min_mtu); tests inject a fixed NIC.
  [[nodiscard]] sirius_config resolve(const cucascade::memory::system_topology_info& topology,
                                      const egress_nic_probe& probe = discover_egress_nic) const;

 private:
  struct Impl;
  explicit parsed_sirius_config(std::shared_ptr<const Impl> impl);
  /// from_user_config, naming @p source_path in resolution errors.
  static parsed_sirius_config from_user_config(const config::user_config& user,
                                               const std::filesystem::path& source_path);
  std::shared_ptr<const Impl> impl_;
};

/**
 * @brief Resolve what the user configured against this machine: memory spaces through the
 * cuCascade configurator, hardware-derived defaults for every value the user left unset (thread
 * and reactor counts, batch sizes, REST limits from the egress NIC), and the checks that need
 * them.
 *
 * @param probe finds the egress NIC when a value derived from it is unset; tests inject one.
 * @throws configuration_input_error when the configuration cannot work on @p topology.
 */
[[nodiscard]] sirius_config create_sirius_config(
  const config::user_config& user,
  const cucascade::memory::system_topology_info& topology,
  const egress_nic_probe& probe = discover_egress_nic);

/**
 * @brief The user configuration that reproduces @p resolved: @p user's values and fallbacks, plus
 * every value resolution derived from the machine for an option @p user left unset (thread and
 * reactor counts, scan budgets, REST limits, preparation limits, batch sizes, the GPU count, and
 * the initial host pools when every NUMA node got the same count). Resolving it again on the same
 * machine gives a configuration that runs with the same values.
 */
[[nodiscard]] config::user_config effective_user_config(const config::user_config& user,
                                                        const sirius_config& resolved);

/**
 * @brief The YAML text of the effective configuration of @p resolved, resolved from @p user:
 * effective_user_config with every value spelled out, behind a comment saying what the file is.
 * Developer-only settings the user did not define are left out unless @p developer; the rest
 * still resolves to the same values, since only fallbacks and values derived alike are left out.
 */
[[nodiscard]] std::string effective_config_text(const sirius_config& resolved,
                                                const config::user_config& user,
                                                bool developer);

/**
 * @brief Write effective_config_text (developer-only settings in developer mode only) to @p path:
 * creates the directory and replaces the file whole. @throws std::exception when it cannot be
 * written.
 */
void write_effective_config(const std::filesystem::path& path,
                            const sirius_config& resolved,
                            const config::user_config& user);

}  // namespace sirius
