// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
#pragma once

#include "op/scan/paimon/paimon_pool_exhausted.hpp"
#include "op/scan/paimon/paimon_read_metadata.hpp"
#include "op/scan/paimon/paimon_split.hpp"
#include "scan_manager/preparation_stop_token.hpp"

#include <functional>
#include <memory>
#include <optional>
#include <shared_mutex>
#include <span>
#include <stdexcept>
#include <vector>

namespace paimon {
class FileSystem;
class MemoryPool;
class SplitReadDescriptor;
}  // namespace paimon
namespace sirius::op::scan {
void check_paimon_stop(scan_manager::preparation_stop_token const&);

// Refusals raised as paimon_planning_error (see #2211):
// - unsupported: an unsupported binding (rejected before planning) or a split
//   or data-file invariant violation found while validating the planned layout.
// - limit: the same request can never fit. Report it without waiting.
// - pressure: a transient reservation refusal. A retry needs a fresh budget.
// A recognized capability gap found during planning returns
// paimon_split_decision::missing_split_eligibility instead of throwing. Only
// the SQL adapter may then keep the original CPU plan. Missing files, corrupt
// metadata, permission errors and cancellation must propagate. Never treat
// every planning exception as a fallback.
enum class paimon_refusal { unsupported, limit, pressure };
class paimon_planning_error : public std::runtime_error {
 public:
  paimon_planning_error(paimon_refusal reason, std::string const& message)
    : std::runtime_error(message), reason(reason)
  {
  }
  paimon_refusal const reason;
};

// A valid layout or indivisible unit cannot fit before execution. Invalid
// bounds and runtime refusals must not authorize SQL fallback.
class paimon_capacity_error final : public paimon_planning_error {
 public:
  explicit paimon_capacity_error(std::string const& message)
    : paimon_planning_error(paimon_refusal::limit, message)
  {
  }
};

// Only the final settlement of all scans can report an insufficient
// statement floor. A single scan's invalid limits are not a fallback signal.
class paimon_query_floor_error final : public paimon_planning_error {
 public:
  explicit paimon_query_floor_error(std::string const& message)
    : paimon_planning_error(paimon_refusal::limit, message)
  {
  }
};

// All limits are explicit. The grant covers plan metadata and SDK pool requests, including buffered
// metadata. The pool does not account for parser, codec or STL allocations.
struct paimon_planning_limits {
  paimon_planning_limits(uint64_t list_rows,
                         uint64_t entry_rows,
                         uint64_t manifest_bytes,
                         uint64_t manifest_file_bytes,
                         uint64_t block_bytes,
                         uint64_t snapshot_bytes,
                         uint64_t pool_bytes)
    : max_manifest_list_rows(list_rows),
      max_manifest_entry_rows(entry_rows),
      max_manifest_bytes(manifest_bytes),
      max_manifest_file_bytes(manifest_file_bytes),
      max_block_decompressed_bytes(block_bytes),
      max_snapshot_bytes(snapshot_bytes),
      max_pool_bytes(pool_bytes)
  {
  }
  uint64_t max_manifest_list_rows, max_manifest_entry_rows, max_manifest_bytes;
  uint64_t max_manifest_file_bytes, max_block_decompressed_bytes, max_snapshot_bytes,
    max_pool_bytes;
};
struct paimon_planning_environment {
  std::shared_ptr<void> modules;
  std::shared_ptr<paimon::FileSystem> filesystem;
  paimon_planning_limits limits;
  // Retain a claim from the caller's query budget. Null signals transient pressure.
  std::function<std::shared_ptr<void>(uint64_t)> reserve_pool;
  // Optional hook to return unused pool bytes once a non-DV plan seals and retires TableScan.
  std::function<void(uint64_t)> shrink_pool{};
};

namespace detail {
struct planning_pool_handle {
  std::shared_ptr<paimon::MemoryPool> pool;
  std::function<bool()> refused;
  std::function<void()> seal;
  std::function<uint64_t()> shrink_to_current;
};
planning_pool_handle make_planning_pool(uint64_t limit, std::shared_ptr<void> claim);
}  // namespace detail

namespace paimon_parquet {
// Heap storage for a copy of an immutable plan value on the supported ABI.
// The caller accounts for the enclosing object or vector storage separately.
uint64_t string_copy_heap_bytes(std::string const&);
uint64_t field_copy_heap_bytes(field const&);
uint64_t file_copy_heap_bytes(file const&);
}  // namespace paimon_parquet

struct paimon_plan_field {
  int32_t id;
  std::string name, type;
  bool nullable;
};
using paimon_plan_file = paimon_parquet::file;
// A stock SDK file listing cannot establish independent-read eligibility.
enum class paimon_split_decision { empty, missing_split_eligibility, raw, raw_dv, merge };
struct paimon_plan_split {
  int32_t bucket;
  // Read-only inventory. The plan owner keeps the backing files at stable addresses.
  std::span<paimon_plan_file const> files;
  paimon_split_decision admission;
  std::size_t sdk_split_index{};
};
struct paimon_plan_owner;
struct paimon_append_plan {
  std::shared_ptr<paimon_plan_owner const> owner;
  std::optional<int64_t> snapshot_id;
  int64_t schema_id;
  std::vector<paimon_plan_field> fields;
  std::vector<paimon_plan_split> splits;
  using decision = paimon_split_decision;
  // Aliases keep the bound SDK plan, descriptors and planning grant alive.
  std::vector<std::shared_ptr<paimon_parquet::append_split const>> raw_splits;
  decision admission;
  // Only a successfully planned, bound snapshot can prove an empty filter result.
  bool partition_pruned_empty{};
  struct pool_reading {
    uint64_t current_bytes{}, peak_bytes{};
  };
  // Only SDK pool requests. The observer retains no reservation or plan.
  pool_reading pool_usage() const;
  std::function<pool_reading()> pool_observer() const;
  // Fixed at publication, before any concurrent deletion-vector reads.
  uint64_t dv_capacity_bytes() const;
  bool has_deletion_index() const;
  std::shared_mutex& selection_gate() const;
  // Borrowed for the lifetime of this plan. Missing or out of range returns null.
  paimon::SplitReadDescriptor const* descriptor(std::size_t split_index) const;
};

// Validate the requested IDs and schema before budgeting. Only a plan can authorize I/O.
paimon_split_decision classify_paimon_read(paimon_read_metadata const&,
                                           std::vector<int32_t> const&);
#if defined(SIRIUS_PAIMON_SPLIT_DESCRIPTOR)
std::shared_ptr<void> load_paimon_append_modules();
#endif

// CPU preparation lane only. The caller authenticates an unevolved schema-0 binding, retains local
// storage and keeps this result through the last consumer. I/O errors (including
// expiration) are hard failures. User cancellation throws sirius::query_interrupted.
std::shared_ptr<paimon_append_plan const> plan_paimon_append(
  paimon_read_metadata const&,
  std::vector<int32_t> const& required_ids,
  paimon_planning_environment,
  scan_manager::preparation_stop_token);
}  // namespace sirius::op::scan
