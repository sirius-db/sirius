/*
 * Copyright 2026, Sirius Contributors.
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

#include "op/scan/duckdb_native_gpu_ingestible.hpp"

#include "transparent/replay_admission.hpp"

// sirius
#include "io/path_utils.hpp"
#include "op/scan/owning_table_view.hpp"

#include <cucascade/cudf/datasource.hpp>
#include <cucascade/io/io_context.hpp>
#include <expression/ast/from_duckdb.hpp>
#include <expression_evaluator/expression_evaluator.hpp>
#include <helper/utils.hpp>
#include <log/logging.hpp>
#include <memory/size_arithmetic.hpp>
#include <op/scan/duckdb_mvcc_visibility.hpp>
#include <op/scan/duckdb_native_decoder.hpp>
#include <op/scan/scan_plan.hpp>
#include <op/scan/scan_utils.hpp>
#include <planner/gpu_admission.hpp>
#include <sirius_context.hpp>

// duckdb
#include <duckdb/main/attached_database.hpp>
#include <duckdb/storage/single_file_block_manager.hpp>
#include <duckdb/storage/storage_manager.hpp>
#include <duckdb/storage/table/row_group.hpp>
#include <duckdb/storage/table/row_group_collection.hpp>
#include <duckdb/storage/table/row_group_segment_tree.hpp>
#include <duckdb/transaction/duck_transaction.hpp>

// cudf
#include <cudf/table/table.hpp>
#include <cudf/types.hpp>

#include <cuda/memory_resource>

// cucascade
#include <cucascade/memory/memory_space.hpp>

// standard library
#include <algorithm>
#include <cstddef>
#include <cstdlib>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <system_error>
#include <utility>
#include <vector>

namespace sirius::op::scan {

namespace {

// Bound the mask for a batch of whole row groups. A single oversized group is
// allowed through the coalescer and is accounted for separately by the caller.
std::size_t native_batch_mask_words(duckdb_native_ingestible_table_info const& info,
                                    std::size_t cap)
{
  constexpr auto unbounded = std::numeric_limits<std::size_t>::max();
  if (!cap) return unbounded;

  // Match the walker's decoded_bytes_budget. Only the offsets are guaranteed
  // for strings. A synthetic rowid is always INT64 regardless of its slot type.
  std::size_t width   = 0;
  std::size_t strings = 0;
  for (std::size_t i = 0; i < info.projected_cols.size(); ++i) {
    if (info.projected_cols[i].is_rowid) {
      width = memory::saturating_add(width, sizeof(std::int64_t));
      continue;
    }
    auto const& type = info.projected_types[i];
    if (!type.is_fixed_width() && !type.is_varchar() && !type.is_array()) return unbounded;
    auto const bytes = planner::column_bytes_per_row(type, sizeof(std::uint32_t));
    width            = memory::saturating_add(width, bytes);
    if (type.is_varchar()) ++strings;
  }
  if (!width) return unbounded;

  // Use the byte cap only if both group budgeting and the coalescer's
  // accumulated-bytes + next-group comparison cannot wrap.
  auto const group = memory::saturating_add(
    memory::saturating_mul(std::numeric_limits<std::int32_t>::max(), width),
    memory::saturating_mul(strings, kCudfInt32StringsThreshold - 1));
  if (memory::saturating_add(std::max(cap, group), group) == unbounded) return unbounded;

  return detail::mask_word_count(cap / width);
}

// All mutable state belongs to one coalescer. The coordinator serializes its operations.
// A pruned group is never eligible, even if another group has the same physical length.
struct disk_scan_visibility {
  struct group {
    std::size_t start;
    std::size_t rows;
    bool pruned;
    bool received = false;
    // nullopt means never prepared or already emitted. A present default mask is clean.
    std::optional<scan_manager::mvcc_chunk_mask> mask{};
  };

  std::uint64_t query;
  std::size_t op;
  scan_contract_id contract;
  std::uint64_t checkpoint;
  duckdb::SingleFileBlockManager const* manager;
  std::vector<group> groups;
  std::size_t pending          = 0;
  std::size_t masked_remaining = 0;  // Includes groups received but not yet emitted.
  native_mask_arena output{};

  group& inspect(duckdb_native_scan_info const& input, std::size_t pos)
  {
    auto const& rg   = input.row_groups[pos];
    auto const& cert = input.certificates()[pos];
    auto const& dep  = input.dependencies()[pos];
    auto& g          = groups.at(rg.row_group_index);
    if (g.pruned || g.received || (g.rows && !g.mask) ||
        g.start != rg.row_group_start || g.rows != rg.row_count ||
        cert.contract_id != contract || cert.split_id != rg.row_group_index ||
        dep.checkpoint_iteration != checkpoint)
      throw std::runtime_error("native visibility row-group identity or coverage mismatch");
    return g;
  }

  void finish(duckdb_native_scan_info& split)
  {
    std::vector<native_mask_view> views;
    views.reserve(split.row_groups.size());
    for (auto const& rg : split.row_groups) {
      auto const& g = groups.at(rg.row_group_index);
      if (!g.received || !g.mask || g.rows != rg.row_count || g.start != rg.row_group_start ||
          g.mask->row_count != (g.mask->has_mask() ? g.rows : 0))
        throw std::logic_error("native visibility batch layout changed");
      views.push_back({g.rows, g.mask->view()});
    }
    auto result = compose_native_mask(views, output);
    split.visibility.emplace(duckdb_native_scan_info::disk_visibility{
      query, op, contract, checkpoint, result.rows, std::move(result.mask)});
    for (auto const& rg : split.row_groups) {
      auto& mask = groups[rg.row_group_index].mask;
      // Published slices retain their own references. Clean batches need no arena.
      if (mask->has_mask() && --masked_remaining == 0) output = {};
      mask.reset();
    }
  }
};

//===----------Batch Coalescer----------===//
class duckdb_native_batch_coalescer : public batch_coalescer {
 public:
  void bind(disk_scan_visibility state)
  {
    if (_visibility || _have_template) throw std::logic_error("late or duplicate disk binding");
    _visibility.emplace(std::move(state));
  }

  bool bound_to(std::uint64_t query, std::size_t op, scan_contract_id contract,
                std::uint64_t checkpoint, duckdb::SingleFileBlockManager const* manager) const
  {
    return _visibility && _visibility->query == query && _visibility->op == op &&
           _visibility->contract == contract && _visibility->checkpoint == checkpoint &&
           _visibility->manager == manager;
  }

  std::size_t target_batch_bytes() const noexcept override { return _cap; }
  std::size_t retained_bytes() const noexcept override { return _acc_bytes; }
  duckdb_native_batch_coalescer(std::size_t approximate_batch_size, std::vector<bool> is_varchar)
    : _cap(approximate_batch_size),
      _is_varchar(std::move(is_varchar)),
      _any_varchar(std::find(_is_varchar.begin(), _is_varchar.end(), true) != _is_varchar.end()),
      _col_bytes(_is_varchar.size(), 0)
  {
  }

  /// @brief Add a new scan info to the coalescer. The input granularity is a single scan info from
  /// a metadata parse task (a chunk of row groups). The output is a vector of scan infos that have
  /// been coalesced, each of which represents the metadata for a data batch.
  std::vector<std::unique_ptr<scan_info>> push(std::unique_ptr<scan_info> info) override
  {
    std::vector<std::unique_ptr<scan_info>> out;
    if (!info) return out;
    size_t cursor = 0;
    for (;;) {
      auto step = advance(*info, cursor, std::numeric_limits<size_t>::max());
      if (step.batch) out.push_back(std::move(step.batch));
      if (step.finished) return out;
    }
  }
  std::unique_ptr<scan_info> partial_emit() override
  {
    if (_acc.empty()) return {};
    return emit_current();
  }
  cursor_step advance(scan_info& input, size_t& cursor, size_t quantum) override
  {
    auto* scan_info = dynamic_cast<duckdb_native_scan_info*>(&input);
    if (_visibility && (!scan_info || scan_info->is_insert_delta || scan_info->visibility ||
                        scan_info->contract_id() != _visibility->contract ||
                        scan_info->block_manager != _visibility->manager))
      throw std::invalid_argument("unexpected native disk visibility input");
    if (scan_info == nullptr) { return {nullptr, true}; }

    if (scan_info->certificates().size() != scan_info->row_groups.size() ||
        scan_info->dependencies().size() != scan_info->row_groups.size()) {
      throw std::invalid_argument(
        "native split requires one certificate and dependency per row group");
    }
    if (!scan_info->datasource) throw std::invalid_argument("native range requires a datasource");
    for (auto const& dependency : scan_info->dependencies()) {
      if (!dependency.datasource ||
          &dependency.datasource->get_io_object() != &scan_info->datasource->get_io_object()) {
        throw std::invalid_argument("native row-group dependency does not match its range");
      }
    }

    if (!_have_template) {
      _datasource    = scan_info->datasource;
      _block_manager = scan_info->block_manager;
      _contract_id   = scan_info->contract_id();
      _have_template = true;
    }

    size_t processed = 0;
    for (; cursor < scan_info->row_groups.size() && processed < quantum; ++cursor, ++processed) {
      auto& rg                        = scan_info->row_groups[cursor];
      auto const certificate_position = cursor;
      auto* group = _visibility ? &_visibility->inspect(*scan_info, cursor) : nullptr;
      if (rg.row_count == 0) {
        if (group) group->received = true;
        continue;
      }

      auto const rg_bytes = rg.decoded_bytes_budget;
      if (!_acc.empty()) {
        bool const exceed_total = (_cap > 0) && (_acc_bytes + rg_bytes > _cap);
        bool exceed_varchar     = false;
        if (_any_varchar) {
          for (std::size_t c = 0; c < _is_varchar.size(); ++c) {
            if (_is_varchar[c] &&
                _col_bytes[c] + rg.varchar_bytes_per_col[c] >= kCudfInt32StringsThreshold) {
              exceed_varchar = true;
              break;
            }
          }
        }
        if (exceed_total || exceed_varchar) { return {emit_current(), false}; }
      }

      // A cap-triggered emission above leaves cursor on this group for the next advance.
      if (group) {
        group->received = true;
        --_visibility->pending;
      }
      note_retained();
      _acc_bytes += rg_bytes;
      if (_any_varchar) {
        for (std::size_t c = 0; c < _is_varchar.size(); ++c) {
          _col_bytes[c] += rg.varchar_bytes_per_col[c];
        }
      }
      _acc.push_back(std::move(rg));
      _certificates.push_back(scan_info->certificates()[certificate_position]);
      auto dependency = scan_info->dependencies()[certificate_position];
      // The output split reads through the coalescer's datasource. Each range opened
      // the same database file separately, so retain the physical proof while
      // binding its dependency to the source that will actually be consumed.
      dependency.datasource = _datasource;
      _dependencies.push_back(std::move(dependency));
    }
    return {nullptr, cursor == scan_info->row_groups.size()};
  }

  std::vector<std::unique_ptr<scan_info>> flush() override
  {
    std::vector<std::unique_ptr<scan_info>> out;
    // The coordinator only flushes after enumeration is done and all ranges have drained.
    if (_visibility && (!_have_template || _visibility->pending != 0))
      throw std::runtime_error("incomplete native disk visibility coverage");
    if (!_acc.empty()) { out.push_back(emit_current()); }
    // Whole scan coalesced to nothing (every row group empty or stats-pruned): emit
    // one empty split so the scan still creates a task. decode_duckdb_native_split
    // turns an empty row-group list into a schema-correct 0-row table. Without this,
    // zero splits mean zero tasks and the pipeline-completion signal never fires.
    if (!_produced_any && _have_template) {
      auto split = std::make_unique<duckdb_native_scan_info>(
        std::vector<duckdb_row_group_metadata>{}, _datasource->duplicate(), _block_manager);
      split->set_contract_payload(_contract_id, {}, {});
      if (_visibility) _visibility->finish(*split);
      _produced_any = true;
      out.push_back(std::move(split));
    }
    return out;
  }

 private:
  std::unique_ptr<scan_info> emit_current()
  {
    auto split = std::make_unique<duckdb_native_scan_info>(
      std::move(_acc), _datasource->duplicate(), _block_manager);
    split->set_contract_payload(_contract_id, std::move(_certificates), std::move(_dependencies));
    if (_visibility) _visibility->finish(*split);
    _acc.clear();
    _certificates.clear();
    _dependencies.clear();
    _acc_bytes = 0;
    std::fill(_col_bytes.begin(), _col_bytes.end(), 0);
    _produced_any = true;
    clear_retained();
    return split;
  }

  std::optional<disk_scan_visibility> _visibility;  // absent for the direct pin builder
  const std::size_t _cap;
  const std::vector<bool> _is_varchar;
  const bool _any_varchar;

  std::vector<std::size_t> _col_bytes;
  std::vector<duckdb_row_group_metadata> _acc;
  std::vector<split_materializer_certificate> _certificates;
  std::vector<split_dependencies> _dependencies;
  std::size_t _acc_bytes = 0;

  bool _have_template           = false;
  bool _produced_any            = false;
  scan_contract_id _contract_id = 0;
  std::shared_ptr<cucascade::io::datasource> _datasource;
  duckdb::SingleFileBlockManager const* _block_manager = nullptr;
};

}  // namespace

void detail::native_mask_capacity::add(std::size_t rows,
                                       bool has_mask,
                                       std::optional<std::size_t> range)
{
  // Individually rounded group lengths bound every partition and ordering.
  auto const group_words = detail::mask_word_count(rows);
  if (group_words > std::numeric_limits<std::size_t>::max() - _all_words)
    throw std::length_error("native visibility word count overflow");
  _all_words += group_words;
  if (!has_mask) return;

  // Each masked batch contains a distinct masked group. Charge it for a full
  // batch including visible neighbors, or for the group itself if oversized.
  if (!_batch_words) _batch_words = native_batch_mask_words(_info, _batch_bytes);
  auto const charge = std::max(group_words, *_batch_words);
  if (!range || range != _range) {
    _closed_words = masked_words();
    _range        = range;
    _first_charge = charge;
    _first_end    = _all_words;
    _per_group    = charge;
    _edges        = charge;
    return;
  }

  // Pay full batches for the first and last masked groups. Any masked batch
  // missing both must lie entirely between them, including its clean neighbors.
  auto const interior = _all_words - group_words - _first_end;
  _edges     = memory::saturating_add(memory::saturating_add(_first_charge, interior), charge);
  _per_group = memory::saturating_add(_per_group, charge);
}

std::size_t detail::native_mask_capacity::masked_words() const
{
  return memory::saturating_add(_closed_words, std::min(_per_group, _edges));
}

std::size_t detail::native_mask_capacity::words() const
{
  return std::min(_all_words, masked_words());
}

//===----------------------------------------------------------------------===//
// duckdb_native_gpu_ingestible — construction
//===----------------------------------------------------------------------===//
duckdb_native_gpu_ingestible::duckdb_native_gpu_ingestible(
  std::unique_ptr<duckdb_native_ingestible_table_info> info)
  : _info(std::move(info))
{
  auto const& bind = *_info;
  if (bind.storage == nullptr) {
    throw std::invalid_argument(
      "[duckdb_native_gpu_ingestible] table_info.storage must be non-null");
  }
  if (bind.context == nullptr) {
    throw std::invalid_argument(
      "[duckdb_native_gpu_ingestible] table_info.context must be non-null");
  }
  if (bind.projected_cols.size() != bind.projected_types.size()) {
    throw std::invalid_argument(
      "[duckdb_native_gpu_ingestible] projected_cols and projected_types must be parallel");
  }

  auto const& layout_ids  = bind.projection_ids;
  auto const source_count = layout_ids.empty() ? bind.column_ids.size() : layout_ids.size();
  _column_layout.data_roles.reserve(source_count);
  _column_layout.materialized_primary_indices.reserve(source_count);
  for (std::size_t slot = 0; slot < source_count; ++slot) {
    auto const column_id = layout_ids.empty() ? slot : layout_ids[slot];
    _column_layout.materialized_primary_indices.push_back(
      bind.column_ids[column_id].GetPrimaryIndex());
    if (slot < bind.projected_output_count) {
      _column_layout.data_roles.push_back(scan_column_layout::data_role::OUTPUT);
      _column_layout.output_data_positions.push_back(slot);
    } else if (layout_ids.empty()) {
      _column_layout.data_roles.push_back(scan_column_layout::data_role::ROW_COUNT_CARRIER);
    } else {
      _column_layout.data_roles.push_back(scan_column_layout::data_role::FILTER_ONLY);
    }
  }
  _column_layout.output_is_identity = true;

  // Eager even when the walk is deferred, so an undecodable type still refuses at plan time.
  if (auto reason = unsupported_projected_type_reason(bind.projected_cols, bind.projected_types)) {
    SIRIUS_LOG_DEBUG("[duckdb_native_gpu_ingestible] non-viable: {}", *reason);
    throw std::runtime_error("duckdb-native scan rejected query: " + *reason);
  }

  auto& sm          = bind.storage->GetAttached().GetStorageManager();
  auto const* sf_bm = dynamic_cast<duckdb::SingleFileBlockManager const*>(&sm.GetBlockManager());
  if (sf_bm == nullptr) {
    throw std::runtime_error(
      "[prepare_duckdb_native_walk] duckdb-native scan rejected query: requires a single-file "
      "block manager");
  }
  _block_manager = sf_bm;

  // Keep the constructor's admission gate even when a caller bypasses L0
  // certification (for example the direct pin path).
  if (sm.IsEncrypted()) {
    throw unsupported_physical_input(
      _info->contract_id,
      sm.GetDBPath(),
      verdict_reason::native_encrypted,
      "duckdb-native scan rejected query: encrypted storage is not GPU-decodable");
  }

  duckdb::vector<duckdb::idx_t> source_ids_fallback;
  if (bind.projection_ids.empty()) {
    source_ids_fallback.reserve(bind.column_ids.size());
    for (duckdb::idx_t i = 0; i < bind.column_ids.size(); ++i) {
      source_ids_fallback.push_back(i);
    }
  }
  auto const& source_ids = bind.projection_ids.empty() ? source_ids_fallback : bind.projection_ids;

  // Pre-build the coalesced filter expression once.
  if (bind.table_filters &&
      (bind.table_filters->HasFilters() || bind.table_filters->HasMultiColumnFilters())) {
    std::vector<std::optional<std::size_t>> emission_order_map(bind.column_ids.size());
    for (std::size_t k = 0; k < source_ids.size(); ++k) {
      emission_order_map[source_ids[k]] = k;
    }

    auto filter_expr_duckdb = sirius::op::convert_table_filters_to_expression(
      *bind.table_filters, bind.column_ids, bind.returned_types, emission_order_map);
    if (filter_expr_duckdb) {
      _filter_expression = std::shared_ptr<duckdb::Expression>(filter_expr_duckdb.release());
    }
  }

  _chunk_row_groups = metadata_parse_chunk();
  // Every native walk is deferred to execution preparation. Seed _num_ranges only as an
  // off-thread safety value; ensure_metadata_prepared() replaces it before publication.
  _num_ranges.store(
    std::max<std::size_t>(1,
                          utils::ceil_div(bind.storage->GetRowGroupCollection()->GetRowGroupCount(),
                                          _chunk_row_groups)),
    std::memory_order_relaxed);
}

//! PartitionStatistics touches ClientContext/LocalStorage (not thread-safe), so this must stay
//! serial; the deferred path runs it from prepare_for_query on the query thread.
void duckdb_native_gpu_ingestible::run_metadata_walk()
{
  auto const& bind = *_info;
  duckdb::Value injected_failure;
  if (bind.context->TryGetCurrentSetting("sirius_test_inject_native_walk_failure",
                                         injected_failure) &&
      !injected_failure.IsNull()) {
    auto const target = injected_failure.ToString();
    if (target == "*" || (!target.empty() && target == bind.table_name)) {
      throw std::runtime_error(
        "duckdb-native scan rejected query: injected native metadata walk "
        "failure for '" +
        bind.table_name + "'");
    }
  }
  auto const iteration_before = _block_manager->GetCheckpointIteration();
  auto plan                   = prepare_duckdb_native_walk(*bind.storage,
                                         *bind.context,
                                         bind.projected_cols,
                                         bind.projected_types,
                                         bind.table_filters.get(),
                                         &bind.column_ids);
  if (!plan.viable) {
    SIRIUS_LOG_DEBUG("[duckdb_native_gpu_ingestible] non-viable: {}",
                     plan.viability_failure_reason);
    throw std::runtime_error("duckdb-native scan rejected query: " + plan.viability_failure_reason);
  }
  auto const iteration_after = _block_manager->GetCheckpointIteration();
  if (iteration_after != iteration_before) {
    try {
      if (auto sirius_context =
            bind.context->registered_state->Get<duckdb::SiriusContext>("sirius_state")) {
        sirius_context->record_checkpoint_revalidation_failure();
      }
    } catch (...) {
    }
    throw transparent::classified_execution_error(
      transparent::late_failure_cause::checkpoint_revalidation,
      "duckdb-native checkpoint iteration changed during metadata preparation");
  }
  if (!bind.injections.synthetic_native_segment.empty()) {
    using C                   = duckdb::CompressionType;
    auto const& injected      = bind.injections.synthetic_native_segment;
    plan.synthetic_data_codec = injected == "dictionary"  ? C::COMPRESSION_DICTIONARY
                                : injected == "fsst"      ? C::COMPRESSION_FSST
                                : injected == "dict_fsst" ? C::COMPRESSION_DICT_FSST
                                                          : static_cast<C>(63);
  }
  _plan                 = std::move(plan);
  _checkpoint_iteration = iteration_before;
  // Slice [0, n_row_groups) into parse ranges; each becomes one thunk (Phase 2).
  // Always at least one range: a zero-row-group table must still push one (empty)
  // scan_info so the coalescer seeds its template and emits the empty split —
  // zero splits would mean zero tasks and the query never completes.
  _num_ranges.store(
    std::max<std::size_t>(1, utils::ceil_div(_plan.n_row_groups, _chunk_row_groups)),
    std::memory_order_relaxed);
}

void duckdb_native_gpu_ingestible::ensure_metadata_prepared()
{
  auto sirius_context =
    _info->context->registered_state
      ? _info->context->registered_state->Get<duckdb::SiriusContext>("sirius_state")
      : nullptr;
  // This database-wide check relies on the single-query concurrency limit.
  // Before allowing concurrent queries, also check that the current query owns the key.
  if (!sirius_context ||
      !sirius_context->get_scan_manager().holds_checkpoint_key(attached_database())) {
    throw std::logic_error("native metadata preparation requires a held shared checkpoint key");
  }
  if (_walk_ready.load(std::memory_order_acquire)) { return; }
  // call_once re-arms after an exception, so a failed walk is retried rather than latched.
  std::call_once(_walk_once, [this] {
    run_metadata_walk();
    duckdb::Value injected_failure;
    if (_info->context->TryGetCurrentSetting("sirius_test_inject_native_decode_failure",
                                             injected_failure) &&
        !injected_failure.IsNull()) {
      auto const target      = injected_failure.ToString();
      _inject_decode_failure = target == "*" || (!target.empty() && target == _info->table_name);
    }
    _walk_ready.store(true, std::memory_order_release);
  });
}

void duckdb_native_gpu_ingestible::bind_disk_visibility(
  batch_coalescer& target,
  std::uint64_t query,
  std::size_t op,
  std::function<void()> const& check_running,
  range_delivery delivery) const
{
  auto& coalescer = dynamic_cast<duckdb_native_batch_coalescer&>(target);
  auto& context   = *_info->context;
  auto& database  = attached_database();
  if (metadata_walk_pending()) throw std::logic_error("native visibility before metadata");
  auto const n = _plan.n_row_groups;
  if (!_plan.viable || _plan.storage != _info->storage ||
      _plan.context != &context || n != _plan.row_count.size() ||
      n != _plan.row_group_start.size() || n != _plan.row_group_pruned_by_stats.size())
    throw std::logic_error("missing native visibility layout");

  auto runtime = context.registered_state
                   ? context.registered_state->Get<duckdb::SiriusContext>("sirius_state")
                   : nullptr;
  auto check_window = [&] {
    check_running();
    if (!runtime) throw std::logic_error("missing native visibility runtime");
    auto active = runtime->active_query_for(context);
    if (!active || sirius::value_of(*active) != query ||
        !runtime->get_scan_manager().holds_checkpoint_key(*active, database))
      throw std::logic_error("native visibility requires this query's checkpoint key");
    if (_block_manager->GetCheckpointIteration() != _checkpoint_iteration) {
      runtime->record_checkpoint_revalidation_failure();
      throw transparent::classified_execution_error(
        transparent::late_failure_cause::checkpoint_revalidation,
        "native checkpoint changed during visibility capture");
    }
  };
  check_window();
  auto const view = duckdb::DuckTransaction::Get(context, database).GetSnapshotView();
  duckdb::TransactionData snapshot(view.transaction_id, view.visibility_bound);
  auto collection = _plan.storage->GetRowGroupCollection();
  auto tree       = collection->GetRowGroups();
  if (_info->table_identity.row_groups.lock().get() != collection.get())
    throw std::runtime_error("native visibility table storage changed since binding");
  if (collection->GetRowGroupCount() != n)
    throw std::runtime_error("native visibility row-group count changed");

  disk_scan_visibility state{
    query, op, _info->contract_id, _checkpoint_iteration, _block_manager, {}};
  // Bound the distance between cancellation checks on the cheap path, including
  // pruned groups. Mask construction and output allocation have separate checks.
  constexpr std::size_t check_interval = 64;
  state.groups.reserve(n);
  std::vector<duckdb::shared_ptr<duckdb::RowGroup>> refs(n);
  detail::native_mask_capacity capacity{*_info, coalescer.target_batch_bytes()};
  // Copy only on capture. The saved reference keeps the object alive through revalidation.
  auto visit = [&](std::size_t i, bool recheck) -> char const* {
    auto lock = tree->Lock();
    auto node = tree->GetSegmentByIndex(lock, static_cast<std::int64_t>(i));
    if (!node || !node->HasNode() || node->GetIndex() != i ||
        node->GetRowStart() != _plan.row_group_start[i] || node->GetCount() != _plan.row_count[i])
      return "native visibility live row group does not match plan";
    auto const& live = node->ReferenceNode();
    if (recheck) {
      if (live.get() != refs[i].get()) return "native visibility row group replaced";
    } else {
      refs[i] = live;
    }
    return nullptr;
  };
  for (std::size_t i = 0; i < n; ++i) {
    if (i % check_interval == 0) check_running();
    auto& g = state.groups.emplace_back(disk_scan_visibility::group{
      _plan.row_group_start[i], _plan.row_count[i], _plan.row_group_pruned_by_stats[i]});
    if (g.pruned) continue;
    if (auto error = visit(i, false)) throw std::runtime_error(error);
    if (!g.rows) continue;
    g.mask = capture_native_group_mask(context, refs[i], snapshot, g.start, g.rows, check_running);
    ++state.pending;
    std::optional<std::size_t> range;
    if (g.mask->has_mask()) {
      ++state.masked_remaining;
      if (delivery == range_delivery::contiguous) range = i / _chunk_row_groups;
    }
    capacity.add(g.rows, g.mask->has_mask(), range);
  }
  check_running();
  state.output = allocate_native_words(context, capacity.words());
  if (state.output.words) check_running();

  if (collection.get() != _plan.storage->GetRowGroupCollection().get() ||
      tree.get() != collection->GetRowGroups().get() || collection->GetRowGroupCount() != n)
    throw std::runtime_error("native visibility collection changed");
  for (std::size_t i = 0; i < n; ++i) {
    if (i % check_interval == 0) check_running();
    if (!refs[i]) continue;
    if (auto error = visit(i, true)) throw std::runtime_error(error);
  }
  check_running();
  auto const now = duckdb::DuckTransaction::Get(context, database).GetSnapshotView();
  if (now.transaction_id != view.transaction_id || !(now.visibility_bound == view.visibility_bound))
    throw std::runtime_error("native visibility snapshot changed");
  check_window();
  coalescer.bind(std::move(state));
}

void duckdb_native_gpu_ingestible::check_disk_binding(batch_coalescer const& target,
                                                      std::uint64_t query,
                                                      std::size_t op) const
{
  auto const* coalescer = dynamic_cast<duckdb_native_batch_coalescer const*>(&target);
  if (!coalescer || !coalescer->bound_to(query, op, _info->contract_id,
                                         checkpoint_iteration(), _block_manager))
    throw std::logic_error("native disk provider lost its query visibility binding");
}

std::uint64_t duckdb_native_gpu_ingestible::checkpoint_iteration() const
{
  if (metadata_walk_pending()) {
    throw std::logic_error("checkpoint iteration requested before native metadata preparation");
  }
  return _checkpoint_iteration;
}

duckdb_native_gpu_ingestible::~duckdb_native_gpu_ingestible() = default;

//===----------------------------------------------------------------------===//
// split-provider interface
//===----------------------------------------------------------------------===//
bool duckdb_native_gpu_ingestible::has_processed_all_metadata() const
{
  return _next_range_idx.load(std::memory_order_relaxed) >=
         _num_ranges.load(std::memory_order_relaxed);
}

duckdb_native_gpu_ingestible::metadata_scan_task_t
duckdb_native_gpu_ingestible::next_split_provider(io::ioctx_resolver resolve)
{
  // Backstop: the scan manager already ran the walk on the query thread, so this is a no-op.
  if (metadata_walk_pending()) {
    SIRIUS_LOG_WARN(
      "[duckdb_native_gpu_ingestible] deferred metadata walk still pending at "
      "next_split_provider for '{}'; running it now (off the query thread)",
      _info->table_name);
    ensure_metadata_prepared();
  }

  auto const idx = _next_range_idx.fetch_add(1, std::memory_order_relaxed);
  if (idx >= _num_ranges.load(std::memory_order_relaxed)) {
    return nullptr;  // lost the race for the final range
  }

  auto const rg_begin = idx * _chunk_row_groups;
  auto const rg_end   = std::min(rg_begin + _chunk_row_groups, _plan.n_row_groups);

  // All ranges read the one `.duckdb` file; the resolver returns a valid ioctx or
  // throws if no backend supports the path.
  // Runs on a scan-manager dispatcher thread:
  return [this, rg_begin, rg_end, resolve = std::move(resolve)](
           scan_manager::preparation_stop_token stop) -> std::unique_ptr<scan_info> {
    if (stop.stop_requested())
      throw std::system_error(std::make_error_code(std::errc::operation_canceled));
    auto io_ctx = resolve(_info->db_path);
    if (stop.stop_requested())
      throw std::system_error(std::make_error_code(std::errc::operation_canceled));
    duckdb_native_row_group_range range;
    try {
      range = walk_duckdb_native_row_group_range(_plan, rg_begin, rg_end);
    } catch (unsupported_physical_input const& error) {
      if (_info->profiles->counters) _info->profiles->counters->record(error.reason);
      throw unsupported_physical_input(_info->contract_id,
                                       _info->db_path +
                                         "|checkpoint=" + std::to_string(_checkpoint_iteration) +
                                         "|" + error.input_identity,
                                       error.reason,
                                       error.what());
    }
    if (!range.viable) {
      if (_info->profiles->counters) _info->profiles->counters->record(range.failure_reason);
      throw unsupported_physical_input(_info->contract_id,
                                       _info->db_path + "|range=" + std::to_string(rg_begin),
                                       range.failure_reason,
                                       "duckdb-native scan rejected query (range [" +
                                         std::to_string(rg_begin) + ", " + std::to_string(rg_end) +
                                         ")): " + range.viability_failure_reason);
    }
    if (stop.stop_requested())
      throw std::system_error(std::make_error_code(std::errc::operation_canceled));
    auto split =
      std::make_unique<duckdb_native_scan_info>(std::move(range.row_groups),
                                                sirius::io::open_datasource(io_ctx, _info->db_path),
                                                _block_manager);
    std::vector<split_materializer_certificate> certificates;
    std::vector<split_dependencies> dependencies;
    certificates.reserve(split->row_groups.size());
    dependencies.reserve(split->row_groups.size());
    for (auto const& row_group : split->row_groups) {
      if (_info->profiles->counters) _info->profiles->counters->record(verdict_reason::none);
      certificates.push_back(
        {_info->contract_id,
         static_cast<uint64_t>(row_group.row_group_index),
         _info->db_path + "|checkpoint=" + std::to_string(_checkpoint_iteration) +
           "|row_group=" + std::to_string(row_group.row_group_index),
         _info->profiles->add(native_row_group_profile(
           row_group,
           _info->projected_types,
           static_cast<uint64_t>(
             _info->storage->GetAttached().GetStorageManager().GetStorageVersion()))),
         check_bit(later_check::segments_per_range) | check_bit(later_check::matrix_per_range)});
      dependencies.push_back({nullptr, split->datasource, _checkpoint_iteration, _info->profiles});
    }
    split->set_contract_payload(
      _info->contract_id, std::move(certificates), std::move(dependencies));
    return split;
  };
}

//===----------------------------------------------------------------------===//
// materialize_table
//===----------------------------------------------------------------------===//
filtered_table duckdb_native_gpu_ingestible::materialize_metadata_to_table(
  scan_info const& info,
  ::cucascade::memory::memory_space const& mem_space,
  ::cuda::stream_ref stream,
  bool /*like_swar_fastpath*/,
  std::shared_ptr<const expression_query_caches> /*expression_caches*/,
  expression_query_policy /*policy*/,
  scan_execution_context /*execution*/)
{
  auto const& split = static_cast<duckdb_native_scan_info const&>(info);
  if (_inject_decode_failure) {
    throw std::runtime_error("injected native decode failure for '" + _info->table_name + "'");
  }
  auto const expected_iteration = std::find_if(
    split.dependencies().begin(), split.dependencies().end(), [](auto const& dependency) {
      return dependency.checkpoint_iteration.has_value();
    });
  if (expected_iteration != split.dependencies().end()) {
    auto const materialize_iteration = _block_manager->GetCheckpointIteration();
    if (materialize_iteration != *expected_iteration->checkpoint_iteration) {
      try {
        if (auto sirius_context =
              _info->context->registered_state->Get<duckdb::SiriusContext>("sirius_state")) {
          sirius_context->record_checkpoint_revalidation_failure();
        }
      } catch (...) {
      }
      throw transparent::classified_execution_error(
        transparent::late_failure_cause::checkpoint_revalidation,
        "duckdb-native checkpoint iteration changed before metadata materialization");
    }
  }
  if (!split.datasource && !split.host_backed_only) {
    throw std::runtime_error("[duckdb_native_gpu_ingestible] scan_info has no datasource");
  }
  auto& mem_space_mut = const_cast<::cucascade::memory::memory_space&>(mem_space);
  if (_info->profiles->counters)
    for (auto const& certificate : info.certificates())
      _info->profiles->counters->decoder_call(certificate.input_identity);
  auto table = decode_duckdb_native_split(
    split.row_groups, *_info, split.datasource.get(), mem_space_mut, stream);
  SIRIUS_LOG_DEBUG(
    "[duckdb_native_gpu_ingestible::materialize_table] decoded split: row_groups={} rows={} "
    "cols={}",
    split.row_groups.size(),
    table->num_rows(),
    table->num_columns());
  if (split.visibility &&
      split.visibility->physical_rows != static_cast<std::size_t>(table->num_rows()))
    throw std::runtime_error("native decoded rows differ from visibility coverage");
  // duckdb-native applies filter + projection inside post_filter_and_project,
  // never during materialization — always UNFILTERED here.
  return filtered_table{.table = owning_table_view{std::move(table)},
                        .state = filter_state::UNFILTERED};
}

//===----------------------------------------------------------------------===//
// batch_coalescer
//===----------------------------------------------------------------------===//
std::unique_ptr<batch_coalescer> duckdb_native_gpu_ingestible::create_batch_coalescer() const
{
  std::vector<bool> is_varchar;
  is_varchar.reserve(_info->projected_types.size());
  for (auto const& t : _info->projected_types) {
    is_varchar.push_back(t.is_varchar());
  }
  return std::make_unique<duckdb_native_batch_coalescer>(_info->approximate_batch_size,
                                                         std::move(is_varchar));
}

//===----------------------------------------------------------------------===//
// post_filter_and_project — filter eval + projection to output arity
//===----------------------------------------------------------------------===//

namespace {

/// Positions of `width` minus `elided`, ascending. Empty when nothing would be
/// left: a zero-column table carries no row count, and the rowid needs one.
std::vector<std::size_t> kept_positions(std::size_t width, std::span<std::size_t const> elided)
{
  if (elided.empty() || elided.size() >= width) { return {}; }
  std::vector<std::size_t> kept;
  kept.reserve(width - elided.size());
  for (std::size_t pos = 0; pos < width; ++pos) {
    if (std::find(elided.begin(), elided.end(), pos) == elided.end()) { kept.push_back(pos); }
  }
  return kept;
}

}  // namespace

std::unique_ptr<cudf::table> duckdb_native_gpu_ingestible::post_filter_and_project(
  filtered_table&& input,
  ::cucascade::memory::memory_space const& mem_space,
  ::cuda::stream_ref stream,
  bool like_swar_fastpath,
  std::shared_ptr<const expression_query_caches> expression_caches,
  std::unique_ptr<cudf::column>* /*survivors*/,
  std::span<std::size_t const> elided,
  expression_query_policy policy)
{
  auto const output_arity        = _column_layout.output_data_positions.size();
  auto const decoded_cols        = _column_layout.data_roles.size();
  auto const projection_required = (output_arity > 0) && (decoded_cols > output_arity);

  ::cuda::mr::device_resource_ref mr_ref(mem_space.get_default_allocator());

  //===----------Filter Evaluation----------===//
  // A ROW_FILTERED state means the decode already applied the whole conjunction
  // and compacted to the survivors, so only the projection below is left.
  owning_table_view final_table;
  if (_filter_expression && input.state != filter_state::ROW_FILTERED) {
    auto sirius_filter_ast = sirius::ast::from_duckdb(*_filter_expression);
    sirius::expression_evaluator exec(sirius::filter_set_predicate{sirius_filter_ast.get()},
                                      mr_ref,
                                      stream,
                                      policy,
                                      sirius::expression_evaluator::default_min_ast_size,
                                      like_swar_fastpath,
                                      std::move(expression_caches));
    if (projection_required) {
      // Fold the projection into the filter gather so pure-filter columns are never materialized.
      std::vector<cudf::size_type> output_indices(output_arity);
      std::iota(output_indices.begin(), output_indices.end(), cudf::size_type{0});
      final_table = owning_table_view{exec.select(input.table.view(), output_indices)};
    } else {
      // Nothing to project away, or output_arity == 0 (count(*)) — keep all columns.
      final_table = owning_table_view{exec.select(input.table.view())};
    }
    // The select only enqueued its reads; record before input.table's read-lock owner is dropped.
    input.table.record_reader_event(stream);
  } else {
    final_table = std::move(input.table);
  }

  //===----------Projection----------===//
  // No filter was applied, but pure-filter columns may still have been decoded (e.g. a pinned
  // column-superset scan): drop the trailing columns. This is a no-op after the folded filter
  // gather above, which already produced exactly output_arity columns.
  if (projection_required &&
      static_cast<std::size_t>(final_table.view().num_columns()) > output_arity) {
    std::vector<size_t> selected_cols(output_arity);
    std::iota(selected_cols.begin(), selected_cols.end(), 0);
    final_table.select_columns(selected_cols);
  }

  if (auto const kept =
        kept_positions(static_cast<std::size_t>(final_table.view().num_columns()), elided);
      !kept.empty()) {
    final_table.select_columns(kept);
  }
  return final_table.release(stream, mr_ref);
}

//===----------------------------------------------------------------------===//
// materialized_column_order
//===----------------------------------------------------------------------===//
std::vector<std::size_t> duckdb_native_gpu_ingestible::materialized_column_order() const
{
  return _column_layout.materialized_primary_indices;
}

std::shared_ptr<duckdb_native_gpu_ingestible> make_ingestible(
  std::unique_ptr<duckdb_native_ingestible_table_info> info)
{
  return std::make_shared<duckdb_native_gpu_ingestible>(std::move(info));
}

}  // namespace sirius::op::scan
