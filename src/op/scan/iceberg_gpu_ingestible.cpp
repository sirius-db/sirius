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

#include "io/path_utils.hpp"
#include "memory/runtime_stream_pool.hpp"
#include "memory/sirius_memory_reservation_manager.hpp"
#include "memory/size_arithmetic.hpp"
#include "op/scan/iceberg_dv_preparation.hpp"
#include "op/scan/positional_visibility.hpp"
#include "op/scan/puffin_reader.hpp"
#include "op/scan/shared_materializer.hpp"
#include "sirius/exception.hpp"
#include "sirius_context.hpp"
#include "transparent/read_view_registry.hpp"

#include <rmm/cuda_device.hpp>

#include <cucascade/cudf/datasource.hpp>
#include <cucascade/io/io_errors.hpp>
#include <cucascade/io/uri_parser.hpp>
#include <cucascade/memory/memory_space.hpp>
#include <duckdb/common/exception.hpp>
#include <log/logging.hpp>
#include <op/scan/iceberg_gpu_ingestible.hpp>
#include <op/scan/parquet_batch_layout.hpp>
#include <transparent/read_view_registry.hpp>
#include <transparent/replay_admission.hpp>

#include <chrono>
#include <cstdint>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <tuple>
#include <unordered_map>
#include <utility>
#include <vector>

namespace sirius::op::scan {

void iceberg_ingestible_table_info::load_equality_deletes(duckdb::ClientContext& context,
                                                          duckdb::SiriusContext& runtime,
                                                          iceberg_delete_discovery const& discovery,
                                                          std::span<int const> gpu_ids)
{
  auto& scan_manager = runtime.get_scan_manager();
  if (gpu_ids.empty()) {
    throw duckdb::NotImplementedException(
      "iceberg_scan with equality deletes builds its delete tables on a GPU, but none is "
      "configured");
  }
  // A remote delete file opens with the configuration this statement planned for it. A context
  // built for a configuration its path has since left belongs to this load, so keep one each.
  // The load may be the last reader of the others, and an execution need not follow it: once
  // they are let go, on a return or an error, the idle contexts beyond the bound are dropped.
  struct planned_contexts {
    sirius::scan_manager::sirius_scan_manager& manager;
    std::unordered_map<std::uint64_t, std::shared_ptr<cucascade::io::ioctx>> by_config;
    ~planned_contexts()
    {
      by_config.clear();
      manager.idle_rest_sweeper()->sweep();
    }
  } planned_ioctxs{scan_manager, {}};
  auto const remote_ioctx = [&](std::string const& path) -> std::shared_ptr<cucascade::io::ioctx> {
    auto const planned = s3_configs.find(path);
    if (planned == s3_configs.end()) { return nullptr; }
    auto& io_ctx = planned_ioctxs.by_config[planned->second.id];
    if (!io_ctx) { io_ctx = scan_manager.io_ctx_for(path, &planned->second); }
    return io_ctx;
  };
  std::vector<sirius::memory::runtime_stream_pool::lease> streams;
  std::vector<equality_build_resources> resources;
  streams.reserve(gpu_ids.size());
  resources.reserve(gpu_ids.size());
  // One space per device: a batch looks its tables up by device, so a device configured with
  // several spaces would hold copies that are never probed.
  for (auto const device_id : gpu_ids) {
    auto const* space =
      runtime.get_memory_manager().get_memory_space(cucascade::memory::Tier::GPU, device_id);
    rmm::cuda_device_id const device{device_id};
    rmm::cuda_set_device_raii device_guard{device};
    streams.push_back(sirius::memory::runtime_stream_pool::acquire(*space));
    resources.push_back(
      {device, streams.back().get(), space->get_default_allocator(), remote_ioctx, space});
  }
  delete_data = load_delete_payload(
    context, table_path, scan_manager.shared_io_ctx(), discovery, std::move(resources));
}

std::shared_ptr<iceberg_gpu_ingestible> make_ingestible(
  std::unique_ptr<iceberg_ingestible_table_info> info)
{
  return std::make_shared<iceberg_gpu_ingestible>(std::move(info));
}

iceberg_gpu_ingestible::iceberg_gpu_ingestible(std::unique_ptr<iceberg_ingestible_table_info> info)
  : _core(std::move(info), parquet_source_kind::ICEBERG)
{
  auto const& bind = static_cast<iceberg_ingestible_table_info const&>(table_info());
  _table_path      = bind.table_path;
  _deferred        = bind.deferred;
  if (_deferred) {
    if (bind.delete_sets || bind.delete_data || bind.pending_equality_deletes)
      throw sirius::internal_exception(
        "[iceberg_gpu_ingestible] deferred and eager delete inputs were supplied");
    if (!bind.partition_indices.empty())
      throw duckdb::NotImplementedException(
        "iceberg table '{}' combines hive partition columns with positional deletes, which the "
        "GPU scan path cannot order correctly",
        _table_path);
    return;
  }
  if (!bind.pending_equality_deletes) initialize_delete_sets(bind);
}

void iceberg_gpu_ingestible::set_admitted_gpus(duckdb::ClientContext& context,
                                               duckdb::SiriusContext& runtime,
                                               std::span<int const> gpu_ids)
{
  auto& bind = static_cast<iceberg_ingestible_table_info&>(_core.table_info());
  if (!bind.pending_equality_deletes) {
    if (_equality_data) _equality_data->release_equality_replicas_outside(gpu_ids);
    return;
  }
  duckdb::SiriusContext::InternalQueryGuard guard(context);
  auto const started = std::chrono::steady_clock::now();
  bind.load_equality_deletes(context, runtime, *bind.pending_equality_deletes, gpu_ids);
  initialize_delete_sets(bind);
  bind.pending_equality_deletes.reset();
  auto const elapsed = std::chrono::duration_cast<std::chrono::microseconds>(
                         std::chrono::steady_clock::now() - started)
                         .count();
  bind.read_views->record_delete_preparation(bind.contract_id, elapsed);
  runtime.record_delete_preparation(elapsed);
}

void iceberg_gpu_ingestible::initialize_delete_sets(iceberg_ingestible_table_info const& bind)
{
  if (bind.delete_sets && bind.delete_data) {
    throw sirius::internal_exception(
      "[iceberg_gpu_ingestible] both legacy and per-file delete inputs were supplied");
  }
  auto const* legacy = bind.delete_sets ? nullptr : bind.delete_data.get();
  if (!bind.delete_sets && !legacy) {
    throw sirius::internal_exception(
      "[iceberg_gpu_ingestible] no delete data for '" + _table_path +
      "'; the planner must resolve it (or decline the scan) before building the ingestible");
  }

  iceberg_delete_sets sets;
  if (bind.delete_sets) {
    sets = *bind.delete_sets;
    for (auto const& [path, set] : sets) {
      if (!set || set->data_file != path) {
        throw sirius::internal_exception(
          "[iceberg_gpu_ingestible] incomplete or misbound delete set for '" + path + "'");
      }
    }
  } else {
    for (auto const& [path, positions] : legacy->positional_deletes) {
      auto owner = std::shared_ptr<std::vector<int64_t> const>(bind.delete_data, &positions);
      sets.emplace(path, std::make_shared<iceberg_delete_set const>(path, std::move(owner)));
    }
  }

  bool const has_deletes  = legacy ? !legacy->positional_deletes.empty()
                                   : std::any_of(sets.begin(), sets.end(), [](auto const& entry) {
                                      return !entry.second->positions.empty();
                                    });
  bool const has_equality = legacy && !legacy->equality_groups_by_data_file.empty();
  // Groups nobody maps a data file to would be loaded and never applied.
  if (legacy && !has_equality && !legacy->equality_replicas.empty()) {
    throw sirius::internal_exception(
      "[iceberg_gpu_ingestible] '" + _table_path +
      "': equality-delete groups were loaded without the data files they apply to");
  }
  // On the hive-partition path the reader's predicate is applied before this class sees the
  // table, breaking the row-position mapping. Unreachable for iceberg; guarded anyway.
  if (!bind.partition_indices.empty() && has_deletes) {
    throw duckdb::NotImplementedException(
      "iceberg table '{}' combines hive partition columns with positional deletes, which the "
      "GPU scan path cannot order correctly",
      _table_path);
  }
  // The same path also projects the batch to its output there, dropping the equality keys.
  if (!bind.partition_indices.empty() && has_equality) {
    throw duckdb::NotImplementedException(
      "iceberg table '%s' combines hive partition columns with equality deletes, whose key "
      "columns the GPU scan path would project away before matching",
      _table_path);
  }

  if (has_deletes || has_equality || !legacy)
    build_delete_key_map(bind.resolved_file_paths, legacy, sets);
  if (legacy && has_deletes) {
    SIRIUS_LOG_DEBUG("[iceberg_gpu_ingestible] '{}': positional deletes for {} data file(s)",
                     _table_path,
                     legacy->positional_deletes.size());
  }
  if (has_equality) {
    _equality_data = bind.delete_data;
    // The lowering appended every key to the scan. A key the plan does not read would make its
    // group match nothing, so that is refused.
    auto const& plan = _core.plan();
    // Every replica holds the same groups; the first one names their keys.
    std::span<EqualityDeleteGroup const> groups;
    if (!legacy->equality_replicas.empty()) groups = legacy->equality_replicas.front().groups;
    for (auto const& group : groups) {
      std::vector<cudf::size_type> positions;
      for (auto const primary : group.key_primary_indices) {
        auto const column =
          std::find_if(plan.data_columns.begin(), plan.data_columns.end(), [&](auto const& data) {
            return data.primary_idx == primary;
          });
        if (column == plan.data_columns.end()) {
          throw duckdb::NotImplementedException(
            "iceberg table '%s': equality-delete key column %s is not read by this scan, so "
            "its deletes cannot be matched",
            _table_path,
            primary < bind.names.size() ? bind.names[primary] : std::to_string(primary));
        }
        positions.push_back(static_cast<cudf::size_type>(column - plan.data_columns.begin()));
      }
      _equality_key_positions.push_back(std::move(positions));
    }
    SIRIUS_LOG_DEBUG(
      "[iceberg_gpu_ingestible] '{}': {} equality-delete group(s)", _table_path, groups.size());
  }

  iceberg_delete_sets resolved;
  for (auto const& path : bind.resolved_file_paths) {
    auto const& key = delete_key_for(path);
    auto it         = sets.find(key);
    if (it == sets.end() && !legacy) {
      throw sirius::internal_exception("[iceberg_gpu_ingestible] no complete delete set for '" +
                                       path + "'");
    }
    if (!has_equality) {
      resolved.emplace(
        path, it == sets.end() ? std::make_shared<iceberg_delete_set const>(key) : it->second);
      continue;
    }
    // A scanned file the equality plan never saw has no known applicability. Treating that as
    // "no equality deletes apply" would return rows the table removed.
    auto const groups = legacy->equality_groups_by_data_file.find(key);
    if (groups == legacy->equality_groups_by_data_file.end()) {
      throw duckdb::NotImplementedException(
        "iceberg table '%s': scanned data file '%s' is absent from the equality-delete plan, so "
        "which equality deletes apply to it is unknown",
        _table_path,
        path);
    }
    std::shared_ptr<iceberg_delete_set> set;
    if (auto positions = legacy->positional_deletes.find(key);
        positions != legacy->positional_deletes.end()) {
      set = std::make_shared<iceberg_delete_set>(
        key, std::shared_ptr<std::vector<int64_t> const>(bind.delete_data, &positions->second));
    } else {
      set = std::make_shared<iceberg_delete_set>(key);
    }
    if (!groups->second->empty()) set->equality_groups = groups->second;
    resolved.emplace(path, std::move(set));
  }
  _delete_sets = std::make_shared<iceberg_delete_sets const>(std::move(resolved));
}

namespace {
std::shared_ptr<iceberg_delete_set const> read_prepared_delete_set(
  iceberg_dv_attempt::file_job const& job,
  io::ioctx_resolver const& resolve,
  std::shared_ptr<physical_check_counters> const& counters,
  std::stop_token stop = {})
{
  if (stop.stop_requested())
    throw std::system_error(std::make_error_code(std::errc::operation_canceled));
  auto const& descriptor = job.descriptor();
  auto const* dv         = descriptor.dv;
  if (!dv)
    return std::make_shared<iceberg_delete_set const>(
      descriptor.path, scan_manager::charged_blocks{}, 0, 0, job.path_owner());

  std::shared_ptr<iceberg_delete_set const> set;
  auto allocator = job.allocator();
  struct phase_guard {
    std::shared_ptr<physical_check_counters> counters;
    std::string path;
    bool active{false};
    ~phase_guard()
    {
      if (active && counters && counters->track_units && counters->iceberg_dv_phase_for_testing)
        counters->iceberg_dv_phase_for_testing(path, false);
    }
  } phase_done{counters, dv->file_path};
  if (counters) {
    ++counters->iceberg_delete_payload_loads;
    if (counters->track_units && counters->iceberg_dv_phase_for_testing)
      counters->iceberg_dv_phase_for_testing(dv->file_path, true);
    phase_done.active =
      counters->track_units && static_cast<bool>(counters->iceberg_dv_phase_for_testing);
  }
  try {
    std::unique_ptr<puffin_byte_source> source;
    try {
      auto io_ctx = resolve(dv->file_path);
      if (!io_ctx)
        throw std::runtime_error("[iceberg_gpu_ingestible] no ioctx for Puffin file: " +
                                 dv->file_path);
      auto datasource =
        sirius::io::open_datasource(io_ctx, dv->file_path, cucascade::io::open_hint::generic);
      if (!datasource)
        throw std::runtime_error("[iceberg_gpu_ingestible] no datasource for Puffin file: " +
                                 dv->file_path);
      source = make_puffin_byte_source(std::move(datasource));
      if (stop.stop_requested())
        throw std::system_error(std::make_error_code(std::errc::operation_canceled));
    } catch (sirius::transparent::classified_execution_error const&) {
      throw;
    } catch (duckdb::InterruptException const&) {
      throw;
    } catch (rmm::out_of_memory const&) {
      throw;
    } catch (std::bad_alloc const&) {
      throw;
    } catch (cucascade::io::descriptor_mismatch_error const& error) {
      if (counters) ++counters->descriptor_mismatches;
      throw sirius::transparent::classified_execution_error(
        sirius::transparent::late_failure_cause::reader_io, error.what());
    } catch (std::system_error const& error) {
      if (error.code() == std::errc::operation_canceled) throw;
      throw sirius::transparent::classified_execution_error(
        sirius::transparent::late_failure_cause::reader_io,
        "[puffin] Cannot open file: " + dv->file_path);
    } catch (std::exception const&) {
      throw sirius::transparent::classified_execution_error(
        sirius::transparent::late_failure_cause::reader_io,
        "[puffin] Cannot open file: " + dv->file_path);
    }
    set = read_deletion_vector_charged(DeletionVectorRefView{dv->file_path,
                                                             dv->content_offset,
                                                             dv->content_size_in_bytes,
                                                             dv->referenced_data_file,
                                                             dv->file_size_in_bytes,
                                                             dv->record_count},
                                       allocator,
                                       descriptor.path,
                                       job.path_owner(),
                                       job.key().contract,
                                       *source);
  } catch (unsupported_physical_input const& error) {
    if (counters) {
      counters->record(error.reason);
      if (error.reason == verdict_reason::iceberg_delete_corrupt)
        counters->iceberg_delete_corrupt_inputs.fetch_add(1, std::memory_order_relaxed);
    }
    throw;
  } catch (cucascade::io::descriptor_mismatch_error const& error) {
    if (counters) ++counters->descriptor_mismatches;
    throw sirius::transparent::classified_execution_error(
      sirius::transparent::late_failure_cause::reader_io,
      std::string("[puffin] descriptor mismatch: ") + error.what());
  } catch (cucascade::io::object_changed_error const& error) {
    if (counters) ++counters->iceberg_delete_identity_failures;
    throw sirius::transparent::classified_execution_error(
      sirius::transparent::late_failure_cause::reader_io, error.what());
  } catch (sirius::transparent::classified_execution_error const& error) {
    if (counters && error.cause == sirius::transparent::late_failure_cause::reader_io)
      counters->iceberg_delete_reader_io_failures.fetch_add(1, std::memory_order_relaxed);
    throw;
  } catch (std::bad_alloc const&) {
    throw scan_manager::preparation_resource_error(
      "DV preparation control allocation failed", false, std::current_exception());
  }
  return set;
}

void attach_delete_set(parquet_file_scan_info& file,
                       std::shared_ptr<iceberg_delete_set const> set,
                       scan_plan const& plan)
{
  auto deps =
    std::vector<split_dependencies>(file.dependencies().begin(), file.dependencies().end());
  if (deps.size() != 1)
    throw sirius::internal_exception(
      "[iceberg_gpu_ingestible] parquet file requires one delete-set dependency");
  auto const has_deletes  = !set->positions.empty();
  deps.front().visibility = set;
  // A batch gets one answer, so files with different equality-delete groups must not share one.
  file.visibility_class = set->equality_groups;
  if (set->equality_groups) {
    // Probing holds the join indices and the compaction's gather map (4 B/row each), a BOOL8
    // mask and the compacted copy beside the batch. Groups probe one after another into the
    // same mask and the batch is compacted once, and virtual scans already budget a filter copy.
    for (auto& group : file.row_groups) {
      auto const copy =
        plan.has_user_virtual_columns() ? std::size_t{0} : group.decode_working_bytes;
      group.decode_working_bytes = memory::saturating_add(
        group.decode_working_bytes,
        memory::saturating_add(copy, memory::saturating_mul(group.num_rows, std::size_t{9})));
    }
  }
  std::vector<std::size_t> selected_deletes;
  if (has_deletes && file.position_filter_eligible) {
    int64_t first  = 0;
    std::size_t rg = 0;
    for (auto const& group : file.row_groups) {
      while (rg < static_cast<std::size_t>(group.index))
        first += file.file_metadata->row_groups[rg++].num_rows;
      auto const lo = std::lower_bound(set->positions.begin(), set->positions.end(), first);
      auto const hi = std::lower_bound(lo, set->positions.end(), first + group.num_rows);
      selected_deletes.push_back(static_cast<std::size_t>(hi - lo));
    }
  }
  file.requires_row_positions =
    std::any_of(selected_deletes.begin(), selected_deletes.end(), [](auto count) { return count; });
  if (file.requires_row_positions) {
    file.disable_filter_pushdown = false;
    bool virtual_row = false, virtual_source = false;
    for (auto const& column : plan.virtual_columns) {
      virtual_row |= column.kind == scan_plan::parquet_virtual_column_kind::FILE_ROW_NUMBER;
      virtual_source |= column.kind != scan_plan::parquet_virtual_column_kind::FILE_ROW_NUMBER;
    }
    // Reader indices before/after filtering: 2 * (8 B row + 4 B source).
    // Add 8 B/row selection scratch, a 1 B/row mask and payload coexistence.
    // Charge source indices conservatively: a later coalesced split may need them.
    for (std::size_t i = 0; i < file.row_groups.size(); ++i) {
      auto& group                  = file.row_groups[i];
      group.requires_row_positions = selected_deletes[i] != 0;
      // Virtual scans already reserve payload coexistence, their requested
      // reader indices and selection scratch. Add only the missing indices.
      auto const index_bytes    = std::size_t{16} * !virtual_row + std::size_t{8} * !virtual_source;
      auto const position_bytes = memory::saturating_add(
        group.decode_working_bytes,
        memory::saturating_add(memory::saturating_mul(group.num_rows, index_bytes),
                               memory::saturating_mul(selected_deletes[i], sizeof(int64_t))));
      group.unfiltered_working_bytes = group.decode_working_bytes;
      group.decode_working_bytes     = position_bytes;
    }
  } else if (!file.position_filter_eligible) {
    file.disable_filter_pushdown |= has_deletes;
  }
  // Eligible virtual scans keep the reader decision when footer pruning removed
  // every delete-bearing group. The adapter rechecks the selected split ranges.
  file.set_contract_payload(file.contract_id(),
                            std::vector<split_materializer_certificate>(file.certificates().begin(),
                                                                        file.certificates().end()),
                            std::move(deps));
}
}  // namespace

bool iceberg_ingestible_table_info::allows_cached_rows() const
{
  // Cached Parquet batches carry physical column positions only.  They do not
  // carry the Iceberg field-id/default contract, so serving a mapped scan from
  // a warm pin could return the value of an old drop/re-add field.  Until the
  // cache certificate includes the immutable mapping semantics, force these
  // scans through the per-file mapper.
  // A physical Iceberg schema means the binding carries field-ID/default
  // semantics, even when the current profile could not produce a mapper (for
  // example because an unprojected sibling has an unsupported type).  A raw
  // Parquet pin has only physical positions, so require a future semantic
  // certificate before allowing either form to use it.
  if (physical_schema || field_mapping_requirements) return false;
  if (pending_equality_deletes || deferred || (delete_data && !delete_data->empty())) return false;
  if (delete_sets)
    for (auto const& entry : *delete_sets)
      if (!entry.second || !entry.second->positions.empty()) return false;
  return true;
}

gpu_ingestible::metadata_scan_task_t iceberg_gpu_ingestible::next_split_provider(
  io::ioctx_resolver resolve)
{
  if (_deferred) throw std::logic_error("deferred DV work requires an owning claim");
  if (!_delete_sets) throw std::logic_error("Iceberg delete sets must be prepared before scanning");
  auto work = _core.next_split_provider(std::move(resolve));
  if (!work) return {};
  return [work = std::move(work), sets = _delete_sets, plan = &_core.plan()](
           scan_manager::preparation_stop_token stop) {
    if (stop.stop_requested())
      throw std::system_error(std::make_error_code(std::errc::operation_canceled));
    auto metadata = work(stop);
    auto& file    = dynamic_cast<parquet_file_scan_info&>(*metadata);
    attach_delete_set(file, sets->at(file.file_path), *plan);
    return metadata;
  };
}

gpu_ingestible::metadata_claim iceberg_gpu_ingestible::try_claim_split(io::ioctx_resolver resolve)
{
  if (!_deferred) return gpu_ingestible::try_claim_split(std::move(resolve));
  if (!_attempt) throw std::logic_error("DV preparation claimed without an active attempt");
  auto claim = _attempt->try_claim();
  if (std::holds_alternative<scan_manager::preparation_pending>(claim))
    return scan_manager::preparation_pending{};
  auto* ready = std::get_if<std::shared_ptr<iceberg_dv_attempt::file_job>>(&claim);
  if (!ready) return scan_manager::preparation_exhausted{};
  auto owned           = std::move(*ready);
  auto key             = owned->key();
  auto const& bind     = static_cast<iceberg_ingestible_table_info const&>(table_info());
  auto const& profiles = bind.profiles;
  auto required        = scan_manager::required_inputs(
    bind.read_views->entry(bind.contract_id).eligibility.later_checks, true);
  // Construct the resource-owning wrapper before advancing the Parquet cursor.
  struct operation {
    std::shared_ptr<iceberg_dv_attempt::file_job> owned;
    metadata_scan_task_t footer;
    io::ioctx_resolver resolve;
    std::shared_ptr<physical_check_counters> counters;
    scan_plan const* plan;
    std::unique_ptr<scan_info> run(scan_manager::preparation_stop_token stop)
    {
      auto metadata = footer(stop);
      auto& file    = dynamic_cast<parquet_file_scan_info&>(*metadata);
      auto set      = read_prepared_delete_set(*owned, resolve, counters, stop.token());
      owned->complete(set);
      attach_delete_set(file, std::move(set), *plan);
      return metadata;
    }
  };
  auto state = std::make_shared<operation>(
    operation{owned, {}, resolve, profiles ? profiles->counters : nullptr, &_core.plan()});
  metadata_scan_task_t work = [state](scan_manager::preparation_stop_token stop) {
    return state->run(stop);
  };
  state->footer = _core.next_split_provider(std::move(resolve));
  if (!state->footer) throw std::logic_error("Parquet and DV descriptor cursors disagree");
  owned->commit();
  return metadata_job{std::move(work), metadata_unit{key, required}};
}
void iceberg_gpu_ingestible::bind_preparation_wakeup(scan_manager::preparation_wakeup wake)
{
  if (_attempt) _attempt->bind_wakeup(std::move(wake));
}

std::shared_ptr<scan_manager::preparation_admission> iceberg_gpu_ingestible::preparation_admission()
  const
{
  return _deferred ? _deferred->admission() : nullptr;
}
void iceberg_gpu_ingestible::attach_preparation_ledger(
  std::shared_ptr<scan_manager::preparation_ledger> ledger)
{
  if (!_deferred) throw std::logic_error("scan has no deferred DV preparation");
  if (_attempt) throw std::logic_error("DV preparation attempt already started");
  _attempt = std::make_shared<iceberg_dv_attempt>(_deferred, std::move(ledger));
}

void iceberg_gpu_ingestible::stop_preparation() noexcept
{
  if (_attempt) _attempt->stop();
}
void iceberg_gpu_ingestible::finish_preparation() noexcept
{
  stop_preparation();
  if (_attempt) {
    _attempt->finish();
    _attempt.reset();
  } else if (_deferred) {
    _deferred->release();
  }
}

void iceberg_gpu_ingestible::build_delete_key_map(
  std::vector<std::string> const& resolved_file_paths,
  IcebergDeleteData const* legacy,
  iceberg_delete_sets const& sets)
{
  // The delete map is keyed on the path the manifest wrote; the scan reads the path DuckDB's
  // binder resolved. A key that fails to match finds no deletes and returns deleted rows while
  // looking healthy, so the correspondence is established once here and ambiguity declines the
  // scan. Two paths name one file when one is a suffix of the other on a component boundary.
  auto same_file = [](std::string_view a, std::string_view b) {
    if (a == b) { return true; }
    std::string_view longer  = a.size() >= b.size() ? a : b;
    std::string_view shorter = a.size() >= b.size() ? b : a;
    if (shorter.empty() || !longer.ends_with(shorter)) { return false; }
    return longer[longer.size() - shorter.size() - 1] == '/';
  };

  auto basename = [](std::string_view path) {
    auto const slash = path.find_last_of('/');
    return slash == std::string_view::npos ? path : path.substr(slash + 1);
  };

  // Matching implies an identical final path component, so indexing the scanned paths by that
  // component finds every candidate without comparing against all of them. Comparing each key
  // against every file would be O(keys × files) — quadratic in the number of data files, on the
  // planning thread — and would re-strip both paths on every one of those comparisons.
  std::vector<std::string> stripped;  // owns the views held by the index below
  stripped.reserve(resolved_file_paths.size());
  for (auto const& resolved : resolved_file_paths) {
    stripped.push_back(sirius::io::strip_file_scheme(resolved));
  }
  std::unordered_map<std::string_view, std::vector<std::size_t>> scanned_by_basename;
  for (std::size_t i = 0; i < stripped.size(); ++i) {
    scanned_by_basename[basename(stripped[i])].push_back(i);
  }

  // Both manifest-keyed maps need translating: a table with only equality deletes has no
  // positional entries, so positional_deletes alone would leave this empty.
  std::vector<std::string const*> manifest_keys;
  if (legacy) {
    manifest_keys.reserve(legacy->positional_deletes.size() +
                          legacy->equality_groups_by_data_file.size());
    for (auto const& [delete_key, positions] : legacy->positional_deletes) {
      if (!positions.empty()) { manifest_keys.push_back(&delete_key); }
    }
    // The same data file may be named by a positional key and by the equality plan. Spelled
    // identically they are one claimant, not two.
    for (auto const& entry : legacy->equality_groups_by_data_file) {
      auto const positional = legacy->positional_deletes.find(entry.first);
      if (positional != legacy->positional_deletes.end() && !positional->second.empty()) continue;
      manifest_keys.push_back(&entry.first);
    }
  } else {
    manifest_keys.reserve(sets.size());
    for (auto const& [key, _] : sets)
      manifest_keys.push_back(&key);
  }

  // Collects EVERY matching key, including one that already spells the file exactly as the scan
  // does. Skipping that one early would leave a second, differently-spelled entry looking like the
  // only claimant (a bare v2 path vs a `file://` v3 one), so the guard below would not fire and
  // the other entry's deleted rows would come back.
  std::unordered_map<std::string, std::vector<std::string const*>> keys_by_scan_path;

  for (auto const* delete_key_ptr : manifest_keys) {
    auto const& delete_key = *delete_key_ptr;

    auto const key_stripped  = sirius::io::strip_file_scheme(delete_key);
    std::string const* match = nullptr;
    if (auto const bucket = scanned_by_basename.find(basename(key_stripped));
        bucket != scanned_by_basename.end()) {
      for (auto const index : bucket->second) {
        if (!same_file(key_stripped, stripped[index])) { continue; }
        if (match != nullptr) {
          throw duckdb::NotImplementedException(
            "iceberg table '{}': delete file entry '{}' matches more than one scanned data file, "
            "so its deleted rows cannot be attributed",
            _table_path,
            delete_key);
        }
        match = &resolved_file_paths[index];
      }
    }

    if (match == nullptr) {
      // Not in this scan's file list — deletes for unscanned files are irrelevant.
      SIRIUS_LOG_DEBUG(
        "[iceberg_gpu_ingestible] '{}': delete entry '{}' names a file this scan does not read",
        _table_path,
        delete_key);
      continue;
    }
    keys_by_scan_path[*match].push_back(&delete_key);
  }

  for (auto const& [scan_path, keys] : keys_by_scan_path) {
    if (keys.size() > 1) {
      throw duckdb::NotImplementedException(
        "iceberg table '{}': scanned data file '{}' is named by {} different manifest entries "
        "(including '{}' and '{}'), so its deletes cannot be attributed to one of them",
        _table_path,
        scan_path,
        keys.size(),
        *keys[0],
        *keys[1]);
    }
    if (*keys[0] == scan_path) { continue; }
    _delete_key_by_scan_path.emplace(scan_path, *keys[0]);
  }
}

std::string const& iceberg_gpu_ingestible::delete_key_for(std::string const& scan_path) const
{
  auto it = _delete_key_by_scan_path.find(scan_path);
  return it == _delete_key_by_scan_path.end() ? scan_path : it->second;
}

filtered_table iceberg_gpu_ingestible::materialize_metadata_to_table(
  scan_info const& info,
  const cucascade::memory::memory_space& mem_space,
  ::cuda::stream_ref stream,
  bool like_swar_fastpath,
  std::shared_ptr<const sirius::expression_query_caches> expression_caches,
  expression_query_policy policy,
  scan_execution_context execution)
{
  auto const& split = dynamic_cast<parquet_split_info const&>(info);
  if (split.dependencies().size() != split.rg_slices.size()) {
    throw sirius::internal_exception(
      "[iceberg_gpu_ingestible] split requires one complete delete set per file slice");
  }
  iceberg_delete_sets sets;
  bool has_deletes = false;
  // One list for the whole batch; the coalescer keeps files that differ apart.
  std::shared_ptr<std::vector<uint32_t> const> equality_groups;
  for (size_t i = 0; i < split.rg_slices.size(); ++i) {
    auto const& slice = split.rg_slices[i];
    auto const set =
      std::dynamic_pointer_cast<iceberg_delete_set const>(split.dependencies()[i].visibility);
    std::shared_ptr<iceberg_delete_set const> expected;
    if (_deferred) {
      if (_attempt) expected = _attempt->result(slice.file_index, slice.file_path);
    } else {
      auto entry = _delete_sets->find(slice.file_path);
      if (entry != _delete_sets->end()) expected = entry->second;
    }
    if (!set || set != expected) {
      throw sirius::internal_exception(
        "[iceberg_gpu_ingestible] incomplete or misbound delete set for '" + slice.file_path + "'");
    }
    sets.emplace(set->data_file, set);
    has_deletes |= !set->positions.empty();
    if (i == 0) {
      equality_groups = set->equality_groups;
    } else if (equality_groups != set->equality_groups) {
      throw sirius::internal_exception(
        "[iceberg_gpu_ingestible] '" + _table_path +
        "': one batch mixes data files subject to different equality deletes ('" +
        split.rg_slices.front().file_path + "' and '" + slice.file_path + "')");
    }
  }
  if (has_deletes && !split.disable_filter_pushdown && !split.requires_row_positions) {
    // The file's deletes may belong to another split. Independently verify the
    // selected ranges against the bound sets before allowing selection without
    // positions; keep those identities in the completion record even for a no-op.
    auto const layout = build_batch_layout(split);
    has_deletes       = std::any_of(layout.begin(), layout.end(), [&](auto const& run) {
      auto const& set = sets.at(delete_key_for(run.data_file_path));
      auto const pos =
        std::lower_bound(set->positions.begin(), set->positions.end(), run.file_row_offset);
      return pos != set->positions.end() && *pos < run.file_row_offset + run.num_rows;
    });
    if (has_deletes)
      throw sirius::internal_exception(
        "[iceberg_gpu_ingestible] positional deletes require pushdown suppression");
  }
  // Freeze requirements before decode from the independently validated split.
  static auto const empty_requirements = std::make_shared<visibility_bindings const>();
  visibility_bindings required;
  for (auto const& [path, set] : sets)
    if (set->deletes_rows()) required.push_back({path, set});
  auto requirements = required.empty()
                        ? empty_requirements
                        : std::make_shared<visibility_bindings const>(std::move(required));
  // Forwarded untouched: these steer the base decode's LIKE evaluation and have nothing to say
  // about deletes. The check below is what guards the case that matters -- if they cause the
  // reader to filter rows, positions stop identifying file rows and we refuse rather than
  // delete the wrong ones.
  std::vector<required_visibility_input> visibility_owners;
  for (auto const& binding : *requirements)
    visibility_owners.push_back({binding, sets.at(binding.file)});
  auto base = _core.materialize_metadata_to_table(info,
                                                  mem_space,
                                                  stream,
                                                  like_swar_fastpath,
                                                  std::move(expression_caches),
                                                  policy,
                                                  requirements,
                                                  std::move(visibility_owners),
                                                  execution);

  base.required_visibility = std::move(requirements);
  if (!base.execution) throw sirius::internal_exception("Iceberg decode omitted execution facts");
  if (!has_deletes) base.execution->positions = row_position_state::none;
  auto const apply_positions = [&](std::span<applied_visibility const> pending) {
    if (base.lineage_record) {
      auto lineage = *base.lineage_record;
      rmm::device_async_resource_ref mr_ref(mem_space.get_default_allocator());
      for (auto const& binding : pending) {
        if (!lineage.domain())
          throw std::invalid_argument("visibility file is outside decoder input domain");
        auto file = std::find_if(
          lineage.domain()->files.begin(), lineage.domain()->files.end(), [&](auto const& file) {
            return delete_key_for(file.identity) == binding.file;
          });
        if (file == lineage.domain()->files.end())
          throw std::invalid_argument("visibility file is outside decoder input domain");
        sets.at(binding.file)->validate_file_bounds(file->rows);
      }
      apply_lineage_visibility(
        base.table,
        lineage,
        [&](auto const& file) -> block_span<int64_t const> {
          for (auto const& binding : pending)
            if (binding.file == delete_key_for(file)) return sets.at(binding.file)->positions;
          return {};
        },
        stream,
        mr_ref);
      base.lineage_record       = std::make_shared<row_lineage const>(std::move(lineage));
      base.execution->positions = base.lineage_record->state();
      return;
    }
    iceberg_delete_sets pending_sets;
    for (auto const& binding : pending)
      pending_sets.emplace(binding.file, sets.at(binding.file));
    if (split.requires_row_positions && !base.table.num_rows()) {
      base.row_positions.reset();
      if (base.execution) base.execution->positions = row_position_state::none;
      return;
    }

    if (base.row_positions) {
      if (!split.requires_row_positions)
        throw sirius::internal_exception("[iceberg_gpu_ingestible] unsolicited reader positions");
      // Validate reader-local source bindings against this exact split before resolving
      // the manifest's delete keys. No path strings are constructed for individual rows.
      std::size_t source = 0;
      for (auto const& slice : split.rg_slices) {
        if (slice.row_group_indices.empty()) continue;
        if (source >= base.row_positions->sources.size() ||
            base.row_positions->sources[source].file != slice.file_path ||
            base.row_positions->sources[source].file_rows != slice.file_metadata->num_rows)
          throw sirius::internal_exception("[iceberg_gpu_ingestible] misbound reader positions");
        base.row_positions->sources[source++].file = delete_key_for(slice.file_path);
      }
      if (source != base.row_positions->sources.size())
        throw sirius::internal_exception("[iceberg_gpu_ingestible] extra reader position sources");
      rmm::device_async_resource_ref mr_ref(mem_space.get_default_allocator());
      try {
        base.table = owning_table_view(apply_positional_visibility(
          base.table.release(stream, mr_ref),
          std::move(base.row_positions),
          [&](std::string const& path) -> block_span<int64_t const> {
            auto it = pending_sets.find(path);
            return it == pending_sets.end() ? block_span<int64_t const>{} : it->second->positions;
          },
          stream,
          mr_ref));
      } catch (std::invalid_argument const& error) {
        throw sirius::internal_exception(
          std::string("[iceberg_gpu_ingestible] invalid reader positions: ") + error.what());
      }
      if (base.execution) base.execution->positions = row_position_state::lost;
      return;
    }

    // Position-matched deletes require the decoded rows in file order; anything else means the
    // reader filtered, and the mapping below would delete the wrong rows.
    if (base.state != filter_state::UNFILTERED ||
        (base.table.num_rows() && base.execution &&
         base.execution->positions == row_position_state::lost)) {
      throw sirius::internal_exception(
        "[iceberg_gpu_ingestible] '" + _table_path +
        "': decode returned a filtered table, so row positions no longer identify file rows; "
        "reader-side pushdown must be suppressed for iceberg splits carrying deletes");
    }

    auto layout = build_batch_layout(split);
    // Runs carry the scan's path; the delete map is keyed on the manifest's.
    for (auto& run : layout) {
      run.data_file_path = delete_key_for(run.data_file_path);
    }

    auto const expected_rows = std::accumulate(
      layout.begin(), layout.end(), int64_t{0}, [](int64_t acc, batch_row_run const& run) {
        return acc + run.num_rows;
      });
    if (expected_rows != static_cast<int64_t>(base.table.num_rows())) {
      throw sirius::internal_exception(
        "[iceberg_gpu_ingestible] '" + _table_path + "': decoded " +
        std::to_string(base.table.num_rows()) + " rows but the split's row groups describe " +
        std::to_string(expected_rows) + "; iceberg delete positions cannot be mapped");
    }

    // release() on an empty handle would hand back a null table.
    if (expected_rows == 0) { return; }

    rmm::device_async_resource_ref mr_ref(mem_space.get_default_allocator());
    auto table = base.table.release(stream, mr_ref);
    if (!table) {
      throw sirius::internal_exception("[iceberg_gpu_ingestible] '" + _table_path +
                                       "': decoded table has " + std::to_string(expected_rows) +
                                       " rows but no owned state to filter");
    }

    positional_delete_filter filter(pending_sets);
    auto filtered = filter.apply(std::move(table), layout, stream, mr_ref);
    // State is unchanged: deletes are not the query predicate, which post_filter_and_project must
    // still apply — after the deletes, as Iceberg requires.
    base.table = owning_table_view{std::move(filtered)};
    if (base.execution) base.execution->positions = row_position_state::lost;
    return;
  };
  apply_materialization_visibility(
    *base.required_visibility,
    base.execution->visibility_applied,
    base.execution->visibility_complete,
    [&](std::span<applied_visibility const> pending) {
      // Positions first: they name rows by where they sit in the file, which the key-matched
      // deletes below would disturb. Both run before the query predicate, as Iceberg requires.
      if (has_deletes) apply_positions(pending);
      if (!equality_groups || base.table.num_rows() == 0) return;
      if (!_equality_data)
        throw sirius::internal_exception(
          "[iceberg_gpu_ingestible] equality groups bound without delete data");
      if (base.execution->projection_complete)
        throw sirius::internal_exception(
          "[iceberg_gpu_ingestible] '" + _table_path +
          "': the batch was projected before its equality deletes ran; the key columns are gone");
      rmm::device_async_resource_ref mr_ref(mem_space.get_default_allocator());
      auto table = base.table.release(stream, mr_ref);
      if (!table)
        throw sirius::internal_exception("[iceberg_gpu_ingestible] '" + _table_path +
                                         "': decoded table has no owned state to filter");
      auto const rows_before = table->num_rows();
      std::vector<equality_delete_filter::probe> probes;
      probes.reserve(equality_groups->size());
      for (auto const group : *equality_groups)
        probes.push_back({group, _equality_key_positions.at(group)});
      table = equality_delete_filter(
                _equality_data, rmm::cuda_device_id{mem_space.get_device_id()}, std::move(probes))
                .apply(std::move(table), {}, stream, mr_ref);
      // Rows no longer line up with file positions or with any lineage the decoder returned.
      if (table->num_rows() != rows_before) {
        base.row_positions.reset();
        base.lineage_record.reset();
        base.execution->positions = row_position_state::lost;
      }
      base.table = owning_table_view{std::move(table)};
    },
    base.execution->contract,
    base.attempt,
    base.logical_input);
  return base;
}

}  // namespace sirius::op::scan
