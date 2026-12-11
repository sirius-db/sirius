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

#include "planner/distributed_plan.hpp"

#include "cudf/cudf_utils.hpp"
#include "data/data_batch_utils.hpp"
#include "exchange/all_gather.hpp"
#include "exchange/exchange_service.hpp"
#include "exchange/wire.hpp"
#include "op/cudf_sort_order.hpp"
#include "op/distributed/bloom_all_gather_merge.hpp"
#include "op/distributed/sample_all_gather_boundaries.hpp"
#include "op/dynamic_filter/bloom_sizing.hpp"
#include "op/scan/parquet_scan_types.hpp"
#include "op/scan/scan_plan.hpp"
#include "op/sirius_physical_cte.hpp"
#include "op/sirius_physical_exchange_sink.hpp"
#include "op/sirius_physical_exchange_source.hpp"
#include "op/sirius_physical_gpu_values.hpp"
#include "op/sirius_physical_grouped_aggregate.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "op/sirius_physical_nested_loop_join.hpp"
#include "op/sirius_physical_partition.hpp"
#include "op/sirius_physical_sort_sample.hpp"
#include "op/sirius_physical_table_scan.hpp"
#include "planner/connector_registry.hpp"
#include "planner/gpu_admission.hpp"
#include "planner/substrait_scan_ranges.hpp"
#include "sirius/exception.hpp"
#include "sirius_config.hpp"

#include <cudf/column/column_factories.hpp>
#include <cudf/table/table.hpp>

#include <cuda_runtime_api.h>

#include <cucascade/data/data_batch.hpp>
#include <duckdb/planner/expression/bound_reference_expression.hpp>

#include <algorithm>
#include <filesystem>
#include <functional>
#include <limits>
#include <map>
#include <set>
#include <string>
#include <utility>
#include <vector>

namespace sirius::planner {
namespace {

using op::exchange_spec;
using op::SiriusPhysicalOperatorType;
using T = SiriusPhysicalOperatorType;

/// Where a subtree's rows are.
enum class placement {
  spread,   ///< Across workers, each worker holding some.
  ranged,   ///< Across workers, worker i holding the i-th range of a sort order.
  worker0,  ///< On worker 0; what other workers hold is not part of the result.
};

/// A join's Bloom filters are sized for its estimated build rows, within these bounds and
/// merged_bloom_keys()'s budget: the same size on every worker, since every worker plans the same
/// estimate and, with like GPUs and settings, the same budget. Where the budgets differ the sizes
/// do, and the key publishes nothing. A budget under the smallest size merges no filters.
constexpr std::size_t min_bloom_keys = std::size_t{1} << 16;
constexpr std::size_t max_bloom_keys = std::size_t{1} << 30;
/// A hash join whose estimated build has fewer rows publishes no merged Bloom filters.
constexpr std::size_t min_merged_build_rows = std::size_t{1} << 14;
/// A join's build side is broadcast, and its probe side stays where it is, when the whole build
/// fits this budget on every GPU and sending it to every worker moves fewer bytes than hashing both
/// sides would.
constexpr std::uint64_t max_broadcast_build_bytes = std::uint64_t{1} << 30;
/// Width assumed for a variable-width column when estimating bytes.
constexpr std::uint64_t estimated_var_bytes = 32;

std::uint64_t estimated_bytes(op::sirius_physical_operator const& node)
{
  auto const width = estimate_bytes_per_row(node.types, estimated_var_bytes);
  auto const rows  = static_cast<std::uint64_t>(node.estimated_cardinality);
  return rows != 0 && width > std::numeric_limits<std::uint64_t>::max() / rows
           ? std::numeric_limits<std::uint64_t>::max()
           : rows * width;
}

/// The cuDF types of @p types; a type cuDF cannot hold is left out.
std::vector<cudf::data_type> physical_types_of(duckdb::vector<sirius::logical_type> const& types)
{
  std::vector<cudf::data_type> out;
  for (auto const& type : types) {
    if (auto const cudf_type = get_cudf_type(type)) { out.push_back(*cudf_type); }
  }
  return out;
}

/// Join types that never emit a build row without a probe match, so a build seen by every worker
/// yields each output row on one worker only.
bool emits_build_rows_only_with_probe(duckdb::JoinType type)
{
  return type != duckdb::JoinType::RIGHT && type != duckdb::JoinType::OUTER &&
         type != duckdb::JoinType::RIGHT_SEMI && type != duckdb::JoinType::RIGHT_ANTI;
}

struct rewriter {
  std::shared_ptr<exchange::exchange_service> service;
  cucascade::memory::memory_space* gpu;
  std::uint64_t query;
  exec::query_lifecycle_registry* lifecycle;
  /// What a range-exchanged sort left at all input sees before its boundaries; 0 changes nothing.
  std::uint64_t sort_sample_bytes;
  std::uint32_t next_stream{1};
  /// The plan's shape, compared across workers.
  std::string shape;
  /// Each CTE_SCAN's rows are where its CTE's materialization put them.
  std::map<op::sirius_physical_operator const*, placement> cte_scans;

  exchange::stream_id stream() { return exchange::make_stream_id(query, next_stream++); }

  op::sirius_physical_operator& expect(op::sirius_physical_operator& node, T type)
  {
    if (node.type != type) {
      throw sirius::internal_exception("distributed plan: expected {} under {}, found {}",
                                       op::SiriusPhysicalOperatorToString(type),
                                       node.get_name(),
                                       op::SiriusPhysicalOperatorToString(node.type));
    }
    return node;
  }

  /// Puts EXCHANGE_SOURCE → EXCHANGE_SINK(@p spec) in @p slot, above what was there.
  op::sirius_physical_exchange_sink& insert(duckdb::unique_ptr<op::sirius_physical_operator>& slot,
                                            exchange_spec spec,
                                            bool ordered)
  {
    // Refused before any worker runs: the wire would refuse the first batch. Grouped STDDEV_SAMP
    // partials are STRUCT columns, an ungrouped COUNT(DISTINCT) partial a LIST. A distributed plan
    // has no dictionary carrier (see dictionary_carrier_enabled).
    for (auto const& type : slot->has_physical_overrides() ? slot->get_physical_types()
                                                           : physical_types_of(slot->types)) {
      if (!exchange::sendable(type)) {
        throw sirius::not_implemented_exception(
          "distributed execution: an exchange of a column of cuDF type id {}",
          static_cast<std::int32_t>(type.id()));
      }
    }
    auto child       = std::move(slot);
    auto const id    = stream();
    auto const types = child->types;
    auto const rows  = child->estimated_cardinality;
    std::set<exchange::worker_t> senders;
    if (spec.routing != exchange_spec::mode::gather || service->worker() == spec.target) {
      for (exchange::worker_t r = 0; r < service->world_size(); ++r) {
        senders.insert(r);
      }
    }
    // An ordered source releases each sender's batches by the numbers its sink gives them.
    spec.ordered = ordered;
    shape += "X" + std::to_string(static_cast<int>(spec.routing)) + "/";
    for (auto const key : spec.key_columns) {
      shape += std::to_string(key) + ",";
    }
    auto sink = duckdb::make_uniq<op::sirius_physical_exchange_sink>(
      types, rows, service, id, std::move(spec));
    auto source = duckdb::make_uniq<op::sirius_physical_exchange_source>(
      types, rows, service, id, std::move(senders), ordered);
    source->set_query_lifecycle(*lifecycle);
    source->set_memory_space(*gpu);
    if (child->has_physical_overrides()) {
      sink->set_physical_types(child->get_physical_types());
      source->set_physical_types(child->get_physical_types());
    }
    auto& sink_ref = *sink;
    sink->children.push_back(std::move(child));
    source->children.push_back(std::move(sink));
    slot = std::move(source);
    return sink_ref;
  }

  /// A hash exchange on @p partition's keys, between it and its input. An input on worker 0 alone
  /// (a gathered aggregate) is spread from there; the other workers' copies of it hold no rows.
  placement hash_below(op::sirius_physical_operator& partition_node,
                       bool null_keys_to_every_worker = false)
  {
    auto& partition = expect(partition_node, T::PARTITION).Cast<op::sirius_physical_partition>();
    visit(partition.children[0]);
    exchange_spec spec;
    spec.key_columns               = partition.partition_keys();
    spec.key_cast_types            = partition.specification().key_cast_types;
    spec.null_keys_to_every_worker = null_keys_to_every_worker;
    insert(partition.children[0], std::move(spec), false);
    return placement::spread;
  }

  /// After hash exchanges a worker's build holds only its share of the keys: a filter from it
  /// alone would drop rows other workers' builds match, so every worker's Bloom is merged.
  void merge_filters_across_workers(op::sirius_physical_hash_join& join)
  {
    if (!join.publishes_dynamic_filters()) { return; }
    auto const build_rows = join.children[1]->estimated_cardinality;
    // A right semi or anti join publishes before its probe side drains; a merge would make that
    // wait on every worker's build.
    if (build_rows < min_merged_build_rows || join.join_type == duckdb::JoinType::RIGHT_SEMI ||
        join.join_type == duckdb::JoinType::RIGHT_ANTI) {
      join.cancel_dynamic_filter_publication();
      shape += "f";
      return;
    }
    auto const keys       = join.dynamic_filter_plan().admitted_keys().size();
    auto const bloom_keys = merged_bloom_keys(build_rows,
                                              join.dynamic_filter_plan().max_bloom_bytes_per_gpu(),
                                              service->world_size(),
                                              keys);
    // The filter is optional, so it does not take more than the budget. A worker with another
    // budget may decide otherwise: the shapes then differ, and the query fails on every worker.
    if (!bloom_keys) {
      join.cancel_dynamic_filter_publication();
      shape += "f";
      return;
    }
    // One stream per admitted key: key k merges on first + k. The keys are fixed while planning,
    // so every worker reserves the same streams.
    auto const first = exchange::make_stream_id(query, next_stream);
    next_stream += static_cast<std::uint32_t>(keys);
    install_filter_merge(
      join, std::make_shared<op::bloom_all_gather_merge>(service, first, keys, *gpu), *bloom_keys);
    shape += "F";
  }

  placement visit(duckdb::unique_ptr<op::sirius_physical_operator>& slot)
  {
    auto& node = *slot;
    shape += op::SiriusPhysicalOperatorToString(node.type) + "(";
    auto const done = [&](placement p) {
      shape += ")";
      return p;
    };
    switch (node.type) {
      case T::GPU_SCAN: return done(placement::spread);
      case T::FILTER:
      case T::PROJECTION:
      // A join-edge dynamic filter: its filter holds every worker's keys (see HASH_JOIN).
      case T::DYNAMIC_FILTER:
      // A partial aggregate keeps its input's placement; its merge above decides the exchange.
      case T::HASH_GROUP_BY: return done(visit(node.children[0]));

      case T::HASH_JOIN: {
        // Both sides are CONCAT → PARTITION → input.
        auto& join        = node.Cast<op::sirius_physical_hash_join>();
        auto& probe       = expect(*expect(*node.children[0], T::CONCAT).children[0], T::PARTITION);
        auto& build       = expect(*expect(*node.children[1], T::CONCAT).children[0], T::PARTITION);
        auto const world  = static_cast<std::uint64_t>(service->world_size());
        auto const bbytes = estimated_bytes(*build.children[0]);
        // A BUILD_FILTER (right semi and anti joins only, which publish nothing distributed)
        // would publish this worker's keys alone, before the exchange: it goes.
        if (build.children[0]->type == T::BUILD_FILTER) {
          auto input        = std::move(build.children[0]->children[0]);
          build.children[0] = std::move(input);
        }
        if (emits_build_rows_only_with_probe(join.join_type) &&
            bbytes <= max_broadcast_build_bytes &&
            bbytes <= estimated_bytes(*probe.children[0]) / std::max<std::uint64_t>(world - 1, 1)) {
          // Every worker gets the whole build and keeps its probe rows. Its build being whole, its
          // Bloom filters hold every key, as on one GPU: nothing to merge.
          shape += "B";
          auto const probe_rows = visit(probe.children[0]);
          visit(build.children[0]);
          insert(
            build.children[0], exchange_spec{.routing = exchange_spec::mode::broadcast}, false);
          return done(probe_rows == placement::worker0 ? placement::worker0 : placement::spread);
        }
        merge_filters_across_workers(join);
        // Each side's rows meet their matches once both are exchanged on the join keys. A MARK
        // join's NULL build keys match nothing yet turn a missed probe row's mark NULL, so every
        // worker needs them; its sink also sends every worker one build row, so that a NULL probe
        // key's mark is NULL on any worker once the build has rows.
        hash_below(probe);
        hash_below(build, join.join_type == duckdb::JoinType::MARK);
        return done(placement::spread);
      }

      // A literal table (VALUES, or a count DuckDB took from Parquet metadata): every worker
      // planned the same rows, so worker 0 keeps them and the other workers emit none.
      case T::GPU_VALUES: {
        if (service->worker() != 0) {
          auto none = duckdb::make_uniq<op::sirius_physical_gpu_values>(
            node.types, node.estimated_cardinality, /*produce_single_row=*/false);
          if (node.has_physical_overrides()) {
            none->set_physical_types(node.get_physical_types());
          }
          slot = std::move(none);
        }
        return done(placement::worker0);
      }

      case T::NESTED_LOOP_JOIN: {
        // NESTED_LOOP_JOIN → CONCAT → PARTITION → input, probe then build. Every worker keeps its
        // probe rows and gets the whole build side, so each pair meets once; an unmatched build
        // row would be emitted by every worker, so no join type that emits those.
        auto const join_type = node.Cast<op::sirius_physical_nested_loop_join>().join_type;
        if (!emits_build_rows_only_with_probe(join_type)) {
          throw sirius::not_implemented_exception("distributed execution: a {} nested-loop join",
                                                  duckdb::JoinTypeToString(join_type));
        }
        auto& probe = expect(*expect(*node.children[0], T::CONCAT).children[0], T::PARTITION);
        auto& build = expect(*expect(*node.children[1], T::CONCAT).children[0], T::PARTITION);
        auto const probe_rows = visit(probe.children[0]);
        visit(build.children[0]);
        insert(build.children[0], exchange_spec{.routing = exchange_spec::mode::broadcast}, false);
        return done(probe_rows == placement::worker0 ? placement::worker0 : placement::spread);
      }

      case T::DENSE_COUNT_JOIN: {
        // DENSE_COUNT_JOIN → PARTITION → input, both sides: exchanged on the join key, a worker
        // counts the preserved keys it holds, every match of which is on it too.
        for (auto& side : node.children) {
          hash_below(*side);
        }
        return done(placement::spread);
      }

      case T::CTE: {
        // CTE → (materialization, consumer): each worker materializes its share, and the CTE_SCANs
        // under the consumer read it where it is.
        auto const materialized = visit(node.children[0]);
        for (auto const& scan : node.Cast<op::sirius_physical_cte>().cte_scans) {
          cte_scans[&scan.get()] = materialized;
        }
        return done(visit(node.children[1]));
      }

      case T::CTE_SCAN: return done(cte_scans.at(&node));

      case T::MERGE_GROUP_BY: {
        // MERGE_GROUP_BY → PARTITION → HASH_GROUP_BY: partial results meet by group key.
        auto& partition = *node.children[0];
        auto& grouped   = expect(*partition.children[0], T::HASH_GROUP_BY)
                          .Cast<op::sirius_physical_grouped_aggregate>();
        if (grouped.has_count_distinct) {
          // Partial distinct sets are LIST columns, which the exchange does not carry: the input
          // rows meet by group key instead, and each worker's partials hold whole groups.
          if (grouped.has_grouping_sets()) {
            throw sirius::not_implemented_exception(
              "distributed execution: COUNT(DISTINCT) with grouping sets");
          }
          visit(grouped.children[0]);
          exchange_spec spec;
          spec.key_columns = grouped.group_idx;
          insert(grouped.children[0], std::move(spec), false);
          return done(placement::spread);
        }
        return done(hash_below(partition));
      }

      case T::MERGE_AGGREGATE: {
        // MERGE_AGGREGATE → UNGROUPED_AGGREGATE: partial results gathered to worker 0.
        auto& partial = expect(*node.children[0], T::UNGROUPED_AGGREGATE);
        if (visit(partial.children[0]) == placement::worker0) { return done(placement::worker0); }
        insert(node.children[0], exchange_spec{.routing = exchange_spec::mode::gather}, false);
        return done(placement::worker0);
      }

      case T::MERGE_TOP_N: {
        // MERGE_TOP_N → TOP_N: each worker's top rows gathered to worker 0, whose merge keeps the
        // overall top. A row outside its worker's top N is outside the overall top N too.
        auto& partial = expect(*node.children[0], T::TOP_N);
        if (visit(partial.children[0]) == placement::worker0) { return done(placement::worker0); }
        insert(node.children[0], exchange_spec{.routing = exchange_spec::mode::gather}, false);
        return done(placement::worker0);
      }

      case T::MERGE_SORT: {
        // MERGE_SORT → SORT_PARTITION → SORT_SAMPLE → SORT_KEY_SAMPLE → ORDER_BY → input: rows
        // range-exchanged after the sample, on boundaries every worker's sample agrees on.
        auto& partition = expect(*node.children[0], T::SORT_PARTITION);
        auto& sample =
          expect(*partition.children[0], T::SORT_SAMPLE).Cast<op::sirius_physical_sort_sample>();
        auto& key_sample = expect(*sample.children[0], T::SORT_KEY_SAMPLE);
        auto& order      = expect(*key_sample.children[0], T::ORDER_BY);
        // The range exchange routes on every sort key, so rows tied on a shorter boundary prefix
        // could reach different workers.
        if (sample.boundary_key_count() != sample.orders.size()) {
          throw sirius::not_implemented_exception(
            "distributed execution: sort ranges cut on a key prefix");
        }
        if (visit(order.children[0]) == placement::worker0) { return done(placement::worker0); }
        exchange_spec spec;
        spec.routing = exchange_spec::mode::range;
        for (auto const& o : sample.orders) {
          if (o.expression->GetExpressionClass() != duckdb::ExpressionClass::BOUND_REF) {
            throw sirius::not_implemented_exception(
              "distributed execution: ORDER BY on an expression");
          }
          spec.key_columns.push_back(
            static_cast<int>(o.expression->Cast<duckdb::BoundReferenceExpression>().Index()));
          spec.column_order.push_back(op::to_cudf_order(o.type));
          spec.null_precedence.push_back(op::to_cudf_null_order(o.type, o.null_order));
        }
        // Its own statement: the exchange takes its stream id before the all-gather takes one.
        auto& sink = insert(partition.children[0], std::move(spec), false);
        // The sample, now below the sink, takes its boundaries from every worker's sample.
        install_sort_boundaries(sample, sink, service, stream(), *gpu, sort_sample_bytes);
        sample.set_query_lifecycle(*lifecycle);
        // A worker that has its boundaries sends at once, to workers that may not have theirs yet:
        // SORT_PARTITION gets those rows only once this worker's boundaries are made.
        expect(*partition.children[0], T::EXCHANGE_SOURCE)
          .Cast<op::sirius_physical_exchange_source>()
          .hold_until([&sample] { return sample.boundaries_computed(); });
        return done(placement::ranged);
      }

      default:
        throw sirius::not_implemented_exception("distributed execution does not support {}",
                                                op::SiriusPhysicalOperatorToString(node.type));
    }
  }
};

/// Fails the query on every worker unless every worker planned the same shape.
void require_same_shape(rewriter& r)
{
  auto const hash   = static_cast<std::int64_t>(std::hash<std::string>{}(r.shape));
  auto const stream = r.gpu->acquire_stream();
  auto column       = cudf::make_numeric_column(cudf::data_type{cudf::type_id::INT64},
                                          1,
                                          cudf::mask_state::UNALLOCATED,
                                          stream,
                                          r.gpu->get_default_allocator());
  RMM_CUDA_TRY(cudaMemcpyAsync(column->mutable_view().data<std::int64_t>(),
                               &hash,
                               sizeof(hash),
                               cudaMemcpyHostToDevice,
                               stream.get()));
  // The exchange sends from its own stream.
  stream.sync();
  std::vector<std::unique_ptr<cudf::column>> columns;
  columns.push_back(std::move(column));
  auto mine = sirius::make_data_batch(std::make_unique<cudf::table>(std::move(columns)),
                                      *r.gpu,
                                      stream,
                                      telemetry::batch_telemetry_info{});
  // The query's last stream id: the rewrite numbers its exchanges up from 1.
  auto const all = exchange::all_gather(
    *r.service,
    exchange::make_stream_id(r.query, (std::uint64_t{1} << exchange::query_stream_bits) - 1),
    mine,
    *r.gpu,
    stream.get());
  std::vector<std::int64_t> theirs(all.size());
  // Held until the copies finish, so nothing spills the hashes meanwhile.
  std::vector<decltype(all.front()->to_read_only())> held;
  for (exchange::worker_t worker = 0; worker < all.size(); ++worker) {
    auto const& ro = held.emplace_back(all[worker]->to_read_only());
    RMM_CUDA_TRY(cudaMemcpyAsync(&theirs[worker],
                                 get_cudf_table_view(ro).column(0).data<std::int64_t>(),
                                 sizeof(std::int64_t),
                                 cudaMemcpyDeviceToHost,
                                 stream.get()));
  }
  stream.sync();
  for (exchange::worker_t worker = 0; worker < all.size(); ++worker) {
    if (theirs[worker] != hash) {
      throw sirius::invalid_input_exception(
        "distributed execution: worker {} planned this query differently from worker {}",
        worker,
        r.service->worker());
    }
  }
}

}  // namespace

void distribute_plan(duckdb::unique_ptr<op::sirius_physical_operator>& plan,
                     std::shared_ptr<exchange::exchange_service> service,
                     cucascade::memory::memory_space& gpu,
                     std::uint64_t query,
                     exec::query_lifecycle_registry& lifecycle,
                     std::uint64_t sort_sample_bytes)
{
  rewriter r{service, &gpu, query, &lifecycle, sort_sample_bytes};
  try {
    auto const where = r.visit(plan);
    if (where != placement::worker0) {
      r.insert(plan,
               exchange_spec{.routing = exchange_spec::mode::gather},
               /*ordered=*/where == placement::ranged);
    }
    require_same_shape(r);
  } catch (...) {
    // The query is numbered, so a peer that planned it may already wait for this worker in the
    // shape all-gather, and nothing else tells it: no window runs a plan that failed here. This
    // worker never runs the number, so it retires it too. Best effort: the failure itself goes on.
    std::string what = "unknown error";
    try {
      throw;
    } catch (std::exception const& e) {
      what = e.what();
    } catch (...) {
    }
    try {
      service->abort(query, what);
      service->forget(query);
    } catch (...) {
    }
    throw;
  }
}

std::vector<file_byte_range> byte_ranges_for_worker(std::span<std::uint64_t const> file_bytes,
                                                    std::size_t worker,
                                                    std::size_t world)
{
  std::uint64_t total = 0;
  for (auto const bytes : file_bytes) {
    total += bytes;
  }
  // floor(total * r / world), without the product overflowing.
  auto const cut = [total, world](std::size_t r) {
    return total / world * r + total % world * r / world;
  };
  auto const begin = cut(worker);
  auto const end   = cut(worker + 1);
  std::vector<file_byte_range> mine;
  std::uint64_t offset = 0;
  for (std::size_t f = 0; f < file_bytes.size(); offset += file_bytes[f], ++f) {
    auto const from = std::max(begin, offset);
    auto const to   = std::min(end, offset + file_bytes[f]);
    if (from < to) { mine.push_back({f, from - offset, to - from}); }
  }
  return mine;
}

void assign_files_to_worker(op::scan::parquet_ingestible_table_info& info,
                            std::vector<std::string> files,
                            operator_params const& op_params,
                            std::vector<std::optional<std::uint64_t>> const& listed_bytes)
{
  if (!op_params.distributed()) {
    info.resolved_file_paths = std::move(files);
    return;
  }
  // A worker numbers the files of its own share from 0, so their index and a filter on their name
  // would mean different files on different workers.
  using kind              = op::scan::scan_plan::parquet_virtual_column_kind;
  auto const names_a_file = [&](auto const& column) {
    return column.HasPrimaryIndex() &&
           std::any_of(
             info.virtual_columns.begin(), info.virtual_columns.end(), [&](auto const& v) {
               return v.column_id == column.GetPrimaryIndex() &&
                      (v.kind == kind::FILENAME || v.kind == kind::FILE_INDEX);
             });
  };
  if (std::any_of(info.column_ids.begin(), info.column_ids.end(), names_a_file)) {
    throw sirius::not_implemented_exception(
      "distributed execution: filename or file_index of a table split across workers");
  }
  auto const world  = op_params.exchange_peers.size();
  auto const worker = op_params.exchange_worker;
  auto const remote = std::any_of(
    files.begin(), files.end(), [](auto const& f) { return f.find("://") != std::string::npos; });
  if (remote) {
    // TODO(#2377): split remote files by byte range too, as local ones are.
    if (files.size() < world) {
      throw sirius::not_implemented_exception(
        "distributed execution: a remote table of {} files across {} workers; each worker needs "
        "one. "
        "Split it into at least {} files, or read it from local files, which split by byte range",
        files.size(),
        world,
        world);
    }
    for (std::size_t i = worker; i < files.size(); i += world) {
      info.resolved_file_paths.push_back(std::move(files[i]));
    }
    return;
  }
  std::vector<std::uint64_t> bytes;
  bytes.reserve(files.size());
  std::size_t listed = 0;
  for (std::size_t i = 0; i < files.size(); ++i) {
    if (i < listed_bytes.size() && listed_bytes[i]) {
      bytes.push_back(*listed_bytes[i]);
      ++listed;
    } else {
      bytes.push_back(std::filesystem::file_size(files[i]));
    }
  }
  SIRIUS_LOG_INFO(
    "distributed scan: {} files, the size of {} from their listing", files.size(), listed);
  for (auto const& r : byte_ranges_for_worker(bytes, worker, world)) {
    info.resolved_file_paths.push_back(std::move(files[r.file]));
    info.resolved_file_ranges.push_back({{r.start, r.length}});
  }
}

void check_distributed_scan(op::sirius_physical_table_scan const& scan,
                            connector const& source,
                            duckdb::ClientContext& context)
{
  // Nothing splits a DuckDB table by worker: every worker would scan all of it.
  if (source.kind == op::scan::source_kind::duckdb_native) {
    throw sirius::not_implemented_exception(
      "distributed execution: a DuckDB table; read the table from Parquet files instead");
  }
  if (source.function_name == "ducklake_scan") {
    throw sirius::not_implemented_exception(
      "distributed execution: a DuckLake scan cannot be split across workers");
  }
  // One URI, expanded only when read: nothing splits it, so every worker would read all of it.
  if (scan.function.GetName() == "sirius_read_parquet") {
    throw sirius::not_implemented_exception(
      "distributed execution: read_parquet of one remote URI; every worker would read all of it");
  }
  // The plan's own ranges would replace this worker's share (lower_parquet_scan attaches them).
  if (source.lower == &lower_parquet_scan && context.registered_state &&
      context.registered_state->Get<scan_byte_ranges_state>(scan_byte_ranges_state::kStateKey)) {
    throw sirius::not_implemented_exception(
      "distributed execution: a plan that carries its own byte ranges");
  }
}

std::optional<std::size_t> merged_bloom_keys(std::size_t build_rows,
                                             std::uint64_t budget_bytes,
                                             std::size_t world,
                                             std::size_t keys)
{
  constexpr std::size_t bytes_per_key = op::bloom_target_bits_per_key / 8;
  auto const within_budget =
    static_cast<std::size_t>(budget_bytes / ((world + 1) * keys) / bytes_per_key);
  if (within_budget < min_bloom_keys) { return std::nullopt; }
  return std::clamp(build_rows, min_bloom_keys, std::min(within_budget, max_bloom_keys));
}

void install_filter_merge(op::sirius_physical_hash_join& join,
                          std::shared_ptr<op::cross_worker_filter_merge> merge,
                          std::size_t bloom_keys)
{
  join.dynamic_filter_session().set_cross_worker_merge(
    std::move(merge), op::merged_bloom_policy(join.dynamic_filter_plan().policy(), bloom_keys));
  // finish_input() never waits: a publication not yet started leaves each key's merge, and one
  // already running completes on its own.
  join.children[1]->add_finalize_listener(
    [&session = join.dynamic_filter_session()] { session.finish_input(); });
}

void install_sort_boundaries(op::sirius_physical_sort_sample& sample,
                             op::sirius_physical_exchange_sink& sink,
                             std::shared_ptr<exchange::exchange_service> service,
                             exchange::stream_id stream,
                             cucascade::memory::memory_space& gpu,
                             std::uint64_t sort_sample_bytes)
{
  sample.set_cross_worker_boundaries(std::make_shared<op::sample_all_gather_boundaries>(
                                       std::move(service),
                                       stream,
                                       gpu,
                                       sink.spec().column_order,
                                       sink.spec().null_precedence,
                                       [&sink](auto boundaries, auto fractions) {
                                         sink.set_range_boundaries(std::move(boundaries),
                                                                   std::move(fractions));
                                       }),
                                     sort_sample_bytes);
}
}  // namespace sirius::planner
