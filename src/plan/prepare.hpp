// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Prepares plans of the public plan API to run as one streaming fragment.
 *
 * A plan (sirius_plan_from_root) is what one execution runs. Its exchange sinks and sources are
 * its ports: each states the contract of one end of an edge. prepare() takes the plans of one
 * execution that one process runs and lowers them node by node to the physical operator each
 * node names. Nothing binds, optimizes or plans them again, so the process runs the operators
 * and the order that the host stated.
 */
#pragma once

#include "exchange/fabric.hpp"
#include "exec/streaming_fragment.hpp"

#include <sirius-c/plan/plan.h>

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <variant>
#include <vector>

namespace sirius::plan {

/// What the plans of an execution leave open, supplied by the host that runs them.
struct execution_bindings {
  /// The rank that receives partition p of an edge a plan of this process sends on:
  /// edge_ranks[edge_id][p]. A rank is the exchange's number for a process
  /// (exchange::worker_t).
  std::map<std::uint32_t, std::vector<exchange::worker_t>> edge_ranks;
  /// This rank's end of the exchange; may be null for plans without ports.
  std::shared_ptr<exchange::exchange_service> service;
  /// The host's id of the execution: opaque bytes, the same on every process.
  std::string execution_id;
  /// The query group that the fragment's run joins on this process (see
  /// exec::fragment_spec::group). Its id is the host's. Unset: the fragment is admitted alone,
  /// and its owner ends the execution on the exchange (exchange::end_query()).
  std::optional<exec::group_membership> group;
};

/// A node the engine cannot run, and why.
struct unsupported {
  /// The node as sirius_plan_describe() names it, such as `HashJoin`.
  std::string node;
  /// What the engine lacks, for a host to show.
  std::string reason;
};

struct prepared {
  /// Ready for an exec::streaming_fragment on the rank the bindings describe. Its operator
  /// source builds the operators when the fragment is built, and throws nothing that the
  /// plans cause.
  exec::fragment_spec spec;
};

/// @p plans, the plans of one execution that one process runs, with each plan after the plans
/// that send on an edge it reads. The order is read from the plans' own ports.
///
/// Plans that no shared edge orders keep the order of @p plans, which is the order the host
/// hands them over in. That order decides which sink runs under which exchange source where the
/// plans are chains that only another process joins (see prepare()): a host hands a chain over
/// before the chain that reads what other processes make of its rows.
///
/// @throws sirius::invalid_input_exception on plans that feed one another in a circle.
[[nodiscard]] std::vector<const sirius_plan*> in_dependency_order(
  std::span<const sirius_plan* const> plans);

/// Lowers @p plans, the plans of one execution that this process runs, to one fragment.
/// @p plans can be in any order: they are lowered in in_dependency_order().
///
/// The root of a plan is an exchange sink, an output, or any other node, whose rows are then the
/// result as an output's are. At most one plan has a result. Where a plan reads an edge that
/// another of @p plans sends on, that plan's sink goes under the source, so the process runs
/// its part of the execution as one plan in one execution window: it is admitted once, and no
/// plan of it waits for a later one to be started.
///
/// The plans can be two or more chains that no edge joins in this process, where a plan between
/// them runs in other processes only. They are still one fragment: the last sink of an earlier
/// chain goes under an exchange source of a later chain that no plan of this process sends to.
/// That source gets no row from it; its pipeline stays open until the sink has finished.
///
/// - A split scan becomes a GPU_SCAN of its files, columns and byte ranges, and a scan of one
///   local Parquet file a GPU_SCAN of the whole file. Columns are matched to the file's by name.
///   No file is opened before the fragment runs.
/// - Runtime filter sources directly over a split scan put the scan under a DYNAMIC_FILTER
///   endpoint, on the channel their filters arrive on. With SIRIUS_FILTER_WAIT_BUILD the scan
///   makes no task before the right input of the join that builds the filter is complete
///   (plan::waiting_scan); with SIRIUS_FILTER_WAIT_NEVER for every source it is the engine's
///   scan, which starts at once.
/// - Runtime filter sinks directly on the right input of a hash join that returns no left row
///   without a match (inner, left semi, right, right semi and right anti), each on one of the
///   join's right keys, make the join build a dynamic filter of that key. It
///   publishes the filter, when its right input arrives whole, to the scans under the sources
///   of the same filter id. A filter id names one filter of the plans of this call: the sink
///   and the sources can be in different plans, where the source's plan sends on an edge that
///   the join reads under its left input.
/// Expression translation and SINGLE aggregate binding/lowering are shared with the public
/// Context::prepare path. This fragment entry point additionally handles exchange placement,
/// joins, runtime filters and explicit PARTIAL/FINAL phases; it does not materialize host Arrow.
/// Float32 SUM/AVG inputs are widened before accumulation in both SINGLE and PARTIAL.
/// Top-N limits above INT32_MAX and expanded expression trees above 100,000 nodes are refused.
///
/// - A filter becomes a FILTER and a project node a PROJECTION, each over the engine's own
///   expression tree.
/// - A PARTIAL aggregate becomes a HASH_GROUP_BY, whose output is the states. A FINAL aggregate
///   becomes a PARTITION on its keys under a MERGE_GROUP_BY of the states it reads, which gives
///   one row per group whatever batches the states arrive in. A SINGLE aggregate is both, as the
///   planner wraps a GROUP BY. Without keys the two halves are an UNGROUPED_AGGREGATE and a
///   MERGE_AGGREGATE. With keys and no measure they give the distinct keys. The engine adds
///   Int64 values up in 128 bits, so a SINGLE or FINAL aggregate with the sum of an Int64 column
///   is under a PROJECTION that casts that sum to the Int64 the plan states.
/// - A sort becomes an ORDER_BY under the operators that make one total order of it, and a top-N
///   a TOP_N under a MERGE_TOP_N.
/// - A hash join whose build side is RIGHT becomes a HASH_JOIN whose left input probes and whose
///   right input builds, with the planner's PARTITION and CONCAT under each side. A left semi
///   join is a SEMI join, a left join a LEFT join, and a right semi and a right anti join a
///   RIGHT_SEMI and a RIGHT_ANTI join that keep their build rows and stream their probe rows. A
///   right join is a RIGHT join. A null-aware left anti join is a MARK join under a FILTER that
///   keeps the rows whose mark is false and a PROJECTION that drops the mark, as DuckDB states a
///   NOT IN.
/// - A nested-loop join whose build side is RIGHT becomes the planner's cross product: a
///   NESTED_LOOP_JOIN without conditions, with the planner's PARTITION and CONCAT under each
///   side.
/// - An exchange source becomes an input of the fragment. Its stream is its edge id, and it ends
///   after `sender_count` senders have ended the edge.
/// - An exchange sink sends partition p of its edge to rank `edge_ranks[edge_id][p]`: a HASH
///   port by the hash of its keys, a BROADCAST port every row to every rank, and a SINGLE port
///   every row to `edge_ranks[edge_id][0]`.
///
/// The exchange's number for the execution is derived from `execution_id` with a fixed hash
/// (FNV-1a 64, reduced to the width a stream id keeps), so every process that is given the same
/// id names the same streams. It is `spec.edges->query` of a fragment that has ports.
///
/// The fragment joins the group of @p bindings, if they state one, as they state it: the plans
/// of an execution that a process prepares one at a time, each for a connection of its own, are
/// the members of one group, which admits them once, stops them together and ends the execution
/// on the exchange after the last of them.
///
/// @return The fragment's spec, or the first node of @p plans that the engine cannot run:
///         a scan of an S3 object, a join whose build side is AUTO or LEFT, an edge id that
///         does not fit a stream id, a sink that sends two partitions to one rank, two exchange
///         sources that read one edge, a source with more senders than the exchange has ranks,
///         and chains that no edge joins where no later chain has an exchange source for the
///         earlier one to go under. Of runtime filters: a sink that is not on the right input
///         of a hash join that can build a filter or not on one of its keys, a source that is
///         not over a split scan, a filter whose other end is in none of @p plans, a source
///         that is not under the left input of the join that builds its filter, a scan with
///         two filters that one join builds from one key, and ends whose key types differ or
///         are not Int64, Int32, Date32 or String.
/// @throws sirius::invalid_input_exception on what the caller got wrong: no plan, an execution
///         id that is empty where a plan has a port, a sink edge without ranks in @p bindings,
///         with a rank count other than its partition count or with a rank outside the
///         exchange's world, two plans with a result, two plans that send on one edge, two
///         sinks of one runtime filter, plans that feed one another in a circle, and a group
///         that states no timeout and expects two or more members or states no number of them:
///         a member that never joins, or a seal that never comes, would then hold the group's
///         admission permit for ever.
[[nodiscard]] std::variant<prepared, unsupported> prepare(std::span<const sirius_plan* const> plans,
                                                          const execution_bindings& bindings);

}  // namespace sirius::plan
