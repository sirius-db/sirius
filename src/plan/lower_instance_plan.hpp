// Copyright 2026, Sirius Contributors. SPDX-License-Identifier: Apache-2.0
/** @file
 * @brief Lowers an instance plan of the public plan API to a streaming fragment's spec.
 *
 * An instance plan (sirius_plan_create_instance) is one stage of a query that a host plans
 * itself, as one worker runs it. Its exchange source and sink become the fragment's exchange
 * edges, and the nodes between them become the fragment's body.
 *
 * The body is lowered node by node to the physical operator the node names. Nothing binds,
 * optimizes or plans it again, so the stage runs the operators, the aggregate phases and the
 * order that the host stated.
 */
#pragma once

#include "exchange/fabric.hpp"
#include "exec/streaming_fragment.hpp"

#include <sirius-c/plan/plan.h>

#include <cstdint>
#include <map>
#include <memory>
#include <span>
#include <string>
#include <vector>

namespace sirius::plan {

/// What an instance plan leaves open, supplied by the host that runs it.
struct instance_bindings {
  /// The rank of each worker of a worker set, by the set's name: worker `i` of set `frag1` runs
  /// on rank `worker_ranks["frag1"][i]`. Needed for the set an exchange sink sends to. A rank is
  /// the exchange's number for a process (exchange::worker_t, which the exchange calls a worker);
  /// this file says rank to keep it apart from the workers of a worker set.
  std::map<std::string, std::vector<exchange::worker_t>> worker_ranks;
  /// This rank's end of the exchange; may be null for a plan without exchange nodes.
  std::shared_ptr<exchange::exchange_service> service;
  /// The host's number for the query, the same on every rank (see exec::exchange_edges).
  std::uint64_t query = 0;
};

struct lowered_instance {
  /// Ready for an exec::streaming_fragment on the rank the bindings describe. Its operator
  /// source builds the body's operators when the fragment is built.
  exec::fragment_spec spec;
};

/// Lowers @p plan.
///
/// - A split scan becomes a GPU_SCAN of its files, columns and byte ranges. One that applies
///   runtime filters is under a DYNAMIC_FILTER endpoint, on the channel its filters arrive on.
///   It makes no task before the build input of the join of each filter that states
///   SIRIUS_FILTER_WAIT_BUILD is complete (plan::waiting_scan); with SIRIUS_FILTER_WAIT_NEVER
///   for every filter it is the engine's scan, which starts at once.
/// - A filter becomes a FILTER and a project node a PROJECTION, each over the engine's own
///   expression tree.
/// - A partial aggregate becomes a HASH_GROUP_BY, whose output is the states. A final aggregate
///   becomes a PARTITION on its keys under a MERGE_GROUP_BY of the states it reads. Without keys
///   the two are an UNGROUPED_AGGREGATE and a MERGE_AGGREGATE. With keys and no measure they
///   give the distinct keys.
/// - A sort becomes an ORDER_BY under the operators that make one total order of it.
/// - A hash join becomes a HASH_JOIN whose first input probes and whose second builds, with
///   the planner's PARTITION and CONCAT under each side. A left semi join is a SEMI join, a
///   left join a LEFT join, and a right semi and a right anti join a RIGHT_SEMI and a
///   RIGHT_ANTI join that keep their build rows and stream their probe rows. A right join
///   is a RIGHT join, which has its probe rows whole and streams its build rows. A null-aware
///   left anti join is a MARK join under a FILTER that keeps the rows whose mark is false and a
///   PROJECTION that drops the mark, as DuckDB states a NOT IN. A runtime filter it builds is a
///   dynamic filter of that build key, which it publishes to the scans of its probe input that
///   apply the filter of the same id when its build input arrives whole. A filter id names one
///   filter of one instance plan.
/// - A nested-loop join becomes the planner's cross product: a NESTED_LOOP_JOIN without
///   conditions whose first input probes and whose second builds, with the planner's PARTITION
///   and CONCAT under each side. A condition on its pairs is a filter above it.
/// - An exchange source becomes an input of the fragment (stream id = exchange id) that ends
///   after as many ranks as its sender set has workers.
/// - An exchange sink becomes the fragment's exchange output: a hash on its keys to the ranks of
///   its target set, or a gather to the rank of its one target. An output makes a result
///   fragment.
///
/// @throws sirius::invalid_input_exception if @p plan is not an instance plan, a target set has
///         no ranks in @p bindings or a different number of them, or a sender set that has ranks
///         in @p bindings puts two workers on one rank.
/// @throws sirius::not_implemented_exception naming a node the lowering has no operator for (a
///         single-file scan), and on a final aggregate whose input is not its keys followed by
///         one state per measure.
///
/// The spec's operator source throws sirius::invalid_input_exception, when the fragment is
/// built, on a hash join that builds a runtime filter which no scan under its probe input in the
/// same stage applies, on a scan that applies one which no hash join of its stage builds, on a
/// filter built from a Boolean or Float64 key, which the engine's dynamic filters do not take,
/// and on a filter applied to a scan column whose type is not its key's.
[[nodiscard]] lowered_instance lower_instance_plan(const sirius_plan& plan,
                                                   const instance_bindings& bindings);

/// Lowers every stage of one query that one worker runs, as one fragment. Where a stage reads
/// an exchange that another of these stages sends on, that stage's sink goes under the source,
/// so the worker runs its part of the query as one plan in one execution window: it is admitted
/// once, and no stage of it waits for a later one to be started. The host ends the query on the
/// worker when the fragment has returned (exchange::end_query()).
///
/// The stages can be two or more chains that do not feed one another on this worker, where a
/// stage between them runs on other workers only. They are still one plan: @p plans must then
/// be in dependency order (a stage after the stages that send to it, through other workers
/// too), and the last sink of an earlier chain goes under an exchange source of a later chain
/// that only other workers send to. That source gets no row from it; its pipeline stays open
/// until the sink has finished.
///
/// @throws what lower_instance_plan() throws for a stage.
/// @throws sirius::invalid_input_exception on no stage, two stages with an output, two that send
///         on one exchange or two that read one, stages that feed one another in a circle, and
///         an exchange that more than one exchange source of the stages reads.
/// @throws sirius::not_implemented_exception, when the fragment is built, on stages that do not
///         feed one another where no later stage has such an exchange source.
[[nodiscard]] lowered_instance lower_worker_plans(std::span<const sirius_plan* const> plans,
                                                  const instance_bindings& bindings);

}  // namespace sirius::plan
