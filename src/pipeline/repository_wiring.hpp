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

#include "op/sirius_physical_operator.hpp"

#include <cucascade/data/data_repository_manager.hpp>

#include <functional>
#include <memory>
#include <string_view>
#include <vector>

namespace sirius {
namespace pipeline {

class sirius_pipeline;

//! Plan-time description of a single sink->source connection between pipelines.
//!
//! Produced by `sirius_pipeline_converter::compute_repository_wiring()` and consumed by
//! `materialize_repository_wiring()` at runtime, which creates the backing
//! `cucascade::shared_data_repository` and attaches `sirius_physical_operator::port`s.
//!
//! The destination operator (the first operator of `dest_pipeline`, or its sink if the
//! pipeline has no operators) is resolved at materialization time, so the descriptor
//! itself stays purely topological.
struct repository_wiring {
  //! Logical channel name on the destination operator (e.g. "default", "build", "scan").
  std::string_view port_id;
  //! Memory barrier semantics between source and destination.
  op::MemoryBarrierType barrier_type;
  //! Operator that emits via `add_next_port_after_sink`. The converter sets it to
  //! `source_pipeline->get_sink().get()`.
  op::sirius_physical_operator* source_op;
  //! Pipeline that produces the data.
  std::shared_ptr<sirius_pipeline> source_pipeline;
  //! Pipeline that consumes the data.
  std::shared_ptr<sirius_pipeline> dest_pipeline;
};

//! Materialize a list of plan-time `repository_wiring` descriptors into runtime state.
//!
//! For each descriptor this:
//!   1. Creates a new `cucascade::shared_data_repository` in `data_repo_manager`,
//!      keyed by the destination operator's id and the descriptor's port id.
//!   2. Attaches an `op::sirius_physical_operator::port` to the destination operator
//!      (the first operator of `dest_pipeline`, or its sink if there are no operators).
//!   3. Records the destination on the source operator via `add_next_port_after_sink`.
//!
//! Precondition: every `source_pipeline` and `dest_pipeline` referenced in `wirings` must
//! already have its pipeline id assigned (see `sirius_pipeline::set_pipeline_id`). Port
//! insertion uses pipeline ids to keep `_ports_list` ordered.
void materialize_repository_wiring(const std::vector<repository_wiring>& wirings,
                                   cucascade::shared_data_repository_manager& data_repo_manager);

//! Spill order for the repositories that `materialize_repository_wiring` created from @p wirings.
//!
//! The returned function sorts a query's repositories, in place, so the ones whose batches are
//! needed latest come first. A repository's batches are next used when its consumer pipeline
//! runs. Once a consumer has created a task (queued or running), its inputs rank -1 (in use). A
//! consumer without a task ranks at the latest scheduler priority among its unfinished
//! producers (see `task_creator::compute_pipeline_priorities`; lower runs first), or -1 if there
//! are none. FULL and PARTIAL ports count, since the planner feeds a join through PARTIAL CONCAT
//! ports. PIPELINE ports, which are consumed as data arrives, and a UNION's PARTIAL arms, which
//! it drains in turn, do not. A join whose inputs have not been produced yet thus spills before
//! the input of a pipeline whose only producer is about to finish. The rank follows the dispatch
//! order, not task durations, so it only approximates when the consumer actually runs. Ties, and
//! repositories not created from @p wirings (rank -1), go in descending `(operator_id, port_id)`,
//! the reverse of the manager's order.
//!
//! A port's `port_residency_policy::downgrade_priority` comes before the rank: a repository with a
//! higher priority goes before every repository with a lower one, and the rank orders repositories
//! of equal priority. The default priority is 0, which a repository not created from @p wirings
//! also has, so a query whose operators set none is ordered by rank alone.
//!
//! Call after `task_creator::prepare_for_query`: the producers' priorities are read here, on the
//! calling thread. The function computes each consumer's rank once per call, holds only weak
//! references to the pipelines and reads their atomic progress counters, so a spill sweep can
//! call it from any thread.
std::function<void(std::vector<cucascade::shared_data_repository*>&)> make_spill_order(
  const std::vector<repository_wiring>& wirings,
  cucascade::shared_data_repository_manager& data_repo_manager);

/**
 * @brief Stamp every operator in @p pipelines with a dense, 0-based id for this query.
 *
 * Operators are constructed with `sirius_physical_operator::invalid_operator_id` so that plan
 * construction carries no cross-query state and two queries can be planned concurrently. This
 * pass runs once, after the pipeline converter has produced the final pipeline set and before
 * anything reads an operator id — `materialize_repository_wiring` above is the first consumer,
 * since it keys each repository on the destination operator's id.
 *
 * Ids are assigned in pipeline-scheduling order and, within a pipeline, in
 * source -> operators -> sink order. Each operator is numbered on first visit, so an operator
 * appearing in several pipelines keeps one stable id. The resulting ids are `0..N-1`, no gaps.
 *
 * The pipeline set — not the plan tree — is the traversal root on purpose: every operator that
 * executes belongs to a pipeline, and the ids then follow scheduling order.
 *
 * @param pipelines The query's pipelines, in scheduling order.
 * @return The number of operators numbered (i.e. one past the highest id assigned).
 */
size_t assign_operator_ids(const std::vector<std::shared_ptr<sirius_pipeline>>& pipelines);

}  // namespace pipeline
}  // namespace sirius
