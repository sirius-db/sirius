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

#pragma once

#include "query_id.hpp"

#include <memory>
#include <mutex>

namespace sirius::exec {
class query_lifecycle_registry;
}

namespace sirius::pipeline {
class sirius_pipeline;
}

namespace sirius::op {

/**
 * @brief The pipeline an operator has scheduled from a thread that does not hold the plan, such as
 * the transport's engine thread on an exchange arrival or when a collective completes.
 *
 * The operator keeps one under a mutex of its own and calls schedule_pipeline_head().
 */
struct pipeline_wake_target {
  std::weak_ptr<pipeline::sirius_pipeline> pipeline;
  //! The lifecycle of the pipeline's query; null takes no work lease.
  exec::query_lifecycle_registry* lifecycle = nullptr;
  sirius::query_id_t query_id{};
};

/**
 * @brief Nominates the head of @p target's pipeline for a task.
 *
 * Does nothing once the pipeline is gone, or when the query gives no work lease: the pipeline
 * borrows its operators from the plan, which retirement destroys once no work lease is held, so a
 * callback that cannot take one must not touch the plan.
 *
 * @p mutex guards @p target and is held only to read it, not while the task creator is called: the
 * task creator can call back into the operator. The lease is let go after the pipeline, so the
 * caller lets go of the pipeline while it still holds the plan.
 */
void schedule_pipeline_head(std::mutex& mutex, pipeline_wake_target const& target);

}  // namespace sirius::op
