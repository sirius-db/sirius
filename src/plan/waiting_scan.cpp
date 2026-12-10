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

#include "plan/waiting_scan.hpp"

#include "creator/task_creator.hpp"
#include "op/sirius_physical_hash_join.hpp"
#include "pipeline/sirius_pipeline.hpp"

namespace sirius::plan {

void waiting_scan::wait_for(op::sirius_physical_hash_join& join)
{
  auto& build = *join.children[1];
  _builds.push_back(&build);
  _pending.fetch_add(1);
  // Runs under the build pipeline's status lock, where nothing may block or throw.
  build.add_finalize_listener([this, &join] {
    join.dynamic_filter_session().finish_input();
    _pending.fetch_sub(1);
    // Nothing else is sure to ask this scan again. Scheduling only queues a request.
    try {
      if (auto pipeline = get_pipeline(); pipeline && pipeline->get_task_creator()) {
        pipeline->get_task_creator()->schedule(this);
      }
    } catch (...) {
    }
  });
}

std::optional<op::task_creation_hint> waiting_scan::get_next_task_hint()
{
  if (_pending.load() == 0) { return sirius_gpu_scan_operator::get_next_task_hint(); }
  // Walk on to a build side, so that its sources are scheduled while this scan waits.
  for (auto* build : _builds) {
    if (!build->finalized.load()) {
      return op::task_creation_hint{op::TaskCreationHint::WAITING_FOR_INPUT_DATA, build};
    }
  }
  return op::task_creation_hint{op::TaskCreationHint::WAITING_FOR_INPUT_DATA, nullptr};
}

std::unique_ptr<op::operator_data> waiting_scan::get_next_task_input_data()
{
  // The creation worker asks for input until there is none, without asking for the hint again.
  if (_pending.load() != 0) { return nullptr; }
  return sirius_gpu_scan_operator::get_next_task_input_data();
}

}  // namespace sirius::plan
