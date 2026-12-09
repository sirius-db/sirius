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

#include "op/pipeline_wake.hpp"

#include "creator/task_creator.hpp"
#include "exec/query_lifecycle_registry.hpp"
#include "pipeline/sirius_pipeline.hpp"

namespace sirius::op {

void schedule_pipeline_head(std::mutex& mutex, pipeline_wake_target const& target)
{
  // Before `p`, so it is let go after it.
  exec::query_lifecycle_registry::work_lease lease;
  std::shared_ptr<pipeline::sirius_pipeline> p;
  {
    std::lock_guard lock{mutex};
    p = target.pipeline.lock();
    if (!p) { return; }
    if (target.lifecycle != nullptr) {
      lease = target.lifecycle->try_acquire_work(target.query_id);
      if (!lease) { return; }
    }
  }
  auto* creator = p->get_task_creator();
  auto head     = p->get_source();
  if (creator && head) { creator->schedule(head.get()); }
}

}  // namespace sirius::op
