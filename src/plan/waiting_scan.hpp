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

#include "op/scan/sirius_gpu_scan_operator.hpp"

#include <atomic>
#include <cstddef>
#include <memory>
#include <optional>
#include <vector>

namespace sirius::op {
class sirius_physical_hash_join;
}  // namespace sirius::op

namespace sirius::plan {

/// The GPU scan of a split scan under a runtime filter source that states
/// SIRIUS_FILTER_WAIT_BUILD: it makes no task before the build side of every join that builds
/// such a filter is complete, as the host's plan says. An engine scan never waits, so a filter
/// that arrives late misses the rows decoded before it, which is what SIRIUS_FILTER_WAIT_NEVER
/// states.
class waiting_scan final : public op::scan::sirius_gpu_scan_operator {
 public:
  using op::scan::sirius_gpu_scan_operator::sirius_gpu_scan_operator;

  /// Waits for the build side of @p join as well, which publishes a filter that this scan
  /// waits for. When that side is complete the join's publication is closed, so the scan's
  /// filter channel does not stay open until the join itself ends. Call while planning, with
  /// the join's children in place.
  void wait_for(op::sirius_physical_hash_join& join);

  std::optional<op::task_creation_hint> get_next_task_hint() override;
  std::unique_ptr<op::operator_data> get_next_task_input_data() override;

 private:
  std::vector<op::sirius_physical_operator*> _builds;
  std::atomic<std::size_t> _pending{0};
};

}  // namespace sirius::plan
