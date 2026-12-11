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

#include <cudf/null_mask.hpp>

#include <utility>

namespace sirius {

/** @brief The buffer type cuDF uses for a column's null mask. */
using bitmask_buffer =
  decltype(cudf::create_null_mask(0,
                                  cudf::mask_state::UNALLOCATED,
                                  std::declval<::cuda::stream_ref>(),
                                  std::declval<rmm::device_async_resource_ref>()));

}  // namespace sirius
