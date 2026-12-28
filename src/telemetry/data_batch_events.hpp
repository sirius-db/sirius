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

#include <cucascade/data/common.hpp>
#include <cucascade/memory/memory_space.hpp>

#include <cstdint>

namespace sirius::telemetry {

/**
 * @brief Data-batch states for conversions that do not go through cuCascade's convert_to,
 *        which reports its own.
 *
 * Each call goes to the batch's quent probe, if it has one. The caller holds the batch
 * exclusively.
 */

/// The spill of batch @p batch_id starts moving @p source to @p target. The batch's next
/// representation, installed with set_data, ends the state.
void batch_in_transit(std::uint64_t batch_id,
                      cucascade::idata_representation const& source,
                      cucascade::memory::memory_space const& target) noexcept;

/// Batch @p batch_id holds @p data as before a spill that gave up without changing it.
void batch_stationary(std::uint64_t batch_id, cucascade::idata_representation const& data) noexcept;

}  // namespace sirius::telemetry
