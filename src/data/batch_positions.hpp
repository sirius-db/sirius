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

#include "sirius/exception.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <unordered_set>

namespace sirius {

/// Positions for one output stream. Concurrent callers hold the stream owner's lock.
class batch_positions {
 public:
  /// An empty output contributes no batch. A position can name at most one batch.
  static void check_batch_count(std::optional<std::uint64_t> position, std::size_t batches)
  {
    if (position && batches > 1) {
      throw internal_exception("{} batches at position {}", batches, *position);
    }
  }

  /// Checks whether a batch could be accepted without consuming its position.
  void check(std::optional<std::uint64_t> position) const
  {
    if ((position && _unpositioned != 0) || (!position && !_positions.empty())) {
      throw internal_exception("Cannot mix batches with and without a position");
    }
    if (position && _positions.contains(*position)) {
      throw internal_exception("Duplicate batch position {}", *position);
    }
  }

  /// Accepts a batch and returns its explicit position or its index in arrival order.
  std::uint64_t record(std::optional<std::uint64_t> position)
  {
    check(position);
    if (!position) { return _unpositioned++; }
    _positions.insert(*position);
    return *position;
  }

  [[nodiscard]] std::uint64_t count() const { return _unpositioned + _positions.size(); }

 private:
  std::uint64_t _unpositioned{0};
  std::unordered_set<std::uint64_t> _positions;
};

}  // namespace sirius
