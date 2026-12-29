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

#include "exchange/stream_key.hpp"
#include "sirius/exception.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <unordered_set>

namespace sirius::exchange {

/// One round from a single sender. The landing table calls start only for the first write
/// seen for a batch (which can be any k) and delivered once after its last copy completes.
/// No allocation depends on the value of a sequence, position or EOS count.
class stream_progress {
 public:
  // Bound retained records independently of the ordinal range. An in-order
  // automatic stream needs none. Its count can grow past this limit.
  explicit stream_progress(std::size_t max_records) : _max_records(max_records) {}

  void start(std::uint64_t sequence,
             std::optional<std::uint64_t> position,
             stream_binding const& binding)
  {
    bind(binding);
    if (sequence == std::numeric_limits<std::uint64_t>::max() || (_end && sequence >= *_end)) {
      throw invalid_input_exception("exchange: batch ordinal outside the stream");
    }
    if (_positioned && *_positioned != position.has_value()) {
      throw invalid_input_exception("exchange: mixed explicit and automatic positions");
    }
    if (sequence < _prefix || _later.contains(sequence)) {
      throw invalid_input_exception("exchange: duplicate batch ordinal {}", sequence);
    }
    auto const extra = static_cast<std::size_t>(sequence != _prefix) + position.has_value();
    if (extra > _max_records - _positions.size() - _later.size()) {
      throw invalid_input_exception("exchange: stream tracking budget exceeded");
    }
    if (position && !_positions.insert(*position).second) {
      throw invalid_input_exception("exchange: duplicate batch position {}", *position);
    }
    _positioned = position.has_value();
    _extent     = std::max(_extent, sequence + 1);
    if (sequence == _prefix) {
      ++_prefix;
      while (!_later.empty() && _later.erase(_prefix)) {
        ++_prefix;
      }
    } else {
      _later.insert(sequence);
    }
  }

  void end(std::uint64_t batches, stream_binding const& binding)
  {
    bind(binding);
    if (_end || batches < _extent) {
      throw invalid_input_exception("exchange: duplicate end or batch beyond end");
    }
    _end = batches;
  }

  void delivered() { ++_delivered; }

  [[nodiscard]] bool complete() const { return _end && _prefix == *_end && _delivered == *_end; }

 private:
  void bind(stream_binding const& binding)
  {
    if (!binding.partitions || (_binding && *_binding != binding)) {
      throw invalid_input_exception("exchange: stream binding mismatch");
    }
    _binding = binding;
  }

  std::size_t _max_records;
  std::optional<stream_binding> _binding;
  std::optional<bool> _positioned;
  std::optional<std::uint64_t> _end;
  std::uint64_t _prefix{};
  std::uint64_t _extent{};
  std::uint64_t _delivered{};
  std::unordered_set<std::uint64_t> _later;
  std::unordered_set<std::uint64_t> _positions;
};

}  // namespace sirius::exchange
