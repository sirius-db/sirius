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

#include "exchange/messages.hpp"
#include "exchange/stream_key.hpp"

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace sirius::exchange::protocol {

inline constexpr std::uint8_t version        = 2;
inline constexpr std::size_t staged_overhead = 17;

/// The local and peer limits include any staging envelope. The result is the budget
/// for encode() and decode(), excluding that envelope.
/// UINT32_MAX is a representation bound, not a promise about any specific backend.
[[nodiscard]] std::size_t notification_budget(std::size_t local, std::size_t peer, bool staged);
/// Space left for the compact descriptor in a first write, after the frame fields.
[[nodiscard]] std::size_t header_budget(std::size_t budget, bool positioned);

/// Only the static adapter identifies logical workers with physical ranks.
[[nodiscard]] stream_id static_stream(stream_key key, worker_t from, worker_t self);

/// A single write covers [k, k + frames) in the batch. Only the first write
/// carries the compact descriptor. The codec checks the envelope independently
/// of the descriptor and the peer's negotiated frame size.
struct frame {
  stream_key key;
  std::uint64_t sequence;
  std::uint32_t k;
  std::uint32_t recv_frame;
  std::uint64_t bytes;
  std::uint32_t frames;
  std::uint64_t stream_bytes;
  stream_binding binding;
  std::optional<std::uint64_t> position;
  std::vector<std::uint8_t> header;
  bool operator==(frame const&) const = default;
};

struct end {
  stream_key key;
  std::uint64_t batches;
  stream_binding binding;
  input_estimate input{};
  bool operator==(end const&) const = default;
};

/// Zero means unspecified. Preserve unknown codes across decode for diagnostics.
struct abort {
  execution_id execution;
  std::uint16_t category;
  std::uint16_t reason;
  std::uint16_t phase;
  std::string what;
  bool operator==(abort const&) const = default;
};

using notification = std::variant<frame, credit_message, end, error_message, abort>;

[[nodiscard]] bool is_frame(std::string_view body);
/// Check the inner frame and its authorized slice before copying from a host mirror.
void check_staged(std::string_view body,
                  std::size_t budget,
                  worker_t from,
                  worker_t self,
                  std::uint32_t first,
                  std::uint32_t count,
                  std::size_t frame_size,
                  std::uint64_t offset,
                  std::uint64_t bytes);

[[nodiscard]] std::string encode(notification const& value, std::size_t budget = UINT32_MAX);
[[nodiscard]] notification decode(std::string_view bytes, std::size_t budget = UINT32_MAX);

}  // namespace sirius::exchange::protocol
